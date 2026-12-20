"""Synthetic training and deployment tests for the isolated readout."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_contrast_v1 as s


def test_boundary_gradient_hessian_and_full_rank_fit():
    rng = np.random.default_rng(724)
    x = rng.normal(0.0, 0.075, (8192, 2))
    y = rng.random(len(x)) < 1 / (1 + np.exp(-x @ np.array([1.0, -1.5])))
    w = rng.uniform(0.8, 1.2, len(y))
    prior = 0.012
    beta = np.array([0.31, -0.04])
    v, g, h = s.objective(beta, x, y, w, prior)

    def loss(b):
        return torch.nn.functional.binary_cross_entropy_with_logits(
            prior + torch.from_numpy(x) @ b,
            torch.from_numpy(y.astype(float)),
            weight=torch.from_numpy(w),
        )

    b = torch.tensor(beta, requires_grad=True)
    assert abs(v - loss(b).item()) < 1e-12
    np.testing.assert_allclose(
        g, torch.autograd.grad(loss(b), b)[0].numpy(), atol=1e-14
    )
    np.testing.assert_allclose(
        h, torch.autograd.functional.hessian(loss, b).numpy(), atol=1e-14
    )
    coef, trace = s.fit(x, y, w, prior)
    assert coef[0] > 0 and coef[1] < 0 and trace["losses"][0] > trace["losses"][-1]
    assert len(trace["losses"]) == 5 and trace["max_final_gradient"] < 1e-10
    final = torch.tensor(coef, requires_grad=True)
    assert float(torch.autograd.grad(loss(final), final)[0].abs().max()) < 1e-10
    with pytest.raises(ValueError, match="CONTRAST_CURVATURE"):
        s.fit(np.tile(x[:, :1], (1, 2)), y, w, prior)


def test_month_prior_and_censoring():
    t = (
        np.datetime64("2024-01-31T23:35", "ns").astype(np.int64)
        + np.arange(10) * s.level.MINUTE * 5
    )
    side = np.array([1, 2, 1, 1, 0, 2, 2, 1, -1, 2])
    mask, y, w = s.reweight(t, side, np.log(0.6 / 0.4))
    assert np.array_equal(mask, side > 0) and np.array_equal(y, side[mask] == 1)
    for yk, wk in zip(np.split(y, 2), np.split(w, 2), strict=True):
        assert wk.sum() == pytest.approx(4.0)
        assert wk[yk].sum() == pytest.approx(2.4)
    side[7] = 2
    with pytest.raises(ValueError, match="CONTRAST_BOTH_SIDES"):
        s.reweight(t, side, 0.0)


def test_unit_control_initial_prior_and_year_boundary_without_outcomes():
    time = (
        np.datetime64("2024-12-31T23:40", "ns").astype(np.int64)
        + np.arange(9) * 5 * s.level.MINUTE
    )
    opened = np.array([True, True, False, True, True, False, True, True, True])
    raw = np.linspace(-0.05, 0.15, num=len(time))
    parts = np.zeros((len(raw), 5))
    parts[:, 3] = np.arange(len(raw)) ** 2 * 0.001
    prior = 0.02
    probs = s.level.replace_side(np.tile([0.2, 0.4, 0.4], (len(time), 1)), raw)
    fixed, _, _, count = s.level.forecast(time, opened, raw, prior, probs)
    d = dict(issue=time, issued=opened, raw=raw, parts=parts, fixed=fixed, count=count)
    full, _ = s.design(d, prior, None)
    first, tail = s.design({k: v[:4] for k, v in d.items()}, prior, None)
    later, _ = s.design({k: v[4:] for k, v in d.items()}, prior, tail)
    np.testing.assert_allclose(full, np.vstack([first, later]), atol=1e-15)
    assert (full[0] == 0).all() and not (later[0] == 0).all()
    gap, p = s.level.conditional_close(full, np.zeros(2), prior, probs)
    assert np.array_equal(p[:, 0], probs[:, 0]) and np.all(gap == prior)
    gap, p = s.level.conditional_close(full, np.ones(2), prior, probs)
    np.testing.assert_allclose(gap[1:], fixed[1:], atol=1e-14)
    np.testing.assert_allclose(np.log(p[:, 1] / p[:, 2]), gap, atol=1e-14)
    d["count"][0] = 1
    with pytest.raises(ValueError, match="CONTRAST_PREFIX"):
        s.design(d, prior, None)


def test_history_is_insensitive_to_future_and_unissued():
    t = s.level.WEEK * 3 + np.arange(8) * s.level.MINUTE * 5
    opened = np.array([True, True, False, True, True, True, True, True])
    raw = np.arange(8, dtype=float) * 0.02
    direct = -raw
    x, _ = s.level.innovations(t, opened, raw, direct, 0.1)
    raw[2] = 42.0
    direct[5:] = 10.0
    second, _ = s.level.innovations(t, opened, raw, direct, 0.1)
    np.testing.assert_allclose(x[[0, 1, 3, 4]], second[[0, 1, 3, 4]])
