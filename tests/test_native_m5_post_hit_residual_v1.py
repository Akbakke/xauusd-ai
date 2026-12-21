"""Independent gradient, rolling window and rejection checks without market data."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_residual_v1 as p


def test_penalized_hessian_with_frozen_offset():
    r = np.random.default_rng(4385)
    x = r.normal(size=(240, 5))
    y = r.random(len(x)) < 0.55
    weight = r.uniform(0.75, 1.25, len(x))
    offset = r.normal(scale=0.15, size=len(x))
    beta = r.normal(scale=0.07, size=x.shape[1])
    value, grad, hess = p.objective(beta, x, y, weight, offset, 0.13)
    b = torch.tensor(beta, requires_grad=True)

    def loss(v):
        gap = torch.from_numpy(offset) + torch.from_numpy(x) @ v
        return torch.nn.functional.binary_cross_entropy_with_logits(
            gap, torch.tensor(y, dtype=torch.float64), weight=torch.tensor(weight)
        ) + 0.065 * (v @ v)

    assert value == pytest.approx(loss(b).item(), abs=1e-13)
    np.testing.assert_allclose(
        grad, torch.autograd.grad(loss(b), b)[0].numpy(), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        hess, torch.autograd.functional.hessian(loss, b).numpy(), atol=1e-13, rtol=0
    )
    x[:, -1] = x[:, 0]
    before = offset.copy()
    coefs, trace = p.fit(x, y, weight, offset)
    assert trace["max_gradient"] < 1e-9 and len(trace["objective"]) == 5
    assert coefs[-1] == pytest.approx(coefs[0])
    assert np.array_equal(before, offset)
    with pytest.raises(ValueError, match="CURVATURE"):
        p.fit(x * 0, y, weight, offset)
    with pytest.raises(ValueError, match="FIT_AXIS"):
        p.fit(x, y, weight, np.full_like(offset, np.nan))


def test_past_only_across_boundary_and_closed_issues():
    step = p.level.MINUTE * 5
    gap = p.level.WEEK
    t = 3 * gap + np.array([0, step, 2 * step, gap, gap + step, gap * 3])
    issued = np.array([True, True, False, True, True, True])
    x = np.arange(len(t) * p.WIDTH, dtype=np.float32).reshape(len(t), -1)
    count = np.array([0, 1, 2, 2, 2, 0])
    hist, tail = p.innovations(t[:3], issued[:3], x[:3], count[:3], None)
    rest, _ = p.innovations(t[3:], issued[3:], x[3:], count[3:], tail)
    full, _ = p.innovations(t, issued, x, count, None)
    assert np.array_equal(full, np.concatenate([hist, rest]))
    for i, now in enumerate(t):
        use = (t >= now - gap) & (t < now) & issued
        expected = x[i] - x[use].mean(0) if use.any() else np.zeros(p.WIDTH)
        np.testing.assert_array_equal(full[i], expected)
    x[2:] *= -1e4
    new, _ = p.innovations(t, issued, x, count, None)
    np.testing.assert_array_equal(full[:2], new[:2])
    np.testing.assert_array_equal(new[3], x[3] - x[:2].mean(0))
    with pytest.raises(ValueError, match="PREFIX"):
        p.innovations(t, issued, x, count + 1, None)


def test_zero_start_preserves_conditional_forecast_and_mass():
    x = np.eye(p.WIDTH)
    raw = np.tile([0.23, 0.45, 0.32], (len(x), 1))
    pc = np.linspace(-0.25, 0.15, len(x))
    for beta in (np.zeros(p.WIDTH), np.arange(p.WIDTH) * 0.0001):
        gap = pc + x @ beta
        out = p.level.replace_side(raw, gap)
        np.testing.assert_array_equal(out[:, 0], raw[:, 0])
        np.testing.assert_allclose(np.log(out[:, 1] / out[:, 2]), pc + beta, atol=1e-14)


def test_rank_week_pairs_and_ties():
    t = np.repeat(np.arange(3) * p.level.WEEK, 2)
    y = np.tile([False, True], 3)
    a = np.zeros(6)
    z = np.where(y, 1.0, -1.0)
    out = p.paired_rank(t, y, a, z)
    assert out["auc"] == dict(delta=0.5, lo=0.5, hi=0.5, weeks=3)
    assert out["balanced"] == dict(delta=1.0, lo=1.0, hi=1.0, weeks=3)
    assert p.paired_rank(t, y, z, a)["auc"]["delta"] == -0.5
    with pytest.raises(ValueError, match="WEEKS"):
        p.paired_rank(t[:2], y[:2], a[:2], z[:2])


def test_strict_decision():
    ctrl = dict(
        brier=0.248, log_loss=0.69, auc=0.52, balanced=0.51, correct=100, up_bias=0.05
    )
    better = dict(
        brier=0.247, log_loss=0.689, auc=0.53, balanced=0.52, correct=110, up_bias=0.03
    )
    pair = dict(raw=ctrl, pcontrast=ctrl, fixed=better)
    pg = dict(
        pair,
        months={"2024-01": pair},
        both=pair,
        vs_prior={k: dict(delta=-1e-4) for k in ("brier", "log_loss")},
        vs_always_up=dict(accuracy=dict(delta=0.001)),
        vs_local=dict(accuracy=dict(delta=0.02)),
    )
    assert p.verdict(pg)["all_pass"]
    for metric in ctrl:
        assert not p.verdict(dict(pg, fixed=dict(better, **{metric: ctrl[metric]})))[
            "all_pass"
        ]
    assert not p.verdict(dict(pg, both=dict(pair, fixed=dict(better, correct=99))))[
        "all_pass"
    ]
    assert not p.verdict(dict(pg, vs_always_up=dict(accuracy=dict(delta=0.0))))[
        "all_pass"
    ]
