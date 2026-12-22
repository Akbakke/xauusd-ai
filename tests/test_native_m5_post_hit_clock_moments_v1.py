"""Consistency checks for the frozen incoming AdamW control."""

import numpy as np
import torch
import pytest
from gx1.audit import native_m5_post_hit_clock_moments_v1 as j


def test_marginal_equivalence_and_mask():
    rng = np.random.default_rng(23)
    x = torch.from_numpy(np.column_stack([rng.normal(size=(144, 5)), np.ones(144)]))
    target = rng.integers(-1, 3, 144)
    prob = rng.dirichlet([1, 3, 3], len(target))
    edges = np.arange(72), np.arange(72, 144), np.ones(72)
    g, _, _ = j.prior.gradients(x, prob, target, edges)
    torch.testing.assert_close(j.marginal(x, prob, target), g, rtol=0, atol=1e-14)
    assert not j.marginal(x, prob, np.full_like(target, -1)).any()


def test_zero_gradient_is_not_noop_with_incoming_moment():
    x = torch.eye(3, dtype=torch.float64)
    zero = torch.zeros((3, 3), dtype=torch.float32)
    m = zero.clone()
    m[1, 2] = 1e-4
    v = m.square()
    state = (zero, m, v, 831)
    delta = j.proposal(state, zero, x)
    assert delta[2] < 0 and delta[0] == delta[1] == 0
    assert not j.proposal((zero, zero, v, 831), zero, x).any()
    assert j.proposal((zero, zero, v, 831), m, x)[2] < 0
    assert m[1, 2].item() == pytest.approx(1e-4)


def test_report_and_additive_differences():
    rng = np.random.default_rng(712)
    ids = np.repeat(np.arange(26), 60)
    n = len(ids)
    d = {k: rng.normal(size=n) for k in (*j.KEYS, "history", "pcontrast", "recent_prior")}
    d.update(week=ids, state=rng.integers(1, 7, n), side=rng.integers(-1, 3, n))
    page = j.report(d, j.blocks.draws(26, rng, 32))
    j.verify(page["scores"], dict(original=page["scores"]["original"], control=page["scores"]["ordinary"]))
    for k in j.prior.previous.METRICS:
        a, b, c = (page["changes"][key]["delta"][k]["point"] for key in ("carry", "current", "total"))
        assert abs(a + b - c) < 1e-12
    j.h.encoded(page)
    assert j.decision({k: page for k in j.pool.WINDOWS})["status"] == "FAIL"
    with pytest.raises(ValueError, match="CARRY_REPLAY"):
        j.verify(page["scores"], dict(original=page["scores"]["original"], control=page["scores"]["carry"]))
