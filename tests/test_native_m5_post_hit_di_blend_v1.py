import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_di_blend_v1 as j


def run(t, use, di, z):
    p = j.audit.level.replace_side(np.tile([0.1, 0.5, 0.4], (len(z), 1)), z)
    x, q, n = j.blend(t, use, di, z, p)
    np.testing.assert_array_equal(p[:, 0], q[:, 0])
    np.testing.assert_allclose(np.log(q[:, 1] / q[:, 2]), x, atol=1e-12)
    return x, n


def test_week_edge_ties_closures_and_both_signs():
    week = j.audit.level.WEEK
    t = np.array([1, 2, 3, 4, 5, week + 1, week + 2, 3 * week], np.int64)
    di = np.array([0.3, 0.2, -0.2, 0.4, -0.7, 0.3, 0.5, 0.2])
    z = np.array([0.4, 3.0, -0.1, 0.1, -0.2, 0.6, 0.8, -0.1])
    use = np.ones(8, bool)
    use[1] = False
    x, n = run(t, use, di, z)
    assert n.tolist() == [0, 0, 0, 1, 1, 2, 2, 0]
    np.testing.assert_allclose(
        x, [0.4, 3.0, -0.1, 0.25, -0.15, 0.5 * (0.6 + 0.325), 0.45, -0.1]
    )
    assert z[1] == 3 and z[3] == 0.1
    with pytest.raises(ValueError, match="BLEND_AXIS"):
        run(t[::-1], use, di, z)


def test_all_quantiles_against_direct_prior_only_and_no_feedback():
    rng = np.random.default_rng(93)
    n = 501
    t = np.cumsum(rng.integers(1, 480, n)) * j.audit.level.MINUTE
    z = rng.normal(size=n)
    use = rng.random(n) > 0.1
    di = rng.choice([-0.4, -0.2, -0.1, 0.1, 0.2, 0.4], size=n)
    x, counts = run(t, use, di, z)
    ref = z.copy()
    for i in np.flatnonzero(use):
        mask = use & (di * di[i] > 0) & (t < t[i]) & (t >= t[i] - j.audit.level.WEEK)
        assert counts[i] == mask.sum()
        if mask.any():
            q = ((di[mask] > di[i]).mean() + (di[mask] >= di[i]).mean()) * 0.5
            ref[i] = (z[i] + np.quantile(z[mask], q)) * 0.5
    np.testing.assert_allclose(ref, x, rtol=0, atol=1e-12)
    z[230:] += 2
    di[230:] *= -1
    np.testing.assert_array_equal(run(t, use, di, z)[0][:230], x[:230])
    di[np.flatnonzero(use)[0]] = 0
    with pytest.raises(ValueError, match="BLEND_AXIS"):
        run(t, use, di, z)


def test_reject_unproven_advantage(monkeypatch):
    monkeypatch.setattr(
        j.audit,
        "verdict",
        lambda pg, old: dict(checks={k: dict(first=True) for k in pg}),
    )
    pages = {
        str(k): dict(rank_delta=dict(within=dict(delta=0.01, lo=0.001)))
        for k in j.YEARS
    }
    pages["2024"].update(
        hourly=dict(fixed=dict(correct=12), walk=dict(correct=11)),
        quarter=dict(fixed=dict(auc=0.52)),
    )
    original = {"2024": dict(quarter=dict(walk=dict(auc=0.51)))}
    assert j.verdict(pages, original)["all_pass"]
    pages["2024"]["rank_delta"]["within"]["lo"] = 0
    assert not j.verdict(pages, original)["all_pass"]
