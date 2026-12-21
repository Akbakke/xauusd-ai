import itertools
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_di_scale_v1 as j


def test_swaps_match_direct_past_moments_with_closures():
    rng = np.random.default_rng(554)
    hour = 60 * j.d.level.MINUTE
    t = 3 * j.audit.level.WEEK + np.arange(550) * hour
    valid = rng.random(len(t)) > 0.25
    x = rng.normal(size=len(t))
    y = np.where(valid, 2 * x + 3 + rng.normal(size=len(t)), x)
    arms, n = j.contrasts(t, valid, x, y)
    for i, u in enumerate(t):
        if not valid[i] or i < 168:
            assert not n[i] and arms[5][i] == y[i]
            continue
        prior = (t < u) & (t >= u - 168 * hour) & valid
        assert n[i] == prior.sum()
        for k in range(8):
            loc, scale, z = ((y if k & b else x) for b in (1, 2, 4))
            want = (
                loc[prior].mean()
                + scale[prior].std() * (z[i] - z[prior].mean()) / z[prior].std()
            )
            assert abs(arms[k][i] - want) < 1e-12
    x[411:] += 10
    y[411:] += 10
    future, _ = j.contrasts(t, valid, x, y)
    for a, b in zip(arms[1:-1], future[1:-1], strict=True):
        np.testing.assert_array_equal(a[:411], b[:411])


def test_exact_week_edges_and_degenerate_history():
    week = j.audit.level.WEEK
    t = np.array([0, 1, 3, week, week + 2, 3 * week])
    ok = np.array([1, 1, 0, 1, 1, 1], bool)
    x = np.array([2.0, 4.0, 1.0, 3.0, 2.0, 7.0])
    y = np.array([3.0, 4.0, 1.0, 6.0, 0.0, 9.0])
    a, n = j.contrasts(t, ok, x, y)
    assert list(n) == [0, 0, 0, 2, 0, 0]
    assert a[5][3] == pytest.approx(8.5)
    a, n = j.contrasts(t, ok, x, np.ones_like(x))
    assert not n.any() and np.all(a[5] == 1.0)
    with pytest.raises(ValueError, match="SCALE_AXIS"):
        j.contrasts(t, ok, x, y + 1)
    with pytest.raises(ValueError, match="SCALE_AXIS"):
        j.contrasts(t[::-1], ok, x, y)


def test_allocate_six_orders_independent():
    v = np.array([0.0, 1.0, -3.0, 7.0, 6.0, 4.0, 2.0, -5.0])
    actual = j.allocate([dict(value=x) for x in v])
    got = np.zeros(3)
    for order in itertools.permutations(range(3)):
        i = 0
        for k in order:
            end = i | (1 << k)
            got[k] += (v[end] - v[i]) / 6
            i = end
    np.testing.assert_allclose(
        [actual[k]["value"] for k in ("level", "dispersion", "residual")], got
    )
    with pytest.raises(ValueError, match="SCALE_CELLS"):
        j.allocate([dict(value=1.0)] * 7)


def test_isolated_scale_effect_preserves_order():
    x = np.array([-3.0, -1.0, 1.0, 3.0])
    y = np.array([1, 2, 2, 1])
    arms = [2 + x * (0.25 if k & 2 else 1.0) for k in range(8)]
    page = j.explain(arms, y, np.arange(4))
    s = page["contributions"]["dispersion"]
    assert (
        s["auc"] == 0 and s["up_calls"] == 1 and s["up_hits"] == 1 and s["correct"] == 1
    )
    assert page["restored"] == page["walk"]
    with pytest.raises(ValueError, match="SCALE_SUPPORT"):
        j.explain(arms, y * 0, np.arange(4))


def test_new_gate_rejects_month_bias_even_on_stronger_ranking(monkeypatch):
    monkeypatch.setattr(
        j.prev_job, "verdict", lambda pg, old: dict(checks={"2024": dict(rank=True)})
    )
    pg = dict(
        fixed=dict(up_bias=0.1, recall_down=0.6),
        month_bias=dict(fixed=0.1),
        quarter=dict(fixed=dict(balanced=0.51)),
        hourly=dict(fixed=dict(balanced=0.52), walk=dict(balanced=0.51)),
    )
    ref = dict(fixed=dict(up_bias=0.2, recall_down=0.45), month_bias=dict(fixed=0.15))

    def check():
        return j.verdict(
            {"2024": pg},
            {"2024": dict(quarter=dict(walk=dict(balanced=0.5)))},
            {"2024": ref},
        )["all_pass"]

    assert check()
    pg["month_bias"]["fixed"] = 0.15
    assert not check()
