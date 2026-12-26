"""Order flow is counted right, never read early, turns with the market, and only a real gain counts."""

import numpy as np
import pandas as pd
import pytest

from gx1.audit import gc_flow_study_v1 as study
from gx1.features import gc_flow_windows_v1 as flow

MINUTE = 60 * 10**9
START = pd.Timestamp("2024-06-03", tz="UTC").value


def minutes(n=5 * 3000, seed=1):
    rng = np.random.default_rng(seed)
    buy, sell = rng.integers(1, 80, n), rng.integers(1, 80, n)
    unknown, tick = rng.integers(0, 5, n), 23000 + np.cumsum(rng.integers(-3, 4, n))
    m = dict(bar_start_ns=START + np.arange(n) * MINUTE, contract_index=np.where(np.arange(n) < 5 * 1500, 3, 4), trades=buy, volume=buy + sell + unknown,
             buy=buy, sell=sell, ofi_valid=True, bbo_valid=True, covered_ns=MINUTE, high_tick=tick + 5, low_tick=tick - 5, close_tick=tick,
             ofi_contracts=rng.normal(0, 40, n), tw_imbalance=rng.uniform(-0.5, 0.5, n), tw_order_count_imbalance=rng.uniform(-0.5, 0.5, n),
             tw_microprice_offset_ticks=rng.normal(0, 1, n), tw_spread_ticks=rng.uniform(1, 4, n))
    m.update({k: rng.integers(1, 100, n).astype(float) for k in flow.QUOTE[1:]})
    return pd.DataFrame(m)


def spot(m):
    now = START + np.arange(1, len(m) // 5 + 1) * flow.BUCKET
    return now, m.close_tick.to_numpy()[4::5] * flow.TICK - 12.0, np.full(len(now), 4.0)


def test_windows_equal_a_plain_count():
    m = minutes()
    now, close, unit = spot(m)
    x = flow.fields(m, now, close, unit)
    i = 1400
    last = m.iloc[(i - 11) * 5 : (i + 1) * 5]
    assert x.delta_1h[i] == pytest.approx((last.buy.sum() - last.sell.sum()) / (last.buy.sum() + last.sell.sum()))
    assert x.ofi_1h[i] == pytest.approx(last.ofi_contracts.sum() / sum(last[k].sum() for k in flow.QUOTE[1:]), rel=1e-5)
    assert x.imbalance_1h[i] == pytest.approx(last.tw_imbalance.mean(), abs=1e-6)
    paid = (last.volume * (last.high_tick + last.low_tick + last.close_tick) / 3).sum() / last.volume.sum() * flow.TICK
    assert x.vwap_1h[i] == pytest.approx((close[i] + 12.0 - paid) / 4, abs=1e-4) and x.basis_1h[i] == pytest.approx(0, abs=1e-5)
    assert x.shape[1] == 48


def test_later_minutes_change_nothing_and_the_open_bucket_is_not_used():
    m = minutes()
    now, close, unit = spot(m)
    whole = flow.fields(m, now, close, unit)
    other = m.copy()
    late = other.bar_start_ns >= now[2000]
    other.loc[late, ["buy", "volume", "tw_imbalance", "close_tick"]] = [500, 600, 0.9, 30000]
    pd.testing.assert_frame_equal(whole[:2001], flow.fields(other, now, close, unit)[:2001])
    assert not whole[2001:].equals(flow.fields(other, now, close, unit)[2001:])


def test_no_price_field_reaches_across_a_new_contract():
    m = minutes()
    now, close, unit = spot(m)
    x = flow.fields(m, now, close, unit)
    assert x.basis_4h[1500:1547].isna().all() and x.basis_4h[1547:1600].notna().all() and x.delta_4h[1500:1547].notna().all()


def test_a_market_turned_upside_down_turns_only_the_signed_fields():
    m = minutes()
    now, close, unit = spot(m)
    t = m.copy()
    t["buy"], t["sell"], t["ofi_contracts"] = m.sell, m.buy, -m.ofi_contracts
    for k in flow.STATE[:3]:
        t[k] = -m[k]
    for k in ("refill", "depletion"):
        t[f"bid_{k}_contracts"], t[f"ask_{k}_contracts"] = m[f"ask_{k}_contracts"], m[f"bid_{k}_contracts"]
    t["high_tick"], t["low_tick"], t["close_tick"] = 60000 - m.low_tick, 60000 - m.high_tick, 60000 - m.close_tick
    x, y = flow.fields(m, now, close, unit), flow.fields(t, now, 6000 - close, unit)
    for c in x:
        sign = -1 if c.rsplit("_", 1)[0] in flow.SIGNED else 1
        np.testing.assert_allclose(y[c], sign * x[c], atol=2e-3, err_msg=c)


def test_hours_without_futures_are_unknown_and_not_neutral():
    m = minutes()
    now, close, unit = spot(m)
    m.loc[5000:5299, "volume"] = 0
    x = flow.fields(m, now, close, unit)
    assert x.iloc[1000:1060].isna().all().all() and x.delta_1h[1066] == x.delta_1h[1066]


def test_auc_matches_pair_counting():
    rng = np.random.default_rng(4)
    p, y, week = rng.random(600), rng.random(600) < 0.5, np.arange(600) // 60
    pick = np.array([np.arange(10), np.r_[np.zeros(5, int), np.arange(5, 10)]])
    got = study.auc_draws(p, y, week, pick)
    assert got[0] == pytest.approx((p[y][:, None] > p[~y][None]).mean()) and got[1] == pytest.approx(got[0])
    drawn = np.concatenate([np.flatnonzero(week == w) for w in pick[1]])
    a, b = p[drawn], y[drawn]
    assert got[2] == pytest.approx((a[b][:, None] > a[~b][None]).mean())


@pytest.mark.parametrize("arm", ["TREES", "LINE"])
def test_the_model_learns_only_from_closed_outcomes_and_is_symmetric(arm):
    rng = np.random.default_rng(6)
    n = 40000
    now = np.linspace(study.START, study.FOLDS[2], n).astype("int64") // study.model.BAR_NS * study.model.BAR_NS
    x = rng.normal(0, 1, (n, 2))
    side = np.where(rng.random(n) < 1 / (1 + np.exp(-x[:, 0])), 1, -1)
    side[now >= study.FOLDS[1] - 288 * study.model.BAR_NS] *= -1  # outcomes that must not be seen
    study._SHARED.update(now=now, flow=x, columns=["delta_1h", "volume_1h"], base=dict(Q=np.full(n, 0.5)), Q=(side, 12))
    at, p = study._forecast(("Q", arm, False, 1))
    assert now[at].min() >= study.FOLDS[1] and np.corrcoef(p, x[at, 0])[0, 1] > 0.8
    study._SHARED["flow"] = x * [-1, 1]
    side_turned = -side
    study._SHARED["Q"] = side_turned, 12
    assert np.corrcoef(study._forecast(("Q", arm, False, 1))[1], 1 - p)[0, 1] > 0.99


def test_only_a_real_gain_counts():
    rng = np.random.default_rng(8)
    now = np.arange(study.FOLDS[0], study.FOLDS[-1], 6 * study.model.BAR_NS)
    side, week = rng.choice([-1, 1], len(now)), (now // 10**9 // 86400 + 3) // 7
    noise = rng.normal(0, 1, len(now))
    p = {v: 1 / (1 + np.exp(-(g * side + noise))) for v, g in dict(TODAY=0.05, TREES=0.25, LINE=0.05, SHAM_TREES=0.05, SHAM_LINE=0.05).items()}
    assert study.judge(p, side, np.ones(len(now), bool), now, week)["helps"] == {"TREES": True, "LINE": False}
