"""Boosted trees: honest answers, nothing from the future, brakes that work, and direction judged against luck. The parked trades too."""

from dataclasses import replace
import os

import numpy as np
import pandas as pd
import pytest

from gx1.gbdt import evaluate, importance, labels, trades
from gx1.gbdt.config import Config, Horizon
from gx1.gbdt.models import Slope, Trees
from gx1.gbdt.splits import purged_walk_forward


def tape(mid, spread=0.0, start="2020-01-06"):
    """Bars whose four prices are the given row of (open, high, low, close)."""
    mid = np.asarray(mid, float)
    out = pd.DataFrame(dict(time=pd.date_range(start, periods=len(mid), freq="5min", tz="UTC")))
    for side, move in (("bid", -spread / 2), ("ask", spread / 2)):
        for j, part in enumerate(("open", "high", "low", "close")):
            out[f"{side}_{part}"] = mid[:, j] + move
    return out


def walk(n=3000, seed=1, spread=0.3):
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(rng.normal(0, 1, n))
    open_ = np.r_[2000, close[:-1]]
    return tape(np.c_[open_, np.maximum(open_, close) + rng.random(n), np.minimum(open_, close) - rng.random(n), close], spread)


def with_mid(bars):
    mid = {p: (bars[f"bid_{p}"] + bars[f"ask_{p}"]) / 2 for p in ("open", "high", "low", "close")}
    return bars.assign(**mid, volume=np.arange(len(bars)) % 97 + 5)


def slow(bars, atr, take, stop, length, side, cost):
    """The same rule written the long way, straight from the quotes."""
    a, b = ("ask", "bid") if side > 0 else ("bid", "ask")
    out = []
    for i in range(len(bars) - length):
        paid, risk = bars[f"{a}_open"][i + 1], stop * atr[i]
        top, floor = paid + side * take * atr[i], paid - side * risk
        got = None
        for k in range(i + 1, i + length + 1):
            good, bad = (bars[f"{b}_high"][k], bars[f"{b}_low"][k]) if side > 0 else (bars[f"{b}_low"][k], bars[f"{b}_high"][k])
            if side * (bad - floor) <= 0:
                start = bars[f"{b}_open"][k]
                got = (0, start if side * (start - floor) < 0 else floor, k)
            elif side * (good - top) >= 0:
                got = (1, top, k)
            if got:
                break
        hit, price, k = got or (0, bars[f"{b}_close"][i + length], i + length)
        out.append((hit, (side * (price - paid) - cost) / risk, k))
    return np.array(out)


@pytest.mark.parametrize("side", [1, -1])
def test_barriers_equal_a_slow_recount_from_the_quotes(side):
    bars, how = walk(400), (1.5, 1.0, 12)
    atr = np.full(400, 2.0)
    got, want = trades.triple_barrier(bars, atr, *how, side, 0.1), slow(bars, atr, *how, side, 0.1)
    n = len(want)
    assert got.known[:n].all() and not got.known[n:].any() and 0.1 < got.hit[:n].mean() < 0.9
    np.testing.assert_array_equal(got.hit[:n], want[:, 0])
    np.testing.assert_allclose(got.r[:n], want[:, 1], atol=1e-9)
    np.testing.assert_array_equal(got.last[:n], want[:, 2])


def test_stop_counts_when_both_limits_are_in_one_bar_and_gaps_cost_more():
    flat, both, gap = [100, 100, 100, 100], [100, 102, 98, 100], [96, 97, 95, 96]
    how, atr = (1.0, 1.0, 3), np.ones(8)
    one = trades.triple_barrier(tape([flat, flat, both] + [flat] * 5), atr, *how, 1)
    assert one.hit[0] == 0 and one.r[0] == pytest.approx(-1)
    two = trades.triple_barrier(tape([flat, flat, gap] + [flat] * 5), atr, *how, 1)
    assert two.r[0] == pytest.approx(-4)
    assert trades.triple_barrier(tape([flat, flat, gap] + [flat] * 5), atr, *how, -1).r[0] == pytest.approx(1)


def test_a_dead_market_loses_exactly_the_spread_and_cost():
    bars = tape([[100, 100, 100, 100]] * 40, spread=0.4)
    for side in (1, -1):
        o = trades.triple_barrier(bars, np.full(40, 2.0), 1.0, 1.0, 12, side, 0.1)
        np.testing.assert_allclose(o.r[o.known], -0.25)


def test_answers_over_a_weekend_are_left_out_and_over_the_daily_break_are_not():
    bars = tape([[100, 100, 100, 100]] * 60)
    for pause, known in ((pd.Timedelta(hours=1), True), (pd.Timedelta(hours=49), False)):
        b = bars.copy()
        b.loc[30:, "time"] += pause
        assert labels.direction(with_mid(b), np.ones(60), Horizon(12, 1.0)).known[25] == known


def test_uniqueness_is_one_alone_and_shared_when_labels_overlap():
    n = 50
    known = np.zeros(n, bool)
    known[[0, 20, 21]] = True
    last = np.arange(n)
    last[[0, 20, 21]] = 10, 30, 31
    w = labels.uniqueness(labels.Direction(np.zeros(n), np.zeros(n), last, known))
    assert w[0] == pytest.approx(1) and w[20] == pytest.approx((1 + 9 / 2) / 10) and w[21] == pytest.approx((1 + 9 / 2) / 10)


def test_no_answer_reaches_into_a_later_part():
    cfg = replace(Config(), first_test="2016-01-01", end="2017-01-01")
    time = pd.Series(pd.date_range("2013-06-01", "2016-12-31", freq="5min", tz="UTC"))
    folds, seen = list(purged_walk_forward(time, cfg)), []
    assert len(folds) == 6
    for f in folds:
        parts = [f.fit, f.tune, f.calibrate, f.test]
        for a, b in zip(parts, parts[1:]):
            assert a[-1] + cfg.longest + cfg.embargo < b[0] and b[0] - a[-1] <= cfg.longest + cfg.embargo + 1
        assert (time[f.test[0]] - time[f.fit[0]]).days in (730, 731)
        seen.append(f.test)
    seen = np.concatenate(seen)
    assert (np.diff(seen) == 1).all() and time[seen[0]] == pd.Timestamp("2016-01-01", tz="UTC") and seen[-1] == len(time) - 1


def sample(n, seed, strength=1.2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12)).astype(np.float32)
    x[:, 3] = x[:, 2] + 0.01 * rng.normal(size=n)  # a near copy
    chance = 1 / (1 + np.exp(-strength * (x[:, 0] + 0.7 * x[:, 2])))
    return x, (rng.random(n) < chance).astype(float), np.ones(n)


@pytest.mark.parametrize("kind", ["LIGHTGBM", "CATBOOST"])
def test_models_find_a_planted_signal_give_true_shap_and_true_probabilities(kind):
    if kind == "CATBOOST":
        pytest.importorskip("catboost")
    cfg = Config()
    m = Trees(kind, cfg).fit(*sample(9000, 1), *sample(3000, 2))
    x, y, w = sample(6000, 3)
    score = m.score(x)
    s = m.shap(x)
    assert s.shape == x.shape
    np.testing.assert_allclose(np.ptp(score - s.sum(1)), 0, atol=1e-4)  # SHAP adds up to the forecast, apart from one constant
    p = Slope().fit(m.score(sample(6000, 4)[0]), sample(6000, 4)[1], w).chance_up(score)
    top = p > np.quantile(p, 0.9)
    assert abs(p[top].mean() - y[top].mean()) < 0.03 and y[top].mean() > 0.85
    rng = np.random.default_rng(5)
    chosen = importance.choose([importance.shap_share(m, x)], [importance.permutation(m, x, y, w, rng)], x, 2, 0.9)
    assert chosen[0] == 0 and chosen[1] in (2, 3)


def _threads_after_a_catboost_fit(seed):
    m = Trees("CATBOOST", Config()).fit(*sample(3000, seed), *sample(1000, seed + 1))
    m.shap(sample(500, 3)[0])
    return len(os.listdir("/proc/self/task")), tuple(os.sched_getaffinity(0))


def test_each_worker_keeps_to_one_core_and_a_few_threads():
    pytest.importorskip("catboost")
    from gx1.gbdt.pipeline import seated

    with seated(2) as pool:
        got = list(pool.map(_threads_after_a_catboost_fit, [1, 5, 9, 13]))
    assert all(threads <= 3 and len(cores) == 1 for threads, cores in got)


def test_a_model_that_was_wrong_gives_no_calls_and_a_rising_quarter_gives_no_belief_in_up():
    rng = np.random.default_rng(1)
    score = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(score))).astype(float)
    s = Slope().fit(score, y, np.ones(4000))
    assert s.slope == 0
    c = s.chance_up(score)
    assert (c == 0.5).all() and not evaluate.calls(c, np.quantile(np.abs(c - 0.5), 0.9)).any()
    rising = (rng.random(4000) < 0.8).astype(float)
    assert Slope().fit(score, rising, np.ones(4000)).chance_up(np.zeros(1))[0] == 0.5


def test_direction_equals_the_answer_of_todays_model_and_a_slow_recount():
    from gx1.audit import longer_horizon_study_v1 as horizons
    from gx1.gbdt import data

    bars = with_mid(walk(4000))
    atr, how = data.atr(bars), Horizon(48, 1.5)
    got = labels.direction(bars, atr, how)
    want, resolved = horizons.first_reach(bars, 48, 1.5)
    assert (got.known == resolved).all() and 0.3 < (got.side[got.known] != 0).mean() < 1
    np.testing.assert_array_equal(got.side[got.known], want[got.known])
    for i in np.flatnonzero(got.known)[::97]:
        c = bars.close[i]
        up, down = (next((k for k in range(i + 1, i + 49) if f(k)), 10**9) for f in (lambda k: bars.high[k] >= c + 1.5 * atr[i], lambda k: bars.low[k] <= c - 1.5 * atr[i]))
        side = int(up < down) - int(down < up)
        assert got.side[i] == side and got.last[i] == min(up, down, i + 48)
        assert got.later[i] == (side or np.sign(bars.close[i + 48] - c))


def test_the_page_counts_right_calls_against_luck_and_first_calls_only_once():
    call, side = np.array([1, 1, -1, 0, -1, 1]), np.array([1, -1, -1, 1, 0, 1])
    later, year = np.array([1, -1, -1, 1, 1, 1]), np.full(6, 2020)
    by_luck = evaluate.luck(call, side, year)
    assert by_luck.tolist() == pytest.approx([0.6, 0.6, 0.4, 0.4, 0.4, 0.6])
    p = evaluate.page(call, side, later, by_luck, np.arange(6))
    assert (p["calls"], p["decided"], p["right"], p["right_all"]) == (5, 4, 0.75, 0.6) and p["over_luck"] == pytest.approx(0.2)
    first = evaluate.first_of_run(np.array([0, 1, 5, 30, 31]), np.array([1, 1, -1, 1, -1]), 12)
    assert first.tolist() == [True, False, True, True, True]
    assert evaluate.calls(np.array([0.7, 0.4, 0.55]), 0.06).tolist() == [1, -1, 0]


def test_trades_never_overlap_and_the_money_page_counts_right():
    rows, side = np.arange(10), np.array([0, 1, 1, 0, -1, 1, 0, 0, 1, 0])
    assert np.flatnonzero(trades.one_at_a_time(rows, side, rows + 3)).tolist() == [1, 4, 8]
    p = trades.page(np.array([1.0, -1, -1, 2]), np.array([1, 0, 0, 1]), np.arange(4))
    assert (p["expectancy_r"], p["max_drawdown_r"], p["profit_factor"], p["take_profit_first"]) == (0.25, 2.0, 1.5, 0.5)

def test_fields_hold_no_price_level_and_never_look_ahead():
    from gx1.gbdt import data

    bars = walk(30000)
    mid = pd.DataFrame({p: (bars[f"bid_{p}"] + bars[f"ask_{p}"]) / 2 for p in ("open", "high", "low", "close")}).assign(time=bars.time, volume=np.arange(30000) % 97 + 5)
    whole = data.fields(mid)
    assert whole.shape[1] == 61
    prices = ["open", "high", "low", "close"]
    twice = mid.copy()
    twice[prices] *= 2
    np.testing.assert_allclose(data.fields(twice).iloc[20000:], whole.iloc[20000:], atol=2e-3, equal_nan=True)
    cut = data.fields(mid.iloc[:25000])
    np.testing.assert_allclose(cut.iloc[-1], whole.iloc[24999], atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(data.atr(mid.iloc[:25000])[-1], data.atr(mid)[24999])


def small(tmp_path, monkeypatch, bars):
    from gx1.gbdt import data, pipeline

    cfg = replace(Config(), first_test="2020-07-01", end="2020-08-01", train_months=3, tune_months=1, calibrate_months=1, test_months=1, every=2,
                  lightgbm=dict(Config().lightgbm, n_estimators=80, learning_rate=0.1), catboost=dict(Config().catboost, iterations=80, learning_rate=0.1), horizons={"1h": Horizon(12, 0.75)})
    monkeypatch.setattr(data, "load", lambda end: bars)
    monkeypatch.setattr(pipeline, "WARMUP", 15000)

    def older(answers, years):  # a rival that tosses a coin
        rows, rng = np.arange(15000, len(bars)), np.random.default_rng(9)
        return {"1h": pd.DataFrame(dict(row=rows, up=rng.random(len(rows)), call=rng.choice([-1, 0, 1], len(rows), p=[0.05, 0.9, 0.05]).astype(np.int8)))}

    tmp_path.mkdir(exist_ok=True)
    return pipeline.walk(cfg, 1, tmp_path, older), pd.read_parquet(tmp_path / "FORECASTS_1h.parquet")


def test_the_whole_walk_finds_nothing_in_a_coin_toss_market(tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    bars = with_mid(walk(60000, spread=0.0))
    got, told = small(tmp_path, monkeypatch, bars)
    pages = got["results"]["1h"]
    assert got["folds"] == 1 and set(pages) == {f"{k}_{s}" for k in ("LIGHTGBM", "CATBOOST", "BOTH") for s in ("ALL", "CHOSEN")} | {"TODAY"}
    for r in pages.values():
        assert 0.44 < r["auc"] < 0.56 and 0.44 < r["every_bar"]["right"] < 0.56 and r["first_calls"]["calls"] <= r["surest"]["calls"]
    assert not got["verdict"]["1h"]["BETTER_THAN_TODAY"]
    assert bars.time[told.row.min()] == pd.Timestamp("2020-07-01", tz="UTC") and len(got["fields"]["1h"]) == 61


def test_the_whole_walk_finds_a_direction_that_is_there(tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    rng, n = np.random.default_rng(4), 60000
    drift = np.repeat(rng.choice([-0.35, 0.35], n // 48 + 1), 48)[:n]  # four hours with a wind from one side
    close = 5000 + np.cumsum(drift + rng.normal(0, 1, n))
    open_ = np.r_[5000, close[:-1]]
    bars = with_mid(tape(np.c_[open_, np.maximum(open_, close) + rng.random(n), np.minimum(open_, close) - rng.random(n), close]))
    got, _ = small(tmp_path, monkeypatch, bars)
    best = got["results"]["1h"]["BOTH_CHOSEN"]
    assert best["surest"]["right"] > 0.65 and best["auc"] > 0.57 and best["against_today"]["low"] > 0 and got["verdict"]["1h"]["BETTER_THAN_TODAY"]

def test_sealed_prices_cannot_be_asked_for(tmp_path, monkeypatch):
    from gx1.gbdt import pipeline

    monkeypatch.setattr("sys.argv", ["pipeline", "--out", str(tmp_path / "x"), "--end", "2026-08-01"])
    with pytest.raises(SystemExit, match="SEALED_PRICES"):
        pipeline.main()
