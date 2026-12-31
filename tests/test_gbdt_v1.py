"""Boosted trees: honest answers, nothing from the future, brakes that work, and direction judged against luck. The parked trades too."""

from dataclasses import replace
import os

import numpy as np
import pandas as pd
import pytest

from gx1.gbdt import evaluate, importance, labels, trades
from gx1.gbdt.config import Config, Horizon
from gx1.gbdt.models import Ranks, Slope, Trees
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
    assert labels.fade([0, 36, 72], 36).tolist() == [1, 0.5, 0.25]
    assert w[0] == pytest.approx(1) and w[20] == pytest.approx((1 + 9 / 2) / 10) and w[21] == pytest.approx((1 + 9 / 2) / 10)


@pytest.mark.parametrize("months, days", [(24, (730, 731)), (60, (1826, 1827))])
def test_no_answer_reaches_into_a_later_part(months, days):
    cfg = replace(Config(), first_test="2016-01-01", end="2017-01-01", train_months=months)
    time = pd.Series(pd.date_range("2010-06-01", "2016-12-31", freq="5min", tz="UTC"))
    folds, seen = list(purged_walk_forward(time, cfg)), []
    assert len(folds) == 6
    for f in folds:
        parts = [f.fit, f.tune, f.calibrate, f.test]
        for a, b in zip(parts, parts[1:]):
            assert a[-1] + cfg.longest + cfg.embargo < b[0] and b[0] - a[-1] <= cfg.longest + cfg.embargo + 1
        assert (time[f.test[0]] - time[f.fit[0]]).days in days
        seen.append(f.test)
    seen = np.concatenate(seen)
    assert (np.diff(seen) == 1).all() and time[seen[0]] == pd.Timestamp("2016-01-01", tz="UTC") and seen[-1] == len(time) - 1


def test_twins_leave_one_and_strangers_stay():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 4000))
    near = lambda v, s: v + s * rng.normal(size=4000)  # noqa: E731
    x = np.c_[near(a, 0.5), a, near(a, 0.5), b, np.exp(b), rng.normal(size=4000)]
    kept = importance.without_twins(x, 0.85)
    assert kept.tolist() == [1, 3, 5]  # the middle one stands for its group, and a bent copy is still a copy
    corr = importance.rank_correlation(x[:, kept])
    assert (corr[~np.eye(3, dtype=bool)] < 0.85).all()


def sample(n, seed, strength=1.2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12)).astype(np.float32)
    return x, (rng.random(n) < 1 / (1 + np.exp(-strength * (x[:, 0] + 0.7 * x[:, 2])))).astype(float), np.ones(n)


@pytest.mark.parametrize("kind", ["LIGHTGBM", "CATBOOST"])
def test_models_find_a_planted_signal_with_true_shap_and_true_probabilities(kind):
    if kind == "CATBOOST":
        pytest.importorskip("catboost")
    m = Trees(kind, Config()).fit(*sample(9000, 1), *sample(3000, 2))
    x, y, w = sample(6000, 3)
    score = m.score(x)
    np.testing.assert_allclose(np.ptp(score - m.shap(x).sum(1)), 0, atol=1e-4)  # SHAP adds up to the forecast, apart from one constant
    assert set(np.argsort(-importance.shap_share(m, x, w))[:2]) == {0, 2} == set(np.argsort(-importance.missed(m, x, y, w, np.random.default_rng(1)))[:2])
    before = sample(6000, 4)
    scale = Ranks(m.score(before[0]))
    p = Slope().fit(scale(m.score(before[0])) - 0.5, before[1], w).chance_up(scale(score) - 0.5)
    top = p > np.quantile(p, 0.9)
    assert abs(p[top].mean() - y[top].mean()) < 0.05 and y[top].mean() > 0.85


def test_ranks_give_a_loud_and_a_quiet_model_the_same_say():
    rng = np.random.default_rng(1)
    loud, quiet = rng.normal(0, 1, 4000), rng.normal(0, 0.05, 4000)
    a, b = Ranks(loud)(loud), Ranks(quiet)(quiet)
    both = (a + b) / 2
    assert np.corrcoef(both, a)[0, 1] == pytest.approx(np.corrcoef(both, b)[0, 1], abs=0.02) and np.corrcoef((loud + quiet) / 2, loud)[0, 1] > 0.99
    np.testing.assert_allclose(Ranks(loud)(-loud), 1 - a, atol=1e-12)
    assert Ranks(loud)(np.zeros(1))[0] == 0.5 and (Ranks(np.zeros(9))(np.zeros(3)) == 0.5).all()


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


def test_catboost_starts_no_threads_of_its_own_and_the_model_is_the_same():
    """It once started 18 after every fit, and hung when the guarded runner had no threads left."""
    catboost = pytest.importorskip("catboost")
    from threading import Event, Thread

    from gx1.models import hundred_pips

    learn, tune, cfg = sample(3000, 1), sample(1000, 2), Config()
    most, stop = [0], Event()

    def look():
        while not stop.is_set():
            most[0] = max(most[0], len(os.listdir("/proc/self/task")))

    eye = Thread(target=look)
    eye.start()
    before = len(os.listdir("/proc/self/task"))
    try:
        for _ in range(3):
            m = Trees("CATBOOST", cfg).fit(*learn, *tune)
            m.shap(tune[0])
            hundred_pips.scores("CATBOOST", dict(learning_rate=0.05, depth=3), learn[0], learn[1] - 0.5, [tune[0]])
    finally:
        stop.set()
        eye.join()
    assert most[0] <= before + 1
    free = catboost.CatBoostClassifier(**cfg.catboost, random_seed=cfg.seed, thread_count=1, verbose=False, allow_writing_files=False)
    free.fit(catboost.Pool(learn[0], learn[1], weight=learn[2]), eval_set=catboost.Pool(tune[0], tune[1], weight=tune[2]), early_stopping_rounds=cfg.patience)
    np.testing.assert_array_equal(m.score(tune[0]), free.predict(tune[0], prediction_type="RawFormulaVal"))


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


def test_every_moment_has_an_answer_when_the_end_counts():
    from gx1.gbdt import data

    bars, how = with_mid(walk(4000)), Horizon(12, 0.75)
    atr = data.atr(bars)
    first, end = (labels.direction(bars, atr, how, k) for k in ("FIRST", "END"))
    quiet = first.known & (first.side == 0)
    assert quiet.sum() > 500 and (end.known == first.known).all() and (end.side[quiet] != 0).mean() > 0.99
    i = np.flatnonzero(end.known)
    move = (bars.close.to_numpy()[i + 12] - bars.close.to_numpy()[i]) / atr[i]
    np.testing.assert_allclose(end.move[i], move)
    np.testing.assert_array_equal(end.side[i], np.sign(move))
    assert (end.last[i] == i + 12).all() and np.isnan(end.move[~end.known]).all()
    w = labels.weights(end, replace(Config(), overlap_weights=False, answer="MOVE"))
    np.testing.assert_allclose(w[i], np.minimum(np.abs(move), 3))
    assert (w[~end.known] == 0).all() and (labels.weights(end, replace(Config(), overlap_weights=False))[i] == 1).all()


def test_big_moves_one_way_and_small_ones_the_other_are_no_direction():
    """The trap: right in every decided case, and still worth nothing over all calls."""
    move = np.tile([3.0, -1.0, -1.0, -1.0], 200)
    side, call, k = np.where(move > 2, 1, 0), np.ones(800, int), np.arange(800) // 8
    p = evaluate.page(call, side, np.sign(move).astype(int), np.full(800, 0.5), k, k)
    m = evaluate.moved(call, move, np.full(800, 2020), k, k)
    assert p["right"] == 1 and p["right_all"] == 0.25 == m["right"] and m["mean"] == 0 == m["over_drift"] and m["median"] == -1


def test_the_page_counts_right_calls_against_luck_and_first_calls_only_once():
    call, side = np.array([1, 1, -1, 0, -1, 1]), np.array([1, -1, -1, 1, 0, 1])
    later, year = np.array([1, -1, -1, 1, 1, 1]), np.full(6, 2020)
    by_luck = evaluate.luck(call, side, year)
    assert by_luck.tolist() == pytest.approx([0.6, 0.6, 0.4, 0.4, 0.4, 0.6])
    p = evaluate.page(call, side, later, by_luck, np.arange(6), np.arange(6))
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


def small(tmp_path, monkeypatch, bars, **change):
    from gx1.gbdt import data, pipeline

    cfg = replace(Config(), first_test="2020-07-01", end="2020-08-01", train_months=3, tune_months=1, calibrate_months=1, test_months=1, every=2,
                  lightgbm=dict(Config().lightgbm, n_estimators=80, learning_rate=0.1), catboost=dict(Config().catboost, iterations=80, learning_rate=0.1), horizons={"1h": Horizon(12, 0.75)}, **change)
    monkeypatch.setattr(data, "load", lambda end: bars)
    monkeypatch.setattr(pipeline, "WARMUP", 15000)

    def older(answers, bars, surest):  # a rival that tosses a coin
        rows, rng = np.arange(15000, len(bars)), np.random.default_rng(9)
        return {"1h": pd.DataFrame(dict(row=rows, up=rng.random(len(rows)), **{pipeline.level(s): rng.choice([-1, 0, 1], len(rows), p=[s / 2, 1 - s, s / 2]).astype(np.int8) for s in surest}))}

    tmp_path.mkdir(exist_ok=True)
    return pipeline.walk(cfg, 1, tmp_path, older), pd.read_parquet(tmp_path / "FORECASTS_1h.parquet")


def test_the_whole_walk_finds_nothing_in_a_coin_toss_market(tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    bars = with_mid(walk(60000, spread=0.0))
    got, told = small(tmp_path, monkeypatch, bars)
    pages = got["results"]["1h"]
    assert got["folds"] == 1 and set(pages) == {"LIGHTGBM", "CATBOOST", "BOTH", "TODAY"}
    for r in pages.values():
        assert 0.44 < r["auc"] < 0.56 and 0.44 < r["every_bar"]["right"] < 0.56 and r["top10"]["first_calls"]["calls"] <= r["top10"]["all"]["calls"]
    assert not got["verdict"]["1h"]["better_than_today"] and not got["verdict"]["1h"]["EARNS_AFTER_SPREAD"]
    assert all(r["top10"]["net"]["2016-2021"]["left_ci"][0] < 0 for r in pages.values()) and {"gbdt/pipeline.py", "labels/net_move.py", "judge/net_move.py", "models/native_m5_selective_direction_v1.py", "models/native_m5_selective_direction_v2.py", "features/new_york.py"} <= set(got["source"])
    with pytest.raises(ValueError, match="LEARNS_A_SIDE"):
        small(tmp_path / "move", monkeypatch, bars, target="MOVE")
    assert bars.time[told.row.min()] == pd.Timestamp("2020-07-01", tz="UTC") and len(got["fields"]["1h"]) == 61


def windy(n=60000):
    """Four hours at a time with a wind from one side."""
    rng = np.random.default_rng(4)
    drift = np.repeat(rng.choice([-0.35, 0.35], n // 48 + 1), 48)[:n]
    close = 5000 + np.cumsum(drift + rng.normal(0, 1, n))
    open_ = np.r_[5000, close[:-1]]
    return with_mid(tape(np.c_[open_, np.maximum(open_, close) + rng.random(n), np.minimum(open_, close) - rng.random(n), close]))


@pytest.mark.parametrize("answer", ["END", "MOVE"])
def test_the_whole_walk_finds_the_wind_when_every_moment_counts(tmp_path, monkeypatch, answer):
    pytest.importorskip("catboost")
    got, _ = small(tmp_path, monkeypatch, windy(), answer=answer, overlap_weights=False)
    best = got["results"]["1h"]["BOTH"]["top10"]
    assert best["all"]["right"] == best["moved"]["all"]["right"] > 0.62 and best["moved"]["all"]["over_drift_95"][0] > 0.1 and best["against_today"]["low"] > 0
    assert best["all"]["decided"] > 0.99 * best["all"]["calls"]


@pytest.mark.parametrize("months", [3, 4])
def test_the_whole_walk_finds_a_direction_that_is_there(tmp_path, monkeypatch, months):
    pytest.importorskip("catboost")
    got, _ = small(tmp_path, monkeypatch, windy(), **({} if months == 3 else dict(overlap_weights=False, twins=1.01, keep=61)))
    best = got["results"]["1h"]["BOTH"]
    assert best["top10"]["all"]["right"] > 0.65 and best["auc"] > 0.57 and best["top10"]["against_today"]["low"] > 0 and got["verdict"]["1h"]["better_than_today"]
    assert best["top10"]["net"]["2016-2021"]["left_ci"][0] > 0 and not got["verdict"]["1h"]["EARNS_AFTER_SPREAD"]  # one month can never pass
    assert best["top2"]["share_called"] < best["top5"]["share_called"] < best["top10"]["share_called"] < 0.25
    assert sum(f["chosen"] == 1 for f in got["fields"]["1h"]) == (Config().keep if months == 3 else 61)


def test_nothing_in_the_test_period_can_change_fields_limits_or_earlier_calls(tmp_path, monkeypatch):
    """The strongest check for leaks: replace the later half of the test period with another market and compare."""
    pytest.importorskip("catboost")
    bars = windy()
    half = int((bars.time < pd.Timestamp("2020-07-12", tz="UTC")).sum())
    other, late = bars.copy(), with_mid(walk(len(bars) - half, 77, 0.9))
    cols = [c for c in bars.columns if c != "time"]
    other.loc[half:, cols] = late[cols].to_numpy()
    (one, a), (two, b) = (small(tmp_path / k, monkeypatch, m) for k, m in (("a", bars), ("b", other)))
    chosen = [{f["field"] for f in r["fields"]["1h"] if f["chosen"]} for r in (one, two)]
    assert chosen[0] == chosen[1] and len(chosen[0]) == Config().keep
    assert not a[a.row >= half].reset_index(drop=True).equals(b[b.row >= half].reset_index(drop=True))
    a, b = (t[t.row < half].reset_index(drop=True) for t in (a, b))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) > 1000 and (a.top10 != 0).any()


def test_variants_change_what_they_say_and_locked_changes_nothing():
    from gx1.gbdt.config import VARIANTS, variant

    base, trees, fields = Config(), {"lightgbm", "catboost"}, {"twins", "keep"}
    changed = {name: {k for k, v in variant(base, name).as_dict().items() if v != base.as_dict()[k]} for name in VARIANTS}
    assert changed == dict(LOCKED=set(), EVEN_WEIGHTS={"overlap_weights"}, DEEPER=trees, ALL_61=fields, ALL_THREE={"overlap_weights"} | trees | fields, MOVE_FADED={"overlap_weights", "most_rows", "answer"} | trees | fields,
                           **{k: {"overlap_weights", "half_life_months", "most_rows", "answer", "others"} | trees | fields for k in ("MOVE_OTHERS", "MOVE_OTHERS_LATE")},
                           **{k: {"overlap_weights", "half_life_months", "most_rows"} | trees | fields | more for k, more in (("LIKE_TODAY", set()), ("END", {"answer"}), ("MOVE", {"answer"}))})


def test_sealed_prices_cannot_be_asked_for(tmp_path, monkeypatch):
    from gx1.gbdt import pipeline

    monkeypatch.setattr("sys.argv", ["pipeline", "--out", str(tmp_path / "x"), "--train-months", "24", "--end", "2026-08-01"])
    with pytest.raises(SystemExit, match="SEALED_PRICES"):
        pipeline.main()


def test_a_length_of_time_todays_model_does_not_know_is_judged_without_it(tmp_path, monkeypatch):
    from gx1.gbdt import pipeline
    from gx1.gbdt.config import HORIZONS

    seen = {}
    monkeypatch.setattr(pipeline, "walk", lambda cfg, workers, out, **_: seen.update(cfg=cfg) or dict(results={}, verdict={}, seconds=0))
    monkeypatch.setattr("sys.argv", ["pipeline", "--out", str(tmp_path / "new"), "--train-months", "0", "--variant", "MOVE", "--horizons", "30m", "2h"])
    pipeline.main()
    assert list(seen["cfg"].horizons) == ["30m", "2h"] and seen["cfg"].longest == 24 and seen["cfg"].answer == "MOVE"
    assert Config().horizons == {h: HORIZONS[h] for h in ("1h", "4h")}
    good = {p: dict(longest_hole_days=3.0, tested_share=1.0, years_with_calls=n, weeks_by_weight=200.0, left_atr=0.02, left_ci=(0.01, 0.03)) for p, n in (("2016-2026H1", 11), ("2022-2026H1", 5), ("2016-2021", 6))}
    assert pipeline.verdict(dict(net=good), None) == dict(EARNS_AFTER_SPREAD=True, better_than_today=False)
    assert pipeline.verdict(dict(net=good), dict(low=-0.1)) == dict(EARNS_AFTER_SPREAD=True, better_than_today=False)  # today's model is information only


def test_the_walk_uses_a_market_that_knows_and_gains_nothing_from_the_same_market_late(tmp_path, monkeypatch):
    """The wind in gold is hidden from the 61 fields here, but the euro moves with it."""
    pytest.importorskip("catboost")
    from gx1.features import outside_markets_v1 as outside

    rng, n = np.random.default_rng(6), 60000
    wind = np.repeat(rng.choice([-0.4, 0.4], n // 24 + 1), 24)[:n]
    close = 5000 + np.cumsum(np.r_[np.zeros(12), wind[:-12]] + rng.normal(0, 1, n))
    open_ = np.r_[5000, close[:-1]]
    bars = with_mid(tape(np.c_[open_, np.maximum(open_, close) + rng.random(n), np.minimum(open_, close) - rng.random(n), close]))
    ends = outside.gold_hours(bars).index
    noise = {k: pd.Series(np.cumsum(rng.normal(0, 1e-3, len(ends))), ends) for k in outside.MARKETS.values()}
    hourly = wind[: len(ends) * 12].reshape(-1, 12).mean(1)
    noise["EUR_USD"] = pd.Series(np.cumsum(hourly * 1e-2 + rng.normal(0, 1e-3, len(ends))), ends)
    monkeypatch.setattr(outside, "load", lambda name: (noise[name], "sha"))
    how = dict(answer="MOVE", overlap_weights=False, twins=1.01, keep=999)
    right = {}
    for when in ("", "NOW", "LATE"):
        got, _ = small(tmp_path / (when or "none"), monkeypatch, bars, others=when, **how)
        assert len(got["fields"]["1h"]) == (87 if when else 61)
        right[when] = got["results"]["1h"]["BOTH"]["auc"]
    assert right["NOW"] > max(right[""], right["LATE"]) + 0.03


def test_other_markets_upside_down_are_the_turned_fields(monkeypatch):
    from gx1.features import outside_markets_v1 as outside
    from gx1.gbdt import data

    bars, rng = with_mid(walk(20000)), np.random.default_rng(3)
    ends = outside.gold_hours(bars).index
    world = {k: pd.Series(np.cumsum(rng.normal(0, 1e-3, len(ends))), ends) for k in outside.MARKETS.values()}
    monkeypatch.setattr(outside, "load", lambda name: (world[name], "sha"))
    a = data.others(bars)
    flipped = bars.assign(**{p: 4e6 / bars[q] for p, q in (("open", "open"), ("high", "low"), ("low", "high"), ("close", "close"))})
    world.update({k: -s for k, s in world.items()})
    pd.testing.assert_frame_equal(data.others(flipped), data.turned_others(a), atol=1e-3)
    assert a.shape[1] == 26


@pytest.mark.parametrize("kind", ["LIGHTGBM", "CATBOOST"])
def test_a_model_of_the_move_tells_the_move_and_its_shap_adds_up(kind):
    if kind == "CATBOOST":
        pytest.importorskip("catboost")
    rng, cfg = np.random.default_rng(2), replace(Config(), target="MOVE")
    x = rng.normal(size=(14000, 5)).astype(np.float32)
    y, w = 0.6 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(size=14000), np.ones(14000)
    m = Trees(kind, cfg).fit(x[:9000], y[:9000], w[:9000], x[9000:12000], y[9000:12000], w[9000:12000])
    told = m.score(x[12000:])
    assert np.corrcoef(told, 0.6 * x[12000:, 0] - 0.3 * x[12000:, 1])[0, 1] > 0.95 and 0.7 < np.polyfit(told, y[12000:], 1)[0] < 1.4
    np.testing.assert_allclose(np.ptp(told - m.shap(x[12000:]).sum(1)), 0, atol=1e-4)


def test_equal_scores_share_their_rank():
    up = np.array([True, False, True, False])
    assert evaluate.auc(np.zeros(4), up) == 0.5 and evaluate.auc(np.zeros(4), ~up) == 0.5  # the order of the rows decides nothing
    assert evaluate.auc(np.array([1, 0, 1, 1]), up) == 0.75 and evaluate.auc(np.array([2, 1, 3, 0]), up) == 1
    rng = np.random.default_rng(1)
    score, side = rng.integers(0, 5, 300), rng.random(300) < 0.4
    pairs = np.sign(score[side][:, None] - score[~side][None])
    assert evaluate.auc(score, side) == pytest.approx((pairs + 1).mean() / 2)


def test_older_prices_warm_up_and_are_never_learned_from():
    time = pd.Series(pd.date_range("2008-01-01", "2016-12-31", freq="1h", tz="UTC"))
    cfg = replace(Config(), first_test="2016-01-01", end="2017-01-01", train_months=0)
    assert time[next(iter(purged_walk_forward(time, cfg))).fit[0]] == pd.Timestamp("2010-01-01", tz="UTC")


def test_first_calls_when_no_call_goes_one_way_or_none_at_all():
    rows = np.arange(6)
    assert evaluate.first_of_run(rows, np.array([0, 1, 1, 0, 0, 1]), 2).tolist() == [False, True, False, False, False, True]
    assert not evaluate.first_of_run(rows, np.zeros(6, int), 2).any()
