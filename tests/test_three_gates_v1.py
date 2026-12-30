"""Fields that never meet, nothing from later, settings chosen from earlier years only, and a rule that needs all three gates."""

import numpy as np
import pandas as pd
import pytest

from gx1.features import new_york
from gx1.gbdt import data
from gx1.gbdt.splits import Fold
from gx1.setups import three_gates as tg


@pytest.fixture(scope="module")
def tape():
    rng, n = np.random.default_rng(3), 60000
    time = pd.date_range("2012-01-02", periods=2 * n, freq="5min", tz="UTC")
    time = time[(time.dayofweek < 5) & (time.hour != 22)][:n]
    close = 1500 * np.exp(np.cumsum(rng.normal(0, 4e-4, len(time))))
    open_ = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame(dict(time=time, open=open_, high=np.maximum(open_, close) + rng.random(len(time)), low=np.minimum(open_, close) - rng.random(len(time)), close=close, volume=rng.integers(10, 900, len(time)).astype(float)))
    for k in ("open", "close"):
        bars[f"bid_{k}"], bars[f"ask_{k}"] = bars[k] - 0.2, bars[k] + 0.2
    note = pd.Series(np.cumsum(rng.normal(0, 1e-4, len(time))), pd.DatetimeIndex(time) + pd.Timedelta("5min"))
    return bars, note


@pytest.fixture(scope="module")
def made(tape):
    bars, note = tape
    return tg.tasks(bars, data.atr(bars), note)


def test_no_field_is_given_to_two_models(made):
    a, b, c = (set(made[0][k].names) for k in "ABC")
    assert not a & b and not a & c and not b & c
    assert a == {"m15_over_h1", "h1_over_d1", "volume_5m", "volume_1h", "volume_4h", "ny_sin", "ny_cos", "ny_minute", "weekday"}
    assert not any(k.endswith(("_m5", "_m15", "_h1")) for k in b) and any(k.startswith("rate_") for k in b) and {"place_50d", "ema200_d1", "ema20_h4"} <= b
    assert not any(k.startswith("rate_") or k.endswith(("_h4", "_d1", "_50d")) for k in c) and {"ema20_m15", "ema200_h1", "rsi_h1", "top_turn", "floor_4h"} <= c


def test_fields_know_nothing_from_later(tape, made):
    bars, note = tape
    cut = 56000
    early = tg.tasks(bars.iloc[:cut].reset_index(drop=True), data.atr(bars.iloc[:cut].reset_index(drop=True)), note.iloc[:cut])[0]
    for k in "ABC":
        now, later = early[k].x[50000:cut], made[0][k].x[50000:cut]
        assert np.isfinite(now).mean() > 0.9
        np.testing.assert_allclose(now, later, rtol=1e-4, atol=1e-4, equal_nan=True)


def test_upside_down_gold_gives_the_turned_fields(tape, made):
    bars, note = tape
    flip = 1500.0**2 / bars[["open", "high", "low", "close"]]
    down = bars.assign(open=flip.open, high=flip.low, low=flip.high, close=flip.close)
    other = tg.tasks(down, data.atr(down), -note)[0]
    for k in "BC":
        for j, name in enumerate(made[0][k].names):
            one, two = made[0][k].z[50000:, j], other[k].x[50000:, j]
            ok = np.isfinite(one) & np.isfinite(two)
            assert ok.mean() > 0.9 and np.corrcoef(one[ok], two[ok])[0, 1] > 0.98, (k, name)


def test_danger_counts_high_and_low_after_the_next_open():
    n = 36
    bars = pd.DataFrame(dict(time=pd.date_range("2024-01-02", periods=n, freq="5min", tz="UTC"), open=100.0, high=100.0, low=100.0, close=100.0))
    bars.loc[20, "high"], bars.loc[33, "low"] = 150, 91  # the bar itself is over, and bar 33 is one too late for bar 20
    far = tg.reach(bars, np.full(n, 5.0), 12)
    assert far[19] == 10 and far[20] == 0 and far[21] == 1.8 and far[22] == 1.8 and np.isnan(far[24:]).all()


def test_clocks_and_closed_bars(tape):
    bars, _ = tape
    row, five, day = 9000, pd.Timedelta("5min"), tg.daily_atr(bars)
    quarter = tg.quarter_atr(bars)
    end = bars.time[row] + five
    seen = bars[bars.time + five <= end.floor("15min")]
    assert quarter[row] == pytest.approx(tg.wilder(seen.time.dt.floor("15min").to_numpy(), *(seen[k].to_numpy() for k in ("high", "low", "close")))[-1])
    turn = np.flatnonzero(np.diff(day[2000:]) != 0) + 2001
    assert set(new_york.local(bars.time).dt.hour[turn]) <= {17, 18, 19, 20}  # a new day is known when New York passes 17:00, or when Monday starts in this tape
    x = tg.danger_fields(bars, data.atr(bars))
    assert x.weekday.between(0, 5).all() and x.ny_minute.max() < 1440


def test_settings_come_from_earlier_years_only():
    years = np.array([2012, 2013, 2014, 2015, 2016])
    told = dict(good_later=[0.9, 0.5, 0.5, 0.5, 0.99], good_before=[0.1, 0.6, 0.6, 0.6, 0.0])
    assert tg.best_setting(told, years, 2016) == "good_before"
    with pytest.raises(RuntimeError):
        tg.best_setting(told, years, 2012)
    assert len(tg.SETTINGS) == 6 and tg.trees(tg.settings(), "large_tight").catboost["l2_leaf_reg"] == 200
    assert tg.trees(tg.settings(), "large_tight").target == "SIDE" and tg.trees(tg.settings(), "large_tight", True).target == "MOVE"


def test_skill_counts_the_size_of_a_mistake():
    y = np.array([0.1, 0.1, 0.1, -3.0])
    assert tg.skill(np.array([1.0, 1, 1, -1]), y, False) > 0.99 > 0 > tg.skill(np.array([1.0, 1, 0, 2]), y, False)
    assert tg.skill(np.zeros(4), y, False) == 0 and tg.skill(np.array([0.9, 0.2]), np.array([1.0, 0]), True) == 1


def test_the_timing_and_compass_answers_are_the_move_itself(made):
    for k, out in (("C", made[1]["1h"]), ("B", made[1]["4h"])):
        ok = out.known
        np.testing.assert_allclose(made[0][k].y[ok], np.clip(out.size[ok], -3, 3))
    assert set(np.unique(made[0]["A"].y[np.isfinite(made[0]["A"].y)])) <= {0.0, 1.0}


@pytest.fixture(scope="module")
def walked():
    rng, n = np.random.default_rng(5), 24000
    x = rng.normal(size=(n, 3)).astype(np.float32)
    size = 0.8 * x[:, 0] + rng.normal(size=n)
    ok = np.ones(n, bool)
    wild = (x[:, 1] + rng.normal(size=n) > 1).astype(float)
    way = tg.Task(x, -x, list("abc"), tg.target(size), np.abs(size) > 0.3, ok)
    made = {"A": tg.Task(x, None, list("abc"), wild, ok, ok), "B": way, "C": way}
    cfg = tg.settings()
    tg._SHARED.update(tasks=made, cfg=tg.replace(cfg, lightgbm=dict(cfg.lightgbm, n_estimators=30), catboost=dict(cfg.catboost, iterations=30)))
    folds = [Fold(name, np.arange(a), np.arange(a, a + 2000), np.arange(a + 2000, a + 5000), np.arange(a + 5000, a + 8000)) for name, a in (("2015-11-01", 10000), ("2016-01-01", 14000))]
    fits = {(i, p, s): tg.one_fit((f, p, s)) for i, f in enumerate(folds) for p in made for s in tg.SETTINGS}
    return made, folds, fits, size, wild


def test_the_rule_needs_all_three_gates(walked):
    made, folds, fits, size, wild = walked
    t, chosen, _ = tg.gates(fits, folds, made, "2016-01-01")
    assert np.array_equal(t.row, folds[1].test) and set(chosen) == {f"{p} {k}" for p in "ABC" for k in tg.pipeline.KINDS} and set(chosen["A CATBOOST"]) == {2016}
    assert 0.4 < t.green.mean() < 0.6 and wild[t.row][t.green].mean() < 0.6 * wild[t.row][~t.green].mean()
    assert 0.15 < (t.C_top20 != 0).mean() < 0.25 and 0.1 < (t.C_top15 != 0).mean() < 0.2
    all_three = tg.combined(t, "top20")["A+B+C"]
    on = all_three != 0
    assert on.any() and t.green[on].all() and (t.B_top20[on] == all_three[on]).all() and (t.C_top20[on] == all_three[on]).all()
    crossed = tg.combined(t.assign(B_top20=-t.C_top20), "top20")
    assert not crossed["B+C"].any() and not crossed["A+B+C"].any()
    assert ((all_three * size[t.row]) > 0)[on].mean() > 0.7


def test_answers_in_the_test_period_change_nothing(walked):
    made, folds, fits, *_ = walked
    y = made["C"].y.copy()
    y[folds[1].test] = -y[folds[1].test]
    tg._SHARED["tasks"] = dict(made, C=tg.replace(made["C"], y=y))
    again = {k: tg.one_fit((folds[k[0]], k[1], k[2])) if k[0] == 1 and k[1] == "C" else v for k, v in fits.items()}
    tg._SHARED["tasks"] = made
    pd.testing.assert_frame_equal(tg.gates(again, folds, made, "2016-01-01")[0], tg.gates(fits, folds, made, "2016-01-01")[0])


def test_one_call_at_a_time():
    row, call = np.arange(100, 130), np.ones(30, np.int8)
    call[13] = 0
    known = np.ones(200, bool)
    known[100] = False
    assert np.flatnonzero(tg.apart(row, call, known, 12)).tolist() == [1, 14, 26]


def test_the_light():
    n = 6000
    year, week = np.repeat([2018, 2023, 2025], n // 3), np.arange(n) // 50
    green, size = np.arange(n) % 2 == 0, np.ones(n)
    size[1::4] = -3.0  # every other red call loses three
    page = tg.light(np.arange(n), np.ones(n, np.int8), green, size, year, week)
    assert page["all"]["green"]["big_loss"] == 0 and page["all"]["red"]["big_loss"] == 0.5 and page["all"]["big_losses_stopped"] == 1 and page["all"]["calls_stopped"] == 0.5
    assert tg.light_verdict(page) == dict(WEEDS_OUT_BIG_LOSSES=True, GREEN_IS_WORTH_MORE=True)
    assert tg.light_verdict(tg.light(np.arange(n), np.ones(n, np.int8), ~green, size, year, week)) == dict(WEEDS_OUT_BIG_LOSSES=False, GREEN_IS_WORTH_MORE=False)
