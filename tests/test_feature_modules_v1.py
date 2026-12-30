"""The four field modules: an empty level is empty and never 0, nothing from later, the same values as the 256 fields, and no drift."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gx1.data import checked, gold
from gx1.features import closed_bars, connected, new_york, price_action, regime_macro, structure_smc, trend_anchor
from gx1.gbdt import data

STORED = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_PASSAGE_POST_HIT_DECADE_20261221_001")
HERE = pytest.mark.skipif(not checked.GOLD.is_dir(), reason="the price files are not on this computer")


def open_hours(time):
    ny = new_york.local(time)
    shut = (ny.dt.hour == 17) | ((ny.dt.dayofweek == 4) & (ny.dt.hour >= 17)) | (ny.dt.dayofweek == 5) | ((ny.dt.dayofweek == 6) & (ny.dt.hour < 18))
    return time[~shut.to_numpy()]


def market(n=40000, seed=3, step=4e-4, start="2023-01-02"):
    rng = np.random.default_rng(seed)
    time = open_hours(pd.date_range(start, periods=2 * n, freq="5min", tz="UTC"))[:n]
    close = np.round(1800 * np.exp(np.cumsum(rng.normal(0, step, n))), 2)
    first = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(time=time, open=first, high=np.maximum(first, close) + np.round(rng.random(n), 2), low=np.minimum(first, close) - np.round(rng.random(n), 2), close=close, volume=rng.integers(10, 900, n).astype(float)))


def world(bars, seed=4):
    rng = np.random.default_rng(seed)
    ends = pd.DatetimeIndex(bars.time) + pd.Timedelta("5min")
    return pd.Series(np.cumsum(rng.normal(0, 1e-4, len(bars))), ends), pd.date_range(ends[0].floor("D") + pd.Timedelta("13h30min"), ends[-1] + pd.Timedelta("20D"), freq="5D")


def made(bars, note, releases):
    base = data.fields(bars)
    return pd.concat([structure_smc.fields(bars, base), price_action.fields(bars, base), trend_anchor.fields(bars, base), regime_macro.fields(bars, base, note, releases)], axis=1)


@pytest.fixture(scope="module")
def tape():
    bars = market()
    return bars, *world(bars)


@pytest.fixture(scope="module")
def whole(tape):
    return made(*tape)


def test_the_locked_list():
    names = [k for m in connected.MODULES.values() for k in m.NAMES]
    assert len(names) == len(set(names)) == 63 and {k: len(m.NAMES) for k, m in connected.MODULES.items()} == dict(structure_smc=24, price_action=18, trend_anchor=6, regime_macro=15)
    assert {k: len(v) for k, v in connected.CONNECTED.items()} == dict(structure_smc=20, price_action=18, trend_anchor=6, regime_macro=15)
    assert set(connected.HELD_BACK) == set(names) - {k for v in connected.CONNECTED.values() for k in v}
    assert trend_anchor.NAMES == ("ema20_h1", "ema50_h1", "ema20_h4", "ret12", "ret48", "ret276") and not {"ema200_d1", "ret17000"} & set(names)


def test_modules_give_the_names_they_promise(tape, whole):
    assert list(whole.columns) == [k for m in connected.MODULES.values() for k in m.NAMES] and len(whole) == len(tape[0]) and (whole.dtypes == "float32").all()
    assert np.isfinite(whole.iloc[30000:].drop(columns=[k for k in whole if "level_" in k or k.startswith("channel")])).all().all()


# ---- the market upside down

def test_the_mirror_is_what_an_upside_down_tape_gives(tape, whole):
    """The tape itself is turned and every field calculated again: once in dollars, and for the fields that are shares of the price once in percent."""
    bars, note, releases = tape
    turn = lambda f: made(bars.assign(open=f(bars.open), close=f(bars.close), high=f(bars.low), low=f(bars.high)), -note, releases).iloc[12000:]  # noqa: E731
    dollars, percent = turn(lambda p: 1e4 - p), turn(lambda p: 1800.0**2 / p)
    mirrored = connected.turned({"all": whole})["all"].iloc[12000:]
    assert list(mirrored) == list(whole)
    for k in whole:
        shares = k in {"pdh", "pdl", *trend_anchor.NAMES, *regime_macro.FROM_61}
        real = (percent if shares else dollars)[k]
        gap = (real - mirrored[k]).abs().dropna()
        alike = real.corr(mirrored[k]) > 0.999 and gap.median() < 0.05 * whole[k].std() if shares else (gap < 2e-3).mean() > 0.995
        assert (real.isna() == mirrored[k].isna()).mean() > 0.999 and alike, k


def test_turned_twice_is_the_same(whole):
    twice = connected.turned(connected.turned({"all": whole}))["all"]
    pd.testing.assert_frame_equal(twice, whole, atol=1e-5)
    with pytest.raises(KeyError, match="NO_MIRROR"):
        connected.mirror("something_new")


# ---- no 0 for something that is not there

def test_no_level_above_a_market_that_only_rises():
    """Tops are taken out one after the other, so there is nothing above. The calculator says 0, this says empty."""
    n = 12000
    time = open_hours(pd.date_range("2023-01-02", periods=2 * n, freq="5min", tz="UTC"))[:n]
    close = 1500 + np.arange(n) * 0.05 + 6 * np.sin(np.arange(n) / 60)
    first = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame(dict(time=time, open=first, high=np.maximum(first, close) + 0.1, low=np.minimum(first, close) - 0.1, close=close, volume=100.0))
    for way in (1, -1):
        b = bars if way > 0 else bars.assign(open=4000 - bars.open, close=4000 - bars.close, high=4000 - bars.low, low=4000 - bars.high)
        x = structure_smc.fields(b, data.fields(b)).iloc[-3000:]
        gone, there = ("above", "below") if way > 0 else ("below", "above")
        for t in ("h1", "h4"):
            a, other = x[f"mtf_level_{gone}_dist_atr_{t}"], x[f"mtf_level_{there}_dist_atr_{t}"]
            assert a.isna().mean() > 0.2 and not (a == 0).any() and other.notna().mean() > 0.9


@pytest.mark.parametrize("timeframe", structure_smc.CHARTS)
def test_empty_exactly_where_the_calculator_has_no_level(tape, timeframe):
    chart = closed_bars.closed(tape[0], timeframe)
    raw, names = structure_smc.level_registry_v1.compute_level_registry_mtf_block_v1(chart, tf=timeframe.lower(), **structure_smc.LEVELS[timeframe])
    raw, new = pd.DataFrame(raw, chart.index, names), structure_smc.of_chart(chart, timeframe)
    for field, there in structure_smc.ABSENT.items():
        missing = raw[there] == 0
        assert (raw[field][missing] == 0).all() and new[field][missing].isna().all() and missing.any()
        np.testing.assert_array_equal(new[field][raw[there] > 0], raw[field][raw[there] > 0])


def test_only_events_may_be_zero_when_nothing_happened(whole):
    x = whole.iloc[20000:]
    often = {k for k in x if (x[k] == 0).mean() > 0.5 and "overlap" not in k}  # two bodies that do not meet do overlap by 0
    assert often <= set(structure_smc.EVENTS) and all(x[k].notna().all() for k in structure_smc.EVENTS)


def test_a_bar_that_never_moved_has_no_shape():
    chart = pd.DataFrame(dict(open=[10.0, 10, 10, 11], high=[12.0, 10, 10, 12], low=[9.0, 10, 10, 10], close=[11.0, 10, 10, 11.5]), pd.date_range("2024-01-02", periods=4, freq="1h", tz="UTC", name="time"))
    s = price_action.shapes(chart)
    assert s[price_action.SHAPE[0]].isna().tolist() == [False, True, True, False] and s[price_action.SHAPE[0]][0] == pytest.approx(1 / 3)
    assert s[price_action.SHAPE[2]].isna().tolist() == [True, False, True, False]  # the first bar has none before it, the third and the second never moved


# ---- nothing from later

@pytest.mark.parametrize("cut", [30001, 33333, 36007, 39990])
def test_the_same_values_when_the_tape_stops_here(tape, whole, cut):
    bars, note, releases = tape
    short = made(bars.iloc[:cut].reset_index(drop=True), note.iloc[:cut], releases)
    np.testing.assert_allclose(short.iloc[-300:], whole.iloc[cut - 300 : cut], rtol=1e-4, atol=1e-4, equal_nan=True)


def test_another_future_changes_nothing_before_it(tape, whole):
    bars, note, releases = tape
    cut, other = 35000, market(seed=9, step=2e-3)
    mixed, shift = bars.copy(), bars.close[34999] - other.close[34999]
    for k in ("open", "high", "low", "close"):
        mixed.loc[cut:, k] = other[k][cut:] + shift
    mixed.loc[cut:, "volume"] = 5.0
    spoiled = note.copy()
    spoiled.iloc[cut:] = 7.0
    x = made(mixed, spoiled, releases)
    np.testing.assert_allclose(x.iloc[20000:cut], whole.iloc[20000:cut], rtol=1e-4, atol=1e-4, equal_nan=True)
    assert not np.allclose(x.iloc[-100:], whole.iloc[-100:], equal_nan=True)


@pytest.mark.parametrize("timeframe, minutes", [("M15", 15), ("H1", 60), ("H4", 240)])
def test_a_larger_bar_counts_from_the_moment_it_closes(tape, timeframe, minutes):
    bars = tape[0]
    chart = closed_bars.closed(bars, timeframe)
    at = closed_bars.newest(bars, chart, timeframe)
    ends = pd.DatetimeIndex(bars.time) + pd.Timedelta("5min")
    done = chart.index + pd.Timedelta(minutes=minutes)
    ok = at >= 0
    assert (done[at[ok]] <= ends[ok]).all()
    later = np.minimum(at + 1, len(done) - 1)
    assert ((done[later] > ends) | (at == len(done) - 1)).all()
    row = 20011
    b = bars[(bars.time >= chart.index[at[row]]) & (bars.time < done[at[row]])]
    assert (chart.high.iloc[at[row]], chart.low.iloc[at[row]], chart.close.iloc[at[row]], chart.volume.iloc[at[row]]) == (b.high.max(), b.low.min(), b.close.iloc[-1], b.volume.sum())


# ---- the fields that are put together here

def test_the_channel_and_the_rejection():
    assert price_action.channel(np.array([0.0, 2, 1, 3, 1, 1e-9]), np.array([2.0, 0, 1, -1, -2, 1])).tolist()[:4] == [-1, 1, 0, 2]
    assert np.isnan(price_action.channel(np.array([1.0]), np.array([-2.0]))).all() and price_action.channel(np.array([5.0]), np.array([-4.99])) == 10


def test_rejection_is_the_wick_times_how_near_its_tip_came(tape, whole):
    bars = tape[0]
    chart, hour = closed_bars.closed(bars, "M15"), closed_bars.closed(bars, "H1")
    row = 25000 + int(np.nanargmax(whole.rejection_pdh_m15[25000:]))
    q = chart.iloc[closed_bars.newest(bars, chart, "M15")[row]]
    begin = int(np.searchsorted(bars.time, q.name))  # the first M5 bar inside it
    top, h = new_york.yesterday(bars)[0][begin], hour[hour.index + pd.Timedelta("1h") <= q.name].iloc[-1]
    want = (q.high - max(q.open, q.close)) / (q.high - q.low) * np.exp(-abs(q.high - top) / h.atr)
    assert whole.rejection_pdh_m15[row] == pytest.approx(want, abs=1e-6) and want > 0.4


def test_rejection_uses_the_newest_hour_also_when_it_lost_its_last_bar():
    """The 18:00 hour ends in a gap. Its ATR is known when the next bar opens, though no M5 bar ended together with it."""
    bars = market(6000)
    at = pd.DatetimeIndex(bars.time)
    gone = (at.normalize() == at.normalize()[4500]) & (at.hour == 14) & (at.minute >= 25)
    bars = bars[~gone].reset_index(drop=True)
    x, chart = price_action.fields(bars, data.fields(bars)), {t: closed_bars.closed(bars, t) for t in ("M15", "H1")}
    opened = chart["M15"].index[chart["M15"].index >= at[gone][-1]][0]
    hour, top, q = chart["H1"], new_york.yesterday(bars)[0], chart["M15"].loc[opened]
    unit = hour.atr[hour.index + pd.Timedelta("1h") <= opened]
    assert unit.index[-1].hour == 14 and unit.iloc[-1] != unit.iloc[-2]
    first = int(np.searchsorted(bars.time, opened))
    want = (q.high - max(q.open, q.close)) / (q.high - q.low) * np.exp(-abs(q.high - top[first]) / unit.iloc[-1])
    assert x.rejection_pdh_m15[first + 2] == pytest.approx(want, rel=1e-5)


def test_a_bar_is_never_held_up_against_a_high_it_made_itself():
    """The day's top comes 16:55. When the next day begins it is yesterday's high, but the bar that made it never met such a level."""
    bars = market(6000, step=5e-5)
    minute = new_york.minute(bars.time)
    row = np.flatnonzero(minute == 16 * 60 + 55)[12]
    for k, size in (("high", 25.0), ("low", -25.0)):
        bars.loc[row, k] += size
    x = price_action.fields(bars, data.fields(bars))
    top, floor = new_york.yesterday(bars)
    for t, n in (("m15", 2), ("h1", 11)):  # so long the newest closed bar is still the last one of the old day
        after = np.arange(row + 1, row + 1 + n)
        assert (top[after] == bars.high[row]).all() and (floor[after] == bars.low[row]).all()
        assert (x[f"rejection_pdh_{t}"][after] < 0.01).all() and (x[f"rejection_pdl_{t}"][after] < 0.01).all()


def test_volume_is_measured_against_its_own_minute():
    bars = market(30000)
    minute = new_york.minute(bars.time)
    volume = np.where(minute == 8 * 60 + 30, 5000.0, 100.0) * np.exp(np.random.default_rng(1).normal(0, 0.1, len(bars)))
    row = np.flatnonzero(minute == 8 * 60 + 30)[60]
    usual = regime_macro.against_the_clock(volume, minute)
    assert abs(usual[row]) < 4  # always busy at half past eight, so not unusual
    louder = volume.copy()
    louder[row] *= 3
    z = regime_macro.against_the_clock(louder, minute)
    assert z[row] > 5 and np.array_equal(z[:row], usual[:row], equal_nan=True)
    past = np.log1p(volume[np.flatnonzero(minute == 8 * 60 + 30)[40:60]])
    assert z[row] == pytest.approx((np.log1p(louder[row]) - past.mean()) / past.std(ddof=1))


def test_minutes_to_and_from_the_news():
    ends = pd.DatetimeIndex(["2024-01-05 13:25", "2024-01-05 13:30", "2024-01-05 13:35", "2024-01-20"], tz="UTC")
    after, before = regime_macro.minutes_to_and_from(ends, pd.to_datetime(["2024-01-11 13:30", "2024-01-05 13:30", "2024-01-05 13:30"], utc=True))
    assert np.isnan(after[[0, 1, 3]]).all() and after[2] == 6 * 1440 - 5  # before the first known date nobody can say how long it is
    assert np.isnan(before[:2]).all() and before[2] == 5
    after, _ = regime_macro.minutes_to_and_from(ends, pd.to_datetime(["2023-12-01 13:30", "2024-01-11 13:30", "2024-01-05 13:30"], utc=True))
    assert after.tolist()[:3] == [5, 0, 6 * 1440 - 5]


def test_a_report_counts_only_while_it_stands_in_the_plans():
    t = lambda *x: pd.to_datetime(list(x), utc=True)  # noqa: E731
    old, never = "1990-01-01", "2100-01-01"
    plan = pd.DataFrame(dict(release_utc=t("2024-01-02 12:00", "2024-01-05 12:00", "2024-01-09 12:00", "2024-01-12 12:00"), known_from=t(old, old, old, old), seen_to=t(never, "2024-01-04", never, never), came=[True, False, True, True]))
    now = t("2024-01-03 12:00", "2024-01-04 12:00", "2024-01-05 13:00", "2024-01-06 12:00", "2024-01-10 12:00", "2024-01-13 00:00")
    after, before = regime_macro.minutes_to_and_from(now, plan)
    assert (after[:5] / 1440).round(4).tolist() == [2, 5, 3.9583, 3, 2] and np.isnan(after[5]) and (before / 1440).round(4).tolist() == [1, 2, 3.0417, 4, 1, 0.5]
    # the report of the 9th is hidden from the 4th at noon until the 6th at noon: then the one of the 12th is the next with a date
    hidden = pd.concat([plan.assign(seen_to=plan.seen_to.where(plan.release_utc != t("2024-01-09 12:00")[0], t("2024-01-04 12:00")[0])), plan.iloc[[2]].assign(known_from=t("2024-01-06 12:00"))])
    later, same = regime_macro.minutes_to_and_from(now, hidden)
    assert (later[:5] / 1440).round(4).tolist() == [2, 8, 6.9583, 3, 2] and np.isnan(later[5]) and np.array_equal(same, before)


def test_the_clock_of_the_sessions():
    assert regime_macro.session(np.array([0, 179, 180, 480, 719, 720, 1019, 1080, 1439])).tolist() == [360, 539, 0, 0, 239, 0, 299, 0, 359]


def test_a_note_that_does_not_trade_is_empty(tape):
    bars, note, releases = tape
    x = regime_macro.fields(bars, data.fields(bars), note.drop(note.index[30000:30400]), releases)
    assert x.note_1h[30010:30390].isna().all() and x.note_1h[30500:].notna().all() and x.note_4h[29000:29990].notna().all()


# ---- on the real tape

@HERE
@pytest.mark.skipif(not STORED.is_dir(), reason="the stored foundation is not on this computer")
@pytest.mark.parametrize("timeframe", ["H4", "H1"])
def test_equal_to_the_stored_256_fields_except_that_missing_is_empty(timeframe):
    bars, z = gold.load("2025-01-01", "2009-06-01"), np.load(STORED / "FEATURE_INPUTS.npz", mmap_mode="r")
    names = json.loads((STORED / "FEATURE_INPUTS.json").read_text())["timeframes"][timeframe]["columns"]
    old = pd.DataFrame(z[f"tf_{timeframe}_feats_np"], pd.DatetimeIndex(z[f"tf_{timeframe}_ts_int64"], tz="UTC"), names)
    chart = closed_bars.closed(bars, timeframe)
    new = pd.concat([structure_smc.of_chart(chart, timeframe), price_action.shapes(chart), regime_macro.width(chart).rename("bb_width_atr"), regime_macro.swing_z(chart).rename("atr_z"),
                     price_action.smc_v1.compute_smc_mtf_primitives_v1(chart[["high", "low", "close", "atr"]])[list(price_action.GEOMETRY)]], axis=1).loc[old.index]
    for k in new:
        a, b = new[k].to_numpy(float), old[k].to_numpy(float)
        np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(a)], atol=2e-6, err_msg=k)
        assert (b[np.isnan(a)] == 0).all(), k
    assert new.mtf_level_above_dist_atr.isna().sum() > 500


@HERE
def test_no_connected_field_has_drifted_between_the_epochs():
    bars = gold.load("2025-01-01", "2013-01-01")
    x, year = connected.everything(bars), bars.time.dt.year.to_numpy()
    gap = pd.concat([connected.drift(v, year) for v in x.values()])
    assert (gap[[k for v in connected.CONNECTED.values() for k in v]] <= connected.MOST_DRIFT).all(), gap[gap > connected.MOST_DRIFT]
    assert (gap[list(connected.HELD_BACK)] > connected.MOST_DRIFT).all()
