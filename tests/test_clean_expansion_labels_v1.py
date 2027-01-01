"""The size and the cleanness of the next hour: each number is what a slow count by hand gives, and nothing after the window or beside the last known ATR matters. Invented prices only."""

import numba
import numpy as np
import pandas as pd
import pytest

from gx1.gbdt import data
from gx1.labels import clean_expansion as labels
from gx1.studies import range_anatomy_v1 as anatomy

ZONE, MINUTE = "America/New_York", pd.Timedelta("1min")
PRICES = ["open", "high", "low", "close"]


def tape(first, last, seed=1, size=3e-4):
    """Bars from 18:00 to 17:00 in New York, Sunday evening to Friday, that wander."""
    t = pd.date_range(first, last, freq="5min", tz="UTC")
    ny = t.tz_convert(ZONE).tz_localize(None)
    day, minute = (ny + pd.Timedelta("7h")).dayofweek, ny.hour * 60 + ny.minute
    t = t[(day < 5) & ((minute < 1020) | (minute >= 1080))]
    rng = np.random.default_rng(seed)
    close = 2000 * np.exp(np.cumsum(rng.normal(0, size, len(t))))
    opened = np.r_[2000, close[:-1]] * np.exp(rng.normal(0, size / 10, len(t)))
    high, low = np.maximum(opened, close) * np.exp(np.abs(rng.normal(0, size / 2, len(t)))), np.minimum(opened, close) * np.exp(-np.abs(rng.normal(0, size / 2, len(t))))
    return pd.DataFrame(dict(time=t, open=opened, high=high, low=low, close=close, volume=100.0))


def flat(first="2023-01-09 13:00", count=40, price=100.0):
    """Bars that stand still. What moves is put in by the test."""
    return pd.DataFrame(dict(time=pd.date_range(first, periods=count, freq="5min", tz="UTC"), **{k: price for k in PRICES}))


def of(rows, time):
    """The line of one start, or None."""
    found = rows[rows.time == pd.Timestamp(time, tz=ZONE if "UTC" not in time else None)]
    return None if found.empty else found.iloc[0]


@pytest.fixture(scope="module")
def holes():
    """Across New Year 2024 and both changes of the clock, with bars missing here and there."""
    bars = tape("2024-10-21", "2025-03-21")
    gone = np.random.default_rng(3).random(len(bars)) < 0.02
    return bars[~gone].reset_index(drop=True)


@pytest.fixture(scope="module")
def known(holes):
    atr = data.atr(holes)
    return atr, labels.rows(holes, atr)


# The numbers


def test_rows_are_what_a_slow_count_gives(holes, known):
    atr, got = known
    where, price, lines = {t: i for i, t in enumerate(holes.time)}, holes[PRICES].to_numpy(), []
    for i, t in enumerate(holes.time):
        if t.minute not in (0, 5, 30, 35):
            continue
        count = 12 if t.minute in (0, 30) else 11
        window = [where.get(t + 5 * k * MINUTE) for k in range(count)]
        there = [k for k in window if k is not None]
        if t - 5 * MINUTE not in where or window[-1] is None or len(there) < count - 1 or not atr[i - 1] > 0:
            continue
        p0, highest, lowest = price[i, 0], max(price[k, 1] for k in there), min(price[k, 2] for k in there)
        up, down, ny = (highest - p0) / atr[i - 1], (p0 - lowest) / atr[i - 1], t.tz_convert(ZONE).tz_localize(None)
        evening = (ny + pd.Timedelta("7h")).normalize()
        lines.append(dict(at=i, bars=count, time=t, end=t + 5 * count * MINUTE, size=(highest - lowest) / atr[i - 1], dominant=max(up, down), opposite=min(up, down), reach=(highest - lowest) / p0,
                          clean=float(max(up, down) >= 1.5 and min(up, down) < 0.5), week=evening - evening.dayofweek * pd.Timedelta("1D"), year=ny.year, epoch=1 if ny.year <= 2024 else 2))
    want = pd.DataFrame(lines)
    assert len(want) > 5000 and 0 < want.clean.mean() < 1 and set(want.epoch) == {1, 2} and len(got) < len(holes.time[holes.time.dt.minute % 30 < 6])
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-12, check_dtype=False)
    assert got["at"].dtype == np.int64 and got.clean.dtype == float and got.week.dt.tz is None and str(got.time.dt.tz) == "UTC"


def test_an_hour_is_the_same_as_in_phase_1c(holes, known):
    atr, got = known
    hour = got[got.bars == 12].reset_index(drop=True)
    s, path, there, _ = anatomy.windows(holes, atr, pd.DataFrame(dict(group="ANY", time=hour.time)))
    x = anatomy.measure(path, there)
    both = hour.set_index("time").loc[s.time]
    assert len(s) > 2000
    for mine, theirs in (("size", "total_60"), ("dominant", "dominant_60"), ("opposite", "opposite_60")):
        assert np.allclose(both[mine], x[:, anatomy.AT[theirs]], rtol=1e-12)
    assert (both.week.to_numpy() == s.week.to_numpy()).all() and (both.epoch.to_numpy() == s.epoch.to_numpy()).all()
    mine, here = labels.paths(holes, atr, hour)
    wide, seen = np.zeros((len(hour), 24, 4)), np.zeros((len(hour), 24), bool)
    wide[:, :12], seen[:, :12] = mine, here
    x = anatomy.measure(wide, seen)  # also the windows phase 1C leaves out because the second hour is not whole
    assert np.allclose(hour["size"], x[:, anatomy.AT["total_60"]], rtol=1e-12) and np.allclose(hour.opposite, x[:, anatomy.AT["opposite_60"]], rtol=1e-12)


def test_paths_start_at_p0_and_give_the_same_answers(holes, known):
    atr, got = known
    some = got.iloc[::3]  # a part of the rows is fine too
    path, there = labels.paths(holes, atr, some)
    assert path.shape == (len(some), 12, 4) and path.dtype == float and there.dtype == bool and (path[:, 0, 0] == 0).all() and there[:, 0].all()
    short = some.bars.to_numpy() == 11
    assert not there[short, 11].any() and there[short, 10].all() and there[~short, 11].all() and (path[~there] == 0).all() and (~there[~short]).any()
    assert np.allclose(path[:, :, 1].max(1) - path[:, :, 2].min(1), some["size"], rtol=1e-12)  # P0 is 0, so an empty bar changes nothing
    i, price = some["at"].iloc[100], holes[PRICES].to_numpy()
    for j in range(12):
        row = np.flatnonzero(holes.time == holes.time[i] + 5 * j * MINUTE)
        assert there[100, j] == (len(row) == 1 and j < some.bars.iloc[100])
        if there[100, j]:
            assert np.allclose(path[100, j], (price[row[0]] - price[i, 0]) / atr[i - 1])
    other, before = np.random.default_rng(8).uniform(1, 9, len(atr)), some["at"].to_numpy() - 1  # the real ATR never changes in the bar at T, so only one that jumps shows which bar it is from
    assert np.allclose(labels.paths(holes, other, some)[0], path * (atr / other)[before][:, None, None], rtol=1e-12)


def test_nothing_after_the_window_and_nothing_before_but_the_atr_matters(holes, known):
    atr, got = known
    rng = np.random.default_rng(5)
    for r in got.iloc[rng.choice(np.arange(200, len(got)), 25, replace=False)].itertuples():
        last = int(np.searchsorted(holes.time, r.end))
        cut = labels.rows(holes[:last], atr[:last])
        pd.testing.assert_frame_equal(cut, got[got.end <= r.end].reset_index(drop=True))
        later = holes.copy()
        later.loc[later.index >= last, PRICES] *= 1.5
        again = labels.rows(later, data.atr(later))
        pd.testing.assert_frame_equal(again[again.end <= r.end].reset_index(drop=True), cut)
    i = int(got["at"].iloc[3000])
    before = holes.copy()
    before.loc[before.index < i, PRICES] *= 3
    pd.testing.assert_series_equal(labels.rows(before, atr).iloc[3000], got.iloc[3000])
    other = atr.copy()
    other[np.arange(len(atr)) != i - 1] *= 7
    pd.testing.assert_series_equal(labels.rows(holes, other).iloc[3000], got.iloc[3000])


@pytest.mark.parametrize("way", [1, -1])
@pytest.mark.parametrize("dominant, opposite, clean", [(1.5, 0.0, 1), (1.4990234375, 0.0, 0), (1.5, 0.4990234375, 1), (1.5, 0.5, 0), (4.0, 0.5, 0), (4.0, 3.0, 0), (0.25, 0.125, 0), (1.5, 1.5, 0)])
def test_the_limits_to_the_last_bit(way, dominant, opposite, clean):
    """The ATR is 2 and all numbers are whole parts of 1024, so nothing is rounded."""
    for first, second in ((3, 9), (9, 3), (5, 5), (0, 11)):  # which came first does not matter, and both may be in one bar
        bars, atr = flat(), np.full(40, 2.0)
        bars.loc[12 + first, "high" if way > 0 else "low"] += way * 2 * dominant
        bars.loc[12 + second, "low" if way > 0 else "high"] -= way * 2 * opposite
        r = of(labels.rows(bars, atr), "2023-01-09 14:00 UTC")
        assert (r.dominant, r.opposite, r["size"], r.clean) == (dominant, opposite, dominant + opposite, clean) and r.reach == 2 * (dominant + opposite) / 100


def test_a_window_of_eleven_bars_ends_with_the_hour_and_forgets_the_first_five_minutes():
    bars, atr = flat(), np.full(40, 2.0)
    bars.loc[12, "high"] = 110  # 14:00 to 14:05
    bars.loc[24, "low"] = 90  # 15:00
    got = labels.rows(bars, atr)
    hour, rest = of(got, "2023-01-09 14:00 UTC"), of(got, "2023-01-09 14:05 UTC")
    assert (hour.bars, rest.bars) == (12, 11) and hour.end == rest.end == pd.Timestamp("2023-01-09 15:00", tz="UTC")
    assert (hour.dominant, hour.opposite, rest["size"]) == (5, 0, 0)


# Which windows


@pytest.mark.parametrize("gone, hour, rest", [((11,), 0, 1), ((12,), 0, 0), ((13,), 1, 0), ((17,), 1, 1), ((22,), 1, 1), ((23,), 0, 0), ((24,), 1, 1), ((15, 16), 0, 0), ((13, 17), 0, 0), ((10,), 1, 1)])
def test_bars_that_are_missing(gone, hour, rest):
    """The bar before T and the last one must be there, and one of the others may be gone. Row 12 opens 14:00."""
    bars = flat().drop(index=list(gone)).reset_index(drop=True)
    got = labels.rows(bars, np.full(len(bars), 2.0))
    assert [of(got, f"2023-01-09 {t} UTC") is not None for t in ("14:00", "14:05")] == [bool(hour), bool(rest)]


def test_an_atr_that_is_not_known_or_nothing_gives_no_row():
    for bad in (np.nan, 0.0, np.inf, -1.0):
        atr = np.full(40, 2.0)
        atr[11] = bad
        got = labels.rows(flat(), atr)
        assert of(got, "2023-01-09 14:00 UTC") is None and of(got, "2023-01-09 14:05 UTC") is not None
    assert labels.rows(flat(count=5), np.full(5, 2.0)).empty and list(labels.rows(flat(count=5), np.full(5, 2.0))) == list(labels.rows(flat(), np.full(40, 2.0)))


def test_bars_out_of_order_are_refused():
    with pytest.raises(ValueError, match="BARS_IN_ORDER"):
        labels.rows(flat()[::-1], np.full(40, 2.0))
    with pytest.raises(ValueError, match="BARS_IN_ORDER"):
        labels.rows(flat(), np.full(39, 2.0))
    with pytest.raises(ValueError, match="BARS_IN_ORDER"):
        labels.rows(flat().iloc[[*range(20), 19, *range(20, 39)]], np.full(40, 2.0))  # one bar twice


@pytest.mark.parametrize("part", PRICES)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_bar_without_a_price_is_refused_and_not_called_unclean(part, bad):
    bars = flat()
    bars.loc[15, part] = bad
    with pytest.raises(ValueError, match="DATA_PRICES"):
        labels.rows(bars, np.full(40, 2.0))


def test_no_window_runs_into_a_closed_market_in_winter_and_in_summer():
    bars = tape("2023-03-01", "2023-03-25")  # New York changes its clock on 12 March
    got = labels.rows(bars, np.full(len(bars), 1.0))
    clock = got.time.dt.tz_convert(ZONE)
    for day in ("2023-03-09", "2023-03-10", "2023-03-16", "2023-03-17"):  # Thursday and Friday, before and after
        last = clock[clock.dt.strftime("%Y-%m-%d") == day]
        last = last[last.dt.hour < 18].max()
        assert last.strftime("%H:%M") == "16:05" and got.end[clock == last].item() == pd.Timestamp(f"{day} 17:00", tz=ZONE)
    for day in ("2023-03-05", "2023-03-12"):  # Sundays: 18:00 itself has no bar that ended there
        assert clock[clock.dt.strftime("%Y-%m-%d") == day].min().strftime("%H:%M") == "18:05"
    assert set(got.time.dt.hour[clock.dt.strftime("%H:%M") == "09:30"]) == {14, 13}  # the same clock, another hour in UTC
    place = got.time.dt.minute % 30
    assert set(place) == {0, 5} and ((place == 0) == (got.bars == 12)).all()


def test_week_year_and_epoch_follow_new_york():
    bars = pd.concat([tape("2010-12-27", "2011-01-08"), tape("2021-12-27", "2022-01-08"), tape("2024-12-23", "2025-01-11")], ignore_index=True)
    got = labels.rows(bars, np.full(len(bars), 1.0))
    for time, week, year, epoch in (("2010-12-31 09:30", "2010-12-27", 2010, -1), ("2011-01-02 18:30", "2011-01-03", 2011, 0), ("2021-12-31 12:00", "2021-12-27", 2021, 0),
                                    ("2022-01-02 20:00", "2022-01-03", 2022, 1), ("2024-12-31 23:30", "2024-12-30", 2024, 1), ("2025-01-01 00:00", "2024-12-30", 2025, 2),
                                    ("2025-01-05 19:00", "2025-01-06", 2025, 2), ("2025-01-10 16:00", "2025-01-06", 2025, 2)):
        r = of(got, time)
        assert (r.week, r.year, r.epoch) == (pd.Timestamp(week), year, epoch), time
    assert (got.week.dt.dayofweek == 0).all() and got.time.is_monotonic_increasing and (got.index == np.arange(len(got))).all()


# The coin


def ways(rows, draws, seed, count=12):
    """The coins that `coin` uses, as `anatomy.turned` wants them: (draws, rows, bars)."""
    bits = np.array([[labels._bits(seed, i, d) for i in range(rows)] for d in range(draws)], dtype=np.uint64)
    return np.where(bits[..., None] >> np.arange(count, dtype=np.uint64) & np.uint64(1), -1.0, 1.0)


def test_the_coin_turns_bars_as_phase_1c_does(holes, known):
    atr, got = known
    path, there = labels.paths(holes, atr, got.iloc[:600])
    path *= 2.5  # larger, so that many draws are over the limits
    assert (~there[:, :11]).any()
    share, size = labels.coin(path, there, 40, 9)
    wide, seen = np.zeros((600, 24, 4)), np.zeros((600, 24), bool)
    wide[:, :12], seen[:, :12] = path, there
    clean, total = np.zeros(600), np.zeros(600)
    for way in ways(600, 40, 9, 24):
        x = anatomy.measure(anatomy.turned(wide, seen, way), seen)
        clean += (x[:, anatomy.AT["dominant_60"]] >= 1.5) & (x[:, anatomy.AT["opposite_60"]] < 0.5)
        total += x[:, anatomy.AT["total_60"]]
    assert np.array_equal(share, clean / 40) and np.allclose(size, total / 40, rtol=1e-12) and 0.1 < share.mean() < 0.9


def test_the_coin_comes_close_to_every_possible_outcome(holes, known):
    atr, got = known
    path, there = labels.paths(holes, atr, got.iloc[1000:1012])
    path *= 2
    share, size = labels.coin(path, there, 40000)
    for i in range(12):
        every = np.array([labels._tossed(path[i], there[i], np.uint64(k)) for k in range(4096)])
        clean = (np.maximum(every[:, 0], -every[:, 1]) >= 1.5) & (np.minimum(every[:, 0], -every[:, 1]) < 0.5)
        assert abs(share[i] - clean.mean()) < 4.5 * np.sqrt(0.25 / 40000) and abs(size[i] - (every[:, 0] - every[:, 1]).mean()) < 4.5 * (every[:, 0] - every[:, 1]).std() / 200
    assert labels._tossed(path[0], there[0], np.uint64(0)) == pytest.approx((path[0, :, 1].max(), path[0, :, 2].min()))  # no coin set: the window itself


def test_the_coins_are_fair_and_do_not_follow_each_other():
    w = ways(300, 200, 23)
    n = np.sqrt(w.size)
    assert abs(w.mean()) < 4 / n and abs((w[1:] * w[:-1]).mean()) < 4 / n and abs((w[:, 1:] * w[:, :-1]).mean()) < 4 / n and abs((w[..., 1:] * w[..., :-1]).mean()) < 4 / n
    assert np.abs(w.mean((0, 1))).max() < 4.5 / np.sqrt(300 * 200) and abs((w * ways(300, 200, 24)).mean()) < 4 / n


def test_the_coin_is_the_same_on_any_number_of_threads_and_another_with_another_seed(holes, known):
    atr, got = known
    path, there = labels.paths(holes, atr, got.iloc[:2000])
    first, threads = labels.coin(path * 2, there), numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        again = labels.coin(path * 2, there)
    finally:
        numba.set_num_threads(threads)
    assert all(np.array_equal(a, b) for a, b in zip(first, again)) and not np.array_equal(first[0], labels.coin(path * 2, there, seed=24)[0])


def test_a_coin_that_has_one_bar_to_turn_changes_nothing():
    path, there = np.zeros((4, 12, 4)), np.zeros((4, 12), bool)
    path[:, 0], there[:, 0] = [[0, 1.75, -0.25, 1], [0, 1.75, -0.5, 1], [0, 1.5, -0.25, 1], [0, 1.4990234375, -0.25, 1]], True  # the same limits as in `rows`, to the last bit
    share, size = labels.coin(path, there)
    assert list(share) == [1, 0, 1, 0] and list(size) == [2, 2.25, 1.75, 1.7490234375]


# The null market


def test_swapped_is_what_a_slow_count_gives(known):
    rows = known[1].assign(**{k: known[1].index + 0.1 * i for i, k in enumerate(labels.OUTCOME)})  # each answer tells which line it is from
    got = labels.swapped(rows, 7)
    clock = rows.time.dt.tz_convert(ZONE)
    key = list(zip(rows.epoch, rows.week, (clock + pd.Timedelta("7h")).dt.dayofweek, clock.dt.strftime("%H:%M"), rows.bars))
    where, line, giver = {k: i for i, k in enumerate(key)}, {at: i for i, at in enumerate(rows["at"])}, {}
    assert len(where) == len(key)
    for at, source in zip(got["at"], got["size"].astype(int)):
        mine, its = key[line[at]], key[source]
        assert mine[0] == its[0] and mine[1] != its[1] and mine[2:] == its[2:]
        assert giver.setdefault(mine[:2], its[:2]) == its[:2]  # a whole week comes from one week
    weeks = {k[:2] for k in key}
    assert set(giver) == set(giver.values()) == weeks and len(weeks) == rows.week.nunique() + 1  # each given away once, New Year in two parts
    there = [i for i, k in enumerate(key) if (*giver[k[:2]], *k[2:]) in where]
    own = ["at", "bars", "time", "end", "week", "year", "epoch"]
    pd.testing.assert_frame_equal(got[own], rows.loc[there, own].reset_index(drop=True))
    assert 0.6 * len(rows) < len(got) < len(rows) and list(got) == list(rows)
    assert all(np.allclose(got[k] - got["size"], 0.1 * i) for i, k in enumerate(labels.OUTCOME))  # the five answers stay together
    assert got.equals(labels.swapped(rows, 7)) and not got.equals(labels.swapped(rows, 8))


def test_swapped_keeps_what_the_clock_knows_and_nothing_of_the_state():
    bars = tape("2022-01-03", "2023-12-29", size=1e-4)
    rows = labels.rows(bars, np.full(len(bars), 1.0))
    wild = np.random.default_rng(2).random(rows.week.nunique()) < 0.5
    state, open_ = wild[pd.factorize(rows.week)[0]], (rows.time.dt.tz_convert(ZONE).dt.strftime("%H:%M") == "09:30").to_numpy()
    rows["size"] = 1.0 + state + 3 * open_
    got = labels.swapped(rows, 1)
    left = np.isin(rows["at"], got["at"])
    state, open_ = state[left], open_[left]
    assert np.isclose(got["size"][open_].mean() - got["size"][~open_].mean(), 3, atol=0.02)
    assert abs(got["size"][state].mean() - got["size"][~state].mean()) < 4 / np.sqrt(104)
    assert len(got) > 0.97 * len(rows)


def test_a_week_that_is_alone_in_its_epoch_has_no_partner():
    bars = pd.concat([tape("2010-12-20", "2010-12-24"), tape("2023-01-02", "2023-01-20")], ignore_index=True)
    rows = labels.rows(bars, np.full(len(bars), 1.0))
    assert set(rows.epoch) == {-1, 1} and set(labels.swapped(rows, 1).epoch) == {1}
