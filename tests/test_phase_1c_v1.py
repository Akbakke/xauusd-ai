"""The four parts of phase 1C: each number is what a slow count by hand gives, nothing looks ahead, and a fault of an hour is seen. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.gbdt import data
from gx1.studies import break_race_v1 as race
from gx1.studies import clock_check_v1 as clock
from gx1.studies import multi_day_v1 as multi
from gx1.studies import range_anatomy_v1 as anatomy

ZONE = "America/New_York"


def tape(first="2023-01-02", last="2023-06-30", step="5min", seed=1, size=3e-4):
    """Bars from 18:00 to 17:00 in New York, Sunday evening to Friday, that wander."""
    t = pd.date_range(first, last, freq=step, tz="UTC")
    ny = t.tz_convert(ZONE).tz_localize(None)
    day, minute = (ny + pd.Timedelta("7h")).dayofweek, ny.hour * 60 + ny.minute
    t = t[(day < 5) & ((minute < 1020) | (minute >= 1080))]
    rng = np.random.default_rng(seed)
    move = rng.normal(0, size, len(t))
    close = 2000 * np.exp(np.cumsum(move))
    opened = np.r_[2000, close[:-1]] * np.exp(rng.normal(0, size / 10, len(t)))
    high, low = np.maximum(opened, close) * np.exp(np.abs(rng.normal(0, size / 2, len(t)))), np.minimum(opened, close) * np.exp(-np.abs(rng.normal(0, size / 2, len(t))))
    return pd.DataFrame(dict(time=t, open=opened, high=high, low=low, close=close, volume=100.0))


def york(*times):
    return pd.DatetimeIndex([pd.Timestamp(x, tz=ZONE) for x in times]).tz_convert("UTC")


def releases(*pairs):
    return pd.DataFrame(dict(release_utc=york(*(t for t, _ in pairs)), event=[e for _, e in pairs])).sort_values("release_utc", ignore_index=True)


@pytest.fixture(scope="module")
def bars():
    return tape()


@pytest.fixture(scope="module")
def paths():
    """Windows of 24 bars from 0 that wander, a few with a bar missing."""
    rng = np.random.default_rng(4)
    close = np.cumsum(rng.normal(0, 0.25, (400, 24)), 1)
    opened = np.c_[np.zeros(400), close[:, :-1]] + rng.normal(0, 0.02, (400, 24))
    opened[:, 0] = 0
    high, low = np.maximum(opened, close) + np.abs(rng.normal(0, 0.1, (400, 24))), np.minimum(opened, close) - np.abs(rng.normal(0, 0.1, (400, 24)))
    there = np.ones((400, 24), bool)
    there[:20, 7] = False
    path = np.stack([opened, high, low, close], 2)
    path[~there] = 0
    return path, there


# Part 1


def test_the_numbers_of_a_window_by_hand():
    bar = np.zeros((1, 24, 4))
    bar[0, 0] = 0, 0.7, -0.2, 0.6  # up 0.7 in the first five minutes
    bar[0, 1] = 0.6, 0.6, -0.6, -0.5  # then through P0 and 0.6 under it
    bar[0, 2:] = -0.5, -0.4, -0.9, -0.6
    x = anatomy.measure(bar, np.ones((1, 24), bool))[0]
    at = {n: x[i] for n, i in anatomy.AT.items()}
    for w in anatomy.WINDOWS:
        assert np.isclose(at[f"total_{w}"], 1.6) and np.isclose(at[f"dominant_{w}"], 0.9) and np.isclose(at[f"opposite_{w}"], 0.7)
        assert np.isclose(at[f"net_{w}"], 0.6) and np.isclose(at[f"kept_{w}"], 0.6 / 0.9) and np.isclose(at[f"held_{w}"], 0.6 / 0.9)
    assert np.isclose(at["kick"], 0.6) and at["back"] == 1 and at["beyond"] == 1
    assert np.isclose(at["total_after5"], 1.5) and np.isclose(at["dominant_after5"], 1.5) and np.isclose(at["opposite_after5"], 0) and np.isclose(at["net_after5"], 1.2)
    yes = anatomy.rates(anatomy.measure(bar, np.ones((1, 24), bool)))
    assert yes["whipsaw_60"][0] == 100 and yes["total_60_over_1.5"][0] == 100 and yes["total_60_over_2"][0] == 0 and yes["back_after_kick"][0] == 100


def test_kept_is_negative_on_the_other_side_and_held_is_not():
    bar = np.zeros((1, 24, 4))
    bar[0, :] = 0, 1.0, -0.5, -0.5
    x = anatomy.measure(bar, np.ones((1, 24), bool))[0]
    assert np.isclose(x[anatomy.AT["kept_60"]], -0.5) and np.isclose(x[anatomy.AT["held_60"]], 0.5)
    assert anatomy.rates(x[None])["turned_60"][0] == 100


def test_measure_is_what_a_slow_count_gives(paths):
    path, there = paths
    x = anatomy.measure(path, there)
    for i in range(0, 400, 7):
        for w in anatomy.WINDOWS:
            b = path[i, : w // 5][there[i, : w // 5]]
            up, down = b[:, 1].max(), -b[:, 2].min()
            kept = b[-1, 3] * (1 if up >= down else -1) / max(up, down)
            assert np.allclose(x[i, [anatomy.AT[f"{n}_{w}"] for n in anatomy.SIZES]], [up + down, max(up, down), min(up, down), abs(b[-1, 3]), kept, abs(kept)])
        b, five = path[i, 1:12][there[i, 1:12]], path[i, 1, 0]
        assert np.isclose(x[i, anatomy.AT["total_after5"]], b[:, 1].max() - b[:, 2].min()) and x[i, anatomy.AT["kick"]] == abs(five)
        assert x[i, anatomy.AT["back"]] == (b[:, 2].min() < 0 if five > 0 else b[:, 1].max() > 0) and x[i, anatomy.AT["beyond"]] == (b[-1, 3] * five < 0)


def test_turning_every_bar_mirrors_the_window_and_turning_none_keeps_it(paths):
    path, there = paths
    same, mirror = (anatomy.turned(path, there, np.full(there.shape, k)) for k in (1.0, -1.0))
    assert np.allclose(same, path)
    assert np.allclose(mirror[..., 1], -path[..., 2]) and np.allclose(mirror[..., 3], -path[..., 3])
    a, b = anatomy.measure(path, there), anatomy.measure(mirror, there)
    assert np.allclose(a, b)
    one = np.ones(there.shape)
    one[:, 5] = -1
    some = anatomy.turned(path, there, one)
    step = np.diff(np.c_[np.zeros(len(path)), path[:, :, 3]], axis=1)[20:]
    assert np.allclose(np.diff(np.c_[np.zeros(380), some[20:, :, 3]], axis=1), step * one[20:])


def test_p0_is_the_open_at_the_release_and_the_atr_is_the_one_before(bars):
    at = york("2023-03-14 08:30", "2023-05-03 14:00")
    s = pd.DataFrame(dict(group=["CPI", "FOMC"], time=at))
    atr = data.atr(bars)
    out, path, there, lost = anatomy.windows(bars, atr, s)
    assert len(out) == 2 and there.all() and not lost.any()
    for k in range(2):
        i = int(np.flatnonzero(bars.time == at[k])[0])
        assert np.allclose(path[k, :, 1], (bars.high.iloc[i : i + 24] - bars.open.iloc[i]) / atr[i - 1]) and path[k, 0, 0] == 0
        later = bars.copy()
        later.loc[later.index >= i, ["open", "high", "low", "close"]] *= 1.5
        assert data.atr(later)[i - 1] == atr[i - 1]  # nothing from the release on is in the yardstick
    from_close = anatomy.windows(bars, atr, s, from_close=True)[1]
    i = int(np.flatnonzero(bars.time == at[0])[0])
    assert np.isclose(from_close[0, 0, 0], (bars.open.iloc[i] - bars.close.iloc[i - 1]) / atr[i - 1])


def test_a_window_with_a_hole_at_its_edges_is_left_out(bars):
    at = york("2023-03-14 08:30")
    s, i = pd.DataFrame(dict(group=["CPI"], time=at)), int(np.flatnonzero(bars.time == at[0])[0])
    for gone, kept in ((i - 1, 0), (i, 0), (i + 1, 0), (i + 2, 0), (i + 3, 1), (i + 11, 0), (i + 23, 0)):
        b = bars.drop(index=gone).reset_index(drop=True)
        assert len(anatomy.windows(b, data.atr(b), s)[0]) == kept, gone - i


def test_the_clock_follows_new_york_and_london_apart():
    assert list(anatomy.clock(["2023-01-10", "2023-07-10"], "08:30").strftime("%H:%M")) == ["13:30", "12:30"]
    york_, london = (anatomy.clock(["2023-03-10", "2023-03-15", "2023-03-29", "2023-10-31"], at, z) for at, z in (("03:00", ZONE), ("08:00", "Europe/London")))
    assert list((london - york_) / pd.Timedelta("1h")) == [0, 1, 0, 1]
    assert len(anatomy.clock(["2023-03-12"], "02:30")) == 0


def test_free_counts_the_hour_before_and_stops_when_the_window_ends():
    t = york("2023-03-14 10:00")
    for other, free in (("2023-03-14 08:59", True), ("2023-03-14 09:00", False), ("2023-03-14 10:00", False), ("2023-03-14 11:59", False), ("2023-03-14 12:00", True)):
        assert anatomy.free(t, york(other))[0] == free, other


def test_ordinary_hours_hold_no_opening_and_no_release():
    e = releases(("2023-03-14 08:30", "cpi"), ("2023-03-14 08:30", "retail"), ("2023-03-22 14:00", "fomc"))
    s = anatomy.starts("2023-03-01", "2023-03-31", e)
    clock_ = s.time.dt.tz_convert(ZONE).dt.strftime("%H:%M")
    plain = s.group == "ORDINARY"
    assert set(clock_[plain]) <= {f"{h:02}:{m}" for h in (18, 19, 20, 21, 22, 23, 0, 1, 4, 5, 6, 12, 13, 14, 15) for m in ("00", "30")} - {"18:00", "01:30", "04:00", "06:30", "12:00", "15:30"}
    day = s.time.dt.tz_convert(ZONE).dt.strftime("%m-%d")
    assert not ((day == "03-22") & plain & clock_.isin(["12:30", "13:00", "14:00", "15:00"])).any() and ((day == "03-22") & plain & (clock_ == "12:00")).sum() == 0
    assert not ((day == "03-14") & (s.group == "US_EQUITIES")).any() and ((day == "03-14") & (s.group == "PM_FIX")).sum() == 1 and not ((day == "03-14") & (s.group == "PM_FIX_NO_RELEASE_ALL_DAY")).any()
    assert (s.group == "CPI").sum() == 1 and (s.group == "CPI_ALONE").sum() == 0 and (s.group == "ANY_0830").sum() == 1
    assert not ((day == "03-14") & (s.group == "CLOCK_0830")).any() and not ((day == "03-22") & (s.group == "CLOCK_1400")).any()
    between = s[plain & (day == "03-15")].time  # New York has summer time and London not: its opening is 04:00 there
    assert "04:30" not in set(between.dt.tz_convert(ZONE).dt.strftime("%H:%M"))


def test_a_drawn_quantile_is_that_of_the_repeated_values():
    rng = np.random.default_rng(3)
    v, week = np.sort(rng.normal(size=60)), rng.integers(0, 12, 60)
    weight = rng.multinomial(12, np.full(12, 1 / 12), 40)
    for q in (0.5, 0.75):
        got = anatomy.quantiles(v, week, weight, q)
        assert np.allclose(got, [np.percentile(np.repeat(v, w[week]), 100 * q) for w in weight])
    assert np.isnan(anatomy.quantiles(v[:1], week[:1], np.zeros((1, 12), int), 0.5)).all()


def test_shares_of_few_releases_get_the_wilson_interval():
    low, high = anatomy.wilson(0.0, 10)
    assert abs(low) < 1e-9 and np.isclose(high, 27.75, atol=0.01)
    low, high = anatomy.apart(50, 20, 20, 300)
    (a, b), (c, d) = (29.93, 70.07), (15.87, 24.89)  # the two intervals by themselves, from a table
    assert np.isclose(low, 30 - np.hypot(50 - a, d - 20), atol=0.02) and np.isclose(high, 30 + np.hypot(b - 50, 20 - c), atol=0.02)


def test_clear_wants_both_new_epochs():
    rows = [dict(group="CPI", question="total_60", against="USUAL", epoch=e, side=v) for e, v in zip((*anatomy.EPOCHS, anatomy.TOGETHER), (-1, 1, 1, 1))]
    rows += [dict(group="NFP", question="total_60", against="USUAL", epoch=e, side=v) for e, v in zip((*anatomy.EPOCHS, anatomy.TOGETHER), (1, 1, 0, 1))]
    t = anatomy.clear(rows).set_index(["group", "epoch"])
    assert (t.loc["CPI"].CLEAR == 1).all() and (t.loc["NFP"].CLEAR == 0).all() and t.MAIN.all()
    assert sum(len(anatomy.asked(g)) for g in (*anatomy.RELEASES, *anatomy.OPENINGS)) == 78


# Part 0


@pytest.fixture(scope="module")
def spikes():
    """Two and a half years of minutes near the releases, each with a jump in minute 0, and a note that moves the other way in the same bar."""
    days = pd.date_range("2023-01-03", "2026-06-20", freq="12D")
    e = pd.concat([releases(*[(f"{d + pd.Timedelta(days=(7 - d.dayofweek) % 7 if d.dayofweek > 4 else 0):%Y-%m-%d} {at}", k) for d in days[i::3]]) for i, (k, at) in enumerate((("cpi", "08:30"), ("nfp", "08:30"), ("fomc", "14:00")))]).sort_values("release_utc", ignore_index=True)
    t = pd.DatetimeIndex(np.unique(np.concatenate([pd.date_range(x - pd.Timedelta("4h"), x + pd.Timedelta("4h"), freq="1min", inclusive="left").to_numpy() for x in e.release_utc])), tz="UTC")
    rng = np.random.default_rng(8)
    move = rng.normal(0, 1e-4, len(t))
    move[np.isin(t, e.release_utc)] *= 30
    gold = pd.Series(7 + np.cumsum(move), t)
    minutes = pd.DataFrame(dict(time=t, open=np.exp(gold - move), close=np.exp(gold)))
    minutes["high"], minutes["low"] = minutes[["open", "close"]].max(axis=1), minutes[["open", "close"]].min(axis=1)
    g = minutes.set_index("time").resample("5min")
    five = pd.DataFrame(dict(open=g.open.first(), high=g.high.max(), low=g.low.min(), close=g.close.last())).dropna().reset_index()
    note = pd.Series(5 + 0.3 * np.log(five.close).to_numpy() + np.cumsum(rng.normal(0, 1e-5, len(five))), pd.DatetimeIndex(five.time) + pd.Timedelta("5min"))
    return minutes, five, note, e


def test_right_clocks_pass(spikes):
    table, odd, link, ok = clock.study(*spikes)
    assert ok and (table.peak_minute == 0).all() and (table.peak_bar == 0).all() and not odd["looks_an_hour_off"] and not odd["no_trading"] and (link.strongest_lag == 0).all()
    assert set(table.part) >= {"2022-2024", "2025-2026H1", "SUMMER", "WINTER", "BETWEEN"}


@pytest.mark.parametrize("hours", [-1, 1])
def test_a_calendar_that_is_an_hour_off_fails_and_says_where(spikes, hours):
    minutes, five, note, e = spikes
    table, odd, _, ok = clock.study(minutes, five, note, e.assign(release_utc=e.release_utc + pd.Timedelta(hours=hours)))
    assert not ok and (table.peak_minute_of_all == -60 * hours).all() and not table.PASSED[table.releases >= clock.FEW].any() and len(odd["looks_an_hour_off"]) > 0.9 * len(e)


def test_a_fault_of_summer_time_only_shows_in_the_season(spikes):
    minutes, five, note, e = spikes
    wrong = clock.season(e.release_utc) == "SUMMER"
    table, _, _, ok = clock.study(minutes, five, note, e.assign(release_utc=e.release_utc + pd.to_timedelta(np.where(wrong, 1, 0), unit="h")).sort_values("release_utc", ignore_index=True))
    seen = table[table.kind == "all"].set_index("part").PASSED
    assert not ok and not seen["SUMMER"] and seen["WINTER"] and seen["BETWEEN"]


@pytest.mark.parametrize("bars_late", [-1, 1, 12])
def test_a_note_that_is_late_fails(spikes, bars_late):
    minutes, five, note, e = spikes
    _, _, link, ok = clock.study(minutes, five, note.set_axis(note.index + pd.Timedelta(minutes=5 * bars_late)), e)
    assert not ok and (link.strongest_lag == bars_late).all()


# Part 2


def slow_race(path, there, side):
    """The race bar by bar, in plain words."""
    out = {}
    for m in race.MINUTES:
        forward = against = 0.0
        met, same = [], False
        for i in range(m // 5):
            if not there[i]:
                continue
            a, b = (path[i, 1], -path[i, 2]) if side > 0 else (-path[i, 2], path[i, 1])
            new = [n for n, yes in (("half", b >= 0.5), ("back", b >= 1.5), ("far", b >= 2.0), ("little", a >= 0.5), ("up", a >= 1.5)) if yes and n not in met]
            same |= "half" in new and "up" in new
            met += new  # against is put before forward when one bar reaches both
            forward, against = max(forward, a), max(against, b)
        order = {n: met.index(n) for n in met}
        late = 99
        up, half, back, far = (order.get(n, late) for n in ("up", "half", "back", "far"))
        out[f"ran_{m}"] = up < half
        out[f"hunt_{m}"] = half < up and back < up
        out[f"hunt_far_{m}"] = half < up and far < up
        out[f"ran_late_{m}"] = half < up < back
        out[f"went_on_{m}"] = up < back
        out[f"fell_back_{m}"] = half < up and up == back == late
        out[f"still_{m}"] = up == half == late
        out[f"further_{m}"] = 1.0 if forward > against else 0.5 if forward == against else 0.0
        out[f"mfe_{m}"], out[f"mae_{m}"], out[f"same_bar_{m}"] = forward, against, same
        out[f"ended_{m}"] = side * path[: m // 5][there[: m // 5]][-1, 3]
    return out


def test_the_race_is_what_a_slow_count_gives(paths):
    path, there = paths
    for side in (1.0, -1.0):
        x = race.race(path, there, np.full(len(path), side))
        other = race.race(path, there, np.full(len(path), -side))
        for i in range(len(path)):
            for n, v in slow_race(path[i], there[i], side).items():
                assert np.isclose(x[i, race.AT[n]], float(v)), (i, n)
        for m in race.MINUTES:
            assert (x[:, race.AT[f"mirror_{m}"]] >= 0).all()
            whole = sum(x[:, race.AT[f"{n}_{m}"]] for n in ("ran", "ran_late", "hunt", "fell_back", "still"))
            assert (whole == 1).all()
            clean = (x[:, race.AT[f"same_bar_{m}"]] == 0) & (other[:, race.AT[f"same_bar_{m}"]] == 0)
            assert (x[clean, race.AT[f"mirror_{m}"]] == other[clean, race.AT[f"ran_{m}"]]).all() and (x[:, race.AT[f"went_on_{m}"]] == other[:, race.AT[f"hunt_{m}"]]).all()
            assert (x[:, race.AT[f"went_on_{m}"]] == x[:, race.AT[f"ran_{m}"]] + x[:, race.AT[f"ran_late_{m}"]]).all()
    assert x[:, race.AT["ran_120"]].sum() > 20 and x[:, race.AT["hunt_120"]].sum() > 20


def test_a_bar_that_reaches_both_marks_counts_as_against_first():
    path, there = np.zeros((1, 24, 4)), np.ones((1, 24), bool)
    path[0, 3] = 0, 1.6, -0.6, 0
    x = race.race(path, there, np.ones(1))[0]
    assert x[race.AT["ran_60"]] == 0 and x[race.AT["ran_late_60"]] == 1 and x[race.AT["fell_back_60"]] == 0 and x[race.AT["same_bar_60"]] == 1 and x[race.AT["mirror_60"]] == 0


def test_breaks_are_the_first_each_way_outside_releases(bars):
    e = releases(("2023-03-14 08:30", "cpi"), ("2023-05-03 14:00", "fomc"))
    s = race.starts(bars, e)
    ny = s.time.dt.tz_convert(ZONE)
    minute = ny.dt.hour * 60 + ny.dt.minute
    for w, (a, b) in race.WINDOWS.items():
        on = s.window == w
        assert (minute[on] > a).all() and (minute[on] <= b).all()
    broke = s[s.level.isin(race.LEVELS)]
    assert not broke.assign(date=ny.dt.date).duplicated(["level", "window", "side", "date"]).any() and len(broke) > 40
    assert not ((ny.dt.strftime("%m-%d") == "03-14") & (s.level != "ORDINARY") & (minute > 390) & (minute < 571)).any()
    close = pd.Series(bars.close.to_numpy(), bars.time + pd.Timedelta("5min"))
    day = pd.Series((bars.time.dt.tz_convert(ZONE).dt.tz_localize(None) + pd.Timedelta("7h")).dt.floor("D").to_numpy(), bars.index)
    top = bars.groupby(day.to_numpy()).high.max()
    for r in broke[(broke.level == "YESTERDAY") & (broke.side == 1)].itertuples():
        today = (r.time - pd.Timedelta("5min")).tz_convert(ZONE).tz_localize(None).floor("D")
        before = top.index[top.index < today][-1]
        assert close[r.time] > top[before]


def test_a_break_is_known_at_its_close_and_measured_after(bars):
    e = releases(("2023-03-14 08:30", "cpi"))
    s, path, there = race.prepare(bars, e)
    cut = pd.Timestamp("2023-04-20 12:00", tz="UTC")
    later = bars.copy()
    later.loc[later.time >= cut, ["open", "high", "low", "close"]] *= 1.03
    a, b = race.starts(bars, e), race.starts(later, e)
    old = [x[(x.time <= cut) & x.level.isin(race.LEVELS + race.CHECKS)].reset_index(drop=True) for x in (a, b)]
    assert len(old[0]) > 30
    pd.testing.assert_frame_equal(*old)
    k = int(np.flatnonzero((s.level == "YESTERDAY").to_numpy())[3])
    i = int(np.flatnonzero(bars.time + pd.Timedelta("5min") == s.time[k])[0])
    assert np.isclose(path[k, 0, 3], (bars.close[i + 1] - bars.close[i]) / data.atr(bars)[i])


def clear_runs(seed, push):
    """Breaks that are pushed on by `push` a bar, against bars that are not. The four answers about RAN: 1 or -1 when CLEAR, else 0."""
    rng = np.random.default_rng(seed)
    n, week = 900, pd.to_datetime("2022-01-03") + pd.to_timedelta(np.repeat(np.arange(225), 4) * 7, unit="D")
    s = pd.DataFrame(dict(level=np.repeat(["YESTERDAY", "SAME_CLOCK", "ORDINARY"], 300), window=np.repeat(["LONDON", "LONDON", "ANY"], 300), side=np.repeat([1, 0, 0], 300), half_hour=7))
    s["week"], s["epoch"] = np.tile(week[:300], 3), np.tile(np.repeat([0, 1, 2], 100), 3)
    close = np.cumsum(rng.normal(0, 0.25, (n, 24)), 1) + np.where((s.level == "YESTERDAY").to_numpy()[:, None], push * np.arange(1, 25), 0)
    opened = np.c_[np.zeros(n), close[:, :-1]]
    path = np.stack([opened, np.maximum(opened, close) + 0.02, np.minimum(opened, close) - 0.02, close], 2)
    a = race.study(s, path, np.ones((n, 24), bool), coins=60, draws=300)[1]
    return a[(a.level == "YESTERDAY") & (a.question == "ran") & (a.minutes == 120) & (a.epoch == anatomy.TOGETHER)].CLEAR.to_numpy()


def test_breaks_that_run_are_found_and_luck_is_not():
    """The price goes on after a break in one market and not in the other."""
    assert (clear_runs(1, 0.12) == 1).all()
    assert sum(np.abs(clear_runs(seed, 0.0)).sum() for seed in range(20)) <= 3  # of 80


# Part 3


@pytest.fixture(scope="module")
def years():
    """A tape of daily size: five-minute bars would be slow, so the days are made straight."""
    return tape("2023-01-02", "2024-03-01", seed=6)


def markets(bars, seed=9):
    """Every other market by its own wandering, hourly, and two daily numbers."""
    rng, hours_ = np.random.default_rng(seed), pd.date_range(bars.time.iloc[0], bars.time.iloc[-1], freq="1h")
    o = {k: pd.Series(np.cumsum(rng.normal(0, 1e-3, len(hours_))), hours_) for k in multi.MARKETS}
    close = pd.date_range("2022-12-01 17:00", "2024-03-01 17:00", freq="B", tz=ZONE).tz_convert("UTC")
    return o | {k: pd.Series(np.cumsum(rng.normal(0, 0.1, len(close))) + 20, close) for k in ("VIX", "REAL_YIELD")}


def test_days_end_at_five_in_new_york(years):
    d = multi.days(years)
    assert (d.end.dt.tz_convert(ZONE).dt.hour == 17).all() and d.index.dayofweek.max() == 4
    last = years[years.time < d.end.iloc[10]].close.iloc[-1]
    assert d.close.iloc[10] == last
    span = np.maximum(d.high, d.close.shift()) - np.minimum(d.low, d.close.shift())
    atr = (d.high - d.low).iloc[0]
    for v in span.iloc[1:30]:
        atr += (v - atr) / 14
    assert np.isclose(d.atr.iloc[29], atr)


def test_signs_do_not_look_ahead(years):
    o, d = markets(years), multi.days(years)
    a = multi.signs(d, o)
    k = 180
    cut = d.end.iloc[k]
    later = years.copy()
    later.loc[later.time >= cut, ["open", "high", "low", "close"]] *= 1.1
    o2 = {n: v.where(v.index <= cut, v + np.linspace(1, 5, len(v))) for n, v in o.items()}
    b = multi.signs(multi.days(later), o2)
    assert set(a) == set(b) and len(a) == 33
    for n in a:
        assert (a[n][: k + 1] == b[n][: k + 1]).all(), n
        assert (a[n] != b[n])[k + 1 :].any() or n in ("TREND_CALM", "TREND_WILD", "VOTE", "TREND_D1", "OVER_20D", "OVER_50D", "TREND_W1", "GOLD_20D"), n


def test_signs_point_the_way_they_are_named(years):
    d = multi.days(years)
    flat = {k: pd.Series(np.zeros(len(d)), d.end) for k in (*multi.MARKETS, "VIX", "REAL_YIELD")}
    rise = pd.Series(np.arange(len(d)) * 1.0, d.end)
    up = multi.signs(d, flat | dict(NOTE=rise, REAL_YIELD=rise, VIX=rise, SILVER=rise, STOCKS=rise, OIL=-rise))
    assert (up["NOTE_3D"][5:] == 1).all() and (up["REAL_YIELD_3D"][5:] == -1).all() and (up["VIX_3D"][5:] == 1).all() and (up["VIX_HIGH"][200:] == 1).all()
    assert (up["SILVER_3D"][5:] == 1).all() and (up["STOCKS_3D"][5:] == -1).all() and (up["OIL_3D"][5:] == -1).all()
    gold = np.sign(d.close.diff(3)).to_numpy()
    assert (up["GOLD_3D"][5:] == gold[5:]).all() and (up["COPPER_3D"][5:] == -gold[5:]).all()
    mean = d.close.rolling(20).mean()
    assert (up["OVER_20D"][30:] == np.sign(d.close - mean).to_numpy()[30:]).all()
    votes = up["REAL_YIELD_5D"] + up["NOTE_5D"] + up["SILVER_5D"] + up["TREND_D1"]
    assert (up["VOTE"] == np.where(np.abs(votes) >= 2, np.sign(votes), 0)).all()


def test_the_weekly_mean_holds_only_whole_weeks(years):
    d, o = multi.days(years), markets(years)
    got, week = multi.signs(d, o)["TREND_W1"], (d.index - pd.to_timedelta(d.index.dayofweek, unit="D"))
    ends = d.close.groupby(week).last()
    for i in range(150, len(d), 11):
        before = ends[ends.index < week[i]].iloc[-20:]
        assert got[i] == np.sign(d.close.iloc[i] - before.mean())


def slow_points(s, y, block):
    """Points and uncertainty from the definition: what each day adds, summed in blocks."""
    n, on, mean = len(y), s != 0, y.mean()
    points = (s * (y - mean))[on].mean()
    each = np.where(on, s * (y - mean) - points, 0) / on.sum() - s.sum() / on.sum() * (y - mean) / n
    sums = np.array([each[block == b].sum() for b in np.unique(block)])
    return points, np.sqrt((sums**2).sum() * len(sums) / (len(sums) - 1))


def test_points_and_their_uncertainty():
    rng = np.random.default_rng(5)
    s, y, block = rng.choice((-1.0, 0.0, 1.0), 300, p=(0.2, 0.2, 0.6)), rng.choice((-1.0, 1.0), 300, p=(0.4, 0.6)), np.arange(300) // 20
    assert np.allclose(multi._points(s, y, block, 15), slow_points(s, y, block))
    right, up, calls = (s * y > 0).sum() / (s != 0).sum(), (y > 0).mean(), (s > 0).sum() / (s != 0).sum()
    assert np.isclose(50 * multi._points(s, y, block, 15)[0], 100 * (right - up * calls - (1 - up) * (1 - calls)))
    assert abs(multi._points(np.ones(300), y, block, 15)[0]) < 1e-12  # always up is never better than luck


TABLE = multi.Table


def made(seed, edge):
    """A table of 12 years of days where one sign is right a little too often for the next day."""
    rng, t = np.random.default_rng(seed), object.__new__(TABLE)
    t.day = pd.bdate_range("2011-01-03", "2026-06-30")
    n = len(t.day)
    t.names, t.sign = ("A", "B", "C"), rng.choice((-1.0, 1.0), (3, n))
    y = np.where(rng.random(n) < 0.5 + edge, t.sign[1], -t.sign[1]) * np.abs(rng.normal(size=n))
    t.move = {h: np.r_[y[: n - h], np.full(h, np.nan)] if h == 1 else np.r_[rng.normal(size=n - h), np.full(h, np.nan)] for h in multi.AHEAD}
    t.epoch = np.select([t.day.year <= 2021, t.day.year <= 2024], [0, 1], 2)
    t.block = ((t.day - pd.Timestamp("2010-12-27")).days // 28).to_numpy()
    return t


def test_a_sign_that_knows_is_stable_and_luck_is_not(monkeypatch):
    for edge, found in ((0.12, 1), (0.0, 0)):
        monkeypatch.setattr(multi, "Table", lambda bars, o: made(3, edge))
        table, v, told = multi.study(None, {"x": 1}, 600)
        assert told["stable"] == found and told["cells"] == 9 and len(table) == 27
        if found:
            best = v.iloc[0]
            assert best.sign == "B" and best.days == 1 and best.STABLE and best.side == 1