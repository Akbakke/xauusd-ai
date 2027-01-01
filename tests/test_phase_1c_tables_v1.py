# ruff: noqa: F811
"""The tables and answers of phase 1C against slow counts, the clock times of every group, and the files of the run. Invented prices only."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from gx1.gbdt import data
from gx1.studies import break_race_v1 as race
from gx1.studies import clock_check_v1 as clock
from gx1.studies import multi_day_v1 as multi
from gx1.studies import phase_1c_v1 as run
from gx1.studies import range_anatomy_v1 as anatomy
from tests.test_phase_1c_v1 import ZONE, bars, made, markets, releases, slow_points, spikes, tape, years, york  # noqa: F401

FIVE = pd.Timedelta("5min")
SPANS = {"2011-2021": [0], "2022-2024": [1], "2025-2026H1": [2], "2022-2026H1": [1, 2]}


def walk(rng, size):
    """Windows of 24 bars from 0, each with its own size."""
    close = np.cumsum(rng.normal(0, 0.25, (len(size), 24)), 1) * np.asarray(size)[:, None]
    opened = np.c_[np.zeros(len(size)), close[:, :-1]]
    return np.stack([opened, np.maximum(opened, close) + 0.05, np.minimum(opened, close) - 0.05, close], 2), np.ones((len(size), 24), bool)


def one_way(n, side=1.0):
    """Windows that go 0.3 the same way in every bar."""
    close = 0.3 * np.arange(1, 25)
    path = np.stack([close - 0.3, close, close - 0.3, close], 1)
    path = path if side > 0 else -path[:, [0, 2, 1, 3]]
    return np.repeat(path[None], n, 0), np.ones((n, 24), bool)


def draws(v, week, weight, what, heavy=None):
    """A number in each draw of weeks, every value standing there as many times as its week was drawn."""
    ok = np.isfinite(v)
    v, week, heavy = v[ok], week[ok], np.ones(ok.sum()) if heavy is None else heavy[ok]
    with np.errstate(invalid="ignore"):
        return np.array([what(np.repeat(v, w[week])) if what is np.median else (v * heavy * w[week]).sum() / (heavy * w[week]).sum() for w in weight])


def middle95(v):
    return np.percentile(v[np.isfinite(v)], [2.5, 97.5])


# Part 0


def test_seasons_and_epochs_by_date():
    assert list(clock.season(york("2023-01-10 08:30", "2023-03-15 08:30", "2023-07-10 08:30", "2023-10-31 08:30"))) == ["WINTER", "BETWEEN", "SUMMER", "BETWEEN"]
    assert list(clock.epoch(york("2021-12-31 18:00", "2022-01-03 08:30", "2024-12-31 18:00", "2025-01-02 08:30"))) == ["2011-2021", "2022-2024", "2022-2024", "2025-2026H1"]


def test_a_bar_that_is_missing_is_not_the_next_one():
    got = clock.grid(np.array([0, 5, 15]) * clock.MINUTE, np.array([1.0, 2, 3]), np.array([0]), np.arange(-1, 5), 5)
    assert np.allclose(got, [[np.nan, 1, 2, np.nan, 3, np.nan]], equal_nan=True)
    _, move = clock.moves(pd.to_datetime([0, 5, 15, 20], unit="m", utc=True), [1.0, 2, 4, 7])
    assert np.allclose(move, [1, np.nan, 3], equal_nan=True)


def test_each_demand_of_the_clock_fails_by_itself(spikes):
    minutes, five, _, e = spikes
    early = clock.releases(minutes.assign(time=minutes.time - pd.Timedelta("1min")), five, e)[0]
    asked = early.peak_asked
    assert (early.peak_minute == -1).all() and (early.peak_bar == 0).all() and asked.sum() == 9 and not early.PASSED[asked].any()
    second = clock.releases(minutes.assign(time=minutes.time + pd.Timedelta("1min")), five, e)[0]
    assert (second.peak_minute == 1).all() and second.PASSED.all()  # the jump may come in the second minute
    late = clock.releases(minutes, five.assign(time=five.time + FIVE), e)[0]
    assert (late.peak_minute == 0).all() and (late.peak_bar == 5).all() and not late.PASSED[asked].any()
    loud, at = minutes.copy(), e.release_utc
    before, now = loud.time.isin(at - pd.Timedelta("1h")), loud.time.isin(at)
    loud.loc[before, "high"] = loud.low[before].to_numpy() + 0.95 * (loud.high - loud.low)[now].to_numpy()
    other = clock.releases(loud, five, e)[0]
    assert (other.peak_minute == 0).all() and (other.jump_hour_early > 5 * other.jump_hour_late).all() and not other.PASSED[asked].any()
    both, before = minutes.copy(), minutes.time.isin(at - pd.Timedelta("1min"))
    both.loc[before, "high"] = both.low[before].to_numpy() + 1.2 * (both.high - both.low)[now].to_numpy()
    sooner = clock.releases(both, five, e)[0]  # the largest minute is the one before, and the jump at T is still twice that an hour away
    assert (sooner.peak_minute == -1).all() and (sooner.jump > 2 * sooner[["jump_hour_early", "jump_hour_late"]].max(axis=1)).all() and not sooner.PASSED[asked].any()


def test_a_note_that_goes_the_other_way_still_shows_the_same_bar(spikes):
    minutes, five, note, e = spikes
    link = clock.study(minutes, five, -note, e)[2]
    assert (link.strongest_lag == 0).all() and (link["lag_+0"] < -0.9).all()


def test_the_profile_is_the_middle_release_and_the_whole_range(spikes):
    minutes, five, _, e = spikes
    there_and_back = minutes.assign(close=minutes.close.where(~minutes.time.isin(e.release_utc), minutes.open))
    wild = there_and_back.copy()
    wild.loc[wild.time == e.release_utc[40] + pd.Timedelta("40min"), "high"] *= 3
    table = clock.releases(wild, five, e)[0]
    assert (table.peak_minute == 0).all() and table.PASSED.all()


def test_one_kind_or_one_season_that_is_wrong_is_enough(spikes):
    minutes, five, note, e = spikes
    for name, wrong in ((("cpi", "2022-2024"), (e.event == "cpi") & (clock.epoch(e.release_utc) == "2022-2024")), (("all", "BETWEEN"), pd.Series(clock.season(e.release_utc) == "BETWEEN"))):
        moved = e.assign(release_utc=e.release_utc + pd.to_timedelta(np.where(wrong, 60, 0), unit="min")).sort_values("release_utc", ignore_index=True)
        table, _, link, ok = clock.study(minutes, five, note, moved)
        passed = table.set_index(["kind", "part"]).PASSED
        assert not ok and link.PASSED.all() and not passed[name] and passed["nfp"].all() and passed["fomc"].all()


def test_a_release_while_gold_is_shut_is_named_and_not_counted(spikes):
    minutes, five, note, e = spikes
    shut = minutes[(minutes.time < e.release_utc[5] - pd.Timedelta("30min")) | (minutes.time > e.release_utc[5] + pd.Timedelta("30min"))]
    table, odd, link, _ = clock.study(shut, five, note, e)
    assert len(odd["no_trading"]) == 1 and table[table.kind == "all"].releases.sum() == len(e) - 1
    full = clock.together((pd.DatetimeIndex(five.time) + FIVE, np.log(five.close)), (note.index, note.to_numpy()), e).set_index("part")
    assert set(full.index) == {"2022-2024", "2025-2026H1", "SUMMER", "WINTER", "BETWEEN", "NEW_NOTE_FILE"} and (full["lag_+0"] > 0.9).all()
    assert all(full.pairs[p] == 18 * (clock.season(e.release_utc) == p).sum() for p in ("SUMMER", "WINTER", "BETWEEN"))


STEPS = 12  # small steps in a minute, so that its range is that of a real path


def calendar():
    """Six kinds of releases from 2011 to June 2026 on weekdays, the Fed eight times a year from 2013."""
    rows = []
    for m in pd.date_range("2011-01-01", "2026-06-01", freq="MS"):
        for kind, day in dict(nfp=4, cpi=11, retail=13, ppi=15, gdp=26).items():
            rows.append((kind, m + pd.Timedelta(days=day), "08:30"))
        if m.month in (1, 3, 5, 6, 7, 9, 11, 12) and m.year >= 2013:
            rows.append(("fomc", m + pd.Timedelta(days=18), "14:00"))
    return releases(*((f"{d + pd.Timedelta(days=max(0, 7 - d.dayofweek) if d.dayofweek > 4 else 0):%Y-%m-%d} {at}", k) for k, d, at in rows))


def lively(seed, e):
    """Minutes round the releases as gold might have them: days and minutes that differ, more life in the morning, a jump when stocks open and a press conference half an hour after the Fed."""
    rng, at = np.random.default_rng(seed), clock.stamps(e.release_utc) // clock.MINUTE
    m = np.unique((np.unique(at)[:, None] + np.arange(-220, 221)).ravel())
    time = pd.to_datetime(m, unit="m", utc=True).as_unit("ns")
    ny = time.tz_convert(ZONE)
    minute, day = (ny.hour * 60 + ny.minute).to_numpy(), pd.factorize(ny.date)[0]
    life = np.interp(minute, [0, 180, 499, 500, 510, 600, 780, 900], [0.7, 1.1, 1.05, 1.3, 1.45, 1.6, 1.0, 0.9])
    life = life * np.where(minute >= 570, 1 + 0.5 / (1 + np.maximum(minute - 570, 0) / 10), 1) * np.exp(rng.normal(0, 0.35, day.max() + 1))[day] * np.exp(rng.normal(0, 0.3, len(m)))
    add = np.zeros(len(m))
    for t, kind in zip(at, e.event):
        i = np.searchsorted(m, t) + np.arange(220)
        add[i] += (dict(cpi=9, nfp=11, fomc=7).get(kind, 3) * np.exp(rng.normal(0, 0.6)) - 1) * (0.7 * np.exp(-np.arange(220)) + 0.3 / (1 + np.arange(220) / 10))
        if kind == "fomc":
            life[i[0] - 60 : i[0]] *= 0.7
            add[i[30:]] += 4 * np.exp(rng.normal(0, 0.5)) / (1 + np.arange(190) / 25)
    size = 1e-4 * life * (1 + np.maximum(add, 0))
    way = np.cumsum(rng.normal(size=(len(m), STEPS)) * size[:, None] / np.sqrt(STEPS), 1)
    close = 7.5 + np.cumsum(way[:, -1])
    opened = np.r_[7.5, close[:-1]]
    minutes = pd.DataFrame(dict(time=time, open=np.exp(opened), high=np.exp(opened + np.maximum(way.max(1), 0)), low=np.exp(opened + np.minimum(way.min(1), 0)), close=np.exp(close)))
    five = minutes.groupby(minutes.time.dt.floor("5min")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index()
    note = pd.Series(4.8 + np.cumsum(0.15 * (close - opened) + 0.2 * size * rng.normal(size=len(m))), time)
    note = note.groupby(note.index.floor("5min")).last()
    return minutes, five, note.set_axis(note.index + FIVE), e


@pytest.fixture(scope="module")
def life():
    return lively(1, calendar())


def test_right_clocks_pass_with_a_press_conference_and_the_opening_of_stocks(life):
    table, _, link, ok = clock.study(*life)
    assert ok, (table[~table.PASSED], link[~link.PASSED])
    assert (table.away < 30).all() and len(table) == 6 * 3 + 3 + 9 + 16 and set(link.part) == {*clock.EPOCHS, *clock.SEASONS, "OLD_NOTE_FILE", "NEW_NOTE_FILE"}


@pytest.mark.parametrize("name", ["all late", "all early", "ppi", "three small kinds in the last epoch", "the first three years", "the winters of one epoch", "a day early"])
def test_an_hour_wrong_in_a_part_of_the_calendar_is_seen(life, name):
    minutes, five, note, e = life
    epoch, kind, year = clock.epoch(e.release_utc), e.event, e.release_utc.dt.year
    on, by = {"all late": (kind != "", 60), "all early": (kind != "", -60), "ppi": (kind == "ppi", 60), "three small kinds in the last epoch": (kind.isin(("ppi", "retail", "gdp")) & (epoch == "2025-2026H1"), 60),
              "the first three years": (year <= 2013, 60), "the winters of one epoch": ((clock.season(e.release_utc) == "WINTER") & (epoch == "2022-2024"), 60), "a day early": (kind == "cpi", -1440)}[name]
    moved = e.assign(release_utc=e.release_utc + pd.to_timedelta(np.where(on, by, 0), unit="min")).sort_values("release_utc", ignore_index=True)
    table, _, link, ok = clock.study(minutes, five, note, moved)
    assert not ok and (name == "a day early" or not table.PASSED.all())  # there gold is shut on most of the wrong days, and that is a fault too


@pytest.mark.parametrize("late", [1, 12])
def test_a_fault_in_the_old_file_of_the_note_alone_is_seen(life, late):
    minutes, five, note, e = life
    old = note.index < clock.NOTE_JOINED
    both = pd.concat([note[old].set_axis(note.index[old] + late * FIVE), note[~old]])
    link = clock.study(minutes, five, both[~both.index.duplicated()].sort_index(), e)[2].set_index("part")
    assert not link.PASSED["OLD_NOTE_FILE"] and link.PASSED["NEW_NOTE_FILE"]


# Part 1


def test_quiet_days_are_no_thursdays_and_not_the_first_five_weekdays():
    days = pd.date_range("2023-05-01", "2023-05-31", freq="B")
    got = anatomy.quiet(york(*(f"{d:%Y-%m-%d} 10:00" for d in days)))
    assert [d.day for d in days[got]] == [8, 9, 10, 12, 15, 16, 17, 19, 22, 23, 24, 26, 29, 30, 31]
    first = anatomy.quiet(york("2023-04-03 10:00", "2023-04-07 10:00", "2023-04-10 10:00"))  # the month begins on a Saturday
    assert list(first) == [False, False, True]


def test_the_clock_time_of_every_group():
    s = anatomy.starts("2023-03-01", "2023-04-07", releases(("2023-03-08 08:30", "cpi"), ("2023-03-22 14:00", "fomc")))
    at = {g: set(t.dt.tz_convert("Europe/London" if g.endswith("BY_LONDON") else ZONE).dt.strftime("%H:%M")) for g, t in s.groupby("group").time}
    openings = dict(LONDON_OPEN="03:00", COMEX_0800="08:00", COMEX_0820="08:20", US_EQUITIES="09:30", PM_FIX="10:00", LONDON_CLOSE="11:00")
    want = openings | {f"{k}_NO_RELEASE_ALL_DAY": v for k, v in openings.items()} | {f"{k}_QUIET": openings[k] for k in ("COMEX_0800", "COMEX_0820", "US_EQUITIES", "PM_FIX")} | dict(LONDON_OPEN_BY_LONDON="08:00", PM_FIX_BY_LONDON="15:00", LONDON_CLOSE_BY_LONDON="16:00", CLOCK_0830="08:30", CLOCK_1400="14:00", CPI="08:30", ANY_0830="08:30", FOMC="14:00")
    assert {k: v for k, v in at.items() if not k.startswith("ORDINARY")} == {k: {v} for k, v in want.items()}


@pytest.mark.parametrize("year", [2021, 2024])
def test_a_start_belongs_to_its_year_and_its_trading_week(year):
    b, sunday = tape(f"{year}-12-10", f"{year + 1}-01-20"), {2021: "2022-01-09", 2024: "2025-01-12"}[year]
    s = pd.DataFrame(dict(group="X", time=york(f"{year}-12-30 10:00", f"{year + 1}-01-05 10:00" if year == 2021 else "2025-01-07 10:00", f"{sunday} 19:00")))
    out = anatomy.windows(b, data.atr(b), s)[0]
    first = 0 if year == 2021 else 1
    assert list(out.epoch) == [first, first + 1, first + 1]
    monday = pd.Timestamp(sunday) + pd.Timedelta("1D")
    assert list(out.week) == [(t - pd.Timedelta(days=t.dayofweek)) for t in out.time[:2].dt.tz_convert(ZONE).dt.tz_localize(None).dt.floor("D")] + [monday]


def test_two_bars_may_be_missing_and_not_three(bars):
    at = york("2023-03-14 08:30")
    s, i = pd.DataFrame(dict(group=["CPI"], time=at)), int(np.flatnonzero(bars.time == at[0])[0])
    for gone, kept in (([3, 4], 1), ([3, 4, 5], 0)):
        b = bars.drop(index=[i + k for k in gone]).reset_index(drop=True)
        assert len(anatomy.windows(b, data.atr(b), s)[0]) == kept


def test_the_shares_ask_what_they_are_named():
    x = np.zeros((3, len(anatomy.NAMES)))
    for n, v in dict(opposite_60=(0.4, 0.5, 0.6), dominant_60=(0.7, 0.7, 0.7), kick=(0.4, 0.6, 0.6), back=(1, 1, 0), beyond=(1, 0, 1)).items():
        x[:, anatomy.AT[n]] = v
    yes = anatomy.rates(x)
    want = dict(whipsaw_60=(0, 0, 100), kicked=(0, 100, 100), back=(100, 100, 0), back_after_kick=(np.nan, 100, 0), beyond_after_kick=(np.nan, 0, 100))
    assert all(np.allclose(yes[n], v, equal_nan=True) for n, v in want.items())


def test_the_questions_and_the_epochs_are_those_of_the_plan():
    assert anatomy.asked("CPI") == [("total_60", "USUAL"), ("total_after5", "USUAL"), ("whipsaw_60", "USUAL"), ("kept_60", "USUAL"), ("back_after_kick", "USUAL"), ("whipsaw_60", "COIN"), ("kept_60", "COIN"), ("back_after_kick", "COIN")]
    assert anatomy.asked("PM_FIX") == [("total_60", "USUAL"), ("whipsaw_60", "USUAL"), ("kept_60", "USUAL"), ("whipsaw_60", "COIN"), ("kept_60", "COIN")]
    got = anatomy.epochs(pd.DataFrame(dict(epoch=[0, 1, 2])))
    assert {k: list(np.flatnonzero(v)) for k, v in got.items()} == SPANS
    assert len(anatomy.since(releases(("2010-12-31 08:30", "cpi"), ("2011-01-07 08:30", "nfp")))) == 1
    names = (*anatomy.RELEASES, *anatomy.OPENINGS, "CPI_ALONE", "ANY_0830")
    rows = [dict(group=g, question=q, against=a, epoch=e, side=0) for g in names for q in ("total_60", "total_after5", "whipsaw_60", "kept_60", "back_after_kick", "held_60") for a in ("USUAL", "COIN") for e in SPANS]
    t = anatomy.clear(rows)
    assert (t[t.MAIN].groupby("epoch").size() == 78).all() and not t[~t.group.isin(names[:12])].MAIN.any()


@pytest.mark.parametrize("sides, clear", [((0, 1, 1), 1), ((1, 0, 1), 0), ((1, 1, 0), 0), ((0, 1, -1), 0), ((1, -1, -1), -1)])
def test_clear_is_both_new_epochs_and_never_one(sides, clear):
    rows = [dict(group="CPI", level="YESTERDAY", window="LONDON", minutes=60, question="total_60", against="USUAL", epoch=e, side=v) for e, v in zip(anatomy.EPOCHS, sides)]
    assert (anatomy.clear(rows).CLEAR == clear).all() and (race.clear(pd.DataFrame(rows)).CLEAR == clear).all()


@pytest.fixture(scope="module")
def groups():
    """Six groups in three epochs, each with windows of its own size."""
    rng, many = np.random.default_rng(12), {"CPI": 25, "FOMC": 12, "LONDON_OPEN": 40, "CLOCK_0830": 60, "CLOCK_1400": 50, "ORDINARY": 90}
    size = {"CPI": 2.0, "FOMC": 0.8, "LONDON_OPEN": 1.2, "CLOCK_0830": 1.0, "CLOCK_1400": 0.8, "ORDINARY": 0.6}
    s = pd.DataFrame([dict(group=g, epoch=e, week=pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=int(60 * e + w))) for e in range(3) for g, n in many.items() for w in rng.integers(0, 30, n)])
    path, there = walk(rng, s.group.map(size) * (1 + 0.2 * s.epoch))
    return s, path, there


def test_the_table_of_sizes_is_what_a_slow_count_gives(groups):
    s, path, there = groups
    x = anatomy.measure(path, there)
    table = anatomy.numbers(s, x, 40).set_index(["group", "epoch"])
    assert len(table) == 24
    for (g, e), r in table.iterrows():
        on = s.epoch.isin(SPANS[e]).to_numpy()
        at, (week, weight) = np.flatnonzero(on & (s.group == g)), anatomy.draws_of(s, on, 40)
        assert (weight.sum(1) == s.week[on].nunique()).all() and r.starts == len(at) and r.weeks == s.week[at].nunique()
        v, w = x[at, anatomy.AT["total_60"]], 100.0 * (x[at, anatomy.AT["opposite_60"]] > 0.5)
        assert np.allclose([r.total_60, r.total_60_p75, r.whipsaw_60], [np.median(v), np.quantile(v, 0.75), w.mean()])
        assert np.allclose([r["total_60_over_1.5"], r["total_60_over_2"]], [100 * (v > 1.5).mean(), 100 * (v > 2).mean()]) and r.kicks == (x[at, anatomy.AT["kick"]] > 0.5).sum()
        assert np.isnan([*r["total_60_95"], *r["whipsaw_60_95"]]).all() == (g == "ORDINARY")
        if g != "ORDINARY":
            assert np.allclose(r["total_60_95"], middle95(draws(v, week[at], weight, np.median)), atol=1e-4)
            assert np.allclose(r["whipsaw_60_95"], anatomy.wilson(w.mean(), len(w)) if g in ("CPI", "FOMC") else middle95(draws(w, week[at], weight, np.mean)), atol=1e-4)


def test_the_answers_against_the_usual_are_what_a_slow_count_gives(groups):
    s, path, there = groups
    x = anatomy.measure(path, there)
    yes, name, t = anatomy.rates(x), s.group.to_numpy(), pd.DataFrame(anatomy.against_usual(s, x, 40))
    assert len(t) == 4 * (5 + 5 + 3 + 3 * 7) and {(r.group, r.side) for r in t.itertuples() if r.question == "total_60"} >= {("CPI", 1), ("FOMC", 0), ("LONDON_OPEN", 1)}
    for r in t.itertuples():
        on = s.epoch.isin(SPANS[r.epoch]).to_numpy()
        week, weight = anatomy.draws_of(s, on, 40)
        v, size = yes[r.question] if r.question in yes else x[:, anatomy.AT[r.question]], r.question in ("total_15", "total_60", "total_120", "total_after5", "dominant_60", "opposite_60")
        one, two = (np.flatnonzero(on & (name == g) & np.isfinite(v)) for g in (r.group, dict(CPI="CLOCK_0830", FOMC="CLOCK_1400", LONDON_OPEN="ORDINARY")[r.group]))
        if not len(one):
            assert np.isnan(r.gap) and r.side == 0 and r.cases == 0
            continue
        what = np.mean if r.question in yes else np.median
        a, b = what(v[one]), what(v[two])
        assert np.allclose([r.cases, r.value, r.other, r.gap], [len(one), a, b, a / b if size else a - b])
        if r.question in yes and r.group != "LONDON_OPEN":
            want = anatomy.apart(a, len(one), b, len(two))
        else:
            p, q = draws(v[one], week[one], weight, what), draws(v[two], week[two], weight, what)
            want = middle95(p / q if size else p - q)
        none = 1 if size else 0  # a size is so many times the usual, a shape is so much more
        assert np.allclose([r.low, r.high], want, atol=2e-4)
        assert r.side == (0 if min(len(one), len(two)) < 10 else 1 if r.low > none else -1 if r.high < none else 0)


def test_fewer_than_ten_cases_get_no_verdict():
    for n, side in ((9, 0), (10, 1)):
        s = pd.DataFrame(dict(group=(["CPI"] * n + ["CLOCK_0830"] * 40) * 3, epoch=np.repeat([0, 1, 2], n + 40), week=pd.date_range("2022-01-03", periods=3 * n + 120, freq="7D")))
        path, there = walk(np.random.default_rng(1), np.tile(np.repeat([6.0, 1.0], (n, 40)), 3))
        t = pd.DataFrame(anatomy.against_usual(s, anatomy.measure(path, there), 200))
        assert t[(t.question == "total_60") & (t.epoch == "2022-2024")].side.item() == side


def test_the_coin_turns_every_bar_by_itself():
    """Windows that go one way all the time turn less, keep more and end larger than the coin gives. Windows of a coin do not."""
    s = pd.DataFrame(dict(group=np.repeat(["CPI", "PM_FIX", "CLOCK_0830"], 90), epoch=np.tile(np.repeat([0, 1, 2], 30), 3), week=pd.Timestamp("2022-01-03")))
    path, there = one_way(270)
    path[90:180] = walk(np.random.default_rng(3), np.ones(90))[0]
    t = pd.DataFrame(anatomy.against_coin(s, path, there, anatomy.measure(path, there), 60)).set_index(["group", "epoch", "question"]).sort_index()
    for e in SPANS:
        r = t.loc["CPI", e]
        assert r.side["whipsaw_60"] == -1 and r.side["kept_60"] == 1 and r.side["total_60"] == 1 and r.value["kept_60"] == 1 and r.value["whipsaw_60"] == 0 and r.cases["kept_60"] == (60 if e == "2022-2026H1" else 30)
        assert 5 < r.other["whipsaw_60"] < 60 and 0.3 < r.other["kept_60"] < 0.9
    assert t.loc["PM_FIX"].side.abs().mean() < 0.2


def test_the_study_asks_both_questions_of_a_window_from_its_open(monkeypatch):
    monkeypatch.setattr(anatomy.numbers, "__defaults__", (20,))
    monkeypatch.setattr(anatomy.against_usual, "__defaults__", (20, None, None))
    monkeypatch.setattr(anatomy.against_coin, "__defaults__", (5, 23))
    b = pd.concat([tape("2021-11-15", "2021-12-10"), tape("2024-11-15", "2025-02-15", seed=3)], ignore_index=True)
    e = releases(("2024-12-11 08:30", "cpi"), ("2025-01-15 08:30", "cpi"), ("2024-12-18 14:00", "fomc"), ("2025-01-29 14:00", "fomc"))
    assert (anatomy.prepare(b, e)[1][:, 0, 0] == 0).all()
    count, numbers, answers, windows = anatomy.study(b, e)
    for g in ("CPI", "FOMC", *anatomy.OPENINGS):
        got = answers[answers.MAIN & (answers.group == g) & (answers.epoch == "2022-2026H1")]
        assert sorted(zip(got.question, got.against)) == sorted(anatomy.asked(g))
    i = int(np.flatnonzero(b.time == york("2025-01-15 08:30")[0])[0])
    r = windows[(windows.group == "CPI") & (windows.time == b.time[i])].iloc[0]
    assert np.isclose(r.total_60, (b.high[i : i + 12].max() - b.low[i : i + 12].min()) / data.atr(b)[i - 1]) and count.loc["CPI", "2022-2024"] == count.loc["CPI", "2025-2026H1"] == 1


# Part 2


def test_the_windows_of_breaks_by_the_clock(bars):
    s = race.starts(bars, releases(("2023-03-14 08:30", "cpi")))
    ny = s.time.dt.tz_convert(ZONE)
    minute = ny.dt.hour * 60 + ny.dt.minute
    for w, first, last, halves in (("LONDON", 185, 300, {6, 7, 8, 9}), ("NEW_YORK", 485, 630, {16, 17, 18, 19, 20})):
        on = (s.window == w) & (s.level == "SAME_CLOCK")
        assert (minute[on].min(), minute[on].max()) == (first, last) and set(s.half_hour[on]) == halves
    plain = s[s.level == "ORDINARY"]
    assert set(plain.time) == set((a := anatomy.starts("2011-01-01", "2023-06-29", releases(("2023-03-14 08:30", "cpi"))))[a.group == "ORDINARY"].time) and not plain.time.duplicated().any()


def test_every_break_by_hand(bars):
    """Outside now, inside at one of the three closes before, and silent that way for an hour. Then the first each way in each window."""
    b = bars.iloc[:9000]
    high, low, close = (b[k].to_numpy() for k in ("high", "low", "close"))
    day = ((b.time.dt.tz_convert(ZONE).dt.tz_localize(None) + pd.Timedelta("7h")).dt.floor("D")).to_numpy()
    days = list(dict.fromkeys(day))
    top, floor = ({d: v[day == d].max() if k else v[day == d].min() for d in days} for k, v in ((1, high), (0, low)))
    raw = {k: np.zeros((len(b), 2), bool) for k in ("YESTERDAY", "RANGE_12H", "YESTERDAY_TOUCH", "RANGE_12H_TOUCH")}
    for i in range(3, len(b)):
        k = days.index(day[i])
        if k:
            a, c = top[days[k - 1]], floor[days[k - 1]]
            raw["YESTERDAY"][i] = day[i - 3] == day[i] and close[i] > a and close[i - 3 : i].min() <= a, day[i - 3] == day[i] and close[i] < c and close[i - 3 : i].max() >= c
            raw["YESTERDAY_TOUCH"][i] = high[i] > a and high[i - 3 : i].max() <= a, low[i] < c and low[i - 3 : i].min() >= c  # none of the three bars before had traded there
        if i >= 144:
            a, c = high[i - 144 : i].max(), low[i - 144 : i].min()
            raw["RANGE_12H"][i], raw["RANGE_12H_TOUCH"][i] = (close[i] > a, close[i] < c), (high[i] > a, low[i] < c)
    got, ends = race.breaks(b), b.time + FIVE
    for k, v in raw.items():
        new = np.array([[v[i, j] and not v[max(i - 12, 0) : i, j].any() for j in (0, 1)] for i in range(len(b))])
        assert np.array_equal(got[k][144:], new[144:, 0].astype(int) - new[144:, 1]), k
    s = race.starts(b, releases(("2023-01-12 08:30", "cpi")))
    date, minute = ends.dt.tz_convert(ZONE).dt.date, ends.dt.tz_convert(ZONE).dt.hour * 60 + ends.dt.tz_convert(ZONE).dt.minute
    for k in raw:
        for w, (a, c) in dict(LONDON=(180, 300), NEW_YORK=(480, 630)).items():
            first = {}
            for i in np.flatnonzero((minute > a) & (minute <= c) & (got[k] != 0)):
                if date[i] != pd.Timestamp("2023-01-12").date() or w == "LONDON":
                    first.setdefault((date[i], got[k][i]), ends[i])
            mine = s[(s.level == k) & (s.window == w)]
            assert {(t, v) for t, v in zip(mine.time, mine.side) if t.tz_convert(ZONE).date() != pd.Timestamp("2023-01-12").date() or w == "LONDON"} == {(t, v) for (_, v), t in first.items()}, (k, w)


def test_only_the_first_each_way_in_a_window_counts(bars, monkeypatch):
    ends, side = bars.time + FIVE, np.zeros(len(bars), np.int8)
    for at, way in (("03:30", 1), ("04:40", 1), ("04:50", -1), ("08:10", 1), ("10:20", 1)):
        side[ends == york(f"2023-03-15 {at}")[0]] = way
    monkeypatch.setattr(race, "breaks", lambda b: dict(YESTERDAY=side))
    s = race.starts(bars, releases(("2023-03-14 08:30", "cpi")))
    s = s[s.level == "YESTERDAY"]
    assert list(zip(s.window, s.time.dt.tz_convert(ZONE).dt.strftime("%H:%M"), s.side)) == [("LONDON", "03:30", 1), ("LONDON", "04:50", -1), ("NEW_YORK", "08:10", 1)]


def test_every_start_is_measured_with_what_was_known_at_its_close(bars):
    s, path, there = race.prepare(bars, releases(("2023-03-14 08:30", "cpi")))
    i = np.searchsorted((bars.time + FIVE).to_numpy(), s.time.to_numpy())
    close, atr = bars.close.to_numpy(), data.atr(bars)
    assert (np.diff(atr)[i] != 0).sum() > 50 and there[:, 0].all()
    assert np.allclose(path[:, 0, 3], (close[i + 1] - close[i]) / atr[i])


def test_bars_that_reach_both_marks_of_the_other_races():
    path, there = np.zeros((2, 24, 4)), np.ones((2, 24), bool)
    path[0, 3] = 0, 0.6, -1.6, 0  # 1.5 against and 0.5 forward in one bar: no MIRROR, and a HUNT, as against comes first
    path[1, 2], path[1, 3] = (0, 0, -0.6, 0), (0, 1.6, -2.1, 0)  # a false break, and then both ends in one bar
    x = race.race(path, there, np.ones(2))
    assert list(x[:, race.AT["mirror_60"]]) == [0, 0] and list(x[:, race.AT["hunt_60"]]) == [1, 1] and list(x[:, race.AT["hunt_far_60"]]) == [0, 1]


@pytest.fixture(scope="module")
def broken():
    """Breaks and yardsticks in two windows and three epochs, with half hours that are not alike."""
    rng, rows = np.random.default_rng(21), []
    for e in range(3):
        for level, window, n in (("YESTERDAY", "LONDON", 40), ("YESTERDAY", "NEW_YORK", 50), ("RANGE_12H", "NEW_YORK", 60), ("SAME_CLOCK", "LONDON", 120), ("SAME_CLOCK", "NEW_YORK", 150), ("ORDINARY", "ANY", 130)):
            late = 0.2 if level == "SAME_CLOCK" else 0.7
            for w in rng.integers(0, 30, n):
                side = 0 if level in ("SAME_CLOCK", "ORDINARY") else rng.choice((-1, 1))
                rows.append(dict(level=level, window=window, side=side, epoch=e, half_hour=(6 if window == "LONDON" else 16) + int(rng.random() < late), week=pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=int(60 * e + w))))
    s = pd.DataFrame(rows)
    path, there = walk(rng, np.where(s.half_hour % 2, 2.0, 1.0) * np.where(s.window == "LONDON", 0.7, 1.2))
    return s, path, there


def test_the_answers_about_breaks_are_what_a_slow_count_gives(broken):
    s, path, there = broken
    numbers, answers, every = race.study(s, path, there, 20, 12)
    up, down = (race.race(path, there, np.full(len(s), k)) for k in (1.0, -1.0))
    x = np.where((s.side == 1).to_numpy()[:, None], up, np.where((s.side == -1).to_numpy()[:, None], down, (up + down) / 2))
    level, window = s.level.to_numpy(), s.window.to_numpy()
    for r in numbers.itertuples():
        at = np.flatnonzero(s.epoch.isin(SPANS[r.epoch]) & (level == r.level) & (window == r.window) & s.side.isin(dict(BOTH=(-1, 0, 1), HIGH=(1,), LOW=(-1,))[r.way]))
        own = np.array([v for i in at for v in ((up[i], down[i]) if s.side[i] == 0 else (x[i],))])  # a start with no side is a break up and a break down
        mfe, mae = (own[:, race.AT[k]] for k in ("mfe_120", "mae_120"))
        assert r.breaks == len(at) and np.isclose(r.ran_60, 100 * x[at, race.AT["ran_60"]].mean()) and np.isclose(r.mfe_120_median, np.median(mfe)) and np.isclose(r.mae_120_p75, np.quantile(mae, 0.75)) and np.isclose(r.mfe_minus_mae_120_median, np.median(mfe - mae)) and np.isclose(r.ended_60_mean, own[:, race.AT["ended_60"]].mean(), atol=1e-12)
        if r.level in race.LEVELS:
            on = s.epoch.isin(SPANS[r.epoch]).to_numpy()
            (week, weight), hunt = anatomy.draws_of(s, on, 12), 100 * x[at, race.AT["hunt_120"]]
            a, b = middle95(draws(hunt, week[at], weight, np.mean)), anatomy.wilson(hunt.mean(), len(at))
            assert np.allclose(r.hunt_120_95, (min(a[0], b[0]), max(a[1], b[1])), atol=2e-4) and np.allclose(r.mfe_minus_mae_120_95, middle95(draws(mfe - mae, week[at], weight, np.median)), atol=2e-4) and np.allclose(r.ended_120_95, middle95(draws(x[at, race.AT["ended_120"]], week[at], weight, np.mean)), atol=2e-4)
    assert len(numbers) == 4 * (6 + 3 * 2) and len(answers) == 4 * 3 * 2 * (7 * 3 + 2)
    assert len(every) == (s.side != 0).sum() and np.allclose(every.hunt_60, x[s.side != 0, race.AT["hunt_60"]])
    for r in answers.itertuples():
        on = s.epoch.isin(SPANS[r.epoch]).to_numpy()
        week, weight = anatomy.draws_of(s, on, 12)
        v, at = 100 * x[:, race.AT[f"{r.question}_{r.minutes}"]], np.flatnonzero(on & (level == r.level) & (window == r.window))
        assert np.isclose(r.value, v[at].mean()) and np.isclose(r.gap, r.value - r.other)
        if r.against == "COIN":
            continue
        other, heavy, mirror = np.flatnonzero(on & (level == r.against) & ((window == r.window) | (r.against == "ORDINARY"))), None, v
        if r.against == "MIRROR":
            other, mirror = at, 100 * x[:, race.AT[f"{dict(ran='mirror', hunt='went_on')[r.question]}_{r.minutes}"]]
        if r.against == "SAME_CLOCK":  # every half hour as heavy as among the breaks
            heavy = s.half_hour[other].map(s.half_hour[at].value_counts() / s.half_hour[other].value_counts()).to_numpy()
        assert np.isclose(r.other, np.average(mirror[other], weights=heavy))
        a = middle95(draws(v[at], week[at], weight, np.mean) - draws(mirror[other], week[other], weight, np.mean, heavy))
        b = anatomy.apart(r.value, len(at), r.other, len(other) if heavy is None else heavy.sum() ** 2 / (heavy**2).sum())
        assert np.allclose([r.low, r.high], (min(a[0], b[0]), max(a[1], b[1])), atol=2e-4) and r.side == (1 if r.low > 0 else -1 if r.high < 0 else 0)
    main = answers[answers.MAIN & (answers.epoch == "2022-2024") & (answers.minutes == 60) & (answers.level == "RANGE_12H")]
    assert sorted(zip(main.question, main.against)) == [("hunt", "COIN"), ("hunt", "MIRROR"), ("hunt", "ORDINARY"), ("ran", "COIN"), ("ran", "MIRROR"), ("ran", "ORDINARY")]


def test_the_coin_of_a_break_turns_every_bar_and_belongs_to_its_group(broken):
    """In London every break goes the same way all the time, up or down. In New York nothing moves at all."""
    s, path, there = broken[0], broken[1].copy(), broken[2]
    for side in (1, -1):
        on = ((s.window == "LONDON") & (s.side == side)).to_numpy()
        path[on] = one_way(on.sum(), side)[0]
    path[((s.window == "NEW_YORK") & (s.side != 0)).to_numpy()] = 0
    a = race.study(s, path, there, 60, 40)[1]
    a = a[(a.against == "COIN") & (a.minutes == 120) & (a.level == "YESTERDAY")].set_index(["window", "question"]).sort_index()
    assert (a.loc[("LONDON", "ran")].side == 1).all() and (a.loc[("LONDON", "hunt")].side == -1).all() and (a.loc[("LONDON", "ran")].value == 100).all() and a.loc[("LONDON", "ran")].other.between(5, 50).all()
    assert (a.loc["NEW_YORK"].drop("further").other == 0).all() and (a.loc["NEW_YORK"].side == 0).all() and (a.loc[("NEW_YORK", "further")].other == 50).all()


def test_a_break_that_says_nothing_has_the_mfe_of_its_yardstick():
    """The mean of the two ways is half the range. A median of that is no MFE."""
    path, there = walk(np.random.default_rng(6), np.ones(6000))
    s = pd.DataFrame(dict(level=np.repeat(["YESTERDAY", "SAME_CLOCK", "ORDINARY"], 2000), window=np.repeat(["LONDON", "LONDON", "ANY"], 2000), side=np.r_[np.tile([1, -1], 1000), np.zeros(4000, int)], half_hour=7, epoch=np.tile([0, 1, 1, 2, 2, 0], 1000), week=pd.Timestamp("2022-01-03")))
    n = race.study(s, path, there, 2, 2)[0].set_index(["level", "way", "epoch"]).loc[pd.IndexSlice[:, "BOTH", "2022-2026H1"], :].droplevel([1, 2])
    for k in ("mfe_60_median", "mfe_60_p75", "mae_120_p75"):
        assert np.allclose(n[k] / n[k]["ORDINARY"], 1, atol=0.1), k
    assert (n.mfe_60_p75 > 1.5 * n.mfe_60_median).all()


def test_few_hits_do_not_make_an_interval_narrow():
    low, high = race.wider(np.full(50, -3.0), 0.0, 53, 3.0, 20000)
    assert low < -3 and high > 3  # none of 53 when three in a hundred is usual says nothing


# Part 3


def test_each_market_is_read_from_its_own_file(monkeypatch):
    monkeypatch.setattr(multi.panel, "load", lambda name: (name, None))
    monkeypatch.setattr(multi.outside, "daily", lambda name: name)
    assert multi.load() == dict(NOTE="USB10Y_USD", SILVER="XAG_USD", COPPER="XCU_USD", OIL="WTICO_USD", STOCKS="SPX500_USD", VIX="VIXCLS", REAL_YIELD="DFII10")


def test_a_day_of_few_bars_is_no_day(years):
    d, day = multi.days(years), (years.time.dt.tz_convert(ZONE).dt.tz_localize(None) + pd.Timedelta("7h")).dt.floor("D")
    gone = d.index[40]
    short = multi.days(pd.concat([years[day < gone], years[day == gone].iloc[:99], years[day > gone]], ignore_index=True))
    assert list(short.index) == [x for x in d.index if x != gone]


def test_every_sign_by_hand(years):
    """Each sign from its words in the plan, on days with markets that stand still for a while in between."""
    o, d = markets(years), multi.days(years)
    gap = pd.Timestamp("2023-10-02", tz="UTC"), pd.Timestamp("2023-10-06", tz="UTC")
    o |= {k: v[(v.index < gap[0]) | (v.index > gap[1])] for k, v in o.items() if k in ("SILVER", "VIX")}
    got, close, n = multi.signs(d, o), d.close.to_numpy(), len(d)
    def known(k, i):
        v = o[k][o[k].index <= d.end.iloc[i]]
        return v.iloc[-1] if len(v) and d.end.iloc[i] - v.index[-1] <= pd.Timedelta("5D" if k in ("VIX", "REAL_YIELD") else "1D") else np.nan
    level = {k: np.array([known(k, i) for i in range(n)]) for k in o}
    size = d.atr.to_numpy() / close
    week = np.array([t - pd.Timedelta(days=t.dayofweek) for t in d.index])
    for i in [*range(130, n, 9), *range(190, 202)]:
        want = {}
        for h in (1, 3, 5):
            move = {k: v[i] - v[i - h] for k, v in level.items()}
            gold = np.log(close[i] / close[i - h])
            want |= {f"REAL_YIELD_{h}D": -move["REAL_YIELD"], f"NOTE_{h}D": move["NOTE"], f"VIX_{h}D": move["VIX"], f"GOLD_{h}D": gold, f"STOCKS_{h}D": gold - move["STOCKS"]}
            want |= {f"{k}_{h}D": move[k] - gold for k in ("SILVER", "COPPER", "OIL")}
        want |= {"GOLD_20D": close[i] - close[i - 20], "VIX_HIGH": level["VIX"][i] - np.nanmedian(level["VIX"][max(i - 249, 0) : i + 1]), "OVER_20D": close[i] - close[i - 19 : i + 1].mean(), "OVER_50D": close[i] - close[i - 49 : i + 1].mean()}
        ends = [close[week == w][-1] for w in sorted(set(week[week < week[i]]))[-20:]]
        want = {k: np.sign(np.nan_to_num(v)) for k, v in (want | {"TREND_W1": close[i] - np.mean(ends)}).items()}
        want["TREND_D1"] = want["OVER_20D"] if want["OVER_20D"] == want["OVER_50D"] else 0
        wild = size[i] > np.median(size[max(i - 249, 0) : i + 1])
        want |= {"TREND_WILD": want["TREND_D1"] * wild, "TREND_CALM": want["TREND_D1"] * (not wild)}
        votes = want["REAL_YIELD_5D"] + want["NOTE_5D"] + want["SILVER_5D"] + want["TREND_D1"]
        want["VOTE"] = np.sign(votes) if abs(votes) >= 2 else 0
        assert {k: float(v[i]) for k, v in got.items()} == {k: float(v) for k, v in want.items()}, i


def test_the_weekly_mean_does_not_know_how_the_week_ends(years):
    """Gold stands still for half a year, goes up one dollar on a Monday and a thousand on the Friday."""
    d = multi.days(years).assign(close=2000.0)
    k = int(np.flatnonzero(d.index.dayofweek == 0)[30])
    d.iloc[k : k + 4, d.columns.get_loc("close")] = 2001.0
    d.iloc[k + 4, d.columns.get_loc("close")] = 3000.0
    assert (multi.signs(d, markets(years))["TREND_W1"][k - 3 : k + 5] == [0, 0, 0, 1, 1, 1, 1, 1]).all()


def test_the_moves_that_follow_and_their_epochs():
    b = pd.concat([tape("2010-12-15", "2011-01-20"), tape("2021-12-20", "2022-01-20"), tape("2024-12-20", "2025-01-20")], ignore_index=True)
    o = markets(b)
    t, d, every = multi.Table(b, o), multi.days(b), multi.signs(multi.days(b), o)
    first = int((d.index < "2011-01-01").sum())
    close, atr = d.close.to_numpy(), d.atr.to_numpy()
    assert first > 5 and list(t.day) == list(d.index[first:]) and list(t.epoch) == [0 if y <= 2021 else 1 if y <= 2024 else 2 for y in t.day.year]
    for h in (1, 3, 5):
        assert np.allclose(t.move[h], [(close[i + h] - close[i]) / atr[i] if i + h < len(d) else np.nan for i in range(first, len(d))], equal_nan=True)
    assert all(np.array_equal(t.sign[j], every[k][first:]) for j, k in enumerate(t.names))
    assert np.array_equal(t.block, [(x - pd.Timestamp("2010-12-27")).days // 28 for x in t.day])  # four whole calendar weeks


def test_the_table_of_days_is_what_a_slow_count_gives():
    t = made(4, 0.1)
    t.sign = np.where(np.random.default_rng(2).random(t.sign.shape) < 0.2, 0.0, t.sign)
    for r in multi.numbers(t).itertuples():
        on = np.flatnonzero((t.epoch == multi.EPOCHS.index(r.epoch)) & np.isfinite(t.move[r.days]))
        s, move = t.sign[t.names.index(r.sign), on], t.move[r.days][on]
        rose, (p, u), (over, v), blocks = move > 0, slow_points(s, np.sign(move), t.block[on]), slow_points(s, move, t.block[on]), len(np.unique(t.block[on]))
        far = float(multi.student.ppf(0.975, blocks - 1))
        called = s != 0
        luck = 100 * np.where(s[called] > 0, rose.mean(), 1 - rose.mean()).mean()
        want = dict(n=called.sum(), blocks=blocks, up=(s > 0).sum(), down=(s < 0).sum(), up_right=100 * rose[s > 0].mean(), down_right=100 * (~rose[s < 0]).mean(), right=100 * (rose == (s > 0))[called].mean(), luck=luck, points=50 * p, low=50 * (p - far * u), high=50 * (p + far * u),
                    score=p / u, mean_move=(s * move)[called].mean(), mean_move_over_luck=over, mean_move_over_luck_low=over - far * v, mean_move_over_luck_high=over + far * v, up_move=move[s > 0].mean(), down_move=move[s < 0].mean(), all_up=100 * rose.mean(), all_mean=move.mean())
        assert np.allclose([getattr(r, k) for k in want], list(want.values())), (r.sign, r.days, r.epoch)
        assert np.isclose(r.points, r.right - r.luck)


def test_the_ceiling_is_the_best_of_all_cells_on_moves_that_are_shifted():
    t = made(3, 0.12)
    top, cells = multi.ceiling(t, 400)
    assert cells.shape == (400, 9) and np.isclose(top, np.percentile(cells.max(1), 95)) and multi.LEAST_SHIFT >= 20
    z = multi.numbers(t).pivot(index=["sign", "days"], columns="epoch", values="score")
    assert z.loc[("B", 1)].iloc[1:].min() > top and 0.005 < (cells > 1).mean() < 0.15  # both new epochs over 1 on one side: 2 x 0.16 x 0.16
    assert np.allclose(multi.lowest(np.array([2.0, -3, 2, 0]), np.array([3.0, -1, -2, 1])), [2, 1, 0, 0])


def test_stable_wants_all_three_epochs(monkeypatch):
    """A sign that is right in the two new epochs and wrong in the old one is over the ceiling and not stable. One that is wrong all the time is stable, on the other side."""
    def turned(way):
        t = made(3, 0.15)
        t.sign = t.sign * np.asarray(way)[t.epoch]
        return t
    for way, stable, side in (((1, 1, 1), 1, 1), ((-1, 1, 1), 0, 1), ((-1, -1, -1), 1, -1), ((1, 1, -1), 0, 0)):
        monkeypatch.setattr(multi, "Table", lambda b, o: turned(way))
        _, v, told = multi.study(None, {"x": 1}, 300)
        r = v[(v.sign == "B") & (v.days == 1)].iloc[0]
        assert told["stable"] == stable == int(r.STABLE) and r.side == side and bool(r.OVER_CEILING) == (side != 0)
    monkeypatch.setattr(multi, "Table", lambda b, o: made(3, 0.15))
    monkeypatch.setattr(multi, "ceiling", lambda t, shifts: (99.0, np.zeros((5, 9))))
    assert multi.study(None, {"x": 1}, 300)[2]["stable"] == 0  # it is the ceiling that decides, and no fixed number


# What a second look at the tests let through


def test_the_limits_of_the_clock_are_those_of_the_plan():
    assert (clock.EARLIEST, clock.LATEST, clock.OVER, clock.TWICE, clock.THIRD, clock.FEW, clock.SHUT) == (-75, 29, 1.5, 2, 1 / 3, 8, 0.03)
    assert clock.NOTE_JOINED == pd.Timestamp("2015-10-01", tz="UTC")


def test_the_shares_of_releases_by_minute(spikes):
    minutes, five, _, e = spikes
    now = clock.releases(minutes, five, e)[0]
    assert (now["at_0"] > 80).all() and (now[["at_-1", "at_1"]] < 20).all(axis=None) and (now.at_bar_0 > 70).all()
    later = clock.releases(minutes.assign(time=minutes.time + pd.Timedelta("1min")), five.assign(time=five.time + pd.Timedelta("5min")), e)[0]
    assert (later["at_1"] > 70).all() and (later[["at_-1", "at_0"]] < 20).all(axis=None) and (later.at_bar_0 < 30).all()


def test_a_false_break_that_turns_again_is_no_late_run():
    path, there = np.zeros((1, 24, 4)), np.ones((1, 24), bool)
    path[0, 3], path[0, 8] = (0, 0, -1.6, 0), (0, 1.6, 0, 0)  # 1.5 against, and later 1.5 forward
    x = race.race(path, there, np.ones(1))[0]
    assert [x[race.AT[f"{n}_60"]] for n in ("ran", "ran_late", "hunt", "fell_back", "still", "went_on")] == [0, 0, 1, 0, 0, 0]


def test_low_and_high_of_the_coin_are_those_of_the_gap(groups):
    s, path, there = groups
    t = pd.DataFrame(anatomy.against_coin(s, path, there, anatomy.measure(path, there), 60))
    t = t[t.cases > 0]
    assert (t.low <= t.gap + 1e-3).all() and (t.gap - 1e-3 <= t.high).all() and np.allclose(t.gap, t.value - t.other)
    big = t[t.cases >= anatomy.LEAST]
    assert (big.side == np.where(big.low > 0, 1, np.where(big.high < 0, -1, 0))).all()


def test_few_cases_get_no_verdict_from_the_coin():
    for n, side in ((9, 0), (10, 1)):
        s = pd.DataFrame(dict(group="CPI", epoch=np.repeat([0, 1, 2], n), week=pd.Timestamp("2022-01-03")))
        path, there = one_way(3 * n)
        t = pd.DataFrame(anatomy.against_coin(s, path, there, anatomy.measure(path, there), 60))
        assert (t[(t.question == "total_60") & (t.epoch == "2022-2024")].side == side).all()


def test_quiet_openings_are_free_of_releases_too():
    s = anatomy.starts("2023-03-01", "2023-03-31", releases(("2023-03-14 08:30", "cpi"), ("2023-03-22 14:00", "fomc")))
    day = s.time.dt.tz_convert(ZONE).dt.strftime("%m-%d")
    for g in anatomy.QUIET:
        mine, all_ = set(s.time[s.group == f"{g}_QUIET"]), set(s.time[s.group == g])
        assert mine and mine < all_
    assert not ((day == "03-14") & (s.group == "US_EQUITIES_QUIET")).any()


def test_both_far_ends_in_one_bar():
    path, there = np.zeros((1, 24, 4)), np.ones((1, 24), bool)
    path[0, 3] = 0, 1.6, -1.6, 0
    up, down = (race.race(path, there, np.full(1, k))[0] for k in (1.0, -1.0))
    at = race.AT
    assert up[at["hunt_60"]] == 1 and up[at["ran_late_60"]] == 0 and up[at["went_on_60"]] == down[at["hunt_60"]] == 1
    assert sum(up[at[f"{n}_60"]] for n in ("ran", "ran_late", "hunt", "fell_back", "still")) == 1


def test_low_and_high_of_the_coin_of_breaks(broken):
    a = race.study(*broken, 60, 20)[1]
    a = a[a.against == "COIN"]
    assert (a.low <= a.gap + 1e-3).all() and (a.gap - 1e-3 <= a.high).all() and (a.side == np.where(a.low > 0, 1, np.where(a.high < 0, -1, 0))).all()


def test_few_breaks_get_no_verdict():
    for n, side in ((9, 0), (10, 1)):
        path, there = one_way(3 * n)
        still, there2 = np.zeros((90, 24, 4)), np.ones((90, 24), bool)
        s = pd.DataFrame(dict(level=["YESTERDAY"] * 3 * n + ["SAME_CLOCK"] * 45 + ["ORDINARY"] * 45, window=["LONDON"] * (3 * n + 45) + ["ANY"] * 45, side=[1] * 3 * n + [0] * 90, half_hour=7, epoch=[0, 1, 2] * (n + 30), week=pd.Timestamp("2022-01-03")))
        a = race.study(s, np.concatenate([path, still]), np.concatenate([there, there2]), 20, 20)[1]
        a = a[(a.question == "ran") & (a.minutes == 60) & (a.epoch == "2022-2024")]
        assert len(a) == 4 and (a.side == side).all(), a


# The run


def test_the_run_writes_each_part_to_its_own_file(tmp_path, monkeypatch):
    """What each part gives stands in the file with its name, from all the prices, and RESULT.json tells only the questions of the plan that are CLEAR."""
    def rows(part, **more):
        t = pd.DataFrame(dict(part=part, MAIN=[True, True, False, True], CLEAR=[1, 0, 1, -1], epoch=["2022-2026H1"] * 3 + ["2022-2024"], question=[f"{part} {k}" for k in range(4)], against=["COIN", "USUAL", "COIN", "USUAL"]))
        return t.assign(**more)
    asked, b, right = {}, tape("2026-06-01", "2026-06-10"), [True]
    monkeypatch.setattr(run.data, "load", lambda end, first: asked.setdefault("bars", (end, first)) and b)
    monkeypatch.setattr(run.outside, "events", lambda: "events")
    monkeypatch.setattr(run.outside, "notes", lambda: "notes")
    monkeypatch.setattr(run.gold, "minutes", lambda *a: asked.setdefault("minutes", a) or "minutes")
    monkeypatch.setattr(run.checked, "code", lambda: {"a": "b"})
    def clock_(*a):
        assert a == ("minutes", b, "notes", "events")
        return rows("clock"), dict(looks_an_hour_off=["x"], no_trading=[]), rows("note"), right[0]
    def anatomy_(*a):
        assert a[0] is b and a[1] == "events"
        return pd.DataFrame({"2022-2024": [3]}, ["CPI"]), rows("sizes"), rows("answers", group="CPI"), pd.DataFrame(dict(group=["CPI", "ORDINARY", "ORDINARY_ASIA"], epoch=[2, 1, 0]))
    monkeypatch.setattr(run.clock, "study", clock_)
    monkeypatch.setattr(run.anatomy, "study", anatomy_)
    monkeypatch.setattr(run.race, "prepare", lambda *a: ("s", "path", "there") if a[0] is b else None)
    monkeypatch.setattr(run.race, "study", lambda *a: (rows("breaks"), rows("race", level="YESTERDAY", window="LONDON", minutes=60), rows("each").assign(epoch=[0, 1, 2, 2])) if a == ("s", "path", "there") else None)
    monkeypatch.setattr(run.multi, "study", lambda *a, **k: (rows("cells"), rows("verdicts"), dict(stable=0)) if a == (b,) and not k else None)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "new")])
    run.main()
    assert asked == dict(bars=(run.SEALED_FROM, "2010-01-01"), minutes=())
    for name, part in dict(CLOCK_RELEASES="clock", CLOCK_NOTE="note", RELEASES="sizes", RELEASES_ANSWERS="answers", BREAKS="breaks", BREAKS_ANSWERS="race", DAYS="cells", DAYS_ANSWERS="verdicts", **{"BREAKS_WINDOWS.csv.gz": "each"}).items():
        assert set(pd.read_csv(tmp_path / f"new/{name if '.' in name else name + '.csv'}").part) == {part}
    assert pd.read_csv(tmp_path / "new/RELEASES_WINDOWS.csv.gz").to_dict("list") == dict(group=["CPI"], epoch=["2025-2026H1"]) and list(pd.read_csv(tmp_path / "new/BREAKS_WINDOWS.csv.gz").epoch) == ["2011-2021", "2022-2024", "2025-2026H1", "2025-2026H1"]
    r = json.loads((tmp_path / "new/RESULT.json").read_text())
    assert r["clock"] == dict(PASSED=True, looks_an_hour_off=["x"], no_trading=[]) and r["starts"] == {"CPI": {"2022-2024": 3}} and r["days"] == dict(stable=0)
    assert [(x["group"], x["question"], x["CLEAR"]) for x in r["releases_clear"]] == [("CPI", "answers 0", 1)] and [(x["level"], x["minutes"], x["question"]) for x in r["breaks_clear"]] == [("YESTERDAY", 60, "race 0")]
    right[0] = False  # clocks that do not agree stop the run before anything else is counted
    monkeypatch.setattr(run.anatomy, "study", lambda *a: pytest.fail("counted"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "stopped")])
    run.main()
    r = json.loads((tmp_path / "stopped/RESULT.json").read_text())
    assert "STOPPED" in r and r["clock"]["PASSED"] is False and sorted(x.name for x in (tmp_path / "stopped").iterdir()) == ["CLOCK_NOTE.csv", "CLOCK_RELEASES.csv", "RESULT.json"]
    monkeypatch.setattr(run.data, "load", lambda *a: tape("2026-06-25", "2026-07-02"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "late")])
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        run.main()
