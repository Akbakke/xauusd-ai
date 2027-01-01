"""Large moves: what counts as one, what is known at the start, and that the counting finds what is there and nothing else. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.studies import big_moves_state_v1 as state
from gx1.studies import big_moves_v1 as study
from tests.test_rule_miner_v1 import RELEASES, plans
from tests.test_us10y_lead_v1 import FIVE, market

BEGIN = pd.Timestamp("2011-12-01", tz="UTC")
COMES = pd.DataFrame(dict(release_utc=RELEASES, event="cpi"))


def plan():
    p = plans()
    return p.assign(event=["cpi", "fomc", "gdp", "nfp", "ppi", "retail", "cpi", "nfp"])


def read(bars, note, began=BEGIN):
    t = study.tape(bars, began)
    m = {w: study.moves(t, w) for w in study.WINDOWS}
    return t, m, state.read(t, m[60].known, note, plan(), COMES.assign(event=plan().event.to_numpy()))


@pytest.fixture(scope="module")
def small():
    bars, note = market()
    return bars, note, read(bars, note)


def split(t):
    """Call the quarters of an invented tape the four epochs."""
    return t._replace(epoch=np.arange(len(t.epoch)) * 4 // len(t.epoch))


# The moves


def test_a_move_ends_an_hour_later_the_same_day(small):
    t, m, _ = small[2]
    ends, close = pd.DatetimeIndex(t.bars.time) + FIVE, t.bars.close.to_numpy()
    ny = ends.tz_convert("America/New_York")
    minute = (ny.hour * 60 + ny.minute).to_numpy()
    for w in study.WINDOWS:
        on = np.flatnonzero(m[w].known)
        assert len(on) > 20000 and (ends[m[w].end[on]] - ends[on] == pd.Timedelta(minutes=w)).all()
        for i in on[:: len(on) // 50]:
            assert m[w].size[i] == pytest.approx((close[i + w // 5] - close[i]) / t.atr[i]) and m[w].usd[i] == pytest.approx(close[i + w // 5] - close[i])
        assert ((minute[on] >= 1085) | (minute[on] <= 1020 - w)).all() and (minute[on] == 1085).any() and (minute[on] == 1020 - w).any()
        assert np.isnan(m[w].size[~m[w].known]).all()


def test_a_hole_in_the_tape_gives_no_move():
    bars, note = market(stop="2012-02-01")
    i = 9000
    while pd.Timestamp(bars.time[i]).tz_convert("America/New_York").hour != 9:
        i += 1
    t = study.tape(bars.drop(index=range(i, i + 6)).reset_index(drop=True), BEGIN)
    m = study.moves(t, 60)
    assert not m.known[i - 1]  # half an hour without a bar comes next
    gone = bars.drop(index=range(i, i + 2)).reset_index(drop=True)
    t = study.tape(gone, BEGIN)
    m = study.moves(t, 60)
    assert m.known[i - 1] and m.usd[i - 1] == pytest.approx(bars.close[i - 1 + 12] - bars.close[i - 1])  # ten minutes are bridged, and the hour is still an hour
    late = bars.drop(index=range(i + 7, i + 12)).reset_index(drop=True)
    assert not study.moves(study.tape(late, BEGIN), 60).known[i - 1]  # nothing within 15 minutes of the end


def test_starts_that_overlap_are_one_move(small):
    t = small[2][0]
    at = np.flatnonzero(study.moves(t, 60).known)[1000]
    row = at + np.array([0, 1, 5, 18, 31, 32, 33])
    side = np.array([1, 1, -1, 1, 1, -1, 1])
    got = study.separate(t, row, side, 60)
    hours = (t.clock[row] - t.clock[row[0]]) / 3.6e12
    want, last, n = {}, {}, 0
    for i, (s, h) in enumerate(zip(side, hours)):
        if s not in last or h - last[s][0] > 1 + 1e-9:
            n += 1
            last[s] = (h, n)
        last[s] = (h, last[s][1])
        want[i] = last[s][1]
    pairs = {(want[i], got[i]) for i in want}
    assert len(pairs) == len(set(got)) == n == 5


# What is known at the start


def test_nothing_sees_later_bars(small):
    bars, note, (t, m, s) = small
    cut = 27001
    end = bars.time[cut - 1] + FIVE
    part = read(bars.iloc[:cut], note[note.index <= end])[2]
    for k in s.fields:
        np.testing.assert_array_equal(s.fields[k].to_numpy()[:cut], part.fields[k].to_numpy(), err_msg=k)
    for k in s.time:
        assert np.array_equal(s.time[k][:cut], part.time[k]), k
    for k in s.context:
        if not k.endswith(("_LOW", "_HIGH")):  # the limits of the fifths are set once, on all years
            assert np.array_equal(s.context[k][:cut], part.context[k]), k
    for k, field in state.FIFTHS.items():  # so these are the field against the limit, at the same bar
        v = s.fields[field].to_numpy(float)
        assert np.array_equal(s.context[f"{k}_LOW"], v <= s.cuts[k][0]) and np.array_equal(s.context[f"{k}_HIGH"], v >= s.cuts[k][1]), k
    for k in s.sides:
        if not k.startswith("OUT_OF_") or k.startswith("OUT_OF_LEVELS"):
            assert np.array_equal(s.sides[k][:cut], part.sides[k]), k


def test_upside_down_the_signs_turn_and_the_contexts_stay(small):
    bars, note, (t, m, s) = small
    turned, top = bars.copy(), 4000.0
    for one, other in (("open", "open"), ("close", "close"), ("high", "low"), ("low", "high")):
        turned[one] = top - bars[other]
        turned[f"bid_{one}"], turned[f"ask_{one}"] = top - bars[f"ask_{other}"], top - bars[f"bid_{other}"]
    _, _, other = read(turned, -note)
    for k in s.sides:
        if k != "UP":
            # round numbers stay round when 4000 minus the price is used, and logs of turned prices are not quite turned logs
            assert (s.sides[k] != -other.sides[k])[6000:].mean() < 0.02, k
    for k in s.context:
        assert (np.asarray(s.context[k]) != np.asarray(other.context[k]))[6000:].mean() < 0.04, k
    back = state.turned(s.fields)
    assert list(back) == list(s.fields)
    for k in s.fields:
        a, b = back[k].to_numpy(float)[6000:], other.fields[k].to_numpy(float)[6000:]
        ok = np.isfinite(a) & np.isfinite(b)
        assert (np.isfinite(a) == np.isfinite(b)).mean() > 0.99 and np.corrcoef(a[ok], b[ok])[0, 1] > 0.97, k


def test_every_sign_and_context_happens(small):
    t, m, s = small[2]
    on = m[60].known
    for k, v in s.sides.items():
        assert v.dtype == np.int8 and set(np.unique(v)) <= {-1, 0, 1} and (k == "UP" or ((v[on] == 1).any() and (v[on] == -1).any())), k
    for k, v in (s.context | s.time).items():
        v = np.asarray(v)
        assert v.dtype == bool and v[on].any() and not v[on].all(), k
    for k, (low, high) in s.cuts.items():
        v = s.fields[state.FIFTHS[k]].to_numpy(float)[on]
        v = v[np.isfinite(v)]
        assert low < high and (v <= low).mean() == pytest.approx(0.2, abs=0.01) and (v >= high).mean() == pytest.approx(0.2, abs=0.01), k
    assert len(s.fields.columns) == 76


def test_the_six_parts_share_the_day(small):
    t, m, s = small[2]
    parts = np.stack([s.time[k] for k in ("ASIA", "ASIA_TO_LONDON", "LONDON", "LONDON_TO_NEW_YORK", "NEW_YORK_MORNING", "NEW_YORK_AFTERNOON")])
    assert (parts[:, m[60].known].sum(0) == 1).all()
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    ny, london = ends.tz_convert("America/New_York"), ends.tz_convert("Europe/London")
    for name, zone, minute in (("COMEX_OPENS", ny, 500), ("SHARES_OPEN", ny, 570), ("LONDON_FIX_AM", london, 630), ("LONDON_FIX_PM", london, 900)):
        assert np.array_equal(s.time[name], np.abs(zone.hour * 60 + zone.minute - minute) <= 15), name
    assert set((london.hour)[s.time["ASIA_TO_LONDON"]]) == {7, 8}


def test_a_release_counts_a_quarter_before_and_after(small):
    t, _, s = small[2]
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    near = np.zeros(len(ends), bool)
    for r in RELEASES:
        near |= np.abs(ends - r) <= pd.Timedelta("15min")
    assert near.sum() == 7 * len(RELEASES) and np.array_equal(s.time["RELEASE_15M"], near)
    assert sum(s.time[f"RELEASE_15M_{k.upper()}"].sum() for k in ("cpi", "fomc", "gdp", "nfp", "ppi", "retail")) == near.sum()
    for name, a, b in (("RELEASE_IN_16_TO_60M", 15, 60), ("RELEASE_IN_61_TO_120M", 60, 120)):
        later = np.zeros(len(ends), bool)
        for r in RELEASES:
            later |= (r - ends > pd.Timedelta(minutes=a)) & (r - ends <= pd.Timedelta(minutes=b))
        assert later.any() and np.array_equal(s.time[name], later & ~near)


def test_breakouts_need_the_zone_before_the_move(small):
    t, _, s = small[2]
    close = t.bars.close.to_numpy()
    for k in (1, 2, 3):
        v, zone = s.sides[f"OUT_OF_CLUSTER_{5 * k}M"], s.context["EMA_CLUSTER_LOW"]
        for i in np.flatnonzero(v)[::97]:
            assert zone[i - k] and v[i] * (close[i] - close[i - k]) >= 0.25 * t.atr[i]
        assert np.array_equal(v != 0, (s.sides[f"GOLD_{5 * k}M"] != 0) & np.r_[np.zeros(k, bool), zone[:-k]])


def test_levels_are_counted_by_their_price(small):
    t, _, s = small[2]
    close, high, low = (t.bars[k].to_numpy() for k in ("close", "high", "low"))
    d = state.near(t, s.fields)
    assert list(d) == ["YESTERDAY", "RANGE_H4", "RANGE_D1", "LEVEL_H1", "LEVEL_H4", "ROUND_50", "ROUND_100"]
    for i in np.flatnonzero(t.open_for)[10000::3001]:
        top, floor = high[i - 965 : i - 5].max(), low[i - 965 : i - 5].min()
        assert d["RANGE_H4"][i] == pytest.approx(min(top - close[i], floor - close[i], key=abs) / t.atr[i])
        assert all(abs(d[f"ROUND_{n}"][i]) == pytest.approx(min(close[i] % n, n - close[i] % n) / t.atr[i]) for n in (50, 100))
    at = np.flatnonzero((pd.DatetimeIndex(t.bars.time).minute == 55) & t.open_for)[1500:1800]  # the H1 bar closes with this one
    x = s.fields.iloc[at]
    want = np.fmin(x.mtf_level_above_dist_atr_h1, x.mtf_level_below_dist_atr_h1).to_numpy(float)
    ok = np.isfinite(want)
    assert ok.mean() > 0.9
    np.testing.assert_allclose(np.abs(d["LEVEL_H1"][at][ok]), want[ok], rtol=2e-3, atol=2e-3)
    assert all(np.array_equal(s.context[f"AT_{k}"], np.abs(v) <= 0.25) for k, v in d.items())
    for i in np.flatnonzero(t.open_for)[10000::1501]:
        prices = sorted(d[k][i] for k in state.AT if abs(d[k][i]) <= 0.25)
        assert s.fields.levels_near[i] == len(prices) - sum(b - a <= 0.05 for a, b in zip(prices, prices[1:]))
    assert state.prices_near([np.array([0.1, 0.3, np.nan]), np.array([0.12, 0.2, np.nan]), np.array([-0.2, np.nan, 0.0])]).tolist() == [2, 1, 1]


# The counting


def slow(c, call, epoch, e):
    """Points and score of one sign in one epoch, one start at a time."""
    here, base = (c.epoch == e) & (call != 0), c.side[c.epoch == e].mean()
    got = call[here] * (c.side[here] - base)
    weeks = np.unique(c.week[here])
    left = np.array([(got[c.week[here] == w] - got.mean()).sum() for w in weeks])
    return 50 * got.mean(), got.mean() / (np.sqrt((left**2).sum() * len(weeks) / (len(weeks) - 1)) / here.sum())


def test_points_and_scores_are_those_of_a_slow_count(small):
    t, m, s = small[2]
    t = split(t)
    c, weeks, on = study.case(t, m[120], 120, 1.0), len(t.epoch), study.epochs_of(t)
    names = ["NOTE_15M", "CLV_H1", "UP", "GOLD_1H"]
    calls = np.stack([s.sides[k][c.row] for k in names]).astype(float)
    every, ups = study.totals(c, weeks)
    sums = study.plain_sums(c, calls, weeks)
    for e in range(4):
        p, z = study.score(sums, every, ups, on[e])
        for i in range(3 if e else 4):
            want = slow(c, calls[i], t.epoch, e)
            assert p[i, 0] == pytest.approx(want[0], abs=1e-9) and z[i, 0] == pytest.approx(want[1], abs=1e-9) if names[i] != "UP" else p[i, 0] == pytest.approx(0, abs=1e-9) and abs(z[i, 0]) < 1e-3
    coin = study.coins(weeks, 3, 1)
    for d in range(3):
        turned = c._replace(side=(c.side * coin[c.week, d]).astype(np.int8))
        again = study.plain_sums(turned, calls, weeks)
        for e in range(4):
            a, b = study.score(sums, every, ups, on[e], coin[on[e]]), study.score(again, *study.totals(turned, weeks), on[e])
            np.testing.assert_allclose(a[0][:, d], b[0][:, 0], atol=1e-9)
            np.testing.assert_allclose(a[1][[0, 1, 3], d], b[1][[0, 1, 3], 0], atol=1e-7)


def test_combinations_are_those_of_a_slow_count(small):
    t, m, s = small[2]
    t = split(t)
    c, listed = study.case(t, m[120], 120, 1.5), study.codes(s)
    sums, many, went = study.combinations(t, c, s, listed)
    sides, times, states, code = listed
    assert len(np.unique(code, axis=0)) == len(code) and not ((code[:, 1] < 0) & (code[:, 3] == 0) & (code[:, 4] == 0)).any()
    filled = np.flatnonzero(sums.n.sum(1) > 50)
    for r in np.random.default_rng(3).choice(filled, 60, replace=False):
        line = {f"c{q}": v for q, v in enumerate(code[r])} | dict(way=1)
        call = study.call_of(s, listed, line)[c.row].astype(float)
        want = study.plain_sums(c, call[None], len(t.epoch))
        for a, b in zip(want, sums):
            np.testing.assert_array_equal(a[0], b[r])
        assert went[r].tolist() == [c.side[(call != 0) & (c.epoch == e)].sum() for e in range(4)]
        assert many[r].tolist() == [len(np.unique(c.move[(call != 0) & (c.epoch == e)])) for e in range(4)]
        assert np.array_equal(study.call_of(s, listed, line | dict(way=-1))[c.row], -call)


def test_a_field_has_half_the_points_of_its_auc(small):
    t, m, s = small[2]
    t = split(t)
    c = study.case(t, m[120], 120, 1.0)
    calls, there = study.field_calls(c, s.fields[["ret12", "note_1h"]])
    assert np.abs(calls).max() < 1 and there.mean() > 0.9
    p = study.score(study.plain_sums(c, calls, len(t.epoch), there), *study.totals(c, len(t.epoch)), study.epochs_of(t)[1])[0][0, 0]
    here = c.epoch == 1
    up = (c.side[here] > 0).mean()
    assert p / 50 == pytest.approx((study.auc(s.fields.ret12.to_numpy(float)[c.row[here]], c.side[here] > 0) - 0.5) * 4 * up * (1 - up), abs=1e-9)
    assert study.auc(np.array([1.0, 2, 3, np.nan]), np.array([False, False, True, True])) == 1 and study.auc(np.array([1.0, 1]), np.array([False, True])) == 0.5


def test_the_page_says_what_a_hand_count_says(small):
    t, m, s = small[2]
    t = split(t)
    c = study.case(t, m[60], 60, 1.5)
    call = s.sides["BODY_H1"][c.row].astype(float)
    p = study.page(t, c, call)
    for e, name in enumerate(study.EPOCHS):
        k = (c.epoch == e) & (call != 0)
        assert p[name]["starts"] == k.sum() and p[name]["right"] == pytest.approx(100 * (call[k] == c.side[k]).mean(), abs=0.006) and p[name]["points"] == pytest.approx(slow(c, call, t.epoch, e)[0], abs=0.006)
        up = k & (call > 0)
        assert p[name]["says_up"] == up.sum() and p[name]["up_right"] == pytest.approx(100 * (c.side[up] > 0).mean(), abs=0.006)
        assert p[name]["right_95"][0] < p[name]["right"] < p[name]["right_95"][1]
    w = study.whole(t, m[60], s.sides["BODY_H1"], 1.5)["ALL"]
    on = m[60].known & (s.sides["BODY_H1"] != 0)
    got = m[60].size[on] * s.sides["BODY_H1"][on]
    assert w["starts"] == on.sum() and w["big_right"] == pytest.approx(100 * (got > 1.5).mean(), abs=0.006) and w["big_wrong"] == pytest.approx(100 * (got < -1.5).mean(), abs=0.006)
    assert w["right"] == pytest.approx(50 + 50 * np.sign(got).mean(), abs=0.006)


def test_when_finds_a_wild_hour_and_the_clock_explains_it(small):
    t, m, s = small[2]
    t = split(t)
    hour = (t.ny % 1440) // 60 == 10
    size = np.where(m[60].known, m[60].size * np.where(hour, 3, 1), np.nan)
    one = m[60]._replace(size=size, slow=np.where(m[60].known, m[60].slow * np.where(hour, 3, 1), np.nan))
    got = study.when(t, one, {"HOUR": hour, "FIRST_HALF": hour & (t.ny % 60 < 30), "MONDAY": s.context["MONDAY"]}, 1.5, 60)
    assert (got[got.context == "HOUR"].lift > 2).all() and (got[got.context == "HOUR"].lift_same_clock.round(6) == 1).all()
    assert study.holds(got, "lift").to_dict()["HOUR"] == 1 and study.holds(got, "lift_same_clock").to_dict()["HOUR"] == 0 and study.holds(got, "lift").to_dict()["MONDAY"] == 0
    for e, name in enumerate(study.EPOCHS):
        line = got[(got.context == "HOUR") & (got.epoch == name)].iloc[0]
        k = m[60].known & (t.epoch[np.maximum(t.week, 0)] == e)
        big = np.abs(np.nan_to_num(size)) > 1.5
        up = one.size[k & hour & big] > 0
        assert line.big == big[k & hour].sum() and line.up == pytest.approx(100 * up.mean()) and line.up_95[0] < line.up < line.up_95[1]
        assert line.big_against_quiet == pytest.approx(big[k & hour].sum() / big[k].sum() / (np.abs(size[k & hour]) < 0.5).sum() * (np.abs(size[k]) < 0.5).sum())
        assert line.chance == pytest.approx(100 * big[k & hour].mean()) and line.lift == pytest.approx(big[k & hour].mean() / big[k].mean()) and line.share_of_big == pytest.approx(100 * big[k & hour].sum() / big[k].sum())
    assert set(got[got.context == "HOUR"]["holds"]) == {0} and (study.when(t, one, {"HOUR": hour}, 1.5, 60)["holds"] == 0).all()  # the clock explains it, so not by all four counts
    table = study.hours(t, one, 1.5, 60)
    assert table.groupby("epoch").share_of_big.sum().round(6).eq(100).all() and table.groupby("epoch").share_of_largest_bars.sum().round(6).eq(100).all() and set(table.groupby("epoch").chance.idxmax().map(table.hour)) == {10}


def test_the_hour_of_the_move_is_not_the_hour_of_the_start():
    bars, note = market(stop="2012-06-01")
    ny = pd.DatetimeIndex(bars.time).tz_convert("America/New_York")
    jump = np.where((ny.hour == 8) & (ny.minute == 30), np.where(np.arange(len(bars)) // 276 % 2, 30.0, -30.0), 0.0)
    for k in ("open", "high", "low", "close"):
        bars[k] = bars[k] + np.cumsum(jump) - (jump if k == "open" else 0)
    bars["high"], bars["low"] = bars[["open", "high", "close"]].max(axis=1), bars[["open", "low", "close"]].min(axis=1)
    t = split(study.tape(bars, BEGIN))
    m = study.moves(t, 120)
    table = study.hours(t, m, 4.0, 120)
    assert (table[table.hour == 8].share_of_largest_bars > 90).all() and (table[table.hour == 8].share_of_big < 40).all() and (table[table.hour == 7].share_of_big > 40).all()
    first = table[(table.hour == 7)].minutes_to_half
    assert first.between(30, 90).all()


def test_the_ten_best_times_are_ten_different_ones(worlds):
    t, s, m, _ = worlds["NOTHING"]
    table = study.best_times(t, m[120], 120, s)
    c = study.case(t, m[120], 120, study.BIG)
    assert (table.lowest.diff().dropna() <= 0).all() and 1 <= table.BEST.sum() <= 10 and np.allclose(table.lowest, table[[f"lowest_{k}" for k in study.LIFTS]].min(axis=1))
    everything, seen = np.ones(len(t.clock), bool), np.zeros(len(c.row), bool)
    for _, line in table[table.BEST].iterrows():
        on = (everything if line.time == "ANY" else s.time[line.time]) & (everything if line.context == "ANY" else np.asarray(s.context[line.context]))
        assert 2 * (on[c.row] & seen).sum() < on[c.row].sum()
        seen |= on[c.row]
    line = table.iloc[0]
    on = (everything if line.time == "ANY" else s.time[line.time]) & (everything if line.context == "ANY" else np.asarray(s.context[line.context]))
    got = study.when(t, m[120], {"X": on}, study.BIG, 120)
    for k in study.LIFTS:
        assert got[k].min() == pytest.approx(line[f"lowest_{k}"])
    way = study.way_in_best(t, m[120], 120, s, table)
    assert set(zip(way.time, way.context)) <= set(zip(table[table.BEST].time, table[table.BEST].context)) and (way[way.epoch != "ALL"].moves >= 25).all()


# The whole study


@pytest.fixture(scope="module")
def worlds():
    out = {}
    for name, follow in (("FOLLOWS", 3.0), ("NOTHING", 0.0)):
        bars, note = market(stop="2014-02-01", seed=5, follow=follow, link=0.0)
        t, m, s = read(bars, note)
        t = split(t)
        m = {w: v._replace(size=v.size * 3) for w, v in m.items()}  # invented gold is calmer than real gold
        out[name] = (t, s, m, study.study(t, s, m, draws=200, few=50))
    return out


def test_a_note_that_leads_is_found_and_nothing_else_is(worlds):
    t, s, m, (found, tables, cases, listed) = worlds["NOTHING"]
    assert sum(found[k]["stable"] for k in ("FIELDS", "SIGNS", "COMBINATIONS")) == 0
    t, s, m, (found, tables, cases, listed) = worlds["FOLLOWS"]
    table = tables["SIGNS"]
    stable = table[table.STABLE]
    assert "NOTE_5M" in set(stable.name) and (stable.way == 1).all() and stable.name.str.startswith("NOTE").all()
    assert tables["COMBINATIONS"][tables["COMBINATIONS"].STABLE].name.str.contains("NOTE").all() and found["UNSEEN"]["MEAN"]["points"] > found["UNSEEN"]["MEAN"]["by_luck"][1]
    for _, line in tables["COMBINATIONS"].head(3).iterrows():
        c = cases[line.window, study.BIG]
        p = study.page(t, c, study.call_of(s, listed, line)[c.row].astype(float))
        for e in study.EPOCHS:
            for k in ("right", "up_right", "down_right"):
                assert p[e][k] is None and np.isnan(line[f"{k} {e}"]) or p[e][k] == pytest.approx(line[f"{k} {e}"], abs=0.006)
            assert p[e]["points"] == pytest.approx(line[f"points {e}"], abs=0.006) and p[e]["moves"] == line[f"moves {e}"]


def test_a_rehearsal_tells_no_direction(worlds):
    t, s, m, _ = worlds["FOLLOWS"]
    found, tables, *_ = study.study(t, s, m, real=False, draws=20, few=10)
    assert tables == {} and set(found["SIGNS"]) == {"tries", "ceiling", "over_luck_in_all_epochs_by_luck"} and set(found["UNSEEN"]["2011-2015"]) == {"by_luck"} and "UP" not in found["TOO_FEW"]["SIGNS 60 2"]


def test_the_name_says_the_way_and_equal_finds_are_one(worlds):
    t, s, m, (found, tables, cases, listed) = worlds["FOLLOWS"]
    sides, times, states, _ = listed
    up, note, hour = sides.index("UP"), sides.index("NOTE_5M"), times.index("HOUR_09")
    assert study.told((up, -1, 1, hour, 0), sides, times, states, -1) == "DOWN & HOUR_09" and study.told((up, -1, 1, hour, 0), sides, times, states) == "UP & HOUR_09"
    assert study.told((note, 0 if note else 1, -1, 0, 0), sides, times, states, -1).startswith("OPPOSITE OF (NOTE_5M AGAINST ")
    table = tables["COMBINATIONS"]
    got = study.finds(s, listed, table, cases)
    assert got[table.STABLE].head(400).notna().all() and got[~table.STABLE].isna().all() and got.max() + 1 < table.STABLE.sum() and got.iloc[0] == 0
    fields = tables["FIELDS"]
    line = fields.iloc[0]
    c = cases[line.window, line.limit]
    assert line["auc 2011-2015"] == pytest.approx(study.auc(s.fields[line["name"]].to_numpy(float)[c.row[c.epoch == 0]], c.side[c.epoch == 0] > 0))
    assert np.sign(line["auc 2011-2015"] - 0.5) * line.way == np.sign(line["points 2011-2015"])


def test_a_coin_keeps_the_size_of_every_bar_and_nothing_of_its_side():
    bars, _ = market()
    got = study.coin_bars(bars, 3)
    move, old = np.diff(np.log(got.close)), np.diff(np.log(bars.close))
    np.testing.assert_allclose(np.abs(move), np.abs(old), atol=1e-12)
    assert abs((np.sign(move) == np.sign(old)).mean() - 0.5) < 0.02
    assert (got.high >= got[["open", "close"]].max(axis=1) - 1e-9).all() and (got.low <= got[["open", "close"]].min(axis=1) + 1e-9).all()
    np.testing.assert_allclose(np.log(got.high / got.low), np.log(bars.high / bars.low), atol=1e-9)


def test_the_four_best_of_others_are_tried_on_the_one_left_out():
    weeks, rng = 80, np.random.default_rng(1)
    on = [np.arange(weeks) // 20 == e for e in range(4)]
    n = np.full((60, weeks), 10.0)
    side = np.where(rng.random((60, weeks)) < 0.5, 1.0, -1.0)
    hit = side * 2
    hit[:20] = np.where(on[3], -3.0, 3.0) + 0.1 * side[:20]  # right in three epochs, wrong in the last
    got = study.unseen([(study.Sums(n, hit, np.zeros((60, weeks))), np.full(weeks, 100.0), np.zeros(weeks))], on)
    assert got["2025-2026H1"][0] == pytest.approx(-15, abs=0.5)
