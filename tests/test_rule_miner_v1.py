"""The rule miner: conditions known in time, every rule the same upside down, and trades found as written. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from gx1.features import new_york
from gx1.setups import leads
from gx1.studies import rule_miner_v1 as miner
from gx1.studies import us10y_lead_v1 as lead
from tests.test_us10y_lead_v1 import FIVE, market

RELEASES = pd.DatetimeIndex(["2012-01-06 13:30", "2012-02-03 13:30", "2012-03-13 18:00", "2012-04-06 12:30", "2012-04-25 18:00", "2012-05-04 12:30", "2012-05-15 12:30", "2012-05-24 12:30"], tz="UTC")


def plans(times=RELEASES, came=True, since="1990-01-01", gone="2026-07-01"):
    return pd.DataFrame(dict(release_utc=times, event="cpi", known_from=pd.Timestamp(since, tz="UTC"), seen_to=pd.Timestamp(gone, tz="UTC"), came=came))


def conditions(bars, note, p=None):
    t = lead.tape(bars)
    sided, plain = miner.macro(t, lead.note_seen(t, note), lead.since_release(t, RELEASES), plans() if p is None else p)
    return t, sided, plain, miner.clock_and_volume(t), miner.structure(t)


@pytest.fixture(scope="module")
def small():
    bars, note = market()
    return bars, note, conditions(bars, note)


def test_every_condition_happens_and_none_always(small):
    t, sided, plain, when, level = small[2]
    for k, v in {**sided, **level}.items():
        assert set(np.unique(v)) <= {-1, 0, 1} and (v[t.open_for] == 1).sum() > 5 and (v[t.open_for] == -1).sum() > 5, k
    for k, v in {**plain, **when}.items():
        assert v.dtype == bool and v[t.open_for].any() and (k == miner.ANY or not v[t.open_for].all()), k


def test_upside_down_every_side_turns(small):
    bars, note, (t, sided, plain, when, level) = small
    turned, top = bars.copy(), 4000.0
    for one, other in (("open", "open"), ("close", "close"), ("high", "low"), ("low", "high")):
        turned[one] = top - bars[other]
        turned[f"bid_{one}"], turned[f"ask_{one}"] = top - bars[f"ask_{other}"], top - bars[f"bid_{other}"]
    other = conditions(turned, -note)
    for k, v in level.items():
        assert np.array_equal(v, -other[4][k]), k
    for k in ("NOTE_5M", "NOTE_15M", "NOTE_1H", "NOTE_4H", "NOTE_BEYOND_YESTERDAY", "NOTE_TREND", "NOTE_SINCE_RELEASE", "GOLD_WENT_OTHER_WAY"):
        assert (sided[k] != -other[1][k]).mean() < 0.002, k  # the log of a turned price is not quite the turned log


@pytest.mark.parametrize("cut", [18000, 25001])
def test_no_condition_sees_later_bars(small, cut):
    bars, note, whole = small
    end = bars.time[cut - 1] + FIVE
    known = plans()
    part = conditions(bars.iloc[:cut], note[note.index <= end], known)
    for a, b in zip(whole[1:], part[1:]):
        for k in a:
            assert np.array_equal(a[k][:cut], b[k]), k


def test_the_plans_are_only_used_while_they_stood():
    bars, note = market()
    t = lead.tape(bars)
    ends, due = pd.DatetimeIndex(t.bars.time) + FIVE, RELEASES[1]
    at = lambda x: pd.Timestamp(x, tz="UTC")  # noqa: E731
    ahead, today = miner.planned(t, plans(RELEASES[1:2]))
    before = (ends < due) & (ends >= due - pd.Timedelta("2h"))
    assert np.array_equal(ahead <= 120, before) and ahead[before].tolist() == list(range(120, 0, -5))
    day = t.day == t.day[np.flatnonzero(before)[0]]
    assert np.array_equal(today, day)
    late = miner.planned(t, plans(RELEASES[1:2], since="2012-02-03 12:30"))
    assert (late[0] <= 120).sum() == 12 and not late[1][ends < at("2012-02-03 12:30")].any() and late[1][ends > due].any()
    off = miner.planned(t, plans(RELEASES[1:2], came=False, gone="2012-02-03 12:30"))
    assert (off[0] <= 120).sum() == 12 and not off[1][ends >= at("2012-02-03 12:30")].any()


def test_the_way_since_a_release_starts_at_the_last_close_before_it(small):
    bars, note, (t, sided, *_) = small
    since, seen = lead.since_release(t, RELEASES), lead.note_seen(t, note)
    usual = lead.usual(lead.moved(t, seen, 3), 3)
    ends = pd.DatetimeIndex(t.bars.time) + FIVE
    hit = np.zeros(len(ends), int)
    for i in np.flatnonzero(since <= 120):
        start = seen[np.flatnonzero(ends <= RELEASES[RELEASES < ends[i]][-1])[-1]]
        if abs(seen[i] - start) >= 3 * usual[i]:
            hit[i] = np.sign(seen[i] - start)
    assert np.array_equal(hit, sided["NOTE_SINCE_RELEASE"]) and np.abs(hit).sum() > 10


def test_the_list_of_rules():
    listed = miner.rules(["A", "B"], ["P"], [miner.ANY, "X"], ["L", "M", "N"])
    assert len(listed) == len(set(listed)) == 2 * (2 * (2 + 4 * 3) + 2 * 3)
    assert all(r.macro_way != 0 or r.level_way != 0 for r in listed) and all((r.level == miner.ANY) == (r.level_way == 0) for r in listed)
    assert str(listed[0]) == "+A" and str(miner.Rule("P", 0, "X", "L", -1)) == "P & X & -L"


def test_the_real_list_has_the_size_told_in_the_plan(small):
    _, sided, plain, when, level = small[2]
    assert (len(sided), len(plain), len(when), len(level)) == (10, 5, 11, 13)
    assert len(miner.rules(sided, plain, when, level)) == 7370


def test_trades_are_found_as_the_rule_reads(small):
    t, sided, plain, when, level = small[2]
    listed = miner.rules(sided, plain, when, level)
    got = miner.found(t, sided, plain, when, level, listed)
    pick = np.random.default_rng(3).choice(len(listed), 120, replace=False)
    both = 0
    for r in pick:
        rule, last, want = listed[r], -10**9, []
        for i in np.flatnonzero(t.open_for & when[rule.time]):
            if i < last + 24:
                continue
            for side in (1, -1):
                a = plain[rule.macro][i] if rule.macro_way == 0 else sided[rule.macro][i] == side * rule.macro_way
                c = rule.level_way == 0 or level[rule.level][i] == side * rule.level_way
                if a and c:
                    want.append((i, side))
                    last = i
        row, side = got[r]
        assert list(zip(row.tolist(), side.tolist())) == want, rule
        both += len({1, -1} & set(side.tolist())) == 2
    assert both > 40


def test_unseen_picks_on_three_epochs_and_looks_at_the_fourth():
    rng, epoch = np.random.default_rng(0), np.repeat(np.arange(4), 30)
    count = np.full((50, 120), 3.0)
    way = rng.normal(0, 1, (50, 120))
    way[:5, 30:] += 9.0  # five tries that are good in all but the first epoch
    way[5:10] += 6.0  # and five that are good in all
    w = lead.Weeks(count, way, -way)
    got = miner.unseen(w, epoch, np.ones(50, bool), best=5)
    assert got["2011-2015"]["left"] < 0.4 and got["2011-2015"]["left_where_found"] == pytest.approx(3, abs=0.2)
    assert got["2022-2024"]["above_zero"] == 5 and got["2022-2024"]["left"] == pytest.approx(2, abs=0.2)
    use, slow = np.arange(50) != 7, {e: [] for e in lead.EPOCHS}
    turn = np.concatenate(lead.coins(epoch, 40, 6)).astype(bool)
    for d in range(40):
        f = turn[:, d]
        one = miner.unseen(lead.Weeks(count, np.where(f, -way - 0.3, way), way), epoch, use, best=5)
        [slow[e].append(one[e]["left"]) for e in slow]
    fast = miner.unseen_by_luck(lead.Weeks(count, way, -way - 0.3), epoch, use, best=5, draws=40, seed=6)
    for e in slow:
        assert [fast[e][k] for k in ("low", "middle", "high")] == pytest.approx(np.percentile(slow[e], [2.5, 50, 97.5]), abs=3e-4)


def test_every_condition_reads_as_the_plan_says(small):
    """Each condition once more, one bar at a time, straight from the tables of the plan."""
    bars, note, (t, sided, plain, when, level) = small[0], small[1], small[2]
    seen, since = lead.note_seen(t, note), lead.since_release(t, RELEASES)
    c, h, low, o, u = *(bars[k].to_numpy() for k in ("close", "high", "low", "open")), t.atr
    pdh, pdl = new_york.yesterday(bars)
    london, ny = t.london, t.ny
    v3 = bars.volume.rolling(3).sum().to_numpy()
    size = {n: np.abs(lead.moved(t, seen, n, 75 if n == 48 else 0)) for n in (1, 3, 12, 48)}
    ewm = pd.Series(seen).ewm(span=5520, ignore_na=True).mean().to_numpy()
    ratio = t.atr / c
    vw = ((h + low + c) / 3 * bars.volume).rolling(276).sum().to_numpy() / bars.volume.rolling(276).sum().to_numpy()
    days = {d: np.flatnonzero(t.day == d) for d in np.unique(t.day)}
    rng = np.random.default_rng(8)
    pick = set(rng.choice(np.flatnonzero(t.open_for & (np.arange(len(c)) > 14000)), 1500, replace=False).tolist())
    for v in (*sided.values(), *level.values()):  # and some where it happens
        hit = np.flatnonzero((v != 0) & t.open_for & (np.arange(len(c)) > 14000))
        pick |= set(rng.choice(hit, min(25, len(hit)), replace=False).tolist())
    for i in sorted(pick):
        def usual(n):
            return np.nanmean(size[n][i - n - 5519 : i - n + 1])
        def way(n, times):
            return np.sign(seen[i] - seen[i - n]) if size[n][i] >= times * usual(n) else 0
        y = days[t.day[i] - 1]
        want = dict(NOTE_5M=way(1, 4), NOTE_15M=way(3, 4), NOTE_1H=way(12, 3), NOTE_4H=way(48, 2))
        want["NOTE_BEYOND_YESTERDAY"] = int(seen[i] > np.nanmax(seen[y])) - int(seen[i] < np.nanmin(seen[y]))
        five = seen[i] - seen[i - 1380]
        want["NOTE_TREND"] = np.sign(five) if np.sign(five) == np.sign(seen[i] - ewm[i]) else 0
        fell = np.sign(c[i] - c[i - 48])
        want["GOLD_WENT_OTHER_WAY"] = way(48, 1.5) if way(48, 1.5) == -fell else 0
        got = {k: int(sided[k][i]) for k in want}
        assert got == {k: int(v) for k, v in want.items()}, (i, got, want)
        wide = ratio[i] / ratio[i - 5519 : i + 1].mean()
        same = np.flatnonzero(ny[:i] == ny[i])[-20:]
        busy = v3[i] / v3[same].mean()
        hours = dict(ASIA=not (london[i] >= 480 and ny[i] <= 900), LONDON=london[i] >= 480 and ny[i] < 500, NEW_YORK_MORNING=500 <= ny[i] < 720, NEW_YORK_AFTERNOON=720 <= ny[i] <= 900,
                     LONDON_FIRST_HOUR=480 <= london[i] < 540, NEW_YORK_OPENINGS=500 <= ny[i] < 630, VOLUME_HIGH=busy >= 1.5, VOLUME_LOW=busy <= 0.67, ATR_HIGH=wide >= 1.25, ATR_LOW=wide <= 0.8)
        assert {k: bool(when[k][i]) for k in hours} == {k: bool(v) for k, v in hours.items()}, (i, ny[i])
        assert (plain["RELEASE_LAST_30M"][i], plain["RELEASE_30_TO_120M"][i]) == (since[i] <= 30, 30 < since[i] <= 120) and plain["NO_RELEASE_DAY"][i] != plain["RELEASE_DAY"][i]
        top, floor = pdh[i], pdl[i]
        near = dict(ABOVE_PDH=int(c[i] > top) - int(c[i] < floor), BREAKS_PDH=int(c[i] > top + 0.1 * u[i] and c[i - 3] <= top) - int(c[i] < floor - 0.1 * u[i] and c[i - 3] >= floor),
                    CLOSE_UNDER_PDH=int(0 <= top - c[i] <= 0.25 * u[i]) - int(0 <= c[i] - floor <= 0.25 * u[i]),
                    UPPER_THIRD_OF_YESTERDAY=int(0 <= top - c[i] <= (top - floor) / 3) - int(0 <= c[i] - floor <= (top - floor) / 3),
                    FAR_OVER_VWAP=int(c[i] > vw[i] + 1.5 * u[i]) - int(c[i] < vw[i] - 1.5 * u[i]), ROSE_LAST_HOUR=int(c[i] - c[i - 12] >= u[i]) - int(c[i - 12] - c[i] >= u[i]),
                    NEW_24H_HIGH=int(any(c[j] > h[j - 276 : j].max() for j in range(i - 2, i + 1))) - int(any(c[j] < low[j - 276 : j].min() for j in range(i - 2, i + 1))))
        r = h[i] - low[i]
        near["REJECTS_LOWER"] = int(c[i] > o[i] and c[i] >= h[i] - r / 3 and c[i] > c[i - 1] and r >= 0.2 * u[i]) - int(c[i] < o[i] and c[i] <= low[i] + r / 3 and c[i] < c[i - 1] and r >= 0.2 * u[i])
        assert {k: int(level[k][i]) for k in near} == near, (i, {k: int(level[k][i]) for k in near}, near)


def test_the_leading_rules_and_the_two_sessions(small):
    bars, note, (t, sided, _plain, _when, level) = small[0], small[1], small[2]
    seen, c = lead.note_seen(t, note), bars.close.to_numpy()
    for k, n in (("15M", 3), ("30M", 6)):
        assert np.array_equal(sided[f"NOTE_LEADS_{k}"], leads.lead(np.log(c), seen, t.atr / c, n))
    utc = (bars.time.dt.hour * 60 + bars.time.dt.minute).to_numpy()
    asia, city = (utc < 720) & (t.london <= 480) , (t.london > 480) & (t.ny <= 500)
    for name, inside, open_ in (("ABOVE_ASIA", asia, t.london > 480), ("ABOVE_LONDON", city, t.ny > 500)):
        for d in range(60, 110, 7):
            day = t.day == d
            top, floor = bars.high[day & inside].max(), bars.low[day & inside].min()
            i = np.flatnonzero(day & inside)[-1] + 5
            assert level[name][i] == int(c[i] > top) - int(c[i] < floor), (name, d)


def test_the_leading_rules_turn_when_gold_goes_against_the_note():
    bars, note = market(link=-1.5)
    t, sided, *_ = conditions(bars, note)
    seen = lead.note_seen(t, note)
    for k, n in (("15M", 3), ("30M", 6)):
        side, move = sided[f"NOTE_LEADS_{k}"], lead.moved(t, seen, n, 10**6)
        assert (side != 0).sum() > 50 and (side == -np.sign(move))[side != 0].all(), k


def test_a_sweep_goes_under_and_comes_back(small):
    bars, _note, (t, _sided, plain, _when, level) = small[0], small[1], small[2]
    c, h, low = (bars[k].to_numpy() for k in ("close", "high", "low"))
    pdh, pdl = new_york.yesterday(bars)
    hit = np.flatnonzero((level["SWEPT_PDL"] == 1) & t.open_for)
    assert len(hit) > 20
    for i in hit:
        assert any(c[j] > pdl[j] and any(c[k - 1] >= pdl[j] > low[k] for k in range(j - 5, j + 1)) for j in range(i - 2, i + 1))
    wait = np.array([min([(r - e) / pd.Timedelta("1min") for r in RELEASES if r > e], default=np.inf) for e in pd.DatetimeIndex(bars.time) + FIVE])
    assert np.array_equal(plain["RELEASE_NEXT_2H"], wait <= 120) and plain["RELEASE_NEXT_2H"].sum() > 100


def cut(bars, note, i):
    """What was known when bar i closed."""
    return bars.iloc[: i + 1], note[note.index <= bars.time[i] + FIVE]


def test_a_condition_is_the_same_when_the_tape_ends_there(small):
    bars, note, (t, sided, plain, when, level) = small[0], small[1], small[2]
    for one in (sided, when, level):
        for name, v in one.items():
            turn = np.flatnonzero(np.r_[False, v[1:] != v[:-1]] & t.open_for & (np.arange(len(v)) > 9000))
            for i in turn[[len(turn) // 3]] if len(turn) else ():
                got = conditions(*cut(bars, note, i - 1))
                for a, b in ((sided, got[1]), (plain, got[2]), (when, got[3]), (level, got[4])):
                    for k in a:
                        assert a[k][i - 1] == b[k][-1], (name, k, i)


def test_unseen_never_picks_a_try_without_trades_enough():
    epoch, rng = np.repeat(np.arange(4), 30), np.random.default_rng(0)
    count, way = np.full((30, 120), 3.0), rng.normal(0, 1, (30, 120))
    way[:5] += 30
    use = np.arange(30) >= 5
    got = miner.unseen(lead.Weeks(count, way, -way), epoch, use, best=5)
    assert all(abs(x["left"]) < 1 and x["left_where_found"] < 1 for x in got.values())


def test_the_trend_and_the_sweep_of_asia(small):
    """The two that lean on the old rules: what they mean, seen from the outside."""
    bars, note, (t, sided, plain, when, level) = small
    c, h, low = (bars[k].to_numpy() for k in ("close", "high", "low"))
    end = np.r_[t.day[1:] != t.day[:-1], True]
    d1 = pd.Series(c[end])
    over = np.r_[0, np.sign(d1 - d1.ewm(span=20, adjust=False).mean()).to_numpy()[:-1]][t.day]  # yesterday against its average
    up, down = level["TREND_UP"] == 1, level["TREND_UP"] == -1
    assert up.sum() > 1000 and down.sum() > 1000 and (over[up] == 1).all() and (over[down] == -1).all()
    utc = (bars.time.dt.hour * 60 + bars.time.dt.minute).to_numpy()
    hit = np.flatnonzero((level["SWEPT_ASIA_LOW"] == 1) & (level["SWEPT_ASIA_LOW"] != -1))
    assert len(hit) > 20
    for i in hit[::3]:
        day = np.flatnonzero((t.day == t.day[i]) & (utc < 720) & (t.london <= 480))
        floor = low[day].min()
        assert any(c[j] > floor and low[j - 6 : j + 1].min() < floor and t.london[j] > 480 and t.ny[j] <= 500 for j in range(i - 2, i + 1)), bars.time[i]


def test_conditions_count_for_a_quarter_of_an_hour():
    assert miner.lately([0, 1, 0, 0, 0, 1, 1, 0, 0, 0]).tolist() == [False, True, True, True, False, True, True, True, True, False]


def test_the_numbers_of_the_plan():
    assert (miner.FLIPS, miner.MOVES, miner.BEST, miner.UNSEEN, miner.RECENT) == (2000, 300, 20, 200, 3)


def test_finds():
    """Rules 0 and 1 share most trades, 2 has the same bars and the other side, 3 has half of rule 0 and as many of its own."""
    row = np.arange(1, 11)
    buy = np.ones(10, np.int8)
    trades = [(row, buy), (np.r_[row[:6], 50, 51], buy[:8]), (row, -buy), (np.r_[row[:4], 60, 61, 62, 63], buy[:8]), (row[:2], buy[:2])]
    assert miner.finds([0, 4, 6, 9, 1, 12], trades) == [[0, 4, 1, 12], [6], [9]]
    assert miner.finds([12, 0], trades) == [[12], [0]]  # the smaller one was first, and most of the larger is its own
    assert miner.finds([], trades) == []
