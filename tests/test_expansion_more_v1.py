"""More on the triggers of an expansion: the rules counted once more bar by bar, the filters, the order book, and every number and verdict that is told. Invented prices only."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from gx1.features import new_york
from gx1.studies import big_moves_book_state_v1 as book
from gx1.studies import big_moves_v1 as moves
from gx1.studies import expansion_state_v1 as expansion
from gx1.studies import expansion_v1 as study
from tests.test_big_moves_book_v1 import trades
from tests.test_expansion_v1 import prepared, small, thirds  # noqa: F401  (small is a fixture)
from tests.test_rule_miner_v1 import RELEASES
from tests.test_us10y_lead_v1 import market

FIVE = pd.Timedelta("5min")


def test_the_limits_are_those_of_the_plan():
    e, s = expansion, study
    assert (e.ASIA_FROM, e.ASIA_TO, e.ASIA_BARS, e.BODY, e.LONG, e.LOUD, e.WIDER, e.CROSSED) == (60, 540, 72, 0.5, 0.15, 0, 1.5, 3)
    assert (e.ROW, e.VALLEY, e.LEAST_ROWS, e.QUIET_NIGHT, e.NIGHTS, e.EVENT_ENDS, e.HOUR, e.RANGES) == (0.1, 0.5, 2, 1 / 3, 60, 60, 12, {"RANGE_4H": 48, "RANGE_12H": 144})
    assert set(e.ORDERED) == set(e.FAMILIES) and e.FAMILIES == {"ASIA_HARD": "ASIA", "YESTERDAY_EXPANDING": "YESTERDAY", "RANGE_4H_EXPANDING": "RANGE", "RANGE_12H_EXPANDING": "RANGE", "VALUE": "VALUE", "LVN": "LVN", "EVENT_5": "EVENT", "EVENT_10": "EVENT"}
    assert (s.WINDOWS, s.LARGE, s.WAIT, s.LEAST, s.LEAST_WEEKS, s.PERCENT, s.BEST, s.MAIN_PERCENT, s.SORTER_PERCENT, s.RECENT) == ((60, 120), (1.5, 2.0), 24, 40, 20, 95, 20, 98.75, 97.5, (1, 2))
    assert set(s.MAIN) == {("ANY", f, "ALL_THREE", w) for f in ("TREND", "ANY_FILTER") for w in (60, 120)}
    names = ["ASIA", "ASIA_HARD", "YESTERDAY", "YESTERDAY_EXPANDING", "RANGE_4H", "RANGE_12H", "RANGE_4H_EXPANDING", "RANGE_12H_EXPANDING", "VALUE", "LVN", "EVENT_5", "EVENT_10", "BURST", "ANY", "TWO_OR_MORE", "VALUE_FUTURES", "LVN_FUTURES"]
    assert 2 * sum(len(s.places(n)) for n in names) == 922 and ("ASIA", "QUIET_NOW") in s.places("ANY") and ("ASIA", "QUIET_NOW") not in s.places("ASIA_HARD")


# The triggers once more, one bar at a time


def once_an_hour(raw):
    """Keep what has been silent that way for an hour."""
    out, last = np.zeros(len(raw), np.int8), {1: -99, -1: -99}
    for i in np.flatnonzero(raw):
        if i - last[raw[i]] > 12:
            out[i] = raw[i]
        last[raw[i]] = i
    return out


def test_a_close_on_the_level_is_inside():
    t, top, floor = SimpleNamespace(day=np.zeros(9, int)), np.full(9, 10.0), np.full(9, 5.0)
    assert expansion.crosses(t, np.array([9, 9, 9, 10, 10, 10, 10, 11, 9.0]), top, floor).tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 0]
    assert expansion.crosses(t, np.array([6, 6, 6, 5, 5, 5, 5, 4, 6.0]), top, floor).tolist() == [0, 0, 0, 0, 0, 0, 0, -1, 0]


def test_a_night_with_a_quarter_missing_has_no_range(small):  # noqa: F811
    bars, _, k = small
    i = np.flatnonzero((k.t.day == 60) & (k.t.into > 60) & (k.t.into <= 540))
    for gone, known in ((24, True), (25, False)):
        t = moves.tape(bars.drop(index=i[10 : 10 + gone]).reset_index(drop=True))
        top = expansion.asia(t)[0][0]
        assert np.isfinite(top[(t.day == 60) & (t.into > 540)]).all() == known and np.isfinite(top[(t.day == 61) & (t.into > 540)]).all()


def test_hard_and_expanding_breaks_by_hand(small):  # noqa: F811
    _, _, k = small
    b = k.t.bars
    c, high, low = (b[x].to_numpy() for x in ("close", "high", "low"))
    hard, wide = expansion.strength(k.t, k.s.fields.volz_tod.to_numpy())
    (top, floor), _ = expansion.asia(k.t)
    levels = {"ASIA_HARD": (top, floor), "YESTERDAY_EXPANDING": new_york.yesterday(b)}
    for name, (above, below) in levels.items():
        raw = np.zeros(len(c), np.int8)
        for i in range(3, len(c)):
            if k.t.day[i] == k.t.day[i - 3]:
                raw[i] = int(c[i] > above[i] and min(c[i - 3 : i]) <= above[i]) - int(c[i] < below[i] and max(c[i - 3 : i]) >= below[i])
        raw = np.where(raw == hard, raw, 0) if name == "ASIA_HARD" else np.where(wide, raw, 0)
        assert np.array_equal(k.fired[name], once_an_hour(raw)) and (raw != 0).sum() > 15, name
    for name, n in (("RANGE_4H", 48), ("RANGE_12H", 144)):
        raw = np.array([0] * n + [(int(c[i] > high[i - n : i].max()) - int(c[i] < low[i - n : i].min())) * wide[i] for i in range(n, len(c))])
        assert np.array_equal(k.fired[f"{name}_EXPANDING"], once_an_hour(raw)) and (raw != 0).sum() > 15, name


def test_no_break_after_a_release_when_its_first_bar_is_missing(small):  # noqa: F811
    bars, _, k = small
    first = [np.flatnonzero(pd.DatetimeIndex(bars.time) + FIVE > r)[0] for r in RELEASES]
    t = moves.tape(bars.drop(index=first).reset_index(drop=True))
    assert k.fired["EVENT_5"].any() and not expansion.after_release(t, RELEASES, 5).any() and not expansion.after_release(t, RELEASES, 10).any()


def rows_of(t, d, whole=True):
    """Width of a row on that day: a tenth of the mean H1 ATR of 20 days, as known at its first bar, in ticks of a dime. The valleys use whole ticks."""
    i, close = np.flatnonzero(t.day == d)[0], t.bars.close.to_numpy()
    width = 0.1 * np.nanmean((t.atr / close)[max(i - 5519, 0) : i + 1]) * close[i] / 0.1
    return max(round(width), 1) if whole else width


def test_the_value_area_by_hand(small):  # noqa: F811
    _, _, k = small
    days = expansion.spot_days(k.t)
    edges, _ = expansion.day_levels(k.t, days)
    for d in range(40, 140, 7):
        (base, v, _), (top, floor), half = days[d - 1], edges[d], max(round((rows_of(k.t, d, False) - 1) / 2), 0)
        price = base + np.arange(len(v))
        assert base <= floor < top <= base + len(v) - 1
        assert v[(price >= floor) & (price <= top)].sum() >= 0.7 * v.sum() > v[(price > floor + 2 * half) & (price < top - 2 * half)].sum()
        row = np.convolve(v, np.ones(2 * half + 1), "same")
        assert floor <= base + row.argmax() <= top


def test_a_row_of_the_value_area_is_rounded_once(small, monkeypatch):  # noqa: F811
    """As in the study of the order book: 1.9 ticks is a row of one tick, and 2.1 is one of three."""
    _, _, k = small
    asked = []
    monkeypatch.setattr(expansion, "value", lambda base, v, width: asked.append(width) or (0, 0))
    expansion.day_levels(k.t, expansion.spot_days(k.t))
    first = np.flatnonzero(np.r_[True, np.diff(k.t.day) != 0])
    assert np.allclose(asked[-50:], (0.1 * expansion.slow(k.t)[first] / 0.1)[-50:])
    v = np.array([0, 0, 50, 60, 50, 0, 0, 0, 100, 0, 0], np.int64)
    monkeypatch.undo()
    assert [round((w - 1) / 2) for w in (1.9, 2.1)] == [0, 1] and expansion.value(0, v, 1.9) != expansion.value(0, v, 2.1)


def test_the_top_of_the_value_is_above_its_floor():
    vol = np.zeros(21, np.int64)
    vol[[0, 1, 2, 3, 4, 10, 20]] = [5, 10, 40, 10, 5, 30, 20]
    assert expansion.value(1000, vol, 3) == (1012, 1000)  # 60 in the row of three, five more on both sides, an empty row, and then the row with the next 30


def test_the_valleys_by_hand(small):  # noqa: F811
    _, _, k = small
    days, seen = expansion.spot_days(k.t), 0
    _, holes = expansion.day_levels(k.t, days)
    for d in range(30, 150, 5):
        width, five = rows_of(k.t, d), {}
        for base, v, _ in days[d - 5 : d]:
            for p, x in enumerate(v):
                five[base + p] = five.get(base + p, 0) + x
        low = min(five)
        n = (max(five) - low + 1) // width + 1
        row = [sum(five.get(low + a * width + j, 0) for j in range(width)) for a in range(n)]
        smooth = [(row[max(a - 1, 0)] + row[a] + row[min(a + 1, n - 1)]) / 3 for a in range(n)]
        thin = [smooth[a] <= 0.5 * min(max(smooth[: a + 1]), max(smooth[a:])) for a in range(n)] + [False]
        want, a = [], 0
        while a < n:
            b = a
            while thin[b]:
                b += 1
            if b - a >= 2:
                want.append([low + a * width, low + b * width])
            a = b + 1
        assert holes[d].tolist() == want, d
        seen += len(want)
    assert seen > 10


def test_a_short_day_is_not_yesterday(small):  # noqa: F811
    _, _, k = small
    days = expansion.spot_days(k.t)
    short, gone = days.copy(), days.copy()
    short[80], gone[80] = (*days[80][:2], 99), None
    (a, b), (c, d), (e, _) = (expansion.day_levels(k.t, x) for x in (short, gone, days))
    assert np.array_equal(a, c, equal_nan=True) and all(np.array_equal(x, y) for x, y in zip(b, d)) and not np.array_equal(a[81], e[81])


def by_hand_volume(day, c, edges, holes):
    """Two closes outside after one inside, and through a valley within three bars. Bar by bar, with the levels of the same day."""
    value, through = np.zeros(len(c), np.int8), np.zeros(len(c), np.int8)
    for i in range(3, len(c)):
        d = day[i]
        if day[i - 2] == d:
            top, floor = edges[d]
            value[i] = int(c[i] > top and c[i - 1] > top and c[i - 2] <= top) - int(c[i] < floor and c[i - 1] < floor and c[i - 2] >= floor)
        if day[i - 3] == d:
            for floor, top in holes[d]:
                if c[i] > top >= c[i - 1] and min(c[i - 3 : i]) < floor:
                    through[i] = 1
                if c[i] < floor <= c[i - 1] and max(c[i - 3 : i]) > top:
                    through[i] = -1
    return once_an_hour(value), once_an_hour(through)


def test_value_and_valleys_bar_by_bar(small):  # noqa: F811
    _, _, k = small
    edges, holes = expansion.day_levels(k.t, expansion.spot_days(k.t))
    value, through = by_hand_volume(k.t.day, k.t.bars.close.to_numpy() / 0.1, edges, holes)
    assert np.array_equal(k.fired["VALUE"], value) and np.array_equal(k.fired["LVN"], through)
    assert min((value > 0).sum(), (value < 0).sum()) > 20 and min((through > 0).sum(), (through < 0).sum()) > 3


def test_any_hears_every_trigger_of_the_order(small):  # noqa: F811
    _, _, k = small
    names = ("ASIA_HARD", "YESTERDAY_EXPANDING", "RANGE_4H_EXPANDING", "RANGE_12H_EXPANDING", "VALUE", "LVN", "EVENT_5", "EVENT_10")
    f = np.stack([k.fired[n] for n in names])
    up, down = (f > 0).any(0), (f < 0).any(0)
    assert np.array_equal(k.fired["ANY"], up.astype(int) - down) and all((k.fired["ANY"][k.fired[n] != 0] != 0).any() for n in names)


def test_triggers_that_point_both_ways_are_no_signal(small, monkeypatch):  # noqa: F811
    _, _, k = small
    real = expansion.after_release
    monkeypatch.setattr(expansion, "after_release", lambda t, r, n: np.where(k.fired["VALUE"] != 0, -k.fired["VALUE"], real(t, r, n)).astype(np.int8))
    f = expansion.triggers(k.t, k.s.fields, RELEASES)[0]
    there = k.fired["VALUE"] != 0
    assert there.sum() > 40 and not f["ANY"][there].any() and not f["TWO_OR_MORE"][there].any() and f["ANY"][~there].any()


# The order book


@pytest.fixture(scope="module")
def traded(small):  # noqa: F811
    """The same market with trades in futures, where a dearer contract comes at bar 15000."""
    t = small[2].t
    minutes, ladder = trades(t.bars, change=(15000,))
    price, move = book.futures(t, minutes)
    return t, price, ladder, move, expansion.futures_days(t, ladder, move)


def test_volume_of_futures_per_day_by_hand(traded):
    t, _, ladder, move, days = traded
    bar, tick = np.repeat(np.arange(len(t.clock)), 4), ladder.price_tick + ladder.contract_index.map(move)
    assert move[4] < -250 and len(days) == t.day[-1] + 1
    for d in (20, t.day[15000], 120):
        on = t.day[bar] == d
        want = (ladder.buy + ladder.sell + ladder.unknown)[on].groupby(tick[on]).sum()
        base, v, bars = days[d]
        assert base == want.index.min() and {base + p: x for p, x in enumerate(v) if x} == want[want > 0].to_dict() and bars == (t.day == d).sum()


def test_futures_break_their_own_levels_of_the_days_before(small, traded):  # noqa: F811
    _, _, k = small
    t, price, _, _, days = traded
    close = price.close.to_numpy(float)
    f = expansion.triggers(t, k.s.fields, RELEASES, (close, days))[0]
    value, through = by_hand_volume(t.day, close, *expansion.day_levels(t, days))
    assert np.array_equal(f["VALUE_FUTURES"], value) and np.array_equal(f["LVN_FUTURES"], through) and (value != 0).sum() > 40
    assert all(np.array_equal(f[n], k.fired[n]) for n in k.fired)  # the other triggers do not hear the order book
    later = [(v[0] + 500, v[1], v[2]) if d >= 90 else v for d, v in enumerate(days)]
    g = expansion.triggers(t, k.s.fields, RELEASES, (close, later))[0]
    for n in ("VALUE_FUTURES", "LVN_FUTURES"):
        assert np.array_equal(f[n][t.day <= 90], g[n][t.day <= 90]) and not np.array_equal(f[n][t.day > 90], g[n][t.day > 90])


# The filters and the windows


@pytest.mark.parametrize("wild", [False, True])
def test_a_quiet_night_by_hand(small, wild):  # noqa: F811
    """`wild`: the ATR is fifty times as large in the second half of each tenth night, so it matters which bar the yardstick is from."""
    _, _, k = small
    t, b = k.t, k.t.bars
    t = t._replace(atr=np.where((t.day % 10 == 0) & (t.into > 300) & (t.into <= 540), 50 * t.atr, t.atr)) if wild else t
    quiet, close, size = expansion.quiet_night(t, expansion.asia(t)[1]), b.close.to_numpy(), []
    for d in range(t.day[-1] + 1):
        i = np.flatnonzero((t.day == d) & (t.into > 60) & (t.into <= 540))
        if len(i) < 72:
            size.append(np.nan)
            continue
        unit = np.nanmean((t.atr / close)[max(i[-1] - 5519, 0) : i[-1] + 1]) * close[i[-1]] if i[-1] > 400 else np.nan
        size.append((b.high.values[i].max() - b.low.values[i].min()) / unit)
    size, told = np.array(size), []
    for d in range(40, t.day[-1] + 1):
        past = size[max(d - 60, 0) : d]
        want = size[d] <= np.quantile(past[np.isfinite(past)], 1 / 3)
        here, after = t.day == d, t.into > 540
        assert not quiet[here & ~after].any() and (quiet[here & after] == want).all(), d
        told.append(want)
    assert 0.15 < np.mean(told) < 0.6
    assert wild or np.array_equal(k.filters["QUIET_NIGHT"], np.where(quiet, k.filters["TREND"], 0)) and not np.array_equal(k.filters["QUIET_NIGHT"], k.filters["TREND"])


def test_every_filter_by_hand(small):  # noqa: F811
    _, _, k = small
    f, x, log = k.filters, k.s.fields, pd.Series(np.log(k.t.bars.close.to_numpy()))
    sides = np.stack([np.sign(log - log.ewm(span=n, adjust=False).mean()) for n in (240, 600, 960)])
    trend = np.where((sides == 1).all(0), 1, np.where((sides == -1).all(0), -1, 0))
    assert np.array_equal(f["TREND"], trend)
    rsi = np.where(x.rsi_m15 >= 0.65, 1, np.where(x.rsi_m15 <= 0.35, -1, 0))
    two = np.where((x.levels_near >= 2) & (rsi == trend), trend, 0)
    note, gold = np.sign(x.note_5m.fillna(0)), np.sign(x.ret48.fillna(0))
    three = np.where(note == gold, note, 0)
    assert np.array_equal(f["LEVELS_RSI"], two) and (two != 0).sum() > 100 and np.array_equal(f["NOTE_GOLD_4H"], three)
    assert np.array_equal(f["NOTE"], np.sign(x.note_15m.fillna(0)))
    assert np.array_equal(f["ANY_FILTER"], np.sign(f["QUIET_NIGHT"].astype(int) + two + three))
    small_bars = x.m5_bars_1h <= np.nanquantile(x.m5_bars_1h[moves.moves(k.t, 60).known], 0.2)
    assert np.array_equal(f["QUIET_NOW"], np.where(small_bars & k.windows["ASIA"], trend, 0)) and (f["QUIET_NOW"] != 0).sum() > 100


def test_every_window_by_the_clock(small):  # noqa: F811
    _, _, k = small
    w, ends = k.windows, pd.DatetimeIndex(k.t.bars.time) + FIVE
    ny, london = (z.hour * 60 + z.minute for z in (ends.tz_convert("America/New_York"), ends.tz_convert("Europe/London")))
    since = np.min([np.where(ends > r, (ends - r) / pd.Timedelta("1min"), np.inf) for r in RELEASES], 0)
    want = dict(NEW_YORK=(ny >= 450) & (ny <= 630), LONDON=(london >= 480) & (ny < 450), RELEASE=(since >= 5) & (since <= 15), RELEASE_HOUR=(since >= 5) & (since <= 60), ASIA=(ny >= 1080) | ((ny < 720) & (london < 420)))
    want["ALL_THREE"] = want["NEW_YORK"] | want["LONDON"] | want["RELEASE"]
    for name, v in want.items():
        assert np.array_equal(w[name], v), name
    assert (w["ALL_THREE"] & ~w["NEW_YORK"] & ~w["LONDON"]).any()


# What goes in


@pytest.fixture
def no_state(monkeypatch):
    """Make `prepare` cheap: remember what the triggers would have been given."""
    given = []
    monkeypatch.setattr(expansion, "read", lambda *a: given.append(a) or (None, {}, {}, {}, None))
    return given


def pieces(*spans):
    return pd.concat([market(a, b)[0] for a, b in spans], ignore_index=True)[["time", "open", "high", "low", "close", "volume"]]


def test_a_week_belongs_to_the_years_of_its_wednesday(no_state):
    k = study.prepare(bars=pieces(("2011-11-01", "2011-11-20"), ("2015-12-20", "2016-01-20"), ("2021-12-20", "2022-01-20"), ("2024-12-20", "2025-01-20")), with_book=False)
    begins = pd.DatetimeIndex(k.t.bars.time).tz_convert("America/New_York").tz_localize(None) + pd.Timedelta("7h")
    year = (begins - pd.to_timedelta(begins.dayofweek, unit="D") + pd.Timedelta("2D")).year.to_numpy()
    got = k.t.epoch[k.t.week[k.known]]
    assert np.array_equal(got, np.searchsorted([2021, 2024], year[k.known])) and set(got) == {0, 1, 2} and k.t.names == ("2011-2021", "2022-2024", "2025-2026H1")


def test_a_start_has_both_moves(small):  # noqa: F811
    _, _, k = small
    one, two = (moves.moves(k.t, w).known for w in (60, 120))
    assert np.array_equal(k.known, one & two) and (one & ~two).any() and all(np.isfinite(k.size[w][k.known]).all() for w in (60, 120))


def test_every_coin_is_a_market_of_its_own(no_state):
    bars = pieces(("2012-01-02", "2012-01-20"))
    real = bars.close.to_numpy()
    for seed in (0, 1):
        assert not np.allclose(study.prepare(seed, bars, with_book=False).t.bars.close, real)  # the first coin is number 0, and it is not the real market
    assert np.array_equal(study.prepare(None, bars, with_book=False).t.bars.close, real)


def test_the_order_book_gets_the_coin_as_well(no_state, monkeypatch):
    bars = pieces(("2012-01-02", "2012-01-20"))
    minutes, ladder = trades(bars)
    minutes["high_tick"] += np.arange(len(minutes)) % 300  # the highs are not the closes
    monkeypatch.setattr(book, "load", lambda: (minutes, ladder))
    for seed in (None, 0):
        t = study.prepare(seed, bars).t
        close, days = no_state[-1][-1]
        assert study.prepare(seed, bars).book_from == 0
        far = close * 0.1 - t.bars.close.to_numpy()
        assert np.ptp(far[np.isfinite(far)]) < 0.05 * np.ptp(t.bars.close) and len(days) == t.day[-1] + 1  # futures follow the gold that was made


# The counting


def some_unknown(k):
    """The same market, where no window can start from every third bar."""
    return k._replace(known=k.known & (np.arange(len(k.known)) % 3 > 0))


def test_every_signal_by_hand(small):  # noqa: F811
    k = some_unknown(small[2])
    for a in study.arms(k)[::17]:
        want, last = [], {1: -99, -1: -99}
        for i in np.flatnonzero(k.fired[a.trigger]):
            s = k.fired[a.trigger][i]
            if k.known[i] and k.windows[a.place][i] and (a.filter == "NONE" or k.filters[a.filter][i] == s) and i - last[s] >= 24:
                want.append(i)
                last[s] = i
        assert a.row.tolist() == want and np.array_equal(a.side, k.fired[a.trigger][want]), a[:3]


def test_a_filter_alone_speaks_on_every_bar(small):  # noqa: F811
    k = some_unknown(small[2])
    alone = study.alone(k)
    assert {(p, f) for n in k.fired for p, f in study.places(n)} <= set(alone)
    move = np.r_[np.zeros(3), k.t.bars.close.to_numpy()[3:] - k.t.bars.close.to_numpy()[:-3]] / k.t.atr
    for (place, f), a in alone.items():
        there = k.known if place == "WHOLE_DAY" else k.known & k.windows[place]
        if f == "NONE":  # the last 15 minutes go on
            assert np.array_equal(a.side, np.sign(move[a.row])) and (np.abs(move[a.row]) >= 0.25).all() and there[a.row].all()
            assert len(a.row) > 0.9 * (there & (np.abs(move) > 0.25)).sum()
        else:
            assert np.array_equal(a.row, np.flatnonzero(there & (k.filters[f] != 0))) and np.array_equal(a.side, k.filters[f][a.row])


def rule(k, *name):
    return next(r for r in study.arms(k) if (r.trigger, r.filter, r.place) == name)


def half_hour(k):
    ends = pd.DatetimeIndex(k.t.bars.time).tz_convert("America/New_York") + FIVE
    return (ends.hour * 2 + ends.minute // 30).to_numpy()


def epoch_by_hand(k, a, base, w, e):
    """The numbers of one epoch. The filter alone and the window count as much at each half hour as the signals do."""
    on, hour, size = k.t.epoch[np.maximum(k.t.week, 0)] == e, half_hour(k), k.size[w]
    every = np.flatnonzero(k.known & k.windows[a.place] & on)
    up = np.mean(size[every] > 0)
    (i, s), (j, z) = ((r.row[on[r.row]], r.side[on[r.row]]) for r in (a, base))
    def at_the_same_hours(rows, v):
        return np.mean([v[hour[rows] == h].mean() for h in hour[i]])
    def over(rows, side):
        return 100.0 * (size[rows] * side > 0) - 100 * np.where(side > 0, up, 1 - up)
    own, other = size[i] * s, size[j] * z
    out = dict(n=len(i), up=(s > 0).sum(), up_right=(own[s > 0] > 0).sum(), down_right=(own[s < 0] > 0).sum(), weeks=len(np.unique(k.t.week[i])), all_weeks=len(np.unique(k.t.week[every])),
               right=100 * np.mean(own > 0), points=over(i, s).mean(), mean_move=own.mean(), right_alone=at_the_same_hours(j, 100.0 * (other > 0)), points_alone=at_the_same_hours(j, over(j, z)), mean_move_alone=at_the_same_hours(j, other))
    for x in ("1.5", "2"):
        y = float(x)
        out |= {f"good_{x}": 100 * np.mean(own > y), f"bad_{x}": 100 * np.mean(own < -y), f"large_{x}_usual": at_the_same_hours(every, 100.0 * (np.abs(size[every]) > y)), f"large_{x}_alone": at_the_same_hours(j, 100.0 * (np.abs(other) > y))}
    return out


@pytest.mark.parametrize("w", [60, 120])
@pytest.mark.parametrize("name", [("RANGE_4H", "TREND", "LONDON"), ("ANY", "NOTE", "ALL_THREE")])
def test_every_number_of_a_cell_by_hand(small, w, name):  # noqa: F811
    _, _, k = small
    k = thirds(k)
    a, base = rule(k, *name), study.alone(k)[name[2], name[1]]
    got = study.lines(k, a, w, study.sums(k, base, w), study.usual(k, name[2], w), 50)
    each = [epoch_by_hand(k, a, base, w, e) for e in range(3)]
    for line, parts in zip(got, [[each[0]], [each[1]], [each[2]], each[1:]]):  # the last two together: each signal weighs the same, and has the luck of its own epoch
        n = np.array([v["n"] for v in parts])
        def total(x):
            return sum(v[x] for v in parts)
        want = {x: n @ [v[x] for v in parts] / n.sum() for x in parts[0] if x not in ("n", "up", "up_right", "down_right", "weeks", "all_weeks")}
        want |= dict(signals=n.sum(), weeks=total("weeks"), a_week=n.sum() / total("all_weeks"), says_up=100 * total("up") / n.sum(), up_right=100 * total("up_right") / total("up"), down_right=100 * total("down_right") / (n.sum() - total("up")), lift=want["points"] - want["points_alone"])
        for x in ("1.5", "2"):
            large = want[f"good_{x}"] + want[f"bad_{x}"]
            want |= {f"large_{x}": large, f"large_{x}_times": large / want[f"large_{x}_usual"], f"right_in_large_{x}": 100 * want[f"good_{x}"] / large if large else np.nan}
        for x, v in want.items():
            assert line[x] == pytest.approx(v, nan_ok=True), (x, line["epoch"])
        assert set(want) == {x for x in line if not isinstance(line[x], (str, list))} - {"minutes"}
    assert [v["epoch"] for v in got] == [*study.EPOCHS, study.TOGETHER]


def test_a_rule_from_the_order_book_is_held_against_its_own_weeks(small):  # noqa: F811
    """The same rule in a market that begins when the book does gets the same numbers."""
    _, _, k = small
    k, first = thirds(k), 20
    late = np.where(k.t.week >= first, k.fired["VALUE"], 0).astype(np.int8)
    with_book = k._replace(fired={"VALUE_FUTURES": late, "ANY": k.fired["ANY"]}, book_from=first)
    short = k._replace(fired={"VALUE": late}, known=k.known & (k.t.week >= first))
    a, b = rule(with_book, "VALUE_FUTURES", "TREND", "ALL_THREE"), rule(short, "VALUE", "TREND", "ALL_THREE")
    got, want = study.every_cell(with_book, [a, rule(with_book, "ANY", "TREND", "ALL_THREE")])[0], study.every_cell(short, [b])[0]
    pd.testing.assert_frame_equal(got[:8].drop(columns="trigger"), want.drop(columns="trigger"))
    left = k.t.epoch.tolist().count(1) - (first - k.t.epoch.tolist().count(0))
    assert got.a_week[1] == got.signals[1] / left and left < k.t.epoch.tolist().count(1) and got.a_week[9] == got.signals[9] / k.t.epoch.tolist().count(1)
    made = study.groups(with_book._replace(t=k.t), [a._replace(row=np.tile(a.row, 9))])
    assert all(v[2][:first].sum() == 0 < v[2][first:].sum() and key[2] for key, v in made.items())


@pytest.mark.parametrize("percent", [95.0, 98.75])
def test_a_week_is_one_observation(small, percent):  # noqa: F811
    """Gold goes one way all week, so many signals in a week are as good as one. The interval is drawn once more from whole weeks."""
    _, _, k = small
    k = thirds(k)
    way = np.random.default_rng(4).choice((-1.0, 1.0), len(k.t.epoch))[np.maximum(k.t.week, 0)]
    k = k._replace(size={w: np.abs(v) * way for w, v in k.size.items()})
    a, place = rule(k, "RANGE_4H", "NONE", "NEW_YORK"), "NEW_YORK"
    got, rng, made = study.lines(k, a, 60, study.sums(k, a, 60), study.usual(k, place, 60), 4000, percent), np.random.default_rng(1), []
    own, every = study.sums(k, a, 60).sum(1), study.usual(k, place, 60).sum(1)
    for e in range(3):
        weeks = np.flatnonzero(k.t.epoch == e)
        made.append([(own[:3, d].sum(1), every[:2, d].sum(1)) for d in rng.choice(weeks, (4000, len(weeks)))])
    over = [np.array([(50 * (hit - up / n_all * call), n) for (n, hit, call), (n_all, up) in draws]) for draws in made]
    for e, v in enumerate((*over, over[1] + over[2])):
        want, told = np.percentile(v[:, 0] / v[:, 1], (50 - percent / 2, 50 + percent / 2)), got[e][f"points_{percent:g}"]
        assert np.ptp(told) == pytest.approx(np.ptp(want), rel=0.15) and np.abs(np.array(told) - want).max() < 0.15 * np.ptp(want)


def test_what_is_enough_to_be_judged():
    k = SimpleNamespace(t=SimpleNamespace(week=np.repeat(np.arange(90), 10), epoch=np.repeat([0, 1, 2], 30)))
    def arm(*epochs):  # (signals, weeks) in each
        return study.Arm("", "", "", np.concatenate([e * 300 + np.arange(n) % m * 10 + np.arange(n) // m for e, (n, m) in enumerate(epochs) if n]).astype(int), None)
    assert study.enough(k, arm((0, 1), (40, 20), (40, 20)))
    for bad in (arm((90, 30), (39, 20), (60, 30)), arm((90, 30), (60, 30), (39, 20)), arm((90, 30), (40, 19), (60, 30)), arm((90, 30), (60, 30), (40, 19)), arm((90, 30), (0, 1), (60, 30))):
        assert not study.enough(k, bad)


def invented(points, weeks=30, n=4):
    """Cells that are as far over luck in each epoch as `points` says, with noise from week to week: (place, minutes) -> what `groups` gives."""
    rng, points = np.random.default_rng(0), np.asarray(points, float)
    hit = np.concatenate([n * points[:, [e]] / 50 + rng.normal(0, 1.5, (len(points), weeks)) for e in range(3)], 1)
    made = {}
    for place, part in (("NEW_YORK", slice(0, len(points) // 2)), ("LONDON", slice(len(points) // 2, None))):
        h = hit[part]
        made[place, 60, False] = (np.arange(len(points))[part], moves.Sums(np.full(h.shape, float(n)), h, np.zeros(h.shape)), np.full(3 * weeks, 20.0), np.zeros(3 * weeks))
    return made, [np.repeat([0, 1, 2], weeks) == e for e in range(3)]


def test_the_ceiling_is_the_best_of_all_cells_in_95_of_100():
    made, on = invented(np.zeros((30, 3)))
    made["LONDON", 60, False] = (*made["LONDON", 60, False][:3], np.where(np.arange(90) % 2, 9.0, -3.0))
    coin, best, worst = np.concatenate([moves.coins(90, 250, s) for s in (909, 909 + 250)], 1), [], []
    for d in range(500):
        low, high = [], []
        for _, s, every, ups in made.values():
            z = [moves.score(moves.Sums(*(v.astype(float) for v in s)), every, ups, e, coin[e][:, [d]])[1][:, 0] for e in on[1:]]
            low, high = [*low, *np.minimum(*z)], [*high, *np.maximum(*z)]
        best.append(max(low))
        worst.append(max(-np.array(high)))
    assert study.ceiling(made, on, 500) == pytest.approx((np.percentile(best, 95), np.percentile(worst, 95)))


def test_the_best_of_the_years_before_are_followed():
    points = np.r_[np.tile([20.0, 20.0, -40.0], (20, 1)), np.tile([-10.0, -10.0, 30.0], (40, 1))]
    made, on = invented(points)
    got = study.carries_on(made, on, 250)
    for name, want in (("2011-2021 -> 2022-2024", 20), ("2011-2021 -> 2025-2026H1", -40), ("2011-2024 -> 2025-2026H1", -40)):
        assert got[name]["points"] == pytest.approx(want, abs=3) and got[name]["by_luck"][0] < 0 < got[name]["by_luck"][1]


def test_the_first_week_with_the_order_book(no_state, monkeypatch):
    bars = pieces(("2012-01-02", "2012-02-20"))
    minutes, ladder = trades(bars)
    begins = pd.Timestamp("2012-01-25", tz="UTC")  # a Wednesday
    at = pd.to_datetime(minutes.bar_start_ns if "bar_start_ns" in minutes else minutes.iloc[:, 0], utc=True) >= begins
    monkeypatch.setattr(book, "load", lambda: (minutes[at.to_numpy()].reset_index(drop=True), ladder[(pd.to_datetime(ladder.bar_start_ns, utc=True) >= begins).to_numpy()].reset_index(drop=True)))
    k = study.prepare(None, bars)
    assert k.book_from == k.t.week[np.flatnonzero(pd.DatetimeIndex(k.t.bars.time) >= begins)[0]] > 0


@pytest.fixture
def few(monkeypatch):
    monkeypatch.setattr(study, "LEAST", 15)
    monkeypatch.setattr(study, "LEAST_WEEKS", 8)


def test_each_name_has_its_own_score(small, few):  # noqa: F811
    _, _, k = small
    k = thirds(k)
    rules, on = study.arms(k), moves.epochs_of(k.t)
    table = study.study(k, 250)[3]
    assert set(table.minutes) == {60, 120} and len(table) > 40
    judged = {i for i, r in enumerate(rules) if all((k.t.epoch[k.t.week[r.row]] == e).sum() >= 15 and len(np.unique(k.t.week[r.row][k.t.epoch[k.t.week[r.row]] == e])) >= 8 for e in (1, 2))}
    assert set(table.number) == judged and len(table) == 2 * len(judged) < 2 * len(rules)
    for r in table.iloc[::9].itertuples():
        a = rule(k, r.trigger, r.filter, r.place)
        assert rules[r.number][:3] == a[:3]
        size, there = k.size[r.minutes], k.known & k.windows[r.place]
        for e, name in enumerate(study.EPOCHS):
            weeks = np.flatnonzero(on[e])
            up = np.sign(size[there & np.isin(k.t.week, weeks)]).mean()
            i = np.isin(k.t.week[a.row], weeks)
            left = np.sign(size[a.row[i]] * a.side[i]) - up * a.side[i]
            if i.sum() < 2:
                continue
            per = np.bincount(k.t.week[a.row[i]], left - left.mean(), len(on[e]))
            n = len(np.unique(k.t.week[a.row[i]]))
            assert table.loc[r.Index, f"z {name}"] == pytest.approx(left.mean() / (np.sqrt((per**2).sum() * n / (n - 1)) / i.sum())), (r, name)


def test_stable_asks_for_all_it_should(small, few, monkeypatch):  # noqa: F811
    _, _, k = small
    k = thirds(k)
    first = k.t.epoch[np.maximum(k.t.week, 0)] == 0
    k = k._replace(fired={n: np.where(first, 0, v).astype(np.int8) if n.startswith(("RANGE_4H", "VALUE")) else v for n, v in k.fired.items()})  # as the order book, not known in the first years
    monkeypatch.setattr(study, "ceiling", lambda *_: (1.0, 1.2))
    monkeypatch.setattr(study, "scores", lambda made, on, coin=None: np.random.default_rng(3).normal(0, 3, (3, sum(len(v[0]) for v in made.values()), 1)))
    out, rules, _, table = study.study(k, 250)
    before = np.array([first[rules[i].row].sum() >= 15 for i in table.number])
    a, b, c = (table[f"z {n}"] for n in study.EPOCHS)
    assert np.array_equal(table.KNOWN_BEFORE, before) and 20 < before.sum() < len(before) - 20
    good, bad = np.minimum(b, c) > 1.0, np.maximum(b, c) < -1.2
    assert np.array_equal(table.STABLE, good & (~before | (a > 0))) and np.array_equal(table.CLEARLY_WORSE, bad & (~before | (a < 0)))
    for hit, left_out in ((good, a <= 0), (bad, a >= 0)):
        assert (hit & before & left_out).any() and (hit & ~before & left_out).any() and (hit & before & ~left_out).any()
    assert (out["stable"], out["clearly_worse"]) == (table.STABLE.sum(), table.CLEARLY_WORSE.sum()) and np.allclose(table.score, np.minimum(b, c))
    assert out["over_luck_in_all_epochs"] == ((b > 0) & (c > 0) & (~before | (a > 0))).sum()


def test_the_four_questions(small, few, monkeypatch):  # noqa: F811
    _, _, k = small
    k = thirds(k)
    asked, answer = [], {}
    def lines(*given):
        asked.append(given)
        last, other = answer["last"], [-1, 3] if answer["last"][0][0] > 0 else [1, 3]
        return [{"points": p, "points_98.75": last[0] if e == 3 else other, "lift_98.75": last[1] if e == 3 else other, "right_98.75": other} for e, p in enumerate(answer["points"])]
    monkeypatch.setattr(study, "lines", lines)
    sure, unsure = [0.1, 2], [-0.1, 2]
    for points, last, yes, adds in (((1, 1, 1, 1), (sure, sure), True, True), ((1, 1, 1, 1), (sure, unsure), True, False), ((1, 1, 1, 1), (unsure, sure), False, False), ((-1, 1, 1, 1), (sure, sure), False, False), ((1, -1, 1, 1), (sure, sure), False, False), ((1, 1, -1, 1), (sure, sure), False, False)):
        answer |= dict(points=points, last=last)
        main = study.study(k, 250)[0]["main"]
        assert len(main) == 4 and all(v["YES"] is yes and v["ADDS"] is adds for v in main.values()), points
    alone = study.alone(k)
    for (_, a, w, base, every, draws, percent), want in zip(asked, [("ANY", f, "ALL_THREE", w) for f in ("TREND", "ANY_FILTER") for w in (60, 120)]):
        assert (*a[:3], w) == want and percent == 98.75 and draws == 4000
        assert np.array_equal(base, study.sums(k, alone["ALL_THREE", want[1]], w)) and np.array_equal(every, study.usual(k, "ALL_THREE", w))


@pytest.mark.parametrize("who, adds", [("TREND", False), ("ANY", True)])
def test_a_trigger_gets_no_praise_for_what_the_trend_does(small, few, who, adds):  # noqa: F811
    """Gold follows the trend on every bar, or only after a trigger. Both make the two right more than luck, and only the second is the work of the trigger."""
    _, _, k = small
    k = thirds(k)
    side, rng = k.filters["TREND"] if who == "TREND" else k.fired["ANY"], np.random.default_rng(8)
    way = np.where(rng.random(len(side)) < 0.8, 1, -1) * side
    k = k._replace(size={w: np.where(side != 0, np.abs(v) * way, v) for w, v in k.size.items()})
    main = study.study(k, 250)[0]["main"]
    assert all(v["YES"] for v in main.values()) and [main[f"ANY WITH TREND ALL_THREE {w}"]["ADDS"] for w in (60, 120)] == [adds, adds]


def test_better_than_the_filter_is_stable_with_a_sure_lift():
    names = dict(trigger="ANY", filter=["TREND", "NOTE", "NONE"], place="LONDON", minutes=60)
    table = pd.DataFrame(names | dict(STABLE=[True, True, False]))
    cells = pd.concat([pd.DataFrame(names | dict(epoch=e, lift=v, lift_95=[[v - 1, 9], [v - 3, 9], [v - 1, 9]])) for e, v in (("2022-2024", -5.0), (study.TOGETHER, 2.0))]).iloc[::-1]
    got = study.better_than_filter(table, cells)
    assert got.BETTER_THAN_FILTER.tolist() == [True, False, False] and got.lift.tolist() == [2, 2, 2] and got.lift_low.tolist() == [1, -1, 1]


def test_the_written_tables_hold_each_cell_against_its_own_filter(small):  # noqa: F811
    _, _, k = small
    k = thirds(k)
    rules = [rule(k, "RANGE_4H", "TREND", "LONDON"), rule(k, "ANY", "QUIET_NOW", "ASIA"), rule(k, "BURST", "NONE", "NEW_YORK")]
    cells, plain = study.every_cell(k, rules)
    alone = study.alone(k)
    assert len(cells) == 3 * 2 * 4 and (plain.trigger == "NO_TRIGGER").all() and np.allclose(plain.lift.dropna(), 0)
    for n, (a, w) in enumerate((a, w) for a in rules for w in (60, 120)):
        want = study.lines(k, a, w, study.sums(k, alone[a.place, a.filter], w), study.usual(k, a.place, w))
        for got, line in zip(cells.iloc[4 * n : 4 * n + 4].to_dict("records"), want):
            assert all(got[x] == line[x] for x in ("trigger", "filter", "place", "minutes", "epoch", "signals")) and all(got[x] == pytest.approx(line[x], nan_ok=True) for x in ("right", "points", "lift", "points_alone", "large_2_usual")) and got["lift_95"] == line["lift_95"]


# The sorter


def test_the_fields_are_turned_with_the_trigger(small):  # noqa: F811
    _, _, k = small
    row = np.flatnonzero(k.known & (k.fired["ANY"] != 0))
    side, f, b = k.fired["ANY"][row], k.s.fields.iloc[row], k.t.bars.iloc[row]
    x = study.oriented(k, row, side)
    up = side > 0
    assert up.sum() > 50 and (~up).sum() > 50
    for name, turned in (("gold_15m", -f.gold_15m), ("note_15m", -f.note_15m), ("rsi_m15", 1 - f.rsi_m15), ("range_1h", f.range_1h)):
        np.testing.assert_allclose(x[name], np.where(up, f[name], turned), rtol=1e-5, atol=1e-6, err_msg=name)
    np.testing.assert_allclose(x.body, (b.close - b.open) * side / k.t.atr[row], rtol=1e-5)
    assert np.array_equal(x.agrees_TREND, k.filters["TREND"][row] * side) and np.array_equal(x.fired_BURST, k.fired["BURST"][row] == side)
    assert (x.agrees_TREND < 0).any() and "fired_ANY" not in x and not study.oriented(k, row, -side).fired_BURST[k.fired["BURST"][row] == side].any()  # one that goes off the other way is not told as one that agrees


class Ranks:
    """In the place of the trees: remembers what it learned on, and is surest of the longest bars."""
    seen = []

    def __init__(self, **_):
        pass

    def fit(self, x, y):
        Ranks.seen.append([x, np.asarray(y)])
        return self

    def predict_proba(self, x):
        Ranks.seen[-1].append(x)
        return np.stack([1 - x.length, x.length], 1)


@pytest.mark.parametrize("kind, sorts", [("SORTED", True), ("FLAT", False), ("ONCE", False)])
def test_the_sorter_learns_on_the_years_before(small, monkeypatch, kind, sorts):  # noqa: F811
    """The long breaks go on in both epochs, every break does, or the long ones do in one epoch and the short ones in the other. Only the first is sorting."""
    import lightgbm

    _, _, k = small
    k = thirds(k)
    monkeypatch.setattr(lightgbm, "LGBMClassifier", Ranks)
    monkeypatch.setattr(Ranks, "seen", [])
    row = np.flatnonzero(k.known & (k.fired["ANY"] != 0))
    side, week = k.fired["ANY"][row], k.t.week[row]
    epoch, length = k.t.epoch[week], study.oriented(k, row, side).length.to_numpy()
    long = length > np.median(length)
    goes_on = dict(SORTED=long, FLAT=long | True, ONCE=np.where(epoch == 1, long, ~long))[kind] | (np.arange(len(row)) % 5 == 0)
    size = {w: v.copy() for w, v in k.size.items()}
    for v in size.values():
        v[row] = np.where(epoch == 0, v[row], np.abs(v[row]) * side * np.where(goes_on, 1, -1))
    k = k._replace(size=size)
    out, x = study.sorter(k), study.oriented(k, row, side)
    for n, (w, e) in enumerate((w, e) for w in (60, 120) for e in (1, 2)):
        got, told = size[w][row] * side, out[f"{w} {study.EPOCHS[e]}"]
        learn, tries = (epoch < e) & (got != 0), (epoch == e) & k.windows["ALL_THREE"][row]
        assert Ranks.seen[n][0].equals(x[learn]) and np.array_equal(Ranks.seen[n][1], got[learn] > 0) and Ranks.seen[n][2].equals(x[tries])
        assert (told["learned"], told["signals"]) == (learn.sum(), tries.sum()) and 30 < tries.sum() < (epoch == e).sum()
        every = size[w][k.known & k.windows["ALL_THREE"] & np.isin(k.t.week, np.flatnonzero(k.t.epoch == e))]
        p, right = x.length[tries].to_numpy(), got[tries] > 0
        luck = np.where(side[tries] > 0, np.mean(every > 0), np.mean(every < 0))
        for name, part in (("ALL", p > -1), ("SUREST_FIFTH", p >= np.quantile(p, 0.8)), ("SUREST_HALF", p >= np.median(p)), ("LEAST_SURE_FIFTH", p <= np.quantile(p, 0.2))):
            assert told[name]["signals"] == part.sum() and told[name]["right"] == pytest.approx(100 * right[part].mean(), abs=0.01) and told[name]["points"] == pytest.approx(100 * (right[part].mean() - luck[part].mean()), abs=0.01), name
    for w in (60, 120):
        points, weeks, gaps = [], [], []
        for e in (1, 2):
            tries = np.flatnonzero((epoch == e) & k.windows["ALL_THREE"][row])
            every, tries = tries, tries[x.length[tries] >= np.quantile(x.length[tries], 0.8)]
            up = np.sign(size[w][k.known & k.windows["ALL_THREE"] & np.isin(k.t.week, np.flatnonzero(k.t.epoch == e))]).mean()
            points, weeks = [*points, *50 * (np.sign(size[w][row[tries]] * side[tries]) - side[tries] * up)], [*weeks, *week[tries]]
            gaps.append((len(tries), np.mean(points[-len(tries) :]) - np.mean(50 * (np.sign(size[w][row[every]] * side[every]) - side[every] * up))))
        both = out[f"{w} {study.TOGETHER}"]
        assert both["points_97_5"] == moves.interval_of_mean(np.array(points), np.array(weeks), 97.5) and both["points"] == pytest.approx(np.mean(points), abs=0.01) and both["SORTS"] is sorts
        assert both["over_all_each"] == pytest.approx([g for _, g in gaps], abs=0.01) and both["over_all"] == pytest.approx(np.average([g for _, g in gaps], weights=[n for n, _ in gaps]), abs=0.01)
        assert (kind != "FLAT") or both["points_97_5"][0] > 0  # every break goes on, so the surest do as well, and still nothing is sorted


@pytest.mark.parametrize("first, second, sorts", [(30, 30, True), (60, -5, False), (1, 1, False), (30, 0, False)])
def test_sorting_has_to_be_seen_in_both_epochs_and_be_sure(first, second, sorts):
    """The surest breaks are so many points better than the rest in each epoch. Much in one and a little less than nothing in the other is no sorting, and neither is a little in both."""
    weeks, rng = 90, np.random.default_rng(0)
    t = SimpleNamespace(epoch=np.repeat([0, 1, 2], 30), names=study.EPOCHS)
    week = np.repeat(np.arange(30, weeks), 10)
    sure = np.tile(np.arange(10) < 2, weeks - 30)
    points = rng.normal(0, 20, len(week)) + np.where(sure, np.where(week < 60, first, second), 0)
    each = [points[sure & on].mean() - points[on].mean() for on in (week < 60, week >= 60)]
    got = study.better_than_all(t, points, week, sure)
    assert got["SORTS"] is sorts and got["over_all_each"] == pytest.approx(each, abs=0.01) and got["over_all"] == pytest.approx(np.mean(each), abs=0.01)
    assert (got["over_all_97_5"][0] > 0) == (first >= 30) and (min(each) > 0 or second < 1)


# The run


def test_the_power_is_what_scrambled_weeks_say():
    """How far gold over luck wanders when the weeks are turned at random is the uncertainty. At the told edge both epochs are over the ceiling in 50 or 80 of 100."""
    made, on = invented(np.zeros((6, 3)))
    made["LONDON", 60, False][1].hit[:, 60:] *= 2  # the last epoch is less sure there
    k = SimpleNamespace(t=SimpleNamespace(epoch=np.repeat([0, 1, 2], 30), names=study.EPOCHS))
    made["LONDON", 60, False][1].n[:, :30] = 9.0
    got, n = study.power(k, made, 2.0), 0
    for (place, w, _), (_, s, every, ups) in made.items():
        unsure = [moves.score(s, every, ups, e, moves.coins(90, 4000, 1)[e])[0].std(1) for e in on[1:]]
        for i in range(3):
            line = got.iloc[n]
            n += 1
            assert (line.place, line.minutes, line.a_week) == (place, w, 4)
            for told, share in ((line.half, 0.5), (line.eight_of_ten, 0.8)):
                edge = np.arange(0, 40, 0.01)
                assert told == pytest.approx(edge[(norm.sf(2 - edge / unsure[0][i]) * norm.sf(2 - edge / unsure[1][i]) >= share).argmax()], rel=0.1)


def test_power_of_the_main_questions(small):  # noqa: F811
    """How far the points of both epochs together wander when weeks are turned, drawn once more."""
    _, _, k = small
    k = thirds(k)
    a, rng, points = rule(k, "ANY", "TREND", "ALL_THREE"), np.random.default_rng(2), []
    epoch, every = k.t.epoch[np.maximum(k.t.week, 0)], k.known & k.windows["ALL_THREE"]
    for _ in range(1500):
        way = np.sign(k.size[60]) * rng.choice((-1, 1), len(k.t.epoch))[np.maximum(k.t.week, 0)]
        mean = np.array([way[every & (epoch == e)].mean() for e in range(3)])
        i = epoch[a.row] > 0
        points.append(50 * np.mean((way[a.row] * a.side - mean[epoch[a.row]] * a.side)[i]))
    got = study.power_of_main(k, study.arms(k))["ANY WITH TREND ALL_THREE 60"]
    assert got["unsure"] == pytest.approx(np.std(points), rel=0.08) and got["half"] == pytest.approx(2.498 * got["unsure"], abs=0.1) and got["eight_of_ten"] == pytest.approx(3.339 * got["unsure"], abs=0.1)


def test_an_edge_that_is_never_enough_is_told_as_such():
    made, _ = invented(np.zeros((6, 3)), weeks=8, n=1)
    k = SimpleNamespace(t=SimpleNamespace(epoch=np.repeat([0, 1, 2], 8), names=study.EPOCHS))
    got = study.power(k, made, 9.0)
    assert np.isinf(got.eight_of_ten).any() and (got.eight_of_ten >= got.half).all() and got.half.min() > 5


@pytest.fixture
def run(small, few, monkeypatch):  # noqa: F811
    """The program itself, on the invented market and without the trees."""
    import lightgbm

    asked, every = [], study.arms
    monkeypatch.setattr(lightgbm, "LGBMClassifier", Ranks)
    monkeypatch.setattr(study, "arms", lambda k: [a for a in every(k) if a.trigger in ("ANY", "RANGE_4H")])  # enough for a run
    monkeypatch.setattr(study, "prepare", lambda seed=None: asked.append(seed) or thirds(small[2]))
    def go(*words):
        monkeypatch.setattr("sys.argv", ["expansion_v1", *map(str, words)])
        study.main()
        return asked
    return go


def test_a_rehearsal_tells_no_direction(run, capsys):
    assert run("--rehearse") == [None]
    told = capsys.readouterr().out
    found = next(line for line in told.splitlines() if line.startswith("{"))
    assert set(json.loads(found)) == {"cells", "judged", "ceiling", "ceiling_worse"} and "half" in told
    assert not any(word in told for word in ("right", "points", "stable", "main", "mean_move"))


def test_each_coin_has_its_own_number(run, capsys):
    assert run("--coins", 2, "--first", 3) == [3, 4] and [line.split()[0] for line in capsys.readouterr().out.splitlines()] == ["3", "4", "coins"]


def test_the_one_run_writes_all_it_should(run, tmp_path):
    run("--out", tmp_path / "new")
    result, tables = json.loads((tmp_path / "new/RESULT.json").read_text()), {n: pd.read_csv(tmp_path / f"new/{n}.csv") for n in ("SCORES", "CELLS", "FILTERS_ALONE")}
    assert len(result["found"]["main"]) == 4 and set(result["sorter"]) == {f"{w} {e}" for w in (60, 120) for e in (*study.EPOCHS[1:], study.TOGETHER)}
    assert len(tables["CELLS"]) == 4 * result["found"]["cells"] and len(tables["SCORES"]) == result["found"]["judged"] and tables["FILTERS_ALONE"].place.eq("WHOLE_DAY").any()
    with pytest.raises(FileExistsError):
        run("--out", tmp_path / "new")
