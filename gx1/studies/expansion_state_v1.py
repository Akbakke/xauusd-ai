"""What sets off an expansion, and does the trend agree? The triggers and the filters at the close of each M5 bar. The measuring is in gx1.studies.expansion_v1.

A trigger says up, down or nothing, and only on the bar where it goes off. Everything here is known when that bar closes. Nothing looks at what came after.
One limit is the same in all years, as in step 1: what a quiet hour is (QUIET_NOW). It is about how much gold moves and not which way.

ASIA            closes outside the high or low from 18:00 to 02:00 in New York, locked at 02:00
YESTERDAY       closes outside the high or low of the last whole trading day
RANGE_4H, _12H  closes outside the high or low of the 4 or 12 hours before this bar
VALUE           two closes in a row outside yesterday's value area, after one inside
LVN             goes through a valley in the volume of the last five days in at most 15 minutes
EVENT_5, _10    closes outside the high or low of the first 5 or 10 minutes after a release, at most an hour after it
BURST           a hard bar while the range expands, with no level at all
HARD            the bar has a body of at least half its length and 0.15 H1 ATR the same way, and more volume than usual at that time of day
EXPANDING       the last 15 minutes ranged at least 1.5 times the mean of the twelve 15 minutes before, and the last hour ranged more than the hour before it
"""

import numba
import numpy as np
import pandas as pd

from gx1.data import outside
from gx1.features import new_york
from gx1.studies import big_moves_book_state_v1 as book
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import us10y_lead_v1 as lead

MINUTE, TICK, HOUR = 60 * 10**9, book.TICK, 12
ASIA_FROM, ASIA_TO, ASIA_BARS = 60, 540, 72  # minutes into the trading day, which begins 17:00 in New York, and bars of 96
BODY, LONG, LOUD = 0.5, 0.15, 0.0  # share of the bar, H1 ATR, standard deviations of volume
WIDER, CROSSED = 1.5, 3  # times the usual 15 minutes, and bars a break may take
ROW, VALLEY, LEAST_ROWS = 0.1, 0.5, 2  # of the mean H1 ATR of 20 days, of the lower hill beside it, and rows
QUIET_NIGHT, NIGHTS = 1 / 3, 60
EVENT_ENDS = 60
RANGES = {"RANGE_4H": 48, "RANGE_12H": 144}
ORDERED = ("ASIA_HARD", "YESTERDAY_EXPANDING", "RANGE_4H_EXPANDING", "RANGE_12H_EXPANDING", "VALUE", "LVN", "EVENT_5", "EVENT_10")  # as the order asks for them
FAMILIES = {"ASIA_HARD": "ASIA", "YESTERDAY_EXPANDING": "YESTERDAY", "RANGE_4H_EXPANDING": "RANGE", "RANGE_12H_EXPANDING": "RANGE", "VALUE": "VALUE", "LVN": "LVN", "EVENT_5": "EVENT", "EVENT_10": "EVENT"}


@numba.njit
def fresh(side, wait):
    """Keep a break only when the same trigger has been silent that way for `wait` bars. A run of new highs is one break."""
    out, last = np.zeros(len(side), np.int8), np.full(2, -(10**9))
    for i in range(len(side)):
        if side[i] != 0:
            k = 0 if side[i] > 0 else 1
            if i - last[k] > wait:
                out[i] = side[i]
            last[k] = i
    return out


def both(up, down):
    return np.asarray(up, bool).astype(np.int8) - np.asarray(down, bool).astype(np.int8)


def before(v, n, how):
    """Highest or lowest of the `n` bars before this one."""
    return getattr(pd.Series(v).rolling(n), how)().shift().to_numpy()


def crosses(t, close, top, floor):
    """Closes outside now, and was inside at one of the last three closes. All four are of the same trading day."""
    same_day = np.r_[np.zeros(CROSSED, bool), t.day[CROSSED:] == t.day[:-CROSSED]]
    with np.errstate(invalid="ignore"):
        return both(same_day & (close > top) & (before(close, CROSSED, "min") <= top), same_day & (close < floor) & (before(close, CROSSED, "max") >= floor))


def asia(t):
    """High, low and range of tonight's session on every bar from 02:00 in New York on. Empty before that, and when a quarter of the session is missing."""
    b, on = t.bars, (t.into > ASIA_FROM) & (t.into <= ASIA_TO)
    g = pd.DataFrame(dict(high=b.high.to_numpy(float), low=b.low.to_numpy(float)))[on].groupby(t.day[on]).agg(high=("high", "max"), low=("low", "min"), n=("high", "size"))
    g = g.where(g.n >= ASIA_BARS).reindex(range(t.day[-1] + 1))
    after = t.into > ASIA_TO
    return tuple(np.where(after, g[k].to_numpy()[t.day], np.nan) for k in ("high", "low")), g


def quiet_night(t, g):
    """Tonight's range, in the mean H1 ATR of 20 days, is in the lowest third of the last 60 nights before it. Known from 02:00 on."""
    usual = slow(t)
    at_end = pd.Series(np.where(t.into <= ASIA_TO, usual, np.nan)).groupby(t.day).last().reindex(g.index)
    size = (g.high - g.low) / at_end
    limit = size.shift().rolling(NIGHTS, min_periods=NIGHTS // 2).quantile(QUIET_NIGHT)
    return (size <= limit).to_numpy()[t.day] & (t.into > ASIA_TO)


def slow(t):
    close = t.bars.close.to_numpy(float)
    return pd.Series(t.atr / close).rolling(lead.MONTH, min_periods=book.DAY).mean().to_numpy() * close


# The volume at each price


@numba.njit
def _spread(out, low, high, volume, base):
    for i in range(len(low)):
        each = volume[i] * 1000 // (high[i] - low[i] + 1)
        for p in range(low[i] - base, high[i] - base + 1):
            out[p] += each


def spot_days(t):
    """Tick volume of each trading day per tenth of a dollar. Each M5 bar is spread evenly from its low to its high. Lowest price and volumes, and the bars there are."""
    low, high = (np.round(t.bars[k].to_numpy(float) / TICK).astype(np.int64) for k in ("low", "high"))
    volume, edge, out = t.bars.volume.to_numpy(np.int64), np.flatnonzero(np.r_[True, np.diff(t.day) != 0, True]), []
    for a, b in zip(edge[:-1], edge[1:]):
        base = low[a:b].min()
        v = np.zeros(high[a:b].max() - base + 1, np.int64)
        _spread(v, low[a:b], high[a:b], volume[a:b], base)
        out.append((int(base), v, int(b - a)))
    return out


def futures_days(t, ladder, move):
    """The same of the contracts that were traded, on the scale without steps between contracts."""
    bar = book.bar_of(t, ladder.bar_start_ns)
    keep = bar < len(t.clock)
    bar, rows = bar[keep], ladder[keep]
    tick = rows.price_tick.to_numpy(np.int64) + pd.Series(rows.contract_index.to_numpy()).map(move).fillna(0).to_numpy(np.int64)
    volume, day, out = rows[["buy", "sell", "unknown"]].to_numpy(np.int64).sum(1), t.day[bar], [None] * (t.day[-1] + 1)
    order = np.argsort(day, kind="stable")
    tick, volume, day, bar = tick[order], volume[order], day[order], bar[order]
    edge = np.flatnonzero(np.r_[True, np.diff(day) != 0, True])
    for a, b in zip(edge[:-1], edge[1:]):
        base = int(tick[a:b].min())
        out[day[a]] = (base, np.bincount(tick[a:b] - base, volume[a:b]).astype(np.int64), len(np.unique(bar[a:b])))
    return out


def added(days):
    base = min(d[0] for d in days)
    out = np.zeros(max(d[0] + len(d[1]) for d in days) - base, np.int64)
    for a, v, _ in days:
        out[a - base : a - base + len(v)] += v
    return base, out


def value(base, v, width):
    """Top and floor of the rows that hold 70 percent, as in the book study."""
    total, half = v.sum(), max(round((width - 1) / 2), 0)  # a row has an odd number of ticks
    _, high, low = book._area(v, 0, len(v) - 1, half, total, float(np.arange(len(v)) @ v) / total)
    return base + high, base + low


def valleys(base, v, width):
    """Floor and top of each valley: rows, smoothed over three, with at most half the volume of the lower of the two hills beside them. The thin ends of the profile have no hill on one side."""
    n = len(v) // width + 1
    rows = np.bincount(np.arange(len(v)) // width, v, n).astype(float)
    smooth = np.convolve(np.r_[rows[0], rows, rows[-1]], np.ones(3) / 3, "valid")
    hill = np.minimum(np.maximum.accumulate(smooth), np.maximum.accumulate(smooth[::-1])[::-1])
    low = np.r_[False, smooth <= VALLEY * hill, False]
    begin, end = np.flatnonzero(~low[:-1] & low[1:]), np.flatnonzero(low[:-1] & ~low[1:])
    ok = end - begin >= LEAST_ROWS
    return [(base + a * width, base + b * width) for a, b in zip(begin[ok], end[ok])]


def day_levels(t, days):
    """For each trading day, from whole days before it: top and floor of yesterday's value area, and the valleys of the last five days."""
    first = np.flatnonzero(np.r_[True, np.diff(t.day) != 0])
    usual, whole, edges, holes = slow(t)[first] / TICK, [], np.full((len(days), 2), np.nan), []
    for d in range(len(days)):
        here = []
        if np.isfinite(usual[d]):
            if whole:
                edges[d] = value(*added([whole[-1]]), ROW * usual[d])
            if len(whole) >= 5:
                here = valleys(*added(whole[-5:]), max(int(round(ROW * usual[d])), 1))
        holes.append(np.array(here, float).reshape(-1, 2))
        if days[d] is not None and days[d][2] >= new_york.LEAST_BARS:
            whole.append(days[d])
    return edges, holes


@numba.njit
def _through(close, day, start, floor, top, longest):
    out = np.zeros(len(close), np.int8)
    for i in range(longest, len(close)):
        d = day[i]
        if day[i - longest] != d:
            continue
        for k in range(start[d], start[d + 1]):
            if close[i] > top[k] and close[i - 1] <= top[k]:
                for j in range(1, longest + 1):
                    if close[i - j] < floor[k]:
                        out[i] = 1
            elif close[i] < floor[k] and close[i - 1] >= floor[k]:
                for j in range(1, longest + 1):
                    if close[i - j] > top[k]:
                        out[i] = -1
    return out


def volume_triggers(t, close, days):
    """VALUE and LVN with prices in ticks."""
    edges, holes = day_levels(t, days)
    top, floor = edges[t.day, 0], edges[t.day, 1]
    one, two = (np.r_[np.full(k, np.nan), close[:-k]] for k in (1, 2))
    same_day = np.r_[np.zeros(2, bool), t.day[2:] == t.day[:-2]]
    with np.errstate(invalid="ignore"):
        out = both(same_day & (close > top) & (one > top) & (two <= top), same_day & (close < floor) & (one < floor) & (two >= floor))
    flat, start = np.concatenate(holes), np.r_[0, np.cumsum([len(h) for h in holes])]
    return dict(VALUE=out, LVN=_through(close, t.day, start, flat[:, 0], flat[:, 1], CROSSED)), (edges, holes)


# The triggers


def strength(t, volz):
    """Hard bars with their way, and where the range expands."""
    b, atr = t.bars, t.atr
    body, length = (b.close - b.open).to_numpy(float), (b.high - b.low).to_numpy(float)
    def span(n):
        return (b.high.rolling(n).max() - b.low.rolling(n).min())
    with np.errstate(invalid="ignore"):
        hard = np.sign(body) * ((np.abs(body) >= BODY * length) & (np.abs(body) >= LONG * atr) & (volz > LOUD))
        usual = sum(span(3).shift(3 * k) for k in range(1, 13)) / 12
        expanding = ((span(3) >= WIDER * usual) & (span(HOUR) > span(HOUR).shift(HOUR))).to_numpy()
    return hard.astype(np.int8), expanding


def after_release(t, releases, first):
    """Breaks of the high or low of the first minutes after each release, the first one each way, at most an hour after it."""
    out, ends = np.zeros(len(t.clock), np.int8), t.clock + lead.FIVE
    high, low, close = (t.bars[k].to_numpy(float) for k in ("high", "low", "close"))
    for r in np.unique(pd.DatetimeIndex(releases).as_unit("ns").asi8):
        a, b, c = np.searchsorted(ends, (r, r + first * MINUTE, r + EVENT_ENDS * MINUTE), side="right")
        if b - a == first // 5 and c > b and t.day[c - 1] == t.day[a]:
            top, floor = high[a:b].max(), low[a:b].min()
            for way, on in ((1, close[b:c] > top), (-1, close[b:c] < floor)):
                if on.any():
                    out[b + on.argmax()] = way
    return out


def triggers(t, x, releases, futures=None):
    """Every trigger by name: +1, -1 or 0 on each bar. `futures` is (closes in ticks, volume per day) of the order book."""
    b, close = t.bars, t.bars.close.to_numpy(float)
    hard, expanding = strength(t, x.volz_tod.to_numpy(float))
    (top, floor), night = asia(t)
    raw = dict(ASIA=crosses(t, close, top, floor), YESTERDAY=crosses(t, close, *new_york.yesterday(b)))
    with np.errstate(invalid="ignore"):
        raw |= {k: both(close > before(b.high, n, "max"), close < before(b.low, n, "min")) for k, n in RANGES.items()}
    made, kept = volume_triggers(t, close / TICK, spot_days(t))
    raw |= made | dict(BURST=hard * expanding)
    raw["ASIA_HARD"] = np.where(raw["ASIA"] == hard, raw["ASIA"], 0)
    raw |= {f"{k}_EXPANDING": raw[k] * expanding for k in ("YESTERDAY", *RANGES)}
    if futures is not None:
        raw |= {f"{k}_FUTURES": v for k, v in volume_triggers(t, *futures)[0].items()}
    out = {k: fresh(np.asarray(v, np.int8), HOUR) for k, v in raw.items()}
    out |= {f"EVENT_{n}": after_release(t, releases, n) for n in (5, 10)}
    up, down = (np.stack([np.stack([out[k] == way for k in ORDERED if FAMILIES[k] == f]).any(0) for f in dict.fromkeys(FAMILIES.values())]) for way in (1, -1))
    out["ANY"] = np.where(up.any(0) & down.any(0), 0, both(up.any(0), down.any(0)))
    def lately(v):
        return pd.DataFrame(v.T).rolling(CROSSED, min_periods=1).max().to_numpy().sum(1) >= 2
    two = both(up.any(0) & lately(up), down.any(0) & lately(down))
    out["TWO_OR_MORE"] = np.where(out["ANY"] == 0, 0, two)
    return {k: np.asarray(v, np.int8) for k, v in out.items()}, night, kept


# The filters and the windows


def agree(a, b):
    return np.where(a == b, a, 0).astype(np.int8)


def filters(t, s, night):
    """Up, down or nothing on every bar. NOW is the quiet hour in Asia exactly as step 1 found it, and NIGHT is a quiet session behind us."""
    f, c = s.sides, s.context
    trend = f["EMAS_SIDE"]
    one = np.where(quiet_night(t, night), trend, 0).astype(np.int8)
    two = np.where(c["LEVELS_2_OR_MORE"], agree(f["RSI_M15"], trend), 0).astype(np.int8)
    three = agree(f["NOTE_5M"], f["GOLD_4H"])
    some = np.sign(one.astype(int) + two + three).astype(np.int8)
    return dict(TREND=trend, NOTE=f["NOTE_15M"], QUIET_NIGHT=one, LEVELS_RSI=two, NOTE_GOLD_4H=three, ANY_FILTER=some, QUIET_NOW=np.where(c["M5_BARS_1H_LOW"] & s.time["ASIA"], trend, 0).astype(np.int8))


def windows(t, releases):
    """By the close of the bar. NEW_YORK and LONDON share no time. A release can lie in NEW_YORK as well."""
    since = lead.since_release(t, releases)
    new_york_, london = (t.ny >= 450) & (t.ny <= 630), (t.london >= 480) & (t.ny < 450)
    release = (since >= 5) & (since <= 15)
    return dict(NEW_YORK=new_york_, LONDON=london, RELEASE=release, ALL_THREE=new_york_ | london | release, RELEASE_HOUR=(since >= 5) & (since <= EVENT_ENDS), ASIA=(t.ny % 1440 >= 1080) | ((t.london % 1440 < 420) & (t.ny % 1440 < 720)))


def read(t, usable, notes=None, plans=None, releases=None, futures=None):
    s = state.read(t, usable, notes, plans, releases)
    comes = outside.events() if releases is None else releases
    fired, night, levels = triggers(t, s.fields, comes.release_utc, futures)
    return s, fired, filters(t, s, night), windows(t, comes.release_utc), levels