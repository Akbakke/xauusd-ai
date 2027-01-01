"""How large, and of what shape, are the moves in gold after US releases and at the openings of the day? Size only: no direction told ahead, no trades, no costs.

Part 1 of `phase_1c_v1`.

START    T, a clock time in New York. P0 is the open of the M5 bar that begins at T. The H1 ATR is that of the last hour that had closed at T. All is in that ATR
WINDOW   T to T + 15, 60 or 120 minutes. A start counts only when all three are whole, so every row of a table is about the same days
TOTAL    high minus low. DOMINANT: the longer of the two ways from P0. OPPOSITE: the shorter. NET: how far from P0 the window ends, either way
WHIPSAW  more than 0.5 both ways from P0
KEPT     of DOMINANT, how much is left at the end. 1 is all of it, 0 is back at P0, under 0 is the other side. TURNED: under 0. HELD: NET over DOMINANT, without the sign
AFTER5   the same from the price 5 minutes after T until T + 60. KICK: how far P0 to that price is. BACK: later than that, the price is on the other side of P0

USUAL    what a release is held against: the same clock time on days with no release from an hour before to two hours after. An opening is held against ordinary
         hours: every full and half hour with no opening and no release in that span. Larger bars alone give more WHIPSAW too, so only the coin says something of the shape
COIN     the same windows, each M5 bar as large as it was, where a coin says whether it went up or down. What is left is what the size of the bars gives by itself
TOLD     the middle and the upper quarter of each size, and how many are over 1.5 and 2.0. Against USUAL: middle over middle for a size, middle minus middle for KEPT and HELD, and percent minus
         percent for the rest. Against the coin all are differences. LOW and HIGH are always the interval of that gap
QUIET    a check: openings on days that are no Thursday (jobless claims) and not among the first five weekdays of a month (ISM), which the calendar does not hold

An uncertainty takes a week as one observation. For the share of releases that did something, each release is one, since few cases make the weekly way too sure.
A verdict is CLEAR when its 95 percent interval is on the same side in 2022-2024 and in 2025-June 2026. None is given for fewer than 10 cases.
Which way is DOMINANT is known only when the window is over, so nothing here says which way gold will go.
"""

import numba
import numpy as np
import pandas as pd

from gx1.data import need
from gx1.features import new_york
from gx1.gbdt import data

ZONE, LONDON = new_york.ZONE, "Europe/London"
EPOCHS, TOGETHER = ("2011-2021", "2022-2024", "2025-2026H1"), "2022-2026H1"
WINDOWS, BARS, WHOLE = (15, 60, 120), 24, 22  # minutes, bars of the longest, and the fewest of them that must be there
HALF, LARGE = 0.5, (1.5, 2.0)  # H1 ATR
BEFORE, AFTER = 60, 120  # minutes round a start with no release or opening
DRAWS, COINS, PERCENT, LEAST = 2000, 300, 95.0, 10
OPENINGS = {"LONDON_OPEN": "03:00", "COMEX_0800": "08:00", "COMEX_0820": "08:20", "US_EQUITIES": "09:30", "PM_FIX": "10:00", "LONDON_CLOSE": "11:00"}
BY_LONDON = {"LONDON_OPEN_BY_LONDON": "08:00", "PM_FIX_BY_LONDON": "15:00", "LONDON_CLOSE_BY_LONDON": "16:00"}  # differ from the above three to four weeks a year
QUIET = ("COMEX_0800", "COMEX_0820", "US_EQUITIES", "PM_FIX")  # openings with numbers outside the calendar in their window
MORE = ("total_15", "total_120", "dominant_60", "opposite_60", "held_60", "total_60_over_1.5", "total_60_over_2")  # also held against the usual, with no verdict that counts
ORDINARY = {"ORDINARY_ASIA": [f"{h % 24:02}:{m:02}" for h in range(18, 26) for m in (0, 30) if (18, 0) < (h, m) < (25, 30)], "ORDINARY_LONDON": ["04:30", "05:00", "05:30", "06:00"],
            "ORDINARY_AFTERNOON": ["12:30", "13:00", "13:30", "14:00", "14:30", "15:00"]}
RELEASES = tuple(k.upper() for k in ("cpi", "nfp", "fomc", "ppi", "retail", "gdp"))
USUAL = {"CLOCK_0830": "08:30", "CLOCK_1400": "14:00"}
SIZES = ("total", "dominant", "opposite", "net", "kept", "held")
NAMES = (*(f"{n}_{w}" for w in WINDOWS for n in SIZES), *(f"{n}_after5" for n in SIZES), "kick", "back", "beyond")
AT = {n: i for i, n in enumerate(NAMES)}
LAST = len(SIZES) * len(WINDOWS)  # where the numbers of AFTER5 begin


# One window


@numba.njit
def anatomy(bar, there, out):
    """`bar`: open, high, low, close from P0 in H1 ATR. `there`: whether the bar exists. Writes the numbers in NAMES."""
    high, low, last, k = 0.0, 0.0, 0.0, 0
    for i in range(BARS):
        if there[i]:
            high, low, last = max(high, bar[i, 1]), min(low, bar[i, 2]), bar[i, 3]
        if i + 1 == WINDOWS[k] // 5:
            _shape(high, low, last, out, len(SIZES) * k)
            k += 1
    five = bar[1, 0]
    high, low, last = five, five, five
    for i in range(1, 12):
        if there[i]:
            high, low, last = max(high, bar[i, 1]), min(low, bar[i, 2]), bar[i, 3]
    _shape(high - five, low - five, last - five, out, LAST)
    out[LAST + 6] = abs(five)
    out[LAST + 7], out[LAST + 8] = np.nan, np.nan
    if five != 0:
        out[LAST + 7] = 1.0 if (five > 0 and low < 0) or (five < 0 and high > 0) else 0.0
        out[LAST + 8] = 1.0 if last * five < 0 else 0.0


@numba.njit
def _shape(high, low, last, out, at):
    up, down = high, -low
    out[at], out[at + 1], out[at + 2], out[at + 3] = high - low, max(up, down), min(up, down), abs(last)
    out[at + 4], out[at + 5] = np.nan, np.nan
    if max(up, down) > 0:
        out[at + 4] = (last if up >= down else -last) / max(up, down)
        out[at + 5] = abs(last) / max(up, down)


@numba.njit(parallel=True)
def measure(path, there):
    out = np.empty((len(path), len(NAMES)))
    for i in numba.prange(len(path)):
        anatomy(path[i], there[i], out[i])
    return out


@numba.njit(parallel=True)
def turned(path, there, way):
    """The same windows with each bar turned where `way` is -1. A bar begins where the last one ended, the first at P0."""
    out = np.zeros(path.shape)
    for i in numba.prange(len(path)):
        was, now = 0.0, 0.0
        for j in range(path.shape[1]):
            if there[i, j]:
                bar = now + (path[i, j] - was) * way[i, j]
                out[i, j, 0], out[i, j, 1], out[i, j, 2], out[i, j, 3] = bar[0], max(bar[1], bar[2]), min(bar[1], bar[2]), bar[3]
                was, now = path[i, j, 3], bar[3]
    return out


# Which windows


def clock(dates, at, zone=ZONE):
    """UTC times of a wall clock time on each date. None when the clock skips it or shows it twice."""
    local = pd.DatetimeIndex(dates) + pd.Timedelta(f"{at}:00")
    return local.tz_localize(zone, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC").dropna()


def free(times, others, before=BEFORE, after=AFTER):
    """No time in `others` from `before` minutes ahead of the start until the longest window is over."""
    t, o = (pd.DatetimeIndex(x).as_unit("ns").asi8 // (60 * 10**9) for x in (times, others))
    o = np.sort(o)
    return np.searchsorted(o, t - before, "left") == np.searchsorted(o, t + after, "left")


def quiet(times):
    """No Thursday, and not among the first five weekdays of the month."""
    day = pd.DatetimeIndex(times).tz_convert(ZONE).tz_localize(None).normalize()
    return (day.dayofweek != 3) & (np.busday_count((day - pd.to_timedelta(day.day - 1, unit="D")).to_numpy().astype("datetime64[D]"), day.to_numpy().astype("datetime64[D]")) >= 5)


def starts(first, last, events):
    """Every start, with the name of its group. `events` are `release_utc` and `event`."""
    dates = pd.date_range(first, last, freq="D")
    release = pd.DatetimeIndex(events.release_utc)
    opening = pd.DatetimeIndex(np.concatenate([clock(dates, at) for at in OPENINGS.values()] + [clock(dates, at, LONDON) for at in BY_LONDON.values()]), tz="UTC")
    of_day = set(release.tz_convert(ZONE).date)
    parts = []

    def add(name, times):
        parts.append(pd.DataFrame(dict(group=name, time=pd.DatetimeIndex(times))))

    together = events.groupby("release_utc").event.transform("size").to_numpy()
    for name in RELEASES:
        own = events.event.str.upper().to_numpy() == name
        add(name, release[own])
        if (own & (together > 1)).any():
            add(f"{name}_ALONE", release[own & (together == 1)])
    early = release[events.event.to_numpy() != "fomc"]
    add("ANY_0830", early.unique())
    for name, at in USUAL.items():
        t = clock(dates, at)
        add(name, t[free(t, release)])
    for zone, names in ((ZONE, OPENINGS), (LONDON, BY_LONDON)):
        for name, at in names.items():
            t = clock(dates, at, zone)
            t = t[free(t, release)]
            add(name, t)
            if zone == ZONE:
                add(f"{name}_NO_RELEASE_ALL_DAY", t[[d not in of_day for d in t.tz_convert(ZONE).date]])
            if name in QUIET:
                add(f"{name}_QUIET", t[quiet(t)])
    for name, ats in ORDINARY.items():
        t = pd.DatetimeIndex(np.concatenate([clock(dates, at) for at in ats]), tz="UTC").sort_values()
        t = t[free(t, release) & free(t, opening)]
        add(name, t)
        add("ORDINARY", t)
    return pd.concat(parts, ignore_index=True)


def windows(bars, atr, s, from_close=False):
    """The starts that have whole windows, with their paths from P0 in H1 ATR. The bar before must end at T, and its ATR is the last one known there. `from_close`: P0 is where that bar closed."""
    opened = pd.DatetimeIndex(bars.time).as_unit("ns").asi8
    five = 5 * 60 * 10**9
    want = pd.DatetimeIndex(s.time).as_unit("ns").asi8[:, None] + np.arange(BARS) * five
    at = np.minimum(np.searchsorted(opened, want), len(opened) - 1)
    there, row = opened[at] == want, at[:, 0]
    known = np.where(row > 0, atr[row - 1], np.nan)
    before = (row > 0) & (opened[row - 1] == want[:, 0] - five)
    keep = there[:, 0] & there[:, 1] & before & np.isfinite(known) & (known > 0) & (there.sum(1) >= WHOLE)
    for w in WINDOWS:
        keep &= there[:, w // 5 - 1]
    price = np.stack([bars[k].to_numpy(float) for k in ("open", "high", "low", "close")], 1)
    start = price[row[keep] - 1, 3] if from_close else price[row[keep], 0]
    path = (price[at[keep]] - start[:, None, None]) / known[keep][:, None, None]
    path[~there[keep]] = 0.0
    out = s[keep].reset_index(drop=True)
    day = (new_york.local(out.time) + new_york.SEVEN).dt.floor("D")
    out["week"] = (day - pd.to_timedelta(day.dt.dayofweek, unit="D")).to_numpy()
    out["epoch"] = np.select([new_york.local(out.time).dt.year <= 2021, new_york.local(out.time).dt.year <= 2024], [0, 1], 2)
    return out, path, there[keep], ~keep


# What is told of a group


def rates(x, windows=(*WINDOWS, "after5")):
    """The yes and no numbers, in percent. NaN where the question has no answer."""
    def yes(v, asked=None):
        return np.where(np.isfinite(v) if asked is None else asked, 100.0 * np.nan_to_num(v), np.nan)
    out = {}
    for w in windows:
        out[f"whipsaw_{w}"] = yes((x[:, AT[f"opposite_{w}"]] > HALF).astype(float))
        out[f"turned_{w}"] = yes(np.where(np.isfinite(x[:, AT[f"kept_{w}"]]), x[:, AT[f"kept_{w}"]] < 0, np.nan))
        for n in ("total", "dominant", "net"):
            out |= {f"{n}_{w}_over_{y:g}": yes((x[:, AT[f"{n}_{w}"]] > y).astype(float)) for y in LARGE}
    kicked = x[:, AT["kick"]] > HALF
    out |= {"kicked": yes(kicked.astype(float)), "back": yes(x[:, AT["back"]]), "beyond": yes(x[:, AT["beyond"]]), "back_after_kick": yes(x[:, AT["back"]], kicked), "beyond_after_kick": yes(x[:, AT["beyond"]], kicked)}
    return out


MEDIANS = tuple(n for n in NAMES if n not in ("back", "beyond"))


@numba.njit(parallel=True)
def quantiles(value, week, weight, q):
    """Of each draw, the same number as np.percentile gives when every value stands there as many times as its week was drawn. `value` is sorted."""
    out = np.full(len(weight), np.nan)
    for d in numba.prange(len(weight)):
        total = 0
        for i in range(len(value)):
            total += weight[d, week[i]]
        if total == 0:
            continue
        place = (total - 1) * q
        low, part, seen, one = int(np.floor(place)), place - np.floor(place), 0, np.nan
        for i in range(len(value)):
            seen += weight[d, week[i]]
            if np.isnan(one) and seen > low:
                one = value[i]
            if seen > low + 1 or (seen == total and seen > low):
                out[d] = one + part * (value[i] - one)
                break
    return out


def drawn(v, week, weight, q=None):
    """A quantile, or the mean when `q` is None, in each draw of weeks."""
    there = np.isfinite(v)
    v, week = v[there], week[there]
    if not len(v):
        return np.full(len(weight), np.nan)
    if q is None:
        with np.errstate(invalid="ignore"):
            n = np.bincount(week, minlength=weight.shape[1])
            return weight @ np.bincount(week, v, weight.shape[1]) / (weight @ n)
    order = np.argsort(v, kind="stable")
    return quantiles(v[order], week[order], weight, q)


def span(x, percent=PERCENT):
    x = x[np.isfinite(x)]
    return [round(float(v), 4) for v in np.percentile(x, [50 - percent / 2, 50 + percent / 2])] if len(x) else [np.nan, np.nan]


def wilson(share, n):
    """95 percent interval of a share of `n` cases, in percent."""
    z, p = 1.959964, share / 100
    middle, half = (p + z * z / (2 * n)) / (1 + z * z / n), z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (middle - half), 100 * (middle + half)


def apart(one, n, two, m):
    """Interval of the difference between two shares (Newcombe)."""
    (a, b), (c, d) = wilson(one, n), wilson(two, m)
    return [round(float(v), 4) for v in (one - two - np.hypot(one - a, d - two), one - two + np.hypot(b - one, two - c))]


def of_release(name):
    return name.startswith((*RELEASES, "ANY_0830"))


def draws_of(s, where, draws=DRAWS, seed=17):
    """Weeks of an epoch drawn again. The same draw is used for every group, so a group and its yardstick see the same weeks."""
    weeks, k = np.unique(s.week.to_numpy()[where], return_inverse=True)
    full = np.full(len(s), -1)
    full[where] = k
    return full, np.random.default_rng(seed).multinomial(len(weeks), np.full(len(weeks), 1 / len(weeks)), draws)


def epochs(s):
    e = s.epoch.to_numpy()
    return {n: e == i for i, n in enumerate(EPOCHS)} | {TOGETHER: e >= 1}


def groups(s):
    return list(dict.fromkeys(s.group))


def yardstick(name):
    if name in USUAL or name.startswith("ORDINARY"):
        return None
    return "CLOCK_1400" if name.startswith("FOMC") else "CLOCK_0830" if of_release(name) else "ORDINARY"


def numbers(s, x, draws=DRAWS):
    """Each group and epoch: starts, weeks, median and upper quarter of each size, and the shares, with intervals."""
    yes, rows, name = rates(x), [], s.group.to_numpy()
    for epoch, on in epochs(s).items():
        week, many = draws_of(s, on, draws)
        for g in groups(s):
            at = np.flatnonzero(on & (name == g))
            row = dict(group=g, epoch=epoch, starts=len(at), weeks=len(np.unique(week[at])))
            plain = g.startswith("ORDINARY")  # tens of thousands of starts: their own interval is narrow and not told
            for n in MEDIANS if len(at) else ():
                v = x[at, AT[n]]
                row |= {n: np.nanpercentile(v, 50), f"{n}_p75": np.nanpercentile(v, 75), f"{n}_95": [np.nan, np.nan] if plain else span(drawn(v, week[at], many, 0.5))}
            for n, v in yes.items() if len(at) else ():
                cases = int(np.isfinite(v[at]).sum())
                share = float(np.nanmean(v[at])) if cases else np.nan
                row |= {n: share, f"{n}_95": [np.nan, np.nan] if plain or not cases else [round(float(k), 4) for k in wilson(share, cases)] if of_release(g) else span(drawn(v[at], week[at], many))}
            row["kicks"] = int((x[at, AT["kick"]] > HALF).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def asked(name):
    """The questions set before the run for a group: how large against the usual, and the shape against the usual and against the coin."""
    shape, size = ["whipsaw_60", "kept_60"] + (["back_after_kick"] if of_release(name) else []), ["total_60"] + (["total_after5"] if of_release(name) else [])
    return [(n, "USUAL") for n in size] + [(n, to) for to in ("USUAL", "COIN") for n in shape]


def value(x, yes, at, n):
    v = yes[n][at] if n in yes else x[at, AT[n]]
    if not np.isfinite(v).any():
        return np.nan
    return np.nanmean(v) if n in yes else np.nanpercentile(v, 50)


def against_usual(s, x, draws=DRAWS, only=None, questions=None):
    """TIMES for a size, the difference for a shape, with its interval. SIDE is 1 or -1 when the interval is on one side."""
    yes, rows, name = rates(x), [], s.group.to_numpy()
    for epoch, on in epochs(s).items():
        week, weight = draws_of(s, on, draws)
        known = {}  # a yardstick is drawn once for all that are held against it
        for g in only or [g for g in groups(s) if yardstick(g)]:
            for n in questions or dict.fromkeys([q for q, _ in asked(g)] + list(MORE)):
                one, two = (np.flatnonzero(on & (name == k)) for k in (g, yardstick(g)))
                q, v = (None, yes[n]) if n in yes else (0.5, x[:, AT[n]])
                size = n not in yes and n.startswith(("total", "dominant", "opposite", "net"))
                mine, usual = value(x, yes, one, n), value(x, yes, two, n)
                cases, others = (int(np.isfinite(v[k]).sum()) for k in (one, two))
                if n in yes and of_release(g) and cases and others:
                    low, high = apart(mine, cases, usual, others)
                else:
                    if (yardstick(g), n) not in known:
                        known[yardstick(g), n] = drawn(v[two], week[two], weight, q)
                    a, b = drawn(v[one], week[one], weight, q), known[yardstick(g), n]
                    low, high = span(a / b if size else a - b)
                rows.append(dict(group=g, epoch=epoch, question=n, against="USUAL", cases=cases, others=others, value=mine, other=usual, gap=mine / usual if size else mine - usual, low=low, high=high, side=(int(low > size) - int(high < size)) * (min(cases, others) >= LEAST)))
    return rows


def against_coin(s, path, there, x, coins=COINS, seed=23):
    """The same questions against windows where a coin has chosen the way of each bar. The coin's own spread makes the interval, so SIDE asks whether gold is outside what the coin gives."""
    told = ~(s.group.str.startswith("ORDINARY") | s.group.str.endswith(("ALL_DAY", "BY_LONDON", "QUIET"))).to_numpy()  # where the coin is a question, and the plain clocks
    s, path, there, x = s[told], path[told], there[told], x[told]
    rng, name, real = np.random.default_rng(seed), s.group.to_numpy(), rates(x)
    at = {(g, e): np.flatnonzero(on & (name == g)) for e, on in epochs(s).items() for g in groups(s)}
    names = ("whipsaw_60", "kept_60", "back_after_kick", "total_60", "turned_60", "opposite_60", "kept_after5", "kept_120", "whipsaw_120", "held_60")
    got = {k: [] for k in at}
    for _ in range(coins):
        y = measure(turned(path, there, rng.choice((-1.0, 1.0), there.shape)), there)
        yes = rates(y, (60, 120))
        for k, r in at.items():
            got[k].append([value(y, yes, r, n) if len(r) else np.nan for n in names])
    rows = []
    for (g, e), v in got.items():
        v = np.array(v)
        for i, n in enumerate(names):
            here = (real[n] if n in real else x[:, AT[n]])[at[g, e]]
            cases, (low, high) = int(np.isfinite(here).sum()), span(v[:, i])
            mine, coin = value(x, real, at[g, e], n) if cases else np.nan, float(np.nanmean(v[:, i])) if np.isfinite(v[:, i]).any() else np.nan
            rows.append(dict(group=g, epoch=e, question=n, against="COIN", cases=cases, others=cases, value=mine, other=coin, gap=mine - coin, low=mine - high, high=mine - low, side=(int(mine > high) - int(mine < low)) * (cases >= LEAST)))
    return rows


def clear(rows):
    """1 or -1 when both new epochs are on that side, otherwise 0."""
    t = pd.DataFrame(rows)
    both = t[t.epoch.isin(EPOCHS[1:])].groupby(["group", "question", "against"]).side.agg(["min", "max"])
    side = np.where(both["min"] == 1, 1, np.where(both["max"] == -1, -1, 0))
    main = {(g, *q) for g in (*RELEASES, *OPENINGS) for q in asked(g)}
    t["MAIN"] = [k in main for k in zip(t.group, t.question, t.against)]
    return t.merge(both.assign(CLEAR=side)[["CLEAR"]].reset_index(), on=["group", "question", "against"])


def wolf(s, x, tries=300, draws=1000, seed=5):
    """Days with no release called a release: as many as there are CPI days, drawn at random. How often is a verdict on one side in one epoch, and CLEAR?"""
    rng, name, epoch = np.random.default_rng(seed), s.group.to_numpy(), s.epoch.to_numpy()
    plain = np.flatnonzero(name == "CLOCK_0830")
    many = [int(((name == "CPI") & (epoch == e)).sum()) for e in range(3)]
    found, questions = [], ("total_60", "total_after5", "whipsaw_60", "kept_60", "back_after_kick")
    for i in range(tries):
        fake = np.concatenate([rng.choice(plain[epoch[plain] == e], many[e], replace=False) for e in range(3)])
        t = s.loc[plain].reset_index(drop=True)
        t.loc[np.isin(plain, fake), "group"] = "CPI"
        rows = clear(against_usual(t, x[plain], draws, ["CPI"], questions))
        found.append(rows[rows.epoch.isin(EPOCHS[1:])].assign(run=i))
    t = pd.concat(found)
    one = t.assign(hit=t.side != 0, wide=t.high - t.low).groupby(["question", "epoch"]).agg(one_sided=("hit", "mean"), width=("wide", "median"), cases=("cases", "median"))
    both = t[t.epoch == EPOCHS[1]].assign(hit=lambda v: v.CLEAR != 0).groupby("question").hit.mean()
    return one.round(3), both.round(4)


def since(events, first="2011-01-01"):
    return events[events.release_utc >= pd.Timestamp(first, tz=ZONE)].reset_index(drop=True)


def prepare(bars, events):
    events = since(events)
    need(len(events) > 0, "NO_RELEASES")
    s = starts("2011-01-01", bars.time.iloc[-1].tz_convert(ZONE).strftime("%Y-%m-%d"), events)
    return windows(bars, data.atr(bars), s) + (s,)


def count(s, every, lost):
    weekday = new_york.weekday(every.time) < 5
    return s.groupby(["group", "epoch"], sort=False).size().unstack(fill_value=0).rename(columns=dict(enumerate(EPOCHS))).assign(lost=every[lost & weekday].groupby("group").size()).fillna(0).astype(int)


def study(bars, events):
    """(counts, numbers of each group and epoch, answers, every window with its numbers)."""
    s, path, there, lost, every = prepare(bars, events)
    x = measure(path, there)
    return count(s, every, lost), numbers(s, x), clear(against_usual(s, x) + against_coin(s, path, there, x)), s.assign(**{n: x[:, i] for i, n in enumerate(NAMES)})
