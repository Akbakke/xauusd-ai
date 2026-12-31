"""Does a jerk in US ten-year notes earn anything on gold, after the spread and without gold's own rise? No model, no orders.

    python -m gx1.studies.us10y_lead_v1 --rehearse                 counts, ceilings and power on scrambled weeks. No real outcome is told
    python -m gx1.studies.us10y_lead_v1 --out NEW_FOLDER           the one run

SIGNALS  known when an M5 bar of gold closes. Note prices up is a buy, down is a sell
  JERK_M5, JERK_M15   the note moved at least 4 times its mean 5 or 15 minute move of the 20 trading days before
  LEAD_M5, LEAD_M15   the rule that was right too often in 2012-2015 and 2016-2026, unchanged: a move over 1.5 times the last 14, a link with gold of at
                      least 0.1, gold has done less than half of its share, and at least 0.25 H1 ATR of it is left. M15 is the confirmed one, M5 is
                      the same rule on one bar
GROUPS   EVENT: a US release came at most 30 minutes before. SESSION: from London's opening to 15:00 in New York, and not EVENT
FORMS    in at the next open, on the real bid and ask. 1H and 2H: out after one or two hours. BREAKOUT: stop 0.5 H1 ATR from the price paid, then
         1.0 H1 ATR behind the best price of the bars that have closed, no target. Everything is closed 17:00 in New York, and no signal counts
         the last two hours before that or before 18:00, so no trade pays for a night. No trade when the next bar opens over 15 minutes later
LEFT     the result in H1 ATR on real quotes, minus what the same trade gives on mid prices from every bar of that year, the same way. That
         takes out both the spread and gold's own rise

One try is a signal in a group with a form: 4 x 2 x 3 = 24. Its MIN-EPOCH SCORE is the lowest of four numbers, one for each epoch: the mean of LEFT
divided by its uncertainty, where a week is one observation. It is above zero only when every epoch earned.
APPROVED     at least 40 trades in 20 weeks in every epoch, a score above zero, and above the CEILING: what the best of all tries gets in 95 of 100
             runs on scrambled data. Two ways to scramble, and the higher one counts: FLIP turns gold upside down in random weeks, MOVE gives the
             trades to other weeks of the same epoch, same weekday and time
SURE         APPROVED, and also above the ceiling made the same two ways with no spread to pay: earns more than luck does when trading is free. It must
             hold too when gold's rise is one mean for all years, since the mean of a year holds the days before the trade and gives rules against
             the trend a little for nothing
DIRECTION    the score before the spread is above that same ceiling: gold does go that way, whether or not it pays

These years have been used many times before. A pass is a lead for new prices from 2027, never a permission to trade.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM, checked, need, outside
from gx1.features import new_york
from gx1.gbdt import data, evaluate
from gx1.judge import net_move
from gx1.setups import leads

EPOCHS = {"2011-2015": (2011, 2015), "2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}
START = pd.Timestamp("2011-12-01", tz="UTC")  # the notes begin 1 November 2011 and the averages need a month
FORMS, SIDES = ("1H", "2H", "BREAKOUT"), (1, -1)
HOURS = {"1H": 1, "2H": 2}
TIGHT, TRAIL = 0.5, 1.0  # H1 ATR
FIRST_ENTRY, LAST_ENTRY = 65, 1440 - 120  # minutes into the trading day, which begins 17:00 in New York. Before 2016 the tape has some bars before 18:00
LONGEST_WAIT = 15  # minutes from the close of a bar to the next open. After that the order is withdrawn
MONTH, JERK, COOLDOWN, AFTER = 20 * 276, 4.0, 24, 30
LEAST, LEAST_WEEKS, PERCENT = 40, 20, 95.0
FLIPS, MOVES = 10000, 1000
FIVE = 5 * 60 * 10**9
GROUPS, SIGNALS = ("SESSION", "EVENT"), ("JERK_M5", "JERK_M15", "LEAD_M5", "LEAD_M15")
BARS = {"M5": 1, "M15": 3}
EDGES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)  # invented edges before the spread, H1 ATR


class Tape(NamedTuple):
    bars: pd.DataFrame
    atr: np.ndarray  # H1 ATR known when the bar closed
    clock: np.ndarray  # when the bar opened, ns
    day: np.ndarray  # trading day
    into: np.ndarray  # minutes from the start of the trading day to the close of the bar
    london: np.ndarray  # minute of the day in London when the bar closed
    ny: np.ndarray  # the same in New York
    open_for: np.ndarray  # a trade may be opened after this bar
    week: np.ndarray  # number of the week, 0 is the first with trades
    epoch: np.ndarray  # epoch of each week
    slot: np.ndarray  # five-minute slot of the week in New York


def tape(bars=None, start=START):
    bars = data.load(SEALED_FROM, "2010-01-01") if bars is None else bars
    need(bars.time.iloc[-1] < SEALED_FROM, "SEALED_PRICES")
    atr, clock, day = data.atr(bars), pd.DatetimeIndex(bars.time).as_unit("ns").asi8, new_york.trading_day(bars.time)
    ny = new_york.minute(bars.time)
    into = (ny + 420) % 1440 + 5
    zone = pd.DatetimeIndex(bars.time).tz_convert("Europe/London")
    london = (zone.hour * 60 + zone.minute).to_numpy() + 5
    n = len(bars)
    same = np.r_[(day[1:] == day[:-1]) & (clock[1:] - clock[:-1] <= FIVE + LONGEST_WAIT * 60 * 10**9), False]
    ok = np.isfinite(atr) & (atr > 0) & same & (into >= FIRST_ENTRY) & (into <= LAST_ENTRY) & (clock >= start.value)
    week = net_move.when(bars.time).week
    first = week[np.flatnonzero(ok)[0]]
    local = new_york.local(bars.time) + new_york.SEVEN
    slot = (((local.dt.dayofweek + 2) % 7) * 288 + (local.dt.hour * 60 + local.dt.minute) // 5).to_numpy()  # Saturday first, so a week is not cut
    weeks = np.arange(week[-1] - first + 1)
    middle = pd.to_datetime((weeks + first) * 7 + 2 + 4, unit="D")  # the Wednesday says which year a week belongs to
    epoch = np.searchsorted([b for _, b in EPOCHS.values()], middle.year.to_numpy())
    need(n == len(week) and epoch.max() < len(EPOCHS), "EPOCHS")
    return Tape(bars, atr, clock, day, into, london, ny + 5, ok, week - first, epoch, slot)


# The three ways out


@numba.njit
def _ride(paid, open_, high, low, close, size, begin, end, tight, trail):
    """A stop close to the price paid that follows the best price of the bars that have closed."""
    out = np.full(len(size), np.nan)
    for i in np.flatnonzero(begin >= 0):
        cost = paid[begin[i]]
        floor, done = cost - tight * size[i], close[end[i]]
        for k in range(begin[i], end[i] + 1):
            if low[k] <= floor:
                done = min(open_[k], floor)
                break
            floor = max(floor, high[k] - trail * size[i])
        out[i] = (done - cost) / size[i]
    return out


def rows(t, late=0):
    """First and last bar of each trade. `late` opens it that many bars later."""
    n, last = len(t.clock), np.flatnonzero(np.r_[t.day[1:] != t.day[:-1], True])
    ends = last[t.day]  # the days are numbered from 0 without a break
    begin = np.where(t.open_for, np.arange(n) + 1 + late, -1)
    begin = np.where((begin >= 0) & (begin <= ends), begin, -1)
    went = t.clock[np.maximum(begin, 0)]
    out = {f: np.where(begin >= 0, np.minimum(np.searchsorted(t.clock, went + h * 12 * FIVE) - 1, ends), -1) for f, h in HOURS.items()}
    return begin, out | {"BREAKOUT": np.where(begin >= 0, ends, -1)}


def results(t, late=0):
    """Every trade from every bar, in H1 ATR: on real quotes, and on mid prices. Arrays of form x side x bar, sides buy and sell."""
    q = {k: t.bars[k].to_numpy(float) for k in t.bars if k != "time"}
    begin, end = rows(t, late)
    quotes = {1: [q["ask_open"], *(q[f"bid_{k}"] for k in ("open", "high", "low", "close"))], -1: [-q["bid_open"], *(-q[f"ask_{k}"] for k in ("open", "low", "high", "close"))]}
    middle = {1: [q["open"], *(q[k] for k in ("open", "high", "low", "close"))], -1: [-q["open"], *(-q[k] for k in ("open", "low", "high", "close"))]}
    out = []
    for prices in (quotes, middle):
        one = np.full((len(FORMS), 2, len(begin)), np.nan)
        for f, form in enumerate(FORMS):
            for s, side in enumerate(SIDES):
                paid, open_, high, low, close = prices[side]
                on = begin >= 0
                if form == "BREAKOUT":
                    one[f, s] = _ride(paid, open_, high, low, close, t.atr, begin, end[form], TIGHT, TRAIL)
                else:
                    one[f, s, on] = (close[end[form][on]] - paid[begin[on]]) / t.atr[on]
        out.append(one)
    return out


def left(t, real, plain, one=False):
    """Results without gold's own rise: minus the mean of the same trade on mid prices from every bar of the year, or with `one` of all years. After
    and before the spread."""
    year, on, rise = t.bars.time.dt.year.to_numpy() * (not one), np.isfinite(plain[0, 0]), np.zeros_like(plain)
    for y in np.unique(year[on]):
        here = on & (year == y)
        rise[:, :, here] = plain[:, :, here].mean(2, keepdims=True)
    return real - rise, plain - rise


# The signals


def note_seen(t, notes=None):
    """Log price of the ten-year note when each gold bar closed. Empty when it is over 20 minutes old."""
    return outside.seen(outside.notes() if notes is None else notes, pd.DatetimeIndex(t.bars.time) + pd.Timedelta("5min"), "20min")


def moved(t, x, n, spare=0):
    """Change over the last `n` bars. Empty when the clock moved more than that, plus `spare` minutes."""
    out = np.full(len(x), np.nan)
    out[n:] = np.where(t.clock[n:] - t.clock[:-n] <= n * FIVE + spare * 60 * 10**9, x[n:] - x[:-n], np.nan)
    return out


def usual(move, n):
    """Mean size of such a move over the 20 trading days that ended before this one began."""
    return pd.Series(np.abs(move)).shift(n).rolling(MONTH, min_periods=MONTH // 2).mean().to_numpy()


def jerk(t, note, n, size=JERK, spare=0):
    move = moved(t, note, n, spare)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(move) >= size * usual(move, n), np.sign(move), 0).astype(np.int8)


def signals(t, note):
    gold, unit = np.log(t.bars.close.to_numpy(float)), t.atr / t.bars.close.to_numpy(float)
    out = {f"JERK_{k}": jerk(t, note, n) for k, n in BARS.items()}
    with np.errstate(invalid="ignore"):
        return out | {f"LEAD_{k}": leads.lead(gold, note, unit, n) for k, n in BARS.items()}


def since_release(t, releases=None):
    """Minutes from the last release to the close of each bar. A bar that closes as the number comes has not seen it."""
    r = outside.events().release_utc if releases is None else releases
    r, now = np.unique(pd.DatetimeIndex(r).as_unit("ns").asi8), t.clock + FIVE
    at = np.searchsorted(r, now, side="left") - 1
    return np.where(at >= 0, (now - r[np.maximum(at, 0)]) / 6e10, np.inf)


def groups(t, since):
    """The two groups that decide, and the parts of the day that are only shown."""
    event = since <= AFTER
    london = (t.london >= 480) & (t.ny < 500)
    new_york_ = (t.ny >= 500) & (t.ny <= 900)
    return {"SESSION": (london | new_york_) & ~event, "EVENT": event, "LONDON": london & ~event, "NEW_YORK": new_york_ & ~event, "ASIA": ~(london | new_york_) & ~event}


@numba.njit
def cooled(side, wait):
    keep, free = [], -1
    for i in range(len(side)):
        if side[i] != 0 and i >= free:
            keep.append(i)
            free = i + wait
    return np.array(keep, np.int64)


def trades(t, side, on):
    """Rows and sides. At most one trade in two hours for each signal and group."""
    side = np.where(on & t.open_for, side, 0).astype(np.int8)
    row = cooled(side, COOLDOWN)
    return row, side[row]


# From trades to a score


class Weeks(NamedTuple):
    """Sums per try and week. `other` is the same trades the opposite way."""
    count: np.ndarray
    way: np.ndarray
    other: np.ndarray


@numba.njit(parallel=True)
def _sums(row, buy, start, value, week, weeks):
    tries, forms = len(start) - 1, value.shape[0]
    count, way, other = np.zeros((tries * forms, weeks)), np.zeros((tries * forms, weeks)), np.zeros((tries * forms, weeks))
    for r in numba.prange(tries):
        for j in range(start[r], start[r + 1]):
            i, s = row[j], 0 if buy[j] else 1
            for f in range(forms):
                count[r * forms + f, week[i]] += 1
                way[r * forms + f, week[i]] += value[f, s, i]
                other[r * forms + f, week[i]] += value[f, 1 - s, i]
    return count, way, other


def sums(t, listed, value):
    """`listed` is (rows, sides) for each rule. A try is a rule with a form, the forms of a rule after each other."""
    start = np.r_[0, np.cumsum([len(r) for r, _ in listed])]
    row, side = (np.concatenate([x[k] for x in listed]) for k in (0, 1))
    return Weeks(*_sums(row.astype(np.int64), side > 0, start, value, t.week, len(t.epoch)))


def _score(total, squares, cross, n, n2, weeks):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / n
        spread = squares - 2 * mean * cross + mean**2 * n2
        return mean / (np.sqrt(np.maximum(spread, 0) * weeks / (weeks - 1)) / n), mean


def epochs(w, epoch):
    """Trades, weeks with trades, mean and score for each try and epoch."""
    n, weeks, mean, score = (np.zeros((len(w.count), len(EPOCHS))) for _ in range(4))
    for e in range(len(EPOCHS)):
        c, x = w.count[:, epoch == e], w.way[:, epoch == e]
        n[:, e], weeks[:, e] = c.sum(1), (c > 0).sum(1)
        score[:, e], mean[:, e] = _score(x.sum(1), (x**2).sum(1), (x * c).sum(1), n[:, e], (c**2).sum(1), weeks[:, e])
    return n, weeks, mean, score


def enough(n, weeks):
    return (n >= LEAST).all(1) & (weeks >= LEAST_WEEKS).all(1)


def coins(epoch, draws, seed):
    """Which weeks are turned upside down in each draw, for each epoch."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 2, ((epoch == e).sum(), draws)).astype(np.float32) for e in range(len(EPOCHS))]


def flip(w, on, f):
    """Score and mean of every try in the weeks `on`, for each draw of `f`."""
    c, x, y = (v[:, on] for v in w)
    both = [p.sum(1)[:, None] + (q - p).astype(np.float32) @ f for p, q in ((x, y), (x**2, y**2), (x * c, y * c))]
    return _score(*both, c.sum(1)[:, None], (c**2).sum(1)[:, None], (c > 0).sum(1)[:, None])


def flipped(w, epoch, draws, seed=101, edges=(), at_a_time=1500):
    """Lowest score of every try when gold is turned upside down in random weeks. Gives the best try of each draw and how many tries were above zero in
    all epochs. For `edges` also the scores of the first draws when every trade had that much more."""
    turn = coins(epoch, draws, seed)
    best, many, kept, few = np.full(draws, -np.inf), np.zeros(draws, int), {g: [] for g in edges}, min(draws, 200)
    for a in range(0, len(w.count), at_a_time):
        tries = min(at_a_time, len(w.count) - a)
        low, more = np.full((tries, draws), np.inf, np.float32), {g: np.full((tries, few), np.inf, np.float32) for g in edges}
        for e in range(len(EPOCHS)):
            score, mean = flip([v[a : a + at_a_time] for v in w], epoch == e, turn[e])
            low, one = np.minimum(low, score), score[:, :few] / mean[:, :few]
            for g in edges:  # an invented edge moves the mean and leaves the spread between weeks as it is
                more[g] = np.minimum(more[g], one * (mean[:, :few] + g))
        best, many = np.maximum(best, low.max(0)), many + (low > 0).sum(0)
        for g in edges:
            kept[g].append(more[g])
    return best, many, {g: np.concatenate(v) for g, v in kept.items()}


@numba.njit(parallel=True)
def _carried(row, buy, start, value, week, slot, table, first, length, step):
    """Lowest score of every try and form when its trades are given to other weeks of the same epoch."""
    tries, forms, E = len(start) - 1, value.shape[0], len(first)
    out = np.full((tries, forms), np.inf)
    for r in numba.prange(tries):
        c, x = np.zeros(table.shape[0]), np.zeros((forms, table.shape[0]))
        for j in range(start[r], start[r + 1]):
            i = row[j]
            w = week[i]
            e = 0
            while e + 1 < E and w >= first[e + 1]:
                e += 1
            to = first[e] + (w - first[e] + step[e]) % length[e]
            k = table[to, slot[i]]
            if k < 0:
                continue
            c[to] += 1
            for f in range(forms):
                x[f, to] += value[f, 0 if buy[j] else 1, k]
        for f in range(forms):
            for e in range(E):
                n = total = squares = cross = n2 = 0.0
                weeks = 0
                for w in range(first[e], first[e] + length[e]):
                    if c[w] > 0:
                        weeks += 1
                        n += c[w]
                        n2 += c[w] ** 2
                        total += x[f, w]
                        squares += x[f, w] ** 2
                        cross += x[f, w] * c[w]
                score = -np.inf
                if weeks > 1:
                    mean = total / n
                    spread = max(squares - 2 * mean * cross + mean**2 * n2, 1e-300) * weeks / (weeks - 1)
                    score = mean / (np.sqrt(spread) / n)
                out[r, f] = min(out[r, f], score)
    return out


def carried(t, listed, value, use, draws, seed=202):
    """The best try of each draw when the trades are moved to other weeks, same weekday and time, on the real spread there."""
    table = np.full((len(t.epoch), 7 * 288), -1)
    on = np.flatnonzero(t.open_for)
    table[t.week[on], t.slot[on]] = on
    first = np.searchsorted(t.epoch, np.arange(len(EPOCHS)))
    length = np.diff(np.r_[first, len(t.epoch)])
    use = use.reshape(-1, len(FORMS))
    listed, use = [x for x, on in zip(listed, use.any(1)) if on], use[use.any(1)]
    start = np.r_[0, np.cumsum([len(r) for r, _ in listed])]
    row, side = (np.concatenate([x[k] for x in listed]) for k in (0, 1))
    rng, best, many = np.random.default_rng(seed), np.zeros(draws), np.zeros(draws, int)
    for d in range(draws):
        step = np.array([rng.integers(1, k) for k in length])
        low = np.where(use, _carried(row.astype(np.int64), side > 0, start, value, t.week, t.slot, table, first, length, step), -np.inf)
        best[d], many[d] = low.max(), (low > 0).sum()
    return best, many


def ceilings(t, listed, real, plain, flips, moves, edges=EDGES):
    """Which tries have trades enough, and what the best of them gets by luck. Tells nothing of how the tries really did."""
    w, bare = sums(t, listed, np.nan_to_num(real)), sums(t, listed, np.nan_to_num(plain))
    n, weeks, _, _ = epochs(w, t.epoch)
    use = enough(n, weeks)
    need(use.any(), "NO_TRY_WITH_TRADES_ENOUGH")
    some, free = (Weeks(*(v[use] for v in x)) for x in (w, bare))
    best, many, kept = flipped(some, t.epoch, flips, edges=edges)
    other, more = carried(t, listed, np.nan_to_num(real), use, moves)
    without, many_free, _ = flipped(free, t.epoch, flips, seed=303)
    other_free, _ = carried(t, listed, np.nan_to_num(plain), use, moves, seed=404)
    top = lambda v: round(float(np.percentile(v, PERCENT)), 4)  # noqa: E731
    told = dict(tries=len(use), with_trades_enough=int(use.sum()), flip=top(best), move=top(other), ceiling=max(top(best), top(other)), flip_without_spread=top(without), move_without_spread=top(other_free), ceiling_without_spread=max(top(without), top(other_free)),
                above_zero_in_all_epochs_by_luck=dict(flip_mean=round(float(many.mean()), 2), flip_95=top(many), move_mean=round(float(more.mean()), 2), move_95=top(more), without_spread_mean=round(float(many_free.mean()), 2), without_spread_95=top(many_free)))
    told["let_through"] = {str(g): dict(approved=round(float((v > max(told["ceiling"], 0)).mean()), 4), sure=round(float((v > max(told["ceiling_without_spread"], told["ceiling"], 0)).mean()), 4)) for g, v in kept.items()}
    return w, bare, use, told


def verdicts(t, w, bare, one, use, told):
    """One line per try: trades, means before and after the spread in every epoch, the scores and the three answers. `one` is with one rise for all years."""
    n, weeks, mean, score = epochs(w, t.epoch)
    _, _, before, free = epochs(bare, t.epoch)
    low, low_free, low_one = (np.where(use, np.where(np.isfinite(v), v, -np.inf).min(1), np.nan) for v in (score, free, epochs(one, t.epoch)[3]))
    out = pd.DataFrame(dict(use=use, score=low, score_before_spread=low_free, score_one_rise=low_one))
    for e, name in enumerate(EPOCHS):
        out[f"trades {name}"], out[f"left {name}"], out[f"before {name}"], out[f"score {name}"] = n[:, e].astype(int), mean[:, e], before[:, e], score[:, e]
    out["trades"], out["left"], out["before"] = n.sum(1).astype(int), w.way.sum(1) / np.maximum(n.sum(1), 1), bare.way.sum(1) / np.maximum(n.sum(1), 1)
    out["APPROVED"] = use & (low > 0) & (low > told["ceiling"])
    out["SURE"] = out.APPROVED & (np.minimum(low, low_one) > told["ceiling_without_spread"])
    out["DIRECTION"] = use & (low_free > 0) & (low_free > told["ceiling_without_spread"])
    return out


def page(t, row, side, real, plain, raw, one):
    """One try in full, all of one form: LEFT after and before the spread, the bare result on real quotes, and LEFT with one rise for all years."""
    s = np.where(side > 0, 0, 1)
    got, before, bare, week, year = real[s, row], plain[s, row], raw[s, row], t.week[row], t.bars.time.dt.year.to_numpy()[row]
    fine = lambda v: round(float(np.mean(v)), 4) if len(v) else None  # noqa: E731
    out = dict(trades=len(row), left=fine(got), left_95=evaluate.interval(got, week, draws=4000), before_spread=fine(before), before_spread_95=evaluate.interval(before, week, draws=4000), spread=fine(before - got),
               on_real_quotes=fine(bare), won=fine(bare > 0), buys=round(float((side > 0).mean()), 3), left_buys=fine(got[side > 0]), left_sells=fine(got[side < 0]), half_the_spread=fine((got + before) / 2),
               left_one_rise=fine(one[s, row]), left_usd=fine(got * t.atr[row]))
    out["epochs"] = {name: dict(trades=int((k := t.epoch[week] == e).sum()), left=fine(got[k]), left_95=evaluate.interval(got[k], week[k], draws=4000), before_spread=fine(before[k])) for e, name in enumerate(EPOCHS)}
    out["years"] = {int(y): [int((year == y).sum()), fine(got[year == y])] for y in np.unique(year)}
    return out


def listing(t, notes=None, releases=None):
    note, by = note_seen(t, notes), groups(t, since_release(t, releases))
    found = signals(t, note)
    return {(k, g): trades(t, side, on) for k, side in found.items() for g, on in by.items()}


class Told(NamedTuple):
    """Every trade from every bar: the bare result on quotes, LEFT after and before the spread, and LEFT with one rise for all years."""
    raw: np.ndarray
    real: np.ndarray
    plain: np.ndarray
    one: np.ndarray


def tell(t, late=0):
    raw, mid = results(t, late)
    return Told(raw, *left(t, raw, mid), left(t, raw, mid, one=True)[0])


def both_pages(t, row, side, now, late, f):
    """The page of a try, and beside it the same trades opened one bar later."""
    there = np.isfinite(late.raw[f, 0, row])
    after = page(t, row[there], side[there], late.real[f], late.plain[f], late.raw[f], late.one[f])
    return page(t, row, side, now.real[f], now.plain[f], now.raw[f], now.one[f]) | dict(one_bar_late={k: after[k] for k in ("trades", "left", "left_95", "before_spread")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.rehearse == (a.out is not None):
        parser.error("choose --rehearse or --out")
    if a.out:
        a.out.mkdir()
    began, t = time.time(), tape()
    now, every = tell(t), listing(t)
    main_ = [(k, g) for k in SIGNALS for g in GROUPS]
    listed = [every[k] for k in main_]
    w, bare, use, told = ceilings(t, listed, now.real, now.plain, FLIPS, MOVES)
    names = [(*k, f) for k in main_ for f in FORMS]
    print("bars", len(t.clock), "last", t.bars.time.iloc[-1], "| trades per epoch", *EPOCHS)
    n = epochs(w, t.epoch)[0].astype(int)
    for i, k in enumerate(names[:: len(FORMS)]):
        print(f"{k[0]:9} {k[1]:8}", n[i * len(FORMS)])
    print(json.dumps(told, indent=1))
    if a.rehearse:
        print("seconds", round(time.time() - began))
        return
    table = pd.concat([pd.DataFrame(names, columns=["signal", "group", "form"]), verdicts(t, w, bare, sums(t, listed, np.nan_to_num(now.one)), use, told)], axis=1)
    table.to_csv(a.out / "TRIES.csv", index=False)
    late = tell(t, late=1)
    pages = {f"{k} {g} {form}": both_pages(t, row, side, now, late, f) for (k, g), (row, side) in every.items() for f, form in enumerate(FORMS)}
    pd.concat([pd.DataFrame(dict(signal=k, group=g, row=r, time=t.bars.time.to_numpy()[r], side=s, **{f: now.real[i, np.where(s > 0, 0, 1), r] for i, f in enumerate(FORMS)})) for (k, g), (r, s) in every.items()], ignore_index=True).to_parquet(a.out / "TRADES.parquet")
    result = dict(plan=__doc__, luck=told, approved=table[table.APPROVED].iloc[:, :3].values.tolist(), sure=table[table.SURE].iloc[:, :3].values.tolist(), direction=table[table.DIRECTION].iloc[:, :3].values.tolist(), pages=pages,
                  source=checked.code(), trades_sha256=hashlib.sha256((a.out / "TRADES.parquet").read_bytes()).hexdigest(), seconds=round(time.time() - began))
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    show = table[["signal", "group", "form", "trades", *(f"left {e}" for e in EPOCHS), "left", "before", "score", "score_before_spread", "APPROVED", "SURE", "DIRECTION"]]
    print(show.round(3).to_string())
    print("seconds", result["seconds"])


if __name__ == "__main__":
    main()
