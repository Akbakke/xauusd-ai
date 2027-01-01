"""Where and when do large moves in gold begin, and what tells which way? Statistics only: no trades, no stops, no targets, no costs.

    python -m gx1.studies.big_moves_v1 --rehearse              counts, and ceilings from scrambled weeks. No direction is told
    python -m gx1.studies.big_moves_v1 --coins 20              the whole study on gold where a coin has chosen the side of every bar
    python -m gx1.studies.big_moves_v1 --out NEW_FOLDER        the one run

START    the close of an M5 bar. Every bar is a start: to pick one start for each move would need to know the move, and that alone makes signs look right
MOVE     price 60 or 120 minutes later minus the price now, in the H1 ATR known now, inside one trading day (17:00 to 17:00 in New York)
BIG      over 2. EXTREME over 3. QUIET under 0.5. SEPARATE moves: big starts the same way with no more than one window between them are one move
WHEN     how much more often than usual a big move follows a context. Also against the same half hour of the day, and with the size counted in the mean
         ATR of 20 trading days, since a low ATR makes every move look large
WAY      of the big moves after a sign, the share that went the way it pointed, minus what the same number of ups and downs gets by luck in that epoch

An uncertainty always takes a week as one observation. A sign is STABLE when it has at least 25 separate moves in 20 weeks in every epoch, is right more often
than luck in all four, and its SCORE, the lowest of the four (points / uncertainty), is over the CEILING: what the best of all tries gets in 98.3 of 100
runs when gold is turned upside down in random weeks. There is one ceiling for the fields, one for the signs and one for the combinations, so all three
together find something in about one of twenty runs when there is nothing to find. Both ways are tried for each sign: as it is read, and the opposite.

These years have been used many times before. What is stable here is a lead for new prices, not a proof.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import time
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd

from gx1.data import checked, need, outside
from gx1.gbdt import data
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import us10y_lead_v1 as lead

MINUTE = 60 * 10**9
EPOCHS = tuple(lead.EPOCHS)
START = pd.Timestamp("2011-01-01", tz="UTC")
WINDOWS, BIG, EXTREME, QUIET = (60, 120), 2.0, 3.0, 0.5
LEAST, LEAST_WEEKS, PERCENT = 25, 20, 98.3
DRAWS, FEW, BEST, TEN = 4000, 1000, 20, 10
SETS = tuple((w, size) for w in WINDOWS for size in (BIG, EXTREME))
HOURS = state.HOURS  # combined with the side alone, and with nothing else
NOT_IN_COMBINATIONS = (*state.DAYS, *HOURS, "LEVELS_1", "RELEASE_IN_16_TO_60M", "RELEASE_IN_61_TO_120M", *(f"RELEASE_15M_{k.upper()}" for k in outside.EVENTS),
                       *(f"AT_{k}" for k in (*state.AT, "ROUND_100")))
ANY = "ANY"
LIFTS = ("lift", "lift_same_clock", "lift_slow", "lift_slow_same_clock")
CLOCK = (*state.PARTS, *state.MARKS, *HOURS)  # are the time of day itself, so against the same half hour they say nothing
TREES = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, reg_lambda=50.0, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, max_bin=63, random_state=7, n_jobs=8, deterministic=True, force_row_wise=True, verbose=-1)


# The moves


Tape = NamedTuple("Tape", [*lead.Tape.__annotations__.items(), ("names", tuple), ("least_weeks", int)])  # the names of the epochs, and the weeks a sign must speak in each


def tape(bars, start=START, names=EPOCHS, least_weeks=LEAST_WEEKS):
    return Tape(*lead.tape(bars, start), names, least_weeks)


class Moves(NamedTuple):
    known: np.ndarray  # a window can start here
    size: np.ndarray  # with its sign, in the H1 ATR known at the start
    slow: np.ndarray  # in the mean ATR of 20 trading days
    usd: np.ndarray
    end: np.ndarray  # last bar of the window


def moves(t, minutes):
    now, close = t.clock + lead.FIVE, t.bars.close.to_numpy(float)
    end = np.searchsorted(now, now + minutes * MINUTE, side="right") - 1
    goes_on = np.r_[now[1:] - now[:-1] <= 15 * MINUTE, False]
    known = np.isfinite(t.atr) & (t.atr > 0) & (t.week >= 0) & goes_on & (t.day[end] == t.day) & (now[end] >= now + (minutes - 15) * MINUTE) & (now + minutes * MINUTE <= now[-1]) & (t.into >= 65) & (t.into + minutes <= 1440)
    usd = np.where(known, close[end] - close, np.nan)
    usual = pd.Series(t.atr / close).rolling(lead.MONTH, min_periods=lead.MONTH // 2).mean().to_numpy() * close
    return Moves(known, usd / t.atr, usd / usual, usd, end)


def separate(t, row, side, minutes):
    """Number of the move each big start belongs to. The next start the same way, at most one window later, belongs to the same move."""
    now, out, n = t.clock[row], np.zeros(len(row), np.int64), 0
    for way in (1, -1):
        at = np.flatnonzero(side == way)
        new = np.r_[True, np.diff(now[at]) > minutes * MINUTE][: len(at)]
        out[at] = n + np.cumsum(new) - 1
        n += int(new.sum())
    return out


class Case(NamedTuple):
    """The big moves of one window and size."""
    minutes: int
    limit: float
    row: np.ndarray
    side: np.ndarray
    week: np.ndarray
    epoch: np.ndarray
    move: np.ndarray


def case(t, m, minutes, limit):
    row = np.flatnonzero(m.known & (np.abs(m.size) > limit))
    side = np.sign(m.size[row]).astype(np.int8)
    return Case(minutes, limit, row, side, t.week[row], t.epoch[t.week[row]], separate(t, row, side, minutes))


# Which way: points over luck, and a score that wants all four epochs


class Sums(NamedTuple):
    """Per try and week: starts with a sign, sum of sign times side, sum of signs."""
    n: np.ndarray
    hit: np.ndarray
    call: np.ndarray


def plain_sums(c, calls, weeks, there=None):
    """`calls` are one row per try, with any number from -1 to 1 for each big start. `there` says where it has one, if 0 is a real value."""
    there = calls != 0 if there is None else there
    return Sums(*(np.stack([np.bincount(c.week, v.astype(float), weeks) for v in x]) for x in (there, calls * c.side, calls)))


@numba.njit(parallel=True)
def _combine(one, two, time, context, code, side, week, epoch, move, weeks, moves):
    """`code`: sign, second sign or -1, whether the second is turned, time, context. Sums per week, and for each epoch the separate moves and the sum of sides where the sign speaks."""
    n, hit, call, many = np.zeros((len(code), weeks), np.float32), np.zeros((len(code), weeks), np.float32), np.zeros((len(code), weeks), np.float32), np.zeros((len(code), 4), np.int64)
    went = np.zeros((len(code), 4), np.int64)
    for r in numba.prange(len(code)):
        i, j, way, a, b = code[r]
        seen = np.zeros(moves, np.bool_)
        for k in range(len(side)):
            s = one[i, k]
            if s == 0 or not time[a, k] or not context[b, k] or (j >= 0 and two[j, k] * way != s):
                continue
            w = week[k]
            n[r, w] += 1
            hit[r, w] += s * side[k]
            call[r, w] += s
            went[r, epoch[k]] += side[k]
            if not seen[move[k]]:
                seen[move[k]] = True
                many[r, epoch[k]] += 1
    return n, hit, call, many, went


def epochs_of(t):
    return [t.epoch == e for e in range(len(t.names))]


def totals(c, weeks):
    """Big starts and sum of sides per week."""
    return np.bincount(c.week, minlength=weeks).astype(float), np.bincount(c.week, c.side.astype(float), weeks)


def score(s, every, ups, on, coin=None):
    """Points over luck and score of each try in the weeks `on`. With `coin` (weeks x draws of +1 and -1) gold is upside down where it is -1."""
    n, hit, call, every, ups = (v[..., on].astype(float) for v in (*s, every, ups))
    c = np.ones((int(on.sum()), 1)) if coin is None else coin
    total, there = n.sum(1)[:, None], (n > 0).sum(1)[:, None]
    mean = (ups @ c / max(every.sum(), 1))[None]
    with np.errstate(invalid="ignore", divide="ignore"):
        points = (hit @ c - mean * call.sum(1)[:, None]) / total
        left = (hit**2).sum(1)[:, None] + mean**2 * (call**2).sum(1)[:, None] + points**2 * (n**2).sum(1)[:, None] - 2 * mean * ((hit * call) @ c) - 2 * points * ((hit * n) @ c) + 2 * mean * points * (call * n).sum(1)[:, None]
        unsure = np.sqrt(np.maximum(left, 0) * there / (there - 1)) / total
        return 50 * points, np.where(unsure > 1e-12, points / unsure, 0.0)


def enough(s, many, on, least_weeks=LEAST_WEEKS):
    weeks = np.stack([(s.n[:, e] > 0).sum(1) for e in on], 1)
    return (many >= LEAST).all(1) & (weeks >= least_weeks).all(1)


def coins(weeks, draws, seed):
    return np.random.default_rng(seed).choice((-1.0, 1.0), (weeks, draws))


def lowest(s, every, ups, on, coin=None, at_a_time=4000):
    """Lowest score over the epochs of each try, as it is read and the opposite way."""
    out = [np.empty((2, 0, 1 if coin is None else coin.shape[1]))]
    for a in range(0, len(s.n), at_a_time):
        part = Sums(*(v[a : a + at_a_time] for v in s))
        z = np.stack([score(part, every, ups, e, None if coin is None else coin[e])[1] for e in on])
        out.append(np.stack([z.min(0), (-z).min(0)]))
    return np.concatenate(out, 1)


def luck(groups, on, draws, seed):
    """Best lowest score of all tries in all groups for each draw, the same weeks upside down for all of them. And how many tries were over luck in all four epochs."""
    weeks = len(on[0])
    best, many, few = np.full(draws, -np.inf), np.zeros(draws), 250
    for a in range(0, draws, few):
        coin = coins(weeks, few, seed + a)[:, : min(few, draws - a)]
        for s, every, ups in groups:
            if len(s.n):
                for k in range(0, len(s.n), 4000):
                    low = lowest(Sums(*(v[k : k + 4000] for v in s)), every, ups, on, coin)
                    best[a : a + few] = np.maximum(best[a : a + few], low.max((0, 1)))
                    many[a : a + few] += (low > 0).sum((0, 1))
    return best, many


@lru_cache(maxsize=4)
def _weights(lengths, draws, seed):
    rng = np.random.default_rng(seed)
    return [rng.multinomial(n, np.full(n, 1 / n), draws).T.astype(float) for n in lengths]


def drawn(t, week_sums, draws=DRAWS, seed=11):
    """Sums of each series when the weeks of each epoch are drawn again: series x epoch x draw."""
    on = epochs_of(t)
    return np.stack([week_sums[:, e] @ w for e, w in zip(on, _weights(tuple(int(e.sum()) for e in on), draws, seed))], 1)


def interval(v, percent=95.0):
    v = v[np.isfinite(v)]
    return [round(float(q), 3) for q in np.percentile(v, (50 - percent / 2, 50 + percent / 2))] if len(v) else [None, None]


def right(t, week, side, call):
    """Share right, and points over luck, for each epoch and for all, with the intervals. Each start weighs the same. A side of 0 counts half."""
    weeks, on = len(t.epoch), call != 0
    def sums(v, where=slice(None)):
        return np.bincount(week[where], np.asarray(v, float)[where], weeks)
    ones = np.ones(len(week))
    parts = np.stack([sums(ones, on), sums(call * side, on), sums(call, on), sums(ones), sums(side)])
    def points(v):
        n, hit, calls, every, up = v
        with np.errstate(invalid="ignore", divide="ignore"):
            over = 50 * (hit - up / every * calls)
            return np.concatenate([50 + 50 * hit / n, 50 + 50 * hit.sum(0, keepdims=True) / n.sum(0, keepdims=True)]), np.concatenate([over / n, over.sum(0, keepdims=True) / n.sum(0, keepdims=True)])
    real, more = points(np.stack([parts[:, e].sum(1) for e in epochs_of(t)], 1)), points(drawn(t, parts))
    return [dict(right=fine(real[0][e]), right_95=interval(more[0][e]), points=fine(real[1][e]), points_95=interval(more[1][e])) for e in range(len(t.names) + 1)]


def fine(v):
    return round(float(v), 2) if np.isfinite(v) else None


def page(t, c, call):
    """One sign in full: how often it was right in the big moves, for ups and downs, against luck, in each epoch and in all."""
    out = {}
    for e, (name, told_) in enumerate(zip((*t.names, "ALL"), right(t, c.week, c.side, call))):
        here = (call != 0) & ((c.epoch == e) | (e == len(t.names)))
        up, down = here & (call > 0), here & (call < 0)
        out[name] = dict(starts=int(here.sum()), moves=len(np.unique(c.move[here])), weeks=len(np.unique(c.week[here])), **told_, says_up=int(up.sum()), up_right=fine(100 * (c.side[up] > 0).mean()) if up.any() else None, down_right=fine(100 * (c.side[down] < 0).mean()) if down.any() else None)
    return out


def whole(t, m, call, limit=BIG):
    """The same sign on all starts, as it is met when nobody knows that a large move comes."""
    row, out = np.flatnonzero(m.known), {}
    size, call, week = m.size[row], call[row].astype(float), t.week[row]
    epoch, got = t.epoch[week], size * call
    for e, (name, told_) in enumerate(zip((*t.names, "ALL"), right(t, week, np.sign(size), call))):
        here = (epoch == e) | (e == len(t.names))
        k = here & (call != 0)
        out[name] = dict(starts=int(k.sum())) if not k.any() else dict(starts=int(k.sum()), share_of_time=fine(100 * k.sum() / here.sum()), big_right=fine(100 * (got[k] > limit).mean()), big_wrong=fine(100 * (got[k] < -limit).mean()), **told_)
    return out


def interval_of_mean(value, week, percent=95.0, draws=DRAWS, seed=11):
    _, k = np.unique(week, return_inverse=True)
    total, count = np.bincount(k, value), np.bincount(k)
    w = np.random.default_rng(seed).multinomial(len(total), np.full(len(total), 1 / len(total)), draws)
    return interval((w @ total) / (w @ count), percent)


# When


def half_hours(t):
    return (t.ny % 1440) // 30


def expected(t, known, big):
    """Share of big moves in the same half hour of the New York day and the same epoch."""
    epoch, slot = t.epoch[np.maximum(t.week, 0)], half_hours(t)
    key = epoch * 48 + slot
    n, hit = np.bincount(key[known], minlength=192), np.bincount(key[known], big[known], minlength=192)
    return (hit / np.maximum(n, 1))[key]


def when(t, m, context, limit, minutes, clock=CLOCK):
    """How often a big move follows each context, per epoch: share, times the usual, times the usual for that half hour, and the same in the slow yardstick. And how many of the
    big moves went up, told only from 25 separate moves. `holds` is +1 when a big move surely is more likely in all epochs by all four counts, -1 when surely less.
    A time of day, named in `clock`, is only asked of the two counts that are not against the same half hour."""
    known, week, weeks = m.known, np.maximum(t.week, 0), len(t.epoch)
    c = case(t, m, minutes, limit)
    size, slow = np.abs(np.where(known, m.size, 0)), np.abs(np.nan_to_num(np.where(known, m.slow, 0)))
    rose = known & (np.nan_to_num(m.size) > limit)
    big, quiet = size > limit, size < QUIET
    even = np.quantile(slow[known], 1 - big[known].mean())  # as many big moves in all, by the other yardstick
    wide = slow > even
    usual, usual_wide, lines = expected(t, known, big), expected(t, known, wide), []
    def sums(v, where):
        return np.bincount(week[where], np.asarray(v, float)[where], weeks)
    ones, all_ = np.ones(len(big)), np.stack([sums(v, known) for v in (np.ones(len(big)), big, quiet, wide)])
    for name, on in context.items():
        k = known & np.asarray(on, bool)
        part = np.concatenate([np.stack([sums(v, k) for v in (ones, big, quiet, wide, usual, usual_wide)]), all_, sums(rose, k)[None]])
        real, again = np.stack([part[:, e].sum(1) for e in epochs_of(t)], 1), drawn(t, part, 2000)
        def lift(v):
            n, b, q, w, x, y, every, all_big, all_quiet, all_wide, up = v
            with np.errstate(invalid="ignore", divide="ignore"):
                return b / n * 100, (b / n) / (all_big / every), b / x, (w / n) / (all_wide / every), w / y, b / all_big * 100, n / every * 100, q / all_quiet * 100, up / b * 100, (b / all_big) / (q / all_quiet)
        one, more = lift(real), lift(again)
        in_big = k[c.row]
        for e, epoch in enumerate(t.names):
            here = in_big & (c.epoch == e)
            many = len(np.unique(c.move[here]))
            lines.append(dict(context=name, epoch=epoch, starts=int(real[0, e]), big=int(real[1, e]), moves=many, weeks=len(np.unique(c.week[here])), up=one[8][e] if many >= LEAST else np.nan, up_95=interval(more[8][e]) if many >= LEAST else [None, None], big_against_quiet=one[9][e], share_of_time=one[6][e], share_of_big=one[5][e], share_of_quiet=one[7][e], chance=one[0][e], lift=one[1][e], lift_95=interval(more[1][e]), lift_same_clock=one[2][e], lift_same_clock_95=interval(more[2][e]),
                              lift_slow=one[3][e], lift_slow_95=interval(more[3][e]), lift_slow_same_clock=one[4][e], lift_slow_same_clock_95=interval(more[4][e])))
    table = pd.DataFrame(lines)
    for column in LIFTS:
        table[f"{column}_in_all"] = table.context.map(holds(table, column))
    every = table[[f"{column}_in_all" for column in LIFTS]].to_numpy()
    free = table.context.isin(clock).to_numpy()[:, None] & np.array(["same_clock" in k for k in LIFTS])
    return table.assign(holds=((every == 1) | free).all(1).astype(int) - ((every == -1) | free).all(1))


def holds(table, column):
    """+1 when surely more than usual in every epoch, -1 when surely less in every epoch."""
    def one(v):
        low, high = zip(*v)
        return 0 if any(x is None for x in low) else int(min(low) > 1) - int(max(high) < 1)
    return table.groupby("context", sort=False)[f"{column}_95"].apply(one)


def hours(t, m, limit, minutes):
    """Each hour in New York. A window opens up to two hours before the move itself, so this tells in which hour the largest M5 bar of the window came, and how soon half the move was done."""
    hour, c, close, n = (t.ny % 1440) // 60, case(t, m, minutes, limit), t.bars.close.to_numpy(float), minutes // 5
    at = np.minimum(c.row[:, None] + np.arange(n + 1), m.end[c.row][:, None])
    way = close[at] - close[at[:, :1]]
    largest = np.abs(np.diff(way, axis=1)).argmax(1) + 1
    came = (hour[at[np.arange(len(at)), largest] - 1])  # the largest bar opened when the one before it closed
    half = (way * c.side[:, None] >= np.abs(m.usd[c.row])[:, None] / 2).argmax(1) * 5
    lines, epoch = [], t.epoch[np.maximum(t.week, 0)]
    for e, name in enumerate(t.names):
        here, big = m.known & (epoch == e), c.epoch == e
        for h in range(24):
            opens = big & (hour[c.row] == h)
            lines.append(dict(epoch=name, hour=h, starts=int((here & (hour == h)).sum()), big=int(opens.sum()), moves=len(np.unique(c.move[opens])), chance=100 * opens.sum() / max((here & (hour == h)).sum(), 1), share_of_big=100 * opens.sum() / big.sum(),
                              share_of_largest_bars=100 * (came[big] == h).sum() / big.sum(), minutes_to_half=float(np.median(half[opens])) if opens.any() else np.nan))
    return pd.DataFrame(lines)


def best_times(t, m, minutes, s, limit=BIG):
    """Each time of day with each context: how often a big move follows, in every epoch. At least 25 separate moves in each. Sorted by the lowest lift of four epochs and four counts.

    `BEST` marks the ten that the signs are tried in afterwards: from the top, and only where less than half of the big starts are in one above it."""
    c, epoch = case(t, m, minutes, limit), t.epoch[np.maximum(t.week, 0)]
    times = {ANY: np.ones(len(t.clock), bool)} | {k: v for k, v in s.time.items() if k not in NOT_IN_COMBINATIONS}
    states = {ANY: np.ones(len(t.clock), bool)} | {k: v for k, v in s.context.items() if k not in NOT_IN_COMBINATIONS}
    size, slow = np.abs(np.where(m.known, m.size, 0)), np.abs(np.nan_to_num(np.where(m.known, m.slow, 0)))
    big = size > limit
    wide = slow > np.quantile(slow[m.known], 1 - big[m.known].mean())
    def per(v, on):
        return np.bincount(epoch[on], v[on], 4)
    every, clock, clock_wide = np.ones(len(big)), expected(t, m.known, big), expected(t, m.known, wide)
    usual, usual_wide = per(big, m.known) / per(every, m.known), per(wide, m.known) / per(every, m.known)
    lines, rows = [], []
    for a, x in times.items():
        for b, y in states.items():
            on = m.known & x & y
            in_big = on[c.row]
            many = [len(np.unique(c.move[in_big & (c.epoch == e)])) for e in range(4)]
            if min(many) >= LEAST:
                n, hit, hit_wide = per(every, on), per(big, on), per(wide, on)
                with np.errstate(invalid="ignore", divide="ignore"):
                    four = np.stack([hit / n / usual, hit / per(clock, on), hit_wide / n / usual_wide, hit_wide / per(clock_wide, on)])
                lines.append(dict(time=a, context=b, lowest=four.min(), **{f"lowest_{k}": v.min() for k, v in zip(LIFTS, four)}, **{f"chance {k}": v for k, v in zip(t.names, 100 * hit / n)}, **{f"lift {k}": v for k, v in zip(t.names, four[0])},
                                  **{f"moves {k}": v for k, v in zip(t.names, many)}, share_of_time=100 * on.sum() / m.known.sum(), share_of_big=100 * in_big.sum() / len(c.row)))
                rows.append(in_big)
    table = pd.DataFrame(lines)
    order = np.argsort(-table.lowest.to_numpy(), kind="stable")
    best, seen = np.zeros(len(table), bool), np.zeros(len(c.row), bool)
    for i in order:
        if best.sum() < TEN and (table.time[i], table.context[i]) != (ANY, ANY) and 2 * (rows[i] & seen).sum() < rows[i].sum():
            best[i], seen = True, seen | rows[i]
    return table.assign(BEST=best).iloc[order].reset_index(drop=True)


def way_in_best(t, m, minutes, s, best, limit=BIG):
    """Every sign inside each of the ten best times, when it has 25 separate moves in every epoch there. Most of these are among the combinations as well, so no new ceiling is needed."""
    c, lines = case(t, m, minutes, limit), []
    for _, line in best[best.BEST].iterrows():
        on = np.ones(len(t.clock), bool) if line.time == ANY else s.time[line.time]
        on = on & (np.ones(len(t.clock), bool) if line.context == ANY else np.asarray(s.context[line.context], bool))
        for k, v in s.sides.items():
            call = np.where(on[c.row], v[c.row], 0)
            if min(len(np.unique(c.move[(call != 0) & (c.epoch == e)])) for e in range(4)) >= LEAST:
                told_ = page(t, c, call.astype(float))
                lines += [dict(time=line.time, context=line.context, sign=k, epoch=e, **v_) for e, v_ in told_.items()]
    return pd.DataFrame(lines)


def anatomy(t, m, minutes, note, close):
    """What the big moves were: how many, how large, which way, how soon, and what the note did meanwhile. The note beside the move is no forecast."""
    out = {}
    for limit in (BIG, EXTREME):
        c = case(t, m, minutes, limit)
        beside = np.sign(note[m.end[c.row]] - note[c.row]) * c.side
        early = {k: (close[np.minimum(c.row + k // 5, m.end[c.row])] - close[c.row]) / m.usd[c.row] for k in (5, 15, 30)}
        for e, name in enumerate(t.names):
            k, here = c.epoch == e, m.known & (t.epoch[np.maximum(t.week, 0)] == e)
            b = beside[k & np.isfinite(beside) & (beside != 0)]
            up = c.side[k] > 0
            first = {way: len(np.unique(c.move[k & (c.side == w)])) for way, w in (("up", 1), ("down", -1))}
            out[f"{minutes} min over {limit:g} ATR {name}"] = dict(starts=int(here.sum()), big=int(k.sum()), chance=round(100 * k.sum() / here.sum(), 2), separate_moves=sum(first.values()), separate_up=first["up"], separate_down=first["down"], a_week=round(sum(first.values()) / (t.epoch == e).sum(), 2), up=round(100 * up.mean(), 1),
                                                                   middle_usd=round(float(np.median(np.abs(m.usd[c.row[k]]))), 2), middle_percent=round(float(np.median(np.abs(m.usd[c.row[k]]) / close[c.row[k]]) * 100), 3), done_after={f"{j} min": round(100 * float(np.median(v[k])), 1) for j, v in early.items()},
                                                                   note_went_the_same_way=round(50 + 50 * float(b.mean()), 1) if len(b) else None)
    return out


# The run


def codes(s):
    """Every combination: one sign at a time of day in a context, or two signs that agree with one of the two. Two signs take every time and four of the contexts.
    The side alone is also tried in each hour."""
    sides = [k for k in s.sides]
    times, states = [ANY, *(k for k in s.time if k not in NOT_IN_COMBINATIONS)], [ANY, *(k for k in s.context if k not in NOT_IN_COMBINATIONS)]
    out = [(i, -1, 1, a, b) for i in range(len(sides)) for a in range(len(times)) for b in range(len(states)) if a or b]
    up = sides.index("UP")
    out += [(up, -1, 1, len(times) + h, 0) for h in range(len(HOURS)) if HOURS[h] in s.time]
    times += [k for k in HOURS if k in s.time]
    third = [*((a, 0) for a in range(len(times)) if times[a] not in HOURS), *((0, states.index(k)) for k in s.with_two)]
    out += [(i, j, way, a, b) for i in range(len(sides)) for j in range(i + 1, len(sides)) if up not in (i, j) for way in (1, -1) for a, b in third]
    return sides, times, states, np.array(out, np.int64)


def told(code, sides, times, states, reads=1):
    """The name says the way: A AGAINST B is A while B points the other way, and OPPOSITE OF is the way that was right when it is not the usual reading."""
    i, j, way, a, b = code
    first = "DOWN" if sides[i] == "UP" and reads < 0 else sides[i]
    sign = first if j < 0 else f"{first} {'WITH' if way > 0 else 'AGAINST'} {sides[j]}"
    return " & ".join(x for x in (f"OPPOSITE OF ({sign})" if reads < 0 and sides[i] != "UP" else sign, times[a], states[b]) if x != ANY)


def combinations(t, c, s, listed):
    sides, times, states, code = listed
    one = np.stack([s.sides[k][c.row] for k in sides])
    everywhere = np.ones(len(c.row), bool)
    time_ = np.stack([everywhere if k == ANY else s.time[k][c.row] for k in times])
    context = np.stack([everywhere if k == ANY else np.asarray(s.context[k], bool)[c.row] for k in states])
    n, hit, call, many, went = _combine(one, one, time_, context, code, c.side, c.week, c.epoch, c.move, len(t.epoch), int(c.move.max()) + 1)
    return Sums(n, hit, call), many, went


def field_calls(c, x):
    """Each field as its place among the big starts of its epoch, from -1 to 1. Points are then half as far from 0 as the AUC is from 50, when ups and downs are as many."""
    out, there = np.zeros((len(x.columns), len(c.row))), np.zeros((len(x.columns), len(c.row)), bool)
    for i, k in enumerate(x):
        v = x[k].to_numpy(float)[c.row]
        for e in range(4):
            here = np.flatnonzero((c.epoch == e) & np.isfinite(v))
            if len(here):
                out[i, here] = 2 * (pd.Series(v[here]).rank().to_numpy() - 0.5) / len(here) - 1
                there[i, here] = True
    return out, there


def auc(v, yes):
    """Chance that the value is higher where `yes`. Ties count half."""
    ok = np.isfinite(v)
    r, yes = pd.Series(v[ok]).rank().to_numpy(), yes[ok]
    a = int(yes.sum())
    return float((r[yes].sum() - a * (a + 1) / 2) / (a * (len(r) - a))) if 0 < a < len(r) else np.nan


def unseen(groups, on, coin=None, few=25, names=EPOCHS):
    """The 20 best tries of three epochs, and what they gave in the fourth, in points over luck. With `coin` for each draw."""
    out = {name: [] for name in names}
    for a in range(0, 1 if coin is None else coin.shape[1], few):
        made = [[score(s, every, ups, e, None if coin is None else coin[e, a : a + few]) for e in on] for s, every, ups in groups]
        p, z = (np.concatenate([np.stack([one[i] for one in g]).astype(np.float32) for g in made], 1) for i in (0, 1))
        for e, name in enumerate(names):
            others = [k for k in range(4) if k != e]
            low = np.concatenate([z[others].min(0), (-z[others]).min(0)])
            top = np.argpartition(-low, BEST, axis=0)[:BEST]
            got = np.take_along_axis(np.concatenate([p[e], -p[e]]), top, 0)
            out[name].append(got.mean(0))
    return {k: np.concatenate(v) for k, v in out.items()}


def study(t, s, m, real=True, draws=DRAWS, few=FEW):
    """The three families: fields, signs alone, and combinations. `real` false gives only counts and ceilings."""
    on, weeks = epochs_of(t), len(t.epoch)
    cases = {(w, size): case(t, m[w], w, size) for w, size in SETS}
    out, tables, few_moves = {}, {}, {}
    kept = {"FIELDS": [], "SIGNS": [], "COMBINATIONS": []}
    for key, c in cases.items():
        every, ups = totals(c, weeks)
        calls, there = field_calls(c, s.fields)
        many = np.stack([[len(np.unique(c.move[h & (c.epoch == e)])) for e in range(4)] for h in there])
        a = plain_sums(c, calls, weeks, there)
        signs_ = np.stack([s.sides[k][c.row] for k in s.sides])
        b = plain_sums(c, signs_.astype(float), weeks)
        many_b = np.stack([[len(np.unique(c.move[(h != 0) & (c.epoch == e)])) for e in range(4)] for h in signs_])
        for family, x, moves_, names in (("FIELDS", a, many, list(s.fields)), ("SIGNS", b, many_b, list(s.sides))):
            use = enough(x, moves_, on, t.least_weeks) & np.array([k != "UP" for k in names])  # always up has no points to win
            few_moves[f"{family} {key[0]} {key[1]:g}"] = [n for n, u in zip(names, use) if not u and n != "UP"]
            went = np.stack([np.bincount(c.epoch[h != 0], c.side[h != 0], 4) for h in signs_]) if family == "SIGNS" else np.zeros((len(names), 4))
            kept[family].append((key, Sums(*(v[use] for v in x)), every, ups, [n for n, u in zip(names, use) if u], moves_[use], went[use]))
    listed = codes(s)
    out["TOO_FEW"] = few_moves
    for w in WINDOWS:
        c = cases[w, BIG]
        x, moves_, went = combinations(t, c, s, listed)
        use = enough(x, moves_, on, t.least_weeks)
        kept["COMBINATIONS"].append(((w, BIG), Sums(*(v[use] for v in x)), *totals(c, weeks), listed[3][use], moves_[use], went[use]))
    for family, groups in kept.items():
        bare = [g[1:4] for g in groups]
        best, many = luck(bare, on, few if family == "COMBINATIONS" else draws, {"FIELDS": 101, "SIGNS": 202, "COMBINATIONS": 303}[family])
        ceiling = float(np.percentile(best, PERCENT))
        out[family] = dict(tries=2 * sum(len(g[1].n) for g in groups), ceiling=round(ceiling, 4), over_luck_in_all_epochs_by_luck=dict(mean=round(float(many.mean()), 1), top_5_percent=round(float(np.percentile(many, 95)), 1)))
        lines = []
        for key, x, every, ups, names, moves_, went in groups if real else ():
            low = lowest(x, every, ups, on)[:, :, 0]
            way = np.where(low[0] >= low[1], 1, -1)
            p = np.stack([score(x, every, ups, e)[0][:, 0] for e in on], 1)
            n, hit, call = (np.stack([v[:, e].sum(1) for e in on], 1).astype(float) for v in x)
            for i, name in enumerate(names):
                line = dict(window=key[0], limit=key[1], name=name if family == "FIELDS" else told((list(s.sides).index(name), -1, 1, 0, 0) if family == "SIGNS" else name, *listed[:3], way[i]), way=int(way[i]), score=float(low[:, i].max()), STABLE=bool(low[:, i].max() > max(ceiling, 0)))
                if family == "FIELDS":  # the same number as the AUC, of the big moves that went up against those that went down
                    line |= {f"auc {k}": auc(s.fields[name].to_numpy(float)[cases[key].row[cases[key].epoch == e]], cases[key].side[cases[key].epoch == e] > 0) for e, k in enumerate(t.names)}
                else:
                    line |= {"of": name if family == "SIGNS" else told(name, *listed[:3])}
                    line |= {f"right {k}": 50 + 50 * way[i] * hit[i, e] / n[i, e] for e, k in enumerate(t.names)}
                    up, down = (n[i] + way[i] * call[i]) / 2, (n[i] - way[i] * call[i]) / 2  # how often it said up and down
                    good_up, good_down = (way[i] * hit[i] + went[i]) / 2, (way[i] * hit[i] - went[i]) / 2
                    for title, of, good in (("up_right", up, good_up), ("down_right", down, good_down)):
                        line |= {f"{title} {k}": 50 + 50 * good[e] / of[e] if of[e] else np.nan for e, k in enumerate(t.names)}
                line |= {f"points {k}": way[i] * p[i, e] for e, k in enumerate(t.names)} | dict(lowest_points=float((way[i] * p[i]).min())) | {f"moves {k}": int(moves_[i, e]) for e, k in enumerate(t.names)}
                lines.append(line | ({f"c{q}": int(v) for q, v in enumerate(name)} if family == "COMBINATIONS" else {}))
        if real:
            tables[family] = pd.DataFrame(lines).sort_values("score", ascending=False, ignore_index=True)
            out[family] |= dict(stable=int(tables[family].STABLE.sum()), best_score=round(float(tables[family].score.iloc[0]), 4), over_luck_in_all_epochs=int((tables[family].score > 0).sum()))
    groups = [g[1:4] for g in kept["COMBINATIONS"]]
    by_luck = unseen(groups, on, coins(weeks, few, 505), names=t.names)
    out["UNSEEN"] = {k: dict(by_luck=interval(v)) for k, v in by_luck.items()}
    if real:
        for k, v in unseen(groups, on, names=t.names).items():
            out["UNSEEN"][k]["points"] = round(float(v[0]), 2)
        mean = np.mean([v for v in by_luck.values()], 0)
        out["UNSEEN"]["MEAN"] = dict(points=round(float(np.mean([out["UNSEEN"][k]["points"] for k in t.names])), 2), by_luck=interval(mean))
    return out, tables, cases, listed


def call_of(s, listed, line):
    """The sign of a combination on every bar, turned if it is read the opposite way."""
    sides, times, states, _ = listed
    i, j, way, a, b = (int(line[f"c{q}"]) for q in range(5))
    out = s.sides[sides[i]].copy()
    if j >= 0:
        out[s.sides[sides[j]] * way != out] = 0
    for k, of in ((times[a], s.time), (states[b], s.context)):
        if k != ANY:
            out[~np.asarray(of[k], bool)] = 0
    return out * np.int8(line["way"])


def finds(s, listed, table, cases, most=400):
    """Which find each stable combination belongs to: an earlier one when over half of its big starts, same bar and same side, are in the first row of that find."""
    first, out = [], {}
    for i, line in table[table.STABLE].head(most).iterrows():
        row = cases[line.window, BIG].row
        call = call_of(s, listed, line)[row]
        own = set((row[call != 0] * call[call != 0].astype(np.int64)).tolist())
        out[i] = next((k for k, there in enumerate(first) if 2 * len(own & there) > len(own)), len(first))
        if out[i] == len(first):
            first.append(own)
    return pd.Series(out, dtype=float).reindex(table.index)


def field_table(t, s, m, cases):
    """Every field: the middle value before big moves, in quiet and otherwise, how well it tells when (AUC of big against the rest, and against quiet) and which way (AUC of up against
    down)."""
    epoch, lines = t.epoch[np.maximum(t.week, 0)], []
    for (w, limit), c in cases.items():
        big = np.zeros(len(t.clock), bool)
        big[c.row] = True
        for e, name in enumerate(t.names):
            here = np.flatnonzero(m[w].known & (epoch == e))
            calm = np.flatnonzero(m[w].known & (epoch == e) & (np.abs(np.nan_to_num(m[w].size)) < QUIET))
            against = np.r_[calm, c.row[c.epoch == e]]
            for k in s.fields:
                v = s.fields[k].to_numpy(float)
                lines.append(dict(window=w, limit=limit, epoch=name, field=k, middle_big=float(np.nanmedian(v[c.row[c.epoch == e]])) if np.isfinite(v[c.row[c.epoch == e]]).any() else np.nan, middle_rest=float(np.nanmedian(v[here][~big[here]])) if np.isfinite(v[here]).any() else np.nan, middle_quiet=float(np.nanmedian(v[calm])) if np.isfinite(v[calm]).any() else np.nan,
                                  tells_when=auc(v[here], big[here]), tells_from_quiet=auc(v[against], big[against]), tells_way=auc(v[c.row[c.epoch == e]], c.side[c.epoch == e] > 0)))
    return pd.DataFrame(lines)


def together(t, fields, back, m, minutes, keep=None):
    """All fields at once in small trees: learn on three epochs and try on the fourth, and learn only on the epochs before. WHEN is a big move or not. WAY is up or down, learned
    on big moves with every one also upside down, so a rising market is not a habit. `back` is the fields of the same moments with the market upside down.

    Each epoch teaches the trees that are tried on the others, so the four are not independent and have no interval together. ONLY_BEFORE has one, over the last three epochs.
    The trees have found a way only when all four are over 0 and the 97.5 percent interval of ONLY_BEFORE is. For the last epoch the two are the same trees. `keep` gets the points of
    each start."""
    import lightgbm

    c, x, back = case(t, m[minutes], minutes, BIG), fields.astype("float32"), back.astype("float32")[list(fields)]
    big, epoch, week = np.zeros(len(t.clock), bool), t.epoch[np.maximum(t.week, 0)], np.maximum(t.week, 0)
    big[c.row] = True
    known, slot, out, kept = np.flatnonzero(m[minutes].known), half_hours(t), {}, {"OTHER_THREE": [], "ONLY_BEFORE": []}
    for e, name in enumerate(t.names):
        for how, learn in (("OTHER_THREE", [k for k in range(4) if k != e]), ("ONLY_BEFORE", list(range(e)))):
            if not learn:
                continue
            if how == "ONLY_BEFORE" and e == len(t.names) - 1:
                out[f"{how} {name}"] = out[f"OTHER_THREE {name}"]
                kept[how].append(kept["OTHER_THREE"][-1])
                continue
            a, b = known[np.isin(epoch[known], learn)], known[epoch[known] == e]
            a = a[::6]
            chance = lightgbm.LGBMClassifier(**TREES).fit(x.iloc[a], big[a]).predict_proba(x.iloc[b])[:, 1]
            n, hit = np.bincount(slot[a], minlength=48), np.bincount(slot[a], big[a], minlength=48)
            clock = (hit / np.maximum(n, 1))[slot[b]]
            r, q = c.row[np.isin(c.epoch, learn)], c.row[c.epoch == e]
            side = np.sign(m[minutes].size)
            way = lightgbm.LGBMClassifier(**TREES).fit(pd.concat([x.iloc[r], back.iloc[r]]), np.r_[side[r] > 0, side[r] < 0])
            lean = lambda i: way.predict_proba(x.iloc[i])[:, 1] - way.predict_proba(back.iloc[i])[:, 1]  # noqa: E731
            on_big, top = lean(q), b[chance >= np.quantile(chance, 0.95)]
            base = side[q].mean()
            points = 50 * np.sign(on_big) * (side[q] - base)
            sure = np.abs(on_big) >= np.quantile(np.abs(on_big), 0.8)
            on_top = np.sign(lean(top)) * np.where(big[top], side[top], 0)
            out[f"{how} {name}"] = dict(when_auc=round(auc(chance, big[b]), 4), when_auc_of_clock_alone=round(auc(clock, big[b]), 4), usual_chance=round(100 * big[b].mean(), 2), chance_in_most_likely_5_percent=round(100 * big[top].mean(), 2), share_of_big_in_them=round(100 * big[top].sum() / big[b].sum(), 1),
                                        way_right=round(float(50 + 50 * (np.sign(on_big) * side[q]).mean()), 2), way_points=round(float(points.mean()), 2), way_points_95=interval_of_mean(points, week[q]), way_right_surest_fifth=round(float(50 + 50 * (np.sign(on_big) * side[q])[sure].mean()), 2),
                                        way_points_surest_fifth=round(float(points[sure].mean()), 2), way_points_surest_fifth_95=interval_of_mean(points[sure], week[q][sure]), in_most_likely_5_percent=dict(big_right=round(100 * float((on_top > 0).mean()), 2), big_wrong=round(100 * float((on_top < 0).mean()), 2)))
            kept[how].append((points, week[q], points[sure], week[q][sure]))
    if keep is not None:
        keep |= kept
    for name, (i, j) in (("way_points", (0, 1)), ("way_points_surest_fifth", (2, 3))):
        out[f"OTHER_THREE ALL {name}"] = dict(points=round(float(np.concatenate([k[i] for k in kept["OTHER_THREE"]]).mean()), 2))
        v, w = (np.concatenate([k[q] for k in kept["ONLY_BEFORE"]]) for q in (i, j))
        out[f"ONLY_BEFORE ALL {name}"] = dict(points=round(float(v.mean()), 2), points_95=interval_of_mean(v, w), points_97_5=interval_of_mean(v, w, 97.5))
    out["FOUND_A_WAY"] = bool(min(out[f"OTHER_THREE {k}"]["way_points"] for k in t.names) > 0 and out["ONLY_BEFORE ALL way_points"]["points_97_5"][0] > 0)
    return out


def coin_bars(bars, seed):
    """The same bars, each as large as it was, but a coin says whether it went up or down."""
    rng = np.random.default_rng(seed)
    p = {k: np.log(bars[k].to_numpy(float)) for k in ("open", "high", "low", "close")}
    before = np.r_[p["open"][0], p["close"][:-1]]
    way = rng.choice((-1.0, 1.0), len(before))
    off = {k: (v - before) * way for k, v in p.items()}
    off["high"], off["low"] = np.maximum(off["high"], off["low"]), np.minimum(off["high"], off["low"])
    start = before[0] + np.r_[0, np.cumsum(off["close"])[:-1]]
    return pd.DataFrame(dict(time=bars.time, **{k: np.exp(start + v) for k, v in off.items()}, volume=bars.volume))


def prepare(bars=None, start=START):
    t = tape(data.load(lead.SEALED_FROM, "2010-01-01")[["time", "open", "high", "low", "close", "volume"]] if bars is None else bars, start)
    m = {w: moves(t, w) for w in WINDOWS}
    return t, m, state.read(t, m[60].known)


def table_of_tries(tables):
    """Mean points of every sign as it is read, which is 0 when there is nothing to find."""
    return {k: round(float(v[[q for q in v if q.startswith("points ")]].mul(v.way, axis=0).to_numpy().mean()), 3) for k, v in tables.items()}


def short(found, tables):
    """One line for a coin market."""
    points = table_of_tries(tables)
    return json.dumps({k: {q: v[q] for q in ("ceiling", "best_score", "stable", "over_luck_in_all_epochs")} | dict(mean_points=points[k]) for k, v in found.items() if "ceiling" in v} | {"unseen": found["UNSEEN"]["MEAN"]})


def shares(t, m, s):
    """How often each time, context and sign is there. Nothing about what came after."""
    epoch = t.epoch[np.maximum(t.week, 0)]
    print("limits", json.dumps({k: np.round(v, 3).tolist() for k, v in s.cuts.items()}))
    for name, group in (("TIME", s.time), ("CONTEXT", s.context), ("SIGN", s.sides)):
        for k, v in group.items():
            print(f"{name:8}{k:28}", " ".join(f"{100 * (np.asarray(v) != 0)[m[60].known & (epoch == e)].mean():6.2f} %" for e in range(4)))


def tell(t, m, s, found, tables, cases, listed, folder, began, turn=state.turned, trees=True):
    """Everything that is told of the real moves, in files."""
    close, note = t.bars.close.to_numpy(float), lead.note_seen(t)
    result = dict(plan=__doc__, found=found, cuts=s.cuts, anatomy={}, together={}, signs={}, signs_on_all_starts={}, combinations={}, combinations_on_all_starts={})
    for w in WINDOWS:
        result["anatomy"] |= anatomy(t, m[w], w, note, close)
        for limit in (BIG, EXTREME):
            c = cases[w, limit]
            when(t, m[w], s.time | s.context, limit, w).to_csv(folder / f"WHEN_{w}_{limit:g}.csv", index=False)
            hours(t, m[w], limit, w).to_csv(folder / f"HOURS_{w}_{limit:g}.csv", index=False)
            result["signs"] |= {f"{k} | {w} | {limit:g}": page(t, c, v[c.row].astype(float)) for k, v in s.sides.items()}
        best = best_times(t, m[w], w, s)
        best.to_csv(folder / f"BEST_TIMES_{w}.csv", index=False)
        way_in_best(t, m[w], w, s, best).to_csv(folder / f"WAY_IN_BEST_{w}.csv", index=False)
        result["signs_on_all_starts"] |= {f"{k} | {w}": whole(t, m[w], v) for k, v in s.sides.items()}
        print("window", w, "counted, seconds", round(time.time() - began), flush=True)
        if trees:
            result["together"][w] = together(t, s.fields, turn(s.fields), m, w)
            print("window", w, "trees, seconds", round(time.time() - began), flush=True)
    tables["COMBINATIONS"]["find"] = finds(s, listed, tables["COMBINATIONS"], cases)
    top = tables["COMBINATIONS"]
    for _, line in pd.concat([top.head(60), top.sort_values("lowest_points", ascending=False).head(60)]).drop_duplicates(["window", "name"]).iterrows():
        v, c, key = call_of(s, listed, line), cases[line.window, BIG], f"{line['name']} | {line.window}"
        result["combinations"][key], result["combinations_on_all_starts"][key] = page(t, c, v[c.row].astype(float)), whole(t, m[line.window], v)
    field_table(t, s, m, cases).to_csv(folder / "FIELDS.csv", index=False)
    for k, v in tables.items():
        v.to_parquet(folder / f"{k}.parquet")
    result |= dict(source=checked.code(), seconds=round(time.time() - began))
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    print("seconds", result["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--coins", type=int, default=0, help="this many coin tapes. With --out one of them in full")
    parser.add_argument("--first", type=int, default=0, help="first seed of --coins")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if not (a.rehearse or a.coins or a.out) or (a.rehearse and (a.coins or a.out)) or (a.out and a.coins > 1):
        parser.error("choose --rehearse, --coins or --out. Only --coins 1 goes with --out")
    began, coin = time.time(), data.load(lead.SEALED_FROM, "2010-01-01")[["time", "open", "high", "low", "close", "volume"]] if a.coins else None
    if a.coins and not a.out:
        for seed in range(a.first, a.first + a.coins):
            t, m, s = prepare(coin_bars(coin, seed))
            found, tables, *_ = study(t, s, m, draws=500, few=250)
            print(seed, short(found, tables), round(time.time() - began), flush=True)
        return
    if a.out:
        a.out.mkdir()
    t, m, s = prepare(coin_bars(coin, a.first) if a.coins else None)
    need(t.bars.time.iloc[-1] < lead.SEALED_FROM, "SEALED_PRICES")
    print("bars", len(t.clock), "last", t.bars.time.iloc[-1], "seconds", round(time.time() - began), flush=True)
    shares(t, m, s)
    found, tables, cases, listed = study(t, s, m, real=a.out is not None)
    print(json.dumps(found, indent=1), "seconds", round(time.time() - began), flush=True)
    if a.out:
        tell(t, m, s, found, tables, cases, listed, a.out, began)


if __name__ == "__main__":
    main()
