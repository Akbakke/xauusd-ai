"""How large is the next hour in gold, and is it one clean way? Size only: which way is never asked.

START     T, the open time of bar `at`. P0 is its open. All that is known at T comes from the bars up to `at - 1`, and the H1 ATR is the one of that bar
WINDOW    the hour from every full and half hour (LONG, 12 bars), and what is left of that hour when its first five minutes are over (SHORT, 11 bars from five past)
DOMINANT  the longer of the two ways from P0, OPPOSITE the shorter, SIZE both together, the highest minus the lowest. All in H1 ATR
CLEAN     1 when DOMINANT is at least FAR and OPPOSITE is under NEAR. Both are of the whole window, so it does not matter which came first
REACH     the highest minus the lowest over P0, a share of the price, with no ATR in it
COIN      the same window, each bar as large as it was, where a coin says whether it went up or down. What is left is what the size of the bars gives by itself
SWAPPED   the null market: each week gets the answers of another week of its epoch at the same place in the week. The clock knows as much as before, the state of the market nothing,
          and the dates of releases nothing either, since a week with CPI gets the answers of any week

A start counts only when the bar before it ended at T, the last bar of the window is there, and no more than one bar between is missing. So no window runs into a closed market.
"""

import numba
import numpy as np
import pandas as pd

from gx1.data import need

FAR, NEAR, LONG, SHORT = 1.5, 0.5, 12, 11  # H1 ATR, H1 ATR, M5 bars, M5 bars
ZONE, SEVEN = "America/New_York", pd.Timedelta("7h")  # 17:00 in New York becomes midnight, so Sunday evening is part of Monday
FIVE, HALF_HOUR, WEEK = 5 * 60 * 10**9, 30 * 60 * 10**9, 7 * 24 * 60  # nanoseconds, nanoseconds, minutes
OUTCOME = ["size", "dominant", "opposite", "reach", "clean"]


def _local(time):
    """New York wall clock without a zone."""
    return pd.DatetimeIndex(time).tz_convert(ZONE).tz_localize(None)


def _window(opened, at, length):
    """For each start and each five minutes of its window: the row of the bar, and whether there is one."""
    want = opened[at][:, None] + np.arange(LONG) * FIVE
    row = np.minimum(np.searchsorted(opened, want), len(opened) - 1)
    return row, (opened[row] == want) & (np.arange(LONG) < length[:, None])


def rows(bars, atr):
    """One line per start, sorted by T. `atr` is that of each bar when it closes."""
    opened, atr = pd.DatetimeIndex(bars.time).as_unit("ns").asi8, np.asarray(atr, float)
    need(len(atr) == len(opened) and (np.diff(opened) > 0).all(), "BARS_IN_ORDER")
    start, high, low, close = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    need(np.isfinite([start, high, low, close]).all(), "PRICES")  # a bar with no price would give CLEAN 0 and not a word
    at = np.flatnonzero(np.isin(opened % HALF_HOUR, (0, FIVE)))
    at = at[at > 0]
    length = np.where(opened[at] % HALF_HOUR == 0, LONG, SHORT)
    row, there = _window(opened, at, length)
    known = atr[at - 1]
    keep = (opened[at - 1] == opened[at] - FIVE) & there[np.arange(len(at)), length - 1] & (there.sum(1) >= length - 1) & np.isfinite(known) & (known > 0)
    at, length, row, there, known = at[keep], length[keep], row[keep], there[keep], known[keep]
    p0, highest, lowest = start[at], np.where(there, high[row], -np.inf).max(1), np.where(there, low[row], np.inf).min(1)
    up, down = (highest - p0) / known, (p0 - lowest) / known
    dominant, opposite = np.maximum(up, down), np.minimum(up, down)
    time = pd.DatetimeIndex(opened[at], tz="UTC")
    day, year = (_local(time) + SEVEN).floor("D"), _local(time).year.to_numpy()
    return pd.DataFrame(dict(at=at.astype(np.int64), bars=length.astype(np.int64), time=time, end=pd.DatetimeIndex(opened[at] + length * FIVE, tz="UTC"),
                             size=(highest - lowest) / known, dominant=dominant, opposite=opposite, reach=(highest - lowest) / p0, clean=((dominant >= FAR) & (opposite < NEAR)).astype(float),
                             week=day - pd.to_timedelta(day.dayofweek, unit="D"), year=year.astype(np.int64), epoch=np.select([year < 2011, year <= 2021, year <= 2024], [-1, 0, 1], 2)))


def paths(bars, atr, rows):
    """Open, high, low and close of every bar of every window from P0 in H1 ATR, and whether the bar is there. Zero where it is not."""
    at = rows["at"].to_numpy()
    row, there = _window(pd.DatetimeIndex(bars.time).as_unit("ns").asi8, at, rows["bars"].to_numpy())
    price = np.stack([bars[k].to_numpy(float) for k in ("open", "high", "low", "close")], 1)
    path = (price[row] - price[at, 0][:, None, None]) / np.asarray(atr, float)[at - 1][:, None, None]
    path[~there] = 0.0
    return path, there


# The coin


@numba.njit
def _mixed(x):
    """One step of splitmix64: any change in `x` changes about half of the bits."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@numba.njit
def _bits(seed, row, draw):
    """The coins of one draw. They depend on these three numbers only, so the answer is the same on any number of threads."""
    return _mixed(_mixed(_mixed(np.uint64(seed)) + np.uint64(row)) + np.uint64(draw + 1) * np.uint64(0x9E3779B97F4A7C15))


@numba.njit
def _tossed(path, there, bits):
    """Highest and lowest of one window when every bar whose bit is set goes the other way. A bar begins where the last one ended, the first at P0."""
    was, now, high, low = 0.0, 0.0, 0.0, 0.0
    for j in range(len(path)):
        if there[j]:
            way = -1.0 if (bits >> np.uint64(j)) & np.uint64(1) else 1.0
            one, two = now + (path[j, 1] - was) * way, now + (path[j, 2] - was) * way
            high, low = max(high, one, two), min(low, one, two)
            was, now = path[j, 3], now + (path[j, 3] - was) * way
    return high, low


@numba.njit(parallel=True)
def coin(path, there, draws=200, seed=23):
    """For each window the share of draws that is CLEAN, and the mean SIZE."""
    clean, size = np.empty(len(path)), np.empty(len(path))
    for i in numba.prange(len(path)):
        many, total = 0, 0.0
        for d in range(draws):
            high, low = _tossed(path[i], there[i], _bits(seed, i, d))
            many += max(high, -low) >= FAR and min(high, -low) < NEAR
            total += high - low
        clean[i], size[i] = many / draws, total / draws
    return clean, size


# The null market


def swapped(rows, seed):
    """The same starts with the answers of another week: same epoch, weekday and New York clock. Every week is given away once. A start with no partner is left out,
    and the lines are numbered anew (`at` tells which are left). A week over New Year between two epochs is two weeks here."""
    week, epoch = rows.week.to_numpy(), rows.epoch.to_numpy()
    new = np.r_[True, (week[1:] != week[:-1]) | (epoch[1:] != epoch[:-1])]
    unit, of, rng = np.cumsum(new) - 1, epoch[new], np.random.default_rng(seed)
    giver = np.full(len(of), -1)
    for e in np.unique(of):
        ring = rng.permutation(np.flatnonzero(of == e))
        if len(ring) > 1:
            giver[ring] = np.roll(ring, 1)
    place = ((_local(rows.time) + SEVEN - pd.DatetimeIndex(week)) // pd.Timedelta("1min")).to_numpy()
    first = pd.Series(np.arange(len(rows)), unit * WEEK + place)
    take = first[~first.index.duplicated()].reindex(giver[unit] * WEEK + place).to_numpy()
    there = np.isfinite(take)
    out = rows[there].reset_index(drop=True)
    out[OUTCOME] = rows[OUTCOME].to_numpy()[take[there].astype(int)]
    return out
