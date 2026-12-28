"""The setups. Each rule says at which bar closes it wants to buy. Selling is the same rule on the mirrored chart.

To add one, write a function that takes a Market and returns True or False per bar, and list it with @setup:

    @setup("MY_SETUP", "TREND", number=3)
    def my_setup(m, number):
        return (m.close > m.day_high) & turns_up(m)

`unit` is the last closed H1 ATR14. A rule may only look at the bar itself and at earlier ones.
"""

import numba
import numpy as np
import pandas as pd

from gx1.setups.market import DAY_TURN, LONDON_OPEN, METALS_OPEN, SHARES_OPEN

RULES = {}  # name -> (family, uses session clocks, function, settings)
NOON, CLEAR = 12 * 60, 0.1  # a break or a stab counts from 0.1 unit


def setup(name, family, clock=False, **settings):
    def add(rule):
        if name in RULES:
            raise ValueError("SETUP_NAME_TAKEN_" + name)
        RULES[name] = family, clock, rule, settings
        return rule
    return add


def back(x, n=1):
    return pd.Series(x).shift(n).to_numpy()


def highest(x, n):
    return pd.Series(x).rolling(n).max().to_numpy()


def lowest(x, n):
    return pd.Series(x).rolling(n).min().to_numpy()


def turns_up(m, bars=1):
    """A clear rejection of lower prices: rises, closes in its upper third and over the bar before, at least 0.2 unit tall."""
    o, h, low = back(m.open, bars - 1), highest(m.high, bars), lowest(m.low, bars)
    return (m.close > o) & (m.close >= h - (h - low) / 3) & (m.close > back(m.close, bars)) & (h - low >= 0.2 * m.unit)


# 1. Stop hunts and false breaks


@numba.njit
def _sweep(low, close, level, unit, bars, depth):
    out, start, deepest = np.zeros(len(close), np.bool_), -1, 0.0
    for i in range(1, len(close)):
        if start >= 0 and level[i] != level[start]:  # new level, or outside the hours
            start = -1
        if start < 0 and low[i] < level[i] and close[i - 1] >= level[i]:
            start, deepest = i, low[i]
        if start >= 0:
            deepest = min(deepest, low[i])
            if close[i] > level[i]:
                out[i], start = level[i] - deepest >= depth * unit[i], -1
            elif i - start + 1 >= bars:
                start = -1
    return out


@setup("DAY_SWEEP", "SWEEP", bars=6, depth=0.0)
@setup("DAY_SWEEP_DEEP", "SWEEP", bars=6, depth=0.25)
def day_sweep(m, bars, depth):
    """Under yesterday's low, and back over it within `bars` bars."""
    return _sweep(m.low, m.close, m.day_low, m.unit, bars, depth)


@setup("ASIA_SWEEP", "SWEEP", clock=True, bars=6, depth=0.0)
def asia_sweep(m, bars, depth):
    """The same with Asia's low, from London's opening until metals open in New York."""
    return _sweep(m.low, m.close, np.where((m.london >= LONDON_OPEN) & (m.ny < METALS_OPEN), m.asia_low, np.nan), m.unit, bars, depth)


@setup("LONDON_SWEEP", "SWEEP", clock=True, bars=6, depth=0.0)
def london_sweep(m, bars, depth):
    """The same with London's low, from 08:20 until noon in New York."""
    return _sweep(m.low, m.close, np.where((m.ny >= METALS_OPEN) & (m.ny < NOON), m.london_low, np.nan), m.unit, bars, depth)


@setup("ROUND_25", "SWEEP", step=25)
@setup("ROUND_50", "SWEEP", step=50)
def round_number(m, step):
    """One bar stabs under a round price from above, and leaves a wick over twice its body."""
    body = np.minimum(m.open, m.close)
    level = (np.ceil(body / step) - 1) * step  # strictly under the body
    return (level - m.low >= CLEAR * m.unit) & (body - m.low > 2 * np.abs(m.close - m.open))


# 2. Breakouts


def first_break(m, high, low, open_):
    """The first clear close outside the range that day, on either side. True when it is upwards."""
    up, down = open_ & (m.close > high + CLEAR * m.unit), open_ & (m.close < low - CLEAR * m.unit)
    seen = pd.Series(up | down).groupby(m.day).cumsum().to_numpy()
    return up & (seen == 1)


@setup("ASIA_BREAK", "BREAKOUT", clock=True, narrow=None)
@setup("ASIA_BREAK_NARROW", "BREAKOUT", clock=True, narrow=1.3)
@setup("ASIA_BREAK_QUIET", "BREAKOUT", clock=True, narrow="median")
def asia_break(m, narrow):
    """Out of Asia's range between 08:00 and 11:30 in London. Narrow: in units, or under the median of the last 20 days."""
    hit = first_break(m, m.asia_high, m.asia_low, (m.london >= LONDON_OPEN) & (m.london < LONDON_OPEN + 210))
    size = (m.asia_high - m.asia_low) / m.unit
    if narrow == "median":
        daily = pd.Series(m.asia_high - m.asia_low).groupby(m.day).last()  # yesterday and before only
        return hit & (m.asia_high - m.asia_low < daily.rolling(20, min_periods=15).median().shift().to_numpy()[m.day])
    return hit if narrow is None else hit & (size < narrow)


@setup("SHARES_ORB_15", "BREAKOUT", clock=True, start=SHARES_OPEN, bars=3)
@setup("SHARES_ORB_30", "BREAKOUT", clock=True, start=SHARES_OPEN, bars=6)
@setup("METALS_ORB_30", "BREAKOUT", clock=True, start=METALS_OPEN, bars=6)
def opening_range(m, start, bars):
    """Out of the range of the first minutes after a New York opening, before noon."""
    end = start + 5 * bars
    high, low = m.span((m.ny >= start) & (m.ny < end), bars)
    return first_break(m, high, low, (m.ny >= end) & (m.ny < NOON))


@setup("SQUEEZE_12", "BREAKOUT", bars=12)
@setup("SQUEEZE_24", "BREAKOUT", bars=24)
def squeeze(m, bars):
    """Bollinger bands (20, 2) inside Keltner bands (1.5 ranges) for `bars` bars, then one large bar out of their range."""
    tight = 2 * pd.Series(m.close).rolling(20).std(ddof=0).to_numpy() < 1.5 * m.noise
    calm = pd.Series(tight).rolling(bars).sum().to_numpy() == bars
    return (back(calm.astype(float)) == 1) & (m.close > back(highest(m.high, bars))) & (m.close - m.open > 0.4 * m.unit)


# 3. Overreaction


@numba.njit
def _fall(high, low, window, fresh):
    """Largest fall inside the last `window` bars down to their lowest price, if that is at most `fresh` bars old."""
    out = np.zeros(len(low))
    for i in range(window, len(low)):
        at = i - window + 1 + np.argmin(low[i - window + 1 : i + 1])
        if i - at < fresh and at > i - window + 1:
            out[i] = high[i - window + 1 : at].max() - low[at]
    return out


@setup("PARABOLIC_18", "EXHAUSTION", size=1.8, bars=1)
@setup("PARABOLIC_22", "EXHAUSTION", size=2.2, bars=1)
@setup("PARABOLIC_18_M15", "EXHAUSTION", size=1.8, bars=3)
def parabolic(m, size, bars):
    """A fall of more than `size` units inside an hour, then a rejection on M5, or on a closed M15 bar."""
    hit = (_fall(m.high, m.low, 12, 3) > size * m.unit) & turns_up(m, bars)
    return hit if bars == 1 else hit & (m.utc % 15 == 10)


@setup("STRETCH_VWAP", "EXHAUSTION", clock=True, to="vwap")
@setup("STRETCH_EMA20", "EXHAUSTION", clock=True, to="ema20_h1")
def stretch(m, to):
    """More than two units under the average in New York's afternoon, and a rejection."""
    return (lowest(m.low, 3) < getattr(m, to) - 2 * m.unit) & (m.ny >= NOON) & (m.ny < DAY_TURN) & turns_up(m)


# 4. With the trend


def trend_up(m):
    """D1 closed over its EMA20, H4-EMA50 has risen for a day, and price is over it."""
    return (m.close_d1 > m.ema20_d1) & (m.ema50_h4 > m.ema50_h4_before) & (m.close > m.ema50_h4)


@setup("PULLBACK_EMA20", "TREND", to="ema20_h1")
@setup("PULLBACK_DAY_CLOSE", "TREND", to="day_close")
def pullback(m, to):
    """In a rising trend, from at least half a unit over the level within two hours, down to it, and a rejection."""
    level = getattr(m, to)
    came = highest(m.close, 24) >= level + 0.5 * m.unit
    return trend_up(m) & came & (lowest(m.low, 2) <= level + CLEAR * m.unit) & (m.close > level) & turns_up(m)


@numba.njit
def _retest(high, low, close, level, unit, day, turn):
    """0 waiting, 1 broken, 2 broken and 0.3 unit away, 3 done for the day."""
    out, state, today = np.zeros(len(close), np.bool_), 0, -1
    for i in range(1, len(close)):
        if day[i] != today:
            state, today = 0, day[i]
        if not np.isfinite(level[i]) or state == 3:
            continue
        if state and close[i] < level[i]:
            state = 0
        elif state == 2 and low[i] <= level[i] + 0.1 * unit[i] and turn[i]:
            out[i], state = True, 3
            continue
        if state == 0 and close[i] > level[i] + 0.1 * unit[i] and close[i - 1] <= level[i] + 0.1 * unit[i]:
            state = 1
        if state == 1 and high[i] >= level[i] + 0.3 * unit[i]:
            state = 2
    return out


@setup("ASIA_RETEST", "TREND", clock=True, of="asia_high")
@setup("LONDON_RETEST", "TREND", clock=True, of="london_high")
def retest(m, of):
    """Out of the range and 0.3 unit away, back to its edge without a close inside, and a rejection. Once a day."""
    hours = (m.london >= LONDON_OPEN) & (m.ny < NOON) if of == "asia_high" else (m.ny >= METALS_OPEN) & (m.ny < 16 * 60)
    return _retest(m.high, m.low, m.close, np.where(hours, getattr(m, of), np.nan), m.unit, m.day, turns_up(m))


# From bars to events


def cooled(side, bars):
    """Rows of the signals that come at least `bars` bars after the last one counted, whichever side that was."""
    keep, free = [], -1
    for i in np.flatnonzero(side):
        if i >= free:
            keep.append(i)
            free = i + bars
    return np.array(keep, int)


def signals(m, turned, name):
    """+1 buy, -1 sell, 0 nothing, per bar. A bar that says both says nothing."""
    _, _, rule, settings = RULES[name]
    buy, sell = (np.asarray(rule(x, **settings), bool) for x in (m, turned))
    return buy.astype(np.int8) - sell.astype(np.int8)
