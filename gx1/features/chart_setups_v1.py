"""Five classic chart setups written as exact rules on closed bars. Research only.

All distances are in ATR14 of the setup's own timeframe. A swing point is the highest (lowest) bar of seven
and is known three bars later. The trading day turns at 17:00 New York. Rules are written for buying and
used on the mirrored chart for selling, so both sides are identical.

RETEST     close above yesterday's high, at least 0.5 away, then back to within 0.1 of it inside one day, and
           a rising bar that closes above it. Stop 0.25 under the lower of bar and level. Target 2 R.
BOUNCE     a close at least 0.5 above a level within the last three bars. The level has three or more swing
           points within 0.3 in the last 200 bars. Price touches it, and closes above it in the upper half of a rising bar. Stop 0.5 under
           the lower of bar and level. Target 2 R.
LINE_BREAK first close 0.1 above a falling line through the last two swing highs, at least five bars apart, that
           no close has crossed since. Stop 0.25 under the lowest low since the second high. Target 2 R.
DOUBLE     after a fall, two swing lows 5-60 bars apart and within 0.5, at least 1.5 under the high between them.
           First close above that high within 60 bars. Stop 0.25 under the lower low. Target 1 R.
FALSE_BREAK price goes under yesterday's low and a rising bar closes 0.1 back above it within three bars, once a
           day. Stop 0.25 under the lowest low of the break. Target 2 R.
Stops nearer than 0.5 are moved to 0.5. Setups with a stop farther than 4 are skipped.
"""

import numpy as np
import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model

FRAMES = {"M15": ("15min", 96), "H1": ("1h", 24), "H4": ("4h", 6)}
TARGET = {"RETEST": 2.0, "BOUNCE": 2.0, "LINE_BREAK": 2.0, "DOUBLE": 1.0, "FALSE_BREAK": 2.0}
SIDE_BARS, LOOK, NEAREST, FARTHEST = 3, 200, 0.5, 4.0


def frame(bars, name):
    """Closed bars of one timeframe, the M5 row that closes each, ATR, and yesterday's high and low."""
    rule, per_day = FRAMES[name]
    shift = pd.Timedelta("2h") if name == "H4" else pd.Timedelta(0)  # H4 bars turn at 22:00 UTC
    key = (bars.time + shift).dt.floor(rule)
    g = bars.assign(row=np.arange(len(bars)), key=key).groupby("key", sort=True)
    f = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), row=("row", "last"))
    prev = f.close.shift()
    tr = pd.concat([f.high - f.low, (f.high - prev).abs(), (f.low - prev).abs()], axis=1).max(axis=1)
    f["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    day = (bars.time.dt.tz_convert("America/New_York") + pd.Timedelta("7h")).dt.tz_localize(None).dt.floor("D").to_numpy()
    d = bars.groupby(day).agg(high=("high", "max"), low=("low", "min"), n=("close", "size"))
    d = d[d.n >= 100].shift().reindex(np.unique(day)).ffill()  # short holiday sessions are not a "yesterday"
    mine = day[f.row.to_numpy()]
    f["day_high"], f["day_low"] = d.high.reindex(mine).to_numpy(), d.low.reindex(mine).to_numpy()
    f["day"] = pd.factorize(mine)[0]
    return f.reset_index(drop=True), per_day


def mirrored(f):
    return f.assign(open=-f.open, high=-f.low, low=-f.high, close=-f.close, day_high=-f.day_low, day_low=-f.day_high)


def buys(f, per_day):
    """{setup: [(bar, stop price)]} for buying. Every decision at bar i uses bars up to i."""
    o, h, low, c, atr, top, floor = (f[k].tolist() for k in ("open", "high", "low", "close", "atr", "day_high", "day_low"))
    day, out = f.day.tolist(), {k: [] for k in TARGET}
    highs, lows, turns = [], [], []  # (bar, price), known when added
    broken = used_line = used_double = None
    false_day, under = -1, None
    w = SIDE_BARS
    for i in range(1, len(c)):
        j, a = i - w, atr[i]
        if j >= w:
            if h[j] == max(h[j - w : i + 1]) and h[j] > max(h[j - w : j]):
                highs.append((j, h[j])), turns.append((j, h[j]))
            if low[j] == min(low[j - w : i + 1]) and low[j] < min(low[j - w : j]):
                lows.append((j, low[j])), turns.append((j, low[j]))
        if i < 50:
            continue
        rising = c[i] > o[i]

        # RETEST
        if broken:
            start, level, far = broken
            if i - start > per_day or c[i] < level - 0.5 * a:
                broken = None
            elif far and low[i] <= level + 0.1 * a and c[i] > level and rising:
                out["RETEST"].append((i, min(low[i], level) - 0.25 * a))
                broken = None
            else:
                broken = start, level, far or h[i] >= level + 0.5 * a
        if c[i] > top[i] and c[i - 1] <= top[i]:
            broken = i, top[i], h[i] >= top[i] + 0.5 * a

        # BOUNCE
        while turns and turns[0][0] < i - LOOK:
            turns.pop(0)
        if rising and c[i] >= (h[i] + low[i]) / 2:
            came_from = max(c[i - 3 : i])
            for _, p in sorted(turns, key=lambda t: t[1]):
                if low[i] <= p + 0.1 * a and c[i] > p + 0.1 * a and came_from >= p + 0.5 * a and sum(abs(q - p) <= 0.3 * a for _, q in turns) >= 3:
                    out["BOUNCE"].append((i, min(low[i], p) - 0.5 * a))
                    break

        # LINE_BREAK
        if len(highs) > 1:
            (x1, y1), (x2, y2) = highs[-2:]
            if y2 < y1 and x2 - x1 >= 5 and used_line != x2:
                slope = (y2 - y1) / (x2 - x1)
                if c[i] > y2 + slope * (i - x2):
                    clean = all(c[k] <= y2 + slope * (k - x2) for k in range(x2 + 1, i))
                    if clean and c[i] > y2 + slope * (i - x2) + 0.1 * a:
                        out["LINE_BREAK"].append((i, min(low[x2 : i + 1]) - 0.25 * a))
                    used_line = x2

        # DOUBLE
        if len(lows) > 1:
            (x1, y1), (x2, y2) = lows[-2:]
            if 5 <= x2 - x1 <= 60 and i - x2 <= 60 and abs(y1 - y2) <= 0.5 * a and used_double != x2 and x1 >= 20:
                neck = max(h[x1 : x2 + 1])
                if c[i] > neck:
                    if c[i - 1] <= neck and neck - min(y1, y2) >= 1.5 * a and max(h[x1 - 20 : x1]) > neck:
                        out["DOUBLE"].append((i, min(y1, y2) - 0.25 * a))
                    used_double = x2

        # FALSE_BREAK
        if under and (under[0] != day[i] or i - under[1] > 2):
            under = None
        if under:
            under = under[0], under[1], min(under[2], low[i])
        elif low[i] < floor[i] and c[i - 1] >= floor[i] and false_day != day[i]:
            under = day[i], i, low[i]
        if under and c[i] > floor[i] + 0.1 * a and rising:
            out["FALSE_BREAK"].append((i, under[2] - 0.25 * a))
            false_day, under = day[i], None
    return out


def find(bars, name):
    """{setup: rows of (M5 row, +1 buy or -1 sell, stop distance in price)} sorted by time."""
    f, per_day = frame(bars, name)
    row, atr, close = f.row.to_numpy(), f.atr.to_numpy(), f.close.to_numpy()
    out = {}
    both = {1: buys(f, per_day), -1: buys(mirrored(f), per_day)}
    for setup in TARGET:
        found = []
        for side, got in both.items():
            for i, stop in got[setup]:
                far = max(side * close[i] - stop, NEAREST * atr[i])
                if far <= FARTHEST * atr[i] and row[i] > model.WARMUP_BARS // 4:
                    found.append((row[i], side, far))
        out[setup] = np.array(sorted(found), float).reshape(-1, 3)
    return out
