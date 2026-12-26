"""Every time gold tests a known level, from closed M5 bars only. Research only.

u is the last closed H1 ATR14. Levels, each known before the bar that tests it:
DAY      high and low of a finished New York trading day, for five trading days
WEEK     high and low of a finished trading week, for four weeks
SESSION  high and low of finished Asia and London hours, until the trading day ends
H1, H4   swing points higher or lower than the 12 (H1) or 10 (H4) bars on each side, for 20 and 60 days
ROUND    multiples of the smallest of 10, 20, 50, 100 and 200 dollars that is at least 4 u

A bar touches a level when its range comes within 0.1 u of it. A touch is a TEST when the level was not touched
in the 12 bars before and price was at least 0.5 u away on the same side within the last 48 bars, after the
last touch. The decision is taken at the close of that bar. `way` is +1 when price comes from below. Several levels
tested by one bar from one side make one test, at the level reached first. SHAM levels are the same ones moved
1 u up or down when they are born, and half a step for round numbers.

All fields point along `way`, so breaking up through a high and down through a low look the same.
"""

from bisect import bisect_left, insort
import heapq

import numpy as np
import pandas as pd

from gx1.features import direction_foundation_v1 as foundation
from gx1.models import native_m5_selective_direction_v1 as model

KINDS = ("DAY", "WEEK", "SESSION", "H1", "H4", "ROUND")
DAY_BARS = 276
SWINGS = {"H1": ("1h", 12, 20), "H4": ("4h", 10, 60)}
STEPS = (10.0, 20.0, 50.0, 100.0, 200.0)
TOUCH, AWAY, NEAR, QUIET, LOOK = 0.1, 0.5, 0.3, 12, 48
EVENT = ("row", "way", "level", "tests", "age", "near", "room", "behind", *(f"is_{k}" for k in KINDS))


def births(bars):
    """(first M5 row where it may be used, price, kind number, last row it may be used) in order of time."""
    h, low = bars.high.to_numpy(float), bars.low.to_numpy(float)
    day, week, phase, _, _ = foundation.clocks(bars)
    n, out = len(bars), []

    def groups(code):
        cut = np.r_[0, np.flatnonzero(code[1:] != code[:-1]) + 1, n]
        return zip(cut[:-1], cut[1:])

    def add(a, z, kind, life):
        if z < n:
            out.extend((int(z), float(v), KINDS.index(kind), int(z + life)) for v in (h[a:z].max(), low[a:z].min()))

    for a, z in groups(day):
        if z - a >= 100:  # short holiday sessions are not a trading day
            add(a, z, "DAY", 5 * DAY_BARS)
        parts = phase[a:z]
        for k in (0, 1):
            inside = np.flatnonzero(parts == k)
            if len(inside) >= 24 and inside[-1] + 1 < z - a:
                first, last = a + inside[0], a + inside[-1] + 1
                add(first, last, "SESSION", z - last - 1)
    for a, z in groups(week):
        if z - a >= 500:
            add(a, z, "WEEK", 20 * DAY_BARS)
    for kind, (rule, side, days) in SWINGS.items():
        shift = pd.Timedelta("2h") if kind == "H4" else pd.Timedelta(0)
        key = (bars.time + shift).dt.floor(rule).to_numpy()
        cut = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, n]
        top, floor = np.maximum.reduceat(h, cut[:-1]), np.minimum.reduceat(low, cut[:-1])
        for value, sign in ((top, 1), (-floor, -1)):
            wide = pd.Series(value).rolling(2 * side + 1).max().to_numpy()
            for j in np.flatnonzero(value[: len(value) - side] == wide[side:]) if len(value) > 2 * side else ():
                known = cut[j + side + 1]
                if known < n:
                    out.append((int(known), float(sign * value[j]), KINDS.index(kind), int(known + days * DAY_BARS)))
    return sorted(out)


def step(u):
    return next((s for s in STEPS if s >= 4 * u), STEPS[-1])


def find(bars, sham=False):
    """One row per test, columns as in EVENT. Every value uses the tested bar and earlier ones."""
    unit = model.h1_atr(bars)
    h, low, c, u = bars.high.tolist(), bars.low.tolist(), bars.close.tolist(), unit.tolist()
    highs, lows = bars.high.to_numpy(float), bars.low.to_numpy(float)
    waiting, rng = births(bars), np.random.default_rng(12)
    moved = rng.choice([-1.0, 1.0], len(waiting)) if sham else np.zeros(len(waiting))
    order, state, ends, rounds, out, new = [], {}, [], {}, [], 0
    for i in range(1, len(c)):
        a = u[i]
        while new < len(waiting) and waiting[new][0] <= i:
            born, price, kind, last = waiting[new]
            if a == a:
                price += moved[new] * a
                state[new] = [price, kind, born, -1, 0]  # price, kind, born, last touch, tests
                insort(order, (price, new))
                heapq.heappush(ends, (last, new))
            new += 1
        while ends and ends[0][0] < i:
            _, k = heapq.heappop(ends)
            del order[bisect_left(order, (state.pop(k)[0], k))]
        if a != a:
            continue
        lo, hi = low[i] - TOUCH * a, h[i] + TOUCH * a
        touched = [state[k] for _, k in order[bisect_left(order, (lo, -1)) : bisect_left(order, (hi, 1 << 60))]]
        size = step(a)
        offset = size / 2 if sham else 0.0
        value = np.ceil((lo - offset) / size) * size + offset
        while value <= hi:
            touched.append(rounds.setdefault(float(value), [float(value), 5, 0, -1, 0]))
            value += size
        tested = {1: [], -1: []}
        for s in touched:
            price, _, born, last, _ = s
            if last < i - QUIET:
                way = 1 if c[i - 1] < price else -1
                since = max(last + 1, i - LOOK, 0)
                gap = price - lows[since:i].min() if way > 0 else highs[since:i].max() - price
                clear = highs[max(i - QUIET, 0) : i].max() < price if way > 0 else lows[max(i - QUIET, 0) : i].min() > price
                if gap >= AWAY * a and clear:
                    tested[way].append(s)
            s[3] = i
        for way, found in tested.items():
            if not found:
                continue
            first = min(found, key=lambda s: way * s[0])
            price = first[0]
            near = [state[k] for _, k in order[bisect_left(order, (price - NEAR * a, -1)) : bisect_left(order, (price + NEAR * a, 1 << 60))]]
            near += [s for s in found if s[1] == 5]
            up, down = bisect_left(order, (price + NEAR * a, 1 << 60)), bisect_left(order, (price - NEAR * a, -1)) - 1
            above = (order[up][0] - price) / a if up < len(order) else 30.0
            below = (price - order[down][0]) / a if down >= 0 else 30.0
            kinds = {s[1] for s in near} | {s[1] for s in found}
            out.append((i, way, price, max(s[4] for s in found), i - min(s[2] for s in found if s[1] != 5) if any(s[1] != 5 for s in found) else -1,
                        len(near), min(above if way > 0 else below, 30.0), min(below if way > 0 else above, 30.0), *(k in kinds for k in range(len(KINDS)))))
            for s in found:
                s[4] += 1
    return pd.DataFrame(np.array(out, float).reshape(-1, len(EVENT)), columns=EVENT)


def turned(x, way):
    """The 61 fields seen along `way`: signs flip, shares are taken from the other end, high and low swap."""
    y, down = x.copy(), way < 0
    for k in x.columns:
        v = x[k].to_numpy()
        if k.startswith(("ret", "ema", "body_")):
            y[k] = np.where(down, -v, v)
        elif k.startswith(("rsi_", "donch_", "clv_")):
            y[k] = np.where(down, 1 - v, v)
    y["pdh"] = np.where(down, -x.pdl.to_numpy(), x.pdh.to_numpy())
    y["pdl"] = np.where(down, -x.pdh.to_numpy(), x.pdl.to_numpy())
    return y


def fields(bars, base, events):
    """The 61 fields along the way of the test, then what is known about the level and the approach."""
    i, way = events.row.to_numpy(int), events.way.to_numpy()
    h, low, c, v = (bars[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    u, price = model.h1_atr(bars)[i], events.level.to_numpy()
    x = turned(base.iloc[i].reset_index(drop=True), way)
    known = x.shape[1]
    x["way"] = way
    x["close_past"] = way * (c[i] - price) / u
    x["reach_past"] = np.where(way > 0, h[i] - price, price - low[i]) / u
    for m in (1, 3, 12, 48):
        x[f"came_{m}"] = way * (c[i] - c[np.maximum(i - m, 0)]) / u
    top, floor = pd.Series(h).rolling(LOOK, min_periods=1).max().to_numpy()[i], pd.Series(low).rolling(LOOK, min_periods=1).min().to_numpy()[i]
    x["came_from"] = np.where(way > 0, price - floor, top - price) / u
    usual = pd.Series(v).rolling(DAY_BARS, min_periods=50).mean().to_numpy()
    x["volume_bar"], x["volume_hour"] = v[i] / usual[i], pd.Series(v).rolling(12, min_periods=1).mean().to_numpy()[i] / usual[i]
    x["unit_share"] = u / c[i]
    _, _, phase, minute, _ = foundation.clocks(bars)
    x["phase"], x["ny_minute"] = phase[i], minute[i]
    x["age"] = np.log1p(events.age.clip(lower=0).to_numpy())
    for k in ("tests", "near", "room", "behind", *EVENT[8:]):
        x[k] = events[k].to_numpy()
    return x.replace([np.inf, -np.inf], np.nan).astype("float32"), known
