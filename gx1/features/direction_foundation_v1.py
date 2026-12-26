"""Session, trading-day, week and true window-extreme fields for XAUUSD direction, from closed M5 bars only.

Fills gaps found 26.12.2026 in the 256 fields per timeframe: fixed UTC sessions without daylight
saving, a UTC calendar day whose Monday predecessor is a one-hour Sunday stub, H4 and D1 distances
measured from their own last close instead of today's price, and "distance to high" fields that
return the nearest wick rather than the window's high.

The trading day rolls at 17:00 New York. Phases: Asia until 08:00 London, London until 08:00 New
York, then New York. Every value at a bar uses that bar and earlier ones. Distances are in units of
the last closed H1 ATR14, the same unit as the target.
"""

from collections import deque
import multiprocessing as mp

import numpy as np
import pandas as pd

from gx1.features.trendline_registry_v1 import compute_trendline_registry_features_v1
from gx1.models import native_m5_selective_direction_v1 as model

WINDOWS = {"24h": 276, "5d": 1380, "20d": 5520, "60d": 16560}
SLOT_DAYS = 20
# The stored M5 trendlines see 16 bars (80 minutes) and exist on about 10 percent of bars; every other
# timeframe sees 64 to 252 bars. 96 is the H1 and H4 window. The band is the fitted M5 value.
LINE_BARS, LINE_BAND, LINE_WARMUP = 96, 0.9161632622285967, 6000
LINE_FIELDS = tuple(f"geomline_{side}_{k}" for side in ("above", "below") for k in (
    "active_count", "dist_atr", "slope_atr_per_bar", "touch_count", "age_bars", "last_touch_age_bars",
)) + ("geomchan_pos_0_1", "geomline_bars_since_break_signed")


def clocks(bars):
    """Trading day, week and phase of each bar, by the bar's open time in local clocks."""
    ny, london = (bars.time.dt.tz_convert(z) for z in ("America/New_York", "Europe/London"))
    ny_minute = (ny.dt.hour * 60 + ny.dt.minute).to_numpy()
    london_minute = (london.dt.hour * 60 + london.dt.minute).to_numpy()
    local = ny.dt.tz_localize(None) + pd.Timedelta(hours=7)
    day = local.dt.floor("D")
    week = (day - pd.to_timedelta(day.dt.dayofweek, unit="D")).to_numpy()
    in_ny = (ny_minute >= 480) & (ny_minute < 1020)
    in_london = ~in_ny & (london_minute >= 480) & (ny_minute < 480)
    return day.to_numpy(), week, np.where(in_ny, 2, np.where(in_london, 1, 0)), ny_minute, london_minute


def top_age(value, m):
    """Bars since the highest value among the last m bars, the newest one on a tie."""
    age, waiting = np.zeros(len(value)), deque()
    for i, v in enumerate(value.tolist()):
        while waiting and waiting[-1][1] <= v:
            waiting.pop()
        waiting.append((i, v))
        if waiting[0][0] <= i - m:
            waiting.popleft()
        age[i] = i - waiting[0][0]
    return age


def fields(bars):
    o, h, low, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    unit = model.h1_atr(bars)
    day, week, phase, ny_minute, london_minute = clocks(bars)
    n, x = len(c), {}
    H, L, C, first_price = map(pd.Series, (h, low, c, o))

    def far(level):
        return np.clip((c - np.asarray(level, float)) / unit, -30, 30)

    def place(low_, high_):
        low_, high_ = np.asarray(low_, float), np.asarray(high_, float)
        span = high_ - low_
        return np.clip(np.divide(2 * c - high_ - low_, span, out=np.full(n, np.nan), where=span > 0), -5, 5)

    def so_far(series, keep, by, how):
        """Running extreme or first value inside the kept bars, carried forward to the end of the group."""
        kept = series.where(keep)
        grouped = kept.groupby(by)
        if how == "first":
            started = kept.notna().groupby(by).cumsum()
            kept = kept.where(started == 1)
            return kept.groupby(by).ffill().to_numpy()
        return getattr(grouped, how)().groupby(by).ffill().to_numpy()

    every = np.ones(n, bool)
    for name, by in (("day", day), ("week", week)):
        top, floor = so_far(H, every, by, "cummax"), so_far(L, every, by, "cummin")
        first = so_far(first_price, every, by, "first")
        x[f"{name}_move"], x[f"{name}_place"] = far(first), place(floor, top)
        x[f"{name}_from_high"], x[f"{name}_from_low"] = far(top), far(floor)
        whole = pd.DataFrame({"h": h, "l": low, "c": c}).groupby(by).agg({"h": "max", "l": "min", "c": "last"})
        code = pd.Index(whole.index).get_indexer(by)
        before = whole.shift(1).to_numpy()[code]
        for k, label in enumerate(("high", "low", "close")):
            x[f"previous_{name}_{label}"] = far(before[:, k])
        x[f"previous_{name}_place"] = place(before[:, 1], before[:, 0])
        usual = (whole.h - whole.l).rolling(20 if name == "day" else 8).mean().shift(1).to_numpy()[code]
        x[f"{name}_range_used"] = np.log((top - floor) / usual)
    for k, label in enumerate(("asia", "london", "newyork")):
        keep = phase == k
        top, floor = so_far(H, keep, day, "cummax"), so_far(L, keep, day, "cummin")
        first = so_far(first_price, keep, day, "first")
        x[f"{label}_move"], x[f"{label}_place"] = far(first), place(floor, top)
        x[f"{label}_from_high"], x[f"{label}_from_low"] = far(top), far(floor)
        x[f"{label}_range"] = np.log(np.where(top > floor, top - floor, np.nan) / unit)
    opening = (ny_minute >= 570) & (ny_minute < 600)
    x["ny_opening_range_place"] = place(so_far(L, opening, day, "cummin"), so_far(H, opening, day, "cummax"))
    x["ny_cash_open_move"] = far(so_far(first_price, (ny_minute >= 570) & (ny_minute < 1020), day, "first"))
    volume = bars.volume.to_numpy(float)
    typical = (h + low + c) / 3
    for name, keep in (("day", every), ("london", phase >= 1), ("newyork", phase == 2)):
        amount = pd.Series(np.where(keep, volume, 0.0)).groupby(day).cumsum().to_numpy()
        paid = pd.Series(np.where(keep, volume * typical, 0.0)).groupby(day).cumsum().to_numpy()
        x[f"{name}_vwap"] = far(np.divide(paid, amount, out=np.full(n, np.nan), where=amount > 0))
    for name, m in WINDOWS.items():
        top, floor = H.rolling(m).max().to_numpy(), L.rolling(m).min().to_numpy()
        x[f"window_{name}_place"] = place(floor, top)
        x[f"window_{name}_from_high"], x[f"window_{name}_from_low"] = far(top), far(floor)
        for label, value in (("high", h), ("low", -low)):
            x[f"window_{name}_{label}_age"] = np.where(np.isfinite(top), np.log1p(top_age(value, m) / 12), np.nan)
    # What usually happens at this local time, from earlier days only.
    lc, slot = pd.Series(np.log(c)), pd.Series(ny_minute)
    ahead = lc.shift(-model.HORIZON) - lc
    past = ahead.groupby(slot).shift(1)
    scale = lc.diff().rolling(5520).std().to_numpy() * np.sqrt(model.HORIZON)
    x["slot_usual_move"] = past.groupby(slot).rolling(SLOT_DAYS).mean().droplevel(0).sort_index().to_numpy() / scale
    x["slot_yesterday_move"] = np.clip(past.to_numpy() / scale, -8, 8)
    busy = {"range": (H.rolling(12).max() - L.rolling(12).min()) / C, "volume": pd.Series(volume).rolling(12).sum()}
    for name, value in busy.items():
        usual = value.groupby(slot).shift(1).groupby(slot).rolling(SLOT_DAYS).mean().droplevel(0).sort_index().to_numpy()
        x[f"slot_{name}_surprise"] = np.clip(np.log(value.to_numpy() / usual), -4, 4)
    for name, minute, start in (("london", london_minute, 480), ("newyork", ny_minute, 480), ("roll", ny_minute, 1020)):
        turn = 2 * np.pi * ((minute - start) % 1440) / 1440
        x[f"{name}_clock_sin"], x[f"{name}_clock_cos"] = np.sin(turn), np.cos(turn)
    x["phase"] = phase
    return pd.DataFrame(x).replace([np.inf, -np.inf], np.nan).astype("float32")


def _lines(part):
    bars, skip = part
    h, low, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    before = np.r_[c[0], c[:-1]]
    size = np.fmax(h - low, np.fmax(abs(h - before), abs(low - before)))
    atr = np.full(len(c), np.nan)
    atr[13] = size[:14].mean()
    for i in range(14, len(c)):
        atr[i] = atr[i - 1] + (size[i] - atr[i - 1]) / 14
    frame = pd.DataFrame(dict(high=h, low=low, close=c, atr=atr), index=pd.DatetimeIndex(bars.time))
    out, _ = compute_trendline_registry_features_v1(frame, timeframe="M5", seq_len=LINE_BARS, band_atr=LINE_BAND)
    return out[list(LINE_FIELDS)].to_numpy("float32")[skip:]


def m5_lines(bars, workers=6):
    """M5 trendlines with a 96-bar window. Every calendar year is replayed from LINE_WARMUP bars before it."""
    years = bars.time.dt.year.to_numpy()
    parts = []
    for y in np.unique(years):
        a, z = np.searchsorted(years, [y, y + 1])
        start = max(0, a - LINE_WARMUP)
        parts.append((bars.iloc[start:z].reset_index(drop=True), a - start))
    with mp.get_context("fork").Pool(workers) as pool:
        return pd.DataFrame(np.concatenate(pool.map(_lines, parts, chunksize=1)), columns=[f"m5_{k}" for k in LINE_FIELDS])
