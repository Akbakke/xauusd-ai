"""What dollar, yen, US ten-year notes, silver and S&P 500 did, seen from each closed gold M5 bar. Research only.

Hourly closes are used only after the hour has ended, so the newest outside price is 0-55 minutes old.
All moves are counted in gold trading hours and divided by the market's own earlier hourly volatility.
Not part of any active profile or of the frozen selective model.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model

PANEL = Path("/home/andre2/GX1_DATA/research/OANDA_PANEL_DAILY_20261011")
MARKETS = {"eur": "EUR_USD", "jpy": "USD_JPY", "note": "USB10Y_USD", "silver": "XAG_USD", "spx": "SPX500_USD"}
HOUR = pd.Timedelta("1h")
END = pd.Timestamp("2026-07-01", tz="UTC")
SPANS = (1, 4, 24, 120)
MEMORY, RIDGE, OLDEST = 500, 0.05, pd.Timedelta("3h")


def need(ok, reason):
    if not ok:
        raise ValueError("OUTSIDE_MARKETS_" + reason)


def load(name):
    """Hourly closes indexed by the time they became known. Nothing from 1 July 2026 is kept."""
    path = PANEL / f"{name}_D.parquet"
    d = pd.read_parquet(path, columns=["time", "close"], filters=[("time", "<", END)])
    need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), "PANEL_" + name)
    need(((d.time.astype("datetime64[ns, UTC]").astype("int64") % HOUR.value) == 0).all(), "HOUR_GRID_" + name)
    known = d.time + HOUR
    return pd.Series(np.log(d.close.to_numpy()), pd.DatetimeIndex(known)), hashlib.sha256(path.read_bytes()).hexdigest()


def gold_hours(bars):
    """Log close of each gold hour, indexed by the end of the hour."""
    s = bars.set_index("time").close.resample("1h").last().dropna()
    return pd.Series(np.log(s.to_numpy()), s.index + HOUR)


def on_hours(series, ends):
    """Newest known value at each hour end, missing when older than three hours."""
    at = np.searchsorted(series.index.asi8, ends.asi8, side="right") - 1
    ok = at >= 0
    age = np.where(ok, ends.asi8 - series.index.asi8[np.maximum(at, 0)], np.iinfo(np.int64).max)
    return np.where(ok & (age <= OLDEST.value), series.to_numpy()[np.maximum(at, 0)], np.nan)


def scaled_moves(level):
    """Hourly move over volatility of the MEMORY hours before it."""
    move = pd.Series(level).diff()
    return (move / np.sqrt((move**2).rolling(MEMORY, min_periods=MEMORY // 2).mean().shift())).clip(-10, 10).to_numpy()


def unexplained(y, x):
    """Gold move minus what the other markets imply. Weights come from the MEMORY hours before each hour."""
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    a, b = np.where(ok[:, None], x, 0.0), np.where(ok, y, 0.0)

    def before(v):
        total = np.cumsum(v, 0)
        out = np.zeros_like(total)
        out[1:] = total[:-1]
        out[MEMORY + 1:] -= total[:-MEMORY - 1]
        return out

    n = before(ok.astype(float))
    xx = before((a[:, :, None] * a[:, None, :]).reshape(len(a), -1)).reshape(len(a), a.shape[1], -1)
    xy = before(a * b[:, None])
    live = n >= MEMORY // 2
    left = xx[live] / n[live, None, None] + RIDGE * np.eye(a.shape[1])
    weights = np.zeros_like(a)
    weights[live] = np.linalg.solve(left, (xy[live] / n[live, None])[..., None])[..., 0]
    return np.where(live & ok, y - (weights * np.where(ok[:, None], x, 0)).sum(1), np.nan)


def table(gold, others):
    """One row per ended gold hour."""
    moves = {k: scaled_moves(on_hours(s, gold.index)) for k, s in others.items()}
    own, out = scaled_moves(gold.to_numpy()), {}
    rest = unexplained(own, np.stack([moves[k] for k in others], 1))
    for name, v in (*moves.items(), ("gold_unexplained", rest)):
        for n in SPANS:
            out[f"{name}_{n}h"] = pd.Series(v).rolling(n, min_periods=(3 * n + 3) // 4).sum().to_numpy() / np.sqrt(n)
    return pd.DataFrame(out, gold.index)


def fields(bars, others, delay=None):
    """One row per M5 bar: the newest ended hour, its age, and gold's own move since. `delay` is a sham control."""
    gold = gold_hours(bars)
    if delay is not None:
        others = {k: pd.Series(s.to_numpy(), s.index + delay) for k, s in others.items()}
    hours = table(gold, others)
    now = model.clock(bars) + model.BAR_NS
    ends = hours.index.astype("datetime64[ns, UTC]").asi8
    at = np.searchsorted(ends, now, side="right") - 1
    ok, safe = at >= 0, np.maximum(at, 0)
    x = hours.iloc[safe].reset_index(drop=True)
    unit = np.sqrt((gold.diff() ** 2).rolling(MEMORY, min_periods=MEMORY // 2).mean().shift()).to_numpy()
    x["gold_since_hour"] = (np.log(bars.close.to_numpy(float)) - gold.to_numpy()[safe]) / unit[safe]
    x["hour_age"] = np.minimum((now - ends[safe]) / HOUR.value, 3.0)
    x[~ok] = np.nan
    return x.replace([np.inf, -np.inf], np.nan).astype("float32")
