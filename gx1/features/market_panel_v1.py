"""Eleven OANDA markets as closed hourly bars: loading, costs, indicators and outcomes. Research only, no orders.

Everything is built from log prices, so a market turned upside down gives exactly the turned indicators.
Nothing from 1 July 2026 is read. Financing rates are assumptions, not OANDA's quotes.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = Path("/home/andre2/GX1_DATA/research/OANDA_PANEL_DAILY_20261011")
MARKETS = ("XAU_USD", "XAG_USD", "XPT_USD", "XPD_USD", "XCU_USD", "WTICO_USD", "BCO_USD", "SPX500_USD", "USB10Y_USD", "EUR_USD", "USD_JPY")
END, HOUR_NS = pd.Timestamp("2026-07-01", tz="UTC"), 3600 * 10**9
QUOTES = tuple(f"{s}_{k}" for s in ("bid", "ask") for k in ("open", "high", "low", "close"))
FRAMES = (("h1", 1), ("h4", 4), ("d1", 23), ("w1", 115))
RETURNS = (1, 2, 4, 8, 23, 46, 115, 230, 460, 1380)
WARMUP = 1500
# Rough yearly average policy rates in percent. US, euro area, Japan.
RATES = {2009: (0.2, 1.3, 0.1), 2010: (0.2, 1.0, 0.1), 2011: (0.1, 1.2, 0.1), 2012: (0.1, 0.8, 0.1), 2013: (0.1, 0.5, 0.1), 2014: (0.1, 0.1, 0.1),
         2015: (0.1, -0.2, 0.1), 2016: (0.4, -0.4, -0.1), 2017: (1.0, -0.4, -0.1), 2018: (1.8, -0.4, -0.1), 2019: (2.2, -0.4, -0.1),
         2020: (0.4, -0.5, -0.1), 2021: (0.1, -0.5, -0.1), 2022: (1.7, 0.1, -0.1), 2023: (5.0, 3.3, -0.1), 2024: (5.1, 3.7, 0.1),
         2025: (4.2, 2.3, 0.5), 2026: (3.7, 2.0, 0.8)}
DIVIDEND = 1.6


def need(ok, reason):
    if not ok:
        raise ValueError("MARKET_PANEL_" + reason)


def load(name):
    path = PANEL / f"{name}_D.parquet"
    d = pd.read_parquet(path, columns=["time", "open", "high", "low", "close", "volume", *QUOTES], filters=[("time", "<", END)])
    d["time"] = d.time.astype("datetime64[ns, UTC]")
    p = d[["open", "high", "low", "close"]].to_numpy(float)
    need(d.time.is_monotonic_increasing and d.time.is_unique and (clock(d) % HOUR_NS == 0).all(), "HOUR_GRID_" + name)
    need(np.isfinite(p).all() and (p > 0).all() and (p[:, 1] >= p.max(1) - 1e-9).all() and (p[:, 2] <= p.min(1) + 1e-9).all(), "OHLC_" + name)
    return d.reset_index(drop=True), hashlib.sha256(path.read_bytes()).hexdigest()


def clock(bars):
    """Open time in UTC nanoseconds. The bar is known one hour later."""
    return bars.time.astype("datetime64[ns, UTC]").astype("int64").to_numpy()


def atr(bars):
    """Wilder ATR14 in log price at each closed bar."""
    c, h, low = (np.log(bars[k].to_numpy(float)) for k in ("close", "high", "low"))
    prev = np.r_[c[0], c[:-1]]
    return pd.Series(np.maximum(h, prev) - np.minimum(low, prev)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()


def features(bars):
    """Trend, momentum, range, candle and volatility on four time frames, plus day levels and clock."""
    o, h, low, c = (pd.Series(np.log(bars[k].to_numpy(float))) for k in ("open", "high", "low", "close"))
    r, prev = c.diff(), c.shift().fillna(c)
    tr = np.maximum(h, prev) - np.minimum(low, prev)
    vol = {n: np.sqrt((r**2).rolling(n).mean()).replace(0, np.nan) for n in (8, 115, 1380)}
    x = {f"ret{n}": c.diff(n) / (vol[115] * np.sqrt(n)) for n in RETURNS}
    for tf, m in FRAMES:
        a = (tr.rolling(14 * m).mean() * np.sqrt(m)).replace(0, np.nan)
        for span in (20, 50, 200):
            x[f"ema{span}_{tf}"] = (c - c.ewm(span=span * m, adjust=False).mean()) / a if span * m <= 6000 else np.nan * c
        move = c.diff(m)
        up, down = move.clip(lower=0).rolling(14 * m).mean(), (-move.clip(upper=0)).rolling(14 * m).mean()
        x[f"rsi_{tf}"] = 2 * up / (up + down).replace(0, np.nan) - 1
        top, floor = h.rolling(20 * m).max(), low.rolling(20 * m).min()
        x[f"donch_{tf}"] = 2 * (c - floor) / (top - floor).replace(0, np.nan) - 1
        high, bottom, first = h.rolling(m).max(), low.rolling(m).min(), o.shift(m - 1)
        size = (high - bottom).replace(0, np.nan)
        x[f"body_{tf}"], x[f"clv_{tf}"] = (c - first) / size, 2 * (c - bottom) / size - 1
        x[f"even_rng_{tf}"] = np.log(size / a)
    x["even_v8"], x["even_v115"] = np.log(vol[8] / vol[115]), np.log(vol[115] / vol[1380])
    v = pd.Series(np.log1p(bars.volume.to_numpy(float)))
    x["even_volume"] = (v - v.rolling(115).mean()) / v.rolling(115).std().replace(0, np.nan)
    local = (bars.time + pd.Timedelta("1h")).dt.tz_convert("America/New_York")
    day = (local + pd.Timedelta("6h59min")).dt.tz_localize(None).dt.floor("D").reset_index(drop=True)
    g = pd.DataFrame({"h": h, "l": low}).groupby(day)
    x["day_high"] = (c - g.h.max().shift().reindex(day).to_numpy()) / (vol[115] * np.sqrt(23))
    x["day_low"] = (c - g.l.min().shift().reindex(day).to_numpy()) / (vol[115] * np.sqrt(23))
    hour = local.dt.hour.to_numpy()
    x["even_hs"], x["even_hc"], x["even_dow"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12), local.dt.dayofweek.to_numpy()
    return pd.DataFrame({k: np.asarray(v, float) for k, v in x.items()}).replace([np.inf, -np.inf], np.nan).astype("float32")


def turned(x):
    """The same moments with the market upside down."""
    z = x.copy()
    for k in x.columns:
        if not k.startswith("even_"):
            z[k] = -x[k]
    z["day_high"], z["day_low"] = -x["day_low"], -x["day_high"]
    return z


def first_reach(bars, horizon, size):
    """+1, -1 or 0: which side of the close is touched first within `horizon` later bars, and whether they exist."""
    c, h, low = (np.log(bars[k].to_numpy(float)) for k in ("close", "high", "low"))
    n, reach = len(c), size * atr(bars)
    side, resolved = np.zeros(n, np.int8), np.arange(n) < n - horizon
    left = np.flatnonzero(resolved & (reach > 0))
    for k in range(1, horizon + 1):
        up, down = h[left + k] >= c[left] + reach[left], low[left + k] <= c[left] - reach[left]
        side[left[up & ~down]], side[left[down & ~up]] = 1, -1
        left = left[~(up | down)]
    return side, resolved


def spreads(bars):
    """Relative spread at each close. Missing where the archive holds no real quote."""
    s = (bars.ask_close - bars.bid_close).to_numpy(float) / bars.close.to_numpy(float)
    return np.where(s > 0, s, np.nan)


def financing(name, side, years):
    """Assumed yearly cost in fraction of the position. Negative means the holder is paid."""
    us, eu, jp = np.array([RATES[int(y)] for y in np.atleast_1d(years)]).T
    carry = {"EUR_USD": us - eu, "USD_JPY": jp - us, "SPX500_USD": us - DIVIDEND}.get(name, us if name in ("XAU_USD", "XAG_USD", "XPT_USD", "XPD_USD") else 0 * us)
    return (np.asarray(side) * carry + (1.0 if name in ("EUR_USD", "USD_JPY") else 2.5)) / 100
