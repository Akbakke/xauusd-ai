"""Selective XAUUSD direction: UP, DOWN or UNSURE from closed native M5 bars.

Target: which side of close +-0.75 x last closed H1 ATR14 is reached first
within the next twelve contiguous M5 bars. Higher timeframes are causal rolling
windows over M5. No M1, external data, orders or trade economics.
"""

import numpy as np
import pandas as pd

BAR_NS = 300 * 10**9
HORIZON = 12
BARRIER_ATR = 0.75
WARMUP_BARS = 20_000
PURGE_BARS = 288
FIRST_YEAR = 2010
TIERS = {"SURE_10": 0.90, "SURE_2": 0.98}
HGB = dict(max_iter=120, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=400,
           l2_regularization=10, random_state=7)
WINDOWS = {"five_years": 5, "all_since_2010": None}
COLUMNS = ("time", "open", "high", "low", "close", "volume")


def need(ok, reason):
    if not ok:
        raise ValueError("SELECTIVE_DIRECTION_" + reason)


def check_bars(bars):
    need(set(COLUMNS) <= set(bars.columns) and len(bars) > 0, "COLUMNS")
    need(str(bars.time.dt.tz) == "UTC", "UTC_CLOCK")
    t = clock(bars)
    need((np.diff(t) > 0).all() and (t % BAR_NS == 0).all(), "ORDERED_M5_GRID")
    p = bars[["open", "high", "low", "close"]].to_numpy(float)
    need(np.isfinite(p).all() and (p > 0).all() and (p[:, 1] >= p.max(1)).all() and (p[:, 2] <= p.min(1)).all(), "OHLC")
    return bars


def clock(bars):
    """Bar open time in UTC nanoseconds. The bar is known one bar later."""
    return bars.time.astype("datetime64[ns, UTC]").astype("int64").to_numpy()


def features(bars):
    c, h, low_, o = (bars[k].to_numpy(float) for k in ("close", "high", "low", "open"))
    close, lc = pd.Series(c), pd.Series(np.log(c))
    r, prev = lc.diff(), np.r_[c[0], c[:-1]]
    tr = pd.Series(np.maximum(h, prev) - np.minimum(low_, prev)) / c
    vol = {n: np.sqrt((r**2).rolling(n).mean()) for n in (12, 276, 5520)}
    x = {f"ret{n}": lc.diff(n) / (vol[276] * np.sqrt(n))
         for n in (1, 2, 3, 6, 12, 24, 48, 96, 276, 552, 1380, 5520, 17000)}
    for tf, m in (("m5", 1), ("m15", 3), ("h1", 12), ("h4", 48), ("d1", 276)):
        atr = tr.rolling(14 * m).mean() * np.sqrt(m)
        for span in (20, 50, 200):
            x[f"ema{span}_{tf}"] = (lc - lc.ewm(span=span * m, adjust=False).mean()) / atr
        move = lc.diff(m)
        up, down = (move.clip(lower=0).rolling(14 * m).mean(), (-move.clip(upper=0)).rolling(14 * m).mean())
        x[f"rsi_{tf}"] = up / (up + down)
        top, floor = pd.Series(h).rolling(20 * m).max(), pd.Series(low_).rolling(20 * m).min()
        x[f"donch_{tf}"] = (close - floor) / (top - floor)
        first = pd.Series(o).shift(m - 1)
        high, low = pd.Series(h).rolling(m).max(), pd.Series(low_).rolling(m).min()
        span_ = (high - low).replace(0, np.nan)
        x[f"body_{tf}"], x[f"clv_{tf}"] = (c - first) / span_, (c - low) / span_
        x[f"rng_{tf}"] = np.log((span_ / c) / atr)
    x["v12_276"], x["v276_5520"] = np.log(vol[12] / vol[276]), np.log(vol[276] / vol[5520])
    v = pd.Series(np.log1p(bars.volume.to_numpy(float)))
    x["volz"] = (v - v.rolling(276).mean()) / v.rolling(276).std()
    day = bars.time.dt.floor("D").reset_index(drop=True)
    g = pd.DataFrame({"h": h, "l": low_}).groupby(day)
    for name, level in (("pdh", g.h.max().shift(1)), ("pdl", g.l.min().shift(1))):
        x[name] = (c - level.reindex(day).to_numpy()) / c / vol[276]
    hour = (bars.time.dt.hour + bars.time.dt.minute / 60).to_numpy()
    x["hs"], x["hc"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12)
    x["dow"] = bars.time.dt.dayofweek.to_numpy()
    return pd.DataFrame(x).replace([np.inf, -np.inf], np.nan).astype("float32")


def h1_atr(bars):
    """Wilder ATR14 of the last H1 bar already closed when each M5 bar closes."""
    h1 = bars.set_index("time").resample("1h").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    prev = h1.close.shift()
    tr = pd.concat([h1.high - h1.low, (h1.high - prev).abs(), (h1.low - prev).abs()], axis=1).max(axis=1)
    atr = np.r_[np.nan, tr.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()]
    closed = clock(h1.reset_index()) + 12 * BAR_NS
    return atr[np.searchsorted(closed, clock(bars) + BAR_NS, side="right")]


def first_side(bars):
    """side: +1, -1, or 0 (no hit, or both in one bar). resolved: twelve contiguous later bars exist."""
    t, c, h, low = clock(bars), *(bars[k].to_numpy(float) for k in ("close", "high", "low"))
    n, reach = len(t), BARRIER_ATR * h1_atr(bars)
    side, done, resolved = np.zeros(n, np.int8), np.zeros(n, bool), np.zeros(n, bool)
    resolved[: max(n - HORIZON, 0)] = t[HORIZON:] - t[: max(n - HORIZON, 0)] == HORIZON * BAR_NS
    for k in range(1, min(HORIZON, n - 1) + 1):
        up, down = np.zeros(n, bool), np.zeros(n, bool)
        up[:-k], down[:-k] = h[k:] >= (c + reach)[:-k], low[k:] <= (c - reach)[:-k]
        new = ~done & (up | down)
        side[new & up & ~down], side[new & down & ~up] = 1, -1
        done |= up | down
    resolved &= np.isfinite(reach)
    return np.where(resolved, side, 0).astype(np.int8), resolved, reach


def fit_rows(years, side, start_row, first_year):
    """Decided rows whose outcome closed well before the first forecast row."""
    i = np.arange(len(side))
    return np.flatnonzero((i > WARMUP_BARS) & (i < start_row - PURGE_BARS) & (side != 0) & (years >= first_year))


def fit(x, side, rows):
    from sklearn.ensemble import HistGradientBoostingClassifier

    need(len(rows) > 5000 and set(np.unique(side[rows])) == {-1, 1}, "FIT_SUPPORT")
    return HistGradientBoostingClassifier(**HGB).fit(x[rows], side[rows] > 0)


def cutoffs(earlier_p_up):
    """Confidence limits from earlier out-of-sample forecasts, never from the scored period."""
    need(len(earlier_p_up) > 5000 and np.isfinite(earlier_p_up).all(), "CUTOFF_SUPPORT")
    return {k: float(np.quantile(np.abs(earlier_p_up - 0.5), q)) for k, q in TIERS.items()}


def tier(p_up, limits):
    """0 unsure, 1 among the surest 10 percent, 2 among the surest 2 percent."""
    sure = np.abs(np.asarray(p_up) - 0.5)
    return (sure > limits["SURE_10"]).astype(int) + (sure > limits["SURE_2"]).astype(int)


def call(p_up, limits):
    return "UNSURE" if int(tier(p_up, limits)) == 0 else ("UP" if p_up > 0.5 else "DOWN")
