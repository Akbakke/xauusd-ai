"""Selective XAUUSD direction, version 2: one hour and four hours, taught that up and down are mirror images.

Question per horizon: which side of the close is reached first, 0.75 H1 ATR within 12 M5 bars or 1.5 within 48.
Against version 1:
- Half of the trees see every training row twice, as it is and turned upside down with the opposite answer.
  The other half are trained as in version 1. The forecast is the mean of all four.
- Four hours is added beside one hour.
- Sunday evening belongs to Monday. On Mondays, yesterday's high and low are therefore Friday's, not those of a
  few hours, and on Tuesdays they include Sunday evening.
Inputs are closed M5 bars only. No M1, futures, external data, orders or trade economics.
"""

import numpy as np
import pandas as pd

from gx1.features import level_tests_v1 as levels
from gx1.models import native_m5_selective_direction_v1 as v1

HORIZONS = {"ONE_HOUR": (12, 0.75), "FOUR_HOURS": (48, 1.5)}
ARMS = ("PLAIN", "MIRROR")
PARTS = tuple((window, arm) for window in v1.WINDOWS for arm in ARMS)


def features(bars):
    """The 61 fields of version 1, with Sunday evening counted as part of Monday in yesterday's high and low."""
    x, day = v1.features(bars), bars.time.dt.floor("D").reset_index(drop=True)
    day += pd.to_timedelta((day.dt.dayofweek == 6).astype(int), unit="D")
    g = pd.DataFrame({"h": bars.high.to_numpy(float), "l": bars.low.to_numpy(float)}).groupby(day)
    c = bars.close.to_numpy(float)
    vol = np.sqrt((pd.Series(np.log(c)).diff() ** 2).rolling(276).mean())
    for name, level in (("pdh", g.h.max().shift(1)), ("pdl", g.l.min().shift(1))):
        x[name] = ((c - level.reindex(day).to_numpy()) / c / vol).replace([np.inf, -np.inf], np.nan).astype("float32")
    return x


def turned(x):
    """The same moments with the market upside down."""
    return levels.turned(x, np.full(len(x), -1)).astype("float32")


def purge(horizon):
    return max(v1.PURGE_BARS, HORIZONS[horizon][0] + 12)


def fit_rows(years, side, start_row, window, year, horizon):
    """Decided rows whose outcome closed before the first forecast row."""
    length, at = v1.WINDOWS[window], np.arange(len(side))
    since = v1.FIRST_YEAR if length is None else year - length
    return np.flatnonzero((at > v1.WARMUP_BARS) & (at < start_row - purge(horizon)) & (side != 0) & (years >= since))


def fit(x, z, side, rows, arm):
    """`z` is `x` turned."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    if arm == "PLAIN":
        return v1.fit(x, side, rows)
    v1.need(len(rows) > 5000 and set(np.unique(side[rows])) == {-1, 1}, "FIT_SUPPORT")
    up = side[rows] > 0
    return HistGradientBoostingClassifier(**v1.HGB).fit(np.concatenate([x[rows], z[rows]]), np.r_[up, ~up])


def chance_up(trees, x, z, arm):
    p = trees.predict_proba(x)[:, 1]
    return p if arm == "PLAIN" else (p + 1 - trees.predict_proba(z)[:, 1]) / 2


def forecast(fits, x):
    """`fits` is {horizon: {part: trees}}, `x` the frame from features. Chance that the upper side comes first."""
    a, b = x.to_numpy(), turned(x).to_numpy()
    return {h: np.mean([chance_up(parts[p], a, b, p[1]) for p in PARTS], axis=0) for h, parts in fits.items()}
