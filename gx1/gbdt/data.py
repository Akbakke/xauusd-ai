"""Verified M5 bars from 2006 to June 2026, and the 61 stationary fields with the clock and the days of New York."""

import numpy as np
import pandas as pd

from gx1.data import gold
from gx1.features import new_york, outside_markets_v1 as outside
from gx1.models import native_m5_selective_direction_v1 as first
from gx1.models import native_m5_selective_direction_v2 as second
from gx1.scripts import run_selective_direction_v1 as run


def load(end, since=gold.FIRST):
    """The cleaned tape with quotes beside the mid prices. Nothing from `end` or later. Finished studies ask for 2010. They no
    longer get the dead weekend bars, so a new run of them can differ a little from the stored one."""
    return gold.load(end, since)


def same_bars(rows, bars):
    """Forecasts stored before 30 December 2026 count bars from 2010 with the dead weekend bars among them.

    Gives the row of the same bar in `bars`, and which of them are still there."""
    old, now = (pd.DatetimeIndex(t).as_unit("ns").asi8 for t in (run.load_tape().time, bars.time))
    want = old[np.asarray(rows)]
    at = np.searchsorted(now, want)
    there = (at < len(now)) & (now[np.minimum(at, len(now) - 1)] == want)
    return np.where(there, at, -1), there


def fields(bars):
    """Returns, distances, oscillators, bar shapes, volatility and clock. Each is a ratio, so the price level is gone.

    Against version 2 of the selective model: the hour and the weekday are those of New York, and yesterday is the last trading day
    that ended 17:00 there and has at least 100 bars."""
    x, hour = second.features(bars), new_york.minute(bars.time) / 60
    x["hs"], x["hc"], x["dow"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12), new_york.weekday(bars.time)
    close = bars.close.to_numpy(float)
    usual = np.sqrt((pd.Series(np.log(close)).diff() ** 2).rolling(276).mean()).to_numpy()
    for name, level in zip(("pdh", "pdl"), new_york.yesterday(bars)):
        x[name] = (close - level) / close / usual
    return x.replace([np.inf, -np.inf], np.nan).astype("float32")


def turned(x):
    """The same moments with the market upside down."""
    return second.turned(x)


def others(bars, late=False):
    """Euro, yen, ten-year notes, silver and S&P 500, each hour only after it has ended. `late` shifts them 28 days."""
    return outside.fields(bars, {k: outside.load(v)[0] for k, v in outside.MARKETS.items()}, pd.Timedelta("28D") if late else None)


def turned_others(x):
    """Every one of them is a move, except the age of the newest hour."""
    return (-x).assign(hour_age=x.hour_age)


def atr(bars):
    """Wilder ATR14 of the last H1 bar that had closed when the M5 bar closed."""
    return first.h1_atr(bars)


def drift(x, years):
    """How far the yearly middle of each field wanders, in units of its own usual spread. Large means not stationary."""
    middle = x.groupby(years).median()
    width = (x.quantile(0.75) - x.quantile(0.25)).replace(0, np.nan)
    return ((middle - x.median()).abs().max() / width).sort_values(ascending=False)
