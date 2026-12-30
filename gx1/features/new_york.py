"""The market's own clock: New York time with its summer time, and trading days that end 17:00 there."""

import numpy as np
import pandas as pd

ZONE = "America/New_York"
SEVEN = pd.Timedelta("7h")  # 17:00 in New York becomes midnight
LEAST_BARS = 100  # a day with fewer M5 bars is a holiday or a few hours of a feed, not yesterday


def local(time):
    """New York wall clock of UTC times, without a zone."""
    return pd.Series(pd.DatetimeIndex(time).tz_convert(ZONE).tz_localize(None))


def minute(time):
    ny = local(time)
    return (ny.dt.hour * 60 + ny.dt.minute).to_numpy()


def trading_day(time):
    """Number of the day each bar belongs to. Sunday evening is part of Monday."""
    return pd.factorize((local(time) + SEVEN).dt.floor("D"))[0]


def weekday(time):
    """0 Monday to 4 Friday, by trading day."""
    return (local(time) + SEVEN).dt.dayofweek.to_numpy()


def yesterday(bars, least=LEAST_BARS):
    """High and low of the last trading day that had ended and has at least `least` bars. NaN before the first one."""
    day = trading_day(bars.time)
    g = pd.DataFrame(dict(h=bars.high.to_numpy(float), l=bars.low.to_numpy(float))).groupby(day).agg(h=("h", "max"), l=("l", "min"), n=("h", "size"))
    whole = g.n >= least
    return tuple(np.r_[np.nan, g[k].where(whole).ffill().to_numpy()][day] for k in ("h", "l"))
