"""Verified M5 bars from 2010 to June 2026, and the 61 stationary fields. Bid and ask are there for the parked trade layer."""

import numpy as np
import pandas as pd

from gx1.features import outside_markets_v1 as outside
from gx1.models import native_m5_selective_direction_v1 as first
from gx1.models import native_m5_selective_direction_v2 as second
from gx1.scripts import run_selective_direction_v1 as run

QUOTES = tuple(f"{side}_{part}" for side in ("bid", "ask") for part in ("open", "high", "low", "close"))


def load(end):
    """The hash-checked tape with quotes beside the mid prices. Nothing from `end` or later."""
    bars = run.load_tape()
    quotes = pd.concat([pd.read_parquet(run.TAPE / f"year={y}/part-000.parquet", columns=["time", *QUOTES])
                        for y in range(first.FIRST_YEAR, 2027)], ignore_index=True)
    first.need(quotes.time.equals(bars.time), "QUOTE_ROWS")
    bars = pd.concat([bars, quotes[list(QUOTES)]], axis=1)
    first.need((bars.ask_close >= bars.bid_close).all(), "QUOTE_SIDES")
    return bars[bars.time < pd.Timestamp(end, tz="UTC")].reset_index(drop=True)


def fields(bars):
    """Returns, distances, oscillators, bar shapes, volatility and clock. Each is a ratio, so the price level is gone."""
    return second.features(bars)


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
