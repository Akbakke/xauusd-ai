"""Gold M5 bars from March 2006 to June 2026, mid prices with bid and ask beside them, without the dead weekend bars.

From June 2009 it is the cleaned tape. Before that the older tape is used, and the same rule removes what lies between
Friday 17:00 and Sunday 18:00 in New York. The two tapes are equal bar for bar where both have one.
"""

import pandas as pd

from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
from gx1.data import SEALED_FROM, checked, need, until
from gx1.models import native_m5_selective_direction_v1 as model

MID = ("open", "high", "low", "close", "volume")
QUOTES = tuple(f"{side}_{part}" for side in ("bid", "ask") for part in ("open", "high", "low", "close"))
COLUMNS = ("time", *MID, *QUOTES)
FIRST = "2006-01-01"  # the averages warm up from here
CLEAN_FROM = pd.Timestamp("2009-06-01", tz="UTC")


def joined(old, clean):
    """Older bars before the first clean one, by the same weekend rule."""
    old = old[(old.time < CLEAN_FROM) & ~scheduled_weekly_closure_mask(old.time)]
    return pd.concat([old, clean], ignore_index=True)


def load(end=SEALED_FROM, first=FIRST):
    """Every bar that opened from `first` and before `end`."""
    end, first = until(end), pd.Timestamp(first, tz="UTC")
    last = (end - pd.Timedelta("1ns")).year
    clean = checked.years(checked.GOLD, max(first.year, 2009), last, COLUMNS) if last >= 2009 else pd.DataFrame(columns=COLUMNS)
    bars = joined(checked.years(checked.GOLD_OLD, max(first.year, 2006), min(last, 2009), COLUMNS), clean) if first < CLEAN_FROM else clean
    bars = model.check_bars(bars[(bars.time >= first) & (bars.time < end)].reset_index(drop=True))
    need((bars.ask_close >= bars.bid_close).all() and (bars.ask_open >= bars.bid_open).all(), "QUOTE_SIDES")
    need(bars.time.iloc[-1] < SEALED_FROM, "SEALED_PRICES")
    return bars


def minutes(first=2011, last=2026):
    """One-minute bars, mid prices. Only to see whether the clock of the files is right: they are never used for a direction."""
    bars = checked.years(checked.GOLD_MINUTES, first, last, ("time", "open", "high", "low", "close", "volume"))
    need(bars.time.is_monotonic_increasing and bars.time.is_unique and bars.time.iloc[-1] < SEALED_FROM, "MINUTES")
    return bars
