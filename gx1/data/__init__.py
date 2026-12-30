"""Prices and calendars. One end date and one checksum table for everything that is read.

SEALED_FROM  no price or event from this day is used by anything. The tools that fetch gold and other markets refuse it too, and so does
             the old forecast log of the selective model, which therefore stands still. Older tools that are told which file or end date
             to use, go through `until` or `checked.before_seal`. Daily files that were fetched whole in October 2026 (US yields, VIX, the
             dollar index, the gold fund, futures positions) are cut by date before their values are used
NEW_VAULT    the next untouched period for gold starts here. Prices between the two are not used, neither to learn nor as proof:
             July to December 2026 has already judged a model twice
"""

import pandas as pd

SEALED_FROM = pd.Timestamp("2026-07-01", tz="UTC")
NEW_VAULT = pd.Timestamp("2027-01-01", tz="UTC")


def need(ok, reason):
    if not ok:
        raise ValueError("DATA_" + reason)


def until(end):
    """`end` as a time, never later than the seal."""
    end = pd.Timestamp(end)
    end = end.tz_localize("UTC") if end.tz is None else end.tz_convert("UTC")
    need(end <= SEALED_FROM, f"SEALED_PRICES {end.date()}")
    return end
