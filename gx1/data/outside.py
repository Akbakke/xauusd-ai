"""Prices of other markets and the release calendar, each read only when its checksum is right."""

import io

import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM, checked, need, until

FIVE = pd.Timedelta("5min")
EVENTS = ("cpi", "fomc", "gdp", "nfp", "ppi", "retail")
# The source page also lists days when old figures were revised. These were taken for the release itself: the right day, or nothing.
# Settled 30 December 2026 by the source page, by three GDP estimates a quarter and one retail report a month, and by BEA for 2014 and 2021.
# The Fed decision of 30 January 2013 came 14:15 and not 14:00: gold stood still for three bars and then moved nine dollars in the next
WRONG = {"gdp": {"2009-08-17": "2009-08-27", "2011-08-08": None, "2013-11-01": "2013-11-07", "2014-01-10": None, "2014-09-17": "2014-09-26", "2016-09-08": None, "2017-11-16": None, "2020-09-16": None,
                 "2021-08-20": "2021-08-26", "2021-09-24": "2021-09-30", "2023-11-17": None},
         "fomc": {"2013-01-30": "2013-01-30 14:15"},
         "retail": {k: None for k in ("2010-04-30", "2011-04-29", "2012-04-30", "2013-05-31", "2018-05-25", "2021-04-26", "2022-04-25", "2023-04-24")}}
# Planned reports that were called off, and from when everybody knew. Shutdowns from 1 October 2013, 1 October 2025 and 31 January 2026
CALLED_OFF = (("2013-10-04 12:30", "2013-10-01 04:00"), ("2025-10-03 12:30", "2025-10-01 04:00"), ("2026-02-06 13:30", "2026-02-03 00:00"))
# Reports due from the first day and before the second got their new date only after the third, or a little earlier. Fed meetings stood
TOLD_LATE = (("2013-10-01", "2013-12-01", "2013-10-18"), ("2025-10-01", "2025-11-01", "2025-10-11"), ("2025-11-01", "2025-11-21", "2025-11-15"), ("2025-11-21", "2026-01-01", "2025-11-22"), ("2026-02-11", "2026-02-14", "2026-02-05"))


def _log_close(d, name):
    """Log of the closes, indexed by the end of the bar: that is when they became known."""
    d = d[d.time < SEALED_FROM]
    need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), name)
    return pd.Series(np.log(d.close.to_numpy(float)), pd.DatetimeIndex(d.time) + FIVE)


def seen(series, ends, oldest):
    """The newest value known at each of the times `ends`. Missing when it is older than `oldest`."""
    ends, known = (pd.DatetimeIndex(x).as_unit("ns").asi8 for x in (ends, series.index))
    at = np.searchsorted(known, ends, side="right") - 1
    ok = (at >= 0) & (ends - known[np.maximum(at, 0)] <= pd.Timedelta(oldest).value)
    return np.where(ok, series.to_numpy()[np.maximum(at, 0)], np.nan)


def five_minute(market):
    """From October 2015."""
    return _log_close(checked.table(checked.OUTSIDE / f"{market}_M5.parquet", ("time", "close")), market)


def notes(end=SEALED_FROM):
    """US ten-year note prices since November 2011: two files in one row, by the end of the bar."""
    old = _log_close(checked.table(checked.NOTES_OLD / "USB10Y_USD_M5.parquet", ("time", "close")), "USB10Y_USD")
    both = pd.concat([old, five_minute("USB10Y_USD")])
    need(both.index.is_unique and both.index.is_monotonic_increasing, "NOTE_TIMES")
    return both[both.index <= until(end)]


def euro(first=2015):
    """Five-minute euro closes made from one-minute quotes."""
    d = checked.years(checked.EURO, first, 2026, ("time", "close"))
    d = d[d.time < SEALED_FROM]
    need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), "EURO")
    five = d.set_index("time").close.resample("5min").last().dropna()
    return pd.Series(np.log(five.to_numpy(float)), five.index + FIVE)


def events():
    """When US numbers and Fed decisions were due, June 2009 to June 2026. It says when, never what they showed."""
    e = pd.read_csv(io.BytesIO(checked.raw(checked.CALENDAR)), parse_dates=["release_utc"])
    need(set(e.event) == set(EVENTS) and e.release_utc.is_monotonic_increasing and (e.release_utc < SEALED_FROM).all(), "CALENDAR")
    for event, days in WRONG.items():
        for day, right in days.items():
            at = (e.event == event) & (e.release_utc.dt.strftime("%Y-%m-%d") == day)
            need(at.sum() == 1, f"CALENDAR {event} {day}")
            e.loc[at, "release_utc"] = pd.NaT if right is None else pd.Timestamp(right if " " in right else f"{right} 08:30", tz="America/New_York").tz_convert("UTC")
    return e.dropna().sort_values(["release_utc", "event"], ignore_index=True)


def plans():
    """`events` as they were known at the time: from `seen_from` until `seen_to` a report stood in the plans. `came` is false for those called off."""
    e = events().assign(seen_from=pd.Timestamp("1970-01-01", tz="UTC"), seen_to=SEALED_FROM, came=True)
    day = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
    for first, last, told in TOLD_LATE:
        e.loc[(e.event != "fomc") & (e.release_utc >= day(first)) & (e.release_utc < day(last)), "seen_from"] = day(told)
    off = pd.DataFrame([dict(release_utc=day(t), event="nfp", seen_from=day("1970-01-01"), seen_to=day(known), came=False) for t, known in CALLED_OFF])
    return pd.concat([e, off]).sort_values(["release_utc", "event"], ignore_index=True)
