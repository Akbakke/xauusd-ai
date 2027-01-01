"""Prices of other markets and the release calendar, each read only when its checksum is right."""

import io

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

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
# Reports that stood first in the plans and did not come on their day: what, when, and from when that was known. The first was a snowstorm
CALLED_OFF = (("retail", "2010-02-11 13:30", "2010-02-11"), ("nfp", "2013-10-04 12:30", "2013-10-01 04:00"), ("nfp", "2025-10-03 12:30", "2025-10-01 04:00"), ("nfp", "2026-02-06 13:30", "2026-01-31 05:00"))
# While an office was shut nobody could say when its numbers would come: from, until the new dates were told, and whose. The Fed was never shut.
# In 2019 the office for jobs and prices had its money and kept its dates, and in 2026 the other two had theirs
JOBS_AND_PRICES, TRADE = ("nfp", "cpi", "ppi"), ("gdp", "retail")
UNSURE = (("2013-10-01 04:00", "2013-10-18", JOBS_AND_PRICES + TRADE), ("2018-01-20 05:00", "2018-01-23", JOBS_AND_PRICES + TRADE), ("2019-01-15 13:30", "2019-01-31", TRADE),
          ("2025-10-01 04:00", "2025-11-22", JOBS_AND_PRICES + TRADE), ("2026-01-31 05:00", "2026-02-05", JOBS_AND_PRICES))
# New dates that were told by themselves, earlier than the rest: the day after it was told, in UTC
TOLD = {("retail", "2010-02-12 13:30"): "2010-02-11", ("cpi", "2025-10-24 12:30"): "2025-10-11", ("nfp", "2025-11-20 13:30"): "2025-11-15"}


def _log_close(d, name):
    """Log of the closes, indexed by the end of the bar: that is when they became known."""
    d = d[d.time < SEALED_FROM]
    need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), name)
    return pd.Series(np.log(d.close.to_numpy(float)), pd.DatetimeIndex(d.time) + FIVE)


def seen(series, ends, oldest):
    """The newest value known at each of the times `ends`. Missing when it is older than `oldest`."""
    ends, known = (pd.DatetimeIndex(x).as_unit("ns").asi8 for x in (ends, series.index))
    if not len(known):
        return np.full(len(ends), np.nan)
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


def yen():
    """USDJPY since January 2005: two files in one row, by the end of the bar, without the dead bars that opened between Friday and Sunday 17:00 in New York."""
    both = pd.concat([_log_close(checked.table(checked.YEN_OLD / "USD_JPY_M5.parquet", ("time", "close")), "USD_JPY"), five_minute("USD_JPY")])
    need(both.index.is_unique and both.index.is_monotonic_increasing, "YEN_TIMES")
    opened = (both.index - FIVE).tz_convert("America/New_York")
    day, hour = opened.dayofweek, opened.hour
    return both[~((day == 5) | ((day == 4) & (hour >= 17)) | ((day == 6) & (hour < 17)))]


def euro(first=2015):
    """Five-minute euro closes made from one-minute quotes."""
    d = checked.years(checked.EURO, first, 2026, ("time", "close"))
    d = d[d.time < SEALED_FROM]
    need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), "EURO")
    five = d.set_index("time").close.resample("5min").last().dropna()
    return pd.Series(np.log(five.to_numpy(float)), five.index + FIVE)


def daily(name):
    """VIX (VIXCLS) or the real ten-year yield (DFII10) by the time it was known: the VIX 17:00 in New York the same day, the yield 17:00 the next day that is no US holiday. No value
    from the seal on is read."""
    lines = checked.raw(checked.FRED / f"{name}.csv").decode().splitlines()[1:]
    rows = [line.split(",") for line in lines if line[:10] < f"{SEALED_FROM:%Y-%m-%d}" and line[11:] not in ("", ".")]
    known = pd.DatetimeIndex([d for d, _ in rows])
    if {"VIXCLS": False, "DFII10": True}[name]:
        open_ = pd.date_range(known[0], known[-1] + pd.Timedelta("20D"), freq=CustomBusinessDay(calendar=USFederalHolidayCalendar()))
        known = open_[open_.searchsorted(known, side="right")]
    known += pd.Timedelta("17h")
    need(known.is_monotonic_increasing, name)
    out = pd.Series([float(v) for _, v in rows], known.tz_localize("America/New_York").tz_convert("UTC"))
    return out[out.index < SEALED_FROM]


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
    """`events` and the reports that were called off, each with when its date stood in the plans: from `known_from` until `seen_to`.

    A date that was hidden while an office was shut has one row from before and one from when it was told again. `came` is false for a
    report that did not come at that time."""
    def at(t):
        return pd.Timestamp(t, tz="UTC")

    dates = [(due, event, SEALED_FROM, True) for due, event in events()[["release_utc", "event"]].itertuples(index=False)]
    rows = []
    for due, event, gone, came in dates + [(at(due), event, at(gone), False) for event, due, gone in CALLED_OFF]:
        told = TOLD.get((event, due.strftime("%Y-%m-%d %H:%M")))
        since = at("1990-01-01") if told is None else at(told)
        for first, back, whose in UNSURE if told is None else ():
            if event in whose and at(first) < min(due, gone):
                rows.append((due, event, since, at(first), came))
                since = at(back)
        rows.append((due, event, since, gone, came))
    e = pd.DataFrame(rows, columns=["release_utc", "event", "known_from", "seen_to", "came"])
    need((e.known_from <= e.seen_to).all() and (e.known_from < e.release_utc).all(), "PLANS")
    return e.sort_values(["release_utc", "event", "known_from"], ignore_index=True)
