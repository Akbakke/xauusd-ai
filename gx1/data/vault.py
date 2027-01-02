"""Gold, the VIX and the release calendar from 1 January 2027. One plan may open them, once: docs/PHASE_1D_2027_V1.md. Everything else in gx1 still stops at the seal, which has not moved.

WINDOW   from NEW_VAULT until END. A row outside it stops the reading, and is not just cut away: the prices of July to December 2026 must never come along
OPENS    nothing of it is fetched or read before this day. It is a week after END, since the source mends its last bars for a while
FILES    three, in FOLDER. Each is read only when its checksum stands in gx1.data.checked.SHA, where it is written when the vault is opened
           XAU_USD_M5.parquet     COLUMNS of the old tape: M5 bars of XAU_USD from OANDA by the time they opened, mid, bid and ask, whole bars only
           VIXCLS.csv        observation_date,VIXCLS as FRED gives it for these days alone
           EVENTS.csv        release_utc,event,known_from,seen_to,came: when US numbers and Fed decisions were due, by the rules of the plan. It is settled before gold is fetched
CHECKS   they count, and never tell a price. Bars from when gold is shut are taken out, as they were from the old tape, and so are up to BROKEN broken ones. More than that stops the reading. So does a
         file that lacks its beginning, its end or more than HOLE of its bars, and a calendar without the dates that were out when the plan was locked. Nothing is mended or made up: a window without
         its bars falls out by itself

    python -m gx1.data.vault --calendar FILE     whether the calendar can be used. It holds no price, so this may be asked at any time, and it is asked before gold is fetched
    python -m gx1.data.vault                     counts and checksums of the three files, before the checksums are written down. It stops at all that the readers stop at
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar

from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
from gx1.data import NEW_VAULT, SEALED_FROM, checked, need, outside
from gx1.data.gold import COLUMNS, MID

END = pd.Timestamp("2028-09-02", tz="UTC")  # a Saturday
OPENS = END + pd.Timedelta("7D")
FOLDER = checked.RESEARCH / "GOLD_2027_V1"
NEW_YORK, FIVE, WHOLE_DAY = "America/New_York", pd.Timedelta("5min"), 276  # bars from 18:00 to 17:00
SIDES = ("bid", "ask")
LATER = pd.Timedelta("3D")  # a release this long after END is still seen coming
FEWEST_VIX = 0.95  # of the weekdays that are no holiday
BROKEN, CENTS = 20, 0.02  # how many bars may be broken, and how far in dollars a middle may be from between its sides. It was never over 0.0005 from 2007 to June 2026
LEAP = 0.10  # a bar as long as this, or as far from the last sound close, is a fault. The longest from 2009 to June 2026 was 0.056, and the farthest 0.024
HOLE, MUCH = 0.10, 0.006  # share of the bars of ordinary days that may be missing, and from where it is told beside the answer. The worst half-year since 2016 lacked 0.003
FILES = ("XAU_USD_M5.parquet", "VIXCLS.csv", "EVENTS.csv")
# What was out on 2 January 2027: all of 2027, and one Fed decision of 2028
PUBLISHED, PUBLISHED_SHA = Path(__file__).resolve().parents[2] / "configs/research/US_RELEASES_2027_AS_PUBLISHED_20270102.csv", "c1461ab5ca431a4d629d304b65f074b7a5ff25fec7f29205fdc85027a4211acb"
ALSO = (("2028-01-26", "fomc"),)
ALWAYS = pd.Timestamp("1990-01-01", tz="UTC")  # what stood in the plans all along is known from here, as in gx1.data.outside.plans
LAST_YEAR, FEWEST_LAST = ("2028-01-01", "2028-09-01"), dict.fromkeys(outside.EVENTS, 5) | dict(fomc=4)  # eight months, and how many of each kind there must be at the least


def opened(now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    need(now >= OPENS, f"VAULT_OPENS {OPENS.date()}")


def _raw(name):
    opened()
    return checked.raw(FOLDER / name)


def _bars(data):
    bars, out = sound(pd.read_parquet(io.BytesIO(data)), NEW_VAULT, END)
    whole(bars, NEW_VAULT, END)
    return bars, out


def _events(data):
    new = pd.read_csv(io.BytesIO(data))
    need({"release_utc", "known_from", "seen_to"} <= set(new), "VAULT_EVENTS")
    for k in ("release_utc", "known_from", "seen_to"):  # a day alone, and one with its clock, may stand in the same column
        new[k] = pd.to_datetime(new[k], utc=True, format="ISO8601").dt.as_unit("ns")
    settled(new)
    return joined(new, NEW_VAULT, END)


def gold():
    """The bars, as gx1.data.gold.load gives the old ones."""
    return _bars(_raw(FILES[0]))[0]


def vix():
    """By the time each value was known, 17:00 in New York the same day, as in gx1.data.outside.daily."""
    return daily(_raw(FILES[1]).decode(), NEW_VAULT, END)


def plans():
    """The old plans, and then those of the vault. What was due from July to December 2026 is not there, and no field looks back that far."""
    return _events(_raw(FILES[2]))


def control():
    """What the plan asks for between the fetch and the trial."""
    opened()
    data = {name: (FOLDER / name).read_bytes() for name in FILES}
    (bars, out), values = _bars(data[FILES[0]]), daily(data[FILES[1]].decode(), NEW_VAULT, END)
    return dict(sha256={k: hashlib.sha256(v).hexdigest() for k, v in data.items()}, bars=len(bars), **out, **clock(bars), **missing(bars, NEW_VAULT, END), vix=len(values), **calendar(data[FILES[2]]))


def calendar(data):
    """How many lines the calendar has, how many releases came and did not come, how many lines were not known all along, how many releases were first told of later, how many lines have another clock
    than the usual one, how many that came on a weekend, and the fewest days between two of a kind that came. Two of a kind were never closer than 15 days before 2027. Less, or more that were told of
    later than did not come, is likely a moved one that is marked as come twice."""
    events = _events(data)
    events = events[events.release_utc >= NEW_VAULT]
    came, not_come = (int(events[events.came == on].groupby(["release_utc", "event"]).ngroups) for on in (True, False))
    there = events[events.came].drop_duplicates(["release_utc", "event"])
    return dict(events=len(events), came=came, not_come=not_come, told_later=int((events.known_from > ALWAYS).sum()),
                new_dates=int((events.groupby(["release_utc", "event"]).known_from.min() > ALWAYS).sum()), other_clock=int((~usual(events)).sum()), on_weekends=int((there.release_utc.dt.tz_convert(NEW_YORK).dt.dayofweek > 4).sum()),
                fewest_days_between=int(there.sort_values("release_utc").groupby("event").release_utc.diff().min().days))


# What the files must be


def sound(bars, begins, end):
    """(the bars, how many were taken out and why). Stops when one is from another time than it should be, or when more than BROKEN are broken."""
    need(tuple(bars.columns) == COLUMNS and bars.time.dtype == pd.DatetimeTZDtype("ns", "UTC") and all(bars[k].dtype == float for k in COLUMNS if k not in ("time", "volume")) and bars.volume.dtype == np.int64, "VAULT_COLUMNS")
    need(len(bars) and bars.time.iloc[0] >= begins and bars.time.iloc[-1] < end and bars.time.is_monotonic_increasing and bars.time.is_unique, "VAULT_TIMES")
    need((bars.time.dt.floor("5min") == bars.time).all(), "VAULT_CLOCK")
    shut = np.asarray(scheduled_weekly_closure_mask(bars.time), bool)
    bars = bars[~shut]
    price = bars[[k for k in COLUMNS if k not in ("time", "volume")]].to_numpy()
    good = np.isfinite(price).all(1) & (price > 0).all(1) & (bars.volume >= 0).to_numpy()
    for side in ("", *(f"{s}_" for s in SIDES)):
        start, high, low, close = (bars[f"{side}{k}"] for k in MID[:4])
        good &= ((high >= np.maximum(start, close)) & (low <= np.minimum(start, close))).to_numpy()
    for k in MID[:4]:
        bid, ask = bars[f"bid_{k}"], bars[f"ask_{k}"]
        good &= ((bid <= ask) & (bars[k] >= bid - CENTS) & (bars[k] <= ask + CENTS)).to_numpy()
    good &= ((bars.close - (bars.bid_close + bars.ask_close) / 2).abs() <= CENTS).to_numpy()
    far = ((bars.high - bars.low) > LEAP * bars.low).to_numpy()
    good &= ~far
    last, rested, jumps = np.nan, False, 0
    for i, (start, close, rest) in enumerate(zip(bars.open.to_numpy(), bars.close.to_numpy(), (bars.time.diff() >= pd.Timedelta("1h")).to_numpy())):
        rested |= bool(rest)
        if good[i]:
            step = abs(start - last) > LEAP * last
            if step and not rested:  # held against the last sound one, so a run of wrong bars is found whole, and the good bar after it is kept
                good[i], far[i] = False, True
                continue
            last, rested, jumps = close, False, jumps + int(step)  # over a break of an hour or more the price may have moved that far, so it is only told
    broken = int((~good).sum())
    need(broken <= BROKEN, f"VAULT_BROKEN {broken}")
    return bars[good].reset_index(drop=True), dict(when_shut=int(shut.sum()), broken=broken, leaps=int(far.sum()), jumps=jumps)


def clock(bars):
    """The share of the weeks whose first bar opened at 18:00 on Sunday, and whose last opened at 16:55 on Friday, in New York. From 2010 to June 2026 each year had 0.94 to 0.98 and 0.83 to 0.96. A tape
    whose clock is wrong, if only in winter, has far less in one of them."""
    ny = pd.Series(bars.time.dt.tz_convert(NEW_YORK).dt.tz_localize(None).to_numpy())
    week = ny.groupby((ny + pd.Timedelta("7h")).dt.to_period("W"))
    first, last = (t.dt.dayofweek * 1440 + t.dt.hour * 60 + t.dt.minute for t in (week.min(), week.max()))
    return dict(opens_at_six=float((first == 6 * 1440 + 1080).mean()), closes_at_five=float((last == 4 * 1440 + 1015).mean()))


def whole(bars, begins, end):
    """Stops when the beginning or the end is not there, or when so much is missing that the file cannot be the whole one."""
    need(bars.time.iloc[0] < begins + pd.Timedelta("4D") and bars.time.iloc[-1] >= end - pd.Timedelta("4h"), "VAULT_CUT_SHORT")
    share = missing(bars, begins, end)["share"]
    need(share <= HOLE, f"VAULT_HOLES {share:.3f}")


def per_day(bars):
    """Bars in each trading day, which ends 17:00 in New York."""
    return bars.groupby((bars.time.dt.tz_convert(NEW_YORK).dt.tz_localize(None) + pd.Timedelta("7h")).dt.normalize()).size()


def quiet(first, last):
    """Weekdays when gold is shut or closes early: US holidays, Good Friday, the day after Thanksgiving, and the days round Christmas and New Year."""
    days = pd.date_range(first, last)
    thanks = [d + pd.Timedelta("1D") for d in days if d.month == 11 and d.dayofweek == 3 and 22 <= d.day <= 28]
    return set(USFederalHolidayCalendar().holidays(first, last)) | set(GoodFriday.dates(first, last)) | set(thanks) | {d for d in days if (d.month, d.day) in ((12, 24), (12, 25), (12, 26), (12, 31), (1, 1), (1, 2))}


def missing(bars, begins, end):
    """Of the ordinary days: how many there were, the share of their bars that is missing and whether that is over MUCH, which lack more than half an hour, and how many days of any kind are longer than
    they used to be. What a long day has too many of does not fill a hole in another."""
    had, last = per_day(bars), (end - pd.Timedelta("1ns")).tz_localize(None).normalize()
    days = pd.bdate_range(begins.tz_localize(None).normalize(), last)
    days = days[~days.isin(list(quiet(days[0], days[-1])))]
    had = had.reindex(days, fill_value=0)
    share = float(1 - had.clip(upper=WHOLE_DAY).sum() / (WHOLE_DAY * len(days)))
    return dict(days=len(days), share=share, much=share > MUCH, short=[str(d.date()) for d in days[had < WHOLE_DAY - 6]], long=int((per_day(bars) > WHOLE_DAY).sum()))


def daily(text, begins, end):
    first, last = (f"{t:%Y-%m-%d}" for t in (begins, end))
    head, *rows = [line.split(",") for line in text.splitlines() if line] or [[]]
    need(head == ["observation_date", "VIXCLS"], "VAULT_VIX_HEAD")
    need(all(len(r) == 2 and first <= r[0] < last for r in rows), "VAULT_VIX_DAYS")
    rows = [(d, v) for d, v in rows if v not in ("", ".")]
    day = pd.DatetimeIndex([d for d, _ in rows])
    week = pd.bdate_range(begins.tz_localize(None), end.tz_localize(None) - pd.Timedelta("1D"))
    week = week[~week.isin(list(quiet(week[0], week[-1])))]
    need(day.is_monotonic_increasing and day.is_unique and week.isin(day).mean() >= FEWEST_VIX, "VAULT_VIX")
    out = pd.Series([float(v) for _, v in rows], (day + pd.Timedelta("17h")).tz_localize(NEW_YORK).tz_convert("UTC"))
    need((out > 0).all(), "VAULT_VIX")
    return out


def usual(new):
    """Which lines are at the usual clock in New York: 14:00 for the Fed and 08:30 for all the others."""
    return new.release_utc.dt.tz_convert(NEW_YORK).dt.strftime("%H:%M") == np.where(new.event == "fomc", "14:00", "08:30")


def settled(new):
    """Stops when the calendar cannot be the whole one: every day in New York that was out when the plan was locked, whether the number came then or not, enough of each kind in 2028, and the usual clock in
    New York for all that stood there all along. One hour wrong is the likeliest slip when dates are written by hand. Days and not UTC, since the USA may stop changing its clocks."""
    day = lambda t: t.dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")  # noqa: E731
    due = pd.read_csv(io.BytesIO(checked.raw(PUBLISHED, PUBLISHED_SHA)), parse_dates=["release_utc"])
    lost = {*zip(day(due.release_utc), due.event), *ALSO} - {*zip(day(new.release_utc), new.event)}
    need(not lost, f"VAULT_EVENTS_LOST {len(lost)}")
    first, last = (pd.Timestamp(d, tz="UTC") for d in LAST_YEAR)
    many = new[new.release_utc.between(first, last)].groupby("event").release_utc.nunique()
    need(all(many.get(k, 0) >= n for k, n in FEWEST_LAST.items()), f"VAULT_EVENTS_OF_2028 {many.to_dict()}")
    need(usual(new)[new.known_from <= ALWAYS].all(), "VAULT_EVENT_CLOCK")


def joined(new, begins, end):
    """The old plans with the new ones behind them. A date that nobody could know of before the number came is known from that very minute."""
    old = outside.plans()
    need(tuple(new.columns) == tuple(old.columns) and set(new.event) == set(outside.EVENTS) and new.came.dtype == bool, "VAULT_EVENTS")
    need(new.release_utc.between(begins, end + LATER, inclusive="left").all() and (new.known_from <= new.release_utc).all() and (new.known_from <= new.seen_to).all(), "VAULT_EVENT_TIMES")
    new = new.sort_values(["release_utc", "event", "known_from"])
    again = ((new.release_utc == new.release_utc.shift()) & (new.event == new.event.shift())).to_numpy()
    need(not (again & (new.known_from < new.seen_to.shift()).to_numpy()).any() and (new.groupby(["release_utc", "event"]).came.nunique() == 1).all(), "VAULT_EVENT_TWICE")
    need((new[new.came].groupby(["release_utc", "event"]).seen_to.max().reset_index().eval("seen_to >= release_utc")).all(), "VAULT_RELEASE_NOBODY_SAW")  # one that was hidden for a while has a row that ends there, and one that does not
    return pd.concat([old[old.release_utc < SEALED_FROM], new], ignore_index=True).sort_values(["release_utc", "event", "known_from"], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calendar", type=Path)
    alone = parser.parse_args().calendar
    print(json.dumps(control() if alone is None else calendar(alone.read_bytes()), indent=1))
