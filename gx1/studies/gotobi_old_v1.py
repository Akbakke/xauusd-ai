"""Does USDJPY fall after the Tokyo fix on gotobi days before October 2015 too? The rule of fx_fixes_v1, unchanged, on years it was not found in.

    python -m gx1.studies.gotobi_old_v1 --rehearse          bars and days only, no direction
    python -m gx1.studies.gotobi_old_v1 --out NEW_FOLDER    the test, once

Days, clocks, prices, ATR and intervals are those of fx_fixes_v1. Direction only: no trades, stops, targets, sizes or money.
Plan, demands and result: docs/GOTOBI_OLD_V1.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked, need
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.studies import fx_fixes_v1 as fx

FOLDER = checked.RESEARCH / "OANDA_USDJPY_M5_2005_2015"
MANIFEST_SHA = "d0e484d6887e97fb6a1f6e383c68f8b6a0485daa4a356d8d1f797732960407c7"  # configs/research/USDJPY_M5_20270101_001.json, which fixes market, times and folder
FIRST, LAST = "2005-01-01", "2015-09-30"
OLD = "2005-2015"
PERIODS = {"2005-2009": (FIRST, "2009-12-31"), "2010-2015": ("2010-01-01", LAST), OLD: (FIRST, LAST)}
PARTS = ("2005-2009", "2010-2015")
CLOCKS = ("08:30", "09:00", "09:55", "10:00", "10:30", "11:00")
MOVES = {"RISE_0830_0955": ("08:30", "09:55", 1), "RISE_0900_0955": ("09:00", "09:55", 1), "FALL_0955_1000": ("09:55", "10:00", -1), "FALL_1000_1030": ("10:00", "10:30", -1), "FALL_0955_1030": ("09:55", "10:30", -1), "FALL_0955_1100": ("09:55", "11:00", -1)}
MAIN = ("FALL_0955_1030", "FALL_0955_1000")  # the finding, and the five minutes that were seen in it afterwards

# Weekdays when the banks of Tokyo were shut. National holidays from the Cabinet Office, and 31 December to 3 January
JAPAN = """2005-01-03 2005-01-10 2005-02-11 2005-03-21 2005-04-29 2005-05-03 2005-05-04 2005-05-05 2005-07-18 2005-09-19 2005-09-23 2005-10-10 2005-11-03 2005-11-23 2005-12-23 2006-01-02 2006-01-03 2006-01-09 2006-03-21 2006-05-03 2006-05-04
2006-05-05 2006-07-17 2006-09-18 2006-10-09 2006-11-03 2006-11-23 2007-01-01 2007-01-02 2007-01-03 2007-01-08 2007-02-12 2007-03-21 2007-04-30 2007-05-03 2007-05-04 2007-07-16 2007-09-17 2007-09-24 2007-10-08 2007-11-23 2007-12-24
2007-12-31 2008-01-01 2008-01-02 2008-01-03 2008-01-14 2008-02-11 2008-03-20 2008-04-29 2008-05-05 2008-05-06 2008-07-21 2008-09-15 2008-09-23 2008-10-13 2008-11-03 2008-11-24 2008-12-23 2008-12-31 2009-01-01 2009-01-02 2009-01-12
2009-02-11 2009-03-20 2009-04-29 2009-05-04 2009-05-05 2009-05-06 2009-07-20 2009-09-21 2009-09-22 2009-09-23 2009-10-12 2009-11-03 2009-11-23 2009-12-23 2009-12-31 2010-01-01 2010-01-11 2010-02-11 2010-03-22 2010-04-29 2010-05-03
2010-05-04 2010-05-05 2010-07-19 2010-09-20 2010-09-23 2010-10-11 2010-11-03 2010-11-23 2010-12-23 2010-12-31 2011-01-03 2011-01-10 2011-02-11 2011-03-21 2011-04-29 2011-05-03 2011-05-04 2011-05-05 2011-07-18 2011-09-19 2011-09-23
2011-10-10 2011-11-03 2011-11-23 2011-12-23 2012-01-02 2012-01-03 2012-01-09 2012-03-20 2012-04-30 2012-05-03 2012-05-04 2012-07-16 2012-09-17 2012-10-08 2012-11-23 2012-12-24 2012-12-31 2013-01-01 2013-01-02 2013-01-03 2013-01-14
2013-02-11 2013-03-20 2013-04-29 2013-05-03 2013-05-06 2013-07-15 2013-09-16 2013-09-23 2013-10-14 2013-11-04 2013-12-23 2013-12-31 2014-01-01 2014-01-02 2014-01-03 2014-01-13 2014-02-11 2014-03-21 2014-04-29 2014-05-05 2014-05-06
2014-07-21 2014-09-15 2014-09-23 2014-10-13 2014-11-03 2014-11-24 2014-12-23 2014-12-31 2015-01-01 2015-01-02 2015-01-12 2015-02-11 2015-04-29 2015-05-04 2015-05-05 2015-05-06 2015-07-20 2015-09-21 2015-09-22 2015-09-23""".split()


def load():
    """M5 bars as they came from OANDA, without what stands between the close on Friday and the opening on Sunday, both at 17:00 in New York."""
    receipt = json.loads((FOLDER / "RECEIPT.json").read_text())
    need(receipt["manifest"] == MANIFEST_SHA, "OTHER_MANIFEST")
    bars = checked.table(FOLDER / "USD_JPY_M5.parquet", fx.COLUMNS, receipt["bars"]["USD_JPY"]["sha256"])
    need(bars.time.iloc[0] >= pd.Timestamp(FIRST, tz="UTC") and bars.time.iloc[-1] < pd.Timestamp("2015-10-01", tz="UTC"), "TIMES")
    return model.check_bars(open_week(bars))


def open_week(bars):
    local = bars.time.dt.tz_convert("America/New_York")
    day, hour = local.dt.dayofweek, local.dt.hour
    return bars[~((day == 5) | ((day == 4) & (hour >= 17)) | ((day == 6) & (hour < 17)))].reset_index(drop=True)


def cases(bars, days=None):
    """One row per day, calendar and move, in pips the way that was expected."""
    days, tape = fx.weekdays(FIRST, LAST) if days is None else days, fx.Tape(bars, fx.TOKYO, fx.PIP["USD_JPY"])
    p = {c: tape.at(days, c)[0] for c in CLOCKS}
    atr, told = tape.usual(days, "08:30"), []
    for name, (a, b, way) in MOVES.items():
        told.append(fx.case(days, atr, name, way * (p[b] - p[a])))
    told.append(fx.case(days, atr, "FALL_0955_1030_AFTER_RISE", p["09:55"] - p["10:30"], p["09:55"] > p["08:30"]))
    told, out = pd.concat(told, ignore_index=True), []
    for calendar, shut in (("ORDERED", ()), ("BANK", JAPAN)):
        special, shut = set(days[fx.gotobi(days, shut)]), set(pd.DatetimeIndex(list(shut)))
        out.append(told[~told.day.isin(shut)].assign(calendar=calendar, group=lambda t, s=special: np.where(t.day.isin(s), "GOTOBI", "ORDINARY")))
    spread = pd.DataFrame({c: tape.at(days, c)[1] for c in CLOCKS}).assign(day=days)
    return pd.concat(out, ignore_index=True), {k: {c: round(float(within(spread, k)[c].median()), 2) for c in CLOCKS} for k in PERIODS}


def within(t, period):
    a, b = map(pd.Timestamp, PERIODS[period])
    return t[(t.day >= a) & (t.day <= b)]


def verdict(pages, against):
    """HOLDS when it is there in both parts, is surely not luck, goes the right way in pips, and is surely more than on ordinary days."""
    both, parts = pages[OLD], [pages[k] for k in PARTS]
    if both is None or None in parts or min(p["days"] for p in parts) < fx.FEW:
        return dict(answer="TOO_FEW")
    same, more = all(p["share"] > 50 for p in parts) and both["pips"] > 0, against[OLD]["share"]["ci"][0] > 0
    sure = same and both["p"] < 0.05 / len(MAIN) and both["pips_ci"][0] > 0
    return dict(answer="HOLDS" if sure and more else "TRACE" if same and both["share_ci"][0] > 50 else "NO", sure=bool(sure), better_than_ordinary=bool(more))


def dates(days):
    """Which of the six dates a gotobi day stands for."""
    name = pd.Series("", days)
    for month in pd.period_range(days[0], days[-1], freq="M"):
        for number in (5, 10, 15, 20, 25, month.days_in_month):
            day = pd.Timestamp(month.year, month.month, number)
            while day.dayofweek > 4:
                day -= pd.Timedelta("1D")
            if day in name.index:
                name[day] = "last" if number > 25 else str(number)
    return name


def described(t, days):
    """Shown and not judged: by year, by date, on the weekdays beside, and without the largest days."""
    t, name, special = t[t.calendar == "ORDERED"], dates(days), fx.gotobi(days)
    out = {}
    for what in MAIN:
        one = t[t.what == what]
        got = one[one.group == "GOTOBI"]
        beside = {}
        for k in (-2, -1, 1, 2):
            near = days[pd.Series(special).shift(k, fill_value=False).to_numpy() & ~special]
            beside[f"{k:+d}"] = fx.page(one[one.day.isin(near)])
        out[what] = dict(year={g: {int(y): fx.page(x) for y, x in one[one.group == g].groupby(one.day.dt.year)} for g in ("GOTOBI", "ORDINARY")}, date={d: fx.page(got[got.day.isin(name.index[name == d])]) for d in ("5", "10", "15", "20", "25", "last")},
                         beside=beside, without_five_largest=fx.page(got.drop(got.move.nlargest(5).index)))
    return out


def judged(t, days):
    pages, against = {}, {}
    for (calendar, what), one in t.groupby(["calendar", "what"], sort=False):
        special, usual = one[one.group == "GOTOBI"], one[one.group == "ORDINARY"]
        for name, g in (("GOTOBI", special), ("ORDINARY", usual)):
            pages[f"{calendar}|{name}|{what}"] = {k: fx.page(within(g, k)) for k in PERIODS}
        against[f"{calendar}|{what}"] = {k: fx.apart(within(special, k), within(usual, k)) for k in PERIODS}
    main = {w: verdict(pages[f"ORDERED|GOTOBI|{w}"], against[f"ORDERED|{w}"]) for w in MAIN}
    return dict(main=main, pages=pages, against=against, described=described(t, days))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rehearse", action="store_true")
    a = parser.parse_args()
    need((a.out is None) == a.rehearse, "ONE_OF_OUT_AND_REHEARSE")
    began, days = time.time(), fx.weekdays(FIRST, LAST)
    table, spread = cases(load())
    if a.rehearse:
        shown = table[~table.what.str.contains("AFTER_RISE")]  # how many they are would tell how often it rose
        count = pd.concat([within(shown, k).groupby(["calendar", "group", "what"]).size().rename(k) for k in PERIODS], axis=1)
        print(count.to_string(), json.dumps(spread, indent=1), f"seconds {time.time() - began:.0f}", sep="\n")
        return
    a.out.mkdir()
    table.to_parquet(a.out / "CASES.parquet")
    result = dict(spread=spread, **judged(table, days), source=checked.code(), cases_sha256=hashlib.sha256((a.out / "CASES.parquet").read_bytes()).hexdigest(), seconds=round(time.time() - began))
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["main"], indent=1), "seconds", result["seconds"])


if __name__ == "__main__":
    main()
