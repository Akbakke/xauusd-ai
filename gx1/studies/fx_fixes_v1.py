"""Do the currency fixes push prices one way, and do prices turn back after them? Direction only: no trades, stops, targets, sizes or money.

    python -m gx1.studies.fx_fixes_v1 --rehearse          counts only, no direction
    python -m gx1.studies.fx_fixes_v1 --out NEW_FOLDER    the measurement, once

TOKYO    USDJPY around 09:55 in Tokyo, on gotobi days (the 5th, 10th, 15th, 20th, 25th and the last of the month) and on other weekdays
LONDON   EURUSD and GBPUSD around 16:00 in London, on the last bank day of the month and on other bank days

Every clock is a local one and goes through the time zone of its city. A price is the middle price at the opening of the M5 bar that starts at
that minute. Plan, demands and result: docs/FX_FIXES_V1.md.
"""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats

from gx1.data import SEALED_FROM, checked, need, outside
from gx1.models import native_m5_selective_direction_v1 as model

EURO_M5 = Path("/home/andre2/GX1_EURUSD_DATA/data/native_eurusd/EURUSD_M5_NATIVE_20030102_20260701_WEEKCLOSED_V1")  # five-minute bars as OANDA gave them
EURO_M5_SHA = "a2a92f4afedb72bfb3ef4688fa6c647ad90cfe74594f48241e9caa25b5a58587"
COLUMNS = ("time", "open", "high", "low", "close", "volume", "bid_open", "ask_open")
TOKYO, LONDON = "Asia/Tokyo", "Europe/London"
PIP = {"USD_JPY": 0.01, "EUR_USD": 0.0001, "GBP_USD": 0.0001}
FIRST, LAST = "2015-10-01", "2026-06-30"
PERIODS = {"2015-2021": ("2015-10-01", "2021-12-31"), "2022-2024": ("2022-01-01", "2024-12-31"), "2025-2026H1": ("2025-01-01", LAST), "2022-2026H1": ("2022-01-01", LAST)}
NEW, BOTH = ("2022-2024", "2025-2026H1"), "2022-2026H1"
BIG = 0.3  # of an H1 ATR
HOURS = (10, 11, 12, 13, 14, 15, 17, 18, 19)  # other whole hours in London, measured in the same way as 16:00
DRAWS, FEW = 2000, 30

# Weekdays when the banks of Tokyo are shut. National holidays from the Cabinet Office, and 31 December to 3 January
JAPAN = """2015-10-12 2015-11-03 2015-11-23 2015-12-23 2015-12-31 2016-01-01 2016-01-11 2016-02-11 2016-03-21 2016-04-29 2016-05-03 2016-05-04 2016-05-05 2016-07-18 2016-08-11 2016-09-19 2016-09-22 2016-10-10 2016-11-03
2016-11-23 2016-12-23 2017-01-02 2017-01-03 2017-01-09 2017-03-20 2017-05-03 2017-05-04 2017-05-05 2017-07-17 2017-08-11 2017-09-18 2017-10-09 2017-11-03 2017-11-23 2018-01-01 2018-01-02 2018-01-03 2018-01-08 2018-02-12
2018-03-21 2018-04-30 2018-05-03 2018-05-04 2018-07-16 2018-09-17 2018-09-24 2018-10-08 2018-11-23 2018-12-24 2018-12-31 2019-01-01 2019-01-02 2019-01-03 2019-01-14 2019-02-11 2019-03-21 2019-04-29 2019-04-30 2019-05-01
2019-05-02 2019-05-03 2019-05-06 2019-07-15 2019-08-12 2019-09-16 2019-09-23 2019-10-14 2019-10-22 2019-11-04 2019-12-31 2020-01-01 2020-01-02 2020-01-03 2020-01-13 2020-02-11 2020-02-24 2020-03-20 2020-04-29 2020-05-04
2020-05-05 2020-05-06 2020-07-23 2020-07-24 2020-08-10 2020-09-21 2020-09-22 2020-11-03 2020-11-23 2020-12-31 2021-01-01 2021-01-11 2021-02-11 2021-02-23 2021-04-29 2021-05-03 2021-05-04 2021-05-05 2021-07-22 2021-07-23
2021-08-09 2021-09-20 2021-09-23 2021-11-03 2021-11-23 2021-12-31 2022-01-03 2022-01-10 2022-02-11 2022-02-23 2022-03-21 2022-04-29 2022-05-03 2022-05-04 2022-05-05 2022-07-18 2022-08-11 2022-09-19 2022-09-23 2022-10-10
2022-11-03 2022-11-23 2023-01-02 2023-01-03 2023-01-09 2023-02-23 2023-03-21 2023-05-03 2023-05-04 2023-05-05 2023-07-17 2023-08-11 2023-09-18 2023-10-09 2023-11-03 2023-11-23 2024-01-01 2024-01-02 2024-01-03 2024-01-08
2024-02-12 2024-02-23 2024-03-20 2024-04-29 2024-05-03 2024-05-06 2024-07-15 2024-08-12 2024-09-16 2024-09-23 2024-10-14 2024-11-04 2024-12-31 2025-01-01 2025-01-02 2025-01-03 2025-01-13 2025-02-11 2025-02-24 2025-03-20
2025-04-29 2025-05-05 2025-05-06 2025-07-21 2025-08-11 2025-09-15 2025-09-23 2025-10-13 2025-11-03 2025-11-24 2025-12-31 2026-01-01 2026-01-02 2026-01-12 2026-02-11 2026-02-23 2026-03-20 2026-04-29 2026-05-04 2026-05-05
2026-05-06""".split()
ENGLAND = """2015-12-25 2015-12-28 2016-01-01 2016-03-25 2016-03-28 2016-05-02 2016-05-30 2016-08-29 2016-12-26 2016-12-27 2017-01-02 2017-04-14 2017-04-17 2017-05-01 2017-05-29 2017-08-28 2017-12-25 2017-12-26 2018-01-01 2018-03-30
2018-04-02 2018-05-07 2018-05-28 2018-08-27 2018-12-25 2018-12-26 2019-01-01 2019-04-19 2019-04-22 2019-05-06 2019-05-27 2019-08-26 2019-12-25 2019-12-26 2020-01-01 2020-04-10 2020-04-13 2020-05-08 2020-05-25 2020-08-31
2020-12-25 2020-12-28 2021-01-01 2021-04-02 2021-04-05 2021-05-03 2021-05-31 2021-08-30 2021-12-27 2021-12-28 2022-01-03 2022-04-15 2022-04-18 2022-05-02 2022-06-02 2022-06-03 2022-08-29 2022-09-19 2022-12-26 2022-12-27
2023-01-02 2023-04-07 2023-04-10 2023-05-01 2023-05-08 2023-05-29 2023-08-28 2023-12-25 2023-12-26 2024-01-01 2024-03-29 2024-04-01 2024-05-06 2024-05-27 2024-08-26 2024-12-25 2024-12-26 2025-01-01 2025-04-18 2025-04-21
2025-05-05 2025-05-26 2025-08-25 2025-12-25 2025-12-26 2026-01-01 2026-04-03 2026-04-06 2026-05-04 2026-05-25""".split()

# The questions that were chosen before any direction was read: market, calendar, group, what, and what it is set against
MAIN = (("USD_JPY", "ORDERED", "GOTOBI", "RISE_0830_0955", "ORDINARY"), ("USD_JPY", "ORDERED", "GOTOBI", "FALL_0955_1030", "ORDINARY"), ("USD_JPY", "ORDERED", "GOTOBI", "FALL_0955_1030_AFTER_RISE", "ORDINARY"),
        *((m, "BANK", g, f"TURN_1600_{end}_BIG", against) for m in ("EUR_USD", "GBP_USD") for g, against in (("MONTH_END", "ORDINARY"), ("ORDINARY", "OTHER_HOURS")) for end in ("1615", "1630")))


def load(market):
    """M5 bars, middle prices with bid and ask at the opening. The seal is enforced where the files are read."""
    if market == "EUR_USD":
        sha = json.loads(checked.raw(EURO_M5 / "MANIFEST.json", EURO_M5_SHA))["year_sha256"]
        bars = pd.concat([checked.table(EURO_M5 / f"year={y}/part-000.parquet", COLUMNS, sha[f"year={y}"]) for y in range(2015, 2027)], ignore_index=True)
        bars = bars[bars.time >= pd.Timestamp("2015-09-01", tz="UTC")].reset_index(drop=True)
    else:
        bars = checked.table(checked.OUTSIDE / f"{market}_M5.parquet", COLUMNS)
    need(bars.time.iloc[-1] < SEALED_FROM and (bars.ask_open >= bars.bid_open).all(), f"FX {market}")
    return model.check_bars(bars)


def weekdays(first=FIRST, last=LAST):
    return pd.bdate_range(first, last)


def gotobi(days, shut=()):
    """The 5th, 10th, 15th, 20th, 25th and the last of the month. On a weekend or a day in `shut` it is the nearest weekday before that is not."""
    shut, out = set(pd.DatetimeIndex(list(shut))), set()
    for month in pd.period_range(days[0], days[-1], freq="M"):
        for number in (5, 10, 15, 20, 25, month.days_in_month):
            day = pd.Timestamp(month.year, month.month, number)
            while day.dayofweek > 4 or day in shut:
                day -= pd.Timedelta("1D")
            out.add(day)
    return days.isin(out)


def month_end(days, shut=()):
    """The last day of each month that is a weekday and not in `shut`. A month that is cut off by the last day of `days` still counts to its real end."""
    last = pd.bdate_range(days[0], days[-1] + pd.offsets.MonthEnd(0))
    last = pd.Series(last[~last.isin(pd.DatetimeIndex(list(shut)))])
    return days.isin(last.groupby(last.dt.to_period("M")).max())


def utc(days, clock, zone):
    """That local clock on each of the days, in UTC."""
    hour, minute = map(int, clock.split(":"))
    return (days + pd.Timedelta(hours=hour, minutes=minute)).tz_localize(zone).tz_convert("UTC")


class Tape:
    def __init__(self, bars, zone, pip):
        self.clock, self.open = model.clock(bars), bars.open.to_numpy(float)
        self.spread, self.atr = (bars.ask_open - bars.bid_open).to_numpy(float) / pip, model.h1_atr(bars) / pip
        self.zone, self.pip = zone, pip

    def at(self, days, clock):
        """Price in pips and spread in pips at that minute. Empty when no bar begins there."""
        t = utc(days, clock, self.zone).as_unit("ns").asi8
        i = np.minimum(np.searchsorted(self.clock, t), len(self.clock) - 1)
        there = self.clock[i] == t
        return np.where(there, self.open[i] / self.pip, np.nan), np.where(there, self.spread[i], np.nan)

    def usual(self, days, clock):
        """Wilder ATR14 of the last H1 bar that had closed at that minute, in pips."""
        i = np.searchsorted(self.clock + model.BAR_NS, utc(days, clock, self.zone).as_unit("ns").asi8, side="right") - 1
        return np.where(i >= 0, self.atr[np.maximum(i, 0)], np.nan)


def news(days, first, last, zone, released):
    """A release from `first` to `last`, both ends counted."""
    released = np.sort(pd.DatetimeIndex(released).as_unit("ns").asi8)
    a, b = (utc(days, c, zone).as_unit("ns").asi8 for c in (first, last))
    return np.searchsorted(released, b, side="right") > np.searchsorted(released, a, side="left")


def minute(hour, more):
    return f"{(60 * hour + more) // 60:02d}:{(60 * hour + more) % 60:02d}"


def case(days, atr, name, move, when=True, **other):
    """One row per day: how far the price went the way that was expected, in pips."""
    ok = np.isfinite(move) & np.isfinite(atr) & (atr > 0) & when
    return pd.DataFrame(dict(day=days, what=name, move=move, atr=atr, **other))[ok]


def spreads(tape, days, clocks):
    """Median distance from bid to ask, in pips, by clock and period."""
    table = pd.DataFrame({c: tape.at(days, c)[1] for c in clocks}).assign(day=days)
    return {k: {c: round(float(within(table, k)[c].median()), 2) for c in clocks} for k in PERIODS}


def tokyo(bars, released, days=None):
    """Every case of part one. `calendar` tells how gotobi days were found."""
    days, tape = weekdays() if days is None else days, Tape(bars, TOKYO, PIP["USD_JPY"])
    p = {c: tape.at(days, c)[0] for c in ("08:30", "09:00", "09:55", "10:00", "10:30", "11:00")}
    atr, quiet = tape.usual(days, "08:30"), ~news(days, "08:30", "11:00", TOKYO, released)
    rose, rose_late = p["09:55"] > p["08:30"], p["09:55"] > p["09:00"]
    told = [case(days, atr, "RISE_0830_0955", p["09:55"] - p["08:30"], quiet), case(days, atr, "RISE_0900_0955", p["09:55"] - p["09:00"], quiet)]
    for end in ("10:30", "11:00"):
        e, back = end.replace(":", ""), p["09:55"] - p[end]
        told += [case(days, atr, f"FALL_0955_{e}", back, quiet), case(days, atr, f"FALL_0955_{e}_AFTER_RISE", back, quiet & rose), case(days, atr, f"FALL_0955_{e}_AFTER_RISE_FROM_0900", back, quiet & rose_late),
                 case(days, atr, f"FALL_1000_{e}_AFTER_RISE", p["10:00"] - p[end], quiet & rose)]
    told, out = pd.concat(told, ignore_index=True), []
    for calendar, shut in (("ORDERED", ()), ("BANK", JAPAN)):
        special, shut = set(days[gotobi(days, shut)]), set(pd.DatetimeIndex(list(shut)))
        out.append(told[~told.day.isin(shut)].assign(market="USD_JPY", calendar=calendar, group=lambda t, s=special: np.where(t.day.isin(s), "GOTOBI", "ORDINARY")))
    return pd.concat(out, ignore_index=True), dict(news_days=int((~quiet).sum()), spread=spreads(tape, days, ("08:30", "09:55", "10:30", "11:00")))


def london(bars, released, market, days=None):
    """Every case of part two: the last half hour before the fix against the day so far, and the turn after it. The same turn at other whole hours."""
    days, tape = weekdays() if days is None else days, Tape(bars, LONDON, PIP[market])
    days = days[~days.isin(pd.DatetimeIndex(ENGLAND))]
    told, dropped = [], 0
    for hour in (16, *HOURS):
        before, now, five, *ends = (tape.at(days, minute(hour, k))[0] for k in (-30, 0, 5, 15, 30))
        atr, quiet = tape.usual(days, minute(hour, -30)), ~news(days, minute(hour, -60), minute(hour, 30), LONDON, released)
        went, big = now - before, np.abs(now - before) >= BIG * atr
        tags = dict(market=market, calendar="BANK", group="ORDINARY" if hour == 16 else "OTHER_HOURS", hour=hour)
        for end, price in zip(("1615", "1630"), ends):
            told.append(case(days, atr, f"TURN_1600_{end}_BIG", np.sign(went) * (now - price), quiet & big & (went != 0), **tags))
            if hour == 16:
                told += [case(days, atr, f"TURN_1600_{end}_ANY", np.sign(went) * (now - price), quiet & (went != 0), **tags), case(days, atr, f"TURN_1605_{end}_BIG", np.sign(went) * (five - price), quiet & big & (went != 0), **tags)]
        if hour == 16:
            dropped = int((~quiet).sum())
            earlier = pd.Series(now).ffill().shift().to_numpy()  # the price at the fix of the bank day before
            for name, start in (("WITH_DAY_FROM_0800", tape.at(days, "08:00")[0]), ("WITH_MOVE_SINCE_LAST_FIX", earlier)):
                day = before - start
                told.append(case(days, atr, name, np.sign(day) * went, quiet & (day != 0), x=day / atr, y=went / atr, **tags))
    told = pd.concat(told, ignore_index=True)
    last = told.day.isin(days[month_end(days, ENGLAND)])
    told.loc[last, "group"] = "MONTH_END"
    told = told[~last | (told.hour == 16)]  # the other hours are set against ordinary days
    return told, dict(news_days=dropped, spread=spreads(tape, days, ("15:30", "16:00", "16:15", "16:30")))


@lru_cache(None)
def drawn(weeks):
    return np.random.default_rng(20270101).multinomial(weeks, np.full(weeks, 1 / weeks), size=DRAWS).astype(float)


def sums(t, code, weeks):
    """Per week: days, pips, percent of ATR, right, and days that did not end at the same price."""
    v = np.c_[np.ones(len(t)), t.move, 100 * t.move / t.atr, t.move > 0, t.move != 0]
    return np.stack([np.bincount(code, v[:, k], weeks) for k in range(5)], 1)


def means(s):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([s[..., 1] / s[..., 0], s[..., 2] / s[..., 0], 100 * s[..., 3] / s[..., 4]], -1)


def spans(values):
    return [[round(float(x), 3) for x in np.nanquantile(values[:, k], (0.025, 0.975))] for k in range(values.shape[1])]


def wilson(right, n, z=stats.norm.ppf(0.975)):
    p, d = right / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (middle - half), 1), round(100 * (middle + half), 1)]


def week(day):
    return (pd.DatetimeIndex(day).as_unit("ns").asi8 // 86_400_000_000_000 + 3) // 7


def page(t):
    """One group of days. The share is of the days that did not end at the same price, its interval is Wilson's. The means are drawn by whole weeks."""
    if t.empty or not (t.move != 0).any():
        return None
    weeks, code = np.unique(week(t.day), return_inverse=True)
    s, rel = sums(t, code, len(weeks)), 100 * t.move / t.atr
    ci, right, n = spans(means(np.tensordot(drawn(len(weeks)), s, 1))), int((t.move > 0).sum()), int((t.move != 0).sum())
    out = dict(days=len(t), same_price=len(t) - n, right=right, share=round(100 * right / n, 1), share_ci=wilson(right, n), p=float(stats.binomtest(right, n).pvalue), pips=round(float(t.move.mean()), 2), pips_ci=ci[0], pips_median=round(float(t.move.median()), 2),
               atr=round(float(rel.mean()), 1), atr_ci=ci[1], atr_median=round(float(rel.median()), 1))
    if "x" in t and t.x.notna().all() and len(t) > 5:
        r = float(stats.spearmanr(t.x, t.y)[0])
        half = 1.96 * np.sqrt(1.06 / (len(t) - 3))
        out |= dict(rank=round(r, 3), rank_ci=[round(float(np.tanh(np.arctanh(r) + k * half)), 3) for k in (-1, 1)])
    return out


def apart(one, two):
    """First minus second: pips, percent of ATR and share, each with an interval from drawing the same whole weeks for both."""
    if one.empty or two.empty:
        return None
    weeks, code = np.unique(week(pd.concat([one.day, two.day])), return_inverse=True)
    a, b = sums(one, code[: len(one)], len(weeks)), sums(two, code[len(one):], len(weeks))
    w, now = drawn(len(weeks)), means(a.sum(0)) - means(b.sum(0))
    ci = spans(means(np.tensordot(w, a, 1)) - means(np.tensordot(w, b, 1)))
    return {k: dict(value=round(float(now[i]), 2), ci=ci[i]) for i, k in enumerate(("pips", "atr", "share"))}


def within(t, period):
    a, b = map(pd.Timestamp, PERIODS[period])
    return t[(t.day >= a) & (t.day <= b)]


def verdict(pages, against):
    """pages by period. SURE, TRACE, NO or TOO_FEW, and whether the day or the hour is what does it."""
    both, new = pages[BOTH], [pages[k] for k in NEW]
    if both is None or both["days"] < FEW or None in new:
        return dict(answer="TOO_FEW")
    same = all(p["share"] > 50 for p in new) and both["pips"] > 0
    sure = same and both["p"] < 0.05 / len(MAIN) and both["pips_ci"][0] > 0 and all(p["days"] >= FEW for p in new)
    old = pages["2015-2021"]
    return dict(answer="SURE" if sure else "TRACE" if same and both["share_ci"][0] > 50 else "NO", thin=[k for k in NEW if pages[k]["days"] < FEW], better_than_other=bool(against[BOTH] and against[BOTH]["share"]["ci"][0] > 0),
                same_way_before=bool(old and old["share"] > 50), surely_over_pips=[k for k in (1, 2) if both["pips_ci"][0] > k])


def judged(t):
    """Every group and every comparison, by period."""
    pages, against = {}, {}
    for (market, calendar, what), one in t.groupby(["market", "calendar", "what"], sort=False):
        groups = dict(list(one.groupby("group", sort=False)))
        for name, g in groups.items():
            pages[f"{market}|{calendar}|{name}|{what}"] = {k: page(within(g, k)) for k in PERIODS}
        for first, second in (("GOTOBI", "ORDINARY"), ("MONTH_END", "ORDINARY"), ("ORDINARY", "OTHER_HOURS")):
            if first in groups and second in groups:
                against[f"{market}|{calendar}|{first}-{second}|{what}"] = {k: apart(within(groups[first], k), within(groups[second], k)) for k in PERIODS}
        if "OTHER_HOURS" in groups:
            for hour, g in groups["OTHER_HOURS"].groupby("hour"):
                pages[f"{market}|{calendar}|HOUR_{hour}|{what}"] = {k: page(within(g, k)) for k in PERIODS}
    main = {f"{m}|{c}|{g}|{w}": verdict(pages[f"{m}|{c}|{g}|{w}"], against[f"{m}|{c}|{g}-{o}|{w}"]) for m, c, g, w, o in MAIN}
    return dict(main=main, pages=pages, against=against)


def everything():
    released = outside.events().release_utc
    one, facts = tokyo(load("USD_JPY"), released)
    tables, told = [one], {"USD_JPY": facts}
    for market in ("EUR_USD", "GBP_USD"):
        more, told[market] = london(load(market), released, market)
        tables.append(more)
    return pd.concat(tables, ignore_index=True), told


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rehearse", action="store_true")
    a = parser.parse_args()
    need((a.out is None) == a.rehearse, "ONE_OF_OUT_AND_REHEARSE")
    began = time.time()
    table, facts = everything()
    if a.rehearse:
        shown = table[~table.what.str.contains("AFTER_RISE")]  # how many they are would tell how often it rose
        count = pd.concat([within(shown, k).groupby(["market", "calendar", "group", "what"]).size().rename(k) for k in PERIODS], axis=1)
        print(count.to_string(), json.dumps(facts, indent=1), f"seconds {time.time() - began:.0f}", sep="\n")
        return
    a.out.mkdir()
    table.to_parquet(a.out / "CASES.parquet")
    result = dict(facts=facts, **judged(table), source=checked.code(), cases_sha256=hashlib.sha256((a.out / "CASES.parquet").read_bytes()).hexdigest(), seconds=round(time.time() - began))
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["main"], indent=1), "seconds", result["seconds"])


if __name__ == "__main__":
    main()
