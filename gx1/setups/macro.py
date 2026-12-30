"""Large gold moves with and without a planned US release. No model, no orders.

    python -m gx1.setups.macro --calendar              write the calendar from the saved raw pages, once
    python -m gx1.setups.macro --count                 events per group, no outcomes
    python -m gx1.setups.macro --out RUN_FOLDER        everything

A move is more than 2.2 H1 ATR inside twelve M5 bars. It is NEWS when jobs, CPI, PPI, retail sales, GDP or a Fed decision
was due inside those twelve bars, SAME_DAY when one was due at another time that New York trading day, else QUIET.
REVERSAL trades against the move after the rejection of `PARABOLIC_22`. MOMENTUM trades with it at the first bar over 2.2.
The calendar says when a number was due, not whether it surprised.

This answers a question about direction, by a demand fixed when it was asked. It does not say that anything earns money: gx1.judge.net_move alone does that.
"""

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from gx1.data import outside
from gx1.gbdt import data, evaluate
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run
from gx1.setups import rules, setup_scanner as scan

OLD = Path("/home/andre2/GX1_DATA/research/macro_calendar_20260927/events.csv")  # jobs, CPI and the Fed
OLD_SHA = "03bb0de1ddf9b5c871d992359d0e61a8ce0244c20e32ea362e267dcbc35e33d4"
HOME = Path("/home/andre2/GX1_DATA/research/macro_calendar_20261228")
# release -> (page, which of two dates within ten days is the number itself and not a revision)
PAGES = {"ppi": ("alfred_rid46_producer_price_index.txt", "last"), "retail": ("alfred_rid9_retail_sales.txt", "first"), "gdp": ("alfred_rid53_gross_domestic_product.txt", "first")}
SIZE, WINDOW, LEAST, MAIN = 2.2, 12, 20, "1.5_1h"
GROUPS, WAYS = ("NEWS", "SAME_DAY", "QUIET"), ("REVERSAL", "MOMENTUM")


def dates(text, keep):
    """The release dates on an ALFRED page, without the revisions that come within ten days."""
    found = pd.DatetimeIndex(sorted(set(re.findall(r"^\d{4}-\d{2}-\d{2}", text, re.M))))
    near = np.r_[False, np.diff(found) < np.timedelta64(10, "D")]
    return found[~near] if keep == "first" else found[~np.r_[near[1:], False]]


def build():
    raw = OLD.read_bytes()
    model.need(run.sha(raw) == OLD_SHA, "CALENDAR")
    parts, pages = [pd.read_csv(OLD, parse_dates=["release_utc"])[["release_utc", "event"]]], {}
    for name, (page, keep) in PAGES.items():
        text = (HOME / "raw" / page).read_text()
        pages[name] = dict(page=page, sha256=run.sha(text.encode()))
        local = dates(text, keep) + pd.Timedelta("8h30min")
        parts.append(pd.DataFrame(dict(release_utc=local.tz_localize("America/New_York").tz_convert("UTC"), event=name)))
    e = pd.concat(parts).sort_values(["release_utc", "event"], ignore_index=True)
    e = e[(e.release_utc >= "2009-06-01") & (e.release_utc < scan.END)]
    run.publish(HOME / "events.csv", e.to_csv(index=False).encode())
    run.publish(HOME / "MANIFEST.json", (json.dumps(dict(source="ALFRED release dates and federalreserve.gov, research only", old=OLD_SHA, pages=pages, events_sha256=run.sha((HOME / "events.csv").read_bytes()),
                                                        counts=e.event.value_counts().to_dict()), indent=1) + "\n").encode())
    return e


def calendar():
    """Read only when its checksum is the one in the code."""
    return outside.events()


def group(closes, releases):
    """NEWS, SAME_DAY or QUIET for moves that ended at `closes`. Both are UTC times."""
    closes, releases = (pd.DatetimeIndex(pd.to_datetime(x, utc=True)).as_unit("ns") for x in (closes, releases))
    releases = releases.sort_values().unique()
    before = np.searchsorted(releases.asi8, closes.asi8, side="left") - 1  # the last one due before the close
    span = pd.Timedelta(minutes=5 * WINDOW).value
    news = (before >= 0) & (closes.asi8 - releases.asi8[np.maximum(before, 0)] <= span)
    def day(t):
        return (t.tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7)).floor("D")
    same = day(closes - pd.Timedelta(minutes=5)).isin(day(releases))
    return np.where(news, "NEWS", np.where(same, "SAME_DAY", "QUIET"))


def moves(m, turned):
    """-1 at the first bar where the hour holds a fall over 2.2 units, +1 for a rise."""
    down, up = (rules._fall(x.high, x.low, WINDOW, 3) > SIZE * x.unit for x in (m, turned))
    def new(x):
        return x & ~np.r_[False, x[:-1]]
    return new(up).astype(np.int8) - new(down).astype(np.int8)


def events(s, releases):
    out = {}
    for way in WAYS:
        side = rules.signals(s.m, s.turned, "PARABOLIC_22") if way == "REVERSAL" else moves(s.m, s.turned)
        side[~s.known] = 0
        row = rules.cooled(side, scan.COOLDOWN)
        e = pd.DataFrame(dict(row=row, time=s.bars.time.iloc[row].to_numpy(), side=side[row], week=s.week[row]))
        e["time"] = pd.to_datetime(e.time, utc=True)
        e["year"] = e.time.dt.year
        out[way] = e.assign(group=group(e.time + pd.Timedelta("5min"), releases))
    return out


def verdict(e, tests):
    parts = [scan.in_epoch(e, k) for k in scan.EPOCHS]
    more = e[f"{MAIN}|right"] - e[f"{MAIN}|luck"]
    low, high = evaluate.interval(more.to_numpy(float), e.week.to_numpy(), draws=20000, percent=100 - 5 / tests)
    often = all(len(p) >= LEAST for p in parts)
    right = all(len(p) and (p[f"{MAIN}|right"] - p[f"{MAIN}|luck"]).mean() > 0 for p in parts)
    earns = all(len(p) and p[f"{MAIN}|r"].mean() > 0 for p in parts)
    return dict(often_enough=often, over_luck_every_epoch=right, earns_every_epoch=earns, surer_than_many_tries=low is not None and low > 0, interval=(low, high),
                says="TOO_FEW" if not often else "HOLDS" if right and earns and low > 0 else "FAILS")


def difference(e, race, draws=4000):
    """QUIET minus NEWS in points over luck, whole weeks drawn together."""
    a, b = ((e.group == g).to_numpy() for g in ("QUIET", "NEWS"))
    return evaluate.gap(*(((e[f"{race}|right"] - e[f"{race}|luck"]).to_numpy(float)[x], np.flatnonzero(x)) for x in (a, b)), e.week.to_numpy(), 95.0, draws=draws)


def sight(s, cal):
    """Median range of the M5 bar at the release, in H1 ATR, against the same minute on other days. Checks the dates, not a direction."""
    size = pd.Series((s.m.high - s.m.low) / s.m.unit)
    minute, year = s.m.ny, s.bars.time.dt.year
    all_, out = pd.DatetimeIndex(cal.release_utc), {}
    for name, g in cal.groupby("event"):
        at = 14 * 60 if name == "fomc" else 8 * 60 + 30
        here, ok = s.bars.time.isin(g.release_utc), (minute == at) & (year >= 2016)
        out[name] = dict(releases=int((here & ok).sum()), at_release=round(float(size[here & ok].median()), 2), other_days=round(float(size[ok & ~s.bars.time.isin(all_)].median()), 2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calendar", action="store_true")
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.calendar + a.count + (a.out is not None) != 1:
        parser.error("choose --calendar, --count or --out")
    if a.calendar:
        print(build().event.value_counts().to_dict())
        return
    began, s, cal = time.time(), scan.Scanner(data.load(scan.END, "2010-01-01")), calendar()
    found = events(s, cal.release_utc)
    print("range at the release, H1 ATR:", sight(s, cal))
    for way, e in found.items():
        for g in GROUPS:
            print(f"{way:9} {g:9}", scan.counts(e[e.group == g]))
    if a.count:
        return
    a.out.mkdir(parents=True, exist_ok=False)
    s.value(scan.outcomes(s.bars, s.m.unit))
    found = {k: s.judged(e) for k, e in found.items()}
    result = {way: dict({g: dict(verdict=verdict(e[e.group == g], len(WAYS) * 2), all=scan.page(e[e.group == g]), **{p: scan.page(scan.in_epoch(e[e.group == g], p)) for p in scan.EPOCHS}) for g in GROUPS},
                        quiet_minus_news={r: difference(e, r) for r in scan.RACES}) for way, e in found.items()}
    pd.concat([e.assign(way=k) for k, e in found.items()], ignore_index=True).to_parquet(a.out / "EVENTS.parquet")
    source = {p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, scan.__file__, rules.__file__, evaluate.__file__))}
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, source=source, calendar=run.sha((HOME / "events.csv").read_bytes()), main=MAIN, sight=sight(s, cal), ways=result,
                                                       events_sha256=run.sha((a.out / "EVENTS.parquet").read_bytes()), seconds=round(time.time() - began)), indent=1) + "\n").encode())
    for way, r in result.items():
        for race in scan.RACES:
            print(f"\n{way} {race}: events, right, over luck, net R. All, then per epoch. Quiet minus news {r['quiet_minus_news'][race]}")
            for g in GROUPS:
                print(f"{g:9}", " | ".join("{:5} {:5.1f} {:+5.1f} {:+.3f}".format(x["events"], 100 * x[race]["right"], 100 * x[race]["over_luck"], x[race]["net_r"]) if race in x else f"{x['events']:5}" for x in (r[g][p] for p in ("all", *scan.EPOCHS))),
                      r[g]["all"].get(race, {}).get("net_r_interval"), r[g]["verdict"]["interval"] if race == MAIN else "", r[g]["verdict"]["says"] if race == MAIN else "")
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
