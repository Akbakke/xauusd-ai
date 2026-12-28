"""Does gold follow when the dollar, US ten-year notes or silver move first? No model, no orders.

    python -m gx1.setups.leads --count                        events, no outcomes
    python -m gx1.setups.leads --out RUN_FOLDER               everything

The dollar is a basket with the weights of the dollar index: euro, yen, pound and Canadian dollar, 92 % of it. Rates are
ten-year note prices turned upside down. All are five-minute closes, euro from one-minute quotes, used once their bar has closed.

LEAD: in 15 or 30 minutes the driver moves more than 1.5 times its usual move. Its weight on gold comes from the
20 trading days that ended before the move. Gold has done less than half of what the weight says. Trade the rest of it.
DIVERGENCE: in four hours dollar and rates both rise by more than half their usual four-hour move, and gold rises as much. Trade with gold.

HOLDS, for direction, limits 1.0 H1 ATR each way within two hours: at least 150 events in each epoch, over luck in each epoch,
over luck in all years with a 100 - 5 / 7 % interval, and better than all moments where gold itself had just moved the same,
with a 95 % interval. PAYS: net R above zero in each epoch, and in all years with a 95 % interval.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.gbdt import data, evaluate, labels, trades
from gx1.gbdt.config import Horizon
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run
from gx1.setups import rules, setup_scanner as scan

EURO = Path("/home/andre2/GX1_EURUSD_DATA/data/native_eurusd/EURUSD_M1_NATIVE_20030102_20260701_WEEKCLOSED_V1")
OUTSIDE = Path("/home/andre2/GX1_DATA/research/OANDA_OUTSIDE_M5_2015_2026H1")
BASKET = {"EUR_USD": -0.576, "USD_JPY": 0.136, "GBP_USD": -0.119, "USD_CAD": 0.091}  # Swedish krona and Swiss franc are missing
FIVE = pd.Timedelta("5min")
SIZE, SHARE, MONTH, LEAST_LINK, LEAST_LEFT = 1.5, 0.5, 20 * 276, 0.1, 0.25
SPANS = {"15m": 3, "30m": 6}
RACES = {"0.5_30m": (0.5, 6), "0.5_1h": (0.5, 12), "1.0_2h": (1.0, 24)}
MAIN, GROUPS = "1.0_2h", 20
AFTER = {"15m": 3, "30m": 6, "60m": 12, "120m": 24}


def euro(first=2015):
    """Five-minute euro closes from one-minute quotes, indexed by the end of the bar."""
    d = pd.concat([pd.read_parquet(EURO / f"year={y}/part-000.parquet", columns=["time", "close"]) for y in range(first, 2027)], ignore_index=True)
    d = d[d.time < pd.Timestamp(scan.END, tz="UTC")]
    model.need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), "EURO")
    five = d.set_index("time").close.resample("5min").last().dropna()
    return pd.Series(np.log(five.to_numpy(float)), five.index + FIVE)


def outside(market):
    """Log of five-minute closes by the end of the bar."""
    d = pd.read_parquet(OUTSIDE / f"{market}_M5.parquet", columns=["time", "close"])
    d = d[d.time < pd.Timestamp(scan.END, tz="UTC")]
    model.need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), market)
    return pd.Series(np.log(d.close.to_numpy(float)), pd.DatetimeIndex(d.time) + FIVE)


def seen(series, bars, oldest):
    """The newest value known when each gold bar closes. Missing when it is older than `oldest`."""
    ends = (pd.DatetimeIndex(bars.time) + FIVE).as_unit("ns").asi8
    known = pd.DatetimeIndex(series.index).as_unit("ns").asi8
    at = np.searchsorted(known, ends, side="right") - 1
    ok = (at >= 0) & (ends - known[np.maximum(at, 0)] <= pd.Timedelta(oldest).value)
    return np.where(ok, series.to_numpy()[np.maximum(at, 0)], np.nan)


def change(x, n):
    return x - rules.back(x, n)


def link(gold, driver, n):
    """Weight and correlation of `n`-bar moves over the 20 trading days that ended before the newest move began."""
    g, d = pd.Series(change(gold, n)).shift(n), pd.Series(change(driver, n)).shift(n)
    ok = g.notna() & d.notna()
    g, d = g.where(ok), d.where(ok)
    def mean(x):
        return x.rolling(MONTH, min_periods=MONTH // 2).mean()
    cov, vg, vd = mean(g * d) - mean(g) * mean(d), mean(g * g) - mean(g) ** 2, mean(d * d) - mean(d) ** 2
    return (cov / vd).to_numpy(), (cov / np.sqrt(vg * vd)).to_numpy()


def usual_move(x, n):
    """Mean size of the 14 separate `n`-bar moves before the newest one."""
    size = pd.Series(np.abs(change(x, n)))
    return (sum(size.shift(n * k) for k in range(1, 15)) / 14).to_numpy()


def lead(gold, driver, unit, n):
    """+1 or -1: the way gold still has to go. `unit` is gold's H1 ATR as a share of the price."""
    push = change(driver, n)
    weight, tie = link(gold, driver, n)
    due = weight * push
    left = due - change(gold, n)
    hit = (np.abs(push) > SIZE * usual_move(driver, n)) & (np.abs(tie) >= LEAST_LINK) & (np.sign(due) * change(gold, n) < SHARE * np.abs(due)) & (np.abs(left) >= LEAST_LEFT * unit)
    return np.where(hit, np.sign(due), 0).astype(np.int8)


def divergence(gold, dollar, rates, n=48):
    """Gold goes with both dollar and rates, although it usually goes against them."""
    way = [np.where(np.abs(change(x, n)) > 0.5 * usual_move(x, n), np.sign(change(x, n)), 0) for x in (gold, dollar, rates)]
    hit = (way[0] != 0) & (way[0] == way[1]) & (way[1] == way[2])
    return np.where(hit, way[0], 0).astype(np.int8)


def drivers(bars):
    """What was known about each market when each gold bar closed."""
    known = {k: seen(euro() if k == "EUR_USD" else outside(k), bars, "20min") for k in BASKET}
    return dict(DOLLAR=sum(w * known[k] for k, w in BASKET.items()), RATES=-seen(outside("USB10Y_USD"), bars, "20min"), SILVER=seen(outside("XAG_USD"), bars, "20min")), -known["EUR_USD"]


def signals(s, by):
    """Each setup with the length of the move it looks at."""
    gold, unit = np.log(s.m.close), s.m.unit / s.m.close
    out = {f"{d}_LEADS_{k}": (lead(gold, x, unit, n), n) for d, x in by.items() for k, n in SPANS.items()}
    return out | ({"DIVERGENCE": (divergence(gold, by["DOLLAR"], by["RATES"]), 48)} if "RATES" in by else {})


def events(s, side, n):
    side = side.copy()
    side[~s.known] = 0
    row = rules.cooled(side, scan.COOLDOWN)
    e = pd.DataFrame(dict(row=row, time=s.bars.time.iloc[row].to_numpy(), side=side[row].astype(int), week=s.week[row]))
    e["time"] = pd.to_datetime(e.time, utc=True)
    e = e.assign(year=e.time.dt.year)
    e.attrs["span"] = n
    return e


def same_move(s, n):
    """Groups of bars in the same epoch where gold itself moved about the same over `n` bars, in H1 ATR."""
    year, moved = s.bars.time.dt.year.to_numpy(), change(np.log(s.m.close), n) * s.m.close / s.m.unit
    ok, group = s.known & np.isfinite(moved), np.zeros(len(moved), int)
    for i, (a, b) in enumerate(scan.EPOCHS.values()):
        here = ok & (year >= a) & (year <= b)
        edge = np.quantile(moved[here], np.arange(1, GROUPS) / GROUPS)
        group[here] = 1 + i * GROUPS + np.searchsorted(edge, moved[here], side="right")
    return group, ok


def judged(s, found):
    """Right, net R and luck. Luck is the same month, New York hour and side, as in the setup scanner. `same` is over the same gold move."""
    close, alike = s.m.close, {n: same_move(s, n) for n in {e.attrs["span"] for e in found.values()}}
    for side in (1, -1):
        table = {}
        for name, (reach, length) in RACES.items():
            way = labels.direction(s.bars, s.m.unit, Horizon(length, reach))
            table[f"{name}|right"] = np.where(way.later == 0, 0.5, way.later == side)
            table[f"{name}|r"] = trades.triple_barrier(s.bars, s.m.unit, reach, reach, length, side).r
        for name, n in AFTER.items():
            move = np.r_[close[n:] - close[:-n], np.zeros(n)]
            table[f"{name}|right"], table[f"{name}|move"] = np.where(move == 0, 0.5, np.sign(move) == side), side * move / s.m.unit
        for k, v in table.items():
            v = np.where(s.known, v, 0.0)
            luck = scan.usual(v, s.cell, s.known)
            twin = {n: scan.usual(v, *g) for n, g in alike.items()} if k == f"{MAIN}|right" else {}
            for e in found.values():
                here, row = (e.side == side).to_numpy(), e.row.to_numpy()
                e.loc[here, k], e.loc[here, k + "|over"] = v[row[here]], (v - luck)[row[here]]
                if twin:
                    e.loc[here, k + "|same"] = (v - twin[e.attrs["span"]])[row[here]]
    return found


def verdict(e, tests):
    parts, right, r = [scan.in_epoch(e, k) for k in scan.EPOCHS], f"{MAIN}|right", f"{MAIN}|r"
    if min(map(len, parts)) < scan.LEAST:
        return dict(direction="TOO_FEW", money="TOO_FEW")
    def sure(k, percent=95.0):
        return evaluate.interval(e[k].to_numpy(float), e.week.to_numpy(), draws=20000, percent=percent)
    luck, same, net = sure(right + "|over", 100 - 5 / tests), sure(right + "|same"), sure(r)
    return dict(direction="HOLDS" if all(p[right + "|over"].mean() > 0 for p in parts) and luck[0] > 0 and same[0] > 0 else "FAILS",
                money="PAYS" if all(p[r].mean() > 0 for p in parts) and net[0] > 0 else "COSTS_MORE", over_luck=luck, over_same_move=same, net_r=net)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.count == (a.out is not None):
        parser.error("choose --count or --out")
    began, s = time.time(), scan.Scanner(data.load(scan.END))
    by, plain = drivers(s.bars)
    found = {k: events(s, *v) for k, v in signals(s, by).items()}
    beside = {f"EURO_ONLY_{k[7:]}": events(s, *v) for k, v in signals(s, {"DOLLAR": plain}).items()}
    late = s.known & (s.bars.time.dt.year.to_numpy() >= scan.FIRST_YEAR)
    for k, x in by.items():
        tie = pd.Series(link(np.log(s.m.close), x, 6)[1][late]).groupby(s.bars.time.dt.year.to_numpy()[late]).median().round(2).to_dict()
        print(f"{k}: fresh price in {np.isfinite(x[late]).mean():.4f} of bars. Link with gold over 30 minutes, median per year {tie}")
    for k, e in (found | beside).items():
        print(f"{k:18}", scan.counts(e))
    if a.count:
        return
    a.out.mkdir(parents=True, exist_ok=False)
    tests, found, result = len(found), judged(s, found | beside), {}
    for k, e in found.items():
        result[k] = dict(verdict=verdict(e, tests) if k not in beside else dict(direction="BESIDE", money="BESIDE"))
        for p, x in dict(all=e, **{p: scan.in_epoch(e, p) for p in scan.EPOCHS}).items():
            result[k][p] = dict(events=len(x), **{c: dict(mean=round(float(x[c].mean()), 4), interval=evaluate.interval(x[c].to_numpy(float), x.week.to_numpy())) for c in x if "|" in c}) if len(x) else dict(events=0)
    pd.concat([e.assign(setup=k) for k, e in found.items()], ignore_index=True).to_parquet(a.out / "EVENTS.parquet")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, source=run.sha(Path(__file__).read_bytes()), prices={p.name: run.sha(p.read_bytes()) for p in sorted(OUTSIDE.glob("*.parquet"))}, tests=tests, events_sha256=run.sha((a.out / "EVENTS.parquet").read_bytes()), setups=result, seconds=round(time.time() - began)), indent=1) + "\n").encode())
    print("right, points over luck, net R, limits 1.0 within two hours: all years and each epoch")
    for k, r in result.items():
        print(f"{k:18}", " | ".join(f"{x['events']:5} {100 * x[f'{MAIN}|right']['mean']:5.1f} {100 * x[f'{MAIN}|right|over']['mean']:+5.1f} {x[f'{MAIN}|r']['mean']:+.3f}" for x in (r[p] for p in ("all", *scan.EPOCHS)) if x["events"]), "|", r["verdict"])


if __name__ == "__main__":
    main()
