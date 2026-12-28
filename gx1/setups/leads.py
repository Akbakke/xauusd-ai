"""Does gold follow when the dollar or US ten-year notes move first? No model, no orders.

    python -m gx1.setups.leads --count                        events, no outcomes
    python -m gx1.setups.leads --out RUN_FOLDER               everything. Needs five-minute rates

The dollar is euro turned upside down, read from one-minute quotes. Rates are ten-year note prices turned upside down.
Five-minute rates are read from RATES once `gx1.scripts.fetch_outside_m5_v1` has filled it. Without them only the dollar
is counted, and rates are taken from closed hours for DIVERGENCE.

LEAD: in 15 or 30 minutes the driver moves more than 1.5 of its own ATR14 on such bars. Its weight on gold comes from the
20 trading days that ended before the move. Gold has done less than half of what the weight says. Trade the rest of it.
DIVERGENCE: in four hours dollar and rates both rise by more than half their usual four-hour move, and gold rises as much. Trade with gold.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.features import outside_markets_v1 as hourly
from gx1.gbdt import data, evaluate, labels, trades
from gx1.gbdt.config import Horizon
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run
from gx1.setups import rules, setup_scanner as scan

EURO = Path("/home/andre2/GX1_EURUSD_DATA/data/native_eurusd/EURUSD_M1_NATIVE_20030102_20260701_WEEKCLOSED_V1")
RATES = Path("/home/andre2/GX1_DATA/research/OANDA_OUTSIDE_M5_2015_2026H1/USB10Y_USD_M5.parquet")
FIVE = pd.Timedelta("5min")
SIZE, SHARE, MONTH, LEAST_LINK, LEAST_LEFT = 1.5, 0.5, 20 * 276, 0.1, 0.25
SPANS = {"15m": 3, "30m": 6}
RACES = {"0.5_30m": (0.5, 6), "0.5_1h": (0.5, 12), "1.0_2h": (1.0, 24)}
AFTER = {"15m": 3, "30m": 6, "60m": 12, "120m": 24}


def euro(first=2015):
    """Five-minute euro closes from one-minute quotes, indexed by the end of the bar."""
    d = pd.concat([pd.read_parquet(EURO / f"year={y}/part-000.parquet", columns=["time", "close"]) for y in range(first, 2027)], ignore_index=True)
    d = d[d.time < pd.Timestamp(scan.END, tz="UTC")]
    model.need(d.time.is_monotonic_increasing and d.time.is_unique and (d.close > 0).all(), "EURO")
    five = d.set_index("time").close.resample("5min").last().dropna()
    return pd.Series(np.log(five.to_numpy(float)), five.index + FIVE)


def notes():
    """Five-minute note closes by the end of the bar, or None when they are not here."""
    if not RATES.exists():
        return None
    d = pd.read_parquet(RATES, columns=["time", "close"])
    d = d[d.time < pd.Timestamp(scan.END, tz="UTC")]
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


def signals(s, dollar, rates):
    gold, unit = np.log(s.m.close), s.m.unit / s.m.close
    out = {f"DOLLAR_LEADS_{k}": lead(gold, dollar, unit, n) for k, n in SPANS.items()}
    fine = notes()
    if fine is not None:
        note = -seen(fine, s.bars, "20min")
        out |= {f"RATES_LEAD_{k}": lead(gold, note, unit, n) for k, n in SPANS.items()}
    out["DIVERGENCE"] = divergence(gold, dollar, rates)
    return out


def events(s, side):
    side = side.copy()
    side[~s.known] = 0
    row = rules.cooled(side, scan.COOLDOWN)
    e = pd.DataFrame(dict(row=row, time=s.bars.time.iloc[row].to_numpy(), side=side[row].astype(int), week=s.week[row]))
    e["time"] = pd.to_datetime(e.time, utc=True)
    return e.assign(year=e.time.dt.year)


def judged(s, found):
    """Right, net R and luck. Luck is the same month, New York hour and side, as in the setup scanner."""
    close = s.m.close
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
            for e in found.values():
                here, row = (e.side == side).to_numpy(), e.row.to_numpy()
                e.loc[here, k], e.loc[here, k + "|over"] = v[row[here]], (v - luck)[row[here]]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.count == (a.out is not None):
        parser.error("choose --count or --out")
    if a.out and not RATES.exists():
        parser.error("five-minute rates are missing, see gx1.scripts.fetch_outside_m5_v1")
    began, s = time.time(), scan.Scanner(data.load(scan.END))
    dollar = -seen(euro(), s.bars, "20min")
    rates = -seen(hourly.load("USB10Y_USD")[0], s.bars, "3h")
    found = {k: events(s, v) for k, v in signals(s, dollar, rates).items()}
    late = s.bars.time.dt.year.to_numpy() >= scan.FIRST_YEAR
    print("bars with a fresh price since 2016: dollar", round(float(np.isfinite(dollar[late]).mean()), 4), "rates by the hour", round(float(np.isfinite(rates[late]).mean()), 4), "five-minute rates", RATES.exists())
    print("link between gold and dollar, 30 minutes, median per year", pd.Series(link(np.log(s.m.close), dollar, 6)[1][late]).groupby(s.bars.time.dt.year.to_numpy()[late]).median().round(2).to_dict())
    for k, e in found.items():
        print(f"{k:18}", scan.counts(e))
    if a.count:
        return
    a.out.mkdir(parents=True, exist_ok=False)
    found, result = judged(s, found), {}
    for k, e in found.items():
        result[k] = {}
        for p, x in dict(all=e, **{p: scan.in_epoch(e, p) for p in scan.EPOCHS}).items():
            result[k][p] = dict(events=len(x), **{c: dict(mean=round(float(x[c].mean()), 4), interval=evaluate.interval(x[c].to_numpy(float), x.week.to_numpy())) for c in x if "|" in c}) if len(x) else dict(events=0)
    pd.concat([e.assign(setup=k) for k, e in found.items()], ignore_index=True).to_parquet(a.out / "EVENTS.parquet")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, source=run.sha(Path(__file__).read_bytes()), rates=run.sha(RATES.read_bytes()), setups=result, seconds=round(time.time() - began)), indent=1) + "\n").encode())
    print(json.dumps({k: {p: {c: v[c] for c in ("1.0_2h|right|over", "1.0_2h|r", "60m|right|over") if c in v} for p, v in r.items()} for k, r in result.items()}, indent=1))


if __name__ == "__main__":
    main()
