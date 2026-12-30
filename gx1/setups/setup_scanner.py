"""Find every setup in `rules.py` since 2016, and ask which way the market went afterwards. No model, no orders.

    python -m gx1.setups.setup_scanner --count                 how often each rule fires, no outcomes
    python -m gx1.setups.setup_scanner --out RUN_FOLDER        everything

Limits lie 1.0 or 1.5 H1 ATR above and below the close, for one or four hours. RIGHT counts every event: the side reached
first, or where the price stood when time ran out. LUCK is the same number for all moments in the same month, New York hour
and direction, so gold's rise earns nothing. Net R enters at the next open, on real bid and ask, stop and target equally far.

This answers a question about direction, by a demand fixed when it was asked. It does not say that anything earns money: gx1.judge.net_move alone does that.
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
from gx1.setups import market, rules

END = "2026-07-01"  # later prices are sealed
FIRST_YEAR, COOLDOWN, LEAST = 2016, 24, 150
EPOCHS = {"2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}
RACES = {"1.0_4h": (1.0, 48), "1.0_1h": (1.0, 12), "1.5_4h": (1.5, 48), "1.5_1h": (1.5, 12)}
MAIN, SHAMS = "1.0_4h", 2000


def outcomes(bars, atr):
    """Per race and bar, for a buy and a sell: was it right, was a limit reached, and net R."""
    out = {}
    for name, (reach, length) in RACES.items():
        way = labels.direction(bars, atr, Horizon(length, reach))
        for side in (1, -1):
            got = trades.triple_barrier(bars, atr, reach, reach, length, side)
            out[name, side] = pd.DataFrame(dict(right=np.where(way.later == 0, 0.5, way.later == side), decided=way.side != 0, first=way.side == side, r=got.r), dtype=float).where(pd.Series(way.known))
    return out


def usual(value, cell, ok):
    """Mean over all usable bars in the same month and New York hour."""
    return (np.bincount(cell[ok], value[ok], cell.max() + 1) / np.maximum(np.bincount(cell[ok], minlength=cell.max() + 1), 1))[cell]


def page(e, percent=95.0):
    """Numbers for one group of events in every race."""
    out = dict(events=len(e))
    if len(e) < 2:
        return out
    for name in RACES:
        g = {k: e[f"{name}|{k}"].to_numpy(float) for k in ("right", "decided", "first", "r", "luck", "luck_r")}
        done, week = g["decided"] == 1, e.week.to_numpy()
        out[name] = dict(right=round(float(g["right"].mean()), 4), luck=round(float(g["luck"].mean()), 4), over_luck=round(float((g["right"] - g["luck"]).mean()), 4),
                         over_luck_interval=evaluate.interval(g["right"] - g["luck"], week, percent=percent), decided=round(float(done.mean()), 4),
                         right_decided=round(float(g["first"][done].mean()), 4) if done.any() else None, net_r=round(float(g["r"].mean()), 4),
                         net_r_interval=evaluate.interval(g["r"], week, percent=percent), luck_r=round(float(g["luck_r"].mean()), 4))
    return out


def in_epoch(e, name):
    a, b = EPOCHS[name]
    return e[(e.year >= a) & (e.year <= b)]


def verdict(e, tests):
    """The locked demands. Direction decides, net R is told beside it."""
    parts = [in_epoch(e, k) for k in EPOCHS]
    often = all(len(p) >= LEAST for p in parts)
    more = [float((p[f"{MAIN}|right"] - p[f"{MAIN}|luck"]).mean()) if len(p) else float("nan") for p in parts]
    low, high = evaluate.interval((e[f"{MAIN}|right"] - e[f"{MAIN}|luck"]).to_numpy(float), e.week.to_numpy(), draws=20000, percent=100 - 5 / tests)
    every = all(x > 0 for x in more)
    return dict(often_enough=often, over_luck_every_epoch=every, surer_than_many_tries=bool(low is not None and low > 0), interval=(low, high), weakest_epoch=round(min(more), 4) if often else None,
                earns_every_epoch=all(len(p) and p[f"{MAIN}|r"].mean() > 0 for p in parts), says="HOLDS" if often and every and low > 0 else "TOO_FEW" if not often else "FAILS")


def by_hour(e):
    g = e.groupby(e.time.dt.hour)
    return {int(h): dict(events=len(x), right=round(float(x[f"{MAIN}|right"].mean()), 3), over_luck=round(float((x[f"{MAIN}|right"] - x[f"{MAIN}|luck"]).mean()), 3), net_r=round(float(x[f"{MAIN}|r"].mean()), 3)) for h, x in g}


def by_chance(found, table, cell, ok):
    """If every setup were drawn blindly from the same months and hours: how many would be over luck in all epochs, and how good would the best one look?"""
    rng, order = np.random.default_rng(5), np.argsort(np.where(ok, cell, cell.max() + 1), kind="stable")[: ok.sum()]
    start, size = np.searchsorted(cell[order], np.arange(cell.max() + 1)), np.bincount(cell[ok], minlength=cell.max() + 1)
    good, best = np.zeros(SHAMS, int), np.full(SHAMS, -np.inf)
    for e in found.values():
        weak = np.full(SHAMS, np.inf)
        for name in EPOCHS:
            p = in_epoch(e, name)
            if len(p) < LEAST:
                break
            c, buy = cell[p.row], p.side.to_numpy() > 0
            pick = order[start[c] + (rng.random((SHAMS, len(p))) * size[c]).astype(int)]
            got = np.where(buy, table[MAIN, 1].right.to_numpy()[pick], table[MAIN, -1].right.to_numpy()[pick]).mean(1)
            weak = np.minimum(weak, got - p[f"{MAIN}|luck"].mean())
        else:
            good, best = good + (weak > 0), np.maximum(best, weak)
    return dict(over_luck_every_epoch_usual=round(float(good.mean()), 2), over_luck_every_epoch_95=int(np.percentile(good, 95)), best_weakest_epoch_usual=round(float(np.median(best)), 4), best_weakest_epoch_95=round(float(np.percentile(best, 95)), 4))


class Scanner:
    def __init__(self, bars):
        self.bars, self.m = bars, market.read(bars)
        self.turned, self.known = self.m.mirrored(), labels.can_be_followed(bars, self.m.unit, max(b for _, b in RACES.values()))
        self.known &= (bars.time.dt.year >= FIRST_YEAR).to_numpy()
        now = model.clock(bars) + model.BAR_NS
        self.week = (now // 10**9 // 86400 + 3) // 7
        self.cell = pd.factorize(bars.time.dt.year * 10000 + bars.time.dt.month * 100 + self.m.ny // 60)[0]

    def events(self, name, m=None, turned=None):
        side = rules.signals(m or self.m, turned or self.turned, name)
        side[~self.known] = 0
        row = rules.cooled(side, COOLDOWN)
        return pd.DataFrame(dict(row=row, time=self.bars.time.to_numpy()[row], side=side[row], unit=self.m.unit[row], close=self.m.close[row], week=self.week[row])).assign(
            time=lambda d: pd.to_datetime(d.time, utc=True), year=lambda d: d.time.dt.year)

    def value(self, table):
        """Bar tables of what is usual, once per race and side."""
        self.table = table
        self.plain = {k: (usual(t.right.fillna(0).to_numpy(float), self.cell, self.known), usual(t.r.fillna(0).to_numpy(float), self.cell, self.known)) for k, t in table.items()}

    def judged(self, e):
        out = e.copy()
        for name in RACES:
            for k in ("right", "decided", "first", "r", "luck", "luck_r"):
                out[f"{name}|{k}"] = np.nan
            for side in (1, -1):
                here, t = (e.side == side).to_numpy(), self.table[name, side]
                row = e.row.to_numpy()[here]
                for k in ("right", "decided", "first", "r"):
                    out.loc[here, f"{name}|{k}"] = t[k].to_numpy(float)[row]
                for k, v in zip(("luck", "luck_r"), self.plain[name, side]):
                    out.loc[here, f"{name}|{k}"] = v[row]
        return out


def counts(e):
    return " ".join(f"{len(in_epoch(e, k)):6}" for k in EPOCHS) + f"  buys {100 * (e.side > 0).mean() if len(e) else 0:3.0f} %"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.count == (a.out is not None):
        parser.error("choose --count or --out")
    began, s = time.time(), Scanner(data.load(END, "2010-01-01"))
    found = {name: s.events(name) for name in rules.RULES}
    print("bars", len(s.bars), "last", s.bars.time.iloc[-1], "| events per epoch:", *EPOCHS, flush=True)
    for name, e in found.items():
        print(f"{name:20}", counts(e))
    if a.count:
        return
    a.out.mkdir(parents=True, exist_ok=False)
    s.value(outcomes(s.bars, s.m.unit))
    found = {k: s.judged(e) for k, e in found.items()}
    result = {}
    for name, e in found.items():
        sides = {"both": e, "buy": e[e.side > 0], "sell": e[e.side < 0]}
        result[name] = dict(family=rules.RULES[name][0], settings=rules.RULES[name][3], verdict=verdict(e, len(found)), hours=by_hour(e),
                            **{k: dict(all=page(x), **{p: page(in_epoch(x, p)) for p in EPOCHS}) for k, x in sides.items()})
    fixed = market.read(s.bars, fixed_utc=True)
    turned, clock = fixed.mirrored(), {}
    for name in (k for k, v in rules.RULES.items() if v[1]):
        e = s.judged(s.events(name, fixed, turned))
        clock[name] = dict(all=page(e), **{p: page(in_epoch(e, p)) for p in EPOCHS})
    chance = by_chance(found, s.table, s.cell, s.known)
    everything = pd.concat([e.assign(setup=k) for k, e in found.items()], ignore_index=True)
    everything.to_parquet(a.out / "EVENTS.parquet")
    source = {p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, market.__file__, rules.__file__, labels.__file__, trades.__file__, evaluate.__file__, data.__file__))}
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, source=source, end=END, cooldown_bars=COOLDOWN, tests=len(found), by_chance=chance, setups=result, fixed_utc_clock=clock,
                                                       events_sha256=run.sha((a.out / "EVENTS.parquet").read_bytes()), seconds=round(time.time() - began)), indent=1) + "\n").encode())
    order = sorted(result, key=lambda k: -(result[k]["verdict"]["weakest_epoch"] if result[k]["verdict"]["weakest_epoch"] is not None else -9))
    print("\nranked by the weakest epoch. right / over luck / net R per epoch, limits 1.0 within four hours")
    for name in order:
        r = result[name]
        cells = " | ".join("{:5} {:5.1f} {:+5.1f} {:+.3f}".format(x["events"], 100 * x[MAIN]["right"], 100 * x[MAIN]["over_luck"], x[MAIN]["net_r"]) if MAIN in x else f"{x['events']:5}" for x in (r["both"][p] for p in ("all", *EPOCHS)))
        print(f"{name:20} {cells} | {r['verdict']['interval']} {r['verdict']['says']}")
    print("by chance", chance, "seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
