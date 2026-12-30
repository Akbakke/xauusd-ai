"""Setups that last days on gold, with every cost. No model, no orders.

    python -m gx1.setups.swing_scanner --count                 how often each rule fires, no outcomes
    python -m gx1.setups.swing_scanner --out RUN_FOLDER        everything

A trade opens at the next M5 open after the H4 close, on real bid and ask. Three ways out, distances in D1 ATR14:
FIXED      stop 1.0, target 2.5, closed after five trading days
CHANDELIER stop 3.0 under the best price since the start, moved at each H4 close, no target, closed after twenty days
TIME       stop 1.0, no target, closed after five days
R is the result over the first stop distance, after spread, slippage of 1 basis point per market fill, and financing for
every calendar night. LUCK is the mean of the same trade opened after every H4 close in the epoch, same side.
"""

import argparse
import json
from pathlib import Path
import time

import numba
import numpy as np
import pandas as pd

from gx1.data import gold
from gx1.features import market_panel_v1 as panel
from gx1.gbdt import data, evaluate
from gx1.scripts import run_selective_direction_v1 as run
from gx1.setups import swing

END = "2026-07-01"  # later prices are sealed
DAY = 276  # M5 bars
EPOCHS = {"2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}
BEFORE = {"2011-2015": (2011, 2015)}  # told beside them, not part of the demands
EXITS = {"FIXED": (1.0, 2.5, 0.0, 5 * DAY), "CHANDELIER": (3.0, np.inf, 3.0, 20 * DAY), "TIME": (1.0, np.inf, 0.0, 5 * DAY)}  # stop, target, trail, bars
SLIP, COOLDOWN, LEAST = 1e-4, 5 * DAY, 20


@numba.njit
def _follow(rows, pay, open_, high, low, close, size, h4_end, stop, take, trail, bars, slip):
    """Follow a buy. A sell is a buy in mirrored prices. When stop and target share a bar, the stop counts."""
    m, n = len(rows), len(close)
    paid, got, last, target = np.full(m, np.nan), np.full(m, np.nan), np.zeros(m, np.int64), np.zeros(m, np.bool_)
    for j in range(m):
        i = rows[j]
        if i + bars >= n or not size[j] > 0:
            continue
        paid[j] = pay[i + 1] + slip * abs(pay[i + 1])
        floor, top, best = paid[j] - stop * size[j], paid[j] + take * size[j], -np.inf
        last[j] = i + bars
        for k in range(i + 1, i + bars + 1):
            if low[k] <= floor:
                at = min(open_[k], floor)
                got[j], last[j] = at - slip * abs(at), k
                break
            if high[k] >= top:
                got[j], last[j], target[j] = top, k, True
                break
            best = max(best, high[k])
            if trail > 0 and h4_end[k]:
                floor = max(floor, best - trail * size[j])
        else:
            got[j] = close[i + bars] - slip * abs(close[i + bars])
    return paid, got, last, target


def follow(bars, rows, size, h4_end, side, exit_, slip=SLIP):
    """Net R with its parts, per row. NaN where the tape ends before the time limit."""
    stop, take, trail, length = EXITS[exit_]
    q = {k: bars[k].to_numpy(float) for k in gold.QUOTES}
    prices = (q["ask_open"], q["bid_open"], q["bid_high"], q["bid_low"], q["bid_close"]) if side > 0 else (-q["bid_open"], -q["ask_open"], -q["ask_low"], -q["ask_high"], -q["ask_close"])
    paid, got, last, target = _follow(rows, *prices, size, h4_end, stop, take, trail, length, slip)
    known, first = np.isfinite(paid), np.minimum(rows + 1, len(bars) - 1)
    date = swing.trading_time(bars).dt.floor("D").astype("datetime64[ns]").astype("int64").to_numpy() // (86400 * 10**9)
    nights = np.where(known, date[last] - date[first], np.nan)
    rate = panel.financing("XAU_USD", side, bars.time.dt.year.to_numpy()[first])
    unit = stop * size
    night_cost, spread = rate / 365 * nights * np.abs(paid) / unit, (q["ask_open"] - q["bid_open"])[first] / unit
    return pd.DataFrame(dict(r=(got - paid) / unit - night_cost, night_r=night_cost, spread_r=np.where(known, spread, np.nan), nights=nights, target=np.where(known, target, np.nan).astype(float), last=last))


def later(bars, rows, side, length=5 * DAY):
    """Did the price stand further the right way five trading days later? Mid prices, no costs."""
    c = bars.close.to_numpy(float)
    ok = rows + length < len(c)
    move = np.where(ok, c[np.minimum(rows + length, len(c) - 1)] - c[rows], np.nan)
    return np.where(ok, np.where(move == 0, 0.5, np.sign(move) == side), np.nan)


def part(e, years):
    return e[(e.year >= years[0]) & (e.year <= years[1])]


def cooled(side, rows, bars):
    keep, free = [], -1
    for i in np.flatnonzero(side):
        if rows[i] >= free:
            keep.append(i)
            free = rows[i] + bars
    return np.array(keep, int)


def page(e, percent=95.0):
    out = dict(events=len(e))
    if len(e) < 2:
        return out
    month = e.month.to_numpy()
    ok = e.right5.notna().to_numpy()
    out["five_days"] = dict(events=int(ok.sum()), right=round(float(e.right5[ok].mean()), 4), over_luck=round(float((e.right5 - e.luck5)[ok].mean()), 4),
                            over_luck_interval=evaluate.interval((e.right5 - e.luck5)[ok].to_numpy(), month[ok], percent=percent)) if ok.any() else None
    for name in EXITS:
        x = e[e[f"{name}|r"].notna()]
        if not len(x):
            continue
        r, more, when = x[f"{name}|r"].to_numpy(), (x[f"{name}|r"] - x[f"{name}|luck"]).to_numpy(), x.month.to_numpy()
        out[name] = dict(events=len(x), net_r=round(float(r.mean()), 4), net_r_interval=evaluate.interval(r, when, percent=percent), won=round(float((r > 0).mean()), 4),
                         target=round(float(x[f"{name}|target"].mean()), 4), luck_r=round(float(x[f"{name}|luck"].mean()), 4), over_luck=round(float(more.mean()), 4),
                         over_luck_interval=evaluate.interval(more, when, percent=percent), over_trend=round(float((x[f"{name}|r"] - x[f"{name}|trend_luck"]).mean()), 4),
                         night_r=round(float(x[f"{name}|night_r"].mean()), 4), spread_r=round(float(x[f"{name}|spread_r"].mean()), 4), nights=round(float(x[f"{name}|nights"].mean()), 1),
                         without_best_five=round(float(np.sort(r)[:-5].mean()), 4) if len(r) > 10 else None)
    return out


def verdict(e, name, tests):
    """The locked demands, for one rule with one way out."""
    e = e[(e.year >= 2016) & e[f"{name}|r"].notna()]
    parts = [part(e, y) for y in EPOCHS.values()]
    more = e[f"{name}|r"] - e[f"{name}|luck"]
    low, high = evaluate.interval(more.to_numpy(), e.month.to_numpy(), draws=20000, percent=100 - 5 / tests)
    often = all(len(p) >= LEAST for p in parts)
    earns = all(len(p) and p[f"{name}|r"].mean() > 0 for p in parts)
    better = all(len(p) and (p[f"{name}|r"] - p[f"{name}|luck"]).mean() > 0 for p in parts)
    sure = low is not None and low > 0
    return dict(often_enough=often, earns_every_epoch=earns, over_luck_every_epoch=better, surer_than_many_tries=bool(sure), interval=(low, high),
                says="TOO_FEW" if not often else "HOLDS" if earns and better and sure else "FAILS")


class Scanner:
    def __init__(self, bars):
        self.bars, self.s = bars, swing.read(bars)
        self.turned = self.s.mirrored()
        time_ = bars.time.iloc[self.s.row].reset_index(drop=True)
        self.about = pd.DataFrame(dict(row=self.s.row, time=time_, year=time_.dt.year, month=time_.dt.year * 12 + time_.dt.month))
        self.about["epoch"] = sum((np.where((self.about.year >= a) & (self.about.year <= b), k + 1, 0) for k, (a, b) in enumerate({**BEFORE, **EPOCHS}.values())))
        self.ready = (self.about.epoch > 0).to_numpy() & np.isfinite(self.s.unit) & np.isfinite(self.s.day_calm_before)

    def events(self, name):
        side = swing.signals(self.s, self.turned, name)
        side[~self.ready] = 0
        at = cooled(side, self.s.row, COOLDOWN)
        return self.about.iloc[at].assign(at=at, side=side[at], unit=self.s.unit[at]).reset_index(drop=True)

    def value(self):
        """The same trades after every H4 close, and their means per epoch, also only while the D1 trend agrees."""
        ends = np.zeros(len(self.bars), bool)
        ends[self.s.row] = True
        epoch, self.all = self.about.epoch.to_numpy(), {}
        for side, view in ((1, self.s), (-1, self.turned)):
            trend = np.asarray(swing.trend_up(view), bool)
            right = later(self.bars, self.s.row, side)
            self.all[side, "five"] = right, self._usual(right, epoch, self.ready)
            for name in EXITS:
                t = follow(self.bars, self.s.row, self.s.unit, ends, side, name)
                self.all[side, name] = t.assign(luck=self._usual(t.r.to_numpy(), epoch, self.ready), trend_luck=self._usual(t.r.to_numpy(), epoch, self.ready & trend))

    @staticmethod
    def _usual(value, epoch, ok):
        out = np.full(len(value), np.nan)
        for k in range(1, len(BEFORE) + len(EPOCHS) + 1):
            out[epoch == k] = np.nanmean(value[ok & (epoch == k)])
        return out

    def judged(self, e):
        out = e.copy()
        for side in (1, -1):
            here = (e.side == side).to_numpy()
            at = e["at"].to_numpy()[here]
            for k, v in zip(("right5", "luck5"), self.all[side, "five"]):
                out.loc[here, k] = v[at]
            for name in EXITS:
                for k in self.all[side, name].columns:
                    out.loc[here, f"{name}|{k}"] = self.all[side, name][k].to_numpy(float)[at]
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.count == (a.out is not None):
        parser.error("choose --count or --out")
    began, s, periods = time.time(), Scanner(data.load(END, "2010-01-01")), {**BEFORE, **EPOCHS}
    found = {k: s.events(k) for k in swing.RULES}
    print("H4 bars", len(s.s.row), "last", s.about.time.iloc[-1], "| events per epoch:", *periods, flush=True)
    for name, e in found.items():
        print(f"{name:18}", *(f"{len(part(e, y)):5}" for y in periods.values()), f" buys {100 * (e.side > 0).mean():3.0f} %")
    if a.count:
        print("D1 ATR over price, median in percent:", (100 * pd.Series(s.s.unit / s.s.close)[s.ready].groupby(s.about.year[s.ready]).median()).round(2).to_dict())
        return
    a.out.mkdir(parents=True, exist_ok=False)
    s.value()
    found, tests = {k: s.judged(e) for k, e in found.items()}, len(swing.RULES) * len(EXITS)
    result = {}
    for name, e in found.items():
        late = e[e.year >= 2016]
        sides = {"both": late, "buy": late[late.side > 0], "sell": late[late.side < 0]}
        result[name] = dict(family=swing.RULES[name][0], settings=swing.RULES[name][3], verdict={x: verdict(e, x, tests) for x in EXITS}, before={k: page(part(e, y)) for k, y in BEFORE.items()},
                            yearly_r={x: e.groupby("year")[f"{x}|r"].sum().round(1).to_dict() for x in EXITS},
                            **{k: dict(all=page(x), **{p: page(part(x, y)) for p, y in EPOCHS.items()}) for k, x in sides.items()})
    usual = {f"{x}|{'buy' if side > 0 else 'sell'}": {p: round(float(s.all[side, x].luck[s.about.epoch == k + 1].iloc[0]), 4) for k, p in enumerate(periods)} for x in EXITS for side in (1, -1)}
    pd.concat([e.assign(setup=k) for k, e in found.items()], ignore_index=True).to_parquet(a.out / "EVENTS.parquet")
    source = {p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, swing.__file__, panel.__file__, evaluate.__file__, data.__file__))}
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, source=source, end=END, tests=tests, slip=SLIP, cooldown_bars=COOLDOWN, luck=usual, setups=result,
                                                       events_sha256=run.sha((a.out / "EVENTS.parquet").read_bytes()), seconds=round(time.time() - began)), indent=1) + "\n").encode())
    print("\nluck, net R of a trade after every H4 close:", json.dumps(usual, indent=0))
    for x in EXITS:
        print(f"\n{x}: events / net R / over luck, for all, then per epoch")
        for name, r in result.items():
            cells = " | ".join("{:4} {:+.3f} {:+.3f}".format(q[x]["events"], q[x]["net_r"], q[x]["over_luck"]) if x in q else f"{q['events']:4}" for q in [*(r["both"][p] for p in ("all", *EPOCHS)), *r["before"].values()])
            print(f"{name:18} {cells} | {r['both']['all'][x]['net_r_interval']} {r['verdict'][x]['says']}")
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
