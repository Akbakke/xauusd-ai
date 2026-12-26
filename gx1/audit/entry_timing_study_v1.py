"""When in a run of sure calls should a position be opened? Historical study only, no orders.

PLAN, fixed before any result was read. The user, 26 December 2026: "Ja, test det". Version 2 is right 62 percent of
the time over all sure bars, but only 54 (one hour) and 58 percent (four hours) at the first call of a run.
- Forecasts of SELECTIVE_DIRECTION_V2_20261226_001, one and four hours, surest 10 percent, limits from the year before.
- A run is sure calls to one side. It ends when no such call has come for one horizon, or at a sure call to the
  other side. At most one entry per run, always at a bar that is itself sure, using closed bars only.
- FIRST enters at the first call. Six rules wait: 15M, 1H and 4H for the first sure call at least that long after
  the start; PULLBACK until price has come back half a limit from its best close of the run; CONFIRM until price has
  gone half a limit the right way; STRONG until a call is among the surest 2 percent. A limit is 0.75 H1 ATR for one
  hour and 1.5 for four. Runs that never qualify give no entry.
- HIT: which limit is reached first from the entry, as SKILL, hit rate minus chance with the same yearly share of up
  calls. A rule is better when SKILL minus that of FIRST has a 99.58 percent interval (12 tests) over four-week
  blocks above zero, and is positive in 2016-2021, 2022-2024 and 2025-2026H1.
- VALUE: one position at a time, following stop of two limits, bid and ask, as in ride_the_move_study_v1. A rule pays when
  mean R is above zero with a 99.58 percent interval (12 tests, FIRST apart) and in all three periods, sells are not below
  zero, and it beats RANDOM entries of the same month, hour and side with a 95 percent interval.
- Description: hit rate by age of the run, one bar per run and age. Financing and slippage are not included.
- Years looked at many times before, 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import chart_setup_study_v1 as charts
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import ride_the_move_study_v1 as riding
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

NAMES, SPANS, TESTS = riding.NAMES, horizons.SPANS, 12
WAITS = {"15M": 3, "1H": 12, "4H": 48}
RULES = ("FIRST", *WAITS, "PULLBACK", "CONFIRM", "STRONG")
AGES = (0, 3, 6, 12, 24, 48, 96, 192)


def sure_calls(p, years, resolved):
    """Tier per row, 0 where there is no forecast or no year before."""
    level, known = np.zeros(len(p), int), np.isfinite(p)
    for y in range(SPANS["all"][0], SPANS["all"][1] + 1):
        at = np.flatnonzero((years == y) & known)
        level[at] = model.tier(p[at], model.cutoffs(p[(years == y - 1) & resolved & known]))
    return level


def entries(rows, call, level, close, half, gap):
    """Entry rows and sides per rule, and per age. `rows` are the sure rows, `call` and `level` belong to them."""
    out, aged, sizes = {r: [] for r in RULES}, {a: [] for a in AGES}, []
    last, way, start = -10**9, 0, 0
    for i, side, tier in zip(rows.tolist(), call.tolist(), level.tolist()):
        if side != way or i - last > gap:
            way, start, best, open_, ages = side, i, side * close[i], set(RULES), list(AGES)
            sizes.append(0)
        else:
            best = max(best, float((side * close[last + 1 : i + 1]).max()))
        sizes[-1], last, now = i - start, i, side * close[i]
        ready = {"FIRST": True, "PULLBACK": best - now >= half[i], "CONFIRM": now - side * close[start] >= half[i], "STRONG": tier >= 2,
                 **{k: i - start >= v for k, v in WAITS.items()}}
        for r in [r for r in open_ if ready[r]]:
            out[r].append((i, side))
            open_.remove(r)
        while ages and i - start >= ages[0]:
            aged[ages.pop(0)].append((i, side))
    pack = lambda d: {k: np.array(v, int).reshape(-1, 2) for k, v in d.items()}  # noqa: E731
    return pack(out), pack(aged), np.array(sizes)


def hits(entered, side, years, block):
    """SKILL per rule and period, and the paired difference against FIRST."""
    base, got, out = np.flatnonzero((side != 0) & (years >= SPANS["all"][0])), {}, {}
    for r, e in entered.items():
        e = e[side[e[:, 0]] != 0]
        up, hit = e[:, 1] > 0, e[:, 1] == side[e[:, 0]]
        got[r] = e[:, 0], up, hit, hit - horizons.chance(e[:, 0], up, side, years, base)
    for label, (a, b) in SPANS.items():
        inside = np.unique(block[(years >= a) & (years <= b)])
        pick, page, drawn = np.random.default_rng(12).integers(0, len(inside), (20000, len(inside))), {}, {}
        for r, (rows, up, hit, gain) in got.items():
            m = (years[rows] >= a) & (years[rows] <= b)
            at = np.searchsorted(inside, block[rows[m]])
            total, count = np.bincount(at, gain[m], len(inside)), np.bincount(at, minlength=len(inside))
            drawn[r] = 100 * total[pick].sum(1) / np.maximum(count[pick].sum(1), 1)
            page[r] = dict(count=int(m.sum()), hit_percent=round(100 * float(hit[m].mean()), 1), skill=round(100 * float(gain[m].mean()), 2),
                           up_percent=round(100 * float(up[m].mean()), 1))
            if r != "FIRST":
                tail = 50 * 0.05 / TESTS
                page[r].update(over_first=round(page[r]["skill"] - page["FIRST"]["skill"], 2),
                               over_first_9958=[round(float(q), 2) for q in np.percentile(drawn[r] - drawn["FIRST"], [tail, 100 - tail])])
        out[label] = page
    out["better"] = {r: bool(out["all"][r]["over_first_9958"][0] > 0 and all(out[s][r]["over_first"] > 0 for s in SPANS)) for r in entered if r != "FIRST"}
    return out


def _value(job):
    name, rule = job
    riding._SHARED[name] = riding._SHARED[job]
    return riding.one_test((name, 2.0))


def value(d, years, block):
    page = riding.page(d, years, block)
    at, sells = d[:, 0].astype(int), d[:, 1] < 0
    page["all"].update(mean_r_9958=charts.interval(d[:, 2], block[at], 0.05 / TESTS), buys_r=round(float(d[~sells, 2].mean()), 3), sells_r=round(float(d[sells, 2].mean()), 3),
                       random_buys_r=round(float(np.nanmean(d[~sells, 5])), 3), random_sells_r=round(float(np.nanmean(d[sells, 5])), 3))
    whole = page["all"]
    page["pays"] = bool(whole["mean_r_9958"][0] > 0 and all(page[s]["mean_r"] > 0 for s in SPANS) and whole["sells_r"] >= 0 and whole["over_random_95"][0] > 0)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of SELECTIVE_DIRECTION_V2")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, result = time.time(), run.load_tape(), {}
    years, now, atr, close = bars.time.dt.year.to_numpy(), model.clock(bars) + model.BAR_NS, model.h1_atr(bars), bars.close.to_numpy(float)
    block = ((now // 10**9 // 86400 + 3) // 7) // 4
    cell = pd.factorize(pd.Series(years * 10000 + bars.time.dt.month.to_numpy() * 100 + (now // (3600 * 10**9)) % 24))[0]
    order = np.argsort(cell, kind="stable")
    riding._SHARED.update(q=charts.quotes(bars), atr=atr, cell=cell, pool=np.split(order, np.flatnonzero(np.diff(cell[order])) + 1))
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        stored_rows, stored = z["rows"], {k: z[k] for k in NAMES}
    for name in NAMES:
        horizon, size = horizons.HORIZONS[name]
        side, resolved = horizons.first_reach(bars, horizon, size)
        p = np.full(len(bars), np.nan)
        p[stored_rows] = stored[name]
        level = sure_calls(p, years, resolved)
        rows = np.flatnonzero(level)
        entered, aged, sizes = entries(rows, np.where(p[rows] > 0.5, 1, -1), level[rows], close, size * atr / 2, horizon)
        result[name] = dict(runs=len(sizes), run_hours=[round(float(v) / 12, 1) for v in np.percentile(sizes, [25, 50, 75, 90])],
                            hit=hits(entered, side, years, block), age={}, value={})
        print(name, "runs", len(sizes), "hours from first to last call, quartiles and 90 percent", result[name]["run_hours"], flush=True)
        for age, e in aged.items():
            e = e[side[e[:, 0]] != 0]
            result[name]["age"][f"{5 * age}m"] = dict(runs=len(e), hit_percent=round(100 * float((e[:, 1] == side[e[:, 0]]).mean()), 1))
        print(name, "AGE", result[name]["age"], flush=True)
        for label in SPANS:
            for r, v in result[name]["hit"][label].items():
                print(f"{name:11}{label:24}{r:9}", v, flush=True)
        print(name, "better", result[name]["hit"]["better"], flush=True)
        riding._SHARED.update({(name, r): (e[:, 0], e[:, 1]) for r, e in entered.items()})
    jobs = [(n, r) for n in NAMES for r in RULES]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        done = dict(zip(jobs, pool.map(_value, jobs, chunksize=1)))
    for (name, r), d in done.items():
        page = result[name]["value"][r] = value(d, years, block)
        print(f"VALUE {name:11}{r:9}", page["all"], {s: page[s]["mean_r"] for s in SPANS if s != "all"}, "pays", page["pays"], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "TRADES.npz", **{f"{n}|{r}": d for (n, r), d in done.items()})
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, result=result, seconds=round(time.time() - began), forecasts=run.sha((a.forecasts / "FORECASTS.npz").read_bytes()),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, riding.__file__, charts.__file__, horizons.__file__))}), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
