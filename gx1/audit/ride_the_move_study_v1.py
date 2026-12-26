"""Join a move that is already under way and stay while it goes our way. Historical study only, no orders.

PLAN, fixed before any result was read. The user, 26 December 2026: the model is right in the middle of a
move, so take the last half of it, and let wins be much larger than the spread.
- A move is under way when price on M5 closes has come back from its last top or bottom by the limit of the
  horizon. Only bars up to now are used, so the move is known when the call is made.
- Entry at the close when the stored 61-field forecast is among the surest 10 percent, limits from the year
  before, and points the same way as the move. Horizons ONE_HOUR (0.75 H1 ATR) and FOUR_HOURS (1.5).
- Exit: no target. A stop follows the best price so far at a fixed distance of 1 or 2 times that limit, at
  most 20 trading days. The stop for a bar uses earlier bars only. An opening beyond it is filled there.
  Buy at ask, leave at bid, and the reverse. One position at a time. 1 R is the first stop distance.
- Four tests. Success: mean R above zero with a 98.75 percent interval over four-week blocks, above zero in
  2016-2021, 2022-2024 and 2025-2026H1, and better than RANDOM: ten entries in the same month and hour, same
  side, same stop in ATR.
- Description: hit rate of the surest calls by how far the move has come, seen live, and results in dollars.
- Financing, slippage and news are not included. Years looked at before, 2025-2026H1 is reused DEV. No TEST.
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
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

NAMES, TRAILS, DRAWS, TESTS = ("ONE_HOUR", "FOUR_HOURS"), (1.0, 2.0), 10, 4
COME = {"under 1": (-9, 1), "1-1.5": (1, 1.5), "1.5-2": (1.5, 2), "2-3": (2, 3), "over 3": (3, 1e9)}
SPANS = horizons.SPANS
_SHARED = {}


def live_move(close, reach):
    """Known at each bar: direction of the move under way (0 before the first) and its length in limits."""
    start = int(np.flatnonzero(np.isfinite(reach))[0])
    c, r, way, top, floor = close.tolist(), reach.tolist(), 0, start, start
    ways, length = np.zeros(len(c), np.int8), np.zeros(len(c))
    for i in range(start, len(c)):
        if way >= 0 and c[i] > c[top]:
            top = i
        if way <= 0 and c[i] < c[floor]:
            floor = i
        if way >= 0 and c[top] - c[i] >= r[i]:
            way, floor, origin = -1, i, c[top]
        elif way <= 0 and c[i] - c[floor] >= r[i]:
            way, top, origin = 1, i, c[floor]
        if way:
            ways[i], length[i] = way, way * (c[i] - origin) / r[i]
    return ways, length


def ride(q, i, side, far):
    """Result in R after spread with a stop that follows, and bars held. None when the tape ends first."""
    n = len(q["bid_close"])
    out, back = ("bid", "ask") if side > 0 else ("ask", "bid")
    enter, best, a = q[back + "_close"][i], side * q[out + "_close"][i], i + 1
    for size in (300, charts.LONGEST - 300):
        b = min(a + size, n)
        good, bad = (q[out + "_high"][a:b], q[out + "_low"][a:b]) if side > 0 else (-q[out + "_low"][a:b], -q[out + "_high"][a:b])
        peak = np.maximum.accumulate(np.r_[best, good])
        hit = bad <= peak[:-1] - far
        if hit.any():
            k = int(hit.argmax())
            return (min(peak[k] - far, side * q[out + "_open"][a + k]) - side * enter) / far, a + k - i
        best, a = peak[-1], b
        if a >= n:
            return None
    return side * (q[out + "_close"][a - 1] - enter) / far, a - 1 - i


def one_test(job):
    """Rows: M5 row, side, R, bars held, stop distance, mean R of matched random entries."""
    name, trail = job
    q, atr, cell, pool = (_SHARED[k] for k in ("q", "atr", "cell", "pool"))
    rows, sides = _SHARED[name]
    rng, free, out = np.random.default_rng([11, NAMES.index(name), int(trail)]), -1, []
    size = trail * horizons.HORIZONS[name][1]
    for i, side in zip(rows.tolist(), sides.tolist()):
        if i <= free:
            continue
        got = ride(q, i, side, size * atr[i])
        if got is None:
            continue
        free = i + got[1]
        rest = [ride(q, k, side, size * atr[k]) for k in rng.choice(pool[cell[i]], DRAWS).tolist()]
        rest = [r[0] for r in rest if r is not None]
        out.append((i, side, got[0], got[1], size * atr[i], np.mean(rest) if rest else np.nan))
    return np.array(out, float).reshape(-1, 6)


def page(d, years, block):
    out, at = {}, d[:, 0].astype(int)
    for label, (a, b) in SPANS.items():
        x = d[(years[at] >= a) & (years[at] <= b)]
        won = x[:, 2] > 0
        out[label] = dict(count=len(x), won_percent=round(100 * float(won.mean()), 1), mean_r=round(float(x[:, 2].mean()), 3),
                          mean_win_r=round(float(x[won, 2].mean()), 2), mean_loss_r=round(float(x[~won, 2].mean()), 2),
                          mean_dollars=round(float((x[:, 2] * x[:, 4]).mean()), 2), random_r=round(float(np.nanmean(x[:, 5])), 3))
    ok = np.isfinite(d[:, 5])
    out["all"].update(mean_r_9875=charts.interval(d[:, 2], block[at], 0.05 / TESTS), mean_r_95=charts.interval(d[:, 2], block[at], 0.05),
                      over_random_95=charts.interval(d[ok, 2] - d[ok, 5], block[at][ok], 0.05), median_hours=round(float(np.median(d[:, 3])) / 12, 1),
                      bought_percent=round(100 * float((d[:, 1] > 0).mean()), 1), median_stop=round(float(np.median(d[:, 4])), 2))
    return out


def verdict(p):
    checks = dict(above_zero_with_interval=p["all"]["mean_r_9875"][0] > 0, every_period_above_zero=all(p[k]["mean_r"] > 0 for k in SPANS),
                  better_than_random=p["all"]["mean_r"] > p["all"]["random_r"])
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(checks, success=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of LONGER_HORIZON_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, fork = time.time(), run.load_tape(), multiprocessing.get_context("fork")
    years, now, atr = bars.time.dt.year.to_numpy(), model.clock(bars) + model.BAR_NS, model.h1_atr(bars)
    block = ((now // 10**9 // 86400 + 3) // 7) // 4
    cell = pd.factorize(pd.Series(years * 10000 + bars.time.dt.month.to_numpy() * 100 + (now // (3600 * 10**9)) % 24))[0]
    order = np.argsort(cell, kind="stable")
    pool = np.split(order, np.flatnonzero(np.diff(cell[order])) + 1)
    _SHARED.update(q=charts.quotes(bars), atr=atr, cell=cell, pool=pool)
    close, result = bars.close.to_numpy(float), {}
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        stored_rows, stored = z["rows"], {k: z[k] for k in NAMES}
    for name in NAMES:
        horizon, size = horizons.HORIZONS[name]
        p = np.full(len(bars), np.nan)
        p[stored_rows] = stored[name]
        side, resolved = horizons.first_reach(bars, horizon, size)
        rows = []
        for y in range(SPANS["all"][0], SPANS["all"][1] + 1):
            at = np.flatnonzero((years == y) & np.isfinite(p))
            rows.append(at[model.tier(p[at], model.cutoffs(p[(years == y - 1) & resolved & np.isfinite(p)])) >= 1])
        rows = np.concatenate(rows)
        call = np.where(p[rows] > 0.5, 1, -1)
        way, length = (v[rows] for v in live_move(close, size * atr))
        hit, decided = call == side[rows], side[rows] != 0
        result[name] = {}
        for label, along in (("call_with_the_move", call == way), ("call_against_the_move", call == -way)):
            result[name][label] = {k: dict(calls=int((along & (length >= lo) & (length < hi)).sum()),
                                           hit_percent=round(100 * float(hit[along & decided & (length >= lo) & (length < hi)].mean()), 1))
                                   for k, (lo, hi) in COME.items() if (along & decided & (length >= lo) & (length < hi)).any()}
            print(name, label, result[name][label], flush=True)
        _SHARED[name] = rows[call == way], call[call == way]
    jobs = [(n, t) for n in NAMES for t in TRAILS]
    with fork.Pool(4) as pool_:
        done = dict(zip(jobs, pool_.map(one_test, jobs, chunksize=1)))
    for (name, trail), d in done.items():
        r = page(d, years, block)
        r["verdict"] = verdict(r)
        result[name][f"stop_{trail:g}"] = r
        for k in SPANS:
            print(f"{name:11}stop {trail:g}  {k:24}", r[k], flush=True)
        print(name, trail, r["verdict"], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "TRADES.npz", **{f"{n}|{t:g}": d for (n, t), d in done.items()})
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, charts.__file__, horizons.__file__))},
        result=result, seconds=round(time.time() - began)), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
