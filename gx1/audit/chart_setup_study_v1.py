"""Count five classic chart setups since 2010 and value them after spread. Historical study only, no orders.

PLAN, fixed before any result was read:
- Setups and stops exactly as in chart_setups_v1, on M15, H1 and H4: 15 tests. Entry at the close of the
  setup bar, buy at ask and leave at bid (and the reverse). Held to target or stop, at most 20 trading days,
  then closed at the market. One position at a time per setup and timeframe. 1 R is the stop distance.
- A bar touching both limits is a loss, and an opening beyond the stop is filled at the opening.
- RANDOM: 20 entries per setup in the same month, hour and side, with the same stop measured in H1 ATR.
- Success for a test: mean R above zero with a 99.67 percent interval (0.05 / 15) over four-week blocks,
  above zero in 2010-2015, 2016-2021, 2022-2024 and 2025-2026H1, and better than RANDOM.
- Description: the same setups where the four-hour value model of setup_value_study_v1 agrees or disagrees.
- Financing, slippage and news are not included. No fitting, but all years have been looked at before in
  other studies, and 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.features import chart_setups_v1 as charts
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

LONGEST, DRAWS, WORKERS, TESTS = 5520, 20, 7, 15
SPANS = {"all": (2010, 2026), "2010-2015": (2010, 2015), **run.PERIODS}
QUOTES = tuple(f"{s}_{k}" for s in ("bid", "ask") for k in ("open", "high", "low", "close"))
_SHARED = {}


def quotes(bars):
    parts = [pd.read_parquet(run.TAPE / f"year={y}/part-000.parquet", columns=["time", *QUOTES]) for y in range(model.FIRST_YEAR, 2027)]
    d = pd.concat(parts, ignore_index=True)
    model.need(d.time.equals(bars.time), "QUOTE_ROWS")
    return {k: d[k].to_numpy(float) for k in QUOTES}


def hold(q, i, side, far, target):
    """Result in R after spread, and bars held. None when the tape ends first."""
    n = len(q["bid_close"])
    out, back = ("bid", "ask") if side > 0 else ("ask", "bid")
    enter = q[back + "_close"][i]
    stop, goal = enter - side * far, enter + side * target * far
    a = i + 1
    for size in (300, LONGEST - 300):  # most positions end early
        b = min(a + size, n)
        high, low = q[out + "_high"][a:b], q[out + "_low"][a:b]
        lost, won = (low <= stop, high >= goal) if side > 0 else (high >= stop, low <= goal)
        hit = lost | won
        if hit.any():
            k = a + int(hit.argmax())
            if lost[k - a]:
                start = q[out + "_open"][k]
                fill = min(stop, start) if side > 0 else max(stop, start)
                return side * (fill - enter) / far, k - i
            return target, k - i
        a = b
        if a >= n:
            return None
    return side * (q[out + "_close"][a - 1] - enter) / far, a - 1 - i


def one_test(job):
    """Rows: M5 row, side, R, bars held, stop distance, mean R of matched random entries."""
    name, setup = job
    q, atr, pool, found = (_SHARED[k] for k in ("q", "atr", "pool", "found"))
    rng, free, out = np.random.default_rng([charts.SIDE_BARS, *map(ord, name + setup)]), -1, []
    for i, side, far in found[name][setup]:
        i = int(i)
        if i <= free or not np.isfinite(atr[i]):
            continue
        got = hold(q, i, side, far, charts.TARGET[setup])
        if got is None:
            continue
        free = i + got[1]
        rest = [hold(q, int(k), side, far * atr[k] / atr[i], charts.TARGET[setup]) for k in rng.choice(pool[_SHARED["cell"][i]], DRAWS)]
        rest = [r[0] for r in rest if r is not None]
        out.append((i, side, got[0], got[1], far, np.mean(rest) if rest else np.nan))
    return np.array(out, float).reshape(-1, 6)


def interval(value, block, level):
    _, block = np.unique(block, return_inverse=True)
    total, count = np.bincount(block, value), np.bincount(block)
    draw = np.random.default_rng(6).integers(0, len(count), (10000, len(count)))
    return [round(float(v), 3) for v in np.percentile(total[draw].sum(1) / count[draw].sum(1), [50 * level, 100 - 50 * level])]


def page(d, years, block):
    out, at = {}, d[:, 0].astype(int)
    for label, (a, b) in SPANS.items():
        m = (years[at] >= a) & (years[at] <= b)
        if m.sum() < 2:
            out[label] = dict(count=int(m.sum()), mean_r=0.0, random_r=0.0)
            continue
        x = d[m]
        out[label] = dict(count=int(m.sum()), won_percent=round(100 * float((x[:, 2] > 0).mean()), 1), mean_r=round(float(x[:, 2].mean()), 3),
                          random_r=round(float(np.nanmean(x[:, 5])), 3))
    ok = np.isfinite(d[:, 5])
    if len(d) > 1 and ok.sum() > 1:
        out["all"].update(mean_r_9967=interval(d[:, 2], block[at], 0.05 / TESTS), mean_r_95=interval(d[:, 2], block[at], 0.05),
                          over_random_95=interval(d[ok, 2] - d[ok, 5], block[at][ok], 0.05),
                          buys_percent=round(100 * float((d[:, 1] > 0).mean()), 1), median_hours=round(float(np.median(d[:, 3])) / 12, 1),
                          median_stop=round(float(np.median(d[:, 4])), 2))
    return out


def verdict(p):
    checks = dict(above_zero_with_interval=p["all"].get("mean_r_9967", [-1])[0] > 0, every_period_above_zero=all(p[k]["mean_r"] > 0 for k in SPANS),
                  better_than_random=p["all"]["mean_r"] > p["all"]["random_r"])
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(checks, success=all(checks.values()))


def with_model(d, path, years):
    """Mean R from 2016 where the four-hour value model prefers the same side, and where it does not."""
    with np.load(path) as z:
        rows = np.concatenate([z[f"FOUR_HOURS|{y}|rows"] for y in run.YEARS])
        gap = np.concatenate([z[f"FOUR_HOURS|{y}|buy"] - z[f"FOUR_HOURS|{y}|sell"] for y in run.YEARS])
    lean = np.full(len(years), np.nan)
    lean[rows] = gap
    at = d[:, 0].astype(int)
    use, same = (years[at] >= 2016) & np.isfinite(lean[at]), lean[at] * d[:, 1] > 0
    return {k: dict(count=int((use & m).sum()), mean_r=round(float(d[use & m, 2].mean()), 3) if (use & m).any() else None)
            for k, m in (("agrees", same), ("disagrees", ~same))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars = time.time(), run.load_tape()
    years, now = bars.time.dt.year.to_numpy(), model.clock(bars) + model.BAR_NS
    block = ((now // 10**9 // 86400 + 3) // 7) // 4
    cell = pd.factorize(pd.Series(years * 10000 + bars.time.dt.month.to_numpy() * 100 + (now // (3600 * 10**9)) % 24))[0]
    order = np.argsort(cell, kind="stable")
    pool = np.split(order, np.flatnonzero(np.diff(cell[order])) + 1)
    fork = multiprocessing.get_context("fork")
    _SHARED.update(bars=bars, q=quotes(bars), atr=model.h1_atr(bars), cell=cell, pool=pool)
    with fork.Pool(3) as p:
        _SHARED["found"] = dict(zip(charts.FRAMES, p.map(_find, charts.FRAMES)))
    print("found", {k: {s: len(v) for s, v in f.items()} for k, f in _SHARED["found"].items()}, round(time.time() - began), flush=True)
    jobs = [(n, s) for n in charts.FRAMES for s in charts.TARGET]
    with fork.Pool(WORKERS) as p:
        done = dict(zip(jobs, p.map(one_test, jobs, chunksize=1)))
    result = {}
    for (name, setup), d in done.items():
        r = result[f"{name}|{setup}"] = page(d, years, block)
        r["verdict"], r["model"] = verdict(r), with_model(d, a.value_study / "FORECASTS.npz", years)
        print(f"{name:4}{setup:12}", r["all"], "|", " ".join(f"{k[:9]} {r[k]['mean_r']:+.3f} n{r[k]['count']}" for k in SPANS if k != "all"),
              "| model", r["model"], "| success", r["verdict"]["success"], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "SETUPS.npz", **{"|".join(k): v for k, v in done.items()})
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, rules=charts.__doc__, source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, charts.__file__))},
        result=result, seconds=round(time.time() - began)), indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


def _find(name):
    return charts.find(_SHARED["bars"], name)


if __name__ == "__main__":
    main()
