"""Is gold's direction easier to call over four hours, a day or a week than over one hour?

PLAN, fixed before any score was read:
- Same tape, 61 fields, tree settings, yearly walk-forward and confidence limits as run_selective_direction_v1.
- Question: which side of the close is reached first. Limits grow with the square root of time:
  ONE_HOUR 12 bars and 0.75 H1 ATR, FOUR_HOURS 48 bars and 1.5, ONE_DAY 276 bars and 3.6, ONE_WEEK 1380
  bars and 8.0. Fits end one horizon before the forecast year. Bars are counted in trading time, so the daily break and weekends are allowed. A bar touching both sides is undecided.
- Gold rose strongly in these years, and that pays "always up" on long horizons. SKILL is therefore the hit
  rate minus what the same share of up calls would hit by chance in the same year.
- Judged in the surest 10 percent. A horizon has direction when the 95 percent interval of SKILL lies above
  zero and SKILL is positive in 2016-2021, 2022-2024 and 2025-2026H1. Intervals resample four-week blocks,
  since long outcomes overlap. Comparison between horizons is description.
- SETUPS, after the user's wish of 26 December 2026 for few trades that may last: take the first call in a
  tier, hold it to the limit on either side or to the end of the horizon, then take the next. Result in R,
  where 1 R is the distance to either limit, minus the spread at the start. A bar touching both limits is a
  loss. LONG is the same setups always bought. Financing, slippage and news are not included. Description.
- 2025-2026H1 is reused DEV. No TEST, external data or orders.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

HORIZONS = {"ONE_HOUR": (12, 0.75), "FOUR_HOURS": (48, 1.5), "ONE_DAY": (276, 3.6), "ONE_WEEK": (1380, 8.0)}
WORKERS, WEEKS = 7, 4
SPANS = {"all": (2016, 2026), **run.PERIODS}
_SHARED = {}


def spread(bars):
    """Ask minus bid at each close, from the same verified tape files."""
    parts = [pd.read_parquet(run.TAPE / f"year={y}/part-000.parquet", columns=["time", "bid_close", "ask_close"])
             for y in range(model.FIRST_YEAR, 2027)]
    d = pd.concat(parts, ignore_index=True)
    model.need(d.time.equals(bars.time), "SPREAD_ROWS")
    return (d.ask_close - d.bid_close).to_numpy(float)


def _forecast(job):
    window, year = job
    x, side, years, purge = (_SHARED[k] for k in ("x", "side", "years", "purge"))
    at, length = np.arange(len(years)), model.WINDOWS[window]
    rows = np.flatnonzero((years == year) & (at > model.WARMUP_BARS))
    since = model.FIRST_YEAR if length is None else year - length
    fit = np.flatnonzero((at > model.WARMUP_BARS) & (at < rows[0] - purge) & (side != 0) & (years >= since))
    return rows, model.fit(x, side, fit).predict_proba(x[rows])[:, 1]


def walk_forward(x, side, years, horizon):
    """As in run_selective_direction_v1, but no training outcome may reach into the forecast year."""
    _SHARED.update(x=x, side=side, years=years, purge=max(model.PURGE_BARS, horizon + 12))
    jobs = [(w, y) for y in reversed(run.YEARS) for w in model.WINDOWS]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
        done = dict(zip(jobs, pool.map(_forecast, jobs)))
    return {y: (done["five_years", y][0], np.mean([done[w, y][1] for w in model.WINDOWS], axis=0)) for y in run.YEARS}


def first_reach(bars, horizon, size):
    """side +1, -1 or 0 within `horizon` later bars, and whether that many bars exist."""
    c, h, low = (bars[k].to_numpy(float) for k in ("close", "high", "low"))
    n, reach = len(c), size * model.h1_atr(bars)
    top, floor = c + reach, c - reach
    side, open_ = np.zeros(n, np.int8), np.isfinite(reach)
    resolved = open_ & (np.arange(n) < n - horizon)
    left = np.flatnonzero(resolved)
    for k in range(1, horizon + 1):
        up, down = h[left + k] >= top[left], low[left + k] <= floor[left]
        side[left[up & ~down]], side[left[down & ~up]] = 1, -1
        left = left[~(up | down)]
    return side, resolved


def calls(forecasts, side, resolved, least, ready=None):
    """Rows called at this confidence or above, with the limits set by the year before. Decided rows unless told."""
    ready = side != 0 if ready is None else ready
    rows, up = [], []
    for y in list(run.YEARS)[1:]:
        before_rows, before = forecasts[y - 1]
        r, p = forecasts[y]
        pick = (model.tier(p, model.cutoffs(before[resolved[before_rows]])) >= least) & ready[r]
        rows.append(r[pick]), up.append(p[pick] > 0.5)
    return np.concatenate(rows), np.concatenate(up)


def chance(rows, up, side, years, base_rows):
    """Expected hit rate per row for calls drawn at random with the same yearly share of up calls."""
    out = np.empty(len(rows))
    for y in np.unique(years[rows]):
        base = np.mean(side[base_rows[years[base_rows] == y]] > 0)
        here = years[rows] == y
        share = up[here].mean()
        out[here] = share * base + (1 - share) * (1 - base)
    return out


def setups(rows, up, bars, reach, cost, horizon):
    """One position at a time. Returns start rows, result in R after spread, and the same setups always bought."""
    c, h, low = (bars[k].to_numpy(float) for k in ("close", "high", "low"))
    free, out = -1, []
    for i, buy in zip(rows, up):
        if i <= free:
            continue
        a, b = i + 1, i + 1 + horizon
        top, floor = h[a:b] >= c[i] + reach[i], low[a:b] <= c[i] - reach[i]
        hit = top | floor
        k = int(hit.argmax()) if hit.any() else horizon - 1
        drift = (c[i + 1 + k] - c[i]) / reach[i]
        long, short = (drift, -drift) if not hit[k] else (-1, -1) if top[k] and floor[k] else (1, -1) if top[k] else (-1, 1)
        fee = cost[i] / reach[i]
        out.append((i, (long if buy else short) - fee, long - fee, k + 1))
        free = i + 1 + k
    return np.array(out, float).reshape(-1, 4)


def setup_page(done, years, week):
    page = {}
    for label, (a, b) in SPANS.items():
        d = done[(years[done[:, 0].astype(int)] >= a) & (years[done[:, 0].astype(int)] <= b)]
        if len(d) < 2:
            page[label] = dict(count=len(d))
            continue
        _, block = np.unique(week[d[:, 0].astype(int)] // WEEKS, return_inverse=True)
        total, count = np.bincount(block, d[:, 1]), np.bincount(block)
        draw = np.random.default_rng(4).integers(0, len(count), (2000, len(count)))
        low, high = np.percentile(total[draw].sum(1) / count[draw].sum(1), [2.5, 97.5])
        page[label] = dict(count=len(d), won_percent=round(100 * float((d[:, 1] > 0).mean()), 1), mean_r=round(float(d[:, 1].mean()), 3),
                           mean_r_95=[round(float(low), 3), round(float(high), 3)], long_mean_r=round(float(d[:, 2].mean()), 3),
                           median_hours=round(float(np.median(d[:, 3])) / 12, 1))
    return page


def measure(forecasts, side, resolved, years, week):
    page, (base_rows, _) = {}, calls(forecasts, side, resolved, 0)
    for name, least in (("every_bar", 0), ("surest_10_percent", 1), ("surest_2_percent", 2)):
        rows, up = calls(forecasts, side, resolved, least)
        hit = up == (side[rows] > 0)
        gain = hit - chance(rows, up, side, years, base_rows)
        page[name] = {}
        for label, (a, b) in SPANS.items():
            m = (years[rows] >= a) & (years[rows] <= b)
            block = week[rows][m] // WEEKS
            _, block = np.unique(block, return_inverse=True)
            total, count = np.bincount(block, gain[m]), np.bincount(block)
            draw = np.random.default_rng(3).integers(0, len(count), (2000, len(count)))
            low, high = np.percentile(100 * total[draw].sum(1) / count[draw].sum(1), [2.5, 97.5])
            page[name][label] = dict(reached=int(m.sum()), hit_percent=round(100 * float(hit[m].mean()), 1),
                                     up_calls_percent=round(100 * float(up[m].mean()), 1),
                                     up_actual_percent=round(100 * float((side[rows][m] > 0).mean()), 1),
                                     skill=round(100 * float(gain[m].mean()), 2), blocks=len(count),
                                     skill_95=[round(float(low), 2), round(float(high), 2)])
    sure = page["surest_10_percent"]
    page["has_direction"] = bool(sure["all"]["skill_95"][0] > 0 and all(sure[k]["skill"] > 0 for k in SPANS))
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, saved, result = time.time(), run.load_tape(), {}, {}
    years = bars.time.dt.year.to_numpy()
    week = (model.clock(bars) // 10**9 // 86400 + 3) // 7
    x, cost, atr = model.features(bars).to_numpy(), spread(bars), model.h1_atr(bars)
    for name, (horizon, size) in HORIZONS.items():
        side, resolved = first_reach(bars, horizon, size)
        f = walk_forward(x, side, years, horizon)
        result[name] = dict(measure(f, side, resolved, years, week), decided_percent=round(100 * float((side[resolved] != 0).mean()), 1))
        result[name]["setups"] = {}
        for t, least in (("surest_10_percent", 1), ("surest_2_percent", 2)):
            rows, up = calls(f, side, resolved, least, resolved)
            result[name]["setups"][t] = setup_page(setups(rows, up, bars, size * atr, cost, horizon), years, week)
        saved.update({name: np.concatenate([f[y][1] for y in run.YEARS]), "rows": np.concatenate([f[y][0] for y in run.YEARS])})
        print(name, "decided", result[name]["decided_percent"], "has direction", result[name]["has_direction"], round(time.time() - began), flush=True)
        for t in ("every_bar", "surest_10_percent", "surest_2_percent"):
            for k, v in result[name][t].items():
                print(f"  {t:18}{k:24}", v, flush=True)
        for t, page in result[name]["setups"].items():
            for k, v in page.items():
                print(f"  SETUPS {t:18}{k:24}", v, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, source_sha256=run.sha(Path(__file__).read_bytes()), result=result, seconds=round(time.time() - began)),
        indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
