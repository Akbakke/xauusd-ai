"""Can trees pick a few gold setups that are worth more than the spread? Historical study only, no orders.

PLAN, fixed before any score was read:
- longer_horizon_study_v1 showed direction in the surest calls, but most of them went nowhere and the spread
  took the rest. Here the trees learn the result itself: R after real bid and ask, one regression for buying
  and one for selling. 1 R is the distance to either limit.
- FOUR_HOURS 48 bars and 1.5 H1 ATR, ONE_DAY 276 bars and 3.6. Buy at ask, leave at bid, and the reverse.
  Both limits in one bar is a loss. After the horizon the position is closed at the market.
- The 61 fields plus the spread in R at the start. Tree sizes as in run_selective_direction_v1, every third
  row since outcomes overlap, two training windows, fits end one horizon before the forecast year.
- A setup is the better side when its forecast value is among the highest 10 (or 2) percent, limit set by the
  year before. One position at a time.
- Success for a horizon, highest 10 percent: mean R above zero with a 97.5 percent interval (two horizons are
  tried), above zero in 2016-2021, 2022-2024 and 2025-2026H1, and better than always buying the same setups.
- Financing, slippage and news are not included. These years are reused, 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

NAMES = ("FOUR_HOURS", "ONE_DAY")
QUOTES = ("bid_close", "ask_close", "bid_high", "bid_low", "ask_high", "ask_low")
TIERS = {"highest_10_percent": 0.90, "highest_2_percent": 0.98}
THIN, WORKERS, WEEKS = 3, 7, 4
_SHARED = {}


def quotes(bars):
    parts = [pd.read_parquet(run.TAPE / f"year={y}/part-000.parquet", columns=["time", *QUOTES]) for y in range(model.FIRST_YEAR, 2027)]
    d = pd.concat(parts, ignore_index=True)
    model.need(d.time.equals(bars.time), "QUOTE_ROWS")
    return {k: d[k].to_numpy(float) for k in QUOTES}


def results(q, reach, horizon, buy):
    """R after spread and bars held for a position opened at every row. NaN without a full horizon ahead."""
    n = len(reach)
    enter, leave = (q["ask_close"], q["bid_close"]) if buy else (q["bid_close"], q["ask_close"])
    high, low = (q["bid_high"], q["bid_low"]) if buy else (q["ask_high"], q["ask_low"])
    good, bad = (enter + reach, enter - reach) if buy else (enter - reach, enter + reach)
    value, held = np.full(n, np.nan), np.full(n, horizon)
    start = np.flatnonzero(np.isfinite(reach) & (np.arange(n) < n - horizon))
    left = start
    for k in range(1, horizon + 1):
        h, w = high[left + k], low[left + k]
        lost = w <= bad[left] if buy else h >= bad[left]
        won = (h >= good[left] if buy else w <= good[left]) & ~lost
        value[left[won]], value[left[lost]] = 1.0, -1.0
        done = won | lost
        held[left[done]] = k
        left = left[~done]
    value[left] = (leave[left + horizon] - enter[left]) / reach[left] * (1 if buy else -1)
    return value, held


def _forecast(job):
    from sklearn.ensemble import HistGradientBoostingRegressor

    buy, window, year = job
    x, y, years, purge = _SHARED["x"], _SHARED["value"][buy], _SHARED["years"], _SHARED["purge"]
    at, length = np.arange(len(years)), model.WINDOWS[window]
    rows = np.flatnonzero((years == year) & (at > model.WARMUP_BARS))
    since = model.FIRST_YEAR if length is None else year - length
    fit = np.flatnonzero((at > model.WARMUP_BARS) & (at < rows[0] - purge) & np.isfinite(y) & (years >= since))[::THIN]
    return HistGradientBoostingRegressor(**model.HGB).fit(x[fit], y[fit]).predict(x[rows])


def walk_forward(x, values, years, horizon):
    """{year: (rows, forecast value of selling, forecast value of buying)}"""
    _SHARED.update(x=x, value=values, years=years, purge=max(model.PURGE_BARS, horizon + 12))
    jobs = [(b, w, y) for y in reversed(run.YEARS) for w in model.WINDOWS for b in (0, 1)]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
        done = dict(zip(jobs, pool.map(_forecast, jobs)))
    at = np.arange(len(years))
    return {y: (np.flatnonzero((years == y) & (at > model.WARMUP_BARS)),
                *(np.mean([done[b, w, y] for w in model.WINDOWS], axis=0) for b in (0, 1))) for y in run.YEARS}


def pick(forecasts, values, held, share):
    """One position at a time: start row, R, R if bought, bars held, bought."""
    out, free = [], -1
    for y in list(run.YEARS)[1:]:
        limit = np.quantile(np.maximum(*forecasts[y - 1][1:]), share)
        rows, sell, buy = forecasts[y]
        for j in np.flatnonzero((np.maximum(sell, buy) > limit) & np.isfinite(values[0][rows]) & np.isfinite(values[1][rows])):
            i, side = rows[j], int(buy[j] >= sell[j])
            if i > free:
                out.append((i, values[side][i], values[1][i], held[side][i], side))
                free = i + held[side][i]
    return np.array(out, float).reshape(-1, 5)


def page(done, years, week):
    out, at = {}, done[:, 0].astype(int)
    for label, (a, b) in horizons.SPANS.items():
        m = (years[at] >= a) & (years[at] <= b)
        d = done[m]
        if len(d) < 2:
            out[label] = dict(count=len(d), mean_r=0.0, long_mean_r=0.0, mean_r_975=[-1.0, 1.0])
            continue
        _, block = np.unique(week[at[m]] // WEEKS, return_inverse=True)
        total, count = np.bincount(block, d[:, 1]), np.bincount(block)
        draw = np.random.default_rng(5).integers(0, len(count), (4000, len(count)))
        low, high = np.percentile(total[draw].sum(1) / count[draw].sum(1), [1.25, 98.75])
        out[label] = dict(count=len(d), won_percent=round(100 * float((d[:, 1] > 0).mean()), 1), mean_r=round(float(d[:, 1].mean()), 3),
                          mean_r_975=[round(float(low), 3), round(float(high), 3)], long_mean_r=round(float(d[:, 2].mean()), 3),
                          bought_percent=round(100 * float(d[:, 4].mean()), 1), median_hours=round(float(np.median(d[:, 3])) / 12, 1))
    return out


def verdict(p):
    checks = dict(above_zero_with_interval=p["all"]["mean_r_975"][0] > 0, every_period_above_zero=all(p[k]["mean_r"] > 0 for k in horizons.SPANS),
                  better_than_always_buying=p["all"]["mean_r"] > p["all"]["long_mean_r"])
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(checks, success=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, saved, result = time.time(), run.load_tape(), {}, {}
    years, q, atr = bars.time.dt.year.to_numpy(), quotes(bars), model.h1_atr(bars)
    week = (model.clock(bars) // 10**9 // 86400 + 3) // 7
    fields = model.features(bars).to_numpy()
    for name in NAMES:
        horizon, size = horizons.HORIZONS[name]
        reach = size * atr
        both = [results(q, reach, horizon, bool(b)) for b in (0, 1)]
        values, held = [v for v, _ in both], [h for _, h in both]
        cost = ((q["ask_close"] - q["bid_close"]) / reach).astype(np.float32)
        f = walk_forward(np.c_[fields, cost], values, years, horizon)
        saved.update({f"{name}|{y}|{k}": v for y, row in f.items() for k, v in zip(("rows", "sell", "buy"), row)})
        result[name] = {t: page(pick(f, values, held, share), years, week) for t, share in TIERS.items()}
        result[name]["verdict"] = verdict(result[name]["highest_10_percent"])
        print(name, result[name]["verdict"], round(time.time() - began), flush=True)
        for t in TIERS:
            for k, v in result[name][t].items():
                print(f"  {t:20}{k:24}", v, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, source_sha256=run.sha(Path(__file__).read_bytes()), result=result, seconds=round(time.time() - began)),
        indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
