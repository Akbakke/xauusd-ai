"""Do all stored indicators on five timeframes find better setups than the 61 fields? Historical study only.

PLAN, fixed before any score was read:
- Question from the user, 26 December 2026: more than 250 indicators on each of M5, M15, H1, H4 and D1 are
  already in the project. They had been tried on direction, never on the value after spread over longer time.
- Target, quotes, limits and holding rules as in setup_value_study_v1: FOUR_HOURS and ONE_DAY, R after real
  bid and ask, one regression for buying and one for selling, one position at a time.
- BASE: the 61 fields and the spread. ALL: the same plus every column of lean_direction_inputs_v1, which are
  the stored indicators without exact copies. ALL draws a tenth of the columns at each split, the usual
  setting for many weak columns, and otherwise has the same tree sizes. A third variant without that draw
  was left out to save time, before any score was read.
- The stored rows cover 2015-2024. One decision each 15 minutes, all earlier rows as history, fits end one
  horizon before the forecast year. 2017 only sets the limits, 2018-2024 are judged.
- Success for a horizon, highest 10 percent: ALL has mean R above zero with a 97.5 percent interval, above
  zero in 2018-2021 and 2022-2024, and is better than BASE and than always buying the same setups.
- Financing, slippage and news are not included. TRAIN years only, looked at before. No TEST or DEV.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import setup_value_study_v1 as value
from gx1.features import lean_direction_inputs_v1 as lean
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

STORE = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_PASSAGE_POST_HIT_DECADE_20261221_001/FEATURE_INPUTS.npz")
SECONDS = {"M5": 300, "M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
YEARS = range(2017, 2025)
SPANS = {"all": (2018, 2024), "2018-2021": (2018, 2021), "2022-2024": (2022, 2024)}
VARIANTS = {"BASE": None, "ALL": 0.1}
THIN, WORKERS, WEEKS = 3, 3, 4
_SHARED = {}


def stored(part):
    """Newest closed row of one timeframe at each decision, already in lean form."""
    now, keep = _SHARED["now"], _SHARED["keep"]
    with np.load(STORE) as z:
        if part == "signal":
            return lean.signal_extra(z["signal"][keep])
        known = z[f"tf_{part}_ts_int64"] + SECONDS[part] * 10**9
        at = np.searchsorted(known, now, side="right") - 1
        model.need(at.min() >= 0 and (now - known[at]).max() <= 5 * 86400 * 10**9, "STORED_ROW_AGE")
        return lean.lean(part, z[f"tf_{part}_feats_np"][at])


def _forecast(job):
    from sklearn.ensemble import HistGradientBoostingRegressor

    variant, buy, year = job
    x, y, years, row = (_SHARED[k] for k in ("x", "value", "years", "row"))
    y, columns = y[buy], _SHARED["base"] if variant == "BASE" else x.shape[1]
    score = np.flatnonzero(years == year)
    fit = np.flatnonzero((row < row[score[0]] - _SHARED["purge"]) & np.isfinite(y))
    wide = np.empty((len(fit), columns))  # the trees want float64: fill it once instead of holding two copies
    for a in range(0, len(fit), 4096):
        wide[a : a + 4096] = x[fit[a : a + 4096], :columns]
    more = {} if variant == "BASE" else dict(max_features=VARIANTS[variant])
    return HistGradientBoostingRegressor(**model.HGB, **more).fit(wide, y[fit]).predict(x[score, :columns])


def pick(forecasts, years, row, values, held, share):
    """One position at a time: place, R, R if bought, bars held, bought. Limits come from the year before."""
    out, free = [], -1
    for y in list(YEARS)[1:]:
        limit, at = np.quantile(np.maximum(*forecasts[y - 1]), share), np.flatnonzero(years == y)
        sell, buy = forecasts[y]
        for j in np.flatnonzero(np.maximum(sell, buy) > limit):
            i, side = at[j], int(buy[j] >= sell[j])
            if row[i] > free and np.isfinite(values[side][i]):
                out.append((i, values[side][i], values[1][i], held[side][i], side))
                free = row[i] + held[side][i]
    return np.array(out, float).reshape(-1, 5)


def draws(d, block, size, seed=8):
    """Block totals and counts for the same 4000 draws of blocks, so two methods can be compared."""
    at = block[d[:, 0].astype(int)]
    total, count = np.bincount(at, d[:, 1], size), np.bincount(at, minlength=size)
    pick_ = np.random.default_rng(seed).integers(0, size, (4000, size))
    return total[pick_].sum(1) / np.maximum(count[pick_].sum(1), 1)


def page(d, base, years, block):
    out = {}
    for label, (a, b) in SPANS.items():
        inside = (years >= a) & (years <= b)
        _, local = np.unique(block[inside], return_inverse=True)
        place = np.full(len(years), -1)
        place[inside] = local
        x, w = (v[inside[v[:, 0].astype(int)]] for v in (d, base))
        if min(len(x), len(w)) < 2:
            out[label] = dict(count=len(x), mean_r=0.0, long_mean_r=0.0, mean_r_975=[-1.0, 1.0], minus_base=0.0)
            continue
        one, two = draws(x, place, local.max() + 1), draws(w, place, local.max() + 1)
        out[label] = dict(count=len(x), won_percent=round(100 * float((x[:, 1] > 0).mean()), 1), mean_r=round(float(x[:, 1].mean()), 3),
                          mean_r_975=[round(float(v), 3) for v in np.percentile(one, [1.25, 98.75])], long_mean_r=round(float(x[:, 2].mean()), 3),
                          minus_base=round(float(x[:, 1].mean() - w[:, 1].mean()), 3),
                          minus_base_95=[round(float(v), 3) for v in np.percentile(one - two, [2.5, 97.5])],
                          bought_percent=round(100 * float(x[:, 4].mean()), 1), median_hours=round(float(np.median(x[:, 3])) / 12, 1))
    return out


def verdict(p):
    checks = dict(above_zero_with_interval=p["all"]["mean_r_975"][0] > 0, every_period_above_zero=all(p[k]["mean_r"] > 0 for k in SPANS),
                  better_than_base=p["all"]["minus_base"] > 0, better_than_always_buying=p["all"]["mean_r"] > p["all"]["long_mean_r"])
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(checks, success=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, fork = time.time(), run.load_tape(), multiprocessing.get_context("fork")
    clock = model.clock(bars) + model.BAR_NS
    with np.load(STORE) as z:
        now = z["bar_start_ns"][z["retained_source_rows"]] + model.BAR_NS
    keep = np.arange(0, len(now), THIN)
    now = now[keep]
    row = np.searchsorted(clock, now)
    model.need((clock[row] == now).all(), "SAME_CLOCK")
    _SHARED.update(now=now, keep=keep)
    with fork.Pool(3) as p:
        parts = p.map(stored, [*SECONDS, "signal"], chunksize=1)
    q, atr = value.quotes(bars), model.h1_atr(bars)
    first = np.c_[model.features(bars).to_numpy()[row], np.zeros(len(row), np.float32)]
    x = np.concatenate([first, *parts], 1).astype(np.float32)
    del parts
    years, block = bars.time.dt.year.to_numpy()[row], ((now // 10**9 // 86400 + 3) // 7) // WEEKS
    _SHARED.update(x=x, years=years, row=row, base=first.shape[1])
    print("columns", first.shape[1], x.shape, round(time.time() - began), flush=True)
    result, saved = {}, dict(row=row)
    for name in value.NAMES:
        horizon, size = horizons.HORIZONS[name]
        reach = size * atr
        x[:, first.shape[1] - 1] = ((q["ask_close"] - q["bid_close"]) / reach)[row]
        both = [value.results(q, reach, horizon, bool(b)) for b in (0, 1)]
        values, held = [v[row] for v, _ in both], [h[row] for _, h in both]
        _SHARED.update(value=values, purge=max(model.PURGE_BARS, horizon + 12))
        jobs = [(v, b, y) for y in reversed(YEARS) for v in ("ALL", "BASE") for b in (0, 1)]
        with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
            done = dict(zip(jobs, pool.map(_forecast, jobs)))
        result[name] = {}
        picked = {(v, t): pick({y: (done[v, 0, y], done[v, 1, y]) for y in YEARS}, years, row, values, held, share)
                  for v in VARIANTS for t, share in value.TIERS.items()}
        for v in VARIANTS:
            result[name][v] = {t: page(picked[v, t], picked["BASE", t], years, block) for t in value.TIERS}
            saved.update({f"{name}|{v}|{side}": np.concatenate([done[v, b, y] for y in YEARS]) for b, side in ((0, "sell"), (1, "buy"))})
            for t in value.TIERS:
                for k, r in result[name][v][t].items():
                    print(f"{name:11}{v:10}{t:20}{k:10}", r, flush=True)
        result[name]["verdict"] = verdict(result[name]["ALL"]["highest_10_percent"])
        print(name, result[name]["verdict"], round(time.time() - began), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, columns=dict(BASE=first.shape[1], ALL=x.shape[1]), result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, value.__file__, lean.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
