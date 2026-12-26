"""Can a model learn whether a tested level holds or breaks? Historical study only, no orders.

PLAN, fixed before any result was read. The user, 26 December 2026: "Test nivåene først".
- Tests of levels exactly as in level_tests_v1. Outcome from the close of the testing bar: which side is reached
  first, 0.75 H1 ATR within one hour or 1.5 within four hours. Onwards is a BREAK, back is a HOLD.
- DO LEVELS MATTER: share of breaks at real levels against the same count at SHAM levels moved aside, per kind,
  2010-2026H1. Description.
- LEVELS learns only from tests: the 61 fields and the level fields, all seen along the approach. PLAIN learns from
  the same tests with the 61 fields. TODAY is the stored 61-field forecast of LONGER_HORIZON_STUDY. MIX is the
  mean of TODAY and LEVELS. Trees as today, but at least 100 rows in a leaf since there are fewer rows. Yearly
  walk-forward from 2010, fits end one horizon before the forecast year, 2015 only sets limits.
- DIRECTION, 4 tests: LEVELS against TODAY and MIX against TODAY on the same tests, surest 10 percent, hit rate
  beyond chance. Helps when the 99.17 percent interval (0.05 / 6) over four-week blocks is above zero and the
  gain is positive in 2016-2021, 2022-2024 and 2025-2026H1.
- VALUE, 2 tests: the surest 10 percent of LEVELS, entry at the close at real bid or ask, following stop of 1.5
  (one hour) and 3 H1 ATR (four hours) as in ride_the_move_study_v1. Success: mean R above zero with the same
  interval, above zero in all three periods and better than random entries on the same side, month and hour.
- Financing, slippage and news are not included. Years looked at before, 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.audit import chart_setup_study_v1 as charts
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import ride_the_move_study_v1 as riding
from gx1.features import level_tests_v1 as levels
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

NAMES, SPANS, YEARS, TESTS = ("ONE_HOUR", "FOUR_HOURS"), horizons.SPANS, run.YEARS, 6
TREES = {**model.HGB, "min_samples_leaf": 100}
_SHARED = {}


def _forecast(job):
    from sklearn.ensemble import HistGradientBoostingClassifier

    name, variant, year = job
    x, row, years, (onwards, purge) = _SHARED["x"], _SHARED["row"], _SHARED["years"], _SHARED[name]
    x = x[:, : _SHARED["known"]] if variant == "PLAIN" else x
    score = np.flatnonzero(years == year)
    fit = np.flatnonzero((row > model.WARMUP_BARS) & (row < row[score[0]] - purge) & (onwards != 0))
    return HistGradientBoostingClassifier(**TREES).fit(x[fit], onwards[fit] > 0).predict_proba(x[score])[:, 1]


def surest(p, years, resolved):
    """Tests among the surest tenth, limit from the year before."""
    out, sure = np.zeros(len(p), bool), np.abs(p - 0.5)
    for y in list(YEARS)[1:]:
        here = years == y
        out[here] = sure[here] > np.quantile(sure[(years == y - 1) & resolved], 0.9)
    return out


def judge(forecasts, side, resolved, years, block):
    """Hit rate and hit beyond chance per method and period, and paired differences against TODAY."""
    out, got, judged = {}, {}, years >= SPANS["all"][0]
    base = np.flatnonzero((side != 0) & judged)
    for v, p in forecasts.items():
        for level, pick in (("every_test", judged), ("surest_10_percent", surest(p, years, resolved))):
            rows = np.flatnonzero(pick & (side != 0))
            up = p[rows] > 0.5
            hit = up == (side[rows] > 0)
            got[level, v] = rows, hit, hit - horizons.chance(rows, up, side, years, base)
    for level in ("every_test", "surest_10_percent"):
        out[level] = {}
        for label, (a, b) in SPANS.items():
            inside = np.unique(block[(years >= a) & (years <= b)])
            pick, page, drawn = np.random.default_rng(9).integers(0, len(inside), (5000, len(inside))), {}, {}
            for v in forecasts:
                rows, hit, gain = got[level, v]
                m = (years[rows] >= a) & (years[rows] <= b)
                at = np.searchsorted(inside, block[rows[m]])
                total, count = np.bincount(at, gain[m], len(inside)), np.bincount(at, minlength=len(inside))
                drawn[v] = 100 * total[pick].sum(1) / np.maximum(count[pick].sum(1), 1)
                page[v] = dict(count=int(m.sum()), hit_percent=round(100 * float(hit[m].mean()), 1), skill=round(100 * float(gain[m].mean()), 2))
            for v in ("LEVELS", "MIX", "PLAIN"):
                tail = 50 * 0.05 / TESTS
                page[f"{v}_minus_TODAY"] = dict(skill=round(page[v]["skill"] - page["TODAY"]["skill"], 2),
                                                skill_9917=[round(float(q), 2) for q in np.percentile(drawn[v] - drawn["TODAY"], [tail, 100 - tail])])
            out[level][label] = page
    sure = out["surest_10_percent"]
    out["helps"] = {v: bool(sure["all"][f"{v}_minus_TODAY"]["skill_9917"][0] > 0 and all(sure[s][f"{v}_minus_TODAY"]["skill"] > 0 for s in SPANS))
                    for v in ("LEVELS", "MIX")}
    return out


def break_share(events, side, block):
    """Percent breaks among decided tests, per kind, with four-week-block intervals."""
    row, out = events.row.to_numpy(int), {}
    onwards = side[row] * events.way.to_numpy()
    for k in ("ANY", *levels.KINDS):
        m = (onwards != 0) & (True if k == "ANY" else events[f"is_{k}"].to_numpy() > 0)
        if m.sum() > 1:
            out[k] = dict(count=int(m.sum()), break_percent=round(100 * float((onwards[m] > 0).mean()), 1),
                          break_95=[round(100 * v, 1) for v in charts.interval((onwards[m] > 0).astype(float), block[row[m]], 0.05)])
    return out


def _found(sham):
    return levels.find(_SHARED["bars"], sham)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of LONGER_HORIZON_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, fork = time.time(), run.load_tape(), multiprocessing.get_context("fork")
    _SHARED["bars"] = bars
    with fork.Pool(2) as p:
        real, sham = p.map(_found, (False, True))
    all_years, now, atr = bars.time.dt.year.to_numpy(), model.clock(bars) + model.BAR_NS, model.h1_atr(bars)
    all_block = ((now // 10**9 // 86400 + 3) // 7) // 4
    print("tests", len(real), "sham", len(sham), round(time.time() - began), flush=True)
    row, way = real.row.to_numpy(int), real.way.to_numpy(int)
    years, block = all_years[row], all_block[row]
    x, known = levels.fields(bars, model.features(bars), real)
    _SHARED.update(x=x.to_numpy(), row=row, years=years, known=known)
    outcome = {}
    for name in NAMES:
        horizon, size = horizons.HORIZONS[name]
        side, resolved = horizons.first_reach(bars, horizon, size)
        outcome[name] = side, resolved
        _SHARED[name] = side[row] * way, max(model.PURGE_BARS, horizon + 12)
    jobs = [(n, v, y) for y in reversed(YEARS) for n in NAMES for v in ("LEVELS", "PLAIN")]
    with ProcessPoolExecutor(7, mp_context=fork) as pool:
        done = dict(zip(jobs, pool.map(_forecast, jobs)))
    print("columns", x.shape[1], "fits", len(jobs), round(time.time() - began), flush=True)
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        stored_rows, stored = z["rows"], {k: z[k] for k in NAMES}
    result, saved = {}, dict(row=row, way=way)
    cell = pd.factorize(pd.Series(all_years * 10000 + bars.time.dt.month.to_numpy() * 100 + (now // (3600 * 10**9)) % 24))[0]
    order = np.argsort(cell, kind="stable")
    riding._SHARED.update(q=charts.quotes(bars), atr=atr, cell=cell, pool=np.split(order, np.flatnonzero(np.diff(cell[order])) + 1))
    for name in NAMES:
        side, resolved = outcome[name]
        f = {}
        for v in ("LEVELS", "PLAIN"):
            onwards = np.full(len(row), 0.5)
            for y in YEARS:
                onwards[years == y] = done[name, v, y]
            f[v] = np.where(way > 0, onwards, 1 - onwards)  # chance of up
        whole = np.full(len(bars), np.nan)
        whole[stored_rows] = stored[name]
        f["TODAY"] = np.where(years >= YEARS[0], whole[row], 0.5)
        model.need(np.isfinite(f["TODAY"]).all(), "STORED_FORECASTS")
        f["MIX"] = (f["TODAY"] + f["LEVELS"]) / 2
        result[name] = dict(real_levels=break_share(real, side, all_block), sham_levels=break_share(sham, side, all_block),
                            **judge(f, side[row], resolved[row], years, block))
        for k in ("real_levels", "sham_levels"):
            print(name, k, result[name][k], flush=True)
        for level in ("every_test", "surest_10_percent"):
            for label, page in result[name][level].items():
                print(f"{name:11}{level:18}{label:24}", page, flush=True)
        saved.update({f"{name}|{v}": p for v, p in f.items()})
        pick = surest(f["LEVELS"], years, resolved[row])
        riding._SHARED[name] = row[pick], np.where(f["LEVELS"][pick] > 0.5, 1, -1)
        print(name, "helps", result[name]["helps"], round(time.time() - began), flush=True)
    with fork.Pool(2) as p:
        trades = dict(zip(NAMES, p.map(riding.one_test, [(n, 2.0) for n in NAMES])))
    for name, d in trades.items():
        r = riding.page(d, all_years, all_block)
        r["all"]["mean_r_9917"] = charts.interval(d[:, 2], all_block[d[:, 0].astype(int)], 0.05 / TESTS)
        r["success"] = bool(r["all"]["mean_r_9917"][0] > 0 and all(r[k]["mean_r"] > 0 for k in SPANS) and r["all"]["mean_r"] > r["all"]["random_r"])
        result[name]["value"] = r
        saved[f"{name}|TRADES"] = d
        for k, v in r.items():
            print(f"{name:11}value {k:24}", v, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    real.to_parquet(a.out / "TESTS.parquet")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, rules=levels.__doc__, tests=len(real), sham=len(sham), columns=list(x.columns), result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, levels.__file__, riding.__file__, charts.__file__, horizons.__file__))}),
        indent=1) + "\n").encode())
    print("seconds", round(time.time() - began))


if __name__ == "__main__":
    main()
