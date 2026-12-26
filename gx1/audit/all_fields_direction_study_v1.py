"""Do all stored indicators on five timeframes call the direction better than the 61 fields? No trading.

PLAN, fixed before any score was read:
- The user's order of 26 December 2026: get the direction right first, a bot that trades on it comes later.
- Question as in longer_horizon_study_v1: which side of the close is reached first, within one hour, four
  hours and one day. Same tree settings, one decision each 15 minutes, all earlier stored rows as history,
  fits end one horizon before the forecast year. 2017 only sets the limits, 2018-2024 are judged.
- BASE: the 61 fields. ALL: the same plus every column of lean_direction_inputs_v1, a tenth of the columns
  drawn at each split. Both learn from the same rows, from December 2014.
- TODAY: the stored forecasts of LONGER_HORIZON_STUDY_20261226_001, 61 fields on every bar since 2010.
  MIX: the plain mean of TODAY and ALL.
- SKILL is the hit rate minus what the same share of up calls hits by chance in the same year. Judged in the
  surest 10 percent of decided rows, limits from the year before. Four-week blocks, same draws for both.
- The fields help on a horizon when ALL beats BASE, or MIX beats TODAY, with a 99.2 percent interval above
  zero (0.05 / 6 tests), and is better in both 2018-2021 and 2022-2024.
- TRAIN years only, looked at before. No TEST, DEV or orders.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from gx1.audit import all_fields_value_study_v1 as fields
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.features import lean_direction_inputs_v1 as lean
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

NAMES, YEARS, SPANS = ("ONE_HOUR", "FOUR_HOURS", "ONE_DAY"), fields.YEARS, fields.SPANS
PAIRS = {"ALL": "BASE", "MIX": "TODAY"}
LEVELS = {"every_decided_row": 0, "surest_10_percent": 1, "surest_2_percent": 2}
WORKERS, TESTS = 3, 6
_SHARED = {}


def _forecast(job):
    from sklearn.ensemble import HistGradientBoostingClassifier

    variant, year = job
    x, side, years, row = (_SHARED[k] for k in ("x", "side", "years", "row"))
    columns = _SHARED["base"] if variant == "BASE" else x.shape[1]
    score = np.flatnonzero(years == year)
    fit = np.flatnonzero((row < row[score[0]] - _SHARED["purge"]) & (side != 0))
    wide = np.empty((len(fit), columns))
    for a in range(0, len(fit), 4096):
        wide[a : a + 4096] = x[fit[a : a + 4096], :columns]
    more = {} if variant == "BASE" else dict(max_features=0.1)
    return HistGradientBoostingClassifier(**model.HGB, **more).fit(wide, side[fit] > 0).predict_proba(x[score, :columns])[:, 1]


def calls(p, side, resolved, years, least):
    """Decided rows called at this confidence or above, up or not, hit, and hit minus chance."""
    rows = []
    for y in list(YEARS)[1:]:
        limits = model.cutoffs(p[(years == y - 1) & resolved])
        at = np.flatnonzero((years == y) & (side != 0))
        rows.append(at[model.tier(p[at], limits) >= least])
    rows = np.concatenate(rows)
    up = p[rows] > 0.5
    hit = up == (side[rows] > 0)
    return rows, up, hit, hit - horizons.chance(rows, up, side, years, np.flatnonzero(side != 0))


def compare(forecasts, side, resolved, years, block):
    out = {}
    for level, least in LEVELS.items():
        got = {v: calls(p, side, resolved, years, least) for v, p in forecasts.items()}
        out[level] = {}
        for label, (a, b) in SPANS.items():
            inside = np.unique(block[(years >= a) & (years <= b)])
            pick = np.random.default_rng(9).integers(0, len(inside), (10000, len(inside)))
            page, drawn = {}, {}
            for v, (rows, up, hit, gain) in got.items():
                m = (years[rows] >= a) & (years[rows] <= b)
                at = np.searchsorted(inside, block[rows[m]])
                total, count = np.bincount(at, gain[m], len(inside)), np.bincount(at, minlength=len(inside))
                drawn[v] = 100 * total[pick].sum(1) / np.maximum(count[pick].sum(1), 1)
                page[v] = dict(count=int(m.sum()), hit_percent=round(100 * float(hit[m].mean()), 1), skill=round(100 * float(gain[m].mean()), 2),
                               skill_95=[round(float(q), 2) for q in np.percentile(drawn[v], [2.5, 97.5])], up_calls_percent=round(100 * float(up[m].mean()), 1))
            for v, w in PAIRS.items():
                tail = 50 * 0.05 / TESTS
                page[f"{v}_minus_{w}"] = dict(skill=round(page[v]["skill"] - page[w]["skill"], 2),
                                              skill_992=[round(float(q), 2) for q in np.percentile(drawn[v] - drawn[w], [tail, 100 - tail])])
            out[level][label] = page
    sure = out["surest_10_percent"]
    out["fields_help"] = {k: bool(sure["all"][k]["skill_992"][0] > 0 and all(sure[s][k]["skill"] > 0 for s in SPANS))
                          for k in (f"{v}_minus_{w}" for v, w in PAIRS.items())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--today", type=Path, required=True, help="folder of LONGER_HORIZON_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, fork = time.time(), run.load_tape(), multiprocessing.get_context("fork")
    clock = model.clock(bars) + model.BAR_NS
    with np.load(fields.STORE) as z:
        now = z["bar_start_ns"][z["retained_source_rows"]] + model.BAR_NS
    keep = np.arange(0, len(now), fields.THIN)
    now = now[keep]
    row = np.searchsorted(clock, now)
    model.need((clock[row] == now).all(), "SAME_CLOCK")
    fields._SHARED.update(now=now, keep=keep)
    with fork.Pool(3) as p:
        parts = p.map(fields.stored, [*fields.SECONDS, "signal"], chunksize=1)
    first = model.features(bars).to_numpy()[row]
    x = np.concatenate([first, *parts], 1).astype(np.float32)
    del parts
    years, block = bars.time.dt.year.to_numpy()[row], ((now // 10**9 // 86400 + 3) // 7) // fields.WEEKS
    judged = (years >= YEARS[0]) & (years <= YEARS[-1])
    _SHARED.update(x=x, years=years, row=row, base=first.shape[1])
    print("columns", first.shape[1], x.shape, round(time.time() - began), flush=True)
    with np.load(a.today / "FORECASTS.npz") as z:
        today_rows, today = z["rows"], {k: z[k] for k in NAMES}
    result, saved = {}, dict(row=row)
    for name in NAMES:
        horizon, size = horizons.HORIZONS[name]
        side, resolved = (v[row] for v in horizons.first_reach(bars, horizon, size))
        _SHARED.update(side=side, purge=max(model.PURGE_BARS, horizon + 12))
        jobs = [(v, y) for y in reversed(YEARS) for v in ("ALL", "BASE")]
        with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
            done = dict(zip(jobs, pool.map(_forecast, jobs)))
        f = {v: np.full(len(row), np.nan) for v in ("BASE", "ALL")}
        for (v, y), p in done.items():
            f[v][years == y] = p
        whole = np.full(len(bars), np.nan)
        whole[today_rows] = today[name]
        f["TODAY"] = whole[row]
        f["MIX"] = (f["TODAY"] + f["ALL"]) / 2
        model.need(all(np.isfinite(p[judged]).all() for p in f.values()), "FORECAST_ROWS")
        result[name] = compare(f, side, resolved, years, block)
        saved.update({f"{name}|{v}": p for v, p in f.items()})
        for level in LEVELS:
            for label, page in result[name][level].items():
                for k, v in page.items():
                    print(f"{name:11}{level:18}{label:10}{k:17}", v, flush=True)
        print(name, "fields help", result[name]["fields_help"], round(time.time() - began), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, columns=dict(BASE=first.shape[1], ALL=x.shape[1]), result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, fields.__file__, horizons.__file__, lean.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
