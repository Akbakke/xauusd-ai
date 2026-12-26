"""Does it help to teach the trees that up and down are the same thing seen in a mirror? No trading rules.

PLAN, fixed before any score was read. level_test_study_v1 found that the mean of today's model and a second one
called four hours better on level tests, and that the level fields were not the reason. The second model saw every
row along the approach, so what it learned about up also taught it about down.
- MIRROR: the 61 fields, tree settings, windows, years and purge of longer_horizon_study_v1, but every training row
  is given twice, as it is and turned upside down with the opposite answer. The forecast is the mean of the
  chance of up and one minus the chance of up on the turned row, so a rising market cannot tilt it.
- TODAY is the stored forecast of LONGER_HORIZON_STUDY_20261226_001. MIX is the mean of the two.
- One and four hours, every M5 bar, 2016-2026H1, surest 10 percent, limits from the year before. SKILL is hit
  rate minus chance with the same share of up calls.
- Four tests: MIRROR and MIX against TODAY. Helps when the 98.75 percent interval over four-week blocks is above
  zero and the gain is positive in 2016-2021, 2022-2024 and 2025-2026H1.
- The idea came from years already used, so a success is still unconfirmed. 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from gx1.audit import level_test_study_v1 as tested
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.features import level_tests_v1 as levels
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

NAMES, SPANS, YEARS, TESTS = ("ONE_HOUR", "FOUR_HOURS"), horizons.SPANS, run.YEARS, 4
WORKERS = 6
_SHARED = {}


def _forecast(job):
    from sklearn.ensemble import HistGradientBoostingClassifier

    name, window, year = job
    x, z, years = (_SHARED[k] for k in ("x", "turned", "years"))
    side, purge = _SHARED[name]
    at, length = np.arange(len(years)), model.WINDOWS[window]
    rows = np.flatnonzero((years == year) & (at > model.WARMUP_BARS))
    since = model.FIRST_YEAR if length is None else year - length
    fit = np.flatnonzero((at > model.WARMUP_BARS) & (at < rows[0] - purge) & (side != 0) & (years >= since))
    up = side[fit] > 0
    trees = HistGradientBoostingClassifier(**model.HGB).fit(np.concatenate([x[fit], z[fit]]), np.r_[up, ~up])
    return (trees.predict_proba(x[rows])[:, 1] + 1 - trees.predict_proba(z[rows])[:, 1]) / 2


def judge(forecasts, side, resolved, years, block):
    base, out, got = np.flatnonzero(side != 0), {}, {}
    for v, p in forecasts.items():
        for level, pick in (("every_bar", np.ones(len(p), bool)), ("surest_10_percent", tested.surest(p, years, resolved))):
            rows = np.flatnonzero(pick & (side != 0) & (years >= SPANS["all"][0]))
            up = p[rows] > 0.5
            hit = up == (side[rows] > 0)
            got[level, v] = rows, up, hit, hit - horizons.chance(rows, up, side, years, base)
    for level in ("every_bar", "surest_10_percent"):
        out[level] = {}
        for label, (a, b) in SPANS.items():
            inside = np.unique(block[(years >= a) & (years <= b)])
            pick, page, drawn = np.random.default_rng(9).integers(0, len(inside), (5000, len(inside))), {}, {}
            for v in forecasts:
                rows, up, hit, gain = got[level, v]
                m = (years[rows] >= a) & (years[rows] <= b)
                at = np.searchsorted(inside, block[rows[m]])
                total, count = np.bincount(at, gain[m], len(inside)), np.bincount(at, minlength=len(inside))
                drawn[v] = 100 * total[pick].sum(1) / np.maximum(count[pick].sum(1), 1)
                page[v] = dict(count=int(m.sum()), hit_percent=round(100 * float(hit[m].mean()), 1), skill=round(100 * float(gain[m].mean()), 2),
                               up_calls_percent=round(100 * float(up[m].mean()), 1))
            for v in ("MIRROR", "MIX"):
                tail = 50 * 0.05 / TESTS
                page[f"{v}_minus_TODAY"] = dict(skill=round(page[v]["skill"] - page["TODAY"]["skill"], 2),
                                                skill_9875=[round(float(q), 2) for q in np.percentile(drawn[v] - drawn["TODAY"], [tail, 100 - tail])])
            out[level][label] = page
    sure = out["surest_10_percent"]
    out["helps"] = {v: bool(sure["all"][f"{v}_minus_TODAY"]["skill_9875"][0] > 0 and all(sure[s][f"{v}_minus_TODAY"]["skill"] > 0 for s in SPANS))
                    for v in ("MIRROR", "MIX")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of LONGER_HORIZON_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, fork = time.time(), run.load_tape(), multiprocessing.get_context("fork")
    base, years = model.features(bars), bars.time.dt.year.to_numpy()
    block = ((model.clock(bars) // 10**9 // 86400 + 3) // 7) // 4
    _SHARED.update(x=base.to_numpy(), turned=levels.turned(base, np.full(len(base), -1)).to_numpy(np.float32), years=years)
    truth = {}
    for name in NAMES:
        horizon, size = horizons.HORIZONS[name]
        truth[name] = horizons.first_reach(bars, horizon, size)
        _SHARED[name] = truth[name][0], max(model.PURGE_BARS, horizon + 12)
    jobs = [(n, w, y) for y in reversed(YEARS) for w in ("all_since_2010", "five_years") for n in NAMES]
    with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
        done = dict(zip(jobs, pool.map(_forecast, jobs)))
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        rows, stored = z["rows"], {k: z[k] for k in NAMES}
    result, saved = {}, dict(rows=rows)
    for name in NAMES:
        side, resolved = truth[name]
        mirror = np.concatenate([np.mean([done[name, w, y] for w in model.WINDOWS], axis=0) for y in YEARS])
        f = dict(TODAY=stored[name], MIRROR=mirror, MIX=(stored[name] + mirror) / 2)
        result[name] = judge(f, side[rows], resolved[rows], years[rows], block[rows])
        saved[name] = mirror
        for level in ("every_bar", "surest_10_percent"):
            for label, page in result[name][level].items():
                for k, v in page.items():
                    print(f"{name:11}{level:18}{label:24}{k:19}", v, flush=True)
        print(name, "helps", result[name]["helps"], round(time.time() - began), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, levels.__file__, tested.__file__, horizons.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
