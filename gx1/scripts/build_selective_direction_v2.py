"""Train version 2 of the selective direction model and measure it year by year against today's. No orders.

PLAN, fixed before any score of this build was read. The user, 26 December 2026: "Ja" to training the next
direction model with mirrored training.
- Yearly walk-forward 2015-2026H1 with the windows, tree settings, purge and confidence limits of version 1.
- TODAY is the stored forecast of LONGER_HORIZON_STUDY_20261226_001, MIRROR the mirrored half alone, MIX is version 2.
- mirrored_direction_study_v1 already showed a small gain for the mean of plain and mirrored trees on these years,
  and that is why this recipe was chosen. New here are the Monday fix and the frozen model. A pass is therefore a check
  that the build holds, not new evidence.
- NEXT_MODEL when, on both horizons, SKILL over all calls is higher than TODAY with a 98.75 percent interval over
  four-week blocks above zero, and SKILL in the surest 10 percent is higher overall and at most one point lower
  in any of 2016-2021, 2022-2024 and 2025-2026H1. Otherwise version 1 stays.
- SURER when the surest 10 percent itself meets the criterion of mirrored_direction_study_v1. Reported apart.
- BOTH, the four-hour call is sure and the one-hour forecast points the same way, is description.
- The frozen model learns from the whole tape before 2026-07-01. 2025-2026H1 is reused DEV. No TEST.

This answers a question about direction, by a demand fixed when it was asked. It does not say that anything earns money: gx1.judge.net_move alone does that.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from gx1.audit import level_test_study_v1 as tested
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import mirrored_direction_study_v1 as mirrored
from gx1.features import level_tests_v1 as levels
from gx1.models import native_m5_selective_direction_v1 as v1
from gx1.models import native_m5_selective_direction_v2 as model
from gx1.scripts import run_selective_direction_v1 as run

SCHEMA, FINAL, WORKERS = "gx1_selective_direction_v2", 2027, 6
SOURCES = (model, v1, levels)
_SHARED = {}


def _fit(job):
    """Chance of up for one year, or the trees themselves for the frozen model."""
    horizon, window, arm, year = job
    x, z, years = (_SHARED[k] for k in ("x", "z", "years"))
    side = _SHARED[horizon]
    if year == FINAL:  # every outcome is already closed inside the tape
        return model.fit(x, z, side, model.fit_rows(years, side, len(side) + model.purge(horizon), window, 2026, horizon), arm)
    rows = np.flatnonzero((years == year) & (np.arange(len(years)) > v1.WARMUP_BARS))
    trees = model.fit(x, z, side, model.fit_rows(years, side, rows[0], window, year, horizon), arm)
    return model.chance_up(trees, x[rows], z[rows], arm)


def decide(result):
    """`result` is {horizon: page from mirrored.judge}."""
    whole = all(p["every_bar"]["all"]["MIX_minus_TODAY"]["skill_9875"][0] > 0 for p in result.values())
    sure = [{s: v["MIX_minus_TODAY"]["skill"] for s, v in p["surest_10_percent"].items()} for p in result.values()]
    return dict(NEXT_MODEL=bool(whole and all(s["all"] > 0 and min(s.values()) >= -1 for s in sure)),
                SURER={h: p["helps"]["MIX"] for h, p in result.items()})


def both(short, long, side, resolved, years):
    """Sure four-hour calls split by whether the one-hour forecast agrees."""
    sure = tested.surest(long, years, resolved) & (side != 0) & (years >= 2016)
    agree, hit, out = (short > 0.5) == (long > 0.5), (long > 0.5) == (side > 0), {}
    for label, (a, b) in horizons.SPANS.items():
        m = sure & (years >= a) & (years <= b)
        out[label] = {k: dict(count=int(v.sum()), hit_percent=round(100 * float(hit[v].mean()), 1) if v.any() else None)
                      for k, v in (("agree", m & agree), ("disagree", m & ~agree))}
    return out


def restore(root):
    import joblib
    import sklearn

    raw, weights = (root / "MANIFEST.json").read_bytes(), (root / "MODEL.joblib").read_bytes()
    manifest = json.loads(raw)
    v1.need(manifest["schema"] == SCHEMA and run.sha(weights) == manifest["model"]["sha256"], "MODEL_IDENTITY")
    v1.need(manifest["sklearn"] == sklearn.__version__ and all(
        manifest["source"][Path(m.__file__).name] == run.sha(Path(m.__file__).read_bytes()) for m in SOURCES), "MODEL_SOURCE")
    return joblib.load(io.BytesIO(weights)), manifest


def newest(root, bars):
    """The call at the last closed bar, per horizon."""
    fits, manifest = restore(root)
    x = model.features(bars)
    v1.need(list(x.columns) == manifest["features"], "FEATURE_ORDER")
    return {h: dict(p_up=float(p[0]), tier=int(v1.tier(p[0], manifest["limits"][h])), call=v1.call(p[0], manifest["limits"][h]))
            for h, p in model.forecast(fits, x.iloc[-1:]).items()}


def main():
    import joblib
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of LONGER_HORIZON_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    began, bars = time.time(), run.load_tape()
    x, years, now = model.features(bars), bars.time.dt.year.to_numpy(), v1.clock(bars)
    block = ((now // 10**9 // 86400 + 3) // 7) // 4
    _SHARED.update(x=x.to_numpy(), z=model.turned(x).to_numpy(), years=years)
    truth = {h: horizons.first_reach(bars, *v) for h, v in model.HORIZONS.items()}
    _SHARED.update({h: v[0] for h, v in truth.items()})
    jobs = [(h, w, arm, y) for y in (FINAL, *reversed(run.YEARS)) for arm in reversed(model.ARMS) for w in reversed(v1.WINDOWS) for h in truth]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
        done = dict(zip(jobs, pool.map(_fit, jobs)))
    print("trained", len(jobs), round(time.time() - began), flush=True)
    with np.load(a.forecasts / "FORECASTS.npz") as f:
        rows, stored = f["rows"], {h: f[h] for h in truth}
    model_rows = np.concatenate([np.flatnonzero((years == y) & (np.arange(len(years)) > v1.WARMUP_BARS)) for y in run.YEARS])
    v1.need(np.array_equal(rows, model_rows), "SAME_ROWS")
    result, saved, limits = {}, dict(rows=rows), {}
    for h, (side, resolved) in truth.items():
        arm = {k: np.concatenate([np.mean([done[h, w, k, y] for w in v1.WINDOWS], axis=0) for y in run.YEARS]) for k in model.ARMS}
        saved[h] = (arm["PLAIN"] + arm["MIRROR"]) / 2
        result[h] = mirrored.judge(dict(TODAY=stored[h], MIRROR=arm["MIRROR"], MIX=saved[h]), side[rows], resolved[rows], years[rows], block[rows])
        late = (now[rows] >= now[-1] - 365 * 86400 * 10**9) & resolved[rows]
        limits[h] = v1.cutoffs(saved[h][late])
        for level in ("every_bar", "surest_10_percent"):
            for label, page in result[h][level].items():
                for k, v in page.items():
                    print(f"{h:11}{level:18}{label:24}{k:19}", v, flush=True)
    decision = decide(result)
    side, resolved = truth["FOUR_HOURS"]
    agreement = both(saved["ONE_HOUR"], saved["FOUR_HOURS"], side[rows], resolved[rows], years[rows])
    print("BOTH", agreement, "\nDECISION", decision, "limits", limits, round(time.time() - began), flush=True)
    np.savez(a.out / "FORECASTS.npz", **saved)
    buffer = io.BytesIO()
    joblib.dump({h: {(w, k): done[h, w, k, FINAL] for w, k in model.PARTS} for h in truth}, buffer)
    weights = run.publish(a.out / "MODEL.joblib", buffer.getvalue())
    run.publish(a.out / "MANIFEST.json", (json.dumps(dict(
        schema=SCHEMA, model=weights, features=list(x.columns), limits=limits, limits_source="walk-forward forecasts from the last 365 days of the tape",
        sklearn=sklearn.__version__, source={p.name: run.sha(p.read_bytes()) for p in (*(Path(m.__file__) for m in SOURCES), Path(__file__))},
        tape=dict(root=str(run.TAPE), manifest_sha256=run.TAPE_MANIFEST_SHA256, last_bar=str(bars.time.iloc[-1])), plan=__doc__,
        parameters=dict(hgb=v1.HGB, windows=v1.WINDOWS, tiers=v1.TIERS, horizons=model.HORIZONS, arms=model.ARMS),
        report=result, four_and_one_hour_agree=agreement, decision=decision, seconds=round(time.time() - began),
        confirmation="NONE: years looked at before, 2025-2026H1 is reused DEV.", TEST_read=False, M1_read=False, orders=False), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
