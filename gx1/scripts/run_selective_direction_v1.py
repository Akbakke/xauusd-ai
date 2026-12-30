"""Build, issue and score the selective direction model. Forecasts only, never orders.

build  walk-forward report on the bound pre-TEST tape, then one frozen model
issue  append one forecast for the newest closed M5 bar, within five minutes of its close
score  resolve logged forecasts against later bars

This tool fetches nothing. Bars after the bound tape come from --bars, and reading
them needs its own operator decision (GX1_RULES, TEST and broker access).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM
from gx1.models import native_m5_selective_direction_v1 as model

TAPE = Path("/home/andre2/GX1_DATA/data/native_xau/XAU_M5_NATIVE_2005_20260701_PAIR_20260927")
TAPE_MANIFEST_SHA256 = "7b73bc342d15579e3686326cf43dd3efc9752c6f30791c18791da254403b8977"
TAPE_END = pd.Timestamp("2026-07-01", tz="UTC")
YEARS = range(2015, 2027)
PERIODS = {"2016-2021": (2016, 2021), "2022-2024": (2022, 2024), "2025-2026H1_reused_DEV": (2025, 2026)}
ISSUE_LIMIT_NS = model.BAR_NS
MAX_GAP_NS = 4 * 24 * 3600 * 10**9
_SHARED = {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, data):
    """Create once, never overwrite."""
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(path), "sha256": sha(data)}


def load_tape():
    manifest = (TAPE / "MANIFEST.json").read_bytes()
    model.need(sha(manifest) == TAPE_MANIFEST_SHA256, "TAPE_MANIFEST")
    parts = []
    for name in (f"year={y}" for y in range(model.FIRST_YEAR, 2027)):
        data = (TAPE / name / "part-000.parquet").read_bytes()
        model.need(sha(data) == json.loads(manifest)["year_sha256"][name], "TAPE_YEAR")
        parts.append(pd.read_parquet(io.BytesIO(data), columns=list(model.COLUMNS)))
    bars = model.check_bars(pd.concat(parts, ignore_index=True))
    model.need(bars.time.iloc[-1] < TAPE_END, "TAPE_IS_PRE_TEST")
    return bars


def _forecast_year(job):
    window, year = job
    x, side, years = (_SHARED[k] for k in ("x", "side", "years"))
    rows = np.flatnonzero((years == year) & (np.arange(len(years)) > model.WARMUP_BARS))
    length = model.WINDOWS[window]
    fit = model.fit_rows(years, side, rows[0], model.FIRST_YEAR if length is None else year - length)
    return rows, model.fit(x, side, fit).predict_proba(x[rows])[:, 1]


def walk_forward(x, side, years, workers=3):
    _SHARED.update(x=x, side=side, years=years)
    jobs = [(w, y) for y in reversed(YEARS) for w in model.WINDOWS]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        done = dict(zip(jobs, pool.map(_forecast_year, jobs)))
    return {y: (done["five_years", y][0], np.mean([done[w, y][1] for w in model.WINDOWS], axis=0)) for y in YEARS}


def interval(ok, week):
    sums = pd.DataFrame({"n": ok, "d": 1.0, "w": week}).groupby("w").sum().to_numpy()
    draw = np.random.default_rng(1).integers(0, len(sums), (2000, len(sums)))
    total = sums[draw].sum(1)
    return [round(100 * float(v), 1) for v in np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5])]


def report(forecasts, side, resolved, years, week):
    """Calls are judged only where one side was reached; the share reached is shown beside the hit rate."""
    rows, p_up, level = [], [], []
    for year in list(YEARS)[1:]:
        # As in the measured study, limits use earlier rows that had a full hour ahead.
        before_rows, before = forecasts[year - 1]
        limits = model.cutoffs(before[resolved[before_rows]])
        i, p = forecasts[year]
        rows.append(i), p_up.append(p), level.append(model.tier(p, limits))
    rows, p_up, level = map(np.concatenate, (rows, p_up, level))
    keep = resolved[rows]
    rows, p_up, level = rows[keep], p_up[keep], level[keep]
    choice, out = np.where(p_up > 0.5, 1, -1), {}
    for name, minimum in (("every_bar", 0), ("surest_10_percent", 1), ("surest_2_percent", 2)):
        pick = level >= minimum
        r, s = rows[pick], choice[pick]
        spans = {"all": (2016, 2026), **PERIODS, **{str(y): (y, y) for y in range(2016, 2027)}}
        out[name] = {}
        for label, (a, b) in spans.items():
            m = (years[r] >= a) & (years[r] <= b)
            hit = m & (side[r] != 0)
            ok, item = s[hit] == side[r][hit], dict(calls=int(m.sum()), reached=int(hit.sum()))
            if len(ok):
                item.update(hit_percent=round(100 * float(ok.mean()), 1),
                            up_calls_percent=round(100 * float((s[hit] > 0).mean()), 1),
                            up_actual_percent=round(100 * float((side[r][hit] > 0).mean()), 1),
                            **{f"{k}_hit_percent": round(100 * float(ok[s[hit] == v].mean()), 1)
                               for k, v in (("up", 1), ("down", -1)) if (s[hit] == v).any()})
                if len(set(week[r][hit])) >= 8:
                    item["week_block_95"] = interval(ok, week[r][hit])
            out[name][label] = item
    return out


def build(out):
    import joblib
    import sklearn

    out.mkdir(parents=True, exist_ok=False)
    bars = load_tape()
    x, (side, resolved, _) = model.features(bars), model.first_side(bars)
    names, x, years = list(x.columns), x.to_numpy(), bars.time.dt.year.to_numpy()
    week = (model.clock(bars) // 10**9 // 86400 + 3) // 7
    forecasts = walk_forward(x, side, years)
    result = report(forecasts, side, resolved, years, week)
    recent = np.concatenate([forecasts[y][1] for y in (2025, 2026)])
    recent_rows = np.concatenate([forecasts[y][0] for y in (2025, 2026)])
    recent = recent[(model.clock(bars)[recent_rows] >= model.clock(bars)[-1] - 365 * 86400 * 10**9) & resolved[recent_rows]]
    end = len(bars) + model.PURGE_BARS  # every outcome already closed inside the tape
    fits = {w: model.fit(x, side, model.fit_rows(years, side, end, model.FIRST_YEAR if k is None else 2026 - k))
            for w, k in model.WINDOWS.items()}
    buffer = io.BytesIO()
    joblib.dump(fits, buffer)
    weights = publish(out / "MODEL.joblib", buffer.getvalue())
    manifest = dict(
        schema="gx1_selective_direction_v1", model=weights, features=names, limits=model.cutoffs(recent),
        limits_source="walk-forward forecasts from the last 365 days of the tape", sklearn=sklearn.__version__,
        source={p.name: sha(p.read_bytes()) for p in (Path(model.__file__), Path(__file__))},
        tape=dict(root=str(TAPE), manifest_sha256=TAPE_MANIFEST_SHA256, last_bar=str(bars.time.iloc[-1])),
        target="first side of close +-0.75 H1 ATR14 within 12 contiguous M5 bars",
        parameters=dict(hgb=model.HGB, windows=model.WINDOWS, tiers=model.TIERS),
        report=result, confirmation="NONE: 2025-2026H1 is reused DEV. Only logged later forecasts can confirm.",
        TEST_read=False, M1_read=False, orders=False)
    manifest = publish(out / "MANIFEST.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode())
    print(json.dumps(dict(manifest=manifest, report={k: {p: v[p] for p in ("all", *PERIODS)} for k, v in result.items()}), indent=1))


def restore(root):
    import joblib
    import sklearn

    raw = (root / "MANIFEST.json").read_bytes()
    manifest, weights = json.loads(raw), (root / "MODEL.joblib").read_bytes()
    model.need(manifest["schema"] == "gx1_selective_direction_v1" and sha(weights) == manifest["model"]["sha256"], "MODEL_IDENTITY")
    model.need(manifest["source"][Path(model.__file__).name] == sha(Path(model.__file__).read_bytes())
               and manifest["sklearn"] == sklearn.__version__, "MODEL_SOURCE")
    return joblib.load(io.BytesIO(weights)), manifest, sha(raw)


def extend(tape, path):
    """The bound tape plus later complete bars, without a hole at the join or inside. Nothing from 1 July 2026."""
    model.need(pd.to_datetime(pd.read_parquet(path, columns=["time"]).time, utc=True).max() < SEALED_FROM, "SEALED_PRICES")  # before any price is read
    later = model.check_bars(pd.read_parquet(path))
    model.need("complete" not in later or later.complete.all(), "COMPLETE_BARS")
    later = later[list(model.COLUMNS)]
    later = later[later.time > tape.time.iloc[-1]]
    model.need(len(later) > 0, "NO_LATER_BARS")
    bars = model.check_bars(pd.concat([tape, later], ignore_index=True))
    t = model.clock(bars)
    model.need((np.diff(t[len(tape) - 1:]) <= MAX_GAP_NS).all(), "MISSING_BARS")
    return bars


def read_log(path):
    entries, before = [], "0" * 64
    for line in path.read_bytes().splitlines() if path.exists() else ():
        entry = json.loads(line)
        model.need(entry["previous_sha256"] == before, "LOG_CHAIN")
        entries.append(entry)
        before = sha(line)
    return entries, before


def issue(root, bars, log, now_ns):
    """One forecast, written before its outcome can exist. Late forecasts are refused, not marked."""
    fits, manifest, manifest_sha = restore(root)
    known_ns = int(model.clock(bars)[-1]) + model.BAR_NS
    model.need(0 <= now_ns - known_ns < ISSUE_LIMIT_NS, "NOT_IN_TIME")
    entries, before = read_log(log)
    model.need(not entries or entries[-1]["known_ns"] < known_ns, "ALREADY_ISSUED")
    x = model.features(bars)
    model.need(list(x.columns) == manifest["features"], "FEATURE_ORDER")
    p_up = float(np.mean([f.predict_proba(x.to_numpy()[-1:])[0, 1] for f in fits.values()]))
    reach = float(model.BARRIER_ATR * model.h1_atr(bars)[-1])
    model.need(np.isfinite([p_up, reach]).all() and reach > 0, "FINITE_FORECAST")
    entry = dict(known_ns=known_ns, issued_ns=int(now_ns), close=float(bars.close.iloc[-1]), reach=reach, p_up=p_up,
                 call=model.call(p_up, manifest["limits"]), tier=int(model.tier(p_up, manifest["limits"])),
                 manifest_sha256=manifest_sha, previous_sha256=before)
    with open(log, "ab") as handle:
        handle.write((json.dumps(entry, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def score(bars, log):
    entries, last = read_log(log)
    model.need(entries, "EMPTY_LOG")
    side, resolved, reach = model.first_side(bars)
    row = {int(v): i for i, v in enumerate(model.clock(bars) + model.BAR_NS)}
    out = {name: dict(calls=0, reached=0, correct=0, waiting=0) for name in ("every_bar", "surest_10_percent", "surest_2_percent")}
    for e in entries:
        i = row.get(e["known_ns"])
        model.need(i is None or (bars.close.iloc[i] == e["close"] and np.isclose(reach[i], e["reach"], rtol=1e-9, atol=0)), "PRICE_CHANGED")
        for minimum, item in enumerate(out.values()):
            if e["tier"] < minimum:
                continue
            item["calls"] += 1
            if i is None or not resolved[i]:
                item["waiting"] += 1  # not yet known, or a break inside the hour
            elif side[i]:
                item["reached"] += 1
                item["correct"] += int((e["p_up"] > 0.5) == (side[i] > 0))
    for item in out.values():
        item["hit_percent"] = round(100 * item["correct"] / item["reached"], 1) if item["reached"] else None
    return dict(log_sha256=last, first_known_ns=entries[0]["known_ns"], last_known_ns=entries[-1]["known_ns"], result=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build").add_argument("--out", type=Path, required=True)
    for name in ("issue", "score"):
        p = sub.add_parser(name)
        p.add_argument("--bars", type=Path, required=True, help="parquet with complete M5 bars after the bound tape")
        p.add_argument("--log", type=Path, required=True)
        if name == "issue":
            p.add_argument("--model", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "build":
        return build(a.out)
    bars = extend(load_tape(), a.bars)
    print(json.dumps(issue(a.model, bars, a.log, time.time_ns()) if a.command == "issue" else score(bars, a.log), indent=1))


if __name__ == "__main__":
    main()
