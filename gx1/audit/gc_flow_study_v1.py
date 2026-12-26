"""Does the order flow of gold futures know the direction of spot gold? Historical study only, no orders.

PLAN, fixed before any result was read. The user, 26 December 2026: "fortsett på ordrebok".
- Fields as in gc_flow_windows_v1, one decision each 15 minutes, June 2024 to June 2026.
- SANITY: rank correlation of delta and ofi with the spot move of the same window. It must be clearly positive,
  otherwise the data or the clock is wrong and nothing below counts.
- LASTING: rank correlation of each signed field with the spot move of the next 15 minutes, hour and four hours, after
  taking out what the last 15 minutes, hour, four hours and day of spot moves explain (ranks, least squares).
  36 fields x 3 horizons, so an interval counts at 0.05 / 108. Description.
- MODEL: today's stored 61-field forecast (TODAY), then trees and a logistic line on that forecast and the flow
  fields (TREES, LINE). SHAM is TREES and LINE with flow from 28 days earlier. Every training row is also given
  upside down. Fit from June 2024, the time folds fixed on 15 October 2026: forecasts from May, August and
  November 2025 and February and May 2026 to the end of June. A fit for February-April 2025 only sets limits.
- Questions: which side is reached first, 0.375 H1 ATR in 15 minutes, 0.75 in one hour, 1.5 in four hours.
- Six tests: TREES and LINE against TODAY on three horizons. The order book helps when the AUC over all decided rows is
  higher with a 99.17 percent interval over weeks above zero, higher in both May-November 2025 and December
  2025-June 2026, higher than SHAM, and the hit rate in the surest 10 percent is higher.
- Only 14 months are judged, all looked at before in other studies. A success needs new data. No TEST, no costs.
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
from gx1.features import gc_flow_windows_v1 as flow
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

QUESTIONS = {"FIFTEEN_MINUTES": (3, 0.375), "ONE_HOUR": (12, 0.75), "FOUR_HOURS": (48, 1.5)}
FOLDS = [pd.Timestamp(d, tz="UTC").value for d in ("2025-02-01", "2025-05-01", "2025-08-01", "2025-11-01", "2026-02-01", "2026-05-01", "2026-07-01")]
SPANS = {"all": ("2025-05-01", "2026-07-01"), "May-Nov 2025": ("2025-05-01", "2025-12-01"), "Dec 2025-Jun 2026": ("2025-12-01", "2026-07-01")}
START, SHAM_BARS, TESTS = pd.Timestamp("2024-06-01", tz="UTC").value, 20 * 276, 6
_SHARED = {}


def ranks(v):
    return pd.Series(v).rank().to_numpy() / len(v) - 0.5


def left_over(y, x):
    """Ranks of y after a straight line on the ranks of the columns of x."""
    x = np.stack([np.ones(len(y)), *(ranks(c) for c in x.T)], 1)
    y = ranks(y)
    return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]


def correlation(a, b, week, tail, seed=5):
    """Correlation and its interval when weeks are drawn again."""
    _, at = np.unique(week, return_inverse=True)
    parts = [np.bincount(at, v) for v in (np.ones(len(a)), a, b, a * a, b * b, a * b)]
    pick = np.random.default_rng(seed).integers(0, len(parts[0]), (10000, len(parts[0])))

    def value(n, sa, sb, saa, sbb, sab):
        return (sab / n - sa * sb / n**2) / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))

    drawn = value(*(p[pick].sum(1) for p in parts))
    return [round(float(v), 4) for v in (value(*(p.sum() for p in parts)), *np.percentile(drawn, [tail, 100 - tail]))]


def auc_draws(p, y, week, pick):
    """AUC of each draw of weeks, from pair counts between weeks. The first value is the undrawn one."""
    order = np.argsort(p, kind="stable")
    _, at = np.unique(week, return_inverse=True)
    n = at.max() + 1
    pairs, below, up = np.zeros((n, n)), np.zeros(n), np.zeros(n)
    for w, hit in zip(at[order].tolist(), y[order].tolist()):
        if hit:
            pairs[w] += below
            up[w] += 1
        else:
            below[w] += 1
    out = [pairs.sum() / (up.sum() * below.sum())]
    for d in pick:
        c = np.bincount(d, minlength=n).astype(float)
        out.append(c @ pairs @ c / ((c @ up) * (c @ below)))
    return np.array(out)


def _forecast(job):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    name, arm, sham, k = job
    side, horizon = _SHARED[name]
    now, x, base = _SHARED["now"], _SHARED["sham" if sham else "flow"], _SHARED["base"][name]
    score = np.flatnonzero((now >= FOLDS[k]) & (now < FOLDS[k + 1]))
    until = FOLDS[k] - max(model.PURGE_BARS, horizon + 12) * model.BAR_NS
    fit = np.flatnonzero((now >= START) & (now < until) & (side != 0))
    lean = np.log(base / (1 - base))
    sign = np.r_[-1.0, np.where([c.rsplit("_", 1)[0] in flow.SIGNED for c in _SHARED["columns"]], -1.0, 1.0)]
    a, b = np.c_[lean[fit], x[fit]], np.c_[lean[score], x[score]]
    if arm == "LINE":
        middle = np.where(sign < 0, 0.0, np.nanmean(a, 0))  # signed fields have no lean of their own
        size = np.sqrt(np.nanmean((a - middle) ** 2, 0))
        a, b = (np.nan_to_num(np.clip((v - middle) / size, -5, 5)) for v in (a, b))
        a, b = a[:, sign < 0], b[:, sign < 0]
        learner, turn = LogisticRegression(C=0.01, max_iter=500), -np.ones(a.shape[1])
    else:
        learner, turn = HistGradientBoostingClassifier(**model.HGB), sign
    up = side[fit] > 0
    learner.fit(np.concatenate([a, a * turn]), np.r_[up, ~up])
    return score, (learner.predict_proba(b)[:, 1] + 1 - learner.predict_proba(b * turn)[:, 1]) / 2


def surest(p, now, resolved):
    out, sure = np.zeros(len(p), bool), np.abs(p - 0.5)
    for k in range(1, len(FOLDS) - 1):
        before = (now >= FOLDS[k - 1]) & (now < FOLDS[k]) & resolved & np.isfinite(p)
        here = (now >= FOLDS[k]) & (now < FOLDS[k + 1]) & np.isfinite(p)
        out[here] = sure[here] > np.quantile(sure[before], 0.9)
    return out


def judge(forecasts, side, resolved, now, week):
    out, tail = {}, 50 * 0.05 / TESTS
    for label, (a, b) in SPANS.items():
        inside = (now >= pd.Timestamp(a, tz="UTC").value) & (now < pd.Timestamp(b, tz="UTC").value) & (side != 0)
        inside &= np.all([np.isfinite(p) for p in forecasts.values()], axis=0)
        weeks = len(np.unique(week[inside]))
        pick = np.random.default_rng(3).integers(0, weeks, (4000, weeks))
        page, drawn = dict(rows=int(inside.sum()), weeks=weeks), {}
        for v, p in forecasts.items():
            drawn[v] = 100 * auc_draws(p[inside], side[inside] > 0, week[inside], pick)
            sure = inside & surest(p, now, resolved)
            hit = (p[sure] > 0.5) == (side[sure] > 0)
            page[v] = dict(auc=round(float(drawn[v][0]), 2), hit_percent=round(100 * float(((p[inside] > 0.5) == (side[inside] > 0)).mean()), 1),
                           surest=int(sure.sum()), surest_hit_percent=round(100 * float(hit.mean()), 1) if len(hit) else 0.0)
        for v in ("TREES", "LINE"):
            for other in ("TODAY", f"SHAM_{v}"):
                gap = drawn[v] - drawn[other]
                page[f"{v}_minus_{other}"] = dict(auc=round(float(gap[0]), 2), auc_9917=[round(float(q), 2) for q in np.percentile(gap[1:], [tail, 100 - tail])])
        out[label] = page
    whole = out["all"]
    out["helps"] = {v: bool(whole[f"{v}_minus_TODAY"]["auc_9917"][0] > 0 and all(out[s][f"{v}_minus_TODAY"]["auc"] > 0 for s in SPANS)
                            and whole[v]["auc"] > whole[f"SHAM_{v}"]["auc"] and whole[v]["surest_hit_percent"] > whole["TODAY"]["surest_hit_percent"])
                    for v in ("TREES", "LINE")}
    return out


def _lasting(job):
    field, bars_ahead = job
    x, y, past, week = _SHARED["whole"][field], _SHARED["ahead"][bars_ahead], _SHARED["past"], _SHARED["week"]
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(past).all(1) & (_SHARED["now"] >= START)
    return correlation(left_over(x[ok], past[ok]), left_over(y[ok], past[ok]), week[ok], 50 * 0.05 / 108)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of LONGER_HORIZON_STUDY")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars, fork = time.time(), run.load_tape(), multiprocessing.get_context("fork")
    clock, close, unit = model.clock(bars) + model.BAR_NS, bars.close.to_numpy(float), model.h1_atr(bars)
    first = int(np.searchsorted(clock, pd.Timestamp("2024-05-01", tz="UTC").value))
    minutes = flow.load()
    model.need(minutes.bar_start_ns.max() < pd.Timestamp("2026-07-01", tz="UTC").value, "TEST_SEALED")
    every = flow.fields(minutes, clock[first:], close[first:], unit[first:])
    keep = np.arange(first, len(bars))[(clock[first:] // model.BAR_NS) % 3 == 0]
    now, week = clock[keep], (clock[keep] // 10**9 // 86400 + 3) // 7
    now_flow, old = every.iloc[keep - first].reset_index(drop=True), every.shift(SHAM_BARS).iloc[keep - first].reset_index(drop=True)
    print("rows", len(keep), "with flow", int(now_flow.delta_1h.notna().sum()), round(time.time() - began), flush=True)
    logs = np.log(close)
    past = np.stack([(logs[keep] - logs[keep - n]) * close[keep] / unit[keep] for n in (3, 12, 48, 276)], 1)
    ahead = {n: np.where(keep + n < len(bars), logs[np.minimum(keep + n, len(bars) - 1)] - logs[keep], np.nan) * close[keep] / unit[keep] for n in (3, 12, 48)}
    use, result = now >= START, dict(sanity={}, lasting={})
    for k in ("delta", "ofi"):
        for j, name in enumerate(flow.WINDOWS):
            x = now_flow[f"{k}_{name}"].to_numpy()
            ok = use & np.isfinite(x)
            result["sanity"][f"{k}_{name}"] = correlation(ranks(x[ok]), ranks(past[ok, j]), week[ok], 2.5)
    print("SANITY", result["sanity"], flush=True)
    _SHARED.update(whole={c: now_flow[c].to_numpy() for c in now_flow}, ahead=ahead, past=past, week=week, now=now, flow=now_flow.to_numpy(float),
                   sham=old.to_numpy(float), columns=list(now_flow), base={})
    jobs = [(f"{k}_{w}", n) for k in flow.SIGNED for w in flow.WINDOWS for n in ahead]
    with fork.Pool(7) as p:
        lasting = dict(zip(jobs, p.map(_lasting, jobs, chunksize=4)))
    for (field, n), v in lasting.items():
        result["lasting"].setdefault(field, {})[f"{5 * n}m"] = v
    for field, v in result["lasting"].items():
        print(f"LASTING {field:15}", {k: (q[0], "*" if q[1] * q[2] > 0 else "") for k, q in v.items()}, flush=True)
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        stored_rows, stored = z["rows"], {k: z[k] for k in ("ONE_HOUR", "FOUR_HOURS")}
    truth = {}
    for name, (horizon, size) in QUESTIONS.items():
        side, resolved = (v[keep] for v in horizons.first_reach(bars, horizon, size))
        truth[name] = np.where(np.isfinite(now_flow.delta_1h), side, 0), resolved
        whole = np.full(len(bars), np.nan)
        whole[stored_rows] = stored["FOUR_HOURS" if name == "FOUR_HOURS" else "ONE_HOUR"]
        _SHARED["base"][name] = whole[keep]
        _SHARED[name] = truth[name][0], horizon
    jobs = [(n, arm, sham, k) for n in QUESTIONS for arm in ("TREES", "LINE") for sham in (False, True) for k in range(len(FOLDS) - 1)]
    with ProcessPoolExecutor(7, mp_context=fork) as pool:
        done = dict(zip(jobs, pool.map(_forecast, jobs)))
    saved = dict(rows=keep)
    for name in QUESTIONS:
        f = dict(TODAY=_SHARED["base"][name])
        for arm in ("TREES", "LINE"):
            for sham in (False, True):
                p = np.full(len(keep), np.nan)
                for k in range(len(FOLDS) - 1):
                    at, v = done[name, arm, sham, k]
                    p[at] = v
                f[("SHAM_" if sham else "") + arm] = p
        result[name] = judge(f, *truth[name], now, week)
        saved.update({f"{name}|{v}": p for v, p in f.items()})
        for label in SPANS:
            for k, v in result[name][label].items():
                print(f"{name:16}{label:20}{k:25}", v, flush=True)
        print(name, "helps", result[name]["helps"], round(time.time() - began), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", **saved)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(
        plan=__doc__, rules=flow.__doc__, result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, flow.__file__, horizons.__file__, flow.SOURCE))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
