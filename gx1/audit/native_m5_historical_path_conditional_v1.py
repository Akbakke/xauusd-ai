"""One frozen, CPU-only DEV investigation. All 288 leads fixed before access."""

import hashlib
import os
from contextlib import contextmanager

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.special import log_softmax

from gx1.audit import native_m5_historical_path_decomposition_v1 as prior
from gx1.audit.native_m5_price_fact_data_v1 import _physical, _identity
from gx1.audit.native_m5_price_fact_order_host_v1 import digest_stream
from gx1.audit.native_m5_price_fact_evidence_v1 import _logs
from gx1.scripts.research_m5_intraday_recheck_v1 import Tape, p0_position_ledger

diag, learning, host, need, read, ref = (
    prior.diag,
    prior.learning,
    prior.host,
    prior.need,
    prior.read,
    prior.ref,
)
H, BAR = learning.H, learning.BAR
ABORTED = "M5_HISTORICAL_PATH_CONDITIONAL_20261218_001"
NAME = "M5_HISTORICAL_PATH_CONDITIONAL_20261218_002"
ROOT = host.EVIDENCE / NAME
PARENT = {
    "path": str(host.EVIDENCE / ABORTED / "TERMINAL.json"),
    "sha256": "34f60ed737d48108d171ce6c16d6a422e008be6762a5b7d43b5698e6567a1b91",
}
SUPPORT = {
    "path": str(host.EVIDENCE / prior.SUPPORT / "TERMINAL.json"),
    "sha256": "087d8a44f6581bba3d68b2c0229cc8c8977b5ece052e5ed1f4694a50b8801794",
}
LATER = "aux0_frozen_price_side_cuda_later_capture"
JUNE = "m5_price_fact_aux0_matched_dev_20261212_002"
PARITY = "m5_price_fact_aux0_later_readout_score_20261215_002"
LIMITS = {"primary": [1.10, 1.25], "tight": [1.05, 1.10]}


def plan():
    qref = ref(ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json"))
    q = read(qref)
    host.head_clear(q["source_commit"])
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(ref(host.typed(v)) == v for v in q["sources"]),
        "QUALIFICATION",
    )
    policy = read(ref(host.POLICY))
    failed = read(PARENT)
    closed = policy[ABORTED.lower()]
    need(
        failed["status"] == "ABORTED"
        and failed["exit_code"] == 1
        and not failed["test_data_used"]
        and closed["terminal"] == PARENT
        and not closed["execution_authorized"]
        and not closed["relaunch_allowed"]
        and failed["remaining_invocations"] == closed["remaining_invocations"] == 0
        and failed["plan"] == closed["plan"]
        and failed["failure"] == "unsupported operand type(s) for +: 'dict' and 'dict'",
        "CLOSED_FAILURE",
    )
    diag.context.archive_verified(
        closed["final_archive"], failed["plan"], "FINAL", name=ABORTED
    )
    t = read(SUPPORT)
    lane = policy[prior.SUPPORT.lower()]
    sp = read(t["plan"])
    d = read(prior.VERIFIED)
    origin = read(d["plan"])
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=prior.SUPPORT
    )
    need(
        t["status"] == "COMPLETE"
        and t["exit_code"] == 0
        and not t["test_data_used"]
        and t["remaining_invocations"] == lane["remaining_invocations"] == 0
        and not lane["execution_authorized"]
        and lane["terminal"] == SUPPORT
        and lane["result"] == t["result"]
        and sp["parent_terminal"] == prior.VERIFIED
        and sp["parent_plan"] == d["plan"]
        and sp["parent_result"] == d["result"],
        "LINEAGE",
    )
    prior.metadata(origin)
    data_plan = read(origin["data_terminal"])["plan"]
    dataset = read(data_plan)
    need(
        dataset["target_contract"] == learning.path_targets.contract(learning.HORIZONS)
        and tuple(dataset["target_contract"]["coordinate_names"]) == prior.COORDS,
        "SAME_COORDINATES",
    )
    inputs = {
        k: origin["inputs"][k]
        for k in (*prior.DEV, "raw_plan", "raw_result", "raw_tape", "epoch1", "initial")
    }
    need(
        all(
            v == sp["inputs"][k]
            for k, v in inputs.items()
            if k not in ("epoch1", "initial")
        ),
        "SAME_DATA",
    )
    for tag in (LATER, JUNE):
        old = policy[tag]
        need(
            not old["execution_authorized"]
            and not old["training_authorized"]
            and not old["TEST_authorized"]
            and old["remaining_invocations"] == 0
            and not read(old["result"])["test_data_used"],
            "CLOSED_SEQUENCE",
        )
    later, june, witness = (policy[k]["result"] for k in (LATER, JUNE, PARITY))
    lr, jr = read(later), read(june)
    arm = jr["matched_ablation"]
    proof = arm["checkpoint_authentication"]
    checkpoint = read(proof)["checkpoint"]
    need(
        checkpoint
        == lr["measured"]["restore_proof"]["checkpoint"]
        == read(lr["plan"])["inputs"]["aux0_checkpoint"]
        and checkpoint["sha256"]
        == "da155b42a6754f19979fb34d43b1f0f071b823b63b6888b6ce99af25eae0e293"
        and lr["capture"]["arrays"] == policy[LATER]["capture"]
        and arm["prediction"]["arrays"] != jr["prediction"]["arrays"],
        "SAME_SEQUENCE",
    )
    inputs.update(
        later=lr["capture"]["arrays"],
        june=arm["prediction"]["arrays"],
        truth=jr["target_arrays"],
    )
    er = read(learning.PARENT)["plan"]
    econ = read(er)
    manifest = read(econ["native_manifest"])
    config = read(econ["cost_recipe"])["economics_sensitivity"]
    spec = read(inputs["raw_plan"])["source_spec"]
    need(
        spec["cutoff_ns"] == learning.TEST_START
        and econ["native_manifest"] == dataset["inputs"]["native_manifest"]
        and manifest["requested_end_utc_exclusive"] == "2026-07-01T00:00:00+00:00"
        and econ["central"] == "fee4_funding1x"
        and all(config[k] == v for k, v in econ["scenarios"].items()),
        "QUOTE_LINEAGE",
    )
    for y, part in zip(prior.DEV, spec["parts"][-2:], strict=True):
        key = "year=" + y
        inputs["quote_" + y] = {k: part[k] for k in ("path", "sha256")}
        need(
            part["sha256"] == manifest["year_sha256"][key]
            and "/" + key + "/" in part["path"],
            "V3_PART",
        )
    for b in inputs.values():
        host.typed(b)
    current = {
        **{
            k: origin[k]
            for k in (
                "data_terminal",
                "data_result",
                "data_final",
                "statistics",
                "initial_record",
                "epoch1_record",
                "snapshot",
                "timeframes",
                "horizons",
            )
        },
        **{
            k: econ[k]
            for k in (
                "cost_recipe",
                "central",
                "seconds_per_year",
                "scenarios",
                "native_manifest",
            )
        },
        "parent_terminal": PARENT,
        "parent_plan": failed["plan"],
        "parent_result": t["result"],
        "parent_final": closed["final_archive"],
        "parent_result_owner": SUPPORT,
        "origin": d["plan"],
        "witness": witness,
        "name": NAME,
        "source_commit": q["source_commit"],
        "qualification": qref,
        "evidence": [
            SUPPORT,
            t["plan"],
            lane["final_archive"],
            failed["claim"],
            prior.VERIFIED,
            d["plan"],
            origin["parent_result"],
            *origin["scores"].values(),
            data_plan,
            origin["snapshot"],
            inputs["raw_plan"],
            inputs["raw_result"],
            later,
            june,
            proof,
            lr["plan"],
            witness,
            er,
            econ["cost_recipe"],
            econ["native_manifest"],
        ],
        "years": [2025, 2026],
        "inputs": inputs,
        "output_root": str(ROOT),
        "output_names": [],
        "training_authorized": False,
        "TEST_authorized": False,
        "maximum_invocations": 1,
        "optimizer_updates": 0,
        "question": "Does the frozen directional spread contain incremental side information beyond recent volatility, time and persistence?",
        "ratio_limits_M5_H1": LIMITS,
        "design": [
            "1 Fixed disjoint cross-week pairs at UTC weekday/slot, NY offset and current sign. Greedy nearest joint ATR ratio. Swap both ways. Equal leads. Delete incident week, no rematching. Compare causal ATR*sqrt(scheduled open bars), zero A, persistence.",
            "2 Compare issue-referenced wall day, next 288 observations and first future complete UTC D1. Separate gaps, maturity and skips.",
            "3 Score conservative order gap shares, second-half new-extreme AUC, side-specific first passage and adverse bounds. No inferred intrabar order or learned event head.",
            "4 Same SCI005 joined on both axes to compact epoch1 and INITIAL. Terminal 3-way NLL/Brier all 288 common M5 leads, Jan-Jun 2026, June price MSE. No architecture claim.",
            "5 First exact +5 open, bid/ask to observed endpoint, all costs. Equal-lead vote on A and on probability differences, agreement, LONG, FLAT. P0 changes only, no timed exits.",
        ],
        "stop": "No scaling unless A MSE and sign swap gains positive both years including deleting each week, tight sign agrees, actual MSE beats zero and persistence. No economic claim on reused DEV. Fail closed on identity, score or time mismatch.",
        "resources": "CPU 1 torch thread, 12G/512M. Previous 105315-row replay with 28 interventions plus six packs 264s. Expect 180-600s with two packs, matched scores and one replay.",
    }

    registered = read(failed["plan"])
    need(
        all(
            current[key] == v
            for key, v in registered.items()
            if key
            not in {
                "name",
                "source_commit",
                "qualification",
                "output_root",
                "parent_terminal",
                "parent_plan",
                "parent_final",
                "evidence",
            }
        ),
        "UNCHANGED_PREREGISTRATION",
    )
    current["repair"] = (
        "Reduce scalar order metrics separately from each nested side. No saved row outputs survived. Require identical step 1 summaries before completing steps 2-5."
    )
    current["partial_log"] = ref(host.EVIDENCE / (ABORTED + "_RUN.log"))
    need(
        current["partial_log"]["sha256"]
        == "1db74ed46484a3867dee25ab72b2d23993e657e3addb53ce24bb5c1ef4494229",
        "PARTIAL_LOG",
    )
    current["evidence"].append(current["partial_log"])
    return current


def weeks(issue):
    return np.unique((issue // (H * BAR) + 3) // 7, return_inverse=True)[1]


def match(issue, state, atr):
    """Match on origin data alone. Freeze the matching before looking at any future mask."""
    dt = pd.to_datetime(issue, utc=True)
    ny = dt.tz_convert("America/New_York")
    key = (((issue // BAR) % (7 * H)) * 24 + np.asarray(ny.hour)) * 4 + state
    order = np.argsort(key, kind="stable")
    ok = (atr > 0).all(1) & np.isfinite(atr).all(1)
    out = []
    for g in np.split(order, 1 + np.flatnonzero(np.diff(key[order]))):
        g = g[ok[g]]
        if len(g) < 2:
            continue
        a, b = np.triu_indices(len(g), 1)
        ratios = np.exp(np.abs(np.log(atr[g[a]]) - np.log(atr[g[b]])))
        dist = np.max(np.log(ratios) / np.log(LIMITS["primary"]), axis=1)
        taken = set()
        for k in np.argsort(dist, kind="stable"):
            if dist[k] > 1:
                break
            i, j = g[a[k]], g[b[k]]
            if i in taken or j in taken:
                continue
            taken.update((i, j))
            out.append((i, j))
    idx = np.asarray(out, dtype=np.int64).reshape(-1, 2)
    a, b = idx.T
    need(
        len(np.unique(idx)) == idx.size
        and np.all(key[a] == key[b])
        and np.all(weeks(issue)[a] != weeks(issue)[b]),
        "DISJOINT_WEEKS",
    )
    return idx


def replay(pack, models, scores):
    results = {}
    for k, model in models.items():
        prices = np.empty_like(pack["target_bps"])
        logits = np.empty((*prices.shape[:2], 3), np.float32)
        sums = np.zeros((H, 7))
        nll = np.zeros(H)
        n = np.zeros((H, 7), np.int64)
        for start in range(0, len(prices), learning.BATCH):
            sl = slice(start, start + learning.BATCH)
            x, s, y, m, c = learning.batch(pack, sl)
            v, logit = model(x, s)
            sq, nl = learning.errors(v, logit, y, m, c, model.target_rms)
            prices[sl] = v.numpy()
            logits[sl] = logit.numpy()
            sums += sq.double().sum(0).numpy()
            nll += nl.double().sum(0).numpy()
            n += m.sum(0).numpy()
        need(
            np.array_equal(n, scores[k]["known_counts"])
            and np.array_equal(sums / n, scores[k]["normalized_MSE_by_lead"])
            and np.array_equal(nll / n[:, 0], scores[k]["direction_NLL_by_lead"])
            and np.isfinite(prices).all()
            and np.isfinite(logits).all(),
            "REPRODUCE_FULL_SCORE_" + k,
        )
        results[k] = (prices, logits)
    return results


def swap_gain(x, y):
    """Mean squared loss of exchanged assignments minus loss with true assignment, per row."""
    return (x[:, 0] - x[:, 1]) * (y[:, 0] - y[:, 1])


def swap_hit(x, y):
    x, y = np.sign(x), np.sign(y)
    return ((x == y).sum(1) - (x == y[:, ::-1]).sum(1)) / 2


def mean(x):
    return float(np.mean(x)) if np.size(x) else None


def scheduled_grid(first, cutoff):
    grid = np.arange(first, cutoff, BAR)
    return grid[
        ~learning.path_targets.scheduled_weekly_closure_mask(
            pd.to_datetime(grid, utc=True)
        )
    ]


def conditional(pack, idx, atr, forecasts, cutoff):
    issue = pack["issue_ns"]
    block = weeks(issue)
    grid = scheduled_grid(issue[0], cutoff)
    rows = []
    a, b = idx.T
    ratios = np.maximum(atr[a], atr[b]) / np.minimum(atr[a], atr[b])
    incident = block[idx]
    nb = int(block.max()) + 1
    by_week = []
    for h in range(H):
        # Both members need the same number of scheduled open slots, never a realized bar count.
        counts = np.searchsorted(grid, issue + (h + 1) * BAR) - np.searchsorted(
            grid, issue
        )
        same = counts[a] == counts[b]
        y = pack["target_bps"][idx, h].astype(float)
        v, r = (forecasts[k][0][idx, h].astype(float) for k in ("epoch1", "initial"))
        truth = y[..., 1] - y[..., 4]
        target = y[..., 0]
        model = v[..., 1] - v[..., 4]
        ref_a = r[..., 1] - r[..., 4]
        w = v[..., 1] + v[..., 4]
        real_w = y[..., 1] + y[..., 4]
        naive = atr[idx, 0] * np.sqrt(counts[idx])
        pm = same & np.isfinite(truth).all(1)
        tm = same & np.isfinite(target).all(1)
        small = pm & (ratios <= LIMITS["tight"]).all(1)

        def loss(x, z, m=pm):
            return mean((x[m] - z[m]) ** 2)

        def hit(x, z, m=pm):
            return mean(np.sign(x[m]) == np.sign(z[m]))

        gain = swap_gain(model[pm], truth[pm])
        hits = swap_hit(model[pm], truth[pm])
        stats = np.column_stack((gain, hits))
        # A matched contribution is removed when either of its two weeks is omitted.
        per = np.stack(
            [
                np.bincount(incident[pm].ravel(), weights=np.repeat(z, 2), minlength=nb)
                for z in (stats[:, 0], stats[:, 1], np.ones(len(gain)))
            ],
            1,
        )
        need(len(gain) > 0 and (per[:, 2] < len(gain)).all(), "MATCH_SUPPORT")
        by_week.append((stats[:, :2].sum(0) - per[:, :2]) / (len(gain) - per[:, 2:]))
        rows.append(
            dict(
                n=int(pm.sum()),
                tight=int(small.sum()),
                terminal=int(tm.sum()),
                A_swap=mean(gain),
                sign_swap=mean(hits),
                tight_A=mean(swap_gain(model[small], truth[small])),
                tight_hit=mean(swap_hit(model[small], truth[small])),
                W_swap=mean(swap_gain(w[pm], real_w[pm])),
                W_atr=loss(naive, real_w),
                W_epoch=loss(w, real_w),
                W_initial=loss(r[..., 1] + r[..., 4], real_w),
                A_zero=loss(0 * model, truth),
                A_epoch=loss(model, truth),
                A_initial=loss(ref_a, truth),
                A_hit=hit(model, truth),
                initial_hit=hit(ref_a, truth),
                long_hit=hit(np.ones_like(model), truth),
                terminal_A_hit=hit(model, target, tm),
                terminal_A_swap=mean(swap_hit(model[tm], target[tm])),
                terminal_long=hit(np.ones_like(model), target, tm),
                terminal_epoch=loss(v[..., 0], target, tm),
                terminal_initial=loss(r[..., 0], target, tm),
                terminal_zero=loss(0 * model, target, tm),
                terminal_swap=mean(swap_gain(v[tm, :, 0], target[tm])),
                adverse_swap=mean(
                    swap_gain(v[pm][:, :, [2, 3, 5, 6]], y[pm][:, :, [2, 3, 5, 6]])
                ),
            )
        )
    loo = np.mean(by_week, axis=0)
    either = {k: mean([r[k] for r in rows if r[k] is not None]) for k in rows[0]}
    need(all(r["tight"] and r["terminal"] for r in rows), "BOTH_MATCHED_MASKS")
    return dict(
        pairs=len(idx),
        ratio_median=np.median(ratios, axis=0).tolist(),
        summary=either,
        by_lead=rows,
        delete_incident_week_A_and_hit=loo.tolist(),
        positive_leads=sum(r["A_swap"] > 0 for r in rows),
        passes=bool(
            (loo > 0).all()
            and min(either[k] for k in ("A_swap", "sign_swap", "tight_hit")) > 0
            and either["A_epoch"] < min(either["A_zero"], either["A_initial"])
        ),
    )


def histogram(x):
    k, n = np.unique(x, return_counts=True)
    return dict(zip(map(str, k.tolist()), map(int, n), strict=True))


def outcome(mid, high, low, close):
    return np.column_stack((high - low, high + low - 2 * mid, close - mid)) * (
        10000 / mid[:, None]
    )


def clocks(pack, tape, cutoff):
    issue = pack["issue_ns"]
    stop = np.searchsorted(tape.issue_ns, cutoff)
    t = tape.issue_ns[:stop]
    prices = tape.ohlc[:stop]
    at = np.searchsorted(t, issue)
    need(
        np.array_equal(t[at], issue)
        and np.array_equal(tape.source_row[at], pack["source_rows"]),
        "SOURCE_AXES",
    )
    refpx = prices[at, 3]
    y = pack["target_bps"][:, -1].astype(float)
    wall = np.column_stack((y[:, 1] + y[:, 4], y[:, 1] - y[:, 4], y[:, 0]))
    obs = np.full_like(wall, np.nan)
    ok = at + H < stop
    indices = at[ok]
    maxima = np.lib.stride_tricks.sliding_window_view(prices[:, 1], H)[indices + 1].max(
        1
    )
    minima = np.lib.stride_tricks.sliding_window_view(prices[:, 2], H)[indices + 1].min(
        1
    )
    end = t[indices + H]
    obs[ok] = outcome(refpx[ok], maxima, minima, prices[indices + H, 3])
    grid = scheduled_grid(issue[0], cutoff)
    missing = np.searchsorted(grid, end) - np.searchsorted(grid, issue[ok]) - H
    need((missing >= 0).all(), "OBSERVED_CLOCK")
    b = tape.bars_by_timeframe["D1"]
    left, right = b.bar_start_ns, b.available_ns
    expected = np.searchsorted(grid, right) - np.searchsorted(grid, left)
    eligible = (left >= issue[0]) & (right < cutoff)
    complete = eligible & (expected > 0) & (b.m5_count == expected)
    ids = np.flatnonzero(complete)
    pos = np.searchsorted(left[ids], issue)
    ready = pos < len(ids)
    take = ids[pos[ready]]
    nxt = np.searchsorted(left, issue)
    mature = nxt < np.searchsorted(right, cutoff)
    need(
        (take >= nxt[ready]).all()
        and (left[take] >= issue[ready]).all()
        and (right[take] < cutoff).all(),
        "FUTURE_COMPLETE",
    )
    daily = np.full_like(wall, np.nan)
    daily[ready] = outcome(refpx[ready], *b.ohlc[take, 1:].T)
    distinct = np.unique(take)
    first = np.searchsorted(t, left[distinct], "right")
    last = np.searchsorted(t, right[distinct], "right") - 1
    need(
        np.array_equal(last - first + 1, b.m5_count[distinct])
        and all(
            np.array_equal(
                b.ohlc[j],
                [
                    prices[i, 0],
                    prices[i : k + 1, 1].max(),
                    prices[i : k + 1, 2].min(),
                    prices[k, 3],
                ],
            )
            for i, k, j in zip(first, last, distinct, strict=True)
        ),
        "D1_OHLC",
    )

    def quant(z):
        return np.quantile(z, [0, 0.25, 0.5, 0.75, 1]).tolist() if len(z) else []

    out = dict(
        issues=len(issue),
        observed_minutes=quant((end - issue[ok]) // 60_000_000_000),
        observed_missing_open=quant(missing),
        observed_unbroken=int((missing == 0).sum()),
        next_daily_mature=int(mature.sum()),
        first_daily_complete=int(complete[nxt[mature]].sum()),
        next_daily_nominal=int((eligible & (b.m5_count == H)).sum()),
        unique_complete=len(distinct),
        daily_end_weekday=histogram(pd.to_datetime(right[distinct], utc=True).weekday),
        daily_bar_count=histogram(b.m5_count[distinct]),
        days_skipped=histogram(take - nxt[ready]),
        minutes_after_last_close=histogram(
            (right[distinct] - t[last]) // 60_000_000_000
        ),
        daily_minutes=quant((right[take] - issue[ready]) // 60_000_000_000),
    )
    for key, z in (("wall", wall), ("observed", obs), ("daily", daily)):
        out[key] = dict(
            count=np.isfinite(z).sum(0).tolist(),
            mean_W_A_T=np.nanmean(z, axis=0).tolist(),
            simultaneous=int(np.isfinite(z).all(1).sum()),
        )
    for key, x, z in (
        ("wall_observed", wall, obs),
        ("wall_daily", wall, daily),
        ("observed_daily", obs, daily),
    ):
        out[key] = []
        for left_value, r in zip(x.T, z.T, strict=True):
            valid = np.isfinite(left_value) & np.isfinite(r)
            out[key].append(
                dict(
                    n=int(valid.sum()),
                    mae=mean(abs(left_value[valid] - r[valid])),
                    sign_disagreement=mean(
                        np.sign(left_value[valid]) != np.sign(r[valid])
                    ),
                )
            )
    return out


def auc(scores, truth):
    from scipy.stats import rankdata

    n = int(truth.sum())
    if n == 0 or len(truth) == n:
        return None
    return float(
        (rankdata(scores)[truth].sum() - n * (n + 1) / 2) / (n * (len(truth) - n))
    )


def gap(v):
    up = v[:, 4] - v[:, 3]
    down = v[:, 1] - v[:, 6]
    a = np.maximum(up, 0)
    b = np.maximum(down, 0)
    return (
        up - down,
        np.divide(a, a + b, out=np.full_like(a, 0.5), where=a + b > 0),
        (up > 0) & (down > 0),
        (up <= 0) & (down <= 0),
    )


def first_hit(y, valid):
    hit = (y > 0) & valid
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)


def timing(pack, preds, tape, cutoff):
    issue = pack["issue_ns"]
    y = pack["target_bps"]
    valid = np.isfinite(y[..., 1])
    peaks = np.zeros((*valid.shape, 2), np.int16)
    both = np.zeros_like(valid)
    observed = np.empty_like(valid, dtype=np.int16)
    for i in range(0, len(y), 2048):
        sl = slice(i, i + 2048)
        facts = learning.path_targets.gather_horizon_path(
            tape,
            issue[sl],
            source_rows=pack["source_rows"][sl],
            horizon_minutes=learning.HORIZONS,
            fold_upper_ns=cutoff,
        )
        need(
            np.array_equal(
                facts["target_bps"].astype(np.float32), y[sl], equal_nan=True
            )
            and np.array_equal(facts["native_source_rows"], pack["source_rows"][sl]),
            "EXACT_TIMING_TARGETS",
        )
        raw = facts["first_peak_available_ns"]
        prior.ordering(y[sl], valid[sl], raw)
        peaks[sl] = np.where(
            valid[sl, :, None], (raw - issue[sl, None, None]) // BAR, 0
        )
        observed[sl] = facts["observed_bars"]
        del facts
    mid = np.arange(1, H + 1) // 2
    both[:, 1:] = (
        valid[:, 1:]
        & valid[:, mid[1:] - 1]
        & (observed[:, 1:] > observed[:, mid[1:] - 1])
    )
    up = valid & (y[..., 3] < y[..., 4])
    dn = valid & (y[..., 6] < y[..., 1])
    sure = up | dn
    summary = dict(
        known=int(valid.sum()),
        proven=int(sure.sum()),
        up_first=int(up.sum()),
        down_first=int(dn.sum()),
        unknown=int((valid & ~sure).sum()),
        same_bar=int((valid & (peaks[..., 0] == peaks[..., 1])).sum()),
        gap_censored=int((~valid & (observed > 0)).sum()),
        no_bars=int((observed == 0).sum()),
    )
    results = {}
    for s, c in enumerate((1, 4)):
        hit = first_hit(y[..., c], valid)
        seen = hit > 0
        key = ("up", "down")[s]
        results[key] = dict(
            observed_hit=int(seen.sum()),
            first_bar=int((hit == 1).sum()),
            no_observed_hit=int((~seen).sum()),
            wall_complete_no_hit=int((~seen & valid[:, -1]).sum()),
            by_lead=histogram(hit),
        )
        for name, (v, _) in preds.items():
            ph = first_hit(v[..., c], np.ones_like(valid))
            results[key][name] = dict(
                first_bar=int((ph == 1).sum()),
                never=int((ph == 0).sum()),
                exact_when_observed=mean(ph[seen] == hit[seen]),
                first_bar_baseline=mean(hit[seen] == 1),
            )
    rows = []
    for h in range(H):
        m = sure[:, h]
        labels = up[m, h]
        row = dict(
            known=int(valid[:, h].sum()),
            proven=int(m.sum()),
            up_first=int(labels.sum()),
            both=int(both[:, h].sum()),
        )
        for name, (v, _) in preds.items():
            clean = valid[:, h]
            x = v[m, h].astype(float)
            score, proxy, double, neither = gap(x)
            arm = row[name] = dict(
                order_auc=auc(score, labels),
                minus_A_auc=auc(x[:, 4] - x[:, 1], labels),
                brier=mean((proxy - labels) ** 2),
                double=mean(double),
                neither=mean(neither),
            )
            for s, c in enumerate((1, 4)):
                side = ("up", "down")[s]
                k = both[:, h]
                truth = peaks[k, h, s] > mid[h]
                delta = v[k, h, c].astype(float) - v[k, max(0, mid[h] - 1), c]
                peak = peaks[clean, h, s]
                adverse = (
                    v[clean, h, c + 1 : c + 3].astype(float)
                    - y[clean, h, c + 1 : c + 3]
                )
                arm[side] = dict(
                    late_peak_auc=auc(delta, truth),
                    late=mean(truth),
                    decreasing=mean(delta < 0),
                    minutes_to_extreme=mean(5 * peak),
                    minutes_after_extreme=mean(5 * (h + 1 - peak)),
                    adverse_low=mean(adverse[:, 0] ** 2),
                    adverse_high=mean(adverse[:, 1] ** 2),
                    upper_under=mean(adverse[:, 1] < 0),
                )
        rows.append(row)
    for name in preds:
        for side in (None, "up", "down"):
            blocks = [r[name][side] if side else r[name] for r in rows]
            summary[name + ("_" + side if side else "")] = {
                k: mean([b[k] for b in blocks if b[k] is not None])
                for k in blocks[0]
                if k not in ("up", "down")
            }
    return dict(summary=summary, first=results, by_lead=rows)


@contextmanager
def payload(binding, guard):
    path = _physical(binding["path"])
    guard["active_inputs"] = [str(path)]
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        need(digest_stream(stream) == binding["sha256"], "PAYLOAD_SHA")
        stream.seek(0)
        yield stream
        _identity(before, os.fstat(stream.fileno()), path.lstat())
    guard["active_inputs"] = []


def npz(p, guard, key, names):
    with (
        payload(p["inputs"][key], guard) as stream,
        np.load(stream, allow_pickle=False) as z,
    ):
        return {name: z[name] for name in ("issue_ns", "source_rows", *names)}


def sequence(p, guard, pack, preds):
    keys = ("net_price_nonzero_logit", "net_price_up_logit")
    later = npz(p, guard, "later", keys)
    june = npz(p, guard, "june", (*keys, "net_price_mean_bps"))
    truth = npz(p, guard, "truth", ("net_price_known", "net_change_bps"))
    all_issue = pack["issue_ns"]
    month = all_issue.astype("datetime64[ns]").astype("datetime64[M]")
    next_month = (month + 1).astype("datetime64[ns]").astype(np.int64)
    ids = np.flatnonzero(all_issue + H * BAR < next_month)
    issue = all_issue[ids]
    na = len(later["issue_ns"])
    nj = len(ids) - na
    need(
        len(ids) == 34083
        and na == 28335
        and len(june["issue_ns"]) == 6024
        and nj == 5748
        and np.all(june["issue_ns"] < learning.TEST_START)
        and np.all(june["issue_ns"][nj:] + H * BAR >= learning.TEST_START),
        "MONTH_MATURITY",
    )
    for k in ("issue_ns", "source_rows"):
        need(
            np.array_equal(pack[k][ids], np.r_[later[k], june[k][:nj]])
            and np.array_equal(june[k], truth[k]),
            "SEQUENCE_" + k,
        )
    y = pack["target_bps"][ids, :, 0].astype(float)
    mask = np.isfinite(y)
    need(
        np.array_equal(mask[na:], truth["net_price_known"][:nj])
        and np.array_equal(
            np.sign(y[na:][mask[na:]]), np.sign(truth["net_change_bps"][:nj][mask[na:]])
        ),
        "JUNE_TERMINAL_PARITY",
    )
    nz, u = (np.concatenate((later[k], june[k][:nj])).astype(float) for k in keys)
    need(
        nz.shape == u.shape == y.shape
        and np.isfinite(nz).all()
        and np.isfinite(u).all(),
        "FROZEN_LOGITS",
    )
    sums = {}
    signs = {}
    block = weeks(issue)
    nb = int(block.max()) + 1
    by_week = np.zeros((nb, H, 3))
    metrics = ("nll", "brier", "hit", "choose_up", "nonzero_hit", "june_price_mse")
    labels = (np.sign(np.nan_to_num(y)) + 1).astype(int)
    witness = np.zeros(6)
    counts = mask.sum(0)
    for arm in ("initial", "epoch1", "sequence"):
        rows = []
        vote = np.empty(y.shape, dtype=np.int8)
        for h in range(H):
            if arm == "sequence":
                logs = _logs(nz[:, h], u[:, h])
                price = june["net_price_mean_bps"][:nj, h]
            else:
                v, logit = preds[arm]
                logs = log_softmax(logit[ids, h].astype(float), axis=1)
                price = v[ids[na:], h, 0]
            probs = np.exp(logs)
            need(
                np.isfinite(logs).all()
                and np.allclose(probs.sum(1), 1, rtol=1e-12, atol=1e-12),
                "PROBABILITIES",
            )
            vote[:, h] = np.sign(logs[:, 2] - logs[:, 0])
            m = mask[:, h]
            z = labels[m, h]
            nzm = m & (y[:, h] != 0)
            nll = -logs[m, z]
            brier = ((probs[m] - np.eye(3)[z]) ** 2).sum(1)
            choices = probs[m].argmax(1)
            jm = m[na:]
            rows.append(
                [
                    mean(nll),
                    mean(brier),
                    mean(choices == z),
                    mean(choices == 2),
                    mean(vote[nzm, h] == np.sign(y[nzm, h])),
                    mean((price[jm] - y[na:, h][jm]) ** 2),
                ]
            )
            if arm == "sequence" and h in (0, 2, 11, 47, 287):
                early = np.flatnonzero(m) < na
                witness += np.r_[
                    early.sum(),
                    nll[early].sum(),
                    brier[early].sum(),
                    np.bincount(z[early], minlength=3),
                ]
            if arm != "initial":
                sign = 1 if arm == "epoch1" else -1
                by_week[:, h, 0] += sign * np.bincount(
                    block[m], weights=nll, minlength=nb
                )
                by_week[:, h, 1] += sign * np.bincount(
                    block[m], weights=brier, minlength=nb
                )
                if arm == "sequence":
                    by_week[:, h, 2] = np.bincount(block[m], minlength=nb)
        signs[arm] = vote
        sums[arm] = dict(
            summary=dict(zip(metrics, np.mean(rows, axis=0).tolist(), strict=True)),
            by_lead=rows,
        )
    check = read(p["witness"])["score"]["pooled"]["original"]
    need(
        witness[0] == check["known"]
        and witness[3:].tolist() == check["actual_DOWN_ZERO_UP"]
        and np.allclose(
            witness[1:3] / witness[0], [check["NLL"], check["Brier"]], atol=1e-7, rtol=0
        ),
        "JAN_MAY_WITNESS",
    )
    need(np.array_equal(by_week[:, :, 2].sum(0), counts), "BLOCK_SUMS")
    return (
        dict(
            common=len(ids),
            excluded_compact=len(all_issue) - len(ids),
            excluded_june=len(june["issue_ns"]) - nj,
            cells=int(counts.sum()),
            counts=counts.tolist(),
            witness=witness.tolist(),
            metrics=list(metrics),
            arms=sums,
            epoch_minus_sequence=prior.weeks_summary(
                by_week[:, :, :2], by_week[:, :, 2]
            ),
        ),
        ids,
        signs,
    )


def quotes(p, guard, year, pack):
    binding = p["inputs"]["quote_" + str(year)]
    manifest = read(p["native_manifest"])
    key = "year=" + str(year)
    lo, hi, cutoff = learning.year_bounds(year)
    cols = ["bid_open", "ask_open", "bid_close", "ask_close"]
    with payload(binding, guard) as stream:
        pqf = pq.ParquetFile(stream)
        sc = pqf.schema_arrow
        need(
            sc.field("time").type == pa.timestamp("ns", tz="UTC")
            and all(sc.field(k).type == pa.float64() for k in cols),
            "QUOTE_SCHEMA",
        )
        ts = pqf.read(columns=["time"], use_threads=False).column("time")
        t = ts.to_numpy(zero_copy_only=False).astype("datetime64[ns]").view(np.int64)
        need(
            ts.null_count == 0
            and len(t) == manifest["year_rows"][key]
            and (np.diff(t) > 0).all()
            and t[0] >= lo
            and t[-1] < hi <= learning.TEST_START
            and (t % BAR == 0).all(),
            "NATIVE_OPEN_CLOCK",
        )
        valid = int(np.searchsorted(t, learning.TEST_START - BAR))
        need(valid == len(t) - int(year == 2026), "TEST_CLOSE_EXCLUDED")
        chunks = []
        remaining = valid
        for batch in pqf.iter_batches(
            columns=cols, batch_size=valid, use_threads=False
        ):
            prefix = batch.slice(0, min(remaining, batch.num_rows))
            need(
                set(prefix.schema.names) == set(cols)
                and all(c.null_count == 0 for c in prefix.columns),
                "QUOTE_PREFIX",
            )
            chunks.append(
                [
                    prefix.column(prefix.schema.get_field_index(k)).to_numpy()
                    for k in cols
                ]
            )
            remaining -= prefix.num_rows
            if not remaining:
                break
        need(remaining == 0, "COMPLETE_PREFIX")
        values = [np.concatenate(group) for group in zip(*chunks, strict=True)]
    t = t[:valid]
    need(
        (t[-1] + BAR) < learning.TEST_START
        and all(np.isfinite(c).all() and (c > 0).all() for c in values)
        and (values[1] >= values[0]).all()
        and (values[3] >= values[2]).all(),
        "PRETEST_QUOTES",
    )
    offset = sum(n for k, n in manifest["year_rows"].items() if k < key)
    at = np.searchsorted(t, pack["issue_ns"] - BAR)
    need(
        np.array_equal(t[at] + BAR, pack["issue_ns"])
        and np.array_equal(at + offset, pack["source_rows"]),
        "EXACT_QUOTES",
    )
    return Tape(t, *values)


def locate(t, query):
    i = np.searchsorted(t, query).clip(max=len(t) - 1)
    return i, t[i] == query


def mark(tape, entry, exit):
    bo, ao = tape.bid_open[entry], tape.ask_open[entry]
    bc, ac = tape.bid_close[exit], tape.ask_close[exit]
    return (
        1e4 * (bc - ao) / ao,
        1e4 * (bo - ac) / bo,
        1e4 * (bc + ac - bo - ao) / (bo + ao),
        2e4 * (ao - bo) / (ao + bo),
    )


def ledger(p, tape, issue, vote, lo, hi):
    summaries, _, trades, account = p0_position_ledger(
        issue,
        vote,
        tape,
        lo,
        hi,
        p["scenarios"],
        p["seconds_per_year"],
        quote_minutes=5,
    )
    gross = sum(x["gross_bps"] for x in trades)
    t = tape.time_ns
    a, ok = locate(t, issue + BAR)
    wanted = vote[ok]
    before = np.r_[0, wanted[:-1]]
    assigned = wanted != before
    rev = int((wanted * before < 0).sum())
    need(
        int(assigned.sum()) == account["executed_signal_changes"]
        and int((~ok).sum()) == account["rejected_missing_exact_execution_quote"]
        and all(
            np.isclose(
                r["net_total_bps"],
                gross - r["execution_cost_and_exit_reserve_bps"] - r["financing_bps"],
                rtol=1e-9,
                atol=1e-6,
            )
            for r in summaries.values()
        ),
        "ALL_TRADES_RECONCILED",
    )
    spread = 2e4 * (tape.ask_open - tape.bid_open) / (tape.ask_open + tape.bid_open)
    mid = (tape.ask_open + tape.bid_open) / 2
    midgross = sum(
        x["side"]
        * 1e4
        * (
            mid[np.searchsorted(t, x["mark_or_exit_ns"])]
            - mid[np.searchsorted(t, x["entry_ns"])]
        )
        / x["entry_price"]
        for x in trades
    )
    return dict(
        scenarios=summaries,
        account=account,
        gross=gross,
        mid_gross=midgross,
        opened_spread=mean(spread[a[ok][assigned & (wanted != 0)]]),
        reversals=rev,
        hold=int((~assigned & (wanted != 0)).sum()),
        flat=int((wanted == 0).sum()),
        long=int((wanted == 1).sum()),
        short=int((wanted == -1).sum()),
    )


def decisions(preds):
    v, logit = preds["epoch1"]
    a = np.sign(v[..., 1].astype(float) - v[..., 4]).astype(np.int8)
    terminal = np.sign(logit[..., 2] - logit[..., 0]).astype(np.int8)
    return dict(
        A=a,
        terminal=terminal,
        agree=np.where(a == terminal, a, 0).astype(np.int8),
        long=np.ones_like(a),
        short=-np.ones_like(a),
        flat=np.zeros_like(a),
    )


def economics(p, year, guard, pack, actions, common):
    issue = pack["issue_ns"]
    t0, t1, _ = learning.year_bounds(year)
    sets = {"full": (issue, actions)}
    if common is not None:
        ids, sides = common
        sets["matched"] = (
            issue[ids],
            {**sides, "long": actions["long"][ids], "flat": actions["flat"][ids]},
        )
    frozen = {}
    for group, (axis, sides) in sets.items():
        for key, v in sides.items():
            v.flags.writeable = False
            frozen[group + "_" + key] = hashlib.sha256(v.tobytes()).hexdigest()
    print("FROZEN_BEFORE_QUOTES", year, frozen, flush=True)
    tape = quotes(p, guard, year, pack)
    result = dict(quote_rows=len(tape.time_ns), frozen=frozen)
    central = p["scenarios"][p["central"]]
    for group, (axis, sides) in sets.items():
        by_lead = []
        entry, ok = locate(tape.time_ns, axis + BAR)
        valid_y = np.isfinite(pack["target_bps"][np.searchsorted(issue, axis), :, 0])
        for h in range(1, H):
            exit, known = locate(tape.time_ns, axis + h * BAR)
            need(np.array_equal(known, valid_y[:, h]), "EXACT_MATURITY_MASK")
            eligible = ok & known
            buy, sell, mid, spread = mark(tape, entry[eligible], exit[eligible])
            row = dict(
                n=int(eligible.sum()),
                missing_exit_after_entry=int((ok & ~known).sum()),
                spread=mean(spread),
            )
            for name, signals in sides.items():
                signal = signals[eligible, h]
                rates = central["annual_financing_cost_bps"]
                gross = np.where(signal > 0, buy, np.where(signal < 0, sell, 0.0))
                net = gross - np.abs(signal) * (
                    central["round_trip_execution_cost_bps"]
                    + np.where(signal > 0, rates[0], rates[1])
                    * h
                    * 300
                    / p["seconds_per_year"]
                )
                row[name] = dict(
                    mid=mean(mid * signal),
                    gross=mean(gross),
                    net=mean(net),
                    active=mean(signal != 0),
                    long=mean(signal > 0),
                    flat=mean(signal == 0),
                    missed_abs_mid=mean(abs(mid[signal == 0])),
                )
            by_lead.append(row)
        out = result[group] = dict(
            issues=len(axis),
            h5_no_time=len(axis),
            missing_entry=int((~ok).sum()),
            by_lead_10_to_1440=by_lead,
            summary={},
            ledger={},
        )
        for name, v in sides.items():
            out["summary"][name] = {
                k: mean([z[name][k] for z in by_lead if z[name][k] is not None])
                for k in by_lead[0][name]
            }
            vote = np.sign(v.sum(1)).astype(np.int8)
            out["ledger"][name] = ledger(p, tape, axis, vote, t0, t1)
            need(
                hashlib.sha256(v.tobytes()).hexdigest() == frozen[group + "_" + name],
                "FROZEN_DECISIONS",
            )
    return result


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(learning.SEED)
    baseline, frozen, stats, layout, *_ = prior.metadata(read(p["origin"]))
    cols = [
        layout["names"].index(k)
        for k in ("snapshot:signal:ctx_cont.atr_bps", "snapshot:H1:atr_bps_14")
    ]
    models = {}
    for k in ("initial", "epoch1"):
        guard["active_inputs"] = [p["inputs"][k]["path"]]
        model = learning.PathModel(stats)
        buffers = {name: x.clone() for name, x in model.named_buffers()}
        learning.restore(model, read(p[k + "_record"]))
        need(
            all(torch.equal(x, buffers[name]) for name, x in model.named_buffers()),
            "FROZEN_STATISTICS",
        )
        models[k] = model.eval()
    before = {
        k: {name: x.clone() for name, x in m.state_dict().items()}
        for k, m in models.items()
    }
    years = {}
    packs = {}
    predictions = {}
    for year in p["years"]:
        pack = packs[year] = learning.load_pack(p, year, guard)
        atr = pack["values"][:, cols].astype(float)
        pairs = match(pack["issue_ns"], pack["current_sign"], atr)
        scores = {"initial": baseline[str(year)], "epoch1": frozen[str(year)]}
        preds = predictions[year] = replay(pack, models, scores)
        del pack["values"]
        item = years[str(year)] = {"origins": len(pack["issue_ns"])}
        item["conditional"] = conditional(
            pack, pairs, atr, preds, learning.year_bounds(year)[2]
        )
        expected = f"1_MATCHED {year} {item['conditional']['summary']}"
        need(
            expected in host.typed(p["partial_log"]).read_text().splitlines(),
            "RECOVERED_MATCHED_SCORE",
        )
        print(expected, flush=True)
    need(
        all(
            torch.equal(x, before[k][name])
            for k, m in models.items()
            for name, x in m.state_dict().items()
        )
        and all(x.grad is None for m in models.values() for x in m.parameters()),
        "MODELS_UNCHANGED",
    )
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = learning.raw_owner.load_tape(p)
    guard["active_inputs"] = []
    for year, pack in packs.items():
        years[str(year)]["clocks"] = clocks(pack, tape, learning.year_bounds(year)[2])
        print("2_CLOCKS", year, flush=True)
    for year, pack in packs.items():
        years[str(year)]["timing"] = timing(
            pack, predictions[year], tape, learning.year_bounds(year)[2]
        )
        print("3_TIMING", year, flush=True)
    del tape
    comparison, ids, signs = sequence(p, guard, packs[2026], predictions[2026])
    print("4_COMMON", comparison["common"], comparison["cells"], flush=True)
    for year, pack in packs.items():
        actions = decisions(predictions[year])
        years[str(year)]["economics"] = economics(
            p, year, guard, pack, actions, (ids, signs) if year == 2026 else None
        )
        print("5_EXECUTABLE", year, flush=True)
    return dict(
        years=years,
        sequence=comparison,
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        economic_edge_proven=False,
        directional_gate=all(x["conditional"]["passes"] for x in years.values()),
    )


if __name__ == "__main__":
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
