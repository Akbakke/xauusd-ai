"""One matched CPU experiment for genuine native features beyond state context."""

import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np
from sklearn.preprocessing import StandardScaler

from gx1.audit import native_m5_five_tf_direction_links_v1 as links
from gx1.audit import native_m5_five_tf_feature_residual_model_v1 as optimizer
from gx1.audit import native_m5_five_tf_feature_residual_score_v1 as review
from gx1.audit import native_m5_five_tf_genuine_features_v1 as features
from gx1.audit import native_m5_five_tf_probability_v1 as state_fit
from gx1.audit import native_m5_h1_linear_host_v1 as authority
from gx1.audit import native_m5_h1_m5_context_v1 as shared
from gx1.audit import native_m5_price_fact_order_host_v1 as host

BOOT = authority.FIVE_TF_FEATURE_BOOT
NAME = BOOT.name
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
MATCHED_STATE_RESULT = {"path": str(host.EVIDENCE / state_fit.NEWTON.name / "RESULT.json"),
                        "sha256": "35d979555b1563d3d51494544d4096224caaa57f1d6449a2d564ee7f1a8953a5"}
MATCHED_STATE_TERMINAL = {"path": str(host.EVIDENCE / state_fit.NEWTON.name / "TERMINAL.json"),
                          "sha256": "e51fe046c406e3bc48cd02203aeee9ad215c66e44c39fa4f487ca1bb9c616224"}
DIAGNOSIS = {"path": str(host.EVIDENCE / "M5_D1_H4_OBSERVABILITY_20261213_001/RESULT.json"),
             "sha256": "da0536f1ebafb5e09e3637a914c08b047a324a3cae125542ce5703e7023f9f4e"}
MODEL_CHUNK = 4096
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_five_tf_feature_residual_v1.py",
    "gx1/audit/native_m5_five_tf_genuine_features_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_score_v1.py",
    "gx1/audit/build_native_m5_ta_feature_cache_v1.py",
    "gx1/contracts/market_state_native_m5_feature_inputs_v1.py",
    "gx1/contracts/entry_model_native_signal_v1.py",
    "gx1/contracts/entry_model_native_input_normalization_v1.py",
    "gx1/features/entry_specialist_feature_groups_v1.py",
    "gx1/audit/native_m5_h4_transfer_review_v1.py",
    "gx1/audit/native_m5_h1_m5_later_dev_v1.py",
    "gx1/features/htf_features.py",
    *state_fit.SOURCES,
)))


def need(ok, issue):
    if not ok:
        raise ValueError("FIVE_TF_FEATURE_RESIDUAL_" + issue)


def scope():
    diagnostic = host.read(BOOT.previous_terminal)
    evidence = host.read(DIAGNOSIS)
    original = host.read(MATCHED_STATE_TERMINAL)
    state = host.read(MATCHED_STATE_RESULT)
    state_plan = host.read(original["plan"])
    need(diagnostic["status"] == original["status"] == "COMPLETE"
         and diagnostic["result"] == DIAGNOSIS and original["result"] == MATCHED_STATE_RESULT
         and diagnostic["test_data_used"] is original["test_data_used"] is state["test_data_used"] is False
         and evidence["fit_calls"] == 0 and state_plan["target_inputs"] == links.data.input_refs()
         and state["scores"]["maturity_purge_minutes"] == 1440
         and all(t["fit"]["converged"] for f in state["scores"]["folds"].values() for t in f["targets"].values()),
         "EXACT_FROZEN_STATE_AND_DIAGNOSTIC")
    return {
        "schema_version": KEY, "role": "offline_cpu_matched_feature_residual_over_frozen_state",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / path) for path in SOURCES],
        "postmortem": DIAGNOSIS, "postmortem_terminal": BOOT.previous_terminal,
        "parent_result": DIAGNOSIS, "parent_terminal": BOOT.previous_terminal,
        "frozen_state_result": MATCHED_STATE_RESULT, "frozen_state_terminal": MATCHED_STATE_TERMINAL,
        "target_inputs": links.data.input_refs(), "target_queries_minutes": state_plan["target_queries_minutes"],
        "years": list(links.baseline.YEARS),
        "clock": "Expanding TRAIN from 2021; 2023/2024/2025 SCORE; common 1440-minute strict maturity in fit and score.",
        "features": "Canonical local M5 and five MTF owner surfaces, matched issues. Snapshot uses each exact alias owner once. Canonical nominal domains one-hot. Independently retain each registered window's average before its tail; nominal histories use occupancy. No recomputed indicators or whole-source future-fit normalization.",
        "fit": "Optimizes five known-active-side heads over the fixed original Newton offset, no intercept, mean logistic NLL with normalized L2=1 per head. Fit-only scaler for each year. Independent F64 convergence check.",
        "solver_contract": optimizer.solver_contract(),
        "decision": "Score unchanged ACT/QUIET and identical OPP/NED/UNKNOWN support. Require converged side NLL, Brier, both AP and AUC gains over all three controls on each TF and each year before all-five qualification. H4 block and run statistics descriptive. Separate D1 provider law untouched. No score-informed tuning.",
        "bounds": {"invocations": 1, "memory": "12G", "swap": "512M", "seconds": 540},
        "deadline_seconds": 540,
        "TEST_authorized": False, "native_training_authorized": False,
    }


def build_plan(scope_ref, quality, boot):
    s = host.read(scope_ref, SCOPE)
    q = host.read(quality, BOOT.qual_path)
    need(s == scope() and q["scope"] == scope_ref and q["source_commit"] == s["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["cases_passed"] > 0 and q["real_models_or_data_loaded"] is False, "SOURCE_QUALIFIED")
    return {**s, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def archive_paths(label):
    return shared.archive_paths(label, name=NAME)


def archive_verified(ref, plan_ref, label):
    shared.archive_verified(ref, plan_ref, label, name=NAME)


def _scaler(X, rows):
    scaler = StandardScaler()
    for i in range(0, len(rows), MODEL_CHUNK):
        scaler.partial_fit(X[rows[i:i+MODEL_CHUNK]])
    need(scaler.n_samples_seen_ == len(rows) and np.isfinite(scaler.mean_).all()
         and np.isfinite(scaler.scale_).all() and np.all(scaler.scale_ > 0), "FIT_ONLY_STANDARDIZATION")
    return scaler


def _standardize(X, rows, scaler):
    values = X[rows].astype(np.float64)
    values -= scaler.mean_
    values /= scaler.scale_
    result = values.astype(np.float32)
    need(np.isfinite(result).all(), "REPRESENTABLE_NORMALIZED_FEATURES")
    return result


def score_folds(X, labels, frozen):
    folds, convergence = {}, {}
    for year in links.baseline.YEARS:
        key = str(year)
        started = time.monotonic()
        bound = review.bound_fold(labels, frozen, year)
        fit_rows, score_rows = (bound[name] for name in ("fit", "score"))
        scaler = _scaler(X, fit_rows)
        fit_X = np.empty((len(fit_rows), X.shape[1]), dtype=np.float32)
        for chunk in range(0, len(fit_rows), MODEL_CHUNK):
            span = slice(chunk, chunk+MODEL_CHUNK)
            fit_X[span] = _standardize(X, fit_rows[span], scaler)
        coefficients, witness = optimizer.fit_residual(
            fit_X, bound["fit_offset"], bound["fit_y"], bound["fit_known"])
        del fit_X
        residual = np.empty((len(score_rows), len(links.TIMEFRAMES)), dtype=np.float64)
        for i in range(0, len(score_rows), MODEL_CHUNK):
            span = slice(i, i+MODEL_CHUNK)
            view = _standardize(X, score_rows[span], scaler)
            zero = np.zeros((len(view), len(links.TIMEFRAMES)), dtype=np.float64)
            residual[span] = optimizer.predict_residual(view, zero, coefficients)
        scored = review.score_feature_fold(labels, frozen, year, residual)
        folds[key] = {"scores": scored, "fit": witness, "coefficients": coefficients.tolist(),
                      "fit_normalization": {"fit_rows": len(fit_rows), "mean": scaler.mean_.tolist(),
                                            "scale": scaler.scale_.tolist(),
                                            "constant_coordinates": int(np.count_nonzero(scaler.var_ == 0))},
                      "seconds": time.monotonic() - started}
        convergence[key] = {tf: bool(witness["optimizer_success"] and h["converged"])
                            for tf, h in witness["heads"].items()}
        print(json.dumps({"fold_complete": key, "seconds": folds[key]["seconds"],
                          "converged": convergence[key]}, sort_keys=True), flush=True)
    decision = review.qualify_feature_scores({k: v["scores"] for k, v in folds.items()}, convergence)
    return {"folds": folds, "decision": decision}


def run(binding, preflight):
    p, policy, cert, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                       build_expected_plan=build_plan)
    _, _, layout = features.validate_feature_metadata(p["target_inputs"])
    need(len(layout["names"]) == 2947 and layout["snapshot_width"] == 1378, "EXACT_METADATA_FEATURE_AXIS")
    frozen = host.read(p["frozen_state_result"])
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap,
                "feature_width": len(layout["names"]), "clock_widths": layout["windows"]}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}

    def timeout(_sig, _frame):
        raise TimeoutError("FIVE_TF_FEATURE_RESIDUAL_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(p["deadline_seconds"])
    try:
        payloads = {k: p["target_inputs"][k] for k in ("direction_path_target_arrays", "feature_archive")}
        observed_opens = links.baseline._payload_guard(payloads)
        a = links.load_five_tf_data(p["target_inputs"], cert)
        X, geometry = features.load_features(p["target_inputs"], a["issue_ns"], a["source_rows"])
        need(X.ndim == 2 and X.shape[0] == len(a["issue_ns"]) and X.dtype == np.float32
             and X.flags.c_contiguous and X.shape[1] == len(layout["names"])
             and 2*X.nbytes < 10*(1024**3), "EXACT_MATRIX_WITHIN_CAP")
        feature_seconds = time.monotonic() - began
        print(json.dumps({"features_ready": geometry.get("feature_count", X.shape[1]),
                          "rows": X.shape[0], "seconds": feature_seconds}), flush=True)
        scores = score_folds(X, a, frozen)
        authority.require_current_boot(p["boot"], source_commit=p["source_commit"],
                                       source_qualification=p["source_qualification"], context=BOOT)
        need(p == build_plan(p["scope"], p["source_qualification"], p["boot"])
             and host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
             and all(observed_opens.get(r["path"], 0) and host.file_ref(Path(r["path"])) == r
                     for r in payloads.values()), "BOOKENDS")
        result = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "scores": scores, "geometry": geometry,
            "matrix_shape": list(X.shape), "feature_seconds": feature_seconds, "seconds": time.monotonic() - began,
            "payload_opens": observed_opens, "test_data_used": False, "native_training": False,
            "native_model_forwards": 0, "source_unchanged": True, "economic_edge_proven": False,
        })
        terminal.update(status="COMPLETE", result=result, exit_code=0, source_unchanged=True)
    except BaseException as error:
        terminal.update(status="FAILED_CONSUMED", exit_code=1, error_type=type(error).__name__,
                        error=str(error), source_unchanged=None)
        host.publish(ROOT / "TERMINAL.json", terminal)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("inspect-pre", "dispatch", "inspect-post", "SOURCE", "FINAL", "preflight", "run"))
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--refs-sha256")
    args = parser.parse_args()
    if args.phase in ("preflight", "run"):
        value = run({"path": str(PLAN), "sha256": args.sha256}, args.phase == "preflight")
    else:
        cap = host.capped()
        if args.phase in ("SOURCE", "FINAL"):
            binding = {"path": str(PLAN), "sha256": args.sha256}
            path = ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")
            refs = host.read({"path": str(path), "sha256": args.refs_sha256}, path)
            need(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
            if args.phase == "SOURCE":
                need(all(ref in refs["refs"] for ref in (MATCHED_STATE_RESULT, MATCHED_STATE_TERMINAL)),
                     "ARCHIVE_FROZEN_STATE")
            value = shared.archive_phase(args.phase, binding, refs["refs"], boot_context=BOOT)
        else:
            value = authority.boot_phase(args.phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                         host.git("rev-parse", "HEAD"), cap, context=BOOT)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

