"""Matched warm solver control for the genuine five-timeframe feature residual."""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
from types import SimpleNamespace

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

BOOT = authority.FIVE_TF_FEATURE_WARM_BOOT
NAME = BOOT.name
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
MATCHED_STATE_RESULT = {"path": str(host.EVIDENCE / state_fit.NEWTON.name / "RESULT.json"),
                        "sha256": "35d979555b1563d3d51494544d4096224caaa57f1d6449a2d564ee7f1a8953a5"}
MATCHED_STATE_TERMINAL = {"path": str(host.EVIDENCE / state_fit.NEWTON.name / "TERMINAL.json"),
                          "sha256": "e51fe046c406e3bc48cd02203aeee9ad215c66e44c39fa4f487ca1bb9c616224"}
COLD_NAME = authority.FIVE_TF_FEATURE_BOOT.name
COLD_PLAN = {"path": str(host.EVIDENCE / (COLD_NAME + "_PLAN.json")),
             "sha256": "d2b86028762d1f0b21fe46ea31fc800f34bb363f5893369c538fde8ccb3a5b51"}
COLD_RESULT = {"path": str(host.EVIDENCE / COLD_NAME / "RESULT.json"),
               "sha256": "f7291c3d6bab09817831ad32f8ff3e7d59896268673f103b86112f2d1ff28d84"}
COLD_SOURCE = {"path": str(host.EVIDENCE / (COLD_NAME + "_SOURCE.receipt.json")),
               "sha256": "69107ecf3159e141a9387cbdc8839075af018cbf8b0d8cb0db542d96bc730c9d"}
COLD_FINAL = {"path": str(host.EVIDENCE / (COLD_NAME + "_FINAL.receipt.json")),
              "sha256": "b8ae34cc80c09736c1ea57badd94d1cabf3fbc9e11ea9a380643b68934635f4a"}
SOURCE_COMPARATORS = (MATCHED_STATE_RESULT, MATCHED_STATE_TERMINAL, COLD_PLAN, COLD_SOURCE, COLD_FINAL)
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
    terminal = host.read(BOOT.previous_terminal)
    cold = host.read(COLD_RESULT)
    cold_plan = host.read(COLD_PLAN)
    original = host.read(MATCHED_STATE_TERMINAL)
    state = host.read(MATCHED_STATE_RESULT)
    state_plan = host.read(original["plan"])
    need(terminal["status"] == original["status"] == "COMPLETE"
         and terminal["result"] == COLD_RESULT and terminal["plan"] == cold["plan"] == COLD_PLAN
         and terminal["claim"] == cold["claim"]
         and original["result"] == cold_plan["frozen_state_result"] == MATCHED_STATE_RESULT
         and cold_plan["frozen_state_terminal"] == MATCHED_STATE_TERMINAL
         and terminal["test_data_used"] is original["test_data_used"] is state["test_data_used"] is cold["test_data_used"] is False
         and cold["source_unchanged"] is True and cold["geometry"]["target_fields_as_features"] is False,
         "COLD_RESULT_CONTRACT")
    need(cold["geometry"]["TEST_rows"] == 0 and cold["native_training"] is False
         and cold_plan["target_inputs"] == state_plan["target_inputs"] == links.data.input_refs()
         and cold_plan["target_queries_minutes"] == state_plan["target_queries_minutes"]
         and cold_plan["years"] == list(links.baseline.YEARS)
         and cold_plan["solver_contract"] == optimizer.solver_contract()
         and state["scores"]["maturity_purge_minutes"] == 1440
         and all(t["fit"]["converged"] for f in state["scores"]["folds"].values() for t in f["targets"].values()),
         "EXACT_FROZEN_STATE_AND_COLD_RECIPE")
    return {
        "schema_version": KEY, "role": "offline_cpu_matched_warm_feature_residual_over_frozen_state",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / path) for path in SOURCES],
        "postmortem": COLD_RESULT, "postmortem_terminal": BOOT.previous_terminal,
        "parent_result": COLD_RESULT, "parent_terminal": BOOT.previous_terminal,
        "cold_plan": COLD_PLAN, "cold_archives": {"SOURCE": COLD_SOURCE, "FINAL": COLD_FINAL},
        "initialization": "Each fold starts at the accepted finite F64 coefficient matrix saved by its own prior chronological fit; no coefficients or statistics are fit on SCORE.",
        "frozen_state_result": MATCHED_STATE_RESULT, "frozen_state_terminal": MATCHED_STATE_TERMINAL,
        "target_inputs": links.data.input_refs(), "target_queries_minutes": state_plan["target_queries_minutes"],
        "years": list(links.baseline.YEARS),
        "clock": cold_plan["clock"],
        "features": cold_plan["features"],
        "fit": cold_plan["fit"],
        "solver_contract": optimizer.solver_contract(),
        "decision": "Score unchanged ACT/QUIET and identical OPP/NED/UNKNOWN support. Require converged side NLL, Brier, both AP and AUC gains over all three controls on each TF and each year before all-five qualification. H4 block and run statistics descriptive. Separate D1 provider law untouched. No score-informed tuning.",
        "bounds": cold_plan["bounds"],
        "deadline_seconds": cold_plan["deadline_seconds"],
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


def frozen_later_residual(X, geometry, warm):
    """Apply the authenticated warm RESULT's 2025 fold without fitting."""
    from gx1.audit.native_m5_h1_m5_later_dev_v1 import CANDIDATE_ROWS

    cohort_keys = {"rows", "issue_ns_sha256", "source_rows_sha256", "feature_matrix_sha256", "later_dev"}
    archived = warm["geometry"]
    stable_geometry = geometry.keys() == archived.keys() and all(
        geometry[key] == archived[key] for key in archived.keys() - cohort_keys)
    width = len(archived["feature_columns"])
    need(Path(warm["plan"]["path"]) == PLAN and warm["source_unchanged"] is True
         and warm["test_data_used"] is warm["native_training"] is False
         and warm["native_model_forwards"] == 0 and archived["later_dev"] is False
         and warm["matrix_shape"] == [links.data.ROWS, width] and archived["rows"] == links.data.ROWS
         and archived["feature_width"] == width and archived["schema_version"] == features.SCHEMA
         and archived["pre_fit_normalization"] is archived["target_fields_as_features"] is False
         and archived["TEST_rows"] == 0
         and geometry["later_dev"] is True and geometry["rows"] == CANDIDATE_ROWS
         and stable_geometry, "FROZEN_WARM_AND_LATER_GEOMETRY")
    need(isinstance(X, np.ndarray) and X.dtype == np.float32 and X.flags.c_contiguous
         and X.shape == (CANDIDATE_ROWS, width)
         and features.source._digest(X) == geometry["feature_matrix_sha256"], "EXACT_LATER_MATRIX")

    year = state_fit.estimator.FROZEN_FOLD
    start, end = links._axis(int(year))
    fit_end = start - links.PURGE_NS
    scores = warm["scores"]
    m5_decision = scores["decision"]["by_timeframe"]["M5"]
    need(m5_decision["qualified"] is True
         and m5_decision["qualified_by_year"] == {str(y): True for y in links.baseline.YEARS},
         "FROZEN_M5_QUALIFICATION")
    fold = scores["folds"][year]
    stats, fit, matched = (fold[key] for key in ("fit_normalization", "fit", "scores"))
    heads = fit["heads"]
    mean, scale = (np.asarray(stats[key], dtype=np.float64) for key in ("mean", "scale"))
    coef = np.asarray(fold["coefficients"], dtype=np.float64)
    need(matched["year"] == year and matched["test_data_used"] is False
         and matched["fit_end_exclusive_ns"] == fit_end and matched["score_start_ns"] == start
         and matched["score_end_exclusive_ns"] == end - links.PURGE_NS
         and 0 < stats["fit_rows"] == fit["fit_rows"] == matched["fit_rows"]
         and set(matched["targets"]) == set(heads) == set(links.TIMEFRAMES)
         and matched["targets"]["M5"]["strict_side_gain_over_all_three"] is True
         and fold["matched_cold"]["identical_fasits_and_controls"] is True
         and fit["feature_width"] == width and fit["solver"] == optimizer.solver_contract()
         and fit["initialization"]["kind"] == "warm_saved_coefficients"
         and fit["converged"] is fit["optimizer_success"] is True and fit["optimizer_status"] == 0
         and fit["certificate_status"] == "COMPLETE" and np.isfinite(fit["certified_objective"])
         and all(item["converged"] is item["gradient_certificate_passed"] is True
                 and 0 <= item["normalized_gradient_inf_norm"] <= optimizer.GRADIENT_TOLERANCE
                 and 0 < item["UP"] + item["DOWN"] == item["known"] <= fit["fit_rows"]
                 for item in heads.values()), "FROZEN_2025_PREFIX_AND_FIVE_HEADS")
    need(mean.shape == scale.shape == (width,) and np.isfinite(mean).all()
         and np.isfinite(scale).all() and np.all(scale > 0)
         and coef.shape == (width, len(links.TIMEFRAMES)) and np.isfinite(coef).all(),
         "FINITE_FROZEN_SCALER_AND_COEFFICIENTS")

    scaler = SimpleNamespace(mean_=mean, scale_=scale)
    residual = np.empty((len(X), len(links.TIMEFRAMES)), dtype=np.float64)
    for row in range(0, len(X), MODEL_CHUNK):
        take = slice(row, row + MODEL_CHUNK)
        values = _standardize(X, take, scaler)
        zero = np.zeros((len(values), len(links.TIMEFRAMES)), dtype=np.float64)
        residual[take] = optimizer.predict_residual(values, zero, coef)
    return residual, {
        "fit_fold": year, "fit_rows": stats["fit_rows"], "fit_end_exclusive_ns": fit_end,
        "coefficients_sha256": optimizer.coefficient_sha256(coef),
        "fit_normalization_sha256": hashlib.sha256(host.encoded(stats)).hexdigest(),
        "certified_gradient_inf_norm_by_timeframe": {
            tf: heads[tf]["normalized_gradient_inf_norm"] for tf in links.TIMEFRAMES
        },
    }


def _parent_coefficients(cold, layout):
    width = len(layout["names"])
    years = {str(y) for y in links.baseline.YEARS}
    need(set(cold["scores"]["folds"]) == years and cold["geometry"]["feature_columns"] == list(layout["names"])
         and cold["matrix_shape"][1] == width, "EXACT_COLD_COLUMNS_AND_YEARS")
    starts = {}
    for year, fold in cold["scores"]["folds"].items():
        saved = fold["fit_normalization"]
        mean, scale = (np.asarray(saved[k], dtype=np.float64) for k in ("mean", "scale"))
        coeff = np.asarray(fold["coefficients"], dtype=np.float64)
        fit = fold["fit"]
        need(mean.shape == scale.shape == (width,) and np.isfinite(mean).all() and np.isfinite(scale).all()
             and np.all(scale > 0) and saved["fit_rows"] == fit["fit_rows"]
             and coeff.shape == (width, len(links.TIMEFRAMES)) and np.isfinite(coeff).all()
             and fit["solver"] == optimizer.solver_contract() and fit["certificate_status"] == "COMPLETE"
             and np.isfinite(fit["certified_objective"])
             and set(fit["heads"]) == set(links.TIMEFRAMES)
             and all(v["gradient_certificate_passed"] for v in fit["heads"].values()),
             "AUTHENTIC_COLD_FOLD_NUMERICS:" + year)
        starts[year] = coeff
    return starts


def frozen_fold_feature_residual(X, rows, warm, starts, year):
    """Replay a converged warm fold on selected rows with its archived scaler."""
    key = str(year)
    need(type(year) in (int, str) and key in {str(y) for y in links.baseline.YEARS}
         and Path(warm["plan"]["path"]) == PLAN
         and warm["source_unchanged"] is True and warm["test_data_used"] is warm["native_training"] is False,
         "EXACT_FROZEN_WARM_FOLD")
    need(isinstance(X, np.ndarray) and X.ndim == 2 and X.dtype == np.float32 and X.flags.c_contiguous
         and list(X.shape) == warm["matrix_shape"]
         and isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.dtype == np.int64
         and len(rows) > 0 and 0 <= rows[0] <= rows[-1] < len(X)
         and np.all(rows[1:] > rows[:-1]), "EXACT_FROZEN_FOLD_ROW_SUBSET")

    fold = warm["scores"]["folds"][key]
    fit, stats, scores = (fold[name] for name in ("fit", "fit_normalization", "scores"))
    start, stop = links._axis(int(key))
    heads = fit["heads"]
    width = X.shape[1]
    need(scores["year"] == key and scores["test_data_used"] is False
         and scores["fit_end_exclusive_ns"] == start - links.PURGE_NS
         and scores["score_start_ns"] == start and scores["score_end_exclusive_ns"] == stop - links.PURGE_NS
         and 0 < stats["fit_rows"] == fit["fit_rows"] == scores["fit_rows"] <= len(X)
         and fit["feature_width"] == width and fit["solver"] == optimizer.solver_contract()
         and fit["converged"] is fit["optimizer_success"] is True and fit["optimizer_status"] == 0
         and fit["certificate_status"] == "COMPLETE" and np.isfinite(fit["certified_objective"])
         and set(heads) == set(scores["targets"]) == set(links.TIMEFRAMES)
         and all(head["converged"] is head["gradient_certificate_passed"] is True
                 and 0 <= head["normalized_gradient_inf_norm"] <= optimizer.GRADIENT_TOLERANCE
                 for head in heads.values()), "CERTIFIED_FROZEN_FOLD_FIT")
    mean, scale = (np.asarray(stats[name], dtype=np.float64) for name in ("mean", "scale"))
    coefficients = starts[key]
    shape = (width, len(links.TIMEFRAMES))
    need(mean.shape == scale.shape == (width,) and np.isfinite(mean).all()
         and np.isfinite(scale).all() and np.all(scale > 0)
         and isinstance(coefficients, np.ndarray) and coefficients.dtype == np.float64
         and coefficients.shape == shape and np.isfinite(coefficients).all()
         and np.array_equal(coefficients, np.asarray(fold["coefficients"], dtype=np.float64)),
         "FROZEN_FOLD_SCALER_AND_COEFFICIENTS")

    scaler = SimpleNamespace(mean_=mean, scale_=scale)
    output = np.empty((len(rows), shape[1]), dtype=np.float64)
    for row in range(0, len(rows), MODEL_CHUNK):
        take = slice(row, row + MODEL_CHUNK)
        view = _standardize(X, rows[take], scaler)
        zero = np.zeros((len(view), shape[1]), dtype=np.float64)
        output[take] = optimizer.predict_residual(view, zero, coefficients)
    return output


def _compare_fold(scored, previous, coefficients, initial, witness):
    cold_scores = previous["scores"]
    need(all(v == cold_scores[k] for k, v in scored.items() if k != "targets")
         and set(scored["targets"]) == set(cold_scores["targets"]) == set(links.TIMEFRAMES),
         "MATCHED_FOLD_BOUNDARIES")
    changes = {}
    for tf, fresh in scored["targets"].items():
        old = cold_scores["targets"][tf]
        need(fresh["support"] == old["support"]
             and all(fresh["arms"][k] == old["arms"][k] for k in ("prior", "persistence", "newton"))
             and fresh["arms"]["candidate"]["activity"] == old["arms"]["candidate"]["activity"],
             "MATCHED_FASIT_AND_CONTROLS:" + tf)
        changes[tf] = {key: fresh["arms"]["candidate"]["side"][key] - old["arms"]["candidate"]["side"][key]
                       for key in state_fit.estimator.SIDE_METRICS}
        if tf == "H4":
            for metric, prior_units in old["dependence_sensitivity_vs_newton"].items():
                units = fresh["dependence_sensitivity_vs_newton"][metric]
                need(set(units) == {*prior_units, "four_hour_UTC_issuance_block"}
                     and all(units[k]["units"] == v["units"] and
                             units[k]["max_known_rows_per_unit"] == v["max_known_rows_per_unit"]
                             for k, v in prior_units.items()),
                     "H4_PREVIOUS_UNITS_AND_NEW_FOUR_HOUR_UNITS")
    objective = witness["certified_objective"]
    return {"certified_train_objective_change": None if objective is None else objective - previous["fit"]["certified_objective"],
            "max_absolute_coefficient_change": float(np.max(np.abs(coefficients - initial))),
            "side_score_changes_warm_minus_cold": changes, "identical_fasits_and_controls": True}


def score_folds(X, labels, frozen, cold, starts):
    folds, convergence = {}, {}
    for year in links.baseline.YEARS:
        key = str(year)
        started = time.monotonic()
        bound = review.bound_fold(labels, frozen, year)
        fit_rows, score_rows = (bound[name] for name in ("fit", "score"))
        scaler = _scaler(X, fit_rows)
        previous = cold["scores"]["folds"][key]
        normalization = {"fit_rows": len(fit_rows), "mean": scaler.mean_.tolist(),
                         "scale": scaler.scale_.tolist(),
                         "constant_coordinates": int(np.count_nonzero(scaler.var_ == 0))}
        need(host.encoded(normalization) == host.encoded(previous["fit_normalization"]),
             "IDENTICAL_PREFIX_NORMALIZATION:" + key)
        initial = starts[key]
        fit_X = np.empty((len(fit_rows), X.shape[1]), dtype=np.float32)
        for chunk in range(0, len(fit_rows), MODEL_CHUNK):
            span = slice(chunk, chunk+MODEL_CHUNK)
            fit_X[span] = _standardize(X, fit_rows[span], scaler)
        coefficients, witness = optimizer.fit_residual(
            fit_X, bound["fit_offset"], bound["fit_y"], bound["fit_known"],
            initial_coefficients=initial)
        need(witness["initialization"]["coefficients_sha256"] == optimizer.coefficient_sha256(initial),
             "EXACT_WARM_COEFFICIENTS:" + key)
        del fit_X
        residual = np.empty((len(score_rows), len(links.TIMEFRAMES)), dtype=np.float64)
        for i in range(0, len(score_rows), MODEL_CHUNK):
            span = slice(i, i+MODEL_CHUNK)
            view = _standardize(X, score_rows[span], scaler)
            zero = np.zeros((len(view), len(links.TIMEFRAMES)), dtype=np.float64)
            residual[span] = optimizer.predict_residual(view, zero, coefficients)
        scored = review.score_feature_fold(labels, frozen, year, residual)
        comparison = _compare_fold(scored, previous, coefficients, initial, witness)
        folds[key] = {"scores": scored, "fit": witness, "coefficients": coefficients.tolist(),
                      "fit_normalization": normalization, "matched_cold": comparison,
                      "seconds": time.monotonic() - started}
        convergence[key] = {tf: bool(witness["optimizer_success"] and h["converged"])
                            for tf, h in witness["heads"].items()}
        print(json.dumps({"fold_complete": key, "seconds": folds[key]["seconds"],
                          "converged": convergence[key]}, sort_keys=True), flush=True)
    decision = review.qualify_feature_scores({k: v["scores"] for k, v in folds.items()}, convergence)
    return {"folds": folds, "decision": decision}


def run(binding, preflight):
    p, policy, cert, cold, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                       build_expected_plan=build_plan)
    _, _, layout = features.validate_feature_metadata(p["target_inputs"])
    need(len(layout["names"]) == 2947 and layout["snapshot_width"] == 1378, "EXACT_METADATA_FEATURE_AXIS")
    for label, ref in p["cold_archives"].items():
        shared.archive_verified(ref, p["cold_plan"], label, name=COLD_NAME)
    starts = _parent_coefficients(cold, layout)
    initial_digests = {year: optimizer.coefficient_sha256(coef) for year, coef in starts.items()}
    frozen = host.read(p["frozen_state_result"])
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap,
                "feature_width": len(layout["names"]), "clock_widths": layout["windows"],
                "cold_result": p["parent_result"],
                "warm_initial_sha256": initial_digests}
    proof = host.read(host.read(policy)[KEY]["preflight"])
    need(proof["cold_result"] == COLD_RESULT and proof["warm_initial_sha256"] == initial_digests,
         "UNCHANGED_PREFLIGHT_WARM_INPUTS")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap,
                                               "warm_initial_sha256": initial_digests})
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
        need(list(X.shape) == cold["matrix_shape"]
             and host.encoded(geometry) == host.encoded(cold["geometry"]), "EXACT_FEATURE_MATRIX_AND_GEOMETRY")
        feature_seconds = time.monotonic() - began
        print(json.dumps({"features_ready": geometry.get("feature_count", X.shape[1]),
                          "rows": X.shape[0], "seconds": feature_seconds}), flush=True)
        scores = score_folds(X, a, frozen, cold, starts)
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
                need(all(ref in refs["refs"] for ref in SOURCE_COMPARATORS),
                     "ARCHIVE_FROZEN_COMPARATORS")
            value = shared.archive_phase(args.phase, binding, refs["refs"], boot_context=BOOT)
        else:
            value = authority.boot_phase(args.phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                         host.git("rev-parse", "HEAD"), cap, context=BOOT)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

