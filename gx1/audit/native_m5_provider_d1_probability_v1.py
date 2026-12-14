"""Bar-balanced genuine five-timeframe probability study of the next full provider D1 bar."""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler

from gx1.audit import native_m5_d1_provider_support_v1 as truth
from gx1.audit import native_m5_five_tf_context_interaction_v1 as previous
from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature_fit
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_provider_d1_metrics_v1 as metrics
from gx1.audit import native_m5_provider_d1_model_v1 as estimator

host, authority = feature_fit.host, feature_fit.authority
links, shared = feature_fit.links, feature_fit.shared
features = feature_fit.features
BOOT = authority.PROVIDER_D1_BOOT
NAME = BOOT.name
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PARENT_RESULT = {"path": str(previous.ROOT / "RESULT.json"),
                 "sha256": "c15f7c30aecc646030b3b4bf79651b52a99217092e407c93fd7d17326c0c2559"}
PARENT_TERMINAL = authority.PROVIDER_D1_ABORTED_BOOT.previous_terminal
ABORTED_NAME = authority.PROVIDER_D1_ABORTED_BOOT.name
ABORTED_PLAN = {"path": str(host.EVIDENCE / (ABORTED_NAME + "_PLAN.json")),
                "sha256": "64cf090ba5b507531552ea4a96a6ee247d0707caa27816480762a0026e4c4503"}
ABORTED_FINAL = {"path": str(host.EVIDENCE / (ABORTED_NAME + "_FINAL.receipt.json")),
                 "sha256": "3a725724819ba62f29df0d0968ec201786e694bd3721dfca19fa6faf1d1c5d59"}
PARENT_PLAN = {"path": str(previous.PLAN),
               "sha256": "9358a04eabbdb2457f67f3e8879a3a34cae8a651b8eb4b85bea13c3d856acc6a"}
PARENT_ARCHIVES = {
    "SOURCE": {"path": str(previous.archive_paths("SOURCE")[2]),
               "sha256": "05d287965e8268f50ffae0253631408aa64e413868f9a999195204cb965000f9"},
    "FINAL": {"path": str(previous.archive_paths("FINAL")[2]),
              "sha256": "78564e911a50e305639e200effb74379a18ce52d05814f296ef4155723698034"},
}
COVERAGE = {"path": str(later.REVIEW_ROOT / "RESULT.json"),
            "sha256": "da0536f1ebafb5e09e3637a914c08b047a324a3cae125542ce5703e7023f9f4e"}
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_provider_d1_probability_v1.py",
    "gx1/audit/native_m5_provider_d1_model_v1.py",
    "gx1/audit/native_m5_provider_d1_metrics_v1.py",
    "gx1/audit/native_m5_d1_provider_support_v1.py",
    "gx1/contracts/native_future_state_provider_hlc_v1.py",
    *feature_fit.SOURCES, *later.LATER_SOURCE_OWNERS,
)))


def need(ok, detail):
    if not ok:
        raise ValueError("PROVIDER_D1_PROBABILITY_" + detail)


def scope():
    stopped = host.read(BOOT.previous_terminal)
    need(stopped["status"] == "FAILED_CONSUMED" and stopped["plan"] == ABORTED_PLAN
         and stopped["error"] == "PROVIDER_D1_PROBABILITY_MATURE_BAR_BALANCED_SCALER"
         and stopped["test_data_used"] is False, "EXACT_PRE_FIT_SCALER_FAILURE")
    terminal, parent = host.read(PARENT_TERMINAL), host.read(PARENT_RESULT)
    plan = host.read(PARENT_PLAN)
    coverage = host.read(COVERAGE)
    observed = coverage["scores"]["paired_D1_truth"]
    warm, warm_terminal = host.read(later.WARM_RESULT), host.read(later.WARM_TERMINAL)
    state_dev = host.read(later.REVIEW_PARENT_RESULT)
    need(terminal["status"] == warm_terminal["status"] == "COMPLETE"
         and terminal["result"] == PARENT_RESULT and terminal["plan"] == parent["plan"] == PARENT_PLAN
         and warm_terminal["result"] == later.WARM_RESULT == plan["feature_result"]
         and warm_terminal["plan"] == warm["plan"] == plan["feature_plan"]
         and plan["target_inputs"] == links.data.input_refs()
         and plan["years"] == list(links.baseline.YEARS)
         and terminal["test_data_used"] is parent["test_data_used"] is warm["test_data_used"]
         is coverage["test_data_used"] is state_dev["test_data_used"] is False
         and not any(t["qualified"] for t in parent["scores"]["decision"]["by_timeframe"].values())
         and all(r["rolling_24h"]["QUIET"] == 0
                 for role in observed.values() for r in role["by_score_period"].values())
         and all(r["provider_fully_future_bar"]["QUIET"] > 0 for r in observed["TRAIN"]["by_score_period"].values())
         and sum(r["provider_fully_future_bar"]["QUIET"] for r in observed["DEV"]["by_score_period"].values()) > 0,
         "EXACT_ROLLING_DIAGNOSIS_AND_PROVIDER_QUIET_SUPPORT")
    return {
        "schema_version": KEY, "role": "offline_cpu_bar_balanced_d1_provider_fit_and_frozen_later_score",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / name) for name in SOURCES],
        "postmortem": PARENT_RESULT, "postmortem_terminal": PARENT_TERMINAL,
        "parent_result": PARENT_RESULT, "parent_terminal": PARENT_TERMINAL,
        "aborted_plan": ABORTED_PLAN, "aborted_terminal": BOOT.previous_terminal, "aborted_final": ABORTED_FINAL,
        "scaler_input_dtype": "F64 for weighted partial_fit to preserve the canonical F64 bar weights",
        "parent_plan": PARENT_PLAN, "parent_archives": PARENT_ARCHIVES,
        "provider_coverage": COVERAGE, "feature_reference": later.WARM_RESULT,
        "feature_reference_terminal": later.WARM_TERMINAL,
        "later_state_reference": later.REVIEW_PARENT_RESULT, "later_state_terminal": later.REVIEW_PARENT_TERMINAL,
        "target_inputs": plan["target_inputs"], "provider_inputs": truth.provider_d1_inputs(),
        "later_inputs": later.later_inputs(), "later_axes": state_dev["data_coverage"],
        "historical_periods": list(links.baseline.YEARS), "later_periods": list(later.MONTHS),
        "fit_start_ns": links.data.FIT_START_NS,
        "maturity": "Keep the common 1440-minute issue cutoff. Independently require fully-future UTC22 provider validity strictly before the fit, year, or month boundary or retain an UNKNOWN label. Reproduce the archived paired provider class counts for each SCORE period.",
        "estimand": "Two heads on next full provider D1: P(ACTIVE), P(UP | known active side). Use all genuine M5/M15/H1/H4/D1 columns; keep the original rolling D1 law and forecasts separate.",
        "weights": "Fit and primary score each observed provider D1 bar at total weight one within each head's known support. Keep observations at their original issue. Fit-only scaling weights one per fully mature provider bar regardless of head mask. Issue-weight scores descriptive.",
        "references": "Per-head provider prefix weighted prior and own-current-D1 state persistence. Canonical one-equivalent-bar prior pseudo-count for each known state; UNKNOWN uses prior. Candidate is the same persistence logit plus a genuine-feature residual.",
        "solver_contract": estimator.solver_contract(),
        "decision": "Equal-bar ACT and active-side NLL/Brier/AUC/both AP strictly better than both provider references in each of three historical years and the pooled later five months, with both proper scores better in at least three later months per head per reference, all three fits converged. Joint three-class scores and issue weighting separately reported.",
        "frozen_later": "Score January–May 2026 using the 2025 fold only, fit through 2024. Fixed 2025 vintage regardless of historical results. No later fit, input normalization, calibration, model or threshold selection.",
        "bounds": plan["bounds"], "deadline_seconds": plan["deadline_seconds"],
        "TEST_authorized": False, "native_training_authorized": False,
    }


def build_plan(scope_ref, quality, boot):
    saved = host.read(scope_ref, SCOPE)
    report = host.read(quality, BOOT.qual_path)
    need(saved == scope() and report["scope"] == scope_ref and report["source_commit"] == saved["source_commit"]
         and report["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and report["cases_passed"] > 0 and report["real_models_or_data_loaded"] is False,
         "SOURCE_QUALIFIED")
    return {**saved, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def comparators(plan):
    return (plan["parent_plan"], *plan["parent_archives"].values(), plan["provider_coverage"],
            plan["aborted_plan"], plan["aborted_terminal"], plan["aborted_final"],
            plan["feature_reference"], plan["feature_reference_terminal"],
            plan["later_state_reference"], plan["later_state_terminal"])


def archive_paths(label):
    return shared.archive_paths(label, name=NAME)


def archive_verified(ref, plan, label):
    shared.archive_verified(ref, plan, label, name=NAME)


def _current_d1(arrays):
    source = feature_fit.state_fit.estimator.metrics
    return source._current_state({k: arrays[k][:, truth.D1] for k in source._LABELS if k.startswith("current_")})


def _scale_fit(X, fit, weights):
    scaler = StandardScaler()
    batch = feature_fit.MODEL_CHUNK
    for start in range(0, len(fit), batch):
        span = slice(start, start + batch)
        scaler.partial_fit(X[fit[span]].astype(np.float64), sample_weight=weights[span])
    need(np.isclose(scaler.n_samples_seen_, weights.sum(), rtol=1e-12, atol=0.0)
         and np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all() and np.all(scaler.scale_ > 0),
         "MATURE_BAR_BALANCED_SCALER")
    return scaler


def fit_one(X, own, window):
    rows = window["rows"]
    mature = window["mature"]
    idx = rows[mature]
    all_weights = metrics.bar_weights(window["target_start_ns"], mature)
    references, labels, weights = metrics.fit_references(own[rows], window)
    _, offset = metrics.reference_logits(own[idx], references)
    scaler = _scale_fit(X, idx, all_weights[mature])
    batch = feature_fit.MODEL_CHUNK
    fit_X = np.empty((len(idx), X.shape[1]), dtype=np.float32)
    for i in range(0, len(idx), batch):
        span = slice(i, i + batch)
        fit_X[span] = feature_fit._standardize(X, idx[span], scaler)
    coefficients, witness = estimator.fit_provider(fit_X, offset, labels[mature], weights[mature])
    return {"fit_rows_common_cutoff": len(rows), "fit_rows_provider_mature": len(idx),
            "fit_provider_bars": int(np.unique(window["target_start_ns"][mature]).size),
            "references": references, "coefficients": coefficients.tolist(),
            "fit_normalization": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
            "solver": witness}


def predict_one(X, own, window, frozen):
    rows = window["rows"]
    base, persist = metrics.reference_logits(own[rows], frozen["references"])
    coefficient = np.array(frozen["coefficients"], dtype=np.float64)
    mean, scale = (np.array(frozen["fit_normalization"][k], dtype=np.float64) for k in ("mean", "scale"))
    need(mean.shape == scale.shape == (X.shape[1],) and np.isfinite(mean).all()
         and np.isfinite(scale).all() and np.all(scale > 0), "FROZEN_SCALER")
    scaler = SimpleNamespace(mean_=mean, scale_=scale)
    result = np.empty_like(persist)
    width = feature_fit.MODEL_CHUNK
    for start in range(0, len(rows), width):
        span = slice(start, start + width)
        standardized = feature_fit._standardize(X, rows[span], scaler)
        result[span] = estimator.predict_provider(standardized, persist[span], coefficient)
    return {"prior": base, "persistence": persist, "candidate": result}


def score_one(X, own, window, frozen):
    return metrics.score_provider(window, predict_one(X, own, window, frozen))


def _coverage_guard(window, saved):
    classes = truth._state_labels(*(window[k] for k in ("activity", "activity_known", "side_up", "side_known")))
    ready = window["mature"]
    need(len(window["rows"]) == saved["matched_issue_rows"]
         and int(ready.sum()) == saved["provider_bars_mature_inside_same_fold"]
         and len(np.unique(window["target_start_ns"][ready])) == saved["unique_mature_fully_future_provider_bars"]
         and truth._counts(classes) == saved["provider_fully_future_bar"], "EXACT_PAIRED_PROVIDER_EVIDENCE")


def historical_fit(X, arrays, aligned, coverage):
    issue, own = arrays["issue_ns"], _current_d1(arrays)
    fits, scores = {}, {}
    for year in links.baseline.YEARS:
        key = str(year)
        begin = time.monotonic()
        start, stop = links._axis(year)
        fit = truth.provider_fold_slice(issue, aligned, links.data.FIT_START_NS, start)
        fitted = fit_one(X, own, fit)
        del fit
        check = truth.provider_fold_slice(issue, aligned, start, stop)
        _coverage_guard(check, coverage[key])
        scores[key] = score_one(X, own, check, fitted)
        fitted.update(fit_validity_end_exclusive_ns=start, score_start_ns=start,
                      score_validity_end_exclusive_ns=stop, seconds=time.monotonic() - begin)
        fits[key] = fitted
        print(json.dumps({"fold": key, "seconds": fitted["seconds"],
                          "optimizer": fitted["solver"]["converged"]}, sort_keys=True), flush=True)
    return fits, scores


def later_windows(arrays, aligned, coverage):
    issue = arrays["issue_ns"]
    months = {}
    for key, (start, stop) in truth.provider_score_windows("DEV").items():
        check = truth.provider_fold_slice(issue, aligned, start, stop)
        _coverage_guard(check, coverage[key])
        months[key] = check
    windows = list(months.values())
    # Concatenate independently mature months. No day can contribute
    # outcomes to a month whose provider validity is beyond its cutoff.
    pooled = {key: np.concatenate([month[key] for month in windows]) for key in windows[0]}
    need(np.array_equal(pooled["rows"], np.flatnonzero(arrays["score_mature"])), "EXACT_POOLED_LATER_ISSUES")
    need(sum(len(o["rows"]) for o in windows) == len(pooled["rows"])
         and len(np.unique(pooled["target_start_ns"][pooled["mature"]]))
         == sum(len(np.unique(t["target_start_ns"][t["mature"]])) for t in windows),
         "DISJOINT_MATURE_LATER_PROVIDER_BARS")
    return months, pooled


def score_later(X, arrays, aligned, coverage, frozen):
    own = _current_d1(arrays)
    windows, pooled = later_windows(arrays, aligned, coverage)
    months = {key: score_one(X, own, window, frozen) for key, window in windows.items()}
    return {"monthly": months, "pooled": score_one(X, own, pooled, frozen)}


def run(binding, preflight):
    plan, policy, cert, _, cap = shared.inspect_cpu_study(
        binding, preflight, boot_context=BOOT, build_expected_plan=build_plan)
    for phase, ref in plan["parent_archives"].items():
        previous.archive_verified(ref, plan["parent_plan"], phase)
    shared.archive_verified(plan["aborted_final"], plan["aborted_plan"], "FINAL", name=ABORTED_NAME)
    provider_meta = {role: truth.validate_provider_d1_inputs(refs, role)
                     for role, refs in plan["provider_inputs"].items()}
    later_meta = later.validate_later_inputs(plan["later_inputs"])
    _, _, layout = features.validate_feature_metadata(plan["target_inputs"])
    feature_reference = host.read(plan["feature_reference"])
    need(list(layout["names"]) == feature_reference["geometry"]["feature_columns"],
         "EXACT_GENUINE_FIVE_TF_FEATURE_AXIS")
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap,
                "feature_width": len(layout["names"]), "TRAIN_PROVIDER_ROWS": provider_meta["TRAIN"]["rows"],
                "DEV_PROVIDER_ROWS": provider_meta["DEV"]["rows"], "frozen_later_months": plan["later_periods"]}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}

    def timeout(_sig, _frame):
        raise TimeoutError("PROVIDER_D1_PROBABILITY_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        payloads = {k: plan["target_inputs"][k] for k in ("direction_path_target_arrays", "feature_archive")}
        payloads.update({role: refs["arrays"] for role, refs in plan["provider_inputs"].items()})
        payloads["later_tape"] = plan["later_inputs"]["raw_tape"]
        opens = links.baseline._payload_guard(payloads)
        paired = host.read(plan["provider_coverage"])["scores"]["paired_D1_truth"]
        training = links.load_five_tf_data(plan["target_inputs"], cert)
        bound_train = truth.bind_provider_d1("TRAIN", training, truth.load_provider_d1(
            plan["provider_inputs"]["TRAIN"], "TRAIN", provider_meta["TRAIN"]))
        train_X, train_geometry = features.load_features(plan["target_inputs"], training["issue_ns"], training["source_rows"])
        need(host.encoded(train_geometry) == host.encoded(feature_reference["geometry"]),
             "EXACT_MATCHED_TRAIN_FEATURES")
        train_import_seconds = time.monotonic() - began
        fits, historical = historical_fit(train_X, training, bound_train, paired["TRAIN"]["by_score_period"])
        del train_X, training, bound_train
        frozen_bytes = host.encoded(fits["2025"])
        frozen = json.loads(frozen_bytes)
        need(frozen["fit_validity_end_exclusive_ns"] == links._axis(2025)[0], "FIXED_2025_FOLD_VINTAGE")
        started_later = time.monotonic()
        dev, dev_axis = later.load_later_labels(plan["later_inputs"], later_meta, all_timeframes=True)
        need(dev_axis == plan["later_axes"], "EXACT_LATER_AXES")
        bound_dev = truth.bind_provider_d1("DEV", dev, truth.load_provider_d1(
            plan["provider_inputs"]["DEV"], "DEV", provider_meta["DEV"]))
        dev_X, dev_geometry = features.load_features(plan["target_inputs"], dev["issue_ns"], dev["source_rows"], later=True)
        dev_scores = score_later(dev_X, dev, bound_dev, paired["DEV"]["by_score_period"], frozen)
        decision = metrics.qualify_provider(historical, dev_scores)
        converged = all(item["solver"]["converged"] for item in fits.values())
        decision.update(all_historical_fits_converged=converged, qualified=converged and decision["winner"])
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        need(host.encoded(frozen) == frozen_bytes and plan == build_plan(plan["scope"], plan["source_qualification"], plan["boot"])
             and host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
             and all(opens.get(ref["path"], 0) > 0 and host.file_ref(Path(ref["path"])) == ref
                     for ref in payloads.values()), "SAME_FROZEN_FIT_PAYLOAD_AND_SOURCE")
        report = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "fits": fits, "historical": historical, "later": dev_scores,
            "decision": decision, "frozen_2025_fold_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
            "train_geometry": train_geometry, "later_geometry": dev_geometry, "train_import_seconds": train_import_seconds,
            "later_seconds": time.monotonic() - started_later, "seconds": time.monotonic() - began,
            "payload_opens": opens, "fit_calls": len(fits), "later_fit_calls": 0, "test_data_used": False,
            "native_training": False, "native_model_forwards": 0, "source_unchanged": True, "economic_edge_proven": False,
        })
        terminal.update(status="COMPLETE", result=report, exit_code=0, source_unchanged=True)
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
            refs = host.read({"path": str(ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")),
                              "sha256": args.refs_sha256})
            need(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
            if args.phase == "SOURCE":
                need(all(ref in refs["refs"] for ref in comparators(host.read(binding, PLAN))),
                     "ARCHIVE_PROVENANCE")
            value = shared.archive_phase(args.phase, binding, refs["refs"], boot_context=BOOT)
        else:
            value = authority.boot_phase(args.phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                         host.git("rev-parse", "HEAD"), cap, context=BOOT)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
