"""One matched context-pair fit over immutable genuine five-timeframe forecasts."""

import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from gx1.audit import native_m5_five_tf_context_interaction_model_v1 as estimator
from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature_fit
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later

host, authority = feature_fit.host, feature_fit.authority
links, shared = feature_fit.links, feature_fit.shared
features, review = feature_fit.features, feature_fit.review
BOOT = authority.FIVE_TF_INTERACTION_BOOT
NAME = BOOT.name
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PARENT_RESULT = {"path": str(later.FEATURE_ROOT / "RESULT.json"),
                 "sha256": "fe203e5ee6d2fc830a922c61718a46db2f7e94bc75172bad937aeed08fe8b972"}
PARENT_PLAN = {"path": str(later.FEATURE_PLAN),
               "sha256": "2ebfacc55ffe62456a2b4ede7529e04b0d3e400c3d554ba319c6b0c4d9f06225"}
PARENT_ARCHIVES = {
    "SOURCE": {"path": str(later.archive_paths("SOURCE", feature=True)[2]),
               "sha256": "4f7b3c67d79dd3021125d5236f029e4bc13f84c96ca7eb650a3924a906a55933"},
    "FINAL": {"path": str(later.archive_paths("FINAL", feature=True)[2]),
              "sha256": "892495952049f6267dced391613b17d86e48779f500dc32b1ac30eed71aac83d"},
}
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_five_tf_context_interaction_v1.py",
    "gx1/audit/native_m5_five_tf_context_interaction_model_v1.py",
    *feature_fit.SOURCES, *later.LATER_SOURCE_OWNERS,
)))


def need(condition, detail):
    if not condition:
        raise ValueError("FIVE_TF_CONTEXT_INTERACTION_" + detail)


def scope():
    prior_terminal, prior = host.read(BOOT.previous_terminal), host.read(PARENT_RESULT)
    prior_plan = host.read(PARENT_PLAN)
    warm_terminal, warm = host.read(later.WARM_TERMINAL), host.read(later.WARM_RESULT)
    warm_plan = host.read(warm_terminal["plan"], feature_fit.PLAN)
    need(prior_terminal["status"] == warm_terminal["status"] == "COMPLETE"
         and prior_terminal["result"] == PARENT_RESULT and prior_terminal["plan"] == prior["plan"] == PARENT_PLAN
         and warm_terminal["result"] == prior_plan["context_result"] == later.WARM_RESULT
         and warm_terminal["plan"] == warm["plan"] == prior_plan["warm_fit_plan"]
         and prior_plan["context_terminal"] == later.WARM_TERMINAL
         and prior_terminal["test_data_used"] is warm_terminal["test_data_used"] is warm["test_data_used"]
         is prior["test_data_used"] is False and prior["fit_calls"] == prior["model_forwards"] == 0
         and prior["scores"]["exact_archived_state_reference_replayed"] is True
         and prior["scores"]["passed_later_side_gate_by_timeframe"]["M5"] is True
         and warm["scores"]["decision"]["by_timeframe"]["M5"]["qualified"] is True,
         "EXACT_COMPLETED_QUALIFIED_FEATURE_PARENT")
    need(warm_plan["target_inputs"] == prior_plan["feature_inputs"] == links.data.input_refs()
         and warm_plan["frozen_state_result"] == feature_fit.MATCHED_STATE_RESULT
         and warm_plan["frozen_state_terminal"] == feature_fit.MATCHED_STATE_TERMINAL
         and warm_plan["years"] == list(links.baseline.YEARS)
         and all(fold["fit"]["converged"] for fold in warm["scores"]["folds"].values()),
         "EXACT_MATCHED_FROZEN_FEATURE_AND_TARGET_RECIPE")
    return {
        "schema_version": KEY, "role": "offline_cpu_matched_context_interaction_fit",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / path) for path in SOURCES],
        "postmortem": PARENT_RESULT, "postmortem_terminal": BOOT.previous_terminal,
        "parent_result": PARENT_RESULT, "parent_terminal": BOOT.previous_terminal,
        "later_parent_plan": PARENT_PLAN, "later_parent_archives": PARENT_ARCHIVES,
        "feature_result": later.WARM_RESULT, "feature_terminal": later.WARM_TERMINAL,
        "feature_plan": warm["plan"], "feature_archives": later.WARM_ARCHIVES,
        "state_result": feature_fit.MATCHED_STATE_RESULT, "state_terminal": feature_fit.MATCHED_STATE_TERMINAL,
        "target_inputs": warm_plan["target_inputs"], "target_queries_minutes": warm_plan["target_queries_minutes"],
        "years": warm_plan["years"], "clock": warm_plan["clock"],
        "solver_contract": estimator.solver_contract(),
        "initialization": "Fixed additive offset: authentic frozen Newton logit plus its own genuine feature residual trained on the same fold prefix. Fixed probability of activity, QUIET and all target masks. No original coefficient or normalizer updates.",
        "contrast": "Six pairs of the four non-target timeframes in every target head. Four products per pair of known signed side and observed activity. Remove their fit-only projection on additive state terms within observed support. Fit only pair coefficients, with masked outcomes and no intercept. Separate provider D1 law retained.",
        "decision": "Require strict side log loss, Brier, AUC and both side AP gains vs prior, persistence, frozen Newton and frozen genuine features in each year, with F64-certified convergence. Later DEV is referenced as motivation only. No later score or selection in this fit.",
        "bounds": warm_plan["bounds"], "deadline_seconds": warm_plan["deadline_seconds"],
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


def archive_paths(label):
    return shared.archive_paths(label, name=NAME)


def archive_verified(ref, plan, label):
    shared.archive_verified(ref, plan, label, name=NAME)


def comparators(plan):
    return (plan["later_parent_plan"], *plan["later_parent_archives"].values(), plan["feature_plan"],
            plan["feature_result"], plan["feature_terminal"], *plan["feature_archives"].values(),
            plan["state_result"], plan["state_terminal"])


def score_folds(X, labels, frozen_state, warm, starts):
    codes = estimator.state_codes(labels)
    folds, convergence = {}, {}
    for year in links.baseline.YEARS:
        key = str(year)
        began = time.monotonic()
        bound = review.bound_fold(labels, frozen_state, year)
        fit, score = (bound[k] for k in ("fit", "score"))
        original = warm["scores"]["folds"][key]
        added = feature_fit.frozen_fold_feature_residual(X, fit, warm, starts, year)
        fit_offset = bound["fit_offset"] + added
        fitted = estimator.fit_interactions(codes[fit], fit_offset, bound["fit_y"], bound["fit_known"])
        feature_residual = feature_fit.frozen_fold_feature_residual(X, score, warm, starts, year)
        interaction = estimator.predict_interactions(codes[score], fitted)
        paired = review.score_interaction_fold(labels, frozen_state, original, year, feature_residual, interaction)
        convergence[key] = {tf: head["converged"] for tf, head in fitted["heads"].items()}
        folds[key] = {"scores": paired, "fit": fitted,
                      "seconds": time.monotonic() - began}
        print(json.dumps({"fold_complete": key, "seconds": folds[key]["seconds"],
                          "converged": convergence[key]}, sort_keys=True), flush=True)
    choice = review.qualify_interaction_scores({year: fold["scores"] for year, fold in folds.items()}, convergence)
    return {"folds": folds, "decision": choice}


def run(binding, preflight):
    plan, policy, cert, _, cap = shared.inspect_cpu_study(
        binding, preflight, boot_context=BOOT, build_expected_plan=build_plan)
    for label, ref in plan["later_parent_archives"].items():
        later.archive_ok(label, plan["later_parent_plan"], ref, feature=True)
    for label, ref in plan["feature_archives"].items():
        feature_fit.archive_verified(ref, plan["feature_plan"], label)
    warm = host.read(plan["feature_result"])
    state = host.read(plan["state_result"])
    _, _, layout = features.validate_feature_metadata(plan["target_inputs"])
    starts = feature_fit._parent_coefficients(warm, layout)
    digests = {year: feature_fit.optimizer.coefficient_sha256(coef) for year, coef in starts.items()}
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap,
                "feature_result": plan["feature_result"], "feature_coefficients_sha256": digests,
                "feature_width": len(layout["names"])}
    proof = host.read(host.read(policy)[KEY]["preflight"])
    need(proof["feature_coefficients_sha256"] == digests and proof["feature_result"] == plan["feature_result"],
         "EXACT_PREFLIGHT_FROZEN_FEATURES")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}

    def timeout(_signum, _frame):
        raise TimeoutError("FIVE_TF_CONTEXT_INTERACTION_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        payloads = {k: plan["target_inputs"][k] for k in ("direction_path_target_arrays", "feature_archive")}
        opens = links.baseline._payload_guard(payloads)
        labels = links.load_five_tf_data(plan["target_inputs"], cert)
        X, geometry = features.load_features(plan["target_inputs"], labels["issue_ns"], labels["source_rows"])
        need(list(X.shape) == warm["matrix_shape"] and X.dtype == np.float32 and X.flags.c_contiguous
             and host.encoded(geometry) == host.encoded(warm["geometry"]), "EXACT_MATCHED_FEATURE_MATRIX")
        extraction_seconds = time.monotonic() - began
        scores = score_folds(X, labels, state, warm, starts)
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        need(plan == build_plan(plan["scope"], plan["source_qualification"], plan["boot"])
             and host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
             and all(opens.get(ref["path"], 0) > 0 and host.file_ref(Path(ref["path"])) == ref
                     for ref in payloads.values()), "EXACT_INPUT_POLICY_AND_SOURCE_BOOKENDS")
        result = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "geometry": geometry, "scores": scores,
            "feature_seconds": extraction_seconds, "seconds": time.monotonic() - began,
            "payload_opens": opens, "later_data_scored": False, "test_data_used": False,
            "native_training": False, "native_model_forwards": 0, "source_unchanged": True, "economic_edge_proven": False,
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
            refs = host.read({"path": str(ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")),
                              "sha256": args.refs_sha256})
            need(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
            if args.phase == "SOURCE":
                need(all(ref in refs["refs"] for ref in comparators(host.read(binding, PLAN))),
                     "ARCHIVE_FROZEN_COMPARATORS")
            value = shared.archive_phase(args.phase, binding, refs["refs"], boot_context=BOOT)
        else:
            value = authority.boot_phase(args.phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                         host.git("rev-parse", "HEAD"), cap, context=BOOT)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
