"""One bounded, reboot-qualified CPU research comparison on the H1 state law."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time

from gx1.audit import native_m5_h1_linear_host_v1 as host
from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as data
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

NAME = host.NAME
POLICY_KEY = host.POLICY_KEY
STAGE = NAME.lower()
EVIDENCE = host.EVIDENCE
ROOT = EVIDENCE / NAME
PLAN_PATH = host.PLAN_PATH
SCOPE_PATH = EVIDENCE / (NAME + "_SCOPE.json")
PLAN = "gx1_h1_dynamic_linear_cpu_research_v1"
MINUTE_NS = 60 * 10**9
DAY_NS = 1440 * MINUTE_NS
LEAD_NS = 60 * MINUTE_NS
DEADLINE = 1800
YEARS = (2023, 2024, 2025)
SOURCES = (
    "gx1/audit/native_m5_h1_dynamic_linear_campaign_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_data_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/audit/native_m5_price_fact_order_codex_identity_v1.py",
    "gx1/audit/build_native_m5_ta_feature_cache_v1.py",
    "gx1/contracts/market_state_native_m5_feature_inputs_v1.py",
    "gx1/contracts/market_state_native_m5_targets_v1.py",
    "gx1/contracts/entry_model_native_signal_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "gx1/contracts/immutable_event_authority_v1.py",
    "scripts/gx1_capped_run.sh",
    "GX1_RULES.md",
)
FLAGS = ("training_enabled", "native_training_enabled", "native_launch_authorized",
         "full_epoch_training_allowed", "full_val_allowed", "exit_training_and_evaluation_this_wave")


def need(condition, name):
    if not condition:
        raise ValueError("H1_DYNAMIC_LINEAR_" + name)


def source_refs():
    return {key: host.file_ref(host.REPO / key)["sha256"] for key in SOURCES}


def scope_document(commit):
    return {
        "schema_version": PLAN + "_scope",
        "name": NAME, "source_commit": commit, "source_owners": source_refs(), "inputs": data.input_refs(),
        "role": "offline_cpu_two_logistic_heads",
        "target": {"timeframe": "H1", "minutes": 60, "activity": "canonical_dynamic_activity",
                   "side": "canonical_state_up_given_known_active_direction",
                   "unknown": "independent_exact_masks"},
        "clock": {"fit_first_year": 2021, "score_years": list(YEARS), "score_end_exclusive": "2026-01-01",
                  "purge_minutes": 60, "fit_and_score_outcome_mature_before_end": True,
                  "pair_unit": "UTC_calendar_week_within_declared_year"},
        "features": "All bound raw snapshot fields for M5/M15/H1/H4/D1 with static categorical encoding and per-fold fit scaling",
        "model": {"kind": "two_L2_logistic_models", "regularization_C": 1.0, "balanced_classes": False},
        "decide": {"eligible_for_followup": "Both estimators converge and candidate wins the four "
                    "joint metrics (NLL/Brier lower and OPP/NED AP higher) plus greater "
                    "known-active side AUC against "
                    "both the fitted prior and the fitted persistence reference in each of three folds.",
                   "cohort": "same complete activity or active-direction support across arms",
                   "confidence": "UTC weeks used for descriptive paired proper-score breakdown. "
                    "No threshold or horizon selection on score rows."},
        "execution": {"class": "producer", "device": "cpu", "memory": "12G", "swap": "512M",
                      "threads": 1, "deadline_seconds": DEADLINE, "invocations": 1},
        "TEST_authorized": False, "native_training_authorized": False,
    }


def build_plan(scope_ref, source_qualification, boot):
    need(Path(scope_ref["path"]) == SCOPE_PATH and Path(source_qualification["path"]) == host.QUAL_PATH,
         "SCOPE_PATH")
    scope = host.read(scope_ref)
    q = host.read(source_qualification)
    need(scope == scope_document(scope["source_commit"]) and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["scope"] == scope_ref and q["source_commit"] == scope["source_commit"]
         and q["source_owners"] == scope["source_owners"] and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False, "EXACT_CLOSED_SOURCE_TESTS")
    return {**scope, "schema_version": PLAN + "_plan", "stage": STAGE, "output_root": str(ROOT),
            "scope": scope_ref, "source_qualification": source_qualification, "boot": boot}


def split_rows(issue_ns, year):
    import numpy as np
    need(year in YEARS, "REGISTERED_FOLD")
    first = int(np.datetime64("2021-01-01", "ns").astype(np.int64))
    start = int(np.datetime64(f"{year}-01-01", "ns").astype(np.int64))
    end = int(np.datetime64(f"{year+1}-01-01", "ns").astype(np.int64))
    fit = np.flatnonzero((issue_ns >= first) & (issue_ns < start - LEAD_NS))
    score = np.flatnonzero((issue_ns >= start) & (issue_ns < end - LEAD_NS))
    need(len(fit) > 0 and len(score) > 0 and issue_ns[fit[-1]] + LEAD_NS < issue_ns[score[0]]
         and issue_ns[score[-1]] + LEAD_NS < end, "STRICT_PREFIX_AND_LABEL_MATURITY")
    return fit, score, {"fit_first_ns": first, "fit_issue_end_exclusive_ns": start - LEAD_NS,
                        "score_start_ns": start, "score_issue_end_exclusive_ns": end - LEAD_NS,
                        "observation_end_exclusive_ns": end}


def _payload_guard(inputs):
    allowed = {value["path"] for value in inputs.values() if Path(value["path"]).suffix == ".npz"}
    counts = {}
    need(bool(allowed), "EXACT_ARCHIVES_DECLARED")

    def audit(event, args):
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = os.fsdecode(os.fspath(args[0]))
        if Path(path).suffix.lower() not in {".npz", ".npy", ".pt", ".parquet", ".safetensors"}:
            return
        flags = args[2] if len(args) >= 3 else 0
        forbidden = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        need(path in allowed and not (flags & forbidden), "SEALED_PAYLOAD_BOUNDARY:" + path)
        counts[path] = counts.get(path, 0) + 1
    sys.addaudithook(audit)
    return counts


def terminal_document(plan, claim, result=None, error=None):
    if error is None:
        return {"status": "COMPLETE", "exit_code": 0, "plan": plan, "claim": claim,
                "result": result, "source_unchanged": True, "test_data_used": False}
    return {"status": "FAILED_CONSUMED", "exit_code": 1, "plan": plan, "claim": claim,
            "error_type": type(error).__name__, "error": str(error),
            "source_unchanged": None, "test_data_used": False}


def inspect(binding, *, preflight):
    cap = require_capped_cpu_research_producer_execution()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path.cwd().resolve() == host.REPO, "CPU_CANONICAL_ENVIRONMENT")
    plan = host.read(binding, PLAN_PATH)
    need(plan == build_plan(plan["scope"], plan["source_qualification"], plan["boot"])
         and not ROOT.exists() and ROOT.resolve() == ROOT, "EXACT_FRESH_PLAN")
    need(host.git("branch", "--show-current") == "work/gx1-current"
         and host.git("rev-parse", "HEAD") == plan["source_commit"]
         and not set(host.git("diff", "--name-only", "HEAD").splitlines()) - {"NEXT_RUN_POLICY.json", "CURRENT_HANDOVER.md"}
         and not host.git("ls-files", "--others", "--exclude-standard"), "FROZEN_SOURCE")
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref)
    work = policy["current_work"]
    section = work["direction_low_adverse_work"]
    node = section[POLICY_KEY]
    gate = policy[STAGE]
    admitted = not preflight
    need(all(policy.get(key) is (admitted if key == "training_enabled" else False) for key in FLAGS)
         and node["plan"] == gate["plan"] == binding
         and node["scope"] == plan["scope"] and node["qualification"] == plan["source_qualification"]
         and node["boot"] == plan["boot"]
         and gate["status"] == ("PREPARED_NOT_ADMITTED" if preflight else "ADMITTED_ONE_USE")
         and gate["cpu_fit_authorized"] is admitted and gate["execution_authorized"] is admitted
         and all(gate[key] is False for key in ("TEST_authorized", "native_training_authorized", "relaunch_authorized"))
         and gate["max_invocations"] == 1 and gate["remaining_invocations"] == int(admitted)
         and gate["claimed_invocations"] == gate["completed_invocations"] == 0, "EXACT_ONE_USE_POLICY")
    if admitted:
        previous = host.read(gate["preflight"])
        need(previous["status"] == "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
             and previous["plan"] == binding and section["active_plan"] == work["active_plan"] == binding
             and section["active_stage"] == STAGE and section["prepared_plan"] is None, "BOUND_LIVE_PREFLIGHT")
    else:
        need(section["prepared_plan"] == binding and section["active_plan"] is work["active_plan"] is None,
             "CLOSED_PREFLIGHT_POLICY")
    host.require_archive(gate["SOURCE_backup"], binding, "SOURCE")
    data.validate_input_metadata(plan["inputs"])
    boot = host.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                     source_qualification=plan["source_qualification"])
    from gx1.audit import native_m5_h1_dynamic_linear_v1 as model
    import sklearn
    need(callable(model.fit_and_score_fold) and sklearn.__version__ == "1.7.2",
         "BOUND_CPU_FIT_ENTRYPOINT")
    return plan, policy_ref, cap, boot


def execute(plan, binding, policy_ref, cap, boot):
    import numpy as np
    from gx1.audit import native_m5_h1_dynamic_linear_v1 as model
    payload = _payload_guard(plan["inputs"])
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {
        "plan": binding, "policy": policy_ref, "role": "cpu_research", "pid": os.getpid(),
        "observed_utc": datetime.now(timezone.utc).isoformat(), "execution": cap,
    })
    began = time.monotonic()
    def deadline(_sig, _frame):
        raise TimeoutError("H1_CPU_RESEARCH_DEADLINE")
    old_handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(plan["execution"]["deadline_seconds"])
    try:
        source = data.load_data(plan["inputs"])
        expected = ("state_activity", "state_activity_known", "state_up", "state_direction_known",
                    "current_activity", "current_activity_known", "current_up", "current_direction_known")
        labels = {key: source[key] for key in expected}
        issue_ns = source["issue_ns"]
        need(np.all(issue_ns[1:] > issue_ns[:-1]) and issue_ns[-1] < int(np.datetime64("2026-01-01", "ns").astype(np.int64)),
             "PHYSICAL_TRAIN_ONLY")
        blocks = (issue_ns - 4 * DAY_NS) // (7 * DAY_NS)
        folds = {}
        for year in YEARS:
            fit, score, clock = split_rows(issue_ns, year)
            fold = model.fit_and_score_fold(source["X"], labels, fit, score, block_ids=blocks)
            folds[str(year)] = {**fold, "clock": clock, "fit_rows": len(fit), "score_rows": len(score)}
            print(json.dumps({"phase": "FOLD_COMPLETE", "year": year, "fit_rows": len(fit), "score_rows": len(score),
                              "elapsed_seconds": round(time.monotonic() - began, 2)}), flush=True)
        decision = decide(folds)
        need(host.file_ref(host.POLICY) == policy_ref and host.file_ref(PLAN_PATH) == binding
             and source_refs() == plan["source_owners"] and host.git("rev-parse", "HEAD") == plan["source_commit"],
             "SOURCE_POLICY_PLAN_BOOKENDS")
        host.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                  source_qualification=plan["source_qualification"])
        need(all(host.file_ref(Path(ref["path"])) == ref for ref in plan["inputs"].values()), "INPUT_BOOKENDS")
        outcome = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "scope": plan["target"], "source_unchanged": True,
            "sealed_input_payload_opens": payload, "data_evidence": source["evidence"], "folds": folds,
            "decision": decision, "elapsed_seconds": time.monotonic() - began, "test_data_used": False,
            "native_training_performed": False, "economic_edge_proven": False,
        })
        terminal = terminal_document(binding, claim, result=outcome)
    except BaseException as exc:
        host.publish(ROOT / "TERMINAL.json", terminal_document(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    host.publish(ROOT / "TERMINAL.json", terminal)
    return terminal


def decide(folds):
    need(set(folds) == {str(year) for year in YEARS}, "ALL_REGISTERED_YEARS")
    reviews = {}
    for year, fold in folds.items():
        arms = fold["arms"]
        candidate = arms["model"]
        comparisons = {}
        for name in ("prior", "persistence"):
            control = arms[name]
            cj, rj = candidate["joint"], control["joint"]
            beats = {
                "NLL": cj["NLL"] < rj["NLL"],
                "Brier": cj["Brier"] < rj["Brier"],
                "UP_AP": cj["one_vs_rest"]["UP"]["AP"] > rj["one_vs_rest"]["UP"]["AP"],
                "DOWN_AP": cj["one_vs_rest"]["DOWN"]["AP"] > rj["one_vs_rest"]["DOWN"]["AP"],
                "active_side_AUC": candidate["side"]["positive_AUC"] > control["side"]["positive_AUC"],
            }
            wins = {key: 0 for key in ("NLL", "Brier")}
            usable = 0
            for block in fold["blocks"]:
                left, right = (block["arms"][arm]["joint"] for arm in ("model", name))
                if left["NLL"] is None or right["NLL"] is None:
                    continue
                usable += 1
                for key in wins:
                    wins[key] += int(left[key] < right[key])
            comparisons[name] = {"beats": beats, "proper_score_weeks_won": wins, "comparable_weeks": usable}
        converged = all(fold["fit"][head]["converged"] for head in ("activity", "side"))
        reviews[year] = {"converged": converged, "comparisons": comparisons,
                         "pass": converged and all(all(arm["beats"].values()) for arm in comparisons.values())}
    passes = all(review["pass"] for review in reviews.values())
    return {"all_predeclared_gates_passed": passes, "by_score_year": reviews,
            "verdict": ("QUALIFIED_H1_DEVELOPMENT_READOUT" if passes else
                        "NO_STABLE_H1_GAIN_OVER_PRIOR_AND_PERSISTENCE")}


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    binding = {"path": str(args.plan_json), "sha256": args.plan_sha256}
    plan, policy_ref, cap, boot = inspect(binding, preflight=args.preflight)
    if args.preflight:
        report = {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL", "plan": binding, "execution": cap}
    else:
        report = execute(plan, binding, policy_ref, cap, boot)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
