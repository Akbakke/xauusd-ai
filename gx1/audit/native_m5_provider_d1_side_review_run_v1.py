"""One capped, one-use replay of the archived provider D1 forecasts."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

from gx1.audit import native_m5_provider_d1_probability_v1 as history
from gx1.audit import native_m5_provider_d1_side_review_v1 as review
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

host, shared, authority = history.host, history.shared, history.authority
NAME = "M5_PROVIDER_D1_SIDE_REVIEW_20261214_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"


def require(condition, detail):
    if not condition:
        raise ValueError("PROVIDER_D1_SIDE_REVIEW_" + detail)


def plan_document():
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    qualification = host.file_ref(QUALIFICATION)
    quality = host.read(qualification, QUALIFICATION)
    require(quality["source_commit"] == commit and quality["focused_cases_passed"] > 0
            and quality["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    sources = tuple(dict.fromkeys((*review.SOURCES, Path(__file__).relative_to(host.REPO).as_posix(),
                                  "scripts/gx1_capped_run.sh", "gx1/contracts/gx1_capped_execution_v1.py")))
    parent = host.read(review.PARENT_REFS["plan"])
    return {
        "schema_version": KEY, "source_commit": commit, "source_qualification": qualification,
        "sources": [host.file_ref(host.REPO / name) for name in sources],
        "parent": review.PARENT_REFS, "payloads": review.payload_refs(parent),
        "historical_periods": parent["historical_periods"], "later_periods": parent["later_periods"],
        "scope": "Exactly replay 002 on matched outcomes and forecasts; decompose side Brier and NLL versus prior and persistence by issue and equal provider bar; compare ranking and support.",
        "decision": "Descriptive diagnosis. No fit, fitted recalibration, selection, export of row forecasts or TEST.",
        "deadline_seconds": 240, "class": "producer", "memory": "12G", "swap": "512M",
        "fit_authorized": False, "TEST_authorized": False, "maximum_invocations": 1,
    }


def validate_policy(policy, plan, binding, preflight):
    work = policy["current_work"]
    active = work["direction_low_adverse_work"]
    gate = policy[KEY]
    parent = policy[history.KEY]
    require(all(policy[k] is False for k in history.links.baseline.FLAGS)
            and active["TEST_authorized"] is False
            and parent["status"] == "COMPLETE_CONSUMED"
            and all(parent[k] == plan["parent"][k] for k in ("plan", "terminal", "result"))
            and work["latest_terminal"] == parent["terminal"]
            and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False
            and gate["plan"] == binding and gate["execution_authorized"] is not preflight
            and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
            and gate["remaining_invocations"] == int(not preflight), "EXACT_CLOSED_FIT_POLICY")
    for status in (work, active):
        require(status["prepared_plan"] == (binding if preflight else None)
                and status["active_plan"] == (None if preflight else binding)
                and status["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def operation(binding, preflight):
    cap = require_capped_cpu_research_producer_execution()
    require(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENVIRONMENT")
    plan = host.read(binding, PLAN)
    require(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy_ref), plan, binding, preflight)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    prepared = review.preflight()
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    proof = host.read(gate["preflight"], PREFLIGHT)
    require(proof["status"] == PREFLIGHT_PASS and proof["plan"] == binding, "EXACT_PREFLIGHT")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap})
    start = time.monotonic()
    terminal_document = history.links.baseline.terminal_document

    def timeout(_sig, _frame):
        raise TimeoutError("PROVIDER_D1_SIDE_REVIEW_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        result = review.replay(prepared)
        require(result["test_data_used"] is False and result["fit_calls"] == 0, "FROZEN_REPLAY_ONLY")
        require(plan == plan_document() and host.file_ref(host.POLICY) == policy_ref, "FROZEN_PLAN_AND_POLICY")
        ref = host.publish(ROOT / "RESULT.json", {**result, "plan": binding, "claim": claim,
                                                 "seconds": time.monotonic() - start})
        terminal = terminal_document(binding, claim, result=ref)
    except BaseException as error:
        host.publish(ROOT / "TERMINAL.json", terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    require(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], *plan["sources"], *plan["parent"].values()]
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        terminal = host.read(term)
        require(terminal["plan"] == binding and terminal["test_data_used"] is False
                and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"), "EXACT_TERMINAL")
        policy = host.read(terminal["claim"])["policy"]
        require(host.file_ref(host.POLICY) == policy, "EXACT_CLAIM_POLICY")
        refs = [binding, term, terminal["claim"], policy, host.file_ref(PREFLIGHT), host.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {host.typed(ref): ref for ref in refs}
    return authority.write_local_archive(NAME, KEY, label, binding, members, paths=shared.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    ref = {"path": str(PLAN), "sha256": args.sha256}
    result = archive_phase(ref, args.phase) if args.phase.isupper() else operation(ref, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
