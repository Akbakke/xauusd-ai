"""One-use CPU audit of archived TRAIN and reused DEV support and outcome rates."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_turn_quiet_loss_attribution_run_v1 as attribution
from gx1.audit import native_m5_turn_quiet_support_shift_v1 as shift


h, readout, archives = attribution.host, attribution.readout, attribution.shared
NAME = "M5_FROZEN_TURN_QUIET_SUPPORT_SHIFT_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PARITY = "m5_frozen_turn_issue_parity_20261214_001"
PARITY_FINAL_SHA = "601f30cd2df35c496d014b74c4295d35d448624777bbbc9ee12da2f4a7fa541f"
ATTRIBUTION = attribution.replay.ref(attribution.NAME + "/TERMINAL.json",
    "f9aa9b63e347256c675f649bd0c1874d987f42831ed6c585860642b4f9315456")
ATTRIBUTION_FINAL = attribution.replay.ref(attribution.NAME + "_FINAL.receipt.json",
    "0234c03a8587b53fa6c9dc54a66b7b3e49098546f1fffc1bd95ace2fd11b85e4")
SOURCES = (
    "gx1/audit/native_m5_turn_quiet_support_shift_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_support_shift_v1.py",
    "tests/test_native_m5_turn_quiet_support_shift_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "gx1/audit/native_m5_turn_quiet_loss_attribution_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
)


def need(ok, reason):
    if not ok:
        raise ValueError("FROZEN_SUPPORT_SHIFT_" + reason)


def plan_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qualification_ref = h.file_ref(QUALIFICATION)
    qualification = h.read(qualification_ref, QUALIFICATION)
    need(qualification["source_commit"] == commit and qualification["focused_cases_passed"] > 0
         and qualification["row_payload_opens"] == 0, "EXACT_FOCUSED_TEST_QUALIFICATION")
    end = h.read(ATTRIBUTION)
    owner = h.read(ATTRIBUTION_FINAL)
    readout_end = h.read(attribution.PARENT_TERMINAL)
    readout_owner = h.read(attribution.PARENT_FINAL)
    need(end["status"] == readout_end["status"] == "COMPLETE"
         and end["test_data_used"] is readout_end["test_data_used"] is False
         and end["exit_code"] == readout_end["exit_code"] == 0
         and owner["plan"] == end["plan"] and readout_owner["plan"] == readout_end["plan"],
         "EXACT_TWO_PREDECESSORS")
    refs = {"attribution": end["result"], "frozen_prefix": attribution.FROZEN_FIT}
    for receipt, label in ((owner, "attribution"), (readout_owner, "frozen_prefix")):
        members = h.read(receipt["manifest"])["members"]
        need(sum(all(item[k] == v for k, v in refs[label].items()) for item in members) == 1,
             "EXACT_ARCHIVE_MEMBER:" + label)
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qualification_ref, "sources": [h.file_ref(h.REPO / p) for p in SOURCES],
            "aggregate_inputs": refs, "attribution_FINAL": ATTRIBUTION_FINAL, "frozen_prefix_FINAL": attribution.PARENT_FINAL,
            "comparison": "The exact 2025 fit-prefix aggregates against January–May 2026 reused development aggregates. "
                          "Five timeframes, first turn and QUIET, all 288 leads pooled and the native lead.",
            "primary_diagnostic": "M15 QUIET and M15 first turn; decompose LATER minus TRAIN known-outcome frequency "
                                  "exactly into composition, within-cell frequency and exclusive support.",
            "execution": {"class": "audit", "memory": "4G", "swap": "512M"}, "maximum_invocations": 1,
            "row_payload_authorized": False, "fit_authorized": False, "TEST_authorized": False}


def validate_policy(policy, binding, preflight):
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    parent = policy[PARITY]
    gate = policy[KEY]
    need(all(policy[flag] is False for flag in h.FLAGS) and inner["TEST_authorized"] is False
         and parent["status"] == "COMPLETE_CONSUMED" and parent["terminal"] == work["latest_terminal"]
         and parent["FINAL_backup"]["sha256"] == PARITY_FINAL_SHA
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["remaining_invocations"] == int(not preflight) and gate["execution_authorized"] is not preflight
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["row_payload_authorized"]
         is gate["relaunch_authorized"] is False, "EXACT_AGGREGATES_ONLY_POLICY")
    for node in (work, inner):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def operation(binding, plan, preflight, cap):
    guard = readout.capture.payload_guard()
    policy = h.file_ref(h.POLICY)
    gate = validate_policy(h.read(policy), binding, preflight)
    archives.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_AND_ROW_PAYLOAD_CLOSED")
    if preflight:
        return h.publish(PREFLIGHT, {"status": "PASS_AGGREGATE_BINDINGS_NO_CLAIM", "plan": binding,
                                     "execution": cap, "row_payload_opens": 0})
    ready = h.read(gate["preflight"], PREFLIGHT)
    need(ready["status"] == "PASS_AGGREGATE_BINDINGS_NO_CLAIM" and ready["plan"] == binding, "EXACT_PREFLIGHT")
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    started = time.monotonic()
    try:
        refs = plan["aggregate_inputs"]
        prior = h.read(refs["attribution"])
        saved = h.read(refs["frozen_prefix"])
        cell = saved["fits"][readout.LAST]
        reference = cell["reference"]
        need(prior["historic_model_fit"] == refs["frozen_prefix"]
             and prior["exact_archived_proper_score_checks"] == 86700
             and prior["test_data_used"] is saved["test_data_used"] is reference["test_data_used"] is False
             and saved["frozen_vintage"] == readout.LAST and cell["fit_rows"] == 212508
             and reference["fit_axis"]["common_mature_issue_rows"] == cell["fit_rows"]
             and set(prior["months"]) == set(readout.later.MONTHS)
             and sum(month["rows"] for month in prior["months"].values()) == 28335,
             "EXACT_ARCHIVED_AGGREGATE_POPULATION")
        report = shift.analyze(reference, prior["months"])
        h.head_clear(plan["source_commit"])
        need(h.file_ref(h.POLICY) == policy and h.file_ref(PLAN) == binding and not guard["open_counts"]
             and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "EXACT_SCOPE_BOOKENDS")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "report": report,
            "train_issues": cell["fit_rows"], "later_issues": 28335, "row_payload_opens": 0, "fit_calls": 0,
            "native_forwards": 0, "test_data_used": False, "seconds": time.monotonic() - started})
        end = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    return h.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, plan, phase):
    refs = [binding, plan["source_qualification"], *plan["sources"], ATTRIBUTION, ATTRIBUTION_FINAL, attribution.PARENT_FINAL]
    if phase == "FINAL":
        terminal_ref = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(terminal_ref)
        claim = h.read(terminal["claim"])
        need(terminal["plan"] == binding and terminal["test_data_used"] is False
             and claim["policy"] == h.file_ref(h.POLICY), "EXACT_TERMINAL_AND_POLICY")
        gate = validate_policy(h.read(claim["policy"]), binding, False)
        refs = [binding, terminal_ref, terminal["claim"], claim["policy"], gate["preflight"],
                gate["SOURCE_backup"], h.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return readout.authority.write_local_archive(NAME, KEY, phase, binding, members, archives.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    cap = h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_AUDIT")
    plan = plan_document()
    if args.phase == "plan":
        need(args.plan_sha256 is None, "UNIQUE_PLAN_CREATION")
        result = h.publish(PLAN, plan)
    else:
        binding = {"path": str(PLAN), "sha256": args.plan_sha256}
        need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
        if args.phase in ("SOURCE", "FINAL"):
            result = archive_phase(binding, plan, args.phase)
        else:
            result = operation(binding, plan, args.phase == "preflight", cap)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
