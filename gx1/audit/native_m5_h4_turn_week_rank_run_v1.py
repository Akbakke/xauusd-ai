"""One-use cached H4 +240 first-turn rank audit on the exact reused development cohort."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_h4_turn_endpoint_run_v1 as parent
from gx1.audit import native_m5_h4_turn_week_rank_v1 as rank


h, readout, authority, shared = parent.h, parent.readout, parent.authority, parent.shared
NAME = "M5_FROZEN_H4_TURN_WEEK_RANK_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
DEADLINE = 180
PARENT = parent.side._refs(
    parent.NAME,
    "71223c1edceda911e1f825fdb22de1c9a861f1dc956c6793a2d9542a172ec0ab",
    "b6014b01e0ec063e1705cfe1e4907a43aebc4c66b1138fd3ea965e3b8e73db6e",
    "f26cfddd3bf129a1c0d28fc6322650cdf1762b73e4c834ee5399a50e3bbbc47c",
    "e1da8516e8d6212e855938632e4badabbc698dcd8d6170894672acc4c5ec5a96",
)
TARGET_ARRAY = parent.TARGET_ARRAY
ORDERED_ARRAY = parent.side._ref(
    "M5_FROZEN_NATIVE_SEQUENCE_CUDA_CACHE_20261214_002/REPRESENTATIONS/LATER_ORDERED.npy",
    "c617e5d074952c247eee913a3f9d98be16c5589892e216e98b69453770680911",
)
IDLE = authority.BootContext(NAME, PARENT["terminal"], parent.IDLE.previous_boot, KEY)
H4 = readout.scorer.TIMEFRAMES.index("H4")
SOURCES = (
    "gx1/audit/native_m5_h4_turn_week_rank_run_v1.py",
    "gx1/audit/native_m5_h4_turn_week_rank_v1.py",
    "tests/test_native_m5_h4_turn_week_rank_v1.py",
    "gx1/audit/native_m5_h4_turn_endpoint_run_v1.py",
    "gx1/audit/native_m5_h4_turn_endpoint_v1.py",
    "gx1/audit/native_m5_frozen_side_issue_bindings_v1.py",
    "gx1/audit/native_m5_turn_week_rank_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_loss_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_score_v1.py",
    "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
    "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_later_full_day_targets_run_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
)


def need(ok, detail):
    if not ok:
        raise ValueError("H4_TURN_WEEK_RANK_AUDIT_" + detail)


def input_metadata():
    """Authenticate the parent cohort, archived scores and fit without opening binary inputs."""
    info = parent.input_metadata()
    plan, result, _ = parent.side._completed(parent.NAME, PARENT)
    need(plan["collector"] == info["collector"] and plan["previous_boot"] == IDLE.previous_boot
         and plan["read_only_payloads"] == [TARGET_ARRAY] and plan["axis"] == result["axis"] == parent.AXIS
         and result["archive_marginal_checks"] == 30
         and result["fit_calls"] == result["native_forwards"] == 0, "EXACT_CONSUMED_LABEL_AUDIT")

    original = h.read(parent.TURN["plan"])
    refs = original["inputs"]
    capture = refs["capture"]
    descriptor = capture["representations"]["LATER"]["ordered"]
    frozen_ref = parent.turn.FROZEN_FIT
    fit = h.read(frozen_ref)
    need(info["turn"]["frozen_fit"] == frozen_ref
         and refs["later_target"] == TARGET_ARRAY
         and {key: capture["cohorts"]["LATER"][key] for key in parent.AXIS} == parent.AXIS
         and descriptor["file"] == ORDERED_ARRAY and descriptor["dtype"] == "<f4"
         and descriptor["shape"] == [parent.AXIS["rows"], len(readout.scorer.TIMEFRAMES), 128]
         and set(rank.LABEL_KEYS) <= set(info["target"]["target_archive"]["array_headers"])
         and readout.validate_frozen(fit, parent.TURN["plan"], refs), "EXACT_ORDERED_CAPTURE_AND_FROZEN_FIT")
    cell = fit["fits"][readout.LAST]
    head = cell["fit"]["fit"]["heads"]["turn_hazard"]["H4"]
    need(readout.LAST == "2025" and cell["fit_rows"] == 212_508
         and head["supported"] is head["gradient_certificate_passed"] is head["converged"] is True,
         "CERTIFIED_2025_H4_HEAD")
    return {**info, "capture": capture, "fit_cell": cell}


def plan_document(info):
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qref = h.file_ref(QUALIFICATION)
    evidence = h.read(qref, QUALIFICATION)
    need(evidence["source_commit"] == commit and evidence["cases_passed"] > 0
         and evidence["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and evidence["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {
        "name": NAME, "source_commit": commit, "qualification": qref,
        "sources": [h.file_ref(h.REPO / name) for name in SOURCES],
        "parent": PARENT, "target": parent.TARGET, "turn_reference": parent.TURN,
        "frozen_fit": parent.turn.FROZEN_FIT, "capture_result": info["capture"]["result"],
        "collector": info["collector"], "previous_boot": IDLE.previous_boot, "axis": parent.AXIS,
        "read_only_payloads": [TARGET_ARRAY, ORDERED_ARRAY],
        "execution": {"class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": DEADLINE},
        "scope": "Original frozen H4 first-turn +240 on 28,335 mature January–May 2026 reused DEV issues. "
                 "Restrict AUC and both class AP scores to the same UTC ISO week and confirmed start direction. "
                 "Primary equal issue weight; sensitivity gives each unique positive first-event ID unit mass "
                 "over its matching positive windows. Score known negatives per issue, censored and UNKNOWN "
                 "separately. Require original pooled/month/start score and event parity before local rank. "
                 "No native forward, fit, selection, threshold or TEST access.",
    }


def policy_binding(binding, active):
    ref = h.file_ref(h.POLICY)
    policy = h.read(ref)
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    old, gate = policy[parent.KEY], policy[KEY]
    need(all(policy[flag] is False for flag in h.FLAGS) and inner["TEST_authorized"] is False
         and old["status"] == "COMPLETE_CONSUMED" and old["remaining_invocations"] == 0
         and old["execution_authorized"] is old["relaunch_authorized"] is False
         and work["latest_terminal"] == old["terminal"] == PARENT["terminal"]
         and old["result"] == PARENT["result"] and old["FINAL_backup"] == PARENT["final"]
         and gate["plan"] == binding and gate["read_only_payloads"] == [TARGET_ARRAY, ORDERED_ARRAY]
         and gate["status"] == ("ADMITTED_ONE_USE" if active else "PREPARED")
         and gate["remaining_invocations"] == int(active) and gate["execution_authorized"] is active
         and gate["fit_authorized"] is gate["selection_authorized"] is gate["TEST_authorized"]
         is gate["relaunch_authorized"] is False, "EXACT_ONE_USE_AUDIT_SCOPE")
    for node in (work, inner):
        need(node["prepared_plan"] == (None if active else binding)
             and node["active_plan"] == (binding if active else None)
             and node["active_stage"] == (KEY if active else None), "CURRENT_STAGE")
    return ref, gate


def measure(info, plan):
    metadata = info["target"]
    labels = readout.frozen_io.load_arrays(TARGET_ARRAY, metadata["target_archive"]["array_headers"], rank.LABEL_KEYS)
    issue, source = labels["issue_ns"], labels["source_rows"]
    digest = readout.frozen_io.axis._digest
    axis = {"rows": len(issue), "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(source)}
    months, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(axis == plan["axis"] == parent.AXIS and mature.all()
         and np.all(issue[1:] > issue[:-1]) and np.all(source[1:] > source[:-1])
         and all(int(np.count_nonzero(months == i)) == metadata["support_by_month"][name]["issues"]
                 for i, name in enumerate(readout.later.MONTHS, start=1)), "EXACT_MATURE_PHYSICAL_AXIS")
    rows = np.arange(len(issue), dtype=np.int64)
    ordered = readout.cache_io.ordered_cache(info["capture"], "LATER", labels, rows)
    cell = info["fit_cell"]
    eta = readout.model.predict_residual(ordered, rows, cell["fit"])["turn_hazard"][:, H4]
    result = rank.evaluate(labels, months, eta, cell["reference"], info["turn"]["later"])
    return {"axis": axis, **result}


def operation(binding, plan, info, cap, guard, active):
    policy, gate = policy_binding(binding, active)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_NO_PAYLOAD")
    if not active:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, report, queued = authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
        return h.publish(PREFLIGHT, {"status": readout.late_targets.PASS, "plan": binding, "boot": boot,
                                     "observation": report, "execution": cap,
                                     "nonexecuting_maintenance": queued, "payload_opens": 0})
    boot, queued = readout.late_targets.verify_idle(plan, binding, h.read(gate["preflight"], PREFLIGHT))
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "boot": boot,
                                           "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_signal, _frame):
        raise TimeoutError("H4_TURN_WEEK_RANK_AUDIT_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    started = time.monotonic()
    try:
        payloads = plan["read_only_payloads"]
        guard["allowed"] = {item["path"] for item in payloads}
        result = measure(info, plan)
        h.head_clear(plan["source_commit"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in (*payloads, *plan["sources"]))
             and h.file_ref(PLAN) == binding and h.file_ref(h.POLICY) == policy and h.current_live_boot() == boot,
             "EXACT_SOURCE_POLICY_PAYLOAD_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        report = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, **result, "fit_calls": 0,
            "native_forwards": 0, "test_data_used": False, "payload_opens": guard["open_counts"],
            "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
        terminal = readout.terminal.terminal_document(binding, claim, result=report)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, plan, phase):
    if phase == "SOURCE":
        refs = [binding, plan["qualification"], *plan["sources"], IDLE.previous_boot,
                plan["frozen_fit"], plan["capture_result"]]
        refs.extend(ref for group in (PARENT, parent.TARGET, parent.TURN) for ref in group.values())
    else:
        end_ref = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(end_ref)
        claim = h.read(end["claim"])
        policy, lane = policy_binding(binding, True)
        complete = end["status"] == "COMPLETE" and end["source_unchanged"] is True
        failed = end["status"] == "FAILED_CONSUMED" and end["source_unchanged"] is None
        need(end["plan"] == binding and end["test_data_used"] is False and claim["policy"] == policy
             and (complete or failed), "EXACT_FINAL_POLICY")
        refs = [binding, end_ref, end["claim"], policy, lane["SOURCE_backup"], lane["preflight"], h.file_ref(RUN_LOG)]
        if complete:
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, phase, binding, members, shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    cap = h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_CPU")
    guard = readout.capture.payload_guard()
    info = input_metadata()
    plan = plan_document(info)
    need(not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "METADATA_ONLY_PLAN")
    if args.phase == "plan":
        result = h.publish(PLAN, plan)
    else:
        binding = {"path": str(PLAN), "sha256": args.sha256}
        need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
        if args.phase in ("SOURCE", "FINAL"):
            result = archive_phase(binding, plan, args.phase)
        else:
            result = operation(binding, plan, info, cap, guard, args.phase == "run")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
