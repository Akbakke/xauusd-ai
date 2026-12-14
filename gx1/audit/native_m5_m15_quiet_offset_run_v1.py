"""One chronological CPU fit and frozen DEV score of M15 QUIET level offsets."""

import argparse
import json
from pathlib import Path
import signal
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_m15_quiet_offset_fit_v1 as calibration
from gx1.audit import native_m5_m15_quiet_offset_score_v1 as score
from gx1.audit import native_m5_turn_quiet_loss_attribution_run_v1 as attribution

h, readout, shared = attribution.host, attribution.readout, attribution.shared
authority = attribution.authority
NAME = "M5_M15_QUIET_OFFSET_20261214_001"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
FROZEN = ROOT / "FROZEN_OFFSETS.json"
BOOT = authority.M15_QUIET_OFFSET_BOOT
PARENT_TERMINAL = BOOT.previous_terminal
PARENT_FINAL = attribution.replay.ref(
    "M5_FROZEN_M15_TURN_QUIET_VINTAGE_CROSS_20261214_001_FINAL.receipt.json",
    "45fa2f5cb58664d3e7a20fe1d2e072317d388eec0be9bfdd2813607c055aba8f")
FIT_ROWS, LATER_ROWS = 70657, 28335
FIT_LOWER_NS, FIT_END_NS = 1735689600000000000, 1767139200000000000
KEYS = ("issue_ns", "source_rows", "endpoint_source_rows", *readout.reference.CURRENT_KEYS,
        "state_activity", "state_activity_known")
M15 = readout.target.TIMEFRAMES.index("M15")
SOURCES = (
    "gx1/audit/native_m5_m15_quiet_offset_run_v1.py",
    "gx1/audit/native_m5_m15_quiet_offset_fit_v1.py",
    "gx1/audit/native_m5_m15_quiet_offset_score_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_frozen_sequence_cache_axes_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_run_v1.py",
    "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_m15_quiet_offset_fit_v1.py",
    "tests/test_native_m5_m15_quiet_offset_score_v1.py",
)


def need(ok, detail):
    if not ok:
        raise ValueError("M15_QUIET_OFFSET_CONTROL_" + detail)


def scope_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    latest = h.read(PARENT_TERMINAL)
    previous = h.read(attribution.PARENT_TERMINAL)
    old = h.read(previous["plan"])
    refs = readout.inputs()
    clocks = readout.capture.axes.prepare(old["axes_inputs"])
    job = clocks["folds"][readout.LAST]
    need(latest["status"] == previous["status"] == "COMPLETE" and latest["exit_code"] == previous["exit_code"] == 0
         and latest["test_data_used"] is previous["test_data_used"] is False
         and h.read(PARENT_FINAL)["plan"] == latest["plan"] and old["inputs"] == refs
         and job["score_start_ns"] == FIT_LOWER_NS and job["score_end_exclusive_ns"] == FIT_END_NS
         and job["score_rows"] == FIT_ROWS, "EXACT_READOUT_PROVENANCE_AND_CLOCK")
    matrices = refs["capture"]["representations"]
    return {"schema_version": KEY, "source_commit": commit, "sources": [h.file_ref(h.REPO / p) for p in SOURCES],
            "parent_terminal": PARENT_TERMINAL, "parent_result": latest["result"], "parent_FINAL": PARENT_FINAL,
            "inputs": refs, "target_inputs": old["target_inputs"], "axes_inputs": old["axes_inputs"],
            "original_readout_plan": previous["plan"], "original_readout_result": previous["result"],
            "frozen_native_readout": attribution.FROZEN_FIT,
            "fit_payloads": [refs["history_target"], matrices["HISTORY"]["ordered"]["file"]],
            "later_payloads": [refs["later_target"], matrices["LATER"]["ordered"]["file"]],
            "fit_law": "One common logistic intercept per endpoint lead for M15 QUIET with same family on native and "
                       "own-state arms. Exact known activity rows, all 288 leads; SUM NLL + 0.5 times intercept squared. "
                       "No change to f0, features, coefficient, slope, state axes, prior or first-turn model.",
            "fit_axis": {"first_issue_inclusive_ns": FIT_LOWER_NS, "last_issue_exclusive_ns": FIT_END_NS, "rows": FIT_ROWS},
            "decision": "Require no refit after freeze, +15 and all-domain strict log loss/Brier gains against both "
                        "unaltered and matched-reference controls, month replication and native-query AUC/AP on "
                        "common pooled and OPP/NED starting supports. Diagnostic reused DEV; no selection authority.",
            "class": "producer", "memory": "12G", "swap": "512M", "deadline_seconds": 480,
            "invocations": 1, "native_training_authorized": False, "TEST_authorized": False}


def build_plan(scope_ref, qualification, boot):
    saved, proof = h.read(scope_ref, SCOPE), h.read(qualification, BOOT.qual_path)
    need(saved == scope_document() and proof["scope"] == scope_ref and proof["source_commit"] == saved["source_commit"]
         and proof["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and proof["cases_passed"] > 0
         and proof["real_models_or_data_loaded"] is False, "EXACT_SCOPED_QUALIFICATION")
    return {**saved, "scope": scope_ref, "source_qualification": qualification, "boot": boot}


def residual(latent, positions, cell, *, head="quiet"):
    return readout.model.predict_residual(latent, positions, cell["fit"])[head][:, M15]


def historical_inputs(plan, cell, *, keys=KEYS, head="quiet"):
    refs = plan["inputs"]
    cert = h.read(refs["history_certificate"])
    labels = attribution.replay.load_arrays(refs["history_target"], cert["array_headers"], keys)
    issue, source_rows = labels["issue_ns"], labels["source_rows"]
    digest = readout.frozen_io.axis._digest
    need(len(issue) == cert["rows"] and digest(issue) == cert["issue_ns_sha256"]
         and digest(source_rows) == cert["source_rows_sha256"], "EXACT_HISTORICAL_ARRAY_AXIS")
    axes = readout.capture.axes
    folds = axes.prepare(plan["axes_inputs"])["folds"]
    positions = np.flatnonzero(axes._history_union(issue, folds))
    fit_rows = np.flatnonzero((issue >= FIT_LOWER_NS) & (issue < FIT_END_NS))
    cached = np.searchsorted(positions, fit_rows)
    need(len(fit_rows) == FIT_ROWS and np.array_equal(positions[cached], fit_rows), "EXACT_2025_OOF_CACHE_AXIS")
    latent = readout.cache_io.ordered_cache(refs["capture"], "HISTORY", labels, positions)
    scoped = {key: arr[fit_rows] for key, arr in labels.items()}
    return scoped, residual(latent, cached, cell, head=head), {"issue_ns_sha256": digest(scoped["issue_ns"]),
                                                   "source_rows_sha256": digest(scoped["source_rows"])}


def fit_historical(plan, cell):
    scoped, eta, axis = historical_inputs(plan, cell)
    earlier = calibration.fit(scoped, cell["reference"], eta)
    historical = score.score_scope(scoped, cell["reference"], eta, earlier["offsets"])
    archived = h.read(plan["original_readout_result"])["historical"][readout.LAST]["timeframes"]["M15"]["QUIET"]
    checks = score.verify_archived(historical, archived)
    return earlier, historical, checks, axis


def later_inputs(plan, cell, *, keys=KEYS, head="quiet"):
    refs = plan["inputs"]
    metadata = h.read(refs["later_result"])
    labels = attribution.replay.load_arrays(refs["later_target"], metadata["target_archive"]["array_headers"], keys)
    issue = labels["issue_ns"]
    use = np.arange(len(issue), dtype=np.int64)
    latent = readout.cache_io.ordered_cache(refs["capture"], "LATER", labels, use)
    months, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(mature.all() and len(issue) == metadata["capture_axis"]["rows"] == LATER_ROWS,
         "EXACT_MATURE_LATER_CAPTURE_AXIS")
    return labels, residual(latent, use, cell, head=head), months, metadata["support_by_month"]


def score_later(plan, cell, frozen):
    labels, eta, months, support = later_inputs(plan, cell)
    baseline = h.read(plan["original_readout_result"])["later"]
    reports, checks = {}, {}
    for index, month in enumerate(readout.later.MONTHS, start=1):
        take = months == index
        need(int(take.sum()) == support[month]["issues"], "EXACT_SCORE_MONTH:" + month)
        report = score.score_scope({key: arr[take] for key, arr in labels.items()}, cell["reference"],
                                   eta[take], frozen["fit"]["offsets"])
        checks[month] = score.verify_archived(report, baseline["months"][month]["timeframes"]["M15"]["QUIET"])
        reports[month] = report
    pooled = score.score_scope(labels, cell["reference"], eta, frozen["fit"]["offsets"])
    checks["pooled"] = score.verify_archived(pooled, baseline["pooled"]["timeframes"]["M15"]["QUIET"])
    return {"rows": len(eta), "pooled": pooled, "months": reports, "archive_checks": checks,
            "decision": score.development_gate(reports, pooled)}


def operation(binding, preflight):
    guard = readout.capture.payload_guard()
    plan, policy_ref, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                            build_expected_plan=build_plan)
    gate = h.read(policy_ref)[KEY]
    need(gate["fit_payloads"] == plan["fit_payloads"] and gate["later_payloads"] == plan["later_payloads"]
         and gate["scientific_fit_authorized"] is not preflight and gate["selection_authorized"] is False
         and not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
         "EXACT_FIT_AUTHORITY_AND_LOCKED_PAYLOAD")
    shared.archive_verified(attribution.PARENT_FINAL, plan["original_readout_plan"], "FINAL", name=readout.NAME)
    if preflight:
        return h.publish(PREFLIGHT, {"status": readout.PASS, "plan": binding, "execution": cap, "payload_opens": 0})
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap})

    def timeout(_sig, _frame):
        raise TimeoutError("M15_QUIET_OFFSET_CONTROL_DEADLINE")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    start = time.monotonic()
    try:
        saved = h.read(plan["frozen_native_readout"])
        old_plan = h.read(plan["original_readout_plan"])
        need(readout.validate_frozen(saved, plan["original_readout_plan"], old_plan["inputs"]),
             "EXACT_UNCHANGED_RESIDUAL_AND_SCALER")
        cell = saved["fits"][readout.LAST]
        earlier = plan["fit_payloads"]
        guard["allowed"] = {item["path"] for item in earlier}
        fit, history, checks, axis = fit_historical(plan, cell)
        before_later = dict(guard["open_counts"])
        need(set(before_later) == guard["allowed"] and guard["denied"] == 0 and fit["rows"] == FIT_ROWS,
             "FIT_HISTORY_ONLY")
        frozen_ref = h.publish(FROZEN, {"plan": binding, "claim": claim, "fit": fit, "axis": axis,
                                        "test_data_used": False})
        frozen = h.read(frozen_ref, FROZEN)
        need(frozen["plan"] == binding and frozen["claim"] == claim and frozen["fit"] == fit
             and h.file_ref(FROZEN) == frozen_ref, "FROZEN_CALIBRATION_READBACK")
        guard["allowed"] = {item["path"] for item in plan["later_payloads"]}
        later = score_later(plan, cell, frozen)
        opened = [*earlier, *plan["later_payloads"]]
        guard["allowed"] = {item["path"] for item in opened}
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(item["path"])) == item for item in opened)
             and h.file_ref(h.POLICY) == policy_ref and h.file_ref(PLAN) == binding
             and h.file_ref(FROZEN) == frozen_ref, "EXACT_PAYLOAD_POLICY_FIT_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        h.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CPU_MEMORY_TOP")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "freeze": frozen_ref,
            "fit_scope": {"rows": FIT_ROWS, "original_archive_checks": checks, "history_score": history},
            "later": later, "history_opens_before_freeze": before_later, "payload_opens": guard["open_counts"],
            "calibration_fit_calls": 1, "later_fit_calls": 0, "native_fit_calls": 0, "native_forwards": 0,
            "test_data_used": False, "seconds": time.monotonic() - start, "job_cgroup_peak_bytes": peak})
        end = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return h.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, phase):
    h.capped()
    plan = h.read(binding, PLAN)
    h.head_clear(plan["source_commit"])
    if phase == "SOURCE":
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["sources"], PARENT_FINAL,
                attribution.PARENT_TERMINAL, attribution.PARENT_FINAL, plan["inputs"]["history_certificate"],
                *authority.boot_archive_refs(plan["boot"], context=BOOT)]
    else:
        terminal_ref = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(terminal_ref)
        policy = h.read(terminal["claim"])["policy"]
        need(terminal["plan"] == binding and terminal["test_data_used"] is False and h.file_ref(h.POLICY) == policy,
             "EXACT_TERMINAL_POLICY")
        gate = h.read(policy)[KEY]
        refs = [binding, terminal_ref, terminal["claim"], policy, gate["SOURCE_backup"], gate["preflight"],
                h.file_ref(RUN_LOG)]
        if FROZEN.is_file():
            refs.append(h.file_ref(FROZEN))
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(all(members[h.typed(ref)] == ref for ref in refs), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, phase, binding, members, shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    host_phases = ("inspect-pre", "dispatch", "inspect-post")
    parser.add_argument("phase", choices=("scope", "host-scope", *host_phases, "plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    phase = args.phase
    if phase in ("preflight", "run"):
        result = operation({"path": str(PLAN), "sha256": args.sha256}, phase == "preflight")
    elif phase in ("SOURCE", "FINAL"):
        result = archive_phase({"path": str(PLAN), "sha256": args.sha256}, phase)
    else:
        cap = h.capped()
        commit = h.git("rev-parse", "HEAD")
        h.head_clear(commit)
        if phase == "scope":
            result = h.publish(SCOPE, scope_document())
        elif phase == "host-scope":
            qualified = h.file_ref(BOOT.qual_path)
            need(h.read(qualified)["scope"] == h.file_ref(SCOPE), "HOST_SCOPE_SOURCE_QUALIFICATION")
            result = h.publish(BOOT.scope_path, authority.build_scope(commit, qualified, context=BOOT))
        elif phase in host_phases:
            result = authority.boot_phase(phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                          commit, cap, context=BOOT)
        else:
            scope, qual, boot = (h.file_ref(path) for path in (SCOPE, BOOT.qual_path, BOOT.post_path))
            authority.require_current_boot(boot, source_commit=commit, source_qualification=qual, context=BOOT)
            result = h.publish(PLAN, build_plan(scope, qual, boot))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
