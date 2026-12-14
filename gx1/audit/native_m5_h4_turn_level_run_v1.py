"""One-use H4 +240 probability calibration using only the original 2025 OOF rows."""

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

from gx1.audit import native_m5_h4_turn_level_v1 as level
from gx1.audit import native_m5_h4_turn_week_rank_run_v1 as previous
from gx1.audit import native_m5_m15_quiet_offset_run_v1 as axis_owner


h, readout, authority, shared = previous.h, previous.readout, previous.authority, previous.shared
BOOT = authority.H4_TURN_NATIVE_LEVEL_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = h.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
FROZEN = ROOT / "FROZEN_FIT.json"
DEADLINE = 300
PARENT = previous.parent.side._refs(
    previous.NAME,
    "d9cd138ebb57432b0ee2f62773bc5771eaa4bc69f8f1b5e806628c05bb327f55",
    "0ce268923750e42ea7a5ee1e964465a74197e276b53b8138ff5af1f5fb2b6d8f",
    "40a3faa4ccfae5a5db6fc4f26ef0d06a9ab10d52f2a75834989df164f040defb",
    "4400aff63e3e695ed1aa5dc38584de14c0eb5ce44e3667825eb0ce25ec048f13",
)
HISTORY_TARGET = previous.parent.side._ref(
    "M5_DIRECTION_FULL_DAY_DATA_20261210_001/DIRECTION_PATH_TARGETS.npz",
    "d384f8af5f14fa2a3985efe664d06b1744b745eb84499fa2ca0a58709946cf57",
)
HISTORY_ORDERED = previous.parent.side._ref(
    "M5_FROZEN_NATIVE_SEQUENCE_CUDA_CACHE_20261214_002/REPRESENTATIONS/HISTORY_ORDERED.npy",
    "3051520b452e9cf702e9da5aee2abbd3fc7f054e81714d05fd7f71214e5a553f",
)
FIT_PAYLOADS = (HISTORY_TARGET, HISTORY_ORDERED)
LATER_PAYLOADS = (previous.TARGET_ARRAY, previous.ORDERED_ARRAY)
FIT_AXIS = {"first_issue_inclusive_ns": axis_owner.FIT_LOWER_NS, "last_issue_exclusive_ns": axis_owner.FIT_END_NS,
            "rows": axis_owner.FIT_ROWS}
READOUT = previous.parent.TURN
FROZEN_READOUT = previous.parent.turn.FROZEN_FIT
SOURCES = (
    "gx1/audit/native_m5_h4_turn_level_run_v1.py",
    "gx1/audit/native_m5_h4_turn_level_v1.py",
    "tests/test_native_m5_h4_turn_level_v1.py",
    "gx1/audit/native_m5_h4_turn_week_rank_run_v1.py",
    "gx1/audit/native_m5_h4_turn_week_rank_v1.py",
    "gx1/audit/native_m5_m15_quiet_offset_run_v1.py",
    "gx1/audit/native_m5_m15_quiet_offset_score_v1.py",
    "gx1/audit/native_m5_h4_probability_calibration_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_loss_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_score_v1.py",
    "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_frozen_sequence_cache_axes_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
)


def need(ok, detail):
    if not ok:
        raise ValueError("H4_TURN_NATIVE_LEVEL_" + detail)


def input_metadata():
    info = previous.input_metadata()
    predecessor, evidence, _ = previous.parent.side._completed(previous.NAME, PARENT)
    original = h.read(READOUT["plan"])
    refs = original["inputs"]
    ordered = refs["capture"]["representations"]["HISTORY"]["ordered"]
    clocks = readout.capture.axes.prepare(original["axes_inputs"])
    fold = clocks["folds"][readout.LAST]
    need(BOOT.previous_terminal == PARENT["terminal"] and BOOT.previous_boot == previous.IDLE.previous_boot
         and predecessor["axis"] == evidence["axis"] == previous.parent.AXIS
         and predecessor["read_only_payloads"] == list(LATER_PAYLOADS)
         and evidence["lead_minutes"] == 240 and evidence["archive_checks"] == 270
         and evidence["fit_calls"] == evidence["native_forwards"] == 0
         and refs["history_target"] == HISTORY_TARGET and ordered["file"] == HISTORY_ORDERED
         and ordered["shape"] == [readout.capture.axes.COHORT_ROWS["HISTORY"], 5, 128]
         and ordered["dtype"] == "<f4" and info["turn"]["frozen_fit"] == FROZEN_READOUT
         and fold["score_start_ns"] == FIT_AXIS["first_issue_inclusive_ns"]
         and fold["score_end_exclusive_ns"] == FIT_AXIS["last_issue_exclusive_ns"]
         and fold["score_rows"] == FIT_AXIS["rows"], "EXACT_READOUT_AND_REFERENCE_POPULATIONS")
    return info, original, fold


def scope_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    info, original, _ = input_metadata()
    return {
        "schema_version": KEY, "source_commit": commit,
        "sources": [h.file_ref(h.REPO / name) for name in SOURCES],
        "parent_terminal": PARENT["terminal"], "parent_result": PARENT["result"], "parent_FINAL": PARENT["final"],
        "original_readout_plan": READOUT["plan"], "original_readout_result": READOUT["result"],
        "frozen_native_readout": FROZEN_READOUT, "target_FINAL": previous.parent.TARGET["final"],
        "inputs": original["inputs"], "axes_inputs": original["axes_inputs"], "target_inputs": original["target_inputs"],
        "fit_axis": FIT_AXIS, "later_axis": info["target"]["capture_axis"],
        "fit_payloads": list(FIT_PAYLOADS), "later_payloads": list(LATER_PAYLOADS),
        "fit_law": "One globally applied positive affine map of the frozen H4 +240 first-turn logit, "
                   "with a free intercept and known-outcome mean Bernoulli log loss on the original mature "
                   "2025 OOF axis. Fit the same family separately on frozen own-state logits. Keep the "
                   "nested intercept-only fit for diagnosis. No native model or hazard fit; no altered 288 curve.",
        "decision": "Replay exact raw known-outcome scores and event support. On pooled January–May 2026 "
                    "and their five unchanged months, report NLL, Brier and both-class ranks pooled and "
                    "within confirmed OPP/NED starts; the positive maps must preserve original ranking "
                    "and tie groups. Against raw candidate require lower pooled NLL and Brier and both "
                    "lower in at least three of five months. Against each of frozen prefix prior and "
                    "matched affine own-state require both proper scores and AUC/both AP gains in pooled "
                    "aggregate and both starts, and both proper scores in all three scopes jointly in at "
                    "least three of five months. Censored and UNKNOWN support are explicit. "
                    "This is reused development diagnosis with selection and TEST gates closed.",
        "class": "producer", "memory": "12G", "swap": "512M", "deadline_seconds": DEADLINE,
        "invocations": 1, "native_training_authorized": False, "TEST_authorized": False,
    }


def build_plan(scope_ref, qualification, boot):
    scope = h.read(scope_ref, SCOPE)
    q = h.read(qualification, BOOT.qual_path)
    need(scope == scope_document() and q["scope"] == scope_ref and q["source_commit"] == scope["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**scope, "scope": scope_ref, "source_qualification": qualification, "boot": boot}


def residual(latent, rows, cell):
    return readout.model.predict_residual(latent, rows, cell["fit"])["turn_hazard"][:, previous.H4]


def history_inputs(plan, cell):
    refs = plan["inputs"]
    cert = h.read(refs["history_certificate"])
    labels = readout.frozen_io.load_arrays(HISTORY_TARGET, cert["array_headers"], level.LABEL_KEYS)
    issue, source = labels["issue_ns"], labels["source_rows"]
    digest = readout.frozen_io.axis._digest
    need(len(issue) == cert["rows"] and digest(issue) == cert["issue_ns_sha256"]
         and digest(source) == cert["source_rows_sha256"] and np.all(issue[1:] > issue[:-1])
         and np.all(source[1:] > source[:-1]), "EXACT_HISTORY_PHYSICAL_AXIS")
    axes = readout.capture.axes
    folds = axes.prepare(plan["axes_inputs"])["folds"]
    positions = np.flatnonzero(axes._history_union(issue, folds))
    scope = plan["fit_axis"]
    lower, upper = (scope[key] for key in ("first_issue_inclusive_ns", "last_issue_exclusive_ns"))
    rows = np.flatnonzero((issue >= lower) & (issue < upper))
    cached = np.searchsorted(positions, rows)
    need(len(rows) == scope["rows"] == FIT_AXIS["rows"] and np.array_equal(positions[cached], rows),
         "EXACT_MATURE_2025_OOF_CACHE_AXIS")
    latent = readout.cache_io.ordered_cache(refs["capture"], "HISTORY", labels, positions)
    labels = {key: value[rows] for key, value in labels.items()}
    return labels, residual(latent, cached, cell), {key + "_sha256": digest(labels[key])
                                                    for key in ("issue_ns", "source_rows")}


def later_inputs(plan, cell):
    refs = plan["inputs"]
    meta = h.read(refs["later_result"])
    labels = readout.frozen_io.load_arrays(LATER_PAYLOADS[0], meta["target_archive"]["array_headers"], level.LABEL_KEYS)
    issue, source = labels["issue_ns"], labels["source_rows"]
    digest = readout.frozen_io.axis._digest
    actual = {"rows": len(issue), "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(source)}
    months, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(actual == plan["later_axis"] == previous.parent.AXIS and mature.all()
         and all(int(np.count_nonzero(months == index)) == meta["support_by_month"][month]["issues"]
                 for index, month in enumerate(readout.later.MONTHS, start=1)), "EXACT_LATER_MATURE_AXIS")
    rows = np.arange(len(issue), dtype=np.int64)
    latent = readout.cache_io.ordered_cache(refs["capture"], "LATER", labels, rows)
    return labels, months, residual(latent, rows, cell)


def operation(binding, preflight):
    guard = readout.capture.payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                        build_expected_plan=build_plan)
    gate = h.read(policy)[KEY]
    need(gate["fit_payloads"] == plan["fit_payloads"] and gate["later_payloads"] == plan["later_payloads"]
         and gate["scientific_fit_authorized"] is not preflight and gate["selection_authorized"] is False
         and not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
         "LOCKED_EXACT_CPU_FIT")
    shared.archive_verified(PARENT["final"], PARENT["plan"], "FINAL", name=previous.NAME)
    shared.archive_verified(READOUT["final"], READOUT["plan"], "FINAL", name=readout.NAME)
    if preflight:
        return h.publish(PREFLIGHT, {"status": readout.PASS, "plan": binding, "execution": cap, "payload_opens": 0})
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})

    def timeout(_signal, _frame):
        raise TimeoutError("H4_TURN_NATIVE_LEVEL_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    started = time.monotonic()
    try:
        saved_fit = h.read(FROZEN_READOUT)
        need(readout.validate_frozen(saved_fit, READOUT["plan"], plan["inputs"]), "EXACT_2025_FROZEN_VINTAGE")
        cell = saved_fit["fits"][readout.LAST]
        original = h.read(READOUT["result"])
        guard["allowed"] = {ref["path"] for ref in plan["fit_payloads"]}
        labels, eta, axis = history_inputs(plan, cell)
        fitted = level.fit_2025(labels, eta, cell["reference"], original["historical"][readout.LAST])
        before_later = dict(guard["open_counts"])
        fit_axis = fitted["fit_axis"]
        need(set(before_later) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and {key: fit_axis[key] for key in axis} == axis
             and fit_axis["rows"] == plan["fit_axis"]["rows"]
             and fit_axis["cutoff_ns"] == plan["fit_axis"]["first_issue_inclusive_ns"]
             and fit_axis["last_issue_ns"] < plan["fit_axis"]["last_issue_exclusive_ns"],
             "EXACT_2025_OOF_ONLY_BEFORE_FREEZE")
        doc = {"plan": binding, "claim": claim, "fit": fitted, "axis": axis,
               "frozen_2025_readout": FROZEN_READOUT, "test_data_used": False}
        freeze = h.publish(FROZEN, doc)
        saved = h.read(freeze, FROZEN)
        need(saved == doc and h.file_ref(FROZEN) == freeze, "EXACT_FIT_READBACK")
        del labels, eta

        guard["allowed"] = {ref["path"] for ref in plan["later_payloads"]}
        labels, months, eta = later_inputs(plan, cell)
        report = level.score_later(labels, months, eta, cell["reference"], saved["fit"], original["later"])
        payloads = (*plan["fit_payloads"], *plan["later_payloads"])
        guard["allowed"] = {ref["path"] for ref in payloads}
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in payloads)
             and h.file_ref(h.POLICY) == policy and h.file_ref(PLAN) == binding and h.file_ref(FROZEN) == freeze,
             "EXACT_POLICY_INPUT_AND_FREEZE_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        h.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "freeze": freeze,
            "fit_scope": {**plan["fit_axis"], **axis}, "later": report, "history_opens_before_freeze": before_later,
            "payload_opens": guard["open_counts"], "calibration_fit_calls": 2, "later_fit_calls": 0,
            "native_fit_calls": 0, "native_forwards": 0, "test_data_used": False,
            "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
        terminal = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, phase):
    h.capped()
    plan = h.read(binding, PLAN)
    h.head_clear(plan["source_commit"])
    if phase == "SOURCE":
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["sources"],
                PARENT["final"], READOUT["final"], plan["target_FINAL"], FROZEN_READOUT,
                *authority.boot_archive_refs(plan["boot"], context=BOOT)]
    else:
        end_ref = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(end_ref)
        policy = h.read(end["claim"])["policy"]
        complete = end["status"] == "COMPLETE" and end["source_unchanged"] is True
        failed = end["status"] == "FAILED_CONSUMED" and end["source_unchanged"] is None
        need(end["plan"] == binding and end["test_data_used"] is False and h.file_ref(h.POLICY) == policy
             and (complete or failed), "EXACT_FINAL_POLICY")
        gate = h.read(policy)[KEY]
        refs = [binding, end_ref, end["claim"], policy, gate["SOURCE_backup"], gate["preflight"], h.file_ref(RUN_LOG)]
        if FROZEN.is_file():
            refs.append(h.file_ref(FROZEN))
        if complete:
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(refs) == len(members), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, phase, binding, members, shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    boot_phases = ("inspect-pre", "dispatch", "inspect-post")
    parser.add_argument("phase", choices=("scope", "host-scope", *boot_phases, "plan", "SOURCE", "preflight", "run", "FINAL"))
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
            qualification = h.file_ref(BOOT.qual_path)
            need(h.read(qualification)["scope"] == h.file_ref(SCOPE), "HOST_SOURCE_QUALIFICATION")
            result = h.publish(BOOT.scope_path, authority.build_scope(commit, qualification, context=BOOT))
        elif phase in boot_phases:
            result = authority.boot_phase(phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                          commit, cap, context=BOOT)
        else:
            scope, qualification, boot = (h.file_ref(path) for path in (SCOPE, BOOT.qual_path, BOOT.post_path))
            authority.require_current_boot(boot, source_commit=commit, source_qualification=qualification, context=BOOT)
            result = h.publish(PLAN, build_plan(scope, qualification, boot))
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
