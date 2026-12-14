"""Fit the M15 first-turn level against cumulative log loss on 2025 OOF."""

import argparse
import json
from pathlib import Path
import signal
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_m15_quiet_offset_run_v1 as baseline
from gx1.audit import native_m5_m15_turn_hazard_level_score_v1 as score
from gx1.audit import native_m5_m15_turn_cdf_level_fit_v1 as calibration

h, readout, authority, shared = baseline.h, baseline.readout, baseline.authority, baseline.shared
BOOT = authority.M15_TURN_CDF_LEVEL_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = h.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
FROZEN = ROOT / "FROZEN_CDF_LEVELS.json"
HAZARD_NAME = "M5_M15_TURN_HAZARD_LEVEL_20261214_001"
HAZARD_FINAL = baseline.attribution.replay.ref(HAZARD_NAME + "_FINAL.receipt.json",
    "1ec74f5d3bce42dfa41b9f6433f941a6ee5a6c412b18cd7b14640013298fa626")
HAZARD_FROZEN = baseline.attribution.replay.ref(HAZARD_NAME + "/FROZEN_LEVELS.json",
    "542d602afe8e67ac6b9fd1336c444e4726487ccd6321066f7da9dcd25ae1faba")
SOURCES = (
    "gx1/audit/native_m5_m15_turn_cdf_level_run_v1.py",
    "gx1/audit/native_m5_m15_turn_cdf_level_fit_v1.py",
    "gx1/audit/native_m5_m15_turn_hazard_level_fit_v1.py",
    "gx1/audit/native_m5_m15_turn_hazard_level_score_v1.py",
    "gx1/audit/native_m5_m15_quiet_offset_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_loss_v1.py",
    "gx1/audit/native_m5_turn_m15_block_score_v1.py",
    "gx1/audit/native_m5_m15_quiet_offset_fit_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_m15_turn_cdf_level_fit_v1.py",
    "tests/test_native_m5_m15_turn_hazard_level_fit_v1.py",
    "tests/test_native_m5_m15_turn_cdf_level_score_v1.py",
    "tests/test_native_m5_m15_turn_hazard_level_score_v1.py",
    "tests/test_native_m5_turn_quiet_readout_score_v1.py",
)


def need(ok, field):
    if not ok:
        raise ValueError("M15_TURN_CDF_LEVEL_CONTROL_" + field)


def scope_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    end = h.read(BOOT.previous_terminal)
    previous_plan = h.read(end["plan"])
    archive = h.read(HAZARD_FINAL)
    members = h.read(archive["manifest"])["members"]
    need(end["status"] == "COMPLETE" and end["exit_code"] == 0 and end["test_data_used"] is False
         and archive["plan"] == end["plan"] and previous_plan["inputs"] == readout.inputs()
         and sum(all(member[k] == v for k, v in HAZARD_FROZEN.items()) for member in members) == 1,
         "EXACT_PREVIOUS_HAZARD_LIKELIHOOD_CONTROL")
    inputs = {key: previous_plan[key] for key in ("inputs", "target_inputs", "axes_inputs", "original_readout_plan",
              "original_readout_result", "frozen_native_readout", "fit_payloads", "later_payloads", "fit_axis")}
    return {"schema_version": KEY, "source_commit": commit, "sources": [h.file_ref(h.REPO / x) for x in SOURCES],
            **inputs, "parent_terminal": BOOT.previous_terminal, "parent_result": end["result"],
            "hazard_plan": end["plan"], "hazard_FINAL": HAZARD_FINAL, "hazard_freeze": HAZARD_FROZEN,
            "fit_law": "Shared and known-origin UP/DOWN scalar log-intensity shifts for frozen native M15 and "
                       "matched own-state. Optimize SUM binary cumulative first-turn log loss on exactly the scorer's "
                       "known issue-by-lead pairs over all 288 leads, plus 0.5 times the shift squared. "
                       "Use the unchanged mature 2025 OOF axis, discrete intensity law, labels and censoring. "
                       "UNKNOWN contributes no fit. All prior hazard likelihood arms remain replay controls.",
            "decision": "Strict proper-score gains at +15 and full 288 against all previous arms and new shared/native "
                        "and matched own-state controls, pooled and at least three of five months in each comparison. "
                        "Require +15 proper and rank gains vs frozen prior, own-state and matched CDF own-state "
                        "in pooled and both known origin groups; UNKNOWN separate. Reused DEV diagnostic.",
            "class": "producer", "memory": "12G", "swap": "512M", "deadline_seconds": 480,
            "invocations": 1, "native_training_authorized": False, "TEST_authorized": False}


def build_plan(scope_ref, qualification, boot):
    saved, q = h.read(scope_ref, SCOPE), h.read(qualification, BOOT.qual_path)
    need(saved == scope_document() and q["scope"] == scope_ref and q["source_commit"] == saved["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**saved, "scope": scope_ref, "source_qualification": qualification, "boot": boot}


def score_later(plan, cell, frozen, hazard, archived):
    labels, eta, months, support = baseline.later_inputs(plan, cell, keys=score.SCORE_KEYS, head="turn_hazard")
    shifts = frozen["fit"]["shifts"]
    previous = hazard["fit"]["shifts"]
    reference = cell["reference"]
    reports, checks = {}, {}
    for index, month in enumerate(readout.later.MONTHS, start=1):
        take = months == index
        need(int(take.sum()) == support[month]["issues"], "EXACT_SCORE_MONTH:" + month)
        report = score.score_scope({key: arr[take] for key, arr in labels.items()}, reference,
                                   eta[take], previous, cdf_shifts=shifts)
        checks[month] = score.verify_hazard_archived(report, archived["months"][month])
        reports[month] = report
    pooled = score.score_scope(labels, reference, eta, previous, cdf_shifts=shifts)
    checks["pooled"] = score.verify_hazard_archived(pooled, archived["pooled"])
    return {"rows": len(eta), "pooled": pooled, "months": reports, "archive_checks": checks,
            "decision": score.cdf_development_gate(reports, pooled)}


def operation(binding, preflight):
    guard = readout.capture.payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                        build_expected_plan=build_plan)
    gate = h.read(policy)[KEY]
    need(gate["fit_payloads"] == plan["fit_payloads"] and gate["later_payloads"] == plan["later_payloads"]
         and gate["scientific_fit_authorized"] is not preflight and gate["selection_authorized"] is False
         and not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
         "LOCKED_EXACT_FIT")
    shared.archive_verified(HAZARD_FINAL, plan["hazard_plan"], "FINAL", name=HAZARD_NAME)
    if preflight:
        return h.publish(PREFLIGHT, {"status": readout.PASS, "plan": binding, "execution": cap, "payload_opens": 0})
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})

    def timeout(_sig, _frame):
        raise TimeoutError("M15_TURN_CDF_LEVEL_DEADLINE")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    start = time.monotonic()
    try:
        source_fit = h.read(plan["frozen_native_readout"])
        source_plan = h.read(plan["original_readout_plan"])
        need(readout.validate_frozen(source_fit, plan["original_readout_plan"], source_plan["inputs"]),
             "ORIGINAL_FROZEN_NATIVE_READOUT")
        cell = source_fit["fits"][readout.LAST]
        hazard = h.read(plan["hazard_freeze"])
        need(hazard["plan"] == plan["hazard_plan"] and hazard["test_data_used"] is False
             and hazard["frozen_native_readout"] == plan["frozen_native_readout"], "EXACT_HAZARD_PARENT")
        guard["allowed"] = {item["path"] for item in plan["fit_payloads"]}
        labels, eta, axis = baseline.historical_inputs(plan, cell, keys=score.SCORE_KEYS, head="turn_hazard")
        fit = calibration.fit(labels, cell["reference"], eta)
        before_later = dict(guard["open_counts"])
        need(set(before_later) == guard["allowed"] and guard["denied"] == 0 and len(eta) == baseline.FIT_ROWS
             and axis == hazard["axis"] and all(fit[key] == digest for key, digest in axis.items()),
             "FIT_EXACT_2025_OOF_ONLY")
        frozen_ref = h.publish(FROZEN, {"plan": binding, "claim": claim, "fit": fit, "axis": axis,
                                        "frozen_native_readout": plan["frozen_native_readout"],
                                        "prior_hazard_freeze": plan["hazard_freeze"], "test_data_used": False})
        frozen = h.read(frozen_ref, FROZEN)
        need(frozen["fit"] == fit and h.file_ref(FROZEN) == frozen_ref, "FITTED_CDF_LEVEL_READBACK")
        earlier = h.read(plan["parent_result"])
        history = score.score_scope(labels, cell["reference"], eta, hazard["fit"]["shifts"],
                                    cdf_shifts=frozen["fit"]["shifts"])
        del labels, eta
        history_checks = score.verify_hazard_archived(history, earlier["fit_scope"]["history_score"])
        guard["allowed"] = {item["path"] for item in plan["later_payloads"]}
        later = score_later(plan, cell, frozen, hazard, earlier["later"])
        opened = [*plan["fit_payloads"], *plan["later_payloads"]]
        guard["allowed"] = {item["path"] for item in opened}
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(item["path"])) == item for item in opened) and h.file_ref(h.POLICY) == policy
             and h.file_ref(PLAN) == binding and h.file_ref(FROZEN) == frozen_ref, "EXACT_DATA_POLICY_FREEZE_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        h.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CPU_PEAK")
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "freeze": frozen_ref,
            "fit_scope": {"rows": baseline.FIT_ROWS, "original_archive_checks": history_checks, "history_score": history},
            "later": later, "history_opens_before_freeze": before_later, "payload_opens": guard["open_counts"],
            "calibration_fit_calls": 1, "later_fit_calls": 0, "native_fit_calls": 0, "native_forwards": 0,
            "test_data_used": False, "seconds": time.monotonic() - start, "job_cgroup_peak_bytes": peak})
        terminal = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, phase):
    h.capped()
    plan = h.read(binding, PLAN)
    h.head_clear(plan["source_commit"])
    if phase == "SOURCE":
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["sources"], HAZARD_FINAL, baseline.attribution.PARENT_FINAL,
                *authority.boot_archive_refs(plan["boot"], context=BOOT)]
    else:
        ref = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(ref)
        policy = h.read(terminal["claim"])["policy"]
        need(terminal["plan"] == binding and terminal["test_data_used"] is False and h.file_ref(h.POLICY) == policy,
             "EXACT_TERMINAL_POLICY")
        gate = h.read(policy)[KEY]
        refs = [binding, ref, terminal["claim"], policy, gate["SOURCE_backup"], gate["preflight"], h.file_ref(RUN_LOG)]
        if FROZEN.is_file():
            refs.append(h.file_ref(FROZEN))
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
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
            need(h.read(qualified)["scope"] == h.file_ref(SCOPE), "HOST_SOURCE_QUALIFICATION")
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
