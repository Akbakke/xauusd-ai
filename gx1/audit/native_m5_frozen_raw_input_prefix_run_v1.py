"""One-use CPU replay of the raw-input prefix behind the signed M15 B256 witness."""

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

from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
from gx1.audit import native_m5_frozen_raw_input_compare_v1 as comparison
from gx1.audit import native_m5_frozen_raw_input_prefix_v1 as raw
from gx1.audit import native_m5_frozen_side_issue_bindings_v1 as signed
from gx1.audit import native_m5_frozen_turn_issue_parity_v1 as parity
from gx1.audit import native_m5_h4_turn_endpoint_run_v1 as state_archive
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution


h, readout, authority, shared = state_archive.h, state_archive.readout, state_archive.authority, state_archive.shared
NAME = "M5_FROZEN_RAW_INPUT_PREFIX_PARITY_20261214_002"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
DEADLINE = 2100
EXECUTION = {
    "class": "producer", "memory": "12G", "swap": "512M", "tasks_max": 64,
    "cpu_affinity": list(range(8)), "numerical_threads": 1, "deadline_seconds": DEADLINE,
}
LIMITS = {
    "max_invocations": 1, "raw_prefix_rebuilds": 1, "archive_snapshot_loads": 1,
    "current_archive_loads": 1, "native_forwards": 0, "model_constructions": 0,
    "fit_calls": 0, "normalization_fits": 0, "outcome_fields_decoded": 0,
}
PARENT_NAME = "M5_H4_TURN_NATIVE_LEVEL_20261214_001"
PARENT_KEY = PARENT_NAME.lower()
PARENT = signed._refs(
    PARENT_NAME,
    "32339d9dbd5bb23917b4559b7329d92c599977d2af9d301d48828c1f6ddca50f",
    "774bfb8e1ae4224d41587686798fca67274ff1de4d381bae758c6eb9d49469b4",
    "4dcffc915c18396d6c7c0e6fcc2377aa6f5f08340af58f21158b03f33245fb35",
    "2d0bc075474940b4fe504fe7775e40cf0d01155a49a0237b9e30c909eede80fb",
)
PREVIOUS_BOOT = signed._ref(PARENT_NAME + "_PHYSICAL_REBOOT/POSTBOOT_PROOF.json",
                            "265a8decf8eec46478c254a60fdeb3dd02e4d7679b130935c4502eef72e56459")
IDLE = authority.BootContext(NAME, PARENT["terminal"], PREVIOUS_BOOT, KEY)
CURRENT_ARRAY = state_archive.TARGET_ARRAY
FORM = signed.FORM
EXPECTED_SLOTS = (
    (0, 1_180_579, 1767308700000000000, 2, False, False),
    (127, 1_180_706, 1767346800000000000, 3, True, False),
    (255, 1_180_834, 1767385200000000000, 3, True, False),
)
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_frozen_raw_input_prefix_run_v1.py",
    "gx1/audit/native_m5_frozen_raw_input_prefix_v1.py",
    "gx1/audit/native_m5_frozen_raw_input_compare_v1.py",
    "tests/test_native_m5_frozen_raw_input_prefix_v1.py",
    "tests/test_native_m5_frozen_raw_input_compare_v1.py",
    "gx1/audit/native_m5_frozen_turn_issue_parity_v1.py",
    "gx1/audit/native_m5_frozen_side_issue_bindings_v1.py",
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_run_v1.py",
    "gx1/audit/native_m5_turn_quiet_reference_v1.py",
    "gx1/audit/native_m5_h1_m5_later_dev_v1.py",
    "gx1/audit/native_m5_five_tf_genuine_features_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_data_v1.py",
    "gx1/audit/native_m5_later_full_day_targets_run_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/contracts/market_state_native_m5_issue_state_v1.py",
    "gx1/contracts/market_state_native_m5_targets_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
    *cache.SOURCE_PATHS,
)))


def need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_RAW_INPUT_PREFIX_" + detail)


def require_no_cuda_context():
    torch = sys.modules.get("torch")
    need(torch is None or not torch.cuda.is_initialized(), "NO_CUDA_CONTEXT")


def _same_boot(left, right):
    # The Windows UTC boot estimate can move after clock synchronization.
    # Match the independently reported boot counter, event and WSL instance.
    identity = ("physical_windows_boot_id", "event_record_id", "event_utc", "wsl_boot_id")
    return all(left[key] == right[key] for key in identity)


def unique_refs(refs):
    by_path = {}
    for ref in refs:
        path = h.typed(ref)
        need(path not in by_path or by_path[path] == ref, "CONFLICTING_REF:" + str(path))
        by_path[path] = ref
    return list(by_path.values())


def input_metadata():
    """Authenticate prior certificates and inspect only canonical Parquet footers."""
    require_no_cuda_context()
    parent_plan, parent_result, parent_manifest = signed._completed(PARENT_NAME, PARENT)
    boot_doc = h.read(PREVIOUS_BOOT)
    boot_scope = h.read(boot_doc["scope"])
    collector = boot_scope["collector"]
    boot = boot_doc["after"]
    need(parent_plan["boot"] == PREVIOUS_BOOT and parent_result["native_fit_calls"] == 0
         and parent_result["native_forwards"] == 0 and boot["physical_windows_boot_id"] == 61
         and boot_doc["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED"
         and boot_doc["observation"]["source"] == boot_doc["observation"]["source_bookend"] == collector,
         "EXACT_COMPLETED_H4_AND_BOOT")

    form_plan, form_result, form_manifest = signed._completed(signed.FORM_NAME, FORM)
    headers_target = state_archive.TARGET
    _, target_result, target_manifest = signed._completed(
        state_archive.TARGET_NAME, headers_target, CURRENT_ARRAY
    )
    target_archive = target_result["target_archive"]
    payloads = form_plan["bound"]["payloads"]
    donor = form_plan["bound"]["cache"]["donor"]
    donor_plan_ref = donor["original"]["plan"]
    donor_inputs = h.read(donor_plan_ref)["inputs"]
    normalization_ref, binding_ref = donor_inputs["normalization"], donor_inputs["input_binding"]
    need(normalization_ref["sha256"] == "f0c732258919d8e9d940001ad5ee94bd115106c84dfe184785f3156862f7a65f"
         and binding_ref["sha256"] == "0776198f64f0d5da7b07c880a66ea833f22e339e8295675dc25d86b9618807ba",
         "EXACT_FROZEN_F1_METADATA")
    normalization, input_binding = h.read(normalization_ref), h.read(binding_ref)
    slots = tuple((row["slot"], row["source_row"], row["issue_ns"], row["state_code"],
                   row["direction_known"], row["current_up"]) for row in form_result["slots"])
    need(slots == EXPECTED_SLOTS and form_result["payload_refs"] == payloads
         and form_result["original_b256_exact"] is form_result["all_causal_padded_rows_exact"] is True
         and form_result["m15_curve_parity_qualified"] is form_result["separate_causal_issue_gathers_exact"] is True
         and form_result["fit_calls"] == form_result["outcome_fields_decoded"] == 0
         and form_result["known_m15_direction_rows"] == 2
         and form_plan["bound"]["later_state_result"] == headers_target["result"]
         and form_plan["bound"]["later_state_terminal"] == headers_target["terminal"]
         and form_plan["bound"]["later_state_FINAL"] == headers_target["final"]
         and payloads["later_current_state"] == target_archive["arrays"] == CURRENT_ARRAY
         and target_result["capture_axis"] == state_archive.AXIS,
         "EXACT_SIGNED_ISSUE_FORM_AND_CURRENT_ARCHIVE")
    headers = target_archive["array_headers"]
    for key in parity.STATE_KEYS:
        axis = key in ("issue_ns", "source_rows")
        shape = [state_archive.AXIS["rows"]] if axis else [state_archive.AXIS["rows"], 5]
        need(headers[key]["shape"] == shape and headers[key]["dtype"] == ("<i8" if axis else "|b1")
             and (not axis or headers[key]["sha256"] == state_archive.AXIS[key + "_sha256"]),
             "EXACT_ARCHIVED_CURRENT_HEADER:" + key)

    raw_refs = raw.declared_raw_inputs()
    info = raw.prepare()
    feature_snapshot = info["feature_snapshot"]
    feature_archive = info["feature_archive"]
    raw_parts = info["feature_source_spec"]["parts"]
    need(raw_refs == info["raw_inputs"] == [{key: part[key] for key in ("path", "sha256")} for part in raw_parts]
         and len(raw_refs) == 18 and sum(len(part["row_groups"]) for part in raw_parts) == 417
         and info["feature_source_spec"]["cutoff_ns"] == EXPECTED_SLOTS[-1][2] + 300_000_000_000
         and feature_snapshot == donor["rolling"]["feature_snapshot"]
         and feature_archive == donor["rolling"]["feature_archive"] == payloads["feature_archive"],
         "EXACT_RAW_PREFIX_AND_ARCHIVED_PROVIDER")
    metadata = unique_refs([
        *PARENT.values(), parent_manifest, PREVIOUS_BOOT, boot_doc["scope"], collector,
        *FORM.values(), form_manifest, *headers_target.values(), target_manifest,
        donor_plan_ref, normalization_ref, binding_ref, feature_snapshot, *info["metadata_inputs"],
    ])
    return {
        "raw": info, "collector": collector, "expected_boot": boot, "signed_result": form_result,
        "headers": headers, "normalization": normalization, "input_binding": input_binding, "metadata": metadata,
        "payloads": [*raw_refs, feature_archive, CURRENT_ARRAY],
    }


def plan_document(info):
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qualification = h.file_ref(QUALIFICATION)
    evidence = h.read(qualification, QUALIFICATION)
    need(evidence["source_commit"] == commit and type(evidence["cases_passed"]) is int
         and evidence["cases_passed"] > 0 and evidence["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and evidence["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {
        "name": NAME, "source_commit": commit, "qualification": qualification,
        "sources": [h.file_ref(h.REPO / name) for name in SOURCES],
        "parent": PARENT, "signed_issue_parity": FORM, "archived_current_state": state_archive.TARGET,
        "collector": info["collector"], "previous_boot": PREVIOUS_BOOT, "expected_boot": info["expected_boot"],
        "read_only_metadata": info["metadata"], "read_only_payloads": info["payloads"],
        "raw_prefix": info["raw"]["scope"], "current_archive_fields": list(parity.STATE_KEYS),
        "limits": LIMITS, "execution": EXECUTION, "fit_authorized": False, "TEST_authorized": False,
        "scope": "Rebuild the original pre-TEST native M5 technical inputs on the signed January B256 "
                 "and exact feature histories. Verify packed values and clocks across M5, M15, H1, H4 and D1, "
                 "the frozen warm representation and causal current FSM on the registered witness rows. "
                 "Inputs and current state only, no model inference, outcome decoding, or first-seen claim.",
    }


def policy_binding(binding, plan, active):
    ref = h.file_ref(h.POLICY)
    policy = h.read(ref, h.POLICY)
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    old, gate = policy[PARENT_KEY], policy[KEY]
    need(all(policy[flag] is False for flag in h.FLAGS) and inner["TEST_authorized"] is False
         and old["status"] == "COMPLETE_CONSUMED" and old["remaining_invocations"] == 0
         and old["execution_authorized"] is old["relaunch_authorized"] is False
         and work["latest_terminal"] == old["terminal"] == PARENT["terminal"]
         and old["result"] == PARENT["result"] and old["FINAL_backup"] == PARENT["final"]
         and gate["plan"] == binding and gate["read_only_payloads"] == plan["read_only_payloads"]
         and gate["execution"] == plan["execution"]
         and gate["status"] == ("ADMITTED_ONE_USE" if active else "PREPARED")
         and gate["remaining_invocations"] == int(active) and gate["execution_authorized"] is active
         and gate["fit_authorized"] is gate["selection_authorized"] is gate["TEST_authorized"]
         is gate["relaunch_authorized"] is False, "EXACT_ONE_USE_PRODUCER_SCOPE")
    for node in (work, inner):
        need(node["prepared_plan"] == (None if active else binding)
             and node["active_plan"] == (binding if active else None)
             and node["active_stage"] == (KEY if active else None), "CURRENT_STAGE")
    return ref, gate


def measure(info, guard):
    raw_info = info["raw"]
    raw_refs = raw_info["raw_inputs"]
    guard["allowed"] = {ref["path"] for ref in raw_refs}
    need(all(h.file_ref(Path(ref["path"])) == ref for ref in raw_refs), "RAW_PAYLOAD_BYTE_IDENTITY")
    rebuilt, native_m5 = raw.rebuild(raw_info)
    print("Raw prefix rebuilt. Comparing signed inputs and current state.", file=sys.stderr, flush=True)

    feature_snapshot = raw_info["feature_snapshot"]
    feature_archive = raw_info["feature_archive"]
    guard["allowed"] = {feature_archive["path"], CURRENT_ARRAY["path"]}
    archived = cache.load_snapshot(feature_snapshot)
    current = readout.frozen_io.load_arrays(CURRENT_ARRAY, info["headers"], parity.STATE_KEYS)
    current = {key: data[:parity.BATCH].copy() for key, data in current.items()}
    result = comparison.compare(rebuilt, archived, native_m5, info["signed_result"], current,
                                info["normalization"], info["input_binding"])
    # Parquet data pages are read by the pinned Arrow owner for the exact row groups above.
    # The Python open counters cover byte verification and the two NPZs.
    guard["allowed"] = {ref["path"] for ref in info["payloads"]}
    return result


def operation(binding, plan, info, cap, guard, active):
    policy, gate = policy_binding(binding, plan, active)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    need(not ROOT.exists() and not ROOT.is_symlink() and not guard["open_counts"]
         and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "FRESH_NO_NUMERIC_PAYLOAD")
    if not active:
        IDLE.host_root.mkdir(exist_ok=True)
        boot, report, queued = authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
        need(_same_boot(boot, plan["expected_boot"]), "UNCHANGED_QUALIFIED_PHYSICAL_BOOT")
        return h.publish(PREFLIGHT, {"status": readout.late_targets.PASS, "plan": binding, "boot": boot,
                                     "observation": report, "execution": cap,
                                     "nonexecuting_maintenance": queued, "payload_opens": 0,
                                     "parquet_footer_metadata_only": True})
    proof = h.read(gate["preflight"], PREFLIGHT)
    need(proof["status"] == readout.late_targets.PASS and proof["plan"] == binding
         and proof["payload_opens"] == 0 and proof["parquet_footer_metadata_only"] is True,
         "EXACT_PREFLIGHT")
    h.fresh(proof["observation"]["completed_utc"])
    boot, _, queued = authority.observe(plan["collector"], binding, context=IDLE, prereboot=True)
    need(_same_boot(boot, proof["boot"]) and _same_boot(boot, plan["expected_boot"])
         and _same_boot(boot, h.current_live_boot()) and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0),
         "UNCHANGED_QUALIFIED_PHYSICAL_BOOT")
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "boot": boot,
                                           "execution": cap, "nonexecuting_maintenance": queued})

    def timeout(_signal, _frame):
        raise TimeoutError("FROZEN_RAW_INPUT_PREFIX_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    started = time.monotonic()
    try:
        print("Claimed raw input parity. Rebuilding the fixed prefix.", file=sys.stderr, flush=True)
        result = measure(info, guard)
        require_no_cuda_context()
        h.head_clear(plan["source_commit"])
        need(set(guard["open_counts"]) == guard["allowed"]
             and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in (
                 *plan["read_only_payloads"], *plan["read_only_metadata"], *plan["sources"]
             ))
             and h.file_ref(PLAN) == binding and h.file_ref(h.POLICY) == policy
             and _same_boot(boot, h.current_live_boot()), "EXACT_SOURCE_POLICY_PAYLOAD_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result_ref = h.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "parity": result, "probe_qualified": result["exact"],
            "payload_opens": guard["open_counts"],
            "raw_prefix": plan["raw_prefix"], "current_archive_fields": plan["current_archive_fields"],
            "fit_calls": 0, "native_fit_calls": 0, "normalization_fits": 0, "native_forwards": 0,
            "model_constructions": 0, "cuda_initialized": False, "outcome_fields_decoded": 0,
            "test_data_used": False,
            "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak,
        })
        terminal = readout.terminal.terminal_document(binding, claim, result=result_ref)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, plan, phase):
    if phase == "SOURCE":
        refs = [binding, plan["qualification"], *plan["sources"], *plan["read_only_metadata"]]
    else:
        end_ref = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(end_ref)
        claim = h.read(end["claim"])
        policy, lane = policy_binding(binding, plan, True)
        complete = end["status"] == "COMPLETE" and end["source_unchanged"] is True
        failed = end["status"] == "FAILED_CONSUMED" and end["source_unchanged"] is None
        need(end["plan"] == binding and end["test_data_used"] is False and claim["policy"] == policy
             and (complete or failed), "EXACT_FINAL_POLICY")
        refs = [binding, end_ref, end["claim"], policy, lane["SOURCE_backup"], lane["preflight"], h.file_ref(RUN_LOG)]
        if complete:
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in unique_refs(refs)}
    need(all(path.suffix in (".json", ".py", ".sh", ".log") for path in members)
         and members.get(PLAN) == binding, "EXACT_METADATA_ARCHIVE")
    return authority.write_local_archive(NAME, KEY, phase, binding, members, shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.phase != "plan" and not args.sha256:
        parser.error("--sha256 is required after plan")
    cap = require_capped_cpu_research_producer_execution() if args.phase == "run" else h.capped()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python", "EXACT_CAPPED_CPU")
    guard = readout.capture.payload_guard()
    if args.phase == "FINAL":
        binding = {"path": str(PLAN), "sha256": args.sha256}
        plan = h.read(binding, PLAN)
        h.head_clear(plan["source_commit"])
        result = archive_phase(binding, plan, args.phase)
    else:
        info = input_metadata()
        plan = plan_document(info)
        need(not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
             "METADATA_ONLY_PLAN")
        if args.phase == "plan":
            result = h.publish(PLAN, plan)
        else:
            binding = {"path": str(PLAN), "sha256": args.sha256}
            need(h.read(binding, PLAN) == plan, "EXACT_PLAN")
            if args.phase == "SOURCE":
                result = archive_phase(binding, plan, args.phase)
            else:
                result = operation(binding, plan, info, cap, guard, args.phase == "run")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
