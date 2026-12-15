"""One use of the frozen AUX0 checkpoint for a six-batch CPU capture witness."""

import argparse
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    if not sys.dont_write_bytecode or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("AUX0_SIDE_CAPTURE_EXACT_CPU_PROCESS")
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_h1_linear_host_v1 as storage
from gx1.audit import native_m5_h1_m5_context_v1 as archives
from gx1.audit import native_m5_price_fact_aux0_cursor_run_v1 as cursor
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

KEY = "aux0_frozen_price_side_readout"
PLAN_NAME = "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_WITNESS_20261215_001"
ROOT = host.EVIDENCE / PLAN_NAME
PLAN = ROOT.with_name(PLAN_NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(PLAN_NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(PLAN_NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(PLAN_NAME + "_RUN.log")
SOURCE_RECEIPT = archives.archive_paths("SOURCE", name=PLAN_NAME)[2]
PREVIOUS = storage.EARLY_DEV_FIT_BOOT.previous_terminal
CLOSED_FLAGS = (*host.FLAGS, "tf32_allowed")
GATE_RESULT = cursor.ref(cursor.OLD_GATE + "/RESULT.json",
                         "a7c8c3ab9cea508d3eeb68707a5008628d733628cf36a43835c35e1438a713fe")
PAYLOADS = ("feature_archive", "train_truth", "june_aux0_prediction", "aux0_checkpoint")
OUTPUT_NAME = "HIDDEN.npz"
FORWARDS = 6
ROWS = FORWARDS * frozen.contract.BATCH_ROWS
DEADLINE = 300
PREFLIGHT_PASS = "READY_NO_MODEL_NO_BINARY_PAYLOAD"
SOURCE_PATHS = (
    "gx1/audit/native_m5_price_fact_frozen_side_capture_run_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_capture_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_v1.py",
    "gx1/audit/native_m5_price_fact_order_scores_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/audit/native_m5_price_fact_aux0_cursor_run_v1.py",
    "gx1/audit/native_m5_price_fact_session_gate_v1.py",
    "gx1/audit/native_m5_price_fact_study_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
    "gx1/audit/native_m5_first_hit_opportunity_frozen_eval_v1.py",
    "gx1/audit/native_m5_full_direction_study_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_price_fact_frozen_side_readout_v1.py",
    "tests/test_native_m5_price_fact_frozen_side_capture_run_v1.py",
)


def require(ok, rule):
    if not ok:
        raise ValueError("AUX0_SIDE_CAPTURE_" + rule)


def _bound_ref(ref, path):
    return (type(ref) is dict and set(ref) == {"path", "sha256"} and ref["path"] == str(path)
            and type(ref["sha256"]) is str and re.fullmatch("[0-9a-f]{64}", ref["sha256"]) is not None)


def policy_binding(policy, binding, *, active):
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = work[KEY]
    require(lane == policy[KEY] and _bound_ref(binding, PLAN) and lane["plan"] == binding
            and lane["state"] == ("ACTIVE" if active else "PREPARED")
            and lane["execution_authorized"] is active
            and all(policy.get(flag) is False for flag in CLOSED_FLAGS)
            and work["TEST_authorized"] is lane["TEST_authorized"] is lane["training_authorized"]
            is lane["research_fit_authorized"] is False
            and type(lane["remaining_invocations"]) is int and lane["remaining_invocations"] == 1
            and current["latest_terminal"] == PREVIOUS, "EXACT_ONE_USE_POLICY")
    require(all(node["active_plan"] == (binding if active else None)
                and node["active_stage"] == (KEY if active else None)
                and node["prepared_plan"] == (None if active else binding) for node in (current, work)),
            "EXACT_STAGE_OWNERS")
    if active:
        require(_bound_ref(lane["preflight"], PREFLIGHT) and _bound_ref(lane["SOURCE_backup"], SOURCE_RECEIPT),
                "BOUND_PREFLIGHT_AND_SOURCE")
    return lane


def source_refs(gate_plan):
    frozen_owners = {path: digest for path, digest in gate_plan["source_owners"].items()
                     if path.startswith(("gx1/models/", "gx1/features/"))}
    current = {path: host.file_ref(host.REPO / path)
               for path in dict.fromkeys((*SOURCE_PATHS, *frozen_owners))}
    require(bool(frozen_owners) and all(current[path]["sha256"] == digest
                                       for path, digest in frozen_owners.items()), "ORIGINAL_MODEL_AND_FEATURE_OWNERS")
    return list(current.values())


def plan_document(qualification):
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    scope = host.read(qualification, QUALIFICATION)
    parent = cursor.PARENTS
    gate = host.read(parent["gate_plan"])
    terminal = host.read(parent["gate_terminal"])
    result = host.read(GATE_RESULT)
    require(terminal["plan"] == parent["gate_plan"] and terminal["result"] == GATE_RESULT
            and terminal["status"] == "COMPLETE" and terminal["test_data_used"] is False
            and result["plan"] == parent["gate_plan"], "AUTHENTIC_GATE_CONTROL")
    prior = host.read(PREVIOUS)
    require(prior["status"] == "COMPLETE" and prior["test_data_used"] is False, "AUTHENTIC_PREVIOUS_TERMINAL")
    sources = source_refs(gate)
    require(scope["source_commit"] == commit and scope["real_payloads_opened"] is False
            and scope["focused_tests_passed"] > 0 and scope["sources"] == sources, "EXACT_SOURCE_QUALIFICATION")
    june_plan = host.read(gate["inputs"]["june_plan"])
    aux_receipt = june_plan["inputs"][frozen.contract.ABLATION_PARENT_INPUTS["receipt"]]
    require(june_plan["inputs"][frozen.contract.ABLATION_PARENT_INPUTS["checkpoint"]] == gate["inputs"]["aux0_checkpoint"]
            and june_plan["inputs"][frozen.contract.ABLATION_PARENT_INPUTS["plan"]] == parent["aux0_plan"],
            "AUTHENTIC_AUX0_FINAL")
    inputs = {**{key: gate["inputs"][key] for key in PAYLOADS},
              "gate_plan": parent["gate_plan"], "gate_result": GATE_RESULT,
              "aux0_plan": parent["aux0_plan"], "aux0_checkpoint_receipt": aux_receipt}
    return {"name": PLAN_NAME, "source_commit": commit, "qualification": qualification, "sources": sources,
            "inputs": inputs, "parents": [*parent.values(), GATE_RESULT, aux_receipt, PREVIOUS],
            "output_root": str(ROOT), "output_names": [OUTPUT_NAME],
            "scope": {"forwards": FORWARDS, "rows": ROWS, "train_panel_batches": gate["panels"],
                      "june_batches": [0], "june_outcomes_allowed": False, "fit_authorized": False,
                      "TEST_authorized": False},
            "execution": {"class": "producer", "device": "cpu", "memory": "12G", "swap": "512M",
                          "deadline_seconds": DEADLINE, "maximum_invocations": 1}}


def _archive(label, binding, refs):
    members = {host.typed(ref): ref for ref in refs}
    require(len(members) == len(refs), "DISTINCT_ARCHIVE_REFS")
    return storage.write_local_archive(PLAN_NAME, KEY, label, binding, members,
                                       archives.archive_paths(label, name=PLAN_NAME))


def require_capture(measured, arrays):
    counts = measured["counts"]
    require(set(arrays) == {"issue_ns", "source_rows", "hidden"}
            and all(len(array) == ROWS for array in arrays.values())
            and counts["NN_forwards"] == counts["provider_packet_gathers"] == FORWARDS
            and counts["forward_rows"] == ROWS and measured["exact_backbone_and_up_input_bytes"] is True
            and all(measured[name] == 0 for name in ("updates", "optimizer_constructions", "fit_calls", "june_outcome_arrays_decoded"))
            and measured["cuda_initialized"] is measured["test_data_used"] is False, "EXACT_CPU_CAPTURE_WORK")


def _run(binding, plan, policy_ref, cap, guard):
    from gx1.audit import native_m5_price_fact_frozen_side_capture_v1 as worker
    from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz

    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "cap": cap,
                                               "remaining_invocations": 0, "observed_utc": host.stamp()})
    print(f"Frozen AUX0 capture claimed, {FORWARDS} B96 forwards", flush=True)
    start = time.monotonic()
    handler = signal.signal(signal.SIGALRM, cursor.timeout)
    signal.alarm(DEADLINE)
    try:
        cpu = cursor.gate.torch
        guard["enabled"] = True
        with patch.object(cpu.optim.Optimizer, "__init__", cursor.forbidden), \
             patch.object(cpu, "save", cursor.forbidden), \
             patch.object(cpu.autograd, "backward", cursor.forbidden), \
             patch.object(cpu.autograd, "grad", cursor.forbidden), \
             patch.object(cpu.Tensor, "backward", cursor.forbidden):
            measured, arrays = worker.capture(plan["inputs"])
        require_capture(measured, arrays)
        require(not cpu.cuda.is_initialized(), "NO_CUDA_INITIALIZATION")
        output = _publish_direction_path_npz(ROOT, OUTPUT_NAME, arrays)
        guard["enabled"] = False
        opens = {plan["inputs"][key]["path"] for key in PAYLOADS} | {str(ROOT / OUTPUT_NAME)}
        require(set(guard["physical_payload_opens"]) == opens and not guard["denied_attempts"]
                and not FIREWALL["denied_attempts"] and host.file_ref(host.POLICY) == policy_ref
                and host.file_ref(PLAN) == binding and plan == plan_document(plan["qualification"]), "FROZEN_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        require(0 < peak <= cap["memory_max"], "MEASURED_CAPTURE_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "capture": output,
                              "measured": measured, "payload_guard": guard, "peak_memory_bytes": peak,
                              "elapsed_seconds": time.monotonic() - start, "optimizer_updates": 0,
                              "june_target_rows": 0, "test_data_used": False})
        terminal = cursor.gate.finish(binding, claim, result=result)
    except BaseException as error:
        guard["enabled"] = False
        host.publish(ROOT / "TERMINAL.json", {**cursor.gate.finish(binding, claim, error=error), "payload_guard": guard})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    require(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "EXACT_CPU_PROCESS")
    require(re.fullmatch("[0-9a-f]{64}", args.sha256) is not None, "EXACT_PLAN_DIGEST")
    cap = (require_capped_cpu_research_producer_execution() if args.phase in ("preflight", "run") else host.capped())
    if args.phase == "plan":
        require(not ROOT.exists() and not ROOT.is_symlink(), "FRESH_ROOT")
        plan = plan_document({"path": str(QUALIFICATION), "sha256": args.sha256})
        print(host.publish(PLAN, plan), flush=True)
        return
    binding = {"path": str(PLAN), "sha256": args.sha256}
    plan = host.read(binding, PLAN)
    require(plan == plan_document(plan["qualification"]), "EXACT_PLAN_REBUILD")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(host.read(policy_ref), binding, active=args.phase in ("run", "FINAL"))
    if args.phase == "FINAL":
        terminal_ref = host.file_ref(ROOT / "TERMINAL.json")
        terminal = host.read(terminal_ref)
        claim = host.read(terminal["claim"])
        require(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                and terminal["test_data_used"] is False
                and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"), "AUTHENTIC_TERMINAL")
        refs = [binding, terminal_ref, terminal["claim"], policy_ref, lane["preflight"],
                lane["SOURCE_backup"], host.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            result = host.read(terminal["result"])
            refs.extend([terminal["result"], result["capture"]["arrays"]])
        print(_archive("FINAL", binding, refs), flush=True)
        return
    require(not ROOT.exists() and not ROOT.is_symlink(), "FRESH_ROOT")
    if args.phase == "SOURCE":
        print(_archive("SOURCE", binding, [binding, plan["qualification"], *plan["sources"], *plan["parents"]]), flush=True)
        return
    guard = frozen._price_fact_dev_payload_guard(plan)
    from gx1.audit import native_m5_price_fact_frozen_side_capture_v1 as worker

    worker.prepare(plan["inputs"])
    if args.phase == "preflight":
        require(not guard["physical_payload_opens"] and not guard["denied_attempts"], "NO_PAYLOAD_PREFLIGHT")
        result = host.publish(PREFLIGHT, {"status": PREFLIGHT_PASS, "plan": binding, "cap": cap})
    else:
        archives.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=PLAN_NAME)
        proof = host.read(lane["preflight"], PREFLIGHT)
        require(proof["status"] == PREFLIGHT_PASS and proof["plan"] == binding, "AUTHENTIC_PREFLIGHT")
        result = _run(binding, plan, policy_ref, cap, guard)
    print(result, flush=True)


if __name__ == "__main__":
    main()
