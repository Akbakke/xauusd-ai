"""Signed, one-use CUDA parity and timing witness for the frozen AUX0 price input."""

import argparse
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_frozen_sequence_cuda_probe_run_v1 as guarded
from gx1.audit import native_m5_h1_linear_host_v1 as storage
from gx1.audit import native_m5_h1_m5_context_v1 as archives
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen
from gx1.audit import native_m5_price_fact_order_host_v1 as host

core, guards = guarded.core, guarded.guards
NAME = "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_WITNESS_20261215_001"
KEY = "aux0_frozen_price_side_cuda_witness"
PREFIX = guarded.PREFIX
LIMITS = guarded.GUARD_LIMITS
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
RUNTIME = ROOT.with_name(NAME + "_RUNTIME.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
LOG = ROOT.with_name(NAME + "_RUN.log")
OUTPUT = "HIDDEN.npz"
PREFLIGHT_PASS = guarded.PREFLIGHT_PASS
CPU_NAME = "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_WITNESS_20261215_001"
FORWARDS = 6
ROWS = FORWARDS * frozen.contract.BATCH_ROWS
CPU_REFS = {
    "plan": {"path": str(host.EVIDENCE / (CPU_NAME + "_PLAN.json")),
             "sha256": "607feda8d0af2e2ac7c3c0a984d763ba8a817c1ccec5b2fa1f945c877a4c4692"},
    "terminal": {"path": str(host.EVIDENCE / CPU_NAME / "TERMINAL.json"),
                 "sha256": "e9244973f0b38fdd27e393574f5459bb025bced862afd22cdcb1fb0ee9ef5cd0"},
    "final": {"path": str(archives.archive_paths("FINAL", name=CPU_NAME)[2]),
              "sha256": "8b471f1a530794bc6d9984748c042ddf86e0323011c939067ef0deab04cd33a6"},
}


def require(ok, detail):
    if not ok:
        raise ValueError("AUX0_SIDE_CUDA_" + detail)


def source_refs(cpu):
    extra = (
        "gx1/audit/native_m5_price_fact_frozen_side_cuda_capture_run_v1.py",
        "gx1/audit/native_m5_price_fact_frozen_side_cuda_capture_v1.py",
        "gx1/audit/native_m5_frozen_sequence_cuda_probe_run_v1.py",
        "gx1/audit/native_m5_low_adverse_data_v1.py",
        "gx1/audit/native_future_state_training_v1.py",
        "gx1/audit/qualify_native_m5_full_gc_direction_v1.py",
        "scripts/gx1_guarded_trainer_exec.sh",
        "scripts/gx1_host_telemetry_bridge_query.sh",
        "tests/test_gx1_capped_run_contract.py",
    )
    refs = {ref["path"]: host.file_ref(Path(ref["path"])) for ref in cpu["sources"]}
    require(all(refs[ref["path"]] == ref for ref in cpu["sources"]
                if Path(ref["path"]).is_relative_to(host.REPO / "gx1/models")
                or Path(ref["path"]).is_relative_to(host.REPO / "gx1/features")),
            "ORIGINAL_CPU_MODEL_AND_FEATURE_OWNERS")
    refs.update((str(host.REPO / path), host.file_ref(host.REPO / path)) for path in extra)
    return list(refs.values())


def plan_document():
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    cpu = host.read(CPU_REFS["plan"])
    terminal = host.read(CPU_REFS["terminal"])
    result = host.read(terminal["result"])
    require(terminal["status"] == "COMPLETE" and terminal["test_data_used"] is False
            and terminal["plan"] == result["plan"] == CPU_REFS["plan"]
            and result["measured"]["exact_backbone_and_up_input_bytes"] is True
            and result["capture"]["array_headers"]["hidden"]["shape"] == [ROWS, 128],
            "COMPLETE_EXACT_CPU_WITNESS")
    qref, runtime = host.file_ref(QUALIFICATION), host.file_ref(RUNTIME)
    q, live = host.read(qref), host.read(runtime)
    core.future_cuda_require_runtime(live)
    sources = source_refs(cpu)
    require(q["source_commit"] == live["source_commit"] == commit and q["real_payloads_opened"] is False
            and q["focused_tests_passed"] > 0 and q["signed_shell_route_tests_passed"] is True
            and q["sources"] == sources, "EXACT_CUDA_SOURCE_AND_RUNTIME")
    return {"name": NAME, "source_commit": commit, "source_qualification": qref, "sources": sources,
            "runtime_proof": runtime, "metadata": {"runtime": live}, "cpu": CPU_REFS,
            "cpu_result": terminal["result"], "inputs": {**cpu["inputs"], "cpu_capture": result["capture"]["arrays"]},
            "output_root": str(ROOT), "output_names": [OUTPUT], "scope": cpu["scope"],
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": LIMITS},
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}


def policy_binding(policy, binding, *, active):
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = work[KEY]
    require(lane == policy[KEY] and lane["plan"] == binding
            and lane["state"] == ("ACTIVE" if active else "PREPARED") and lane["execution_authorized"] is active
            and all(policy.get(key) is False for key in (*host.FLAGS, "tf32_allowed"))
            and lane["training_authorized"] is lane["research_fit_authorized"] is lane["TEST_authorized"]
            is work["TEST_authorized"] is False and type(lane["remaining_invocations"]) is int
            and lane["remaining_invocations"] == 1 and current["latest_terminal"] == CPU_REFS["terminal"],
            "EXACT_ONE_USE_POLICY")
    require(all(node["prepared_plan"] == (None if active else binding)
                and node["active_plan"] == (binding if active else None)
                and node["active_stage"] == (KEY if active else None) for node in (current, work)), "EXACT_STAGE_OWNERS")
    return lane


def validate_route(binding, preflight):
    args = ["--plan-json", str(PLAN), "--plan-sha256", binding["sha256"]]
    if preflight:
        args.append("--preflight")
    expected = {PREFIX: "true", PREFIX + "_PLAN_JSON": str(PLAN), PREFIX + "_PLAN_SHA256": binding["sha256"],
                "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false", "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
                "GX1_POWER_BENCHMARK_SCOPE_SHA256": ""}
    expected.update({"GX1_TRAINER_" + key: str(value) for key, value in LIMITS.items()})
    require(sys.argv[1:] == args and all(os.environ.get(key) == value for key, value in expected.items())
            and all(key in expected or value in ("", "false")
                    for key, value in os.environ.items() if key.startswith("GX1_NATIVE_")), "EXACT_GUARDED_ROUTE")


def monitor_path(raw):
    path = Path(raw)
    require(path.parent == host.EVIDENCE and re.fullmatch(r"\." + re.escape(NAME) + r"\.guard\.[A-Za-z0-9]+\.log", path.name)
            and path.is_file() and not path.is_symlink() and path.resolve() == path, "EXACT_SIGNED_MONITOR")
    return path


def compare_capture(arrays, cpu_ref, cpu_headers):
    require(host.file_ref(Path(cpu_ref["path"])) == cpu_ref, "BOUND_CPU_CAPTURE")
    with np.load(cpu_ref["path"], allow_pickle=False) as cpu:
        require(set(arrays) == set(cpu.files) == {"issue_ns", "source_rows", "hidden"}
                and all(arrays[key].dtype == cpu[key].dtype == np.int64
                        and np.array_equal(arrays[key], cpu[key]) for key in ("issue_ns", "source_rows")),
                "EXACT_CPU_CUDA_AXES")
        matrix = arrays["hidden"]
        reference = cpu["hidden"]
        require(matrix.shape == reference.shape == tuple(cpu_headers["hidden"]["shape"])
                and matrix.dtype == reference.dtype == np.float32
                and np.isfinite(matrix).all() and np.isfinite(reference).all(), "MATCHED_FINITE_HIDDEN")
        return float(np.max(np.abs(matrix.astype(np.float64) - reference)))


def _forbid_update(*args, **kwargs):
    raise RuntimeError("AUX0_SIDE_CUDA_CAPTURE_IS_READ_ONLY")


def run(binding, preflight):
    import torch

    from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_v1 as worker
    from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz

    require(not FIREWALL["denied_attempts"] and sys.dont_write_bytecode
            and Path(sys.executable).absolute() == host.REPO / ".venv/bin/python"
            and Path(sys.argv[0]).resolve() == Path(__file__).resolve(), "EXACT_CUDA_EXECUTABLE")
    validate_route(binding, preflight)
    cap = guards.require_guarded_cuda_trainer_execution()
    monitor = monitor_path(os.environ["GX1_TRAINER_GUARD_LOG_PATH"])
    plan = host.read(binding, PLAN)
    require(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(host.read(policy_ref), binding, active=not preflight)
    archives.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=NAME)
    archives.archive_verified(CPU_REFS["final"], CPU_REFS["plan"], "FINAL", name=CPU_NAME)
    guard = frozen._price_fact_dev_payload_guard(plan)
    inputs = {key: value for key, value in plan["inputs"].items() if key != "cpu_capture"}
    prepared = worker.prepare(inputs)
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    archived_runtime = prepared["restore_plan"]["metadata"]["runtime"]
    require(all(live[key] == archived_runtime[key] for key in ("gpu", "library_versions")),
            "MATCHED_ARCHIVED_JUNE_NUMERICAL_RUNTIME")
    power_scope = {"plan_value": plan, "live_runtime": live}
    initial_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
    cap = {**cap, "guard_log_path": str(monitor), "power_proof_before": initial_power}
    require(not guard["physical_payload_opens"] and not guard["denied_attempts"], "NO_BINARY_PREFLIGHT")
    if preflight:
        return host.publish(PREFLIGHT, {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap})
    proof = host.read(lane["preflight"], PREFLIGHT)
    require(proof["status"] == PREFLIGHT_PASS and proof["plan"] == binding, "EXACT_PREFLIGHT")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                               "remaining_invocations": 0, "observed_utc": host.stamp()})
    print(f"Signed AUX0 CUDA capture claimed, {FORWARDS} B96 forwards", flush=True)
    start = time.monotonic()

    def timeout(_signum, _frame):
        raise TimeoutError("AUX0_CUDA_WITNESS_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(LIMITS["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        with patch.object(torch.optim.Optimizer, "__init__", _forbid_update), \
             patch.object(torch, "save", _forbid_update), \
             patch.object(torch.autograd, "backward", _forbid_update), \
             patch.object(torch.autograd, "grad", _forbid_update), \
             patch.object(torch.Tensor, "backward", _forbid_update):
            measured, arrays = worker.capture(inputs, runtime=live)
        counts = measured["counts"]
        require(counts["NN_forwards"] == counts["provider_packet_gathers"] == FORWARDS
                and counts["forward_rows"] == ROWS and measured["exact_backbone_and_up_input_bytes"] is True
                and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                       "june_outcome_arrays_decoded"))
                and measured["exact_archived_june_cuda_logits"] is measured["cuda_initialized"] is True
                and measured["test_data_used"] is False, "EXACT_WITNESS_WORK")
        cpu_result = host.read(plan["cpu_result"])
        difference = compare_capture(arrays, plan["inputs"]["cpu_capture"], cpu_result["capture"]["array_headers"])
        capture = _publish_direction_path_npz(ROOT, OUTPUT, arrays)
        # Audit hooks stay installed through runtime exit. The binary set is closed after capture.
        guard["enabled"] = False
        end_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
        expected_opens = {plan["inputs"][key]["path"] for key in worker.PAYLOAD_KEYS}
        expected_opens.update((plan["inputs"]["cpu_capture"]["path"], str(ROOT / OUTPUT)))
        require(core.physical_windows_boot_id() == live["physical_windows_boot_id"]
                and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == live["wsl_boot_id"]
                and not FIREWALL["denied_attempts"] and not guard["denied_attempts"]
                and set(guard["physical_payload_opens"]) == expected_opens and host.file_ref(host.POLICY) == policy_ref
                and host.file_ref(PLAN) == binding and plan == plan_document(), "SIGNED_SOURCE_PAYLOAD_RUNTIME_BOOKENDS")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "capture": capture,
                              "measured": measured, "max_abs_CPU_CUDA_hidden_difference": difference,
                              "power_proof_before": initial_power, "power_proof_after": end_power,
                              "payload_guard": guard, "runtime": live, "test_data_used": False,
                              "job_seconds": time.monotonic() - start})
        terminal = {"exit_code": 0, "status": "COMPLETE", "plan": binding, "claim": claim, "result": result,
                    "remaining_invocations": 0, "relaunch_allowed": False, "test_data_used": False,
                    "source_unchanged": True}
    except BaseException as exc:
        guard["enabled"] = False
        host.publish(ROOT / "TERMINAL.json", {"exit_code": 1, "status": "FAILED_CONSUMED", "plan": binding,
                     "claim": claim, "result": None, "remaining_invocations": 0, "relaunch_allowed": False,
                     "test_data_used": False, "error_type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    require(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(host.read(policy_ref), binding, active=label == "FINAL")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"],
                *CPU_REFS.values(), plan["cpu_result"]]
    else:
        require(label == "FINAL", "ARCHIVE_LABEL")
        term_ref = host.file_ref(ROOT / "TERMINAL.json")
        term = host.read(term_ref)
        claim = host.read(term["claim"])
        require(term["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                and term["test_data_used"] is False and term["status"] in ("COMPLETE", "FAILED_CONSUMED"),
                "EXACT_ARCHIVE_TERMINAL")
        monitor = monitor_path(claim["execution"]["guard_log_path"])
        guarded.monitor_exit(monitor, term["status"] == "COMPLETE")
        refs = [binding, term_ref, term["claim"], policy_ref, lane["preflight"], lane["SOURCE_backup"],
                host.file_ref(LOG), host.file_ref(monitor)]
        if term["status"] == "COMPLETE":
            refs.extend((term["result"], host.read(term["result"])["capture"]["arrays"]))
    members = {host.typed(ref): ref for ref in refs}
    require(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return storage.write_local_archive(NAME, KEY, label, binding, members, archives.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    require(args.plan_json == PLAN and re.fullmatch("[0-9a-f]{64}", args.plan_sha256), "EXACT_PLAN")
    print(run({"path": str(PLAN), "sha256": args.plan_sha256}, args.preflight), flush=True)


if __name__ == "__main__":
    main()
