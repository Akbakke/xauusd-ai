"""One signed, protected CUDA replay and throughput probe of the frozen native donor."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    DIRECTION_IO = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_frozen_sequence_cuda_measure_v1 as science
from gx1.audit import native_m5_frozen_sequence_probe_run_v1 as cpu
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.contracts import gx1_capped_execution_v1 as guards


h = cpu.h
NAME = "M5_FROZEN_NATIVE_SEQUENCE_CUDA_PROBE_20261214_001"
KEY, PREFIX = NAME.lower(), "GX1_NATIVE_FROZEN_SEQUENCE_CUDA_PROBE"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
RUNTIME = ROOT.with_name(NAME + "_RUNTIME.json")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
CPU_TERMINAL = cpu.probe.pinned(cpu.ROOT / "TERMINAL.json",
                               "3a29caa8fa483fce797af733449ee62bc708e5189f044e223d40e2a6f0da14b8")
CPU_SOURCE = cpu.probe.pinned(cpu.archive.archive_paths("SOURCE", name=cpu.NAME)[2],
                             "9d54aff2943a4c866f32bbab19286177e0dea8b502a4897c63f98b95405ad9b8")
CPU_FINAL = cpu.probe.pinned(cpu.archive.archive_paths("FINAL", name=cpu.NAME)[2],
                            "efb68cea4e97a852fb335e71e13a80c3e14455151fdb3cb634da6af447826e12")
GUARD_LIMITS = {"MAX_WALL_SECONDS": 900, "MODEL_MAX_WALL_SECONDS": 870, "GPU_INDEX": 0,
                "GPU_MAX_POWER_LIMIT_W": 200, "GPU_MAX_POWER_DRAW_W": 210,
                "GPU_MAX_CORE_TEMP_C": 75, "GPU_MAX_MEMORY_TEMP_C": 80,
                "GPU_MAX_MEMORY_USED_MIB": 12288, "GPU_MONITOR_INTERVAL_SECONDS": 1,
                "CPU_MAX_TEMP_C": 80, "CPU_MAX_PACKAGE_POWER_W": 125,
                "HOST_MIN_AVAILABLE_MEMORY_BYTES": 8 * 1024**3,
                "HOST_MIN_COMMIT_HEADROOM_BYTES": 8 * 1024**3}


def need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_SEQUENCE_CUDA_" + detail)


def plan_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qref, runtime = h.file_ref(QUALIFICATION), h.file_ref(RUNTIME)
    proof, live = h.read(qref, QUALIFICATION), h.read(runtime, RUNTIME)
    core.future_cuda_require_runtime(live)
    need(proof["source_commit"] == live["source_commit"] == commit
         and proof["real_payloads_opened"] is False and proof["signed_shell_route_tests_passed"] is True
         and proof["focused_tests_passed"] > 0, "EXACT_SOURCE_AND_LIVE_METADATA")
    predecessor = h.read(CPU_TERMINAL)
    need(predecessor["status"] == "COMPLETE" and predecessor["test_data_used"] is False, "COMPLETE_CPU_WITNESS")
    bound = cpu.probe.bindings()
    contract = science.contract(cpu.probe.prepare(bound))
    files = tuple(dict.fromkeys((*science.SOURCES, Path(__file__).resolve().relative_to(h.REPO).as_posix(),
        "gx1/audit/native_m5_frozen_sequence_probe_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py", "gx1/contracts/gx1_capped_execution_v1.py",
        "scripts/gx1_capped_run.sh", "scripts/gx1_guarded_trainer_exec.sh", "scripts/gx1_host_telemetry_bridge_query.sh")))
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qref,
            "sources": [h.file_ref(h.REPO / path) for path in files],
            "runtime_proof": runtime, "metadata": {"runtime": live}, "bound": bound, "probe": contract,
            "cpu_predecessor": CPU_TERMINAL, "cpu_source": CPU_SOURCE, "cpu_final": CPU_FINAL,
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": GUARD_LIMITS},
            "payload_read_only": True, "fit_authorized": False, "TEST_authorized": False,
            "maximum_invocations": 1, "maximum_native_forwards": 9}


def validate_policy(policy, binding, preflight):
    gate = policy[KEY]
    work = policy["current_work"]
    current = work["direction_low_adverse_work"]
    need(all(policy[f] is False for f in h.FLAGS) and current["TEST_authorized"] is False
         and work["latest_terminal"] == CPU_TERMINAL and gate["plan"] == binding
         and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] is not preflight and gate["remaining_invocations"] == int(not preflight)
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False,
         "EXACT_CLOSED_FIT_POLICY")
    for node in (work, current):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def validate_route(binding, preflight, environ, argv):
    expected_args = ["--plan-json", str(PLAN), "--plan-sha256", binding["sha256"]]
    if preflight:
        expected_args.append("--preflight")
    need(argv[1:] == expected_args, "EXACT_WORKER_ARGUMENTS")
    expected = {PREFIX: "true", PREFIX + "_PLAN_JSON": str(PLAN), PREFIX + "_PLAN_SHA256": binding["sha256"],
                "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
                "GX1_POWER_BENCHMARK_SCOPE_JSON": "", "GX1_POWER_BENCHMARK_SCOPE_SHA256": ""}
    expected.update({"GX1_TRAINER_" + k: str(v) for k, v in GUARD_LIMITS.items()})
    need(all(environ.get(k) == v for k, v in expected.items())
         and all(k in expected or v in ("", "false") for k, v in environ.items() if k.startswith("GX1_NATIVE_")),
         "EXACT_GUARDED_ROUTE_ENVIRONMENT")


def monitor_path(environ):
    path = Path(environ["GX1_TRAINER_GUARD_LOG_PATH"])
    need(path.parent == h.EVIDENCE and re.fullmatch(r"\." + re.escape(NAME) + r"\.guard\.[A-Za-z0-9]+\.log", path.name)
         and path.is_file() and not path.is_symlink() and path.resolve() == path, "EXACT_SIGNED_MONITOR_LOG")
    return path


def run(binding, preflight):
    need(DIRECTION_IO["denied_attempts"] == 0 and sys.dont_write_bytecode
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python"
         and Path(sys.argv[0]).resolve() == Path(__file__).resolve(), "EXACT_WORKER_AND_FIREWALL")
    validate_route(binding, preflight, os.environ, sys.argv)
    cap = guards.require_guarded_cuda_trainer_execution()
    path = monitor_path(os.environ)
    plan = h.read(binding, PLAN)
    need(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    pref = h.file_ref(h.POLICY)
    gate = validate_policy(h.read(pref), binding, preflight)
    cpu.archive.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    predecessor = h.read(CPU_TERMINAL)
    for label, ref in (("SOURCE", CPU_SOURCE), ("FINAL", CPU_FINAL)):
        cpu.archive.archive_verified(ref, predecessor["plan"], label, name=cpu.NAME)
    prepared = cpu.probe.prepare(plan["bound"])
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    power_scope = {"plan_value": plan, "live_runtime": live}
    start_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
    cap = {**cap, "guard_log_path": str(path), "power_proof_before": start_power}
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    proof = h.read(gate["preflight"], PREFLIGHT)
    need(proof["status"] == PREFLIGHT_PASS and proof["plan"] == binding, "EXACT_PREFLIGHT")
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": pref, "execution": cap, "observed_utc": h.stamp()})
    start = time.monotonic()
    doc = cpu.probe.links.baseline.terminal_document

    def timeout(_sig, _frame):
        raise TimeoutError("FROZEN_SEQUENCE_CUDA_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(GUARD_LIMITS["MODEL_MAX_WALL_SECONDS"])
    try:
        payloads = plan["bound"]["payloads"]
        payload_guard = cpu.read_only_payloads(payloads, ROOT)
        out = science.measure(prepared, live)
        need(out["native_forwards"] == plan["maximum_native_forwards"]
             and out["fit_calls"] == out["optimizer_constructions"] == out["normalization_fits"] == 0
             and out["exact_unchanged_model_RNG_modes_and_raw_inputs"] is True
             and out["test_data_used"] is out["rolling_probabilities_scored"] is False,
             "EXACT_NO_FIT_PROBE_EXECUTION")
        end_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
        need(core.physical_windows_boot_id() == live["physical_windows_boot_id"]
             and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == live["wsl_boot_id"],
             "ACTUAL_SAME_WINDOWS_AND_WSL_BOOT")
        opens = payload_guard["physical_payload_opens"]
        need(DIRECTION_IO["denied_attempts"] == payload_guard["denied_attempts"] == 0
             and set(opens) == {ref["path"] for ref in payloads.values()}
             and all(h.file_ref(Path(ref["path"])) == ref for ref in payloads.values())
             and h.file_ref(h.POLICY) == pref and plan == plan_document(), "ACTUAL_SOURCE_PAYLOAD_POLICY_BOOKENDS")
        result = h.publish(ROOT / "RESULT.json", {**out, "plan": binding, "claim": claim,
            "payload_opens": opens, "power_proof_before": start_power, "power_proof_after": end_power,
            "runtime": live, "test_data_used": False, "job_seconds": time.monotonic() - start})
        terminal = doc(binding, claim, result=result)
    except BaseException as exc:
        h.publish(ROOT / "TERMINAL.json", doc(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def monitor_exit(path, successful):
    records = path.read_text().splitlines()
    need(sum(" event=start " in line for line in records) == 1, "SINGLE_ACTUAL_GUARD_START")
    if successful:
        exits = [line for line in records if " event=exit " in line]
        need(len(exits) == 1, "HOST_MONITOR")
        need(" event=exit child_status=0 " in exits[0]
             and records.index(exits[0]) > next(i for i,line in enumerate(records) if " event=start " in line)
             and not any(" event=fatal " in line for line in records), "ACTUAL_MONITOR_COMPLETED")
        fields = [x.split("=", 1) for x in exits[0].split()[1:]]
        summary = dict(fields)
        need(len(summary) == len(fields), "ACTUAL_MONITOR_FIELDS")
        need(int(summary["telemetry_samples"]) > 0
             and 0 <= float(summary["peak_core_temp_c"]) <= GUARD_LIMITS["GPU_MAX_CORE_TEMP_C"]
             and 0 <= float(summary["peak_memory_temp_c"]) <= GUARD_LIMITS["GPU_MAX_MEMORY_TEMP_C"]
             and 0 <= float(summary["peak_power_draw_w"]) <= GUARD_LIMITS["GPU_MAX_POWER_DRAW_W"]
             and 0 <= int(summary["peak_memory_used_mib"]) <= GUARD_LIMITS["GPU_MAX_MEMORY_USED_MIB"],
             "ACTUAL_MONITOR_OBSERVATIONS")
        need(0 <= float(summary["peak_cpu_temp_c"]) <= GUARD_LIMITS["CPU_MAX_TEMP_C"]
             and 0 <= float(summary["peak_cpu_package_power_w"]) <= GUARD_LIMITS["CPU_MAX_PACKAGE_POWER_W"]
             and int(summary["min_host_available_bytes"]) >= GUARD_LIMITS["HOST_MIN_AVAILABLE_MEMORY_BYTES"]
             and int(summary["min_host_commit_headroom_bytes"]) >= GUARD_LIMITS["HOST_MIN_COMMIT_HEADROOM_BYTES"],
             "HOST_MONITOR")
        return summary
    return {"successful": False}


def archive_phase(binding, label):
    h.capped()
    plan = h.read(binding, PLAN)
    need(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"],
                CPU_TERMINAL, CPU_SOURCE, CPU_FINAL, *plan["bound"]["original"].values(),
                plan["bound"]["checkpoint_receipt"]]
    else:
        term = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(term)
        claim = h.read(terminal["claim"])
        policy = claim["policy"]
        need(terminal["plan"] == binding and terminal["test_data_used"] is False
             and h.file_ref(h.POLICY) == policy, "EXACT_MONITORED_TERMINAL")
        guard = monitor_path({"GX1_TRAINER_GUARD_LOG_PATH": claim["execution"]["guard_log_path"]})
        complete = terminal["status"] == "COMPLETE"
        monitor_exit(guard, complete)
        gate = h.read(policy)[KEY]
        refs = [binding, term, terminal["claim"], policy, h.file_ref(PREFLIGHT), gate["SOURCE_backup"],
                h.file_ref(RUN_LOG), h.file_ref(guard)]
        if complete:
            refs.append(terminal["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_DISTINCT_ARCHIVE_MEMBERS")
    return cpu.authority.write_local_archive(NAME, KEY, label, binding, members,
                                             cpu.archive.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    need(args.plan_json == PLAN and re.fullmatch(r"[0-9a-f]{64}", args.plan_sha256), "EXACT_PLAN_REFERENCE")
    result = run({"path": str(PLAN), "sha256": args.plan_sha256}, args.preflight)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
