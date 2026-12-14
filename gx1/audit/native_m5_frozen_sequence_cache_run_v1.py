"""One signed, label-free CUDA publication of the frozen donor representations."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    DIRECTION_IO = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_frozen_sequence_cache_v1 as science
from gx1.audit import native_m5_frozen_sequence_cuda_probe_run_v1 as timing
from gx1.audit import native_m5_frozen_sequence_probe_run_v1 as cpu
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.contracts import gx1_capped_execution_v1 as guards


h = cpu.h
NAME = "M5_FROZEN_NATIVE_SEQUENCE_CUDA_CACHE_20261214_001"
KEY, PREFIX = NAME.lower(), "GX1_NATIVE_FROZEN_SEQUENCE_CUDA_CACHE"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
RUNTIME = ROOT.with_name(NAME + "_RUNTIME.json")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
PREVIOUS = cpu.probe.pinned(timing.ROOT / "TERMINAL.json",
                           "4c68b9432de24322022a8fffb325e1ea62a2f2c267431c8717ae7a54a4b497dd")
PREVIOUS_SOURCE = cpu.probe.pinned(cpu.archive.archive_paths("SOURCE", name=timing.NAME)[2],
                                  "27c13598223cdc006139aca5c26d71fdcf6fca52595e70b4cfa186db07165e92")
PREVIOUS_FINAL = cpu.probe.pinned(cpu.archive.archive_paths("FINAL", name=timing.NAME)[2],
                                 "f513bd5e29bebb5f07d88cd16102100fd247bf93f7bcabaf10530b3433645ef6")
GUARD_LIMITS = {**timing.GUARD_LIMITS, "MAX_WALL_SECONDS": 2400, "MODEL_MAX_WALL_SECONDS": 2370}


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
    predecessor = h.read(PREVIOUS)
    need(predecessor["status"] == "COMPLETE" and predecessor["test_data_used"] is False, "COMPLETE_SIGNED_CUDA_WITNESS")
    bound = science.bindings()
    contract = science.contract(science.prepare(bound))
    files = tuple(dict.fromkeys((*science.SOURCES, Path(__file__).resolve().relative_to(h.REPO).as_posix(),
        "gx1/audit/native_m5_frozen_sequence_probe_run_v1.py", "gx1/audit/native_m5_frozen_sequence_cuda_probe_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py", "gx1/contracts/gx1_capped_execution_v1.py",
        "scripts/gx1_capped_run.sh", "scripts/gx1_guarded_trainer_exec.sh", "scripts/gx1_host_telemetry_bridge_query.sh")))
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qref,
            "sources": [h.file_ref(h.REPO / path) for path in files],
            "runtime_proof": runtime, "metadata": {"runtime": live}, "bound": bound, "capture": contract,
            "cuda_predecessor": PREVIOUS, "cuda_source": PREVIOUS_SOURCE, "cuda_final": PREVIOUS_FINAL,
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": GUARD_LIMITS},
            "inputs_read_only": True, "fit_authorized": False, "TEST_authorized": False,
            "maximum_invocations": 1, "maximum_native_forwards": 2436}


def validate_policy(policy, binding, preflight):
    gate = policy[KEY]
    work = policy["current_work"]
    current = work["direction_low_adverse_work"]
    need(all(policy[f] is False for f in h.FLAGS) and current["TEST_authorized"] is False
         and work["latest_terminal"] == PREVIOUS and gate["plan"] == binding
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
                "GX1_TRAINER_OUT_BUNDLE_DIR": str(ROOT), "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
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
    predecessor = h.read(PREVIOUS)
    for label, ref in (("SOURCE", PREVIOUS_SOURCE), ("FINAL", PREVIOUS_FINAL)):
        cpu.archive.archive_verified(ref, predecessor["plan"], label, name=timing.NAME)
    prepared = science.prepare(plan["bound"])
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
        payload_guard = capture_guard(payloads, ROOT)
        out = science.capture(prepared, live, ROOT)
        expected = plan["capture"]
        need(out["validated_previous_cuda_anchor"]["cuda_order_effect_summary_exact"] is True
             and out["exact_unchanged_model_RNG_and_modes"] is True
             and out["native_forwards"] == expected["max_native_forwards"]
             and out["target_payloads_opened"] == out["fit_calls"] == out["normalization_fits"]
             == out["optimizer_constructions"] == 0
             and out["rolling_probabilities_scored"] is False
             and set(out["representations"]) == set(expected["cohort_rows"])
             and {key: value["rows"] for key, value in out["cohorts"].items()} == expected["cohort_rows"]
             and all(set(files) == set(expected["arms"]) and all(
                 ref["shape"] == expected["shapes"][key] and ref["dtype"] == expected["cache_dtype"]
                 for ref in files.values()) for key, files in out["representations"].items()),
             "COMPLETE_MATCHED_CACHE_SCOPE")
        end_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
        need(core.physical_windows_boot_id() == live["physical_windows_boot_id"]
             and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == live["wsl_boot_id"],
             "ACTUAL_SAME_WINDOWS_AND_WSL_BOOT")
        opens = payload_guard["input_opens"]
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


monitor_exit = timing.monitor_exit

def capture_guard(inputs, root):
    """Allow reads of two registered inputs and writes inside the single private stage."""
    paths = science.output_paths(root)
    declared = {value["path"] for value in inputs.values()}
    staging = {str(path) for path in paths["staging"]}
    final = {str(path) for path in paths["final"]}
    need(len(declared) == 2 and len(staging) == len(final) == 4
         and not (declared & (staging | final)) and not (staging & final), "EXACT_BINARY_ROLE_CARDINALITY")
    state = {"input_opens": {}, "denied_attempts": 0}

    def audit(event, args):
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = os.fsdecode(os.fspath(args[0]))
        suffixes = (".npy", ".npz", ".pt", ".parquet", ".safetensors")
        candidate = Path(path)
        if candidate.suffix.lower() not in suffixes and not any(s + "." in candidate.name.lower() for s in suffixes):
            return
        mode, flags = args[1:3]
        writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        new_stage = os.O_RDWR | os.O_CREAT | os.O_EXCL
        stage_open = path in staging and (not writing or
                    (mode == "x+" and flags in (new_stage, new_stage | getattr(os, "O_CLOEXEC", 0))))
        if stage_open or (not writing and path in (declared | final)):
            if path in declared:
                opens = state["input_opens"]
                opens[path] = opens.get(path, 0) + 1
        else:
            state["denied_attempts"] += 1
            raise PermissionError("FROZEN_SEQUENCE_CACHE_UNBOUND_PAYLOAD:" + path)

    sys.addaudithook(audit)
    return state


def archive_phase(binding, label):
    h.capped()
    need(label in ("SOURCE", "FINAL"), "EXACT_ARCHIVE_LABEL")
    plan = h.read(binding, PLAN)
    need(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"],
                PREVIOUS, PREVIOUS_SOURCE, PREVIOUS_FINAL]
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
            result = h.read(terminal["result"])
            files = result["representations"]
            outputs = [ref["file"] for arms in files.values() for ref in arms.values()]
            need({Path(ref["path"]) for ref in outputs} == set(science.output_paths(ROOT)["final"]),
                 "EXACT_CAPTURED_ARCHIVE_MEMBERS")
            refs.extend([terminal["result"], *outputs])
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
