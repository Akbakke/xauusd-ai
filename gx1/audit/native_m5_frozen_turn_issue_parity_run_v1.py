"""One signed no-fit CUDA issue-packet parity probe for frozen M15 first turn."""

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

from gx1.audit import native_m5_frozen_sequence_cuda_probe_run_v1 as timing
from gx1.audit import native_m5_frozen_turn_issue_parity_v1 as science
from gx1.audit import native_m5_turn_quiet_loss_attribution_run_v1 as previous
from gx1.contracts import gx1_capped_execution_v1 as guards

h, core, cpu = timing.h, timing.core, timing.cpu
NAME = "M5_FROZEN_TURN_ISSUE_PARITY_20261214_001"
KEY, PREFIX = NAME.lower(), timing.PREFIX
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
RUNTIME = ROOT.with_name(NAME + "_RUNTIME.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = timing.PREFLIGHT_PASS
GUARD_LIMITS = timing.GUARD_LIMITS

PARENT_TERMINAL = previous.replay.ref(previous.NAME + "/TERMINAL.json",
                                     "f9aa9b63e347256c675f649bd0c1874d987f42831ed6c585860642b4f9315456")
PARENT_FINAL = previous.replay.ref(previous.NAME + "_FINAL.receipt.json",
                                  "0234c03a8587b53fa6c9dc54a66b7b3e49098546f1fffc1bd95ace2fd11b85e4")
MAX_FORWARDS = 10


def need(ok, tag):
    if not ok:
        raise ValueError("FROZEN_TURN_ISSUE_PARITY_" + tag)


def plan_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qual_ref, rt_ref = h.file_ref(QUALIFICATION), h.file_ref(RUNTIME)
    quality, rt = h.read(qual_ref, QUALIFICATION), h.read(rt_ref, RUNTIME)
    core.future_cuda_require_runtime(rt)
    need(quality["source_commit"] == rt["source_commit"] == commit
         and quality["real_payloads_opened"] is False and quality["signed_shell_route_tests_passed"] is True
         and quality["focused_tests_passed"] > 0, "EXACT_SOURCE_AND_RUNTIME")
    earlier = h.read(PARENT_TERMINAL)
    need(earlier["status"] == "COMPLETE" and earlier["exit_code"] == 0
         and earlier["source_unchanged"] is True and earlier["test_data_used"] is False,
         "EXACT_PRECEDING_DIAGNOSTIC_TERMINAL")
    bound = science.bindings()
    prepared = science.prepare(bound)
    experiment = science.contract(prepared)
    sources = tuple(dict.fromkeys((
        *science.SOURCES,
        "gx1/audit/native_m5_frozen_turn_issue_parity_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_cuda_probe_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_probe_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py",
        "gx1/contracts/gx1_capped_execution_v1.py",
        "scripts/gx1_capped_run.sh", "scripts/gx1_guarded_trainer_exec.sh", "scripts/gx1_host_telemetry_bridge_query.sh",
        "tests/test_gx1_capped_run_contract.py",
    )))
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qual_ref,
            "sources": [h.file_ref(h.REPO / path) for path in sources], "runtime_proof": rt_ref,
            "metadata": {"runtime": rt}, "bound": bound, "experiment": experiment,
            "predecessor": PARENT_TERMINAL, "predecessor_FINAL": PARENT_FINAL,
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": GUARD_LIMITS},
            "purpose": "Existing pre-TEST V3, causal issue packet parity to frozen M15 probabilities: no outcome arrays, "
                       "no fit, no new source, no subsequent scoring. B1 is descriptive.",
            "payload_read_only": True, "fit_authorized": False, "TEST_authorized": False,
            "maximum_invocations": 1, "maximum_native_forwards": MAX_FORWARDS}


def validate_policy(policy, binding, preflight):
    gate = policy[KEY]
    work = policy["current_work"]
    inner = work["direction_low_adverse_work"]
    parent = policy[previous.KEY]
    need(all(policy[f] is False for f in h.FLAGS) and inner["TEST_authorized"] is False
         and parent["status"] == "COMPLETE_CONSUMED" and parent["terminal"] == work["latest_terminal"] == PARENT_TERMINAL
         and parent["FINAL_backup"] == PARENT_FINAL and gate["plan"] == binding
         and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] == (not preflight) and gate["remaining_invocations"] == int(not preflight)
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False,
         "EXACT_CLOSED_FIT_POLICY")
    for node in (work, inner):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def validate_route(binding, preflight, environ, argv):
    expected_args = ["--plan-json", str(PLAN), "--plan-sha256", binding["sha256"]]
    if preflight:
        expected_args.append("--preflight")
    need(argv[1:] == expected_args, "EXACT_WORKER_ARGUMENTS")
    keys = {PREFIX: "true", PREFIX + "_PLAN_JSON": str(PLAN), PREFIX + "_PLAN_SHA256": binding["sha256"],
            "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
            "GX1_POWER_BENCHMARK_SCOPE_JSON": "", "GX1_POWER_BENCHMARK_SCOPE_SHA256": ""}
    keys.update({"GX1_TRAINER_" + key: str(value) for key, value in GUARD_LIMITS.items()})
    need(all(environ.get(k) == v for k, v in keys.items())
         and all(k in keys or v in ("", "false") for k, v in environ.items() if k.startswith("GX1_NATIVE_")),
         "EXACT_SIGNED_ROUTE")


def monitor_path(environment):
    path = Path(environment["GX1_TRAINER_GUARD_LOG_PATH"])
    need(path.parent == h.EVIDENCE and re.fullmatch(r"\." + re.escape(NAME) + r"\.guard\.[A-Za-z0-9]+\.log", path.name)
         and path.is_file() and not path.is_symlink() and path.resolve() == path, "EXACT_SIGNED_MONITOR_LOG")
    return path


def run(binding, preflight):
    need(DIRECTION_IO["denied_attempts"] == 0 and sys.dont_write_bytecode
         and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python"
         and Path(sys.argv[0]).resolve() == Path(__file__).resolve(), "EXACT_WORKER")
    validate_route(binding, preflight, os.environ, sys.argv)
    cap = guards.require_guarded_cuda_trainer_execution()
    sign = monitor_path(os.environ)
    guard = previous.readout.capture.payload_guard()
    plan = h.read(binding, PLAN)
    need(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    payloads = plan["bound"]["payloads"]
    binary = {key: item for key, item in payloads.items() if Path(item["path"]).suffix != ".json"}
    pref = h.file_ref(h.POLICY)
    gate = validate_policy(h.read(pref), binding, preflight)
    cpu.archive.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    old = h.read(PARENT_TERMINAL)
    cpu.archive.archive_verified(PARENT_FINAL, old["plan"], "FINAL", name=previous.NAME)
    prepared = science.prepare(plan["bound"])
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    power_scope = {"plan_value": plan, "live_runtime": live}
    start_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
    cap = {**cap, "guard_log_path": str(sign), "power_proof_before": start_power}
    need(not guard["open_counts"] and guard["denied"] == 0, "PREFLIGHT_NUMERICAL_PAYLOAD_CLOSED")
    if preflight:
        return {"status": PASS, "plan": binding, "execution": cap}
    proof = h.read(gate["preflight"], PREFLIGHT)
    need(proof["status"] == PASS and proof["plan"] == binding, "EXACT_PREFLIGHT")
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": pref, "execution": cap, "observed_utc": h.stamp()})

    def timeout(_sig, _frame):
        raise TimeoutError("FROZEN_TURN_ISSUE_PARITY_DEADLINE")

    old_signal = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(GUARD_LIMITS["MODEL_MAX_WALL_SECONDS"])
    start = time.monotonic()
    try:
        guard["allowed"] = {value["path"] for value in binary.values()}
        out = science.measure(prepared, live)
        need(out["native_forwards"] == MAX_FORWARDS and out["fit_calls"] == out["native_fit_calls"]
             == out["outcome_fields_decoded"] == 0 and out["test_data_used"] is False
             and out["original_b256_exact"] is out["exact_unchanged_model_RNG_modes_and_raw_inputs"] is True,
             "EXACT_NO_FIT_PROBE_EXECUTION")
        end_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
        need(core.physical_windows_boot_id() == live["physical_windows_boot_id"]
             and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == live["wsl_boot_id"],
             "ACTUAL_SAME_WINDOWS_AND_WSL_BOOT")
        opens = guard["open_counts"]
        need(DIRECTION_IO["denied_attempts"] == guard["denied"] == 0
             and set(opens) == {item["path"] for item in binary.values()}
             and all(h.file_ref(Path(item["path"])) == item for item in payloads.values())
             and h.file_ref(h.POLICY) == pref and plan == plan_document(), "ACTUAL_SOURCE_PAYLOAD_POLICY_BOOKENDS")
        result = h.publish(ROOT / "RESULT.json", {**out, "plan": binding, "claim": claim,
            "payload_opens": opens, "power_proof_before": start_power, "power_proof_after": end_power,
            "runtime": live, "test_data_used": False, "job_seconds": time.monotonic() - start})
        end = previous.readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as exc:
        h.publish(ROOT / "TERMINAL.json", previous.readout.terminal.terminal_document(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_signal)
    return h.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, label):
    h.capped()
    plan = h.read(binding, PLAN)
    need(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"], PARENT_TERMINAL, PARENT_FINAL]
    else:
        ref = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(ref)
        claim = h.read(end["claim"])
        policy = claim["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and h.file_ref(h.POLICY) == policy,
             "EXACT_ARCHIVE_TERMINAL")
        guard = monitor_path({"GX1_TRAINER_GUARD_LOG_PATH": claim["execution"]["guard_log_path"]})
        ok = end["status"] == "COMPLETE"
        timing.monitor_exit(guard, ok)
        gate = h.read(policy)[KEY]
        refs = [binding, ref, end["claim"], policy, h.file_ref(PREFLIGHT), gate["SOURCE_backup"],
                h.file_ref(RUN_LOG), h.file_ref(guard)]
        if ok:
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return cpu.authority.write_local_archive(NAME, KEY, label, binding, members, cpu.archive.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    need(args.plan_json == PLAN and re.fullmatch(r"[0-9a-f]{64}", args.plan_sha256), "EXACT_PLAN_REFERENCE")
    binding = {"path": str(PLAN), "sha256": args.plan_sha256}
    print(json.dumps(run(binding, args.preflight), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
