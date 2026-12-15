"""Signed one-use paired VJPs on two pinned AUX0 TRAIN batches, without updates."""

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

from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_run_v1 as capture
from gx1.audit import native_m5_price_fact_later_readout_run_v1 as readout

host, core, guards = capture.host, capture.core, capture.guards
require = capture.require
ARCHIVE = capture.archives
NAME = "M5_PRICE_FACT_AUX0_CENTERED_UP_VJP_20261215_001"
KEY = "aux0_centered_up_frozen_vjp"
PREDECESSOR = {
    "terminal": readout.ref(readout.BATCH_SUPPORT.root / "TERMINAL.json",
                            "ec4cfd68d272b99c310f75811c94dff4cdaba71c8dd09231dcb7d5aec901347c"),
    "final": readout.ref(ARCHIVE.archive_paths("FINAL", name=readout.BATCH_SUPPORT.name)[2],
                         "24b385538861debccc3c4abcd16fe49de0de775f65dfb82db738698bbd93294b"),
}
WIDTHS = {2: 96, 3693: 22}
GRAD_CALLS = 4
PAYLOAD_KEYS = ("aux0_checkpoint", "feature_archive", "train_truth")


class Probe(capture.Capture):
    @property
    def predecessor(self):
        return PREDECESSOR


PROBE = Probe(NAME, KEY, False, capture.LIMITS)


def source_refs():
    cpu = host.read(capture.CPU_REFS["plan"])
    sources = {item["path"]: item for item in capture.source_refs(cpu)}
    for path in (
        "gx1/audit/native_m5_price_fact_centered_up_gradient_probe_run_v1.py",
        "gx1/audit/native_m5_price_fact_centered_up_gradient_probe_work_v1.py",
        "gx1/audit/native_m5_price_fact_centered_up_gradient_v1.py",
        "gx1/audit/native_m5_price_fact_later_readout_run_v1.py",
        "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
        "gx1/audit/native_m5_price_fact_study_v1.py",
        "gx1/audit/native_m5_low_adverse_data_v1.py",
        "gx1/contracts/native_m5_price_fact_objective_v1.py",
        "scripts/gx1_capped_run.sh",
        "tests/test_native_m5_price_fact_centered_up_gradient_probe_work_v1.py",
    ):
        binding = host.file_ref(host.REPO / path)
        sources[binding["path"]] = binding
    return list(sources.values())


def input_roles():
    support, _, parents = readout.source_receipts(readout.BATCH_SUPPORT.name, *PREDECESSOR.values())
    counts = support["batch_support"]
    support_plan = host.read(support["plan"])
    head = counts["earliest_full_mixed_all_leads"]
    tail = counts["tail"]
    batches = [head, tail]
    require({entry["batch_index"]: entry["rows"] for entry in batches} == WIDTHS
            and support["TRAIN_only"] is True and support["fit_calls"] == support["NN_forwards"] == 0
            and all(head["leads"][str(lead)]["batches_mixed"] == 1 for lead in counts["lead_minutes"])
            and all(tail["leads"][lead]["known_nonzero"] == 0 for lead in ("240", "1440")),
            "EXACT_MIXED_B96_AND_UNSUPPORTED_TAIL")
    capture_result, _, capture_parents = readout.source_receipts(
        capture.FULL.name, capture.FULL_PARITY["terminal"], capture.FULL_PARITY["final"])
    full_plan = host.read(capture.FULL_PARITY["plan"])
    expected = full_plan["inputs"]
    aux0_result = capture.LATER_AUX0_RESULT
    aux0 = host.read(aux0_result)
    require(capture_result["measured"]["restore_proof"]["checkpoint"] == expected["aux0_checkpoint"]
            == aux0["checkpoints"]["FINAL003694"]["checkpoint"]
            and capture_result["measured"]["exact_archived_june_cuda_logits"] is True
            and aux0["test_data_used"] is False and aux0["SCORE_rows"] == 0
            and support_plan["inputs"]["train_truth"] == expected["train_truth"], "EXACT_FROZEN_AUX0_AND_TRAIN_DATA")
    inputs = {key: expected[key] for key in ("aux0_plan", "aux0_checkpoint_receipt", *PAYLOAD_KEYS)}
    inputs.update(aux0_result=aux0_result, batch_support_result=host.read(PREDECESSOR["terminal"])["result"],
                  batch_support_terminal=PREDECESSOR["terminal"])
    return inputs, (*parents, *capture_parents, aux0_result, expected["aux0_plan"],
                    expected["aux0_checkpoint_receipt"], capture.LATER_POSTBOOT), capture_result["runtime"], batches


def plan_document():
    from gx1.audit import native_m5_price_fact_centered_up_gradient_probe_work_v1 as worker
    from gx1.audit.native_m5_price_fact_centered_up_gradient_v1 import ROUTING_ID

    qualified, runtime = host.file_ref(PROBE.qualification), host.file_ref(PROBE.runtime)
    q, live = host.read(qualified), host.read(runtime)
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    core.future_cuda_require_runtime(live)
    inputs, parents, original, batches = input_roles()
    boot = host.read(capture.LATER_POSTBOOT)
    require(q["source_commit"] == live["source_commit"] == commit and q["sources"] == source_refs()
            and q["real_payloads_opened"] is False and q["focused_tests_passed"] > 0
            and q["signed_shell_route_tests_passed"] is True
            and boot["status"] == "PASS_NEW_PHYSICAL_BOOT_AND_IDLE"
            and all(live[key] == boot["after"][key] for key in ("physical_windows_boot_id", "wsl_boot_id"))
            and all(live[key] == original[key] for key in ("gpu", "library_versions")), "QUALIFIED_SAME_BOOT_CUDA")
    worker.prepare(inputs)
    return {"name": PROBE.name, "source_commit": commit, "source_qualification": qualified, "sources": q["sources"],
            "runtime_proof": runtime, "metadata": {"runtime": live, "routing_id": ROUTING_ID},
            "parents": list(parents), "predecessor": PREDECESSOR, "inputs": inputs,
            "output_root": str(PROBE.root), "output_names": [],
            "scope": {"batches": batches, "forwards": 2, "rows": sum(WIDTHS.values()), "VJP_calls": GRAD_CALLS,
                      "optimizer_allowed": False, "pre_clip_comparison": True, "TRAIN_only": True},
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": PROBE.limits},
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}


def run(binding, preflight):
    import torch

    from gx1.audit import native_m5_price_fact_centered_up_gradient_probe_work_v1 as worker

    require(sys.dont_write_bytecode and not FIREWALL["denied_attempts"]
            and Path(sys.executable).absolute() == host.REPO / ".venv/bin/python"
            and Path(sys.argv[0]).resolve() == Path(__file__).resolve(), "EXACT_CUDA_EXECUTABLE")
    capture.validate_route(binding, preflight, PROBE)
    cap = guards.require_guarded_cuda_trainer_execution()
    monitor = capture.monitor_path(os.environ["GX1_TRAINER_GUARD_LOG_PATH"], PROBE)
    plan = host.read(binding, PROBE.plan)
    guard = capture.frozen._price_fact_dev_payload_guard(plan)
    require(plan == plan_document() and not PROBE.root.exists() and not PROBE.root.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = capture.policy_binding(host.read(policy_ref), binding, active=not preflight, job=PROBE)
    ARCHIVE.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=PROBE.name)
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    power_scope = {"plan_value": plan, "live_runtime": live}
    before = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
    cap = {**cap, "guard_log_path": str(monitor), "power_proof_before": before}
    require(not guard["physical_payload_opens"] and not guard["denied_attempts"], "NO_BINARY_PREFLIGHT")
    if preflight:
        return host.publish(PROBE.preflight, {"status": capture.PREFLIGHT_PASS, "plan": binding, "execution": cap})

    proof = host.read(lane["preflight"], PROBE.preflight)
    require(proof["status"] == capture.PREFLIGHT_PASS and proof["plan"] == binding, "EXACT_PREFLIGHT")
    PROBE.root.mkdir()
    claim = host.publish(PROBE.root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                                    "remaining_invocations": 0, "observed_utc": host.stamp()})
    terminal = {"plan": binding, "claim": claim, "remaining_invocations": 0, "relaunch_allowed": False,
                "test_data_used": False}
    start = time.monotonic()
    calls = 0
    owner_grad = torch.autograd.grad

    def bounded_grad(*args, **kwargs):
        nonlocal calls
        calls += 1
        require(calls <= GRAD_CALLS and not kwargs.get("create_graph", False) and len(args) <= 3,
                "EXACT_FIRST_ORDER_VJP_BUDGET")
        return owner_grad(*args, **kwargs)

    def deadline(_signum, _frame):
        raise TimeoutError("AUX0_CENTERED_UP_VJP_DEADLINE")

    handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(PROBE.limits["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        with patch.object(torch.optim.Optimizer, "__init__", capture._forbid_update), \
             patch.object(torch.optim.AdamW, "step", capture._forbid_update), \
             patch.object(torch, "save", capture._forbid_update), \
             patch.object(torch.autograd, "backward", capture._forbid_update), \
             patch.object(torch.Tensor, "backward", capture._forbid_update), \
             patch.object(torch.autograd, "grad", bounded_grad):
            measured = worker.probe(plan["inputs"], runtime=live)
        guard["enabled"] = False
        panels = measured["panels"]
        counts = measured["counts"]
        require({int(key): row["forward_rows"] for key, row in panels.items()} == WIDTHS
                and counts["NN_forwards"] == counts["provider_packet_gathers"] == 2
                and counts["forward_rows"] == sum(WIDTHS.values())
                and counts["autograd_grad_calls"] == GRAD_CALLS
                and all(row["exact_forward_and_loss"] is row["exact_direct_output_and_bias_vjps"]
                        is row["exact_untouched_up_rows"] is True and row["autograd_grad_calls"] == 2
                        for row in panels.values())
                and panels["2"]["mixed_leads"] == [5, 15, 60, 240, 1440]
                and panels["3693"]["mixed_leads"] == [5, 15, 60]
                and measured["frozen_state_preserved"] is True and measured["test_data_used"] is False
                and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                       "june_outcome_arrays_decoded")), "EXACT_FROZEN_VJP_RESULT")
        expected_opens = {plan["inputs"][key]["path"] for key in PAYLOAD_KEYS}
        require(calls == GRAD_CALLS and set(guard["physical_payload_opens"]) == expected_opens
                and not guard["denied_attempts"] and not FIREWALL["denied_attempts"], "EXACT_READS_AND_VJP_CALLS")
        after = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
        require(core.physical_windows_boot_id() == live["physical_windows_boot_id"]
                and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == live["wsl_boot_id"]
                and host.file_ref(host.POLICY) == policy_ref and host.file_ref(PROBE.plan) == binding
                and plan == plan_document(), "SAME_BOOT_AND_SOURCE_BOOKENDS")
        result = host.publish(PROBE.root / "RESULT.json", {
            "plan": binding, "claim": claim, "measured": measured, "runtime": live, "optimizer_updates": 0,
            "VJP_calls": calls, "payload_guard": guard, "power_proof_before": before, "power_proof_after": after,
            "test_data_used": False, "job_seconds": time.monotonic() - start,
        })
    except BaseException as exc:
        guard["enabled"] = False
        host.publish(PROBE.root / "TERMINAL.json", {
            **terminal, "exit_code": 1, "status": "FAILED_CONSUMED", "result": None,
            "error_type": type(exc).__name__, "error": str(exc), "payload_guard": guard, "VJP_calls": calls,
        })
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(PROBE.root / "TERMINAL.json", {
        **terminal, "exit_code": 0, "status": "COMPLETE", "result": result, "source_unchanged": True,
    })


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PROBE.plan)
    require(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = capture.policy_binding(host.read(policy_ref), binding, active=label == "FINAL", job=PROBE)
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"], *plan["parents"]]
    else:
        require(label == "FINAL", "ARCHIVE_LABEL")
        term_ref = host.file_ref(PROBE.root / "TERMINAL.json")
        term = host.read(term_ref)
        claim = host.read(term["claim"])
        require(term["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                and term["test_data_used"] is False and term["status"] in ("COMPLETE", "FAILED_CONSUMED"),
                "EXACT_ARCHIVE_TERMINAL")
        monitor = capture.monitor_path(claim["execution"]["guard_log_path"], PROBE)
        capture.guarded.monitor_exit(monitor, term["status"] == "COMPLETE")
        refs = [binding, term_ref, term["claim"], policy_ref, lane["preflight"], lane["SOURCE_backup"],
                host.file_ref(PROBE.log), host.file_ref(monitor)]
        if term["status"] == "COMPLETE":
            refs.append(term["result"])
    members = {host.typed(binding): binding for binding in refs}
    require(all(path.suffix in {".json", ".py", ".sh", ".log"} for path in members)
            and all(members[Path(ref["path"])] == ref for ref in refs), "ARCHIVE_WITHOUT_RAW_ARRAYS")
    return capture.storage.write_local_archive(PROBE.name, PROBE.key, label, binding, members,
                                                ARCHIVE.archive_paths(label, name=PROBE.name))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    require(args.plan_json == PROBE.plan and re.fullmatch("[0-9a-f]{64}", args.plan_sha256) is not None,
            "EXACT_PROBE_PLAN")
    print(run(readout.ref(PROBE.plan, args.plan_sha256), args.preflight), flush=True)


if __name__ == "__main__":
    main()
