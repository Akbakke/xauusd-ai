"""One-use centered-UP WARM/COLD mechanics with separate physical boots."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import sys
import time

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_h1_linear_host_v1 as boot
from gx1.audit import native_m5_price_fact_centered_up_gradient_probe_run_v1 as probe
from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_run_v1 as capture
from gx1.audit import native_m5_price_fact_later_readout_run_v1 as archived

host, core, guards = capture.host, capture.core, capture.guards
ARCHIVE = capture.archives
PREFIX = "GX1_NATIVE_M5_FIRST_HIT_OPPORTUNITY"
LIMITS = capture.LIMITS
BATCHES = (0, 2, 3693)
PUBLIC_OUTPUTS = ("CLAIM.json", "RESULT.json", "TERMINAL.json")
WARM_CAPSULES = ("CURSOR001", "REFERENCE_CURSOR003")
COLD_CAPSULES = ("REPLAYED_CURSOR003",)
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
BATCH_RECEIPT = {
    "path": str(host.EVIDENCE / archived.BATCH_SUPPORT.name / "RESULT.json"),
    "sha256": "aa8cede1d7a9cca1e2e96087e7ed35ec60f2535bf91638eaca8ecb729b9d165d",
}
VJP_RECEIPT = {
    "path": str(probe.PROBE.root / "RESULT.json"),
    "sha256": "e2ded7192a983f2d74a6dbbf05f2128e2a47c95715a50dad0d85744c4970b0cf",
}

VJP_TERMINAL = {
    "path": str(probe.PROBE.root / "TERMINAL.json"),
    "sha256": "8bae754d0d7d4120e7b4c776f6482ef28f2fe62227136bd483a4b0bbf653cc1e",
}
ORACLE_REJECTION_ARCHIVE = {
    "path": str(ARCHIVE.archive_paths("FINAL", name="M5_PRICE_FACT_AUX0_CENTERED_UP_WARM_20261215_001")[2]),
    "sha256": "1f694f4e26a98e278998a9ce9d747a73e32eac53fb6713f36c02d86cde971308",
}

def need(condition, detail):
    if not condition:
        raise ValueError("CENTERED_UP_MECHANICS_" + detail)


@dataclass(frozen=True)
class Stage:
    role: str
    name: str
    key: str

    @property
    def root(self):
        return host.EVIDENCE / self.name

    def sidecar(self, suffix):
        return self.root.with_name(self.name + suffix)

    @property
    def plan(self):
        return self.sidecar("_PLAN.json")

    @property
    def runtime(self):
        return self.sidecar("_RUNTIME.json")

    @property
    def preflight(self):
        return self.sidecar("_PREFLIGHT.json")

    @property
    def log(self):
        return self.sidecar("_RUN.log")

    @property
    def qualification(self):
        return self.sidecar("_SOURCE_QUALIFICATION.json")

    @property
    def context(self):
        return boot.CENTERED_UP_WARM_BOOT if self.role == "warm" else boot.centered_up_cold_boot()

    @property
    def outputs(self):
        capsules = WARM_CAPSULES if self.role == "warm" else COLD_CAPSULES
        return [*PUBLIC_OUTPUTS, *(root + suffix for root in capsules for suffix in (".pt", "_RECEIPT.json"))]

    @property
    def limits(self):
        return LIMITS

    @property
    def updates(self):
        return 3 if self.role == "warm" else 2


WARM = Stage("warm", boot.CENTERED_UP_WARM_BOOT.name, boot.CENTERED_UP_WARM_BOOT.policy_key)
COLD = Stage("cold", boot.CENTERED_UP_COLD_NAME, "aux0_centered_up_mechanics_cold")
STAGES = {stage.role: stage for stage in (WARM, COLD)}


def source_refs():
    refs = {item["path"]: item for item in probe.source_refs()}
    for relative in (
        "gx1/audit/native_m5_price_fact_centered_up_mechanics_run_v1.py",
        "gx1/audit/native_m5_price_fact_centered_up_mechanics_work_v1.py",
        "gx1/audit/native_m5_h1_linear_host_v1.py",
        "gx1/audit/native_m5_horizon_path_study_v1.py",
        "gx1/audit/native_future_state_training_v1.py",
        "gx1/audit/native_m5_full_direction_study_v1.py",
        "gx1/audit/native_m5_aux0_defender_identity_261110_v1.py",
        "gx1/contracts/native_m5_price_fact_execution_v1.py",
        "tests/test_native_m5_price_fact_centered_up_mechanics_work_v1.py",
    ):
        ref = host.file_ref(host.REPO / relative)
        refs[ref["path"]] = ref
    return list(refs.values())


def inputs_for(stage):
    context = stage.context
    support, _, support_refs = archived.source_receipts(
        archived.BATCH_SUPPORT.name, probe.PREDECESSOR["terminal"], probe.PREDECESSOR["final"])
    vjp, _, vjp_refs = archived.source_receipts(
        probe.PROBE.name, VJP_TERMINAL,
        archived.ref(ARCHIVE.archive_paths("FINAL", name=probe.PROBE.name)[2],
                     "b13beeb1a245bdea57a7e8252631064829dc71f0d274a46e21c5147d627f1df0"))
    need(vjp["measured"]["frozen_state_preserved"] is True and vjp["optimizer_updates"] == 0
         and vjp["VJP_calls"] == 4 and support["batch_support"]["earliest_full_mixed_all_leads"]["batch_index"] == 2,
         "EXACT_FROZEN_AND_BATCH_EVIDENCE")
    vjp_plan = host.read(vjp["plan"], probe.PROBE.plan)
    inputs = {key: vjp_plan["inputs"][key] for key in (
        "aux0_plan", "aux0_result", "batch_support_result", "batch_support_terminal", "feature_archive", "train_truth")}
    need(inputs["batch_support_result"] == BATCH_RECEIPT and host.read(VJP_TERMINAL)["result"]
         == VJP_RECEIPT, "EXACT_NATIVE_LINEAGE")
    aux0 = host.read(inputs["aux0_plan"])
    initial = aux0["inputs"]["initial_result"]
    initial_doc = host.read(initial)
    parents = [*support_refs, *vjp_refs, inputs["aux0_plan"], inputs["aux0_result"], initial]
    failed = host.read(boot.CENTERED_UP_WARM_BOOT.previous_terminal)
    consumed = host.read(ORACLE_REJECTION_ARCHIVE)
    need(consumed["plan"] == failed["plan"] and failed["status"] == "FAILED_CONSUMED"
         and failed["result"] is None and failed["remaining_invocations"] == 0
         and failed["error"] == "PRICE_FACT_FROZEN_DEV_CENTERED_UP_MECHANICS_PRECLIP_ORACLE"
         and failed["test_data_used"] is False, "PRESERVED_ORACLE_REJECTION")
    parents.extend((boot.CENTERED_UP_WARM_BOOT.previous_terminal, ORACLE_REJECTION_ARCHIVE))
    if stage == WARM:
        inputs["initial_prediction"] = aux0["inputs"]["initial_prediction"]
        need(inputs["initial_prediction"] == initial_doc["readout"]["prediction"]["arrays"], "EXACT_INITIAL_PREDICTION")
    else:
        policy = host.read(host.file_ref(host.POLICY))
        warm_lane = policy[WARM.key]
        need(warm_lane["state"] == "COMPLETE_CONSUMED" and warm_lane["terminal"] == context.previous_terminal
             and warm_lane["remaining_invocations"] == 0 and warm_lane["execution_authorized"] is False,
             "COMPLETED_WARM_POLICY")
        warm_result, members, warm_refs = archived.source_receipts(WARM.name, warm_lane["terminal"], warm_lane["FINAL_backup"])
        terminal = host.read(warm_lane["terminal"])
        ckpt = warm_result["measured"]["checkpoints"]["CURSOR001"]
        need(ckpt["checkpoint"]["path"] == str(WARM.root / "CURSOR001.pt")
             and members.get(ckpt["checkpoint"]["path"]) == ckpt["checkpoint"]["sha256"]
             and members.get(ckpt["receipt"]["path"]) == ckpt["receipt"]["sha256"],
             "EXACT_WARM_CURSOR001_ARCHIVE")
        inputs.update(warm_plan=terminal["plan"], warm_result=terminal["result"],
                      warm_terminal=warm_lane["terminal"], warm_checkpoint=ckpt["checkpoint"])
        parents.extend([*warm_refs, ckpt["receipt"], warm_result["measured"]["checkpoints"]["REFERENCE_CURSOR003"]["receipt"]])
    return inputs, parents


def qualification(stage):
    qref = host.file_ref(stage.qualification)
    q = host.read(qref, stage.qualification)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["real_models_or_data_loaded"] is False
         and q["cases_passed"] > 0 and q["route_tests_passed"] is True and q["sources"] == source_refs(),
         "EXACT_SOURCE_QUALIFICATION")
    return qref, q


def build_plan(stage):
    from gx1.audit import native_m5_price_fact_centered_up_mechanics_work_v1 as worker
    from gx1.audit.native_m5_price_fact_centered_up_gradient_v1 import ROUTING_ID

    qualified, q = qualification(stage)
    context = stage.context
    post_ref = host.file_ref(context.post_path)
    post = boot.require_current_boot(post_ref, source_commit=q["source_commit"], source_qualification=qualified, context=context)
    runtime_ref = host.file_ref(stage.runtime)
    live = host.read(runtime_ref, stage.runtime)
    core.future_cuda_require_runtime(live)
    prior_runtime = host.read(VJP_RECEIPT)["runtime"]
    need(live["source_commit"] == q["source_commit"]
         and all(live[key] == post["after"][key] for key in ("physical_windows_boot_id", "wsl_boot_id"))
         and live["physical_windows_boot_id"] > prior_runtime["physical_windows_boot_id"]
         and all(live[key] == prior_runtime[key] for key in ("gpu", "library_versions")), "EXACT_REBOOT_RUNTIME")
    inputs, parents = inputs_for(stage)
    worker.prepare(inputs, role=stage.role)
    return {
        "schema_version": "gx1_centered_up_two_process_mechanics_v1", "name": stage.name, "role": stage.role,
        "source_commit": q["source_commit"], "source_qualification": qualified, "sources": q["sources"],
        "source_owners": {str(Path(r["path"]).relative_to(host.REPO)): r["sha256"] for r in q["sources"]},
        "reboot": post_ref, "runtime_proof": runtime_ref, "metadata": {"runtime": live},
        "previous_terminal": context.previous_terminal, "parents": parents, "inputs": inputs,
        "output_root": str(stage.root), "output_names": stage.outputs, "routing": ROUTING_ID,
        "model_function": "native_m5_price_fact_full_day", "training_objective": {"auxiliary_loss_weight": 0.0},
        "scope": {"warm_batch_order": list(BATCHES), "replay_batch_order": list(BATCHES[1:]),
                  "optimizer_updates": stage.updates, "TRAIN_only": True},
        "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": LIMITS,
                      "outer_seconds": LIMITS["MAX_WALL_SECONDS"], "internal_seconds": LIMITS["MODEL_MAX_WALL_SECONDS"]},
        "maximum_invocations": 1, "scientific_fit_authorized": False, "TEST_authorized": False,
    }


def launch_facts(path, digest):
    """Exact plan/role/deadline matcher called by the capped launcher."""
    binding = archived.ref(path, digest)
    plan = host.read(binding)
    stage = STAGES[plan["role"]]
    need(Path(path) == stage.plan and plan["name"] == stage.name and plan["output_root"] == str(stage.root)
         and plan["schema_version"] == "gx1_centered_up_two_process_mechanics_v1"
         and plan["execution"]["guard_limits"] == LIMITS
         and plan["execution"]["outer_seconds"] == LIMITS["MAX_WALL_SECONDS"]
         and plan["execution"]["internal_seconds"] == LIMITS["MODEL_MAX_WALL_SECONDS"]
         and plan["scope"]["optimizer_updates"] == stage.updates
         and plan["scientific_fit_authorized"] is plan["TEST_authorized"] is False, "EXACT_TRAINER_CLI_PLAN")
    return stage.role, LIMITS["MAX_WALL_SECONDS"], LIMITS["MODEL_MAX_WALL_SECONDS"]


def policy_binding(stage, policy, plan, binding, *, active):
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = work[stage.key]
    need(lane == policy[stage.key] and lane["plan"] == binding and lane["training_authorized"] is active
         and lane["execution_authorized"] is active and lane["state"] == ("ACTIVE" if active else "PREPARED")
         and lane["research_fit_authorized"] is lane["scientific_fit_authorized"] is lane["TEST_authorized"]
         is work["TEST_authorized"] is False and lane["relaunch_allowed"] is False
         and type(lane["remaining_invocations"]) is int and lane["remaining_invocations"] == 1
         and policy["training_enabled"] is active and policy["tf32_allowed"] is False
         and all(policy[flag] is False for flag in host.FLAGS if flag != "training_enabled")
         and current["latest_terminal"] == plan["previous_terminal"], "EXACT_OPTIMIZER_POLICY")
    need(all(node["prepared_plan"] == (None if active else binding)
             and node["active_plan"] == (binding if active else None)
             and node["active_stage"] == (stage.key if active else None) for node in (current, work)), "EXACT_STAGE_OWNERS")
    return lane


def execution_proof(stage, binding, preflight):
    expected = {PREFIX: "true", PREFIX + "_ROLE": stage.role, PREFIX + "_PLAN_JSON": str(stage.plan),
                PREFIX + "_PLAN_SHA256": binding["sha256"], "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
                "GX1_POWER_BENCHMARK_SCOPE_JSON": "", "GX1_POWER_BENCHMARK_SCOPE_SHA256": ""}
    expected.update({"GX1_TRAINER_" + key: str(value) for key, value in LIMITS.items()})
    args = ["--plan-json", str(stage.plan), "--plan-sha256", binding["sha256"]]
    if preflight:
        args.append("--preflight")
    need(sys.dont_write_bytecode and Path(sys.executable).absolute() == host.REPO / ".venv/bin/python"
         and Path(sys.argv[0]).resolve() == Path(__file__).resolve() and sys.argv[1:] == args
         and all(os.environ.get(key) == value for key, value in expected.items())
         and all(key in expected or value in ("", "false")
                 for key, value in os.environ.items() if key.startswith("GX1_NATIVE_"))
         and not FIREWALL["denied_attempts"], "EXACT_GUARDED_TRAIN_EXECUTABLE")
    return guards.require_guarded_cuda_trainer_execution()


def run(stage, binding, preflight):
    from gx1.audit import native_m5_price_fact_centered_up_mechanics_work_v1 as worker

    cap = execution_proof(stage, binding, preflight)
    monitor = capture.monitor_path(os.environ["GX1_TRAINER_GUARD_LOG_PATH"], stage)
    plan = host.read(binding, stage.plan)
    guard = capture.frozen._price_fact_dev_payload_guard(plan)
    need(plan == build_plan(stage) and not stage.root.exists() and not stage.root.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(stage, host.read(policy_ref), plan, binding, active=not preflight)
    ARCHIVE.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=stage.name)
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    power = {"plan_value": plan, "live_runtime": live}
    before = guards._native_ta_accuracy_bias_evaluation_power_proof(power)
    cap = {**cap, "guard_log_path": str(monitor), "power_proof_before": before}
    need(not guard["physical_payload_opens"] and not guard["denied_attempts"], "NO_PAYLOAD_PREFLIGHT")
    if preflight:
        return host.publish(stage.preflight, {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap})
    pref = host.read(lane["preflight"], stage.preflight)
    need(pref["status"] == PREFLIGHT_PASS and pref["plan"] == binding, "EXACT_PREFLIGHT")
    stage.root.mkdir()
    claim = host.publish(stage.root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                                      "remaining_invocations": 0, "observed_utc": host.stamp()})
    terminal = {"plan": binding, "claim": claim, "remaining_invocations": 0, "relaunch_allowed": False,
                "test_data_used": False}
    start = time.monotonic()

    def deadline(_signum, _frame):
        raise TimeoutError("CENTERED_UP_MECHANICS_DEADLINE")

    handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(LIMITS["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        measured = worker.run(plan["inputs"], role=stage.role, runtime=live, binding=binding, root=stage.root,
                              source_owners=plan["source_owners"])
        counts = measured["counts"]
        expected_batch_order = BATCHES
        need(tuple(step["canonical_batch"] for step in measured["steps"]) == expected_batch_order
             and counts["NN_forwards"] == (4 if stage == WARM else 2)
             and counts["forward_rows"] == (310 if stage == WARM else 118)
             and counts["backward_calls"] == counts["optimizer_updates"] == stage.updates
             and measured["test_data_used"] is False and measured["fit_calls"] == 0,
             "EXACT_BOUNDED_OPTIMIZER_WORK")
        need(measured["initial_prediction_accessed"] is (stage == WARM)
             and measured["initial_forward"]["exact_logits"] is True
             and counts["model_constructions"] == counts["optimizer_constructions"] == 1
             and counts["checkpoint_loads"] == counts["model_restores"] == int(stage == COLD)
             and all(0 < step["applied_clip_scale"] <= 1 for step in measured["steps"]), "EXACT_INITIAL_RESTORE_AND_CLIP")
        if stage == COLD:
            parity = measured["cold_parity"]
            need(parity == {"fresh_process": True, "full10_bitexact": True, "outside_bitexact": True,
                            "step_history_exact": True}, "EXACT_COLD_PARITY")
        else:
            need(measured["cold_parity"] is None, "WARM_NO_REPLAY_CLAIM")
        guard["enabled"] = False
        expected = {ref["path"] for ref in plan["inputs"].values() if Path(ref["path"]).suffix in {".npz", ".pt"}}
        expected.update(str(stage.root / name) for name in stage.outputs if name.endswith(".pt"))
        need(set(guard["physical_payload_opens"]) == expected and not guard["denied_attempts"]
             and not FIREWALL["denied_attempts"] and set(path.name for path in stage.root.iterdir())
             == set(stage.outputs) - {"RESULT.json", "TERMINAL.json"}, "EXACT_CHECKPOINT_AND_PAYLOAD_BOUNDARY")
        after = guards._native_ta_accuracy_bias_evaluation_power_proof(power)
        need(host.file_ref(host.POLICY) == policy_ref and host.file_ref(stage.plan) == binding
             and plan == build_plan(stage), "EXACT_RUNTIME_AND_SOURCE_BOOKENDS")
        result = host.publish(stage.root / "RESULT.json", {
            "plan": binding, "claim": claim, "role": stage.role, "measured": measured, "runtime": live,
            "optimizer_updates": counts["optimizer_updates"], "payload_guard": guard, "power_proof_before": before,
            "power_proof_after": after, "test_data_used": False, "job_seconds": time.monotonic() - start,
        })
    except BaseException as error:
        guard["enabled"] = False
        host.publish(stage.root / "TERMINAL.json", {
            **terminal, "exit_code": 1, "status": "FAILED_CONSUMED", "result": None,
            "error_type": type(error).__name__, "error": str(error), "payload_guard": guard,
        })
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(stage.root / "TERMINAL.json", {
        **terminal, "exit_code": 0, "status": "COMPLETE", "result": result, "source_unchanged": True,
    })


def archive_phase(stage, label):
    host.capped()
    binding = host.file_ref(stage.plan)
    plan = host.read(binding, stage.plan)
    need(plan == build_plan(stage), "EXACT_ARCHIVE_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(stage, host.read(policy_ref), plan, binding, active=label == "FINAL")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"], *plan["parents"],
                *boot.boot_archive_refs(plan["reboot"], context=stage.context)]
    else:
        need(label == "FINAL", "ARCHIVE_LABEL")
        term_ref = host.file_ref(stage.root / "TERMINAL.json")
        term = host.read(term_ref)
        claim = host.read(term["claim"])
        need(term["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
             and term["status"] in ("COMPLETE", "FAILED_CONSUMED") and term["test_data_used"] is False,
             "EXACT_TRAIN_TERMINAL_ARCHIVE")
        monitor = capture.monitor_path(claim["execution"]["guard_log_path"], stage)
        capture.guarded.monitor_exit(monitor, term["status"] == "COMPLETE")
        refs = [binding, term_ref, term["claim"], policy_ref, lane["preflight"], lane["SOURCE_backup"],
                host.file_ref(stage.log), host.file_ref(monitor)]
        if term["status"] == "COMPLETE":
            refs.append(term["result"])
            refs.extend(host.file_ref(stage.root / name) for name in stage.outputs if name not in PUBLIC_OUTPUTS)
    members = {host.typed(ref): ref for ref in refs}
    need(all(members[Path(ref["path"])] == ref for ref in refs)
         and all(path.suffix in {".json", ".py", ".sh", ".log"} or
                 (label == "FINAL" and path.parent == stage.root and path.name in stage.outputs)
                 for path in members), "EXACT_ARCHIVE_SCOPE")
    return capture.storage.write_local_archive(stage.name, stage.key, label, binding, members,
                                                ARCHIVE.archive_paths(label, name=stage.name))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    need(re.fullmatch("[0-9a-f]{64}", args.plan_sha256) is not None, "PLAN_SHA")
    role, _, _ = launch_facts(str(args.plan_json), args.plan_sha256)
    print(run(STAGES[role], archived.ref(args.plan_json, args.plan_sha256), args.preflight), flush=True)


if __name__ == "__main__":
    main()
