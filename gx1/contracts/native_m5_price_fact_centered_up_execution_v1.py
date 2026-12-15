"""Exact one-use SCI005 contrast with the qualified centered UP gradient."""

import os
from pathlib import Path
import re
import sys

from gx1.audit import native_m5_h1_linear_host_v1 as boot
from gx1.audit import native_m5_h1_m5_context_v1 as archive
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts import gx1_capped_execution_v1 as guards
from gx1.contracts import native_m5_price_fact_execution_v1 as price
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control

NAME = price.CENTERED_UP_SCI_NAME
STAGE = NAME.lower()
ROOT = price.EVIDENCE / NAME
PLAN_PATH = ROOT.with_name(NAME + "_PLAN.json")
SCOPE_PATH = price.CENTERED_UP_SCI_SCOPE_PATH
QUAL_PATH = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
TIMING_PATH = ROOT.with_name(NAME + "_TIMING_QUALIFICATION.json")
RUNTIME_PATH = ROOT.with_name(NAME + "_POSTBOOT_RUNTIME.json")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
PREFLIGHT_PATH = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
ROUTING = price.CENTERED_UP_ROUTING_ID
COLD_NAME = boot.CENTERED_UP_COLD_NAME
COLD_FINAL = control.pin(COLD_NAME + "_FINAL.receipt.json",
                         "5d29b4aa9c4f671cfc5f37e3cf84c6da9a3799054d754ffff49629dd26bcca20")
COLD_RESULT = control.pin(COLD_NAME + "/RESULT.json",
                          "3d2fd33f859f6b8729ccb9b8e139f38fbacb4a2a61fe1b1d3ae8b3810a1998f0")
CLOSED = ("execution_authorized", "genuine_payload_reads_authorized",
          "genuine_native_model_or_optimizer_work_authorized", "training_authorized",
          "bounded_optimizer_updates_authorized", "scientific_fit_authorized",
          "heavy_payload_authorized", "TEST_authorized", "TEST_read_allowed", "M1_used",
          "GC_used", "Entry_Exit_broker_orders_spending_promotion_authority")
CONTROL_ELAPSED_SECONDS = 17300.401862061997
CHANGED_SCI005_OWNERS = {
    "GX1_RULES.md",
    "gx1/audit/native_m5_price_fact_study_v1.py",
    "gx1/contracts/native_m5_price_fact_execution_v1.py",
    "scripts/gx1_capped_run.sh",
}
INHERITED_OWNER_REVISIONS = {
    **control.INHERITED_REVIEWED_DELTAS,
    "gx1/audit/build_native_m5_ta_feature_cache_v1.py": "c225916b8f9c6148d6759202f163b84a1b71066f458b7e02d530af320e6fd27d",
    "gx1/audit/native_m5_horizon_path_study_v1.py": "9b9ac573c12e0f0308ad5a5af86d52d5716c95c309337ff23b1d989b3d0ffb80",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py": "6068cadb828aa00137adff41e69e2f87261bb9ffbd2d85124edf621dc02398c9",
}
ADDED_OWNERS = {
    "gx1/contracts/native_m5_price_fact_centered_up_execution_v1.py",
    "gx1/contracts/native_m5_price_fact_order_execution_v1.py",
    "gx1/contracts/native_m5_price_fact_batch_order_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_gradient_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_aux0_defender_identity_261110_v1.py",
    "gx1/audit/native_m5_aux0_codex_identity_261212_v1.py",
    "gx1/audit/native_m5_price_fact_order_codex_identity_v1.py",
    "tests/test_native_m5_price_fact_centered_up_scientific_v1.py",
}


def need(condition, detail):
    if not condition:
        raise ValueError("CENTERED_UP_SCI_" + detail)


def cold_evidence():
    ctx = boot.centered_up_scientific_boot()
    terminal = host.read(ctx.previous_terminal)
    result = host.read(COLD_RESULT)
    final = host.read(COLD_FINAL, archive.archive_paths("FINAL", name=COLD_NAME)[2])
    manifest = host.read(final["manifest"], archive.archive_paths("FINAL", name=COLD_NAME)[1])
    members = {member["path"]: member["sha256"] for member in manifest["members"]}
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
         and terminal["source_unchanged"] is True and terminal["remaining_invocations"] == 0
         and terminal["test_data_used"] is result["test_data_used"] is False
         and terminal["result"] == COLD_RESULT and result["plan"] == terminal["plan"] == manifest["plan"] == final["plan"]
         and result["claim"] == terminal["claim"] and result["optimizer_updates"] == 2
         and result["measured"]["method"] == ROUTING
         and result["measured"]["cold_parity"] == {"fresh_process": True, "full10_bitexact": True,
                                                  "outside_bitexact": True, "step_history_exact": True}
         and final["name"] == manifest["name"] == COLD_NAME and final["label"] == manifest["label"] == "FINAL"
         and final["storage_scope"] == "local_3090" and final["members_verified"] == len(members)
         and final["independent_member_readback"] is final["fsync_file_and_parent"] is True
         and all(members.get(ref["path"]) == ref["sha256"] for ref in
                 (ctx.previous_terminal, COLD_RESULT, terminal["claim"], terminal["plan"])),
         "QUALIFIED_NATIVE_TRANSITION")
    return result, [ctx.previous_terminal, COLD_RESULT, COLD_FINAL, final["manifest"]]


def control_owners(parent):
    return {key: digest for key, digest in parent["source_owners"].items()
            if key not in {"CURRENT_HANDOVER.md", "NEXT_RUN_POLICY.json"}}


def source_hashes(parent):
    return {key: host.file_ref(price.REPO / key)["sha256"]
            for key in sorted(set(control_owners(parent)) | ADDED_OWNERS)}


def timing_document(parent, phase_timing):
    execution = parent["execution"]
    need(0 < phase_timing["training_and_checkpoints_seconds"] < CONTROL_ELAPSED_SECONDS < execution["internal_seconds"]
         and execution["outer_seconds"] - execution["internal_seconds"] == 30,
         "CONTROL_MEASURED_RUNTIME")
    return {"status": "PASS_MEASURED_7250_PHASE_TIMING_BUDGET",
            "model_contract_sha256": parent["metadata"]["model_contract"]["contract_sha256"],
            "execution": execution, "measured_parent": control.CONTROL,
            "measured_parent_elapsed_seconds": CONTROL_ELAPSED_SECONDS,
            "measured_parent_training_phases": phase_timing,
            "candidate_elapsed_verified": False,
            "bound_control_batches": 3694, "bound_control_rows": 354550}


def scope_document(commit, owners, timing_ref):
    parent, phases = control.control_metadata()
    original = control_owners(parent)
    need(set(owners) == set(original) | ADDED_OWNERS
         and all(owners[key] == INHERITED_OWNER_REVISIONS.get(key, digest) for key, digest in original.items()
                 if key not in CHANGED_SCI005_OWNERS and not key.startswith("tests/")), "EXACT_SCI005_SOURCE_COMPARISON")
    need(host.read(timing_ref, TIMING_PATH) == timing_document(parent, phases), "EXACT_MEASURED_TIMING_BASIS")
    _, cold_refs = cold_evidence()
    return {"name": NAME, "source_commit": commit, "source_owners": owners,
            "schema": price.TRAINING_SCHEMA, "model_function": price.MODEL_FUNCTION, "raw_scalar_outputs": 7250,
            "roles": ["scientific"], "names": {"scientific": NAME}, "recipe": parent["recipe"],
            "execution": parent["execution"], "model_contract_sha256": parent["metadata"]["model_contract"]["contract_sha256"],
            "up_gradient_routing": ROUTING, "training_objective": parent["training_objective"],
            "timing_budget_qualification": timing_ref, "control": control.CONTROL, "mechanics": cold_refs,
            "source_preparation_authorized": True, "source_only_not_job_admission": True, **dict.fromkeys(CLOSED, False)}


def scope(plan):
    scope_ref = plan["inputs"]["scope_authorization"]
    qref = plan["source_qualification"]
    value = host.read(scope_ref, SCOPE_PATH)
    q = host.read(qref, QUAL_PATH)
    owners = value["source_owners"]
    need(value == scope_document(value["source_commit"], owners, value["timing_budget_qualification"])
         and plan["name"] == NAME and plan["stage"] == STAGE and plan["role"] == "scientific"
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["source_commit"] == value["source_commit"] == plan["source_commit"]
         and q["scope_authorization"] == scope_ref
         and q["source_owner_scopes"][price.TRAINING_SCHEMA] == owners == plan["source_owners"]
         and q["real_models_or_data_loaded"] is False and q["cases_passed"] > 0
         and q["operator"] == plan["operator"] == {"path": str(price.REPO / price.WORKER), "sha256": owners[price.WORKER]},
         "QUALIFIED_EXACT_SOURCE")
    return scope_ref, value


def build_plan(scope_ref, qref, post_ref, runtime_ref):
    value = host.read(scope_ref, SCOPE_PATH)
    q = host.read(qref, QUAL_PATH)
    parent, _ = control.control_metadata()
    runtime = host.read(runtime_ref, RUNTIME_PATH)
    ctx = boot.centered_up_scientific_boot()
    post = host.read(post_ref, ctx.post_path)
    cold, _ = cold_evidence()
    need(q["source_commit"] == value["source_commit"] == runtime["source_commit"]
         and q["scope_authorization"] == scope_ref and post["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED"
         and all(runtime[key] == post["after"][key] for key in ("physical_windows_boot_id", "wsl_boot_id"))
         and runtime["physical_windows_boot_id"] > cold["runtime"]["physical_windows_boot_id"]
         and all(runtime[key] == cold["runtime"][key] for key in ("gpu", "library_versions")),
         "MATCHED_GPU_RUNTIME_NEW_PHYSICAL_BOOT")
    owners = value["source_owners"]
    plan = {**parent, "name": NAME, "stage": STAGE, "output_root": str(ROOT), "source_qualification": qref,
            "source_commit": value["source_commit"], "source_owners": owners, "source_owner_count": len(owners),
            "operator": q["operator"], "execution": value["execution"], "up_gradient_routing": ROUTING,
            "inputs": {**parent["inputs"], "scope_authorization": scope_ref},
            "metadata": {key: parent["metadata"][key] for key in ("batch_support", "batch_support_basis", "model_contract")}}
    plan["metadata"].update(runtime=runtime, runtime_proof=runtime_ref, physical_reboot=post_ref)
    plan["physical_io"] = price.training_physical_io(plan)
    limit, support = plan["limits"], plan["metadata"]["batch_support"]
    need(limit == price.training_role_limits("scientific", support)
         and plan["output_names"] == price.training_output_names("scientific")
         and support["rows"] == 354550 and support["batches"] == 3694 and support["tail_rows"] == 22
         and all(support["any_known_by_batch"]) and limit["optimizer_updates"] == 3694 and limit["SCORE_rows"] == limit["TEST_rows"] == 0
         and {"order_control", "cold_recovery"}.isdisjoint(plan)
         and plan["execution"] == price._scientific_execution_profile(value), "EXACT_ONE_CHRONOLOGICAL_TRAIN_PASS")
    scope(plan)
    return plan


def launch_facts(path, sha256):
    plan = price.read_plan(path, sha256)
    need(Path(path) == PLAN_PATH and not ROOT.exists() and not ROOT.is_symlink() and ROOT.resolve() == ROOT
         and plan == build_plan(plan["inputs"]["scope_authorization"], plan["source_qualification"],
                                plan["metadata"]["physical_reboot"], plan["metadata"]["runtime_proof"]),
         "EXACT_UNCLAIMED_PLAN")
    return {"role": "scientific", "execution": plan["execution"], "name": NAME, "output_root": str(ROOT)}


def policy_gate(policy, plan, binding, *, admitted):
    work = policy["current_work"]
    nested = work["direction_low_adverse_work"]
    gate = policy[STAGE]
    ctx = boot.centered_up_scientific_boot()
    counters = {"max_invocations": 1, "claimed_invocations": 0, "completed_invocations": 0,
                "remaining_invocations": int(admitted)}
    need(all(policy[key] is (admitted if key in ("training_enabled", "native_training_enabled") else False)
             for key in price.FLAGS + ("tf32_allowed",))
         and nested[STAGE] == gate and nested["TEST_authorized"] is gate["TEST_authorized"] is False
         and all(node["latest_terminal"] == ctx.previous_terminal for node in (work, nested))
         and gate["plan"] == binding and gate["scope_authorization"] == plan["inputs"]["scope_authorization"]
         and gate["source_qualification"] == plan["source_qualification"]
         and gate["status"] == ("ADMITTED_ONE_USE" if admitted else "PREPARED_NOT_ADMITTED")
         and all(gate[key] is admitted for key in ("execution_authorized", "training_authorized", "scientific_fit_authorized"))
         and gate["relaunch_authorized"] is gate["bounded_optimizer_updates_authorized"] is False
         and all(type(gate[key]) is int and gate[key] == value for key, value in counters.items())
         and all(node["active_stage"] == (STAGE if admitted else None)
                 and node["active_plan"] == (binding if admitted else None)
                 and node["prepared_plan"] == (None if admitted else binding) for node in (work, nested)),
         "EXACT_POLICY_ONE_USE")
    if admitted:
        pre = host.read(gate["preflight"], PREFLIGHT_PATH)
        proof = pre["execution"]
        need(pre["status"] == PREFLIGHT_PASS and pre["plan"] == proof["plan"] == binding
             and proof["preflight"] is True and proof["scientific_fit_authority_granted"] is False
             and proof["training_authority_granted"] is False and proof["role"] == "scientific"
             and proof["physical_reboot"] == plan["metadata"]["physical_reboot"]
             and proof["execution"] == plan["execution"]
             and proof["power_proof"]["exact_power_verified_before_NN"] is True
             and proof["power_proof"]["target_power_limit_w"] == 200, "PREFLIGHT_BEFORE_ADMISSION")
    return gate


def exact_members(refs):
    members = {}
    for ref in refs:
        path = host.typed(ref)
        need(path not in members or members[path] == ref, "CONSISTENT_ARCHIVE_REFERENCE")
        members[path] = ref
    return members


def source_members(plan, binding):
    scope_ref, value = scope(plan)
    ctx = boot.centered_up_scientific_boot()
    return [binding, scope_ref, plan["source_qualification"], plan["metadata"]["runtime_proof"],
            value["timing_budget_qualification"], *(ref for key, ref in value["control"].items() if key != "result"),
            *value["mechanics"],
            *boot.boot_archive_refs(plan["metadata"]["physical_reboot"], context=ctx),
            *({"path": str(price.REPO / key), "sha256": sha} for key, sha in plan["source_owners"].items())]


def require_source_archive(ref, plan, binding):
    archive.archive_verified(ref, binding, "SOURCE", name=NAME)
    receipt = host.read(ref)
    manifest = host.read(receipt["manifest"])
    members = {item["path"]: item["sha256"] for item in manifest["members"]}
    need(len(members) == len(manifest["members"])
         and members == {str(path): r["sha256"] for path, r in exact_members(source_members(plan, binding)).items()},
         "ARCHIVED_EXACT_SOURCE_MEMBERS")


def require_execution(path, sha256, role, *, bound_metadata, environ=None, argv=None, executable=None,
                      cwd=None, trainer_check=None, power_check=None):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as cuda

    facts = launch_facts(path, sha256)
    binding = {"path": str(path), "sha256": sha256}
    plan = price.read_plan(path, sha256)
    args = sys.argv if argv is None else argv
    preflight = args[-1:] == ["--preflight"]
    expected_args = [str(price.REPO / price.WORKER), "--plan-json", str(path), "--plan-sha256", sha256]
    if preflight:
        expected_args.append("--preflight")
    need(role == "scientific" and args == expected_args and Path(cwd or Path.cwd()) == price.REPO
         and Path(executable or sys.executable).absolute() == price.REPO / ".venv/bin/python", "EXACT_CANONICAL_CLI")
    bound = bound_metadata
    payload = bound["payload_guard"]
    need(bound["plan"] == binding and bound["plan_value"] == plan and bound["preflight"] is preflight
         and bound["output_root"] == str(ROOT) and payload["physical_payload_opens"] == {}
         and payload["denied_attempts"] == 0, "METADATA_ONLY_BEFORE_CLAIM")
    gate = policy_gate(host.read(bound["policy"], host.POLICY), plan, binding, admitted=not preflight)
    require_source_archive(gate["SOURCE_backup"], plan, binding)
    env = os.environ if environ is None else environ
    expected = price.old.training_environment_binding(path, sha256, role, price.old.training_execution_profile(role))
    expected.update(GX1_TRAINER_MAX_WALL_SECONDS=str(facts["execution"]["outer_seconds"]),
                    GX1_TRAINER_MODEL_MAX_WALL_SECONDS=str(facts["execution"]["internal_seconds"]))
    need(all(env.get(key) == value for key, value in expected.items())
         and all(key in expected for key in env if key.startswith(price.PREFIX))
         and all(value in ("", "false") for key, value in env.items()
                 if key.startswith("GX1_NATIVE_") and not key.startswith(price.PREFIX)), "EXACT_PROTECTED_ENVIRONMENT")
    current = boot.require_current_boot(plan["metadata"]["physical_reboot"], source_commit=plan["source_commit"],
                                        source_qualification=plan["source_qualification"], context=boot.centered_up_scientific_boot())
    live = bound["live_runtime"]
    cuda.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    need(all(live[key] == current["after"][key] for key in ("physical_windows_boot_id", "wsl_boot_id")), "EXACT_BOOT_RUNTIME")
    proof = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    monitor = signed_monitor(env["GX1_TRAINER_GUARD_LOG_PATH"])
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(bound)
    need(power["exact_power_verified_before_NN"] is True and power["target_power_limit_w"] == 200,
         "EXACT_SIGNED_NVML_POWER")
    return {**proof, "guard_log_path": str(monitor), "plan": binding, "role": role, "preflight": preflight, "power_proof": power,
            "execution": facts["execution"], "actual_start_verified_before_NN": True,
            "training_authority_granted": not preflight, "scientific_fit_authority_granted": not preflight,
            "physical_reboot": plan["metadata"]["physical_reboot"]}



def signed_monitor(value):
    path = Path(value)
    need(path.parent == price.EVIDENCE and path.resolve() == path and not path.is_symlink()
         and path.is_file() and re.fullmatch(r"\." + re.escape(NAME) + r"\.guard\.[A-Za-z0-9]+\.log", path.name),
         "EXACT_SIGNED_MONITOR")
    return path


def completed_monitor(path, profile):
    events = path.read_text().splitlines()
    need(sum(" event=start " in line for line in events) == 1, "ONE_MONITOR_START")
    exits = [line for line in events if " event=exit child_status=0 " in line]
    need(len(exits) == 1 and all(" event=fatal " not in line for line in events), "MONITOR_COMPLETE")
    summary = dict(field.split("=", 1) for field in exits[0].split()[1:])
    need(int(summary["telemetry_samples"]) > 0
         and 0 < float(summary["peak_core_temp_c"]) <= profile["GPU_core_stop_C"]
         and 0 < float(summary["peak_memory_temp_c"]) <= profile["GPU_memory_stop_C"]
         and 0 < float(summary["peak_power_draw_w"]) <= profile["GPU_draw_stop_W"]
         and 0 < int(summary["peak_memory_used_mib"]) * (1024 ** 2) <= profile["cuda_peak_reserved_bytes_max"],
         "MONITOR_WITHIN_DECLARED_LIMITS")


def archive_phase(label, binding):
    host.capped()
    plan = host.read(binding, PLAN_PATH)
    scope(plan)
    policy_ref = host.file_ref(host.POLICY)
    gate = policy_gate(host.read(policy_ref, host.POLICY), plan, binding, admitted=label == "FINAL")
    if label == "SOURCE":
        refs = source_members(plan, binding)
    else:
        need(label == "FINAL", "ARCHIVE_LABEL")
        terminal_ref = host.file_ref(ROOT / "TERMINAL.json")
        terminal = host.read(terminal_ref)
        claim = host.read(terminal["claim"], ROOT / "CLAIM.json")
        complete = terminal["status"] == "COMPLETE"
        monitor = signed_monitor(claim["execution"]["guard_log_path"])
        require_source_archive(gate["SOURCE_backup"], plan, binding)
        need(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
             and terminal["test_data_used"] is False and terminal["exit_code"] == (0 if complete else 1)
             and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"), "EXACT_TERMINAL_CLAIM")
        paths = set(ROOT.iterdir())
        names = {path.name for path in paths}
        declared = set(plan["output_names"])
        if complete:
            need(names == declared and terminal["source_unchanged"] is True
                 and terminal["result"]["path"] == str(ROOT / "RESULT.json"), "COMPLETE_DECLARED_OUTPUTS")
            completed_monitor(monitor, plan["execution"])
        else:
            need(names <= declared and terminal.get("result") is None, "REGISTERED_PARTIAL_EVIDENCE")
        outputs = [host.file_ref(path) for path in sorted(paths)]
        if complete:
            need(terminal["result"] in outputs, "COMPLETE_BOUND_RESULT")
        refs = [binding, policy_ref, gate["preflight"], gate["SOURCE_backup"], host.file_ref(RUN_LOG),
                host.file_ref(monitor), *outputs]
    members = exact_members(refs)
    allowed_meta = {".json", ".py", ".ps1", ".sh", ".log", ".md"}
    need(all((path.is_relative_to(price.REPO) or path.is_relative_to(price.EVIDENCE)) and (
             path.suffix in allowed_meta or label == "FINAL" and path.parent == ROOT
             and path.name in plan["output_names"] and path.suffix in {".pt", ".npz"}) for path in members),
         "BOUND_LOCAL_ARCHIVE_TYPES")
    return boot.write_local_archive(NAME, STAGE, label, binding, members, archive.archive_paths(label, name=NAME))
