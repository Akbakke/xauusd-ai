"""Exact, one-use admission for the matched price-fact calendar-order control."""

import os
import sys
from pathlib import Path

from gx1.contracts import gx1_capped_execution_v1 as guards
from gx1.contracts import native_m5_price_fact_batch_order_v1 as order
from gx1.contracts import native_m5_price_fact_execution_v1 as price

NAME = price.CALENDAR_ORDER_NAME
STAGE = NAME.lower()
ROOT = price.EVIDENCE / NAME
PLAN_PATH = ROOT.with_name(NAME + "_PLAN.json")
SCOPE_PATH = ROOT.with_name(NAME + "_SCOPE.json")
QUAL_PATH = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
REQUALIFIED_SCOPE_PATH = ROOT.with_name(NAME + "_SCOPE_CODEX_REQUAL.json")
REQUALIFIED_QUAL_PATH = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION_CODEX_REQUAL.json")
REQUALIFICATION_SOURCE = "gx1/audit/native_m5_price_fact_order_codex_identity_v1.py"
REPO = price.REPO
REFERENCE = "M5_PRICE_FACT_AUX0_SCI_20261212_005"
JUNE = "M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002"
SESSION = "M5_PRICE_FACT_SESSION_GATE_20261213_003"
DATA_KEYS = ("june_truth", "june_control")
RULE = "All 3694 batches unchanged. One calendar-interleaved pass, same optimizer and INITIAL."
NEW_PATHS = {
    "gx1/contracts/native_m5_price_fact_order_execution_v1.py",
    "gx1/contracts/native_m5_price_fact_batch_order_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/audit/native_m5_price_fact_order_scores_v1.py",
    "tests/test_native_m5_price_fact_batch_order_v1.py",
    "tests/test_native_m5_price_fact_order_scores_v1.py",
}
ALLOWED_CHANGED_PARENTS = {
    "gx1/contracts/native_m5_price_fact_execution_v1.py",
    "gx1/audit/native_m5_price_fact_study_v1.py",
    "gx1/audit/native_m5_horizon_path_study_v1.py",
    "scripts/gx1_capped_run.sh",
}
# These four byte-identities were already published after SCI005. The two
# frozen evaluation owners and score aggregation are post-fit only. The
# objective delta removes AUX0 diagnostic autograd and has a parity test.
INHERITED_REVIEWED_DELTAS = {
    "gx1/audit/native_m5_price_fact_evidence_v1.py": "d93017ea5881071cc6b0f265dd55ce4a5b6f35e06170929cd8716cd3d8ad59cd",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py": "7c3cfe78ea7516ff5e190a09d18061f078611b9d03ed800bdc42aff31e14f44d",
    "gx1/contracts/native_m5_price_fact_frozen_eval_v1.py": "e22eb95fcfb1c3a843529751efe1ee77e6a4709b30f364e5e8510999a5bb7f44",
    "gx1/contracts/native_m5_price_fact_objective_v1.py": "d62e9715713d7c1df220ba1f4c92e49e726a1459590f28075b9c7465b65ac949",
}
BASE_FLAGS = ("training_authorized", "TEST_authorized", "relaunch_authorized")
need = price.need
read = price.read_ref


def pin(path, digest):
    return {"path": str(price.EVIDENCE / path), "sha256": digest}


CONTROL = {
    "plan": pin(REFERENCE + "_PLAN.json", "dea379be18d3044a637505a8d09793c49eb46b189051d6566bf36c454df6cc1e"),
    "result": pin(REFERENCE + "/RESULT.json", "ee1ca61783b78f89709bbc8555c6188a6d1206a9ffa89db3d6c598fa17fc9be3"),
    "terminal": pin(REFERENCE + "/TERMINAL.json", "748214d8fd0fe84b7d5fb5b51f2d9dd88b7c6732a286129e672c3517fe60ae0b"),
    "manifest": pin(REFERENCE + "_FINAL_MANIFEST.json", "35cfba49021be79e513be1594d7015a80013713e74c3db3908b2d70c0f244183"),
    "archive_receipt": pin(REFERENCE + "_FINAL_RECEIPT.json", "47fcfc79e55d5148abcbd1c95f4d828efdd49c5dc626b088ec30bfcd98db3927"),
}
JUNE_RESULT = pin(JUNE + "/RESULT.json", "477d6baa1bfe5e31956aeb2aa00bba574b4c87a7eb942bbe0805390b1a8d2278")
TRAIN_CONTROL = pin(SESSION + "/TRAIN_EVIDENCE.json", "ee75451253eace1ece802de6df55791d753b44c8c732921f6465844480ee0f47")
# Observed in the pinned SCI005 RESULT.phase_timing. Keep the 422 MiB
# historical result outside the repeated metadata admission read.
CONTROL_TIMING = {"context_seconds": 49.36463090900003, "initial_authentication_seconds": 47.50741272900001,
                  "runtime_factory_optimizer_seconds": 6.590911757000015,
                  "training_and_checkpoints_seconds": 7062.578018278}
CALENDAR = pin("M5_PRICE_CALENDAR_QUIET_AUDIT_20261212_001/REPORT.json",
               "99145ab2ed641e16795bb03bbad7464b5ca81470dcad6cc5598967ee0e06cfb1")


def order_identity(parent):
    month_rows = read(CALENDAR)["calendar"]["calendar_months"]
    counts = {year: sum(cell["rows"] for month, cell in month_rows.items() if month[:4] == str(year))
              for year in order.TRAIN_YEARS}
    issue_hash = parent["metadata"]["model_contract"]["price_fact_task_contract"]["issue_ns_sha256"]
    return order.calendar_batch_order_from_year_rows(counts, issue_hash)


def control_metadata():
    parent, terminal, manifest, receipt = [read(CONTROL[key]) for key in ("plan", "terminal", "manifest", "archive_receipt")]
    result_members = [item for item in manifest["files"] if item["path"] == CONTROL["result"]["path"]]
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
         and terminal["plan"] == CONTROL["plan"] and terminal["result"] == CONTROL["result"]
         and terminal["test_data_used"] is False and terminal["source_unchanged"] is True
         and parent["limits"]["optimizer_updates"] == 3694
         and len(result_members) == 1 and result_members[0]["sha256"] == CONTROL["result"]["sha256"]
         and parent["name"] == REFERENCE and price.training_auxiliary_loss_weight(parent) == 0.0
         and receipt["manifest_sha256"] == CONTROL["manifest"]["sha256"]
         and receipt["independent_member_readback"] is True
         and receipt["storage_scope"] == "local_3090"
         and receipt["members_verified"] == len(manifest["files"]), "ORDER_AUTHENTIC_COMPLETE_CONTROL")
    return parent, CONTROL_TIMING


def score_bindings():
    result = read(JUNE_RESULT)
    cert_ref = result["target_certificate"]
    cert = read(cert_ref)
    need(result["complete"] and result["test_data_used"] is False and result["rows"] == cert["rows"] == 6024
         and cert["TEST_rows"] == 0 and cert["target_arrays"] == result["target_arrays"]
         and cert["population_role"] == "DEV_JUNE2026", "ORDER_AUTHENTIC_SEALED_JUNE")
    return {"june_result": JUNE_RESULT, "june_cert": cert_ref, "june_truth": result["target_arrays"],
            "june_control": result["matched_ablation"]["prediction"]["arrays"], "train_control": TRAIN_CONTROL,
            "june_comparison": result["matched_comparison"]}


def engine_counts(parent):
    limits = dict(parent["limits"])
    # Preserve every optimizer step and existing periodic/full10 checkpoints.
    limits.update(NN_forwards=3694 + 5 + 63, provider_packet_gathers=3694 + 5 + 63,
                  forward_rows=354550 + 480 + 6024, native_projection_calls=0,
                  prediction_archive_readbacks=0, prediction_archive_writes=0,
                  prediction_prepublication_validations=0, score_calls=0)
    return limits


def scope_document(source_commit, source_owners, identity, *, codex_requalified=False):
    parent, measured = control_metadata()
    need(identity == order_identity(parent), "ORDER_PREDECLARED_YEAR_COUNTS")
    original = {key: digest for key, digest in parent["source_owners"].items()
                if key not in {"CURRENT_HANDOVER.md", "NEXT_RUN_POLICY.json"}}
    new_paths = NEW_PATHS | ({REQUALIFICATION_SOURCE} if codex_requalified else set())
    need(set(source_owners) == set(original) | new_paths, "ORDER_EXACT_SOURCE_CLOSURE")
    need(all(source_owners[key] == INHERITED_REVIEWED_DELTAS.get(key, digest) for key, digest in original.items()
             if key.startswith(("gx1/audit/", "gx1/models/", "gx1/features/", "gx1/contracts/", "scripts/"))
             and key not in ALLOWED_CHANGED_PARENTS), "ORDER_IMMUTABLE_NUMERICAL_SOURCE")
    execution = {**parent["execution"], "outer_seconds": 12030, "internal_seconds": 12000}
    return {"name": NAME, "source_commit": source_commit, "source_owners": source_owners,
            "authority": "SOURCE_ONLY", "science": RULE, "reference": CONTROL, "calendar_evidence": CALENDAR,
            "order_identity": identity, "score_inputs": score_bindings(),
            "execution": execution, "baseline_timing": measured,
            "selection": "Five predeclared TRAIN panels and all 6024 reused June DEV issues. No threshold selection.",
            "verdict": "June price NLL and Brier below prior, and UP AUC improves on control; report both sides and all support.",
            **dict.fromkeys(("execution_authorized", *BASE_FLAGS), False)}


def _read_scope(scope_ref, qref):
    paths = (Path(scope_ref["path"]), Path(qref["path"]))
    requalified = paths == (REQUALIFIED_SCOPE_PATH, REQUALIFIED_QUAL_PATH)
    need(requalified or paths == (SCOPE_PATH, QUAL_PATH), "ORDER_EXACT_SOURCE_PATH")
    scope, q = read(scope_ref), read(qref)
    need(scope == scope_document(scope["source_commit"], scope["source_owners"], scope["order_identity"],
                                 codex_requalified=requalified)
         and q["scope"] == scope_ref and q["source_commit"] == scope["source_commit"]
         and q["source_owners"] == scope["source_owners"] and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS",
         "ORDER_FROZEN_SOURCE_AND_TEST_RECEIPT")
    test = read(q["test_summary"])
    need(test["source_commit"] == scope["source_commit"] and test["exit_code"] == 0
         and test["genuine_model_or_train_payload_used"] is False and test["cases_passed"] > 0,
         "ORDER_FOCUSED_TEST_COMPLETION")
    return scope


def build_plan(scope_ref, qref, boot):
    scope = _read_scope(scope_ref, qref)
    parent = read(CONTROL["plan"])
    reboot_proof = read(boot["postboot_proof"])
    parent_keys = ("architecture", "recipe", "model_function", "profile", "kind", "schema_version", "role",
                   "training_objective", "max_invocations", "existing_input_physical_backup", "run_authority",
                   "training_authorized", "scientific_fit_authorized", "bounded_optimizer_updates_authorized",
                   "M1_used", "GC_used", "TEST_authorized", "TEST_read_allowed",
                   "Entry_Exit_broker_orders_spending_promotion_authority")
    result = {key: parent[key] for key in parent_keys}
    paths = {"CLAIM.json", "RESULT.json", "TERMINAL.json"}
    checkpoint_names = price.old.training_checkpoint_names("scientific", price.RECIPE)
    paths.update(name + suffix for name in checkpoint_names for suffix in (".pt", "_RECEIPT.json"))
    result.update(name=NAME, stage=STAGE, output_root=str(ROOT), source_qualification=qref,
                  source_commit=scope["source_commit"], source_owners=scope["source_owners"],
                  source_owner_count=len(scope["source_owners"]),
                  operator={"path": str(REPO / price.WORKER), "sha256": scope["source_owners"][price.WORKER]},
                  execution=scope["execution"], inputs={**parent["inputs"], "scope_authorization": scope_ref},
                  metadata={**{key: parent["metadata"][key] for key in ("batch_support", "batch_support_basis", "model_contract")},
                            "runtime": reboot_proof["runtime"], "physical_reboot": boot},
                  order_control={"identity": scope["order_identity"], "score_inputs": scope["score_inputs"]},
                  limits=engine_counts(parent), output_names=sorted(paths))
    per_path = price.training_physical_io(result)["per_path_open_counts"]
    per_path.pop(str(ROOT / "TRAIN_FINAL.npz"))
    for key in DATA_KEYS:
        per_path[scope["score_inputs"][key]["path"]] = 3
    result["physical_io"] = {"per_path_open_counts": per_path, "total_payload_opens": sum(per_path.values())}
    return result


def launch_facts(path, sha256):
    plan = price.read_plan(path, sha256)
    need(Path(path) == PLAN_PATH and plan == build_plan(plan["inputs"]["scope_authorization"], plan["source_qualification"],
                                                      plan["metadata"]["physical_reboot"])
         and ROOT.resolve() == ROOT and not ROOT.exists() and not ROOT.is_symlink(),
         "ORDER_WHOLE_FRESH_SCIENTIFIC_PLAN")
    return {"role": "scientific", "execution": plan["execution"], "name": NAME, "output_root": str(ROOT)}


def require_execution(path, sha256, role, *, bound_metadata, environ=None, argv=None, executable=None,
                      cwd=None, trainer_check=None, power_check=None):
    from gx1.audit import native_m5_price_fact_order_host_v1 as host

    facts = launch_facts(path, sha256)
    binding = {"path": str(path), "sha256": sha256}
    plan = price.read_plan(path, sha256)
    args = sys.argv if argv is None else argv
    preflight = args[-1:] == ["--preflight"]
    expected_args = [str(REPO / price.WORKER), "--plan-json", str(path), "--plan-sha256", sha256]
    if preflight:
        expected_args.append("--preflight")
    need(role == "scientific" and args == expected_args and Path(cwd or Path.cwd()) == REPO
         and Path(executable or sys.executable).absolute() == REPO / ".venv/bin/python", "ORDER_EXACT_SCI_CLI")
    b = bound_metadata
    need(b.get("plan") == binding and b.get("plan_value") == plan and b.get("preflight") is preflight
         and b["output_root"] == str(ROOT) and b["payload_guard"]["physical_payload_opens"] == {}
         and b["payload_guard"]["denied_attempts"] == 0, "ORDER_METADATA_ONLY_BEFORE_CLAIM")
    policy = read(b["policy"])
    section = policy["current_work"]["direction_low_adverse_work"]
    state = section["price_fact_order_control"]
    gate = policy[STAGE]
    admitted = not preflight
    expected_counts = {"max_invocations": 1, "claimed_invocations": 0, "completed_invocations": 0,
                       "remaining_invocations": int(admitted)}
    need(all(policy.get(key) is (admitted if key in ("training_enabled", "native_training_enabled") else False)
                for key in price.FLAGS)
         and state["plan"] == gate["plan"] == binding and state["scope"] == plan["inputs"]["scope_authorization"]
         and state["qualification"] == gate["source_qualification"] == plan["source_qualification"]
         and gate["status"] == ("ADMITTED_ONE_USE" if admitted else "PREPARED_NOT_ADMITTED")
         and all(gate.get(key) is admitted for key in ("execution_authorized", "training_authorized", "scientific_fit_authorized"))
         and all(gate.get(key) is False for key in ("relaunch_authorized", "TEST_authorized", "bounded_optimizer_updates_authorized"))
         and all(type(gate.get(key)) is int and gate[key] == n for key, n in expected_counts.items()),
         "ORDER_EXACT_POLICY_ONE_USE")
    if admitted:
        pre = read(gate["preflight"])
        need(pre["status"] == "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL" and pre["plan"] == binding
             and section["active_stage"] == STAGE and section["active_plan"] == policy["current_work"]["active_plan"] == binding
             and section.get("prepared_plan") is None, "ORDER_EXACT_ACTIVE_QUALIFIED_PREFLIGHT")
    else:
        need(section["active_plan"] is policy["current_work"]["active_plan"] is None
             and section["prepared_plan"] == binding, "ORDER_EXACT_PREPARED_SCOPE")
    host.require_order_archive(gate["SOURCE_backup"], binding, "SOURCE")
    env = os.environ if environ is None else environ
    expected = price.old.training_environment_binding(path, sha256, role, price.old.training_execution_profile(role))
    expected.update(GX1_TRAINER_MAX_WALL_SECONDS=str(facts["execution"]["outer_seconds"]),
                    GX1_TRAINER_MODEL_MAX_WALL_SECONDS=str(facts["execution"]["internal_seconds"]))
    need(all(env.get(key) == value for key, value in expected.items())
         and all(key in expected for key in env if key.startswith(price.PREFIX))
         and all(value in ("false", "") for key, value in env.items()
                 if key.startswith("GX1_NATIVE_") and not key.startswith(price.PREFIX)), "ORDER_CANONICAL_PROTECTED_ENV")
    live = b["live_runtime"]
    host.require_current_order_boot(plan["metadata"]["physical_reboot"], source_commit=plan["source_commit"], live_runtime=live)
    proof = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(power["exact_power_verified_before_NN"] is True and power["target_power_limit_w"] == 200, "ORDER_SIGNED_NVML_POWER")
    return {**proof, "plan": binding, "role": role, "preflight": preflight, "power_proof": power,
            "execution": facts["execution"], "scientific_fit_authority_granted": admitted}
