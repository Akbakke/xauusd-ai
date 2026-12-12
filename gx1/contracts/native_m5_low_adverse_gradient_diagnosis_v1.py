"""Exact zero-update FINAL/TRAIN96 gradient execution authority.

The worker owns authenticated inputs, source/policy admission and payload IO.
This owner binds metadata before the unchanged canonical hardware guards.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

from gx1.contracts import native_m5_low_adverse_execution_v1 as previous
from gx1.contracts import gx1_capped_execution_v1 as guards

SCHEMA = "gx1_native_m5_low_adverse_gradient_diagnosis_v1_plan"
KIND = "native_m5_low_adverse_gradient_diagnosis"
MODEL_FUNCTION = "native_m5_low_adverse_mean"
PROFILE = "native_m5_low_adverse_gradient_cuda_v1"
ROLE = "gradient"
PREFIX = "GX1_NATIVE_M5_LOW_ADVERSE_GRADIENT"
REPO = Path("/home/andre2/src/GX1_CURRENT")
EVIDENCE = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")
NAME = "M5_FINAL_TRAIN96_GRADIENT_20261206_001"
OPTIMIZER_NAME = "M5_FINAL_TRAIN96_GRADIENT_20261206_002"
OPTIMIZER_SCHEMA = "gx1_native_m5_low_adverse_optimizer_geometry_v1_plan"
OPTIMIZER_DIRECTION_MODE = "read_only_frozen_AdamW_proposal_geometry_no_parameter_update"
MODULE = "gx1.audit.native_m5_low_adverse_gradient_diagnosis_v1"
WORKER = "gx1/audit/native_m5_low_adverse_gradient_diagnosis_v1.py"
GRADIENT_PANEL = {
    "population": "FIT", "axis_positions": {"start": 0, "stop": 96},
    "FIT_rows": 70579, "FIT_known_counts": [70311] * 7, "mode": "eval",
}
ZERO_WORK = (
    "optimizer_constructions", "optimizer_updates", "backward_calls", "model_fits",
    "normalization_fits", "target_statistics_fits", "prior_fits", "calibration_fits",
    "additional_model_fits", "HPO_trials", "raw_feature_materializations",
    "checkpoint_writes", "checkpoint_readbacks", "prediction_archive_writes",
    "prediction_archive_readbacks", "score_calls", "SCORE_rows", "TEST_rows",
    "M1_rows", "GC_rows", "output_npz_writes",
)


def _need(ok, reason):
    if not bool(ok):
        raise RuntimeError("M5_GRADIENT_EXECUTION_" + reason)


def plan_name_spec(name):
    """Only the consumed original diagnostic and its separately admitted successor."""
    _need(type(name) is str and name in (NAME, OPTIMIZER_NAME), "EXACT_PLAN_NAME")
    return {"name": name, "schema_version": SCHEMA if name == NAME else OPTIMIZER_SCHEMA}


def profile(role=ROLE):
    _need(type(role) is str and role == ROLE, "ROLE")
    return PROFILE


def execution_profile(role=ROLE):
    profile(role)
    return previous.execution_profile("initial")


def required_limits(role=ROLE, *, name=NAME):
    profile(role)
    plan_name_spec(name)
    limits = {
        **dict.fromkeys(ZERO_WORK, 0),
        "model_constructions": 1, "model_restores": 1, "checkpoint_loads": 1,
        "NN_forwards": 1, "provider_packet_gathers": 1, "forward_rows": 96,
        "autograd_grad_calls": 6, "input_npz_decodes": 3, "source_arrays_decoded": 47,
        "feature_archive_decodes": 1, "feature_fields_decoded": 27,
        "native_target_archive_decodes": 1, "native_target_arrays_decoded": 15,
        "own_target_archive_decodes": 1, "own_target_arrays_decoded": 5,
        "full_input_qualifications": 1,
    }
    if name == OPTIMIZER_NAME:
        limits.update(optimizer_geometry_calls=1, optimizer_moment_reads=1)
    return limits


def environment_binding(path, sha256, role=ROLE):
    profile(role)
    env = {
        k: v for k, v in previous.environment_binding(path, sha256, "initial").items()
        if not (k == previous.PREFIX or k.startswith(previous.PREFIX + "_"))
    }
    env.update({PREFIX: "true", PREFIX + "_ROLE": ROLE,
                PREFIX + "_PLAN_JSON": str(path), PREFIX + "_PLAN_SHA256": sha256})
    return env


def require_execution(plan_path, plan_sha256, role=ROLE, *, bound_metadata,
                      environ=None, argv=None, executable=None, cwd=None,
                      trainer_check=None, power_check=None):
    """Attest the exact metadata, then invoke existing resource/power guards once."""
    profile(role)
    path = Path(plan_path)
    name = path.name.removesuffix("_PLAN.json")
    spec = plan_name_spec(name)
    _need(type(plan_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", plan_sha256)
          and path == EVIDENCE / (name + "_PLAN.json"), "PLAN_PATH_SHA")
    _need(path.is_file() and not path.is_symlink() and path.resolve() == path,
          "CANONICAL_PLAN")
    raw = path.read_bytes()
    import hashlib
    _need(hashlib.sha256(raw).hexdigest() == plan_sha256, "PLAN_SHA")
    plan = json.loads(
        raw, object_pairs_hook=previous._json_object,
        parse_constant=lambda value: (_ for _ in ()).throw(
            RuntimeError("M5_GRADIENT_EXECUTION_JSON_CONSTANT")),
    )
    actual_argv = sys.argv if argv is None else argv
    preflight = actual_argv[-1:] == ["--preflight"]
    args = ["--plan-json", str(path), "--plan-sha256", plan_sha256]
    if preflight:
        args.append("--preflight")
    actual_cwd = Path.cwd() if cwd is None else Path(cwd)
    actual_python = sys.executable if executable is None else executable
    _need(actual_cwd == REPO and Path(actual_python).absolute() == REPO / ".venv/bin/python"
          and type(actual_argv) is list and len(actual_argv) == len(args) + 1
          and Path(actual_argv[0]).resolve() == REPO / WORKER
          and actual_argv[1:] == args, "CLI")
    b = bound_metadata
    _need(type(b) is dict and b.get("plan") == {"path": str(path), "sha256": plan_sha256}
          and previous._exact(b.get("plan_value"), plan)
          and b.get("output_root") == str(EVIDENCE / name)
          and b.get("preflight") is preflight
          and type(b.get("policy")) is dict and type(b.get("payload_guard")) is dict,
          "INSPECTED_METADATA")
    _need(type(plan) is dict and plan.get("schema_version") == spec["schema_version"]
          and plan.get("kind") == KIND and plan.get("model_function") == MODEL_FUNCTION
          and plan.get("profile") == PROFILE and plan.get("role") == ROLE
          and plan.get("name") == name and plan.get("stage") == name.lower()
          and plan.get("output_root") == b["output_root"]
          and previous._exact(plan.get("execution"), execution_profile())
          and type(plan.get("max_invocations")) is int and plan["max_invocations"] == 1
          and all(plan.get(k) is False for k in (
              "training_authorized", "scientific_fit_authorized", "M1_used", "GC_used",
              "TEST_read_allowed", "Entry_Exit_broker_orders_spending_promotion_authority")),
          "ZERO_UPDATE_PLAN")
    limits = plan.get("limits")
    needed = required_limits(name=name)
    _need(type(limits) is dict and all(type(k) is str and type(v) is int and v >= 0
                                      for k, v in limits.items())
          and all(type(limits.get(k)) is int and limits[k] == v for k, v in needed.items()),
          "EXACT_LIMITS")
    metadata = plan.get("metadata")
    _need(type(metadata) is dict
          and previous._exact(metadata.get("gradient_panel"), GRADIENT_PANEL)
          and metadata.get("panel_known_counts") == [96] * 7
          and all(type(v) is int for v in metadata["panel_known_counts"])
          and all(type(metadata.get(k)) is str
                  and re.fullmatch(r"[0-9a-f]{64}", metadata[k]) is not None
                  for k in ("panel_issue_ns_sha256", "panel_source_rows_sha256")),
          "FIXED_GENUINE_TRAIN_PANEL")
    if name == OPTIMIZER_NAME:
        inputs = plan.get("inputs")
        ref = metadata.get("optimizer_geometry_design")
        _need(type(inputs) is dict and type(ref) is dict and set(ref) == {"path", "sha256"}
              and type(ref.get("path")) is str and Path(ref["path"]).is_absolute()
              and str(Path(ref["path"])) == ref["path"] and ".." not in Path(ref["path"]).parts
              and Path(ref["path"]).suffix == ".json"
              and type(ref.get("sha256")) is str
              and re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]) is not None
              and previous._exact(ref, inputs.get("optimizer_geometry_design"))
              and previous._exact(ref, inputs.get("design"))
              and metadata.get("optimizer_direction_mode") == OPTIMIZER_DIRECTION_MODE,
              "READ_ONLY_OPTIMIZER_GEOMETRY_DESIGN")
    planned, live = metadata.get("runtime"), b.get("live_runtime")
    _need(type(planned) is dict and type(live) is dict and set(planned) == set(live)
          and all(previous._exact(live[k], v) for k, v in planned.items()
                  if k != "observed_utc"), "RUNTIME_BINDING")
    env = os.environ if environ is None else environ
    expected = environment_binding(path, plan_sha256)
    _need(type(env) is dict or hasattr(env, "items"), "ENVIRONMENT_TYPE")
    _need(all(env.get(k) == v for k, v in expected.items())
          and all(not k.startswith(PREFIX) or k in expected for k in env)
          and all(v in ("", "false") for k, v in env.items()
                  if k.startswith("GX1_NATIVE_") and not k.startswith(PREFIX)),
          "EXACT_ENVIRONMENT")
    resource = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    _need(type(resource) is dict and type(power) is dict
          and power.get("exact_power_verified_before_NN") is True
          and type(power.get("target_power_limit_w")) is int
          and power["target_power_limit_w"] == 200, "ACTUAL_START_POWER")
    return {
        **resource, "metadata_verified": True, "plan": b["plan"], "role": ROLE,
        "execution": execution_profile(), "preflight": preflight,
        "power_proof": power, "actual_start_verified_before_NN": True,
        "requires_actual_start_guard_before_NN": True,
        "training_authority_granted": False, "optimizer_authority_granted": False,
        "scientific_fit_authority_granted": False, "main_fit_authority_granted": False,
        "forward_limit": 1, "forward_row_limit": 96, "autograd_grad_call_limit": 6,
        "optimizer_update_limit": 0,
    }


# New immutable one-use identity. Original PLAN names, APIs and 7-head scopes
# above are intentionally unchanged; dispatch is explicit at the worker edge.
PRICE_CONSUMED_NAME = "M5_PRICE_FACT_LEARNING_DIAGNOSIS_20261212_001"
PRICE_NAME = "M5_PRICE_FACT_LEARNING_DIAGNOSIS_20261212_002"
PRICE_SCHEMA = "gx1_native_m5_price_fact_learning_diagnosis_v1_plan"
PRICE_MODEL_FUNCTION = "native_m5_price_fact_full_day"
PRICE_NODE = "next_price_learning_diagnosis"
PRICE_SCI_COMMIT = "50c3f4241a7126b05b708f40392b26ca8088f6ea"
PRICE_SCI_PLAN = {"path": str(EVIDENCE / "M5_PRICE_FACT_FULL_DAY_SCI_20261211_001_PLAN.json"),
    "sha256": "b4a8b50025744102f055b41c2a3095ad59b3499566e71e6e911d67824fd2a123"}
PRICE_CHECKPOINTS = (
    ("CURSOR000256", 256, "fd74ca7b97dc9227d63d715afcc7c35fc00102c3b2560611dfa0f775e19047de", "6ce74996a7687aa417d5384a0eeabc764cdba56aac5db6547b50dfb35ff1f2db"),
    ("CURSOR002048", 2048, "13cb4da86686a1e84d8aa4db2f48af694e925e7947885e528fad7414bb8b1a4a", "164e41a1b0b1eee80835ed39e248edb6ae8a3f74465e1524085ad25f27086cff"),
    ("FINAL003694", 3694, "3f06f03354af6603737cd67b365ab0b1a3047f1f9a98c4cc215c209db178ec7a", "e6fa09f91557225235f80a7a90a3d62055db5361431b6660f57a5bbd1f930d3a"),
)
PRICE_BATCHES = (0, 923, 1846, 2769, 3692)
PRICE_TRAIN_ROWS = 354550
PRICE_GLOBAL_M = 743949693
PRICE_COMPONENTS = ("total", "price", "auxiliary")


def price_panels():
    return [{"canonical_batch": b, "start": b*96, "stop": (b+1)*96} for b in PRICE_BATCHES]


def price_limits():
    return {**dict.fromkeys(ZERO_WORK, 0), "model_constructions": 1,
        "model_restores": 3, "checkpoint_loads": 3, "NN_forwards": 15,
        "provider_packet_gathers": 15, "forward_rows": 1440, "autograd_grad_calls": 45,
        "context_loads": 1, "feature_archive_decodes": 1, "feature_arrays_decoded": 27,
        "target_archive_decodes": 1, "target_arrays_decoded": 19,
        "direction_path_target_archive_decodes": 1, "direction_path_target_arrays_decoded": 22,
        "price_fact_target_archive_decodes": 1, "price_fact_target_arrays_decoded": 5,
        "parameter_delta_calls": 3, "panel_price_score_calls": 15,
        "initial_prediction_archive_decodes": 0, "factory_reference_constructions": 1}


def is_price_plan(plan):
    return type(plan) is dict and plan.get("name") == PRICE_NAME


def require_price_plan(plan):
    """Metadata only; exact finite TRAIN diagnostic, no optional extra work."""
    _need(is_price_plan(plan) and plan.get("schema_version") == PRICE_SCHEMA
        and plan.get("kind") == KIND and plan.get("model_function") == PRICE_MODEL_FUNCTION
        and plan.get("profile") == PROFILE and plan.get("role") == ROLE
        and plan.get("stage") == PRICE_NAME.lower()
        and plan.get("output_root") == str(EVIDENCE / PRICE_NAME)
        and type(plan.get("max_invocations")) is int and plan["max_invocations"] == 1,
        "PRICE_EXACT_IDENTITY")
    _need(previous._exact(plan.get("execution"), execution_profile())
        and type(plan.get("limits")) is dict and plan["limits"] == price_limits()
        and all(type(v) is int for v in plan["limits"].values()), "PRICE_EXACT_WORK_RESOURCES")
    _need(all(plan.get(k) is False for k in ("training_authorized", "scientific_fit_authorized",
        "bounded_optimizer_updates_authorized", "M1_used", "GC_used", "TEST_authorized",
        "TEST_read_allowed", "Entry_Exit_broker_orders_spending_promotion_authority")), "PRICE_ZERO_AUTHORITY")
    meta = plan.get("metadata")
    _need(type(meta) is dict and meta.get("panels") == price_panels()
        and all(type(p[k]) is int for p in meta["panels"] for k in ("canonical_batch", "start", "stop"))
        and meta.get("checkpoint_labels") == [c[0] for c in PRICE_CHECKPOINTS]
        and meta.get("TRAIN_rows") == PRICE_TRAIN_ROWS and type(meta["TRAIN_rows"]) is int
        and meta.get("frozen_TRAIN_M") == PRICE_GLOBAL_M and type(meta["frozen_TRAIN_M"]) is int
        and meta.get("components") == list(PRICE_COMPONENTS)
        and meta.get("factory_reference_is_new_NN_INITIAL") is False,
        "PRICE_PREBOUND_PANELS_AND_CHECKPOINTS")
    _need(plan.get("inputs", {}).get("parent_scientific_plan") == PRICE_SCI_PLAN,
        "PRICE_ORIGINAL_SCI_PLAN")
    return plan


def require_price_execution(plan_path, plan_sha256, *, bound_metadata, environ=None,
        argv=None, executable=None, cwd=None, trainer_check=None, power_check=None):
    """Same canonical guards, separate exact7250 scope; never training admission."""
    import hashlib
    path = Path(plan_path)
    _need(path == EVIDENCE / (PRICE_NAME + "_PLAN.json") and path.is_file()
        and not path.is_symlink() and path.resolve() == path, "PRICE_PLAN_PATH")
    raw = path.read_bytes()
    _need(type(plan_sha256) is str and re.fullmatch("[0-9a-f]{64}", plan_sha256)
        and hashlib.sha256(raw).hexdigest() == plan_sha256, "PRICE_PLAN_SHA")
    plan = json.loads(raw, object_pairs_hook=previous._json_object,
        parse_constant=lambda x: (_ for _ in ()).throw(RuntimeError("PRICE_NONFINITE_JSON")))
    require_price_plan(plan)
    actual_argv = sys.argv if argv is None else argv
    preflight = actual_argv[-1:] == ["--preflight"]
    args = ["--plan-json", str(path), "--plan-sha256", plan_sha256] + (["--preflight"] if preflight else [])
    _need((Path.cwd() if cwd is None else Path(cwd)) == REPO
        and Path(sys.executable if executable is None else executable).absolute() == REPO / ".venv/bin/python"
        and type(actual_argv) is list and len(actual_argv) == len(args)+1
        and Path(actual_argv[0]).resolve() == REPO / WORKER and actual_argv[1:] == args, "PRICE_CLI")
    b = bound_metadata
    _need(type(b) is dict and b.get("plan") == {"path": str(path), "sha256": plan_sha256}
        and previous._exact(b.get("plan_value"), plan) and b.get("preflight") is preflight
        and b.get("output_root") == plan["output_root"] and type(b.get("payload_guard")) is dict
        and type(b.get("policy")) is dict, "PRICE_INSPECTED_METADATA")
    expected = environment_binding(path, plan_sha256)
    env = os.environ if environ is None else environ
    _need(all(env.get(k) == v for k, v in expected.items())
        and all(not k.startswith(PREFIX) or k in expected for k in env)
        and all(v in ("", "false") for k, v in env.items()
            if k.startswith("GX1_NATIVE_") and not k.startswith(PREFIX)), "PRICE_ENVIRONMENT")
    planned, live = plan["metadata"].get("runtime"), b.get("live_runtime")
    _need(type(planned) is dict and type(live) is dict and set(planned) == set(live)
        and all(previous._exact(live[k], v) for k, v in planned.items() if k != "observed_utc"), "PRICE_RUNTIME")
    resource = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    _need(type(resource) is dict and type(power) is dict
        and power.get("exact_power_verified_before_NN") is True
        and type(power.get("target_power_limit_w")) is int and power["target_power_limit_w"] == 200,
        "PRICE_ACTUAL_START_POWER")
    return {**resource, "metadata_verified": True, "plan": b["plan"], "role": ROLE,
        "execution": execution_profile(), "preflight": preflight, "power_proof": power,
        "actual_start_verified_before_NN": True, "requires_actual_start_guard_before_NN": True,
        "training_authority_granted": False, "optimizer_authority_granted": False,
        "scientific_fit_authority_granted": False, "main_fit_authority_granted": False,
        "forward_limit": 15, "forward_row_limit": 1440, "autograd_grad_call_limit": 45,
        "optimizer_update_limit": 0}
