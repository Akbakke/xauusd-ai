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
