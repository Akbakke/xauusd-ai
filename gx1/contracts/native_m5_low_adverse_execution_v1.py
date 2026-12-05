"""Exact one-candidate M5 GPU route; worker owns data/policy/source admission.

No model imports, data decoding, optimizer construction or runtime guard replacement.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

from gx1.contracts import gx1_capped_execution_v1 as guards

SCHEMA = "gx1_native_m5_low_adverse_study_v1_plan"
MODEL_FUNCTION = "native_m5_low_adverse_mean"
PROFILE = "native_m5_low_adverse_cuda_v1"
PREFIX = "GX1_NATIVE_M5_LOW_ADVERSE"
REPO = Path("/home/andre2/src/GX1_CURRENT")
EVIDENCE = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")
MODULE = "gx1.audit.native_m5_low_adverse_study_v1"
WORKER = "gx1/audit/native_m5_low_adverse_study_v1.py"
SHELL_BEFORE_SHA256 = "f1a01a6bd7c43a6576546f381132596b138d6b169f309cc0fd58816f94afd17c"
ROLES = ("initial", "warm", "cold", "scientific")


def _need(ok, reason):
    if not ok:
        raise RuntimeError("[GX1_M5_LOW_ADVERSE_" + reason + "]")


def _exact(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return set(actual) == set(expected) and all(_exact(actual[k], v) for k, v in expected.items())
    if type(expected) is list:
        return len(actual) == len(expected) and all(_exact(a, b) for a, b in zip(actual, expected))
    return actual == expected


def execution_profile(role):
    """Fixed safety ceilings; these are neither authority nor timing estimates."""
    _need(type(role) is str and role in ROLES, "ROLE")
    outer, inner = (9000, 8970) if role == "scientific" else (900, 870)
    return {**guards.full_direction_cuda_probe_execution(),
            "outer_seconds": outer, "internal_seconds": inner}


def required_limits(role):
    """Exact native work, with head-only work counted separately."""
    _need(type(role) is str and role in ROLES, "ROLE")
    forwards, rows, updates = {
        "initial": (736, 70579, 0), "warm": (3, 211, 2),
        "cold": (1, 19, 1), "scientific": (2301, 353197, 1472),
    }[role]
    return {
        "model_constructions": 1, "NN_forwards": forwards,
        "provider_packet_gathers": forwards, "forward_rows": rows,
        "optimizer_constructions": int(role != "initial"),
        "optimizer_updates": updates, "backward_calls": updates + int(role == "warm"),
        "loss_only_forward_calls": int(role == "warm"),
        "loss_only_autograd_grad_calls": 3 * int(role == "warm"),
        "loss_only_probe_rows": 6 * int(role == "warm"),
        "normalization_fits": 0, "raw_feature_materializations": 0,
        "target_statistics_fits": 0, "SCORE_rows": 70881 * int(role == "scientific"),
        "TEST_rows": 0, "model_fits": int(role == "scientific"),
        "prior_fits": 0, "calibration_fits": 0, "additional_model_fits": 0,
        "HPO_trials": 0, "M1_rows": 0, "GC_rows": 0,
    }


def environment_binding(path, sha256, role):
    """Protected values shared by the launcher and its exact runtime gate."""
    budget = execution_profile(role)
    expected = {
        PREFIX: "true", PREFIX + "_ROLE": role,
        PREFIX + "_PLAN_JSON": str(path), PREFIX + "_PLAN_SHA256": sha256,
        "GX1_CAPPED_CLASS": "trainer", "GX1_CUDA_PRODUCER_GUARD": "false",
        "GX1_TRAINER_DEVICE": "cuda", "GX1_TRAINER_EXECUTION_MODE": "canonical",
        "GX1_CAPPED_MEMORY_BYTES": str(20 * 1024**3),
        "GX1_CAPPED_SWAP_BYTES": str(512 * 1024**2), "GX1_CAPPED_TASKS_MAX": "128",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "", "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    fields = {
        "MAX_WALL_SECONDS": budget["outer_seconds"],
        "MODEL_MAX_WALL_SECONDS": budget["internal_seconds"],
        "ATTENDED_STAGE_REQUIRED": "false", "GPU_INDEX": 0,
        "GPU_MAX_POWER_LIMIT_W": 250, "GPU_MAX_POWER_DRAW_W": 250,
        "GPU_MAX_CORE_TEMP_C": 75, "GPU_MAX_MEMORY_TEMP_C": 80,
        "GPU_MAX_MEMORY_USED_MIB": 12288, "GPU_MONITOR_INTERVAL_SECONDS": 1,
        "CPU_MAX_TEMP_C": 80, "CPU_MAX_PACKAGE_POWER_W": 125,
        "HOST_MIN_AVAILABLE_MEMORY_BYTES": 8589934592,
        "HOST_MIN_COMMIT_HEADROOM_BYTES": 8589934592,
    }
    expected.update({"GX1_TRAINER_" + k: str(v) for k, v in fields.items()})
    return expected


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def require_execution(plan_path, plan_sha256, role, *, bound_metadata,
                      environ=None, argv=None, executable=None, cwd=None,
                      trainer_check=None, power_check=None):
    """Bind an already inspected plan before the unchanged actual-start guards.

    The worker must call its source/data/policy/physical-backup inspector first.
    Optional dependencies support synthetic tests; production uses defaults.
    """
    execution = execution_profile(role)
    _need(type(plan_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is not None, "SHA")
    path = Path(plan_path)
    name = path.name.removesuffix("_PLAN.json")
    label = "SCI" if role == "scientific" else role.upper()
    _need(re.fullmatch("M5_LOW_ADVERSE_" + label + r"_[0-9]{8}_(?!000)[0-9]{3}", name) is not None
          and path == EVIDENCE / (name + "_PLAN.json"), "PLAN_PATH")
    actual_argv = sys.argv if argv is None else argv
    preflight = actual_argv[-1:] == ["--preflight"]
    args = ["--plan-json", str(path), "--plan-sha256", plan_sha256] + (["--preflight"] if preflight else [])
    actual_cwd = Path.cwd() if cwd is None else Path(cwd)
    actual_python = sys.executable if executable is None else executable
    _need(actual_cwd == REPO and Path(actual_python).absolute() == REPO / ".venv/bin/python"
          and len(actual_argv) == len(args) + 1
          and Path(actual_argv[0]).resolve() == REPO / WORKER
          and actual_argv[1:] == args, "CLI")
    _need(path.is_file() and not path.is_symlink() and path.resolve() == path, "CANONICAL_PLAN")
    raw = path.read_bytes()
    _need(hashlib.sha256(raw).hexdigest() == plan_sha256, "PLAN_SHA")
    plan = json.loads(raw, object_pairs_hook=_json_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(RuntimeError("[GX1_M5_LOW_ADVERSE_JSON_CONSTANT]")))
    _need(type(plan) is dict, "PLAN_OBJECT")
    output = str(EVIDENCE / name)
    _need(type(bound_metadata) is dict
          and bound_metadata.get("plan") == {"path": str(path), "sha256": plan_sha256}
          and _exact(bound_metadata.get("plan_value"), plan)
          and bound_metadata.get("output_root") == output
          and bound_metadata.get("preflight") is preflight
          and type(bound_metadata.get("policy")) is dict
          and type(bound_metadata.get("payload_guard")) is dict, "INSPECTED_METADATA")
    _need(plan.get("schema_version") == SCHEMA and plan.get("kind") == "native_m5_low_adverse_mean"
          and plan.get("model_function") == MODEL_FUNCTION and plan.get("profile") == PROFILE
          and plan.get("role") == role and plan.get("name") == name and plan.get("stage") == name.lower()
          and plan.get("output_root") == output and _exact(plan.get("execution"), execution)
          and type(plan.get("max_invocations")) is int and plan["max_invocations"] == 1
          and plan.get("training_authorized") is (role != "initial")
          and all(plan.get(k) is False for k in ("M1_used", "GC_used", "TEST_read_allowed",
                    "Entry_Exit_broker_orders_spending_promotion_authority")), "PLAN")
    limits = plan.get("limits")
    required = required_limits(role)
    _need(type(limits) is dict and all(type(v) is int and v >= 0 for v in limits.values())
          and all(type(limits.get(k)) is int and limits[k] == v for k, v in required.items()), "LIMITS")
    env = os.environ if environ is None else environ
    expected = environment_binding(path, plan_sha256, role)
    _need(all(not k.startswith(PREFIX) or k in expected for k in env), "UNKNOWN_ENV")
    _need(all(v in ("", "false") for k, v in env.items()
              if k.startswith("GX1_NATIVE_") and not k.startswith(PREFIX)), "MIXED_ROUTE")
    _need(all(env.get(k) == v for k, v in expected.items()), "ENV")
    metadata = plan.get("metadata")
    _need(type(metadata) is dict and type(metadata.get("runtime")) is dict
          and type(bound_metadata.get("live_runtime")) is dict
          and set(bound_metadata["live_runtime"]) == set(metadata["runtime"])
          and all(_exact(bound_metadata["live_runtime"][k], v) for k, v in metadata["runtime"].items()
                  if k != "observed_utc"), "RUNTIME_BINDING")
    resource_proof = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(bound_metadata)
    _need(type(power) is dict and power.get("exact_power_verified_before_NN") is True
          and type(power.get("target_power_limit_w")) is int and power["target_power_limit_w"] == 200, "ACTUAL_START_POWER")
    return {**resource_proof, "plan": bound_metadata["plan"], "output_root": output,
            "role": role, "preflight": preflight, "execution": execution,
            "bound_metadata": bound_metadata, "power_proof": power,
            "actual_start_verified_before_NN": True,
            "training_authority_granted": role != "initial" and not preflight,
            "optimizer_authority_granted": role != "initial" and not preflight,
            "scientific_fit_authority_granted": role == "scientific" and not preflight,
            "main_fit_authority_granted": False,
            "evaluation_authority_granted": not preflight,
            "forward_limit": required["NN_forwards"], "forward_row_limit": required["forward_rows"],
            "optimizer_update_limit": required["optimizer_updates"]}


# Exact five launcher insertions are installed below and stripped only by value.
SHELL_INSERTIONS = (('# BEGIN GX1 FULL DIRECTION CUDA SCIENTIFIC STATE 20261203\n', '# BEGIN GX1 M5 LOW ADVERSE STATE 20261205\nNATIVE_M5_LOW_ADVERSE=false\nNATIVE_M5_LOW_ADVERSE_ROLE=\nNATIVE_M5_LOW_ADVERSE_PLAN_JSON=\nNATIVE_M5_LOW_ADVERSE_PLAN_SHA256=\n# Fresh outer invocations cannot inherit candidate authority from ambient env.\nif [[ -z "${GX1_CAPPED_CLASS:-}${GX1_CAPPED_MEMORY_BYTES:-}${GX1_CAPPED_SWAP_BYTES:-}${GX1_CAPPED_TASKS_MAX:-}" ]]; then\n  for m5_low_adverse_env in "${!GX1_NATIVE_M5_LOW_ADVERSE@}"; do\n    [[ -z "$m5_low_adverse_env" ]] && continue\n    [[ "$m5_low_adverse_env" == GX1_NATIVE_M5_LOW_ADVERSE && "${!m5_low_adverse_env}" == false \\\n      || -z "${!m5_low_adverse_env}" ]] || {\n      echo \'FATAL: ambient M5 low-adverse mode is forbidden\' >&2; exit 75;\n    }\n  done\nfi\n# END GX1 M5 LOW ADVERSE STATE 20261205\n'), ('# BEGIN GX1 FULL DIRECTION CUDA SCIENTIFIC ROUTE 20261203\n', '# BEGIN GX1 M5 LOW ADVERSE ROUTE 20261205\nmatches_bound_m5_low_adverse() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_m5_low_adverse_study_v1 \\\n    && "$4" == --plan-json && "$6" == --plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local name="${5##*/}"\n  name="${name%_PLAN.json}"\n  [[ "$name" =~ ^M5_LOW_ADVERSE_(INITIAL|WARM|COLD|SCI)_[0-9]{8}_[0-9]{3}$ && "$name" != *_000 \\\n    && "$5" == "/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/${name}_PLAN.json" \\\n    && -f "$5" && ! -L "$5" && "$(readlink -f "$5")" == "$5" \\\n    && "$(/usr/bin/sha256sum "$5" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_m5_low_adverse() {\n  matches_bound_m5_low_adverse "$@" || { echo \'FATAL: exact M5 low-adverse CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: M5 low-adverse requires unchanged canonical trainer resources\' >&2; exit 75;\n  }\n  local output="${5%_PLAN.json}" role="${5##*/}"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" && ! -L "${output%/*}" \\\n    && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: M5 low-adverse output must be fresh and canonical\' >&2; exit 75;\n  }\n  role="${role#M5_LOW_ADVERSE_}"; role="${role%%_*}"\n  case "$role" in\n    SCI) role=scientific; TRAINER_MAX_WALL_SECONDS=9000; TRAINER_MODEL_MAX_WALL_SECONDS=8970 ;;\n    INITIAL|WARM|COLD) role="${role,,}"; TRAINER_MAX_WALL_SECONDS=900; TRAINER_MODEL_MAX_WALL_SECONDS=870 ;;\n    *) echo \'FATAL: unqualified M5 low-adverse role\' >&2; exit 75 ;;\n  esac\n  NATIVE_M5_LOW_ADVERSE=true\n  NATIVE_M5_LOW_ADVERSE_ROLE="$role"\n  NATIVE_M5_LOW_ADVERSE_PLAN_JSON="$5"\n  NATIVE_M5_LOW_ADVERSE_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 M5 LOW ADVERSE ROUTE 20261205\n\n'), ('# BEGIN GX1 FULL DIRECTION CUDA SCIENTIFIC DISPATCH 20261203\n', '# BEGIN GX1 M5 LOW ADVERSE DISPATCH 20261205\n  local m5_low_adverse_arg\n  for m5_low_adverse_arg in "$@"; do\n    case "$m5_low_adverse_arg" in\n      gx1.audit.native_m5_low_adverse_study_v1|*/gx1/audit/native_m5_low_adverse_study_v1.py|gx1/audit/native_m5_low_adverse_study_v1.py)\n        if [[ "$JOB_CLASS" == trainer || "${5##*/}" =~ ^M5_LOW_ADVERSE_(INITIAL|WARM|COLD|SCI)_ ]]; then\n          configure_m5_low_adverse "$@"; return\n        fi ;;\n    esac\n  done\n# END GX1 M5 LOW ADVERSE DISPATCH 20261205\n'), ('# BEGIN GX1 FULL DIRECTION CUDA SCIENTIFIC NESTED 20261203\n', '# BEGIN GX1 M5 LOW ADVERSE NESTED 20261205\n  [[ "${GX1_NATIVE_M5_LOW_ADVERSE:-false}" == "$NATIVE_M5_LOW_ADVERSE" ]] || {\n    echo \'FATAL: nested M5 low-adverse mode differs from protected parent\' >&2; exit 75;\n  }\n  if [[ "$NATIVE_M5_LOW_ADVERSE" == true ]]; then\n    [[ "${GX1_NATIVE_M5_LOW_ADVERSE_ROLE:-}" == "$NATIVE_M5_LOW_ADVERSE_ROLE" \\\n      && "${GX1_NATIVE_M5_LOW_ADVERSE_PLAN_JSON:-}" == "$NATIVE_M5_LOW_ADVERSE_PLAN_JSON" \\\n      && "${GX1_NATIVE_M5_LOW_ADVERSE_PLAN_SHA256:-}" == "$NATIVE_M5_LOW_ADVERSE_PLAN_SHA256" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == "$TRAINER_MAX_WALL_SECONDS" \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == "$TRAINER_MODEL_MAX_WALL_SECONDS" ]] || {\n      echo \'FATAL: nested M5 low-adverse binding differs from protected parent\' >&2; exit 75;\n    }\n  else\n    [[ -z "${GX1_NATIVE_M5_LOW_ADVERSE_ROLE:-}${GX1_NATIVE_M5_LOW_ADVERSE_PLAN_JSON:-}${GX1_NATIVE_M5_LOW_ADVERSE_PLAN_SHA256:-}" ]] || {\n      echo \'FATAL: inactive M5 low-adverse route has ambient plan fields\' >&2; exit 75;\n    }\n  fi\n# END GX1 M5 LOW ADVERSE NESTED 20261205\n'), ('  --setenv=GX1_NATIVE_FULL_DIRECTION_CUDA_SCIENTIFIC="$NATIVE_FULL_DIRECTION_CUDA_SCIENTIFIC" \\\n', '  --setenv=GX1_NATIVE_M5_LOW_ADVERSE="$NATIVE_M5_LOW_ADVERSE" \\\n  --setenv=GX1_NATIVE_M5_LOW_ADVERSE_ROLE="$NATIVE_M5_LOW_ADVERSE_ROLE" \\\n  --setenv=GX1_NATIVE_M5_LOW_ADVERSE_PLAN_JSON="$NATIVE_M5_LOW_ADVERSE_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_M5_LOW_ADVERSE_PLAN_SHA256="$NATIVE_M5_LOW_ADVERSE_PLAN_SHA256" \\\n'))

def source_projection(source):
    """Peel exactly the five new blocks and prove legacy launcher bytes."""
    _need(type(source) is str, "SOURCE_TYPE")
    restored = source
    for anchor, fragment in SHELL_INSERTIONS:
        _need(restored.count(fragment + anchor) == 1, "SOURCE_INSERTION")
        restored = restored.replace(fragment + anchor, anchor, 1)
    _need(hashlib.sha256(restored.encode()).hexdigest() == SHELL_BEFORE_SHA256, "SOURCE_BEFORE_SHA")
    return restored
