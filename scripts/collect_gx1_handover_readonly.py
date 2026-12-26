#!/usr/bin/env python3
"""Read CURRENT source and its sole current policy. Never run training."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
MAX_EVIDENCE_BYTES = 64 * 1024 * 1024

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path_text: str, *, label: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    if any(part.upper() == "TEST" for part in path.parts):
        raise ValueError(f"{label} must not access a TEST path")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be an existing non-symlink regular file")
    if path.stat().st_size > MAX_EVIDENCE_BYTES:
        raise ValueError(f"{label} exceeds {MAX_EVIDENCE_BYTES} bytes; bind its manifest")
    resolved = path.resolve(strict=True)
    if resolved != path:
        raise ValueError(f"{label} must use its canonical path; symlink parents are forbidden")
    return resolved


def _repo(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError("repo must be an absolute non-symlink directory")
    if any(part.upper() == "TEST" for part in path.parts):
        raise ValueError("repo must not be below TEST")
    resolved = path.resolve(strict=True)
    if resolved != path:
        raise ValueError("repo must use its canonical path; symlink parents are forbidden")
    return resolved


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    )
    return completed.stdout.rstrip("\n")


# Ignored bytes are invisible to the worktree fingerprint (GX1_RULES.md
# rule 24), so a heavy route may bind its source only
# when every ignored path is a reviewed local runtime exclusion or a
# regenerable cache. The launch state owns the exclusion list; this pins it.
LAUNCH_STATE_NAME = "PROJECT_STATE_xau_direction_launch.json"
REVIEWED_LOCAL_RUNTIME_EXCLUSIONS_SCHEMA = "gx1_reviewed_local_runtime_exclusions_v1"
REVIEWED_LOCAL_RUNTIME_EXCLUSION_PATHS = frozenset({".claude/worktrees/", ".env", ".venv/"})
REVIEWED_REGENERABLE_CACHE_PATHS = frozenset({".pytest_cache/", ".ruff_cache/"})
# The rebuild chain, the trainer wrapper and the edge control gate on these lines.
SOURCE_IDENTITY_KEYS = (
    "head_commit", "worktree_fingerprint", "changed_path_count", "ignored_path_count",
    "prunable_worktree_count", "reviewed_ignored_path_count",
    "unexpected_ignored_path_count", "source_identity_gate",
)


def _git_bytes(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
    ).stdout


def _reviewed_local_runtime_exclusions(repo: Path, worktree_porcelain: str) -> frozenset[str]:
    state = json.loads(_regular_file(str(repo / LAUNCH_STATE_NAME), label="launch_state").read_text())
    reviewed = state.get("reviewed_local_runtime_exclusions")
    if (
        not isinstance(reviewed, dict)
        or set(reviewed) != {"schema_version", "paths"}
        or reviewed["schema_version"] != REVIEWED_LOCAL_RUNTIME_EXCLUSIONS_SCHEMA
        or not isinstance(reviewed["paths"], list)
        or not all(isinstance(path, str) for path in reviewed["paths"])
        or len(reviewed["paths"]) != len(REVIEWED_LOCAL_RUNTIME_EXCLUSION_PATHS)
        or set(reviewed["paths"]) != REVIEWED_LOCAL_RUNTIME_EXCLUSION_PATHS
    ):
        raise ValueError("reviewed local runtime exclusions are invalid")
    environment_file = repo / ".env"
    if environment_file.is_symlink() or (
        environment_file.exists()
        and (
            not environment_file.is_file()
            or os.stat(environment_file, follow_symlinks=False).st_mode & 0o077
        )
    ):
        raise ValueError("reviewed local .env exclusion is unsafe")
    venv = repo / ".venv"
    if venv.is_symlink() or (
        venv.exists()
        and (
            not venv.is_dir()
            or (venv / "pyvenv.cfg").is_symlink()
            or not (venv / "pyvenv.cfg").is_file()
        )
    ):
        raise ValueError("reviewed local virtual environment exclusion is invalid")
    worktree_root = repo / ".claude" / "worktrees"
    registered = {
        Path(line.removeprefix("worktree ")).resolve()
        for line in worktree_porcelain.splitlines()
        if line.startswith("worktree ")
    }
    if worktree_root.is_symlink() or (
        worktree_root.exists()
        and (
            not worktree_root.is_dir()
            or not any(
                str(path).startswith(str(worktree_root.resolve()) + os.sep)
                for path in registered
            )
        )
    ):
        raise ValueError("reviewed local Claude worktree exclusion is invalid")
    return frozenset(reviewed["paths"])


def source_identity(repo: Path) -> dict[str, object]:
    """Bind HEAD, the tracked diff and untracked bytes; classify ignored content."""
    head = _git_bytes(repo, "rev-parse", "--verify", "HEAD")
    worktree = hashlib.sha256()
    for label, payload in (
        (b"head", head),
        (b"tracked-diff", _git_bytes(repo, "diff", "--binary", "--no-ext-diff", "HEAD", "--")),
    ):
        worktree.update(len(label).to_bytes(4, "big"))
        worktree.update(label)
        worktree.update(len(payload).to_bytes(8, "big"))
        worktree.update(payload)
    untracked = _git_bytes(repo, "ls-files", "--others", "--exclude-standard", "-z")
    for raw in filter(None, untracked.split(b"\0")):
        path = repo / os.fsdecode(raw)
        if path.is_symlink():
            kind, payload = b"symlink", os.readlink(path).encode("utf-8", errors="surrogateescape")
        elif path.is_file():
            kind, payload = b"file", path.read_bytes()
        else:
            raise ValueError(f"unsupported untracked entry: {path}")
        for value in (raw, kind, payload):
            worktree.update(len(value).to_bytes(8, "big"))
            worktree.update(value)
    status = _git_bytes(repo, "status", "--porcelain=v1", "-z")
    changed = len(tuple(filter(None, status.split(b"\0"))))
    ignored_status = _git_bytes(repo, "status", "--ignored", "--porcelain=v1", "-z")
    ignored_paths = tuple(
        os.fsdecode(entry[3:])
        for entry in filter(None, ignored_status.split(b"\0"))
        if entry.startswith(b"!! ")
    )
    worktree_porcelain = _git_bytes(repo, "worktree", "list", "--porcelain").decode("utf-8")
    prunable = sum(1 for line in worktree_porcelain.splitlines() if line.startswith("prunable"))
    exclusions = _reviewed_local_runtime_exclusions(repo, worktree_porcelain)

    def reviewed(path: str) -> bool:
        return (
            path in exclusions
            or path in REVIEWED_REGENERABLE_CACHE_PATHS
            or path.endswith("/__pycache__/")
        )

    unexpected = sorted(path for path in ignored_paths if not reviewed(path))
    if prunable:
        gate = "BLOCK_PRUNABLE_WORKTREE_REGISTRATION"
    elif changed:
        gate = "BLOCK_DIRTY_WORKTREE"
    elif unexpected:
        gate = "BLOCK_UNEXPECTED_IGNORED_CONTENT"
    else:
        gate = "READY_CLEAN_WORKTREE__REVIEWED_LOCAL_EXCLUSIONS"
    return {
        "head_commit": head.decode("utf-8").strip(),
        "worktree_fingerprint": worktree.hexdigest(),
        "changed_path_count": changed,
        "ignored_path_count": len(ignored_paths),
        "prunable_worktree_count": prunable,
        "reviewed_ignored_path_count": len(ignored_paths) - len(unexpected),
        "unexpected_ignored_path_count": len(unexpected),
        "source_identity_gate": gate,
        "unexpected_ignored_paths": unexpected,
    }


def next_run_readiness(
    repo: Path, *, native_window_policy: Path | None = None,
    native_window_policy_file_sha256: str | None = None,
) -> dict:
    """Report readiness; a calibration exception requires its exact native window."""
    if (native_window_policy is None) != (native_window_policy_file_sha256 is None):
        raise ValueError("NEXT_RUN_NATIVE_WINDOW_BINDING_PAIR_REQUIRED")
    if native_window_policy is not None:
        import sys
        source_root = str(Path(__file__).resolve().parents[1])
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from gx1.contracts.local_random_access_campaign_v2 import read_bound_json
        from gx1.contracts.entry_native_direction_research_campaign_v1 import (
            WINDOW_SCHEMA, require_native_direction_research_readiness,
        )
        window_path = _regular_file(str(native_window_policy), label="native_window_policy")
        window = read_bound_json(window_path, native_window_policy_file_sha256)
        from gx1.contracts.entry_native_direction_prefix_fit_campaign_v1 import (
            WINDOW_SCHEMA as PREFIX_FIT_WINDOW_SCHEMA, require_native_direction_prefix_fit_readiness,
        )
        from gx1.contracts.entry_native_direction_checkpoint_diagnostic_v1 import (
            WINDOW_SCHEMA as CHECKPOINT_DIAGNOSTIC_WINDOW_SCHEMA, require_native_direction_checkpoint_diagnostic_readiness,
        )
        from gx1.contracts.entry_native_direction_frozen_extraction_v1 import (
            WINDOW_SCHEMA as FROZEN_EXTRACTION_WINDOW_SCHEMA, require_native_direction_frozen_extraction_readiness,
        )
        if isinstance(window, dict) and window.get("schema_version") == FROZEN_EXTRACTION_WINDOW_SCHEMA:
            return require_native_direction_frozen_extraction_readiness(
                repo, window_path=window_path,
                window_file_sha256=native_window_policy_file_sha256,
            )
        if isinstance(window, dict) and window.get("schema_version") == CHECKPOINT_DIAGNOSTIC_WINDOW_SCHEMA:
            return require_native_direction_checkpoint_diagnostic_readiness(
                repo, window_path=window_path,
                window_file_sha256=native_window_policy_file_sha256,
            )
        if isinstance(window, dict) and window.get("schema_version") == PREFIX_FIT_WINDOW_SCHEMA:
            return require_native_direction_prefix_fit_readiness(
                repo, window_path=window_path,
                window_file_sha256=native_window_policy_file_sha256,
            )
        if isinstance(window, dict) and window.get("schema_version") == WINDOW_SCHEMA:
            return require_native_direction_research_readiness(
                repo, window_path=window_path,
                window_file_sha256=native_window_policy_file_sha256,
            )
    path = _regular_file(str(repo / "NEXT_RUN_POLICY.json"), label="next_run_policy")
    policy = json.loads(path.read_text())
    expected = {"policy_batch_size": 256, "cpu_pipeline_workers": 8,
                "max_wall_seconds": 10800, "progress_interval_forwards": 64}
    work = policy.get("current_work", {})
    rebuild = work.get("native_gc_rebuild_20261017", {}) if isinstance(work, dict) else {}
    if isinstance(rebuild, dict) and "dynamic_m5_entry_implementation" in rebuild:
        # This only selects an observation profile, never a training exception.
        # Direct script execution must reach the same source-owned phase/profile.
        import sys
        source_root = str(Path(__file__).resolve().parents[1])
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from gx1.contracts.entry_model_native_training_objective_v1 import ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE
        from gx1.contracts.unified_exit_native_candidate_campaign_v1 import _dynamic_m5_compute_profile
        dynamic = rebuild["dynamic_m5_entry_implementation"]
        if not isinstance(dynamic, dict) or dynamic.get("training_phase") != ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE:
            raise ValueError("NEXT_RUN_PERFORMANCE_PROFILE_INVALID")
        try:
            expected = _dynamic_m5_compute_profile({"val_limits": policy.get("required_val_profile")})
        except RuntimeError as exc:
            raise ValueError("NEXT_RUN_PERFORMANCE_PROFILE_INVALID") from exc
    if (policy.get("schema_version") != "gx1_next_native_run_policy_v1"
            or policy.get("canonical_source_repo") != str(repo.resolve())
            or policy.get("canonical_branch") != "work/gx1-current"
            or policy.get("required_val_profile") != expected
            or policy.get("native_invocation_seconds") != 12000
            or policy.get("outer_guard_seconds") != 13800
            or policy.get("train_batch_size") != 16
            or policy.get("precision") != "float32" or policy.get("tf32_allowed") is not False
            or policy.get("training_module") != "gx1.scripts.run_unified_exit_native_candidate_window_v1"):
        raise ValueError("NEXT_RUN_PERFORMANCE_PROFILE_INVALID")
    if _git(repo, "branch", "--show-current") != policy["canonical_branch"]:
        raise ValueError("NEXT_RUN_CANONICAL_BRANCH_REQUIRED")
    head = _git(repo, "rev-parse", "HEAD")
    reasons = []
    if _git(repo, "status", "--porcelain=v1", "--untracked-files=all"):
        reasons.append("source_not_clean_committed")
    clock = policy["gpu_clock_launcher"]
    if _sha256(_regular_file(clock["path"], label="clock_launcher")) != clock["sha256"]:
        raise ValueError("NEXT_RUN_CLOCK_LAUNCHER_MISMATCH")
    native_scope = None
    if native_window_policy is not None:
        # These contract owners use only the standard library at import time.
        # Also support direct execution of this script, outside Python -m.
        import sys
        source_root = str(Path(__file__).resolve().parents[1])
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from gx1.contracts.local_random_access_campaign_v2 import file_verification_scope, read_bound_json
        from gx1.contracts.unified_exit_random_access_sampler_v1 import canonical_sha256 as native_sha256
        from gx1.contracts.unified_exit_native_candidate_campaign_v1 import (
            require_native_window_policy, require_native_run_scope,
        )
        with file_verification_scope():
            window_path = _regular_file(str(native_window_policy), label="native_window_policy")
            window = require_native_window_policy(read_bound_json(window_path, native_window_policy_file_sha256))
            recipe_path = _regular_file(window["recipe"]["path"], label="native_recipe")
            recipe = read_bound_json(recipe_path, window["recipe"]["sha256"])
            if (recipe.get("schema_version") != "gx1_unified_exit_random_access_full_train_recipe_v1"
                    or recipe.get("profile") != "candidate" or recipe.get("test_data_used") is not False
                    or recipe.get("source_repo") != str(repo.resolve()) or recipe.get("source_commit") != head
                    or recipe.get("recipe_sha256") != native_sha256({k: v for k, v in recipe.items() if k != "recipe_sha256"})):
                raise ValueError("NEXT_RUN_NATIVE_RECIPE_IDENTITY_INVALID")
            # The same owner enforces risk, bounded calibration and all full-run
            # evidence roles; do not duplicate its proof/profile interpretation.
            ceiling = require_native_run_scope(recipe, invocation_number=window["invocation_number"])
            native_scope = {"invocation_number": window["invocation_number"],
                            "optimizer_step_ceiling": ceiling,
                            "full_epoch_training_allowed": ceiling is None,
                            "window_policy_file_sha256": native_window_policy_file_sha256}
    else:
        # An unbound handover remains observation-only, including when the
        # policy has declared a bounded learning measurement permissible.
        reasons.append("native_window_binding_required")
        if policy.get("training_enabled") is not True:
            reasons.append("operator_stop_not_resolved")
        evidence = policy.get("required_evidence", {})
        for role in ("risk_objective", "checkpoint_transition", "learning_calibration",
                     "gpu_batch256_parity", "end_to_end_throughput", "resume_equivalence"):
            item = evidence.get(role)
            if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
                reasons.append(role + "_missing")
                continue
            proof_path = _regular_file(item["path"], label=role)
            if _sha256(proof_path) != item["sha256"]:
                raise ValueError("NEXT_RUN_EVIDENCE_HASH_MISMATCH: " + role)
            proof = json.loads(proof_path.read_text())
            if proof.get("decision") != "PASS" or proof.get("test_data_used") is not False:
                reasons.append(role + "_not_passed")
            if role != "risk_objective" and proof.get("native_val_profile") != expected:
                reasons.append(role + "_profile_mismatch")
    return {"decision": "READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES" if not reasons else "BLOCKED",
            "blocked_reasons": reasons, "canonical_source_repo": str(repo),
            "source_commit": head, "required_val_profile": expected,
            "native_invocation_seconds": 12000, "outer_guard_seconds": 13800,
            "policy_sha256": _sha256(path), "training_started": False,
            **({"native_window_scope": native_scope} if native_scope is not None else {})}


def prepared_five_year_observation(repo: Path, policy: dict) -> dict | None:
    """Observe the exact prepared M5 plan; this is never a launch gate."""
    if policy.get("current_work", {}).get("current_research_id") != "native_m5_five_year_preparation_goal_20261120":
        return None
    stage = "native_m5_ta_atr03_five_year_fit_20261120_001"
    gate = policy.get(stage, {})
    plan_ref = gate.get("plan")
    expected = repo / "configs/research/NATIVE_M5_TA_ATR03_FIVE_YEAR_FIT_20261120_001.json"
    if not isinstance(plan_ref, dict) or set(plan_ref) != {"path", "sha256"} or plan_ref["path"] != str(expected):
        raise ValueError("CURRENT_FIVE_YEAR_PLAN_BINDING_INVALID")
    path = _regular_file(plan_ref["path"], label="current_five_year_plan")
    if _sha256(path) != plan_ref["sha256"]:
        raise ValueError("CURRENT_FIVE_YEAR_PLAN_HASH_MISMATCH")
    plan = json.loads(path.read_text())
    if gate.get("status") != "PREPARED_NOT_ADMITTED":
        # Later states require their own exact runtime observation; never fall
        # back to legacy Entry readiness or infer a fresh preparation pass.
        return {"decision": "BLOCKED", "scope": stage,
                "blocked_reasons": ["active_five_year_scope_requires_runtime_observation"],
                "recorded_status": gate.get("status"), "run_authority": False}
    readiness_ref = gate.get("training_readiness")
    if not isinstance(readiness_ref, dict) or set(readiness_ref) != {"path", "sha256"}:
        raise ValueError("CURRENT_FIVE_YEAR_READINESS_BINDING_INVALID")
    readiness_path = _regular_file(readiness_ref["path"], label="current_five_year_readiness")
    if _sha256(readiness_path) != readiness_ref["sha256"]:
        raise ValueError("CURRENT_FIVE_YEAR_READINESS_HASH_MISMATCH")
    readiness = json.loads(readiness_path.read_text())
    output_root = Path(plan["output_root"])
    if (plan.get("stage") != stage or plan.get("mode") != "ta_five_year_main"
            or gate.get("output_root") != str(output_root)
            or output_root.exists() or output_root.is_symlink()
            or gate.get("max_invocations") != 1
            or any(gate.get(key) != 0 for key in ("claimed_invocations", "completed_invocations", "remaining_invocations"))
            or any(gate.get(key) is not False for key in ("execution_authorized", "training_authorized", "test_authorized", "relaunch_allowed", "main_training_started"))
            or any(policy.get(key) is not False for key in ("training_enabled", "native_training_enabled", "full_epoch_training_allowed", "full_val_allowed"))
            or gate.get("ready_for_later_one_use_admission") is not True
            or readiness.get("schema_version") != "gx1_five_year_training_readiness_v1"
            or readiness.get("status") != "READY_NOT_ADMITTED_NOT_STARTED"
            or readiness.get("main_plan") != plan_ref
            or readiness.get("main_limits") != plan.get("limits")
            or readiness.get("current_training_flags_closed") is not True
            or readiness.get("main_output_root_absent") is not True
            or readiness.get("test_data_used") is not False):
        raise ValueError("CURRENT_FIVE_YEAR_PREPARED_STATE_MISMATCH")
    return {"decision": "PREPARED_NOT_ADMITTED", "scope": stage,
            "blocked_reasons": ["current_plan_not_admitted"], "plan": plan_ref,
            "training_readiness": readiness_ref, "training_started": False,
            "run_authority": False,
            "admission_requires_fresh_source_and_hardware_checks": True}


def _current_processes(source: Path) -> list[dict[str, str]]:
    """Observe CURRENT Python workloads, including external benchmark operators."""
    result = subprocess.run(
        ["ps", "-eo", "pid,ppid,etime,pcpu,rss,args"], check=True,
        capture_output=True, text=True, timeout=15,
    )
    found = []
    for line in result.stdout.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[0].isdigit() or int(fields[0]) == os.getpid():
            continue
        command = fields[5]
        program = command.split(maxsplit=1)[0]
        if program not in (str(source / ".venv/bin/python"),
                           ".venv/bin/python", "./.venv/bin/python"):
            continue
        # A process may exit between the ps snapshot and the cwd read.
        try:
            cwd = Path(os.readlink(f"/proc/{fields[0]}/cwd"))
        except FileNotFoundError:
            continue
        if cwd != source:
            continue
        found.append(dict(zip(("pid", "ppid", "elapsed", "cpu_percent", "rss_kib", "command"), fields)))
    return found


def qualification_observation(repo: Path, policy: dict) -> dict | None:
    """Validate the explicit 20-step record; never infer run authority."""
    key = "native_twenty_step_qualification_20261123_001"
    if key not in policy:
        return None
    review = policy[key]
    if not isinstance(review, dict) or type(review.get("qualification_complete")) is not bool:
        raise ValueError("QUALIFICATION_RECORD_REQUIRED")
    binding = review.get("requirements")
    if (not isinstance(binding, dict) or set(binding) != {"path", "sha256"}
            or binding["path"] != str(repo / "docs/NATIVE_QUALIFICATION_20_STEPS.json")):
        raise ValueError("QUALIFICATION_REQUIREMENTS_BINDING")
    path = _regular_file(binding["path"], label="qualification_requirements")
    if _sha256(path) != binding["sha256"]:
        raise ValueError("QUALIFICATION_REQUIREMENTS_SHA")
    definition = json.loads(path.read_text())
    required = [f"{i:02d}" for i in range(1, 21)]
    entries = definition.get("requirements")
    if (definition.get("schema_version") != "gx1_twenty_step_qualification_requirements_v1"
            or not isinstance(entries, list) or any(not isinstance(row, dict) for row in entries)
            or [row.get("id") for row in entries] != required
            or any(not row.get("title") or not row.get("acceptance") for row in entries)):
        raise ValueError("QUALIFICATION_EXACT_TWENTY_REQUIREMENTS")
    steps = review.get("steps")
    if not isinstance(steps, dict) or set(steps) != set(required):
        raise ValueError("QUALIFICATION_EXACT_TWENTY_STATES")
    allowed = ("NOT_REVIEWED", "REVIEWING", "PASS", "FAIL", "UNKNOWN")
    counts = {state: 0 for state in allowed}
    for ident in required:
        row = steps[ident]
        if (not isinstance(row, dict) or row.get("status") not in allowed
                or not isinstance(row.get("evidence"), list)):
            raise ValueError("QUALIFICATION_STEP_STATE_" + ident)
        counts[row["status"]] += 1
        if row["status"] == "PASS":
            if not row["evidence"]:
                raise ValueError("QUALIFICATION_PASS_EVIDENCE_REQUIRED_" + ident)
            for evidence in row["evidence"]:
                if (not isinstance(evidence, dict) or set(evidence) != {"path", "sha256"}
                        or not isinstance(evidence["path"], str)
                        or Path(evidence["path"]).suffix.lower() != ".json"):
                    raise ValueError("QUALIFICATION_METADATA_RECEIPT_REQUIRED_" + ident)
                receipt = _regular_file(evidence["path"], label="qualification_receipt")
                if _sha256(receipt) != evidence["sha256"]:
                    raise ValueError("QUALIFICATION_EVIDENCE_SHA_" + ident)
    open_steps = [ident for ident in required if steps[ident]["status"] != "PASS"]
    completion_claim = review.get("status") in ("COMPLETE", "QUALIFIED", "ALL_20_APPROVED")
    if (review["qualification_complete"] or completion_claim) and open_steps:
        raise ValueError("QUALIFICATION_FALSE_COMPLETION_WITH_OPEN_STEPS")
    return {"decision": "RECORDED_20_STEP_APPROVAL" if review["qualification_complete"] else "OPEN_QUALIFICATION_REQUIREMENTS",
            "requirements": binding, "counts": counts, "open_steps": open_steps,
            "qualification_complete": review["qualification_complete"], "run_authority": False,
            "evidence_scope": "Recorded metadata receipts are hash-checked; scientific claims require their scoped evidence. This observation admits no run."}


def completed_all_tf_replay_observation(policy: dict, binding: dict, terminal: dict) -> dict | None:
    """Observe the exact consumed cold replay using its bound RESULT witnesses."""
    stage = "native_provider_hlc_all_tf_cold_replay_20261124_001"
    if (Path(binding["path"]).parent.name != stage.upper() + "_cold"
            or Path(binding["path"]).name != "TERMINAL.json"):
        return None

    def read_bound(value, label):
        if (not isinstance(value, dict) or set(value) != {"path", "sha256"}
                or not isinstance(value["path"], str) or not isinstance(value["sha256"], str)):
            raise ValueError("ALL_TF_REPLAY_OBSERVATION_REFERENCE")
        path = _regular_file(value["path"], label=label)
        if _sha256(path) != value["sha256"]:
            raise ValueError("ALL_TF_REPLAY_OBSERVATION_SHA")
        return json.loads(path.read_text())

    review = policy.get("native_twenty_step_qualification_20261123_001", {})
    acceptance_ref = review.get("v2_all_TF_segmented_replay_acceptance")
    acceptance = read_bound(acceptance_ref, "all_tf_replay_acceptance")
    cold = acceptance.get("lanes", {}).get("cold", {})
    gate = policy.get(stage, {})
    cold_root = Path(binding["path"]).parent
    expected_plan = str(Path(policy["canonical_source_repo"]) / "configs/research" / (stage.upper() + ".json"))
    closed_lanes = {lane: {"execution_authorized": False, "remaining_invocations": 0}
                    for lane in ("warm", "cold")}
    if (acceptance.get("schema_version") != "gx1_all_tf_segmented_replay_acceptance_v1"
            or acceptance.get("status") != "ACCEPTED_OWN_ALL_TF_C2_TO_STEP3_COLD_REPLAY_TECHNICAL_ONLY"
            or acceptance.get("all10_proofs_bitexact") is not True
            or acceptance.get("both_lanes_complete_consumed") is not True
            or acceptance.get("all5_training_flags_false") is not True
            or binding != cold.get("terminal") or terminal.get("status") != "COMPLETE"
            or terminal.get("exit_code") != 0 or terminal.get("remaining_invocations") != 0
            or terminal.get("relaunch_allowed") is not False
            or terminal.get("plan") != acceptance.get("plan")
            or acceptance.get("plan", {}).get("path") != expected_plan
            or cold.get("result", {}).get("path") != str(cold_root / "RESULT.json")
            or cold.get("claim", {}).get("path") != str(cold_root / "CLAIM.json")
            or any(gate.get("executions", {}).get("cold", {}).get(role) != cold.get(role)
                   for role in ("claim", "result", "terminal"))
            or terminal.get("claim") != cold.get("claim")
            or terminal.get("result") != cold.get("result")
            or gate.get("status") != "COMPLETE_CONSUMED_CLOSED"
            or gate.get("plan") != terminal.get("plan")
            or gate.get("relaunch_allowed") is not False
            or gate.get("main_fit_authorized") is not False
            or gate.get("test_authorized") is not False
            or gate.get("full_epoch_training_allowed") is not False
            or gate.get("lanes") != closed_lanes):
        raise ValueError("ALL_TF_REPLAY_OBSERVATION_BINDING")
    result = read_bound(cold["result"], "all_tf_cold_replay_result")
    if (result.get("status") != "COMPLETE_ALL_TF_TECHNICAL_COLD_REPLAY"
            or result.get("plan") != terminal["plan"] or result.get("claim") != terminal["claim"]
            or result.get("source_inputs_policy_boot_unchanged") is not True
            or result.get("test_data_used") is not False
            or any(key in terminal and terminal[key] is not expected
                   for key, expected in (("source_unchanged", True), ("test_data_used", False)))):
        raise ValueError("ALL_TF_REPLAY_OBSERVATION_RESULT_WITNESS")
    return {"scope": stage, "acceptance": acceptance_ref, "result": cold["result"],
            "source_unchanged": True, "test_data_used": False, "run_authority": False,
            "source_witness": "RESULT.source_inputs_policy_boot_unchanged",
            "test_witness": "RESULT.test_data_used", "original_terminal_unchanged": True}



TECHNICAL_MAIN_STAGE = 'native_v3_m5_technical_only_full_train_20261129_001'
TECHNICAL_COLD_STAGE = 'native_v3_m5_technical_only_cold_20261129_001'
TECHNICAL_CLOSED_READINESS_NAME = 'V3_M5_TECHNICAL_ONLY_FULL_TRAIN_CLOSED_READINESS_20261129_001.json'
PERFORMANCE_STAGE = 'native_v3_m5_technical_only_performance_20261129_004'
PERFORMANCE_TRIAL_STAGES = tuple('native_v3_m5_technical_only_perf_%dw_20261129_004' % w for w in (200,250))


def _technical_preparation_json(binding, label):
    if (not isinstance(binding, dict) or set(binding) != {'path', 'sha256'}
            or not isinstance(binding['path'], str) or Path(binding['path']).suffix != '.json'
            or not isinstance(binding['sha256'], str) or len(binding['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in binding['sha256'])):
        raise ValueError('CURRENT_TECHNICAL_REFERENCE_' + label)
    path = _regular_file(binding['path'], label=label)
    if _sha256(path) != binding['sha256']:
        raise ValueError('CURRENT_TECHNICAL_SHA_' + label)
    return json.loads(path.read_text())


def completed_technical_only_terminal_observation(policy, binding, terminal):
    """Observe exact closed TA RESULT/acceptance witnesses, never rewrite TERMINAL."""
    root = Path(binding['path']).parent
    stages = {TECHNICAL_COLD_STAGE:('COMPLETE_V3_M5_TECHNICAL_ONLY_COLD','cold'),
        TECHNICAL_MAIN_STAGE:('COMPLETE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN','main')}
    stages.update({stage:('COMPLETE_NATIVE_TA_PERFORMANCE_BENCHMARK','performance') for stage in PERFORMANCE_TRIAL_STAGES})
    stage = root.name.lower()
    campaign = re.fullmatch(r'native_v3_m5_technical_only_campaign_(epoch|resume)_[0-9]{8}_[0-9]{3}', stage)
    if campaign:
        stages[stage] = ('COMPLETE_CURRENT_TA_CAMPAIGN_SEGMENT', 'campaign')
    oof = re.fullmatch(r'native_ta_oof_(prefix_data|meta_fit|f[12]_(?:initial|warm|cold|c_pass[12]|o_pass[12])|f[34]_(?:initial|warm|cold|c_pass[12]|o_pass[12]|readout))_20261201_(?!000)[0-9]{3}', stage)
    if oof:
        token = oof.group(1)
        if token == 'meta_fit':
            if stage != 'native_ta_oof_meta_fit_20261201_001':
                return None
            oof_fold, kind = None, 'meta'
        elif token == 'prefix_data':
            oof_fold, kind = 'F1', 'data'
        else:
            oof_fold = token[:2].upper()
            kind = {'initial':'initial', 'warm':'warm', 'cold':'cold', 'readout':'readout',
                'c_pass1':'c1', 'c_pass2':'c2', 'o_pass1':'o1', 'o_pass2':'o2'}[token[3:]]
        role = {'data':'producer', 'initial':'evaluation', 'warm':'technical_fit', 'cold':'technical_fit',
            'c1':'scientific_fit', 'c2':'scientific_fit', 'o1':'scientific_fit', 'o2':'scientific_fit',
            'meta':'calibration_fit', 'readout':'evaluation'}[kind]
        stages[stage] = ('COMPLETE_NATIVE_TA_OOF_PREFIX', 'oof')
    if stage not in stages or root.name != stage.upper() or Path(binding['path']).name != 'TERMINAL.json':
        return None
    completed_status,lane = stages[stage]
    gate = policy.get(stage, {})
    result_ref = terminal.get('result');claim_ref = terminal.get('claim')
    result = _technical_preparation_json(result_ref, 'cold_result')
    plan = _technical_preparation_json(terminal.get('plan'), 'cold_plan')
    claim = _technical_preparation_json(claim_ref, 'cold_claim')
    witness = gate
    if campaign or oof:
        witness = _technical_preparation_json(gate.get('acceptance'), 'campaign_acceptance')
        hardware = witness.get('hardware', {})
        if (witness.get('status') != 'PASS' or witness.get('plan') != terminal.get('plan')
                or witness.get('claim') != claim_ref or hardware.get('accepted') is not True
                or hardware.get('stop_or_fatal') is not False or type(hardware.get('child_exit_code')) is not int
                or hardware['child_exit_code'] != 0 or gate.get('development_VAL_authorized') is not False
                or (campaign and (plan.get('schema_version') != 'gx1_native_m5_technical_only_campaign_plan_v1'
                    or plan.get('input_scope') != 'native_XAU_technical_only' or plan.get('qualification_only') is not False
                    or any(value != campaign.group(1) for value in (plan.get('role'), claim.get('role'), gate.get('role')))))
                or type(result.get('firewall_denied_attempts')) is not int or result['firewall_denied_attempts'] != 0):
            raise ValueError('CURRENT_TECHNICAL_CAMPAIGN_ACCEPTANCE')
    if oof:
        execution = claim.get('execution', {})
        design_key = {'F1':'F1_source_design', 'F2':'F2_source_design',
            'F3':'source_design', 'F4':'source_design', None:'source_design'}[oof_fold]
        design = policy.get('current_work', {}).get('oof_prefix_work', {}).get(design_key)
        _technical_preparation_json(design, 'oof_' + ('META' if oof_fold is None else oof_fold) + '_design')
        if (plan.get('schema_version') != 'gx1_native_ta_oof_campaign_plan_v1'
                or ('fold_id' in plan and plan['fold_id'] != oof_fold)
                or (oof_fold != 'F1' and 'fold_id' not in plan)
                or plan.get('source_design') != design or gate.get('source_design') != design
                or any(obj.get('kind') != kind for obj in (plan, gate, result, witness, execution))
                or any(obj.get('role') != role for obj in (plan, gate, execution))
                or execution.get('plan') != terminal.get('plan') or execution.get('output_root') != str(root)
                or execution.get('preflight') is not False or plan.get('TEST_read_allowed') is not False
                or plan.get('calibration_fit_authorized') is not (kind == 'meta')
                or gate.get('calibration_fit_authorized') is not False or result.get('forbidden_attempts') != {}
                or witness.get('exact_operation_counts') is not True or witness.get('all6_global_flags_false') is not True):
            raise ValueError('CURRENT_TECHNICAL_OOF_ACCEPTANCE')
    expected_plan = str(Path(policy['canonical_source_repo']) / 'configs/research' / (stage.upper() + '.json'))
    if (gate.get('status') != 'CLOSED_CONSUMED_COMPLETE' or witness.get('terminal') != binding
            or witness.get('result') != result_ref or gate.get('plan') != terminal.get('plan')
            or terminal.get('plan', {}).get('path') != expected_plan
            or plan.get('run_id') != stage.upper() or plan.get('stage') != stage
            or (not oof and plan.get('lane') != lane) or plan.get('output_root') != str(root)
            or result_ref['path'] != str(root / 'RESULT.json') or claim_ref['path'] != str(root / 'CLAIM.json')
            or type(gate.get('remaining_invocations')) is not int or gate['remaining_invocations'] != 0
            or any(gate.get(k) is not False for k in ('execution_authorized', 'training_authorized',
                'optimizer_authorized', 'main_fit_authorized', 'relaunch_allowed', 'test_authorized', 'spending_authorized'))
            or terminal.get('status') != 'COMPLETE' or type(terminal.get('exit_code')) is not int
            or terminal['exit_code'] != 0 or type(terminal.get('remaining_invocations')) is not int
            or terminal['remaining_invocations'] != 0 or terminal.get('relaunch_allowed') is not False
            or result.get('status') != completed_status or result.get('error') is not None
            or result.get('plan') != terminal['plan'] or result.get('claim') != claim_ref
            or (not oof and claim.get('run_id') != stage.upper()) or claim.get('plan') != terminal['plan']
            or type(claim.get('remaining_invocations')) is not int or claim['remaining_invocations'] != 0
            or claim.get('relaunch_allowed') is not False
            or set(result.get('bookends', {})) != {'HEAD', 'boots', 'inputs', 'plan', 'policy', 'sources'}
            or any(v is not True for v in result['bookends'].values()) or result.get('test_data_used') is not False
            or any(k in terminal and terminal[k] is not v for k,v in (('source_unchanged', True), ('test_data_used', False)))):
        raise ValueError('CURRENT_TECHNICAL_COLD_RESULT_WITNESS')
    return {'scope': stage, 'result': result_ref, 'claim': claim_ref,
        'source_unchanged': True, 'test_data_used': False, 'run_authority': False,
        'source_witness': 'Exact closed '+('OOF' if oof else 'technical')+' RESULT.bookends.sources with all six bookends true',
        'test_witness': 'Exact closed '+('OOF' if oof else 'technical')+' RESULT.test_data_used', 'original_terminal_unchanged': True}


def completed_matched_saved_qa_terminal_observation(policy, binding, terminal):
    """Observe only the closed saved-Q/A002 JSON chain; never grant execution."""
    name = 'M5_MATCHED_SAVED_QA_20261206_002'; stage = name.lower()
    root = Path(binding.get('path', '')).parent
    if root.name != name or Path(binding.get('path', '')).name != 'TERMINAL.json':
        return None
    fail = 'CURRENT_MATCHED_SAVED_QA_WITNESS'
    gate = policy.get(stage, {})
    read = _technical_preparation_json
    plan_ref = terminal.get('plan'); claim_ref = terminal.get('claim'); result_ref = terminal.get('result')
    plan = read(plan_ref, 'saved_qa_plan'); claim = read(claim_ref, 'saved_qa_claim')
    result = read(result_ref, 'saved_qa_result')
    limits = dict.fromkeys(('NN_forwards', 'model_constructions', 'optimizer_constructions',
        'optimizer_updates', 'backward_calls', 'model_fits', 'normalization_fits',
        'target_statistics_fits', 'prior_fits', 'calibration_fits', 'HPO_trials',
        'TEST_rows', 'feature_archive_decodes', 'PT_decodes'), 0)
    limits.update(NPZ_archive_decodes=6, NPZ_arrays_decoded=26, NPZ_file_SHA_checks=12)
    if (read(binding, 'saved_qa_terminal') != terminal or gate.get('terminal') != binding
            or gate.get('plan') != plan_ref or gate.get('claim') != claim_ref or gate.get('result') != result_ref
            or gate.get('status') != 'CLOSED_CONSUMED_COMPLETE'
            or any(type(gate.get(k)) is not int or gate[k] != v for k,v in
                (('max_invocations',1), ('claimed_invocations',1), ('completed_invocations',1), ('remaining_invocations',0)))
            or any(gate.get(k) is not False for k in
                ('execution_authorized','training_authorized','TEST_authorized','relaunch_authorized'))
            or terminal.get('status') != 'COMPLETE' or type(terminal.get('exit_code')) is not int
            or terminal['exit_code'] != 0 or plan_ref['path'] != str(root.parent/(name+'_PLAN.json'))
            or claim_ref['path'] != str(root/'CLAIM.json') or result_ref['path'] != str(root/'RESULT.json')
            or plan.get('schema_version') != 'gx1_m5_matched_saved_qa_v1_plan'
            or plan.get('name') != name or plan.get('stage') != stage or plan.get('output_root') != str(root)
            or type(plan.get('max_invocations')) is not int or plan['max_invocations'] != 1
            or plan.get('training_authorized') is not False or plan.get('TEST_authorized') is not False
            or plan.get('execution_authorized_by_plan_alone') is not False
            or plan.get('execution') != {'class':'audit','existing_guard':'require_capped_cpu_audit_execution',
                'memory':'4G','swap':'512M'}
            or result.get('schema_version') != 'gx1_m5_matched_saved_qa_v1_result'
            or result.get('status') != 'COMPLETE' or result.get('plan') != plan_ref
            or result.get('claim') != claim_ref or claim.get('plan') != plan_ref
            or any(type(obj.get('limits' if obj is plan else 'counts')) is not dict
                or obj['limits' if obj is plan else 'counts'] != limits
                or any(type(v) is not int for v in obj['limits' if obj is plan else 'counts'].values())
                for obj in (plan,result))
            or type(result.get('old_positive_control_comparisons')) is not int
            or result['old_positive_control_comparisons'] != 16
            or any(result.get(k) is not True for k in ('source273_unchanged','operator_unchanged',
                'policy_unchanged','all_input_bookends','no_NN_model_fits_or_selection'))
            or any(obj.get(k, False) is not False for obj in (terminal,result)
                for k in ('test_data_used','TEST_accessed'))
            or type(result.get('payload_denied_attempts')) is not int or result['payload_denied_attempts'] != 0
            or type(result.get('direction_io_firewall',{}).get('denied_attempts')) is not int
            or result['direction_io_firewall']['denied_attempts'] != 0):
        raise ValueError(fail)
    operator = plan.get('operator', {})
    execution = claim.get('execution', {})
    if (set(operator) != {'path','sha256'} or operator.get('path') !=
            str(root.parent/'gx1_m5_matched_saved_qa_20261206_002.py')
            or not isinstance(operator.get('sha256'), str) or re.fullmatch('[0-9a-f]{64}', operator['sha256']) is None
            or claim.get('operator') != operator or gate.get('operator') != operator
            or _sha256(_regular_file(operator['path'], label='saved_qa_operator')) != operator['sha256']
            or execution.get('class') != 'audit' or execution.get('execution_mode') != 'cpu_audit'
            or any(type(execution.get(k)) is not int or execution[k] != v for k,v in
                (('memory_max',4*1024**3), ('memory_high',4*1024**3), ('swap',512*1024**2), ('numerical_threads',1)))):
        raise ValueError(fail)
    npz_keys = {'new_fit_prediction','old_fit_prediction','new_score_prediction',
                'old_score_prediction','fit_targets','score_targets'}
    json_keys = {'design','fit_certificate','fit_statistics','new_fit_score','new_plan','new_result',
        'new_score_score','old_fit_diagnostic','old_fit_score','old_plan','old_result','old_score_diagnostic',
        'old_score_score','score_certificate','task_contract'}
    inputs = plan.get('inputs', {}); headers = plan.get('array_headers', {})
    if set(inputs) != npz_keys | json_keys or set(headers) != npz_keys:
        raise ValueError(fail)
    docs = {k:read(inputs[k], 'saved_qa_'+k) for k in json_keys}
    for key in npz_keys:
        ref = inputs[key]; path = Path(ref.get('path',''))
        if (set(ref) != {'path','sha256'} or not path.is_absolute() or str(path) != ref['path']
                or '..' in path.parts or any(p.upper() == 'TEST' for p in path.parts)
                or path.suffix != '.npz' or not isinstance(ref.get('sha256'),str)
                or re.fullmatch('[0-9a-f]{64}',ref['sha256']) is None
                or set(headers[key]) != ({'issue_ns','source_rows','target_atr','target_mask','target_available_ns'}
                    if key.endswith('targets') else
                    {'issue_ns','source_rows','m5_low_adverse_mean_atr','m5_low_adverse_prediction_valid'})):
            raise ValueError(fail)
    if (len({inputs[k]['path'] for k in npz_keys}) != 6
            or not isinstance(plan.get('source_owners'),dict) or len(plan['source_owners']) != 273
            or plan['source_owners'] != docs['new_plan'].get('source_owners')
            or inputs['design'] != docs['new_plan'].get('inputs',{}).get('design')):
        raise ValueError(fail)
    for arm, science_name in (('old','M5_LOW_ADVERSE_SCI_20261205_001'), ('new','M5_LOW_ADVERSE_SCI_20261206_001')):
        science = docs[arm+'_plan']; science_result = docs[arm+'_result']; closed = policy.get(science_name.lower(),{})
        if (inputs[arm+'_plan']['path'] != str(root.parent/(science_name+'_PLAN.json'))
                or inputs[arm+'_result']['path'] != str(root.parent/science_name/'RESULT.json')
                or closed.get('status') != 'CLOSED_CONSUMED_COMPLETE'
                or closed.get('plan') != inputs[arm+'_plan'] or closed.get('result') != inputs[arm+'_result']
                or science.get('name') != science_name or science.get('role') != 'scientific'
                or science.get('output_root') != str(root.parent/science_name)
                or science.get('TEST_read_allowed') is not False or science_result.get('complete') is not True
                or science_result.get('plan') != inputs[arm+'_plan'] or science_result.get('TEST_accessed') is not False
                or any(science_result.get(k) is not True for k in ('source_unchanged','policy_unchanged','all_input_bookends'))):
            raise ValueError(fail)
        for pop, tag in (('fit','FIT_PASS002'), ('score','SCORE')):
            out = science_result.get('readouts',{}).get(tag,{}) if pop == 'fit' else science_result.get('SCORE',{})
            score = docs[arm+'_'+pop+'_score']; predicted = out.get('prediction',{})
            expected_prediction = str(root.parent/science_name/('FIT_PASS002.npz' if pop == 'fit' else 'SCORE_PREDICTIONS.npz'))
            if (inputs[arm+'_'+pop+'_score'] != out.get('score') or score.get('prediction') != predicted
                    or predicted.get('arrays') != inputs[arm+'_'+pop+'_prediction']
                    or inputs[arm+'_'+pop+'_prediction']['path'] != expected_prediction
                    or predicted.get('array_headers') != headers[arm+'_'+pop+'_prediction']
                    or inputs[pop+'_targets'] != science.get('inputs',{}).get(pop+'_arrays')):
                raise ValueError(fail)
        if any(inputs[key] != science.get('inputs',{}).get(parent_key) for key,parent_key in
                (('fit_statistics','fit_statistics'), ('task_contract','task_contract'),
                 ('fit_certificate','target_certificate'), ('score_certificate','score_target_certificate'))):
            raise ValueError(fail)
    for pop in ('fit','score'):
        diagnostic = docs['old_'+pop+'_diagnostic'].get('input_array_headers',{})
        if (headers[pop+'_targets'] != docs[pop+'_certificate'].get('array_headers')
                or diagnostic.get('targets') != headers[pop+'_targets']
                or diagnostic.get('prediction') != headers['old_'+pop+'_prediction']):
            raise ValueError(fail)
    return {'scope':stage, 'result':result_ref, 'claim':claim_ref, 'plan':plan_ref,
        'source_unchanged':terminal.get('source_unchanged'), 'test_data_used':False,
        'source273_result_witness':{'value':True,'result':result_ref,'field':'source273_unchanged'},
        'source_witness':'Original TERMINAL.source_unchanged; source273 RESULT witness is separate',
        'test_witness':'Exact closed saved-Q/A002 counts, sealed SCI input bindings and RESULT bookends',
        'run_authority':False, 'original_terminal_unchanged':True}


def _prepared_technical_main_observation(repo, gate, ready, main_root):
    # Observe completed metadata prerequisites; this grants no run authority.
    binding = gate.get('plan');plan = _technical_preparation_json(binding, 'MAIN_plan')
    runtime = plan.get('metadata', {}).get('runtime', {})
    if (binding['path'] != str(repo / 'configs/research' / (TECHNICAL_MAIN_STAGE.upper() + '.json'))
            or plan.get('run_id') != TECHNICAL_MAIN_STAGE.upper() or plan.get('stage') != TECHNICAL_MAIN_STAGE
            or plan.get('lane') != gate.get('lane') or plan.get('lane') != 'main' or plan.get('output_root') != str(main_root)
            or plan.get('source_owners') != ready['source_owners'] or plan.get('source_commit') != _git(repo, 'rev-parse', 'HEAD')
            or runtime.get('source_commit') != plan['source_commit'] or runtime.get('status') != 'VERIFIED_IDLE_RUNTIME_CURRENT_BOOT'
            or runtime.get('cuda_initialized') is not False or runtime.get('no_model_or_checkpoint_opened') is not True
            or runtime.get('idle') != {'gpu_compute_processes':[], 'current_project_model_processes':[]}
            or not runtime.get('observed_utc') or not runtime.get('wsl_boot_id') or not runtime.get('physical_windows_boot_id')
            or any(plan.get(k) != gate.get(k) for k in ('design','source_design','scope_clearance'))
            or plan.get('main_source_qualification') != gate.get('source_qualification')):
        raise ValueError('CURRENT_TECHNICAL_MAIN_PLAN_IDENTITY')
    roles = plan.get('metadata_input_roles', []);inputs = plan.get('inputs', {})
    for role in roles:
        _technical_preparation_json(inputs[role], 'MAIN_input_' + role)
    pending = ['signed hardware preflight', 'physical SOURCE backup', 'fresh runtime recheck at launch',
        'snapshot-first one-use admission by next agent']
    completed = ['HEAD/runtime-bound MAIN plan', 'current frozen sources and metadata references']
    out = {'plan':binding, 'completed_prerequisites':completed, 'pending_before_launch':pending}
    if 'preflight' in gate:
        receipt = _technical_preparation_json(gate['preflight'], 'MAIN_preflight');proof = receipt.get('preflight', {})
        if (receipt.get('status') != 'PASS_METADATA_ONLY' or receipt.get('canonical_outer_exit0') is not True
                or proof.get('status') != 'PREFLIGHT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_METADATA_ONLY'
                or proof.get('plan') != binding or proof.get('physical_input_identity') != plan.get('physical_input_identity')
                or any(type(proof.get(k)) is not int or proof[k] != 0 for k in ('models','optimizers','payloads_decoded'))
                or proof.get('CUDA_initialized') is not False or proof.get('CLAIM_created') is not False
                or receipt.get('hardware', {}).get('accepted') is not True
                or receipt['hardware'].get('child_exit_code') != 0 or receipt['hardware'].get('stop_or_fatal') is not False):
            raise ValueError('CURRENT_TECHNICAL_MAIN_PREFLIGHT')
        for key in ('hardware_guard_log','stdio_log','launch_log'):
            log = receipt[key]
            if _sha256(_regular_file(log['path'], label='MAIN_' + key)) != log['sha256']:
                raise ValueError('CURRENT_TECHNICAL_MAIN_PREFLIGHT_LOG_SHA')
        out['preflight'] = gate['preflight'];completed.append(pending.pop(0))
    if 'source_backup' in gate:
        backup = _technical_preparation_json(gate['source_backup'], 'MAIN_SOURCE_backup')
        manifest = _technical_preparation_json(backup.get('manifest'), 'MAIN_SOURCE_manifest')
        files = manifest.get('files', []);inventory = {(v['path'],v['sha256']) for v in files}
        design = _technical_preparation_json(gate['design'], 'MAIN_design')
        required = [binding,gate['design'],gate['source_design'],gate['source_qualification'],gate['scope_clearance'],gate.get('preflight')]
        required += list(design.get('basis', {}).values()) + [inputs[k] for k in roles]
        required += [{'path':str(repo / n),'sha256':h} for n,h in ready['source_owners'].items()]
        if ('preflight' not in gate or backup.get('run_id') != TECHNICAL_MAIN_STAGE.upper()
                or backup.get('label') != 'SOURCE' or manifest.get('run_id') != backup['run_id'] or manifest.get('label') != 'SOURCE'
                or any(backup.get(k) is not True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
                or backup.get('manifest_sha256') != backup['manifest']['sha256'] or type(backup.get('members_verified')) is not int
                or backup['members_verified'] != len(files) or len(inventory) != len(files)
                or any(not isinstance(v, dict) or (v['path'],v['sha256']) not in inventory for v in required)):
            raise ValueError('CURRENT_TECHNICAL_MAIN_SOURCE_BACKUP')
        out['source_backup'] = gate['source_backup'];completed.append('physical SOURCE backup');pending.remove('physical SOURCE backup')
    return out


def prepared_technical_only_observation(repo, policy):
    """Current scoped TRAIN preparation; broader scientific qualification remains separate."""
    work = policy.get('current_work', {})
    selectors = (work.get('active_stage'), work.get('current_research_id'))
    if TECHNICAL_MAIN_STAGE not in selectors:
        return None
    if selectors != (TECHNICAL_MAIN_STAGE, TECHNICAL_MAIN_STAGE):
        raise ValueError('CURRENT_TECHNICAL_ACTIVE_SCOPE_MISMATCH')
    gate = policy.get(TECHNICAL_MAIN_STAGE, {})
    flags = {k:policy.get(k) for k in ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
        'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')}
    prepared = gate.get('status') == 'PREPARED_CLOSED_NOT_ADMITTED'
    if gate.get('status') not in ('SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION','PREPARED_CLOSED_NOT_ADMITTED'):
        return {'decision':'BLOCKED', 'scope':TECHNICAL_MAIN_STAGE, 'run_authority':False,
            'recorded_status':gate.get('status'), 'recorded_flags':flags,
            'blocked_reasons':['active_technical_scope_requires_new_plan_or_runtime_observation']}
    if (any(v is not False for v in flags.values())
            or type(gate.get('remaining_invocations')) is not int or gate['remaining_invocations'] != 0
            or gate.get('source_preparation_authorized') is not True
            or any(gate.get(k) is not False for k in ('execution_authorized','training_authorized',
                'optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))):
        raise ValueError('CURRENT_TECHNICAL_PREPARATION_GATE_NOT_CLOSED')
    binding = gate.get('readiness');ready = _technical_preparation_json(binding, 'closed_readiness')
    readiness_path = Path(binding['path']);main_root = readiness_path.parent.parent / TECHNICAL_MAIN_STAGE.upper()
    if readiness_path.name != TECHNICAL_CLOSED_READINESS_NAME:
        raise ValueError('CURRENT_TECHNICAL_READINESS_IDENTITY')
    if (ready.get('status') != 'READY_CLOSED_FOR_NEXT_AGENT_FULL_TRAINING'
            or (not prepared and gate.get('readiness_status') != ready['status']) or gate.get('no_MAIN_plan_created') is not (not prepared)
            or ready.get('all6_flags_false') is not True or type(ready.get('remaining_MAIN_invocations')) is not int
            or ready['remaining_MAIN_invocations'] != 0 or ready.get('MAIN_plan_ROOT_or_CLAIM_created') is not False
            or ready.get('full_epoch_trained') is not False or ready.get('large_training_this_agent_authorized') is not False
            or (not prepared and (repo / 'configs/research' / (TECHNICAL_MAIN_STAGE.upper() + '.json')).exists())
            or (repo / 'configs/research' / (TECHNICAL_MAIN_STAGE.upper() + '.json')).is_symlink()
            or main_root.exists() or main_root.is_symlink()
            or (readiness_path.parent / (TECHNICAL_MAIN_STAGE.upper() + '_ADMITTED_POLICY.json')).exists()
            or any(ready.get(k) != gate.get(k) for k in ('design','source_design','scope_clearance'))
            or ready.get('source_qualification') != gate.get('source_qualification')
            or any(ready.get(k) != v for k,v in {'TRAIN_rows':354550,'TRAIN_batch_rows':96,'logical_batches':3694,
                'last_TRAIN_batch_rows':22,'FINAL_EVAL_forwards':1385,'EVAL_batch_rows':256,
                'last_EVAL_batch_rows':246,'checkpoint_publications':17}.items())):
        raise ValueError('CURRENT_TECHNICAL_READINESS_STATE_MISMATCH')
    q = _technical_preparation_json(gate['source_qualification'], 'source_qualification')
    owners = ready.get('source_owners')
    if (not isinstance(owners, dict) or len(owners) != 137 or owners != gate.get('source_owners')
            or owners != q.get('source_owners') or q.get('status') != 'PASS_SOURCE_ONLY'
            or q.get('design') != gate['design'] or q.get('source_design') != gate['source_design']):
        raise ValueError('CURRENT_TECHNICAL_SOURCE_QUALIFICATION')
    for name,digest in owners.items():
        if (not isinstance(name,str) or Path(name).is_absolute() or '..' in Path(name).parts or Path(name).suffix not in ('.py','.sh')
                or not isinstance(digest,str) or _sha256(_regular_file(str(repo / name),label='technical_source')) != digest):
            raise ValueError('CURRENT_TECHNICAL_SOURCE_SHA')
    if work.get('latest_terminal') != policy.get(TECHNICAL_COLD_STAGE, {}).get('terminal'):
        raise ValueError('CURRENT_TECHNICAL_LATEST_TERMINAL_BINDING')
    published = _prepared_technical_main_observation(repo, gate, ready, main_root) if prepared else {}
    return {'decision':'PREPARED_CLOSED_NOT_ADMITTED','scope':TECHNICAL_MAIN_STAGE,
        'recorded_status':gate['status'],'recorded_flags':flags,'training_readiness':binding,
        'run_authority':False,'training_started':False,'blocked_reasons':['current_plan_not_admitted'],
        'pending_before_launch':['fresh source/runtime','new exact MAIN plan','signed hardware preflight',
            'physical SOURCE backup','snapshot-first one-use admission by next agent'],
        'scientific_scope':'Retrospective technical-only TRAIN preparation; broader forecast/calendar/generalization qualification is not approved.',
        **published}



def performance_qualification_observation(repo, policy):
    """Observe only exact current technical benchmark metadata; never admit MAIN."""
    work = policy.get('current_work', {})
    selectors = (work.get('active_stage'),work.get('current_research_id'))
    if PERFORMANCE_STAGE not in selectors:
        return None
    if selectors != (PERFORMANCE_STAGE,PERFORMANCE_STAGE):
        raise ValueError('CURRENT_PERFORMANCE_ACTIVE_SCOPE_MISMATCH')
    gate = policy[PERFORMANCE_STAGE]
    protocol = _technical_preparation_json(gate['protocol'],'performance_protocol')
    if (protocol.get('schema_version') != 'gx1_native_ta_performance_protocol_v1'
            or protocol.get('stage') != PERFORMANCE_STAGE
            or protocol.get('powers_w') != [200,250] or protocol.get('baseline_restore_w') != 200
            or any(policy.get(k) is not False for k in ('full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave'))):
        raise ValueError('CURRENT_PERFORMANCE_SCOPE')
    parent = _technical_preparation_json(gate['parent_MAIN_plan'],'performance_parent_MAIN')
    old = policy[TECHNICAL_MAIN_STAGE]
    if (gate['parent_MAIN_plan'] != protocol['parent_MAIN_plan'] or gate['parent_MAIN_plan'] != old['plan']
            or not str(old.get('status','')).startswith('SUPERSEDED_CLOSED_')
            or old.get('remaining_invocations') != 0 or old.get('execution_authorized') is not False
            or Path(parent['output_root']).exists()):
        raise ValueError('CURRENT_PERFORMANCE_PARENT_NOT_SUPERSEDED')
    trials = []
    for power,stage in zip((200,250),PERFORMANCE_TRIAL_STAGES):
        trial = policy.get(stage,{})
        item = {'power_w':power,'scope':stage,'recorded_status':trial.get('status','NOT_PREPARED')}
        if 'plan' in trial:
            plan = _technical_preparation_json(trial['plan'],'performance_plan')
            if (plan.get('run_id') != stage.upper() or plan.get('stage') != stage
                    or plan.get('power_w') != power or plan.get('lane') != 'performance'
                    or plan.get('protocol') != gate['protocol'] or plan.get('parent_MAIN_plan') != gate['parent_MAIN_plan']):
                raise ValueError('CURRENT_PERFORMANCE_PLAN_IDENTITY')
            item['plan'] = trial['plan']
        for key in ('result','terminal','acceptance'):
            if key in trial:
                _technical_preparation_json(trial[key],'performance_'+key)
                item[key] = trial[key]
        trials.append(item)
    return {'decision':'TECHNICAL_PERFORMANCE_QUALIFICATION_ONLY','scope':PERFORMANCE_STAGE,
        'recorded_status':gate['status'],'protocol':gate['protocol'],'trials':trials,
        'run_authority':False,'training_started':False,'full_epoch_training_allowed':False,
        'blocked_reasons':['MAIN_superseded_new_exact_qualification_required'],
        'scope_limit':'Bounded technical timing only; no full epoch, model selection, TEST, GC, external macro or M1.'}


RECOVERY_STAGE = 'native_v3_m5_technical_only_main_recovery_20261129_001'


def recovery_qualification_observation(repo, policy):
    """Display bounded recovery evidence without granting training authority."""
    work = policy.get('current_work', {})
    selectors = (work.get('active_stage'), work.get('current_research_id'))
    if RECOVERY_STAGE not in selectors:
        return None
    if selectors != (RECOVERY_STAGE, RECOVERY_STAGE):
        raise ValueError('CURRENT_RECOVERY_ACTIVE_SCOPE_MISMATCH')
    gate = policy[RECOVERY_STAGE]
    design = _technical_preparation_json(gate['source_design'], 'recovery_design')
    if (design.get('schema_version') != 'gx1_native_ta_main_recovery_source_design_v1'
            or design.get('stage') != RECOVERY_STAGE
            or type(design.get('qualification_total_updates')) is not int
            or design['qualification_total_updates'] != 4
            or any(policy.get(k) is not False for k in ('full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave'))):
        raise ValueError('CURRENT_RECOVERY_QUALIFICATION_SCOPE')
    trials = []
    for role, expected in (('reference', 2), ('interrupted', 1), ('cold', 1)):
        spec = design['qualification_roles'][role]
        if type(spec.get('updates')) is not int or spec['updates'] != expected:
            raise ValueError('CURRENT_RECOVERY_ROLE_BUDGET')
        name = spec['run_id']; stage = name.lower(); trial = policy.get(stage, {})
        item = {'role':role, 'scope':stage, 'recorded_status':trial.get('status', 'NOT_PREPARED')}
        if 'plan' in trial:
            plan = _technical_preparation_json(trial['plan'], 'recovery_plan')
            if (trial['plan']['path'] != str(repo / 'configs/research' / (name + '.json'))
                    or plan.get('run_id') != name or plan.get('stage') != stage
                    or plan.get('output_root') != str(Path('/home/andre2/GX1_RUNS') / name)
                    or type(plan.get('limits', {}).get('optimizer_steps')) is not int
                    or plan['limits']['optimizer_steps'] != expected):
                raise ValueError('CURRENT_RECOVERY_EXACT_ROLE_PLAN')
            item['plan'] = trial['plan']
        for key in ('result', 'terminal', 'acceptance'):
            if key in trial:
                _technical_preparation_json(trial[key], 'recovery_' + key)
                item[key] = trial[key]
        trials.append(item)
    return {'decision':'TECHNICAL_RECOVERY_QUALIFICATION_ONLY', 'scope':RECOVERY_STAGE,
        'recorded_status':gate['status'], 'source_design':gate['source_design'], 'trials':trials,
        'run_authority':False, 'full_MAIN_started':False, 'full_epoch_training_allowed':False,
        'scope_limit':'Four technical updates only; no full epoch, TEST, GC, M1 or trading.'}


def active_price_fact_observation(policy: dict, *, source_only: bool) -> dict | None:
    """Observe the selected7250 campaign; never inherit legacy run authority."""
    current = policy.get("current_work", {})
    if current.get("current_research_id") != "GX1_DIRECTION_LOW_ADVERSE_20261203_001":
        return None
    work = current.get("direction_low_adverse_work", {})
    node = work.get("direction_path_work", {}).get("price_fact_work")
    if node is None:
        return None
    flags = ("training_enabled", "native_training_enabled", "native_launch_authorized",
             "full_epoch_training_allowed", "full_val_allowed", "exit_training_and_evaluation_this_wave")
    if (not isinstance(node, dict) or node.get("model_function") != "native_m5_price_fact_full_day"
            or type(node.get("planned_raw_scalar_outputs")) is not int or node["planned_raw_scalar_outputs"] != 7250
            or type(node.get("own_INITIAL_qualified")) is not bool
            or any(type(policy.get(key)) is not bool for key in flags)):
        raise ValueError("CURRENT_PRICE_FACT_EXACT_SELECTED_SCOPE")
    campaign = node.get("training_campaign")
    if campaign is not None and not isinstance(campaign, dict):
        raise ValueError("CURRENT_PRICE_FACT_TRAINING_CAMPAIGN")
    out = {"model_function": node["model_function"], "raw_scalar_outputs": 7250,
           "recorded_status": node.get("status"), "global_flags": {key: policy[key] for key in flags},
           "scope_authorization": node.get("scope_authorization"), "source_qualification": node.get("source_qualification"),
           "active_stage": work.get("active_stage"), "active_plan": work.get("active_plan"),
           "prepared_plan": work.get("prepared_plan"), "initial_acceptance": node.get("initial_acceptance"),
           "recorded_own_INITIAL_qualified": node["own_INITIAL_qualified"],
           "initial_acceptance_metadata_verified": False, "run_authority": False,
           "training_campaign": None if campaign is None else {key: campaign[key] for key in
               ("status", "scope_authorization", "source_qualification", "source_preparation_authorized", "jobs") if key in campaign}}
    for name, value in (
        ("aux0_training_campaign", node.get("aux0_training_campaign")),
        ("price_fact_matched_dev", work.get("direction_path_work", {}).get("price_fact_matched_dev")),
    ):
        if value is not None:
            if not isinstance(value, dict):
                raise ValueError("CURRENT_PRICE_FACT_MATCHED_CAMPAIGN")
            out[name] = {key: value[key] for key in (
                "status", "scope_authorization", "source_qualification",
                "source_preparation_authorized", "jobs", "scientific", "cold_recovery",
            ) if key in value}
    if not source_only and node["own_INITIAL_qualified"]:
        accepted = _technical_preparation_json(node.get("initial_acceptance"), "price_INITIAL_acceptance")
        job = node.get("jobs", {}).get("initial", {})
        counts = {"raw_scalar_outputs": 7250, "differentiable_heads": 13, "NN_forwards": 3694,
                  "TRAIN_rows": 354550, "backward_calls": 0, "optimizer_updates": 0}
        if (accepted.get("schema_version") != "gx1_price_fact_current_function_INITIAL_acceptance_v1"
                or accepted.get("status") != "PASS_COMPLETE_GENUINE_ZERO_UPDATE_INITIAL_AND_PHYSICAL_FINAL"
                or any(type(accepted.get(key)) is not int or accepted[key] != value for key, value in counts.items())
                or any(accepted.get(key) is not False for key in ("training_authorized_by_receipt", "learned_signal_proven",
                    "generalization_proven", "economic_edge_proven"))
                or any(accepted.get(key) != job.get(key) or not isinstance(accepted.get(key), dict)
                       for key in ("plan", "result", "terminal", "FINAL_backup"))):
            raise ValueError("CURRENT_PRICE_FACT_INITIAL_ACCEPTANCE")
        out["initial_acceptance_metadata_verified"] = True
        out["accepted_INITIAL_source_commit"] = accepted["source_commit"]
        out["accepted_INITIAL_counts"] = counts
    return out


def paired_passage_observation(policy: dict) -> dict | None:
    """Display the bound passage stage without inferring readiness or opening payloads."""
    work = policy["current_work"]
    if work.get("current_research_id") != "GX1_DIRECTION_LOW_ADVERSE_20261203_001":
        return None
    node = work.get("direction_low_adverse_work", {})
    role = work.get("latest_terminal_role")
    binding = work.get("latest_terminal")
    path = Path(str(binding.get("path"))) if isinstance(binding, dict) else None
    match = path and re.fullmatch(
        r"M5_FIRST_PASSAGE_(WARM|COLD|FIT|EXTEND|DIAGNOSIS|GRADIENT|SIDE_PRIMARY|ADAMW|READOUT|EARLY|MWARM|MCOLD|MFIT|HIT_TIME|CROSS|RANK|CONDITIONAL_INITIAL|CONDITIONAL_BATCHES|INTERLEAVE|M5_DISTANCE|COMPACT_BLOCKS|COMPACT_M5|COMPACT_D1|COMPACT_TIMING|CLOSED_SIGNS|SCHEDULE_COVERAGE|MONTHLY_SIDE|SIGN_OFFSETS|PURGED_SIDE|PAST_RANK|HIDDEN_CENTER|CLOSE_AGREEMENT|LEAD_COVERAGE|OPPOSITE|ORDERED_CHECK|SOLO_RANK|PATH_CONTEXT|PATH_HISTORY|SWING|PREHISTORY|PREFIX|PREFIX_INITIAL|PREFIX_RESTORE|PREFIX_FORWARD|TIMING_ADAMW|PAIR_SCALE|SIDE_ANCHOR|CLOSE_WINDOWS|CLOSE_SIGN|CLOSE_ACTIVITY|AFTER_TEN|RECENT|PAIR_RANK|POST_HIT_INITIAL|POST_HIT_SCORE|POST_HIT_LEVEL|POST_HIT_CONTEXT|POST_HIT_STRENGTH|POST_HIT_BIAS|POST_HIT_REGIME|POST_HIT_DI|POST_HIT_DI_RANK|POST_HIT_DRSCORE|POST_HIT_YEARS|POST_HIT_SWAP|POST_HIT_WALK|POST_HIT_RECENTER|POST_HIT_PATH_SIDE|POST_HIT_TURN_SIDE|POST_HIT_TSSCORE|POST_HIT_DI_MAGNITUDE|POST_HIT_DI_BLEND|POST_HIT_DI_SCALE|POST_HIT_LEAD_GRAD|POST_HIT_TRANSFER|POST_HIT_SHIFT|POST_HIT_DECADE|POST_HIT_LABELS|POST_HIT_STARTS|POST_HIT_RESTORE|POST_HIT_TEN_INITIAL|POST_HIT_TEN_AUDIT|POST_HIT_TEN_CLOCK|POST_HIT_TEN_PROVIDER|POST_HIT_TEN_SCORE|POST_HIT_TEN_BLOCKS|POST_HIT_TEN_OVERLAP|POST_HIT_TEN_MOMENTS|POST_HIT_PREFIX|POST_HIT_PREFIX_INITIAL|POST_HIT_F22_SCORE|POST_HIT_H22_INITIAL|POST_HIT_PAIRED22|POST_HIT_F23_INITIAL|POST_HIT_F23_SCORE|POST_HIT_PAIRED23|POST_HIT_F24_INITIAL|POST_HIT_F24_SCORE|POST_HIT_PAIRED24|POST_HIT_PAIRED_POOL|POST_HIT_PAIRED_HOLM|POST_HIT_FOLD_PARTS|POST_HIT_MATCHED_CLOCK|POST_HIT_PRIOR_CLOCK|POST_HIT_CLOCK_GRAD|POST_HIT_CLOCK_MOMENTS|POST_HIT_CLOCK_CENTER|POST_HIT_CLOCK_PROJECT|POST_HIT_ANNUAL_HEAD|POST_HIT_ANNUAL_LIMIT|POST_HIT_HOUR_CHANGE|POST_HIT_ANNUAL_STEP|POST_HIT_ANNUAL_SIGNAL|POST_HIT_CLOCK_LAG|POST_HIT_HIDDEN_GROUPS|POST_HIT_INTERLEAVE|POST_HIT_SPREAD_INITIAL|POST_HIT_FRESH_INITIAL|POST_HIT_H1_INITIAL|POST_HIT_FRESH_SCORE|POST_HIT_H1_SCORE|POST_HIT_H1_T75_SCORE|POST_HIT_H1_T75_EQUAL_SCORE|POST_HIT_H1_T75_FIRST_SCORE|POST_HIT_SPREAD_SCORE|POST_HIT_SPREAD_VARIANCE|POST_HIT_SPREAD_AXIS|POST_HIT_COMMON_MODE|POST_HIT_PAST_RANK|POST_HIT_DEV_RANK|POST_HIT_PAST_MOVE|POST_HIT_MOVE_PRIOR|POST_HIT_MOVE_SIZE|POST_HIT_MOVE_RANK|POST_HIT_MOVE_ABSTAIN|POST_HIT_ROLLING_HOUR|POST_HIT_ROLLING_SWAP|POST_HIT_ROLLING_OFFSET|POST_HIT_FRESH_RETURN|POST_HIT_FRESH_SCALE|POST_HIT_FRESH_BRIDGE|POST_HIT_FRESH_ALIGNMENT|POST_HIT_FRESH_PREFIX|POST_HIT_H1_PREFIX|POST_HIT_H1_PROBE|POST_HIT_H1_T75_PROBE|POST_HIT_H1_T75_SEMIVAR|POST_HIT_H1_T75_TURNS|POST_HIT_IREAD_SIGN|POST_HIT_IRECHECK|POST_HIT_HIT_CLOSE|POST_HIT_CLOSE_HOLM|POST_HIT_SCORE_CHANGE|POST_HIT_DEV_FIRST|POST_HIT_HIT_LAG|POST_HIT_HYBRID_DATA|POST_HIT_HYBRID_T|POST_HIT_HYBRID_CHECK|POST_HIT_H1_NEUTRAL|POST_HIT_H1_TOUCH|POST_HIT_H1_TOUCH_INITIAL|POST_HIT_H1_T75|POST_HIT_H1_T75_INITIAL|POST_HIT_H1_T75_FIRST|POST_HIT_H1_T75_FIRST_INITIAL|POST_HIT_H1_T75_EQUAL_INITIAL|POST_HIT_H1_T75_REPLAY|POST_HIT_H1_T75_EQUAL_PROBE|POST_HIT_H1_T75_EQUAL_PATHS|POST_HIT_ACTIVE_STATE|POST_HIT_SIDE_PRIOR|POST_HIT_DI_CLOSE|POST_HIT_AGREEMENT|PWARM|PCOLD|PEPOCH|PCONTRAST|PRESID|DRPILOT|TSPILOT|TWARM|TCOLD|TEPOCH|TRESUME|S22W|S22C|S22R|S23W|S23C|S23R|S24W|S24C|S24R|F22W|F22C|F22R|F22PC|H22W|H22C|H22R|F23W|F23C|F23R|F23PC|H23W|H23C|H23R|H23S|F24W|F24C|F24R|F24PC|H24W|H24C|H24R|HREAD|SREAD|OREAD|DIREAD|DIFIT|MREAD|H1READ|H1CAL|IREAD|RFIT|HYINIT|HYWARM|HYCOLD|HYT1|HYS0|HYS|HYMR|HYHYDRA|HYR|HYFIXED|HYCONST|HYREGIME|HYREPORT|MXINIT|MXWARM|MXCOLD|MXEND|MXPOOL|MXLONG|MXTWO|MXMR|MXHD|MXGATE|MXBIAS|MXSCORE|FXAUDIT|FXINIT|FXWARM|FXCOLD|FXORIG|FXCOMPACT|FXZERO|FXPOOL|FXLONG|FXMTF|FXMR|FXHD|FXR|FXRAW|FXSPLUS|FXZPLUS|FXMRPLUS|FXHDPLUS|FXRPLUS|FXMARKET|FXPROBE|FXSCORE|VWHOLE|VPARTS|VPATH|VSCORE|RREAD|FRESHW|FRESHC|H1FRESHW|H1FRESHC|FRESH23R|FRESH24R|H1FRESH23R|H1FRESH24R|H1TOUCHW|H1TOUCHC|H1TOUCH23R|H1TOUCH24R|H1T75W|H1T75C|H1T7523R|H1T7524R|H1T75EQW|H1T75EQC|H1T75EQ23R|H1T75EQ24R|H1T75FW|H1T75FC|H1T75F23R|H1T75F24R)_[0-9]{8}_[0-9]{3}", path.parent.name
    )
    if not match and not str(role).startswith("paired_passage_"):
        return None
    expected = {"WARM": "warm", "COLD": "cold", "FIT": "scientific",
                "EXTEND": "extension", "DIAGNOSIS": "diagnosis", "GRADIENT": "gradient",
                "SIDE_PRIMARY": "side_primary", "ADAMW": "adamw", "READOUT": "readout", "EARLY": "early",
                "MWARM": "mwarm", "MCOLD": "mcold", "MFIT": "mfit", "HIT_TIME": "hit_time",
                "CROSS": "cross", "RANK": "rank", "CONDITIONAL_INITIAL": "conditional_initial",
                "CONDITIONAL_BATCHES": "conditional_batches", "INTERLEAVE": "interleave",
                "M5_DISTANCE": "m5_distance", "COMPACT_BLOCKS": "compact_blocks",
                "COMPACT_M5": "compact_m5", "COMPACT_D1": "compact_d1", "COMPACT_TIMING": "compact_timing", "CLOSED_SIGNS": "closed_signs", "SCHEDULE_COVERAGE": "schedule_coverage", "MONTHLY_SIDE": "monthly_side", "SIGN_OFFSETS": "sign_offsets", "PURGED_SIDE": "purged_side", "PAST_RANK": "past_rank", "HIDDEN_CENTER": "hidden_center", "CLOSE_AGREEMENT": "close_agreement", "LEAD_COVERAGE": "lead_coverage", "OPPOSITE": "opposite", "ORDERED_CHECK": "ordered_check", "SOLO_RANK": "solo_rank", "PATH_CONTEXT": "path_context", "PATH_HISTORY": "path_history", "SWING": "swing", "PREHISTORY": "prehistory", "PREFIX": "prefix", "PREFIX_INITIAL": "prefix_initial", "PREFIX_RESTORE": "prefix_restore", "PREFIX_FORWARD": "prefix_forward", "TIMING_ADAMW": "timing_adamw", "PAIR_SCALE": "pair_scale", "SIDE_ANCHOR": "side_anchor", "CLOSE_WINDOWS": "close_windows", "CLOSE_SIGN": "close_sign", "CLOSE_ACTIVITY": "close_activity", "AFTER_TEN": "after_ten", "RECENT": "recent", "PAIR_RANK": "pair_rank", "POST_HIT_INITIAL": "post_hit_initial", "POST_HIT_SCORE": "post_hit_score", "POST_HIT_LEVEL": "post_hit_level", "POST_HIT_CONTEXT": "post_hit_context", "POST_HIT_STRENGTH": "post_hit_strength", "POST_HIT_BIAS": "post_hit_bias", "POST_HIT_REGIME": "post_hit_regime", "POST_HIT_DI": "post_hit_di", "POST_HIT_DI_RANK": "post_hit_di_rank", "POST_HIT_DRSCORE": "post_hit_drscore", "POST_HIT_YEARS": "post_hit_years", "POST_HIT_SWAP": "post_hit_swap", "POST_HIT_WALK": "post_hit_walk", "POST_HIT_RECENTER": "post_hit_recenter", "POST_HIT_PATH_SIDE": "post_hit_path_side", "POST_HIT_TURN_SIDE": "post_hit_turn_side", "POST_HIT_TSSCORE": "post_hit_tsscore", "POST_HIT_DI_MAGNITUDE": "post_hit_di_magnitude", "POST_HIT_DI_BLEND": "post_hit_di_blend", "POST_HIT_DI_SCALE": "post_hit_di_scale", "POST_HIT_LEAD_GRAD": "post_hit_lead_grad", "POST_HIT_TRANSFER": "post_hit_transfer", "POST_HIT_SHIFT": "post_hit_shift", "POST_HIT_DECADE": "post_hit_decade", "POST_HIT_LABELS": "post_hit_labels", "POST_HIT_STARTS": "post_hit_starts", "POST_HIT_RESTORE": "post_hit_restore", "POST_HIT_TEN_INITIAL": "post_hit_ten_initial", "POST_HIT_TEN_AUDIT": "post_hit_ten_audit", "POST_HIT_TEN_CLOCK": "post_hit_ten_clock", "POST_HIT_TEN_PROVIDER": "post_hit_ten_provider", "POST_HIT_TEN_SCORE": "post_hit_ten_score", "POST_HIT_TEN_BLOCKS": "post_hit_ten_blocks", "POST_HIT_TEN_OVERLAP": "post_hit_ten_overlap", "POST_HIT_TEN_MOMENTS": "post_hit_ten_moments", "POST_HIT_PREFIX": "post_hit_prefix", "POST_HIT_PREFIX_INITIAL": "post_hit_prefix_initial", "POST_HIT_F22_SCORE": "post_hit_f22_score", "POST_HIT_H22_INITIAL": "post_hit_h22_initial", "POST_HIT_PAIRED22": "post_hit_paired22", "POST_HIT_F23_INITIAL": "post_hit_f23_initial", "POST_HIT_F23_SCORE": "post_hit_f23_score", "POST_HIT_PAIRED23": "post_hit_paired23", "POST_HIT_F24_INITIAL": "post_hit_f24_initial", "POST_HIT_F24_SCORE": "post_hit_f24_score", "POST_HIT_PAIRED24": "post_hit_paired24", "POST_HIT_PAIRED_POOL": "post_hit_paired_pool", "POST_HIT_PAIRED_HOLM": "post_hit_paired_holm", "POST_HIT_FOLD_PARTS": "post_hit_fold_parts", "POST_HIT_MATCHED_CLOCK": "post_hit_matched_clock", "POST_HIT_PRIOR_CLOCK": "post_hit_prior_clock", "POST_HIT_CLOCK_GRAD": "post_hit_clock_grad", "POST_HIT_CLOCK_MOMENTS": "post_hit_clock_moments", "POST_HIT_CLOCK_CENTER": "post_hit_clock_center", "POST_HIT_CLOCK_PROJECT": "post_hit_clock_project", "POST_HIT_ANNUAL_HEAD": "post_hit_annual_head", "POST_HIT_ANNUAL_LIMIT": "post_hit_annual_limit", "POST_HIT_HOUR_CHANGE": "post_hit_hour_change", "POST_HIT_ANNUAL_STEP": "post_hit_annual_step", "POST_HIT_ANNUAL_SIGNAL": "post_hit_annual_signal", "POST_HIT_CLOCK_LAG": "post_hit_clock_lag", "POST_HIT_HIDDEN_GROUPS": "post_hit_hidden_groups", "POST_HIT_INTERLEAVE": "post_hit_interleave", "POST_HIT_SPREAD_INITIAL": "post_hit_spread_initial", "POST_HIT_FRESH_INITIAL": "post_hit_fresh_initial", "POST_HIT_H1_INITIAL": "post_hit_h1_initial", "POST_HIT_FRESH_SCORE": "post_hit_fresh_score", "POST_HIT_H1_SCORE": "post_hit_h1_score", "POST_HIT_H1_T75_SCORE": "post_hit_h1_t75_score", "POST_HIT_H1_T75_EQUAL_SCORE": "post_hit_h1_t75_equal_score", "POST_HIT_H1_T75_FIRST_SCORE": "post_hit_h1_t75_first_score", "POST_HIT_SPREAD_SCORE": "post_hit_spread_score", "POST_HIT_SPREAD_VARIANCE": "post_hit_spread_variance", "POST_HIT_SPREAD_AXIS": "post_hit_spread_axis", "POST_HIT_COMMON_MODE": "post_hit_common_mode", "POST_HIT_PAST_RANK": "post_hit_past_rank", "POST_HIT_DEV_RANK": "post_hit_dev_rank", "POST_HIT_PAST_MOVE": "post_hit_past_move", "POST_HIT_MOVE_PRIOR": "post_hit_move_prior", "POST_HIT_MOVE_SIZE": "post_hit_move_size", "POST_HIT_MOVE_RANK": "post_hit_move_rank", "POST_HIT_MOVE_ABSTAIN": "post_hit_move_abstain", "POST_HIT_ROLLING_HOUR": "post_hit_rolling_hour", "POST_HIT_ROLLING_SWAP": "post_hit_rolling_swap", "POST_HIT_ROLLING_OFFSET": "post_hit_rolling_offset", "POST_HIT_FRESH_RETURN": "post_hit_fresh_return", "POST_HIT_FRESH_SCALE": "post_hit_fresh_scale", "POST_HIT_FRESH_BRIDGE": "post_hit_fresh_bridge", "POST_HIT_FRESH_ALIGNMENT": "post_hit_fresh_alignment", "POST_HIT_FRESH_PREFIX": "post_hit_fresh_prefix", "POST_HIT_H1_PREFIX": "post_hit_h1_prefix", "POST_HIT_H1_PROBE": "post_hit_h1_probe", "POST_HIT_H1_T75_PROBE": "post_hit_h1_t75_probe", "POST_HIT_H1_T75_SEMIVAR": "post_hit_h1_t75_semivar", "POST_HIT_H1_T75_TURNS": "post_hit_h1_t75_turns", "POST_HIT_IREAD_SIGN": "post_hit_iread_sign", "POST_HIT_IRECHECK": "post_hit_irecheck", "POST_HIT_HIT_CLOSE": "post_hit_hit_close", "POST_HIT_CLOSE_HOLM": "post_hit_close_holm", "POST_HIT_SCORE_CHANGE": "post_hit_score_change", "POST_HIT_DEV_FIRST": "post_hit_dev_first", "POST_HIT_HIT_LAG": "post_hit_hit_lag", "POST_HIT_HYBRID_DATA": "post_hit_hybrid_data", "POST_HIT_HYBRID_T": "post_hit_hybrid_t", "POST_HIT_HYBRID_CHECK": "post_hit_hybrid_check", "POST_HIT_H1_NEUTRAL": "post_hit_h1_neutral", "POST_HIT_H1_TOUCH": "post_hit_h1_touch", "POST_HIT_H1_TOUCH_INITIAL": "post_hit_h1_touch_initial", "POST_HIT_H1_T75": "post_hit_h1_t75", "POST_HIT_H1_T75_INITIAL": "post_hit_h1_t75_initial", "POST_HIT_H1_T75_FIRST": "post_hit_h1_t75_first", "POST_HIT_H1_T75_FIRST_INITIAL": "post_hit_h1_t75_first_initial", "POST_HIT_H1_T75_EQUAL_INITIAL": "post_hit_h1_t75_equal_initial", "POST_HIT_H1_T75_REPLAY": "post_hit_h1_t75_replay", "POST_HIT_H1_T75_EQUAL_PROBE": "post_hit_h1_t75_equal_probe", "POST_HIT_H1_T75_EQUAL_PATHS": "post_hit_h1_t75_equal_paths", "POST_HIT_ACTIVE_STATE": "post_hit_active_state", "POST_HIT_SIDE_PRIOR": "post_hit_side_prior", "POST_HIT_DI_CLOSE": "post_hit_di_close", "POST_HIT_AGREEMENT": "post_hit_agreement", "PWARM": "pwarm", "PCOLD": "pcold", "PEPOCH": "pepoch", "PCONTRAST": "pcontrast", "PRESID": "presid", "TSPILOT": "tspilot", "TWARM": "twarm", "TCOLD": "tcold", "TEPOCH": "tepoch", "TRESUME": "tresume", "S22W": "s22w", "S22C": "s22c", "S22R": "s22r", "S23W": "s23w", "S23C": "s23c", "S23R": "s23r", "S24W": "s24w", "S24C": "s24c", "S24R": "s24r", "F22W": "f22w", "F22C": "f22c", "F22R": "f22r", "F22PC": "f22pc", "H22W": "h22w", "H22C": "h22c", "H22R": "h22r", "F23W": "f23w", "F23C": "f23c", "F23R": "f23r", "F23PC": "f23pc", "H23W": "h23w", "H23C": "h23c", "H23R": "h23r", "H23S": "h23s", "F24W": "f24w", "F24C": "f24c", "F24R": "f24r", "F24PC": "f24pc", "H24W": "h24w", "H24C": "h24c", "H24R": "h24r", "HREAD": "hread", "SREAD": "sread", "OREAD": "oread", "DIREAD": "diread", "DIFIT": "difit", "MREAD": "mread", "H1READ": "h1read", "H1CAL": "h1cal", "IREAD": "iread", "RFIT": "rfit", "HYINIT": "hyinit", "HYWARM": "hywarm", "HYCOLD": "hycold", "HYT1": "hyt1", "HYS0": "hys0", "HYS": "hys", "HYMR": "hymr", "HYHYDRA": "hyhydra", "HYR": "hyr", "HYFIXED": "hyfixed", "HYCONST": "hyconst", "HYREGIME": "hyregime", "HYREPORT": "hyreport", "MXINIT": "mxinit", "MXWARM": "mxwarm", "MXCOLD": "mxcold", "MXEND": "mxend", "MXPOOL": "mxpool", "MXLONG": "mxlong", "MXTWO": "mxtwo", "MXMR": "mxmr", "MXHD": "mxhd", "MXGATE": "mxgate", "MXBIAS": "mxbias", "MXSCORE": "mxscore", "FXAUDIT": "fxaudit", "FXINIT": "fxinit", "FXWARM": "fxwarm", "FXCOLD": "fxcold", "FXORIG": "fxorig", "FXCOMPACT": "fxcompact", "FXZERO": "fxzero", "FXPOOL": "fxpool", "FXLONG": "fxlong", "FXMTF": "fxmtf", "FXMR": "fxmr", "FXHD": "fxhd", "FXR": "fxr", "FXRAW": "fxraw", "FXSPLUS": "fxsplus", "FXZPLUS": "fxzplus", "FXMRPLUS": "fxmrplus", "FXHDPLUS": "fxhdplus", "FXRPLUS": "fxrplus", "FXMARKET": "fxmarket", "FXPROBE": "fxprobe", "FXSCORE": "fxscore", "VWHOLE": "vwhole", "VPARTS": "vparts", "VPATH": "vpath", "VSCORE": "vscore", "RREAD": "rread", "FRESHW": "freshw", "FRESHC": "freshc", "H1FRESHW": "h1freshw", "H1FRESHC": "h1freshc", "FRESH23R": "fresh23r", "FRESH24R": "fresh24r", "H1FRESH23R": "h1fresh23r", "H1FRESH24R": "h1fresh24r", "H1TOUCHW": "h1touchw", "H1TOUCHC": "h1touchc", "H1TOUCH23R": "h1touch23r", "H1TOUCH24R": "h1touch24r", "H1T75W": "h1t75w", "H1T75C": "h1t75c", "H1T7523R": "h1t7523r", "H1T7524R": "h1t7524r", "H1T75EQW": "h1t75eqw", "H1T75EQC": "h1t75eqc", "H1T75EQ23R": "h1t75eq23r", "H1T75EQ24R": "h1t75eq24r", "H1T75FW": "h1t75fw", "H1T75FC": "h1t75fc", "H1T75F23R": "h1t75f23r", "H1T75F24R": "h1t75f24r", "DRPILOT": "drpilot"}
    known_stops = {
        "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SCORE_20261224_001": "852a7d94e48ef1937e4d634080795ad83d3e02400e4297f8c02ec30526359d84",
        "M5_FIRST_PASSAGE_TEPOCH_20261221_001": "7b0396291936df8ad63a58de21b1e8fde6727520587c1be63796a1750b56fcf2",
        "M5_FIRST_PASSAGE_H23R_20261222_001": "488c5279e2e5d223ff326c361f0cdca953086f615aac3a50c970619d72214274",
        "M5_FIRST_PASSAGE_H1TOUCH23R_20261224_001": "1aeb9ca2f99dfc1267cb583bbe34e18aa4632d1ee57ebf9f22eb1ed75ab74049",
    }
    guard_stop = (match and path.name == "GUARD_STOP.json" and path.parent.name in known_stops
                  and binding.get("sha256") == known_stops[path.parent.name])
    if guard_stop and match[1] in ("H1TOUCH23R", "POST_HIT_H1_T75_SCORE"):
        expected[match[1]] += "_guard_stop"
    if (not match or (path.name != "TERMINAL.json" and not guard_stop)
            or role != "paired_passage_" + expected[match[1]]
            or role != node.get("latest_terminal_role") or binding != node.get("latest_terminal")):
        raise ValueError("CURRENT_PASSAGE_TERMINAL_SCOPE")
    key = path.parent.name.lower()
    lane = node.get(key)
    if (guard_stop and (not isinstance(lane, dict) or lane.get("guard_stop") != binding
                       or lane.get("state") != "FAILED_CONSUMED" or lane.get("result") is not None
                       or lane.get("training_authorized") is not False
                       or lane.get("research_fit_authorized") is not False
                       or lane.get("relaunch_allowed") is not False)):
        raise ValueError("CURRENT_PASSAGE_STOP_BINDING")
    if (not isinstance(lane, dict) or lane != policy.get(key) or lane.get("terminal") != binding
            or lane.get("execution_authorized") is not False or lane.get("TEST_authorized") is not False
            or type(lane.get("remaining_invocations")) is not int or lane["remaining_invocations"] != 0):
        raise ValueError("CURRENT_PASSAGE_TERMINAL_BINDING")
    return {"scope": "native_m5_first_passage", "latest_terminal_role": role,
            "terminal_stage": key, "recorded_state": lane.get("state"),
            "active_stage": node.get("active_stage"), "active_plan": node.get("active_plan"),
            "prepared_plan": node.get("prepared_plan"), "run_authority": False}


def current_status(repo: Path, *, source_only: bool = False) -> dict[str, object]:
    """Read the sole current policy; never choose a historical run/checkpoint."""
    repo = _repo(str(repo))
    policy_path = _regular_file(str(repo / "NEXT_RUN_POLICY.json"), label="current_policy")
    policy = json.loads(policy_path.read_text())
    if (policy.get("schema_version") != "gx1_next_native_run_policy_v1"
            or policy.get("canonical_source_repo") != str(repo)
            or policy.get("canonical_branch") != "work/gx1-current"
            or _git(repo, "branch", "--show-current") != policy["canonical_branch"]):
        raise ValueError("CURRENT_POLICY_IDENTITY_INVALID")
    work = policy.get("current_work")
    if not isinstance(work, dict):
        raise ValueError("CURRENT_WORK_REQUIRED_NO_HISTORICAL_FALLBACK")
    original = policy.get("original_project_goal")
    if (not isinstance(original, dict) or set(original) != {"path", "sha256"}
            or not isinstance(original["path"], str)
            or not isinstance(original["sha256"], str)):
        raise ValueError("ORIGINAL_PROJECT_GOAL_BINDING_REQUIRED")
    if original["path"] != str(repo / "docs/ORIGINAL_PROJECT_GOAL.md"):
        raise ValueError("ORIGINAL_PROJECT_GOAL_PATH_MISMATCH")
    original_path = _regular_file(original["path"], label="original_project_goal")
    if _sha256(original_path) != original["sha256"]:
        raise ValueError("ORIGINAL_PROJECT_GOAL_HASH_MISMATCH")
    out = {
        "decision": "OBSERVATION_ONLY_NOT_RUN_AUTHORITY",
        "original_project_goal": original,
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": str(repo), "source_commit": _git(repo, "rev-parse", "HEAD"),
        "source_branch": policy["canonical_branch"],
        "recorded_status": policy["status"],
        "recorded_observed_utc": policy["observed_utc"],
        "next_action": policy["next_action"],
        "training_enabled": policy["training_enabled"],
        "full_epoch_training_allowed": policy["full_epoch_training_allowed"],
        "full_val_allowed": policy["full_val_allowed"],
        "learning_gate": policy["learning_gate"],
        "test_accessed": False, "state_payload_rehashed": False,
        "current_work": work,
    }
    price_fact = active_price_fact_observation(policy, source_only=source_only)
    passage = paired_passage_observation(policy)
    if passage is not None:
        out["active_passage"] = passage
        out["native_launch_authorized"] = policy["native_launch_authorized"]
        goal = work["direction_low_adverse_work"].get("paired_path_goal")
        if isinstance(goal, dict):
            # Keep the operator scope and inventory beside the bound passage.
            # The full history and all launch decisions stay in the policy.
            out["paired_path_goal"] = {
                key: goal[key] for key in ("operator_request", "scope", "automatic_offline", "source_review", "source_triage")
                if key in goal
            }
        if price_fact is not None:
            out["historical_price_fact"] = {key: price_fact[key] for key in (
                "model_function", "recorded_status", "initial_acceptance_metadata_verified", "run_authority"
            )}
    elif price_fact is not None:
        out["active_price_fact"] = price_fact
    qualification = None if passage is not None or price_fact is not None else qualification_observation(repo, policy)
    if qualification is not None:
        out["qualification_review"] = qualification
    if source_only:
        return out
    binding = work.get("latest_terminal")
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise ValueError("CURRENT_TERMINAL_BINDING_REQUIRED")
    terminal_path = _regular_file(binding["path"], label="current_terminal")
    if _sha256(terminal_path) != binding["sha256"]:
        raise ValueError("CURRENT_TERMINAL_HASH_MISMATCH")
    terminal = json.loads(terminal_path.read_text())
    # The completed Trade probe uses test_accessed, not the native terminal
    # schema. Accept only its exact policy-bound receipt; missing source proof
    # remains unknown and blocks readiness below.
    probe = work.get("gc_m5_trade_probe_007", {})
    research_terminal = (
        binding == {"path": probe.get("terminal_path"),
                    "sha256": probe.get("terminal_sha256")}
        and probe.get("completed_invocations") == 1
        and probe.get("execution_authorized") is False
        and probe.get("relaunch_authorized") is False
        and terminal.get("status") == "COMPLETE"
        and type(terminal.get("exit_code")) is int
        and terminal["exit_code"] == 0
        and terminal.get("research_fit_completed") is True
        and terminal.get("native_training_started") is False
    )
    # Exact consumed P0 receipts use TEST_accessed; preserve original bytes.
    # This grants observation only and cannot admit native training.
    p0_terminal = False
    for key, completed_status in (
        ("gc_p0_development_021", "COMPLETE_DEVELOPMENT_CONSUMED"),
        ("gc_p0_review_022", "COMPLETE_NO_REFIT_REVIEW_CONSUMED"),
    ):
        gate = work.get(key, {})
        exact_bound = (
            binding == {"path": gate.get("terminal_path"), "sha256": gate.get("terminal_sha256")}
            and gate.get("status") == completed_status
            and gate.get("completed_invocations") == 1
            and gate.get("execution_authorized") is False
            and gate.get("relaunch_authorized") is False
            and gate.get("test_authorized") is False
            and terminal.get("status") == "COMPLETE"
            and terminal.get("source_unchanged") is True
        )
        scope_closed = (
            gate.get("native_training_authorized") is False
            and terminal.get("research_fit_completed") is True
        ) if key == "gc_p0_development_021" else (
            gate.get("model_fit_authorized") is False
            and type(terminal.get("models_refitted")) is int
            and terminal["models_refitted"] == 0
        )
        p0_terminal |= exact_bound and scope_closed
    test_witness = terminal.get("TEST_accessed" if p0_terminal else
                                "test_accessed" if research_terminal else "test_data_used")
    replay_observation = completed_all_tf_replay_observation(policy, binding, terminal)
    if replay_observation is None:
        replay_observation = completed_technical_only_terminal_observation(policy, binding, terminal)
    if replay_observation is None:
        replay_observation = completed_matched_saved_qa_terminal_observation(policy, binding, terminal)
    source_witness = terminal.get("source_unchanged")
    if replay_observation is not None:
        out["latest_terminal_observation_witness"] = replay_observation
        source_witness = replay_observation["source_unchanged"]
        test_witness = replay_observation["test_data_used"]
    failed_without_test_witness = (
        type(terminal.get("exit_code")) is int
        and terminal["exit_code"] != 0
        and ("test_data_used" not in terminal or (
            terminal.get("status") == "FAILED_NO_ADMISSION"
            and terminal.get("test_data_used") is None
            and terminal.get("test_access_observation") == "unproved_after_failure"
        ))
    )
    if (type(terminal.get("exit_code")) is not int
            or terminal["exit_code"] != work["terminal_exit_code"]
            or source_witness is not work["source_unchanged_at_terminal"]
            or (test_witness is not False and not failed_without_test_witness)
            or ((research_terminal or p0_terminal) and "test_data_used" in terminal
                and terminal["test_data_used"] is not False)):
        raise ValueError("CURRENT_TERMINAL_STATE_MISMATCH")
    out["latest_terminal_receipt"] = terminal
    out["current_processes"] = _current_processes(repo)
    out["process_observation"] = "RUNNING" if out["current_processes"] else "NO_CURRENT_PYTHON_WORKLOAD_OBSERVED"
    if passage is not None or price_fact is not None:
        scope = passage["scope"] if passage is not None else price_fact["model_function"]
        out["next_run"] = {"decision": "BLOCKED", "scope": scope,
                           "run_authority": False, "blocked_reasons": ["handover_is_observation_only"]}
    else:
        legacy_readiness = next_run_readiness(repo)
        qualification_key = "native_twenty_step_qualification_20261123_001"
        active_qualification = qualification is not None and qualification_key in (
            work.get("active_stage"), work.get("current_research_id"))
        active_recovery = recovery_qualification_observation(repo, policy)
        active_performance = performance_qualification_observation(repo, policy)
        active_technical = prepared_technical_only_observation(repo, policy)
        active_preparation = None if active_qualification or active_technical is not None or active_recovery is not None else prepared_five_year_observation(repo, policy)
        if active_recovery is not None:
            out['legacy_native_campaign_readiness'] = {**legacy_readiness, 'scope':'legacy_native_entry_window_campaign'}
            out['next_run'] = active_recovery
        elif active_performance is not None:
            out["legacy_native_campaign_readiness"] = {**legacy_readiness,"scope":"legacy_native_entry_window_campaign"}
            out["next_run"] = active_performance
        elif active_technical is not None:
            out["legacy_native_campaign_readiness"] = {**legacy_readiness, "scope":"legacy_native_entry_window_campaign"}
            out["next_run"] = active_technical
        elif active_qualification:
            out["legacy_native_campaign_readiness"] = {
                **legacy_readiness, "scope": "legacy_native_entry_window_campaign",
            }
            out["next_run"] = {
                "decision": "BLOCKED", "scope": qualification_key, "run_authority": False,
                "blocked_reasons": (["qualification_requirements_open"] if qualification["open_steps"] else [])
                                   + ["current_plan_not_admitted"],
                "open_steps": qualification["open_steps"], "counts": qualification["counts"],
                "qualification_complete": qualification["qualification_complete"],
            }
        elif active_preparation is None:
            out["next_run"] = legacy_readiness
        else:
            out["legacy_native_campaign_readiness"] = {
                **legacy_readiness, "scope": "legacy_native_entry_window_campaign",
            }
            out["next_run"] = active_preparation
    if failed_without_test_witness:
        # Observe the genuine failed exit without inventing missing proof.
        # Even a separately ready native scope cannot pass this unknown.
        out["latest_terminal_evidence_gaps"] = [
            "test_data_used_field_missing" if "test_data_used" not in terminal
            else "test_data_used_unproved_after_failure"
        ]
        out["next_run"]["decision"] = "BLOCKED"
        out["next_run"]["blocked_reasons"] = [
            *out["next_run"]["blocked_reasons"],
            "latest_failed_terminal_test_isolation_unproven",
        ]
    if research_terminal and "source_unchanged" not in terminal:
        out["latest_terminal_evidence_gaps"] = ["source_unchanged_field_missing"]
        out["next_run"]["decision"] = "BLOCKED"
        out["next_run"]["blocked_reasons"] = [
            *out["next_run"]["blocked_reasons"],
            "latest_research_terminal_source_witness_missing",
        ]
    return out


def handover_view(status: dict[str, object]) -> dict[str, object]:
    """Present only current work; retain full validation in current_status.

    The durable project goal and dynamic Entry declaration are selected from
    the sole current policy without deriving authority from completed features.
    Historical scope/budget/input bindings remain there. Omission here never
    grants a launch or hides a terminal failure, gap, live workload or refusal.
    """
    out = {key: value for key, value in status.items() if key != "current_work"}
    work = status.get("current_work")
    if isinstance(work, dict):
        visible = (
            "current_activity", "active_stage", "current_research_id", "latest_terminal", "latest_terminal_role",
            "latest_terminal_evidence_scope", "latest_terminal_evidence_gaps",
            "pre_smoke_goal_preparation_complete", "full_benchmark_completed",
            "sampler_selected", "physical_native_preprocessing_complete",
            "native_training_coordinates_published", "training_started",
            "training_started_scope", "current_function_main_started",
            "gc_goal_status", "current_blocker", "project_goal", "active_readiness_generation",
        )
        out["current_work"] = {key: work[key] for key in visible if key in work}
        native = work.get("native_gc_rebuild_20261017")
        if isinstance(native, dict):
            out["current_work"]["native_gc_rebuild_20261017"] = {
                key: native[key] for key in (
                    "status", "physical_dataset_published",
                    "whole_physical_train_rows", "whole_physical_val_rows",
                    "physical_dataset_input_qualification_complete",
                    "compact_active_input_qualification_complete", "physical_dataset_qualification_scope",
                    "physical_dataset_normalization_complete", "training_started",
                    "native_training_admitted", "final_test_claim", "native_binding_gaps",
                ) if key in native
            }
            # Keep the phase and its admission refusals, not historical stage trees.
            dynamic = native.get("dynamic_m5_entry_implementation")
            if isinstance(dynamic, dict):
                out["current_work"]["native_gc_rebuild_20261017"]["dynamic_m5_entry_implementation"] = {
                    key: dynamic[key] for key in (
                        "status", "training_phase", "emission_scope", "query_domain_minutes",
                        "native_training_admitted", "training_started",
                        "candidate_quality_value_admitted", "exit_training_authorized",
                        "prior_fixed95_draft_execution_authorized", "test_data_used",
                        "known_remaining_native_source_gaps",
                    ) if key in dynamic
                }
        goal = work.get("restart_and_smoke_goal")
        if isinstance(goal, dict):
            out["current_work"]["restart_and_smoke_goal"] = {
                key: goal[key] for key in (
                    "status", "physical_reboot_executed",
                    "machine_wide_idle_writer_proof_complete",
                ) if key in goal
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--require-next-run", action="store_true")
    parser.add_argument("--native-window-policy", type=Path)
    parser.add_argument("--native-window-policy-file-sha256")
    args = parser.parse_args()
    if (args.native_window_policy is None) != (args.native_window_policy_file_sha256 is None):
        parser.error("--native-window-policy and --native-window-policy-file-sha256 are required together")
    if args.native_window_policy is not None and not args.require_next_run:
        parser.error("a native window requires --require-next-run")
    repo = Path(__file__).resolve().parents[1]
    if args.require_next_run:
        result = next_run_readiness(
            repo, native_window_policy=args.native_window_policy,
            native_window_policy_file_sha256=args.native_window_policy_file_sha256,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["decision"] == "READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES" else 78
    status = current_status(repo, source_only=args.source_only)
    identity = source_identity(repo)
    print(json.dumps(handover_view(status), indent=2))
    for key in SOURCE_IDENTITY_KEYS:
        print(f"{key}: {identity[key]}")
    if "qualification_review" in status:
        print("qualification_gate: " + status["qualification_review"]["decision"])
    if identity["unexpected_ignored_paths"]:
        print("unexpected_ignored_paths: " + json.dumps(identity["unexpected_ignored_paths"]))
    if args.source_only and str(identity["source_identity_gate"]).startswith("BLOCK"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
