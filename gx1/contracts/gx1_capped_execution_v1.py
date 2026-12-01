"""Fail-closed execution proofs for capped GX1 entry points.

The shell runner owns process containment and the telemetry guard. A Python
module that can allocate CUDA must nevertheless prove that it is already
inside that protected cgroup before it asks PyTorch about a device.
CPU audits additionally verify kernel-reported affinity and runner thread limits.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping


_MAX_MEMORY_BYTES = 20 * 1024**3
_MAX_AUDIT_MEMORY_BYTES = 4 * 1024**3
_MAX_SWAP_BYTES = 512 * 1024**2
_MAX_PIDS = 64
_LIMIT_ENV = {
    "memory": "GX1_CAPPED_MEMORY_BYTES",
    "swap": "GX1_CAPPED_SWAP_BYTES",
    "pids": "GX1_CAPPED_TASKS_MAX",
}
_LOCK_PROC_MAX_BYTES = 65536
_LOCK_MAX_ANCESTORS = 128
# Operator decision 2026-09-28: independent projects may run concurrently.
# Keep one CURRENT job and the same kernel/cgroup proof; never unlink a live lock.
_PROJECT_LOCK_FILENAME = "gx1-current-heavy-job.lock"


def _canonical_lock_state(*, required: bool) -> tuple[Path, os.stat_result | None]:
    user_id = os.getuid()
    if os.geteuid() != user_id:
        raise ValueError("real and effective UID differ")
    runtime = Path(f"/run/user/{user_id}")
    for directory in (Path("/"), Path("/run"), Path("/run/user"), runtime):
        metadata = directory.lstat()
        expected_uid = user_id if directory == runtime else 0
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != expected_uid
            or metadata.st_mode & 0o7022
            or (directory == runtime and stat.S_IMODE(metadata.st_mode) != 0o700)
        ):
            raise ValueError(f"unsafe canonical lock directory: {directory}")
    lock_path = runtime / _PROJECT_LOCK_FILENAME
    try:
        metadata = lock_path.lstat()
    except FileNotFoundError:
        if required:
            raise
        return lock_path, None
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != user_id
        or metadata.st_mode & 0o7022
        or metadata.st_nlink != 1
    ):
        raise ValueError("unsafe canonical lock file")
    return lock_path, metadata


def canonical_heavy_job_lock_path() -> Path:
    """Use CURRENT's protected per-UID lock, never ambient XDG or /tmp."""

    try:
        return _canonical_lock_state(required=False)[0]
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"[GX1_CAPPED_LOCK_PATH_INVALID] {exc}") from exc


def _read_lock_proc(path: Path) -> bytes:
    with path.open("rb") as stream:
        contents = stream.read(_LOCK_PROC_MAX_BYTES + 1)
    if len(contents) > _LOCK_PROC_MAX_BYTES:
        raise ValueError(f"oversized kernel lock metadata: {path}")
    return contents


def _canonical_runner_process(process_dir: Path, runner_path: Path) -> bool:
    executable = Path(os.readlink(process_dir / "exe"))
    if executable != Path("/bin/bash").resolve(strict=True):
        return False
    command = _read_lock_proc(process_dir / "cmdline")
    if not command.endswith(b"\0"):
        raise ValueError("unterminated runner command line")
    arguments = [os.fsdecode(value) for value in command[:-1].split(b"\0")]
    argument_index = 1
    while argument_index < len(arguments):
        argument = arguments[argument_index]
        if argument == "--":
            argument_index += 1
            break
        if argument in {"--noprofile", "--norc"} or re.fullmatch(r"-[euxv]+", argument):
            argument_index += 1
            continue
        if argument.startswith(("-", "+")):
            return False
        break
    if argument_index >= len(arguments) or not arguments[argument_index]:
        return False
    script = Path(arguments[argument_index])
    relative_operand = not script.is_absolute()
    if relative_operand:
        script = Path(os.readlink(process_dir / "cwd")) / script
    try:
        return script.resolve(strict=True) == runner_path
    except FileNotFoundError:
        if not relative_operand or script.name == runner_path.name:
            raise
        descriptor = process_dir / "fd/255"
        opened = descriptor.stat()
        target = Path(os.readlink(descriptor))
        if not stat.S_ISREG(opened.st_mode) or not target.is_absolute():
            raise ValueError("missing wrapper operand has no regular Bash script witness")
        resolved_target = target.resolve(strict=True)
        target_metadata = resolved_target.stat()
        runner_metadata = runner_path.stat()
        opened_identity = (opened.st_dev, opened.st_ino)
        if (
            resolved_target.name != script.name
            or resolved_target == runner_path
            or (target_metadata.st_dev, target_metadata.st_ino) != opened_identity
            or (runner_metadata.st_dev, runner_metadata.st_ino) == opened_identity
        ):
            raise ValueError("missing wrapper operand has ambiguous Bash script identity")
        return False


@dataclass(frozen=True)
class _LockProcess:
    pid: int
    parent_pid: int
    start_ticks: int
    user_ids: tuple[int, ...]
    cgroup: str
    canonical_runner: bool


def _lock_process(process_pid: int, runner_path: Path) -> _LockProcess:
    process_dir = Path(f"/proc/{process_pid}")
    process_stat = _read_lock_proc(process_dir / "stat")
    stat_head, stat_tail = process_stat.rsplit(b")", 1)
    fields = stat_tail.split()
    if (
        stat_head.split(b"(", 1)[0].strip() != str(process_pid).encode("ascii")
        or len(fields) < 20
        or fields[0] in {b"Z", b"X", b"x"}
        or not fields[1].isdigit()
        or not fields[19].isdigit()
    ):
        raise ValueError("invalid ancestor process identity")
    user_lines = [
        line.split()[1:]
        for line in _read_lock_proc(process_dir / "status").splitlines()
        if line.startswith(b"Uid:")
    ]
    if len(user_lines) != 1 or len(user_lines[0]) != 4 or any(
        not value.isdigit() for value in user_lines[0]
    ):
        raise ValueError("invalid ancestor UID metadata")
    user_ids = tuple(int(value) for value in user_lines[0])
    cgroup_lines = _read_lock_proc(process_dir / "cgroup").decode("utf-8").splitlines()
    unified = [line[3:] for line in cgroup_lines if line.startswith("0::")]
    if len(unified) != 1 or not unified[0].startswith("/") or (
        unified[0] != "/"
        and any(part in {"", ".", ".."} for part in unified[0].split("/")[1:])
    ):
        raise ValueError("invalid ancestor cgroup metadata")
    return _LockProcess(
        pid=process_pid,
        parent_pid=int(fields[1]),
        start_ticks=int(fields[19]),
        user_ids=user_ids,
        cgroup=unified[0],
        canonical_runner=(
            user_ids == (os.getuid(),) * 4
            and _canonical_runner_process(process_dir, runner_path)
        ),
    )


def _lock_file_identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev, metadata.st_ino, metadata.st_mode,
        metadata.st_uid, metadata.st_gid, metadata.st_nlink,
    )


def _require_owner_lock_descriptor(owner_pid: int, metadata: os.stat_result) -> None:
    descriptor = Path(f"/proc/{owner_pid}/fd/9")
    if _lock_file_identity(descriptor.stat()) != _lock_file_identity(metadata):
        raise ValueError("ancestor FD9 does not identify the canonical lock")
    lines = _read_lock_proc(Path(f"/proc/{owner_pid}/fdinfo/9")).decode("ascii").splitlines()
    inode_fields = [line.split()[1:] for line in lines if line.startswith("ino:")]
    flag_fields = [line.split()[1:] for line in lines if line.startswith("flags:")]
    lock_fields = [line.split() for line in lines if line.startswith("lock:")]
    if inode_fields != [[str(metadata.st_ino)]] or len(flag_fields) != 1 or (
        len(flag_fields[0]) != 1
        or not re.fullmatch(r"[0-7]+", flag_fields[0][0])
        or int(flag_fields[0][0], 8) & os.O_ACCMODE not in {os.O_WRONLY, os.O_RDWR}
    ):
        raise ValueError("invalid ancestor FD9 metadata")
    if len(lock_fields) != 1:
        raise ValueError("ancestor FD9 has no unique kernel lock")
    fields = lock_fields[0]
    if (
        len(fields) != 9
        or not re.fullmatch(r"[0-9]+:", fields[1])
        or fields[2:5] != ["FLOCK", "ADVISORY", "WRITE"]
        or not fields[5].isdigit()
        or fields[7:] != ["0", "EOF"]
        or not re.fullmatch(r"[0-9a-fA-F]+:[0-9a-fA-F]+:[0-9]+", fields[6])
    ):
        raise ValueError("ancestor FD9 lacks an exclusive whole-file FLOCK")
    device_major, device_minor, inode = fields[6].split(":")
    if (
        os.makedev(int(device_major, 16), int(device_minor, 16)) != metadata.st_dev
        or int(inode) != metadata.st_ino
        or _lock_file_identity(descriptor.stat()) != _lock_file_identity(metadata)
    ):
        raise ValueError("ancestor FLOCK identity changed or differs")


def require_capped_lock_ancestry() -> dict[str, Any]:
    """Prove a stable outer runner holds FD9 above one actual descendant scope.

    This kernel snapshot does not rely on inherited descriptors or environment
    markers. A FLOCK PID of zero is valid; the descriptor's process is the owner
    witness. Same-UID source and the host proc/mount namespace remain trusted.
    """

    try:
        lock_path, metadata = _canonical_lock_state(required=True)
        if metadata is None:
            raise ValueError("missing canonical lock")
        runner_path = Path(__file__).resolve().parents[2] / "scripts/gx1_capped_run.sh"
        runner_path = runner_path.resolve(strict=True)
        ancestors: list[_LockProcess] = []
        seen_pids: set[int] = set()
        process_pid = os.getpid()
        while process_pid:
            if process_pid in seen_pids or len(ancestors) >= _LOCK_MAX_ANCESTORS:
                raise ValueError("cyclic or excessive process ancestry")
            seen_pids.add(process_pid)
            ancestor = _lock_process(process_pid, runner_path)
            ancestors.append(ancestor)
            if process_pid == 1:
                if ancestor.parent_pid != 0:
                    raise ValueError("invalid init ancestry")
                break
            if ancestor.parent_pid <= 0 or ancestor.start_ticks <= 0:
                raise ValueError("incomplete process ancestry")
            process_pid = ancestor.parent_pid
        owners = [index for index, ancestor in enumerate(ancestors) if ancestor.canonical_runner]
        if not owners or owners[-1] == 0:
            raise ValueError("no outer canonical runner ancestor")
        owner_index = owners[-1]
        owner = ancestors[owner_index]
        scope = ancestors[0].cgroup
        if (
            not scope.endswith(".scope")
            or owner.cgroup == scope
            or any(
                ancestor.cgroup != scope or ancestor.user_ids != owner.user_ids
                for ancestor in ancestors[:owner_index]
            )
        ):
            raise ValueError("outer runner must precede exactly one descendant scope")
        _require_owner_lock_descriptor(owner.pid, metadata)
        for ancestor in reversed(ancestors):
            if _lock_process(ancestor.pid, runner_path) != ancestor:
                raise ValueError("process ancestry changed during lock proof")
        checked_path, checked_metadata = _canonical_lock_state(required=True)
        if (
            checked_path != lock_path
            or checked_metadata is None
            or _lock_file_identity(checked_metadata) != _lock_file_identity(metadata)
        ):
            raise ValueError("canonical lock changed during ancestry proof")
        _require_owner_lock_descriptor(owner.pid, metadata)
        if _lock_process(owner.pid, runner_path) != owner:
            raise ValueError("lock owner changed during descriptor recheck")
        return {
            "lock_path": str(lock_path),
            "lock_device": metadata.st_dev,
            "lock_inode": metadata.st_ino,
            "owner_pid": owner.pid,
            "owner_start_ticks": owner.start_ticks,
            "scope": scope,
        }
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"[GX1_CAPPED_LOCK_PROOF_INVALID] {exc}") from exc


def _require_capped_cgroup_limits(
    *,
    environ: Mapping[str, str],
    read_text: Callable[[Path], str] | None,
    max_memory_bytes: int,
    error_prefix: str,
    max_pids: int = _MAX_PIDS,
) -> dict[str, Any]:
    """Match finite runner declarations to the current cgroup's hard limits."""

    expected: dict[str, int] = {}
    for label, name in _LIMIT_ENV.items():
        raw = str(environ.get(name) or "")
        if not raw.isascii() or not raw.isdigit() or int(raw) <= 0:
            raise RuntimeError(f"[{error_prefix}_ENV_PROOF_INVALID] field={name}")
        expected[label] = int(raw)
    if (
        expected["memory"] > max_memory_bytes
        or expected["swap"] > _MAX_SWAP_BYTES
        or expected["pids"] > max_pids
    ):
        raise RuntimeError(f"[{error_prefix}_ENV_LIMIT_EXCEEDED]")

    reader = read_text or (lambda path: path.read_text(encoding="utf-8"))
    try:
        cgroup_lines = str(reader(Path("/proc/self/cgroup"))).splitlines()
    except Exception as exc:
        raise RuntimeError(f"[{error_prefix}_CGROUP_PATH_UNAVAILABLE]") from exc
    unified = [
        line.split(":", 2)[2]
        for line in cgroup_lines
        if len(line.split(":", 2)) == 3
        and line.split(":", 2)[0] == "0"
        and line.split(":", 2)[1] == ""
    ]
    if len(unified) != 1 or not unified[0].startswith("/"):
        raise RuntimeError(f"[{error_prefix}_CGROUP_PATH_INVALID]")
    relative_parts = Path(unified[0]).parts[1:]
    if (
        not relative_parts
        or not relative_parts[-1].endswith(".scope")
        or any(part in {"", ".", ".."} for part in relative_parts)
    ):
        raise RuntimeError(f"[{error_prefix}_CGROUP_PATH_INVALID]")
    cgroup_dir = Path("/sys/fs/cgroup").joinpath(*relative_parts)

    def _read_limit(name: str) -> int:
        try:
            raw = str(reader(cgroup_dir / name)).strip()
        except Exception as exc:
            raise RuntimeError(
                f"[{error_prefix}_CGROUP_LIMIT_UNAVAILABLE] field={name}"
            ) from exc
        if not raw.isascii() or not raw.isdigit() or int(raw) <= 0:
            raise RuntimeError(
                f"[{error_prefix}_CGROUP_LIMIT_INVALID] field={name}"
            )
        return int(raw)

    actual = {
        "memory_max": _read_limit("memory.max"),
        "memory_high": _read_limit("memory.high"),
        "swap": _read_limit("memory.swap.max"),
        "pids": _read_limit("pids.max"),
    }
    if (
        actual["memory_max"] > max_memory_bytes
        or actual["memory_high"] > max_memory_bytes
        or actual["swap"] > _MAX_SWAP_BYTES
        or actual["pids"] > max_pids
    ):
        raise RuntimeError(f"[{error_prefix}_CGROUP_ACTUAL_LIMIT_EXCEEDED]")
    if (
        actual["memory_max"] != expected["memory"]
        or actual["memory_high"] != expected["memory"]
        or actual["swap"] != expected["swap"]
        or actual["pids"] != expected["pids"]
    ):
        raise RuntimeError(f"[{error_prefix}_CGROUP_ENV_ACTUAL_MISMATCH]")
    return {"cgroup_path": str(cgroup_dir), **actual}


def require_guarded_cuda_trainer_execution() -> dict[str, Any]:
    """Verify the existing canonical trainer's 20G/512M/128-task scope."""
    required = {
        "GX1_CAPPED_CLASS": "trainer", "GX1_CUDA_PRODUCER_GUARD": "false",
        "GX1_TRAINER_DEVICE": "cuda", "GX1_TRAINER_EXECUTION_MODE": "canonical",
        "GX1_CAPPED_MEMORY_BYTES": str(20 * 1024**3),
        "GX1_CAPPED_SWAP_BYTES": str(512 * 1024**2),
        "GX1_CAPPED_TASKS_MAX": "128",
    }
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        required[name] = "8"
    for name in ("ARROW_NUM_THREADS", "POLARS_MAX_THREADS"):
        required[name] = "1"
    for name, expected in required.items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"[GX1_CUDA_TRAINER_ENV_INVALID] field={name}")
    if os.sched_getaffinity(0) != set(range(19)):
        raise RuntimeError("[GX1_CUDA_TRAINER_AFFINITY_INVALID]")
    proof = _require_capped_cgroup_limits(
        environ=os.environ, read_text=None, max_memory_bytes=_MAX_MEMORY_BYTES,
        max_pids=128, error_prefix="GX1_CUDA_TRAINER",
    )
    return {**proof, "lock": require_capped_lock_ancestry()}


def require_guarded_cuda_producer_execution(
    *,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> dict[str, Any]:
    """Prove a CUDA evaluator is in the runner's guarded producer scope."""

    env = os.environ if environ is None else environ
    required_exact = {
        "GX1_CAPPED_CLASS": "producer",
        "GX1_CUDA_PRODUCER_GUARD": "true",
        "GX1_TRAINER_DEVICE": "cuda",
        "GX1_TRAINER_EXECUTION_MODE": "cuda_producer",
    }
    for name, expected_value in required_exact.items():
        if str(env.get(name) or "") != expected_value:
            raise RuntimeError(f"[GX1_CUDA_PRODUCER_{name}_INVALID]")
    proof = _require_capped_cgroup_limits(
        environ=env,
        read_text=read_text,
        max_memory_bytes=_MAX_MEMORY_BYTES,
        error_prefix="GX1_CUDA_PRODUCER",
    )
    return {
        "class": "producer",
        "execution_mode": "cuda_producer",
        **proof,
    }


def require_capped_cpu_audit_execution(
    *,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> dict[str, Any]:
    """Prove the audit scope and process leader's kernel-reported CPU affinity.

    This is a boundary snapshot, not an ongoing watchdog or library-thread
    introspection. The caller still owns CPU-only model execution, deterministic
    FP32 and Torch thread configuration. No model or device API is imported.
    """

    env = os.environ if environ is None else environ
    required_exact = {
        "GX1_CAPPED_CLASS": "audit",
        "GX1_CUDA_PRODUCER_GUARD": "false",
        "GX1_TRAINER_DEVICE": "",
        "GX1_TRAINER_EXECUTION_MODE": "canonical",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "ARROW_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "1",
    }
    for name, expected_value in required_exact.items():
        if env.get(name) != expected_value:
            raise RuntimeError(f"[GX1_CPU_AUDIT_{name}_INVALID]")
    reader = read_text or (lambda path: path.read_text(encoding="utf-8"))
    proof = _require_capped_cgroup_limits(
        environ=env,
        read_text=reader,
        max_memory_bytes=_MAX_AUDIT_MEMORY_BYTES,
        error_prefix="GX1_CPU_AUDIT",
    )
    try:
        status_lines = str(reader(Path("/proc/self/status"))).splitlines()
    except Exception as exc:
        raise RuntimeError("[GX1_CPU_AUDIT_AFFINITY_UNAVAILABLE]") from exc
    allowed_lists = [
        line.split(":", 1)[1].strip()
        for line in status_lines
        if line.startswith("Cpus_allowed_list:")
    ]
    if len(allowed_lists) != 1 or not allowed_lists[0]:
        raise RuntimeError("[GX1_CPU_AUDIT_AFFINITY_INVALID]")
    allowed_cpus: list[int] = []
    for interval in allowed_lists[0].split(","):
        bounds = interval.split("-")
        if len(bounds) not in (1, 2) or any(
            len(bound) != 1 or bound not in "01234567" for bound in bounds
        ):
            raise RuntimeError("[GX1_CPU_AUDIT_AFFINITY_INVALID]")
        first, last = int(bounds[0]), int(bounds[-1])
        if first > last or (allowed_cpus and first <= allowed_cpus[-1]):
            raise RuntimeError("[GX1_CPU_AUDIT_AFFINITY_INVALID]")
        allowed_cpus.extend(range(first, last + 1))
    return {
        "class": "audit",
        "execution_mode": "cpu_audit",
        **proof,
        "cpu_affinity": allowed_cpus,
        "numerical_threads": 1,
    }



def require_capped_cpu_research_producer_execution(
    *,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> dict[str, Any]:
    """Prove the one bounded CPU market-state research-fit scope.

    This grants no model or data authority. The caller must additionally bind
    its exact one-use plan and policy before reading payloads or fitting.
    """
    env = os.environ if environ is None else environ
    memory = 12 * 1024**3
    swap = 512 * 1024**2
    required = {
        "GX1_CAPPED_CLASS": "producer",
        "GX1_CUDA_PRODUCER_GUARD": "false",
        "GX1_TRAINER_DEVICE": "",
        "GX1_TRAINER_EXECUTION_MODE": "canonical",
        "GX1_CAPPED_MEMORY_BYTES": str(memory),
        "GX1_CAPPED_SWAP_BYTES": str(swap),
        "GX1_CAPPED_TASKS_MAX": "64",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "ARROW_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "1",
    }
    for name, expected in required.items():
        if env.get(name) != expected:
            raise RuntimeError(f"[GX1_CPU_RESEARCH_{name}_INVALID]")
    reader = read_text or (lambda path: path.read_text(encoding="utf-8"))
    proof = _require_capped_cgroup_limits(
        environ=env, read_text=reader, max_memory_bytes=memory,
        max_pids=64, error_prefix="GX1_CPU_RESEARCH",
    )
    if (proof["memory_max"] != memory or proof["memory_high"] != memory
            or proof["swap"] != swap or proof["pids"] != 64):
        raise RuntimeError("[GX1_CPU_RESEARCH_EXACT_LIMITS]")
    try:
        status = str(reader(Path("/proc/self/status"))).splitlines()
    except Exception as exc:
        raise RuntimeError("[GX1_CPU_RESEARCH_AFFINITY_UNAVAILABLE]") from exc
    allowed = [line.split(":", 1)[1].strip() for line in status
               if line.startswith("Cpus_allowed_list:")]
    if allowed != ["0-7"]:
        raise RuntimeError("[GX1_CPU_RESEARCH_AFFINITY_INVALID]")
    return {
        "class": "producer", "execution_mode": "cpu_research",
        **proof, "cpu_affinity": list(range(8)), "numerical_threads": 1,
        "lock": require_capped_lock_ancestry(),
    }



def require_native_future_state_cpu_mechanics_execution(
    *,
    plan_sha256: str,
    lane: str,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> dict[str, Any]:
    """Exact private CPU technical mode, never general native training authority.

    The canonical qualifier additionally verifies its frozen recipe, source,
    target/head/prior identities and one-use policy before any optimizer work.
    The runner authenticates only the fixed plan path, SHA, CLI and lane, then
    enforces the existing CPU scope plus a 900-second hard process deadline.
    """
    env = os.environ if environ is None else environ
    if not isinstance(plan_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_CPU_MECHANICS_PLAN_SHA256_INVALID]")
    if lane not in ("continuous", "replay") or type(lane) is not str:
        raise RuntimeError("[GX1_NATIVE_CPU_MECHANICS_LANE_INVALID]")
    expected = {
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "true",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": lane,
    }
    for name, value in expected.items():
        if env.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_CPU_MECHANICS_{name}_INVALID]")
    proof = require_capped_cpu_research_producer_execution(environ=env, read_text=read_text)
    plan_path = Path(__file__).resolve().parents[2] / (
        "configs/research/NATIVE_M5_FUTURE_STATE_CPU_MECHANICS_20261121_001.json"
    )
    return {**proof, "execution_mode": "native_future_state_cpu_mechanics",
            "technical_only": True, "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "lane": lane, "outer_seconds": 900, "kill_after_seconds": 10}



def require_native_future_state_cuda_qualification_execution(
    *, plan_sha256: str, lane: str,
) -> dict[str, Any]:
    """Exact one-use CUDA qualification inside the unchanged canonical trainer guard.

    The qualifier separately authenticates the recipe, runtime, input identities
    and closed one-use policy. This proof grants no main-fit or producer route.
    """
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_CUDA_QUALIFICATION_PLAN_SHA256_INVALID]")
    if type(lane) is not str or lane not in ("continuous", "replay", "initial"):
        raise RuntimeError("[GX1_NATIVE_CUDA_QUALIFICATION_LANE_INVALID]")
    seconds = 5400 if lane == "initial" else 1800
    expected = {
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "true",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": lane,
        "GX1_TRAINER_MAX_WALL_SECONDS": str(seconds),
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": str(seconds),
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_CUDA_QUALIFICATION_{name}_INVALID]")
    proof = require_guarded_cuda_trainer_execution()
    root = Path("/home/andre2/GX1_RUNS")
    basename = ("NATIVE_M5_FUTURE_STATE_CUDA_INITIAL_20261121_001" if lane == "initial"
                else "NATIVE_M5_FUTURE_STATE_CUDA_MECHANICS_20261121_001")
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = root / basename if lane == "initial" else root / basename / lane
    return {**proof, "class": "trainer", "execution_mode": "canonical", "technical_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256}, "plan_path": str(plan_path),
            "output_root": str(output_root), "lane": lane, "outer_seconds": seconds,
            "internal_seconds": seconds - 30, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


_NATIVE_FUTURE_STATE_GUARD_PARENT_COMMIT = 'c1cd096cfde51719bb1ba5bbd9036864526081df'
_NATIVE_FUTURE_STATE_GUARD_PARENT_HASHES = {
    'gx1/contracts/gx1_capped_execution_v1.py': '31d3d805cd368b2f4e6ea379e266fc30f82a1bf3ede127e147f91a7de4c9172d',
    'scripts/gx1_capped_run.sh': 'fa8326946291ba324e30848cb169380411ddf1c1ba964afc4bf82fcf999c32fb',
}

_NATIVE_FUTURE_STATE_GUARD_SHELL_ADDITIONS = (('TRAINER_MAX_WALL_SECONDS=7200\n', 'before', '# BEGIN GX1 FUTURE LEAF ROUTES 20261121 STATE\nNATIVE_FUTURE_STATE_THROUGHPUT_MODULE=gx1.audit.measure_native_future_state_throughput_v1\nNATIVE_FUTURE_STATE_TRAINING_MODULE=gx1.audit.native_future_state_training_v1\nNATIVE_FUTURE_STATE_THROUGHPUT=false\nNATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256=\nNATIVE_FUTURE_STATE_TRAINING=false\nNATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256=\nNATIVE_FUTURE_STATE_TRAINING_LANE=\n# END GX1 FUTURE LEAF ROUTES 20261121 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 FUTURE LEAF ROUTES 20261121 MATCHERS\nmatches_bound_native_future_state_throughput() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_FUTURE_STATE_THROUGHPUT_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nmatches_bound_native_future_state_training() {\n  local expected_plan\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_FUTURE_STATE_TRAINING_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ && "$6" == --lane ]] || return 1\n  case "$7" in\n    joint|joint_replay|m5_primary|m5_primary_replay)\n      expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_PAIRED_LEARNING_20261121_001.json" ;;\n    main) expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_ONE_EPOCH_20261121_001.json" ;;\n    recovery_probe) expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_RECOVERY_PROBE_20261121_001.json" ;;\n    main_resume) expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_ONE_EPOCH_RESUME_20261121_001.json" ;;\n    *) return 1 ;;\n  esac\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_future_state_leaf() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: native future-state leaf requires exact canonical trainer scope" >&2\n    exit 75\n  }\n  local future_leaf_output future_leaf_seconds future_leaf_kind\n  if [[ "${3:-}" == "$NATIVE_FUTURE_STATE_THROUGHPUT_MODULE" ]] \\\n    && matches_bound_native_future_state_throughput "$@"; then\n    future_leaf_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003\n    future_leaf_seconds=1800\n    future_leaf_kind=throughput\n  elif [[ "${3:-}" == "$NATIVE_FUTURE_STATE_TRAINING_MODULE" ]] \\\n    && matches_bound_native_future_state_training "$@"; then\n    future_leaf_kind=training\n    case "$7" in\n      joint|m5_primary) future_leaf_seconds=5400 ;;\n      joint_replay|m5_primary_replay|recovery_probe) future_leaf_seconds=1800 ;;\n      main|main_resume) future_leaf_seconds=12000 ;;\n    esac\n    case "$7" in\n      main) future_leaf_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_ONE_EPOCH_20261121_001 ;;\n      recovery_probe) future_leaf_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_RECOVERY_PROBE_20261121_001 ;;\n      main_resume) future_leaf_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_ONE_EPOCH_RESUME_20261121_001 ;;\n      *) future_leaf_output="/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_PAIRED_LEARNING_20261121_001/$7" ;;\n    esac\n  else\n    echo "FATAL: native future-state leaf CLI/plan is not exactly bound" >&2\n    exit 75\n  fi\n  [[ ! -e "$future_leaf_output" && ! -L "$future_leaf_output" \\\n    && -d "${future_leaf_output%/*}" && ! -L "${future_leaf_output%/*}" \\\n    && "$(readlink -f "${future_leaf_output%/*}")" == "${future_leaf_output%/*}" ]] || {\n    echo "FATAL: native future-state leaf output/guard-log parent is not fresh canonical scope" >&2\n    exit 75\n  }\n  if [[ "$future_leaf_kind" == throughput ]]; then\n    NATIVE_FUTURE_STATE_THROUGHPUT=true\n    NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256="$5"\n  else\n    NATIVE_FUTURE_STATE_TRAINING=true\n    NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256="$5"\n    NATIVE_FUTURE_STATE_TRAINING_LANE="$7"\n  fi\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$future_leaf_output"\n  TRAINER_MAX_WALL_SECONDS="$future_leaf_seconds"\n  TRAINER_MODEL_MAX_WALL_SECONDS="$future_leaf_seconds"\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=300\n  TRAINER_GPU_MAX_POWER_DRAW_W=310\n  TRAINER_GPU_MAX_CORE_TEMP_C=85\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n}\n# END GX1 FUTURE LEAF ROUTES 20261121 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 FUTURE LEAF ROUTES 20261121 DISPATCH\n  local future_leaf_arg future_leaf_reference=false\n  for future_leaf_arg in "$@"; do\n    case "$future_leaf_arg" in\n      "$NATIVE_FUTURE_STATE_THROUGHPUT_MODULE"|"$NATIVE_FUTURE_STATE_TRAINING_MODULE"|*/gx1/audit/measure_native_future_state_throughput_v1.py|*/gx1/audit/native_future_state_training_v1.py|gx1/audit/measure_native_future_state_throughput_v1.py|gx1/audit/native_future_state_training_v1.py)\n        future_leaf_reference=true ;;\n    esac\n  done\n  if [[ "$future_leaf_reference" == true ]]; then\n    configure_native_future_state_leaf "$@"\n    return\n  fi\n# END GX1 FUTURE LEAF ROUTES 20261121 DISPATCH\n'), ('  if [[ "$NATIVE_FUTURE_STATE_CUDA_QUALIFICATION" == true ]]; then\n', 'before', '# BEGIN GX1 FUTURE LEAF ROUTES 20261121 NESTED\n  [[ "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == "$NATIVE_FUTURE_STATE_THROUGHPUT" \\\n    && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == "$NATIVE_FUTURE_STATE_TRAINING" ]] || {\n    echo "FATAL: nested native future-state leaf mode differs from parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_FUTURE_STATE_THROUGHPUT" == true || "$NATIVE_FUTURE_STATE_TRAINING" == true ]]; then\n    [[ "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" == "$NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" == "$NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" == "$NATIVE_FUTURE_STATE_TRAINING_LANE" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == "$TRAINER_MAX_WALL_SECONDS" \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == "$TRAINER_MODEL_MAX_WALL_SECONDS" \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 300 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 310 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 85 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 ]] || {\n      echo "FATAL: nested native future-state leaf plan/deadline/hardware differs from parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 FUTURE LEAF ROUTES 20261121 NESTED\n'), ('  --setenv=GX1_POWER_BENCHMARK_SCOPE_JSON="$POWER_BENCHMARK_SCOPE_JSON" \\\n', 'before', '  --setenv=GX1_NATIVE_FUTURE_STATE_THROUGHPUT="$NATIVE_FUTURE_STATE_THROUGHPUT" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256="$NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_TRAINING="$NATIVE_FUTURE_STATE_TRAINING" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256="$NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_TRAINING_LANE="$NATIVE_FUTURE_STATE_TRAINING_LANE" \\\n'))


_NATIVE_FUTURE_STATE_BIAS_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 STATE\n', 'before', '# BEGIN GX1 FROZEN BIAS ROUTE 20261122 STATE\nNATIVE_FUTURE_STATE_BIAS_FROZEN_MODULE=gx1.audit.diagnose_native_future_state_bias_v1\nNATIVE_FUTURE_STATE_BIAS_FROZEN=false\nNATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256=\n# END GX1 FROZEN BIAS ROUTE 20261122 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 FROZEN BIAS ROUTE 20261122 MATCHERS\nmatches_bound_native_future_state_bias_frozen() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_BIAS_FROZEN_20261122_001.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_FUTURE_STATE_BIAS_FROZEN_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_future_state_bias_frozen() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: frozen bias diagnosis requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_future_state_bias_frozen "$@" || {\n    echo "FATAL: frozen bias diagnosis CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local frozen_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_BIAS_FROZEN_20261122_001\n  [[ ! -e "$frozen_output" && ! -L "$frozen_output" \\\n    && -d "${frozen_output%/*}" && ! -L "${frozen_output%/*}" \\\n    && "$(readlink -f "${frozen_output%/*}")" == "${frozen_output%/*}" ]] || {\n    echo "FATAL: frozen bias output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_FUTURE_STATE_BIAS_FROZEN=true\n  NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$frozen_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3600\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=300\n  TRAINER_GPU_MAX_POWER_DRAW_W=310\n  TRAINER_GPU_MAX_CORE_TEMP_C=85\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n}\n# END GX1 FROZEN BIAS ROUTE 20261122 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 FROZEN BIAS ROUTE 20261122 DISPATCH\n  local frozen_bias_arg frozen_bias_reference=false\n  for frozen_bias_arg in "$@"; do\n    case "$frozen_bias_arg" in\n      "$NATIVE_FUTURE_STATE_BIAS_FROZEN_MODULE"|*/gx1/audit/diagnose_native_future_state_bias_v1.py|gx1/audit/diagnose_native_future_state_bias_v1.py)\n        frozen_bias_reference=true ;;\n    esac\n  done\n  if [[ "$frozen_bias_reference" == true ]]; then\n    configure_native_future_state_bias_frozen "$@"\n    return\n  fi\n# END GX1 FROZEN BIAS ROUTE 20261122 DISPATCH\n'), ('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 NESTED\n', 'before', '# BEGIN GX1 FROZEN BIAS ROUTE 20261122 NESTED\n  [[ "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == "$NATIVE_FUTURE_STATE_BIAS_FROZEN" ]] || {\n    echo "FATAL: nested frozen bias mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_FUTURE_STATE_BIAS_FROZEN" == true ]]; then\n    [[ "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" == "$NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 300 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 310 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 85 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 ]] || {\n      echo "FATAL: nested frozen bias plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 FROZEN BIAS ROUTE 20261122 NESTED\n'), ('  --setenv=GX1_NATIVE_FUTURE_STATE_THROUGHPUT="$NATIVE_FUTURE_STATE_THROUGHPUT" \\\n', 'before', '  --setenv=GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN="$NATIVE_FUTURE_STATE_BIAS_FROZEN" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256="$NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256" \\\n'))


_NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 STATE\n', 'before', '# BEGIN GX1 BIAS SUFFIX ROUTE 20261122 003 STATE\nNATIVE_FUTURE_STATE_BIAS_SUFFIX_MODULE=gx1.audit.diagnose_native_future_state_bias_suffix_v1\nNATIVE_FUTURE_STATE_BIAS_SUFFIX=false\nNATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256=\n# END GX1 BIAS SUFFIX ROUTE 20261122 003 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 BIAS SUFFIX ROUTE 20261122 003 MATCHERS\nmatches_bound_native_future_state_bias_suffix() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_BIAS_SUFFIX_ORDER_20261122_003.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_FUTURE_STATE_BIAS_SUFFIX_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_future_state_bias_suffix() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: bias suffix order study requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_future_state_bias_suffix "$@" || {\n    echo "FATAL: bias suffix order study CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local suffix_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_BIAS_SUFFIX_ORDER_20261122_003\n  [[ ! -e "$suffix_output" && ! -L "$suffix_output" \\\n    && -d "${suffix_output%/*}" && ! -L "${suffix_output%/*}" \\\n    && "$(readlink -f "${suffix_output%/*}")" == "${suffix_output%/*}" ]] || {\n    echo "FATAL: bias suffix output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_FUTURE_STATE_BIAS_SUFFIX=true\n  NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$suffix_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n}\n# END GX1 BIAS SUFFIX ROUTE 20261122 003 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 BIAS SUFFIX ROUTE 20261122 003 DISPATCH\n  local frozen_bias_arg frozen_bias_reference=false\n  for frozen_bias_arg in "$@"; do\n    case "$frozen_bias_arg" in\n      "$NATIVE_FUTURE_STATE_BIAS_SUFFIX_MODULE"|*/gx1/audit/diagnose_native_future_state_bias_suffix_v1.py|gx1/audit/diagnose_native_future_state_bias_suffix_v1.py)\n        frozen_bias_reference=true ;;\n    esac\n  done\n  if [[ "$frozen_bias_reference" == true ]]; then\n    configure_native_future_state_bias_suffix "$@"\n    return\n  fi\n# END GX1 BIAS SUFFIX ROUTE 20261122 003 DISPATCH\n'), ('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 NESTED\n', 'before', '# BEGIN GX1 BIAS SUFFIX ROUTE 20261122 003 NESTED\n  [[ "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == "$NATIVE_FUTURE_STATE_BIAS_SUFFIX" ]] || {\n    echo "FATAL: nested bias suffix mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_FUTURE_STATE_BIAS_SUFFIX" == true ]]; then\n    [[ "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" == "$NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 3570 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested bias suffix plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 BIAS SUFFIX ROUTE 20261122 003 NESTED\n'), ('  --setenv=GX1_NATIVE_FUTURE_STATE_THROUGHPUT="$NATIVE_FUTURE_STATE_THROUGHPUT" \\\n', 'before', '  --setenv=GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX="$NATIVE_FUTURE_STATE_BIAS_SUFFIX" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256="$NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256" \\\n'), ('TRAINER_HOST_TELEMETRY_QUERY_PATH="$REPO_ROOT/scripts/gx1_host_telemetry_bridge_query.sh"\n', 'before', '# Conservative initial host ceilings, not hardware limits or an optimization claim.\nTRAINER_CPU_MAX_TEMP_C=80\nTRAINER_CPU_MAX_PACKAGE_POWER_W=125\nTRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=$((8 * 1024 * 1024 * 1024))\nTRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=$((8 * 1024 * 1024 * 1024))\n'), ('  [[ "$TRAINER_HOST_TELEMETRY_CERT_SHA256" =~ ^[0-9a-f]{64}$ \\\n', 'before', '  for host_limit in "$TRAINER_CPU_MAX_TEMP_C" "$TRAINER_CPU_MAX_PACKAGE_POWER_W" \\\n    "$TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES" "$TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES"; do\n    [[ "$host_limit" =~ ^[1-9][0-9]*$ ]] || {\n      echo "FATAL: protected host resource limit is malformed" >&2\n      exit 75\n    }\n  done\n'), ('  --setenv=GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH="$TRAINER_HOST_TELEMETRY_QUERY_PATH" \\\n', 'before', '  --setenv=GX1_TRAINER_CPU_MAX_TEMP_C="$TRAINER_CPU_MAX_TEMP_C" \\\n  --setenv=GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W="$TRAINER_CPU_MAX_PACKAGE_POWER_W" \\\n  --setenv=GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES="$TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES" \\\n  --setenv=GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES="$TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES" \\\n'))


def native_future_state_driver_requalification_metadata(original, current):
    """Declare one unproven driver transition; this grants no restore or update authority."""
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import future_cuda_require_runtime
    future_cuda_require_runtime(current)
    valid = (type(original) is dict and set(original) == {"library_versions", "gpu"}
             and type(original["gpu"]) is dict and set(original["gpu"]) == set(current["gpu"])
             and type(original["library_versions"]) is dict and set(original["library_versions"]) == set(current["library_versions"])
             and original["library_versions"] == current["library_versions"]
             and all(type(original[group][key]) is type(current[group][key]) for group in ("library_versions", "gpu") for key in current[group])
             and original["gpu"].get("driver_version") == "591.86"
             and current["gpu"]["driver_version"] == "610.88"
             and all(original["gpu"][k] == current["gpu"][k] for k in current["gpu"] if k != "driver_version"))
    if not valid:
        raise RuntimeError("[GX1_NATIVE_DRIVER_REQUALIFICATION_METADATA_INVALID]")
    return {"schema_version": "gx1_native_driver_requalification_transition_v1",
            "original_driver": "591.86", "current_driver": "610.88",
            "other_runtime_fields_identical": True, "equivalence_proven": False}


def require_native_future_state_bias_suffix_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Bounded suffix-order containment; technical update authority belongs only to the leaf."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_SUFFIX_BIAS_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "true",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3570",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_SUFFIX_BIAS_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_FUTURE_STATE_BIAS_SUFFIX_ORDER_20261122_003"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "bias_suffix_driver_requalification_order",
            "training_authority_granted": False, "optimizer_authority_granted": False,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}



def native_future_state_bias_guard_source_bridge(previous_source_owners, *, producer_commit, driver_requalification=False):
    """Prove MAIN→001, the fixed qualified host-resource delta, and only the named002 route."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_NATIVE_FROZEN_BIAS_GUARD_BRIDGE_" + reason + "]")
    require(type(driver_requalification) is bool, "DRIVER_REQUALIFICATION_MODE")
    repo = Path(__file__).resolve().parents[2]
    prior_commit = "63a1ff0ac8889046691dafe1acd1a63b55974cc0"
    resource_commit = "6749062726c8562db35194857f56ee8aa4859d23"
    guards = ("gx1/contracts/gx1_capped_execution_v1.py", "scripts/gx1_capped_run.sh")
    hashes = ("d29344a8b591e58500e71b38dd41d4124a3f3f234d09751fffc31585a2366f3f",
              "d6883f0f642f5e5304ee7f615fd8f80d364c7472d9f53cfbd12592a2c031f17f")
    historical = {name: subprocess.check_output(["git", "show", prior_commit + ":" + name], cwd=repo) for name in guards}
    qualified = {name: subprocess.check_output(["git", "show", resource_commit + ":" + name], cwd=repo) for name in guards}
    require(all(hashlib.sha256(historical[name]).hexdigest() == sha for name, sha in zip(guards, hashes)), "AUTHENTIC_001_GUARDS")
    require(qualified[guards[0]] == historical[guards[0]], "RESOURCE_PYTHON_UNCHANGED")
    require(hashlib.sha256(qualified[guards[1]]).hexdigest() == "8a88a7da0daaff455e1bf25670c121163ccd123b6ac82c743e910d3fc864b3a1", "QUALIFIED_RESOURCE_SHELL")
    diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--no-renames", "--no-color", "--unified=3", prior_commit, resource_commit, "--", guards[1]], cwd=repo)
    diff_sha = hashlib.sha256(diff).hexdigest()
    require(diff_sha == "45627527b5019aa87d92acb18c2fff1177fdd5ec457daf835b5715c30a879804", "EXACT_RESOURCE_DIFF")
    historical_tree = ast.parse(historical[guards[0]])
    historical_suffix = ast.literal_eval(next(n.value for n in historical_tree.body if isinstance(n, ast.Assign)
        and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "_NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS"))
    def verify_main_to_001():
        """Prove only named bias-diagnosis containment additions versus authentic MAIN guards."""
        import ast
        import hashlib
        import subprocess
        def require(ok, reason):
            if not ok:
                raise RuntimeError("[GX1_NATIVE_FROZEN_BIAS_GUARD_BRIDGE_" + reason + "]")
        require(producer_commit == "f96d89f88ea742a9a90460d81cc386f8abea6e2a", "PRODUCER_COMMIT")
        require(type(previous_source_owners) is dict and len(previous_source_owners) == 62, "OWNER_COUNT")
        repo = Path(__file__).resolve().parents[2]
        guards = ("gx1/contracts/gx1_capped_execution_v1.py", "scripts/gx1_capped_run.sh")
        added_functions = {"require_native_future_state_bias_frozen_execution", "require_native_future_state_bias_suffix_execution", "native_future_state_bias_guard_source_bridge"}
        added_constants = {"_NATIVE_FUTURE_STATE_BIAS_GUARD_SHELL_ADDITIONS", "_NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS"}
        _NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS = historical_suffix
        report = {}
        for name in guards:
            original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
            expected_sha = hashlib.sha256(original).hexdigest()
            require(previous_source_owners.get(name) == expected_sha, "AUTHENTIC_MAIN_GUARD_HASH")
            current = historical[name]
            if name.endswith(".py"):
                old_tree, new_tree = ast.parse(original), ast.parse(current)
                names = [n.name for n in new_tree.body if isinstance(n, ast.FunctionDef)]
                require(len(names) == len(set(names)), "DUPLICATE_FUNCTION")
                retained = []; removed_functions = set(); removed_constants = set()
                for node in new_tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name in added_functions:
                        removed_functions.add(node.name)
                    elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                          and isinstance(node.targets[0], ast.Name) and node.targets[0].id in added_constants):
                        require(node.targets[0].id not in removed_constants, "DUPLICATE_CONSTANT"); removed_constants.add(node.targets[0].id)
                    else:
                        retained.append(node)
                require(removed_functions == added_functions and removed_constants == added_constants, "EXACT_ADDITIONS")
                bridge = [n for n in retained if isinstance(n, ast.FunctionDef) and n.name == "native_future_state_guard_source_bridge"]
                require(len(bridge) == 1, "ORIGINAL_BRIDGE_OWNER")
                normalized = {"functions": 0, "constants": 0, "shell_loop": 0}
                for node in ast.walk(bridge[0]):
                    if (isinstance(node, ast.Assign) and len(node.targets) == 1
                            and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Set)):
                        name_ = node.targets[0].id
                        if name_ in ("added_functions", "added_constants"):
                            remove = added_functions if name_ == "added_functions" else added_constants
                            matched = {x.value for x in node.value.elts if isinstance(x, ast.Constant) and x.value in remove}
                            require(matched == remove, "EXACT_BRIDGE_WHITELIST")
                            node.value.elts = [x for x in node.value.elts if not (isinstance(x, ast.Constant) and x.value in remove)]
                            normalized["functions" if name_ == "added_functions" else "constants"] += 1
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "reversed"
                            and len(node.args) == 1 and ast.dump(node.args[0], include_attributes=False) == ast.dump(
                                ast.parse("_NATIVE_FUTURE_STATE_GUARD_SHELL_ADDITIONS + _NATIVE_FUTURE_STATE_BIAS_GUARD_SHELL_ADDITIONS + _NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS", mode="eval").body,
                                include_attributes=False)):
                        node.args = [ast.Name(id="_NATIVE_FUTURE_STATE_GUARD_SHELL_ADDITIONS", ctx=ast.Load())]
                        normalized["shell_loop"] += 1
                require(normalized == {"functions": 1, "constants": 1, "shell_loop": 1}, "EXACT_BRIDGE_NORMALIZATION")
                new_tree.body = retained
                before, after = ast.dump(old_tree, include_attributes=False), ast.dump(new_tree, include_attributes=False)
                require(before == after, "OLD_PYTHON_MODULE_CHANGED")
                normalized_sha = hashlib.sha256(after.encode()).hexdigest()
                proof = "whole_MAIN_module_AST_equal_after_named_bias_additions_and_exact_bridge_whitelist_normalization"
            else:
                text = current.decode()
                for anchor, position, fragment in reversed(_NATIVE_FUTURE_STATE_BIAS_GUARD_SHELL_ADDITIONS + _NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS):
                    composite = fragment + anchor if position == "before" else anchor + fragment
                    require(text.count(fragment) == text.count(composite) == 1, "EXACT_SHELL_INSERTION")
                    text = text.replace(composite, anchor, 1)
                require(text.encode() == original, "OLD_SHELL_BYTES_CHANGED")
                normalized_sha = hashlib.sha256(text.encode()).hexdigest()
                proof = "all_MAIN_shell_bytes_equal_after_only_named_bias_insertions"
            report[name] = {"original_sha256": expected_sha, "current_sha256": hashlib.sha256(current).hexdigest(),
                            "normalized_sha256": normalized_sha, "proof": proof}
        return {"producer_commit": producer_commit, "checked_guard_owners": 2,
                "other_main_owners_to_be_checked_by_caller": 60, "owners": report}

    result = verify_main_to_001()
    additions = _NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS
    require(len(historical_suffix) == 5 and len(additions) == 8, "EXACT_002_AND_RESOURCE_INSERTION_COUNTS")
    # These three removals must reverse exactly the reviewed16-line resource delta.
    stripped = qualified[guards[1]].decode()
    for anchor, position, fragment in reversed(additions[5:]):
        require(position == "before" and stripped.count(fragment + anchor) == 1, "EXACT_RESOURCE_INSERTION")
        stripped = stripped.replace(fragment + anchor, anchor, 1)
    require(stripped.encode() == historical[guards[1]], "RESOURCE_DELTA_BYTES")
    current_shell = (repo / guards[1]).read_text()
    for (anchor, position, fragment), (old_anchor, old_position, old_fragment) in zip(additions[:5], historical_suffix):
        require((anchor, position) == (old_anchor, old_position), "EXACT_002_ROUTE_ANCHOR")
        composite = fragment + anchor if position == "before" else anchor + fragment
        replacement = old_fragment + anchor if position == "before" else anchor + old_fragment
        require(current_shell.count(fragment) == current_shell.count(composite) == 1, "EXACT_002_ROUTE_INSERTION")
        current_shell = current_shell.replace(composite, replacement, 1)
    require(current_shell.encode() == qualified[guards[1]], "ONLY_002_ROUTE_CHANGED")
    current_tree = ast.parse((repo / guards[0]).read_bytes())
    names = [n.name for n in current_tree.body if isinstance(n, ast.FunctionDef)]
    require(len(names) == len(set(names)), "DUPLICATE_FUNCTION")
    changed_functions = {"native_future_state_bias_guard_source_bridge", "require_native_future_state_bias_suffix_execution", "native_future_state_driver_requalification_metadata"}
    require(changed_functions <= set(names), "EXACT_002_GUARD_FUNCTIONS")
    route_constants = [n for n in current_tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS"]
    require(len(route_constants) == 1, "EXACT_002_ROUTE_CONSTANT")
    require(ast.literal_eval(route_constants[0].value) == additions, "CURRENT_002_ROUTE_LITERAL")
    def retained(tree):
        if tree is current_tree:
            old_bridge = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "native_future_state_guard_source_bridge")
            assignments = [n for n in ast.walk(old_bridge) if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "added_functions" and isinstance(n.value, ast.Set)]
            require(len(assignments) == 1, "EXACT_DRIVER_METADATA_WHITELIST_OWNER")
            values = assignments[0].value.elts
            require(sum(isinstance(n, ast.Constant) and n.value == "native_future_state_driver_requalification_metadata" for n in values) == 1, "EXACT_DRIVER_METADATA_WHITELIST")
            assignments[0].value.elts = [n for n in values if not (isinstance(n, ast.Constant) and n.value == "native_future_state_driver_requalification_metadata")]
        return ast.Module(body=[n for n in tree.body if not (
            isinstance(n, ast.FunctionDef) and n.name in changed_functions or
            isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "_NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS")], type_ignores=[])
    require(ast.dump(retained(current_tree), include_attributes=False) == ast.dump(retained(historical_tree), include_attributes=False), "OLD_001_PYTHON_MODULE_CHANGED")
    for name in guards:
        result["owners"][name]["current_sha256"] = hashlib.sha256((repo / name).read_bytes()).hexdigest()
    result["qualified_resource_delta"] = {"from_commit": prior_commit, "to_commit": resource_commit,
        "diff_sha256": diff_sha, "qualified_shell_sha256": hashlib.sha256(qualified[guards[1]]).hexdigest(),
        "current_change": "only_named003_route_and_explicit_driver_metadata_guard_owners"}
    DRIVER_RESTORE_BLOCK = "runtime_binding=runtime_compatible(trajectory['runtime_compatibility'],current_runtime,driver_requalification=driver_requalification)\nif driver_requalification is not None:\n    need(original_plan_ref==runtime_binding['original_plan']and expected_cursor==runtime_binding['expected_cursor']\n        and expected_state_proof==runtime_binding['expected_state_proof'],'EXACT_DRIVER_REQUALIFICATION_RESTORE_SCOPE')\n"
    if driver_requalification:
        loader = "gx1/audit/native_future_state_training_v1.py"
        original = subprocess.check_output(["git", "show", producer_commit + ":" + loader], cwd=repo)
        require(previous_source_owners.get(loader) == hashlib.sha256(original).hexdigest(), "AUTHENTIC_MAIN_LOADER_HASH")
        original_tree = ast.parse(original); restored_tree = ast.parse((repo / loader).read_bytes())
        old_nodes = {n.name: n for n in original_tree.body if isinstance(n, ast.FunctionDef)}
        new_nodes = {n.name: n for n in restored_tree.body if isinstance(n, ast.FunctionDef)}
        require(len(new_nodes) == len([n for n in restored_tree.body if isinstance(n, ast.FunctionDef)]), "DUPLICATE_LOADER_FUNCTION")
        strict = new_nodes["strict_restore"]
        require(strict.args.kwonlyargs[-1].arg == "driver_requalification"
                and isinstance(strict.args.kw_defaults[-1], ast.Constant) and strict.args.kw_defaults[-1].value is None,
                "EXACT_DRIVER_LOADER_OPTION")
        strict.args.kwonlyargs.pop(); strict.args.kw_defaults.pop()
        expected_block = ast.parse(DRIVER_RESTORE_BLOCK).body
        matches = [i for i in range(len(strict.body) - 1) if ast.dump(ast.Module(body=strict.body[i:i+2], type_ignores=[]), include_attributes=False)
                   == ast.dump(ast.Module(body=expected_block, type_ignores=[]), include_attributes=False)]
        require(len(matches) == 1, "EXACT_DRIVER_RESTORE_METADATA_BLOCK")
        strict.body[matches[0]:matches[0]+2] = ast.parse("runtime_compatible(trajectory['runtime_compatibility'],current_runtime)").body
        restored_tree.body = [old_nodes["runtime_compatible"] if isinstance(n, ast.FunctionDef) and n.name == "runtime_compatible" else n for n in restored_tree.body]
        require(ast.dump(restored_tree, include_attributes=False) == ast.dump(original_tree, include_attributes=False), "ALL_LOADER_KERNEL_AST_UNCHANGED")
        result["owners"][loader] = {"original_sha256": hashlib.sha256(original).hexdigest(),
            "current_sha256": hashlib.sha256((repo / loader).read_bytes()).hexdigest(),
            "normalized_sha256": hashlib.sha256(ast.dump(restored_tree, include_attributes=False).encode()).hexdigest(),
            "proof": "only_optional_driver_metadata_gate_and_exact_pre_copy_binding;all_tensor_optimizer_rng_operations_AST_equal"}
        result["checked_guard_owners"] = 3
        result["other_main_owners_to_be_checked_by_caller"] = 59
    return result


def require_native_future_state_bias_frozen_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Read-only checkpoint diagnosis containment; grants no optimizer or training authority."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_FROZEN_BIAS_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "true",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "300",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "310",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "85",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_FROZEN_BIAS_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_FUTURE_STATE_BIAS_FROZEN_20261122_001"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "bias_frozen",
            "training_authority_granted": False, "optimizer_authority_granted": False,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def _native_future_state_leaf_execution(*, plan_sha256: str, kind: str, lane: str | None) -> dict[str, Any]:
    """Containment only; exact source, recipe and one-use training authority belong to the leaf."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_FUTURE_LEAF_PLAN_SHA256_INVALID]")
    if kind == "throughput" and lane is None:
        seconds, basename, output_lane = 1800, "NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003", None
    elif kind == "training" and type(lane) is str and lane in (
            "joint", "joint_replay", "m5_primary", "m5_primary_replay", "main", "recovery_probe", "main_resume"):
        seconds = (12000 if lane in ("main", "main_resume") else
                   1800 if lane.endswith("_replay") or lane == "recovery_probe" else 5400)
        fixed = {"main": "NATIVE_FUTURE_STATE_ONE_EPOCH_20261121_001",
                 "recovery_probe": "NATIVE_FUTURE_STATE_RECOVERY_PROBE_20261121_001",
                 "main_resume": "NATIVE_FUTURE_STATE_ONE_EPOCH_RESUME_20261121_001"}
        basename = fixed.get(lane, "NATIVE_FUTURE_STATE_PAIRED_LEARNING_20261121_001")
        output_lane = None if lane in fixed else lane
    else:
        raise RuntimeError("[GX1_NATIVE_FUTURE_LEAF_KIND_LANE_INVALID]")
    expected = {
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "true" if kind == "throughput" else "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": plan_sha256 if kind == "throughput" else "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "true" if kind == "training" else "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": plan_sha256 if kind == "training" else "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": lane if kind == "training" else "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_TRAINER_MAX_WALL_SECONDS": str(seconds),
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": str(seconds),
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0", "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "300",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "310", "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "85",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80", "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "", "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_FUTURE_LEAF_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    if output_lane is not None:
        output_root /= output_lane
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": kind,
            "training_authority_granted": False, "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root), "lane": lane,
            "outer_seconds": seconds, "internal_seconds": seconds - 30, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def require_native_future_state_throughput_execution(*, plan_sha256: str) -> dict[str, Any]:
    return _native_future_state_leaf_execution(plan_sha256=plan_sha256, kind="throughput", lane=None)


def require_native_future_state_training_execution(*, plan_sha256: str, lane: str) -> dict[str, Any]:
    return _native_future_state_leaf_execution(plan_sha256=plan_sha256, kind="training", lane=lane)


def native_future_state_guard_source_bridge(previous_source_owners, *, producer_commit):
    """Metadata-only two-owner bridge; callers authenticate the full INITIAL58 inventory and other56."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_NATIVE_FUTURE_GUARD_BRIDGE_" + reason + "]")
    require(type(producer_commit) is str and producer_commit == _NATIVE_FUTURE_STATE_GUARD_PARENT_COMMIT,
            "PRODUCER_COMMIT")
    require(type(previous_source_owners) is dict and len(previous_source_owners) == 58, "OWNER_COUNT")
    for name, digest in previous_source_owners.items():
        require(type(name) is str and not Path(name).is_absolute() and ".." not in Path(name).parts
                and str(Path(name)) == name and Path(name).suffix in (".py", ".sh"), "SOURCE_PATH")
        require(type(digest) is str and re.fullmatch(r"[0-9a-f]{64}", digest) is not None, "SOURCE_SHA")
    require(all(previous_source_owners.get(name) == digest
                for name, digest in _NATIVE_FUTURE_STATE_GUARD_PARENT_HASHES.items()), "PARENT_GUARD_HASHES")
    repo = Path(__file__).resolve().parents[2]
    report = {}
    for name, expected_sha in _NATIVE_FUTURE_STATE_GUARD_PARENT_HASHES.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == expected_sha, "ORIGINAL_GIT_BYTES")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old_tree, new_tree = ast.parse(original), ast.parse(current)
            names = [node.name for node in new_tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            require(len(names) == len(set(names)), "DUPLICATE_FUNCTION")
            added_functions = {"_native_future_state_leaf_execution", "require_native_future_state_throughput_execution",
                "native_future_state_driver_requalification_metadata", "require_native_future_state_training_execution", "require_native_future_state_bias_frozen_execution", "require_native_future_state_bias_suffix_execution", "native_future_state_bias_guard_source_bridge", "native_future_state_guard_source_bridge"}
            added_constants = {"_NATIVE_FUTURE_STATE_GUARD_PARENT_COMMIT", "_NATIVE_FUTURE_STATE_GUARD_PARENT_HASHES",
                "_NATIVE_FUTURE_STATE_GUARD_SHELL_ADDITIONS", "_NATIVE_FUTURE_STATE_BIAS_GUARD_SHELL_ADDITIONS", "_NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS"}
            retained = []
            seen_functions, seen_constants = set(), set()
            for node in new_tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in added_functions:
                    seen_functions.add(node.name)
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in added_constants:
                    require(node.targets[0].id not in seen_constants, "DUPLICATE_CONSTANT")
                    seen_constants.add(node.targets[0].id)
                else:
                    retained.append(node)
            require(seen_functions == added_functions and seen_constants == added_constants, "EXACT_ADDITIONS")
            new_tree.body = retained
            before, after = ast.dump(old_tree, include_attributes=False), ast.dump(new_tree, include_attributes=False)
            require(before == after, "OLD_PYTHON_MODULE_CHANGED")
            normalized_sha = hashlib.sha256(after.encode()).hexdigest()
            proof = "whole_module_AST_equal_after_only_named_additions"
        else:
            text = current.decode()
            for anchor, position, fragment in reversed(_NATIVE_FUTURE_STATE_GUARD_SHELL_ADDITIONS + _NATIVE_FUTURE_STATE_BIAS_GUARD_SHELL_ADDITIONS + _NATIVE_FUTURE_STATE_BIAS_SUFFIX_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "OLD_SHELL_BYTES_CHANGED")
            normalized_sha = hashlib.sha256(text.encode()).hexdigest()
            proof = "all_old_shell_bytes_equal_after_only_exact_anchored_insertions"
        report[name] = {"original_sha256": expected_sha, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": normalized_sha, "proof": proof}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "other_parent_owners_to_be_checked_by_caller": 56, "owners": report}


_NATIVE_FUTURE_STATE_BIAS_CONTINUE_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 STATE\n', 'before', '# BEGIN GX1 BIAS CONTINUE ROUTE 20261122 004 STATE\nNATIVE_FUTURE_STATE_BIAS_CONTINUE_MODULE=gx1.audit.continue_native_future_state_bias_suffix_v1\nNATIVE_FUTURE_STATE_BIAS_CONTINUE=false\nNATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256=\n# END GX1 BIAS CONTINUE ROUTE 20261122 004 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 BIAS CONTINUE ROUTE 20261122 004 MATCHERS\nmatches_bound_native_future_state_bias_suffix_continuation() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_BIAS_SUFFIX_CONTINUE_20261122_004.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_FUTURE_STATE_BIAS_CONTINUE_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_future_state_bias_suffix_continuation() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: bias suffix continuation requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_future_state_bias_suffix_continuation "$@" || {\n    echo "FATAL: bias suffix continuation CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local suffix_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_BIAS_SUFFIX_CONTINUE_20261122_004\n  [[ ! -e "$suffix_output" && ! -L "$suffix_output" \\\n    && -d "${suffix_output%/*}" && ! -L "${suffix_output%/*}" \\\n    && "$(readlink -f "${suffix_output%/*}")" == "${suffix_output%/*}" ]] || {\n    echo "FATAL: bias suffix continuation output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_FUTURE_STATE_BIAS_CONTINUE=true\n  NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$suffix_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n}\n# END GX1 BIAS CONTINUE ROUTE 20261122 004 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 BIAS CONTINUE ROUTE 20261122 004 DISPATCH\n  local frozen_bias_arg frozen_bias_reference=false\n  for frozen_bias_arg in "$@"; do\n    case "$frozen_bias_arg" in\n      "$NATIVE_FUTURE_STATE_BIAS_CONTINUE_MODULE"|*/gx1/audit/continue_native_future_state_bias_suffix_v1.py|gx1/audit/continue_native_future_state_bias_suffix_v1.py)\n        frozen_bias_reference=true ;;\n    esac\n  done\n  if [[ "$frozen_bias_reference" == true ]]; then\n    configure_native_future_state_bias_suffix_continuation "$@"\n    return\n  fi\n# END GX1 BIAS CONTINUE ROUTE 20261122 004 DISPATCH\n'), ('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 NESTED\n', 'before', '# BEGIN GX1 BIAS CONTINUE ROUTE 20261122 004 NESTED\n  [[ "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == "$NATIVE_FUTURE_STATE_BIAS_CONTINUE" ]] || {\n    echo "FATAL: nested bias suffix continuation mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_FUTURE_STATE_BIAS_CONTINUE" == true ]]; then\n    [[ "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" == "$NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 3570 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested bias suffix continuation plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 BIAS CONTINUE ROUTE 20261122 004 NESTED\n'), ('  --setenv=GX1_NATIVE_FUTURE_STATE_THROUGHPUT="$NATIVE_FUTURE_STATE_THROUGHPUT" \\\n', 'before', '  --setenv=GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE="$NATIVE_FUTURE_STATE_BIAS_CONTINUE" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256="$NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256" \\\n'))


def require_native_future_state_bias_suffix_continuation_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Cold-qualified checkpoint continuation containment; technical update authority belongs only to the leaf."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_SUFFIX_CONTINUE_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "true",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3570",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_SUFFIX_CONTINUE_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_FUTURE_STATE_BIAS_SUFFIX_CONTINUE_20261122_004"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "bias_suffix_continuation",
            "training_authority_granted": False, "optimizer_authority_granted": False,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}



def native_future_state_bias_suffix_continuation_source_bridge(previous_source_owners, *, producer_commit="8ead4ba4e9c8fb4fcd35e6cd40818d6920fe16ed"):
    """Authenticate consumed003 sources, allowing only the named004 guard additions."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_NATIVE_SUFFIX_CONTINUE_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "8ead4ba4e9c8fb4fcd35e6cd40818d6920fe16ed", "PRODUCER_COMMIT")
    require(type(previous_source_owners) is dict and len(previous_source_owners) == 74, "OWNER_COUNT")
    for name, digest in previous_source_owners.items():
        require(type(name) is str, "OWNER_SCHEMA")
        path = Path(name)
        require(type(name) is str and not path.is_absolute() and ".." not in path.parts and str(path) == name
            and path.suffix in (".py", ".sh", ".ps1") and type(digest) is str
            and re.fullmatch("[0-9a-f]{64}", digest) is not None, "OWNER_SCHEMA")
    repo = Path(__file__).resolve().parents[2]
    guards = {"gx1/contracts/gx1_capped_execution_v1.py": "baae091dab72f0dc13f5be08e27cb8e0987b4de3da2c8bf8bf6a702334ebdaaa",
              "scripts/gx1_capped_run.sh": "beee246f2c4b6e716531bdea6fccf1d35c5c82bc30edb77e742706c0ad044495"}
    functions = {"require_native_future_state_bias_suffix_continuation_execution", "native_future_state_bias_suffix_continuation_source_bridge"}
    constant = "_NATIVE_FUTURE_STATE_BIAS_CONTINUE_GUARD_SHELL_ADDITIONS"
    report = {}
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(previous_source_owners.get(name) == hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_003_GUARD_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old_tree = ast.parse(original); new_tree = ast.parse(current)
            names = [n.name for n in new_tree.body if isinstance(n, ast.FunctionDef)]
            require(len(names) == len(set(names)), "DUPLICATE_FUNCTION")
            require(functions <= set(names), "EXACT_004_FUNCTIONS")
            nodes = [n for n in new_tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == constant]
            require(len(nodes) == 1 and ast.literal_eval(nodes[0].value) == _NATIVE_FUTURE_STATE_BIAS_CONTINUE_GUARD_SHELL_ADDITIONS,
                    "EXACT_004_ROUTE_CONSTANT")
            new_tree.body = [n for n in new_tree.body if not (
                isinstance(n, ast.FunctionDef) and n.name in functions or n is nodes[0])]
            normalized = ast.dump(new_tree, include_attributes=False)
            require(normalized == ast.dump(old_tree, include_attributes=False), "ALL_003_PYTHON_AST_UNCHANGED")
            proof = "all003moduleAST_equal_after_only_two_named004_functions_and_one_literal_route_tuple"
        else:
            text = current.decode()
            require(len(_NATIVE_FUTURE_STATE_BIAS_CONTINUE_GUARD_SHELL_ADDITIONS) == 5, "EXACT_004_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_FUTURE_STATE_BIAS_CONTINUE_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_004_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "ALL_003_SHELL_BYTES_UNCHANGED")
            normalized = text
            proof = "all003shellbytes_equal_after_only_five_exact_named004_insertions"
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(), "proof": proof}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "other_parent_owners_to_be_checked_by_caller": 72, "owners": report}



_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 STATE\n', 'before', '# BEGIN GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 STATE\nNATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_MODULE=gx1.audit.capture_native_future_state_full_train_v1\nNATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE=false\nNATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256=\n# END GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 MATCHERS\nmatches_bound_native_future_state_full_train_capture() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_20261122_001.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_future_state_full_train_capture() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: full TRAIN capture requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_future_state_full_train_capture "$@" || {\n    echo "FATAL: full TRAIN capture CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local suffix_output=/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_20261122_001\n  [[ ! -e "$suffix_output" && ! -L "$suffix_output" \\\n    && -d "${suffix_output%/*}" && ! -L "${suffix_output%/*}" \\\n    && "$(readlink -f "${suffix_output%/*}")" == "${suffix_output%/*}" ]] || {\n    echo "FATAL: full TRAIN capture output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE=true\n  NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$suffix_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n}\n# END GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 DISPATCH\n  local frozen_bias_arg frozen_bias_reference=false\n  for frozen_bias_arg in "$@"; do\n    case "$frozen_bias_arg" in\n      "$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_MODULE"|*/gx1/audit/capture_native_future_state_full_train_v1.py|gx1/audit/capture_native_future_state_full_train_v1.py)\n        frozen_bias_reference=true ;;\n    esac\n  done\n  if [[ "$frozen_bias_reference" == true ]]; then\n    configure_native_future_state_full_train_capture "$@"\n    return\n  fi\n# END GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 DISPATCH\n'), ('# BEGIN GX1 FUTURE LEAF ROUTES 20261121 NESTED\n', 'before', '# BEGIN GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 NESTED\n  [[ "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == "$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE" ]] || {\n    echo "FATAL: nested full TRAIN capture mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE" == true ]]; then\n    [[ "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" == "$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 3570 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested full TRAIN capture plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 NESTED\n'), ('  --setenv=GX1_NATIVE_FUTURE_STATE_THROUGHPUT="$NATIVE_FUTURE_STATE_THROUGHPUT" \\\n', 'before', '  --setenv=GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE="$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE" \\\n  --setenv=GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256="$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256" \\\n'))


def require_native_future_state_full_train_capture_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Read-only full TRAIN containment; no optimizer or training authority."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_FULL_TRAIN_CAPTURE_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "true",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3570",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_FULL_TRAIN_CAPTURE_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_20261122_001"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "full_train_capture",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}



def native_future_state_full_train_capture_source_bridge(previous_source_owners, *, producer_commit="0e8fe2ebe117a7eed5f774db4ec09ffd299c8df0"):
    """Authenticate qualified77-owner sources; allow only named read-only capture additions."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_NATIVE_FULL_TRAIN_CAPTURE_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "0e8fe2ebe117a7eed5f774db4ec09ffd299c8df0", "PRODUCER_COMMIT")
    require(type(previous_source_owners) is dict and len(previous_source_owners) == 77, "OWNER_COUNT")
    for name, digest in previous_source_owners.items():
        require(type(name) is str, "OWNER_SCHEMA")
        path = Path(name)
        require(type(name) is str and not path.is_absolute() and ".." not in path.parts and str(path) == name
            and path.suffix in (".py", ".sh", ".ps1") and type(digest) is str
            and re.fullmatch("[0-9a-f]{64}", digest) is not None, "OWNER_SCHEMA")
    repo = Path(__file__).resolve().parents[2]
    guards = {"gx1/contracts/gx1_capped_execution_v1.py": "e0ee841c0f666eb980afc83454bba583b2403cab46aa2d8a279a6d59a90d39fc",
              "scripts/gx1_capped_run.sh": "3d82060b161d1880624eaf7ecb889c91fe58d15452d32baab780f6b939129481"}
    functions = {"require_native_future_state_full_train_capture_execution", "native_future_state_full_train_capture_source_bridge"}
    constant = "_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_GUARD_SHELL_ADDITIONS"
    report = {}
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(previous_source_owners.get(name) == hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_PARENT_GUARD_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old_tree = ast.parse(original); new_tree = ast.parse(current)
            names = [n.name for n in new_tree.body if isinstance(n, ast.FunctionDef)]
            require(len(names) == len(set(names)), "DUPLICATE_FUNCTION")
            require(functions <= set(names), "EXACT_CAPTURE_FUNCTIONS")
            nodes = [n for n in new_tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == constant]
            require(len(nodes) == 1 and ast.literal_eval(nodes[0].value) == _NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_GUARD_SHELL_ADDITIONS,
                    "EXACT_CAPTURE_ROUTE_CONSTANT")
            new_tree.body = [n for n in new_tree.body if not (
                isinstance(n, ast.FunctionDef) and n.name in functions or n is nodes[0])]
            normalized = ast.dump(new_tree, include_attributes=False)
            require(normalized == ast.dump(old_tree, include_attributes=False), "ALL_PARENT_PYTHON_AST_UNCHANGED")
            proof = "all_parentmoduleAST_equal_after_only_two_named_capture_functions_and_one_literal_route_tuple"
        else:
            text = current.decode()
            require(len(_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_GUARD_SHELL_ADDITIONS) == 5, "EXACT_CAPTURE_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_CAPTURE_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "ALL_PARENT_SHELL_BYTES_UNCHANGED")
            normalized = text
            proof = "all_parentshellbytes_equal_after_only_five_exact_named_capture_insertions"
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(), "proof": proof}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "other_parent_owners_to_be_checked_by_caller": 75, "owners": report}



_NATIVE_PROVIDER_HLC_INITIAL_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 STATE\n', 'before', '# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 STATE\nNATIVE_PROVIDER_HLC_INITIAL_MODULE=gx1.audit.native_future_state_provider_hlc_initial_v1\nNATIVE_PROVIDER_HLC_INITIAL=false\nNATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256=\n# END GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 MATCHERS\nmatches_bound_native_provider_hlc_initial() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_WHOLE_TRAIN_INITIAL_20261123_002.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_INITIAL_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_initial() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC INITIAL requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_initial "$@" || {\n    echo "FATAL: provider HLC INITIAL CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local initial_output=/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_WHOLE_TRAIN_INITIAL_20261123_002\n  [[ ! -e "$initial_output" && ! -L "$initial_output" \\\n    && -d "${initial_output%/*}" && ! -L "${initial_output%/*}" \\\n    && "$(readlink -f "${initial_output%/*}")" == "${initial_output%/*}" ]] || {\n    echo "FATAL: provider HLC INITIAL output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_INITIAL=true\n  NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$initial_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 DISPATCH\n  local provider_initial_arg provider_initial_reference=false\n  for provider_initial_arg in "$@"; do\n    case "$provider_initial_arg" in\n      "$NATIVE_PROVIDER_HLC_INITIAL_MODULE"|*/gx1/audit/native_future_state_provider_hlc_initial_v1.py|gx1/audit/native_future_state_provider_hlc_initial_v1.py)\n        provider_initial_reference=true ;;\n    esac\n  done\n  if [[ "$provider_initial_reference" == true ]]; then\n    configure_native_provider_hlc_initial "$@"\n    return\n  fi\n# END GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 DISPATCH\n'), ('# BEGIN GX1 FULL TRAIN CAPTURE ROUTE 20261122 001 NESTED\n', 'before', '# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == "$NATIVE_PROVIDER_HLC_INITIAL" ]] || {\n    echo "FATAL: nested provider HLC INITIAL mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_INITIAL" == true ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 3570 \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == 0 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == 1 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested provider HLC INITIAL plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 NESTED\n'), ('  --setenv=GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE="$NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE" \\\n', 'before', '  --setenv=GX1_NATIVE_PROVIDER_HLC_INITIAL="$NATIVE_PROVIDER_HLC_INITIAL" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256="$NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256" \\\n'))


def require_native_provider_hlc_initial_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Read-only full TRAIN containment; no optimizer or training authority."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "true",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3570",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_INITIAL_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_PROVIDER_HLC_WHOLE_TRAIN_INITIAL_20261123_002"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_initial",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}



def native_provider_hlc_initial_source_bridge(previous_guard_owners, *, producer_commit="914e29a516d6762b59f6c8c21801e40af751e238"):
    """Prove only this new baseline route differs from the authenticated generation."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok: raise RuntimeError("[GX1_PROVIDER_HLC_INITIAL_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "914e29a516d6762b59f6c8c21801e40af751e238", "PRODUCER_COMMIT")
    guards = {'gx1/contracts/gx1_capped_execution_v1.py': '3a785511650592f990e644759f13d54da615313272bc1b6a4d6be89434b35563', 'scripts/gx1_capped_run.sh': '0c97154564fdc6cbb9759b989e825ed0776033ba357de22b01ff13bfdf93d1e4'}
    require(type(previous_guard_owners) is dict and previous_guard_owners == guards, "EXACT_ANCHOR_GUARDS")
    repo = Path(__file__).resolve().parents[2];report = {}
    functions = {"require_native_provider_hlc_initial_execution", "native_provider_hlc_initial_source_bridge"}
    constant = "_NATIVE_PROVIDER_HLC_INITIAL_GUARD_SHELL_ADDITIONS"
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_ANCHOR_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old = ast.parse(original);tree = ast.parse(current)
            names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            require(len(names) == len(set(names)) and functions <= set(names), "EXACT_NEW_FUNCTIONS")
            nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == constant]
            require(len(nodes) == 1 and ast.literal_eval(nodes[0].value) == _NATIVE_PROVIDER_HLC_INITIAL_GUARD_SHELL_ADDITIONS, "EXACT_ROUTE_CONSTANT")
            tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in functions or n is nodes[0])]
            normalized = ast.dump(tree, include_attributes=False)
            require(normalized == ast.dump(old, include_attributes=False), "ALL_OLD_PYTHON_AST_UNCHANGED")
        else:
            text = current.decode();require(len(_NATIVE_PROVIDER_HLC_INITIAL_GUARD_SHELL_ADDITIONS) == 5, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_INITIAL_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_NEW_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "ALL_OLD_SHELL_BYTES_UNCHANGED");normalized = text
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2, "old_guard_routes_preserved": True, "owners": report}


_NATIVE_PROVIDER_HLC_REPLAY_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 STATE\n', 'before', '# BEGIN GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 STATE\nNATIVE_PROVIDER_HLC_REPLAY_MODULE=gx1.audit.native_provider_hlc_replay_v1\nNATIVE_PROVIDER_HLC_REPLAY=false\nNATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256=\nNATIVE_PROVIDER_HLC_REPLAY_LANE=\n# END GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 MATCHERS\nmatches_bound_native_provider_hlc_replay() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_COLD_REPLAY_20261123_001.json"\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_REPLAY_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --lane && ( "$7" == warm || "$7" == cold ) ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_replay() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC replay requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_replay "$@" || {\n    echo "FATAL: provider HLC replay CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local replay_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_COLD_REPLAY_20261123_001_$7"\n  [[ ! -e "$replay_output" && ! -L "$replay_output" \\\n    && -d "${replay_output%/*}" && ! -L "${replay_output%/*}" \\\n    && "$(readlink -f "${replay_output%/*}")" == "${replay_output%/*}" ]] || {\n    echo "FATAL: provider HLC replay output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_REPLAY=true\n  NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256="$5"\n  NATIVE_PROVIDER_HLC_REPLAY_LANE="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$replay_output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 DISPATCH\n  local provider_replay_arg provider_replay_reference=false\n  for provider_replay_arg in "$@"; do\n    case "$provider_replay_arg" in\n      "$NATIVE_PROVIDER_HLC_REPLAY_MODULE"|*/gx1/audit/native_provider_hlc_replay_v1.py|gx1/audit/native_provider_hlc_replay_v1.py)\n        provider_replay_reference=true ;;\n    esac\n  done\n  if [[ "$provider_replay_reference" == true ]]; then\n    configure_native_provider_hlc_replay "$@"\n    return\n  fi\n# END GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 DISPATCH\n'), ('# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 NESTED\n', 'before', '# BEGIN GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-false}" == "$NATIVE_PROVIDER_HLC_REPLAY" ]] || {\n    echo "FATAL: nested provider HLC replay mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_REPLAY" == true ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" == "$NATIVE_PROVIDER_HLC_REPLAY_LANE" \\\n      && ( "$NATIVE_PROVIDER_HLC_REPLAY_LANE" == warm || "$NATIVE_PROVIDER_HLC_REPLAY_LANE" == cold ) \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 1800 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 1770 \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == 0 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == 1 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested provider HLC replay plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 NESTED\n'), ('  --setenv=GX1_NATIVE_PROVIDER_HLC_INITIAL="$NATIVE_PROVIDER_HLC_INITIAL" \\\n', 'before', '  --setenv=GX1_NATIVE_PROVIDER_HLC_REPLAY="$NATIVE_PROVIDER_HLC_REPLAY" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256="$NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE="$NATIVE_PROVIDER_HLC_REPLAY_LANE" \\\n'))


def require_native_provider_hlc_replay_execution(*, plan_sha256: str, lane: str) -> dict[str, Any]:
    """Contain only the exact technical replay; its leaf owns optimizer admission."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256_INVALID]")
    if type(lane) is not str or lane not in ("warm", "cold"):
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE_INVALID]")
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY": "true",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE": lane,
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "1800",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "1770",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_REPLAY_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_PROVIDER_HLC_COLD_REPLAY_20261123_001"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / (basename + "_" + lane)
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_replay", "lane": lane,
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": False, "resource_proof_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 1800, "internal_seconds": 1770, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def native_provider_hlc_replay_source_bridge(previous_guard_owners, *, producer_commit="27fc84b9111d198ad0a6f6570d7e8efa7d0f1d49"):
    """Prove only this replay route differs from the qualified INITIAL002 generation."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok: raise RuntimeError("[GX1_PROVIDER_HLC_REPLAY_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "27fc84b9111d198ad0a6f6570d7e8efa7d0f1d49", "PRODUCER_COMMIT")
    guards = {'gx1/contracts/gx1_capped_execution_v1.py': 'dc34de2817016bbba33c27c4b8a5bcda8ea4f77fb978daa69a81aee3b4c5043b', 'scripts/gx1_capped_run.sh': '791527f0c502867d2b5a78cc2cd976de70e3f5d02eee67407aa4d2a74d062e05'}
    require(type(previous_guard_owners) is dict and previous_guard_owners == guards, "EXACT_ANCHOR_GUARDS")
    repo = Path(__file__).resolve().parents[2];report = {}
    functions = {"require_native_provider_hlc_replay_execution", "native_provider_hlc_replay_source_bridge"}
    constant = "_NATIVE_PROVIDER_HLC_REPLAY_GUARD_SHELL_ADDITIONS"
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_ANCHOR_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old = ast.parse(original);tree = ast.parse(current)
            names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            require(len(names) == len(set(names)) and functions <= set(names), "EXACT_NEW_FUNCTIONS")
            nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == constant]
            require(len(nodes) == 1 and ast.literal_eval(nodes[0].value) == _NATIVE_PROVIDER_HLC_REPLAY_GUARD_SHELL_ADDITIONS, "EXACT_ROUTE_CONSTANT")
            tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in functions or n is nodes[0])]
            normalized = ast.dump(tree, include_attributes=False)
            require(normalized == ast.dump(old, include_attributes=False), "ALL_OLD_PYTHON_AST_UNCHANGED")
        else:
            text = current.decode();require(len(_NATIVE_PROVIDER_HLC_REPLAY_GUARD_SHELL_ADDITIONS) == 5, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_REPLAY_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_NEW_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "ALL_OLD_SHELL_BYTES_UNCHANGED");normalized = text
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2, "old_guard_routes_preserved": True, "owners": report}


_NATIVE_PROVIDER_HLC_LEARNING_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 STATE\n', 'before', '# BEGIN GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 STATE\nNATIVE_PROVIDER_HLC_LEARNING_MODULE=gx1.audit.native_provider_hlc_learning_v1\nNATIVE_PROVIDER_HLC_LEARNING=false\nNATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256=\n# END GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 MATCHERS\nmatches_bound_native_provider_hlc_learning() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ONE_EPOCH_20261123_001.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_LEARNING_MODULE" \\\n    && "$4" == --plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_learning() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC learning requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_learning "$@" || {\n    echo "FATAL: provider HLC learning CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local learning_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ONE_EPOCH_20261123_001"\n  [[ ! -e "$learning_output" && ! -L "$learning_output" \\\n    && -d "${learning_output%/*}" && ! -L "${learning_output%/*}" \\\n    && "$(readlink -f "${learning_output%/*}")" == "${learning_output%/*}" ]] || {\n    echo "FATAL: provider HLC learning output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_LEARNING=true\n  NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$learning_output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 DISPATCH\n  local provider_learning_arg provider_learning_reference=false\n  for provider_learning_arg in "$@"; do\n    case "$provider_learning_arg" in\n      "$NATIVE_PROVIDER_HLC_LEARNING_MODULE"|*/gx1/audit/native_provider_hlc_learning_v1.py|gx1/audit/native_provider_hlc_learning_v1.py)\n        provider_learning_reference=true ;;\n    esac\n  done\n  if [[ "$provider_learning_reference" == true ]]; then\n    configure_native_provider_hlc_learning "$@"\n    return\n  fi\n# END GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 DISPATCH\n'), ('# BEGIN GX1 PROVIDER HLC REPLAY ROUTE 20261123 001 NESTED\n', 'before', '# BEGIN GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_LEARNING:-false}" == "$NATIVE_PROVIDER_HLC_LEARNING" ]] || {\n    echo "FATAL: nested provider HLC learning mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_LEARNING" == true ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" \\\n      && "${GX1_TRAINER_ATTENDED_STAGE_REQUIRED:-}" == false \\\n      && -z "${GX1_POWER_BENCHMARK_SCOPE_JSON:-}" \\\n      && -z "${GX1_POWER_BENCHMARK_SCOPE_SHA256:-}" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 12000 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 11970 \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == 0 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == 1 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested provider HLC learning plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 NESTED\n'), ('  --setenv=GX1_NATIVE_PROVIDER_HLC_REPLAY="$NATIVE_PROVIDER_HLC_REPLAY" \\\n', 'before', '  --setenv=GX1_NATIVE_PROVIDER_HLC_LEARNING="$NATIVE_PROVIDER_HLC_LEARNING" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256="$NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256" \\\n'))


def require_native_provider_hlc_learning_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Contain only the exact full TRAIN learning plan; its leaf owns optimizer admission."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING": "true",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_PROVIDER_HLC_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "12000",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "11970",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_LEARNING_ENV_INVALID] field={name}")
    basename = "NATIVE_PROVIDER_HLC_ONE_EPOCH_20261123_001"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    repo = Path(__file__).resolve().parents[2]
    if str(repo) != "/home/andre2/src/GX1_CURRENT" or Path.cwd().resolve(strict=True) != repo:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_CWD_INVALID]")
    command = [str(repo / ".venv/bin/python"), "-m", "gx1.audit.native_provider_hlc_learning_v1",
               "--plan-sha256", plan_sha256]
    if sys.orig_argv not in (command, command + ["--preflight"]) or sys.executable != command[0]:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_CLI_INVALID]")
    import hashlib
    try:
        if (not stat.S_ISREG(plan_path.lstat().st_mode) or plan_path.resolve(strict=True) != plan_path
                or hashlib.sha256(plan_path.read_bytes()).hexdigest() != plan_sha256):
            raise ValueError("plan path/hash")
        parent = output_root.parent
        if (output_root.exists() or output_root.is_symlink() or not stat.S_ISDIR(parent.lstat().st_mode)
                or parent.resolve(strict=True) != parent):
            raise ValueError("output path")
    except (OSError, ValueError) as exc:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_OUTPUT_INVALID]") from exc
    proof = require_guarded_cuda_trainer_execution()
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_learning",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": False, "resource_proof_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 12000, "internal_seconds": 11970, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def native_provider_hlc_learning_source_bridge(previous_guard_owners, *, producer_commit="ab6454433d269fdcd77532a4c50c036a2f45bc3c"):
    """Prove only this learning route differs from the qualified cold replay generation."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok: raise RuntimeError("[GX1_PROVIDER_HLC_LEARNING_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "ab6454433d269fdcd77532a4c50c036a2f45bc3c", "PRODUCER_COMMIT")
    guards = {'gx1/contracts/gx1_capped_execution_v1.py': '845f46ac635714ec2d0bc9529e6d059573c8aa038a9869086232791fb380b4e5', 'scripts/gx1_capped_run.sh': 'bd19d5524e6043ab9dfbc6e261d20a078cb9c9d8b1d67175eb93576ed44d8641'}
    require(type(previous_guard_owners) is dict and previous_guard_owners == guards, "EXACT_ANCHOR_GUARDS")
    repo = Path(__file__).resolve().parents[2];report = {}
    functions = {"require_native_provider_hlc_learning_execution", "native_provider_hlc_learning_source_bridge"}
    constant = "_NATIVE_PROVIDER_HLC_LEARNING_GUARD_SHELL_ADDITIONS"
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_ANCHOR_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old = ast.parse(original);tree = ast.parse(current)
            names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            require(len(names) == len(set(names)) and functions <= set(names), "EXACT_NEW_FUNCTIONS")
            nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == constant]
            require(len(nodes) == 1 and ast.literal_eval(nodes[0].value) == _NATIVE_PROVIDER_HLC_LEARNING_GUARD_SHELL_ADDITIONS, "EXACT_ROUTE_CONSTANT")
            tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in functions or n is nodes[0])]
            normalized = ast.dump(tree, include_attributes=False)
            require(normalized == ast.dump(old, include_attributes=False), "ALL_OLD_PYTHON_AST_UNCHANGED")
        else:
            text = current.decode();require(len(_NATIVE_PROVIDER_HLC_LEARNING_GUARD_SHELL_ADDITIONS) == 5, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_LEARNING_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_NEW_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "ALL_OLD_SHELL_BYTES_UNCHANGED");normalized = text
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2, "old_guard_routes_preserved": True, "owners": report}


_NATIVE_PROVIDER_HLC_LEARNING_RESUME_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 STATE\n', 'before', '# BEGIN GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 STATE\nNATIVE_PROVIDER_HLC_LEARNING_RESUME_MODULE=gx1.audit.native_provider_hlc_learning_v1\nNATIVE_PROVIDER_HLC_LEARNING_RESUME=false\nNATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256=\n# END GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 MATCHERS\nmatches_bound_native_provider_hlc_learning_resume() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ONE_EPOCH_RESUME_20261123_004.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_LEARNING_RESUME_MODULE" \\\n    && "$4" == --resume-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_learning_resume() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC learning resume requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_learning_resume "$@" || {\n    echo "FATAL: provider HLC learning resume CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local learning_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ONE_EPOCH_RESUME_20261123_004"\n  [[ ! -e "$learning_output" && ! -L "$learning_output" \\\n    && -d "${learning_output%/*}" && ! -L "${learning_output%/*}" \\\n    && "$(readlink -f "${learning_output%/*}")" == "${learning_output%/*}" ]] || {\n    echo "FATAL: provider HLC learning resume output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_LEARNING_RESUME=true\n  NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$learning_output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 DISPATCH\n  local provider_learning_resume_arg provider_learning_resume_reference=false\n  for provider_learning_resume_arg in "$@"; do\n    case "$provider_learning_resume_arg" in\n      --resume-plan-sha256|--resume-plan-sha256=*)\n        provider_learning_resume_reference=true ;;\n    esac\n  done\n  if [[ "$provider_learning_resume_reference" == true ]]; then\n    configure_native_provider_hlc_learning_resume "$@"\n    return\n  fi\n# END GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 DISPATCH\n'), ('# BEGIN GX1 PROVIDER HLC LEARNING ROUTE 20261123 001 NESTED\n', 'before', '# BEGIN GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME:-false}" == "$NATIVE_PROVIDER_HLC_LEARNING_RESUME" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256" ]] || {\n    echo "FATAL: nested provider HLC learning resume mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_LEARNING_RESUME" == true ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_LEARNING:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" \\\n      && "${GX1_TRAINER_ATTENDED_STAGE_REQUIRED:-}" == false \\\n      && -z "${GX1_POWER_BENCHMARK_SCOPE_JSON:-}" \\\n      && -z "${GX1_POWER_BENCHMARK_SCOPE_SHA256:-}" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 12000 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 11970 \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == 0 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == 1 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested provider HLC learning resume plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 NESTED\n'), ('  --setenv=GX1_NATIVE_PROVIDER_HLC_LEARNING="$NATIVE_PROVIDER_HLC_LEARNING" \\\n', 'before', '  --setenv=GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME="$NATIVE_PROVIDER_HLC_LEARNING_RESUME" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256="$NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256" \\\n'))


def require_native_provider_hlc_learning_resume_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Contain only the exact cursor512 resume; its leaf owns optimizer admission."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256_INVALID]")
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME": "true",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_PROVIDER_HLC_LEARNING": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "12000",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "11970",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_ENV_INVALID] field={name}")
    basename = "NATIVE_PROVIDER_HLC_ONE_EPOCH_RESUME_20261123_004"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    repo = Path(__file__).resolve().parents[2]
    if str(repo) != "/home/andre2/src/GX1_CURRENT" or Path.cwd().resolve(strict=True) != repo:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_CWD_INVALID]")
    command = [str(repo / ".venv/bin/python"), "-m", "gx1.audit.native_provider_hlc_learning_v1",
               "--resume-plan-sha256", plan_sha256]
    if sys.orig_argv not in (command, command + ["--preflight"]) or sys.executable != command[0]:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_CLI_INVALID]")
    import hashlib
    try:
        if (not stat.S_ISREG(plan_path.lstat().st_mode) or plan_path.resolve(strict=True) != plan_path
                or hashlib.sha256(plan_path.read_bytes()).hexdigest() != plan_sha256):
            raise ValueError("plan path/hash")
        parent = output_root.parent
        if (output_root.exists() or output_root.is_symlink() or not stat.S_ISDIR(parent.lstat().st_mode)
                or parent.resolve(strict=True) != parent):
            raise ValueError("output path")
    except (OSError, ValueError) as exc:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_OUTPUT_INVALID]") from exc
    proof = require_guarded_cuda_trainer_execution()
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_learning_resume",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": False, "resource_proof_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 12000, "internal_seconds": 11970, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def native_provider_hlc_learning_resume_source_bridge(previous_guard_owners, *, producer_commit="aa6f23bb6ad0d867fc23f3604b8399e89b633ed6"):
    """Prove only this resume route differs from the stopped learning generation."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok: raise RuntimeError("[GX1_PROVIDER_HLC_LEARNING_RESUME_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "aa6f23bb6ad0d867fc23f3604b8399e89b633ed6", "PRODUCER_COMMIT")
    guards = {'gx1/contracts/gx1_capped_execution_v1.py': '2a26866baba68182d460a38f556004b043d8aef1aaaa8d21e4eaecc77c534f8c', 'scripts/gx1_capped_run.sh': '313d1848242840f99637b66df7aad46cb3847129cf8675009901ce79fc3a4b31'}
    require(type(previous_guard_owners) is dict and previous_guard_owners == guards, "EXACT_ANCHOR_GUARDS")
    repo = Path(__file__).resolve().parents[2];report = {}
    functions = {"require_native_provider_hlc_learning_resume_execution", "native_provider_hlc_learning_resume_source_bridge"}
    constant = "_NATIVE_PROVIDER_HLC_LEARNING_RESUME_GUARD_SHELL_ADDITIONS"
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_ANCHOR_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            old = ast.parse(original);tree = ast.parse(current)
            names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            require(len(names) == len(set(names)) and functions <= set(names), "EXACT_NEW_FUNCTIONS")
            nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == constant]
            require(len(nodes) == 1 and ast.literal_eval(nodes[0].value) == _NATIVE_PROVIDER_HLC_LEARNING_RESUME_GUARD_SHELL_ADDITIONS, "EXACT_ROUTE_CONSTANT")
            tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in functions or n is nodes[0])]
            normalized = ast.dump(tree, include_attributes=False)
            require(normalized == ast.dump(old, include_attributes=False), "ALL_OLD_PYTHON_AST_UNCHANGED")
        else:
            text = current.decode();require(len(_NATIVE_PROVIDER_HLC_LEARNING_RESUME_GUARD_SHELL_ADDITIONS) == 5, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_LEARNING_RESUME_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_NEW_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            require(text.encode() == original, "ALL_OLD_SHELL_BYTES_UNCHANGED");normalized = text
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2, "old_guard_routes_preserved": True, "owners": report}


# BEGIN GX1 PROVIDER HLC ALL TF GUARD ROUTES 20261124 001
_NATIVE_PROVIDER_HLC_ALL_TF_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 STATE\n', 'before', '# BEGIN GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 STATE\nNATIVE_PROVIDER_HLC_ALL_TF_INITIAL=false\nNATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256=\nNATIVE_PROVIDER_HLC_ALL_TF_REPLAY=false\nNATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256=\nNATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE=\n# END GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 STATE\n'), ('validate_target_command() {\n', 'before', '# BEGIN GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 MATCHERS\nmatches_bound_native_provider_hlc_all_tf_initial() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_002.json"\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_INITIAL_MODULE" \\\n    && "$4" == --all-tf-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_all_tf_initial() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC INITIAL requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_all_tf_initial "$@" || {\n    echo "FATAL: provider HLC INITIAL CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local initial_output=/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_002\n  [[ ! -e "$initial_output" && ! -L "$initial_output" \\\n    && -d "${initial_output%/*}" && ! -L "${initial_output%/*}" \\\n    && "$(readlink -f "${initial_output%/*}")" == "${initial_output%/*}" ]] || {\n    echo "FATAL: provider HLC INITIAL output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_ALL_TF_INITIAL=true\n  NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$initial_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n\nmatches_bound_native_provider_hlc_all_tf_replay() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ALL_TF_COLD_REPLAY_20261124_001.json"\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_REPLAY_MODULE" \\\n    && "$4" == --all-tf-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --lane && ( "$7" == warm || "$7" == cold ) ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_all_tf_replay() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC replay requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_all_tf_replay "$@" || {\n    echo "FATAL: provider HLC replay CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local replay_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_COLD_REPLAY_20261124_001_$7"\n  [[ ! -e "$replay_output" && ! -L "$replay_output" \\\n    && -d "${replay_output%/*}" && ! -L "${replay_output%/*}" \\\n    && "$(readlink -f "${replay_output%/*}")" == "${replay_output%/*}" ]] || {\n    echo "FATAL: provider HLC replay output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_ALL_TF_REPLAY=true\n  NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256="$5"\n  NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$replay_output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 DISPATCH\n  if [[ "${4:-}" == --all-tf-plan-sha256 ]]; then\n    case "${3:-}" in\n      "$NATIVE_PROVIDER_HLC_INITIAL_MODULE")\n        configure_native_provider_hlc_all_tf_initial "$@"; return ;;\n      "$NATIVE_PROVIDER_HLC_REPLAY_MODULE")\n        configure_native_provider_hlc_all_tf_replay "$@"; return ;;\n      *)\n        echo "FATAL: ALL-TF plan flag requires its exact native module" >&2\n        exit 75 ;;\n    esac\n  fi\n# END GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 DISPATCH\n'), ('# BEGIN GX1 PROVIDER HLC INITIAL ROUTE 20261123 001 NESTED\n', 'before', '# BEGIN GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 NESTED\n# BEGIN GX1 PROVIDER HLC ALL TF INITIAL ROUTE 20261124 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL:-false}" == "$NATIVE_PROVIDER_HLC_ALL_TF_INITIAL" ]] || {\n    echo "FATAL: nested provider HLC INITIAL mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_ALL_TF_INITIAL" == true ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 3600 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 3570 \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == 0 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == 1 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested provider HLC INITIAL plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 PROVIDER HLC ALL TF INITIAL ROUTE 20261124 001 NESTED\n# BEGIN GX1 PROVIDER HLC ALL TF REPLAY ROUTE 20261124 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY:-false}" == "$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY" ]] || {\n    echo "FATAL: nested provider HLC replay mode differs from protected parent" >&2\n    exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY" == true ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE" \\\n      && ( "$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE" == warm || "$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE" == cold ) \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == canonical \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == 1800 \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == 1770 \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == 0 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == 1 \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == 250 \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == 75 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == 12288 \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == 80 \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == 125 \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == 8589934592 \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == 8589934592 ]] || {\n      echo "FATAL: nested provider HLC replay plan/deadline/hardware differs from protected parent" >&2\n      exit 75\n    }\n  fi\n# END GX1 PROVIDER HLC ALL TF REPLAY ROUTE 20261124 001 NESTED\n# END GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 NESTED\n'), ('  --setenv=GX1_NATIVE_PROVIDER_HLC_INITIAL="$NATIVE_PROVIDER_HLC_INITIAL" \\\n', 'before', '  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL="$NATIVE_PROVIDER_HLC_ALL_TF_INITIAL" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256="$NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY="$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256="$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE="$NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE" \\\n'))


def require_native_provider_hlc_all_tf_initial_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Read-only full TRAIN containment; no optimizer or training authority."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256_INVALID]")
    _native_provider_hlc_all_tf_bound_plan(plan_sha256=plan_sha256, lane=None)
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL": "true",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3570",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    basename = "NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_002"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / basename
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_all_tf_initial",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def require_native_provider_hlc_all_tf_replay_execution(*, plan_sha256: str, lane: str) -> dict[str, Any]:
    """Contain only the exact technical replay; its leaf owns optimizer admission."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256_INVALID]")
    if type(lane) is not str or lane not in ("warm", "cold"):
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE_INVALID]")
    _native_provider_hlc_all_tf_bound_plan(plan_sha256=plan_sha256, lane=lane)
    proof = _require_provider_hlc_all_tf_replay_environment(plan_sha256, lane)
    basename = "NATIVE_PROVIDER_HLC_ALL_TF_COLD_REPLAY_20261124_001"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / (basename + "_" + lane)
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_all_tf_replay", "lane": lane,
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": False, "resource_proof_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 1800, "internal_seconds": 1770, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def _native_provider_hlc_all_tf_bound_plan(*, plan_sha256, lane):
    """Bind the new command and None-policy plan before any CUDA allocation."""
    import hashlib
    import json
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_BINDING_" + reason + "]")
    require(type(plan_sha256) is str and re.fullmatch("[0-9a-f]{64}", plan_sha256) is not None, "SHA")
    require(lane is None or type(lane) is str and lane in ("warm", "cold"), "LANE")
    repo = Path(__file__).resolve().parents[2]
    basename = ("NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_002" if lane is None
                else "NATIVE_PROVIDER_HLC_ALL_TF_COLD_REPLAY_20261124_001")
    owner = ("native_future_state_provider_hlc_initial_v1.py" if lane is None
             else "native_provider_hlc_replay_v1.py")
    arguments = ["--all-tf-plan-sha256", plan_sha256]
    if lane is not None:
        arguments += ["--lane", lane]
    if sys.argv[-1:] == ["--preflight"]:
        arguments += ["--preflight"]
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / "gx1/audit" / owner
            and Path(sys.executable).absolute() == repo / ".venv/bin/python"
            and sys.argv[1:] == arguments, "EXACT_ARGV")
    plan_path = repo / "configs/research" / (basename + ".json")
    root = Path("/home/andre2/GX1_RUNS") / (basename + ("_" + lane if lane is not None else ""))
    require(plan_path.is_file() and not plan_path.is_symlink() and plan_path.resolve() == plan_path, "CANONICAL_PLAN")
    require(not root.exists() and not root.is_symlink() and root.parent.is_dir()
            and not root.parent.is_symlink() and root.parent.resolve() == root.parent, "FRESH_ROOT")
    try:
        raw = plan_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == plan_sha256, "PLAN_SHA")
        plan = json.loads(raw)
    except (OSError, ValueError, UnicodeError) as error:
        raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_BINDING_PLAN_JSON]") from error
    require(type(plan) is dict and plan.get("stage") == basename.lower(), "PLAN_STAGE")
    recipe, contract = plan.get("recipe"), plan.get("model_contract")
    require(type(recipe) is dict and "backbone_gradient_policy" in recipe
            and recipe["backbone_gradient_policy"] is None and type(contract) is dict
            and "backbone_gradient_policy" not in contract
            and contract.get("contract_sha256") == "6d6ac22819e54c7b12aebcf4e1afe27b990d8a4d90d16500e352c7353d99cca0",
            "EXPLICIT_NONE_CONTRACT")
    if lane is None:
        require(plan.get("output_root") == str(root), "PLAN_ROOT")
    else:
        require(plan.get("output_roots") == {name: str(root.parent / (basename + "_" + name))
                                           for name in ("warm", "cold")}, "PLAN_ROOTS")


def _native_provider_hlc_all_tf_source_bridge(previous_guard_owners, *, producer_commit):
    """Remove only exact ALL-TF additions and prove both f33 parent files."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "f33da18dd6a0e3d59e4876fa26f8e62ec5ab97b8", "PRODUCER_COMMIT")
    guards = {
        "gx1/contracts/gx1_capped_execution_v1.py": "bbe6d6fe74ae289365759718bef1b045550c8250df08f937d87716b93a6d2c90",
        "scripts/gx1_capped_run.sh": "ca334f3e843bd0d227883b783421c6bbc475a808b3b9a3d8c4ef6a0b622c5cc1",
    }
    require(type(previous_guard_owners) is dict and previous_guard_owners == guards, "EXACT_ANCHOR_GUARDS")
    repo = Path(__file__).resolve().parents[2]
    functions = {
        "_native_provider_hlc_all_tf_bound_plan", "_native_provider_hlc_all_tf_source_bridge",
        "require_native_provider_hlc_all_tf_initial_execution", "require_native_provider_hlc_all_tf_replay_execution",
        "native_provider_hlc_all_tf_initial_source_bridge", "native_provider_hlc_all_tf_replay_source_bridge",
    }
    report = {}
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_ANCHOR_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            begin = b"# BEGIN GX1 PROVIDER HLC ALL TF GUARD ROUTES 20261124 001\n"
            end = b"# END GX1 PROVIDER HLC ALL TF GUARD ROUTES 20261124 001\n\n"
            require(current.count(begin) == current.count(end) == 1, "SINGLE_ADDITIVE_BLOCK")
            first, tail = current.split(begin)
            block, last = tail.split(end)
            nodes = ast.parse(block).body
            found = [node.name for node in nodes if isinstance(node, ast.FunctionDef)]
            require(set(found) == functions and len(found) == len(functions), "EXACT_ADDITIVE_FUNCTIONS")
            constants = [node for node in nodes if isinstance(node, ast.Assign)]
            require(len(nodes) == len(functions) + 1 and len(constants) == 1
                    and len(constants[0].targets) == 1 and isinstance(constants[0].targets[0], ast.Name)
                    and constants[0].targets[0].id == "_NATIVE_PROVIDER_HLC_ALL_TF_GUARD_SHELL_ADDITIONS"
                    and ast.literal_eval(constants[0].value) == _NATIVE_PROVIDER_HLC_ALL_TF_GUARD_SHELL_ADDITIONS,
                    "EXACT_ROUTE_CONSTANT")
            normalized = first + last
            require(normalized == original, "ALL_OLD_PYTHON_BYTES_UNCHANGED")
        else:
            normalized = current.decode()
            require(len(_NATIVE_PROVIDER_HLC_ALL_TF_GUARD_SHELL_ADDITIONS) == 5, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_ALL_TF_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(normalized.count(fragment) == normalized.count(composite) == 1, "EXACT_SHELL_INSERTION")
                normalized = normalized.replace(composite, anchor, 1)
            normalized = normalized.encode()
            require(normalized == original, "ALL_OLD_SHELL_BYTES_UNCHANGED")
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "old_guard_routes_preserved": True, "owners": report}


def native_provider_hlc_all_tf_initial_source_bridge(previous_guard_owners, *,
        producer_commit="f33da18dd6a0e3d59e4876fa26f8e62ec5ab97b8"):
    return _native_provider_hlc_all_tf_source_bridge(previous_guard_owners, producer_commit=producer_commit)


def native_provider_hlc_all_tf_replay_source_bridge(previous_guard_owners, *,
        producer_commit="f33da18dd6a0e3d59e4876fa26f8e62ec5ab97b8"):
    return _native_provider_hlc_all_tf_source_bridge(previous_guard_owners, producer_commit=producer_commit)
# END GX1 PROVIDER HLC ALL TF GUARD ROUTES 20261124 001

# BEGIN GX1 ALL TF INITIAL SEGMENT GUARD ROUTE 20261124 003
_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_SEGMENT_GUARD_SHELL_ADDITIONS = (('validate_target_command() {\n', 'before', '# BEGIN GX1 ALL TF INITIAL SEGMENT ROUTE 20261124 003 MATCHERS\nmatches_bound_native_provider_hlc_all_tf_initial_segment() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_INITIAL_MODULE" \\\n    && "$4" == --all-tf-score-segment-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local base_root=/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_003\n  local plan_dir="$base_root/PLANS"\n  local expected_plan="$plan_dir/$5.json"\n  [[ -d "$base_root" && ! -L "$base_root" && "$(readlink -f "$base_root")" == "$base_root" \\\n    && -d "$plan_dir" && ! -L "$plan_dir" && "$(readlink -f "$plan_dir")" == "$plan_dir" \\\n    && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_all_tf_initial_segment() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC INITIAL requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_provider_hlc_all_tf_initial_segment "$@" || {\n    echo "FATAL: provider HLC INITIAL CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local initial_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_003/SEGMENT_$5"\n  [[ ! -e "$initial_output" && ! -L "$initial_output" \\\n    && -d "${initial_output%/*}" && ! -L "${initial_output%/*}" \\\n    && "$(readlink -f "${initial_output%/*}")" == "${initial_output%/*}" ]] || {\n    echo "FATAL: provider HLC INITIAL output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_ALL_TF_INITIAL=true\n  NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$initial_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n\n# END GX1 ALL TF INITIAL SEGMENT ROUTE 20261124 003 MATCHERS\n\n'), ('validate_target_command() {\n', 'after', '# BEGIN GX1 ALL TF INITIAL SEGMENT ROUTE 20261124 003 DISPATCH\n  if [[ "${4:-}" == --all-tf-score-segment-plan-sha256 ]]; then\n    configure_native_provider_hlc_all_tf_initial_segment "$@"\n    return\n  fi\n# END GX1 ALL TF INITIAL SEGMENT ROUTE 20261124 003 DISPATCH\n'))


def require_native_provider_hlc_all_tf_initial_segment_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Read-only full TRAIN containment; no optimizer or training authority."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256_INVALID]")
    bound = _native_provider_hlc_all_tf_initial_segment_bound_plan(plan_sha256=plan_sha256)
    proof = _require_provider_hlc_all_tf_initial_environment(plan_sha256)
    plan_path = Path(bound["plan"]["path"])
    output_root = Path(bound["output_root"])
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_all_tf_initial_segment",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": True,
            "base_plan": bound["base_plan"], "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def _native_provider_hlc_all_tf_initial_segment_bound_plan(*, plan_sha256):
    """Allow only SHA-named scoring segments inside the fixed fresh003 lineage."""
    import hashlib
    import json
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_PROVIDER_HLC_INITIAL_SEGMENT_BINDING_" + reason + "]")
    require(type(plan_sha256) is str and re.fullmatch("[0-9a-f]{64}", plan_sha256) is not None, "SHA")
    repo = Path(__file__).resolve().parents[2]
    arguments = ["--all-tf-score-segment-plan-sha256", plan_sha256]
    if sys.argv[-1:] == ["--preflight"]:
        arguments += ["--preflight"]
    require(Path.cwd().resolve() == repo
            and Path(sys.argv[0]).resolve() == repo / "gx1/audit/native_future_state_provider_hlc_initial_v1.py"
            and Path(sys.executable).absolute() == repo / ".venv/bin/python"
            and sys.argv[1:] == arguments, "EXACT_ARGV")
    basename = "NATIVE_PROVIDER_HLC_ALL_TF_WHOLE_TRAIN_INITIAL_20261124_003"
    base_root = Path("/home/andre2/GX1_RUNS") / basename
    plans = base_root / "PLANS"
    require(base_root.is_dir() and not base_root.is_symlink() and base_root.resolve() == base_root
            and plans.is_dir() and not plans.is_symlink() and plans.resolve() == plans, "CANONICAL_BASE_ROOT")
    plan_path = plans / (plan_sha256 + ".json")
    output_root = base_root / ("SEGMENT_" + plan_sha256)
    require(not output_root.exists() and not output_root.is_symlink(), "FRESH_SEGMENT_ROOT")
    def read_bound(path, digest):
        require(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) is not None, "REFERENCE_SHA")
        require(path.is_file() and not path.is_symlink() and path.resolve() == path, "CANONICAL_PLAN")
        try:
            raw = path.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == digest, "PLAN_SHA")
            value = json.loads(raw)
        except (OSError, ValueError, UnicodeError) as error:
            raise RuntimeError("[GX1_PROVIDER_HLC_INITIAL_SEGMENT_BINDING_PLAN_JSON]") from error
        require(type(value) is dict, "PLAN_OBJECT")
        return value
    segment = read_bound(plan_path, plan_sha256)
    require(segment.get("schema_version") == "gx1_native_provider_hlc_all_tf_initial_segment_plan_v1"
            and segment.get("stage") == basename.lower() and segment.get("base_root") == str(base_root)
            and "plan_path" not in segment and "output_root" not in segment, "SEGMENT_SCHEMA")
    base_ref = segment.get("base_plan")
    base_path = repo / "configs/research" / (basename + ".json")
    require(type(base_ref) is dict and set(base_ref) == {"path", "sha256"}
            and base_ref["path"] == str(base_path), "FIXED_BASE_PLAN")
    base = read_bound(base_path, base_ref["sha256"])
    require(base.get("schema_version") == "gx1_native_provider_hlc_all_tf_resumable_initial_base_plan_v1"
            and base.get("stage") == basename.lower() and base.get("output_root") == str(base_root), "BASE_SCHEMA")
    recipe = {'backbone_gradient_policy': None, 'batch_rows': 256, 'batches': 1385, 'drop_last': False, 'last_rows': 246, 'no_optimization': True, 'rows': 354550, 'seed': 20260911, 'shuffle': False}
    execution = {'GPU_core_stop_C': 75, 'GPU_memory_stop_C': 80, 'GPU_power_draw_stop_W': 250, 'GPU_power_limit_W': 250, 'class': 'trainer', 'cpu_affinity': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'cuda_peak_reserved_bytes_max': 12884901888, 'device': 'cuda:0', 'host_CPU_package_stop_W': 125, 'host_CPU_stop_C': 80, 'host_min_available_bytes': 8589934592, 'host_min_commit_headroom_bytes': 8589934592, 'internal_seconds': 3570, 'kill_after_seconds': 10, 'memory': '20G', 'numerical_threads': 8, 'outer_seconds': 3600, 'swap': '512M', 'tasks_max': 128, 'watchdog_interval_seconds': 1}
    for value in (base, segment):
        contract = value.get("model_contract")
        require(value.get("recipe") == recipe and value.get("execution") == execution
                and type(contract) is dict and "backbone_gradient_policy" not in contract
                and contract.get("contract_sha256") == "6d6ac22819e54c7b12aebcf4e1afe27b990d8a4d90d16500e352c7353d99cca0",
                "NONE_WHOLE_TRAIN_CONTRACT")
    require(segment["model_contract"] == base["model_contract"], "SAME_BASE_MODEL")
    return {"base_plan": base_ref, "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "output_root": str(output_root)}


def native_provider_hlc_all_tf_initial_segment_source_bridge(previous_guard_owners, *,
        producer_commit="9d7b39da9214f74dcf6a7b8bf1a0fd3a719da29f"):
    """Prove exact scoring-route additions, then retain the earlier f33 byte proof."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_PROVIDER_HLC_INITIAL_SEGMENT_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "9d7b39da9214f74dcf6a7b8bf1a0fd3a719da29f", "PRODUCER_COMMIT")
    parents = {"gx1/contracts/gx1_capped_execution_v1.py": "926fbdf60e1a4204b3f4c38a39440d519a3a62b6c2cc76e4b5d8b5bd2db8ca3f",
               "scripts/gx1_capped_run.sh": "0450ec5f0393807c618e7112cb4a67b0ecceba480649b465282543f4d9ca3b66"}
    f33_hashes = {"gx1/contracts/gx1_capped_execution_v1.py": "bbe6d6fe74ae289365759718bef1b045550c8250df08f937d87716b93a6d2c90",
                  "scripts/gx1_capped_run.sh": "ca334f3e843bd0d227883b783421c6bbc475a808b3b9a3d8c4ef6a0b622c5cc1"}
    require(type(previous_guard_owners) is dict and previous_guard_owners == parents, "EXACT_PARENT_GUARDS")
    repo = Path(__file__).resolve().parents[2]
    report = {}
    for name, digest in parents.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_PARENT_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            begin = b"# BEGIN GX1 ALL TF INITIAL SEGMENT GUARD ROUTE 20261124 003\n"
            end = b"# END GX1 ALL TF INITIAL SEGMENT GUARD ROUTE 20261124 003\n\n"
            require(current.count(begin) == current.count(end) == 1, "SINGLE_ADDITIVE_BLOCK")
            first, tail = current.split(begin); block, last = tail.split(end)
            nodes = ast.parse(block).body
            functions = {"require_native_provider_hlc_all_tf_initial_segment_execution",
                         "_native_provider_hlc_all_tf_initial_segment_bound_plan",
                         "native_provider_hlc_all_tf_initial_segment_source_bridge"}
            names = [node.name for node in nodes if isinstance(node, ast.FunctionDef)]
            constants = [node for node in nodes if isinstance(node, ast.Assign)]
            require(set(names) == functions and len(names) == len(functions) and len(nodes) == 4
                    and len(constants) == 1 and len(constants[0].targets) == 1
                    and isinstance(constants[0].targets[0], ast.Name)
                    and constants[0].targets[0].id == "_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_SEGMENT_GUARD_SHELL_ADDITIONS"
                    and ast.literal_eval(constants[0].value) == _NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_SEGMENT_GUARD_SHELL_ADDITIONS,
                    "EXACT_ADDITIVE_SYMBOLS")
            normalized = first + last
            old_begin = b"# BEGIN GX1 PROVIDER HLC ALL TF GUARD ROUTES 20261124 001\n"
            old_end = b"# END GX1 PROVIDER HLC ALL TF GUARD ROUTES 20261124 001\n\n"
            require(original.count(old_begin) == original.count(old_end) == 1, "PARENT_ALL_TF_BLOCK")
            first, tail = original.split(old_begin); _, last = tail.split(old_end)
            f33 = first + last
        else:
            text = current.decode()
            require(len(_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_SEGMENT_GUARD_SHELL_ADDITIONS) == 2, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_SEGMENT_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            normalized = text.encode()
            text = original.decode()
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_ALL_TF_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "PARENT_ALL_TF_INSERTION")
                text = text.replace(composite, anchor, 1)
            f33 = text.encode()
        require(normalized == original, "ALL_PARENT_BYTES_UNCHANGED")
        reference = subprocess.check_output(["git", "show", "f33da18dd6a0e3d59e4876fa26f8e62ec5ab97b8:" + name], cwd=repo)
        require(f33 == reference and hashlib.sha256(f33).hexdigest() == f33_hashes[name], "FULL_F33_BYTES_PRESERVED")
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized).hexdigest(), "f33_sha256": f33_hashes[name]}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "old_guard_routes_preserved": True, "f33_guard_routes_preserved": True, "owners": report}
# END GX1 ALL TF INITIAL SEGMENT GUARD ROUTE 20261124 003

# BEGIN GX1 ALL TF LEARNING GUARD ROUTE 20261124 001
_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS = (
    ('# BEGIN GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 STATE\n', 'before', '# BEGIN GX1 ALL TF LEARNING ROUTE 20261124 001 STATE\nNATIVE_PROVIDER_HLC_ALL_TF_LEARNING=false\nNATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256=\nNATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE=\n# END GX1 ALL TF LEARNING ROUTE 20261124 001 STATE\n'),
    ('validate_target_command() {\n', 'before', '# BEGIN GX1 ALL TF LEARNING ROUTE 20261124 001 MATCHERS\nmatches_bound_native_provider_hlc_all_tf_learning() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan\n  case "$3:$4" in\n    "$NATIVE_PROVIDER_HLC_LEARNING_MODULE:--all-tf-learning-plan-sha256")\n      expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ALL_TF_ONE_EPOCH_20261124_002.json" ;;\n    "$NATIVE_PROVIDER_HLC_LEARNING_MODULE:--all-tf-learning-resume-plan-sha256")\n      expected_plan="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_ONE_EPOCH_20261124_002/RECOVERY_PLANS/$5.json" ;;\n    gx1.audit.native_provider_hlc_block_order_v1:--block-order-plan-sha256)\n      expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ALL_TF_BLOCK_ORDER_20261124_001.json" ;;\n    gx1.audit.native_provider_hlc_block_order_v1:--block-order-resume-plan-sha256)\n      expected_plan="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_BLOCK_ORDER_20261124_001/RECOVERY_PLANS/$5.json" ;;\n    gx1.audit.native_provider_hlc_row_membership_fit_v1:--row-membership-plan-sha256)\n      expected_plan="$REPO_ROOT/configs/research/NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_ONE_EPOCH_20261125_001.json" ;;\n    gx1.audit.native_provider_hlc_row_membership_fit_v1:--row-membership-resume-plan-sha256)\n      expected_plan="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_ONE_EPOCH_20261125_001/RECOVERY_PLANS/$5.json" ;;\n    *) return 1 ;;\n  esac\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_provider_hlc_all_tf_learning() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: ALL-TF learning requires exact canonical trainer containment" >&2; exit 75\n  }\n  matches_bound_native_provider_hlc_all_tf_learning "$@" || {\n    echo "FATAL: ALL-TF learning requires its exact canonical command/plan" >&2; exit 75\n  }\n  local learning_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_ONE_EPOCH_20261124_002"\n  local learning_mode=main learning_env_name\n  if [[ "$3" == gx1.audit.native_provider_hlc_block_order_v1 ]]; then\n    learning_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ALL_TF_BLOCK_ORDER_20261124_001"\n  fi\n  if [[ "$3" == gx1.audit.native_provider_hlc_row_membership_fit_v1 ]]; then\n    learning_output="/home/andre2/GX1_RUNS/NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_ONE_EPOCH_20261125_001"\n  fi\n  if [[ "$4" == --all-tf-learning-resume-plan-sha256 || "$4" == --block-order-resume-plan-sha256 || "$4" == --row-membership-resume-plan-sha256 ]]; then\n    learning_output="$learning_output/RECOVERY_$5"\n    learning_mode=resume\n  fi\n  [[ ! -e "$learning_output" && ! -L "$learning_output" \\\n    && -d "${learning_output%/*}" && ! -L "${learning_output%/*}" \\\n    && "$(readlink -f "${learning_output%/*}")" == "${learning_output%/*}" ]] || {\n    echo "FATAL: ALL-TF learning requires a fresh output in its canonical parent" >&2; exit 75\n  }\n  for learning_env_name in ${!GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING@}; do\n    case "$learning_env_name" in\n      GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING|GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256|GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE) ;;\n      *) echo "FATAL: unknown ALL-TF learning environment field" >&2; exit 75 ;;\n    esac\n  done\n  [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL:-false}" == false \\\n    && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-false}" == false \\\n    && "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-false}" == false \\\n    && "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY:-false}" == false \\\n    && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_LEARNING:-false}" == false \\\n    && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME:-false}" == false \\\n    && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-false}" == false \\\n    && "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" == "" \\\n    && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" == "" ]] || {\n    echo "FATAL: ALL-TF learning forbids mixed legacy modes/plans/lanes" >&2; exit 75\n  }\n  if [[ -n "${GX1_CAPPED_CLASS:-}${GX1_CAPPED_MEMORY_BYTES:-}${GX1_CAPPED_SWAP_BYTES:-}${GX1_CAPPED_TASKS_MAX:-}" ]]; then\n    [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING:-}" == true \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256:-}" == "$5" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE:-}" == "$learning_mode" ]] || {\n      echo "FATAL: ALL-TF learning mode/plan differs from protected parent" >&2; exit 75\n    }\n  else\n    [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING:-false}" == false \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256:-}" \\\n      && -z "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE:-}" ]] || {\n      echo "FATAL: unprotected ALL-TF learning environment pollution" >&2; exit 75\n    }\n  fi\n  NATIVE_PROVIDER_HLC_ALL_TF_LEARNING=true\n  NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256="$5"\n  NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE="$learning_mode"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$learning_output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 ALL TF LEARNING ROUTE 20261124 001 MATCHERS\n\n'),
    ('validate_target_command() {\n', 'after', '# BEGIN GX1 ALL TF LEARNING ROUTE 20261124 001 DISPATCH\n  local all_tf_learning_arg all_tf_learning_reference=false\n  for all_tf_learning_arg in "$@"; do\n    case "$all_tf_learning_arg" in\n      --all-tf-learning-plan-sha256|--all-tf-learning-plan-sha256=*|--all-tf-learning-resume-plan-sha256|--all-tf-learning-resume-plan-sha256=*|--block-order-plan-sha256|--block-order-plan-sha256=*|--block-order-resume-plan-sha256|--block-order-resume-plan-sha256=*|gx1.audit.native_provider_hlc_block_order_v1|*/gx1/audit/native_provider_hlc_block_order_v1.py|gx1/audit/native_provider_hlc_block_order_v1.py|--row-membership-plan-sha256|--row-membership-plan-sha256=*|--row-membership-resume-plan-sha256|--row-membership-resume-plan-sha256=*|gx1.audit.native_provider_hlc_row_membership_fit_v1|*/gx1/audit/native_provider_hlc_row_membership_fit_v1.py|gx1/audit/native_provider_hlc_row_membership_fit_v1.py)\n        all_tf_learning_reference=true ;;\n    esac\n  done\n  if [[ "$all_tf_learning_reference" == true ]]; then\n    configure_native_provider_hlc_all_tf_learning "$@"\n    return\n  fi\n# END GX1 ALL TF LEARNING ROUTE 20261124 001 DISPATCH\n'),
    ('# BEGIN GX1 PROVIDER HLC LEARNING RESUME ROUTE 20261123 001 NESTED\n', 'before', '# BEGIN GX1 ALL TF LEARNING ROUTE 20261124 001 NESTED\n  [[ "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING:-false}" == "$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256" \\\n    && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE" ]] || {\n    echo "FATAL: nested ALL-TF learning mode/plan differs from protected parent" >&2; exit 75\n  }\n  if [[ "$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING" == true ]]; then\n    [[ "${GX1_CAPPED_MEMORY_BYTES:-}" == "21474836480" \\\n      && "${GX1_CAPPED_SWAP_BYTES:-}" == "536870912" \\\n      && "${GX1_CAPPED_TASKS_MAX:-}" == "128" \\\n      && "${OMP_NUM_THREADS:-}" == "8" \\\n      && "${MKL_NUM_THREADS:-}" == "8" \\\n      && "${OPENBLAS_NUM_THREADS:-}" == "8" \\\n      && "${NUMEXPR_NUM_THREADS:-}" == "8" \\\n      && "${VECLIB_MAXIMUM_THREADS:-}" == "8" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL:-}" == "false" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL:-}" == "false" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY:-}" == "false" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY:-}" == "false" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_LEARNING:-}" == "false" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME:-}" == "false" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_TRAINING_LANE:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS:-}" == "false" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CUDA_LANE:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE:-}" == "" \\\n      && "${GX1_TRAINER_MAX_WALL_SECONDS:-}" == "12000" \\\n      && "${GX1_TRAINER_MODEL_MAX_WALL_SECONDS:-}" == "11970" \\\n      && "${GX1_TRAINER_ATTENDED_STAGE_REQUIRED:-}" == "false" \\\n      && "${GX1_TRAINER_GPU_INDEX:-}" == "0" \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W:-}" == "250" \\\n      && "${GX1_TRAINER_GPU_MAX_POWER_DRAW_W:-}" == "250" \\\n      && "${GX1_TRAINER_GPU_MAX_CORE_TEMP_C:-}" == "75" \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C:-}" == "80" \\\n      && "${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB:-}" == "12288" \\\n      && "${GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS:-}" == "1" \\\n      && "${GX1_TRAINER_CPU_MAX_TEMP_C:-}" == "80" \\\n      && "${GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W:-}" == "125" \\\n      && "${GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES:-}" == "8589934592" \\\n      && "${GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES:-}" == "8589934592" \\\n      && "${GX1_POWER_BENCHMARK_SCOPE_JSON:-}" == "" \\\n      && "${GX1_POWER_BENCHMARK_SCOPE_SHA256:-}" == "" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING:-}" == "true" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256" \\\n      && "${GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE:-}" == "$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE" \\\n      && "${GX1_CAPPED_CLASS:-}" == "trainer" \\\n      && "${GX1_CUDA_PRODUCER_GUARD:-}" == "false" \\\n      && "${GX1_TRAINER_DEVICE:-}" == "cuda" \\\n      && "${GX1_TRAINER_EXECUTION_MODE:-}" == "canonical" \\\n      && "${BLIS_NUM_THREADS:-}" == "8" \\\n      && "${ARROW_NUM_THREADS:-}" == "1" \\\n      && "${POLARS_MAX_THREADS:-}" == "1" ]] || {\n      echo "FATAL: nested ALL-TF learning resources or mixed modes differ from protected parent" >&2; exit 75\n    }\n  fi\n# END GX1 ALL TF LEARNING ROUTE 20261124 001 NESTED\n'),
    ('  --setenv=GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME="$NATIVE_PROVIDER_HLC_LEARNING_RESUME" \\\n', 'before', '  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING="$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256="$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE="$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE" \\\n'),
)


def _native_provider_hlc_all_tf_learning_bound_plan(*, plan_sha256, mode):
    """Bind a fresh None-policy full-TRAIN fit/recovery before the kernel proof."""
    import hashlib
    import json
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_LEARNING_BINDING_" + reason + "]")
    require(type(plan_sha256) is str and re.fullmatch("[0-9a-f]{64}", plan_sha256) is not None,
            "PLAN_SHA256_INVALID")
    require(type(mode) is str and mode in ("main", "resume"), "MODE_INVALID")
    repo = Path(__file__).resolve().parents[2]
    require(str(repo) == "/home/andre2/src/GX1_CURRENT" and Path.cwd().resolve(strict=True) == repo,
            "CWD_INVALID")
    row_flag = "--row-membership-plan-sha256" if mode == "main" else "--row-membership-resume-plan-sha256"
    row_membership = sys.orig_argv[1:4] == ["-m", "gx1.audit.native_provider_hlc_row_membership_fit_v1", row_flag]
    block_flag = "--block-order-plan-sha256" if mode == "main" else "--block-order-resume-plan-sha256"
    block_order = sys.orig_argv[1:4] == ["-m", "gx1.audit.native_provider_hlc_block_order_v1", block_flag]
    basename = ("NATIVE_PROVIDER_HLC_ALL_TF_BLOCK_ORDER_20261124_001" if block_order
                else "NATIVE_PROVIDER_HLC_ALL_TF_ONE_EPOCH_20261124_002")
    if row_membership:
        basename = "NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_ONE_EPOCH_20261125_001"
    base = Path("/home/andre2/GX1_RUNS") / basename
    plan_path = (repo / "configs/research" / (basename + ".json") if mode == "main"
                 else base / "RECOVERY_PLANS" / (plan_sha256 + ".json"))
    output = base if mode == "main" else base / ("RECOVERY_" + plan_sha256)
    flag = "--all-tf-learning-plan-sha256" if mode == "main" else "--all-tf-learning-resume-plan-sha256"
    module = "gx1.audit.native_provider_hlc_learning_v1"
    if block_order:
        module, flag = "gx1.audit.native_provider_hlc_block_order_v1", block_flag
    if row_membership:
        module, flag = "gx1.audit.native_provider_hlc_row_membership_fit_v1", row_flag
    command = [str(repo / ".venv/bin/python"), "-m", module, flag, plan_sha256]
    require(sys.orig_argv in (command, command + ["--preflight"]) and sys.executable == command[0],
            "CLI_INVALID")
    try:
        require(stat.S_ISREG(plan_path.lstat().st_mode) and plan_path.resolve(strict=True) == plan_path,
                "CANONICAL_PLAN")
        require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
                and not output.parent.is_symlink() and output.parent.resolve(strict=True) == output.parent,
                "FRESH_ROOT")
        raw = plan_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == plan_sha256, "PLAN_SHA")
        plan = json.loads(raw)
    except (OSError, ValueError, UnicodeError) as error:
        raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_LEARNING_BINDING_PLAN_OUTPUT_INVALID]") from error
    schemas = (("gx1_native_provider_hlc_all_tf_one_epoch_plan_v1",) if mode == "main" else
               ("gx1_native_provider_hlc_all_tf_remaining_epoch_plan_v1",
                "gx1_native_provider_hlc_all_tf_remaining_epoch_plan_v2"))
    if block_order:
        schemas = (("gx1_native_provider_hlc_block_order_one_epoch_plan_v1",) if mode == "main" else
                   ("gx1_native_provider_hlc_block_order_remaining_epoch_plan_v1",))
    if row_membership:
        schemas = (("gx1_native_provider_hlc_row_membership_one_epoch_plan_v1",) if mode == "main" else
                   ("gx1_native_provider_hlc_row_membership_remaining_epoch_plan_v1",))
    stage = basename.lower() + ("_recovery" if mode == "resume" else "")
    require(type(plan) is dict and plan.get("schema_version") in schemas and plan.get("stage") == stage,
            "PLAN_IDENTITY")
    require(plan.get("output_root") == str(base) and (mode == "main" or plan.get("output_directory_prefix") == "RECOVERY_"), "PLAN_ROOT")
    recipe, contract = plan.get("recipe"), plan.get("model_contract")
    require(type(recipe) is dict and type(recipe.get("passes")) is int and recipe["passes"] == 1
            and "backbone_gradient_policy" not in recipe
            and "backbone_gradient_policy" in plan and plan["backbone_gradient_policy"] is None
            and type(contract) is dict and "backbone_gradient_policy" not in contract
            and contract.get("contract_sha256") == "6d6ac22819e54c7b12aebcf4e1afe27b990d8a4d90d16500e352c7353d99cca0",
            "EXPLICIT_NONE_ONE_EPOCH_CONTRACT")
    require(plan.get("execution") == {'class': 'trainer', 'device': 'cuda:0', 'memory': '20G', 'swap': '512M', 'numerical_threads': 8, 'cpu_affinity': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'tasks_max': 128, 'outer_seconds': 12000, 'internal_seconds': 11970, 'kill_after_seconds': 10, 'cuda_peak_reserved_bytes_max': 12884901888, 'GPU_core_stop_C': 75, 'GPU_memory_stop_C': 80, 'GPU_power_limit_W': 250, 'GPU_draw_stop_W': 250, 'CPU_stop_C': 80, 'CPU_package_stop_W': 125, 'host_min_available_bytes': 8589934592, 'host_min_commit_headroom_bytes': 8589934592, 'watchdog_interval_seconds': 1}, "EXACT_EXECUTION")
    return plan_path, output


def require_native_provider_hlc_all_tf_learning_execution(*, plan_sha256: str, mode: str = "main") -> dict[str, Any]:
    """Prove fixed resources and isolation; policy/optimizer authority stays with the leaf."""
    plan_path, output = _native_provider_hlc_all_tf_learning_bound_plan(plan_sha256=plan_sha256, mode=mode)
    expected = {'GX1_CAPPED_MEMORY_BYTES': '21474836480',
 'GX1_CAPPED_SWAP_BYTES': '536870912',
 'GX1_CAPPED_TASKS_MAX': '128',
 'OMP_NUM_THREADS': '8',
 'MKL_NUM_THREADS': '8',
 'OPENBLAS_NUM_THREADS': '8',
 'NUMEXPR_NUM_THREADS': '8',
 'VECLIB_MAXIMUM_THREADS': '8',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL': 'false',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256': '',
 'GX1_NATIVE_PROVIDER_HLC_INITIAL': 'false',
 'GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256': '',
 'GX1_NATIVE_PROVIDER_HLC_REPLAY': 'false',
 'GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256': '',
 'GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE': '',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY': 'false',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256': '',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE': '',
 'GX1_NATIVE_PROVIDER_HLC_LEARNING': 'false',
 'GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256': '',
 'GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME': 'false',
 'GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE': 'false',
 'GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE': 'false',
 'GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX': 'false',
 'GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN': 'false',
 'GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_THROUGHPUT': 'false',
 'GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_TRAINING': 'false',
 'GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_TRAINING_LANE': '',
 'GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION': 'false',
 'GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS': 'false',
 'GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_CUDA_LANE': '',
 'GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256': '',
 'GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE': '',
 'GX1_TRAINER_MAX_WALL_SECONDS': '12000',
 'GX1_TRAINER_MODEL_MAX_WALL_SECONDS': '11970',
 'GX1_TRAINER_ATTENDED_STAGE_REQUIRED': 'false',
 'GX1_TRAINER_GPU_INDEX': '0',
 'GX1_TRAINER_GPU_MAX_POWER_LIMIT_W': '250',
 'GX1_TRAINER_GPU_MAX_POWER_DRAW_W': '250',
 'GX1_TRAINER_GPU_MAX_CORE_TEMP_C': '75',
 'GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C': '80',
 'GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB': '12288',
 'GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS': '1',
 'GX1_TRAINER_CPU_MAX_TEMP_C': '80',
 'GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W': '125',
 'GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES': '8589934592',
 'GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES': '8589934592',
 'GX1_POWER_BENCHMARK_SCOPE_JSON': '',
 'GX1_POWER_BENCHMARK_SCOPE_SHA256': '',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING': 'true',
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_PLAN_SHA256': plan_sha256,
 'GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_MODE': mode,
 'GX1_CAPPED_CLASS': 'trainer',
 'GX1_CUDA_PRODUCER_GUARD': 'false',
 'GX1_TRAINER_DEVICE': 'cuda',
 'GX1_TRAINER_EXECUTION_MODE': 'canonical',
 'BLIS_NUM_THREADS': '8',
 'ARROW_NUM_THREADS': '1',
 'POLARS_MAX_THREADS': '1'}
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_PROVIDER_HLC_ALL_TF_LEARNING_ENV_INVALID] field={name}")
    if any(name.startswith("GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING") and name not in expected
           for name in os.environ):
        raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_LEARNING_ENV_POLLUTION]")
    proof = require_guarded_cuda_trainer_execution()
    return {**proof, "class": "trainer", "execution_mode": "canonical",
            "kind": "provider_hlc_all_tf_learning" + ("_resume" if mode == "resume" else ""),
            "mode": mode, "training_authority_granted": False, "optimizer_authority_granted": False,
            "read_only": False, "resource_proof_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output),
            "outer_seconds": 12000, "internal_seconds": 11970, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}


def native_provider_hlc_all_tf_learning_source_bridge(previous_guard_owners, *,
        producer_commit="1d83a588c21af611973afdfda6a7c960fd060436"):
    """Strip only declared fit/recovery additions and prove every anchored guard byte."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_PROVIDER_HLC_ALL_TF_LEARNING_SOURCE_BRIDGE_" + reason + "]")
    require(producer_commit == "1d83a588c21af611973afdfda6a7c960fd060436", "PRODUCER_COMMIT")
    guards = {'gx1/contracts/gx1_capped_execution_v1.py': 'e4fa7ef20eb8fe29ef84e93016e7823540c2c719556aa173e5fc9336b67ff963', 'scripts/gx1_capped_run.sh': 'b23f7471ab0c62b883324319739652982394e7572df554c8ea1fc0c20f59bb45'}
    require(type(previous_guard_owners) is dict and previous_guard_owners == guards, "EXACT_ANCHOR_GUARDS")
    repo = Path(__file__).resolve().parents[2]
    report = {}
    for name, digest in guards.items():
        original = subprocess.check_output(["git", "show", producer_commit + ":" + name], cwd=repo)
        require(hashlib.sha256(original).hexdigest() == digest, "AUTHENTIC_ANCHOR_HASH")
        current = (repo / name).read_bytes()
        if name.endswith(".py"):
            begin = b"# BEGIN GX1 ALL TF LEARNING GUARD ROUTE 20261124 001\n"
            end = b"# END GX1 ALL TF LEARNING GUARD ROUTE 20261124 001\n\n"
            require(current.count(begin) == current.count(end) == 1, "SINGLE_ADDITIVE_BLOCK")
            first, tail = current.split(begin); block, last = tail.split(end)
            nodes = ast.parse(block).body
            functions = {"_native_provider_hlc_all_tf_learning_bound_plan",
                         "require_native_provider_hlc_all_tf_learning_execution",
                         "native_provider_hlc_all_tf_learning_source_bridge"}
            names = [node.name for node in nodes if isinstance(node, ast.FunctionDef)]
            constants = [node for node in nodes if isinstance(node, ast.Assign)]
            require(set(names) == functions and len(names) == len(functions) and len(nodes) == 4
                    and len(constants) == 1 and len(constants[0].targets) == 1
                    and isinstance(constants[0].targets[0], ast.Name)
                    and constants[0].targets[0].id == "_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS"
                    and ast.literal_eval(constants[0].value) == _NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS,
                    "EXACT_ADDITIVE_SYMBOLS")
            normalized = first + last
            require(ast.dump(ast.parse(normalized), include_attributes=False)
                    == ast.dump(ast.parse(original), include_attributes=False), "ALL_OLD_PYTHON_AST_UNCHANGED")
        else:
            text = current.decode()
            require(len(_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS) == 5, "EXACT_FRAGMENT_COUNT")
            for anchor, position, fragment in reversed(_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS):
                composite = fragment + anchor if position == "before" else anchor + fragment
                require(text.count(fragment) == text.count(composite) == 1, "EXACT_SHELL_INSERTION")
                text = text.replace(composite, anchor, 1)
            normalized = text.encode()
        require(normalized == original, "ALL_OLD_GUARD_BYTES_UNCHANGED")
        report[name] = {"original_sha256": digest, "current_sha256": hashlib.sha256(current).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "old_guard_routes_preserved": True, "owners": report}
# END GX1 ALL TF LEARNING GUARD ROUTE 20261124 001

# BEGIN GX1 ROW MEMBERSHIP FIT GUARD BRIDGE 20261125 001
_NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_FIT_GUARD_ANCHOR = "8fd74a76cc45ac7306da4b905c82e9cd9b12976d"


def native_provider_hlc_row_membership_fit_guard_source_bridge(*, producer_commit="8fd74a76cc45ac7306da4b905c82e9cd9b12976d"):
    """Normalize only this exact third namespace to the measured closed parent."""
    import ast
    import hashlib
    import subprocess
    def require(ok, reason):
        if not ok:
            raise RuntimeError("[GX1_ROW_MEMBERSHIP_FIT_GUARD_BRIDGE_" + reason + "]")
    require(producer_commit == _NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_FIT_GUARD_ANCHOR,
            "EXACT_PRODUCER")
    repo = Path(__file__).resolve().parents[2]
    python_name, shell_name = "gx1/contracts/gx1_capped_execution_v1.py", "scripts/gx1_capped_run.sh"
    before_python = subprocess.check_output(["git", "show", producer_commit + ":" + python_name], cwd=repo).decode()
    before_shell = subprocess.check_output(["git", "show", producer_commit + ":" + shell_name], cwd=repo).decode()
    current_python = (repo / python_name).read_text(); current_shell = (repo / shell_name).read_text()
    def named(text, name, assignment=False):
        nodes = [n for n in ast.parse(text).body if
                 (assignment and isinstance(n, ast.Assign) and len(n.targets) == 1
                  and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name)
                 or (not assignment and isinstance(n, ast.FunctionDef) and n.name == name)]
        require(len(nodes) == 1, "EXACT_SOURCE_SYMBOL:" + name)
        return ast.get_source_segment(text, nodes[0]), nodes[0]
    begin = "# BEGIN GX1 ROW MEMBERSHIP FIT GUARD BRIDGE 20261125 001\n"
    end = "# END GX1 ROW MEMBERSHIP FIT GUARD BRIDGE 20261125 001\n\n"
    require(current_python.count(begin) == current_python.count(end) == 1, "ONE_BRIDGE_BLOCK")
    first, tail = current_python.split(begin); body, last = tail.split(end)
    nodes = ast.parse(body).body
    require(len(nodes) == 2 and isinstance(nodes[0], ast.Assign) and len(nodes[0].targets) == 1
            and isinstance(nodes[0].targets[0], ast.Name)
            and nodes[0].targets[0].id == "_NATIVE_PROVIDER_HLC_ROW_MEMBERSHIP_FIT_GUARD_ANCHOR"
            and ast.literal_eval(nodes[0].value) == producer_commit
            and isinstance(nodes[1], ast.FunctionDef)
            and nodes[1].name == "native_provider_hlc_row_membership_fit_guard_source_bridge", "EXACT_BRIDGE_SYMBOLS")
    normalized_python = first + last
    constant = "_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS"
    for name, assignment in (("_native_provider_hlc_all_tf_learning_bound_plan", False), (constant, True)):
        old, _ = named(before_python, name, assignment); now, _ = named(normalized_python, name, assignment)
        require(normalized_python.count(now) == 1, "EXACT_RESTORE_SYMBOL")
        normalized_python = normalized_python.replace(now, old, 1)
    require(normalized_python == before_python, "ALL_OTHER_PYTHON_BYTES")
    _, old_node = named(before_python, constant, True)
    old_parts = ast.literal_eval(old_node.value); new_parts = _NATIVE_PROVIDER_HLC_ALL_TF_LEARNING_GUARD_SHELL_ADDITIONS
    require(len(old_parts) == len(new_parts) == 5 and all(old_parts[i] == new_parts[i] for i in (0, 3, 4)),
            "EXACT_REUSED_STATE_NESTED_EXPORTS")
    normalized_shell = current_shell
    for index in (1, 2):
        old_anchor, old_position, old_fragment = old_parts[index]
        anchor, position, fragment = new_parts[index]
        require((anchor, position) == (old_anchor, old_position)
                and normalized_shell.count(fragment) == 1, "EXACT_SHELL_FRAGMENT")
        normalized_shell = normalized_shell.replace(fragment, old_fragment, 1)
    require(normalized_shell == before_shell, "ALL_OTHER_SHELL_BYTES")
    owners = {}
    for name, before, current, normalized in (
            (python_name, before_python, current_python, normalized_python),
            (shell_name, before_shell, current_shell, normalized_shell)):
        owners[name] = {"original_sha256": hashlib.sha256(before.encode()).hexdigest(),
                        "current_sha256": hashlib.sha256(current.encode()).hexdigest(),
                        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest()}
    return {"producer_commit": producer_commit, "checked_guard_owners": 2,
            "old_guard_routes_preserved": True, "old_numeric_resource_environment_function_unchanged": True,
            "owners": owners}
# END GX1 ROW MEMBERSHIP FIT GUARD BRIDGE 20261125 001

# BEGIN GX1 ALL TF V3 GUARDS 20261125 001
_ALL_TF_V3_GUARD_SHELL_ADDITIONS = (('# BEGIN GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 MATCHERS\n', 'before', '# BEGIN GX1 ALL TF V3 ROUTES 20261125 001 MATCHERS\nmatches_bound_native_all_tf_provider_hlc_v3_initial_segment() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_INITIAL_MODULE" \\\n    && "$4" == --all-tf-v3-score-segment-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local base_root=/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_WHOLE_TRAIN_INITIAL_20261125_001\n  local plan_dir="$base_root/PLANS"\n  local expected_plan="$plan_dir/$5.json"\n  [[ -d "$base_root" && ! -L "$base_root" && "$(readlink -f "$base_root")" == "$base_root" \\\n    && -d "$plan_dir" && ! -L "$plan_dir" && "$(readlink -f "$plan_dir")" == "$plan_dir" \\\n    && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_all_tf_provider_hlc_v3_initial_segment() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC INITIAL requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_all_tf_provider_hlc_v3_initial_segment "$@" || {\n    echo "FATAL: provider HLC INITIAL CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local initial_output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_WHOLE_TRAIN_INITIAL_20261125_001/SEGMENT_$5"\n  [[ ! -e "$initial_output" && ! -L "$initial_output" \\\n    && -d "${initial_output%/*}" && ! -L "${initial_output%/*}" \\\n    && "$(readlink -f "${initial_output%/*}")" == "${initial_output%/*}" ]] || {\n    echo "FATAL: provider HLC INITIAL output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_ALL_TF_INITIAL=true\n  NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$initial_output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n\nmatches_bound_native_all_tf_provider_hlc_v3_replay() {\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_COLD_REPLAY_20261125_001.json"\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" ]] || return 1\n  [[ "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == "$NATIVE_PROVIDER_HLC_REPLAY_MODULE" \\\n    && "$4" == --all-tf-v3-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --lane && ( "$7" == warm || "$7" == cold ) ]] || return 1\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" ]] || return 1\n  [[ "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\n\nconfigure_native_all_tf_provider_hlc_v3_replay() {\n  [[ "$JOB_CLASS" == trainer && "$ATTENDED_SMOKE" == false \\\n    && "$CUDA_PRODUCER_GUARD" == false && "$MEM" == 20G && "$SWAP" == 512M \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo "FATAL: provider HLC replay requires exact canonical trainer containment" >&2\n    exit 75\n  }\n  matches_bound_native_all_tf_provider_hlc_v3_replay "$@" || {\n    echo "FATAL: provider HLC replay CLI/plan is not exactly bound" >&2\n    exit 75\n  }\n  local replay_output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_COLD_REPLAY_20261125_001_$7"\n  [[ ! -e "$replay_output" && ! -L "$replay_output" \\\n    && -d "${replay_output%/*}" && ! -L "${replay_output%/*}" \\\n    && "$(readlink -f "${replay_output%/*}")" == "${replay_output%/*}" ]] || {\n    echo "FATAL: provider HLC replay output is not fresh canonical scope" >&2\n    exit 75\n  }\n  NATIVE_PROVIDER_HLC_ALL_TF_REPLAY=true\n  NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256="$5"\n  NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$replay_output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 ALL TF V3 ROUTES 20261125 001 MATCHERS\n'), ('# BEGIN GX1 PROVIDER HLC ALL TF ROUTES 20261124 001 DISPATCH\n', 'before', '# BEGIN GX1 ALL TF V3 ROUTES 20261125 001 DISPATCH\n  if [[ "${4:-}" == --all-tf-v3-score-segment-plan-sha256 ]]; then\n    [[ "${3:-}" == "$NATIVE_PROVIDER_HLC_INITIAL_MODULE" ]] || { echo "FATAL: V3 INITIAL requires exact module" >&2; exit 75; }\n    configure_native_all_tf_provider_hlc_v3_initial_segment "$@"; return\n  fi\n  if [[ "${4:-}" == --all-tf-v3-plan-sha256 ]]; then\n    [[ "${3:-}" == "$NATIVE_PROVIDER_HLC_REPLAY_MODULE" ]] || { echo "FATAL: V3 replay requires exact module" >&2; exit 75; }\n    configure_native_all_tf_provider_hlc_v3_replay "$@"; return\n  fi\n# END GX1 ALL TF V3 ROUTES 20261125 001 DISPATCH\n'))

def _require_provider_hlc_all_tf_initial_environment(plan_sha256):
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL": "true",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "3600",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "3570",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    return proof


def _require_provider_hlc_all_tf_replay_environment(plan_sha256, lane):
    expected = {
        "GX1_CAPPED_MEMORY_BYTES": "21474836480",
        "GX1_CAPPED_SWAP_BYTES": "536870912",
        "GX1_CAPPED_TASKS_MAX": "128",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "VECLIB_MAXIMUM_THREADS": "8",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY": "true",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256": plan_sha256,
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE": lane,
        "GX1_NATIVE_PROVIDER_HLC_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY": "false",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_REPLAY_LANE": "",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL": "false",
        "GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_PLAN_SHA256": "",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME": "false",
        "GX1_NATIVE_PROVIDER_HLC_LEARNING_RESUME_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE": "false",
        "GX1_NATIVE_FUTURE_STATE_FULL_TRAIN_CAPTURE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_CONTINUE_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_SUFFIX_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN": "false",
        "GX1_NATIVE_FUTURE_STATE_BIAS_FROZEN_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT": "false",
        "GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING": "false",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_TRAINING_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION": "false",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS": "false",
        "GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CUDA_LANE": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256": "",
        "GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE": "",
        "GX1_TRAINER_MAX_WALL_SECONDS": "1800",
        "GX1_TRAINER_MODEL_MAX_WALL_SECONDS": "1770",
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_TRAINER_GPU_INDEX": "0",
        "GX1_TRAINER_GPU_MAX_POWER_LIMIT_W": "250",
        "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "250",
        "GX1_TRAINER_GPU_MAX_CORE_TEMP_C": "75",
        "GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C": "80",
        "GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB": "12288",
        "GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS": "1",
        "GX1_TRAINER_CPU_MAX_TEMP_C": "80",
        "GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W": "125",
        "GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES": "8589934592",
        "GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES": "8589934592",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"[GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_ENV_INVALID] field={name}")
    proof = require_guarded_cuda_trainer_execution()
    return proof


def require_native_all_tf_provider_hlc_v3_initial_segment_execution(*, plan_sha256: str) -> dict[str, Any]:
    """Read-only full TRAIN containment; no optimizer or training authority."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_INITIAL_PLAN_SHA256_INVALID]")
    bound = _native_all_tf_provider_hlc_v3_bound_plan(plan_sha256=plan_sha256)
    proof = _require_provider_hlc_all_tf_initial_environment(plan_sha256)
    plan_path = Path(bound["plan"]["path"])
    output_root = Path(bound["output_root"])
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_all_tf_v3_initial_segment",
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": True,
            "base_plan": bound["base_plan"], "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 3600, "internal_seconds": 3570, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}

def require_native_all_tf_provider_hlc_v3_replay_execution(*, plan_sha256: str, lane: str) -> dict[str, Any]:
    """Contain only the exact technical replay; its leaf owns optimizer admission."""
    if type(plan_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", plan_sha256) is None:
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_PLAN_SHA256_INVALID]")
    if type(lane) is not str or lane not in ("warm", "cold"):
        raise RuntimeError("[GX1_NATIVE_PROVIDER_HLC_ALL_TF_REPLAY_LANE_INVALID]")
    _native_all_tf_provider_hlc_v3_bound_plan(plan_sha256=plan_sha256, lane=lane)
    proof = _require_provider_hlc_all_tf_replay_environment(plan_sha256, lane)
    basename = "NATIVE_ALL_TF_PROVIDER_HLC_V3_COLD_REPLAY_20261125_001"
    plan_path = Path(__file__).resolve().parents[2] / "configs/research" / (basename + ".json")
    output_root = Path("/home/andre2/GX1_RUNS") / (basename + "_" + lane)
    return {**proof, "class": "trainer", "execution_mode": "canonical", "kind": "provider_hlc_all_tf_v3_replay", "lane": lane,
            "training_authority_granted": False, "optimizer_authority_granted": False, "read_only": False, "resource_proof_only": True,
            "plan": {"path": str(plan_path), "sha256": plan_sha256},
            "plan_path": str(plan_path), "output_root": str(output_root),
            "outer_seconds": 1800, "internal_seconds": 1770, "kill_after_seconds": 10,
            "cpu_affinity": list(range(19)), "numerical_threads": 8}

_ALL_TF_V3_GUARD_PARENT = {"path": "/home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001/ALL_TF_V3_GUARD_PREDECESSOR_20261125_001.json", "sha256": "b13c73b5e2f467f4a219ae8c1137394c9c69959ce4c1c0122b5cd0fbe18dfa21"}

def _native_all_tf_provider_hlc_v3_bound_plan(*, plan_sha256, lane=None):
    import hashlib,json
    from gx1.contracts.native_future_state_provider_hlc_v1 import all_tf_provider_hlc_state_contract
    def require(ok,why):
        if not ok:raise RuntimeError("[GX1_ALL_TF_V3_BINDING_"+why+"]")
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'SHA')
    require(lane is None or type(lane)is str and lane in('warm','cold'),'LANE')
    repo=Path(__file__).resolve().parents[2];initial=lane is None
    flag='--all-tf-v3-score-segment-plan-sha256'if initial else'--all-tf-v3-plan-sha256'
    args=[flag,plan_sha256]+([]if initial else['--lane',lane])
    if sys.argv[-1:]==['--preflight']:args+=['--preflight']
    module='native_future_state_provider_hlc_initial_v1.py'if initial else'native_provider_hlc_replay_v1.py'
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit'/module and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'EXACT_ARGV')
    def read(path,digest):
        require(path.is_file()and not path.is_symlink()and path.resolve()==path,'CANONICAL_PLAN')
        raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==digest,'PLAN_SHA');value=json.loads(raw);require(type(value)is dict,'PLAN_OBJECT');return value
    name='NATIVE_ALL_TF_PROVIDER_HLC_V3_WHOLE_TRAIN_INITIAL_20261125_001'if initial else'NATIVE_ALL_TF_PROVIDER_HLC_V3_COLD_REPLAY_20261125_001'
    root=Path('/home/andre2/GX1_RUNS')/name
    if initial:
        require(root.is_dir()and not root.is_symlink()and root.resolve()==root and(root/'PLANS').is_dir()and not(root/'PLANS').is_symlink(),'CANONICAL_BASE_ROOT')
        path=root/'PLANS'/(plan_sha256+'.json');plan=read(path,plan_sha256)
        require(plan.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_initial_segment_plan_v1'and plan.get('stage')==name.lower()and plan.get('base_root')==str(root)and'plan_path'not in plan and'output_root'not in plan,'SEGMENT_SCHEMA')
        base_ref=plan.get('base_plan');base_path=repo/'configs/research'/(name+'.json')
        require(type(base_ref)is dict and set(base_ref)=={'path','sha256'}and base_ref['path']==str(base_path),'BASE_REF')
        base=read(base_path,base_ref['sha256']);require(base.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_resumable_initial_base_plan_v1'and base.get('stage')==name.lower()and base.get('output_root')==str(root),'BASE_SCHEMA')
        recipe={'backbone_gradient_policy':None,'batch_rows':256,'batches':1385,'drop_last':False,'last_rows':246,'no_optimization':True,'rows':354550,'seed':20260911,'shuffle':False}
        require(plan.get('recipe')==base.get('recipe')==recipe and plan.get('execution')==base.get('execution')and plan.get('model_contract')==base.get('model_contract'),'SAME_BASE_RECIPE_EXECUTION_MODEL')
        output=root/('SEGMENT_'+plan_sha256)
    else:
        path=repo/'configs/research'/(name+'.json');plan=read(path,plan_sha256)
        require(plan.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_cold_replay_plan_v1'and plan.get('stage')==name.lower(),'REPLAY_SCHEMA')
        output=Path('/home/andre2/GX1_RUNS')/(name+'_'+lane);require(plan.get('output_roots',{}).get(lane)==str(output),'REPLAY_OUTPUT')
        base_ref=None
    contract=plan.get('model_contract');target=all_tf_provider_hlc_state_contract()
    require(type(contract)is dict and'backbone_gradient_policy'not in contract and contract.get('target_contract_sha256')==target['contract_sha256']and contract.get('target_metadata_as_model_input')is False,'EXACT_V3_MODEL_TARGET')
    require(not output.exists()and not output.is_symlink(),'FRESH_OUTPUT')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'base_plan':base_ref}

def _native_all_tf_provider_hlc_v3_source_bridge(previous_guard_owners,*,producer_commit):
    import ast,hashlib,json,subprocess
    def require(ok,why):
        if not ok:raise RuntimeError('[GX1_ALL_TF_V3_SOURCE_BRIDGE_'+why+']')
    require(producer_commit=='8fd74a76cc45ac7306da4b905c82e9cd9b12976d','PRODUCER')
    repo=Path(__file__).resolve().parents[2]
    def read(ref):
        path=Path(ref['path']);require(path.is_file()and not path.is_symlink()and path.resolve()==path,'CANONICAL_EVIDENCE');raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==ref['sha256'],'EVIDENCE_SHA');return raw
    parent=json.loads(read(_ALL_TF_V3_GUARD_PARENT));proof=parent['existing_qualified_bridge'];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    original={n:hashlib.sha256(subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo)).hexdigest()for n in names}
    require(previous_guard_owners==original and parent['status']=='PASS_AUTHENTICATED_8FD_ROWMEMBERSHIP_GUARD_PARENT'and proof['producer_commit']==producer_commit and proof['old_guard_routes_preserved']is True,'PARENT_BRIDGE')
    before={n:read(parent['parent_guard_snapshots'][n]).decode()for n in names};current={n:(repo/n).read_text()for n in names}
    for n in names:require(proof['owners'][n]['original_sha256']==original[n]and proof['owners'][n]['current_sha256']==hashlib.sha256(before[n].encode()).hexdigest(),'PARENT_OWNER_SHA')
    begin='# BEGIN GX1 ALL TF V3 GUARDS 20261125 001\n';end='# END GX1 ALL TF V3 GUARDS 20261125 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_EXTENSION_BLOCK');first,tail=text.split(begin);body,last=tail.split(end);normalized=first+last
    try:nodes=ast.parse(body).body
    except SyntaxError as error:raise RuntimeError('[GX1_ALL_TF_V3_SOURCE_BRIDGE_EXTENSION_AST_INVALID]')from error
    functions=[n for n in nodes if isinstance(n,ast.FunctionDef)];assignments=[n for n in nodes if isinstance(n,ast.Assign)]
    require(len(nodes)==10 and len(functions)==8 and len(assignments)==2 and len({n.name for n in functions})==8 and all(len(n.targets)==1 and isinstance(n.targets[0],ast.Name)for n in assignments)and {n.targets[0].id for n in assignments}=={'_ALL_TF_V3_GUARD_PARENT','_ALL_TF_V3_GUARD_SHELL_ADDITIONS'},'EXACT_EXTENSION_AST')
    try:literals={n.targets[0].id:ast.literal_eval(n.value)for n in assignments}
    except (ValueError,TypeError,SyntaxError)as error:raise RuntimeError('[GX1_ALL_TF_V3_SOURCE_BRIDGE_EXTENSION_LITERALS_INVALID]')from error
    require(literals=={'_ALL_TF_V3_GUARD_PARENT':_ALL_TF_V3_GUARD_PARENT,'_ALL_TF_V3_GUARD_SHELL_ADDITIONS':_ALL_TF_V3_GUARD_SHELL_ADDITIONS},'EXACT_EXTENSION_LITERALS')
    symbols=[n.name for n in functions]
    require(set(symbols)=={'_require_provider_hlc_all_tf_initial_environment','_require_provider_hlc_all_tf_replay_environment','require_native_all_tf_provider_hlc_v3_initial_segment_execution','require_native_all_tf_provider_hlc_v3_replay_execution','_native_all_tf_provider_hlc_v3_bound_plan','_native_all_tf_provider_hlc_v3_source_bridge','native_all_tf_provider_hlc_v3_initial_source_bridge','native_all_tf_provider_hlc_v3_replay_source_bridge'},'EXACT_EXTENSION_SYMBOLS')
    def source(text,name):
        nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name];require(len(nodes)==1,'ONE_FUNCTION');return ast.get_source_segment(text,nodes[0])
    for name,helper,args,newname in(
        ('require_native_provider_hlc_all_tf_initial_segment_execution','_require_provider_hlc_all_tf_initial_environment','plan_sha256','require_native_all_tf_provider_hlc_v3_initial_segment_execution'),
        ('require_native_provider_hlc_all_tf_replay_execution','_require_provider_hlc_all_tf_replay_environment','plan_sha256, lane','require_native_all_tf_provider_hlc_v3_replay_execution')):
        now=source(normalized,name);old=source(before[names[0]],name);start=old.index('    expected = {');stop=old.index('    proof = require_guarded_cuda_trainer_execution()\n',start)+len('    proof = require_guarded_cuda_trainer_execution()\n')
        expected_helper='def '+helper+'('+args+'):\n'+old[start:stop]+'    return proof'
        require(source(body,helper)==expected_helper,'EXACT_SHARED_ENV_HELPER')
        expected_old=old[:start]+'    proof = '+helper+'('+args+')\n'+old[stop:]
        require(now==expected_old and normalized.count(now)==1,'EXACT_OLD_REQUIRE_EXTRACTION')
        expected_new=expected_old.replace('def '+name+'(','def '+newname+'(',1).replace('_native_provider_hlc_all_tf_initial_segment_bound_plan(', '_native_all_tf_provider_hlc_v3_bound_plan(').replace('_native_provider_hlc_all_tf_bound_plan(', '_native_all_tf_provider_hlc_v3_bound_plan(')
        expected_new=expected_new.replace('"NATIVE_PROVIDER_HLC_ALL_TF_COLD_REPLAY_20261124_001"','"NATIVE_ALL_TF_PROVIDER_HLC_V3_COLD_REPLAY_20261125_001"').replace('"kind": "provider_hlc_all_tf_initial_segment"','"kind": "provider_hlc_all_tf_v3_initial_segment"').replace('"kind": "provider_hlc_all_tf_replay"','"kind": "provider_hlc_all_tf_v3_replay"')
        require(source(body,newname)==expected_new,'EXACT_NEW_REQUIRE_RESOURCE_REUSE');normalized=normalized.replace(now,old,1)
    require(normalized==before[names[0]],'ALL_OTHER_PYTHON_BYTES')
    shell=current[names[1]]
    for anchor,position,fragment in _ALL_TF_V3_GUARD_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==1 and shell.count(fragment)==1 and shell.count(fragment+anchor)==1,'ONE_SHELL_FRAGMENT');shell=shell.replace(fragment+anchor,anchor,1)
    require(shell==before[names[1]],'ALL_OTHER_SHELL_BYTES')
    return {'producer_commit':producer_commit,'predecessor':dict(_ALL_TF_V3_GUARD_PARENT),'checked_guard_owners':2,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'owners':{n:{'original_sha256':original[n],'pre_V3_sha256':hashlib.sha256(before[n].encode()).hexdigest(),'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}

def native_all_tf_provider_hlc_v3_initial_source_bridge(previous_guard_owners,*,producer_commit='8fd74a76cc45ac7306da4b905c82e9cd9b12976d'):
    return _native_all_tf_provider_hlc_v3_source_bridge(previous_guard_owners,producer_commit=producer_commit)

def native_all_tf_provider_hlc_v3_replay_source_bridge(previous_guard_owners,*,producer_commit='8fd74a76cc45ac7306da4b905c82e9cd9b12976d'):
    return _native_all_tf_provider_hlc_v3_source_bridge(previous_guard_owners,producer_commit=producer_commit)

# END GX1 ALL TF V3 GUARDS 20261125 001

# BEGIN GX1 V3 DEVELOPMENT GUARDS 20261127 001
_V3_DEVELOPMENT_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_DEVELOPMENT_20261127_001'
_V3_DEVELOPMENT_PARENT = '3ef40c291594a5bcc6d923ec5dcc4fd4e18ab746'
_V3_DEVELOPMENT_SHELL_ADDITIONS = (('NATIVE_PROVIDER_HLC_INITIAL=false\n', 'before', 'NATIVE_V3_DEVELOPMENT=false\nNATIVE_V3_DEVELOPMENT_PLAN_SHA256=\nNATIVE_V3_DEVELOPMENT_PHASE=\n'), ('# BEGIN GX1 ALL TF V3 ROUTES 20261125 001 MATCHERS\n', 'before', '# BEGIN GX1 V3 DEVELOPMENT ROUTE 20261127 001\nmatches_bound_native_v3_development() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-development-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --phase ]] || return 1\n  case "$7" in cohort|warm|cold|fit) ;; *) return 1 ;; esac\n  local plan_suffix="${7^^}"\n  if [[ "$7" == warm ]]; then plan_suffix=WARM_002; fi\n  if [[ "$7" == fit ]]; then plan_suffix=FIT_004; fi\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_DEVELOPMENT_20261127_001_${plan_suffix}.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_development() {\n  matches_bound_native_v3_development "$@" || { echo \'FATAL: exact V3 development CLI/plan required\' >&2; exit 75; }\n  [[ "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && "$SWAP" == 512M && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 development forbids alternate resource modes\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_DEVELOPMENT_20261127_001_$7"\n  if [[ "$7" == fit ]]; then output="${output}_004"; fi\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 development output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_DEVELOPMENT=true\n  NATIVE_V3_DEVELOPMENT_PLAN_SHA256="$5"\n  NATIVE_V3_DEVELOPMENT_PHASE="$7"\n  if [[ "$7" == cohort ]]; then\n    [[ "$JOB_CLASS" == producer && "$MEM" == 12G ]] || { echo \'FATAL: V3 cohort requires CPU producer12G\' >&2; exit 75; }\n    return\n  fi\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G ]] || { echo \'FATAL: V3 NN requires canonical trainer20G\' >&2; exit 75; }\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  if [[ "$7" == fit ]]; then TRAINER_MAX_WALL_SECONDS=5400; TRAINER_MODEL_MAX_WALL_SECONDS=5370; fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 DEVELOPMENT ROUTE 20261127 001\n\n'), ('# BEGIN GX1 ALL TF LEARNING ROUTE 20261124 001 DISPATCH\n', 'before', '# BEGIN GX1 V3 DEVELOPMENT DISPATCH 20261127 001\n  local development_arg\n  for development_arg in "$@"; do\n    case "$development_arg" in\n      --v3-development-plan-sha256|--v3-development-plan-sha256=*) configure_native_v3_development "$@"; return ;;\n    esac\n  done\n# END GX1 V3 DEVELOPMENT DISPATCH 20261127 001\n'), ('  --setenv=GX1_NATIVE_PROVIDER_HLC_ALL_TF_LEARNING="$NATIVE_PROVIDER_HLC_ALL_TF_LEARNING" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_DEVELOPMENT="$NATIVE_V3_DEVELOPMENT" \\\n  --setenv=GX1_NATIVE_V3_DEVELOPMENT_PLAN_SHA256="$NATIVE_V3_DEVELOPMENT_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_DEVELOPMENT_PHASE="$NATIVE_V3_DEVELOPMENT_PHASE" \\\n'))

def _native_v3_development_execution(phase):
    _native_v3_development_require(phase in ('cohort','warm','cold','fit'),'PHASE')
    if phase=='cohort':
        return {'class':'producer','device':'cpu','memory':'12G','swap':'512M','numerical_threads':1,
            'cpu_affinity':list(range(8)),'tasks_max':64,'outer_seconds':600,'internal_seconds':570}
    outer,inner=(5400,5370)if phase=='fit'else(1800,1770)
    return {'class':'trainer','device':'cuda:0','memory':'20G','swap':'512M','numerical_threads':8,
        'cpu_affinity':list(range(19)),'tasks_max':128,'outer_seconds':outer,'internal_seconds':inner,
        'kill_after_seconds':10,'cuda_peak_reserved_bytes_max':12884901888,'GPU_core_stop_C':75,
        'GPU_memory_stop_C':80,'GPU_power_limit_W':250,'GPU_draw_stop_W':250,'CPU_stop_C':80,
        'CPU_package_stop_W':125,'host_min_available_bytes':8589934592,
        'host_min_commit_headroom_bytes':8589934592,'watchdog_interval_seconds':1}

def _native_v3_development_require(ok,why):
    if not bool(ok):raise RuntimeError('[GX1_V3_DEVELOPMENT_'+why+']')

def _native_v3_development_read(path,digest=None):
    import hashlib,json
    require=_native_v3_development_require;path=Path(path)
    require(path.is_file()and not path.is_symlink()and path.resolve()==path,'CANONICAL_JSON')
    raw=path.read_bytes();require(digest is None or hashlib.sha256(raw).hexdigest()==digest,'JSON_SHA')
    value=json.loads(raw);require(type(value)is dict,'JSON_OBJECT');return value

def _native_v3_development_bound_plan(plan_sha256,phase):
    import hashlib,subprocess
    require=_native_v3_development_require
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'PLAN_SHA')
    require(type(phase)is str and phase in ('cohort','warm','cold','fit'),'PHASE')
    repo=Path(__file__).resolve().parents[2];name=_V3_DEVELOPMENT_NAME
    args=['--v3-development-plan-sha256',plan_sha256,'--phase',phase]
    preflight=sys.argv[-1:]==['--preflight']
    if preflight:args+=['--preflight']
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_provider_hlc_learning_v1.py'
        and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'EXACT_ARGV')
    path=repo/'configs/research'/(name+'_'+phase.upper()+('_002'if phase=='warm'else'_004'if phase=='fit'else'')+'.json');plan=_native_v3_development_read(path,plan_sha256)
    output=Path('/home/andre2/GX1_RUNS')/(name+'_'+phase+('_004'if phase=='fit'else''))
    require(plan.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_development_plan_v1'
        and plan.get('phase')==phase and plan.get('stage')==(name+'_'+phase).lower()
        and plan.get('output_root')==str(output),'PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()
        and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'SOURCE_COMMIT')
    require(plan.get('execution')==_native_v3_development_execution(phase),'EXACT_EXECUTION')
    protocol_ref=plan.get('protocol');protocol_path=repo/'configs/research'/(name.replace('_20261127_001','_PROTOCOL_20261127_001')+'.json')
    require(type(protocol_ref)is dict and set(protocol_ref)=={'path','sha256'}and protocol_ref['path']==str(protocol_path)
        and type(protocol_ref['sha256'])is str and re.fullmatch('[0-9a-f]{64}',protocol_ref['sha256'])is not None,'PROTOCOL_REF')
    protocol=_native_v3_development_read(protocol_path,protocol_ref['sha256']);recipe=plan.get('recipe')
    require(protocol.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_development_protocol_v1'
        and protocol.get('experiment_id')==name and recipe==protocol.get('recipe')and type(recipe)is dict
        and recipe.get('passes')==2 and recipe.get('seed')==20260911 and recipe.get('train_batch_rows')==96
        and recipe.get('eval_batch_rows')==256 and recipe.get('gradient_clip_norm')==1.,'BOUNDED_RECIPE')
    selection=protocol.get('selection',{})
    require(selection.get('rows')==20727 and selection.get('whole_TRAIN_rows')==354550
        and selection.get('selected_issue_ns_sha256')=='ca9868f542d290045c2640c320d1e3517329c8a4223c8ec3a58a153d86a283f1'
        and selection.get('selected_source_rows_sha256')=='84fca333ffd882d679e6339ea9663811b9d16564cb8f8617072753f4f6db5025'
        and selection.get('target_filter')is False and selection.get('top_up')is False and selection.get('quotas')is False,'CLOCK_ONLY_COHORT')
    limits=plan.get('limits');require(type(limits)is dict and type(limits.get('optimizer_steps'))is int
        and limits['optimizer_steps']=={'cohort':0,'warm':3,'cold':1,'fit':432}[phase],'BOUNDED_UPDATES')
    contract=plan.get('model_contract',{});target=plan.get('metadata',{}).get('target_contract',{})
    require(contract.get('contract_sha256')=='ded7f2a05417d108ef8bed4d88f31d40ea1de21292e964586598ddaa818010c3'
        and 'backbone_gradient_policy'not in contract and contract.get('target_metadata_as_model_input')is False
        and contract.get('target_contract_sha256')==target.get('contract_sha256')=='58fd7f15bdf35646680829a718caa2991f2029ed99f48030e3a85c86aae380c5'
        and target.get('schema_version')=='gx1_native_m5_fully_future_state_dataset_v3_all_tf_provider_hlc'
        and plan.get('backbone_gradient_policy')is None,'EXACT_V3_FUNCTION')
    owners=plan.get('source_owners');require(type(owners)is dict and {'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/audit/native_provider_hlc_learning_v1.py'}<=set(owners),'SOURCE_INVENTORY')
    for name,digest in owners.items():
        p=repo/name
        require(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and p.is_file()and not p.is_symlink()and p.resolve()==p and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});old={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()}
    require(bridge==native_provider_hlc_v3_development_source_bridge(old,producer_commit=bridge.get('producer_commit')),'SOURCE_BRIDGE')
    policy=_native_v3_development_read(repo/'NEXT_RUN_POLICY.json');parent=policy.get('native_v3_bounded_development_test_20261127_001',{})
    require(parent.get('protocol')==protocol_ref and parent.get('main_fit_authorized')is False
        and parent.get('test_authorized')is False and parent.get('spending_authorized')is False,'PARENT_SCOPE')
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed')
    require(all(policy.get(k)is (not preflight and phase!='cohort'and k in flags[:2])for k in flags)
        and policy.get('exit_training_and_evaluation_this_wave')is False,'EXACT_FLAGS')
    phases=parent.get('phase_gates',{});require(type(phases)is dict and set(phases)<=set(('cohort','warm','cold','fit')),'PHASE_GATES')
    if preflight:
        require(parent.get('execution_authorized')is False and parent.get('active_phase')in(None,'')
            and all(v.get('execution_authorized')is False and v.get('remaining_invocations')==0 for v in phases.values()),'PREFLIGHT_CLOSED')
    else:
        status='ADMITTED_EXACT_V3_DEVELOPMENT_'+phase.upper()
        gate={'status':status,'plan':{'path':str(path),'sha256':plan_sha256},'execution_authorized':True,
            'remaining_invocations':1,'relaunch_allowed':False,'training_authorized':phase!='cohort','test_authorized':False}
        require(parent.get('status')==status and parent.get('execution_authorized')is True
            and parent.get('active_phase')==phase and phases.get(phase)==gate
            and all(v.get('execution_authorized')is False and v.get('remaining_invocations')==0 for k,v in phases.items()if k!=phase),'ONE_USE_GATE')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'preflight':preflight,'execution':plan['execution']}

def _native_v3_development_environment(plan_sha256,phase,output):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_DEVELOPMENT'
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,prefix+'_PHASE':phase,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_DEVELOPMENT_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'MIXED_LEGACY_ENV')
    if phase!='cohort':
        execution=_native_v3_development_execution(phase)
        fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
            'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
            'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
            'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
            'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
        expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'EXACT_RESOURCE_ENV')
    return require_capped_cpu_research_producer_execution()if phase=='cohort'else require_guarded_cuda_trainer_execution()

def require_native_all_tf_provider_hlc_v3_development_execution(*,plan_sha256,phase):
    """Exact one-use development containment; the leaf owns atomic CLAIM publication."""
    bound=_native_v3_development_bound_plan(plan_sha256,phase)
    proof=_native_v3_development_environment(plan_sha256,phase,bound['output_root'])
    return {**proof,**bound,'kind':'provider_hlc_all_tf_v3_development','phase':phase,
        'resource_proof_only':True,'training_authority_granted':False,'optimizer_authority_granted':False}

def native_provider_hlc_v3_development_source_bridge(producer_hashes,*,producer_commit=_V3_DEVELOPMENT_PARENT):
    import ast,hashlib,subprocess
    require=_native_v3_development_require;require(producer_commit==_V3_DEVELOPMENT_PARENT,'BRIDGE_PARENT')
    repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names}
    original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};require(producer_hashes==original,'BRIDGE_PRODUCER_HASHES')
    current={n:(repo/n).read_text()for n in names}
    current=_native_v3_recovery_without_additions(current)
    begin='# BEGIN GX1 V3 DEVELOPMENT GUARDS 20261127 001\n';end='# END GX1 V3 DEVELOPMENT GUARDS 20261127 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_DEVELOPMENT_BLOCK')
    first,tail=text.split(begin);body,last=tail.split(end);nodes=ast.parse(body).body
    functions=[n for n in nodes if isinstance(n,ast.FunctionDef)];assignments=[n for n in nodes if isinstance(n,ast.Assign)]
    require(len(nodes)==10 and len(functions)==7 and len(assignments)==3
        and {n.name for n in functions}=={'_native_v3_development_execution','_native_v3_development_require','_native_v3_development_read','_native_v3_development_bound_plan','_native_v3_development_environment','require_native_all_tf_provider_hlc_v3_development_execution','native_provider_hlc_v3_development_source_bridge'}
        and all(len(n.targets)==1 and isinstance(n.targets[0],ast.Name)for n in assignments),'EXACT_DEVELOPMENT_AST')
    literals={n.targets[0].id:ast.literal_eval(n.value)for n in assignments}
    require(literals=={'_V3_DEVELOPMENT_NAME':_V3_DEVELOPMENT_NAME,'_V3_DEVELOPMENT_PARENT':_V3_DEVELOPMENT_PARENT,'_V3_DEVELOPMENT_SHELL_ADDITIONS':_V3_DEVELOPMENT_SHELL_ADDITIONS},'EXACT_DEVELOPMENT_LITERALS')
    require(first+last==before[names[0]],'UNCHANGED_PREDECESSOR_PYTHON')
    shell=current[names[1]]
    for anchor,position,fragment in _V3_DEVELOPMENT_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    require(shell==before[names[1]],'UNCHANGED_PREDECESSOR_SHELL')
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,
        'old_numeric_resource_environment_function_unchanged':True,'owners':{n:{'original_sha256':original[n],
        'current_sha256':hashlib.sha256((repo/n).read_text().encode()).hexdigest()}for n in names}}

# END GX1 V3 DEVELOPMENT GUARDS 20261127 001

# BEGIN GX1 V3 RECOVERY GUARDS 20261128 001
_V3_RECOVERY_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_FIT004_RECOVERY_20261128_002'
_V3_RECOVERY_PARENT = '0330fe6c8bb0af4d1f107a3f86ed72ed98692518'
_V3_RECOVERY_SHELL_ADDITIONS = (('NATIVE_V3_DEVELOPMENT=false\n', 'before', 'NATIVE_V3_RECOVERY=false\nNATIVE_V3_RECOVERY_PLAN_SHA256=\nNATIVE_V3_RECOVERY_LANE=\n'), ('# BEGIN GX1 V3 DEVELOPMENT ROUTE 20261127 001\n', 'before', '# BEGIN GX1 V3 RECOVERY ROUTE 20261128 001\nmatches_bound_native_v3_recovery() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-development-recovery-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --lane ]] || return 1\n  case "$7" in reference|cold|recovery) ;; *) return 1 ;; esac\n  local plan_suffix="${7^^}"\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_FIT004_RECOVERY_20261128_002_${plan_suffix}.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_recovery() {\n  matches_bound_native_v3_recovery "$@" || { echo \'FATAL: exact V3 development CLI/plan required\' >&2; exit 75; }\n  [[ "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && "$SWAP" == 512M && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 development forbids alternate resource modes\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_FIT004_RECOVERY_20261128_002_$7"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 development output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_RECOVERY=true\n  NATIVE_V3_RECOVERY_PLAN_SHA256="$5"\n  NATIVE_V3_RECOVERY_LANE="$7"\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G ]] || { echo \'FATAL: V3 NN requires canonical trainer20G\' >&2; exit 75; }\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  if [[ "$7" == recovery ]]; then TRAINER_MAX_WALL_SECONDS=5400; TRAINER_MODEL_MAX_WALL_SECONDS=5370; fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 RECOVERY ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 DEVELOPMENT DISPATCH 20261127 001\n', 'before', '# BEGIN GX1 V3 RECOVERY DISPATCH 20261128 001\n  local recovery_arg\n  for recovery_arg in "$@"; do\n    case "$recovery_arg" in\n      --v3-development-recovery-plan-sha256|--v3-development-recovery-plan-sha256=*) configure_native_v3_recovery "$@"; return ;;\n    esac\n  done\n# END GX1 V3 RECOVERY DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_DEVELOPMENT="$NATIVE_V3_DEVELOPMENT" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_RECOVERY="$NATIVE_V3_RECOVERY" \\\n  --setenv=GX1_NATIVE_V3_RECOVERY_PLAN_SHA256="$NATIVE_V3_RECOVERY_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_RECOVERY_LANE="$NATIVE_V3_RECOVERY_LANE" \\\n'))
_V3_RECOVERY_CHECKPOINT_RECEIPT_SHA256 = 'adcc8717242aa5bac0505332fbe360dc3578315bb49f5e6230ebefe15e871529'


def _native_v3_recovery_execution(lane):
    _native_v3_development_require(lane in ('reference','cold','recovery'),'RECOVERY_LANE')
    return _native_v3_development_execution('fit' if lane=='recovery' else 'cold' if lane=='cold' else 'warm')

def _native_v3_recovery_bound_plan(plan_sha256,lane):
    import hashlib,subprocess
    require=_native_v3_development_require
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'RECOVERY_PLAN_SHA')
    require(type(lane)is str and lane in ('reference','cold','recovery'),'RECOVERY_LANE')
    repo=Path(__file__).resolve().parents[2];name=_V3_RECOVERY_NAME
    args=['--v3-development-recovery-plan-sha256',plan_sha256,'--lane',lane]
    preflight=sys.argv[-1:]==['--preflight']
    if preflight:args+=['--preflight']
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_provider_hlc_learning_v1.py'
        and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'RECOVERY_EXACT_ARGV')
    path=repo/'configs/research'/(name+'_'+lane.upper()+'.json');plan=_native_v3_development_read(path,plan_sha256)
    output=Path('/home/andre2/GX1_RUNS')/(name+'_'+lane)
    require(plan.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_development_recovery_plan_v1'
        and plan.get('lane')==lane and plan.get('stage')==(name+'_'+lane).lower()
        and plan.get('output_root')==str(output),'RECOVERY_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()
        and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'RECOVERY_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'RECOVERY_SOURCE_COMMIT')
    require(plan.get('execution')==_native_v3_recovery_execution(lane),'RECOVERY_EXACT_EXECUTION')
    original_ref={'path':str(repo/'configs/research'/(_V3_DEVELOPMENT_NAME+'_FIT_004.json')),
        'sha256':'ebf7222c9fb403cf0adc26738cc682c088035dc2b2dc2fc5aff603a741660437'}
    receipt_ref={'path':str(Path('/home/andre2/GX1_RUNS')/(_V3_DEVELOPMENT_NAME+'_fit_004')/'CURSOR001.json'),
        'sha256':_V3_RECOVERY_CHECKPOINT_RECEIPT_SHA256}
    require(plan.get('original_plan')==original_ref and plan.get('checkpoint_receipt')==receipt_ref,'RECOVERY_ORIGINAL_BINDINGS')
    original=_native_v3_development_read(original_ref['path'],original_ref['sha256'])
    receipt=_native_v3_development_read(receipt_ref['path'],receipt_ref['sha256'])
    require(original.get('schema_version')=='gx1_native_all_tf_provider_hlc_v3_development_plan_v1'
        and original.get('phase')=='fit' and original.get('output_root')==str(Path(receipt_ref['path']).parent)
        and receipt.get('original_plan')==receipt.get('execution_plan')==original_ref
        and receipt.get('logical_cursor')==receipt.get('optimizer_updates')==1,'RECOVERY_ORIGINAL_CURSOR1')
    require(plan.get('metadata',{}).get('original')==original and plan.get('metadata',{}).get('receipt')==receipt
        and plan.get('recipe')==original.get('recipe') and plan.get('model_contract')==original.get('model_contract')
        and plan.get('backbone_gradient_policy')is original.get('backbone_gradient_policy')is None,'RECOVERY_ORIGINAL_FUNCTION')
    proto_ref=plan.get('protocol');proto_path=repo/'configs/research'/(_V3_RECOVERY_NAME.replace('_20261128_002','_PROTOCOL_20261128_002')+'.json')
    require(type(proto_ref)is dict and set(proto_ref)=={'path','sha256'}and proto_ref['path']==str(proto_path)
        and type(proto_ref['sha256'])is str and re.fullmatch('[0-9a-f]{64}',proto_ref['sha256'])is not None,'RECOVERY_PROTOCOL_REF')
    protocol=_native_v3_development_read(proto_path,proto_ref['sha256'])
    require(protocol.get('schema_version')=='gx1_native_v3_exact_recovery_protocol_v1'
        and protocol.get('experiment_id')==name and protocol.get('original_plan')==original_ref
        and protocol.get('checkpoint_receipt')==receipt_ref and protocol.get('original_protocol')==original.get('protocol')
        and protocol.get('original_trajectory')==plan.get('metadata',{}).get('trajectory'),'RECOVERY_COMMON_PROTOCOL')
    require(original.get('model_contract',{}).get('contract_sha256')=='ded7f2a05417d108ef8bed4d88f31d40ea1de21292e964586598ddaa818010c3'
        and original.get('metadata',{}).get('target_contract',{}).get('contract_sha256')=='58fd7f15bdf35646680829a718caa2991f2029ed99f48030e3a85c86aae380c5'
        and type(plan.get('limits',{}).get('optimizer_steps'))is int
        and plan['limits']['optimizer_steps']=={'reference':2,'cold':1,'recovery':431}[lane],'RECOVERY_FUNCTION_BUDGET')
    owners=plan.get('source_owners');require(type(owners)is dict and {'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/audit/native_provider_hlc_learning_v1.py'}<=set(owners),'RECOVERY_SOURCE_INVENTORY')
    for owner,digest in owners.items():
        p=repo/owner
        require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts
            and p.is_file()and not p.is_symlink()and p.resolve()==p and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'RECOVERY_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});old={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()}
    require(bridge==native_provider_hlc_v3_development_recovery_source_bridge(old,producer_commit=bridge.get('producer_commit')),'RECOVERY_SOURCE_BRIDGE')
    policy=_native_v3_development_read(repo/'NEXT_RUN_POLICY.json');parent=policy.get('native_v3_fit004_exact_recovery_20261128_002',{})
    require(parent.get('original_plan')==original_ref and parent.get('checkpoint_receipt')==receipt_ref
        and parent.get('protocol')==proto_ref and parent.get('main_fit_authorized')is False
        and parent.get('test_authorized')is False and parent.get('spending_authorized')is False,'RECOVERY_PARENT_SCOPE')
    old_parent=policy.get('native_v3_bounded_development_test_20261127_001',{})
    require(old_parent.get('execution_authorized')is False and old_parent.get('active_phase')in(None,'')
        and all(type(v)is dict and v.get('execution_authorized')is False and type(v.get('remaining_invocations'))is int and v['remaining_invocations']==0 for v in old_parent.get('phase_gates',{}).values()),'RECOVERY_CONSUMED_DEVELOPMENT_CLOSED')
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
    require(all(policy.get(k)is (not preflight and k in flags[:2])for k in flags),'RECOVERY_EXACT_FLAGS')
    lanes=parent.get('lane_gates',{});require(type(lanes)is dict and set(lanes)<=set(('reference','cold','recovery'))
        and all(type(v)is dict and type(v.get('remaining_invocations'))is int for v in lanes.values()),'RECOVERY_LANE_GATES')
    if preflight:
        require(parent.get('execution_authorized')is False and parent.get('active_lane')in(None,'')
            and all(v.get('execution_authorized')is False and v.get('remaining_invocations')==0 for v in lanes.values()),'RECOVERY_PREFLIGHT_CLOSED')
    else:
        status='ADMITTED_EXACT_V3_RECOVERY_'+lane.upper()
        gate={'status':status,'plan':{'path':str(path),'sha256':plan_sha256},'execution_authorized':True,
            'remaining_invocations':1,'relaunch_allowed':False,'training_authorized':True,'test_authorized':False}
        require(parent.get('status')==status and parent.get('execution_authorized')is True
            and parent.get('active_lane')==lane and lanes.get(lane)==gate
            and all(v.get('execution_authorized')is False and v.get('remaining_invocations')==0 for k,v in lanes.items()if k!=lane),'RECOVERY_ONE_USE_GATE')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'preflight':preflight,'execution':plan['execution']}

def _native_v3_recovery_environment(plan_sha256,lane):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_RECOVERY';execution=_native_v3_recovery_execution(lane)
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,prefix+'_LANE':lane,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_RECOVERY_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'RECOVERY_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'RECOVERY_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()

def require_native_all_tf_provider_hlc_v3_development_recovery_execution(*,plan_sha256,lane):
    # Exact original-trajectory recovery containment; the leaf owns atomic CLAIM.
    bound=_native_v3_recovery_bound_plan(plan_sha256,lane)
    proof=_native_v3_recovery_environment(plan_sha256,lane)
    return {**proof,**bound,'kind':'provider_hlc_all_tf_v3_development_recovery','lane':lane,
        'resource_proof_only':True,'training_authority_granted':False,'optimizer_authority_granted':False}


def _native_v3_recovery_without_additions(current):
    current=_native_v3_direction_gradient_without_additions(current)
    require=_native_v3_development_require;names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    current=dict(current);begin='# BEGIN GX1 V3 RECOVERY GUARDS 20261128 001\n';end='# END GX1 V3 RECOVERY GUARDS 20261128 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_RECOVERY_BLOCK')
    first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_recovery_without_additions(current)\n'
    require(text.count(hook)==1,'ONE_RECOVERY_BRIDGE_HOOK');text=text.replace(hook,'',1)
    actual="hashlib.sha256((repo/n).read_text().encode()).hexdigest()"
    require(text.count(actual)==1,'ONE_RECOVERY_ACTUAL_HASH');text=text.replace(actual,"hashlib.sha256(current[n].encode()).hexdigest()",1)
    current[names[0]]=text
    shell=current[names[1]]
    for anchor,position,fragment in _V3_RECOVERY_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_RECOVERY_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    current[names[1]]=shell
    return current

def native_provider_hlc_v3_development_recovery_source_bridge(producer_hashes,*,producer_commit=_V3_RECOVERY_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;require(producer_commit==_V3_RECOVERY_PARENT,'RECOVERY_BRIDGE_PARENT')
    repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names}
    original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};require(producer_hashes==original,'RECOVERY_BRIDGE_PRODUCER_HASHES')
    current={n:(repo/n).read_text()for n in names}
    require(_native_v3_recovery_without_additions(current)==before,'RECOVERY_UNCHANGED_PREDECESSOR')
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,
        'old_numeric_resource_environment_function_unchanged':True,'new_recovery_controlflow_requires_scoped_review':True,
        'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}

# END GX1 V3 RECOVERY GUARDS 20261128 001

# BEGIN GX1 V3 DIRECTION GRADIENT GUARDS 20261128 001
_V3_DIRECTION_GRADIENT_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_GRADIENT_20261128_001'
_V3_DIRECTION_GRADIENT_PARENT = '70b975652f96ccb47792a35235827aca7e1b849e'
_V3_DIRECTION_GRADIENT_SHELL_ADDITIONS = (('NATIVE_V3_RECOVERY=false\n', 'before', 'NATIVE_V3_DIRECTION_GRADIENT=false\nNATIVE_V3_DIRECTION_GRADIENT_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 RECOVERY ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 DIRECTION GRADIENT ROUTE 20261128 001\nmatches_bound_native_v3_direction_gradient() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-direction-gradient-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_GRADIENT_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_direction_gradient() {\n  matches_bound_native_v3_direction_gradient "$@" || { echo \'FATAL: exact V3 direction diagnostic CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 direction diagnostic requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_GRADIENT_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 direction diagnostic output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_DIRECTION_GRADIENT=true\n  NATIVE_V3_DIRECTION_GRADIENT_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 DIRECTION GRADIENT ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 RECOVERY DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 DIRECTION GRADIENT DISPATCH 20261128 001\n  local direction_gradient_arg\n  for direction_gradient_arg in "$@"; do\n    case "$direction_gradient_arg" in\n      --v3-direction-gradient-plan-sha256|--v3-direction-gradient-plan-sha256=*) configure_native_v3_direction_gradient "$@"; return ;;\n    esac\n  done\n# END GX1 V3 DIRECTION GRADIENT DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_RECOVERY="$NATIVE_V3_RECOVERY" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_DIRECTION_GRADIENT="$NATIVE_V3_DIRECTION_GRADIENT" \\\n  --setenv=GX1_NATIVE_V3_DIRECTION_GRADIENT_PLAN_SHA256="$NATIVE_V3_DIRECTION_GRADIENT_PLAN_SHA256" \\\n'))


def _native_v3_direction_gradient_without_additions(current):
    current=_native_v3_direction_block_order_without_additions(current)
    require=_native_v3_development_require;names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    current=dict(current);begin='# BEGIN GX1 V3 DIRECTION GRADIENT GUARDS 20261128 001\n';end='# END GX1 V3 DIRECTION GRADIENT GUARDS 20261128 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_DIRECTION_GRADIENT_BLOCK')
    first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_direction_gradient_without_additions(current)\n'
    require(text.count(hook)==1,'ONE_DIRECTION_GRADIENT_BRIDGE_HOOK')
    current[names[0]]=text.replace(hook,'',1)
    shell=current[names[1]]
    for anchor,position,fragment in _V3_DIRECTION_GRADIENT_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_DIRECTION_GRADIENT_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    current[names[1]]=shell
    return current

def native_v3_direction_gradient_source_bridge(producer_hashes,*,producer_commit=_V3_DIRECTION_GRADIENT_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;require(producer_commit==_V3_DIRECTION_GRADIENT_PARENT,'DIRECTION_GRADIENT_BRIDGE_PARENT')
    repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names}
    original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};require(producer_hashes==original,'DIRECTION_GRADIENT_BRIDGE_PRODUCER_HASHES')
    current={n:(repo/n).read_text()for n in names}
    require(_native_v3_direction_gradient_without_additions(current)==before,'DIRECTION_GRADIENT_UNCHANGED_PREDECESSOR')
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,
        'old_numeric_resource_environment_function_unchanged':True,'new_diagnostic_controlflow_requires_scoped_review':True,
        'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}


def _native_v3_direction_gradient_bound_plan(plan_sha256):
    import hashlib,subprocess
    require=_native_v3_development_require
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'DIRECTION_GRADIENT_PLAN_SHA')
    repo=Path(__file__).resolve().parents[2];name=_V3_DIRECTION_GRADIENT_NAME
    args=['--v3-direction-gradient-plan-sha256',plan_sha256];preflight=sys.argv[-1:]==['--preflight']
    if preflight:args+=['--preflight']
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_provider_hlc_learning_v1.py'
        and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'DIRECTION_GRADIENT_EXACT_ARGV')
    path=repo/'configs/research'/(name+'.json');plan=_native_v3_development_read(path,plan_sha256)
    output=Path('/home/andre2/GX1_RUNS')/name
    require(plan.get('schema_version')=='gx1_native_v3_direction_gradient_plan_v1'
        and plan.get('stage')==name.lower()and plan.get('output_root')==str(output),'DIRECTION_GRADIENT_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()
        and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'DIRECTION_GRADIENT_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'DIRECTION_GRADIENT_SOURCE_COMMIT')
    require(plan.get('execution')==_native_v3_development_execution('warm'),'DIRECTION_GRADIENT_EXACT_EXECUTION')
    original_ref={'path':str(repo/'configs/research'/(_V3_DEVELOPMENT_NAME+'_FIT_004.json')),
        'sha256':'ebf7222c9fb403cf0adc26738cc682c088035dc2b2dc2fc5aff603a741660437'}
    final_root=Path('/home/andre2/GX1_RUNS')/'NATIVE_ALL_TF_PROVIDER_HLC_V3_FIT004_RECOVERY_20261128_002_recovery'
    receipt_ref={'path':str(final_root/'FINAL.json'),'sha256':'a5ac56d7297a75a8157daf507717c51aeffa6e4c61999f9d26711933811a364f'}
    design_ref={'path':str(Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'/'V3_DIRECTION_GRADIENT_DESIGN_20261128_001.json'),
        'sha256':'86c1b9675b29ad2f058fb9424afbd07f79ed796ab45a78fb360b9eb670f56e75'}
    require(plan.get('original_plan')==original_ref and plan.get('checkpoint_receipt')==receipt_ref
        and plan.get('design')==design_ref,'DIRECTION_GRADIENT_BOUND_REFS')
    original=_native_v3_development_read(original_ref['path'],original_ref['sha256'])
    receipt=_native_v3_development_read(receipt_ref['path'],receipt_ref['sha256'])
    _native_v3_development_read(design_ref['path'],design_ref['sha256'])
    require(receipt.get('logical_cursor')==receipt.get('optimizer_updates')==432
        and receipt.get('producer_lane')=='recovery'and receipt.get('original_plan')==original_ref
        and plan.get('metadata',{}).get('original')==original and plan.get('metadata',{}).get('receipt')==receipt
        and plan.get('model_contract')==original.get('model_contract')
        and plan.get('inputs',{}).get('final_checkpoint_receipt')==receipt_ref
        and plan.get('inputs',{}).get('final_checkpoint')==receipt.get('checkpoint'),'DIRECTION_GRADIENT_FINAL_ONLY')
    limits=plan.get('limits');expected={k:0 for k in original['limits']}
    expected.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,
        target_archive_loads=1,checkpoint_loads=1,model_restores=1,model_forwards=3,
        backbone_forwards=3,readout_forwards=3,autograd_calls=30)
    require(type(limits)is dict and all(type(v)is int for v in limits.values())and limits==expected
        and plan.get('panel_indices')==[0,107,214]and all(type(v)is int for v in plan['panel_indices']),'DIRECTION_GRADIENT_NO_UPDATE_BUDGET')
    owners=plan.get('source_owners');require(type(owners)is dict and {'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/audit/native_provider_hlc_learning_v1.py'}<=set(owners),'DIRECTION_GRADIENT_SOURCE_INVENTORY')
    for owner,digest in owners.items():
        p=repo/owner
        require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts
            and p.is_file()and not p.is_symlink()and p.resolve()==p and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'DIRECTION_GRADIENT_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});old={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()}
    require(bridge==native_v3_direction_gradient_source_bridge(old,producer_commit=bridge.get('producer_commit')),'DIRECTION_GRADIENT_SOURCE_BRIDGE')
    policy=_native_v3_development_read(repo/'NEXT_RUN_POLICY.json');parent=policy.get(name.lower(),{})
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
    require(all(policy.get(k)is False for k in flags),'DIRECTION_GRADIENT_ALL_TRAINING_CLOSED')
    require(parent.get('design')==design_ref and type(parent.get('remaining_invocations'))is int
        and type(parent.get('execution_authorized'))is bool and parent.get('relaunch_allowed')is False
        and parent.get('training_authorized')is False and parent.get('test_authorized')is False
        and parent.get('spending_authorized')is False,'DIRECTION_GRADIENT_DIAGNOSTIC_SCOPE')
    for scope in ('native_v3_bounded_development_test_20261127_001','native_v3_fit004_exact_recovery_20261128_001','native_v3_fit004_exact_recovery_20261128_002'):
        prior=policy.get(scope,{})
        require(prior.get('execution_authorized')is False and prior.get('active_phase')in(None,'')and prior.get('active_lane')in(None,'')
            and all(type(v)is dict and v.get('execution_authorized')is False and type(v.get('remaining_invocations'))is int
                and v['remaining_invocations']==0 for v in prior.get('lane_gates',prior.get('phase_gates',{})).values()),'DIRECTION_GRADIENT_CONSUMED_ROUTES_CLOSED')
    if preflight:
        require(parent['execution_authorized']is False and parent['remaining_invocations']==0,'DIRECTION_GRADIENT_PREFLIGHT_CLOSED')
    else:
        require(parent.get('status')=='ADMITTED_EXACT_V3_DIRECTION_GRADIENT'
            and parent.get('plan')=={'path':str(path),'sha256':plan_sha256}
            and parent['execution_authorized']is True and parent['remaining_invocations']==1,'DIRECTION_GRADIENT_ONE_USE_GATE')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'preflight':preflight,'execution':plan['execution']}

def _native_v3_direction_gradient_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_DIRECTION_GRADIENT';execution=_native_v3_development_execution('warm')
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_DIRECTION_GRADIENT_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'DIRECTION_GRADIENT_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'DIRECTION_GRADIENT_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()

def require_native_v3_direction_gradient_execution(*,plan_sha256):
    # Resource containment only; no optimizer or training authority is created.
    bound=_native_v3_direction_gradient_bound_plan(plan_sha256)
    proof=_native_v3_direction_gradient_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_direction_gradient','resource_proof_only':True,
        'training_authority_granted':False,'optimizer_authority_granted':False}

# END GX1 V3 DIRECTION GRADIENT GUARDS 20261128 001

# BEGIN GX1 V3 DIRECTION BLOCK ORDER GUARDS 20261128 001
_V3_DIRECTION_BLOCK_ORDER_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_BLOCK_ORDER_20261128_001'
_V3_DIRECTION_BLOCK_ORDER_PARENT = '6297d53e28e7362a9561c8cc6ef26c9122f1822c'
_V3_DIRECTION_BLOCK_ORDER_SHELL_ADDITIONS = (('NATIVE_V3_DIRECTION_GRADIENT=false\n', 'before', 'NATIVE_V3_DIRECTION_BLOCK_ORDER=false\nNATIVE_V3_DIRECTION_BLOCK_ORDER_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 DIRECTION GRADIENT ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 DIRECTION BLOCK ORDER ROUTE 20261128 001\nmatches_bound_native_v3_direction_block_order() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-direction-block-order-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_BLOCK_ORDER_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_direction_block_order() {\n  matches_bound_native_v3_direction_block_order "$@" || { echo \'FATAL: exact V3 block order CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 block order requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_BLOCK_ORDER_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 block order output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_DIRECTION_BLOCK_ORDER=true\n  NATIVE_V3_DIRECTION_BLOCK_ORDER_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=5400\n  TRAINER_MODEL_MAX_WALL_SECONDS=5370\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 DIRECTION BLOCK ORDER ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 DIRECTION GRADIENT DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 DIRECTION BLOCK ORDER DISPATCH 20261128 001\n  local direction_block_order_arg\n  for direction_block_order_arg in "$@"; do\n    case "$direction_block_order_arg" in\n      --v3-direction-block-order-plan-sha256|--v3-direction-block-order-plan-sha256=*) configure_native_v3_direction_block_order "$@"; return ;;\n    esac\n  done\n# END GX1 V3 DIRECTION BLOCK ORDER DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_DIRECTION_GRADIENT="$NATIVE_V3_DIRECTION_GRADIENT" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_DIRECTION_BLOCK_ORDER="$NATIVE_V3_DIRECTION_BLOCK_ORDER" \\\n  --setenv=GX1_NATIVE_V3_DIRECTION_BLOCK_ORDER_PLAN_SHA256="$NATIVE_V3_DIRECTION_BLOCK_ORDER_PLAN_SHA256" \\\n'))

def _native_v3_direction_block_order_without_additions(current):
    current=_native_v3_block_order_recovery_without_additions(current)
    require=_native_v3_development_require;names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    current=dict(current);begin='# BEGIN GX1 V3 DIRECTION BLOCK ORDER GUARDS 20261128 001\n';end='# END GX1 V3 DIRECTION BLOCK ORDER GUARDS 20261128 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_DIRECTION_BLOCK_ORDER_BLOCK')
    first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_direction_block_order_without_additions(current)\n'
    require(text.count(hook)==1,'ONE_DIRECTION_BLOCK_ORDER_BRIDGE_HOOK')
    current[names[0]]=text.replace(hook,'',1)
    shell=current[names[1]]
    for anchor,position,fragment in _V3_DIRECTION_BLOCK_ORDER_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_DIRECTION_BLOCK_ORDER_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    current[names[1]]=shell
    return current

def native_v3_direction_block_order_source_bridge(producer_hashes,*,producer_commit=_V3_DIRECTION_BLOCK_ORDER_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;require(producer_commit==_V3_DIRECTION_BLOCK_ORDER_PARENT,'DIRECTION_BLOCK_ORDER_BRIDGE_PARENT')
    repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names}
    original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};require(producer_hashes==original,'DIRECTION_BLOCK_ORDER_BRIDGE_PRODUCER_HASHES')
    current={n:(repo/n).read_text()for n in names}
    require(_native_v3_direction_block_order_without_additions(current)==before,'DIRECTION_BLOCK_ORDER_UNCHANGED_PREDECESSOR')
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,
        'old_numeric_resource_environment_function_unchanged':True,'new_order_controlflow_requires_scoped_review':True,
        'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}


def _native_v3_direction_block_order_bound_plan(plan_sha256):
    import hashlib,subprocess
    require=_native_v3_development_require
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'DIRECTION_BLOCK_ORDER_PLAN_SHA')
    repo=Path(__file__).resolve().parents[2];name=_V3_DIRECTION_BLOCK_ORDER_NAME
    args=['--v3-direction-block-order-plan-sha256',plan_sha256];preflight=sys.argv[-1:]==['--preflight']
    if preflight:args+=['--preflight']
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_provider_hlc_learning_v1.py'
        and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'DIRECTION_BLOCK_ORDER_EXACT_ARGV')
    path=repo/'configs/research'/(name+'.json');plan=_native_v3_development_read(path,plan_sha256)
    output=Path('/home/andre2/GX1_RUNS')/name
    require(plan.get('schema_version')=='gx1_native_v3_direction_block_order_plan_v1'
        and plan.get('stage')==name.lower()and plan.get('output_root')==str(output),'DIRECTION_BLOCK_ORDER_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()
        and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'DIRECTION_BLOCK_ORDER_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'DIRECTION_BLOCK_ORDER_SOURCE_COMMIT')
    require(plan.get('execution')==_native_v3_development_execution('fit'),'DIRECTION_BLOCK_ORDER_EXACT_EXECUTION')
    original_ref={'path':str(repo/'configs/research'/(_V3_DEVELOPMENT_NAME+'_FIT_004.json')),
        'sha256':'ebf7222c9fb403cf0adc26738cc682c088035dc2b2dc2fc5aff603a741660437'}
    design_ref={'path':str(Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'/'V3_DIRECTION_BLOCK_ORDER_DESIGN_20261128_001.json'),
        'sha256':'573e747a4ebea2f91a228a5853f4f16eb5a7411280dc62832d46a3e43f250942'}
    require(plan.get('original_plan')==original_ref and plan.get('design')==design_ref,'DIRECTION_BLOCK_ORDER_BOUND_REFS')
    original=_native_v3_development_read(original_ref['path'],original_ref['sha256'])
    _native_v3_development_read(design_ref['path'],design_ref['sha256'])
    require(plan.get('metadata',{}).get('original')==original
        and plan.get('model_contract')==original.get('model_contract')
        and plan.get('initial_reference')==original.get('initial_reference')
        and plan.get('recipe')==original.get('recipe'),'DIRECTION_BLOCK_ORDER_UNCHANGED_FUNCTION_FACTORY_RECIPE')
    schedule=plan.get('schedule',{});canonical=original['schedule'];permutations=schedule.get('permutations')
    require(schedule.get('schema_version')=='gx1_native_v3_whole_batch_order_schedule_v1'
        and schedule.get('canonical_schedule')==canonical and type(permutations)is list and len(permutations)==2
        and all(type(v)is list and len(v)==216 and all(type(i)is int for i in v)
            and sorted(v)==list(range(216))for v in permutations),'DIRECTION_BLOCK_ORDER_EXACT_PERMUTATIONS')
    ids=[i for permutation in permutations for i in permutation]
    require(schedule.get('logical_original_batch_ids')==ids
        and all(type(i)is int for i in schedule['logical_original_batch_ids'])
        and schedule.get('ordered_batch_source_rows_sha256')==[canonical['batch_source_rows_sha256'][i]for i in ids]
        and schedule.get('ordered_batch_issue_ns_sha256')==[canonical['batch_issue_ns_sha256'][i]for i in ids]
        and all(type(schedule.get(k))is int and schedule[k]==v for k,v in
            {'rows':20727,'batch_rows':96,'passes':2,'batches_per_pass':216,'logical_batches':432,'optimizer_updates':432,'skipped_batches':0}.items())
        and schedule.get('update_flags')==[True]*432 and all(type(v)is bool for v in schedule['update_flags'])
        and plan.get('metadata',{}).get('trajectory',{}).get('schedule')==schedule,'DIRECTION_BLOCK_ORDER_SOURCE_BOUND_CURSOR')
    expected=dict(original['limits'])
    expected.update(model_forwards=597,backbone_forwards=597,readout_forwards=597,
        logit_archive_writes=2,logit_archive_readbacks=2)
    limits=plan.get('limits')
    require(type(limits)is dict and all(type(v)is int for v in limits.values())and limits==expected
        and plan.get('checkpoint_cursors')==[1,432]and all(type(v)is int for v in plan['checkpoint_cursors'])
        and plan.get('panel_indices')==[0,107,214]and all(type(v)is int for v in plan['panel_indices']),'DIRECTION_BLOCK_ORDER_EXACT_BUDGET')
    owners=plan.get('source_owners');require(type(owners)is dict and {'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/audit/native_provider_hlc_learning_v1.py'}<=set(owners),'DIRECTION_BLOCK_ORDER_SOURCE_INVENTORY')
    for owner,digest in owners.items():
        p=repo/owner
        require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts
            and p.is_file()and not p.is_symlink()and p.resolve()==p and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'DIRECTION_BLOCK_ORDER_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});old={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()}
    require(bridge==native_v3_direction_block_order_source_bridge(old,producer_commit=bridge.get('producer_commit')),'DIRECTION_BLOCK_ORDER_SOURCE_BRIDGE')
    policy=_native_v3_development_read(repo/'NEXT_RUN_POLICY.json');parent=policy.get(name.lower(),{})
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
    require(all(policy.get(k)is (not preflight and k in flags[:2])for k in flags),'DIRECTION_BLOCK_ORDER_EXACT_FLAGS')
    require(parent.get('design')==design_ref and type(parent.get('remaining_invocations'))is int
        and type(parent.get('execution_authorized'))is bool and parent.get('relaunch_allowed')is False
        and parent.get('training_authorized')is (not preflight)and parent.get('test_authorized')is False
        and parent.get('spending_authorized')is False,'DIRECTION_BLOCK_ORDER_FIT_SCOPE')
    for scope in ('native_v3_bounded_development_test_20261127_001','native_v3_fit004_exact_recovery_20261128_001','native_v3_fit004_exact_recovery_20261128_002'):
        prior=policy.get(scope,{})
        require(prior.get('execution_authorized')is False and prior.get('active_phase')in(None,'')and prior.get('active_lane')in(None,'')
            and all(type(v)is dict and v.get('execution_authorized')is False and type(v.get('remaining_invocations'))is int
                and v['remaining_invocations']==0 for v in prior.get('lane_gates',prior.get('phase_gates',{})).values()),'DIRECTION_BLOCK_ORDER_CONSUMED_ROUTES_CLOSED')
    diagnostic=policy.get(_V3_DIRECTION_GRADIENT_NAME.lower(),{})
    require(diagnostic.get('execution_authorized')is False and diagnostic.get('remaining_invocations')==0
        and type(diagnostic.get('remaining_invocations'))is int and diagnostic.get('training_authorized')is False,'DIRECTION_BLOCK_ORDER_DIAGNOSTIC_CLOSED')
    if preflight:
        require(parent['execution_authorized']is False and parent['remaining_invocations']==0,'DIRECTION_BLOCK_ORDER_PREFLIGHT_CLOSED')
    else:
        require(parent.get('status')=='ADMITTED_EXACT_V3_DIRECTION_BLOCK_ORDER'
            and parent.get('plan')=={'path':str(path),'sha256':plan_sha256}
            and parent['execution_authorized']is True and parent['remaining_invocations']==1,'DIRECTION_BLOCK_ORDER_ONE_USE_GATE')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'preflight':preflight,'execution':plan['execution']}

def _native_v3_direction_block_order_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_DIRECTION_BLOCK_ORDER';execution=_native_v3_development_execution('fit')
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_DIRECTION_BLOCK_ORDER_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'DIRECTION_BLOCK_ORDER_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'DIRECTION_BLOCK_ORDER_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()

def require_native_v3_direction_block_order_execution(*,plan_sha256):
    # Resource containment only; the leaf owns exact claim and scoped fit admission.
    bound=_native_v3_direction_block_order_bound_plan(plan_sha256)
    proof=_native_v3_direction_block_order_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_direction_block_order','resource_proof_only':True,
        'training_authority_granted':False,'optimizer_authority_granted':False}

# END GX1 V3 DIRECTION BLOCK ORDER GUARDS 20261128 001

# BEGIN GX1 V3 BLOCK ORDER RECOVERY GUARDS 20261128 001
_V3_BLOCK_ORDER_RECOVERY_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_BLOCK_ORDER_RECOVERY_20261128_001'
_V3_BLOCK_ORDER_RECOVERY_PARENT = 'd405fbebdcd0621501def940bd90855bd1c5709f'
_V3_BLOCK_ORDER_RECOVERY_SHELL_ADDITIONS = (('NATIVE_V3_DIRECTION_BLOCK_ORDER=false\n', 'before', 'NATIVE_V3_BLOCK_ORDER_RECOVERY=false\nNATIVE_V3_BLOCK_ORDER_RECOVERY_PLAN_SHA256=\nNATIVE_V3_BLOCK_ORDER_RECOVERY_LANE=\n'), ('# BEGIN GX1 V3 DIRECTION BLOCK ORDER ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 BLOCK ORDER RECOVERY ROUTE 20261128 001\nmatches_bound_native_v3_block_order_recovery() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-block-order-recovery-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --lane ]] || return 1\n  case "$7" in reference|cold|recovery) ;; *) return 1 ;; esac\n  local plan_suffix="${7^^}"\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_BLOCK_ORDER_RECOVERY_20261128_001_${plan_suffix}.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_block_order_recovery() {\n  matches_bound_native_v3_block_order_recovery "$@" || { echo \'FATAL: exact V3 development CLI/plan required\' >&2; exit 75; }\n  [[ "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && "$SWAP" == 512M && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 development forbids alternate resource modes\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_BLOCK_ORDER_RECOVERY_20261128_001_$7"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 development output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_BLOCK_ORDER_RECOVERY=true\n  NATIVE_V3_BLOCK_ORDER_RECOVERY_PLAN_SHA256="$5"\n  NATIVE_V3_BLOCK_ORDER_RECOVERY_LANE="$7"\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G ]] || { echo \'FATAL: V3 NN requires canonical trainer20G\' >&2; exit 75; }\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  if [[ "$7" == recovery ]]; then TRAINER_MAX_WALL_SECONDS=5400; TRAINER_MODEL_MAX_WALL_SECONDS=5370; fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 BLOCK ORDER RECOVERY ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 DIRECTION BLOCK ORDER DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 BLOCK ORDER RECOVERY DISPATCH 20261128 001\n  local block_order_recovery_arg\n  for block_order_recovery_arg in "$@"; do\n    case "$block_order_recovery_arg" in\n      --v3-block-order-recovery-plan-sha256|--v3-block-order-recovery-plan-sha256=*) configure_native_v3_block_order_recovery "$@"; return ;;\n    esac\n  done\n# END GX1 V3 BLOCK ORDER RECOVERY DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_DIRECTION_BLOCK_ORDER="$NATIVE_V3_DIRECTION_BLOCK_ORDER" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_BLOCK_ORDER_RECOVERY="$NATIVE_V3_BLOCK_ORDER_RECOVERY" \\\n  --setenv=GX1_NATIVE_V3_BLOCK_ORDER_RECOVERY_PLAN_SHA256="$NATIVE_V3_BLOCK_ORDER_RECOVERY_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_BLOCK_ORDER_RECOVERY_LANE="$NATIVE_V3_BLOCK_ORDER_RECOVERY_LANE" \\\n'))

def _native_v3_block_order_recovery_without_additions(current):
    current=_native_v3_issue_mix_without_additions(current)
    require=_native_v3_development_require;names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    current=dict(current);begin='# BEGIN GX1 V3 BLOCK ORDER RECOVERY GUARDS 20261128 001\n';end='# END GX1 V3 BLOCK ORDER RECOVERY GUARDS 20261128 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_BLOCK_ORDER_RECOVERY_BLOCK')
    first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_block_order_recovery_without_additions(current)\n'
    require(text.count(hook)==1,'ONE_BLOCK_ORDER_RECOVERY_BRIDGE_HOOK')
    current[names[0]]=text.replace(hook,'',1)
    shell=current[names[1]]
    for anchor,position,fragment in _V3_BLOCK_ORDER_RECOVERY_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_BLOCK_ORDER_RECOVERY_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    current[names[1]]=shell
    return current

def native_v3_block_order_recovery_source_bridge(producer_hashes,*,producer_commit=_V3_BLOCK_ORDER_RECOVERY_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;require(producer_commit==_V3_BLOCK_ORDER_RECOVERY_PARENT,'BLOCK_ORDER_RECOVERY_BRIDGE_PARENT')
    repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names}
    original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};require(producer_hashes==original,'BLOCK_ORDER_RECOVERY_BRIDGE_PRODUCER_HASHES')
    current={n:(repo/n).read_text()for n in names}
    require(_native_v3_block_order_recovery_without_additions(current)==before,'BLOCK_ORDER_RECOVERY_UNCHANGED_PREDECESSOR')
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,
        'old_numeric_resource_environment_function_unchanged':True,'new_order_recovery_controlflow_requires_scoped_review':True,
        'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}


def _native_v3_block_order_recovery_bound_plan(plan_sha256,lane):
    import hashlib,subprocess
    require=_native_v3_development_require
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'BLOCK_ORDER_RECOVERY_PLAN_SHA')
    require(type(lane)is str and lane in ('reference','cold','recovery'),'BLOCK_ORDER_RECOVERY_LANE')
    repo=Path(__file__).resolve().parents[2];name=_V3_BLOCK_ORDER_RECOVERY_NAME
    args=['--v3-block-order-recovery-plan-sha256',plan_sha256,'--lane',lane];preflight=sys.argv[-1:]==['--preflight']
    if preflight:args+=['--preflight']
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_provider_hlc_learning_v1.py'
        and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'BLOCK_ORDER_RECOVERY_EXACT_ARGV')
    path=repo/'configs/research'/(name+'_'+lane.upper()+'.json');plan=_native_v3_development_read(path,plan_sha256)
    output=Path('/home/andre2/GX1_RUNS')/(name+'_'+lane)
    require(plan.get('schema_version')=='gx1_native_v3_block_order_recovery_plan_v1'
        and plan.get('stage')==name.lower()and plan.get('lane')==lane
        and plan.get('output_root')==str(output),'BLOCK_ORDER_RECOVERY_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()
        and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'BLOCK_ORDER_RECOVERY_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'BLOCK_ORDER_RECOVERY_SOURCE_COMMIT')
    require(plan.get('execution')==_native_v3_recovery_execution(lane),'BLOCK_ORDER_RECOVERY_EXACT_EXECUTION')
    original_ref={'path':str(repo/'configs/research'/(_V3_DIRECTION_BLOCK_ORDER_NAME+'.json')),
        'sha256':'15a59b3840d61d57d6e217967312a6b76e4e89d256ea902b619ec3fa8099a008'}
    receipt_ref={'path':str(Path('/home/andre2/GX1_RUNS')/_V3_DIRECTION_BLOCK_ORDER_NAME/'CURSOR001.json'),
        'sha256':'9d6f3ec4908f2cd2c60f1a6c5e8c9980f59bd8b2933dd0500e50bf8b3548a7f7'}
    design_ref={'path':str(Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'/'V3_BLOCK_ORDER_EXACT_RECOVERY_DESIGN_20261128_001.json'),
        'sha256':'737dd510ca83958d1f1bb192ef22ca40e072c0aa9b5c757cc3787bb464ebb830'}
    require(plan.get('original_plan')==original_ref and plan.get('checkpoint_receipt')==receipt_ref
        and plan.get('design')==design_ref,'BLOCK_ORDER_RECOVERY_BOUND_REFS')
    original=_native_v3_development_read(original_ref['path'],original_ref['sha256'])
    receipt=_native_v3_development_read(receipt_ref['path'],receipt_ref['sha256'])
    _native_v3_development_read(design_ref['path'],design_ref['sha256'])
    require(receipt.get('logical_cursor')==receipt.get('optimizer_updates')==1
        and receipt.get('producer_lane')=='block_order'and receipt.get('original_plan')==receipt.get('execution_plan')==original_ref
        and receipt.get('trajectory_sha256')==original['metadata']['trajectory']['contract_sha256']=='214fceb7d316c33edd928936612fa0ad3fc2fd3f9843396cea35e41fcbd3a0b6'
        and original['schedule']['contract_sha256']=='dba16db2b9c04c1fd988a79d3fd713b9719bbfc3514b76b38174b92ccfef19de'
        and plan.get('metadata',{}).get('original')==original and plan.get('metadata',{}).get('receipt')==receipt
        and plan.get('metadata',{}).get('trajectory')==original['metadata']['trajectory']
        and all(plan.get(k)==original.get(k)for k in ('schedule','recipe','model_contract','initial_reference')),'BLOCK_ORDER_RECOVERY_ORIGINAL_SHUFFLED_C1')
    protocol_ref=plan.get('protocol');protocol_path=repo/'configs/research'/(name.replace('_20261128_001','_PROTOCOL_20261128_001')+'.json')
    require(type(protocol_ref)is dict and set(protocol_ref)=={'path','sha256'}and protocol_ref['path']==str(protocol_path)
        and type(protocol_ref['sha256'])is str and re.fullmatch('[0-9a-f]{64}',protocol_ref['sha256'])is not None,'BLOCK_ORDER_RECOVERY_PROTOCOL_REF')
    protocol=_native_v3_development_read(protocol_path,protocol_ref['sha256'])
    require(protocol.get('schema_version')=='gx1_v3_block_order_recovery_protocol_v1'
        and protocol.get('experiment_id')==name and protocol.get('original_plan')==original_ref
        and protocol.get('checkpoint_receipt')==receipt_ref and protocol.get('original_trajectory')==original['metadata']['trajectory']
        and protocol.get('original_schedule')==original['schedule'],'BLOCK_ORDER_RECOVERY_COMMON_PROTOCOL')
    expected={k:0 for k in original['limits']};updates={'reference':2,'cold':1,'recovery':431}[lane];forwards={'reference':2,'cold':1,'recovery':596}[lane]
    expected.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,
        target_archive_loads=1,model_forwards=forwards,backbone_forwards=forwards,readout_forwards=forwards,
        optimizer_steps=updates,backward_calls=updates,checkpoint_writes=1,checkpoint_readbacks=1,
        checkpoint_receipt_writes=1,checkpoint_prepublication_loads=1)
    if lane!='reference':expected.update(checkpoint_loads=1,model_restores=1)
    if lane=='recovery':expected.update(autograd_calls=9,logit_archive_writes=2,logit_archive_readbacks=2)
    limits=plan.get('limits');require(type(limits)is dict and all(type(v)is int for v in limits.values())
        and limits==expected,'BLOCK_ORDER_RECOVERY_EXACT_BUDGET')
    owners=plan.get('source_owners');require(type(owners)is dict and {'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/audit/native_provider_hlc_learning_v1.py'}<=set(owners),'BLOCK_ORDER_RECOVERY_SOURCE_INVENTORY')
    for owner,digest in owners.items():
        p=repo/owner
        require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts
            and p.is_file()and not p.is_symlink()and p.resolve()==p and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'BLOCK_ORDER_RECOVERY_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});old={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()}
    require(bridge==native_v3_block_order_recovery_source_bridge(old,producer_commit=bridge.get('producer_commit')),'BLOCK_ORDER_RECOVERY_SOURCE_BRIDGE')
    policy=_native_v3_development_read(repo/'NEXT_RUN_POLICY.json');parent=policy.get(name.lower(),{})
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
    require(all(policy.get(k)is (not preflight and k in flags[:2])for k in flags),'BLOCK_ORDER_RECOVERY_EXACT_FLAGS')
    require(parent.get('original_plan')==original_ref and parent.get('checkpoint_receipt')==receipt_ref
        and parent.get('design')==design_ref and parent.get('protocol')==protocol_ref
        and parent.get('main_fit_authorized')is False and parent.get('test_authorized')is False
        and parent.get('spending_authorized')is False,'BLOCK_ORDER_RECOVERY_SCOPE')
    for scope in (_V3_DIRECTION_BLOCK_ORDER_NAME.lower(),_V3_DIRECTION_GRADIENT_NAME.lower()):
        prior=policy.get(scope,{})
        require(prior.get('execution_authorized')is False and prior.get('remaining_invocations')==0
            and type(prior.get('remaining_invocations'))is int and prior.get('training_authorized')is False
            and prior.get('relaunch_allowed')is False,'BLOCK_ORDER_RECOVERY_CONSUMED_ORIGINAL_CLOSED')
    lanes=parent.get('lane_gates',{})
    require(type(lanes)is dict and set(lanes)<=set(('reference','cold','recovery'))
        and all(type(v)is dict and type(v.get('remaining_invocations'))is int
            and all(type(v.get(k))is bool for k in ('execution_authorized','relaunch_allowed','training_authorized','test_authorized'))for v in lanes.values()),'BLOCK_ORDER_RECOVERY_TYPED_LANES')
    closed=lambda v:v['execution_authorized']is False and v['remaining_invocations']==0 and v['training_authorized']is False and v['test_authorized']is False and v['relaunch_allowed']is False
    if preflight:
        require(parent.get('execution_authorized')is False and parent.get('active_lane')in(None,'')
            and all(closed(v)for v in lanes.values()),'BLOCK_ORDER_RECOVERY_PREFLIGHT_CLOSED')
    else:
        status='ADMITTED_EXACT_V3_BLOCK_ORDER_RECOVERY_'+lane.upper()
        gate={'status':status,'plan':{'path':str(path),'sha256':plan_sha256},'execution_authorized':True,
            'remaining_invocations':1,'relaunch_allowed':False,'training_authorized':True,'test_authorized':False}
        require(parent.get('status')==status and parent.get('execution_authorized')is True and parent.get('active_lane')==lane
            and lanes.get(lane)==gate and all(closed(v)for k,v in lanes.items()if k!=lane),'BLOCK_ORDER_RECOVERY_ONE_USE_GATE')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'preflight':preflight,'execution':plan['execution']}

def _native_v3_block_order_recovery_environment(plan_sha256,lane):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_BLOCK_ORDER_RECOVERY';execution=_native_v3_recovery_execution(lane)
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,prefix+'_LANE':lane,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_BLOCK_ORDER_RECOVERY_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'BLOCK_ORDER_RECOVERY_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'BLOCK_ORDER_RECOVERY_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()

def require_native_v3_block_order_recovery_execution(*,plan_sha256,lane):
    # Resource containment only; semantic replay and the exact claim remain leaf-owned.
    bound=_native_v3_block_order_recovery_bound_plan(plan_sha256,lane)
    proof=_native_v3_block_order_recovery_environment(plan_sha256,lane)
    return {**proof,**bound,'kind':'provider_hlc_v3_block_order_recovery','lane':lane,'resource_proof_only':True,
        'training_authority_granted':False,'optimizer_authority_granted':False}

# END GX1 V3 BLOCK ORDER RECOVERY GUARDS 20261128 001

# BEGIN GX1 V3 ISSUE MIX GUARDS 20261128 001
_V3_ISSUE_MIX_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_ISSUE_MIX_20261128_001'
_V3_ISSUE_MIX_PARENT = '4cb788b15fb47f2b6b2273d34485a34753649f72'
_V3_ISSUE_MIX_PROFILE = 'gx1_native_provider_hlc_v3_issue_mix_trainer20g_v1'
_V3_ISSUE_MIX_SHELL_ADDITIONS = (('NATIVE_V3_BLOCK_ORDER_RECOVERY=false\n', 'before', 'NATIVE_V3_ISSUE_MIX=false\nNATIVE_V3_ISSUE_MIX_PLAN_SHA256=\nNATIVE_V3_ISSUE_MIX_LANE=\n'), ('# BEGIN GX1 V3 BLOCK ORDER RECOVERY ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 ISSUE MIX ROUTE 20261128 001\nmatches_bound_native_v3_issue_mix() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-issue-mix-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ \\\n    && "$6" == --lane ]] || return 1\n  case "$7" in reference|cold|fit) ;; *) return 1 ;; esac\n  local plan_suffix="${7^^}"\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_ISSUE_MIX_20261128_001_${plan_suffix}.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_issue_mix() {\n  matches_bound_native_v3_issue_mix "$@" || { echo \'FATAL: exact V3 issue mix CLI/plan required\' >&2; exit 75; }\n  [[ "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && "$SWAP" == 512M && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 issue mix forbids alternate resource modes\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_ISSUE_MIX_20261128_001_$7"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 issue mix output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_ISSUE_MIX=true\n  NATIVE_V3_ISSUE_MIX_PLAN_SHA256="$5"\n  NATIVE_V3_ISSUE_MIX_LANE="$7"\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G ]] || { echo \'FATAL: V3 NN requires canonical trainer20G\' >&2; exit 75; }\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  if [[ "$7" == fit ]]; then TRAINER_MAX_WALL_SECONDS=5400; TRAINER_MODEL_MAX_WALL_SECONDS=5370; fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 ISSUE MIX ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 BLOCK ORDER RECOVERY DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 ISSUE MIX DISPATCH 20261128 001\n  local issue_mix_arg\n  for issue_mix_arg in "$@"; do\n    case "$issue_mix_arg" in\n      --v3-issue-mix-plan-sha256|--v3-issue-mix-plan-sha256=*) configure_native_v3_issue_mix "$@"; return ;;\n    esac\n  done\n# END GX1 V3 ISSUE MIX DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_BLOCK_ORDER_RECOVERY="$NATIVE_V3_BLOCK_ORDER_RECOVERY" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_ISSUE_MIX="$NATIVE_V3_ISSUE_MIX" \\\n  --setenv=GX1_NATIVE_V3_ISSUE_MIX_PLAN_SHA256="$NATIVE_V3_ISSUE_MIX_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_ISSUE_MIX_LANE="$NATIVE_V3_ISSUE_MIX_LANE" \\\n'))


def _native_v3_issue_mix_execution(lane):
    _native_v3_development_require(lane in ('reference', 'cold', 'fit'), 'ISSUE_MIX_LANE')
    return _native_v3_development_execution('fit' if lane == 'fit' else 'cold' if lane == 'cold' else 'warm')


def _native_v3_issue_mix_without_additions(current):
    current=_native_v3_train_eval_gap_without_additions(current)
    require = _native_v3_development_require
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    current = dict(current)
    begin = '# BEGIN GX1 V3 ISSUE MIX GUARDS 20261128 001\n'
    end = '# END GX1 V3 ISSUE MIX GUARDS 20261128 001\n\n'
    text = current[names[0]]
    require(text.count(begin) == text.count(end) == 1, 'ONE_ISSUE_MIX_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_issue_mix_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_ISSUE_MIX_BRIDGE_HOOK')
    current[names[0]] = text.replace(hook, '', 1)
    shell = current[names[1]]
    for anchor, position, fragment in _V3_ISSUE_MIX_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_ISSUE_MIX_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current[names[1]] = shell
    return current


def native_v3_issue_mix_source_bridge(producer_hashes, *, producer_commit=_V3_ISSUE_MIX_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require
    require(producer_commit == _V3_ISSUE_MIX_PARENT, 'ISSUE_MIX_BRIDGE_PARENT')
    repo = Path(__file__).resolve().parents[2]
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'ISSUE_MIX_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_issue_mix_without_additions(current) == before, 'ISSUE_MIX_UNCHANGED_PREDECESSOR')
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True,
            'new_issue_mix_controlflow_requires_scoped_review': True,
            'owners': {n: {'original_sha256': original[n],
                          'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_issue_mix_bound_plan(plan_sha256, lane):
    import hashlib, subprocess
    require = _native_v3_development_require
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'ISSUE_MIX_PLAN_SHA')
    require(type(lane) is str and lane in ('reference', 'cold', 'fit'), 'ISSUE_MIX_LANE')
    repo = Path(__file__).resolve().parents[2]; name = _V3_ISSUE_MIX_NAME
    args = ['--v3-issue-mix-plan-sha256', plan_sha256, '--lane', lane]
    preflight = sys.argv[-1:] == ['--preflight']
    if preflight:
        args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_provider_hlc_learning_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'ISSUE_MIX_EXACT_ARGV')
    path = repo / 'configs/research' / (name + '_' + lane.upper() + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / (name + '_' + lane)
    require(plan.get('schema_version') == 'gx1_native_v3_direction_issue_mix_plan_v1'
            and plan.get('stage') == name.lower() and plan.get('lane') == lane
            and plan.get('output_root') == str(output), 'ISSUE_MIX_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'ISSUE_MIX_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'ISSUE_MIX_SOURCE_COMMIT')
    require(plan.get('execution_profile') == _V3_ISSUE_MIX_PROFILE
            and plan.get('execution') == _native_v3_issue_mix_execution(lane), 'ISSUE_MIX_EXACT_EXECUTION')
    control_ref = {'path': str(repo / 'configs/research' / (_V3_DIRECTION_BLOCK_ORDER_NAME + '.json')),
                   'sha256': '15a59b3840d61d57d6e217967312a6b76e4e89d256ea902b619ec3fa8099a008'}
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_DIRECTION_ISSUE_MIX_DESIGN_20261128_001.json'),
                  'sha256': '93a59021614b48f67a0b71e66c29926e3fc302d2f4bcf6187e9f8bdf7c0d75d2'}
    require(plan.get('original_plan') == control_ref and plan.get('design') == design_ref, 'ISSUE_MIX_BOUND_REFS')
    control = _native_v3_development_read(control_ref['path'], control_ref['sha256'])
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    original = control['metadata']['original']; metadata = plan.get('metadata', {})
    require(metadata.get('control') == control and metadata.get('original') == original
            and all(plan.get(k) == original.get(k) for k in ('recipe', 'model_contract', 'initial_reference'))
            and plan.get('backbone_gradient_policy') is None, 'ISSUE_MIX_UNCHANGED_FUNCTION_FACTORY')
    protocol_ref = plan.get('protocol')
    protocol_path = repo / 'configs/research' / 'NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_ISSUE_MIX_PROTOCOL_20261128_001.json'
    require(type(protocol_ref) is dict and set(protocol_ref) == {'path', 'sha256'}
            and protocol_ref['path'] == str(protocol_path) and type(protocol_ref['sha256']) is str
            and re.fullmatch('[0-9a-f]{64}', protocol_ref['sha256']) is not None, 'ISSUE_MIX_PROTOCOL_REF')
    protocol = _native_v3_development_read(protocol_path, protocol_ref['sha256'])
    schedule = plan.get('schedule'); trajectory = metadata.get('trajectory')
    require(protocol.get('schema_version') == 'gx1_v3_direction_issue_mix_protocol_v1'
            and protocol.get('experiment_id') == name and protocol.get('original_plan') == control_ref
            and protocol.get('design') == design_ref and protocol.get('original_schedule') == control['schedule']
            and protocol.get('recipe') == original['recipe'] and protocol.get('schedule') == schedule
            and protocol.get('original_trajectory') == trajectory and type(trajectory) is dict
            and trajectory.get('schedule') == schedule and trajectory.get('control_plan') == control_ref
            and trajectory.get('issue_mix_design') == design_ref
            and plan.get('initial_reuse') == protocol.get('initial_reuse') == control['initial_reuse']
            and plan.get('physical_input_identity') == protocol.get('physical_input_identity'), 'ISSUE_MIX_COMMON_PROTOCOL')
    scope = protocol.get('scope', {})
    require(plan.get('scope') == scope and scope.get('candidate_phase') == 'PASS2'
            and scope.get('single_changed_variable') == design['single_changed_variable']
            and scope.get('only_all5_and_original_stability_criteria') is True
            and scope.get('technical_weights_never_initializer') is True
            and scope.get('TEST_VAL_M1_GC_trade_spending') is False, 'ISSUE_MIX_ABSOLUTE_EVALUATION_SCOPE')
    ordering = design['ordering']
    geometry = {'rows': 20727, 'passes': 2, 'batch_rows': 96, 'batches_per_pass': 216,
                'logical_batches': 432, 'optimizer_updates': 432, 'skipped_batches': 0, 'seed': 20260911}
    require(type(schedule) is dict and schedule.get('schema_version') == 'gx1_native_v3_issue_mix_schedule_v1'
            and all(type(schedule.get(k)) is int and schedule[k] == v for k, v in geometry.items())
            and schedule.get('drop_last') is False and schedule.get('shuffle') is True
            and schedule.get('generator') == ordering['generator'] == 'private_numpy_Generator_PCG64'
            and type(schedule.get('update_flags')) is list and len(schedule['update_flags']) == 432
            and all(v is True for v in schedule['update_flags']), 'ISSUE_MIX_FIXED_GEOMETRY')
    sizes = schedule.get('logical_step_rows'); takes = schedule.get('cohort_takes')
    expected_sizes = [control['schedule']['original_batch_rows'][i] for i in control['schedule']['logical_original_batch_ids']]
    require(type(sizes) is list and all(type(n) is int for n in sizes)
            and sizes == expected_sizes == ordering['logical_step_rows']
            and type(takes) is list and len(takes) == 432
            and all(type(t) is list and len(t) == sizes[j] and all(type(i) is int and 0 <= i < 20727 for i in t)
                    and t == sorted(set(t)) for j, t in enumerate(takes)), 'ISSUE_MIX_TYPED_SORTED_MEMBERSHIP')
    require(all(sorted(i for t in takes[p * 216:(p + 1) * 216] for i in t) == list(range(20727)) for p in range(2)), 'ISSUE_MIX_COMPLETE_PASS_BIJECTIONS')
    hash_fields = {'raw_permutation_state_sha256_by_pass': 'raw_permutation_state_sha256_by_pass',
                   'actual_sorted_partition_stream_state_sha256_by_pass': 'actual_sorted_partition_stream_state_sha256_by_pass',
                   'cohort_take_state_sha256_by_logical_batch': 'actual_cohort_take_state_sha256_by_logical_batch'}
    require(all(schedule.get(k) == ordering[v] for k, v in hash_fields.items())
            and schedule.get('control_schedule_sha256') == ordering['control_schedule_sha256'] == control['schedule']['contract_sha256']
            and all(schedule.get(k) == original['schedule'][k] for k in ('source_rows_sha256', 'issue_ns_sha256')),
            'ISSUE_MIX_DESIGN_STREAM_BINDINGS')
    checkpoints = {'reference': [1, 2], 'cold': [2], 'fit': [1, 432]}[lane]
    require(plan.get('checkpoint_cursors') == checkpoints and all(type(v) is int for v in plan['checkpoint_cursors'])
            and plan.get('panel_indices') == [0, 107, 214] and all(type(v) is int for v in plan['panel_indices'])
            and type(plan.get('starting_cursor')) is int and plan['starting_cursor'] == (1 if lane == 'cold' else 0)
            and type(plan.get('ending_cursor')) is int and plan['ending_cursor'] == (432 if lane == 'fit' else 2), 'ISSUE_MIX_EXACT_CURSORS')
    expected_limits = {}
    for role in ('reference', 'cold', 'fit'):
        limits = dict.fromkeys(original['limits'], 0)
        updates, forwards, writes = {'reference': (2, 2, 2), 'cold': (1, 1, 1), 'fit': (432, 597, 2)}[role]
        limits.update(model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1, target_archive_loads=1,
            model_forwards=forwards, backbone_forwards=forwards, readout_forwards=forwards, optimizer_steps=updates,
            backward_calls=updates, checkpoint_writes=writes, checkpoint_readbacks=writes,
            checkpoint_receipt_writes=writes, checkpoint_prepublication_loads=writes)
        if role == 'cold':
            limits.update(checkpoint_loads=1, model_restores=1)
        if role == 'fit':
            limits.update(autograd_calls=9, logit_archive_writes=2, logit_archive_readbacks=2)
        expected_limits[role] = limits
    limits = plan.get('limits')
    require(type(limits) is dict and all(type(v) is int for v in limits.values()) and limits == expected_limits[lane]
            and protocol.get('limits') == expected_limits
            and all(type(v) is int for values in protocol['limits'].values() for v in values.values()), 'ISSUE_MIX_EXACT_BUDGET')
    owners = plan.get('source_owners')
    require(type(owners) is dict and {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh',
            'gx1/audit/native_provider_hlc_learning_v1.py'} <= set(owners), 'ISSUE_MIX_SOURCE_INVENTORY')
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'ISSUE_MIX_SOURCE_SHA')
    bridge = plan.get('guard_source_bridge', {})
    old = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_issue_mix_source_bridge(old, producer_commit=bridge.get('producer_commit')), 'ISSUE_MIX_SOURCE_BRIDGE')
    parents = plan.get('parents', {})
    required_parents = () if lane == 'reference' else ('reference',) if lane == 'cold' else ('reference', 'cold')
    require(type(parents) is dict and set(parents) == set(required_parents), 'ISSUE_MIX_QUALIFIED_ROLE_LINEAGE')
    for role, parent in parents.items():
        binding = parent.get('plan', {})
        require(type(binding) is dict and set(binding) == {'path', 'sha256'}
                and binding['path'] == str(repo / 'configs/research' / (name + '_' + role.upper() + '.json')), 'ISSUE_MIX_PARENT_PLAN_REF')
        previous = _native_v3_development_read(binding['path'], binding['sha256'])
        require(previous.get('lane') == role and previous.get('protocol') == protocol_ref
                and previous.get('source_commit') == plan['source_commit'] and previous.get('source_owners') == owners
                and previous.get('schedule') == schedule and previous.get('metadata', {}).get('trajectory') == trajectory,
                'ISSUE_MIX_FROZEN_ROLE_GENERATION')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    parent = policy.get(name.lower(), {})
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is (not preflight and k in flags[:2]) for k in flags), 'ISSUE_MIX_EXACT_FLAGS')
    require(parent.get('original_plan') == control_ref and parent.get('design') == design_ref
            and parent.get('protocol') == protocol_ref and all(parent.get(k) is False
                for k in ('main_fit_authorized', 'test_authorized', 'spending_authorized')), 'ISSUE_MIX_SCOPE')
    for scope in ('native_v3_bounded_development_test_20261127_001', 'native_v3_fit004_exact_recovery_20261128_001',
                  'native_v3_fit004_exact_recovery_20261128_002', _V3_BLOCK_ORDER_RECOVERY_NAME.lower()):
        prior = policy.get(scope, {})
        require(prior.get('execution_authorized') is False and prior.get('active_phase') in (None, '')
                and prior.get('active_lane') in (None, '')
                and all(type(v) is dict and v.get('execution_authorized') is False
                    and type(v.get('remaining_invocations')) is int and v['remaining_invocations'] == 0
                    for v in prior.get('lane_gates', prior.get('phase_gates', {})).values()), 'ISSUE_MIX_CONSUMED_ROUTES_CLOSED')
    for scope in (_V3_DIRECTION_GRADIENT_NAME.lower(), _V3_DIRECTION_BLOCK_ORDER_NAME.lower()):
        prior = policy.get(scope, {})
        require(prior.get('execution_authorized') is False and type(prior.get('remaining_invocations')) is int
                and prior['remaining_invocations'] == 0 and prior.get('training_authorized') is False
                and prior.get('relaunch_allowed') is False, 'ISSUE_MIX_CONSUMED_FLAT_ROUTES_CLOSED')
    lanes = parent.get('lane_gates', {})
    require(type(lanes) is dict and set(lanes) <= set(('reference', 'cold', 'fit'))
            and all(type(v) is dict and type(v.get('remaining_invocations')) is int
                and all(type(v.get(k)) is bool for k in ('execution_authorized', 'relaunch_allowed', 'training_authorized', 'test_authorized'))
                for v in lanes.values()), 'ISSUE_MIX_TYPED_LANES')
    closed = lambda v: v['execution_authorized'] is False and v['remaining_invocations'] == 0 and all(
        v[k] is False for k in ('training_authorized', 'test_authorized', 'relaunch_allowed'))
    status = 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_ISSUE_MIX_' + lane.upper()
    gate = {'status': status, 'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False,
            'training_authorized': not preflight, 'test_authorized': False}
    require(lanes.get(lane) == gate and all(closed(v) for k, v in lanes.items() if k != lane)
            and all(lanes.get(role, {}).get('plan') == parents[role]['plan'] for role in required_parents), 'ISSUE_MIX_ONE_USE_ROLE_GATE')
    if preflight:
        require(parent.get('execution_authorized') is False and parent.get('active_lane') in (None, '')
                and all(closed(v) for v in lanes.values()), 'ISSUE_MIX_PREFLIGHT_CLOSED')
    else:
        require(parent.get('status') == status and parent.get('execution_authorized') is True
                and parent.get('active_lane') == lane, 'ISSUE_MIX_ONLY_ACTIVE_ROLE')
        snapshot = evidence / ('V3_DIRECTION_ISSUE_MIX_' + lane.upper() + '_ADMITTED_POLICY_20261128_001.json')
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'ISSUE_MIX_EXACT_ROLE_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output),
            'preflight': preflight, 'execution': plan['execution']}



def _native_v3_issue_mix_environment(plan_sha256, lane):
    require = _native_v3_development_require
    prefix = 'GX1_NATIVE_V3_ISSUE_MIX'; execution = _native_v3_issue_mix_execution(lane)
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256, prefix + '_LANE': lane,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_ISSUE_MIX_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items()
                if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)), 'ISSUE_MIX_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'ISSUE_MIX_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_issue_mix_execution(*, plan_sha256, lane):
    # Resource containment only; exact source-issue membership and claim remain leaf-owned.
    bound = _native_v3_issue_mix_bound_plan(plan_sha256, lane)
    proof = _native_v3_issue_mix_environment(plan_sha256, lane)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_issue_mix', 'lane': lane, 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 ISSUE MIX GUARDS 20261128 001

# BEGIN GX1 V3 TRAIN EVAL GAP GUARDS 20261128 001
_V3_TRAIN_EVAL_GAP_NAME = 'NATIVE_ALL_TF_PROVIDER_HLC_V3_TRAIN_EVAL_GAP_20261128_001'
_V3_TRAIN_EVAL_GAP_PARENT = '60b81b2535aea22dc7cd5ba3a08e3a9f2258a6d3'
_V3_TRAIN_EVAL_GAP_PROFILE = 'gx1_native_provider_hlc_v3_train_eval_gap_trainer20g_v1'
_V3_TRAIN_EVAL_GAP_SHELL_ADDITIONS = (('NATIVE_V3_ISSUE_MIX=false\n', 'before', 'NATIVE_V3_TRAIN_EVAL_GAP=false\nNATIVE_V3_TRAIN_EVAL_GAP_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 ISSUE MIX ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 TRAIN EVAL GAP ROUTE 20261128 001\nmatches_bound_native_v3_train_eval_gap() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_provider_hlc_learning_v1 \\\n    && "$4" == --v3-train-eval-gap-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_TRAIN_EVAL_GAP_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_train_eval_gap() {\n  matches_bound_native_v3_train_eval_gap "$@" || { echo \'FATAL: exact V3 train/eval gap diagnostic CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 train/eval gap diagnostic requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_V3_TRAIN_EVAL_GAP_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 train/eval gap diagnostic output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_TRAIN_EVAL_GAP=true\n  NATIVE_V3_TRAIN_EVAL_GAP_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 TRAIN EVAL GAP ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 ISSUE MIX DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 TRAIN EVAL GAP DISPATCH 20261128 001\n  local train_eval_gap_arg\n  for train_eval_gap_arg in "$@"; do\n    case "$train_eval_gap_arg" in\n      --v3-train-eval-gap-plan-sha256|--v3-train-eval-gap-plan-sha256=*) configure_native_v3_train_eval_gap "$@"; return ;;\n    esac\n  done\n# END GX1 V3 TRAIN EVAL GAP DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_ISSUE_MIX="$NATIVE_V3_ISSUE_MIX" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_TRAIN_EVAL_GAP="$NATIVE_V3_TRAIN_EVAL_GAP" \\\n  --setenv=GX1_NATIVE_V3_TRAIN_EVAL_GAP_PLAN_SHA256="$NATIVE_V3_TRAIN_EVAL_GAP_PLAN_SHA256" \\\n'))


def _native_v3_train_eval_gap_without_additions(current):
    current=_native_v3_actual_step_observer_without_additions(current)
    require=_native_v3_development_require;names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    current=dict(current);begin='# BEGIN GX1 V3 TRAIN EVAL GAP GUARDS 20261128 001\n';end='# END GX1 V3 TRAIN EVAL GAP GUARDS 20261128 001\n\n'
    text=current[names[0]];require(text.count(begin)==text.count(end)==1,'ONE_TRAIN_EVAL_GAP_BLOCK')
    first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_train_eval_gap_without_additions(current)\n'
    require(text.count(hook)==1,'ONE_TRAIN_EVAL_GAP_BRIDGE_HOOK')
    current[names[0]]=text.replace(hook,'',1)
    shell=current[names[1]]
    for anchor,position,fragment in _V3_TRAIN_EVAL_GAP_SHELL_ADDITIONS:
        require(position=='before'and shell.count(anchor)==shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_TRAIN_EVAL_GAP_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    current[names[1]]=shell
    return current

def native_v3_train_eval_gap_source_bridge(producer_hashes,*,producer_commit=_V3_TRAIN_EVAL_GAP_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;require(producer_commit==_V3_TRAIN_EVAL_GAP_PARENT,'TRAIN_EVAL_GAP_BRIDGE_PARENT')
    repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names}
    original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};require(producer_hashes==original,'TRAIN_EVAL_GAP_BRIDGE_PRODUCER_HASHES')
    current={n:(repo/n).read_text()for n in names}
    require(_native_v3_train_eval_gap_without_additions(current)==before,'TRAIN_EVAL_GAP_UNCHANGED_PREDECESSOR')
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,
        'old_numeric_resource_environment_function_unchanged':True,'new_diagnostic_controlflow_requires_scoped_review':True,
        'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}

def _native_v3_train_eval_gap_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'TRAIN_EVAL_GAP_PLAN_SHA')
    repo = Path(__file__).resolve().parents[2]; name = _V3_TRAIN_EVAL_GAP_NAME
    args = ['--v3-train-eval-gap-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_provider_hlc_learning_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'TRAIN_EVAL_GAP_EXACT_ARGV')
    path = repo / 'configs/research' / (name + '.json'); plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / name
    require(plan.get('schema_version') == 'gx1_native_v3_train_eval_gap_plan_v1'
            and plan.get('stage') == name.lower() and plan.get('output_root') == str(output), 'TRAIN_EVAL_GAP_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'TRAIN_EVAL_GAP_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'TRAIN_EVAL_GAP_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_TRAIN_EVAL_GAP_PROFILE, 'TRAIN_EVAL_GAP_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_TRAIN_EVAL_GAP_DESIGN_20261128_003.json'),
                  'sha256': 'eb0f66e2e1454f3f0f56e10016be039d2cef56f421556a2363f5db461f34a000'}
    original_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
                    'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    final_root = Path('/home/andre2/GX1_RUNS') / (_V3_ISSUE_MIX_NAME + '_fit')
    receipt_ref = {'path': str(final_root / 'FINAL.json'), 'sha256': '1b67d9e51e211480c168b0eae05e5c1677e804e4e4d58e7b9bb1fb619271884d'}
    require(plan.get('original_plan') == original_ref and plan.get('checkpoint_receipt') == receipt_ref
            and plan.get('design') == design_ref, 'TRAIN_EVAL_GAP_BOUND_REFS')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    producer = _native_v3_development_read(original_ref['path'], original_ref['sha256'])
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    original = producer.get('metadata', {}).get('original')
    require(type(original) is dict and type(receipt.get('logical_cursor')) is int
            and type(receipt.get('optimizer_updates')) is int and receipt['logical_cursor'] == receipt['optimizer_updates'] == 432
            and receipt.get('producer_lane') == 'fit' and receipt.get('original_plan') == receipt.get('execution_plan') == original_ref
            and receipt.get('checkpoint') == design.get('frozen_FINAL')
            and design.get('producer_fit_plan') == original_ref and design.get('frozen_FINAL_receipt') == receipt_ref
            and plan.get('metadata', {}).get('original') == original and plan.get('metadata', {}).get('producer') == producer
            and plan.get('metadata', {}).get('receipt') == receipt
            and plan.get('metadata', {}).get('trajectory') == producer.get('metadata', {}).get('trajectory')
            and plan.get('model_contract') == producer.get('model_contract') and plan.get('recipe') == producer.get('recipe')
            and plan.get('physical_input_identity') == producer.get('physical_input_identity'), 'TRAIN_EVAL_GAP_FINAL_ONLY')
    inputs = plan.get('inputs', {})
    require(all(inputs.get(k) == value for k, value in {
        'design': design_ref, 'final_checkpoint_receipt': receipt_ref, 'final_checkpoint': receipt['checkpoint'],
        'saved_eval_logits': design.get('saved_eval_logits'), 'saved_eval_score': design.get('saved_eval_score')}.items()), 'TRAIN_EVAL_GAP_INPUT_REFS')
    expected = dict.fromkeys(producer['limits'], 0)
    expected.update(model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1,
        target_archive_loads=1, checkpoint_loads=1, model_restores=1, model_forwards=405,
        backbone_forwards=405, readout_forwards=405, logit_archive_writes=5, logit_archive_readbacks=5,
        saved_eval_logit_loads=1)
    limits = plan.get('limits')
    require(type(limits) is dict and all(type(v) is int for v in limits.values()) and limits == expected, 'TRAIN_EVAL_GAP_NO_UPDATE_BUDGET')
    passes = [{'label': 'EVAL_PARITY', 'training': False, 'equal_tf': True}] + [
        {'label': 'TRAIN_DRAW_' + str(i).zfill(2), 'training': True, 'equal_tf': False} for i in range(1, 5)]
    require(plan.get('passes') == passes and all(type(v.get(k)) is bool for v in plan['passes']
            for k in ('training', 'equal_tf')), 'TRAIN_EVAL_GAP_FIXED_PASSES')
    owners = plan.get('source_owners')
    require(type(owners) is dict and {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh',
            'gx1/audit/native_provider_hlc_learning_v1.py'} <= set(owners), 'TRAIN_EVAL_GAP_SOURCE_INVENTORY')
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'TRAIN_EVAL_GAP_SOURCE_SHA')
    bridge = plan.get('guard_source_bridge', {})
    old = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_train_eval_gap_source_bridge(old, producer_commit=bridge.get('producer_commit')), 'TRAIN_EVAL_GAP_SOURCE_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is False for k in flags), 'TRAIN_EVAL_GAP_ALL_TRAINING_CLOSED')
    for scope in ('native_v3_bounded_development_test_20261127_001', 'native_v3_fit004_exact_recovery_20261128_001',
                  'native_v3_fit004_exact_recovery_20261128_002', _V3_BLOCK_ORDER_RECOVERY_NAME.lower(), _V3_ISSUE_MIX_NAME.lower()):
        prior = policy.get(scope, {})
        gates = prior.get('lane_gates', prior.get('phase_gates', {}))
        require(prior.get('execution_authorized') is False and prior.get('active_phase') in (None, '')
                and prior.get('active_lane') in (None, '') and type(gates) is dict
                and all(type(v) is dict and v.get('execution_authorized') is False
                    and type(v.get('remaining_invocations')) is int and v['remaining_invocations'] == 0
                    and all(v.get(k) is False for k in ('training_authorized', 'test_authorized', 'relaunch_allowed'))
                    for v in gates.values()), 'TRAIN_EVAL_GAP_CONSUMED_ROUTES_CLOSED')
    for scope in (_V3_DIRECTION_GRADIENT_NAME.lower(), _V3_DIRECTION_BLOCK_ORDER_NAME.lower()):
        prior = policy.get(scope, {})
        require(prior.get('execution_authorized') is False and type(prior.get('remaining_invocations')) is int
                and prior['remaining_invocations'] == 0 and prior.get('training_authorized') is False
                and prior.get('relaunch_allowed') is False, 'TRAIN_EVAL_GAP_CONSUMED_FLAT_ROUTES_CLOSED')
    parent = policy.get(name.lower(), {})
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_TRAIN_EVAL_GAP',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False,
            'training_authorized': False, 'test_authorized': False, 'spending_authorized': False}
    require(type(parent) is dict and type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'relaunch_allowed',
                'training_authorized', 'test_authorized', 'spending_authorized'))
            and all(parent.get(k) == v for k, v in gate.items()) and parent.get('design') == design_ref,
            'TRAIN_EVAL_GAP_ONE_USE_GATE')
    if not preflight:
        snapshot = evidence / 'V3_TRAIN_EVAL_GAP_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'TRAIN_EVAL_GAP_EXACT_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output),
            'preflight': preflight, 'execution': plan['execution']}


def _native_v3_train_eval_gap_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_TRAIN_EVAL_GAP';execution=_native_v3_development_execution('warm')
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_TRAIN_EVAL_GAP_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'TRAIN_EVAL_GAP_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'TRAIN_EVAL_GAP_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()

def require_native_v3_train_eval_gap_execution(*,plan_sha256):
    # Resource containment only; no optimizer or training authority is created.
    bound=_native_v3_train_eval_gap_bound_plan(plan_sha256)
    proof=_native_v3_train_eval_gap_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_train_eval_gap','resource_proof_only':True,
        'training_authority_granted':False,'optimizer_authority_granted':False}

# END GX1 V3 TRAIN EVAL GAP GUARDS 20261128 001

# BEGIN GX1 V3 ACTUAL STEP OBSERVER GUARDS 20261128 001
_V3_ACTUAL_STEP_OBSERVER_PARENT = '25cab1bf29f241275b2624110d736e85fcd3bc0e'
_V3_ACTUAL_STEP_OBSERVER_NAME = 'NATIVE_V3_ACTUAL_STEP_OBSERVER_QUALIFICATION_20261128_001'
_V3_ACTUAL_STEP_OBSERVER_STAGE = 'native_v3_actual_step_observer_20261128_001'
_V3_ACTUAL_STEP_OBSERVER_PROFILE = 'gx1_native_actual_step_observer_qualification_trainer20g_v1'
_V3_ACTUAL_STEP_OBSERVER_SHELL_ADDITIONS = (('NATIVE_V3_TRAIN_EVAL_GAP=false\n', 'before', 'NATIVE_V3_ACTUAL_STEP_OBSERVER=false\nNATIVE_V3_ACTUAL_STEP_OBSERVER_PLAN_SHA256=\nNATIVE_V3_ACTUAL_STEP_OBSERVER_LANE=\n'), ('# BEGIN GX1 V3 TRAIN EVAL GAP ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 ACTUAL STEP OBSERVER ROUTE 20261128 001\nmatches_bound_native_v3_actual_step_observer() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_step_observer_qualify_v1 \\\n    && "$4" == --v3-actual-step-observer-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local lane expected_plan matches=0 matched_lane=\n  for lane in reference cold; do\n    expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_ACTUAL_STEP_OBSERVER_QUALIFICATION_20261128_001_${lane^^}.json"\n    if [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n      && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n      && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]; then\n      matches=$((matches+1)); matched_lane="$lane"\n    fi\n  done\n  [[ "$matches" == 1 ]] || return 1\n  NATIVE_V3_ACTUAL_STEP_OBSERVER_LANE="$matched_lane"\n}\nconfigure_native_v3_actual_step_observer() {\n  matches_bound_native_v3_actual_step_observer "$@" || { echo \'FATAL: exact V3 actual-step observer qualification CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 actual-step observer qualification requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_ACTUAL_STEP_OBSERVER_QUALIFICATION_20261128_001_$NATIVE_V3_ACTUAL_STEP_OBSERVER_LANE"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 actual-step observer qualification output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_ACTUAL_STEP_OBSERVER=true\n  NATIVE_V3_ACTUAL_STEP_OBSERVER_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 ACTUAL STEP OBSERVER ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 TRAIN EVAL GAP DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 ACTUAL STEP OBSERVER DISPATCH 20261128 001\n  local actual_step_observer_arg\n  for actual_step_observer_arg in "$@"; do\n    case "$actual_step_observer_arg" in\n      --v3-actual-step-observer-plan-sha256|--v3-actual-step-observer-plan-sha256=*) configure_native_v3_actual_step_observer "$@"; return ;;\n    esac\n  done\n# END GX1 V3 ACTUAL STEP OBSERVER DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_TRAIN_EVAL_GAP="$NATIVE_V3_TRAIN_EVAL_GAP" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER="$NATIVE_V3_ACTUAL_STEP_OBSERVER" \\\n  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER_PLAN_SHA256="$NATIVE_V3_ACTUAL_STEP_OBSERVER_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER_LANE="$NATIVE_V3_ACTUAL_STEP_OBSERVER_LANE" \\\n'))
_V3_ACTUAL_STEP_OBSERVER_CORE = 'gx1/audit/qualify_native_m5_full_gc_direction_v1.py'
_V3_ACTUAL_STEP_OBSERVER_CORE_SHA256 = 'c80fe2bec2febfa8e990adfc5f7f57213a42b1f58fb3a6de4c7fda5a7ada713d'
_V3_ACTUAL_STEP_OBSERVER_CORE_SIGNATURE = ('def future_cuda_step(model,optimizer,packet,plan,counts,index):\n',
    'def future_cuda_step(model,optimizer,packet,plan,counts,index,*,observer=None):\n')
_V3_ACTUAL_STEP_OBSERVER_CORE_ADDITIONS = (
    ("    need(not loss['skip_update']and bool(torch.isfinite(loss['loss'])),'FUTURE_CUDA_TRAIN_SUPPORT')\n",
     'FORWARD_LOSS', "    if observer is not None:observer('forward_loss',model=model,optimizer=optimizer,output=output,truth=packet['truth'],loss=loss,plan=plan,index=index)\n"),
    ("    loss['loss'].backward();counts['backward_calls']+=1\n",
     'BACKWARD', "    if observer is not None:observer('backward',model=model,optimizer=optimizer,index=index)\n"),
    ("    clipped=torch.nn.utils.clip_grad_norm_(gradients,plan['recipe']['gradient_clip_norm'],error_if_nonfinite=True)\n",
     'CLIP', "    if observer is not None:observer('clip',model=model,optimizer=optimizer,global_norm=clipped,index=index)\n"),
    ("    optimizer.step();counts['optimizer_steps']+=1\n",
     'STEP', "    if observer is not None:observer('step',model=model,optimizer=optimizer,index=index)\n"))


def _native_v3_actual_step_observer_core_projection(current):
    require = _native_v3_development_require
    old_signature, new_signature = _V3_ACTUAL_STEP_OBSERVER_CORE_SIGNATURE
    require(type(current) is str and current.count(new_signature) == 1
            and current.count(old_signature) == 0, 'ACTUAL_STEP_OBSERVER_EXACT_OPTIONAL_SIGNATURE')
    projected = current.replace(new_signature, old_signature, 1)
    for anchor, label, call in _V3_ACTUAL_STEP_OBSERVER_CORE_ADDITIONS:
        fragment = '    # BEGIN GX1 V3 ACTUAL STEP OBSERVER ' + label + ' 20261128\n' + call + \
            '    # END GX1 V3 ACTUAL STEP OBSERVER ' + label + ' 20261128\n'
        require(projected.count(fragment) == 1 and projected.count(anchor + fragment) == 1,
                'ACTUAL_STEP_OBSERVER_EXACT_ADDITIVE_PHASE_' + label)
        projected = projected.replace(anchor + fragment, anchor, 1)
    return projected


def _native_v3_actual_step_observer_without_additions(current):
    current=_native_v3_actual_step_observer_cold_recovery_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 ACTUAL STEP OBSERVER GUARDS 20261128 001\n'
    end = '# END GX1 V3 ACTUAL STEP OBSERVER GUARDS 20261128 001\n\n'
    text = current[name]
    require(text.count(begin) == text.count(end) == 1, 'ONE_ACTUAL_STEP_OBSERVER_GUARD_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_actual_step_observer_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_ACTUAL_STEP_OBSERVER_GUARD_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_ACTUAL_STEP_OBSERVER_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_ACTUAL_STEP_OBSERVER_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def native_v3_actual_step_observer_source_bridge(producer_hashes, *, producer_commit=_V3_ACTUAL_STEP_OBSERVER_PARENT):
    """Prove exactly four additive observations and the observer-off core projection."""
    import ast, hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_ACTUAL_STEP_OBSERVER_PARENT, 'ACTUAL_STEP_OBSERVER_BRIDGE_PARENT')
    name = _V3_ACTUAL_STEP_OBSERVER_CORE
    original = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo)
    digest = hashlib.sha256(original).hexdigest()
    require(digest == _V3_ACTUAL_STEP_OBSERVER_CORE_SHA256 and producer_hashes == {name: digest},
            'ACTUAL_STEP_OBSERVER_AUTHENTIC_CORE_HASH')
    path = repo / name
    require(path.is_file() and not path.is_symlink() and path.resolve() == path, 'ACTUAL_STEP_OBSERVER_CANONICAL_CORE')
    current = path.read_bytes(); projected = _native_v3_actual_step_observer_core_projection(current.decode())
    require(projected.encode() == original, 'ACTUAL_STEP_OBSERVER_UNCHANGED_CORE_BYTES')
    require(ast.dump(ast.parse(projected), include_attributes=False) == ast.dump(ast.parse(original), include_attributes=False),
            'ACTUAL_STEP_OBSERVER_UNCHANGED_CORE_AST')
    return {'producer_commit': producer_commit, 'owner': name, 'original_sha256': digest,
            'current_sha256': hashlib.sha256(current).hexdigest(), 'additive_observer_phases': 4,
            'observer_off_projection_byte_exact': True, 'observer_off_projection_AST_exact': True,
            'old_numeric_step_unchanged': True, 'new_observer_requires_separate_qualification': True,
            'training_authority_granted': False, 'execution_authority_granted': False}


def native_v3_actual_step_observer_guard_source_bridge(producer_hashes, *, producer_commit=_V3_ACTUAL_STEP_OBSERVER_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_ACTUAL_STEP_OBSERVER_PARENT, 'ACTUAL_STEP_OBSERVER_GUARD_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'ACTUAL_STEP_OBSERVER_GUARD_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_actual_step_observer_without_additions(current) == before, 'ACTUAL_STEP_OBSERVER_UNCHANGED_PREDECESSOR_GUARDS')
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'new_observer_controlflow_requires_scoped_review': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_actual_step_observer_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'ACTUAL_STEP_OBSERVER_PLAN_SHA')
    args = ['--v3-actual-step-observer-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_step_observer_qualify_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'ACTUAL_STEP_OBSERVER_EXACT_ARGV')
    candidates = [(lane, repo / 'configs/research' / (_V3_ACTUAL_STEP_OBSERVER_NAME + '_' + lane.upper() + '.json'))
                  for lane in ('reference', 'cold')]
    matches = [(lane, path) for lane, path in candidates if path.is_file() and not path.is_symlink()
               and path.resolve() == path and hashlib.sha256(path.read_bytes()).hexdigest() == plan_sha256]
    require(len(matches) == 1, 'ACTUAL_STEP_OBSERVER_ONE_CANONICAL_ROLE_PLAN')
    lane, path = matches[0]; plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / (_V3_ACTUAL_STEP_OBSERVER_NAME + '_' + lane)
    require(plan.get('schema_version') == 'gx1_native_v3_actual_step_observer_qualification_plan_v1'
            and plan.get('stage') == _V3_ACTUAL_STEP_OBSERVER_STAGE and plan.get('lane') == lane
            and plan.get('output_root') == str(output), 'ACTUAL_STEP_OBSERVER_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'ACTUAL_STEP_OBSERVER_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            'ACTUAL_STEP_OBSERVER_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_ACTUAL_STEP_OBSERVER_PROFILE, 'ACTUAL_STEP_OBSERVER_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_ACTUAL_STEP_OBSERVER_DESIGN_20261128_001.json'),
                  'sha256': 'faf07246d9fd7fdf92811a10668dc0431772efe90f086b2f967ecd2db23a3297'}
    producer_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
                    'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    final_root = Path('/home/andre2/GX1_RUNS') / (_V3_ISSUE_MIX_NAME + '_fit')
    receipt_ref = {'path': str(final_root / 'FINAL.json'), 'sha256': '1b67d9e51e211480c168b0eae05e5c1677e804e4e4d58e7b9bb1fb619271884d'}
    checkpoint_ref = {'path': str(final_root / 'FINAL.pt'), 'sha256': '577b5b37f5c4cfa98744cfeefb06e8156231488a7adc038f33cdfd685df86632'}
    require(plan.get('design') == design_ref and plan.get('producer_plan') == producer_ref
            and plan.get('authentic_final_receipt') == receipt_ref
            and plan.get('authentic_final_checkpoint') == checkpoint_ref, 'ACTUAL_STEP_OBSERVER_AUTHENTIC_FINAL_REFS')
    _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    producer = _native_v3_development_read(producer_ref['path'], producer_ref['sha256'])
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
            and receipt['logical_cursor'] == receipt['optimizer_updates'] == 432 and receipt.get('producer_lane') == 'fit'
            and receipt.get('original_plan') == receipt.get('execution_plan') == producer_ref and receipt.get('checkpoint') == checkpoint_ref
            and plan.get('metadata', {}).get('producer') == producer
            and plan.get('metadata', {}).get('original') == producer.get('metadata', {}).get('original')
            and plan.get('model_contract') == producer.get('model_contract') and plan.get('recipe') == producer.get('recipe'),
            'ACTUAL_STEP_OBSERVER_FINAL432_IDENTITY')
    require(type(plan.get('starting_cursor')) is int and type(plan.get('ending_cursor')) is int
            and plan['starting_cursor'] == (432 if lane == 'reference' else 433) and plan['ending_cursor'] == 434
            and plan.get('checkpoint_cursors') == ([433, 434] if lane == 'reference' else [434])
            and all(type(v) is int for v in plan['checkpoint_cursors'])
            and plan.get('observer_enabled') is (lane == 'cold')
            and plan.get('technical_weights_never_initializer') is True, 'ACTUAL_STEP_OBSERVER_BOUNDED_TECHNICAL_ROLE')
    count = 2 if lane == 'reference' else 1
    limits = dict.fromkeys(producer['limits'], 0)
    limits.update(model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1,
        target_archive_loads=1, checkpoint_loads=1, model_restores=1, model_forwards=count,
        backbone_forwards=count, readout_forwards=count, backward_calls=count, optimizer_steps=count,
        checkpoint_writes=count, checkpoint_readbacks=count, checkpoint_prepublication_loads=count,
        checkpoint_receipt_writes=count, observer_records=0 if lane == 'reference' else 1)
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == limits, 'ACTUAL_STEP_OBSERVER_EXACT_TECHNICAL_BUDGET')
    owners = plan.get('source_owners')
    require(type(owners) is dict and set(producer['source_owners']) <= set(owners)
            and {'gx1/audit/native_future_state_step_observer_qualify_v1.py', 'gx1/audit/native_future_state_step_observer_v1.py'} <= set(owners),
            'ACTUAL_STEP_OBSERVER_SOURCE_INVENTORY')
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'ACTUAL_STEP_OBSERVER_SOURCE_SHA')
    core_bridge = plan.get('core_source_bridge')
    require(core_bridge == native_v3_actual_step_observer_source_bridge(
        {_V3_ACTUAL_STEP_OBSERVER_CORE: producer['source_owners'][_V3_ACTUAL_STEP_OBSERVER_CORE]}), 'ACTUAL_STEP_OBSERVER_CORE_SOURCE_BRIDGE')
    bridge = plan.get('guard_source_bridge', {}); old = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_actual_step_observer_guard_source_bridge(old, producer_commit=bridge.get('producer_commit')),
            'ACTUAL_STEP_OBSERVER_GUARD_SOURCE_BRIDGE')
    parents = plan.get('parents', {}); expected_roles = () if lane == 'reference' else ('reference',)
    require(type(parents) is dict and set(parents) == set(expected_roles), 'ACTUAL_STEP_OBSERVER_EXACT_PARENT_ROLES')
    for role, parent in parents.items():
        previous_ref = parent.get('plan', {})
        require(type(previous_ref) is dict and set(previous_ref) == {'path', 'sha256'}
                and previous_ref['path'] == str(repo / 'configs/research' / (_V3_ACTUAL_STEP_OBSERVER_NAME + '_REFERENCE.json')),
                'ACTUAL_STEP_OBSERVER_REFERENCE_PARENT_PLAN')
        previous = _native_v3_development_read(previous_ref['path'], previous_ref['sha256'])
        require(previous.get('lane') == 'reference' and previous.get('source_commit') == plan['source_commit']
                and previous.get('source_owners') == owners and previous.get('protocol') == plan.get('protocol')
                and previous.get('metadata', {}).get('trajectory') == plan.get('metadata', {}).get('trajectory'),
                'ACTUAL_STEP_OBSERVER_SAME_FROZEN_QUALIFICATION_GENERATION')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is (not preflight and k in flags[:2]) for k in flags), 'ACTUAL_STEP_OBSERVER_EXACT_FLAGS')
    for scope in ('native_v3_bounded_development_test_20261127_001', 'native_v3_fit004_exact_recovery_20261128_001',
                  'native_v3_fit004_exact_recovery_20261128_002', _V3_BLOCK_ORDER_RECOVERY_NAME.lower(), _V3_ISSUE_MIX_NAME.lower()):
        prior = policy.get(scope, {}); gates = prior.get('lane_gates', prior.get('phase_gates', {}))
        require(prior.get('execution_authorized') is False and prior.get('active_phase') in (None, '')
                and prior.get('active_lane') in (None, '') and type(gates) is dict
                and all(type(v) is dict and v.get('execution_authorized') is False
                    and type(v.get('remaining_invocations')) is int and v['remaining_invocations'] == 0
                    and all(v.get(k) is False for k in ('training_authorized', 'test_authorized', 'relaunch_allowed'))
                    for v in gates.values()), 'ACTUAL_STEP_OBSERVER_CONSUMED_ROUTES_CLOSED')
    old_scopes = [policy.get(k, {}) for k in (_V3_DIRECTION_GRADIENT_NAME.lower(), _V3_DIRECTION_BLOCK_ORDER_NAME.lower(),
        _V3_TRAIN_EVAL_GAP_NAME.lower(), 'native_v3_frozen_batch_residual_audit_20261128_001', 'native_v3_frozen_batch_residual_audit_20261128_002')]
    old_scopes.append(policy.get(_V3_TRAIN_EVAL_GAP_NAME.lower(), {}).get('aggregation_completion', {}))
    require(all(v.get('execution_authorized') is False and type(v.get('remaining_invocations')) is int
                and v['remaining_invocations'] == 0 and v.get('training_authorized') is False
                and v.get('relaunch_allowed') is False for v in old_scopes), 'ACTUAL_STEP_OBSERVER_CONSUMED_FLAT_ROUTES_CLOSED')
    parent = policy.get(_V3_ACTUAL_STEP_OBSERVER_STAGE, {})
    protocol_ref = {'path': str(evidence / 'V3_ACTUAL_STEP_OBSERVER_QUALIFICATION_PROTOCOL_20261128_001.json'),
                    'sha256': 'c225d94342af1bf4b787373f1f3cdc5a5a4a08a09464e5c53ed06571492aae40'}
    require(parent.get('source_preparation_authorized') is True and parent.get('design') == design_ref
            and plan.get('protocol') == protocol_ref and parent.get('protocol') == protocol_ref
            and parent.get('producer_plan') == producer_ref and parent.get('authentic_final_receipt') == receipt_ref
            and parent.get('authentic_final_checkpoint') == checkpoint_ref, 'ACTUAL_STEP_OBSERVER_POLICY_SCOPE_PROTOCOL')
    protocol = _native_v3_development_read(protocol_ref['path'], protocol_ref['sha256'])
    require(protocol.get('schema_version') == 'gx1_v3_actual_step_observer_qualification_protocol_v1',
            'ACTUAL_STEP_OBSERVER_PROTOCOL_SCHEMA')
    lanes = parent.get('lane_gates', {})
    require(type(lanes) is dict and set(lanes) <= {'reference', 'cold'}
            and all(type(v) is dict and type(v.get('remaining_invocations')) is int
                and all(type(v.get(k)) is bool for k in ('execution_authorized', 'relaunch_allowed', 'training_authorized', 'test_authorized'))
                for v in lanes.values()), 'ACTUAL_STEP_OBSERVER_TYPED_LANES')
    closed = lambda v: v['execution_authorized'] is False and v['remaining_invocations'] == 0 and all(
        v[k] is False for k in ('training_authorized', 'test_authorized', 'relaunch_allowed'))
    status = 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_ACTUAL_STEP_OBSERVER_' + lane.upper()
    gate = {'status': status, 'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False,
            'training_authorized': not preflight, 'test_authorized': False}
    require(lanes.get(lane) == gate and all(closed(v) for k, v in lanes.items() if k != lane)
            and all(lanes.get(role, {}).get('plan') == parents[role]['plan'] for role in expected_roles),
            'ACTUAL_STEP_OBSERVER_ONE_USE_ROLE_GATE')
    if preflight:
        require(parent.get('execution_authorized') is False and parent.get('active_lane') in (None, '')
                and all(closed(v) for v in lanes.values()), 'ACTUAL_STEP_OBSERVER_PREFLIGHT_CLOSED')
    else:
        require(parent.get('status') == status and parent.get('execution_authorized') is True
                and parent.get('active_lane') == lane, 'ACTUAL_STEP_OBSERVER_ONLY_ACTIVE_ROLE')
        snapshot = evidence / ('V3_ACTUAL_STEP_OBSERVER_' + lane.upper() + '_ADMITTED_POLICY_20261128_001.json')
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'ACTUAL_STEP_OBSERVER_EXACT_ROLE_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output),
            'preflight': preflight, 'execution': plan['execution'], 'lane': lane}


def _native_v3_actual_step_observer_environment(plan_sha256, lane):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256, prefix + '_LANE': lane,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_ACTUAL_STEP_OBSERVER_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'ACTUAL_STEP_OBSERVER_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'ACTUAL_STEP_OBSERVER_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_actual_step_observer_execution(*, plan_sha256):
    bound = _native_v3_actual_step_observer_bound_plan(plan_sha256)
    proof = _native_v3_actual_step_observer_environment(plan_sha256, bound['lane'])
    return {**proof, **bound, 'kind': 'provider_hlc_v3_actual_step_observer_qualification', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 ACTUAL STEP OBSERVER GUARDS 20261128 001

# BEGIN GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY GUARDS 20261128 001
_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PARENT = '23b166541d86a02b91205c8ce3de7b63392c6be6'
_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_NAME = 'NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_20261128_001'
_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_STAGE = 'native_v3_actual_step_observer_cold_recovery_20261128_001'
_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PROFILE = 'gx1_native_actual_step_observer_cold_recovery_trainer20g_v1'
_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_SHELL_ADDITIONS = (('NATIVE_V3_ACTUAL_STEP_OBSERVER=false\n', 'before', 'NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY=false\nNATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 ACTUAL STEP OBSERVER ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY ROUTE 20261128 001\nmatches_bound_native_v3_actual_step_observer_cold_recovery() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_step_observer_cold_recovery_v1 \\\n    && "$4" == --v3-actual-step-observer-cold-recovery-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_actual_step_observer_cold_recovery() {\n  matches_bound_native_v3_actual_step_observer_cold_recovery "$@" || { echo \'FATAL: exact V3 actual-step observer cold recovery CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 actual-step observer cold recovery requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 actual-step observer cold recovery output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY=true\n  NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 ACTUAL STEP OBSERVER DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY DISPATCH 20261128 001\n  local actual_step_observer_cold_recovery_arg\n  for actual_step_observer_cold_recovery_arg in "$@"; do\n    case "$actual_step_observer_cold_recovery_arg" in\n      --v3-actual-step-observer-cold-recovery-plan-sha256|--v3-actual-step-observer-cold-recovery-plan-sha256=*) configure_native_v3_actual_step_observer_cold_recovery "$@"; return ;;\n    esac\n  done\n# END GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER="$NATIVE_V3_ACTUAL_STEP_OBSERVER" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY="$NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY" \\\n  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PLAN_SHA256="$NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PLAN_SHA256" \\\n'))


def _native_v3_actual_step_observer_cold_recovery_without_additions(current):
    current=_native_v3_observed_train_continuation_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY GUARDS 20261128 001\n'
    end = '# END GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_OBSERVER_COLD_RECOVERY_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_actual_step_observer_cold_recovery_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_OBSERVER_COLD_RECOVERY_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_OBSERVER_COLD_RECOVERY_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def native_v3_actual_step_observer_cold_recovery_guard_source_bridge(producer_hashes, *, producer_commit=_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PARENT, 'OBSERVER_COLD_RECOVERY_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'OBSERVER_COLD_RECOVERY_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_actual_step_observer_cold_recovery_without_additions(current) == before, 'OBSERVER_COLD_RECOVERY_OLD_GUARDS_BYTE_EXACT')
    immutable = ('gx1/audit/native_future_state_step_observer_qualify_v1.py',
        'gx1/audit/native_future_state_step_observer_v1.py', 'gx1/audit/native_future_state_training_v1.py',
        'gx1/audit/qualify_native_m5_full_gc_direction_v1.py', 'gx1/contracts/market_state_ta_integrated_model_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py')
    proof = {}
    for name in immutable:
        old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo); path = repo / name
        require(path.is_file() and not path.is_symlink() and path.resolve() == path and path.read_bytes() == old,
                'OBSERVER_COLD_RECOVERY_IMMUTABLE_MATH_OR_EXECUTION_OWNER')
        proof[name] = hashlib.sha256(old).hexdigest()
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'old_qualifier_and_math_byte_unchanged': proof,
            'new_cold_recovery_controlflow_requires_scoped_review': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_actual_step_observer_cold_recovery_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'OBSERVER_COLD_RECOVERY_PLAN_SHA')
    args = ['--v3-actual-step-observer-cold-recovery-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_step_observer_cold_recovery_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'OBSERVER_COLD_RECOVERY_EXACT_ARGV')
    path = repo / 'configs/research' / (_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_NAME + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / _V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_NAME
    require(plan.get('schema_version') == 'gx1_native_v3_actual_step_observer_cold_recovery_plan_v1'
            and plan.get('stage') == _V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_STAGE and plan.get('output_root') == str(output),
            'OBSERVER_COLD_RECOVERY_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'OBSERVER_COLD_RECOVERY_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            'OBSERVER_COLD_RECOVERY_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_PROFILE, 'OBSERVER_COLD_RECOVERY_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_DESIGN_20261128_001.json'),
                  'sha256': 'a4e157293c9339b2afbc4ef2bbf34718c832d932bead198398fc0a636b32b173'}
    cold_ref = {'path': str(repo / 'configs/research' / (_V3_ACTUAL_STEP_OBSERVER_NAME + '_COLD.json')),
                'sha256': 'cb14e5d4cdc9d65b76a689bf9994cf5528388571771318b496362922d45d23ac'}
    reference_ref = {'path': str(repo / 'configs/research' / (_V3_ACTUAL_STEP_OBSERVER_NAME + '_REFERENCE.json')),
                     'sha256': 'c578814baea374e9ab11e7b9ea6dbd6ce0f76f1f550e4321c249f5ee117aa78f'}
    require(plan.get('recovery_design') == design_ref and plan.get('original_cold_plan') == cold_ref
            and plan.get('reference_plan') == reference_ref, 'OBSERVER_COLD_RECOVERY_BOUND_ORIGINAL_REFS')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    cold = _native_v3_development_read(cold_ref['path'], cold_ref['sha256'])
    require(design.get('original_failed_COLD', {}).get('plan') == cold_ref
            and design.get('reference', {}).get('plan') == reference_ref
            and plan.get('metadata', {}).get('original_cold') == cold, 'OBSERVER_COLD_RECOVERY_AUTHENTIC_OLD_PLAN')
    unchanged = ('design', 'protocol', 'producer_plan', 'authentic_final_receipt', 'authentic_final_checkpoint',
        'recipe', 'model_contract', 'physical_input_identity', 'backbone_gradient_policy', 'parents')
    require(all(plan.get(k) == cold.get(k) for k in unchanged)
            and all(plan.get('metadata', {}).get(k) == cold.get('metadata', {}).get(k)
                for k in ('original', 'producer', 'receipt', 'trajectory')),
            'OBSERVER_COLD_RECOVERY_UNCHANGED_FUNCTION_AND_TRAJECTORY')
    require(plan.get('lane') == 'cold' and type(plan.get('starting_cursor')) is int and plan['starting_cursor'] == 433
            and type(plan.get('ending_cursor')) is int and plan['ending_cursor'] == 434
            and plan.get('checkpoint_cursors') == [434] and type(plan['checkpoint_cursors'][0]) is int
            and plan.get('observer_enabled') is True and plan.get('technical_weights_never_initializer') is True,
            'OBSERVER_COLD_RECOVERY_ONE_TECHNICAL_STEP')
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == cold.get('limits'), 'OBSERVER_COLD_RECOVERY_EXACT_OLD_COLD_BUDGET')
    inputs = plan.get('inputs', {})
    require(type(inputs) is dict and all(inputs.get(k) == v for k, v in cold['inputs'].items())
            and inputs.get('reference_cursor1_receipt') == design.get('reference_C433_receipt')
            and inputs.get('reference_cursor2_receipt') == design.get('reference_C434_receipt'),
            'OBSERVER_COLD_RECOVERY_AUTHENTIC_REFERENCE_C433_C434')
    owners = plan.get('source_owners')
    require(type(owners) is dict and set(cold['source_owners']) <= set(owners)
            and 'gx1/audit/native_future_state_step_observer_cold_recovery_v1.py' in owners, 'OBSERVER_COLD_RECOVERY_SOURCE_INVENTORY')
    mutable = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh',
               'tests/test_native_all_tf_provider_hlc_v3_development_guard_v1.py'}
    require(all(owners.get(k) == v for k, v in cold['source_owners'].items() if k not in mutable),
            'OBSERVER_COLD_RECOVERY_ALL_NON_GUARD_OWNERS_UNCHANGED')
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'OBSERVER_COLD_RECOVERY_SOURCE_SHA')
    bridge = plan.get('guard_source_bridge', {}); old = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_actual_step_observer_cold_recovery_guard_source_bridge(old, producer_commit=bridge.get('producer_commit')),
            'OBSERVER_COLD_RECOVERY_EXACT_GUARD_ONLY_SOURCE_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is (not preflight and k in flags[:2]) for k in flags), 'OBSERVER_COLD_RECOVERY_EXACT_FLAGS')
    original = policy.get(_V3_ACTUAL_STEP_OBSERVER_STAGE, {}); lanes = original.get('lane_gates', {})
    require(original.get('execution_authorized') is False and original.get('training_authorized') is False
            and type(original.get('remaining_invocations')) is int and original['remaining_invocations'] == 0
            and original.get('active_lane') in (None, '') and original.get('relaunch_allowed') is False
            and type(lanes) is dict and set(lanes) == {'reference', 'cold'}, 'OBSERVER_COLD_RECOVERY_OLD_QUALIFICATION_CLOSED')
    for lane, status in (('reference', 'CLOSED_CONSUMED_COMPLETE'), ('cold', 'CLOSED_CONSUMED_FAILED_CONSUMED')):
        v = lanes[lane]
        require(v.get('status') == status and type(v.get('remaining_invocations')) is int and v['remaining_invocations'] == 0
                and all(v.get(k) is False for k in ('execution_authorized', 'training_authorized', 'test_authorized', 'relaunch_allowed'))
                and v.get('plan') == (reference_ref if lane == 'reference' else cold_ref), 'OBSERVER_COLD_RECOVERY_OLD_ROLE_TERMINALS_CLOSED')
    for name, prior in policy.items():
        if name.startswith('native_') and name not in (_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_STAGE, _V3_ACTUAL_STEP_OBSERVER_STAGE) and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'OBSERVER_COLD_RECOVERY_OTHER_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {}))
            require(type(grouped) is dict, 'OBSERVER_COLD_RECOVERY_TYPED_OLD_ROLE_GATES')
            aggregation = prior.get('aggregation_completion')
            if aggregation is not None:
                require(type(aggregation) is dict and type(aggregation.get('remaining_invocations')) is int
                        and aggregation['remaining_invocations'] == 0
                        and all(aggregation.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'OBSERVER_COLD_RECOVERY_OLD_AGGREGATION_CLOSED')
            for gate in grouped.values():
                require(type(gate) is dict and type(gate.get('remaining_invocations')) is int and gate['remaining_invocations'] == 0
                        and all(gate.get(k) is False for k in ('execution_authorized', 'training_authorized', 'test_authorized', 'relaunch_allowed')),
                        'OBSERVER_COLD_RECOVERY_OTHER_NATIVE_ROLE_GATES_CLOSED')
    parent = policy.get(_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_STAGE, {})
    status = 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY'
    gate = {'status': status, 'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': not preflight,
            'test_authorized': False, 'spending_authorized': False}
    require(parent.get('design') == design_ref and parent.get('source_preparation_authorized') is True
            and type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent.get(k) == v for k, v in gate.items()),
            'OBSERVER_COLD_RECOVERY_EXACT_ONE_USE_GATE')
    if not preflight:
        snapshot = evidence / 'V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'OBSERVER_COLD_RECOVERY_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight,
            'execution': plan['execution'], 'lane': 'cold'}


def _native_v3_actual_step_observer_cold_recovery_environment(plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_OBSERVER_COLD_RECOVERY_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'OBSERVER_COLD_RECOVERY_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'OBSERVER_COLD_RECOVERY_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_actual_step_observer_cold_recovery_execution(*, plan_sha256):
    bound = _native_v3_actual_step_observer_cold_recovery_bound_plan(plan_sha256)
    proof = _native_v3_actual_step_observer_cold_recovery_environment(plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_actual_step_observer_cold_recovery', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY GUARDS 20261128 001

# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION GUARDS 20261128 001
_V3_OBSERVED_TRAIN_CONTINUATION_PARENT = '4c6124d988e977143006559840adb5ddffca9955'
_V3_OBSERVED_TRAIN_CONTINUATION_NAME = 'NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_001'
_V3_OBSERVED_TRAIN_CONTINUATION_STAGE = 'native_v3_observed_train_continuation_20261128_001'
_V3_OBSERVED_TRAIN_CONTINUATION_PROFILE = 'gx1_native_observed_train_continuation_trainer20g_v1'
_V3_OBSERVED_TRAIN_CONTINUATION_SHELL_ADDITIONS = (('NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY=false\n', 'before', 'NATIVE_V3_OBSERVED_TRAIN_CONTINUATION=false\nNATIVE_V3_OBSERVED_TRAIN_CONTINUATION_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION ROUTE 20261128 001\nmatches_bound_native_v3_observed_train_continuation() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_observed_train_continuation_v1 \\\n    && "$4" == --v3-observed-train-continuation-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_observed_train_continuation() {\n  matches_bound_native_v3_observed_train_continuation "$@" || { echo \'FATAL: exact V3 observed TRAIN continuation CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_OBSERVED_TRAIN_CONTINUATION=true\n  NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 OBSERVED TRAIN CONTINUATION ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 ACTUAL STEP OBSERVER COLD RECOVERY DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION DISPATCH 20261128 001\n  local observed_train_continuation_arg\n  for observed_train_continuation_arg in "$@"; do\n    case "$observed_train_continuation_arg" in\n      --v3-observed-train-continuation-plan-sha256|--v3-observed-train-continuation-plan-sha256=*) configure_native_v3_observed_train_continuation "$@"; return ;;\n    esac\n  done\n# END GX1 V3 OBSERVED TRAIN CONTINUATION DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY="$NATIVE_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION="$NATIVE_V3_OBSERVED_TRAIN_CONTINUATION" \\\n  --setenv=GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_PLAN_SHA256="$NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_PLAN_SHA256" \\\n'))


def _native_v3_observed_train_continuation_without_additions(current):
    current=_native_v3_observed_train_continuation_002_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION GUARDS 20261128 001\n'
    end = '# END GX1 V3 OBSERVED TRAIN CONTINUATION GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_OBSERVED_TRAIN_CONTINUATION_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_observed_train_continuation_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_OBSERVED_TRAIN_CONTINUATION_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_OBSERVED_TRAIN_CONTINUATION_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_OBSERVED_TRAIN_CONTINUATION_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def native_v3_observed_train_continuation_guard_source_bridge(producer_hashes, *, producer_commit=_V3_OBSERVED_TRAIN_CONTINUATION_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_OBSERVED_TRAIN_CONTINUATION_PARENT, 'OBSERVED_TRAIN_CONTINUATION_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'OBSERVED_TRAIN_CONTINUATION_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_observed_train_continuation_without_additions(current) == before, 'OBSERVED_TRAIN_CONTINUATION_OLD_GUARDS_BYTE_EXACT')
    immutable = ('gx1/audit/native_future_state_step_observer_qualify_v1.py',
        'gx1/audit/native_future_state_step_observer_v1.py', 'gx1/audit/native_future_state_training_v1.py',
        'gx1/audit/qualify_native_m5_full_gc_direction_v1.py', 'gx1/contracts/market_state_ta_integrated_model_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py')
    proof = {}
    for name in immutable:
        old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo); path = repo / name
        require(path.is_file() and not path.is_symlink() and path.resolve() == path and path.read_bytes() == old,
                'OBSERVED_TRAIN_CONTINUATION_IMMUTABLE_NN_OWNER')
        proof[name] = hashlib.sha256(old).hexdigest()
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'old_NN_source_byte_unchanged': proof,
            'new_continuation_controlflow_requires_scoped_review': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_observed_train_continuation_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'OBSERVED_CONTINUATION_PLAN_SHA')
    args = ['--v3-observed-train-continuation-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_observed_train_continuation_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'OBSERVED_CONTINUATION_EXACT_ARGV')
    path = repo / 'configs/research' / (_V3_OBSERVED_TRAIN_CONTINUATION_NAME + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / _V3_OBSERVED_TRAIN_CONTINUATION_NAME
    require(plan.get('schema_version') == 'gx1_native_v3_observed_train_continuation_plan_v1'
            and plan.get('stage') == _V3_OBSERVED_TRAIN_CONTINUATION_STAGE and plan.get('output_root') == str(output),
            'OBSERVED_CONTINUATION_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'OBSERVED_CONTINUATION_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            'OBSERVED_CONTINUATION_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_OBSERVED_TRAIN_CONTINUATION_PROFILE, 'OBSERVED_CONTINUATION_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_OBSERVED_TRAIN_CONTINUATION_DESIGN_20261128_001.json'),
                  'sha256': '5b04f35e2765c45c2cf331cada40f0d96497b1561e69183add7a38be6a5eb269'}
    producer_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
                    'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    final_root = Path('/home/andre2/GX1_RUNS') / (_V3_ISSUE_MIX_NAME + '_fit')
    receipt_ref = {'path': str(final_root / 'FINAL.json'), 'sha256': '1b67d9e51e211480c168b0eae05e5c1677e804e4e4d58e7b9bb1fb619271884d'}
    checkpoint_ref = {'path': str(final_root / 'FINAL.pt'), 'sha256': '577b5b37f5c4cfa98744cfeefb06e8156231488a7adc038f33cdfd685df86632'}
    require(plan.get('design') == design_ref and plan.get('producer_plan') == producer_ref
            and plan.get('authentic_final_receipt') == receipt_ref and plan.get('authentic_final_checkpoint') == checkpoint_ref,
            'OBSERVED_CONTINUATION_GENUINE_FINAL432_REFS')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    producer = _native_v3_development_read(producer_ref['path'], producer_ref['sha256'])
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
            and receipt['logical_cursor'] == receipt['optimizer_updates'] == 432 and receipt.get('producer_lane') == 'fit'
            and receipt.get('original_plan') == receipt.get('execution_plan') == producer_ref and receipt.get('checkpoint') == checkpoint_ref
            and plan.get('metadata', {}).get('producer') == producer and plan.get('metadata', {}).get('receipt') == receipt
            and plan.get('metadata', {}).get('original') == producer.get('metadata', {}).get('original')
            and plan.get('recipe') == producer.get('recipe') and plan.get('model_contract') == producer.get('model_contract')
            and plan.get('physical_input_identity') == producer.get('physical_input_identity')
            and 'backbone_gradient_policy' in plan and plan['backbone_gradient_policy'] is None, 'OBSERVED_CONTINUATION_UNCHANGED_FUNCTION')
    require(type(plan.get('starting_cursor')) is int and plan['starting_cursor'] == 432
            and type(plan.get('ending_cursor')) is int and plan['ending_cursor'] == 648
            and plan.get('checkpoint_cursors') == [433, 648] and all(type(v) is int for v in plan['checkpoint_cursors'])
            and plan.get('observer_enabled') is True and plan.get('phase_alias') == design.get('phase_alias'),
            'OBSERVED_CONTINUATION_FIXED_ENDPOINT_AND_ALIAS')
    old = producer['schedule']; schedule = plan.get('schedule'); expected = dict(old); expected.pop('contract_sha256')
    expected.update(schema_version='gx1_native_v3_observed_train_continuation_schedule_v1', logical_batches=648,
        optimizer_updates=648, passes=3, skipped_batches=0, original_prefix_schedule_sha256=old['contract_sha256'],
        original_take_indices_appended=list(range(216, 432)), order_mode='repeat_locked_original_second_pass_once')
    for key in ('cohort_takes', 'logical_step_rows', 'cohort_take_state_sha256_by_logical_batch', 'update_flags'):
        expected[key] = old[key] + old[key][216:432]
    for key in ('raw_permutation_state_sha256_by_pass', 'actual_sorted_partition_stream_state_sha256_by_pass'):
        expected[key] = old[key] + [old[key][1]]
    require(type(schedule) is dict and set(schedule) == set(expected) | {'contract_sha256'}
            and all(schedule.get(k) == v for k, v in expected.items())
            and type(schedule.get('contract_sha256')) is str and re.fullmatch('[0-9a-f]{64}', schedule['contract_sha256']) is not None
            and all(type(schedule.get(k)) is int for k in ('logical_batches', 'optimizer_updates', 'passes', 'skipped_batches'))
            and all(type(v) is int for v in schedule['logical_step_rows'] + schedule['original_take_indices_appended'])
            and all(type(v) is bool for v in schedule['update_flags'])
            and all(type(take) is list and all(type(v) is int for v in take) for take in schedule['cohort_takes'])
            and plan.get('metadata', {}).get('trajectory', {}).get('schedule') == schedule, 'OBSERVED_CONTINUATION_EXACT_648_SCHEDULE')
    limits = dict.fromkeys(producer['limits'], 0)
    limits.update(model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1,
        target_archive_loads=1, checkpoint_loads=1, model_restores=1, model_forwards=297, backbone_forwards=297,
        readout_forwards=297, backward_calls=216, optimizer_steps=216, observer_records=216,
        checkpoint_writes=2, checkpoint_readbacks=2, checkpoint_prepublication_loads=2,
        checkpoint_receipt_writes=2, logit_archive_writes=1, logit_archive_readbacks=1)
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == limits, 'OBSERVED_CONTINUATION_EXACT_BUDGET')
    require(type(plan.get('inputs')) is dict and all(plan['inputs'].get(k) == v for k, v in producer['inputs'].items()),
            'OBSERVED_CONTINUATION_PRESERVED_INPUT_ROLES')
    owners = plan.get('source_owners'); new = {'gx1/audit/native_future_state_observed_train_continuation_v1.py',
        'tests/test_native_future_state_observed_train_continuation_v1.py', 'tests/test_native_observed_train_continuation_guard_v1.py'}
    require(type(owners) is dict and set(producer['source_owners']) | new <= set(owners), 'OBSERVED_CONTINUATION_SOURCE_INVENTORY')
    guards = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh'}
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'OBSERVED_CONTINUATION_SOURCE_SHA')
        if owner not in new | guards:
            previous = subprocess.check_output(['git', 'show', _V3_OBSERVED_TRAIN_CONTINUATION_PARENT + ':' + owner], cwd=repo)
            require(hashlib.sha256(previous).hexdigest() == digest, 'OBSERVED_CONTINUATION_ALL_OLD_NON_GUARD_SOURCE_UNCHANGED')
    bridge = plan.get('guard_source_bridge', {}); hashes = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_observed_train_continuation_guard_source_bridge(hashes, producer_commit=bridge.get('producer_commit')),
            'OBSERVED_CONTINUATION_STRICT_GUARD_SOURCE_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is (not preflight and k in flags[:2]) for k in flags), 'OBSERVED_CONTINUATION_EXACT_FLAGS')
    for name, prior in policy.items():
        if name.startswith('native_') and name != _V3_OBSERVED_TRAIN_CONTINUATION_STAGE and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'OBSERVED_CONTINUATION_OLD_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {})); require(type(grouped) is dict, 'OBSERVED_CONTINUATION_TYPED_OLD_LANES')
            for value in list(grouped.values()) + ([prior['aggregation_completion']] if 'aggregation_completion' in prior else []):
                require(type(value) is dict and type(value.get('remaining_invocations')) is int and value['remaining_invocations'] == 0
                        and all(value.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'OBSERVED_CONTINUATION_OLD_NATIVE_ROLE_GATES_CLOSED')
    recovery = policy.get(_V3_ACTUAL_STEP_OBSERVER_COLD_RECOVERY_STAGE, {})
    require(recovery.get('status') == 'CLOSED_CONSUMED_COMPLETE' and recovery.get('actual_review') == design.get('basis'),
            'OBSERVED_CONTINUATION_OPERATIONAL_OBSERVER_QUALIFIED')
    parent = policy.get(_V3_OBSERVED_TRAIN_CONTINUATION_STAGE, {})
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_OBSERVED_TRAIN_CONTINUATION',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': not preflight,
            'test_authorized': False, 'spending_authorized': False}
    require(parent.get('design') == design_ref and parent.get('source_preparation_authorized') is True
            and type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent.get(k) == v for k, v in gate.items()),
            'OBSERVED_CONTINUATION_EXACT_ONE_USE_GATE')
    if not preflight:
        snapshot = evidence / 'V3_OBSERVED_TRAIN_CONTINUATION_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'OBSERVED_CONTINUATION_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight, 'execution': plan['execution']}


def _native_v3_observed_train_continuation_environment(plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_OBSERVED_CONTINUATION_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'OBSERVED_CONTINUATION_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'OBSERVED_CONTINUATION_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_observed_train_continuation_execution(*, plan_sha256):
    bound = _native_v3_observed_train_continuation_bound_plan(plan_sha256)
    proof = _native_v3_observed_train_continuation_environment(plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_observed_train_continuation', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 OBSERVED TRAIN CONTINUATION GUARDS 20261128 001

# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION 002 GUARDS 20261128 001
_V3_OBSERVED_TRAIN_CONTINUATION_002_PARENT = 'ba00b1e121c3601494092c2f866bd6b912410e6c'
_V3_OBSERVED_TRAIN_CONTINUATION_002_NAME = 'NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_002'
_V3_OBSERVED_TRAIN_CONTINUATION_002_STAGE = 'native_v3_observed_train_continuation_20261128_002'
_V3_OBSERVED_TRAIN_CONTINUATION_002_PROFILE = 'gx1_native_observed_train_continuation_002_trainer20g_v1'
_V3_OBSERVED_TRAIN_CONTINUATION_002_SHELL_ADDITIONS = (('NATIVE_V3_OBSERVED_TRAIN_CONTINUATION=false\n', 'before', 'NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002=false\nNATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION 002 ROUTE 20261128 001\nmatches_bound_native_v3_observed_train_continuation_002() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_observed_train_continuation_002_v1 \\\n    && "$4" == --v3-observed-train-continuation-002-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_002.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_observed_train_continuation_002() {\n  matches_bound_native_v3_observed_train_continuation_002 "$@" || { echo \'FATAL: exact V3 observed TRAIN continuation CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_002"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002=true\n  NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 OBSERVED TRAIN CONTINUATION 002 ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION 002 DISPATCH 20261128 001\n  local observed_train_continuation_002_arg\n  for observed_train_continuation_002_arg in "$@"; do\n    case "$observed_train_continuation_002_arg" in\n      --v3-observed-train-continuation-002-plan-sha256|--v3-observed-train-continuation-002-plan-sha256=*) configure_native_v3_observed_train_continuation_002 "$@"; return ;;\n    esac\n  done\n# END GX1 V3 OBSERVED TRAIN CONTINUATION 002 DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION="$NATIVE_V3_OBSERVED_TRAIN_CONTINUATION" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002="$NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002" \\\n  --setenv=GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002_PLAN_SHA256="$NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002_PLAN_SHA256" \\\n'))


def _native_v3_observed_train_continuation_002_without_additions(current):
    current=_native_v3_frozen_final864_mode_gap_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION 002 GUARDS 20261128 001\n'
    end = '# END GX1 V3 OBSERVED TRAIN CONTINUATION 002 GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_OBSERVED_CONTINUATION_002_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_observed_train_continuation_002_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_OBSERVED_CONTINUATION_002_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_OBSERVED_TRAIN_CONTINUATION_002_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_OBSERVED_CONTINUATION_002_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def native_v3_observed_train_continuation_002_guard_source_bridge(producer_hashes, *, producer_commit=_V3_OBSERVED_TRAIN_CONTINUATION_002_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_OBSERVED_TRAIN_CONTINUATION_002_PARENT, 'OBSERVED_CONTINUATION_002_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'OBSERVED_CONTINUATION_002_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_observed_train_continuation_002_without_additions(current) == before, 'OBSERVED_CONTINUATION_002_OLD_GUARDS_BYTE_EXACT')
    immutable = ('gx1/audit/native_future_state_observed_train_continuation_v1.py',
        'gx1/audit/native_future_state_step_observer_qualify_v1.py', 'gx1/audit/native_future_state_step_observer_v1.py',
        'gx1/audit/native_future_state_training_v1.py', 'gx1/audit/qualify_native_m5_full_gc_direction_v1.py',
        'gx1/contracts/market_state_ta_integrated_model_v1.py', 'gx1/contracts/market_state_ta_integrated_objective_v1.py')
    proof = {}
    for name in immutable:
        old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo); path = repo / name
        require(path.is_file() and not path.is_symlink() and path.resolve() == path and path.read_bytes() == old,
                'OBSERVED_CONTINUATION_002_IMMUTABLE_NN_OR_001_OWNER')
        proof[name] = hashlib.sha256(old).hexdigest()
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'old_NN_and_001_source_byte_unchanged': proof,
            'new_002_controlflow_requires_scoped_review': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_observed_train_continuation_002_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'OBSERVED_CONTINUATION_002_PLAN_SHA')
    args = ['--v3-observed-train-continuation-002-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_observed_train_continuation_002_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'OBSERVED_CONTINUATION_002_EXACT_ARGV')
    path = repo / 'configs/research' / (_V3_OBSERVED_TRAIN_CONTINUATION_002_NAME + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / _V3_OBSERVED_TRAIN_CONTINUATION_002_NAME
    require(plan.get('schema_version') == 'gx1_native_v3_observed_train_continuation_plan_v2'
            and plan.get('stage') == _V3_OBSERVED_TRAIN_CONTINUATION_002_STAGE and plan.get('output_root') == str(output),
            'OBSERVED_CONTINUATION_002_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'OBSERVED_CONTINUATION_002_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            'OBSERVED_CONTINUATION_002_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_OBSERVED_TRAIN_CONTINUATION_002_PROFILE, 'OBSERVED_CONTINUATION_002_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_OBSERVED_TRAIN_CONTINUATION_DESIGN_20261128_002.json'),
                  'sha256': 'f52d056a1715f13180b6aee375ae17fd45eb992644bf447f38a0239ebf34bf30'}
    parent_ref = {'path': str(repo / 'configs/research' / (_V3_OBSERVED_TRAIN_CONTINUATION_NAME + '.json')),
                  'sha256': 'c4e9b8ff8f760b062d773b08a585caeff88cec551ced3f6e57704da61c50f41f'}
    original_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
                    'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    final_root = Path('/home/andre2/GX1_RUNS') / _V3_OBSERVED_TRAIN_CONTINUATION_NAME
    receipt_ref = {'path': str(final_root / 'FINAL648.json'), 'sha256': 'f3534bdeeb460a56f04b5c8fa7b7142a56e43341ef6075b653fd30558fc8d0b3'}
    checkpoint_ref = {'path': str(final_root / 'FINAL648.pt'), 'sha256': 'c21159dcade8f0fe36eddd4d0d53c62d1fa07be2985a19b18b7b0d4232b8d150'}
    require(plan.get('design') == design_ref and plan.get('producer_plan') == parent_ref
            and plan.get('original_producer_plan') == original_ref and plan.get('authentic_final_receipt') == receipt_ref
            and plan.get('authentic_final_checkpoint') == checkpoint_ref, 'OBSERVED_CONTINUATION_002_OWN_FINAL648_REFS')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    parent_plan = _native_v3_development_read(parent_ref['path'], parent_ref['sha256'])
    original = _native_v3_development_read(original_ref['path'], original_ref['sha256'])
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
            and receipt['logical_cursor'] == receipt['optimizer_updates'] == 648 and receipt.get('producer_lane') == 'continuation'
            and receipt.get('original_plan') == receipt.get('execution_plan') == parent_ref and receipt.get('checkpoint') == checkpoint_ref
            and receipt.get('trajectory_sha256') == parent_plan.get('metadata', {}).get('trajectory', {}).get('contract_sha256')
            and plan.get('metadata', {}).get('parent_plan') == parent_ref and plan.get('metadata', {}).get('original_plan') == original_ref
            and plan.get('metadata', {}).get('receipt') == receipt and parent_plan.get('producer_plan') == original_ref
            and plan.get('recipe') == parent_plan.get('recipe') == original.get('recipe')
            and plan.get('model_contract') == parent_plan.get('model_contract') == original.get('model_contract')
            and plan.get('physical_input_identity') == parent_plan.get('physical_input_identity')
            and 'backbone_gradient_policy' in plan and plan['backbone_gradient_policy'] is None,
            'OBSERVED_CONTINUATION_002_AUTHENTIC_648_TRAJECTORY_FUNCTION')
    require(type(plan.get('starting_cursor')) is int and plan['starting_cursor'] == 648
            and type(plan.get('ending_cursor')) is int and plan['ending_cursor'] == 864
            and plan.get('checkpoint_cursors') == [649, 864] and all(type(v) is int for v in plan['checkpoint_cursors'])
            and plan.get('observer_enabled') is True and plan.get('phase_alias') == design.get('phase_alias'),
            'OBSERVED_CONTINUATION_002_LOCKED_ENDPOINT_ALIAS')
    source = parent_plan['schedule']; old = original['schedule']; schedule = plan.get('schedule')
    expected = dict(source); expected.pop('contract_sha256')
    expected.update(schema_version='gx1_native_v3_observed_train_continuation_002_schedule_v1', logical_batches=864,
        optimizer_updates=864, passes=4, skipped_batches=0, original_prefix_schedule_sha256=source['contract_sha256'],
        original_take_indices_appended=list(range(216, 432)), order_mode='repeat_locked_original_second_pass_once')
    for key in ('cohort_takes', 'logical_step_rows', 'cohort_take_state_sha256_by_logical_batch', 'update_flags'):
        expected[key] = source[key] + old[key][216:432]
    for key in ('raw_permutation_state_sha256_by_pass', 'actual_sorted_partition_stream_state_sha256_by_pass'):
        expected[key] = source[key] + [old[key][1]]
    require(type(schedule) is dict and set(schedule) == set(expected) | {'contract_sha256'}
            and all(schedule.get(k) == v for k, v in expected.items())
            and type(schedule.get('contract_sha256')) is str and re.fullmatch('[0-9a-f]{64}', schedule['contract_sha256']) is not None
            and all(type(schedule.get(k)) is int for k in ('logical_batches', 'optimizer_updates', 'passes', 'skipped_batches'))
            and all(type(v) is int for v in schedule['logical_step_rows'] + schedule['original_take_indices_appended'])
            and all(type(v) is bool for v in schedule['update_flags'])
            and all(type(take) is list and all(type(v) is int for v in take) for take in schedule['cohort_takes'])
            and plan.get('metadata', {}).get('trajectory', {}).get('schedule') == schedule
            and plan['metadata']['trajectory'].get('original_prefix_trajectory_sha256') == parent_plan['metadata']['trajectory']['contract_sha256'],
            'OBSERVED_CONTINUATION_002_EXACT_864_SCHEDULE')
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == parent_plan['limits'] == design.get('limits'), 'OBSERVED_CONTINUATION_002_EXACT_297_216_BUDGET')
    require(type(plan.get('inputs')) is dict and all(plan['inputs'].get(k) == v for k, v in parent_plan['inputs'].items()),
            'OBSERVED_CONTINUATION_002_ALL_OLD_INPUT_ROLES_PRESERVED')
    owners = plan.get('source_owners'); new = {'gx1/audit/native_future_state_observed_train_continuation_002_v1.py',
        'tests/test_native_future_state_observed_train_continuation_002_v1.py', 'tests/test_native_observed_train_continuation_002_guard_v1.py'}
    require(type(owners) is dict and set(parent_plan['source_owners']) | new <= set(owners), 'OBSERVED_CONTINUATION_002_SOURCE_INVENTORY')
    guards = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh'}
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'OBSERVED_CONTINUATION_002_SOURCE_SHA')
        if owner not in new | guards:
            previous = subprocess.check_output(['git', 'show', _V3_OBSERVED_TRAIN_CONTINUATION_002_PARENT + ':' + owner], cwd=repo)
            require(hashlib.sha256(previous).hexdigest() == digest, 'OBSERVED_CONTINUATION_002_OLD_NON_GUARD_SOURCE_UNCHANGED')
    bridge = plan.get('guard_source_bridge', {}); hashes = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_observed_train_continuation_002_guard_source_bridge(hashes, producer_commit=bridge.get('producer_commit')),
            'OBSERVED_CONTINUATION_002_STRICT_ADDITIVE_GUARD_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is (not preflight and k in flags[:2]) for k in flags), 'OBSERVED_CONTINUATION_002_EXACT_FLAGS')
    for name, prior in policy.items():
        if name.startswith('native_') and name != _V3_OBSERVED_TRAIN_CONTINUATION_002_STAGE and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'OBSERVED_CONTINUATION_002_OLD_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {})); require(type(grouped) is dict, 'OBSERVED_CONTINUATION_002_TYPED_OLD_LANES')
            for value in list(grouped.values()) + ([prior['aggregation_completion']] if 'aggregation_completion' in prior else []):
                require(type(value) is dict and type(value.get('remaining_invocations')) is int and value['remaining_invocations'] == 0
                        and all(value.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'OBSERVED_CONTINUATION_002_OLD_NATIVE_ROLE_GATES_CLOSED')
    previous = policy.get(_V3_OBSERVED_TRAIN_CONTINUATION_STAGE, {})
    require(previous.get('status') == 'CLOSED_CONSUMED_COMPLETE' and previous.get('plan') == parent_ref,
            'OBSERVED_CONTINUATION_002_001_CONSUMED_COMPLETE')
    backup_ref = previous.get('final_backup')
    require(type(backup_ref) is dict and set(backup_ref) == {'path', 'sha256'}, 'OBSERVED_CONTINUATION_002_BACKUP_BINDING')
    backup = _native_v3_development_read(backup_ref['path'], backup_ref['sha256'])
    require(all(backup.get(k) is True for k in ('F_FULLFSYNC', 'separate_mac_disk', 'independent_member_readback'))
            and backup.get('manifest', {}).get('sha256') == backup.get('manifest_sha256'), 'OBSERVED_CONTINUATION_002_VERIFIED_FINAL648_BACKUP')
    manifest_ref = backup['manifest']; manifest = _native_v3_development_read(manifest_ref['path'], manifest_ref['sha256'])
    members = {(v['path'], v['sha256']) for v in manifest['files']}
    require(all((v['path'], v['sha256']) in members for v in (receipt_ref, checkpoint_ref)),
            'OBSERVED_CONTINUATION_002_FINAL648_BACKUP_COVERAGE')
    parent = policy.get(_V3_OBSERVED_TRAIN_CONTINUATION_002_STAGE, {})
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_OBSERVED_TRAIN_CONTINUATION_002',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': not preflight,
            'test_authorized': False, 'spending_authorized': False}
    require(parent.get('design') == design_ref and parent.get('source_preparation_authorized') is True
            and type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent.get(k) == v for k, v in gate.items()),
            'OBSERVED_CONTINUATION_002_EXACT_ONE_USE_GATE')
    if not preflight:
        snapshot = evidence / 'V3_OBSERVED_TRAIN_CONTINUATION_ADMITTED_POLICY_20261128_002.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'OBSERVED_CONTINUATION_002_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight, 'execution': plan['execution']}

def _native_v3_observed_train_continuation_002_environment(plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_OBSERVED_CONTINUATION_002_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'OBSERVED_CONTINUATION_002_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'OBSERVED_CONTINUATION_002_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_observed_train_continuation_002_execution(*, plan_sha256):
    bound = _native_v3_observed_train_continuation_002_bound_plan(plan_sha256)
    proof = _native_v3_observed_train_continuation_002_environment(plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_observed_train_continuation_002', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 OBSERVED TRAIN CONTINUATION 002 GUARDS 20261128 001

# BEGIN GX1 V3 FROZEN FINAL864 MODE GAP GUARDS 20261128 001
_V3_FROZEN_FINAL864_MODE_GAP_PARENT = '6ab45cfd46e0391b4f48d746214f0ab4518e7f9b'
_V3_FROZEN_FINAL864_MODE_GAP_NAME = 'NATIVE_V3_FROZEN_FINAL864_MODE_GAP_20261128_001'
_V3_FROZEN_FINAL864_MODE_GAP_STAGE = 'native_v3_frozen_final864_mode_gap_20261128_001'
_V3_FROZEN_FINAL864_MODE_GAP_PROFILE = 'gx1_native_frozen_final864_mode_gap_trainer20g_v1'
_V3_FROZEN_FINAL864_MODE_GAP_SHELL_ADDITIONS = (('NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002=false\n', 'before', 'NATIVE_V3_FROZEN_FINAL864_MODE_GAP=false\nNATIVE_V3_FROZEN_FINAL864_MODE_GAP_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION 002 ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 FROZEN FINAL864 MODE GAP ROUTE 20261128 001\nmatches_bound_native_v3_frozen_final864_mode_gap() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_frozen_final864_mode_gap_v1 \\\n    && "$4" == --v3-frozen-final864-mode-gap-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_FROZEN_FINAL864_MODE_GAP_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_frozen_final864_mode_gap() {\n  matches_bound_native_v3_frozen_final864_mode_gap "$@" || { echo \'FATAL: exact V3 observed TRAIN continuation CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_FROZEN_FINAL864_MODE_GAP_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_FROZEN_FINAL864_MODE_GAP=true\n  NATIVE_V3_FROZEN_FINAL864_MODE_GAP_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 FROZEN FINAL864 MODE GAP ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 OBSERVED TRAIN CONTINUATION 002 DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 FROZEN FINAL864 MODE GAP DISPATCH 20261128 001\n  local frozen_final864_mode_gap_arg\n  for frozen_final864_mode_gap_arg in "$@"; do\n    case "$frozen_final864_mode_gap_arg" in\n      --v3-frozen-final864-mode-gap-plan-sha256|--v3-frozen-final864-mode-gap-plan-sha256=*) configure_native_v3_frozen_final864_mode_gap "$@"; return ;;\n    esac\n  done\n# END GX1 V3 FROZEN FINAL864 MODE GAP DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002="$NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_002" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_FROZEN_FINAL864_MODE_GAP="$NATIVE_V3_FROZEN_FINAL864_MODE_GAP" \\\n  --setenv=GX1_NATIVE_V3_FROZEN_FINAL864_MODE_GAP_PLAN_SHA256="$NATIVE_V3_FROZEN_FINAL864_MODE_GAP_PLAN_SHA256" \\\n'))


def _native_v3_frozen_final864_mode_gap_without_additions(current):
    current=_native_v3_fixed_continuation_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 FROZEN FINAL864 MODE GAP GUARDS 20261128 001\n'
    end = '# END GX1 V3 FROZEN FINAL864 MODE GAP GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_FROZEN_FINAL864_MODE_GAP_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_frozen_final864_mode_gap_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_FROZEN_FINAL864_MODE_GAP_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_FROZEN_FINAL864_MODE_GAP_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_FROZEN_FINAL864_MODE_GAP_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def native_v3_frozen_final864_mode_gap_guard_source_bridge(producer_hashes, *, producer_commit=_V3_FROZEN_FINAL864_MODE_GAP_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_FROZEN_FINAL864_MODE_GAP_PARENT, 'FROZEN_FINAL864_MODE_GAP_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'FROZEN_FINAL864_MODE_GAP_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_frozen_final864_mode_gap_without_additions(current) == before, 'FROZEN_FINAL864_MODE_GAP_OLD_GUARDS_BYTE_EXACT')
    immutable = ('gx1/audit/native_provider_hlc_learning_v1.py',
        'gx1/audit/native_future_state_observed_train_continuation_v1.py',
        'gx1/audit/native_future_state_observed_train_continuation_002_v1.py',
        'gx1/audit/native_future_state_step_observer_qualify_v1.py', 'gx1/audit/native_future_state_step_observer_v1.py',
        'gx1/audit/native_future_state_training_v1.py', 'gx1/audit/qualify_native_m5_full_gc_direction_v1.py',
        'gx1/contracts/market_state_ta_integrated_model_v1.py', 'gx1/contracts/market_state_ta_integrated_objective_v1.py')
    proof = {}
    for name in immutable:
        old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo); path = repo / name
        require(path.is_file() and not path.is_symlink() and path.resolve() == path and path.read_bytes() == old,
                'FROZEN_FINAL864_MODE_GAP_IMMUTABLE_NN_OR_LOOP_OWNER')
        proof[name] = hashlib.sha256(old).hexdigest()
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'old_NN_and_mode_gap_loop_byte_unchanged': proof,
            'new_864_diagnostic_controlflow_requires_scoped_review': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_frozen_final864_mode_gap_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'FROZEN_FINAL864_PLAN_SHA')
    args = ['--v3-frozen-final864-mode-gap-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_frozen_final864_mode_gap_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'FROZEN_FINAL864_EXACT_ARGV')
    path = repo / 'configs/research' / (_V3_FROZEN_FINAL864_MODE_GAP_NAME + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / _V3_FROZEN_FINAL864_MODE_GAP_NAME
    require(plan.get('schema_version') == 'gx1_native_v3_frozen_final864_mode_gap_plan_v1'
            and plan.get('stage') == _V3_FROZEN_FINAL864_MODE_GAP_STAGE and plan.get('output_root') == str(output), 'FROZEN_FINAL864_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'FROZEN_FINAL864_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'FROZEN_FINAL864_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_FROZEN_FINAL864_MODE_GAP_PROFILE, 'FROZEN_FINAL864_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_FROZEN_FINAL864_MODE_GAP_DESIGN_20261128_001.json'),
                  'sha256': '3b49a1de3bb2bc257e157d9fd8de137b57121d94fe30b76c75edac0b7519c097'}
    parent_ref = {'path': str(repo / 'configs/research' / (_V3_OBSERVED_TRAIN_CONTINUATION_002_NAME + '.json')),
                  'sha256': 'be53cb01fce7c80f8ba120c88de2f36d299112f20a573e85b85cda82d8db6875'}
    original_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
                    'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    final_root = Path('/home/andre2/GX1_RUNS') / _V3_OBSERVED_TRAIN_CONTINUATION_002_NAME
    receipt_ref = {'path': str(final_root / 'FINAL864.json'), 'sha256': '06b48e4fa08306f1979d201c334573adaf80f9f6d9f4b05dfd220c15f69a605d'}
    checkpoint_ref = {'path': str(final_root / 'FINAL864.pt'), 'sha256': '26bbcc969348592b5cdea4ee85fe5629d9ed6250bd1aa9415e570fdc46250368'}
    require(plan.get('design') == design_ref and plan.get('producer_plan') == parent_ref
            and plan.get('original_producer_plan') == original_ref and plan.get('authentic_final_receipt') == receipt_ref
            and plan.get('authentic_final_checkpoint') == checkpoint_ref, 'FROZEN_FINAL864_OWN864_BOUND_REFS')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    parent_plan = _native_v3_development_read(parent_ref['path'], parent_ref['sha256'])
    original = _native_v3_development_read(original_ref['path'], original_ref['sha256'])
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
            and receipt['logical_cursor'] == receipt['optimizer_updates'] == 864 and receipt.get('producer_lane') == 'continuation'
            and receipt.get('original_plan') == receipt.get('execution_plan') == parent_ref and receipt.get('checkpoint') == checkpoint_ref
            and receipt.get('trajectory_sha256') == parent_plan.get('metadata', {}).get('trajectory', {}).get('contract_sha256')
            and plan.get('metadata', {}).get('parent_plan') == parent_ref and plan.get('metadata', {}).get('original_plan') == original_ref
            and plan.get('metadata', {}).get('receipt') == receipt
            and plan.get('metadata', {}).get('trajectory') == parent_plan.get('metadata', {}).get('trajectory')
            and parent_plan.get('original_producer_plan') == original_ref
            and plan.get('recipe') == parent_plan.get('recipe') == original.get('recipe')
            and plan.get('model_contract') == parent_plan.get('model_contract') == original.get('model_contract')
            and plan.get('physical_input_identity') == parent_plan.get('physical_input_identity')
            and 'backbone_gradient_policy' in plan and plan['backbone_gradient_policy'] is None, 'FROZEN_FINAL864_IMMUTABLE864_FUNCTION')
    require(type(plan.get('actual_global_cursor')) is int and plan['actual_global_cursor'] == 864
            and plan.get('numeric_owner_phase') == 'PASS2' and plan.get('passes') == design.get('passes')
            and all(type(v.get(k)) is bool for v in plan['passes'] for k in ('training', 'equal_tf')), 'FROZEN_FINAL864_EXACT_FIVE_PASSES')
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == design.get('limits'), 'FROZEN_FINAL864_405_FORWARD_ZERO_UPDATE_BUDGET')
    inputs = plan.get('inputs'); require(type(inputs) is dict and all(inputs.get(k) == v for k, v in parent_plan['inputs'].items()),
            'FROZEN_FINAL864_ALL_OLD_INPUT_ROLES_PRESERVED')
    for key in ('saved_eval_logits', 'saved_eval_numeric_owner_score', 'saved_eval_score_wrapper'):
        require(inputs.get('frozen_final864_mode_gap_' + key) == design.get(key), 'FROZEN_FINAL864_SAVED_EVAL_ROLE_BINDINGS')
    owners = plan.get('source_owners'); new = {'gx1/audit/native_future_state_frozen_final864_mode_gap_v1.py',
        'tests/test_native_future_state_frozen_final864_mode_gap_v1.py', 'tests/test_native_frozen_final864_mode_gap_guard_v1.py'}
    require(type(owners) is dict and set(parent_plan['source_owners']) | new <= set(owners), 'FROZEN_FINAL864_SOURCE_INVENTORY')
    guards = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh'}
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'FROZEN_FINAL864_SOURCE_SHA')
        if owner not in new | guards:
            previous = subprocess.check_output(['git', 'show', _V3_FROZEN_FINAL864_MODE_GAP_PARENT + ':' + owner], cwd=repo)
            require(hashlib.sha256(previous).hexdigest() == digest, 'FROZEN_FINAL864_OLD_NON_GUARD_SOURCE_UNCHANGED')
    bridge = plan.get('guard_source_bridge', {}); hashes = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_frozen_final864_mode_gap_guard_source_bridge(hashes, producer_commit=bridge.get('producer_commit')),
            'FROZEN_FINAL864_STRICT_ADDITIVE_GUARD_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is False for k in flags), 'FROZEN_FINAL864_ALL_SIX_GLOBAL_FLAGS_FALSE')
    for name, prior in policy.items():
        if name.startswith('native_') and name != _V3_FROZEN_FINAL864_MODE_GAP_STAGE and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'FROZEN_FINAL864_OLD_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {})); require(type(grouped) is dict, 'FROZEN_FINAL864_TYPED_OLD_LANES')
            for value in list(grouped.values()) + ([prior['aggregation_completion']] if 'aggregation_completion' in prior else []):
                require(type(value) is dict and type(value.get('remaining_invocations')) is int and value['remaining_invocations'] == 0
                        and all(value.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'FROZEN_FINAL864_OLD_NATIVE_ROLE_GATES_CLOSED')
    previous = policy.get(_V3_OBSERVED_TRAIN_CONTINUATION_002_STAGE, {})
    require(previous.get('status') == 'CLOSED_CONSUMED_COMPLETE' and previous.get('plan') == parent_ref, 'FROZEN_FINAL864_002_CONSUMED_COMPLETE')
    backup_ref = previous.get('final_backup')
    require(type(backup_ref) is dict and set(backup_ref) == {'path', 'sha256'}, 'FROZEN_FINAL864_BACKUP_BINDING')
    backup = _native_v3_development_read(backup_ref['path'], backup_ref['sha256'])
    require(all(backup.get(k) is True for k in ('F_FULLFSYNC', 'separate_mac_disk', 'independent_member_readback'))
            and backup.get('manifest', {}).get('sha256') == backup.get('manifest_sha256'), 'FROZEN_FINAL864_VERIFIED_FINAL864_BACKUP')
    manifest_ref = backup['manifest']; manifest = _native_v3_development_read(manifest_ref['path'], manifest_ref['sha256'])
    members = {(v['path'], v['sha256']) for v in manifest['files']}
    require(all((v['path'], v['sha256']) in members for v in (receipt_ref, checkpoint_ref)), 'FROZEN_FINAL864_BACKUP_COVERAGE')
    parent = policy.get(_V3_FROZEN_FINAL864_MODE_GAP_STAGE, {})
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_FROZEN_FINAL864_MODE_GAP',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': False,
            'test_authorized': False, 'spending_authorized': False}
    require(parent.get('design') == design_ref and parent.get('source_preparation_authorized') is True
            and type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent.get(k) == v for k, v in gate.items()), 'FROZEN_FINAL864_EXACT_EXECUTION_ONLY_GATE')
    if not preflight:
        snapshot = evidence / 'V3_FROZEN_FINAL864_MODE_GAP_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'FROZEN_FINAL864_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight, 'execution': plan['execution']}

def _native_v3_frozen_final864_mode_gap_environment(plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_FROZEN_FINAL864_MODE_GAP'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_FROZEN_FINAL864_MODE_GAP_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'FROZEN_FINAL864_MODE_GAP_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'FROZEN_FINAL864_MODE_GAP_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_frozen_final864_mode_gap_execution(*, plan_sha256):
    bound = _native_v3_frozen_final864_mode_gap_bound_plan(plan_sha256)
    proof = _native_v3_frozen_final864_mode_gap_environment(plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_frozen_final864_mode_gap', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 FROZEN FINAL864 MODE GAP GUARDS 20261128 001

# BEGIN GX1 V3 FIXED CONTINUATION GUARDS 20261128 001
_V3_FIXED_CONTINUATION_PARENT = '180ef9e01f2e6ed73420928bda52b8222fff2f49'
_V3_FIXED_CONTINUATION_PROFILE = 'gx1_native_fixed_continuation_trainer20g_v1'
_V3_FIXED_CONTINUATION_SHELL_ADDITIONS = (('NATIVE_V3_FROZEN_FINAL864_MODE_GAP=false\n', 'before', 'NATIVE_V3_FIXED_CONTINUATION=false\nNATIVE_V3_FIXED_CONTINUATION_PLAN_SHA256=\nNATIVE_V3_FIXED_CONTINUATION_RUN_ID=\n'), ('# BEGIN GX1 V3 FROZEN FINAL864 MODE GAP ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 FIXED CONTINUATION ROUTE 20261128 001\nmatches_bound_native_v3_fixed_continuation() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_fixed_continuation_v1 \\\n    && "$4" == --v3-fixed-continuation-run-id \\\n    && "$5" =~ ^NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20[0-9]{6}_[0-9]{3}$ \\\n    && "$6" == --v3-fixed-continuation-plan-sha256 && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/$5.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_v3_fixed_continuation() {\n  matches_bound_native_v3_fixed_continuation "$@" || { echo \'FATAL: exact V3 observed TRAIN continuation CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/$5"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 observed TRAIN continuation output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_FIXED_CONTINUATION=true\n  NATIVE_V3_FIXED_CONTINUATION_PLAN_SHA256="$7"\n  NATIVE_V3_FIXED_CONTINUATION_RUN_ID="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 FIXED CONTINUATION ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 FROZEN FINAL864 MODE GAP DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 FIXED CONTINUATION DISPATCH 20261128 001\n  local fixed_continuation_arg\n  for fixed_continuation_arg in "$@"; do\n    case "$fixed_continuation_arg" in\n      --v3-fixed-continuation-run-id|--v3-fixed-continuation-run-id=*|--v3-fixed-continuation-plan-sha256|--v3-fixed-continuation-plan-sha256=*) configure_native_v3_fixed_continuation "$@"; return ;;\n    esac\n  done\n# END GX1 V3 FIXED CONTINUATION DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_FROZEN_FINAL864_MODE_GAP="$NATIVE_V3_FROZEN_FINAL864_MODE_GAP" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_FIXED_CONTINUATION="$NATIVE_V3_FIXED_CONTINUATION" \\\n  --setenv=GX1_NATIVE_V3_FIXED_CONTINUATION_PLAN_SHA256="$NATIVE_V3_FIXED_CONTINUATION_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_FIXED_CONTINUATION_RUN_ID="$NATIVE_V3_FIXED_CONTINUATION_RUN_ID" \\\n'))


def _native_v3_fixed_continuation_without_additions(current):
    current=_native_v3_frozen_block_attribution_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 FIXED CONTINUATION GUARDS 20261128 001\n'
    end = '# END GX1 V3 FIXED CONTINUATION GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_FIXED_CONTINUATION_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_fixed_continuation_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_FIXED_CONTINUATION_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_FIXED_CONTINUATION_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_FIXED_CONTINUATION_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def _native_v3_fixed_continuation_source_reference():
    repo = Path(__file__).resolve().parents[2]
    binding = {'path': str(repo / 'configs/research' / (_V3_FROZEN_FINAL864_MODE_GAP_NAME + '.json')),
               'sha256': '0739ca250b1629a5dac9400aff0a4ce1ee16626a23e1a6ccd4863e1ebd9cd388'}
    return binding, _native_v3_development_read(binding['path'], binding['sha256'])


def native_v3_fixed_continuation_guard_source_bridge(producer_hashes, *, producer_commit=_V3_FIXED_CONTINUATION_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_FIXED_CONTINUATION_PARENT, 'FIXED_CONTINUATION_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'FIXED_CONTINUATION_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_fixed_continuation_without_additions(current) == before, 'FIXED_CONTINUATION_OLD_GUARDS_BYTE_EXACT')
    source_ref, source = _native_v3_fixed_continuation_source_reference(); owners = source['source_owners']; proof = {}
    require(type(owners) is dict and len(owners) == 92 and set(names) <= set(owners), 'FIXED_CONTINUATION_AUTHENTIC_92_SOURCE_OWNERS')
    for name, digest in owners.items():
        path = repo / name; old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo)
        require(hashlib.sha256(old).hexdigest() == digest and path.is_file() and not path.is_symlink() and path.resolve() == path,
                'FIXED_CONTINUATION_SOURCE_REFERENCE_IDENTITY')
        require(name in names or path.read_bytes() == old, 'FIXED_CONTINUATION_OLD_NON_GUARD_SOURCE_BYTE_UNCHANGED')
        proof[name] = digest
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'source_reference_plan': source_ref,
            'old_92_source_owners_byte_unchanged': proof, 'new_fixed_execution_requires_each_exact_admission': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def native_fixed_continuation_run_paths(run_id):
    from datetime import datetime
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    match = re.fullmatch(r'NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_(20[0-9]{6})_([0-9]{3})', run_id) if type(run_id) is str else None
    require(match is not None and int(match.group(2)) > 0, 'FIXED_CONTINUATION_CANONICAL_RUN_ID')
    date, sequence = match.groups()
    try: datetime.strptime(date, '%Y%m%d')
    except ValueError as error: raise RuntimeError('[GX1_V3_FIXED_CONTINUATION_INVALID_RUN_DATE]') from error
    stage = run_id.lower(); evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    policy = _native_v3_development_read(repo / 'NEXT_RUN_POLICY.json'); parent = policy.get(stage, {})
    design_ref = parent.get('design')
    expected_path = evidence / ('V3_OBSERVED_TRAIN_CONTINUATION_DESIGN_' + date + '_' + sequence + '.json')
    require(type(design_ref) is dict and set(design_ref) == {'path', 'sha256'} and design_ref['path'] == str(expected_path)
            and type(design_ref['sha256']) is str and re.fullmatch('[0-9a-f]{64}', design_ref['sha256']) is not None
            and parent.get('source_preparation_authorized') is True, 'FIXED_CONTINUATION_POLICY_DESIGN_BINDING')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    require(design.get('schema_version') == 'gx1_observed_train_continuation_source_design_v3'
            and design.get('experiment_id') == run_id and design.get('stage') == stage
            and design.get('execution_owner', {}).get('module') == 'gx1.audit.native_future_state_fixed_continuation_v1'
            and design['execution_owner'].get('CLI') == ['--v3-fixed-continuation-run-id', run_id,
                '--v3-fixed-continuation-plan-sha256', 'EXACT_PLAN_SHA256'], 'FIXED_CONTINUATION_EXACT_DECLARED_RUN')
    return {'name': run_id, 'stage': stage, 'plan': repo / 'configs/research' / (run_id + '.json'),
            'root': Path('/home/andre2/GX1_RUNS') / run_id, 'designref': design_ref,
            'snapshot': evidence / ('V3_OBSERVED_TRAIN_CONTINUATION_ADMITTED_POLICY_' + date + '_' + sequence + '.json')}


def _native_v3_fixed_continuation_bound_plan(run_id, plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'FIXED_CONTINUATION_PLAN_SHA')
    ctx = native_fixed_continuation_run_paths(run_id); path = ctx['plan']; output = ctx['root']; stage = ctx['stage']
    args = ['--v3-fixed-continuation-run-id', run_id, '--v3-fixed-continuation-plan-sha256', plan_sha256]
    preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_fixed_continuation_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'FIXED_CONTINUATION_EXACT_ARGV')
    plan = _native_v3_development_read(path, plan_sha256); design_ref = ctx['designref']
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256']); scope = design.get('scope', {})
    require(plan.get('schema_version') == 'gx1_native_v3_fixed_continuation_plan_v1' and plan.get('run_id') == run_id
            and plan.get('stage') == stage and plan.get('output_root') == str(output) and plan.get('design') == design_ref,
            'FIXED_CONTINUATION_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'FIXED_CONTINUATION_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'FIXED_CONTINUATION_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_FIXED_CONTINUATION_PROFILE, 'FIXED_CONTINUATION_EXACT_EXECUTION')
    start, stop = scope.get('starting_global_cursor'), scope.get('locked_final_global_cursor')
    require(type(start) is int and start >= 864 and start % 216 == 0 and type(stop) is int and stop == start + 216,
            'FIXED_CONTINUATION_ONE_FIXED_216_PASS')
    fixed = {'new_optimizer_updates': 216, 'training_forwards': 216, 'fixed_terminal_EVAL_forwards': 81,
        'total_model_forwards': 297, 'observer_records': 216, 'selected_TRAIN_rows': 20727, 'source_day_buckets': 1377,
        'batch_rows': 96, 'evaluation_batch_rows': 256, 'extra_observer_forwards_or_backwards': 0,
        'new_autograd_diagnostics': 0, 'new_prior_or_normalization_fits': 0, 'genuine_families': 8}
    require(all(type(scope.get(k)) is int and scope[k] == v for k, v in fixed.items())
            and scope.get('timeframes') == ['M5', 'M15', 'H1', 'H4', 'D1'] and scope.get('years') == [2021, 2022, 2023, 2024, 2025]
            and scope.get('D1_macro_preserved') is True and scope.get('TEST') == 'SEALED'
            and 'backbone_gradient_policy' in scope and scope['backbone_gradient_policy'] is None, 'FIXED_CONTINUATION_IMMUTABLE_FIXED_COHORT_SCOPE')
    parent_ref = design.get('producer_plan'); original_ref = design.get('original_producer_plan')
    original_expected = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
                         'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    require(type(parent_ref) is dict and set(parent_ref) == {'path', 'sha256'} and original_ref == original_expected,
            'FIXED_CONTINUATION_AUTHENTIC_PARENT_ORIGINAL_REFS')
    parent_name = Path(parent_ref['path']).stem
    require(re.fullmatch(r'NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20[0-9]{6}_[0-9]{3}', parent_name) is not None
            and parent_name != run_id and parent_ref['path'] == str(repo / 'configs/research' / (parent_name + '.json')),
            'FIXED_CONTINUATION_CANONICAL_LEARNED_PARENT')
    receipt_ref = design.get('authentic_start_FINAL' + str(start) + '_receipt')
    checkpoint_ref = design.get('authentic_start_FINAL' + str(start) + '_checkpoint')
    parent_root = Path('/home/andre2/GX1_RUNS') / parent_name
    require(type(receipt_ref) is dict and set(receipt_ref) == {'path', 'sha256'}
            and receipt_ref['path'] == str(parent_root / ('FINAL' + str(start) + '.json'))
            and type(checkpoint_ref) is dict and set(checkpoint_ref) == {'path', 'sha256'}
            and checkpoint_ref['path'] == str(parent_root / ('FINAL' + str(start) + '.pt'))
            and plan.get('producer_plan') == parent_ref and plan.get('original_producer_plan') == original_ref
            and plan.get('authentic_final_receipt') == receipt_ref and plan.get('authentic_final_checkpoint') == checkpoint_ref,
            'FIXED_CONTINUATION_OWN_GENUINE_PARENT_CHECKPOINT')
    parent_plan = _native_v3_development_read(parent_ref['path'], parent_ref['sha256'])
    original = _native_v3_development_read(original_ref['path'], original_ref['sha256'])
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
            and receipt['logical_cursor'] == receipt['optimizer_updates'] == parent_plan.get('ending_cursor') == start
            and receipt.get('producer_lane') == 'continuation' and receipt.get('original_plan') == receipt.get('execution_plan') == parent_ref
            and receipt.get('checkpoint') == checkpoint_ref and receipt.get('trajectory_sha256') == parent_plan['metadata']['trajectory']['contract_sha256']
            and plan.get('metadata', {}).get('parent_plan') == parent_ref and plan.get('metadata', {}).get('original_plan') == original_ref
            and plan.get('metadata', {}).get('receipt') == receipt and plan.get('recipe') == parent_plan.get('recipe') == original.get('recipe')
            and plan.get('model_contract') == parent_plan.get('model_contract') == original.get('model_contract')
            and plan.get('physical_input_identity') == parent_plan.get('physical_input_identity')
            and 'backbone_gradient_policy' in plan and plan['backbone_gradient_policy'] is None, 'FIXED_CONTINUATION_AUTHENTIC_START_FUNCTION')
    require(type(plan.get('starting_cursor')) is int and plan['starting_cursor'] == start
            and type(plan.get('ending_cursor')) is int and plan['ending_cursor'] == stop
            and plan.get('checkpoint_cursors') == design.get('checkpoint_cursors') == [start + 1, stop]
            and all(type(v) is int for v in plan['checkpoint_cursors']) and plan.get('observer_enabled') is True
            and plan.get('phase_alias') == design.get('phase_alias')
            and design['phase_alias'].get('actual_before') == 'BASELINE' + str(start)
            and design['phase_alias'].get('actual_candidate') == 'FINAL' + str(stop)
            and design['phase_alias'].get('numeric_owner_phase') == 'PASS2', 'FIXED_CONTINUATION_LOCKED_ENDPOINT_ALIAS')
    source = parent_plan['schedule']; old = original['schedule']; schedule = plan.get('schedule')
    expected = dict(source); expected.pop('contract_sha256')
    expected.update(schema_version='gx1_native_v3_fixed_continuation_schedule_v1', logical_batches=stop,
        optimizer_updates=stop, passes=source['passes'] + 1, skipped_batches=0, original_prefix_schedule_sha256=source['contract_sha256'],
        original_take_indices_appended=list(range(216, 432)), order_mode='repeat_locked_original_second_pass_once')
    for key in ('cohort_takes', 'logical_step_rows', 'cohort_take_state_sha256_by_logical_batch', 'update_flags'):
        expected[key] = source[key] + old[key][216:432]
    for key in ('raw_permutation_state_sha256_by_pass', 'actual_sorted_partition_stream_state_sha256_by_pass'):
        expected[key] = source[key] + [old[key][1]]
    require(type(schedule) is dict and set(schedule) == set(expected) | {'contract_sha256'} and all(schedule.get(k) == v for k, v in expected.items())
            and type(schedule.get('contract_sha256')) is str and re.fullmatch('[0-9a-f]{64}', schedule['contract_sha256']) is not None
            and all(type(schedule.get(k)) is int for k in ('logical_batches', 'optimizer_updates', 'passes', 'skipped_batches'))
            and all(type(v) is int for v in schedule['logical_step_rows'] + schedule['original_take_indices_appended'])
            and all(type(v) is bool for v in schedule['update_flags'])
            and all(type(take) is list and all(type(v) is int for v in take) for take in schedule['cohort_takes'])
            and plan.get('metadata', {}).get('trajectory', {}).get('schedule') == schedule
            and plan['metadata']['trajectory'].get('original_prefix_trajectory_sha256') == parent_plan['metadata']['trajectory']['contract_sha256'],
            'FIXED_CONTINUATION_EXACT_PARENT_PREFIX_AND_216_TAIL')
    limits = dict.fromkeys(original['limits'], 0)
    limits.update(model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1,
        target_archive_loads=1, checkpoint_loads=1, model_restores=1, model_forwards=297, backbone_forwards=297,
        readout_forwards=297, backward_calls=216, optimizer_steps=216, observer_records=216,
        checkpoint_writes=2, checkpoint_readbacks=2, checkpoint_prepublication_loads=2,
        checkpoint_receipt_writes=2, logit_archive_writes=1, logit_archive_readbacks=1)
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == design.get('limits') == limits, 'FIXED_CONTINUATION_EXACT_297_216_BUDGET')
    prefix = 'fixed_continuation_' + '_'.join(run_id.rsplit('_', 2)[1:]) + '_'
    require(plan.get('input_prefix') == prefix and type(plan.get('inputs')) is dict
            and all(plan['inputs'].get(k) == v for k, v in parent_plan['inputs'].items())
            and all(k in parent_plan['inputs'] or k.startswith(prefix) for k in plan['inputs']),
            'FIXED_CONTINUATION_ALL_OLD_INPUT_ROLES_AND_NEW_PREFIX')
    source_ref, source_plan = _native_v3_fixed_continuation_source_reference()
    require(plan.get('source_reference_plan') == source_ref, 'FIXED_CONTINUATION_QUALIFIED_SOURCE_REFERENCE')
    owners = plan.get('source_owners'); new = {'gx1/audit/native_future_state_fixed_continuation_v1.py',
        'tests/test_native_future_state_fixed_continuation_v1.py', 'tests/test_native_fixed_continuation_guard_v1.py'}
    require(type(owners) is dict and set(source_plan['source_owners']) | new <= set(owners), 'FIXED_CONTINUATION_SOURCE_INVENTORY')
    guards = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh'}
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'FIXED_CONTINUATION_SOURCE_SHA')
        if owner not in new | guards:
            previous = subprocess.check_output(['git', 'show', _V3_FIXED_CONTINUATION_PARENT + ':' + owner], cwd=repo)
            require(hashlib.sha256(previous).hexdigest() == digest, 'FIXED_CONTINUATION_ALL_OLD_NON_GUARD_SOURCE_UNCHANGED')
    bridge = plan.get('guard_source_bridge', {}); hashes = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_fixed_continuation_guard_source_bridge(hashes, producer_commit=bridge.get('producer_commit')),
            'FIXED_CONTINUATION_STRICT_ADDITIVE_SOURCE_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is (not preflight and k in flags[:2]) for k in flags), 'FIXED_CONTINUATION_EXACT_FLAGS')
    for name, prior in policy.items():
        if name.startswith('native_') and name != stage and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'FIXED_CONTINUATION_OLD_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {})); require(type(grouped) is dict, 'FIXED_CONTINUATION_TYPED_OLD_LANES')
            for value in list(grouped.values()) + ([prior['aggregation_completion']] if 'aggregation_completion' in prior else []):
                require(type(value) is dict and type(value.get('remaining_invocations')) is int and value['remaining_invocations'] == 0
                        and all(value.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'FIXED_CONTINUATION_OLD_NATIVE_ROLE_GATES_CLOSED')
    qualified_diagnostic = policy.get(_V3_FROZEN_FINAL864_MODE_GAP_STAGE, {})
    require(qualified_diagnostic.get('status') == 'CLOSED_CONSUMED_COMPLETE' and qualified_diagnostic.get('plan') == source_ref,
            'FIXED_CONTINUATION_FROZEN864_DIAGNOSTIC_CONSUMED_COMPLETE')
    previous = policy.get(parent_name.lower(), {})
    require(previous.get('status') == 'CLOSED_CONSUMED_COMPLETE' and previous.get('plan') == parent_ref, 'FIXED_CONTINUATION_PARENT_CONSUMED_COMPLETE')
    backup_ref = previous.get('final_backup'); require(type(backup_ref) is dict and set(backup_ref) == {'path', 'sha256'}, 'FIXED_CONTINUATION_BACKUP_BINDING')
    backup = _native_v3_development_read(backup_ref['path'], backup_ref['sha256'])
    require(all(backup.get(k) is True for k in ('F_FULLFSYNC', 'separate_mac_disk', 'independent_member_readback'))
            and backup.get('manifest', {}).get('sha256') == backup.get('manifest_sha256'), 'FIXED_CONTINUATION_VERIFIED_PARENT_BACKUP')
    manifest_ref = backup['manifest']; manifest = _native_v3_development_read(manifest_ref['path'], manifest_ref['sha256'])
    members = {(v['path'], v['sha256']) for v in manifest['files']}
    coverage = [parent_ref, design['producer_result'], design['producer_terminal'], design['producer_acceptance'], receipt_ref,
        checkpoint_ref, design['BASELINE' + str(start) + '_score'], design['BASELINE' + str(start) + '_numeric_owner_score'],
        design['BASELINE' + str(start) + '_logits']]
    require(all((v['path'], v['sha256']) in members for v in coverage), 'FIXED_CONTINUATION_PARENT_BACKUP_NINE_REFS')
    parent = policy[stage]
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_FIXED_CONTINUATION',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': not preflight,
            'test_authorized': False, 'spending_authorized': False}
    require(type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent.get(k) == v for k, v in gate.items()), 'FIXED_CONTINUATION_EXACT_ONE_USE_GATE')
    if not preflight:
        require(_native_v3_development_read(ctx['snapshot'], hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'FIXED_CONTINUATION_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight,
            'execution': plan['execution'], 'run_id': run_id, 'stage': stage}

def _native_v3_fixed_continuation_environment(run_id, plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_FIXED_CONTINUATION'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256, prefix + '_RUN_ID': run_id,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_FIXED_CONTINUATION_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'FIXED_CONTINUATION_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'FIXED_CONTINUATION_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()



def require_native_v3_fixed_continuation_execution(*, run_id, plan_sha256):
    bound = _native_v3_fixed_continuation_bound_plan(run_id, plan_sha256)
    proof = _native_v3_fixed_continuation_environment(run_id, plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_fixed_continuation', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 FIXED CONTINUATION GUARDS 20261128 001

# BEGIN GX1 V3 FROZEN BLOCK ATTRIBUTION GUARDS 20261128 001
_V3_FROZEN_BLOCK_ATTRIBUTION_PARENT = '0c06e9b8a4c2e7becff1989a43d754962933d268'
_V3_FROZEN_BLOCK_ATTRIBUTION_NAME = 'NATIVE_V3_FROZEN_864_1080_BLOCK_ATTRIBUTION_20261128_001'
_V3_FROZEN_BLOCK_ATTRIBUTION_STAGE = _V3_FROZEN_BLOCK_ATTRIBUTION_NAME.lower()
_V3_FROZEN_BLOCK_ATTRIBUTION_PROFILE = 'gx1_v3_frozen_block_attribution_trainer20g_v1'
_V3_FROZEN_BLOCK_ATTRIBUTION_SHELL_ADDITIONS = (('NATIVE_V3_FIXED_CONTINUATION=false\n', 'before', 'NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION=false\nNATIVE_V3_FROZEN_BLOCK_ATTRIBUTION_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 FIXED CONTINUATION ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 FROZEN BLOCK ATTRIBUTION ROUTE 20261128 001\nmatches_bound_native_v3_frozen_block_attribution() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_frozen_block_attribution_v1 \\\n    && "$4" == --v3-frozen-block-attribution-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_FROZEN_864_1080_BLOCK_ATTRIBUTION_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_frozen_block_attribution() {\n  matches_bound_native_v3_frozen_block_attribution "$@" || { echo \'FATAL: exact V3 frozen block attribution CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 frozen block attribution requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_FROZEN_864_1080_BLOCK_ATTRIBUTION_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 frozen block attribution output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION=true\n  NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 FROZEN BLOCK ATTRIBUTION ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 FIXED CONTINUATION DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 FROZEN BLOCK ATTRIBUTION DISPATCH 20261128 001\n  local frozen_block_attribution_arg\n  for frozen_block_attribution_arg in "$@"; do\n    case "$frozen_block_attribution_arg" in\n      --v3-frozen-block-attribution-plan-sha256|--v3-frozen-block-attribution-plan-sha256=*) configure_native_v3_frozen_block_attribution "$@"; return ;;\n    esac\n  done\n# END GX1 V3 FROZEN BLOCK ATTRIBUTION DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_FIXED_CONTINUATION="$NATIVE_V3_FIXED_CONTINUATION" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION="$NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION" \\\n  --setenv=GX1_NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION_PLAN_SHA256="$NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION_PLAN_SHA256" \\\n'))


def _native_v3_frozen_block_attribution_without_additions(current):
    current=_native_v3_m5_side_mean_full_tail_without_additions(current)
    current=_native_v3_m5_side_mean_pass2_without_additions(current)
    current=_native_v3_m5_side_mean_fit216_recovery_without_additions(current)
    current=_native_v3_m5_side_mean_fit216_without_additions(current)
    current=_native_v3_m5_side_mean_cold_without_additions(current)
    current=_native_v3_m5_side_mean_initial_without_additions(current)
    current=_native_v3_m5_shared_objective_gradient_without_additions(current)
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 FROZEN BLOCK ATTRIBUTION GUARDS 20261128 001\n'
    end = '# END GX1 V3 FROZEN BLOCK ATTRIBUTION GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_FROZEN_BLOCK_ATTRIBUTION_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_frozen_block_attribution_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_FROZEN_BLOCK_ATTRIBUTION_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_FROZEN_BLOCK_ATTRIBUTION_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_FROZEN_BLOCK_ATTRIBUTION_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def _native_v3_frozen_block_attribution_source_reference():
    repo = Path(__file__).resolve().parents[2]
    binding = {'path': str(repo / 'configs/research/NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_004.json'),
               'sha256': '20ce68f848c0e48a5c81d3e1684ee2ab4dadd7c13c439ef904615c83d5085734'}
    return binding, _native_v3_development_read(binding['path'], binding['sha256'])


def native_v3_frozen_block_attribution_guard_source_bridge(producer_hashes, *, producer_commit=_V3_FROZEN_BLOCK_ATTRIBUTION_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_FROZEN_BLOCK_ATTRIBUTION_PARENT, 'FROZEN_BLOCK_ATTRIBUTION_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'FROZEN_BLOCK_ATTRIBUTION_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_frozen_block_attribution_without_additions(current) == before, 'FROZEN_BLOCK_ATTRIBUTION_OLD_GUARDS_BYTE_EXACT')
    source_ref, source = _native_v3_frozen_block_attribution_source_reference(); owners = source['source_owners']; proof = {}
    require(type(owners) is dict and len(owners) == 95 and set(names) <= set(owners), 'FROZEN_BLOCK_ATTRIBUTION_AUTHENTIC_95_SOURCE_OWNERS')
    for name, digest in owners.items():
        path = repo / name; old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo)
        require(hashlib.sha256(old).hexdigest() == digest and path.is_file() and not path.is_symlink() and path.resolve() == path,
                'FROZEN_BLOCK_ATTRIBUTION_SOURCE_REFERENCE_IDENTITY')
        require(name in names or path.read_bytes() == old, 'FROZEN_BLOCK_ATTRIBUTION_OLD_NON_GUARD_SOURCE_BYTE_UNCHANGED')
        proof[name] = digest
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'source_reference_plan': source_ref,
            'old_95_source_owners_byte_unchanged': proof, 'new_frozen_diagnostic_requires_each_exact_admission': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_frozen_block_attribution_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'FROZEN_BLOCK_ATTRIBUTION_PLAN_SHA')
    args = ['--v3-frozen-block-attribution-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_frozen_block_attribution_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'FROZEN_BLOCK_ATTRIBUTION_EXACT_ARGV')
    path = repo / 'configs/research' / (_V3_FROZEN_BLOCK_ATTRIBUTION_NAME + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / _V3_FROZEN_BLOCK_ATTRIBUTION_NAME
    require(plan.get('schema_version') == 'gx1_native_v3_frozen_block_attribution_plan_v1'
            and plan.get('stage') == _V3_FROZEN_BLOCK_ATTRIBUTION_STAGE and plan.get('output_root') == str(output), 'FROZEN_BLOCK_ATTRIBUTION_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'FROZEN_BLOCK_ATTRIBUTION_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'FROZEN_BLOCK_ATTRIBUTION_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_FROZEN_BLOCK_ATTRIBUTION_PROFILE, 'FROZEN_BLOCK_ATTRIBUTION_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_FROZEN_864_1080_BLOCK_ATTRIBUTION_DESIGN_20261128_001.json'),
                  'sha256': '9578cee76b7d0676529bf78a48f90c9d8a6f68bd5e13a914ce9c08c47578d2dd'}
    require(plan.get('design') == design_ref, 'FROZEN_BLOCK_ATTRIBUTION_EXACT_DESIGN')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256'])
    scope = design.get('scope', {})
    numbers = {'rows': 20727, 'source_day_buckets': 1377, 'batch_rows': 256, 'passes': 4, 'forwards_per_pass': 81,
        'total_model_forwards': 324, 'optimizer_steps': 0, 'backward_calls': 0, 'autograd_calls': 0,
        'checkpoint_writes': 0, 'new_input_builds': 0, 'new_prior_or_normalization_fits': 0, 'genuine_families': 8}
    require(design.get('schema_version') == 'gx1_native_frozen_block_attribution_source_design_v1'
            and design.get('experiment_id') == _V3_FROZEN_BLOCK_ATTRIBUTION_NAME and design.get('stage') == _V3_FROZEN_BLOCK_ATTRIBUTION_STAGE
            and all(type(scope.get(k)) is int and scope[k] == v for k, v in numbers.items())
            and scope.get('timeframes') == ['M5', 'M15', 'H1', 'H4', 'D1'] and scope.get('years') == [2021, 2022, 2023, 2024, 2025]
            and all(scope.get(k) is True for k in ('EVAL_only', 'no_grad', 'D1_macro_preserved'))
            and scope.get('TEST') == 'SEALED' and 'backbone_gradient_policy' in scope and scope['backbone_gradient_policy'] is None
            and plan.get('scope') == scope and all(type(plan.get('scope', {}).get(k)) is int for k in numbers)
            and all(plan.get('scope', {}).get(k) is True for k in ('EVAL_only', 'no_grad', 'D1_macro_preserved')),
            'FROZEN_BLOCK_ATTRIBUTION_EXACT_FROZEN_SCOPE')
    arms = [{'name': 'SELF864', 'backbone_cursor': 864, 'readout_cursor': 864},
        {'name': 'SELF1080', 'backbone_cursor': 1080, 'readout_cursor': 1080},
        {'name': 'BACKBONE864_READOUT1080', 'backbone_cursor': 864, 'readout_cursor': 1080},
        {'name': 'BACKBONE1080_READOUT864', 'backbone_cursor': 1080, 'readout_cursor': 864}]
    require(plan.get('arms') == design.get('arms_in_fixed_order') == arms
            and all(type(arm.get(k)) is int for arm in plan['arms'] for k in ('backbone_cursor', 'readout_cursor'))
            and plan.get('numeric_owner_phase') == 'PASS2', 'FROZEN_BLOCK_ATTRIBUTION_EXACT_FOUR_ARMS')
    source_ref, source = _native_v3_frozen_block_attribution_source_reference()
    original_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
        'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    original = _native_v3_development_read(original_ref['path'], original_ref['sha256'])
    producer_refs = {str(cursor): design['producer' + str(cursor) + '_plan'] for cursor in (864, 1080)}
    receipt_refs = {str(cursor): design['authentic' + str(cursor) + '_receipt'] for cursor in (864, 1080)}
    checkpoint_refs = {str(cursor): design['authentic' + str(cursor) + '_checkpoint'] for cursor in (864, 1080)}
    require(plan.get('source_reference_plan') == design.get('source_reference_plan') == source_ref == producer_refs['1080']
            and producer_refs['864'] == {'path': str(repo / 'configs/research' / (_V3_OBSERVED_TRAIN_CONTINUATION_002_NAME + '.json')),
                'sha256': 'be53cb01fce7c80f8ba120c88de2f36d299112f20a573e85b85cda82d8db6875'}
            and plan.get('producer_plans') == producer_refs and plan.get('authentic_receipts') == receipt_refs
            and plan.get('authentic_checkpoints') == checkpoint_refs and plan.get('original_producer_plan') == original_ref
            and plan.get('metadata', {}).get('original_plan') == original_ref, 'FROZEN_BLOCK_ATTRIBUTION_AUTHENTIC_ENDPOINT_REFS')
    parents = {}
    proof_keys = {'model_state', 'optimizer_parameter_names', 'optimizer_state', 'position', 'rng_state',
        'scheduler_state', 'scores', 'steps', 'training', 'trajectory'}
    require(type(plan.get('metadata', {}).get('endpoints')) is dict and set(plan['metadata']['endpoints']) == {'864', '1080'},
            'FROZEN_BLOCK_ATTRIBUTION_TWO_ENDPOINT_METADATA')
    for cursor in (864, 1080):
        key = str(cursor); parent = _native_v3_development_read(producer_refs[key]['path'], producer_refs[key]['sha256'])
        receipt = _native_v3_development_read(receipt_refs[key]['path'], receipt_refs[key]['sha256']); parents[key] = parent
        endpoint = plan['metadata']['endpoints'][key]
        require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
                and receipt['logical_cursor'] == receipt['optimizer_updates'] == cursor and receipt.get('producer_lane') == 'continuation'
                and receipt.get('original_plan') == receipt.get('execution_plan') == producer_refs[key] and receipt.get('checkpoint') == checkpoint_refs[key]
                and receipt.get('trajectory_sha256') == parent.get('metadata', {}).get('trajectory', {}).get('contract_sha256')
                and type(receipt.get('proof')) is dict and set(receipt['proof']) == proof_keys
                and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) is not None for v in receipt['proof'].values())
                and endpoint.get('parent_plan') == producer_refs[key] and endpoint.get('receipt') == receipt
                and parent.get('original_producer_plan') == original_ref and parent.get('recipe') == original.get('recipe') == plan.get('recipe')
                and parent.get('model_contract') == original.get('model_contract') == plan.get('model_contract')
                and parent.get('physical_input_identity') == plan.get('physical_input_identity')
                and 'backbone_gradient_policy' in plan and plan['backbone_gradient_policy'] is None, 'FROZEN_BLOCK_ATTRIBUTION_OWN_ENDPOINT_FULL10')
    expected_limits = dict.fromkeys(source['limits'], 0)
    expected_limits.update(model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1, target_archive_loads=1,
        checkpoint_loads=2, model_restores=3, model_forwards=324, backbone_forwards=324, readout_forwards=324,
        logit_archive_writes=4, logit_archive_readbacks=4, saved_eval_logit_loads=2,
        authentic_checkpoint_prechecks=2, block_composite_copies=2)
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == expected_limits, 'FROZEN_BLOCK_ATTRIBUTION_324_FORWARD_ZERO_UPDATE_BUDGET')
    inputs = plan.get('inputs'); require(type(inputs) is dict
            and all(inputs.get(k) == v for k, v in source['inputs'].items())
            and all(k in source['inputs'] or k.startswith('frozen_block_attribution_') for k in inputs), 'FROZEN_BLOCK_ATTRIBUTION_OLD_INPUT_ROLES_PRESERVED')
    for key, binding in design.items():
        if type(binding) is dict and set(binding) == {'path', 'sha256'}:
            require(inputs.get('frozen_block_attribution_' + key) == binding, 'FROZEN_BLOCK_ATTRIBUTION_DECLARED_INPUT_REFS')
    owners = plan.get('source_owners'); new = {'gx1/audit/native_future_state_frozen_block_attribution_v1.py',
        'tests/test_native_future_state_frozen_block_attribution_v1.py', 'tests/test_native_frozen_block_attribution_guard_v1.py'}
    require(type(owners) is dict and set(owners) == set(source['source_owners']) | new, 'FROZEN_BLOCK_ATTRIBUTION_EXACT_SOURCE_INVENTORY')
    guards = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh'}
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'FROZEN_BLOCK_ATTRIBUTION_SOURCE_SHA')
        if owner not in new | guards:
            previous = subprocess.check_output(['git', 'show', _V3_FROZEN_BLOCK_ATTRIBUTION_PARENT + ':' + owner], cwd=repo)
            require(hashlib.sha256(previous).hexdigest() == digest, 'FROZEN_BLOCK_ATTRIBUTION_ALL_OLD_NON_GUARD_SOURCE_UNCHANGED')
    bridge = plan.get('guard_source_bridge', {}); hashes = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_frozen_block_attribution_guard_source_bridge(hashes, producer_commit=bridge.get('producer_commit')),
            'FROZEN_BLOCK_ATTRIBUTION_STRICT_ADDITIVE_SOURCE_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is False for k in flags), 'FROZEN_BLOCK_ATTRIBUTION_ALL_SIX_GLOBAL_FLAGS_FALSE')
    for name, prior in policy.items():
        if name.startswith('native_') and name != _V3_FROZEN_BLOCK_ATTRIBUTION_STAGE and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'FROZEN_BLOCK_ATTRIBUTION_OLD_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {})); require(type(grouped) is dict, 'FROZEN_BLOCK_ATTRIBUTION_TYPED_OLD_LANES')
            for value in list(grouped.values()) + ([prior['aggregation_completion']] if 'aggregation_completion' in prior else []):
                require(type(value) is dict and type(value.get('remaining_invocations')) is int and value['remaining_invocations'] == 0
                        and all(value.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'FROZEN_BLOCK_ATTRIBUTION_OLD_NATIVE_ROLE_GATES_CLOSED')
    for cursor in (864, 1080):
        key = str(cursor); previous = policy.get(Path(producer_refs[key]['path']).stem.lower(), {})
        require(previous.get('status') == 'CLOSED_CONSUMED_COMPLETE' and previous.get('plan') == producer_refs[key],
                'FROZEN_BLOCK_ATTRIBUTION_PARENT_CONSUMED_COMPLETE')
        backup_ref = previous.get('final_backup'); require(type(backup_ref) is dict and set(backup_ref) == {'path', 'sha256'}, 'FROZEN_BLOCK_ATTRIBUTION_BACKUP_BINDING')
        backup = _native_v3_development_read(backup_ref['path'], backup_ref['sha256'])
        require(all(backup.get(k) is True for k in ('F_FULLFSYNC', 'separate_mac_disk', 'independent_member_readback'))
                and backup.get('manifest', {}).get('sha256') == backup.get('manifest_sha256'), 'FROZEN_BLOCK_ATTRIBUTION_VERIFIED_PARENT_BACKUP')
        manifest_ref = backup['manifest']; manifest = _native_v3_development_read(manifest_ref['path'], manifest_ref['sha256'])
        members = {(v['path'], v['sha256']) for v in manifest['files']}
        coverage = [producer_refs[key], receipt_refs[key], checkpoint_refs[key]] + [design['producer' + key + '_' + role]
            for role in ('result', 'terminal', 'acceptance')] + [design['authentic' + key + '_' + role]
            for role in ('score', 'numeric_owner_score', 'logits')]
        require(all((v['path'], v['sha256']) in members for v in coverage), 'FROZEN_BLOCK_ATTRIBUTION_PARENT_BACKUP_NINE_REFS')
    parent = policy.get(_V3_FROZEN_BLOCK_ATTRIBUTION_STAGE, {})
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_FROZEN_BLOCK_ATTRIBUTION',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': False,
            'test_authorized': False, 'spending_authorized': False}
    require(parent.get('design') == design_ref and parent.get('source_preparation_authorized') is True
            and type(parent.get('remaining_invocations')) is int
            and all(type(parent.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent.get(k) == v for k, v in gate.items()), 'FROZEN_BLOCK_ATTRIBUTION_EXACT_EXECUTION_ONLY_GATE')
    if not preflight:
        snapshot = evidence / 'V3_FROZEN_864_1080_BLOCK_ATTRIBUTION_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'FROZEN_BLOCK_ATTRIBUTION_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight, 'execution': plan['execution']}


def _native_v3_frozen_block_attribution_environment(plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_FROZEN_BLOCK_ATTRIBUTION_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'FROZEN_BLOCK_ATTRIBUTION_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'FROZEN_BLOCK_ATTRIBUTION_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_frozen_block_attribution_execution(*, plan_sha256):
    bound = _native_v3_frozen_block_attribution_bound_plan(plan_sha256)
    proof = _native_v3_frozen_block_attribution_environment(plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_frozen_block_attribution', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 FROZEN BLOCK ATTRIBUTION GUARDS 20261128 001

# BEGIN GX1 V3 M5 SHARED OBJECTIVE GRADIENT GUARDS 20261128 001
_V3_M5_SHARED_OBJECTIVE_GRADIENT_PARENT = '75bd0315b4185ebe4e7c6d91e152d3dbfcea13a5'
_V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME = 'NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001'
_V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE = _V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME.lower()
_V3_M5_SHARED_OBJECTIVE_GRADIENT_PROFILE = 'gx1_v3_m5_shared_objective_gradient_trainer20g_v1'
_V3_M5_SHARED_OBJECTIVE_GRADIENT_SHELL_ADDITIONS = (('NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION=false\n', 'before', 'NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT=false\nNATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 FROZEN BLOCK ATTRIBUTION ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SHARED OBJECTIVE GRADIENT ROUTE 20261128 001\nmatches_bound_native_v3_m5_shared_objective_gradient() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_shared_objective_gradient_v1 \\\n    && "$4" == --v3-m5-shared-objective-gradient-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_shared_objective_gradient() {\n  matches_bound_native_v3_m5_shared_objective_gradient "$@" || { echo \'FATAL: exact V3 M5 shared objective gradient CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 shared objective gradient requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 shared objective gradient output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT=true\n  NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SHARED OBJECTIVE GRADIENT ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 FROZEN BLOCK ATTRIBUTION DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SHARED OBJECTIVE GRADIENT DISPATCH 20261128 001\n  local m5_shared_objective_gradient_arg\n  for m5_shared_objective_gradient_arg in "$@"; do\n    case "$m5_shared_objective_gradient_arg" in\n      --v3-m5-shared-objective-gradient-plan-sha256|--v3-m5-shared-objective-gradient-plan-sha256=*) configure_native_v3_m5_shared_objective_gradient "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SHARED OBJECTIVE GRADIENT DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION="$NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT="$NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT" \\\n  --setenv=GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256="$NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256" \\\n'))


def _native_v3_m5_shared_objective_gradient_without_additions(current):
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 M5 SHARED OBJECTIVE GRADIENT GUARDS 20261128 001\n'
    end = '# END GX1 V3 M5 SHARED OBJECTIVE GRADIENT GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_M5_SHARED_OBJECTIVE_GRADIENT_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_m5_shared_objective_gradient_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_M5_SHARED_OBJECTIVE_GRADIENT_BRIDGE_HOOK')
    current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_M5_SHARED_OBJECTIVE_GRADIENT_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(anchor) == shell.count(fragment)
                == shell.count(fragment + anchor) == 1, 'EXACT_M5_SHARED_OBJECTIVE_GRADIENT_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def _native_v3_m5_shared_objective_gradient_source_reference():
    repo = Path(__file__).resolve().parents[2]
    binding = {'path': str(repo / 'configs/research' / (_V3_FROZEN_BLOCK_ATTRIBUTION_NAME + '.json')),
               'sha256': '177189f40629861e4555981a77ff42809564e44fba4aab913d6cb4779fe0a8f0'}
    return binding, _native_v3_development_read(binding['path'], binding['sha256'])


def native_v3_m5_shared_objective_gradient_guard_source_bridge(producer_hashes, *, producer_commit=_V3_M5_SHARED_OBJECTIVE_GRADIENT_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_M5_SHARED_OBJECTIVE_GRADIENT_PARENT, 'M5_SHARED_OBJECTIVE_GRADIENT_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'M5_SHARED_OBJECTIVE_GRADIENT_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_m5_shared_objective_gradient_without_additions(current) == before, 'M5_SHARED_OBJECTIVE_GRADIENT_OLD_GUARDS_BYTE_EXACT')
    source_ref, source = _native_v3_m5_shared_objective_gradient_source_reference(); owners = source['source_owners']; proof = {}
    require(type(owners) is dict and len(owners) == 98 and set(names) <= set(owners), 'M5_SHARED_OBJECTIVE_GRADIENT_AUTHENTIC_98_SOURCE_OWNERS')
    for name, digest in owners.items():
        path = repo / name; old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo)
        require(hashlib.sha256(old).hexdigest() == digest and path.is_file() and not path.is_symlink() and path.resolve() == path,
                'M5_SHARED_OBJECTIVE_GRADIENT_SOURCE_REFERENCE_IDENTITY')
        require(name in names or path.read_bytes() == old, 'M5_SHARED_OBJECTIVE_GRADIENT_OLD_NON_GUARD_SOURCE_BYTE_UNCHANGED')
        proof[name] = digest
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
            'old_numeric_resource_environment_function_unchanged': True, 'source_reference_plan': source_ref,
            'old_98_source_owners_byte_unchanged': proof, 'new_frozen_diagnostic_requires_each_exact_admission': True,
            'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_m5_shared_objective_gradient_bound_plan(plan_sha256):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA')
    args = ['--v3-m5-shared-objective-gradient-plan-sha256', plan_sha256]; preflight = sys.argv[-1:] == ['--preflight']
    if preflight: args += ['--preflight']
    require(Path.cwd().resolve() == repo and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_m5_shared_objective_gradient_v1.py'
            and Path(sys.executable).absolute() == repo / '.venv/bin/python' and sys.argv[1:] == args, 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_ARGV')
    path = repo / 'configs/research' / (_V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME + '.json')
    plan = _native_v3_development_read(path, plan_sha256)
    output = Path('/home/andre2/GX1_RUNS') / _V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME
    require(plan.get('schema_version') == 'gx1_native_v3_m5_shared_objective_gradient_plan_v1'
            and plan.get('stage') == _V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE and plan.get('output_root') == str(output), 'M5_SHARED_OBJECTIVE_GRADIENT_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir()
            and not output.parent.is_symlink() and output.parent.resolve() == output.parent, 'M5_SHARED_OBJECTIVE_GRADIENT_FRESH_OUTPUT')
    require(plan.get('source_commit') == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'M5_SHARED_OBJECTIVE_GRADIENT_SOURCE_COMMIT')
    require(plan.get('execution') == _native_v3_development_execution('warm')
            and plan.get('execution_profile') == _V3_M5_SHARED_OBJECTIVE_GRADIENT_PROFILE, 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_EXECUTION')
    evidence = Path('/home/andre2/GX1_RUNS') / 'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref = {'path': str(evidence / 'V3_M5_SHARED_OBJECTIVE_GRADIENT_DESIGN_20261128_001.json'),
                  'sha256': 'd4d22278a9848c770f8f2430cf80daa5de1d63364e31e1d4104b7820a06c040b'}
    require(plan.get('design') == design_ref, 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_DESIGN')
    design = _native_v3_development_read(design_ref['path'], design_ref['sha256']); scope = design.get('scope', {})
    numbers = {'current_cursor': 1080, 'selected_TRAIN_rows': 20727, 'source_day_buckets': 1377,
        'maximum_batch_rows': 96, 'distinct_probe_rows': 288, 'distinct_probe_source_day_buckets': 258,
        'observations': 6, 'native_scaled_tasks_per_forward': 10, 'model_forwards': 6, 'autograd_calls': 60,
        'new_joint_gradient_calls': 0, 'backward_calls': 0, 'optimizer_steps': 0, 'checkpoint_loads': 1,
        'model_restores': 1, 'checkpoint_writes': 0, 'logit_archive_writes': 0, 'prior_fits': 0,
        'normalization_fits': 0, 'genuine_families': 8}
    require(design.get('schema_version') == 'gx1_native_v3_m5_shared_objective_gradient_design_v1'
            and design.get('experiment_id') == _V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME
            and design.get('stage') == _V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE
            and all(type(scope.get(k)) is int and scope[k] == v for k, v in numbers.items())
            and scope.get('timeframes') == ['M5', 'M15', 'H1', 'H4', 'D1'] and scope.get('years') == [2021, 2022, 2023, 2024, 2025]
            and scope.get('D1_macro_preserved') is True and scope.get('TEST') == 'SEALED'
            and 'backbone_gradient_policy' in scope and scope['backbone_gradient_policy'] is None
            and plan.get('scope') == scope and all(type(plan.get('scope', {}).get(k)) is int for k in numbers)
            and plan.get('scope', {}).get('D1_macro_preserved') is True
            and design.get('execution_owner') == {'module': 'gx1.audit.native_future_state_m5_shared_objective_gradient_v1',
                'CLI': ['--v3-m5-shared-objective-gradient-plan-sha256', 'EXACT_PLAN_SHA256']}, 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_SCOPE')
    order = [{'mode': mode, 'original_take_index': index} for mode in ('EVAL_GRAD', 'TRAIN_GRAD') for index in (216, 323, 430)]
    require(plan.get('observation_order') == design.get('observation_order') == order
            and all(type(v.get('original_take_index')) is int for v in plan['observation_order']), 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_MODE_ORDER')
    source_ref, source = _native_v3_m5_shared_objective_gradient_source_reference()
    parent_ref = {'path': str(repo / 'configs/research/NATIVE_V3_OBSERVED_TRAIN_CONTINUATION_20261128_004.json'),
        'sha256': '20ce68f848c0e48a5c81d3e1684ee2ab4dadd7c13c439ef904615c83d5085734'}
    original_ref = {'path': str(repo / 'configs/research' / (_V3_ISSUE_MIX_NAME + '_FIT.json')),
        'sha256': '25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    require(plan.get('source_reference_plan') == design.get('source_reference_plan') == source_ref
            and plan.get('producer_plan') == design.get('producer_plan') == parent_ref
            and plan.get('original_producer_plan') == design.get('original_issue_mix_plan') == original_ref
            and plan.get('authentic_final_receipt') == design.get('authentic1080_receipt')
            and plan.get('authentic_final_checkpoint') == design.get('authentic1080_checkpoint'), 'M5_SHARED_OBJECTIVE_GRADIENT_AUTHENTIC_REFS')
    original = _native_v3_development_read(original_ref['path'], original_ref['sha256'])
    parent = _native_v3_development_read(parent_ref['path'], parent_ref['sha256'])
    receipt_ref = design['authentic1080_receipt']; checkpoint_ref = design['authentic1080_checkpoint']
    receipt = _native_v3_development_read(receipt_ref['path'], receipt_ref['sha256'])
    metadata = plan.get('metadata', {}); proof_keys = {'model_state', 'optimizer_parameter_names', 'optimizer_state',
        'position', 'rng_state', 'scheduler_state', 'scores', 'steps', 'training', 'trajectory'}
    require(type(receipt.get('logical_cursor')) is int and type(receipt.get('optimizer_updates')) is int
            and receipt['logical_cursor'] == receipt['optimizer_updates'] == 1080 and receipt.get('producer_lane') == 'continuation'
            and receipt.get('original_plan') == receipt.get('execution_plan') == parent_ref and receipt.get('checkpoint') == checkpoint_ref
            and receipt.get('trajectory_sha256') == parent.get('metadata', {}).get('trajectory', {}).get('contract_sha256')
            and type(receipt.get('proof')) is dict and set(receipt['proof']) == proof_keys
            and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) is not None for v in receipt['proof'].values())
            and metadata.get('parent_plan') == parent_ref and metadata.get('original_plan') == original_ref and metadata.get('receipt') == receipt
            and parent.get('original_producer_plan') == original_ref and parent.get('recipe') == original.get('recipe') == plan.get('recipe')
            and parent.get('model_contract') == original.get('model_contract') == plan.get('model_contract')
            and parent.get('physical_input_identity') == plan.get('physical_input_identity')
            and 'backbone_gradient_policy' in plan and plan['backbone_gradient_policy'] is None, 'M5_SHARED_OBJECTIVE_GRADIENT_OWN1080_FULL10')
    schedule = original['schedule']; panels = plan.get('panels')
    require(plan.get('original_schedule_sha256') == design.get('original_schedule_sha256') == schedule.get('contract_sha256')
            and panels == design.get('panels') and type(panels) is list and len(panels) == 3, 'M5_SHARED_OBJECTIVE_GRADIENT_ORIGINAL_PANELS')
    for panel, index in zip(panels, (216, 323, 430)):
        take = panel.get('take')
        require(type(panel.get('original_take_index')) is int and panel['original_take_index'] == index
                and type(panel.get('offset')) is int and panel['offset'] == index - 216
                and type(panel.get('rows')) is int and panel['rows'] == 96 and type(take) is list and len(take) == 96
                and all(type(v) is int and 0 <= v < 20727 for v in take) and all(a < b for a, b in zip(take, take[1:]))
                and take == schedule['cohort_takes'][index]
                and panel.get('cohort_take_state_sha256') == schedule['cohort_take_state_sha256_by_logical_batch'][index],
                'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_TAKE_MEMBERSHIP')
    support = plan.get('known_panel_support_from_saved_training_observations')
    require(type(support) is dict and support == design.get('known_panel_support_from_saved_training_observations')
            and type(support.get('native_activity_denominator')) is int and support['native_activity_denominator'] == 480
            and support.get('activity_count_per_TF') == [96] * 5 and all(type(v) is int for v in support['activity_count_per_TF'])
            and type(support.get('side_counts_by_take')) is dict and set(support['side_counts_by_take']) == {'216', '323', '430'}
            and all(type(v) is list and len(v) == 5 and all(type(n) is int and 0 <= n <= 96 for n in v)
                for v in support['side_counts_by_take'].values()), 'M5_SHARED_OBJECTIVE_GRADIENT_TYPED_KNOWN_SUPPORT')
    expected_limits = {'autograd_calls': 60, 'backbone_forwards': 6, 'backward_calls': 0, 'checkpoint_loads': 1,
        'checkpoint_prepublication_loads': 0, 'checkpoint_readbacks': 0, 'checkpoint_receipt_writes': 0, 'checkpoint_writes': 0,
        'diagnostic_skips': 0, 'feature_cache_payload_loads': 1, 'logit_archive_readbacks': 0, 'logit_archive_writes': 0,
        'model_constructions': 1, 'model_forwards': 6, 'model_restores': 1, 'normalization_fits': 0, 'optimizer_constructions': 1,
        'optimizer_steps': 0, 'prior_fits': 0, 'readout_forwards': 6, 'skipped_batches': 0, 'target_archive_loads': 1,
        'authentic_checkpoint_prechecks': 1, 'gradient_observations': 6}
    require(type(plan.get('limits')) is dict and all(type(v) is int for v in plan['limits'].values())
            and plan['limits'] == expected_limits, 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_SIX_FORWARD_SIXTY_AUTOGRAD_BUDGET')
    inputs = plan.get('inputs'); require(type(inputs) is dict and all(inputs.get(k) == v for k, v in parent['inputs'].items())
            and all(k in parent['inputs'] or k.startswith('m5_shared_objective_gradient_') for k in inputs), 'M5_SHARED_OBJECTIVE_GRADIENT_OLD_INPUT_ROLES_PRESERVED')
    for key, binding in design.items():
        if type(binding) is dict and set(binding) == {'path', 'sha256'}:
            require(inputs.get('m5_shared_objective_gradient_' + key) == binding, 'M5_SHARED_OBJECTIVE_GRADIENT_DECLARED_INPUT_REFS')
    producer_result = _native_v3_development_read(design['producer_result']['path'], design['producer_result']['sha256'])
    require(inputs.get('m5_shared_objective_gradient_producer_observations') == producer_result.get('report', {}).get('observations')
            and type(inputs.get('m5_shared_objective_gradient_producer_observations')) is dict,
            'M5_SHARED_OBJECTIVE_GRADIENT_AUTHENTIC_SAVED_SUPPORT_REF')
    owners = plan.get('source_owners'); new = {'gx1/audit/native_future_state_m5_shared_objective_gradient_v1.py',
        'tests/test_native_future_state_m5_shared_objective_gradient_v1.py', 'tests/test_native_m5_shared_objective_gradient_guard_v1.py'}
    require(type(owners) is dict and set(owners) == set(source['source_owners']) | new, 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_SOURCE_INVENTORY')
    guards = {'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh'}
    for owner, digest in owners.items():
        p = repo / owner
        require(type(owner) is str and not Path(owner).is_absolute() and '..' not in Path(owner).parts
                and p.is_file() and not p.is_symlink() and p.resolve() == p
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'M5_SHARED_OBJECTIVE_GRADIENT_SOURCE_SHA')
        if owner not in new | guards:
            previous = subprocess.check_output(['git', 'show', _V3_M5_SHARED_OBJECTIVE_GRADIENT_PARENT + ':' + owner], cwd=repo)
            require(hashlib.sha256(previous).hexdigest() == digest, 'M5_SHARED_OBJECTIVE_GRADIENT_ALL_OLD_NON_GUARD_SOURCE_UNCHANGED')
    bridge = plan.get('guard_source_bridge', {}); hashes = {n: v['original_sha256'] for n, v in bridge.get('owners', {}).items()}
    require(bridge == native_v3_m5_shared_objective_gradient_guard_source_bridge(hashes, producer_commit=bridge.get('producer_commit')),
            'M5_SHARED_OBJECTIVE_GRADIENT_STRICT_ADDITIVE_SOURCE_BRIDGE')
    policy_path = repo / 'NEXT_RUN_POLICY.json'; policy = _native_v3_development_read(policy_path)
    flags = ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
             'full_epoch_training_allowed', 'full_val_allowed', 'exit_training_and_evaluation_this_wave')
    require(all(policy.get(k) is False for k in flags), 'M5_SHARED_OBJECTIVE_GRADIENT_ALL_SIX_GLOBAL_FLAGS_FALSE')
    for name, prior in policy.items():
        if name.startswith('native_') and name != _V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE and type(prior) is dict:
            require(all(k not in prior or prior[k] is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed'))
                    and ('remaining_invocations' not in prior or type(prior['remaining_invocations']) is int and prior['remaining_invocations'] == 0),
                    'M5_SHARED_OBJECTIVE_GRADIENT_OLD_NATIVE_ROUTES_CLOSED')
            grouped = prior.get('lane_gates', prior.get('phase_gates', {})); require(type(grouped) is dict, 'M5_SHARED_OBJECTIVE_GRADIENT_TYPED_OLD_LANES')
            for value in list(grouped.values()) + ([prior['aggregation_completion']] if 'aggregation_completion' in prior else []):
                require(type(value) is dict and type(value.get('remaining_invocations')) is int and value['remaining_invocations'] == 0
                        and all(value.get(k) is False for k in ('execution_authorized', 'training_authorized', 'relaunch_allowed')),
                        'M5_SHARED_OBJECTIVE_GRADIENT_OLD_NATIVE_ROLE_GATES_CLOSED')
    qualified = policy.get(_V3_FROZEN_BLOCK_ATTRIBUTION_STAGE, {})
    require(qualified.get('status') == 'CLOSED_CONSUMED_COMPLETE' and qualified.get('plan') == source_ref,
            'M5_SHARED_OBJECTIVE_GRADIENT_SOURCE_DIAGNOSTIC_CONSUMED_COMPLETE')
    previous = policy.get('native_v3_observed_train_continuation_20261128_004', {})
    require(previous.get('status') == 'CLOSED_CONSUMED_COMPLETE' and previous.get('plan') == parent_ref, 'M5_SHARED_OBJECTIVE_GRADIENT_PARENT_CONSUMED_COMPLETE')
    backup_ref = previous.get('final_backup')
    require(type(backup_ref) is dict and set(backup_ref) == {'path', 'sha256'} and backup_ref == design.get('verified1080_backup'),
            'M5_SHARED_OBJECTIVE_GRADIENT_BACKUP_BINDING')
    backup = _native_v3_development_read(backup_ref['path'], backup_ref['sha256'])
    require(all(backup.get(k) is True for k in ('F_FULLFSYNC', 'separate_mac_disk', 'independent_member_readback'))
            and backup.get('manifest', {}).get('sha256') == backup.get('manifest_sha256'), 'M5_SHARED_OBJECTIVE_GRADIENT_VERIFIED_PARENT_BACKUP')
    manifest_ref = backup['manifest']; manifest = _native_v3_development_read(manifest_ref['path'], manifest_ref['sha256'])
    members = {(v['path'], v['sha256']) for v in manifest['files']}; report = producer_result['report']
    numeric_ref = report['numeric_owner_score']; numeric = _native_v3_development_read(numeric_ref['path'], numeric_ref['sha256'])
    coverage = [parent_ref, design['producer_result'], design['producer_terminal'], design['producer_acceptance'], receipt_ref,
        checkpoint_ref, report['final_score'], numeric_ref, numeric['logits']]
    require(all((v['path'], v['sha256']) in members for v in coverage), 'M5_SHARED_OBJECTIVE_GRADIENT_PARENT_BACKUP_NINE_REFS')
    parent_gate = policy.get(_V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE, {})
    gate = {'status': 'PREPARED_CLOSED_NOT_ADMITTED' if preflight else 'ADMITTED_EXACT_V3_M5_SHARED_OBJECTIVE_GRADIENT',
            'plan': {'path': str(path), 'sha256': plan_sha256}, 'execution_authorized': not preflight,
            'remaining_invocations': int(not preflight), 'relaunch_allowed': False, 'training_authorized': False,
            'test_authorized': False, 'spending_authorized': False}
    require(parent_gate.get('design') == design_ref and parent_gate.get('source_preparation_authorized') is True
            and type(parent_gate.get('remaining_invocations')) is int
            and all(type(parent_gate.get(k)) is bool for k in ('execution_authorized', 'training_authorized', 'test_authorized',
                'spending_authorized', 'relaunch_allowed')) and all(parent_gate.get(k) == v for k, v in gate.items()), 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_EXECUTION_ONLY_GATE')
    if not preflight:
        snapshot = evidence / 'V3_M5_SHARED_OBJECTIVE_GRADIENT_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot, hashlib.sha256(policy_path.read_bytes()).hexdigest()) == policy,
                'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_ADMITTED_POLICY_SNAPSHOT')
    return {'plan': {'path': str(path), 'sha256': plan_sha256}, 'output_root': str(output), 'preflight': preflight, 'execution': plan['execution']}


def _native_v3_m5_shared_objective_gradient_environment(plan_sha256):
    require = _native_v3_development_require; prefix = 'GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT'
    execution = _native_v3_development_execution('warm')
    expected = {prefix: 'true', prefix + '_PLAN_SHA256': plan_sha256,
                'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    require(all(not k.startswith(prefix) or k in expected for k in os.environ), 'UNKNOWN_M5_SHARED_OBJECTIVE_GRADIENT_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(prefix)),
            'M5_SHARED_OBJECTIVE_GRADIENT_MIXED_LEGACY_ENV')
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_shared_objective_gradient_execution(*, plan_sha256):
    bound = _native_v3_m5_shared_objective_gradient_bound_plan(plan_sha256)
    proof = _native_v3_m5_shared_objective_gradient_environment(plan_sha256)
    return {**proof, **bound, 'kind': 'provider_hlc_v3_m5_shared_objective_gradient', 'resource_proof_only': True,
            'training_authority_granted': False, 'optimizer_authority_granted': False}

# END GX1 V3 M5 SHARED OBJECTIVE GRADIENT GUARDS 20261128 001

def _main() -> int:
    parser = argparse.ArgumentParser(description="Canonical capped-runner lock proof")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--lock-path", action="store_true")
    operation.add_argument("--verify-lock-ancestry", action="store_true")
    arguments = parser.parse_args()
    try:
        if arguments.lock_path:
            print(canonical_heavy_job_lock_path())
        else:
            require_capped_lock_ancestry()
    except RuntimeError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 75
    return 0


# BEGIN GX1 V3 M5 SIDE MEAN INITIAL GUARDS 20261128 001
_V3_M5_SIDE_MEAN_INITIAL_PARENT = 'f465f445d3c08d58d4be4ba499f05de4662dc4c8'
_V3_M5_SIDE_MEAN_INITIAL_NAME = 'NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001'
_V3_M5_SIDE_MEAN_INITIAL_STAGE = _V3_M5_SIDE_MEAN_INITIAL_NAME.lower()
_V3_M5_SIDE_MEAN_INITIAL_PROFILE = 'gx1_v3_m5_side_mean_initial_trainer20g_v1'
_V3_M5_SIDE_MEAN_INITIAL_DESIGN_SHA256 = 'cfe2c0b4a5b424a5b1e8eb3aa5f23ee1556b1850d354eb6cee0de05eef9264c4'
_V3_M5_SIDE_MEAN_INITIAL_SHELL_ADDITIONS = (('NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT=false\nNATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256=\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_INITIAL=false\nNATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SHARED OBJECTIVE GRADIENT ROUTE 20261128 001\nmatches_bound_native_v3_m5_shared_objective_gradient() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_shared_objective_gradient_v1 \\\n    && "$4" == --v3-m5-shared-objective-gradient-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_shared_objective_gradient() {\n  matches_bound_native_v3_m5_shared_objective_gradient "$@" || { echo \'FATAL: exact V3 M5 shared objective gradient CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 shared objective gradient requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 shared objective gradient output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT=true\n  NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SHARED OBJECTIVE GRADIENT ROUTE 20261128 001\n\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN INITIAL ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_initial() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_initial_v1 \\\n    && "$4" == --v3-m5-side-mean-initial-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_initial() {\n  matches_bound_native_v3_m5_side_mean_initial "$@" || { echo \'FATAL: exact V3 M5 side mean INITIAL CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean INITIAL requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean INITIAL output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_INITIAL=true\n  NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN INITIAL ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SHARED OBJECTIVE GRADIENT DISPATCH 20261128 001\n  local m5_shared_objective_gradient_arg\n  for m5_shared_objective_gradient_arg in "$@"; do\n    case "$m5_shared_objective_gradient_arg" in\n      --v3-m5-shared-objective-gradient-plan-sha256|--v3-m5-shared-objective-gradient-plan-sha256=*) configure_native_v3_m5_shared_objective_gradient "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SHARED OBJECTIVE GRADIENT DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN INITIAL DISPATCH 20261128 001\n  local m5_side_mean_initial_arg\n  for m5_side_mean_initial_arg in "$@"; do\n    case "$m5_side_mean_initial_arg" in\n      --v3-m5-side-mean-initial-plan-sha256|--v3-m5-side-mean-initial-plan-sha256=*) configure_native_v3_m5_side_mean_initial "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN INITIAL DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT="$NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT" \\\n  --setenv=GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256="$NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL="$NATIVE_V3_M5_SIDE_MEAN_INITIAL" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256" \\\n'))


def _native_v3_m5_side_mean_initial_without_additions(current):
    require = _native_v3_development_require; current = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '# BEGIN GX1 V3 M5 SIDE MEAN INITIAL GUARDS 20261128 001\n'
    end = '# END GX1 V3 M5 SIDE MEAN INITIAL GUARDS 20261128 001\n\n'
    text = current[name]; require(text.count(begin) == text.count(end) == 1, 'ONE_M5_SIDE_MEAN_INITIAL_BLOCK')
    first, tail = text.split(begin); _, last = tail.split(end); text = first + last
    hook = '    current=_native_v3_m5_side_mean_initial_without_additions(current)\n'
    require(text.count(hook) == 1, 'ONE_M5_SIDE_MEAN_INITIAL_BRIDGE_HOOK'); current[name] = text.replace(hook, '', 1)
    shell = current['scripts/gx1_capped_run.sh']
    for anchor, position, fragment in _V3_M5_SIDE_MEAN_INITIAL_SHELL_ADDITIONS:
        require(position == 'before' and shell.count(fragment + anchor) == 1 and shell.count(fragment) == 1,
                'EXACT_M5_SIDE_MEAN_INITIAL_SHELL_ADDITION')
        shell = shell.replace(fragment + anchor, anchor, 1)
    current['scripts/gx1_capped_run.sh'] = shell
    return current


def _native_v3_m5_side_mean_initial_source_reference():
    evidence = Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    binding = {'path': str(evidence / 'V3_M5_PRIMARY_SIDE_MEAN_SOURCE_QUALIFICATION_20261128_001.json'),
               'sha256': '63618c171cdfa0869887cfeb9210a8e63a6335ee18bb98b0063fc1970f0e5683'}
    return binding, _native_v3_development_read(binding['path'], binding['sha256'])


def native_v3_m5_side_mean_initial_guard_source_bridge(producer_hashes, *, producer_commit=_V3_M5_SIDE_MEAN_INITIAL_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    require(producer_commit == _V3_M5_SIDE_MEAN_INITIAL_PARENT, 'M5_SIDE_MEAN_INITIAL_BRIDGE_PARENT')
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'M5_SIDE_MEAN_INITIAL_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_v3_m5_side_mean_initial_without_additions(current) == before, 'M5_SIDE_MEAN_INITIAL_OLD_GUARDS_BYTE_EXACT')
    binding, source = _native_v3_m5_side_mean_initial_source_reference(); owners = source['source_owners']; proof = {}
    require(type(owners) is dict and len(owners) == 104 and set(names) <= set(owners), 'M5_SIDE_MEAN_INITIAL_AUTHENTIC_104_SOURCE_OWNERS')
    for name, digest in owners.items():
        path = repo / name; old = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo)
        require(hashlib.sha256(old).hexdigest() == digest and path.is_file() and not path.is_symlink() and path.resolve() == path,
                'M5_SIDE_MEAN_INITIAL_SOURCE_REFERENCE_IDENTITY')
        require(name in names or path.read_bytes() == old, 'M5_SIDE_MEAN_INITIAL_OLD_NON_GUARD_SOURCE_BYTE_UNCHANGED'); proof[name] = digest
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2, 'old_guard_routes_preserved': True,
        'old_numeric_resource_environment_function_unchanged': True, 'source_reference_qualification': binding,
        'old_104_source_owners_byte_unchanged': proof, 'new_INITIAL_requires_exact_admission': True,
        'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names}}


def _native_v3_m5_side_mean_initial_execution():
    return {'class':'trainer','device':'cuda:0','memory':'20G','swap':'512M','tasks_max':128,'numerical_threads':8,
        'cpu_affinity':list(range(19)),'outer_seconds':3600,'internal_seconds':3570,'kill_after_seconds':10,
        'cuda_peak_reserved_bytes_max':12884901888,'GPU_power_limit_W':250,'GPU_power_draw_stop_W':250,
        'GPU_core_stop_C':75,'GPU_memory_stop_C':80,'host_CPU_stop_C':80,'host_CPU_package_stop_W':125,
        'host_min_available_bytes':8589934592,'host_min_commit_headroom_bytes':8589934592,'watchdog_interval_seconds':1}


def _native_v3_m5_side_mean_initial_bound_plan(plan_sha256):
    import hashlib, json, subprocess
    require = _native_v3_development_require; repo = Path(__file__).resolve().parents[2]
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'M5_SIDE_MEAN_INITIAL_PLAN_SHA')
    args=['--v3-m5-side-mean-initial-plan-sha256',plan_sha256];preflight=sys.argv[-1:]==['--preflight']
    if preflight:args+=['--preflight']
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_initial_v1.py'
        and Path(sys.executable).absolute()==repo/'.venv/bin/python' and sys.argv[1:]==args,'M5_SIDE_MEAN_INITIAL_EXACT_ARGV')
    path=repo/'configs/research'/(_V3_M5_SIDE_MEAN_INITIAL_NAME+'.json');plan=_native_v3_development_read(path,plan_sha256)
    output=Path('/home/andre2/GX1_RUNS')/_V3_M5_SIDE_MEAN_INITIAL_NAME
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_initial_plan_v1' and plan.get('stage')==_V3_M5_SIDE_MEAN_INITIAL_STAGE
        and plan.get('output_root')==str(output),'M5_SIDE_MEAN_INITIAL_PLAN_IDENTITY')
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir() and not output.parent.is_symlink()
        and output.parent.resolve()==output.parent,'M5_SIDE_MEAN_INITIAL_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'M5_SIDE_MEAN_INITIAL_SOURCE_COMMIT')
    require(same(plan.get('execution'),_native_v3_m5_side_mean_initial_execution())
        and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_INITIAL_PROFILE,'M5_SIDE_MEAN_INITIAL_EXACT_EXECUTION')
    evidence=Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    design_ref={'path':str(evidence/'V3_M5_SIDE_MEAN_INITIAL_DESIGN_20261128_001.json'),'sha256':_V3_M5_SIDE_MEAN_INITIAL_DESIGN_SHA256}
    require(plan.get('design')==design_ref,'M5_SIDE_MEAN_INITIAL_EXACT_DESIGN');design=_native_v3_development_read(design_ref['path'],design_ref['sha256'])
    require(design.get('experiment_id')==_V3_M5_SIDE_MEAN_INITIAL_NAME and design.get('stage')==_V3_M5_SIDE_MEAN_INITIAL_STAGE
        and design.get('execution_owner')=={'module':'gx1.audit.native_future_state_m5_side_mean_initial_v1','CLI':['--v3-m5-side-mean-initial-plan-sha256','EXACT_PLAN_SHA256']},'M5_SIDE_MEAN_INITIAL_DESIGN_IDENTITY')
    numbers={'full_TRAIN_rows':354550,'cohort_rows':20727,'batch_rows':256,'full_TRAIN_forwards':1385,'cohort_extra_forwards':0,
        'model_forwards':1385,'optimizer_constructions':0,'optimizer_steps':0,'backward_calls':0,'autograd_calls':0,
        'existing_checkpoint_loads':0,'model_restores':0,'own_INITIAL_checkpoint_writes':1,'logit_archive_writes':2,
        'new_normalization_fits':0,'new_prior_fits':0,'genuine_families':8,'seed':20260911}
    scope=design.get('scope',{})
    require(same(plan.get('scope'),scope) and all(type(scope.get(k))is int and scope[k]==v for k,v in numbers.items())
        and scope.get('timeframes')==['M5','M15','H1','H4','D1'] and scope.get('years')==[2021,2022,2023,2024,2025]
        and scope.get('D1_macro_preserved')is True and scope.get('EVAL_only')is True and scope.get('no_grad')is True
        and scope.get('TEST')=='SEALED' and 'backbone_gradient_policy'in scope and scope['backbone_gradient_policy']is None,'M5_SIDE_MEAN_INITIAL_EXACT_SCOPE')
    source_ref,qualified=_native_v3_m5_side_mean_initial_source_reference()
    candidate_design={'path':str(evidence/'V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json'),'sha256':'d02836f9580baeed534db7a866a0a8e6c0c2f8bf7d448b2a7c48d036c696413b'}
    original_ref={'path':str(repo/'configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_ISSUE_MIX_20261128_001_FIT.json'),'sha256':'25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8'}
    require(plan.get('source_qualification')==plan.get('source_reference_qualification')==design.get('candidate_source_qualification')==source_ref
        and design.get('candidate_design')==candidate_design and design.get('original_plan')==plan.get('original_producer_plan')==original_ref,'M5_SIDE_MEAN_INITIAL_QUALIFIED_REFS')
    meta=plan.get('metadata',{});require(type(meta)is dict and set(meta)=={'candidate_design','original_plan','runtime'}
        and meta['candidate_design']==candidate_design and meta['original_plan']==original_ref,'M5_SIDE_MEAN_INITIAL_THIN_METADATA')
    original_producer=_native_v3_development_read(original_ref['path'],original_ref['sha256']);original=original_producer['metadata']['original'];physical=dict(original['metadata']);physical['runtime']=meta['runtime']
    require(same(plan.get('physical_metadata'),physical) and meta['runtime'].get('source_commit')==plan['source_commit'],'M5_SIDE_MEAN_INITIAL_PHYSICAL_METADATA')
    fields={'model_contract':'candidate_model_contract','training_objective_contract':'candidate_training_objective_contract',
        'legacy_prior_and_score_objective_contract':'legacy_prior_and_score_objective_contract','physical_input_identity':'candidate_physical_input_identity','training_recipe':'training_recipe'}
    require(all(same(plan.get(k),qualified[v])for k,v in fields.items()) and plan.get('training_objective')=='M5_side_mean'
        and plan.get('initial_reference','MISSING')is None and plan.get('backbone_gradient_policy','MISSING')is None
        and same(plan.get('legacy_model_contract'),original['model_contract']) and same(plan.get('legacy_initial_reference'),original['initial_reference'])
        and same(plan.get('selection'),original['selection']) and plan.get('schedule',{}).get('contract_sha256')==qualified['first_pass_schedule_sha256'],
        'M5_SIDE_MEAN_INITIAL_CANDIDATE_NOT_LEGACY_INITIALIZER')
    recipe={'seed':20260911,'batch_rows':256,'batches':1385,'last_rows':246,'rows':354550,'shuffle':False,'drop_last':False,'backbone_gradient_policy':None,'no_optimization':True}
    require(same(plan.get('recipe'),recipe)and same(design.get('recipe'),recipe),'M5_SIDE_MEAN_INITIAL_EXACT_FORWARD_RECIPE')
    limits={'autograd_calls':0,'backbone_forwards':1385,'backward_calls':0,'checkpoint_loads':0,'checkpoint_prepublication_loads':1,'checkpoint_readbacks':1,
        'checkpoint_receipt_writes':1,'checkpoint_writes':1,'diagnostic_skips':0,'feature_cache_payload_loads':1,'logit_archive_readbacks':2,'logit_archive_writes':2,
        'model_constructions':1,'model_forwards':1385,'model_restores':0,'normalization_fits':0,'optimizer_constructions':0,'optimizer_steps':0,'prior_fits':0,
        'readout_forwards':1385,'skipped_batches':0,'target_archive_loads':1,'truth_fields_decoded':14,'full_TRAIN_rows_forwarded':354550,'cohort_rows_gathered':20727,'CONTROL_VAL_TEST_rows':0}
    require(same(plan.get('limits'),limits)and same(design.get('limits'),limits),'M5_SIDE_MEAN_INITIAL_EXACT_FORWARD_ONLY_COUNTS')
    inputs=plan.get('inputs');require(type(inputs)is dict and all(inputs.get(k)==v for k,v in original['inputs'].items())
        and all(k in original['inputs']or k.startswith('m5_side_mean_initial_')for k in inputs),'M5_SIDE_MEAN_INITIAL_ORIGINAL_INPUTS')
    require(inputs.get('m5_side_mean_initial_design')==design_ref,'M5_SIDE_MEAN_INITIAL_DESIGN_INPUT')
    for key,binding in design.items():
        if type(binding)is dict and set(binding)=={'path','sha256'}:require(inputs.get('m5_side_mean_initial_'+key)==binding,'M5_SIDE_MEAN_INITIAL_DESIGN_INPUT_REFS')
    owners=plan.get('source_owners');new={'gx1/audit/native_future_state_m5_side_mean_initial_v1.py','tests/test_native_m5_side_mean_initial_v1.py','tests/test_native_m5_side_mean_initial_guard_v1.py'};guards={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    require(type(owners)is dict and set(owners)==set(qualified['source_owners'])|new and len(owners)==107,'M5_SIDE_MEAN_INITIAL_EXACT_107_SOURCE_OWNERS')
    for owner,digest in owners.items():
        p=repo/owner;require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts and p.is_file()and not p.is_symlink()
            and p.resolve()==p and type(digest)is str and re.fullmatch('[0-9a-f]{64}',digest)is not None and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'M5_SIDE_MEAN_INITIAL_SOURCE_SHA')
        if owner not in new|guards:require(digest==qualified['source_owners'][owner],'M5_SIDE_MEAN_INITIAL_OLD_NUMERICAL_SOURCES_UNCHANGED')
    bridge=plan.get('guard_source_bridge',{});hashes={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()}
    require(bridge==native_v3_m5_side_mean_initial_guard_source_bridge(hashes,producer_commit=bridge.get('producer_commit')),'M5_SIDE_MEAN_INITIAL_STRICT_ADDITIVE_BRIDGE')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
    require(all(policy.get(k)is False for k in flags),'M5_SIDE_MEAN_INITIAL_ALL_SIX_GLOBAL_FLAGS_FALSE')
    for name,prior in policy.items():
        if name.startswith('native_')and name!=_V3_M5_SIDE_MEAN_INITIAL_STAGE and type(prior)is dict:
            require(all(k not in prior or prior[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))
                and('remaining_invocations'not in prior or type(prior['remaining_invocations'])is int and prior['remaining_invocations']==0),'M5_SIDE_MEAN_INITIAL_OLD_NATIVE_ROUTES_CLOSED')
            grouped=prior.get('lane_gates',prior.get('phase_gates',{}));require(type(grouped)is dict,'M5_SIDE_MEAN_INITIAL_TYPED_OLD_LANES')
            for value in list(grouped.values())+([prior['aggregation_completion']]if'aggregation_completion'in prior else[]):
                require(type(value)is dict and type(value.get('remaining_invocations'))is int and value['remaining_invocations']==0
                    and all(value.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'M5_SIDE_MEAN_INITIAL_OLD_LANES_CLOSED')
    parent=policy.get('native_v3_m5_primary_side_mean_20261128_001',{})
    require(parent.get('design')==candidate_design and parent.get('source_qualification')==source_ref and parent.get('initial_plan_preparation_authorized')is True,'M5_SIDE_MEAN_INITIAL_QUALIFIED_PARENT')
    backup_ref=design.get('candidate_source_backup');require(type(backup_ref)is dict and set(backup_ref)=={'path','sha256'}and parent.get('source_backup')==backup_ref,'M5_SIDE_MEAN_INITIAL_SOURCE_BACKUP_REF')
    backup=_native_v3_development_read(backup_ref['path'],backup_ref['sha256']);require(all(backup.get(k)is True for k in('F_FULLFSYNC','separate_mac_disk','independent_member_readback'))
        and backup.get('candidate_checkpoint_produced')is False and backup.get('manifest',{}).get('sha256')==backup.get('manifest_sha256'),'M5_SIDE_MEAN_INITIAL_VERIFIED_SOURCE_BACKUP')
    manifest=_native_v3_development_read(backup['manifest']['path'],backup['manifest']['sha256']);members={(v['path'],v['sha256'])for v in manifest['files']}
    coverage=[source_ref,candidate_design,*[{'path':str(repo/n),'sha256':d}for n,d in qualified['source_owners'].items()],qualified['tests']['xml'],qualified['tests']['log']]
    require(all((v['path'],v['sha256'])in members for v in coverage),'M5_SIDE_MEAN_INITIAL_104_SOURCE_BACKUP_COVERAGE')
    gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_INITIAL','plan':{'path':str(path),'sha256':plan_sha256},
        'execution_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'training_authorized':False,'optimizer_authorized':False,'test_authorized':False,'spending_authorized':False}
    own=policy.get(_V3_M5_SIDE_MEAN_INITIAL_STAGE,{})
    require(own.get('design')==design_ref and own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int
        and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','test_authorized','spending_authorized','relaunch_allowed'))
        and all(own.get(k)==v for k,v in gate.items()),'M5_SIDE_MEAN_INITIAL_EXACT_FORWARD_ONLY_GATE')
    if not preflight:
        snapshot=evidence/'V3_M5_SIDE_MEAN_INITIAL_ADMITTED_POLICY_20261128_001.json'
        require(_native_v3_development_read(snapshot,hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_SIDE_MEAN_INITIAL_EXACT_POLICY_SNAPSHOT')
    return {'plan':{'path':str(path),'sha256':plan_sha256},'output_root':str(output),'preflight':preflight,'execution':plan['execution']}


def _native_v3_m5_side_mean_initial_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL'
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_SIDE_MEAN_INITIAL_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_SIDE_MEAN_INITIAL_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':3600,'MODEL_MAX_WALL_SECONDS':3570,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_INITIAL_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_initial_execution(*,plan_sha256):
    bound=_native_v3_m5_side_mean_initial_bound_plan(plan_sha256);proof=_native_v3_m5_side_mean_initial_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_initial','resource_proof_only':True,'training_authority_granted':False,'optimizer_authority_granted':False}

# END GX1 V3 M5 SIDE MEAN INITIAL GUARDS 20261128 001

# BEGIN GX1 V3 M5 SIDE MEAN COLD GUARDS 20261128 001
_V3_M5_SIDE_MEAN_COLD_PARENT='ca47a5014e68eac8372fbd9c7ec9884c5e7902b5'
_V3_M5_SIDE_MEAN_COLD_NAME='NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001'
_V3_M5_SIDE_MEAN_COLD_STAGE=_V3_M5_SIDE_MEAN_COLD_NAME.lower()
_V3_M5_SIDE_MEAN_COLD_PROFILE='gx1_v3_m5_side_mean_cold_trainer20g_v1'
_V3_M5_SIDE_MEAN_COLD_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_INITIAL=false\nNATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256=\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_COLD=false\nNATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256=\nNATIVE_V3_M5_SIDE_MEAN_COLD_LANE=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN INITIAL ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_initial() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_initial_v1 \\\n    && "$4" == --v3-m5-side-mean-initial-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_initial() {\n  matches_bound_native_v3_m5_side_mean_initial "$@" || { echo \'FATAL: exact V3 M5 side mean INITIAL CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean INITIAL requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean INITIAL output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_INITIAL=true\n  NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN INITIAL ROUTE 20261128 001\n\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN COLD ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_cold() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_cold_v1 \\\n    && "$4" == --v3-m5-side-mean-cold-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ && "$6" == --lane ]] || return 1\n  local suffix\n  case "$7" in reference) suffix=REFERENCE ;; cold) suffix=COLD ;; *) return 1 ;; esac\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001_${suffix}.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_cold() {\n  matches_bound_native_v3_m5_side_mean_cold "$@" || { echo \'FATAL: exact own M5 side-mean cold lane CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: M5 side-mean cold requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001_${7}"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: own cold lane output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_COLD=true\n  NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256="$5"\n  NATIVE_V3_M5_SIDE_MEAN_COLD_LANE="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN COLD ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN INITIAL DISPATCH 20261128 001\n  local m5_side_mean_initial_arg\n  for m5_side_mean_initial_arg in "$@"; do\n    case "$m5_side_mean_initial_arg" in\n      --v3-m5-side-mean-initial-plan-sha256|--v3-m5-side-mean-initial-plan-sha256=*) configure_native_v3_m5_side_mean_initial "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN INITIAL DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN COLD DISPATCH 20261128 001\n  local m5_side_mean_cold_arg\n  for m5_side_mean_cold_arg in "$@"; do\n    case "$m5_side_mean_cold_arg" in\n      --v3-m5-side-mean-cold-plan-sha256|--v3-m5-side-mean-cold-plan-sha256=*) configure_native_v3_m5_side_mean_cold "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN COLD DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL="$NATIVE_V3_M5_SIDE_MEAN_INITIAL" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_COLD="$NATIVE_V3_M5_SIDE_MEAN_COLD" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_LANE="$NATIVE_V3_M5_SIDE_MEAN_COLD_LANE" \\\n'))


def _native_v3_m5_side_mean_cold_without_additions(current):
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';text=current[name]
    begin='# BEGIN GX1 V3 M5 SIDE MEAN COLD GUARDS 20261128 001\n';end='# END GX1 V3 M5 SIDE MEAN COLD GUARDS 20261128 001\n\n'
    require(text.count(begin)==text.count(end)==1,'ONE_M5_SIDE_MEAN_COLD_BLOCK');first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_m5_side_mean_cold_without_additions(current)\n';require(text.count(hook)==1,'ONE_M5_SIDE_MEAN_COLD_HOOK');current[name]=text.replace(hook,'',1)
    shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_SIDE_MEAN_COLD_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_M5_SIDE_MEAN_COLD_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def _native_v3_m5_side_mean_cold_source_reference():
    repo=Path(__file__).resolve().parents[2];binding={'path':str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001.json'),'sha256':'c3341341fc8f03cdd0e62d2491d80fb1bbca3b22f5e61c583962b1e89669d41b'}
    return binding,_native_v3_development_read(binding['path'],binding['sha256'])


def native_v3_m5_side_mean_cold_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_SIDE_MEAN_COLD_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    require(producer_commit==_V3_M5_SIDE_MEAN_COLD_PARENT,'M5_SIDE_MEAN_COLD_BRIDGE_PARENT');before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names};original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()}
    require(producer_hashes==original,'M5_SIDE_MEAN_COLD_BRIDGE_HASHES');current={n:(repo/n).read_text()for n in names};require(_native_v3_m5_side_mean_cold_without_additions(current)==before,'M5_SIDE_MEAN_COLD_OLD_GUARDS_BYTE_EXACT')
    binding,source=_native_v3_m5_side_mean_cold_source_reference();owners=source['source_owners'];proof={};require(type(owners)is dict and len(owners)==107 and set(names)<=set(owners),'M5_SIDE_MEAN_COLD_AUTHENTIC_107_SOURCE_OWNERS')
    for name,digest in owners.items():
        path=repo/name;old=subprocess.check_output(['git','show',producer_commit+':'+name],cwd=repo);require(hashlib.sha256(old).hexdigest()==digest and path.is_file()and not path.is_symlink()and path.resolve()==path,'M5_SIDE_MEAN_COLD_SOURCE_REFERENCE_IDENTITY');require(name in names or path.read_bytes()==old,'M5_SIDE_MEAN_COLD_OLD_NUMERICAL_BYTES');proof[name]=digest
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'source_reference_plan':binding,'old_107_source_owners_byte_unchanged':proof,'new_lane_requires_separate_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}


def _native_v3_m5_side_mean_cold_limits(lane):
    _native_v3_development_require(lane in('reference','cold'),'M5_SIDE_MEAN_COLD_LANE');n=2 if lane=='reference'else 1
    return {'CONTROL_VAL_TEST_rows':0,'autograd_calls':0,'backbone_forwards':n,'backward_calls':n,'checkpoint_loads':int(lane=='cold'),'checkpoint_prepublication_loads':n,'checkpoint_readbacks':n,'checkpoint_receipt_writes':n,'checkpoint_writes':n,'feature_cache_payload_loads':1,'logit_archive_readbacks':0,'logit_archive_writes':0,'model_constructions':1,'model_forwards':n,'model_restores':int(lane=='cold'),'normalization_fits':0,'observer_records':int(lane=='cold'),'optimizer_constructions':1,'optimizer_steps':n,'prior_fits':0,'readout_forwards':n,'scoring_forwards':0,'skipped_batches':0,'target_archive_loads':1,'truth_fields_decoded':14}


def _native_v3_m5_side_mean_cold_parent_stopped(identity):
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import future_cpu_parent_stopped
    future_cpu_parent_stopped(identity)


def _native_v3_m5_side_mean_cold_bound_plan(plan_sha256,*,lane):
    import hashlib,json,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(binding):return _native_v3_development_read(binding['path'],binding['sha256'])
    require(type(lane)is str and lane in('reference','cold')and type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'M5_SIDE_MEAN_COLD_LANE_SHA')
    preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-side-mean-cold-plan-sha256',plan_sha256,'--lane',lane]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_cold_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'M5_SIDE_MEAN_COLD_EXACT_ARGV')
    path=repo/'configs/research'/(_V3_M5_SIDE_MEAN_COLD_NAME+'_'+lane.upper()+'.json');binding={'path':str(path),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/(_V3_M5_SIDE_MEAN_COLD_NAME+'_'+lane)
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_cold_plan_v1'and plan.get('stage')==_V3_M5_SIDE_MEAN_COLD_STAGE and plan.get('lane')==lane and plan.get('output_root')==str(output),'M5_SIDE_MEAN_COLD_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'M5_SIDE_MEAN_COLD_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()and same(plan.get('execution'),_native_v3_development_execution('warm'))and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_COLD_PROFILE,'M5_SIDE_MEAN_COLD_EXACT_SOURCE_EXECUTION')
    evidence=Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';design_ref={'path':str(evidence/'V3_M5_SIDE_MEAN_COLD_QUALIFICATION_DESIGN_20261128_001.json'),'sha256':'1b10885407e98ea07f639c50524997b894d4cc0bdb6cdb0b319dbbfeb8bee714'}
    require(plan.get('design')==design_ref,'M5_SIDE_MEAN_COLD_EXACT_DESIGN');design=read(design_ref)
    require(design.get('schema_version')=='gx1_native_v3_m5_side_mean_cold_qualification_design_v1'and design.get('experiment_id')==_V3_M5_SIDE_MEAN_COLD_NAME and design.get('stage')==_V3_M5_SIDE_MEAN_COLD_STAGE,'M5_SIDE_MEAN_COLD_DESIGN_IDENTITY');basis=design['basis'];initial_ref,initial=_native_v3_m5_side_mean_cold_source_reference()
    require(basis['accepted_INITIAL_plan']==plan.get('source_reference_plan')==plan.get('initial_plan')==initial_ref,'M5_SIDE_MEAN_COLD_ACCEPTED_INITIAL_PLAN')
    result=read(basis['accepted_INITIAL_result']);terminal=read(basis['accepted_INITIAL_terminal']);acceptance=read(basis['INITIAL_acceptance']);claim=read(result['claim']);receipt=read(basis['own_INITIAL_receipt']);candidate=design['candidate']
    require(result.get('status')=='COMPLETE_V3_M5_SIDE_MEAN_INITIAL'and result.get('error')is None and result.get('plan')==terminal.get('plan')==claim.get('plan')==initial_ref and terminal.get('result')==basis['accepted_INITIAL_result']and terminal.get('claim')==result.get('claim')and terminal.get('status')==acceptance.get('status')=='COMPLETE'and terminal.get('exit_code')==0 and terminal.get('remaining_invocations')==claim.get('remaining_invocations')==0 and terminal.get('relaunch_allowed')is claim.get('relaunch_allowed')is False and set(result.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values()),'M5_SIDE_MEAN_COLD_INITIAL_COMPLETE')
    require(acceptance.get('plan')==initial_ref and acceptance.get('result')==basis['accepted_INITIAL_result']and acceptance.get('terminal')==basis['accepted_INITIAL_terminal']and acceptance.get('claim')==result['claim']and all(acceptance.get(k)is True for k in('actual_process_gone','all_bookends_pass','hardware_guard_accepted')),'M5_SIDE_MEAN_COLD_INITIAL_ACCEPTANCE')
    require(receipt.get('schema_version')=='gx1_native_provider_hlc_fresh_initial_checkpoint_v1'and receipt.get('initial_only')is True and type(receipt.get('optimizer_updates'))is int and receipt['optimizer_updates']==0 and receipt.get('plan')==initial_ref and receipt.get('checkpoint')==basis['own_INITIAL_checkpoint']and result['report'].get('initial_checkpoint')==basis['own_INITIAL_receipt']and receipt.get('model_state_sha256')==result['report'].get('initial_state_sha256')==candidate['factory_model_state_sha256']and receipt.get('rng_sha256')==result['report'].get('initial_rng_sha256')==candidate['factory_RNG_sha256']and receipt.get('model_contract_sha256')==candidate['model_contract']['contract_sha256']and receipt.get('physical_input_identity')==candidate['physical_input_identity'],'M5_SIDE_MEAN_COLD_OWN_INITIAL_NOT_TRAINING_CHECKPOINT')
    require(plan.get('initial_receipt')==basis['own_INITIAL_receipt']and plan.get('initial_checkpoint')==basis['own_INITIAL_checkpoint']and same(plan.get('initial_reference'),receipt)and plan.get('initial_score')==basis['own_cohort_INITIAL_score'],'M5_SIDE_MEAN_COLD_INITIAL_REFS');meta=plan.get('metadata',{})
    require(type(meta)is dict and set(meta)=={'initial_plan','initial_receipt','trajectory','runtime','target_contract'}and meta['initial_plan']==initial_ref and same(meta['initial_receipt'],receipt)and meta['target_contract']==initial['physical_metadata']['target_contract'],'M5_SIDE_MEAN_COLD_THIN_METADATA')
    physical=dict(initial['physical_metadata']);physical['runtime']=meta['runtime'];require(same(plan.get('physical_metadata'),physical)and meta['runtime'].get('source_commit')==plan['source_commit'],'M5_SIDE_MEAN_COLD_PHYSICAL_METADATA')
    require(same(plan.get('model_contract'),candidate['model_contract'])and same(plan['model_contract'],initial['model_contract'])and same(plan.get('physical_input_identity'),candidate['physical_input_identity'])and plan.get('training_objective')==candidate['training_objective']=='M5_side_mean'and plan.get('backbone_gradient_policy','MISSING')is None and same(plan.get('recipe'),design['training_recipe'])and same(plan['recipe'],initial['training_recipe'])and type(plan['recipe'].get('train_batch_rows'))is int and plan['recipe']['train_batch_rows']==96 and same(plan.get('training_objective_contract'),initial['training_objective_contract'])and same(plan.get('legacy_prior_and_score_objective_contract'),initial['legacy_prior_and_score_objective_contract'])and same(plan.get('selection'),initial['selection'])and plan.get('technical_weights_never_initializer')is True,'M5_SIDE_MEAN_COLD_CANDIDATE_B96_RECIPE')
    schedule=plan.get('schedule',{});prefix=design['technical_prefix'];old=initial['schedule']
    require(type(schedule.get('batches_per_pass'))is int and schedule['batches_per_pass']==prefix['batches_per_pass']==216 and type(schedule.get('logical_batches'))is int and schedule['logical_batches']==2 and type(schedule.get('optimizer_updates'))is int and schedule['optimizer_updates']==2 and schedule.get('batch_rows')==96 and all(type(v)is int for v in schedule.get('logical_step_rows',[]))and same(schedule.get('logical_step_rows'),prefix['logical_step_rows'])and same(schedule.get('cohort_takes'),prefix['cohort_takes'])and same(schedule['cohort_takes'],old['cohort_takes'][:2])and same(schedule.get('cohort_take_state_sha256_by_logical_batch'),prefix['cohort_take_state_sha256_by_logical_batch'])and same(schedule.get('update_flags'),[True,True])and meta['trajectory'].get('schedule')==schedule,'M5_SIDE_MEAN_COLD_EXACT_TWO_STEP_PREFIX')
    require(type(plan.get('starting_cursor'))is int and plan['starting_cursor']==design['lanes'][lane]['starting_cursor']and type(plan.get('ending_cursor'))is int and plan['ending_cursor']==2 and plan.get('observer_enabled')is(lane=='cold')and same(plan.get('limits'),_native_v3_m5_side_mean_cold_limits(lane))and same(plan['limits'],design['lanes'][lane]['limits'])and same(plan.get('checkpoint_cursors'),[1,2]if lane=='reference'else[2]),'M5_SIDE_MEAN_COLD_EXACT_25_COUNTERS_OBSERVER')
    inputs=plan.get('inputs');require(type(inputs)is dict and all(inputs.get(k)==v for k,v in initial['inputs'].items())and all(k in initial['inputs']or k.startswith('m5_side_mean_cold_')for k in inputs),'M5_SIDE_MEAN_COLD_INPUT_ROLES')
    require(inputs.get('m5_side_mean_cold_design')==design_ref,'M5_SIDE_MEAN_COLD_DESIGN_INPUT')
    for key,value in basis.items():require(inputs.get('m5_side_mean_cold_'+key)==value,'M5_SIDE_MEAN_COLD_BASIS_REFS')
    owners=plan.get('source_owners');new={'gx1/audit/native_future_state_m5_side_mean_cold_v1.py','tests/test_native_m5_side_mean_cold_v1.py','tests/test_native_m5_side_mean_cold_guard_v1.py'};guards={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    require(type(owners)is dict and set(owners)==set(initial['source_owners'])|new and len(owners)==110,'M5_SIDE_MEAN_COLD_EXACT_110_OWNERS')
    for owner,digest in owners.items():
        p=repo/owner;require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts and p.is_file()and not p.is_symlink()and p.resolve()==p and type(digest)is str and re.fullmatch('[0-9a-f]{64}',digest)is not None and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'M5_SIDE_MEAN_COLD_SOURCE_SHA')
        if owner not in new|guards:require(digest==initial['source_owners'][owner],'M5_SIDE_MEAN_COLD_OLD_NUMERICAL_SHA')
    bridge=plan.get('guard_source_bridge',{});hashes={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()};require(bridge==native_v3_m5_side_mean_cold_guard_source_bridge(hashes,producer_commit=bridge.get('producer_commit')),'M5_SIDE_MEAN_COLD_ADDITIVE_BRIDGE')
    trajectory=meta['trajectory'];require(trajectory.get('design')==design_ref and trajectory.get('initial_plan')==initial_ref and trajectory.get('initial_receipt')==basis['own_INITIAL_receipt']and trajectory.get('initial_cohort_score')==basis['own_cohort_INITIAL_score']and trajectory.get('training_objective')=='M5_side_mean'and same(trajectory.get('model_contract'),plan['model_contract'])and same(trajectory.get('physical_input_identity'),plan['physical_input_identity'])and same(trajectory.get('recipe'),plan['recipe'])and same(trajectory.get('source_owners'),owners)and trajectory.get('technical_weights_never_initializer')is True,'M5_SIDE_MEAN_COLD_COMMON_TRAJECTORY_BINDINGS')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');wanted={k:(not preflight and k in flags[:2])for k in flags}
    require(all(policy.get(k)is v for k,v in wanted.items()),'M5_SIDE_MEAN_COLD_EXACT_GLOBAL_TRAINING_FLAGS')
    for name,old_gate in policy.items():
        if name.startswith('native_')and name!=_V3_M5_SIDE_MEAN_COLD_STAGE and type(old_gate)is dict:
            require(all(k not in old_gate or old_gate[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and('remaining_invocations'not in old_gate or type(old_gate['remaining_invocations'])is int and old_gate['remaining_invocations']==0),'M5_SIDE_MEAN_COLD_OLD_ROUTES_CLOSED')
            grouped=old_gate.get('lane_gates',old_gate.get('phase_gates',{}));require(type(grouped)is dict,'M5_SIDE_MEAN_COLD_OLD_LANES_TYPED')
            for v in list(grouped.values())+([old_gate['aggregation_completion']]if'aggregation_completion'in old_gate else[]):require(type(v)is dict and type(v.get('remaining_invocations'))is int and v['remaining_invocations']==0 and all(v.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'M5_SIDE_MEAN_COLD_OLD_LANES_CLOSED')
    parent=policy.get(_V3_M5_SIDE_MEAN_COLD_STAGE,{});initial_gate=policy.get('native_v3_m5_side_mean_initial_20261128_001',{});backup_ref={'path':str(evidence/'V3_M5_SIDE_MEAN_INITIAL_FINAL_BACKUP_20261128_001.json'),'sha256':'96885938c4fa33825479b83777a2b69b012e8362b38f89472b7c55dfdec0e799'}
    require(initial_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and initial_gate.get('plan')==initial_ref and initial_gate.get('final_backup')==parent.get('initial_FINAL_backup')==plan.get('initial_final_backup')==backup_ref,'M5_SIDE_MEAN_COLD_INITIAL_FINAL_BACKUP_REF')
    backup=read(backup_ref);require(all(backup.get(k)is True for k in('F_FULLFSYNC','separate_mac_disk','independent_member_readback'))and type(backup.get('members_verified'))is int and backup['members_verified']==187 and backup.get('legacy_checkpoint_initializer_used')is False and backup.get('manifest',{}).get('sha256')==backup.get('manifest_sha256'),'M5_SIDE_MEAN_COLD_INITIAL_FINAL_BACKUP')
    manifest=read(backup['manifest']);members={(v['path'],v['sha256'])for v in manifest['files']};require(len(manifest['files'])==len(members)==187,'M5_SIDE_MEAN_COLD_INITIAL_FINAL_187_MEMBERS');coverage=[initial_ref,*basis.values(),result['claim'],result['report']['state_invariants'],*[{'path':str(repo/n),'sha256':d}for n,d in initial['source_owners'].items()]]
    require(all((v['path'],v['sha256'])in members for v in coverage),'M5_SIDE_MEAN_COLD_INITIAL_FINAL_COVERAGE')
    reference_path=repo/'configs/research'/(_V3_M5_SIDE_MEAN_COLD_NAME+'_REFERENCE.json')
    if lane=='reference':require(not plan.get('reference_plan')and not plan.get('parents')and not plan.get('reference_cursor1_receipt')and not plan.get('reference_cursor2_receipt')and not plan.get('reference_final_backup'),'M5_SIDE_MEAN_COLD_REFERENCE_HAS_NO_PARENT_WEIGHTS')
    else:
        parents=plan.get('parents',{}).get('reference',{});reference_ref=parents.get('plan',{});require(reference_ref.get('path')==str(reference_path)and plan.get('reference_plan')==reference_ref,'M5_SIDE_MEAN_COLD_OWN_REFERENCE_PATH');reference=read(reference_ref);rr=read(parents['result']);rt=read(parents['terminal']);rc=read(parents['claim']);
        require(reference.get('schema_version')==plan['schema_version']and reference.get('lane')=='reference'and reference.get('source_commit')==plan['source_commit']and same(reference.get('source_owners'),owners)and same(reference.get('model_contract'),plan['model_contract'])and same(reference.get('recipe'),plan['recipe'])and same(reference.get('physical_input_identity'),plan['physical_input_identity'])and same(reference.get('schedule'),schedule)and same(reference.get('metadata',{}).get('trajectory'),meta['trajectory']),'M5_SIDE_MEAN_COLD_AUTHENTIC_REFERENCE_TRAJECTORY_GENERATION')
        require(rr.get('status')=='COMPLETE_V3_M5_SIDE_MEAN_REFERENCE'and rr.get('error')is None and rr.get('plan')==rt.get('plan')==rc.get('plan')==reference_ref and rr.get('claim')==rt.get('claim')==parents['claim']and rt.get('result')==parents['result']and rt.get('status')=='COMPLETE'and rt.get('exit_code')==0 and rt.get('remaining_invocations')==rc.get('remaining_invocations')==0 and rt.get('relaunch_allowed')is rc.get('relaunch_allowed')is False and all(rr.get('bookends',{}).get(k)is True for k in ('plan','sources','inputs','policy','boots','HEAD'))and same(rr.get('report',{}).get('counts'),_native_v3_m5_side_mean_cold_limits('reference')),'M5_SIDE_MEAN_COLD_CLOSED_REFERENCE_COMPLETE')
        _native_v3_m5_side_mean_cold_parent_stopped(rc['process_identity']);require(parents.get('admitted_policy_snapshot')==rc.get('admitted_policy_snapshot'),'M5_SIDE_MEAN_COLD_REFERENCE_SNAPSHOT_REF')
        proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'};checkpoint_refs=[]
        for cursor in(1,2):
            key='reference_cursor'+str(cursor)+'_receipt';cref=plan.get(key);require(cref==rr['report']['checkpoint_receipts'][str(cursor)],'M5_SIDE_MEAN_COLD_AUTHENTIC_CURSOR_RECEIPT');cr=read(cref);require(type(cr.get('logical_cursor'))is int and cr['logical_cursor']==cursor and type(cr.get('optimizer_updates'))is int and cr['optimizer_updates']==cursor and cr.get('original_plan')==cr.get('execution_plan')==reference_ref and cr.get('producer_lane')=='reference'and cr.get('trajectory_sha256')==meta['trajectory'].get('contract_sha256')and type(cr.get('proof'))is dict and set(cr['proof'])==proof_keys and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)is not None for v in cr['proof'].values()),'M5_SIDE_MEAN_COLD_AUTHENTIC_CURSOR_PROOF');checkpoint_refs.extend([cref,cr['checkpoint']])
            require(inputs.get('m5_side_mean_cold_'+key)==cref,'M5_SIDE_MEAN_COLD_CURSOR_INPUT')
            if cursor==1:require(inputs.get('m5_side_mean_cold_reference_checkpoint')==cr['checkpoint'],'M5_SIDE_MEAN_COLD_ONLY_C1_INPUT')
            else:require(same(rr['report']['full_cursor2_proof'],cr['proof']),'M5_SIDE_MEAN_COLD_REFERENCE_C2_FULL10')
        other=parent.get('lane_gates',{}).get('reference',{});rbackup_ref=plan.get('reference_final_backup');require(other.get('status')=='CLOSED_CONSUMED_COMPLETE'and other.get('plan')==reference_ref and other.get('final_backup')==rbackup_ref and inputs.get('m5_side_mean_cold_reference_final_backup')==rbackup_ref,'M5_SIDE_MEAN_COLD_REFERENCE_FINAL_BACKUP_REF');rb=read(rbackup_ref)
        require(rb.get('run_id')==_V3_M5_SIDE_MEAN_COLD_NAME and rb.get('lane')=='reference'and rb.get('label')=='FINAL'and all(rb.get(k)is True for k in('F_FULLFSYNC','separate_mac_disk','independent_member_readback'))and rb.get('manifest',{}).get('sha256')==rb.get('manifest_sha256'),'M5_SIDE_MEAN_COLD_REFERENCE_FINAL_BACKUP');rm=read(rb['manifest']);rmembers={(v['path'],v['sha256'])for v in rm['files']};rcoverage=[reference_ref,parents['result'],parents['terminal'],parents['claim'],*checkpoint_refs,*[{'path':str(repo/n),'sha256':d}for n,d in owners.items()]];require(all((v['path'],v['sha256'])in rmembers for v in rcoverage),'M5_SIDE_MEAN_COLD_REFERENCE_FINAL_COVERAGE')
    gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_COLD_'+lane.upper(),'plan':binding,'lane':lane,'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False};gates=parent.get('lane_gates',{});own=gates.get(lane,{})
    require(parent.get('design')==design_ref and parent.get('source_preparation_authorized')is True and parent.get('active_lane')==(None if preflight else lane)and type(parent.get('remaining_invocations'))is int and parent['remaining_invocations']==int(not preflight)and all(parent.get(k)is(not preflight)for k in('execution_authorized','training_authorized','optimizer_authorized'))and all(parent.get(k)is False for k in('test_authorized','spending_authorized','relaunch_allowed')),'M5_SIDE_MEAN_COLD_PARENT_LANE_AUTHORITY')
    require(type(own)is dict and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','test_authorized','spending_authorized','relaunch_allowed'))and all(own.get(k)==v for k,v in gate.items()),'M5_SIDE_MEAN_COLD_EXACT_ONE_USE_GATE')
    for key,value in gates.items():
        if key!=lane:require(key in('reference','cold')and type(value)is dict and type(value.get('remaining_invocations'))is int and value['remaining_invocations']==0 and all(value.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed')),'M5_SIDE_MEAN_COLD_OTHER_LANE_CLOSED')
    if not preflight:
        snapshot=evidence/('V3_M5_SIDE_MEAN_COLD_'+lane.upper()+'_ADMITTED_POLICY_20261128_001.json');require(_native_v3_development_read(snapshot,hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_SIDE_MEAN_COLD_EXACT_ADMITTED_SNAPSHOT')
    return {'plan':binding,'lane':lane,'output_root':str(output),'preflight':preflight,'execution':plan['execution']}


def _native_v3_m5_side_mean_cold_environment(plan_sha256,lane):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_COLD';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,prefix+'_LANE':lane,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_SIDE_MEAN_COLD_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_SIDE_MEAN_COLD_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_COLD_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_cold_execution(*,plan_sha256,lane):
    bound=_native_v3_m5_side_mean_cold_bound_plan(plan_sha256,lane=lane);proof=_native_v3_m5_side_mean_cold_environment(plan_sha256,lane)
    return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_cold','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':False}

# END GX1 V3 M5 SIDE MEAN COLD GUARDS 20261128 001

# BEGIN GX1 V3 M5 SIDE MEAN FIT216 GUARDS 20261128 001
_V3_M5_SIDE_MEAN_FIT216_PARENT='f56f6d6feee954eec0e992eb0eed3d1621214e95'
_V3_M5_SIDE_MEAN_FIT216_NAME='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001'
_V3_M5_SIDE_MEAN_FIT216_STAGE=_V3_M5_SIDE_MEAN_FIT216_NAME.lower()
_V3_M5_SIDE_MEAN_FIT216_PROFILE='gx1_v3_m5_side_mean_fit216_trainer20g_v1'
_V3_M5_SIDE_MEAN_FIT216_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_COLD=false\nNATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256=\nNATIVE_V3_M5_SIDE_MEAN_COLD_LANE=\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_FIT216=false\nNATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN COLD ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_cold() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_cold_v1 \\\n    && "$4" == --v3-m5-side-mean-cold-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ && "$6" == --lane ]] || return 1\n  local suffix\n  case "$7" in reference) suffix=REFERENCE ;; cold) suffix=COLD ;; *) return 1 ;; esac\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001_${suffix}.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_cold() {\n  matches_bound_native_v3_m5_side_mean_cold "$@" || { echo \'FATAL: exact own M5 side-mean cold lane CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: M5 side-mean cold requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001_${7}"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: own cold lane output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_COLD=true\n  NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256="$5"\n  NATIVE_V3_M5_SIDE_MEAN_COLD_LANE="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN COLD ROUTE 20261128 001\n\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FIT216 ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_fit216() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_fit216_v1 \\\n    && "$4" == --v3-m5-side-mean-fit216-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_fit216() {\n  matches_bound_native_v3_m5_side_mean_fit216 "$@" || { echo \'FATAL: exact V3 M5 side mean FIT216 CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean FIT216 requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean FIT216 output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_FIT216=true\n  NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN FIT216 ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN COLD DISPATCH 20261128 001\n  local m5_side_mean_cold_arg\n  for m5_side_mean_cold_arg in "$@"; do\n    case "$m5_side_mean_cold_arg" in\n      --v3-m5-side-mean-cold-plan-sha256|--v3-m5-side-mean-cold-plan-sha256=*) configure_native_v3_m5_side_mean_cold "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN COLD DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FIT216 DISPATCH 20261128 001\n  local m5_side_mean_fit216_arg\n  for m5_side_mean_fit216_arg in "$@"; do\n    case "$m5_side_mean_fit216_arg" in\n      --v3-m5-side-mean-fit216-plan-sha256|--v3-m5-side-mean-fit216-plan-sha256=*) configure_native_v3_m5_side_mean_fit216 "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN FIT216 DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_COLD="$NATIVE_V3_M5_SIDE_MEAN_COLD" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_LANE="$NATIVE_V3_M5_SIDE_MEAN_COLD_LANE" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216="$NATIVE_V3_M5_SIDE_MEAN_FIT216" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256" \\\n'))


def _native_v3_m5_side_mean_fit216_without_additions(current):
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';text=current[name]
    begin='# BEGIN GX1 V3 M5 SIDE MEAN FIT216 GUARDS 20261128 001\n';end='# END GX1 V3 M5 SIDE MEAN FIT216 GUARDS 20261128 001\n\n'
    require(text.count(begin)==text.count(end)==1,'ONE_M5_SIDE_MEAN_FIT216_BLOCK');first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_m5_side_mean_fit216_without_additions(current)\n';require(text.count(hook)==1,'ONE_M5_SIDE_MEAN_FIT216_HOOK');current[name]=text.replace(hook,'',1)
    shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_SIDE_MEAN_FIT216_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_M5_SIDE_MEAN_FIT216_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def _native_v3_m5_side_mean_fit216_source_reference():
    repo=Path(__file__).resolve().parents[2];binding={'path':str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001_COLD.json'),'sha256':'cfe9c15b6f47c171882ce903a92c89ce6da6378c593b581e28b4979d7905f72a'}
    return binding,_native_v3_development_read(binding['path'],binding['sha256'])


def native_v3_m5_side_mean_fit216_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_SIDE_MEAN_FIT216_PARENT):
    import hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    require(producer_commit==_V3_M5_SIDE_MEAN_FIT216_PARENT,'M5_SIDE_MEAN_FIT216_BRIDGE_PARENT');before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names};original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()}
    require(producer_hashes==original,'M5_SIDE_MEAN_FIT216_BRIDGE_HASHES');current={n:(repo/n).read_text()for n in names};require(_native_v3_m5_side_mean_fit216_without_additions(current)==before,'M5_SIDE_MEAN_FIT216_OLD_GUARDS_BYTE_EXACT')
    binding,source=_native_v3_m5_side_mean_fit216_source_reference();owners=source['source_owners'];proof={};require(type(owners)is dict and len(owners)==110 and set(names)<=set(owners),'M5_SIDE_MEAN_FIT216_AUTHENTIC_110_SOURCE_OWNERS')
    for name,digest in owners.items():
        path=repo/name;old=subprocess.check_output(['git','show',producer_commit+':'+name],cwd=repo);require(hashlib.sha256(old).hexdigest()==digest and path.is_file()and not path.is_symlink()and path.resolve()==path,'M5_SIDE_MEAN_FIT216_SOURCE_REFERENCE_IDENTITY');require(name in names or path.read_bytes()==old,'M5_SIDE_MEAN_FIT216_OLD_NUMERICAL_BYTES');proof[name]=digest
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'source_reference_plan':binding,'old_110_source_owners_byte_unchanged':proof,'new_lane_requires_separate_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(current[n].encode()).hexdigest()}for n in names}}


def _native_v3_m5_side_mean_fit216_limits():
    return {'CONTROL_VAL_TEST_rows': 0, 'autograd_calls': 0, 'backbone_forwards': 297, 'backward_calls': 216, 'checkpoint_loads': 0, 'checkpoint_prepublication_loads': 1, 'checkpoint_readbacks': 1, 'checkpoint_receipt_writes': 1, 'checkpoint_writes': 1, 'feature_cache_payload_loads': 1, 'logit_archive_readbacks': 1, 'logit_archive_writes': 1, 'model_constructions': 1, 'model_forwards': 297, 'model_restores': 0, 'normalization_fits': 0, 'observer_records': 216, 'optimizer_constructions': 1, 'optimizer_steps': 216, 'prior_fits': 0, 'readout_forwards': 297, 'scoring_forwards': 81, 'skipped_batches': 0, 'target_archive_loads': 1, 'truth_fields_decoded': 14}


def _native_v3_m5_side_mean_fit216_bound_plan(plan_sha256):
    import hashlib,json,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(binding):return _native_v3_development_read(binding['path'],binding['sha256'])
    def backup(binding,required,owners,run_id=None,lane=None,label='FINAL'):
        value=read(binding);require(all(value.get(k)is True for k in('F_FULLFSYNC','separate_mac_disk','independent_member_readback'))and value.get('manifest',{}).get('sha256')==value.get('manifest_sha256')and(run_id is None or value.get('run_id')==run_id)and(lane is None or value.get('lane')==lane)and value.get('label',label)==label,'M5_SIDE_MEAN_FIT216_PHYSICAL_BACKUP');manifest=read(value['manifest']);files=manifest.get('files',[]);members={(v['path'],v['sha256'])for v in files};require(type(value.get('members_verified'))is int and value['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required+[{'path':str(repo/n),'sha256':d}for n,d in owners.items()]),'M5_SIDE_MEAN_FIT216_BACKUP_COVERAGE');return value
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'M5_SIDE_MEAN_FIT216_SHA')
    preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-side-mean-fit216-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_fit216_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'M5_SIDE_MEAN_FIT216_EXACT_ARGV')
    path=repo/'configs/research'/(_V3_M5_SIDE_MEAN_FIT216_NAME+'.json');binding={'path':str(path),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/_V3_M5_SIDE_MEAN_FIT216_NAME
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_fit216_plan_v1'and plan.get('stage')==_V3_M5_SIDE_MEAN_FIT216_STAGE and 'lane'not in plan and plan.get('output_root')==str(output),'M5_SIDE_MEAN_FIT216_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'M5_SIDE_MEAN_FIT216_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()and same(plan.get('execution'),_native_v3_development_execution('warm'))and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_FIT216_PROFILE,'M5_SIDE_MEAN_FIT216_EXACT_SOURCE_EXECUTION')
    evidence=Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';design_ref={'path':str(evidence/'V3_M5_SIDE_MEAN_FIT216_DESIGN_20261128_001.json'),'sha256':'36927ed5aebb7bc7552b8ac9662332fabf13b5392319ad119b2128ab13ef9897'}
    require(plan.get('design')==design_ref,'M5_SIDE_MEAN_FIT216_EXACT_DESIGN');design=read(design_ref);basis=design['basis'];source_ref,source=_native_v3_m5_side_mean_fit216_source_reference()
    require(design.get('schema_version')=='gx1_m5_side_mean_fit216_design_v1'and design.get('experiment_id')==_V3_M5_SIDE_MEAN_FIT216_NAME and design.get('stage')==_V3_M5_SIDE_MEAN_FIT216_STAGE and design['source']['parent_plan']==plan.get('source_reference_plan')==source_ref and design['source']['parent_code_commit']==source['source_commit']==_V3_M5_SIDE_MEAN_FIT216_PARENT,'M5_SIDE_MEAN_FIT216_AUTHENTIC_SOURCE_GENERATION')
    require(same(plan.get('scope'),design['scope'])and same(plan['execution'],design['execution'])and design.get('training_objective')=='M5_side_mean'and design.get('backbone_gradient_policy','MISSING')is None,'M5_SIDE_MEAN_FIT216_DESIGN_SCOPE')
    initial_ref=basis['own_INITIAL_plan'];initial=read(initial_ref);receipt=read(basis['own_INITIAL_receipt']);meta=plan.get('metadata',{})
    require(plan.get('initial_plan')==initial_ref and plan.get('initial_receipt')==basis['own_INITIAL_receipt']and same(plan.get('initial_reference'),receipt)and plan.get('initial_score')==basis['own_INITIAL_cohort_score']and plan.get('initial_final_backup')==basis['own_INITIAL_final_backup'],'M5_SIDE_MEAN_FIT216_OWN_INITIAL_REFS')
    require(receipt.get('schema_version')=='gx1_native_provider_hlc_fresh_initial_checkpoint_v1'and receipt.get('initial_only')is True and type(receipt.get('optimizer_updates'))is int and receipt['optimizer_updates']==0 and receipt.get('plan')==initial_ref and receipt.get('model_state_sha256')==design['fresh_initial']['factory_model_state_sha256']and receipt.get('rng_sha256')==design['fresh_initial']['factory_RNG_sha256']and receipt.get('model_contract_sha256')==design['model_contract']['contract_sha256']and same(receipt.get('physical_input_identity'),design['physical_input_identity']),'M5_SIDE_MEAN_FIT216_FRESH_FACTORY_IDENTITY')
    require(type(meta)is dict and set(meta)=={'initial_plan','initial_receipt','trajectory','runtime','target_contract'}and meta['initial_plan']==initial_ref and same(meta['initial_receipt'],receipt)and same(meta['target_contract'],initial['physical_metadata']['target_contract']),'M5_SIDE_MEAN_FIT216_THIN_METADATA')
    physical=dict(initial['physical_metadata']);physical['runtime']=meta['runtime'];require(same(plan.get('physical_metadata'),physical)and meta['runtime'].get('source_commit')==plan['source_commit'],'M5_SIDE_MEAN_FIT216_PHYSICAL_METADATA')
    require(same(plan.get('model_contract'),design['model_contract'])and same(plan['model_contract'],initial['model_contract'])and same(plan.get('physical_input_identity'),design['physical_input_identity'])and same(plan['physical_input_identity'],initial['physical_input_identity'])and plan.get('training_objective')=='M5_side_mean'and plan.get('backbone_gradient_policy','MISSING')is None and same(plan.get('recipe'),design['recipe'])and same(plan['recipe'],initial['training_recipe'])and same(plan.get('training_objective_contract'),initial['training_objective_contract'])and same(plan.get('legacy_prior_and_score_objective_contract'),initial['legacy_prior_and_score_objective_contract'])and same(plan.get('selection'),initial['selection']),'M5_SIDE_MEAN_FIT216_CANDIDATE_B96_RECIPE')
    schedule=plan.get('schedule',{});frozen=design['schedule'];require(same(schedule,initial['schedule'])and all(same(schedule.get(k),frozen[k])for k in('contract_sha256','rows','batch_rows','passes','logical_batches','optimizer_updates','drop_last'))and type(schedule.get('batches_per_pass'))is int and schedule['batches_per_pass']==216,'M5_SIDE_MEAN_FIT216_ORIGINAL_FIRST_PASS_SCHEDULE')
    takes=schedule['cohort_takes'];rows=schedule['logical_step_rows'];flat=[x for take in takes for x in take];require(len(takes)==len(rows)==len(schedule['update_flags'])==len(schedule['cohort_take_state_sha256_by_logical_batch'])==216 and all(type(n)is int and n==len(take)for n,take in zip(rows,takes))and all(v is True for v in schedule['update_flags'])and[i for i,n in enumerate(rows)if n!=96]==frozen['short_batch_indices']==[111]and rows[111]==frozen['short_batch_rows']==87 and rows[-1]==frozen['final_batch_rows']==96 and all(type(x)is int for x in flat)and len(flat)==len(set(flat))==20727 and sorted(flat)==list(range(20727))and all(all(a<b for a,b in zip(take,take[1:]))for take in takes),'M5_SIDE_MEAN_FIT216_EXACT_ONE_PASS_MEMBERSHIP')
    require(type(plan.get('starting_cursor'))is int and plan['starting_cursor']==0 and type(plan.get('ending_cursor'))is int and plan['ending_cursor']==216 and same(plan.get('checkpoint_cursors'),[216])and plan.get('observer_enabled')is True and plan.get('actual_phase')=='FINAL216'and plan.get('numeric_owner_phase')=='PASS1'and same(plan.get('limits'),_native_v3_m5_side_mean_fit216_limits())and same(plan['limits'],design['limits']),'M5_SIDE_MEAN_FIT216_EXACT_25_LIMITS_PHASE')
    require(plan.get('matched_original_PASS1')==design['scoring']['evaluation']['reference_original_same_budget_PASS1'],'M5_SIDE_MEAN_FIT216_MATCHED_BUDGET_PASS1');old_score=read(plan['matched_original_PASS1']);require(old_score.get('phase')=='PASS1'and type(old_score.get('rows'))is int and old_score['rows']==20727,'M5_SIDE_MEAN_FIT216_ORIGINAL_PASS1_SCORE')
    inputs=plan.get('inputs');require(type(inputs)is dict and all(inputs.get(k)==v for k,v in source['inputs'].items())and all(k in source['inputs']or k.startswith('m5_side_mean_fit216_')for k in inputs)and inputs.get('m5_side_mean_fit216_design')==design_ref and inputs.get('m5_side_mean_fit216_original_PASS1')==plan['matched_original_PASS1'],'M5_SIDE_MEAN_FIT216_INPUT_ROLES')
    for key,value in basis.items():require(inputs.get('m5_side_mean_fit216_'+key)==value,'M5_SIDE_MEAN_FIT216_BASIS_REFS')
    owners=plan.get('source_owners');new={'gx1/audit/native_future_state_m5_side_mean_fit216_v1.py','tests/test_native_m5_side_mean_fit216_v1.py','tests/test_native_m5_side_mean_fit216_guard_v1.py'};guards={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    require(type(owners)is dict and set(owners)==set(source['source_owners'])|new and len(owners)==113,'M5_SIDE_MEAN_FIT216_EXACT_113_OWNERS')
    for owner,digest in owners.items():
        p=repo/owner;require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts and p.is_file()and not p.is_symlink()and p.resolve()==p and type(digest)is str and re.fullmatch('[0-9a-f]{64}',digest)is not None and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'M5_SIDE_MEAN_FIT216_SOURCE_SHA')
        if owner not in new|guards:require(digest==source['source_owners'][owner],'M5_SIDE_MEAN_FIT216_OLD_NUMERICAL_SHA')
    bridge=plan.get('guard_source_bridge',{});hashes={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()};require(bridge==native_v3_m5_side_mean_fit216_guard_source_bridge(hashes,producer_commit=bridge.get('producer_commit')),'M5_SIDE_MEAN_FIT216_ADDITIVE_BRIDGE')
    trajectory=meta['trajectory'];require(trajectory.get('schema_version')=='gx1_v3_m5_side_mean_fit216_trajectory_v1'and trajectory.get('design')==design_ref and trajectory.get('initial_plan')==initial_ref and trajectory.get('initial_receipt')==basis['own_INITIAL_receipt']and trajectory.get('initial_cohort_score')==basis['own_INITIAL_cohort_score']and trajectory.get('training_objective')=='M5_side_mean'and same(trajectory.get('model_contract'),plan['model_contract'])and same(trajectory.get('physical_input_identity'),plan['physical_input_identity'])and same(trajectory.get('recipe'),plan['recipe'])and same(trajectory.get('schedule'),schedule)and same(trajectory.get('source_owners'),owners)and same(trajectory.get('runtime_compatibility'),{k:meta['runtime'][k]for k in('gpu','library_versions')}),'M5_SIDE_MEAN_FIT216_TRAJECTORY_BINDINGS')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');wanted={k:(not preflight and k in flags[:2])for k in flags};require(all(policy.get(k)is v for k,v in wanted.items()),'M5_SIDE_MEAN_FIT216_EXACT_GLOBAL_FLAGS')
    for name,old_gate in policy.items():
        if name.startswith('native_')and name!=_V3_M5_SIDE_MEAN_FIT216_STAGE and type(old_gate)is dict:
            require(all(k not in old_gate or old_gate[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and('remaining_invocations'not in old_gate or type(old_gate['remaining_invocations'])is int and old_gate['remaining_invocations']==0),'M5_SIDE_MEAN_FIT216_OLD_ROUTES_CLOSED')
            grouped=old_gate.get('lane_gates',old_gate.get('phase_gates',{}));require(type(grouped)is dict,'M5_SIDE_MEAN_FIT216_OLD_LANES_TYPED')
            for v in list(grouped.values())+([old_gate['aggregation_completion']]if'aggregation_completion'in old_gate else[]):require(type(v)is dict and type(v.get('remaining_invocations'))is int and v['remaining_invocations']==0 and all(v.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in v or v['optimizer_authorized']is False),'M5_SIDE_MEAN_FIT216_OLD_LANES_CLOSED')
    parent=policy.get(_V3_M5_SIDE_MEAN_FIT216_STAGE,{});cold_gate=policy.get(_V3_M5_SIDE_MEAN_COLD_STAGE,{});require(cold_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and cold_gate.get('final_binding')==basis['cold_final_binding'],'M5_SIDE_MEAN_FIT216_COLD_CLOSED_BINDING');final=read(basis['cold_final_binding']);review=read(basis['cold_actual_review'])
    require(final.get('status')==review.get('status')=='PASS'and final.get('reference_final_backup')==basis['cold_reference_final_backup']and final.get('cold_final_backup')==basis['cold_replay_final_backup']and final.get('source_qualification')==basis['cold_source_qualification']and all(final.get(k)is True for k in('all10_equal','all110_source_and_own_terminal_checkpoint_files_covered','technical_weights_never_MAIN_initializer'))and all(review.get(k)is True for k in('all10_CURSOR2_equal','observer_OFF_ON_all10_equal','restored_authentic_reference_CURSOR1','same_trajectory','all625TRAIN_modes_60NP_gradNone_unchanged')),'M5_SIDE_MEAN_FIT216_COLD_REPLAY_QUALIFIED')
    proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'};proofs=[];initial_gate=policy.get('native_v3_m5_side_mean_initial_20261128_001',{});require(initial_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and initial_gate.get('plan')==initial_ref and initial_gate.get('final_backup')==basis['own_INITIAL_final_backup'],'M5_SIDE_MEAN_FIT216_INITIAL_CLOSED_BACKUP');backup(basis['own_INITIAL_final_backup'],[initial_ref,basis['own_INITIAL_receipt'],receipt['checkpoint'],basis['own_INITIAL_cohort_score']],initial['source_owners'])
    for lane,role in(('reference','cold_reference'),('cold','cold_replay')):
        acceptance=read(basis[role+'_acceptance']);pr=read(acceptance['result']);pt=read(acceptance['terminal']);pc=read(acceptance['claim']);pref=basis[role+'_plan'];pp=read(pref);g=cold_gate.get('lane_gates',{}).get(lane,{})
        require(acceptance.get('status')==pt.get('status')=='COMPLETE'and all(acceptance.get(k)is True for k in('actual_process_gone','all_bookends_pass','hardware_guard_accepted'))and pt.get('exit_code')==0 and pr.get('status')==('COMPLETE_V3_M5_SIDE_MEAN_REFERENCE'if lane=='reference'else'COMPLETE_V3_M5_SIDE_MEAN_COLD')and pr.get('error')is None and acceptance.get('plan')==pr.get('plan')==pt.get('plan')==pc.get('plan')==pref and acceptance.get('result')==pt.get('result')and acceptance.get('claim')==pr.get('claim')==pt.get('claim')and pt.get('remaining_invocations')==pc.get('remaining_invocations')==0 and pt.get('relaunch_allowed')is pc.get('relaunch_allowed')is False and set(pr.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in pr['bookends'].values())and same(pr.get('report',{}).get('counts'),_native_v3_m5_side_mean_cold_limits(lane))and same(pp.get('source_owners'),source['source_owners'])and pp.get('source_commit')==_V3_M5_SIDE_MEAN_FIT216_PARENT and same(pp.get('model_contract'),plan['model_contract'])and g.get('status')=='CLOSED_CONSUMED_COMPLETE'and g.get('plan')==pref and g.get('final_backup')==basis[role+'_final_backup'],'M5_SIDE_MEAN_FIT216_AUTHENTIC_CLOSED_COLD_LANE');_native_v3_m5_side_mean_cold_parent_stopped(pc['process_identity'])
        report=pr['report'];state=read(report['state_invariants']);proof=report['full_cursor2_proof'];require(type(proof)is dict and set(proof)==proof_keys and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)is not None for v in proof.values())and state.get('status')=='PASS'and same(state.get('final_full10_proof'),proof)and state.get('model_optimizer_RNG_reloaded_as_cleanup')is False,'M5_SIDE_MEAN_FIT216_FULL10_COLD_STATE');proofs.append(proof);cprefs=[]
        for cursor,cref in report['checkpoint_receipts'].items():
            cr=read(cref);require(cursor in(('1','2')if lane=='reference'else('2',))and type(cr.get('logical_cursor'))is int and cr['logical_cursor']==int(cursor)and type(cr.get('optimizer_updates'))is int and cr['optimizer_updates']==int(cursor)and cr.get('original_plan')==basis['cold_reference_plan']and cr.get('execution_plan')==pref and cr.get('producer_lane')==lane and cr.get('trajectory_sha256')==pp['metadata']['trajectory']['contract_sha256'],'M5_SIDE_MEAN_FIT216_COLD_CURSOR_LINEAGE');cprefs.extend([cref,cr['checkpoint']])
            if cursor=='2':require(same(cr.get('proof'),proof),'M5_SIDE_MEAN_FIT216_COLD_CURSOR2_PROOF')
        require(set(report['checkpoint_receipts'])==({'1','2'}if lane=='reference'else{'2'}),'M5_SIDE_MEAN_FIT216_COLD_RECEIPTS_COMPLETE');backup(basis[role+'_final_backup'],[pref,acceptance['result'],acceptance['terminal'],acceptance['claim'],*cprefs],pp['source_owners'],_V3_M5_SIDE_MEAN_COLD_NAME,lane)
    require(same(*proofs),'M5_SIDE_MEAN_FIT216_COLD_ALL10_EQUAL')
    gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FIT216','plan':binding,'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}
    require(parent.get('design')==design_ref and parent.get('source_preparation_authorized')is True and type(parent.get('remaining_invocations'))is int and all(type(parent.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(parent.get(k)==v for k,v in gate.items()),'M5_SIDE_MEAN_FIT216_EXACT_ONE_USE_GATE')
    if not preflight:
        snapshot=evidence/'V3_M5_SIDE_MEAN_FIT216_ADMITTED_POLICY_20261128_001.json';require(_native_v3_development_read(snapshot,hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_SIDE_MEAN_FIT216_EXACT_ADMITTED_SNAPSHOT');require(type(parent.get('source_qualification'))is dict and type(parent.get('preflight'))is dict,'M5_SIDE_MEAN_FIT216_SOURCE_PREFLIGHT_REFS');backup(parent['source_backup'],[binding,design_ref,parent['source_qualification'],parent['preflight']],owners,_V3_M5_SIDE_MEAN_FIT216_NAME,label='SOURCE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution']}


def _native_v3_m5_side_mean_fit216_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_SIDE_MEAN_FIT216_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_SIDE_MEAN_FIT216_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_FIT216_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_fit216_execution(*,plan_sha256):
    bound=_native_v3_m5_side_mean_fit216_bound_plan(plan_sha256);proof=_native_v3_m5_side_mean_fit216_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_fit216','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':False}

# END GX1 V3 M5 SIDE MEAN FIT216 GUARDS 20261128 001

# BEGIN GX1 V3 M5 SIDE MEAN FIT216 RECOVERY GUARDS 20261128 002
_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT='99f98f43c220f7ec7e29648cbfbff3df3db7a48a'
_V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003'
_V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE=_V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME.lower()
_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PROFILE='gx1_v3_m5_side_mean_fit216_recovery_trainer20g_v1'
_V3_M5_SIDE_MEAN_FIT216_RECOVERY_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_FIT216=false\nNATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256=\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY=false\nNATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FIT216 ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_fit216() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_fit216_v1 \\\n    && "$4" == --v3-m5-side-mean-fit216-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_fit216() {\n  matches_bound_native_v3_m5_side_mean_fit216 "$@" || { echo \'FATAL: exact V3 M5 side mean FIT216 CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean FIT216 requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean FIT216 output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_FIT216=true\n  NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN FIT216 ROUTE 20261128 001\n\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FIT216 RECOVERY ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_fit216_recovery() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_fit216_recovery_v1 \\\n    && "$4" == --v3-m5-side-mean-fit216-recovery-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_fit216_recovery() {\n  matches_bound_native_v3_m5_side_mean_fit216_recovery "$@" || { echo \'FATAL: exact V3 M5 side mean FIT216 CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean FIT216 requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean FIT216 output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY=true\n  NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN FIT216 RECOVERY ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FIT216 DISPATCH 20261128 001\n  local m5_side_mean_fit216_arg\n  for m5_side_mean_fit216_arg in "$@"; do\n    case "$m5_side_mean_fit216_arg" in\n      --v3-m5-side-mean-fit216-plan-sha256|--v3-m5-side-mean-fit216-plan-sha256=*) configure_native_v3_m5_side_mean_fit216 "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN FIT216 DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FIT216 RECOVERY DISPATCH 20261128 001\n  local m5_side_mean_fit216_recovery_arg\n  for m5_side_mean_fit216_recovery_arg in "$@"; do\n    case "$m5_side_mean_fit216_recovery_arg" in\n      --v3-m5-side-mean-fit216-recovery-plan-sha256|--v3-m5-side-mean-fit216-recovery-plan-sha256=*) configure_native_v3_m5_side_mean_fit216_recovery "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN FIT216 RECOVERY DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216="$NATIVE_V3_M5_SIDE_MEAN_FIT216" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY="$NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PLAN_SHA256" \\\n'))


def _native_v3_m5_side_mean_fit216_recovery_without_additions(current):
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';text=current[name]
    begin='# BEGIN GX1 V3 M5 SIDE MEAN FIT216 RECOVERY GUARDS 20261128 002\n';end='# END GX1 V3 M5 SIDE MEAN FIT216 RECOVERY GUARDS 20261128 002\n\n'
    require(text.count(begin)==text.count(end)==1,'ONE_M5_SIDE_MEAN_FIT216_RECOVERY_BLOCK');first,tail=text.split(begin);_,last=tail.split(end);text=first+last
    hook='    current=_native_v3_m5_side_mean_fit216_recovery_without_additions(current)\n';require(text.count(hook)==1,'ONE_M5_SIDE_MEAN_FIT216_RECOVERY_HOOK');current[name]=text.replace(hook,'',1)
    shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_SIDE_MEAN_FIT216_RECOVERY_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_M5_SIDE_MEAN_FIT216_RECOVERY_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def _native_v3_m5_side_mean_fit216_recovery_source_reference():
    repo=Path(__file__).resolve().parents[2];binding={'path':str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001.json'),'sha256':'5182a1f8e5f0d1d6aeebe02a01276d2a213122755732a66864021066b4dbbe6a'}
    return binding,_native_v3_development_read(binding['path'],binding['sha256'])


def _native_v3_m5_side_mean_fit216_recovery_engine_projection(text):
    require=_native_v3_development_require;signature='def physical(plan,binding,root,live,*,pre_eval_checkpoint=None):';fragment='\n        # BEGIN GX1 M5 FIT216 PRE EVAL CHECKPOINT 20261128\n        if pre_eval_checkpoint is not None:pre_eval_checkpoint(model=model,optimizer=optimizer,make_checkpoint=make,counts=counts,step_boundaries=boundaries,observations=observations,stream_binding=stream_ref)\n        # END GX1 M5 FIT216 PRE EVAL CHECKPOINT 20261128\n        '
    require(text.count(signature)==text.count(fragment)==1,'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_ENGINE_HOOK');return text.replace(signature,'def physical(plan,binding,root,live):',1).replace(fragment,'',1)


def native_v3_m5_side_mean_fit216_recovery_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT):
    import ast,hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh');engine='gx1/audit/native_future_state_m5_side_mean_fit216_v1.py'
    require(producer_commit==_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT,'M5_SIDE_MEAN_FIT216_RECOVERY_BRIDGE_PARENT');before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo).decode()for n in names};original={n:hashlib.sha256(v.encode()).hexdigest()for n,v in before.items()};original[engine]=hashlib.sha256(subprocess.check_output(['git','show',producer_commit+':'+engine],cwd=repo)).hexdigest()
    require(producer_hashes==original,'M5_SIDE_MEAN_FIT216_RECOVERY_BRIDGE_HASHES');current={n:(repo/n).read_text()for n in names};require(_native_v3_m5_side_mean_fit216_recovery_without_additions(current)==before,'M5_SIDE_MEAN_FIT216_RECOVERY_OLD_GUARDS_BYTE_EXACT')
    binding,source=_native_v3_m5_side_mean_fit216_recovery_source_reference();owners=source['source_owners'];proof={};require(type(owners)is dict and len(owners)==113 and set(names)|{engine}<=set(owners),'M5_SIDE_MEAN_FIT216_RECOVERY_AUTHENTIC_113_SOURCE_OWNERS');projection=None
    for name,digest in owners.items():
        path=repo/name;old=subprocess.check_output(['git','show',producer_commit+':'+name],cwd=repo);require(hashlib.sha256(old).hexdigest()==digest and path.is_file()and not path.is_symlink()and path.resolve()==path,'M5_SIDE_MEAN_FIT216_RECOVERY_SOURCE_REFERENCE_IDENTITY')
        if name==engine:
            now=path.read_text();projected=_native_v3_m5_side_mean_fit216_recovery_engine_projection(now);require(projected.encode()==old and ast.dump(ast.parse(projected),include_attributes=False)==ast.dump(ast.parse(old.decode()),include_attributes=False),'M5_SIDE_MEAN_FIT216_RECOVERY_ENGINE_RAW_AST_REVERSION');projection={'path':engine,'original_sha256':digest,'current_sha256':hashlib.sha256(now.encode()).hexdigest(),'raw_reversion_exact':True,'AST_reversion_exact':True}
        elif name not in names:require(path.read_bytes()==old,'M5_SIDE_MEAN_FIT216_RECOVERY_OLD_NUMERICAL_BYTES');proof[name]=digest
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'source_reference_plan':binding,'old_113_source_owner_reference_sha256':dict(owners),'old_110_source_owners_byte_unchanged':proof,'engine_hook_projection':projection,'new_lane_requires_separate_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256((repo/n).read_bytes()).hexdigest()}for n in(*names,engine)}}


def _native_v3_m5_side_mean_fit216_recovery_limits():
    return {'CONTROL_VAL_TEST_rows': 0, 'autograd_calls': 0, 'backbone_forwards': 297, 'backward_calls': 216, 'checkpoint_loads': 0, 'checkpoint_prepublication_loads': 2, 'checkpoint_readbacks': 2, 'checkpoint_receipt_writes': 2, 'checkpoint_writes': 2, 'feature_cache_payload_loads': 1, 'logit_archive_readbacks': 1, 'logit_archive_writes': 1, 'model_constructions': 1, 'model_forwards': 297, 'model_restores': 0, 'normalization_fits': 0, 'observer_records': 216, 'optimizer_constructions': 1, 'optimizer_steps': 216, 'prior_fits': 0, 'readout_forwards': 297, 'scoring_forwards': 81, 'skipped_batches': 0, 'target_archive_loads': 1, 'truth_fields_decoded': 14}


def _native_v3_m5_side_mean_fit216_recovery_bound_plan(plan_sha256):
    import hashlib,json,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(binding):return _native_v3_development_read(binding['path'],binding['sha256'])
    def backup(binding,required,owners,run_id=None,lane=None,label='FINAL'):
        value=read(binding);require(all(value.get(k)is True for k in('F_FULLFSYNC','separate_mac_disk','independent_member_readback'))and value.get('manifest',{}).get('sha256')==value.get('manifest_sha256')and(run_id is None or value.get('run_id')==run_id)and(lane is None or value.get('lane')==lane)and value.get('label',label)==label,'M5_SIDE_MEAN_FIT216_RECOVERY_PHYSICAL_BACKUP');manifest=read(value['manifest']);files=manifest.get('files',[]);members={(v['path'],v['sha256'])for v in files};require(type(value.get('members_verified'))is int and value['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required+[{'path':str(repo/n),'sha256':d}for n,d in owners.items()]),'M5_SIDE_MEAN_FIT216_RECOVERY_BACKUP_COVERAGE');return value
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'M5_SIDE_MEAN_FIT216_RECOVERY_SHA')
    preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-side-mean-fit216-recovery-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_fit216_recovery_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_ARGV')
    path=repo/'configs/research'/(_V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME+'.json');binding={'path':str(path),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/_V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_fit216_recovery_plan_v1'and plan.get('stage')==_V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE and 'lane'not in plan and plan.get('output_root')==str(output),'M5_SIDE_MEAN_FIT216_RECOVERY_PLAN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'M5_SIDE_MEAN_FIT216_RECOVERY_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()and same(plan.get('execution'),_native_v3_development_execution('warm'))and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PROFILE,'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_SOURCE_EXECUTION')
    evidence=Path('/home/andre2/GX1_RUNS')/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';design_ref={'path':str(evidence/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_DESIGN_20261128_003.json'),'sha256':'47e69fdad94a9cb1bd83b451e5eb0d134bb7c7d65e8f4a01a10f51b3aa06fd95'}
    require(plan.get('design')==design_ref,'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_DESIGN');design=read(design_ref);basis=design['basis'];source_ref,source=_native_v3_m5_side_mean_fit216_recovery_source_reference();cold_source=read(source['source_reference_plan'])
    require(design.get('schema_version')=='gx1_m5_side_mean_fit216_recovery_design_v1'and design.get('experiment_id')==_V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME and design.get('stage')==_V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE and design['source']['parent_plan']==plan.get('source_reference_plan')==source_ref and design['source']['parent_code_commit']==source['source_commit']==_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT,'M5_SIDE_MEAN_FIT216_RECOVERY_AUTHENTIC_SOURCE_GENERATION')
    require(same(plan.get('scope'),design['scope'])and same(plan['execution'],design['execution'])and design.get('training_objective')=='M5_side_mean'and design.get('backbone_gradient_policy','MISSING')is None,'M5_SIDE_MEAN_FIT216_RECOVERY_DESIGN_SCOPE')
    initial_ref=basis['own_INITIAL_plan'];initial=read(initial_ref);receipt=read(basis['own_INITIAL_receipt']);meta=plan.get('metadata',{})
    require(plan.get('initial_plan')==initial_ref and plan.get('initial_receipt')==basis['own_INITIAL_receipt']and same(plan.get('initial_reference'),receipt)and plan.get('initial_score')==basis['own_INITIAL_cohort_score']and plan.get('initial_final_backup')==basis['own_INITIAL_final_backup'],'M5_SIDE_MEAN_FIT216_RECOVERY_OWN_INITIAL_REFS')
    require(receipt.get('schema_version')=='gx1_native_provider_hlc_fresh_initial_checkpoint_v1'and receipt.get('initial_only')is True and type(receipt.get('optimizer_updates'))is int and receipt['optimizer_updates']==0 and receipt.get('plan')==initial_ref and receipt.get('model_state_sha256')==design['fresh_initial']['factory_model_state_sha256']and receipt.get('rng_sha256')==design['fresh_initial']['factory_RNG_sha256']and receipt.get('model_contract_sha256')==design['model_contract']['contract_sha256']and same(receipt.get('physical_input_identity'),design['physical_input_identity']),'M5_SIDE_MEAN_FIT216_RECOVERY_FRESH_FACTORY_IDENTITY')
    require(type(meta)is dict and set(meta)=={'initial_plan','initial_receipt','trajectory','runtime','target_contract'}and meta['initial_plan']==initial_ref and same(meta['initial_receipt'],receipt)and same(meta['target_contract'],initial['physical_metadata']['target_contract']),'M5_SIDE_MEAN_FIT216_RECOVERY_THIN_METADATA')
    physical=dict(initial['physical_metadata']);physical['runtime']=meta['runtime'];require(same(plan.get('physical_metadata'),physical)and meta['runtime'].get('source_commit')==plan['source_commit'],'M5_SIDE_MEAN_FIT216_RECOVERY_PHYSICAL_METADATA')
    require(same(plan.get('model_contract'),design['model_contract'])and same(plan['model_contract'],initial['model_contract'])and same(plan.get('physical_input_identity'),design['physical_input_identity'])and same(plan['physical_input_identity'],initial['physical_input_identity'])and plan.get('training_objective')=='M5_side_mean'and plan.get('backbone_gradient_policy','MISSING')is None and same(plan.get('recipe'),design['recipe'])and same(plan['recipe'],initial['training_recipe'])and same(plan.get('training_objective_contract'),initial['training_objective_contract'])and same(plan.get('legacy_prior_and_score_objective_contract'),initial['legacy_prior_and_score_objective_contract'])and same(plan.get('selection'),initial['selection']),'M5_SIDE_MEAN_FIT216_RECOVERY_CANDIDATE_B96_RECIPE')
    schedule=plan.get('schedule',{});frozen=design['schedule'];require(same(schedule,initial['schedule'])and all(same(schedule.get(k),frozen[k])for k in('contract_sha256','rows','batch_rows','passes','logical_batches','optimizer_updates','drop_last'))and type(schedule.get('batches_per_pass'))is int and schedule['batches_per_pass']==216,'M5_SIDE_MEAN_FIT216_RECOVERY_ORIGINAL_FIRST_PASS_SCHEDULE')
    takes=schedule['cohort_takes'];rows=schedule['logical_step_rows'];flat=[x for take in takes for x in take];require(len(takes)==len(rows)==len(schedule['update_flags'])==len(schedule['cohort_take_state_sha256_by_logical_batch'])==216 and all(type(n)is int and n==len(take)for n,take in zip(rows,takes))and all(v is True for v in schedule['update_flags'])and[i for i,n in enumerate(rows)if n!=96]==frozen['short_batch_indices']==[111]and rows[111]==frozen['short_batch_rows']==87 and rows[-1]==frozen['final_batch_rows']==96 and all(type(x)is int for x in flat)and len(flat)==len(set(flat))==20727 and sorted(flat)==list(range(20727))and all(all(a<b for a,b in zip(take,take[1:]))for take in takes),'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_ONE_PASS_MEMBERSHIP')
    require(type(plan.get('starting_cursor'))is int and plan['starting_cursor']==0 and type(plan.get('ending_cursor'))is int and plan['ending_cursor']==216 and same(plan.get('checkpoint_cursors'),design['checkpoint']['cursors'])and same(plan.get('checkpoint_names'),design['checkpoint']['names'])and plan.get('pre_eval_checkpoint_enabled')is True and same(plan.get('observable_replay'),design['observable_replay'])and plan.get('observer_enabled')is True and plan.get('actual_phase')=='FINAL216'and plan.get('numeric_owner_phase')=='PASS1'and same(plan.get('limits'),_native_v3_m5_side_mean_fit216_recovery_limits())and same(plan['limits'],design['limits']),'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_25_LIMITS_PHASE')
    require(plan.get('matched_original_PASS1')==design['scoring']['evaluation']['reference_original_same_budget_PASS1'],'M5_SIDE_MEAN_FIT216_RECOVERY_MATCHED_BUDGET_PASS1');old_score=read(plan['matched_original_PASS1']);require(old_score.get('phase')=='PASS1'and type(old_score.get('rows'))is int and old_score['rows']==20727,'M5_SIDE_MEAN_FIT216_RECOVERY_ORIGINAL_PASS1_SCORE')
    inputs=plan.get('inputs');require(type(inputs)is dict and all(inputs.get(k)==v for k,v in source['inputs'].items())and all(k in source['inputs']or k.startswith('m5_side_mean_fit216_recovery_')for k in inputs)and inputs.get('m5_side_mean_fit216_recovery_design')==design_ref and inputs.get('m5_side_mean_fit216_original_PASS1')==plan['matched_original_PASS1'],'M5_SIDE_MEAN_FIT216_RECOVERY_INPUT_ROLES')
    for key,value in basis.items():require(inputs.get('m5_side_mean_fit216_recovery_'+key)==value,'M5_SIDE_MEAN_FIT216_RECOVERY_BASIS_REFS')
    owners=plan.get('source_owners');new={'gx1/audit/native_future_state_m5_side_mean_fit216_recovery_v1.py','tests/test_native_m5_side_mean_fit216_recovery_v1.py','tests/test_native_m5_side_mean_fit216_recovery_guard_v1.py'};guards={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    require(type(owners)is dict and set(owners)==set(source['source_owners'])|new and len(owners)==116,'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_116_OWNERS')
    for owner,digest in owners.items():
        p=repo/owner;require(type(owner)is str and not Path(owner).is_absolute()and '..'not in Path(owner).parts and p.is_file()and not p.is_symlink()and p.resolve()==p and type(digest)is str and re.fullmatch('[0-9a-f]{64}',digest)is not None and hashlib.sha256(p.read_bytes()).hexdigest()==digest,'M5_SIDE_MEAN_FIT216_RECOVERY_SOURCE_SHA')
        if owner not in new|guards|{'gx1/audit/native_future_state_m5_side_mean_fit216_v1.py'}:require(digest==source['source_owners'][owner],'M5_SIDE_MEAN_FIT216_RECOVERY_OLD_NUMERICAL_SHA')
    bridge=plan.get('guard_source_bridge',{});hashes={n:v['original_sha256']for n,v in bridge.get('owners',{}).items()};require(bridge==native_v3_m5_side_mean_fit216_recovery_guard_source_bridge(hashes,producer_commit=bridge.get('producer_commit')),'M5_SIDE_MEAN_FIT216_RECOVERY_ADDITIVE_BRIDGE')
    trajectory=meta['trajectory'];require(trajectory.get('schema_version')=='gx1_v3_m5_side_mean_fit216_recovery_trajectory_v1'and trajectory.get('original_fit216_design')==source['design']and trajectory.get('fresh_factory_execution')is True and trajectory.get('design')==design_ref and trajectory.get('initial_plan')==initial_ref and trajectory.get('initial_receipt')==basis['own_INITIAL_receipt']and trajectory.get('initial_cohort_score')==basis['own_INITIAL_cohort_score']and trajectory.get('training_objective')=='M5_side_mean'and same(trajectory.get('model_contract'),plan['model_contract'])and same(trajectory.get('physical_input_identity'),plan['physical_input_identity'])and same(trajectory.get('recipe'),plan['recipe'])and same(trajectory.get('schedule'),schedule)and same(trajectory.get('source_owners'),owners)and same(trajectory.get('runtime_compatibility'),{k:meta['runtime'][k]for k in('gpu','library_versions')}),'M5_SIDE_MEAN_FIT216_RECOVERY_TRAJECTORY_BINDINGS')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');wanted={k:(not preflight and k in flags[:2])for k in flags};require(all(policy.get(k)is v for k,v in wanted.items()),'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_GLOBAL_FLAGS')
    for name,old_gate in policy.items():
        if name.startswith('native_')and name!=_V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE and type(old_gate)is dict:
            require(all(k not in old_gate or old_gate[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and('remaining_invocations'not in old_gate or type(old_gate['remaining_invocations'])is int and old_gate['remaining_invocations']==0),'M5_SIDE_MEAN_FIT216_RECOVERY_OLD_ROUTES_CLOSED')
            grouped=old_gate.get('lane_gates',old_gate.get('phase_gates',{}));require(type(grouped)is dict,'M5_SIDE_MEAN_FIT216_RECOVERY_OLD_LANES_TYPED')
            for v in list(grouped.values())+([old_gate['aggregation_completion']]if'aggregation_completion'in old_gate else[]):require(type(v)is dict and type(v.get('remaining_invocations'))is int and v['remaining_invocations']==0 and all(v.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in v or v['optimizer_authorized']is False),'M5_SIDE_MEAN_FIT216_RECOVERY_OLD_LANES_CLOSED')
    parent=policy.get(_V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE,{});cold_gate=policy.get(_V3_M5_SIDE_MEAN_COLD_STAGE,{});require(cold_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and cold_gate.get('final_binding')==basis['cold_final_binding'],'M5_SIDE_MEAN_FIT216_RECOVERY_COLD_CLOSED_BINDING');final=read(basis['cold_final_binding']);review=read(basis['cold_actual_review'])
    require(final.get('status')==review.get('status')=='PASS'and final.get('reference_final_backup')==basis['cold_reference_final_backup']and final.get('cold_final_backup')==basis['cold_replay_final_backup']and final.get('source_qualification')==basis['cold_source_qualification']and all(final.get(k)is True for k in('all10_equal','all110_source_and_own_terminal_checkpoint_files_covered','technical_weights_never_MAIN_initializer'))and all(review.get(k)is True for k in('all10_CURSOR2_equal','observer_OFF_ON_all10_equal','restored_authentic_reference_CURSOR1','same_trajectory','all625TRAIN_modes_60NP_gradNone_unchanged')),'M5_SIDE_MEAN_FIT216_RECOVERY_COLD_REPLAY_QUALIFIED')
    proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'};proofs=[];initial_gate=policy.get('native_v3_m5_side_mean_initial_20261128_001',{});require(initial_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and initial_gate.get('plan')==initial_ref and initial_gate.get('final_backup')==basis['own_INITIAL_final_backup'],'M5_SIDE_MEAN_FIT216_RECOVERY_INITIAL_CLOSED_BACKUP');backup(basis['own_INITIAL_final_backup'],[initial_ref,basis['own_INITIAL_receipt'],receipt['checkpoint'],basis['own_INITIAL_cohort_score']],initial['source_owners'])
    for lane,role in(('reference','cold_reference'),('cold','cold_replay')):
        acceptance=read(basis[role+'_acceptance']);pr=read(acceptance['result']);pt=read(acceptance['terminal']);pc=read(acceptance['claim']);pref=basis[role+'_plan'];pp=read(pref);g=cold_gate.get('lane_gates',{}).get(lane,{})
        require(acceptance.get('status')==pt.get('status')=='COMPLETE'and all(acceptance.get(k)is True for k in('actual_process_gone','all_bookends_pass','hardware_guard_accepted'))and pt.get('exit_code')==0 and pr.get('status')==('COMPLETE_V3_M5_SIDE_MEAN_REFERENCE'if lane=='reference'else'COMPLETE_V3_M5_SIDE_MEAN_COLD')and pr.get('error')is None and acceptance.get('plan')==pr.get('plan')==pt.get('plan')==pc.get('plan')==pref and acceptance.get('result')==pt.get('result')and acceptance.get('claim')==pr.get('claim')==pt.get('claim')and pt.get('remaining_invocations')==pc.get('remaining_invocations')==0 and pt.get('relaunch_allowed')is pc.get('relaunch_allowed')is False and set(pr.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in pr['bookends'].values())and same(pr.get('report',{}).get('counts'),_native_v3_m5_side_mean_cold_limits(lane))and same(pp.get('source_owners'),cold_source['source_owners'])and pp.get('source_commit')==cold_source['source_commit'] and same(pp.get('model_contract'),plan['model_contract'])and g.get('status')=='CLOSED_CONSUMED_COMPLETE'and g.get('plan')==pref and g.get('final_backup')==basis[role+'_final_backup'],'M5_SIDE_MEAN_FIT216_RECOVERY_AUTHENTIC_CLOSED_COLD_LANE');_native_v3_m5_side_mean_cold_parent_stopped(pc['process_identity'])
        report=pr['report'];state=read(report['state_invariants']);proof=report['full_cursor2_proof'];require(type(proof)is dict and set(proof)==proof_keys and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)is not None for v in proof.values())and state.get('status')=='PASS'and same(state.get('final_full10_proof'),proof)and state.get('model_optimizer_RNG_reloaded_as_cleanup')is False,'M5_SIDE_MEAN_FIT216_RECOVERY_FULL10_COLD_STATE');proofs.append(proof);cprefs=[]
        for cursor,cref in report['checkpoint_receipts'].items():
            cr=read(cref);require(cursor in(('1','2')if lane=='reference'else('2',))and type(cr.get('logical_cursor'))is int and cr['logical_cursor']==int(cursor)and type(cr.get('optimizer_updates'))is int and cr['optimizer_updates']==int(cursor)and cr.get('original_plan')==basis['cold_reference_plan']and cr.get('execution_plan')==pref and cr.get('producer_lane')==lane and cr.get('trajectory_sha256')==pp['metadata']['trajectory']['contract_sha256'],'M5_SIDE_MEAN_FIT216_RECOVERY_COLD_CURSOR_LINEAGE');cprefs.extend([cref,cr['checkpoint']])
            if cursor=='2':require(same(cr.get('proof'),proof),'M5_SIDE_MEAN_FIT216_RECOVERY_COLD_CURSOR2_PROOF')
        require(set(report['checkpoint_receipts'])==({'1','2'}if lane=='reference'else{'2'}),'M5_SIDE_MEAN_FIT216_RECOVERY_COLD_RECEIPTS_COMPLETE');backup(basis[role+'_final_backup'],[pref,acceptance['result'],acceptance['terminal'],acceptance['claim'],*cprefs],pp['source_owners'],_V3_M5_SIDE_MEAN_COLD_NAME,lane)
    require(same(*proofs),'M5_SIDE_MEAN_FIT216_RECOVERY_COLD_ALL10_EQUAL')
    require(source_ref==basis['consumed001_plan']and same(source.get('model_contract'),plan['model_contract'])and same(source.get('physical_input_identity'),plan['physical_input_identity'])and same(source.get('recipe'),plan['recipe'])and same(source.get('schedule'),schedule)and source.get('matched_original_PASS1')==plan['matched_original_PASS1'],'M5_SIDE_MEAN_FIT216_RECOVERY_SAME_DECLARED_CANDIDATE')
    failed_gate=policy.get(_V3_M5_SIDE_MEAN_FIT216_STAGE,{});require(failed_gate.get('status')=='CLOSED_CONSUMED_FAILED_CONSUMED'and failed_gate.get('plan')==source_ref and failed_gate.get('acceptance')==basis['consumed001_acceptance']and failed_gate.get('final_backup')==basis['consumed001_final_backup']and failed_gate.get('final_binding')==basis['consumed001_final_binding'],'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED001_CLOSED')
    failed=read(basis['consumed001_result']);terminal=read(basis['consumed001_terminal']);claim=read(basis['consumed001_claim']);acceptance=read(basis['consumed001_acceptance']);failed_state=read(basis['consumed001_state']);actual=read(basis['consumed001_actual_review']);binding_receipt=read(basis['consumed001_final_binding']);witness=read(basis['consumed001_host_witness'])
    require(failed.get('status')==terminal.get('status')==acceptance.get('status')=='FAILED_CONSUMED'and failed.get('report')is None and failed.get('plan')==terminal.get('plan')==claim.get('plan')==acceptance.get('plan')==source_ref and failed.get('claim')==terminal.get('claim')==acceptance.get('claim')==basis['consumed001_claim']and terminal.get('result')==acceptance.get('result')==basis['consumed001_result']and acceptance.get('terminal')==basis['consumed001_terminal']and terminal.get('exit_code')==1 and type(terminal.get('remaining_invocations'))is int and terminal['remaining_invocations']==0 and type(claim.get('remaining_invocations'))is int and claim['remaining_invocations']==0 and terminal.get('relaunch_allowed')is claim.get('relaunch_allowed')is False and all(acceptance.get(k)is True for k in('actual_process_gone','all_bookends_pass'))and acceptance.get('hardware_guard_accepted')is False and set(failed.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in failed['bookends'].values()),'M5_SIDE_MEAN_FIT216_RECOVERY_PRESERVED_FAILED001_TERMINAL');_native_v3_m5_side_mean_cold_parent_stopped(claim['process_identity'])
    expected_failed=dict(_native_v3_m5_side_mean_fit216_limits());expected_failed.update(model_forwards=231,backbone_forwards=230,readout_forwards=230,scoring_forwards=0,checkpoint_prepublication_loads=0,checkpoint_readbacks=0,checkpoint_receipt_writes=0,checkpoint_writes=0,logit_archive_readbacks=0,logit_archive_writes=0)
    require(failed_state.get('status')=='FAILED_CONSUMED'and same(failed_state.get('counts'),expected_failed)and failed_state.get('model_optimizer_RNG_reloaded_as_cleanup')is False and failed_state.get('final_full10_proof')is None and failed_state.get('checks',{}).get('all216_step_outside_checks')is True and failed_state.get('checks',{}).get('completed')is False and actual.get('status')=='CONSUMED_HOST_MAINTENANCE_NO_FINAL_SCORE'and actual.get('plan')==source_ref and actual.get('completed_training_updates')==216 and same(actual.get('actual_counts'),expected_failed)and actual.get('final_checkpoint_produced')is actual.get('final_logits_or_score_produced')is actual.get('trained_full10_available')is False and actual.get('recorded_stop_reason')=='host_maintenance_active'and witness.get('maintenance_active')is True,'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED001_MEASURED_SCOPE')
    require(binding_receipt.get('status')=='FAILED_ATTEMPT_PRESERVED'and binding_receipt.get('preservation_verification')=='PASS'and binding_receipt.get('plan')==source_ref and binding_receipt.get('result')==basis['consumed001_result']and binding_receipt.get('terminal')==basis['consumed001_terminal']and binding_receipt.get('acceptance')==basis['consumed001_acceptance']and binding_receipt.get('actual_review')==basis['consumed001_actual_review']and binding_receipt.get('host_witness')==basis['consumed001_host_witness']and binding_receipt.get('final_backup')==basis['consumed001_final_backup']and binding_receipt.get('final_trained_checkpoint_available')is binding_receipt.get('old_plan_relaunch_allowed')is False and binding_receipt.get('all113_current_source_hashes_and_required_files_covered')is True and type(binding_receipt.get('archive_members_verified'))is int and binding_receipt['archive_members_verified']==415,'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED001_FINAL_BINDING')
    required=[basis[k]for k in('consumed001_plan','consumed001_result','consumed001_terminal','consumed001_claim','consumed001_acceptance','consumed001_actual_review','consumed001_state','consumed001_observations','consumed001_stream','consumed001_host_witness')];failed_backup=backup(basis['consumed001_final_backup'],required,source['source_owners'],_V3_M5_SIDE_MEAN_FIT216_NAME);require(failed_backup.get('members_verified')==415 and failed_backup.get('candidate_checkpoint_produced')is False,'M5_SIDE_MEAN_FIT216_RECOVERY_NO_FAILED001_CHECKPOINT')

    previous_ref=basis['consumed002_plan'];previous=read(previous_ref);previous_stage='native_v3_m5_side_mean_fit216_20261128_002';previous_gate=policy.get(previous_stage,{})
    require(previous_ref.get('path')==str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002.json')and previous.get('stage')==previous_stage and previous.get('schema_version')==plan['schema_version']and previous.get('source_commit')==design['source']['identity_rebind_from_qualified_source_commit']and previous.get('source_reference_plan')==source_ref and previous.get('design')==basis['previous_recovery_design002']and same(previous.get('model_contract'),plan['model_contract'])and same(previous.get('physical_input_identity'),plan['physical_input_identity'])and same(previous.get('recipe'),plan['recipe'])and same(previous.get('schedule'),schedule)and same(previous.get('limits'),plan['limits'])and set(previous.get('source_owners',{}))==set(owners),'M5_SIDE_MEAN_FIT216_RECOVERY_AUTHENTIC_PREVIOUS002')
    for owner,digest in owners.items():
        if owner not in new|guards:require(digest==previous['source_owners'][owner],'M5_SIDE_MEAN_FIT216_RECOVERY_ENGINE_AND_NUMERICS_UNCHANGED_FROM002')
    require(previous_gate.get('status')=='CLOSED_CONSUMED_FAILED_CONSUMED'and previous_gate.get('plan')==previous_ref and previous_gate.get('acceptance')==basis['consumed002_acceptance']and previous_gate.get('final_backup')==basis['consumed002_final_backup']and previous_gate.get('final_binding')==basis['consumed002_final_binding'],'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED002_CLOSED')
    failed2=read(basis['consumed002_result']);terminal2=read(basis['consumed002_terminal']);claim2=read(basis['consumed002_claim']);acceptance2=read(basis['consumed002_acceptance']);state2=read(basis['consumed002_state']);actual2=read(basis['consumed002_actual_review']);binding2=read(basis['consumed002_final_binding']);witness2=read(basis['consumed002_host_witness'])
    require(failed2.get('status')==terminal2.get('status')==acceptance2.get('status')=='FAILED_CONSUMED'and failed2.get('report')is None and failed2.get('plan')==terminal2.get('plan')==claim2.get('plan')==acceptance2.get('plan')==previous_ref and failed2.get('claim')==terminal2.get('claim')==acceptance2.get('claim')==basis['consumed002_claim']and terminal2.get('result')==acceptance2.get('result')==basis['consumed002_result']and acceptance2.get('terminal')==basis['consumed002_terminal']and terminal2.get('exit_code')==1 and type(terminal2.get('remaining_invocations'))is int and terminal2['remaining_invocations']==0 and type(claim2.get('remaining_invocations'))is int and claim2['remaining_invocations']==0 and terminal2.get('relaunch_allowed')is claim2.get('relaunch_allowed')is False and all(acceptance2.get(k)is True for k in('actual_process_gone','all_bookends_pass'))and acceptance2.get('hardware_guard_accepted')is False and set(failed2.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in failed2['bookends'].values())and all(k not in failed2 for k in('pre_eval_checkpoint','pre_eval_state_proof','observable_replay')),'M5_SIDE_MEAN_FIT216_RECOVERY_PRESERVED_FAILED002_TERMINAL');_native_v3_m5_side_mean_cold_parent_stopped(claim2['process_identity'])
    expected2=dict(_native_v3_m5_side_mean_fit216_recovery_limits());expected2.update(model_forwards=144,backbone_forwards=144,readout_forwards=144,backward_calls=143,optimizer_steps=143,observer_records=0,scoring_forwards=0,checkpoint_prepublication_loads=0,checkpoint_readbacks=0,checkpoint_receipt_writes=0,checkpoint_writes=0,logit_archive_readbacks=0,logit_archive_writes=0)
    require(state2.get('status')=='FAILED_CONSUMED'and same(state2.get('counts'),expected2)and state2.get('model_optimizer_RNG_reloaded_as_cleanup')is False and state2.get('final_full10_proof')is None and state2.get('eval_invariants')is None and state2.get('checks',{}).get('completed')is False and state2.get('checks',{}).get('grad_none')is False and state2.get('final',{}).get('grad_none')is False and all(state2['checks'].get(k)is True for k in('buffers_sha256','named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256'))and len(state2.get('step_boundaries',[]))==143 and all(all(v is True for v in b['outside_checks'].values())for b in state2['step_boundaries']),'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED002_PARTIAL_STATE')
    require(actual2.get('status')=='CONSUMED_HOST_MAINTENANCE_BEFORE_BOUNDARY'and actual2.get('plan')==previous_ref and actual2.get('result')==basis['consumed002_result']and actual2.get('terminal')==basis['consumed002_terminal']and actual2.get('acceptance')==basis['consumed002_acceptance']and actual2.get('state_invariants')==basis['consumed002_state']and actual2.get('stream_binding')==basis['consumed002_stream']and actual2.get('completed_training_updates')==143 and actual2.get('model_forward_entries')==144 and same(actual2.get('actual_counts'),expected2)and all(actual2.get(k)is False for k in('published_OBS','trained_checkpoint_available','trained_full10_available','final_logits_or_score_available','final_grad_none','old_plan_relaunch_allowed'))and all(actual2.get(k)is True for k in('old001_first143_take_RNG_prefix_exact','complete_stream_exact001','partial_backward_preserved_without_cleanup','actual_process_gone','all6bookends_PASS'))and actual2.get('recorded_stop_reason')=='host_maintenance_active'and witness2.get('maintenance_active')is True,'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED002_MEASURED_SCOPE')
    require(binding2.get('status')=='FAILED_ATTEMPT_PRESERVED'and binding2.get('preservation_verification')=='PASS'and binding2.get('plan')==previous_ref and binding2.get('result')==basis['consumed002_result']and binding2.get('terminal')==basis['consumed002_terminal']and binding2.get('acceptance')==basis['consumed002_acceptance']and binding2.get('actual_review')==basis['consumed002_actual_review']and binding2.get('host_witness')==basis['consumed002_host_witness']and binding2.get('final_backup')==basis['consumed002_final_backup']and binding2.get('final_trained_checkpoint_available')is binding2.get('old_plan_relaunch_allowed')is False and binding2.get('all116_current_source_hashes_and_required_files_covered')is binding2.get('all6globalflags_false')is True and type(binding2.get('archive_members_verified'))is int and binding2['archive_members_verified']==423,'M5_SIDE_MEAN_FIT216_RECOVERY_FAILED002_FINAL_BINDING')
    required2=[basis[k]for k in('consumed002_plan','consumed002_result','consumed002_terminal','consumed002_claim','consumed002_acceptance','consumed002_actual_review','consumed002_state','consumed002_stream','consumed002_host_witness')];backup2=backup(basis['consumed002_final_backup'],required2,previous['source_owners'],'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002');require(backup2.get('members_verified')==423 and backup2.get('candidate_checkpoint_produced')is False,'M5_SIDE_MEAN_FIT216_RECOVERY_NO_FAILED002_CHECKPOINT')

    gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FIT216_RECOVERY','plan':binding,'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}
    require(parent.get('design')==design_ref and parent.get('source_preparation_authorized')is True and type(parent.get('remaining_invocations'))is int and all(type(parent.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(parent.get(k)==v for k,v in gate.items()),'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_ONE_USE_GATE')
    if not preflight:
        snapshot=evidence/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_ADMITTED_POLICY_20261128_003.json';require(_native_v3_development_read(snapshot,hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_ADMITTED_SNAPSHOT');require(type(parent.get('source_qualification'))is dict and type(parent.get('preflight'))is dict,'M5_SIDE_MEAN_FIT216_RECOVERY_SOURCE_PREFLIGHT_REFS');backup(parent['source_backup'],[binding,design_ref,parent['source_qualification'],parent['preflight']],owners,_V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME,label='SOURCE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution']}


def _native_v3_m5_side_mean_fit216_recovery_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_SIDE_MEAN_FIT216_RECOVERY_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_SIDE_MEAN_FIT216_RECOVERY_MIXED_LEGACY_ENV')
    fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_FIT216_RECOVERY_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_fit216_recovery_execution(*,plan_sha256):
    bound=_native_v3_m5_side_mean_fit216_recovery_bound_plan(plan_sha256);proof=_native_v3_m5_side_mean_fit216_recovery_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_fit216_recovery','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':False}

# END GX1 V3 M5 SIDE MEAN FIT216 RECOVERY GUARDS 20261128 002

# BEGIN GX1 V3 M5 SIDE MEAN PASS2 GUARDS 20261128 001
_V3_M5_SIDE_MEAN_PASS2_PARENT='13ba237d08da236f8f390531491dd3ddd86ca4f9'
_V3_M5_SIDE_MEAN_PASS2_NAME='NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_002'
_V3_M5_SIDE_MEAN_PASS2_STAGE=_V3_M5_SIDE_MEAN_PASS2_NAME.lower()
_V3_M5_SIDE_MEAN_PASS2_PROFILE='gx1_v3_m5_side_mean_pass2_trainer20g_v1'
_V3_M5_SIDE_MEAN_PASS2_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY=false\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_PASS2=false\nNATIVE_V3_M5_SIDE_MEAN_PASS2_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FIT216 RECOVERY ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN PASS2 ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_pass2() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_pass2_v1 \\\n    && "$4" == --v3-m5-side-mean-pass2-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_002.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_pass2() {\n  matches_bound_native_v3_m5_side_mean_pass2 "$@" || { echo \'FATAL: exact V3 M5 side mean PASS2 CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean PASS2 requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_002"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean PASS2 output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_PASS2=true\n  NATIVE_V3_M5_SIDE_MEAN_PASS2_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN PASS2 ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FIT216 RECOVERY DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN PASS2 DISPATCH 20261128 001\n  local m5_side_mean_fit216_recovery_arg\n  for m5_side_mean_fit216_recovery_arg in "$@"; do\n    case "$m5_side_mean_fit216_recovery_arg" in\n      --v3-m5-side-mean-pass2-plan-sha256|--v3-m5-side-mean-pass2-plan-sha256=*) configure_native_v3_m5_side_mean_pass2 "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN PASS2 DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY="$NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2="$NATIVE_V3_M5_SIDE_MEAN_PASS2" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_PASS2_PLAN_SHA256" \\\n'))
_V3_M5_SIDE_MEAN_PASS2_ENGINE_REPLACEMENTS=(('def physical(plan,binding,root,live,*,pre_eval_checkpoint=None):\n', 'def physical(plan,binding,root,live,*,pre_eval_checkpoint=None,pass2=False):\n'), ("    accepted=read(plan['initial_plan']);original=read(accepted['metadata']['original_plan'])['metadata']['original'];context=o.development_nn_context(original);need(context['truth_sha256']==read(plan['initial_score'])['truth_sha256']and context['input_binding']==plan['physical_metadata']['input_binding']and context['target_contract']==plan['metadata']['target_contract'],'M5_SIDE_MEAN_FIT216_PHYSICAL_CONTEXT');validate_schedule(plan['schedule'],read(DESIGN));stream=o.issue_mix_actual_stream(context,{'schedule':plan['schedule'],'metadata':{'original':original},'initial_reuse':{'truth_sha256':context['truth_sha256']}});stream_ref=o.development_publish(root,'STREAM_BINDING.json',stream);counts=dict.fromkeys(plan['limits'],0);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})\n    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1;initial=plan['initial_reference'];fresh=outside_state(model);need(model.research_objective==plan['model_contract']and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and len(fresh['named_modes'])==625 and len(fresh['nonpersistent_buffer_names'])==60,'M5_SIDE_MEAN_FIT216_OWN_FRESH_INITIAL');require_outside(fresh,fresh);saved_initial=read(plan['inputs'][PREFIX+'initial_state_invariants'])['before'];need(all(fresh[k]==saved_initial[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'M5_SIDE_MEAN_FIT216_FRESH_OUTSIDE_EQUALS_INITIAL');optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']=1;need(not optimizer.state and core.state_sha(core.training_rng())==initial['rng_sha256'],'M5_SIDE_MEAN_FIT216_FRESH_ADAMW');steps=[];scores={'INITIAL':plan['initial_score']};trajectory=plan['metadata']['trajectory'];observer=NativeFutureStateStepObserver();boundaries=[];eval_checks=[];completed=False;state_ref=None;final_proof=None;eval_proof=None\n", "    # BEGIN GX1 M5 SIDE MEAN PASS2 20261128\n    need(type(pass2)is bool,'M5_SIDE_MEAN_PASS2_TYPED_OPT_IN')\n    if pass2:\n        from gx1.audit import native_future_state_m5_side_mean_pass2_v1 as pass2_owner\n        pass2_owner.require_physical_plan(plan)\n    # END GX1 M5 SIDE MEAN PASS2 20261128\n    accepted=read(plan['initial_plan']);original=read(accepted['metadata']['original_plan'])['metadata']['original'];context=o.development_nn_context(original);need(context['truth_sha256']==read(plan['initial_score'])['truth_sha256']and context['input_binding']==plan['physical_metadata']['input_binding']and context['target_contract']==plan['metadata']['target_contract'],'M5_SIDE_MEAN_FIT216_PHYSICAL_CONTEXT');(pass2_owner.validate_physical_schedule(plan)if pass2 else validate_schedule(plan['schedule'],read(DESIGN)));stream=o.issue_mix_actual_stream(context,{'schedule':plan['schedule'],'metadata':{'original':original},'initial_reuse':{'truth_sha256':context['truth_sha256']}});stream_ref=o.development_publish(root,'STREAM_BINDING.json',stream);counts=dict.fromkeys(plan['limits'],0);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})\n    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1;initial=plan['initial_reference'];fresh=outside_state(model);need(model.research_objective==plan['model_contract']and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and len(fresh['named_modes'])==625 and len(fresh['nonpersistent_buffer_names'])==60,'M5_SIDE_MEAN_FIT216_OWN_FRESH_INITIAL');require_outside(fresh,fresh);saved_initial=read(plan['inputs'][PREFIX+'initial_state_invariants'])['before'];need(all(fresh[k]==saved_initial[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'M5_SIDE_MEAN_FIT216_FRESH_OUTSIDE_EQUALS_INITIAL');optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']=1;need(not optimizer.state and core.state_sha(core.training_rng())==initial['rng_sha256'],'M5_SIDE_MEAN_FIT216_FRESH_ADAMW');steps=[];scores={'INITIAL':plan['initial_score']};\n    # BEGIN GX1 M5 SIDE MEAN PASS2 RESTORE 20261128\n    if pass2:steps,scores,restored=pass2_owner.restore_parent(model,optimizer,plan,live,counts,fresh)\n    # END GX1 M5 SIDE MEAN PASS2 RESTORE 20261128\n    trajectory=plan['metadata']['trajectory'];observer=NativeFutureStateStepObserver();boundaries=[];eval_checks=[];completed=False;state_ref=None;final_proof=None;eval_proof=None\n"), ("        for index,take_list in enumerate(plan['schedule']['cohort_takes']):\n", "        for index,take_list in (((i,plan['schedule']['cohort_takes'][i])for i in range(216,432))if pass2 else enumerate(plan['schedule']['cohort_takes'])):\n"), ("        need(len(steps)==len(observer.reports)==216 and observer._pending is None,'M5_SIDE_MEAN_FIT216_ALL_STEPS_OBSERVATIONS');counts['observer_records']=216;observations=o.development_publish(root,'OBSERVATIONS.json',{'actual_start':'INITIAL','actual_end':'FINAL216','reports':observer.reports,'all216_steps_all5TF':True,'new_diagnostic_forwards':0});\n", "        need((len(steps)==432 and len(observer.reports)==216 if pass2 else len(steps)==len(observer.reports)==216) and observer._pending is None,'M5_SIDE_MEAN_FIT216_ALL_STEPS_OBSERVATIONS');counts['observer_records']=216;observations=o.development_publish(root,'OBSERVATIONS.json',{'actual_start':'FINAL216'if pass2 else'INITIAL','actual_end':'FINAL432'if pass2 else'FINAL216','reports':observer.reports,'all216_steps_all5TF':True,'new_diagnostic_forwards':0});\n"), ("        train.release_phase_allocator_cache(model,optimizer,label='M5_SIDE_MEAN_FIT216_TRAIN_TO_EVAL');before_eval=outside_state(model);before_proof=train.checkpoint_proof(make(216));expected={'named_modes':before_eval['named_modes'],'nonpersistent_buffers_sha256':before_eval['nonpersistent_buffers_sha256'],'RNG_sha256':before_proof['rng_state'],'model_state_sha256':before_proof['model_state']};persistent_keys=set(model.state_dict());namespace=root/'FINAL216';namespace.mkdir(exist_ok=False);before_count=counts['model_forwards']\n", "        train.release_phase_allocator_cache(model,optimizer,label='M5_SIDE_MEAN_FIT216_TRAIN_TO_EVAL');before_eval=outside_state(model);before_proof=train.checkpoint_proof(make(432 if pass2 else 216));expected={'named_modes':before_eval['named_modes'],'nonpersistent_buffers_sha256':before_eval['nonpersistent_buffers_sha256'],'RNG_sha256':before_proof['rng_state'],'model_state_sha256':before_proof['model_state']};persistent_keys=set(model.state_dict());namespace=root/('FINAL432'if pass2 else'FINAL216');namespace.mkdir(exist_ok=False);before_count=counts['model_forwards']\n"), ("        try:numeric_score=o.development_score(model,context,plan,namespace,'PASS1',counts)\n", "        try:numeric_score=o.development_score(model,context,plan,namespace,'PASS2'if pass2 else'PASS1',counts)\n"), ("        counts['scoring_forwards']=counts['model_forwards']-before_count;after_eval=outside_state(model);need(train.checkpoint_proof(make(216))==before_proof and before_eval==after_eval and len(eval_checks)==81 and all(all(x.values())for x in eval_checks),'M5_SIDE_MEAN_FIT216_EVAL_ALL10_OUTSIDE_BEFORE_SCORE_MAP');eval_proof={'before':before_proof,'after':train.checkpoint_proof(make(216)),'outside_before':before_eval,'outside_after':after_eval,'forward_checks':eval_checks,'scores_map_before_FINAL216':copy.deepcopy(scores)};current=read(numeric_score);comparison=o.development_publish(root,'FINAL216_COMPARISONS.json',compare_scores(read(plan['initial_score']),read(plan['matched_original_PASS1']),current));wrapper=o.development_publish(root,'FINAL216_SCORE.json',{'actual_phase':'FINAL216','global_cursor':216,'numeric_owner_phase':'PASS1','numeric_owner_score':numeric_score,'numeric_owner_logits':current['logits'],'INITIAL_score':plan['initial_score'],'original_same_budget_PASS1':plan['matched_original_PASS1'],'comparison':comparison,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'numeric_owner_candidate_verdict':current['review']['candidate_TRAIN_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'});scores['FINAL216']=wrapper;receipt=o.development_checkpoint(root,'FINAL216.pt',make(216),counts,binding);final_proof=train.checkpoint_proof(make(216));need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'M5_SIDE_MEAN_FIT216_EXACT_COUNTS_VRAM');completed=True\n", "        counts['scoring_forwards']=counts['model_forwards']-before_count;after_eval=outside_state(model);need(train.checkpoint_proof(make(432 if pass2 else 216))==before_proof and before_eval==after_eval and len(eval_checks)==81 and all(all(x.values())for x in eval_checks),'M5_SIDE_MEAN_FIT216_EVAL_ALL10_OUTSIDE_BEFORE_SCORE_MAP');eval_proof={'before':before_proof,'after':train.checkpoint_proof(make(432 if pass2 else 216)),'outside_before':before_eval,'outside_after':after_eval,'forward_checks':eval_checks,('scores_map_before_FINAL432'if pass2 else'scores_map_before_FINAL216'):copy.deepcopy(scores)};current=read(numeric_score);\n        # BEGIN GX1 M5 SIDE MEAN PASS2 SCORE 20261128\n        if pass2:comparison,wrapper=pass2_owner.publish_scores(plan,root,numeric_score,current)\n        else:\n            comparison=o.development_publish(root,'FINAL216_COMPARISONS.json',compare_scores(read(plan['initial_score']),read(plan['matched_original_PASS1']),current));wrapper=o.development_publish(root,'FINAL216_SCORE.json',{'actual_phase':'FINAL216','global_cursor':216,'numeric_owner_phase':'PASS1','numeric_owner_score':numeric_score,'numeric_owner_logits':current['logits'],'INITIAL_score':plan['initial_score'],'original_same_budget_PASS1':plan['matched_original_PASS1'],'comparison':comparison,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'numeric_owner_candidate_verdict':current['review']['candidate_TRAIN_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'})\n        # END GX1 M5 SIDE MEAN PASS2 SCORE 20261128\n        scores['FINAL432'if pass2 else'FINAL216']=wrapper;receipt=o.development_checkpoint(root,'FINAL432.pt'if pass2 else'FINAL216.pt',make(432 if pass2 else 216),counts,binding);final_proof=train.checkpoint_proof(make(432 if pass2 else 216));need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'M5_SIDE_MEAN_FIT216_EXACT_COUNTS_VRAM');completed=True\n"), ("    return {'counts':counts,'checkpoint_receipts':{'216':receipt},'full_final_state_proof':final_proof,'observations':observations,'state_invariants':state_ref,'stream_binding':stream_ref,'initial_reference':initial,'final_score':wrapper,'numeric_owner_score':numeric_score,'comparison':comparison,'starting_cursor':0,'ending_cursor':216,'actual_candidate':'FINAL216','new_optimizer_updates':216,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}\n", "    return {'counts':counts,'checkpoint_receipts':{'432'if pass2 else'216':receipt},**({'original_start_proof':restored}if pass2 else{}),'full_final_state_proof':final_proof,'observations':observations,'state_invariants':state_ref,'stream_binding':stream_ref,'initial_reference':initial,'final_score':wrapper,'numeric_owner_score':numeric_score,'comparison':comparison,'starting_cursor':216 if pass2 else 0,'ending_cursor':432 if pass2 else 216,'actual_candidate':'FINAL432'if pass2 else'FINAL216','new_optimizer_updates':216,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}\n"))

def _native_v3_m5_side_mean_pass2_without_additions(current):
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';value=current[name]
    begin='# BEGIN GX1 V3 M5 SIDE MEAN PASS2 GUARDS 20261128 001\n';end='# END GX1 V3 M5 SIDE MEAN PASS2 GUARDS 20261128 001\n\n'
    require(value.count(begin)==value.count(end)==1,'ONE_M5_SIDE_MEAN_PASS2_BLOCK');first,tail=value.split(begin);_,last=tail.split(end);value=first+last
    hook='    current=_native_v3_m5_side_mean_pass2_without_additions(current)\n';require(value.count(hook)==1,'ONE_M5_SIDE_MEAN_PASS2_HOOK');current[name]=value.replace(hook,'',1)
    shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_SIDE_MEAN_PASS2_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_M5_SIDE_MEAN_PASS2_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def _native_v3_m5_side_mean_pass2_engine_projection(text):
    require=_native_v3_development_require;require(bool(_V3_M5_SIDE_MEAN_PASS2_ENGINE_REPLACEMENTS),'M5_SIDE_MEAN_PASS2_LOCKED_ENGINE_ADDITIONS')
    for original,current in reversed(_V3_M5_SIDE_MEAN_PASS2_ENGINE_REPLACEMENTS):
        require(text.count(current)==1,'M5_SIDE_MEAN_PASS2_EXACT_ENGINE_ADDITION');text=text.replace(current,original,1)
    return text


def _native_v3_m5_side_mean_pass2_source_reference():
    repo=Path(__file__).resolve().parents[2];binding={'path':str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003.json'),'sha256':'c160e08ba7f09d87fe7553929939c28525e7c54ae7ec97468782ba3913f09328'}
    return binding,_native_v3_development_read(binding['path'],binding['sha256'])


def native_v3_m5_side_mean_pass2_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_SIDE_MEAN_PASS2_PARENT):
    import ast,hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];guards=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh');engine='gx1/audit/native_future_state_m5_side_mean_fit216_v1.py';names=(*guards,engine)
    require(producer_commit==_V3_M5_SIDE_MEAN_PASS2_PARENT,'M5_SIDE_MEAN_PASS2_BRIDGE_PARENT');before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo)for n in names};original={n:hashlib.sha256(v).hexdigest()for n,v in before.items()};require(producer_hashes==original,'M5_SIDE_MEAN_PASS2_BRIDGE_HASHES');now={n:(repo/n).read_text()for n in names};require(_native_v3_m5_side_mean_pass2_without_additions({n:now[n]for n in guards})=={n:before[n].decode()for n in guards},'M5_SIDE_MEAN_PASS2_OLD_GUARDS_BYTE_EXACT');projected=_native_v3_m5_side_mean_pass2_engine_projection(now[engine]);require(projected.encode()==before[engine]and ast.dump(ast.parse(projected),include_attributes=False)==ast.dump(ast.parse(before[engine].decode()),include_attributes=False),'M5_SIDE_MEAN_PASS2_ENGINE_RAW_AST_REVERSION')
    binding,source=_native_v3_m5_side_mean_pass2_source_reference();owners=source['source_owners'];require(type(owners)is dict and len(owners)==116 and set(names)<=set(owners),'M5_SIDE_MEAN_PASS2_AUTHENTIC_116_OWNERS');proof={}
    for name,digest in owners.items():
        path=repo/name;old=subprocess.check_output(['git','show',producer_commit+':'+name],cwd=repo);require(hashlib.sha256(old).hexdigest()==digest and path.is_file()and not path.is_symlink()and path.resolve()==path,'M5_SIDE_MEAN_PASS2_SOURCE_REFERENCE_IDENTITY')
        if name not in names:require(path.read_bytes()==old,'M5_SIDE_MEAN_PASS2_OLD_NUMERICAL_BYTES');proof[name]=digest
    return {'producer_commit':producer_commit,'checked_guard_owners':2,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'source_reference_plan':binding,'old_116_source_owner_reference_sha256':dict(owners),'old_113_source_owners_byte_unchanged':proof,'engine_pass2_projection':{'path':engine,'original_sha256':original[engine],'current_sha256':hashlib.sha256(now[engine].encode()).hexdigest(),'raw_reversion_exact':True,'AST_reversion_exact':True},'new_lane_requires_separate_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(now[n].encode()).hexdigest()}for n in names}}


def _native_v3_m5_side_mean_pass2_limits():
    result=_native_v3_m5_side_mean_fit216_recovery_limits();result.update(checkpoint_loads=1,model_restores=1);return result


def _native_v3_m5_side_mean_pass2_bound_plan(plan_sha256):
    import copy,hashlib,json,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(v):return _native_v3_development_read(v['path'],v['sha256'])
    def seal(v):return {**v,'contract_sha256':hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}
    def backup(binding,required,owners,run_id,label):
        value=read(binding);require(value.get('run_id')==run_id and value.get('label')==label and all(value.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and value.get('manifest',{}).get('sha256')==value.get('manifest_sha256'),'M5_SIDE_MEAN_PASS2_PHYSICAL_BACKUP');manifest=read(value['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files};require(type(value.get('members_verified'))is int and value['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required+[{'path':str(repo/n),'sha256':d}for n,d in owners.items()]),'M5_SIDE_MEAN_PASS2_BACKUP_COVERAGE');return value
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'M5_SIDE_MEAN_PASS2_SHA');preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-side-mean-pass2-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_pass2_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'M5_SIDE_MEAN_PASS2_EXACT_ARGV')
    binding={'path':str(repo/'configs/research'/(_V3_M5_SIDE_MEAN_PASS2_NAME+'.json')),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/_V3_M5_SIDE_MEAN_PASS2_NAME;evidence=output.parent/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';design_ref={'path':str(evidence/'V3_M5_SIDE_MEAN_PASS2_DESIGN_20261128_002.json'),'sha256':'007d238ae896a1da2aa8b8c18f55c32fb3751b013331418f9236d65c3fbd024e'}
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_pass2_plan_v1'and plan.get('stage')==_V3_M5_SIDE_MEAN_PASS2_STAGE and plan.get('output_root')==str(output)and 'lane'not in plan,'M5_SIDE_MEAN_PASS2_IDENTITY');require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'M5_SIDE_MEAN_PASS2_FRESH_OUTPUT')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()and same(plan.get('execution'),_native_v3_development_execution('warm'))and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_PASS2_PROFILE and plan.get('design')==design_ref,'M5_SIDE_MEAN_PASS2_FROZEN_SOURCE_EXECUTION_DESIGN');design=read(design_ref);basis=design['basis'];source_ref,source=_native_v3_m5_side_mean_pass2_source_reference()
    require(design.get('schema_version')=='gx1_v3_m5_side_mean_pass2_design_v1'and design.get('experiment_id')==_V3_M5_SIDE_MEAN_PASS2_NAME and design.get('stage')==_V3_M5_SIDE_MEAN_PASS2_STAGE and basis['completed_own216_plan']==source_ref==plan.get('source_reference_plan')==plan.get('parent_plan'),'M5_SIDE_MEAN_PASS2_AUTHENTIC_PARENT_REF')
    require(same(plan.get('scope'),design['scope'])and same(plan['execution'],design['execution'])and plan.get('training_objective')==design['training_objective']=='M5_side_mean'and plan.get('backbone_gradient_policy','MISSING')is None and same(plan.get('model_contract'),design['model_contract'])and same(plan['model_contract'],source['model_contract'])and same(plan.get('physical_input_identity'),design['physical_input_identity'])and same(plan['physical_input_identity'],source['physical_input_identity'])and same(plan.get('training_objective_contract'),design['training_objective_contract'])and same(plan.get('legacy_prior_and_score_objective_contract'),design['legacy_prior_and_score_objective_contract']),'M5_SIDE_MEAN_PASS2_UNCHANGED_CANDIDATE_SCOPE')
    result=read(basis['completed_own216_result']);terminal=read(basis['completed_own216_terminal']);acceptance=read(basis['completed_own216_acceptance']);claim=read(result['claim']);receipt=read(basis['completed_own216_FINAL_receipt']);report=result['report'];proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
    require(result.get('status')=='COMPLETE_V3_M5_SIDE_MEAN_FIT216_RECOVERY'and result.get('error')is None and terminal.get('status')==acceptance.get('status')=='COMPLETE'and terminal.get('exit_code')==0 and result.get('plan')==terminal.get('plan')==acceptance.get('plan')==claim.get('plan')==source_ref and terminal.get('result')==acceptance.get('result')==basis['completed_own216_result']and terminal.get('claim')==acceptance.get('claim')==result['claim']and acceptance.get('terminal')==basis['completed_own216_terminal']and all(type(v.get('remaining_invocations'))is int and v['remaining_invocations']==0 and v.get('relaunch_allowed')is False for v in(terminal,claim))and set(result.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())and all(acceptance.get(k)is True for k in('actual_process_gone','all_bookends_pass','hardware_guard_accepted'))and same(report.get('counts'),_native_v3_m5_side_mean_fit216_recovery_limits()),'M5_SIDE_MEAN_PASS2_PARENT_COMPLETE');_native_v3_m5_side_mean_cold_parent_stopped(claim['process_identity'])
    require(receipt.get('schema_version')=='gx1_native_future_state_training_checkpoint_receipt_v1'and receipt.get('original_plan')==receipt.get('execution_plan')==source_ref and receipt.get('producer_lane')=='fit'and type(receipt.get('logical_cursor'))is type(receipt.get('optimizer_updates'))is int and receipt['logical_cursor']==receipt['optimizer_updates']==216 and receipt.get('trajectory_sha256')==source['metadata']['trajectory']['contract_sha256']and receipt.get('checkpoint')==basis['completed_own216_FINAL_checkpoint']and report['checkpoint_receipts'].get('216')==basis['completed_own216_FINAL_receipt']and type(receipt.get('proof'))is dict and set(receipt['proof'])==proof_keys and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)is not None for v in receipt['proof'].values())and same(receipt['proof'],report['full_final_state_proof']),'M5_SIDE_MEAN_PASS2_GENUINE_FINAL216_ALL10')
    require(plan.get('parent_receipt')==basis['completed_own216_FINAL_receipt']and plan.get('parent_checkpoint')==receipt['checkpoint']and plan.get('parent_score')==report['final_score']and plan.get('parent_numeric_score')==report['numeric_owner_score']==basis['own216_numeric_score'],'M5_SIDE_MEAN_PASS2_PARENT_PAYLOAD_SCORE_REFS');state=read(report['state_invariants']);require(state.get('status')=='PASS'and same(state.get('final_full10_proof'),receipt['proof'])and state.get('model_optimizer_RNG_reloaded_as_cleanup')is False,'M5_SIDE_MEAN_PASS2_PARENT_STATE_INVARIANTS')
    original=read(basis['original432_plan']);or_result=read(basis['original432_result']);or_terminal=read(basis['original432_terminal']);require(plan.get('original_producer_plan')==basis['original432_plan']and original.get('lane')=='fit'and or_result.get('status')=='COMPLETE_V3_ISSUE_MIX_FIT'and or_terminal.get('status')=='COMPLETE'and or_terminal.get('exit_code')==0 and or_result.get('plan')==or_terminal.get('plan')==basis['original432_plan']and or_terminal.get('result')==basis['original432_result']and or_result['report']['scores']['PASS2']==basis['matched_original_PASS2']==plan.get('matched_original_PASS2'),'M5_SIDE_MEAN_PASS2_AUTHENTIC_ORIGINAL432_SCORE');old_score=read(basis['matched_original_PASS2']);require(old_score.get('phase')=='PASS2'and type(old_score.get('rows'))is int and old_score['rows']==20727,'M5_SIDE_MEAN_PASS2_MATCHED_PASS2_PHASE')
    expected_recipe=copy.deepcopy(source['recipe']);expected_recipe['passes']=2;require(same(plan.get('recipe'),expected_recipe)and same(plan['recipe'],design['recipe']),'M5_SIDE_MEAN_PASS2_UNCHANGED_RECIPE_SECOND_PASS');old=original['schedule'];prefix=source['schedule'];require(old['contract_sha256']==design['order']['original432_schedule_sha256']and prefix['contract_sha256']==design['order']['parent216_schedule_sha256']and design['order']['exact_source_take_indices_appended']==[216,431],'M5_SIDE_MEAN_PASS2_ORDER_SOURCE_SHA');expected=copy.deepcopy(prefix);expected.pop('contract_sha256')
    for k in('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags'):expected[k]+=copy.deepcopy(old[k][216:432])
    for k in('raw_permutation_state_sha256_by_pass','actual_sorted_partition_stream_state_sha256_by_pass'):expected[k].append(old[k][1])
    expected.update(schema_version='gx1_native_v3_fixed_continuation_schedule_v1',logical_batches=432,optimizer_updates=432,passes=2,skipped_batches=0,original_prefix_schedule_sha256=prefix['contract_sha256'],original_take_indices_appended=list(range(216,432)),order_mode='repeat_locked_original_second_pass_once');schedule=plan.get('schedule');require(same(schedule,seal(expected)),'M5_SIDE_MEAN_PASS2_EXACT_PREFIX_AND_SECOND_PASS');suffix=schedule['cohort_takes'][216:432];flat=[i for take in suffix for i in take];require(all(type(i)is int for i in flat)and sorted(flat)==list(range(20727))and all(all(a<b for a,b in zip(t,t[1:]))for t in suffix)and schedule['cohort_take_state_sha256_by_logical_batch'][216:432]==design['order']['suffix_take_state_sha256']and[i for i in range(216,432)if len(schedule['cohort_takes'][i])!=96]==design['order']['short_global_take_indices']==[428]and len(schedule['cohort_takes'][428])==87,'M5_SIDE_MEAN_PASS2_EXACT_SUFFIX_MEMBERSHIP')
    require(type(plan.get('starting_cursor'))is type(plan.get('ending_cursor'))is int and plan['starting_cursor']==216 and plan['ending_cursor']==432 and plan.get('actual_phase')=='FINAL432'and plan.get('numeric_owner_phase')=='PASS2'and plan.get('observer_enabled')is True and plan.get('pre_eval_checkpoint_enabled')is True and same(plan.get('checkpoint_cursors'),[432,432])and same(plan.get('checkpoint_names'),['PRE_EVAL432.pt','FINAL432.pt'])and same(plan.get('limits'),_native_v3_m5_side_mean_pass2_limits())and same(plan['limits'],design['limits']),'M5_SIDE_MEAN_PASS2_EXACT_25_BUDGET_CP_PHASE')
    meta=plan.get('metadata',{});require(type(meta)is dict and set(meta)=={'initial_plan','initial_receipt','parent_plan','parent_receipt','trajectory','runtime','target_contract'}and meta['initial_plan']==source['metadata']['initial_plan']and same(meta['initial_receipt'],source['metadata']['initial_receipt'])and meta['parent_plan']==source_ref and same(meta['parent_receipt'],receipt)and same(meta['target_contract'],source['metadata']['target_contract'])and meta['runtime'].get('source_commit')==plan['source_commit'],'M5_SIDE_MEAN_PASS2_THIN_METADATA');physical=copy.deepcopy(source['physical_metadata']);physical['runtime']=meta['runtime'];require(same(plan.get('physical_metadata'),physical)and plan.get('initial_plan')==source['initial_plan']and plan.get('initial_receipt')==source['initial_receipt']and same(plan.get('initial_reference'),source['initial_reference'])and plan.get('initial_score')==source['initial_score']and same(plan.get('selection'),source['selection']),'M5_SIDE_MEAN_PASS2_PHYSICAL_INITIAL_PROVENANCE')
    inputs=plan.get('inputs');require(type(inputs)is dict and all(inputs.get(k)==v for k,v in source['inputs'].items())and all(k in source['inputs']or k.startswith('m5_side_mean_pass2_')for k in inputs)and inputs.get('m5_side_mean_pass2_design')==design_ref,'M5_SIDE_MEAN_PASS2_INPUT_ROLES')
    for k,v in basis.items():require(inputs.get('m5_side_mean_pass2_'+k)==v,'M5_SIDE_MEAN_PASS2_BASIS_REFS')
    owners=plan.get('source_owners');new={'gx1/audit/native_future_state_m5_side_mean_pass2_v1.py','tests/test_native_m5_side_mean_pass2_v1.py','tests/test_native_m5_side_mean_pass2_guard_v1.py'};changed={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/audit/native_future_state_m5_side_mean_fit216_v1.py'};require(type(owners)is dict and set(owners)==set(source['source_owners'])|new and len(owners)==119,'M5_SIDE_MEAN_PASS2_EXACT_119_OWNERS')
    for n,h in owners.items():
        path=repo/n;require(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and path.is_file()and not path.is_symlink()and path.resolve()==path and type(h)is str and re.fullmatch('[0-9a-f]{64}',h)is not None and hashlib.sha256(path.read_bytes()).hexdigest()==h,'M5_SIDE_MEAN_PASS2_SOURCE_SHA')
        if n not in new|changed:require(h==source['source_owners'][n],'M5_SIDE_MEAN_PASS2_UNCHANGED_NUMERICAL_OWNERS')
    bridge=plan.get('guard_source_bridge',{});require(bridge==native_v3_m5_side_mean_pass2_guard_source_bridge({n:v['original_sha256']for n,v in bridge.get('owners',{}).items()},producer_commit=bridge.get('producer_commit')),'M5_SIDE_MEAN_PASS2_ADDITIVE_SOURCE_BRIDGE');trajectory=copy.deepcopy(source['metadata']['trajectory']);trajectory.pop('contract_sha256');trajectory.update(schema_version='gx1_v3_m5_side_mean_pass2_trajectory_v1',design=design_ref,recipe=plan['recipe'],schedule=schedule,source_owners=owners,runtime_compatibility={k:meta['runtime'][k]for k in('gpu','library_versions')},original_prefix_trajectory_sha256=source['metadata']['trajectory']['contract_sha256'],fixed_continuation_design=design_ref);require(same(meta['trajectory'],seal(trajectory)),'M5_SIDE_MEAN_PASS2_STRICT_PARENT_CHILD_TRAJECTORY')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');require(all(policy.get(k)is(not preflight and k in flags[:2])for k in flags),'M5_SIDE_MEAN_PASS2_EXACT_GLOBAL_FLAGS')
    for n,v in policy.items():
        if n.startswith('native_')and n!=_V3_M5_SIDE_MEAN_PASS2_STAGE and type(v)is dict:
            require(all(k not in v or v[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and('remaining_invocations'not in v or type(v['remaining_invocations'])is int and v['remaining_invocations']==0),'M5_SIDE_MEAN_PASS2_OLD_ROUTES_CLOSED');group=v.get('lane_gates',v.get('phase_gates',{}));require(type(group)is dict,'M5_SIDE_MEAN_PASS2_OLD_GROUP_TYPED')
            for oldgate in list(group.values())+([v['aggregation_completion']]if'aggregation_completion'in v else[]):require(type(oldgate)is dict and type(oldgate.get('remaining_invocations'))is int and oldgate['remaining_invocations']==0 and all(oldgate.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in oldgate or oldgate['optimizer_authorized']is False),'M5_SIDE_MEAN_PASS2_OLD_GROUP_CLOSED')
    parent_gate=policy.get(source['stage'],{});require(parent_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and parent_gate.get('plan')==source_ref and parent_gate.get('final_backup')==basis['completed_own216_FINAL_backup']and parent_gate.get('acceptance')==basis['completed_own216_acceptance'],'M5_SIDE_MEAN_PASS2_PARENT_CLOSED_BACKED');required=[v for k,v in basis.items()if k.startswith('completed_own216_')and k!='completed_own216_FINAL_backup']+[basis['own216_numeric_score'],basis['own216_comparison'],result['claim'],report['state_invariants'],report['final_score']];b=backup(basis['completed_own216_FINAL_backup'],required,source['source_owners'],'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003','FINAL');require(b['members_verified']==447 and b.get('candidate_checkpoint_produced')is True,'M5_SIDE_MEAN_PASS2_PARENT447_FINAL')
    own=policy.get(_V3_M5_SIDE_MEAN_PASS2_STAGE,{});gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_PASS2','plan':binding,'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False};require(own.get('design')==design_ref and own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(own.get(k)==v for k,v in gate.items()),'M5_SIDE_MEAN_PASS2_EXACT_ONE_USE_GATE')
    if not preflight:
        snapshot=evidence/'V3_M5_SIDE_MEAN_PASS2_ADMITTED_POLICY_20261128_002.json';require(_native_v3_development_read(snapshot,hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_SIDE_MEAN_PASS2_EXACT_ADMITTED_SNAPSHOT');require(type(own.get('source_qualification'))is dict and type(own.get('preflight'))is dict,'M5_SIDE_MEAN_PASS2_SOURCE_PREFLIGHT');backup(own['source_backup'],[binding,design_ref,own['source_qualification'],own['preflight']],owners,_V3_M5_SIDE_MEAN_PASS2_NAME,'SOURCE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution']}


def _native_v3_m5_side_mean_pass2_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_SIDE_MEAN_PASS2_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_SIDE_MEAN_PASS2_MIXED_ENV');fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_PASS2_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_pass2_execution(*,plan_sha256):
    bound=_native_v3_m5_side_mean_pass2_bound_plan(plan_sha256);proof=_native_v3_m5_side_mean_pass2_environment(plan_sha256);return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_pass2','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':False}


# END GX1 V3 M5 SIDE MEAN PASS2 GUARDS 20261128 001

# BEGIN GX1 V3 M5 SIDE MEAN FULL TAIL GUARDS 20261128 001
_V3_M5_SIDE_MEAN_FULL_TAIL_PARENT='50818122a55f7d279e6c48626f01d8141af63130'
_V3_M5_SIDE_MEAN_FULL_TAIL_NAME='NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_002'
_V3_M5_SIDE_MEAN_FULL_TAIL_STAGE=_V3_M5_SIDE_MEAN_FULL_TAIL_NAME.lower()
_V3_M5_SIDE_MEAN_FULL_TAIL_PROFILE='gx1_v3_m5_side_mean_full_tail_trainer20g_v1'
_V3_M5_SIDE_MEAN_FULL_TAIL_DESIGN={'path':'/home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001/V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_DESIGN_20261128_002.json','sha256':'428b623ab74593e643f1d32fc0f23d2fa782c0810f48eecf22409524674fd3b3'}
_V3_M5_SIDE_MEAN_FULL_TAIL_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_PASS2=false\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL=false\nNATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN PASS2 ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FULL TAIL ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_full_tail() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_full_tail_v1 \\\n    && "$4" == --v3-m5-side-mean-full-tail-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_002.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_full_tail() {\n  matches_bound_native_v3_m5_side_mean_full_tail "$@" || { echo \'FATAL: exact V3 M5 side mean FULL TAIL CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean FULL TAIL requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_002"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean FULL TAIL output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL=true\n  NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN FULL TAIL ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN PASS2 DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FULL TAIL DISPATCH 20261128 001\n  local m5_side_mean_full_tail_arg\n  for m5_side_mean_full_tail_arg in "$@"; do\n    case "$m5_side_mean_full_tail_arg" in\n      --v3-m5-side-mean-full-tail-plan-sha256|--v3-m5-side-mean-full-tail-plan-sha256=*) configure_native_v3_m5_side_mean_full_tail "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN FULL TAIL DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2="$NATIVE_V3_M5_SIDE_MEAN_PASS2" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL="$NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_PLAN_SHA256" \\\n'))


def _native_v3_m5_side_mean_full_tail_without_additions(current):
    current=_native_v3_m5_side_mean_full_train_without_additions(current)
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';value=current[name]
    begin='# BEGIN GX1 V3 M5 SIDE MEAN FULL TAIL GUARDS 20261128 001\n';end='# END GX1 V3 M5 SIDE MEAN FULL TAIL GUARDS 20261128 001\n\n'
    require(value.count(begin)==value.count(end)==1,'ONE_M5_FULL_TAIL_BLOCK');first,tail=value.split(begin);_,last=tail.split(end);value=first+last
    hook='    current=_native_v3_m5_side_mean_full_tail_without_additions(current)\n';require(value.count(hook)==1,'ONE_M5_FULL_TAIL_HOOK');current[name]=value.replace(hook,'',1)
    shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_SIDE_MEAN_FULL_TAIL_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_M5_FULL_TAIL_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def _native_v3_m5_side_mean_full_tail_runtime_fix(design):
    require=_native_v3_development_require;source=design['source'];basis=design['basis'];binding=basis['runtime_fix_source_qualification'];require(binding==source['runtime_fix_source_qualification'],'M5_FULL_TAIL_RUNTIME_FIX_REF');q=_native_v3_development_read(binding['path'],binding['sha256']);overrides=source['qualified_runtime_metadata_overrides'];names={'gx1/audit/native_future_state_m5_side_mean_full_train_v1.py','tests/test_native_m5_side_mean_full_train_v1.py'};original=source['original_122_source_owners'];accepted=source['accepted_122_source_owners']
    require(type(original)is dict and type(accepted)is dict and len(original)==len(accepted)==122 and set(original)==set(accepted)and type(overrides)is dict and set(overrides)==names and {n for n in original if original[n]!=accepted[n]}==names and all(set(v)=={'before_sha256','after_sha256'}and original[n]==v['before_sha256']and accepted[n]==v['after_sha256']for n,v in overrides.items()),'M5_FULL_TAIL_EXACT_TWO_RUNTIME_HASH_PAIRS')
    fields={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'};tests=q.get('tests',{});require(q.get('schema_version')=='gx1_m5_runtime_binding_fix_source_qualification_v1'and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_owners')=={n:v['after_sha256']for n,v in overrides.items()}and all(type(tests.get(k))is int and tests[k]==v for k,v in {'passed':29,'total':29,'pytest_exit_code':0}.items())and type(q.get('forbidden_attempt_counts'))is dict and set(q['forbidden_attempt_counts'])==fields and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values())and all(q.get(k)is True for k in('all6_global_flags_false','source_bytes_unchanged_during_test','no_new_plan_or_NATIVE_admission'))and q.get('ONLINE_model_input_loss_norm_prior_target_changes')is False and q.get('fresh_INITIAL_required_for_this_fix')is False and q.get('source_design')==basis['full_backend_source_design']and q.get('failed_consumed_plan')==basis['consumed001_plan']and q.get('original_FINAL_backup')==basis['consumed001_final_backup']and q.get('original_failure_acceptance')==basis['consumed001_acceptance'],'M5_FULL_TAIL_QUALIFIED_RUNTIME_FIX_ONLY')
    old_design=_native_v3_development_read(basis['consumed001_design']['path'],basis['consumed001_design']['sha256']);require(original==old_design['source']['accepted_122_source_owners'],'M5_FULL_TAIL_ORIGINAL_122_REFERENCE');return q


def _native_v3_m5_side_mean_full_tail_consumed001(design,policy,repo):
    require=_native_v3_development_require;b=design['basis']
    def read(v):return _native_v3_development_read(v['path'],v['sha256'])
    old_name='NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_001';old=read(b['consumed001_plan']);r=read(b['consumed001_result']);t=read(b['consumed001_terminal']);c=read(b['consumed001_claim']);s=read(b['consumed001_STATE']);a=read(b['consumed001_acceptance']);review=read(b['consumed001_failure_runtime_review']);backup=read(b['consumed001_final_backup']);gate=policy.get(old_name.lower(),{});error='ValueError:PROVIDER_HLC_LEARNING_M5_FULL_REAL_FULL_METADATA_RECIPE'
    require(old.get('run_id')==old_name and old.get('stage')==old_name.lower()and old.get('lane')=='technical_tail'and old.get('design')==b['consumed001_design']and r.get('status')==t.get('status')==a.get('status')=='FAILED_CONSUMED'and r.get('error')==error and r.get('report')is None and r.get('state_invariants')==b['consumed001_STATE']and r.get('state_publication_error')is None and type(t.get('exit_code'))is int and t['exit_code']==1 and r.get('plan')==t.get('plan')==c.get('plan')==a.get('plan')==b['consumed001_plan']and t.get('result')==a.get('result')==b['consumed001_result']and t.get('claim')==a.get('claim')==r.get('claim')==b['consumed001_claim']and a.get('terminal')==b['consumed001_terminal']and all(type(v.get('remaining_invocations'))is int and v['remaining_invocations']==0 and v.get('relaunch_allowed')is False for v in(t,c))and set(r.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in r['bookends'].values())and a.get('actual_process_gone')is True and a.get('all_bookends_pass')is True and a.get('hardware_guard_accepted')is False and a.get('counts')is None,'M5_FULL_TAIL_CONSUMED001_FAILED_PROVENANCE')
    require(s.get('status')=='FAILED_CONSUMED'and s.get('state_available')is False and all(k in s and s[k]is None for k in('counts','full_final_state_proof','model_constructions','optimizer_constructions'))and s.get('original_error')==error and s.get('model_optimizer_modes_RNG_reloaded_as_cleanup')is False,'M5_FULL_TAIL_CONSUMED001_NULL_STATE')
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');require(type(a.get('closed_global_flags'))is dict and set(a['closed_global_flags'])==set(flags)and all(v is False for v in a['closed_global_flags'].values())and type(a.get('admitted_global_flags'))is dict and all(a['admitted_global_flags'].get(k)is(k in flags[:2])for k in flags),'M5_FULL_TAIL_CONSUMED001_FLAGS')
    require(gate.get('status')=='CLOSED_CONSUMED_FAILED_CONSUMED'and type(gate.get('remaining_invocations'))is int and gate['remaining_invocations']==0 and all(gate.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized','main_fit_authorized'))and all(gate.get(k)==b[v]for k,v in {'plan':'consumed001_plan','design':'consumed001_design','result':'consumed001_result','terminal':'consumed001_terminal','acceptance':'consumed001_acceptance','final_backup':'consumed001_final_backup','failure_runtime_review':'consumed001_failure_runtime_review','runtime_fix_source_qualification':'runtime_fix_source_qualification'}.items()),'M5_FULL_TAIL_CONSUMED001_GATE_CLOSED');_native_v3_m5_side_mean_cold_parent_stopped(c['process_identity'])
    require(review.get('status')=='FAILED_CONSUMED_ORIGINAL_PRESERVED_RUNTIME_FIX_SOURCE_ONLY'and all(review.get(k)is True for k in('actual_process_gone','all6_bookends_true','all6_flags_false'))and all(review.get(k)is False for k in('MAIN_authorized','ONLINE_input_model_loss_norm_prior_target_changes','checkpoint_produced','native_B22_qualified','relaunch_001_allowed','fresh_INITIAL_needed_for_this_fix'))and review.get('failure')==error and all(review.get(k)==b[v]for k,v in {'plan':'consumed001_plan','result':'consumed001_result','terminal':'consumed001_terminal','claim':'consumed001_claim','state':'consumed001_STATE','original_FINAL_backup':'consumed001_final_backup','original_acceptance':'consumed001_acceptance','minimal_runtime_fix_source_qualification':'runtime_fix_source_qualification'}.items()),'M5_FULL_TAIL_CONSUMED001_REVIEW')
    root=Path('/home/andre2/GX1_RUNS')/old_name;require(old.get('output_root')==str(root)and root.is_dir()and not root.is_symlink()and root.resolve()==root and {p.name for p in root.iterdir()}=={'CLAIM.json','RESULT.json','TERMINAL.json','STATE_INVARIANTS.json'}and all(p.is_file()and not p.is_symlink()for p in root.iterdir()),'M5_FULL_TAIL_CONSUMED001_FOUR_JSON_NO_PT')
    manifest=read(backup['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files};required=[b[k]for k in('consumed001_plan','consumed001_design','consumed001_result','consumed001_terminal','consumed001_claim','consumed001_STATE','consumed001_acceptance')]+[{'path':str(repo/n),'sha256':h}for n,h in old['source_owners'].items()]
    require(backup.get('run_id')==old_name and backup.get('label')=='FINAL'and all(backup.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and backup.get('candidate_checkpoint_produced')is False and backup.get('legacy_checkpoint_initializer_used')is False and backup['manifest']['sha256']==backup.get('manifest_sha256')and type(backup.get('members_verified'))is int and backup['members_verified']==len(files)==len(members)==394 and all(Path(v['path']).suffix not in('.pt','.pth','.safetensors')for v in files)and all((v['path'],v['sha256'])in members for v in required),'M5_FULL_TAIL_CONSUMED001_FINAL394_NO_PT');return b['consumed001_final_backup']


def native_v3_m5_side_mean_full_tail_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_SIDE_MEAN_FULL_TAIL_PARENT):
    import ast,hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    require(producer_commit==_V3_M5_SIDE_MEAN_FULL_TAIL_PARENT,'M5_FULL_TAIL_BRIDGE_PARENT');before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo)for n in names};original={n:hashlib.sha256(v).hexdigest()for n,v in before.items()};require(producer_hashes==original,'M5_FULL_TAIL_BRIDGE_HASHES');now={n:(repo/n).read_text()for n in names};projected=_native_v3_m5_side_mean_full_tail_without_additions(now)
    require(all(projected[n].encode()==before[n]for n in names)and ast.dump(ast.parse(projected[names[0]]),include_attributes=False)==ast.dump(ast.parse(before[names[0]].decode()),include_attributes=False),'M5_FULL_TAIL_OLD_GUARDS_RAW_AST_EXACT')
    design=_native_v3_development_read(_V3_M5_SIDE_MEAN_FULL_TAIL_DESIGN['path'],_V3_M5_SIDE_MEAN_FULL_TAIL_DESIGN['sha256']);_native_v3_m5_side_mean_full_tail_runtime_fix(design);owners=design['source']['original_122_source_owners'];accepted=design['source']['accepted_122_source_owners'];overrides=design['source']['qualified_runtime_metadata_overrides'];require(type(owners)is dict and len(owners)==122 and set(names)<=set(owners),'M5_FULL_TAIL_122_ACCEPTED_OWNERS');unchanged={}
    for name,digest in owners.items():
        path=repo/name;require(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts and path.is_file()and not path.is_symlink()and path.resolve()==path,'M5_FULL_TAIL_CANONICAL_OLD_OWNER');old=subprocess.check_output(['git','show',producer_commit+':'+name],cwd=repo);require(hashlib.sha256(old).hexdigest()==digest,'M5_FULL_TAIL_ACCEPTED_SOURCE_BASE')
        if name not in names:
            require(hashlib.sha256(path.read_bytes()).hexdigest()==accepted[name],'M5_FULL_TAIL_ACCEPTED_CURRENT_NON_GUARD')
            if name not in overrides:require(path.read_bytes()==old,'M5_FULL_TAIL_OLD_NUMERICAL_BYTES');unchanged[name]=digest
    return {'producer_commit':producer_commit,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'old_122_source_owner_reference_sha256':dict(owners),'old_118_non_guard_source_owners_byte_unchanged':unchanged,'qualified_runtime_metadata_overrides':dict(overrides),'accepted_120_non_guard_source_owner_sha256':{n:h for n,h in accepted.items()if n not in names},'new_lane_requires_separate_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(now[n].encode()).hexdigest()}for n in names}}


def _native_v3_m5_side_mean_full_tail_bound_plan(plan_sha256):
    import copy,hashlib,json,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];name=_V3_M5_SIDE_MEAN_FULL_TAIL_NAME;stage=_V3_M5_SIDE_MEAN_FULL_TAIL_STAGE;design_ref=_V3_M5_SIDE_MEAN_FULL_TAIL_DESIGN
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(v):
        require(type(v)is dict and set(v)=={'path','sha256'}and type(v['path'])is str and Path(v['path']).is_absolute()and '..'not in Path(v['path']).parts and type(v['sha256'])is str and re.fullmatch('[0-9a-f]{64}',v['sha256'])is not None,'M5_FULL_TAIL_TYPED_REF');return _native_v3_development_read(v['path'],v['sha256'])
    def seal(v):return {**v,'contract_sha256':hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'M5_FULL_TAIL_SHA');preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-side-mean-full-tail-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_full_tail_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'M5_FULL_TAIL_EXACT_ARGV')
    binding={'path':str(repo/'configs/research'/(name+'.json')),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/name;evidence=output.parent/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';design=read(design_ref);basis=design['basis'];source=design['source'];parent_ref=basis['own_full_INITIAL_plan'];parent=read(parent_ref)
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_full_train_plan_v1'and plan.get('run_id')==name and plan.get('stage')==stage and plan.get('lane')=='technical_tail'and plan.get('output_root')==str(output),'M5_FULL_TAIL_IDENTITY');require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'M5_FULL_TAIL_FRESH_OUTPUT')
    require(design.get('schema_version')=='gx1_m5_full_tail_mechanics_design_v1'and design.get('experiment_id')==name and design.get('stage')==stage and plan.get('design')==design_ref and plan.get('source_design')==basis['full_backend_source_design']and design['plan']['admitted_policy_snapshot_path']==str(evidence/(name+'_ADMITTED_POLICY.json')),'M5_FULL_TAIL_EXACT_DESIGNS')
    require(plan.get('source_commit')==subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()and same(plan.get('execution'),_native_v3_development_execution('warm'))and same(plan['execution'],design['execution'])and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_FULL_TAIL_PROFILE,'M5_FULL_TAIL_FROZEN_EXECUTION')
    require(same(plan.get('scope'),design['scope'])and plan.get('training_objective')==design['training_objective']=='M5_side_mean'and plan.get('backbone_gradient_policy','MISSING')is None and same(plan.get('model_contract'),design['model_contract'])and same(plan['model_contract'],parent['model_contract'])and same(plan.get('physical_input_identity'),design['physical_input_identity'])and same(plan['physical_input_identity'],parent['physical_input_identity'])and same(plan.get('recipe'),design['recipe'])and same(plan['recipe'],parent['training_recipe']),'M5_FULL_TAIL_FIXED_CANDIDATE_SCOPE')
    require(same(plan.get('limits'),design['limits'])and len(plan['limits'])==25 and all(type(v)is int for v in plan['limits'].values())and plan['limits']['model_forwards']==plan['limits']['backward_calls']==plan['limits']['optimizer_steps']==plan['limits']['observer_records']==2 and plan['limits']['checkpoint_writes']==1 and all(plan['limits'][k]==0 for k in('checkpoint_loads','model_restores','scoring_forwards','autograd_calls','CONTROL_VAL_TEST_rows')),'M5_FULL_TAIL_EXACT_25_COUNTS')
    require(type(plan.get('starting_cursor'))is type(plan.get('ending_cursor'))is int and plan['starting_cursor']==0 and plan['ending_cursor']==2 and same(plan.get('selected_full_batch_indices'),[0,3693])and same(plan.get('checkpoint_cursors'),[2])and same(plan.get('checkpoint_names'),['POST_TAIL002.pt'])and plan.get('observer_enabled')is True and plan.get('technical_weights_never_MAIN_initializer')is True,'M5_FULL_TAIL_EXACT_TECHNICAL_CURSOR_CP')
    acceptance=read(basis['full_backend_source_acceptance']);qualification=read(basis['full_backend_source_qualification']);require(acceptance.get('status')=='PASS_SOURCE_ONLY_NOT_MAIN_READY'and acceptance.get('qualification')==basis['full_backend_source_qualification']and acceptance.get('source_design')==basis['full_backend_source_design']and qualification.get('status')=='PASS_SOURCE_ONLY'and qualification.get('native_MAIN_ready')is False and qualification.get('native_tail_NN_admitted')is False and all(type(v)is int and v==0 for v in qualification['forbidden_attempt_counts'].values())and all(v is True for v in qualification['syntax'].values()),'M5_FULL_TAIL_QUALIFIED_FROZEN_BACKEND')
    _native_v3_m5_side_mean_full_tail_runtime_fix(design)
    require(plan.get('source_reference_plan')==source['accepted_parent_plan']and plan.get('backend_source_acceptance')==basis['full_backend_source_acceptance']and plan.get('backend_source_qualification')==basis['full_backend_source_qualification'],'M5_FULL_TAIL_BACKEND_REFS')
    receipt=read(basis['own_full_INITIAL_receipt']);result=read(basis['own_full_INITIAL_result']);terminal=read(basis['own_full_INITIAL_terminal']);accepted=read(basis['own_full_INITIAL_acceptance']);state=read(basis['own_full_INITIAL_STATE']);claim=read(result['claim'])
    require(result.get('status')=='COMPLETE_V3_M5_SIDE_MEAN_INITIAL'and result.get('error')is None and terminal.get('status')==accepted.get('status')=='COMPLETE'and terminal.get('exit_code')==0 and result.get('plan')==terminal.get('plan')==accepted.get('plan')==claim.get('plan')==parent_ref and terminal.get('result')==accepted.get('result')==basis['own_full_INITIAL_result']and terminal.get('claim')==accepted.get('claim')==result['claim']and accepted.get('terminal')==basis['own_full_INITIAL_terminal']and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())and all(accepted.get(k)is True for k in('actual_process_gone','all_bookends_pass','hardware_guard_accepted')),'M5_FULL_TAIL_OWN_INITIAL_COMPLETE');_native_v3_m5_side_mean_cold_parent_stopped(claim['process_identity'])
    require(state.get('status')=='PASS'and same(state.get('before'),state.get('after'))and all(v is True for v in state['checks'].values())and receipt==result['report']['initial_reference']and result['report']['initial_checkpoint']==basis['own_full_INITIAL_receipt']and receipt.get('plan')==parent_ref and type(receipt.get('optimizer_updates'))is int and receipt['optimizer_updates']==0 and receipt.get('initial_only')is True and receipt.get('physical_input_identity')==plan['physical_input_identity']and receipt.get('model_contract_sha256')==plan['model_contract']['contract_sha256'],'M5_FULL_TAIL_AUTHENTIC_FRESH_INITIAL')
    require(plan.get('initial_plan')==parent_ref and plan.get('initial_receipt')==basis['own_full_INITIAL_receipt']and same(plan.get('initial_reference'),receipt)and plan.get('initial_score')==basis['own_full_INITIAL_whole_score']==result['report']['initial']and read(plan['initial_score'])['rows']==354550 and plan.get('whole_review_spec')==parent['inputs']['whole_review_spec'],'M5_FULL_TAIL_WHOLE_NOT_COHORT_INITIAL')
    meta=plan.get('metadata');require(type(meta)is dict and set(meta)=={'runtime','trajectory','target_contract'}and type(meta['runtime'])is dict and meta['runtime'].get('source_commit')==plan['source_commit']and same(meta['target_contract'],parent['physical_metadata']['target_contract']),'M5_FULL_TAIL_THIN_METADATA');physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=meta['runtime'];require(same(plan.get('physical_metadata'),physical),'M5_FULL_TAIL_PHYSICAL_METADATA')
    clock=read(basis['full_clock_seal']);canonical=read(clock['qualified_clock_plan'])['schedule'];require(same(canonical,seal({k:v for k,v in canonical.items()if k!='contract_sha256'}))and canonical['passes']==1 and canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['drop_last']is False and canonical['shuffle']is False and len(clock['batches'])==3694 and all(type(v)is bool and v is True for v in canonical['update_flags'])and all(b['batch']==i and b['start']==i*96 and b['stop']==min((i+1)*96,354550)and b['rows']==b['stop']-b['start']and b['issue_ns_sha256']==canonical['batch_issue_ns_sha256'][i]and b['qualified_source_rows_sha256_reused']==canonical['batch_source_rows_sha256'][i]for i,b in enumerate(clock['batches'])),'M5_FULL_TAIL_AUTHENTIC_3694_CLOCK')
    expected={k:copy.deepcopy(v)for k,v in canonical.items()if k not in('contract_sha256','batch_issue_ns_sha256','batch_source_rows_sha256','update_flags')};expected.update(schema_version='gx1_m5_full_tail_mechanics_schedule_v1',logical_batches=2,optimizer_updates=2,selected_full_batch_indices=[0,3693],full_schedule_sha256=canonical['contract_sha256'])
    for k in('batch_issue_ns_sha256','batch_source_rows_sha256','update_flags'):expected[k]=[canonical[k][i]for i in(0,3693)]
    require(same(plan.get('schedule'),seal(expected)),'M5_FULL_TAIL_EXACT_SUBSET_SCHEDULE');inputs=plan.get('inputs');require(type(inputs)is dict and all(inputs.get(k)==v for k,v in parent['inputs'].items())and all(k in parent['inputs']or k.startswith('m5_side_mean_full_tail_')for k in inputs)and inputs.get('m5_side_mean_full_tail_design')==design_ref,'M5_FULL_TAIL_INPUT_ROLES')
    for k,v in basis.items():require(inputs.get('m5_side_mean_full_tail_'+k)==v,'M5_FULL_TAIL_BASIS_ROLES');read(v)
    owners=plan.get('source_owners');old=source['accepted_122_source_owners'];new=set(source['new_paths']);guards={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'};require(type(owners)is dict and len(old)==122 and len(owners)==125 and new=={'gx1/audit/native_future_state_m5_side_mean_full_tail_v1.py','tests/test_native_m5_side_mean_full_tail_v1.py','tests/test_native_m5_side_mean_full_tail_guard_v1.py'}and set(owners)==set(old)|new and set(source['permitted_old_changes'])==guards,'M5_FULL_TAIL_EXACT_125_OWNERS')
    for n,h in owners.items():
        path=repo/n;require(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and path.is_file()and not path.is_symlink()and path.resolve()==path and type(h)is str and re.fullmatch('[0-9a-f]{64}',h)is not None and hashlib.sha256(path.read_bytes()).hexdigest()==h,'M5_FULL_TAIL_SOURCE_SHA')
        if n not in new|guards:require(h==old[n],'M5_FULL_TAIL_OLD_NUMERICAL_IDENTITY')
    bridge=plan.get('guard_source_bridge',{});require(bridge==native_v3_m5_side_mean_full_tail_guard_source_bridge({n:v['original_sha256']for n,v in bridge.get('owners',{}).items()},producer_commit=bridge.get('producer_commit')),'M5_FULL_TAIL_ADDITIVE_SOURCE_BRIDGE')
    trajectory={'schema_version':'gx1_v3_m5_side_mean_full_tail_trajectory_v1','source_design':plan['source_design'],'initial_plan':parent_ref,'initial_receipt':basis['own_full_INITIAL_receipt'],'schedule':plan['schedule'],'recipe':plan['recipe'],'model_contract':plan['model_contract'],'physical_input_identity':plan['physical_input_identity'],'lane':'technical_tail','source_owners':owners,'runtime_compatibility':{k:meta['runtime'][k]for k in('gpu','library_versions')}};require(same(meta['trajectory'],seal(trajectory)),'M5_FULL_TAIL_EXACT_TRAJECTORY')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');require(all(policy.get(k)is(not preflight and k in flags[:2])for k in flags),'M5_FULL_TAIL_EXACT_GLOBAL_FLAGS')
    for n,v in policy.items():
        if n.startswith('native_')and n!=stage and type(v)is dict:
            require(all(k not in v or v[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','main_fit_authorized'))and('remaining_invocations'not in v or type(v['remaining_invocations'])is int and v['remaining_invocations']==0),'M5_FULL_TAIL_OLD_ROUTES_CLOSED');group=v.get('lane_gates',v.get('phase_gates',{}));require(type(group)is dict,'M5_FULL_TAIL_OLD_GROUP_TYPED')
            for oldgate in list(group.values())+([v['aggregation_completion']]if'aggregation_completion'in v else[]):require(type(oldgate)is dict and type(oldgate.get('remaining_invocations'))is int and oldgate['remaining_invocations']==0 and all(oldgate.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in oldgate or oldgate['optimizer_authorized']is False),'M5_FULL_TAIL_OLD_GROUP_CLOSED')
    _native_v3_m5_side_mean_full_tail_consumed001(design,policy,repo)
    parent_gate=policy.get(parent['stage'],{});require(parent_gate.get('status')=='CLOSED_CONSUMED_COMPLETE'and parent_gate.get('plan')==parent_ref and parent_gate.get('acceptance')==basis['own_full_INITIAL_acceptance'],'M5_FULL_TAIL_INITIAL_CLOSED')
    own=policy.get(stage,{});gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TAIL','plan':binding,'lane':'technical_tail','source_design':plan['source_design'],'design':design_ref,'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False};require(own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(own.get(k)==v for k,v in gate.items()),'M5_FULL_TAIL_EXACT_ONE_USE_GATE')
    if not preflight:
        require(_native_v3_development_read(evidence/(name+'_ADMITTED_POLICY.json'),hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_FULL_TAIL_EXACT_ADMITTED_SNAPSHOT');require(type(own.get('source_qualification'))is dict and type(own.get('preflight'))is dict,'M5_FULL_TAIL_SOURCE_PREFLIGHT');backup=read(own['source_backup']);manifest=read(backup['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files};required=[binding,design_ref,plan['source_design'],own['source_qualification'],own['preflight']]+list(basis.values())+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()]
        require(backup.get('run_id')==name and backup.get('label')=='SOURCE'and all(backup.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and backup['manifest']['sha256']==backup.get('manifest_sha256')and type(backup.get('members_verified'))is int and backup['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required),'M5_FULL_TAIL_SOURCE_BACKUP_COVERAGE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution'],'lane':'technical_tail'}


def _native_v3_m5_side_mean_full_tail_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_FULL_TAIL_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_FULL_TAIL_MIXED_ENV');fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_FULL_TAIL_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_full_tail_execution(*,plan_sha256):
    bound=_native_v3_m5_side_mean_full_tail_bound_plan(plan_sha256);proof=_native_v3_m5_side_mean_full_tail_environment(plan_sha256);return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_full_tail','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':False}

# END GX1 V3 M5 SIDE MEAN FULL TAIL GUARDS 20261128 001

# BEGIN GX1 V3 M5 SIDE MEAN FULL TRAIN GUARDS 20261128 001
_V3_M5_SIDE_MEAN_FULL_TRAIN_PARENT='dea7fcf0726fafb247447b4a807dc8fa6c14d0f7'
_V3_M5_SIDE_MEAN_FULL_TRAIN_NAME='NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_20261128_001'
_V3_M5_SIDE_MEAN_FULL_TRAIN_STAGE=_V3_M5_SIDE_MEAN_FULL_TRAIN_NAME.lower()
_V3_M5_SIDE_MEAN_FULL_TRAIN_PROFILE='gx1_v3_m5_side_mean_full_train_trainer20g_v1'
_V3_M5_SIDE_MEAN_FULL_TRAIN_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL=false\n', 'before', 'NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN=false\nNATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FULL TAIL ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FULL TRAIN ROUTE 20261128 001\nmatches_bound_native_v3_m5_side_mean_full_train() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_full_run_v1 \\\n    && "$4" == --v3-m5-side-mean-full-train-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_20261128_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_side_mean_full_train() {\n  matches_bound_native_v3_m5_side_mean_full_train "$@" || { echo \'FATAL: exact V3 M5 side mean FULL TRAIN CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 side mean FULL TRAIN requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_20261128_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 side mean FULL TRAIN output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN=true\n  NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 SIDE MEAN FULL TRAIN ROUTE 20261128 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FULL TAIL DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 SIDE MEAN FULL TRAIN DISPATCH 20261128 001\n  local m5_side_mean_full_train_arg\n  for m5_side_mean_full_train_arg in "$@"; do\n    case "$m5_side_mean_full_train_arg" in\n      --v3-m5-side-mean-full-train-plan-sha256|--v3-m5-side-mean-full-train-plan-sha256=*) configure_native_v3_m5_side_mean_full_train "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 SIDE MEAN FULL TRAIN DISPATCH 20261128 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL="$NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN="$NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN" \\\n  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_PLAN_SHA256="$NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_PLAN_SHA256" \\\n'))


def _native_v3_m5_side_mean_full_train_execution():
    value=_native_v3_development_execution('warm')
    value.update(outer_seconds=12000,internal_seconds=11970)
    return value


def _native_v3_m5_side_mean_full_train_without_additions(current):
    current=_native_v3_m5_technical_only_initial_without_additions(current)
    require=_native_v3_development_require;current=dict(current)
    name='gx1/contracts/gx1_capped_execution_v1.py';value=current[name]
    begin='# BEGIN GX1 V3 M5 SIDE MEAN FULL TRAIN GUARDS 20261128 001\n'
    end='# END GX1 V3 M5 SIDE MEAN FULL TRAIN GUARDS 20261128 001\n\n'
    require(value.count(begin)==value.count(end)==1,'ONE_M5_FULL_TRAIN_BLOCK')
    first,tail=value.split(begin);_,last=tail.split(end);value=first+last
    hook='    current=_native_v3_m5_side_mean_full_train_without_additions(current)\n'
    require(value.count(hook)==1,'ONE_M5_FULL_TRAIN_HOOK');current[name]=value.replace(hook,'',1)
    shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_SIDE_MEAN_FULL_TRAIN_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_M5_FULL_TRAIN_SHELL_ADDITION')
        shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell
    return current


def native_v3_m5_side_mean_full_train_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_SIDE_MEAN_FULL_TRAIN_PARENT):
    import ast,hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')
    require(producer_commit==_V3_M5_SIDE_MEAN_FULL_TRAIN_PARENT,'M5_FULL_TRAIN_BRIDGE_PARENT')
    before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo)for n in names}
    original={n:hashlib.sha256(v).hexdigest()for n,v in before.items()}
    require(producer_hashes==original,'M5_FULL_TRAIN_BRIDGE_HASHES')
    now={n:(repo/n).read_text()for n in names};projected=_native_v3_m5_side_mean_full_train_without_additions(now)
    require(all(projected[n].encode()==before[n]for n in names)and ast.dump(ast.parse(projected[names[0]]),include_attributes=False)==ast.dump(ast.parse(before[names[0]].decode()),include_attributes=False),'M5_FULL_TRAIN_OLD_GUARDS_BYTE_AST_EXACT')
    return {'producer_commit':producer_commit,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'new_lane_requires_separate_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(now[n].encode()).hexdigest()}for n in names}}


def _native_v3_m5_side_mean_full_train_bound_plan(plan_sha256):
    """Independent execution boundary plus the metadata-only canonical builder."""
    import hashlib,json,subprocess
    from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as run
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    name=_V3_M5_SIDE_MEAN_FULL_TRAIN_NAME;stage=_V3_M5_SIDE_MEAN_FULL_TRAIN_STAGE
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(v):
        require(type(v)is dict and set(v)=={'path','sha256'}and type(v['path'])is str and Path(v['path']).is_absolute()and '..'not in Path(v['path']).parts and type(v['sha256'])is str and re.fullmatch('[0-9a-f]{64}',v['sha256'])is not None,'M5_FULL_TRAIN_TYPED_REF')
        return _native_v3_development_read(v['path'],v['sha256'])
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'M5_FULL_TRAIN_SHA')
    preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-side-mean-full-train-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_full_run_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'M5_FULL_TRAIN_EXACT_ARGV')
    binding={'path':str(repo/'configs/research'/(name+'.json')),'sha256':plan_sha256};plan=read(binding)
    output=Path('/home/andre2/GX1_RUNS')/name;evidence=output.parent/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_full_train_plan_v1'and plan.get('run_id')==name and plan.get('stage')==stage and plan.get('lane')=='main'and plan.get('output_root')==str(output),'M5_FULL_TRAIN_IDENTITY')
    require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'M5_FULL_TRAIN_FRESH_OUTPUT')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    require(plan.get('source_commit')==head and same(plan.get('execution'),_native_v3_m5_side_mean_full_train_execution())and plan.get('execution_profile')==_V3_M5_SIDE_MEAN_FULL_TRAIN_PROFILE,'M5_FULL_TRAIN_FROZEN_EXECUTION')
    canonical=run.build_plan(plan['metadata']['runtime'],source_commit=head,known_by_use_data_clearance=plan.get('known_by_use_data_clearance'))
    require(same(plan,canonical),'M5_FULL_TRAIN_CANONICAL_METADATA_PLAN')
    design=read(plan['design']);require(design.get('schema_version')=='gx1_m5_full_train_execution_design_v1'and design.get('experiment_id')==name and design.get('stage')==stage and plan['design']==run.DESIGN,'M5_FULL_TRAIN_EXACT_DESIGN')
    owners=plan.get('source_owners');require(type(owners)is dict and len(owners)==129,'M5_FULL_TRAIN_129_OWNERS')
    for n,h in owners.items():
        require(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and type(h)is str and re.fullmatch('[0-9a-f]{64}',h)is not None,'M5_FULL_TRAIN_TYPED_SOURCE')
        path=repo/n;require(path.is_file()and not path.is_symlink()and path.resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==h,'M5_FULL_TRAIN_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});require(bridge==native_v3_m5_side_mean_full_train_guard_source_bridge({n:v['original_sha256']for n,v in bridge.get('owners',{}).items()},producer_commit=bridge.get('producer_commit')),'M5_FULL_TRAIN_ADDITIVE_SOURCE_BRIDGE')
    qref=plan.get('main_source_qualification');require(type(qref)is dict and qref.get('path')==str(evidence/'V3_M5_SIDE_MEAN_FULL_RUN_SOURCE_QUALIFICATION_20261128_001.json'),'M5_FULL_TRAIN_FIXED_QUALIFICATION')
    q=read(qref);fields={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
    require(q.get('status')=='PASS_SOURCE_ONLY_NOT_MAIN_READY'and q.get('design')==plan['design']and q.get('source_design')==plan['source_design']and same(q.get('source_owners'),owners)and type(q.get('forbidden_attempt_counts'))is dict and set(q['forbidden_attempt_counts'])==fields and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values())and q.get('all6_flags_false')is True and q.get('no_new_plan_or_NATIVE_admission')is True,'M5_FULL_TRAIN_QUALIFIED_SOURCE')
    clearance=plan.get('known_by_use_data_clearance');proof=read(clearance)
    require(proof.get('status')=='PASS'and proof.get('known_by_use_qualified')is True and proof.get('data_scope_waiver_granted')is False and same(proof.get('physical_input_identity'),plan['physical_input_identity'])and same(proof.get('source_snapshot'),plan['physical_metadata']['source_snapshot']),'M5_FULL_TRAIN_DATA_CLEARANCE_NOT_WAIVER')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path)
    flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
    require(all(policy.get(k)is(not preflight and k in flags[:4])for k in flags),'M5_FULL_TRAIN_EXACT_GLOBAL_FLAGS')
    for n,v in policy.items():
        if n.startswith('native_')and n!=stage and type(v)is dict:
            require(all(k not in v or v[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','main_fit_authorized'))and('remaining_invocations'not in v or type(v['remaining_invocations'])is int and v['remaining_invocations']==0),'M5_FULL_TRAIN_OLD_ROUTES_CLOSED')
            group=v.get('lane_gates',v.get('phase_gates',{}));require(type(group)is dict,'M5_FULL_TRAIN_OLD_GROUP_TYPED')
            for old in list(group.values())+([v['aggregation_completion']]if'aggregation_completion'in v else[]):
                require(type(old)is dict and type(old.get('remaining_invocations'))is int and old['remaining_invocations']==0 and all(old.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in old or old['optimizer_authorized']is False),'M5_FULL_TRAIN_OLD_GROUP_CLOSED')
    own=policy.get(stage,{});expected={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TRAIN','plan':binding,'lane':'main','source_design':plan['source_design'],'design':plan['design'],'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'main_fit_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False,'known_by_use_data_clearance':clearance,'source_qualification':qref}
    require(own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(same(own.get(k),v)for k,v in expected.items()),'M5_FULL_TRAIN_EXACT_ONE_USE_GATE')
    if not preflight:
        require(_native_v3_development_read(evidence/(name+'_ADMITTED_POLICY.json'),hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'M5_FULL_TRAIN_EXACT_ADMITTED_SNAPSHOT')
        require(type(own.get('preflight'))is dict,'M5_FULL_TRAIN_PREFLIGHT_REQUIRED');backup=read(own['source_backup']);manifest=read(backup['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files}
        required=[binding,plan['design'],plan['source_design'],qref,clearance,own['preflight']]+list(design['basis'].values())+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()]
        require(backup.get('run_id')==name and backup.get('label')=='SOURCE'and all(backup.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and backup['manifest']['sha256']==backup.get('manifest_sha256')and type(backup.get('members_verified'))is int and backup['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required),'M5_FULL_TRAIN_SOURCE_BACKUP_COVERAGE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution'],'lane':'main'}


def _native_v3_m5_side_mean_full_train_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN'
    expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_M5_FULL_TRAIN_ENV')
    require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'M5_FULL_TRAIN_MIXED_ENV')
    fields={'MAX_WALL_SECONDS':12000,'MODEL_MAX_WALL_SECONDS':11970,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    require(all(os.environ.get(k)==v for k,v in expected.items()),'M5_FULL_TRAIN_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_full_train_execution(*,plan_sha256):
    bound=_native_v3_m5_side_mean_full_train_bound_plan(plan_sha256)
    proof=_native_v3_m5_side_mean_full_train_environment(plan_sha256)
    return {**proof,**bound,'kind':'provider_hlc_v3_m5_side_mean_full_train','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':not bound['preflight']}

# END GX1 V3 M5 SIDE MEAN FULL TRAIN GUARDS 20261128 001

# BEGIN GX1 V3 M5 TECHNICAL ONLY INITIAL GUARDS 20261129 001
_V3_M5_TECHNICAL_ONLY_INITIAL_PARENT='030289879ae45f3ff9b2a5dee8c032117c5fdc38'
_V3_M5_TECHNICAL_ONLY_INITIAL_NAME='NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_20261129_002'
_V3_M5_TECHNICAL_ONLY_INITIAL_STAGE=_V3_M5_TECHNICAL_ONLY_INITIAL_NAME.lower()
_V3_M5_TECHNICAL_ONLY_INITIAL_PROFILE='gx1_v3_m5_technical_only_initial_trainer20g_v1'
_V3_M5_TECHNICAL_ONLY_INITIAL_SHELL_ADDITIONS=(('NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN=false\n', 'before', 'NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL=false\nNATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FULL TRAIN ROUTE 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 TECHNICAL ONLY INITIAL ROUTE 20261129 001\nmatches_bound_native_v3_m5_technical_only_initial() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_technical_only_initial_v1 \\\n    && "$4" == --v3-m5-technical-only-initial-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_20261129_002.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_technical_only_initial() {\n  matches_bound_native_v3_m5_technical_only_initial "$@" || { echo \'FATAL: exact V3 M5 technical-only INITIAL CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 technical-only INITIAL requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_20261129_002"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 technical-only INITIAL output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL=true\n  NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=3600\n  TRAINER_MODEL_MAX_WALL_SECONDS=3570\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 TECHNICAL ONLY INITIAL ROUTE 20261129 001\n\n'), ('# BEGIN GX1 V3 M5 SIDE MEAN FULL TRAIN DISPATCH 20261128 001\n', 'before', '# BEGIN GX1 V3 M5 TECHNICAL ONLY INITIAL DISPATCH 20261129 001\n  local technical_only_initial_arg\n  for technical_only_initial_arg in "$@"; do\n    case "$technical_only_initial_arg" in\n      --v3-m5-technical-only-initial-plan-sha256|--v3-m5-technical-only-initial-plan-sha256=*) configure_native_v3_m5_technical_only_initial "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 TECHNICAL ONLY INITIAL DISPATCH 20261129 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN="$NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL="$NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_PLAN_SHA256="$NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_PLAN_SHA256" \\\n'))


def _native_v3_m5_technical_only_initial_execution():
    return _native_v3_m5_side_mean_initial_execution()


def _native_v3_m5_technical_only_initial_without_additions(current):
    current=_native_v3_m5_technical_only_full_train_without_additions(current)
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';value=current[name]
    begin='# BEGIN GX1 V3 M5 TECHNICAL ONLY INITIAL GUARDS 20261129 001\n';end='# END GX1 V3 M5 TECHNICAL ONLY INITIAL GUARDS 20261129 001\n\n'
    require(value.count(begin)==value.count(end)==1,'ONE_TECHNICAL_INITIAL_BLOCK');first,tail=value.split(begin);_,last=tail.split(end);value=first+last
    hook='    current=_native_v3_m5_technical_only_initial_without_additions(current)\n';require(value.count(hook)==1,'ONE_TECHNICAL_INITIAL_HOOK');current[name]=value.replace(hook,'',1);shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_TECHNICAL_ONLY_INITIAL_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_TECHNICAL_INITIAL_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def native_v3_m5_technical_only_initial_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_TECHNICAL_ONLY_INITIAL_PARENT):
    import ast,hashlib,subprocess
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh');require(producer_commit==_V3_M5_TECHNICAL_ONLY_INITIAL_PARENT,'TECHNICAL_INITIAL_BRIDGE_PARENT');before={n:subprocess.check_output(['git','show',producer_commit+':'+n],cwd=repo)for n in names};original={n:hashlib.sha256(v).hexdigest()for n,v in before.items()};require(producer_hashes==original,'TECHNICAL_INITIAL_BRIDGE_HASHES');now={n:(repo/n).read_text()for n in names};projected=_native_v3_m5_technical_only_initial_without_additions(now)
    require(all(projected[n].encode()==before[n]for n in names)and ast.dump(ast.parse(projected[names[0]]),include_attributes=False)==ast.dump(ast.parse(before[names[0]].decode()),include_attributes=False),'TECHNICAL_INITIAL_OLD_GUARDS_BYTE_AST_EXACT')
    return {'producer_commit':producer_commit,'old_guard_routes_preserved':True,'old_numeric_resource_environment_function_unchanged':True,'new_INITIAL_requires_exact_admission':True,'owners':{n:{'original_sha256':original[n],'current_sha256':hashlib.sha256(now[n].encode()).hexdigest()}for n in names}}


def _native_v3_m5_technical_only_initial_bound_plan(plan_sha256):
    import hashlib,json,subprocess
    from gx1.audit import native_future_state_technical_only_initial_v1 as run
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];name=_V3_M5_TECHNICAL_ONLY_INITIAL_NAME;stage=_V3_M5_TECHNICAL_ONLY_INITIAL_STAGE
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(v):
        require(type(v)is dict and set(v)=={'path','sha256'}and type(v['path'])is str and Path(v['path']).is_absolute()and '..'not in Path(v['path']).parts and type(v['sha256'])is str and re.fullmatch('[0-9a-f]{64}',v['sha256'])is not None,'TECHNICAL_INITIAL_TYPED_REF');return _native_v3_development_read(v['path'],v['sha256'])
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'TECHNICAL_INITIAL_SHA');preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-technical-only-initial-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_technical_only_initial_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'TECHNICAL_INITIAL_EXACT_ARGV');binding={'path':str(repo/'configs/research'/(name+'.json')),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/name;evidence=output.parent/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    require(plan.get('schema_version')==run.SCHEMA and plan.get('run_id')==name and plan.get('stage')==stage and plan.get('output_root')==str(output),'TECHNICAL_INITIAL_IDENTITY');require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'TECHNICAL_INITIAL_FRESH_OUTPUT');head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();require(plan.get('source_commit')==head and same(plan.get('execution'),_native_v3_m5_technical_only_initial_execution())and plan.get('execution_profile')==_V3_M5_TECHNICAL_ONLY_INITIAL_PROFILE,'TECHNICAL_INITIAL_FROZEN_EXECUTION');require(same(plan,run.build_plan(plan['metadata']['runtime'],source_commit=head)),'TECHNICAL_INITIAL_CANONICAL_METADATA_PLAN')
    require(plan.get('design')==run.DESIGN,'TECHNICAL_INITIAL_BOUND_DESIGN');design=read(plan['design']);require(design.get('experiment_id')==name and design.get('stage')==stage and design.get('limits')==run.operation_limits(),'TECHNICAL_INITIAL_DESIGN_COUNTS');owners=plan.get('source_owners');require(type(owners)is dict and owners,'TECHNICAL_INITIAL_SOURCE_OWNERS')
    for n,h in owners.items():
        require(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and type(h)is str and re.fullmatch('[0-9a-f]{64}',h)is not None,'TECHNICAL_INITIAL_TYPED_SOURCE');path=repo/n;require(path.is_file()and not path.is_symlink()and path.resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==h,'TECHNICAL_INITIAL_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});require(bridge==native_v3_m5_technical_only_initial_guard_source_bridge({n:v['original_sha256']for n,v in bridge.get('owners',{}).items()},producer_commit=bridge.get('producer_commit')),'TECHNICAL_INITIAL_SOURCE_BRIDGE');qref=plan.get('source_qualification');require(type(qref)is dict and qref.get('path')==str(run.SOURCE_QUALIFICATION_PATH),'TECHNICAL_INITIAL_FIXED_QUALIFICATION');q=read(qref);fields={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'};require(q.get('status')=='PASS_SOURCE_ONLY'and q.get('design')==plan['design']and same(q.get('source_owners'),owners)and type(q.get('forbidden_attempt_counts'))is dict and set(q['forbidden_attempt_counts'])==fields and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values())and q.get('all6_flags_false')is True and q.get('no_plan_ROOT_or_CLAIM_created')is True,'TECHNICAL_INITIAL_QUALIFIED_SOURCE')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');require(all(policy.get(k)is False for k in flags),'TECHNICAL_INITIAL_ALL6_GLOBAL_FLAGS_FALSE')
    for n,v in policy.items():
        if n.startswith('native_')and n!=stage and type(v)is dict:
            require(all(k not in v or v[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','main_fit_authorized'))and('remaining_invocations'not in v or type(v['remaining_invocations'])is int and v['remaining_invocations']==0),'TECHNICAL_INITIAL_OLD_ROUTES_CLOSED');group=v.get('lane_gates',v.get('phase_gates',{}));require(type(group)is dict,'TECHNICAL_INITIAL_OLD_GROUP_TYPED')
            for old in list(group.values())+([v['aggregation_completion']]if'aggregation_completion'in v else[]):require(type(old)is dict and type(old.get('remaining_invocations'))is int and old['remaining_invocations']==0 and all(old.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in old or old['optimizer_authorized']is False),'TECHNICAL_INITIAL_OLD_GROUP_CLOSED')
    own=policy.get(stage,{});expected=run.gate(binding,not preflight);require(own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(same(own.get(k),v)for k,v in expected.items()),'TECHNICAL_INITIAL_EXACT_ONE_USE_GATE');require(own.get('source_qualification')==qref,'TECHNICAL_INITIAL_POLICY_QUALIFICATION')
    if not preflight:
        require(_native_v3_development_read(evidence/(name+'_ADMITTED_POLICY.json'),hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'TECHNICAL_INITIAL_EXACT_ADMITTED_SNAPSHOT');require(type(own.get('preflight'))is dict,'TECHNICAL_INITIAL_PREFLIGHT_REQUIRED');backup=read(own['source_backup']);manifest=read(backup['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files};required=[binding,plan['design'],qref,plan['preparation'],plan['scope_clearance'],own['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()];require(backup.get('run_id')==name and backup.get('label')=='SOURCE'and all(backup.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and backup['manifest']['sha256']==backup.get('manifest_sha256')and type(backup.get('members_verified'))is int and backup['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required),'TECHNICAL_INITIAL_SOURCE_BACKUP_COVERAGE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution']}


def _native_v3_m5_technical_only_initial_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_TECHNICAL_INITIAL_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'TECHNICAL_INITIAL_MIXED_ENV');fields={'MAX_WALL_SECONDS':3600,'MODEL_MAX_WALL_SECONDS':3570,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'TECHNICAL_INITIAL_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_technical_only_initial_execution(*,plan_sha256):
    bound=_native_v3_m5_technical_only_initial_bound_plan(plan_sha256);proof=_native_v3_m5_technical_only_initial_environment(plan_sha256);return {**proof,**bound,'kind':'provider_hlc_v3_m5_technical_only_initial','resource_proof_only':True,'native_forward_authority_granted':not bound['preflight'],'training_authority_granted':False,'optimizer_authority_granted':False,'main_fit_authority_granted':False}

# END GX1 V3 M5 TECHNICAL ONLY INITIAL GUARDS 20261129 001

# BEGIN GX1 V3 M5 TECHNICAL ONLY FULL TRAIN GUARDS 20261129 001
_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PARENT='030289879ae45f3ff9b2a5dee8c032117c5fdc38'
_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_NAME='NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001'
_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_STAGE=_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_NAME.lower()
_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PROFILE='gx1_v3_m5_technical_only_full_train_trainer20g_v1'
_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_SHELL_ADDITIONS=(('NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL=false\n', 'before', 'NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN=false\nNATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PLAN_SHA256=\n'), ('# BEGIN GX1 V3 M5 TECHNICAL ONLY INITIAL ROUTE 20261129 001\n', 'before', '# BEGIN GX1 V3 M5 TECHNICAL ONLY FULL TRAIN ROUTE 20261129 001\nmatches_bound_native_v3_m5_technical_only_full_train() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_full_run_v1 \\\n    && "$4" == --v3-m5-technical-only-full-train-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_technical_only_full_train() {\n  matches_bound_native_v3_m5_technical_only_full_train "$@" || { echo \'FATAL: exact V3 M5 technical-only FULL TRAIN CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: V3 M5 technical-only FULL TRAIN requires canonical trainer containment\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: V3 M5 technical-only FULL TRAIN output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN=true\n  NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 TECHNICAL ONLY FULL TRAIN ROUTE 20261129 001\n\n'), ('# BEGIN GX1 V3 M5 TECHNICAL ONLY INITIAL DISPATCH 20261129 001\n', 'before', '# BEGIN GX1 V3 M5 TECHNICAL ONLY FULL TRAIN DISPATCH 20261129 001\n  local technical_only_full_train_arg\n  for technical_only_full_train_arg in "$@"; do\n    case "$technical_only_full_train_arg" in\n      --v3-m5-technical-only-full-train-plan-sha256|--v3-m5-technical-only-full-train-plan-sha256=*) configure_native_v3_m5_technical_only_full_train "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 TECHNICAL ONLY FULL TRAIN DISPATCH 20261129 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL="$NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PLAN_SHA256="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PLAN_SHA256" \\\n'))


def _native_v3_m5_technical_only_full_train_execution():
    return _native_v3_m5_side_mean_full_train_execution()


def _native_v3_m5_technical_only_full_train_without_additions(current):
    current=_native_v3_m5_technical_only_mechanics_without_additions(current)
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';value=current[name];begin='# BEGIN GX1 V3 M5 TECHNICAL ONLY FULL TRAIN GUARDS 20261129 001\n';end='# END GX1 V3 M5 TECHNICAL ONLY FULL TRAIN GUARDS 20261129 001\n\n';require(value.count(begin)==value.count(end)==1,'ONE_TECHNICAL_MAIN_BLOCK');first,tail=value.split(begin);_,last=tail.split(end);value=first+last;hook='    current=_native_v3_m5_technical_only_full_train_without_additions(current)\n';require(value.count(hook)==1,'ONE_TECHNICAL_MAIN_HOOK');current[name]=value.replace(hook,'',1);shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_TECHNICAL_ONLY_FULL_TRAIN_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_TECHNICAL_MAIN_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def native_v3_m5_technical_only_full_train_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PARENT):
    proof=native_v3_m5_technical_only_initial_guard_source_bridge(producer_hashes,producer_commit=producer_commit);return {**proof,'new_MAIN_requires_exact_admission':True,'new_lane_requires_separate_admission':True}


def _native_v3_m5_technical_only_full_train_bound_plan(plan_sha256):
    import hashlib,json,subprocess
    from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as run
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];name=_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_NAME;stage=_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_STAGE
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(v):
        require(type(v)is dict and set(v)=={'path','sha256'}and type(v['path'])is str and Path(v['path']).is_absolute()and '..'not in Path(v['path']).parts and type(v['sha256'])is str and re.fullmatch('[0-9a-f]{64}',v['sha256'])is not None,'TECHNICAL_MAIN_TYPED_REF');return _native_v3_development_read(v['path'],v['sha256'])
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'TECHNICAL_MAIN_SHA');preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-technical-only-full-train-plan-sha256',plan_sha256]+(['--preflight']if preflight else[]);require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_m5_side_mean_full_run_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'TECHNICAL_MAIN_EXACT_ARGV');binding={'path':str(repo/'configs/research'/(name+'.json')),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/name;evidence=output.parent/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    require(plan.get('schema_version')=='gx1_native_v3_m5_side_mean_full_train_plan_v1'and plan.get('run_id')==name and plan.get('stage')==stage and plan.get('lane')=='main'and plan.get('output_root')==str(output)and plan.get('input_scope')=='native_XAU_technical_only','TECHNICAL_MAIN_IDENTITY');require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'TECHNICAL_MAIN_FRESH_OUTPUT');head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();require(plan.get('source_commit')==head and same(plan.get('execution'),_native_v3_m5_technical_only_full_train_execution())and plan.get('execution_profile')==_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PROFILE,'TECHNICAL_MAIN_FROZEN_EXECUTION');require(same(plan,run.build_plan(plan['metadata']['runtime'],source_commit=head)),'TECHNICAL_MAIN_CANONICAL_METADATA_PLAN');require(plan.get('design')==run.execution_design()and plan.get('source_design')==run.source_design(),'TECHNICAL_MAIN_EXACT_DESIGNS');design=read(plan['design']);require(design.get('experiment_id')==name and design.get('stage')==stage,'TECHNICAL_MAIN_DESIGN_IDENTITY')
    owners=plan.get('source_owners');require(type(owners)is dict and owners,'TECHNICAL_MAIN_SOURCE_OWNERS')
    for n,h in owners.items():
        require(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and type(h)is str and re.fullmatch('[0-9a-f]{64}',h)is not None,'TECHNICAL_MAIN_TYPED_SOURCE');path=repo/n;require(path.is_file()and not path.is_symlink()and path.resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==h,'TECHNICAL_MAIN_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});require(bridge==native_v3_m5_technical_only_full_train_guard_source_bridge({n:v['original_sha256']for n,v in bridge.get('owners',{}).items()},producer_commit=bridge.get('producer_commit')),'TECHNICAL_MAIN_SOURCE_BRIDGE');qref=plan.get('main_source_qualification');require(type(qref)is dict and qref.get('path')==str(evidence/'V3_M5_TECHNICAL_ONLY_FULL_RUN_SOURCE_QUALIFICATION_20261129_001.json'),'TECHNICAL_MAIN_FIXED_QUALIFICATION');q=read(qref);fields={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'};require(q.get('status')=='PASS_SOURCE_ONLY'and q.get('design')==plan['design']and q.get('source_design')==plan['source_design']and same(q.get('source_owners'),owners)and type(q.get('forbidden_attempt_counts'))is dict and set(q['forbidden_attempt_counts'])==fields and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values())and q.get('all6_flags_false')is True and q.get('no_plan_ROOT_or_CLAIM_created')is True,'TECHNICAL_MAIN_QUALIFIED_SOURCE')
    scope_ref=plan.get('scope_clearance');scope=read(scope_ref);physical=plan['physical_metadata'];profile=physical['input_binding']['execution_profile'];require(profile.get('name')=='entry_only_native_xau_technical_mtf_v1'and scope.get('status')=='PASS_TECHNICAL_ONLY_SCOPE'and scope.get('execution_profile')==profile and scope.get('source_snapshot')==physical['source_snapshot']and scope.get('input_binding_sha256')==physical['input_binding']['contract_sha256']and scope.get('normalization_sha256')==physical['input_binding']['input_normalization_sha256']and scope.get('TRAIN_rows')==354550 and type(scope.get('external_macro_fields_consumed'))is int and scope['external_macro_fields_consumed']==0 and scope.get('GC_consumed')is False and scope.get('M1_consumed')is False and scope.get('own_XAU_D1_fields4_native_derived')is True and scope.get('previous_macro_known_by_use_status')=='UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS','TECHNICAL_MAIN_GENUINE_TECHNICAL_SCOPE')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');require(all(policy.get(k)is(not preflight and k in flags[:4])for k in flags),'TECHNICAL_MAIN_EXACT_GLOBAL_FLAGS')
    for n,v in policy.items():
        if n.startswith('native_')and n!=stage and type(v)is dict:
            require(all(k not in v or v[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','main_fit_authorized'))and('remaining_invocations'not in v or type(v['remaining_invocations'])is int and v['remaining_invocations']==0),'TECHNICAL_MAIN_OLD_ROUTES_CLOSED');group=v.get('lane_gates',v.get('phase_gates',{}));require(type(group)is dict,'TECHNICAL_MAIN_OLD_GROUP_TYPED')
            for old in list(group.values())+([v['aggregation_completion']]if'aggregation_completion'in v else[]):require(type(old)is dict and type(old.get('remaining_invocations'))is int and old['remaining_invocations']==0 and all(old.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in old or old['optimizer_authorized']is False),'TECHNICAL_MAIN_OLD_GROUP_CLOSED')
    own=policy.get(stage,{});expected=run.gate(binding,not preflight,scope_clearance=scope_ref,source_qualification=qref);require(own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(same(own.get(k),v)for k,v in expected.items()),'TECHNICAL_MAIN_EXACT_ONE_USE_GATE')
    if not preflight:
        require(_native_v3_development_read(evidence/(name+'_ADMITTED_POLICY.json'),hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'TECHNICAL_MAIN_EXACT_ADMITTED_SNAPSHOT');require(type(own.get('preflight'))is dict,'TECHNICAL_MAIN_PREFLIGHT_REQUIRED');backup=read(own['source_backup']);manifest=read(backup['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files};required=[binding,plan['design'],plan['source_design'],qref,scope_ref,own['preflight']]+list(design['basis'].values())+[plan['inputs'][k]for k in plan['metadata_input_roles']]+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()];require(backup.get('run_id')==name and backup.get('label')=='SOURCE'and all(backup.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and backup['manifest']['sha256']==backup.get('manifest_sha256')and type(backup.get('members_verified'))is int and backup['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required),'TECHNICAL_MAIN_SOURCE_BACKUP_COVERAGE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution'],'lane':'main'}


def _native_v3_m5_technical_only_full_train_environment(plan_sha256):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_TECHNICAL_MAIN_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'TECHNICAL_MAIN_MIXED_ENV');fields={'MAX_WALL_SECONDS':12000,'MODEL_MAX_WALL_SECONDS':11970,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'TECHNICAL_MAIN_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_technical_only_full_train_execution(*,plan_sha256):
    bound=_native_v3_m5_technical_only_full_train_bound_plan(plan_sha256);proof=_native_v3_m5_technical_only_full_train_environment(plan_sha256);return {**proof,**bound,'kind':'provider_hlc_v3_m5_technical_only_full_train','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':not bound['preflight']}

# END GX1 V3 M5 TECHNICAL ONLY FULL TRAIN GUARDS 20261129 001

# BEGIN GX1 V3 M5 TECHNICAL ONLY MECHANICS GUARDS 20261129 001
_V3_M5_TECHNICAL_ONLY_MECHANICS_PARENT='030289879ae45f3ff9b2a5dee8c032117c5fdc38'
_V3_M5_TECHNICAL_ONLY_MECHANICS_PROFILE='gx1_v3_m5_technical_only_mechanics_trainer20g_v1'
_V3_M5_TECHNICAL_ONLY_MECHANICS_SCOPES=('reference','cold')
_V3_M5_TECHNICAL_ONLY_MECHANICS_NAMES={s:'NATIVE_V3_M5_TECHNICAL_ONLY_'+('REFERENCE'if s=='reference'else'COLD')+'_20261129_001'for s in _V3_M5_TECHNICAL_ONLY_MECHANICS_SCOPES}
_V3_M5_TECHNICAL_ONLY_MECHANICS_SHELL_ADDITIONS=(('NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN=false\n', 'before', 'NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS=false\nNATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_PLAN_SHA256=\nNATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_MODE=\n'), ('# BEGIN GX1 V3 M5 TECHNICAL ONLY FULL TRAIN ROUTE 20261129 001\n', 'before', '# BEGIN GX1 V3 M5 TECHNICAL ONLY MECHANICS ROUTE 20261129 001\nmatches_bound_native_v3_m5_technical_only_mechanics() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_technical_only_mechanics_v1 \\\n    && "$4" == --v3-m5-technical-only-mechanics-plan-sha256 && "$5" =~ ^[0-9a-f]{64}$ && "$6" == --mode ]] || return 1\n  local suffix\n  case "$7" in reference) suffix=REFERENCE ;; cold) suffix=COLD ;; *) return 1 ;; esac\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_${suffix}_20261129_001.json"\n  [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]\n}\nconfigure_native_v3_m5_technical_only_mechanics() {\n  matches_bound_native_v3_m5_technical_only_mechanics "$@" || { echo \'FATAL: exact technical-only mechanics CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: technical-only mechanics requires canonical trainer containment\' >&2; exit 75;\n  }\n  local suffix\n  case "$7" in reference) suffix=REFERENCE ;; cold) suffix=COLD ;; *) exit 75 ;; esac\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_TECHNICAL_ONLY_${suffix}_20261129_001"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: technical-only mechanics output must be fresh and canonical\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS=true\n  NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_PLAN_SHA256="$5"\n  NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_MODE="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 V3 M5 TECHNICAL ONLY MECHANICS ROUTE 20261129 001\n\n'), ('# BEGIN GX1 V3 M5 TECHNICAL ONLY FULL TRAIN DISPATCH 20261129 001\n', 'before', '# BEGIN GX1 V3 M5 TECHNICAL ONLY MECHANICS DISPATCH 20261129 001\n  local technical_only_mechanics_arg\n  for technical_only_mechanics_arg in "$@"; do\n    case "$technical_only_mechanics_arg" in\n      --v3-m5-technical-only-mechanics-plan-sha256|--v3-m5-technical-only-mechanics-plan-sha256=*) configure_native_v3_m5_technical_only_mechanics "$@"; return ;;\n    esac\n  done\n# END GX1 V3 M5 TECHNICAL ONLY MECHANICS DISPATCH 20261129 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN" \\\n', 'before', '  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS="$NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_PLAN_SHA256="$NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_MODE="$NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_MODE" \\\n'))


def _native_v3_m5_technical_only_mechanics_execution():
    return _native_v3_development_execution('warm')


def _native_v3_m5_technical_only_mechanics_without_additions(current):
    require=_native_v3_development_require;current=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py';value=current[name];begin='# BEGIN GX1 V3 M5 TECHNICAL ONLY MECHANICS GUARDS 20261129 001\n';end='# END GX1 V3 M5 TECHNICAL ONLY MECHANICS GUARDS 20261129 001\n\n';require(value.count(begin)==value.count(end)==1,'ONE_TECHNICAL_MECHANICS_BLOCK');first,tail=value.split(begin);_,last=tail.split(end);value=first+last;hook='    current=_native_v3_m5_technical_only_mechanics_without_additions(current)\n';require(value.count(hook)==1,'ONE_TECHNICAL_MECHANICS_HOOK');current[name]=value.replace(hook,'',1);shell=current['scripts/gx1_capped_run.sh']
    for anchor,position,fragment in _V3_M5_TECHNICAL_ONLY_MECHANICS_SHELL_ADDITIONS:
        require(position=='before'and shell.count(fragment)==shell.count(fragment+anchor)==1,'EXACT_TECHNICAL_MECHANICS_SHELL_ADDITION');shell=shell.replace(fragment+anchor,anchor,1)
    current['scripts/gx1_capped_run.sh']=shell;return current


def native_v3_m5_technical_only_mechanics_guard_source_bridge(producer_hashes,*,producer_commit=_V3_M5_TECHNICAL_ONLY_MECHANICS_PARENT):
    proof=native_v3_m5_technical_only_initial_guard_source_bridge(producer_hashes,producer_commit=producer_commit);return {**proof,'new_mechanics_requires_exact_admission':True}


def _native_v3_m5_technical_only_mechanics_bound_plan(plan_sha256,scope):
    import hashlib,json,subprocess
    from gx1.audit import native_future_state_technical_only_mechanics_v1 as run
    from gx1.audit import native_future_state_technical_only_initial_v1 as initial
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];require(type(scope)is str and scope in _V3_M5_TECHNICAL_ONLY_MECHANICS_SCOPES,'TECHNICAL_MECHANICS_TYPED_SCOPE');name=_V3_M5_TECHNICAL_ONLY_MECHANICS_NAMES[scope];stage=name.lower()
    def same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    def read(v):
        require(type(v)is dict and set(v)=={'path','sha256'}and type(v['path'])is str and Path(v['path']).is_absolute()and '..'not in Path(v['path']).parts and type(v['sha256'])is str and re.fullmatch('[0-9a-f]{64}',v['sha256'])is not None,'TECHNICAL_MECHANICS_TYPED_REF');return _native_v3_development_read(v['path'],v['sha256'])
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'TECHNICAL_MECHANICS_SHA');preflight=sys.argv[-1:]==['--preflight'];args=['--v3-m5-technical-only-mechanics-plan-sha256',plan_sha256,'--mode',scope]+(['--preflight']if preflight else[]);require(Path.cwd().resolve()==repo and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_technical_only_mechanics_v1.py'and Path(sys.executable).absolute()==repo/'.venv/bin/python'and sys.argv[1:]==args,'TECHNICAL_MECHANICS_EXACT_ARGV');binding={'path':str(repo/'configs/research'/(name+'.json')),'sha256':plan_sha256};plan=read(binding);output=Path('/home/andre2/GX1_RUNS')/name;evidence=output.parent/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';require(plan.get('schema_version')=='gx1_native_v3_m5_technical_only_mechanics_plan_v1'and plan.get('run_id')==name and plan.get('stage')==stage and plan.get('lane')==scope and plan.get('output_root')==str(output),'TECHNICAL_MECHANICS_IDENTITY');require(not output.exists()and not output.is_symlink()and output.parent.is_dir()and not output.parent.is_symlink()and output.parent.resolve()==output.parent,'TECHNICAL_MECHANICS_FRESH_OUTPUT');head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();require(plan.get('source_commit')==head and same(plan.get('execution'),_native_v3_m5_technical_only_mechanics_execution())and plan.get('execution_profile')==_V3_M5_TECHNICAL_ONLY_MECHANICS_PROFILE,'TECHNICAL_MECHANICS_FROZEN_EXECUTION');require(same(plan,run.build_plan(scope,plan['metadata']['runtime'],source_commit=head))and plan.get('design')==run.execution_design(scope)and plan.get('limits')==run.operation_limits(scope),'TECHNICAL_MECHANICS_CANONICAL_METADATA_PLAN');design=read(plan['design']);owners=plan.get('source_owners');require(type(owners)is dict and owners,'TECHNICAL_MECHANICS_SOURCE_OWNERS')
    for n,h in owners.items():
        require(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and type(h)is str and re.fullmatch('[0-9a-f]{64}',h)is not None,'TECHNICAL_MECHANICS_TYPED_SOURCE');path=repo/n;require(path.is_file()and not path.is_symlink()and path.resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==h,'TECHNICAL_MECHANICS_SOURCE_SHA')
    bridge=plan.get('guard_source_bridge',{});require(bridge==native_v3_m5_technical_only_mechanics_guard_source_bridge({n:v['original_sha256']for n,v in bridge.get('owners',{}).items()},producer_commit=bridge.get('producer_commit')),'TECHNICAL_MECHANICS_SOURCE_BRIDGE');qref=plan.get('source_qualification');require(type(qref)is dict and qref.get('path')==str(initial.SOURCE_QUALIFICATION_PATH),'TECHNICAL_MECHANICS_FIXED_QUALIFICATION');q=read(qref);fields={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'};require(q.get('status')=='PASS_SOURCE_ONLY'and q.get('design')==initial.DESIGN and same(q.get('source_owners'),owners)and type(q.get('forbidden_attempt_counts'))is dict and set(q['forbidden_attempt_counts'])==fields and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values())and q.get('all6_flags_false')is True and q.get('no_plan_ROOT_or_CLAIM_created')is True,'TECHNICAL_MECHANICS_QUALIFIED_SOURCE')
    scope_ref=plan.get('scope_clearance');proof=read(scope_ref);physical=plan['physical_metadata'];profile=physical['input_binding']['execution_profile'];require(profile.get('name')=='entry_only_native_xau_technical_mtf_v1'and proof.get('status')=='PASS_TECHNICAL_ONLY_SCOPE'and proof.get('execution_profile')==profile and proof.get('source_snapshot')==physical['source_snapshot']and proof.get('input_binding_sha256')==physical['input_binding']['contract_sha256']and proof.get('normalization_sha256')==physical['input_binding']['input_normalization_sha256']and proof.get('TRAIN_rows')==354550 and type(proof.get('external_macro_fields_consumed'))is int and proof['external_macro_fields_consumed']==0 and proof.get('GC_consumed')is False and proof.get('M1_consumed')is False and proof.get('own_XAU_D1_fields4_native_derived')is True and proof.get('previous_macro_known_by_use_status')=='UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS','TECHNICAL_MECHANICS_GENUINE_TECHNICAL_SCOPE')
    policy_path=repo/'NEXT_RUN_POLICY.json';policy=_native_v3_development_read(policy_path);flags=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave');require(all(policy.get(k)is(not preflight and k in flags[:2])for k in flags),'TECHNICAL_MECHANICS_EXACT_GLOBAL_FLAGS')
    for n,v in policy.items():
        if n.startswith('native_')and n!=stage and type(v)is dict:
            require(all(k not in v or v[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','main_fit_authorized'))and('remaining_invocations'not in v or type(v['remaining_invocations'])is int and v['remaining_invocations']==0),'TECHNICAL_MECHANICS_OLD_ROUTES_CLOSED');group=v.get('lane_gates',v.get('phase_gates',{}));require(type(group)is dict,'TECHNICAL_MECHANICS_OLD_GROUP_TYPED')
            for old in list(group.values())+([v['aggregation_completion']]if'aggregation_completion'in v else[]):require(type(old)is dict and type(old.get('remaining_invocations'))is int and old['remaining_invocations']==0 and all(old.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))and('optimizer_authorized'not in old or old['optimizer_authorized']is False),'TECHNICAL_MECHANICS_OLD_GROUP_CLOSED')
    own=policy.get(stage,{});expected=run.gate(binding,scope,not preflight);require(own.get('source_preparation_authorized')is True and type(own.get('remaining_invocations'))is int and all(type(own.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(same(own.get(k),v)for k,v in expected.items())and own.get('source_qualification')==qref,'TECHNICAL_MECHANICS_EXACT_ONE_USE_GATE')
    if not preflight:
        require(_native_v3_development_read(evidence/(name+'_ADMITTED_POLICY.json'),hashlib.sha256(policy_path.read_bytes()).hexdigest())==policy,'TECHNICAL_MECHANICS_EXACT_ADMITTED_SNAPSHOT');require(type(own.get('preflight'))is dict,'TECHNICAL_MECHANICS_PREFLIGHT_REQUIRED');backup=read(own['source_backup']);manifest=read(backup['manifest']);files=manifest['files'];members={(v['path'],v['sha256'])for v in files};required=[binding,plan['design'],qref,scope_ref,own['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()];require(backup.get('run_id')==name and backup.get('label')=='SOURCE'and all(backup.get(k)is True for k in('F_FULLFSYNC','independent_member_readback','separate_mac_disk'))and backup['manifest']['sha256']==backup.get('manifest_sha256')and type(backup.get('members_verified'))is int and backup['members_verified']==len(files)==len(members)and all((v['path'],v['sha256'])in members for v in required),'TECHNICAL_MECHANICS_SOURCE_BACKUP_COVERAGE')
    return {'plan':binding,'output_root':str(output),'preflight':preflight,'execution':plan['execution'],'lane':scope}


def _native_v3_m5_technical_only_mechanics_environment(plan_sha256,scope):
    require=_native_v3_development_require;prefix='GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS';expected={prefix:'true',prefix+'_PLAN_SHA256':plan_sha256,prefix+'_MODE':scope,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''};require(all(not k.startswith(prefix)or k in expected for k in os.environ),'UNKNOWN_TECHNICAL_MECHANICS_ENV');require(all(v in('false','')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)),'TECHNICAL_MECHANICS_MIXED_ENV');fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592};expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()});require(all(os.environ.get(k)==v for k,v in expected.items()),'TECHNICAL_MECHANICS_EXACT_RESOURCE_ENV');return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_technical_only_mechanics_execution(*,plan_sha256,scope):
    bound=_native_v3_m5_technical_only_mechanics_bound_plan(plan_sha256,scope);proof=_native_v3_m5_technical_only_mechanics_environment(plan_sha256,scope);return {**proof,**bound,'kind':'provider_hlc_v3_m5_technical_only_mechanics','resource_proof_only':True,'training_authority_granted':not bound['preflight'],'optimizer_authority_granted':not bound['preflight'],'main_fit_authority_granted':False}

# END GX1 V3 M5 TECHNICAL ONLY MECHANICS GUARDS 20261129 001

if __name__ == "__main__":
    raise SystemExit(_main())

# BEGIN GX1 NATIVE TA PERFORMANCE GUARDS 20261129 004
_TA_PERFORMANCE_PARENT = 'fe5b507f881fc46dd1a4ffb8202d84fb8f956447'
_TA_PERFORMANCE_PROTOCOL = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_PERFORMANCE_QUALIFICATION_20261129_004/PROTOCOL.json', 'sha256': '049146f8bb16ac0d765643b47145d11ae65ff3a610f08be4546e958af68e4f07'}
_TA_PERFORMANCE_FLAG = '--v3-m5-technical-only-performance-plan-sha256'
_TA_PERFORMANCE_PREFIX = 'GX1_NATIVE_TA_PERFORMANCE'
_TA_PERFORMANCE_SHELL_ADDITIONS = (('NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS=false\n', 'NATIVE_TA_PERFORMANCE=false\nNATIVE_TA_PERFORMANCE_PLAN_SHA256=\nNATIVE_TA_PERFORMANCE_POWER_W=\n'), ('# BEGIN GX1 V3 M5 TECHNICAL ONLY MECHANICS ROUTE 20261129 001\n', '# BEGIN GX1 NATIVE TA PERFORMANCE ROUTE 20261129 004\nmatches_bound_native_ta_performance() {\n  if [[ $# -eq 6 ]]; then\n    [[ "$6" == --preflight ]] || return 1\n    set -- "${@:1:5}"\n  fi\n  [[ $# -eq 5 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.measure_native_future_state_throughput_v1 \\\n    && "$4" == --v3-m5-technical-only-performance-plan-sha256 \\\n    && "$5" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local power expected_plan matches=0\n  for power in 200 250; do\n    expected_plan="$REPO_ROOT/configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_PERF_${power}W_20261129_004.json"\n    if [[ -f "$expected_plan" && ! -L "$expected_plan" \\\n      && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n      && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$5" ]]; then\n      NATIVE_TA_PERFORMANCE_POWER_W="$power"\n      matches=$((matches + 1))\n    fi\n  done\n  [[ "$matches" == 1 ]]\n}\nconfigure_native_ta_performance() {\n  matches_bound_native_ta_performance "$@" || { echo \'FATAL: exact current TA performance CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -n "$POWER_BENCHMARK_SCOPE_JSON" && "$POWER_BENCHMARK_SCOPE_SHA256" =~ ^[0-9a-f]{64}$ ]] || {\n    echo \'FATAL: current TA performance requires canonical containment and exact power scope\' >&2; exit 75;\n  }\n  local output="/home/andre2/GX1_RUNS/NATIVE_V3_M5_TECHNICAL_ONLY_PERF_${NATIVE_TA_PERFORMANCE_POWER_W}W_20261129_004"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: current TA performance requires fresh canonical output\' >&2; exit 75;\n  }\n  NATIVE_TA_PERFORMANCE=true\n  NATIVE_TA_PERFORMANCE_PLAN_SHA256="$5"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 NATIVE TA PERFORMANCE ROUTE 20261129 004\n\n'), ('# BEGIN GX1 V3 M5 TECHNICAL ONLY MECHANICS DISPATCH 20261129 001\n', '# BEGIN GX1 NATIVE TA PERFORMANCE DISPATCH 20261129 004\n  local ta_performance_arg\n  for ta_performance_arg in "$@"; do\n    case "$ta_performance_arg" in\n      --v3-m5-technical-only-performance-plan-sha256|--v3-m5-technical-only-performance-plan-sha256=*) configure_native_ta_performance "$@"; return ;;\n    esac\n  done\n# END GX1 NATIVE TA PERFORMANCE DISPATCH 20261129 004\n'), ('  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS="$NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS" \\\n', '  --setenv=GX1_NATIVE_TA_PERFORMANCE="$NATIVE_TA_PERFORMANCE" \\\n  --setenv=GX1_NATIVE_TA_PERFORMANCE_PLAN_SHA256="$NATIVE_TA_PERFORMANCE_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_TA_PERFORMANCE_POWER_W="$NATIVE_TA_PERFORMANCE_POWER_W" \\\n'), ("    '160 170') TRAINER_GPU_MAX_POWER_LIMIT_W=160; TRAINER_GPU_MAX_POWER_DRAW_W=170 ;;\n", '    \'200 250\'|\'250 250\')\n      [[ "$NATIVE_TA_PERFORMANCE" == true && "$benchmark_limits" == "$NATIVE_TA_PERFORMANCE_POWER_W 250" ]] || { echo \'FATAL: native TA power scope differs from exact trial\' >&2; exit 75; }\n      TRAINER_GPU_MAX_POWER_LIMIT_W=250; TRAINER_GPU_MAX_POWER_DRAW_W=250 ;;\n'))


def _native_ta_performance_without_additions(current):
    require = _native_v3_development_require
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    result = dict(current)
    begin = '\n# BEGIN GX1 NATIVE TA PERFORMANCE GUARDS 20261129 004\n'
    end = '# END GX1 NATIVE TA PERFORMANCE GUARDS 20261129 004\n'
    text = result[names[0]]
    require(text.count(begin) == 1 and text.endswith(end), 'TA_PERFORMANCE_EXACT_GUARD_APPEND')
    result[names[0]] = text[:text.index(begin)]
    text = result[names[1]]
    for anchor, fragment in _TA_PERFORMANCE_SHELL_ADDITIONS:
        require(text.count(fragment) == text.count(fragment + anchor) == 1, 'TA_PERFORMANCE_EXACT_SHELL_ADDITION')
        text = text.replace(fragment + anchor, anchor, 1)
    result[names[1]] = text
    return result


def native_ta_performance_guard_source_bridge(producer_hashes, *, producer_commit=_TA_PERFORMANCE_PARENT):
    import hashlib, subprocess
    require = _native_v3_development_require
    require(producer_commit == _TA_PERFORMANCE_PARENT, 'TA_PERFORMANCE_BRIDGE_PARENT')
    repo = Path(__file__).resolve().parents[2]
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {n: subprocess.check_output(['git', 'show', producer_commit + ':' + n], cwd=repo).decode() for n in names}
    original = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in before.items()}
    require(producer_hashes == original, 'TA_PERFORMANCE_BRIDGE_PRODUCER_HASHES')
    current = {n: (repo / n).read_text() for n in names}
    require(_native_ta_performance_without_additions(current) == before, 'TA_PERFORMANCE_PREDECESSOR_UNCHANGED')
    return {'producer_commit': producer_commit, 'checked_guard_owners': 2,
        'old_guard_routes_preserved': True, 'old_numeric_resource_environment_function_unchanged': True,
        'new_benchmark_requires_separate_admission': True,
        'owners': {n: {'original_sha256': original[n], 'current_sha256': hashlib.sha256(current[n].encode()).hexdigest()} for n in names},
        'runtime_wrapper_bridge': native_ta_performance_wrapper_source_bridge('7692f63d9ccea82d96de31428a5422fee6a1426d79f230c9bc631216efe14afc', producer_commit=producer_commit)}


_TA_PERFORMANCE_WRAPPER_CHANGES = (('[[ $# -ge 1 ]] || die "missing canonical trainer command"\n', '[[ $# -ge 1 ]] || die "missing canonical trainer command"\n# Native TA metadata preflight validates its live scope without consuming it.\nbenchmark_preflight=false\nbenchmark_expected_power="$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W"\nif [[ "${GX1_NATIVE_TA_PERFORMANCE:-false}" == true ]]; then\n  [[ "${GX1_NATIVE_TA_PERFORMANCE_POWER_W:-}" == 200 || "${GX1_NATIVE_TA_PERFORMANCE_POWER_W:-}" == 250 ]] \\\n    || die "invalid native TA benchmark treatment"\n  [[ "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" == 250 && "$GX1_TRAINER_GPU_MAX_POWER_DRAW_W" == 250 \\\n    && -n "$benchmark_scope" && -n "$benchmark_sha" \\\n    && ( $# == 5 || $# == 6 ) ]] || die "incomplete native TA benchmark command or scope"\n  [[ "$1" == "$benchmark_python" && "$2" == -m \\\n    && "$3" == gx1.audit.measure_native_future_state_throughput_v1 \\\n    && "$4" == --v3-m5-technical-only-performance-plan-sha256 \\\n    && "$5" == "${GX1_NATIVE_TA_PERFORMANCE_PLAN_SHA256:-}" \\\n    && "$5" =~ ^[0-9a-f]{64}$ ]] || die "native TA benchmark requires exact protected command"\n  if [[ $# == 6 ]]; then\n    [[ "$6" == --preflight ]] || die "unexpected native TA benchmark argument"\n    benchmark_preflight=true\n  fi\n  benchmark_expected_power="$GX1_NATIVE_TA_PERFORMANCE_POWER_W"\nfi\n'), ('  if [[ "$benchmark_claimed" == true ]] && float_gt "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" "$power_limit"; then\n    die "configured GPU power limit differs from the exact benchmark treatment during $phase"\n  fi\n', '  if [[ "$benchmark_claimed" == true || "$benchmark_preflight" == true ]] \\\n    && { float_gt "$benchmark_expected_power" "$power_limit" || float_gt "$power_limit" "$benchmark_expected_power"; }; then\n    die "configured GPU power limit differs from the exact benchmark treatment during $phase"\n  fi\n'), ('  benchmark_action claim -- "$@" >/dev/null || die "power benchmark claim rejected"\n  benchmark_claimed=true\n', '  if [[ "$benchmark_preflight" == true ]]; then\n    benchmark_action inspect -- "$@" >/dev/null || die "power benchmark preflight inspection rejected"\n  else\n    benchmark_action claim -- "$@" >/dev/null || die "power benchmark claim rejected"\n    benchmark_claimed=true\n  fi\n'), ('    if [[ "$benchmark_claimed" == true ]] && float_gt "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" "$power_limit"; then\n      breach=benchmark_treatment_changed\n    fi\n', '    if [[ "$benchmark_claimed" == true || "$benchmark_preflight" == true ]] \\\n      && { float_gt "$benchmark_expected_power" "$power_limit" || float_gt "$power_limit" "$benchmark_expected_power"; }; then\n      breach=benchmark_treatment_changed\n    fi\n'))

def native_ta_performance_wrapper_source_bridge(producer_hash, *, producer_commit=_TA_PERFORMANCE_PARENT):
    # Prove the exact native-only correction preserves predecessor bytes.
    import hashlib, json, subprocess
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    name = 'scripts/gx1_guarded_trainer_exec.sh'
    require(producer_commit == _TA_PERFORMANCE_PARENT, 'TA_PERFORMANCE_WRAPPER_PARENT')
    before = subprocess.check_output(['git', 'show', producer_commit + ':' + name], cwd=repo).decode()
    require(hashlib.sha256(before.encode()).hexdigest() == producer_hash, 'TA_PERFORMANCE_WRAPPER_PRODUCER_HASH')
    protocol_raw = Path(_TA_PERFORMANCE_PROTOCOL['path']).read_bytes()
    require(hashlib.sha256(protocol_raw).hexdigest() == _TA_PERFORMANCE_PROTOCOL['sha256'], 'TA_PERFORMANCE_WRAPPER_PROTOCOL_SHA')
    before_ref = json.loads(protocol_raw)['global_wrapper_source_before']
    before_path = Path(before_ref['path'])
    require(before_ref['sha256'] == producer_hash and before_path.is_file() and not before_path.is_symlink()
        and before_path.read_bytes() == before.encode(), 'TA_PERFORMANCE_WRAPPER_BEFORE_REFERENCE')
    current = (repo / name).read_text()
    stripped = current
    for old, new in _TA_PERFORMANCE_WRAPPER_CHANGES:
        require(stripped.count(new) == 1, 'TA_PERFORMANCE_EXACT_WRAPPER_CHANGE')
        stripped = stripped.replace(new, old, 1)
    require(stripped == before, 'TA_PERFORMANCE_PREDECESSOR_WRAPPER_UNCHANGED')
    return {'path': name, 'producer_commit': producer_commit, 'original_sha256': producer_hash,
        'current_sha256': hashlib.sha256(current.encode()).hexdigest(), 'old_wrapper_routes_preserved': True,
        'source_before': before_ref, 'exact_known_changes': len(_TA_PERFORMANCE_WRAPPER_CHANGES)}


def _native_ta_performance_bound_plan(plan_sha256):
    from gx1.audit import measure_native_future_state_throughput_v1 as run
    require = _native_v3_development_require
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'TA_PERFORMANCE_PLAN_SHA')
    repo = Path(__file__).resolve().parents[2]
    preflight = sys.argv[-1:] == ['--preflight']
    args = [_TA_PERFORMANCE_FLAG, plan_sha256] + (['--preflight'] if preflight else [])
    require(Path.cwd().resolve() == repo and Path(sys.executable).absolute() == repo / '.venv/bin/python'
        and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/measure_native_future_state_throughput_v1.py'
        and sys.argv[1:] == args, 'TA_PERFORMANCE_EXACT_ARGV')
    bound = run.current_ta_performance_inspect(plan_sha256, admitted=not preflight)
    require(type(bound) is dict and bound.get('preflight') is preflight, 'TA_PERFORMANCE_BOUND_PREFLIGHT')
    plan = bound['plan_value']; power = plan.get('power_w')
    require(type(power) is int and power in (200, 250) and plan.get('protocol') == _TA_PERFORMANCE_PROTOCOL, 'TA_PERFORMANCE_PROTOCOL_POWER')
    name = 'NATIVE_V3_M5_TECHNICAL_ONLY_PERF_%dW_20261129_004' % power
    require(bound['plan'] == {'path': str(repo / 'configs/research' / (name + '.json')), 'sha256': plan_sha256}
        and bound['output_root'] == str(Path('/home/andre2/GX1_RUNS') / name), 'TA_PERFORMANCE_EXACT_PLAN_OUTPUT')
    return bound


def _native_ta_performance_environment(plan_sha256, bound):
    require = _native_v3_development_require
    scope_ref = bound['power_scope']; power = bound['plan_value']['power_w']
    require(type(scope_ref) is dict and set(scope_ref) == {'path', 'sha256'}
        and type(scope_ref['path']) is str and Path(scope_ref['path']).is_absolute()
        and type(scope_ref['sha256']) is str and re.fullmatch('[0-9a-f]{64}', scope_ref['sha256']) is not None, 'TA_PERFORMANCE_POWER_SCOPE_REF')
    expected = {_TA_PERFORMANCE_PREFIX: 'true', _TA_PERFORMANCE_PREFIX + '_PLAN_SHA256': plan_sha256,
        _TA_PERFORMANCE_PREFIX + '_POWER_W': str(power), 'GX1_POWER_BENCHMARK_SCOPE_JSON': scope_ref['path'],
        'GX1_POWER_BENCHMARK_SCOPE_SHA256': scope_ref['sha256']}
    require(all(not k.startswith(_TA_PERFORMANCE_PREFIX) or k in expected for k in os.environ), 'TA_PERFORMANCE_UNKNOWN_ENV')
    require(all(v in ('false', '') for k, v in os.environ.items()
        if k.startswith('GX1_NATIVE_') and not k.startswith(_TA_PERFORMANCE_PREFIX)), 'TA_PERFORMANCE_MIXED_NATIVE_ENV')
    fields = {'MAX_WALL_SECONDS': 1800, 'MODEL_MAX_WALL_SECONDS': 1770, 'ATTENDED_STAGE_REQUIRED': 'false',
        'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(os.environ.get(k) == v for k, v in expected.items()), 'TA_PERFORMANCE_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def _native_ta_performance_power_proof(bound):
    import csv, hashlib, math, subprocess
    from datetime import datetime, timezone
    from gx1.contracts import local_power_benchmark_v1 as power_owner
    require = _native_v3_development_require
    reference = bound['plan']; scope_ref = bound['power_scope']; target = bound['plan_value']['power_w']
    scope, plan, receipt = power_owner.read_active_native_ta_benchmark(scope_ref['path'], scope_ref['sha256'],
        plan_path=reference['path'], plan_sha256=reference['sha256'], now_utc=datetime.now(timezone.utc))
    require(scope.get('target_power_limit_w') == target and scope.get('baseline_power_limit_w') == 200
        and scope.get('baseline_restore_required') is True and scope.get('protocol') == _TA_PERFORMANCE_PROTOCOL,
        'TA_PERFORMANCE_ACTIVE_POWER_SCOPE')
    repo = Path(__file__).resolve().parents[2]
    helper = repo / 'scripts/gx1_host_telemetry_bridge_query.sh'
    require(os.environ.get('GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH') == str(helper)
        and helper.is_file() and not helper.is_symlink() and helper.resolve() == helper, 'TA_PERFORMANCE_SIGNED_QUERY_OWNER')
    keys = ('URL', 'CERT_PATH', 'CERT_SHA256', 'GPU_UUID', 'TIMEOUT_SECONDS')
    values = [os.environ.get('GX1_TRAINER_HOST_TELEMETRY_' + k) for k in keys]
    require(all(type(v) is str and v for v in values) and values[3] == scope['gpu_uuid'], 'TA_PERFORMANCE_SIGNED_QUERY_BINDING')
    signed = subprocess.check_output([str(helper), *values, '--host-resources'], text=True, timeout=7).strip()
    fields = next(csv.reader([signed]))
    require(len(fields) == 14 and '\n' not in signed and re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', fields[3].strip()) is not None,
        'TA_PERFORMANCE_SIGNED_POWER_FIELDS')
    observed = float(fields[3].strip())
    require(math.isfinite(observed) and observed == target, 'TA_PERFORMANCE_SIGNED_EXACT_POWER')
    nvml_raw = subprocess.check_output(['nvidia-smi', '--id=' + scope['gpu_uuid'], '--query-gpu=uuid,power.limit',
        '--format=csv,noheader,nounits'], text=True, timeout=7).strip()
    nvml = list(csv.reader(nvml_raw.splitlines()))
    require(len(nvml) == 1 and len(nvml[0]) == 2 and nvml[0][0].strip() == scope['gpu_uuid']
        and re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', nvml[0][1].strip()) is not None, 'TA_PERFORMANCE_NVML_GPU_IDENTITY')
    watts = float(nvml[0][1].strip())
    require(math.isfinite(watts) and watts == target, 'TA_PERFORMANCE_NVML_EXACT_POWER')
    return {'observed_utc': datetime.now(timezone.utc).isoformat(), 'target_power_limit_w': target,
        'gpu_uuid': scope['gpu_uuid'], 'signed_host_query': signed,
        'signed_query_source_sha256': hashlib.sha256(helper.read_bytes()).hexdigest(),
        'nvidia_smi': nvml_raw, 'scope': scope_ref, 'keeper_pid': receipt['keeper_pid'],
        'exact_power_verified_before_NN': True}


def require_native_ta_performance_benchmark_execution(*, plan_sha256):
    bound = _native_ta_performance_bound_plan(plan_sha256)
    resource = _native_ta_performance_environment(plan_sha256, bound)
    power = _native_ta_performance_power_proof(bound)
    return {**resource, **bound, 'kind': 'native_ta_performance_benchmark', 'power_proof': power,
        'resource_proof_only': True, 'training_authority_granted': not bound['preflight'],
        'optimizer_authority_granted': not bound['preflight'], 'main_fit_authority_granted': False}
# END GX1 NATIVE TA PERFORMANCE GUARDS 20261129 004

# BEGIN GX1 CURRENT TA FULL RESUME GUARDS 20261129 001
_V3_M5_TECHNICAL_ONLY_FULL_RESUME_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_MAIN_RECOVERY_QUALIFICATION_20261129_001/SOURCE_DESIGN.json', 'sha256': 'b897989b4bf4c85c126d3da0ddb53fe2886b45f2c47d84624e88f195e01cda2d'}
_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PREFIX = 'GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME'
_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PATH_FLAG = '--v3-m5-technical-only-full-resume-plan-json'
_V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHA_FLAG = '--v3-m5-technical-only-full-resume-plan-sha256'
_V3_M5_TECHNICAL_ONLY_FULL_RESUME_MODULE = 'gx1.audit.native_future_state_m5_side_mean_full_resume_v1'
_V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHELL_ADDITIONS = (('NATIVE_TA_PERFORMANCE=false\n', 'NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME=false\nNATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_JSON=\nNATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_SHA256=\nNATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE=\n'), ('# BEGIN GX1 NATIVE TA PERFORMANCE ROUTE 20261129 004\n', '# BEGIN GX1 CURRENT TA FULL RESUME ROUTE 20261129 001\nmatches_bound_native_v3_m5_technical_only_full_resume() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_full_resume_v1 \\\n    && "$4" == --v3-m5-technical-only-full-resume-plan-json \\\n    && "$6" == --v3-m5-technical-only-full-resume-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local run_id="${5##*/}"\n  run_id="${run_id%.json}"\n  case "$run_id" in\n    NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_REFERENCE_20261129_001) NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE=reference ;;\n    NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_INTERRUPTED_20261129_001) NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE=interrupted ;;\n    NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_COLD_20261129_001) NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE=cold ;;\n    *)\n      [[ "$run_id" =~ ^NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_[0-9]{8}_[0-9]{3}$ ]] || return 1\n      NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE=main_resume ;;\n  esac\n  local expected_plan="$REPO_ROOT/configs/research/$run_id.json"\n  [[ "$5" == "$expected_plan" && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_v3_m5_technical_only_full_resume() {\n  matches_bound_native_v3_m5_technical_only_full_resume "$@" || { echo \'FATAL: exact current TA full-resume CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: current TA full-resume requires canonical trainer containment\' >&2; exit 75;\n  }\n  local run_id="${5##*/}"\n  local output="/home/andre2/GX1_RUNS/${run_id%.json}"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: current TA full-resume requires fresh canonical output\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME=true\n  NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_JSON="$5"\n  NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  if [[ "$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE" == main_resume ]]; then\n    TRAINER_MAX_WALL_SECONDS=12000\n    TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 CURRENT TA FULL RESUME ROUTE 20261129 001\n\n'), ('# BEGIN GX1 NATIVE TA PERFORMANCE DISPATCH 20261129 004\n', '# BEGIN GX1 CURRENT TA FULL RESUME DISPATCH 20261129 001\n  local current_ta_full_resume_arg\n  for current_ta_full_resume_arg in "$@"; do\n    case "$current_ta_full_resume_arg" in\n      --v3-m5-technical-only-full-resume-plan-json|--v3-m5-technical-only-full-resume-plan-json=*|--v3-m5-technical-only-full-resume-plan-sha256|--v3-m5-technical-only-full-resume-plan-sha256=*) configure_native_v3_m5_technical_only_full_resume "$@"; return ;;\n    esac\n  done\n# END GX1 CURRENT TA FULL RESUME DISPATCH 20261129 001\n'), ('  --setenv=GX1_NATIVE_TA_PERFORMANCE="$NATIVE_TA_PERFORMANCE" \\\n', '  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_JSON="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_SHA256="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE" \\\n'))


def _native_v3_m5_side_mean_full_resume_execution(role):
    _native_v3_development_require(role in ('reference', 'interrupted', 'cold', 'main_resume'), 'TA_FULL_RESUME_ROLE')
    return (_native_v3_m5_technical_only_full_train_execution() if role == 'main_resume'
        else _native_v3_development_execution('warm'))


def _native_v3_m5_side_mean_full_resume_identity(repo, plan_path):
    require = _native_v3_development_require
    require(type(plan_path) is str, 'TA_FULL_RESUME_TYPED_PATH')
    path = Path(plan_path)
    names = {'NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_' + name.upper() + '_20261129_001': name
        for name in ('reference', 'interrupted', 'cold')}
    name = path.stem
    role = names.get(name)
    if role is None:
        require(re.fullmatch('NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_[0-9]{8}_[0-9]{3}', name) is not None,
            'TA_FULL_RESUME_CANONICAL_RUN_ID')
        role = 'main_resume'
    require(path == repo / 'configs/research' / (name + '.json'), 'TA_FULL_RESUME_CANONICAL_PLAN_PATH')
    return name, role


def _native_v3_m5_side_mean_full_resume_without_additions(current):
    require = _native_v3_development_require
    result = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '\n# BEGIN GX1 CURRENT TA FULL RESUME GUARDS 20261129 001\n'
    end = '# END GX1 CURRENT TA FULL RESUME GUARDS 20261129 001\n'
    value = result[name]
    require(value.count(begin) == 1 and value.endswith(end), 'TA_FULL_RESUME_EXACT_APPEND')
    result[name] = value[:value.index(begin)]
    name = 'scripts/gx1_capped_run.sh'
    value = result[name]
    for anchor, fragment in _V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHELL_ADDITIONS:
        require(value.count(fragment) == value.count(fragment + anchor) == 1, 'TA_FULL_RESUME_EXACT_SHELL_ADDITION')
        value = value.replace(fragment + anchor, anchor, 1)
    result[name] = value
    return result


def native_v3_m5_side_mean_full_resume_guard_source_bridge(producer_hashes):
    import hashlib
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    design = _native_v3_development_read(_V3_M5_TECHNICAL_ONLY_FULL_RESUME_DESIGN['path'],
        _V3_M5_TECHNICAL_ONLY_FULL_RESUME_DESIGN['sha256'])
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    before = {}
    for name in names:
        binding = design['source_before'][name]
        path = Path(_V3_M5_TECHNICAL_ONLY_FULL_RESUME_DESIGN['path']).parent / 'SOURCE_BEFORE' / name
        require(type(binding) is dict and set(binding) == {'path', 'sha256'} and binding['path'] == str(path)
            and path.is_file() and not path.is_symlink() and path.resolve() == path, 'TA_FULL_RESUME_CANONICAL_SOURCE_BEFORE')
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == binding['sha256'], 'TA_FULL_RESUME_SOURCE_BEFORE_SHA')
        before[name] = raw.decode()
    original = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in before.items()}
    require(producer_hashes == original, 'TA_FULL_RESUME_PREDECESSOR_HASHES')
    current = {name: (repo / name).read_text() for name in names}
    require(_native_v3_m5_side_mean_full_resume_without_additions(current) == before,
        'TA_FULL_RESUME_PREDECESSOR_UNCHANGED')
    return {'source_design': _V3_M5_TECHNICAL_ONLY_FULL_RESUME_DESIGN,
        'old_guard_routes_preserved': True, 'new_resume_requires_exact_admission': True,
        'owners': {name: {'original_sha256': original[name],
            'current_sha256': hashlib.sha256(current[name].encode()).hexdigest()} for name in names}}


def _native_v3_m5_side_mean_full_resume_environment(plan_sha256, bound):
    require = _native_v3_development_require
    role = bound['role']
    execution = _native_v3_m5_side_mean_full_resume_execution(role)
    prefix = _V3_M5_TECHNICAL_ONLY_FULL_RESUME_PREFIX
    expected = {prefix: 'true', prefix + '_PLAN_JSON': bound['plan']['path'],
        prefix + '_PLAN_SHA256': plan_sha256, prefix + '_ROLE': role,
        'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    require(all(not key.startswith(prefix) or key in expected for key in os.environ), 'TA_FULL_RESUME_UNKNOWN_ENV')
    require(all(value in ('', 'false') for key, value in os.environ.items()
        if key.startswith('GX1_NATIVE_') and not key.startswith(prefix)), 'TA_FULL_RESUME_MIXED_NATIVE_ENV')
    require(all(os.environ.get(key) == value for key, value in expected.items()), 'TA_FULL_RESUME_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_full_resume_execution(*, plan_sha256):
    # Metadata owner must establish source/parent/boot/snapshot/one-use authority before any NN.
    from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as owner
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'TA_FULL_RESUME_TYPED_SHA')
    preflight = sys.argv[-1:] == ['--preflight']
    require(len(sys.argv) == (6 if preflight else 5), 'TA_FULL_RESUME_EXACT_ARGV')
    plan_path = sys.argv[2]
    expected = [_V3_M5_TECHNICAL_ONLY_FULL_RESUME_PATH_FLAG, plan_path,
        _V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHA_FLAG, plan_sha256] + (['--preflight'] if preflight else [])
    require(Path.cwd().resolve() == repo and Path(sys.executable).absolute() == repo / '.venv/bin/python'
        and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_m5_side_mean_full_resume_v1.py'
        and sys.argv[1:] == expected, 'TA_FULL_RESUME_EXACT_ARGV')
    name, role = _native_v3_m5_side_mean_full_resume_identity(repo, plan_path)
    bound = owner.require_current_ta_full_resume_metadata(plan_path=plan_path,
        plan_sha256=plan_sha256, admitted=not preflight)
    require(type(bound) is dict and bound.get('role') == role and bound.get('preflight') is preflight
        and bound.get('plan') == {'path': plan_path, 'sha256': plan_sha256}
        and bound.get('output_root') == str(Path('/home/andre2/GX1_RUNS') / name), 'TA_FULL_RESUME_CANONICAL_METADATA_BINDING')
    plan = bound['plan_value']
    require(type(plan) is dict and plan.get('run_id') == name and plan.get('role') == plan.get('lane') == role
        and plan.get('output_root') == bound['output_root'] and plan.get('input_scope') == 'native_XAU_technical_only',
        'TA_FULL_RESUME_EXACT_PLAN_ROLE')
    proof = _native_v3_m5_side_mean_full_resume_environment(plan_sha256, bound)
    return {**proof, 'plan': bound['plan'], 'output_root': bound['output_root'], 'role': role,
        'preflight': preflight, 'training_authority_granted': not preflight,
        'optimizer_authority_granted': not preflight,
        'main_fit_authority_granted': not preflight and role == 'main_resume',
        'kind': 'native_v3_m5_side_mean_full_resume', 'metadata_owner_verified_before_NN': True}
# END GX1 CURRENT TA FULL RESUME GUARDS 20261129 001

# BEGIN GX1 CURRENT TA CAMPAIGN GUARDS 20261129 001
_V3_M5_TECHNICAL_ONLY_CAMPAIGN_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_001/SOURCE_DESIGN.json', 'sha256': '4cc3629ce5631d41544518110541861279b5c818e68be46f24cc801b1fe27b9b'}
_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PREFIX = 'GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN'
_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PATH_FLAG = '--v3-m5-technical-only-campaign-plan-json'
_V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHA_FLAG = '--v3-m5-technical-only-campaign-plan-sha256'
_V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHELL_ADDITIONS = (('NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME=false\n', 'NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN=false\nNATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_JSON=\nNATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_SHA256=\nNATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE=\n'), ('# BEGIN GX1 CURRENT TA FULL RESUME ROUTE 20261129 001\n', '# BEGIN GX1 CURRENT TA CAMPAIGN ROUTE 20261129 001\nmatches_bound_native_v3_m5_technical_only_campaign() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_m5_side_mean_campaign_v1 \\\n    && "$4" == --v3-m5-technical-only-campaign-plan-json \\\n    && "$6" == --v3-m5-technical-only-campaign-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local run_id="${5##*/}"\n  run_id="${run_id%.json}"\n  [[ "$run_id" =~ ^NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_(EPOCH|RESUME|QUAL_REFERENCE|QUAL_INTERRUPTED|QUAL_COLD)_20261129_[0-9]{3}$ ]] || return 1\n  case "${BASH_REMATCH[1]}" in\n    EPOCH) NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE=epoch ;;\n    RESUME) NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE=resume ;;\n    QUAL_REFERENCE) NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE=qualification_reference ;;\n    QUAL_INTERRUPTED) NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE=qualification_interrupted ;;\n    QUAL_COLD) NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE=qualification_cold ;;\n  esac\n  local expected_plan="$REPO_ROOT/configs/research/$run_id.json"\n  [[ "$5" == "$expected_plan" && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_v3_m5_technical_only_campaign() {\n  matches_bound_native_v3_m5_technical_only_campaign "$@" || { echo \'FATAL: exact current TA campaign CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: current TA campaign requires canonical trainer containment\' >&2; exit 75;\n  }\n  local run_id="${5##*/}"\n  local output="/home/andre2/GX1_RUNS/${run_id%.json}"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: current TA campaign requires fresh canonical output\' >&2; exit 75;\n  }\n  NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN=true\n  NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_JSON="$5"\n  NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  if [[ "$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE" == qualification_* ]]; then\n    TRAINER_MAX_WALL_SECONDS=1800\n    TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 CURRENT TA CAMPAIGN ROUTE 20261129 001\n\n'), ('# BEGIN GX1 CURRENT TA FULL RESUME DISPATCH 20261129 001\n', '# BEGIN GX1 CURRENT TA CAMPAIGN DISPATCH 20261129 001\n  local current_ta_campaign_arg\n  for current_ta_campaign_arg in "$@"; do\n    case "$current_ta_campaign_arg" in\n      --v3-m5-technical-only-campaign-plan-json|--v3-m5-technical-only-campaign-plan-json=*|--v3-m5-technical-only-campaign-plan-sha256|--v3-m5-technical-only-campaign-plan-sha256=*) configure_native_v3_m5_technical_only_campaign "$@"; return ;;\n    esac\n  done\n# END GX1 CURRENT TA CAMPAIGN DISPATCH 20261129 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME="$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME" \\\n', '  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN="$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_JSON="$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_SHA256="$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE="$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE" \\\n'))


def _native_v3_m5_side_mean_campaign_execution(role):
    _native_v3_development_require(role in ('epoch', 'resume', 'qualification_reference',
        'qualification_interrupted', 'qualification_cold'), 'TA_CAMPAIGN_ROLE')
    return (_native_v3_development_execution('warm') if role.startswith('qualification_')
        else _native_v3_m5_technical_only_full_train_execution())


def _native_v3_m5_side_mean_campaign_identity(repo, plan_path):
    require = _native_v3_development_require
    require(type(plan_path) is str, 'TA_CAMPAIGN_TYPED_PATH')
    path = Path(plan_path)
    match = re.fullmatch('NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_(EPOCH|RESUME|QUAL_REFERENCE|QUAL_INTERRUPTED|QUAL_COLD)_20261129_[0-9]{3}', path.stem)
    require(match is not None and path == repo / 'configs/research' / (path.stem + '.json'), 'TA_CAMPAIGN_CANONICAL_PLAN_PATH')
    token = match.group(1)
    role = ('qualification_' + token[5:].lower()) if token.startswith('QUAL_') else token.lower()
    return path.stem, role


def _native_v3_m5_side_mean_campaign_bounds(plan, role):
    require = _native_v3_development_require
    campaign = plan.get('campaign')
    require(type(campaign) is dict and type(campaign.get('campaign_id')) is str
        and campaign['campaign_id'] in frozenset({'NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_001',
            'NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_002'})
        and type(campaign.get('max_epochs')) is int and campaign['max_epochs'] == 30
        and type(campaign.get('batches_per_epoch')) is int and campaign['batches_per_epoch'] == 3694
        and type(campaign.get('TRAIN_rows')) is int and campaign['TRAIN_rows'] == 354550
        and campaign.get('TEST_read_allowed') is False, 'TA_CAMPAIGN_FIXED_BUDGET_AND_TEST_SEAL')
    stopping = campaign.get('early_stopping')
    require(type(stopping) is dict and stopping.get('metric') == 'development_VAL_M5_certified_side_mean_BCE'
        and stopping.get('mode') == 'min' and type(stopping.get('patience')) is int and stopping['patience'] == 3
        and type(stopping.get('min_delta')) in (int, float) and stopping['min_delta'] == 0.0001,
        'TA_CAMPAIGN_FIXED_EARLY_STOP')
    val = campaign.get('development_VAL')
    require(type(val) is dict and val.get('start_inclusive') == '2026-01-01'
        and val.get('end_exclusive') == '2026-07-01' and type(val.get('rows')) is int and val['rows'] == 34934,
        'TA_CAMPAIGN_EXACT_DEVELOPMENT_VAL_ALLOWLIST')
    manifest = val.get('manifest')
    require(type(manifest) is dict and set(manifest) == {'path', 'sha256'}
        and type(manifest['path']) is str and Path(manifest['path']).is_absolute()
        and '..' not in Path(manifest['path']).parts and type(manifest['sha256']) is str
        and re.fullmatch('[0-9a-f]{64}', manifest['sha256']) is not None, 'TA_CAMPAIGN_TYPED_VAL_MANIFEST')
    start, end = plan.get('starting_cursor'), plan.get('ending_cursor')
    phase = plan.get('resume_phase')
    require(type(start) is int and type(end) is int and 0 <= start <= end <= 30 * 3694,
        'TA_CAMPAIGN_TYPED_GLOBAL_CURSORS')
    if role.startswith('qualification_'):
        expected_phase = 'BASELINE_VAL_PENDING' if role == 'qualification_reference' else 'TRAIN'
        require(phase == expected_phase and start < end <= 2
            and (role != 'qualification_reference' or start == 0), 'TA_CAMPAIGN_BOUNDED_QUALIFICATION_PREFIX')
    elif phase == 'BASELINE_VAL_PENDING':
        require(role == 'epoch' and start == 0 and end == 3694, 'TA_CAMPAIGN_FRESH_BASELINE_PHASE')
    elif phase == 'EPOCH_COMPLETE':
        require(role == 'resume' and start > 0 and start % 3694 == 0 and end == start + 3694,
            'TA_CAMPAIGN_NEXT_EPOCH_SEGMENT')
    elif phase == 'TRAIN':
        require(role == 'resume' and start < end and end == ((start // 3694) + 1) * 3694
            and end - start <= 3694, 'TA_CAMPAIGN_ONE_EPOCH_SEGMENT')
    else:
        require(role == 'resume' and phase == 'VAL_PENDING'
            and start == end and end > 0 and end % 3694 == 0, 'TA_CAMPAIGN_EXACT_PENDING_PHASE')
    return {'starting_cursor': start, 'ending_cursor': end, 'optimizer_updates': end - start,
        'resume_phase': phase, 'development_VAL_manifest': manifest}


def _native_v3_m5_side_mean_campaign_without_additions(current):
    require = _native_v3_development_require
    result = dict(current)
    name = 'gx1/contracts/gx1_capped_execution_v1.py'
    begin = '\n# BEGIN GX1 CURRENT TA CAMPAIGN GUARDS 20261129 001\n'
    end = '# END GX1 CURRENT TA CAMPAIGN GUARDS 20261129 001\n'
    value = result[name]
    require(value.count(begin) == 1 and value.endswith(end), 'TA_CAMPAIGN_EXACT_APPEND')
    result[name] = value[:value.index(begin)]
    name = 'scripts/gx1_capped_run.sh'
    value = result[name]
    for anchor, fragment in _V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHELL_ADDITIONS:
        require(value.count(fragment) == value.count(fragment + anchor) == 1, 'TA_CAMPAIGN_EXACT_SHELL_ADDITION')
        value = value.replace(fragment + anchor, anchor, 1)
    result[name] = value
    return result


def native_v3_m5_side_mean_campaign_guard_source_bridge(expected_before):
    import hashlib
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    design = _native_v3_development_read(_V3_M5_TECHNICAL_ONLY_CAMPAIGN_DESIGN['path'],
        _V3_M5_TECHNICAL_ONLY_CAMPAIGN_DESIGN['sha256'])
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    require(type(expected_before) is dict and set(expected_before) >= set(names), 'TA_CAMPAIGN_BEFORE_PROJECTION')
    before = {}
    projection = {}
    for name in names:
        binding = design['source_before'][name]
        expected = expected_before[name]
        digest = expected.get('sha256') if type(expected) is dict else expected
        path = Path(_V3_M5_TECHNICAL_ONLY_CAMPAIGN_DESIGN['path']).parent / 'SOURCE_BEFORE' / name
        require(type(binding) is dict and binding.get('path') == str(repo / name)
            and digest == binding.get('sha256') and path.is_file() and not path.is_symlink()
            and path.resolve() == path, 'TA_CAMPAIGN_CANONICAL_SOURCE_BEFORE')
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, 'TA_CAMPAIGN_SOURCE_BEFORE_SHA')
        before[name] = raw.decode()
        projection[name] = digest
    current = {name: (repo / name).read_text() for name in names}
    require(_native_v3_m5_side_mean_campaign_without_additions(current) == before,
        'TA_CAMPAIGN_PREDECESSOR_UNCHANGED')
    return {'source_design': _V3_M5_TECHNICAL_ONLY_CAMPAIGN_DESIGN, 'baseline_projection': projection,
        'old_guard_routes_preserved': True, 'new_campaign_requires_exact_admission': True,
        'owners': {name: {'original_sha256': projection[name],
            'current_sha256': hashlib.sha256(current[name].encode()).hexdigest()} for name in names}}


def _native_v3_m5_side_mean_campaign_environment(plan_sha256, bound):
    require = _native_v3_development_require
    role = bound['role']
    execution = _native_v3_m5_side_mean_campaign_execution(role)
    prefix = _V3_M5_TECHNICAL_ONLY_CAMPAIGN_PREFIX
    expected = {prefix: 'true', prefix + '_PLAN_JSON': bound['plan']['path'],
        prefix + '_PLAN_SHA256': plan_sha256, prefix + '_ROLE': role,
        'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    require(all(not key.startswith(prefix) or key in expected for key in os.environ), 'TA_CAMPAIGN_UNKNOWN_ENV')
    require(all(value in ('', 'false') for key, value in os.environ.items()
        if key.startswith('GX1_NATIVE_') and not key.startswith(prefix)), 'TA_CAMPAIGN_MIXED_NATIVE_ENV')
    require(all(os.environ.get(key) == value for key, value in expected.items()), 'TA_CAMPAIGN_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_v3_m5_side_mean_campaign_execution(*, plan_sha256):
    from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as owner
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'TA_CAMPAIGN_TYPED_SHA')
    preflight = sys.argv[-1:] == ['--preflight']
    require(len(sys.argv) == (6 if preflight else 5), 'TA_CAMPAIGN_EXACT_ARGV')
    plan_path = sys.argv[2]
    expected = [_V3_M5_TECHNICAL_ONLY_CAMPAIGN_PATH_FLAG, plan_path,
        _V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHA_FLAG, plan_sha256] + (['--preflight'] if preflight else [])
    require(Path.cwd().resolve() == repo and Path(sys.executable).absolute() == repo / '.venv/bin/python'
        and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_m5_side_mean_campaign_v1.py'
        and sys.argv[1:] == expected, 'TA_CAMPAIGN_EXACT_ARGV')
    name, role = _native_v3_m5_side_mean_campaign_identity(repo, plan_path)
    bound = owner.require_current_ta_campaign_metadata(plan_path=plan_path,
        plan_sha256=plan_sha256, admitted=not preflight)
    require(type(bound) is dict and bound.get('role') == role and bound.get('preflight') is preflight
        and bound.get('plan') == {'path': plan_path, 'sha256': plan_sha256}
        and bound.get('output_root') == str(Path('/home/andre2/GX1_RUNS') / name), 'TA_CAMPAIGN_CANONICAL_METADATA_BINDING')
    plan = bound['plan_value']
    require(type(plan) is dict and plan.get('run_id') == name and plan.get('role') == role
        and plan.get('output_root') == bound['output_root'] and plan.get('input_scope') == 'native_XAU_technical_only',
        'TA_CAMPAIGN_EXACT_PLAN_ROLE')
    limits = _native_v3_m5_side_mean_campaign_bounds(plan, role)
    proof = _native_v3_m5_side_mean_campaign_environment(plan_sha256, bound)
    production = role in ('epoch', 'resume')
    return {**proof, **limits, 'plan': bound['plan'], 'output_root': bound['output_root'], 'role': role,
        'preflight': preflight, 'training_authority_granted': not preflight,
        'optimizer_authority_granted': not preflight and limits['optimizer_updates'] > 0,
        'main_fit_authority_granted': not preflight and production and limits['optimizer_updates'] > 0,
        'development_VAL_authority_granted': not preflight and production,
        'kind': 'native_v3_m5_side_mean_campaign', 'metadata_owner_verified_before_NN': True}
# END GX1 CURRENT TA CAMPAIGN GUARDS 20261129 001

# BEGIN GX1 ACCURACY BIAS EVALUATION GUARDS 20261130 001
_ACCURACY_BIAS_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_BIAS_PREPARATION_20261130_001/SOURCE_DESIGN.json', 'sha256': 'f4addbf1751a19a535dddfb7f3ac01060f81141e96af8ec7e29715a8c2d42698'}
_ACCURACY_BIAS_NAME = 'NATIVE_TA_ACCURACY_BIAS_EVALUATION_20261130_001'
_ACCURACY_BIAS_PREFIX = 'GX1_NATIVE_TA_ACCURACY_BIAS_EVALUATION'
_ACCURACY_BIAS_PATH_FLAG = '--accuracy-bias-plan-json'
_ACCURACY_BIAS_SHA_FLAG = '--accuracy-bias-plan-sha256'
_ACCURACY_BIAS_SHELL_ADDITIONS = (('NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN=false\n', '# BEGIN GX1 ACCURACY BIAS EVALUATION STATE 20261130 001\nNATIVE_TA_ACCURACY_BIAS_EVALUATION=false\nNATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_JSON=\nNATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_SHA256=\n# END GX1 ACCURACY BIAS EVALUATION STATE 20261130 001\n'), ('# BEGIN GX1 CURRENT TA CAMPAIGN ROUTE 20261129 001\n', '# BEGIN GX1 ACCURACY BIAS EVALUATION ROUTE 20261130 001\nmatches_bound_native_ta_accuracy_bias_evaluation() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_accuracy_bias_evaluation_v1 \\\n    && "$4" == --accuracy-bias-plan-json && "$6" == --accuracy-bias-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local run_id=NATIVE_TA_ACCURACY_BIAS_EVALUATION_20261130_001\n  local expected_plan="$REPO_ROOT/configs/research/$run_id.json"\n  [[ "$5" == "$expected_plan" && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_ta_accuracy_bias_evaluation() {\n  matches_bound_native_ta_accuracy_bias_evaluation "$@" || { echo \'FATAL: exact accuracy evaluation CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: accuracy evaluation requires canonical trainer containment only\' >&2; exit 75;\n  }\n  local output=/home/andre2/GX1_RUNS/NATIVE_TA_ACCURACY_BIAS_EVALUATION_20261130_001\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: accuracy evaluation requires fresh canonical output\' >&2; exit 75;\n  }\n  NATIVE_TA_ACCURACY_BIAS_EVALUATION=true\n  NATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_JSON="$5"\n  NATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 ACCURACY BIAS EVALUATION ROUTE 20261130 001\n\n'), ('# BEGIN GX1 CURRENT TA CAMPAIGN DISPATCH 20261129 001\n', '# BEGIN GX1 ACCURACY BIAS EVALUATION DISPATCH 20261130 001\n  local accuracy_bias_arg\n  for accuracy_bias_arg in "$@"; do\n    case "$accuracy_bias_arg" in\n      --accuracy-bias-plan-json|--accuracy-bias-plan-json=*|--accuracy-bias-plan-sha256|--accuracy-bias-plan-sha256=*) configure_native_ta_accuracy_bias_evaluation "$@"; return ;;\n    esac\n  done\n# END GX1 ACCURACY BIAS EVALUATION DISPATCH 20261130 001\n'), ('  --setenv=GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN="$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN" \\\n', '  --setenv=GX1_NATIVE_TA_ACCURACY_BIAS_EVALUATION="$NATIVE_TA_ACCURACY_BIAS_EVALUATION" \\\n  --setenv=GX1_NATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_JSON="$NATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_SHA256="$NATIVE_TA_ACCURACY_BIAS_EVALUATION_PLAN_SHA256" \\\n'))


def native_ta_accuracy_bias_evaluation_guard_source_bridge(expected_before):
    """Remove only this new route, restoring both authenticated Q5 owner bytes."""
    import hashlib
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    design = _native_v3_development_read(_ACCURACY_BIAS_DESIGN['path'], _ACCURACY_BIAS_DESIGN['sha256'])
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    require(type(expected_before) is dict and set(expected_before) == set(names), 'ACCURACY_BIAS_EXACT_BEFORE_INVENTORY')
    before = {}; current = {}; owners = {}
    for name in names:
        b = design['before_source'][name]
        expected = expected_before[name]
        digest = expected.get('sha256') if type(expected) is dict else expected
        path = Path(b['path'])
        require(path == Path(_ACCURACY_BIAS_DESIGN['path']).parent / 'SOURCE_BEFORE' / name
            and path.is_file() and not path.is_symlink() and path.resolve() == path
            and b['sha256'] == digest, 'ACCURACY_BIAS_AUTHENTIC_BEFORE')
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, 'ACCURACY_BIAS_BEFORE_SHA')
        before[name] = raw.decode(); current[name] = (repo / name).read_text()
        owners[name] = {'before_sha256': digest, 'after_sha256': hashlib.sha256(current[name].encode()).hexdigest()}
    projection = dict(current); name = names[0]
    begin = '\n# BEGIN GX1 ACCURACY BIAS EVALUATION GUARDS 20261130 001\n'
    end = '# END GX1 ACCURACY BIAS EVALUATION GUARDS 20261130 001\n'
    value = projection[name]
    require(value.count(begin) == 1 and value.endswith(end), 'ACCURACY_BIAS_EXACT_GUARD_APPEND')
    projection[name] = value[:value.index(begin)]
    name = names[1]; value = projection[name]
    for anchor, fragment in _ACCURACY_BIAS_SHELL_ADDITIONS:
        require(value.count(fragment) == value.count(fragment + anchor) == 1, 'ACCURACY_BIAS_EXACT_SHELL_FRAGMENT')
        value = value.replace(fragment + anchor, anchor, 1)
    projection[name] = value
    require(projection == before, 'ACCURACY_BIAS_Q5_GUARDS_BYTE_EXACT')
    return {'source_design': _ACCURACY_BIAS_DESIGN, 'owners': owners,
        'old_guard_routes_preserved': True, 'new_route_evaluation_only': True, 'shell_fragments': 4}


def _native_ta_accuracy_bias_evaluation_environment(plan_sha256, bound):
    require = _native_v3_development_require
    prefix = _ACCURACY_BIAS_PREFIX
    expected = {prefix: 'true', prefix + '_PLAN_JSON': bound['plan']['path'], prefix + '_PLAN_SHA256': plan_sha256,
        'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    fields = {'MAX_WALL_SECONDS': 12000, 'MODEL_MAX_WALL_SECONDS': 11970,
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    require(all(not key.startswith(prefix) or key in expected for key in os.environ), 'ACCURACY_BIAS_UNKNOWN_ENV')
    require(all(value in ('', 'false') for key, value in os.environ.items()
        if key.startswith('GX1_NATIVE_') and not key.startswith(prefix)), 'ACCURACY_BIAS_MIXED_NATIVE_ENV')
    require(all(os.environ.get(key) == value for key, value in expected.items()), 'ACCURACY_BIAS_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def _native_ta_accuracy_bias_evaluation_power_proof(bound):
    """Fresh signed host and NVML power evidence; no scope reuse or sensor fallback."""
    import csv, hashlib, math, subprocess
    from datetime import datetime, timezone
    require = _native_v3_development_require
    design = _native_v3_development_read(_ACCURACY_BIAS_DESIGN['path'], _ACCURACY_BIAS_DESIGN['sha256'])
    target = design['GPU_power_target_W']
    require(type(target) is int and target == 200, 'ACCURACY_BIAS_FIXED_200W_TARGET')
    gpu = bound['plan_value']['metadata']['runtime']['gpu']
    require(type(gpu) is dict and bound['live_runtime']['gpu'] == gpu
        and type(gpu.get('uuid')) is str and re.fullmatch('GPU-[0-9a-fA-F-]{36}', gpu['uuid']) is not None,
        'ACCURACY_BIAS_POWER_GPU_BINDING')
    repo = Path(__file__).resolve().parents[2]
    helper = repo / 'scripts/gx1_host_telemetry_bridge_query.sh'
    require(os.environ.get('GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH') == str(helper)
        and helper.is_file() and not helper.is_symlink() and helper.resolve() == helper,
        'ACCURACY_BIAS_SIGNED_QUERY_OWNER')
    keys = ('URL', 'CERT_PATH', 'CERT_SHA256', 'GPU_UUID', 'TIMEOUT_SECONDS')
    values = [os.environ.get('GX1_TRAINER_HOST_TELEMETRY_' + k) for k in keys]
    require(all(type(v) is str and v for v in values) and values[3] == gpu['uuid'] and values[4] == '2',
        'ACCURACY_BIAS_SIGNED_QUERY_BINDING')
    signed = subprocess.check_output([str(helper), *values, '--host-resources'], text=True, timeout=7).strip()
    fields = next(csv.reader([signed]))
    require(len(fields) == 14 and '\n' not in signed
        and re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', fields[3].strip()) is not None,
        'ACCURACY_BIAS_SIGNED_POWER_FIELDS')
    observed = float(fields[3].strip())
    require(math.isfinite(observed) and observed == target, 'ACCURACY_BIAS_SIGNED_EXACT_POWER')
    nvml_raw = subprocess.check_output(['nvidia-smi', '--id=' + gpu['uuid'], '--query-gpu=uuid,power.limit',
        '--format=csv,noheader,nounits'], text=True, timeout=7).strip()
    rows = list(csv.reader(nvml_raw.splitlines()))
    require(len(rows) == 1 and len(rows[0]) == 2 and rows[0][0].strip() == gpu['uuid']
        and re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', rows[0][1].strip()) is not None,
        'ACCURACY_BIAS_NVML_GPU_IDENTITY')
    watts = float(rows[0][1].strip())
    require(math.isfinite(watts) and watts == target, 'ACCURACY_BIAS_NVML_EXACT_POWER')
    return {'observed_utc': datetime.now(timezone.utc).isoformat(), 'target_power_limit_w': target,
        'gpu_uuid': gpu['uuid'], 'signed_host_query': signed,
        'signed_query_source_sha256': hashlib.sha256(helper.read_bytes()).hexdigest(),
        'nvidia_smi': nvml_raw, 'exact_power_verified_before_NN': True}


def require_native_ta_accuracy_bias_evaluation_execution(*, plan_sha256):
    """Trainer containment is resource geometry, never training permission."""
    from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as owner
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'ACCURACY_BIAS_TYPED_SHA')
    preflight = sys.argv[-1:] == ['--preflight']
    require(len(sys.argv) == (6 if preflight else 5), 'ACCURACY_BIAS_EXACT_ARGV')
    path = str(repo / 'configs/research' / (_ACCURACY_BIAS_NAME + '.json'))
    argv = [_ACCURACY_BIAS_PATH_FLAG, path, _ACCURACY_BIAS_SHA_FLAG, plan_sha256] + (['--preflight'] if preflight else [])
    require(Path.cwd().resolve() == repo and Path(sys.executable).absolute() == repo / '.venv/bin/python'
        and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_accuracy_bias_evaluation_v1.py'
        and sys.argv[1:] == argv, 'ACCURACY_BIAS_EXACT_ARGV')
    bound = owner.inspect(plan_path=path, plan_sha256=plan_sha256, admitted=not preflight)
    root = str(Path('/home/andre2/GX1_RUNS') / _ACCURACY_BIAS_NAME)
    require(type(bound) is dict and bound.get('preflight') is preflight
        and bound.get('plan') == {'path': path, 'sha256': plan_sha256}
        and bound.get('output_root') == root, 'ACCURACY_BIAS_METADATA_BINDING')
    plan = bound['plan_value']
    require(type(plan) is dict and plan.get('run_id') == _ACCURACY_BIAS_NAME and plan.get('role') == 'evaluation'
        and plan.get('source_design') == _ACCURACY_BIAS_DESIGN
        and plan.get('input_scope') == 'native_XAU_technical_only' and plan.get('output_root') == root,
        'ACCURACY_BIAS_EXACT_EVALUATION_IDENTITY')
    expected = {'model_forwards': 1796, 'checkpoint_loads': 3, 'model_restores': 3, 'model_constructions': 1,
        'optimizer_constructions': 1, 'optimizer_steps': 0, 'backward_calls': 0}
    limits = plan.get('limits')
    require(type(limits) is dict and all(type(limits.get(k)) is int and limits[k] == v for k, v in expected.items()),
        'ACCURACY_BIAS_FIXED_ZERO_UPDATE_BUDGET')
    require(plan.get('execution') == _native_v3_m5_technical_only_full_train_execution(), 'ACCURACY_BIAS_RESOURCE_CONTRACT')
    proof = _native_ta_accuracy_bias_evaluation_environment(plan_sha256, bound)
    power = _native_ta_accuracy_bias_evaluation_power_proof(bound)
    return {**proof, **expected, 'power_proof': power, 'plan': bound['plan'], 'output_root': root, 'preflight': preflight,
        'kind': 'native_ta_accuracy_bias_evaluation', 'metadata_owner_verified_before_NN': True,
        'evaluation_authority_granted': not preflight, 'training_authority_granted': False,
        'optimizer_authority_granted': False, 'main_fit_authority_granted': False}
# END GX1 ACCURACY BIAS EVALUATION GUARDS 20261130 001

# BEGIN GX1 BATCH ORDER GUARDS 20261130 001
_BATCH_ORDER_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_BATCH_ORDER_PREPARATION_20261130_002/SOURCE_DESIGN.json', 'sha256': '15a2246b085d2911cf53c029477eb6796f8ce2e024ea75638198ea1dab9c733c'}
_BATCH_ORDER_PREFIX = 'GX1_NATIVE_TA_BATCH_ORDER'
_BATCH_ORDER_PATH_FLAG = '--batch-order-plan-json'
_BATCH_ORDER_SHA_FLAG = '--batch-order-plan-sha256'
_BATCH_ORDER_EXPERIMENT = 'NATIVE_V3_M5_TECHNICAL_ONLY_BATCH_ORDER_TWO_PASS_20261130_001'
_BATCH_ORDER_SHELL_ADDITIONS = (('NATIVE_TA_ACCURACY_BIAS_EVALUATION=false\n', '# BEGIN GX1 BATCH ORDER STATE 20261130 001\nNATIVE_TA_BATCH_ORDER=false\nNATIVE_TA_BATCH_ORDER_PLAN_JSON=\nNATIVE_TA_BATCH_ORDER_PLAN_SHA256=\nNATIVE_TA_BATCH_ORDER_ROLE=\n# END GX1 BATCH ORDER STATE 20261130 001\n'), ('# BEGIN GX1 ACCURACY BIAS EVALUATION ROUTE 20261130 001\n', '# BEGIN GX1 BATCH ORDER ROUTE 20261130 001\nmatches_bound_native_ta_batch_order() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_batch_order_campaign_v1 \\\n    && "$4" == --batch-order-plan-json && "$6" == --batch-order-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local run_id="${5##*/}"\n  run_id="${run_id%.json}"\n  case "$run_id" in\n    NATIVE_TA_BATCH_ORDER_QUAL_REFERENCE_20261130_002) NATIVE_TA_BATCH_ORDER_ROLE=qualification_reference ;;\n    NATIVE_TA_BATCH_ORDER_QUAL_INTERRUPTED_20261130_002) NATIVE_TA_BATCH_ORDER_ROLE=qualification_interrupted ;;\n    NATIVE_TA_BATCH_ORDER_QUAL_COLD_20261130_002) NATIVE_TA_BATCH_ORDER_ROLE=qualification_cold ;;\n    *)\n      [[ "$run_id" =~ ^NATIVE_TA_BATCH_ORDER_(EPOCH|RESUME)_20261130_[0-9]{3}$ ]] || return 1\n      case "${BASH_REMATCH[1]}" in EPOCH) NATIVE_TA_BATCH_ORDER_ROLE=epoch ;; RESUME) NATIVE_TA_BATCH_ORDER_ROLE=resume ;; esac ;;\n  esac\n  local expected_plan="$REPO_ROOT/configs/research/$run_id.json"\n  [[ "$5" == "$expected_plan" && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_ta_batch_order() {\n  matches_bound_native_ta_batch_order "$@" || { echo \'FATAL: exact batch order CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: batch order requires canonical trainer containment\' >&2; exit 75;\n  }\n  local run_id="${5##*/}"\n  local output="/home/andre2/GX1_RUNS/${run_id%.json}"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: batch order requires fresh canonical output\' >&2; exit 75;\n  }\n  NATIVE_TA_BATCH_ORDER=true\n  NATIVE_TA_BATCH_ORDER_PLAN_JSON="$5"\n  NATIVE_TA_BATCH_ORDER_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=12000\n  TRAINER_MODEL_MAX_WALL_SECONDS=11970\n  if [[ "$NATIVE_TA_BATCH_ORDER_ROLE" == qualification_* ]]; then\n    TRAINER_MAX_WALL_SECONDS=1800\n    TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  fi\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 BATCH ORDER ROUTE 20261130 001\n\n'), ('# BEGIN GX1 ACCURACY BIAS EVALUATION DISPATCH 20261130 001\n', '# BEGIN GX1 BATCH ORDER DISPATCH 20261130 001\n  local batch_order_arg\n  for batch_order_arg in "$@"; do\n    case "$batch_order_arg" in\n      --batch-order-plan-json|--batch-order-plan-json=*|--batch-order-plan-sha256|--batch-order-plan-sha256=*) configure_native_ta_batch_order "$@"; return ;;\n    esac\n  done\n# END GX1 BATCH ORDER DISPATCH 20261130 001\n'), ('  --setenv=GX1_NATIVE_TA_ACCURACY_BIAS_EVALUATION="$NATIVE_TA_ACCURACY_BIAS_EVALUATION" \\\n', '  --setenv=GX1_NATIVE_TA_BATCH_ORDER="$NATIVE_TA_BATCH_ORDER" \\\n  --setenv=GX1_NATIVE_TA_BATCH_ORDER_PLAN_JSON="$NATIVE_TA_BATCH_ORDER_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_TA_BATCH_ORDER_PLAN_SHA256="$NATIVE_TA_BATCH_ORDER_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_TA_BATCH_ORDER_ROLE="$NATIVE_TA_BATCH_ORDER_ROLE" \\\n'))


def native_ta_batch_order_guard_source_bridge(expected_before):
    """Restore both captured owners exactly; the former scorer stays historical."""
    import hashlib
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    design = _native_v3_development_read(_BATCH_ORDER_DESIGN['path'], _BATCH_ORDER_DESIGN['sha256'])
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    require(type(expected_before) is dict and set(expected_before) == set(names), 'BATCH_ORDER_EXACT_BEFORE_INVENTORY')
    before = {}; current = {}; owners = {}
    for name in names:
        b = design['before_source'][name]; expected = expected_before[name]
        digest = expected.get('sha256') if type(expected) is dict else expected
        path = Path(b['path'])
        require(path == Path(_BATCH_ORDER_DESIGN['path']).parent / 'SOURCE_BEFORE' / name
            and path.is_file() and not path.is_symlink() and path.resolve() == path
            and b['sha256'] == digest, 'BATCH_ORDER_AUTHENTIC_BEFORE')
        raw = path.read_bytes(); require(hashlib.sha256(raw).hexdigest() == digest, 'BATCH_ORDER_BEFORE_SHA')
        before[name] = raw.decode(); current[name] = (repo / name).read_text()
        owners[name] = {'before_sha256': digest, 'after_sha256': hashlib.sha256(current[name].encode()).hexdigest()}
    projection = dict(current); name = names[0]
    begin = '\n# BEGIN GX1 BATCH ORDER GUARDS 20261130 001\n'
    end = '# END GX1 BATCH ORDER GUARDS 20261130 001\n'
    value = projection[name]
    require(value.count(begin) == 1 and value.endswith(end), 'BATCH_ORDER_EXACT_GUARD_APPEND')
    projection[name] = value[:value.index(begin)]
    name = names[1]; value = projection[name]
    for anchor, fragment in _BATCH_ORDER_SHELL_ADDITIONS:
        require(value.count(fragment) == value.count(fragment + anchor) == 1, 'BATCH_ORDER_EXACT_SHELL_FRAGMENT')
        value = value.replace(fragment + anchor, anchor, 1)
    projection[name] = value
    require(projection == before, 'BATCH_ORDER_PREDECESSOR_GUARDS_BYTE_EXACT')
    return {'source_design': _BATCH_ORDER_DESIGN, 'owners': owners, 'old_guard_routes_preserved': True,
        'new_route_requires_exact_two_pass_admission': True, 'shell_fragments': 4}


def _native_ta_batch_order_identity(repo, path):
    require = _native_v3_development_require
    require(type(path) is str, 'BATCH_ORDER_TYPED_PATH')
    p = Path(path); name = p.stem
    qualified = {'NATIVE_TA_BATCH_ORDER_QUAL_REFERENCE_20261130_002': 'qualification_reference',
        'NATIVE_TA_BATCH_ORDER_QUAL_INTERRUPTED_20261130_002': 'qualification_interrupted',
        'NATIVE_TA_BATCH_ORDER_QUAL_COLD_20261130_002': 'qualification_cold'}
    role = qualified.get(name)
    if role is None:
        matched = re.fullmatch('NATIVE_TA_BATCH_ORDER_(EPOCH|RESUME)_20261130_[0-9]{3}', name)
        require(matched is not None, 'BATCH_ORDER_FIXED_ROLE_IDENTITY')
        role = matched.group(1).lower()
    require(p == repo / 'configs/research' / (name + '.json'), 'BATCH_ORDER_CANONICAL_PLAN_PATH')
    return name, role


def _native_ta_batch_order_execution(role):
    return (_native_v3_development_execution('warm') if role.startswith('qualification_')
        else _native_v3_m5_technical_only_full_train_execution())


def _native_ta_batch_order_bounds(plan, role):
    require = _native_v3_development_require
    campaign = plan.get('campaign')
    require(type(plan.get('authorized_passes')) is int and plan['authorized_passes'] == 2
        and type(plan.get('authorized_optimizer_updates')) is int and plan['authorized_optimizer_updates'] == 7388
        and type(campaign) is dict and campaign.get('campaign_id') == _BATCH_ORDER_EXPERIMENT
        and type(campaign.get('max_epochs')) is int and campaign['max_epochs'] == 30
        and type(campaign.get('batches_per_epoch')) is int and campaign['batches_per_epoch'] == 3694
        and type(campaign.get('TRAIN_rows')) is int and campaign['TRAIN_rows'] == 354550
        and campaign.get('TEST_read_allowed') is False, 'BATCH_ORDER_TWO_PASSES_AND_TEST_SEAL')
    stopping = campaign.get('early_stopping')
    require(type(stopping) is dict and stopping.get('metric') == 'development_VAL_M5_certified_side_mean_BCE'
        and stopping.get('mode') == 'min' and type(stopping.get('patience')) is int and stopping['patience'] == 3
        and type(stopping.get('min_delta')) in (int, float) and stopping['min_delta'] == 0.0001,
        'BATCH_ORDER_UNCHANGED_EARLY_STOP')
    val = campaign.get('development_VAL')
    require(type(val) is dict and val.get('start_inclusive') == '2026-01-01'
        and val.get('end_exclusive') == '2026-07-01' and type(val.get('rows')) is int and val['rows'] == 34934,
        'BATCH_ORDER_EXACT_DEVELOPMENT_VAL')
    manifest = val.get('manifest')
    require(type(manifest) is dict and set(manifest) == {'path', 'sha256'}
        and type(manifest['path']) is str and Path(manifest['path']).is_absolute()
        and '..' not in Path(manifest['path']).parts and type(manifest['sha256']) is str
        and re.fullmatch('[0-9a-f]{64}', manifest['sha256']) is not None, 'BATCH_ORDER_TYPED_VAL_MANIFEST')
    start, end, phase = plan.get('starting_cursor'), plan.get('ending_cursor'), plan.get('resume_phase')
    require(type(start) is int and type(end) is int and 0 <= start <= end <= 7388, 'BATCH_ORDER_EXACT_GLOBAL_BOUND')
    qualified = role.startswith('qualification_')
    require(plan.get('qualification_only') is qualified, 'BATCH_ORDER_QUALIFICATION_IDENTITY')
    if qualified:
        expected = {'qualification_reference': (0, 2, 'BASELINE_VAL_PENDING'),
            'qualification_interrupted': (0, 1, 'TRAIN'), 'qualification_cold': (1, 2, 'TRAIN')}[role]
        require((start, end, phase) == expected, 'BATCH_ORDER_EXACT_QUALIFICATION_PREFIX')
    elif role == 'epoch':
        require((start, end, phase) == (0, 3694, 'BASELINE_VAL_PENDING'), 'BATCH_ORDER_FRESH_FIRST_PASS_ONLY')
    elif phase == 'EPOCH_COMPLETE':
        require(start > 0 and start % 3694 == 0 and end == start + 3694, 'BATCH_ORDER_EXACT_NEXT_PASS')
    elif phase == 'TRAIN':
        require(start < end and end == ((start // 3694) + 1) * 3694 and end - start <= 3694,
            'BATCH_ORDER_EXACT_TRAIN_SUFFIX')
    else:
        require(phase == 'VAL_PENDING' and start == end and end > 0 and end % 3694 == 0,
            'BATCH_ORDER_AUTHENTIC_VAL_PENDING_ONLY')
    updates = end - start
    scoring = (1 if role == 'qualification_reference' else 0) if qualified else (274 if role == 'epoch' else 137)
    counters = {'model_constructions': 1, 'optimizer_constructions': 1, 'optimizer_steps': updates,
        'backward_calls': updates, 'model_forwards': updates + scoring, 'backbone_forwards': updates + scoring,
        'readout_forwards': updates + scoring, 'scoring_forwards': scoring,
        'checkpoint_loads': int(role not in ('epoch', 'qualification_reference')),
        'model_restores': int(role not in ('epoch', 'qualification_reference')),
        'TEST_rows': 0, 'GC_rows': 0, 'M1_rows': 0, 'normalization_fits': 0, 'prior_fits': 0}
    limits = plan.get('limits')
    require(type(limits) is dict and all(type(limits.get(k)) is int and limits[k] == v for k, v in counters.items()),
        'BATCH_ORDER_EXACT_OPERATION_COUNTS')
    return {'starting_cursor': start, 'ending_cursor': end, 'optimizer_updates': updates,
        'resume_phase': phase, 'development_VAL_manifest': manifest}


def _native_ta_batch_order_environment(plan_sha256, bound, role):
    require = _native_v3_development_require
    prefix = _BATCH_ORDER_PREFIX; execution = _native_ta_batch_order_execution(role)
    expected = {prefix: 'true', prefix + '_PLAN_JSON': bound['plan']['path'], prefix + '_PLAN_SHA256': plan_sha256,
        prefix + '_ROLE': role, 'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    fields = {'MAX_WALL_SECONDS': execution['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    require(all(not key.startswith(prefix) or key in expected for key in os.environ), 'BATCH_ORDER_UNKNOWN_ENV')
    require(all(value in ('', 'false') for key, value in os.environ.items()
        if key.startswith('GX1_NATIVE_') and not key.startswith(prefix)), 'BATCH_ORDER_MIXED_NATIVE_ENV')
    require(all(os.environ.get(key) == value for key, value in expected.items()), 'BATCH_ORDER_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_ta_batch_order_execution(*, plan_sha256):
    from gx1.audit import native_future_state_batch_order_campaign_v1 as owner
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'BATCH_ORDER_TYPED_SHA')
    preflight = sys.argv[-1:] == ['--preflight']
    require(len(sys.argv) == (6 if preflight else 5), 'BATCH_ORDER_EXACT_ARGV')
    path = sys.argv[2]; name, role = _native_ta_batch_order_identity(repo, path)
    argv = [_BATCH_ORDER_PATH_FLAG, path, _BATCH_ORDER_SHA_FLAG, plan_sha256] + (['--preflight'] if preflight else [])
    require(Path.cwd().resolve() == repo and Path(sys.executable).absolute() == repo / '.venv/bin/python'
        and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_batch_order_campaign_v1.py'
        and sys.argv[1:] == argv, 'BATCH_ORDER_EXACT_ARGV')
    bound = owner.inspect(plan_path=path, plan_sha256=plan_sha256, admitted=not preflight)
    root = str(Path('/home/andre2/GX1_RUNS') / name)
    require(type(bound) is dict and bound.get('role') == role and bound.get('preflight') is preflight
        and bound.get('plan') == {'path': path, 'sha256': plan_sha256}
        and bound.get('output_root') == root, 'BATCH_ORDER_METADATA_BINDING')
    plan = bound['plan_value']
    require(type(plan) is dict and plan.get('run_id') == name and plan.get('role') == role
        and plan.get('source_design') == _BATCH_ORDER_DESIGN and plan.get('input_scope') == 'native_XAU_technical_only'
        and plan.get('output_root') == root and plan.get('execution') == _native_ta_batch_order_execution(role),
        'BATCH_ORDER_EXACT_PLAN_IDENTITY')
    design = _native_v3_development_read(_BATCH_ORDER_DESIGN['path'], _BATCH_ORDER_DESIGN['sha256'])
    require(type(design.get('GPU_power_target_W')) is int and design['GPU_power_target_W'] == 200
        and design.get('experiment_id') == _BATCH_ORDER_EXPERIMENT, 'BATCH_ORDER_FIXED_SOURCE_DESIGN')
    limits = _native_ta_batch_order_bounds(plan, role)
    resource = _native_ta_batch_order_environment(plan_sha256, bound, role)
    power = _native_ta_accuracy_bias_evaluation_power_proof(bound)
    production = role in ('epoch', 'resume')
    return {**resource, **limits, 'plan': bound['plan'], 'output_root': root, 'role': role, 'preflight': preflight,
        'kind': 'native_ta_batch_order', 'metadata_owner_verified_before_NN': True, 'power_proof': power,
        'training_authority_granted': not preflight, 'optimizer_authority_granted': not preflight and limits['optimizer_updates'] > 0,
        'main_fit_authority_granted': not preflight and production and limits['optimizer_updates'] > 0,
        'development_VAL_authority_granted': not preflight and production}
# END GX1 BATCH ORDER GUARDS 20261130 001

# BEGIN GX1 FROZEN TRAIN READOUT GUARDS 20261201 001
_FROZEN_TRAIN_READOUT_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FROZEN_TRAIN_READOUT_PREPARATION_20261201_001/SOURCE_DESIGN.json', 'sha256': '0b74a8ca9f261a80e4b5f2800b713ed75e215ded908fe60c61730a6c8aabd702'}
_FROZEN_TRAIN_READOUT_NAME = 'NATIVE_TA_FROZEN_TRAIN_READOUT_20261201_001'
_FROZEN_TRAIN_READOUT_PREFIX = 'GX1_NATIVE_TA_FROZEN_TRAIN_READOUT'
_FROZEN_TRAIN_READOUT_PATH_FLAG = '--batch-order-train-evaluation-plan-json'
_FROZEN_TRAIN_READOUT_SHA_FLAG = '--batch-order-train-evaluation-plan-sha256'
_FROZEN_TRAIN_READOUT_SHELL_ADDITIONS = (('NATIVE_TA_BATCH_ORDER=false\n', '# BEGIN GX1 FROZEN TRAIN READOUT STATE 20261201 001\nNATIVE_TA_FROZEN_TRAIN_READOUT=false\nNATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_JSON=\nNATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_SHA256=\n# END GX1 FROZEN TRAIN READOUT STATE 20261201 001\n'), ('# BEGIN GX1 BATCH ORDER ROUTE 20261130 001\n', '# BEGIN GX1 FROZEN TRAIN READOUT ROUTE 20261201 001\nmatches_bound_native_ta_frozen_train_readout() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_batch_order_train_evaluation_v1 \\\n    && "$4" == --batch-order-train-evaluation-plan-json \\\n    && "$6" == --batch-order-train-evaluation-plan-sha256 && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local run_id=NATIVE_TA_FROZEN_TRAIN_READOUT_20261201_001\n  local expected_plan="$REPO_ROOT/configs/research/$run_id.json"\n  [[ "$5" == "$expected_plan" && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_ta_frozen_train_readout() {\n  matches_bound_native_ta_frozen_train_readout "$@" || { echo \'FATAL: exact frozen TRAIN readout CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == trainer && "$MEM" == 20G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: frozen TRAIN readout requires canonical trainer containment only\' >&2; exit 75;\n  }\n  local output=/home/andre2/GX1_RUNS/NATIVE_TA_FROZEN_TRAIN_READOUT_20261201_001\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" \\\n    && ! -L "${output%/*}" && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || {\n    echo \'FATAL: frozen TRAIN readout requires fresh canonical output\' >&2; exit 75;\n  }\n  NATIVE_TA_FROZEN_TRAIN_READOUT=true\n  NATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_JSON="$5"\n  NATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cuda\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=1800\n  TRAINER_MODEL_MAX_WALL_SECONDS=1770\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 FROZEN TRAIN READOUT ROUTE 20261201 001\n\n'), ('# BEGIN GX1 BATCH ORDER DISPATCH 20261130 001\n', '# BEGIN GX1 FROZEN TRAIN READOUT DISPATCH 20261201 001\n  local frozen_train_readout_arg\n  for frozen_train_readout_arg in "$@"; do\n    case "$frozen_train_readout_arg" in\n      --batch-order-train-evaluation-plan-json|--batch-order-train-evaluation-plan-json=*|--batch-order-train-evaluation-plan-sha256|--batch-order-train-evaluation-plan-sha256=*) configure_native_ta_frozen_train_readout "$@"; return ;;\n    esac\n  done\n# END GX1 FROZEN TRAIN READOUT DISPATCH 20261201 001\n'), ('  --setenv=GX1_NATIVE_TA_BATCH_ORDER="$NATIVE_TA_BATCH_ORDER" \\\n', '  --setenv=GX1_NATIVE_TA_FROZEN_TRAIN_READOUT="$NATIVE_TA_FROZEN_TRAIN_READOUT" \\\n  --setenv=GX1_NATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_JSON="$NATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_SHA256="$NATIVE_TA_FROZEN_TRAIN_READOUT_PLAN_SHA256" \\\n'))


def native_ta_frozen_train_readout_guard_source_bridge(expected_before):
    """Remove only this finite readout route, restoring both captured guard owners."""
    import hashlib
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    design = _native_v3_development_read(_FROZEN_TRAIN_READOUT_DESIGN['path'], _FROZEN_TRAIN_READOUT_DESIGN['sha256'])
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    require(type(expected_before) is dict and set(expected_before) == set(names), 'FROZEN_TRAIN_EXACT_BEFORE_INVENTORY')
    before = {}; current = {}; owners = {}
    for name in names:
        b = design['before_source'][name]; expected = expected_before[name]
        digest = expected.get('sha256') if type(expected) is dict else expected
        path = Path(b['path'])
        require(path == Path(_FROZEN_TRAIN_READOUT_DESIGN['path']).parent / 'SOURCE_BEFORE' / name
            and path.is_file() and not path.is_symlink() and path.resolve() == path
            and b['sha256'] == digest, 'FROZEN_TRAIN_AUTHENTIC_BEFORE')
        raw = path.read_bytes(); require(hashlib.sha256(raw).hexdigest() == digest, 'FROZEN_TRAIN_BEFORE_SHA')
        before[name] = raw.decode(); current[name] = (repo / name).read_text()
        owners[name] = {'before_sha256': digest, 'after_sha256': hashlib.sha256(current[name].encode()).hexdigest()}
    projection = dict(current); name = names[0]
    begin = '\n# BEGIN GX1 FROZEN TRAIN READOUT GUARDS 20261201 001\n'
    end = '# END GX1 FROZEN TRAIN READOUT GUARDS 20261201 001\n'
    value = projection[name]
    require(value.count(begin) == 1 and value.endswith(end), 'FROZEN_TRAIN_EXACT_GUARD_APPEND')
    projection[name] = value[:value.index(begin)]
    name = names[1]; value = projection[name]
    for anchor, fragment in _FROZEN_TRAIN_READOUT_SHELL_ADDITIONS:
        require(value.count(fragment) == value.count(fragment + anchor) == 1, 'FROZEN_TRAIN_EXACT_SHELL_FRAGMENT')
        value = value.replace(fragment + anchor, anchor, 1)
    projection[name] = value
    require(projection == before, 'FROZEN_TRAIN_PREDECESSOR_GUARDS_BYTE_EXACT')
    return {'source_design': _FROZEN_TRAIN_READOUT_DESIGN, 'owners': owners, 'old_guard_routes_preserved': True,
        'new_route_frozen_TRAIN_evaluation_only': True, 'shell_fragments': 4}


def _native_ta_frozen_train_readout_environment(plan_sha256, bound):
    require = _native_v3_development_require
    prefix = _FROZEN_TRAIN_READOUT_PREFIX
    expected = {prefix: 'true', prefix + '_PLAN_JSON': bound['plan']['path'], prefix + '_PLAN_SHA256': plan_sha256,
        'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    fields = {'MAX_WALL_SECONDS': 1800, 'MODEL_MAX_WALL_SECONDS': 1770,
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    require(all(not key.startswith(prefix) or key in expected for key in os.environ), 'FROZEN_TRAIN_UNKNOWN_ENV')
    require(all(value in ('', 'false') for key, value in os.environ.items()
        if key.startswith('GX1_NATIVE_') and not key.startswith(prefix)), 'FROZEN_TRAIN_MIXED_NATIVE_ENV')
    require(all(os.environ.get(key) == value for key, value in expected.items()), 'FROZEN_TRAIN_EXACT_RESOURCE_ENV')
    return require_guarded_cuda_trainer_execution()


def require_native_ta_frozen_train_readout_execution(*, plan_sha256):
    """Only frozen TRAIN scoring; no fit, optimizer step or development VAL authority."""
    from gx1.audit import native_future_state_batch_order_train_evaluation_v1 as owner
    require = _native_v3_development_require
    repo = Path(__file__).resolve().parents[2]
    require(type(plan_sha256) is str and re.fullmatch('[0-9a-f]{64}', plan_sha256) is not None, 'FROZEN_TRAIN_TYPED_SHA')
    preflight = sys.argv[-1:] == ['--preflight']
    require(len(sys.argv) == (6 if preflight else 5), 'FROZEN_TRAIN_EXACT_ARGV')
    path = str(repo / 'configs/research' / (_FROZEN_TRAIN_READOUT_NAME + '.json'))
    argv = [_FROZEN_TRAIN_READOUT_PATH_FLAG, path, _FROZEN_TRAIN_READOUT_SHA_FLAG, plan_sha256] + (['--preflight'] if preflight else [])
    require(Path.cwd().resolve() == repo and Path(sys.executable).absolute() == repo / '.venv/bin/python'
        and Path(sys.argv[0]).resolve() == repo / 'gx1/audit/native_future_state_batch_order_train_evaluation_v1.py'
        and sys.argv[1:] == argv, 'FROZEN_TRAIN_EXACT_ARGV')
    bound = owner.inspect(plan_path=path, plan_sha256=plan_sha256, admitted=not preflight)
    root = str(Path('/home/andre2/GX1_RUNS') / _FROZEN_TRAIN_READOUT_NAME)
    require(type(bound) is dict and bound.get('preflight') is preflight and bound.get('role') == 'evaluation'
        and bound.get('plan') == {'path': path, 'sha256': plan_sha256}
        and bound.get('output_root') == root, 'FROZEN_TRAIN_METADATA_BINDING')
    plan = bound['plan_value']
    require(type(plan) is dict and plan.get('run_id') == _FROZEN_TRAIN_READOUT_NAME and plan.get('role') == 'evaluation'
        and plan.get('source_design') == _FROZEN_TRAIN_READOUT_DESIGN and plan.get('input_scope') == 'native_XAU_technical_only'
        and plan.get('output_root') == root and plan.get('execution') == _native_v3_development_execution('warm'),
        'FROZEN_TRAIN_EXACT_PLAN_IDENTITY')
    design = _native_v3_development_read(_FROZEN_TRAIN_READOUT_DESIGN['path'], _FROZEN_TRAIN_READOUT_DESIGN['sha256'])
    require(type(design.get('GPU_power_target_W')) is int and design['GPU_power_target_W'] == 200,
        'FROZEN_TRAIN_FIXED_200W_TARGET')
    expected = {'model_forwards': 1385, 'backbone_forwards': 1385, 'readout_forwards': 1385, 'scoring_forwards': 1385,
        'model_constructions': 1, 'optimizer_constructions': 1, 'checkpoint_loads': 1, 'model_restores': 1,
        'optimizer_steps': 0, 'backward_calls': 0, 'checkpoint_writes': 0, 'development_VAL_forward_rows': 0,
        'development_VAL_context_rows': 0, 'CONTROL_VAL_TEST_rows': 0, 'TEST_rows': 0, 'GC_rows': 0, 'M1_rows': 0,
        'normalization_fits': 0, 'prior_fits': 0, 'logit_archive_writes': 1, 'logit_archive_readbacks': 1,
        'feature_cache_payload_loads': 1, 'target_archive_loads': 1, 'truth_fields_decoded': 14, 'TRAIN_forward_rows': 354550}
    limits = plan.get('limits')
    require(type(limits) is dict and all(type(limits.get(k)) is int and limits[k] == v for k, v in expected.items()),
        'FROZEN_TRAIN_EXACT_ZERO_UPDATE_COUNTS')
    resource = _native_ta_frozen_train_readout_environment(plan_sha256, bound)
    power = _native_ta_accuracy_bias_evaluation_power_proof(bound)
    return {**resource, **expected, 'plan': bound['plan'], 'output_root': root, 'preflight': preflight,
        'kind': 'native_ta_frozen_train_readout', 'metadata_owner_verified_before_NN': True, 'power_proof': power,
        'evaluation_authority_granted': not preflight, 'training_authority_granted': False,
        'optimizer_authority_granted': False, 'main_fit_authority_granted': False, 'development_VAL_authority_granted': False}
# END GX1 FROZEN TRAIN READOUT GUARDS 20261201 001

# BEGIN GX1 STRUCTURED CALIBRATION GUARDS 20261201 001
_STRUCTURED_CALIBRATION_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FIXED_POOL_PREPARATION_20261201_001/SOURCE_DESIGN.json', 'sha256': 'b386c13bed4545bfea50a3c681917ce674a9ecacaef9df3b9accc93ff19cc584'}
_STRUCTURED_CALIBRATION_CAPTURE = {'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_STRUCTURED_CALIBRATION_PREPARATION_20261201_001/SOURCE_BEFORE_CAPTURE.json', 'sha256': 'ba728529affcf266c1127f08802adf5d55e6916c257240dd32022daf9b291563'}
_STRUCTURED_CALIBRATION_NAME = 'NATIVE_TA_FIXED_POOL_20261201_001'
_STRUCTURED_CALIBRATION_PREFIX = 'GX1_NATIVE_TA_STRUCTURED_CALIBRATION'
_STRUCTURED_CALIBRATION_SHELL_INSERTIONS = (('# BEGIN GX1 FROZEN TRAIN READOUT STATE 20261201 001\n', '# BEGIN GX1 STRUCTURED CALIBRATION 20261201 001 STATE\nNATIVE_TA_STRUCTURED_CALIBRATION=false\nNATIVE_TA_STRUCTURED_CALIBRATION_PLAN_JSON=\nNATIVE_TA_STRUCTURED_CALIBRATION_PLAN_SHA256=\n# END GX1 STRUCTURED CALIBRATION 20261201 001 STATE\n'), ('# BEGIN GX1 FROZEN TRAIN READOUT ROUTE 20261201 001\n', '# BEGIN GX1 STRUCTURED CALIBRATION 20261201 001 ROUTE\nmatches_bound_native_ta_structured_calibration() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_frozen_logit_calibration_experiment_v1 \\\n    && "$4" == --calibration-plan-json && "$6" == --calibration-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local expected_plan="$REPO_ROOT/configs/research/NATIVE_TA_FIXED_POOL_20261201_001.json"\n  [[ "$5" == "$expected_plan" && -f "$expected_plan" && ! -L "$expected_plan" \\\n    && "$(readlink -f "$expected_plan")" == "$expected_plan" \\\n    && "$(/usr/bin/sha256sum "$expected_plan" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_ta_structured_calibration() {\n  matches_bound_native_ta_structured_calibration "$@" || { echo \'FATAL: exact CPU calibration CLI/plan required\' >&2; exit 75; }\n  [[ "$JOB_CLASS" == producer && "$MEM" == 4G && "$SWAP" == 512M \\\n    && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: CPU calibration requires producer4G/512M only\' >&2; exit 75;\n  }\n  local output=/home/andre2/GX1_RUNS/NATIVE_TA_FIXED_POOL_20261201_001\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" && ! -L "${output%/*}" \\\n    && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || { echo \'FATAL: CPU calibration requires fresh ROOT\' >&2; exit 75; }\n  NATIVE_TA_STRUCTURED_CALIBRATION=true\n  NATIVE_TA_STRUCTURED_CALIBRATION_PLAN_JSON="$5"\n  NATIVE_TA_STRUCTURED_CALIBRATION_PLAN_SHA256="$7"\n  TRAINER_DEVICE=cpu\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_MAX_WALL_SECONDS=300\n  TRAINER_MODEL_MAX_WALL_SECONDS=270\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 STRUCTURED CALIBRATION 20261201 001 ROUTE\n\n'), ('# BEGIN GX1 FROZEN TRAIN READOUT DISPATCH 20261201 001\n', '# BEGIN GX1 STRUCTURED CALIBRATION 20261201 001 DISPATCH\n  local structured_calibration_arg\n  for structured_calibration_arg in "$@"; do\n    case "$structured_calibration_arg" in\n      --calibration-plan-json|--calibration-plan-json=*|--calibration-plan-sha256|--calibration-plan-sha256=*) configure_native_ta_structured_calibration "$@"; return ;;\n    esac\n  done\n# END GX1 STRUCTURED CALIBRATION 20261201 001 DISPATCH\n'), ('  --setenv=GX1_NATIVE_TA_FROZEN_TRAIN_READOUT="$NATIVE_TA_FROZEN_TRAIN_READOUT" \\\n', '  --setenv=GX1_NATIVE_TA_STRUCTURED_CALIBRATION="$NATIVE_TA_STRUCTURED_CALIBRATION" \\\n  --setenv=GX1_NATIVE_TA_STRUCTURED_CALIBRATION_PLAN_JSON="$NATIVE_TA_STRUCTURED_CALIBRATION_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_TA_STRUCTURED_CALIBRATION_PLAN_SHA256="$NATIVE_TA_STRUCTURED_CALIBRATION_PLAN_SHA256" \\\n'))
_STRUCTURED_CALIBRATION_SHELL_CONDITIONS = (('"$JOB_CLASS" == trainer || "$CUDA_PRODUCER_GUARD" == true', '"$JOB_CLASS" == trainer || "$CUDA_PRODUCER_GUARD" == true || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true', 6), ('"$GX1_CAPPED_CLASS" == trainer || "$GX1_CUDA_PRODUCER_GUARD" == true', '"$GX1_CAPPED_CLASS" == trainer || "$GX1_CUDA_PRODUCER_GUARD" == true || "$GX1_NATIVE_TA_STRUCTURED_CALIBRATION" == true', 1), ('&& "$TRAINER_DEVICE" == cuda ]]; then', '&& ( "$TRAINER_DEVICE" == cuda || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true ) ]]; then', 1))
_STRUCTURED_CALIBRATION_WRAPPER_CONDITION = ('if [[ "$GX1_TRAINER_DEVICE" == cuda ]]; then', 'if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true ]]; then', 3)
_STRUCTURED_CALIBRATION_WRAPPER_EXCEPTION = ('if [[ "$GX1_CAPPED_CLASS" == producer \\\n  && ( "$GX1_TRAINER_EXECUTION_MODE" != cuda_producer || "$GX1_TRAINER_DEVICE" != cuda ) ]]; then', 'if [[ "$GX1_CAPPED_CLASS" == producer \\\n  && ( "$GX1_TRAINER_EXECUTION_MODE" != cuda_producer || "$GX1_TRAINER_DEVICE" != cuda ) \\\n  && ! ( "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true && "$GX1_TRAINER_DEVICE" == cpu && "$GX1_TRAINER_EXECUTION_MODE" == canonical ) ]]; then')


def _native_ta_structured_calibration_execution():
    return {'class':'producer','device':'cpu','memory':'4G','swap':'512M','cpu_affinity':list(range(8)),
        'numerical_threads':1,'tasks_max':64,'outer_seconds':300,'internal_seconds':270,'kill_after_seconds':10,
        'GPU_power_limit_W':250,'GPU_draw_stop_W':250,'GPU_core_stop_C':75,'GPU_memory_stop_C':80,
        'GPU_memory_used_stop_MiB':12288,'CPU_stop_C':80,'CPU_package_stop_W':125,
        'host_min_available_bytes':8589934592,'host_min_commit_headroom_bytes':8589934592,'watchdog_interval_seconds':1}


def native_ta_structured_calibration_source_bridge(expected_before):
    """Restore the three exact pre-fit guard owners; no legacy route is changed."""
    import hashlib
    require=_native_v3_development_require
    capture=_native_v3_development_read(_STRUCTURED_CALIBRATION_CAPTURE['path'],_STRUCTURED_CALIBRATION_CAPTURE['sha256'])
    before=capture['before_source'];repo=Path(__file__).resolve().parents[2]
    require(type(expected_before)is dict and set(expected_before)==set(before),'CALIBRATION_EXACT_BEFORE_INVENTORY')
    old={};now={};owners={}
    for name,b in before.items():
        expected=expected_before[name];digest=expected.get('sha256')if type(expected)is dict else expected
        path=Path(b['path']);require(path.is_file()and not path.is_symlink()and path.resolve()==path and digest==b['sha256'],'CALIBRATION_AUTHENTIC_BEFORE')
        old[name]=path.read_text();require(hashlib.sha256(old[name].encode()).hexdigest()==digest,'CALIBRATION_BEFORE_SHA')
        now[name]=(repo/name).read_text();owners[name]={'before_sha256':digest,'after_sha256':hashlib.sha256(now[name].encode()).hexdigest()}
    restored=dict(now);name='gx1/contracts/gx1_capped_execution_v1.py';begin='\n# BEGIN GX1 STRUCTURED CALIBRATION GUARDS 20261201 001\n';end='# END GX1 STRUCTURED CALIBRATION GUARDS 20261201 001\n'
    value=restored[name];require(value.count(begin)==1 and value.endswith(end),'CALIBRATION_EXACT_GUARD_APPEND');restored[name]=value[:value.index(begin)]
    name='scripts/gx1_capped_run.sh';value=restored[name]
    for anchor,fragment in _STRUCTURED_CALIBRATION_SHELL_INSERTIONS:
        require(value.count(fragment+anchor)==1 and value.count(fragment)==1,'CALIBRATION_EXACT_SHELL_INSERTION');value=value.replace(fragment+anchor,anchor,1)
    for before_value,after_value,count in _STRUCTURED_CALIBRATION_SHELL_CONDITIONS:
        require(value.count(after_value)==count,'CALIBRATION_EXACT_MONITOR_DISPATCH');value=value.replace(after_value,before_value)
    restored[name]=value;name='scripts/gx1_guarded_trainer_exec.sh';before_value,after_value,count=_STRUCTURED_CALIBRATION_WRAPPER_CONDITION
    require(restored[name].count(after_value)==count,'CALIBRATION_EXACT_CPU_MONITOR_CONDITIONS');restored[name]=restored[name].replace(after_value,before_value)
    before_value,after_value=_STRUCTURED_CALIBRATION_WRAPPER_EXCEPTION
    require(restored[name].count(after_value)==1,'CALIBRATION_EXACT_CPU_PRODUCER_EXCEPTION');restored[name]=restored[name].replace(after_value,before_value,1)
    require(restored==old,'CALIBRATION_PREDECESSOR_THREE_OWNERS_BYTE_EXACT')
    return {'source_design':_STRUCTURED_CALIBRATION_DESIGN,'before_capture':_STRUCTURED_CALIBRATION_CAPTURE,'owners':owners,
        'old_routes_preserved':True,'CPU_fit_uses_existing_signed_host_monitor':True,'wrapper_conditions':3,
        'shell_insertions':4,'wrapper_CPU_producer_exception':1,'shell_dispatch_condition_counts':[x[2]for x in _STRUCTURED_CALIBRATION_SHELL_CONDITIONS]}


def _native_ta_structured_calibration_environment(plan_sha256,bound):
    require=_native_v3_development_require;prefix=_STRUCTURED_CALIBRATION_PREFIX
    expected={prefix:'true',prefix+'_PLAN_JSON':bound['plan']['path'],prefix+'_PLAN_SHA256':plan_sha256,
        'GX1_CAPPED_CLASS':'producer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cpu','GX1_TRAINER_EXECUTION_MODE':'canonical',
        'GX1_CAPPED_MEMORY_BYTES':str(4*1024**3),'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'64',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    for name in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','ARROW_NUM_THREADS','POLARS_MAX_THREADS'):expected[name]='1'
    fields={'MAX_WALL_SECONDS':300,'MODEL_MAX_WALL_SECONDS':270,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+key:str(value)for key,value in fields.items()})
    require(all(not key.startswith(prefix)or key in expected for key in os.environ),'CALIBRATION_UNKNOWN_ENV')
    require(all(value in('','false')for key,value in os.environ.items()if key.startswith('GX1_NATIVE_')and not key.startswith(prefix)),'CALIBRATION_MIXED_NATIVE_ENV')
    require(all(os.environ.get(k)==v for k,v in expected.items()),'CALIBRATION_EXACT_CPU_RESOURCE_ENV')
    require(os.sched_getaffinity(0)==set(range(8)),'CALIBRATION_EXACT_CPU_AFFINITY')
    proof=_require_capped_cgroup_limits(environ=os.environ,read_text=None,max_memory_bytes=4*1024**3,max_pids=64,error_prefix='GX1_CPU_CALIBRATION')
    require(proof['memory_max']==proof['memory_high']==4*1024**3 and proof['swap']==512*1024**2 and proof['pids']==64,'CALIBRATION_EXACT_KERNEL_LIMITS')
    return {**proof,'lock':require_capped_lock_ancestry(),'cpu_affinity':list(range(8)),'numerical_threads':1,'host_monitor':'existing_signed_windows_bridge_CPU_opt_in'}


def require_native_ta_structured_calibration_execution(*,plan_sha256):
    from gx1.audit import native_frozen_logit_calibration_experiment_v1 as owner
    require=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];preflight=sys.argv[-1:]==['--preflight']
    require(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'CALIBRATION_TYPED_SHA')
    path=str(repo/'configs/research'/(_STRUCTURED_CALIBRATION_NAME+'.json'))
    args=['--calibration-plan-json',path,'--calibration-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    require(Path.cwd()==repo and Path(sys.executable).absolute()==repo/'.venv/bin/python'
        and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_frozen_logit_calibration_experiment_v1.py'and sys.argv[1:]==args,'CALIBRATION_EXACT_CLI')
    bound=owner.inspect(plan_path=path,plan_sha256=plan_sha256,admitted=not preflight);plan=bound['plan_value']
    require(bound['plan']=={'path':path,'sha256':plan_sha256}and bound['preflight']is preflight and bound['role']=='evaluation'
        and bound['output_root']==str(Path('/home/andre2/GX1_RUNS')/_STRUCTURED_CALIBRATION_NAME),'CALIBRATION_EXACT_METADATA_BINDING')
    require(plan['run_id']==_STRUCTURED_CALIBRATION_NAME and plan['role']=='evaluation'and plan['output_root']==bound['output_root']
        and plan['input_scope']=='frozen_logits_no_fit_probability_pool_full_TRAIN_then_VAL'
        and plan['source_design']==owner.DESIGN==_STRUCTURED_CALIBRATION_DESIGN and plan['method']==owner.METHOD
        and plan['execution']==_native_ta_structured_calibration_execution(),'CALIBRATION_EXACT_PLAN_SCOPE')
    limits={'calibration_fits':0,'neural_forwards':0,'model_constructions':0,'optimizer_constructions':0,'optimizer_steps':0,'backward_calls':0,
        'PT_checkpoint_loads':0,'TRAIN_rows':354550,'development_VAL_rows':34934,'TEST_rows':0,'GC_rows':0,'M1_rows':0,'input_logit_archives':4,'fitted_parameters':0}
    require(all(type(plan['limits'].get(k))is int and plan['limits'][k]==v for k,v in limits.items()),'CALIBRATION_EXACT_FINITE_COUNTS')
    proof=_native_ta_structured_calibration_environment(plan_sha256,bound)
    return {**proof,'plan':bound['plan'],'output_root':bound['output_root'],'role':'evaluation','preflight':preflight,
        'kind':'native_ta_fixed_pool_CPU_only','evaluation_authority_granted':not preflight,'calibration_fit_authority_granted':False,
        'training_authority_granted':False,'neural_training_authority_granted':False,'optimizer_authority_granted':False,'main_fit_authority_granted':False}
# END GX1 STRUCTURED CALIBRATION GUARDS 20261201 001

# BEGIN GX1 FROZEN POOL QUALIFICATION GUARDS 20261201 001
_FROZEN_POOL_QUALIFICATION_BEFORE = {'path':'/home/andre2/GX1_RUNS/GX1_FOUR_IMPROVEMENTS_PREPARATION_20261201_001/POOL_QUALIFICATION_GUARD_SOURCE_BEFORE.json','sha256':'01073240b8e21a5d6e36e950f7e18b818d68607a49154d698237f6533c584288'}
_FROZEN_POOL_QUALIFICATION_NAMES = {'cpu_review':'NATIVE_TA_F64_PROFILE_REVIEW_20261201_001','native_parity':'NATIVE_TA_TWO_NN_PARITY_20261201_002'}
_FROZEN_POOL_QUALIFICATION_PREFIX = 'GX1_NATIVE_FROZEN_POOL_QUALIFICATION'
_FROZEN_POOL_QUALIFICATION_CPU_FLAG = 'GX1_NATIVE_FROZEN_POOL_CPU_REVIEW'
_FROZEN_POOL_QUALIFICATION_SHELL_INSERTIONS = (('# BEGIN GX1 STRUCTURED CALIBRATION 20261201 001 STATE\n', '# BEGIN GX1 FROZEN POOL QUALIFICATION 20261201 001 STATE\nNATIVE_FROZEN_POOL_QUALIFICATION=false\nNATIVE_FROZEN_POOL_QUALIFICATION_KIND=\nNATIVE_FROZEN_POOL_QUALIFICATION_PLAN_JSON=\nNATIVE_FROZEN_POOL_QUALIFICATION_PLAN_SHA256=\nNATIVE_FROZEN_POOL_CPU_REVIEW=false\n# END GX1 FROZEN POOL QUALIFICATION 20261201 001 STATE\n'), ('# BEGIN GX1 STRUCTURED CALIBRATION 20261201 001 ROUTE\n', '# BEGIN GX1 FROZEN POOL QUALIFICATION 20261201 001 ROUTE\nmatches_bound_native_frozen_pool_qualification() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_frozen_pool_qualification_v1 \\\n    && "$4" == --pool-qualification-plan-json && "$6" == --pool-qualification-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  case "$5" in\n    "$REPO_ROOT/configs/research/NATIVE_TA_F64_PROFILE_REVIEW_20261201_001.json"|"$REPO_ROOT/configs/research/NATIVE_TA_TWO_NN_PARITY_20261201_002.json") ;;\n    *) return 1 ;;\n  esac\n  [[ -f "$5" && ! -L "$5" && "$(readlink -f "$5")" == "$5" \\\n    && "$(/usr/bin/sha256sum "$5" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_frozen_pool_qualification() {\n  matches_bound_native_frozen_pool_qualification "$@" || { echo \'FATAL: exact frozen-pool qualification CLI/plan required\' >&2; exit 75; }\n  [[ "$SWAP" == 512M && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: frozen-pool qualification forbids alternate capacity/power scopes\' >&2; exit 75;\n  }\n  local name\n  case "$5" in\n    */NATIVE_TA_F64_PROFILE_REVIEW_20261201_001.json)\n      [[ "$JOB_CLASS" == producer && "$MEM" == 4G ]] || { echo \'FATAL: frozen-pool CPU review requires producer4G\' >&2; exit 75; }\n      name=NATIVE_TA_F64_PROFILE_REVIEW_20261201_001\n      NATIVE_FROZEN_POOL_QUALIFICATION_KIND=cpu_review\n      NATIVE_FROZEN_POOL_CPU_REVIEW=true\n      TRAINER_DEVICE=cpu\n      TRAINER_MAX_WALL_SECONDS=300\n      TRAINER_MODEL_MAX_WALL_SECONDS=270 ;;\n    *)\n      [[ "$JOB_CLASS" == trainer && "$MEM" == 20G ]] || { echo \'FATAL: frozen-pool native parity requires trainer20G\' >&2; exit 75; }\n      name=NATIVE_TA_TWO_NN_PARITY_20261201_002\n      NATIVE_FROZEN_POOL_QUALIFICATION_KIND=native_parity\n      TRAINER_DEVICE=cuda\n      TRAINER_MAX_WALL_SECONDS=900\n      TRAINER_MODEL_MAX_WALL_SECONDS=870 ;;\n  esac\n  local output="/home/andre2/GX1_RUNS/$name"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" && ! -L "${output%/*}" \\\n    && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || { echo \'FATAL: frozen-pool qualification requires fresh ROOT\' >&2; exit 75; }\n  NATIVE_FROZEN_POOL_QUALIFICATION=true\n  NATIVE_FROZEN_POOL_QUALIFICATION_PLAN_JSON="$5"\n  NATIVE_FROZEN_POOL_QUALIFICATION_PLAN_SHA256="$7"\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 FROZEN POOL QUALIFICATION 20261201 001 ROUTE\n\n'), ('# BEGIN GX1 STRUCTURED CALIBRATION 20261201 001 DISPATCH\n', '# BEGIN GX1 FROZEN POOL QUALIFICATION 20261201 001 DISPATCH\n  local frozen_pool_qualification_arg\n  for frozen_pool_qualification_arg in "$@"; do\n    case "$frozen_pool_qualification_arg" in\n      --pool-qualification-plan-json|--pool-qualification-plan-json=*|--pool-qualification-plan-sha256|--pool-qualification-plan-sha256=*) configure_native_frozen_pool_qualification "$@"; return ;;\n    esac\n  done\n# END GX1 FROZEN POOL QUALIFICATION 20261201 001 DISPATCH\n'), ('  --setenv=GX1_NATIVE_TA_STRUCTURED_CALIBRATION="$NATIVE_TA_STRUCTURED_CALIBRATION" \\\n', '  --setenv=GX1_NATIVE_FROZEN_POOL_QUALIFICATION="$NATIVE_FROZEN_POOL_QUALIFICATION" \\\n  --setenv=GX1_NATIVE_FROZEN_POOL_QUALIFICATION_KIND="$NATIVE_FROZEN_POOL_QUALIFICATION_KIND" \\\n  --setenv=GX1_NATIVE_FROZEN_POOL_QUALIFICATION_PLAN_JSON="$NATIVE_FROZEN_POOL_QUALIFICATION_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_FROZEN_POOL_QUALIFICATION_PLAN_SHA256="$NATIVE_FROZEN_POOL_QUALIFICATION_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_FROZEN_POOL_CPU_REVIEW="$NATIVE_FROZEN_POOL_CPU_REVIEW" \\\n'))
_FROZEN_POOL_QUALIFICATION_SHELL_CONDITIONS = (('"$JOB_CLASS" == trainer || "$CUDA_PRODUCER_GUARD" == true || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true', '"$JOB_CLASS" == trainer || "$CUDA_PRODUCER_GUARD" == true || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$NATIVE_FROZEN_POOL_CPU_REVIEW" == true', 6), ('"$GX1_CAPPED_CLASS" == trainer || "$GX1_CUDA_PRODUCER_GUARD" == true || "$GX1_NATIVE_TA_STRUCTURED_CALIBRATION" == true', '"$GX1_CAPPED_CLASS" == trainer || "$GX1_CUDA_PRODUCER_GUARD" == true || "$GX1_NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$GX1_NATIVE_FROZEN_POOL_CPU_REVIEW" == true', 1), ('&& ( "$TRAINER_DEVICE" == cuda || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true ) ]]; then', '&& ( "$TRAINER_DEVICE" == cuda || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$NATIVE_FROZEN_POOL_CPU_REVIEW" == true ) ]]; then', 1))
_FROZEN_POOL_QUALIFICATION_WRAPPER_CHANGES = (('if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true ]]; then', 'if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true ]]; then', 3), ('&& ! ( "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true && "$GX1_TRAINER_DEVICE" == cpu && "$GX1_TRAINER_EXECUTION_MODE" == canonical )', '&& ! ( ( "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true ) && "$GX1_TRAINER_DEVICE" == cpu && "$GX1_TRAINER_EXECUTION_MODE" == canonical )', 1))


def native_frozen_pool_qualification_source_bridge(expected_before):
    import hashlib
    need=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    capture=_native_v3_development_read(_FROZEN_POOL_QUALIFICATION_BEFORE['path'],_FROZEN_POOL_QUALIFICATION_BEFORE['sha256'])
    before=capture['before_source'];need(type(expected_before)is dict and set(expected_before)==set(before),'POOL_QUAL_EXACT_BEFORE_INVENTORY')
    old={};current={};owners={}
    for name,binding in before.items():
        path=Path(binding['path']);value=expected_before[name];digest=value.get('sha256')if type(value)is dict else value
        need(not path.is_symlink()and path.resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==binding['sha256']==digest,'POOL_QUAL_AUTHENTIC_BEFORE')
        old[name]=path.read_text();current[name]=(repo/name).read_text()
        owners[name]={'before_sha256':digest,'after_sha256':hashlib.sha256(current[name].encode()).hexdigest()}
    restored=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py'
    begin='\n# BEGIN GX1 FROZEN POOL QUALIFICATION GUARDS 20261201 001\n';end='# END GX1 FROZEN POOL QUALIFICATION GUARDS 20261201 001\n'
    raw=restored[name];need(raw.count(begin)==1 and raw.endswith(end),'POOL_QUAL_EXACT_GUARD_APPEND');restored[name]=raw[:raw.index(begin)]
    name='scripts/gx1_capped_run.sh';raw=restored[name]
    for anchor,fragment in _FROZEN_POOL_QUALIFICATION_SHELL_INSERTIONS:
        need(raw.count(fragment)==1 and raw.count(fragment+anchor)==1,'POOL_QUAL_EXACT_SHELL_INSERTION');raw=raw.replace(fragment+anchor,anchor,1)
    for before_value,after_value,count in _FROZEN_POOL_QUALIFICATION_SHELL_CONDITIONS:
        need(raw.count(after_value)==count,'POOL_QUAL_EXACT_CPU_DISPATCH');raw=raw.replace(after_value,before_value)
    restored[name]=raw;name='scripts/gx1_guarded_trainer_exec.sh';raw=restored[name]
    for before_value,after_value,count in _FROZEN_POOL_QUALIFICATION_WRAPPER_CHANGES:
        need(raw.count(after_value)==count,'POOL_QUAL_EXACT_CPU_MONITOR');raw=raw.replace(after_value,before_value)
    restored[name]=raw;need(restored==old,'POOL_QUAL_THREE_PREDECESSOR_OWNERS_BYTE_EXACT')
    return {'before_capture':_FROZEN_POOL_QUALIFICATION_BEFORE,'owners':owners,'old_routes_preserved':True,
        'shell_insertions':4,'shell_dispatch_condition_counts':[x[2]for x in _FROZEN_POOL_QUALIFICATION_SHELL_CONDITIONS],
        'wrapper_monitor_conditions':3,'wrapper_producer_exception':1,'CPU_monitor_authority_is_new_owner_only':True}


def _native_frozen_pool_qualification_execution(kind):
    _native_v3_development_require(kind in _FROZEN_POOL_QUALIFICATION_NAMES,'POOL_QUAL_KNOWN_KIND')
    if kind=='cpu_review':return _native_ta_structured_calibration_execution()
    return {**_native_v3_development_execution('warm'),'outer_seconds':900,'internal_seconds':870}


def _native_frozen_pool_qualification_environment(kind,plan_sha256,bound):
    need=_native_v3_development_require;prefix=_FROZEN_POOL_QUALIFICATION_PREFIX;cpu=kind=='cpu_review'
    expected={prefix:'true',prefix+'_KIND':kind,prefix+'_PLAN_JSON':bound['plan']['path'],prefix+'_PLAN_SHA256':plan_sha256,
        _FROZEN_POOL_QUALIFICATION_CPU_FLAG:str(cpu).lower(),'GX1_CAPPED_CLASS':'producer'if cpu else'trainer',
        'GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cpu'if cpu else'cuda','GX1_TRAINER_EXECUTION_MODE':'canonical',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    fields={'MAX_WALL_SECONDS':300 if cpu else 900,'MODEL_MAX_WALL_SECONDS':270 if cpu else 870,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,
        'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    need(all(not k.startswith(prefix)or k in expected for k in os.environ),'POOL_QUAL_UNKNOWN_ENV')
    need(all(v in('','false')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)and k!=_FROZEN_POOL_QUALIFICATION_CPU_FLAG),'POOL_QUAL_MIXED_NATIVE_ENV')
    if cpu:
        expected.update({'GX1_CAPPED_MEMORY_BYTES':str(4*1024**3),'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'64'})
        expected.update({k:'1'for k in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','ARROW_NUM_THREADS','POLARS_MAX_THREADS')})
    need(all(os.environ.get(k)==v for k,v in expected.items()),'POOL_QUAL_EXACT_RESOURCE_ENV')
    if not cpu:return require_guarded_cuda_trainer_execution()
    need(os.sched_getaffinity(0)==set(range(8)),'POOL_QUAL_EXACT_CPU_AFFINITY')
    proof=_require_capped_cgroup_limits(environ=os.environ,read_text=None,max_memory_bytes=4*1024**3,max_pids=64,error_prefix='GX1_FROZEN_POOL_CPU')
    need(proof['memory_max']==proof['memory_high']==4*1024**3 and proof['swap']==512*1024**2 and proof['pids']==64,'POOL_QUAL_EXACT_CPU_KERNEL')
    return {**proof,'lock':require_capped_lock_ancestry(),'cpu_affinity':list(range(8)),'numerical_threads':1,'existing_signed_host_monitor':True}


def require_native_frozen_pool_qualification_execution(*,plan_sha256):
    from gx1.audit import native_frozen_pool_qualification_v1 as owner
    need=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];preflight=sys.argv[-1:]==['--preflight']
    need(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'POOL_QUAL_TYPED_SHA')
    need(len(sys.argv)==(6 if preflight else 5),'POOL_QUAL_EXACT_CLI')
    path=sys.argv[2];args=['--pool-qualification-plan-json',path,'--pool-qualification-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    candidates={str(repo/'configs/research'/(name+'.json')):kind for kind,name in _FROZEN_POOL_QUALIFICATION_NAMES.items()}
    need(path in candidates and Path.cwd()==repo and Path(sys.executable).absolute()==repo/'.venv/bin/python'
        and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_frozen_pool_qualification_v1.py'and sys.argv[1:]==args,'POOL_QUAL_EXACT_CLI')
    kind=candidates[path];name=_FROZEN_POOL_QUALIFICATION_NAMES[kind]
    bound=owner.inspect(plan_path=path,plan_sha256=plan_sha256,admitted=not preflight);plan=bound['plan_value']
    need(bound['plan']=={'path':path,'sha256':plan_sha256}and bound['preflight']is preflight and bound['role']=='evaluation'
        and bound['output_root']==str(Path('/home/andre2/GX1_RUNS')/name),'POOL_QUAL_EXACT_METADATA_BINDING')
    need(plan['kind']==kind and plan['run_id']==name and plan['role']=='evaluation'and plan['output_root']==bound['output_root']
        and plan['source_design']==owner.DESIGN and plan['execution']==owner.execution(kind)==_native_frozen_pool_qualification_execution(kind),'POOL_QUAL_EXACT_PLAN')
    limits=owner.limits(kind);need(type(limits)is dict and type(plan['limits'])is dict and plan['limits']==limits and all(type(v)is int and v>=0 for v in list(limits.values())+list(plan['limits'].values())),'POOL_QUAL_EXACT_COUNTS')
    for k in('optimizer_steps','backward_calls','checkpoint_writes','calibration_fits','normalization_fits','prior_fits','TEST_rows','GC_rows','M1_rows'):
        need(k in limits and limits[k]==0,'POOL_QUAL_ZERO_FIT_TEST')
    proof=_native_frozen_pool_qualification_environment(kind,plan_sha256,bound);power=None
    if kind=='native_parity':
        design=_native_v3_development_read(owner.DESIGN['path'],owner.DESIGN['sha256'])
        need(design['GPU_power_target_W']==200 and type(design['GPU_power_target_W'])is int,'POOL_QUAL_EXACT_200W_DESIGN')
        power=_native_ta_accuracy_bias_evaluation_power_proof(bound)
    return {**proof,'plan':bound['plan'],'output_root':bound['output_root'],'role':'evaluation','kind':kind,'preflight':preflight,
        'power_proof':power,'evaluation_authority_granted':not preflight,'training_authority_granted':False,
        'calibration_fit_authority_granted':False,'optimizer_authority_granted':False,'main_fit_authority_granted':False}
# END GX1 FROZEN POOL QUALIFICATION GUARDS 20261201 001

# BEGIN GX1 NATIVE TA OOF CAMPAIGN GUARDS 20261201 001
_NATIVE_TA_OOF_DESIGN={'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/SOURCE_DESIGN.json', 'sha256': '1a4391df60196de5230d3ef9beccf2eeaf8ff8aec821a2bd58cb42baec0d749a'}
_NATIVE_TA_OOF_PREFIXES={'c1': 'NATIVE_TA_OOF_F1_C_PASS1', 'c2': 'NATIVE_TA_OOF_F1_C_PASS2', 'cold': 'NATIVE_TA_OOF_F1_COLD', 'data': 'NATIVE_TA_OOF_PREFIX_DATA', 'initial': 'NATIVE_TA_OOF_F1_INITIAL', 'o1': 'NATIVE_TA_OOF_F1_O_PASS1', 'o2': 'NATIVE_TA_OOF_F1_O_PASS2', 'warm': 'NATIVE_TA_OOF_F1_WARM'}
_NATIVE_TA_OOF_F2_DESIGN={'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/F2_SOURCE_DESIGN.json', 'sha256': 'b75709e9f5c81c55720fcf6c002744399867b39b66231d6d92cc8b1ee0f11ce9'}
_NATIVE_TA_OOF_F2_PREFIXES={k:v.replace('_F1_','_F2_')for k,v in _NATIVE_TA_OOF_PREFIXES.items()if k!='data'}
_NATIVE_TA_OOF_GEN4_DESIGN={'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/GEN4_SOURCE_DESIGN.json', 'sha256': '64067a2b505557c361da2c4b11a379a51b2b3760689d680634a9f82f9c0b732d'}
_NATIVE_TA_OOF_GEN4_PREFIXES={fold:{**{k:v.replace('_F1_','_'+fold+'_')for k,v in _NATIVE_TA_OOF_PREFIXES.items()if k!='data'},
    'readout':'NATIVE_TA_OOF_'+fold+'_READOUT'}for fold in('F3','F4')}
_NATIVE_TA_OOF_GEN4_PREFIXES[None]={'meta':'NATIVE_TA_OOF_META_FIT'}
_NATIVE_TA_OOF_ENV_PREFIX='GX1_NATIVE_TA_OOF_CAMPAIGN'
_NATIVE_TA_OOF_CPU_FLAG='GX1_NATIVE_OOF_CPU_DATA'
_NATIVE_TA_OOF_SHELL_INSERTIONS=(('# BEGIN GX1 FROZEN POOL QUALIFICATION 20261201 001 STATE\n', '# BEGIN GX1 NATIVE TA OOF CAMPAIGN 20261201 001 STATE\nNATIVE_TA_OOF_CAMPAIGN=false\nNATIVE_TA_OOF_CAMPAIGN_KIND=\nNATIVE_TA_OOF_CAMPAIGN_PLAN_JSON=\nNATIVE_TA_OOF_CAMPAIGN_PLAN_SHA256=\nNATIVE_OOF_CPU_DATA=false\n# END GX1 NATIVE TA OOF CAMPAIGN 20261201 001 STATE\n'), ('# BEGIN GX1 FROZEN POOL QUALIFICATION 20261201 001 ROUTE\n', '# BEGIN GX1 NATIVE TA OOF CAMPAIGN 20261201 001 ROUTE\nnative_ta_oof_kind_for_name() {\n  [[ "$1" != *_000 ]] || return 1\n  case "$1" in\n    NATIVE_TA_OOF_F1_C_PASS1_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' c1 ;;\n    NATIVE_TA_OOF_F1_C_PASS2_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' c2 ;;\n    NATIVE_TA_OOF_F1_COLD_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' cold ;;\n    NATIVE_TA_OOF_PREFIX_DATA_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' data ;;\n    NATIVE_TA_OOF_F1_INITIAL_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' initial ;;\n    NATIVE_TA_OOF_F1_O_PASS1_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' o1 ;;\n    NATIVE_TA_OOF_F1_O_PASS2_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' o2 ;;\n    NATIVE_TA_OOF_F1_WARM_20261201_[0-9][0-9][0-9]) printf \'%s\\n\' warm ;;\n    *) return 1 ;;\n  esac\n}\nmatches_bound_native_ta_oof_campaign() {\n  if [[ $# -eq 8 ]]; then\n    [[ "$8" == --preflight ]] || return 1\n    set -- "${@:1:7}"\n  fi\n  [[ $# -eq 7 && "$(pwd -P)" == "$REPO_ROOT" \\\n    && "$1" == "$CANONICAL_TRAINER_PYTHON" && "$2" == -m \\\n    && "$3" == gx1.audit.native_future_state_oof_campaign_v1 \\\n    && "$4" == --oof-plan-json && "$6" == --oof-plan-sha256 \\\n    && "$7" =~ ^[0-9a-f]{64}$ ]] || return 1\n  local name="${5##*/}"\n  name="${name%.json}"\n  [[ "$5" == "$REPO_ROOT/configs/research/$name.json" ]] || return 1\n  native_ta_oof_kind_for_name "$name" >/dev/null || return 1\n  [[ -f "$5" && ! -L "$5" && "$(readlink -f "$5")" == "$5" \\\n    && "$(/usr/bin/sha256sum "$5" | /usr/bin/awk \'{print $1}\')" == "$7" ]]\n}\nconfigure_native_ta_oof_campaign() {\n  matches_bound_native_ta_oof_campaign "$@" || { echo \'FATAL: exact OOF campaign CLI/plan required\' >&2; exit 75; }\n  [[ "$MEM" == 20G && "$SWAP" == 512M && "$ATTENDED_SMOKE" == false && "$CUDA_PRODUCER_GUARD" == false \\\n    && -z "$POWER_BENCHMARK_SCOPE_JSON" && -z "$POWER_BENCHMARK_SCOPE_SHA256" ]] || {\n    echo \'FATAL: OOF campaign requires exact20G/512M without alternate modes\' >&2; exit 75;\n  }\n  local name="${5##*/}"\n  name="${name%.json}"\n  NATIVE_TA_OOF_CAMPAIGN_KIND="$(native_ta_oof_kind_for_name "$name")" || exit 75\n  if [[ "$NATIVE_TA_OOF_CAMPAIGN_KIND" == data ]]; then\n    [[ "$JOB_CLASS" == producer ]] || { echo \'FATAL: OOF data requires producer\' >&2; exit 75; }\n    NATIVE_OOF_CPU_DATA=true\n    TASKS_MAX=128\n    TRAINER_DEVICE=cpu\n  else\n    [[ "$JOB_CLASS" == trainer ]] || { echo \'FATAL: OOF numerical qualification/fit requires trainer\' >&2; exit 75; }\n    TRAINER_DEVICE=cuda\n  fi\n  case "$NATIVE_TA_OOF_CAMPAIGN_KIND" in\n    data|initial) TRAINER_MAX_WALL_SECONDS=1800; TRAINER_MODEL_MAX_WALL_SECONDS=1740 ;;\n    warm|cold) TRAINER_MAX_WALL_SECONDS=900; TRAINER_MODEL_MAX_WALL_SECONDS=870 ;;\n    c1|o1) TRAINER_MAX_WALL_SECONDS=2400; TRAINER_MODEL_MAX_WALL_SECONDS=2340 ;;\n    c2|o2) TRAINER_MAX_WALL_SECONDS=2700; TRAINER_MODEL_MAX_WALL_SECONDS=2640 ;;\n    *) exit 75 ;;\n  esac\n  local output="/home/andre2/GX1_RUNS/$name"\n  [[ ! -e "$output" && ! -L "$output" && -d "${output%/*}" && ! -L "${output%/*}" \\\n    && "$(readlink -f "${output%/*}")" == "${output%/*}" ]] || { echo \'FATAL: OOF campaign requires fresh ROOT\' >&2; exit 75; }\n  NATIVE_TA_OOF_CAMPAIGN=true\n  NATIVE_TA_OOF_CAMPAIGN_PLAN_JSON="$5"\n  NATIVE_TA_OOF_CAMPAIGN_PLAN_SHA256="$7"\n  TRAINER_EXECUTION_MODE=canonical\n  TRAINER_OUT_BUNDLE_DIR="$output"\n  TRAINER_GPU_INDEX=0\n  TRAINER_GPU_MAX_POWER_LIMIT_W=250\n  TRAINER_GPU_MAX_POWER_DRAW_W=250\n  TRAINER_GPU_MAX_CORE_TEMP_C=75\n  TRAINER_GPU_MAX_MEMORY_TEMP_C=80\n  TRAINER_GPU_MAX_MEMORY_USED_MIB=12288\n  TRAINER_GPU_MONITOR_INTERVAL_SECONDS=1\n  TRAINER_CPU_MAX_TEMP_C=80\n  TRAINER_CPU_MAX_PACKAGE_POWER_W=125\n  TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592\n  TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592\n}\n# END GX1 NATIVE TA OOF CAMPAIGN 20261201 001 ROUTE\n\n'), ('# BEGIN GX1 FROZEN POOL QUALIFICATION 20261201 001 DISPATCH\n', '# BEGIN GX1 NATIVE TA OOF CAMPAIGN 20261201 001 DISPATCH\n  local oof_campaign_arg\n  for oof_campaign_arg in "$@"; do\n    case "$oof_campaign_arg" in\n      --oof-plan-json|--oof-plan-json=*|--oof-plan-sha256|--oof-plan-sha256=*) configure_native_ta_oof_campaign "$@"; return ;;\n    esac\n  done\n# END GX1 NATIVE TA OOF CAMPAIGN 20261201 001 DISPATCH\n'), ('  --setenv=GX1_NATIVE_FROZEN_POOL_QUALIFICATION="$NATIVE_FROZEN_POOL_QUALIFICATION" \\\n', '  --setenv=GX1_NATIVE_TA_OOF_CAMPAIGN="$NATIVE_TA_OOF_CAMPAIGN" \\\n  --setenv=GX1_NATIVE_TA_OOF_CAMPAIGN_KIND="$NATIVE_TA_OOF_CAMPAIGN_KIND" \\\n  --setenv=GX1_NATIVE_TA_OOF_CAMPAIGN_PLAN_JSON="$NATIVE_TA_OOF_CAMPAIGN_PLAN_JSON" \\\n  --setenv=GX1_NATIVE_TA_OOF_CAMPAIGN_PLAN_SHA256="$NATIVE_TA_OOF_CAMPAIGN_PLAN_SHA256" \\\n  --setenv=GX1_NATIVE_OOF_CPU_DATA="$NATIVE_OOF_CPU_DATA" \\\n'))
_NATIVE_TA_OOF_SHELL_CONDITIONS=(('"$JOB_CLASS" == trainer || "$CUDA_PRODUCER_GUARD" == true || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$NATIVE_FROZEN_POOL_CPU_REVIEW" == true', '"$JOB_CLASS" == trainer || "$CUDA_PRODUCER_GUARD" == true || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$NATIVE_FROZEN_POOL_CPU_REVIEW" == true || "$NATIVE_OOF_CPU_DATA" == true', 6), ('"$GX1_CAPPED_CLASS" == trainer || "$GX1_CUDA_PRODUCER_GUARD" == true || "$GX1_NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$GX1_NATIVE_FROZEN_POOL_CPU_REVIEW" == true', '"$GX1_CAPPED_CLASS" == trainer || "$GX1_CUDA_PRODUCER_GUARD" == true || "$GX1_NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$GX1_NATIVE_FROZEN_POOL_CPU_REVIEW" == true || "$GX1_NATIVE_OOF_CPU_DATA" == true', 1), ('&& ( "$TRAINER_DEVICE" == cuda || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$NATIVE_FROZEN_POOL_CPU_REVIEW" == true ) ]]; then', '&& ( "$TRAINER_DEVICE" == cuda || "$NATIVE_TA_STRUCTURED_CALIBRATION" == true || "$NATIVE_FROZEN_POOL_CPU_REVIEW" == true || "$NATIVE_OOF_CPU_DATA" == true ) ]]; then', 1))
_NATIVE_TA_OOF_WRAPPER_CHANGES=(('if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true ]]; then', 'if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true || "${GX1_NATIVE_OOF_CPU_DATA:-false}" == true ]]; then', 3), ('&& ! ( ( "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true ) && "$GX1_TRAINER_DEVICE" == cpu && "$GX1_TRAINER_EXECUTION_MODE" == canonical )', '&& ! ( ( "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true || "${GX1_NATIVE_OOF_CPU_DATA:-false}" == true ) && "$GX1_TRAINER_DEVICE" == cpu && "$GX1_TRAINER_EXECUTION_MODE" == canonical )', 1))


def _native_ta_oof_prefixes(fold_id):
    need=_native_v3_development_require
    need(fold_id is None or type(fold_id)is str and fold_id in('F1','F2','F3','F4'),'OOF_KNOWN_FOLD')
    return _NATIVE_TA_OOF_PREFIXES if fold_id=='F1'else _NATIVE_TA_OOF_F2_PREFIXES if fold_id=='F2'else _NATIVE_TA_OOF_GEN4_PREFIXES[fold_id]


def _native_ta_oof_execution(kind,fold_id='F1'):
    need=_native_v3_development_require
    need(type(kind)is str and kind in _native_ta_oof_prefixes(fold_id),'OOF_KNOWN_KIND')
    if kind in('meta','readout'):outer=1800
    else:
        outer={'F1':{'data':1800,'initial':1800,'warm':900,'cold':900,'c1':2400,'c2':2700,'o1':2400,'o2':2700},
            'F2':{'initial':3660,'warm':900,'cold':900,'c1':4860,'c2':5460,'o1':4860,'o2':5460},
            'F3':{'initial':5460,'warm':900,'cold':900,'c1':7260,'c2':8160,'o1':7260,'o2':8160},
            'F4':{'initial':7260,'warm':900,'cold':900,'c1':9660,'c2':10860,'o1':9660,'o2':10860}}[fold_id][kind]
    inner=outer-(30 if kind in('warm','cold')else 60)
    value={**_native_v3_development_execution('warm'),'outer_seconds':outer,'internal_seconds':inner}
    if kind in('data','meta','readout'):
        value.update({'class':'producer','device':'cpu','numerical_threads':1,'cpu_affinity':list(range(8)),'tasks_max':128})
    return value


def native_ta_oof_campaign_source_bridge(expected_before):
    """Reverse only this route to the exact three captured predecessor files."""
    import hashlib
    need=_native_v3_development_require;repo=Path(__file__).resolve().parents[2]
    design=_native_v3_development_read(_NATIVE_TA_OOF_DESIGN['path'],_NATIVE_TA_OOF_DESIGN['sha256'])
    scope=_native_v3_development_read(design['source_scope']['path'],design['source_scope']['sha256'])
    names={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh'}
    need(type(expected_before)is dict and set(expected_before)==names,'OOF_BRIDGE_EXACT_OWNERS')
    old={};current={};owners={}
    for name in names:
        binding=scope['before_source'][name];p=Path(binding['path']);value=expected_before[name];digest=value.get('sha256')if type(value)is dict else value
        need(p.resolve()==p and not p.is_symlink()and p.is_file()and hashlib.sha256(p.read_bytes()).hexdigest()==binding['sha256']==digest,'OOF_BRIDGE_AUTHENTIC_BEFORE')
        old[name]=p.read_text();current[name]=(repo/name).read_text();owners[name]={'before_sha256':digest,'after_sha256':hashlib.sha256(current[name].encode()).hexdigest()}
    restored=dict(current);name='gx1/contracts/gx1_capped_execution_v1.py'
    begin='\n# BEGIN GX1 NATIVE TA OOF CAMPAIGN GUARDS 20261201 001\n';end='# END GX1 NATIVE TA OOF CAMPAIGN GUARDS 20261201 001\n'
    raw=restored[name];need(raw.count(begin)==1 and raw.endswith(end),'OOF_BRIDGE_EXACT_GUARD_APPEND');restored[name]=raw[:raw.index(begin)]
    name='scripts/gx1_capped_run.sh';raw=restored[name]
    for anchor,fragment in _NATIVE_TA_OOF_SHELL_INSERTIONS:
        need(raw.count(fragment)==1 and raw.count(fragment+anchor)==1,'OOF_BRIDGE_EXACT_SHELL_INSERTION');raw=raw.replace(fragment+anchor,anchor,1)
    for before,after,count in _NATIVE_TA_OOF_SHELL_CONDITIONS:
        need(raw.count(after)==count,'OOF_BRIDGE_EXACT_CPU_DISPATCH');raw=raw.replace(after,before)
    restored[name]=raw;name='scripts/gx1_guarded_trainer_exec.sh';raw=restored[name]
    for before,after,count in _NATIVE_TA_OOF_WRAPPER_CHANGES:
        need(raw.count(after)==count,'OOF_BRIDGE_EXACT_CPU_MONITOR');raw=raw.replace(after,before)
    restored[name]=raw;need(restored==old,'OOF_BRIDGE_OLD_THREE_FILES_BYTE_EXACT')
    return {'source_design':_NATIVE_TA_OOF_DESIGN,'source_scope':design['source_scope'],'owners':owners,'old_routes_preserved':True,'separate_CPU_data_flag':True}


def _native_ta_oof_environment(kind,plan_sha256,bound,fold_id='F1'):
    need=_native_v3_development_require;prefix=_NATIVE_TA_OOF_ENV_PREFIX;cpu=kind in('data','meta','readout');execution=_native_ta_oof_execution(kind,fold_id)
    expected={prefix:'true',prefix+'_KIND':kind,prefix+'_PLAN_JSON':bound['plan']['path'],prefix+'_PLAN_SHA256':plan_sha256,
        _NATIVE_TA_OOF_CPU_FLAG:str(cpu).lower(),'GX1_CAPPED_CLASS':'producer'if cpu else'trainer','GX1_CUDA_PRODUCER_GUARD':'false',
        'GX1_TRAINER_DEVICE':'cpu'if cpu else'cuda','GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':'',
        'GX1_CAPPED_MEMORY_BYTES':str(20*1024**3),'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'128'}
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,
        'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for key in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):expected[key]='1'if cpu else'8'
    expected.update({'ARROW_NUM_THREADS':'1','POLARS_MAX_THREADS':'1'})
    need(all(not k.startswith(prefix)or k in expected for k in os.environ),'OOF_UNKNOWN_ENV')
    need(all(v in('','false')for k,v in os.environ.items()if k.startswith('GX1_NATIVE_')and not k.startswith(prefix)and k!=_NATIVE_TA_OOF_CPU_FLAG),'OOF_MIXED_NATIVE_ENV')
    need(all(os.environ.get(k)==v for k,v in expected.items()),'OOF_EXACT_RESOURCE_ENV')
    if not cpu:return require_guarded_cuda_trainer_execution()
    need(os.sched_getaffinity(0)==set(range(8)),'OOF_EXACT_CPU_AFFINITY')
    proof=_require_capped_cgroup_limits(environ=os.environ,read_text=None,max_memory_bytes=20*1024**3,max_pids=128,error_prefix='GX1_OOF_CPU_DATA')
    need(proof['memory_max']==proof['memory_high']==20*1024**3 and proof['swap']==512*1024**2 and proof['pids']==128,'OOF_EXACT_CPU_KERNEL')
    return {**proof,'lock':require_capped_lock_ancestry(),'cpu_affinity':list(range(8)),'numerical_threads':1,'existing_signed_host_monitor':True}


def require_native_ta_oof_campaign_execution(*,plan_sha256):
    from gx1.audit import native_future_state_oof_campaign_v1 as owner
    need=_native_v3_development_require;repo=Path(__file__).resolve().parents[2];preflight=sys.argv[-1:]==['--preflight']
    need(type(plan_sha256)is str and re.fullmatch('[0-9a-f]{64}',plan_sha256)is not None,'OOF_TYPED_SHA')
    need(len(sys.argv)==(6 if preflight else 5),'OOF_EXACT_CLI')
    path=sys.argv[2];args=['--oof-plan-json',path,'--oof-plan-sha256',plan_sha256]+(['--preflight']if preflight else[])
    p=Path(path);name=p.stem
    candidates=[(fold,kind)for fold in('F1','F2','F3','F4',None)
        for kind,prefix in _native_ta_oof_prefixes(fold).items()
        if re.fullmatch(re.escape(prefix)+(r'_20261201_001'if kind=='meta'else r'_20261201_(?!000)[0-9]{3}'),name)]
    need(len(candidates)==1 and p==repo/'configs/research'/(name+'.json')and Path.cwd()==repo
        and Path(sys.executable).absolute()==repo/'.venv/bin/python'
        and Path(sys.argv[0]).resolve()==repo/'gx1/audit/native_future_state_oof_campaign_v1.py'and sys.argv[1:]==args,'OOF_EXACT_CLI')
    fold_id,kind=candidates[0];bound=owner.inspect(plan_path=path,plan_sha256=plan_sha256,admitted=not preflight);plan=bound['plan_value']
    design_binding=_NATIVE_TA_OOF_DESIGN if fold_id=='F1'else _NATIVE_TA_OOF_F2_DESIGN if fold_id=='F2'else _NATIVE_TA_OOF_GEN4_DESIGN
    prefixes=_native_ta_oof_prefixes(fold_id)
    declared_design=owner.DESIGN if fold_id=='F1'else owner.F2_DESIGN if fold_id=='F2'else owner.GEN4_DESIGN
    need(declared_design==design_binding and(fold_id=='F1'and plan.get('fold_id','F1')=='F1'
        or 'fold_id'in plan and plan['fold_id']==fold_id and owner.run_prefixes(fold_id)==prefixes),'OOF_EXACT_FOLD_DESIGN')
    need(bound['plan']=={'path':path,'sha256':plan_sha256}and bound['preflight']is preflight and bound['role']==owner.role(kind)
        and bound['output_root']==str(Path('/home/andre2/GX1_RUNS')/name),'OOF_EXACT_METADATA_BINDING')
    need(plan['source_design']==design_binding and plan['kind']==kind and plan['run_id']==name
        and plan['role']==owner.role(kind)and plan['output_root']==bound['output_root']
        and plan['execution']==(owner.execution(kind)if fold_id=='F1'else owner.execution(kind,fold_id))
        ==_native_ta_oof_execution(kind,fold_id),'OOF_EXACT_PLAN')
    if fold_id in('F3','F4'):
        seal=plan.get('meta_seal')
        need(type(seal)is dict and set(seal)=={'path','sha256'}and type(seal['path'])is str and Path(seal['path']).is_absolute()
            and type(seal['sha256'])is str and re.fullmatch('[0-9a-f]{64}',seal['sha256'])is not None
            and type(plan.get('inputs'))is dict and plan['inputs'].get('meta_seal')==seal,'OOF_EXACT_PREBOUND_META_SEAL')
    limits=owner.limits(plan)
    need(type(limits)is dict and type(plan['limits'])is dict and limits==plan['limits']
        and all(type(v)is int and v>=0 for v in list(limits.values())+list(plan['limits'].values())),'OOF_EXACT_OPERATION_COUNTS')
    for key in('TEST_rows','M1_rows','GC_rows'):
        need(key in limits and limits[key]==0,'OOF_ZERO_FORBIDDEN_WORK')
    need('calibration_fits'in limits and limits['calibration_fits']==int(kind=='meta'),'OOF_EXACT_CALIBRATION_FITS')
    for key in('normalization_fits','prior_fits'):
        need(key in limits and limits[key]==(4 if kind=='data'else 0),'OOF_EXACT_PREFIX_STATISTICS')
    cap=3 if kind=='warm'else 1 if kind=='cold'else {'F1':736,'F2':1474,'F3':2210,'F4':2952}[fold_id]if kind in('c1','c2','o1','o2')else 0
    need('optimizer_steps'in limits and limits['optimizer_steps']<=cap,'OOF_FINITE_OPTIMIZER_BOUND')
    if kind in('meta','readout'):
        need(limits.get('fitted_parameters')==(35 if kind=='meta'else 0),'OOF_EXACT_META_PARAMETER_COUNT')
        for key in('model_constructions','optimizer_constructions','model_forwards','backbone_forwards','readout_forwards',
                'scoring_forwards','backward_calls','checkpoint_loads','model_restores','feature_cache_payload_loads',
                'feature_packet_gathers','TRAIN_forward_rows','OOF_forward_rows'):
            need(key in limits and limits[key]==0,'OOF_CPU_NO_NN_OR_FEATURE_WORK')
    design=_native_v3_development_read(design_binding['path'],design_binding['sha256'])
    if fold_id in('F1','F2'):
        need(design['run_prefixes']==prefixes and(fold_id=='F1'or design['fold_id']==fold_id),'OOF_EXACT_DESIGN_PREFIXES')
    elif kind=='meta':
        need(design['meta_run_prefix']==prefixes[kind]and design['meta_run_id']==name
            and design['meta_outer_seconds']==1800,'OOF_EXACT_META_DESIGN')
    else:
        need(design['run_prefixes_by_fold'][fold_id]==prefixes
            and design['outer_seconds_by_fold'][fold_id][kind]==plan['execution']['outer_seconds'],'OOF_EXACT_LATER_FOLD_DESIGN')
    need(type(design['GPU_power_target_W'])is int and design['GPU_power_target_W']==200,'OOF_EXACT_DESIGN_AND_200W')
    proof=_native_ta_oof_environment(kind,plan_sha256,bound,fold_id)
    power=_native_ta_accuracy_bias_evaluation_power_proof(bound)
    training=kind not in('data','initial','meta','readout')and not preflight;science=kind in('c1','c2','o1','o2')and not preflight
    return {**proof,'plan':bound['plan'],'output_root':bound['output_root'],'role':bound['role'],'kind':kind,'fold_id':fold_id,'preflight':preflight,
        'power_proof':power,'training_authority_granted':training,'optimizer_authority_granted':training,
        'scientific_fit_authority_granted':science,'main_fit_authority_granted':False,
        'prefix_statistics_fit_authority_granted':kind=='data'and not preflight,'calibration_fit_authority_granted':kind=='meta'and not preflight,
        'evaluation_authority_granted':kind in('initial','meta','readout')and not preflight}
# END GX1 NATIVE TA OOF CAMPAIGN GUARDS 20261201 001
