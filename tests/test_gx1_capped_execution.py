from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

import gx1.contracts.gx1_capped_execution_v1 as capped_execution
from gx1.contracts.gx1_capped_execution_v1 import (
    canonical_heavy_job_lock_path,
    require_capped_cpu_audit_execution,
    require_capped_lock_ancestry,
    require_guarded_cuda_producer_execution,
)


def _guarded_fixture() -> tuple[dict[str, str], dict[str, str]]:
    memory = 10 * 1024**3
    swap = 512 * 1024**2
    env = {
        "GX1_CAPPED_CLASS": "producer",
        "GX1_CUDA_PRODUCER_GUARD": "true",
        "GX1_TRAINER_DEVICE": "cuda",
        "GX1_TRAINER_EXECUTION_MODE": "cuda_producer",
        "GX1_CAPPED_MEMORY_BYTES": str(memory),
        "GX1_CAPPED_SWAP_BYTES": str(swap),
        "GX1_CAPPED_TASKS_MAX": "64",
    }
    files = {
        "/proc/self/cgroup": "0::/gx1-cuda-test.scope\n",
        "/sys/fs/cgroup/gx1-cuda-test.scope/memory.max": str(memory),
        "/sys/fs/cgroup/gx1-cuda-test.scope/memory.high": str(memory),
        "/sys/fs/cgroup/gx1-cuda-test.scope/memory.swap.max": str(swap),
        "/sys/fs/cgroup/gx1-cuda-test.scope/pids.max": "64",
    }
    return env, files


def test_cuda_producer_requires_guarded_cgroup_not_environment_alone() -> None:
    env, files = _guarded_fixture()

    def read_text(path) -> str:
        return files[str(path)]

    proof = require_guarded_cuda_producer_execution(
        environ=env,
        read_text=read_text,
    )
    assert proof["class"] == "producer"
    assert proof["memory_max"] == proof["memory_high"] == 10 * 1024**3

    with pytest.raises(RuntimeError, match="GX1_CUDA_PRODUCER_CGROUP_ENV_ACTUAL_MISMATCH"):
        require_guarded_cuda_producer_execution(
            environ={**env, "GX1_CAPPED_MEMORY_BYTES": str(9 * 1024**3)},
            read_text=read_text,
        )


def test_cuda_producer_rejects_direct_or_wrong_class_before_cgroup_read() -> None:
    env, _files = _guarded_fixture()

    with pytest.raises(RuntimeError, match="GX1_CUDA_PRODUCER_GX1_CAPPED_CLASS_INVALID"):
        require_guarded_cuda_producer_execution(
            environ={**env, "GX1_CAPPED_CLASS": "audit"},
            read_text=lambda _path: pytest.fail("must not read cgroup"),
        )


def _cpu_audit_fixture() -> tuple[dict[str, str], dict[str, str]]:
    memory = 4 * 1024**3
    swap = 512 * 1024**2
    env = {
        "GX1_CAPPED_CLASS": "audit",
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
    files = {
        "/proc/self/cgroup": "0::/user.slice/gx1-audit-test.scope\n",
        "/sys/fs/cgroup/user.slice/gx1-audit-test.scope/memory.max": str(memory),
        "/sys/fs/cgroup/user.slice/gx1-audit-test.scope/memory.high": str(memory),
        "/sys/fs/cgroup/user.slice/gx1-audit-test.scope/memory.swap.max": str(swap),
        "/sys/fs/cgroup/user.slice/gx1-audit-test.scope/pids.max": "64",
        "/proc/self/status": "Name:\tpython\nCpus_allowed_list:\t0-7\n",
    }
    return env, files


def test_cpu_audit_requires_actual_cgroup_and_affinity_not_environment_alone() -> None:
    env, files = _cpu_audit_fixture()
    reads = []

    def read_text(path) -> str:
        reads.append(str(path))
        return files[str(path)]

    assert "GX1_CPU_AFFINITY" not in env
    proof = require_capped_cpu_audit_execution(environ=env, read_text=read_text)
    assert proof == {
        "class": "audit",
        "execution_mode": "cpu_audit",
        "cgroup_path": "/sys/fs/cgroup/user.slice/gx1-audit-test.scope",
        "memory_max": 4 * 1024**3,
        "memory_high": 4 * 1024**3,
        "swap": 512 * 1024**2,
        "pids": 64,
        "cpu_affinity": list(range(8)),
        "numerical_threads": 1,
    }
    assert reads == list(files)


@pytest.mark.parametrize("affinity, expected", [("0,2-3,7", [0, 2, 3, 7]), ("7", [7])])
def test_cpu_audit_accepts_stricter_bound_limits_and_sparse_affinity(affinity, expected) -> None:
    env, files = _cpu_audit_fixture()
    env.update({
        "GX1_CAPPED_MEMORY_BYTES": str(2 * 1024**3),
        "GX1_CAPPED_SWAP_BYTES": str(256 * 1024**2),
        "GX1_CAPPED_TASKS_MAX": "32",
    })
    for filename, value in (
        ("memory.max", env["GX1_CAPPED_MEMORY_BYTES"]),
        ("memory.high", env["GX1_CAPPED_MEMORY_BYTES"]),
        ("memory.swap.max", env["GX1_CAPPED_SWAP_BYTES"]),
        ("pids.max", env["GX1_CAPPED_TASKS_MAX"]),
    ):
        files[f"/sys/fs/cgroup/user.slice/gx1-audit-test.scope/{filename}"] = value
    files["/proc/self/status"] = f"Cpus_allowed_list:\t{affinity}\n"
    proof = require_capped_cpu_audit_execution(
        environ=env, read_text=lambda path: files[str(path)],
    )
    assert proof["memory_max"] == proof["memory_high"] == 2 * 1024**3
    assert proof["swap"] == 256 * 1024**2
    assert proof["pids"] == 32
    assert proof["cpu_affinity"] == expected


@pytest.mark.parametrize("name, value", [
    ("GX1_CAPPED_CLASS", None),
    ("GX1_CAPPED_CLASS", "producer"),
    ("GX1_CAPPED_CLASS", "trainer"),
    ("GX1_CUDA_PRODUCER_GUARD", None),
    ("GX1_CUDA_PRODUCER_GUARD", "true"),
    ("GX1_TRAINER_DEVICE", None),
    ("GX1_TRAINER_DEVICE", "cpu"),
    ("GX1_TRAINER_DEVICE", "cuda"),
    ("GX1_TRAINER_EXECUTION_MODE", None),
    ("GX1_TRAINER_EXECUTION_MODE", "cuda_producer"),
])
def test_cpu_audit_rejects_missing_or_wrong_runner_mode_before_read(name, value) -> None:
    env, _files = _cpu_audit_fixture()
    if value is None:
        env.pop(name)
    else:
        env[name] = value
    with pytest.raises(RuntimeError, match=rf"\[GX1_CPU_AUDIT_{name}_INVALID\]"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda _path: pytest.fail("must not read cgroup"),
        )


@pytest.mark.parametrize("name", [
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    "ARROW_NUM_THREADS", "POLARS_MAX_THREADS",
])
@pytest.mark.parametrize("value", [None, "", "0", "2", "01", " 1"])
def test_cpu_audit_requires_every_exact_single_thread_marker(name, value) -> None:
    env, _files = _cpu_audit_fixture()
    if value is None:
        env.pop(name)
    else:
        env[name] = value
    with pytest.raises(RuntimeError, match=rf"\[GX1_CPU_AUDIT_{name}_INVALID\]"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda _path: pytest.fail("must not read cgroup"),
        )


@pytest.mark.parametrize("name", [
    "GX1_CAPPED_MEMORY_BYTES", "GX1_CAPPED_SWAP_BYTES", "GX1_CAPPED_TASKS_MAX",
])
@pytest.mark.parametrize("value", [None, "", "max", "0", "-1", "1.0", "١"])
def test_cpu_audit_rejects_invalid_declared_limits_before_read(name, value) -> None:
    env, _files = _cpu_audit_fixture()
    if value is None:
        env.pop(name)
    else:
        env[name] = value
    with pytest.raises(RuntimeError, match=rf"\[GX1_CPU_AUDIT_ENV_PROOF_INVALID\] field={name}"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda _path: pytest.fail("must not read cgroup"),
        )


@pytest.mark.parametrize("name, value", [
    ("GX1_CAPPED_MEMORY_BYTES", 4 * 1024**3 + 1),
    ("GX1_CAPPED_SWAP_BYTES", 512 * 1024**2 + 1),
    ("GX1_CAPPED_TASKS_MAX", 65),
])
def test_cpu_audit_rejects_declared_limits_above_audit_ceiling(name, value) -> None:
    env, _files = _cpu_audit_fixture()
    env[name] = str(value)
    with pytest.raises(RuntimeError, match="GX1_CPU_AUDIT_ENV_LIMIT_EXCEEDED"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda _path: pytest.fail("must not read cgroup"),
        )


@pytest.mark.parametrize("path, error", [
    ("/proc/self/cgroup", "CGROUP_PATH_UNAVAILABLE"),
    ("/proc/self/status", "AFFINITY_UNAVAILABLE"),
    *[
        (f"/sys/fs/cgroup/user.slice/gx1-audit-test.scope/{filename}", "CGROUP_LIMIT_UNAVAILABLE")
        for filename in ("memory.max", "memory.high", "memory.swap.max", "pids.max")
    ],
])
def test_cpu_audit_missing_actual_proof_fails_closed(path, error) -> None:
    env, files = _cpu_audit_fixture()
    files.pop(path)
    with pytest.raises(RuntimeError, match=f"GX1_CPU_AUDIT_{error}"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda requested: files[str(requested)],
        )


@pytest.mark.parametrize("scope", [
    "", "0::/\n", "0::relative.scope\n", "0::/gx1.service\n",
    "1:memory:/gx1.scope\n", "0::/one.scope\n0::/two.scope\n",
    "0::/user.slice/../gx1.scope\n", "0:memory:/gx1.scope\n",
])
def test_cpu_audit_rejects_malformed_or_unscoped_cgroup(scope) -> None:
    env, files = _cpu_audit_fixture()
    files["/proc/self/cgroup"] = scope
    with pytest.raises(RuntimeError, match="GX1_CPU_AUDIT_CGROUP_PATH_INVALID"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda path: files[str(path)],
        )


@pytest.mark.parametrize("filename", ["memory.max", "memory.high", "memory.swap.max", "pids.max"])
@pytest.mark.parametrize("value", ["max", "", "0", "-1", "1.0", "١"])
def test_cpu_audit_rejects_unbounded_or_invalid_actual_limits(filename, value) -> None:
    env, files = _cpu_audit_fixture()
    files[f"/sys/fs/cgroup/user.slice/gx1-audit-test.scope/{filename}"] = value
    with pytest.raises(RuntimeError, match="GX1_CPU_AUDIT_CGROUP_LIMIT_INVALID"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda path: files[str(path)],
        )


@pytest.mark.parametrize("filename, value", [
    ("memory.max", 4 * 1024**3 + 1),
    ("memory.high", 4 * 1024**3 + 1),
    ("memory.swap.max", 512 * 1024**2 + 1),
    ("pids.max", 65),
])
def test_cpu_audit_rejects_actual_limits_above_audit_ceiling(filename, value) -> None:
    env, files = _cpu_audit_fixture()
    files[f"/sys/fs/cgroup/user.slice/gx1-audit-test.scope/{filename}"] = str(value)
    with pytest.raises(RuntimeError, match="GX1_CPU_AUDIT_CGROUP_ACTUAL_LIMIT_EXCEEDED"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda path: files[str(path)],
        )


@pytest.mark.parametrize("filename, value", [
    ("memory.max", 3 * 1024**3),
    ("memory.high", 3 * 1024**3),
    ("memory.swap.max", 256 * 1024**2),
    ("pids.max", 32),
])
def test_cpu_audit_requires_every_actual_limit_to_match_environment(filename, value) -> None:
    env, files = _cpu_audit_fixture()
    files[f"/sys/fs/cgroup/user.slice/gx1-audit-test.scope/{filename}"] = str(value)
    with pytest.raises(RuntimeError, match="GX1_CPU_AUDIT_CGROUP_ENV_ACTUAL_MISMATCH"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda path: files[str(path)],
        )


@pytest.mark.parametrize("status", [
    "Name:\tpython\n", "Cpus_allowed_list:\t\n",
    "Cpus_allowed_list:\t0-7\nCpus_allowed_list:\t0-7\n",
    *[
        f"Cpus_allowed_list:\t{affinity}\n"
        for affinity in (
            "0-8", "8", "0,8", "0-9999999999999999999999", "3-1", "0,0",
            "0-4,4-7", "4,0", "-1", "0-", "0--7", "0-1-2", "0,", "01",
            "٠", "0, 1", "all",
        )
    ],
])
def test_cpu_audit_rejects_invalid_or_unconfined_affinity_despite_env_marker(status) -> None:
    env, files = _cpu_audit_fixture()
    env["GX1_CPU_AFFINITY"] = "0-7"
    files["/proc/self/status"] = status
    with pytest.raises(RuntimeError, match="GX1_CPU_AUDIT_AFFINITY_INVALID"):
        require_capped_cpu_audit_execution(
            environ=env, read_text=lambda path: files[str(path)],
        )


def _lock_metadata(
    mode=stat.S_IFREG | 0o644, user_id=1000, inode=35, links=1, device=78,
) -> os.stat_result:
    return os.stat_result((mode, inode, device, links, user_id, user_id, 0, 0, 0, 0))


def _lock_process_stat(process_pid, parent_pid, start_ticks=None) -> bytes:
    fields = ["S", str(parent_pid), *(["0"] * 17), str(start_ticks or process_pid * 10)]
    return f"{process_pid} (name with ) nested (parens)) {' '.join(fields)}\n".encode()


@pytest.fixture
def lock_kernel(monkeypatch):
    runner = Path(capped_execution.__file__).resolve().parents[2] / "scripts/gx1_capped_run.sh"
    bash = str(Path("/bin/bash").resolve())
    files = {}
    links = {}
    metadata = {
        "/": _lock_metadata(stat.S_IFDIR | 0o755, user_id=0),
        "/run": _lock_metadata(stat.S_IFDIR | 0o755, user_id=0),
        "/run/user": _lock_metadata(stat.S_IFDIR | 0o755, user_id=0),
        "/run/user/1000": _lock_metadata(stat.S_IFDIR | 0o700),
        "/run/user/1000/gx1-current-heavy-job.lock": _lock_metadata(),
        "/proc/100/fd/9": _lock_metadata(),
    }
    for process_pid, parent_pid in ((400, 300), (300, 200), (200, 100), (100, 1), (1, 0)):
        prefix = f"/proc/{process_pid}"
        files[f"{prefix}/stat"] = _lock_process_stat(process_pid, parent_pid)
        user_id = 0 if process_pid == 1 else 1000
        files[f"{prefix}/status"] = f"Uid:\t{user_id}\t{user_id}\t{user_id}\t{user_id}\n".encode()
        files[f"{prefix}/cgroup"] = (
            b"0::/user.slice/run-proof.scope\n" if process_pid > 100 else b"0::/\n"
        )
        links[f"{prefix}/exe"] = bash if process_pid in {100, 300} else "/usr/bin/python3"
        links[f"{prefix}/cwd"] = str(runner.parents[1])
        files[f"{prefix}/cmdline"] = b"bash\0" + os.fsencode(runner) + b"\0--class\0audit\0"
    files["/proc/100/fdinfo/9"] = (
        b"pos:\t0\nflags:\t0102001\nmnt_id:\t404\nino:\t35\n"
        b"lock:\t1: FLOCK ADVISORY WRITE 0 00:4e:35 0 EOF\n"
    )
    original_stat = Path.stat
    original_lstat = Path.lstat
    original_readlink = os.readlink

    def fixture_value(mapping, path):
        value = mapping[str(path)]
        if callable(value):
            value = value()
        if isinstance(value, Exception):
            raise value
        return value

    def read_proc(path):
        if str(path) not in files:
            raise FileNotFoundError(str(path))
        return fixture_value(files, path)

    def fixture_stat(path, *arguments, **keywords):
        if str(path) in metadata:
            return fixture_value(metadata, path)
        if str(path).startswith(("/proc/", "/run/")):
            raise FileNotFoundError(str(path))
        return original_stat(path, *arguments, **keywords)

    def fixture_lstat(path, *arguments, **keywords):
        if str(path) in metadata:
            return fixture_value(metadata, path)
        if str(path).startswith(("/proc/", "/run/")):
            raise FileNotFoundError(str(path))
        return original_lstat(path, *arguments, **keywords)

    def fixture_readlink(path, *arguments, **keywords):
        if str(path) in links:
            return fixture_value(links, path)
        if str(path).startswith("/proc/"):
            raise FileNotFoundError(str(path))
        return original_readlink(path, *arguments, **keywords)

    monkeypatch.setattr(capped_execution, "_read_lock_proc", read_proc)
    monkeypatch.setattr(Path, "stat", fixture_stat)
    monkeypatch.setattr(Path, "lstat", fixture_lstat)
    monkeypatch.setattr(os, "readlink", fixture_readlink)
    monkeypatch.setattr(os, "getuid", lambda: 1000)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(os, "getpid", lambda: 400)
    return files, metadata, links


@pytest.mark.parametrize("runtime", [None, "/tmp/alternate-runtime", "/run/user/999"])
def test_canonical_lock_ignores_xdg_and_preserves_existing_0644(lock_kernel, monkeypatch, runtime):
    if runtime is None:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    else:
        monkeypatch.setenv("XDG_RUNTIME_DIR", runtime)
    assert canonical_heavy_job_lock_path() == Path("/run/user/1000/gx1-current-heavy-job.lock")
    assert require_capped_lock_ancestry() == {
        "lock_path": "/run/user/1000/gx1-current-heavy-job.lock",
        "lock_device": 78,
        "lock_inode": 35,
        "owner_pid": 100,
        "owner_start_ticks": 1000,
        "scope": "/user.slice/run-proof.scope",
    }


def test_lock_path_allows_creation_but_ancestry_requires_existing_lock(lock_kernel):
    _, metadata, _ = lock_kernel
    del metadata["/run/user/1000/gx1-current-heavy-job.lock"]
    assert canonical_heavy_job_lock_path() == Path("/run/user/1000/gx1-current-heavy-job.lock")
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("path, replacement", [
    ("/run/user/1000", FileNotFoundError("runtime missing")),
    ("/run/user/1000", _lock_metadata(stat.S_IFDIR | 0o755)),
    ("/run/user/1000", _lock_metadata(stat.S_IFDIR | 0o700, user_id=999)),
    ("/run/user/1000", _lock_metadata(stat.S_IFLNK | 0o700)),
    ("/run/user", _lock_metadata(stat.S_IFDIR | 0o777, user_id=0)),
    ("/run/user", _lock_metadata(stat.S_IFDIR | 0o755, user_id=1000)),
    ("/run", _lock_metadata(stat.S_IFLNK | 0o755, user_id=0)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(stat.S_IFLNK | 0o644)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(stat.S_IFIFO | 0o600)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(stat.S_IFDIR | 0o700)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(stat.S_IFREG | 0o666)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(stat.S_IFREG | 0o2644)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(user_id=999)),
    ("/run/user/1000/gx1-current-heavy-job.lock", _lock_metadata(links=2)),
])
def test_canonical_lock_rejects_unsafe_paths_without_fallback(lock_kernel, monkeypatch, path, replacement):
    _, metadata, _ = lock_kernel
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/otherwise-valid-runtime")
    metadata[path] = replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PATH_INVALID"):
        canonical_heavy_job_lock_path()
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


def test_canonical_lock_rejects_effective_uid_change(lock_kernel, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    with pytest.raises(RuntimeError, match="real and effective UID differ"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("reported_pid", [0, 100, 999])
def test_lock_owner_is_descriptor_ancestor_not_flock_pid(lock_kernel, reported_pid):
    files, metadata, _ = lock_kernel
    files["/proc/100/fdinfo/9"] = files["/proc/100/fdinfo/9"].replace(
        b"WRITE 0 ", f"WRITE {reported_pid} ".encode(),
    )
    assert "/proc/400/fd/9" not in metadata
    assert "/proc/300/fd/9" not in metadata
    assert "/proc/200/fd/9" not in metadata
    assert require_capped_lock_ancestry()["owner_pid"] == 100


def test_lock_runner_resolves_relative_executed_script_against_actual_cwd(lock_kernel):
    files, _, _ = lock_kernel
    files["/proc/100/cmdline"] = b"bash\0--noprofile\0-eu\0--\0scripts/gx1_capped_run.sh\0--class\0audit\0"
    assert require_capped_lock_ancestry()["owner_pid"] == 100


def _changed_cwd_wrapper_ancestor(lock_kernel, tmp_path):
    files, metadata, links = lock_kernel
    original = tmp_path / "original"
    original.mkdir()
    wrapper = original / "outer-control.sh"
    wrapper.write_text("#!/bin/bash\n", encoding="utf-8")
    files["/proc/100/stat"] = _lock_process_stat(100, 50)
    files["/proc/50/stat"] = _lock_process_stat(50, 1)
    files["/proc/50/status"] = b"Uid:\t1000\t1000\t1000\t1000\n"
    files["/proc/50/cgroup"] = b"0::/\n"
    files["/proc/50/cmdline"] = b"bash\0outer-control.sh\0"
    links["/proc/50/exe"] = str(Path("/bin/bash").resolve())
    links["/proc/50/cwd"] = str(tmp_path)
    links["/proc/50/fd/255"] = str(wrapper)
    metadata["/proc/50/fd/255"] = wrapper.stat()
    assert not (tmp_path / "outer-control.sh").exists()
    return wrapper


def test_unrelated_script_ancestor_may_have_changed_its_working_directory(lock_kernel, tmp_path):
    _changed_cwd_wrapper_ancestor(lock_kernel, tmp_path)
    assert require_capped_lock_ancestry()["owner_pid"] == 100


@pytest.mark.parametrize("failure", ["missing", "nonregular", "canonical", "deleted", "inode", "basename"])
def test_missing_wrapper_operand_requires_unambiguous_actual_script_identity(lock_kernel, tmp_path, failure):
    wrapper = _changed_cwd_wrapper_ancestor(lock_kernel, tmp_path)
    _, metadata, links = lock_kernel
    if failure == "missing":
        del metadata["/proc/50/fd/255"]
    elif failure == "nonregular":
        metadata["/proc/50/fd/255"] = _lock_metadata(stat.S_IFIFO | 0o600)
    elif failure == "canonical":
        runner = Path(capped_execution.__file__).resolve().parents[2] / "scripts/gx1_capped_run.sh"
        metadata["/proc/50/fd/255"] = runner.stat()
        links["/proc/50/fd/255"] = str(runner)
    elif failure == "deleted":
        links["/proc/50/fd/255"] = str(wrapper) + " (deleted)"
    elif failure == "inode":
        metadata["/proc/50/fd/255"] = _lock_metadata(inode=wrapper.stat().st_ino + 1, device=wrapper.stat().st_dev)
    elif failure == "basename":
        other = wrapper.with_name("different-wrapper.sh")
        other.write_text("#!/bin/bash\n", encoding="utf-8")
        metadata["/proc/50/fd/255"] = other.stat()
        links["/proc/50/fd/255"] = str(other)
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("replacement", [
    b"bash\0-c\0scripts/gx1_capped_run.sh\0",
    b"scripts/gx1_capped_run.sh\0-c\0true\0",
    b"bash\0-s\0scripts/gx1_capped_run.sh\0",
    b"bash\0CLAUDE.md\0scripts/gx1_capped_run.sh\0",
    b"bash\0scripts/gx1_capped_run.sh",
])
def test_lock_rejects_runner_name_in_nonexecuted_command_arguments(lock_kernel, replacement):
    files, _, _ = lock_kernel
    files["/proc/100/cmdline"] = replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("field, replacement", [
    ("exe", "/usr/bin/python3"),
    ("cwd", "/"),
])
def test_lock_runner_requires_real_executable_and_cwd(lock_kernel, field, replacement):
    files, _, links = lock_kernel
    files["/proc/100/cmdline"] = b"bash\0scripts/gx1_capped_run.sh\0"
    links[f"/proc/100/{field}"] = replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("replacement", [
    b"", b"lock: 1: FLOCK ADVISORY READ 0 00:4e:35 0 EOF\n",
    b"lock: 1: -> FLOCK ADVISORY WRITE 0 00:4e:35 0 EOF\n",
    b"lock: 1: POSIX ADVISORY WRITE 100 00:4e:35 0 EOF\n",
    b"lock: 1: FLOCK ADVISORY WRITE 0 00:4f:35 0 EOF\n",
    b"lock: 1: FLOCK ADVISORY WRITE 0 00:4e:36 0 EOF\n",
    b"lock: 1: FLOCK ADVISORY WRITE 0 00:4e:35 1 EOF\n",
    b"lock: 1: FLOCK ADVISORY WRITE 0 00:4e:35 0 10\n",
    b"lock: 1: FLOCK ADVISORY WRITE 0 00:4e:35 0 EOF\n" * 2,
])
def test_lock_requires_unique_exclusive_whole_file_kernel_lock(lock_kernel, replacement):
    files, _, _ = lock_kernel
    files["/proc/100/fdinfo/9"] = b"flags:\t0102001\nino:\t35\n" + replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("before, after", [
    (b"ino:\t35", b"ino:\t36"),
    (b"flags:\t0102001", b"flags:\t0102000"),
    (b"flags:\t0102001", b"flags:\tinvalid"),
    (b"ino:\t35", b"ino:\t35\nino:\t35"),
])
def test_lock_rejects_invalid_descriptor_metadata(lock_kernel, before, after):
    files, _, _ = lock_kernel
    files["/proc/100/fdinfo/9"] = files["/proc/100/fdinfo/9"].replace(before, after)
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("replacement", [
    _lock_metadata(inode=36), _lock_metadata(device=79),
    _lock_metadata(stat.S_IFIFO | 0o644), FileNotFoundError("closed FD9"),
])
def test_lock_rejects_noncanonical_or_closed_owner_descriptor(lock_kernel, replacement):
    _, metadata, _ = lock_kernel
    metadata["/proc/100/fd/9"] = replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


def test_matching_scope_and_forged_environment_cannot_replace_outer_lock(lock_kernel, monkeypatch):
    files, metadata, _ = lock_kernel
    env, _ = _cpu_audit_fixture()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GX1_CAPPED_LOCK_OWNER_PID", "100")
    metadata["/proc/300/fd/9"] = metadata.pop("/proc/100/fd/9")
    files["/proc/300/fdinfo/9"] = files["/proc/100/fdinfo/9"]
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("replacement", [
    b"0::/\n", b"0::/not-a-scope\n", b"0::/nested/../run-proof.scope\n",
    b"0::/first.scope\n0::/second.scope\n",
])
def test_lock_rejects_invalid_actual_scope(lock_kernel, replacement):
    files, _, _ = lock_kernel
    files["/proc/400/cgroup"] = replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


def test_lock_rejects_manual_intervening_scope_despite_nearer_inherited_lock(lock_kernel):
    files, metadata, _ = lock_kernel
    files["/proc/400/cgroup"] = files["/proc/300/cgroup"] = b"0::/manual.scope\n"
    metadata["/proc/300/fd/9"] = metadata["/proc/100/fd/9"]
    files["/proc/300/fdinfo/9"] = files["/proc/100/fdinfo/9"]
    with pytest.raises(RuntimeError, match="exactly one descendant scope"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("path, replacement", [
    ("/proc/100/cgroup", b"0::/user.slice/run-proof.scope\n"),
    ("/proc/200/stat", _lock_process_stat(200, 300)),
    ("/proc/200/stat", _lock_process_stat(200, 0)),
    ("/proc/200/stat", b"unparseable\n"),
    ("/proc/200/status", b"Uid:\t1000\t0\t1000\t1000\n"),
    ("/proc/200/status", b"Uid:\t1000\t1000\n"),
    ("/proc/200/stat", FileNotFoundError("ancestor disappeared")),
    ("/proc/100/fdinfo/9", PermissionError("inaccessible lock metadata")),
])
def test_lock_rejects_missing_malformed_or_unstable_ancestry(lock_kernel, path, replacement):
    files, _, _ = lock_kernel
    files[path] = replacement
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("process_pid, parent_pid", [(100, 1), (200, 100), (400, 300)])
def test_lock_rechecks_kernel_start_ticks_against_pid_reuse(lock_kernel, process_pid, parent_pid):
    files, _, _ = lock_kernel
    reads = 0

    def changing_stat():
        nonlocal reads
        reads += 1
        return _lock_process_stat(process_pid, parent_pid, process_pid * 10 + (reads > 1))

    files[f"/proc/{process_pid}/stat"] = changing_stat
    with pytest.raises(RuntimeError, match="process ancestry changed"):
        require_capped_lock_ancestry()


@pytest.mark.parametrize("change", ["lock_path", "descriptor", "lock_release", "parent", "scope"])
def test_lock_rechecks_file_descriptor_and_ancestry_identity(lock_kernel, change):
    files, metadata, _ = lock_kernel
    original_info = files["/proc/100/fdinfo/9"]
    reads = 0

    def changing_info():
        nonlocal reads
        reads += 1
        if reads == 1:
            if change == "lock_path":
                metadata["/run/user/1000/gx1-current-heavy-job.lock"] = _lock_metadata(inode=36)
            elif change == "descriptor":
                metadata["/proc/100/fd/9"] = _lock_metadata(inode=36)
            elif change == "parent":
                files["/proc/200/stat"] = _lock_process_stat(200, 1)
            elif change == "scope":
                files["/proc/200/cgroup"] = b"0::/manual.scope\n"
        if reads > 1 and change == "lock_release":
            return b"flags:\t0102001\nino:\t35\n"
        return original_info

    files["/proc/100/fdinfo/9"] = changing_info
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


def test_lock_proof_has_no_public_proc_or_environment_override():
    with pytest.raises(TypeError):
        require_capped_lock_ancestry(proc_root="/tmp/fake-proc")
    with pytest.raises(TypeError):
        require_capped_lock_ancestry(environ={"GX1_CAPPED_LOCK_OWNER_PID": "100"})


def test_trainer_proof_uses_actual_cgroup_and_lock_with_existing_128_task_limit(monkeypatch):
    env, files = _guarded_fixture()
    env.update({'GX1_CAPPED_CLASS':'trainer', 'GX1_CUDA_PRODUCER_GUARD':'false',
                'GX1_TRAINER_EXECUTION_MODE':'canonical',
                'GX1_CAPPED_MEMORY_BYTES':str(20 * 1024**3), 'GX1_CAPPED_TASKS_MAX':'128'})
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
        env[key] = '8'
    env.update({'ARROW_NUM_THREADS':'1', 'POLARS_MAX_THREADS':'1'})
    files['/sys/fs/cgroup/gx1-cuda-test.scope/memory.max'] = str(20 * 1024**3)
    files['/sys/fs/cgroup/gx1-cuda-test.scope/memory.high'] = str(20 * 1024**3)
    files['/sys/fs/cgroup/gx1-cuda-test.scope/pids.max'] = '128'
    monkeypatch.setattr(capped_execution.os, 'environ', env)
    monkeypatch.setattr(capped_execution.os, 'sched_getaffinity', lambda _pid: set(range(19)))
    monkeypatch.setattr(capped_execution.Path, 'read_text', lambda path, **kw: files[str(path)])
    calls = []
    def lock():
        calls.append(True)
        return {'verified_fixture': True}
    monkeypatch.setattr(capped_execution, 'require_capped_lock_ancestry', lock)
    proof = capped_execution.require_guarded_cuda_trainer_execution()
    assert proof['pids'] == 128 and proof['memory_max'] == 20 * 1024**3
    assert calls == [True]
    files['/sys/fs/cgroup/gx1-cuda-test.scope/memory.max'] = str(21 * 1024**3)
    with pytest.raises(RuntimeError, match='CGROUP_ACTUAL_LIMIT_EXCEEDED'):
        capped_execution.require_guarded_cuda_trainer_execution()
    assert calls == [True]


def test_producer_cannot_inherit_trainer_128_task_exception():
    env, files = _guarded_fixture()
    env['GX1_CAPPED_TASKS_MAX'] = '128'
    files['/sys/fs/cgroup/gx1-cuda-test.scope/pids.max'] = '128'
    with pytest.raises(RuntimeError, match='ENV_LIMIT_EXCEEDED'):
        require_guarded_cuda_producer_execution(environ=env, read_text=lambda path: files[str(path)])


def test_project_lock_is_independent_of_legacy_machine_lock(lock_kernel):
    # An unrelated project may hold the legacy inode. CURRENT proves its own
    # exact lock, not whatever path an environment variable or caller supplies.
    _, metadata, _ = lock_kernel
    metadata["/run/user/1000/gx1-heavy-job.lock"] = _lock_metadata(inode=999)
    proof = require_capped_lock_ancestry()
    assert proof["lock_path"] == "/run/user/1000/gx1-current-heavy-job.lock"
    assert proof["lock_inode"] == 35
    del metadata["/run/user/1000/gx1-current-heavy-job.lock"]
    with pytest.raises(RuntimeError, match="GX1_CAPPED_LOCK_PROOF_INVALID"):
        require_capped_lock_ancestry()


def _native_future_cpu_mechanics_fixture():
    env,files=_cpu_audit_fixture()
    memory=12*1024**3
    env.update(GX1_CAPPED_CLASS='producer',GX1_CAPPED_MEMORY_BYTES=str(memory),
        GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS='true',
        GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256='a'*64,
        GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE='continuous')
    files['/sys/fs/cgroup/user.slice/gx1-audit-test.scope/memory.max']=str(memory)
    files['/sys/fs/cgroup/user.slice/gx1-audit-test.scope/memory.high']=str(memory)
    return env,files


@pytest.mark.parametrize('lane',['continuous','replay'])
def test_native_future_state_cpu_mechanics_requires_explicit_mode_and_exact_cpu_scope(monkeypatch,lane):
    env,files=_native_future_cpu_mechanics_fixture()
    env['GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE']=lane
    lock={'scope':'/user.slice/gx1-audit-test.scope','exact_lock':'synthetic'}
    monkeypatch.setattr(capped_execution,'require_capped_lock_ancestry',lambda:lock)
    proof=capped_execution.require_native_future_state_cpu_mechanics_execution(
        plan_sha256='a'*64,lane=lane,environ=env,read_text=lambda path:files[str(path)])
    assert proof['execution_mode']=='native_future_state_cpu_mechanics'
    assert proof['technical_only'] is True and proof['lane']==lane
    assert proof['memory_max']==proof['memory_high']==12*1024**3
    assert proof['swap']==512*1024**2 and proof['pids']==64
    assert proof['cpu_affinity']==list(range(8)) and proof['numerical_threads']==1
    assert proof['lock']==lock and proof['outer_seconds']==900 and proof['kill_after_seconds']==10
    assert proof['plan']['path'].endswith('/configs/research/NATIVE_M5_FUTURE_STATE_CPU_MECHANICS_20261121_001.json')
    assert proof['plan']['sha256']=='a'*64


@pytest.mark.parametrize('field,value',[
    ('GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS','false'),
    ('GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_PLAN_SHA256','b'*64),
    ('GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS_LANE','replay'),
    ('GX1_CAPPED_CLASS','trainer'),('GX1_CAPPED_MEMORY_BYTES',str(20*1024**3)),
    ('GX1_CAPPED_SWAP_BYTES','0'),('GX1_CAPPED_TASKS_MAX','128'),
    ('GX1_TRAINER_DEVICE','cuda'),('GX1_CUDA_PRODUCER_GUARD','true'),
    ('OMP_NUM_THREADS','8'),('GX1_TRAINER_EXECUTION_MODE','cuda_producer')])
def test_native_future_state_cpu_mechanics_rejects_broader_or_unproven_mode_before_cgroup(field,value):
    env,_=_native_future_cpu_mechanics_fixture();env[field]=value
    with pytest.raises(RuntimeError):
        capped_execution.require_native_future_state_cpu_mechanics_execution(
            plan_sha256='a'*64,lane='continuous',environ=env,
            read_text=lambda path:pytest.fail('reject before reading cgroup'))


@pytest.mark.parametrize('plan_sha,lane',[('bad','continuous'),('A'*64,'continuous'),
    ('a'*64,'main'),('a'*64,True),(None,'continuous')])
def test_native_future_state_cpu_mechanics_rejects_invalid_request_before_cgroup(plan_sha,lane):
    env,_=_native_future_cpu_mechanics_fixture()
    with pytest.raises(RuntimeError):
        capped_execution.require_native_future_state_cpu_mechanics_execution(
            plan_sha256=plan_sha,lane=lane,environ=env,
            read_text=lambda path:pytest.fail('reject before reading cgroup'))


@pytest.mark.parametrize('changed',('memory.high','memory.max','pids.max','memory.swap.max','affinity'))
def test_native_future_state_cpu_mechanics_rejects_actual_scope_drift(monkeypatch,changed):
    env,files=_native_future_cpu_mechanics_fixture()
    monkeypatch.setattr(capped_execution,'require_capped_lock_ancestry',lambda:{'synthetic':'lock'})
    path='/proc/self/status' if changed=='affinity' else '/sys/fs/cgroup/user.slice/gx1-audit-test.scope/'+changed
    files[path]='Cpus_allowed_list:\t0-18\n' if changed=='affinity' else '1'
    with pytest.raises(RuntimeError):
        capped_execution.require_native_future_state_cpu_mechanics_execution(
            plan_sha256='a'*64,lane='continuous',environ=env,read_text=lambda path:files[str(path)])


def _native_future_cuda_fixture(lane='continuous'):
    env, files = _guarded_fixture()
    seconds = 5400 if lane == 'initial' else 1800
    env.update(GX1_CAPPED_CLASS='trainer', GX1_CUDA_PRODUCER_GUARD='false',
        GX1_TRAINER_EXECUTION_MODE='canonical', GX1_CAPPED_MEMORY_BYTES=str(20*1024**3),
        GX1_CAPPED_TASKS_MAX='128', GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION='true',
        GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256='a'*64, GX1_NATIVE_FUTURE_STATE_CUDA_LANE=lane,
        GX1_TRAINER_MAX_WALL_SECONDS=str(seconds), GX1_TRAINER_MODEL_MAX_WALL_SECONDS=str(seconds))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
        env[key] = '8'
    env.update(ARROW_NUM_THREADS='1', POLARS_MAX_THREADS='1')
    for key in ('memory.max','memory.high'):
        files['/sys/fs/cgroup/gx1-cuda-test.scope/'+key] = str(20*1024**3)
    files['/sys/fs/cgroup/gx1-cuda-test.scope/pids.max'] = '128'
    return env, files


@pytest.mark.parametrize('lane', ['continuous','replay','initial'])
def test_native_future_state_cuda_qualification_requires_existing_canonical_trainer_proof(monkeypatch,lane):
    env, files = _native_future_cuda_fixture(lane)
    monkeypatch.setattr(capped_execution.os, 'environ', env)
    monkeypatch.setattr(capped_execution.os, 'sched_getaffinity', lambda pid:set(range(19)))
    monkeypatch.setattr(capped_execution.Path, 'read_text', lambda path,**kw:files[str(path)])
    lock = {'canonical_lock':'synthetic'}
    monkeypatch.setattr(capped_execution, 'require_capped_lock_ancestry', lambda:lock)
    proof = capped_execution.require_native_future_state_cuda_qualification_execution(plan_sha256='a'*64,lane=lane)
    basename = 'NATIVE_M5_FUTURE_STATE_CUDA_'+('INITIAL' if lane=='initial' else 'MECHANICS')+'_20261121_001'
    assert proof['plan_path'].endswith('/configs/research/'+basename+'.json')
    assert proof['plan']=={'path':proof['plan_path'],'sha256':'a'*64}
    assert proof['output_root']=='/home/andre2/GX1_RUNS/'+basename+('' if lane=='initial' else '/'+lane)
    assert proof['class']=='trainer' and proof['execution_mode']=='canonical' and proof['technical_only'] is True
    assert proof['outer_seconds']==(5400 if lane=='initial' else 1800)
    assert proof['internal_seconds']==proof['outer_seconds']-30 and proof['kill_after_seconds']==10
    assert proof['memory_max']==proof['memory_high']==20*1024**3
    assert proof['swap']==512*1024**2 and proof['pids']==128
    assert proof['cpu_affinity']==list(range(19)) and proof['numerical_threads']==8 and proof['lock']==lock


@pytest.mark.parametrize('field,value', [
    ('GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION',None),
    ('GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION','false'),
    ('GX1_NATIVE_FUTURE_STATE_CUDA_PLAN_SHA256','b'*64),
    ('GX1_NATIVE_FUTURE_STATE_CUDA_LANE','replay'),
    ('GX1_TRAINER_MAX_WALL_SECONDS','5400'),
    ('GX1_TRAINER_MODEL_MAX_WALL_SECONDS','5400')])
def test_native_future_state_cuda_qualification_rejects_private_mode_drift_before_trainer(monkeypatch,field,value):
    env, _ = _native_future_cuda_fixture()
    if value is None:env.pop(field)
    else:env[field]=value
    monkeypatch.setattr(capped_execution.os,'environ',env)
    monkeypatch.setattr(capped_execution,'require_guarded_cuda_trainer_execution',
        lambda:pytest.fail('private mismatch reached canonical trainer proof'))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_CUDA_QUALIFICATION_'):
        capped_execution.require_native_future_state_cuda_qualification_execution(plan_sha256='a'*64,lane='continuous')


@pytest.mark.parametrize('plan_sha,lane', [('bad','continuous'),('A'*64,'continuous'),
    ('a'*64,'fit'),('a'*64,True),(None,'initial')])
def test_native_future_state_cuda_qualification_rejects_invalid_request_before_trainer(monkeypatch,plan_sha,lane):
    monkeypatch.setattr(capped_execution,'require_guarded_cuda_trainer_execution',
        lambda:pytest.fail('invalid request reached canonical trainer proof'))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_CUDA_QUALIFICATION_'):
        capped_execution.require_native_future_state_cuda_qualification_execution(plan_sha256=plan_sha,lane=lane)


@pytest.mark.parametrize('field,value', [('GX1_CAPPED_CLASS','producer'),('GX1_TRAINER_DEVICE','cpu'),
    ('GX1_TRAINER_EXECUTION_MODE','attended_smoke'),('GX1_CUDA_PRODUCER_GUARD','true'),
    ('GX1_CAPPED_MEMORY_BYTES',str(12*1024**3)),('OMP_NUM_THREADS','1')])
def test_native_future_state_cuda_qualification_cannot_bypass_canonical_scope(monkeypatch,field,value):
    env, _ = _native_future_cuda_fixture();env[field]=value
    monkeypatch.setattr(capped_execution.os,'environ',env)
    monkeypatch.setattr(capped_execution.Path,'read_text',lambda *a,**kw:pytest.fail('invalid scope reached cgroup'))
    with pytest.raises(RuntimeError,match='GX1_CUDA_TRAINER_ENV_INVALID'):
        capped_execution.require_native_future_state_cuda_qualification_execution(plan_sha256='a'*64,lane='continuous')



def _native_future_leaf_fixture(lane=None):
    env, files = _native_future_cuda_fixture()
    seconds = 1800 if lane is None or lane == 'recovery_probe' or str(lane).endswith('_replay') else (12000 if lane in ('main','main_resume') else 5400)
    env.update(GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION='false', GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS='false',
        GX1_NATIVE_FUTURE_STATE_THROUGHPUT='true' if lane is None else 'false',
        GX1_NATIVE_FUTURE_STATE_THROUGHPUT_PLAN_SHA256='a'*64 if lane is None else '',
        GX1_NATIVE_FUTURE_STATE_TRAINING='false' if lane is None else 'true',
        GX1_NATIVE_FUTURE_STATE_TRAINING_PLAN_SHA256='' if lane is None else 'a'*64,
        GX1_NATIVE_FUTURE_STATE_TRAINING_LANE='' if lane is None else lane,
        GX1_TRAINER_MAX_WALL_SECONDS=str(seconds), GX1_TRAINER_MODEL_MAX_WALL_SECONDS=str(seconds),
        GX1_TRAINER_ATTENDED_STAGE_REQUIRED='false', GX1_TRAINER_GPU_INDEX='0',
        GX1_TRAINER_GPU_MAX_POWER_LIMIT_W='300', GX1_TRAINER_GPU_MAX_POWER_DRAW_W='310',
        GX1_TRAINER_GPU_MAX_CORE_TEMP_C='85', GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C='80',
        GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB='12288', GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS='1',
        GX1_POWER_BENCHMARK_SCOPE_JSON='', GX1_POWER_BENCHMARK_SCOPE_SHA256='')
    return env, files, seconds


def _native_future_leaf_call(lane=None,sha='a'*64):
    if lane is None:return capped_execution.require_native_future_state_throughput_execution(plan_sha256=sha)
    return capped_execution.require_native_future_state_training_execution(plan_sha256=sha,lane=lane)


@pytest.mark.parametrize('lane',[None,'joint','joint_replay','m5_primary','m5_primary_replay','main','recovery_probe','main_resume'])
def test_native_future_state_leaf_reuses_exact_canonical_trainer_proof(monkeypatch,lane):
    env, files, seconds = _native_future_leaf_fixture(lane)
    monkeypatch.setattr(capped_execution.os,'environ',env)
    monkeypatch.setattr(capped_execution.os,'sched_getaffinity',lambda pid:set(range(19)))
    monkeypatch.setattr(capped_execution.Path,'read_text',lambda path,**kw:files[str(path)])
    monkeypatch.setattr(capped_execution,'require_capped_lock_ancestry',lambda:{'canonical':'lock'})
    proof=_native_future_leaf_call(lane)
    fixed={None:'NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003','main':'NATIVE_FUTURE_STATE_ONE_EPOCH_20261121_001',
        'recovery_probe':'NATIVE_FUTURE_STATE_RECOVERY_PROBE_20261121_001','main_resume':'NATIVE_FUTURE_STATE_ONE_EPOCH_RESUME_20261121_001'}
    basename=fixed.get(lane,'NATIVE_FUTURE_STATE_PAIRED_LEARNING_20261121_001')
    assert proof['plan_path'].endswith('/configs/research/'+basename+'.json')
    assert proof['plan']=={'path':proof['plan_path'],'sha256':'a'*64}
    assert proof['output_root']=='/home/andre2/GX1_RUNS/'+basename+(''if lane in fixed else'/'+lane)
    assert proof['outer_seconds']==seconds and proof['internal_seconds']==seconds-30
    assert proof['memory_max']==proof['memory_high']==20*1024**3 and proof['pids']==128
    assert proof['swap']==512*1024**2 and proof['cpu_affinity']==list(range(19)) and proof['numerical_threads']==8
    assert proof['training_authority_granted']is False and proof['execution_mode']=='canonical'


@pytest.mark.parametrize('lane',[None,'joint'])
@pytest.mark.parametrize('field,value',[
    ('GX1_NATIVE_FUTURE_STATE_CUDA_QUALIFICATION','true'),('GX1_NATIVE_FUTURE_STATE_CPU_MECHANICS','true'),
    ('GX1_TRAINER_MAX_WALL_SECONDS','12001'),('GX1_TRAINER_MODEL_MAX_WALL_SECONDS','12001'),
    ('GX1_TRAINER_GPU_MAX_CORE_TEMP_C','86'),('GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C','81'),
    ('GX1_TRAINER_GPU_MAX_POWER_LIMIT_W','301'),('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','311'),
    ('GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB','12289'),('GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS','2'),
    ('GX1_TRAINER_GPU_INDEX','1'),('GX1_TRAINER_ATTENDED_STAGE_REQUIRED','true'),
    ('GX1_POWER_BENCHMARK_SCOPE_JSON','/unit/other.json'),('GX1_POWER_BENCHMARK_SCOPE_SHA256','b'*64)])
def test_native_future_state_leaf_rejects_private_or_hardware_drift_before_canonical_proof(monkeypatch,lane,field,value):
    env,_,_=_native_future_leaf_fixture(lane);env[field]=value
    monkeypatch.setattr(capped_execution.os,'environ',env)
    monkeypatch.setattr(capped_execution,'require_guarded_cuda_trainer_execution',lambda:pytest.fail('invalid private scope reached trainer'))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_FUTURE_LEAF_ENV_INVALID'):_native_future_leaf_call(lane)


@pytest.mark.parametrize('lane',[None,'joint'])
@pytest.mark.parametrize('fault',['missing_mode','wrong_sha','foreign_mode','wrong_lane'])
def test_native_future_state_leaf_binds_its_private_route(monkeypatch,lane,fault):
    env,_,_=_native_future_leaf_fixture(lane)
    mode='THROUGHPUT'if lane is None else'TRAINING'
    if fault=='missing_mode':env.pop('GX1_NATIVE_FUTURE_STATE_'+mode)
    elif fault=='wrong_sha':env['GX1_NATIVE_FUTURE_STATE_'+mode+'_PLAN_SHA256']='b'*64
    elif fault=='foreign_mode':env['GX1_NATIVE_FUTURE_STATE_'+('TRAINING'if lane is None else'THROUGHPUT')]='true'
    elif fault=='wrong_lane':env['GX1_NATIVE_FUTURE_STATE_TRAINING_LANE']='main'
    monkeypatch.setattr(capped_execution.os,'environ',env)
    monkeypatch.setattr(capped_execution,'require_guarded_cuda_trainer_execution',lambda:pytest.fail('bad route reached trainer'))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_FUTURE_LEAF_ENV_INVALID'):_native_future_leaf_call(lane)


@pytest.mark.parametrize('sha,lane',[('bad','joint'),('A'*64,'joint'),(None,'joint'),('a'*64,'fit'),('a'*64,True)])
def test_native_future_state_leaf_invalid_request_fails_before_any_proof(monkeypatch,sha,lane):
    monkeypatch.setattr(capped_execution,'require_guarded_cuda_trainer_execution',lambda:pytest.fail('bad request reached trainer'))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_FUTURE_LEAF_'):_native_future_leaf_call(lane,sha)


def test_native_future_state_leaf_cannot_bypass_existing_trainer_environment(monkeypatch):
    env,_,_=_native_future_leaf_fixture('joint');env['GX1_CAPPED_CLASS']='producer'
    monkeypatch.setattr(capped_execution.os,'environ',env)
    monkeypatch.setattr(capped_execution.Path,'read_text',lambda *a,**kw:pytest.fail('invalid class reached cgroup'))
    with pytest.raises(RuntimeError,match='GX1_CUDA_TRAINER_ENV_INVALID'):_native_future_leaf_call('joint')


def _native_future_guard_parent():
    import json
    path=Path(__file__).resolve().parents[1]/'configs/research/NATIVE_M5_FUTURE_STATE_CUDA_INITIAL_20261121_001.json'
    value=json.loads(path.read_text())
    return value['source_owners'],value['metadata']['runtime']['source_commit']


def test_native_future_state_guard_bridge_preserves_whole_previous_modules():
    owners,commit=_native_future_guard_parent()
    proof=capped_execution.native_future_state_guard_source_bridge(owners,producer_commit=commit)
    assert proof['checked_guard_owners']==2 and proof['other_parent_owners_to_be_checked_by_caller']==56
    assert set(proof['owners'])=={'scripts/gx1_capped_run.sh','gx1/contracts/gx1_capped_execution_v1.py'}
    assert proof['owners']['scripts/gx1_capped_run.sh']['normalized_sha256']==owners['scripts/gx1_capped_run.sh']


@pytest.mark.parametrize('fault',['commit','absolute','payload_suffix','parent_traversal','bad_sha','wrong_guard_sha','missing_guard'])
def test_native_future_state_guard_bridge_rejects_invalid_inventory_before_source_IO(monkeypatch,fault):
    import subprocess
    owners,commit=_native_future_guard_parent();owners=dict(owners)
    if fault=='commit':commit='0'*40
    elif fault=='bad_sha':owners['scripts/gx1_capped_run.sh']='not-a-sha'
    elif fault=='wrong_guard_sha':owners['scripts/gx1_capped_run.sh']='0'*64
    elif fault=='missing_guard':owners['renamed.py']=owners.pop('scripts/gx1_capped_run.sh')
    else:
        name=next(k for k in owners if k not in capped_execution._NATIVE_FUTURE_STATE_GUARD_PARENT_HASHES)
        replacement={'absolute':'/unit/model.py','payload_suffix':'unit/payload.pt','parent_traversal':'unit/../payload.py'}[fault]
        owners[replacement]=owners.pop(name)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:pytest.fail('invalid bridge reached Git source read'))
    monkeypatch.setattr(capped_execution.Path,'read_bytes',lambda *a,**kw:pytest.fail('invalid bridge reached current source read'))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_FUTURE_GUARD_BRIDGE_'):
        capped_execution.native_future_state_guard_source_bridge(owners,producer_commit=commit)


@pytest.mark.parametrize('fault',['duplicate_function','rename_function','old_constant','old_body','shell_old','shell_new','shell_duplicate'])
def test_native_future_state_guard_bridge_rejects_renames_redefinitions_and_guard_changes(monkeypatch,fault):
    owners,commit=_native_future_guard_parent();real=capped_execution.Path.read_bytes
    python_name='gx1/contracts/gx1_capped_execution_v1.py';shell_name='scripts/gx1_capped_run.sh'
    repo=Path(__file__).resolve().parents[1]
    target=repo/(shell_name if fault.startswith('shell_')else python_name)
    raw=real(target)
    if fault=='duplicate_function':changed=raw+b'\ndef require_guarded_cuda_trainer_execution(): return {}\n'
    elif fault=='rename_function':changed=raw.replace(b'def require_guarded_cuda_trainer_execution(',b'def renamed_trainer(',1)
    elif fault=='old_constant':changed=raw.replace(b'_MAX_MEMORY_BYTES = 20 * 1024**3',b'_MAX_MEMORY_BYTES = 21 * 1024**3',1)
    elif fault=='old_body':changed=raw.replace(b'max_pids=128, error_prefix="GX1_CUDA_TRAINER"',b'max_pids=129, error_prefix="GX1_CUDA_TRAINER"',1)
    elif fault=='shell_old':changed=raw.replace(b'TRAINER_GPU_MAX_MEMORY_TEMP_C=80',b'TRAINER_GPU_MAX_MEMORY_TEMP_C=81',1)
    elif fault=='shell_new':changed=raw.replace(b'NATIVE_FUTURE_STATE_THROUGHPUT=false',b'NATIVE_FUTURE_STATE_THROUGHPUT=true',1)
    else:changed=raw+capped_execution._NATIVE_FUTURE_STATE_GUARD_SHELL_ADDITIONS[0][2].encode()
    assert changed!=raw
    monkeypatch.setattr(capped_execution.Path,'read_bytes',lambda path:changed if path==target else real(path))
    with pytest.raises(RuntimeError,match='GX1_NATIVE_FUTURE_GUARD_BRIDGE_'):
        capped_execution.native_future_state_guard_source_bridge(owners,producer_commit=commit)


def _issue_mix_guard_plan():
    return {'model_function':'native_h4_factored_preference',
        'inputs':{'issue_mix_design':{
            'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FACTORED_ISSUE_MIX_DESIGN_001.json',
            'sha256':'589c4a0a3817bd38d364f9e62da08a1aabd176ff7f30e3d8d5e6b7148def164c'}},
        'schedule':{'variant':'deterministic_issue_mix','shuffle':True,
            'generator':'private_numpy_Generator_PCG64','seed':20260911,'known_rows':60215}}


def test_issue_mix_guard_opt_in_preserves_plan_and_existing_resource_profile():
    import copy
    plan = _issue_mix_guard_plan(); before = copy.deepcopy(plan)
    assert capped_execution._full_direction_cuda_scientific_issue_mix_scope(plan) is None
    assert plan == before
    assert capped_execution.full_direction_cuda_scientific_execution(plan['model_function']) == \
        capped_execution.full_direction_cuda_scientific_execution('native_h4_conservative_preference')


@pytest.mark.parametrize('function', [None,'native_relative_path_mean',
    'native_h4_conservative_preference','native_h4_factored_preference'])
def test_issue_mix_guard_absent_opt_in_keeps_existing_routes(function):
    plan = {'model_function':function,'inputs':{},'schedule':{'shuffle':False}}
    assert capped_execution._full_direction_cuda_scientific_issue_mix_scope(plan) is None


@pytest.mark.parametrize('change', ['missing_design','wrong_design_path','wrong_design_sha',
    'missing_variant','null_variant','unknown_variant','old_model','relative_model','legacy_model',
    'shuffle_false','generator','seed','bool_seed','float_seed','known_rows','float_known_rows'])
def test_issue_mix_guard_rejects_unbound_or_changed_layout(change):
    plan = _issue_mix_guard_plan(); schedule = plan['schedule']
    if change == 'missing_design': plan['inputs'].pop('issue_mix_design')
    elif change == 'wrong_design_path': plan['inputs']['issue_mix_design']['path'] += '.other'
    elif change == 'wrong_design_sha': plan['inputs']['issue_mix_design']['sha256'] = '0'*64
    elif change == 'missing_variant': schedule.pop('variant')
    elif change == 'null_variant': schedule['variant'] = None
    elif change == 'unknown_variant': schedule['variant'] = 'another_issue_mix'
    elif change == 'old_model': plan['model_function'] = 'native_h4_conservative_preference'
    elif change == 'relative_model': plan['model_function'] = 'native_relative_path_mean'
    elif change == 'legacy_model': plan.pop('model_function')
    elif change == 'shuffle_false': schedule['shuffle'] = False
    elif change == 'generator': schedule['generator'] = 'global_numpy_random'
    elif change == 'seed': schedule['seed'] += 1
    elif change == 'bool_seed': schedule['seed'] = True
    elif change == 'float_seed': schedule['seed'] = float(schedule['seed'])
    elif change == 'known_rows': schedule['known_rows'] -= 1
    else: schedule['known_rows'] = float(schedule['known_rows'])
    with pytest.raises(RuntimeError, match='FULL_DIRECTION_ISSUE_MIX_'):
        capped_execution._full_direction_cuda_scientific_issue_mix_scope(plan)


def _temporal_initial_guard_fixture(monkeypatch, role='initial', preflight=False, temporal=True):
    import sys
    from types import ModuleType
    import gx1.audit as audit
    g = capped_execution; repo = Path(__file__).resolve().parents[1]; sha = 'a'*64
    name = 'NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261204_999'
    path = g._FULL_DIRECTION_CUDA_PROBE_ROOT/(name+'_PLAN.json')
    forwards,rows,updates = {'initial':(736,70579,0),'warm':(2,119,2),'cold':(1,23,1)}[role]
    limits = {'model_constructions':1,'NN_forwards':forwards,'provider_packet_gathers':forwards,
        'forward_rows':rows,'optimizer_constructions':int(role!='initial'),'optimizer_updates':updates,
        'backward_calls':updates,'normalization_fits':0,'target_statistics_fits':0,
        'raw_feature_materializations':0,'SCORE_rows':0,'TEST_rows':0}
    if role != 'initial':
        limits.update(loss_only_autograd_grad_calls=int(role=='warm'),loss_only_probe_rows=3*int(role=='warm'))
    plan = {'kind':'cuda_qualification','role':role,'name':name,'stage':name.lower(),
        'output_root':str(g._FULL_DIRECTION_CUDA_PROBE_ROOT/name),
        'execution':g.full_direction_cuda_qualification_execution(role),'max_invocations':1,
        'training_authorized':role!='initial','M1_used':False,'GC_used':False,'TEST_read_allowed':False,
        'Entry_Exit_broker_orders_spending_promotion_authority':False,
        'model_function':'native_h4_factored_preference','inputs':{},'metadata':{},'limits':limits}
    if temporal:
        root = str(g._FULL_DIRECTION_CUDA_PROBE_ROOT)
        plan['qualification_profile'] = 'h4_temporal_initial'
        plan['inputs'] = {
            'temporal_initial_design':{'path':root+'/H4_TEMPORAL_FACTORED_INITIAL_DESIGN_001.json','sha256':'3d43d245cdabd6e46efda5273562cad4b12763f660ae4927ffdd90312b4e4354'},
            'fold_manifest':{'path':root+'/DIRECTION_H4_TEMPORAL_DATA_20261204_002/H4_TEMPORAL_MANIFEST.json','sha256':'3167eeb4742dc966eeeaec0d81b3707694bd90e9fc53671db00f17c3de3bd0a9'},
            'temporal_cohort_binding':{'path':root+'/DIRECTION_H4_FIT_TEMPORAL_COHORT_20261204_001/COHORT_BINDING.json','sha256':'a72a08ba96f61cc3bdaa19b3b79b46270b9a8272f452f08c0c85313161b7a9ed'},
            'temporal_data_binding_design':{'path':root+'/H4_FIT_TEMPORAL_DATA_BINDING_DESIGN_001.json','sha256':'875e99e2d0d32b8d607e81b0dada79a0dafb77cced60ca4f6e8a8354c1050580'}}
        plan['metadata'] = {'FIT_rows':34926,'known_rows':29774,'unknown_rows':5152,
            'class_counts':[7296,7890,14588],'fit_cutoff_ns':1625097600000000000,'forward_batch_rows':[1,96],
            'temporal_initial_geometry':{'batch_rows':96,'batches':364,'forward_rows':34926,
                'tail_rows':78,'optimizer_updates':0}}
        limits.update(NN_forwards=364,provider_packet_gathers=364,forward_rows=34926,
            feature_cache_payload_loads=1,parent_target_archive_loads=1,parent_truth_fields_decoded=14,
            cached_H4_archive_loads=1,cached_H4_arrays_decoded=5)
    bound = {'plan':{'path':str(path),'sha256':sha},'plan_value':plan,
        'preflight':preflight,'output_root':plan['output_root']}
    events = []; module = 'gx1.audit.native_m5_full_direction_study_v1'; owner = ModuleType(module)
    def inspect(*args, **kwargs):
        events.append('metadata'); return bound
    def resources(*args):
        events.append('resources'); return {'unchanged_resource_owner':True}
    def power(value):
        assert value is bound
        events.append('power'); return {'unchanged_power_owner':True}
    owner.inspect_qualification = inspect
    monkeypatch.setitem(sys.modules,module,owner)
    monkeypatch.setattr(audit,module.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(repo); monkeypatch.setattr(sys,'executable',str(repo/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(repo/'gx1/audit/native_m5_full_direction_study_v1.py'),
        '--plan-json',str(path),'--plan-sha256',sha]+(['--preflight'] if preflight else []))
    monkeypatch.setattr(g,'_full_direction_cuda_qualification_environment',resources)
    monkeypatch.setattr(g,'_native_ta_accuracy_bias_evaluation_power_proof',power)
    return plan,bound,events,sha


@pytest.mark.parametrize('preflight',[False,True])
def test_temporal_initial_exact_opt_in_has_no_training_authority(monkeypatch, preflight):
    plan,bound,events,sha = _temporal_initial_guard_fixture(monkeypatch,preflight=preflight)
    result = capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role='initial')
    assert result['bound_metadata'] is bound and events == ['metadata','resources','power']
    assert (result['forward_limit'],result['forward_row_limit'],result['optimizer_update_limit']) == (364,34926,0)
    assert all(result[k] is False for k in ('training_authority_granted','optimizer_authority_granted',
        'scientific_fit_authority_granted','main_fit_authority_granted'))
    assert result['evaluation_authority_granted'] is (not preflight)
    assert plan['execution'] == capped_execution.full_direction_cuda_probe_execution()


@pytest.mark.parametrize('role',['initial','warm','cold'])
def test_temporal_absent_opt_in_preserves_old_factored_geometry(monkeypatch, role):
    _,_,_,sha = _temporal_initial_guard_fixture(monkeypatch,role=role,temporal=False)
    result = capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role=role)
    assert (result['forward_limit'],result['forward_row_limit'],result['optimizer_update_limit']) == {
        'initial':(736,70579,0),'warm':(2,119,2),'cold':(1,23,1)}[role]


@pytest.mark.parametrize('role',['warm','cold'])
def test_temporal_initial_rejects_mechanics_roles_before_resources(monkeypatch, role):
    _,_,events,sha = _temporal_initial_guard_fixture(monkeypatch,role=role)
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_TEMPORAL_INITIAL_SCOPE'):
        capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role=role)
    assert events == ['metadata']


@pytest.mark.parametrize('change',['missing_profile','wrong_profile','missing_design','wrong_design',
    'wrong_manifest','wrong_cohort','wrong_data_design','old_model','geometry_rows','tail','batch',
    'float_geometry','known_rows','class_counts','unknown_rows','forward_rows','forwards','gathers',
    'updates','training','feature_loads','parent_loads','parent_fields','cached_loads','cached_fields'])
def test_temporal_initial_rejects_binding_geometry_or_budget_drift(monkeypatch, change):
    plan,_,events,sha = _temporal_initial_guard_fixture(monkeypatch)
    metadata = plan['metadata']; geometry = metadata['temporal_initial_geometry']; limits = plan['limits']
    if change == 'missing_profile': plan.pop('qualification_profile')
    elif change == 'wrong_profile': plan['qualification_profile'] = 'generic_temporal'
    elif change == 'missing_design': plan['inputs'].pop('temporal_initial_design')
    elif change in ('wrong_design','wrong_manifest','wrong_cohort','wrong_data_design'):
        key = {'wrong_design':'temporal_initial_design','wrong_manifest':'fold_manifest',
            'wrong_cohort':'temporal_cohort_binding','wrong_data_design':'temporal_data_binding_design'}[change]
        plan['inputs'][key]['sha256'] = '0'*64
    elif change == 'old_model': plan['model_function'] = 'native_h4_conservative_preference'
    elif change == 'geometry_rows': geometry['forward_rows'] = 70579
    elif change == 'tail': geometry['tail_rows'] = 79
    elif change == 'batch': geometry['batch_rows'] = 256
    elif change == 'float_geometry': geometry['batches'] = 364.0
    elif change == 'known_rows': metadata['known_rows'] += 1
    elif change == 'class_counts': metadata['class_counts'] = [15176,15959,29080]
    elif change == 'unknown_rows': metadata['unknown_rows'] = 0
    elif change == 'forward_rows': limits['forward_rows'] = 70579
    elif change == 'forwards': limits['NN_forwards'] += 1
    elif change == 'gathers': limits['provider_packet_gathers'] -= 1
    elif change == 'updates': limits['optimizer_updates'] = 1
    elif change == 'training': plan['training_authorized'] = True
    else:
        key = {'feature_loads':'feature_cache_payload_loads','parent_loads':'parent_target_archive_loads',
            'parent_fields':'parent_truth_fields_decoded','cached_loads':'cached_H4_archive_loads',
            'cached_fields':'cached_H4_arrays_decoded'}[change]
        limits[key] += 1
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_'):
        capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role='initial')
    assert events == ['metadata']


def test_temporal_initial_source_bridge_rejects_changed_opt_in_block(monkeypatch):
    import hashlib
    import subprocess
    g = capped_execution; repo = Path(__file__).resolve().parents[1]
    names = ('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh',
        'scripts/gx1_guarded_trainer_exec.sh')
    before = {n:hashlib.sha256(subprocess.check_output(
        ['git','show',g._FULL_DIRECTION_CUDA_SCIENTIFIC_BEFORE+':'+n],cwd=repo)).hexdigest() for n in names}
    original = Path.read_text
    def changed(path, *args, **kwargs):
        value = original(path,*args,**kwargs)
        if path == repo/names[0]:
            return value.replace('        forwards,rows,updates = 364,34926,0',
                '        forwards,rows,updates = 365,34926,0',1)
        return value
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_TEMPORAL_INITIAL_BRIDGE_INSERTION'):
        g.full_direction_cuda_scientific_source_bridge(before)


def _temporal_mechanics_guard_fixture(monkeypatch, role='warm', preflight=False):
    plan,bound,events,sha = _temporal_initial_guard_fixture(monkeypatch,role=role,preflight=preflight)
    root = str(capped_execution._FULL_DIRECTION_CUDA_PROBE_ROOT)
    plan['qualification_profile'] = 'h4_temporal_mechanics'
    plan['qualification_batch_order'] = [0,310]
    plan['inputs'].update(
        temporal_mechanics_design={'path':root+'/H4_TEMPORAL_MECHANICS_DESIGN_001.json',
            'sha256':'5082e9690852a644231c8d7a00fb7933715d436e0cba5d786f4143f6e52bd6ca'},
        factory_reference={'path':root+'/NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261204_002/FACTORY_REFERENCE.json',
            'sha256':'d397a0cb00f8b6a79ef65848ec0e08001a7f9376de25a69a1e7a0e39b9bda979'})
    plan['metadata'].update(
        model_contract={'contract_sha256':'d214b81d1fda6b13a72388053ad3c9ff70b1bdeec973a784579d17ea08593ccb'},
        temporal_mechanics_geometry={'batch_rows':96,'active_batches':311,'tail_rows':14,
            'qualification_batch_order':[0,310]})
    forwards,rows,updates = {'warm':(2,110,2),'cold':(1,14,1),'initial':(364,34926,0)}[role]
    plan['limits'].update(NN_forwards=forwards,provider_packet_gathers=forwards,forward_rows=rows,
        optimizer_updates=updates,backward_calls=updates)
    return plan,bound,events,sha


@pytest.mark.parametrize('role',['warm','cold'])
@pytest.mark.parametrize('preflight',[False,True])
def test_temporal_mechanics_exact_own_prefix_scope_keeps_role_resources(monkeypatch, role, preflight):
    plan,bound,events,sha = _temporal_mechanics_guard_fixture(monkeypatch,role,preflight)
    result = capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role=role)
    assert result['bound_metadata'] is bound and events == ['metadata','resources','power']
    assert (result['forward_limit'],result['forward_row_limit'],result['optimizer_update_limit']) == {
        'warm':(2,110,2),'cold':(1,14,1)}[role]
    assert result['training_authority_granted'] is result['optimizer_authority_granted'] is (not preflight)
    assert result['scientific_fit_authority_granted'] is result['main_fit_authority_granted'] is False
    assert plan['execution'] == capped_execution.full_direction_cuda_probe_execution()


def test_temporal_mechanics_profile_rejects_initial_role(monkeypatch):
    _,_,events,sha = _temporal_mechanics_guard_fixture(monkeypatch,role='initial')
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_TEMPORAL_'):
        capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role='initial')
    assert events == ['metadata']


@pytest.mark.parametrize('role',['warm','cold'])
@pytest.mark.parametrize('change',['missing_design','wrong_design','wrong_factory','wrong_contract',
    'old_initial_profile','missing_profile','missing_prefix_design','old_manifest','order','metadata_order',
    'batch','active_batches','old_tail','float_geometry','forwards','forward_rows','updates','cached_fields'])
def test_temporal_mechanics_rejects_unbound_or_old_prefix_replay(monkeypatch, role, change):
    plan,_,events,sha = _temporal_mechanics_guard_fixture(monkeypatch,role=role)
    inputs = plan['inputs']; metadata = plan['metadata']; limits = plan['limits']
    value = metadata['temporal_mechanics_geometry']
    if change == 'missing_design': inputs.pop('temporal_mechanics_design')
    elif change == 'wrong_design': inputs['temporal_mechanics_design']['sha256'] = '0'*64
    elif change == 'wrong_factory': inputs['factory_reference']['sha256'] = '0'*64
    elif change == 'wrong_contract': metadata['model_contract']['contract_sha256'] = '0'*64
    elif change == 'old_initial_profile': plan['qualification_profile'] = 'h4_temporal_initial'
    elif change == 'missing_profile': plan.pop('qualification_profile')
    elif change == 'missing_prefix_design': inputs.pop('temporal_initial_design')
    elif change == 'old_manifest': inputs['fold_manifest']['sha256'] = '0'*64
    elif change == 'order': plan['qualification_batch_order'] = [0,1]
    elif change == 'metadata_order': value['qualification_batch_order'] = [0,1]
    elif change == 'batch': value['batch_rows'] = 256
    elif change == 'active_batches': value['active_batches'] = 628
    elif change == 'old_tail': value['tail_rows'] = 23
    elif change == 'float_geometry': value['active_batches'] = 311.0
    elif change == 'forwards': limits['NN_forwards'] += 1
    elif change == 'forward_rows': limits['forward_rows'] = {'warm':119,'cold':23}[role]
    elif change == 'updates': limits['optimizer_updates'] += 1
    else: limits['cached_H4_arrays_decoded'] += 1
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_'):
        capped_execution.require_full_direction_cuda_qualification_execution(plan_sha256=sha,role=role)
    assert events == ['metadata']


def test_temporal_mechanics_source_bridge_rejects_changed_opt_in_block(monkeypatch):
    import hashlib
    import subprocess
    g = capped_execution; repo = Path(__file__).resolve().parents[1]
    names = ('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh',
        'scripts/gx1_guarded_trainer_exec.sh')
    before = {n:hashlib.sha256(subprocess.check_output(
        ['git','show',g._FULL_DIRECTION_CUDA_SCIENTIFIC_BEFORE+':'+n],cwd=repo)).hexdigest() for n in names}
    original = Path.read_text
    def changed(path, *args, **kwargs):
        value = original(path,*args,**kwargs)
        if path == repo/names[0]:
            return value.replace("        forwards,rows,updates = {'warm':(2,110,2),'cold':(1,14,1)}[role]",
                "        forwards,rows,updates = {'warm':(2,111,2),'cold':(1,14,1)}[role]",1)
        return value
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_TEMPORAL_MECHANICS_BRIDGE_INSERTION'):
        g.full_direction_cuda_scientific_source_bridge(before)


def test_temporal_scientific_guard_bridge_retains_qualified_prefix_mechanics():
    import hashlib,subprocess
    g=capped_execution;repo=Path(__file__).resolve().parents[1]
    names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')
    before={n:hashlib.sha256(subprocess.check_output(['git','show','ec2b3bf41:'+n],cwd=repo)).hexdigest()for n in names}
    proof=g.full_direction_cuda_temporal_scientific_source_bridge(before)
    assert proof['before_commit']=='ec2b3bf41864e1ac28fa511f9ac7840f52dbfcb0'
    assert proof['old_routes_preserved'] is proof['telemetry_wrapper_unchanged'] is proof['temporal_guard_fragments_exact'] is True
    assert all(proof['source_after_sha256'][n]==before[n]for n in names[1:])


@pytest.mark.parametrize('fault',['scope','counters','callsite','old_guard','shell','expected_sha'])
def test_temporal_scientific_guard_bridge_rejects_undeclared_changes(monkeypatch,fault):
    import hashlib,subprocess
    g=capped_execution;repo=Path(__file__).resolve().parents[1]
    names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')
    before={n:hashlib.sha256(subprocess.check_output(['git','show','ec2b3bf41:'+n],cwd=repo)).hexdigest()for n in names}
    original=Path.read_text
    def changed(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        if path==repo/names[0]:
            if fault=='scope':return value.replace("'known_rows':29774,'unknown_rows':5152", "'known_rows':29775,'unknown_rows':5152",1)
            if fault=='counters':return value.replace('required.update(NN_forwards=1722,provider_packet_gathers=1722','required.update(NN_forwards=1723,provider_packet_gathers=1722',1)
            if fault=='callsite':return value.replace("    temporal = p.get('scientific_profile') == 'h4_temporal_scientific'", "    temporal = True",1)
            if fault=='old_guard':return value.replace('GPU_MAX_CORE_TEMP_C\':75','GPU_MAX_CORE_TEMP_C\':76',1)
        if fault=='shell' and path==repo/names[1]:return value+'\n# undeclared shell change\n'
        return value
    monkeypatch.setattr(Path,'read_text',changed)
    if fault=='expected_sha':before[names[0]]='0'*64
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_TEMPORAL_SCI_BRIDGE_'):
        g.full_direction_cuda_temporal_scientific_source_bridge(before)


@pytest.mark.parametrize(("suffix", "signed_w", "nvml_w", "error"), [
    ("002", 160, 160, None),
    ("001", 160, 160, "WHOLE_H1_RECOVERY_EXACT_SIGNED_RESOURCE_SCOPE"),
    ("002", 200, 160, "SIGNED_EXACT_POWER"),
    ("002", 160, 200, "NVML_EXACT_POWER"),
])
def test_whole_h1_recovery_requires_exact_signed_and_nvml_160_w(
    monkeypatch, suffix, signed_w, nvml_w, error,
):
    import subprocess

    gpu = {"uuid": "GPU-12345678-1234-1234-1234-123456789abc"}
    plan = {
        "name": f"M5_PRICE_FACT_AUX0_WHOLE_H1_SCI_20261216_{suffix}",
        "role": "scientific", "routing": "whole_provider_H1_certified_S_only_v1",
        "scientific_fit_authorized": True, "TEST_authorized": False,
        "scope": {"TRAIN_only": True, "chronological_train_passes": 1},
        "execution": {"guard_limits": {"GPU_MAX_POWER_LIMIT_W": 160, "GPU_MAX_POWER_DRAW_W": 210}},
        "metadata": {"runtime": {"gpu": gpu}},
    }
    helper = Path(capped_execution.__file__).resolve().parents[2] / "scripts/gx1_host_telemetry_bridge_query.sh"
    for key, value in {
        "HOST_TELEMETRY_QUERY_PATH": str(helper), "HOST_TELEMETRY_TIMEOUT_SECONDS": "2",
        "HOST_TELEMETRY_URL": "http://synthetic.local", "HOST_TELEMETRY_CERT_PATH": "/tmp/synthetic-cert",
        "HOST_TELEMETRY_CERT_SHA256": "d" * 64, "HOST_TELEMETRY_GPU_UUID": gpu["uuid"],
        "GPU_MAX_POWER_LIMIT_W": "160", "GPU_MAX_POWER_DRAW_W": "210",
    }.items():
        monkeypatch.setenv("GX1_TRAINER_" + key, value)

    def query(command, **_kwargs):
        if command[0] == str(helper):
            assert command[-1] == "--host-resources"
            return f"40,60,120,{signed_w},1000,40,50,34359738368,21474836480,100,34359738368,false,false,false"
        assert command[0] == "nvidia-smi" and "--id=" + gpu["uuid"] in command
        return f"{gpu['uuid']}, {nvml_w}"

    monkeypatch.setattr(subprocess, "check_output", query)
    bound = {"plan_value": plan, "live_runtime": {"gpu": gpu}}
    if error:
        with pytest.raises(RuntimeError, match=error):
            capped_execution.require_whole_h1_scientific_recovery_power_proof(bound)
    else:
        proof = capped_execution.require_whole_h1_scientific_recovery_power_proof(bound)
        assert proof["target_power_limit_w"] == 160 and proof["exact_power_verified_before_NN"] is True
