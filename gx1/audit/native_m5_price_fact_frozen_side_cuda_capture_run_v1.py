"""Signed, one-use CUDA captures of the frozen AUX0 direction representation."""

import argparse
from dataclasses import dataclass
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

import numpy as np

from gx1.audit import native_m5_frozen_sequence_cuda_probe_run_v1 as guarded
from gx1.audit import native_m5_h1_linear_host_v1 as storage
from gx1.audit import native_m5_h1_m5_context_v1 as archives
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen
from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as centered_june
from gx1.audit import native_m5_price_fact_centered_up_cross_inputs_v1 as cross_june
from gx1.audit import native_m5_price_fact_centered_up_train_head_inputs_v1 as train_head
from gx1.audit import native_m5_price_fact_order_host_v1 as host

core, guards = guarded.core, guarded.guards
PREFIX = guarded.PREFIX
LIMITS = guarded.GUARD_LIMITS
PREFLIGHT_PASS = guarded.PREFLIGHT_PASS
CPU_NAME = "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_WITNESS_20261215_001"
B96 = frozen.contract.BATCH_ROWS
TRAIN_ROWS = 354550
JUNE_ROWS = frozen.contract.REGISTERED_ROWS
LATER_ROWS = 28335


@dataclass(frozen=True)
class Capture:
    name: str
    key: str
    full: bool
    limits: dict
    later: bool = False
    centered: bool = False
    cross: bool = False
    train_head: bool = False

    @property
    def root(self):
        return host.EVIDENCE / self.name

    def sidecar(self, suffix):
        return self.root.with_name(self.name + suffix)

    @property
    def plan(self):
        return self.sidecar("_PLAN.json")

    @property
    def preflight(self):
        return self.sidecar("_PREFLIGHT.json")

    @property
    def qualification(self):
        return self.sidecar("_SOURCE_QUALIFICATION.json")

    @property
    def runtime(self):
        return self.sidecar("_RUNTIME.json")

    @property
    def log(self):
        return self.sidecar("_RUN.log")

    @property
    def rows(self):
        if self.train_head:
            return {"train": TRAIN_ROWS}
        if self.centered or self.cross:
            return {"june": JUNE_ROWS}
        if self.later:
            return {"later": LATER_ROWS}
        return {"train": TRAIN_ROWS, "june": JUNE_ROWS} if self.full else {"witness": 6 * B96}

    @property
    def forwards(self):
        return sum((n+B96-1)//B96 for n in self.rows.values())

    @property
    def outputs(self):
        if self.train_head:
            return {"train": "FORECAST.npz"}
        if self.centered or self.cross:
            return {"june": "FORECAST.npz"}
        return {role: role.upper() + "_HIDDEN.npz" if self.full or self.later else "HIDDEN.npz" for role in self.rows}

    @property
    def predecessor(self):
        if self.train_head:
            return train_head.PREDECESSOR
        if self.cross:
            return cross_june.PREDECESSOR
        if self.centered:
            return centered_june.SCIENCE
        if self.later:
            return LATER_PREDECESSOR
        return GPU_REFS if self.full else CPU_REFS


WITNESS = Capture("M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_WITNESS_20261215_001",
                  "aux0_frozen_price_side_cuda_witness", False, LIMITS)
FULL = Capture("M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_FULL_20261215_001",
               "aux0_frozen_price_side_cuda_full_capture", True,
               {**LIMITS, "MAX_WALL_SECONDS": 2400, "MODEL_MAX_WALL_SECONDS": 2370})

LATER = Capture("M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_LATER_20261215_001",
                "aux0_frozen_price_side_cuda_later_capture", False, LIMITS, later=True)

CENTERED_JUNE = Capture(centered_june.CAPTURE, centered_june.CAPTURE.lower(), False, LIMITS, centered=True)
CROSS_JUNE = Capture(cross_june.CAPTURE, cross_june.CAPTURE.lower(), False, LIMITS, cross=True)
TRAIN_HEAD = Capture(train_head.CAPTURE, train_head.CAPTURE.lower(), False, LIMITS, train_head=True)

CPU_REFS = {
    "plan": {"path": str(host.EVIDENCE / (CPU_NAME + "_PLAN.json")),
             "sha256": "607feda8d0af2e2ac7c3c0a984d763ba8a817c1ccec5b2fa1f945c877a4c4692"},
    "terminal": {"path": str(host.EVIDENCE / CPU_NAME / "TERMINAL.json"),
                 "sha256": "e9244973f0b38fdd27e393574f5459bb025bced862afd22cdcb1fb0ee9ef5cd0"},
    "final": {"path": str(archives.archive_paths("FINAL", name=CPU_NAME)[2]),
              "sha256": "8b471f1a530794bc6d9984748c042ddf86e0323011c939067ef0deab04cd33a6"},
}


GPU_REFS = {
    "plan": {"path": str(WITNESS.plan),
             "sha256": "6ef0b726229f157b3251d32dd74e97064faeb91a4feb768acea7d6e181f23cf6"},
    "terminal": {"path": str(WITNESS.root / "TERMINAL.json"),
                 "sha256": "ca0fd28a3638fc0744d67fef509d314b70cd7f343f1499100ab85f2dd0203646"},
    "final": {"path": str(archives.archive_paths("FINAL", name=WITNESS.name)[2]),
              "sha256": "678688671989480585a90344a70813f8733daec05e3face7b8764142ad96e232"},
}


LATER_PREDECESSOR = {
    "plan": {"path": str(host.EVIDENCE / "M5_PRICE_FACT_AUX0_PERSISTENCE_OFFSET_JUNE_DEV_20261215_001_PLAN.json"),
             "sha256": "ff9361aa7113cac1c4b8bf5d7f9ebb9de67f38aa7eff8df3c1dac538eef248ce"},
    "terminal": {"path": str(host.EVIDENCE / "M5_PRICE_FACT_AUX0_PERSISTENCE_OFFSET_JUNE_DEV_20261215_001" / "TERMINAL.json"),
                 "sha256": "ca07f17d79394a91231cdb60188a579bebbc8ad24a7d4bfa72b3d4911190fe67"},
    "final": {"path": str(archives.archive_paths("FINAL", name="M5_PRICE_FACT_AUX0_PERSISTENCE_OFFSET_JUNE_DEV_20261215_001")[2]),
              "sha256": "2517892e248f88d62848abd270bcb44562e1aabc02db2af16f1a321ae43377e7"},
}
FULL_PARITY = {
    "plan": {"path": str(FULL.plan), "sha256": "5520953ae0d1397d28fad06678cfd2d5e50881648624ecef21045d660a676e10"},
    "terminal": {"path": str(FULL.root / "TERMINAL.json"),
                 "sha256": "b0f65b4f991a138013f764bbf20d50a3dfebe404bd708a72c904591d43513906"},
    "final": {"path": str(archives.archive_paths("FINAL", name=FULL.name)[2]),
              "sha256": "002298505b3675d74ee5d8dd7107db609fe1dc672baf7d4928cb1c4ecd836b5a"},
}
LATER_AXIS = {
    "later_axis_result": {
        "path": str(host.EVIDENCE / "M5_FULL_DAY_LATER_TARGETS_20261214_001" / "RESULT.json"),
        "sha256": "7b6042d95133bb7129b72818b42ee1b48326dd9c19b2297095645b2de4046281",
    },
    "later_axis_terminal": {
        "path": str(host.EVIDENCE / "M5_FULL_DAY_LATER_TARGETS_20261214_001" / "TERMINAL.json"),
        "sha256": "6f3ca338f248b5797e839fe9208595e7737059df3f4a3d7ba60c93a7594d15f3",
    },
}
LATER_AUX0_RESULT = {
    "path": str(host.EVIDENCE / "M5_PRICE_FACT_AUX0_SCI_20261212_005" / "RESULT.json"),
    "sha256": "ee1ca61783b78f89709bbc8555c6188a6d1206a9ffa89db3d6c598fa17fc9be3",
}

LATER_POSTBOOT = {
    "path": str(host.EVIDENCE / "GX1_OPERATOR_RESTART_20261215T175828Z" / "POSTBOOT.json"),
    "sha256": "4ab028c77a77aa2b3cb59791c99b62b372e81214c4191ab59ad3efc67f96fa80",
}


def require(ok, detail):
    if not ok:
        raise ValueError("AUX0_SIDE_CUDA_" + detail)


def source_refs(cpu, job=WITNESS):
    extra = (
        "gx1/audit/native_m5_price_fact_frozen_side_cuda_capture_run_v1.py",
        "gx1/audit/native_m5_price_fact_frozen_side_cuda_capture_v1.py",
        "gx1/audit/native_m5_frozen_sequence_cuda_probe_run_v1.py",
        "gx1/audit/native_m5_low_adverse_data_v1.py",
        "gx1/audit/native_future_state_training_v1.py",
        "gx1/audit/qualify_native_m5_full_gc_direction_v1.py",
        "scripts/gx1_guarded_trainer_exec.sh",
        "scripts/gx1_host_telemetry_bridge_query.sh",
        "tests/test_gx1_capped_run_contract.py",
    )
    if job.later:
        extra += (
            "gx1/audit/native_m5_price_fact_aux0_later_capture_work_v1.py",
            "gx1/audit/native_m5_frozen_sequence_cache_axes_v1.py",
            "tests/test_native_m5_price_fact_aux0_later_capture_work_v1.py",
            "scripts/gx1_capped_run.sh",
        )
    refs = {ref["path"]: host.file_ref(Path(ref["path"])) for ref in cpu["sources"]}
    require(all(refs[ref["path"]] == ref for ref in cpu["sources"]
                if Path(ref["path"]).is_relative_to(host.REPO / "gx1/models")
                or Path(ref["path"]).is_relative_to(host.REPO / "gx1/features")),
            "ORIGINAL_CPU_MODEL_AND_FEATURE_OWNERS")
    refs.update((str(host.REPO / path), host.file_ref(host.REPO / path)) for path in extra)
    return list(refs.values())


def later_plan_document(job):
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    cpu = host.read(CPU_REFS["plan"])
    terminal = host.read(FULL_PARITY["terminal"])
    parity = host.read(terminal["result"])
    predecessor = host.read(job.predecessor["terminal"])
    require(predecessor["status"] == terminal["status"] == "COMPLETE"
            and predecessor["plan"] == job.predecessor["plan"]
            and terminal["plan"] == parity["plan"] == FULL_PARITY["plan"]
            and all(row["test_data_used"] is False for row in (predecessor, terminal, parity))
            and terminal["source_unchanged"] is True
            and parity["measured"]["exact_archived_june_cuda_logits"] is True
            and parity["measured"]["exact_backbone_and_up_input_bytes"] is True, "EXACT_LATER_PARENT_PARITY")
    qref, runtime = host.file_ref(job.qualification), host.file_ref(job.runtime)
    q, live = host.read(qref), host.read(runtime)
    core.future_cuda_require_runtime(live)
    boot = host.read(LATER_POSTBOOT)
    require(boot["status"] == "PASS_NEW_PHYSICAL_BOOT_AND_IDLE" and host.advances(boot["before"], boot["after"])
            and all(boot["after"][key] == live[key] for key in ("physical_windows_boot_id", "wsl_boot_id")),
            "LATER_SAME_VERIFIED_BOOT")
    sources = source_refs(cpu, job)
    require(q["source_commit"] == live["source_commit"] == commit and q["real_payloads_opened"] is False
            and q["focused_tests_passed"] > 0 and q["signed_shell_route_tests_passed"] is True
            and q["sources"] == sources, "EXACT_CUDA_SOURCE_AND_RUNTIME")
    inputs = {key: cpu["inputs"][key] for key in
              ("aux0_plan", "aux0_checkpoint_receipt", "aux0_checkpoint", "feature_archive")}
    inputs.update(LATER_AXIS, aux0_result=LATER_AUX0_RESULT)
    scope = {"forwards": job.forwards, "rows": LATER_ROWS, "batch_rows": B96, "tail_rows": LATER_ROWS % B96,
             "lower_inclusive": "2026-01-01T00:00:00Z", "upper_exclusive": "2026-06-01T00:00:00Z",
             "month_maturity_minutes": 1440, "outcomes_allowed": False, "fit_authorized": False,
             "TEST_authorized": False, "captures": job.outputs}
    return {"name": job.name, "source_commit": commit, "source_qualification": qref, "sources": sources,
            "runtime_proof": runtime, "metadata": {"runtime": live}, "predecessor": job.predecessor,
            "reference_result": terminal["result"], "prior_parity": FULL_PARITY, "postboot": LATER_POSTBOOT,
            "inputs": inputs,
            "output_root": str(job.root), "output_names": list(job.outputs.values()), "scope": scope,
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": job.limits},
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}


def centered_june_source_refs():
    plan = host.read(centered_june.SCIENCE["plan"])
    current = {
        "gx1/audit/native_m5_price_fact_centered_up_june_inputs_v1.py",
        "gx1/audit/native_m5_price_fact_centered_up_june_capture_v1.py",
        "tests/test_native_m5_price_fact_centered_up_june_capture_v1.py",
        "gx1/audit/native_m5_price_fact_frozen_side_cuda_capture_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_cuda_probe_run_v1.py",
        "gx1/audit/native_m5_h1_linear_host_v1.py",
        "gx1/audit/native_m5_h1_m5_context_v1.py",
        "gx1/audit/native_m5_price_fact_order_host_v1.py",
    }
    live = {key: host.file_ref(host.REPO / key)
            for key in sorted(current | set(plan["source_owners"]))}
    require(all(live[key]["sha256"] == sha
                for key, sha in plan["source_owners"].items()
                if key.startswith(("gx1/models/", "gx1/features/"))), "UNCHANGED_SCI_FROZEN_MODEL_AND_FEATURE_CODE")
    return list(live.values())


def cross_june_source_refs():
    additional = ("gx1/audit/native_m5_price_fact_centered_up_cross_inputs_v1.py",
                  "gx1/audit/native_m5_price_fact_centered_up_cross_worker_v1.py",
                  "tests/test_native_m5_price_fact_centered_up_cross_worker_v1.py")
    return [*centered_june_source_refs(), *(host.file_ref(host.REPO / key) for key in additional)]


def train_head_source_refs():
    added = ("gx1/audit/native_m5_price_fact_centered_up_train_head_inputs_v1.py",
             "gx1/audit/native_m5_price_fact_centered_up_train_head_worker_v1.py",
             "tests/test_native_m5_price_fact_centered_up_train_head_worker_v1.py")
    return [*cross_june_source_refs(), *(host.file_ref(host.REPO / key) for key in added)]


def centered_june_plan_document(job):
    qref, runtime = host.file_ref(job.qualification), host.file_ref(job.runtime)
    q, live = host.read(qref), host.read(runtime)
    host.head_clear(q["source_commit"])
    core.future_cuda_require_runtime(live)
    if job.train_head:
        inputs, capture_metadata, parents, archived_runtime = train_head.capture_inputs()
        sources = train_head_source_refs()
    elif job.cross:
        inputs, capture_metadata, parents, archived_runtime = cross_june.capture_inputs()
        sources = cross_june_source_refs()
    else:
        inputs, parents, archived_runtime = centered_june.capture_inputs()
        capture_metadata = {}
        sources = centered_june_source_refs()
    require(q["sources"] == sources and q["source_commit"] == live["source_commit"]
            and q["real_payloads_opened"] is False and q["focused_tests_passed"] > 0
            and q["signed_shell_route_tests_passed"] is True
            and q["previous_terminal"] == job.predecessor["terminal"]
            and all(live[key] == archived_runtime[key] for key in ("gpu", "library_versions")), "EXACT_JUNE_SOURCE_AND_RUNTIME")
    plan = {"name": job.name, "source_commit": q["source_commit"], "source_qualification": qref,
            "sources": sources, "runtime_proof": runtime, "metadata": {"runtime": live},
            "predecessor": job.predecessor, "parents": parents, "inputs": inputs,
            "output_root": str(job.root), "output_names": list(job.outputs.values()),
            "scope": {"forwards": job.forwards, "batch_rows": B96, "rows": JUNE_ROWS, "tail_rows": JUNE_ROWS % B96,
                      "outcomes_allowed": False, "reused_development_only": True},
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": job.limits},
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}
    if job.train_head:
        plan["capture_metadata"] = capture_metadata
        plan["reference_runtime"] = archived_runtime
        plan["scope"] = {"rows": TRAIN_ROWS, "batch_rows": B96, "tail_rows": TRAIN_ROWS % B96,
                         "head_packets": job.forwards, "native_forwards": 0,
                         "full_width_affine_calls": 2 * job.forwards, "outcomes_allowed": False}
    elif job.cross:
        plan["capture_metadata"] = capture_metadata
    return plan


def plan_document(job=WITNESS):
    if job.centered or job.cross or job.train_head:
        return centered_june_plan_document(job)
    if job.later:
        return later_plan_document(job)
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    cpu = host.read(CPU_REFS["plan"])
    terminal = host.read(CPU_REFS["terminal"])
    result = host.read(terminal["result"])
    require(terminal["status"] == "COMPLETE" and terminal["test_data_used"] is False
            and terminal["plan"] == result["plan"] == CPU_REFS["plan"]
            and result["measured"]["exact_backbone_and_up_input_bytes"] is True
            and result["capture"]["array_headers"]["hidden"]["shape"] == [6 * B96, 128],
            "COMPLETE_EXACT_CPU_WITNESS")
    refset = job.predecessor
    witness = host.read(refset["terminal"])
    reference = host.read(witness["result"])
    require(witness["status"] == "COMPLETE" and witness["test_data_used"] is False
            and witness["plan"] == reference["plan"] == refset["plan"]
            and reference["capture"]["array_headers"]["hidden"]["shape"] == [6 * B96, 128],
            "EXACT_CAPTURE_PREDECESSOR")
    if job.full:
        require(reference["measured"]["exact_archived_june_cuda_logits"] is True
                and witness["source_unchanged"] is True, "SIGNED_PREDECESSOR_PARITY")
    qref, runtime = host.file_ref(job.qualification), host.file_ref(job.runtime)
    q, live = host.read(qref), host.read(runtime)
    core.future_cuda_require_runtime(live)
    sources = source_refs(cpu)
    require(q["source_commit"] == live["source_commit"] == commit and q["real_payloads_opened"] is False
            and q["focused_tests_passed"] > 0 and q["signed_shell_route_tests_passed"] is True
            and q["sources"] == sources, "EXACT_CUDA_SOURCE_AND_RUNTIME")
    scope = {"forwards": job.forwards, "rows": sum(job.rows.values()), "full": job.full,
             "cohort_rows": job.rows, "cohort_tail_rows": {key: n % B96 for key, n in job.rows.items()},
             "train_panel_batches": cpu["scope"]["train_panel_batches"], "parity_june_batches": [0],
             "june_outcomes_allowed": False, "fit_authorized": False, "TEST_authorized": False,
             "captures": job.outputs, "capture_order": ["june", "train"] if job.full else ["witness"]}
    return {"name": job.name, "source_commit": commit, "source_qualification": qref, "sources": sources,
            "runtime_proof": runtime, "metadata": {"runtime": live}, "predecessor": refset,
            "reference_result": witness["result"],
            "inputs": {**cpu["inputs"], "reference_capture": reference["capture"]["arrays"]},
            "output_root": str(job.root), "output_names": list(job.outputs.values()), "scope": scope,
            "execution": {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": job.limits},
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}


def policy_binding(policy, binding, *, active, job=WITNESS):
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = work[job.key]
    require(lane == policy[job.key] and lane["plan"] == binding
            and lane["state"] == ("ACTIVE" if active else "PREPARED") and lane["execution_authorized"] is active
            and all(policy.get(key) is False for key in (*host.FLAGS, "tf32_allowed"))
            and lane["training_authorized"] is lane["research_fit_authorized"] is lane["TEST_authorized"]
            is work["TEST_authorized"] is False and type(lane["remaining_invocations"]) is int
            and lane["remaining_invocations"] == 1 and current["latest_terminal"] == job.predecessor["terminal"],
            "EXACT_ONE_USE_POLICY")
    require(all(node["prepared_plan"] == (None if active else binding)
                and node["active_plan"] == (binding if active else None)
                and node["active_stage"] == (job.key if active else None) for node in (current, work)), "EXACT_STAGE_OWNERS")
    return lane


def validate_route(binding, preflight, job):
    args = ["--plan-json", str(job.plan), "--plan-sha256", binding["sha256"]]
    if preflight:
        args.append("--preflight")
    expected = {PREFIX: "true", PREFIX + "_PLAN_JSON": str(job.plan), PREFIX + "_PLAN_SHA256": binding["sha256"],
                "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false", "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
                "GX1_POWER_BENCHMARK_SCOPE_SHA256": ""}
    expected.update({"GX1_TRAINER_" + key: str(value) for key, value in job.limits.items()})
    require(sys.argv[1:] == args and all(os.environ.get(key) == value for key, value in expected.items())
            and all(key in expected or value in ("", "false")
                    for key, value in os.environ.items() if key.startswith("GX1_NATIVE_")), "EXACT_GUARDED_ROUTE")


def monitor_path(raw, job=WITNESS):
    path = Path(raw)
    require(path.parent == host.EVIDENCE and re.fullmatch(r"\." + re.escape(job.name) + r"\.guard\.[A-Za-z0-9]+\.log", path.name)
            and path.is_file() and not path.is_symlink() and path.resolve() == path, "EXACT_SIGNED_MONITOR")
    return path


def compare_capture(arrays, cpu_ref, cpu_headers, *, exact=False):
    require(host.file_ref(Path(cpu_ref["path"])) == cpu_ref, "BOUND_CPU_CAPTURE")
    with np.load(cpu_ref["path"], allow_pickle=False) as cpu:
        require(set(arrays) == set(cpu.files) == {"issue_ns", "source_rows", "hidden"}
                and all(arrays[key].dtype == cpu[key].dtype == np.int64
                        and np.array_equal(arrays[key], cpu[key]) for key in ("issue_ns", "source_rows")),
                "EXACT_CPU_CUDA_AXES")
        matrix = arrays["hidden"]
        reference = cpu["hidden"]
        require(matrix.shape == reference.shape == tuple(cpu_headers["hidden"]["shape"])
                and matrix.dtype == reference.dtype == np.float32
                and np.isfinite(matrix).all() and np.isfinite(reference).all(), "MATCHED_FINITE_HIDDEN")
        if exact:
            require(np.array_equal(matrix.view(np.uint32), reference.view(np.uint32)), "BITWISE_GPU_WITNESS_REPLAY")
        return float(np.max(np.abs(matrix.astype(np.float64) - reference)))


def comparable_packets(cohorts, train_panels):
    names = ("issue_ns", "source_rows", "hidden")
    slices = [slice(panel["start"], panel["stop"]) for panel in train_panels]
    return {key: np.concatenate([*(cohorts["train"][key][take] for take in slices),
                                  cohorts["june"][key][:B96]]) for key in names}


def _forbid_update(*args, **kwargs):
    raise RuntimeError("AUX0_SIDE_CUDA_CAPTURE_IS_READ_ONLY")


def run(binding, preflight, job=WITNESS):
    import torch

    from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_v1 as worker
    if job.later:
        from gx1.audit import native_m5_price_fact_aux0_later_capture_work_v1 as worker
    elif job.centered:
        from gx1.audit import native_m5_price_fact_centered_up_june_capture_v1 as worker
    elif job.cross:
        from gx1.audit import native_m5_price_fact_centered_up_cross_worker_v1 as worker
    elif job.train_head:
        from gx1.audit import native_m5_price_fact_centered_up_train_head_worker_v1 as worker
    from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz

    require(not FIREWALL["denied_attempts"] and sys.dont_write_bytecode
            and Path(sys.executable).absolute() == host.REPO / ".venv/bin/python"
            and Path(sys.argv[0]).resolve() == Path(__file__).resolve(), "EXACT_CUDA_EXECUTABLE")
    validate_route(binding, preflight, job)
    cap = guards.require_guarded_cuda_trainer_execution()
    monitor = monitor_path(os.environ["GX1_TRAINER_GUARD_LOG_PATH"], job)
    plan = host.read(binding, job.plan)
    require(plan == plan_document(job) and not job.root.exists() and not job.root.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(host.read(policy_ref), binding, active=not preflight, job=job)
    archives.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=job.name)
    reference = job.predecessor
    if job.train_head:
        train_head.capture_inputs()
    elif job.cross:
        cross_june.capture_inputs()
    elif job.centered:
        centered_june.capture_inputs()
    elif job.later:
        # Verify immutable receipt metadata only. The archived June and TRAIN binaries stay closed.
        host.read(reference["final"])
        host.read(FULL_PARITY["final"])
    else:
        archives.archive_verified(reference["final"], reference["plan"], "FINAL",
                                  name=WITNESS.name if job.full else CPU_NAME)
    guard = frozen._price_fact_dev_payload_guard(plan)
    inputs = {key: value for key, value in plan["inputs"].items() if key != "reference_capture"}
    prepared = (worker.prepare(inputs, plan["capture_metadata"]) if job.cross or job.train_head
                else worker.prepare(inputs))
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    if job.train_head:
        archived_runtime = plan["reference_runtime"]
    elif job.centered or job.cross:
        archived_runtime = host.read(inputs["scientific_plan"])["metadata"]["runtime"]
    elif job.later:
        archived_runtime = host.read(plan["reference_result"])["runtime"]
    else:
        archived_runtime = prepared["restore_plan"]["metadata"]["runtime"]
    require(all(live[key] == archived_runtime[key] for key in ("gpu", "library_versions")),
            "MATCHED_ARCHIVED_JUNE_NUMERICAL_RUNTIME")
    power_scope = {"plan_value": plan, "live_runtime": live}
    initial_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
    cap = {**cap, "guard_log_path": str(monitor), "power_proof_before": initial_power}
    require(not guard["physical_payload_opens"] and not guard["denied_attempts"], "NO_BINARY_PREFLIGHT")
    if preflight:
        return host.publish(job.preflight, {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap})
    proof = host.read(lane["preflight"], job.preflight)
    require(proof["status"] == PREFLIGHT_PASS and proof["plan"] == binding, "EXACT_PREFLIGHT")
    job.root.mkdir()
    claim = host.publish(job.root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                               "remaining_invocations": 0, "observed_utc": host.stamp()})
    work_unit = "head packets" if job.train_head else "forwards"
    print(f"Signed AUX0 CUDA capture claimed, {job.forwards} {work_unit}", flush=True)
    start = time.monotonic()

    def timeout(_signum, _frame):
        raise TimeoutError("AUX0_CUDA_CAPTURE_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(job.limits["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        with patch.object(torch.optim.Optimizer, "__init__", _forbid_update), \
             patch.object(torch, "save", _forbid_update), \
             patch.object(torch.autograd, "backward", _forbid_update), \
             patch.object(torch.autograd, "grad", _forbid_update), \
             patch.object(torch.Tensor, "backward", _forbid_update):
            if job.train_head:
                measured, arrays = worker.capture(inputs, plan["capture_metadata"], runtime=live)
                cohorts = {"train": arrays}
            elif job.cross:
                measured, arrays = worker.capture(inputs, plan["capture_metadata"], runtime=live)
                cohorts = {"june": arrays}
            elif job.later or job.centered:
                measured, arrays = worker.capture(inputs, runtime=live)
                cohorts = {"june" if job.centered else "later": arrays}
            elif job.full:
                measured, cohorts = worker.capture_full(inputs, runtime=live)
            else:
                measured, arrays = worker.capture(inputs, runtime=live)
                cohorts = {"witness": arrays}
        if job.train_head:
            counts = measured["counts"]
            require(counts["NN_forwards"] == counts["forward_rows"] == 0
                    and counts["head_replay_rows"] == measured["rows"] == TRAIN_ROWS
                    and counts["full_width_affine_calls"] == 2 * measured["packets"] == 2 * job.forwards
                    and measured["tail_rows"] == TRAIN_ROWS % B96 and measured["batch_rows"] == B96
                    and measured["runtime_state_preserved"] is measured["diagonal_order_and_ties_preserved"]
                    is measured["sci005_arm_uses_archived_logits"] is True and measured["test_data_used"] is False
                    and set(arrays) == {"issue_ns", "source_rows", "sci_head_sci_hidden", "centered_head_sci_hidden"}
                    and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                           "score_calls", "target_arrays_decoded")),
                    "EXACT_FROZEN_TRAIN_HEAD_REPLAY")
            difference = None
        elif job.cross:
            counts = measured["counts"]
            require(counts["NN_forwards"] == counts["provider_packet_gathers"] == job.forwards
                    and counts["forward_rows"] == measured["rows"] == JUNE_ROWS
                    and measured["tail_rows"] == JUNE_ROWS % B96 and measured["batch_rows"] == B96
                    and measured["frozen_state_preserved"] is measured["diagonal_order_and_ties_preserved"]
                    is measured["quiet_preserved"] is True and measured["test_data_used"] is False
                    and set(arrays) == {"issue_ns", "source_rows", "sci_head_sci_hidden", "sci_head_centered_hidden",
                                        "centered_head_sci_hidden", "centered_head_centered_hidden"}
                    and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                           "score_calls", "target_arrays_decoded", "june_outcome_arrays_decoded")),
                    "EXACT_CROSSED_JUNE_CAPTURE")
            difference = None
        elif job.centered:
            counts = measured["counts"]
            require(counts["NN_forwards"] == counts["provider_packet_gathers"] == job.forwards
                    and counts["forward_rows"] == measured["rows"] == JUNE_ROWS
                    and measured["tail_rows"] == JUNE_ROWS % B96 and measured["batch_rows"] == B96
                    and measured["frozen_state_preserved"] is measured["QUIET_logits_captured"] is True
                    and measured["test_data_used"] is False and measured["prediction_array_count"] == len(arrays) == 16
                    and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                           "score_calls", "target_arrays_decoded", "june_outcome_arrays_decoded")),
                    "EXACT_CENTERED_JUNE_CAPTURE")
            difference = None
        elif job.later:
            counts = measured["counts"]
            require(counts["NN_forwards"] == counts["provider_packet_gathers"] == job.forwards
                    and counts["forward_rows"] == measured["rows"] == LATER_ROWS
                    and measured["tail_rows"] == LATER_ROWS % B96 and measured["batch_rows"] == B96
                    and measured["exact_backbone_and_up_input_bytes"] is measured["same_forward_original_price_logits"]
                    is measured["cuda_initialized"] is True and measured["test_data_used"] is False
                    and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                           "target_arrays_decoded", "june_outcome_arrays_decoded"))
                    and arrays["hidden"].shape == (LATER_ROWS, 128)
                    and all(arrays[key].shape == (LATER_ROWS, len(worker.PRICE_FACT_HORIZONS))
                            for key in worker.PRICE_LOGITS), "EXACT_LATER_CAPTURE_WORK")
            difference = None
        else:
            counts = measured["counts"]
            require(counts["NN_forwards"] == counts["provider_packet_gathers"] == job.forwards
                    and counts["forward_rows"] == sum(job.rows.values()) and measured["exact_backbone_and_up_input_bytes"] is True
                    and all(measured[key] == 0 for key in ("updates", "optimizer_constructions", "fit_calls",
                                                           "june_outcome_arrays_decoded"))
                    and measured["exact_archived_june_cuda_logits"] is measured["cuda_initialized"] is True
                    and measured["test_data_used"] is False and set(cohorts) == set(job.rows)
                    and all(len(cohorts[key]["hidden"]) == n for key, n in job.rows.items()), "EXACT_CAPTURE_WORK")
            if job.full:
                require(measured["june_archive_logits_checked_rows"] == JUNE_ROWS
                        and all(measured["cohorts"][role]["rows"] == rows
                                and measured["cohorts"][role]["tail_rows"] == rows % B96
                                for role, rows in job.rows.items()), "ALL_MATURE_AXES_AND_JUNE_PARITY")
            reference_result = host.read(plan["reference_result"])
            packets = comparable_packets(cohorts, plan["scope"]["train_panel_batches"]) if job.full else cohorts["witness"]
            difference = compare_capture(packets, plan["inputs"]["reference_capture"],
                                         reference_result["capture"]["array_headers"], exact=job.full)
        published = {key: _publish_direction_path_npz(job.root, name, cohorts[key])
                     for key, name in job.outputs.items()}
        capture = published if job.full else published[next(iter(job.outputs))]
        # Audit hooks stay installed through runtime exit. The binary set is closed after capture.
        guard["enabled"] = False
        end_power = guards._native_ta_accuracy_bias_evaluation_power_proof(power_scope)
        expected_opens = {plan["inputs"][key]["path"] for key in worker.PAYLOAD_KEYS}
        if not (job.later or job.centered or job.cross or job.train_head):
            expected_opens.add(plan["inputs"]["reference_capture"]["path"])
        expected_opens.update(str(job.root / name) for name in job.outputs.values())
        require(core.physical_windows_boot_id() == live["physical_windows_boot_id"]
                and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == live["wsl_boot_id"]
                and not FIREWALL["denied_attempts"] and not guard["denied_attempts"]
                and set(guard["physical_payload_opens"]) == expected_opens and host.file_ref(host.POLICY) == policy_ref
                and host.file_ref(job.plan) == binding and plan == plan_document(job), "SIGNED_SOURCE_PAYLOAD_RUNTIME_BOOKENDS")
        result = host.publish(job.root / "RESULT.json", {"plan": binding, "claim": claim, "capture": capture,
                              "measured": measured, "max_abs_reference_hidden_difference": difference,
                              "reference": ("archived_SCI005_TRAIN_native_M5_representation" if job.train_head
                                            else "archived_SCI005_and_centered_June_diagonal_rank_ties" if job.cross
                                            else "archived_SCI005_June_axes_only" if job.centered
                                            else "archived_CUDA_parity_metadata" if job.later
                                            else "CUDA_witness" if job.full else "CPU_witness"),
                              "power_proof_before": initial_power, "power_proof_after": end_power,
                              "payload_guard": guard, "runtime": live, "test_data_used": False,
                              "job_seconds": time.monotonic() - start})
        terminal = {"exit_code": 0, "status": "COMPLETE", "plan": binding, "claim": claim, "result": result,
                    "remaining_invocations": 0, "relaunch_allowed": False, "test_data_used": False,
                    "source_unchanged": True}
    except BaseException as exc:
        guard["enabled"] = False
        host.publish(job.root / "TERMINAL.json", {"exit_code": 1, "status": "FAILED_CONSUMED", "plan": binding,
                     "claim": claim, "result": None, "remaining_invocations": 0, "relaunch_allowed": False,
                     "test_data_used": False, "error_type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(job.root / "TERMINAL.json", terminal)


def archive_phase(binding, label, job=WITNESS):
    host.capped()
    plan = host.read(binding, job.plan)
    require(plan == plan_document(job), "EXACT_ARCHIVE_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(host.read(policy_ref), binding, active=label == "FINAL", job=job)
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"]]
        if job.centered or job.cross or job.train_head:
            refs.extend(plan["parents"])
        else:
            refs.extend([*job.predecessor.values(), plan["reference_result"]])
            if job.later:
                refs.extend([*FULL_PARITY.values(), *LATER_AXIS.values(), LATER_AUX0_RESULT, LATER_POSTBOOT])
    else:
        require(label == "FINAL", "ARCHIVE_LABEL")
        term_ref = host.file_ref(job.root / "TERMINAL.json")
        term = host.read(term_ref)
        claim = host.read(term["claim"])
        require(term["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                and term["test_data_used"] is False and term["status"] in ("COMPLETE", "FAILED_CONSUMED"),
                "EXACT_ARCHIVE_TERMINAL")
        monitor = monitor_path(claim["execution"]["guard_log_path"], job)
        guarded.monitor_exit(monitor, term["status"] == "COMPLETE")
        refs = [binding, term_ref, term["claim"], policy_ref, lane["preflight"], lane["SOURCE_backup"],
                host.file_ref(job.log), host.file_ref(monitor)]
        if term["status"] == "COMPLETE":
            capture = host.read(term["result"])["capture"]
            refs.append(term["result"])
            refs.extend(value["arrays"] for value in (capture.values() if job.full else (capture,)))
    members = {host.typed(ref): ref for ref in refs}
    require(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return storage.write_local_archive(job.name, job.key, label, binding, members, archives.archive_paths(label, name=job.name))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    jobs = {job.plan: job for job in (WITNESS, FULL, LATER, CENTERED_JUNE, CROSS_JUNE, TRAIN_HEAD)}
    require(args.plan_json in jobs and re.fullmatch("[0-9a-f]{64}", args.plan_sha256), "EXACT_PLAN")
    job = jobs[args.plan_json]
    print(run({"path": str(job.plan), "sha256": args.plan_sha256}, args.preflight, job), flush=True)


if __name__ == "__main__":
    main()
