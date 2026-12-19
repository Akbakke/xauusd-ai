"""Exact monitored, read-only CUDA route for the single first-passage forward."""

import os
from pathlib import Path
import re
import signal
import sys
import time
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_first_passage_sequence_forward_v1 as f

h, need, cuda, diag = f.h, f.need, f.cuda, f.a.diag
KEY = f.NAME.lower()
DRY = h.EVIDENCE / (f.NAME + "_CUDA_PREFLIGHT.json")


def validate_route(ref, preflight, env, args):
    expected = ["--plan-json", str(f.PLAN), "--plan-sha256", ref["sha256"]] + (
        ["--preflight"] if preflight else []
    )
    need(args == expected and ref["path"] == str(f.PLAN), "FORWARD_ARGS")
    prefix = cuda.PREFIX
    required = {
        prefix: "true",
        prefix + "_PLAN_JSON": str(f.PLAN),
        prefix + "_PLAN_SHA256": ref["sha256"],
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    required.update({"GX1_TRAINER_" + k: str(v) for k, v in cuda.GUARD_LIMITS.items()})
    need(
        all(env.get(k) == v for k, v in required.items())
        and all(
            k in required or v in ("", "false")
            for k, v in env.items()
            if k.startswith("GX1_NATIVE_")
        ),
        "FORWARD_ROUTE",
    )


def monitor(name):
    path = Path(name)
    need(
        path.parent == h.EVIDENCE
        and re.fullmatch(
            r"\." + re.escape(f.NAME) + r"\.guard\.[A-Za-z0-9]+\.log", path.name
        )
        and path.is_file()
        and path.resolve() == path
        and not path.is_symlink(),
        "FORWARD_MONITOR",
    )
    return path


def run(ref, dry):
    need(
        sys.dont_write_bytecode
        and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python"
        and Path(sys.argv[0]).resolve() == Path(__file__).resolve(),
        "FORWARD_CLI",
    )
    validate_route(ref, dry, os.environ, sys.argv[1:])
    cap = cuda.guards.require_guarded_cuda_trainer_execution()
    log = monitor(os.environ["GX1_TRAINER_GUARD_LOG_PATH"])
    p = h.read(ref, f.PLAN)
    guard = diag.data.frozen._price_fact_dev_payload_guard(p)
    need(
        p == f.plan() and not f.ROOT.exists() and not f.ROOT.is_symlink(),
        "FORWARD_FRESH",
    )
    policy, lane = diag.policy(ref, not dry, key=KEY, root=f.ROOT, parent=f.PARENT)
    src = h.file_ref(diag.context.archive_paths("SOURCE", name=f.NAME)[2])
    diag.context.archive_verified(src, ref, "SOURCE", name=f.NAME)
    live = cuda.core.collect_future_cuda_runtime_metadata()
    cuda.core.future_cuda_runtime_matches(p["metadata"]["runtime"], live)
    scope = {"plan_value": p, "live_runtime": live}
    proof = cuda.guards._native_ta_accuracy_bias_evaluation_power_proof
    execution = dict(cap, guard_log_path=str(log), power_proof_before=proof(scope))
    need(
        not guard["physical_payload_opens"]
        and not guard["denied_attempts"]
        and not FIREWALL["denied_attempts"],
        "FORWARD_NO_PAYLOAD",
    )
    if dry:
        return h.publish(
            DRY,
            dict(
                status=cuda.PREFLIGHT_PASS,
                plan=ref,
                execution=execution,
                source_archive=src,
            ),
        )
    dr = h.file_ref(DRY)
    checked = h.read(dr)
    need(
        checked["plan"] == ref
        and checked["status"] == cuda.PREFLIGHT_PASS
        and checked["source_archive"] == lane["source_archive"] == src
        and h.read(lane["preflight"])
        == dict(
            status="READY", plan=ref, physical_payload_opens={}, test_data_used=False
        ),
        "FORWARD_SOURCE",
    )
    cuda.monitor_exit(monitor(checked["execution"]["guard_log_path"]), True)
    f.ROOT.mkdir()
    claim = h.publish(
        f.ROOT / "CLAIM.json",
        dict(
            plan=ref,
            policy=policy,
            execution=execution,
            source_archive=src,
            cuda_preflight=dr,
            remaining_invocations=0,
            TEST_authorized=False,
        ),
    )
    start = time.monotonic()
    base = dict(
        plan=ref,
        claim=claim,
        remaining_invocations=0,
        relaunch_allowed=False,
        test_data_used=False,
    )

    def timeout(*_):
        raise TimeoutError("FORWARD_TIME")

    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(cuda.GUARD_LIMITS["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        out = f.measure(p, guard)
        guard["enabled"] = False
        end = proof(scope)
        need(
            cuda.core.physical_windows_boot_id() == live["physical_windows_boot_id"]
            and Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            == live["wsl_boot_id"]
            and h.file_ref(h.POLICY) == policy
            and p == f.plan()
            and not guard["denied_attempts"]
            and not FIREWALL["denied_attempts"]
            and set(guard["physical_payload_opens"])
            == {v["path"] for v in p["inputs"].values()},
            "FORWARD_BOOKEND",
        )
        result = h.publish(
            f.ROOT / "RESULT.json",
            dict(
                out,
                plan=ref,
                claim=claim,
                payload=guard,
                source_unchanged=True,
                power_proof_after=end,
            ),
        )
    except BaseException as exc:
        h.publish(
            f.ROOT / "TERMINAL.json",
            dict(
                base,
                status="ABORTED",
                exit_code=1,
                failure=str(exc),
                wall_seconds=time.monotonic() - start,
            ),
        )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return h.publish(
        f.ROOT / "TERMINAL.json",
        dict(
            base,
            status="COMPLETE",
            exit_code=0,
            result=result,
            source_unchanged=True,
            wall_seconds=time.monotonic() - start,
        ),
    )


def finalize(ref):
    h.capped()
    term = h.file_ref(f.ROOT / "TERMINAL.json")
    t = h.read(term)
    claim = h.read(t["claim"], f.ROOT / "CLAIM.json")
    need(
        t["plan"] == claim["plan"] == ref
        and h.read(ref) == f.plan()
        and t["remaining_invocations"] == 0
        and t["test_data_used"] is False
        and claim["policy"] == h.file_ref(h.POLICY),
        "FORWARD_TERMINAL",
    )
    refs = [
        ref,
        term,
        t["claim"],
        claim["policy"],
        claim["cuda_preflight"],
        claim["source_archive"],
        h.file_ref(h.EVIDENCE / (f.NAME + "_RUN.log")),
    ]
    for record in (claim, h.read(claim["cuda_preflight"])):
        log = monitor(record["execution"]["guard_log_path"])
        cuda.monitor_exit(log, record is not claim or t["status"] == "COMPLETE")
        refs.append(h.file_ref(log))
    if t["status"] == "COMPLETE":
        need(
            t["exit_code"] == 0
            and h.read(t["result"], f.ROOT / "RESULT.json")["full_train_forward"],
            "FORWARD_COMPLETE",
        )
        refs.append(t["result"])
    return diag.bundle("FINAL", ref, refs, name=f.NAME)


if __name__ == "__main__":
    binding = h.file_ref(f.PLAN)
    if sys.argv[1:] == ["final"]:
        print(finalize(binding))
    else:
        print(run(binding, sys.argv[-1] == "--preflight"), flush=True)
