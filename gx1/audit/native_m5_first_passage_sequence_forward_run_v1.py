"""Exact monitored, read-only CUDA route for frozen first-passage measurements."""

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
from gx1.audit import native_m5_passage_diagnosis_v1 as d
from gx1.audit import native_m5_passage_gradient_v1 as grad
from gx1.audit import native_m5_passage_side_primary_v1 as primary
from gx1.audit import native_m5_passage_adamw_v1 as adam
from gx1.audit import native_m5_passage_readout_v1 as head
from gx1.audit import native_m5_passage_early_v1 as early
from gx1.audit import native_m5_passage_hit_time_v1 as hit_time
from gx1.audit import native_m5_passage_cross_v1 as cross
from gx1.audit import native_m5_passage_rank_v1 as rank
from gx1.audit import native_m5_passage_conditional_initial_v1 as conditional
from gx1.audit import native_m5_passage_conditional_batches_v1 as batches
from gx1.audit import native_m5_passage_interleave_v1 as interleave
from gx1.audit import native_m5_passage_distance_v1 as distance
from gx1.audit import native_m5_passage_compact_blocks_v1 as blocks
from gx1.audit import native_m5_passage_compact_m5_v1 as drift
from gx1.audit import native_m5_passage_compact_d1_v1 as daily
from gx1.audit import native_m5_passage_compact_timing_v1 as timing
from gx1.audit import native_m5_passage_closed_signs_v1 as signs
from gx1.audit import native_m5_passage_schedule_coverage_v1 as coverage
from gx1.audit import native_m5_passage_monthly_side_v1 as monthly
from gx1.audit import native_m5_passage_sign_offsets_v1 as offsets
from gx1.audit import native_m5_passage_purged_side_v1 as purged
from gx1.audit import native_m5_passage_past_rank_v1 as past
from gx1.audit import native_m5_passage_hidden_center_v1 as center
from gx1.audit import native_m5_passage_close_agreement_v1 as agreement
from gx1.audit import native_m5_passage_lead_coverage_v1 as leads
from gx1.audit import native_m5_passage_opposite_v1 as opposite
from gx1.audit import native_m5_passage_ordered_check_v1 as ordered_check
from gx1.audit import native_m5_passage_solo_rank_v1 as solo_rank
from gx1.audit import native_m5_passage_path_context_v1 as path_context
from gx1.audit import native_m5_passage_path_history_v1 as path_history
from gx1.audit import native_m5_passage_swing_v1 as swing
from gx1.audit import native_m5_passage_prefix_forward_v1 as prefix_forward
from gx1.audit import native_m5_passage_timing_adamw_v1 as timing_adamw
from gx1.audit import native_m5_passage_pair_scale_v1 as pair_scale
from gx1.audit import native_m5_passage_side_anchor_v1 as side_anchor
from gx1.audit import native_m5_passage_close_windows_v1 as close_windows
from gx1.audit import native_m5_passage_close_sign_v1 as close_sign
from gx1.audit import native_m5_passage_close_activity_v1 as close_activity
from gx1.audit import native_m5_passage_after_ten_v1 as after_ten
from gx1.audit import native_m5_passage_recent_v1 as recent
from gx1.audit import native_m5_passage_pair_rank_v1 as pair_rank
from gx1.audit import native_m5_post_hit_run_v1 as post_hit_initial
from gx1.audit import native_m5_post_hit_score_v1 as post_hit_score
from gx1.audit import native_m5_post_hit_level_v1 as post_hit_level
from gx1.audit import native_m5_post_hit_context_v1 as post_hit_context
from gx1.audit import native_m5_post_hit_strength_v1 as post_hit_strength
from gx1.audit import native_m5_post_hit_bias_v1 as post_hit_bias
from gx1.audit import native_m5_post_hit_regime_v1 as post_hit_regime
from gx1.audit import native_m5_post_hit_di_v1 as post_hit_di
from gx1.audit import native_m5_post_hit_di_rank_v1 as post_hit_di_rank
from gx1.audit import native_m5_post_hit_drscore_v1 as post_hit_drscore
from gx1.audit import native_m5_post_hit_years_v1 as post_hit_years
from gx1.audit import native_m5_post_hit_swap_v1 as post_hit_swap
from gx1.audit import native_m5_post_hit_walk_v1 as post_hit_walk
from gx1.audit import native_m5_post_hit_recenter_v1 as post_hit_recenter
from gx1.audit import native_m5_post_hit_path_side_v1 as post_hit_path_side
from gx1.audit import native_m5_post_hit_turn_side_v1 as post_hit_turn_side
from gx1.audit import native_m5_post_hit_tsscore_v1 as post_hit_tsscore
from gx1.audit import native_m5_post_hit_di_magnitude_v1 as post_hit_di_magnitude
from gx1.audit import native_m5_post_hit_di_blend_v1 as post_hit_di_blend
from gx1.audit import native_m5_post_hit_di_scale_v1 as post_hit_di_scale
from gx1.audit import native_m5_post_hit_lead_grad_v1 as post_hit_lead_grad
from gx1.audit import native_m5_post_hit_transfer_v1 as post_hit_transfer
from gx1.audit import native_m5_post_hit_shift_v1 as post_hit_shift
from gx1.audit import native_m5_post_hit_prefix_initial_v1 as post_hit_prefix_initial
from gx1.audit import native_m5_post_hit_h22_initial_v1 as post_hit_h22_initial
from gx1.audit import native_m5_post_hit_fold_initial_v1 as post_hit_f23_initial
from gx1.audit import native_m5_post_hit_f24_initial_v1 as post_hit_f24_initial
from gx1.audit import native_m5_post_hit_spread_initial_v1 as post_hit_spread_initial
from gx1.audit import native_m5_post_hit_fresh_initial_v1 as post_hit_fresh_initial
from gx1.audit import native_m5_post_hit_h1_initial_v1 as post_hit_h1_initial
from gx1.audit import native_m5_post_hit_h1_touch_initial_v1 as post_hit_h1_touch_initial
from gx1.audit import native_m5_post_hit_h1_t75_initial_v1 as post_hit_h1_t75_initial
from gx1.audit import native_m5_post_hit_h1_t75_equal_initial_v1 as post_hit_h1_t75_equal_initial
from gx1.audit import native_m5_post_hit_h1_t75_first_initial_v1 as post_hit_h1_t75_first_initial
from gx1.audit import native_m5_post_hit_h1_t75_replay_v1 as post_hit_h1_t75_replay
from gx1.audit import native_m5_post_hit_h1_t75_equal_probe_v1 as post_hit_h1_t75_equal_probe
from gx1.audit import native_m5_post_hit_h1_t75_equal_paths_v1 as post_hit_h1_t75_equal_paths
from gx1.audit import native_m5_post_hit_fresh_score_v1 as post_hit_fresh_score
from gx1.audit import native_m5_post_hit_h1_score_v1 as post_hit_h1_score
from gx1.audit import native_m5_post_hit_h1_t75_score_v1 as post_hit_h1_t75_score
from gx1.audit import native_m5_post_hit_h1_t75_equal_score_v1 as post_hit_h1_t75_equal_score
from gx1.audit import native_m5_post_hit_h1_t75_first_score_v1 as post_hit_h1_t75_first_score
from gx1.audit import native_m5_post_hit_spread_score_v1 as post_hit_spread_score
from gx1.audit.native_m5_post_hit_annual_head_v1 import AnnualStep as post_hit_annual_step
from gx1.audit.native_m5_hybrid_run_v1 import prefix as hybrid_prefix
from gx1.audit import native_m5_post_hit_ten_initial_v1 as post_hit_ten_initial
from gx1.audit import native_m5_post_hit_f22_score_v1 as post_hit_f22_score
from gx1.audit import native_m5_post_hit_paired22_v1 as post_hit_paired22
from gx1.audit import native_m5_post_hit_fold_score_v1 as post_hit_f23_score
from gx1.audit import native_m5_post_hit_f24_score_v1 as post_hit_f24_score
from gx1.audit import native_m5_post_hit_paired23_v1 as post_hit_paired23
from gx1.audit import native_m5_post_hit_paired24_v1 as post_hit_paired24
from gx1.audit import native_m5_post_hit_fold_parts_v1 as post_hit_fold_parts
from gx1.audit import native_m5_post_hit_clock_grad_v1 as post_hit_clock_grad
from gx1.audit import native_m5_post_hit_ten_score_v1 as post_hit_ten_score

h, need, cuda, diag = f.h, f.need, f.cuda, f.a.diag


def validate_route(ref, preflight, env, args, *, job=f):
    need(
        job is f
        or job is d
        or job is grad
        or job is primary
        or job is adam
        or job is head
        or job is early
        or job is hit_time
        or job is cross
        or job is rank
        or job is conditional
        or job is batches
        or job is interleave
        or job is distance
        or job is blocks
        or job is drift
        or job is daily
        or job is timing
        or job is signs
        or job is coverage
        or job is monthly
        or job is offsets
        or job is purged
        or job is past
        or job is center
        or job is agreement
        or job is leads
        or job is opposite
        or job is ordered_check
        or job is solo_rank
        or job is path_context
        or job is path_history
        or job is swing
        or job is prefix_forward
        or job is timing_adamw
        or job is pair_scale
        or job is side_anchor
        or job is close_windows
        or job is close_sign
        or job is close_activity
        or job is after_ten
        or job is recent
        or job is pair_rank
        or job is post_hit_initial
        or job is post_hit_score
        or job is post_hit_level
        or job is post_hit_context
        or job is post_hit_strength
        or job is post_hit_bias
        or job is post_hit_regime
        or job is post_hit_di
        or job is post_hit_di_rank
        or job is post_hit_drscore
        or job is post_hit_years
        or job is post_hit_swap
        or job is post_hit_walk
        or job is post_hit_recenter
        or job is post_hit_path_side
        or job is post_hit_turn_side
        or job is post_hit_tsscore
        or job is post_hit_di_magnitude
        or job is post_hit_di_blend
        or job is post_hit_di_scale
        or job is post_hit_lead_grad
        or job is post_hit_transfer
        or job is post_hit_shift
        or job is post_hit_prefix_initial
        or job is post_hit_h22_initial
        or job is post_hit_f23_initial
        or job is post_hit_spread_initial
        or job is post_hit_fresh_initial
        or job is post_hit_h1_initial
        or job is post_hit_h1_touch_initial
        or job is post_hit_h1_t75_initial
        or job is post_hit_h1_t75_equal_initial
        or job is post_hit_h1_t75_first_initial
        or job is post_hit_h1_t75_replay
        or job is post_hit_h1_t75_equal_probe
        or job is post_hit_h1_t75_equal_paths
        or job is post_hit_fresh_score
        or job is post_hit_h1_score
        or job is post_hit_h1_t75_score
        or job is post_hit_h1_t75_equal_score
        or job is post_hit_h1_t75_first_score
        or job is post_hit_spread_score
        or job is post_hit_annual_step
        or job is hybrid_prefix
        or job is post_hit_f24_initial
        or job is post_hit_ten_initial
        or job is post_hit_f22_score
        or job is post_hit_paired22
        or job is post_hit_f23_score
        or job is post_hit_f24_score
        or job is post_hit_paired23
        or job is post_hit_paired24
        or job is post_hit_fold_parts
        or job is post_hit_clock_grad
        or job is post_hit_ten_score,
        "FROZEN_JOB",
    )
    expected = ["--plan-json", str(job.PLAN), "--plan-sha256", ref["sha256"]] + (
        ["--preflight"] if preflight else []
    )
    need(args == expected and ref["path"] == str(job.PLAN), "FORWARD_ARGS")
    prefix = cuda.PREFIX
    required = {
        prefix: "true",
        prefix + "_PLAN_JSON": str(job.PLAN),
        prefix + "_PLAN_SHA256": ref["sha256"],
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    if job in (post_hit_lead_grad, post_hit_transfer, post_hit_shift, post_hit_prefix_initial, post_hit_h22_initial, post_hit_f23_initial, post_hit_spread_initial, post_hit_fresh_initial, post_hit_h1_initial, post_hit_h1_touch_initial, post_hit_h1_t75_initial, post_hit_h1_t75_equal_initial, post_hit_h1_t75_first_initial, post_hit_h1_t75_replay, post_hit_h1_t75_equal_probe, post_hit_h1_t75_equal_paths, post_hit_f24_initial, post_hit_ten_initial, post_hit_f22_score, post_hit_paired22, post_hit_f23_score, post_hit_paired23, post_hit_f24_score, post_hit_paired24, post_hit_fold_parts, post_hit_clock_grad, post_hit_spread_score, post_hit_fresh_score, post_hit_h1_score, post_hit_h1_t75_score, post_hit_h1_t75_equal_score, post_hit_h1_t75_first_score, post_hit_annual_step, hybrid_prefix, post_hit_ten_score):
        required["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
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


def monitor(name, *, job=f):
    path = Path(name)
    need(
        path.parent == h.EVIDENCE
        and re.fullmatch(
            r"\." + re.escape(job.NAME) + r"\.guard\.[A-Za-z0-9]+\.log", path.name
        )
        and path.is_file()
        and path.resolve() == path
        and not path.is_symlink(),
        "FORWARD_MONITOR",
    )
    return path


check_monitor = cuda.monitor_exit


def check_lane(policy, lane, ref, dry, src, dry_path, *, job=d):
    work = h.read(policy)["current_work"]
    node = work["direction_low_adverse_work"]
    need(
        lane["source_archive"] == src
        and lane["relaunch_allowed"] is False
        and lane["qualification"] == h.file_ref(job.QUALIFICATION)
        and h.read(lane["preflight"], d.runner.side(job.NAME, "PREFLIGHT"))
        == dict(
            status="READY", plan=ref, physical_payload_opens={}, test_data_used=False
        )
        and all(
            obj["latest_terminal"] == job.PARENT
            and (obj["active_stage"] is None if dry else obj["prepared_plan"] is None)
            for obj in (work, node)
        )
        and (
            (
                not dry_path.exists()
                and not dry_path.is_symlink()
                and lane.get("cuda_preflight") is None
            )
            if dry
            else lane["cuda_preflight"] == h.file_ref(dry_path)
        ),
        "DIAGNOSIS_LANE",
    )


def run(ref, dry, *, job=f):
    need(
        sys.dont_write_bytecode
        and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python"
        and Path(sys.argv[0]).resolve() == Path(__file__).resolve(),
        "FORWARD_CLI",
    )
    validate_route(ref, dry, os.environ, sys.argv[1:], job=job)
    dry_path = h.EVIDENCE / (job.NAME + "_CUDA_PREFLIGHT.json")
    cap = cuda.guards.require_guarded_cuda_trainer_execution()
    log = monitor(os.environ["GX1_TRAINER_GUARD_LOG_PATH"], job=job)
    p = h.read(ref, job.PLAN)
    guard = diag.data.frozen._price_fact_dev_payload_guard(p)
    need(
        p == job.plan() and not job.ROOT.exists() and not job.ROOT.is_symlink(),
        "FORWARD_FRESH",
    )
    policy, lane = diag.policy(
        ref, not dry, key=job.NAME.lower(), root=job.ROOT, parent=job.PARENT
    )
    src = h.file_ref(diag.context.archive_paths("SOURCE", name=job.NAME)[2])
    diag.context.archive_verified(src, ref, "SOURCE", name=job.NAME)
    if job is not f:
        check_lane(policy, lane, ref, dry, src, dry_path, job=job)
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
            dry_path,
            dict(
                status=cuda.PREFLIGHT_PASS,
                plan=ref,
                execution=execution,
                source_archive=src,
            ),
        )
    dr = h.file_ref(dry_path)
    checked = h.read(dr)
    need(
        (job is f or lane["cuda_preflight"] == dr)
        and checked["plan"] == ref
        and checked["status"] == cuda.PREFLIGHT_PASS
        and checked["source_archive"] == lane["source_archive"] == src
        and h.read(lane["preflight"])
        == dict(
            status="READY", plan=ref, physical_payload_opens={}, test_data_used=False
        ),
        "FORWARD_SOURCE",
    )
    check_monitor(monitor(checked["execution"]["guard_log_path"], job=job), True)
    job.ROOT.mkdir()
    claim = h.publish(
        job.ROOT / "CLAIM.json",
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
        out = job.measure(p, guard)
        guard["enabled"] = False
        end = proof(scope)
        need(
            cuda.core.physical_windows_boot_id() == live["physical_windows_boot_id"]
            and Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            == live["wsl_boot_id"]
            and h.file_ref(h.POLICY) == policy
            and p == job.plan()
            and not guard["denied_attempts"]
            and not FIREWALL["denied_attempts"]
            and set(guard["physical_payload_opens"])
            == {v["path"] for v in p["inputs"].values()}
            | ({str(job.ROOT / conditional.STATE)} if job is conditional else set())
            | ({str(job.ROOT / offsets.SCORES)} if job is offsets else set())
            | ({str(job.ROOT / k) for k in job.FILES} if job in (post_hit_level, post_hit_walk, post_hit_f22_score, post_hit_paired22, post_hit_f23_score, post_hit_paired23, post_hit_f24_score, post_hit_paired24, post_hit_fold_parts, post_hit_clock_grad, post_hit_spread_score, post_hit_fresh_score, post_hit_h1_score, post_hit_h1_t75_score, post_hit_h1_t75_equal_score, post_hit_h1_t75_first_score, post_hit_annual_step, hybrid_prefix, post_hit_ten_score) else set()),
            "FORWARD_BOOKEND",
        )
        result = h.publish(
            job.ROOT / "RESULT.json",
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
            job.ROOT / "TERMINAL.json",
            dict(
                base,
                status="ABORTED",
                exit_code=1,
                failure=str(exc) or type(exc).__name__,
                wall_seconds=time.monotonic() - start,
            ),
        )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return h.publish(
        job.ROOT / "TERMINAL.json",
        dict(
            base,
            status="COMPLETE",
            exit_code=0,
            result=result,
            source_unchanged=True,
            wall_seconds=time.monotonic() - start,
        ),
    )


def finalize(ref, *, job=f):
    need(
        job is f
        or job is d
        or job is grad
        or job is primary
        or job is adam
        or job is head
        or job is early
        or job is hit_time
        or job is cross
        or job is rank
        or job is conditional
        or job is batches
        or job is interleave
        or job is distance
        or job is blocks
        or job is drift
        or job is daily
        or job is timing
        or job is signs
        or job is coverage
        or job is monthly
        or job is offsets
        or job is purged
        or job is past
        or job is center
        or job is agreement
        or job is leads
        or job is opposite
        or job is ordered_check
        or job is solo_rank
        or job is path_context
        or job is path_history
        or job is swing
        or job is prefix_forward
        or job is timing_adamw
        or job is pair_scale
        or job is side_anchor
        or job is close_windows
        or job is close_sign
        or job is close_activity
        or job is after_ten
        or job is recent
        or job is pair_rank
        or job is post_hit_initial
        or job is post_hit_score
        or job is post_hit_level
        or job is post_hit_context
        or job is post_hit_strength
        or job is post_hit_bias
        or job is post_hit_regime
        or job is post_hit_di
        or job is post_hit_di_rank
        or job is post_hit_drscore
        or job is post_hit_years
        or job is post_hit_swap
        or job is post_hit_walk
        or job is post_hit_recenter
        or job is post_hit_path_side
        or job is post_hit_turn_side
        or job is post_hit_tsscore
        or job is post_hit_di_magnitude
        or job is post_hit_di_blend
        or job is post_hit_di_scale
        or job is post_hit_lead_grad
        or job is post_hit_transfer
        or job is post_hit_shift
        or job is post_hit_prefix_initial
        or job is post_hit_h22_initial
        or job is post_hit_f23_initial
        or job is post_hit_spread_initial
        or job is post_hit_fresh_initial
        or job is post_hit_h1_initial
        or job is post_hit_h1_touch_initial
        or job is post_hit_h1_t75_initial
        or job is post_hit_h1_t75_equal_initial
        or job is post_hit_h1_t75_first_initial
        or job is post_hit_h1_t75_replay
        or job is post_hit_h1_t75_equal_probe
        or job is post_hit_h1_t75_equal_paths
        or job is post_hit_fresh_score
        or job is post_hit_h1_score
        or job is post_hit_h1_t75_score
        or job is post_hit_h1_t75_equal_score
        or job is post_hit_h1_t75_first_score
        or job is post_hit_spread_score
        or job is post_hit_annual_step
        or job is hybrid_prefix
        or job is post_hit_f24_initial
        or job is post_hit_ten_initial
        or job is post_hit_f22_score
        or job is post_hit_paired22
        or job is post_hit_f23_score
        or job is post_hit_f24_score
        or job is post_hit_paired23
        or job is post_hit_paired24
        or job is post_hit_fold_parts
        or job is post_hit_clock_grad
        or job is post_hit_ten_score,
        "FROZEN_JOB",
    )
    h.capped()
    term = h.file_ref(job.ROOT / "TERMINAL.json")
    t = h.read(term)
    claim = h.read(t["claim"], job.ROOT / "CLAIM.json")
    plan = h.read(ref)
    need(plan == job.plan(), "FORWARD_TERMINAL")
    policy, lane = diag.policy(
        ref, True, key=job.NAME.lower(), root=job.ROOT, parent=job.PARENT
    )
    dry_path = h.EVIDENCE / (job.NAME + "_CUDA_PREFLIGHT.json")
    dry = h.read(claim["cuda_preflight"], dry_path)
    if job is not f:
        check_lane(policy, lane, ref, False, claim["source_archive"], dry_path, job=job)
    else:
        lane = dict(lane, cuda_preflight=h.file_ref(dry_path))
    d.runner.check_terminal(
        t,
        claim,
        dry,
        binding=ref,
        policy=policy,
        lane=lane,
        preflight_key="cuda_preflight",
    )
    refs = [
        ref,
        term,
        t["claim"],
        claim["policy"],
        claim["cuda_preflight"],
        claim["source_archive"],
        h.file_ref(h.EVIDENCE / (job.NAME + "_RUN.log")),
    ]
    for record in (claim, dry):
        log = monitor(record["execution"]["guard_log_path"], job=job)
        check_monitor(log, record is not claim or t["status"] == "COMPLETE")
        refs.append(h.file_ref(log))
    if t["status"] == "COMPLETE":
        result = h.read(t["result"], job.ROOT / "RESULT.json")
        need(
            t["exit_code"] == 0
            and t["source_unchanged"] is True
            and result["claim"] == t["claim"]
            and result["plan"] == ref
            and (
                job.check_result(result, plan)
                if job in (prefix_forward, timing_adamw, pair_scale, side_anchor, close_windows, close_sign, close_activity, after_ten, recent, pair_rank, post_hit_initial, post_hit_score, post_hit_level, post_hit_context, post_hit_strength, post_hit_bias, post_hit_regime, post_hit_di, post_hit_di_rank, post_hit_drscore, post_hit_years, post_hit_swap, post_hit_walk, post_hit_recenter, post_hit_path_side, post_hit_turn_side, post_hit_tsscore, post_hit_di_magnitude, post_hit_di_blend, post_hit_di_scale, post_hit_lead_grad, post_hit_transfer, post_hit_shift, post_hit_prefix_initial, post_hit_h22_initial, post_hit_f23_initial, post_hit_spread_initial, post_hit_fresh_initial, post_hit_h1_initial, post_hit_h1_touch_initial, post_hit_h1_t75_initial, post_hit_h1_t75_equal_initial, post_hit_h1_t75_first_initial, post_hit_h1_t75_replay, post_hit_h1_t75_equal_probe, post_hit_h1_t75_equal_paths, post_hit_f24_initial, post_hit_ten_initial, post_hit_f22_score, post_hit_paired22, post_hit_f23_score, post_hit_paired23, post_hit_f24_score, post_hit_paired24, post_hit_fold_parts, post_hit_clock_grad, post_hit_spread_score, post_hit_fresh_score, post_hit_h1_score, post_hit_h1_t75_score, post_hit_h1_t75_equal_score, post_hit_h1_t75_first_score, post_hit_annual_step, hybrid_prefix, post_hit_ten_score)
                else result["full_train_forward"]
                if job is f
                else (
                    (
                        result["full_train_diagnosis"] is True
                        if job is d
                        else job.check_result(result, plan)
                        if job
                        in (
                            primary,
                            adam,
                            head,
                            early,
                            hit_time,
                            cross,
                            rank,
                            conditional,
                            batches,
                            interleave,
                            distance,
                            blocks,
                            drift,
                            daily,
                            timing,
                            signs,
                            coverage,
                            monthly,
                            offsets,
                            purged,
                            past,
                            center,
                            agreement,
                            leads,
                            opposite,
                            ordered_check,
                            solo_rank,
                            path_context,
                            path_history,
                            swing,
                        )
                        else (
                            result["gradient_panel"] is True
                            and result["panel_rows"] == grad.N
                            and result["gradient_calls_per_arm"]
                            == plan["maximum_gradient_calls_per_arm"]
                            and result["step32_sha256"]
                            == h.read(plan["short_result"])["final_sha256"]
                        )
                    )
                    and result["optimizer_updates"] == 0
                    and result["model_weights_unchanged"] is True
                    and result["native_forwards"] == plan["maximum_native_forwards"]
                    and (
                        result["checkpoint_sha256"] == result["initial_sha256"]
                        if job in (conditional, batches, interleave, center)
                        else result["checkpoint_sha256"]
                        == h.read(plan["parent_result" if job is d else "long_result"])[
                            "final_sha256"
                        ]
                    )
                    and result["dev_scored"]
                    is result["test_data_used"]
                    is result["training_authorized"]
                    is False
                )
            ),
            "FORWARD_COMPLETE",
        )
        refs.append(t["result"])
        if job is conditional:
            initial = result["outputs"][conditional.STATE]["arrays"]
            h.typed(initial, job.ROOT / conditional.STATE)
            refs.append(initial)
        if job is offsets:
            forecasts = result["outputs"][offsets.SCORES]["arrays"]
            h.typed(forecasts, job.ROOT / offsets.SCORES)
            refs.append(forecasts)
        if job in (post_hit_strength, post_hit_regime, post_hit_di):
            h.typed(result["lock"], job.LIMITS_FILE)
            refs.append(result["lock"])
        if job in (post_hit_level, post_hit_walk, post_hit_f22_score, post_hit_paired22, post_hit_f23_score, post_hit_paired23, post_hit_f24_score, post_hit_paired24, post_hit_fold_parts, post_hit_clock_grad, post_hit_spread_score, post_hit_fresh_score, post_hit_h1_score, post_hit_h1_t75_score, post_hit_h1_t75_equal_score, post_hit_h1_t75_first_score, post_hit_annual_step, hybrid_prefix, post_hit_ten_score):
            for key in job.FILES:
                item = result["outputs"][key]["arrays"]
                h.typed(item, job.ROOT / key)
                refs.append(item)
    return diag.bundle("FINAL", ref, refs, name=job.NAME)


if __name__ == "__main__":
    job = next(
        (
            j
            for j in (
                d,
                grad,
                primary,
                adam,
                head,
                early,
                hit_time,
                cross,
                rank,
                conditional,
                batches,
                interleave,
                distance,
                blocks,
                drift,
                daily,
                timing,
                signs,
                coverage,
                monthly,
                offsets,
                purged,
                past,
                center,
                agreement,
                leads,
                opposite,
                ordered_check,
                solo_rank,
                path_context,
                path_history,
                swing,
                prefix_forward,
                timing_adamw,
                pair_scale,
                side_anchor,
                close_windows,
                close_sign,
                close_activity,
                after_ten,
                recent,
                pair_rank,
                post_hit_initial,
                post_hit_score,
                post_hit_level,
                post_hit_context,
                post_hit_strength,
                post_hit_bias,
                post_hit_regime,
                post_hit_di,
                post_hit_di_rank,
                post_hit_drscore,
                post_hit_years,
                post_hit_swap,
                post_hit_walk,
                post_hit_recenter,
                post_hit_path_side,
                post_hit_turn_side,
                post_hit_tsscore,
                post_hit_di_magnitude,
                post_hit_di_blend,
                post_hit_di_scale,
                post_hit_lead_grad,
                post_hit_transfer,
                post_hit_shift,
                post_hit_prefix_initial,
                post_hit_h22_initial,
                post_hit_f23_initial,
                post_hit_spread_initial,
                post_hit_fresh_initial,
                post_hit_h1_initial,
                post_hit_h1_touch_initial,
                post_hit_h1_t75_initial,
                post_hit_h1_t75_equal_initial,
                post_hit_h1_t75_first_initial,
                post_hit_h1_t75_replay,
                post_hit_h1_t75_equal_probe,
                post_hit_h1_t75_equal_paths,
                post_hit_fresh_score,
                post_hit_h1_score,
                post_hit_h1_t75_score,
                post_hit_h1_t75_equal_score,
                post_hit_h1_t75_first_score,
                post_hit_spread_score,
                post_hit_annual_step,
                hybrid_prefix,
                post_hit_f24_initial,
                post_hit_ten_initial,
                post_hit_f22_score,
                post_hit_paired22,
                post_hit_f23_score,
                post_hit_f24_score,
                post_hit_paired23,
                post_hit_paired24,
                post_hit_fold_parts,
                post_hit_clock_grad,
                post_hit_ten_score,
            )
            if len(sys.argv) > 2 and sys.argv[2] == str(j.PLAN)
        ),
        f,
    )
    binding = h.file_ref(job.PLAN)
    print(run(binding, sys.argv[-1] == "--preflight", job=job), flush=True)
