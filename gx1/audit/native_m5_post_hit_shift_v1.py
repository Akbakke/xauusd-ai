"""Test a source-only projection of the original, equally weighted TRAIN gradient."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_transfer_v1 as tr

a, w, h, ref, read, need = tr.a, tr.w, tr.h, tr.ref, tr.read, tr.need
base = tr.base
NAME = "M5_FIRST_PASSAGE_POST_HIT_SHIFT_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = tr.NAME
PARENT = dict(
    path=str(tr.ROOT / "TERMINAL.json"),
    sha256="0eccb0dff97b5a8e59110f1e80f0ef0cdf83c16676ac76dd8630e51562e9e7e7",
)
ARMS = ("equal", "projected", "same_scale")
TASKS = (*tr.TASKS, "probe_shift", "source_shift")


def protocol():
    return dict(
        sample=tr.protocol()["sample"],
        parameters="entry_q_joint_in weight and bias only",
        arms=list(ARMS),
        tasks=list(TASKS),
        change="Use original equal weights only. Project the source gradient onto the orthogonal complement of the gradient of mean +60 log odds on source issues scheduled at +5 and +60. No outcomes select the mean. Remove exactly one component. No probe information.",
        measure="Repeat the same TRAIN pairs. Primary comparison uses unit step length. Same scale divides both by the original norm. Positive scores are local loss reduction, increasing separation or rising mean log odds respectively.",
        gates="Require lower mean absolute probe shift, positive and improved mean direction and separation, improved UP, DOWN and ordered, no deterioration for first, opposite or later. Require direction improvement in Q4 and at least nine months and positive lower endpoint of the circular three-month interval. Require direction improvement also on the same scale. Reject on any failure.",
        limitation="Exploratory TRAIN at a checkpoint that has seen all rows. Only the last shared affine map. No AdamW or parameter changes, new forecasts for use, DEV scoring, TEST or economic evaluation.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    node = p["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_transfer"]
    t = read(PARENT)
    prev = read(t["plan"], tr.PLAN)
    result = read(t["result"])
    live = read(ref(RUNTIME))
    q = read(ref(QUALIFICATION))
    w.f.cuda.core.future_cuda_require_runtime(live)
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["source_commit"] == live["source_commit"] == head
        and q["first_comparison"]
        == prev["first_comparison"]
        == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and prev["cublas_workspace_config"] == ":4096:8",
        "SHIFT_SOURCE",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == ev["terminal"] == PARENT
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["status"] == "COMPLETE"
        and t["exit_code"]
        == t["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and t["source_unchanged"]
        and not any(
            (
                t["test_data_used"],
                t["relaunch_allowed"],
                lane["execution_authorized"],
                lane["training_authorized"],
            )
        )
        and t["plan"] == lane["plan"] == ev["plan"] == result["plan"]
        and t["plan"]["sha256"]
        == "cbbfe3ac998486ff55f2ccb48c25cf5d517f5d4a9835686b871228fa032c4da2"
        and t["result"] == lane["result"] == ev["result"]
        and t["result"]["sha256"]
        == "3e1cb5fa59f11658e1201496f67984d84a90e6f2e318c282f261584dcc5d82a2"
        and lane["final_archive"] == ev["final_archive"]
        and lane["final_archive"]["sha256"]
        == "67048c86bdcb3f0793999d71db73071cd514e2d6f81b9405e789622360c7681a"
        and tr.check_result(result, prev)
        and not result["decision"]["all_pass"]
        and prev["maximum_invocations"] == 1
        and prev["years"] == [2024]
        and not any(
            prev[k]
            for k in (
                "TEST_authorized",
                "training_authorized",
                "selection",
                "dev_scored",
                "optimizer_updates",
            )
        )
        and tr.YEAR == a.TRAIN[-1]
        and tr.PAIRS == 48
        and tr.EMBARGO == 288
        and a.B == 256
        and max(v["last_target_maturity_ns"] for v in prev["axes"].values())
        < prev["start_dev"]
        <= a.first.hit.TEST_START_NS,
        "SHIFT_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    evidence = [ref(RUNTIME), *prev["evidence"]]
    need(
        len(prev["inputs"]) == 10
        and all(h.typed(v).is_file() for v in prev["inputs"].values())
        and all(ref(h.typed(v)) == v for v in evidence),
        "SHIFT_BIND",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        protocol=protocol(),
        evidence=evidence,
        output_root=str(ROOT),
        gradient_calls=tr.PAIRS * 11,
    )


def project(source):
    g, mean = source.unbind()
    n = g.norm()
    m = mean.norm()
    need(torch.isfinite(source).all() and min(n, m) > 0, "SHIFT_SUPPORT")
    axis = mean / m
    out = g - (g @ axis) * axis
    r = out.norm()
    need(
        r > n * 1e-10
        and (out @ axis).abs() < 1e-10 * n
        and torch.allclose((g - out) @ out, n.new_zeros(()), atol=float(n * n) * 1e-10),
        "SHIFT_PROJECTION",
    )
    return torch.stack((g / n, out / r, out / n)), torch.stack((n, r))


def effects(source, probe):
    steps, norms = project(source)
    scores = steps @ torch.cat((probe, source[-1:])).T
    need(torch.isfinite(scores).all() and scores.shape == (3, 10), "SHIFT_FINITE")
    return scores.cpu().tolist(), norms.cpu().tolist()


def verdict(rows):
    v = np.asarray([z["scores"] for z in rows])
    need(
        v.shape == (48, 3, 10)
        and np.isfinite(v).all()
        and np.allclose(v[:, :, 0], v[:, :, 1] + v[:, :, 2], atol=1e-7, rtol=1e-4),
        "SHIFT_SCORES",
    )
    avg = v.mean(0)
    delta = v[:, 1, 0] - v[:, 0, 0]
    shifts = np.abs(v[:, :, 8]).mean(0)
    months = int((delta.reshape(12, 4).mean(1) > 0).sum())
    ci = tr.interval(delta)
    checks = {
        k: bool(avg[1, i] >= avg[0, i] if i >= 5 else avg[1, i] > avg[0, i])
        for i, k in enumerate(tr.TASKS)
    }
    checks.update(
        shift=bool(shifts[1] < shifts[0]),
        direction_positive=bool(avg[1, 0] > 0),
        separation_positive=bool(avg[1, 4] > 0),
        same_scale=bool(avg[2, 0] > avg[0, 0]),
        months=months >= 9,
        q4=bool(delta[-12:].mean() > 0),
        block=ci[0] > 0,
    )
    return dict(
        checks=checks,
        all_pass=all(checks.values()),
        interval=ci,
        months=months,
        q4=float(delta[-12:].mean()),
        absolute_probe_shift=shifts.tolist(),
        means={
            k: dict(zip(TASKS, row.tolist(), strict=True))
            for k, row in zip(ARMS, avg, strict=True)
        },
    )


def check_result(out, p):
    rows = out["pairs"]
    old = read(p["parent_result"])["pairs"]
    need(
        p["protocol"] == protocol()
        and out["checkpoint_sha256"] == base.FINAL
        and out["model_weights_unchanged"]
        and not out["outputs"]
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "training_authorized",
                "selection",
                "dev_scored",
                "test_data_used",
                "economic_edge_proven",
                "scaling_authorized",
            )
        )
        and out["native_forwards"]
        == p["maximum_native_forwards"]
        == out["readout_replays"]
        == p["readout_replays"]
        == 96
        and out["gradient_calls"] == p["gradient_calls"] == 528
        and out["decision"] == verdict(rows),
        "SHIFT_RESULT",
    )
    for z, o in zip(rows, old, strict=True):
        v = np.array(z["scores"])
        n, r = z["norms"]
        need(
            all(
                z[k] == o[k]
                for k in ("month", "times", "up", "down", "ordered", "pred_error")
            )
            and np.isclose(n, o["norms"][0], rtol=1e-10, atol=1e-13)
            and 0 < r <= n * (1 + 1e-12)
            and np.allclose(v[0, :8], o["scores"][0], rtol=1e-9, atol=1e-12)
            and np.allclose(v[1] * r / n, v[2], rtol=1e-10, atol=1e-12)
            and np.abs(v[1:, -1]).max() < 1e-10
            and 0 <= z["grad_error"] < 1e-5,
            "SHIFT_CONTROL",
        )
    return True


def measure(p, guard):
    rows = tr.measure_pairs(p, guard, level_effects=effects)
    out = dict(
        pairs=rows,
        decision=verdict(rows),
        outputs={},
        checkpoint_sha256=base.FINAL,
        model_weights_unchanged=True,
        native_forwards=len(rows) * 2,
        readout_replays=len(rows) * 2,
        gradient_calls=len(rows) * 11,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
