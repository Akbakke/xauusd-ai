"""Frozen equal starting odds on the unchanged 0.75 hourly touch targets."""

import sys

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as shared
from gx1.audit import native_m5_post_hit_h1_t75_initial_v1 as initial
from gx1.audit import native_m5_post_hit_h1_t75_replay_v1 as replay

prev, h, ref, read = initial.prev, initial.h, initial.ref, initial.read
diag, boot, cuda = initial.diag, initial.boot, initial.cuda
measure, check_result = initial.measure, initial.check_result
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_INITIAL_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    shared.ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TARGET = initial.PARENT
PARENT = dict(
    path=str(
        h.EVIDENCE
        / "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_003"
        / "TERMINAL.json"
    ),
    sha256="7ff7b1527bc17b3d54e2aa150ba86db52082c02dc8c714d7f4f536fa73b581d2",
)


def protocol():
    return dict(
        initial.protocol(),
        equal_start=True,
        arms="Both logits start at the log odds of the pooled TRAIN frequency. The actual marginal rates and loss labels stay separate. Zero residuals, same RNG.",
        gate={
            "question": "Can both hourly marginal heads start at the arithmetic mean of the two measured earlier TRAIN rates in each prefix, with all other INITIAL results unchanged?",
            "change": "Only equalize the two fixed start logits at 0.75 H1 ATR. Use the log odds of pooled earlier touch counts on identical valid hours. Keep true counts, priors, both learned biases, zero residuals, all five clocks and every original objective. No label balancing or decision threshold change.",
            "control": "Reuse H1_T75 targets and H1_T75_INITIAL schedules, references and clocks. Match 1661 frozen batches and three contact probes, all original results, features and RNG. Verify new initial Brier and derivatives on the true support and check both start logits and their signed bias against real earlier marginal frequencies. The fixed CUDA issue convention is required for future readout.",
            "stop": "Fail on mismatch, nonfinite, missing class, unverified clocks or support, masked contribution, absence of a supported endpoint gradient on either logit, initial hidden gradient not zero, gradient error above 1e-6 or guard violation. No updates, fitting, selection, scaling, DEV, TEST or trading.",
        },
    )


def plan():
    p = shared.bound_plan(sys.modules[__name__], prev, "h1_t75_equal")
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = shared.prefix.s.check.closed(policy, replay.NAME, PARENT)
    original = goal["evidence"]["post_hit_h1_t75_initial"]
    old = read(original["plan"], initial.PLAN)
    receipt = read(lane["result"])
    prior = read(lane["plan"], replay.PLAN)
    shared.need(
        lane["result"]
        == goal["direction_program"]["decade"]["h1_t75_replay_003_evidence"]
        and receipt["plan"] == lane["plan"]
        and receipt["source_unchanged"]
        and replay.check_result(receipt, prior)
        and receipt["decision"] == dict(status="FIXED_GEOMETRY_ONLY", stops=[])
        and old["parent_terminal"] == TARGET
        and all(
            p[k] == old[k]
            for k in (
                "axes",
                "years",
                "chronology",
                "schedules",
                "starts",
                "restore",
                "controls",
                "initial_sha256",
                "label_result",
                "maximum_native_forwards",
                "execution",
                "inputs",
                "pages",
                "parent_plan",
                "parent_result",
                "parent_final",
            )
        )
        and p["protocol"]["target"] == old["protocol"]["target"],
        "T75_EQUAL_CONTROLS",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=replay.NAME
    )
    p["evidence"].extend(
        (
            TARGET,
            p["parent_plan"],
            p["parent_result"],
            p["parent_final"],
            original["plan"],
            original["result"],
        )
    )
    p.update(
        equal_start=True,
        target_plan=p["parent_plan"],
        target_result=p["parent_result"],
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
    )
    return p
