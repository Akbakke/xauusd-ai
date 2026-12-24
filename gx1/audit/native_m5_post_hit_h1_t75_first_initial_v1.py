"""Match the frozen conditional H1 baseline using the ordered 0.75 targets."""

import sys

from gx1.audit import native_m5_post_hit_h1_initial_v1 as baseline
from gx1.audit import native_m5_post_hit_h1_t75_first_v1 as prev

h, ref, read, diag, boot = prev.h, prev.ref, prev.read, prev.diag, prev.boot
initial = baseline.initial
cuda, measure = initial.cuda, initial.measure
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_INITIAL_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    initial.ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(path=str(prev.ROOT / "TERMINAL.json"), sha256="fd66b09cf125a8aad394c0667caa18ff43a8a9cc173b8a362fe11eef5f39d342")


def protocol():
    return dict(
        baseline.protocol(),
        target=prev.protocol()["side"],
        gate={
            "question": "Can the existing sequence model consume the ordered 0.75 H1 ATR first-side targets with the exact original controls on each chronological TRAIN prefix?",
            "change": "H1_INITIAL with only the conditional distance changed from 1.00 to 0.75 H1 ATR14. Use earlier TRAIN counts separately per cutoff. No modification of the original objectives, sequence inputs, zero residuals or training order. Keep shared and detached paths paired.",
            "control": "Require H1_INITIAL starts, original schedules, outputs, clock hashes, tails, loss, gradient and contact checks across all 424746 visits, 1661 batches and three CPU probes. Verify conditional BCE with nominal denominator 256, masked rows, log odds, both endpoints, zero initial hidden gradient, positive support in every batch and the recorded one-sided count.",
            "stop": "Stop on mismatched source, time, outputs, frozen weights, RNG, labels or support, any unsupported batch, nonfinite result, missing informative weight gradient, nonzero masked gradient, gradient error over 1e-6 or guard failure. No updates, DEV, TEST, scaling, selection or trading.",
        },
    )


def plan():
    return initial.bound_plan(sys.modules[__name__], prev, "h1_t75_first")


def check_result(out, p):
    initial.check_result(out, p)
    expected = read(p["parent_result"])["batch_support"]
    for key, arm in out["arms"].items():
        counts = expected[str(initial.CONTROLS[key][0].CUT)]
        supports = [row for v in arm["years"].values() for row in v["fresh"]["support"]]
        prev.need(
            not counts["empty"] and all(up + down for _, down, up in supports)
            and sum(min(up, down) == 0 for _, down, up in supports) == counts["one_sided"]
            and all(g["weight_norm"] > 0 for v in arm["years"].values() for g in v["fresh"]["gradients"]),
            "FIRST75_INITIAL_SUPPORT",
        )
    return True
