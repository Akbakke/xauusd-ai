"""Frozen paired sequence baseline for the smaller hourly touch distance."""

import sys

from gx1.audit import native_m5_post_hit_h1_touch_initial_v1 as baseline
from gx1.audit import native_m5_post_hit_h1_t75_v1 as prev

h, ref, read, diag, boot = prev.h, prev.ref, prev.read, prev.diag, prev.boot
cuda, measure, check_result = baseline.cuda, baseline.measure, baseline.check_result
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_INITIAL_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    baseline.initial.ten.run.side(NAME, k)
    for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="c52af8c667d4839332f1a8b99c8e85bcdf70cf75ed2b2c8cc5516382197b8d4e",
)


def protocol():
    base = baseline.protocol()
    gate = dict(
        base["gate"],
        change="Use the two H1_T75 marginal logits at 0.75 of the last closed H1 ATR14. Fresh per-prefix training prior odds and zero residual weights. Same original three objectives, 288 horizons, features, five clocks and sequences. No states from the interrupted run.",
        control="Use the three chronological controls and exact H1_T75 masks, chronological axes and tail schedules. Require unchanged model and RNG, equal original hidden, prediction, loss and gradient checks, contact on all families and timeframes. Replay 1661 batches plus three CPU probes in one frozen run. Compare Brier, support and both gradients with independent expectations. H1_TOUCH_INITIAL on the same frozen schedules provides the runtime reference.",
    )
    return dict(base, gate=gate, target=prev.protocol()["side"])


def plan():
    return baseline.initial.bound_plan(sys.modules[__name__], prev, "h1_t75")
