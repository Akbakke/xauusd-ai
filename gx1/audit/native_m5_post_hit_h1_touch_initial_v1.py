"""Frozen chronological sequence check with a closed H1 distance and two touch probabilities."""

import sys

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as initial
from gx1.audit import native_m5_post_hit_h1_touch_v1 as prev

h, ref, read, diag, boot = prev.h, prev.ref, prev.read, prev.diag, prev.boot
cuda, measure, check_result = initial.cuda, initial.measure, initial.check_result
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_TOUCH_INITIAL_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    initial.ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="56f417928c70305375bd6d3a38443224e75de8f44589b325bfd0bb3e9500e148",
)


def protocol():
    return dict(
        initial.protocol(),
        gate={
            "question": "Do the two direct marginal touch heads receive the exact full hourly targets on every M5 representation without changing any original result or the random stream?",
            "change": "Use the two H1_TOUCH logits on the same frozen M5 output instead of the conditional first-side auxiliary. Identical per-prefix empirical marginal log odds and zero residual weights, independent UP and DOWN events at the same latest closed H1 ATR14. Unchanged 288 leads, all inputs, original three objectives, specialists and five clocks.",
            "control": "Use the three chronological controls and exact H1_TOUCH masks, chronological axes and tail schedules. Require unchanged model and RNG, equal original hidden, prediction, loss and gradient checks, contact on all families and timeframes. Replay 1661 batches plus three CPU probes in one frozen run. Compare Brier, support and both gradients with independent expectations. H1_INITIAL on the same frozen schedules provides the runtime reference.",
            "stop": "Fail on mismatch, nonfinite, missing class, unverified clocks or support, masked contribution, absence of a supported endpoint gradient on either logit, initial hidden gradient not zero, gradient error above 1e-6 or guard violation. No updates, fitting, selection, scaling, DEV, TEST or trading.",
        },
        target=prev.protocol()["side"],
        loss="Brier for two marginal touch probabilities per 2 x nominal 256. Verify both endpoints and first and last supported batch per year. Entirely masked batches contribute zero.",
    )


def plan():
    return initial.bound_plan(sys.modules[__name__], prev, "h1_touch")
