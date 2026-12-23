"""Frozen chronological sequence check with a closed H1 first-touch distance."""

import sys

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as initial
from gx1.audit import native_m5_post_hit_h1_prefix_v1 as prev

h, ref, read, diag, boot = prev.h, prev.ref, prev.read, prev.diag, prev.boot
cuda, measure, check_result = initial.cuda, initial.measure, initial.check_result
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_INITIAL_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    initial.ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="148c805c29e82b8d6895509466d33e9f667f8ca2607c5b27be4ce597b7a9cb56",
)


def protocol():
    return dict(
        initial.protocol(),
        target=prev.protocol()["side"],
        loss="Conditional BCE per nominal 256. Verify both endpoints and first and last supported batch per year. Entirely masked batches contribute zero.",
    )


def plan():
    return initial.bound_plan(sys.modules[__name__], prev, "h1_prefix")
