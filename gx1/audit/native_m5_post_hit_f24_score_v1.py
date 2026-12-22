"""Freeze the pre-2024 short-history network on its own TRAIN clocks only."""

from gx1.audit import native_m5_post_hit_fold_score_v1 as shared
from gx1.audit import native_m5_post_hit_f24_initial_v1 as init

s, fit, h, KEYS = shared.s, shared.fit, shared.h, shared.KEYS
CUT = init.CUT
KEY, ROWS, STEPS, YEARS, ISSUED, FINAL, FILES = shared.contract(CUT)
CHECKPOINT = fit.epoch.checkpoint(YEARS[-1])
NAME = "M5_FIRST_PASSAGE_POST_HIT_F24_SCORE_20261222_001"
PARENT_NAME = fit.run.ROLES["f24r"]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="bb528908c35445a78704541b56dac3f4e7f4948f20d3ff7b63bfb1e6a230eca9",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)


def protocol():
    return dict(
        shared.protocol(),
        scope="Frozen 2024_recent step 831 on all 212420 mature 2021-23 TRAIN rows against its own INITIAL. Use prior scheduled history over both January boundaries. No validation year.",
    )


def plan():
    return shared.build_plan(CUT, NAME, PARENT_NAME, PARENT, protocol())


def check_result(out, p):
    return shared.check_result(out, p, CUT)


def measure(p, guard):
    return shared.measure(p, guard, CUT)
