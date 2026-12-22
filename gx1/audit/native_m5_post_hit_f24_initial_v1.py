"""Strict paired INITIAL through December 2023. No validation-year data or updates."""

from gx1.audit import native_m5_post_hit_fold_initial_v1 as shared
from gx1.audit import native_m5_post_hit_paired23_v1 as previous

h, init, prefix, cuda = shared.h, shared.init, shared.prefix, shared.cuda
CUT = 2024
KEYS, ROWS, STEPS = shared.contract(CUT)
NAME = "M5_FIRST_PASSAGE_POST_HIT_F24_INITIAL_20261222_001"
PARENT_NAME = previous.NAME
PARENT = dict(
    path=str(previous.ROOT / "TERMINAL.json"),
    sha256="be3d368d85abad7adb09659636bd11192bac54b4578628ae234b2c7c30dd789a",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    shared.ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)


def protocol():
    return dict(
        shared.protocol(),
        subject=list(KEYS),
        rows=list(ROWS),
        batches=list(STEPS),
        scope="Frozen sequence starts. All mature TRAIN from 2021 or 2015 through 2023 with 28 final issues, same weights, own normalization and rates. No 2024 targets.",
    )


def plan():
    return shared.build_plan(CUT, NAME, PARENT_NAME, PARENT, protocol())


def check_pair(starts, schedules, chronology, axes):
    shared.check_pair(starts, schedules, chronology, axes, CUT)


def baselines(p):
    return shared.baselines(p, CUT)


def check_result(out, p):
    return shared.check_result(out, p, CUT)


def measure(p, guard):
    return shared.measure(p, guard, CUT)
