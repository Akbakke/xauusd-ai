"""Final chronological TRAIN comparison with three frozen pre-2024 references."""

from gx1.audit import native_m5_post_hit_paired22_v1 as shared
from gx1.audit import native_m5_post_hit_f24_score_v1 as recent

h, fit = shared.h, shared.fit
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAIRED24_20261222_001"
PARENT_NAME = fit.run.ROLES["h24r"]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="2a6da7be12271b71820c89800f253448c989ce5b0e86678dda63d70b4b1c0fee",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
YEAR = 2024
FILES = ("PAIRED_2024.npz",)
FINAL = dict(
    history="f3d531c094c96cb564c316315aac446a9a683ecfd77b1fa9044adfe94688ea0f",
    recent=recent.FINAL,
    pcontrast="55b15a92c62f8bb2042bc2bd67304132d0da4c9a932532ee02b2267ede1b703c",
)


def protocol():
    return dict(
        shared.protocol(),
        year=YEAR,
        weights=FINAL,
        scope="Third chronological TRAIN comparison. Mature 2015-23 and 2021-23 fits, each with its own past-only priors and normalization. Frozen two-slope reference fitted on 2021-23.",
        clock="No excluded rows between 2023 and 2024. Use the last week of scheduled scores and require the exact last 2023 source row. Forecast before opening validation outcomes.",
        analysis="Identical 2024 issue clock, regime boundaries and confidence cutoffs locked on earlier TRAIN. Primary +5 to +60 conditional direction with first and opposite hits through +60. Same paired weekly blocks. Descriptive intervals only.",
    )


def plan():
    return shared.build_plan(NAME, PARENT, FILES, protocol())


def check_result(out, p):
    return shared.check_fold(out, p, protocol(), FILES)


def measure(p, guard):
    return shared.measure_fold(p, guard, protocol(), FILES)
