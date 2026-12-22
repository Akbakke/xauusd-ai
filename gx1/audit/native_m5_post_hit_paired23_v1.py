"""Paired frozen 2023 TRAIN evaluation, including the verified 2016 continuation."""

from gx1.audit import native_m5_post_hit_paired22_v1 as shared
from gx1.audit import native_m5_post_hit_fold_score_v1 as recent

h, fit = shared.h, shared.fit
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAIRED23_20261222_001"
PARENT_NAME = fit.run.ROLES["h23s"]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="9525be5ebcdbd750551f753a32d1a05cb4561292bc4c0e7ac98229f25bb4b0e4",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
YEAR = 2023
FILES = ("PAIRED_2023.npz",)
FINAL = dict(
    history="8976ccaa00092ac19b5c01886555a7f856350f37d9134caee5d727a2c9545ab2",
    recent=recent.FINAL,
    pcontrast="3d79c8647a73b64701078feb9c588da74cacd6a0cfb0ef95d922c12b5035cdcb",
)


def protocol():
    return dict(
        shared.protocol(),
        year=YEAR,
        weights=FINAL,
        scope="Second chronological TRAIN comparison. Mature 2015-22 and 2021-22 fits, each with its own past-only priors and normalization. Frozen two-slope reference fitted on 2021-22.",
        clock="No excluded rows between 2022 and 2023. Use the last week of scheduled scores and require the exact last 2022 source row. Forecast before opening validation outcomes.",
        analysis="Identical 2023 issue clock, regime boundaries and confidence cutoffs locked on earlier TRAIN. Primary +5 to +60 conditional direction with first and opposite hits through +60. Same paired weekly blocks. Descriptive intervals only.",
    )


def plan():
    return shared.build_plan(NAME, PARENT, FILES, protocol())


def check_result(out, p):
    return shared.check_fold(out, p, protocol(), FILES)


def measure(p, guard):
    return shared.measure_fold(p, guard, protocol(), FILES)
