"""Frozen calendar and clustered score controls on synthetic TRAIN axes."""

import copy
import json

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_compact_blocks_v1 as j
from tests.test_native_m5_passage_scale_transfer_v1 import cohort as cohort


def toy():
    times = np.array(j.MONTHS, dtype="datetime64[ns]").astype(np.int64)
    issue = (times[:, None] + np.arange(12) * j.a.base.BAR).ravel()
    score = np.tile([1.0, 1.0, -1.0, -1.0], len(issue) // 4)
    last = np.tile([1, -1, 1, -1], len(issue) // 4)
    return issue, score, score > 0, last


def test_hand_count_same_sign_and_ties():
    score = np.array([1, 2, 2, -1])
    up = np.array([True, False, True, False])
    last = np.array([1, 1, -1, -1])
    z = j.cell(score, up, last)
    assert (z["rows"], z["up"], z["positive"], z["correct"], z["last"]) == (
        4,
        2,
        3,
        3,
        2,
    )
    assert (z["pairs"], z["wins2"], z["same_pairs"], z["same_wins2"]) == (4, 5, 2, 2)
    assert z["marginal_excess"] == 1


def test_complete_calendar_offsets_and_known_quarter_effect():
    issue, score, up, last = toy()
    out = j.calendar(issue, score, up, last)
    assert out["summary"]["stable"] and len(out["months"]) == 48
    assert all(v["rows"] == 48 for v in out["offsets"].values())
    for name, values in out["summary"]["metrics"].items():
        if name != "brier":
            assert values["value"] == values["low"] == values["high"] == 0.5
    # One completely reversed quarter. The .025 and .975 quantiles correspond
    # to three and zero copies when 16 quarters are drawn with replacement.
    up[:36] = ~up[:36]
    out = j.calendar(issue, score, up, last)
    metric = out["summary"]["metrics"]["auc_excess"]
    assert (metric["value"], metric["low"], metric["high"]) == (0.4375, 0.3125, 0.5)
    assert metric["positive_months"] == 45 and metric["years"] == [0.25, 0.5, 0.5, 0.5]
    assert out["summary"] == j.summarize(dict(reversed(list(out["months"].items()))))
    json.dumps(out, allow_nan=False)


def test_pooled_artifact_is_not_monthly_discrimination():
    issue, score, up, last = toy()
    score = np.repeat(np.tile([1.0, -1.0], 24), 12)
    up = np.tile([True] * 10 + [False] * 2 + [True] * 2 + [False] * 10, 24)
    assert j.dm.rank(score, up)["auc"] > 0.8
    result = j.calendar(issue, score, up, last)["summary"]
    assert not result["stable"]
    for k in ("auc_excess", "within_month", "same_last_auc_excess"):
        assert result["metrics"][k]["value"] == 0


@pytest.mark.parametrize(
    "case", ["clock", "duplicate", "outside", "zero", "nan", "last", "one_side"]
)
def test_bad_calendar_or_forecast_fails(case):
    issue, score, up, last = toy()
    if case == "clock":
        issue[0] += 1
    if case == "duplicate":
        issue[0] = issue[1]
    if case == "outside":
        issue[0] -= j.a.base.BAR
    if case == "zero":
        score[-1] = 0
    if case == "nan":
        score[-1] = np.nan
    if case == "last":
        last[-1] = 2
    if case == "one_side":
        up[:12] = False
    with pytest.raises(ValueError, match="BLOCK_"):
        j.calendar(issue, score, up, last)


def test_calendar_population_totals_and_fail_closed():
    issue, score, up, last = toy()
    report = j.calendar(issue, score, up, last)
    v = dict(
        rows=len(up),
        up=int(up.sum()),
        compact=j.dm.forecast_stats(score, up),
        last=j.dm.stats(last, up),
    )
    expect = {k: dict(paired=v, available=v) for k in j.dm.SCALES}
    sections = {k: dict(paired=report, available=report) for k in j.dm.SCALES}
    assert j.validate_sections(sections, expect)
    bad = copy.deepcopy(sections)
    bad["M5"]["available"]["offsets"]["5"]["correct"] += 1
    with pytest.raises(ValueError, match="BLOCK_TOTAL"):
        j.validate_sections(bad, expect)
    report["summary"]["metrics"]["vs_last"]["low"] = -1.0
    with pytest.raises(ValueError, match="BLOCK_SUMMARY"):
        j.validate_sections(sections, expect)


def test_label_mask_and_exact_score_replay(cohort):
    tape, pack, clock, z, _, old_index, split = cohort
    logits = torch.cat([split[s]["compact"] for s in old_index])
    logits[:, :, 1] += 0.125
    index = {"unvisited": np.arange(len(clock))}
    target = j.a.tensors(z)
    unit = j.a.first.competing_passage(
        tape, pack, j.a.base.FIT_END, delay=1, unit_atr_tf="M5"
    )
    support = j.w.digest(
        dict(
            issue_ns=pack["issue_ns"],
            source_rows=pack["source_rows"],
            **{
                f: unit[f]
                for f in ("outcome", "event_lead", "risk_end_lead", "atr_asof")
            },
        )
    )
    scores = j.dm.issue_scores(logits, clock)[0]
    axis = dict(
        source_rows=pack["source_rows"],
        last=pack["current_sign"] - 1,
        compact=scores,
        sequence=scores,
        year=np.full(len(clock), 2021),
    )
    for name, data in zip(j.dm.SCALES, (z, unit), strict=True):
        axis[name + "_code"] = data["outcome"]
        axis[name + "_end"] = data["risk_end_lead"]
        axis[name + "_marks"] = np.ones((len(clock), 2))
    ref = dict(
        support={"M5": support},
        unvisited=dict(
            source_rows_sha256=j.dx.sha(axis["source_rows"]),
            by_minute={"60": j.dm.compare(axis, 60)},
        ),
    )
    args = pack, target, clock, logits, tape, index, ref
    checked = j.checked_axis(*args)
    assert np.array_equal(checked["score"], scores[:, 3], equal_nan=True)
    ref["support"]["M5"] = "0" * 64
    with pytest.raises(ValueError, match="BLOCK_UNIT"):
        j.checked_axis(*args)
    ref["support"]["M5"] = support
    logits[:, :, 1] *= -1
    with pytest.raises(ValueError, match="BLOCK_REPLAY"):
        j.checked_axis(*args)


def test_missing_january_preserves_quarters_and_actual_year_weights():
    issue, score, up, last = (v[12:] for v in toy())
    counts = j.supported_months(issue)
    assert len(counts) == 47 and "2021-01" not in counts
    up[:24] = ~up[:24]
    report = j.calendar(issue, score, up, last, support=tuple(counts))
    assert len(report["months"]) == 47
    metric = report["summary"]["metrics"]["auc_excess"]
    assert metric["positive_months"] == 45 and not metric["zero_months"]
    assert metric["years"] == pytest.approx([0.5 - 2 / 11, 0.5, 0.5, 0.5])
    assert metric["value"] == pytest.approx(0.5 - 2 / 47)
    # With three copies of Q1 there are six reversed and 39 correct months.
    assert metric["low"] == pytest.approx(0.5 - 6 / 45)
    assert metric["high"] == 0.5
    with pytest.raises(ValueError, match="BLOCK_PERIOD"):
        j.calendar(issue[12:], score[12:], up[12:], last[12:], support=tuple(counts))


def test_other_missing_month_and_unexpected_january_are_rejected():
    issue, *_ = toy()
    for rows in (issue, issue[24:], np.delete(issue[12:], np.arange(24, 36))):
        with pytest.raises(ValueError, match="BLOCK_UNVISITED_CALENDAR"):
            j.supported_months(rows)
