import numpy as np
import pytest

from gx1.audit import native_m5_prospective_five_month_score_v1 as five
from gx1.audit import native_m5_prospective_month_score_v1 as monthly
from gx1.audit import native_m5_prospective_turn_score_v1 as turn
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256
from tests.test_native_m5_prospective_month_score_v1 import (
    _calendar_and_coverage, _run as _run_month, _subset_with_missing_issue,
)


MONTHS = ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05")
TICK = turn.targets.TICK_NS
M15 = turn.TIMEFRAME_INDEX
ARMS = turn.score.ARMS


def _calendar():
    start = monthly.month_schedule(MONTHS[0])["start_ns"]
    return {
        "schema_version": monthly.CALENDAR_SCHEMA, "months": list(MONTHS),
        "published_utc_ns": [start - 2, start - 1], "clock_evidence_sha256": "a" * 64, "frozen_fit_sha256": "b" * 64,
    }


def _coverage(schedule, issued, unknown):
    eligible = len(schedule["eligible_issue_ns"])
    missing = dict.fromkeys(monthly.MISSING_REASONS, 0)
    missing["INPUT_UNAVAILABLE"] = eligible - issued
    return {
        "scheduled_slots": len(schedule["scheduled_issue_ns"]),
        "maturity_excluded_slots": len(schedule["scheduled_issue_ns"]) - eligible,
        "eligible_slots": eligible, "issued_slots": issued, "issued_unknown_start": unknown,
        "missing_by_reason": missing,
    }


def _month(calendar, index, *, offset=0., up_unranked=False, up_single_class=False, ranked_own_state=False):
    month = MONTHS[index]
    schedule = monthly.month_schedule(month)
    # Two classes per start direction and one published UNKNOWN. Vary month sizes.
    hit = np.r_[np.tile([False, True, False, True], index + 1), False]
    start_up = np.r_[np.tile([False, False, True, True], index + 1), False]
    if up_single_class:
        hit |= start_up
    known = np.arange(len(hit)) < len(hit) - 1
    issue = schedule["eligible_issue_ns"][:len(hit)]
    rows = 100 * (index + 1) + np.arange(len(hit), dtype=np.int64)
    labels = {
        key: np.zeros(turn.targets._direction_path_shape(key, len(hit)), dtype=turn.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
        for key in turn.TARGET_KEYS
    }
    labels["issue_ns"] = issue
    labels["source_rows"] = rows
    labels["current_activity_known"][:, M15] = True
    labels["current_activity"][:, M15] = hit if ranked_own_state else known
    labels["current_up"][:, M15] = start_up
    labels["current_direction_known"][:, M15] = known
    labels["issue_direction_known"][:, M15] = known
    labels["first_event_observed"][:, M15] = hit
    labels["first_event_time_ns"].fill(-1)
    labels["first_event_source_rows"].fill(-1)
    labels["risk_known_through_ns"].fill(-1)
    labels["first_event_time_ns"][hit, M15] = issue[hit] + TICK
    labels["first_event_source_rows"][hit, M15] = rows[hit] + 1
    labels["first_event_id"][hit, M15] = [f"{month}-event-{row}".encode() for row in rows[hit]]
    labels["risk_known_through_ns"][known, M15] = issue[known] + 3 * TICK

    candidate = np.where(hit, 2., -2.) + offset
    if up_unranked:
        candidate[start_up] = 0.
    own = np.where(hit, 0.5, -0.25) if ranked_own_state else np.where(start_up, 0.25, -0.2)
    values = np.stack((np.full(len(hit), -0.5), own, candidate))
    values[:, ~known] = np.nan
    issued = {
        "timeframe": turn.TIMEFRAME, "arms": ARMS, "horizons_minutes": turn.score.HORIZONS,
        "issue_ns": issue, "source_rows": rows, "direction_known": known, "current_up": start_up,
        "current_activity": labels["current_activity"][:, M15],
        "current_activity_known": labels["current_activity_known"][:, M15],
        "state_code": turn.score.prior.own_state(labels, M15),
        "logits": np.broadcast_to(values[:, :, None], (len(ARMS), len(hit), len(turn.score.HORIZONS))),
    }
    score = turn.score_issued(labels, issued)
    witness = {
        "issue_ns": issue[known].tolist(), "source_rows": rows[known].tolist(),
        "start_up": start_up[known].tolist(), "hit": hit[known].tolist(),
        "event_ids": [key.decode("ascii") for key in labels["first_event_id"][known, M15]],
        "event_ns": labels["first_event_time_ns"][known, M15].tolist(),
        "logits": {arm: values[i, known].tolist() for i, arm in enumerate(ARMS)},
    }
    return {
        "month": month, "calendar_sha256": canonical_json_sha256(calendar),
        "coverage": _coverage(schedule, len(issue), 1), "score": score, "rank_witness": witness,
    }


def _empty(calendar, month):
    return {
        "month": month, "calendar_sha256": canonical_json_sha256(calendar),
        "coverage": _coverage(monthly.month_schedule(month), 0, 0), "score": None, "rank_witness": None,
    }


def _five_reports(calendar, **kwargs):
    return {month: _month(calendar, index, **kwargs) for index, month in enumerate(MONTHS)}


def _decide(calendar, months):
    return five.decide(
        calendar, months, expected_calendar_sha256=canonical_json_sha256(calendar),
        expected_month_sha256={name: canonical_json_sha256(report) for name, report in months.items()},
    )


def test_pooled_rank_crosses_months_and_proper_scores_use_exact_denominators(monkeypatch):
    calendar = _calendar()
    months = {month: _month(calendar, index, offset=8. * (index - 2)) for index, month in enumerate(MONTHS)}

    def reject_replay(*_args, **_kwargs):
        pytest.fail("Five-month aggregation must only use released evidence")

    monkeypatch.setattr(turn, "score_issued", reject_replay)
    monkeypatch.setattr(np, "load", reject_replay)
    result = _decide(calendar, months)
    reports = list(months.values())
    candidate = np.concatenate([month["rank_witness"]["logits"]["candidate"] for month in reports])
    hit = np.concatenate([month["rank_witness"]["hit"] for month in reports])
    differences = candidate[hit, None] - candidate[None, ~hit]
    expected_auc = float(((differences > 0) + 0.5 * (differences == 0)).mean())
    assert all(month["score"]["native_query"]["arms"]["candidate"]["AUC"] == 1. for month in reports)
    assert expected_auc < 1.
    assert result["pooled"]["native_query"]["arms"]["candidate"]["AUC"] == pytest.approx(expected_auc)

    collected = [month["score"]["pooled"] for month in reports]
    total_known = sum(month["support"]["known_count"] for month in collected)
    pooled = result["pooled"]["all_horizons"]
    assert pooled["support"]["known_count"] == total_known
    for metric in ("NLL", "Brier"):
        sums = [month["arms"]["candidate"][metric + "_sum"] for month in collected]
        assert pooled["arms"]["candidate"][metric + "_sum"] == pytest.approx(sum(sums))
        assert pooled["arms"]["candidate"][metric] == pytest.approx(sum(sums) / total_known)
        mean_of_months = np.mean([month["arms"]["candidate"][metric] for month in collected])
        assert pooled["arms"]["candidate"][metric] != pytest.approx(mean_of_months)
    assert result["coverage"]["issued_unknown_start"] == 5


def test_both_start_directions_are_required_even_with_pooled_rank_gain():
    calendar = _calendar()
    result = _decide(calendar, _five_reports(calendar, up_unranked=True))
    query = result["pooled"]["native_query"]
    assert query["arms"]["candidate"]["AUC"] > query["arms"]["prefix_prior"]["AUC"]
    assert query["by_issue_mode"]["DOWN"]["arms"]["candidate"]["AUC"] == 1.
    assert query["by_issue_mode"]["UP"]["arms"]["candidate"]["AUC"] == 0.5
    assert not result["passes"] and not result["references"]["prefix_prior"]["pooled_pass"]
    assert result["references"]["prefix_prior"]["months_passed"] == []


def test_single_class_inside_known_start_direction_cannot_qualify():
    calendar = _calendar()
    result = _decide(calendar, _five_reports(calendar, up_single_class=True))
    query = result["pooled"]["native_query"]
    assert query["arms"]["candidate"]["AUC"] == 1.
    assert query["by_issue_mode"]["DOWN"]["arms"]["candidate"]["AUC"] == 1.
    upward = query["by_issue_mode"]["UP"]
    assert upward["support"]["positive_count"] > 0 and upward["support"]["negative_count"] == 0
    assert upward["arms"]["candidate"]["AUC"] is None
    assert not result["passes"]
    assert all(not value["pooled_pass"] and value["months_passed"] == [] for value in result["references"].values())


def test_candidate_must_beat_each_reference_separately():
    calendar = _calendar()
    result = _decide(calendar, _five_reports(calendar, ranked_own_state=True))
    assert not result["passes"]
    assert result["references"]["prefix_prior"]["passes"]
    assert result["references"]["prefix_prior"]["months_passed"] == list(MONTHS)
    assert not result["references"]["own_state"]["passes"]
    assert result["references"]["own_state"]["months_passed"] == []


@pytest.mark.parametrize(("empty_count", "qualifies"), [(2, True), (3, False)])
def test_authorized_empty_months_still_count_in_fixed_five_month_decision(empty_count, qualifies):
    calendar = _calendar()
    reports = _five_reports(calendar)
    for month in MONTHS[:empty_count]:
        reports[month] = _empty(calendar, month)
    result = _decide(calendar, reports)
    assert result["passes"] is qualifies
    assert list(result["monthly_coverage"]) == list(MONTHS)
    assert result["coverage"]["eligible_slots"] == sum(report["coverage"]["eligible_slots"] for report in reports.values())
    for reference in result["references"].values():
        assert reference["pooled_pass"]
        assert reference["months_passed"] == list(MONTHS[empty_count:])


@pytest.mark.parametrize(("problem", "reason"), [
    ("missing_month", "EXACT_FIVE_MONTH_PRODUCTS"),
    ("wrong_digest", "AUTHENTIC_MONTH_PRODUCT"),
    ("witness_disagrees", "RANK_WITNESS_SCORE"),
])
def test_bound_month_reports_cannot_disappear_or_change(problem, reason):
    calendar = _calendar()
    reports = _five_reports(calendar)
    expected = {name: canonical_json_sha256(report) for name, report in reports.items()}
    if problem == "missing_month":
        del reports[MONTHS[0]]
        del expected[MONTHS[0]]
    elif problem == "wrong_digest":
        expected[MONTHS[0]] = "f" * 64
    else:
        reports[MONTHS[0]]["rank_witness"]["logits"]["candidate"][0] -= 0.25
        expected[MONTHS[0]] = canonical_json_sha256(reports[MONTHS[0]])
    with pytest.raises(ValueError, match=reason):
        five.decide(calendar, reports, expected_calendar_sha256=canonical_json_sha256(calendar),
                    expected_month_sha256=expected)

def test_public_month_score_witness_enters_five_month_gate_without_outcome_reload():
    labels, _, issued, receipt, positions = _subset_with_missing_issue()
    calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    issued_labels = {key: array[positions] for key, array in labels.items()}
    published = _run_month(issued, receipt, calendar, coverage, loader=lambda _: issued_labels)
    reports = {name: _empty(calendar, name) for name in MONTHS}
    reports[published["month"]] = published
    result = _decide(calendar, reports)
    assert not result["passes"]
    assert result["pooled"]["native_query"] == published["score"]["native_query"]
    assert result["coverage"]["issued_slots"] == len(issued["issue_ns"])
    assert result["coverage"]["issued_unknown_start"] == 1
