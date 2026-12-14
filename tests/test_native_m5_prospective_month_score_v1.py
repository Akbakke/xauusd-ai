import numpy as np
import pytest

from gx1.audit import native_m5_prospective_issue_receipt_v1 as receipts
from gx1.audit import native_m5_prospective_month_score_v1 as month_score
from gx1.audit import native_m5_prospective_turn_score_v1 as turn
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256
from tests.test_native_m5_prospective_issue_receipt_v1 import _receipt_case


TICK = turn.targets.TICK_NS


def _subset_with_missing_issue():
    labels, original, receipt = _receipt_case()
    missing = 1
    positions = np.arange(len(original["issue_ns"])) != missing
    assert original["direction_known"][missing]
    assert not original["direction_known"][4] and positions[4]
    issued = {
        key: (value[:, positions] if key == "logits" else value[positions]) if isinstance(value, np.ndarray) else value
        for key, value in original.items()
    }
    receipt["rows"] = [row for i, row in enumerate(receipt["rows"]) if positions[i]]
    receipt["issued_sha256"] = receipts.issued_batch_sha256(issued)
    for index, row in enumerate(receipt["rows"]):
        assert row["published_issue_sha256"] == receipts.issued_row_sha256(issued, index)
    return labels, original, issued, receipt, positions


def _reject_label_load(*_args, **_kwargs):
    pytest.fail("Invalid monthly coverage must fail before loading outcomes")


MONTH = "2026-01"
REASONS = ("INPUT_UNAVAILABLE", "INPUT_LATE", "PUBLICATION_UNPROVEN")


def _utc_ns(value):
    return int(np.datetime64(value, "ns").astype(np.int64))


def _missing(slots, issued):
    published = set() if issued is None else set(issued["issue_ns"])
    return [
        {"issue_ns": int(slot), "reason": REASONS[index % len(REASONS)], "evidence_sha256": "d" * 64}
        for index, slot in enumerate(slot for slot in slots if slot not in published)
    ]


def _calendar_and_coverage(issued, receipt, *, frozen_fit_sha256=None):
    schedule = month_score.month_schedule(MONTH)
    end = schedule["end_ns"]
    calendar = {
        "schema_version": month_score.CALENDAR_SCHEMA,
        "months": ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"],
        "published_utc_ns": [schedule["start_ns"] - 2, schedule["start_ns"] - 1],
        "clock_evidence_sha256": "a" * 64,
        "frozen_fit_sha256": frozen_fit_sha256 if receipt is None else receipt["frozen_fit_sha256"],
    }
    coverage = {
        "schema_version": month_score.COVERAGE_SCHEMA,
        "calendar_sha256": canonical_json_sha256(calendar),
        "month": MONTH,
        "issued_receipt_sha256": None if receipt is None else canonical_json_sha256(receipt),
        "target_observation_cutoff_ns": end,
        "observed_utc_ns": [end, end + 1],
        "target_evidence_sha256": "b" * 64,
        "maturity_clock_evidence_sha256": "c" * 64,
        "missing_slots": _missing(schedule["eligible_issue_ns"], issued),
    }
    return calendar, coverage, schedule


def _run(issued, receipt, calendar, coverage, *, loader=_reject_label_load):
    return month_score.score_month(
        issued, receipt, calendar, coverage,
        expected_calendar_sha256=canonical_json_sha256(calendar),
        expected_coverage_sha256=canonical_json_sha256(coverage),
        expected_receipt_sha256=None if receipt is None else canonical_json_sha256(receipt),
        load_mature_labels=loader,
    )


@pytest.mark.parametrize(("month", "friday", "sunday"), [
    ("2026-01", "2026-01-09T22:00:00", "2026-01-11T23:00:00"),
    ("2026-04", "2026-04-10T21:00:00", "2026-04-12T22:00:00"),
])
def test_schedule_uses_source_bar_start_and_new_york_weekly_closure(month, friday, sunday):
    scheduled = set(month_score.month_schedule(month)["scheduled_issue_ns"])
    friday_close = _utc_ns(friday)
    sunday_open = _utc_ns(sunday)
    assert friday_close in scheduled
    assert friday_close + TICK not in scheduled
    assert sunday_open not in scheduled
    assert sunday_open + TICK in scheduled


def test_full_day_horizon_uses_exclusive_month_end():
    schedule = month_score.month_schedule("2026-04")
    scheduled = set(schedule["scheduled_issue_ns"])
    eligible = set(schedule["eligible_issue_ns"])
    equality = _utc_ns("2026-04-30T00:00:00")
    assert schedule["end_ns"] == _utc_ns("2026-05-01T00:00:00")
    assert equality in scheduled and equality not in eligible
    assert equality - TICK in eligible
    assert max(eligible) == equality - TICK


def test_month_counts_missing_separately_from_issued_unknown(monkeypatch):
    labels, full, issued, receipt, positions = _subset_with_missing_issue()
    calendar, coverage, schedule = _calendar_and_coverage(issued, receipt)
    missing = {slot["issue_ns"] for slot in coverage["missing_slots"]}
    assert int(full["issue_ns"][1]) in missing and int(full["issue_ns"][4]) not in missing
    issued_labels = {key: array[positions] for key, array in labels.items()}
    expected = turn.score_issued(issued_labels, issued)
    calls = []

    def load(target_evidence_sha256):
        calls.append(target_evidence_sha256)
        return issued_labels

    def reject_curves(*_args, **_kwargs):
        pytest.fail("Monthly scoring must use the saved curves")

    monkeypatch.setattr(turn.score.loss, "turn_curve_logits", reject_curves)
    report = _run(issued, receipt, calendar, coverage, loader=load)
    assert calls == [coverage["target_evidence_sha256"]]
    assert report["month"] == MONTH and report["score"] == expected
    summary = report["coverage"]
    assert summary["scheduled_slots"] == len(schedule["scheduled_issue_ns"])
    assert summary["eligible_slots"] == len(schedule["eligible_issue_ns"])
    assert summary["maturity_excluded_slots"] == summary["scheduled_slots"] - summary["eligible_slots"]
    assert summary["issued_slots"] == len(issued["issue_ns"])
    assert summary["issued_unknown_start"] == 1
    assert sum(summary["missing_by_reason"].values()) == len(missing)
    assert summary["issued_slots"] + len(missing) == summary["eligible_slots"]
    assert report["score"]["native_query"]["support"]["unknown_issue_mode_count"] == 1


def test_all_missing_month_is_coverage_without_scoring_or_label_load():
    calendar, coverage, schedule = _calendar_and_coverage(None, None, frozen_fit_sha256="f" * 64)
    report = _run(None, None, calendar, coverage)
    assert report["month"] == MONTH and report["score"] is None
    summary = report["coverage"]
    assert summary["issued_slots"] == summary["issued_unknown_start"] == 0
    assert sum(summary["missing_by_reason"].values()) == summary["eligible_slots"] == len(schedule["eligible_issue_ns"])


@pytest.mark.parametrize(("problem", "reason"), [
    ("duplicate", "EXACT_MISSING_SLOT_ORDER"),
    ("omitted", "EXACT_MONTH_PARTITION"),
    ("overlapping", "EXACT_MONTH_PARTITION"),
    ("closed_session", "EXACT_MONTH_PARTITION"),
    ("unknown_as_missing", "EXACT_MISSING_DISPOSITION"),
])
def test_exact_denominator_partition_precedes_label_load(problem, reason):
    _, _, issued, receipt, _ = _subset_with_missing_issue()
    calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    missing = coverage["missing_slots"]
    if problem == "duplicate":
        missing.insert(0, missing[0].copy())
    elif problem == "omitted":
        missing.pop()
    elif problem == "unknown_as_missing":
        missing[0]["reason"] = "UNKNOWN"
    else:
        wrong = int(issued["issue_ns"][0]) if problem == "overlapping" else _utc_ns("2026-01-10T12:00:00")
        missing.append({**missing[0], "issue_ns": wrong})
        missing.sort(key=lambda slot: slot["issue_ns"])
    with pytest.raises(ValueError, match=reason):
        _run(issued, receipt, calendar, coverage)


@pytest.mark.parametrize(("problem", "reason"), [
    ("observation_too_early", "MATURE_MONTH_PROOF"),
    ("wrong_target_cutoff", "EXACT_OBSERVATION_CUTOFF"),
    ("late_calendar", "CALENDAR_FROZEN_BEFORE_FIRST_MONTH"),
    ("skipped_month", "CONSECUTIVE_UTC_MONTHS"),
])
def test_authentic_but_invalid_maturity_or_calendar_never_loads_labels(problem, reason):
    _, _, issued, receipt, _ = _subset_with_missing_issue()
    calendar, coverage, schedule = _calendar_and_coverage(issued, receipt)
    if problem == "observation_too_early":
        coverage["observed_utc_ns"] = [schedule["end_ns"] - 1, schedule["end_ns"]]
    elif problem == "wrong_target_cutoff":
        coverage["target_observation_cutoff_ns"] -= TICK
    elif problem == "late_calendar":
        calendar["published_utc_ns"][1] = schedule["start_ns"]
    else:
        calendar["months"][2] = "2026-06"
    coverage["calendar_sha256"] = canonical_json_sha256(calendar)
    with pytest.raises(ValueError, match=reason):
        _run(issued, receipt, calendar, coverage)


def test_month_cannot_score_a_receipt_for_another_frozen_fit():
    _, _, issued, receipt, _ = _subset_with_missing_issue()
    calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    receipt["frozen_fit_sha256"] = "f" * 64
    coverage["issued_receipt_sha256"] = canonical_json_sha256(receipt)
    with pytest.raises(ValueError, match="REGISTERED_PUBLICATION"):
        _run(issued, receipt, calendar, coverage)


@pytest.mark.parametrize("document", ["calendar", "coverage"])
def test_well_formed_fork_cannot_replace_registered_month_evidence(document):
    _, _, issued, receipt, _ = _subset_with_missing_issue()
    calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    calendar_hash = canonical_json_sha256(calendar)
    coverage_hash = canonical_json_sha256(coverage)
    if document == "calendar":
        calendar["clock_evidence_sha256"] = "f" * 64
    else:
        coverage["target_evidence_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="AUTHORIZED_CALENDAR" if document == "calendar" else "AUTHORIZED_COVERAGE"):
        month_score.score_month(
            issued, receipt, calendar, coverage, expected_calendar_sha256=calendar_hash,
            expected_coverage_sha256=coverage_hash, expected_receipt_sha256=canonical_json_sha256(receipt),
            load_mature_labels=_reject_label_load,
        )
