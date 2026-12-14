import json

import pytest

from gx1.audit import native_m5_prospective_side_month_score_v1 as monthly
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256
from tests.test_native_m5_prospective_month_score_v1 import MONTH, _calendar_and_coverage, _reject_label_load
from tests.test_native_m5_prospective_side_issue_receipt_v1 import CLOCK, FROZEN, SOURCE, _receipt
from tests.test_native_m5_prospective_side_score_v1 import _issued_and_labels


def _case(*, at_maturity_boundary=False):
    issued, labels, _ = _issued_and_labels()
    schedule = monthly.calendar_owner.month_schedule(MONTH)
    axis = schedule["eligible_issue_ns"][:len(issued["issue_ns"])].copy()
    if at_maturity_boundary:
        axis[-1] = schedule["end_ns"] - max(monthly.side.predictor.LEADS_MINUTES) * monthly.side.MINUTE_NS
    issued["issue_ns"] = axis
    labels["issue_ns"] = axis.copy()
    receipt = _receipt(issued)
    calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    return issued, labels, receipt, calendar, coverage, schedule


def _run(issued, receipt, calendar, coverage, *, loader=_reject_label_load, **overrides):
    return monthly.score_month(issued, receipt, calendar, coverage, load_mature_labels=loader, **{
        "expected_calendar_sha256": canonical_json_sha256(calendar),
        "expected_coverage_sha256": canonical_json_sha256(coverage),
        "expected_receipt_sha256": None if receipt is None else canonical_json_sha256(receipt),
        "expected_source_evidence_sha256": SOURCE,
        "expected_clock_evidence_sha256": CLOCK,
        "expected_frozen_fit_sha256": FROZEN,
        **overrides,
    })


def test_month_retains_exact_held_scores_and_accounts_for_every_slot():
    issued, labels, receipt, calendar, coverage, schedule = _case()
    opened = []

    def load(target_evidence_sha256):
        opened.append(target_evidence_sha256)
        return labels

    report = _run(issued, receipt, calendar, coverage, loader=load)
    assert opened == [coverage["target_evidence_sha256"]]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["month"] == MONTH
    assert report["calendar_sha256"] == canonical_json_sha256(calendar)
    assert report["coverage_sha256"] == canonical_json_sha256(coverage)
    assert report["issued_receipt_sha256"] == coverage["issued_receipt_sha256"]

    expected = monthly.side.score_issued(issued, labels, observation_cutoff_ns=schedule["end_ns"])
    assert report["score"] == expected
    witness = report["rank_witness"]
    assert set(witness) == {"issue_ns", "source_rows", "state_codes", "labels", "logits"}
    for key in ("issue_ns", "source_rows", "state_codes"):
        assert witness[key] == issued[key].tolist()
    assert witness["labels"] == {key: labels[key].tolist() for key in monthly.side.LABEL_FIELDS}
    assert expected["targets"]["D1"]["arms"]["candidate"]["joint"] is None
    assert witness["logits"]["D1"]["candidate"]["activity_logit"] is None

    summary = report["coverage"]
    assert summary["scheduled_slots"] == summary["eligible_slots"] + summary["maturity_excluded_slots"]
    assert summary["eligible_slots"] == summary["issued_slots"] + sum(summary["missing_by_reason"].values())
    assert summary["issued_slots"] == len(issued["issue_ns"])
    for tf, target in expected["targets"].items():
        assert report["support_by_timeframe"][tf] == target["support"]
        assert target["support"]["activity_UNKNOWN"] > 0
        assert target["support"]["active_side_UNKNOWN"] > 0
        assert sum(summary["issued_origin_states"][tf].values()) == summary["issued_slots"]


def test_attested_no_publication_keeps_zero_support_without_outcomes():
    calendar, coverage, schedule = _calendar_and_coverage(None, None, frozen_fit_sha256=FROZEN)
    report = _run(None, None, calendar, coverage)
    assert report["score"] is report["rank_witness"] is report["issued_receipt_sha256"] is None
    summary = report["coverage"]
    assert summary["issued_slots"] == 0
    assert sum(summary["missing_by_reason"].values()) == len(schedule["eligible_issue_ns"])
    for tf in monthly.side.predictor.TIMEFRAMES:
        assert report["support_by_timeframe"][tf] == dict.fromkeys(
            ("rows", "QUIET", "activity_UNKNOWN", "active_side_UNKNOWN", "UP", "DOWN"), 0,
        )
        assert summary["issued_origin_states"][tf] == dict.fromkeys(monthly.side.state_model.STATES, 0)


def test_signed_empty_forecast_is_not_an_attested_absence():
    issued, _, _, _, _, _ = _case()
    for field in ("issue_ns", "source_rows", "state_codes"):
        issued[field] = issued[field][:0]
    for arms in issued["forecasts"].values():
        for arm in arms.values():
            for field, value in arm.items():
                if field != "status" and value is not None:
                    arm[field] = value[:0]
    receipt = _receipt(issued)
    calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    with pytest.raises(ValueError, match="EMPTY_PUBLICATION"):
        _run(issued, receipt, calendar, coverage)


@pytest.mark.parametrize(("expectation", "error"), [
    ("expected_calendar_sha256", "AUTHORIZED_CALENDAR"),
    ("expected_coverage_sha256", "AUTHORIZED_COVERAGE"),
    ("expected_receipt_sha256", "REGISTERED_PUBLICATION"),
    ("expected_source_evidence_sha256", "EXACT_AUTHORIZED_EVIDENCE"),
    ("expected_clock_evidence_sha256", "EXACT_AUTHORIZED_EVIDENCE"),
    ("expected_frozen_fit_sha256", "CALENDAR_FROZEN_FIT"),
])
def test_independent_evidence_failure_precedes_the_target_loader(expectation, error):
    issued, _, receipt, calendar, coverage, _ = _case()
    with pytest.raises(ValueError, match=error):
        _run(issued, receipt, calendar, coverage, **{expectation: "0" * 64})


def test_complete_partition_and_observed_cutoff_precede_the_target_loader():
    issued, _, receipt, calendar, coverage, schedule = _case()
    with pytest.raises(ValueError, match="MATURE_MONTH_PROOF"):
        _run(issued, receipt, calendar, {**coverage, "observed_utc_ns": [schedule["end_ns"] - 1, schedule["end_ns"]]})
    with pytest.raises(ValueError, match="EXACT_MONTH_PARTITION"):
        _run(issued, receipt, calendar, {**coverage, "missing_slots": coverage["missing_slots"][1:]})


def test_publication_with_day_lead_at_exact_month_end_is_excluded_before_loading():
    issued, _, receipt, calendar, coverage, _ = _case(at_maturity_boundary=True)
    with pytest.raises(ValueError, match="EXACT_MONTH_PARTITION"):
        _run(issued, receipt, calendar, coverage)
