from copy import deepcopy

import pytest

from gx1.audit import native_m5_prospective_issue_receipt_v1 as turn_receipts
from gx1.audit import native_m5_prospective_month_score_v1 as turn_month
from gx1.audit import native_m5_prospective_side_issue_receipt_v1 as side_receipts
from gx1.audit import native_m5_prospective_side_month_score_v1 as side_month
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256
from tests.test_native_m5_prospective_issue_receipt_v1 import _receipt_case
from tests.test_native_m5_prospective_month_score_v1 import _calendar_and_coverage, _reject_label_load
from tests.test_native_m5_prospective_side_month_score_v1 import _case as _side_case


@pytest.fixture(params=("TURN", "SIDE"))
def path(request):
    return request.param


def _month_case(path):
    if path == "SIDE":
        issued, labels, receipt, calendar, coverage, _ = _side_case()
    else:
        labels, issued, receipt = _receipt_case()
        calendar, coverage, _ = _calendar_and_coverage(issued, receipt)
    return issued, labels, receipt, calendar, coverage


def _delayed_calendar(calendar):
    return {**calendar, "schema_version": turn_month.DELAYED_CALENDAR_SCHEMA, "max_input_delay_ns": 1}


def _delay_first_seen(receipt, issue_delta=1):
    for row in receipt["rows"]:
        issue = row["issue_ns"]
        row["tf_first_seen_upper_ns"][0] = issue + issue_delta
        row["input_ready_utc_ns"] = [issue + issue_delta, issue + issue_delta + 1]
        row["decision_utc_ns"] = [issue + issue_delta + 1, issue + issue_delta + 2]
        row["publication_utc_ns"] = [issue + issue_delta + 2, issue + issue_delta + 3]


def _publish(path, issued, receipt, calendar):
    owner = side_receipts if path == "SIDE" else turn_receipts
    calendar_sha = canonical_json_sha256(calendar)
    receipt.update(schema_version=owner.DELAYED_SCHEMA, calendar_sha256=calendar_sha)
    for index, row in enumerate(receipt["rows"]):
        if path == "SIDE":
            published = side_receipts.published_issue_sha256(
                issued, index, row, frozen_fit_sha256=receipt["frozen_fit_sha256"],
                delayed_calendar_sha256=calendar_sha, max_input_delay_ns=calendar["max_input_delay_ns"],
            )
        else:
            published = turn_receipts.delayed_published_issue_sha256(
                issued, index, row, frozen_fit_sha256=receipt["frozen_fit_sha256"], calendar_sha256=calendar_sha,
                max_input_delay_ns=calendar["max_input_delay_ns"],
            )
        row["published_issue_sha256"] = published


def _run(path, issued, receipt, calendar, coverage, *, loader=_reject_label_load, **overrides):
    month = side_month if path == "SIDE" else turn_month
    calendar_sha = canonical_json_sha256(calendar)
    receipt_sha = canonical_json_sha256(receipt)
    # Rebind the outer coverage to isolate the clock or independent-proof check.
    coverage = {**coverage, "calendar_sha256": calendar_sha, "issued_receipt_sha256": receipt_sha}
    expected = {
        "expected_calendar_sha256": calendar_sha,
        "expected_coverage_sha256": canonical_json_sha256(coverage),
        "expected_receipt_sha256": receipt_sha,
        "expected_source_evidence_sha256": receipt["source_evidence_sha256"],
        "expected_clock_evidence_sha256": receipt["clock_evidence_sha256"],
    }
    if path == "SIDE":
        expected["expected_frozen_fit_sha256"] = calendar["frozen_fit_sha256"]
    return month.score_month(issued, receipt, calendar, coverage, load_mature_labels=loader,
                            **{**expected, **overrides})


def test_one_nanosecond_delay_preserves_outputs_with_the_pinned_calendar(path):
    issued, labels, receipt, calendar, coverage = _month_case(path)
    baseline = _run(path, issued, receipt, calendar, coverage, loader=lambda _: labels)
    delayed = _delayed_calendar(calendar)
    receipt = deepcopy(receipt)
    _delay_first_seen(receipt)
    _publish(path, issued, receipt, delayed)
    loaded = []

    def load(target_evidence_sha256):
        loaded.append(target_evidence_sha256)
        return labels

    result = _run(path, issued, receipt, delayed, coverage, loader=load)
    assert loaded == [coverage["target_evidence_sha256"]]
    assert result["calendar_sha256"] == canonical_json_sha256(delayed)
    assert result["coverage"] == baseline["coverage"]
    assert result["score"] == baseline["score"]
    assert result["rank_witness"] == baseline["rank_witness"]


@pytest.mark.parametrize(("failure", "error"), [
    ("delay_budget_plus_one", "FIRST_SEEN_CUTOFF"),
    ("future_h4_close", "EXACT_TF_CLOSES"),
    ("publication_at_first_endpoint", "PUBLICATION_BEFORE_FIRST_ENDPOINT"),
    ("calendar_fork", "EXACT_AUTHORIZED_(EVIDENCE|DELAYED_CALENDAR)"),
    ("wrong_source_pin", "EXACT_AUTHORIZED_EVIDENCE"),
    ("late_calendar_registration", "CALENDAR_FROZEN_BEFORE_FIRST_MONTH"),
])
def test_delayed_month_rejects_invalid_evidence_before_labels(path, failure, error):
    issued, _, receipt, calendar, coverage = _month_case(path)
    delayed = _delayed_calendar(calendar)
    _delay_first_seen(receipt)
    row = receipt["rows"][0]
    issue = row["issue_ns"]
    expectations = {}
    if failure == "delay_budget_plus_one":
        _delay_first_seen(receipt, issue_delta=2)
    elif failure == "future_h4_close":
        h4 = receipt["timeframes"].index("H4")
        row["tf_close_ns"][h4] = row["tf_first_seen_upper_ns"][h4] = issue + 1
    elif failure == "publication_at_first_endpoint":
        endpoint = issue + turn_month.TICK_NS
        row["publication_utc_ns"] = [endpoint - 1, endpoint]
    elif failure == "wrong_source_pin":
        expectations["expected_source_evidence_sha256"] = "0" * 64
    elif failure == "late_calendar_registration":
        month_start = turn_month.month_schedule(coverage["month"])["start_ns"]
        delayed["published_utc_ns"] = [month_start - 1, month_start]

    publication_calendar = {**delayed, "max_input_delay_ns": 2} if failure == "calendar_fork" else delayed
    _publish(path, issued, receipt, publication_calendar)
    with pytest.raises(ValueError, match=error):
        _run(path, issued, receipt, delayed, coverage, **expectations)
