"""Reconcile a registered five-query SIDE month before loading mature outcomes."""

import numpy as np

from gx1.audit import native_m5_prospective_issue_receipt_v1 as common
from gx1.audit import native_m5_prospective_month_score_v1 as calendar_owner
from gx1.audit import native_m5_prospective_side_issue_receipt_v1 as receipts
from gx1.audit import native_m5_prospective_side_score_v1 as side


def _need(ok, detail):
    if not ok:
        raise ValueError("PROSPECTIVE_SIDE_MONTH_" + detail)


def score_month(issued, receipt, calendar, coverage, *, expected_calendar_sha256, expected_coverage_sha256,
                expected_receipt_sha256, expected_source_evidence_sha256, expected_clock_evidence_sha256,
                expected_frozen_fit_sha256, load_mature_labels):
    """Check independently bound evidence and account for every common-mature slot.

    The caller authenticates the source, clock, frozen fit, and each missing-slot
    disposition. The deferred loader authenticates target identity, observed
    coverage and TEST-disjoint membership for the supplied target evidence hash.
    """
    delay_ns = calendar_owner._verify_calendar(calendar, expected_calendar_sha256)
    _need(calendar["frozen_fit_sha256"] == expected_frozen_fit_sha256, "CALENDAR_FROZEN_FIT")
    schedule = calendar_owner._verify_coverage(coverage, calendar, expected_calendar_sha256,
                                               expected_coverage_sha256)
    missing, missing_by_reason = calendar_owner._missing(coverage)
    timeframes = side.predictor.TIMEFRAMES

    if issued is None:
        _need(receipt is None and expected_receipt_sha256 is None and coverage["issued_receipt_sha256"] is None,
              "EMPTY_PUBLICATION")
        issued_axis = np.empty(0, dtype=np.int64)
        states = np.empty((0, len(timeframes)), dtype=np.int8)
    else:
        _need(expected_receipt_sha256 == coverage["issued_receipt_sha256"], "REGISTERED_PUBLICATION")
        target_sha256 = coverage["target_evidence_sha256"]
        _need(common._sha256(target_sha256), "MATURE_TARGET_EVIDENCE")
        frozen = receipts.verify_issue_receipt(
            issued, receipt, expected_receipt_sha256=expected_receipt_sha256,
            expected_source_evidence_sha256=expected_source_evidence_sha256,
            expected_clock_evidence_sha256=expected_clock_evidence_sha256,
            expected_frozen_fit_sha256=expected_frozen_fit_sha256,
            delayed_calendar_sha256=expected_calendar_sha256 if delay_ns else None,
            max_input_delay_ns=delay_ns,
        )
        issued_axis, states = frozen["issue_ns"], frozen["state_codes"]
        _need(issued_axis.size > 0, "EMPTY_PUBLICATION")

    eligible = schedule["eligible_issue_ns"]
    _need(np.array_equal(np.sort(np.concatenate((issued_axis, missing))), eligible), "EXACT_MONTH_PARTITION")
    if issued is None:
        blank = np.empty(0, dtype=np.bool_)
        support = {tf: side.metrics._support((blank,) * 4, slice(None)) for tf in timeframes}
        score, rank_witness = None, None
    else:
        score, rank_witness = side.score_issued_with_witness(
            frozen, load_mature_labels(target_sha256), observation_cutoff_ns=schedule["end_ns"],
        )
        support = {tf: score["targets"][tf]["support"] for tf in timeframes}

    scheduled = schedule["scheduled_issue_ns"]
    return {
        "month": coverage["month"],
        "calendar_sha256": expected_calendar_sha256,
        "coverage_sha256": expected_coverage_sha256,
        "issued_receipt_sha256": expected_receipt_sha256,
        "coverage": {
            "scheduled_slots": len(scheduled),
            "maturity_excluded_slots": len(scheduled) - len(eligible),
            "eligible_slots": len(eligible),
            "issued_slots": len(issued_axis),
            "missing_by_reason": missing_by_reason,
            "issued_origin_states": {
                tf: {state: int(np.count_nonzero(states[:, column] == code))
                     for code, state in enumerate(side.state_model.STATES)}
                for column, tf in enumerate(timeframes)
            },
        },
        "support_by_timeframe": support,
        "score": score,
        "rank_witness": rank_witness,
    }
