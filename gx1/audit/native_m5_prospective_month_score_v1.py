"""Reconcile the registered M15 issue calendar before opening mature labels."""

from datetime import datetime, timezone
import re

import numpy as np

from gx1.audit import native_m5_prospective_issue_receipt_v1 as receipts
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


CALENDAR_SCHEMA = "gx1_native_m5_prospective_utc_calendar_v1"
DELAYED_CALENDAR_SCHEMA = "gx1_native_m5_prospective_utc_calendar_v2"
COVERAGE_SCHEMA = "gx1_native_m5_prospective_month_coverage_v1"
MISSING_REASONS = ("INPUT_UNAVAILABLE", "INPUT_LATE", "PUBLICATION_UNPROVEN")
_MONTH = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DAY_NS = 86_400_000_000_000
_CALENDAR_FIELDS = {"schema_version", "months", "published_utc_ns", "clock_evidence_sha256", "frozen_fit_sha256"}
_COVERAGE_FIELDS = {
    "schema_version", "calendar_sha256", "month", "issued_receipt_sha256", "target_observation_cutoff_ns",
    "observed_utc_ns", "target_evidence_sha256", "maturity_clock_evidence_sha256", "missing_slots",
}
_MISSING_FIELDS = {"issue_ns", "reason", "evidence_sha256"}


def _need(ok, field):
    if not ok:
        raise ValueError("M15_PROSPECTIVE_MONTH_" + field)


def _month_bounds(month):
    _need(isinstance(month, str) and _MONTH.fullmatch(month) is not None, "EXACT_UTC_MONTH")
    year, number = (int(part) for part in month.split("-"))
    _need(1970 <= year <= 2262, "UTC_MONTH_RANGE")
    start = datetime(year, number, 1, tzinfo=timezone.utc)
    end = datetime(year + (number == 12), number % 12 + 1, 1, tzinfo=timezone.utc)
    start_ns, end_ns = ((instant - _EPOCH).days * _DAY_NS for instant in (start, end))
    _need(0 < start_ns < end_ns <= receipts._NS_MAX, "UTC_MONTH_RANGE")
    return start_ns, end_ns


def month_schedule(month):
    """Expected M5 closes and common-mature eligible issues on the fixed UTC calendar."""
    start_ns, end_ns = _month_bounds(month)
    closes = np.arange(start_ns, end_ns, TICK_NS, dtype=np.int64)
    scheduled = closes[~scheduled_weekly_closure_mask(closes - TICK_NS)]
    # Equivalent to issue + last lead < cutoff, without overflowing int64.
    eligible = scheduled[scheduled < end_ns - receipts._LAST_LEAD_NS]
    return {"start_ns": start_ns, "end_ns": end_ns, "scheduled_issue_ns": scheduled, "eligible_issue_ns": eligible}


def _verify_calendar(calendar, expected_sha256):
    _need(isinstance(calendar, dict), "CALENDAR_SCHEMA")
    schema = calendar.get("schema_version")
    delayed = schema == DELAYED_CALENDAR_SCHEMA
    fields = _CALENDAR_FIELDS | {"max_input_delay_ns"} if delayed else _CALENDAR_FIELDS
    _need(schema in (CALENDAR_SCHEMA, DELAYED_CALENDAR_SCHEMA) and set(calendar) == fields,
          "CALENDAR_SCHEMA")
    _need(receipts._sha256(expected_sha256) and canonical_json_sha256(calendar) == expected_sha256,
          "AUTHORIZED_CALENDAR")
    months = calendar["months"]
    _need(isinstance(months, list) and len(months) == 5, "FIVE_UTC_MONTHS")
    bounds = [_month_bounds(month) for month in months]
    _need(all(left[1] == right[0] for left, right in zip(bounds, bounds[1:])), "CONSECUTIVE_UTC_MONTHS")
    published = receipts._interval(calendar["published_utc_ns"], "calendar_publication")
    _need(published[1] < bounds[0][0], "CALENDAR_FROZEN_BEFORE_FIRST_MONTH")
    _need(all(receipts._sha256(calendar[k]) for k in ("clock_evidence_sha256", "frozen_fit_sha256")),
          "CALENDAR_PROOF_BINDINGS")
    delay_ns = calendar["max_input_delay_ns"] if delayed else 0
    receipts._require_input_delay(delay_ns, delayed=delayed)
    return delay_ns


def _verify_coverage(coverage, calendar, expected_calendar_sha256, expected_coverage_sha256):
    _need(isinstance(coverage, dict) and set(coverage) == _COVERAGE_FIELDS
          and coverage["schema_version"] == COVERAGE_SCHEMA, "COVERAGE_SCHEMA")
    _need(receipts._sha256(expected_coverage_sha256) and canonical_json_sha256(coverage) == expected_coverage_sha256,
          "AUTHORIZED_COVERAGE")
    month = coverage["month"]
    _need(coverage["calendar_sha256"] == expected_calendar_sha256 and month in calendar["months"], "REGISTERED_MONTH")
    schedule = month_schedule(month)
    cutoff = schedule["end_ns"]
    _need(type(coverage["target_observation_cutoff_ns"]) is int
          and coverage["target_observation_cutoff_ns"] == cutoff, "EXACT_OBSERVATION_CUTOFF")
    observed = receipts._interval(coverage["observed_utc_ns"], "month_observation")
    _need(observed[0] >= cutoff and receipts._sha256(coverage["maturity_clock_evidence_sha256"]), "MATURE_MONTH_PROOF")
    return schedule


def _missing(coverage):
    slots = coverage["missing_slots"]
    _need(isinstance(slots, list), "MISSING_SLOTS")
    counts = dict.fromkeys(MISSING_REASONS, 0)
    clock = []
    for slot in slots:
        _need(isinstance(slot, dict) and set(slot) == _MISSING_FIELDS
              and receipts._positive_ns(slot["issue_ns"]) and slot["reason"] in MISSING_REASONS
              and receipts._sha256(slot["evidence_sha256"]), "EXACT_MISSING_DISPOSITION")
        clock.append(slot["issue_ns"])
        counts[slot["reason"]] += 1
    issue = np.asarray(clock, dtype=np.int64)
    _need(np.all(issue[1:] > issue[:-1]), "EXACT_MISSING_SLOT_ORDER")
    return issue, counts


def score_month(issued, receipt, calendar, coverage, *, expected_calendar_sha256, expected_coverage_sha256,
                expected_receipt_sha256, load_mature_labels, expected_source_evidence_sha256=None,
                expected_clock_evidence_sha256=None):
    """Account for every common-mature slot before loading the month target.

    Expected digests come from the admitted plan and independent source/clock
    owners. In particular, the caller authenticates physical coverage and each
    missing disposition before trusting the coverage ledger. This function
    checks coverage and maturity against the registered calendar, not against
    the rows surviving in a forecast or target file. It passes the exact target
    evidence digest to the deferred loader, which authenticates the admitted
    target artifact before opening it. The compact known +15 rank rows are
    retained from that one score for the pooled calendar decision. A v2
    calendar records the cutoff before its first month and a v2 receipt
    also requires independent expected source and publication clock digests.
    """
    delay_ns = _verify_calendar(calendar, expected_calendar_sha256)
    schedule = _verify_coverage(coverage, calendar, expected_calendar_sha256, expected_coverage_sha256)
    missing, missing_by_reason = _missing(coverage)
    if issued is None:
        _need(receipt is None and expected_receipt_sha256 is None and coverage["issued_receipt_sha256"] is None,
              "EMPTY_PUBLICATION")
        issued_axis = np.empty(0, np.int64)
        unknown = 0
    else:
        _need(isinstance(receipt, dict) and receipts._sha256(expected_receipt_sha256)
              and expected_receipt_sha256 == coverage["issued_receipt_sha256"]
              and receipt.get("frozen_fit_sha256") == calendar["frozen_fit_sha256"], "REGISTERED_PUBLICATION")
        target_sha256 = coverage["target_evidence_sha256"]
        _need(receipts._sha256(target_sha256), "MATURE_TARGET_EVIDENCE")
        frozen = receipts._frozen_issued(issued)
        issued_axis = frozen["issue_ns"]
        unknown = int(np.count_nonzero(~frozen["direction_known"]))

    eligible = schedule["eligible_issue_ns"]
    _need(np.array_equal(np.sort(np.concatenate((issued_axis, missing))), eligible), "EXACT_MONTH_PARTITION")
    report, rank_witness = None, None
    if issued is not None:
        report, rank_witness = receipts._score_frozen_issued(
            frozen, receipt, expected_receipt_sha256=expected_receipt_sha256,
            load_mature_labels=lambda: load_mature_labels(target_sha256), retain_rank_witness=True,
            delayed_calendar_sha256=expected_calendar_sha256 if delay_ns else None,
            max_input_delay_ns=delay_ns,
            expected_source_evidence_sha256=expected_source_evidence_sha256,
            expected_clock_evidence_sha256=expected_clock_evidence_sha256,
        )
    scheduled = schedule["scheduled_issue_ns"]
    return {
        "month": coverage["month"],
        "calendar_sha256": expected_calendar_sha256,
        "coverage": {
            "scheduled_slots": len(scheduled),
            "maturity_excluded_slots": len(scheduled) - len(eligible),
            "eligible_slots": len(eligible), "issued_slots": len(issued_axis),
            "issued_unknown_start": unknown, "missing_by_reason": missing_by_reason,
        },
        "score": report,
        "rank_witness": rank_witness,
    }
