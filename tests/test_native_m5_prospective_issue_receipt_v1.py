import hashlib

import numpy as np
import pandas as pd
import pytest

from gx1.audit import native_m5_prospective_issue_receipt_v1 as receipts
from gx1.audit import native_m5_prospective_turn_score_v1 as scoring
from gx1.features.htf_features import multi_tf_bar_label
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256
from tests.test_native_m5_prospective_turn_score_v1 import _issued_case


TICK = scoring.targets.TICK_NS
TIMEFRAMES = scoring.score.TIMEFRAMES


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _receipt_case():
    labels, _, _, issued = _issued_case()
    axes = pd.to_datetime(issued["issue_ns"], utc=True)
    close_by_tf = np.column_stack([multi_tf_bar_label(axes, tf).asi8 for tf in TIMEFRAMES])
    rows = []
    for index, (issue, source_row, closes) in enumerate(zip(issued["issue_ns"], issued["source_rows"], close_by_tf)):
        issue = int(issue)
        rows.append({
            "issue_ns": issue, "source_row": int(source_row),
            "published_issue_sha256": receipts.issued_row_sha256(issued, index),
            "tf_close_ns": closes.tolist(),
            "tf_first_seen_upper_ns": closes.tolist(),
            "tf_input_sha256": [_digest(f"input {tf} {ns}") for tf, ns in zip(TIMEFRAMES, closes)],
            "input_ready_utc_ns": [issue + 10, issue + 20],
            "decision_utc_ns": [issue + 30, issue + 40],
            "publication_utc_ns": [issue + 50, issue + 60],
        })
    receipt = {
        "schema_version": receipts.SCHEMA, "timeframes": list(TIMEFRAMES),
        "source_evidence_sha256": _digest("source"),
        "clock_evidence_sha256": _digest("clock"),
        "frozen_fit_sha256": _digest("fit"),
        "issued_sha256": receipts.issued_batch_sha256(issued),
        "rows": rows,
    }
    return labels, issued, receipt


def _reject_label_load():
    pytest.fail("A rejected receipt must not open mature labels")


def test_valid_receipt_scores_identical_saved_curves_once(monkeypatch):
    labels, issued, receipt = _receipt_case()
    expected = scoring.score_issued(labels, issued)
    digest = canonical_json_sha256(receipt)
    calls = []

    def load_mature_labels():
        calls.append("loaded")
        return labels

    def reject_curves(*_args, **_kwargs):
        pytest.fail("Receipt-backed scoring must not recompute curves")

    monkeypatch.setattr(scoring.score.loss, "turn_curve_logits", reject_curves)
    actual = receipts.score_verified_issued(
        issued, receipt, expected_receipt_sha256=digest, load_mature_labels=load_mature_labels,
    )
    assert calls == ["loaded"]
    assert actual == expected
    assert actual["native_query"]["support"]["unknown_issue_mode_count"] == 1


@pytest.mark.parametrize(("field", "column", "bound", "reason"), [
    ("tf_close_ns", 0, "before_issue", "EXACT_TF_CLOSES"),
    ("tf_close_ns", 4, "just_after_issue", "EXACT_TF_CLOSES"),
    ("tf_first_seen_upper_ns", 4, "just_after_issue", "FIRST_SEEN_CUTOFF"),
    ("tf_first_seen_upper_ns", 0, "just_after_issue", "FIRST_SEEN_CUTOFF"),
    ("tf_first_seen_upper_ns", 0, "before_issue", "FIRST_SEEN_CUTOFF"),
    ("input_ready_utc_ns", 0, "before_issue", "ACTUAL_CLOCK_ORDER"),
    ("decision_utc_ns", 0, "before_ready_upper", "ACTUAL_CLOCK_ORDER"),
    ("publication_utc_ns", 0, "before_decision_upper", "ACTUAL_CLOCK_ORDER"),
    ("publication_utc_ns", 0, "after_publication_upper", "UTC_INTERVAL:publication"),
    ("publication_utc_ns", 1, "earliest_outcome", "PUBLICATION_BEFORE_FIRST_ENDPOINT"),
])
def test_authenticated_but_invalid_time_proof_never_loads_labels(field, column, bound, reason):
    _, issued, receipt = _receipt_case()
    row = receipt["rows"][0]
    issue = row["issue_ns"]
    clocks = {
        "before_issue": issue - TICK,
        "just_after_issue": issue + 1,
        "before_ready_upper": row["input_ready_utc_ns"][1] - 1,
        "before_decision_upper": row["decision_utc_ns"][1] - 1,
        "after_publication_upper": row["publication_utc_ns"][1] + 1,
        "earliest_outcome": issue + TICK,
    }
    row[field][column] = clocks[bound]
    with pytest.raises(ValueError, match=reason):
        receipts.score_verified_issued(
            issued, receipt, expected_receipt_sha256=canonical_json_sha256(receipt), load_mature_labels=_reject_label_load,
        )


@pytest.mark.parametrize("axis", ["source_row", "issue_ns", "timeframes"])
def test_receipt_axis_must_match_saved_issue_before_label_load(axis):
    _, issued, receipt = _receipt_case()
    if axis == "timeframes":
        receipt["timeframes"].reverse()
    else:
        receipt["rows"][0][axis] += 1
    with pytest.raises(ValueError, match="RECEIPT_SCHEMA" if axis == "timeframes" else "ROW_JOIN"):
        receipts.score_verified_issued(
            issued, receipt, expected_receipt_sha256=canonical_json_sha256(receipt), load_mature_labels=_reject_label_load,
        )


def test_changed_logits_fail_under_authentic_receipt_before_label_load():
    _, issued, receipt = _receipt_case()
    digest = canonical_json_sha256(receipt)
    changed = issued["logits"].copy()
    changed[issued["arms"].index("candidate"), 0] += 0.125
    changed_issue = {**issued, "logits": changed}
    assert receipts.issued_batch_sha256(changed_issue) != receipt["issued_sha256"]
    with pytest.raises(ValueError, match="ISSUED_BATCH_BINDING"):
        receipts.score_verified_issued(changed_issue, receipt, expected_receipt_sha256=digest,
                                       load_mature_labels=_reject_label_load)


def test_well_formed_fork_fails_under_original_receipt_digest():
    _, issued, receipt = _receipt_case()
    digest = canonical_json_sha256(receipt)
    fork = {**receipt, "source_evidence_sha256": _digest("alternative source")}
    receipts.verify_issued_receipt(issued, fork, expected_receipt_sha256=canonical_json_sha256(fork))
    with pytest.raises(ValueError, match="EXACT_AUTHORIZED_RECEIPT"):
        receipts.score_verified_issued(issued, fork, expected_receipt_sha256=digest,
                                       load_mature_labels=_reject_label_load)


def test_row_publication_digest_survives_aggregate_rehash():
    _, issued, receipt = _receipt_case()
    changed = issued["logits"].copy()
    changed[issued["arms"].index("candidate"), 1] += 0.125
    changed_issue = {**issued, "logits": changed}
    receipt["issued_sha256"] = receipts.issued_batch_sha256(changed_issue)
    assert receipts.issued_row_sha256(changed_issue, 1) != receipt["rows"][1]["published_issue_sha256"]
    with pytest.raises(ValueError, match="ROW_PUBLICATION_BINDING"):
        receipts.score_verified_issued(
            changed_issue, receipt, expected_receipt_sha256=canonical_json_sha256(receipt),
            load_mature_labels=_reject_label_load,
        )


def test_label_loader_cannot_change_verified_prediction_bytes():
    labels, issued, receipt = _receipt_case()
    expected = scoring.score_issued(labels, issued)

    def load_and_mutate_caller_batch():
        issued["logits"][issued["arms"].index("candidate"), 0] += 0.125
        return labels

    actual = receipts.score_verified_issued(
        issued, receipt, expected_receipt_sha256=canonical_json_sha256(receipt),
        load_mature_labels=load_and_mutate_caller_batch,
    )
    assert receipts.issued_batch_sha256(issued) != receipt["issued_sha256"]
    assert actual == expected
