from copy import deepcopy

import numpy as np
import pytest

from gx1.audit import native_m5_prospective_side_issue_receipt_v1 as receipts
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256
from tests.test_native_m5_prospective_side_score_v1 import _issued_and_labels


SOURCE = "1" * 64
CLOCK = "2" * 64
FROZEN = "3" * 64
WARM = "4" * 64
LATENT = "5" * 64


def _receipt(issued):
    rows = []
    for index, (issue, source_row) in enumerate(zip(issued["issue_ns"].tolist(), issued["source_rows"].tolist())):
        version = {
            "tf_close_ns": [issue - index * receipts.side.TICK_NS for index in range(5)],
            "tf_first_seen_upper_ns": [issue] * 5,
            "tf_input_sha256": [str(index + 6) * 64 for index in range(4)] + ["a" * 64],
            "warm_feature_row_sha256": WARM,
            "ordered_latent_row_sha256": LATENT,
        }
        rows.append({
            **version, "issue_ns": issue, "source_row": source_row,
            "input_ready_utc_ns": [issue + 1, issue + 2],
            "decision_utc_ns": [issue + 2, issue + 3],
            "publication_utc_ns": [issue + 3, issue + 4],
            "published_issue_sha256": receipts.published_issue_sha256(issued, index, version, frozen_fit_sha256=FROZEN),
        })
    return {
        "schema_version": receipts.SCHEMA, "timeframes": list(receipts.predictor.TIMEFRAMES),
        "source_evidence_sha256": SOURCE, "clock_evidence_sha256": CLOCK, "frozen_fit_sha256": FROZEN,
        "issued_sha256": receipts.issued_batch_sha256(issued), "rows": rows,
    }


def _case():
    issued, _, _ = _issued_and_labels()
    return issued, _receipt(issued)


def _verify(issued, receipt, **overrides):
    return receipts.verify_issue_receipt(issued, receipt, **{
        "expected_receipt_sha256": canonical_json_sha256(receipt),
        "expected_source_evidence_sha256": SOURCE,
        "expected_clock_evidence_sha256": CLOCK,
        "expected_frozen_fit_sha256": FROZEN,
        **overrides,
    })


def test_receipt_snapshots_forecast_and_binds_exact_valid_side_only_axes():
    issued, receipt = _case()
    frozen = _verify(issued, receipt)
    assert receipts.issued_batch_sha256(frozen) == receipt["issued_sha256"]
    assert np.any(frozen["state_codes"] == 0)
    assert not frozen["issue_ns"].flags.writeable
    assert not frozen["state_codes"].flags.writeable
    for name, arms in frozen["forecasts"].items():
        for arm in arms.values():
            assert arm["conditional_up_logit"].flags.c_contiguous
            assert not arm["conditional_up_logit"].flags.writeable
            if name == "D1":
                assert arm["status"] == "SIDE_ONLY"
                assert arm["activity_logit"] is arm["joint_log_probability"] is None
            else:
                assert arm["activity_logit"].flags.c_contiguous
                assert not arm["activity_logit"].flags.writeable
    issued["issue_ns"][:] += receipts.side.TICK_NS
    issued["forecasts"]["M15"]["candidate"]["activity_logit"][:] += 3.0
    issued["forecasts"]["D1"]["candidate"]["conditional_up_logit"][:] += 4.0
    assert receipts.issued_batch_sha256(frozen) == receipt["issued_sha256"]


@pytest.mark.parametrize("field", ["source_evidence_sha256", "clock_evidence_sha256", "frozen_fit_sha256"])
def test_rehashed_receipt_does_not_replace_independently_admitted_authority(field):
    issued, receipt = _case()
    receipt[field] = "f" * 64
    with pytest.raises(ValueError, match="EXACT_AUTHORIZED_EVIDENCE"):
        _verify(issued, receipt)


@pytest.mark.parametrize("field", ["warm_feature_row_sha256", "ordered_latent_row_sha256", "tf_input_sha256"])
def test_rehashed_aggregate_does_not_change_the_versions_witnessed_at_publication(field):
    issued, receipt = _case()
    row = receipt["rows"][1]
    if field == "tf_input_sha256":
        row[field][3] = "e" * 64
    else:
        row[field] = "e" * 64
    with pytest.raises(ValueError, match="ROW_PUBLICATION_BINDING"):
        _verify(issued, receipt)


def test_detects_changed_activity_and_side_forecasts_even_when_self_consistent():
    for field in ("activity_logit", "conditional_up_logit"):
        issued, receipt = _case()
        candidate = issued["forecasts"]["M15"]["candidate"]
        logits = {key: candidate[key].copy() for key in ("activity_logit", "conditional_up_logit")}
        logits[field][0] += 0.125
        issued["forecasts"]["M15"]["candidate"] = receipts.predictor._frozen_predictions(
            logits["activity_logit"], logits["conditional_up_logit"],
        )
        with pytest.raises(ValueError, match="ISSUED_BATCH_BINDING"):
            _verify(issued, receipt)
        receipt["issued_sha256"] = receipts.issued_batch_sha256(issued)
        with pytest.raises(ValueError, match="ROW_PUBLICATION_BINDING"):
            _verify(issued, receipt)


def test_new_source_revision_or_late_publication_is_ineligible_even_with_rehashed_proof():
    issued, receipt = _case()
    bad = deepcopy(receipt)
    row = bad["rows"][0]
    row["tf_first_seen_upper_ns"][0] = row["issue_ns"] + 1
    row["published_issue_sha256"] = receipts.published_issue_sha256(issued, 0, row, frozen_fit_sha256=FROZEN)
    with pytest.raises(ValueError, match="FIRST_SEEN_CUTOFF"):
        _verify(issued, bad)

    row = receipt["rows"][0]
    row["publication_utc_ns"][1] = row["issue_ns"] + receipts.side.TICK_NS
    with pytest.raises(ValueError, match="PUBLICATION_BEFORE_FIRST_ENDPOINT"):
        _verify(issued, receipt)


def test_invalid_packet_has_no_receipt_identity():
    issued, receipt = _case()
    issued["forecasts"]["D1"]["candidate"]["activity_logit"] = np.zeros(len(issued["issue_ns"]))
    with pytest.raises(ValueError):
        receipts.issued_batch_sha256(issued)
    with pytest.raises(ValueError):
        _verify(issued, receipt)



def test_packed_input_digests_bind_distinct_typed_row_bytes():
    warm = np.zeros(receipts.predictor.WARM_WIDTH, dtype=np.float32)
    latent = np.zeros((len(receipts.predictor.TIMEFRAMES), receipts.predictor.side.WIDTH), dtype=np.float32)
    first = receipts.packed_input_digests(warm, latent)
    warm[0] = -0.0
    second = receipts.packed_input_digests(warm, latent)
    assert first["warm_feature_row_sha256"] != second["warm_feature_row_sha256"]
    assert first["ordered_latent_row_sha256"] == second["ordered_latent_row_sha256"]
    with pytest.raises(ValueError, match="EXACT_ORDERED_NATIVE_LATENT_ROW"):
        receipts.packed_input_digests(warm, latent.T)
