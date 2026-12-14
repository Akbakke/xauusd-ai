"""Verify a policy-bound publication receipt for held rolling SIDE forecasts."""

import numpy as np

from gx1.audit import native_m5_frozen_side_issue_predict_v1 as predictor
from gx1.audit import native_m5_prospective_issue_receipt_v1 as clock
from gx1.audit import native_m5_prospective_side_score_v1 as side
from gx1.contracts.market_state_native_m5_targets_v1 import _dynamic_digest
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


SCHEMA = "gx1_native_m5_prospective_side_issue_receipt_v1"
DELAYED_SCHEMA = "gx1_native_m5_prospective_side_issue_receipt_v2"
_ROW_PUBLICATION_SCHEMA = "gx1_native_m5_prospective_side_row_publication_v1"
_DELAYED_ROW_PUBLICATION_SCHEMA = "gx1_native_m5_prospective_side_row_publication_v2"
_RECEIPT_FIELDS = {
    "schema_version", "timeframes", "source_evidence_sha256", "clock_evidence_sha256",
    "frozen_fit_sha256", "issued_sha256", "rows",
}
_INPUT_FIELDS = ("warm_feature_row_sha256", "ordered_latent_row_sha256")
_ROW_FIELDS = clock._ROW_FIELDS | set(_INPUT_FIELDS)
_VERSION_FIELDS = {*_INPUT_FIELDS, "tf_close_ns", "tf_first_seen_upper_ns", "tf_input_sha256"}
_METADATA = ("schema_version", "frozen_vintage", "timeframes", "lead_minutes", "joint_class_axis")


def _need(ok, field):
    if not ok:
        raise ValueError("SIDE_ISSUE_RECEIPT_" + field)


def _typed_array(array):
    return {"dtype": array.dtype.str, "shape": list(array.shape), "sha256": _dynamic_digest(array)}


def packed_input_digests(warm_row, ordered_latent_row):
    """Hash an exact pre-normalization warm row and its ordered encoder row."""
    predictor._float_matrix(warm_row, (predictor.WARM_WIDTH,), "EXACT_GENUINE_WARM_ROW")
    predictor._float_matrix(ordered_latent_row, (len(predictor.TIMEFRAMES), predictor.side.WIDTH),
                            "EXACT_ORDERED_NATIVE_LATENT_ROW")
    return {key: canonical_json_sha256(_typed_array(value))
            for key, value in zip(_INPUT_FIELDS, (warm_row, ordered_latent_row))}


def _forecast_binding(frozen, take):
    # The validation owner canonicalizes all axes and checks that the derived
    # fields agree exactly with the held logits. Retain their exact bytes too.
    forecasts = {}
    for tf in predictor.TIMEFRAMES:
        forecasts[tf] = {}
        for arm in predictor.ARMS:
            forecast = frozen["forecasts"][tf][arm]
            forecasts[tf][arm] = {
                key: _typed_array(value[take]) if isinstance(value, np.ndarray) else value
                for key, value in forecast.items()
            }
    return canonical_json_sha256({
        "receipt_schema": SCHEMA,
        "metadata": {key: frozen[key] for key in _METADATA},
        "arms": predictor.ARMS,
        "axes": {key: _typed_array(frozen[key][take]) for key in (*predictor.AXIS_KEYS, "state_codes")},
        "forecasts": forecasts,
    })


def issued_batch_sha256(issued):
    """Hash the complete typed SIDE forecast packet in canonical issue order."""
    return _forecast_binding(side.freeze_issued(issued), slice(None))


def _publication_binding(frozen, row_index, row, frozen_fit_sha256, *, delayed_calendar_sha256,
                         max_input_delay_ns):
    _need(isinstance(row, dict) and _VERSION_FIELDS <= set(row), "ROW_INPUT_FIELDS")
    _need(all(clock._sha256(row[key]) for key in _INPUT_FIELDS), "INPUT_ROW_DIGESTS")
    _need(clock._sha256(frozen_fit_sha256), "FROZEN_FIT_DIGEST")
    closes, seen, digests = (row[key] for key in ("tf_close_ns", "tf_first_seen_upper_ns", "tf_input_sha256"))
    _need(all(isinstance(values, list) and len(values) == len(predictor.TIMEFRAMES)
              for values in (closes, seen, digests))
          and all(clock._positive_ns(value) for value in (*closes, *seen))
          and all(clock._sha256(value) for value in digests), "EXACT_TF_EVIDENCE")
    payload = {
        "schema_version": _ROW_PUBLICATION_SCHEMA,
        "frozen_fit_sha256": frozen_fit_sha256,
        "forecast_row_sha256": _forecast_binding(frozen, slice(row_index, row_index + 1)),
        **{key: row[key] for key in _INPUT_FIELDS},
        "source_versions": [
            {"timeframe": tf, "close_ns": close, "first_seen_upper_ns": upper, "sha256": digest}
            for tf, close, upper, digest in zip(predictor.TIMEFRAMES, closes, seen, digests)
        ],
    }
    if delayed_calendar_sha256 is not None:
        _need(clock._sha256(delayed_calendar_sha256), "EXACT_AUTHORIZED_DELAYED_CALENDAR")
        payload.update(schema_version=_DELAYED_ROW_PUBLICATION_SCHEMA, calendar_sha256=delayed_calendar_sha256,
                       max_input_delay_ns=max_input_delay_ns)
    return canonical_json_sha256(payload)


def published_issue_sha256(issued, row_index, row, *, frozen_fit_sha256, delayed_calendar_sha256=None,
                           max_input_delay_ns=0):
    """Hash one held forecast and its source versions before recording publication.

    The row only needs the five TF version fields and the two packed input
    digests. A delayed publication also binds its preregistered calendar and budget.
    Readiness, decision and publication intervals are verified later.
    """
    clock._require_input_delay(max_input_delay_ns, delayed=delayed_calendar_sha256 is not None)
    frozen = side.freeze_issued(issued)
    _need(type(row_index) is int and 0 <= row_index < frozen["issue_ns"].size, "ROW_INDEX")
    return _publication_binding(frozen, row_index, row, frozen_fit_sha256,
                                delayed_calendar_sha256=delayed_calendar_sha256,
                                max_input_delay_ns=max_input_delay_ns)


def verify_issue_receipt(issued, receipt, *, expected_receipt_sha256, expected_source_evidence_sha256,
                         expected_clock_evidence_sha256, expected_frozen_fit_sha256,
                         delayed_calendar_sha256=None, max_input_delay_ns=0):
    """Verify the separately admitted receipt and return an independent frozen packet.

    The caller authenticates the source and clock objects linked by these
    digests. The source evidence covers the exact as-of versions consumed by
    both feature paths and the causal state path. For a delayed receipt, the
    caller supplies the hash and budget from the same authenticated calendar.
    No files are opened here.
    """
    delayed = delayed_calendar_sha256 is not None
    clock._require_input_delay(max_input_delay_ns, delayed=delayed)
    fields = _RECEIPT_FIELDS | {"calendar_sha256"} if delayed else _RECEIPT_FIELDS
    schema = DELAYED_SCHEMA if delayed else SCHEMA
    _need(isinstance(receipt, dict) and set(receipt) == fields
          and receipt["schema_version"] == schema
          and receipt["timeframes"] == list(predictor.TIMEFRAMES), "RECEIPT_SCHEMA")
    _need(clock._sha256(expected_receipt_sha256) and canonical_json_sha256(receipt) == expected_receipt_sha256,
          "EXACT_AUTHORIZED_RECEIPT")
    if delayed:
        _need(clock._sha256(delayed_calendar_sha256) and receipt["calendar_sha256"] == delayed_calendar_sha256,
              "EXACT_AUTHORIZED_DELAYED_CALENDAR")
    evidence = {
        "source_evidence_sha256": expected_source_evidence_sha256,
        "clock_evidence_sha256": expected_clock_evidence_sha256,
        "frozen_fit_sha256": expected_frozen_fit_sha256,
    }
    _need(all(clock._sha256(digest) and receipt[key] == digest for key, digest in evidence.items()),
          "EXACT_AUTHORIZED_EVIDENCE")
    frozen = side.freeze_issued(issued)
    _need(_forecast_binding(frozen, slice(None)) == receipt["issued_sha256"], "ISSUED_BATCH_BINDING")
    rows = receipt["rows"]
    _need(isinstance(rows, list) and len(rows) == frozen["issue_ns"].size, "EXACT_ROW_COUNT")
    for index, row in enumerate(rows):
        _need(isinstance(row, dict) and set(row) == _ROW_FIELDS, "ROW_FIELDS")
        published_sha = _publication_binding(frozen, index, row, expected_frozen_fit_sha256,
                                             delayed_calendar_sha256=delayed_calendar_sha256,
                                             max_input_delay_ns=max_input_delay_ns)
        clock._verify_row_evidence(
            {key: row[key] for key in clock._ROW_FIELDS},
            issue=int(frozen["issue_ns"][index]), source_row=int(frozen["source_rows"][index]),
            published_sha256=published_sha, max_input_delay_ns=max_input_delay_ns,
        )
    return frozen
