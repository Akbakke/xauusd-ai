"""Check a frozen M15 publication receipt before loading mature outcomes."""

import re

import numpy as np

from gx1.audit import native_m5_prospective_turn_score_v1 as turn
from gx1.audit import native_m5_turn_quiet_reference_v1 as reference
from gx1.contracts.market_state_native_m5_targets_v1 import _dynamic_digest
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


SCHEMA = "gx1_native_m5_prospective_issue_receipt_v1"
DELAYED_SCHEMA = "gx1_native_m5_prospective_issue_receipt_v2"
_DELAYED_ROW_PUBLICATION_SCHEMA = "gx1_native_m5_prospective_turn_row_publication_v2"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_METADATA = {
    "timeframe": turn.TIMEFRAME,
    "arms": turn.score.ARMS,
    "horizons_minutes": turn.score.HORIZONS,
}
_VECTOR_DTYPES = {
    "issue_ns": np.int64,
    "source_rows": np.int64,
    "direction_known": np.bool_,
    "current_up": np.bool_,
    "current_activity": np.bool_,
    "current_activity_known": np.bool_,
    "state_code": np.int8,
}
_RECEIPT_FIELDS = {"schema_version", "timeframes", "source_evidence_sha256", "clock_evidence_sha256",
                   "frozen_fit_sha256", "issued_sha256", "rows"}
_DELAYED_RECEIPT_FIELDS = _RECEIPT_FIELDS | {"calendar_sha256"}
_ROW_FIELDS = {
    "issue_ns", "source_row", "tf_close_ns", "tf_first_seen_upper_ns", "tf_input_sha256",
    "input_ready_utc_ns", "decision_utc_ns", "publication_utc_ns", "published_issue_sha256",
}
_FIRST_LEAD_NS = turn.score.HORIZONS[0] * reference.MINUTE_NS
_LAST_LEAD_NS = turn.score.HORIZONS[-1] * reference.MINUTE_NS
_NS_MAX = np.iinfo(np.int64).max
_M5 = reference.TIMEFRAMES.index("M5")


def _need(ok, field):
    if not ok:
        raise ValueError("M15_ISSUE_RECEIPT_" + field)


def _sha256(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _issued_layout(issued):
    _need(isinstance(issued, dict) and set(issued) == turn.ISSUED_KEYS, "ISSUED_FIELDS")
    _need(issued["timeframe"] == _METADATA["timeframe"]
          and isinstance(issued["arms"], (tuple, list)) and tuple(issued["arms"]) == _METADATA["arms"]
          and isinstance(issued["horizons_minutes"], (tuple, list))
          and tuple(issued["horizons_minutes"]) == _METADATA["horizons_minutes"], "ISSUED_METADATA")
    issue = issued["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.ndim == 1 and issue.size > 0, "ISSUE_AXIS")
    arrays = {key: turn.score.existing._array(issued, key, issue.shape, dtype) for key, dtype in _VECTOR_DTYPES.items()}
    arrays["logits"] = turn.score.existing._array(
        issued, "logits", (len(turn.score.ARMS), len(issue), len(turn.score.HORIZONS)), np.float64,
    )
    source = arrays["source_rows"]
    _need(issue[0] > 0 and np.all(issue[1:] > issue[:-1]) and np.all(issue % _FIRST_LEAD_NS == 0)
          and issue[-1] <= _NS_MAX - _LAST_LEAD_NS and source[0] >= 0 and np.all(source[1:] > source[:-1]),
          "EXACT_ISSUE_SOURCE_AXES")
    return arrays


def _array_binding(arrays):
    headers = {key: {"dtype": value.dtype.str, "shape": list(value.shape), "sha256": _dynamic_digest(value)}
               for key, value in arrays.items()}
    return canonical_json_sha256({**_METADATA, "arrays": headers})


def issued_batch_sha256(issued):
    """Bind exact prediction bytes, headers, issue order and semantic axes."""
    return _array_binding(_issued_layout(issued))


def _row_binding(arrays, row_index):
    take = slice(row_index, row_index + 1)
    return _array_binding({key: value[:, take] if key == "logits" else value[take]
                           for key, value in arrays.items()})


def issued_row_sha256(issued, row_index):
    """Identity of the single issue that the publication clock must witness."""
    arrays = _issued_layout(issued)
    _need(type(row_index) is int and 0 <= row_index < arrays["issue_ns"].size, "ROW_INDEX")
    return _row_binding(arrays, row_index)


def _positive_ns(value):
    return type(value) is int and 0 < value <= _NS_MAX


def _interval(value, field):
    _need(isinstance(value, list) and len(value) == 2 and all(_positive_ns(x) for x in value)
          and value[0] <= value[1], "UTC_INTERVAL:" + field)
    return value


def _require_input_delay(max_input_delay_ns, *, delayed):
    _need(type(max_input_delay_ns) is int
          and (0 < max_input_delay_ns < _FIRST_LEAD_NS if delayed else max_input_delay_ns == 0),
          "DELAYED_INPUT_DELAY")


def _tf_evidence(row):
    fields = ("tf_close_ns", "tf_first_seen_upper_ns", "tf_input_sha256")
    _need(isinstance(row, dict) and all(key in row for key in fields), "EXACT_TF_EVIDENCE")
    closes, first_seen, inputs = (row[key] for key in fields)
    _need(all(isinstance(values, list) and len(values) == len(reference.TIMEFRAMES)
              for values in (closes, first_seen, inputs))
          and all(_positive_ns(value) for value in (*closes, *first_seen))
          and all(_sha256(value) for value in inputs), "EXACT_TF_EVIDENCE")
    return closes, first_seen, inputs


def _delayed_row_binding(arrays, index, row, *, frozen_fit_sha256, calendar_sha256, max_input_delay_ns):
    closes, first_seen, inputs = _tf_evidence(row)
    return canonical_json_sha256({
        "schema_version": _DELAYED_ROW_PUBLICATION_SCHEMA,
        "forecast_row_sha256": _row_binding(arrays, index),
        "frozen_fit_sha256": frozen_fit_sha256,
        "calendar_sha256": calendar_sha256,
        "max_input_delay_ns": max_input_delay_ns,
        "source_versions": [
            {"timeframe": timeframe, "close_ns": close, "first_seen_upper_ns": seen, "sha256": digest}
            for timeframe, close, seen, digest in zip(reference.TIMEFRAMES, closes, first_seen, inputs)
        ],
    })


def delayed_published_issue_sha256(issued, row_index, row, *, frozen_fit_sha256, calendar_sha256,
                                   max_input_delay_ns):
    """Bind a held forecast and its exact input evidence for the publication clock."""
    arrays = _issued_layout(issued)
    _need(type(row_index) is int and 0 <= row_index < arrays["issue_ns"].size, "ROW_INDEX")
    _need(_sha256(frozen_fit_sha256) and _sha256(calendar_sha256), "EVIDENCE_HASHES")
    _require_input_delay(max_input_delay_ns, delayed=True)
    return _delayed_row_binding(arrays, row_index, row, frozen_fit_sha256=frozen_fit_sha256,
                                calendar_sha256=calendar_sha256, max_input_delay_ns=max_input_delay_ns)


def _verify_row_evidence(row, *, issue, source_row, published_sha256, max_input_delay_ns=0):
    _need(isinstance(row, dict) and set(row) == _ROW_FIELDS, "ROW_FIELDS")
    _need(type(row["issue_ns"]) is int and row["issue_ns"] == issue
          and type(row["source_row"]) is int and row["source_row"] == source_row, "ROW_JOIN")
    _need(_sha256(row["published_issue_sha256"])
          and row["published_issue_sha256"] == published_sha256, "ROW_PUBLICATION_BINDING")
    closes, first_seen, _ = _tf_evidence(row)
    _need(closes[_M5] == issue and all(close <= issue for close in closes), "EXACT_TF_CLOSES")
    _need(all(close <= seen <= issue + max_input_delay_ns for close, seen in zip(closes, first_seen)),
          "FIRST_SEEN_CUTOFF")

    ready = _interval(row["input_ready_utc_ns"], "input_ready")
    decision = _interval(row["decision_utc_ns"], "decision")
    publication = _interval(row["publication_utc_ns"], "publication")
    _need(max(first_seen) <= ready[0] and max(issue, ready[1]) <= decision[0]
          and decision[1] <= publication[0], "ACTUAL_CLOCK_ORDER")
    _need(publication[1] < issue + _FIRST_LEAD_NS, "PUBLICATION_BEFORE_FIRST_ENDPOINT")


def verify_issued_receipt(issued, receipt, *, expected_receipt_sha256, delayed_calendar_sha256=None,
                          max_input_delay_ns=0, expected_source_evidence_sha256=None,
                          expected_clock_evidence_sha256=None):
    """Check a receipt already bound by the independent issuance authority.

    Delayed receipts use the first recorded complete version of each dependency.
    Each TF first-seen bound includes its latest required dependency. The
    caller authenticates these source records and the clock evidence, frozen fit,
    calendar, delay and receipt digest selected by policy.
    """
    delayed = delayed_calendar_sha256 is not None
    _require_input_delay(max_input_delay_ns, delayed=delayed)
    schema = DELAYED_SCHEMA if delayed else SCHEMA
    fields = _DELAYED_RECEIPT_FIELDS if delayed else _RECEIPT_FIELDS
    _need(isinstance(receipt, dict) and set(receipt) == fields
          and receipt["schema_version"] == schema and receipt["timeframes"] == list(reference.TIMEFRAMES),
          "RECEIPT_SCHEMA")
    _need(_sha256(expected_receipt_sha256) and canonical_json_sha256(receipt) == expected_receipt_sha256,
          "EXACT_AUTHORIZED_RECEIPT")
    _need(all(_sha256(receipt[key]) for key in ("source_evidence_sha256", "clock_evidence_sha256",
                                               "frozen_fit_sha256")), "EVIDENCE_HASHES")
    evidence = {
        "source_evidence_sha256": expected_source_evidence_sha256,
        "clock_evidence_sha256": expected_clock_evidence_sha256,
    }
    if delayed:
        evidence["calendar_sha256"] = delayed_calendar_sha256
    _need(all(_sha256(digest) and receipt[key] == digest for key, digest in evidence.items()
              if delayed or digest is not None), "EXACT_AUTHORIZED_EVIDENCE")

    arrays = _issued_layout(issued)
    _need(_sha256(receipt["issued_sha256"]) and _array_binding(arrays) == receipt["issued_sha256"],
          "ISSUED_BATCH_BINDING")
    rows = receipt["rows"]
    _need(isinstance(rows, list) and len(rows) == arrays["issue_ns"].size, "EXACT_ROW_COUNT")
    for index, row in enumerate(rows):
        if delayed:
            _need(isinstance(row, dict) and set(row) == _ROW_FIELDS, "ROW_FIELDS")
            published = _delayed_row_binding(
                arrays, index, row, frozen_fit_sha256=receipt["frozen_fit_sha256"],
                calendar_sha256=delayed_calendar_sha256, max_input_delay_ns=max_input_delay_ns,
            )
        else:
            published = _row_binding(arrays, index)
        _verify_row_evidence(
            row, issue=int(arrays["issue_ns"][index]), source_row=int(arrays["source_rows"][index]),
            published_sha256=published, max_input_delay_ns=max_input_delay_ns,
        )


def _frozen_issued(issued):
    arrays = _issued_layout(issued)
    frozen = {**_METADATA, **{key: value.copy(order="C") for key, value in arrays.items()}}
    for key in arrays:
        frozen[key].flags.writeable = False
    return frozen


def _score_frozen_issued(frozen, receipt, *, expected_receipt_sha256, load_mature_labels, retain_rank_witness,
                         delayed_calendar_sha256=None, max_input_delay_ns=0,
                         expected_source_evidence_sha256=None, expected_clock_evidence_sha256=None):
    verify_issued_receipt(
        frozen, receipt, expected_receipt_sha256=expected_receipt_sha256,
        delayed_calendar_sha256=delayed_calendar_sha256, max_input_delay_ns=max_input_delay_ns,
        expected_source_evidence_sha256=expected_source_evidence_sha256,
        expected_clock_evidence_sha256=expected_clock_evidence_sha256,
    )
    return turn._score_issued(load_mature_labels(), frozen, retain_rank_witness=retain_rank_witness)


def score_verified_issued(issued, receipt, *, expected_receipt_sha256, load_mature_labels):
    """Score held forecast bytes only after the authenticated receipt passes.

    The deferred loader belongs to the policy-admitted maturity phase. It must
    independently verify the target owner, exact maturity and TEST disjointness.
    """
    report, _ = _score_frozen_issued(
        _frozen_issued(issued), receipt, expected_receipt_sha256=expected_receipt_sha256,
        load_mature_labels=load_mature_labels, retain_rank_witness=False,
    )
    return report
