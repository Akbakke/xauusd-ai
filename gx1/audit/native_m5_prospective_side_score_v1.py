"""Score held rolling SIDE forecasts on five authenticated native queries."""

from collections.abc import Mapping

import numpy as np

from gx1.audit import native_m5_five_tf_probability_model_v1 as state_model
from gx1.audit import native_m5_frozen_side_issue_predict_v1 as predictor
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit.native_m5_turn_quiet_reference_v1 import MINUTE_NS, TICK_NS


SCHEMA = "gx1_native_m5_prospective_side_score_v1"
LABEL_FIELDS = ("state_activity", "state_activity_known", "state_up", "state_direction_known")
_ISSUED_KEYS = {
    "schema_version", "frozen_vintage", "issue_ns", "source_rows", "state_codes",
    "timeframes", "lead_minutes", "joint_class_axis", "forecasts",
}
_PREDICTION_KEYS = {
    "status", "conditional_up_logit", "conditional_up", "activity_logit",
    "activity_probability", "joint_log_probability",
}


def _need(ok, detail):
    if not ok:
        raise ValueError("PROSPECTIVE_SIDE_SCORE_" + detail)


def _array(packet, key, dtype, shape):
    value = packet[key]
    _need(isinstance(value, np.ndarray) and value.dtype == dtype and value.shape == shape,
          "ARRAY_LAYOUT:" + key)
    return value


def _issued_layout(issued, *, allow_empty=False):
    _need(isinstance(issued, Mapping) and set(issued) == _ISSUED_KEYS
          and issued["schema_version"] == predictor.SCHEMA
          and issued["frozen_vintage"] == state_model.FROZEN_FOLD, "ISSUED_SCHEMA")
    for key, expected in (("timeframes", predictor.TIMEFRAMES), ("lead_minutes", predictor.LEADS_MINUTES),
                          ("joint_class_axis", predictor.CLASS_AXIS)):
        values = issued[key]
        _need(isinstance(values, (tuple, list)) and tuple(values) == expected, "ISSUED_AXIS:" + key)
    return _issue_axes(issued, allow_empty=allow_empty)


def _issue_axes(packet, *, allow_empty=False):
    issue = packet["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and (allow_empty or issue.size > 0)
          and (not issue.size or issue[0] >= predictor.FIT_CUTOFF_NS)
          and np.all(issue[1:] > issue[:-1]) and np.all(issue % TICK_NS == 0), "ISSUE_AXIS")
    source = _array(packet, "source_rows", np.int64, issue.shape)
    _need((not source.size or source[0] >= 0) and np.all(source[1:] > source[:-1]), "SOURCE_AXIS")
    states = _array(packet, "state_codes", np.int8, (issue.size, len(predictor.TIMEFRAMES)))
    _need(np.all((states >= 0) & (states < len(state_model.STATES))), "STATE_CODES")
    return issue, source


def _join_labels(issue, source, labels, observation_cutoff_ns):
    _need(isinstance(labels, Mapping) and set(labels) == set(predictor.AXIS_KEYS + LABEL_FIELDS),
          "LABEL_SCHEMA")
    for key, expected in (("issue_ns", issue), ("source_rows", source)):
        _need(np.array_equal(_array(labels, key, np.int64, issue.shape), expected), "LABEL_JOIN:" + key)

    last_lead_ns = max(predictor.LEADS_MINUTES) * MINUTE_NS
    _need(type(observation_cutoff_ns) is int and 0 < observation_cutoff_ns <= np.iinfo(np.int64).max
          and int(issue[-1]) < observation_cutoff_ns - last_lead_ns, "COMMON_MATURITY")
    shape = (issue.size, len(predictor.TIMEFRAMES))
    for key in LABEL_FIELDS:
        _array(labels, key, np.bool_, shape)
    _need(not np.any(labels["state_activity"] & ~labels["state_activity_known"])
          and not np.any(labels["state_up"] & ~labels["state_direction_known"]), "LABEL_MASKS")


def _logits(packet, status, rows):
    _need(isinstance(packet, Mapping) and set(packet) == _PREDICTION_KEYS
          and packet["status"] == status, "FORECAST_STATUS:" + status)
    side = _array(packet, "conditional_up_logit", np.float64, (rows,))
    activity = None
    if status == "JOINT":
        activity = _array(packet, "activity_logit", np.float64, (rows,))
    _need(np.isfinite(side).all() and (activity is None or np.isfinite(activity).all()),
          "FINITE_LOGITS")
    expected = predictor._frozen_predictions(activity, side)
    for key in ("conditional_up", "activity_logit", "activity_probability", "joint_log_probability"):
        value = expected[key]
        matches = (packet[key] is None if value is None else
                   np.array_equal(_array(packet, key, np.float64, value.shape), value))
        _need(matches, "FORECAST_VALUES:" + key)
    return activity, side


def _forecast_arms(issued):
    forecasts = issued["forecasts"]
    _need(isinstance(forecasts, Mapping) and set(forecasts) == set(predictor.TIMEFRAMES),
          "FORECAST_TIMEFRAMES")
    for tf in predictor.TIMEFRAMES:
        arms = forecasts[tf]
        _need(isinstance(arms, Mapping) and set(arms) == set(predictor.ARMS), "FORECAST_ARMS:" + tf)
        yield tf, "SIDE_ONLY" if tf == "D1" else "JOINT", arms


def _readonly(value):
    if isinstance(value, np.ndarray):
        value = value.copy(order="C")
        value.flags.writeable = False
    return value


def freeze_issued(issued):
    """Snapshot and validate held bytes before a deferred outcome load."""
    issue, _ = _issued_layout(issued, allow_empty=True)
    frozen = {key: _readonly(value) for key, value in issued.items() if key != "forecasts"}
    frozen.update(timeframes=predictor.TIMEFRAMES, lead_minutes=predictor.LEADS_MINUTES,
                  joint_class_axis=predictor.CLASS_AXIS, forecasts={})
    for tf, status, arms in _forecast_arms(issued):
        frozen["forecasts"][tf] = {}
        for arm in predictor.ARMS:
            packet = arms[arm]
            _need(isinstance(packet, Mapping) and set(packet) == _PREDICTION_KEYS,
                  "FORECAST_STATUS:" + status)
            values = {key: _readonly(value) for key, value in packet.items()}
            _logits(values, status, issue.size)
            frozen["forecasts"][tf][arm] = values
    _issued_layout(frozen, allow_empty=True)
    return frozen


def _summarize(labels, logits, *, observation_cutoff_ns):
    targets = {}
    for index, tf in enumerate(predictor.TIMEFRAMES):
        masks = metrics._masks({key: labels[key][:, index] for key in LABEL_FIELDS}, slice(None))
        targets[tf] = {
            "status": "SIDE_ONLY" if tf == "D1" else "JOINT",
            "support": metrics._support(masks, slice(None)),
            "arms": {arm: state_model._summarize(*values, masks) for arm, values in logits[tf].items()},
        }
    return {
        "schema_version": SCHEMA,
        "frozen_vintage": state_model.FROZEN_FOLD,
        "timeframes": list(predictor.TIMEFRAMES),
        "lead_minutes": list(predictor.LEADS_MINUTES),
        "observation_cutoff_ns": observation_cutoff_ns,
        "rows": len(labels["issue_ns"]),
        "targets": targets,
    }


def _score_issued(issued, labels, *, observation_cutoff_ns):
    issue, source = _issued_layout(issued)
    _join_labels(issue, source, labels, observation_cutoff_ns)
    logits = {tf: {arm: _logits(arms[arm], status, issue.size) for arm in predictor.ARMS}
              for tf, status, arms in _forecast_arms(issued)}
    return _summarize(labels, logits, observation_cutoff_ns=observation_cutoff_ns), logits


def score_issued(issued, labels, *, observation_cutoff_ns):
    """Join held logits to the caller's authenticated, common-mature outcomes.

    The caller authenticates source membership, issue publication, clock and
    target coverage. The labels contain the four state masks already extracted
    at the five native leads. This function does not load any artifacts.
    """
    report, _ = _score_issued(issued, labels, observation_cutoff_ns=observation_cutoff_ns)
    return report


def score_issued_with_witness(issued, labels, *, observation_cutoff_ns):
    """Retain just the axes, exact logits and masks needed for pooled scoring."""
    report, logits = _score_issued(issued, labels, observation_cutoff_ns=observation_cutoff_ns)
    witness = {key: issued[key].tolist() for key in ("issue_ns", "source_rows", "state_codes")}
    witness["labels"] = {key: labels[key].tolist() for key in LABEL_FIELDS}
    witness["logits"] = {
        tf: {
            arm: {"conditional_up_logit": side.tolist(),
                  "activity_logit": None if activity is None else activity.tolist()}
            for arm, (activity, side) in arms.items()
        }
        for tf, arms in logits.items()
    }
    return report, witness


def _witness_array(values, shape, dtype, scalar):
    _need(type(values) is list and len(values) == shape[0], "WITNESS_ARRAY_SHAPE")
    items = values
    if len(shape) == 2:
        _need(all(type(row) is list and len(row) == shape[1] for row in values), "WITNESS_ARRAY_SHAPE")
        items = (value for row in values for value in row)
    if scalar is int:
        limits = np.iinfo(dtype)
        _need(all(type(value) is int and limits.min <= value <= limits.max for value in items),
              "WITNESS_ARRAY_TYPE")
    else:
        _need(all(type(value) is scalar for value in items), "WITNESS_ARRAY_TYPE")
    return np.asarray(values, dtype=dtype).reshape(shape)


def _witness_logits(forecasts, rows):
    _need(isinstance(forecasts, dict) and set(forecasts) == set(predictor.TIMEFRAMES),
          "WITNESS_TIMEFRAMES")
    logits = {}
    for tf, arms in forecasts.items():
        _need(isinstance(arms, dict) and set(arms) == set(predictor.ARMS), "WITNESS_ARMS")
        logits[tf] = {}
        for arm, packet in arms.items():
            _need(isinstance(packet, dict) and set(packet) == {"conditional_up_logit", "activity_logit"},
                  "WITNESS_LOGITS")
            side = _witness_array(packet["conditional_up_logit"], (rows,), np.float64, float)
            activity = packet["activity_logit"]
            if tf == "D1":
                _need(activity is None, "WITNESS_D1_SIDE_ONLY")
            else:
                activity = _witness_array(activity, (rows,), np.float64, float)
            _need(np.isfinite(side).all() and (activity is None or np.isfinite(activity).all()),
                  "WITNESS_FINITE_LOGITS")
            logits[tf][arm] = (activity, side)
    return logits


def score_rank_witness(witness, *, observation_cutoff_ns):
    """Replay a held monthly score or pool authenticated monthly witnesses."""
    _need(isinstance(witness, dict)
          and set(witness) == {"issue_ns", "source_rows", "state_codes", "labels", "logits"}
          and type(witness["issue_ns"]) is list, "WITNESS_FIELDS")
    rows = len(witness["issue_ns"])
    shape = (rows, len(predictor.TIMEFRAMES))
    axes = {key: _witness_array(witness[key], (rows,), np.int64, int)
            for key in predictor.AXIS_KEYS}
    issue, source = _issue_axes({
        **axes, "state_codes": _witness_array(witness["state_codes"], shape, np.int8, int),
    })
    truth = witness["labels"]
    _need(isinstance(truth, dict) and set(truth) == set(LABEL_FIELDS), "WITNESS_LABELS")
    labels = {**axes, **{key: _witness_array(truth[key], shape, np.bool_, bool) for key in LABEL_FIELDS}}
    _join_labels(issue, source, labels, observation_cutoff_ns)
    return _summarize(labels, _witness_logits(witness["logits"], rows),
                      observation_cutoff_ns=observation_cutoff_ns)
