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


def _join(issued, labels, observation_cutoff_ns):
    _need(isinstance(issued, Mapping) and set(issued) == _ISSUED_KEYS
          and issued["schema_version"] == predictor.SCHEMA
          and issued["frozen_vintage"] == state_model.FROZEN_FOLD, "ISSUED_SCHEMA")
    for key, expected in (("timeframes", predictor.TIMEFRAMES), ("lead_minutes", predictor.LEADS_MINUTES),
                          ("joint_class_axis", predictor.CLASS_AXIS)):
        values = issued[key]
        _need(isinstance(values, (tuple, list)) and tuple(values) == expected, "ISSUED_AXIS:" + key)
    _need(isinstance(labels, Mapping) and set(labels) == set(predictor.AXIS_KEYS + LABEL_FIELDS),
          "LABEL_SCHEMA")
    issue = issued["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and issue.size > 0 and issue[0] >= predictor.FIT_CUTOFF_NS
          and np.all(issue[1:] > issue[:-1]) and np.all(issue % TICK_NS == 0), "ISSUE_AXIS")
    source = _array(issued, "source_rows", np.int64, issue.shape)
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1]), "SOURCE_AXIS")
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
    states = _array(issued, "state_codes", np.int8, shape)
    _need(np.all((states >= 0) & (states < len(state_model.STATES))), "STATE_CODES")
    return issue.size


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


def score_issued(issued, labels, *, observation_cutoff_ns):
    """Join held logits to the caller's authenticated, common-mature outcomes.

    The caller authenticates source membership, issue publication, clock and
    target coverage. The labels contain the four state masks already extracted
    at the five native leads. This function does not load any artifacts.
    """
    rows = _join(issued, labels, observation_cutoff_ns)
    forecasts = issued["forecasts"]
    _need(isinstance(forecasts, Mapping) and set(forecasts) == set(predictor.TIMEFRAMES),
          "FORECAST_TIMEFRAMES")
    logits = {}
    for tf in predictor.TIMEFRAMES:
        arms = forecasts[tf]
        _need(isinstance(arms, Mapping) and set(arms) == set(predictor.ARMS), "FORECAST_ARMS:" + tf)
        status = "SIDE_ONLY" if tf == "D1" else "JOINT"
        logits[tf] = {arm: _logits(arms[arm], status, rows) for arm in predictor.ARMS}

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
        "rows": rows,
        "targets": targets,
    }
