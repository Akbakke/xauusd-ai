"""Apply the frozen rolling SIDE readout to already authenticated causal input rows."""

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_five_tf_history_order_v1 as readout
from gx1.audit import native_m5_five_tf_probability_model_v1 as state_model
from gx1.audit import native_m5_frozen_sequence_readout_v1 as side
from gx1.audit import native_m5_turn_quiet_reference_v1 as state_owner


SCHEMA = "gx1_native_m5_frozen_side_issue_predict_v1"
TIMEFRAMES = tuple(state_model.TIMEFRAMES)
LEADS_MINUTES = tuple(state_model.links.LEADS[tf] for tf in TIMEFRAMES)
CLASS_AXIS = ("QUIET", "DOWN", "UP")
FIT_CUTOFF_NS = 1735689600000000000
WARM_WIDTH = 2947
AXIS_KEYS = ("issue_ns", "source_rows")
ARMS = ("candidate", "prior", "persistence")


def _need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_SIDE_ISSUE_PREDICT_" + detail)


def _issue_axis(current, warm_axis, native_axis):
    _need(set(current) == set(AXIS_KEYS + state_owner.CURRENT_KEYS), "EXACT_ISSUE_STATE_SCHEMA")
    issue, rows = (current[key] for key in AXIS_KEYS)
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and issue.size > 0 and np.all(issue[1:] > issue[:-1])
          and issue[0] >= FIT_CUTOFF_NS and np.all(issue % state_owner.TICK_NS == 0)
          and isinstance(rows, np.ndarray) and rows.dtype == np.int64 and rows.shape == issue.shape
          and rows[0] >= 0 and np.all(rows[1:] > rows[:-1]), "EXACT_CAUSAL_ISSUE_AXIS")
    for name, axis in (("WARM", warm_axis), ("NATIVE", native_axis)):
        _need(set(axis) == set(AXIS_KEYS)
              and all(isinstance(axis[key], np.ndarray) and axis[key].dtype == np.int64
                      and np.array_equal(axis[key], current[key]) for key in AXIS_KEYS),
              "EXACT_" + name + "_JOIN")
    return issue, rows


def _float_matrix(x, shape, reason):
    _need(isinstance(x, np.ndarray) and x.shape == shape and x.dtype == np.float32
          and x.flags.c_contiguous and np.isfinite(x).all(), reason)


def _frozen_predictions(activity_logit, side_logit):
    _need(side_logit.dtype == np.float64 and np.isfinite(side_logit).all(), "FINITE_SIDE_LOGIT")
    conditional_up = expit(side_logit)
    if activity_logit is None:
        return {
            "status": "SIDE_ONLY", "conditional_up_logit": side_logit, "conditional_up": conditional_up,
            "activity_logit": None, "activity_probability": None, "joint_log_probability": None,
        }

    _need(activity_logit.dtype == np.float64 and activity_logit.shape == side_logit.shape
          and np.isfinite(activity_logit).all(), "FINITE_ACTIVITY_LOGIT")
    log_active = -np.logaddexp(0.0, -activity_logit)
    joint_log_probability = np.column_stack((
        -np.logaddexp(0.0, activity_logit),
        log_active - np.logaddexp(0.0, side_logit),
        log_active - np.logaddexp(0.0, -side_logit),
    ))
    _need(np.isfinite(joint_log_probability).all(), "FINITE_JOINT_LOG_PROBABILITY")
    return {
        "status": "JOINT", "conditional_up_logit": side_logit, "conditional_up": conditional_up,
        "activity_logit": activity_logit, "activity_probability": expit(activity_logit),
        "joint_log_probability": joint_log_probability,
    }


def forecast(current, warm_rows, ordered_latents, *, warm_axis, native_axis, warm_columns, frozen):
    """Join causal rows and apply the two frozen transforms and exact Newton state tables.

    The caller authenticates the packed feature and ordered latent rows, their
    first-seen versions and the output of the existing issue-state owner. The
    arithmetic here neither materializes a source nor authenticates availability.
    """
    issue, _ = _issue_axis(current, warm_axis, native_axis)
    n = len(issue)
    feature_columns = tuple(frozen["feature_columns"])
    _need(tuple(warm_columns) == feature_columns and len(feature_columns) == WARM_WIDTH
          and len(set(feature_columns)) == WARM_WIDTH, "EXACT_WARM_FEATURE_LAYOUT")
    _float_matrix(warm_rows, (n, WARM_WIDTH), "EXACT_GENUINE_WARM_ROWS")
    _float_matrix(ordered_latents, (n, len(TIMEFRAMES), side.WIDTH), "EXACT_ORDERED_NATIVE_LATENTS")
    warm_fit = frozen["warm_fold"]
    warm = {"prefix": warm_fit["fit_normalization"], "coefficients": warm_fit["coefficients"]}
    positions = np.arange(n, dtype=np.int64)
    warm_eta = readout._correction(warm_rows, positions, warm)
    native_eta = readout._correction(ordered_latents.reshape(n, -1), positions, frozen["ordered_fit"])
    return from_frozen_residuals(current, warm_eta, native_eta, warm_axis=warm_axis, native_axis=native_axis,
                                 tables=frozen["tables"])


def from_frozen_residuals(current, warm_eta, native_eta, *, warm_axis, native_axis, tables):
    """Assemble logits after independently authenticating the two frozen residual matrices."""
    issue, rows = _issue_axis(current, warm_axis, native_axis)
    n = len(issue)
    shape = (n, len(TIMEFRAMES))
    _need(all(isinstance(current[key], np.ndarray) and current[key].dtype == np.bool_
              and current[key].shape == shape for key in state_owner.CURRENT_KEYS),
          "EXACT_ISSUE_STATE_FIELDS")
    _need(all(isinstance(values, np.ndarray) and values.dtype == np.float64 and values.shape == shape
              and np.isfinite(values).all() for values in (warm_eta, native_eta)), "EXACT_FROZEN_RESIDUALS")
    states = np.column_stack([state_owner.own_state(current, i) for i in range(len(TIMEFRAMES))])
    codes = np.ravel_multi_index(states.T, state_model.CODE_SHAPE)
    residual = warm_eta + native_eta

    _need(tuple(tables) == TIMEFRAMES, "EXACT_FROZEN_TABLE_ORDER")
    forecasts = {}
    for i, tf in enumerate(TIMEFRAMES):
        table = tables[tf]
        activity_table = table["activity_persistence"]
        activity_prior = table["activity_prior"]
        _need((activity_table is None) == (activity_prior is None) == (tf == "D1"),
              "EXACT_FROZEN_ACTIVITY_SUPPORT:" + tf)
        state = states[:, i]
        activity = None if activity_table is None else activity_table[state]
        prior_activity = None if activity_prior is None else np.full(n, activity_prior, dtype=np.float64)
        forecasts[tf] = {
            "candidate": _frozen_predictions(activity, table["side_by_code"][codes] + residual[:, i]),
            "prior": _frozen_predictions(prior_activity, np.full(n, table["side_prior"], dtype=np.float64)),
            "persistence": _frozen_predictions(activity, table["side_persistence"][state]),
        }

    return {
        "schema_version": SCHEMA, "frozen_vintage": state_model.FROZEN_FOLD,
        "issue_ns": issue.copy(), "source_rows": rows.copy(), "state_codes": states,
        "timeframes": TIMEFRAMES, "lead_minutes": LEADS_MINUTES, "joint_class_axis": CLASS_AXIS,
        "forecasts": forecasts,
    }
