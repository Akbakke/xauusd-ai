"""Pure issue-time application of the frozen M15 first-turn readout."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_readout_fit_v1 as readout
from gx1.audit import native_m5_turn_quiet_readout_loss_v1 as loss
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_frozen_turn_issue_predict_v1.py"
SCHEMA = "gx1_native_m5_frozen_turn_issue_predict_v1"
TIMEFRAMES = score.TIMEFRAMES
TIMEFRAME = "M15"
TIMEFRAME_INDEX = TIMEFRAMES.index(TIMEFRAME)
HORIZONS_MINUTES = score.HORIZONS
NATIVE_LEAD_MINUTES = score.NATIVE_LEADS[TIMEFRAME]
NATIVE_SHAPE = (1, len(TIMEFRAMES), 128)
STATE_AXIS = score.prior.STATE_AXIS
FROZEN_VINTAGE = "2025"
FROZEN_FIT_CUTOFF_NS = 1735689600000000000
FROZEN_FIT_ROWS = 212_508
_FIRST_ROW = np.zeros(1, dtype=np.int64)


def _need(ok, field):
    if not ok:
        raise ValueError("FROZEN_TURN_ISSUE_PREDICT_" + field)


def _fit_and_hazards(fit_cell):
    fit, reference = fit_cell["fit"], fit_cell["reference"]
    axis = reference["fit_axis"]
    head = fit["fit"]["heads"]["turn_hazard"][TIMEFRAME]
    _need(fit_cell["cutoff_ns"] == axis["fit_cutoff_ns"] == FROZEN_FIT_CUTOFF_NS
          and axis["last_target_maturity_ns"] < FROZEN_FIT_CUTOFF_NS
          and fit_cell["fit_rows"] == fit["prefix"]["rows"] == axis["common_mature_issue_rows"] == FROZEN_FIT_ROWS
          and head["supported"] is True and head["converged"] is True, "FROZEN_2025_M15_FIT")
    _need(tuple(reference["timeframes"]) == TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == HORIZONS_MINUTES
          and tuple(reference["state_axis"]) == STATE_AXIS, "EXACT_REFERENCE_AXES")
    hazard = reference["turn_hazard"]
    shape = (len(TIMEFRAMES), len(HORIZONS_MINUTES))
    prefix = score.existing._logits(hazard["global"], "logit", shape)[TIMEFRAME_INDEX]
    own = score.existing._logits(hazard["by_state"], "logit", (shape[0], len(STATE_AXIS), shape[1]))[TIMEFRAME_INDEX]
    return fit, np.broadcast_to(prefix, own.shape), own


def _causal_state(state_code, direction_known, current_up):
    _need(isinstance(state_code, (int, np.integer)) and not isinstance(state_code, (bool, np.bool_))
          and 0 <= state_code < len(STATE_AXIS), "EXACT_NOW_STATE")
    _need(isinstance(direction_known, (bool, np.bool_)) and isinstance(current_up, (bool, np.bool_))
          and (direction_known or not current_up), "EXACT_FSM_START_DIRECTION")
    code = int(state_code)
    state = STATE_AXIS[code]
    if state == "ACTIVE_SIDE_UNKNOWN":
        _need(not direction_known, "NOW_STATE_FSM_DIRECTION_CONFLICT")
    if state in ("DOWN", "UP"):
        _need(direction_known and bool(current_up) == (state == "UP"), "NOW_STATE_FSM_DIRECTION_CONFLICT")
    # The activity code and confirmed direction are distinct. QUIET or UNKNOWN
    # activity can coexist with a retained, known direction in the canonical FSM.
    return code, state


def _curve(eta, state_code, table):
    z = loss.turn_curve_logits(np.asarray([eta], dtype=np.float64), np.asarray([state_code], dtype=np.int8), table)[0]
    probability = np.exp(-np.logaddexp(0.0, -z))
    _need(np.isfinite(probability).all() and np.all((0.0 <= probability) & (probability <= 1.0))
          and np.all(probability[1:] >= probability[:-1]), "VALID_MONOTONE_FIRST_TURN_CDF")
    return z, probability


def forecast(latent, state_code, direction_known, current_up, fit_cell):
    """Return frozen M15 cumulative first-turn forecasts for one issue, when eligible.

    The caller authenticates the saved fit artifact and supplies independently
    verified as-of inputs. Current direction is never inferred from activity,
    latent values, or future path outcomes. Arrays are F64 in lead order.
    """
    _need(isinstance(latent, np.ndarray) and latent.dtype == np.float32 and latent.shape == NATIVE_SHAPE
          and latent.flags.c_contiguous and np.isfinite(latent).all(), "EXACT_SINGLE_NATIVE_LATENT")
    code, state = _causal_state(state_code, direction_known, current_up)
    available = bool(direction_known)
    issue = {
        "schema_version": SCHEMA, "frozen_vintage": FROZEN_VINTAGE,
        "timeframe": TIMEFRAME, "timeframe_index": TIMEFRAME_INDEX, "input_timeframes": TIMEFRAMES,
        "horizons_minutes": HORIZONS_MINUTES, "native_lead_minutes": NATIVE_LEAD_MINUTES,
        "state_code": code, "state": state, "direction_known": available, "current_up": bool(current_up),
        "status": "OK" if available else "UNKNOWN_START_DIRECTION",
        "eta": None, "logit": None, "probability": None,
        "own_state_logit": None, "own_state_probability": None,
        "prefix_prior_logit": None, "prefix_prior_probability": None,
    }
    if not available:
        return issue

    fit, global_hazard, own_hazard = _fit_and_hazards(fit_cell)
    eta = float(readout.predict_residual(latent.reshape(1, -1), _FIRST_ROW, fit)["turn_hazard"][0, TIMEFRAME_INDEX])
    issue["eta"] = eta
    issue["logit"], issue["probability"] = _curve(eta, code, own_hazard)
    issue["own_state_logit"], issue["own_state_probability"] = _curve(0.0, code, own_hazard)
    issue["prefix_prior_logit"], issue["prefix_prior_probability"] = _curve(0.0, 0, global_hazard)
    return issue
