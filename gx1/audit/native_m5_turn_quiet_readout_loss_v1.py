"""Frozen own-state offset losses for shared first-turn and QUIET residuals."""

import math

import numpy as np

from gx1.audit.native_m5_turn_quiet_reference_v1 import CHUNK, HORIZONS, STATE_AXIS, TICK_NS, TIMEFRAMES


QUIET_ANCHORS_MINUTES = (5, 15, 30, 60, 120, 240, 480, 720, 1440)
_LOG_TWO = math.log(2.0)


def _need(ok, field):
    if not ok:
        raise ValueError("TURN_QUIET_READOUT_LOSS_" + field)


def _f64(values, field):
    _need(isinstance(values, np.ndarray) and values.dtype == np.float64
          and values.ndim == 1 and np.isfinite(values).all(), field)
    return values


def _states(state_codes, n):
    _need(isinstance(state_codes, np.ndarray) and state_codes.dtype.kind in "iu"
          and state_codes.shape == (n,) and np.all((state_codes >= 0) & (state_codes < len(STATE_AXIS))),
          "OWN_STATE_CODES")


def _intensity(hazard_logit):
    logits = np.asarray(hazard_logit)
    shape = (len(STATE_AXIS), len(HORIZONS))
    _need(logits.shape == shape and logits.dtype in (np.float32, np.float64)
          and np.isfinite(logits).all(), "CAUSAL_HAZARD_LOGITS")
    # -log(1 - sigmoid(logit)). Never round the hazard to 0 or 1 first.
    rates = np.logaddexp(0.0, logits.astype(np.float64))
    _need(np.all(np.isfinite(rates) & (rates > 0.0)), "REPRESENTABLE_POSITIVE_BASE_INTENSITY")
    cumulative = np.column_stack((np.zeros(len(STATE_AXIS)), np.cumsum(rates, axis=1)))
    _need(np.isfinite(cumulative).all(), "REPRESENTABLE_CUMULATIVE_BASE_INTENSITY")
    return rates, cumulative


def turn_exposures(arrays, timeframe_index, state_codes, hazard_logit):
    """Summarize the exact discrete risk intervals using one cumulative table.

    Event rows contribute no-event exposure through the bin before confirmation
    and event exposure in the confirmation bin. Censored rows contribute only
    complete known at-risk bins. Unknown issue mode contributes zero exposure.
    """
    issue = arrays["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and issue[0] >= 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % TICK_NS == 0)
          and issue[-1] <= np.iinfo(np.int64).max - len(HORIZONS) * TICK_NS,
          "EXACT_ISSUE_CLOCK")
    _need(type(timeframe_index) is int and 0 <= timeframe_index < len(TIMEFRAMES), "TIMEFRAME_INDEX")
    _states(state_codes, len(issue))
    rates, cumulative = _intensity(hazard_logit)
    shape = (len(issue), len(TIMEFRAMES))
    for key, dtype in (("issue_direction_known", np.bool_), ("first_event_observed", np.bool_),
                       ("risk_known_through_ns", np.int64), ("first_event_time_ns", np.int64)):
        values = arrays[key]
        _need(isinstance(values, np.ndarray) and values.shape == shape and values.dtype == dtype,
              "EXACT_TARGET_HEADER:" + key)
    known = arrays["issue_direction_known"][:, timeframe_index]
    observed = arrays["first_event_observed"][:, timeframe_index]
    through = arrays["risk_known_through_ns"][:, timeframe_index]
    event_time = arrays["first_event_time_ns"][:, timeframe_index]
    _need(np.all(through[~known] == -1) and np.all(through[known] >= issue[known])
          and np.all(through[known] <= issue[known] + len(HORIZONS) * TICK_NS)
          and not np.any(observed & ~known) and np.all(event_time[~observed] == -1)
          and np.all(event_time[observed] > issue[observed])
          and np.all(event_time[observed] <= through[observed])
          and np.all((event_time[observed] - issue[observed]) % TICK_NS == 0), "EXACT_COMPACT_RISK")
    count = np.zeros(len(issue), dtype=np.int64)
    stop = np.where(observed, event_time, through)
    count[known] = (stop[known] - issue[known]) // TICK_NS
    before_count = count - observed
    before = cumulative[state_codes, before_count]
    event = np.zeros(len(issue), dtype=np.float64)
    event[observed] = rates[state_codes[observed], before_count[observed]]
    return before, event, count


def _event_term(log_intensity, intensity):
    """Return -log(1-exp(-a)) and its derivative in log(a), including tail limits."""
    small = intensity <= _LOG_TWO
    small_a = intensity[small]
    # The ratio tends to 1 when a underflows to zero, while log(a) is retained.
    ratio = np.divide(-np.expm1(-small_a), small_a, out=np.ones_like(small_a), where=small_a > 0.0)
    loss = np.empty_like(intensity)
    gradient = np.empty_like(intensity)
    loss[small] = -log_intensity[small] - np.log(ratio)
    gradient[small] = -np.exp(-small_a) / ratio
    large_a = intensity[~small]
    loss[~small] = -np.log1p(-np.exp(-large_a))
    gradient[~small] = -np.exp(log_intensity[~small] - large_a) / -np.expm1(-large_a)
    return loss, gradient


def turn_loss_gradient(eta, before_exposure, event_exposure):
    """Per-row exact discrete event/censor NLL and derivative in its residual.

    Event-only rows need only a finite log intensity. A positive no-event
    exposure requires its scaled intensity representable in F64; overflow
    fails closed. No probability or residual is clipped.
    """
    eta = _f64(eta, "FINITE_RESIDUAL")
    before = _f64(before_exposure, "FINITE_BEFORE_EXPOSURE")
    event = _f64(event_exposure, "FINITE_EVENT_EXPOSURE")
    _need(eta.shape == before.shape == event.shape
          and np.all(before >= 0.0) and np.all(event >= 0.0), "MATCHED_NONNEGATIVE_EXPOSURE")
    decayed = before > 0.0
    observed = event > 0.0
    no_event = np.zeros_like(eta)
    with np.errstate(over="ignore", under="ignore"):
        no_event[decayed] = np.exp(np.log(before[decayed]) + eta[decayed])
        log_intensity = np.log(event[observed]) + eta[observed]
        intensity = np.exp(log_intensity)
        event_loss, event_gradient = _event_term(log_intensity, intensity)
    loss = no_event.copy()
    gradient = no_event.copy()
    loss[observed] += event_loss
    gradient[observed] += event_gradient
    _need(np.isfinite(loss).all() and np.isfinite(gradient).all(), "REPRESENTABLE_TURN_OBJECTIVE")
    return loss, gradient


def turn_curve_logits(eta, state_codes, hazard_logit):
    """Cumulative first-turn log odds on one TF's 288 leads.

    The caller supplies only one bounded chunk. The F64 log cumulative
    intensity is maintained through underflow; overflowing log odds fail
    closed instead of being clipped.
    """
    eta = _f64(eta, "FINITE_CURVE_RESIDUAL")
    _states(state_codes, len(eta))
    _need(len(eta) <= CHUNK, "BOUNDED_CURVE_CHUNK")
    _, cumulative = _intensity(hazard_logit)
    log_intensity = eta[:, None] + np.log(cumulative[:, 1:])[state_codes]
    with np.errstate(over="ignore", under="ignore"):
        intensity = np.exp(log_intensity)
        event_loss, _ = _event_term(log_intensity, intensity)
        logits = intensity - event_loss
    _need(np.isfinite(logits).all(), "REPRESENTABLE_TURN_CURVE")
    return logits


def quiet_loss_gradient(eta, offset, known, quiet):
    """Per-row sums over known QUIET anchors with a shared log-odds residual."""
    eta = _f64(eta, "FINITE_QUIET_RESIDUAL")
    _need(isinstance(offset, np.ndarray) and offset.ndim == 2 and offset.dtype == np.float64
          and len(offset) == len(eta) and 0 < offset.shape[1] <= len(QUIET_ANCHORS_MINUTES)
          and all(isinstance(a, np.ndarray) and a.dtype == np.bool_ and a.shape == offset.shape
                  for a in (known, quiet)), "MATCHED_QUIET_ANCHORS")
    signed = np.zeros_like(offset)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add(offset, eta[:, None], out=signed, where=known)
    _need(np.isfinite(signed).all(), "FINITE_KNOWN_QUIET_LOGITS")
    sign = np.where(quiet, -1.0, 1.0)
    signed *= sign
    losses = np.logaddexp(0.0, signed)
    derivatives = sign * np.exp(-np.logaddexp(0.0, -signed))
    return (np.sum(losses, axis=1, where=known), np.sum(derivatives, axis=1, where=known))
