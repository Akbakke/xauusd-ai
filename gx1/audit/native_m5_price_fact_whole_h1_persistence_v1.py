"""Causal persistence of the latest fully closed provider H1 state."""

import numpy as np

from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS, fully_future_state_contract


_STATE_CONTRACT = fully_future_state_contract()
H1_NS = _STATE_CONTRACT["tf_duration_ns"]["H1"]
H1_ORIGIN_NS = _STATE_CONTRACT["tf_origin_ns"]["H1"]
STRUCTURAL_UNAVAILABLE, ACTIVITY_UNKNOWN, QUIET, ACTIVE_SIDE_UNKNOWN, DOWN, UP = range(6)
STATE_ORDER = ("STRUCTURAL_UNAVAILABLE", "ACTIVITY_UNKNOWN", "QUIET", "ACTIVE_SIDE_UNKNOWN", "DOWN", "UP")
PROVIDER_KEYS = ("target_start_ns", "validity_ns", "hlc")
PROJECTED_KEYS = ("issue_ns", "provider_start_ns", "provider_close_ns", "state")
FORECAST_KEYS = ("side_probability", "side_logit")


def _need(ok, reason):
    if not ok:
        raise ValueError("WHOLE_H1_PERSISTENCE_" + reason)


def _increasing_i64(values):
    return (isinstance(values, np.ndarray) and values.dtype == np.int64 and values.ndim == 1
            and np.all(values > 0) and np.all(values[1:] > values[:-1]))


def _issue_axis(issue_ns):
    _need(_increasing_i64(issue_ns) and issue_ns.size > 0 and np.all(issue_ns % TICK_NS == 0), "ISSUE_AXIS")


def _readonly(**arrays):
    for value in arrays.values():
        value.flags.writeable = False
    return arrays


def project(issue_ns, provider_h1, *, activity_scale, scale_available_ns):
    """Apply the native HLC state rule to the most recent provider close at each issue.

    The caller binds the complete provider H1 rows and original issue-time ATR
    scale to their upstream certificates before passing the arrays here.
    """
    _issue_axis(issue_ns)
    _need(isinstance(activity_scale, np.ndarray) and activity_scale.dtype == np.float64
          and activity_scale.shape == issue_ns.shape and isinstance(scale_available_ns, np.ndarray)
          and scale_available_ns.dtype == np.int64 and scale_available_ns.shape == issue_ns.shape,
          "SCALE_SHAPE")
    finite_scale = np.isfinite(activity_scale)
    _need(np.all(np.isnan(activity_scale) | (finite_scale & (activity_scale >= 0)))
          and np.all((scale_available_ns[finite_scale] > 0) & (scale_available_ns[finite_scale] <= issue_ns[finite_scale])),
          "CAUSAL_ATR_SCALE")
    _need(type(provider_h1) is dict and set(provider_h1) == set(PROVIDER_KEYS), "PROVIDER_MEMBERS")
    start, close, hlc = (provider_h1[key] for key in PROVIDER_KEYS)
    _need(_increasing_i64(start) and _increasing_i64(close) and start.shape == close.shape
          and np.all((start - H1_ORIGIN_NS) % H1_NS == 0) and np.all(close - start == H1_NS), "PROVIDER_H1_CLOCK")
    _need(isinstance(hlc, np.ndarray) and hlc.dtype == np.float64 and hlc.shape == (start.size, 3), "PROVIDER_HLC_SHAPE")

    previous = np.searchsorted(close, issue_ns, side="right") - 1
    has_close = previous >= 0
    selected = previous[has_close]
    provider_start_ns = np.full(issue_ns.shape, -1, dtype=np.int64)
    provider_close_ns = provider_start_ns.copy()
    provider_start_ns[has_close], provider_close_ns[has_close] = start[selected], close[selected]
    high, low, endpoint = hlc[selected].T
    _need(np.all(np.isfinite(high) & np.isfinite(low) & np.isfinite(endpoint))
          and np.all((low > 0) & (low <= endpoint) & (endpoint <= high)), "CLOSED_PROVIDER_FINITE_HLC")

    scale = activity_scale[has_close]
    span = high - low
    active = np.isfinite(scale) & (span > 0) & (span >= scale)
    quiet = (span == 0) | (np.isfinite(scale) & (span < scale))
    up_material = np.where(scale > 0, endpoint - low >= scale, endpoint - low > 0)
    down_material = np.where(scale > 0, high - endpoint >= scale, high - endpoint > 0)
    side = active & (up_material ^ down_material)
    closed_state = np.full(selected.shape, ACTIVITY_UNKNOWN, dtype=np.int8)
    closed_state[quiet] = QUIET
    closed_state[active] = ACTIVE_SIDE_UNKNOWN
    closed_state[side & down_material] = DOWN
    closed_state[side & up_material] = UP
    state = np.full(issue_ns.shape, STRUCTURAL_UNAVAILABLE, dtype=np.int8)
    state[has_close] = closed_state
    return _readonly(issue_ns=issue_ns.copy(), provider_start_ns=provider_start_ns,
                     provider_close_ns=provider_close_ns, state=state)


def forecast(projected, train_prior):
    """Forecast conditional UP using one carried certified state and one old TRAIN prior."""
    _need(type(projected) is dict and set(projected) == set(PROJECTED_KEYS), "PROJECTED_MEMBERS")
    issue, start, close, state = (projected[key] for key in PROJECTED_KEYS)
    _issue_axis(issue)
    _need(all(isinstance(value, np.ndarray) and value.dtype == dtype and value.shape == issue.shape
              for value, dtype in ((start, np.int64), (close, np.int64), (state, np.int8)))
          and np.all((state >= STRUCTURAL_UNAVAILABLE) & (state <= UP)), "PROJECTED_SHAPE_AND_STATE")
    unavailable = state == STRUCTURAL_UNAVAILABLE
    _need(np.all((start[unavailable] == -1) & (close[unavailable] == -1))
          and np.all((start[~unavailable] > 0) & (close[~unavailable] <= issue[~unavailable]))
          and np.all(close[~unavailable] - start[~unavailable] == H1_NS), "PROJECTED_CAUSAL_CLOCK")
    _need(isinstance(train_prior, (float, np.floating)) and 0 < train_prior < 1, "TRAIN_PRIOR")
    p = float(train_prior)
    down, up = p / 2.0, (1.0 + p) / 2.0
    _need(0 < down < p < up < 1, "FINITE_PROBABILITIES")
    probability = np.full(issue.shape, p, dtype=np.float64)
    probability[state == DOWN] = down
    probability[state == UP] = up
    return _readonly(side_probability=probability, side_logit=np.log(probability) - np.log1p(-probability))
