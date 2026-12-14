"""Prefix-only empirical first-turn hazards and endpoint QUIET references."""

import numpy as np

from gx1.audit import native_m5_h1_dynamic_linear_v1 as state_owner
from gx1.contracts import market_state_native_m5_targets_v1 as targets


TIMEFRAMES = tuple(targets.TIMEFRAMES)
HORIZONS = tuple(targets.DIRECTION_PATH_HAZARD_HORIZONS)
STATE_AXIS = tuple(state_owner._PERSISTENCE_STATES)
CURRENT_KEYS = ("current_activity", "current_activity_known", "current_up", "current_direction_known")
FIT_KEYS = ("issue_ns", "source_rows", *CURRENT_KEYS, "state_activity", "state_activity_known",
            "issue_direction_known", "risk_known_through_ns", "first_event_observed", "first_event_time_ns")
CHUNK = targets.DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS
MINUTE_NS = 60_000_000_000
TICK_NS = targets.TICK_NS
SOURCE = "gx1/audit/native_m5_turn_quiet_reference_v1.py"
SOURCES = (SOURCE, "tests/test_native_m5_turn_quiet_reference_v1.py",
           "gx1/audit/native_m5_h1_dynamic_linear_v1.py",
           "gx1/contracts/market_state_native_m5_targets_v1.py",
           "gx1/contracts/market_state_ta_integrated_objective_v1.py")


def need(ok, detail):
    if not ok:
        raise ValueError("TURN_QUIET_REFERENCE_" + detail)


def own_state(arrays, timeframe):
    """Preserve the established five-way current-state encoding on one TF."""
    need(type(timeframe) is int and 0 <= timeframe < len(TIMEFRAMES), "EXACT_TIMEFRAME_INDEX")
    n = len(arrays["current_activity"])
    need(all(isinstance(arrays[k], np.ndarray) and arrays[k].dtype == np.bool_
             and arrays[k].shape == (n, len(TIMEFRAMES)) for k in CURRENT_KEYS), "EXACT_CURRENT_STATE_AXES")
    fields = {key: arrays[key][:, timeframe] for key in CURRENT_KEYS}
    need(not np.any(fields["current_activity"] & ~fields["current_activity_known"])
         and not np.any(fields["current_up"] & ~fields["current_direction_known"]), "EXACT_CURRENT_STATE_MASKS")
    return state_owner._current_state(fields)


def _fit_axis(train, cutoff_ns):
    issue, source = (train[key] for key in ("issue_ns", "source_rows"))
    need(isinstance(issue, np.ndarray) and issue.ndim == 1 and issue.size > 0
         and issue.dtype == np.int64 and isinstance(source, np.ndarray) and source.shape == issue.shape
         and source.dtype == np.int64 and issue[0] > 0 and source[0] >= 0
         and (np.diff(issue) > 0).all() and (np.diff(source) > 0).all()
         and (issue % TICK_NS == 0).all()
         and type(cutoff_ns) is int and issue[-1] < cutoff_ns <= np.iinfo(np.int64).max
         and cutoff_ns % TICK_NS == 0, "EXACT_CHRONOLOGICAL_TRAIN_AXIS")
    need(tuple(targets.DIRECTION_PATH_STATE_HORIZONS) == HORIZONS
         and np.array_equal(np.asarray(HORIZONS, dtype=np.int64) * MINUTE_NS,
                            np.arange(1, len(HORIZONS) + 1, dtype=np.int64) * TICK_NS),
         "EXACT_COMMON_HORIZON_GRID")
    maturity_ns = HORIZONS[-1] * MINUTE_NS
    count = int(np.searchsorted(issue, cutoff_ns - maturity_ns, side="left"))
    need(count > 0 and int(issue[count - 1]) + maturity_ns < cutoff_ns, "STRICT_COMMON_MATURITY")
    for key in FIT_KEYS[2:]:
        a = train[key]
        need(isinstance(a, np.ndarray) and a.dtype.str == targets.DIRECTION_PATH_ARRAY_DTYPES[key]
             and a.shape == targets._direction_path_shape(key, len(issue)), "EXACT_TRAIN_MEMBER:" + key)
    return count, {
        "source_issue_rows": len(issue), "common_mature_issue_rows": count,
        "common_immature_excluded_issue_rows": len(issue) - count,
        "fit_cutoff_ns": cutoff_ns, "common_maturity_minutes": HORIZONS[-1],
        "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[count - 1]),
        "last_target_maturity_ns": int(issue[count - 1]) + maturity_ns,
        "issue_ns_sha256": state_owner.digest(issue[:count]),
        "source_rows_sha256": state_owner.digest(source[:count]),
    }


def _risk_counts(issue, known, through, observed, event_time, state):
    """One last-at-risk histogram and one event histogram per current state."""
    need(np.all(through[~known] == -1)
         and np.all(through[known] >= issue[known])
         and np.all(through[known] <= issue[known] + TICK_NS * len(HORIZONS))
         and not np.any(observed & ~known)
         and np.all(event_time[~observed] == -1)
         and np.all(event_time[observed] > issue[observed])
         and np.all(event_time[observed] <= through[observed])
         and np.all((event_time[observed] - issue[observed]) % TICK_NS == 0),
         "EXACT_COMPACT_HAZARD_DOMAIN")
    width = len(HORIZONS) + 1
    last = np.where(observed, event_time, through)
    last_bin = (last[known] - issue[known]) // TICK_NS
    event_bin = (event_time[observed] - issue[observed]) // TICK_NS
    state = state.astype(np.int64, copy=False)
    ends = np.bincount(state[known] * width + last_bin, minlength=len(STATE_AXIS) * width)
    events = np.bincount(state[observed] * width + event_bin, minlength=len(STATE_AXIS) * width)
    risk = np.cumsum(ends.reshape(-1, width)[:, :0:-1], axis=1, dtype=np.int64)[:, ::-1]
    return risk, events.reshape(-1, width)[:, 1:]


def _probability_table(known, positive):
    """Same Beta(1,1) convention as the archived full-day TRAIN reference."""
    need(np.all(known >= positive) and np.all(positive >= 0), "NONNEGATIVE_BINOMIAL_COUNTS")
    global_known, global_positive = known.sum(axis=1), positive.sum(axis=1)
    base = (global_positive + 1) / (global_known + 2)
    conditional = np.where(known > 0, (positive + 1) / (known + 2), base[:, None, :])
    global_status = np.where(global_known > 0, "FITTED", "UNFITTED_uniform_pseudocount_reference")
    conditional_status = np.where(
        known > 0, "FITTED",
        np.where(global_known[:, None, :] > 0, "PREFIX_GLOBAL_NO_STATE_SUPPORT",
                 "UNFITTED_uniform_pseudocount_reference"),
    )

    def report(n, k, p, status):
        logits = np.log(p) - np.log1p(-p)
        need(np.isfinite(logits).all(), "FINITE_LAPLACE_LOGITS")
        return {"known_counts": n.tolist(), "positive_counts": k.tolist(), "probability": p.tolist(),
                "logit": logits.tolist(), "fit_status": status.tolist()}

    return {"global": report(global_known, global_positive, base, global_status),
            "by_state": report(known, positive, conditional, conditional_status)}


def fit_reference(train, cutoff_ns):
    """Count prefix outcomes with one bounded TF slice and no dense risk grid."""
    count, axis = _fit_axis(train, cutoff_ns)
    shape = len(TIMEFRAMES), len(STATE_AXIS), len(HORIZONS)
    hazard_risk, hazard_event, activity_known, quiet = (np.zeros(shape, dtype=np.int64) for _ in range(4))
    for left in range(0, count, CHUNK):
        part = slice(left, min(left + CHUNK, count))
        issue = train["issue_ns"][part]
        current = {key: train[key][part] for key in CURRENT_KEYS}
        for tf in range(len(TIMEFRAMES)):
            state = own_state(current, tf)
            known = train["issue_direction_known"][part, tf]
            need(np.array_equal(known, current["current_direction_known"][:, tf]), "EXACT_ISSUE_DIRECTION_MASK")
            risk, event = _risk_counts(issue, known, train["risk_known_through_ns"][part, tf],
                                       train["first_event_observed"][part, tf],
                                       train["first_event_time_ns"][part, tf], state)
            hazard_risk[tf] += risk
            hazard_event[tf] += event
            observed = train["state_activity_known"][part, tf]
            active = train["state_activity"][part, tf]
            need(not np.any(active & ~observed), "ACTIVE_REQUIRES_OBSERVED_ENDPOINT_ACTIVITY")
            inactive = observed & ~active
            for code in range(len(STATE_AXIS)):
                rows = state == code
                activity_known[tf, code] += np.count_nonzero(observed[rows], axis=0)
                quiet[tf, code] += np.count_nonzero(inactive[rows], axis=0)
    return {
        "fit_axis": axis, "timeframes": list(TIMEFRAMES), "horizons_minutes": list(HORIZONS),
        "state_axis": list(STATE_AXIS), "axis_order": {"global": ["timeframe", "lead"],
                                                      "by_state": ["timeframe", "own_state", "lead"]},
        "fit_law": ("Canonical Beta(1,1) on observed prefix counts for each supported cell. An unsupported "
                    "own-state cell uses the exact prefix-global Laplace prior for its TF and lead; an unsupported "
                    "global cell uses the canonical unfitted uniform pseudocount reference."),
        "turn_hazard": _probability_table(hazard_risk, hazard_event),
        "quiet": _probability_table(activity_known, quiet),
        "native_fit_calls": 0, "test_data_used": False,
    }
