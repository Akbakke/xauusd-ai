"""Frozen H4 common level and per-own-state intercept corrections."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from gx1.audit import native_m5_h4_probability_calibration_v1 as base


GLOBAL = "global_level"
STATE = "state_level"
STATES = tuple(base.model.STATES)
UNKNOWN = STATES.index("UNKNOWN")
PSEUDO_MASS = 1.0
SOURCE = "gx1/audit/native_m5_h4_state_level_v1.py"
SOURCES = tuple(dict.fromkeys((
    SOURCE, "tests/test_native_m5_h4_state_level_v1.py", *base.SOURCES,
)))


def need(ok, detail):
    if not ok:
        raise ValueError("H4_STATE_LEVEL_" + detail)


def contract():
    return {
        "schema_version": "gx1_native_m5_h4_own_state_level_v1",
        "base_vintage": base.FOLD,
        "fit_axis": "Known H4 active sides on archived 2025 score rows with strict common maturity before 2026.",
        "states": list(STATES),
        "global": "One unrestricted intercept on raw H4 logits across all known fit sides.",
        "state": "One intercept increment per observed known current state on top of the frozen common level.",
        "shrinkage": "A Bernoulli pseudo-observation with target 0.5 and logit equal to the state increment.",
        "pseudo_observations_per_observed_state": PSEUDO_MASS,
        "fallback": "Observed UNKNOWN and any absent current state receive zero increment.",
        "free_slope": False,
        "root_tolerance": base.ROOT_TOL,
        "normalized_gradient_tolerance": base.GRAD_TOL,
        "maximum_iterations_per_root": base.MAX_ITER,
        "test_data_used": False,
    }


def _codes(codes, shape):
    need(isinstance(codes, np.ndarray) and codes.shape == shape and codes.dtype.kind in "iu"
         and np.all((codes >= 0) & (codes < len(STATES))), "EXACT_CAUSAL_OWN_STATE_AXIS")
    return codes.astype(np.int64, copy=False)


def _state_root(level, up):
    def gradient(delta):
        return float(base._residual(level + delta, up).sum()) + PSEUDO_MASS * (expit(delta) - 0.5)

    # Each real and pseudo probability is at most 1/(4*(n+1)) at the
    # lower bracket, and at least 1 minus that value at the upper bracket.
    span = float(np.log(4 * len(up) + 3))
    lower = min(-span, -float(level.max()) - span)
    upper = max(span, -float(level.min()) + span)
    need(np.isfinite([lower, upper]).all() and gradient(lower) < 0 < gradient(upper), "STATE_ROOT_BRACKETED")
    delta, root = brentq(gradient, lower, upper, xtol=base.ROOT_TOL, maxiter=base.MAX_ITER, full_output=True)
    shifted = level + delta
    gradient_sum = abs(gradient(delta))
    normalized_gradient = gradient_sum / (len(up) + PSEUDO_MASS)
    global_nll, state_nll = base._loss(level, up), base._loss(shifted, up)
    penalty = float(PSEUDO_MASS * (np.logaddexp(-0.5 * delta, 0.5 * delta) - np.log(2.0)))
    need(root.converged and np.isfinite([delta, global_nll, state_nll, penalty]).all()
         and normalized_gradient <= base.GRAD_TOL
         and state_nll + penalty / len(up) <= global_nll + base.GRAD_TOL, "CERTIFIED_STATE_LEVEL_ROOT")
    return {
        "increment": float(delta), "root_fit": True, "iterations": int(root.iterations),
        "global_NLL": global_nll, "state_NLL": state_nll, "pseudo_loss_above_zero": penalty,
        "gradient_abs_sum": gradient_sum, "normalized_gradient_abs": normalized_gradient,
    }


def fit_state_levels(issue_ns, logits, y, codes):
    """Fit only the known-side archived 2025 OOF clock with common target maturity."""
    base._series(issue_ns, y, logits)
    codes = _codes(codes, issue_ns.shape)
    start, stop = base.links._axis(int(base.FOLD))
    need(issue_ns[0] >= start and issue_ns[-1] < stop - base.links.PURGE_NS
         and stop == base.later.LOWER_NS and y.any() and (~y).any(), "MATURE_OUT_OF_SAMPLE_2025_ROWS")
    intercept = base._intercept(logits, y, float(logit(y.mean())))
    level = logits + intercept
    raw_nll, level_nll = base._loss(logits, y), base._loss(level, y)
    gradient = abs(float(base._residual(level, y).mean()))
    need(np.isfinite([intercept, raw_nll, level_nll]).all() and gradient <= base.GRAD_TOL
         and level_nll <= raw_nll + base.GRAD_TOL, "CERTIFIED_GLOBAL_LEVEL_ROOT")

    groups = {}
    for code, name in enumerate(STATES):
        take = codes == code
        rows = int(take.sum())
        groups[name] = {
            "known_side_rows": rows, "known_UP_rows": int(np.count_nonzero(take & y)),
            **(_state_root(level[take], y[take]) if rows and code != UNKNOWN else
               {"increment": 0.0, "root_fit": False, "fallback": "UNKNOWN" if code == UNKNOWN else "ABSENT"}),
        }

    digest_array = base.links.data._digest
    proof = {
        "contract_sha256": base._digest(contract()), "fit_fold": base.FOLD, "converged": True,
        "fit_end_exclusive_ns": stop, "first_issue_ns": int(issue_ns[0]), "last_issue_ns": int(issue_ns[-1]),
        "last_common_target_maturity_ns": int(issue_ns[-1]) + base.links.PURGE_NS,
        "known_side_rows": len(y), "known_UP_rows": int(y.sum()),
        "issue_ns_sha256": digest_array(issue_ns), "side_truth_sha256": digest_array(y),
        "raw_logit_sha256": digest_array(logits), "causal_codes_sha256": digest_array(codes),
        "scalar_roots_fit": 1 + sum(group["root_fit"] for group in groups.values()),
        GLOBAL: {"intercept": intercept, "normalized_gradient_abs": gradient, "raw_NLL": raw_nll, "global_NLL": level_nll},
        STATE: groups, "test_data_used": False,
    }
    return {**proof, "sha256": base._digest(proof)}


def validate_frozen(fitted):
    """Return the authenticated map hash before any later outcome access."""
    need(fitted["converged"] is True and fitted["test_data_used"] is False
         and fitted["fit_fold"] == base.FOLD and fitted["contract_sha256"] == base._digest(contract())
         and fitted["sha256"] == base._digest({k: v for k, v in fitted.items() if k != "sha256"})
         and set(fitted[STATE]) == set(STATES), "BOUND_CONVERGED_2025_MAP")
    intercept = fitted[GLOBAL]["intercept"]
    increments = np.asarray([fitted[STATE][name]["increment"] for name in STATES], dtype=np.float64)
    need(np.isfinite(intercept) and np.isfinite(increments).all() and increments[UNKNOWN] == 0.0
         and all(group["root_fit"] or group["increment"] == 0.0 for group in fitted[STATE].values()),
         "FINITE_LEVELS_AND_ZERO_FALLBACK")
    return fitted["sha256"]


def apply_state_levels(logits, codes, fitted):
    """Apply the two frozen nested maps without observing any later outcome."""
    need(isinstance(logits, np.ndarray) and logits.ndim == 1 and logits.dtype == np.float64
         and np.isfinite(logits).all(), "EXACT_F64_RAW_LOGITS")
    codes = _codes(codes, logits.shape)
    validate_frozen(fitted)
    intercept = fitted[GLOBAL]["intercept"]
    increments = np.asarray([fitted[STATE][name]["increment"] for name in STATES], dtype=np.float64)
    common = logits + intercept
    conditional = common + increments[codes]
    need(np.isfinite(common).all() and np.isfinite(conditional).all(), "FINITE_FROZEN_LEVELS")
    return {GLOBAL: common, STATE: conditional}


def rank_witness(raw, adjusted, codes):
    """Verify within-state ordering and count F64 collapse of strictly ordered neighbors."""
    need(isinstance(raw, np.ndarray) and raw.ndim == 1 and raw.dtype == np.float64
         and isinstance(adjusted, np.ndarray) and adjusted.shape == raw.shape and adjusted.dtype == np.float64
         and np.isfinite(raw).all() and np.isfinite(adjusted).all(), "EXACT_MATCHED_RANK_AXES")
    codes = _codes(codes, raw.shape)
    order = np.lexsort((raw, codes))
    old, new, states = raw[order], adjusted[order], codes[order]
    same_state = states[1:] == states[:-1]
    originally_distinct = old[1:] > old[:-1]
    reversed_rank = same_state & (new[1:] < new[:-1])
    exact_ties = new[1:] == new[:-1]
    need(not reversed_rank.any() and np.all(exact_ties[same_state & ~originally_distinct]),
         "WITHIN_STATE_RANK_OR_EXACT_TIES_CHANGED")
    return {
        "within_state_order_reversals": 0,
        "new_adjacent_ties": int(np.count_nonzero(same_state & originally_distinct & exact_ties)),
    }
