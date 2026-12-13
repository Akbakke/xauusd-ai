"""Pair interactions with grouped projections over frozen five-timeframe forecasts."""

from itertools import combinations, product

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_five_tf_feature_residual_model_v1 as bounds
from gx1.audit import native_m5_five_tf_probability_model_v1 as model
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics


TIMEFRAMES = model.TIMEFRAMES
STATES = model.STATES
CODE_COUNT = len(model.TRUTH_TABLE)
L2 = bounds.L2
STATE_AXES = {
    "side": {"UNKNOWN": None, "QUIET": 0, "ACTIVE_SIDE_UNKNOWN": None, "DOWN": -1, "UP": 1},
    "activity": {"UNKNOWN": None, "QUIET": 0, "ACTIVE_SIDE_UNKNOWN": 1, "DOWN": 1, "UP": 1},
}
MODES = tuple(product(STATE_AXES, repeat=2))


def _require(condition, detail):
    if not condition:
        raise ValueError("FIVE_TF_PAIR_INTERACTION_" + detail)


def _terms(target):
    context = [i for i in range(len(TIMEFRAMES)) if i != target]
    return [(left, right, a, b) for left, right in combinations(context, 2) for a, b in MODES]


def _term_name(term):
    left, right, a, b = term
    return {"left_timeframe": TIMEFRAMES[left], "left_axis": a,
            "right_timeframe": TIMEFRAMES[right], "right_axis": b}


def solver_contract():
    return {
        "schema_version": "gx1_five_tf_context_pair_interaction_v1",
        "timeframes": list(TIMEFRAMES), "state_axis": list(STATES), "state_code_count": CODE_COUNT,
        "state_code_layout": "base-five C-order table over the five current-timeframe states",
        "state_axis_values": {k: {state: lookup[state] for state in STATES} for k, lookup in STATE_AXES.items()},
        "ordered_terms": {tf: [_term_name(t) for t in _terms(i)] for i, tf in enumerate(TIMEFRAMES)},
        "projection": "per-term weighted least squares of the raw product against target-own dummies and frozen additive design on supported FIT codes; weights are known-side row counts, without side outcomes",
        "numerical_zero": "F64 epsilon times maximum supported nuisance matrix dimension times maximum absolute scale of one, raw product and nuisance projection",
        "RMS_scaling": "whole mature head-known-side FIT prefix, counting exact zero outside term support",
        "support": "both constituents observable and state code seen on the head-known FIT population; otherwise exactly zero",
        "method": "row-wise F64 Newton with Cholesky and Armijo backtracking",
        "offset": "exact frozen row-wise logit retained even for repeated state codes",
        "objective": "mean known-side Bernoulli NLL plus L2 squared coefficient norm / 2",
        "normalized_l2": L2, "free_intercept": False,
        "working_gradient_tolerance": bounds.WORKING_GRADIENT_TOLERANCE,
        "certified_gradient_tolerance": bounds.GRADIENT_TOLERANCE,
        "max_iterations": bounds.MAX_ITERATIONS,
        "max_line_search": model.LINE_SEARCH_TRIALS, "armijo_fraction": model.ARMIJO_FRACTION,
        "backtrack_factor": model.BACKTRACK_FACTOR,
    }


def state_codes(labels):
    """Encode only causal current state arrays on the canonical timeframe axis."""
    keys = tuple(key for key in metrics._LABELS if key.startswith("current_"))
    active, known, up, side_known = (labels[key] for key in keys)
    _require(isinstance(active, np.ndarray) and active.ndim == 2 and active.shape[1] == len(TIMEFRAMES)
             and all(isinstance(labels[key], np.ndarray) and labels[key].dtype == np.bool_
                     and labels[key].shape == active.shape for key in keys), "CURRENT_BOOLEAN_STATE_AXES")
    _require(not np.any(active & ~known) and not np.any(up & ~side_known), "CURRENT_MASKS")
    state = np.column_stack([metrics._current_state({key: labels[key][:, i] for key in keys})
                             for i in range(len(TIMEFRAMES))])
    return np.ravel_multi_index(state.T, model.CODE_SHAPE).astype(np.int64, copy=False)


def _codes(codes):
    _require(isinstance(codes, np.ndarray) and codes.dtype == np.int64 and codes.ndim == 1
             and np.all((0 <= codes) & (codes < CODE_COUNT)), "CANONICAL_CODE_AXIS")


def _interaction_design(target, counts):
    table = model.TRUTH_TABLE
    additive, _ = model._design(target)
    nuisance = np.column_stack((np.eye(len(STATES))[table[:, target]], additive))
    axes = {name: np.array([lookup[state] if lookup[state] is not None else np.nan for state in STATES])
            for name, lookup in STATE_AXES.items()}
    terms = _terms(target)
    result = np.zeros((CODE_COUNT, len(terms)), dtype=np.float64)
    summary = []
    fit_rows = int(counts.sum())
    for j, term in enumerate(terms):
        left, right, a, b = term
        first, second = axes[a][table[:, left]], axes[b][table[:, right]]
        supported = (counts > 0) & np.isfinite(first) & np.isfinite(second)
        w = counts[supported]
        fit_support = int(w.sum())
        report = {**_term_name(term), "observed_codes": int(supported.sum()), "observed_fit_rows": fit_support,
                  "nonzero_codes": 0, "nonzero_fit_rows": 0}
        if fit_support:
            base = nuisance[supported]
            raw = first[supported] * second[supported]
            weight = np.sqrt(w / fit_support)
            eps_shape = np.finfo(np.float64).eps * max(base.shape)
            projection, _, rank, _ = np.linalg.lstsq(base * weight[:, None], raw * weight, rcond=eps_shape)
            additive_part = base @ projection
            residual = raw - additive_part
            tolerance = float(eps_shape * max(1.0, np.max(np.abs(raw)), np.max(np.abs(additive_part))))
            residual[np.abs(residual) <= tolerance] = 0.0
            rms = float(np.sqrt(np.dot(w, residual ** 2) / fit_rows))
            report.update(nuisance_rank=int(rank), zero_tolerance=tolerance, RMS_before_scaling=rms)
            if rms > tolerance:
                standardized = residual / rms
                result[supported, j] = standardized
                nonzero = standardized != 0.0
                report.update(nonzero_codes=int(nonzero.sum()), nonzero_fit_rows=int(w[nonzero].sum()),
                              normalized_weighted_projection_residue=float(np.max(np.abs(
                                  base.T @ ((w / fit_rows) * standardized)))))
        summary.append(report)
    return result, summary


def _fit_head(target, codes, offset, up):
    counts = np.bincount(codes, minlength=CODE_COUNT)
    n, k = len(codes), int(up.sum())
    _require(0 < k < n, "BOTH_KNOWN_DIRECTIONS:" + TIMEFRAMES[target])
    _require(np.isfinite(offset).all(), "FINITE_OBSERVED_ROW_OFFSETS")
    observed = counts > 0
    design, terms = _interaction_design(target, counts)
    fit_design = design[codes]
    optimized = model._newton(np.zeros(design.shape[1]), (fit_design, offset, np.full(n, 1 / n), up / n, 1.0 / L2),
                              tol=bounds.WORKING_GRADIENT_TOLERANCE, max_iter=bounds.MAX_ITERATIONS)

    # Re-evaluate from the original Boolean outcomes and row-wise offsets,
    # independently of the weighted Newton objective and gradient.
    coef = optimized.x
    residual_by_code = design @ coef
    z = offset + residual_by_code[codes]
    nll = float(np.logaddexp(0.0, np.where(up, -z, z)).mean())
    objective = nll + L2 * 0.5 * float(coef @ coef)
    gradient = (fit_design.T @ (expit(z) - up)) / n + L2 * coef
    norm = float(np.max(np.abs(gradient)))
    _require(np.isfinite(residual_by_code).all() and np.isfinite(coef).all() and np.isfinite([objective, norm]).all()
             and np.all(residual_by_code[~observed] == 0.0), "FINITE_CERTIFIED_FIT_AND_UNSEEN_CODE_ZERO")
    return {"coefficients": coef.tolist(), "residual_by_code": residual_by_code.tolist(), "terms": terms,
            "converged": bool(optimized.success and norm <= bounds.GRADIENT_TOLERANCE),
            "optimizer_success": bool(optimized.success), "termination": str(optimized.message),
            "iterations": int(optimized.nit), "fit_known": n, "fit_UP": k, "fit_DOWN": n - k,
            "observed_fit_codes": int(observed.sum()), "certified_NLL": nll, "certified_objective": objective,
            "normalized_gradient_inf_norm": norm, "newton_merit": optimized.newton_merit}


def fit_interactions(codes, offset, up, known):
    """Fit the one fixed interaction law; future unknown-side rows never enter the projection or objective."""
    _codes(codes)
    shape = (len(codes), len(TIMEFRAMES))
    _require(isinstance(offset, np.ndarray) and offset.shape == shape and offset.dtype == np.float64
             and all(isinstance(a, np.ndarray) and a.shape == shape and a.dtype == np.bool_
                     for a in (up, known)), "FIVE_HEAD_FIT_AXES")
    heads = {}
    for i, tf in enumerate(TIMEFRAMES):
        fit = known[:, i]
        heads[tf] = _fit_head(i, codes[fit], offset[fit, i], up[fit, i])
    return {"solver": solver_contract(), "heads": heads, "converged": all(h["converged"] for h in heads.values())}


def predict_interactions(codes, fitted):
    """Return only the residual logits, to add to the caller's unchanged frozen offsets."""
    _codes(codes)
    _require(fitted["solver"] == solver_contract() and set(fitted["heads"]) == set(TIMEFRAMES), "EXACT_FITTED_RECIPE")
    table = np.column_stack([fitted["heads"][tf]["residual_by_code"] for tf in TIMEFRAMES]).astype(np.float64)
    _require(table.shape == (CODE_COUNT, len(TIMEFRAMES)) and np.isfinite(table).all(), "FINITE_CODE_LOOKUP")
    return table[codes]
