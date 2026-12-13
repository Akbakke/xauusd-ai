"""Fold-causal five-timeframe residual probabilities with grouped logistic optimization."""

import numpy as np
from scipy.linalg import solve
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit, logit

from gx1.audit import native_m5_five_tf_direction_links_v1 as links
from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as clock
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.contracts.entry_direction_probability_reference_v1 import fixed_direction_probability_config


TIMEFRAMES = links.TIMEFRAMES
STATES = metrics._PERSISTENCE_STATES
SCOPED_CONFIG = fixed_direction_probability_config()
LINE_SEARCH_TRIALS = 50
ARMIJO_FRACTION = 1e-4
BACKTRACK_FACTOR = 0.5
SIDE_METRICS = {"NLL": -1, "Brier": -1, "positive_AP": 1, "negative_AP": 1, "positive_AUC": 1}
JOINT_METRICS = {"NLL": -1, "Brier": -1}
CODE_SHAPE = (len(STATES),) * len(TIMEFRAMES)
TRUTH_TABLE = np.column_stack(np.unravel_index(np.arange(np.prod(CODE_SHAPE)), CODE_SHAPE))


def _require(ok, field):
    if not ok:
        raise ValueError("FIVE_TF_RESIDUAL_" + field)


def _design(target):
    contexts = [j for j in range(len(TIMEFRAMES)) if j != target]
    width = len(STATES) - 1
    stride = len(STATES) * width
    design = np.zeros((len(TRUTH_TABLE), len(contexts) * stride))
    own = TRUTH_TABLE[:, target]
    slices = {}
    for pos, j in enumerate(contexts):
        start = pos * stride
        value = TRUTH_TABLE[:, j]
        observed = value != STATES.index("UNKNOWN")
        design[np.flatnonzero(observed), start + own[observed] * width + value[observed] - 1] = 1.0
        slices[TIMEFRAMES[j]] = slice(start, start + stride)
    return design, slices


def _objective(vector, design, offset, counts, up, c):
    z = offset + design @ vector
    loss = np.dot(counts - up, np.logaddexp(0.0, z)) + np.dot(up, np.logaddexp(0.0, -z))
    loss += np.dot(vector, vector) / (2 * c)
    gradient = design.T @ (counts * expit(z) - up) + vector / c
    return float(loss), gradient


def _hessian(vector, design, offset, counts, c):
    z = offset + design @ vector
    curvature = counts * expit(z) * expit(-z)
    return design.T @ (curvature[:, None] * design) + np.eye(design.shape[1]) / c


def _newton(initial, args, *, tol, max_iter):
    design, offset, counts, _, c = args
    vector = initial
    loss, gradient = _objective(vector, *args)
    path, step_sizes = [loss], []
    evaluations = 1
    status = 1
    while len(step_sizes) < max_iter and np.max(np.abs(gradient)) > tol:
        hessian = _hessian(vector, design, offset, counts, c)
        direction = solve(hessian, -gradient, assume_a="pos")
        slope = float(gradient @ direction)
        _require(np.isfinite(slope) and slope < 0, "NEWTON_SPD_DESCENT")
        step = 1.0
        for _ in range(LINE_SEARCH_TRIALS):
            trial = vector + step * direction
            trial_loss, trial_gradient = _objective(trial, *args)
            evaluations += 1
            if (np.isfinite(trial_loss) and np.isfinite(trial_gradient).all()
                    and trial_loss <= loss + ARMIJO_FRACTION * step * slope
                    and not np.array_equal(trial, vector)):
                vector, loss, gradient = trial, trial_loss, trial_gradient
                path.append(loss)
                step_sizes.append(step)
                break
            step *= BACKTRACK_FACTOR
        else:
            status = 2
            break
    if np.max(np.abs(gradient)) <= tol:
        status = 0
    messages = ("RAW_GRADIENT_WITHIN_TOLERANCE", "NEWTON_ITERATION_LIMIT", "ARMIJO_LINE_SEARCH_LIMIT")
    return OptimizeResult(x=vector, success=status == 0, status=status, message=messages[status],
                          nit=len(step_sizes), newton_merit={"objective_sum_path": path,
                          "accepted_step_sizes": step_sizes, "objective_evaluations": evaluations})


def _residual(design, offset, codes, up, *, optimizer="lbfgs"):
    n_codes = len(TRUTH_TABLE)
    grouped = np.bincount(codes, minlength=n_codes)
    positive = np.bincount(codes[up], minlength=n_codes)
    support = grouped > 0
    rows = int(grouped.sum())
    _require(rows == len(codes) > 0 and 0 < positive.sum() < rows and np.all(positive <= grouped),
             "BOTH_PREFIX_DIRECTIONS")
    initial = np.zeros(design.shape[1])
    c, tol, max_iter = (SCOPED_CONFIG[key] for key in ("C", "tol", "max_iter"))
    args = (design[support], offset[support], grouped[support], positive[support], c)
    if optimizer == "newton":
        optimized = _newton(initial, args, tol=tol, max_iter=max_iter)
    else:
        optimized = minimize(_objective, initial, args=args, method="L-BFGS-B", jac=True,
                             options={"gtol": tol, "maxiter": max_iter, "maxls": LINE_SEARCH_TRIALS,
                                      "ftol": 64 * np.finfo(float).eps})
    objective, gradient = _objective(optimized.x, *args)
    grad_inf = float(np.max(np.abs(gradient)))
    finite = np.isfinite(optimized.x).all() and np.isfinite([objective, grad_inf]).all()
    _require(finite, "FINITE_FIT")
    witness = {
        "converged": bool(optimized.success and (grad_inf <= tol if optimizer == "newton" else grad_inf / rows <= tol)),
        "optimizer_success": bool(optimized.success), "optimizer_status": int(optimized.status),
        "termination": str(optimized.message), "iterations": int(optimized.nit),
        "fit_rows": rows, "active_direction_UP": int(positive.sum()), "cell_count": int(support.sum()),
        "objective_sum": objective, "gradient_inf_norm_sum": grad_inf, "gradient_inf_norm_per_row": grad_inf / rows,
        "gradient_sum_within_gtol": grad_inf <= tol, "gradient_per_row_within_gtol": grad_inf / rows <= tol,
        "coefficients": optimized.x.tolist(),
    }
    if optimizer == "newton":
        witness["newton_merit"] = optimized.newton_merit
    return optimized.x, witness


def _references(fit_truth, fit_states):
    return metrics._prior_and_persistence(fit_truth, fit_states, np.arange(len(STATES)))


def _summarize(activity_logit, side_logit, masks):
    if activity_logit is not None:
        return metrics._summarize((activity_logit, side_logit), masks, slice(None))
    active, quiet, side, up = masks
    n_active, n_quiet = int(active.sum()), int(quiet.sum())
    n = n_active + n_quiet
    # With an all-active prefix the exact activity probability is one. Any later
    # QUIET would give infinite log loss. A D1 side-only report stays JSON-safe.
    return {"activity": {
        "known": n, "positive": n_active, "negative": n_quiet,
        "mean_probability": 1.0 if n else None, "positive_fraction": n_active / n if n else None,
        "NLL": 0.0 if n and not n_quiet else None, "NLL_infinite": bool(n_quiet),
        "Brier": n_quiet / n if n else None, "positive_AUC": None,
    }, "side": metrics._binary(side_logit[side], up[side]), "joint": None}


def _gains(candidate, reference, directions):
    return {key: scale * (candidate[key] - reference[key])
            if candidate[key] is not None and reference[key] is not None else None
            for key, scale in directions.items()}


def _proper_score_weeks(candidate, reference, positive, weeks):
    _, week = np.unique(weeks, return_inverse=True)
    result = {"comparable_UTC_weeks": len(np.unique(week))}
    standardized = np.where(positive, -1, 1)
    differences = {
        "NLL": np.logaddexp(0.0, standardized * reference) - np.logaddexp(0.0, standardized * candidate),
        "Brier": (expit(reference) - positive) ** 2 - (expit(candidate) - positive) ** 2,
    }
    for name, difference in differences.items():
        gain = np.bincount(week, weights=difference)
        result[name] = {"candidate_wins": int((gain > 0).sum()), "ties": int((gain == 0).sum()),
                        "reference_wins": int((gain < 0).sum())}
    return result


def _fold(a, state, codes, fit, score, weeks, target, optimizer):
    labels = {key: a[key][:, target] for key in metrics._LABELS}
    fit_active, fit_quiet, fit_side, fit_up = metrics._masks(labels, fit)
    observation = metrics._masks(labels, score)
    score_side, score_up = observation[2:]
    fit_own = state[fit, target]
    score_own = state[score, target]
    a_known = fit_active | fit_quiet
    _require(fit_active.any(), "PREFIX_ACTIVITY_SUPPORT")
    if fit_quiet.any():
        a_prior, a_persist, a_reference = _references(fit_active[a_known], fit_own[a_known])
        a_candidate, a_const = a_persist[score_own], a_prior[score_own]
    else:
        a_reference = {"prior_probability": 1.0, "rule": "all_known_prefix_activity_active"}
        a_candidate = a_const = None
    s_prior, s_persist, s_reference = _references(fit_up[fit_side], fit_own[fit_side])
    design, parts = _design(target)
    offset = s_persist[TRUTH_TABLE[:, target]]
    coef, witness = _residual(design, offset, codes[fit][fit_side], fit_up[fit_side], optimizer=optimizer)
    score_codes = codes[score]
    candidate = (offset + design @ coef)[score_codes]
    reference = s_persist[score_own]
    frozen_prior = s_prior[score_own]
    arms = {"candidate": _summarize(a_candidate, candidate, observation),
            "persistence": _summarize(a_candidate, reference, observation),
            "prior": _summarize(a_const, frozen_prior, observation)}
    fit_reference = metrics._support((fit_active, fit_quiet, fit_side, fit_up), slice(None))
    _require(arms["candidate"]["activity"] == arms["persistence"]["activity"], "EXACT_ACTIVITY_REFERENCE")
    if a_candidate is not None:
        _require(arms["candidate"]["joint"]["one_vs_rest"]["QUIET"] ==
                 arms["persistence"]["joint"]["one_vs_rest"]["QUIET"], "EXACT_QUIET_MARGINAL")
    comparisons = {}
    for name, vector in (("prior", frozen_prior), ("persistence", reference)):
        arm = arms[name]
        comparisons[name] = {"side": _gains(arms["candidate"]["side"], arm["side"], SIDE_METRICS),
                             "joint": _gains(arms["candidate"]["joint"], arm["joint"], JOINT_METRICS)
                                      if a_candidate is not None else None,
                             "weekly_side_proper_scores": _proper_score_weeks(
                                 candidate[score_side], vector[score_side], score_up[score_side], weeks[score_side])}
    omissions = {}
    for tf, section in parts.items():
        omitted = candidate - (design[:, section] @ coef[section])[score_codes]
        summary = metrics._binary(omitted[score_side], score_up[score_side])
        omissions[tf] = {"side": summary, "full_gain_vs_omitted": _gains(
            arms["candidate"]["side"], summary, SIDE_METRICS)}
    pass_side = witness["converged"] and all(g is not None and g > 0
                                              for v in comparisons.values() for g in v["side"].values())
    pass_joint = None if a_candidate is None else witness["converged"] and all(
        g is not None and g > 0 for v in comparisons.values() for g in v["joint"].values()
    )
    return {"fit_support": fit_reference, "score_support": metrics._support(observation, slice(None)),
            "fit": witness, "fit_activity_reference": a_reference, "fit_side_reference": s_reference,
            "joint_scope": "matched ternary" if a_candidate is not None else "side only, prefix activity exactly one",
            "arms": arms, "gains": comparisons, "omit_context_without_refit": omissions,
            "strict_side_gain_over_both": pass_side, "strict_joint_gain_over_both": pass_joint}


def _optimizer_report(optimizer):
    shared = {"C": SCOPED_CONFIG["C"], "gtol": SCOPED_CONFIG["tol"],
              "max_iter": SCOPED_CONFIG["max_iter"], "maxls": LINE_SEARCH_TRIALS,
              "objective": "sum binomial negative log likelihood + L2 squared norm / (2 C)"}
    if optimizer == "newton":
        return {**shared, "method": "Newton", "linear_solver": "double precision Cholesky",
                "line_search": "Armijo", "armijo_fraction": ARMIJO_FRACTION, "backtrack_factor": BACKTRACK_FACTOR,
                "converged_rule": "raw summed gradient infinity norm at or below gtol"}
    return {**shared, "method": "L-BFGS-B", "ftol": 64 * np.finfo(float).eps,
            "converged_rule": "optimizer success and requested tolerance on gradient infinity norm per fit row"}


def evaluate(a, *, optimizer="lbfgs"):
    """Fit all five side models once per registered fold; never use later targets to train."""
    _require(optimizer in ("lbfgs", "newton"), "EXACT_OPTIMIZER")
    issue = a["issue_ns"]
    _require(issue.ndim == 1 and issue.dtype == np.int64 and len(issue) > 0
             and links._axis(2021)[0] <= issue[0] < issue[-1] < links._axis(clock.YEARS[-1])[1]
             and (issue[1:] > issue[:-1]).all(), "CHRONOLOGICAL_PRE_TEST_ISSUES")
    for key in metrics._LABELS:
        _require(a[key].shape == (len(issue), len(TIMEFRAMES)) and a[key].dtype == np.bool_, "STATE_LAYOUT:" + key)
    for prefix in ("state", "current"):
        _require(not np.any(a[prefix + "_activity"] & ~a[prefix + "_activity_known"])
                 and not np.any(a[prefix + "_up"] & ~a[prefix + "_direction_known"]), "STATE_MASKS:" + prefix)
    state = np.column_stack([metrics._current_state({
        key: a[key][:, i] for key in metrics._LABELS if key.startswith("current_")
    }) for i in range(len(TIMEFRAMES))])
    codes = np.ravel_multi_index(state.T, CODE_SHAPE)
    week = (issue - 4 * clock.DAY_NS) // (7 * clock.DAY_NS)
    folds = {}
    for year in clock.YEARS:
        start, end = links._axis(year)
        fit = np.flatnonzero(issue < start - links.PURGE_NS)
        score = np.flatnonzero((issue >= start) & (issue < end - links.PURGE_NS))
        _require(len(fit) > 0 and len(score) > 0 and issue[fit[-1]] + links.PURGE_NS < issue[score[0]]
                 and issue[score[-1]] + links.PURGE_NS < end, "STRICT_COMMON_1440_MIN_MATURITY")
        folds[str(year)] = {"fit_rows": len(fit), "score_rows": len(score),
                            "fit_end_exclusive_ns": start - links.PURGE_NS,
                            "score_start_ns": start, "score_end_exclusive_ns": end - links.PURGE_NS,
                            "targets": {tf: _fold(a, state, codes, fit, score, week[score], i, optimizer)
                                        for i, tf in enumerate(TIMEFRAMES)}}
    return {"schema_version": "gx1_five_tf_residual_probability_v1", "folds": folds,
            "target_leads_minutes": links.LEADS, "maturity_purge_minutes": links.PURGE_NS // clock.MINUTE_NS,
            "optimizer": _optimizer_report(optimizer),
            "state_axis": list(STATES), "coefficient_block_order": "context TF axis excluding target, own state, non-UNKNOWN context state",
            "side_qualified_all_years": {tf: all(f["targets"][tf]["strict_side_gain_over_both"] for f in folds.values())
                                         for tf in TIMEFRAMES},
            "native_training": False, "test_data_used": False}
