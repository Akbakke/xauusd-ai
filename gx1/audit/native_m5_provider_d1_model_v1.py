"""Fixed, bar-weighted D1 activity and conditional-side logistic residuals."""

from time import monotonic

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit

from gx1.audit import native_m5_five_tf_feature_residual_model_v1 as prior


HEADS = ("activity", "side")


def solver_contract():
    source = prior.solver_contract()
    return {
        **{key: source[key] for key in (
            "method", "normalized_l2", "free_intercept", "working_gradient_tolerance",
            "certified_gradient_tolerance", "max_iterations", "max_line_search",
            "relative_objective_tolerance", "deadline_seconds", "certificate_reserve_seconds",
            "double_precision_certificate_rows_per_chunk", "numerics",
        )},
        "schema_version": "gx1_native_m5_provider_d1_weighted_residual_v1",
        "heads": list(HEADS),
        "objective": "sum of two independently weight-normalized Bernoulli NLLs with L2 squared coefficient norm / 2",
        "offset": "exact fold-frozen per-issue persistence logits",
        "weight_normalization": "finite nonnegative bar weights divided by the observed mass of each head",
        "activity": "P(ACTIVE) on known activity",
        "side": "P(UP | ACTIVE) on known active direction",
        "zero_weight": "label and offset excluded exactly from loss and derivative",
        "coefficient_layout": "float64 C-order feature by activity/side",
        "convergence": "optimizer success, working gradient infinity norm within tolerance, independent F64 gradient per head within tolerance",
    }


def _require(condition, detail):
    if not condition:
        raise ValueError("PROVIDER_D1_RESIDUAL_" + detail)


def _input_axes(x, offset):
    _require(isinstance(x, np.ndarray) and x.ndim == 2 and min(x.shape) > 0
             and x.dtype == np.float32 and x.flags.c_contiguous, "C_CONTIGUOUS_F32_FEATURES")
    _require(isinstance(offset, np.ndarray) and offset.shape == (len(x), len(HEADS))
             and offset.dtype == np.float64, "F64_ACTIVITY_SIDE_OFFSETS")


def _terms(logit, labels, weights):
    active = weights > 0
    z = np.where(active, logit, 0.0)
    loss = weights * np.logaddexp(0.0, np.where(labels, -z, z))
    gradient = weights * (expit(z) - labels)
    return loss.sum(axis=0, dtype=np.float64), gradient


def _objective(vector, x, offset, labels, weights):
    coefficients = vector.reshape(x.shape[1], len(HEADS))
    loss, error = _terms(offset + x @ coefficients.astype(np.float32), labels, weights)
    gradient = (x.T @ error.astype(np.float32)).astype(np.float64) + prior.L2 * coefficients
    penalty = prior.L2 * 0.5 * np.dot(vector, vector)
    return float(loss.sum() + penalty), gradient.ravel()


def _certificate(x, offset, labels, weights, coefficients, check_time):
    nll = np.zeros(len(HEADS), dtype=np.float64)
    offset_nll = np.zeros_like(nll)
    gradient = np.zeros_like(coefficients)
    for rows in prior._blocks(len(x)):
        check_time()
        block = x[rows].astype(np.float64)
        loss, error = _terms(offset[rows] + block @ coefficients, labels[rows], weights[rows])
        baseline, _ = _terms(offset[rows], labels[rows], weights[rows])
        nll += loss
        offset_nll += baseline
        gradient += block.T @ error
    check_time()
    return nll, offset_nll, gradient + prior.L2 * coefficients


def fit_provider(x, offset, labels, weights, *, initial_coefficients=None):
    """Fit two independent weighted heads without exposing unknown observations to optimization."""
    contract = solver_contract()
    started = monotonic()

    def check_working_time():
        if monotonic() - started > contract["deadline_seconds"] - contract["certificate_reserve_seconds"]:
            raise prior._WorkingDeadline

    def check_certificate_time():
        if monotonic() - started > contract["deadline_seconds"]:
            raise prior._CertificateDeadline

    _input_axes(x, offset)
    _require(isinstance(labels, np.ndarray) and labels.shape == offset.shape and labels.dtype == np.bool_
             and isinstance(weights, np.ndarray) and weights.shape == offset.shape and weights.dtype == np.float64
             and np.isfinite(weights).all() and np.all(weights >= 0), "BOOLEAN_LABELS_AND_FINITE_NONNEGATIVE_F64_WEIGHTS")
    known = weights > 0
    _require(np.all(~known[:, 1] | (known[:, 0] & labels[:, 0])), "SIDE_REQUIRES_KNOWN_ACTIVE")
    _require(np.isfinite(offset[known]).all(), "FINITE_KNOWN_OFFSETS")
    positive = np.count_nonzero(known & labels, axis=0)
    negative = np.count_nonzero(known & ~labels, axis=0)
    _require(np.all((positive > 0) & (negative > 0)), "BOTH_KNOWN_LABELS_PER_HEAD")
    mass = weights.sum(axis=0, dtype=np.float64)
    _require(np.isfinite(mass).all() and np.all(mass > 0), "FINITE_POSITIVE_WEIGHT_MASS")
    normalized = weights / mass
    _require(np.array_equal(normalized > 0, known), "NORMALIZATION_PRESERVES_EVERY_KNOWN_WEIGHT")
    safe_offset = np.where(known, offset, 0.0)
    prior._check_features(x, check_certificate_time)

    shape = (x.shape[1], len(HEADS))
    if initial_coefficients is None:
        initial = np.zeros(np.prod(shape), dtype=np.float64)
        initialization = {"kind": "zero"}
    else:
        _require(isinstance(initial_coefficients, np.ndarray) and initial_coefficients.dtype == np.float64
                 and initial_coefficients.shape == shape and np.isfinite(initial_coefficients).all(),
                 "FINITE_F64_INITIAL_COEFFICIENTS")
        initial = initial_coefficients.copy(order="C").ravel()
        initialization = {"kind": "warm_saved_coefficients", "coefficients_sha256": prior.coefficient_sha256(initial)}

    accepted = initial.copy()
    iterations = evaluations = 0

    def objective(vector):
        nonlocal evaluations
        check_working_time()
        evaluations += 1
        value = _objective(vector, x, safe_offset, labels, normalized)
        check_working_time()
        return value

    def remember(vector):
        nonlocal accepted, iterations
        accepted = vector.copy()
        iterations += 1

    prepared = monotonic()
    try:
        result = minimize(objective, initial, jac=True, method=contract["method"], callback=remember, options={
            "gtol": contract["working_gradient_tolerance"], "ftol": contract["relative_objective_tolerance"],
            "maxiter": contract["max_iterations"], "maxls": contract["max_line_search"],
        })
    except prior._WorkingDeadline:
        result = OptimizeResult(x=accepted, success=False, status=-1, message="FIXED_WORKING_DEADLINE",
                                nit=iterations, nfev=evaluations)
    optimized = monotonic()
    coefficients = np.ascontiguousarray(result.x.reshape(shape))
    _require(np.isfinite(coefficients).all(), "FINITE_COEFFICIENTS")
    if result.get("jac") is None or not np.isfinite(result.jac).all():
        working_norm = None
    else:
        working_norm = np.max(np.abs(result.jac.reshape(shape)), axis=0)
    try:
        nll, offset_nll, gradient = _certificate(x, safe_offset, labels, normalized, coefficients, check_certificate_time)
    except prior._CertificateDeadline:
        certified_norm = None
        certificate_status = "FIXED_CERTIFICATE_DEADLINE"
    else:
        _require(np.isfinite(nll).all() and np.isfinite(offset_nll).all() and np.isfinite(gradient).all(),
                 "FINITE_F64_CERTIFICATE")
        certified_norm = np.max(np.abs(gradient), axis=0)
        certificate_status = "COMPLETE"
    ridge = prior.L2 * 0.5 * np.square(coefficients).sum(axis=0)
    heads = {}
    for i, name in enumerate(HEADS):
        working = None if working_norm is None else float(working_norm[i])
        certified = None if certified_norm is None else float(certified_norm[i])
        working_pass = working is not None and working <= contract["working_gradient_tolerance"]
        certified_pass = certified is not None and certified <= contract["certified_gradient_tolerance"]
        heads[name] = {
            "known_rows": int(positive[i] + negative[i]), "positive_rows": int(positive[i]),
            "negative_rows": int(negative[i]), "weight_mass": float(mass[i]),
            "weighted_positive_fraction": float(normalized[known[:, i] & labels[:, i], i].sum()),
            "ridge": float(ridge[i]), "working_gradient_inf_norm": working,
            "certified_gradient_inf_norm": certified, "gradient_certificate_passed": certified_pass,
            "converged": bool(result.success and working_pass and certified_pass),
        }
        if certified is not None:
            heads[name].update(NLL=float(nll[i]), offset_only_NLL=float(offset_nll[i]))
    complete = monotonic()
    return coefficients, {
        "solver": contract, "initialization": initialization, "heads": heads,
        "converged": all(head["converged"] for head in heads.values()),
        "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
        "termination": str(result.message), "iterations": int(result.nit), "objective_evaluations": int(result.nfev),
        "certificate_status": certificate_status, "certified_objective": None if certified_norm is None else float((nll + ridge).sum()),
        "fit_rows": len(x), "feature_width": x.shape[1], "seconds": complete - started,
        "preflight_seconds": prepared - started, "optimizer_seconds": optimized - prepared,
        "certificate_seconds": complete - optimized,
    }


def predict_provider(x, offset, coefficients):
    """Return the two frozen-offset-plus-residual F64 logits with bounded scratch."""
    _input_axes(x, offset)
    _require(isinstance(coefficients, np.ndarray) and coefficients.dtype == np.float64
             and coefficients.shape == (x.shape[1], len(HEADS))
             and np.isfinite(coefficients).all() and np.isfinite(offset).all(), "FINITE_PREDICTION_INPUT")
    logits = np.empty_like(offset)
    for rows in prior._blocks(len(x)):
        logits[rows] = offset[rows] + x[rows].astype(np.float64) @ coefficients
        _require(np.isfinite(logits[rows]).all(), "FINITE_PREDICTION_OUTPUT")
    return logits
