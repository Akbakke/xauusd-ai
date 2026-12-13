"""Fixed, memory-bounded five-head logistic residual fit on genuine features."""

from hashlib import sha256
from time import monotonic

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit

from gx1.audit.native_m5_five_tf_probability_model_v1 import TIMEFRAMES


L2 = 1.0
GRADIENT_TOLERANCE = 2e-5
WORKING_GRADIENT_TOLERANCE = 5e-6
FIT_DEADLINE_SECONDS = 75
CERTIFICATE_RESERVE_SECONDS = 15
MAX_ITERATIONS = 128
MAX_LINE_SEARCH = 30
BLOCK_ROWS = 2048


def solver_contract():
    return {
        "method": "L-BFGS-B",
        "timeframes": list(TIMEFRAMES),
        "objective": "sum of five independent mean known-side Bernoulli NLLs plus L2 squared coefficient norm / 2",
        "normalized_l2": L2,
        "free_intercept": False,
        "working_gradient_tolerance": WORKING_GRADIENT_TOLERANCE,
        "certified_gradient_tolerance": GRADIENT_TOLERANCE,
        "max_iterations": MAX_ITERATIONS,
        "max_line_search": MAX_LINE_SEARCH,
        "relative_objective_tolerance": 16 * np.finfo(np.float64).eps,
        "deadline_seconds": FIT_DEADLINE_SECONDS,
        "certificate_reserve_seconds": CERTIFICATE_RESERVE_SECONDS,
        "double_precision_certificate_rows_per_chunk": BLOCK_ROWS,
        "numerics": "F32 matrix products for optimizer; independent F64 chunked objective and gradient at exit",
    }


class _WorkingDeadline(RuntimeError):
    pass


class _CertificateDeadline(RuntimeError):
    pass


def _require(condition, detail):
    if not condition:
        raise ValueError("FIVE_TF_FEATURE_RESIDUAL_" + detail)


def _blocks(n):
    for start in range(0, n, BLOCK_ROWS):
        yield slice(start, start + BLOCK_ROWS)


def _inputs(x, offset):
    _require(isinstance(x, np.ndarray) and x.ndim == 2 and min(x.shape) > 0
             and x.dtype == np.float32 and x.flags.c_contiguous, "C_CONTIGUOUS_F32_FEATURES")
    _require(isinstance(offset, np.ndarray) and offset.ndim == 2
             and offset.shape == (len(x), len(TIMEFRAMES))
             and offset.dtype in (np.float32, np.float64), "FIVE_HEAD_OFFSET_AXIS")


def _check_features(x, check_time):
    for take in _blocks(len(x)):
        check_time()
        _require(np.isfinite(x[take]).all(), "FINITE_FEATURE_VALUES")


def _terms(logits, up, known):
    # Exact zero even when unknown rows carry an arbitrary Boolean label.
    z = np.where(known, logits, 0.0)
    loss = np.logaddexp(0.0, np.where(up, -z, z))
    loss[~known] = 0.0
    derivative = expit(z) - up
    derivative[~known] = 0.0
    return loss.sum(axis=0, dtype=np.float64), derivative


def _float32_objective(vector, x, offset, up, known, counts):
    coef = vector.reshape(x.shape[1], len(TIMEFRAMES))
    fast_coef = coef.astype(np.float32)
    logits = offset + x @ fast_coef
    loss, error = _terms(logits, up, known)
    gradient = (x.T @ (error / counts).astype(np.float32)).astype(np.float64) + L2 * coef
    objective = (loss / counts).sum() + L2 * 0.5 * np.dot(vector, vector)
    return float(objective), gradient.ravel()


def _certificate(x, offset, up, known, counts, coef, check_time):
    loss = np.zeros(len(TIMEFRAMES), dtype=np.float64)
    baseline_loss = np.zeros_like(loss)
    gradient = np.zeros_like(coef)
    for take in _blocks(len(x)):
        check_time()
        block = x[take].astype(np.float64)
        base = offset[take]
        row_loss, error = _terms(base + block @ coef, up[take], known[take])
        zero_loss, _ = _terms(base, up[take], known[take])
        loss += row_loss
        baseline_loss += zero_loss
        gradient += block.T @ error
    check_time()
    return loss / counts, baseline_loss / counts, gradient / counts + L2 * coef


def coefficient_sha256(coefficients):
    """Hash the feature-by-clock coefficient matrix in little-endian F64 C order."""
    canonical = np.ascontiguousarray(coefficients, dtype="<f8")
    return sha256(memoryview(canonical).cast("B")).hexdigest()


def fit_residual(x, offset, y, known, *, initial_coefficients=None):
    """Fit from zero or a copied F64 start; exclude unknown side from objective and gradient."""
    contract = solver_contract()
    t0 = monotonic()

    def check_certificate_time():
        if monotonic() - t0 > FIT_DEADLINE_SECONDS:
            raise _CertificateDeadline

    def check_working_time():
        if monotonic() - t0 > FIT_DEADLINE_SECONDS - CERTIFICATE_RESERVE_SECONDS:
            raise _WorkingDeadline

    _inputs(x, offset)
    warm_start = initial_coefficients is not None
    coefficient_shape = (x.shape[1], len(TIMEFRAMES))
    initialization = {}
    if warm_start:
        _require(isinstance(initial_coefficients, np.ndarray) and initial_coefficients.dtype == np.float64
                 and initial_coefficients.shape == coefficient_shape
                 and np.isfinite(initial_coefficients).all(), "FINITE_F64_INITIAL_COEFFICIENTS")
        initial = initial_coefficients.copy(order="C").ravel()
        initialization = {"initialization": {"kind": "warm_saved_coefficients",
                                             "coefficients_sha256": coefficient_sha256(initial),
                                             "wire_format": "little-endian float64, C-order feature by clock"}}
    else:
        initial = np.zeros(x.shape[1] * len(TIMEFRAMES), dtype=np.float64)
    _check_features(x, check_certificate_time)
    _require(all(isinstance(a, np.ndarray) and a.shape == offset.shape and a.dtype == np.bool_
                 for a in (y, known)), "FIVE_HEAD_BOOLEAN_SIDE_AND_KNOWN_AXES")
    _require(np.isfinite(offset[known]).all(), "FINITE_KNOWN_OFFSET")
    safe_offset = np.where(known, offset, 0.0).astype(np.float64, copy=False)
    counts = known.sum(axis=0)
    positive = np.count_nonzero(known & y, axis=0)
    _require(np.all((positive > 0) & (positive < counts)), "BOTH_KNOWN_SIDES_PER_HEAD")

    accepted = initial.copy() if warm_start else initial
    iterations = evaluations = 0

    def objective(vector):
        nonlocal evaluations
        check_working_time()
        evaluations += 1
        loss, gradient = _float32_objective(vector, x, safe_offset, y, known, counts)
        check_working_time()
        return loss, gradient

    def remember_iterate(vector):
        nonlocal accepted, iterations
        accepted = vector.copy()
        iterations += 1

    prepared = monotonic()
    try:
        result = minimize(objective, initial, jac=True, method="L-BFGS-B", callback=remember_iterate, options={
            "gtol": WORKING_GRADIENT_TOLERANCE,
            "ftol": contract["relative_objective_tolerance"],
            "maxiter": MAX_ITERATIONS,
            "maxls": MAX_LINE_SEARCH,
        })
    except _WorkingDeadline:
        result = OptimizeResult(x=accepted, success=False, status=-1, message="FIXED_WORKING_DEADLINE",
                                nit=iterations, nfev=evaluations)
    optimized = monotonic()
    coef = np.ascontiguousarray(result.x.reshape(x.shape[1], len(TIMEFRAMES)))
    _require(np.isfinite(coef).all(), "FINITE_FIT_COEFFICIENTS")
    try:
        nll, baseline, gradient = _certificate(x, safe_offset, y, known, counts, coef, check_certificate_time)
    except _CertificateDeadline:
        certificate_status = "FIXED_CERTIFICATE_DEADLINE"
        loss_values = None
    else:
        _require(np.isfinite(gradient).all() and np.isfinite(nll).all(), "FINITE_CERTIFIED_FIT")
        certificate_status = "COMPLETE"
        loss_values = nll
    ridge = L2 * 0.5 * np.square(coef).sum(axis=0)
    heads = {}
    for i, tf in enumerate(TIMEFRAMES):
        head = {"known": int(counts[i]), "UP": int(positive[i]), "DOWN": int(counts[i] - positive[i]),
                "ridge": float(ridge[i]), "converged": False}
        if loss_values is not None:
            norm = float(np.max(np.abs(gradient[:, i])))
            head.update(NLL=float(nll[i]), offset_only_NLL=float(baseline[i]), normalized_gradient_inf_norm=norm,
                        gradient_certificate_passed=norm <= GRADIENT_TOLERANCE, converged=norm <= GRADIENT_TOLERANCE)
        heads[tf] = head
    done = monotonic()
    return coef, {
        **initialization,
        "converged": bool(result.success and all(h["converged"] for h in heads.values())),
        "solver": contract, "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
        "termination": str(result.message), "certificate_status": certificate_status,
        "iterations": int(result.nit), "objective_evaluations": int(result.nfev),
        "fit_rows": len(x), "feature_width": x.shape[1], "heads": heads,
        "certified_objective": None if loss_values is None else float((loss_values + ridge).sum()),
        "seconds": done - t0, "preflight_seconds": prepared - t0,
        "optimizer_seconds": optimized - prepared, "certificate_seconds": done - optimized,
    }

def predict_residual(x, offset, coefficients):
    """Return the certified feature law plus the frozen offset, with bounded F64 scratch."""
    _inputs(x, offset)
    _require(isinstance(coefficients, np.ndarray) and coefficients.dtype == np.float64
             and coefficients.shape == (x.shape[1], len(TIMEFRAMES))
             and np.isfinite(coefficients).all() and np.isfinite(offset).all(), "FINITE_PREDICTION_INPUT")
    logits = np.empty_like(offset, dtype=np.float64)
    for take in _blocks(len(x)):
        logits[take] = offset[take] + x[take].astype(np.float64) @ coefficients
        _require(np.isfinite(logits[take]).all(), "FINITE_PREDICTION_OUTPUT")
    return logits
