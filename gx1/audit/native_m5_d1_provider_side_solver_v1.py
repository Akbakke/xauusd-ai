"""Matched provider-bar-weighted D1 side residual on an immutable representation."""

from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from gx1.audit import native_m5_provider_d1_probability_v1 as provider


feature, weighted, metrics = provider.feature_fit, provider.estimator, provider.metrics
base = weighted.prior
SOURCE = "gx1/audit/native_m5_d1_provider_side_solver_v1.py"
SOURCES = tuple(dict.fromkeys((
    SOURCE,
    "tests/test_native_m5_d1_provider_side_solver_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py",
    *provider.SOURCES,
)))


def need(ok, detail):
    if not ok:
        raise ValueError("D1_PROVIDER_SIDE_SOLVER_" + detail)


def solver_contract():
    original = weighted.solver_contract()
    return {
        **{key: original[key] for key in (
            "method", "normalized_l2", "free_intercept", "working_gradient_tolerance",
            "certified_gradient_tolerance", "max_iterations", "max_line_search",
            "relative_objective_tolerance", "deadline_seconds", "certificate_reserve_seconds",
            "double_precision_certificate_rows_per_chunk", "offset",
        )},
        "schema_version": "gx1_native_m5_provider_d1_single_weighted_side_v1",
        "heads": ["side"],
        "objective": "Bar-weight-normalized Bernoulli side NLL plus L2 squared coefficient norm / 2.",
        "fit_population": "Known active provider sides inside the caller's mature chronological fit prefix.",
        "normalization": "Existing F64 weighted StandardScaler on the same known-side rows and equal-bar masses.",
        "initialization": "zero",
        "numerics": "F32 standardization, F64 working products and independent chunked F64 gradient certificate.",
        "deadline_scope": "Includes fit inputs, weighted scaling, working optimizer and independent certificate.",
    }


def _axes(x, rows):
    need(isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] > 0
         and x.dtype == np.float32 and x.flags.c_contiguous, "C_CONTIGUOUS_F32_FEATURES")
    need(isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.dtype == np.int64
         and len(rows) > 0 and 0 <= rows[0] <= rows[-1] < len(x)
         and np.all(rows[1:] > rows[:-1]), "EXACT_CHRONOLOGICAL_ROWS")


def _objective(vector, x, offset, up, weights):
    loss, error = weighted._terms(offset + x @ vector, up, weights)
    gradient = x.T @ error + base.L2 * vector
    return float(loss + base.L2 * 0.5 * np.dot(vector, vector)), gradient


def _certificate(x, offset, up, weights, coefficients, check_time):
    nll = offset_nll = 0.0
    gradient = np.zeros_like(coefficients)
    for rows in base._blocks(len(x)):
        check_time()
        block = x[rows]
        loss, error = weighted._terms(offset[rows] + block @ coefficients, up[rows], weights[rows])
        baseline, _ = weighted._terms(offset[rows], up[rows], weights[rows])
        nll += loss
        offset_nll += baseline
        gradient += block.T @ error
    check_time()
    return float(nll), float(offset_nll), gradient + base.L2 * coefficients


def fit_side(x, rows, offset, up, provider_rows):
    """Fit one certified residual using the caller's exact known-side prefix."""
    started = monotonic()
    contract = solver_contract()

    def check_working_time():
        if monotonic() - started > contract["deadline_seconds"] - contract["certificate_reserve_seconds"]:
            raise base._WorkingDeadline

    def check_certificate_time():
        if monotonic() - started > contract["deadline_seconds"]:
            raise base._CertificateDeadline

    _axes(x, rows)
    shape = (len(rows),)
    need(isinstance(offset, np.ndarray) and offset.shape == shape and offset.dtype == np.float64
         and np.isfinite(offset).all() and isinstance(up, np.ndarray)
         and up.shape == shape and up.dtype == np.bool_, "EXACT_KNOWN_SIDE_AND_FROZEN_OFFSET")
    need(isinstance(provider_rows, np.ndarray) and provider_rows.shape == shape
         and provider_rows.dtype == np.int64 and np.all(provider_rows > 0), "EXACT_VERIFIED_PROVIDER_BARS")
    positive = int(up.sum())
    need(0 < positive < len(rows), "BOTH_KNOWN_SIDE_LABELS")

    weights = metrics.bar_weights(provider_rows, np.ones(shape, dtype=np.bool_))
    mass = float(weights.sum())
    normalized = weights / mass
    try:
        check_working_time()
        scaler = provider._scale_fit(x, rows, weights)
        check_working_time()
        design = np.empty((len(rows), x.shape[1]), dtype=np.float64)
        for begin in range(0, len(rows), feature.MODEL_CHUNK):
            check_working_time()
            span = slice(begin, begin + feature.MODEL_CHUNK)
            design[span] = feature._standardize(x, rows[span], scaler)
        check_working_time()
    except base._WorkingDeadline as exc:
        raise TimeoutError("D1_PROVIDER_SIDE_SOLVER_WORKING_DEADLINE_DURING_NORMALIZATION") from exc
    prepared = monotonic()

    initial = np.zeros(x.shape[1], dtype=np.float64)
    accepted = initial.copy()
    iterations = evaluations = 0

    def objective(vector):
        nonlocal evaluations
        check_working_time()
        evaluations += 1
        result = _objective(vector, design, offset, up, normalized)
        check_working_time()
        return result

    def remember(vector):
        nonlocal accepted, iterations
        accepted = vector.copy()
        iterations += 1

    try:
        fit = minimize(objective, initial, jac=True, method=contract["method"], callback=remember, options={
            "gtol": contract["working_gradient_tolerance"], "ftol": contract["relative_objective_tolerance"],
            "maxiter": contract["max_iterations"], "maxls": contract["max_line_search"],
        })
    except base._WorkingDeadline:
        fit = OptimizeResult(x=accepted, success=False, status=-1, message="FIXED_WORKING_DEADLINE",
                             nit=iterations, nfev=evaluations)
    optimized = monotonic()
    coefficients = np.ascontiguousarray(fit.x, dtype=np.float64)
    need(coefficients.shape == (x.shape[1],) and np.isfinite(coefficients).all(), "FINITE_COEFFICIENTS")
    jac = fit.get("jac")
    working_norm = float(np.max(np.abs(jac))) if jac is not None and np.isfinite(jac).all() else None
    working_pass = working_norm is not None and working_norm <= contract["working_gradient_tolerance"]

    nll = offset_nll = certified_norm = None
    try:
        nll, offset_nll, gradient = _certificate(design, offset, up, normalized, coefficients, check_certificate_time)
    except base._CertificateDeadline:
        certificate_status = "FIXED_CERTIFICATE_DEADLINE"
    else:
        need(np.isfinite([nll, offset_nll]).all() and np.isfinite(gradient).all(), "FINITE_F64_CERTIFICATE")
        certified_norm = float(np.max(np.abs(gradient)))
        certificate_status = "COMPLETE"
    certified_pass = certified_norm is not None and certified_norm <= contract["certified_gradient_tolerance"]
    ridge = float(base.L2 * 0.5 * np.dot(coefficients, coefficients))
    converged = bool(fit.success and fit.status == 0 and working_pass and certified_pass)
    done = monotonic()
    n_bars = int(len(np.unique(provider_rows)))
    return {
        "coefficients": coefficients.tolist(),
        "prefix": {"rows": len(rows), "known_provider_bars": n_bars, "weight_mass": mass,
                   "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                   "constant_coordinates": int(np.count_nonzero(scaler.var_ == 0))},
        "fit": {
            "solver": contract, "initialization": {"kind": "zero"},
            "coefficient_sha256": base.coefficient_sha256(coefficients),
            "fit_rows": len(rows), "feature_width": x.shape[1],
            "converged": converged, "optimizer_success": bool(fit.success), "optimizer_status": int(fit.status),
            "termination": str(fit.message), "iterations": int(fit.nit), "objective_evaluations": int(fit.nfev),
            "certificate_status": certificate_status, "certified_objective": nll + ridge if nll is not None else None,
            "seconds": done - started, "preflight_seconds": prepared - started,
            "optimizer_seconds": optimized - prepared, "certificate_seconds": done - optimized,
            "heads": {"side": {
                "known_rows": len(rows), "known_provider_bars": n_bars,
                "positive_rows": positive, "negative_rows": len(rows) - positive,
                "weight_mass": mass, "weighted_positive_fraction": float(normalized[up].sum()),
                "NLL": nll, "offset_only_NLL": offset_nll, "ridge": ridge,
                "working_gradient_inf_norm": working_norm, "certified_gradient_inf_norm": certified_norm,
                "gradient_certificate_passed": certified_pass, "converged": converged,
            }},
        },
    }


def predict_side(x, rows, fitted):
    """Apply a converged frozen scaler and return only the F64 side correction."""
    _axes(x, rows)
    prefix, proof = fitted["prefix"], fitted["fit"]
    mean, scale, coef = (np.asarray(a, dtype=np.float64) for a in (
        prefix["mean"], prefix["scale"], fitted["coefficients"]))
    need(proof["solver"] == solver_contract() and proof["converged"] is True
         and proof["certificate_status"] == "COMPLETE" and proof["heads"]["side"]["converged"] is True
         and proof["feature_width"] == x.shape[1] and proof["fit_rows"] == prefix["rows"]
         and mean.shape == scale.shape == coef.shape == (x.shape[1],)
         and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0)
         and np.isfinite(coef).all() and proof["coefficient_sha256"] == base.coefficient_sha256(coef),
         "EXACT_CONVERGED_FROZEN_FIT")
    scaler = SimpleNamespace(mean_=mean, scale_=scale)
    result = np.empty(len(rows), dtype=np.float64)
    for start in range(0, len(rows), feature.MODEL_CHUNK):
        take = slice(start, start + feature.MODEL_CHUNK)
        standardized = feature._standardize(x, rows[take], scaler)
        output = result[take]
        for chunk in base._blocks(len(standardized)):
            output[chunk] = standardized[chunk].astype(np.float64) @ coef
        need(np.isfinite(output).all(), "FINITE_FROZEN_PREDICTION")
    return result
