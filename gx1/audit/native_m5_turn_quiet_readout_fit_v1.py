"""Bounded joint residual fitting on frozen native representations."""

from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from gx1.audit import native_m5_five_tf_feature_residual_model_v1 as base
from gx1.audit import native_m5_five_tf_feature_residual_v1 as features
from gx1.audit import native_m5_turn_quiet_readout_loss_v1 as loss
from gx1.audit import native_m5_turn_quiet_reference_v1 as reference_owner


SOURCE = "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py"
SCHEMA = "gx1_native_m5_turn_quiet_readout_fit_v1"
TIMEFRAMES = reference_owner.TIMEFRAMES
HEADS = ("turn_hazard", "quiet")
HEAD_ORDER = tuple((head, tf) for head in HEADS for tf in TIMEFRAMES)
QUIET_INDICES = tuple(reference_owner.HORIZONS.index(h) for h in loss.QUIET_ANCHORS_MINUTES)


def solver_contract():
    return {
        **base.solver_contract(),
        "schema_version": SCHEMA,
        "head_order": [list(pair) for pair in HEAD_ORDER],
        "objective": "Sum of head-wise normalized complementary-log-log first-turn and sparse QUIET NLLs plus L2 ridge.",
        "turn_denominator": "observed at-risk bins",
        "quiet_denominator": "known activity cells at the nine fixed anchors",
        "quiet_anchor_minutes": list(loss.QUIET_ANCHORS_MINUTES),
        "initialization": "zero",
        "numerics": "Archived F32 standardization widened once; F64 optimizer products and an independent blockwise F64 exit certificate.",
        "unsupported_heads": "Zero residual, not converged, excluded from optimization.",
    }


def _need(ok, code):
    if not ok:
        raise ValueError("TURN_QUIET_READOUT_FIT_" + code)


def _axes(x, rows):
    _need(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 2
          and min(x.shape) > 0 and x.flags.c_contiguous, "C_F32_REPRESENTATION")
    _need(isinstance(rows, np.ndarray) and rows.dtype == np.int64 and rows.ndim == 1
          and len(rows) > 0 and 0 <= rows[0] <= rows[-1] < len(x)
          and np.all(rows[1:] > rows[:-1]), "ORDERED_ROWS")


def _laws(labels, reference, n):
    shape = (n, len(TIMEFRAMES), len(reference_owner.HORIZONS))
    issue, source = labels["issue_ns"], labels["source_rows"]
    _need(all(isinstance(axis, np.ndarray) and axis.shape == (n,) and axis.dtype == np.int64
              and axis[0] >= 0 and np.all(axis[1:] > axis[:-1]) for axis in (issue, source)),
          "EXACT_LABEL_AXES")
    axis = reference["fit_axis"]
    _need(axis["common_mature_issue_rows"] == n
          and axis["issue_ns_sha256"] == reference_owner.state_owner.digest(issue)
          and axis["source_rows_sha256"] == reference_owner.state_owner.digest(source)
          and tuple(reference["timeframes"]) == TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == reference_owner.HORIZONS
          and tuple(reference["state_axis"]) == reference_owner.STATE_AXIS, "EXACT_FROZEN_PREFIX")
    known_activity = labels["state_activity_known"]
    activity = labels["state_activity"]
    _need(all(isinstance(a, np.ndarray) and a.dtype == np.bool_ and a.shape == shape
              for a in (known_activity, activity)), "EXACT_ACTIVITY_AXES")
    table_shape = (len(TIMEFRAMES), len(reference_owner.STATE_AXIS), len(reference_owner.HORIZONS))
    tables = {head: np.asarray(reference[head]["by_state"]["logit"], dtype=np.float64) for head in HEADS}
    _need(all(x.shape == table_shape and np.isfinite(x).all() for x in tables.values()), "EXACT_FROZEN_OFFSETS")

    turn_laws, quiet_laws = [], []
    for tf in range(len(TIMEFRAMES)):
        state = reference_owner.own_state(labels, tf)
        before, event, risk = loss.turn_exposures(labels, tf, state, tables["turn_hazard"][tf])
        turn_laws.append((loss.turn_loss_gradient, (before, event), int(risk.sum()), int(np.count_nonzero(event))))
        known = known_activity[:, tf, QUIET_INDICES]
        active = activity[:, tf, QUIET_INDICES]
        _need(not np.any(active & ~known), "ACTIVITY_REQUIRES_KNOWN")
        quiet = known & ~active
        offsets = tables["quiet"][tf][:, QUIET_INDICES][state]
        quiet_laws.append((loss.quiet_loss_gradient, (offsets, known, quiet), int(known.sum()), int(quiet.sum())))
    return turn_laws + quiet_laws


def _terms(eta, laws, take):
    totals = np.empty(len(laws), dtype=np.float64)
    gradient = np.empty_like(eta)
    for i, (evaluate, args, count, _) in enumerate(laws):
        nll, derivative = evaluate(eta[:, i], *(a[take] for a in args))
        totals[i] = nll.sum(dtype=np.float64) / count
        gradient[:, i] = derivative / count
    return totals, gradient


def _certificate(design, coefficients, laws, check_time):
    total = np.zeros(len(laws), dtype=np.float64)
    baseline = np.zeros_like(total)
    gradient = np.zeros_like(coefficients)
    for take in base._blocks(len(design)):
        check_time()
        matrix = design[take]
        eta = matrix @ coefficients
        nll, error = _terms(eta, laws, take)
        direct, _ = _terms(np.zeros_like(eta), laws, take)
        total += nll
        baseline += direct
        gradient += matrix.T @ error
    check_time()
    return total, baseline, gradient + base.L2 * coefficients


def fit_prefix(x, rows, labels, reference):
    """Fit supported residual heads using paired fit-only inputs and offsets."""
    started = monotonic()
    contract = solver_contract()
    _axes(x, rows)
    all_laws = _laws(labels, reference, len(rows))
    supported = [i for i, (_, _, n, pos) in enumerate(all_laws) if 0 < pos < n]
    scaler = features._scaler(x, rows)
    coefficient_shape = (x.shape[1], len(HEAD_ORDER))
    coef = np.zeros(coefficient_shape, dtype=np.float64)
    norms = nll = baseline = None
    certificate_status = "NO_SUPPORTED_HEADS"
    result = OptimizeResult(success=False, status=-2, message="NO_SUPPORTED_HEADS", nit=0, nfev=0)
    working_norm = None
    prepared = optimized = monotonic()

    def check_working_time():
        if monotonic() - started > base.FIT_DEADLINE_SECONDS - base.CERTIFICATE_RESERVE_SECONDS:
            raise base._WorkingDeadline

    def check_certificate_time():
        if monotonic() - started > base.FIT_DEADLINE_SECONDS:
            raise base._CertificateDeadline

    if supported:
        design = np.empty((len(rows), x.shape[1]), dtype=np.float64)
        laws = [all_laws[i] for i in supported]
        shape = (x.shape[1], len(laws))
        accepted = np.zeros(shape, dtype=np.float64).ravel()
        evaluations = iterations = 0

        def objective(vector):
            nonlocal evaluations
            check_working_time()
            evaluations += 1
            candidate = vector.reshape(shape)
            eta = design @ candidate
            nll_values, error = _terms(eta, laws, slice(None))
            gradient = design.T @ error + base.L2 * candidate
            value = nll_values.sum() + 0.5 * base.L2 * np.dot(vector, vector)
            check_working_time()
            return float(value), gradient.ravel()

        def remember_iterate(vector):
            nonlocal accepted, iterations
            accepted = vector.copy()
            iterations += 1

        try:
            for take in base._blocks(len(rows)):
                check_working_time()
                design[take] = features._standardize(x, rows[take], scaler)
            prepared = monotonic()
        except base._WorkingDeadline:
            result = OptimizeResult(success=False, status=-1, message="FIXED_PREPARATION_DEADLINE",
                                    nit=0, nfev=0)
            prepared = optimized = monotonic()
            certificate_status = "PREPARATION_INCOMPLETE"
        else:
            try:
                result = minimize(objective, accepted, jac=True, method=contract["method"],
                                  callback=remember_iterate, options={
                                      "gtol": base.WORKING_GRADIENT_TOLERANCE,
                                      "ftol": contract["relative_objective_tolerance"],
                                      "maxiter": base.MAX_ITERATIONS, "maxls": base.MAX_LINE_SEARCH,
                                  })
            except base._WorkingDeadline:
                result = OptimizeResult(x=accepted, success=False, status=-1, message="FIXED_WORKING_DEADLINE",
                                        nit=iterations, nfev=evaluations)
            optimized = monotonic()
            coefficients = np.ascontiguousarray(result.x.reshape(shape))
            _need(np.isfinite(coefficients).all(), "FINITE_FIT_COEFFICIENTS")
            coef[:, supported] = coefficients
            jac = result.get("jac")
            if jac is not None and np.isfinite(jac).all():
                working_norm = float(np.max(np.abs(jac)))
            try:
                computed, offset_only, gradient = _certificate(design, coefficients, laws, check_certificate_time)
            except base._CertificateDeadline:
                certificate_status = "FIXED_CERTIFICATE_DEADLINE"
            else:
                _need(np.isfinite(gradient).all() and np.isfinite(computed).all() and np.isfinite(offset_only).all(),
                      "FINITE_F64_CERTIFICATE")
                certificate_status = "COMPLETE"
                norms = dict(zip(supported, np.max(np.abs(gradient), axis=0)))
                nll = dict(zip(supported, computed))
                baseline = dict(zip(supported, offset_only))

    heads = {kind: {} for kind in HEADS}
    ridge = 0.5 * base.L2 * np.square(coef).sum(axis=0)
    supported_set = set(supported)
    for i, ((kind, tf), (_, _, count, positive)) in enumerate(zip(HEAD_ORDER, all_laws)):
        is_supported = i in supported_set
        certified = bool(norms is not None and is_supported and norms[i] <= base.GRADIENT_TOLERANCE)
        heads[kind][tf] = {
            "known": count, "positive": positive, "negative": count - positive, "supported": is_supported,
            "status": "SUPPORTED" if is_supported else "UNSUPPORTED_ZERO_RESIDUAL",
            "NLL": float(nll[i]) if nll is not None and is_supported else None,
            "offset_only_NLL": float(baseline[i]) if baseline is not None and is_supported else None,
            "normalized_gradient_inf_norm": float(norms[i]) if norms is not None and is_supported else None,
            "ridge": float(ridge[i]), "gradient_certificate_passed": certified,
            "converged": bool(result.success and certified),
        }
    supported_converged = bool(supported and all(
        heads[kind][tf]["converged"] for kind in HEADS for tf in TIMEFRAMES if heads[kind][tf]["supported"]
    ))
    finished = monotonic()
    return {
        "schema_version": SCHEMA, "coefficients": coef.tolist(),
        "prefix": {"rows": len(rows), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                   "constant_coordinates": int(np.count_nonzero(scaler.var_ == 0))},
        "fit": {
            "solver": contract, "heads": heads, "supported_head_count": len(supported),
            "supported_heads_converged": supported_converged,
            "converged": supported_converged and len(supported) == len(HEAD_ORDER),
            "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
            "termination": str(result.message), "certificate_status": certificate_status,
            "working_gradient_inf_norm": working_norm,
            "iterations": int(result.nit), "objective_evaluations": int(result.nfev),
            "fit_rows": len(rows), "feature_width": x.shape[1],
            "coefficients_sha256": base.coefficient_sha256(coef),
            "certified_objective": None if nll is None else float(sum(nll.values()) + ridge.sum()),
            "seconds": finished - started, "preflight_seconds": prepared - started,
            "optimizer_seconds": optimized - prepared, "certificate_seconds": finished - optimized,
        },
    }


def predict_residual(x, rows, fit):
    """Predict F64 TURN_HAZARD and QUIET residuals, each ordered by native TF."""
    _axes(x, rows)
    mean = np.asarray(fit["prefix"]["mean"], dtype=np.float64)
    scale = np.asarray(fit["prefix"]["scale"], dtype=np.float64)
    coef = np.asarray(fit["coefficients"], dtype=np.float64)
    _need(fit["schema_version"] == SCHEMA and mean.shape == scale.shape == (x.shape[1],)
          and coef.shape == (x.shape[1], len(HEAD_ORDER))
          and np.isfinite(mean).all() and np.all(np.isfinite(scale) & (scale > 0.0))
          and np.isfinite(coef).all()
          and base.coefficient_sha256(coef) == fit["fit"]["coefficients_sha256"], "EXACT_FROZEN_RESIDUAL")
    scaler = SimpleNamespace(mean_=mean, scale_=scale)
    eta = np.empty((len(rows), len(HEAD_ORDER)), dtype=np.float64)
    for take in base._blocks(len(rows)):
        values = features._standardize(x, rows[take], scaler)
        eta[take] = values.astype(np.float64) @ coef
        _need(np.isfinite(eta[take]).all(), "FINITE_FROZEN_RESIDUAL")
    return {head: eta[:, i * len(TIMEFRAMES):(i + 1) * len(TIMEFRAMES)] for i, head in enumerate(HEADS)}
