"""Fit one native M15 QUIET residual on the frozen all-lead evaluation support."""

from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from gx1.audit import native_m5_turn_quiet_readout_fit_v1 as original


SCHEMA = "gx1_native_m5_m15_quiet_full_lead_fit_v1"
NATIVE_LEAD_SCHEMA = "gx1_native_m5_m15_quiet_native_lead_fit_v1"
TIMEFRAME = "M15"
M15 = original.TIMEFRAMES.index(TIMEFRAME)
QUIET_COLUMN = original.HEAD_ORDER.index(("quiet", TIMEFRAME))
HORIZONS = original.reference_owner.HORIZONS
NATIVE_LEAD_MINUTES = original.reference_owner.targets.DYNAMIC_TRANSITION_HORIZONS[M15]
ARCHIVE_TOLERANCE = 1e-12


def _need(ok, detail):
    if not ok:
        raise ValueError("M15_QUIET_FULL_LEAD_FIT_" + detail)


def _prepare(latent, rows, labels, cell, check_time):
    original._axes(latent, rows)
    fit, reference = cell["fit"], cell["reference"]
    n, width = len(rows), latent.shape[1]
    issue, source = labels["issue_ns"], labels["source_rows"]
    _need(all(isinstance(a, np.ndarray) and a.dtype == np.int64 and a.shape == (n,)
              and a[0] >= 0 and np.all(a[1:] > a[:-1]) for a in (issue, source)),
          "EXACT_LABEL_AXES")
    axis = reference["fit_axis"]
    last_lead_ns = HORIZONS[-1] * original.reference_owner.MINUTE_NS
    last_maturity = int(issue[-1]) + last_lead_ns
    _need(axis["common_mature_issue_rows"] == cell["fit_rows"] == fit["prefix"]["rows"] == n
          and axis["issue_ns_sha256"] == original.reference_owner.state_owner.digest(issue)
          and axis["source_rows_sha256"] == original.reference_owner.state_owner.digest(source)
          and axis["last_target_maturity_ns"] == last_maturity < axis["fit_cutoff_ns"] == cell["cutoff_ns"]
          and np.all(issue % original.reference_owner.TICK_NS == 0)
          and tuple(reference["timeframes"]) == original.TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == HORIZONS
          and tuple(reference["state_axis"]) == original.reference_owner.STATE_AXIS,
          "EXACT_FROZEN_PREFIX_AND_CLOCK")
    original_coef = np.asarray(fit["coefficients"], dtype=np.float64)
    mean = np.asarray(fit["prefix"]["mean"], dtype=np.float64)
    scale = np.asarray(fit["prefix"]["scale"], dtype=np.float64)
    _need(fit["schema_version"] == original.SCHEMA
          and original_coef.shape == (width, len(original.HEAD_ORDER)) and np.isfinite(original_coef).all()
          and original.base.coefficient_sha256(original_coef) == fit["fit"]["coefficients_sha256"]
          and mean.shape == scale.shape == (width,) and np.isfinite(mean).all()
          and np.all(np.isfinite(scale) & (scale > 0.0)), "EXACT_FROZEN_SCALER_AND_COEFFICIENTS")
    anchor = fit["fit"]["heads"]["quiet"][TIMEFRAME]
    _need(anchor["supported"] is anchor["converged"] is anchor["gradient_certificate_passed"] is True,
          "CONVERGED_ORIGINAL_ANCHOR_HEAD")
    offsets = np.asarray(reference["quiet"]["by_state"]["logit"], dtype=np.float64)
    expected_shape = (len(original.TIMEFRAMES), len(original.reference_owner.STATE_AXIS), len(HORIZONS))
    _need(offsets.shape == expected_shape and np.isfinite(offsets).all(), "EXACT_FROZEN_QUIET_OFFSETS")
    expected_shape = (n, len(original.TIMEFRAMES), len(HORIZONS))
    known, active = (labels[key] for key in ("state_activity_known", "state_activity"))
    _need(all(isinstance(a, np.ndarray) and a.shape == expected_shape and a.dtype == np.bool_
              for a in (known, active)), "EXACT_ACTIVITY_AXES")
    endpoints = labels["endpoint_source_rows"]
    _need(isinstance(endpoints, np.ndarray) and endpoints.shape == (n, len(HORIZONS))
          and endpoints.dtype == np.int64, "EXACT_ENDPOINT_AXES")
    known, active = known[:, M15], active[:, M15]
    state = original.reference_owner.own_state(labels, M15)
    scaler = SimpleNamespace(mean_=mean, scale_=scale)
    design = np.empty((n, width), dtype=np.float64)
    known_by_lead = np.zeros(len(HORIZONS), dtype=np.int64)
    quiet_by_lead = np.zeros_like(known_by_lead)
    for take in original.base._blocks(n):
        check_time()
        kb, ab = known[take], active[take]
        _need(not np.any(ab & ~kb) and not np.any(kb & (endpoints[take] <= source[take, None])),
              "KNOWN_ACTIVITY_REQUIRES_FUTURE_ENDPOINT")
        known_by_lead += np.count_nonzero(kb, axis=0)
        quiet_by_lead += np.count_nonzero(kb & ~ab, axis=0)
        design[take] = original.features._standardize(latent, rows[take], scaler)
    check_time()
    support = {
        "known_by_lead": known_by_lead,
        "quiet_by_lead": quiet_by_lead,
    }
    return design, original_coef[:, QUIET_COLUMN].copy(), anchor, (offsets[M15], state, known, active), support


def _support(known_by_lead, quiet_by_lead):
    known, quiet = int(known_by_lead.sum()), int(quiet_by_lead.sum())
    _need(0 < quiet < known, "BOTH_QUIET_AND_ACTIVE_CLASSES")
    return {"known": known, "positive": quiet, "negative": known - quiet,
            "known_by_lead": known_by_lead.tolist(), "positive_by_lead": quiet_by_lead.tolist()}


def _working_terms(eta, offset, known, active):
    signed = offset + eta[:, None]
    np.negative(signed, out=signed, where=~active)
    _need(np.isfinite(signed).all(), "FINITE_WORKING_QUIET_LOGITS")
    loss = np.logaddexp(0.0, signed).sum(where=known, dtype=np.float64)
    error = expit(signed)
    np.negative(error, out=error, where=~active)
    derivative = np.sum(error, axis=1, where=known, dtype=np.float64)
    return loss, derivative


def _certificate_terms(eta, offsets, known, active, *, anchor):
    if anchor:
        quiet = known & ~active
        row_nll, derivative = original.loss.quiet_loss_gradient(eta, offsets, known, quiet)
        loss = row_nll.sum(dtype=np.float64)
        logits = offsets + eta[:, None]
    else:
        logits = np.zeros_like(offsets)
        np.add(offsets, eta[:, None], out=logits, where=known)
        _need(np.isfinite(logits).all(), "FINITE_CERTIFIED_QUIET_LOGITS")
        signed = np.where(active, logits, -logits)
        loss = np.logaddexp(0.0, signed).sum(where=known, dtype=np.float64)
        derivative = np.sum(np.where(active, 1.0, -1.0) * np.exp(-np.logaddexp(0.0, -signed)),
                            axis=1, where=known, dtype=np.float64)
    probabilities = np.exp(-np.logaddexp(0.0, -logits))
    brier = np.square(probabilities - (known & ~active)).sum(where=known, dtype=np.float64)
    return loss, brier, derivative


def _certify(design, coefficient, law, known_count, check_time, *, anchor=False):
    offsets, state, known, active = law
    nll = brier = 0.0
    gradient = np.zeros_like(coefficient)
    for take in original.base._blocks(len(design)):
        check_time()
        matrix = design[take]
        nll_sum, brier_sum, error = _certificate_terms(
            matrix @ coefficient, offsets[state[take]], known[take], active[take], anchor=anchor,
        )
        nll += nll_sum
        brier += brier_sum
        gradient += matrix.T @ error
    check_time()
    nll, brier = nll / known_count, brier / known_count
    ridge = 0.5 * original.base.L2 * np.dot(coefficient, coefficient)
    gradient = gradient / known_count + original.base.L2 * coefficient
    norm = float(np.max(np.abs(gradient)))
    _need(np.isfinite([nll, brier, norm, ridge]).all(), "FINITE_F64_CERTIFICATE")
    return {"NLL": float(nll), "Brier": float(brier), "ridge": float(ridge),
            "objective": float(nll + ridge), "normalized_gradient_inf_norm": norm}


def _verify_anchor(archived, support, original_coef, reference):
    _need(all(archived[key] == support[key] for key in ("known", "positive", "negative"))
          and abs(original_coef["NLL"] - archived["NLL"]) <= ARCHIVE_TOLERANCE
          and abs(reference["NLL"] - archived["offset_only_NLL"]) <= ARCHIVE_TOLERANCE
          and abs(original_coef["ridge"] - archived["ridge"]) <= ARCHIVE_TOLERANCE
          and abs(original_coef["normalized_gradient_inf_norm"] - archived["normalized_gradient_inf_norm"])
          <= ARCHIVE_TOLERANCE
          and original_coef["normalized_gradient_inf_norm"] <= original.base.GRADIENT_TOLERANCE,
          "REPRODUCED_ORIGINAL_ANCHOR_CERTIFICATE")


def fit(latent, rows, labels, original_cell, *, deadline_seconds=original.base.FIT_DEADLINE_SECONDS,
        native_lead_only=False):
    """Refit M15 QUIET over all known leads or only the canonical native lead."""
    _need(type(native_lead_only) is bool, "EXACT_NATIVE_LEAD_VARIANT")
    _need(type(deadline_seconds) in (int, float) and np.isfinite(deadline_seconds)
          and deadline_seconds > original.base.CERTIFICATE_RESERVE_SECONDS, "DEADLINE")
    started = monotonic()

    def check_time():
        if monotonic() - started > deadline_seconds:
            raise TimeoutError("M15_QUIET_FULL_LEAD_FIT_CERTIFICATE_DEADLINE")

    index = np.asarray(original.QUIET_INDICES, dtype=np.intp)
    design, prior_coefficient, archived_anchor, full_law, support = _prepare(
        latent, rows, labels, original_cell, check_time,
    )
    offsets, states, known, active = full_law
    anchor_law = (offsets[:, index], states, known[:, index], active[:, index])
    objective_columns = slice(None)
    if native_lead_only:
        native = HORIZONS.index(NATIVE_LEAD_MINUTES)
        objective_columns = slice(native, native + 1)
    fit_law = (offsets[:, objective_columns], states, known[:, objective_columns], active[:, objective_columns])
    fit_support = _support(support["known_by_lead"][objective_columns], support["quiet_by_lead"][objective_columns])
    anchor_support = _support(support["known_by_lead"][index], support["quiet_by_lead"][index])
    zero = np.zeros(design.shape[1], dtype=np.float64)
    anchor_original = _certify(design, prior_coefficient, anchor_law, anchor_support["known"], check_time, anchor=True)
    anchor_reference = _certify(design, zero, anchor_law, anchor_support["known"], check_time, anchor=True)
    _verify_anchor(archived_anchor, anchor_support, anchor_original, anchor_reference)
    prepared = monotonic()

    def objective(coefficient):
        nll = 0.0
        gradient = np.zeros_like(coefficient)
        fit_offsets, fit_states, fit_known, fit_active = fit_law
        for take in original.base._blocks(len(design)):
            if monotonic() - started > deadline_seconds - original.base.CERTIFICATE_RESERVE_SECONDS:
                raise TimeoutError("M15_QUIET_FULL_LEAD_FIT_WORKING_DEADLINE")
            matrix = design[take]
            value, error = _working_terms(
                matrix @ coefficient, fit_offsets[fit_states[take]], fit_known[take], fit_active[take],
            )
            nll += value
            gradient += matrix.T @ error
        mass = fit_support["known"]
        ridge = 0.5 * original.base.L2 * np.dot(coefficient, coefficient)
        return float(nll / mass + ridge), gradient / mass + original.base.L2 * coefficient

    solver = original.solver_contract()
    result = minimize(objective, zero, jac=True, method=solver["method"], options={
        "gtol": original.base.WORKING_GRADIENT_TOLERANCE, "ftol": solver["relative_objective_tolerance"],
        "maxiter": original.base.MAX_ITERATIONS, "maxls": original.base.MAX_LINE_SEARCH,
    })
    optimized = monotonic()
    coefficient = np.asarray(result.x, dtype=np.float64)
    _need(coefficient.shape == zero.shape and np.isfinite(coefficient).all(), "FINITE_FIT_COEFFICIENTS")
    scope_name = "native_lead" if native_lead_only else "all_288"
    candidate_name = "native_lead_fit" if native_lead_only else "full_lead_fit"
    reports = {
        "nine_anchors": {
            "support": anchor_support, "original": anchor_original, "offset_only": anchor_reference,
            candidate_name: _certify(design, coefficient, anchor_law, anchor_support["known"], check_time, anchor=True),
        },
        scope_name: {
            "support": fit_support,
            "original": _certify(design, prior_coefficient, fit_law, fit_support["known"], check_time),
            "offset_only": _certify(design, zero, fit_law, fit_support["known"], check_time),
            candidate_name: _certify(design, coefficient, fit_law, fit_support["known"], check_time),
        },
    }
    working_gradient = np.asarray(result.jac, dtype=np.float64)
    _need(working_gradient.shape == coefficient.shape and np.isfinite(working_gradient).all(),
          "FINITE_WORKING_GRADIENT")
    certificate = reports[scope_name][candidate_name]
    gradient_passed = bool(certificate["normalized_gradient_inf_norm"] <= original.base.GRADIENT_TOLERANCE)
    working_agrees = bool(abs(certificate["objective"] - result.fun) <= ARCHIVE_TOLERANCE)
    _need(working_agrees, "INDEPENDENT_F64_OBJECTIVE_MATCH")
    for scope in reports.values():
        scope["gain_vs_original"] = {k: scope["original"][k] - scope[candidate_name][k] for k in ("NLL", "Brier")}
        scope["gain_vs_offset_only"] = {k: scope["offset_only"][k] - scope[candidate_name][k]
                                        for k in ("NLL", "Brier")}
    finished = monotonic()
    return {
        "schema_version": NATIVE_LEAD_SCHEMA if native_lead_only else SCHEMA,
        **({"fitted_lead_minutes": [NATIVE_LEAD_MINUTES]} if native_lead_only else {}),
        "coefficients": coefficient.tolist(),
        "coefficients_sha256": original.base.coefficient_sha256(coefficient),
        "converged": bool(result.success and gradient_passed),
        "diagnostics": reports, "archived_nine_anchor_certificate_reproduced": True,
        "anchor_minutes": list(original.loss.QUIET_ANCHORS_MINUTES), "horizons_minutes": list(HORIZONS),
        "fit": {
            "fit_rows": len(rows), "feature_width": design.shape[1], "deadline_seconds": deadline_seconds,
            "normalized_l2": original.base.L2, "free_intercept": False, "initialization": "zero",
            "gradient_certificate_passed": gradient_passed, "independent_f64_objective_matched": working_agrees,
            "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
            "termination": str(result.message), "iterations": int(result.nit), "objective_evaluations": int(result.nfev),
            "working_gradient_inf_norm": float(np.max(np.abs(working_gradient))),
            "seconds": finished - started, "preparation_seconds": prepared - started,
            "optimizer_seconds": optimized - prepared, "certificate_seconds": finished - optimized,
        },
    }
