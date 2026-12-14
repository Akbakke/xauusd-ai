"""Fit one positive M15 QUIET slope per offset-calibrated frozen arm."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_offset_fit_v1 as level


SOURCE = "gx1/audit/native_m5_m15_quiet_slope_fit_v1.py"
SCHEMA = "gx1_native_m5_m15_quiet_slope_fit_v1"
ARMS = level.ARMS
HORIZONS = level.HORIZONS
SCORE_KEYS = level.SCORE_KEYS
L2 = 1.0
CELL_CHUNK = 262_144


def _need(ok, tag):
    if not ok:
        raise ValueError("M15_QUIET_SLOPE_FIT_" + tag)


def _frozen_offsets(previous, issue):
    _need(previous["schema_version"] == level.SCHEMA and previous["timeframe"] == level.TIMEFRAME
          and tuple(previous["horizons_minutes"]) == HORIZONS and previous["rows"] == len(issue)
          and previous["first_issue_ns"] == issue[0] and previous["last_issue_ns"] == issue[-1]
          and previous["fit_lower_ns"] == level.FIT_START_NS
          and previous["fit_upper_exclusive_ns"] == level.FIT_END_EXCLUSIVE_NS
          and previous["l2_lambda_on_sum_nll"] == level.L2, "EXACT_FROZEN_OFFSET_FIT_AXIS")
    _need(set(previous["offsets"]) == set(ARMS)
          and set(previous["support"]) == {"known", "positive", "negative"}, "EXACT_FROZEN_OFFSET_ARMS_AND_SUPPORT")
    support = {key: np.asarray(values) for key, values in previous["support"].items()}
    width = len(HORIZONS)
    n, yes, no = (support[key] for key in ("known", "positive", "negative"))
    _need(all(v.dtype == np.int64 and v.shape == (width,) and np.all((v >= 0) & (v <= len(issue)))
              for v in (n, yes, no))
          and np.array_equal(n, yes + no) and n.sum() > 0, "EXACT_FROZEN_OFFSET_COUNTS")
    offsets = {arm: np.asarray(values, dtype=np.float64) for arm, values in previous["offsets"].items()}
    unsupported = (yes == 0) | (no == 0)
    _need(all(v.shape == (width,) and np.isfinite(v).all() and np.all(v[unsupported] == 0.0)
              for v in offsets.values()), "EXACT_FROZEN_OFFSET_VECTORS")
    anchors = np.log(yes.astype(np.float64) + 1.0) - np.log(no.astype(np.float64) + 1.0)
    return support, offsets, anchors


def _design(labels, states, table, eta, offsets, support, anchors):
    """Pack known cells for one arm in lead order using the same offset-fit masks."""
    endpoints = labels["endpoint_source_rows"]
    known = labels["state_activity_known"][:, level.TF_INDEX]
    active = labels["state_activity"][:, level.TF_INDEX]
    ends = np.r_[0, np.cumsum(support["known"], dtype=np.int64)]
    signed_x = np.empty(int(ends[-1]), dtype=np.float64)
    signed_anchor = np.empty_like(signed_x)
    for j, (b, anchor) in enumerate(zip(offsets, anchors)):
        take, activity = known[:, j], active[:, j]
        _need(not np.any(activity & ~take) and not np.any(take & (endpoints[:, j] < 0)), "EXACT_ACTIVITY_MASK")
        y = ~activity[take]
        _need(len(y) == support["known"][j] and y.sum() == support["positive"][j],
              "FROZEN_SUPPORT_REPLAY:" + str(HORIZONS[j]))
        start, end = ends[j:j + 2]
        z = table[states[take], j]
        if eta is not None:
            z += eta[take]
        direction = np.where(y, -1.0, 1.0)
        signed_x[start:end] = direction * ((z + b) - anchor)
        signed_anchor[start:end] = direction * anchor
    _need(np.isfinite(signed_x).all(), "FINITE_CENTERED_KNOWN_LOGITS")
    return signed_x, signed_anchor


def _fit_slope(d, c):
    """Minimize sum softplus(c+s*d)+0.5*(s-1)^2 and certify an interior root."""
    chunks = tuple(slice(start, min(start + CELL_CHUNK, len(d))) for start in range(0, len(d), CELL_CHUNK))
    with np.errstate(over="ignore"):
        mass = sum(float(np.abs(d[part]).sum(dtype=np.float64)) for part in chunks)
        curvature = L2 + 0.25 * sum(float(np.square(d[part]).sum(dtype=np.float64)) for part in chunks)
    _need(np.isfinite([mass, curvature]).all(), "FINITE_DESIGN_WITNESS")

    def gradient(slope):
        return L2 * (slope - 1.0) + sum(
            float(np.sum(d[part] * expit(c[part] + slope * d[part]), dtype=np.float64)) for part in chunks
        )

    def certify(slope):
        derivative, nll = L2 * (slope - 1.0), 0.0
        for part in chunks:
            signed = c[part] + slope * d[part]
            probability = np.exp(-np.logaddexp(0.0, -signed))
            derivative += float(np.sum(d[part] * probability, dtype=np.float64))
            nll += float(np.logaddexp(0.0, signed).sum(dtype=np.float64))
        return derivative, nll

    epsilon = np.finfo(np.float64).eps
    roundoff = 64.0 * epsilon * (1.0 + mass)
    origin, _ = certify(0.0)
    _need(origin < -roundoff and gradient(0.0) < 0.0, "NO_CERTIFIED_POSITIVE_INTERIOR_OPTIMUM")
    identity_gradient = gradient(1.0)
    if identity_gradient == 0.0:
        slope, converged, iterations = 1.0, True, 0
    else:
        # L2 makes the derivative grow by at least L2 per unit slope.
        lower, upper = (0.0, 1.0) if identity_gradient > 0 else (1.0, 2.0 - identity_gradient / L2)
        slope, result = brentq(gradient, lower, upper, xtol=level.ROOT_XTOL, rtol=level.ROOT_RTOL,
                               maxiter=level.MAX_ITER, full_output=True, disp=False)
        converged, iterations = bool(result.converged), int(result.iterations)
    derivative, calibrated_nll = certify(slope)
    _, base_nll = certify(1.0)
    penalty = 0.5 * L2 * (slope - 1.0) ** 2
    tolerance = (curvature * (level.ROOT_XTOL + level.ROOT_RTOL * abs(slope))
                 + roundoff + 64.0 * epsilon * abs(slope - 1.0))
    _need(converged and slope > 0.0 and np.isfinite([derivative, calibrated_nll, base_nll, penalty]).all()
          and abs(derivative) <= tolerance
          and calibrated_nll + penalty <= base_nll + 64.0 * epsilon * (1.0 + base_nll),
          "INDEPENDENT_F64_SLOPE_CERTIFICATE")
    return float(slope), {"status": "CERTIFIED_POSITIVE_INTERIOR", "converged": True, "known_cells": len(d),
                          "iterations": iterations, "gradient_at_zero": float(origin),
                          "gradient_abs_sum": float(abs(derivative)), "gradient_tolerance": float(tolerance),
                          "offset_only_NLL_sum": float(base_nll), "calibrated_NLL_sum": float(calibrated_nll),
                          "penalty": float(penalty)}


def fit(labels, reference, eta, frozen_offset_fit):
    """Preserve the two offset vectors and fit only their common positive slopes."""
    issue, states, table = level._inputs(labels, reference, eta)
    support, offsets, anchors = _frozen_offsets(frozen_offset_fit, issue)
    slopes, witnesses = {}, {}
    for arm, tilt in (("native", eta), ("own_state", None)):
        slopes[arm], witnesses[arm] = _fit_slope(*_design(labels, states, table, tilt, offsets[arm], support, anchors))
    return {"schema_version": SCHEMA, "timeframe": level.TIMEFRAME, "horizons_minutes": list(HORIZONS),
            "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "fit_lower_ns": level.FIT_START_NS, "fit_upper_exclusive_ns": level.FIT_END_EXCLUSIVE_NS,
            "issue_ns_sha256": level.score.prior.state_owner.digest(issue),
            "source_rows_sha256": level.score.prior.state_owner.digest(labels["source_rows"]),
            "l2_lambda_on_sum_nll": L2, "offsets": {arm: z.tolist() for arm, z in offsets.items()},
            "support": {key: values.tolist() for key, values in support.items()},
            "anchors": anchors.tolist(), "slopes": slopes, "fit": witnesses}
