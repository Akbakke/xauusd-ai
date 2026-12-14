"""Fit convex blends of the two frozen calibrated M15 QUIET logits."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_offset_score_v1 as score
from gx1.audit import native_m5_m15_quiet_slope_fit_v1 as slope


SOURCE = "gx1/audit/native_m5_m15_quiet_blend_fit_v1.py"
SCHEMA = "gx1_native_m5_m15_quiet_blend_fit_v1"
BAND_ENDS = (5, 15, 60, 240, 1440)
HORIZONS = slope.HORIZONS
SCORE_KEYS = slope.SCORE_KEYS
LEVEL = slope.level
L2 = 1.0


def _need(ok, field):
    if not ok:
        raise ValueError("M15_QUIET_BLEND_FIT_" + field)


def _parent(frozen, issue, source):
    digest = LEVEL.score.prior.state_owner.digest
    axis = {"issue_ns_sha256": digest(issue), "source_rows_sha256": digest(source)}
    _need(frozen["schema_version"] == slope.SCHEMA and frozen["timeframe"] == LEVEL.TIMEFRAME
          and tuple(frozen["horizons_minutes"]) == HORIZONS and frozen["rows"] == len(issue)
          and frozen["first_issue_ns"] == issue[0] and frozen["last_issue_ns"] == issue[-1]
          and frozen["fit_lower_ns"] == LEVEL.FIT_START_NS
          and frozen["fit_upper_exclusive_ns"] == LEVEL.FIT_END_EXCLUSIVE_NS
          and frozen["l2_lambda_on_sum_nll"] == slope.L2
          and all(frozen[k] == v for k, v in axis.items()), "EXACT_FROZEN_SLOPE_AXIS")
    _need(set(frozen["offsets"]) == set(slope.ARMS)
          and set(frozen["support"]) == {"known", "positive", "negative"}, "EXACT_PARENT_OFFSETS_AND_SUPPORT")
    support = {key: np.asarray(values) for key, values in frozen["support"].items()}
    n, yes, no = (support[key] for key in ("known", "positive", "negative"))
    _need(all(v.dtype == np.int64 and v.shape == (len(HORIZONS),) and np.all((v >= 0) & (v <= len(issue)))
              for v in (n, yes, no)) and np.array_equal(n, yes + no), "EXACT_PARENT_SUPPORT_COUNTS")
    offsets = {arm: np.asarray(values) for arm, values in frozen["offsets"].items()}
    unsupported = (yes == 0) | (no == 0)
    _need(all(v.dtype == np.float64 and v.shape == (len(HORIZONS),)
              and np.isfinite(v).all() and np.all(v[unsupported] == 0.0) for v in offsets.values()),
          "EXACT_FROZEN_PARENT_OFFSETS")
    anchors, slopes = score._slope_geometry(frozen, offsets)
    _need(all(frozen["fit"][arm]["status"] == "CERTIFIED_POSITIVE_INTERIOR"
              and frozen["fit"][arm]["converged"] is True and frozen["fit"][arm]["known_cells"] == int(n.sum())
              for arm in slopes), "EXACT_CERTIFIED_PARENTS")
    return support, offsets, anchors, slopes, axis


def _design(labels, states, table, eta, offsets, anchors, slopes, support):
    """Pack signed parent logits once in lead order, including only known activity."""
    known = labels["state_activity_known"][:, LEVEL.TF_INDEX]
    active = labels["state_activity"][:, LEVEL.TF_INDEX]
    source = labels["endpoint_source_rows"]
    ends = np.r_[0, np.cumsum(support["known"], dtype=np.int64)]
    own = np.empty(int(ends[-1]), dtype=np.float64)
    native = np.empty_like(own)
    for j, anchor in enumerate(anchors):
        keep, activity = known[:, j], active[:, j]
        _need(not np.any(activity & ~keep) and not np.any(keep & (source[:, j] < 0)), "EXACT_ACTIVITY_MASK")
        y = ~activity[keep]
        _need(len(y) == support["known"][j] and y.sum() == support["positive"][j],
              "FROZEN_SUPPORT_REPLAY:" + str(HORIZONS[j]))
        raw = table[states[keep], j]
        sign = np.where(y, -1.0, 1.0)
        target = slice(ends[j], ends[j + 1])
        own[target] = sign * (slopes["own_state"] * ((raw + offsets["own_state"][j]) - anchor) + anchor)
        native[target] = sign * (slopes["native"] * (((raw + eta[keep]) + offsets["native"][j]) - anchor) + anchor)
    _need(np.isfinite(own).all() and np.isfinite(native).all(), "FINITE_PARENT_CALIBRATED_LOGITS")
    return own, native, ends


def _mix(state, native, difference, w):
    if w == 0.0:
        return state
    if w == 1.0:
        return native
    return state + w * difference


def _weight(state, native):
    """Solve the single constrained weight and certify its F64 KKT conditions."""
    n = len(state)
    if not n:
        return 0.0, {"status": "UNSUPPORTED_NO_KNOWN", "supported": False, "informative": False,
                     "converged": False, "KKT_certified": True, "known_cells": 0, "iterations": 0,
                     "gradient": 0.0, "KKT_residual": 0.0, "KKT_tolerance": 0.0,
                     "own_state_NLL_sum": None, "native_NLL_sum": None, "blend_NLL_sum": None, "penalty": 0.0}

    chunks = tuple(slice(j, min(j + slope.CELL_CHUNK, n)) for j in range(0, n, slope.CELL_CHUNK))
    with np.errstate(over="ignore"):
        difference = native - state
        mass = float(np.abs(difference).sum(dtype=np.float64))
        curvature = L2 + 0.25 * float(np.square(difference).sum(dtype=np.float64))
    _need(np.isfinite([mass, curvature]).all(), "FINITE_BLEND_WITNESS")

    def gradient(w):
        return L2 * w + sum(float(np.sum(difference[take] * expit(
            _mix(state[take], native[take], difference[take], w)), dtype=np.float64)) for take in chunks)

    def certify(w):
        grad, nll = L2 * w, 0.0
        for take in chunks:
            d = difference[take]
            z = _mix(state[take], native[take], d, w)
            grad += float(np.sum(d * np.exp(-np.logaddexp(0.0, -z)), dtype=np.float64))
            nll += float(np.logaddexp(0.0, z).sum(dtype=np.float64))
        return grad, nll

    iterations = 0
    if mass == 0.0 or gradient(0.0) >= 0.0:
        w, status = 0.0, "FLAT_ZERO_WEIGHT" if mass == 0.0 else "LOWER_BOUNDARY"
    elif gradient(1.0) <= 0.0:
        w, status = 1.0, "UPPER_BOUNDARY"
    else:
        w, result = brentq(gradient, 0.0, 1.0, xtol=LEVEL.ROOT_XTOL, rtol=LEVEL.ROOT_RTOL,
                           maxiter=LEVEL.MAX_ITER, full_output=True, disp=False)
        _need(result.converged and 0.0 <= w <= 1.0, "BOUNDED_BLEND_ROOT")
        iterations = int(result.iterations)
        status = "LOWER_BOUNDARY" if w == 0.0 else "UPPER_BOUNDARY" if w == 1.0 else "INTERIOR"

    certified, nll = certify(w)
    _, state_nll = certify(0.0)
    _, native_nll = certify(1.0)
    penalty = 0.5 * L2 * w * w
    violation = max(0.0, -certified) if w == 0.0 else max(0.0, certified) if w == 1.0 else abs(certified)
    eps = np.finfo(np.float64).eps
    tolerance = curvature * (LEVEL.ROOT_XTOL + LEVEL.ROOT_RTOL * abs(w)) + 64.0 * eps * (1.0 + mass)
    reference = min(state_nll, native_nll + 0.5 * L2)
    _need(np.isfinite([certified, nll, state_nll, native_nll, penalty]).all() and violation <= tolerance
          and nll + penalty <= reference + 64.0 * eps * (1.0 + reference), "INDEPENDENT_F64_BLEND_KKT")
    return float(w), {"status": status, "supported": True, "informative": mass > 0.0,
                      "converged": True, "KKT_certified": True, "known_cells": n, "iterations": iterations,
                      "gradient": float(certified), "KKT_residual": float(violation), "KKT_tolerance": float(tolerance),
                      "own_state_NLL_sum": float(state_nll), "native_NLL_sum": float(native_nll),
                      "blend_NLL_sum": float(nll), "penalty": float(penalty)}


def fit(labels, reference, eta, frozen_slope_fit):
    """Fit the global and fixed inclusive band weights over the same known 2025 OOF activity."""
    issue, states, table = LEVEL._inputs(labels, reference, eta)
    support, offsets, anchors, slopes, axis = _parent(frozen_slope_fit, issue, labels["source_rows"])
    state, native, ends = _design(labels, states, table, eta, offsets, anchors, slopes, support)
    global_weight, global_witness = _weight(state, native)
    band_weights, band_witnesses = [], []
    lead_stops = np.r_[0, np.searchsorted(HORIZONS, BAND_ENDS, side="right")]
    for left, right in zip(lead_stops[:-1], lead_stops[1:]):
        cells = slice(ends[left], ends[right])
        w, report = _weight(state[cells], native[cells])
        band_weights.append(w)
        band_witnesses.append(report)
    return {"schema_version": SCHEMA, "timeframe": LEVEL.TIMEFRAME, "horizons_minutes": list(HORIZONS),
            "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "fit_lower_ns": LEVEL.FIT_START_NS, "fit_upper_exclusive_ns": LEVEL.FIT_END_EXCLUSIVE_NS, **axis,
            "l2_lambda_on_sum_nll": L2,
            "offsets": {arm: values.tolist() for arm, values in offsets.items()},
            "support": {key: values.tolist() for key, values in support.items()},
            "anchors": anchors.tolist(), "slopes": dict(slopes),
            "global_weight": global_weight, "band_ends": list(BAND_ENDS), "band_weights": band_weights,
            "fit": {"global": global_witness, "bands": band_witnesses}}
