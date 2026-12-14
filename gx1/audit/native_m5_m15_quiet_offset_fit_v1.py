"""Fit only a frozen M15 QUIET log-odds offset per endpoint lead on 2025 OOF."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_m15_quiet_offset_fit_v1.py"
SCHEMA = "gx1_native_m5_m15_quiet_offset_fit_v1"
TIMEFRAME = "M15"
TF_INDEX = score.TIMEFRAMES.index(TIMEFRAME)
HORIZONS = score.HORIZONS
SCORE_KEYS = ("issue_ns", "source_rows", "endpoint_source_rows", *score.prior.CURRENT_KEYS,
              "state_activity", "state_activity_known")
ARMS = ("native", "own_state")
FIT_START_NS = 1735689600000000000
FIT_END_EXCLUSIVE_NS = 1767139200000000000
L2 = 1.0
ROOT_XTOL = 1e-12
ROOT_RTOL = 4.0 * np.finfo(np.float64).eps
MAX_ITER = 96


def _need(ok, tag):
    if not ok:
        raise ValueError("M15_QUIET_OFFSET_FIT_" + tag)


def _inputs(labels, reference, eta):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % score.prior.TICK_NS == 0)
          and FIT_START_NS <= issue[0] <= issue[-1] < FIT_END_EXCLUSIVE_NS, "EXACT_MATURE_2025_OOF_AXIS")
    for key in SCORE_KEYS:
        score.existing._array(labels, key, score.targets._direction_path_shape(key, len(issue)),
                              score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1]), "EXACT_SOURCE_ROWS")
    fit_axis = reference["fit_axis"]
    _need(fit_axis["last_target_maturity_ns"] < fit_axis["fit_cutoff_ns"] == FIT_START_NS
          and tuple(reference["timeframes"]) == score.TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == HORIZONS
          and tuple(reference["state_axis"]) == score.prior.STATE_AXIS, "EXACT_FROZEN_REFERENCE")
    _need(isinstance(eta, np.ndarray) and eta.dtype == np.float64 and eta.shape == (len(issue),)
          and np.isfinite(eta).all(), "EXACT_FINITE_M15_QUIET_RESIDUAL")
    by_state = reference["quiet"]["by_state"]
    shape = (len(score.TIMEFRAMES), len(score.prior.STATE_AXIS), len(HORIZONS))
    table = score.existing._logits(by_state, "logit", shape)[TF_INDEX].astype(np.float64, copy=False)
    return issue, score.prior.own_state(labels, TF_INDEX), table


def _nll(logits, y):
    return float(np.logaddexp(0.0, np.where(y, -logits, logits)).sum(dtype=np.float64))


def _offset(logits, y, positive):
    """Fit a strictly convex penalized Bernoulli offset and verify its F64 root."""
    raw = _nll(logits, y)
    n, negative = len(y), len(y) - positive
    _need(np.isfinite(logits).all() and np.isfinite(raw), "FINITE_KNOWN_LOGITS_AND_LOSS")
    if not 0 < positive < n:
        status = "UNSUPPORTED_ONE_CLASS" if n else "UNSUPPORTED_NO_KNOWN"
        return 0.0, {"status": status, "supported": False, "converged": False, "iterations": 0,
                     "gradient_abs_sum": None, "gradient_tolerance": None, "raw_NLL_sum": raw if n else None,
                     "calibrated_NLL_sum": raw if n else None, "penalty": 0.0}

    def gradient(b):
        return float(expit(logits + b).sum(dtype=np.float64) - positive + L2 * b)

    target = float(np.log(positive) - np.log(negative))
    # The Bernoulli gradient is bracketed using extrema and the observed
    # prevalence. The L2 term ensures even more conservative count bounds.
    lower = max(-float(negative) / L2 - 1.0, min(-1.0, target - float(logits.max()) - 1.0))
    upper = min(float(positive) / L2 + 1.0, max(1.0, target - float(logits.min()) + 1.0))
    b, result = brentq(gradient, lower, upper, xtol=ROOT_XTOL, rtol=ROOT_RTOL,
                      maxiter=MAX_ITER, full_output=True, disp=False)
    shifted = logits + b
    signed = np.where(y, -shifted, shifted)
    # Certify with label-wise derivatives in the stable log domain,
    # independently of the solver's sum-of-probabilities gradient.
    residual = np.exp(-np.logaddexp(0.0, -signed))
    witnessed = abs(float(np.where(y, -residual, residual).sum(dtype=np.float64) + L2 * b))
    calibrated = _nll(shifted, y)
    penalty = 0.5 * L2 * b * b
    # A root-location tolerance maps through the worst-case Hessian n/4+L2.
    eps = np.finfo(np.float64).eps
    tolerance = (0.25 * n + L2) * (ROOT_XTOL + ROOT_RTOL * abs(b)) + 32.0 * eps * (n + abs(b))
    _need(result.converged and np.isfinite([b, witnessed, calibrated, penalty]).all()
          and witnessed <= tolerance and calibrated + penalty <= raw + 64.0 * eps * (1.0 + raw),
          "INDEPENDENT_F64_ROOT_CERTIFICATE")
    return float(b), {"status": "CERTIFIED", "supported": True, "converged": True, "iterations": int(result.iterations),
                      "gradient_abs_sum": witnessed, "gradient_tolerance": float(tolerance),
                      "raw_NLL_sum": raw, "calibrated_NLL_sum": calibrated, "penalty": float(penalty)}


def fit(labels, reference, eta):
    """Fit independent arm offsets on the same mature, known M15 QUIET labels."""
    issue, states, table = _inputs(labels, reference, eta)
    endpoints = labels["endpoint_source_rows"]
    known = labels["state_activity_known"][:, TF_INDEX]
    active = labels["state_activity"][:, TF_INDEX]
    offsets = {arm: [] for arm in ARMS}
    certificates = {arm: [] for arm in ARMS}
    support = {"known": [], "positive": [], "negative": []}
    for j in range(len(HORIZONS)):
        take, observed_activity = known[:, j], active[:, j]
        _need(not np.any(observed_activity & ~take)
              and not np.any(take & (endpoints[:, j] < 0)), "EXACT_ACTIVITY_MASK")
        y = ~observed_activity[take]
        positive = int(y.sum())
        support["known"].append(len(y))
        support["positive"].append(positive)
        support["negative"].append(len(y) - positive)
        own = table[states[take], j]
        for arm, logits in (("native", own + eta[take]), ("own_state", own)):
            b, witness = _offset(logits, y, positive)
            offsets[arm].append(b)
            certificates[arm].append(witness)
    return {"schema_version": SCHEMA, "timeframe": TIMEFRAME, "horizons_minutes": list(HORIZONS),
            "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "fit_lower_ns": FIT_START_NS, "fit_upper_exclusive_ns": FIT_END_EXCLUSIVE_NS,
            "l2_lambda_on_sum_nll": L2, "offsets": offsets, "support": support, "fit": certificates}
