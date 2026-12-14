"""Fit frozen M15 first-turn hazard levels on known 2025 OOF risk."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from gx1.audit import native_m5_m15_quiet_offset_fit_v1 as oof
from gx1.audit import native_m5_turn_m15_block_score_v1 as block
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_m15_turn_hazard_level_fit_v1.py"
SCHEMA = "gx1_native_m5_m15_turn_hazard_level_fit_v1"
TIMEFRAME = block.TIMEFRAME
TF_INDEX = block.TF_INDEX
HORIZONS = score.HORIZONS
SCORE_KEYS = block.SCORE_KEYS
ARMS = ("native", "own_state")
MODES = ("shared", "UP", "DOWN")
L2 = 1.0


def _need(ok, field):
    if not ok:
        raise ValueError("M15_TURN_HAZARD_LEVEL_FIT_" + field)


def _inputs(labels, reference, eta):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % score.prior.TICK_NS == 0)
          and oof.FIT_START_NS <= issue[0] <= issue[-1] < oof.FIT_END_EXCLUSIVE_NS, "EXACT_MATURE_2025_OOF_AXIS")
    for key in SCORE_KEYS:
        score.existing._array(labels, key, score.targets._direction_path_shape(key, len(issue)),
                              score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1])
          and np.array_equal(labels["issue_direction_known"], labels["current_direction_known"]),
          "EXACT_SOURCE_AND_START_MODE")
    fit_axis = reference["fit_axis"]
    _need(fit_axis["last_target_maturity_ns"] < fit_axis["fit_cutoff_ns"] == oof.FIT_START_NS
          and tuple(reference["timeframes"]) == score.TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == HORIZONS
          and tuple(reference["state_axis"]) == score.prior.STATE_AXIS, "EXACT_FROZEN_REFERENCE")
    _need(isinstance(eta, np.ndarray) and eta.dtype == np.float64 and eta.shape == issue.shape
          and np.isfinite(eta).all(), "EXACT_FROZEN_M15_TURN_RESIDUAL")

    own = reference["turn_hazard"]["by_state"]
    shape = (len(score.TIMEFRAMES), len(score.prior.STATE_AXIS), len(HORIZONS))
    table = score.existing._logits(own, "logit", shape)[TF_INDEX].astype(np.float64, copy=False)
    mode, observed, _, _, _ = score._event_vector(labels, TF_INDEX, issue)
    states = score.prior.own_state(labels, TF_INDEX)
    before, event, risk = score.loss.turn_exposures(labels, TF_INDEX, states, table)
    _need(np.array_equal(event > 0.0, observed)
          and not np.any((risk > 0) & ~mode), "EXACT_EVENT_AND_RISK_SUPPORT")
    return issue, table, mode, observed, before, event, risk


def _support(mask, event, risk):
    exposed = mask & (risk > 0)
    event_rows = int(np.count_nonzero(mask & event))
    no_event = exposed & ~event
    bins = int(risk[mask].sum())
    return {"issue_rows": int(mask.sum()), "risk_rows": int(exposed.sum()),
            "zero_exposure_rows": int(np.count_nonzero(mask & ~exposed)), "event_rows": event_rows,
            "no_event_rows_with_risk": int(no_event.sum()),
            "right_censored_before_last_lead_rows": int(np.count_nonzero(no_event & (risk < len(HORIZONS)))),
            "complete_no_turn_rows": int(np.count_nonzero(no_event & (risk == len(HORIZONS)))),
            "risk_bins": bins, "no_event_risk_bins": bins - event_rows}


def _independent_gradient(b, log_before, log_event):
    """Use a separate evaluation of x/(exp(x)-1) for the event derivative."""
    with np.errstate(under="ignore", over="ignore"):
        before = float(np.exp(log_before + b).sum(dtype=np.float64))
        log_intensity = log_event + b
        intensity = np.exp(log_intensity)
        small = intensity <= 1.0
        t = intensity[small]
        small_ratio = np.divide(t, np.expm1(t), out=np.ones_like(t), where=t > 0.0)
        u = intensity[~small]
        far_ratio = np.exp(log_intensity[~small] - u) / -np.expm1(-u)
    event = float(small_ratio.sum(dtype=np.float64) + far_ratio.sum(dtype=np.float64))
    return L2 * b + before - event, before


def _fit_shift(eta, before, event, support):
    base, derivative = score.loss.turn_loss_gradient(eta, before, event)
    base_nll = float(base.sum(dtype=np.float64))
    _need(np.isfinite(base_nll), "FINITE_PARENT_NLL")
    events, negative = support["event_rows"], support["no_event_risk_bins"]
    if not events or not negative:
        return 0.0, {"status": "UNSUPPORTED_NO_EXPOSURE" if not support["risk_bins"] else "UNSUPPORTED_ONE_CLASS",
                     "supported": False, "converged": False, "iterations": 0, "gradient_abs_sum": None,
                     "gradient_tolerance": None, "raw_NLL_sum": base_nll if support["risk_bins"] else None,
                     "calibrated_NLL_sum": base_nll if support["risk_bins"] else None, "penalty": 0.0}

    def gradient(b):
        _, per_row = score.loss.turn_loss_gradient(eta + b, before, event)
        return float(per_row.sum(dtype=np.float64) + L2 * b)

    has_before, has_event = before > 0.0, event > 0.0
    log_before = np.log(before[has_before]) + eta[has_before]
    log_event = np.log(event[has_event]) + eta[has_event]
    mass = float(logsumexp(log_before))
    initial = float(derivative.sum(dtype=np.float64))
    if initial == 0.0:
        shift, iterations, converged = 0.0, 0, True
    else:
        # g(b) is bounded above by b+exp(b)*total survival intensity,
        # and below by b+exp(b)*total survival intensity minus events.
        lower = -max(1.0, 1.0 + mass)
        upper = min(float(events) + 1.0, max(1.0, np.log(float(events) + 1.0) - mass))
        a, b = (lower, 0.0) if initial > 0.0 else (0.0, upper)
        shift, root = brentq(gradient, a, b, xtol=oof.ROOT_XTOL, rtol=oof.ROOT_RTOL,
                             maxiter=oof.MAX_ITER, full_output=True, disp=False)
        iterations, converged = int(root.iterations), bool(root.converged)
    witnessed, before_mass = _independent_gradient(shift, log_before, log_event)
    fitted, _ = score.loss.turn_loss_gradient(eta + shift, before, event)
    calibrated_nll = float(fitted.sum(dtype=np.float64))
    penalty = 0.5 * L2 * shift * shift
    eps = np.finfo(np.float64).eps
    delta = oof.ROOT_XTOL + oof.ROOT_RTOL * abs(shift)
    # The event curvature is at most x²/(exp(x)-1) <= 2; add survival and ridge.
    tolerance = delta * (L2 + before_mass * np.exp(delta) + 2.0 * events) + (
        64.0 * eps * (1.0 + abs(shift) + before_mass + events)
    )
    _need(converged and np.isfinite([shift, witnessed, calibrated_nll, penalty, tolerance]).all()
          and abs(witnessed) <= tolerance
          and calibrated_nll + penalty <= base_nll + 64.0 * eps * (1.0 + base_nll),
          "INDEPENDENT_F64_ROOT_CERTIFICATE")
    return float(shift), {"status": "CERTIFIED", "supported": True, "converged": True, "iterations": iterations,
                          "gradient_abs_sum": float(abs(witnessed)), "gradient_tolerance": float(tolerance),
                          "raw_NLL_sum": base_nll, "calibrated_NLL_sum": calibrated_nll, "penalty": float(penalty)}


def fit(labels, reference, eta):
    """Fit two matched sets of scalar log-intensity shifts; UNKNOWN is unfit."""
    issue, table, mode, observed, before, event, risk = _inputs(labels, reference, eta)
    up = labels["current_up"][:, TF_INDEX]
    groups = {"shared": mode, "UP": mode & up, "DOWN": mode & ~up, "UNKNOWN": ~mode}
    support = {name: _support(mask, observed, risk) for name, mask in groups.items()}
    shifts, proofs = {arm: {} for arm in ARMS}, {arm: {} for arm in ARMS}
    for name in MODES:
        take = groups[name] & (risk > 0)
        before_group, event_group = before[take], event[take]
        for arm, residual in (("native", eta[take]), ("own_state", np.zeros(int(take.sum()), dtype=np.float64))):
            shifts[arm][name], proofs[arm][name] = _fit_shift(residual, before_group, event_group, support[name])

    digest = score.prior.state_owner.digest
    return {"schema_version": SCHEMA, "timeframe": TIMEFRAME, "horizons_minutes": list(HORIZONS),
            "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "fit_lower_ns": oof.FIT_START_NS, "fit_upper_exclusive_ns": oof.FIT_END_EXCLUSIVE_NS,
            "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(labels["source_rows"]),
            "native_eta_sha256": digest(eta), "own_state_hazard_logit_sha256": digest(table),
            "l2_lambda_on_sum_nll": L2, "unknown_start_fitted": False,
            "shifts": shifts, "support": support, "fit": proofs}
