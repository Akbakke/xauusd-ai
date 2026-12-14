"""Fit frozen M15 CDF levels on all known endpoint pairs in 2025 OOF."""

from math import fsum

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from gx1.audit import native_m5_m15_turn_hazard_level_fit_v1 as hazard


SOURCE = "gx1/audit/native_m5_m15_turn_cdf_level_fit_v1.py"
SCHEMA = "gx1_native_m5_m15_turn_cdf_level_fit_v1"
TIMEFRAME = hazard.TIMEFRAME
TF_INDEX = hazard.TF_INDEX
HORIZONS = hazard.HORIZONS
SCORE_KEYS = hazard.SCORE_KEYS
ARMS = hazard.ARMS
MODES = hazard.MODES
L2 = hazard.L2
WIDTH = len(HORIZONS)
PAIR_CHUNK = 262_144
ROW_CHUNK = 512
SIDES = ("UP", "DOWN")


def _need(ok, field):
    if not ok:
        raise ValueError("M15_TURN_CDF_LEVEL_FIT_" + field)


def _support(mask, mode, negative, positive):
    rows = int(mask.sum())
    neg, pos = int(negative[mask].sum()), int(positive[mask].sum())
    unknown = int(np.count_nonzero(mask & ~mode))
    return {"issue_rows": rows, "known_pairs": pos + neg, "positive_pairs": pos, "negative_pairs": neg,
            "unknown_issue_mode_count": unknown, "unknown_issue_mode_pairs": unknown * WIDTH,
            "right_censored_pairs": (rows - unknown) * WIDTH - pos - neg,
            "unknown_pairs": rows * WIDTH - pos - neg}


def _packed_native(rows, event_lead, states, log_cumulative, eta, positive_n):
    values = np.empty(positive_n, dtype=np.float64)
    reach = np.arange(WIDTH)
    cursor = 0
    for start in range(0, len(rows), ROW_CHUNK):
        take = rows[start:start + ROW_CHUNK]
        selected = reach[None, :] >= event_lead[take, None]
        logs = (log_cumulative[states[take]] + eta[take, None])[selected]
        values[cursor:cursor + len(logs)] = logs
        cursor += len(logs)
    _need(cursor == positive_n and np.isfinite(values).all(), "EXACT_NATIVE_CDF_POSITIVE_PACK")
    return values, None


def _weighted_state(rows, event_lead, states, log_cumulative, positive_n):
    keys = states[rows].astype(np.int64) * WIDTH + event_lead[rows]
    state_by_first_event = np.bincount(keys, minlength=log_cumulative.size).reshape(log_cumulative.shape)
    known_positive = np.cumsum(state_by_first_event, axis=1, dtype=np.int64)
    used = known_positive > 0
    _need(int(known_positive.sum()) == positive_n, "EXACT_OWN_STATE_CDF_POSITIVE_MULTIPLICITY")
    return log_cumulative[used], known_positive[used]


def _prepare(labels, table, eta, mode, observed, risk):
    states = hazard.score.prior.own_state(labels, TF_INDEX)
    _, cumulative = hazard.score.loss._intensity(table)
    log_cumulative = np.log(cumulative[:, 1:])
    cumulative_exposure = np.column_stack((np.zeros(len(cumulative)), np.cumsum(cumulative[:, 1:], axis=1)))
    # The first event's endpoint and every later endpoint are known positives,
    # even when the independent follow-up clock was censored after that event.
    negative = risk - observed
    positive = np.where(observed, WIDTH - risk + 1, 0)
    _need(np.all(negative >= 0) and np.all(negative + positive <= WIDTH), "EXACT_ENDPOINT_CENSOR_SUPPORT")
    up = labels["current_up"][:, TF_INDEX]
    groups = {"shared": mode, "UP": mode & up, "DOWN": mode & ~up, "UNKNOWN": ~mode}
    support = {name: _support(mask, mode, negative, positive) for name, mask in groups.items()}
    designs = {arm: {} for arm in ARMS}
    for side in SIDES:
        group = groups[side]
        negative_rows = group & (negative > 0)
        negative_logs = np.log(cumulative_exposure[states[negative_rows], negative[negative_rows]])
        event_rows = np.flatnonzero(group & observed)
        positive_n = support[side]["positive_pairs"]
        designs["native"][side] = (
            float(logsumexp(negative_logs + eta[negative_rows])),
            _packed_native(event_rows, risk - 1, states, log_cumulative, eta, positive_n),
        )
        designs["own_state"][side] = (
            float(logsumexp(negative_logs)),
            _weighted_state(event_rows, risk - 1, states, log_cumulative, positive_n),
        )
    return support, designs


def _parts(designs, mode):
    sides = SIDES if mode == "shared" else (mode,)
    neg = float(logsumexp([designs[side][0] for side in sides]))
    blocks = []
    for side in sides:
        logs, count = designs[side][1]
        for first in range(0, len(logs), PAIR_CHUNK):
            take = slice(first, first + PAIR_CHUNK)
            blocks.append((logs[take], None if count is None else count[take]))
    return neg, blocks


def _sum(values, count):
    return float(values.sum(dtype=np.float64) if count is None else (values * count).sum(dtype=np.float64))


def _canonical(log_negative, blocks, b):
    negative = float(np.exp(log_negative + b))
    losses, gradients = [negative], [negative]
    with np.errstate(under="ignore", over="ignore"):
        for logs, count in blocks:
            z = logs + b
            loss, gradient = hazard.score.loss._event_term(z, np.exp(z))
            losses.append(_sum(loss, count))
            gradients.append(_sum(gradient, count))
    return fsum(losses), fsum(gradients), negative


def _independent(log_negative, blocks, b):
    terms = [L2 * b, float(np.exp(log_negative + b))]
    with np.errstate(under="ignore", over="ignore"):
        for logs, count in blocks:
            z = logs + b
            a = np.exp(z)
            small = a <= 1.0
            t = a[small]
            ratio = np.empty_like(a)
            ratio[small] = np.divide(t, np.expm1(t), out=np.ones_like(t), where=t > 0.0)
            u = a[~small]
            ratio[~small] = np.exp(z[~small] - u) / -np.expm1(-u)
            terms.append(-_sum(ratio, count))
    return fsum(terms)


def _offset(log_negative, blocks, support):
    base, initial, _ = _canonical(log_negative, blocks, 0.0)
    _need(np.isfinite([base, initial]).all(), "FINITE_PARENT_CDF_OBJECTIVE")
    positives, negatives = support["positive_pairs"], support["negative_pairs"]
    if not positives or not negatives:
        raw = base if support["known_pairs"] else None
        return 0.0, {"status": "UNSUPPORTED_ONE_CLASS" if support["known_pairs"] else "UNSUPPORTED_NO_EXPOSURE",
                     "supported": False, "converged": False, "iterations": 0, "gradient_abs_sum": None,
                     "gradient_tolerance": None, "raw_NLL_sum": raw, "calibrated_NLL_sum": raw, "penalty": 0.0}

    def gradient(b):
        return _canonical(log_negative, blocks, b)[1] + L2 * b

    if initial == 0.0:
        shift, iterations, converged = 0.0, 0, True
    else:
        # Same monotone bracket as event-risk level fitting; here the bounds
        # use all CDF positives and the negative endpoint exposure mass.
        lower = -max(1.0, 1.0 + log_negative)
        upper = min(float(positives) + 1.0, max(1.0, np.log(float(positives) + 1.0) - log_negative))
        a, b = (lower, 0.0) if initial > 0.0 else (0.0, upper)
        shift, root = brentq(gradient, a, b, xtol=hazard.oof.ROOT_XTOL, rtol=hazard.oof.ROOT_RTOL,
                             maxiter=hazard.oof.MAX_ITER, full_output=True, disp=False)
        converged, iterations = bool(root.converged), int(root.iterations)
    nll, _, negative = _canonical(log_negative, blocks, shift)
    derivative = abs(_independent(log_negative, blocks, shift))
    penalty = 0.5 * L2 * shift * shift
    eps = np.finfo(np.float64).eps
    delta = hazard.oof.ROOT_XTOL + hazard.oof.ROOT_RTOL * abs(shift)
    tolerance = delta * (L2 + negative * np.exp(delta) + 2.0 * positives) + (
        64.0 * eps * (1.0 + abs(shift) + negative + positives)
    )
    _need(converged and np.isfinite([shift, derivative, nll, penalty, tolerance]).all()
          and derivative <= tolerance and nll + penalty <= base + 64.0 * eps * (1.0 + base),
          "INDEPENDENT_F64_CDF_ROOT_CERTIFICATE")
    return float(shift), {"status": "CERTIFIED", "supported": True, "converged": True, "iterations": iterations,
                          "gradient_abs_sum": derivative, "gradient_tolerance": float(tolerance),
                          "raw_NLL_sum": base, "calibrated_NLL_sum": nll, "penalty": float(penalty)}


def fit(labels, reference, eta):
    """Fit the two frozen arms on known CDF endpoints, with UNKNOWN left unfit."""
    issue, table, mode, observed, _, _, risk = hazard._inputs(labels, reference, eta)
    support, designs = _prepare(labels, table, eta, mode, observed, risk)
    shifts, proofs = {arm: {} for arm in ARMS}, {arm: {} for arm in ARMS}
    for arm in ARMS:
        for start in MODES:
            negative, blocks = _parts(designs[arm], start)
            shifts[arm][start], proofs[arm][start] = _offset(negative, blocks, support[start])

    digest = hazard.score.prior.state_owner.digest
    return {"schema_version": SCHEMA, "timeframe": TIMEFRAME, "horizons_minutes": list(HORIZONS),
            "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "fit_lower_ns": hazard.oof.FIT_START_NS, "fit_upper_exclusive_ns": hazard.oof.FIT_END_EXCLUSIVE_NS,
            "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(labels["source_rows"]),
            "native_eta_sha256": digest(eta), "own_state_hazard_logit_sha256": digest(table),
            "l2_lambda_on_sum_nll": L2, "unknown_start_fitted": False,
            "shifts": shifts, "support": support, "fit": proofs}
