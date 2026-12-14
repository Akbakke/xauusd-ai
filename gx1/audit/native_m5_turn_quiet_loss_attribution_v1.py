"""Attribute frozen forecast proper loss within causal NOW states and calendar months."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_turn_quiet_loss_attribution_v1.py"
STATE_AXIS = score.prior.STATE_AXIS
STATE_CODES = np.arange(len(STATE_AXIS), dtype=np.int8)
REFERENCES = score.ARMS[:-1]
METRICS = ("NLL", "Brier")
COMPONENTS = ("level", "dispersion", "covariance_credit", "total")
WIDTH = len(score.HORIZONS)


def _need(ok, field):
    if not ok:
        raise ValueError("TURN_QUIET_LOSS_ATTRIBUTION_" + field)


def _probability(logit):
    return np.exp(-np.logaddexp(0.0, -logit))


def _cross_entropy(logit, positive, negative):
    return positive * np.logaddexp(0.0, -logit) + negative * np.logaddexp(0.0, logit)


def _sum(values, known):
    return np.sum(values, axis=0, where=known, dtype=np.float64)


def _mean(total, count):
    return np.divide(total, count, out=np.zeros_like(total, dtype=np.float64), where=count > 0)


def _state_losses(z, known, positive, reference_logits):
    """Reduce one NOW-state cell per lead, holding both references fixed within it."""
    n = np.count_nonzero(known, axis=0)
    yes = np.count_nonzero(known & positive, axis=0)
    no = n - yes
    frequency = _mean(yes, n)
    p = _probability(z)
    p_sum = _sum(p, known)
    p_bar = _mean(p_sum, n)
    z_bar = _mean(_sum(z, known), n)

    proper_nll = _sum(np.logaddexp(0.0, np.where(positive, -z, z)), known)
    proper_brier = _sum(np.square(p - positive), known)
    centered_y = positive - frequency
    centered_p = p - p_bar
    # softplus(z) and softplus(-z) differ by the linear term z, so use the
    # better-conditioned sign when computing the same Jensen gap.
    sign = np.where(z_bar > 0.0, -1.0, 1.0)
    nll_dispersion = _sum(np.logaddexp(0.0, z * sign), known) - n * np.logaddexp(0.0, z_bar * sign)
    dispersion = np.stack((nll_dispersion, _sum(np.square(centered_p), known)))
    credit = np.stack((_sum((z - z_bar) * centered_y, known), 2.0 * _sum(centered_p * centered_y, known)))
    candidate_level_nll = _cross_entropy(z_bar, yes, no)
    candidate_level_brier = n * np.square(p_bar - frequency)

    arms = np.empty((len(score.ARMS), 3, z.shape[1]), dtype=np.float64)
    arms[-1] = np.stack((proper_nll, proper_brier, p_sum))
    decomposition = np.empty((len(REFERENCES), len(METRICS), len(COMPONENTS), z.shape[1]), dtype=np.float64)
    for index, logits in enumerate(reference_logits):
        ref_p = _probability(logits)
        arms[index] = np.stack((_cross_entropy(logits, yes, no), yes * np.square(1.0 - ref_p)
                                + no * np.square(ref_p), n * ref_p))
        level = np.stack((candidate_level_nll - arms[index, 0],
                          candidate_level_brier - n * np.square(ref_p - frequency)))
        total = arms[-1, :2] - arms[index, :2]
        reconstructed = level + dispersion - credit
        _need(np.isfinite(arms[index]).all() and np.isfinite(arms[-1]).all()
              and np.all(np.abs(total - reconstructed)
                         <= 2e-12 * (1.0 + arms[-1, :2] + arms[index, :2])), "EXACT_CELL_RECONSTRUCTION")
        decomposition[index] = np.stack((level, dispersion, credit, total), axis=1)
    return n, yes, arms, decomposition


def _arm_report(known, raw):
    return {name: {**score._proper(known, nll, brier),
                   "probability_sum": float(p) if known else None,
                   "mean_probability": float(p / known) if known else None}
            for name, (nll, brier, p) in zip(score.ARMS, raw)}


def _loss_report(known, raw):
    return {ref: {metric: {
        **{f"{part}_sum": float(value) if known else None for part, value in zip(COMPONENTS, terms)},
        **{part: float(value / known) if known else None for part, value in zip(COMPONENTS, terms)},
    } for metric, terms in zip(METRICS, by_metric)} for ref, by_metric in zip(REFERENCES, raw)}


def _by_state_support(issue_counts, known, positive, unknown_issue):
    reports = {}
    for i, state in enumerate(STATE_AXIS):
        support = score._support(int(issue_counts[i]), int(known[i]), int(positive[i]))
        if unknown_issue is not None:
            unknown = int(unknown_issue[i])
            censored = support["unknown_count"] - unknown
            _need(censored >= 0, "EXACT_CENSOR_SUPPORT")
            support.update(unknown_issue_mode_count=unknown, right_censored_count=censored)
        reports[state] = support
    return reports


def _report(issue_counts, known, positive, arms, decomposition, unknown_issue):
    by_state = _by_state_support(issue_counts, known, positive, unknown_issue)
    support = {name: sum(state[name] for state in by_state.values()) for name in next(iter(by_state.values()))}
    n = support["known_count"]
    return {"support": support, "support_by_now_state": by_state, "arms": _arm_report(n, arms),
            "candidate_excess_vs_reference": _loss_report(n, decomposition)}


def _head(z, known, positive, codes, prefix, own, native, unknown_issue=None):
    n_state = len(STATE_AXIS)
    issue_counts = np.bincount(codes, minlength=n_state)
    unknown_by_state = (None if unknown_issue is None else
                        np.bincount(codes[unknown_issue], minlength=n_state))
    n = np.empty((n_state, WIDTH), dtype=np.int64)
    yes = np.empty_like(n)
    arms = np.zeros((len(score.ARMS), 3, WIDTH), dtype=np.float64)
    decomposition = np.zeros((len(REFERENCES), len(METRICS), len(COMPONENTS), WIDTH), dtype=np.float64)
    for state in STATE_CODES:
        take = codes == state
        n[state], yes[state], state_arms, state_loss = _state_losses(z[take], known[take], positive[take],
                                                                     (prefix, own[state]))
        arms += state_arms
        decomposition += state_loss
    per_lead = {
        str(lead): _report(issue_counts, n[:, i], yes[:, i], arms[:, :, i], decomposition[:, :, :, i], unknown_by_state)
        for i, lead in enumerate(score.HORIZONS)
    }
    pooled = _report(issue_counts * WIDTH, n.sum(axis=1), yes.sum(axis=1), arms.sum(axis=2),
                     decomposition.sum(axis=3), None if unknown_by_state is None else unknown_by_state * WIDTH)
    return {"pooled": pooled, "by_lead_minutes": per_lead, "native_query": per_lead[str(native)]}


def _hazard_curves(tilt, codes, table):
    z = np.empty((len(codes), WIDTH), dtype=np.float64)
    for start in range(0, len(codes), score.prior.CHUNK):
        take = slice(start, min(len(codes), start + score.prior.CHUNK))
        z[take] = score.loss.turn_curve_logits(tilt[take], codes[take], table)
    return z


def _turn(labels, issue, tables, eta, j, codes, native):
    mode, observed, event, _, through = score._event_vector(labels, j, issue)
    known, positive = score._first_turn_known(issue[:, None], score.LEADS_NS, mode[:, None],
                                               observed[:, None], event[:, None], through[:, None])
    prefix, own = (table[j] for table in tables)
    own_curves = _hazard_curves(np.zeros(len(STATE_AXIS)), STATE_CODES, own)
    prefix_curve = _hazard_curves(np.zeros(1), STATE_CODES[:1], np.broadcast_to(prefix, own.shape))[0]
    candidate = _hazard_curves(eta[:, j], codes, own)
    return _head(candidate, known, positive, codes, prefix_curve, own_curves, native, unknown_issue=~mode)


def _quiet(labels, tables, eta, j, codes, native):
    known = labels["state_activity_known"][:, j]
    active = labels["state_activity"][:, j]
    _need(not np.any(active & ~known)
          and not np.any(known & (labels["endpoint_source_rows"] < 0)), "EXACT_QUIET_MASK")
    prefix, own = (table[j] for table in tables)
    z = own[codes] + eta[:, j, None]
    _need(np.isfinite(z).all(), "FINITE_QUIET_LOGITS")
    return _head(z, known, ~active, codes, prefix, own, native)


def decompose_scope(labels, reference, eta):
    """Attribute losses for exactly one archived score month. Positive excess is worse.

    Reference probabilities and logits are constant within each month, TF,
    lead and causal NOW state. At that cell granularity the exact excess is
    level + dispersion - covariance_credit. Aggregations sum cell components
    and use their total known count; they never recenter across cells.
    """
    issue, tables = score._inputs(labels, reference, eta)
    month = issue[[0, -1]].astype("datetime64[ns]").astype("datetime64[M]")
    _need(month[0] == month[1], "EXACT_SINGLE_CALENDAR_MONTH")
    results = {}
    for j, tf in enumerate(score.TIMEFRAMES):
        codes = score.prior.own_state(labels, j)
        native = score.NATIVE_LEADS[tf]
        results[tf] = {"native_query_minutes": native,
                       "first_turn": _turn(labels, issue, tables["turn_hazard"], eta["turn_hazard"], j, codes, native),
                       "QUIET": _quiet(labels, tables["quiet"], eta["quiet"], j, codes, native)}
    return {"rows": len(issue), "month": str(month[0]), "state_axis": list(STATE_AXIS),
            "timeframes": results}
