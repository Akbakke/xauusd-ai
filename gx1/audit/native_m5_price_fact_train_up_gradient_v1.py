"""Analytic conditional-UP head gradients for the frozen AUX0 TRAIN representation."""

import numpy as np
from scipy.special import expit

from gx1.audit.native_m5_price_fact_order_scores_v1 import need
from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS


HIDDEN_WIDTH = 128
TRAIN_LOWER_NS = int(np.datetime64("2021-01-01", "ns").astype(np.int64))
CHUNK_ROWS = 4096
SATURATION_PROBABILITY = 0.001
COUNT_KEYS = ("DOWN", "EXACT_ZERO", "UP", "saturated_low", "saturated_high")
SUM_KEYS = ("probability", "logit", "logit_squared", "residual", "residual_squared")
GRADIENT_KEYS = ("gradient", "level_gradient", "centered_gradient")


def _accumulate(hidden, logits, net, known, start, stop):
    width = len(LEAD_MINUTES)
    totals = {
        "rows": stop - start,
        **{key: np.zeros(width, dtype=np.int64) for key in COUNT_KEYS},
        **{key: np.zeros(width, dtype=np.float64) for key in SUM_KEYS},
        "gradient_sum": np.zeros((width, HIDDEN_WIDTH), dtype=np.float64),
        "hidden_sum": np.zeros((width, HIDDEN_WIDTH), dtype=np.float64),
    }
    for left in range(start, stop, CHUNK_ROWS):
        take = slice(left, min(left + CHUNK_ROWS, stop))
        h, u = hidden[take].astype(np.float64), logits[take].astype(np.float64)
        returns, observed = net[take], known[take]
        need(np.isfinite(h).all() and np.isfinite(u).all()
             and np.isfinite(returns[observed]).all() and np.isnan(returns[~observed]).all(),
             "TRAIN_UP_GRADIENT_FINITE_FROZEN_INPUT")
        up, down = observed & (returns > 0), observed & (returns < 0)
        side = up | down
        p = expit(u)
        # Keep the small UP residual representable when sigmoid(u) rounds to 1.
        residual = np.where(side, np.where(up, -expit(-u), p), 0.0)
        u = np.where(side, u, 0.0)
        totals["DOWN"] += down.sum(axis=0)
        totals["EXACT_ZERO"] += (observed & ~side).sum(axis=0)
        totals["UP"] += up.sum(axis=0)
        totals["saturated_low"] += (side & (p <= SATURATION_PROBABILITY)).sum(axis=0)
        totals["saturated_high"] += (side & (p >= 1.0 - SATURATION_PROBABILITY)).sum(axis=0)
        totals["probability"] += np.where(side, p, 0.0).sum(axis=0)
        totals["logit"] += u.sum(axis=0)
        totals["logit_squared"] += np.square(u).sum(axis=0)
        totals["residual"] += residual.sum(axis=0)
        totals["residual_squared"] += np.square(residual).sum(axis=0)
        totals["gradient_sum"] += residual.T @ h
        totals["hidden_sum"] += side.T @ h
    return totals


def _combine(groups):
    return {key: sum(group[key] for group in groups) for key in groups[0]}


def _norm(vector):
    return float(np.linalg.norm(vector))


def _cosine(vector, reference):
    scale = _norm(vector) * _norm(reference)
    return float(np.clip((vector @ reference) / scale, -1.0, 1.0)) if scale else None


def _summary(totals, column):
    report = {"rows": totals["rows"], **{key: int(totals[key][column]) for key in COUNT_KEYS}}
    nonzero = report["DOWN"] + report["UP"]
    known = nonzero + report["EXACT_ZERO"]
    report.update(known=known, known_nonzero=nonzero, UNKNOWN=report["rows"] - known)
    means = {key: float(totals[key][column] / nonzero) if nonzero else None for key in SUM_KEYS}
    logit_sd = float(np.sqrt(max(0.0, means["logit_squared"] - means["logit"] ** 2))) if nonzero else None
    report.update(
        actual_UP_fraction=report["UP"] / nonzero if nonzero else None,
        mean_probability_UP=means["probability"],
        mean_logit=means["logit"],
        logit_sd=logit_sd,
        mean_residual=means["residual"],
        residual_rms=float(np.sqrt(means["residual_squared"])) if nonzero else None,
    )
    raw = totals["gradient_sum"][column]
    if not nonzero:
        gradients = (None, None, None)
    else:
        hidden_mean = totals["hidden_sum"][column] / nonzero
        level = hidden_mean * means["residual"]
        gradients = (raw / nonzero, level, raw / nonzero - level)
    report.update({key + "_l2": _norm(value) if value is not None else None
                   for key, value in zip(GRADIENT_KEYS, gradients, strict=True)})
    return report, gradients


def _ratio(vectors):
    magnitude = sum(_norm(value) for value in vectors)
    return min(1.0, _norm(sum(vectors)) / magnitude) if magnitude else None


def _period_reports(groups, column, total, global_report, gradients):
    raw, centered = [], []
    reference = {}
    global_support = global_report["known_nonzero"]
    if global_support:
        hidden_mean = total["hidden_sum"][column] / global_support
        residue_mean = global_report["mean_residual"]
    for period, values in groups.items():
        report, _ = _summary(values, column)
        report.update(raw_cosine_to_global=None, centered_cosine_to_global=None)
        support = report["known_nonzero"]
        if support:
            local_raw = values["gradient_sum"][column]
            # Use global conditional means so the period contributions sum to the global centered gradient.
            local_centered = (local_raw - hidden_mean * values["residual"][column]
                              - residue_mean * (values["hidden_sum"][column] - support * hidden_mean))
            raw.append(local_raw)
            centered.append(local_centered)
            report.update(raw_cosine_to_global=_cosine(local_raw, gradients[0]),
                          centered_cosine_to_global=_cosine(local_centered, gradients[2]))
        reference[period] = report
    return reference, {
        "groups_with_support": len(raw),
        "raw_ratio": _ratio(raw),
        "centered_ratio": _ratio(centered),
    }


def analyze(hidden, logits, net, known, issue_ns, lead_minutes):
    """Describe F64 UP bias/weight derivatives without fitting, restoring or forwarding any model."""
    need(isinstance(lead_minutes, (tuple, list)) and tuple(lead_minutes) == LEAD_MINUTES,
         "TRAIN_UP_GRADIENT_FIVE_LEADS")
    need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64 and issue_ns.ndim == 1
         and len(issue_ns) > 0 and TRAIN_LOWER_NS <= issue_ns[0] <= issue_ns[-1] < TRAIN_UPPER_NS
         and np.all(issue_ns % TICK_NS == 0) and np.all(issue_ns[1:] > issue_ns[:-1]), "TRAIN_UP_GRADIENT_TRAIN_CLOCK")
    rows = len(issue_ns)
    shape = (rows, len(LEAD_MINUTES))
    need(all(isinstance(value, np.ndarray) and value.dtype == dtype and value.shape == expected
             for value, dtype, expected in (
                 (hidden, np.float32, (rows, HIDDEN_WIDTH)), (logits, np.float32, shape),
                 (net, np.float64, shape), (known, np.bool_, shape),
             )), "TRAIN_UP_GRADIENT_ARRAY_HEADERS")

    months = issue_ns.astype("datetime64[ns]").astype("datetime64[M]")
    breaks = (np.flatnonzero(months[1:] != months[:-1]) + 1).tolist()
    monthly = {str(months[start]): _accumulate(hidden, logits, net, known, start, stop)
               for start, stop in zip([0, *breaks], [*breaks, rows], strict=True)}
    by_year = {}
    for month, totals in monthly.items():
        by_year.setdefault(month[:4], []).append(totals)
    yearly = {year: _combine(groups) for year, groups in by_year.items()}
    total = _combine(list(monthly.values()))

    results = {}
    for column, lead in enumerate(LEAD_MINUTES):
        report, gradients = _summary(total, column)
        report.update({key: value.tolist() if value is not None else None
                       for key, value in zip(GRADIENT_KEYS, gradients, strict=True)})
        report["months"], report["monthly_cancellation"] = _period_reports(monthly, column, total, report, gradients)
        report["years"], report["yearly_cancellation"] = _period_reports(yearly, column, total, report, gradients)
        results[str(lead)] = report
    return {"rows": rows, "lead_minutes": list(LEAD_MINUTES), "saturation_probability": SATURATION_PROBABILITY,
            "normalization": "mean_over_known_nonzero_separately_per_lead",
            "centered_cancellation": "period_contributions_centered_at_global_conditional_means",
            "per_lead": results}
