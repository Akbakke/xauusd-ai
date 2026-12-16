"""Paired AUCs for the four frozen UP-head and hidden-representation crosses."""

from math import fsum

import numpy as np

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import digest, exact_auc
from gx1.audit.native_m5_price_fact_frozen_side_readout_work_v1 import WEEK_LENGTH, WEEK_START
from gx1.audit.native_m5_price_fact_persistence_v1 import LEAD_COLUMNS, LEAD_MINUTES
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS, TICK_NS


ROWS = june.REGISTERED_ROWS
AXES = ("issue_ns", "source_rows")
BASELINE, HEAD_ONLY, HIDDEN_ONLY, CANDIDATE = ARMS = (
    "sci_head_sci_hidden", "centered_head_sci_hidden",
    "sci_head_centered_hidden", "centered_head_centered_hidden",
)
PACKET_KEYS = (*AXES, *ARMS)
TRUTH_KEYS = (*AXES, "net_change_bps", "net_price_known")
PRIMARY_LEAD = 1440
PRIMARY_SUPPORT = "within_week_equal_persistence_score"


def _need(ok, reason):
    if not ok:
        raise ValueError("CENTERED_UP_CROSS_SCORE_" + reason)


def _array(values, shape, dtype, reason):
    _need(isinstance(values, np.ndarray) and values.shape == shape and values.dtype == dtype, reason)
    return values


def _validated(packet, truth, persistence):
    _need(set(packet) == set(PACKET_KEYS) and set(TRUTH_KEYS) <= set(truth), "EXACT_INVENTORY")
    issue, source = (_array(packet[key], (ROWS,), np.int64, "FORECAST_AXIS_HEADER") for key in AXES)
    _need(np.all((issue >= june.LOWER_NS) & (issue < june.UPPER_NS))
          and np.all(issue % TICK_NS == 0) and np.all(issue[1:] > issue[:-1])
          and np.all(source >= 0) and np.all(source[1:] > source[:-1]), "JUNE_AXES")
    for key in AXES:
        aligned = _array(truth[key], (ROWS,), np.int64, "TRUTH_AXIS_HEADER")
        _need(np.array_equal(packet[key], aligned), "MATCHED_AXES")

    small = (ROWS, len(LEAD_MINUTES))
    for values in (*[packet[arm] for arm in ARMS], persistence):
        array = _array(values, small, np.float32, "F32_LOGITS")
        _need(np.isfinite(array).all(), "FINITE_LOGITS")

    full = (ROWS, len(PRICE_FACT_HORIZONS))
    net = _array(truth["net_change_bps"], full, np.float64, "PRICE_TRUTH_HEADER")[:, LEAD_COLUMNS]
    known = _array(truth["net_price_known"], full, np.bool_, "PRICE_KNOWN_HEADER")[:, LEAD_COLUMNS]
    deadline = issue[:, None] + np.asarray(LEAD_MINUTES, dtype=np.int64) * 60_000_000_000
    _need(np.isfinite(net[known]).all() and np.isnan(net[~known]).all()
          and not np.any(known & (deadline >= june.UPPER_NS)), "PRICE_TRUTH_MATURITY_AND_MASK")
    return issue, net, known


def _rank(labels, scores, groups):
    pairs = 0
    concordance = {arm: [] for arm in ARMS}
    for take in groups:
        selected = labels[take]
        positive = int(selected.sum())
        comparable = positive * (len(selected) - positive)
        if comparable:
            pairs += comparable
            for arm, values in scores.items():
                concordance[arm].append(comparable * exact_auc(values[take], selected))
    return {"comparable_pairs": pairs,
            "arms": {arm: fsum(values) / pairs if pairs else None for arm, values in concordance.items()}}


def _lead_scores(net, known, logits, persistence, weeks):
    valid = known & (net != 0.0)
    labels = net[valid] > 0.0
    positive = int(labels.sum())
    observed_weeks = weeks[valid]
    membership = [observed_weeks == week for week in np.unique(observed_weeks)]
    score_values = persistence[valid]
    strata = np.unique(score_values)
    by_week_and_score = (week & (score_values == value) for week in membership for value in strata)
    scores = {arm: values[valid] for arm, values in logits.items()}
    return {
        "support": {"DOWN": len(labels) - positive, "UP": positive,
                    "EXACT_ZERO": int(known.sum()) - len(labels), "UNKNOWN": len(known) - int(known.sum())},
        "pooled": _rank(labels, scores, (slice(None),)),
        "within_week": _rank(labels, scores, membership),
        PRIMARY_SUPPORT: _rank(labels, scores, by_week_and_score),
    }


def _contrasts(rank):
    scores = rank["arms"]

    def difference(left, right):
        return scores[left] - scores[right] if rank["comparable_pairs"] else None

    head_sci = difference(HEAD_ONLY, BASELINE)
    head_centered = difference(CANDIDATE, HIDDEN_ONLY)
    return {
        "head_change_on_sci_hidden": head_sci,
        "head_change_on_centered_hidden": head_centered,
        "hidden_change_under_sci_head": difference(HIDDEN_ONLY, BASELINE),
        "hidden_change_under_centered_head": difference(CANDIDATE, HEAD_ONLY),
        "interaction": head_centered - head_sci if rank["comparable_pairs"] else None,
        "centered_minus_sci": difference(CANDIDATE, BASELINE),
    }


def score(packet, truth, persistence):
    """Score the same realized OPP/NED pairs for all four presealed arms."""
    issue, net, known = _validated(packet, truth, persistence)
    days = issue.astype("datetime64[ns]").astype("datetime64[D]")
    weeks = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    per_lead = {
        str(lead): _lead_scores(net[:, column], known[:, column], {arm: packet[arm][:, column] for arm in ARMS},
                               persistence[:, column], weeks)
        for column, lead in enumerate(LEAD_MINUTES)
    }
    primary = per_lead[str(PRIMARY_LEAD)][PRIMARY_SUPPORT]
    return {
        "rows": ROWS, "lead_minutes": list(LEAD_MINUTES),
        "axis_proof": {"rows": ROWS, **{key + "_sha256": digest(packet[key]) for key in AXES}},
        "per_lead": per_lead,
        "primary": {"lead_minutes": PRIMARY_LEAD, "support": PRIMARY_SUPPORT, **primary,
                    "contrasts": _contrasts(primary)},
        "reused_development_only": True, "test_data_used": False, "fit_calls": 0, "optimizer_updates": 0,
    }
