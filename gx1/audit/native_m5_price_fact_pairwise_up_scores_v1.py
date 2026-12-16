"""Paired TRAIN scores for ordinary and pairwise UP on frozen SCI005 inputs."""

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_price_fact_centered_up_june_scores_v1 as grouped
from gx1.audit import native_m5_price_fact_centered_up_train_head_scores_v1 as fixed

ORDINARY = "ordinary"
PAIRWISE = "pairwise"
SCI005 = "sci005"
PRIOR = "train_prior"
PRIMARY_LEAD = 1440


def _need(ok, reason):
    if not ok:
        raise ValueError("PAIRWISE_UP_TRAIN_SCORE_" + reason)


def _difference(first, second):
    return first - second if first is not None and second is not None else None


def _score_deltas(arms):
    return {key: _difference(arms[PAIRWISE][key], arms[ORDINARY][key]) for key in ("AUC", "NLL", "Brier")}


def _month_outcomes(months, lead):
    outcomes = dict.fromkeys(("wins", "losses", "ties", "undefined"), 0)
    for month in months.values():
        arms = month["per_lead"][lead]["arms"]
        difference = _difference(arms[PAIRWISE]["AUC"], arms[ORDINARY]["AUC"])
        if difference is None:
            outcomes["undefined"] += 1
        elif difference > 0:
            outcomes["wins"] += 1
        elif difference < 0:
            outcomes["losses"] += 1
        else:
            outcomes["ties"] += 1
    return outcomes


def _require_archived_replay(report, archived_train):
    def replay_arms(cell, source_name, destination_name):
        arms = cell["arms"]
        return {**cell, "arms": {destination_name: arms[source_name], PRIOR: arms[PRIOR]}}

    def replay_view(source, source_name, destination_name):
        within_month = source["within_month"]
        return {
            "pooled": replay_arms(source["pooled"], source_name, destination_name),
            "per_lead": {lead: replay_arms(cell, source_name, destination_name)
                         for lead, cell in source["per_lead"].items()},
            "within_month": {**replay_arms(within_month, source_name, destination_name), "per_lead": {
                lead: replay_arms(cell, source_name, destination_name)
                for lead, cell in within_month["per_lead"].items()}},
        }

    observed = replay_view(report, SCI005, fixed.SCI_HEAD)
    archived = replay_view(archived_train, fixed.SCI_HEAD, SCI005)
    archived["within_time_group"] = archived.pop("within_month")
    return fixed.require_sci005_replay(observed, archived)


def score(packet, truth, fit_statistics, *, archived_train=None):
    """Score prebound F32 arms on identical price-known nonzero rows and UTC months."""
    required = {*fixed.AXES, ORDINARY, PAIRWISE}
    _need(set(packet) in (required, required | {SCI005}), "COMPACT_FORECAST_INVENTORY")
    _need(archived_train is None or SCI005 in packet, "ARCHIVED_REPLAY_REQUIRES_SCI005_ARM")
    validated_packet = {**{key: packet[key] for key in fixed.AXES},
                        fixed.SCI_HEAD: packet[ORDINARY], fixed.CENTERED_HEAD: packet[PAIRWISE]}
    net, known, axis_proof, priors = fixed._validate(validated_packet, truth, fit_statistics)
    arms = {ORDINARY: packet[ORDINARY], PAIRWISE: packet[PAIRWISE], PRIOR: np.broadcast_to(logit(priors), net.shape)}
    if SCI005 in packet:
        sci005 = packet[SCI005]
        _need(isinstance(sci005, np.ndarray) and sci005.dtype == np.float32 and sci005.shape == net.shape
              and np.isfinite(sci005).all(), "F32_SCI005_LOGIT_HEADER")
        arms[SCI005] = sci005

    full = fixed._panel(net, known, arms, priors, slice(None))
    month_ids = packet["issue_ns"].astype("datetime64[ns]").astype("datetime64[M]")
    boundaries = np.r_[0, np.flatnonzero(month_ids[1:] != month_ids[:-1]) + 1, len(month_ids)]
    months = {
        str(month_ids[left]): {"rows": int(right - left), **fixed._panel(net, known, arms, priors, slice(left, right))}
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    }
    per_lead = {lead: grouped._pool_conditional([month["per_lead"][lead] for month in months.values()])
                for lead in full["per_lead"]}
    within_month = {
        **fixed._rank_view(grouped._pool_conditional(list(per_lead.values()))),
        "per_lead": {lead: fixed._rank_view(cell) for lead, cell in per_lead.items()},
        "time_groups": len(months),
    }
    controls = {}
    for lead, cell in within_month["per_lead"].items():
        ranking = cell["arms"]
        controls[lead] = {
            "within_month_AUC_delta": _difference(ranking[PAIRWISE], ranking[ORDINARY]),
            "pooled_score_deltas": _score_deltas(full["per_lead"][lead]["arms"]),
            "month_AUC_outcomes": _month_outcomes(months, lead),
        }
    primary_key = str(PRIMARY_LEAD)
    report = {
        "rows": len(net), "lead_minutes": list(fixed.LEAD_MINUTES), "axis_proof": axis_proof,
        **full, "months": months, "within_month": within_month,
        "primary": {"lead_minutes": PRIMARY_LEAD, "metric": "within_TRAIN_month_pair_weighted_AUC",
                    **within_month["per_lead"][primary_key],
                    "support": full["per_lead"][primary_key]["support"], **controls[primary_key]},
        "paired_controls": {"contrast": "pairwise_minus_ordinary", "per_lead": controls,
                            "pooled_score_deltas": _score_deltas(full["pooled"]["arms"])},
        "fit_calls": 0, "NN_forwards": 0, "optimizer_updates": 0, "test_data_used": False,
    }
    report["archived_sci005_scores_exact"] = archived_train is not None and _require_archived_replay(report, archived_train)
    return report
