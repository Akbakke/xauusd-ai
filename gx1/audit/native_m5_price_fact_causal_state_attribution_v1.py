"""Decompose sealed Jan–May raw-price side ranking by causal backward state."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_later_score_work_v1 as score_work
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


ARMS = ("original", "prior_readout", "offset_readout", "persistence")
STATE_ORDER = score_work.persistence.STATE_ORDER
METADATA = ("score_metadata", "forecast_headers", "reference")
need = score_work.scores.need


def _pair_counts(logits, labels):
    up = int(labels.sum())
    down = len(labels) - up
    if not up or not down:
        return 0, 0, 0
    order = np.argsort(logits, kind="stable")
    ordered_logits = logits[order]
    starts = np.r_[0, np.flatnonzero(ordered_logits[1:] != ordered_logits[:-1]) + 1]
    up_at_value = np.add.reduceat(labels[order].astype(np.int64), starts)
    down_at_value = np.diff(np.r_[starts, len(labels)]) - up_at_value
    down_below = np.cumsum(down_at_value) - down_at_value
    return up * down, int(up_at_value @ down_below), int(up_at_value @ down_at_value)


def _cell(counts):
    pairs, concordant, ties = counts
    return {"pairs": pairs, "concordant": concordant, "ties": ties,
            "discordant": pairs - concordant - ties,
            "UP_AUC": (2 * concordant + ties) / (2 * pairs) if pairs else None}


def _decompose(logits, labels, state):
    pooled = _pair_counts(logits, labels)
    parts = []
    support = []
    for code in range(len(STATE_ORDER)):
        keep = state == code
        local = labels[keep]
        parts.append(_pair_counts(logits[keep], local))
        up = int(local.sum())
        support.append([len(local) - up, up])
    within = tuple(sum(column) for column in zip(*parts, strict=True))
    between = tuple(all_count - local_count for all_count, local_count in zip(pooled, within, strict=True))
    return (pooled, within, between), parts, support


def pair_decomposition(up_logits, labels_up, backward_side):
    """Count exact concordant, tied and discordant DOWN/UP pairs by state equality."""
    need(all(isinstance(value, np.ndarray) and value.ndim == 1
             for value in (up_logits, labels_up, backward_side))
         and up_logits.shape == labels_up.shape == backward_side.shape
         and up_logits.dtype.kind == "f" and np.isfinite(up_logits).all()
         and labels_up.dtype == np.bool_ and backward_side.dtype.kind in "iu"
         and np.all((backward_side >= 0) & (backward_side < len(STATE_ORDER))), "CAUSAL_STATE_PAIR_INPUTS")
    cells, parts, support = _decompose(up_logits, labels_up, backward_side)
    up = int(labels_up.sum())
    return {
        "actual_DOWN_UP": [len(labels_up) - up, up],
        **{key: _cell(counts) for key, counts in zip(("pooled", "within_state", "between_state"), cells, strict=True)},
        "by_state": {name: {"actual_DOWN_UP": counts, **_cell(cell)}
                     for name, cell, counts in zip(STATE_ORDER, parts, support, strict=True)},
    }


def _within_period(logits, labels, state, period):
    boundaries = np.r_[0, np.flatnonzero(period[1:] != period[:-1]) + 1, len(period)]
    buckets = []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        part = slice(left, right)
        cells, _, _ = _decompose(logits[part], labels[part], state[part])
        buckets.append(cells)
    summed = (tuple(sum(column) for column in zip(*group, strict=True)) for group in zip(*buckets, strict=True))
    return {key: _cell(counts) for key, counts in zip(("pooled", "within_state", "between_state"), summed, strict=True)}


def _metadata(metadata):
    need(set(metadata) == set(METADATA), "CAUSAL_STATE_METADATA")
    prepared = score_work._metadata(metadata["score_metadata"])
    reference = metadata["reference"]
    need(reference["axis_proof"] == prepared["capture_axis"] and reference["rows"] == score_work.ROWS
         and reference["lead_minutes"] == list(score_work.LEAD_MINUTES)
         and reference["reused_development_only"] is True and reference["test_data_used"] is False
         and reference["fit_calls"] == reference["optimizer_updates"] == 0,
         "CAUSAL_STATE_CONSUMED_SCORE_AXIS")
    heads = metadata["forecast_headers"]
    matrix_shape = (score_work.ROWS, len(score_work.LEAD_MINUTES))
    need(set(heads) == set(score_work.FORECAST_KEYS)
         and all(heads[key] == prepared["causal_headers"][key] for key in score_work.persistence.PROJECTED_KEYS)
         and all(score_work._header(heads[key], matrix_shape, "<f4")
                 for key in (score_work.NONZERO, *score_work.UP_ARMS.values()))
         and all(score_work._header(heads[key], (len(score_work.LEAD_MINUTES),), "<f8")
                 for key in score_work.PRIOR_KEYS), "CAUSAL_STATE_SEALED_FORECAST_HEADERS")
    for name in ARMS:
        leads = reference["pooled"][name]["per_lead"]
        need(set(leads) == {str(lead) for lead in score_work.LEAD_MINUTES}
             and all(type(lead["known"]) is int and 0 <= lead["known"] <= score_work.ROWS
                     and type(lead["pairs"]) is int and 0 <= lead["pairs"] <= lead["known"] ** 2 // 4
                     and (lead["UP_AUC"] is None if not lead["pairs"] else
                          isinstance(lead["UP_AUC"], float) and 0 <= lead["UP_AUC"] <= 1)
                     for lead in leads.values()), "CAUSAL_STATE_CONSUMED_SCORE_SUPPORT")
    return prepared


def _forecast_binding(binding):
    targets._ref(binding)
    need(Path(binding["path"]).suffix == ".npz", "CAUSAL_STATE_FORECAST_ARCHIVE")


def prepare(inputs, metadata):
    """Check phase roles and source receipts without opening either binary input."""
    need(set(inputs) == {"forecast", "native_close"}, "CAUSAL_STATE_INPUT_ROLES")
    prepared = _metadata(metadata)
    _forecast_binding(inputs["forecast"])
    score_work._bindings({"native_close": inputs["native_close"]}, score_work.SCORE_INPUTS, prepared)
    return prepared


def prepare_forecast(forecast_binding, metadata):
    """Open only the binary forecast already sealed by the consumed paired SCORE."""
    _forecast_binding(forecast_binding)
    prepared = _metadata(metadata)
    forecasts = decode_selected(forecast_binding, metadata["forecast_headers"], score_work.FORECAST_KEYS)
    score_work._verify_forecast(forecasts, prepared)
    return forecasts


def _lead_attribution(truth, forecasts, reference):
    days = truth["issue_ns"].astype("datetime64[ns]").astype("datetime64[D]")
    month = days.astype("datetime64[M]")
    weekly = score_work.readout_work
    monday = weekly.WEEK_START + ((days - weekly.WEEK_START) // weekly.WEEK_LENGTH) * weekly.WEEK_LENGTH
    month_weeks = np.char.add(np.char.add(month.astype(str), "/"), monday.astype(str))
    result = {}
    for column, lead in enumerate(score_work.LEAD_MINUTES):
        known = truth["net_price_known"][:, column]
        net = truth["net_change_bps"][:, column]
        side = known & (net != 0)
        labels = net[side] > 0
        state = forecasts["backward_side"][side, column]
        local_months, local_weeks = month[side], month_weeks[side]
        known_count = int(known.sum())
        zero_count = known_count - len(labels)
        actual_up = int(labels.sum())
        arms = {}
        for name in ARMS:
            logits = forecasts[score_work.UP_ARMS[name]][side, column]
            measured = pair_decomposition(logits, labels, state)
            expected = reference["pooled"][name]["per_lead"][str(lead)]
            need(expected["known"] == known_count and expected["pairs"] == measured["pooled"]["pairs"]
                 and expected["UP_AUC"] == measured["pooled"]["UP_AUC"], "CAUSAL_STATE_REPRODUCE_CONSUMED_SCORE")
            arms[name] = {**measured, "within_month": _within_period(logits, labels, state, local_months),
                          "within_month_week": _within_period(logits, labels, state, local_weeks)}
        result[str(lead)] = {
            "known": known_count, "forward_UNKNOWN": len(known) - known_count, "forward_EXACT_ZERO": zero_count,
            "actual_DOWN_ZERO_UP": [len(labels) - actual_up, zero_count, actual_up], "arms": arms,
        }
    return result


def attribute(native_close_binding, metadata, forecasts):
    """Open the sole V3 outcome role after caller verification of the forecast phase."""
    prepared = _metadata(metadata)
    score_work._bindings({"native_close": native_close_binding}, score_work.SCORE_INPUTS, prepared)
    axis = score_work._verify_forecast(forecasts, prepared)
    need(all(score_work._digest(forecasts[key]) == metadata["forecast_headers"][key]["sha256"]
             for key in score_work.FORECAST_KEYS), "CAUSAL_STATE_FORECAST_ARRAY_PARITY")
    issue = forecasts["issue_ns"]
    last_endpoint = int(issue[-1]) + int(score_work.LEAD_NS[-1])
    clock, row, close, proof = score_work.causal.load_v3_close(native_close_binding, prepared["native"],
                                                             through_ns=last_endpoint)
    projected = score_work.persistence.project_backward_states(clock, row, close, issue,
                                                                source_upper_ns=score_work.later.UPPER_NS)
    need(all(score_work._digest(projected[key]) == score_work._digest(forecasts[key])
             for key in score_work.persistence.PROJECTED_KEYS), "CAUSAL_STATE_V3_BACKWARD_AND_AXIS_PARITY")
    truth = score_work.project_truth(clock, row, close, issue, source_upper_ns=score_work.later.UPPER_NS)
    return {
        "rows": len(issue), "axis_proof": axis, "native_prefix": proof,
        "lead_minutes": list(score_work.LEAD_MINUTES), "backward_state_order": list(STATE_ORDER),
        "leads": _lead_attribution(truth, forecasts, metadata["reference"]),
        "reproduced_consumed_score_per_lead": True, "fit_calls": 0, "optimizer_updates": 0,
        "changed_candidates": False, "test_data_used": False, "reused_development_only": True,
    }
