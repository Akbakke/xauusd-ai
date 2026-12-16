"""Paired TRAIN side scores for the two frozen heads on SCI005 hidden rows."""

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_price_fact_centered_up_june_scores_v1 as scores
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import digest
from gx1.audit.native_m5_price_fact_persistence_v1 import LEAD_COLUMNS, LEAD_MINUTES
from gx1.audit.native_m5_price_fact_train_up_gradient_v1 import TRAIN_LOWER_NS
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS, PRICE_FACT_LOGIT_KEYS, TICK_NS


ROWS = 354_550
AXES = ("issue_ns", "source_rows")
SCI_HEAD = "sci_head_sci_hidden"
CENTERED_HEAD = "centered_head_sci_hidden"
PACKET_KEYS = (*AXES, SCI_HEAD, CENTERED_HEAD)
TRUTH_KEYS = (*AXES, "net_change_bps", "net_price_known")
PRICE_UP = PRICE_FACT_LOGIT_KEYS[1]


def _need(ok, reason):
    if not ok:
        raise ValueError("CENTERED_UP_TRAIN_HEAD_SCORE_" + reason)


def _header(value, shape, dtype, reason):
    _need(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype, reason)


def _validate(packet, truth, fit_statistics):
    _need(set(packet) == set(PACKET_KEYS) and set(truth) == set(TRUTH_KEYS), "COMPACT_INVENTORY")
    _need(fit_statistics["rows"] == ROWS and fit_statistics["fit_cutoff_ns"] == TRAIN_UPPER_NS
          and fit_statistics["SCORE_statistics"] is False and fit_statistics["TEST_rows"] == 0,
          "FIXED_TRAIN_STATISTICS")
    axis_proof = {"rows": ROWS}
    for key in AXES:
        for value in (packet[key], truth[key]):
            _header(value, (ROWS,), np.int64, "AXIS_HEADER")
        sha = digest(packet[key])
        _need(np.array_equal(packet[key], truth[key]) and sha == fit_statistics[key + "_sha256"],
              "MATCHED_TRAIN_AXES")
        axis_proof[key + "_sha256"] = sha
    issue, source = (packet[key] for key in AXES)
    _need(np.all((issue >= TRAIN_LOWER_NS) & (issue < TRAIN_UPPER_NS)) and np.all(issue % TICK_NS == 0)
          and np.all(issue[1:] > issue[:-1]) and np.all(source >= 0) and np.all(source[1:] > source[:-1]),
          "TRAIN_CLOCK_AND_SOURCE")

    shape = (ROWS, len(LEAD_MINUTES))
    for arm in (SCI_HEAD, CENTERED_HEAD):
        _header(packet[arm], shape, np.float32, "F32_HEAD_HEADER")
        _need(np.isfinite(packet[arm]).all(), "FINITE_HEAD_LOGITS")
    net, known = truth["net_change_bps"], truth["net_price_known"]
    _header(net, shape, np.float64, "RAW_BPS_HEADER")
    _header(known, shape, np.bool_, "PRICE_KNOWN_HEADER")
    endpoints = issue[:, None] + np.asarray(LEAD_MINUTES, dtype=np.int64) * 60_000_000_000
    _need(np.isfinite(net[known]).all() and np.isnan(net[~known]).all()
          and not np.any(known & (endpoints >= TRAIN_UPPER_NS)), "PRICE_MATURITY_AND_MASK")

    classes = np.asarray(fit_statistics["class_counts_down_zero_up"])
    counts = np.asarray(fit_statistics["known_counts"])
    width = len(PRICE_FACT_HORIZONS)
    _need(classes.shape == (width, 3) and counts.shape == (width,)
          and classes.dtype.kind in "iu" and counts.dtype.kind in "iu", "TRAIN_CLASS_SUPPORT_HEADER")
    observed = np.column_stack([(known & mask).sum(axis=0) for mask in (net < 0., net == 0., net > 0.)])
    columns = list(LEAD_COLUMNS)
    _need(np.array_equal(observed, classes[columns]) and np.array_equal(known.sum(axis=0), counts[columns]),
          "TRAIN_CLASS_SUPPORT")
    priors = scores._prior(fit_statistics, PRICE_UP, (width,))[columns]
    return net, known, axis_proof, priors


def _panel(net, known, arms, priors, take):
    per_lead = {
        str(lead): scores._lead_cell(net[take, index], known[take, index],
                                     {name: values[take, index] for name, values in arms.items()}, priors[index])
        for index, lead in enumerate(LEAD_MINUTES)
    }
    return {"per_lead": per_lead, "pooled": scores._pool_conditional(list(per_lead.values()))}


def _rank_view(panel):
    return {"comparable_pairs": panel["support"]["comparable_pairs"],
            "arms": {name: cell["AUC"] for name, cell in panel["arms"].items()}}


def score(packet, truth, fit_statistics):
    """Measure both frozen heads on the exact shared known-nonzero TRAIN support."""
    net, known, axis_proof, priors = _validate(packet, truth, fit_statistics)
    arms = {SCI_HEAD: packet[SCI_HEAD], CENTERED_HEAD: packet[CENTERED_HEAD],
            "train_prior": np.broadcast_to(logit(priors), net.shape)}
    full = _panel(net, known, arms, priors, slice(None))
    months = packet["issue_ns"].astype("datetime64[ns]").astype("datetime64[M]")
    boundaries = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(months)]
    by_month = {
        str(months[left]): {"rows": int(right - left), **_panel(net, known, arms, priors, slice(left, right))}
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    }
    grouped = {lead: scores._pool_conditional([month["per_lead"][lead] for month in by_month.values()])
               for lead in full["per_lead"]}
    within_month = {**_rank_view(scores._pool_conditional(list(grouped.values()))),
                    "per_lead": {lead: _rank_view(cell) for lead, cell in grouped.items()},
                    "time_groups": len(by_month)}
    return {"rows": ROWS, "lead_minutes": list(LEAD_MINUTES), "axis_proof": axis_proof,
            **full, "months": by_month, "within_month": within_month,
            "fit_calls": 0, "optimizer_updates": 0, "test_data_used": False}


def require_sci005_replay(report, archived_train):
    """Require exact SCI005 and frozen-prior support and scores from the level/rank archive."""
    _need(set(report["per_lead"]) == set(archived_train["per_lead"]), "ARCHIVED_TRAIN_LEADS")
    names = ((SCI_HEAD, "sci005"), ("train_prior", "train_prior"))
    pairs = [(report["pooled"], archived_train["pooled"])]
    pairs.extend((cell, archived_train["per_lead"][lead]) for lead, cell in report["per_lead"].items())
    for actual, expected in pairs:
        _need(actual["support"] == expected["support"] and all(
            actual["arms"][new] == expected["arms"][old] for new, old in names), "ARCHIVED_TRAIN_SCORES")
    actual, expected = report["within_month"], archived_train["within_time_group"]
    _need(actual["time_groups"] == expected["time_groups"] and set(actual["per_lead"]) == set(expected["per_lead"]),
          "ARCHIVED_TRAIN_MONTHS")
    pairs = [(actual, expected)]
    pairs.extend((cell, expected["per_lead"][lead]) for lead, cell in actual["per_lead"].items())
    for actual, expected in pairs:
        _need(actual["comparable_pairs"] == expected["comparable_pairs"] and all(
            actual["arms"][new] == expected["arms"][old] for new, old in names), "ARCHIVED_TRAIN_MONTH_RANK")
    return True
