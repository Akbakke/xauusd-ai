"""Synthetic TRAIN witnesses for fixed hidden, matched support and monthly AUC."""

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_centered_up_level_rank_v1 as level_rank
from gx1.audit import native_m5_price_fact_centered_up_train_head_scores_v1 as work


@pytest.fixture
def paired(monkeypatch):
    rows = 8
    monkeypatch.setattr(work, "ROWS", rows)
    start = np.array(["2021-01-04", "2021-02-01"], dtype="datetime64[ns]").astype(np.int64)
    issue = (start[:, None] + np.arange(1, 5, dtype=np.int64) * work.TICK_NS).ravel()
    axes = {"issue_ns": issue, "source_rows": np.arange(99, 99 + rows, dtype=np.int64)}
    net = np.tile(np.array([-2., 3., 0., np.nan] * 2)[:, None], (1, len(work.LEAD_MINUTES)))
    truth = {**axes, "net_change_bps": net, "net_price_known": np.isfinite(net)}
    original = np.array([1., 2., 80., -80., -2., -1., -60., 60.], dtype=np.float32)
    sci = np.tile(original[:, None], (1, len(work.LEAD_MINUTES)))
    centered = -sci
    centered[:, -1] = [3., 3., 80., -80., -3., -3., 60., -60.]
    packet = {**{key: value.copy() for key, value in axes.items()}, work.SCI_HEAD: sci, work.CENTERED_HEAD: centered}
    width = len(work.PRICE_FACT_HORIZONS)
    counts = np.zeros((width, 3), dtype=np.int64)
    counts[list(work.LEAD_COLUMNS)] = [2, 2, 2]
    stats = {"rows": rows, "fit_cutoff_ns": work.TRAIN_UPPER_NS, "SCORE_statistics": False, "TEST_rows": 0,
             **{key + "_sha256": work.digest(value) for key, value in axes.items()},
             "class_counts_down_zero_up": counts.tolist(), "known_counts": counts.sum(axis=1).tolist(),
             "prior_probability_float64": {work.PRICE_UP: [.5] * width}}
    return packet, truth, stats


def test_matched_scores_count_monthly_pairs_and_preserve_exact_ties(paired):
    packet, truth, stats = paired
    for arrays in (packet, truth):
        for array in arrays.values():
            array.flags.writeable = False
    report = work.score(packet, truth, stats)
    assert report["axis_proof"] == {"rows": 8, **{key + "_sha256": stats[key + "_sha256"] for key in work.AXES}}
    assert report["fit_calls"] == report["optimizer_updates"] == 0 and report["test_data_used"] is False
    assert report["pooled"]["support"] == {"DOWN": 10, "UP": 10, "EXACT_ZERO": 10,
                                          "UNKNOWN": 10, "comparable_pairs": 20}
    assert set(report["months"]) == {"2021-01", "2021-02"}
    pooled = report["per_lead"]["15"]["arms"]
    assert pooled[work.SCI_HEAD]["AUC"] == .75 and pooled[work.CENTERED_HEAD]["AUC"] == .25
    assert pooled[work.CENTERED_HEAD]["NLL"] > pooled[work.SCI_HEAD]["NLL"]
    assert pooled["train_prior"]["NLL"] == pytest.approx(np.log(2.))
    assert pooled["train_prior"]["Brier"] == .25
    inside = report["within_month"]
    assert inside["comparable_pairs"] == 10 and inside["time_groups"] == 2
    assert inside["per_lead"]["15"]["arms"] == {work.SCI_HEAD: 1., work.CENTERED_HEAD: 0., "train_prior": .5}
    assert inside["per_lead"]["1440"]["arms"][work.CENTERED_HEAD] == .5
    assert all(group["rows"] == 4 and group["per_lead"]["1440"]["arms"][work.CENTERED_HEAD]["AUC"] == .5
               for group in report["months"].values())


def test_exact_archived_sci005_replay_covers_grouped_per_lead_rank(paired):
    packet, truth, stats = paired
    observed = work.score(packet, truth, stats)
    net = truth["net_change_bps"]
    issue = truth["issue_ns"]
    archived = level_rank.evaluate(
        issue, net, truth["net_price_known"],
        {"sci005": packet[work.SCI_HEAD], "centered_up": packet[work.CENTERED_HEAD],
         "centered_at_sci005_level": packet[work.CENTERED_HEAD], "train_prior": np.zeros(net.shape)},
        np.full(len(work.LEAD_MINUTES), .5),
        issue.astype("datetime64[ns]").astype("datetime64[M]"),
    )
    assert work.require_sci005_replay(observed, archived) is True
    archived["within_time_group"]["per_lead"]["1440"]["arms"]["sci005"] = .5
    with pytest.raises(ValueError, match="ARCHIVED_TRAIN_MONTH_RANK"):
        work.require_sci005_replay(observed, archived)


@pytest.mark.parametrize("fault", ["shifted_axes", "wrong_class_support", "late_known", "float64_head"])
def test_training_binding_and_masks_fail_closed(paired, fault):
    packet, truth, stats = paired
    if fault == "shifted_axes":
        packet["source_rows"] += 1
        truth["source_rows"] += 1
        reason = "MATCHED_TRAIN_AXES"
    elif fault == "wrong_class_support":
        truth["net_change_bps"][0, 0] = 2.
        reason = "TRAIN_CLASS_SUPPORT"
    elif fault == "late_known":
        cutoff = work.TRAIN_UPPER_NS - work.TICK_NS
        for group in (packet, truth):
            group["issue_ns"][-1] = cutoff
        stats["issue_ns_sha256"] = work.digest(packet["issue_ns"])
        truth["net_change_bps"][-1, 0] = 1.
        truth["net_price_known"][-1, 0] = True
        reason = "PRICE_MATURITY_AND_MASK"
    else:
        packet[work.CENTERED_HEAD] = packet[work.CENTERED_HEAD].astype(np.float64)
        reason = "F32_HEAD_HEADER"
    with pytest.raises(ValueError, match="CENTERED_UP_TRAIN_HEAD_SCORE_" + reason):
        work.score(packet, truth, stats)
