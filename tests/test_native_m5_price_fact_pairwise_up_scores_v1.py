"""Synthetic matched supports, calendar pairs and archived controls for TRAIN UP."""

from copy import deepcopy

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_pairwise_up_scores_v1 as work


@pytest.fixture
def panel(monkeypatch):
    fixed = work.fixed
    rows = 12
    monkeypatch.setattr(fixed, "ROWS", rows)
    starts = np.array(["2021-01-04", "2021-02-01", "2021-03-01"], dtype="datetime64[ns]").astype(np.int64)
    issue = (starts[:, None] + np.arange(1, 5, dtype=np.int64) * fixed.TICK_NS).ravel()
    axes = {"issue_ns": issue, "source_rows": np.arange(30, 30 + rows, dtype=np.int64)}
    width = len(fixed.LEAD_MINUTES)
    net = np.tile(np.array([-1., 1., 0., np.nan, -1., 1., 0., np.nan, 1., 1., 0., np.nan])[:, None], (1, width))
    ordinary = np.tile(np.array([1., 0., 80., -80., -2., -1., -60., 60., 0., 1., 35., -35.], dtype=np.float32)[:, None],
                       (1, width))
    pairwise = ordinary.copy()
    pairwise[:2] = np.array([[-2.], [2.]], dtype=np.float32)
    pairwise[4:6, -1] = [0., 0.]
    packet = {**{key: val.copy() for key, val in axes.items()}, work.ORDINARY: ordinary, work.PAIRWISE: pairwise,
              work.SCI005: -ordinary}
    truth = {**axes, "net_change_bps": net, "net_price_known": np.isfinite(net)}
    stats_width = len(fixed.PRICE_FACT_HORIZONS)
    counts = np.zeros((stats_width, 3), dtype=np.int64)
    counts[list(fixed.LEAD_COLUMNS)] = [2, 3, 4]
    stats = {"rows": rows, "fit_cutoff_ns": fixed.TRAIN_UPPER_NS, "SCORE_statistics": False, "TEST_rows": 0,
             **{key + "_sha256": fixed.digest(val) for key, val in axes.items()},
             "class_counts_down_zero_up": counts.tolist(), "known_counts": counts.sum(axis=1).tolist(),
             "prior_probability_float64": {fixed.PRICE_UP: [.5] * stats_width}}
    return packet, truth, stats


def _archive(packet, truth, stats):
    fixed = work.fixed
    old_packet = {**{key: packet[key] for key in fixed.AXES},
                  fixed.SCI_HEAD: packet[work.SCI005], fixed.CENTERED_HEAD: packet[work.PAIRWISE]}
    return fixed.score(old_packet, truth, stats)


def test_primary_uses_same_month_pairs_and_half_ties(panel):
    packet, truth, stats = panel
    for inputs in (packet, truth):
        for array in inputs.values():
            array.flags.writeable = False
    report = work.score(packet, truth, stats)
    assert report["fit_calls"] == report["optimizer_updates"] == report["NN_forwards"] == 0
    assert report["test_data_used"] is False and report["lead_minutes"] == [5, 15, 60, 240, 1440]
    primary = report["primary"]
    assert primary["lead_minutes"] == 1440
    assert primary["arms"] == {work.ORDINARY: .5, work.PAIRWISE: .75, work.PRIOR: .5, work.SCI005: .5}
    assert primary["support"] == {"DOWN": 2, "UP": 4, "EXACT_ZERO": 3, "UNKNOWN": 3, "comparable_pairs": 8}
    assert primary["comparable_pairs"] == 2 and primary["within_month_AUC_delta"] == .25
    assert primary["month_AUC_outcomes"] == {"wins": 1, "losses": 1, "ties": 0, "undefined": 1}
    short = report["paired_controls"]["per_lead"]["5"]
    assert short["month_AUC_outcomes"] == {"wins": 1, "losses": 0, "ties": 1, "undefined": 1}
    assert short["within_month_AUC_delta"] == .5
    for arms in [report["per_lead"]["1440"]["arms"], report["months"]["2021-03"]["per_lead"]["1440"]["arms"]]:
        assert arms[work.PRIOR]["NLL"] == pytest.approx(np.log(2.)) and arms[work.PRIOR]["Brier"] == .25
    assert primary["pooled_score_deltas"]["NLL"] == (
        report["per_lead"]["1440"]["arms"][work.PAIRWISE]["NLL"] - report["per_lead"]["1440"]["arms"][work.ORDINARY]["NLL"])


def test_sci005_archived_replay_binds_prior_and_month_rank(panel):
    packet, truth, stats = panel
    archived = _archive(packet, truth, stats)
    result = work.score(packet, truth, stats, archived_train=archived)
    assert result["archived_sci005_scores_exact"] is True
    broken = deepcopy(archived)
    broken["within_month"]["per_lead"]["1440"]["arms"][work.fixed.SCI_HEAD] = 0.
    with pytest.raises(ValueError, match="ARCHIVED_TRAIN_MONTH_RANK"):
        work.score(packet, truth, stats, archived_train=broken)
    packet.pop(work.SCI005)
    no_sci = work.score(packet, truth, stats)
    assert no_sci["archived_sci005_scores_exact"] is False and work.SCI005 not in no_sci["primary"]["arms"]
    with pytest.raises(ValueError, match="ARCHIVED_REPLAY_REQUIRES_SCI005_ARM"):
        work.score(packet, truth, stats, archived_train=archived)


@pytest.mark.parametrize("fault", ["wrong_axis", "changed_support", "nonfinite_sci005"])
def test_unmatched_forecast_or_truth_is_rejected(panel, fault):
    packet, truth, stats = panel
    if fault == "wrong_axis":
        packet["issue_ns"][0] += work.fixed.TICK_NS
        reason = "MATCHED_TRAIN_AXES"
    elif fault == "changed_support":
        truth["net_change_bps"][0, -1] = 0.
        reason = "TRAIN_CLASS_SUPPORT"
    else:
        packet[work.SCI005][0, 0] = np.nan
        reason = "F32_SCI005_LOGIT_HEADER"
    with pytest.raises(ValueError, match=reason):
        work.score(packet, truth, stats)
