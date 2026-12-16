"""Synthetic June pair support, unchanged references and calendar sensitivity."""

from copy import deepcopy

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_centered_up_level_rank_v1 as level_rank
from gx1.audit import native_m5_price_fact_pairwise_up_june_scores_v1 as work


@pytest.fixture
def june_panel(monkeypatch):
    rows = 12
    monkeypatch.setattr(work, "ROWS", rows)
    starts = np.array(["2026-06-01", "2026-06-08", "2026-06-15"], dtype="datetime64[ns]").astype(np.int64)
    issue = (starts[:, None] + np.arange(1, 5, dtype=np.int64) * work.cross.TICK_NS).ravel()
    axes = {"issue_ns": issue, "source_rows": np.arange(30, 30 + rows, dtype=np.int64)}
    nlee = len(work.LEADS)
    values = np.tile(np.array([-1., 1., 0., np.nan, -1., 1., 0., np.nan, 1., 1., 0., np.nan])[:, None], (1, nlee))
    width = len(work.matched.PRICE_LEADS)
    net = np.full((rows, width), np.nan)
    net[:, work.COLUMNS] = values
    truth = {**axes, "net_change_bps": net, "net_price_known": np.isfinite(net)}
    ordinary = np.tile(np.array([0., 1., 80., -80., -1., 1., -60., 60., 0., 1., 35., -35.], dtype=np.float32)[:, None],
                       (1, nlee))
    pairwise = ordinary.copy()
    pairwise[:2, -1] = [-2., 2.]
    pairwise[4:6, -1] = [2., -2.]
    persistence = ordinary.copy()
    persistence[:2, -1] = [1., -1.]
    persistence[4:6, -1] = [0., 0.]
    packet = {**{key: val.copy() for key, val in axes.items()}, work.ORDINARY: ordinary, work.PAIRWISE: pairwise,
              work.SCI005: ordinary.copy()}
    stats = {"fit_cutoff_ns": work.cross.june.TRAIN_UPPER_NS,
             "prior_probability_float64": {work.matched.price.UP: [.5] * width}}
    archives = {work.SCI005: packet[work.SCI005], work.PERSISTENCE: persistence, work.PRIOR: np.zeros_like(ordinary)}
    q = {
        timeframe: {"native": {"support": {"ACTIVE": 9 if timeframe == "D1" else 8,
                                            "QUIET": 0 if timeframe == "D1" else 1, "UNKNOWN": 3, "known": 9},
                              "arms": {work.SCI005: {"AUC": None if timeframe == "D1" else .5},
                                       work.PRIOR: {"AUC": None if timeframe == "D1" else .5},
                                       "centered_up": {"AUC": .8}}}}
        for timeframe in work.matched.quiet.TIMEFRAMES
    }
    historical = {"rows": rows, "lead_minutes": list(work.LEADS), "historical_reference_replay_exact": True,
                  "test_data_used": False, "reused_development_only": True,
                  "axis_proof": {"rows": rows, **{key + "_sha256": work.cross.digest(val) for key, val in axes.items()}},
                  "conditional_side": work.matched._conditional(truth, archives, np.full(width, .5)), "QUIET": q}
    equal = level_rank._same_persistence_score(axes["issue_ns"], values, np.isfinite(values),
                                               {"centered_up": ordinary, "sci005": packet[work.SCI005]}, persistence)
    return packet, truth, persistence, stats, historical, equal


def _score(panel):
    packet, truth, persistence, stats, historical, equal = panel
    return work.score(packet, truth, persistence, fit_statistics=stats, archived_june=historical,
                      archived_equal_persistence=equal)


def test_same_week_primary_and_fixed_first_week_sensitivity(june_panel):
    for arrays in june_panel[:2]:
        for array in arrays.values():
            array.flags.writeable = False
    report = _score(june_panel)
    primary = report["primary"]
    assert primary["lead_minutes"] == 1440 and primary["comparable_pairs"] == 2
    assert primary["pairwise_minus_persistence"] == .25
    assert primary["arms"][work.PAIRWISE] == .5 and primary["arms"][work.PERSISTENCE] == .25
    assert primary["support"] == {"DOWN": 2, "UP": 4, "EXACT_ZERO": 3, "UNKNOWN": 3, "comparable_pairs": 8}
    assert report["week_AUC_outcomes_vs_persistence"]["1440"] == {"wins": 1, "losses": 1, "ties": 0, "undefined": 1}
    sensitivity = report["without_first_UTC_week"]
    assert sensitivity["excluded_week"] == "2026-06-01" and sensitivity["weeks_remaining"] == 2
    assert sensitivity["per_lead"]["1440"]["comparable_pairs"] == 1
    assert sensitivity["per_lead"]["1440"]["arms"][work.PAIRWISE] == 0.
    assert sensitivity["per_lead"]["1440"]["arms"][work.PERSISTENCE] == .5
    equal = report["within_week_equal_persistence_score"]["1440"]
    assert equal["comparable_pairs"] == 1 and equal["arms"][work.PERSISTENCE] == .5
    assert equal["arms"][work.SCI005] == 1. and equal["arms"][work.PAIRWISE] == 0.


def test_directional_proper_scores_and_archived_quiet_use_separate_support(june_panel):
    report = _score(june_panel)
    assert report["historical_reference_replay_exact"] is report["historical_equal_persistence_replay_exact"] is True
    assert report["fit_calls"] == report["optimizer_updates"] == report["NN_forwards"] == 0
    assert report["test_data_used"] is False
    directional = report["directional_proper_scores"]["1440"]
    assert directional["DOWN"]["rows"] == 2 and directional["UP"]["rows"] == 4
    for key in ("NLL", "Brier"):
        pooled = sum(directional[side]["rows"] * directional[side]["arms"][work.PAIRWISE][key]
                     for side in ("DOWN", "UP")) / 6
        assert pooled == pytest.approx(report["conditional_side"]["per_lead"]["1440"]["arms"][work.PAIRWISE][key])
    d1 = report["QUIET"]["D1"]["native"]
    assert report["QUIET_report_is_archived_baseline_only"] is True
    assert d1["support"]["QUIET"] == 0 and d1["arms"] == {work.SCI005: {"AUC": None}, work.PRIOR: {"AUC": None}}


@pytest.mark.parametrize("fault", ["wrong_axis", "late_known", "archived_week", "archived_equal"])
def test_changed_axis_future_mask_or_historical_baseline_is_rejected(june_panel, fault):
    packet, truth, persistence, stats, historical, equal = june_panel
    historical, equal = deepcopy(historical), deepcopy(equal)
    if fault == "wrong_axis":
        truth["source_rows"][0] += 1
        reason = "MATCHED_JUNE_AXES"
    elif fault == "late_known":
        for payload in (packet, truth):
            payload["issue_ns"][-1] = work.cross.june.UPPER_NS - work.cross.TICK_NS
        truth["net_change_bps"][-1, work.COLUMNS[-1]] = 1.
        truth["net_price_known"][-1, work.COLUMNS[-1]] = True
        reason = "PRICE_TRUTH_MATURITY_AND_MASK"
    elif fault == "archived_week":
        historical["conditional_side"]["weeks"]["2026-06-01"]["per_lead"]["1440"]["arms"][work.SCI005]["NLL"] += .1
        reason = "EXACT_POOLED_LEAD_AND_WEEK_BASELINES"
    else:
        equal["1440"]["comparable_pairs"] += 1
        reason = "EXACT_ARCHIVED_EQUAL_PERSISTENCE_RANK"
    with pytest.raises(ValueError, match=reason):
        _score((packet, truth, persistence, stats, historical, equal))
