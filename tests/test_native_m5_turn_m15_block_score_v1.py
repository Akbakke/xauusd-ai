import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_m15_block_score_v1 as block
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as original
from tests.test_native_m5_turn_quiet_readout_score_v1 import START, TICK, _case


def _arms(eta):
    full = eta["turn_hazard"][:, block.TF_INDEX].copy()
    return {arm: full.copy() if arm == block.FULL else np.zeros_like(full) for arm in block.CANDIDATES}


def _first_turn(report):
    return report["timeframes"]["M15"]["first_turn"]


def test_archived_parity_and_matched_issue_modes(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(original.prior, "CHUNK", 2)
    reference["turn_hazard"]["by_state"]["logit"][block.TF_INDEX][4] = [-2.4] * 288
    archived = _first_turn(original.score_targets(labels, reference, eta))
    minimal = {key: labels[key] for key in block.SCORE_KEYS}
    report = block.score_month(minimal, reference, _arms(eta))
    assert block.verify_archived(report, archived) == 1761
    first = report["first_turn"]
    assert first["native_query"]["support"]["unknown_issue_mode_count"] == 1
    assert first["native_query"]["support"]["right_censored_count"] == 1
    by_mode = first["native_query"]["by_issue_mode"]
    for side in ("UP", "DOWN"):
        assert by_mode[side]["support"] == archived["native_query"]["by_issue_mode"][side]["support"]
        assert by_mode[side]["arms"]["all"]["AUC"] is not None
    assert first["pooled"]["support"]["known_count"] == sum(
        row["support"]["known_count"] for row in first["by_lead_minutes"].values())
    json.dumps(report, allow_nan=False)


def test_own_state_only_and_component_reconstruction():
    labels, reference, eta = _case()
    report = block.score_month(labels, reference, _arms(eta))["first_turn"]
    for entry in (report["pooled"], report["native_query"]):
        arms = entry["arms"]
        for metric in block.METRICS:
            attrs = entry["candidate_excess_vs_own_state"]
            full = attrs["all"][metric]
            assert full["excess"] == pytest.approx(arms["all"][metric] - arms["own_state"][metric], abs=1e-12)
            assert full["level"] + full["dispersion"] - full["covariance_credit"] == pytest.approx(
                full["excess"], abs=1e-12)
            for omitted in block.CANDIDATES[1:]:
                assert arms[omitted] == arms["own_state"]
                assert attrs[omitted][metric]["excess"] == pytest.approx(0.0, abs=1e-12)


def test_gate_rejects_proper_support_and_ranking_drift():
    labels, reference, eta = _case()
    actual = block.score_month(labels, reference, _arms(eta))
    archived = _first_turn(original.score_targets(labels, reference, eta))
    bad_rank = copy.deepcopy(archived)
    bad_rank["native_query"]["by_issue_mode"]["DOWN"]["arms"]["candidate"]["negative_AP"] = -1.0
    with pytest.raises(ValueError, match="ARCHIVED_NATIVE_RANK"):
        block.verify_archived(actual, bad_rank)
    bad_score = copy.deepcopy(archived)
    bad_score["by_lead_minutes"]["1440"]["arms"]["own_state"]["Brier_sum"] += 0.01
    with pytest.raises(ValueError, match="ARCHIVED_PROPER_SUM"):
        block.verify_archived(actual, bad_score)
    archived["by_lead_minutes"]["15"]["support"]["right_censored_count"] += 1
    with pytest.raises(ValueError, match="ARCHIVED_PROPER_SUPPORT"):
        block.verify_archived(actual, archived)


def test_unknown_and_no_support_are_separate_from_negative():
    labels, reference, eta = _case()
    index = block.TF_INDEX
    for key in ("current_direction_known", "issue_direction_known", "current_up", "first_event_observed"):
        labels[key][:, index] = False
    for key in ("risk_known_through_ns", "first_event_time_ns", "first_event_source_rows"):
        labels[key][:, index] = -1
    labels["first_event_id"][:, index] = b""
    report = block.score_month(labels, reference, _arms(eta))["first_turn"]
    assert report["pooled"]["support"]["negative_count"] == 0
    assert report["pooled"]["support"]["unknown_issue_mode_count"] == len(labels["issue_ns"]) * 288
    assert report["pooled"]["support"]["right_censored_count"] == 0
    for arm in block.ARMS:
        assert report["pooled"]["arms"][arm]["NLL"] is None
        assert report["native_query"]["arms"][arm]["positive_AP"] is None
    assert report["pooled"]["candidate_excess_vs_own_state"]["all"]["Brier"]["level"] is None


def test_checks_mature_month_and_frozen_prefix():
    labels, reference, eta = _case()
    reference["fit_axis"]["fit_cutoff_ns"] = START + TICK
    with pytest.raises(ValueError, match="FROZEN_PREFIX"):
        block.score_month(labels, reference, _arms(eta))
    labels["issue_ns"][-1] = int(np.datetime64("2026-01-31T23:55", "ns").astype(np.int64))
    with pytest.raises(ValueError, match="SINGLE_MATURE_MONTH"):
        block.score_month(labels, reference, _arms(eta))
