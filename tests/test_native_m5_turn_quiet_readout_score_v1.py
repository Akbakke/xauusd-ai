import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score
from gx1.contracts import market_state_native_m5_targets_v1 as target


ROWS = 7
TICK = target.TICK_NS
START = int(np.datetime64("2026-01-05", "ns").astype(np.int64))


def _case():
    truth = {key: np.zeros(target._direction_path_shape(key, ROWS), dtype=target.DIRECTION_PATH_ARRAY_DTYPES[key])
             for key in score.SCORE_KEYS}
    issue = START + TICK * np.arange(ROWS, dtype=np.int64)
    truth["issue_ns"] = issue
    truth["source_rows"] = np.arange(100, 100 + ROWS, dtype=np.int64)
    truth["endpoint_source_rows"][:] = truth["source_rows"][:, None] + np.arange(1, len(score.HORIZONS) + 1)
    truth["current_up"][:] = np.array([1, 1, 0, 1, 0, 0, 0])[:, None]
    truth["current_direction_known"][:] = np.array([1, 1, 1, 1, 0, 1, 1])[:, None]
    truth["issue_direction_known"][:] = truth["current_direction_known"]
    truth["current_activity_known"][:] = True
    truth["current_activity"][:] = True
    truth["current_activity"][0] = False
    through = np.where(truth["issue_direction_known"], issue[:, None] + 288 * TICK, -1)
    through[2] = issue[2] + TICK
    truth["risk_known_through_ns"] = through
    obs = [0, 1, 6]
    truth["first_event_observed"][obs] = True
    truth["first_event_time_ns"].fill(-1)
    truth["first_event_source_rows"].fill(-1)
    truth["first_event_time_ns"][obs] = np.array([issue[3], issue[3], issue[6] + TICK])[:, None]
    truth["first_event_source_rows"][obs] = np.array([103, 103, 107])[:, None]
    truth["first_event_id"][obs] = np.array([b"a", b"a", b"b"])[:, None]
    truth["state_activity_known"][:, :4] = True
    truth["state_activity"][1::2, :4] = True
    truth["state_activity_known"][4, :4, 0] = False
    truth["endpoint_source_rows"][4, 0] = -1
    grid = (len(score.TIMEFRAMES), len(score.HORIZONS))

    def plane(value):
        return {"global": {"logit": np.full(grid, value).tolist()},
                "by_state": {"logit": np.full((grid[0], len(score.prior.STATE_AXIS), grid[1]), value).tolist()}}

    ref = {
        "timeframes": list(score.TIMEFRAMES), "horizons_minutes": list(score.HORIZONS),
        "state_axis": list(score.prior.STATE_AXIS),
        "fit_axis": {"last_target_maturity_ns": START - TICK, "fit_cutoff_ns": START},
        "turn_hazard": plane(-3.0), "quiet": plane(-0.5),
    }
    shape = (ROWS, len(score.TIMEFRAMES))
    eta = {"turn_hazard": np.zeros(shape), "quiet": np.zeros(shape)}
    eta["turn_hazard"][:] = np.array([2.1, 2.1, 0, 2.1, 9, -5, 3.0])[:, None]
    eta["quiet"][:] = np.array([2, -1, 0.9, -0.7, 10, -6, 3])[:, None]
    return truth, ref, eta


def test_known_masks_and_deduplicated_native_turn_alerts(monkeypatch):
    truth, ref, eta = _case()
    monkeypatch.setattr(score.prior, "CHUNK", 2)
    result = score.score_targets(truth, ref, eta)
    for heads in result["timeframes"].values():
        assert len(heads["first_turn"]["by_lead_minutes"]) == len(heads["QUIET"]["by_lead_minutes"]) == 288
        assert set(heads["QUIET"]["anchor_queries"]) == {str(h) for h in score.QUIET_ANCHORS_MINUTES}
    turn = result["timeframes"]["M15"]["first_turn"]["native_query"]
    assert turn["support"] == {"known_count": 5, "unknown_count": 2, "positive_count": 3, "negative_count": 2,
                               "unknown_issue_mode_count": 1, "right_censored_count": 1}
    assert turn["event_universe"]["unique_eligible_event_count"] == 2
    capture = turn["arms"]["candidate"]["event_capture"]
    assert capture["unique_captured_event_count"] == 2 and capture["unique_missed_event_count"] == 0
    assert capture["false_alert_known_windows"] == 1 and capture["false_alert_rate_known_windows"] == 0.5
    assert capture["first_alert_lead_minutes"] == {"count": 2, "mean": 10., "minimum": 5., "maximum": 15.}
    assert all(turn["by_issue_mode"][side]["arms"]["candidate"]["AUC"] is not None for side in ("UP", "DOWN"))
    d1 = result["timeframes"]["D1"]["QUIET"]
    assert d1["pooled"]["support"]["known_count"] == 0
    assert d1["pooled"]["arms"]["candidate"]["NLL"] is None
    assert d1["native_query"]["arms"]["candidate"]["AUC"] is None
    json.dumps(result, allow_nan=False)


def test_report_matches_direct_one_lead_and_pooled_counts():
    truth, ref, eta = _case()
    result = score.score_targets(truth, ref, eta)
    turn = result["timeframes"]["M15"]["first_turn"]
    j, lead = 1, 15
    known = np.array([True, True, False, True, False, True, True])
    hit = np.array([True, True, False, False, False, False, True])
    states = score.prior.own_state(truth, j)
    base = np.asarray(ref["turn_hazard"]["by_state"]["logit"], dtype=np.float64)
    z = score.loss.turn_curve_logits(eta["turn_hazard"][:, j], states, base[j])[:, score.HORIZONS.index(lead)]
    exact = score.existing._binary(z[known], hit[known])
    archived = turn["native_query"]["arms"]["candidate"]
    assert all(exact[key] == archived[key] for key in exact)
    by_lead = tuple(turn["by_lead_minutes"].values())
    expected = sum(p["arms"]["candidate"]["NLL_sum"] or 0 for p in by_lead)
    assert np.isclose(turn["pooled"]["arms"]["candidate"]["NLL_sum"], expected)
    assert turn["pooled"]["support"]["known_count"] == sum(p["support"]["known_count"] for p in by_lead)
    assert turn["pooled"]["support"]["unknown_count"] == (
        turn["pooled"]["support"]["right_censored_count"] + turn["pooled"]["support"]["unknown_issue_mode_count"])


def test_zero_residual_reproduces_own_state_and_rejects_unfrozen_prefix():
    truth, ref, eta = _case()
    result = score.score_targets(truth, ref, {key: np.zeros_like(value) for key, value in eta.items()})
    for item in result["timeframes"].values():
        for key in ("first_turn", "QUIET"):
            pooled = item[key]["pooled"]["arms"]
            assert pooled["candidate"] == pooled["own_state"]
    ref["fit_axis"]["fit_cutoff_ns"] = START + TICK
    with pytest.raises(ValueError, match="FROZEN_REFERENCE_STRICTLY_BEFORE_SCORE"):
        score.score_targets(truth, ref, eta)


def test_labels_on_missing_endpoint_fail_closed():
    truth, ref, eta = _case()
    truth["state_activity_known"][4, 0, 0] = True
    with pytest.raises(ValueError, match="EXACT_QUIET_MASK"):
        score.score_targets(truth, ref, eta)
