import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
from gx1.audit.native_m5_turn_quiet_score_v1 import (
    ACTIVITY_KEY,
    ARMS,
    HAZARD_KEY,
    HORIZONS,
    MINUTE_NS,
    TIMEFRAMES,
    _rank,
    score_june,
)


def _meaningful_fixture():
    shape = (5, len(TIMEFRAMES), len(HORIZONS))
    start = 30 * MINUTE_NS
    issues = start + np.arange(5, dtype=np.int64) * 5 * MINUTE_NS
    flags = np.zeros(shape[:2], dtype=bool)
    directions = flags.copy()
    directions[:4] = True
    up = flags.copy()
    up[:2] = True
    through = np.broadcast_to(issues[:, None], shape[:2]).copy()
    through[:2] = issues[2]                 # A confirming turn before a later gap.
    through[2] = issues[2] + 5 * MINUTE_NS  # No observation through the requested horizon.
    through[3] = issues[3] + 15 * MINUTE_NS
    through[4] = -1
    event_observed = flags.copy()
    event_observed[:2] = True
    event_time = np.full(shape[:2], -1, dtype=np.int64)
    event_time[:2] = issues[2]
    event_ids = np.full(shape[:2], b"", dtype="S64")
    event_ids[:2] = b"one-confirmation"
    activity_known = np.zeros(shape, dtype=bool)
    activity_known[:2, :, 2] = True
    activity = np.zeros(shape, dtype=bool)
    activity[0, :, 2] = True
    targets = {
        "issue_ns": issues, "source_rows": np.arange(5, dtype=np.int64),
        "current_activity": flags.copy(), "current_activity_known": np.ones(shape[:2], dtype=bool),
        "current_up": up, "current_direction_known": directions, "issue_direction_known": directions.copy(),
        "state_activity": activity, "state_activity_known": activity_known,
        "risk_known_through_ns": through, "first_event_observed": event_observed,
        "first_event_time_ns": event_time, "first_event_id": event_ids,
    }
    predictions = {key: np.zeros(shape, dtype=np.float32) for key in (HAZARD_KEY, ACTIVITY_KEY)}
    prior = {key: np.zeros(shape[1:], dtype=np.float64) for key in (HAZARD_KEY, ACTIVITY_KEY)}
    reference = {
        "timeframes": list(TIMEFRAMES), "horizons_minutes": list(HORIZONS),
        "state_axis": ["UNKNOWN", "QUIET", "ACTIVE_SIDE_UNKNOWN", "DOWN", "UP"],
        **{head: {"global": {"logit": np.zeros(shape[1:])},
                  "by_state": {"logit": np.zeros((shape[1], 5, shape[2]))}}
           for head in ("turn_hazard", "quiet")},
    }
    return targets, predictions, prior, reference, start + 35 * MINUTE_NS


def test_confirmed_turn_before_gap_and_censoring_conserve_matched_support():
    result = score_june(*_meaningful_fixture())
    json.dumps(result, allow_nan=False)
    query = result["per_tf"]["M5"]["per_lead"]["15"]
    turn = query["first_turn"]
    assert turn["support"] == {
        "known_count": 3, "unknown_count": 2, "positive_count": 2, "negative_count": 1,
        "immature_count": 1, "unknown_issue_mode_count": 0, "right_censored_count": 1,
    }
    assert result["per_tf"]["M5"]["per_lead"]["10"]["first_turn"]["support"]["unknown_issue_mode_count"] == 1
    assert turn["event_universe"]["unique_eligible_event_count"] == 1
    for arm in ARMS:
        scores = turn["arms"][arm]
        assert scores["NLL"] == pytest.approx(-(2 * np.log(0.875) + np.log(0.125)) / 3)
        assert scores["AUC"] == 0.5
        assert scores["positive_AP"] == pytest.approx(2 / 3)
        assert scores["negative_AP"] == pytest.approx(1 / 3)
        assert scores["event_capture"] == {
            "unique_captured_event_count": 1, "unique_missed_event_count": 0,
            "false_alert_known_windows": 1,
            "first_alert_lead_minutes": {"count": 1, "mean": 10.0, "minimum": 10.0, "maximum": 10.0},
        }
        quiet = query["QUIET"]["arms"][arm]
        assert quiet["Brier"] == 0.25
        assert quiet["confusion_true_by_prediction_with_unresolved"] == [[0, 0, 1], [0, 0, 1]]


def test_rank_ties_match_existing_auc_and_both_ways_noninterpolated_ap():
    z = np.array([-2.0, 1.0, 1.0, 2.0, 2.0, -1.0, -2.0])
    y = np.array([True, False, True, True, False, True, True])
    auc, ap_positive, ap_negative = _rank(z, y)
    assert auc == exact_auc(z, y)
    assert ap_positive == pytest.approx(average_precision_score(y, z))
    assert ap_negative == pytest.approx(average_precision_score(~y, -z))
    assert _rank(z, np.ones_like(y)) == (None, None, None)


def test_frozen_prefix_and_own_state_arm_remain_distinct():
    targets, predictions, prior, reference, cutoff = _meaningful_fixture()
    reference["quiet"]["global"]["logit"][:, 2] = 2.0
    reference["quiet"]["by_state"]["logit"][:, 1, 2] = 1.0
    result = score_june(targets, predictions, prior, reference, cutoff)
    arms = result["per_tf"]["M5"]["per_lead"]["15"]["QUIET"]["arms"]
    assert arms["prefix_prior"]["NLL"] > arms["own_state"]["NLL"] > arms["archived_prior"]["NLL"]
    assert arms["archived_prior"] == arms["model"]

def test_archived_review_reads_event_counts_from_the_real_score_schema():
    from gx1.audit.native_m5_turn_quiet_reference_run_v1 import verify_archived

    truth, prediction, prior, frozen, _ = _meaningful_fixture()
    truth["risk_known_through_ns"][2:4] = truth["issue_ns"][2:4, None] + 1440 * MINUTE_NS
    result = score_june(truth, prediction, prior, frozen, int(truth["issue_ns"][-1]) + 1500 * MINUTE_NS)
    reports = {"direction": {"control": {}},
               "quiet": {"control": {"all_activity_known": {}},
                         "frozen_TRAIN_F64": {"all_activity_known": {}}}, "rows": len(truth["issue_ns"])}
    for tf, data in result["per_tf"].items():
        key = str(data["native_query_minutes"])
        turn = data["per_lead"][key]["first_turn"]
        model = turn["arms"]["model"]
        events = {"unique_eligible_event_count": 1, "known_negative_windows": 2,
                  "unique_captured_event_count": 1, "false_alert_known_windows": 2}
        # The first issue is still negative at +5, and a half-probability alerts nobody.
        if key == "5":
            events.update(unique_captured_event_count=0, false_alert_known_windows=0, known_negative_windows=3)
        reports["direction"]["control"][tf] = {key: {"unique_events": events, "first_turn_AUC": model["AUC"],
            "first_turn": {**model, "known_count": turn["support"]["known_count"]}}}
        for archived, arm in (("control", "model"), ("frozen_TRAIN_F64", "archived_prior")):
            reports["quiet"][archived]["all_activity_known"][tf] = {"per_lead": {
                k: {**row["QUIET"]["arms"][arm], "known_count": row["QUIET"]["support"]["known_count"]}
                for k, row in data["per_lead"].items()}}
    review = {"sources": {}, "test_rows": 0, "new_forecasts": 0, "new_optimizer_updates": 0, "JUNE_DEV": reports}
    assert verify_archived(result, review, {}, len(truth["issue_ns"])) == {
        "first_turn_native": 5, "quiet_all_leads": 2880}
    reports["direction"]["control"]["M5"]["5"]["unique_events"]["known_negative_windows"] += 1
    with pytest.raises(ValueError, match="ARCHIVED_TURN_RANK_AND_EVENTS"):
        verify_archived(result, review, {}, len(truth["issue_ns"]))
