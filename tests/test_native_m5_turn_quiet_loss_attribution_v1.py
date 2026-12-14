import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_quiet_loss_attribution_v1 as attribution
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score
from gx1.contracts import market_state_native_m5_targets_v1 as target


def test_constant_bias_has_only_level_loss_even_with_masked_outliers():
    candidate = np.array([[2.0], [2.0], [2.0], [2.0], [-10000.0]])
    known = np.array([[True], [True], [True], [True], [False]])
    positive = np.array([[True], [False], [True], [False], [True]])
    ref = np.array([0.0])
    known_count, yes, arms, terms = attribution._state_losses(candidate, known, positive, (ref, ref))
    np.testing.assert_array_equal(known_count, [4])
    np.testing.assert_array_equal(yes, [2])
    assert arms[2, 2, 0] == pytest.approx(4.0 / (1.0 + np.exp(-2.0)))
    np.testing.assert_allclose(terms[:, :, 0, :], terms[:, :, 3, :], atol=1e-14)
    np.testing.assert_allclose(terms[:, :, 1:3, :], 0.0, atol=1e-14)
    assert (terms[:, :, 3, :] > 0).all()


def test_balanced_dispersion_and_within_state_covariance_are_distinct():
    amplitude = 1.25
    candidate = np.array([[-amplitude], [-amplitude], [amplitude], [amplitude]])
    known = np.ones_like(candidate, dtype=bool)
    uncorrelated = np.array([[True], [False], [True], [False]])
    correlated = np.array([[False], [False], [True], [True]])
    ref = np.array([0.0])
    _, _, _, dispersion = attribution._state_losses(candidate, known, uncorrelated, (ref, ref))
    _, _, _, covary = attribution._state_losses(candidate, known, correlated, (ref, ref))
    np.testing.assert_allclose(dispersion[:, :, 0, :], 0.0, atol=1e-14)
    np.testing.assert_allclose(dispersion[:, :, 2, :], 0.0, atol=1e-14)
    np.testing.assert_allclose(dispersion[:, :, 1, :], dispersion[:, :, 3, :], atol=1e-14)
    np.testing.assert_allclose(covary[:, :, 1, :], dispersion[:, :, 1, :], atol=1e-14)
    p_upper = 1.0 / (1.0 + np.exp(-amplitude))
    np.testing.assert_allclose(covary[0, :, 2, 0], [2 * amplitude, 4 * (p_upper - 0.5)], atol=1e-14)
    assert (covary[:, :, 3, :] < 0.0).all()


def _scope():
    n = 5
    tick = score.prior.TICK_NS
    start = int(np.datetime64("2026-04-05", "ns").astype(np.int64))
    labels = {key: np.zeros(target._direction_path_shape(key, n), target.DIRECTION_PATH_ARRAY_DTYPES[key])
              for key in score.SCORE_KEYS}
    labels["issue_ns"] = issue = start + tick * np.arange(n, dtype=np.int64)
    labels["source_rows"] = np.arange(10, 10 + n, dtype=np.int64)
    labels["endpoint_source_rows"][:] = labels["source_rows"][:, None] + np.arange(1, attribution.WIDTH + 1)
    labels["current_activity_known"][:] = True
    labels["current_activity"][:4] = True
    labels["current_direction_known"][:4] = True
    labels["current_up"][:2] = True
    labels["issue_direction_known"][:4] = True
    labels["risk_known_through_ns"][:] = issue[:, None] + attribution.WIDTH * tick
    labels["risk_known_through_ns"][0] = issue[0] + 2 * tick
    labels["risk_known_through_ns"][2] = issue[2] + tick
    labels["risk_known_through_ns"][-1] = -1
    labels["first_event_observed"][0] = True
    labels["first_event_time_ns"][:] = -1
    labels["first_event_time_ns"][0] = issue[0] + 2 * tick
    labels["first_event_source_rows"][:] = -1
    labels["first_event_source_rows"][0] = 12
    labels["first_event_id"][0] = b"turn"
    labels["state_activity_known"][:4, :4] = True
    labels["state_activity"][1:3, :4] = True
    labels["endpoint_source_rows"][-1, 0] = -1

    shape = (len(score.TIMEFRAMES), attribution.WIDTH)
    def planes(global_z, state_z):
        return {"global": {"logit": np.full(shape, global_z)},
                "by_state": {"logit": np.full((shape[0], len(attribution.STATE_AXIS), shape[1]), state_z)}}
    reference = {"timeframes": score.TIMEFRAMES, "horizons_minutes": score.HORIZONS,
                 "state_axis": attribution.STATE_AXIS, "fit_axis": {
                     "fit_cutoff_ns": start, "last_target_maturity_ns": start - tick},
                 "turn_hazard": planes(-4.0, -3.0), "quiet": planes(-0.5, -0.25)}
    tilt = {head: np.repeat(np.array([[1.0], [-1.0], [0.0], [0.25], [999.0]]), shape[0], axis=1)
            for head in ("turn_hazard", "quiet")}
    tilt["turn_hazard"][-1] = 3.0
    return labels, reference, tilt


def test_calendar_now_cells_and_both_target_masks_match_archived_scorer():
    labels, reference, eta = _scope()
    result = attribution.decompose_scope(labels, reference, eta)
    archived = score.score_targets(labels, reference, eta)
    assert result["month"] == "2026-04"
    json.dumps(result, allow_nan=False)
    short_turn = result["timeframes"]["M15"]["first_turn"]["native_query"]
    assert short_turn["support"] == {"known_count": 3, "unknown_count": 2, "positive_count": 1, "negative_count": 2,
                                     "unknown_issue_mode_count": 1, "right_censored_count": 1}
    assert short_turn["support_by_now_state"]["UP"]["positive_count"] == 1
    assert short_turn["support_by_now_state"]["DOWN"]["right_censored_count"] == 1
    quiet = result["timeframes"]["M5"]["QUIET"]["native_query"]
    assert quiet["support"] == {"known_count": 4, "unknown_count": 1, "positive_count": 2, "negative_count": 2}
    assert quiet["support_by_now_state"]["QUIET"]["unknown_count"] == 1
    empty = result["timeframes"]["D1"]["QUIET"]["pooled"]
    assert empty["candidate_excess_vs_reference"]["own_state"]["NLL"]["total_sum"] is None
    for tf in score.TIMEFRAMES:
        for key in ("first_turn", "QUIET"):
            actual = result["timeframes"][tf][key]
            old = archived["timeframes"][tf][key]
            pairs = [(actual[name], old[name]) for name in ("native_query", "pooled")]
            pairs.extend((value, old["by_lead_minutes"][lead]) for lead, value in actual["by_lead_minutes"].items())
            for cell, original in pairs:
                assert cell["support"] == original["support"]
                for arm in score.ARMS:
                    for metric in attribution.METRICS:
                        value = original["arms"][arm][metric + "_sum"]
                        assert cell["arms"][arm][metric + "_sum"] == (None if value is None else pytest.approx(value))
                for reference in attribution.REFERENCES:
                    for terms in cell["candidate_excess_vs_reference"][reference].values():
                        if terms["total_sum"] is not None:
                            assert terms["level_sum"] + terms["dispersion_sum"] - terms["covariance_credit_sum"] == (
                                pytest.approx(terms["total_sum"], rel=1e-11, abs=1e-11)
                            )


def test_month_cell_rejects_cross_month_centering():
    labels, reference, eta = _scope()
    labels["issue_ns"][-1] = int(np.datetime64("2026-05-01", "ns").astype(np.int64))
    with pytest.raises(ValueError, match="EXACT_SINGLE_CALENDAR_MONTH"):
        attribution.decompose_scope(labels, reference, eta)
