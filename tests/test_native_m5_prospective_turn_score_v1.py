import numpy as np
import pytest

from gx1.audit import native_m5_prospective_turn_score_v1 as prospective
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as legacy
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _issued_case():
    labels, reference, eta = _case()
    j = prospective.TIMEFRAME_INDEX
    states = legacy.prior.own_state(labels, j)
    by_state = np.asarray(reference["turn_hazard"]["by_state"]["logit"], dtype=np.float64)[j]
    prefix = np.asarray(reference["turn_hazard"]["global"]["logit"], dtype=np.float64)[j]
    zero = np.zeros(len(states), dtype=np.float64)
    logits = np.stack((
        legacy.loss.turn_curve_logits(zero, states, np.broadcast_to(prefix, by_state.shape)),
        legacy.loss.turn_curve_logits(zero, states, by_state),
        legacy.loss.turn_curve_logits(eta["turn_hazard"][:, j], states, by_state),
    ))
    mode = labels["issue_direction_known"][:, j]
    logits[:, ~mode] = np.nan
    issued = {
        "timeframe": prospective.TIMEFRAME, "arms": legacy.ARMS, "horizons_minutes": legacy.HORIZONS,
        "issue_ns": labels["issue_ns"].copy(), "source_rows": labels["source_rows"].copy(),
        "direction_known": mode.copy(), "current_up": labels["current_up"][:, j].copy(),
        "current_activity": labels["current_activity"][:, j].copy(),
        "current_activity_known": labels["current_activity_known"][:, j].copy(),
        "state_code": states.copy(), "logits": logits,
    }
    return labels, reference, eta, issued


def test_exact_frozen_curve_score_matches_legacy_for_all_metrics(monkeypatch):
    labels, reference, eta, issued = _issued_case()
    monkeypatch.setattr(legacy.prior, "CHUNK", 2)
    expected = legacy.score_targets(labels, reference, eta)["timeframes"]["M15"]["first_turn"]

    def reject_recomputation(*args, **kwargs):
        pytest.fail("Scoring must consume the issued logits")

    monkeypatch.setattr(legacy.loss, "turn_curve_logits", reject_recomputation)
    result = prospective.score_issued(labels, issued)
    assert result == expected
    assert len(result["by_lead_minutes"]) == 288
    assert result["native_query"]["support"]["unknown_issue_mode_count"] == 1
    assert set(result["native_query"]["by_issue_mode"]) == {"UP", "DOWN"}
    assert result["native_query"]["arms"]["candidate"]["event_capture"]["unique_captured_event_count"] == 2


@pytest.mark.parametrize(("key", "change", "error"), [
    ("timeframe", lambda _: "M5", "EXACT_FORECAST_AXES"),
    ("arms", lambda values: values[::-1], "EXACT_FORECAST_AXES"),
    ("horizons_minutes", lambda values: values[::-1], "EXACT_FORECAST_AXES"),
    ("issue_ns", lambda values: np.roll(values, 1), "ISSUE_JOIN:issue_ns"),
    ("source_rows", lambda values: values + 1, "ISSUE_JOIN:source_rows"),
    ("direction_known", np.logical_not, "ISSUE_JOIN:direction_known"),
    ("current_up", np.logical_not, "ISSUE_JOIN:current_up"),
    ("current_activity", np.logical_not, "ISSUE_JOIN:current_activity"),
    ("current_activity_known", np.logical_not, "ISSUE_JOIN:current_activity_known"),
    ("state_code", lambda values: values.astype(np.int64), "HEADER:state_code"),
    ("logits", lambda values: values.astype(np.float32), "HEADER:logits"),
])
def test_rejects_incompatible_issued_batch(key, change, error):
    labels, _, _, issued = _issued_case()
    issued[key] = change(issued[key])
    with pytest.raises(ValueError, match=error):
        prospective.score_issued(labels, issued)


@pytest.mark.parametrize("key", ("current_activity", "current_activity_known", "state_code"))
def test_rejects_missing_current_state_header(key):
    labels, _, _, issued = _issued_case()
    del issued[key]
    with pytest.raises(ValueError, match="EXACT_FORECAST_AXES"):
        prospective.score_issued(labels, issued)


def test_rejects_wrong_state_code_with_same_known_up_side_before_scoring(monkeypatch):
    labels, _, _, issued = _issued_case()
    assert issued["direction_known"][0] and issued["current_up"][0]
    assert issued["state_code"][0] == legacy.prior.STATE_AXIS.index("QUIET")
    issued["state_code"][0] = legacy.prior.STATE_AXIS.index("UP")

    def reject_scoring(*args, **kwargs):
        pytest.fail("A mismatched current state must fail before scoring")

    monkeypatch.setattr(legacy, "_add_scores", reject_scoring)
    with pytest.raises(ValueError, match="ISSUE_JOIN:state_code"):
        prospective.score_issued(labels, issued)


@pytest.mark.parametrize(("row", "value", "error"), [
    (0, np.nan, "FINITE_KNOWN_CURVES"),
    (0, np.inf, "FINITE_KNOWN_CURVES"),
    (0, 1e5, "MONOTONE_KNOWN_CURVES"),
    (4, 0.0, "NO_UNKNOWN_CURVES"),
    (4, np.inf, "NO_UNKNOWN_CURVES"),
])
def test_rejects_invalid_or_fictitious_curve(row, value, error):
    labels, _, _, issued = _issued_case()
    issued["logits"][0, row, 0] = value
    with pytest.raises(ValueError, match=error):
        prospective.score_issued(labels, issued)
