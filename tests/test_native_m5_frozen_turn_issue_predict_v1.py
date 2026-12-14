import numpy as np
import pytest

from gx1.audit import native_m5_frozen_turn_issue_predict_v1 as issue
from gx1.audit import native_m5_turn_quiet_readout_fit_v1 as fit
from gx1.audit import native_m5_turn_quiet_readout_loss_v1 as loss


def _fixture():
    latent = np.arange(np.prod(issue.NATIVE_SHAPE), dtype=np.float32).reshape(issue.NATIVE_SHAPE) / 128
    width = latent.size
    coefficient = np.zeros((width, len(fit.HEAD_ORDER)), dtype=np.float64)
    coefficient[::128, issue.TIMEFRAME_INDEX] = np.linspace(0.03125, 0.15625, len(issue.TIMEFRAMES))
    coefficient[1::128, issue.TIMEFRAME_INDEX + len(issue.TIMEFRAMES)] = -0.25
    fit_record = {
        "schema_version": fit.SCHEMA, "coefficients": coefficient.tolist(),
        "prefix": {"rows": issue.FROZEN_FIT_ROWS, "mean": np.full(width, 0.5).tolist(),
                   "scale": np.full(width, 2.0).tolist()},
        "fit": {"coefficients_sha256": fit.base.coefficient_sha256(coefficient),
                "heads": {"turn_hazard": {"M15": {"supported": True, "converged": True}}}},
    }
    shape = (len(issue.TIMEFRAMES), len(issue.HORIZONS_MINUTES))
    prefix = np.full(shape, -6.0)
    own = np.broadcast_to(-7.0 + 0.5 * np.arange(len(issue.STATE_AXIS))[None, :, None],
                          (shape[0], len(issue.STATE_AXIS), shape[1]))
    full = {
        "fit": fit_record, "cutoff_ns": issue.FROZEN_FIT_CUTOFF_NS, "fit_rows": issue.FROZEN_FIT_ROWS,
        "reference": {"timeframes": issue.TIMEFRAMES, "horizons_minutes": issue.HORIZONS_MINUTES,
                      "state_axis": issue.STATE_AXIS,
                      "fit_axis": {"fit_cutoff_ns": issue.FROZEN_FIT_CUTOFF_NS,
                                   "last_target_maturity_ns": issue.FROZEN_FIT_CUTOFF_NS - 1,
                                   "common_mature_issue_rows": issue.FROZEN_FIT_ROWS},
                      "turn_hazard": {"global": {"logit": prefix}, "by_state": {"logit": own}}},
    }
    return latent, full


def test_m15_issue_curve_matches_frozen_fit_loss_and_reference_arms_exactly():
    latent, full = _fixture()
    result = issue.forecast(latent, np.int8(4), np.bool_(True), np.bool_(True), full)
    assert result["status"] == "OK" and result["state"] == "UP"
    assert result["timeframe_index"] == issue.TIMEFRAMES.index("M15")
    assert result["horizons_minutes"] == tuple(range(5, 1441, 5))
    assert result["native_lead_minutes"] == 15
    j = result["timeframe_index"]
    residual = fit.predict_residual(latent.reshape(1, 640), np.array([0]), full["fit"])["turn_hazard"][:, j]
    assert result["eta"] == residual[0]
    hazards = full["reference"]["turn_hazard"]
    own = hazards["by_state"]["logit"][j]
    prefix = np.broadcast_to(hazards["global"]["logit"][j], own.shape)
    for label, residual, code, offset in (("", residual, 4, own), ("own_state_", np.zeros(1), 4, own),
                                           ("prefix_prior_", np.zeros(1), 0, prefix)):
        expected = loss.turn_curve_logits(residual, np.array([code]), offset)[0]
        np.testing.assert_array_equal(result[label + "logit"], expected)
        np.testing.assert_array_equal(result[label + "probability"], np.exp(-np.logaddexp(0, -expected)))
        assert result[label + "probability"].dtype == np.float64
        assert np.all(np.diff(result[label + "probability"]) >= 0.0)
    assert not np.array_equal(result["logit"], result["probability"])


def test_activity_code_cannot_replace_causal_direction():
    latent, full = _fixture()
    for code in (0, 1, 2):
        result = issue.forecast(latent, code, False, False, None)
        assert result["status"] == "UNKNOWN_START_DIRECTION" and result["state_code"] == code
        assert result["direction_known"] is result["current_up"] is False
        assert all(result[name] is None for name in (
            "eta", "logit", "probability", "own_state_logit", "own_state_probability",
            "prefix_prior_logit", "prefix_prior_probability",
        ))
    quiet_up = issue.forecast(latent, 1, True, True, full)
    unknown_activity_down = issue.forecast(latent, 0, True, False, full)
    assert quiet_up["state"] == "QUIET" and quiet_up["current_up"] is True
    assert unknown_activity_down["state"] == "UNKNOWN" and unknown_activity_down["current_up"] is False
    assert quiet_up["status"] == unknown_activity_down["status"] == "OK"
    assert not np.array_equal(quiet_up["probability"], unknown_activity_down["probability"])


def test_invalid_latents_causal_state_or_fit_fail_closed():
    latent, full = _fixture()
    for value in (latent.reshape(1, 640), np.repeat(latent, 2, axis=0), latent.astype(np.float64),
                  np.asfortranarray(latent), np.full_like(latent, np.nan)):
        with pytest.raises(ValueError, match="EXACT_SINGLE_NATIVE_LATENT"):
            issue.forecast(value, 4, True, True, full)
    for invalid in (-1, 5, True, 1.0):
        with pytest.raises(ValueError, match="EXACT_NOW_STATE"):
            issue.forecast(latent, invalid, False, False, full)
    for state, known, up in ((0, False, True), (1, 1, True), (2, True, False), (3, True, True),
                             (4, False, False)):
        with pytest.raises(ValueError, match="FSM.*DIRECTION"):
            issue.forecast(latent, state, known, up, full)
    bad = {**full, "cutoff_ns": issue.FROZEN_FIT_CUTOFF_NS + 1}
    with pytest.raises(ValueError, match="FROZEN_2025_M15_FIT"):
        issue.forecast(latent, 4, True, True, bad)
