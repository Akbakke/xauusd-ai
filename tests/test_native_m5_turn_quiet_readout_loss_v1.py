import numpy as np
import pytest

from gx1.audit.native_m5_turn_quiet_readout_loss_v1 import (
    HORIZONS,
    QUIET_ANCHORS_MINUTES,
    STATE_AXIS,
    TICK_NS,
    TIMEFRAMES,
    quiet_loss_gradient,
    turn_curve_logits,
    turn_exposures,
    turn_loss_gradient,
)


def _baseline(probability=0.2):
    logit = np.log(probability) - np.log1p(-probability)
    return np.full((len(STATE_AXIS), len(HORIZONS)), logit)


def test_exact_confirmation_and_censor_exposures_preserve_baseline_likelihood():
    issues = (np.arange(4, dtype=np.int64) + 5) * TICK_NS
    shape = (len(issues), len(TIMEFRAMES))
    arrays = {
        "issue_ns": issues,
        "issue_direction_known": np.zeros(shape, dtype=bool),
        "first_event_observed": np.zeros(shape, dtype=bool),
        "risk_known_through_ns": np.full(shape, -1, dtype=np.int64),
        "first_event_time_ns": np.full(shape, -1, dtype=np.int64),
    }
    arrays["issue_direction_known"][:3, 0] = True
    arrays["first_event_observed"][0, 0] = True
    arrays["first_event_time_ns"][0, 0] = issues[0] + 2 * TICK_NS
    arrays["risk_known_through_ns"][:3, 0] = issues[:3] + np.array([5, 3, 1]) * TICK_NS
    # A censor boundary between two issue-relative endpoints cannot add a bin.
    arrays["risk_known_through_ns"][2, 0] += TICK_NS // 2

    lam = -np.log1p(-0.2)
    before, event, n = turn_exposures(arrays, 0, np.array([4, 3, 1, 0]), _baseline())
    np.testing.assert_array_equal(n, [2, 3, 1, 0])
    np.testing.assert_allclose(before, lam * np.array([1., 3., 1., 0.]), rtol=1e-14)
    np.testing.assert_allclose(event, lam * np.array([1., 0., 0., 0.]), rtol=1e-14)
    loss, gradient = turn_loss_gradient(np.zeros(4), before, event)
    np.testing.assert_allclose(loss, [lam - np.log(0.2), 3 * lam, lam, 0.], rtol=1e-14)
    np.testing.assert_allclose(gradient, [lam - lam * 0.8 / 0.2, 3 * lam, lam, 0.], rtol=1e-14)


def test_turn_gradient_matches_finite_difference_for_censored_and_event_rows():
    eta = np.array([-3.0, 0.7, 1.3, 3.0])
    before = np.array([0.0, 0.8, 2.0, 1.4])
    event = np.array([0.3, 0.0, 0.4, 1.1])
    step = 1e-5
    _, gradient = turn_loss_gradient(eta, before, event)
    left, _ = turn_loss_gradient(eta - step, before, event)
    right, _ = turn_loss_gradient(eta + step, before, event)
    np.testing.assert_allclose(gradient, (right - left) / (2 * step), rtol=2e-9, atol=2e-9)


def test_curve_baseline_ties_and_stable_extreme_log_intensities():
    logits = turn_curve_logits(np.array([0.0, 0.0, -1000.0, 700.0]), np.array([1, 3, 2, 0]), _baseline())
    log_survival = np.arange(1, len(HORIZONS) + 1) * np.log1p(-0.2)
    expected = np.log(-np.expm1(log_survival)) - log_survival
    np.testing.assert_array_equal(logits[0], logits[1])
    np.testing.assert_allclose(logits[0], expected, rtol=1e-14)
    np.testing.assert_allclose(logits[2], np.log(-log_survival) - 1000.0, atol=1e-12, rtol=0.0)
    assert np.isfinite(logits).all() and (np.diff(logits, axis=1) > 0).all()

    loss, gradient = turn_loss_gradient(np.array([-1000., 1000., 1000.]), np.zeros(3), np.array([0.5, 0.5, 0.0]))
    np.testing.assert_allclose(loss, [1000.0 - np.log(0.5), 0.0, 0.0])
    np.testing.assert_array_equal(gradient, [-1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="REPRESENTABLE_TURN_OBJECTIVE"):
        turn_loss_gradient(np.array([1000.]), np.ones(1), np.zeros(1))
    with pytest.raises(ValueError, match="REPRESENTABLE_TURN_CURVE"):
        turn_curve_logits(np.array([1000.]), np.array([0]), _baseline())


def test_quiet_anchors_mask_unknown_and_gradient_matches_finite_difference():
    assert QUIET_ANCHORS_MINUTES == (5, 15, 30, 60, 120, 240, 480, 720, 1440)
    eta = np.array([0.3, -0.4, 1.0])
    offset = np.array([[-0.8, np.nan, 0.4], [0.2, -0.5, np.inf], [np.nan, np.inf, -np.inf]])
    known = np.array([[True, False, True], [True, True, False], [False, False, False]])
    quiet = np.array([[True, True, False], [False, True, True], [True, True, True]])
    loss, gradient = quiet_loss_gradient(eta, offset, known, quiet)
    expected = [np.logaddexp(0.0, 0.5) + np.logaddexp(0.0, 0.7),
                np.logaddexp(0.0, -0.2) + np.logaddexp(0.0, 0.9), 0.0]
    np.testing.assert_allclose(loss, expected)
    step = 1e-5
    left, _ = quiet_loss_gradient(eta - step, offset, known, quiet)
    right, _ = quiet_loss_gradient(eta + step, offset, known, quiet)
    np.testing.assert_allclose(gradient, (right - left) / (2 * step), rtol=2e-9, atol=2e-9)
    assert gradient[-1] == 0.0
