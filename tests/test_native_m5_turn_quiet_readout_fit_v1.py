import json

import numpy as np
import pytest

from gx1.audit.native_m5_turn_quiet_readout_fit_v1 import fit_prefix, predict_residual
from gx1.audit.native_m5_turn_quiet_reference_v1 import HORIZONS, TICK_NS, TIMEFRAMES, fit_reference


def _fixture(*, unsupported_all=False):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(134, 4)).astype(np.float32)
    rows = np.arange(2, 130, dtype=np.int64)
    x[0] = 200.0
    x[-1] = -200.0
    issue = (1000 + rows) * TICK_NS
    shape = (len(rows), len(TIMEFRAMES))
    positive = x[rows, 0] > 0.0
    direction_known = np.ones(shape, dtype=bool)
    direction_known[:, -1] = False
    if unsupported_all:
        direction_known[:] = False
    observed = direction_known & positive[:, None]
    through = np.where(direction_known, issue[:, None] + 8 * TICK_NS, -1)
    event_time = np.where(observed, issue[:, None] + 3 * TICK_NS, -1)
    known_activity = np.ones((*shape, len(HORIZONS)), dtype=bool)
    activity = np.broadcast_to(~positive[:, None, None], known_activity.shape).copy()
    activity[:, -1] = True
    if unsupported_all:
        known_activity[:] = False
        activity[:] = False
    labels = {
        "issue_ns": issue, "source_rows": rows.copy(),
        "current_activity": np.ones(shape, dtype=bool),
        "current_activity_known": np.ones(shape, dtype=bool),
        "current_direction_known": direction_known.copy(),
        "current_up": direction_known & (rows[:, None] % 2 == 0),
        "state_activity": activity, "state_activity_known": known_activity,
        "issue_direction_known": direction_known, "risk_known_through_ns": through,
        "first_event_observed": observed, "first_event_time_ns": event_time,
    }
    cutoff = int(issue[-1]) + (len(HORIZONS) + 1) * TICK_NS
    return x, rows, labels, fit_reference(labels, cutoff), positive


def test_supported_heads_fit_shared_residuals_and_certify_both_objectives():
    x, rows, labels, reference, positive = _fixture()
    fitted = fit_prefix(x, rows, labels, reference)
    json.dumps(fitted, allow_nan=False)
    result = fitted["fit"]
    assert result["supported_head_count"] == 8
    assert result["supported_heads_converged"] is True
    assert result["converged"] is False
    assert result["certificate_status"] == "COMPLETE"
    assert result["certified_objective"] > 0.0
    np.testing.assert_allclose(fitted["prefix"]["mean"], x[rows].astype(np.float64).mean(axis=0))
    for kind in ("turn_hazard", "quiet"):
        for tf in TIMEFRAMES[:-1]:
            head = result["heads"][kind][tf]
            assert head["converged"] and head["gradient_certificate_passed"]
            assert head["NLL"] < head["offset_only_NLL"]
        unsupported = result["heads"][kind]["D1"]
        assert unsupported["status"] == "UNSUPPORTED_ZERO_RESIDUAL"
        assert not unsupported["converged"] and unsupported["NLL"] is None
    turns = result["heads"]["turn_hazard"]["M5"]
    assert turns["positive"] == int(positive.sum())
    assert turns["known"] == int(np.where(positive, 3, 8).sum())
    quiet = result["heads"]["quiet"]["M5"]
    assert quiet["known"] == len(rows) * 9 and quiet["positive"] == int(positive.sum()) * 9

    predicted = predict_residual(x, rows, fitted)
    for predictions in predicted.values():
        assert predictions.dtype == np.float64 and predictions.shape == (len(rows), len(TIMEFRAMES))
        np.testing.assert_array_equal(predictions[:, -1], np.zeros(len(rows)))
        assert predictions[positive, 0].mean() > predictions[~positive, 0].mean()


def test_no_supported_heads_produce_zero_residual_without_optimizer():
    x, rows, labels, reference, _ = _fixture(unsupported_all=True)
    fitted = fit_prefix(x, rows, labels, reference)
    result = fitted["fit"]
    assert result["certificate_status"] == "NO_SUPPORTED_HEADS"
    assert result["optimizer_success"] is result["converged"] is result["supported_heads_converged"] is False
    assert result["objective_evaluations"] == result["supported_head_count"] == 0
    for predictions in predict_residual(x, rows, fitted).values():
        np.testing.assert_array_equal(predictions, np.zeros_like(predictions))


def test_prefix_axis_mismatch_fails_closed():
    x, rows, labels, reference, _ = _fixture()
    other = {**labels, "source_rows": labels["source_rows"] + 1}
    with pytest.raises(ValueError, match="EXACT_FROZEN_PREFIX"):
        fit_prefix(x, rows, other, reference)
