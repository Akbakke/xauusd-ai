"""Synthetic derivative and chronological checks of the frozen AUX0 UP head."""

from copy import deepcopy

import numpy as np
import pytest

from gx1.audit import native_m5_low_adverse_data_v1 as storage
from gx1.audit import native_m5_price_fact_later_readout_run_v1 as runner
from gx1.audit import native_m5_price_fact_train_up_gradient_v1 as work
from gx1.audit import native_m5_price_fact_frozen_side_readout_v1 as readout


LEADS = (5, 15, 60, 240, 1440)


def _clock(*timestamps):
    return np.array(timestamps, dtype="datetime64[ns]").astype(np.int64)


def _central_derivative(logits, labels, direction):
    step = 1e-5
    signed = 1. - 2. * labels.astype(np.float64)

    def loss(delta):
        return np.mean(np.logaddexp(0., signed * (logits + delta * direction)))

    return (loss(step) - loss(-step)) / (2. * step)


def test_analytic_f64_derivatives_exclude_exact_zero_and_unknown(monkeypatch):
    hidden = np.zeros((6, 128), dtype=np.float32)
    hidden[:, :2] = [[1., 3.], [2., -1.], [-3., 2.], [4., 5.], [500., 100.], [-200., 500.]]
    logit = np.array([-1.25, .75, .125, -2., 12., -14.], dtype=np.float32)
    net = np.tile(np.array([0.75, -.25, -9., 3., 0., np.nan])[:, None], (1, len(LEADS)))
    known = np.isfinite(net)
    clock = _clock("2025-01-02T00:00", "2025-01-02T00:05", "2025-01-02T00:10",
                   "2025-01-02T00:15", "2025-01-02T00:20", "2025-01-02T00:25")

    axis = {"issue_ns": clock, "source_rows": np.arange(len(clock), dtype=np.int64)}
    payloads = {
        "train_hidden": {**axis, "hidden": hidden},
        "train_prediction": {**axis, "net_price_up_logit": np.tile(logit[:, None], (1, 288))},
        "train_truth": {**axis, "net_change_bps": np.tile(net[:, :1], (1, 288)),
                        "net_price_known": np.tile(known[:, :1], (1, 288))},
    }
    metadata = {role + "_headers": {} for role in payloads}
    metadata["fit_statistics"] = {"rows": len(clock), "known_counts": [5] * 288,
                                  "class_counts_down_zero_up": [[2, 1, 2]] * 288}
    inputs = {role: role for role in payloads}

    def decode(role, _headers, keys):
        assert set(keys) == set(payloads[role])
        return payloads[role]

    monkeypatch.setattr(storage, "decode_selected", decode)
    report = runner.measure_train_gradient(inputs, metadata)["per_lead"]
    assert set(report) == {str(lead) for lead in LEADS}
    selected = slice(0, 4)
    z, labels = logit[selected].astype(np.float64), net[selected, 0] > 0.
    h = hidden[selected].astype(np.float64)
    ones = np.ones(len(z), dtype=np.float64)
    e = np.array([_central_derivative(z, labels, direction) * len(z) for direction in np.eye(len(z))])
    mean_h = h.mean(axis=0)
    expected_bias = _central_derivative(z, labels, ones)
    expected_gradient = [_central_derivative(z, labels, column) for column in h.T]
    expected_centered = [_central_derivative(z, labels, column - mean) for column, mean in zip(h.T, mean_h)]
    for summary in report.values():
        assert [summary[key] for key in ("known", "known_nonzero", "DOWN", "EXACT_ZERO", "UP", "UNKNOWN")] == [
            5, 4, 2, 1, 2, 1,
        ]
        assert summary["mean_residual"] == pytest.approx(expected_bias, abs=1e-10)
        assert summary["residual_rms"] == pytest.approx(np.sqrt(np.mean(e**2)), abs=1e-10)
        np.testing.assert_allclose(summary["gradient"], expected_gradient, atol=1e-10, rtol=0)
        np.testing.assert_allclose(summary["level_gradient"], expected_bias * mean_h, atol=1e-10, rtol=0)
        np.testing.assert_allclose(summary["centered_gradient"], expected_centered, atol=1e-10, rtol=0)


def test_opposing_period_gradients_are_distinct_from_small_residual_or_no_local_gradient(monkeypatch):
    hidden = np.zeros((8, 128), dtype=np.float32)
    hidden[:, 0] = np.tile([-1., -1., 2., 2.], 2)
    hidden[:, 1] = 3.
    net = np.empty((len(hidden), len(LEADS)), dtype=np.float64)
    signs = np.array([-1., -1., -1., 1.])
    net[:, 0] = net[:, 1] = np.r_[signs, -signs]
    net[:, 2] = np.tile([-1., 1., -1., 1.], 2)
    net[:, 3] = np.nan
    net[:, 4] = 0.
    known = np.isfinite(net)
    logits = np.zeros(net.shape, dtype=np.float32)
    logits[:, 1] = 60. * net[:, 1]
    clock = _clock("2024-01-02T00:00", "2024-01-02T00:05", "2024-01-02T00:10", "2024-01-02T00:15",
                   "2025-02-03T00:00", "2025-02-03T00:05", "2025-02-03T00:10", "2025-02-03T00:15")
    inputs = (hidden, logits, net, known, clock)
    snapshots = deepcopy(inputs)
    for array in inputs:
        array.setflags(write=False)

    def forbidden(*_args, **_kwargs):
        pytest.fail("The analytic audit attempted to load an archive or fit a reader")

    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(readout.residual, "_fit", forbidden)
    result = work.analyze(*inputs, LEADS)
    cancelled, small, flat, unknown, equal = (result["per_lead"][str(lead)] for lead in LEADS)

    assert cancelled["residual_rms"] == .5
    assert cancelled["gradient_l2"] == cancelled["centered_gradient_l2"] == 0.
    first, last = (cancelled["months"][month] for month in ("2024-01", "2025-02"))
    assert first["mean_residual"] == .25 and last["mean_residual"] == -.25
    for month in (first, last):
        assert month["gradient_l2"] == pytest.approx(np.hypot(.25, .75))
        assert month["centered_gradient_l2"] == pytest.approx(.375)
    for key in ("monthly_cancellation", "yearly_cancellation"):
        assert cancelled[key]["raw_ratio"] == cancelled[key]["centered_ratio"] == 0.

    # The derivative for a correct +60 UP must survive F64 rounding of sigmoid(60) to 1.
    tiny = _central_derivative(np.array([-60.]), np.array([False]), np.ones(1))
    assert small["residual_rms"] == pytest.approx(tiny, rel=1e-8, abs=0.)
    assert small["saturated_low"] == small["saturated_high"] == 4
    for month in small["months"].values():
        expected_norm = 2. * tiny * np.hypot(.25, .75)
        assert month["gradient_l2"] == pytest.approx(expected_norm, rel=1e-8, abs=0.)
    assert flat["residual_rms"] == .5
    assert all(month["gradient_l2"] == month["centered_gradient_l2"] == 0. for month in flat["months"].values())
    assert flat["monthly_cancellation"]["raw_ratio"] is None
    assert flat["monthly_cancellation"]["centered_ratio"] is None
    assert unknown["UNKNOWN"] == equal["EXACT_ZERO"] == len(hidden)
    for empty in (unknown, equal):
        assert empty["known_nonzero"] == 0
        assert empty["mean_residual"] is None and empty["gradient"] is None
    for array, before in zip(inputs, snapshots):
        np.testing.assert_array_equal(array, before)
