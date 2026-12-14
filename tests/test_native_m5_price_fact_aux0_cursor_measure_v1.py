import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_aux0_cursor_measure_v1 as cursor


def test_same_five_b96_panels_for_initial_natural_and_clamped(monkeypatch):
    rows = np.arange(cursor.PANEL_COUNT * cursor.gate.BATCH, dtype=np.int64) + 1024
    initial_gate = np.linspace(0.1, 0.4, len(rows), dtype=np.float32)
    calls = []

    def forward(_model, _provider, panel, _binding, _counts, target):
        calls.append((panel.copy(), None if target is None else target.numpy().copy()))
        return {"row": panel}

    monkeypatch.setattr(cursor.gate, "forward", forward)
    assert np.array_equal(cursor._outputs(None, None, rows, None, {})["row"], rows)
    for _ in cursor.CURSORS:
        assert np.array_equal(cursor._outputs(None, None, rows, None, {})["row"], rows)
        assert np.array_equal(cursor._outputs(None, None, rows, None, {}, initial_gate)["row"], rows)
    assert len(calls) == cursor.FORWARDS == 25
    for i, (panel, target) in enumerate(calls):
        left = i % cursor.PANEL_COUNT * cursor.gate.BATCH
        window = slice(left, left + cursor.gate.BATCH)
        assert np.array_equal(panel, rows[window])
        if i // cursor.PANEL_COUNT in (2, 4):
            assert np.array_equal(target, initial_gate[window])
        else:
            assert target is None
    with pytest.raises(ValueError, match="EXACT_AUX0_FORWARD_AXES"):
        cursor._outputs(None, None, rows[:-1], None, {})
    with pytest.raises(ValueError, match="EXACT_AUX0_FORWARD_AXES"):
        cursor._outputs(None, None, rows, None, {}, initial_gate[:-1])


def test_cursor_readout_preserves_truth_support_and_projection_terms():
    gate = cursor.gate
    leads = 288
    zeros = np.zeros((leads, 2))
    weights = np.tile([0.125, 0.5], (leads, 1))
    price_bias = np.full(leads, 0.25)
    nonzero_bias = np.full(leads, 8.0)
    fitted = {gate.UP: (weights, price_bias), gate.NONZERO: (zeros, nonzero_bias)}
    factory = {gate.UP: (zeros, np.zeros(leads)), gate.NONZERO: (zeros, nonzero_bias)}

    def outputs(hidden, session, projection):
        return {
            **{key: hidden @ matrix.T + bias for key, (matrix, bias) in projection.items()},
            "session": np.full(len(hidden), session),
            "hidden": hidden,
        }

    initial_hidden = np.array([[0.0, 1.0], [1.0, -1.0], [2.0, -1.0]])
    shifted = initial_hidden + np.array([0.0, 0.5])
    initial = outputs(initial_hidden, 0.2, factory)
    clamped = outputs(shifted, 0.2, fitted)
    natural = outputs(shifted + np.array([0.5, 0.0]), 0.95, fitted)
    truth = {
        "net_price_known": np.tile([[True], [True], [False]], (1, leads)),
        "net_change_bps": np.tile([[1.0], [-1.0], [np.nan]], (1, leads)),
    }
    report = cursor._scored(natural, clamped, initial, fitted, factory, truth)
    assert report["natural"]["session_mass"] == pytest.approx(0.95)
    assert report["clamped"]["session_mass"] == pytest.approx(0.2)
    assert report["natural"]["known"] == report["clamped"]["known"] == 576
    assert report["natural"]["pair_weighted_UP_AUC"] == report["clamped"]["pair_weighted_UP_AUC"] == 1.0
    terms = report["UP_projection"]
    assert terms["explicit_delta_b"]["known_mean"] == pytest.approx(0.25)
    assert terms["gate_effect_W_delta_h"]["known_mean"] == pytest.approx(0.0625)
    assert terms["residual_representation_W_delta_h"]["known_mean"] == pytest.approx(0.25)
    valid = {"pooled": report, "panel": {"0": report}}
    cursor._verify_support(valid, valid)
    with pytest.raises(ValueError, match="EXACT_AUX0_REPORT_SUPPORT"):
        cursor._verify_support(valid, {"pooled": {**report, "natural": {"known": 0}}, "panel": valid["panel"]})
