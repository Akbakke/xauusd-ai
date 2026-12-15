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


def test_pre2025_prepare_binds_only_the_existing_three_payloads(monkeypatch):
    gate = cursor.gate
    panels = gate.panels.price_panels()
    checkpoint = {"cursor": cursor.PRE2025_CURSOR, "checkpoint": "2816.pt", "receipt": "receipt"}
    inputs = {
        "feature_archive": "features.npz",
        "feature_snapshot": "snapshot",
        "initial_result": "initial",
        "price_fact_target_arrays": "truth.npz",
        **{name: name for name in cursor.MODEL_DOCUMENTS},
    }
    receipt = {
        "plan": "aux0", "checkpoint": checkpoint["checkpoint"], "cursor": cursor.PRE2025_CURSOR,
        "cursor_semantics": "complete_consecutive_TRAIN_prefix", "selected_canonical_batches": [],
        "proof": dict.fromkeys(gate.june.FULL10, "digest"),
    }
    documents = {
        "gate": {"panels": panels, "inputs": {
            "diagnosis_plan": "diagnosis", "feature_archive": inputs["feature_archive"],
            "train_truth": inputs["price_fact_target_arrays"], "initial_result": inputs["initial_result"],
        }},
        "aux0": {"role": "scientific", "training_objective": {"auxiliary_loss_weight": 0.0}, "inputs": inputs},
        "diagnosis": {"metadata": {"panels": panels, "panel_axes": [{} for _ in panels]},
                      "inputs": {"feature_snapshot": inputs["feature_snapshot"]}},
        "train": {"plan": "gate", "initial_train": {}, "aux0_train": {}},
        "receipt": receipt,
        **{name: {} for name in cursor.MODEL_DOCUMENTS},
    }
    monkeypatch.setattr(gate, "read", documents.__getitem__)
    params = {"gate_plan_ref": "gate", "aux0_plan_ref": "aux0", "train_evidence_ref": "train"}
    prepared = cursor.prepare_pre2025(**params, checkpoint=checkpoint)
    assert prepared["payloads"] == {
        "feature_archive": "features.npz", "train_truth": "truth.npz", "cursor_2816": "2816.pt",
    }
    assert "initial" not in prepared
    with pytest.raises(ValueError, match="EXACT_AUX0_CURSORS"):
        cursor.prepare_pre2025(**params, checkpoint={**checkpoint, "cursor": 3328})
    receipt["proof"].pop("rng_state")
    with pytest.raises(ValueError, match="EXACT_AUX0_PRE2025_FULL10"):
        cursor.prepare_pre2025(**params, checkpoint=checkpoint)


@pytest.mark.parametrize("mixed", [True, False])
def test_pre2025_measures_only_natural_forwards_and_within_panel_pairs(monkeypatch, mixed):
    gate = cursor.gate
    leads = 288
    rows = np.arange(cursor.PANEL_COUNT * gate.BATCH, dtype=np.int64)
    groups = rows // gate.BATCH
    panels = [{"canonical_batch": i} for i in range(cursor.PANEL_COUNT)]
    up = (rows % 2 == 0) if mixed else (groups == 0)
    net = np.broadcast_to(np.where(up[:, None], 1.0, -1.0), (len(rows), leads)).copy()
    trace = {gate.UP: net, gate.NONZERO: np.full_like(net, 8.0), "session": np.full(len(rows), 0.95)}
    truth = {"source_rows": rows, "net_price_known": np.ones_like(net, dtype=bool), "net_change_bps": net}
    counts = dict.fromkeys(("NN_forwards", "provider_packet_gathers", "forward_rows"), 0)
    calls = []
    model = cursor.torch.nn.Linear(1, 1).eval()

    def forward(instance, _provider, sources, _binding, count, target):
        assert instance is model
        assert target is None
        calls.append(sources.copy())
        count["NN_forwards"] += 1
        count["provider_packet_gathers"] += 1
        count["forward_rows"] += len(sources)
        return {key: value[sources] for key, value in trace.items()}

    def archived_natural(take):
        mask = truth["net_price_known"][take]
        positive = up[take].sum()
        negative = len(up[take]) - positive
        return {"natural": {"known": int(mask.sum()), "actual_UP": int(positive) * leads,
                            "comparable_pairs": int(positive * negative) * leads,
                            "AUC_supported_leads": leads if positive and negative else 0}}

    restored = []
    monkeypatch.setattr(cursor, "_train_inputs", lambda _: (None, truth, None, counts))
    monkeypatch.setattr(cursor, "_frozen_model", lambda _: model)
    monkeypatch.setattr(gate, "restore_original", lambda instance, pin, *_: restored.append((instance, pin)))
    monkeypatch.setattr(gate, "forward", forward)
    pin = {"cursor": 2816, "checkpoint": "2816.pt"}
    prepared = {
        "aux0_plan_ref": "aux0", "aux0_plan": {}, "checkpoints": (pin,), "panels": panels,
        "payloads": {"feature_archive": "features.npz", "train_truth": "truth.npz", "cursor_2816": "2816.pt"},
        "archived_final": {"panel": {str(i): archived_natural(groups == i) for i in range(len(panels))},
                           "pooled": archived_natural(slice(None))}, "train_evidence_ref": "train",
    }
    result = cursor.measure_pre2025(prepared)
    report = result["pre2025_train"]
    assert result["cursor"] == 2816 and result["updates"] == 0 and result["test_data_used"] is False
    assert len(calls) == cursor.PRE2025_FORWARDS == 5
    assert np.array_equal(np.concatenate(calls), rows)
    assert restored == [(model, pin)]
    assert report["pooled"]["natural"]["session_mass"] == pytest.approx(0.95)
    assert report["pooled"]["natural"]["pair_weighted_UP_AUC"] == 1.0
    assert report["within_panel_pair_weighted_UP_AUC"] == (1.0 if mixed else None)
    assert report["within_panel_comparable_pairs"] == (len(panels) * (gate.BATCH // 2) ** 2 * leads if mixed else 0)
