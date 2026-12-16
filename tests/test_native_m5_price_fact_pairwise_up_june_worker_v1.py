"""Synthetic forecast-phase, native geometry and durable baseline checks."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional

from gx1.audit import native_m5_price_fact_pairwise_up_june_worker_v1 as work


def _headers(arrays):
    return {key: {"shape": list(value.shape), "dtype": value.dtype.str, "sha256": work.june.frozen.digest(value)}
            for key, value in arrays.items()}


def test_prepare_opens_no_numerical_json_and_forecast_keeps_exact_reference_bits(monkeypatch):
    rows = 168
    monkeypatch.setattr(work, "ROWS", rows)
    monkeypatch.setattr(work, "PACKETS", 2)
    axes = {"issue_ns": work.june.frozen.contract.LOWER_NS + 300_000_000_000 * np.arange(rows, dtype=np.int64),
            "source_rows": np.arange(6000, 6000 + rows, dtype=np.int64)}
    axis_headers = _headers(axes)
    monkeypatch.setattr(work, "AXIS_SHA", {key: axis_headers[key]["sha256"] for key in work.AXES})
    hidden = np.zeros((rows, work.HIDDEN_WIDTH), dtype=np.float32)
    hidden[:, 0] = np.arange(rows, dtype=np.float32)
    original = np.zeros((rows, 288), dtype=np.float32)
    original[0, work.LEAD_COLUMNS[0]] = -0.0
    persistence = np.full((rows, len(work.LEAD_MINUTES)), 0.5, dtype=np.float32)
    persistence[-1, -1] = -0.0
    hidden_headers = _headers({**axes, "hidden": hidden})
    original_headers = {**_headers({**axes, work.UP: original}), **{str(i): {} for i in range(13)}}
    inputs = {key: {"path": f"/input/{key}.npz", "sha256": "0" * 64} for key in work.INPUT_KEYS}
    train_path = work.host.EVIDENCE / work.TRAIN_NAME / "FROZEN_HEADS.json"
    persistence_path = work.host.EVIDENCE / work.PERSISTENCE_NAME / "FORECAST.json"
    metadata = {"june_hidden_headers": hidden_headers, "sci005_forecast_headers": original_headers,
                "train_heads": {"path": str(train_path), "sha256": "0" * 64},
                "persistence_forecast": {"path": str(persistence_path), "sha256": "0" * 64}}
    weight = np.zeros((len(work.LEAD_MINUTES), work.HIDDEN_WIDTH), dtype=np.float32)
    bias = np.arange(len(work.LEAD_MINUTES), dtype=np.float32)
    weight[:, 0] = np.arange(1, len(work.LEAD_MINUTES) + 1, dtype=np.float32)
    train_packets = work.june.CURSOR

    def frozen(value):
        return {"float32": value.tolist(), "sha256": work.june.frozen.digest(value), "step": train_packets}

    archives = {
        str(train_path): {
            "plan": {"path": work.TRAIN_NAME + "_PLAN.json"}, "TRAIN_only": True, "scoring_started": False,
            "heads": {"schema_version": "gx1_native_m5_price_fact_pairwise_up_frozen_heads_v1",
                      "lead_minutes": list(work.LEAD_MINUTES),
                      "arms": {"ordinary": {"weight": frozen(weight), "bias": frozen(bias)},
                               "pairwise": {"weight": frozen(-weight), "bias": frozen(bias)}}},
            "measured": {"rows": work.PRICE_TRAIN_ROWS, "batches_per_arm": train_packets,
                         "optimizer_updates": dict.fromkeys(work.ARMS, train_packets),
                         "frozen_state_preserved_in_forecast": True, "NN_forwards": 0,
                         "june_outcome_rows_read": 0, "test_data_used": False},
        },
        str(persistence_path): {
            "plan": {"path": work.PERSISTENCE_NAME + "_PLAN.json"}, "lead_minutes": list(work.LEAD_MINUTES),
            "june_outcome_rows_read": 0, "axis_proof": {"source_upper_ns": work.june.frozen.contract.UPPER_NS},
            "payload_paths_before_truth": [inputs["sci005_forecast"]["path"]],
            "up_logit_float32": persistence.tolist(), "up_logit_sha256": work.june.frozen.digest(persistence),
        },
    }
    guard = {"enabled": True, "physical_payload_opens": {}, "denied_attempts": 0}
    json_opens = []

    def typed(ref, expected=None):
        path = Path(ref["path"])
        assert expected is None or expected == path
        return path

    def read(ref, expected):
        path = str(typed(ref, expected))
        json_opens.append(path)
        return archives[path]

    def decode(ref, headers, keys):
        path = ref["path"]
        assert guard["active_inputs"] == [path]
        guard["physical_payload_opens"][path] = 1
        if ref == inputs["june_hidden"]:
            assert headers is hidden_headers and keys == (*work.AXES, "hidden")
            return {**axes, "hidden": hidden}
        assert ref == inputs["sci005_forecast"] and headers is original_headers and keys == (*work.AXES, work.UP)
        return {**axes, work.UP: original}

    def forbidden(*_args, **_kwargs):
        pytest.fail("No optimizer, checkpoint or encoder is permitted in forecast")

    actual_linear = functional.linear
    shapes = []

    def linear(features, weight, bias):
        assert torch.is_inference_mode_enabled() and features.device.type == "cpu"
        shapes.append((tuple(features.shape), tuple(weight.shape), tuple(bias.shape)))
        return actual_linear(features, weight, bias)

    monkeypatch.setattr(work.host, "typed", typed)
    monkeypatch.setattr(work.host, "read", read)
    monkeypatch.setattr(work, "decode_selected", decode)
    monkeypatch.setattr(work.price, "_price_forward", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", forbidden)
    monkeypatch.setattr(functional, "linear", linear)
    work.prepare(inputs, metadata)
    assert json_opens == [] and guard["physical_payload_opens"] == {}
    with pytest.raises(ValueError, match="PREOUTCOME_ROLES"):
        work.prepare({**inputs, "june_truth": {}}, metadata)
    packet, measured = work.forecast(inputs, metadata, guard)
    assert json_opens == [str(train_path), str(persistence_path)] and guard["active_inputs"] == []
    assert shapes == [((96, 128), (5, 128), (5,))] * 2 + [((72, 128), (5, 128), (5,))] * 2
    assert measured["head_affine_calls"] == 4 and measured["NN_forwards"] == measured["optimizer_updates"] == 0
    assert measured["cpu_rng_preserved"] and measured["frozen_state_preserved"]
    np.testing.assert_array_equal(packet["ordinary"], hidden[:, :1] * weight[:, 0] + bias)
    np.testing.assert_array_equal(packet["pairwise"], -hidden[:, :1] * weight[:, 0] + bias)
    assert packet["sci005"].tobytes() == original[:, work.LEAD_COLUMNS].tobytes()
    assert packet["persistence"].tobytes() == persistence.tobytes()
    assert all(value.flags.c_contiguous and not value.flags.writeable for value in packet.values())

    archives[str(persistence_path)]["up_logit_float32"][-1][-1] = 0.0
    guard["physical_payload_opens"].clear()
    with pytest.raises(ValueError, match="EXACT_FINITE_FROZEN_F32"):
        work.forecast(inputs, metadata, guard)
    assert guard["physical_payload_opens"] == {}
