"""Synthetic coverage of the pure two-head TRAIN replay and its archive boundary."""

import numpy as np
import pytest
import torch
from torch.nn import functional

from gx1.audit import native_m5_price_fact_centered_up_train_head_worker_v1 as work


def test_replay_rejects_an_outcome_role_before_metadata(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("metadata access before rejecting the outcome role")

    monkeypatch.setattr(work.frozen, "_read", forbidden)
    inputs = dict.fromkeys(work.INPUT_KEYS)
    with pytest.raises(RuntimeError, match="TRAIN_HEAD_INPUT_ROLES"):
        work.prepare({**inputs, "train_truth": None}, dict.fromkeys(work.METADATA_KEYS))


def test_two_full_width_projections_b96_and_tail22_with_zero_model_work(monkeypatch):
    rows = 118
    monkeypatch.setattr(work, "ROWS", rows)
    monkeypatch.setattr(work, "PACKETS", 2)
    axes = {"issue_ns": work.TRAIN_LOWER_NS + np.arange(rows, dtype=np.int64) * 300_000_000_000,
            "source_rows": np.arange(2000, 2000 + rows, dtype=np.int64)}
    steps = np.arange(1, rows + 1, dtype=np.float32)
    original_hidden = np.zeros((rows, work.HIDDEN_WIDTH), dtype=np.float32)
    original_hidden[:, 0] = steps
    original_hidden[:, 1] = 2 * steps
    coefficients = np.arange(1, work.UP_WIDTH + 1, dtype=np.float32)
    sci005_weight = torch.zeros((work.UP_WIDTH, work.HIDDEN_WIDTH), dtype=torch.float32)
    centered_weight = torch.zeros_like(sci005_weight)
    sci005_weight[:, 0] = torch.from_numpy(coefficients)
    centered_weight[:, 1] = torch.from_numpy(coefficients)
    sci_head = (sci005_weight, torch.full((work.UP_WIDTH,), 1.0, dtype=torch.float32))
    centered_head = (centered_weight, torch.full((work.UP_WIDTH,), -2.0, dtype=torch.float32))
    exact = steps[:, None] * coefficients + 1
    # Numerically distinct values retain exact five-lead ranking and ties.
    archived = np.nextafter(exact, np.float32(np.inf))
    inputs = dict(zip(work.INPUT_KEYS, work.INPUT_KEYS, strict=True))
    metadata = {"sci005_hidden_headers": {key: {"sha256": work.frozen.digest(value)} for key, value in axes.items()},
                "sci005_train_forecast_headers": object()}
    receipts = {work.SCI: {"proof": "sci005"}, work.CENTERED_ON_SCI: {"proof": "centered"}}
    monkeypatch.setattr(work, "prepare", lambda _inputs, _metadata: receipts)
    monkeypatch.setattr(work, "_extract_head", lambda _ref, receipt, _routing, _runtime:
                        sci_head if receipt["proof"] == "sci005" else centered_head)

    def decode(ref, headers, keys):
        if ref == "sci005_hidden":
            assert headers is metadata["sci005_hidden_headers"] and keys == (*work.AXES, "hidden")
            return {**axes, "hidden": original_hidden}
        assert ref == "sci005_train_forecast" and headers is metadata["sci005_train_forecast_headers"]
        assert keys == (*work.AXES, work.UP)
        return {**axes, work.UP: archived}

    def forbidden(*_args, **_kwargs):
        pytest.fail("TRAIN head replay performed non-affine work")

    monkeypatch.setattr(work, "decode_selected", decode)
    monkeypatch.setattr(work.cross.price, "_price_forward", forbidden)
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", forbidden)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: 1024)
    monkeypatch.setattr(work.cuda_owner, "future_cuda_require_runtime", lambda _runtime: None)
    monkeypatch.setattr(work.cuda_owner, "future_cuda_seed_and_runtime", lambda _plan: {"device": "cpu"})
    monkeypatch.setattr(work.cuda_owner, "training_rng", torch.random.get_rng_state)
    actual_linear = functional.linear
    geometry = []

    def linear(hidden, weight, bias):
        assert torch.is_inference_mode_enabled()
        geometry.append((tuple(hidden.shape), hidden.stride(), tuple(weight.shape), tuple(bias.shape)))
        return actual_linear(hidden, weight, bias)

    monkeypatch.setattr(functional, "linear", linear)
    measured, arrays = work.capture(inputs, metadata, runtime={})
    assert geometry == [((96, 128), (640, 1), (288, 128), (288,))] * 2 + [
        ((22, 128), (640, 1), (288, 128), (288,)),
    ] * 2
    assert measured["packets"] == 2 and measured["tail_rows"] == 22
    assert measured["counts"] == {"NN_forwards": 0, "forward_rows": 0, "full_width_affine_calls": 4, "head_replay_rows": 118}
    assert measured["runtime_state_preserved"] and measured["diagonal_order_and_ties_preserved"]
    assert measured["diagonal_proof"]["bit_exact"] is False and measured["sci005_arm_uses_archived_logits"]
    assert measured["target_arrays_decoded"] == measured["june_outcome_arrays_decoded"] == 0
    assert set(arrays) == {*work.AXES, work.SCI, work.CENTERED_ON_SCI}
    for key, value in axes.items():
        np.testing.assert_array_equal(arrays[key], value)
    assert arrays[work.SCI].tobytes() == archived[:, work.LEAD_COLUMNS].tobytes()
    np.testing.assert_array_equal(arrays[work.CENTERED_ON_SCI], 2 * steps[:, None] * coefficients[list(work.LEAD_COLUMNS)] - 2)
    assert all(not value.flags.writeable for value in arrays.values())
