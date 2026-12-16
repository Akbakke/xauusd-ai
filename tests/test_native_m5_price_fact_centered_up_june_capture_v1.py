"""Focused synthetic checks of the frozen June capture boundary."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_price_fact_centered_up_june_capture_v1 as work


def _axes(rows):
    return {
        "issue_ns": work.frozen.contract.LOWER_NS + np.arange(rows, dtype=np.int64) * 300_000_000_000,
        "source_rows": np.arange(1000, 1000 + rows, dtype=np.int64),
    }


def _headers(arrays):
    return {
        key: {"shape": list(value.shape), "dtype": value.dtype.str, "sha256": work.frozen.digest(value)}
        for key, value in arrays.items()
    }


def test_capture_admits_no_truth_role_and_reads_only_registered_axes(monkeypatch):
    expected = _axes(3)
    headers = _headers(expected)
    inputs = dict.fromkeys(work.INPUT_KEYS, object())

    def forbidden(*_args, **_kwargs):
        pytest.fail("unexpected metadata read before input roles are checked")

    monkeypatch.setattr(work.frozen, "_read", forbidden)
    with pytest.raises(RuntimeError, match="CENTERED_JUNE_INPUT_ROLES"):
        work.prepare({**inputs, "june_truth": object()})

    def decode(ref, registered_headers, keys):
        assert ref is inputs["june_axis"] and registered_headers is headers
        assert keys == ("issue_ns", "source_rows")
        return expected

    monkeypatch.setattr(work, "ROWS", len(expected["issue_ns"]))
    monkeypatch.setattr(work, "decode_selected", decode)
    assert work._read_axes(inputs, headers) is expected
    expected["issue_ns"][-1] = work.frozen.contract.UPPER_NS
    headers.update(_headers(expected))
    with pytest.raises(RuntimeError, match="CENTERED_JUNE_EXACT_FROZEN_ISSUE_AND_SOURCE_CLOCK"):
        work._read_axes(inputs, headers)


def test_all_native_outputs_are_copied_from_one_forward_per_packet(monkeypatch):
    axes = _axes(100)
    monkeypatch.setattr(work, "ROWS", len(axes["issue_ns"]))
    old = work.price._old()
    fields = (*old.JOINT_OUTPUT_KEYS, *old.DIRECTION_PATH_KEYS, *work.price.PRICE_KEYS)
    expected = {
        key: np.ascontiguousarray((axes["source_rows"][:, None] + index).astype(np.float32))
        for index, key in enumerate(fields)
    }
    expected["joint_path_prediction_valid"] = expected["joint_path_prediction_valid"] % 2 == 0
    expected["net_price_up_logit"][0, 0] = -0.0
    headers = _headers({**axes, **expected})
    provider, binding, model = object(), object(), object()
    packets = []
    counts = dict.fromkeys(work.COUNT_KEYS, 0)

    def forward(received, context, take, measured):
        assert received is model and context["provider"] is provider and context["input_binding"] is binding
        assert list(context["target"]) == ["source_rows"]
        assert context["target"]["source_rows"] is axes["source_rows"]
        assert measured is counts and torch.is_inference_mode_enabled()
        packets.append(take.copy())
        return {key: torch.from_numpy(value[take]) for key, value in expected.items()}

    monkeypatch.setattr(work.price, "_price_forward", forward)
    arrays = work._capture_outputs(model, provider, binding, counts, torch.device("cpu"), axes, headers)
    assert len(arrays) == 16 and set(work.QUIET_FIELDS) <= set(arrays)
    assert [len(take) for take in packets] == [96, 4]
    np.testing.assert_array_equal(np.concatenate(packets), np.arange(work.ROWS))
    for key, value in {**axes, **expected}.items():
        assert arrays[key].dtype == value.dtype and arrays[key].tobytes() == value.tobytes()

    expected["direction_path_quiet_up_logit"][-1, 0] = np.nan
    with pytest.raises(RuntimeError, match="CENTERED_JUNE_FORWARD_HEADER_OR_VALUE:direction_path_quiet_up_logit"):
        work._capture_outputs(model, provider, binding, counts, torch.device("cpu"), axes, headers)
