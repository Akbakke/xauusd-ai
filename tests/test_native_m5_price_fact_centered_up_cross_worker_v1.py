"""Synthetic rank/tie and full-width affine checks for the frozen June cross."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional

from gx1.audit import native_m5_price_fact_centered_up_cross_worker_v1 as work


def test_diagonal_allows_distinct_bits_only_with_same_order_and_ties():
    archived = np.array([[-2, 0], [1, 0], [4, 5]], dtype=np.float32)
    exact = work._diagonal_proof(archived, archived)
    assert exact == {"bit_exact": True, "stable_order_exact": True, "ties_exact": True, "max_abs_difference": 0.0}

    replay = np.nextafter(archived, np.float32(np.inf))
    shifted = work._diagonal_proof(replay, archived)
    assert shifted["stable_order_exact"] and shifted["ties_exact"]
    assert not shifted["bit_exact"] and shifted["max_abs_difference"] > 0.0


@pytest.mark.parametrize("break_tie", [False, True])
def test_diagonal_rejects_an_inversion_and_an_untied_stable_order(break_tie):
    archived = np.array([[0, 4], [0, 1], [4, 0]], dtype=np.float32)
    replay = archived.copy()
    if break_tie:
        replay[1, 0] = np.nextafter(np.float32(0), np.float32(1))
        np.testing.assert_array_equal(np.argsort(replay, axis=0, kind="stable"),
                                      np.argsort(archived, axis=0, kind="stable"))
    else:
        replay[0, 1], replay[1, 1] = replay[1, 1], replay[0, 1]
    with pytest.raises(RuntimeError, match="CROSS_ARCHIVED_DIAGONAL_ORDER_AND_TIES"):
        work._diagonal_proof(replay, archived)


class _Backbone(nn.Module):
    def forward(self, hidden):
        return {"entry_q_timeframe_hidden": torch.stack((hidden, hidden, hidden, hidden, hidden), dim=1)}


def test_both_crosses_use_full_width_affine_native_m5_strides_and_original_axes(monkeypatch):
    rows = 100
    monkeypatch.setattr(work, "ROWS", rows)
    model = nn.Module()
    model.backbone = _Backbone()
    model.readout = nn.Module()
    model.readout.price_fact_heads = nn.ModuleDict({work.UP: nn.Linear(work.HIDDEN_WIDTH, work.UP_WIDTH)})
    center_head = model.readout.price_fact_heads[work.UP]
    coefficients = torch.arange(1, work.UP_WIDTH + 1, dtype=torch.float32)
    with torch.no_grad():
        center_head.weight.zero_()
        center_head.weight[:, 0] = coefficients
        center_head.bias.fill_(-2)
    old_weight = torch.zeros_like(center_head.weight)
    old_weight[:, 1] = coefficients
    old_bias = torch.full_like(center_head.bias, 3)
    issue = np.arange(1001, 1001 + rows, dtype=np.int64)
    source = np.arange(2001, 2001 + rows, dtype=np.int64)
    step = np.arange(rows, dtype=np.float32)
    old_hidden = np.zeros((rows, work.HIDDEN_WIDTH), dtype=np.float32)
    old_hidden[:, :2] = np.column_stack((9 - step, 2 + step))
    live_hidden = np.zeros_like(old_hidden)
    live_hidden[:, :2] = np.column_stack((step, 2 * step))
    forecasts = {"source_rows": source, "issue_ns": issue,
                 **{key: np.zeros((rows, 5, 1), dtype=np.float32) for key in work.june.QUIET_FIELDS}}
    provider, binding = object(), object()
    counts = dict()
    packets, geometry = [], []

    def forward(received, ctx, take, measured):
        assert torch.is_inference_mode_enabled()
        assert received is model and measured is counts
        assert set(ctx["target"]) == {"source_rows"} and ctx["target"]["source_rows"] is source
        assert ctx["provider"] is provider and ctx["input_binding"] is binding
        packets.append(source[take])
        hidden = model.backbone(torch.from_numpy(live_hidden[take]))["entry_q_timeframe_hidden"][:, 0]
        return {work.UP: center_head(hidden), **{key: torch.from_numpy(forecasts[key][take]) for key in work.june.QUIET_FIELDS}}

    original_linear = functional.linear

    def linear(values, weight, bias):
        geometry.append((tuple(values.shape), values.stride(), tuple(weight.shape), tuple(bias.shape)))
        return original_linear(values, weight, bias)

    monkeypatch.setattr(work.price, "_price_forward", forward)
    monkeypatch.setattr(functional, "linear", linear)
    captured = work._forward(model, provider, binding, counts, old_hidden, (old_weight, old_bias), forecasts, forecasts)
    np.testing.assert_array_equal(np.concatenate(packets), source)
    width = work.HIDDEN_WIDTH
    assert geometry == [((96, width), (5 * width, 1), (288, width), (288,))] * 4 + [
        ((4, width), (5 * width, 1), (288, width), (288,)),
    ] * 4
    lead_coefficient = coefficients.numpy()[list(work.LEAD_COLUMNS)]
    for key, column, bias in ((work.CENTERED, live_hidden[:, 0], -2), (work.SCI, old_hidden[:, 1], 3),
                              (work.CENTERED_ON_SCI, old_hidden[:, 0], -2), (work.SCI_ON_CENTERED, live_hidden[:, 1], 3)):
        assert captured[key].dtype == np.float32
        np.testing.assert_array_equal(captured[key], column[:, None] * lead_coefficient + bias)

    broken = {**forecasts, "direction_path_quiet_up_logit": forecasts["direction_path_quiet_up_logit"].copy()}
    broken["direction_path_quiet_up_logit"][-1, 0, 0] = -0.0
    with pytest.raises(RuntimeError, match="CROSS_UNCHANGED_NATIVE:direction_path_quiet_up_logit"):
        work._forward(model, provider, binding, counts, old_hidden, (old_weight, old_bias), forecasts, broken)
