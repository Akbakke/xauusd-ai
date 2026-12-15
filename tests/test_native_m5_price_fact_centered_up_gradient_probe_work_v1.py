"""Synthetic CPU witnesses for the real AUX0 centered-UP probe worker."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gx1.audit import native_m5_price_fact_centered_up_gradient_probe_work_v1 as work
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS
from gx1.contracts.native_m5_price_fact_objective_v1 import PRICE_FACT_OUTPUT_KEYS
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_ARRAY_DTYPES, PRICE_FACT_HORIZONS, TICK_NS
from tests.test_native_m5_price_fact_objective_v1 import price_truth_case


WIDTH = 128
LEAD_COLUMNS = (0, 2, 11, 47, 287)
UP_KEY = PRICE_FACT_OUTPUT_KEYS[-1]


class _Surrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.entry_q_joint_in = nn.Linear(4 * WIDTH, WIDTH)
        self.readout = nn.Module()
        self.readout.price_fact_heads = nn.ModuleDict({
            key: nn.Linear(WIDTH, len(PRICE_FACT_HORIZONS)) for key in PRICE_FACT_OUTPUT_KEYS
        })
        self.readout.auxiliary = nn.Linear(WIDTH, 1)

    def trainable_named_parameters(self):
        return tuple((name, value) for name, value in self.named_parameters() if value.requires_grad)

    def forward(self, projection_input):
        projection_output = self.backbone.entry_q_joint_in(projection_input)
        hidden = F.gelu(projection_output)[:, 0, :]
        output = {key: head(hidden) for key, head in self.readout.price_fact_heads.items()}
        output["activity_logits"] = self.readout.auxiliary(hidden)
        return output, hidden, projection_output


def _truth(rows):
    start = int(np.datetime64("2025-12-27T00:00", "ns").astype(np.int64))
    truth = price_truth_case(start + np.arange(rows, dtype=np.int64) * TICK_NS)
    net = truth["net_change_bps"]
    net.fill(np.nan)
    eligible = LEAD_COLUMNS if rows == 96 else LEAD_COLUMNS[:3]
    net[:, eligible] = 3.
    net[0, eligible] = -2.
    net[2, LEAD_COLUMNS[:3]] = 0.
    net[3, LEAD_COLUMNS[:3]] = np.nan
    net[:, 1] = np.where(np.arange(rows) % 2 == 0, -4., 2.)
    truth["net_price_known"][:] = np.isfinite(net)
    return truth


def _compare(rows, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(66)
        model = _Surrogate().eval()
        projection_input = torch.randn(rows, 5, 4 * WIDTH, dtype=torch.float32, requires_grad=True)
    before = deepcopy(model.state_dict())
    modes = {name: module.training for name, module in model.named_modules()}
    truth = _truth(rows)
    output, hidden, projection_output = model(projection_input)
    original_autograd_grad = torch.autograd.grad
    calls = []

    def observed_grad(outputs, inputs, *args, **kwargs):
        result = original_autograd_grad(outputs, inputs, *args, **kwargs)
        calls.append((tuple(inputs), result))
        return result

    def forbidden(*_args, **_kwargs):
        pytest.fail("The frozen probe attempted a training or optimizer operation")

    monkeypatch.setattr(torch.autograd, "grad", observed_grad)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    report = work.compare(model, output, hidden, projection_input, projection_output, truth,
                          fit_rms_bps=torch.ones(len(PRICE_FACT_HORIZONS), dtype=torch.float64),
                          fold_upper_ns=TRAIN_UPPER_NS, fit_rows=354_550, train_M=212_730_000)
    assert len(calls) == 2
    assert {name: module.training for name, module in model.named_modules()} == modes
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert all(value.grad is None for value in model.parameters()) and projection_input.grad is None
    return report, calls, output, model, truth


@pytest.mark.parametrize("rows", [96, 22])
def test_paired_probe_preserves_direct_vjps_and_leaves_unsupported_tail_untouched(rows, monkeypatch):
    report, calls, output, model, truth = _compare(rows, monkeypatch)
    assert report["forward_rows"] == rows and report["autograd_grad_calls"] == 2
    assert report["exact_forward_and_loss"] and report["exact_direct_output_and_bias_vjps"]
    assert report["exact_untouched_up_rows"]
    assert report["mixed_leads"] == ([5, 15, 60, 240, 1440] if rows == 96 else [5, 15, 60])

    original_inputs, original_gradients = calls[0]
    routed_inputs, routed_gradients = calls[1]
    up_position = next(index for index, value in enumerate(original_inputs) if value is output[UP_KEY])
    assert routed_inputs[up_position] is not output[UP_KEY]
    raw, routed = original_gradients[up_position], routed_gradients[up_position]
    first, second = ({id(value): gradient for value, gradient in zip(inputs, gradients, strict=True)}
                     for inputs, gradients in calls)
    known_nonzero = truth["net_price_known"] & (truth["net_change_bps"] != 0.)
    assert torch.equal(raw, routed)
    assert torch.count_nonzero(raw[~torch.from_numpy(known_nonzero)]) == 0
    assert torch.count_nonzero(raw[:, 1]) == rows
    assert first[id(output["activity_logits"])] is None
    assert second[id(output["activity_logits"])] is None

    head = model.readout.price_fact_heads[UP_KEY]
    native_weight, routed_weight = first[id(head.weight)], second[id(head.weight)]
    projection = id(model.backbone.entry_q_joint_in.weight)
    assert not torch.equal(first[projection], second[projection])
    eligible = LEAD_COLUMNS if rows == 96 else LEAD_COLUMNS[:3]
    off = [index for index in range(len(PRICE_FACT_HORIZONS)) if index not in eligible]
    assert torch.equal(native_weight[off], routed_weight[off])
    assert torch.all((native_weight[list(eligible)] != routed_weight[list(eligible)]).any(dim=1))
    if rows == 22:
        assert torch.count_nonzero(native_weight[list(LEAD_COLUMNS[3:])]) == 0


def test_prepare_rejects_unexpected_payload_role_without_io(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Invalid witness input roles reached file access")

    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", forbidden)
        patch.setattr(Path, "open", forbidden)
        patch.setattr(torch, "load", forbidden)
        patch.setattr(np, "load", forbidden)
        with pytest.raises(RuntimeError, match="CENTERED_UP_PROBE_INPUTS"):
            work.prepare({"test_truth": {"path": "/synthetic/SEALED.npz", "sha256": "a" * 64}})


@pytest.mark.parametrize("fault", ["source_axis", "support"])
def test_decoded_train_packet_must_match_the_pinned_axes_and_support(fault, monkeypatch):
    truth = _truth(96)
    binding = {"path": "/synthetic/TRAIN_PRICE.npz", "sha256": "b" * 64}
    headers = {"bound_to_train": True}
    panel = {
        "rows": 96,
        **{f"{key}_sha256": sha256(truth[key].tobytes()).hexdigest() for key in ("issue_ns", "source_rows")},
        "support": {
            str(lead): {"DOWN": 1, "EXACT_ZERO": int(lead <= 60), "UP": 93 if lead <= 60 else 95,
                        "UNKNOWN": int(lead <= 60)}
            for lead in (5, 15, 60, 240, 1440)
        },
    }
    prepared = {"docs": {"price_fact_task_contract": {"array_headers": headers, "fit_cutoff_ns": TRAIN_UPPER_NS}},
                "panels": {0: panel}}
    calls = []

    def decode(received, registered, keys):
        assert received == binding and registered == headers and tuple(keys) == tuple(PRICE_FACT_ARRAY_DTYPES)
        calls.append(received)
        return truth

    monkeypatch.setattr(work, "decode_selected", decode)
    inputs = {"train_truth": binding}
    assert set(work._packets(inputs, prepared)) == {0}
    if fault == "source_axis":
        truth["source_rows"] += 100
    else:
        truth["net_change_bps"][1, LEAD_COLUMNS[-1]] = -2.
    with pytest.raises(RuntimeError, match="CENTERED_UP_PROBE_BINARY_BATCH_IDENTITY"):
        work._packets(inputs, prepared)
    assert calls == [binding, binding]
