"""Synthetic chronological axis and forward-only AUX0 capture checks."""

from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from gx1.audit import native_m5_frozen_sequence_cache_axes_v1 as axis_owner
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_price_fact_aux0_later_capture_work_v1 as work
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


TICK = targets.TICK_NS
DAY = 288 * TICK
WIDTH = 3


def _digest(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _calendar():
    # Twenty eligible rows and two explicit boundary exclusions per month.
    # The first excluded row matures at the cutoff exactly, not before it.
    candidates = np.concatenate([
        cutoff - DAY + np.arange(-20, 2, dtype=np.int64) * TICK
        for cutoff in later.MONTH_EDGES[1:]
    ])
    expected = np.tile(np.r_[np.ones(20, dtype=np.bool_), [False, False]], 5)
    clock = np.r_[later.LOWER_NS - TICK, candidates, later.UPPER_NS]
    rows = np.arange(len(clock), dtype=np.int64)
    candidate_rows = rows[1:-1]
    ready = np.zeros(len(rows), dtype=np.bool_)
    ready[candidate_rows[expected]] = True
    snapshot_axes = {"synthetic": True}
    provider = SimpleNamespace(issue_ns=clock, source_row=rows, input_ready=ready,
                               surfaces={"axes": snapshot_axes, "retained_issue_rows": rows})
    coverage = {"candidate_rows": len(candidates), "first_issue_ns": int(candidates[0]),
                "last_issue_ns": int(candidates[-1]), "issue_ns_sha256": _digest(candidates),
                "source_rows_sha256": _digest(candidate_rows), "score_mature_sha256": _digest(expected),
                "by_score_month": {
                    name: {"start_ns": later.MONTH_EDGES[index], "end_exclusive_ns": later.MONTH_EDGES[index + 1],
                           "candidate_rows": 22, "mature_score_rows": 20, "immature_excluded_rows": 2}
                    for index, name in enumerate(later.MONTHS)
                }}
    axes = {"issue_ns": candidates[expected], "source_rows": candidate_rows[expected]}
    return provider, coverage, axes


class Backbone(nn.Module):
    def forward(self, values):
        return {"entry_q_timeframe_hidden": torch.stack((values, values + 100.0), dim=1)}


class PriceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.research_objective = {"d_model": WIDTH}
        self.backbone = Backbone()
        self.readout = nn.Module()
        self.readout.price_fact_heads = nn.ModuleDict({
            name: nn.Linear(WIDTH, len(targets.PRICE_FACT_HORIZONS), bias=False)
            for name in (scores.UP, scores.NONZERO)
        })
        with torch.no_grad():
            self.readout.price_fact_heads[scores.UP].weight.copy_(torch.tensor([1.0, 0.0, 2.0]))
            self.readout.price_fact_heads[scores.NONZERO].weight.copy_(torch.tensor([0.0, -2.0, 1.0]))

    def forward(self, values):
        hidden = self.backbone(values)["entry_q_timeframe_hidden"][:, 0]
        return {name: head(hidden) for name, head in self.readout.price_fact_heads.items()}


def test_monthly_capture_uses_only_strictly_mature_issue_axes(monkeypatch):
    provider, coverage, expected = _calendar()
    monkeypatch.setitem(axis_owner.COHORT_ROWS, "LATER", len(expected["issue_ns"]))
    proof = {"rows": len(expected["issue_ns"]), **{key + "_sha256": _digest(value) for key, value in expected.items()}}
    prepared = {"snapshot_axes": provider.surfaces["axes"], "later_coverage": coverage, "capture_axis": proof}
    result = work._axes(provider, prepared)
    for key in scores.AXES:
        np.testing.assert_array_equal(result[key], expected[key])
    assert len(result["issue_ns"]) == 100
    assert set(result["issue_ns"] + DAY).isdisjoint(later.MONTH_EDGES[1:])
    assert all(cutoff - DAY - TICK in result["issue_ns"] and cutoff - DAY not in result["issue_ns"]
               for cutoff in later.MONTH_EDGES[1:])

    broken = deepcopy(prepared)
    broken["later_coverage"]["score_mature_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="ARCHIVED_LATER_MATURITY_MASK"):
        work._axes(provider, broken)


def test_capture_preserves_exact_batch_tail_hidden_and_both_price_logits(monkeypatch):
    provider, _, axes = _calendar()
    model = PriceModel().eval()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    packet_rows = []
    counts = dict.fromkeys(("NN_forwards", "forward_rows", "provider_packet_gathers"), 0)
    binding = {"synthetic": True}

    def shaped(rows):
        return np.column_stack((rows, rows + 2, rows - 1)).astype(np.float32)

    def model_forward(actual_model, context, take, measured):
        assert actual_model is model and context["provider"] is provider and context["input_binding"] == binding
        assert set(context["target"]) == {"source_rows"}
        assert torch.is_inference_mode_enabled()
        captured_rows = context["target"]["source_rows"][take]
        packet_rows.append(captured_rows.copy())
        measured["NN_forwards"] += 1
        measured["provider_packet_gathers"] += 1
        measured["forward_rows"] += len(take)
        return model(torch.from_numpy(shaped(captured_rows)))

    def forbidden(*_args, **_kwargs):
        pytest.fail("A label payload or mutation opened during synthetic capture")

    monkeypatch.setattr(price, "_price_forward", model_forward)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    arrays, _timings = work._capture_outputs(model, provider, binding, counts, torch.device("cpu"), axes)
    assert [len(rows) for rows in packet_rows] == [96, 4]
    np.testing.assert_array_equal(np.concatenate(packet_rows), axes["source_rows"])
    assert counts == {"NN_forwards": 2, "forward_rows": 100, "provider_packet_gathers": 2}
    for key in scores.AXES:
        np.testing.assert_array_equal(arrays[key], axes[key])
    expected = shaped(axes["source_rows"])
    np.testing.assert_array_equal(arrays["hidden"], expected)
    width = len(targets.PRICE_FACT_HORIZONS)
    for key, column in ((scores.UP, expected[:, 0] + 2 * expected[:, 2]),
                        (scores.NONZERO, -2 * expected[:, 1] + expected[:, 2])):
        np.testing.assert_array_equal(arrays[key], np.broadcast_to(column[:, None], (len(expected), width)))
        assert arrays[key].dtype == np.float32
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("role", ["june_truth", "train_truth", "test_truth"])
def test_capture_rejects_cross_role_payloads_before_open(monkeypatch, role):
    from gx1.audit import native_m5_price_fact_frozen_eval_v1 as evidence_owner

    def forbidden(*_args, **_kwargs):
        pytest.fail("A foreign role reached metadata or payload reading")

    monkeypatch.setattr(evidence_owner, "_read", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    inputs = {name: {"path": f"/synthetic/{name}.json", "sha256": "a" * 64} for name in (
        "aux0_plan", "aux0_result", "aux0_checkpoint_receipt", "aux0_checkpoint", "feature_archive",
        "later_axis_result", "later_axis_terminal",
    )}
    inputs[role] = {"path": "/synthetic/unavailable.npz", "sha256": "b" * 64}
    with pytest.raises(RuntimeError, match="AUX0_LATER_INPUTS"):
        work.prepare(inputs)
