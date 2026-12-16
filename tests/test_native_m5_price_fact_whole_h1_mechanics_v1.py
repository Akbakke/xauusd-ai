"""Synthetic CPU witnesses for the whole-H1 native side route."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_v1 as work
from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS
from gx1.contracts.native_m5_price_fact_objective_v1 import PRICE_FACT_OUTPUT_KEYS, price_fact_loss_sums
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS, TICK_NS
from tests.test_native_m5_price_fact_objective_v1 import price_truth_case


WIDTH = 16
FIT_ROWS, TRAIN_M = 354550, 743949693


class _Surrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.entry_q_joint_in = nn.Linear(4 * WIDTH, WIDTH)
        self.readout = nn.Module()
        self.readout.state = nn.Module()
        self.readout.state.side_heads = nn.ModuleDict({tf: nn.Linear(WIDTH, 1) for tf in work.TIMEFRAMES})
        self.readout.state.activity_heads = nn.ModuleDict({tf: nn.Linear(WIDTH, 1) for tf in work.TIMEFRAMES})
        self.readout.price_fact_heads = nn.ModuleDict({
            key: nn.Linear(WIDTH, len(PRICE_FACT_HORIZONS)) for key in PRICE_FACT_OUTPUT_KEYS
        })
        with torch.no_grad():
            for head in (*self.readout.state.side_heads.values(), *self.readout.price_fact_heads.values()):
                head.weight.zero_()
            self.readout.state.side_heads["H1"].bias.fill_(0.14564354717731476)

    def forward(self, features):
        project = self.backbone.entry_q_joint_in
        project(features[:, 0])
        hidden = functional.gelu(project(features))
        side = torch.stack([self.readout.state.side_heads[tf](hidden[:, j]).squeeze(-1)
                            for j, tf in enumerate(work.TIMEFRAMES)], dim=1)
        activity = torch.stack([self.readout.state.activity_heads[tf](hidden[:, j]).squeeze(-1)
                                for j, tf in enumerate(work.TIMEFRAMES)], dim=1)
        return {"side_logits": side, "activity_logits": activity,
                **{key: head(hidden[:, 0]) for key, head in self.readout.price_fact_heads.items()}}


def _fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = _Surrogate()
        inputs = torch.randn(8, len(work.TIMEFRAMES), 4 * WIDTH)
    start = int(np.datetime64("2025-12-27T00:00", "ns").astype(np.int64))
    truth = price_truth_case(start + np.arange(len(inputs), dtype=np.int64) * TICK_NS)
    known = np.array([True, True, False, True, False, True, True, False])
    up = np.array([True, False, False, True, False, True, False, False])
    return model, inputs, truth, known, up


def _probe(model, inputs, truth, known, up):
    state = deepcopy(model.state_dict())
    rng = torch.get_rng_state().clone()
    with work.observe_h1_side(model) as trace:
        output = model(inputs)
    rms = torch.ones(len(PRICE_FACT_HORIZONS), dtype=torch.float64)
    native_packet = price_fact_loss_sums(model_output={key: output[key] for key in PRICE_FACT_OUTPUT_KEYS},
                                         price_truth=truth, fit_rms_bps=rms, fold_upper_ns=TRAIN_UPPER_NS)
    price_loss = (FIT_ROWS / work.BATCH) * native_packet["numerator"] / TRAIN_M
    term = work.h1_side_term(output, trace, known, up, fit_rows=FIT_ROWS, train_m=TRAIN_M)
    result = work.compare(model, output, trace, price_loss, term, known, up, fit_rows=FIT_ROWS, train_m=TRAIN_M,
                          price_truth=truth, fit_rms_bps=rms)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())
    return result, price_loss, term


def test_whole_h1_certified_mask_uses_original_train_s_column(monkeypatch):
    _, _, price_truth, known, labels = _fixture()
    truth = {"issue_ns": price_truth["issue_ns"], "side_up": np.zeros((len(known), len(work.TIMEFRAMES)), dtype=bool)}
    shape = truth["side_up"].shape
    truth["side_up"][:, work.H1] = labels
    support = np.ones(shape, dtype=bool)
    support[:, work.H1] = known
    observation = object()

    def masks(received, *, rows, fold_upper_ns, observation_contracts, observation_role):
        assert received is truth and rows == len(known) and fold_upper_ns == TRAIN_UPPER_NS
        assert observation_contracts is observation and observation_role == "TRAIN"
        return {"S": support}

    monkeypatch.setattr(joint, "_joint_state_path_masks", masks)
    actual_known, actual_up = work.certified_h1_side(truth, fold_upper_ns=TRAIN_UPPER_NS, observation_contracts=observation)
    np.testing.assert_array_equal(actual_known, known)
    np.testing.assert_array_equal(actual_up, labels)


def test_vjp_contact_appears_only_after_optimizer_step_and_empty_batch_keeps_h1_slots():
    model, inputs, truth, known, up = _fixture()
    optimizer = torch.optim.AdamW(model.parameters(), **execution.RECIPE["optimizer"])
    h1 = model.readout.state.side_heads["H1"]
    sibling = model.readout.state.side_heads["M15"]
    factory, price_loss, term = _probe(model, inputs, truth, known, up)
    assert factory["autograd_grad_calls"] == 2 and factory["same_forward_h1_bits"]
    assert factory["native_price_vjps_bitexact"] and factory["other_auxiliary_vjps_absent"]
    assert not factory["head_weight_nonzero_before"] and factory["h1_support"] == {"known": 5, "DOWN": 2, "UP": 3}
    assert factory["h1_weight_gradient_l2"] > 0 and factory["h1_bias_gradient_l2"] > 0
    assert factory["h1_hidden_gradient_l2"] == factory["h1_projection_gradient_l2"] == factory["shared_projection_weight_delta_l2"] == 0.0

    (price_loss + term["loss"]).backward()
    assert sibling.weight.grad is sibling.bias.grad is None
    nn.utils.clip_grad_norm_(model.parameters(), execution.RECIPE["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert torch.count_nonzero(h1.weight) and sibling.weight not in optimizer.state and sibling.bias not in optimizer.state
    learned, _, _ = _probe(model, inputs, truth, known, up)
    assert learned["head_weight_nonzero_before"]
    assert learned["h1_hidden_gradient_l2"] > 0 and learned["h1_projection_gradient_l2"] > 0
    assert learned["shared_projection_weight_delta_l2"] > 0

    empty, ordinary_loss, empty_term = _probe(model, inputs, truth, np.zeros_like(known), np.zeros_like(up))
    assert empty["autograd_grad_calls"] == 1 and not empty["h1_graph_materialized"]
    assert empty_term["loss"] is empty_term["numerator"] is None
    assert empty["h1_weight_gradient_l2"] == empty["h1_hidden_gradient_l2"] == empty["shared_projection_weight_delta_l2"] == 0.0
    state = {parameter: deepcopy(optimizer.state[parameter]) for parameter in (h1.weight, h1.bias)}
    weights = [parameter.detach().clone() for parameter in state]
    ordinary_loss.backward()
    assert h1.weight.grad is h1.bias.grad is None
    optimizer.step()
    assert all(torch.equal(parameter, before) for parameter, before in zip(state, weights, strict=True))
    assert all(torch.equal(optimizer.state[parameter][key], value)
               for parameter, saved in state.items() for key, value in saved.items())


def test_term_rejects_nonidentical_stacked_h1_values_and_unknown_positive():
    model, inputs, _, known, up = _fixture()
    with work.observe_h1_side(model) as trace:
        output = model(inputs)
    stale = {**output, "side_logits": output["side_logits"].clone()}
    stale["side_logits"][0, work.H1] += 1
    with pytest.raises(ValueError, match="EXACT_PRESTACK_H1_LOGIT_BITS"):
        work.h1_side_term(stale, trace, known, up, fit_rows=FIT_ROWS, train_m=TRAIN_M)
    impossible = up.copy()
    impossible[~known] = True
    with pytest.raises(ValueError, match="CERTIFIED_H1_SIDE_MASKS"):
        work.h1_side_term(output, trace, known, impossible, fit_rows=FIT_ROWS, train_m=TRAIN_M)


def test_extra_side_mixed_support_preserves_native_direct_grads_and_opens_shared_path():
    model, inputs, truth, h1_known, h1_up = _fixture()
    optimizer = torch.optim.AdamW(model.parameters(), **execution.RECIPE["optimizer"])
    known = np.zeros((len(inputs), len(work.TIMEFRAMES)), dtype=bool)
    up = np.zeros_like(known)
    known[:, work.H1], up[:, work.H1] = h1_known, h1_up
    known[[0, 2, 5], 0], up[2, 0] = True, True
    known[[1, 7], 3], up[[1, 7], 3] = True, True
    heads = model.readout.state.side_heads
    inactive = [param for tf in ("M15", "D1") for param in heads[tf].parameters()]
    projection = model.backbone.entry_q_joint_in.weight

    def terms(mask, labels):
        with work.observe_h1_side(model) as trace, work.observe_other_tf_side_heads(model) as logits:
            output = model(inputs)
        native = price_fact_loss_sums(
            model_output={key: output[key] for key in PRICE_FACT_OUTPUT_KEYS}, price_truth=truth,
            fit_rms_bps=torch.ones(len(PRICE_FACT_HORIZONS), dtype=torch.float64), fold_upper_ns=TRAIN_UPPER_NS,
        )
        h1 = work.h1_side_term(output, trace, h1_known, h1_up, fit_rows=FIT_ROWS, train_m=TRAIN_M)
        ordinary = (FIT_ROWS / work.BATCH) * native["numerator"] / TRAIN_M + h1["loss"]
        return output, logits, ordinary, work.extra_side_term(
            output, logits, mask, labels, fit_rows=FIT_ROWS, train_m=TRAIN_M,
        )

    output, logits, ordinary, extra = terms(known, up)
    assert extra["support"] == {
        "M5": {"known": 3, "DOWN": 2, "UP": 1},
        "M15": {"known": 0, "DOWN": 0, "UP": 0},
        "H4": {"known": 2, "DOWN": 0, "UP": 2},
        "D1": {"known": 0, "DOWN": 0, "UP": 0},
    }
    assert set(extra["loss_by_tf"]) == {"M5", "H4"}
    selected = known.copy()
    selected[:, work.H1] = False
    raw = output["side_logits"].detach().to(torch.float64)[selected]
    expected = torch.logaddexp(torch.zeros_like(raw), torch.where(torch.from_numpy(up[selected]), -raw, raw)).sum()
    torch.testing.assert_close(extra["numerator"], expected, rtol=1e-15, atol=0)
    torch.testing.assert_close(extra["loss"], (FIT_ROWS / work.BATCH) * expected / TRAIN_M, rtol=1e-15, atol=0)
    shared, m5, h4 = torch.autograd.grad(extra["loss"], (projection, logits["M5"], logits["H4"]), retain_graph=True)
    assert torch.count_nonzero(shared) == 0
    for column, grad in ((0, m5), (3, h4)):
        assert torch.count_nonzero(grad[~known[:, column]]) == 0
        assert torch.count_nonzero(grad[known[:, column]]) == known[:, column].sum()

    direct = tuple(heads["H1"].parameters()) + tuple(model.readout.price_fact_heads.parameters())
    expected_grads = torch.autograd.grad(ordinary, direct, retain_graph=True)
    (ordinary + extra["loss"]).backward()
    assert all(work._same_bits(param.grad, expected)
               for param, expected in zip(direct, expected_grads, strict=True))
    assert all(param.grad is None for param in (*inactive, *model.readout.state.activity_heads.parameters()))
    nn.utils.clip_grad_norm_(model.parameters(), execution.RECIPE["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert all(param not in optimizer.state for param in inactive)
    assert torch.count_nonzero(heads["M5"].weight) and torch.count_nonzero(heads["H4"].weight)

    _, _, _, learned = terms(known, up)
    for per_head in learned["loss_by_tf"].values():
        (shared,) = torch.autograd.grad(per_head, (projection,), retain_graph=True)
        assert torch.count_nonzero(shared)

    empty = known.copy()
    empty[:, (0, 3)] = False
    _, _, ordinary, extra = terms(empty, up & empty)
    assert extra["loss"] is extra["numerator"] is None
    assert extra["loss_by_tf"] == {}
    assert all(counts == {"known": 0, "DOWN": 0, "UP": 0} for counts in extra["support"].values())
    supported = [param for tf in ("M5", "H4") for param in heads[tf].parameters()]
    before = [(param.detach().clone(), deepcopy(optimizer.state[param])) for param in supported]
    ordinary.backward()
    assert all(param.grad is None for param in (*inactive, *supported))
    optimizer.step()
    for param, (weight, saved) in zip(supported, before, strict=True):
        assert work._same_bits(param, weight)
        assert all(work._same_bits(optimizer.state[param][key], value) for key, value in saved.items())
    assert all(param not in optimizer.state for param in inactive)


def test_extra_side_validates_all_prestack_outputs_and_full_certified_mask():
    model, inputs, _, _, _ = _fixture()
    with work.observe_other_tf_side_heads(model) as logits:
        output = model(inputs)
    known = np.zeros(tuple(output["side_logits"].shape), dtype=bool)
    impossible = known.copy()
    impossible[0, 0] = True
    with pytest.raises(ValueError, match="CERTIFIED_EXTRA_SIDE_MASKS"):
        work.extra_side_term(output, logits, known, impossible, fit_rows=FIT_ROWS, train_m=TRAIN_M)
    stale = {**output, "side_logits": output["side_logits"].clone()}
    stale["side_logits"][0, -1] += 1
    with pytest.raises(ValueError, match="EXACT_PRESTACK_EXTRA_SIDE_LOGIT_BITS:D1"):
        work.extra_side_term(stale, logits, known, known, fit_rows=FIT_ROWS, train_m=TRAIN_M)
    assert all(not head._forward_hooks for head in model.readout.state.side_heads.values())


def _projection_case(mode):
    model = nn.Module()
    model.backbone = nn.Module()
    model.readout = nn.Module()
    for name, values in (("shared", [0.5, -0.5]), ("price_only", [0.25]), ("h1_only", [0.5]), ("unused", [1.0])):
        model.backbone.register_parameter(name, nn.Parameter(torch.tensor(values)))
    for name in ("price", "h1", "other"):
        model.readout.register_parameter(name, nn.Parameter(torch.tensor([0.25])))
    body, heads = model.backbone, model.readout
    price = (2 * body.shared[0] + 2 * body.price_only.sum() + heads.price.square().sum()).to(torch.float64)
    if mode == "empty":
        h1 = None
    else:
        h1 = heads.h1.square().sum()
        if mode != "head_only":
            direction = -1 if mode == "negative" else 1
            h1 = h1 + direction * body.shared[0] + body.shared[1] + body.h1_only.sum()
        h1 = h1.to(torch.float64)
    return model, price, h1


@pytest.mark.parametrize("mode,calls", [("empty", 0), ("head_only", 2), ("positive", 2)])
def test_h1_priority_no_op_keeps_direct_backward_bits(mode, calls):
    ordinary, price, h1 = _projection_case(mode)
    (price if h1 is None else price + h1).backward()
    model, price, h1 = _projection_case(mode)
    state, rng = deepcopy(model.state_dict()), torch.get_rng_state().clone()
    proof = work.backward_with_h1_priority(model, price, h1)
    assert proof["conflict"] is False and proof["projection_coefficient"] == 0
    assert proof["autograd_grad_calls"] == calls
    assert proof["shared_cross_dot"] == (2 if mode == "positive" else 0)
    for value, expected in zip(model.parameters(), ordinary.parameters(), strict=True):
        if expected.grad is None:
            assert value.grad is None
        else:
            assert work._same_bits(value.grad, expected.grad)
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)


def test_h1_priority_negative_projection_keeps_heads_and_unused_backbone_slots():
    ordinary, price, h1 = _projection_case("negative")
    (price + h1).backward()
    model, price, h1 = _projection_case("negative")
    state, rng = deepcopy(model.state_dict()), torch.get_rng_state().clone()
    proof = work.backward_with_h1_priority(model, price, h1)
    assert proof["conflict"] is True and proof["autograd_grad_calls"] == 2
    assert proof["shared_cross_dot"] == -2 and proof["shared_price_squared_L2"] == 8
    assert proof["shared_h1_squared_L2"] == 3 and proof["projection_coefficient"] == 2 / 3
    body = model.backbone
    wanted = ordinary.backbone.shared.grad.add(torch.tensor([-1.0, 1.0]), alpha=2 / 3)
    assert work._same_bits(body.shared.grad, wanted)
    assert work._same_bits(body.h1_only.grad, ordinary.backbone.h1_only.grad.add(torch.ones(1), alpha=2 / 3))
    assert work._same_bits(body.price_only.grad, ordinary.backbone.price_only.grad)
    assert body.unused.grad is model.readout.other.grad is None
    for key in ("price", "h1"):
        assert work._same_bits(getattr(model.readout, key).grad, getattr(ordinary.readout, key).grad)
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)


def test_h1_priority_rejects_unexpected_accumulated_gradients():
    model, price, h1 = _projection_case("negative")
    model.readout.other.grad = torch.ones(1)
    with pytest.raises(ValueError, match="PROJECTION_REQUIRES_FRESH_GRADIENTS"):
        work.backward_with_h1_priority(model, price, h1)
    assert model.backbone.shared.grad is None
