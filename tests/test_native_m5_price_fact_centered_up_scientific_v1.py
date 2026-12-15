"""Regressions for the opt-in scientific call site and checkpoint trajectory."""

from types import SimpleNamespace

import numpy as np
import torch

from gx1.audit import native_m5_price_fact_centered_up_gradient_v1 as routing
from gx1.audit import native_m5_price_fact_study_v1 as study
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS
from tests.test_native_m5_dynamic_transition_model_v1 import direction_path_setup
from tests.test_native_m5_low_adverse_mean_v1 import joint_setup, setup
from tests.test_native_m5_price_fact_objective_v1 import price_case
from tests.test_native_m5_price_fact_study_v1 import training_plan


def test_scientific_trajectory_binds_only_opt_in_method(price_case):
    original = training_plan(price_case, "scientific")
    original.update(name=execution.ABLATION_SCI_005_NAME, training_objective={"auxiliary_loss_weight": 0.0})
    centered = {**original, "name": execution.CENTERED_UP_SCI_NAME, "stage": execution.CENTERED_UP_SCI_NAME.lower(),
                "up_gradient_routing": routing.ROUTING_ID}
    names = ["backbone.weight", "readout.price_fact_heads.net_price_up_logit.weight"]
    trajectory = study._price_training_trajectory(original, names)
    assert study._price_training_trajectory(centered, names) == {
        **trajectory, "up_gradient_routing": routing.ROUTING_ID,
    }


def test_scientific_forward_routes_the_live_up_view_on_matched_batch_rows(monkeypatch):
    mean, nonzero, up = study.PRICE_KEYS
    width = len(PRICE_FACT_HORIZONS)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(79)
        heads = torch.nn.ModuleDict({key: torch.nn.Linear(4, width) for key in study.PRICE_KEYS})
        hidden = torch.randn(4, 5, 4, requires_grad=True)
    model = SimpleNamespace(readout=SimpleNamespace(price_fact_heads=heads))
    take = np.array([5, 0, 3, 1], dtype=np.int64)
    exact_net = np.ones((6, width), dtype=np.float64)
    exact_known = np.ones((6, width), dtype=np.bool_)
    active = routing.LEAD_COLUMNS[3]
    exact_net[5, active] = -2.0
    exact_net[3, active] = 0.0
    exact_net[0, active] = np.nan
    exact_known[0, active] = False
    truth = {"net_change_bps": exact_net, "net_price_known": exact_known}
    original_calls = []

    def forward(received, ctx, batch, counts):
        assert received is model and ctx["price_truth"] is truth
        np.testing.assert_array_equal(batch, take)
        result = {key: head(hidden[:, 0]) for key, head in heads.items()}
        original_calls.append(result)
        counts["NN_forwards"] += 1
        return result

    monkeypatch.setattr(study, "_price_forward", forward)
    counts = {"NN_forwards": 0}
    context = {"price_truth": truth, "auxiliary_loss_weight": 0.0}
    original = study._price_training_forward(model, context, take, counts)
    routed = study._price_training_forward(model, {**context, "up_gradient_routing": routing.ROUTING_ID}, take, counts)
    assert counts == {"NN_forwards": 2}
    assert original is original_calls[0]
    assert routed[mean] is original_calls[1][mean] and routed[nonzero] is original_calls[1][nonzero]
    assert torch.equal(original[up].view(torch.int32), routed[up].view(torch.int32))
    assert not heads[up]._forward_pre_hooks

    upstream = torch.zeros_like(original[up])
    upstream[0, active], upstream[3, active] = 2.0, 4.0
    upstream[:, routing.LEAD_COLUMNS[4]] = 1.0
    params = hidden, heads[up].weight, heads[up].bias, heads[mean].weight, heads[nonzero].weight

    def gradients(outputs):
        return torch.autograd.grad((outputs[up] * upstream).sum() + outputs[mean].sum() + outputs[nonzero].sum(), params)

    baseline, candidate = gradients(original), gradients(routed)
    assert all(torch.equal(left, right) for left, right in zip(baseline[2:], candidate[2:], strict=True))
    assert torch.equal(baseline[1][routing.LEAD_COLUMNS[4]], candidate[1][routing.LEAD_COLUMNS[4]])
    expected_weight_delta = torch.zeros_like(baseline[1])
    expected_weight_delta[active] = -3.0 * (hidden[0, 0] + hidden[3, 0])
    torch.testing.assert_close(candidate[1] - baseline[1], expected_weight_delta)
    expected_hidden_delta = torch.zeros_like(baseline[0])
    expected_hidden_delta[[0, 3], 0] = -3.0 * heads[up].weight[active]
    torch.testing.assert_close(candidate[0] - baseline[0], expected_hidden_delta)
