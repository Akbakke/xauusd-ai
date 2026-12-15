"""CPU-only oracle for the native UP-head backward routing contrast."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from gx1.audit import native_m5_price_fact_centered_up_gradient_v1 as work
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS, TICK_NS
from tests.test_native_m5_price_fact_objective_v1 import price_truth_case


SELECTED = (0, 2, 11, 47, 287)
OFF_LEAD = [index for index in range(len(PRICE_FACT_HORIZONS)) if index not in SELECTED]


@pytest.fixture
def truth():
    issues = np.arange(10000, 10006, dtype=np.int64) * TICK_NS
    truth = price_truth_case(issues)
    net = truth["net_change_bps"]
    net.fill(np.nan)
    net[:, SELECTED] = np.array([
        [-2., -4., 1., 1., -9.],
        [1., 1., -1., 2., np.nan],
        [0., 0., 0., 0., 0.],
        [-3., np.nan, 2., -5., 2.],
        [np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan],
    ])
    net[:, 1] = [-2., 1., -3., 0., 7., np.nan]
    truth["net_price_known"][:] = np.isfinite(net)
    return truth


def _run(truth, monkeypatch, *, route):
    n, width = truth["net_change_bps"].shape
    rng = torch.Generator().manual_seed(44)

    def leaf(shape):
        return (torch.randn(shape, generator=rng, dtype=torch.float32) * .35).requires_grad_()

    hidden, weight, bias = leaf((n, 4)), leaf((width, 4)), leaf((width,))
    mean, nonzero, aux_weight = leaf((n, width)), leaf((n, width)), leaf((4,))
    logits = F.linear(hidden, weight, bias)
    net = torch.from_numpy(truth["net_change_bps"])
    known = torch.from_numpy(truth["net_price_known"])
    output = logits
    if route:
        def forbidden(*_args, **_kwargs):
            pytest.fail("Gradient routing forward invoked a training or autograd operation")

        with monkeypatch.context() as patch:
            patch.setattr(torch.autograd, "grad", forbidden)
            patch.setattr(torch.autograd, "backward", forbidden)
            patch.setattr(torch.nn.Module, "train", forbidden)
            output = work.route_centered_up_gradient(logits, hidden, weight, net, known)
    mean_key, nonzero_key, up_key = objective.PRICE_FACT_OUTPUT_KEYS
    packet = objective.price_fact_loss_sums(
        model_output={mean_key: mean, nonzero_key: nonzero, up_key: output},
        price_truth=truth, fit_rms_bps=torch.ones(width, dtype=torch.float64),
        fold_upper_ns=int(truth["issue_ns"][-1] + 3 * len(PRICE_FACT_HORIZONS) * TICK_NS),
    )
    aux = (hidden @ aux_weight).square().sum().to(torch.float64)
    loss = .375 * packet["numerator"] + aux
    params = (logits, hidden, weight, bias, mean, nonzero, aux_weight)
    keys = ("logits", "hidden", "weight", "bias", "mean", "nonzero", "auxiliary")
    grads = dict(zip(keys, torch.autograd.grad(loss, params), strict=True))
    return SimpleNamespace(output=output.detach(), input=logits.detach(), loss=loss.detach(),
                           numerator=packet["numerator"].detach(), hidden=hidden.detach(),
                           weight=weight.detach(), grads=grads)


def _bit_equal(actual, expected):
    int_dtype = {torch.float32: torch.int32, torch.float64: torch.int64}[actual.dtype]
    assert actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(int_dtype), expected.contiguous().view(int_dtype))


def test_only_centered_up_weight_and_hidden_gradients_change(truth, monkeypatch):
    native = _run(truth, monkeypatch, route=False)
    routed = _run(truth, monkeypatch, route=True)
    _bit_equal(routed.output, routed.input)
    _bit_equal(routed.output, native.output)
    _bit_equal(routed.numerator, native.numerator)
    _bit_equal(routed.loss, native.loss)
    for key in ("logits", "bias", "mean", "nonzero", "auxiliary"):
        _bit_equal(routed.grads[key], native.grads[key])

    net, known = truth["net_change_bps"], truth["net_price_known"]
    direct = native.grads["logits"].numpy().astype(np.float64)
    correction = np.zeros_like(direct)
    for index in SELECTED:
        side = known[:, index] & (net[:, index] != 0.)
        labels = net[side, index]
        assert (labels < 0.).any() and (labels > 0.).any()
        correction[side, index] = -direct[side, index].mean()

    delta_hidden = correction @ native.weight.numpy().astype(np.float64)
    delta_weight = correction.T @ native.hidden.numpy().astype(np.float64)
    assert np.any(delta_hidden) and np.all(np.any(delta_weight[list(SELECTED)] != 0., axis=1))
    for name, delta in (("hidden", delta_hidden), ("weight", delta_weight)):
        expected = native.grads[name] + torch.from_numpy(delta.astype(np.float32))
        torch.testing.assert_close(routed.grads[name], expected, rtol=3e-7, atol=2e-7)
    _bit_equal(routed.grads["weight"][OFF_LEAD], native.grads["weight"][OFF_LEAD])
    _bit_equal(routed.grads["hidden"][[2, 4, 5]], native.grads["hidden"][[2, 4, 5]])


@pytest.mark.parametrize("support", ["up_only", "down_only", "exact_zero", "unknown"])
def test_disabled_correction_preserves_all_native_gradients(truth, monkeypatch, support):
    net = truth["net_change_bps"]
    chosen = net[:, SELECTED]
    if support in ("up_only", "down_only"):
        chosen = np.abs(chosen) if support == "up_only" else -np.abs(chosen)
    elif support == "exact_zero":
        chosen = np.where(np.isnan(chosen), chosen, 0.)
    else:
        chosen = np.full_like(chosen, np.nan)
    net[:, SELECTED] = chosen
    truth["net_price_known"][:] = np.isfinite(net)

    native = _run(truth, monkeypatch, route=False)
    routed = _run(truth, monkeypatch, route=True)
    _bit_equal(routed.output, native.output)
    _bit_equal(routed.loss, native.loss)
    for key in native.grads:
        _bit_equal(routed.grads[key], native.grads[key])
