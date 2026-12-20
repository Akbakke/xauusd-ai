"""Fixed hidden center has no access to panel rows or labels. No optimizer step."""

import numpy as np
import torch
import pytest

from gx1.audit import native_m5_passage_hidden_center_v1 as hc
from tests.test_native_m5_passage_conditional_initial_v1 import cases, toys


def test_detached_centered_gradient_equals_uncentered_gradient_minus_bias_outer_center():
    model = toys()["sequence"]
    z = torch.arange(56, dtype=torch.float32).reshape(8, 7) / 32
    t, c = cases()
    vals, features = hc.ci.forward(
        dict(sequence=model, compact=toys()["compact"]), (z, dict(x=z))
    )
    h = features["sequence"].detach()
    center = hc.source_center(h)
    prior = model.readout.base_logits
    assert torch.equal(vals["sequence"], model.readout(h - center))
    gw, gb, loss, err = hc.gradient(model.readout, h, center, t, c)
    raw, offset = hc.ci.analytical(h, prior, t, c, False)
    expected = raw - offset[:, None] * center.double()[None, :]
    torch.testing.assert_close(gw.double(), expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(gb.double(), offset, atol=1e-6, rtol=0)
    assert (
        err < 1e-6
        and loss
        == hc.a.risk.prefix_nll(
            vals["sequence"], *t, c, nominal_batch_rows=hc.a.B
        ).item()
    )
    assert all(v.grad is None for v in model.parameters())
    with torch.no_grad():
        model.readout.weight[0, 0] = 0.01
    with pytest.raises(ValueError, match="CENTER_ZERO"):
        hc.gradient(model.readout, h, center, t, c)


def test_fixed_source_only_preserves_probe_differences_and_rejects_missing_inputs():
    src = torch.tensor([[1.0, 1.0], [1.0, 3.0], [4.0, -1.0]])
    probe = torch.tensor([[6.0, 1.0], [2.0, 3.0]])
    center = hc.source_center(src)
    assert torch.equal(center, torch.tensor([2.0, 1.0]))
    assert not torch.equal(center, hc.source_center(torch.cat([src, probe])))
    assert torch.equal((probe - center).diff(dim=0), probe.diff(dim=0))
    assert torch.equal(center, hc.source_center(src.flip(0)))
    for a in (src[:0], src * np.inf, src.clone().requires_grad_()):
        with pytest.raises(ValueError, match="CENTER_HIDDEN"):
            hc.source_center(a)


def test_constant_input_zeroes_weight_gradient_but_preserves_bias():
    model = toys()["sequence"]
    h = torch.ones((8, 11))
    t, c = cases()
    gw, gb, _, _ = hc.gradient(model.readout, h, hc.source_center(h), t, c)
    assert not gw.count_nonzero() and gb.count_nonzero()
    assert hc.ci.analytical(h, model.readout.base_logits, t, c, False)[
        0
    ].count_nonzero()


def test_one_source_out_failure_blocks_centering_even_when_mean_is_better():
    def row(gain):
        return {
            k: dict(
                mean_up=-2.0 + gain,
                matched_slope_auc=0.5 + 0.01 * gain,
                separation=gain,
                brier=-gain,
                side_nll=0.0,
            )
            for k in ("all", *hc.YEARS)
        }

    baseline = [dict(scores=dict(sequence=dict(reference=row(0.0)))) for _ in range(32)]
    probe = [dict(scores=row(0.1)) for _ in range(32)]
    assert hc.metrics(probe, baseline)["passed"]
    for i, x in enumerate(probe):
        x["scores"]["2023"]["separation"] = 1.0 if i == 0 else -0.01
    r = hc.metrics(probe, baseline)
    assert r["by_year"]["2023"]["centered"][2] > 0 and not r["passed"]
