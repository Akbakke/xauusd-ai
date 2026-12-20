"""Synthetic first-step projections, no optimizer, CUDA or market data."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_timing_adamw_v1 as job
from tests.test_native_m5_passage_conditional_initial_v1 import Toy, cases
from tests.test_native_m5_first_passage_risk_v1 import timing_ledger


@pytest.mark.parametrize("split", [True, False])
def test_exact_joint_derivatives_and_actual_masks(split):
    model = Toy(False).eval()
    ledger = timing_ledger()
    cls = (
        job.risk.FirstStepTimingReadout if split else job.risk.SharedTimePassageReadout
    )
    model.readout = cls(11, ledger.sum(0), *([ledger] if split else []))
    clocked, opened = cases()
    x = torch.arange(56, dtype=torch.float32).view(-1, 7) / 50
    hidden = model.shared(x)
    out = model.readout(hidden)
    gw, gb, _, error, *_ = job.ci.probe(
        model, out, hidden, clocked, opened, startup=True
    )
    assert error < 1e-6
    move, _, _ = job.ci.proposal(gw, gb)
    base = model.readout.base_logits
    args = (hidden.detach(), base, move, clocked, opened)
    with torch.no_grad():
        obs = job.slopes(*args)
        assert job.independent(*args, obs) < 1e-11
    assert (obs[4] == 0).all()
    assert obs[1, 0] != 0 and obs[1, 1] > 0 and obs[5, 3] == 0
    # probe consumed its graph. Differentiate a fresh forward independently.
    out = model(x)
    for i in range(len(x)):
        prob = job.risk.cumulative(out[i : i + 1], opened[i : i + 1])[:, 11]
        if prob[0, 1:3].sum() == 0:
            continue
        up = prob[0, 1] / prob[0, 1:3].sum()
        grads = torch.autograd.grad(
            up, tuple(model.readout.parameters()), retain_graph=True
        )
        actual = sum((v * d).sum() for v, d in zip(grads, move, strict=True))
        torch.testing.assert_close(actual, obs[i, 0], rtol=1e-5, atol=1e-10)
    if split:
        broken = base.clone()
        broken[5, 1] += 0.01
        with pytest.raises(ValueError, match="TIME_ODDS"):
            job.slopes(hidden.detach(), broken, move, clocked, opened)
    else:
        torch.testing.assert_close(
            obs[:, 0], job.ci.changes(hidden.detach(), opened, move, False, base)
        )
    assert all(v.grad is None for v in model.parameters())


def test_all_issues_vs_conditional_side_and_equal_lead_ties():
    q = np.repeat([1, 2, 3, 4], 8)
    target = tuple(
        torch.tensor(v * 4)
        for v in ([2, 2, 3, 3, 2, 0, 13, 2], [1, 2, 1, 2, 3, -1, 2, 1])
    )
    opened = torch.ones(len(q), 288, dtype=torch.bool)
    last = np.tile([1, -1, -1, 1, -1, 1, 1, 0], 4)
    delta = torch.zeros(len(q), 5, dtype=torch.float64)
    delta[:, 0] = torch.tensor([2, 1, 0, 0, 9, 9, 9, 9] * 4)
    result = job.summarize(delta, target, opened, last, q, 0.5)
    for window, m in result.items():
        n = 4 if window == "2024" else 1
        assert m["issues"] == 8 * n and m["hit_rows"] == 7 * n and m["common"] == 4 * n
        assert (
            m["up"] == 2 * n
            and m["matched_pairs"] == 2 * n
            and m["matched_wins2"] == 3 * n
        )
        assert m["matched_auc"] == 0.75 and m["abs_gap_slope"] == 0.75
    with pytest.raises(ValueError, match="TIME_SUPPORT"):
        job.summarize(delta, target, opened, last * 0, q, 0.5)


def test_decision_requires_better_separation_and_no_bias_regression():
    control = dict(
        separation=0.0, matched_auc=0.5, brier=0.0, side_nll=0.0, abs_gap_slope=0.0
    )
    trial = dict(
        separation=0.001,
        matched_auc=0.51,
        brier=-0.001,
        side_nll=-0.002,
        abs_gap_slope=0.0,
    )
    assert job.improves(control, trial)
    for key in trial:
        assert not job.improves(
            control, {**trial, key: 0.0001 if key == "abs_gap_slope" else control[key]}
        )
