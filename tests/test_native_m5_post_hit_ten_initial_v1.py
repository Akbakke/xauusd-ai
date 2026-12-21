"""Synthetic INITIAL scores, real-tail accounting and exact GPU guards."""

from types import SimpleNamespace
import numpy as np
import torch
import pytest
from gx1.audit import native_m5_post_hit_ten_initial_v1 as j
from tests.test_native_m5_post_hit_lead_grad_v1 import fixture


def synthetic():
    head, x, y, clock = fixture()
    head.requires_grad_(True)
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()

    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = head

        def forward(self, seq_x):
            return self.readout(seq_x), seq_x[:, None]

    provider = SimpleNamespace(gather=lambda rows, max_rows: {"seq_x": x.numpy()[rows]})
    return Body().eval(), provider, y, clock


def test_check_measured_outputs():
    m, provider, y, clock = synthetic()
    row = j.evaluate(m, provider, np.arange(len(clock)), y, clock)
    item = dict(year=2021, rows=len(clock), batches=1)
    assert len(row["support"]) == 1 and min(row["support"][0]) > 0
    costs = np.asarray(row["loss_sums"])
    j.check_year(row, item, costs)
    for k, v in (
        ("support", [[0, 1, 1]]),
        ("rows", 7),
        ("gradients", {}),
        ("hidden_sha256", ""),
        ("loss_sums", costs + 1e-4),
    ):
        with pytest.raises(ValueError, match="TEN_INITIAL_YEAR"):
            j.check_year(dict(row, **{k: v}), item, costs)


def test_reject_nonzero_residual():
    m, provider, y, clock = synthetic()
    with torch.no_grad():
        m.readout.close_bias.add_(0.01)
    with pytest.raises(ValueError, match="TEN_INITIAL_ZERO_RESIDUAL"):
        j.evaluate(m, provider, np.arange(len(clock)), y, clock)


def test_independent_counts():
    r = {
        "2021": dict(
            first_risk=[100, 20, 24, 5],
            counts=[[2, 20, 17]] * 288,
            exposures=[[900, 1200]] * 286,
            events=[[1, 2]] * 286,
        )
    }
    cost = j.expected(
        r, {"2021": dict(last_target_maturity_ns=j.decade.END - j.task.TICK)}
    )["2021"]
    assert cost.shape == (3,) and np.isfinite(cost).all() and min(cost) > 0
    z = torch.tensor(r["2021"]["first_risk"], dtype=torch.float64)
    want = -torch.log_softmax((z / z.sum()).log().float().double(), 0) @ z
    assert abs(float(want) - cost[0]) < 1e-9
    bad = {"2021": dict(r["2021"], exposures=[[9, 12]] * 286)}
    with pytest.raises(ValueError, match="SECOND_PROBABILITY"):
        j.expected(
            bad, {"2021": dict(last_target_maturity_ns=j.decade.END - j.task.TICK)}
        )
    with pytest.raises((RuntimeError, ValueError)):
        j.expected(r, {"2021": dict(last_target_maturity_ns=j.decade.END)})


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    from tests import test_native_m5_first_passage_sequence_forward_v1 as route

    monkeypatch.setattr(route, "f", j)
    validate = route.run.validate_route

    def check(ref, preflight, env, args):
        if dry == preflight:
            with pytest.raises(ValueError, match="FORWARD_ROUTE"):
                validate(ref, preflight, env, args, job=j)
        validate(
            ref, preflight, dict(env, CUBLAS_WORKSPACE_CONFIG=":4096:8"), args, job=j
        )

    monkeypatch.setattr(route.run, "validate_route", check)
    route.test_exact_protected_route(dry)
    route.test_shell_matches_only_the_exact_new_pair(tmp_path)
