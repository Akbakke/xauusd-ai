"""Small counterfactual tests for the fixed final readout. No market payloads."""

import numpy as np
import pytest
import torch
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests.test_native_m5_post_hit_v1 import data, up, down, both, make
from gx1.audit import native_m5_post_hit_score_v1 as s


def test_reference_checked_during_planning(monkeypatch):
    monkeypatch.setattr(s, "read", lambda x: x)
    data = {"years": {"2025": {"axis": {"first_issue_ns": 50}}}}
    expected = {"test": torch.tensor([3])}
    monkeypatch.setattr(s.task, "year_reference", lambda p, r: (expected, None, None))
    tr = dict(
        initial_result={"labels": {}},
        reference_sha256=s.w.digest({"test": np.array([3])}),
    )
    plan = dict(
        trajectory=tr, data_result=data, axes={"2024": {"last_target_maturity_ns": 49}}
    )
    for p in (
        plan,
        dict(plan, first_later_issue_ns=51),
        dict(
            plan,
            first_later_issue_ns=50,
            axes={"2024": {"last_target_maturity_ns": 50}},
        ),
    ):
        with pytest.raises(ValueError, match="SCORE_CUTOFF"):
            s.checked_reference(p)
    plan.update(first_later_issue_ns=50)
    assert s.checked_reference(plan) is expected
    tr.update(reference_sha256="bad")
    with pytest.raises(ValueError, match="SCORE_REFERENCE"):
        s.checked_reference(plan)


def test_exact_score_route_and_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", s)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=s)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_binary_confusion_bias_ties_and_loss():
    p = np.array([0.6, 0.4, 0.2, 0.5])
    y = np.array([True, True, False, False])
    m = s.binary(np.log(p / (1 - p)), y)
    assert m["up_calls"] == 1 and m["ties"] == 1 and m["correct"] == 2
    assert m["recall_up"] == m["recall_down"] == m["balanced"] == 0.5
    assert m["up_bias"] == -0.25 and m["auc"] == 0.75
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert m["log_loss"] == pytest.approx(-np.log([0.6, 0.4, 0.8, 0.5]).mean())
    assert s.binary(np.array([0.0]), np.array([True]))["balanced"] is None
    assert s.binary(np.array([]), np.array([], bool)) == dict(n=0)


def test_local_activity_does_not_follow_price_equality_or_imply_direction():
    tick = s.task.TICK
    times = np.arange(20, 24) * tick
    flags = np.tile(np.array([[False], [True], [False]]), (1, 5))
    src = dict(
        close_ns=times[:3],
        activity_known=np.ones_like(flags),
        activity=flags,
        window_complete=np.ones_like(flags),
    )
    out = s.local(src, times - 12 * tick, np.array([0, 0, 2, 0]))
    for v in out.values():
        assert v == dict(flat=2, active=1, unknown=1, equal_flat=1, equal_active=1)
    src["window_complete"][0] = False
    with pytest.raises(ValueError, match="SCORE_LOCAL_COMPLETE"):
        s.local(src, times - 12 * tick, np.zeros(4))


@torch.no_grad()
def test_order_close_unknown_and_equal_keep_separate_denominators():
    facts = [
        data(up, 99.25, down),
        data(down, 100.75, up),
        data(both, 100.0),
        data(up, 99.25, None, missing=(34,)),
        data(up, 99.25, down, missing=(42,)),
    ]
    states = np.concatenate([f[-1] for f in facts])
    assert states.tolist() == [5, 6, 3, 7, 5]
    y = torch.cat([f[0][-1] for f in facts]).numpy()
    clock = torch.cat([f[1] for f in facts])
    out = make()(torch.ones((5, 2)))
    curves = s.issue_values(
        {k: out if k in s.VERSIONS else out.first for k in s.FIRST}, clock
    )
    last = np.array([1, -1, 0, 2, -1])
    m = s.report(curves, y, states, last, None, None, False)
    assert (
        m["turns"]["n"] == 4
        and m["turns"]["up_down"] == 2
        and m["turns"]["down_up"] == 1
    )
    assert m["close"]["counts"] == [1, 1, 1, 2]
    assert m["close"]["last_n"] == 2
    assert m["first"]["sequence"]["n"] == 4 and m["close"]["sequence"]["n"] == 3
    assert m["close"]["sequence"]["up_calls"] == 0
    assert m["close"]["sequence"]["auc"] == 0.5
    same = s.close_panel(curves, y, last, 11, states == 3)
    assert same["sequence"]["n"] == 0 and same["counts"] == [0, 1, 0, 0]
    assert same["sequence"]["three_nll"] == pytest.approx(-np.log(0.1))
