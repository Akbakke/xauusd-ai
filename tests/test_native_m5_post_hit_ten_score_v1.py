"""Synthetic clock, missingness, competing-risk and protected-route checks."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_ten_score_v1 as j
from tests.test_native_m5_post_hit_ten_initial_v1 import synthetic


def test_partial_order_does_not_discard_known_first():
    end = np.array([288, 12, 11, 6, 11, 2, 9, 5, 8, 12, 13])
    code = np.array([0, 1, 2, 3, -1, 1, 2, 1, 2, -1, 2])
    state = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0])
    first = j.first_labels(end, code, state)
    assert first.tolist() == [0, 1, 2, 3, -1, 1, 2, 1, 2, 0, 0]
    probs = np.tile([0.4, 0.2, 0.3, 0.1], (len(code), 1))
    turn = np.tile([0.1, 0.05], (len(code), 1))
    report = j.path_scores(probs, turn, first, state)
    assert report["first_n"] == 10 and report["ordered_n"] == 8
    assert abs(report["competing_nll"] + np.log(0.4**3 * 0.2**3 * 0.3**3 * 0.1) / 10) < 1e-14
    assert np.allclose(report["opposite_brier"], [(0.9**2 + 7 * 0.1**2) / 8, (0.95**2 + 7 * 0.05**2) / 8])
    with pytest.raises(ValueError, match="TEN_SCORE_FIRST"):
        j.first_labels(end, code, np.zeros_like(state))
    with pytest.raises(ValueError, match="TEN_SCORE_PROB"):
        j.path_scores(probs, turn * 3, first, state)
    with pytest.raises(ValueError, match="TEN_SCORE_ZERO_PROB"):
        j.path_scores(np.tile([0.4, 0.3, 0.3, 0.0], (len(code), 1)), turn, first, state)


def test_matches_existing_competing_score_at_exact_lead():
    model, provider, y, clock = synthetic()
    rows = np.arange(len(clock))
    with torch.no_grad():
        output, calls = j.forecast(model, provider, rows, clock)
        prediction, _ = model(
            **{k: torch.from_numpy(v) for k, v in provider.gather(rows, max_rows=len(rows)).items()}
        )
        costs = j.a.cumulative_scores(prediction.first, y[0].long(), y[1].long(), clock)
    assert calls == 1 and output["history_first"].shape == (len(clock), 4)
    state = np.array([1, 2, 3, 5, 0, 4, 4, 0])
    events = j.first_labels(y[0].numpy(), y[1].numpy(), state)
    item = j.path_scores(output["history_first"], output["history_turn"], events, state)
    assert costs[10, 0] == item["first_n"]
    assert abs(float(costs[10, 1]) / item["first_n"] - item["competing_nll"]) < 1e-12
    with pytest.raises(ValueError, match="TEN_SCORE_FROZEN"):
        j.forecast(model, provider, rows, clock)


def panel_data():
    side = np.array([-1, 0, 1, 2, 1, 2, 1, 2], dtype=np.int8)
    result = dict(
        side=side,
        issued=side >= 0,
        state=np.array([1, 2, 3, 5, 0, 4, 6, 0]),
        event=np.array([1, 2, 3, 1, 0, -1, 2, 0]),
    )
    for k in j.OWNERS:
        result[k] = np.zeros(len(side))
    result["history"] = np.where(side == 1, 1.0, -1.0)
    for k in ("history", "recent"):
        result[k + "_first"] = np.full((len(side), 4), 0.25)
        result[k + "_turn"] = np.zeros((len(side), 2))
    return result


def test_endpoints_and_path_denominators_are_independent():
    d = panel_data()
    v = j.panel(d, slice(None))
    assert v["direction"]["history"]["correct"] == 6 and v["path"]["history"]["first_n"] == 7
    assert v["direction"]["recent"]["ties"] == 6 and v["path"]["recent"]["ordered_n"] == 7
    assert j.verdict(v, [v])["status"] == "POINT_CHECKS_ONLY"
    d["history_turn"][0, 1] = 0.2
    z = j.panel(d, slice(None))
    assert not j.verdict(z, [z])["checks"]["down_up"]
    d["issued"][1] = False
    with pytest.raises(ValueError, match="TEN_SCORE_DIRECTION"):
        j.panel(d, slice(None))


def test_missing_direction_not_a_pass():
    d = panel_data()
    q = j.panel(d, slice(0, 2))
    assert j.verdict(q, [q])["status"] == "UNRESOLVED"
    assert q["path"]["history"]["first_n"] == 2
    q = j.panel(d, slice(2, 3))
    assert j.verdict(q, [q])["status"] == "UNRESOLVED"


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    from tests import test_native_m5_first_passage_sequence_forward_v1 as route

    monkeypatch.setattr(route, "f", j)
    validate = route.run.validate_route

    def check(ref, preflight, env, args):
        if dry == preflight:
            with pytest.raises(ValueError, match="FORWARD_ROUTE"):
                validate(ref, preflight, env, args, job=j)
        validate(ref, preflight, dict(env, CUBLAS_WORKSPACE_CONFIG=":4096:8"), args, job=j)

    monkeypatch.setattr(route.run, "validate_route", check)
    route.test_exact_protected_route(dry)
    route.test_shell_matches_only_the_exact_new_pair(tmp_path)
