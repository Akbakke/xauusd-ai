"""Predicted path order and admission checks."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_path_side_v1 as job
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests.test_native_m5_post_hit_drscore_v1 import synthetic
from tests.test_native_m5_post_hit_walk_v1 import context


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def probs(raw):
    return job.level.replace_side(np.tile([0.2, 0.4, 0.4], (len(raw), 1)), raw)


def table():
    return np.array(
        [[2, 4, 6], [1, 90, 10], [2, 10, 90], [3, 6, 4], [5, 20, 80], [3, 70, 30]]
    )


def test_counts_respect_state_missing_order_equal_and_unknown():
    state = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 5, 2])
    y = np.array([0, 1, 1, 2, 1, 2, 1, 2, 1, 2, -1, -1])
    issued = np.arange(len(y)) != 11
    assert job.counts(state, y, issued).tolist() == [
        [1, 0, 0],
        [0, 1, 1],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 1],
        [0, 1, 0],
    ]
    issued[1] = False
    with pytest.raises(ValueError, match="LABELS"):
        job.counts(state, y, issued)
    counts = table()
    counts[5, 2] = 0
    with pytest.raises(ValueError, match="SUPPORT"):
        job.rates(counts)


def test_known_directions_and_order_marginalization():
    prior = job.rates(table())
    first = np.eye(4)[[0, 1, 2, 3, 1, 2]]
    turn = np.r_[np.zeros((4, 2)), np.eye(2)]
    result = job.predict(first, turn, probs(np.zeros(6)), prior)
    assert result["double"] == pytest.approx(np.log(table()[:, 1] / table()[:, 2]))
    assert result["single"] == pytest.approx(
        np.log([4 / 6, 110 / 90, 80 / 120, 6 / 4, 110 / 90, 80 / 120])
    )
    with pytest.raises(ValueError, match="ORDER"):
        job.predict(first, turn[:, ::-1], probs(np.zeros(6)), prior)


def test_independent_weighted_mixture_different_equal_probabilities():
    first = np.array([[0.15, 0.3, 0.4, 0.15]])
    turn = np.array([[0.1, 0.3]])
    v = job.predict(first, turn, probs(np.zeros(1)), job.rates(table()))

    def p(side):
        return sum(
            a * b[side] / sum(b)
            for a, b in zip([0.15, 0.2, 0.1, 0.15, 0.1, 0.3], table(), strict=True)
        )

    assert v["double"][0] == pytest.approx(np.log(p(1) / p(2)))
    with pytest.raises(ValueError, match="ORDER"):
        job.predict(first, turn + 0.3, probs(np.zeros(1)), job.rates(table()))


def test_score_and_gate_all_forecasts_with_obscured_order(monkeypatch):
    src, di, arms, pred, prior, _ = synthetic()
    hist = job.walk.past(context(di)[src["issued"]], src["side"][src["issued"]])
    monkeypatch.setattr(
        job.w,
        "_issue_months",
        lambda *a: {str(k): slice(k * 24, k * 24 + 24) for k in range(4)},
    )
    rec = dict(
        src,
        walk=pred,
        probs=probs(pred),
        ctx=context(di),
        step1109=src["raw"],
        pcontrast=pred,
    )
    original = job.walk.summarize(rec, arms["sequence"], src, prior, 2024, hist)
    values = job.predict(rec["first"], rec["turn"], rec["probs"], job.rates(table()))
    pg = job.evaluate(rec, original, 2024, values)
    assert pg["double"]["n"] == pg["single"]["n"] == 93
    assert (
        pg["double"]["first"] == original["walk"]["first"]
        and pg["single"]["ordered"] == original["walk"]["ordered"]
    )
    assert not job.verdict({"2024": pg}, {"2024": original})["all_pass"]
    original["walk"]["up"] += 1
    with pytest.raises(ValueError, match="MATCH"):
        job.evaluate(rec, original, 2024, values)
