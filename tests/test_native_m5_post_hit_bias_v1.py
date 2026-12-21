"""Frozen boundary diagnostics on synthetic logits and protected route."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_bias_v1 as b
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", b)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=b)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_threshold_changes_calls_only_including_ties_unknowns_and_both_sides():
    issue = np.arange(8) * b.level.WEEK
    side = np.array([1, 2, 2, 1, 2, 2, -1, 0])
    pred = np.array([0.2, 0.05, 0.0, 0.08, 0.1, -0.1, 0.02, 0.03])
    p = b.decision(issue, side, pred, 0.1)
    x, z = p["before"], p["after"]
    assert (p["gained"], p["lost"], p["changed"]) == (2, 1, 4)
    assert z["correct"] == 4 and z["up_calls"] == 1 and z["ties"] == 1
    assert z["n"] == 6 and z["recall_up"] == 0.5 and z["recall_down"] == 0.75
    assert z["up_bias"] == pytest.approx(-1 / 6)
    assert p["accuracy_interval"]["delta"] == pytest.approx(1 / 6)
    assert p["accuracy_interval"]["weeks"] == 6
    assert all(
        x[k] == z[k] for k in ("mean_p_up", "brier", "log_loss", "auc", "separation")
    )
    assert z["brier"] == pytest.approx(
        np.mean((1 / (1 + np.exp(-pred[:6])) - (side[:6] == 1)) ** 2)
    )
    other = b.decision(issue, np.array([2, 1, 1, 2, 1, 1, -1, 0]), -pred, -0.1)
    assert (
        other["after"]["correct"] == z["correct"] and other["changed"] == p["changed"]
    )


def test_no_usable_outcome_and_unbalanced_week():
    for y in (np.array([-1, 0]), np.array([1, 1])):
        x = b.decision(np.array([1, 2]), y, np.array([0.1, 0.2]), 0.1)
        assert x["accuracy_interval"] is None
        assert x["after"].get("balanced") is None
        assert x["before"]["n"] == int((y > 0).sum())


def test_frozen_cuts_are_not_reselected_when_a_component_is_removed():
    parts = np.array([[0.5, -0.25], [-0.5, 0.0], [0.25, 0.25], [-0.25, 0]])
    g = 0.25 + parts.sum(1)
    cuts = {"10": {"cut": b.s.confidence(np.array([0.5]))[0]}}
    z = b.attribution(g, parts, 0.25, cuts)
    assert z["full"]["10"] == dict(up=2, down=0, ties=0)
    assert z["full"]["all"] == dict(up=2, down=1, ties=1)
    assert z["without_prior"]["10"] == dict(up=1, down=1, ties=0)
    assert z["without_global"]["10"] == dict(up=1, down=0, ties=0)
    assert z["without_remainder"]["10"] == dict(up=2, down=0, ties=0)
    with pytest.raises(ValueError, match="BIAS_SUM"):
        b.attribution(g, parts, 0.0, cuts)


def test_aggregate_improvement_cannot_hide_a_reversal_regression():
    def page(n):
        x = dict(n=n, up_bias=0.10, balanced=0.49, correct=1)
        z = dict(n=n, up_bias=-0.07, balanced=0.50, correct=1)
        return dict(before=x, after=z, ordered=dict(before=x.copy(), after=z.copy()))

    years = {
        k: dict(page(n), months={str(m): page(1) for m in range(n)})
        for k, n in (("2025", 12), ("2026", 6))
    }
    years["2026"]["quarter"] = page(3)
    assert all(z["passed"] for z in b.gates(years).values())
    years["2026"]["quarter"]["ordered"]["after"]["correct"] = 0
    assert not b.gates(years)["Q2"]["passed"]


def test_periods_replay_issued_rows_and_only_score_known_pairs():
    t = np.array(
        [f"2026-{m:02}-{d:02}" for m in range(1, 7) for d in range(1, 7)],
        dtype="datetime64[ns]",
    ).view(np.int64)

    def repeat(values):
        return np.tile(values, 6)

    prior = 0.125
    g = repeat([0.1, 0.3, -0.3, 0.0, 0.4, -0.1])
    d = dict(
        issue=t,
        side=repeat([2, 1, -1, -1, 0, 2]),
        issued=repeat([True, True, True, False, True, True]),
        pred=g,
        raw=-g,
        weighted=np.column_stack((g - prior, np.zeros(len(t)))),
        state=repeat([5, 1, 6, 5, 1, 6]),
    )
    cuts = {"10": {"cut": 0.1}}

    def expected(sl):
        use = np.zeros(len(t), bool)
        use[sl] = True
        return b.s.bands(d, use & d["issued"], prior, cuts)

    old = expected(slice(None))
    old["months"] = {m: expected(sl) for m, sl in b.w._issue_months(t, 2026).items()}
    old["quarter"] = expected(slice(18, None))
    previous = dict(
        fixed=old["all"]["candidate"],
        months={k: dict(fixed=v["all"]["candidate"]) for k, v in old["months"].items()},
        quarter=dict(fixed=old["quarter"]["all"]["candidate"]),
        both=dict(
            fixed=b.base.binary(
                g[np.isin(d["state"], [5, 6]) & (d["side"] > 0)], np.zeros(12, bool)
            )
        ),
    )
    res = b.periods(2026, d, prior, cuts, old, previous)
    assert res["issued"] == 30 and res["after"]["n"] == 18
    assert (
        res["ordered"]["before"]["n"] == 12 and res["ordered"]["after"]["correct"] == 12
    )
    assert res["quarter"]["gained"] == 3 and res["months"]["2026-06"]["gained"] == 1
    old["months"]["2026-05"]["10"]["issued_up"] += 1
    with pytest.raises(ValueError, match="BIAS_REPLAY"):
        b.periods(2026, d, prior, cuts, old, previous)
