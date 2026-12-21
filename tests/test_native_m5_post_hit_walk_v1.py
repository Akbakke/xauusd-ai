"""Chronological boundaries, matched ranking and scoring."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_walk_v1 as job
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests.test_native_m5_post_hit_drscore_v1 import synthetic


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_prefix_is_purged():
    from tests.test_native_m5_post_hit_training_v1 import basis

    visits = job.ep.visits(basis())
    axes = {
        str(y): dict(first_issue_ns=y * 100, last_target_maturity_ns=y * 100 + 99)
        for y in job.a.TRAIN
    }
    folds = job.boundaries(visits, axes)
    assert [v["step"] for v in folds.values()] == [277, 554, 831]
    assert job.CALLS == 832 and folds["2024"]["previous_rows"] == 212420
    visits[20][2] = 2022
    with pytest.raises(ValueError, match="BOUNDARY"):
        job.boundaries(visits, axes)
    visits[20][2] = 2021
    axes["2021"]["last_target_maturity_ns"] = axes["2022"]["first_issue_ns"]
    with pytest.raises(ValueError, match="BOUNDARY"):
        job.boundaries(visits, axes)


def test_week_sign_matches_independent_pairs_including_half_ties():
    n = 29
    i = np.arange(n)
    week = i // 8
    t = week * job.d.level.WEEK
    up = i % 3 == 0
    group = i % 2
    z = (i % 5).astype(float)
    a = job.within_week(t, up, group, {"model": z, "tie": np.ones(n)})
    valid = [
        (j, k)
        for j in range(n)
        for k in range(n)
        if week[j] == week[k] and up[j] and not up[k] and group[j] == group[k]
    ]

    def empirical(pairs):
        return np.mean([float(z[j] > z[k]) + 0.5 * (z[j] == z[k]) for j, k in pairs])

    left = np.array(
        [empirical([(j, k) for j, k in valid if week[j] != m]) for m in np.unique(week)]
    )
    assert len(valid) == a["pairs"] and a["usable_rows"] == len(
        set(sum(([j, k] for j, k in valid), []))
    )
    assert a["model"]["auc"] == pytest.approx(empirical(valid))
    assert a["model"]["hi"] - a["model"]["auc"] == pytest.approx(
        1.96 * np.std(left) * np.sqrt(len(left) - 1)
    )
    assert a["tie"] == dict(auc=0.5, lo=0.5, hi=0.5)
    missing = job.within_week(t, up, i, {"model": z})
    assert missing["pairs"] == 0 and missing["model"]["auc"] is None


def context(di):
    a = np.ones((len(di), 5, 3))
    a[:, :, 0] = di[:, None]
    a[:, :, 1:] = np.arange(1, len(di) + 1)[:, None, None]
    return a


def test_known_rates_are_not_learned_from_equal_or_missing():
    d = np.tile([-1, 1], 6)
    y = np.array([1, 2, 1, 2, 2, 1, 0, -1, 1, 2, -1, 0])
    h = job.past(context(d), y)
    assert h["prior"]["gap"] == 0
    assert h["prior"]["n"] == 8
    assert h["positive"]["gap"] == pytest.approx(-np.log(3))
    assert h["negative"]["gap"] == pytest.approx(np.log(3))
    assert h["issues"] == 12
    with pytest.raises(ValueError, match="RATE"):
        job.past(context(d), np.where(y == 2, 1, y))


def test_aligned_evaluation_with_missing_bars_and_unscheduled_issues(monkeypatch):
    src, di, models, pred, prior, _ = synthetic()
    old = job.past(context(di)[src["issued"]], src["side"][src["issued"]])
    src["last"][4:7] = 2
    monkeypatch.setattr(
        job.w,
        "_issue_months",
        lambda *args: {str(k): slice(k * 24, k * 24 + 24) for k in range(4)},
    )
    rec = dict(src, walk=pred, ctx=context(di), step1109=src["raw"], pcontrast=pred)
    page = job.summarize(rec, models["sequence"], src, prior, 2024, old)
    assert page["issued"] == 95 and page["different"] == 93
    assert page["walk"]["correct"] == 93 and page["pcontrast"]["correct"] == 93
    assert page["local_n"] == 60 and page["walk"]["local_common_right"] == 60
    assert page["within"]["week_sign"]["walk"]["auc"] == 1.0
    assert page["within"]["week_sign"]["step1109"]["auc"] == 0.5
    for kind in ("mtf", "regime", "volatility", "sign"):
        assert sum(v["issued"] for v in page["groups"][kind].values()) == 95
    assert page["groups"]["mtf"]["UUUDU"]["walk"]["n"] == 0
    assert job.verdict({"2024": page})["all_pass"]
    page["within"]["week_sign"]["walk"]["lo"] = 0.5
    assert not job.verdict({"2024": page})["all_pass"]
