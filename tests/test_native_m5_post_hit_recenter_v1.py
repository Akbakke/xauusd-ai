"""Paired sign-level correction and admission checks."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_recenter_v1 as job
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


def rates():
    return dict(
        positive=dict(n=10, up=4, gap=np.log(4 / 6)),
        negative=dict(n=10, up=7, gap=np.log(7 / 3)),
    )


def test_matches_prior_only_clock_including_old_endpoint_and_no_feedback():
    t = (
        np.array([0, 1, 2, 3, 4, 2016, 2017, 4034], dtype=np.int64)
        * 5
        * job.level.MINUTE
        + 2 * job.level.WEEK
    )
    raw = np.array([0.2, 0.3, -0.4, 5.0, 0.6, 0.1, 0.2, 0.4])
    sign = np.array([1, -1, -1, 1, 1, 1, 1, 1])
    take = np.arange(len(t)) != 3
    p = probs(raw)
    old = rates()
    fixed, new, n = job.recenter(t, take, sign, raw, p, old)
    for i in range(len(t)):
        preceding = [
            raw[j]
            for j in range(i)
            if take[j] and sign[j] == sign[i] and t[i] - t[j] <= job.level.WEEK
        ]
        v = old["positive" if sign[i] > 0 else "negative"]["gap"]
        if preceding:
            v += raw[i] - sum(preceding) / len(preceding)
        assert n[i] == (len(preceding) if take[i] else 0)
        assert fixed[i] == pytest.approx(v if take[i] else raw[i])
    assert n.tolist() == [0, 0, 1, 0, 1, 2, 2, 0]
    assert np.array_equal(p[:, 0], new[:, 0]) and np.array_equal(p[~take], new[~take])
    changed = raw.copy()
    changed[3:] *= -1
    a = job.recenter(t, take, sign, changed, probs(changed), old)[0]
    assert np.array_equal(fixed[:3], a[:3])
    changed = raw.copy()
    changed[3] *= -1
    b = job.recenter(t, take, sign, changed, probs(changed), old)[0]
    assert np.array_equal(fixed[take], b[take])


@pytest.mark.parametrize("key", ["clock", "missing", "rates", "mass"])
def test_bad_input_fails_closed(key):
    t = 3 * job.level.WEEK + np.arange(5) * 5 * job.level.MINUTE
    raw = np.arange(5) * 0.01
    sign = np.ones(5)
    history = rates()
    p = probs(raw)
    if key == "clock":
        t[1] = t[0]
    if key == "missing":
        sign[1] = 0
    if key == "rates":
        history["positive"]["up"] = 5
    if key == "mass":
        p[3, 2] = p[3, 1]
    with pytest.raises(ValueError):
        job.recenter(t, np.ones(5, bool), sign, raw, p, history)


def test_paired_annual_and_month_support_excludes_future_labels(monkeypatch):
    src, di, arms, pred, prior, _ = synthetic()
    src["issue"] += job.level.WEEK
    src["last"][5:10] = 2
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
    pg = job.evaluate(rec, original, 2024)
    assert pg["fixed"]["n"] == 93 and pg["cold"] == 2
    assert (
        pg["fixed"]["ordered"] == original["walk"]["ordered"]
        and pg["fixed"]["first"] == original["walk"]["first"]
    )
    assert sum(m["fixed"]["n"] for m in pg["months"].values()) == 93
    assert not job.verdict({"2024": pg}, {"2024": original})["all_pass"]
    original["walk"]["correct"] -= 1
    with pytest.raises(ValueError, match="MATCH"):
        job.evaluate(rec, original, 2024)
