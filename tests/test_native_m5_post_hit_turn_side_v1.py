"""Fixed-total ordered direction and admission checks."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_turn_side_v1 as job
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests.test_native_m5_post_hit_drscore_v1 import synthetic
from tests.test_native_m5_post_hit_path_side_v1 import probs, table


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_previous_year_rates_and_legal_bounds():
    hist = np.array([10, 4, 1, 12, 1, 4])
    first = np.array([[0.2, 0.4, 0.3, 0.1], [0, 0.2, 0.8, 0], [1, 0, 0, 0]])
    pair = np.array([[0.2, 0.1], [0.18, 0.77], [0.0, 0.0]])
    ref, c, limited = job.alternatives(first, pair, hist)
    np.testing.assert_allclose(ref[0], [0.08, 0.24])
    np.testing.assert_allclose(c, [[0.075, 0.225], [0.15, 0.8], [0.0, 0.0]])
    assert limited.tolist() == [False, True, False]
    np.testing.assert_allclose(c.sum(1), pair.sum(1))
    np.testing.assert_allclose(
        job.alternatives(
            first, pair[:, ::-1].copy() * np.array([[1, 1], [0, 0], [0, 0]]), hist
        )[1][0],
        c[0],
    )
    with pytest.raises(ValueError, match="HISTORY"):
        job.alternatives(first, pair, np.zeros(6, dtype=int))
    with pytest.raises(ValueError, match="FIRST"):
        job.alternatives(first, pair[:, ::-1], hist)


def test_score_including_zero_and_same_bar_with_explicit_logarithms():
    y = np.tile([5, 6, 0, 1, 2, 3], 6)
    t = np.arange(len(y)) * job.d.level.WEEK
    pair = np.tile(
        [[0.2, 0.1], [0.1, 0.2], [0, 0], [0.15, 0.1], [0.1, 0.15], [0.3, 0.1]], (6, 1)
    )
    original = pair.copy()
    noise = pair[:, ::-1]
    v = job.ordered(t, y, noise, noise, pair)
    assert (
        v["events"] == 12
        and v["actual_up"] == 6
        and v["n"] == 36
        and v["zero_total"] == 6
    )
    assert v["model"]["direction"]["auc"] == 1 and v["control"]["direction"]["auc"] == 0
    assert v["model"]["direction"]["log_loss"] == pytest.approx(np.log(1.5))
    assert v["log_loss3"]["delta"] == pytest.approx(-np.log(2) / 3)
    assert v["model"]["signed_mse"] == pytest.approx(
        np.mean([0.9**2, 0.9**2, 0, 0.05**2, 0.05**2, 0.2**2])
    )
    assert np.array_equal(original, pair)
    with pytest.raises(ValueError, match="IDENTIFIED"):
        job.ordered(t, y + 4, noise, noise, pair)
    with pytest.raises(ValueError, match="SUPPORT"):
        job.ordered(t, y, noise, noise / 2, pair)


def test_paired_whole_weeks():
    week = np.repeat(np.arange(5), [1, 3, 2, 1, 4])
    d = np.arange(len(week), dtype=float) ** 2
    with pytest.raises(ValueError, match="WEEKS"):
        job.interval(week, d)
    a = job.interval(week * job.d.level.WEEK, d)
    left = [np.mean(d[week != v]) for v in np.unique(week)]
    assert a["weeks"] == 5 and a["delta"] == pytest.approx(d.mean())
    assert a["hi"] - a["delta"] == pytest.approx(1.96 * np.std(left) * 2)


def test_matched_forecasts_on_full_clock_and_missing_order(monkeypatch):
    src, _, _, pred, _, _ = synthetic()
    src["issue"] = np.arange(96) * 60 * job.d.level.MINUTE + job.d.level.WEEK * (
        np.arange(96) // 4 + 3
    )
    rec = dict(src, probs=probs(pred))
    rec["turn"][:, 0] = np.where(np.arange(96) % 2 == 0, 0.1, 0.05)
    rec["turn"][:, 1] = np.where(np.arange(96) % 2 == 0, 0.05, 0.1)
    slices = {str(i): slice(i * 8, i * 8 + 8) for i in range(12)}
    monkeypatch.setattr(job.w, "_issue_months", lambda *a: slices)
    endpoint = job.prev_job.predict(
        rec["first"], rec["turn"], rec["probs"], job.prev_job.rates(table())
    )["double"]

    def stats(sl):
        take = rec["side"][sl] > 0
        return dict(
            double=job.base.binary(endpoint[sl][take], rec["side"][sl][take] == 1)
        )

    old = stats(slice(None))
    old["double"]["ordered"] = job.walk.score.c.src.ordered_report(
        rec["turn"], rec["state"]
    )
    old.update(
        history=table().tolist(),
        quarter=stats(slice(72, None)),
        months={k: stats(s) for k, s in slices.items()},
    )
    v = job.evaluate(rec, old, table().sum(1), 2024)
    assert v["turn"]["events"] == 48 and v["turn"]["n"] == 79
    assert v["censored"] == 16 and v["blocked"] == 1 and v["issued"] == 95
    assert v["close"]["model"]["n"] == 93 and v["spaced"]["events"] == 48
    assert job.verdict({"2024": v})["checks"]["2024"]["direction_auc"]
    v["turn"]["model"]["direction"]["auc"] = 0.5
    assert not job.verdict({"2024": v})["checks"]["2024"]["direction_auc"]
    old["double"]["correct"] += 1
    with pytest.raises(ValueError, match="ENDPOINT"):
        job.evaluate(rec, old, table().sum(1), 2024)
