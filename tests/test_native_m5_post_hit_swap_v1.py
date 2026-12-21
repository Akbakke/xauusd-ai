"""Frozen weight exchange, distinct intercepts, calls and matched scores."""

from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_swap_v1 as job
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


def test_transfer_keeps_own_bias_and_other_tasks():
    x = np.array([[1, 2], [2, -1], [0, 0]], dtype=np.float32)
    left = dict(weight=np.array([0.5, 0.1]), bias=0.4)
    right = dict(weight=np.array([-0.7, 0.2]), bias=3.0)
    prior = -0.3
    old = x @ left["weight"] + 0.1
    data = dict(
        raw=old.copy(), hidden=x, turn=object(), first=object(), constant=object()
    )
    z, err = job.transfer(data, left, right, prior)
    assert err < 1e-12
    np.testing.assert_allclose(z["raw"], x @ right["weight"] + 0.1)
    assert (data["raw"] == old).all()
    assert all(z[k] is data[k] for k in ("first", "turn", "constant"))
    with pytest.raises(ValueError, match="IDENTITY"):
        job.transfer(data, left, right, prior + 0.01)


def test_flips_use_truth_only_for_reporting():
    mask = np.array([False] + [True] * 7)
    x = np.array([55, -1, -1, 1, 1, -1, 0, -1.0])
    z = np.array([-9, 2, 2, -2, -2, 0, -1, 1.0])
    side = np.array([-1, -1, 0, 1, 2, 1, 2, 1])
    v = job.changes(x, z, mask, side)
    assert v["issued"] == 7 and v["raised"] == 4
    assert v["flips"] == dict(
        to_up=dict(up=1, down=0), to_down=dict(up=1, down=1), with_tie=2
    )
    assert v["delta_mean"] == pytest.approx((z - x)[1:].mean())
    use = side > 0
    brier = lambda g: job.base.binary(g[use], side[use] == 1)["brier"]
    assert sum(v["brier_parts"].values()) == pytest.approx(brier(z) - brier(x))
    assert job.changes(z, x, mask, side)["delta_mean"] == pytest.approx(
        -v["delta_mean"]
    )


def test_score_direction_and_preservation(monkeypatch):
    src, di, models, pred, prior, sl = synthetic()
    window = SimpleNamespace(origin=src, pred=pred, prior=prior, di=di)
    monkeypatch.setattr(job.w, "_issue_months", lambda *args: {"all": sl})
    page = job.compare(window, tuple(models.values()))
    assert page["changed_calls"] == 93
    assert page["w831"]["correct"] == 93
    assert page["w554"]["ties"] == 93
    assert page["rank_delta"]["auc"]["delta"] == pytest.approx(0.5)
    assert page["paired"]["brier"]["delta"] < 0
    assert page["shifts"]["flips"]["with_tie"] == 93
    verdict = job.verdict(page)
    assert (
        verdict["checks"]["preserved"]
        and not verdict["checks"]["better_auc"]
        and not verdict["all_pass"]
    )


def test_only_required_states():
    assert job.protocol()["primary"] == 831 and job.protocol()["replication"] == 554
    assert list(map(lambda k: job.ep.TAILS[k][0], job.YEARS)) == [554, 831]
    assert job.FILES == job.yr.FILES[1:3] and job.CALLS == 556
    assert not job.protocol()["selection"]
