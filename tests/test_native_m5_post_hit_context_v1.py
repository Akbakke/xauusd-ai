"""Synthetic direct contrast, matched jackknife and protected route."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_context_v1 as job
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing


def test_exact_context_route_and_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def fake():
    parts = np.array(
        [
            [0.05, 0.01, -0.02, -0.09, 0.002],
            [-0.03, 0.02, -0.05, 0.1, 0.001],
            [0.01, -0.05, 0.03, 0.0, 0.003],
        ]
    )
    raw = parts.sum(1) + 0.02
    probs = job.level.replace_side(np.tile([0.1, 0.4, 0.5], (3, 1)), raw)
    return dict(
        raw=raw,
        probs=probs,
        parts=parts,
        state=np.array([5, 6, 3]),
        first=np.ones(3),
        turn=np.ones((3, 2)),
    )


def test_only_direct_term_and_no_future_or_labels():
    data = fake()
    snapshot = {k: v.copy() for k, v in data.items()}
    cur = job.intervene(data, 0.019, 0.001)
    np.testing.assert_allclose(cur["fixed"], [0.062, -0.039, 0.013])
    assert all(
        cur[k] is data[k] and np.array_equal(v, data[k]) for k, v in snapshot.items()
    )
    data["state"][:] = 0
    data["parts"][1:, 3] *= -1
    data["raw"][1:] = data["parts"][1:].sum(1) + 0.02
    data["probs"] = job.level.replace_side(data["probs"], data["raw"])
    new = job.intervene(data, 0.019, 0.001)
    np.testing.assert_allclose(new["fixed"], cur["fixed"], rtol=0, atol=1e-12)
    gap, prob = job.level.without_direct_global(
        data["raw"], data["probs"], data["parts"]
    )
    assert np.array_equal(prob[:, 0], snapshot["probs"][:, 0])
    assert np.array_equal(prob[2], data["probs"][2])
    with pytest.raises(ValueError, match="CONTEXT_INTERVENTION"):
        job.intervene(data, 0.02, 0.001)
    with pytest.raises(ValueError, match="CONTEXT_DIRECT_INPUT"):
        job.level.without_direct_global(-data["raw"], data["probs"], data["parts"])


def test_week_utc_monday_delete_one_nonuniform_weights_and_ties():
    start = np.datetime64("2025-12-29", "ns").astype(np.int64)
    t = start + np.array([-1, 0, 1, 2, 3, 4, 2016, 2017]) * job.src.task.TICK
    y = np.array([1, 2, 0, -1, 1, 1, 2, 1])
    a = np.array([1.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 1.0])
    b = np.array([1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 0.0])
    z = job.jackknife(t, y, a, b)
    assert z["weeks"] == 3
    # Paired correct-count changes per week are 0/1, +2/3 and -2/2.
    v = np.array([0 / 5, -2 / 3, 2 / 4])
    assert z["accuracy"]["delta"] == 0
    assert z["accuracy"]["hi"] == pytest.approx(1.96 * np.std(v) * np.sqrt(2))
    for key in ("brier", "log_loss", "accuracy"):

        def score(g):
            return job.base.binary(g[y > 0], y[y > 0] == 1)[key]

        assert z[key]["delta"] == pytest.approx(score(b) - score(a))
    with pytest.raises(ValueError, match="CONTEXT_WEEKS"):
        job.jackknife(t[1:5], y[1:5], a[1:5], b[1:5])
