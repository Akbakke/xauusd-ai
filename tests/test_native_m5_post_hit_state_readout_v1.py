import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_state_readout_v1 as r


def test_current_unknown_quiet_and_positive_before_censoring():
    def col(*v):
        return np.array(v, bool)[:, None]

    d = dict(
        issued=np.array([1, 1, 1, 1, 0], bool),
        current_activity_known=col(0, 1, 1, 1, 1),
        current_activity=col(0, 0, 1, 1, 1),
        current_direction_known=col(1, 1, 1, 0, 1),
        current_up=col(1, 1, 0, 0, 1),
        state_activity_known=col(0, 1, 1, 1, 1),
        state_activity=col(0, 0, 1, 1, 1),
        state_direction_known=col(0, 1, 1, 0, 1),
        state_up=col(0, 1, 0, 0, 1),
        turn_known=col(1, 0, 1, 0, 1),
        turn=col(1, 0, 0, 0, 1),
    )
    assert r.cells(d, 0).tolist() == [2, 5, 7, 6, 8]
    targets = r.labels(d, 0)
    assert [np.flatnonzero(mask).tolist() for mask, y in targets.values()] == [
        [1, 2, 3],
        [2],
        [0, 2],
    ]
    use, y, p = r.market({k: np.zeros((5, 2)) for k in r.TASKS}, targets)
    assert y.tolist() == [1, 0] and np.flatnonzero(use).tolist() == [1, 2]
    np.testing.assert_allclose(p, np.broadcast_to([0.25, 0.50, 0.25], p.shape))
    d["state_up"][:] = True
    assert r.cells(d, 0).tolist() == [2, 5, 7, 6, 8]


def test_fit_control_gradient_and_holdout_isolation():
    rng = np.random.default_rng(329)
    t = (
        np.arange("2024-01-01", "2024-12-29", dtype="datetime64[h]")
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    fit, later = r.prior.split(t, 2024)
    x = rng.normal(size=(len(t), 128))
    y = rng.uniform(size=len(t)) < 0.4
    ids = rng.integers(3, 9, size=len(t))
    ck, record = r.fit_cell(ids[fit], x[fit], y[fit])
    assert (
        t[fit][-1] + r.prior.DAY < t[later][0]
        and t[fit.stop] + r.prior.DAY == t[later][0]
    )
    for cell in range(9):
        values = y[fit][ids[fit] == cell]
        assert np.exp(ck[cell]) == pytest.approx(
            (1 + values.sum()) / (1 + (~values).sum())
        )
    g = r.predict(ids, x, ck)
    np.testing.assert_array_equal(g[:, 0], ck[ids])
    grad = (
        x[fit].T @ (1 / (1 + np.exp(-g[fit, 1])) - y[fit]) / fit.stop
        + record["ridge"] * ck[9:]
    )
    assert abs(grad).max() < 1e-9
    y[fit.stop :] = ~y[fit.stop :]
    assert np.array_equal(r.fit_cell(ids[fit], x[fit], y[fit])[0], ck)
    with pytest.raises(ValueError, match="RESIDUAL_FIT_AXIS"):
        r.fit_cell(ids[fit], x[fit], np.zeros(fit.stop, bool))


def test_paired_support_and_counts():
    d = np.array([-1.0, 2.0, 4.0])
    result = r.paired(d, np.array([0, 0, 1]), np.array([[2, 0], [0, 2], [1, 1]]))
    assert result["delta"] == pytest.approx(5 / 3)
    np.testing.assert_allclose(
        result["ci"], np.percentile([0.5, 4.0, 5 / 3], [2.5, 97.5])
    )
    y = np.tile([False, True], 130)
    gap = np.where(y, 1.0, -1.0)
    assert r.side_counts(gap, y, np.arange(len(y)) // 10)["supported"]
    assert not r.side_counts(abs(gap), y, np.arange(len(y)) // 10)["supported"]


def test_full_state_comparison_and_gate():
    n = 520
    y = np.tile([0, 0, 1, 1], 130).astype(bool)
    a = np.tile([0, 1], 260).astype(bool)
    known = np.ones(n, bool)
    d = dict(
        issued=known,
        state_activity_known=known[:, None],
        state_activity=a[:, None],
        state_direction_known=known[:, None],
        state_up=y[:, None],
        current_direction_known=known[:, None],
        current_up=y[:, None],
        turn_known=known[:, None],
        turn=y[:, None],
    )
    for k in r.TASKS:
        gap = np.where(a if k == "activity" else y, 1.0, -1.0)
        d["M5" + k] = np.column_stack((np.roll(gap, 2 if k == "side" else 1), gap))
        d["M5" + k + "_unseen"] = ~known
    week = np.arange(n) // 20
    model = r.panel(d, 0, "M5", (week, week, np.ones((4, 26))))
    assert model["market"]["counts"] == [130, 260, 130]
    assert model["market"]["log"]["delta"] < 0 and model["side"]["trial"]["auc"] == 1
    assert model["market"]["correct"][1] == n
    counts = r.directions(d, 0, "M5", known, week)
    pages = {key: dict.fromkeys(r.SCALES, model) for key in r.pool.WINDOWS}
    months = {
        f"{yr}-{m:02}": dict.fromkeys(r.SCALES, counts)
        for yr in r.prior.grad.YEARS
        for m in range(7, 13)
    }
    assert r.decision(pages, months)["status"] == "TRAIN_ONLY"
    model["side"]["unseen"] = 1
    assert r.decision(pages, months)["status"] == "UNRESOLVED"
    model["turn"]["brier"]["ci"][1] = 0.1
    assert "2024_D1_turn_brier" in r.decision(pages, months)["stops"]


def test_four_step_rejection_and_fixed_longer_solve():
    rng = np.random.default_rng(603)
    x = rng.normal(size=(4096, 128))
    x[:, 0] *= 5.0
    y = x[:, 0] + rng.normal(size=len(x)) > 0
    ids = np.zeros(len(y), int)
    logit = np.log(y.sum() + 1.0) - np.log((~y).sum() + 1.0)
    with pytest.raises(ValueError, match="RESIDUAL_CONVERGENCE"):
        r.solver.fit(x, y, np.ones(len(y)), np.full(len(y), logit))
    ck, trace = r.fit_cell(ids, x, y)
    assert len(trace["objective"]) == r.STEPS + 1 == 13
    assert trace["max_gradient_at_four"] >= 1e-9 > trace["max_gradient"]
    assert (np.diff(trace["objective"]) <= 1e-12).all()
    assert np.isfinite(ck).all()
