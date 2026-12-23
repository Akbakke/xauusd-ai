import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_common_mode_v1 as j


def test_remove_one_issue_at_a_time():
    x = np.random.default_rng(48).normal(size=(70, 128)).astype(np.float32)
    w = np.linspace(-0.03, 0.06, 128)
    gap = x @ w + 0.12
    prob = np.exp(np.column_stack([gap * 0, gap, gap * 0]))
    prob /= prob.sum(1, keepdims=True)
    trial, _ = j.remove(gap, x, prob, w, 0.12)
    np.testing.assert_allclose(trial, x @ (w - w.mean()) + 0.12, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        trial[33:34],
        j.remove(gap[33:34], x[33:34], prob[33:34], w, 0.12)[0],
        rtol=0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="AXIS_REPLAY"):
        j.remove(gap, x[::-1], prob, w, 0.12)


def test_constant_and_zero_sum():
    x = np.ones((2, 128))
    for w in (np.full(128, 1 / 128), np.tile([1.0, -1.0], 64)):
        gap = x @ w + 0.1
        p = np.exp(np.column_stack([gap * 0, gap, gap * 0]))
        p /= p.sum(1, keepdims=True)
        trial, _ = j.remove(gap, x, p, w, 0.1)
        np.testing.assert_allclose(trial, 0.1, rtol=0, atol=1e-12)


def test_additional_primary_gates(monkeypatch):
    monkeypatch.setattr(
        j.score, "decision", lambda *args: dict(stops=[], status="TRAIN_ONLY")
    )
    old = dict(brier=0.25, log_loss=0.7)
    x = dict(brier=0.24, log_loss=0.66, auc=0.52, balanced=0.51)
    d = dict(history=x, recent=old, recent_prior=old)
    pages = {k: dict(all=dict(report=dict(direction=d))) for k in j.score.pool.WINDOWS}
    ci = dict(upper95=-0.001)
    out = dict(
        pages=pages,
        delta=dict(pooled=dict(brier=ci, log_loss=ci)),
        months={},
        short={},
        holm={},
    )
    assert j.decide(out)["status"] == "TRAIN_ONLY"
    ci["upper95"] = 0.0
    assert j.decide(out)["status"] == "REJECT"
    x["auc"] = 0.5
    assert "2024_auc_floor" in j.decide(out)["stops"]
