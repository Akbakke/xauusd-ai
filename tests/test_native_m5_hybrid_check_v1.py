import numpy as np
import pytest

from gx1.audit import native_m5_hybrid_check_v1 as qa
from gx1.audit import native_m5_hybrid_scores_v1 as scores
from gx1.audit import native_m5_post_hit_paired_pool_v1 as pool


def test_independent_factorization_and_loss():
    s = np.tile(np.arange(-1, 6), 10)
    truth, use = qa.ex.model.labels(s)
    q = np.random.default_rng(20261225).uniform(0.03, 0.97, (len(s), 5))
    p = qa.ex.model.law(q)
    tasks = {
        k: scores._binary(truth[x, i], q[x, i])
        for i, (k, x) in enumerate(zip(qa.KEYS, use.T))
    }
    page = dict(tasks=tasks, six=scores._six(s[s >= 0], p[s >= 0]))
    assert len(qa.verify(q, p, truth, use, s, page)) == len(s)
    with pytest.raises(ValueError, match="AUDIT_FACTOR"):
        qa.verify(q, p[::-1], truth, use, s, page)


def test_independent_replay_uses_same_windows():
    times = [
        np.arange(250, dtype=np.int64) * qa.DAY + i * 365 * qa.DAY for i in range(3)
    ]
    _, slots, wt = pool.stratified(times)
    rng = np.random.default_rng(20261222)
    d = [None, rng.normal(size=250), rng.normal(size=250)]
    v = np.r_[d[1], d[2]]
    old = wt @ np.bincount(slots[250:], weights=v) / (wt @ np.bincount(slots[250:]))
    assert np.allclose(
        qa.resample(times, d), np.quantile(old, [0.025, 0.975]), rtol=0, atol=1e-12
    )


def test_earlier_event_and_conflicting_future_mask():
    t = np.arange(15, dtype=np.int64) * qa.DAY // 288
    grid = np.repeat(t[:, None], 5, axis=1)
    px = np.full((15, 4), 100.0)
    px[1, 1] = 101.0
    origins = np.zeros((15, 3), int)
    origins[1, 0] = 1
    first = np.zeros((15, 2), int)
    first[0, 0] = 1
    s = np.zeros(15, int)
    s[0] = 1
    s[-1] = -1
    d = dict(
        issue=t,
        year=np.full(15, 1970),
        seen=np.repeat((s >= 0)[:, None], 12, axis=1),
        last_input_ns=t,
        tf_closed_ns=grid,
        rows=np.arange(15),
        mature_ns=t + qa.DAY // 24,
        day_mature_ns=t + qa.DAY,
        first=first,
        full=s >= 0,
        reason=(s < 0).astype(int),
        state=s,
        mask=qa.ex.model.labels(s)[1],
        ohlc=px,
        h1_atr=np.ones(15),
        origins=origins,
        recheck=origins[:, 0],
    )
    assert np.array_equal(qa.ledger(d)[0], s)
    d["mask"][-1, 2] = True
    with pytest.raises(ValueError, match="AUDIT_MASKS"):
        qa.ledger(d)
