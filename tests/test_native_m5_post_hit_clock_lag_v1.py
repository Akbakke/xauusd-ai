"""Clock identity, target maturity and causal transfer for a fixed lag."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_clock_lag_v1 as j


def test_utc_intersection_and_schedule():
    issue = np.array([0, 1, 2, 3, 14, 15, 17, 18, 21], np.int64) * j.grad.DAY
    scheduled = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1], bool)
    older, newer = j.matched(issue, scheduled, slice(0, 4), slice(4, 8), slice(8, 9))
    assert older.tolist() == [0, 3] and newer.tolist() == [4, 6]
    with pytest.raises(ValueError, match="LAG_MATCH"):
        j.matched(issue, scheduled, slice(0, 4), slice(4, 8), slice(7, 9))


@pytest.mark.parametrize("year", j.grad.YEARS)
def test_same_probe_no_outcome_leakage(year):
    rng = np.random.default_rng(38)
    times = np.arange(
        j.grad.pair.init.warm.cut_ns(year),
        j.grad.pair.init.warm.cut_ns(year + 1) - j.grad.DAY,
        j.grad.DAY // 24,
    )
    n = len(times)
    hidden = rng.normal(size=(n, 8)).astype(np.float32)
    theta = torch.zeros(3, 9)
    state = (theta, theta.clone(), torch.full_like(theta, 1e-9), 550)
    data = dict(hidden=hidden, probs=np.repeat([[0.01, 0.495, 0.495]], n, axis=0))
    side = rng.integers(-1, 3, size=n)
    d = dict(
        issue=times,
        issued=np.ones(n, bool),
        side=side,
        recent=np.zeros(n),
        recent_prior=np.zeros(n),
        state=rng.integers(1, 7, size=n),
        history=np.zeros(n),
        pcontrast=np.zeros(n),
    )
    slices = list(j.grad.schedule(times, year))
    ref = [
        dict(
            first_probe_ns=int(times[dst.start]),
            last_probe_ns=int(times[dst.stop - 1]),
            probe_rows=int(dst.stop - dst.start),
        )
        for _, dst in slices
    ]
    original, history = j.evaluate(d, data, state, year, ref)
    assert len(history) == 25 and all(z["paired"] == 144 for z in history)
    for _, dst in slices:
        side[dst] = 2
    changed, _ = j.evaluate(d, data, state, year, ref)
    assert np.array_equal(original["trial"], changed["trial"])
    assert np.array_equal(original["control"], changed["control"])
    side[slices[0][0]] = 1
    new, _ = j.evaluate(d, data, state, year, ref)
    assert np.array_equal(changed["trial"], new["trial"])
    assert not np.array_equal(changed["control"][:144], new["control"][:144])
    assert np.array_equal(changed["control"][144:], new["control"][144:])
    page = j.grad.summary(original, j.blocks.draws(25, rng, 40))
    j.h.encoded(dict(history=history, page=page))
