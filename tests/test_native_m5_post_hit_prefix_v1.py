"""Tests for leakage at a calendar boundary, shared support and schedule parity."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_prefix_v1 as j


def example(n=600):
    stop = j.init.warm.cut_ns(2022) - j.decade.DAY
    t = stop + np.arange(-n, 17, dtype=np.int64) * j.init.task.TICK
    axis = dict(
        rows=n,
        issue_ns_sha256=j.decade.digest(t[:n]),
        last_target_maturity_ns=int(t[n - 1]) + j.decade.DAY,
    )
    return n, t, axis


def test_shortened_target_and_calendar_and_exclusive_boundary():
    n, t, _ = example(702)
    provider = SimpleNamespace(issue_ns=t)
    ids = np.arange(len(t))
    clock = torch.arange(len(t))[:, None]
    targets = tuple(clock + k for k in range(5))
    item = dict(rows=n, first=0, stop=n)
    chosen, y, m = j.partition((ids, targets, clock), item, provider, 2022)
    assert len(chosen) == len(m) == n and len(m[2 * j.a.B :]) == 190
    assert all(torch.equal(v, targets[i][:n]) for i, v in enumerate(y))
    assert t[n] + j.decade.DAY == j.init.warm.cut_ns(2022)
    for bad in (n - 1, n + 1, len(t), len(t) + 1):
        with pytest.raises(ValueError, match="PREFIX_PARTITION"):
            j.partition((ids, targets, clock), dict(item, rows=bad, stop=bad), provider, 2022)


def test_calendar_and_tied_cuts_without_validation_influence():
    n, t, axis = example()
    issued = np.arange(len(t)) % 2 == 0
    x = np.ones((len(t), 5, 3))
    x[:, 2, 1:] = np.arange(len(t))[:, None] // 10
    original = j.lock(t, issued, x, axis, 2022)
    assert original["issued"] == 300 and list(original["limits"].values()) == [[19, 39], [19, 39]]
    x[~issued] = np.nan
    x[n:] = np.nan
    assert j.lock(t, issued, x, axis, 2022) == original
    with pytest.raises(ValueError, match="PREFIX_CLOCK"):
        j.lock(t, issued, x, dict(axis, rows=n + 1), 2022)
    with pytest.raises(ValueError, match="PREFIX_CLOCK"):
        j.lock(t + 1, issued, x, axis, 2022)


def test_pc_strength_uses_complete_scheduled_rows_and_ties():
    n, t, axis = example()
    z = j.a.clock(t)
    issued = (z[:, 0] & z[:, j.s.AT]).numpy()
    x = np.broadcast_to(np.arange(len(t))[:, None, None], (len(t), 5, 3))
    lock = j.lock(t, issued, x, axis, 2022)
    gap = np.zeros(n, dtype=float)
    gap[::2] = 0.5
    got = j.confidence_cuts(t[:n], gap, axis, 2022, lock)
    assert list(sorted(map(int, got))) == [1, 5, 10, 20]
    assert all(v["selected"] == int(((gap > 0) & issued[:n]).sum()) for v in got.values())
    with pytest.raises(ValueError, match="PREFIX_CONFIDENCE_AXIS"):
        j.confidence_cuts(t[:n] + 1, gap, axis, 2022, lock)
    with pytest.raises(ValueError, match="PREFIX_CONFIDENCE_CLOCK"):
        j.confidence_cuts(t[:n], gap, axis, 2022, dict(lock, issued=0))


def test_unobservable_issues_never_select_and_unknown_stays_in_coverage():
    issue = np.arange(5, dtype=np.int64) * j.init.task.TICK + j.init.warm.cut_ns(2022)
    x = np.ones((5, 5, 3))
    c = j.coverage(
        x,
        np.array([True] * 4 + [False]),
        np.array([-1, 0, 1, 2, -1]),
        issue,
        dict(adx14=[1, 2], atr_bps_14=[1, 2]),
    )
    assert c["all"] == dict(issued=4, unknown_equal_up_down=[1, 1, 1, 1])
    assert c["regime"]["range_proxy"] == c["volatility"]["low"] == c["mtf"]["UUUUU"] == c["all"]


def test_annual_tails_no_pooling_or_padding():
    a = dict(year=2021, first=13, stop=13 + 70590, rows=70590, batches=276, tail=190)
    b = dict(year=2022, first=a["stop"], stop=a["stop"] + 256, rows=256, batches=1, tail=0)
    assert j.visits([a, b])[-2:] == [[276, 1, 2021, 275, 190], [277, 1, 2022, 0, 256]]
    for bad in (
        dict(b, year=2023),
        dict(b, tail=256),
        dict(b, first=b["first"] + 1, stop=b["stop"] + 1),
    ):
        with pytest.raises(ValueError, match="PREFIX_ORDER"):
            j.visits([a, bad])
