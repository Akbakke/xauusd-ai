"""Only synthetic and protected no-launch checks."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_spread_initial_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


@pytest.mark.parametrize(
    "n,year", [(70590, 2021), (70855, 2021), (70881, 2022), (70684, 2023)]
)
def test_aligned_once(n, year):
    x = torch.arange(n)
    ids = np.arange(n) + 100
    order, (rows, (t, mask), clock) = j.reorder(ids, (x, x % 7 != 0), x + 2, year)
    assert np.array_equal(np.sort(rows), ids)
    assert np.array_equal(t.numpy() + 100, rows)
    assert torch.equal(mask, t % 7 != 0) and torch.equal(clock, t + 2)
    assert not np.array_equal(order, np.arange(n))
    assert all((np.diff(rows[take]) > 0).all() for take in j.a.batches(n))


def test_only_width_change_is_reconcilable():
    n = j.a.B * 2 + 28
    order = j.spread.allocation(n, 2023)
    hidden = np.ones((n, 5, 3), dtype=np.float32)
    expected = j.digest(hidden)
    z = hidden[order].copy()

    def replay(ids):
        return hidden[ids]

    assert j.reconcile(z, order, expected, None)["width_probes"] == 0
    changed = np.flatnonzero((order >= n - 28) != (np.arange(n) >= n - 28))
    z[changed] += np.finfo(np.float32).eps
    assert j.reconcile(z, order, expected, replay)["changed_width_rows"] == len(changed)
    same = np.flatnonzero((order < n - 28) & (np.arange(n) < n - 28))
    z[same[0]] += np.finfo(np.float32).eps
    with pytest.raises(ValueError, match="SPREAD_HIDDEN_DRIFT"):
        j.reconcile(z, order, expected, replay)
    z[changed] += 1
    with pytest.raises(AssertionError):
        j.reconcile(z, order, expected, replay)


def test_real_losses_in_synthetic_order(monkeypatch):
    fixture, provider, y, t = full.synthetic()
    n = 2 * j.a.B + 32
    ids = np.arange(n, dtype=np.int64)
    provider.issue_ns = ids + 5
    gather = provider.gather
    provider.gather = lambda rows, max_rows: gather(rows % len(t), max_rows)
    body = fixture
    body.width = 9

    def forward(seq_x):
        h = seq_x[:, None].expand(-1, 5, -1)
        return body.readout(seq_x), h

    monkeypatch.setattr(body, "forward", forward)
    monkeypatch.setattr(
        j.prefix.s.check, "check_tails", lambda *args: dict.fromkeys(j.TF, {})
    )
    data = (ids, tuple(z[ids % len(t)] for z in y), t[ids % len(t)])
    item = dict(first=0, year=2022, rows=n, batches=3, tail=32)
    control = j.init.evaluate(body, provider, *data)
    row = j.evaluate(body, provider, data, item, control)
    j.check_year(row, item, control)
    assert row["hidden_sha256"] != row["verified_sha256"]
    assert not body._forward_hooks
    for defect in (
        dict(order_sha256=""),
        dict(verified_sha256=""),
        dict(tails={}),
        dict(support=[[1, 1, 1]] * 3),
        dict(loss_sums=[0, 0, 0]),
    ):
        with pytest.raises(ValueError):
            j.check_year(dict(row, **defect), item, control)
