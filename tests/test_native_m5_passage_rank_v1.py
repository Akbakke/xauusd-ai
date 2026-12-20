"""Synthetic accounting tests for the frozen tie correction."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_rank_v1 as r


def test_independent_pair_matrix_and_direction():
    rng = np.random.default_rng(12)
    old, new = rng.integers(-1, 2, (2, 301)).astype(float)
    up = rng.integers(0, 2, len(old)).astype(bool)
    group = rng.integers(0, 2, len(old))
    matrix = np.zeros((3, 3), dtype=int)
    for i in np.flatnonzero(up):
        for j in np.flatnonzero(~up):
            if group[i] == group[j]:
                a, b = (int(np.sign(f[i] - f[j])) + 1 for f in (old, new))
                matrix[a, b] += 1
    assert (matrix > 0).all() and np.array_equal(
        matrix, r.transitions(old, new, up, group)
    )
    pooled = r.transitions(old, new, up, np.zeros_like(group))
    n = int(up.sum() * (~up).sum())
    before, after = (
        {"pairs": n, "auc": r.ht.wins(f, up) / (2 * n)} for f in (old, new)
    )
    r.check_table(pooled, before, after)
    with pytest.raises(ValueError, match="RANK_PAIRS"):
        r.check_table(pooled.T, before, after)
    new[0] = np.nan
    with pytest.raises(ValueError, match="RANK_ARRAYS"):
        r.transitions(old, new, up, group)


def test_clock_rank_can_change_without_moving_the_forecast():
    n = 11
    clock = torch.arange(288)[None, :] <= torch.arange(1, 12)[:, None]
    y = torch.tensor([1] * 5 + [2] * 6)
    end = torch.full_like(y, 2)
    last = torch.ones_like(y)
    counts = torch.tensor([128043, 130279, 130304, 19622])
    h = r.x.a.risk.SharedTimePassageReadout(2, counts)
    z = h(torch.zeros(n, 2)).detach()
    old = z.clone()
    audit = r.compare(z, (end, y), clock, last, np.full(n, 2023))
    assert torch.equal(old, z)
    v = audit["60"]
    assert v["constant"] == v["rows"] == 11 and v["pairs"] == 30
    assert v["after"] == 30 and v["before"] != 30
    assert np.array_equal(v["pooled"], v["by_year"]["2023"])
    assert np.asarray(v["pooled"])[:, 1].sum() == 30
    z[:, 1:, 1] += 0.25
    after = r.compare(z, (end, y), clock, last, np.full(n, 2023))
    assert after["60"]["constant"] == 1 and after["10"] == audit["10"]
    assert after["60"]["after"] == 0
