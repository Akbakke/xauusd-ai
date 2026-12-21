"""Compare closed-form batch moments with explicit finite-population enumeration."""

from itertools import permutations, combinations
import numpy as np
import torch
import pytest
from gx1.audit import native_m5_post_hit_ten_overlap_v1 as j


@pytest.mark.parametrize("lead", j.LEADS)
def test_actual_gaps_unknowns_and_short_tail(lead):
    t = np.array([0, 1, 5, 12, 13, 14, 15, 16, 400], np.int64) * j.init.task.TICK
    valid = np.array([0, 1, 0, 1, 1, 1, 1, 0, 1], bool)
    x = np.array([0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0])
    report = j.moments(t, valid, x, lead, 4)
    idx = np.flatnonzero(valid)
    v = x[valid] - x[valid].mean()

    def total(z):
        return sum(sum(z[i] for i, k in enumerate(idx) if k // 4 == b) ** 2 for b in range(3))

    assert np.isclose(report["observed"], total(v))
    assert np.isclose(report["expected"], np.mean([total(z) for z in permutations(v)]))
    parts = [0.0, 0.0]
    for i, k in combinations(range(len(idx)), 2):
        if idx[i] // 4 != idx[k] // 4:
            continue
        sep = (t[idx[k]] - t[idx[i]]) // j.init.task.TICK
        parts[int(sep >= max(lead - 1, 1))] += 2 * (v[i] * v[k] + v.var() / (len(v) - 1))
    assert np.allclose(parts, [report["overlap_excess"], report["other_excess"]])


def test_m5_adjacent_is_not_overlap_and_ignored_rows_carry_no_signal():
    t = np.arange(6) * j.init.task.TICK
    mask = np.ones(6, bool)
    v = np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
    for lead in (1, 2):
        assert j.moments(t, mask, v, lead, 3)["overlap_pairs"] == 0
    assert j.moments(t, mask, v, 12, 3)["overlap_pairs"] == 6
    mask[1] = False
    with pytest.raises(ValueError, match="OVERLAP_INPUT"):
        j.moments(t, mask, v, 12, 3)


def test_real_close_kernel_uses_nominal_batch_and_all_288_leads():
    y = torch.full((3, 288), -1, dtype=torch.long)
    y[:, 0] = torch.tensor([1, 2, 0])
    y[0, 11] = 1
    y[1, -1] = 2
    opened = torch.ones_like(y, dtype=torch.bool)
    grad, cost, err = j.derivatives(torch.zeros(288, 3), y, opened)
    want = np.zeros(288)
    want[11], want[-1] = -1.0, 1.0
    assert np.allclose(grad * 288 * j.a.B, want)
    assert np.isclose(cost * 288, np.log(3) * 5) and err < 1e-14
    opened[0, 11] = False
    with pytest.raises(ValueError, match="POST_CLOSE_MASK"):
        j.derivatives(torch.zeros(288, 3), y, opened)
