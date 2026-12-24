"""Conditional first direction at 0.75 H1 ATR on synthetic M5 paths."""

import math

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_h1_t75_first_v1 as m
from tests.test_native_m5_rolling_hour_v1 import B, path


@pytest.fixture
def paths():
    t, prices = path(65)
    rows = np.arange(0, len(t), 13)
    atr = np.full(len(t), 2.0)
    prices[1, 1], prices[12, 2] = 101.5, 98.0
    prices[14, 2], prices[25, 1] = 98.5, 102.0
    prices[29, 1:3] = [101.5, 98.5]
    prices[40, 1:3] = [101.49, 98.51]
    prices[53, 1] = 102.0
    t[54:] += B  # A later gap invalidates even the observed first touch.
    cutoff = int(t[rows[-1]] + 289 * B)
    z = m.base.old.task.targets(t, prices, rows, atr[rows], cutoff=cutoff)
    return t, prices, rows, atr, cutoff, z


def test_order_reverses_between_distances_without_changing_the_original(paths):
    side, audit = m.first75(*paths)
    z, touch = m.base.t75(*paths, return_targets=True)
    assert side.dtype == np.int8 and side.tolist() == [1, 0, -1, -1, -1]
    assert m.base.old.sides(paths[-1]).tolist() == [0, 1, -1, -1, -1]
    assert z["first"][:4].tolist() == [[1, 12], [12, 1], [3, 3], [0, 0]]
    assert audit["target_sha256"] == touch["target_sha256"]
    assert audit["unique_first"] == 2


def test_first75_preserves_nominal_loss_and_only_two_gradients(paths):
    side, _ = m.first75(*paths)
    logits = torch.tensor([math.log(3), 0, math.nan, math.inf, -math.inf], dtype=torch.float64, requires_grad=True)
    loss = m.base.old.first_nll(logits, torch.from_numpy(side).long(), nominal_batch_rows=256)
    assert loss.item() == pytest.approx(math.log(8 / 3) / 256)
    (grad,) = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(grad, logits.new_tensor([-0.25, 0.5, 0, 0, 0]) / 256)


def test_first75_rejects_changed_coverage(paths):
    paths[-1]["seen"][0, 1] = False
    with pytest.raises(ValueError, match="TOUCH75_COVERAGE"):
        m.first75(*paths)


def test_prefix_batch_coverage_honors_annual_tail_and_cut():
    def entry(year, first, n):
        return dict(year=year, first=first, stop=first+n, rows=n, batches=(n+255)//256, tail=n%256)

    parts = [np.array([-1, 0, 0]), np.array([-1]*256 + [0, 1])]
    first = entry(2021, 100, 3)
    folds = dict(short=dict(schedule=[entry(2021, 100, 2)]),
                 full=dict(schedule=[first, entry(2022, 103, 258)]))
    assert m.base.batch_support(parts, folds) == dict(
        short=dict(empty=[], one_sided=1, up=0, down=1),
        full=dict(empty=[1], one_sided=1, up=1, down=3),
    )
