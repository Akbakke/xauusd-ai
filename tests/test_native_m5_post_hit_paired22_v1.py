"""Regressions for prior-only PCONTRAST history and the ordered 60-minute readout."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_paired22_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_exact_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def test_purged_forecasts_are_history_only():
    t = (
        np.arange(11, dtype=np.int64) * j.init.task.TICK
        + j.init.warm.cut_ns(2022)
        - 5 * j.init.task.TICK
    )
    issue = np.array([True, True, False, True, False, True, True, True, False, True, True])
    x = np.linspace(-0.6, 0.25, 11)
    g = x**2
    prior = -0.012
    beta = np.array([-0.35, 1.75])
    tail = (t[:5], issue[:5], x[:5], g[:5])

    def run():
        return j.causal_gap(tail, t[5:], issue[5:], x[5:], g[5:], prior, beta)

    base = run()
    for i in range(5, 11):
        past = issue & (t < t[i])
        direct = g[i] - g[past].mean()
        expected = prior + beta[0] * direct + beta[1] * (x[i] - x[past].mean() - direct)
        assert base[i - 5] == pytest.approx(expected)
    x[-1] += 1.0
    assert np.array_equal(base[:-1], run()[:-1])
    x[2] += 10.0
    assert base[0] == run()[0]
    x[3] += 0.02
    assert base[0] != run()[0]


def test_ordered_targets_retain_censored_first():
    end = torch.tensor([2, 2, 2, 2, 2, 288, 3, 3])
    code = torch.tensor([1, 2, 3, 1, 2, 0, -1, 1])
    opened = torch.ones(8, 288, dtype=torch.bool)
    real = opened.clone()
    crossed = torch.zeros((8, 287), dtype=torch.int8)
    crossed[:5, 0] = code[:5].to(torch.int8)
    crossed[0, 10] = 2
    crossed[1, 10] = 1
    crossed[7, 1] = 1
    crossed[7, 11] = 2
    for i in (3, 4, 6):
        real[i, 3:] = False
        crossed[i, 2:] = -1
    side = torch.zeros((8, 288), dtype=torch.int8)
    side[:, 11] = 1
    state, first, current = j.outcomes((end, code, real, crossed, side), opened)
    assert state.tolist() == [5, 6, 3, 7, 8, 0, 4, 1]
    assert first.tolist() == [1, 2, 3, 1, 2, 0, -1, 1]
    assert (current == 1).all()
