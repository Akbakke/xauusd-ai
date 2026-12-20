"""Ordered prefix and eligibility integration tests. Synthetic data only."""

import math
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_ordered_check_v1 as oc


def paths():
    obs = np.ones((9, 288), bool)
    opened = obs.copy()
    high = np.full(obs.shape, 100.0)
    low = high.copy()
    hi = [1, 3, 5, 7]
    lo = [2, 3, 6, 8]
    high[hi, 1] = 101
    low[lo, 1] = 99
    low[5, 11] = 99
    high[6, 10] = 101
    low[7, 12] = 99
    high[8, 13] = 101
    obs[4, 0] = False
    obs[7, 2] = False
    obs[8, 11] = False
    obs[6, 4] = opened[6, 4] = False
    ref = np.full(9, 100.0)
    ref[4] = np.nan
    end = np.array([288, 2, 2, 2, 0, 2, 2, 2, 2])
    code = np.array([0, 1, 2, 3, -1, 1, 2, 1, 2])
    return obs, opened, high, low, ref, np.ones(9), end, code


def test_all_hour_states_and_loss():
    args, use, event, st = oc.facts(*paths())
    assert st.tolist() == list(range(9))
    assert use[5, :, 0].sum() == 10 and event[5, 9, 0] and event[6, 8, 1]
    assert not event[7:].any() and event.sum() == 2 and not use[3:5].any()
    z = torch.zeros(286, 2)
    totals = oc.score(z, torch.zeros_like(z, dtype=torch.bool), args, use, event)
    n = use.sum((0, 1)).numpy()
    np.testing.assert_allclose(
        totals, n[:, None] * np.array([math.log(2), 0.25, 0.5]), atol=1e-12
    )
    with pytest.raises(ValueError, match="EXTRAPOLATION"):
        oc.score(z, torch.ones_like(z, dtype=torch.bool), args, use, event)


def test_ordered_at_65_is_only_first_at_60():
    x = paths()
    x[3][1, 12] = 99
    _, _, event, st = oc.facts(*x)
    assert st[1] == 1 and event[1, 10, 0]


def test_no_hindsight_filter_on_calls_or_availability():
    state = np.arange(9)
    idx = dict(
        source_rows=state,
        control=np.array(oc.opposite.PROJECT),
        sequence=np.ones(9),
        compact=np.array([1, 1, -1, -1, 1, 1, -1, -1, -1.0]),
        last=np.ones(9),
    )
    idx["last"][4] = 0
    row = oc.choices(
        idx, np.ones(9, bool), state, np.array([3, 1, 2, 1, 0, 1, 1, 4, 5])
    )
    assert row["retained"] == 9 and row["comparable"] == 8 and row["one_sided"] == 2
    assert row["scores"]["compact"]["solo"]["auc"] == 1.0
    assert row["scores"]["sequence"]["solo"]["balanced"] == 0.5
    assert sum(t[2] for t in row["scores"]["sequence"]["calls"]) == 8
    assert row["pairs"] == [[[0, 1], [0, 1]], [[0, 1], [1, 0]]]
