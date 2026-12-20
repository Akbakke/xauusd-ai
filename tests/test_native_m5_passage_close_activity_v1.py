"""As-of M5 activity, target masks and expansion with a full intervening month."""

import copy

import numpy as np
import pytest

from gx1.audit import native_m5_passage_close_activity_v1 as job


def test_range_threshold_uses_equality_and_known_nonzero_target_only():
    sign = np.array([1, -1, 1, -1] * 4)
    high = np.array([0, 0.49, 0.5, 1.8] * 4)
    label = np.array([1, 2, 1, 2, 2, 1, 2, 1, 0, 3, 4, 5, 1, 2, 1, 2])
    cells = job.counts(sign, -high, label)
    assert cells == [[[2, 1], [2, 1]], [[1, 2], [1, 2]]]
    for j in range(4):
        bad = high.copy()
        bad[j] = np.nan
        with pytest.raises(ValueError, match="ACTIVITY_CELLS"):
            job.counts(sign, -bad, label)
    with pytest.raises(ValueError, match="ACTIVITY_CELLS"):
        job.counts(sign * 0, -high, label)
    with pytest.raises(ValueError, match="ACTIVITY_CELLS"):
        job.counts(sign, high, label)
    with pytest.raises(ValueError, match="ACTIVITY_CELLS"):
        job.counts(sign, -high, label + 2)


def test_all_eight_outcomes_and_distinct_masks():
    s = np.array([1, 1, -1, -1, 1, 1, -1, -1])
    q = -np.array([0.2, 0.5, 0.8, 0, 0.4, 0.7, 0.5, 0])
    close = np.array([1, 2, 1, 2, 5, 1, 0, 4])
    first = np.array([3, 2, 1, 4, 2, 2, 1, 0])
    assert job.counts(s, q, close) == [[[1, 0], [1, 1]], [[0, 1], [1, 0]]]
    assert job.counts(s, q, first) == [[[0, 1], [0, 2]], [[0, 0], [2, 0]]]
    panel = {
        "n": 5,
        "up": 3,
        "forecasts": {"last": {"positive": 3, "correct": 3, "ties": 0}},
    }
    job.validate(job.counts(s, q, close), panel)
    with pytest.raises(ValueError, match="ACTIVITY_MARGINALS"):
        job.validate(job.counts(s, q, first), panel)
    with pytest.raises(ValueError, match="ACTIVITY_GRID"):
        job.validate(np.zeros((2, 2, 2)), panel)


def test_mature_reference_never_peeks_ahead_and_preserves_unsupported():
    x = [[[3, 1], [1, 2]], [[6, 2], [2, 6]]]
    ledger = {m: {k: copy.deepcopy(x) for k in job.TARGETS} for m in job.MONTHS}
    result = job.calendar(ledger)
    assert list(result) == list(job.MONTHS[2:])
    ref = result["2024-03"]["terminal"]
    assert ref == dict(last=[4 / 7, 1 / 2], activity=[[3 / 4, 1 / 3], [3 / 4, 1 / 4]])
    ledger["2024-02"]["terminal"][0][0][0] += 18
    ledger["2024-11"]["original"][0][1][0] += 400
    changed = job.calendar(ledger)
    assert changed["2024-03"] == result["2024-03"]
    assert changed["2024-04"]["terminal"]["activity"][0][0] == 24 / 26
    assert changed["2024-12"]["original"] == result["2024-12"]["original"]
    ledger["2024-01"]["terminal"][0][1][0] = 0
    assert job.calendar(ledger)["2024-03"]["terminal"] is None
    assert job.calendar(ledger)["2024-04"]["terminal"] is not None
    with pytest.raises(ValueError, match="ACTIVITY_MONTHS"):
        job.calendar({})
    with pytest.raises(ValueError, match="ACTIVITY_HISTORY"):
        job.references([-np.array(x)])
