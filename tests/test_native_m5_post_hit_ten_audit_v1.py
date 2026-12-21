"""Synthetic endpoint and native coverage checks. No market data."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_ten_audit_v1 as audit


def test_one_absent_m5_in_h1_and_one_weekly_closure():
    full = np.arange(24) * audit.STEP
    timeline = np.delete(full, [3, 23])
    closed = np.r_[np.zeros(23, dtype=bool), True]
    have, known, missing = audit.slot_counts(full[[0, 12]], 60, timeline, np.r_[0, closed.cumsum()])
    assert have.tolist() == [11, 11]
    assert known.tolist() == [0, 1]
    assert missing.tolist() == [1, 0]
    with pytest.raises(ValueError, match="TEN_SLOT_RANGE"):
        audit.slot_counts(full[[14]], 60, timeline, np.r_[0, closed.cumsum()])


def test_zero_storage_is_not_an_observation():
    names = ["close_distance_below_high_range_fraction", "close_range_observed"]
    matrix = np.array([[0, 0], [0, 1], [0.5, 1]])
    out = audit.fields(matrix, names, np.arange(3))
    assert out[names[0]] == dict(finite=3, observed=2, masked=1)
    matrix[0, 0] = 1
    with pytest.raises(ValueError, match="TEN_RANGE_STORAGE"):
        audit.fields(matrix, names, np.arange(3))


def test_endpoint_causes_do_not_drop_unknowns():
    clock = np.ones((7, 12), bool)
    clock[0, 11] = False
    seen = clock.copy()
    seen[[1, 2], 0] = False
    seen[[1, 3], 11] = False
    seen[5, 4] = False
    label = np.zeros_like(clock, dtype=int)
    label[:, 11] = [-1, -1, -1, -1, 0, 1, 2]
    assert audit.causes(clock, seen, label).tolist() == list(range(7))
    assert set(audit.summary(audit.causes(clock, seen, label)).values()) == {1}
    label[1, 11] = 1
    with pytest.raises(ValueError, match="TEN_ENDPOINTS"):
        audit.causes(clock, seen, label)


def test_declared_clock_and_same_hour():
    index = audit.pd.date_range("2024-02-05", periods=12, freq="5min", tz="UTC")
    assert not audit.a.first.hit.scheduled_weekly_closure_mask(index).any()
    assert audit.init.task.HOUR == 11 and audit.decade.features.MODEL_NATIVE_SEQ_LEN > 1
    assert audit.summary(np.array([], dtype=int))["anchor_absent"] == 0
