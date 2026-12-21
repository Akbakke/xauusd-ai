"""Synthetic calendar checks on exact M5 starts only."""

import numpy as np
import pandas as pd
from gx1.audit import native_m5_post_hit_ten_clock_v1 as j


def test_utc_and_new_york_dst_and_closed_weekend():
    for date in ("2024-01-08", "2024-07-08"):
        grid = pd.date_range(date + " 16:55", periods=14, freq="5min", tz=j.session.NY).asi8
        weekly, core, _, _ = j.session.calendar(grid)
        assert not weekly.any()
        assert np.array_equal(np.flatnonzero(core), np.arange(1, 13))


def test_partition_both_endpoint_and_mixed_absence():
    start = np.arange(0, 72, 12)
    weekly = np.zeros(72, bool)
    core = weekly.copy()
    present = ~weekly
    weekly[0] = True
    core[[12, 24, 35, 47, 60]] = True
    present[[0, 12, 24, 35, 36, 47, 59]] = False
    z = j.classify(present, weekly, core, start)
    assert z == dict(rows=6, weekly=1, both_absent=2, anchor_absent=1, close_absent=1,
                     pause_only=2, mixed=1, outside=1, observed_endpoint_in_pause=1)


def test_new_york_pause_does_not_explain_other_missing_slots():
    grid = pd.date_range("2024-05-06 22:00", periods=288*3, freq="5min", tz="UTC").asi8
    weekly, core, _, _ = j.session.calendar(grid)
    assert not weekly.any()
    have = ~core
    have[325] = False
    z = j.partitions(grid, grid[have], np.r_[0, weekly.cumsum()],
                     np.r_[0, core.cumsum()], grid[have & (grid >= grid[288])])
    assert z["D1"]["partial_only_pause"] == z["D1"]["partial_other"] == 1
    assert z["D1"]["missing_slots"] == 25
