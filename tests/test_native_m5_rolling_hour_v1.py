import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_rolling_hour_v1 as a

task = a.task
B = task.BAR


def path(n=13, start="2024-01-03T00:00"):
    return int(np.datetime64(start, "ns").astype(np.int64)) + np.arange(n) * B, np.full(
        (n, 4), 100.0
    )


def labels(t, x, rows=(0,)):
    return task.targets(
        t, x, np.array(rows), np.full(len(rows), 2.0), cutoff=int(t[rows[-1]] + 13 * B)
    )


def test_current_first_m5_and_opposite_at_end_have_honest_adverse_bounds():
    t, x = path(14)
    x[1] = [99.0, 102.0, 98.5, 101.0]
    x[12] = [100.0, 100.0, 98.0, 99.0]
    z = labels(t, x, (0, 1))
    assert z["first"].tolist() == [[1, 12], [0, 11]] and z["state"].tolist() == [3, 2]
    assert z["adverse"][0].tolist() == [[0.5, 0.75], [1.0, 1.0]]
    x[1, 2] = 98.0
    assert labels(t, x)["state"][0] == 5
    x[1, 1] = 101.0
    x[2, 1] = 102.0
    assert labels(t, x)["state"][0] == 4


def test_gap_censors_order_not_earlier_touch_or_later_occurrence():
    t, x = path()
    x[1, 1] = 102.0
    x[3, 2] = 98.0
    z = labels(np.delete(t, 2), np.delete(x, 2, axis=0))
    assert z["first"].tolist() == [[1, -1]] and z["observed"].tolist() == [[1, 3]]
    assert z["state"][0] == -1 and np.isnan(z["adverse"][0, 1]).all()
    assert labels(t[:-1], x[:-1])["state"][0] == 3
    assert labels(t[:1], x[:1])["first"].tolist() == [[-1, -1]]


def test_closure_is_not_missing_and_cutoff_is_strict():
    t, x = path(3, "2024-01-05T21:55")
    z = labels(t[:2], x[:2], (0, 1))
    assert z["opened"].sum(1).tolist() == [1, 0]
    assert z["first"].tolist() == [[0, 0], [-1, -1]]
    with pytest.raises(ValueError, match="CLOSED_BAR"):
        labels(t, x)
    with pytest.raises(ValueError, match="MATURITY"):
        task.targets(t, x, np.array([0]), np.array([2.0]), cutoff=int(t[0] + 12 * B))


def test_native_oracle_matches_all_prefixes_and_catches_mark_or_clock_change():
    t, x = path(480)
    rng = np.random.default_rng(76)
    x[:, 3] += rng.normal(size=len(x))
    x[:, 1] = x.max(1) + rng.uniform(0, 6, len(t))
    x[:, 2] = x.min(1) - rng.uniform(0, 6, len(t))
    rows = np.arange(23, 450)
    t[212:] += 2 * B
    cut = int(t[-1] + B)
    tape = a.source.native.build_native_m5_targets(
        t - B, x, source_ref=dict(path="/synthetic", sha256="a" * 64), cutoff_ns=cut
    )
    import pandas as pd

    atr = a.source.native.wilder_atr(
        *(pd.Series(x[:, k]) for k in (1, 2, 3)), 14
    ).to_numpy()[rows]
    z = task.targets(t, x, rows, atr, cutoff=cut)
    a.compare(tape, rows, atr, z, cut)
    assert z["seen"].all(1).sum() == len(rows) - 12
    assert (z["first"] > 0).any()
    z["adverse"][z["first"] > 0] += 1
    with pytest.raises(ValueError, match="HIT_PARITY"):
        a.compare(tape, rows, atr, z, cut)
    z = dict(z, opened=z["opened"].copy())
    z["opened"][0, 0] = False
    with pytest.raises(ValueError, match="CLOCK_PARITY"):
        a.compare(tape, rows, atr, z, cut)
