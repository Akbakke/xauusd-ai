"""Synthetic M5 anchor changes, first touches and paired bridge contrasts."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_fresh_bridge_metrics_v1 as metrics
from gx1.audit import native_m5_post_hit_fresh_bridge_v1 as job
from tests.test_native_m5_rolling_hour_v1 import B, labels, path


def bridge(t, x, old, cutoff=None):
    rows = np.arange(len(old))
    return job.bridge(
        t,
        x,
        rows,
        np.full(len(t), 2.0),
        np.array(old, np.int8),
        labels(t, x, rows),
        cutoff=int(t[-1] + B) if cutoff is None else cutoff,
    )


def test_round_trip_and_m5_reassessment():
    t, x = path(300)
    x[1:13, 3] = [101, 102, 103, 104, 105, 106, 105, 104, 103, 102, 101, 100]
    x[1:, 0] = x[:-1, 3]
    x[:, 1] = np.maximum(x[:, 0], x[:, 3])
    x[:, 2] = np.minimum(x[:, 0], x[:, 3])
    values, r = bridge(t, x, [2] * 7)
    assert values["a"].tolist() == [2] * 7
    assert values["b"].tolist() == [0] + [2] * 6
    assert values["c"].tolist() == [1] * 5 + [2] * 2
    assert r["net"]["zero"]["both_legs"] == 1 and not r["local_flat"]
    assert r["after"]["up"] == dict(full=4, opposite=4, n=4, up=2, down=2)
    with pytest.raises(ValueError, match="BRIDGE_ORIGINAL"):
        bridge(t, x, [1] * 7)
    with pytest.raises(ValueError, match="BRIDGE_MATURITY"):
        bridge(t, x, [2] * 7, int(t[6] + 288 * B))


def test_old_equal_and_small_new_up_are_distinct_from_ambiguous_first():
    t, x = path(300)
    x[[1, 12]] = [100, 100.5, 100, 100.5]
    v, r = bridge(t, x, [0])
    assert (v["a"][0], v["b"][0], v["c"][0]) == (0, 1, 0)
    assert r["local_flat"] == r["a"]["equal"] == r["c"]["neither"] == 1
    x[1, 1:3] = [102.0, 98.0]
    v, r = bridge(t, x, [0])
    assert v["c"][0] == -1 and r["c"]["same_bar"] == 1
    assert r["c"]["unknown"] == r["local_flat"] == 0


@pytest.mark.parametrize("missing,a,b", [(1, -1, 1), (6, 2, 1), (12, -1, -1)])
def test_no_replacement_of_missing_m5_close(missing, a, b):
    t, x = path(300)
    x[1] = [100, 102, 100, 102]
    x[12] = [100, 101, 100, 101]
    x[13] = [100, 100, 97, 97]
    v, r = bridge(np.delete(t, missing), np.delete(x, missing, axis=0), [a])
    assert (v["a"][0], v["b"][0], v["c"][0]) == (a, b, -1)
    assert r["incomplete"] == r["c"]["unknown"] == 1
    assert r["partial_occurrence"]["up"] == int(missing != 1)
    assert r["local_flat"] == r["local_active"] == 0


def test_only_common_directions_contribute_to_the_signed_contrast():
    sides = dict(
        a=np.array([2, 2, 1, 1, 2, 0, 1, 2]),
        b=np.array([2, 2, 1, 1, 0, 1, 1, 2]),
        c=np.array([1, 2, 1, 2, 1, 1, 0, -1]),
    )
    gap = np.arange(8, dtype=float)
    slots, weights = np.zeros(8, int), np.ones((3, 1))
    previous = dict(
        n=5,
        up=3,
        down=2,
        original_up=2,
        original=dict(auc=2 / 3, pairs=6),
        alignment=dict(auc=0.5, pairs=6),
    )
    metrics.replay(gap, sides, previous)
    with pytest.raises(ValueError, match="BRIDGE_REPLAY"):
        metrics.replay(gap, sides, dict(previous, original_up=3))
    row, totals = metrics.month(gap, sides, slots, weights)
    assert (row["ac_n"], row["b_equal"], row["n"]) == (5, 1, 4)
    assert (row["ab_flips"], row["bc_flips"]) == (0, 2)
    a, b, c = (np.divide(*totals[key]) for key in "abc")
    assert (a[0], b[0], c[0]) == (1.0, 1.0, 0.25)
    assert metrics.contrasts(a, b, c)["contrast"]["point"] == 0.75
    assert metrics.contrasts(a, c, c)["contrast"]["point"] == -0.75
    sides["b"][4] = -1
    with pytest.raises(ValueError, match="BRIDGE_MISSING_B"):
        metrics.month(gap, sides, slots, weights)


def test_2024_requires_resolved_consistent_contrast():
    a, c = np.full(3, 0.6), np.full(3, 0.5)
    for b, driver in ((a, "event"), (c, "anchor")):
        page = dict(supported=True, **metrics.contrasts(a, b, c))
        pages = dict.fromkeys(metrics.pool.WINDOWS, page)
        good = metrics.verdict(pages)
        assert good["status"] == "DIAGNOSTIC_ONLY" and good["driver"] == driver
        for defect, status in (
            (dict(supported=False), "UNRESOLVED"),
            (dict(contrast=dict(page["contrast"], lo=None)), "UNRESOLVED"),
            (dict(contrast=dict(page["contrast"], lo=-0.1, hi=0.1)), "FAIL"),
        ):
            out = metrics.verdict({**pages, "2024": dict(page, **defect)})
            assert out["status"] == status and out["driver"] is None
