"""Frozen-row alignment, with an independent tiny pair-count oracle."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_fresh_alignment_metrics_v1 as metrics
from gx1.audit import native_m5_post_hit_fresh_alignment_v1 as job
from tests.test_native_m5_post_hit_ten_score_v1 import panel_data


def test_join_rejects_shifted_rows_timestamps_nonfinite_and_immature_rows():
    paired = panel_data()
    rows = np.arange(len(paired["side"]), dtype=np.int64)
    issue = (
        np.datetime64("2023-01-03T10:00", "ns").astype(np.int64)
        + rows * 300_000_000_000
    )
    paired.update(rows=rows, issue=issue, context=np.zeros((len(rows), 5)))
    fresh = {k: rows.astype(float) for k in job.prev.KEYS}
    fresh.update(rows=rows, issue=issue)
    axis = job.hour.moves.decade.year_axis("2023", rows, issue)
    joined = job.join(paired, fresh, axis, 2023)
    for k in ("recent", "control_fresh", "shared_fresh"):
        np.testing.assert_array_equal(joined[k], {**paired, **fresh}[k])
    for defect in (
        dict(rows=rows + 1),
        dict(issue=issue + 300_000_000_000),
        dict(shared_fresh=np.full(len(rows), np.nan)),
    ):
        with pytest.raises(ValueError):
            job.join(paired, dict(fresh, **defect), axis, 2023)
    late = issue.copy()
    late[-1] = np.datetime64("2023-12-31", "ns").astype(np.int64)
    axis = job.hour.moves.decade.year_axis("2023", rows, late)
    with pytest.raises(ValueError):
        job.join(dict(paired, issue=late), dict(fresh, issue=late), axis, 2023)


def test_within_month_pairs_match_explicit_week_repetitions():
    side = np.array([1, 2, 1, 2, 0, -1, 2, 1, 1, 2, 1, 2])
    first = np.array([0, 1, 1, 0, 1, 0, -1, 1, 1, 0, 0, 1])
    slots = np.array([0, 0, 1, 1, 1, 1, 1, 1, 3, 3, 4, 4])
    weights = np.array(
        [[1, 1, 1, 1, 1], [2, 1, 0, 2, 0], [0, 3, 1, 0, 1], [1, 0, 3, 0, 1]], float
    )
    gap = np.array([4, 4, 2, 0, 99, -99, 0, 100, 100, 101, 100, 102], float)
    shared = np.arange(len(side), dtype=float)
    data = dict(side=side, recent=gap, control_fresh=-gap, shared_fresh=shared)
    totals = {name: np.zeros((2, len(weights))) for name in metrics.PANELS}
    # Old equal, old missing and missing first exclude rows 4, 5 and 6 respectively.
    for sl, ids in ((slice(0, 7), np.arange(4)), (slice(7, None), np.arange(7, 12))):
        got = metrics.month(
            {k: v[sl] for k, v in data.items()}, first[sl], slots[sl], weights
        )
        for name, x, truth in (
            ("alignment", gap, first),
            ("original", gap, side),
            ("control", -gap, first),
            ("shared", shared, first),
        ):
            wins, pairs = got[name]
            totals[name] += got[name]
            for r, w in enumerate(weights):
                rows = np.repeat(ids, w[slots[ids]].astype(int))
                pos = truth[rows] == 1
                delta = x[rows[pos], None] - x[rows[~pos]]
                assert pairs[r] == delta.size
                assert wins[r] == (delta > 0).sum() + 0.5 * (delta == 0).sum()

    keep = np.r_[0:4, 7:12]
    report = metrics.report(totals, first[keep] == 1, side[keep] == 1, slots[keep])
    # First month has 2.5 wins in four pairs, second has three in six.
    assert report["alignment"]["pairs"] == 10
    assert report["alignment"]["auc"] == 0.55


def test_original_month_replay_precedes_intersection():
    name = "2023-01"
    d = panel_data()
    d.update(control_fresh=d["history"], shared_fresh=d["recent"])
    slots = np.arange(8)
    side = np.array([1, 0, 1, 0, -1, -1, 0, 1])
    z = metrics.fresh.panel(
        np.array([1, 2, 3, 4, 5, -1, 2, 1]),
        np.column_stack((d["control_fresh"], d["shared_fresh"])),
        0.5,
        np.zeros(8, int),
        slots,
    )
    old = metrics.pool.scored.panel(d, slice(None))
    previous = dict(months={name: old}, fresh=dict(months={name: z}))
    metrics.replay(d, side, slots, name, previous)
    # Both rows are outside the intersection but required by one original report.
    for key, row in (("control_fresh", 0), ("recent", 4)):
        changed = dict(d)
        changed[key] = d[key].copy()
        changed[key][row] += 1
        with pytest.raises(ValueError, match="ALIGNMENT_REPLAY"):
            metrics.replay(changed, side, slots, name, previous)


def test_alignment_requires_support_consistent_sign_and_frozen_bounds():
    up = np.tile([True, False], 100)
    week = np.arange(len(up)) // 25
    assert metrics.support(up, week)["supported"]
    assert not metrics.support(up[1:], week[1:])["supported"]
    assert not metrics.support(up, week % 7)["supported"]

    def page(lower, auc=0.54):
        return dict(supported=True, alignment=dict(auc=auc, lower95=lower))

    pages = {y: page(0.51) for y in ("2022", "2023", "2024", "pooled")}
    pages["2022"] = page(0.49)
    assert metrics.verdict(pages)["status"] == "ALIGNMENT_ONLY"
    for key in ("2023", "2024", "pooled"):
        assert metrics.verdict({**pages, key: page(0.5)})["status"] == "FAIL"
    assert metrics.verdict({**pages, "2022": page(0.49, 0.50)})["status"] == "FAIL"
    for bad in (page(None), dict(page(0.51), supported=False)):
        assert metrics.verdict({**pages, "2024": bad})["status"] == "UNRESOLVED"
