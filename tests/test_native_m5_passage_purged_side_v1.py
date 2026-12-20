"""Target separation must operate on original ordinal positions before outcome filtering."""

import numpy as np
import pytest

from gx1.audit import native_m5_passage_purged_side_v1 as p


def test_inclusive_boundary_across_new_year_and_weekend():
    # One visit before and another after a weekend. The filter counts original issues.
    source = np.arange(2000, dtype=np.int64)
    hits = np.array([400, 401, 1100, 1800])
    source = np.setdiff1d(source, hits)
    issue = (
        int(np.datetime64("2022-12-29", "ns").astype(np.int64)) + source * p.a.base.BAR
    )
    issue[source > 420] += 576 * p.a.base.BAR
    take, lower = p.separated(source, issue, hits)
    assert np.array_equal(take, (np.abs(source[:, None] - hits).min(1) > 288))
    assert lower == 288 * p.a.base.BAR
    assert 401 + 288 not in source[take] and 401 + 289 in source[take]
    assert 1100 - 288 not in source[take] and 1100 - 289 in source[take]


def test_sparse_source_cannot_claim_minimum_elapsed_time():
    source = np.r_[np.arange(0, 300), np.arange(600, 900)].astype(np.int64)
    tick = np.arange(600, dtype=np.int64) * p.a.base.BAR
    with pytest.raises(ValueError, match="PURGE_WINDOW"):
        p.separated(source, tick, np.array([301]))
    with pytest.raises(ValueError, match="PURGE_CLOCK"):
        p.separated(source, tick, np.array([100]))
    with pytest.raises(ValueError, match="PURGE_CLOCK"):
        p.separated(source, tick + 1, np.array([301]))


def test_complete_block_separation_before_support():
    source = np.arange(1200)
    hits = source[350:606]
    left = np.setdiff1d(source, hits)
    take, _ = p.separated(left, left * p.a.base.BAR, hits)
    assert np.array_equal(left[take], np.r_[np.arange(62), np.arange(894, 1200)])
    assert not take[(left >= 62) & (left < 894)].any()


def test_daily_pairs_do_not_count_across_days_or_months():
    start = (
        np.arange("2021-02", "2025-01", dtype="datetime64[M]")
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    issue = np.concatenate(
        [v + np.arange(576, dtype=np.int64) * p.a.base.BAR for v in start]
    )
    i = np.arange(len(issue))
    axis = dict(issue=issue)
    axis["control"] = np.where((i // 12) % 4 < 2, 1, 2)
    axis["last"] = np.where((i // 48) % 2, 1, -1)
    axis["sequence"] = np.where(axis["control"] == 1, 2.0, 1.0)
    axis["compact"] = -axis["sequence"]
    original = p.monthly_grid(axis, np.ones(len(i), bool))
    parent = dict(
        months={k: dict(all=v["grid"][0]) for k, v in original["months"].items()}
    )
    half = p.monthly_grid(axis, i % 288 < 192)
    result = p.summary(half, parent)
    assert result["daily_pairs"][0] == 47 * 2 * (192 // 2) ** 2
    assert result["pairs"][0] == 2 * result["daily_pairs"][0]
    assert result["days"] == 94 and result["daily_unpaired_rows"] == 0
    assert result["sequence"]["passes"] and not result["compact"]["passes"]
