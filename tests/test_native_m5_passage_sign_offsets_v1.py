"""Independent counts, tied forecasts, support masks, offsets and immutable readback."""

from itertools import product

import numpy as np
import pytest

from gx1.audit import native_m5_passage_sign_offsets_v1 as s


def test_sign_counts_and_exact_ties_match_direct_comparison():
    up = np.array([1, 1, 1, 0, 0, 0, 0], dtype=bool)
    last = np.array([-1, -1, 1, -1, 1, 1, -1])
    a = np.array([1, 3, 2, 1, 2, 3, 1], float)
    scores = {"sequence": a, "compact": -a}
    z = s.rows_checked([s.groups(scores, up, last)])[0]
    all_pairs = list(product(np.where(up)[0], np.where(~up)[0]))
    for k, f in enumerate(
        (
            lambda i, j: True,
            lambda i, j: last[i] == last[j] == 1,
            lambda i, j: last[i] == last[j] == -1,
            lambda i, j: last[i] == last[j],
            lambda i, j: last[i] != last[j],
        )
    ):
        pairs = [(i, j) for i, j in all_pairs if f(i, j)]
        expected = [
            sum(1 + int(np.sign(scores[arm][i] - scores[arm][j])) for i, j in pairs)
            for arm in s.ARMS
        ]
        assert z[k].tolist() == [len(pairs), *expected]


def test_missing_sign_and_invalid_cross_counts_fail():
    up = np.array([True, False])
    last = np.array([1, 0])
    scores = {k: np.array([2.0, 1.0]) for k in s.ARMS}
    with pytest.raises(ValueError, match="OFFSET_GROUP"):
        s.groups(scores, up, last)
    last[1] = 1
    rows = s.groups(scores, up, last)
    assert rows[2] == [0] * 5
    rows[0][3] = 0
    with pytest.raises(ValueError, match="OFFSET_CROSS"):
        s.rows_checked([rows])
    rows[0][2] = 0
    with pytest.raises(ValueError, match="OFFSET_MARGINS"):
        s.rows_checked([rows])


def test_five_minute_clock_handles_weekend_and_rejects_duplicates():
    shift = np.arange(24, dtype=np.int64)
    shift[12:] += 2 * 288
    times = shift * s.a.base.BAR
    assert s.split(times).tolist() == list(range(12)) * 2
    for bad in (times[:11], times + 1, times[::-1], np.repeat(times, 2)):
        with pytest.raises(ValueError, match="OFFSET_"):
            s.split(bad)


def test_sign_stratification_exposes_false_pooled_ranking():
    # Only the last sign carries information. All within-sign rankings tie.
    up = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
    last = np.array([1, 1, 1, -1, -1, -1])
    scores = {"compact": -last.astype(float), "sequence": last.astype(float)}
    z = s.rows_checked([s.groups(scores, up, last)])[0]
    grid = np.tile(z, (47, 13, 1, 1))
    result = s.summarize(grid, grid[0, 1:])
    assert result["sequence"]["auc"][0] > 0.5
    assert result["sequence"]["auc"][3] == 0.5
    assert result["sequence"]["offsets_above_half"] == [12, 0]
    assert not result["sequence"]["stable"]


def test_single_bad_hour_cannot_be_selected_away():
    up = np.array([1, 1, 0, 0], dtype=bool)
    last = np.array([-1, 1, -1, 1])
    z = s.rows_checked(
        [s.groups({k: np.where(up, 1.0, -1.0) for k in s.ARMS}, up, last)]
    )[0]
    grid = np.tile(z, (47, 13, 1, 1))
    assert s.summarize(grid, grid[0, 1:])["sequence"]["stable"]
    grid[:, 7, :, 2] = 0
    x = s.summarize(grid, grid[0, 1:])["sequence"]
    assert x["offsets_above_half"] == [11, 11] and not x["stable"]


def test_local_score_publication_and_bit_identity(tmp_path):
    arrays = {k: np.arange(3, dtype=np.int64) for k in s.FIELDS}
    arrays["compact"] = np.array([np.nan, 1.0, -1.0])
    arrays["sequence"] = np.array([np.nan, 1.0, 2.0])
    plan = dict(output_names=[s.SCORES], output_root=str(tmp_path))
    artifact = s.a.save(plan, s.SCORES, arrays)
    loaded = s.a.load_named(artifact["arrays"], {}, s.FIELDS)
    s.check_arrays(arrays, artifact, loaded)
    loaded["compact"].view(np.uint64)[0] ^= np.uint64(1)
    with pytest.raises(ValueError, match="OFFSET_READBACK"):
        s.check_arrays(arrays, artifact, loaded)
    with pytest.raises(ValueError, match="OFFSET_FIELDS"):
        s.check_arrays(arrays, artifact, {})


def test_complete_calendar_preserves_month_offset_and_sign_counts():
    starts = (
        np.arange("2021-02", "2025-01", dtype="datetime64[M]")
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    size, tail = divmod(239936, len(starts))
    issue = np.concatenate(
        [
            stamp + s.a.base.BAR * np.arange(size + (i < tail))
            for i, stamp in enumerate(starts)
        ]
    )
    i = np.arange(len(issue)) // 12
    last = np.where(i % 4 < 2, 1, -1)
    up = i % 2 == 0
    scores = np.where(up, 2.0, 1.0)
    axis = dict(
        issue=issue,
        control=np.where(up, 1, 2),
        last=last,
        compact=-scores,
        sequence=scores,
    )
    reference = s.m.b.calendar(issue, -scores, up, last, support=s.MONTHS)
    table = s.ledger(axis, np.ones(len(issue), dtype=bool), reference)
    parent = {}
    for month, v in table["months"].items():
        _, _, n, wins, _ = v["all"][0]
        parent[month] = dict(
            last=dict(positive=v["all"][1][0]),
            compact=dict(wins2=wins),
            sequence=dict(wins2=2 * n),
        )
    grid, pooled = s.checked_grid(table, parent, reference)
    summary = s.summarize(grid, pooled)
    assert summary["sequence"]["stable"] and not summary["compact"]["stable"]
    assert summary["sequence"]["offsets"] == [[1.0, 1.0]] * 12
    assert summary["pairs"][3] + summary["pairs"][4] == summary["pairs"][0]
    table["months"]["2023-06"]["5"][1][0] += 1
    with pytest.raises(ValueError, match="OFFSET_MARGINS"):
        s.checked_grid(table, parent, reference)
