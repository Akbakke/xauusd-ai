"""Chronological separation and frozen-label checks, using invented clocks only."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_labels_v1 as labels


def test_fixed_schedule():
    p = labels.protocol()
    assert p["years"] == list(range(2015, 2025)) and p["cuts"] == [
        2022,
        2023,
        2024,
        2025,
    ]
    assert p["batch"] == 256 and p["horizons"] == list(range(5, 1441, 5))
    assert len({labels.filename(y) for y in labels.YEARS}) == 10
    assert labels.task.HOUR == 11


def test_maturity_at_cut_is_excluded():
    end = labels.decade.END
    day = labels.decade.DAY
    t = labels.task.TICK
    clock = np.array([end - day - t, end - day, end - t, end], dtype=np.int64)
    axis = labels.range_rows(clock, np.arange(11, 15, dtype=np.int64), 2024, 2025)
    assert axis["rows"] == 1 and axis["excluded_tail"] == 2
    assert axis["last_source_row"] == 11 and axis["last_target_maturity_ns"] == end - t


def test_all_folds_purge_both_axes(monkeypatch):
    day = labels.decade.DAY
    t = labels.task.TICK
    clocks = []
    for y in labels.YEARS:
        cut = labels.source.ns(f"{y + 1}-01-01T00:00:00+00:00")
        clocks.extend((cut - day - 2 * t, cut - day - t, cut - day, cut - t))
    monkeypatch.setattr(labels.decade, "EARLY", 24)
    rows = np.arange(len(clocks), dtype=np.int64)
    result = labels.chronological(np.array(clocks, dtype=np.int64), rows)
    for year, r in result.items():
        assert r["history"]["rows"] - r["recent"]["rows"] == 24
        assert r["recent"]["excluded_tail"] == 2
        if year == "2025":
            assert r["validation"] is None
        else:
            assert (
                r["validation"]["rows"] == 2 and r["validation"]["excluded_tail"] == 2
            )
            assert (
                r["history"]["last_target_maturity_ns"]
                < r["validation"]["first_issue_ns"]
            )


@pytest.mark.parametrize("bad", ["rows", "time", "type", "cut", "empty", "before"])
def test_bad_prefix(bad):
    clock = np.array(
        [labels.decade.START, labels.decade.END - 2 * labels.decade.DAY], dtype=np.int64
    )
    rows = np.array([1, 2], dtype=np.int64)
    if bad == "time":
        clock[0] = clock[1]
    if bad == "rows":
        rows[1] += 1
    if bad == "type":
        clock = clock.astype(np.float64)
    if bad == "empty":
        clock[:] = [labels.decade.END - labels.decade.DAY, labels.decade.END - 1]
    with pytest.raises(ValueError, match="LABEL_"):
        labels.range_rows(
            clock,
            rows,
            2014 if bad == "before" else 2015,
            2026 if bad == "cut" else 2025,
        )


@pytest.mark.parametrize(
    "key", ["rows", "label_sha256", "counts", "exposures", "events"]
)
def test_reject_changed_reference(key):
    original = dict(
        rows=2, label_sha256="stable", counts=[1, 2], exposures=[4, 3], events=[1, 2]
    )
    labels.confirm(original, original.copy())
    with pytest.raises(ValueError, match="LABEL_PARITY_" + key):
        labels.confirm(original, {**original, key: None})
