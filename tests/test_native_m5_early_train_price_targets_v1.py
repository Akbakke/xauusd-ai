from types import MappingProxyType

import numpy as np
import pytest

from gx1.audit import native_m5_early_train_price_targets_v1 as work


def test_native_price_shard_preserves_exact_zero_unknown_and_strict_fold(monkeypatch):
    tick = work.price.TICK_NS
    cutoff = 14 * tick
    clock = np.array([2, 3, 4, 6, 7, 8, 14, 15], dtype=np.int64) * tick
    rows = np.arange(8, 16, dtype=np.int64)
    close = np.array([100, 100, 101, 99, 100, 103, 500, 600], dtype=np.float64)
    tape = work.price.NativeM5Targets(clock, rows, np.column_stack([close] * 4),
                                     np.r_[False, np.diff(clock) != tick], MappingProxyType({}),
                                     MappingProxyType(work.NATIVE_MANIFEST), cutoff)
    issue, source = clock[:6], rows[:6]
    monkeypatch.setattr(work, "SOURCE_START", 8)
    monkeypatch.setattr(work, "SOURCE_STOP", 14)
    monkeypatch.setattr(work, "TRAIN_CUTOFF_NS", cutoff)
    monkeypatch.setattr(work, "NEXT_ISSUE_NS", cutoff)
    monkeypatch.setattr(work, "YEAR_ROWS", {"2019": 3, "2020": 3})
    monkeypatch.setattr(work, "ISSUE_SHA256", work._sha(issue))
    monkeypatch.setattr(work, "SOURCE_SHA256", work._sha(source))
    monkeypatch.setattr(work.price, "PRICE_FACT_MAX_CHUNK_ROWS", 2)
    axis = {"rows": 6, "input_ready_rows": 6, "source_manifest": work.NATIVE_MANIFEST,
            "issue_ns_sha256": work.ISSUE_SHA256, "source_rows_sha256": work.SOURCE_SHA256,
            "target_rows_read": 0, "test_data_used": False, "years": {}}
    for year, left, right in (("2019", 0, 3), ("2020", 3, 6)):
        axis["years"][year] = {
            "rows": 3, "input_ready_rows": 3,
            "source_row_start": source[left], "source_row_stop_exclusive": source[right - 1] + 1,
            "first_issue_ns": issue[left], "last_issue_ns": issue[right - 1],
            "issue_ns_sha256": work._sha(issue[left:right]), "source_rows_sha256": work._sha(source[left:right]),
        }

    arrays, report = work.project(tape, issue, source, axis)
    assert arrays["net_change_bps"].shape == (6, 288)
    assert np.array_equal(arrays["source_rows"], source)
    assert arrays["net_price_known"][0, 0] and arrays["net_change_bps"][0, 0] == 0
    assert not arrays["net_price_known"][0, 2] and np.isnan(arrays["net_change_bps"][0, 2])
    assert arrays["net_price_known"][0, 3] and arrays["net_change_bps"][0, 3] == -100
    assert not arrays["net_price_known"][-1, 5] and np.isnan(arrays["net_change_bps"][-1, 5])
    assert report["projection_calls"] == 3 and report["by_year"]["2019"]["EXACT_ZERO"][0] == 1
    with pytest.raises(ValueError, match="EXACT_DATA002_AXES"):
        work.project(tape, issue, source + 1, axis)
