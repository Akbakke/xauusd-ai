"""Fixed whole-batch order tests with synthetic UTC clocks and no model work."""

import copy
import hashlib
import json

import numpy as np
import pytest

from gx1.contracts import native_m5_price_fact_batch_order_v1 as order


def _issue_axis():
    counts = (68000, 69005, 70000, 72007, 75538)
    return np.concatenate([
        np.datetime64(f"{year}-01-01", "ns").astype(np.int64)
        + np.arange(count, dtype=np.int64) * 300_000_000_000
        for year, count in zip(order.TRAIN_YEARS, counts)
    ])


def test_exact_whole_batches_and_utc_rank_interleaving():
    issue_ns = _issue_axis()
    bound = order.calendar_batch_order(issue_ns)
    batches = order.require_calendar_batch_order(bound, issue_ns)
    assert order.require_calendar_batch_order(bound) == batches
    assert batches[0] == 0 and batches[-1] == order.BATCHES - 1
    assert sorted(batches) == list(range(order.BATCHES))
    assert bound["tail_rows"] == 22
    first_years = issue_ns[::order.TRAIN_BATCH_ROWS].view("datetime64[ns]").astype("datetime64[Y]").astype(int) + 1970
    assert set(first_years[batches[-11:-1]]) == set(order.TRAIN_YEARS)
    for group in bound["calendar_years"]:
        visited = [batch for batch in batches if first_years[batch] == group["year"]]
        assert visited == list(range(group["first_canonical_batch"], group["last_canonical_batch"] + 1))
        assert len(visited) == group["canonical_batches"]
        assert batches[group["first_logical_visit"]] == visited[0]
        assert batches[group["last_logical_visit"]] == visited[-1]


def test_metadata_counts_reproduce_issue_axis_partition():
    issue_ns = _issue_axis()
    bound = order.calendar_batch_order(issue_ns)
    row_years = issue_ns.view("datetime64[ns]").astype("datetime64[Y]").astype(int) + 1970
    counts = {year: int((row_years == year).sum()) for year in order.TRAIN_YEARS}
    assert order.calendar_batch_order_from_year_rows(counts, bound["issue_ns_sha256"]) == bound
    counts[2024] += 1
    with pytest.raises(ValueError, match="EXACT_YEAR_ROW_COUNTS"):
        order.calendar_batch_order_from_year_rows(counts, bound["issue_ns_sha256"])


def test_resealed_other_permutation_rejected():
    bound = copy.deepcopy(order.calendar_batch_order(_issue_axis()))
    changed = bound["canonical_batch_order"]
    changed[1], changed[2] = changed[2], changed[1]
    encode = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    bound["canonical_batch_order_sha256"] = hashlib.sha256(encode(changed)).hexdigest()
    del bound["contract_sha256"]
    bound["contract_sha256"] = hashlib.sha256(encode(bound)).hexdigest()
    with pytest.raises(ValueError, match="EXACT_CALENDAR_ORDER_IDENTITY"):
        order.require_calendar_batch_order(bound)


def test_actual_axis_must_match_bound_order():
    issue_ns = _issue_axis()
    bound = order.calendar_batch_order(issue_ns)
    changed = issue_ns.copy()
    changed[1] += 1
    with pytest.raises(ValueError, match="EXACT_CALENDAR_ORDER_IDENTITY"):
        order.require_calendar_batch_order(bound, changed)
    changed[1] = changed[0]
    with pytest.raises(ValueError, match="CHRONOLOGICAL_ISSUES"):
        order.calendar_batch_order(changed)
    with pytest.raises(ValueError, match="ISSUE_AXIS_HEADER"):
        order.calendar_batch_order(issue_ns[:-1])
