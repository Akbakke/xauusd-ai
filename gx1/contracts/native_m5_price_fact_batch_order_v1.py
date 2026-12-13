"""Bind the price-fact TRAIN visit order to issue times and intact native batches."""

import hashlib
import json
import re
from fractions import Fraction
from itertools import accumulate

from gx1.contracts.native_m5_first_hit_opportunity_execution_v1 import (
    TRAIN_BATCH_ROWS,
    TRAIN_ROWS,
    recipe_geometry,
)

SCHEMA = "gx1_native_m5_price_fact_calendar_interleave_v1"
ALGORITHM = "merge_chronological_utc_year_batches_by_midpoint_rank"
ORDER_SCOPE = "one_complete_calendar_interleaved_full_TRAIN_pass"
ORDER_CURSOR_SEMANTICS = "complete_declared_calendar_interleaved_TRAIN_visit_prefix"
TRAIN_YEARS = tuple(range(2021, 2026))
BATCHES, TAIL_ROWS = recipe_geometry()


def _require(check, field):
    if not check:
        raise ValueError(f"PRICE_FACT_CALENDAR_ORDER_{field}")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _identity(starts, issue_ns_sha256):
    stops = starts[1:] + [BATCHES]
    groups = [range(start, stop) for start, stop in zip(starts, stops)]
    visits = []
    for year, group in zip(TRAIN_YEARS, groups):
        interior = range(max(1, group.start), min(BATCHES - 1, group.stop))
        visits.extend((Fraction(2 * rank + 1, 2 * len(interior)), year, batch)
                      for rank, batch in enumerate(interior))
    order = [0, *(batch for _, _, batch in sorted(visits)), BATCHES - 1]
    _require(len(order) == BATCHES and set(order) == set(range(BATCHES)), "WHOLE_TRAIN_PERMUTATION")
    logical_positions = {batch: logical for logical, batch in enumerate(order)}
    calendar = []
    for year, group in zip(TRAIN_YEARS, groups):
        calendar.append({
            "year": year,
            "first_canonical_batch": group.start,
            "last_canonical_batch": group.stop - 1,
            "canonical_batches": len(group),
            "first_logical_visit": logical_positions[group.start],
            "last_logical_visit": logical_positions[group.stop - 1],
        })
    identity = {
        "schema_version": SCHEMA,
        "algorithm": ALGORITHM,
        "TRAIN_rows": TRAIN_ROWS,
        "batch_rows": TRAIN_BATCH_ROWS,
        "tail_rows": TAIL_ROWS,
        "issue_ns_sha256": issue_ns_sha256,
        "calendar_years": calendar,
        "canonical_batch_order": order,
        "canonical_batch_order_sha256": _sha(_json(order)),
    }
    return {**identity, "contract_sha256": _sha(_json(identity))}


def calendar_batch_order(issue_ns):
    """Build the fixed order from an authenticated chronological issue axis."""
    import numpy as np

    _require(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.dtype("<i8")
             and issue_ns.shape == (TRAIN_ROWS,), "ISSUE_AXIS_HEADER")
    _require(bool((issue_ns[1:] > issue_ns[:-1]).all()), "CHRONOLOGICAL_ISSUES")
    boundaries = np.array(
        [f"{year}-01-01" for year in (*TRAIN_YEARS, TRAIN_YEARS[-1] + 1)],
        dtype="datetime64[ns]",
    ).view(np.int64)
    _require(boundaries[0] <= issue_ns[0] and issue_ns[-1] < boundaries[-1], "TRAIN_YEAR_BOUNDS")
    first_issues = issue_ns[::TRAIN_BATCH_ROWS]
    starts = np.searchsorted(first_issues, boundaries[:-1]).tolist()
    _require(starts[0] == 0 and all(left < right for left, right in zip(starts, starts[1:] + [BATCHES])),
             "ALL_FIVE_SOURCE_YEARS")
    return _identity(starts, _sha(np.ascontiguousarray(issue_ns)))


def calendar_batch_order_from_year_rows(year_rows, issue_ns_sha256):
    """Compile metadata from authenticated year counts and the bound issue axis digest."""
    _require(type(year_rows) is dict and set(year_rows) == set(TRAIN_YEARS)
             and all(type(year) is int for year in year_rows)
             and all(type(rows) is int and rows > 0 for rows in year_rows.values())
             and sum(year_rows.values()) == TRAIN_ROWS, "EXACT_YEAR_ROW_COUNTS")
    _require(type(issue_ns_sha256) is str and re.fullmatch("[0-9a-f]{64}", issue_ns_sha256), "ISSUE_AXIS_SHA")
    preceding_rows = list(accumulate(year_rows[year] for year in TRAIN_YEARS[:-1]))
    starts = [0, *((rows + TRAIN_BATCH_ROWS - 1) // TRAIN_BATCH_ROWS for rows in preceding_rows)]
    _require(all(left < right for left, right in zip(starts, starts[1:] + [BATCHES])), "ALL_FIVE_SOURCE_YEARS")
    return _identity(starts, issue_ns_sha256)


def require_calendar_batch_order(identity, issue_ns=None):
    """Verify the sealed vector and optionally rederive calendar membership from the actual axis."""
    _require(type(identity) is dict and identity.get("schema_version") == SCHEMA, "SCHEMA")
    issue_sha = identity.get("issue_ns_sha256")
    _require(type(issue_sha) is str and re.fullmatch("[0-9a-f]{64}", issue_sha), "ISSUE_AXIS_SHA")
    years = identity.get("calendar_years")
    _require(type(years) is list and len(years) == len(TRAIN_YEARS)
             and all(type(group) is dict for group in years), "CALENDAR_GROUPS")
    starts = [group.get("first_canonical_batch") for group in years]
    _require(all(type(start) is int for start in starts) and starts[0] == 0
             and all(left < right for left, right in zip(starts, starts[1:] + [BATCHES])), "CALENDAR_PARTITION")
    expected = _identity(starts, issue_sha) if issue_ns is None else calendar_batch_order(issue_ns)
    _require(_json(identity) == _json(expected), "EXACT_CALENDAR_ORDER_IDENTITY")
    return expected["canonical_batch_order"]
