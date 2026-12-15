"""Materialize the causal close packet on the exact frozen Jan–May AUX0 axis."""

from hashlib import sha256
import os

import numpy as np

from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_price_fact_persistence_dev_work_v1 as june_work
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_data_v1 import _identity, _physical
from gx1.audit.native_m5_price_fact_order_host_v1 import digest_stream
from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, NONZERO, UP, need
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


INPUTS = ("native_close", "later_capture")
METADATA = ("native_manifest_ref", "native_manifest", "capture")
LOWER_NS, UPPER_NS = later.LOWER_NS, later.UPPER_NS
TICK_NS = june_work.TICK_NS
ROWS = 28_335
AXIS_DIGESTS = {
    "issue_ns": "802367090a2e5112db4d5fa987b61a641ede130e01f424196b85dc58023ddce4",
    "source_rows": "c36da5734dd63fd805e1899dfd34c2122268b11923a75a2d56f9ff69bc4296ad",
}
CAPTURE_MEMBERS = (*AXES, "hidden", NONZERO, UP)
LEAD_NS = max(persistence.LEAD_MINUTES) * 60_000_000_000


def _digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def native_metadata(metadata):
    """Authenticate the shared V3 partition and a bound on the previous year's closes."""
    prepared = june_work._native_metadata(metadata)
    previous_year = june_work.NATIVE_YEAR - 1
    previous = metadata["native_manifest"]["year_time_bounds"][f"year={previous_year}"]
    previous_last = june_work.train._utc_ns(previous["time_max_utc"])
    need(june_work.train._year_start(previous_year) <= previous_last < LOWER_NS
         and previous_last % TICK_NS == 0 and previous_last + TICK_NS <= LOWER_NS
         and prepared["native_first_bar_ns"] >= LOWER_NS
         and UPPER_NS <= prepared["native_last_bar_ns"], "PERSISTENCE_LATER_V3_YEAR_BOUNDARIES")
    return {**prepared, "native_previous_partition_last_close_ns": previous_last + TICK_NS}


def prepare(inputs, metadata):
    """Bind exact native and capture inputs before binary access."""
    need(set(inputs) == set(INPUTS) and set(metadata) == set(METADATA), "PERSISTENCE_LATER_ROLES")
    prepared = native_metadata(metadata)
    capture = metadata["capture"]
    june_work._archive_ref(inputs["later_capture"])
    need(set(capture) == {"arrays", "array_headers"}
         and capture["arrays"] == inputs["later_capture"] and inputs["native_close"] == prepared["native_close"],
         "PERSISTENCE_LATER_EXACT_BINARY_REFS")
    headers = capture["array_headers"]
    need(set(headers) == set(CAPTURE_MEMBERS) and all(
        headers[key] == {"shape": [ROWS], "dtype": "<i8", "sha256": AXIS_DIGESTS[key]} for key in AXES),
        "PERSISTENCE_LATER_EXACT_AXIS_HEADERS")
    return {**prepared, "capture_headers": headers}


def _native_column_prefix(parquet, name, rows):
    """Yield at most the admitted prefix of each row group's requested column."""
    remaining = rows
    for group in range(parquet.metadata.num_row_groups):
        allowed = min(remaining, parquet.metadata.row_group(group).num_rows)
        if allowed == 0:
            continue
        batch = next(parquet.iter_batches(columns=[name], row_groups=[group], batch_size=allowed, use_threads=False))
        need(batch.num_rows == allowed, "PERSISTENCE_LATER_EXACT_PARQUET_PREFIX_BATCH")
        yield batch.column(0)
        remaining -= allowed
        if remaining == 0:
            break
    need(remaining == 0, "PERSISTENCE_LATER_EXACT_PARQUET_PREFIX_ROWS")


def _times(column):
    need(column.null_count == 0, "PERSISTENCE_LATER_NATIVE_CLOCK_NULL")
    times = column.to_numpy(zero_copy_only=False).astype("datetime64[ns]").view(np.int64)
    need(np.all(np.diff(times) > 0) and np.all(times % TICK_NS == 0), "PERSISTENCE_LATER_NATIVE_CLOCK")
    return times


def _time_bound_prefix(parquet, through_ns):
    """Find the inclusive close cutoff using clock values only."""
    prefix = []
    for batch in parquet.iter_batches(columns=["time"], batch_size=512, use_threads=False):
        times = _times(batch.column(0))
        keep = int(np.searchsorted(times, through_ns - TICK_NS, side="right"))
        prefix.append(times[:keep])
        if keep != len(times):
            break
    return np.concatenate(prefix)


def load_v3_close(binding, prepared, *, through_ns, last_source_row=None):
    """Read a V3 close prefix. A known cutoff ordinal excludes every later clock."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    need(binding == prepared["native_close"], "PERSISTENCE_LATER_BOUND_NATIVE_PART")
    need(type(through_ns) is int and through_ns % TICK_NS == 0
         and LOWER_NS <= through_ns < UPPER_NS, "PERSISTENCE_LATER_EXCLUSIVE_SOURCE_CUTOFF")
    source_start = prepared["native_source_row_start"]
    native_rows = prepared["native_rows"]
    if last_source_row is not None:
        need(type(last_source_row) is int and source_start <= last_source_row < source_start + native_rows,
             "PERSISTENCE_LATER_BOUND_LAST_SOURCE_ROW")

    path = _physical(binding["path"])
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        need(digest_stream(stream) == binding["sha256"], "PERSISTENCE_LATER_NATIVE_PART_SHA")
        stream.seek(0)
        parquet = pq.ParquetFile(stream)
        schema = parquet.schema_arrow
        need({"time", "close"} <= set(schema.names)
             and schema.field("time").type == pa.timestamp("ns", tz="UTC")
             and schema.field("close").type == pa.float64()
             and parquet.metadata.num_rows == native_rows, "PERSISTENCE_LATER_PHYSICAL_PARQUET")
        if last_source_row is None:
            times = _time_bound_prefix(parquet, through_ns)
        else:
            prefix_rows = last_source_row - source_start + 1
            times = np.concatenate([_times(column) for column in _native_column_prefix(parquet, "time", prefix_rows)])
        close_ns = times + TICK_NS
        need(len(times) > 0 and times[0] == prepared["native_first_bar_ns"] and np.all(np.diff(times) > 0)
             and close_ns[-1] <= through_ns and (last_source_row is None or close_ns[-1] == through_ns),
             "PERSISTENCE_LATER_EXACT_NATIVE_PREFIX_CLOCK")
        prices = []
        for column in _native_column_prefix(parquet, "close", len(times)):
            need(column.null_count == 0, "PERSISTENCE_LATER_NATIVE_CLOSE_NULL")
            prices.append(column.to_numpy(zero_copy_only=False))
        close = np.concatenate(prices)
        _identity(before, os.fstat(stream.fileno()), path.lstat())

    need(close.dtype == np.float64 and close.shape == close_ns.shape
         and np.isfinite(close).all() and np.all(close > 0), "PERSISTENCE_LATER_FINITE_NATIVE_CLOSES")
    source_stop = source_start + len(times)
    source_rows = np.arange(source_start, source_stop, dtype=np.int64)
    return close_ns, source_rows, close, {
        "native_rows": native_rows,
        "native_close_rows_decoded": len(times),
        "native_source_row_start": source_start,
        "native_source_row_stop_exclusive": source_stop,
        "native_close_sha256": binding["sha256"],
        "native_previous_partition_last_close_ns": prepared["native_previous_partition_last_close_ns"],
        "first_close_ns": int(close_ns[0]),
        "last_close_ns": int(close_ns[-1]),
        "requested_through_ns": through_ns,
        "source_upper_ns": UPPER_NS,
    }


def materialize(inputs, metadata):
    """Project exact t and t−h closes. Price outcomes are unavailable to this phase."""
    prepared = prepare(inputs, metadata)
    axes = decode_selected(inputs["later_capture"], prepared["capture_headers"], AXES)
    issue, source = (axes[key] for key in AXES)
    persistence._issue_axis(issue)
    need(source.dtype == np.int64 and source.shape == issue.shape and np.all(np.diff(source) > 0)
         and len(issue) == ROWS and LOWER_NS <= issue[0] <= issue[-1] < UPPER_NS
         and all(_digest(axes[key]) == AXIS_DIGESTS[key] for key in AXES), "PERSISTENCE_LATER_CAPTURE_AXES")
    _, mature = later._monthly_maturity(issue, LEAD_NS)
    earliest_past = int(issue[0]) - LEAD_NS
    need(mature.all() and earliest_past > prepared["native_previous_partition_last_close_ns"],
         "PERSISTENCE_LATER_MATURE_AXIS_AND_SINGLE_PART_HISTORY")

    clock, rows, close, proof = load_v3_close(
        inputs["native_close"], prepared, through_ns=int(issue[-1]), last_source_row=int(source[-1]),
    )
    projected = persistence.project_backward_states(clock, rows, close, issue, source_upper_ns=UPPER_NS)
    need(np.array_equal(projected["source_rows"], source), "PERSISTENCE_LATER_EXACT_ORIGIN_SOURCE_JOIN")
    return projected, {
        **proof, "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
        **{key + "_sha256": _digest(projected[key]) for key in persistence.PROJECTED_KEYS},
        "earliest_backward_query_ns": earliest_past,
        "lead_minutes": list(persistence.LEAD_MINUTES),
        "capture_members_decoded": list(AXES),
        "UNKNOWN_per_lead": (projected["backward_side"] == persistence.UNKNOWN).sum(axis=0).tolist(),
        "forward_endpoint_lookups": 0, "outcome_rows_read": 0, "fit_calls": 0, "test_data_used": False,
    }
