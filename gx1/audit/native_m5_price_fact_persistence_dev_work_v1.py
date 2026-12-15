"""Causal V3 close-only persistence forecast and separate matched June DEV score."""

import os
from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.audit import native_m5_price_fact_persistence_work_v1 as train
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_data_v1 import _identity, _physical
from gx1.audit.native_m5_price_fact_frozen_side_readout_work_v1 import WEEK_LENGTH, WEEK_START
from gx1.audit.native_m5_price_fact_order_host_v1 import digest_stream
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts.xau_tape_provenance_v1 import canonical_json_sha256


FORECAST_INPUTS = ("native_close", "june_original")
SCORE_INPUTS = ("june_truth",)
INPUTS = (*FORECAST_INPUTS, *SCORE_INPUTS)
METADATA = (
    "native_manifest_ref", "native_manifest", "fit_statistics", "frozen_persistence",
    "original_headers", "truth_headers", "reference_readout",
)
MANIFEST_PATH, MANIFEST_SHA = train.MANIFEST_PATH, train.MANIFEST_SHA
NATIVE_YEAR = 2026
NATIVE_ROWS = 34_935
NATIVE_SOURCE_ROW_START = 1_180_579
NATIVE_PATH = str(Path(MANIFEST_PATH).parent / f"year={NATIVE_YEAR}" / "part-000.parquet")
JUNE_ROWS, JUNE_LOWER_NS, JUNE_UPPER_NS = june.REGISTERED_ROWS, june.LOWER_NS, june.UPPER_NS
AXES = scores.AXES
LOGITS = targets.PRICE_FACT_LOGIT_KEYS
ORIGINAL_KEYS = (*AXES, *LOGITS)
TRUTH_KEYS = tuple(targets.PRICE_FACT_ARRAY_DTYPES)
TICK_NS = train.TICK_NS


def _native_metadata(meta):
    manifest = meta["native_manifest"]
    need = scores.need
    need(meta["native_manifest_ref"] == {"path": MANIFEST_PATH, "sha256": MANIFEST_SHA}
         and all(manifest.get(key) == value for key, value in train.SOURCE_GRAIN.items())
         and canonical_json_sha256({k: v for k, v in manifest.items() if k != "manifest_payload_sha256"})
         == manifest["manifest_payload_sha256"], "PERSISTENCE_DEV_V3_MANIFEST")
    counts, bounds = manifest["year_rows"], manifest["year_time_bounds"]
    key = f"year={NATIVE_YEAR}"
    need(set(counts) == set(bounds) and key in counts and max(counts) == key
         and all(type(value) is int and value > 0 for value in counts.values())
         and sum(counts.values()) == manifest["row_count"] == NATIVE_SOURCE_ROW_START + NATIVE_ROWS
         and counts[key] == NATIVE_ROWS and sum(value for year, value in counts.items() if year < key)
         == NATIVE_SOURCE_ROW_START, "PERSISTENCE_DEV_V3_YEAR_MEMBERSHIP")
    first, last = (train._utc_ns(bounds[key][k]) for k in ("time_min_utc", "time_max_utc"))
    need(train._year_start(NATIVE_YEAR) <= first < last
         and first % TICK_NS == last % TICK_NS == 0 and first + TICK_NS <= JUNE_LOWER_NS - max(persistence.LEAD_MINUTES) * 60_000_000_000
         and last + TICK_NS == JUNE_UPPER_NS
         and last == train._utc_ns(manifest["time_max_utc"])
         and JUNE_UPPER_NS == train._utc_ns(manifest["requested_end_utc_exclusive"]),
         "PERSISTENCE_DEV_V3_YEAR_CLOCK")
    binding = {"path": NATIVE_PATH, "sha256": manifest["year_sha256"][key]}
    targets._ref(binding)
    return {
        "native_close": binding, "native_rows": NATIVE_ROWS,
        "native_first_bar_ns": first, "native_last_bar_ns": last,
        "native_source_row_start": NATIVE_SOURCE_ROW_START,
    }


def _meta(meta):
    scores.need(set(meta) == set(METADATA), "PERSISTENCE_DEV_METADATA_KEYS")
    stats = meta["fit_statistics"]
    persistence._train_reference(stats)
    frozen = targets._sealed(meta["frozen_persistence"], "PERSISTENCE_DEV_FROZEN_REFERENCE")
    scores.need(frozen["schema"] == persistence.SCHEMA and frozen["recipe"] == persistence.RECIPE
                and frozen["fit_statistics_sha256"] == stats["contract_sha256"]
                and frozen["lead_minutes"] == list(persistence.LEAD_MINUTES)
                and frozen["state_order"] == list(persistence.STATE_ORDER)
                and all(frozen[key] == stats[key] for key in persistence.FIT_AXIS_KEYS),
                "PERSISTENCE_DEV_TRAIN_REFERENCE_BINDING")
    original_headers, truth_headers = (meta[key] for key in ("original_headers", "truth_headers"))
    scores.need(set(ORIGINAL_KEYS) <= set(original_headers) and set(TRUTH_KEYS) <= set(truth_headers)
                and all(original_headers[key] == truth_headers[key] for key in AXES)
                and all(truth_headers[key]["shape"] == list(targets._shape(key, JUNE_ROWS))
                        and truth_headers[key]["dtype"] == dtype for key, dtype in targets.PRICE_FACT_ARRAY_DTYPES.items())
                and all(original_headers[key]["shape"] == [JUNE_ROWS, len(targets.PRICE_FACT_HORIZONS)]
                        and original_headers[key]["dtype"] == "<f4" for key in LOGITS),
                "PERSISTENCE_DEV_EXACT_ARCHIVED_HEADERS")
    reference = meta["reference_readout"]
    scores.need(reference["rows"] == JUNE_ROWS and reference["lead_minutes"] == list(persistence.LEAD_MINUTES)
                and "original" in reference["arms"] and bool(reference["weeks"])
                and all("original" in value["arms"] for value in reference["weeks"].values())
                and sum(value["rows"] for value in reference["weeks"].values()) == JUNE_ROWS,
                "PERSISTENCE_DEV_ARCHIVED_REFERENCE_SCOPE")
    return _native_metadata(meta)


def _archive_ref(ref):
    targets._ref(ref)
    scores.need(Path(ref["path"]).suffix == ".npz", "PERSISTENCE_DEV_NPZ_ROLE")


def prepare(inputs, meta):
    """Validate both phase inventories and the reference metadata without binary opens."""
    scores.need(set(inputs) == set(INPUTS), "PERSISTENCE_DEV_STAGE_INPUTS")
    prepared = _meta(meta)
    _archive_ref(inputs["june_original"])
    _archive_ref(inputs["june_truth"])
    scores.need(inputs["native_close"] == prepared["native_close"]
                and inputs["june_original"]["path"] != inputs["june_truth"]["path"], "PERSISTENCE_DEV_EXACT_BINARY_ROLES")
    return prepared


def _read_native_close(binding, prepared):
    """Authenticate the V3 part on one FD, then materialize only pre-cutoff closes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    scores.need(binding == prepared["native_close"], "PERSISTENCE_DEV_BOUND_NATIVE_PART")
    path = _physical(binding["path"])
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        scores.need(digest_stream(stream) == binding["sha256"], "PERSISTENCE_DEV_NATIVE_PART_SHA")
        stream.seek(0)
        parquet = pq.ParquetFile(stream)
        schema = parquet.schema_arrow
        scores.need({"time", "close"} <= set(schema.names)
                    and schema.field("time").type == pa.timestamp("ns", tz="UTC")
                    and schema.field("close").type == pa.float64()
                    and parquet.metadata.num_rows == prepared["native_rows"], "PERSISTENCE_DEV_PHYSICAL_PARQUET")
        timestamps = parquet.read(columns=["time"], use_threads=False).column("time")
        scores.need(timestamps.null_count == 0, "PERSISTENCE_DEV_NATIVE_CLOCK_NULL")
        times = timestamps.to_numpy(zero_copy_only=False).astype("datetime64[ns]").view(np.int64)
        scores.need(len(times) == prepared["native_rows"] and np.all(np.diff(times) > 0)
                    and np.all(times % TICK_NS == 0) and times[0] == prepared["native_first_bar_ns"]
                    and times[-1] == prepared["native_last_bar_ns"], "PERSISTENCE_DEV_PHYSICAL_V3_CLOCK")
        valid_rows = int(np.searchsorted(times, JUNE_UPPER_NS - TICK_NS, side="left"))
        scores.need(valid_rows == len(times) - 1 and times[-1] + TICK_NS == JUNE_UPPER_NS,
                    "PERSISTENCE_DEV_EXACT_CUTOFF_EXCLUSION")
        prices = []
        remaining = valid_rows
        for batch in parquet.iter_batches(columns=["close"], batch_size=valid_rows, use_threads=False):
            column = batch.slice(0, min(remaining, batch.num_rows)).column(0)
            scores.need(column.null_count == 0, "PERSISTENCE_DEV_NATIVE_PRICE_NULL")
            prices.append(column.to_numpy(zero_copy_only=False))
            remaining -= len(column)
            if remaining == 0:
                break
        scores.need(remaining == 0, "PERSISTENCE_DEV_CLOSE_ONLY_PREFIX_ROWS")
        close = np.concatenate(prices)
        _identity(before, os.fstat(stream.fileno()), path.lstat())

    scores.need(close.dtype == np.float64 and np.isfinite(close).all() and np.all(close > 0),
                "PERSISTENCE_DEV_FINITE_NATIVE_CLOSES")
    source_start = prepared["native_source_row_start"]
    source_stop = source_start + valid_rows
    return times[:valid_rows] + TICK_NS, np.arange(source_start, source_stop, dtype=np.int64), close, {
        "native_rows": prepared["native_rows"],
        "eligible_close_rows": valid_rows,
        "excluded_at_cutoff_rows": 1,
        "native_source_row_start": source_start,
        "native_source_row_stop_exclusive": source_stop,
        "native_close_sha256": binding["sha256"],
        "source_upper_ns": JUNE_UPPER_NS,
    }


def _original_axes(original):
    issue, rows = (original[key] for key in AXES)
    persistence._issue_axis(issue)
    scores.need(len(issue) == JUNE_ROWS and JUNE_LOWER_NS <= issue[0] <= issue[-1] < JUNE_UPPER_NS
                and isinstance(rows, np.ndarray) and rows.dtype == np.int64 and rows.shape == issue.shape
                and np.all(np.diff(rows) > 0), "PERSISTENCE_DEV_ORIGINAL_JUNE_AXES")
    scores._price_logits(original, (JUNE_ROWS, len(targets.PRICE_FACT_HORIZONS)))
    return issue


def predict(inputs, meta):
    """Compute the fixed persistence forecast before any June truth payload is opened."""
    scores.need(set(inputs) == set(FORECAST_INPUTS), "PERSISTENCE_DEV_FORECAST_INPUTS")
    prepared = _meta(meta)
    scores.need(inputs["native_close"] == prepared["native_close"], "PERSISTENCE_DEV_BOUND_NATIVE_PART")
    _archive_ref(inputs["june_original"])
    original = decode_selected(inputs["june_original"], meta["original_headers"], ORIGINAL_KEYS)
    issue = _original_axes(original)
    close_ns, source_rows, close_price, proof = _read_native_close(inputs["native_close"], prepared)
    projected = persistence.project_backward_states(close_ns, source_rows, close_price, issue, source_upper_ns=JUNE_UPPER_NS)
    prediction = persistence.predict_price_persistence(meta["frozen_persistence"], projected, original, meta["fit_statistics"])
    return projected, original, prediction, proof


def score(inputs, meta, projected, original, prediction):
    """Score after forecast freeze, replaying saved original scores on the same support."""
    scores.need(set(inputs) == set(SCORE_INPUTS), "PERSISTENCE_DEV_SCORE_INPUTS")
    _meta(meta)
    _archive_ref(inputs["june_truth"])
    scores.need(persistence._projected_rows(projected) == JUNE_ROWS, "PERSISTENCE_DEV_MATCHED_PREDICTION_AXES")
    truth = decode_selected(inputs["june_truth"], meta["truth_headers"], TRUTH_KEYS)
    scores.need(all(np.array_equal(projected[key], truth[key]) for key in (*AXES, "issue_close_price")),
                "PERSISTENCE_DEV_EXACT_TRUTH_AND_NATIVE_CLOSE_JOIN")
    return paired_june_scores(
        truth, original, prediction, meta["fit_statistics"], meta["reference_readout"], arm_name="persistence",
    )


def paired_june_scores(truth, original, prediction, stats, reference, *, arm_name):
    """Compare a frozen five-logit replacement against the exact archived June support."""
    issue = _original_axes(original)
    scores.need(all(np.array_equal(original[key], truth[key]) and np.array_equal(original[key], prediction[key])
                    for key in AXES), "PERSISTENCE_DEV_MATCHED_PREDICTION_AXES")
    scores._price_logits(prediction, (JUNE_ROWS, len(targets.PRICE_FACT_HORIZONS)))
    unused_leads = np.ones(len(targets.PRICE_FACT_HORIZONS), dtype=np.bool_)
    unused_leads[list(persistence.LEAD_COLUMNS)] = False
    scores.need(np.array_equal(prediction[scores.NONZERO].view(np.uint32), original[scores.NONZERO].view(np.uint32))
                and np.array_equal(prediction[scores.UP][:, unused_leads].view(np.uint32),
                                   original[scores.UP][:, unused_leads].view(np.uint32)), "PERSISTENCE_DEV_ONLY_FIVE_UP_LOGITS")
    for left in range(0, JUNE_ROWS, targets.PRICE_FACT_MAX_CHUNK_ROWS):
        part = slice(left, left + targets.PRICE_FACT_MAX_CHUNK_ROWS)
        targets.require_price_fact_truth(scores._slice_truth(truth, part), fold_upper_ns=JUNE_UPPER_NS)
    score_arm = scores.score_price_arm
    leads = persistence.LEAD_MINUTES
    original_arm = score_arm(truth, stats, original, lead_minutes=leads)
    scores.need(original_arm == reference["arms"]["original"], "PERSISTENCE_DEV_ARCHIVED_ORIGINAL_SCORE")
    candidate = score_arm(truth, stats, prediction, lead_minutes=leads)

    days = issue.astype("datetime64[ns]").astype("datetime64[D]")
    mondays = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    boundaries = np.r_[0, np.flatnonzero(mondays[1:] != mondays[:-1]) + 1, len(mondays)]
    weeks = {}
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        week = str(mondays[left])
        ref = reference["weeks"].get(week, {})
        week_truth, week_original, week_prediction = (
            {key: value[left:right] for key, value in pack.items()} for pack in (truth, original, prediction)
        )
        old = score_arm(week_truth, stats, week_original, lead_minutes=leads)
        scores.need(right - left == ref.get("rows") and old == ref["arms"]["original"],
                    "PERSISTENCE_DEV_ARCHIVED_ORIGINAL_WEEK")
        weeks[week] = {"rows": int(right - left),
                       arm_name: score_arm(week_truth, stats, week_prediction, lead_minutes=leads)}
    scores.need(set(weeks) == set(reference["weeks"]), "PERSISTENCE_DEV_EXACT_ARCHIVED_WEEKS")
    return candidate, weeks
