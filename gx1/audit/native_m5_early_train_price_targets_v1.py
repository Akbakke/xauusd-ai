"""Project immutable native price facts for the qualified 2019–2020 TRAIN axis."""

import hashlib
from pathlib import Path

import numpy as np

from gx1.contracts import native_m5_price_fact_targets_v1 as price


_AXIS_ROOT = (Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")
              / "M5_EARLY_TRAIN_2019_2020_AXIS_QUALIFICATION_20261216_002")
DATA002_RESULT = {"path": str(_AXIS_ROOT / "RESULT.json"),
                  "sha256": "c37ac00d184005b1b0935fa2e22a69fe83735c6e269b25d1ed1858e7a635c320"}
DATA002_TERMINAL = {"path": str(_AXIS_ROOT / "TERMINAL.json"),
                    "sha256": "7341f9360611ca90c6d6e8badec6a0aff490e584414ea81221fd38fc849e41bd"}
NATIVE_MANIFEST = {
    "path": "/home/andre2/GX1_DATA/data/native_xau/XAU_M5_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927/MANIFEST.json",
    "sha256": "ca0012e5e30f7808876d666fe4d32e3fb873fddb6fc6178bd47b97eb89194cca",
}
TRAIN_CUTOFF_NS = price._TRAIN_END_NS
SOURCE_START, SOURCE_STOP = 684_304, 826_029
NEXT_ISSUE_NS = 1_609_715_100_000_000_000
YEAR_ROWS = {"2019": 70_692, "2020": 71_033}
ISSUE_SHA256 = "81bdb3265e3a9852c2de8e010d023d78c4f88ebe0b8ca7d411a01632b4e49e61"
SOURCE_SHA256 = "28da0b8e78d96dc6a4a2a3b6e81161c618e20c57888ebf3c6913b127584d9d51"


def _need(condition, detail):
    if not bool(condition):
        raise ValueError("EARLY_TRAIN_PRICE_TARGETS_" + detail)


def _sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _validate_axes(tape, issue, source, axis):
    rows = SOURCE_STOP - SOURCE_START
    _need(isinstance(tape, price.NativeM5Targets) and dict(tape.source_ref) == NATIVE_MANIFEST
          and tape.cutoff_ns == TRAIN_CUTOFF_NS, "SOURCE_MANIFEST_AND_CUTOFF")
    _need(axis["rows"] == axis["input_ready_rows"] == rows and axis["source_manifest"] == NATIVE_MANIFEST
          and axis["issue_ns_sha256"] == ISSUE_SHA256 and axis["source_rows_sha256"] == SOURCE_SHA256
          and axis["target_rows_read"] == 0 and axis["test_data_used"] is False,
          "EXACT_DATA002_CERTIFICATE")
    _need(isinstance(issue, np.ndarray) and isinstance(source, np.ndarray)
          and issue.shape == source.shape == (rows,) and issue.dtype == source.dtype == np.int64
          and np.all(issue % price.TICK_NS == 0) and np.all(np.diff(issue) > 0)
          and 0 < issue[0] < issue[-1] < TRAIN_CUTOFF_NS
          and source[0] == SOURCE_START and source[-1] + 1 == SOURCE_STOP and np.all(np.diff(source) == 1)
          and _sha(issue) == ISSUE_SHA256 and _sha(source) == SOURCE_SHA256, "EXACT_DATA002_AXES")
    left = int(np.searchsorted(tape.source_row, SOURCE_START))
    stop = left + rows
    _need(stop < len(tape.source_row) and tape.source_row[stop] == SOURCE_STOP and tape.issue_ns[stop] == NEXT_ISSUE_NS
          and np.array_equal(tape.source_row[left:stop], source)
          and np.array_equal(tape.issue_ns[left:stop], issue), "EXACT_NATIVE_TAPE_AXES_AND_NEXT_ROW")

    _need(set(axis["years"]) == set(YEAR_ROWS) and sum(YEAR_ROWS.values()) == rows, "EXACT_YEAR_INVENTORY")
    slices = {}
    left = 0
    for year, year_rows in YEAR_ROWS.items():
        right = left + year_rows
        bounds = axis["years"][year]
        _need(bounds["rows"] == bounds["input_ready_rows"] == year_rows
              and bounds["source_row_start"] == source[left] and bounds["source_row_stop_exclusive"] == source[right - 1] + 1
              and bounds["first_issue_ns"] == issue[left] and bounds["last_issue_ns"] == issue[right - 1]
              and bounds["issue_ns_sha256"] == _sha(issue[left:right])
              and bounds["source_rows_sha256"] == _sha(source[left:right]), "EXACT_DATA002_YEAR:" + year)
        slices[year] = slice(left, right)
        left = right
    return slices


def _support(values, known):
    down = (known & (values < 0)).sum(axis=0)
    zero = (known & (values == 0)).sum(axis=0)
    up = (known & (values > 0)).sum(axis=0)
    unknown = (~known).sum(axis=0)
    _need(np.all(down + zero + up + unknown == len(values)), "EXACT_SUPPORT_PARTITION")
    return {"DOWN": down.tolist(), "EXACT_ZERO": zero.tolist(), "UP": up.tolist(), "UNKNOWN": unknown.tolist()}


def project(tape, issue_ns, source_rows, axis_certificate):
    """Build five price arrays from authenticated native tape and DATA002 measurement."""
    years = _validate_axes(tape, issue_ns, source_rows, axis_certificate)
    count = len(issue_ns)
    chunk_rows = price.PRICE_FACT_MAX_CHUNK_ROWS
    arrays = {key: np.empty(price._shape(key, count), dtype=dtype)
              for key, dtype in price.PRICE_FACT_ARRAY_DTYPES.items()}
    projection_calls = 0
    for start in range(0, count, chunk_rows):
        stop = min(start + chunk_rows, count)
        chunk = price.project_price_fact_targets(tape, issue_ns[start:stop],
                                                fold_upper_ns=TRAIN_CUTOFF_NS, max_rows=chunk_rows)
        price.require_price_fact_truth(chunk, fold_upper_ns=TRAIN_CUTOFF_NS, max_rows=chunk_rows)
        _need(np.array_equal(chunk["issue_ns"], issue_ns[start:stop])
              and np.array_equal(chunk["source_rows"], source_rows[start:stop]), "PROJECTED_NATIVE_AXES")
        for key, array in arrays.items():
            array[start:stop] = chunk[key]
        projection_calls += 1
    for array in arrays.values():
        array.flags.writeable = False
    headers = price.price_fact_array_headers(arrays, chunk_rows=chunk_rows)
    _need(headers["issue_ns"]["sha256"] == ISSUE_SHA256 and headers["source_rows"]["sha256"] == SOURCE_SHA256,
          "OUTPUT_AXES_BOOKEND")
    annual = {year: {"rows": part.stop - part.start,
                     **_support(arrays["net_change_bps"][part], arrays["net_price_known"][part])}
              for year, part in years.items()}
    return arrays, {
        "rows": count, "fold_upper_ns": TRAIN_CUTOFF_NS, "source_manifest": NATIVE_MANIFEST,
        "axis_result": DATA002_RESULT, "axis_terminal": DATA002_TERMINAL, "source_next_issue_ns": NEXT_ISSUE_NS,
        "target_contract": price.price_fact_target_contract(), "array_headers": headers,
        "horizon_minutes": list(price.PRICE_FACT_HORIZONS), "projection_calls": projection_calls,
        "array_bytes": sum(array.nbytes for array in arrays.values()), "by_year": annual,
        "normalization_fits": 0, "target_statistics_fits": 0, "model_calls": 0, "test_data_used": False,
    }
