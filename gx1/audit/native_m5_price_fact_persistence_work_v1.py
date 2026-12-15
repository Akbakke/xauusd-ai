"""Authenticate the complete original TRAIN close axis and freeze price persistence."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np

from gx1.audit import build_native_m5_direction_targets_v1 as source_owner
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, need
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_NORMALIZATION_SCHEMA
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import PRICE_TRAIN_ROWS
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS
from gx1.contracts.xau_tape_provenance_v1 import canonical_json_sha256


INPUTS = ("train_truth",)
METADATA = (
    "native_manifest_ref", "native_manifest", "normalization", "price_fact_target_certificate",
    "price_fact_task_contract", "price_fact_fit_statistics",
)
MANIFEST_PATH = str(source_owner.NATIVE / "MANIFEST.json")
MANIFEST_SHA = source_owner.MANIFEST_SHA
TRAIN_ROWS = PRICE_TRAIN_ROWS
TRAIN_YEARS = tuple(range(2021, 2026))
TRAIN_LOWER_NS = int(np.datetime64("2021-01-01", "ns").astype(np.int64))
TICK_NS = native.TICK_NS
TICK_SECONDS = TICK_NS // 1_000_000_000
AXIS_FIELDS = ("rows", "lower_ns", "fit_cutoff_ns", *(key + "_sha256" for key in AXES))
SOURCE_GRAIN = {
    "schema_version": "xau_canonical_native_source_v3",
    "instrument": "XAU_USD", "timeframe": "M5", "source_granularity": "M5",
    "source_kind": "oanda_native_mba_candles", "prices": "MBA",
    "bar_duration_seconds": TICK_SECONDS, "decision_available_offset_seconds": TICK_SECONDS,
    "timestamp_semantics": "bar_start_utc", "completion_field": "complete", "completion_value": True,
}


def _utc_ns(value):
    stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    need(stamp.utcoffset() == timedelta(0) and stamp.microsecond == 0, "PERSISTENCE_MANIFEST_UTC")
    return int(stamp.timestamp()) * 1_000_000_000


def _year_start(year):
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()) * 1_000_000_000


def _manifest_axis(manifest, reference):
    need(reference == {"path": MANIFEST_PATH, "sha256": MANIFEST_SHA}
         and all(manifest.get(key) == value for key, value in SOURCE_GRAIN.items())
         and canonical_json_sha256({k: v for k, v in manifest.items() if k != "manifest_payload_sha256"})
         == manifest["manifest_payload_sha256"], "PERSISTENCE_NATIVE_V3_MANIFEST")
    counts = manifest["year_rows"]
    bounds = manifest["year_time_bounds"]
    year_keys = sorted(counts)
    need(bool(year_keys) and set(year_keys) == set(bounds)
         and all(len(key) == 9 and key.startswith("year=") and key[5:].isdigit() for key in year_keys)
         and all(type(rows) is int and rows > 0 for rows in counts.values())
         and sum(counts.values()) == manifest["row_count"], "PERSISTENCE_MANIFEST_YEAR_COUNTS")
    years = tuple(int(key[5:]) for key in year_keys)
    need(years == tuple(range(years[0], years[-1] + 1)) and set(TRAIN_YEARS) <= set(years)
         and TRAIN_YEARS == tuple(range(TRAIN_YEARS[0], TRAIN_YEARS[-1] + 1))
         and TRAIN_LOWER_NS == _year_start(TRAIN_YEARS[0]) and TRAIN_UPPER_NS == _year_start(TRAIN_YEARS[-1] + 1),
         "PERSISTENCE_EXACT_TRAIN_YEARS")
    cursor = 0
    train_years = []
    for year, key in zip(years, year_keys, strict=True):
        count = counts[key]
        end = cursor + count
        if year in TRAIN_YEARS:
            first = _utc_ns(bounds[key]["time_min_utc"])
            last = _utc_ns(bounds[key]["time_max_utc"])
            need(_year_start(year) <= first <= last < _year_start(year + 1)
                 and first % TICK_NS == last % TICK_NS == 0 and last + TICK_NS < TRAIN_UPPER_NS
                 and count <= (last - first) // TICK_NS + 1, "PERSISTENCE_NATIVE_YEAR_CLOCK")
            train_years.append({
                "year": year, "rows": count, "source_row_start": cursor, "source_row_stop_exclusive": end,
                "first_issue_ns": first + TICK_NS, "last_issue_ns": last + TICK_NS,
            })
        cursor = end
    need(sum(year["rows"] for year in train_years) == TRAIN_ROWS, "PERSISTENCE_MANIFEST_TRAIN_ROWS")
    return train_years


def prepare(inputs, metadata):
    """Check exact archive, manifest and TRAIN axis metadata before any binary opens."""
    need(set(inputs) == set(INPUTS) and set(metadata) == set(METADATA), "PERSISTENCE_TRAIN_ONLY_PAYLOAD")
    archive = inputs["train_truth"]
    targets._ref(archive)
    native_ref = metadata["native_manifest_ref"]
    years = _manifest_axis(metadata["native_manifest"], native_ref)
    task = targets.require_price_fact_task(metadata["price_fact_task_contract"])
    cert = metadata["price_fact_target_certificate"]
    stats = targets._sealed(metadata["price_fact_fit_statistics"], "PERSISTENCE_WORK_STATS_SEAL")
    norm = targets._sealed(metadata["normalization"], "PERSISTENCE_WORK_NORMALIZATION_SEAL")
    pop = norm["fit_population"]

    need(Path(archive["path"]).suffix == ".npz" and cert["target_arrays"] == task["source_refs"]["price_fact_target_arrays"] == archive
         and cert["source_manifest"] == task["source_refs"]["native_source"] == norm["native_m5_manifest"] == native_ref
         and cert["schema_version"] == targets.PRICE_FACT_SCHEMA + "_target_certificate"
         and cert["target_contract"] == task["target_contract"] and cert["array_headers"] == task["array_headers"]
         and type(cert["TEST_rows"]) is int and cert["TEST_rows"] == 0
         and all(cert[key] == task[key] for key in AXIS_FIELDS), "PERSISTENCE_WORK_PRICE_ARCHIVE")
    need(task["rows"] == pop["issue_rows"] == TRAIN_ROWS
         and task["lower_ns"] == TRAIN_LOWER_NS and task["fit_cutoff_ns"] == pop["cutoff_ns"] == TRAIN_UPPER_NS
         and all(pop["selected_" + key + "_sha256"] == task[key + "_sha256"] for key in AXES)
         and norm["schema_version"] == NATIVE_M5_NORMALIZATION_SCHEMA
         and norm["source_clock_contract"] == "native_m5_and_closed_higher_no_m1_v1",
         "PERSISTENCE_WORK_FROZEN_NORMALIZATION_AXIS")
    need(stats["price_fact_task_contract_sha256"] == task["contract_sha256"]
         and stats["schema_version"] == targets.PRICE_FACT_SCHEMA + "_FIT_statistics"
         and stats["SCORE_statistics"] is False and type(stats["TEST_rows"]) is int and stats["TEST_rows"] == 0
         and all(stats[key] == task[key] for key in AXIS_FIELDS if key != "lower_ns"),
         "PERSISTENCE_WORK_ORIGINAL_TRAIN_STATISTICS")

    first, last = years[0], years[-1]
    start, stop = first["source_row_start"], last["source_row_stop_exclusive"]
    earliest_backward = first["first_issue_ns"] - max(persistence.LEAD_MINUTES) * 60_000_000_000
    need(stop - start == TRAIN_ROWS and pop["first_issue_ns"] == first["first_issue_ns"]
         and pop["last_issue_ns"] == last["last_issue_ns"] and earliest_backward >= TRAIN_LOWER_NS
         and sha256(np.arange(start, stop, dtype="<i8").tobytes()).hexdigest() == task["source_rows_sha256"],
         "PERSISTENCE_WORK_COMPLETE_EXPECTED_TRAIN_AXIS")
    return {
        **{key: task[key] for key in AXIS_FIELDS},
        "native_manifest_sha256": native_ref["sha256"],
        "issue_close_price_sha256": cert["array_headers"]["issue_close_price"]["sha256"],
        "first_issue_ns": first["first_issue_ns"],
        "last_issue_ns": last["last_issue_ns"],
        "earliest_backward_ns": earliest_backward,
        "source_row_start": start,
        "source_row_stop_exclusive": stop,
        "years": years,
    }


def _verify_physical_axis(truth, proof):
    rows = targets._headers(truth)
    issue, source = (truth[key] for key in AXES)
    need(rows == proof["rows"] and np.all(issue % TICK_NS == 0) and np.all(np.diff(issue) > 0)
         and issue[0] == proof["first_issue_ns"] and issue[-1] == proof["last_issue_ns"] < TRAIN_UPPER_NS
         and source[0] == proof["source_row_start"] and source[-1] + 1 == proof["source_row_stop_exclusive"]
         and np.all(np.diff(source) == 1), "PERSISTENCE_WORK_COMPLETE_PHYSICAL_TRAIN_AXIS")
    for year in proof["years"]:
        start = year["source_row_start"] - proof["source_row_start"]
        stop = year["source_row_stop_exclusive"] - proof["source_row_start"]
        clocks = issue[start:stop]
        need(len(clocks) == year["rows"] and clocks[0] == year["first_issue_ns"]
             and clocks[-1] == year["last_issue_ns"], "PERSISTENCE_WORK_PHYSICAL_YEAR_CLOCK")
    need(all(sha256(truth[key].tobytes()).hexdigest() == proof[key + "_sha256"]
             for key in (*AXES, "issue_close_price")), "PERSISTENCE_WORK_PHYSICAL_AXIS_HASHES")
    return rows


def project_train(inputs, metadata):
    """Join the admitted TRAIN facts to their own complete native close history."""
    proof = prepare(inputs, metadata)
    cert = metadata["price_fact_target_certificate"]
    truth = decode_selected(inputs["train_truth"], cert["array_headers"], tuple(targets.PRICE_FACT_ARRAY_DTYPES))
    _verify_physical_axis(truth, proof)
    projected = persistence.project_backward_states(
        truth["issue_ns"], truth["source_rows"], truth["issue_close_price"], truth["issue_ns"],
        source_upper_ns=TRAIN_UPPER_NS,
    )
    return truth, projected, {**proof, "complete_source_row_match": True}


def materialize(inputs, metadata):
    """Use the admitted TRAIN price archive as a verified close-only source."""
    truth, projected, proof = project_train(inputs, metadata)
    frozen = persistence.fit_price_persistence(projected, truth, metadata["price_fact_fit_statistics"])
    return frozen, proof
