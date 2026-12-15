"""Synthetic V3 TRAIN clock and payload boundaries for price-side persistence."""

from copy import deepcopy
from types import MappingProxyType

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_persistence_work_v1 as work
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_m5_price_fact_targets_v1 as fact
from gx1.contracts.xau_tape_provenance_v1 import canonical_json_sha256


TICK = fact.TICK_NS
LOWER = int(np.datetime64("2024-01-01", "ns").astype(np.int64))
UPPER = int(np.datetime64("2026-01-01", "ns").astype(np.int64))
MANIFEST = {"path": "/synthetic/V3/MANIFEST.json", "sha256": "1" * 64}
ARCHIVE = {"path": "/synthetic/TRAIN_PRICE_FACT.npz", "sha256": "2" * 64}


def _synthetic_truth():
    starts = np.array([
        "2024-12-31T00:00", "2024-12-31T23:45", "2024-12-31T23:55",
        "2025-01-01T00:00", "2025-01-01T00:05", "2025-01-01T00:10",
        "2025-12-31T23:50",
    ], dtype="datetime64[ns]").astype(np.int64)
    # Three prior-year V3 rows count toward every TRAIN source ordinal. The
    # close at midnight belongs to the prior bar-start year, not 2025.
    issues = starts + TICK
    close = np.array([105., 100., 110., 101., 102., 102., 103.])
    ohlc = np.column_stack((close, close, close, close))
    source = np.arange(3, 3 + len(issues), dtype=np.int64)
    tape = native.NativeM5Targets(
        issues, source, ohlc, np.r_[False, np.diff(issues) != TICK],
        MappingProxyType({}), MappingProxyType(MANIFEST), UPPER,
    )
    return {key: value.copy() for key, value in fact.project_price_fact_targets(
        tape, issues, fold_upper_ns=UPPER,
    ).items()}


def _metadata(truth):
    headers = fact.price_fact_array_headers(truth)
    manifest = {
        "schema_version": "xau_canonical_native_source_v3", "instrument": "XAU_USD",
        "timeframe": "M5", "source_granularity": "M5", "source_kind": "oanda_native_mba_candles",
        "prices": "MBA", "bar_duration_seconds": 300, "decision_available_offset_seconds": 300,
        "timestamp_semantics": "bar_start_utc", "completion_field": "complete", "completion_value": True,
        "requested_start_utc": "2023-01-01T00:00:00Z",
        "requested_end_utc_exclusive": "2026-07-01T00:00:00Z", "time_max_utc": "2026-06-30T23:55:00Z",
        "year_rows": {"year=2023": 3, "year=2024": 3, "year=2025": 4, "year=2026": 2},
        "year_time_bounds": {
            "year=2023": {"time_min_utc": "2023-01-02T00:00:00Z", "time_max_utc": "2023-12-29T23:50:00Z"},
            "year=2024": {"time_min_utc": "2024-12-31T00:00:00Z", "time_max_utc": "2024-12-31T23:55:00Z"},
            "year=2025": {"time_min_utc": "2025-01-01T00:00:00Z", "time_max_utc": "2025-12-31T23:50:00Z"},
            "year=2026": {"time_min_utc": "2026-01-02T00:00:00Z", "time_max_utc": "2026-06-30T23:55:00Z"},
        },
        "row_count": 12,
        "year_sha256": {f"year={year}": str(i) * 64 for i, year in enumerate(range(2023, 2027), 3)},
        "market_closure_contract": native.fully_future_state_contract()["source_closure_contract"],
    }
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    axis = {key + "_sha256": headers[key]["sha256"] for key in ("issue_ns", "source_rows")}
    split = {"rows": len(truth["issue_ns"]), "lower_ns": LOWER, "fit_cutoff_ns": UPPER, **axis}
    base_task = fact._seal({"schema_version": "gx1_native_m5_direction_full_day_v1_task",
                            "model_function": "native_m5_direction_full_day", **split})
    base_stats = fact._seal({"schema_version": "gx1_native_m5_direction_full_day_v1_FIT_statistics",
                            **{key: value for key, value in split.items() if key != "lower_ns"},
                            "direction_path_task_contract_sha256": base_task["contract_sha256"],
                            "global_TRAIN_M": 13 * split["rows"]})
    base_model = fact._seal({"schema_version": "gx1_native_m5_direction_full_day_v1",
                            "model_function": "native_m5_direction_full_day", "raw_scalar_outputs": 6386,
                            "old_weights_may_initialize": False, "training_admitted": False,
                            "direction_path_task_contract": base_task, "direction_path_fit_statistics": base_stats})
    cert_ref = {"path": "/synthetic/TRAIN_CERTIFICATE.json", "sha256": "a" * 64}
    task = fact.price_fact_task_contract(
        base_full_day_model_contract=base_model, array_headers=headers,
        source_refs={"native_source": MANIFEST, "price_fact_target_arrays": ARCHIVE,
                     "price_fact_target_certificate": cert_ref,
                     "base_full_day_DATA_result": {"path": "/synthetic/BASE.json", "sha256": "b" * 64}},
    )
    stats = fact.price_fact_fit_statistics(price_truth=truth, price_fact_task_contract=task,
                                           base_full_day_fit_statistics=base_stats)
    cert = {"schema_version": fact.PRICE_FACT_SCHEMA + "_target_certificate", "source_manifest": MANIFEST,
            "target_contract": fact.price_fact_target_contract(), "target_arrays": ARCHIVE,
            "array_headers": headers, "M1_used": False, "TEST_rows": 0, **split}
    population = {"cutoff_ns": UPPER, "issue_rows": split["rows"],
                  "first_issue_ns": int(truth["issue_ns"][0]), "last_issue_ns": int(truth["issue_ns"][-1]),
                  **{"selected_" + key: value for key, value in axis.items()}}
    normalization = fact._seal({"schema_version": "gx1_native_m5_input_normalization_v2",
                                "source_clock_contract": "native_m5_and_closed_higher_no_m1_v1",
                                "native_m5_manifest": MANIFEST, "fit_population": population})
    return {"native_manifest_ref": MANIFEST, "native_manifest": manifest, "normalization": normalization,
            "price_fact_target_certificate": cert, "price_fact_task_contract": task,
            "price_fact_fit_statistics": stats}


@pytest.fixture
def scope(monkeypatch):
    truth = _synthetic_truth()
    inputs = {"train_truth": ARCHIVE}
    monkeypatch.setattr(work, "TRAIN_ROWS", len(truth["issue_ns"]))
    monkeypatch.setattr(work, "TRAIN_YEARS", (2024, 2025))
    monkeypatch.setattr(work, "TRAIN_LOWER_NS", LOWER)
    monkeypatch.setattr(work, "TRAIN_UPPER_NS", UPPER)
    monkeypatch.setattr(work, "MANIFEST_PATH", MANIFEST["path"])
    monkeypatch.setattr(work, "MANIFEST_SHA", MANIFEST["sha256"])
    visited = []

    def decode(binding, headers, keys):
        assert binding == ARCHIVE
        assert set(keys) == set(fact.PRICE_FACT_ARRAY_DTYPES)
        visited.append(binding)
        return truth

    def unexpected_npz_open(*_args, **_kwargs):
        pytest.fail("Unexpected NPZ decoder outside the sole registered TRAIN archive seam")

    monkeypatch.setattr(work, "decode_selected", decode)
    monkeypatch.setattr(np, "load", unexpected_npz_open)
    return inputs, truth, visited


def test_v3_complete_train_years_keep_global_offsets_and_utc_bar_starts(scope):
    inputs, truth, visited = scope
    metadata = _metadata(truth)
    axis = work.prepare(inputs, metadata)
    assert not visited
    frozen, returned_axis = work.materialize(inputs, metadata)
    assert visited == [ARCHIVE]
    assert returned_axis == {**axis, "complete_source_row_match": True}
    assert (axis["source_row_start"], axis["source_row_stop_exclusive"]) == (3, 10)
    assert axis["earliest_backward_ns"] == int(truth["issue_ns"][0] - 288 * TICK)
    assert axis["years"] == [
        {"year": 2024, "rows": 3, "source_row_start": 3, "source_row_stop_exclusive": 6,
         "first_issue_ns": int(truth["issue_ns"][0]), "last_issue_ns": int(truth["issue_ns"][2])},
        {"year": 2025, "rows": 4, "source_row_start": 6, "source_row_stop_exclusive": 10,
         "first_issue_ns": int(truth["issue_ns"][3]), "last_issue_ns": int(truth["issue_ns"][-1])},
    ]
    # A previously observed 2024 bar closed at 2025-01-01 UTC. It supplies
    # the DOWN trailing state for the first +5 UP outcome issued in 2025.
    assert truth["issue_ns"][2] == int(np.datetime64("2025-01-01", "ns").astype(np.int64))
    assert frozen["known_nonzero_counts"][0] == [1, 0, 0, 1]
    assert frozen["up_counts"][0] == [1, 0, 0, 0]


def test_year_manifest_and_train_only_roles_must_validate_before_payload(scope):
    inputs, truth, visited = scope
    metadata = _metadata(truth)
    extra = {"path": "/synthetic/NEVER_OPEN.npz", "sha256": "f" * 64}
    for forbidden_role in ("june_truth", "test_truth"):
        with pytest.raises(ValueError, match="PERSISTENCE_TRAIN_ONLY_PAYLOAD"):
            work.materialize({**inputs, forbidden_role: extra}, metadata)
    with pytest.raises(ValueError, match="PERSISTENCE_WORK_PRICE_ARCHIVE"):
        work.materialize({"train_truth": extra}, metadata)
    assert not visited

    crossing = deepcopy(metadata)
    manifest = crossing["native_manifest"]
    manifest["year_time_bounds"]["year=2025"]["time_max_utc"] = "2025-12-31T23:55:00Z"
    manifest.pop("manifest_payload_sha256")
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    with pytest.raises(ValueError, match="PERSISTENCE_NATIVE_YEAR_CLOCK"):
        work.materialize(inputs, crossing)
    assert not visited


@pytest.mark.parametrize("fault", [
    "missing_row", "substituted_ordinal", "compressed_cutoff", "later_close", "substituted_close_price",
])
def test_decoded_train_cannot_replace_the_bound_axis(scope, fault):
    inputs, truth, visited = scope
    metadata = _metadata(truth)
    if fault == "missing_row":
        for key, value in truth.items():
            truth[key] = np.delete(value, 3, axis=0)
    elif fault == "substituted_ordinal":
        truth["source_rows"][3:] += 1
    elif fault == "compressed_cutoff":
        truth["issue_ns"][-1] -= TICK
        metadata = _metadata(truth)
    elif fault == "later_close":
        truth["issue_ns"][-1] = UPPER
    else:
        truth["issue_close_price"][3] = truth["issue_close_price"][4]
    message = {
        "compressed_cutoff": "PERSISTENCE_WORK_COMPLETE_EXPECTED_TRAIN_AXIS",
        "substituted_close_price": "PERSISTENCE_WORK_PHYSICAL_AXIS_HASHES",
    }.get(fault, "PERSISTENCE_WORK_COMPLETE_PHYSICAL_TRAIN_AXIS")
    with pytest.raises(ValueError, match=message):
        work.materialize(inputs, metadata)
    assert visited == ([] if fault == "compressed_cutoff" else [ARCHIVE])
