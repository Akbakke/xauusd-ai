"""One archived five-timeframe technical feature projection for earlier development."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from gx1.audit import build_native_m5_direction_targets_v1 as raw_owner
from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
from gx1.audit import native_m5_five_tf_genuine_features_v1 as genuine
from gx1.audit import qualify_market_state_native_m5_pipeline_v1 as owner
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask


RUNS = Path("/home/andre2/GX1_RUNS")
NAME = "NATIVE_M5_TA_HISTORY_EXPANSION_20261120_003"
ROOT = RUNS / NAME
HOUR_NS = 3_600_000_000_000
LAST_LEAD_NS = 24 * HOUR_NS
FEATURE_WIDTH = 2947
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
PARTITIONS = (
    ("FIT_2019", datetime(2019, 1, 1, tzinfo=timezone.utc)),
    ("SCORE_2020_Q1", datetime(2020, 1, 1, tzinfo=timezone.utc)),
    ("SCORE_2020_Q2", datetime(2020, 4, 1, tzinfo=timezone.utc)),
    ("SCORE_2020_Q3", datetime(2020, 7, 1, tzinfo=timezone.utc)),
    ("SCORE_2020_Q4", datetime(2020, 10, 1, tzinfo=timezone.utc)),
)
END = datetime(2021, 1, 1, tzinfo=timezone.utc)
PARTITION_BOUNDS = tuple((start - EPOCH).days * LAST_LEAD_NS for _, start in PARTITIONS) + (
    (END - EPOCH).days * LAST_LEAD_NS,
)


def _ref(path, sha256):
    return {"path": str(path), "sha256": sha256}


PLAN = _ref(raw_owner.REPO / f"configs/research/{NAME}.json",
            "40522b29453be6a4e63363cb79b94cd34d97f84f7b311b4d1b53761a0bc434ae")
RESULT = _ref(ROOT / "RESULT.json", "1caaee7e6a6267b5af8aea453556afb272f7512bfbd7f596aa1386ce82b4c2fd")
TERMINAL = _ref(ROOT / "TERMINAL.json", "4252b29e0c3a6c79941471d1c755c1da69547cee82788d84c68dc1bebbdc3d1c")
QUALIFICATION = _ref(ROOT / "CACHE_QUALIFICATION.json",
                     "5c35042f655709e5b7d7366f5e761bb5988b8cd0173dd0eb4ce5b0833bd07e27")
SNAPSHOT = _ref(ROOT / "FEATURE_INPUTS.json", "84bf3cc227247701217155311e1e8a75a049c10f7c6a28e125e14f2b376ec3b8")
ARCHIVE = _ref(ROOT / "FEATURE_INPUTS.npz", "e42c67330ff403f9dc00337d8196c9b05344bcf568c427fc4a8d6da4494572dd")
SOURCE_PLAN = _ref(raw_owner.PLAN, "6c7d1c93a30b68d609a275bccceb0c4b37d3728831ab4beefc29bb666f91026e")
SOURCE_MANIFEST_SHA = "ca0012e5e30f7808876d666fe4d32e3fb873fddb6fc6178bd47b97eb89194cca"


def _need(ok, detail):
    if not ok:
        raise ValueError("EARLY_DEVELOPMENT_FEATURES_" + detail)


def _bindings(plan):
    metadata = plan["metadata"]
    spec = metadata["feature_source_spec"]
    _need(metadata["parameter_inputs"]["native_source_plan"] == SOURCE_PLAN
          and spec["manifest"]["sha256"] == SOURCE_MANIFEST_SHA, "EXACT_HISTORY_SOURCE")
    return {
        "metadata_inputs": [PLAN, RESULT, TERMINAL, QUALIFICATION, SNAPSHOT, SOURCE_PLAN, spec["manifest"]],
        "raw_inputs": [_ref(part["path"], part["sha256"]) for part in spec["parts"]],
        "feature_archive": ARCHIVE,
    }


def bindings():
    """Return the exact source references without opening numerical payloads."""
    return _bindings(cache.read(PLAN))


def inspect(expected=None):
    """Authenticate metadata for the closed historical source and feature cache."""
    plan = cache.read(PLAN)
    bound = _bindings(plan)
    _need(expected is None or expected == bound, "EXACT_BOUND_INPUTS")
    result, terminal, qualification, snapshot = map(cache.read, (RESULT, TERMINAL, QUALIFICATION, SNAPSHOT))
    source = cache.read(SOURCE_PLAN)
    _need(terminal["plan"] == result["plan"] == PLAN and terminal["result"] == RESULT
          and terminal["claim"] == result["claim"] and terminal["status"] == "COMPLETE"
          and terminal["remaining_invocations"] == terminal["exit_code"] == 0
          and terminal["source_unchanged"] is result["source_unchanged"] is True
          and all(record["test_data_used"] is False for record in (plan, result, terminal, qualification))
          and qualification["result"] == RESULT and qualification["terminal"] == TERMINAL
          and qualification["snapshot"] == result["report"]["snapshot"] == SNAPSHOT
          and qualification["archive"] == result["report"]["archive"] == snapshot["archive"] == ARCHIVE
          and qualification["independent_qualified_arrays"] == len(snapshot["arrays"]) == 27
          and qualification["all_issue_rows_ready"] is True
          and snapshot["reload_all_arrays_dtype_shape_equal_nan_and_bytes_sha256"] is True,
          "EXACT_COMPLETED_FEATURE_CACHE")

    metadata = plan["metadata"]
    spec = metadata["feature_source_spec"]
    native_manifest = raw_owner.source_manifest(spec["manifest"])
    original = source["source_spec"]
    _need(spec["manifest"] == original["manifest"]
          and len(spec["parts"]) == 16 and sum(len(part["row_groups"]) for part in spec["parts"]) == 385
          and raw_owner.ns(native_manifest["time_max_utc"]) < raw_owner.SEALED_TEST_START_NS,
          "PRETEST_RAW_INVENTORY")
    source_metadata = metadata["feature_source_metadata"]
    _need(set(source_metadata) == {part["path"] for part in spec["parts"]}, "RAW_METADATA_INVENTORY")
    for part, original_part in zip(spec["parts"], original["parts"]):
        path = part["path"]
        footer = source_metadata[path]
        original_footer = source["source_metadata"][path]
        groups = footer["selected_groups"]
        _need(part["path"] == original_part["path"] and part["sha256"] == original_part["sha256"]
              and groups == original_footer["selected_groups"][:len(groups)]
              and part["row_groups"] == [group["index"] for group in groups]
              and footer["stat"] == original_footer["stat"]
              and all(group["last_bar_ns"] < raw_owner.SEALED_TEST_START_NS for group in groups),
              "EXACT_PRETEST_RAW_PART")

    surfaces = snapshot["surfaces_metadata"]
    source_binding = surfaces["source_binding"]
    axes = surfaces["axes"]
    expected_parent = cache.cot_legacy_provider(features.native_m5_feature_provider_contract())
    _need(source_binding == metadata["expected_full_source_binding"] == result["report"]["source_binding"]
          and source_binding["source_spec"] == spec and source_binding["rows"] == axes["rows"] == 1_091_836
          and axes == result["report"]["source_axes"]
          and axes["issue_start_ns"] == plan["issue_start_ns"] <= PARTITION_BOUNDS[0]
          and PARTITION_BOUNDS[-1] < axes["issue_end_ns"] == plan["issue_end_ns"] == spec["cutoff_ns"]
          < raw_owner.SEALED_TEST_START_NS
          and surfaces["parameter_available_ns"] == axes["parameter_available_ns"] < PARTITION_BOUNDS[0]
          and surfaces["provider_contract"] == metadata["feature_contract"] == expected_parent
          and surfaces["macro_binding"]["contract"] == expected_parent["macro_contract"]
          and qualification["qualified_issue_rows"] == 425_320
          and qualification["retained_local_rows"] == axes["retained_local_rows"] == 425_415,
          "EXACT_HISTORY_PROVIDER_IDENTITY")
    return {
        "bindings": bound,
        "feature_source_spec": spec,
        "feature_source_metadata": source_metadata,
        "source_binding": source_binding,
        "snapshot": SNAPSHOT,
        "axes": axes,
    }


def _selected_rows(provider, *, partitions=PARTITIONS, bounds=PARTITION_BOUNDS):
    """Select only exact ready closes on the hourly grid and record its denominator."""
    selected = []
    counts = []
    retained = provider.surfaces["retained_issue_rows"]
    for partition, (name, _) in enumerate(partitions):
        lower, upper = bounds[partition:partition + 2]
        calendar = np.arange(lower, upper, HOUR_NS, dtype=np.int64)
        scheduled = calendar[~scheduled_weekly_closure_mask(calendar - features.BAR_NS)]
        mature = scheduled[scheduled < upper - LAST_LEAD_NS]
        positions = np.searchsorted(provider.issue_ns, mature)
        within = positions < len(provider.issue_ns)
        observed = positions[within]
        observed = observed[provider.issue_ns[observed] == mature[within]]
        materialized = observed[np.isin(observed, retained, assume_unique=True)]
        rows = materialized[provider.input_ready[materialized]]
        _need(len(rows) > 0, "EMPTY_READY_PARTITION:" + name)
        counts.append({
            "partition": partition, "name": name, "start_ns": lower, "end_exclusive_ns": upper,
            "calendar_slots": len(calendar), "weekly_closed_slots": len(calendar) - len(scheduled),
            "scheduled_slots": len(scheduled), "maturity_excluded_slots": len(scheduled) - len(mature),
            "eligible_slots": len(mature), "observed_slots": len(observed),
            "source_missing_slots": len(mature) - len(observed),
            "unretained_slots": len(observed) - len(materialized), "input_not_ready_slots": len(materialized) - len(rows),
            "ready_slots": len(rows),
        })
        selected.append(rows)
    return np.concatenate(selected), np.repeat(np.arange(len(partitions), dtype=np.int8),
                                                [len(rows) for rows in selected]), counts


def project(prepared):
    """Produce raw F32 genuine feature summaries. The caller owns payload admission."""
    frame = owner.read_feature_source(prepared)
    provider, projection = cache.project_technical_only_snapshot(
        prepared["snapshot"], native_m5=frame, source_binding=prepared["source_binding"], allow_legacy_cot=True,
    )
    del frame
    layout = genuine._layout(provider.surfaces)
    history_width = len(layout["names"]) - layout["snapshot_width"]
    _need(len(layout["names"]) == FEATURE_WIDTH and layout["snapshot_width"] == 1378
          and history_width == 1569 and len(provider.profile["local_specialists"]) == 8
          and len(provider.profile["native_xau_d1_context_fields"]) == 4
          and set(projection["all_five_TF_unchanged"]) == set(features.TIMEFRAMES),
          "EXACT_FULL_TECHNICAL_PROJECTION")
    rows, partitions, coverage = _selected_rows(provider)
    issue = provider.issue_ns[rows]
    values = genuine._project(provider, layout, issue, rows)
    _need(rows.dtype == issue.dtype == np.int64 and values.dtype == np.float32
          and values.flags.c_contiguous and values.shape == (len(issue), FEATURE_WIDTH)
          and np.all(np.diff(rows) > 0) and np.all(np.diff(issue) > 0),
          "EXACT_PROJECTED_FEATURE_AXES")
    return {"issue_ns": issue, "source_rows": rows, "partition": partitions, "values": values}, {
        "scope": "EARLIER_REUSED_DEVELOPMENT", "source": prepared["source_binding"]["native_m5_manifest"],
        "snapshot": prepared["snapshot"], "projected_provider_axes_sha256": provider.source_axes_sha256,
        "partitions": coverage, "timeframes": list(features.TIMEFRAMES), "window_rows": dict(layout["windows"]),
        "feature_columns": list(layout["names"]), "snapshot_width": layout["snapshot_width"],
        "history_width": history_width, "technical_projection": projection,
        "fit_calls": 0, "model_calls": 0, "test_data_used": False,
    }
