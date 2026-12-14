"""Rebuild the five genuine technical streams on the original January witness prefix."""

from pathlib import Path

import numpy as np

from gx1.audit import build_native_m5_direction_targets_v1 as raw_owner
from gx1.audit import qualify_market_state_native_m5_pipeline_v1 as cache_owner
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
from gx1.features.volatility_squeeze_state_v1 import load_volatility_squeeze_artifact_manifest


START_NS = 1_767_308_700_000_000_000
CUTOFF_NS = 1_767_385_500_000_000_000
FIRST_SOURCE_ROW = 1_180_579
LAST_SOURCE_ROW = 1_180_834
ISSUE_ROWS = 256
PART_COUNT = 18
ROW_GROUP_COUNT = 417
STORED_ROWS = 1_180_855
RUNS = Path("/home/andre2/GX1_RUNS")


def _ref(path, sha256):
    return {"path": str(path), "sha256": sha256}


RAW_NAME = "NATIVE_M5_BAR_DIRECTION_TARGETS_20261119_003"
RAW_PLAN = _ref(raw_owner.PLAN, "6c7d1c93a30b68d609a275bccceb0c4b37d3728831ab4beefc29bb666f91026e")
RAW_RESULT = _ref(RUNS / RAW_NAME / "RESULT.json", "d2c300b6f3c8164b84bd4c0a8b4cf743feeb303019fac6d5b2488d66d7255980")
RAW_TERMINAL = _ref(RUNS / RAW_NAME / "TERMINAL.json", "ca626a356e90243cd86c91c78b6e815180e5550e9a99db0fb683ad62b5a110a6")
CACHE_NAME = "NATIVE_M5_TA_FIVE_YEAR_CACHE_20261120_001"
CACHE_PLAN = _ref(raw_owner.REPO / f"configs/research/{CACHE_NAME}.json",
                  "4a2487ffdc225adbece99ebc047ea6341f63f32bee9a3888683f027956817f94")
CACHE_RESULT = _ref(RUNS / CACHE_NAME / "RESULT.json", "b2f3b4f16262bd6e09f4186810d37312751751b9f19740e0f1572a58faaab39f")
CACHE_TERMINAL = _ref(RUNS / CACHE_NAME / "TERMINAL.json", "fd50aa03c4ee5f154887cb0cd375c19982e9c7f7d528db3f0311bddc270cdff0")
OVERLAY_NAME = "NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001"
OVERLAY_PLAN = _ref(raw_owner.REPO / f"configs/research/{OVERLAY_NAME}.json",
                    "fe89d0347a0d64f1ed364b019eecfc1a3e1196a823cac31532d7dd9136e8f1d2")
OVERLAY_RESULT = _ref(RUNS / OVERLAY_NAME / "RESULT.json",
                      "0062bb4da89b357688bbdd4bb14d93964a34b613c723407965ca9d8d3ef8281a")
OVERLAY_TERMINAL = _ref(RUNS / OVERLAY_NAME / "TERMINAL.json",
                        "a0d4e1d68132634ecfcbf495f758840ccdb8ec1ad65736fa5800ea704d36f440")
FEATURE_SNAPSHOT = _ref(RUNS / OVERLAY_NAME / "FEATURE_INPUTS.json",
                        "a01de76521d9c831302ff3f2509815fadc8f90448b1f997732307caa7ac1088c")
FEATURE_ARCHIVE = _ref(RUNS / OVERLAY_NAME / "FEATURE_INPUTS.npz",
                       "5630e2d383f26dc90e4cab1aed56947b143968ddc09f5b9eb8fa61c7bbb5b58b")


def _need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_RAW_INPUT_PREFIX_" + detail)


def _completed(plan_ref, result_ref, terminal_ref):
    plan, result, terminal = map(raw_owner.read, (plan_ref, result_ref, terminal_ref))
    _need(result["plan"] == terminal["plan"] == plan_ref and terminal["result"] == result_ref
          and result["claim"] == terminal["claim"] and terminal["status"] == "COMPLETE"
          and terminal["exit_code"] == 0 and terminal["remaining_invocations"] == 0,
          "EXACT_COMPLETED_ANCESTOR")
    return plan, result, terminal


def declared_raw_inputs():
    """Return the pinned physical input inventory without opening Parquet files."""
    source = raw_owner.read(RAW_PLAN)["source_spec"]
    return [_ref(part["path"], part["sha256"]) for part in source["parts"]]


def _prefix_source(source, original_metadata, overlay_metadata):
    parts = []
    metadata = {}
    group_count = stored_rows = 0
    for original in source["parts"]:
        path = original["path"]
        archived = original_metadata[path]
        _need(overlay_metadata[path] == {"stat": archived["stat"]}, "OVERLAY_RAW_STAT")
        ordered = archived["selected_groups"]
        groups = [group for group in ordered if group["first_bar_ns"] + features.BAR_NS < CUTOFF_NS]
        _need(groups and groups == ordered[:len(groups)]
              and all(group["last_bar_ns"] < raw_owner.SEALED_TEST_START_NS for group in groups),
              "ORIGINAL_PRETEST_ROW_GROUP_PREFIX")
        part = {**original, "row_groups": [group["index"] for group in groups]}
        expected = {**archived, "selected_groups": groups}
        _need(raw_owner.stamp(path) == expected["stat"], "EXACT_RAW_STAT")
        observed = raw_owner.part_metadata(part)
        _need(observed == expected, "EXACT_ROW_GROUP_FOOTER")
        parts.append(part)
        metadata[path] = observed
        group_count += len(groups)
        stored_rows += sum(group["rows"] for group in groups)

    _need(len(parts) == PART_COUNT and group_count == ROW_GROUP_COUNT and stored_rows == STORED_ROWS
          and Path(parts[-1]["path"]).parent.name == "year=2026" and parts[-1]["row_groups"] == [0],
          "EXACT_PHYSICAL_PREFIX")
    return {"manifest": source["manifest"], "parts": parts, "cutoff_ns": CUTOFF_NS}, metadata


def prepare():
    """Authenticate original JSON and selected Parquet footers without reading numerical rows."""
    source, raw_result, raw_terminal = _completed(RAW_PLAN, RAW_RESULT, RAW_TERMINAL)
    cache, cache_result, cache_terminal = _completed(CACHE_PLAN, CACHE_RESULT, CACHE_TERMINAL)
    overlay, overlay_result, _ = _completed(OVERLAY_PLAN, OVERLAY_RESULT, OVERLAY_TERMINAL)
    _need(all(record["test_data_used"] is False and record["source_unchanged"] is True
              for record in (raw_result, raw_terminal, cache_result, cache_terminal))
          and overlay["TEST_used"] is False and overlay_result["TEST_used"] is False,
          "PRETEST_ANCESTORS")
    snapshot = raw_owner.read(FEATURE_SNAPSHOT)
    projection = raw_owner.read(overlay_result["report"]["projection"])
    original = source["source_spec"]
    cache_meta = cache["metadata"]
    original_binding = cache_result["report"]["source_binding"]
    original_spec = {key: original[key] for key in ("manifest", "parts", "cutoff_ns")}
    _need(raw_result["source_spec"] == original
          and original_spec == cache_meta["feature_source_spec"] == original_binding["source_spec"]
          == overlay["feature_source_spec"]
          and source["source_metadata"] == cache_meta["feature_source_metadata"]
          and original["cutoff_ns"] == raw_owner.SEALED_TEST_START_NS,
          "SHARED_ORIGINAL_V3_SOURCE")
    manifest = raw_owner.source_manifest(original["manifest"])
    _need(raw_owner.ns(manifest["time_min_utc"]) == raw_owner.ISSUE_START_NS
          and raw_owner.ns(manifest["time_max_utc"]) < raw_owner.SEALED_TEST_START_NS,
          "ORIGINAL_PHYSICAL_TIME_RANGE")

    archived = snapshot["surfaces_metadata"]
    frozen = cache_meta["parameter_reuse"]
    _need(overlay_result["report"]["snapshot"] == FEATURE_SNAPSHOT
          and overlay_result["report"]["archive"] == snapshot["archive"] == FEATURE_ARCHIVE
          and archived["source_binding"] == original_binding
          and archived["provider_contract"] == features.native_m5_feature_provider_contract(technical_only=True)
          and archived["axes"]["issue_start_ns"] < START_NS < CUTOFF_NS < archived["axes"]["issue_end_ns"]
          and archived["registry_contract_sha256"] == frozen["registry_contract_sha256"]
          and archived["squeeze_binding"] == frozen["squeeze_binding"]
          and projection["all_five_TF_unchanged"] == {
              tf: dict.fromkeys(("feats_np", "model_native_mtf_scalars_np_v4", "owner_row_indices", "ts_int64"), True)
              for tf in features.TIMEFRAMES}
          and projection["preserved_non_macro_columns_bit_exact"] == {"ctx_cont": 71, "signal": 257}
          and snapshot["reload_all_arrays_dtype_shape_equal_nan_and_bytes_sha256"] is True,
          "EXACT_REFERENCE_TECHNICAL_OVERLAY")

    parameter_inputs = cache_meta["parameter_inputs"]
    geometry = cache_meta["geometry"]
    _need(parameter_inputs["native_source_plan"] == RAW_PLAN and frozen["parameter_fits"] == 0,
          "EXACT_ORIGINAL_PARAMETER_SOURCE")
    refs = [RAW_PLAN, RAW_RESULT, RAW_TERMINAL, CACHE_PLAN, CACHE_RESULT, CACHE_TERMINAL,
            OVERLAY_PLAN, OVERLAY_RESULT, OVERLAY_TERMINAL, FEATURE_SNAPSHOT,
            overlay_result["report"]["projection"], original["manifest"],
            *parameter_inputs.values(), *frozen["parameter_dependencies"].values()]
    metadata_inputs = {}
    for ref in refs:
        old = metadata_inputs.setdefault(ref["path"], ref)
        _need(old == ref and Path(ref["path"]).suffix == ".json", "METADATA_BINDING")
    scope = {
        "first_issue_ns": START_NS, "last_issue_ns": CUTOFF_NS - features.BAR_NS,
        "cutoff_ns": CUTOFF_NS, "first_source_row": FIRST_SOURCE_ROW, "last_source_row": LAST_SOURCE_ROW,
        "issue_rows": ISSUE_ROWS, "expected_source_rows": LAST_SOURCE_ROW + 1,
        "stored_row_groups": ROW_GROUP_COUNT, "stored_rows": STORED_ROWS,
    }
    source_spec, source_metadata = _prefix_source(original, source["source_metadata"],
                                                  overlay["feature_source_metadata"])
    return {
        "raw_inputs": [_ref(part["path"], part["sha256"]) for part in source_spec["parts"]],
        "metadata_inputs": list(metadata_inputs.values()),
        "feature_snapshot": FEATURE_SNAPSHOT, "feature_archive": FEATURE_ARCHIVE,
        "feature_snapshot_metadata": archived,
        "feature_source_spec": source_spec, "feature_source_metadata": source_metadata,
        "parameter_inputs": parameter_inputs, "parameter_reuse": frozen,
        "geometry": geometry, "scope": scope,
    }


def rebuild(info):
    """Consume the admitted V3 prefix, preserving provider-native raw dtypes and clocks."""
    parameters, registry = cache_owner.parameter_artifact_metadata(info["parameter_inputs"], info["geometry"])
    _need(parameters == info["parameter_reuse"], "FROZEN_PARAMETER_REUSE")
    squeeze_ref = parameters["squeeze_manifest"]
    squeeze = load_volatility_squeeze_artifact_manifest(Path(squeeze_ref["path"]),
        expected_sha256=squeeze_ref["sha256"], clocks=features.TIMEFRAMES)
    spec = info["feature_source_spec"]
    native = cache_owner.read_feature_source(info)
    _need(tuple(native.columns) == features.RAW_COLUMNS and len(native) == LAST_SOURCE_ROW + 1
          and int(native.index.asi8[0]) == raw_owner.ISSUE_START_NS
          and int(native.index.asi8[-1]) == CUTOFF_NS - 2 * features.BAR_NS, "EXACT_RAW_PREFIX_AXIS")
    binding = features.bind_native_m5_feature_source(native, native_m5_manifest=spec["manifest"], source_spec=spec)
    surfaces = features.build_native_m5_feature_surfaces(native, source_binding=binding,
        v29_registry_constants=registry, volatility_squeeze_artifacts=squeeze,
        issue_start_ns=START_NS, issue_end_ns=CUTOFF_NS, technical_only=True)
    provider = features.NativeM5FeatureProvider(surfaces)
    rows = np.arange(FIRST_SOURCE_ROW, LAST_SOURCE_ROW + 1, dtype=np.int64)
    issues = np.arange(START_NS, CUTOFF_NS, features.BAR_NS, dtype=np.int64)
    _need(len(issues) == len(rows) == ISSUE_ROWS and np.array_equal(surfaces["retained_issue_rows"], rows)
          and np.array_equal(provider.issue_ns[rows], issues), "EXACT_JANUARY_PACKET_AXIS")
    return provider, native
