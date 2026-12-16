"""Read-only qualification of the earlier native M5 technical input axis."""

import hashlib
import math
import os
from pathlib import Path
import zipfile

import numpy as np

from gx1.audit import native_m5_early_development_features_v1 as early
from gx1.audit import native_m5_frozen_raw_input_prefix_v1 as active
from gx1.contracts import entry_model_native_input_normalization_v1 as normalization_owner


cache = early.cache
features = early.features
raw_owner = early.raw_owner
YEAR_ROWS = {2019: 70_692, 2020: 71_033}
SOURCE_START, SOURCE_STOP = 684_304, 826_029
SOURCE_SHA = "28da0b8e78d96dc6a4a2a3b6e81161c618e20c57888ebf3c6913b127584d9d51"
NORMALIZATION = early._ref(Path(active.FEATURE_SNAPSHOT["path"]).with_name("NORMALIZATION.json"),
                           "d9483e66e2db7575feb237aa2d3479216aa512938a43d242629a333b73f01157")
LOCAL_ARRAYS = ("signal", "ctx_cont", "ctx_cat", "observed")
TF_ARRAYS = ("owner_row_indices", "ts_int64", "feats_np", "model_native_mtf_scalars_np_v4")
AXIS_ARRAYS = ("bar_start_ns", "retained_source_rows", "retained_issue_rows")
ARRAYS = {*LOCAL_ARRAYS, *AXIS_ARRAYS, *(f"tf_{tf}_{key}" for tf in features.TIMEFRAMES for key in TF_ARRAYS)}
CHUNK_ROWS = 4096


def _need(condition, detail):
    if not bool(condition):
        raise ValueError("EARLY_TRAIN_AXIS_" + detail)


def _bindings(history):
    inputs = {"history_feature_archive": history["feature_archive"], "active_feature_archive": active.FEATURE_ARCHIVE}
    inputs.update({f"feature_raw_{i}": ref for i, ref in enumerate(history["raw_inputs"])})
    metadata = {
        "history": history["metadata_inputs"], "active_plan": active.OVERLAY_PLAN,
        "active_result": active.OVERLAY_RESULT, "active_terminal": active.OVERLAY_TERMINAL,
        "active_snapshot": active.FEATURE_SNAPSHOT, "normalization": NORMALIZATION,
        "native_overlap_result": active.CACHE_RESULT,
    }
    parents = [*metadata["history"], *(ref for key, ref in metadata.items() if key != "history")]
    return inputs, metadata, parents


def bindings():
    """Bind only exact archived feature inputs and JSON lineage, without decoding inputs."""
    return _bindings(early.bindings())


def _years(manifest, annual):
    start = sum(rows for year, rows in manifest["year_rows"].items() if year < "year=2019")
    _need(start == SOURCE_START, "EXPECTED_SOURCE_START")
    result = {}
    for year, rows in YEAR_ROWS.items():
        key = f"year={year}"
        time = manifest["year_time_bounds"][key]
        _need(manifest["year_rows"][key] == annual[str(year)]["rows"] == annual[str(year)]["ready"] == rows,
              "PRIOR_YEAR_CENSUS")
        result[str(year)] = {
            "rows": rows, "source_row_start": start, "source_row_stop_exclusive": start + rows,
            "first_issue_ns": raw_owner.ns(time["time_min_utc"]) + features.BAR_NS,
            "last_issue_ns": raw_owner.ns(time["time_max_utc"]) + features.BAR_NS,
        }
        start += rows
    _need(start == SOURCE_STOP, "EXPECTED_SOURCE_STOP")
    return result


def _prepare(inputs, metadata):
    history = early.bindings()
    expected_inputs, expected_metadata, _ = _bindings(history)
    _need(inputs == expected_inputs and metadata == expected_metadata, "EXACT_BOUND_INPUTS")
    prepared = early.inspect(history)
    manifest_ref = prepared["source_binding"]["native_m5_manifest"]
    manifest = raw_owner.source_manifest(manifest_ref)
    years = _years(manifest, cache.read(early.QUALIFICATION)["annual"])

    plan, result, terminal = map(cache.read, (active.OVERLAY_PLAN, active.OVERLAY_RESULT, active.OVERLAY_TERMINAL))
    snapshot = cache.read(active.FEATURE_SNAPSHOT)
    surfaces = snapshot["surfaces_metadata"]
    report = result["report"]
    _need(result["plan"] == terminal["plan"] == active.OVERLAY_PLAN
          and terminal["result"] == active.OVERLAY_RESULT and terminal["claim"] == result["claim"]
          and (terminal["status"], terminal["exit_code"], terminal["remaining_invocations"]) == ("COMPLETE", 0, 0)
          and result["status"] == "COMPLETE_TECHNICAL_ONLY_CACHE" and result["training_updates"] == 0
          and plan["TEST_used"] is result["TEST_used"] is False
          and report["snapshot"] == active.FEATURE_SNAPSHOT and report["normalization"] == NORMALIZATION
          and report["archive"] == snapshot["archive"] == active.FEATURE_ARCHIVE
          and snapshot["reload_all_arrays_dtype_shape_equal_nan_and_bytes_sha256"] is True,
          "ACTIVE_FEATURE_ANCESTOR")
    old_snapshot = cache.read(early.SNAPSHOT)
    old_surfaces = old_snapshot["surfaces_metadata"]
    _need(set(snapshot["arrays"]) == set(old_snapshot["arrays"]) == ARRAYS
          and surfaces["provider_contract"] == features.native_m5_feature_provider_contract(technical_only=True)
          and surfaces["registry_contract_sha256"] == old_surfaces["registry_contract_sha256"]
          and surfaces["squeeze_binding"] == old_surfaces["squeeze_binding"]
          and surfaces["parameter_available_ns"] == old_surfaces["parameter_available_ns"] < early.PARTITION_BOUNDS[0]
          and manifest_ref == surfaces["source_binding"]["native_m5_manifest"], "SHARED_FEATURE_PARAMETERS")
    norm = normalization_owner.require_native_m5_input_normalization_contract(cache.read(NORMALIZATION))
    _need(norm["source_axes_sha256"] == surfaces["axes"]["contract_sha256"]
          and norm["feature_provider_contract_sha256"] == surfaces["provider_contract"]["contract_sha256"]
          and norm["native_m5_manifest"] == manifest_ref and norm["fit_population"] == report["fit_population"]
          and norm["fit_population"]["issue_rows"] == 354_550, "FROZEN_NORMALIZATION_POPULATION")
    overlap = cache.read(active.CACHE_RESULT)["report"]["overlap_parity"]
    _need(overlap["reference_snapshot"] == early.SNAPSHOT and overlap["reference_archive"] == early.ARCHIVE
          and overlap["array_count"] == 27 and set(overlap["arrays"]) == ARRAYS
          and overlap["original_full_bar_axis_is_exact_prefix"] is True
          and overlap["exact_dtype_shape_bytes_and_global_owner_clocks"] is True
          and overlap["reference_issues"] == 265_807 and overlap["shared_local_rows"] == 265_902
          and overlap["overlap_last_issue_ns"] < prepared["axes"]["issue_end_ns"] < norm["fit_population"]["cutoff_ns"],
          "BOUND_HISTORICAL_OVERLAP")
    for key in ARRAYS:
        header = snapshot["arrays"][key]
        _need(0 < overlap["arrays"][key]["shape"][0] <= header["shape"][0], "ACTIVE_PREFIX_SIZE:" + key)
    proof = {
        "rows": SOURCE_STOP - SOURCE_START, "year_bounds": years, "source_manifest": manifest_ref,
        "expected_source_rows_sha256": SOURCE_SHA, "historical_snapshot": early.SNAPSHOT,
        "active_snapshot": active.FEATURE_SNAPSHOT, "original_overlap": active.CACHE_RESULT,
        "frozen_normalization": NORMALIZATION, "frozen_normalization_TRAIN_rows": norm["fit_population"]["issue_rows"],
        "expected_overlap_arrays": 27, "expected_overlap_rows": overlap["reference_issues"],
        "raw_parts": len(history["raw_inputs"]),
        "raw_row_groups": sum(len(part["row_groups"]) for part in prepared["feature_source_spec"]["parts"]),
    }
    return prepared, snapshot, overlap, proof


def preflight(inputs, metadata):
    """Authenticate the two feature lineages and candidate census before payload access."""
    return _prepare(inputs, metadata)[3]


def _validate_candidate_axis(issue, source, ready, expected):
    _need(issue.shape == source.shape == ready.shape == (expected["rows"],)
          and issue.size > 0 and issue.dtype == source.dtype == np.int64
          and ready.dtype == np.bool_ and np.all(np.diff(issue) > 0) and np.all(issue % features.BAR_NS == 0)
          and source[0] == expected["source_row_start"] and source[-1] + 1 == expected["source_row_stop_exclusive"]
          and np.all(np.diff(source) == 1) and issue[0] == expected["first_issue_ns"]
          and issue[-1] == expected["last_issue_ns"] and np.all(ready), "EXACT_READY_CANDIDATE_AXIS")


def _positions(axis, wanted, key):
    at = np.searchsorted(axis, wanted)
    _need(np.all(at < len(axis)) and np.array_equal(axis[at], wanted), "OVERLAP_ORDINALS:" + key)
    return at


def _compare_prefix(archive, header, key, rows, value, positions=None):
    """Compare exact original bytes within a prior TRAIN prefix, one small block at a time."""
    info = archive.getinfo(key + ".npy")
    _need(not info.is_dir() and not info.flag_bits & 1 and info.compress_type == zipfile.ZIP_DEFLATED,
          "ACTIVE_MEMBER_FORMAT:" + key)
    with archive.open(info) as member:
        version = np.lib.format.read_magic(member)
        _need(version in ((1, 0), (2, 0)), "ACTIVE_NPY_VERSION:" + key)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(member)
        row_bytes = math.prod(shape[1:]) * dtype.itemsize
        _need(not fortran and not dtype.hasobject and list(shape) == header["shape"]
              and dtype.str == header["dtype"] and dtype == value.dtype and shape[1:] == value.shape[1:]
              and info.file_size == member.tell() + shape[0] * row_bytes and 0 < rows <= shape[0]
              and (positions is None or len(positions) == rows), "ACTIVE_MEMBER_HEADER:" + key)
        digest = hashlib.sha256()
        for start in range(0, rows, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, rows)
            size = (stop - start) * row_bytes
            block = member.read(size)
            selected = value[start:stop] if positions is None else value[positions[start:stop]]
            _need(len(block) == size and block == np.ascontiguousarray(selected).tobytes(), "OVERLAP_BITS:" + key)
            digest.update(block)
    return {"rows": rows, "sha256": digest.hexdigest()}


def _archive_sha(stream):
    stream.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    stream.seek(0)
    return digest.hexdigest()


def _overlap(provider, snapshot, previous, binding):
    surfaces = provider.surfaces
    _need(surfaces["provider_contract"] == snapshot["surfaces_metadata"]["provider_contract"]
          and surfaces["field_lineage"] == snapshot["surfaces_metadata"]["field_lineage"],
          "PROJECTED_FIELD_ORDER_AND_LINEAGE")
    # The original five-year cache starts later and extends past the old cache.
    # Its shared issue, local and TF owner axes are archived prefix digests.
    expected = previous["arrays"]
    headers = snapshot["arrays"]
    compared, windows = {}, {}
    path = binding["path"]
    registered = raw_owner.stamp(path)
    with open(path, "rb") as stream, zipfile.ZipFile(stream) as archive:
        before = os.fstat(stream.fileno())
        _need(_archive_sha(stream) == binding["sha256"], "ACTIVE_ARCHIVE_IDENTITY")
        names = archive.namelist()
        _need(len(names) == 27 and set(names) == {key + ".npy" for key in ARRAYS}, "ACTIVE_ARRAY_INVENTORY")

        def compare(key, value, positions=None):
            rows = expected[key]["shape"][0]
            compared[key] = _compare_prefix(archive, headers[key], key, rows, value, positions)
            if key not in LOCAL_ARRAYS:
                _need(compared[key]["sha256"] == expected[key]["sha256"], "ORIGINAL_OVERLAP_BYTES:" + key)

        issue_rows = surfaces["retained_issue_rows"]
        common_issues = issue_rows[provider.issue_ns[issue_rows] >= snapshot["surfaces_metadata"]["axes"]["issue_start_ns"]]
        _need(len(common_issues) == previous["reference_issues"] and np.all(provider.input_ready[common_issues])
              and provider.issue_ns[common_issues[0]] == previous["overlap_first_issue_ns"]
              and provider.issue_ns[common_issues[-1]] == previous["overlap_last_issue_ns"], "EXACT_SHARED_ISSUES")
        local_rows = provider.retained_source_rows
        common_local = local_rows[local_rows >= common_issues[0] - features.MODEL_NATIVE_SEQ_LEN + 1]
        _need(len(common_local) == previous["shared_local_rows"] and common_local[-1] == common_issues[-1],
              "EXACT_SHARED_LOCAL_WINDOW")
        local_at = _positions(local_rows, common_local, "M5")
        compare("bar_start_ns", provider.bar_start_ns)
        compare("retained_source_rows", common_local)
        compare("retained_issue_rows", common_issues)
        for key in LOCAL_ARRAYS:
            compare(key, surfaces[key], local_at)

        for tf in features.TIMEFRAMES:
            frame = surfaces["multi_tf_sources"][tf]
            original = frame.attrs["owner_row_indices"]
            old_tails = provider.tf_tails[tf][common_issues]
            window = features.WINDOWS[tf]
            count = expected[f"tf_{tf}_owner_row_indices"]["shape"][0]
            # The shared older TF slice ends at its last retained owner row.
            first = len(original) - count
            _need(first >= 0 and old_tails[0] - window + 1 >= first and old_tails[-1] < len(original),
                  "EXACT_CLOSED_TF_SUPPORT:" + tf)
            positions = np.arange(first, len(original), dtype=np.int64)
            for key in TF_ARRAYS:
                compare(f"tf_{tf}_{key}", frame.attrs[key], positions)
            times = frame.attrs["ts_int64"][positions]
            active_tails = np.searchsorted(times, provider.issue_ns[common_issues]
                                           - int(features.htf.MULTI_TF_SHIFT[tf].value), side="right") - 1
            _need(np.array_equal(active_tails + first, old_tails), "IDENTICAL_CLOSED_TF_WINDOWS:" + tf)
            windows[tf] = {"rows_per_window": window, "closed_owner_rows_sha256": cache.digest(original[old_tails])}
        _need(_archive_sha(stream) == binding["sha256"], "ACTIVE_ARCHIVE_SHA_BOOKEND")
        after = os.fstat(stream.fileno())
    _need(len(compared) == 27 and registered == raw_owner.stamp(path)
          and (after.st_dev, after.st_ino) == (registered["device"], registered["inode"])
          and all(getattr(before, key) == getattr(after, key)
                  for key in ("st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns", "st_ctime_ns")),
          "ACTIVE_ARCHIVE_BOOKEND")
    ctx_fields = list(provider.profile["physical_field_names"]["ctx_cont"])
    d1_names = provider.profile["native_xau_d1_context_fields"]
    observed = np.isfinite(surfaces["ctx_cont"][np.ix_(local_at, [ctx_fields.index(name) for name in d1_names])])
    return {
        "array_count": len(compared), "arrays": compared, "input_ready_issues": len(common_issues),
        "shared_local_rows": len(common_local), "closed_timeframe_windows": windows,
        "native_XAU_D1_observed_rows": dict(zip(d1_names, observed.sum(axis=0).tolist(), strict=True)),
        "d1_masks_sha256": cache.digest(observed), "overlap_bits_exact": True,
    }


def _project_technical_history(prepared):
    """Recreate the exact qualified technical provider from the historical cache."""
    raw_inputs = prepared["bindings"]["raw_inputs"]
    _need(all(cache.ref(ref["path"]) == ref for ref in raw_inputs), "HISTORICAL_RAW_HASHES")
    frame = early.owner.read_feature_source(prepared)
    provider, projection = cache.project_technical_only_snapshot(
        prepared["snapshot"], native_m5=frame, source_binding=prepared["source_binding"], allow_legacy_cot=True)
    _need(np.array_equal(frame.index.asi8, provider.bar_start_ns), "AUTHENTICATED_SOURCE_CLOCK")
    del frame
    _need(all(cache.ref(ref["path"]) == ref for ref in raw_inputs), "HISTORICAL_RAW_BOOKENDS")
    return provider, projection


def qualify_frozen_training_prefix(inputs, metadata, *, issue, source, axis_result, original_binding):
    """Prove source compatibility for older TRAIN visits using the original fitted transform."""
    from gx1.audit.native_m5_first_hit_opportunity_frozen_eval_v1 import _qualify_provider_windows

    prepared, active_snapshot, _, provenance = _prepare(inputs, metadata)
    _validate_candidate_axis(issue, source, np.ones(len(issue), dtype=np.bool_), {
        "rows": provenance["rows"],
        "source_row_start": SOURCE_START,
        "source_row_stop_exclusive": SOURCE_STOP,
        "first_issue_ns": provenance["year_bounds"]["2019"]["first_issue_ns"],
        "last_issue_ns": provenance["year_bounds"]["2020"]["last_issue_ns"],
    })
    _need(axis_result["source_rows_sha256"] == cache.digest(source) == SOURCE_SHA
          and axis_result["issue_ns_sha256"] == cache.digest(issue)
          and axis_result["frozen_normalization"] == NORMALIZATION
          and axis_result["active_snapshot"] == active.FEATURE_SNAPSHOT
          and axis_result["historical_snapshot"] == early.SNAPSHOT
          and axis_result["overlap"]["overlap_bits_exact"] is True, "COMPLETED_EARLIER_INPUT_ANCESTRY")
    normalization = normalization_owner.require_native_m5_input_normalization_contract(cache.read(NORMALIZATION))
    binding = features.require_native_m5_input_binding(original_binding)
    old = active_snapshot["surfaces_metadata"]
    _need(binding["source_axes_sha256"] == normalization["source_axes_sha256"] == old["axes"]["contract_sha256"]
          and binding["input_normalization_sha256"] == normalization["contract_sha256"]
          and binding["feature_provider_contract_sha256"] == normalization["feature_provider_contract_sha256"]
          == old["provider_contract"]["contract_sha256"]
          and binding["execution_profile"] == old["provider_contract"]["execution_profile"],
          "ORIGINAL_FITTED_TRANSFORM_AND_MODEL_BINDING")
    provider, projection = _project_technical_history(prepared)
    surfaces = provider.surfaces
    _need(provider.source_axes_sha256 != binding["source_axes_sha256"]
          and surfaces["provider_contract"] == old["provider_contract"]
          and surfaces["source_binding"]["native_m5_manifest"] == normalization["native_m5_manifest"]
          and surfaces["field_lineage"] == old["field_lineage"]
          and surfaces["registry_contract_sha256"] == old["registry_contract_sha256"]
          and surfaces["squeeze_binding"] == old["squeeze_binding"]
          and surfaces["parameter_available_ns"] == old["parameter_available_ns"]
          and "macro_binding" not in surfaces, "EXACT_EARLY_NATIVE_PROFILE_AND_LINEAGE")
    domains = _qualify_provider_windows(provider, issue, source, normalization)
    domains.pop("all_registered_June_issues_preserved")
    witnesses = {}
    for label, rows in (("initial_B96", source[:96]), ("tail_B29", source[-29:])):
        packet = provider.gather(rows, max_rows=len(rows))
        _need(len(packet) == 9, "NINE_RAW_MODEL_INPUTS")
        witnesses[label] = {"source_rows_sha256": cache.digest(rows), "inputs": {
            key: {"shape": list(value.shape), "dtype": value.dtype.str, "sha256": cache.digest(value)}
            for key, value in packet.items()}}
        del packet
    return provider, {"earlier_source_axes_sha256": provider.source_axes_sha256,
                      "original_model_binding": binding, "frozen_normalization": NORMALIZATION,
                      "historical_projection": projection, "qualified_windows_and_domains": domains,
                      "boundary_packets": witnesses, "fit_calls": 0, "model_forwards": 0,
                      "retrospective_TRAIN_only": True}


def measure(inputs, metadata):
    """Qualify exact earlier input axes and technical bits; return JSON-compatible evidence."""
    prepared, snapshot, previous, proof = _prepare(inputs, metadata)
    provider, projection = _project_technical_history(prepared)
    years = {}
    edges = (early.PARTITION_BOUNDS[0], early.PARTITION_BOUNDS[1], early.PARTITION_BOUNDS[-1])
    for (year, expected), (lower, upper) in zip(proof["year_bounds"].items(), zip(edges, edges[1:]), strict=True):
        left, right = np.searchsorted(provider.issue_ns, (lower, upper))
        source = provider.source_row[left:right]
        issue = provider.issue_ns[left:right]
        ready = provider.input_ready[left:right]
        _validate_candidate_axis(issue, source, ready, expected)
        years[year] = {**expected, "input_ready_rows": int(ready.sum()),
                       "issue_ns_sha256": cache.digest(issue), "source_rows_sha256": cache.digest(source)}
    source = provider.source_row[SOURCE_START:SOURCE_STOP]
    _need(cache.digest(source) == SOURCE_SHA, "EARLIER_SOURCE_ROWS_SHA")
    return {
        **proof, "years": years, "input_ready_rows": sum(year["input_ready_rows"] for year in years.values()),
        "issue_ns_sha256": cache.digest(provider.issue_ns[SOURCE_START:SOURCE_STOP]), "source_rows_sha256": SOURCE_SHA,
        "local_window_rows": features.MODEL_NATIVE_SEQ_LEN, "timeframe_window_rows": dict(features.WINDOWS),
        "technical_projection": projection, "overlap": _overlap(provider, snapshot, previous, inputs["active_feature_archive"]),
        "target_rows_read": 0, "dev_rows_used": 0, "test_data_used": False,
        "normalization_fits": 0, "fit_calls": 0, "model_calls": 0, "optimizer_updates": 0,
    }
