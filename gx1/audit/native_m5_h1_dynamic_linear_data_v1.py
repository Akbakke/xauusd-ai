"""Authenticated raw snapshot and H1 dynamic-state view for the CPU control."""

import hashlib
from pathlib import Path

RUNS = Path("/home/andre2/GX1_RUNS")
EVIDENCE = RUNS / "GX1_DIRECTION_LOW_ADVERSE_20261203_001"
DATA = EVIDENCE / "M5_DIRECTION_FULL_DAY_DATA_20261210_001"
CACHE = RUNS / "NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001"
FIT_START_NS = 1609459200000000000
FIT_END_NS = 1767225600000000000
SOURCE_END_NS = 1782864000000000000
ROWS = 354550
TIMEFRAMES = ("M5", "M15", "H1", "H4", "D1")
HORIZON_MINUTES = 60
HORIZON_NS = HORIZON_MINUTES * 60 * 1_000_000_000
FUTURE = ("state_activity", "state_activity_known", "state_direction_known", "state_up")
CURRENT = ("current_activity", "current_activity_known", "current_direction_known", "current_up")


def _ref(path, sha256):
    return {"path": str(path), "sha256": sha256}


def input_refs():
    """Exact, previously qualified data and feature ancestors. No payload opens."""
    return {
        "aux0_plan": _ref(EVIDENCE / "M5_PRICE_FACT_AUX0_SCI_20261212_005_PLAN.json",
                          "dea379be18d3044a637505a8d09793c49eb46b189051d6566bf36c454df6cc1e"),
        "data_plan": _ref(DATA.with_name(DATA.name + "_PLAN.json"),
                          "2c66175b283a7ab8dd03a344457c9831ad328617cbb7238795e5d382f457963c"),
        "data_result": _ref(DATA / "RESULT.json",
                            "ff7488513feccd02c6f1248c0647f6bf2dc9d3203e4a83d8ea761816de3558d4"),
        "data_terminal": _ref(DATA / "TERMINAL.json",
                              "89e45f75b265d3cb04d94080bf84bc3a44c02b70146bab385e6a2dd50363b54b"),
        "direction_path_target_arrays": _ref(DATA / "DIRECTION_PATH_TARGETS.npz",
                                            "d384f8af5f14fa2a3985efe664d06b1744b745eb84499fa2ca0a58709946cf57"),
        "direction_path_target_certificate": _ref(DATA / "DIRECTION_PATH_TARGET_CERTIFICATE.json",
                                                 "e9c6074be8b3fb5cbbaf5c8755b613dc5d8ea03826fcd6afd4f5b988bb1a8d64"),
        "direction_path_task_contract": _ref(DATA / "DIRECTION_PATH_TASK_CONTRACT.json",
                                            "cd3a2db6946a521c6791d12f2ed380f204fbb6159d5f7b3e272b2a41d2dff865"),
        "feature_snapshot": _ref(CACHE / "FEATURE_INPUTS.json",
                                 "a01de76521d9c831302ff3f2509815fadc8f90448b1f997732307caa7ac1088c"),
        "feature_archive": _ref(CACHE / "FEATURE_INPUTS.npz",
                                "5630e2d383f26dc90e4cab1aed56947b143968ddc09f5b9eb8fa61c7bbb5b58b"),
    }


def _require(ok, reason):
    if not ok:
        raise ValueError("H1_DYNAMIC_LINEAR_DATA_" + reason)


def validate_input_metadata(refs):
    """Authenticate matching completed DATA and exact inputs, opening JSON only."""
    from gx1.audit.native_m5_price_path_research_v1 import read

    _require(refs == input_refs(), "PINNED_INPUT_REFERENCES")
    aux = read(refs["aux0_plan"])
    data = read(refs["data_plan"])
    result = read(refs["data_result"])
    terminal = read(refs["data_terminal"])
    cert = read(refs["direction_path_target_certificate"])
    task = read(refs["direction_path_task_contract"])
    snapshot = read(refs["feature_snapshot"])
    _require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
             and terminal["plan"] == result["plan"] == refs["data_plan"]
             and terminal["result"] == refs["data_result"] and terminal["claim"] == result["claim"]
             and result["complete"] and result["data_qualified"] and result["model_ready"]
             and result["fullstate_reused_without_rebuild"] and result["all_input_bookends"]
             and terminal["test_data_used"] is result["test_data_used"] is False
             and result["training_performed"] is False, "COMPLETED_DATA_CHAIN")
    for key in ("direction_path_target_arrays", "direction_path_target_certificate", "direction_path_task_contract"):
        _require(result["outputs"][key] == aux["inputs"][key] == refs[key], "EXACT_TARGET_BINDING:" + key)
    for key in ("feature_snapshot", "feature_archive"):
        _require(aux["inputs"][key] == refs[key], "EXACT_FEATURE_BINDING:" + key)
    target_contract = task["target_contract"]
    _require(cert["target_contract"] == target_contract
             and cert["array_headers"] == task["array_headers"]
             and cert["target_arrays"] == refs["direction_path_target_arrays"]
             and cert["source_manifest"] == data["inputs"]["native_manifest"] == aux["inputs"]["native_manifest"]
             and cert["TEST_rows"] == 0 and cert["M1_used"] is False
             and cert["future_target_metadata_as_forward_input"] is False
             and cert["rows"] == task["rows"] == ROWS
             and cert["lower_ns"] == task["lower_ns"] == FIT_START_NS
             and cert["fit_cutoff_ns"] == task["fit_cutoff_ns"] == FIT_END_NS
             and cert["issue_ns_sha256"] == task["issue_ns_sha256"]
             and cert["source_rows_sha256"] == task["source_rows_sha256"]
             and tuple(target_contract["timeframes"]) == TIMEFRAMES
             and target_contract["state_horizon_minutes"] == list(range(5, 1441, 5)), "H1_DYNAMIC_TARGET_CONTRACT")
    source = snapshot["surfaces_metadata"]["source_binding"]
    _require(snapshot["archive"] == refs["feature_archive"]
             and source["native_m5_manifest"] == cert["source_manifest"]
             and source["source_spec"]["cutoff_ns"] == SOURCE_END_NS
             and snapshot["surfaces_metadata"]["parameter_available_ns"] < FIT_START_NS,
             "PRE_TEST_FEATURE_SOURCE_AND_CALIBRATION")
    return cert, snapshot


def _digest(a):
    import numpy as np

    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def _target_view(ref, cert):
    import numpy as np
    from gx1.audit.native_m5_price_path_research_v1 import ref as file_ref
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner

    _require(cert["target_contract"] == target_owner.direction_path_target_contract(), "CANONICAL_TARGET_OWNER")
    _require(file_ref(ref["path"]) == ref, "TARGET_PAYLOAD_SHA")
    tf = TIMEFRAMES.index("H1")
    lead = cert["target_contract"]["state_horizon_minutes"].index(HORIZON_MINUTES)
    headers = cert["array_headers"]
    columns = {}
    with np.load(ref["path"], allow_pickle=False) as archive:
        _require(set(archive.files) == set(headers) == set(target_owner.DIRECTION_PATH_ARRAY_DTYPES),
                 "TARGET_ARCHIVE_MEMBER_SET")
        for key in ("issue_ns", "source_rows", "endpoint_source_rows", *FUTURE, *CURRENT):
            array = archive[key]
            hdr = headers[key]
            _require(list(array.shape) == hdr["shape"] and array.dtype.str == hdr["dtype"]
                     and _digest(array) == hdr["sha256"], "TARGET_ARRAY:" + key)
            if key in FUTURE:
                sliced = array[:, tf, lead]
            elif key in CURRENT:
                sliced = array[:, tf]
            elif key == "endpoint_source_rows":
                sliced = array[:, lead]
            else:
                sliced = array
            columns[key] = sliced.copy()
            del sliced, array
    _require(_digest(columns["issue_ns"]) == cert["issue_ns_sha256"]
             and _digest(columns["source_rows"]) == cert["source_rows_sha256"], "TARGET_AXIS_SHA")
    return columns


def _snapshot_matrix(provider, rows):
    import numpy as np
    from gx1.contracts.entry_model_native_signal_v1 import MODEL_NATIVE_CTX_CAT_DOMAINS
    from gx1.features import htf_features as htf

    fields = provider.profile["physical_field_names"]
    _require(list(fields["ctx_cat"]) == list(MODEL_NATIVE_CTX_CAT_DOMAINS), "DECLARED_NOMINAL_DOMAINS")
    blocks = [
        ["signal:" + name for name in fields["signal"]],
        ["ctx_cont:" + name for name in fields["ctx_cont"]],
        [f"ctx_cat:{name}={level}" for name in fields["ctx_cat"]
         for level in MODEL_NATIVE_CTX_CAT_DOMAINS[name]],
        *[[f"{tf}:" + name for name in fields["mtf"]] for tf in TIMEFRAMES],
    ]
    names = [name for block in blocks for name in block]
    _require(len(names) == 1620 and len(set(names)) == len(names), "EXACT_NATIVE_SNAPSHOT_LAYOUT")
    matrix = np.empty((len(rows), len(names)), dtype=np.float32)
    boundaries = np.cumsum([0, *map(len, blocks)])
    positions = provider._feature_positions(rows)
    for start in range(0, len(rows), 4096):
        use = slice(start, start + 4096)
        index = positions[use]
        view = matrix[use]
        view[:, :boundaries[1]] = provider.surfaces["signal"][index]
        view[:, boundaries[1]:boundaries[2]] = provider.surfaces["ctx_cont"][index]
        categories = provider.surfaces["ctx_cat"][index]
        offset = int(boundaries[2])
        for j, field in enumerate(fields["ctx_cat"]):
            domain = np.asarray(MODEL_NATIVE_CTX_CAT_DOMAINS[field])
            one_hot = categories[:, j, None] == domain
            _require((one_hot.sum(axis=1) == 1).all(), "DECLARED_CATEGORY_VALUE")
            view[:, offset:offset + len(domain)] = one_hot
            offset += len(domain)
        for k, tf in enumerate(TIMEFRAMES, start=3):
            selected = provider.tf_tails[tf][rows[use]]
            _require((selected >= 0).all()
                     and (provider.tf_times[tf][selected] + int(htf.MULTI_TF_SHIFT[tf].value)
                          <= provider.issue_ns[rows[use]]).all(), "TF_LAST_SIMPLE_ASOF:" + tf)
            view[:, boundaries[k]:boundaries[k + 1]] = provider.tf_values[tf][selected]
        _require(np.isfinite(view).all(), "FINITE_RAW_SNAPSHOT")
    return matrix, names


def load_data(refs):
    """Return same-clock raw inputs and masked H1 state truth at lead 60.

    The caller owns whole-fold scaling and fitting. This view consumes latest
    values from the same local/context and five causal native feature streams.
    It never materializes overlapping native-model input sequences.
    """
    import numpy as np
    from gx1.audit.build_native_m5_ta_feature_cache_v1 import load_snapshot
    from gx1.audit.native_m5_price_path_research_v1 import ref

    cert, snapshot = validate_input_metadata(refs)
    columns = _target_view(refs["direction_path_target_arrays"], cert)
    issue, rows = columns["issue_ns"], columns["source_rows"]
    provider = load_snapshot(refs["feature_snapshot"])
    _require(len(issue) == ROWS and issue.dtype == rows.dtype == np.int64
             and FIT_START_NS <= issue[0] < issue[-1] < FIT_END_NS
             and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0)
             and 0 <= rows[0] < rows[-1] < len(provider.issue_ns)
             and np.array_equal(provider.issue_ns[rows], issue)
             and np.array_equal(provider.source_row[rows], rows)
             and provider.input_ready[rows].all(), "EXACT_CAUSAL_READY_PROVIDER_JOIN")
    future = columns["endpoint_source_rows"]
    retained = future >= 0
    _require((future >= -1).all() and (future[retained] < len(provider.issue_ns)).all()
             and np.array_equal(provider.issue_ns[future[retained]], issue[retained] + HORIZON_NS)
             and (issue[retained] + HORIZON_NS < FIT_END_NS).all()
             and not (columns["state_activity_known"] & ~retained).any()
             and not (columns["state_direction_known"] & ~retained).any()
             and not (columns["state_up"] & ~columns["state_direction_known"]).any()
             and not (columns["current_up"] & ~columns["current_direction_known"]).any(),
             "EXACT_KNOWN_H1_TARGET_MATURITY_AND_IDENTITY")
    matrix, names = _snapshot_matrix(provider, rows)
    _require(ref(refs["direction_path_target_arrays"]["path"]) == refs["direction_path_target_arrays"],
             "TARGET_PAYLOAD_BOOKEND")
    return {"X": matrix, **columns, "evidence": {
        "rows": ROWS, "timeframe": "H1", "lead_minutes": HORIZON_MINUTES,
        "fit_population_parent_end_exclusive_ns": FIT_END_NS,
        "issue_ns_sha256": cert["issue_ns_sha256"], "source_rows_sha256": cert["source_rows_sha256"],
        "feature_snapshot": refs["feature_snapshot"], "feature_columns": names, "feature_width": len(names),
        "source_buffer_cutoff_exclusive_ns": snapshot["surfaces_metadata"]["source_binding"]["source_spec"]["cutoff_ns"],
        "input_view": "raw latest local and context observations plus last legally closed bar per native timeframe",
        "normalization_before_split": False, "future_target_fields_as_features": False, "TEST_rows": 0,
    }}
