"""Cohort-matched, no-fit comparison of bound provider-HLC and rolling D1 truth."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as campaign
from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as h1_data
from gx1.audit.native_m5_price_path_research_v1 import read, ref
from gx1.contracts.native_future_state_provider_hlc_v1 import (
    D1_ORIGIN_NS,
    require_all_tf_provider_hlc_state_contract,
)

RUNS = Path("/home/andre2/GX1_RUNS")
TRAIN = RUNS / "NATIVE_ALL_TF_PROVIDER_HLC_TARGET_QUALIFICATION_20261125_001"
DEV = RUNS / "GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_001/DEVELOPMENT_VAL"
SCORE = RUNS / "NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_RESUME_20261129_012/EPOCH005_VAL.json"
D1 = h1_data.TIMEFRAMES.index("D1")
CLASSES = ("QUIET", "DOWN", "UP", "ACTIVE_SIDE_UNKNOWN", "ACTIVITY_UNKNOWN")
FIELDS = ("issue_ns", "target_start_ns", "validity_ns", "mature", "activity_known", "activity",
          "side_known", "side_up", "provider_hlc_observed", "state_window_complete")


def _pin(path, sha):
    return {"path": str(path), "sha256": sha}


def provider_d1_inputs():
    return {
        "TRAIN": {
            "dataset": _pin(TRAIN / "FUTURE_STATE_HLC_DATASET001.json",
                            "a2090061047f9befcca7befcf645aa9084e51cd2922b66836db2014efcba089d"),
            "arrays": _pin(TRAIN / "FUTURE_STATE_HLC_TARGETS001.npz",
                           "16928433b769b53935a5ca6ad5a04e7d903063f6f01b1c0f8736f8ec7af3fcee"),
            "certificate": _pin(TRAIN / "ALL_TF_PROVIDER_HLC_CERTIFICATE001.json",
                                "5d2df9f7ade9e29cd8dca17bb1d9b1ed7dd5ec88b6adc0c4a7bcb7153591bd2c"),
            "prior": _pin(TRAIN / "MATCHED_TRAIN_PRIOR001.json",
                          "d8119d79c58d9fc02ddc2b9365f5e4836558e09371f7fcad3037658a2b5ad050"),
        },
        "DEV": {
            "dataset": _pin(DEV / "DEVELOPMENT_VAL_MANIFEST.json",
                            "23bb52f27f0f89dd52b20e526e48b9fb1a86d97c1f21cd922439f6ce7eac3b17"),
            "arrays": _pin(DEV / "DEVELOPMENT_VAL_TARGETS.npz",
                           "6a43ddfa64cf1ee170a56cddb4ceedccfaec9721e35743673d8181a0e35f1a63"),
            "certificate": _pin(DEV / "VAL_PROVIDER_CERTIFICATE.json",
                                "013d6d39f26fed63d1fde0c8f39e62fa27d8aaf75dbcb6ce6c6a3dc563379234"),
            "truth_review": _pin(DEV / "DEVELOPMENT_VAL_TRUTH_REVIEW.json",
                                 "efc3426029e928941c3cf73cb66d505194d9c44158784972eba1963b75ad4029"),
            "archived_model_score": _pin(SCORE,
                                         "a714905173cf4125714db61af5790da7b599c3a1f7a6cd2c360a1556a457d6ee"),
        },
    }


def _require(condition, message):
    if not condition:
        raise ValueError("D1_PROVIDER_SUPPORT_" + message)


def validate_provider_d1_inputs(refs, role):
    """Bind existing metadata without opening any model or targets."""
    _require(refs == provider_d1_inputs()[role], "EXACT_PINNED_INPUTS")
    docs = {key: read(pin) for key, pin in refs.items() if key != "arrays"}
    dataset, cert = docs["dataset"], docs["certificate"]
    if role == "TRAIN":
        spec = require_all_tf_provider_hlc_state_contract(dataset["contract"])
        issue_sha = dataset["TRAIN_issue_ns_sha256"]
        low, upper = h1_data.FIT_START_NS, h1_data.FIT_END_NS
        rows = h1_data.ROWS
        cert_ref = dataset["target_observation_certificate_ref"]
        prior = docs["prior"]
        activity, side = (prior["per_task"][kind]["D1"] for kind in ("activity", "side"))
        expected = (activity["class_counts"][0], side["class_counts"][0], side["class_counts"][1],
                    activity["class_counts"][1] - side["count"], rows - activity["count"])
        _require(dataset["cutoff_ns"] == cert["fold_upper_ns"] == upper
                 and cert["issue_ns_sha256"] == prior["fit_population"]["issue_ns_sha256"] == issue_sha
                 and prior["target_contract_sha256"] == spec["contract_sha256"]
                 and prior["fit_population"]["issue_rows"] == rows and dataset["model_input"] is False,
                 "CERTIFIED_TRAIN_TARGET")
    else:
        spec = require_all_tf_provider_hlc_state_contract(dataset["metadata"]["target_contract"])
        review, prior_score = docs["truth_review"], docs["archived_model_score"]
        activity, side = (prior_score[key]["per_TF"]["D1"]
                          for key in ("activity_metrics", "conditional_side_metrics"))
        issue_sha = dataset["VAL_issue_ns_sha256"]
        low, upper = h1_data.FIT_END_NS, h1_data.SOURCE_END_NS
        rows = 34934
        cert_ref = dataset["certificate"]
        expected = (activity["true_FLAT"], side["true_DOWN"], side["true_UP"],
                    activity["true_ACTIVE"] - side["known_count"], rows - activity["known_count"])
        _require(dataset["status"] == "COMPLETE_DEVELOPMENT_VAL_MATERIALIZATION"
                 and dataset["target_arrays"] == refs["arrays"]
                 and dataset["truth_review"] == refs["truth_review"]
                 and dataset["rows"] == review["rows"] == prior_score["rows"] == cert["issue_rows"] == rows
                 and dataset["TEST_rows"] == review["TEST_rows"] == 0 and prior_score["TEST_used"] is False
                 and cert["no_TEST_or_new_provider_requests"] is True
                 and cert["lower_ns"] == low and cert["upper_ns"] == upper
                 and cert["issue_ns_sha256"] == issue_sha == review["issue_ns_sha256"]
                 and dataset["VAL_source_rows_sha256"] == review["source_rows_sha256"]
                 and review["activity_known_by_TF"]["D1"] == activity["known_count"]
                 and review["certified_side_by_TF"]["D1"] == side["known_count"],
                 "CERTIFIED_REUSED_DEV_TARGET")
    _require(dataset["arrays"] == refs["arrays"] and {k: cert_ref[k] for k in ("path", "sha256")} == refs["certificate"]
             and cert["target_contract_sha256"] == cert_ref["target_contract_sha256"] == spec["contract_sha256"]
             and dataset["array_headers"]["issue_ns"] == {"dtype": "<i8", "shape": [rows], "sha256": issue_sha}
             and sum(expected) == rows, "EXACT_PROVIDER_TARGET_AXES_AND_SCOPE")
    return {"refs": refs, "array_headers": dataset["array_headers"], "rows": rows,
            "lower_ns": low, "upper_ns": upper, "issue_sha": issue_sha, "expected_counts": expected,
            "archived_score": {"activity": activity, "side": side} if role == "DEV" else None,
            "source_rows_sha": dataset.get("VAL_source_rows_sha256")}


def _state_labels(active, activity_known, up, side_known):
    _require(active.dtype == activity_known.dtype == up.dtype == side_known.dtype == np.bool_
             and compatible_shapes(active, activity_known, up, side_known)
             and not np.any(up & ~side_known), "STATE_OBSERVABILITY")
    labels = np.full(len(active), 4, dtype=np.int8)
    labels[activity_known & ~active] = 0
    labels[activity_known & active & ~side_known] = 3
    labels[activity_known & active & side_known & ~up] = 1
    labels[activity_known & active & side_known & up] = 2
    return labels


def compatible_shapes(*arrays):
    return all(a.shape == arrays[0].shape and a.ndim == 1 for a in arrays)


def _counts(rows):
    return dict(zip(CLASSES, np.bincount(rows, minlength=len(CLASSES)).tolist()))


def load_provider_d1(refs, role, metadata=None):
    if metadata is None:
        metadata = validate_provider_d1_inputs(refs, role)
    blob = refs["arrays"]
    _require(metadata["refs"] == refs == provider_d1_inputs()[role]
             and ref(blob["path"]) == blob, "ARCHIVE_SHA_BEFORE")
    headers = metadata["array_headers"]
    keys = (*FIELDS, "source_rows") if role == "DEV" else FIELDS
    columns = {}
    with np.load(blob["path"], allow_pickle=False) as archive:
        _require(set(archive.files) == set(headers), "EXACT_MEMBER_SET")
        for key in keys:
            v = archive[key]
            head = headers[key]
            _require(v.dtype.str == head["dtype"] and list(v.shape) == head["shape"]
                     and len(v) == metadata["rows"] and h1_data._digest(v) == head["sha256"],
                     "ARRAY_HEADER:" + key)
            columns[key] = (v[:, D1] if v.ndim == 2 else v).copy()
            del v
    issue, start, end = (columns[k] for k in ("issue_ns", "target_start_ns", "validity_ns"))
    valid = columns["mature"]
    _require(np.all(np.diff(issue) > 0) and metadata["lower_ns"] <= issue[0] < issue[-1] < metadata["upper_ns"]
             and h1_data._digest(issue) == metadata["issue_sha"]
             and np.all(start[valid] >= issue[valid])
             and np.all(start[valid] % campaign.DAY_NS == D1_ORIGIN_NS)
             and np.all(end[valid] == start[valid] + campaign.DAY_NS)
             and np.all(end[valid] < metadata["upper_ns"])
             and np.all(columns["provider_hlc_observed"] == valid)
             and not np.any(columns["activity_known"] & ~valid)
             and not np.any(columns["side_known"] & ~(columns["activity_known"] & columns["activity"])),
             "EXACT_PROVIDER_MATURE_FULLY_FUTURE_D1_BAR")
    if role == "DEV":
        _require(h1_data._digest(columns["source_rows"]) == metadata["source_rows_sha"], "DEV_SOURCE_AXIS")
    labels = _state_labels(*(columns[key] for key in ("activity", "activity_known", "side_up", "side_known")))
    _require(tuple(_counts(labels).values()) == metadata["expected_counts"]
             and ref(blob["path"]) == blob, "PHYSICAL_PROVIDER_COUNTS_AND_ARCHIVE_BOOKEND")
    return {**columns, "class": labels}


def provider_score_windows(role):
    if role == "TRAIN":
        first = tuple(str(y) for y in campaign.YEARS)
        pairs = ((s + "-01-01", str(int(s) + 1) + "-01-01") for s in first)
    else:
        first = tuple(f"2026-{m:02d}" for m in range(1, 6))
        pairs = ((s + "-01", f"2026-{i + 2:02d}-01") for i, s in enumerate(first))
    return {k: tuple(int(np.datetime64(f, "ns").astype(np.int64)) for f in pair)
            for k, pair in zip(first, pairs)}


def bind_provider_d1(role, arrays, provider):
    """Align source-qualified provider D1 targets to every canonical issue in the role."""
    _require(role in ("TRAIN", "DEV"), "EXACT_PAIRED_ROLE")
    if role == "TRAIN":
        axis = read(h1_data.input_refs()["direction_path_target_certificate"])
        lower, upper = h1_data.FIT_START_NS, h1_data.FIT_END_NS
        count = h1_data.ROWS
        _require(axis["rows"] == count and axis["lower_ns"] == lower
                 and axis["fit_cutoff_ns"] == upper and axis["TEST_rows"] == 0, "CERTIFIED_TRAIN_PAIR_AXIS")
    else:
        from gx1.audit import native_m5_h1_m5_later_dev_v1 as dev

        old = read(dev.REVIEW_PARENT_RESULT)
        axis = old["data_coverage"]
        lower, upper, count = dev.LOWER_NS, dev.UPPER_NS, dev.CANDIDATE_ROWS
        _require(old["test_data_used"] is False and axis["test_data_used"] is False
                 and axis["candidate_rows"] == count and axis["state_observation_cutoff_exclusive_ns"] == upper,
                 "CERTIFIED_DEV_PAIR_AXIS")

    issue, source_rows = (arrays[key] for key in ("issue_ns", "source_rows"))
    _require(issue.dtype == source_rows.dtype == np.int64 and issue.shape == source_rows.shape == (count,)
             and lower <= issue[0] < issue[-1] < upper and source_rows[0] >= 0
             and np.all(np.diff(issue) > 0) and np.all(np.diff(source_rows) > 0)
             and h1_data._digest(issue) == axis["issue_ns_sha256"]
             and h1_data._digest(source_rows) == axis["source_rows_sha256"], "EXACT_CANONICAL_PAIR_AXIS")
    observed_issues = provider["issue_ns"]
    _require(observed_issues.ndim == 1 and observed_issues.dtype == np.int64
             and np.all(np.diff(observed_issues) > 0)
             and all(provider[key].shape == observed_issues.shape for key in FIELDS),
             "EXACT_PROVIDER_ISSUE_LAYOUT")
    index = np.searchsorted(observed_issues, issue)
    _require(np.all(index < len(observed_issues)) and np.array_equal(observed_issues[index], issue)
             and (role != "TRAIN" or len(observed_issues) == count)
             and (role != "DEV" or np.array_equal(provider["source_rows"][index], source_rows)),
             "EXACT_PROVIDER_SEARCH_JOIN")
    result = {key: provider[key][index] for key in FIELDS}
    result.update(source_rows=source_rows.copy(), role=role, lower_ns=lower, upper_ns=upper)
    mature = result["mature"]
    start, end = result["target_start_ns"], result["validity_ns"]
    known, active = result["activity_known"], result["activity"]
    side, up = result["side_known"], result["side_up"]
    _require(start.dtype == end.dtype == np.int64
             and all(result[k].dtype == np.bool_ for k in FIELDS[3:])
             and np.array_equal(mature, result["provider_hlc_observed"])
             and np.all(start[mature] >= issue[mature])
             and np.all(start[mature] % campaign.DAY_NS == D1_ORIGIN_NS)
             and np.all(end[mature] == start[mature] + campaign.DAY_NS)
             and not np.any(known & ~mature) and not np.any(active & ~known)
             and not np.any(side & ~active) and not np.any(up & ~side),
             "EXACT_PAIRED_PROVIDER_LABEL_MASKS_AND_CLOCK")
    return result


def provider_fold_slice(issue, aligned_truth, lower_ns, upper_ns):
    """Keep matched issue indices while masking provider outcomes past the exact cutoff."""
    _require(type(lower_ns) is int and type(upper_ns) is int
             and aligned_truth["lower_ns"] <= lower_ns < upper_ns <= aligned_truth["upper_ns"]
             and np.array_equal(issue, aligned_truth["issue_ns"]), "EXACT_PROVIDER_PERIOD")
    rows = np.flatnonzero((issue >= lower_ns) & (issue + campaign.DAY_NS < upper_ns))
    result = {key: aligned_truth[key][rows] for key in (*FIELDS, "source_rows")}
    mature = result["mature"] & (result["validity_ns"] < upper_ns)
    result["mature"] = mature
    for key in ("activity_known", "activity", "side_known", "side_up",
                "provider_hlc_observed", "state_window_complete"):
        result[key] &= mature
    _require(np.all(result["validity_ns"][mature] >= result["issue_ns"][mature] + campaign.DAY_NS),
             "PROVIDER_VALIDITY_NEVER_BEFORE_ROLLING_ENDPOINT")
    return {"rows": rows, **result}


def compare_provider_d1(role, a, provider):
    """Compare outcome laws on exact same issue rows, without scoring either model."""
    issue = a["issue_ns"]
    ix = np.searchsorted(provider["issue_ns"], issue)
    _require(np.all(ix < len(provider["issue_ns"])) and np.array_equal(provider["issue_ns"][ix], issue)
             and (role != "DEV" or np.array_equal(provider["source_rows"][ix], a["source_rows"])),
             "EXACT_MATCHED_ISSUE_AXIS")
    rolling = _state_labels(*(a[key][:, D1] for key in (
        "state_activity", "state_activity_known", "state_up", "state_direction_known")))
    captured = {}
    for key, (start, stop) in provider_score_windows(role).items():
        take = (issue >= start) & (issue + campaign.DAY_NS < stop)
        _require("score_mature" not in a or np.all(a["score_mature"][take]), "COMMON_ROLLING_SCORE_MATURITY")
        ix_period = ix[take]
        alternative = provider["class"][ix_period].copy()
        provider_mature = provider["mature"][ix_period] & (provider["validity_ns"][ix_period] < stop)
        alternative[~provider_mature] = 4
        old = rolling[take]
        table = np.bincount(old * len(CLASSES) + alternative, minlength=len(CLASSES)**2).reshape(len(CLASSES), len(CLASSES))
        delta = provider["validity_ns"][ix_period][provider_mature] - (issue[take][provider_mature] + campaign.DAY_NS)
        _require(not np.any(delta < 0), "PROVIDER_WINDOW_NEVER_EARLIER_THAN_ROLLING_ENDPOINT")
        captured[key] = {
            "matched_issue_rows": int(take.sum()),
            "provider_bars_mature_inside_same_fold": int(provider_mature.sum()),
            "unique_mature_fully_future_provider_bars": int(len(np.unique(provider["target_start_ns"][ix_period][provider_mature]))),
            "provider_mature_distinct_endpoint_times": int(np.count_nonzero(delta != 0)),
            "provider_hlc_but_not_m5_timestamp_complete": int(np.count_nonzero(provider_mature & ~provider["state_window_complete"][ix_period])),
            "rolling_24h": _counts(old),
            "provider_fully_future_bar": _counts(alternative),
            "rows_rolling_cols_provider": table.tolist(),
            "among_both_known_active_sides_agree": int(table[1, 1] + table[2, 2]),
            "among_both_known_active_sides_disagree": int(table[1, 2] + table[2, 1]),
        }
    return {"role": role, "class_order": list(CLASSES), "by_score_period": captured,
            "target_meaning": "different rolling and next-fully-future D1 outcomes paired only at issue",
            "test_data_used": False, "forecasts_scored": 0, "model_fits": 0}
