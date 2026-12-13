"""Read-only census of D1 QUIET support on the existing native TRAIN truth."""

from pathlib import Path

import numpy as np
import pandas as pd

from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as campaign
from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as h1_data
from gx1.audit.native_m5_price_path_research_v1 import read, ref
from gx1.contracts import market_state_native_m5_targets_v1 as target
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask

EVIDENCE = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")
DYNAMIC = EVIDENCE / "M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001"
D1 = h1_data.TIMEFRAMES.index("D1")
LEAD_NS = 1440 * campaign.MINUTE_NS
BARS = LEAD_NS // target.TICK_NS
STATE_FIELDS = ("close_ns", "source_rows", "first_missing_before_ns", "continuity", "window_complete",
                "local_range", "threshold", "activity", "activity_known", "direction", "direction_known")


def d1_support_inputs():
    return {
        "direction_data_plan": {
            "path": str(EVIDENCE / "M5_DIRECTION_FULL_DAY_DATA_20261210_001_PLAN.json"),
            "sha256": "2c66175b283a7ab8dd03a344457c9831ad328617cbb7238795e5d382f457963c",
        },
        "state_certificate": {
            "path": str(DYNAMIC / "DYNAMIC_TARGET_CERTIFICATE.json"),
            "sha256": "f57869c13577fc26e5646a8a5655784a7736d73eb553ea3477e52c45fe188c15",
        },
        "state_tape": {
            "path": str(DYNAMIC / "DYNAMIC_STATE_TAPE.npz"),
            "sha256": "3de54482725ac5654731c6977867198ede9c2d5ebd4f76688881f6e94a2a6185",
        },
    }


def _require(condition, reason):
    if not condition:
        raise ValueError("D1_QUIET_SUPPORT_" + reason)


def validate_d1_support_inputs(refs):
    """Read only the immutable plan and certificate, without array payloads."""
    _require(refs == d1_support_inputs(), "PINNED_INPUTS")
    plan, cert = read(refs["direction_data_plan"]), read(refs["state_certificate"])
    parents = plan["inputs"]
    identity = cert["state_source_identity"]
    _require(parents["state_certificate"] == refs["state_certificate"]
             and parents["state_tape"] == cert["state_tape"]["arrays"] == refs["state_tape"]
             and parents["native_manifest"] == cert["source_manifest"] == identity["source_ref"]
             and parents["raw_tape"] == cert["raw_tape"]
             and plan["TEST_authorized"] is plan["TEST_read_allowed"] is plan["M1_used"] is False
             and cert["M1_used"] is cert["new_state_ATR_and_target_projection_after_TRAIN_cutoff"] is False
             and cert["TEST_rows"] == 0
             and cert["fit_cutoff_ns"] == cert["numeric_TRAIN_use_cutoff_ns"] == identity["cutoff_ns"] == h1_data.FIT_END_NS
             and cert["target_contract"] == target.dynamic_transition_contract()
             and identity["rows"] == 1180579,
             "EXACT_PRETEST_STATE_LINEAGE")
    return cert


def score_windows_for_years():
    bounds = {}
    for year in campaign.YEARS:
        start = int(np.datetime64(f"{year}-01-01", "ns").astype(np.int64))
        end = int(np.datetime64(f"{year + 1}-01-01", "ns").astype(np.int64))
        bounds[str(year)] = (start, end - LEAD_NS)
    return bounds


def _read_d1(path, cert):
    headers = cert["state_tape"]["array_headers"]
    rows = cert["state_source_identity"]["rows"]
    domain = {}
    with np.load(path, allow_pickle=False) as archive:
        _require(set(archive.files) == set(headers), "MEMBER_INVENTORY")
        for key in STATE_FIELDS:
            value = archive[key]
            head = headers[key]
            _require(value.dtype.str == head["dtype"] and list(value.shape) == head["shape"]
                     and len(value) == rows and h1_data._digest(value) == head["sha256"], "MEMBER:" + key)
            domain[key] = (value[:, D1] if value.ndim == 2 else value).copy()
            del value
    return domain


def _calendar(d):
    clock = d["close_ns"]
    prior_close = clock[:-1]
    current_close = clock[1:]
    missing = d["first_missing_before_ns"]
    new = missing[1:] >= 0
    known_closure = scheduled_weekly_closure_mask(missing[1:][new])
    _require(missing[0] == -1 and not d["continuity"][0]
             and np.array_equal(d["continuity"][1:], ~new)
             and not np.any(known_closure)
             and np.all((missing[1:][new] >= prior_close[new]) & (missing[1:][new] < current_close[new] - target.TICK_NS)),
             "AUTHENTIC_MISSING_EXPECTED_OPEN_SLOT")
    source_bar_ordinal = np.arange(len(clock))
    gap_ordinal = np.maximum.accumulate(np.where(missing >= 0, source_bar_ordinal, 0))
    linked_rows = source_bar_ordinal - gap_ordinal + 1
    _require(np.array_equal(d["window_complete"], linked_rows >= BARS), "CANONICAL_D1_COMPLETE_WINDOW")
    latest_missing = missing[gap_ordinal]
    return linked_rows, latest_missing


def _lookup(axis, points):
    pos = np.searchsorted(axis, points)
    safe = np.minimum(pos, len(axis) - 1)
    return (pos < len(axis)) & (axis[safe] == points), safe


def _calendar_counts(starts):
    if not len(starts):
        return {}
    local = pd.DatetimeIndex(pd.to_datetime(starts, utc=True)).tz_convert("America/New_York")
    minutes = local.strftime("%H:%M").to_numpy()
    times, counts = np.unique(minutes, return_counts=True)
    return {str(k): int(v) for k, v in zip(times, counts)}


def _certify_target(a, d, cert):
    clock, source = (d[key] for key in ("close_ns", "source_rows"))
    identity = cert["state_source_identity"]
    _require(clock.dtype == source.dtype == np.dtype("int64") and np.all(clock % target.TICK_NS == 0)
             and np.all(np.diff(clock) > 0) and np.all(np.diff(source) == 1)
             and len(clock) == identity["rows"] and clock[-1] < h1_data.FIT_END_NS
             and h1_data._digest(clock) == identity["issue_ns_sha256"]
             and h1_data._digest(source) == identity["source_rows_sha256"], "EXACT_STATE_SOURCE_AXES")
    issue = a["issue_ns"]
    _require(len(issue) == cert["rows"] and h1_data.FIT_START_NS <= issue[0] < issue[-1] < h1_data.FIT_END_NS
             and h1_data._digest(issue) == cert["issue_ns_sha256"]
             and h1_data._digest(a["source_rows"]) == cert["source_rows_sha256"], "EXACT_FIVE_TF_TRAIN_AXES")
    present, pos = _lookup(clock, issue)
    _require(present.all() and np.array_equal(source[pos], a["source_rows"]), "EXACT_CURRENT_D1_AXIS_JOIN")
    endpoint_present, endpoint = _lookup(clock, issue + LEAD_NS)
    _require(np.array_equal(a["endpoint_source_rows"][:, D1], np.where(endpoint_present, source[endpoint], -1)),
             "EXACT_D1_ENDPOINT_SOURCE_ROW")
    for name, measured in (("activity", d["activity"]), ("activity_known", d["activity_known"]),
                           ("up", d["direction"] == 1), ("direction_known", d["direction_known"])):
        _require(np.array_equal(a["current_" + name][:, D1], measured[pos])
                 and np.array_equal(a["state_" + name][:, D1], measured[endpoint] & endpoint_present),
                 "CANONICAL_CURRENT_AND_ENDPOINT_LABELS:" + name)
    return endpoint_present, endpoint


def _truth(d):
    complete = d["window_complete"]
    local, threshold = d["local_range"], d["threshold"]
    _require(np.isfinite(local).all() and np.all(local >= 0)
             and (np.isnan(threshold) | (np.isfinite(threshold) & (threshold > 0))).all(),
             "NATIVE_RANGE_AND_THRESHOLD_DOMAIN")
    valid_threshold = np.isfinite(threshold)
    positive = local > 0
    at_least_threshold = valid_threshold & positive & (local >= threshold)
    below_threshold = valid_threshold & positive & (local < threshold)
    quiet = complete & (~positive | below_threshold)
    _require(np.array_equal(d["activity"], at_least_threshold)
             and np.array_equal(d["activity_known"], quiet | at_least_threshold), "EXACT_D1_ACTIVITY_LAW")
    mutually_exclusive = {
        "complete_quiet_zero": complete & ~positive,
        "complete_quiet_positive_below_valid_threshold": complete & below_threshold,
        "complete_active_at_or_above_threshold": complete & at_least_threshold,
        "complete_unknown_positive_without_valid_threshold": complete & positive & ~valid_threshold,
        "incomplete_zero_unknown": ~complete & ~positive,
        "incomplete_positive_below_valid_threshold_unknown": ~complete & below_threshold,
        "incomplete_active_at_or_above_threshold": ~complete & at_least_threshold,
        "incomplete_positive_without_valid_threshold_unknown": ~complete & positive & ~valid_threshold,
    }
    _require(np.all(np.stack(tuple(mutually_exclusive.values())).sum(axis=0) == 1), "EXHAUSTIVE_D1_RANGE_CLASSES")
    return quiet, mutually_exclusive


def _reverse_quiet(clock, issue, quiet, windows, lower, upper):
    t = clock[quiet & (clock >= lower) & (clock < upper)]
    possible = t - LEAD_NS
    on_source, _ = _lookup(clock, possible)
    on_issues, _ = _lookup(issue, possible)
    _require(not np.any(on_issues & ~on_source), "REVERSE_ISSUE_IS_SOURCE_OBSERVATION")
    match = {}
    within_any = np.zeros(len(t), dtype=bool)
    for key, (start, stop) in windows.items():
        inside = (possible >= start) & (possible < stop)
        within_any |= inside
        match[key] = {
            "eligible_origin_clock": int(inside.sum()),
            "matched_issue": int(np.count_nonzero(inside & on_issues)),
            "origin_missing_in_exact_observations": int(np.count_nonzero(inside & ~on_source)),
            "observed_origin_outside_selected_issue_axis": int(np.count_nonzero(inside & on_source & ~on_issues)),
        }
    inside_missing = within_any & ~on_source
    closed = int(np.count_nonzero(scheduled_weekly_closure_mask(possible[inside_missing] - target.TICK_NS)))
    return {
        "observed_current_quiet_endpoints": len(t),
        "matched_earlier_issue_in_common_score_folds": int(np.count_nonzero(within_any & on_issues)),
        "exact_origin_absent_in_score_folds": int(inside_missing.sum()),
        "absent_origin_manifest_weekly_closed": closed,
        "absent_origin_expected_open": int(inside_missing.sum()) - closed,
        "exact_origin_observed_outside_issue_axis_in_score_folds": int(np.count_nonzero(within_any & on_source & ~on_issues)),
        "origin_timestamp_outside_common_score_folds": int(np.count_nonzero(~within_any)),
        "outside_fold_but_origin_observed_in_source": int(np.count_nonzero(~within_any & on_source)),
        "outside_fold_and_origin_absent": int(np.count_nonzero(~within_any & ~on_source)),
        "by_origin_score_year": match,
    }


def analyze_d1_quiet_support(refs, cert, a, score_windows=None):
    """Produce observed support counts with exact forward and reverse endpoint joins."""
    if score_windows is None:
        score_windows = score_windows_for_years()
    _require({str(k): tuple(v) for k, v in score_windows.items()} == score_windows_for_years(),
             "EXACT_COMMON_D1_MATURITY_WINDOWS")
    score_windows = score_windows_for_years()
    blob = refs["state_tape"]
    _require(refs == d1_support_inputs() and cert["state_tape"]["arrays"] == blob
             and ref(blob["path"]) == blob, "PAYLOAD_SHA_OPEN")
    d = _read_d1(Path(blob["path"]), cert)
    endpoint_present, endpoint = _certify_target(a, d, cert)
    bars, latest_missing = _calendar(d)
    quiet, causes = _truth(d)
    issue, clock = a["issue_ns"], d["close_ns"]
    per_year = {}
    for year, (lower, upper) in score_windows.items():
        score = (issue >= lower) & (issue < upper)
        reached = endpoint[score & endpoint_present]
        absent = score & ~endpoint_present
        truth_counts = {key: int(np.count_nonzero(mask[reached])) for key, mask in causes.items()}
        known = d["activity_known"][reached]
        incomplete = ~d["window_complete"][reached]
        affected = reached[incomplete]
        expected_start = issue[absent] + LEAD_NS - target.TICK_NS
        scheduled_closed = int(np.count_nonzero(scheduled_weekly_closure_mask(expected_start)))
        missing_slots = latest_missing[affected]
        actually_missing = missing_slots >= 0
        _require(sum(truth_counts.values()) == len(reached)
                 and len(reached) + int(absent.sum()) == int(score.sum())
                 and bool(affected.size == np.count_nonzero(actually_missing)),
                 "SCORE_EXHAUSTION_AND_SOURCE_GAP_LINEAGE")
        per_year[year] = {
            "score_rows": int(score.sum()),
            "exact_D1_endpoint_observed": len(reached),
            "exact_D1_endpoint_absent": int(absent.sum()),
            "absent_endpoint_manifest_weekly_closed": scheduled_closed,
            "absent_endpoint_expected_open": int(absent.sum()) - scheduled_closed,
            "observed_endpoint_complete_D1_window": int(np.count_nonzero(~incomplete)),
            "observed_endpoint_incomplete_D1_window": len(affected),
            "maximum_observed_bars_since_latest_unexcused_gap_at_endpoint": int(bars[reached].max()) if len(reached) else None,
            "observed_endpoint_activity_known": int(known.sum()),
            "observed_endpoint_activity_UNKNOWN": len(reached) - int(known.sum()),
            "observed_endpoint_activity_QUIET": int(np.count_nonzero(quiet[reached])),
            "by_exclusive_observed_endpoint_reason": truth_counts,
            "endpoints_incomplete_by_latest_expected_open_missing_start_NY_time": _calendar_counts(missing_slots),
            "unique_latest_expected_open_missing_starts": int(len(np.unique(missing_slots))),
        }
    reverse = _reverse_quiet(clock, issue, quiet, score_windows, h1_data.FIT_START_NS, h1_data.FIT_END_NS)
    _require(all(year_stats["observed_endpoint_activity_QUIET"] == reverse["by_origin_score_year"][year]["matched_issue"]
                 for year, year_stats in per_year.items()), "FORWARD_REVERSE_QUIET_MATCH")
    history = _reverse_quiet(clock, issue, quiet, score_windows, int(clock[0]), h1_data.FIT_END_NS)
    _require(ref(blob["path"]) == blob, "PAYLOAD_SHA_CLOSE")
    return {
        "status": "MEASURED_CANONICAL_D1_QUIET_SUPPORT",
        "state_tape": blob,
        "expected_open_gap_rule": "Only manifest weekly closure excludes a missing expected M5 bar; all reported other missing slots remain unexcused",
        "source_day_duration_minutes": LEAD_NS // campaign.MINUTE_NS,
        "required_observed_bars_since_unexcused_gap": BARS,
        "by_score_year": per_year,
        "reverse_quiet_2021_through_2025": reverse,
        "reverse_quiet_whole_bound_state_history": history,
        "model_fits": 0,
        "test_data_used": False,
    }
