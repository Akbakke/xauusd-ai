"""Label-free, clock-bound cohort axes for frozen native representation capture."""

import numpy as np

from gx1.audit import native_m5_five_tf_direction_links_v1 as links
from gx1.audit import native_m5_frozen_sequence_probe_v1 as donor
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later

SOURCES = (
    "gx1/audit/native_m5_frozen_sequence_cache_axes_v1.py",
    "tests/test_native_m5_frozen_sequence_cache_axes_v1.py",
    links.MODULE,
    "gx1/audit/native_m5_frozen_sequence_probe_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_data_v1.py",
    later.MODULE,
)
COHORT_ROWS = {"HISTORY": 283165, "LATER": 28335}
HISTORY_2023_FIRST_ROW = 70881


def _need(condition, detail):
    if not condition:
        raise ValueError("FROZEN_NATIVE_SEQUENCE_CACHE_AXES_" + detail)


def bindings():
    """Pin the existing feature clock and prior score scopes, without payload I/O."""
    return {
        "rolling": links.data.input_refs(),
        "later": later.later_inputs(),
        "donor_result": donor.ORIGINAL_REFS["result"],
        "historical_result": later.FIVE_RESULT,
        "historical_terminal": later.FIVE_TERMINAL,
        "later_result": later.REVIEW_PARENT_RESULT,
        "later_terminal": later.REVIEW_PARENT_TERMINAL,
    }


def _completed(bound, role):
    result = links.host.read(bound[f"{role}_result"])
    terminal = links.host.read(bound[f"{role}_terminal"])
    _need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["test_data_used"] is result["test_data_used"] is False
          and terminal["source_unchanged"] is result["source_unchanged"] is True
          and terminal["claim"] == result["claim"] and terminal["plan"] == result["plan"]
          and terminal["result"] == bound[f"{role}_result"], "COMPLETED_" + role.upper())
    return result


def prepare(bound):
    """Authenticate read-only evidence metadata without opening label archives."""
    _need(bound == bindings(), "PINNED_AXIS_METADATA")
    certificate, snapshot = links.data.validate_input_metadata(bound["rolling"])
    later_metadata = later.validate_later_inputs(bound["later"])
    snapshot_axes = snapshot["surfaces_metadata"]["axes"]
    _need(snapshot_axes == later_metadata["snapshot_axes"]
          and donor.ORIGINAL_CUTOFF == links._axis(2021)[1]
          and certificate["lower_ns"] < donor.ORIGINAL_CUTOFF < certificate["fit_cutoff_ns"] == later.LOWER_NS
          < later.UPPER_NS < links.data.SOURCE_END_NS, "SAME_PRETEST_CLOCK")

    donor_score = donor.host.read(bound["donor_result"])["SCORE_predictions"]
    donor_axes = {key: donor_score["array_headers"][key] for key in ("issue_ns", "source_rows")}
    _need(donor_score["population_role"] == "SCORE" and donor_score["rows"] == HISTORY_2023_FIRST_ROW
          and all(axis["shape"] == [HISTORY_2023_FIRST_ROW] and axis["dtype"] == "<i8" for axis in donor_axes.values()),
          "ARCHIVED_DONOR_SCORE_AXIS_HEADERS")

    historical = _completed(bound, "historical")["scores"]
    latest = _completed(bound, "later")
    coverage, later_score = latest["data_coverage"], latest["scores"]
    purge_minutes = links.PURGE_NS // links.baseline.MINUTE_NS
    _need(historical["target_leads_minutes"] == later_score["target_leads_minutes"]
          == coverage["native_query_leads_minutes"] == links.LEADS
          and historical["maturity_purge_minutes"] == later_score["common_monthly_maturity_purge_minutes"]
          == coverage["common_maturity_purge_minutes"] == purge_minutes
          and later_score["date_start_ns"] == later.LOWER_NS
          and later_score["date_end_exclusive_ns"] == coverage["state_observation_cutoff_exclusive_ns"] == later.UPPER_NS
          and coverage["raw_tape"] == bound["later"]["raw_tape"]
          and coverage["candidate_rows"] == later_score["input_rows"] == later.CANDIDATE_ROWS
          and coverage["test_data_used"] is later_score["test_data_used"] is False
          and coverage["historical_project_DEV_previously_used"] is True
          and later_score["fit_calls"] == 0 and later_score["score_rows"] == COHORT_ROWS["LATER"],
          "ARCHIVED_ROLLING_SCOPE")

    folds = historical["folds"]
    _need(set(folds) == {str(year) for year in links.baseline.YEARS}, "DECLARED_HISTORICAL_FOLDS")
    for year in links.baseline.YEARS:
        start, stop = links._axis(year)
        fold = folds[str(year)]
        _need(fold["fit_end_exclusive_ns"] == start - links.PURGE_NS and fold["score_start_ns"] == start
              and fold["score_end_exclusive_ns"] == stop - links.PURGE_NS, "FOLD_CLOCK:" + str(year))
    _need(later_score["frozen_fit_fold"] == str(links.baseline.YEARS[-1])
          and later_score["frozen_fit_end_exclusive_ns"] == folds[later_score["frozen_fit_fold"]]["fit_end_exclusive_ns"],
          "FROZEN_VINTAGE")
    return {"certificate": certificate, "snapshot_axes": snapshot_axes,
            "folds": folds, "later_coverage": coverage, "donor_score_axes": donor_axes}


def _history_union(issue, folds):
    """Keep only donor-disjoint fit issues and every intact historical score row."""
    eligible_fit = issue >= donor.ORIGINAL_CUTOFF
    selected = np.zeros(len(issue), dtype=np.bool_)
    for year, fold in folds.items():
        fit = issue < fold["fit_end_exclusive_ns"]
        score = (issue >= fold["score_start_ns"]) & (issue < fold["score_end_exclusive_ns"])
        _need(int(fit.sum()) == fold["fit_rows"] and int(score.sum()) == fold["score_rows"]
              and np.all(eligible_fit[score]), "ARCHIVED_FOLD_AXIS:" + year)
        selected |= (fit & eligible_fit) | score
    _need(int(selected.sum()) == COHORT_ROWS["HISTORY"], "EXACT_HISTORICAL_UNION")
    return selected


def _later_mature(issue, rows, coverage):
    digest = links.data._digest
    _need(0 < len(issue) == coverage["candidate_rows"] and int(issue[0]) == coverage["first_issue_ns"]
          and int(issue[-1]) == coverage["last_issue_ns"]
          and digest(issue) == coverage["issue_ns_sha256"] and digest(rows) == coverage["source_rows_sha256"],
          "ARCHIVED_LATER_AXIS")
    months, mature = later._monthly_maturity(issue, links.PURGE_NS)
    _need(int(mature.sum()) == COHORT_ROWS["LATER"]
          and digest(mature) == coverage["score_mature_sha256"], "ARCHIVED_LATER_MATURITY_MASK")
    for month in range(1, 6):
        entry = coverage["by_score_month"][f"2026-{month:02d}"]
        in_month = months == month
        _need(entry["start_ns"] == later.MONTH_EDGES[month - 1] and entry["end_exclusive_ns"] == later.MONTH_EDGES[month]
              and int(in_month.sum()) == entry["candidate_rows"]
              and int(np.count_nonzero(in_month & mature)) == entry["mature_score_rows"], "ARCHIVED_MONTH_COUNTS")
    return mature


def axes(provider, prepared):
    """Select two immutable issue/source axes from the authenticated feature provider."""
    cert = prepared["certificate"]
    _need(provider.surfaces["axes"] == prepared["snapshot_axes"], "EXACT_PROVIDER_SNAPSHOT")
    rows = provider.surfaces["retained_issue_rows"]
    issue = provider.issue_ns[rows]
    _need(rows.dtype == issue.dtype == np.int64 and rows.ndim == 1 and len(rows) > 0
          and np.all(np.diff(rows) > 0) and np.all(np.diff(issue) > 0)
          and np.array_equal(provider.source_row[rows], rows)
          and cert["lower_ns"] <= issue[0] < issue[-1] < links.data.SOURCE_END_NS, "RETAINED_PROVIDER_AXIS")

    historical = (issue >= cert["lower_ns"]) & (issue < cert["fit_cutoff_ns"])
    hist_rows, hist_issue = rows[historical], issue[historical]
    digest = links.data._digest
    _need(len(hist_rows) == cert["rows"] and digest(hist_issue) == cert["issue_ns_sha256"]
          and digest(hist_rows) == cert["source_rows_sha256"], "CERTIFIED_HISTORICAL_AXIS")
    keep = _history_union(hist_issue, prepared["folds"])

    development = (issue >= later.LOWER_NS) & (issue < later.UPPER_NS)
    dev_rows, dev_issue = rows[development], issue[development]
    mature = _later_mature(dev_issue, dev_rows, prepared["later_coverage"])

    result = {
        "HISTORY": {"issue_ns": hist_issue[keep], "source_rows": hist_rows[keep]},
        "LATER": {"issue_ns": dev_issue[mature], "source_rows": dev_rows[mature]},
    }
    history = result["HISTORY"]
    start_2023 = prepared["folds"]["2023"]["score_start_ns"]
    seam = int(np.searchsorted(history["issue_ns"], start_2023))
    _need(seam == HISTORY_2023_FIRST_ROW and all(
          digest(history[key][:seam]) == header["sha256"] for key, header in prepared["donor_score_axes"].items()),
          "EXACT_DONOR_SCORE_PREFIX_AND_2023_SEAM")
    _need(history["issue_ns"][-1] < result["LATER"]["issue_ns"][0]
          and all(provider.input_ready[cohort["source_rows"]].all() for cohort in result.values()),
          "DISJOINT_READY_CAPTURE_AXES")
    for cohort in result.values():
        for array in cohort.values():
            array.flags.writeable = False
    return result
