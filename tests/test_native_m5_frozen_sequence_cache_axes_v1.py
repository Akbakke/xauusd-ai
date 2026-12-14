from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_frozen_sequence_cache_axes_v1 as owner


def test_provider_clock_keeps_only_exact_donor_disjoint_and_mature_issues(monkeypatch):
    digest = owner.links.data._digest
    purge = owner.links.PURGE_NS
    historical = np.asarray([
        owner.donor.ORIGINAL_CUTOFF - 1,
        owner.donor.ORIGINAL_CUTOFF,
        owner.links._axis(2023)[0] - purge,
        owner.links._axis(2023)[0],
        owner.links._axis(2024)[0] - purge,
        owner.links._axis(2024)[0],
        owner.links._axis(2025)[0] - purge,
        owner.links._axis(2025)[0],
        owner.later.LOWER_NS - purge - 1,
        owner.later.LOWER_NS - purge,
    ], dtype=np.int64)
    development = np.asarray([
        edge - purge + offset for edge in owner.later.MONTH_EDGES[1:] for offset in (-1, 0)
    ], dtype=np.int64)
    issue = np.concatenate((historical, development, [owner.later.UPPER_NS]))
    rows = np.arange(len(issue), dtype=np.int64)
    historical_rows, later_rows = rows[:len(historical)], rows[len(historical):-1]
    expected_historical = historical_rows[[1, 2, 3, 4, 5, 7, 8]]
    expected_later = later_rows[::2]
    monkeypatch.setattr(owner, "COHORT_ROWS", {"HISTORY": 7, "LATER": 5})
    monkeypatch.setattr(owner, "HISTORY_2023_FIRST_ROW", 2)

    ready = np.zeros(len(issue), dtype=np.bool_)
    ready[expected_historical] = ready[expected_later] = True
    axis_metadata = {"test": "synthetic"}
    provider = SimpleNamespace(surfaces={"axes": axis_metadata, "retained_issue_rows": rows},
                               issue_ns=issue, source_row=rows, input_ready=ready)
    folds = {}
    for year, fit_rows, score_rows in ((2023, 2, 1), (2024, 4, 1), (2025, 6, 2)):
        start, stop = owner.links._axis(year)
        folds[str(year)] = {"fit_end_exclusive_ns": start - purge,
                           "score_start_ns": start, "score_end_exclusive_ns": stop - purge,
                           "fit_rows": fit_rows, "score_rows": score_rows}
    coverage = {"candidate_rows": len(development), "first_issue_ns": development[0],
                "last_issue_ns": development[-1], "issue_ns_sha256": digest(development),
                "source_rows_sha256": digest(later_rows),
                "score_mature_sha256": digest(np.tile([True, False], 5)),
                "by_score_month": {
                    f"2026-{month:02d}": {"start_ns": owner.later.MONTH_EDGES[month - 1],
                                          "end_exclusive_ns": owner.later.MONTH_EDGES[month],
                                          "candidate_rows": 2, "mature_score_rows": 1}
                    for month in range(1, 6)
                }}
    prepared = {"certificate": {"lower_ns": historical[0], "fit_cutoff_ns": owner.later.LOWER_NS,
                                "rows": len(historical), "issue_ns_sha256": digest(historical),
                                "source_rows_sha256": digest(historical_rows)},
                "snapshot_axes": axis_metadata, "folds": folds, "later_coverage": coverage,
                "donor_score_axes": {"issue_ns": {"sha256": digest(historical[1:3])},
                                     "source_rows": {"sha256": digest(historical_rows[1:3])}}}
    result = owner.axes(provider, prepared)
    for key, expected in (("HISTORY", expected_historical), ("LATER", expected_later)):
        np.testing.assert_array_equal(result[key]["source_rows"], expected)
        np.testing.assert_array_equal(result[key]["issue_ns"], issue[expected])
        assert all(not array.flags.writeable for array in result[key].values())

    coverage["score_mature_sha256"] = digest(np.tile([False, True], 5))
    with pytest.raises(ValueError, match="ARCHIVED_LATER_MATURITY_MASK"):
        owner.axes(provider, prepared)
