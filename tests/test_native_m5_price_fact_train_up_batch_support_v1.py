"""Synthetic support on the native chronological TRAIN B96 optimizer groups."""

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_train_up_batch_support_v1 as work
from gx1.contracts.native_m5_price_fact_targets_v1 import TICK_NS


LEADS = (5, 15, 60, 240, 1440)
CLASSES = ("DOWN", "EXACT_ZERO", "UP", "UNKNOWN")


@pytest.fixture
def truth():
    # Each tuple gives DOWN, EXACT_ZERO, UP and UNKNOWN rows, in that order.
    counts_by_lead = (
        ((94, 1, 0, 1), (20, 3, 70, 3), (7, 2, 10, 3)),
        ((0, 0, 95, 1), (0, 96, 0, 0), (0, 0, 0, 22)),
        ((0, 60, 0, 36), (0, 0, 96, 0), (22, 0, 0, 0)),
        ((96, 0, 0, 0), (0, 0, 96, 0), (22, 0, 0, 0)),
        ((0, 1, 0, 95), (90, 0, 0, 6), (1, 0, 1, 20)),
    )
    net = np.column_stack([
        np.concatenate([np.repeat([-2., 0., 3., np.nan], counts) for counts in groups])
        for groups in counts_by_lead
    ])
    start = np.datetime64("2024-12-31T18:40", "ns").astype(np.int64)
    issue = start + np.arange(len(net), dtype=np.int64) * TICK_NS
    # A year changes mid-batch and a source-clock gap occurs inside batch two.
    # Neither is an optimizer-step boundary.
    issue[135:] += 3 * 288 * TICK_NS
    return net, np.isfinite(net), issue


def test_exact_b96_and_tail_support_is_measured_on_optimizer_groups(truth):
    report = work.analyze(*truth, LEADS)
    assert (report["rows"], report["batch_rows"], report["batches"], report["tail_rows"]) == (214, 96, 3, 22)
    assert report["lead_minutes"] == list(LEADS)
    assert report["fit_calls"] == report["optimizer_updates"] == 0 and report["test_data_used"] is False
    assert set(report["leads"]) == {str(lead) for lead in LEADS}

    short = report["leads"]["5"]
    assert tuple(short[key] for key in CLASSES) == (121, 6, 80, 7)
    assert (short["batches_mixed"], short["batches_down_only"], short["batches_up_only"]) == (2, 1, 0)
    assert short["known"] == 207 and short["known_nonzero"] == 201
    assert short["rows_known_nonzero_in_mixed"] == 107
    assert short["within_batch_pairs"] == 1470
    assert short["pooled_pairs"] == 9680 and short["pooled_pairs_in_mixed"] == 2160

    empty_sides = report["leads"]["15"]
    assert empty_sides["batches_up_only"] == empty_sides["batches_only_exact_zero"] == 1
    assert empty_sides["batches_only_unknown"] == 1 and empty_sides["batches_mixed"] == 0
    assert report["leads"]["60"]["batches_zero_and_unknown"] == 1

    medium = report["leads"]["240"]
    assert (medium["batches_mixed"], medium["batches_down_only"], medium["batches_up_only"]) == (0, 2, 1)
    assert medium["rows_known_nonzero_in_mixed"] == medium["within_batch_pairs"] == 0
    assert medium["pooled_pairs"] == 11_328

    long = report["leads"]["1440"]
    assert tuple(long[key] for key in CLASSES) == (91, 1, 1, 121)
    assert long["rows_known_nonzero_in_mixed"] == 2
    assert long["within_batch_pairs"] == 1 and long["pooled_pairs"] == 91
    tail_summary = report["tail"]
    assert (tail_summary["rows"], tail_summary["batch_index"], tail_summary["batch_start_year"]) == (22, 2, "2025")
    assert tail_summary["first_issue_ns"] == truth[2][192] and tail_summary["last_issue_ns"] == truth[2][-1]
    tail = tail_summary["leads"]["1440"]
    assert tuple(tail[key] for key in CLASSES) == (1, 0, 1, 20)
    assert tail["batches_mixed"] == tail["within_batch_pairs"] == tail["pooled_pairs"] == 1

    years = report["by_year"]
    assert set(years) == {"2024", "2025"}
    first, second = (years[year]["leads"]["5"] for year in ("2024", "2025"))
    assert (years["2024"]["rows"], years["2024"]["batches"]) == (96, 1)
    assert (years["2025"]["rows"], years["2025"]["batches"]) == (118, 2)
    assert tuple(first[key] for key in CLASSES) == (94, 1, 0, 1)
    assert (first["batches_mixed"], first["pooled_pairs"]) == (0, 0)
    assert tuple(second[key] for key in CLASSES) == (27, 5, 80, 6)
    assert (second["batches_mixed"], second["within_batch_pairs"], second["pooled_pairs"]) == (2, 1470, 2160)


@pytest.mark.parametrize("fault", ["duplicate", "reversed", "off_grid", "after_train", "wrong_shape", "shuffled_leads"])
def test_incompatible_train_clocks_and_axes_fail_closed(truth, fault):
    net, known, issue = truth
    leads = LEADS
    if fault == "duplicate":
        issue[24] = issue[23]
    elif fault == "reversed":
        issue[[23, 24]] = issue[[24, 23]]
    elif fault == "off_grid":
        issue[23] += 1
    elif fault == "after_train":
        issue[-1] = np.datetime64("2026-01-01T00:00", "ns").astype(np.int64)
    elif fault == "wrong_shape":
        known = known[:, :-1]
    else:
        leads = LEADS[::-1]
    reason = {"wrong_shape": "LABELS", "shuffled_leads": "LEADS"}.get(fault, "TRAIN_CLOCK")
    with pytest.raises(ValueError, match=f"TRAIN_UP_BATCH_SUPPORT_{reason}"):
        work.analyze(net, known, issue, leads)


def test_earliest_full_mixed_batch_is_selected_before_later_full_batch_or_tail():
    net = np.ones((96 * 3 + 22, 5), dtype=np.float64)
    net[[96, 192, 288]] = -1.0
    first = int(np.datetime64("2025-01-03", "ns").astype(np.int64))
    issue = first + np.arange(len(net), dtype=np.int64) * 300_000_000_000
    from gx1.audit import native_m5_price_fact_train_up_batch_support_v1 as support

    report = support.analyze(net, np.ones_like(net, dtype=np.bool_), issue, (5, 15, 60, 240, 1440))
    selected = report["earliest_full_mixed_all_leads"]
    assert selected["batch_index"] == 1 and selected["rows"] == 96
    assert all(cell["DOWN"] == 1 and cell["UP"] == 95 for cell in selected["leads"].values())
