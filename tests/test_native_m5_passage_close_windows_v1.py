"""Synthetic checks of calendar support and hindsight-only label comparisons."""

import copy
import math

import numpy as np
import pytest

from gx1.audit import native_m5_passage_close_windows_v1 as job


def data():
    return {
        str(y): dict(pairs=[[[1, 9], [6, 4]], [[2, 8], [8, 2]]])
        for y in range(2021, 2025)
    }


def test_frozen_rates_ignore_current_year_and_match_direct_log_and_brier():
    annual = data()
    r = job.rates(annual)
    np.testing.assert_allclose(r[0], [[0.65, 0.65], [0.5, 0.5]])
    np.testing.assert_allclose(r[1], [[0.9, 0.4], [0.8, 0.2]])
    pairs = [[[3, 4], [4, 0]], [[0, 5], [6, 7]]]
    annual["2024"]["pairs"] = pairs
    assert np.array_equal(job.rates(annual), r)
    result = job.losses(pairs, r)
    for mode in range(2):
        for side in range(2):
            items = [
                (outcome, r[mode, side, idx])
                for idx, counts in enumerate(pairs[side])
                for outcome, n in enumerate(counts)
                for _ in range(n)
            ]
            brier = sum((y - p) ** 2 for y, p in items) / len(items)
            nll = -sum(math.log(p if y else 1 - p) for y, p in items) / len(items)
            assert result["brier"][mode][side] == pytest.approx(brier, abs=1e-15)
            assert result["log_loss"][mode][side] == pytest.approx(nll, abs=1e-15)
    with pytest.raises(ValueError, match="WINDOW_LOSS"):
        job.losses(np.zeros((2, 2, 2), int), r)


def example():
    states = np.array([1, 2, 5, 6, 3, 0, 7, 8, 1, 2, 4, 1, 4] * 2)
    close = np.array([1, 2, 2, 1, 1, 2, 4, 4, 2, 1, 0, 3, 5] * 2)
    axis = dict(
        control=np.take(job.ordered.opposite.PROJECT, states),
        source_rows=np.arange(len(close)),
        last=np.array([1, -1, 1, -1, -1, 1, 1, -1, 0, 2, 1, 1, 1] * 2),
        sequence=np.array([1.0] * 12 + [np.nan] + [1.0] * 12 + [np.nan]),
        compact=np.array(
            [1.0, -1.0, 0.0, -1.0, 0.0, 1.0, -1.0, 1.0, 2.0, -1.0, 1.0, 1.0, np.nan] * 2
        ),
    )
    return axis, close, states


def test_month_replay_preserves_partial_labels_ties_and_price_gaps():
    args = example()
    p = job.rates(data())
    mask = np.arange(len(args[1])) < 13
    first = job.window(*args, mask, p)
    job.validate(first, p)
    assert first["agree"] == 2 and first["pairs"] == [
        [[0, 1], [1, 0]],
        [[0, 1], [1, 0]],
    ]
    assert first["available"][3][1] == first["available"][0][2] == 1
    assert first["available"][1][3] == first["available"][4][0] == 1
    assert first["available"][1][4] == first["available"][2][4] == 1
    assert [first[k]["n"] for k in job.PANELS] == [7, 6, 4, 4]
    assert first["paired_first"]["forecasts"]["compact"]["ties"] == 1
    assert first["zero_last"] == first["missing_last"] == first["no_forecast"] == 1
    second = job.window(*args, ~mask, p)
    both = job.window(*args, mask | ~mask, p)
    job.reconcile(both, [first, second])
    wrong = copy.deepcopy(first)
    wrong["pairs"][0][0].reverse()
    wrong["path_losses"] = job.losses(wrong["pairs"], p)
    with pytest.raises(ValueError, match="WINDOW_LABELS"):
        job.validate(wrong, p)
    with pytest.raises(ValueError, match="WINDOW_TOTALS"):
        job.reconcile(both, [first, wrong])
    first["terminal"]["forecasts"]["compact"]["correct"] += 1
    with pytest.raises(ValueError, match="WINDOW_SCORES"):
        job.reconcile(both, [first, second])
