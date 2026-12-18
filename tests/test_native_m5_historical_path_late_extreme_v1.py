"""No market input. Deterministic ranks and censoring checks."""

import numpy as np
import pytest

from gx1.audit import native_m5_historical_path_late_extreme_v1 as f


def test_same_pairs_ties_and_whole_week_omission():
    scores = np.array(
        [[3, 1], [2, 3], [0, 1], [4, 1], [1, 1], [2, 2], [10, 1], [9, 2]], float
    )
    pairs = np.arange(8).reshape(4, 2)
    labels = np.array([1, 0, 0, 1, 1, 0, 0, 0], bool)
    row, loo = f.paired(
        scores,
        labels,
        pairs,
        np.ones(8, bool),
        np.array([1, 0, 0, 1], bool),
        np.arange(8),
    )
    assert row["supported"] == 4 and row["discordant"] == 3 and row["tight_own"] == 1
    np.testing.assert_allclose(row["scores"], [2 / 3, 1 / 6])
    np.testing.assert_allclose(loo[:2], [[0.5, 0.25], [0.5, 0.25]])
    np.testing.assert_allclose(loo[4:6], [[1, 0.25], [1, 0.25]])
    np.testing.assert_allclose(loo[7], row["scores"])


def test_repeated_max_keeps_first_and_requires_canonical_count():
    y = np.ones((4, 2, 7), np.float32)
    y[1::2, 1, 1] = 2
    y[3, 0, 1] = np.nan
    m = np.isfinite(y[:, 0, 1])
    old = dict(late=1 / 3, late_peak_auc=1.0)
    seen, values = f.half(y, y, 1, 0, 1, old, m)
    np.testing.assert_equal(seen[m], [False, True, False])
    np.testing.assert_equal(values[m], [0, 1, 0])
    with pytest.raises(ValueError, match="CANONICAL"):
        f.half(y, y, 1, 0, 1, {**old, "late": 2 / 3}, m)


def test_two_halves_and_strict_width_comparator(monkeypatch):
    monday = int(np.datetime64("2025-01-06", "ns").astype(np.int64))
    issue = monday + np.arange(6) * 7 * 288 * f.frozen.BAR
    y = np.zeros((6, 4, 7), np.float32)
    y[::2, :, 1] = [1, 2, 3, 4]
    y[1::2, :, 4] = [1, 2, 3, 4]
    pack = dict(issue_ns=issue, current_sign=np.zeros(6), target_bps=y)
    old = dict(late=0.5, late_peak_auc=1.0)
    row = dict(both=6, epoch1=dict(up=old, down=old))
    monkeypatch.setattr(f.frozen, "H", 4)
    # Keep the seven-day key and calendar from the real clock for this four-lead fixture.
    monkeypatch.setattr(f.frozen, "match", lambda *args: np.arange(6).reshape(-1, 2))
    monkeypatch.setattr(f.frozen, "weeks", lambda *args: np.arange(6))
    summary = f.evaluate(
        pack,
        y,
        np.ones((6, 2)),
        dict(conditional=dict(pairs=3), timing=dict(by_lead=[row] * 4)),
        issue[-1] + 5 * f.frozen.BAR,
    )
    assert summary["up"]["passes"] and summary["down"]["passes"]
    assert (
        summary["up"]["scores"]["width"] == 0.5
        and summary["down"]["scores"]["signed"] == 1
    )
