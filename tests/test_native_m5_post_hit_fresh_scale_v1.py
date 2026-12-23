"""Closed-hour scale, two-way movement and independent ranking gates."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_fresh_scale_v1 as job
from tests.test_native_m5_rolling_hour_v1 import B, path


def test_h1_wilder_close_is_available_at_boundary_only():
    t, x = path(16 * 12, "2024-01-03T00:05")
    x[:, 1:3] = [101, 99]
    x[179] = [100, 115, 99, 110]  # 15:00, TR=16 after fourteen ranges of two.
    scale = atr, closed, close = job.h1_scale(t, x)
    assert (closed[:11] == -1).all() and np.isnan(atr[:167]).all()
    rows = np.array([178, 179, 180])
    np.testing.assert_array_equal(closed[rows], t[[167, 179, 179]])
    np.testing.assert_array_equal(atr[rows], [2, 3, 3])
    np.testing.assert_array_equal(close[rows], [100, 110, 110])

    x[181, 1] = 200
    changed = job.h1_scale(t, x)
    assert changed[0][-1] > atr[-1]
    for a, b in zip(scale, changed, strict=True):
        np.testing.assert_array_equal(a[:-1], b[:-1])

    m5 = np.full(len(t), 2.0)
    m5[179:181] = [3, 50 / 14]
    context = np.zeros((3, 5, 3), np.float32)
    context[:, 0, 2] = [200, 30000 / 110, 5000 / 14]
    context[:, 2, 2] = [200, 30000 / 110, 30000 / 110]
    assert job.verify_context(t, x, rows, m5, scale, context) == dict(
        rows=3, same_close=1, max_age_ns=11 * B, unique_bars=2
    )
    for lane in (0, 2):
        bad = context.copy()
        bad[-1, lane, 2] += 0.01
        with pytest.raises(ValueError, match="SCALE_ATR"):
            job.verify_context(t, x, rows, m5, scale, bad)
    with pytest.raises(ValueError, match="SCALE_ATR"):
        job.verify_context(t, x, np.array([166]), m5, scale, context[:1])
    closed[178] = t[179]
    with pytest.raises(ValueError, match="SCALE_ASOF"):
        job.verify_context(t, x, rows, m5, scale, context)


def test_checked_h1_skips_cut_and_empty_hours_and_rejects_drift(monkeypatch):
    t, x = path(17 * 12 + 1, "2024-01-03T00:05")
    x[:, 1:3] = [101, 99]
    x[-2] = [100, 115, 99, 110]
    x[-1, 1] = 200
    # Start at 00:10, omit the hour ending 06:00 and the 06:10 close.
    rows = np.r_[1:60, 72, 74 : len(t)]
    clock, prices = t[rows], x[rows]
    scale = atr, closed, close = job.checked_h1(clock, prices)
    assert (closed[rows < 23] == -1).all() and closed[rows == 23].item() == t[23]
    assert closed[rows == 72].item() == t[59]
    assert np.isnan(atr[rows < 191]).all() and atr[rows == 191].item() == 2
    np.testing.assert_array_equal(closed[-2:], t[-2])
    np.testing.assert_array_equal(close[-2:], 110)
    np.testing.assert_array_equal(atr[-2:], 3)
    for field, error in (
        (1, "SCALE_H1_CLOCK"),
        (2, "SCALE_H1_CLOCK"),
        (0, "SCALE_H1_ATR"),
    ):
        bad = tuple(v.copy() for v in scale)
        bad[field][-2] = bad[field][-3]
        monkeypatch.setattr(job, "h1_scale", lambda *_, result=bad: result)
        with pytest.raises(ValueError, match=error):
            job.checked_h1(clock, prices)


def test_same_issues_distinguish_order_ties_strict_quiet_and_incomplete():
    t, x = path(340)
    x[1, 1:3] = [104, 96]
    x[13, 1], x[24, 2] = 102, 98
    x[36, 1] = 101
    t, x = np.delete(t, 39), np.delete(x, 39, axis=0)
    rows = np.arange(0, 48, 12)
    side = np.zeros(4, np.int8)

    def outcomes(size):
        return job.outcomes(t, x, rows, np.full(len(t), size), side, int(t[-1] + B))

    m, m_report, m_hash = outcomes(2.0)
    h, h_report, h_hash = outcomes(4.0)
    assert m_hash != h_hash
    for k in ("a", "b"):
        np.testing.assert_array_equal(m[k], h[k])
    assert m["state"].tolist() == [5, 3, 0, -1]
    assert h["state"].tolist() == [5, 0, 0, -1]
    assert not m["quiet"].any() and h["quiet"].tolist() == [False, False, True, False]
    assert m_report["occurrence"] == dict(up=2, down=2)
    assert h_report["occurrence"] == dict(up=1, down=1)
    assert h_report["c"]["same_bar"] == h_report["c"]["unknown"] == 1


def test_both_directions_count_but_unordered_touches_have_no_first():
    state = np.arange(-1, 6)
    gap = np.array([999, 0, 3, -3, 2, -2, 0], float)
    row, _ = job.metrics.month(gap, state, np.zeros(7, int), np.ones((1, 1)))
    for k in ("up", "down"):
        assert row[k] == dict(n=6, positive=4, pairs=8, auc=6.5 / 8)
    assert row["first"] == dict(n=4, positive=2, pairs=4, auc=1.0)


def test_geometry_and_ranking_are_separate_and_need_common_earlier_year():
    state = np.tile([-1, 0, 0, 1, 2, 3, 4, 5], 120)
    quiet = np.arange(len(state)) % 8 == 1
    past = np.arange(len(state)) % 3 - 1
    week = np.arange(len(state)) // 120
    support = job.metrics.support(state, quiet, past, week)
    assert all(s["supported"] for s in support.values())
    assert support["after_up"]["up"] == support["after_down"]["up"] == 160
    assert support["both"]["up"] == 360 and support["quiet"]["down"] == 720
    assert not job.metrics.support(state, quiet, past, week % 7)["quiet"]["supported"]

    pages = {}
    for y in ("2022", "2023", "2024", "pooled"):
        h1 = {k: dict(auc=0.55, lower95=0.51) for k in ("up", "down", "first")}
        pages[y] = dict(h1=dict(h1, support=support))
    pages["2022"]["h1"]["up"]["lower95"] = 0.50
    assert job.metrics.verdict(pages)["ranking"] == "DIAGNOSTIC_ONLY"
    pages["2023"]["h1"]["down"]["lower95"] = 0.50
    result = job.metrics.verdict(pages)
    assert result["geometry"] == "GEOMETRY_ONLY" and result["ranking"] == "FAIL"
    pages["2023"]["h1"]["down"]["lower95"] = 0.51
    pages["2024"]["h1"]["first"]["lower95"] = None
    assert job.metrics.verdict(pages)["ranking"] == "UNRESOLVED"
    pages["2024"]["h1"]["first"]["lower95"] = 0.51
    support["quiet"]["supported"] = False
    result = job.metrics.verdict(pages)
    assert result["geometry"] == "UNRESOLVED" and result["ranking"] == "DIAGNOSTIC_ONLY"
