"""Synthetic checks only. Never open market files or checkpoints."""

from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_historical_path_conditional_v1 as f

B = f.BAR
MONDAY = int(np.datetime64("2025-01-06", "ns").astype(np.int64))


def test_swap_matches_two_physical_exchanges():
    x = np.array([[2.0, -1.0], [-1.0, 2.0], [0.0, 1.0]])
    y = np.array([[2.0, -3.0], [3.0, -2.0], [0.0, 0.0]])
    np.testing.assert_allclose(
        f.swap_gain(x, y), ((x[:, ::-1] - y) ** 2 - (x - y) ** 2).mean(1)
    )
    np.testing.assert_equal(f.swap_hit(x, y), [1.0, -1.0, 0.0])


def test_matching_uses_neither_targets_nor_cross_dst():
    axis = MONDAY + np.array([0, 1, 2, 3, 4, 10]) * 7 * 288 * B
    atr = np.ones((len(axis), 2))
    atr[3, 1] = 2.0
    state = np.array([1, 1, 2, 1, 3, 1])
    np.testing.assert_equal(f.match(axis, state, atr), [[0, 1]])


def test_all_leads_mask_and_delete_both_members():
    issue = MONDAY + np.arange(6) * 7 * 288 * B
    atr = np.ones((len(issue), 2))
    pairs = f.match(issue, np.ones(6), atr)
    y = np.zeros((6, 288, 7))
    y[::2, :, 1] = 2.0
    y[1::2, :, 4] = 1.0
    v = y.copy()
    y[1, 0, 0] = np.nan
    model = {"initial": (np.zeros_like(v), None), "epoch1": (v, None)}
    r = f.conditional(
        dict(issue_ns=issue, target_bps=y), pairs, atr, model, issue[-1] + 288 * B
    )
    assert (
        r["passes"] and r["by_lead"][0]["terminal"] == 2 and r["by_lead"][0]["n"] == 3
    )
    np.testing.assert_allclose(r["delete_incident_week_A_and_hit"], [[9, 1]] * 6)


def test_observed_day_vs_complete_daily():
    t = MONDAY + np.arange(1, 3 * 288 + 1) * B
    t = np.delete(t, 100)
    values = np.tile([10.0, 12.0, 9.0, 11.0], (len(t), 1))
    d = SimpleNamespace(
        bar_start_ns=np.array([MONDAY + 288 * B]),
        available_ns=np.array([MONDAY + 576 * B]),
        m5_count=np.array([288]),
        ohlc=values[:1],
    )
    tape = SimpleNamespace(
        ohlc=values,
        issue_ns=t,
        source_row=np.arange(len(t)),
        bars_by_timeframe={"D1": d},
    )
    pack = dict(
        issue_ns=t[:1], source_rows=np.array([0]), target_bps=np.zeros((1, 288, 7))
    )
    r = f.clocks(pack, tape, t[-1] + B)
    assert (
        r["observed_minutes"][2] == 1445
        and r["observed_unbroken"] == 0
        and r["first_daily_complete"] == 1
    )
    assert r["daily_minutes"][2] == 2875 and r["daily"]["mean_W_A_T"][
        0
    ] == pytest.approx(30000 / 11)


def test_order_score_ambiguity_and_ties():
    v = np.zeros((4, 7))
    v[:, 1] = [2, 5, 3, 0]
    v[:, 4] = [5, 2, 3, 0]
    v[:, 3] = [1, 2, 1, 1]
    v[:, 6] = [2, 1, 1, 1]
    score, prob, double, neither = f.gap(v)
    np.testing.assert_equal(score, [4, -4, 0, 0])
    np.testing.assert_equal(prob, [1.0, 0.0, 0.5, 0.5])
    assert double.sum() == neither.sum() == 1
    assert f.auc(score, np.array([True, False, True, False])) == 0.875
    assert f.auc(score, np.zeros(len(score), bool)) is None


def test_no_first_hit_after_censor():
    v = np.array([[0, 1, 2], [0, 1, 1], [-1, 0, -1]])
    valid = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], bool)
    np.testing.assert_equal(f.first_hit(v, valid), [0, 2, 0])


def test_discrete_price_direction_and_exact_zero():
    logs = f._logs(np.array([0.0, 0.0]), np.array([np.log(3.0), -np.log(3.0)]))
    np.testing.assert_allclose(np.exp(logs), [[0.125, 0.5, 0.375], [0.375, 0.5, 0.125]])


def dummy():
    t = MONDAY + np.array([0, 1, 3, 4, 5, 6]) * B
    px = np.arange(100.0, 106.0)
    return f.Tape(t, px, px + 1.0, px + 0.5, px + 1.5)


def test_bid_ask_and_no_fill_forward():
    tape = dummy()
    n, ok = f.locate(tape.time_ns, MONDAY + np.array([1, 2, 3, 7]) * B)
    np.testing.assert_equal(ok, [1, 0, 1, 0])
    buy, sell, mid, spread = f.mark(tape, n[0], n[2])
    np.testing.assert_allclose(
        [buy, sell, mid, spread],
        [5000 / 102, -25000 / 101, 15000 / 101.5, 10000 / 101.5],
    )


def test_hold_reversal_and_final_reserve():
    tape = dummy()
    p = dict(
        scenarios={
            "fixed": dict(
                annual_financing_cost_bps=[0.0, 0.0], round_trip_execution_cost_bps=4.0
            )
        },
        seconds_per_year=31557600.0,
    )
    r = f.ledger(
        p,
        tape,
        MONDAY + np.arange(5) * B,
        np.array([1, 0, 1, -1, -1]),
        MONDAY,
        MONDAY + 7 * B,
    )
    assert r["account"]["rejected_missing_exact_execution_quote"] == 1
    assert (
        r["reversals"] == 1
        and r["hold"] == 2
        and r["account"]["final_open_position"] == -1
    )
    assert r["scenarios"]["fixed"]["net_total_bps"] == pytest.approx(r["gross"] - 8)


def test_separate_missing_entry_and_exit(monkeypatch):
    tape = dummy()
    t = tape.time_ns
    axis = t[:3]
    pack = dict(issue_ns=axis, target_bps=np.zeros((3, 288, 7)))
    endpoints = axis[:, None] + np.arange(288) * B
    pack["target_bps"][..., 0] = np.where(np.isin(endpoints, t), 0, np.nan)
    p = dict(
        central="fixed",
        scenarios={
            "fixed": dict(
                annual_financing_cost_bps=[0.0, 0.0], round_trip_execution_cost_bps=4.0
            )
        },
        seconds_per_year=31557600.0,
    )
    monkeypatch.setattr(f, "quotes", lambda *args: tape)
    report = f.economics(
        p, 2025, {}, pack, {"decide": np.ones((3, 288), np.int8)}, None
    )["full"]
    assert report["missing_entry"] == 1 and report["h5_no_time"] == 3
    assert report["by_lead_10_to_1440"][1]["missing_exit_after_entry"] == 1
    assert report["by_lead_10_to_1440"][1]["n"] == 1


def test_partition_clock_excludes_boundary_close(monkeypatch):
    import io
    from contextlib import contextmanager

    t = f.learning.TEST_START + B * np.arange(-4, 0)
    table = f.pa.table(
        {
            "time": f.pa.array(t, type=f.pa.timestamp("ns", tz="UTC")),
            "ask_close": [5.0, 6.0, 7.0, -2.0],
            "ask_open": [4.0, 5.0, 6.0, -2.0],
            "bid_close": [4.0, 5.0, 6.0, -2.0],
            "bid_open": [3.0, 4.0, 5.0, -2.0],
        }
    )
    raw = io.BytesIO()
    f.pq.write_table(table, raw, row_group_size=1)

    @contextmanager
    def unbound(*args):
        raw.seek(0)
        yield raw

    monkeypatch.setattr(f, "payload", unbound)
    monkeypatch.setattr(
        f, "read", lambda _: {"year_rows": {"year=2025": 3, "year=2026": 4}}
    )
    args = dict(inputs={"quote_2026": None}, native_manifest=None)
    pack = dict(issue_ns=t[:2] + B, source_rows=np.array([3, 4]))
    quote = f.quotes(args, {}, 2026, pack)
    np.testing.assert_equal(quote.bid_open, [3.0, 4.0, 5.0])
    np.testing.assert_equal(quote.ask_close, [5.0, 6.0, 7.0])
    pack["source_rows"] += 1
    with pytest.raises(ValueError, match="EXACT_QUOTES"):
        f.quotes(args, {}, 2026, pack)


def test_nested_timing_preserves_orders_and_separate_sides(monkeypatch):
    import json

    t = MONDAY + np.arange(3) * B
    y = np.zeros((3, 288, 7), np.float32)
    y[..., 1] = y[..., 4] = y[..., 3] = y[..., 6] = 3.0
    y[0, 1:, 3] = 1.0
    y[1, 1:, 6] = 1.0
    peak = np.broadcast_to(t[:, None, None] + B, (3, 288, 2)).copy()
    peak[0, 1:, 1] += B
    peak[1, 1:, 0] += B

    def facts(tape, axis, source_rows, **kwargs):
        return dict(
            target_bps=y,
            native_source_rows=source_rows,
            first_peak_available_ns=peak,
            observed_bars=np.tile(np.arange(1, 289), (3, 1)),
        )

    monkeypatch.setattr(f.learning.path_targets, "gather_horizon_path", facts)
    pack = dict(issue_ns=t, target_bps=y, source_rows=np.arange(3))
    pred = y.copy()
    pred[..., 3] += 2
    report = f.timing(
        pack, {"initial": (y, None), "epoch1": (pred, None)}, None, MONDAY + 400 * B
    )
    json.dumps(report, allow_nan=False)
    r = report["summary"]
    assert (
        r["proven"] == 574 and r["unknown"] == 290 and r["initial"]["order_auc"] == 1.0
    )
    assert r["epoch1_up"]["adverse_high"] == 4 and r["epoch1_down"]["adverse_high"] == 0
    assert report["by_lead"][0]["initial"]["order_auc"] is None
