"""Small arithmetic checks for the paired audit, no evidence or model access."""

import numpy as np
import pytest

from gx1.audit import native_m5_historical_path_paired_v1 as pair

B = pair.frozen.BAR


@pytest.mark.parametrize("origin", [1, -1])
def test_same_turn_has_three_identical_clocks_and_original_basis(origin):
    # A close and a reverse share the exit reserve, only opening pays a new fee.
    bid = np.array([100.0, 108.0, 104.0])
    ask = bid + 1
    quotes = pair.frozen.Tape(np.arange(1, 4) * B, bid, ask, bid, ask)
    inputs = (
        quotes,
        np.arange(2) * B,
        np.array([origin, -origin]),
        {
            "p": dict(
                round_trip_execution_cost_bps=4.0, annual_financing_cost_bps=[2.0, 3.0]
            )
        },
        300.0,
    )
    old = pair.gates.transitions(*inputs)
    expanded = pair.gates.transitions(*inputs, split=True)
    s = expanded["scenarios"]["p"].pop("same_turn")
    assert expanded == old and s["rows"] == 1
    held = -40000 / 101 - 2 if origin == 1 else 40000 / 100 - 3
    opened = 30000 / 108 - 4 - 3 if origin == 1 else -50000 / 109 - 4 - 2
    assert s["close_minus_hold"] == pytest.approx(-held)
    assert s["reverse_minus_close"] == pytest.approx(opened)
    assert s["reverse_minus_hold"] == pytest.approx(opened - held)
    assert s["both_win"] == int(origin == 1)


def test_actual_to_flat_does_not_enter_reversal_cohort():
    b = np.array([100.0, 105.0, 102.0, 101.0])
    quotes = pair.frozen.Tape(np.arange(1, 5) * B, b, b, b, b)
    result = pair.gates.transitions(
        quotes,
        np.arange(3) * B,
        np.array([1, 0, -1]),
        {
            "p": dict(
                round_trip_execution_cost_bps=0.0, annual_financing_cost_bps=[0.0, 0.0]
            )
        },
        300.0,
        split=True,
    )
    scenario = result["scenarios"]["p"]
    assert scenario["to_flat"] == pytest.approx(300.0)
    assert scenario["same_turn"]["rows"] == 0


@pytest.mark.parametrize("missing", [False, True])
def test_no_executed_changes_have_no_reversal_evidence(monkeypatch, missing):
    px = np.array([100.0, 104.0])
    tape = pair.frozen.Tape(np.arange(1, 3) * B, px, px, px, px)
    issue = (np.arange(2) + (3 if missing else 0)) * B
    vote = np.array([1, -1] if missing else [0, 0])
    p = dict(scenarios={"free": {}}, seconds_per_year=300.0)
    args = (tape, issue, vote, p["scenarios"], p["seconds_per_year"])
    full = pair.gates.transitions(*args, split=True)
    turn = full["scenarios"]["free"].pop("same_turn")
    assert turn["rows"] == 0 and not any(turn.values())
    assert full == pair.gates.transitions(*args)
    monkeypatch.setattr(pair.frozen, "quotes", lambda *_: tape)
    with pytest.raises(ValueError, match="REVERSE_IDENTITY"):
        pair.split_changes(p, {}, 2026, dict(issue_ns=issue), {"A": vote}, {})


def test_separate_path_and_terminal_support_and_unclipped_width():
    # Monday 2025-02-03 UTC, across two full open days.
    start = int(np.datetime64("2025-02-03", "ns").astype(np.int64))
    issue = start + np.arange(2) * B
    y = np.ones((2, 288, 7), np.float32)
    y[0, :, 0] = np.nan
    y[1, :, 1:] = np.nan
    x = np.zeros_like(y)
    x[0, :, 1] = -1
    pack = dict(issue_ns=issue, target_bps=y)
    out = pair.references(pack, x, np.array([2.0, 12.0]), start + 2 * 288 * B)
    assert out["negative_width"] == 288
    assert out["equal_lead"]["width"] == 9
    assert out["equal_lead"]["terminal"] == 1
    assert out["by_lead"][0]["atr_width"] == 0
    assert out["by_lead"][3]["atr_width"] == 4
    with pytest.raises(ValueError, match="ATR_SNAPSHOT"):
        pair.references(pack, x, np.array([np.nan, 12.0]), start + 2 * 288 * B)
