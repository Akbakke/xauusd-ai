"""Synthetic mechanics only. No project data or fitted parameters."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_first_side_diagnostic_v1 as diag
from gx1.contracts import market_state_native_m5_targets_v1 as native


def test_first_side_partition_retains_early_hits_and_no_order_for_ties():
    # Up then down, down then censored, tie, no hit, censored then seen,
    # no known prefix, exact last-bar event, zero forecast.
    event = np.array([[1, 2], [0, 2], [3, 3], [0, 0], [0, 0], [0, 0], [0, 288], [1, 0]])
    end = np.array(
        [[1, 2], [3, 2], [3, 3], [288, 288], [1, 1], [0, 0], [288, 288], [1, 4]]
    )
    seen = event.copy()
    seen[4, 0] = 3
    marks = np.full((len(end), 2, 2), np.nan)
    marks[event > 0] = [0.1, 0.2]
    marks[0, 1] = [0.5, 0.8]
    marks[2] = [0.3, 0.5]
    ledger = dict(
        event_lead=event,
        risk_end_lead=end,
        first_observed_positive_lead=seen,
        risk_mark_atr=marks,
    )
    state = np.array([0, 2, 2, 1, 1, 1, 3, 1], np.int8)
    a = np.repeat(np.array([-1, -1, 1, 1, 1, 1, -1, 0], np.int8)[:, None], 288, axis=1)
    b = diag._block(ledger, state, a)
    assert b["up"][0] == b["up"][-1] == 2
    assert b["down"][0] == 0 and b["down"][-2] == 1 and b["down"][-1] == 2
    assert b["same_bar"][1] == 0 and b["same_bar"][2] == 1
    assert b["neither"][0] == 5 and b["neither"][-1] == 1
    assert b["unknown"][0] == 1 and b["unknown"][-1] == 2
    assert b["identified"][-1] == 4 and b["after_5m_identified"][-1] == 2
    assert b["A_correct"][-1] == 2 and b["A_zero"][-1] == 1
    assert b["common"][-1] == 2 and b["common_A_correct"][-1] == 1
    assert b["common_last_correct"][-1] == 0
    assert b["after_5m_common"][-1] == 1 and b["after_5m_common_A_correct"][-1] == 1
    assert b["A_hit"][-1] == 4 and b["A_unassigned"][-1] == 1
    assert b["A_unknown"][-1] == 2 and b["A_no_hit"][-1] == 1
    assert b["A_adverse_strictly_below"][-1] == 2
    assert b["A_adverse_straddles"][-1] == b["A_adverse_at_or_above"][-1] == 1
    assert b["first_adverse_upper_sum_atr"][-1] == pytest.approx(0.8)
    assert b["A_adverse_upper_sum_atr"][-1] == pytest.approx(1.7)
    assert b["A_adverse_lower_sum_atr"][-1] == pytest.approx(1.0)


def test_complete_canonical_replay_and_fail_closed_checks():
    tick = diag.hit.TICK_NS
    start = int(np.datetime64("2021-02-01", "ns").astype(np.int64))
    grid = start + np.arange(340, dtype=np.int64) * tick
    prices = np.tile([100.0, 100.5, 99.5, 100.0], (len(grid), 1))
    prices[30, 3] = 100.25
    prices[31:33] = [100.25, 100.5, 100.0, 100.25]
    prices[33] = [100.25, 101.0, 100.0, 100.5]
    tape = native.build_native_m5_targets(
        grid,
        prices,
        source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=int(grid[-1]) + 2 * tick,
    )
    issue = tape.issue_ns[[30]]
    rows = tape.source_row[[30]]
    facts = diag.hit.source.gather_horizon_path(
        tape,
        issue,
        source_rows=rows,
        horizon_minutes=diag.event.HORIZONS,
        fold_upper_ns=tape.cutoff_ns,
    )
    pack = dict(
        issue_ns=issue,
        source_rows=rows,
        target_bps=facts["target_bps"].astype(np.float32),
        current_sign=np.array([2], np.int8),
    )
    a = np.ones((1, 288), np.int8)
    result = diag.measure(tape, pack, tape.cutoff_ns, a)
    json.dumps(result, allow_nan=False)
    leads = result["by_lead"]
    assert len(leads) == 288 and leads[-1]["minutes"] == 1440
    assert leads[1]["neither"] == 1 and leads[2]["up"] == leads[-1]["up"] == 1
    assert leads[2]["after_5m_common_last_correct"] == leads[2]["common_A_correct"] == 1
    with pytest.raises(ValueError, match="FIRST_SIDE_AXES"):
        diag.measure(tape, pack, diag.hit.TEST_START_NS + tick, a)
    with pytest.raises(ValueError, match="FIRST_SIDE_AXES"):
        diag.measure(tape, pack, tape.cutoff_ns, a * 2)
    with pytest.raises(ValueError, match="FIRST_SIDE_BASELINE"):
        diag.measure(tape, {**pack, "current_sign": np.array([1])}, tape.cutoff_ns, a)
    pack["target_bps"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="FIRST_SIDE_TARGET_REPLAY"):
        diag.measure(tape, pack, tape.cutoff_ns, a)
