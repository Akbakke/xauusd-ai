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


def _passage_tape(*, bars=None, missing=(), day="2021-02-01", n=340):
    starts = (
        int(np.datetime64(day, "ns").astype(np.int64)) + np.arange(n) * diag.hit.TICK_NS
    )
    prices = np.tile([100.0, 100.125, 99.875, 100.0], (n, 1))
    # Exact issue ATR of one on row 30.
    prices[:31] = [100.0, 100.5, 99.5, 100.0]
    for i, price in (bars or {}).items():
        prices[i] = price
    keep = ~np.isin(np.arange(n), missing)
    return native.build_native_m5_targets(
        starts[keep],
        prices[keep],
        source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=int(starts[-1]) + 2 * diag.hit.TICK_NS,
    )


def _cohort(tape, indices):
    return dict(issue_ns=tape.issue_ns[indices], source_rows=tape.source_row[indices])


def test_reanchor_survives_earlier_move_and_keeps_original_scale():
    tape = _passage_tape(
        bars={
            31: [100.0, 110.0, 92.0, 107.0],
            32: [107.0, 107.125, 106.75, 107.0],
            33: [107.25, 107.375, 106.5, 107.0],
        }
    )
    pack = _cohort(tape, [30])
    raw = diag.competing_passage(tape, pack, tape.cutoff_ns, delay=0)
    late = diag.competing_passage(tape, pack, tape.cutoff_ns, delay=1)
    assert raw["outcome"][0] == 3 and raw["event_lead"][0] == 1
    assert (
        late["outcome"][0] == 2
        and late["event_lead"][0] == late["risk_end_lead"][0] == 3
    )
    assert late["atr_asof"][0] == raw["atr_asof"][0] == 1.0
    np.testing.assert_array_equal(late["risk_mark_atr"][0, 1], [0.25, 0.375])
    assert np.isnan(late["risk_mark_atr"][0, 0]).all()
    assert all(not v.flags.writeable for v in late.values())


@pytest.mark.parametrize(
    ("missing", "event", "end", "outcome", "anchor"),
    [
        (
            [31],
            0,
            0,
            -1,
            False,
        ),  # Missing +5 reference, not substituted with a later close.
        ([32], 0, 0, -1, True),  # First eligible observation missing.
        ([33], 0, 2, -1, True),  # Later hit not admissible after a gap.
        ([35], 4, 4, 3, True),  # Earlier tie remains known after a gap.
    ],
)
def test_reanchor_censoring(missing, event, end, outcome, anchor):
    tape = _passage_tape(missing=missing, bars={34: [100.0, 100.5, 99.25, 100.0]})
    v = diag.competing_passage(tape, _cohort(tape, [30]), tape.cutoff_ns, delay=1)
    assert v["event_lead"][0] == event and v["risk_end_lead"][0] == end
    assert v["outcome"][0] == outcome and v["anchor_known"][0] == anchor
    if event:
        np.testing.assert_array_equal(
            v["risk_mark_atr"][0], [[0.125, 0.75], [0.125, 0.5]]
        )
    else:
        assert np.isnan(v["risk_mark_atr"]).all()


def test_reanchor_end_horizon_no_hit_warmup_and_weekend():
    tape = _passage_tape(bars={319: [100.0, 100.50, 100.0, 100.0]})
    v = diag.competing_passage(
        tape, _cohort(tape, [1, 30, 31]), tape.cutoff_ns, delay=1
    )
    np.testing.assert_array_equal(v["event_lead"], [0, 0, 288])
    np.testing.assert_array_equal(v["risk_end_lead"], [0, 288, 288])
    np.testing.assert_array_equal(v["outcome"], [-1, 0, 1])
    # Friday 17 NY closes after the last observed slot, remaining weekend is not a source gap.
    friday = _passage_tape(day="2021-02-05", missing=range(264, 600), n=600)
    v = diag.competing_passage(
        friday, _cohort(friday, [261, 262, 263]), friday.cutoff_ns, delay=1
    )
    np.testing.assert_array_equal(v["outcome"], [0, -1, -1])
    np.testing.assert_array_equal(v["risk_end_lead"], [288, 0, 0])
    np.testing.assert_array_equal(v["anchor_known"], [True, True, False])


def test_zero_delay_matches_native_owner_and_rejects_bad_axes():
    tape = _passage_tape(
        missing=[35, 50],
        bars={
            32: [100.0, 100.5, 99.75, 100.0],
            33: [100.0, 100.125, 99.0, 100.0],
            34: [100.0, 101.0, 99.0, 100.0],
            40: [100.0, 102.0, 99.99, 100.0],
            45: [100.0, 100.0, 98.0, 100.0],
        },
    )
    pack = _cohort(tape, np.arange(48))
    issue = pack["issue_ns"]
    facts = diag.hit.source.gather_horizon_path(
        tape,
        issue,
        source_rows=pack["source_rows"],
        horizon_minutes=diag.event.HORIZONS,
        fold_upper_ns=tape.cutoff_ns,
    )
    _, ledger = diag.event.classify(
        facts, diag.hit.declared_open_mask(issue, diag.event.HORIZONS)
    )
    masks, first = diag._outcomes(ledger)
    obs = diag.competing_passage(tape, pack, tape.cutoff_ns, delay=0)
    np.testing.assert_array_equal(obs["atr_asof"], facts["atr_asof"])
    np.testing.assert_array_equal(obs["event_lead"], np.where(first <= 288, first, 0))
    np.testing.assert_array_equal(obs["risk_end_lead"], ledger["risk_end_lead"].min(1))
    for label, key in enumerate(("neither", "up", "down", "same_bar")):
        np.testing.assert_array_equal(obs["outcome"] == label, masks[key][:, -1])
    crossed = ledger["event_lead"] == first[:, None]
    np.testing.assert_array_equal(
        obs["risk_mark_atr"],
        np.where(crossed[..., None], ledger["risk_mark_atr"], np.nan),
    )
    with pytest.raises(ValueError, match="PASSAGE_COHORT"):
        diag.competing_passage(tape, pack, tape.cutoff_ns, delay=True)
    with pytest.raises(ValueError, match="PASSAGE_COHORT"):
        diag.competing_passage(
            tape, pack, int(issue[-1]) + 288 * diag.hit.TICK_NS, delay=1
        )
    with pytest.raises(ValueError, match="PASSAGE_JOIN"):
        diag.competing_passage(
            tape,
            {**pack, "source_rows": pack["source_rows"] + 1},
            tape.cutoff_ns,
            delay=1,
        )
