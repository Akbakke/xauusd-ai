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


def _reopening_tape(reopen, *, extra=False):
    tick = diag.hit.TICK_NS
    sunday = int(np.datetime64(reopen, "ns").astype(np.int64))
    # Run from 4h before Friday 17 NY through the following Monday, either side of summer.
    close = sunday - 49 * 12 * tick
    past = np.arange(close - 48 * tick, close, tick, dtype=np.int64)
    post = sunday + np.arange(292, dtype=np.int64) * tick
    starts = np.concatenate([past, [sunday - tick] if extra else past[:0], post])
    prices = np.tile([100.0, 100.5, 99.5, 100.0], (len(starts), 1))
    i = len(starts) - len(post)
    if extra:
        prices[i - 1] = [100.0, 106.0, 94.0, 100.0]
    prices[i + 2] = [100.0, 100.6, 99.9, 100.0]
    prices[i + 3] = [100.0, 100.1, 98.5, 100.0]
    tape = native.build_native_m5_targets(
        starts, prices, source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=int(starts[-1]) + 2 * tick,
    )
    return tape, _cohort(tape, [i])


@pytest.mark.parametrize("reopen", ["2008-06-29T22:00", "2008-01-13T23:00"])
def test_clean_reopening_preserves_first_passage_and_atr(reopen):
    tape, pack = _reopening_tape(reopen)
    got = diag.competing_passage(tape, pack, tape.cutoff_ns, delay=1)
    assert got["atr_asof"].tolist() == [1.0]
    assert got["event_lead"].tolist() == [2]
    assert got["outcome"].tolist() == [1]


@pytest.mark.parametrize("owner", ["passage", "horizon", "state", "path", "dynamic"])
def test_closed_bar_in_history_must_not_change_atr_or_relabel_first_passage(owner):
    from gx1.contracts.native_m5_horizon_path_targets_v1 import gather_horizon_path

    tape, pack = _reopening_tape("2008-06-29T22:00", extra=True)
    # The bad bar is behind the first requested issue. The future grid is entirely valid.
    issue, stop = pack["issue_ns"], tape.cutoff_ns
    v2 = native.fully_future_state_contract()["source_closure_contract"]
    with pytest.raises(ValueError, match="WEEKLY_HISTORY"):
        if owner == "passage":
            diag.competing_passage(tape, pack, stop, delay=1)
        elif owner == "horizon":
            gather_horizon_path(tape, issue, source_rows=pack["source_rows"],
                                horizon_minutes=diag.event.HORIZONS, fold_upper_ns=stop)
        elif owner == "state":
            tape.gather_fully_future_state(issue, fold_upper_ns=stop, source_closure_contract=v2)
        elif owner == "path":
            tape.gather_issue_path(issue, fold_upper_ns=stop, fit_levels=None)
        else:
            native.build_dynamic_transition_tape(tape, source_closure_contract=v2, max_rows=len(tape.issue_ns))


def test_weekly_history_matches_every_observed_start_on_sparse_and_dst_clocks():
    from types import SimpleNamespace

    import pandas as pd

    # Test each individual Friday/Sunday edge, including US clock changes.
    for day in ("2008-03-07", "2008-10-31"):
        axis = pd.date_range(day, periods=5 * 288, freq="5min", tz="UTC").as_unit("ns")
        closed = diag.hit.source.scheduled_weekly_closure_mask(axis)
        good = axis.asi8[~closed]
        bad = axis.asi8[closed]
        random = np.random.default_rng(2026)
        samples = [good, good[::97], good[:1], bad[:1], axis.asi8]
        samples += [np.sort(np.append(good, value)) for value in (bad[0], bad[1], bad[-2], bad[-1])]
        samples += [np.sort(random.choice(axis.asi8, size=6, replace=False)) for _ in range(12)]
        for sample in samples:
            clock = sample + diag.hit.TICK_NS
            tape = SimpleNamespace(issue_ns=clock, cutoff_ns=int(clock[-1]) + diag.hit.TICK_NS,
                                   bars_by_timeframe={"M5": SimpleNamespace(available_ns=clock)})
            expected = diag.hit.source.scheduled_weekly_closure_mask(pd.to_datetime(sample, utc=True))
            if expected.any():
                with pytest.raises(ValueError, match="WEEKLY_HISTORY"):
                    native.require_weekly_m5_history(tape, clock[-1:], fold_upper_ns=tape.cutoff_ns)
            else:
                native.require_weekly_m5_history(tape, clock[-1:], fold_upper_ns=tape.cutoff_ns)


def test_unfiltered_history_cannot_hide_in_a_separate_atr_clock():
    from dataclasses import replace
    from types import MappingProxyType

    tape, pack = _reopening_tape("2008-06-29T22:00")
    dirty, _ = _reopening_tape("2008-06-29T22:00", extra=True)
    bars = dict(tape.bars_by_timeframe, M5=dirty.bars_by_timeframe["M5"])
    mixed = replace(tape, bars_by_timeframe=MappingProxyType(bars))
    with pytest.raises(ValueError, match="M5_HISTORY_CLOCK"):
        diag.competing_passage(mixed, pack, tape.cutoff_ns, delay=1)


@pytest.mark.parametrize("delay", [0, 1])
def test_clean_reopening_retains_censoring_with_a_missing_open_bar(delay):
    tick = diag.hit.TICK_NS
    tape, pack = _reopening_tape("2008-01-13T23:00")
    # A missing open bar differs from a supplied bar during a closure.
    drop = np.searchsorted(tape.issue_ns, pack["issue_ns"][0]) + 1
    broken = native.build_native_m5_targets(
        np.delete(tape.issue_ns, drop) - tick, np.delete(tape.ohlc, drop, axis=0),
        source_ref=dict(tape.source_ref), cutoff_ns=tape.cutoff_ns,
    )
    result = diag.competing_passage(broken, pack, tape.cutoff_ns, delay=delay)
    assert result["outcome"].tolist() == [-1] and result["event_lead"].tolist() == [0]


def test_history_check_respects_cutoff_and_bar_start_not_close():
    tape, _ = _reopening_tape("2008-01-13T23:00", extra=True)
    # Friday's final open candle closes at the boundary. Sunday's conflict is past the fold.
    pack = _cohort(tape, [47])
    stop = int(pack["issue_ns"][0]) + 289 * diag.hit.TICK_NS
    assert tape.issue_ns[48] > stop
    result = diag.competing_passage(tape, pack, stop, delay=0)
    assert result["atr_asof"].tolist() == [1.0]
    with pytest.raises(ValueError, match="WEEKLY_HISTORY"):
        diag.competing_passage(tape, _cohort(tape, [48]), tape.cutoff_ns, delay=0)
