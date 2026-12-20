"""Synthetic paired rank, timing and coverage checks."""

from types import SimpleNamespace
import numpy as np
import pytest

from gx1.audit import native_m5_passage_path_context_v1 as px


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("tied", [True, False])
def test_all_states_and_no_support_cross_clock_or_sign(side, tied):
    state = np.tile(np.arange(9), 4)
    last = np.repeat([1, -1, 1, -1], 9)
    slots = np.repeat([4, 4, 5, 5], 9)
    slots[3] = 7
    slots[-8:-6] = 6
    scores = (
        np.zeros((36, 3))
        if tied
        else np.random.default_rng(82).integers(5, size=(36, 3))
    )
    out = px.month(last, slots, state, scores, side)
    kept = set()
    for clock in ("month_sign_ny", "paired_rows", "month_sign"):
        table = np.zeros((9, 7), int)
        for i in range(36):
            for j in range(36):
                if (
                    state[i] != side
                    or state[j] in (4, 6 + side, side)
                    or last[i] != last[j]
                ):
                    continue
                if clock == "month_sign_ny":
                    if slots[i] != slots[j]:
                        continue
                    kept.update((i, j))
                if clock == "paired_rows" and (i not in kept or j not in kept):
                    continue
                table[state[j]] += np.r_[
                    1, 1 + np.sign(scores[i] - scores[j]), scores[i] == scores[j]
                ].astype(int)
        assert np.array_equal(table, out[clock])
    assert (
        3 not in kept
        and np.bincount(state[sorted(kept)], minlength=9).tolist() == out["by_state"]
    )
    parent = dict(
        states=np.bincount(state).tolist(),
        by_negative={
            arm: px.solo_rank.contributions(
                scores[:, k][last == 1], state[last == 1], side
            )[0]
            + px.solo_rank.contributions(
                scores[:, k][last == -1], state[last == -1], side
            )[0]
            for k, arm in enumerate(px.ARMS)
        },
    )
    px.checked(out, side, parent)
    parent["by_negative"]["sequence"][3, 1] += 1
    with pytest.raises(ValueError, match="CONTEXT_ORIGINAL"):
        px.checked(out, side, parent)


def test_civil_clock_spring_fall_and_midnight():
    times = np.array(
        [
            "2023-03-12T06:55",
            "2023-03-12T07:00",
            "2023-04-01T00:00",
            "2023-11-05T05:15",
            "2023-11-05T06:15",
        ],
        dtype="datetime64[ns]",
    ).view("i8")
    assert px.ny_slot(times).tolist() == [23, 36, 240, 15, 15]
    with pytest.raises(ValueError, match="CONTEXT_ISSUE"):
        px.ny_slot(times + 1)


def test_range_is_asof_not_next_candle():
    issue = np.arange(2, dtype=np.int64) * px.a.base.BAR
    tape = SimpleNamespace(
        issue_ns=issue,
        source_row=np.array([5, 6]),
        ohlc=np.array([[4, 6, 3, 5], [6, 900, 1, 3]]),
        bars_by_timeframe={"M5": SimpleNamespace(available_ns=issue.copy())},
    )
    assert px.quietness(tape, issue[:1], np.array([5]), np.array([2.0])).tolist() == [
        -1.5
    ]
    tape.bars_by_timeframe["M5"].available_ns[0] += 1
    with pytest.raises(ValueError, match="CONTEXT_ASOF"):
        px.quietness(tape, issue[:1], np.array([5]), np.array([2.0]))


def test_no_matching_pair_and_invalid_sign():
    xs = np.ones(3, int)
    no = px.month(xs, np.arange(3), np.array([1, 4, 2]), np.ones((3, 3)), 2)
    assert (
        sum(no["by_state"]) == 0
        and not np.any(no["month_sign_ny"])
        and np.array(no["month_sign"])[:, 0].sum() == 1
    )
    with pytest.raises(ValueError, match="CONTEXT_SLOT"):
        px.month(xs * 0, np.arange(3), xs, np.ones((3, 3)), 2)


def test_paired_deltas_and_fixed_orientation_in_pooled_comparison():
    ledger = {k: {} for k in px.offsets.MONTHS}
    prior = {"sides": {}}
    state = np.array([1, 2, 3, 5, 6])
    for key, side in px.SIDES.items():
        score = np.array([3, 2, 6, 7, 8]) * (3 - 2 * side)
        row = px.month(
            np.ones(5, int),
            np.zeros(5, int),
            state,
            np.column_stack([score, score, np.ones(5)]),
            side,
        )
        parent = dict(
            states=np.bincount(state, minlength=9).tolist(),
            by_negative={
                k: px.solo_rank.contributions(score, state, side)[0] for k in px.ARMS
            },
        )
        prior["sides"][key] = dict(
            known=5 * 47,
            positive=47,
            unknown=0,
            ledger=dict(months=dict.fromkeys(ledger, parent)),
        )
        for m in ledger.values():
            m[key] = row
    summary = px.summarize(ledger, prior)
    for g in summary["comparisons"].values():
        assert (
            g["single_vs_both"]["lower"]
            == g["down_vs_up"]["estimate"]
            == [1, 1, 0.5, 0.5, 0.5]
        )
        assert g["single_vs_both"]["pairs"] == 47 * 6
        assert g["up_only"]["upper"] == [0.25, 0.25, 0.5, -0.25, -0.25]
        assert g["down_only"]["quarters_above"] == [16, 16, 0, 16, 16]
    assert not any(summary["passed"].values())
