"""Check censored targets, oriented scores and tied ranks without real inputs."""

import itertools
import numpy as np
import pytest

from gx1.audit import native_m5_passage_solo_rank_v1 as sr


@pytest.mark.parametrize("side", [1, 2])
def test_side_specific_censoring(side):
    yes, lost = sr.labels(np.arange(9), side)
    assert np.flatnonzero(yes).tolist() == [side]
    assert np.flatnonzero(lost).tolist() == [4, side + 6]
    assert not lost[9 - side]


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize(
    "values", [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 1, 2, 1, 1, 1, 3, 3], [3] * 9]
)
def test_bounds_match_all_resolutions_and_cells_match_direct_pairs(side, values):
    state = np.tile(np.arange(9), 2)
    score = (3 - 2 * side) * np.array(values + values[::-1])
    table, limits = sr.contributions(score, state, side)
    y, unknown = sr.labels(state, side)
    ref = np.zeros((9, 2), int)
    for i in np.flatnonzero(y):
        for k in np.flatnonzero(~(y | unknown)):
            ref[state[k]] += [1, 1 + int(np.sign(score[i] - score[k]))]
    assert np.array_equal(table, ref)
    net = []
    for fill in itertools.product([True, False], repeat=int(unknown.sum())):
        outcome = y.copy()
        outcome[unknown] = fill
        net.append(int(np.sign(score[outcome, None] - score[None, ~outcome]).sum()))
    assert limits == [min(net), max(net)]


def test_invalid_state_and_nonfinite_score_are_rejected():
    with pytest.raises(ValueError, match="SOLO_STATE"):
        sr.labels(np.array([1, 9]), 1)
    with pytest.raises(ValueError, match="SOLO_SCORES"):
        sr.contributions(np.array([np.nan]), np.array([4]), 2)


def test_known_opposite_touch_is_negative_even_if_next_price_missing():
    for side in (1, 2):
        states = np.array([side, 9 - side, 4, side + 6])
        table, limits = sr.contributions(np.array([4, 1, 1, 1]), states, side)
        assert table[9 - side].tolist() == [1, 2]
        assert table.sum(0).tolist() == [1, 2] and limits == [1, 3]


def test_calendar_matching_keeps_both_scores_and_coverage():
    start = np.asarray(sr.offsets.MONTHS, dtype="datetime64[ns]").astype(np.int64)
    issue = (start[:, None] + np.arange(216) * sr.a.base.BAR).ravel()
    n = len(issue)
    state = np.tile(np.repeat(np.arange(9), 12), 2 * len(start))
    signs = np.tile(np.repeat([1, -1], 108), len(start))
    score = np.where(state == 1, 1.0, np.where(state == 2, -1.0, 0.0))
    axis = dict(
        compact=score,
        sequence=-score,
        issue=issue,
        last=signs,
        source_rows=np.arange(n),
    )

    def prior(rows):
        calls = np.zeros((9, 3), int)
        calls[:, 2] = rows // 9
        return dict(scores=dict(always_up=dict(calls=calls.tolist())))

    original = dict(
        all=prior(n),
        years={
            k: prior(216 * sum(t.startswith(k) for t in sr.offsets.MONTHS))
            for k in sr.YEARS
        },
    )
    for side in (1, 2):
        item = sr.diagnostic(axis, state, np.ones(n, bool), side)
        stats = sr.summarize(item, side, original)
        assert (
            item["positive"] * 9 == n
            and item["unknown"] * 9 == 2 * n
            and item["known"] * 9 == 7 * n
        )
        assert (
            stats["compact"]["auc"][3] == 1 and stats["sequence"]["daily"]["auc"] == 0
        )
        assert stats["compact"]["passes"] and not stats["sequence"]["passes"]
        counts = item["ledger"]["months"][sr.offsets.MONTHS[-1]]["states"]
        counts[4] += 1
        with pytest.raises(ValueError, match="SOLO_COUNTS"):
            sr.summarize(item, side, original)
        counts[4] -= 1
        counts[0] += 1
        with pytest.raises(ValueError, match="SOLO_SUPPORT"):
            sr.summarize(item, side, original)
