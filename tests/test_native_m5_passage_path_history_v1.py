"""Verify strictly historical ranks, ambiguous outcomes and later versus earlier terms."""

import itertools

import numpy as np
import pytest
from gx1.audit import native_m5_passage_path_history_v1 as ph


def sample():
    issue = np.arange(18, dtype=np.int64) * 288 * ph.a.base.BAR
    state = np.tile(np.arange(9), 2)
    last = np.ones(len(state), int)
    last[9:] = -1
    slot = np.zeros_like(state)
    slot[0] = 1
    scores = np.random.default_rng(18).integers(3, size=(len(issue), 3))
    parent = {
        k: ph.path_context.month(last, slot, state, scores * ph.oriented(k), side)
        for k, side in ph.path_context.SIDES.items()
    }
    return issue, state, last, slot, scores, parent


def test_strictly_older_including_unknown_and_ties():
    issue, state, last, slot, scores, _ = sample()
    rank, count, _ = ph.past(issue, slot, last, scores)
    for i in range(len(issue)):
        prev = [j for j in range(i) if slot[j] == slot[i] and last[i] == last[j]]
        assert count[i] == len(prev)
        if prev:
            assert np.array_equal(rank[i], np.sign(scores[i] - scores[prev]).mean(0))
        else:
            assert not rank[i].any()
    assert 4 in state[:6] and count[6] == 5
    scores[9:] += 1000
    assert np.array_equal(
        rank[:9], ph.past(issue[:9], slot[:9], last[:9], scores[:9])[0]
    )


def test_history_does_not_cross_month_or_accept_dupes():
    issue, _, last, slot, scores, _ = sample()
    for offset in (0, 16):
        bad = issue + offset * 288 * ph.a.base.BAR
        if not offset:
            bad[5] = bad[4]
        with pytest.raises(ValueError, match="HISTORY_CLOCK"):
            ph.past(bad, slot, last, scores)
    with pytest.raises(ValueError, match="HISTORY_OLDER"):
        ph.past(issue // 288, slot, last, scores)


@pytest.mark.parametrize("name", list(ph.GROUPS))
def test_bounds_cover_every_admissible_resolution(name):
    _, st, _, _, v, _ = sample()
    rank = v[:9] - 1
    st = st[:9]
    lo, hi = ph.limits(rank, st, name)
    for fill in itertools.product([0, 1, 2, 3, 5, 6], [1, 5], [2, 6]):
        x = st.copy()
        x[[4, 7, 8]] = fill
        pos, neg = ph.GROUPS[name][:2]
        d = (
            rank[np.isin(x, pos)].mean(0) - rank[np.isin(x, neg)].mean(0)
        ) * ph.oriented(name)
        assert np.all(lo <= d) and np.all(d <= hi)


def test_previous_outcome_can_make_chance_forecast_look_bad():
    # A new DOWN score copies the previous outcome. The next one is independent.
    state = np.array([1, 1, 1, 2, 2, 1, 2, 2])
    prior = np.repeat([-1, -1, 1, 1], 2)
    terms = np.column_stack([prior] * 3)
    later = np.dot(2 * state[1::2] - 3, terms[1::2])
    earlier = np.dot(3 - 2 * state[::2], terms[1::2])
    out = ph.parts(np.array([2, *later, *earlier]))
    assert np.all(out[0] == 0) and np.all(out[1] == 0) and np.all(out[2] == -0.5)


def test_same_pairs_and_known_labels_with_monthly_replay():
    issue, state, last, slot, scores, parent = sample()
    history = ph.past(issue, slot, last, scores)
    row = ph.record(state, *history, parent)
    rank, count, _ = history
    ready = count > 0
    bounds = {k: ph.limits(rank[ready], state[ready], k) for k in ph.GROUPS}
    ref = dict(
        ledger=dict.fromkeys(ph.offsets.MONTHS, parent), comparable=47 * len(state)
    )
    book = dict.fromkeys(ph.offsets.MONTHS, row)
    report = ph.summary(book, bounds, ref)
    assert report["with_older"] == 47 * ready.sum()
    for k, (p, n, _, _) in ph.GROUPS.items():
        expected = (
            rank[np.isin(state, p) & ready].mean(0)
            - rank[np.isin(state, n) & ready].mean(0)
        ) * ph.oriented(k)
        assert np.allclose(expected, report["contrasts"][k]["lower"][:3])
    parent["up_only"]["month_sign_ny"][2][0] += 1
    with pytest.raises(ValueError, match="HISTORY_PAIR_REPLAY"):
        ph.record(state, *history, parent)
