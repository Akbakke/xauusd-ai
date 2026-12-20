"""Timing, tie and endpoint checks without a model or TRAIN data."""

from itertools import product

import numpy as np
import pytest

from gx1.audit import native_m5_passage_past_rank_v1 as p


def test_unpredictable_process_can_have_zero_daily_auc():
    # Four equally likely outcomes. Scores simply reveal the preceding fair coin.
    totals = []
    ranks = []
    for x, y in product((1, 2), repeat=2):
        score = np.array([[2.0, 2.0], [3.0 if x == 1 else 1.0, 2.0]])
        r, parts = p.past_ranks(np.array([0, p.HOUR]), score)
        totals.append(p.pair_totals(parts, np.array([x, y])))
        ranks.append(r[1, 0] * (float(y == 1) - 0.5))
    terms = p.parts(np.sum(totals, axis=0), 0.5)
    assert np.array_equal(terms[:, 0], [[0.0, 0.0, -0.5]] * 2)
    assert np.array_equal(terms[:, 1], [[0.5, 0.0, 0.0]] * 2)
    assert np.mean(ranks) == 0


def test_include_exactly_one_hour_unresolved_reference_and_ties():
    clock = np.array([0, 1, 12, 13, 24]) * p.a.base.BAR
    z = np.array([2.0, 4.0, 2.0, 3.0, 1.0])
    scores = np.column_stack((z, -z))
    rank, pairs = p.past_ranks(clock, scores)
    assert np.isnan(rank[:2]).all()
    assert np.array_equal(rank[2:], [[0.0, 0.0], [0.0, 0.0], [-1.0, 1.0]])
    assert np.array_equal(
        p.past_ranks(clock[:4], scores[:4])[0], rank[:4], equal_nan=True
    )
    # The first unresolved outcome plays no part in concordance.
    assert p.pair_totals(pairs, np.array([4, 1, 2, 1, 1]))[:, 0].tolist() == [3, 1]
    with pytest.raises(ValueError, match="PAST_ORDER"):
        p.past_ranks(clock[::-1], scores)
    with pytest.raises(ValueError, match="PAST_ORDER"):
        p.past_ranks(clock, scores * np.nan)


def test_asof_uses_only_earlier_same_day_and_sign_and_reconciles_both_arms():
    month = (
        np.arange("2021-02", "2025-01", dtype="datetime64[M]")
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    issue = (month[:, None] + np.arange(576) * p.a.base.BAR).ravel()
    i = np.arange(len(issue)) % 288
    last = np.where((i // 12) % 2, 1, -1)
    labels = np.where((i // 24) % 2, 1, 2)
    labels[i < 24] = 3
    value = np.where(labels == 1, 1.0, 0.0)
    axis = dict(issue=issue, last=last, control=labels, sequence=value, compact=-value)
    data, idx = p.ledger(axis, np.ones(len(issue), bool))
    assert np.array_equal(idx, np.flatnonzero(i >= 24))
    parent = p.purged.monthly_grid(axis, i >= 24)
    daily = sum(v["day_counts"][3][0] for v in parent["months"].values())
    old = dict(ledger=parent, summary=dict(rows=len(idx), daily_pairs=[0, 0, 0, daily]))
    result = p.summary(data, old, 0.5)
    assert result["support"][:4] == [len(issue), len(idx), len(idx), len(idx)]
    assert result["sequence"]["passes"] and not result["compact"]["passes"]
    assert result["sequence"]["terms"][0][0] == 1.0
    axis["control"] = np.where(i < 24, 2, labels)
    other, ids = p.ledger(axis, np.ones(len(issue), bool))
    assert np.array_equal(idx, ids)
    assert np.array_equal(
        np.array(data["issues"])[..., 3:], np.array(other["issues"])[..., 3:]
    )
    data["pairs"][0][0][0][3] += 1
    with pytest.raises(ValueError, match="PAST_REPLAY"):
        p.summary(data, old, 0.5)
