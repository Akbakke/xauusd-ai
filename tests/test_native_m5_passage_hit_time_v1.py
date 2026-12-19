"""Fixed-score stratification, ambiguity, support and replay guard tests."""

import itertools
import json

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_hit_time_v1 as ht


def test_pair_counts_match_explicit_enumeration():
    for raw in itertools.product((-1, 0, 1), repeat=4):
        score = np.array(raw, dtype=float)
        for bits in itertools.product((False, True), repeat=4):
            y = np.array(bits)
            actual = sum(
                2 * int(x > z) + int(x == z) for x in score[y] for z in score[~y]
            )
            assert ht.wins(score, y) == actual


def test_between_time_order_can_hide_reversed_within_time_ranking():
    up = np.array([True] * 3 + [False] + [True] + [False] * 3)
    score = np.array([1.0, 1.0, 1.0, 2.0, -2.0, -1.0, -1.0, -1.0])
    n = len(up)
    report = ht.stratify(
        score,
        up,
        np.ones(n),
        0.0,
        np.full(n, 2023),
        np.repeat([2, 3], 4),
        np.zeros(n, dtype=int),
    )
    assert report["overall"]["auc"] == 9 / 16
    assert report["matched"]["pairs"] == 6 and report["matched"]["auc"] == 0
    assert report["matched"]["last_auc"] == 0.5
    assert report["matched"]["conditional_separation"] < 0


def test_pair_weighting_does_not_discard_single_class_rows_from_loss():
    year = np.array([2021] * 6 + [2022] * 2 + [2023] * 2)
    y = np.array([True, True, False, False, False, False, True, False, True, True])
    score = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 1.0, 1.0])
    stat = ht.stratify(score, y, np.ones(10), 0.0, year, np.full(10, 2), np.arange(10))[
        "matched"
    ]
    assert stat["pairs"] == 9 and stat["auc"] == 8 / 9
    assert stat["rows"] == 10 and stat["rows_without_pair"] == 2
    prob = 1 / (1 + np.exp(-score))
    assert stat["brier"] == pytest.approx(np.mean((prob - y) ** 2))
    assert stat["conditional_separation"] == pytest.approx(
        (8 * (prob[0] - prob[2]) + prob[6] - prob[7]) / 9
    )
    assert stat["prior_log_loss"] == pytest.approx(np.log(2))


def test_forecast_is_fixed_before_posthoc_grouping_and_matches_existing_scores():
    # +5 is an anchor. Include a censored prefix, simultaneous hits, unknown
    # last sign, a late hit, a closed issue and two distinct exact hits.
    years = np.repeat([2021, 2022, 2023, 2024], 9)
    n = len(years)
    clock = torch.ones(n, 288, dtype=torch.bool)
    clock[8::9] = False
    end = torch.tensor([2, 2, 12, 12, 3, 5, 2, 13, 0]).repeat(4)
    outcome = torch.tensor([1, 2, 2, 1, 3, -1, 2, 1, -1]).repeat(4)
    last = torch.tensor([1, -1, -1, 1, 1, 1, 0, 1, 1]).repeat(4)
    z = torch.zeros(n, 287, 4)
    z[:, 0, 1] = torch.tensor([1.0, -2.0, 1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0]).repeat(4)
    z[:, 10, 1] = -z[:, 0, 1]
    before = z.clone()
    saved = ht.reports(z, (end, outcome), clock, last, years, years - 2021, 0.0)
    fixed, at_hit = saved["fixed"], saved["at_hit"]
    assert torch.equal(z, before)
    assert fixed["matched"]["rows"] == 16 and fixed["matched"]["pairs"] == 8
    assert fixed["first"]["auc"] == 1 and fixed["later"]["auc"] == 0
    assert at_hit["later"]["auc"] == 1 and at_hit["first"]["auc"] == 1
    assert fixed["years"]["2023"]["matched"]["rows"] == 4
    assert fixed["matched"]["last_auc"] == 1
    ref = ht.ea.d.side.summary(
        z, end, outcome, clock, torch.zeros(4), last, torch.zeros(8)
    )
    ht.check_ranks(fixed, ref["by_minute"]["60"]["common"])
    bad = {**ref["by_minute"]["60"]["common"], "auc": 0.99}
    with pytest.raises(ValueError, match="TIME_PARITY"):
        ht.check_ranks(fixed, bad)
    ht.verify_strata(json.loads(json.dumps(fixed, sort_keys=True)))
    fixed["strata"]["2023_10"]["rank2"] -= 1
    with pytest.raises(ValueError, match="TIME_COUNTS"):
        ht.verify_strata(fixed)
    end[2::9] = 4
    updated = ht.reports(z, (end, outcome), clock, last, years, years - 2021, 0.0)
    assert updated["fixed"]["overall"] == fixed["overall"]
    assert updated["fixed"]["matched"]["rows_without_pair"] == 8
    clock[0, 1] = False
    with pytest.raises(ValueError, match="CLOSED_HIT"):
        ht.reports(z, (end, outcome), clock, last, years, years - 2021, 0.0)


def test_single_side_is_unknown_for_ranking():
    y = np.ones(4, dtype=bool)
    report = ht.combine([ht.group(np.ones(4), y, np.ones(4), 0.0)])
    assert (
        report["auc"] is report["last_auc"] is report["conditional_separation"] is None
    )
    assert report["pairs"] == 0 and report["rows_without_pair"] == 4
    assert ht.combine([]) is None


def test_empty_or_invalid_scope():
    clock = torch.ones(1, 288, dtype=torch.bool)
    with pytest.raises(ValueError, match="TIME_EMPTY"):
        ht.reports(
            torch.zeros(1, 287, 4),
            (torch.tensor([2]), torch.tensor([3])),
            clock,
            torch.tensor([1]),
            np.array([2023]),
            np.array([0]),
            0.0,
        )
    with pytest.raises(ValueError, match="TIME_GROUP"):
        ht.group(np.array([np.nan]), np.ones(1, dtype=bool), np.array([1]), 0.0)
