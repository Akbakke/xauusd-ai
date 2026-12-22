"""Matched close comparisons. Only synthetic dates and scores."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_matched_clock_v1 as j


def ns(*times):
    return np.array(times, dtype="datetime64[ns]").astype(np.int64)


def test_clock_matches_new_york_dst_and_sign_but_never_crosses_week():
    t = ns(
        "2024-03-06T14:30",
        "2024-03-07T14:30",
        "2024-03-08T14:30",
        "2024-03-09T14:30",
        "2024-03-10T13:30",
        "2024-03-10T14:30",
        "2024-03-11T13:30",
    )
    w, i, k = j.match(
        t, np.array([True, False, True, True, True, True, True]), np.array([1, 2, 2, -1, 3, 1, 1])
    )
    assert w.tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert list(zip(i, k, strict=True)) == [(0, 2), (0, 4), (2, 4)]


def test_zero_sign_and_fall_back_hour():
    t = ns("2024-11-01T05:30", "2024-11-02T05:30", "2024-11-03T05:30", "2024-11-03T06:30")
    _, i, k = j.match(t, np.ones(4, bool), np.array([0, -1, 0, 0]))
    assert list(zip(i, k, strict=True)) == [(0, 2), (0, 3)]
    with pytest.raises(ValueError, match="CLOCK_AXIS"):
        j.match(t + 1, np.ones(4, bool), np.ones(4))


def test_proper_score_reversal_and_ties():
    gap = np.array([-1.25, 1.25, 0, 0.5])
    up = np.array([False, True, False, False])
    r = j.values(gap, up)
    assert r["rank"].tolist() == [1, 1, 0.5, 0]
    for k, v in j.values(-gap, ~up).items():
        np.testing.assert_allclose(r[k], v)
    assert r["log_loss"][2] == r["brier"][2] == 0
    assert r["log_loss"][0] < 0 < r["log_loss"][3]


def test_pair_coverage_is_conserved():
    count, i, k = j.outcomes(np.array([1, -1, 0, 1, 2]), np.zeros(4, dtype=int), np.arange(1, 5))
    assert count == dict(
        scheduled=4, unknown=1, flat=1, same=1, opposite=1, unique_scheduled=5, unique_opposite=2
    )
    assert i.tolist() == [0] and k.tolist() == [4]


def test_block_results_against_repeated_rows():
    rng = np.random.default_rng(9)
    ids = np.repeat(np.arange(16), np.arange(40, 56))
    up = rng.normal(size=len(ids)) > 0
    gap = rng.normal(size=len(ids))
    pieces = np.zeros((len(ids), len(j.parts.NAMES)))
    pieces[:, 2] = pieces[:, -1] = gap
    rows = dict(
        week=ids, up=up, history=gap, recent=gap, pcontrast=gap, history_terms=pieces, recent_terms=pieces
    )
    w = j.blocks.draws(16, rng, 45)
    page = j.table(rows, w)["recent"]
    for k, v in j.values(gap, up).items():
        boot = np.array([np.repeat(v, row[ids].astype(int)).mean() for row in w])
        np.testing.assert_allclose([page[k]["lo"], page[k]["hi"]], np.quantile(boot, [0.025, 0.975]))
    assert page["support"]["supported"]
    pieces[0, -1] += 0.01
    with pytest.raises(ValueError, match="CLOCK_PARTS"):
        j.table(rows, w)


def test_unknown_and_one_bad_year_stop():
    def result():
        return dict(
            support=dict(supported=True),
            rank=dict(point=0.53, lower95=0.51),
            brier=dict(point=-0.001, upper95=-0.0001),
            log_loss=dict(point=-0.001, upper95=-0.0001),
        )

    pages = {k: dict(recent=result()) for k in j.pool.WINDOWS}
    assert not j.verdict(pages)["stops"]
    pages["2022"]["recent"]["brier"] = None
    pages["2024"]["recent"]["rank"]["lower95"] = 0.5
    assert j.verdict(pages)["stops"] == ["2022_brier", "2024_rank_bound"]
