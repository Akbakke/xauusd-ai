"""Synthetic M5 reassessments and paired weekly comparisons."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_h1_t75_turns_v1 as m


def test_links_keep_shared_rechecks_unknown_next_sides_and_exact_last_bar():
    issue = np.arange(17, dtype=np.int64) * m.BAR
    side, lead = np.zeros((2, len(issue)), dtype=np.int8)
    side[[0, 1, 2, 4, 16]] = [1, 1, -1, -1, 1]
    lead[[0, 1, 2, 4, 16]] = [2, 1, 1, 12, 1]
    i, j = m.links(issue, side, lead)
    np.testing.assert_array_equal(i, [0, 1, 2, 4])
    np.testing.assert_array_equal(j, [2, 2, 3, 16])


def test_links_reject_missing_or_duplicate_issue_and_invalid_leads():
    side = np.array([1, 0, 0])
    for clock, lead in (
        ([0, 2, 3], [1, 0, 0]),
        ([0, 1, 1], [1, 0, 0]),
        ([0, 1, 2], [0, 0, 0]),
        ([0, 1, 2], [13, 0, 0]),
        ([0, 1, 2], [1, 1, 0]),
    ):
        with pytest.raises(ValueError):
            m.links(np.array(clock, dtype=np.int64) * m.BAR, side, np.array(lead))


def test_paired_resamples_the_same_repeated_weeks_for_both_calls():
    shared = np.array([1, 1, 0, 1, 0, 1], bool)
    net = np.array([0, 0, 1, 1, 0, 1], bool)
    slots = np.array([0, 0, 1, 1, 1, 3])
    weeks = slots + 100
    weights = np.array([[1, 1, 1, 1], [1, 2, 0, 0], [0, 1, 2, 1], [0, 0, 0, 4]])
    out = m.paired(shared, net, weeks, slots, weights.astype(float))
    assert (out["n"], out["weeks"], out["shared"], out["net"]) == (6, 3, 4, 3)
    assert (out["won"], out["lost"]) == (2, 1)
    diff = shared.astype(int) - net
    draws = [np.repeat(diff, w[slots]).mean() for w in weights]
    delta = out["delta"]
    assert delta["point"] == pytest.approx(diff.mean())
    np.testing.assert_allclose([delta["lo"], delta["hi"]], np.quantile(draws, [0.025, 0.975]))


def test_paired_withholds_interval_on_empty_sample_or_unsupported_draw():
    calls = np.array([True, False])
    slots = np.array([0, 0])
    weights = np.eye(2)
    for take in (slice(0), slice(None)):
        out = m.paired(calls[take], ~calls[take], slots[take], slots[take], weights)
        assert out["delta"] is None


def test_turn_both_needs_two_calls_and_history_at_each_origin():
    data = dict(
        first=np.array([1, -1, -1, 1, -1, 1, -3, 1]),
        known=np.array([1, 1, 1, 1, 1, 1, 0, 1], bool),
        valid=np.array([1, 1, 1, 1, 0, 1, 1, 1], bool),
        step=np.array([1, 1, 1, 1, 1, 1, 0, 0]),
        shared=np.array([1, 0, -1, 1, -1, 1, -1, 1]),
        net=np.array([1, -1, -1, -1, -1, 1, -1, 1]),
        weeks=np.arange(8), slots=np.arange(8),
    )
    take = np.ones(8, bool)
    idx, linked, events = m.samples(data)
    page = m.evaluate(data, take, idx, linked, events, np.ones((2, 8)))
    assert page["excluded"] == dict(outside=1, unknown=1, missing_history=1)
    counts = m.counts(events, take)
    assert counts["first"] == [6, 5, 5]
    assert counts["up_down"] == [1, 0, 1]
    assert counts["down_up"] == [1, 1, 0]
    assert counts["turns"] == [2, 1, 1]
    assert counts["continuation"] == [1, 0, 1]
    assert counts["turns_second"] == [2, 1, 1]
    assert counts["turns_first"] == [2, 2, 2]


def test_turn_verdict_needs_latest_and_both_sides():
    def good():
        return dict(n=200, weeks=8, shared=100, net=90, delta=dict(lo=0.01))

    labels = "first up down turns turns_first turns_second continuation continuation_second up_down down_up".split()
    pages = {y: dict(metrics={label: good() for label in labels}) for y in m.pool.WINDOWS}
    assert m.verdict(pages)["status"] == "DESCRIPTIVE_ONLY"
    pages["2024"]["metrics"]["turns"]["delta"]["lo"] = 0
    pages["2022"]["metrics"]["up"]["shared"] = 0
    assert m.verdict(pages)["stops"] == ["2022_up_no_hits", "2024_turns_interval"]
    pages["2023"]["metrics"]["up_down"]["weeks"] = 7
    assert m.verdict(pages)["status"] == "UNRESOLVED"
