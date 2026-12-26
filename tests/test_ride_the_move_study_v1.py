"""The move is known from earlier bars only, and the following stop matches a slow walk."""

import copy

import numpy as np
import pytest

from gx1.audit import ride_the_move_study_v1 as study
from tests.test_chart_setups_v1 import quote


def test_the_move_uses_no_later_bar():
    c = 100 + np.cumsum(np.random.default_rng(5).normal(0, 1, 3000))
    whole, part = study.live_move(c, np.full(3000, 4.0)), study.live_move(c[:2000], np.full(2000, 4.0))
    np.testing.assert_array_equal(whole[0][:2000], part[0])
    np.testing.assert_array_equal(whole[1][:2000], part[1])
    assert {-1, 1} <= set(whole[0])


def test_a_move_starts_when_price_has_come_back_far_enough():
    c = np.array([100, 101, 102, 101, 99, 98, 97, 99, 101, 103.0])
    way, length = study.live_move(c, np.full(10, 3.0))
    assert way.tolist() == [0, 0, 0, 0, -1, -1, -1, -1, 1, 1] and length[4:].tolist() == pytest.approx([1, 4 / 3, 5 / 3, 1, 4 / 3, 2])


@pytest.mark.parametrize("side", [1, -1])
def test_following_stop_matches_a_slow_walk(side):
    q = quote()
    out, back = ("bid", "ask") if side > 0 else ("ask", "bid")
    for i in range(0, 1200, 60):
        enter = q[back + "_close"][i]
        best, want = q[out + "_close"][i], None
        for k in range(i + 1, i + 1 + study.charts.LONGEST):
            stop = best - side * 1.0
            worst, top = (q[out + "_low"][k], q[out + "_high"][k]) if side > 0 else (q[out + "_high"][k], q[out + "_low"][k])
            if side * (worst - stop) <= 0:
                fill = stop if side * (q[out + "_open"][k] - stop) > 0 else q[out + "_open"][k]
                want = side * (fill - enter), k - i
                break
            best = max(best, top) if side > 0 else min(best, top)
        want = want or (side * (q[out + "_close"][i + study.charts.LONGEST] - enter), study.charts.LONGEST)
        assert study.ride(q, i, side, 1.0) == pytest.approx(want)
    assert study.ride(q, 6990, side, 50.0) is None


def test_success_needs_every_part():
    good = {k: dict(mean_r=0.1, random_r=0.0) for k in study.SPANS}
    good["all"]["mean_r_9875"] = [0.01, 0.2]
    assert study.verdict(good)["success"]
    for span, key, bad in (("all", "mean_r_9875", [-0.01, 0.2]), ("2022-2024", "mean_r", -0.01), ("all", "random_r", 0.2)):
        case = copy.deepcopy(good)
        case[span][key] = bad
        assert not study.verdict(case)["success"]
