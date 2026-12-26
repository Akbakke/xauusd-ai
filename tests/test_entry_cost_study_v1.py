"""Entries equal the timing study when nothing is barred, limits come from the year before, and buyers pay financing."""

import numpy as np
import pandas as pd
import pytest

from gx1.audit import entry_cost_study_v1 as study
from gx1.audit import entry_timing_study_v1 as timing


def calls(seed=3, n=6000):
    rng = np.random.default_rng(seed)
    close, rows = 100 + np.cumsum(rng.normal(0, 0.5, n)), np.flatnonzero(rng.random(n) < 0.4)
    return close, rows, np.where(np.sin(rows / 90) > 0, 1, -1), 1 + (rng.random(len(rows)) < 0.1)


@pytest.mark.parametrize("rule", ["FIRST", "STRONG", "CONFIRM"])
def test_same_entries_as_the_timing_study_when_every_bar_is_open(rule):
    close, rows, call, level = calls()
    want = timing.entries(rows, call, level, close, np.ones(len(close)), 5)[0][rule]
    got = study.enter(rows, call, level, close, np.ones(len(close)), 5, rule, np.ones(len(close), bool))
    assert np.array_equal(np.c_[got], want) and len(want) > 20


def test_a_run_waits_for_the_first_open_bar():
    open_ = np.ones(60, bool)
    open_[10:13] = False
    rows, side = study.enter(np.array([10, 11, 13, 14, 40]), np.array([1, 1, 1, 1, -1]), np.ones(5), np.zeros(60), np.ones(60), 12, "FIRST", open_)
    assert rows.tolist() == [13, 40] and side.tolist() == [1, -1]
    open_[:] = False
    assert len(study.enter(np.array([10]), np.array([1]), np.ones(1), np.zeros(60), np.ones(60), 12, "FIRST", open_)[0]) == 0


def test_hours_follow_new_york_and_cheap_uses_the_year_before():
    time = pd.Series(pd.to_datetime(["2015-06-01 12:00", "2015-06-02 12:00", "2016-01-15 20:55", "2016-07-15 19:55", "2016-07-15 22:55", "2016-07-15 19:50"], utc=True))
    cost = np.array([1.0, 3.0, 2.0, 2.1, 9.0, 0.1])
    got = study.allowed(pd.DataFrame(dict(time=time)), cost, np.ones(6), time.dt.year.to_numpy())
    assert got["HOURS"].tolist() == [True, True, False, False, True, True]
    assert got["CHEAP"][2:].tolist() == [True, False, False, True]


def test_only_buyers_pay_financing_for_the_time_held():
    now = np.arange(1000) * 86400 * 10**9
    d = np.array([[10, 1, 0.5, 73, 20.0, 0.1], [10, -1, 0.5, 73, 20.0, 0.1]])
    out = study.after_financing(d, np.full(1000, 1000.0), now)
    assert out[0, 2] == pytest.approx(0.5 - 0.06 * 0.2 * 50) and out[0, 5] == pytest.approx(0.1 - 0.6) and out[1].tolist() == d[1].tolist()
