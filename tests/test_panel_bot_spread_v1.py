import numpy as np
import pandas as pd

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_bot_spread_v1 as study


def market(n=400):
    return dict(spread=np.full(n, 0.001), fee={1: np.zeros(n), -1: np.zeros(n)}, open_=np.ones(n, int), years=np.full(n, 2017), atr=np.full(n, 0.004), half_open=np.full(n, 0.0005),
                open=np.ones(n), close=np.ones(n), now=np.arange(n) * 3600 * 10**9)


def test_first_setting_is_the_frozen_bot():
    d, p = market(), np.random.default_rng(1).normal(0, 0.3, 400)
    move = p * d["atr"] * np.sqrt(12)
    assert study.SETTINGS[0] == ("12", 3)
    np.testing.assert_array_equal(study.side_of(d, {12: move, 23: 9 * move}, "12", 3), check.bot(d, p, 2016, 2026)[0])


def test_stricter_bot_opens_later_and_mean_uses_both_forecasts():
    d, move = market(4), np.array([0.0035, 0.0045, 0.0065, 0.0085])
    assert [study.side_of(d, {12: move, 23: move}, "12", k).tolist() for k in (3, 4, 6, 8)] == [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
    assert study.side_of(d, {12: move, 23: -move}, "12+23", 3).tolist() == [0, 0, 0, 0]


def test_judged_days_are_the_two_periods_outside_the_choice():
    days = pd.bdate_range("2013-01-01", "2026-06-30", tz="UTC")
    assert set(study.both(pd.Series(1.0, days)).index.year) == {2013, 2014, 2015, 2022, 2023, 2024, 2025, 2026}
