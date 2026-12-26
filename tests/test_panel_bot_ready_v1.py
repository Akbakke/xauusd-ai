import numpy as np
import pandas as pd
import pytest

from gx1.audit import panel_bot_ready_v1 as ready
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp


def market(n=60, level=100.0):
    rng = np.random.default_rng(1)
    c = level * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    now = pd.date_range("2022-01-03", periods=n, freq="h", tz="UTC").as_unit("ns").asi8 + mp.HOUR_NS
    return dict(now=now, close=c, open=np.r_[c[0], c[:-1]], atr=np.full(n, 0.004), years=np.full(n, 2022), half_open=np.full(n, 0.0001), fee={1: np.full(n, 0.05), -1: np.full(n, 0.02)})


def held(n=60):
    side = np.zeros(n, np.int8)
    side[10:20], side[30:35] = 1, -1
    return side


def test_each_stress_costs_what_it_should():
    d, side, unit = market(), held(), 1 / (0.004 * np.sqrt(23))
    plain = ready.run_case(d, side, "XAU_USD", 1, 1, 0).sum()
    assert plain == pytest.approx(value.gain(d, side).sum())
    assert plain - ready.run_case(d, side, "XAU_USD", 2, 1, 0).sum() == pytest.approx(4 * 0.0001 * unit)
    assert plain - ready.run_case(d, side, "XAU_USD", 1, 2, 0).sum() == pytest.approx(0.025 * 15 / 24 / 365 * unit)
    assert ready.run_case(d, side, "XAU_USD", 1, 1, 1).sum() == pytest.approx(value.gain(d, np.r_[0, side[:-1]].astype(np.int8)).sum())


def test_large_accounts_lose_nothing_to_rounding_and_tiny_ones_cannot_trade():
    d, side = market(), held()
    assert ready.rounded(d, side, "XAU_USD", 1e9, 0.005).sum() == pytest.approx(0.005 * value.gain(d, side).sum(), rel=1e-5)
    assert not ready.rounded(d, side, "XAU_USD", 10, 0.005).any()


def test_rounding_by_hand():
    d, side = market(), held()
    side[30:35] = 0
    want = 0.005 / (0.004 * np.sqrt(23))
    share = round(want * 1000 / d["close"][10]) * d["close"][10] / 1000 / want
    assert ready.rounded(d, side, "XAU_USD", 1000, 0.005).sum() == pytest.approx(share * 0.005 * value.gain(d, side).sum())


def test_luck_separates_noise_from_skill():
    x = np.random.default_rng(4).normal(0, 1, 2000)
    x -= x.mean()
    assert ready.luck(x, 24)["chance_percent"] < 5 and ready.luck(x + 0.12, 24)["chance_percent"] > 95
    assert ready.luck(x + 0.12, 1000)["chance_percent"] < ready.luck(x + 0.12, 24)["chance_percent"]


def test_futures_follow_the_sign_of_the_mean():
    x = np.random.default_rng(5).normal(0, 1, 3000)
    x -= x.mean()
    assert ready.futures(x + 0.2, 2000)["losing_year_percent"] < 5 and 40 < ready.futures(x, 2000)["losing_year_percent"] < 60
