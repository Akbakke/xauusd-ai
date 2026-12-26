import numpy as np
import pandas as pd
import pytest

from gx1.audit import panel_value_study_v1 as study
from gx1.features import market_panel_v1 as mp


def market(n=4000, seed=1, shared=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.002, n) + (0 if shared is None else shared)
    c = np.exp(np.cumsum(r) + 4)
    o = np.r_[c[0], c[:-1]]
    now = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC").as_unit("ns").asi8 + mp.HOUR_NS
    return dict(now=now, close=c, open=o, atr=np.full(n, 0.004), years=pd.to_datetime(now, utc=True).year.to_numpy(), half_open=np.full(n, 0.0001), fee={1: np.full(n, 0.05), -1: np.full(n, 0.02)})


def test_other_markets_explain_a_twin_and_later_bars_change_nothing():
    shared = np.random.default_rng(9).normal(0, 0.004, 4000)
    data = {k: market(seed=i, shared=shared * (1 if i < 3 else 0)) for i, k in enumerate("abcd")}
    full = study.together(data)
    guess, gap = full["a"][2000:, 2], full["a"][2000:, 3]
    assert np.corrcoef(guess, guess + gap)[0, 1] > 0.7 and abs(np.corrcoef(full["d"][2000:, 2], full["d"][2000:, 2] + full["d"][2000:, 3])[0, 1]) < 0.3
    part = study.together({k: {n: v[:3000] if isinstance(v, np.ndarray) else v for n, v in d.items()} for k, d in data.items()})
    np.testing.assert_allclose(full["a"][:3000], part["a"], atol=1e-5)
    assert np.isnan(full["a"][: study.MEMORY]).all()


def test_target_and_fit_rows_stay_before_the_forecast_year():
    d = market(12000)
    y = study.target(d, 23)
    assert y[100] == pytest.approx(np.clip(np.log(d["close"][123] / d["close"][100]) / (0.004 * np.sqrt(23)), -4, 4)) and np.isnan(y[-23:]).all()
    r = study.fit_rows(d, 115, 2021)
    assert len(r) and d["now"][r.max() + 115] < pd.Timestamp("2021-01-01", tz="UTC").value


def test_bot_opens_on_value_and_closes_when_the_forecast_turns():
    e = np.array([0, 3, 1, 0.5, -0.5, -3, -1, 4, 4.0])
    price = {1: np.full(9, 2.0), -1: np.full(9, 2.0)}
    assert study.positions(e, price, np.ones(9, int)).tolist() == [0, 1, 1, 1, 0, -1, -1, 1, 1]
    assert study.positions(e, price, np.array([1, 0, 1, 1, 1, 1, 1, 0, 1])).tolist() == [0, 0, 0, 0, 0, -1, -1, 0, 1]


def test_gain_by_hand_fills_at_the_next_opening():
    d = market(30)
    side = np.zeros(30, np.int8)
    side[10:13] = 1
    size, o = 1 / (0.004 * np.sqrt(23)), d["open"]
    want = size * (np.log(o[14] / o[11]) - 2 * 0.0001 - 0.05 * 3 / 24 / 365)
    assert study.gain(d, side).sum() == pytest.approx(want)
    assert study.gain(d, -side).sum() == pytest.approx(size * (-np.log(o[14] / o[11]) - 2 * 0.0001 - 0.02 * 3 / 24 / 365))
