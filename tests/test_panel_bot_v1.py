import numpy as np
import pandas as pd
import pytest

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_models_study_v1 as models
from gx1.features import market_panel_v1 as mp
from gx1.scripts import build_panel_bot_v1 as build


def market(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    c = np.exp(np.cumsum(rng.normal(0, 0.002, n)) + 4)
    now = pd.date_range("2022-01-03", periods=n, freq="h", tz="UTC").as_unit("ns").asi8 + mp.HOUR_NS
    return dict(now=now, close=c, open=np.r_[c[0], c[:-1]], atr=np.full(n, 0.004), years=np.full(n, 2022), half_open=np.full(n, 0.0001), spread=np.full(n, 0.0002),
                open_=np.ones(n, int), fee={1: np.zeros(n), -1: np.zeros(n)})


def test_bot_needs_three_spreads_and_leaves_when_the_forecast_turns():
    d = market(6)
    unit = 0.0002 / (0.004 * np.sqrt(12))
    side, _ = check.bot(d, unit * np.array([2.9, 3.1, 0.1, -0.1, -3.1, 2.9]), 2022, 2022)
    assert side.tolist() == [0, 1, 1, 0, -1, 0]
    assert not check.bot(d, unit * np.full(6, 9.0), 2023, 2023)[0].any()


def test_weekend_is_counted_with_monday_and_nothing_is_lost():
    d = market(24 * 14)
    day = check.by_day({"XAU_USD": np.ones(24 * 14)}, {"XAU_USD": d})
    assert day.to_numpy().sum() == 24 * 14 and day.index.dayofweek.max() < 5


def test_drift_is_removed_but_skill_is_not():
    days = pd.bdate_range("2016-01-01", "2021-12-31", tz="UTC")
    rng = np.random.default_rng(2)
    moves = pd.DataFrame(rng.normal(0.2, 1, (len(days), 2)), days, ["a", "b"])
    held = moves.a + pd.Series(rng.normal(0, 0.1, len(days)), days)
    assert check.drift(held, moves, 2016, 2021)["result"] > 20 and abs(check.drift(held, moves, 2016, 2021)["without_drift"]) < 2
    assert check.drift(held + 0.1, moves, 2016, 2021)["without_drift_95"][0] > 20


def test_account_size_comes_from_the_year_before():
    days = pd.bdate_range("2016-01-01", "2018-12-31", tz="UTC")
    r = pd.Series(np.random.default_rng(3).normal(0, 1, len(days)), days)
    size = pd.Series(1.0, days)
    a, _ = check.account(r, size)
    louder = r.copy()
    louder[louder.index.year == 2018] *= 5
    b, _ = check.account(louder, size)
    np.testing.assert_allclose(b[b.index.year == 2018], 5 * a[a.index.year == 2018])


class Trees:
    """Expects the first field of the market as the move."""

    def predict(self, x):
        return x[:, 0]


def test_wanted_position_keeps_the_size_from_the_day_it_was_opened(monkeypatch):
    monkeypatch.setattr(build.value, "turned", lambda x: -x)
    d = market(50)
    d["atr"] = np.linspace(0.004, 0.008, 50)
    d["x"] = np.r_[np.zeros(40), np.ones(10)][:, None]
    assert build.decide([Trees()], {"XAU_USD": d}, 0.005, 2022)["XAU_USD"] == pytest.approx(0.005 / (d["atr"][40] * np.sqrt(23)))
    d["x"][-1] = -0.0001
    assert build.decide([Trees()], {"XAU_USD": d}, 0.005, 2022)["XAU_USD"] == 0


def test_model_inputs_are_scaled_and_finite():
    x = models.ready(np.array([[1.0, np.nan], [np.inf, 40.0]]), np.array([2.0, 2.0]))
    assert x.tolist() == [[0.5, 0.0], [0.0, 5.0]]
