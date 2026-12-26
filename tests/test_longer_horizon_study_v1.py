"""The first side reached matches a slow walk, and a rising market alone gives no skill."""

import numpy as np

from gx1.audit import longer_horizon_study_v1 as study
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run
from tests.test_native_m5_selective_direction_v1 import bars


def test_first_side_matches_a_slow_walk():
    data = bars(3000)
    side, resolved = study.first_reach(data, 48, 1.5)
    c, h, low, atr = data.close.to_numpy(), data.high.to_numpy(), data.low.to_numpy(), model.h1_atr(data)
    for i in range(300, 2952, 7):
        want = 0
        for k in range(i + 1, i + 49):
            up, down = h[k] >= c[i] + 1.5 * atr[i], low[k] <= c[i] - 1.5 * atr[i]
            if up or down:
                want = int(up) - int(down)
                break
        assert side[i] == want
    assert resolved[2951] and not resolved[2952:].any() and (side[2952:] == 0).all() and {-1, 0, 1} == set(side)


def world(monkeypatch, know):
    monkeypatch.setattr(run, "YEARS", range(2015, 2018))
    monkeypatch.setattr(study, "SPANS", {"all": (2016, 2017)})
    rng = np.random.default_rng(1)
    years = np.repeat(np.arange(2015, 2018), 20000)
    side = np.where(rng.random(60000) < 0.7, 1, -1).astype(np.int8)  # strongly rising market
    p = 0.5 + 0.1 * np.where(rng.random(60000) < know, side, np.where(rng.random(60000) < 0.7, 1, -1)) * rng.random(60000)
    f = {y: (np.flatnonzero(years == y), p[years == y]) for y in run.YEARS}
    return study.measure(f, side, np.ones(60000, bool), years, np.arange(60000) // 300)


def test_rising_market_gives_hits_but_no_skill(monkeypatch):
    page = world(monkeypatch, 0.0)
    all_ = page["every_bar"]["all"]
    assert all_["hit_percent"] > 56 and abs(all_["skill"]) < 1 and not page["has_direction"]


def test_real_knowledge_gives_skill(monkeypatch):
    page = world(monkeypatch, 0.2)
    assert page["surest_10_percent"]["all"]["skill"] > 5 and page["has_direction"]


def test_setups_do_not_overlap_and_pay_spread_and_limits():
    import pandas as pd

    n = 60
    c = np.full(n, 100.0)
    h, low = c + 0.1, c - 0.1
    h[5], low[12], h[30], low[30] = 102, 98, 102, 98
    data = pd.DataFrame(dict(close=c, high=h, low=low))
    got = study.setups(np.array([1, 3, 6, 20, 21, 40]), np.array([1, 0, 0, 1, 1, 1], bool), data, np.full(n, 1.0), np.full(n, 0.1), 15)
    assert got[:, 0].tolist() == [1, 6, 20, 40]  # rows 3 and 21 arrive while a position is open
    np.testing.assert_allclose(got[:, 1], [0.9, 0.9, -1.1, -0.1])  # won, short won, both sides is a loss, time ran out
    np.testing.assert_allclose(got[:, 2], [0.9, -1.1, -1.1, -0.1])
    assert got[:, 3].tolist() == [4, 6, 10, 15]


def test_no_training_outcome_reaches_the_forecast_year(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "YEARS", range(2015, 2016))
    monkeypatch.setattr(model, "WARMUP_BARS", 10)

    class Flat:
        def predict_proba(self, x):
            return np.full((len(x), 2), 0.5)

    def fit(x, side, rows):
        seen["last"] = rows[-1]
        return Flat()

    monkeypatch.setattr(model, "fit", fit)
    years = np.repeat([2014, 2015], 5000)
    study._SHARED.update(x=np.zeros((10000, 1)), side=np.ones(10000, np.int8), years=years, purge=1380 + 12)
    rows, _ = study._forecast(("five_years", 2015))
    assert rows[0] == 5000 and seen["last"] + 1380 < 5000
