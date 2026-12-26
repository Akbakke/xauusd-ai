"""Results use the right side of the quote, positions never overlap, and training outcomes stop before the forecast year."""

import copy

import numpy as np
import pytest

from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import setup_value_study_v1 as study
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run


def market(n=3000):
    rng = np.random.default_rng(1)
    mid = 100 + np.cumsum(rng.normal(0, 0.1, n))
    up, down, half = mid + rng.random(n) * 0.2, mid - rng.random(n) * 0.2, 0.05 + 0.05 * rng.random(n)
    return dict(bid_close=mid - half, ask_close=mid + half, bid_high=up - half, bid_low=down - half, ask_high=up + half, ask_low=down + half)


@pytest.mark.parametrize("buy", [True, False])
def test_result_matches_a_slow_walk(buy):
    q, reach = market(), np.full(3000, 1.2)
    value, held = study.results(q, reach, 48, buy)
    for i in range(0, 2952, 11):
        enter = q["ask_close"][i] if buy else q["bid_close"][i]
        want, bars = None, 48
        for k in range(i + 1, i + 49):
            if buy:
                lost, won = q["bid_low"][k] <= enter - 1.2, q["bid_high"][k] >= enter + 1.2
            else:
                lost, won = q["ask_high"][k] >= enter + 1.2, q["ask_low"][k] <= enter - 1.2
            if lost or won:
                want, bars = -1.0 if lost else 1.0, k - i
                break
        if want is None:
            want = (q["bid_close"][i + 48] - enter) / 1.2 if buy else (enter - q["ask_close"][i + 48]) / 1.2
        assert value[i] == pytest.approx(want) and held[i] == bars
    assert np.isnan(value[2952:]).all()


def test_random_positions_cost_the_spread():
    q = market(60000)
    both = np.nanmean([study.results(q, np.full(60000, 1.2), 48, b)[0] for b in (True, False)])
    assert -0.16 < both < -0.09  # about 0.15 spread over 1.2


def test_positions_do_not_overlap_and_the_better_side_is_taken(monkeypatch):
    monkeypatch.setattr(run, "YEARS", range(2015, 2017))
    low = np.linspace(0, 1, 11)
    f = {2015: (np.arange(11), low, low), 2016: (np.arange(20, 26), np.array([2.0, 0, 0, 3, 0, 0]), np.array([0, 3.0, 0, 0, 0, 4.0]))}
    values = [np.arange(100) / 100, -np.arange(100) / 100]
    got = study.pick(f, values, [np.full(100, 2), np.full(100, 2)], 0.9)
    assert got[:, 0].tolist() == [20, 23] and got[:, 4].tolist() == [0, 0] and got[:, 1].tolist() == [0.20, 0.23]


def test_training_outcomes_stop_before_the_forecast_year(monkeypatch):
    import sklearn.ensemble as ensemble

    seen = {}

    class Flat:
        def __init__(self, **_):
            pass

        def fit(self, x, y):
            seen["last"] = x[-1, 0]
            return self

        def predict(self, x):
            return np.zeros(len(x))

    monkeypatch.setattr(ensemble, "HistGradientBoostingRegressor", Flat)
    monkeypatch.setattr(model, "WARMUP_BARS", 10)
    years = np.repeat([2014, 2015], 5000)
    study._SHARED.update(x=np.arange(10000.0)[:, None], value=[np.zeros(10000)] * 2, years=years, purge=max(288, 276 + 12))
    study._forecast((1, "five_years", 2015))
    assert 4000 < seen["last"] < 5000 - 276


def test_success_needs_every_part():
    good = {k: dict(mean_r=0.1, long_mean_r=0.05, mean_r_975=[0.01, 0.2]) for k in horizons.SPANS}
    assert study.verdict(good)["success"]
    for span, key, bad in (("all", "mean_r_975", [-0.01, 0.2]), ("2022-2024", "mean_r", -0.01), ("all", "long_mean_r", 0.2)):
        case = copy.deepcopy(good)
        case[span][key] = bad
        assert not study.verdict(case)["success"]
