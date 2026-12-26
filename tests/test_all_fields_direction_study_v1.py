"""Training stops one horizon before the forecast year, and only a real gain counts as help."""

import numpy as np
import pytest

from gx1.audit import all_fields_direction_study_v1 as study


@pytest.mark.parametrize("variant", ["BASE", "ALL"])
def test_outcomes_stop_before_the_year_and_base_sees_only_its_columns(monkeypatch, variant):
    import sklearn.ensemble as ensemble

    seen = {}

    class Flat:
        def __init__(self, **k):
            seen["draw"] = k.get("max_features")

        def fit(self, x, y):
            seen.update(last=x[-1, 0], columns=x.shape[1], up=y.mean())
            return self

        def predict_proba(self, x):
            return np.full((len(x), 2), 0.5)

    monkeypatch.setattr(ensemble, "HistGradientBoostingClassifier", Flat)
    row = np.arange(0, 6000, 3)
    side = np.where(np.arange(2000) % 2, 1, -1)
    side[900] = 0
    study._SHARED.update(x=np.c_[row, np.zeros((2000, 4))], side=side, years=np.repeat([2016, 2017], 1000), row=row, base=2, purge=288)
    study._forecast((variant, 2017))
    assert seen["last"] == 3000 - 288 - 3 and (seen["columns"], seen["draw"]) == ((2, None) if variant == "BASE" else (5, 0.1))
    assert seen["up"] != 0.5  # the undecided row is not learned from


def made(gain):
    rng = np.random.default_rng(2)
    n = 6000
    years = np.repeat(np.array(study.YEARS), n)
    side = rng.choice([-1, 1], len(years)).astype(np.int8)
    noise = rng.normal(0, 1, len(years))
    p = {v: 1 / (1 + np.exp(-0.3 * (g * side + noise))) for v, g in dict(BASE=0.1, ALL=0.1 + gain, TODAY=0.1, MIX=0.1).items()}
    return p, side, np.ones(len(years), bool), years, np.arange(len(years)) // 460


def test_only_a_real_gain_counts():
    better = study.compare(*made(0.4))
    assert better["fields_help"] == {"ALL_minus_BASE": True, "MIX_minus_TODAY": False}
    same = study.compare(*made(0.0))["surest_10_percent"]["all"]
    assert same["ALL_minus_BASE"] == dict(skill=0.0, skill_992=[0.0, 0.0])


def test_always_up_in_a_rising_market_has_no_skill():
    p, side, resolved, years, block = made(0.0)
    side = np.where(np.random.default_rng(3).random(len(side)) < 0.7, 1, -1).astype(np.int8)
    p = {v: 0.6 + 0.1 * np.random.default_rng(4).random(len(side)) for v in p}
    page = study.compare(p, side, resolved, years, block)["every_decided_row"]["all"]["ALL"]
    assert page["up_calls_percent"] == 100 and page["hit_percent"] > 65 and abs(page["skill"]) < 1e-6
