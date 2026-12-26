"""A level is tested where it was drawn, nothing later is used, and both sides look the same to the model."""

import numpy as np
import pandas as pd
import pytest

from gx1.audit import level_test_study_v1 as study
from gx1.features import level_tests_v1 as levels
from gx1.models import native_m5_selective_direction_v1 as model
from tests.test_native_m5_selective_direction_v1 import bars


@pytest.fixture(scope="module")
def data():
    return bars(14000)


@pytest.fixture(scope="module")
def tests(data):
    return levels.find(data)


def test_levels_are_known_before_use(data):
    h, low = data.high.to_numpy(), data.low.to_numpy()
    born = levels.births(data)
    assert {levels.KINDS[b[2]] for b in born} == set(levels.KINDS) - {"ROUND"}
    for first, price, _, last in born:
        assert last >= first and (h[:first] == price).any() | (low[:first] == price).any()


def test_later_bars_change_no_earlier_test(data, tests):
    part = levels.find(data[:10000].reset_index(drop=True))
    early = tests[tests.row < 9950].reset_index(drop=True)
    assert len(early) > 100
    pd.testing.assert_frame_equal(early, part[part.row < 9950].reset_index(drop=True))
    base = model.features(data)
    whole, _ = levels.fields(data, base, early)
    cut = data[:10000].reset_index(drop=True)
    pd.testing.assert_frame_equal(whole, levels.fields(cut, model.features(cut), early)[0])


def test_every_test_comes_from_a_distance_and_touches(data, tests):
    h, low, u = data.high.to_numpy(), data.low.to_numpy(), model.h1_atr(data)
    for r in tests.itertuples():
        i = int(r.row)
        assert low[i] - 0.1 * u[i] <= r.level <= h[i] + 0.1 * u[i]
        before = slice(max(i - levels.LOOK, 0), i)
        away = r.level - low[before].min() if r.way > 0 else h[before].max() - r.level
        hour = slice(i - levels.QUIET, i)
        assert away >= 0.5 * u[i] and (h[hour].max() < r.level if r.way > 0 else low[hour].min() > r.level)


def test_sham_levels_are_elsewhere(data, tests):
    sham = levels.find(data, sham=True)
    assert 0.5 < len(sham) / len(tests) < 2
    assert len(set(sham.level.round(4)) & set(tests.level.round(4))) < 0.02 * len(tests)


def test_a_mirrored_market_gives_mirrored_fields():
    x = pd.DataFrame({"ret1": [0.5], "ema20_m5": [1.0], "rsi_m5": [0.8], "donch_h1": [0.9], "clv_m5": [0.7], "body_m5": [0.4], "rng_m5": [0.3],
                      "pdh": [-1.0], "pdl": [3.0], "hs": [0.2]})
    y = levels.turned(x, np.array([-1]))
    assert y.iloc[0].tolist() == pytest.approx([-0.5, -1, 0.2, 0.1, 0.3, -0.4, 0.3, -3, 1, 0.2])
    pd.testing.assert_frame_equal(levels.turned(y, np.array([-1])), x, check_exact=False)
    pd.testing.assert_frame_equal(levels.turned(x, np.array([1])), x)


def test_outcomes_stop_before_the_year(monkeypatch):
    import sklearn.ensemble as ensemble

    seen = {}

    class Flat:
        def __init__(self, **k):
            seen.update(k)

        def fit(self, x, y):
            seen.update(first=x[0, 0], last=x[-1, 0], columns=x.shape[1])
            return self

        def predict_proba(self, x):
            return np.full((len(x), 2), 0.5)

    monkeypatch.setattr(ensemble, "HistGradientBoostingClassifier", Flat)
    row = np.arange(0, 60000, 10)
    study._SHARED.update(x=np.c_[row, np.zeros((6000, 3))], row=row, years=np.repeat([2014, 2015], 3000), known=2, ONE_HOUR=(np.ones(6000), 288))
    study._forecast(("ONE_HOUR", "PLAIN", 2015))
    assert seen["first"] == 20010 and seen["last"] == 30000 - 288 - 2 and seen["columns"] == 2 and seen["min_samples_leaf"] == 100
    study._forecast(("ONE_HOUR", "LEVELS", 2015))
    assert seen["columns"] == 4


def test_only_a_real_gain_counts():
    rng, years = np.random.default_rng(2), np.repeat(np.array(study.YEARS), 3000)
    side, noise = rng.choice([-1, 1], len(years)), rng.normal(0, 1, len(years))
    p = {v: 1 / (1 + np.exp(-0.3 * (g * side + noise))) for v, g in dict(LEVELS=0.5, PLAIN=0.1, TODAY=0.1, MIX=0.1).items()}
    got = study.judge(p, side, np.ones(len(years), bool), years, np.arange(len(years)) // 230)
    assert got["helps"] == {"LEVELS": True, "MIX": False} and got["surest_10_percent"]["all"]["MIX_minus_TODAY"]["skill"] == 0
