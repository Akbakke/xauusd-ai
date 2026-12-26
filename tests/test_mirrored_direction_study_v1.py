"""A market turned upside down gives the opposite forecast, and no outcome reaches the forecast year."""

import numpy as np
import pytest

from gx1.audit import mirrored_direction_study_v1 as study
from gx1.features import level_tests_v1 as levels
from gx1.models import native_m5_selective_direction_v1 as model
from tests.test_native_m5_selective_direction_v1 import bars


def test_turned_fields_equal_the_fields_of_a_turned_market():
    data = bars(8000)
    flipped = data.copy()
    k = 1e6  # large, so that price differences and log differences agree
    for a, b in (("open", "open"), ("close", "close"), ("high", "low"), ("low", "high")):
        flipped[a] = k - data[b]
        data[b] = k + data[b]
    x, y = model.features(data), model.features(flipped)
    z = levels.turned(x, np.full(len(x), -1))
    for name in ("ret12", "ret276", "ema20_m5", "ema50_h1", "rsi_m15", "donch_h1", "body_h1", "clv_m15", "rng_h1", "v12_276", "pdh", "pdl", "hs"):
        got, want = z[name].to_numpy()[6000:], y[name].to_numpy()[6000:]
        assert np.nanmax(np.abs(got - want)) < 0.05 * max(1, np.nanstd(want)), name


def test_training_is_symmetric_and_stops_before_the_year(monkeypatch):
    import sklearn.ensemble as ensemble

    seen = {}

    class Slope:
        def __init__(self, **k):
            seen.update(k)

        def fit(self, x, y):
            seen.update(up=y.mean(), rows=len(x), last=x[: len(x) // 2, 1].max())
            return self

        def predict_proba(self, x):
            return np.c_[1 - x[:, 0], x[:, 0]]

    monkeypatch.setattr(ensemble, "HistGradientBoostingClassifier", Slope)
    n = 60000
    at, share = np.arange(n), np.random.default_rng(1).random(n)
    side = np.where(np.random.default_rng(2).random(n) < 0.8, 1, -1)
    study._SHARED.update(x=np.c_[share, at], turned=np.c_[1 - share, at], years=np.repeat([2014, 2015], n // 2), ONE_HOUR=(side, 288))
    p = study._forecast(("ONE_HOUR", "all_since_2010", 2015))
    assert seen["up"] == 0.5 and seen["last"] == 30000 - 288 - 1 and seen["min_samples_leaf"] == model.HGB["min_samples_leaf"]
    assert p == pytest.approx(share[30000:])


def test_only_a_real_gain_counts():
    rng, years = np.random.default_rng(2), np.repeat(np.array(study.YEARS), 6000)
    side, noise = rng.choice([-1, 1], len(years)), rng.normal(0, 1, len(years))
    p = {v: 1 / (1 + np.exp(-0.3 * (g * side + noise))) for v, g in dict(TODAY=0.1, MIRROR=0.5, MIX=0.1).items()}
    got = study.judge(p, side, np.ones(len(years), bool), years, np.arange(len(years)) // 460)
    assert got["helps"] == {"MIRROR": True, "MIX": False}
