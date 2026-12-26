"""Mondays look back at Friday, mirrored trees are symmetric, training stops in time and a changed model is refused."""

import json

import numpy as np
import pandas as pd
import pytest

from gx1.models import native_m5_selective_direction_v1 as v1
from gx1.models import native_m5_selective_direction_v2 as model
from gx1.scripts import build_selective_direction_v2 as build
from tests.test_native_m5_selective_direction_v1 import bars


def trading_week(n=9000):
    data = bars(n, start="2024-01-02")
    day, hour = data.time.dt.dayofweek, data.time.dt.hour
    return data[~((day == 5) | ((day == 6) & (hour < 23)) | ((day == 4) & (hour >= 22)))].reset_index(drop=True)


def test_mondays_look_back_at_friday_and_tuesdays_at_sunday_evening_too():
    data = trading_week()
    old, new = v1.features(data), model.features(data)
    day = data.time.dt.dayofweek.to_numpy()
    same = [c for c in old if c not in ("pdh", "pdl")]
    pd.testing.assert_frame_equal(old[same], new[same])
    late = np.arange(len(data)) > 1500
    for k in ("pdh", "pdl"):
        np.testing.assert_allclose(new[k][late & (day > 1)], old[k][late & (day > 1)], rtol=1e-6)
    tuesday = late & (day == 1)
    assert (new.pdh[tuesday] <= old.pdh[tuesday] + 1e-6).all() and (new.pdl[tuesday] >= old.pdl[tuesday] - 1e-6).all()
    i = np.flatnonzero(late & (day == 0))[100]
    date = data.time[i].floor("D")
    friday = data[data.time.dt.floor("D") == date - pd.Timedelta(days=3)]
    vol = np.sqrt((np.log(data.close).diff() ** 2).rolling(276).mean())[i]
    assert new.pdh[i] == pytest.approx((data.close[i] - friday.high.max()) / data.close[i] / vol, rel=1e-4)
    assert abs(new.pdh[i] - old.pdh[i]) > 1e-3


def test_later_bars_change_nothing():
    data = trading_week()
    pd.testing.assert_frame_equal(model.features(data)[:6000], model.features(data[:6000]))


def learned(arm, seed=3, n=30000):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(0, 1, (n, 2)).astype("float32"), columns=["ret1", "volz"])
    side = np.where(rng.random(n) < 1 / (1 + np.exp(-x.ret1 - 0.7)), 1, -1)  # a market that mostly rises
    z = model.turned(x.assign(pdh=0, pdl=0))[["ret1", "volz"]]
    return model.fit(x.to_numpy(), z.to_numpy(), side, np.arange(n), arm), x.to_numpy(), z.to_numpy()


def test_mirrored_trees_have_no_lean_and_plain_trees_do():
    for arm in model.ARMS:
        trees, x, z = learned(arm)
        p, q = model.chance_up(trees, x, z, arm), model.chance_up(trees, z, x, arm)
        assert np.corrcoef(p, x[:, 0])[0, 1] > 0.8
        assert np.allclose(p + q, 1) if arm == "MIRROR" else p.mean() > 0.6


@pytest.mark.parametrize("horizon", model.HORIZONS)
def test_training_stops_one_horizon_before_the_year(horizon):
    years, side = np.repeat(np.arange(2010, 2016), 10000), np.ones(60000)
    rows = model.fit_rows(years, side, 50000, "five_years", 2015, horizon)
    assert rows[-1] + model.HORIZONS[horizon][0] < 50000 - 200 and rows[0] == v1.WARMUP_BARS + 1
    assert years[model.fit_rows(years, side, 50000, "five_years", 2018, horizon)[0]] == 2013


def test_the_decision_needs_both_horizons_and_no_bad_period():
    def page(low, sure):
        return dict(every_bar=dict(all=dict(MIX_minus_TODAY=dict(skill_9875=[low, 1]))), helps=dict(MIX=False),
                    surest_10_percent={k: dict(MIX_minus_TODAY=dict(skill=v)) for k, v in sure.items()})

    good = page(0.1, dict(all=0.5, late=-0.9))
    assert build.decide(dict(a=good, b=good))["NEXT_MODEL"]
    for bad in (page(-0.1, dict(all=0.5, late=1)), page(0.1, dict(all=-0.1, late=1)), page(0.1, dict(all=0.5, late=-1.1))):
        assert not build.decide(dict(a=good, b=bad))["NEXT_MODEL"]


def test_a_stored_model_gives_the_same_call_and_a_changed_one_is_refused(tmp_path):
    import joblib
    import sklearn

    data = trading_week()
    x = model.features(data)
    side = np.where(np.random.default_rng(1).random(len(x)) < 0.5, 1, -1)
    fits = {h: {p: model.fit(x.to_numpy(), model.turned(x).to_numpy(), side, np.arange(len(x)), p[1]) for p in model.PARTS} for h in model.HORIZONS}
    joblib.dump(fits, tmp_path / "MODEL.joblib")
    manifest = dict(schema=build.SCHEMA, model=dict(sha256=build.run.sha((tmp_path / "MODEL.joblib").read_bytes())), features=list(x), sklearn=sklearn.__version__,
                    limits={h: dict(SURE_10=0.0, SURE_2=1.0) for h in fits},
                    source={build.Path(m.__file__).name: build.run.sha(build.Path(m.__file__).read_bytes()) for m in build.SOURCES})
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    got, want = build.newest(tmp_path, data), model.forecast(fits, x)
    for h, v in got.items():
        assert v["p_up"] == pytest.approx(want[h][-1]) and v["call"] == ("UP" if want[h][-1] > 0.5 else "DOWN") and v["tier"] == 1
    (tmp_path / "MODEL.joblib").write_bytes(b"other")
    with pytest.raises(ValueError, match="MODEL_IDENTITY"):
        build.newest(tmp_path, data)
