"""Next open to a later close and nothing between, clear moves in learning only on 1h and 4h, the move itself learned, limits from before the test."""

import numpy as np
import pandas as pd
import pytest

from gx1.gbdt.splits import Fold
from gx1.setups import close_model as cm


def tape(close, open_=None, spread=0.4, start="2024-01-02"):
    close = np.asarray(close, float)
    open_ = np.r_[close[0], close[:-1]] if open_ is None else np.asarray(open_, float)
    bars = pd.DataFrame(dict(time=pd.date_range(start, periods=len(close), freq="5min", tz="UTC"), open=open_, close=close))
    for k in ("open", "close"):
        bars[f"bid_{k}"], bars[f"ask_{k}"] = bars[k] - spread / 2, bars[k] + spread / 2
    return bars


def test_a_fall_on_the_way_does_not_matter():
    """The user's example: down in bar 2, closed 13 up in bar 3."""
    bars = tape([2000, 2001, 1960, 2014, 2014, 2014], [2000, 2001, 2001, 1960, 2014, 2014])
    bars["low"], bars["high"] = [2000, 2001, 1900, 1960, 2014, 2014], 2100.0
    out = cm.outcome(bars, np.full(6, 10.0), 3)
    assert out.move[0] == 13 and out.size[0] == 1.3 and out.cost[0] == pytest.approx(0.4)
    pd.testing.assert_series_equal(pd.Series(cm.outcome(bars.assign(low=0.0, high=9e9), np.full(6, 10.0), 3).move), pd.Series(out.move))


def test_starts_at_the_next_open_and_not_at_the_close():
    bars = tape([10, 10, 10, 10, 10, 10], [10, 12, 10, 10, 10, 10])
    out = cm.outcome(bars, np.ones(6), 3)
    assert out.move[0] == -2 and out.move[1] == 0 and not out.known[3:].any() and np.isnan(out.move[3:]).all()


def test_no_outcome_over_a_weekend():
    bars = tape(np.arange(20.0) + 100)
    bars.loc[10:, "time"] += pd.Timedelta("48h")
    known = cm.outcome(bars, np.ones(20), 3).known
    assert known[:7].all() and not known[7:10].any() and known[10:17].all()


def test_only_clear_moves_are_learned():
    size = np.array([0.5, -0.3, np.nan, -0.41, 0.4, 0.0])
    assert cm.learnable(np.arange(6), size, 0.4).tolist() == [0, 3] and cm.learnable(np.arange(6), size, 0.0).tolist() == [0, 1, 3, 4]
    many = cm.learnable(np.arange(3 * cm.MOST_ROWS), np.ones(3 * cm.MOST_ROWS), 0.4)
    assert len(many) == cm.MOST_ROWS and many[-1] == 3 * cm.MOST_ROWS - 3


def test_settings():
    cfg = cm.settings()
    assert (cfg.train_months, cfg.twins, cfg.keep, cfg.longest, cfg.first_test, cfg.end, cfg.mirror, cfg.overlap_weights, cfg.target) == (0, 0.85, 18, 48, "2016-01-01", "2026-07-01", True, False, "MOVE")
    assert cm.HORIZONS == {"15m": 3, "30m": 6, "1h": 12, "4h": 48} and cm.MAIN == {"15m": 0.0, "30m": 0.0, "1h": 0.4, "4h": 0.4}
    assert cm.FILTERS["15m"] == cm.FILTERS["30m"] == (0.0,)  # no filter at all on the short ones


@pytest.fixture(scope="module")
def fold():
    rng, n = np.random.default_rng(5), 16000
    x = rng.normal(size=(n, 4)).astype(np.float32)
    size = 0.5 * x[:, 0] + rng.normal(size=n)
    cfg = cm.settings()
    cfg = cm.replace(cfg, lightgbm=dict(cfg.lightgbm, n_estimators=60), catboost=dict(cfg.catboost, iterations=60))
    cm._SHARED.update(cfg=cfg, x=x, z=-x, names=list("abcd"), size={"1h": size})
    return Fold("t", np.arange(8000), np.arange(8000, 10000), np.arange(10000, 13000), np.arange(13000, n)), size


def test_every_test_bar_is_told_and_later_prices_change_nothing(fold):
    parts, size = fold
    told, note = cm.one_fold((parts, "1h", 0.4))
    assert note["learned"] == (np.abs(size[:8000]) > 0.4).sum() and note["chosen"] == list("abcd")
    both = told[told.version == "BOTH"]
    assert np.array_equal(both.row, parts.test) and 0.07 < (both.top10 != 0).mean() < 0.13 and 0.03 < (both.top5 != 0).mean() < 0.07
    assert ((both.top10 * size[both.row]) > 0)[both.top10 != 0].mean() > 0.7
    spoiled = size.copy()
    spoiled[parts.test] = -9.0
    cm._SHARED["size"] = {"1h": spoiled}
    pd.testing.assert_frame_equal(cm.one_fold((parts, "1h", 0.4))[0], told)
    cm._SHARED["size"] = {"1h": size}


def test_the_expected_move_belongs_to_the_kind_on_its_row(fold):
    parts, size = fold
    told, _ = cm.one_fold((parts, "1h", 0.4))
    kinds = {v: t.expected.to_numpy() for v, t in told.groupby("version")}
    assert np.allclose(kinds["BOTH"], (kinds["LIGHTGBM"] + kinds["CATBOOST"]) / 2, atol=1e-6) and not np.allclose(kinds["LIGHTGBM"], kinds["CATBOOST"])
    for v, t in told.groupby("version"):
        assert (t.top10 * t.expected)[t.top10 != 0].min() > 0 and np.corrcoef(t.expected, size[t.row])[0, 1] > 0.3


def test_limits_use_every_bar_before_the_test_and_not_only_the_clear_ones(fold):
    parts, size = fold
    told, _ = cm.one_fold((parts, "1h", 0.4))
    quiet = size.copy()
    quiet[parts.calibrate] *= 1e-6  # no clear move left there, but the bars are the same
    cm._SHARED["size"] = {"1h": quiet}
    pd.testing.assert_frame_equal(cm.one_fold((parts, "1h", 0.4))[0], told)
    cm._SHARED["size"] = {"1h": size}


def test_it_learns_the_size_and_not_only_the_side():
    """One field tells the side of many small moves, another the side of a few large ones. Only the large ones pay."""
    rng, n = np.random.default_rng(8), 16000
    x = rng.normal(size=(n, 2)).astype(np.float32)
    large = rng.random(n) < 0.1
    size = np.where(large, 2.5 * np.sign(x[:, 1]), 0.05 * np.sign(x[:, 0])) + rng.normal(0, 0.01, n)
    x[:, 1] = np.where(large, x[:, 1], 0)
    cfg = cm.settings()
    cfg = cm.replace(cfg, lightgbm=dict(cfg.lightgbm, n_estimators=60), catboost=dict(cfg.catboost, iterations=60))
    cm._SHARED.update(cfg=cfg, x=x, z=-x, names=list("ab"), size={"15m": size})
    told, _ = cm.one_fold((Fold("t", np.arange(8000), np.arange(8000, 10000), np.arange(10000, 13000), np.arange(13000, n)), "15m", 0.0))
    top = told[(told.version == "BOTH") & (told.top5 != 0)]
    assert large[top.row].mean() > 0.95 and (top.top5 * size[top.row]).mean() > 2
