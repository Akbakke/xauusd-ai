"""Next open to a later close and nothing between, clear moves in learning only, limits from before the test, and the locked demands."""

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
    assert (cfg.train_months, cfg.twins, cfg.keep, cfg.longest, cfg.first_test, cfg.end, cfg.mirror, cfg.overlap_weights) == (0, 0.85, 18, 48, "2016-01-01", "2026-07-01", True, False)
    assert cm.HORIZONS == {"15m": 3, "30m": 6, "1h": 12, "4h": 48} and cm.MAIN == 0.4 == cm.FILTERS[0]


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


def test_limits_use_every_bar_before_the_test_and_not_only_the_clear_ones(fold):
    parts, size = fold
    told, _ = cm.one_fold((parts, "1h", 0.4))
    quiet = size.copy()
    quiet[parts.calibrate] *= 1e-6  # no clear move left there, but the bars are the same
    cm._SHARED["size"] = {"1h": quiet}
    pd.testing.assert_frame_equal(cm.one_fold((parts, "1h", 0.4))[0], told)
    cm._SHARED["size"] = {"1h": size}


def test_the_judge():
    n = 8000
    move = np.where(np.arange(n) % 4 == 0, -1.0, 1.0)  # up three times of four
    move[1] = 0.0
    out = cm.Outcome(move, move / 2, np.full(n, 0.25), np.ones(n, bool))
    year = np.repeat([2018, 2023, 2024, 2025], n // 4)
    q = cm.judge(np.arange(n), np.ones(n, np.int8), out, np.full(n, 2.0), year, np.arange(n) // 40)
    assert q["all"]["right"] == pytest.approx(0.75, abs=2e-4) and q["all"]["over"] == 0 and q["2016-2021"]["right"] < q["2022-2024"]["right"] == 0.75
    assert q["2022-2024"]["usd"] == 0.5 and q["2022-2024"]["left_usd"] == 0.25 and q["2022-2024"]["left_atr"] == 0.125 and q["2022-2024"]["atr_without_drift"] == 0
    assert cm.verdict(q) == dict(FINDS_DIRECTION=False, PAYS_SPREAD=True)
    perfect = cm.judge(np.arange(n), np.sign(move).astype(np.int8), out, np.full(n, 2.0), year, np.arange(n) // 40)
    assert cm.verdict(perfect) == dict(FINDS_DIRECTION=True, PAYS_SPREAD=True) and perfect["all"]["right"] == 1
    assert cm.verdict({k: v for k, v in perfect.items() if k != "2025-2026H1"}) == dict(FINDS_DIRECTION=False, PAYS_SPREAD=False)
