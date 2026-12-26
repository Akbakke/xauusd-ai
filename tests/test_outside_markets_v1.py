"""Outside prices are used only after their hour has ended, and the arithmetic matches a slow calculation."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from gx1.audit import outside_markets_study_v1 as study
from gx1.features import outside_markets_v1 as outside
from gx1.scripts import run_selective_direction_v1 as run
from tests.test_native_m5_selective_direction_v1 import bars


def markets(data, seed=5):
    ends = outside.gold_hours(data).index
    rng = np.random.default_rng(seed)
    return {k: pd.Series(np.cumsum(rng.normal(0, 1e-3, len(ends))), ends) for k in outside.MARKETS}


@pytest.fixture(scope="module")
def world():
    data = bars(20000)
    return data, markets(data)


def test_a_price_counts_only_after_its_hour_has_ended(world):
    data, others = world
    base = outside.fields(data, others)
    end = others["eur"].index[1200]
    changed = {k: s.copy() for k, s in others.items()}
    changed["eur"].iloc[1200] += 0.01
    differs = (outside.fields(data, changed).fillna(9) != base.fillna(9)).any(axis=1).to_numpy()
    known = data.time + pd.Timedelta("5min")
    assert differs.any() and known[differs].min() == end


def test_later_gold_and_later_outside_prices_change_nothing(world):
    data, others = world
    cut = 15000
    changed = data.copy()
    changed.loc[cut:, ["open", "high", "low", "close"]] *= 1.2
    now = data.time[cut - 1] + pd.Timedelta("5min")
    later = {k: s.where(s.index <= now, s + 1) for k, s in others.items()}
    a, b = outside.fields(data, others)[:cut], outside.fields(changed, later)[:cut]
    pd.testing.assert_frame_equal(a, b)


def test_unexplained_move_matches_a_direct_regression_on_earlier_hours():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1400, 5))
    y = x @ np.array([0.5, -0.3, 0.2, 0.6, 0.0]) + rng.normal(0, 0.3, 1400)
    x[700, 2] = np.nan
    got = outside.unexplained(y, x)
    for t in (900, 1399):
        a, b = x[t - outside.MEMORY : t], y[t - outside.MEMORY : t]
        ok = np.isfinite(a).all(1)
        a, b = a[ok], b[ok]
        w = np.linalg.solve(a.T @ a / len(a) + outside.RIDGE * np.eye(5), a.T @ b / len(a))
        np.testing.assert_allclose(got[t], y[t] - x[t] @ w, atol=1e-9)
    assert np.isnan(got[700]) and np.isnan(got[:200]).all() and np.nanstd(got[900:]) < 0.5


def test_span_is_the_scaled_sum_of_hourly_moves(world):
    data, others = world
    hours = outside.table(outside.gold_hours(data), others)
    move = others["silver"].diff().to_numpy()
    unit = [np.sqrt(np.mean(move[i - outside.MEMORY : i] ** 2)) for i in range(1297, 1301)]
    np.testing.assert_allclose(hours["silver_4h"].iloc[1300], np.sum(move[1297:1301] / unit) / 2, rtol=1e-9)


def test_a_market_silent_for_more_than_three_hours_is_missing(world):
    data, others = world
    ends = others["spx"].index
    quiet = others["spx"].drop(ends[1000:1010])
    got = outside.on_hours(quiet, ends)
    gaps = (ends - ends[999])[1000:1010] <= outside.OLDEST
    assert np.array_equal(np.isfinite(got[1000:1010]), gaps) and np.isfinite(got[1010])


def test_sham_is_the_same_markets_later(world):
    data, others = world
    a, b = outside.fields(data, others), outside.fields(data, others, study.DELAY)
    assert list(a) == list(b) and len(a.columns) == 26
    pd.testing.assert_series_equal(a.gold_since_hour, b.gold_since_hour)
    assert not np.allclose(a.eur_24h[-2000:], b.eur_24h[-2000:], equal_nan=True)


def test_success_needs_every_part_of_the_rule():
    gap = {k: dict(difference=np.float64(1), week_block_95=[0.1, 2.0]) for k in ("all", *run.PERIODS)}
    good = {"OUTSIDE": {"minus_TREES": {"surest_10_percent": gap}, "surest_10_percent": {"all": dict(hit_percent=61.0)}},
            "SHAM": {"surest_10_percent": {"all": dict(hit_percent=60.0)}}}
    assert study.verdict(good)["success"] and json.dumps(study.verdict(good))
    for path, bad in ((("all", "week_block_95"), [-0.1, 2.0]), (("2022-2024", "difference"), -0.1)):
        case = copy.deepcopy(good)
        case["OUTSIDE"]["minus_TREES"]["surest_10_percent"][path[0]][path[1]] = bad
        assert not study.verdict(case)["success"]
    good["SHAM"]["surest_10_percent"]["all"]["hit_percent"] = 61.0
    assert not study.verdict(good)["success"]
