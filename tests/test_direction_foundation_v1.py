"""Foundation fields are causal, follow local clocks through daylight saving, and match a slow direct calculation."""

import numpy as np
import pandas as pd
import pytest

from gx1.features import direction_foundation_v1 as found
from gx1.models import native_m5_selective_direction_v1 as model
from tests.test_native_m5_selective_direction_v1 import bars


@pytest.fixture(scope="module")
def market():
    """Nine weeks across both daylight-saving changes in March 2024, closed 17-18 New York and in weekends."""
    b = bars(18000, start="2024-02-05 00:00")
    ny = b.time.dt.tz_convert("America/New_York")
    late = ny.dt.hour + ny.dt.dayofweek * 24
    b = b[(ny.dt.hour != 17) & ~((late >= 4 * 24 + 17) & (late < 6 * 24 + 18))].reset_index(drop=True)
    return b, found.fields(b)


def test_removing_the_future_changes_nothing(market):
    b, x = market
    for cut in (9000, 9001, 11111, 12000):
        part = found.fields(b.iloc[:cut].reset_index(drop=True))
        pd.testing.assert_frame_equal(part, x.iloc[:cut], check_exact=False, rtol=1e-5, atol=1e-5)


def test_values_match_a_direct_calculation(market):
    b, x = market
    unit, ny = model.h1_atr(b), b.time.dt.tz_convert("America/New_York")
    trading_day = (ny.dt.tz_localize(None) + pd.Timedelta(hours=7)).dt.date
    london = b.time.dt.tz_convert("Europe/London")
    checked = 0
    for i in np.random.default_rng(2).integers(6000, len(b), 60):
        today = b.iloc[: i + 1][(trading_day == trading_day[i])[: i + 1]]
        days = sorted(set(trading_day[: i + 1]))
        before, c = b[trading_day == days[-2]], b.close[i]
        assert x.day_from_high[i] == pytest.approx((c - today.high.max()) / unit[i], abs=1e-3)
        assert x.day_move[i] == pytest.approx((c - today.open.iloc[0]) / unit[i], abs=1e-3)
        assert x.previous_day_low[i] == pytest.approx(np.clip((c - before.low.min()) / unit[i], -30, 30), abs=1e-3)
        asia = today[(london[today.index].dt.hour < 8) | (london[today.index].dt.date < days[-1])]
        assert x.asia_from_low[i] == pytest.approx(np.clip((c - asia.low.min()) / unit[i], -30, 30), abs=1e-3)
        paid = ((today.high + today.low + today.close) / 3 * today.volume).sum() / today.volume.sum()
        assert x.day_vwap[i] == pytest.approx((c - paid) / unit[i], abs=1e-3)
        last = b.iloc[i - 275 : i + 1]
        assert x.window_24h_from_high[i] == pytest.approx((c - last.high.max()) / unit[i], abs=1e-3)
        newyork = today[(ny[today.index].dt.hour >= 8) & (ny[today.index].dt.hour < 17)]
        if len(newyork):
            assert x.newyork_move[i] == pytest.approx((c - newyork.open.iloc[0]) / unit[i], abs=1e-3)
            checked += 1
        else:
            assert np.isnan(x.newyork_move[i])
    assert checked > 10


def test_days_and_phases_follow_local_time(market):
    b, _ = market
    day, _, phase, ny_minute, london_minute = found.clocks(b)
    assert set(pd.DatetimeIndex(day).dayofweek) == {0, 1, 2, 3, 4}  # Sunday evening belongs to Monday
    sunday = b.time.dt.tz_convert("America/New_York").dt.dayofweek == 6
    assert (pd.DatetimeIndex(day[sunday]).dayofweek == 0).all()
    assert (ny_minute[phase == 2].min(), ny_minute[phase == 2].max()) == (480, 1015)
    assert london_minute[phase == 1].min() == 480
    start = pd.Series(b.time[phase == 1].dt.hour.to_numpy()).groupby(day[phase == 1]).min()
    assert set(start[:"2024-03-29"]) == {8} and set(start["2024-04-01":]) == {7}  # London clock change 31 March


def test_yesterdays_same_time_move(market):
    b, x = market
    _, _, _, ny_minute, _ = found.clocks(b)
    lc = np.log(b.close.to_numpy())
    i = 9000
    j = np.flatnonzero(ny_minute[:i] == ny_minute[i])[-1]
    scale = pd.Series(np.diff(lc[: i + 1])).iloc[-5520:].std() * 12**0.5
    assert x.slot_yesterday_move[i] == pytest.approx(np.clip((lc[j + 12] - lc[j]) / scale, -8, 8), rel=1e-3)


def test_m5_lines_are_causal_and_exist_on_most_bars(market):
    b, _ = market
    b = b.iloc[:7000].reset_index(drop=True)
    whole, part = found.m5_lines(b, 1), found.m5_lines(b.iloc[:5000].reset_index(drop=True), 1)
    pd.testing.assert_frame_equal(part, whole.iloc[:5000])
    assert (whole.m5_geomline_above_active_count.iloc[500:] > 0).mean() > 0.8


def test_m5_lines_restart_each_year_from_the_warmup():
    b = bars(12000, start="2023-12-01 00:00")
    years = b.time.dt.year.to_numpy()
    cut = np.searchsorted(years, 2024)
    alone = found._lines((b.iloc[cut - found.LINE_WARMUP :].reset_index(drop=True), found.LINE_WARMUP))
    np.testing.assert_array_equal(found.m5_lines(b, 2).to_numpy()[cut:], alone)


def test_window_extreme_age_and_new_york_open(market):
    b, x = market
    unit, ny = model.h1_atr(b), b.time.dt.tz_convert("America/New_York")
    minute = ny.dt.hour * 60 + ny.dt.minute
    day = (ny.dt.tz_localize(None) + pd.Timedelta(hours=7)).dt.date
    opened = 0
    for i in np.random.default_rng(8).integers(6000, len(b), 80):
        for name, m in (("24h", 276), ("5d", 1380), ("20d", 5520)):
            high, low = b.high.to_numpy()[i - m + 1 : i + 1], b.low.to_numpy()[i - m + 1 : i + 1]
            assert x[f"window_{name}_high_age"][i] == pytest.approx(np.log1p(np.argmax(high[::-1]) / 12), abs=1e-5)
            assert x[f"window_{name}_low_age"][i] == pytest.approx(np.log1p(np.argmin(low[::-1]) / 12), abs=1e-5)
        cash = b[(day == day[i]) & (minute >= 570) & (minute < 1020) & (b.index <= i)]
        if len(cash):
            assert x.ny_cash_open_move[i] == pytest.approx((b.close[i] - cash.open.iloc[0]) / unit[i], abs=1e-3)
            opened += 1
        else:
            assert np.isnan(x.ny_cash_open_move[i])
    assert opened > 10
