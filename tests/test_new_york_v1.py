"""New York time with its own summer time, days that end 17:00 there, and a yesterday that is a whole day."""

import numpy as np
import pandas as pd

from gx1.features import new_york
from gx1.gbdt import data


def tape(first="2024-01-01", last="2024-05-01"):
    time = pd.date_range(first, last, freq="5min", tz="UTC")
    ny = new_york.local(time)
    ny.index = time
    open_ = ~((ny.dt.hour == 17) | ((ny.dt.dayofweek == 4) & (ny.dt.hour >= 17)) | (ny.dt.dayofweek == 5) | ((ny.dt.dayofweek == 6) & (ny.dt.hour < 18)))
    time = time[open_.to_numpy()]
    rng = np.random.default_rng(1)
    close = 2000 + np.cumsum(rng.normal(0, 1, len(time)))
    start = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(time=time, open=start, high=np.maximum(start, close) + rng.random(len(time)), low=np.minimum(start, close) - rng.random(len(time)), close=close, volume=rng.integers(5, 99, len(time)).astype(float)))


def test_the_same_new_york_minute_in_winter_and_summer_time():
    """The US changed 10 March 2024 and Europe 31 March. A UTC clock is an hour off for months."""
    times = pd.DatetimeIndex(["2024-03-08 13:30", "2024-03-11 12:30", "2024-07-01 12:30", "2024-11-04 13:30"], tz="UTC")
    assert new_york.minute(times).tolist() == [8 * 60 + 30] * 4


def test_sunday_evening_is_monday_and_the_day_turns_at_five():
    times = pd.DatetimeIndex(["2024-01-07 23:00", "2024-01-08 21:55", "2024-01-08 23:00", "2024-06-10 20:55", "2024-06-10 22:00"], tz="UTC")
    assert new_york.weekday(times).tolist() == [0, 0, 1, 0, 1]
    assert new_york.trading_day(times).tolist() == [0, 0, 1, 2, 3]


def test_yesterday_is_the_last_whole_day_and_never_todays():
    bars = tape()
    day, (high, low) = new_york.trading_day(bars.time), new_york.yesterday(bars)
    assert np.isnan(high[day == 0]).all()
    for d in (3, 20, 60):
        on = day == d
        assert (high[on] == bars.high[day == d - 1].max()).all() and (low[on] == bars.low[day == d - 1].min()).all()
    changed = bars.copy()
    changed.loc[day == 20, "high"] += 500
    assert (new_york.yesterday(changed)[0][day == 20] == high[day == 20]).all() and (new_york.yesterday(changed)[0][day == 21] > high[day == 21]).all()


def test_a_short_holiday_is_not_yesterday():
    bars = tape()
    day = new_york.trading_day(bars.time)
    kept = bars[(day != 20) | (np.cumsum(day == 20) <= 99)].reset_index(drop=True)
    d = new_york.trading_day(kept.time)
    assert (d == 20).sum() == 99
    assert (new_york.yesterday(kept)[0][d == 21] == bars.high[day == 19].max()).all()
    more = bars[(day != 20) | (np.cumsum(day == 20) <= 100)].reset_index(drop=True)
    d = new_york.trading_day(more.time)
    assert (new_york.yesterday(more)[0][d == 21] == more.high[d == 20].max()).all()


def test_the_61_fields_use_this_clock_and_these_days():
    bars = tape()
    x, minute = data.fields(bars), new_york.minute(bars.time)
    angle = np.arctan2(x.hs, x.hc) % (2 * np.pi) * 720 / np.pi
    assert x.shape[1] == 61 and np.abs((angle - minute + 720) % 1440 - 720).max() < 0.01
    assert x.dow.tolist() == new_york.weekday(bars.time).tolist()
    high, low = new_york.yesterday(bars)
    ok = np.isfinite(x.pdh) & np.isfinite(high)
    assert (np.sign(x.pdh[ok]) == np.sign((bars.close - high)[ok])).all() and (np.sign(x.pdl[ok]) == np.sign((bars.close - low)[ok])).all() and ok.mean() > 0.9
