"""The setup scanner: local clocks, no look ahead, the same rule both ways, and hand-made examples."""

import numpy as np
import pandas as pd
import pytest

from gx1.setups import market, rules, setup_scanner


def tape(first="2026-02-16", last="2026-04-11", seed=3):
    """A random walk on gold's real opening hours, across both changes to summer time."""
    t = pd.Series(pd.date_range(first, last, freq="5min", tz="UTC", inclusive="left"))
    ny = t.dt.tz_convert("America/New_York")
    minute, dow = ny.dt.hour * 60 + ny.dt.minute, ny.dt.dayofweek
    shut = ((minute >= 1020) & (minute < 1080)) | (dow == 5) | ((dow == 4) & (minute >= 1020)) | ((dow == 6) & (minute < 1080))
    t, rng = t[~shut].reset_index(drop=True), np.random.default_rng(seed)
    n = len(t)
    close = 2500 + np.cumsum(rng.standard_t(3, n) * 0.6 * (1 + 2 * rng.random(n // 50 + 1).repeat(50)[:n]))
    open_ = np.r_[2500.0, close[:-1]] + rng.normal(0, 0.03, n)
    high, low = np.maximum(open_, close) + rng.exponential(0.5, n), np.minimum(open_, close) - rng.exponential(0.5, n)
    return pd.DataFrame(dict(time=t, open=open_, high=high, low=low, close=close, volume=rng.integers(50, 500, n)))


@pytest.fixture(scope="module")
def bars():
    return tape()


@pytest.fixture(scope="module")
def seen(bars):
    m = market.read(bars)
    return m, {k: rules.signals(m, m.mirrored(), k) for k in rules.RULES}


@pytest.mark.parametrize("day,shares,metals,london", [("2026-02-18", "14:30", "13:20", "08:00"), ("2026-03-17", "13:30", "12:20", "08:00"), ("2026-04-07", "13:30", "12:20", "07:00")])
def test_openings_follow_summer_time_in_each_place(bars, day, shares, metals, london):
    """Winter, the weeks when only New York has changed, and summer."""
    m = market.read(bars)
    for clock, minute, want in ((m.ny, 570, shares), (m.ny, 500, metals), (m.london, 480, london)):
        at = bars.time[clock == minute]
        assert at[at.dt.strftime("%Y-%m-%d") == day].dt.strftime("%H:%M").tolist() == [want]


def test_fixed_clock_is_an_hour_early_in_winter(bars):
    m = market.read(bars, fixed_utc=True)
    assert set(bars.time[m.ny == 570].dt.strftime("%H:%M")) == {"13:30"} and set(bars.time[m.london == 480].dt.strftime("%H:%M")) == {"07:00"}


def test_the_trading_day_turns_at_five_in_new_york(bars):
    m = market.read(bars)
    ny = bars.time.dt.tz_convert("America/New_York")
    assert set(ny[np.r_[False, np.diff(m.day) > 0]].dt.strftime("%H:%M")) == {"18:00"}  # first bar after the break


def test_sessions_by_hand(bars):
    m, t = market.read(bars), bars.time
    def at(clock):
        return pd.Timestamp(f"{day} {clock}", tz="UTC")
    for day, open_, metals in (("2026-02-18", "08:00", "13:20"), ("2026-03-17", "08:00", "12:20"), ("2026-04-07", "07:00", "12:20")):
        asia, city, now = bars[(t >= at("00:00")) & (t < at(open_))], bars[(t >= at(open_)) & (t < at(metals))], (t == at("15:00")).to_numpy()
        assert (m.asia_high[now], m.asia_low[now]) == (asia.high.max(), asia.low.min())
        assert (m.london_high[now], m.london_low[now]) == (city.high.max(), city.low.min())
        early = ((t >= at("00:00")) & (t < at(open_))).to_numpy()
        assert np.isnan(m.asia_high[early]).all() and np.isfinite(m.asia_high[(t == at(open_)).to_numpy()]).all()


def test_nothing_is_read_from_later_bars(bars, seen):
    m, full = seen
    for cut in (4000, 5555, 7003, 8191):
        part = market.read(bars.iloc[:cut])
        for k in market.PRICES + tuple(x for p in market.PAIRS for x in p) + ("unit", "noise"):
            np.testing.assert_array_equal(getattr(part, k), getattr(m, k)[:cut], err_msg=k)
        for k, side in full.items():
            np.testing.assert_array_equal(rules.signals(part, part.mirrored(), k), side[:cut], err_msg=k)


def test_selling_is_buying_upside_down(bars, seen):
    flip = bars.assign(open=5000 - bars.open, high=5000 - bars.low, low=5000 - bars.high, close=5000 - bars.close)
    m = market.read(flip)
    for k, side in seen[1].items():
        np.testing.assert_array_equal(rules.signals(m, m.mirrored(), k), -side, err_msg=k)


def test_most_rules_fire_both_ways(seen):
    assert sum({-1, 1} <= set(s) for s in seen[1].values()) >= 18


def test_sweep_by_hand():
    level, unit = np.full(9, 100.0), np.ones(9)
    close = np.array([101, 99.5, 99.4, 100.2, 101, 99.9, 99.8, 99.7, 100.5])
    low = np.array([100.5, 99, 99.2, 99.3, 100.1, 99.8, 99.7, 99.6, 99.9])
    assert np.flatnonzero(rules._sweep(low, close, level, unit, 6, 0.0)).tolist() == [3, 8]
    assert np.flatnonzero(rules._sweep(low, close, level, unit, 3, 0.0)).tolist() == [3]  # the second took four bars
    assert np.flatnonzero(rules._sweep(low, close, level, unit, 6, 0.9)).tolist() == [3]
    assert not rules._sweep(low, close, np.arange(9.0) + 97, unit, 1, 0.0).any()


def test_retest_by_hand():
    high = np.array([99, 100.4, 100.8, 100.6, 101, 100.7])
    low, close = high - 0.6, np.array([98.9, 100.3, 100.7, 100.4, 100.9, 100.6])
    low[3] = 100.05
    args = np.full(6, 100.0), np.ones(6), np.zeros(6, int), np.ones(6, bool)
    assert np.flatnonzero(rules._retest(high, low, close, *args)).tolist() == [3]
    close[2] = 99.9  # a close inside the range spoils it
    assert not rules._retest(high, low, close, *args).any()


def test_only_the_first_break_of_the_day_counts(seen):
    m, side = seen
    for k in ("ASIA_BREAK", "SHARES_ORB_30", "METALS_ORB_30"):
        assert np.bincount(m.day[side[k] != 0]).max() == 1


def test_cooldown_counts_from_the_last_event_kept():
    side = np.zeros(80, int)
    side[[3, 10, 26, 27, 40, 51]] = 1, -1, 1, 1, -1, 1
    assert rules.cooled(side, 24).tolist() == [3, 27, 51]


def test_luck_is_the_mean_of_the_same_month_and_hour():
    got = setup_scanner.usual(np.array([1.0, 0, 1, 9]), np.array([0, 0, 1, 1]), np.array([True, True, True, False]))
    assert got.tolist() == [0.5, 0.5, 1, 1]


def test_verdict_needs_number_every_epoch_and_a_sure_interval():
    def made(right, last=200):
        year = np.r_[np.full(400, 2018), np.full(400, 2023), np.full(last, 2025)]
        e = pd.DataFrame(dict(year=year, week=np.arange(len(year)) // 2))
        return e.assign(**{"1.0_4h|right": right(year), "1.0_4h|luck": 0.5, "1.0_4h|r": 0.1})
    def steady(y):
        return (np.arange(len(y)) % 10 < 7).astype(float)
    assert setup_scanner.verdict(made(steady), 23)["says"] == "HOLDS"
    assert setup_scanner.verdict(made(steady, 100), 23)["says"] == "TOO_FEW"
    assert setup_scanner.verdict(made(lambda y: np.where(y == 2025, np.arange(len(y)) % 10 < 4, steady(y))), 23)["says"] == "FAILS"
    assert setup_scanner.verdict(made(lambda y: (np.arange(len(y)) % 50 < 26).astype(float)), 23)["says"] == "FAILS"


def test_scanner_from_bars_to_numbers():
    bars = tape("2026-02-16", "2026-04-11")
    quotes = {f"{s}_{k}": bars[k] + d for s, d in (("bid", -0.1), ("ask", 0.1)) for k in ("open", "high", "low", "close")}
    s = setup_scanner.Scanner(bars.assign(**quotes))
    s.value(setup_scanner.outcomes(s.bars, s.m.unit))
    e = s.judged(s.events("DAY_SWEEP"))
    assert len(e) > 5 and e.drop(columns="time").notna().all().all() and np.diff(e.row).min() >= setup_scanner.COOLDOWN
    got = setup_scanner.page(e)["1.0_4h"]
    assert 0 <= got["right"] <= 1 and got["decided"] > 0.3 and -1.5 < got["net_r"] < 1.5
    x = e.iloc[0]
    later, reach = bars.iloc[x.row + 1 : x.row + 49], x.side * x.unit
    up, down = (later.high >= x.close + abs(reach)).to_numpy(), (later.low <= x.close - abs(reach)).to_numpy()
    first = next((1 if u and not d else -1 if d and not u else 0 for u, d in zip(up, down) if u or d), 0)
    assert x["1.0_4h|right"] == float((first or np.sign(later.close.iloc[-1] - x.close)) == x.side)
