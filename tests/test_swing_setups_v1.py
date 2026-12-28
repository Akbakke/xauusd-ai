"""The swing scanner: closed bars only, the same rule both ways, and trades worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from gx1.setups import swing, swing_scanner as scan
from tests.test_setups_v1 import tape


def quoted(bars, spread=0.4):
    return bars.assign(**{f"{s}_{k}": bars[k] + sign * spread / 2 for s, sign in (("bid", -1), ("ask", 1)) for k in ("open", "high", "low", "close")})


@pytest.fixture(scope="module")
def bars():
    """A random walk with quiet and wild stretches, so that every rule has something to find."""
    b = tape("2024-06-03", "2026-02-14", seed=8)
    wild = np.exp(np.sin(np.arange(len(b)) / 4000) + 0.5 * np.sin(np.arange(len(b)) / 700))
    run = np.where(np.arange(len(b)) // 276 % 11 == 0, 0.35 * np.sign(np.sin(np.arange(len(b)) // 3036 * 2.4 + 1)), 0)  # some days go one way
    close = 2500 + np.cumsum(np.diff(b.close, prepend=2500) * wild + run)
    return quoted(b.assign(**{k: close + (b[k] - b.close) * wild for k in ("open", "high", "low")}, close=close))


@pytest.fixture(scope="module")
def seen(bars):
    s = swing.read(bars)
    return s, {k: swing.signals(s, s.mirrored(), k) for k in swing.RULES}


def test_every_rule_speaks_in_the_test_tape(seen):
    assert not [k for k, v in seen[1].items() if not v.any()]


def test_nothing_is_read_from_later_bars(bars, seen):
    s, full = seen
    for cut in (90011, 100000, 111111, len(bars) - 700):
        part = swing.read(bars.iloc[:cut])
        n = len(part.row)
        assert n > 300 and part.row[-1] < cut
        for k in ("row", "ema20", "noise", "calm", "unit", "unit_before", "day_high", "day_close", "day_ema20", "day_ema50", "day_ema50_before", "day_calm_before", "ends_day"):
            np.testing.assert_array_equal(getattr(part, k)[:-1], getattr(s, k)[: n - 1], err_msg=k)
        for k, side in full.items():
            np.testing.assert_array_equal(swing.signals(part, part.mirrored(), k)[:-1], side[: n - 1], err_msg=k)


def test_selling_is_buying_upside_down(bars, seen):
    s, turned = seen[0], seen[0].mirrored()
    again = turned.mirrored()
    for k in ("open", "high", "low", "close", "day_high", "day_low", "day_ema50"):
        np.testing.assert_array_equal(getattr(again, k), getattr(s, k))
    for k, side in seen[1].items():
        np.testing.assert_array_equal(swing.signals(turned, s, k), -side, err_msg=k)


def test_days_and_four_hour_bars_by_hand(bars, seen):
    s = seen[0]
    ny = bars.time.dt.tz_convert("America/New_York")
    assert set(ny.iloc[s.row].dt.strftime("%H:%M")) <= {"20:55", "00:55", "04:55", "08:55", "12:55", "16:55"}
    j = int(np.flatnonzero(s.ends_day)[200])
    day = bars[(ny >= ny[s.row[j]].normalize() - pd.Timedelta(hours=7)) & (ny <= ny[s.row[j]])]
    assert (s.day_high[j], s.day_low[j], s.day_close[j]) == (day.high.max(), day.low.min(), day.close.iloc[-1])
    assert s.day_high[j - 1] != s.day_high[j] and s.day_high[j + 1] == s.day_high[j]  # yesterday until the day is over
    assert s.top[5][j] < np.inf and s.top[5][j] == max(s.day_high[np.flatnonzero(s.ends_day)[195:200]])


def flat(prices, spread=0.0, start="2025-03-03 00:00"):
    """Bars that move from one price to the next, without wicks. A Monday."""
    p = np.asarray(prices, float)
    o = np.r_[p[0], p[:-1]]
    return quoted(pd.DataFrame(dict(time=pd.date_range(start, periods=len(p), freq="5min", tz="UTC"), open=o, high=np.maximum(o, p), low=np.minimum(o, p), close=p)), spread)


@pytest.fixture()
def short(monkeypatch):
    monkeypatch.setattr(scan, "EXITS", {"FIXED": (1.0, 2.5, 0.0, 10), "CHANDELIER": (3.0, np.inf, 3.0, 10), "TIME": (1.0, np.inf, 0.0, 10)})


def one(bars, side, exit_, unit=10.0, slip=0.0, ends=None):
    return scan.follow(bars, np.array([0]), np.array([unit]), np.zeros(len(bars), bool) if ends is None else ends, side, exit_, slip).iloc[0]


def test_target_stop_and_time(short):
    up, down = flat([100, 110, 120, 130, *[130] * 9]), flat([100, 95, 85, 80, *[80] * 9])
    assert (one(up, 1, "FIXED").r, one(up, 1, "FIXED")["last"]) == (2.5, 3)
    assert (one(down, 1, "FIXED").r, one(down, -1, "FIXED").r) == (-1.0, 2.0)  # the sell ran out of time at 80
    assert (one(up, 1, "TIME").r, one(up, -1, "TIME").r) == (3.0, -1.0)
    assert np.isnan(one(up.iloc[:9], 1, "TIME").r)  # the tape ends too early


def test_a_gap_through_the_stop_costs_the_gap(short):
    b = flat([100, 100, 70, *[70] * 9])
    b.loc[2, ["open", "bid_open", "ask_open"]] = 70.0
    b.loc[2, ["high", "bid_high", "ask_high"]] = 70.0
    assert one(b, 1, "FIXED").r == -3.0


def test_spread_and_slippage_are_paid_both_ways(short):
    b = flat([100] * 13, spread=1.0)
    for side in (1, -1):
        got = one(b, side, "TIME", slip=1e-4)
        assert got.r == pytest.approx(-(1.0 + 0.02) / 10, abs=1e-4) and got.spread_r == pytest.approx(0.1)


def test_trailing_stop_moves_only_when_four_hours_close(short):
    b, ends = flat([100, 120, 140, 160, 180, 145, 145, 145, *[145] * 5]), np.zeros(13, bool)
    assert one(b, 1, "CHANDELIER", ends=ends).r == 1.5  # never moved: time ran out at 145
    ends[4] = True
    assert one(b, 1, "CHANDELIER", ends=ends).r == pytest.approx((150 - 100) / 30)


def test_nights_are_paid_by_buyers_and_sellers_at_their_own_rate(monkeypatch):
    monkeypatch.setattr(scan, "EXITS", {"TIME": (1.0, np.inf, 0.0, 12 * 24 * 2)})
    b = flat([100.0] * 700)
    buy, sell = one(b, 1, "TIME"), one(b, -1, "TIME")
    assert buy.nights == sell.nights == 2
    assert buy.night_r == pytest.approx((4.2 + 2.5) / 100 / 365 * 2 * 100 / 10) and sell.night_r == pytest.approx((2.5 - 4.2) / 100 / 365 * 2 * 100 / 10)
    assert buy.r == pytest.approx(-buy.night_r)


def test_luck_is_the_same_trade_after_every_close(bars, monkeypatch):
    monkeypatch.setattr(scan, "EPOCHS", {"2025-2026H1": (2025, 2026)})
    monkeypatch.setattr(scan, "BEFORE", {})
    s = scan.Scanner(bars)
    s.value()
    t = s.all[-1, "FIXED"]
    use = s.ready & t.r.notna().to_numpy()
    assert use.sum() > 500 and t.luck[s.ready].iloc[0] == pytest.approx(t.r[use].mean())
    e = s.judged(s.events("DONCHIAN_10"))
    assert len(e) and (np.diff(e.row) >= scan.COOLDOWN).all()
    k = e.iloc[len(e) // 2]
    assert k["FIXED|r"] == s.all[int(k.side), "FIXED"].r[int(k["at"])]


def test_later_prices_are_sealed():
    assert scan.END == "2026-07-01"
