"""Setups on closed H4 and D1 bars, for trades that last days. No model.

H4 bars start 17:00, 21:00, 01:00 ... in New York and the trading day turns 17:00 there. A day with under 100 M5 bars is
a holiday session and is joined to the day after it. A rule speaks when an H4 bar has closed. Yesterday's numbers are used
until the last H4 bar of a day has closed, and then the day itself is known.

Rules are written for buying. Selling is the same rule on `mirrored()`.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model

FULL_DAY, RANK_DAYS, RANK_H4 = 100, 250, 250
RULES = {}  # name -> (family, follows the D1 trend, function, settings)
SIGNED = ("open", "close", "ema20", "day_close", "day_ema20", "day_ema50", "day_ema50_before", "day_open")


@dataclass(frozen=True)
class Swing:
    """One row per closed H4 bar. `day_` is the last closed day, `top` and `floor` hold the days before the running one."""
    row: np.ndarray  # the last M5 bar of the H4 bar
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ema20: np.ndarray
    span: np.ndarray  # true range
    noise: np.ndarray  # ATR14 of H4
    calm: np.ndarray  # rank of ATR14 over price among the last 250 H4 bars, 0 is the quietest
    ends_day: np.ndarray
    unit: np.ndarray  # ATR14 of D1
    unit_before: np.ndarray  # the same one day earlier
    day_open: np.ndarray
    day_high: np.ndarray
    day_low: np.ndarray
    day_close: np.ndarray
    day_span: np.ndarray
    day_ema20: np.ndarray
    day_ema50: np.ndarray
    day_ema50_before: np.ndarray  # five days earlier
    day_calm_before: np.ndarray  # rank among 250 days, one day earlier
    top: dict  # highest high of the N days before the running day
    floor: dict

    def mirrored(self):
        turned = {k: -getattr(self, k) for k in SIGNED}
        return replace(self, **turned, high=-self.low, low=-self.high, day_high=-self.day_low, day_low=-self.day_high,
                       top={n: -v for n, v in self.floor.items()}, floor={n: -v for n, v in self.top.items()})


def _table(b, key):
    g = b.groupby(key, sort=True)
    return g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "size"), row=("row", "last"))


def _ranges(t):
    before = t.close.shift().fillna(t.open)
    span = np.maximum(t.high, before) - np.minimum(t.low, before)
    return span, span.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()


def _rank(x, n):
    return x.rolling(n, min_periods=n).rank(pct=True)


def trading_time(bars):
    """New York time moved seven hours on, so that the trading day is the date."""
    return bars.time.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7)


def read(bars, spans=(5, 10, 20, 50), full_day=FULL_DAY):
    bars = model.check_bars(bars.reset_index(drop=True))
    t = trading_time(bars)
    b = bars[["open", "high", "low", "close"]].astype(float).assign(row=np.arange(len(bars)))
    raw = pd.factorize(t.dt.floor("D"))[0]
    whole, joined = np.bincount(raw) >= full_day, np.arange(raw[-1] + 1)
    for k in range(raw[-1] - 1, -1, -1):
        if not whole[k]:
            joined[k] = joined[k + 1]
    day = pd.factorize(joined[raw])[0]
    h, d = _table(b, pd.factorize(t.dt.floor("4h"))[0]).iloc[:-1], _table(b, day)  # the last H4 bar may still be open
    span, noise = _ranges(h)
    d_span, d_unit = _ranges(d)
    d["span"], d["unit"], d["ema20"], d["ema50"] = d_span, d_unit, d.close.ewm(span=20, adjust=False).mean(), d.close.ewm(span=50, adjust=False).mean()
    d["ema50_before"], d["unit_before"], d["calm_before"] = d.ema50.shift(5), d.unit.shift(), _rank(d.unit / d.close, RANK_DAYS).shift()
    today = day[h.row]
    ends = h.row.to_numpy() == d.row.to_numpy()[today]
    known = d.iloc[np.maximum(today - 1 + ends, 0)].reset_index(drop=True)
    known.loc[today - 1 + ends < 0] = np.nan
    top = {n: d.high.rolling(n).max().shift().to_numpy()[today] for n in spans}
    floor = {n: d.low.rolling(n).min().shift().to_numpy()[today] for n in spans}
    at = {k: v.to_numpy() for k, v in known.items()}
    return Swing(h.row.to_numpy(), *(h[k].to_numpy() for k in ("open", "high", "low", "close")), h.close.ewm(span=20, adjust=False).mean().to_numpy(), span.to_numpy(), noise.to_numpy(),
                 _rank(noise / h.close, RANK_H4).to_numpy(), ends, at["unit"], at["unit_before"], at["open"], at["high"], at["low"], at["close"], at["span"], at["ema20"], at["ema50"],
                 at["ema50_before"], at["calm_before"], top, floor)


def setup(name, family, trend, **settings):
    def add(rule):
        if name in RULES:
            raise ValueError("SETUP_NAME_TAKEN_" + name)
        RULES[name] = family, trend, rule, settings
        return rule
    return add


def back(x, n=1):
    return pd.Series(x).shift(n).to_numpy()


def highest(x, n):
    return pd.Series(x).rolling(n).max().to_numpy()


def lowest(x, n):
    return pd.Series(x).rolling(n).min().to_numpy()


def trend_up(s):
    """The last closed day ended over its EMA50, and that average has risen for five days."""
    return (s.day_close > s.day_ema50) & (s.day_ema50 > s.day_ema50_before)


@setup("DONCHIAN_10", "BREAKOUT", True, days=10)
@setup("DONCHIAN_20", "BREAKOUT", True, days=20)
@setup("DONCHIAN_50", "BREAKOUT", True, days=50)
def donchian(s, days):
    """First H4 close over the highest price of the last whole days, with the D1 trend."""
    over = s.close > s.top[days]
    return trend_up(s) & over & ~(np.nan_to_num(back(over.astype(float))) == 1)


def _came_down_and_turned(s, level, away, touch, bars_before):
    """Was `away` over the level, touched it lately, and now closes over the bar before and over the level."""
    was_over = highest(s.close - level, bars_before) >= away
    return was_over & (lowest(s.low - level, touch) <= 0) & (s.close > level) & (s.close > back(s.high)) & (s.close > s.open)


@setup("PULLBACK_H4", "PULLBACK", True)
def pullback_h4(s):
    """From at least one H4 ATR over the H4-EMA20 within three days, down to it, and up again."""
    return trend_up(s) & _came_down_and_turned(s, s.ema20, s.noise, 3, 18)


@setup("PULLBACK_D1", "PULLBACK", True)
def pullback_d1(s):
    """From at least one D1 ATR over the D1-EMA20 within ten days, down to it, and up again."""
    return trend_up(s) & _came_down_and_turned(s, s.day_ema20, s.unit, 6, 60)


@setup("COMPRESSION_H4", "COMPRESSION", False, calm=0.25, large=1.75)
def compression_h4(s, calm, large):
    """After a quiet stretch, one H4 bar of at least `large` ATR that closes in its upper quarter."""
    return (back(s.calm) <= calm) & (s.span >= large * back(s.noise)) & (s.close >= s.high - (s.high - s.low) / 4) & (s.close > s.open)


@setup("COMPRESSION_D1", "COMPRESSION", False, calm=0.25, large=1.5)
def compression_d1(s, calm, large):
    """The same on a whole day. The trade opens when the next day does."""
    return s.ends_day & (s.day_calm_before <= calm) & (s.day_span >= large * s.unit_before) & (s.day_close >= s.day_high - (s.day_high - s.day_low) / 4) & (s.day_close > s.day_open)


@setup("COMPRESSION_BREAK", "COMPRESSION", False, calm=0.25, days=5)
def compression_break(s, calm, days):
    """While D1 is quiet, the first H4 close out of the last five days."""
    over = s.close > s.top[days]
    return (s.day_calm_before <= calm) & over & ~(np.nan_to_num(back(over.astype(float))) == 1)


def signals(s, turned, name):
    """+1 buy, -1 sell, 0 nothing, per H4 bar."""
    _, _, rule, settings = RULES[name]
    buy, sell = (np.asarray(rule(x, **settings), bool) for x in (s, turned))
    return buy.astype(np.int8) - sell.astype(np.int8)
