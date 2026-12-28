"""What a trader could know at the close of each M5 bar: levels, sessions, averages. One value per bar, nothing from later.

Clocks. London opens 08:00 in London, metals 08:20 and shares 09:30 in New York, and the trading day turns 17:00 in New
York. They are read in local time, so summer time moves them in UTC as it moves the real openings, also in the weeks when
only one of the two places has changed. Asia starts 00:00 UTC, 09:00 in Tokyo, which has no summer time, and lasts until
London opens. `fixed_utc=True` freezes the summer hours all year and is only there to show what that costs.

`mirrored()` turns the chart upside down, so every rule is written once, for buying, and is the same rule for selling.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from gx1.models import native_m5_selective_direction_v1 as model

LONDON_OPEN, METALS_OPEN, SHARES_OPEN, DAY_TURN = 8 * 60, 8 * 60 + 20, 9 * 60 + 30, 17 * 60
FULL_DAY = 100  # bars. Short holiday sessions are not a "yesterday"
PRICES = ("open", "close", "day_close", "vwap", "ema20_h1", "ema50_h4", "ema50_h4_before", "close_d1", "ema20_d1")
PAIRS = (("high", "low"), ("day_high", "day_low"), ("asia_high", "asia_low"), ("london_high", "london_low"))


@dataclass(frozen=True)
class Market:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    unit: np.ndarray  # ATR14 of the last closed H1 bar
    noise: np.ndarray  # mean true range of the last 20 M5 bars
    day: np.ndarray  # number of the trading day
    ny: np.ndarray  # minute of the day in New York when the bar opened
    london: np.ndarray
    utc: np.ndarray
    day_high: np.ndarray  # yesterday, 17:00 to 17:00 New York
    day_low: np.ndarray
    day_close: np.ndarray
    asia_high: np.ndarray  # known from London's opening, until the day turns
    asia_low: np.ndarray
    london_high: np.ndarray  # London's opening to 08:20 New York, known after that
    london_low: np.ndarray
    vwap: np.ndarray  # rolling 24 trading hours, weighted by tick volume
    ema20_h1: np.ndarray
    ema50_h4: np.ndarray
    ema50_h4_before: np.ndarray  # one day (six H4 bars) earlier
    close_d1: np.ndarray
    ema20_d1: np.ndarray

    def mirrored(self):
        turned = {k: -getattr(self, k) for k in PRICES}
        for top, floor in PAIRS:
            turned[top], turned[floor] = -getattr(self, floor), -getattr(self, top)
        return replace(self, **turned)

    def span(self, inside, least):
        """High and low of the bars `inside` the same trading day, once the last of them is over. Needs `least` bars."""
        inside, row = np.asarray(inside), np.arange(len(self.close))
        g = pd.DataFrame(dict(h=np.where(inside, self.high, np.nan), l=np.where(inside, self.low, np.nan), r=np.where(inside, row, np.nan))).groupby(self.day)
        seen, last = g.r.transform("count").to_numpy(), g.r.transform("max").to_numpy()
        ready = (seen >= least) & (row > last)
        return tuple(np.where(ready, g[k].transform(how).to_numpy(), np.nan) for k, how in (("h", "max"), ("l", "min")))


def minutes(bars, zone, fixed_utc=False):
    """Local minute of the day. With `fixed_utc` the summer offset is used all year."""
    if fixed_utc:
        local = bars.time + pd.Timedelta(hours={"America/New_York": -4, "Europe/London": 1}[zone])
    else:
        local = bars.time.dt.tz_convert(zone)
    return (local.dt.hour * 60 + local.dt.minute).to_numpy()


def _finished(key, value, *spans, shift=0):
    """Last value of each group and its averages, taken from the group before the one each bar belongs to."""
    code = pd.factorize(key)[0]
    last = pd.Series(value).groupby(code).last()
    cols = [last, *(last.ewm(span=s, adjust=False).mean() for s in spans)]
    return [c.shift(1 + shift).to_numpy()[code] for c in cols]


def read(bars, fixed_utc=False):
    bars = model.check_bars(bars.reset_index(drop=True))
    o, h, low, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ny, london, utc = minutes(bars, "America/New_York", fixed_utc), minutes(bars, "Europe/London", fixed_utc), (bars.time.dt.hour * 60 + bars.time.dt.minute).to_numpy()
    offset = pd.Timedelta(hours=-4) if fixed_utc else None
    local = (bars.time + offset).dt.tz_localize(None) if fixed_utc else bars.time.dt.tz_convert("America/New_York").dt.tz_localize(None)
    trading = local + pd.Timedelta(hours=7)
    day = pd.factorize(trading.dt.floor("D"))[0]
    prev = np.r_[c[0], c[:-1]]
    noise = pd.Series(np.maximum(h, prev) - np.minimum(low, prev)).rolling(20).mean().to_numpy()
    days = pd.DataFrame(dict(h=h, l=low, c=c)).groupby(day).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "size"))
    before = days.where(days.n >= FULL_DAY).ffill().shift().to_numpy()[day]
    volume, typical = bars.volume.to_numpy(float), (h + low + c) / 3
    vwap = (pd.Series(typical * volume).rolling(276).sum() / pd.Series(volume).rolling(276).sum()).to_numpy()
    _, ema20_h1 = _finished(bars.time.dt.floor("h"), c, 20)
    four = trading.dt.floor("4h")  # H4 bars start 17:00, 21:00, 01:00 ... in New York
    _, ema50_h4 = _finished(four, c, 50)
    _, ema50_before = _finished(four, c, 50, shift=6)
    close_d1, ema20_d1 = _finished(day, c, 20)
    empty = np.full(len(c), np.nan)
    m = Market(o, h, low, c, model.h1_atr(bars), noise, day, ny, london, utc, before[:, 0], before[:, 1], before[:, 2], empty, empty, empty, empty,
               vwap, ema20_h1, ema50_h4, ema50_before, close_d1, ema20_d1)
    asia = m.span((utc < 12 * 60) & (london < LONDON_OPEN), 72)
    city = m.span((london >= LONDON_OPEN) & (ny < METALS_OPEN), 36)
    return replace(m, asia_high=asia[0], asia_low=asia[1], london_high=city[0], london_low=city[1])
