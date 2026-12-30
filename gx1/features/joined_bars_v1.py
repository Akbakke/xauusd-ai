"""One picture of five charts, taken at the close of every M5 bar.

The picture holds, for M5, M15, H1, H4 and D1 at the same moment: RSI, the distance to three EMAs, the place in the last 20 bars,
swings, volatility and unusual volume. Beside them stand yesterday's, last week's and today's high and low, and the clock.
A sequence of such pictures, one per closed bar of a chart, shows how RSI on H1 and the EMA on H4 moved together, in order.

Charts are those a trader sees: M15 and H1 follow the clock, H4 and D1 begin at 17:00 in New York. The bar being formed counts as it
looks at that moment. Everything at bar t uses bars up to t only. Prices are logarithms, so the market upside down is exact:
`turned` gives the same picture as computing it from 1/price.
"""

import numpy as np
import pandas as pd

from gx1.audit.long_history_networks_v1 import chart_number
from gx1.models import native_m5_selective_direction_v1 as model

FRAMES = {"m5": 1, "m15": 3, "h1": 12, "h4": 48, "d1": 276}  # M5 bars in a full bar of each chart
SPANS = (20, 50, 200)
FULL_DAY = 100  # a day with fewer M5 bars is a holiday stub and is never "yesterday"
OWN = ("rsi", *(f"ema{s}" for s in SPANS), "place", "above_swing_high", "above_swing_low", "volatility", "volume")
SHARED = ("above_yesterday_high", "above_yesterday_low", "above_last_week_high", "above_last_week_low", "above_today_high", "above_today_low",
          "long_volatility", "day_sin", "day_cos", "week_sin", "week_cos")
NAMES = tuple(f"{c}_{f}" for f in FRAMES for c in OWN) + SHARED
SHAPE = ("change", "body", "upper_wick", "lower_wick", "done")  # the candle itself, on the chart whose bars are being read
EVEN = ("upper_wick", "lower_wick", "done", "long_volatility", "day_sin", "day_cos", "week_sin", "week_cos", "volatility", "volume")  # the same upside down
GROUPS = {"levels": ("above_",), "volume": ("volume_",), "clock": ("day_", "week_"), "indicators": ("rsi", "ema", "place")}


def without_weekends(bars):
    """The tape has about 1,150 bars between Friday and Sunday 17:00 in New York, mostly in 2011 and mostly dead."""
    local = bars.time.dt.tz_convert("America/New_York")
    day, hour = local.dt.dayofweek, local.dt.hour
    return bars[~(((day == 4) & (hour >= 17)) | (day == 5) | ((day == 6) & (hour < 17)))].reset_index(drop=True)


def _mirror(names):
    """Where each column comes from and its sign when the market is turned upside down: highs become lows."""
    other = [n.replace("_high", "_#").replace("_low", "_high").replace("_#", "_low").replace("upper", "#").replace("lower", "upper").replace("#", "lower") for n in names]
    return np.array([names.index(n) for n in other]), np.array([1.0 if n.startswith(EVEN) else -1.0 for n in names], np.float32)


NAMES_TURNED, SHAPE_TURNED = _mirror(NAMES), _mirror(SHAPE)


def turned(x, how):
    source, sign = how
    return x[..., source] * sign


def _before(closed, k):
    """The value of the last closed bar, seen from inside bar k."""
    return np.r_[np.nan, closed][k]


def _wilder(x, n=14):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


class Chart:
    """One timeframe seen from every M5 bar: the bars that have closed, and the one being formed."""

    def __init__(self, bars, log, m):
        self.k = k = chart_number(bars, m)
        self.last = last = np.flatnonzero(np.r_[np.diff(k) > 0, True])  # the M5 bar that ends each bar of the chart
        self.count = np.arange(len(k)) - np.r_[0, last[:-1] + 1][k] + 1
        by = pd.DataFrame(log).groupby(k)
        self.open, self.high, self.low = log["open"][np.r_[0, last[:-1] + 1]][k], by.high.cummax().to_numpy(), by.low.cummin().to_numpy()
        self.close, self.highs, self.lows, self.closes = log["close"], self.high[last], self.low[last], log["close"][last]
        self.done = np.minimum(self.count / m, 1)
        self.past = _before(self.closes, k)
        prior = np.r_[self.closes[0], self.closes[:-1]]
        self.atr = _before(_wilder(np.maximum(self.highs, prior) - np.minimum(self.lows, prior)), k)  # of closed bars only, so a young bar does not shrink it

    def shape(self):
        o, c = self.open, self.close
        return [far((c - self.past) / self.atr), far((c - o) / self.atr), far((self.high - np.maximum(o, c)) / self.atr), far((np.minimum(o, c) - self.low) / self.atr), self.done]

    def own(self, usual_swing, unusual):
        move, steps = self.close - self.past, np.r_[0.0, np.diff(self.closes)]
        up, down = ((13 * _before(_wilder(np.maximum(s * steps, 0)), self.k) + np.maximum(s * move, 0)) / 14 for s in (1, -1))
        out = [np.divide(up - down, up + down, out=np.zeros_like(up), where=up + down > 0)]  # RSI from -1 to 1
        for span in SPANS:
            ema, a = _before(pd.Series(self.closes).ewm(span=span, adjust=False).mean().to_numpy(), self.k), 2 / (span + 1)
            out.append(far((self.close - (ema + a * (self.close - ema))) / self.atr))
        top = np.fmax(_before(pd.Series(self.highs).rolling(19).max().to_numpy(), self.k), self.high)
        floor = np.fmin(_before(pd.Series(self.lows).rolling(19).min().to_numpy(), self.k), self.low)
        out.append(np.divide(2 * self.close - top - floor, top - floor, out=np.zeros_like(top), where=top > floor))
        out += [far((self.close - _before(v, self.k)) / self.atr) for v in (swings(self.highs), -swings(-self.lows))]
        total = np.cumsum(unusual)
        return out + [np.log(self.atr / usual_swing), (total - np.r_[0.0, total][np.arange(len(total)) - self.count + 1]) / self.count]


def far(x):
    """Fine near zero, coarse far away, never cut off."""
    return np.arcsinh(x)


def swings(highs):
    """The last high with two lower bars on each side, known when the second bar after it has closed."""
    h = pd.Series(highs)
    peak = h.where((h > h.shift(1)) & (h > h.shift(2)) & (h >= h.shift(-1)) & (h >= h.shift(-2)))
    return peak.shift(2).ffill().to_numpy()


def unusual_volume(bars, local, days=20):
    """How much more was traded than at the same five minutes of the last 20 days, in logarithms. Only earlier days are compared with."""
    volume = pd.Series(np.log1p(bars.volume.to_numpy(float)))
    slot = (local.dt.hour * 12 + local.dt.minute // 5).to_numpy()
    usual = volume.groupby(slot).transform(lambda v: v.shift(1).rolling(days, min_periods=5).mean())
    return np.nan_to_num((volume - usual).to_numpy()).clip(-4, 4)


def _earlier(number, high, low, least=1):
    """High and low of the last finished period with at least `least` M5 bars."""
    last = np.flatnonzero(np.r_[np.diff(number) > 0, True])
    size, by = np.diff(np.r_[-1, last]), pd.DataFrame(dict(h=high, l=low)).groupby(number)
    return [_before(pd.Series(np.where(size >= least, v, np.nan)).ffill().to_numpy(), number) for v in (by.h.max().to_numpy(), by.l.min().to_numpy())]


def pictures(bars):
    """Returns the picture (bars, NAMES), the candle shapes (charts, bars, SHAPE) and the charts themselves."""
    log = {k: np.log(bars[k].to_numpy(float)) for k in ("open", "high", "low", "close")}
    c, square = log["close"], pd.Series(np.r_[0.0, np.diff(log["close"])] ** 2)
    month, year = np.sqrt(square.rolling(5520).mean()).to_numpy(), np.sqrt(square.rolling(69000, min_periods=20000).mean()).to_numpy()
    local = bars.time.dt.tz_convert("America/New_York")
    unusual, charts = unusual_volume(bars, local), [Chart(bars, log, m) for m in FRAMES.values()]
    x = [v for m, chart in zip(FRAMES.values(), charts) for v in chart.own(month * np.sqrt(m), unusual)]
    hour, day = charts[2], charts[4]
    shifted = local.dt.tz_localize(None) + pd.Timedelta("7h")  # the trading day begins at midnight on this clock
    week = (shifted.astype("datetime64[ns]").astype("int64").to_numpy() // (86400 * 10**9) + 3) // 7
    levels = [*_earlier(day.k, log["high"], log["low"], FULL_DAY), *_earlier(np.r_[0, np.cumsum(np.diff(week) != 0)], log["high"], log["low"]), day.high, day.low]
    x += [far((c - v) / hour.atr) for v in levels]
    turn = 2 * np.pi * (shifted.dt.hour + shifted.dt.minute / 60 + 5 / 60).to_numpy() / 24
    round_ = 2 * np.pi * shifted.dt.dayofweek.to_numpy() / 5
    x += [np.log(month / year), np.sin(turn), np.cos(turn), np.sin(round_), np.cos(round_)]
    x, shapes = np.stack(x, 1).astype(np.float32), np.stack([np.stack(chart.shape(), 1) for chart in charts]).astype(np.float32)
    model.need(x.shape[1] == len(NAMES), "PICTURE_COLUMNS")
    return x, shapes, charts


def first_ready(x, charts, length):
    """The first bar from which every number of every step of every chart is known, with the slowest average settled."""
    good = np.flatnonzero(~np.isfinite(x).all(1))
    start = int(good[-1]) + 1 if len(good) else 0
    settled = int(charts[-1].last[SPANS[-1] - 1])  # D1 has as many closed bars as its slowest average is long
    return int(charts[-1].last[np.searchsorted(charts[-1].last, max(start, settled)) + length])


def scales(x, how, rows):
    """Middle and spread of each column over `rows`, counted both ways up, so that turning stays exact."""
    both = np.concatenate([x[rows], turned(x[rows], how)]).astype(float)
    spread = both.std(0)
    return both.mean(0).astype(np.float32), np.where(spread > 1e-6, spread, 1).astype(np.float32)
