"""What is known at T of how much gold is about to move: the clock, the plans for US releases, how wild gold has been, and how wild four other markets are.

T is the start of a window, the open time of bar `at`. The newest bar that is used is `at - 1`, which closed at T, and a close of another market counts from the end of its bar.
Everything is a size. The only field with a sign that tells a way is the change of the VIX, and that is unrest itself.

CLOCK       ny_minute, london_minute   minutes since midnight there. weekday: 0 Monday to 4 Friday by trading day, which turns 17:00 in New York
            business_day               which weekday of the month the trading day is. Holidays count
            opening_in, opening_since  minutes to the next and from the last opening in OPENINGS, on weekdays and by their own clocks, at most 180. One at T itself was 0 minutes ago
            offset                     how many minutes the window lasts
CALENDAR    to_*                       minutes to the next one of that kind whose date stood in the plans at T, 0 when it is due at T, at most three days
            since_*                    minutes since the last one that came before T, at most a day
            soon                       how many kinds are due from T and before the window ends
            Before the calendar has its first date of a kind nobody can say that none is near, so both are empty then. Fed meetings begin in 2013
VOLATILITY  h1_level, d1_level         log of the ATR over the price. h1_over_d1: one over the other. h1_vs_20d, d1_vs_60d: over its own mean of the last 20 and 60 days
            today_d1, yesterday_d1     range of this trading day until T, and of the last one that had ended, in D1 ATR
            r5 to r240                 range of the last bars, so many minutes of them, in H1 ATR. They may reach over a night or a weekend
            slot_reach, slot_clean     of the windows that began at the same New York time and had ended at T: mean reach of the last 20 in ATR of now, and share of clean in the last 60
            vix, vix_1d, vix_5d        the last one known, and log of it over the one 1 and 5 days before. vix_vs_60d: log of it over its mean of 60 days
CROSS       *_rv15, *_rv60             root mean square move per five minutes in the last 15 and 60 minutes, over the same of the last 5520 closes (20 trading days)
            *_move15, *_move60         how far the price is from where it was then, either way, over what is usual for so many steps
            A move over more than 20 minutes is a closed market and not a move, but how far the price has come counts it. Empty when the last close is more than 20 minutes old or
            under half of the closes are there

A mean over the last n needs at least half of them. `hours` is what the regimes are found in: how large each hour was against the same hour of earlier days.
"""

import numpy as np
import pandas as pd

from gx1.data import need, outside
from gx1.features import new_york
from gx1.features.regime_macro import nanoseconds

LONDON = "Europe/London"
OPENINGS = (("Asia/Tokyo", "09:00"), (LONDON, "08:00"), (LONDON, "10:30"), (new_york.ZONE, "08:20"), (new_york.ZONE, "09:30"), (LONDON, "15:00"), (LONDON, "16:00"))  # fixes of gold at 10:30 and 15:00
MARKETS = ("note", "silver", "yen", "euro")
RANGES, SPANS = (5, 15, 30, 60, 120, 240), (15, 60)
GROUPS = dict(CLOCK=("ny_minute", "london_minute", "weekday", "business_day", "opening_in", "opening_since", "offset"),
              CALENDAR=(*(f"{way}_{kind}" for way in ("to", "since") for kind in outside.EVENTS), "soon"),
              VOLATILITY=("h1_level", "d1_level", "h1_over_d1", "h1_vs_20d", "d1_vs_60d", "today_d1", "yesterday_d1", *(f"r{n}" for n in RANGES), "slot_reach", "slot_clean",
                          "vix", "vix_1d", "vix_5d", "vix_vs_60d"),
              CROSS=tuple(f"{m}_{what}{n}" for m in MARKETS for what in ("rv", "move") for n in SPANS))
MINUTE = 60 * 10**9
FIVE, OLDEST = 5 * MINUTE, 20 * MINUTE
NEAREST, NEXT, LAST = 180, 4320, 1440  # minutes
WHOLE = 6  # five-minute bars. An hour with fewer is a holiday, a hole in the feed or the minutes round the daily break, and says nothing of how wild the market is
USUAL = 5520  # bars in 20 trading days
OLDEST_DAY = "10D"  # of a daily number


def outside_prices():
    """Log closes of the other markets by the end of the bar. Notes from November 2011, silver from October 2015."""
    return dict(note=outside.notes(), silver=outside.five_minute("XAG_USD"), yen=outside.yen(), euro=outside.euro(2009))


def fields(bars, atr, rows, plans=None, markets=None, vix=None):
    """One line per row, known at its T. What is not given is read with its checksum. `rows` is every start there is,
    since slot_reach and slot_clean are counted in them: a part of the rows gives other numbers."""
    now, last = nanoseconds(rows.time), rows["at"].to_numpy() - 1
    need(len(atr) == len(bars), "ATR_OF_OTHER_BARS")
    need((np.diff(now) > 0).all() and (last >= 0).all() and (nanoseconds(bars.time)[last] + FIVE == now).all(), "ROWS_OF_OTHER_BARS")
    plans, markets, vix = outside.plans() if plans is None else plans, outside_prices() if markets is None else markets, outside.daily("VIXCLS") if vix is None else vix
    with np.errstate(divide="ignore", invalid="ignore"):
        x = clock(rows, now) | calendar(now, plans, 5 * rows["bars"].to_numpy()) | volatility(bars, np.asarray(atr, float), rows, now, last, vix)
        for m in MARKETS:
            x |= {f"{m}_{k}": v for k, v in unrest(markets[m], now).items()}
    return pd.DataFrame(x, rows.index).replace([np.inf, -np.inf], np.nan)[[k for names in GROUPS.values() for k in names]].astype("float32")


def trading_date(time):
    """The day each time belongs to, without a zone. It ends 17:00 in New York on that date."""
    return (new_york.local(time) + new_york.SEVEN).dt.floor("D")


def clock(rows, now):
    day, london = trading_date(rows.time), pd.DatetimeIndex(rows.time).tz_convert(LONDON)
    dates = pd.bdate_range(day.min() - pd.Timedelta("4D"), day.max() + pd.Timedelta("4D"))
    opening = np.unique(np.concatenate([nanoseconds((dates + pd.Timedelta(f"{at}:00")).tz_localize(zone)) for zone, at in OPENINGS]))
    after = np.searchsorted(opening, now, "right")
    return dict(ny_minute=new_york.minute(rows.time), london_minute=(london.hour * 60 + london.minute).to_numpy(), weekday=new_york.weekday(rows.time),
                business_day=1 + np.busday_count(day.to_numpy().astype("datetime64[M]").astype("datetime64[D]"), day.to_numpy().astype("datetime64[D]")),
                opening_in=np.minimum((opening[after] - now) / MINUTE, NEAREST), opening_since=np.minimum((now - opening[after - 1]) / MINUTE, NEAREST), offset=rows["bars"].to_numpy() * 5)


def calendar(now, plans, offset):
    x = {}
    for kind in outside.EVENTS:
        plan = plans[plans.event == kind]
        due, first, gone = (nanoseconds(plan[k]) for k in ("release_utc", "known_from", "seen_to"))
        came, wait = plan.came.to_numpy(bool), np.full(len(now), np.inf)
        for d, a, b, c in zip(due, first, gone, came):
            here = slice(*np.searchsorted(now, [max(a, d - NEXT * MINUTE), min(b, d + 1)]))  # it stood in the plans, and had not been
            wait[here] = np.minimum(wait[here], (d - now[here]) / MINUTE)
            if c:
                wait[slice(*np.searchsorted(now, [d, d + 1]))] = 0  # it comes at this very moment
        been = np.sort(due[came])
        at = np.searchsorted(been, now, "left")
        since = np.where(at > 0, (now - np.r_[0, been][at]) / MINUTE, np.nan)
        x[f"to_{kind}"], x[f"since_{kind}"] = np.where(np.isfinite(wait), wait, np.where(at > 0, NEXT, np.nan)), np.minimum(since, LAST)
    return x | dict(soon=sum((x[f"to_{kind}"] < offset).astype(int) for kind in outside.EVENTS))


def days(bars):
    """Each whole trading day by the moment it ended: its range, Wilder's ATR14 of such days, and that over its mean of 60 days."""
    d = pd.DataFrame(dict(high=bars.high.to_numpy(float), low=bars.low.to_numpy(float), close=bars.close.to_numpy(float))).groupby(trading_date(bars.time).to_numpy()).agg(
        high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("high", "size"))
    d = d[d.n >= new_york.LEAST_BARS]
    d.index = (d.index + pd.Timedelta("17h")).tz_localize(new_york.ZONE).tz_convert("UTC")
    before = d.close.shift()
    atr = (np.fmax(d.high, before) - np.fmin(d.low, before)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    return pd.DataFrame(dict(reach=d.high - d.low, atr=atr, atr_vs_60d=np.log(atr / atr.rolling(60, min_periods=30).mean())))


def volatility(bars, atr, rows, now, last, vix):
    high, low, price = pd.Series(bars.high.to_numpy(float)), pd.Series(bars.low.to_numpy(float)), bars.close.to_numpy(float)[last]
    h1, day = atr[last], {k: outside.seen(v, rows.time, OLDEST_DAY) for k, v in days(bars).items()}
    of_bar = trading_date(bars.time).to_numpy()
    so_far = (high.groupby(of_bar).cummax() - low.groupby(of_bar).cummin()).to_numpy()[last]
    today = np.where(of_bar[last] == trading_date(rows.time).to_numpy(), so_far, 0.0)
    x = dict(h1_level=np.log(h1 / price), d1_level=np.log(day["atr"] / price), h1_over_d1=np.log(h1 / day["atr"]), d1_vs_60d=day["atr_vs_60d"],
             h1_vs_20d=np.log(h1 / pd.Series(atr).rolling(USUAL, min_periods=USUAL // 2).mean().to_numpy()[last]), today_d1=today / day["atr"], yesterday_d1=day["reach"] / day["atr"])
    for n in RANGES:
        x[f"r{n}"] = (high.rolling(n // 5).max() - low.rolling(n // 5).min()).to_numpy()[last] / h1
    x["slot_reach"], x["slot_clean"] = earlier(rows, now, "reach", 20) * price / h1, earlier(rows, now, "clean", 60)
    level = np.log(vix)
    for name, v in dict(vix=vix, vix_1d=level.diff(), vix_5d=level.diff(5), vix_vs_60d=np.log(vix / vix.rolling(60, min_periods=30).mean())).items():
        x[name] = outside.seen(v, rows.time, OLDEST_DAY)
    return x


def earlier(rows, now, what, n):
    """Mean of an outcome over the last `n` windows that began at the same New York time, among those that had ended at T."""
    end, value, out = nanoseconds(rows["end"]), rows[what].to_numpy(float), np.full(len(rows), np.nan)
    minute = new_york.minute(rows.time)
    for m in np.unique(minute):
        here = np.flatnonzero(minute == m)
        ended, total = np.searchsorted(end[here], now[here], "right"), np.r_[0.0, np.cumsum(value[here])]
        many = np.minimum(ended, n)
        out[here] = np.where(many >= n // 2, (total[ended] - total[ended - many]) / many, np.nan)
    return out


def unrest(close, now):
    """`close`: log closes by the end of the bar. The first place stands for the time before the market has a price."""
    known, value = np.r_[0, nanoseconds(close.index)], np.r_[np.nan, close.to_numpy(float)]
    gap = np.diff(known, prepend=0)
    steps = np.where(gap <= OLDEST, gap // FIVE, 0)
    square = np.where(steps > 0, np.diff(value, prepend=np.nan) ** 2, 0.0)
    steps, square = np.r_[0, np.cumsum(steps)], np.r_[0.0, np.cumsum(square)]
    last = np.searchsorted(known, now, "right")
    usual = np.where(last > USUAL // 2, _root(square, steps, np.maximum(last - USUAL, 0), last), np.nan)
    fresh, x = now - known[last - 1] <= OLDEST, {}
    for n in SPANS:
        first = np.searchsorted(known, now - n * MINUTE, "right")
        ok = fresh & (2 * (last - first) >= n // 5)
        x[f"rv{n}"] = np.where(ok, _root(square, steps, first, last) / usual, np.nan)
        x[f"move{n}"] = np.where(ok, np.abs(value[last - 1] - value[first - 1]) / (usual * np.sqrt(n // 5)), np.nan)
    return x


def _root(square, steps, first, last):
    return np.sqrt((square[last] - square[first]) / (steps[last] - steps[first]))


def hours(bars):
    """Every H1 bar that had closed when the last M5 bar did. `known`: when it closed. `x`: log of its range over the price, minus the mean of the same
    in the last 60 hours before it that began at the same hour in New York, at least 20 of them. An hour of fewer than WHOLE bars has no number and is in no mean."""
    h = bars.set_index("time").resample("1h").agg(dict(high="max", low="min", close="last", open="count")).dropna()
    size = pd.Series(np.log((h.high - h.low).where((h.high > h.low) & (h.open >= WHOLE)) / h.close).to_numpy())
    usual = size.groupby(new_york.local(h.index).dt.hour.to_numpy()).transform(lambda v: v.shift().rolling(60, min_periods=20).mean())
    out = pd.DataFrame(dict(known=h.index + pd.Timedelta("1h"), x=size - usual))
    return out[out.known <= bars.time.iloc[-1] + outside.FIVE]
