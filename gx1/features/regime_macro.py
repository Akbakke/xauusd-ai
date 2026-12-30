"""Module 4: how wild the market is, the clock in New York, unusual volume, the US ten-year note, and planned US news.

volz_tod          log volume of this M5 bar against the same New York minute on the last 20 days that had one, at least ten: how many standard
                  deviations it is above their mean, as the z in the name says
note_1h, note_4h  move of the ten-year note's price over 12 and 48 bars, divided by the usual size of such moves. Up means lower rates.
                  Empty before November 2011, and when the newest note price is older than 20 minutes
news_next_minutes, news_last_minutes
                  from the close of the bar to the next CPI, jobs, Fed, GDP, PPI or retail sales, and from the last one. A number due at the
                  very moment the bar closes is the next one, 0 minutes away. Empty before the first known date, and the next one also after
                  the last. The next one is what stood in the plans at that moment. While the state was shut nobody knew when the numbers
                  would come, and it is empty until the new dates were told (`outside.UNSURE`). Fed meetings are in the calendar from 2013,
                  and only the planned ones: the cuts of 3 and 15 March 2020 are not there
session_minutes   since the last of 18:00 (Asia), 03:00 (London), 08:00 (New York) and 12:00 (London closes), all New York time. London itself
                  opens at 04:00 there for some weeks in March and around 1 November, when the two change their clocks on different days
"""

import numpy as np
import pandas as pd

from gx1.data import outside
from gx1.features import closed_bars, new_york

FROM_61 = ("v12_276", "v276_5520")
NAMES = (*FROM_61, "bb_width_atr_h1", "atr_z_h1", "ny_hour", "ny_minute", "session_minutes", "hour_sin", "hour_cos", "dow_sin", "volz_tod", "note_1h", "note_4h", "news_next_minutes", "news_last_minutes")
OPENS = (3 * 60, 8 * 60, 12 * 60, 18 * 60)
DAYS, FEWEST = 20, 10


def width(chart):
    """Upper minus lower Bollinger band, 20 bars and two deviations, in ATR14."""
    return 4 * chart.close.rolling(20).std(ddof=0) / chart.atr


def swing_z(chart):
    """The mean true range of 50 bars against its own last 50 values."""
    prev = chart.close.shift()
    span = pd.concat([chart.high - chart.low, (chart.high - prev).abs(), (chart.low - prev).abs()], axis=1).max(axis=1).rolling(50).mean()
    spread = span.rolling(50).std()
    return (span - span.rolling(50).mean()) / spread.where(spread > 0)


def session(minute):
    opened = np.array(OPENS)[(np.searchsorted(OPENS, minute, side="right") - 1) % len(OPENS)]
    return (minute - opened) % 1440


def against_the_clock(volume, minute):
    """Only earlier days are in the mean and the spread."""
    size = pd.Series(np.log1p(np.asarray(volume, float)))
    past = size.groupby(minute).shift(1).groupby(minute).rolling(DAYS, min_periods=FEWEST)
    mean, spread = (v.droplevel(0).sort_index() for v in (past.mean(), past.std()))
    return ((size - mean) / spread.where(spread > 1e-9)).to_numpy()


def usual(x, n):
    """Mean size of the 14 separate `n`-bar moves before the newest one. Up to seven may be missing, since notes trade less than gold."""
    size = pd.Series(np.abs(pd.Series(x).diff(n)))
    past = np.array([size.shift(n * k) for k in range(1, 15)])
    there = np.isfinite(past)
    count = there.sum(0)
    return np.where(count >= 7, np.where(there, past, 0).sum(0) / np.maximum(count, 1), np.nan)


def nanoseconds(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).as_unit("ns").asi8


def minutes_to_and_from(ends, plan, unsure=()):
    """To the first release not before each time, of those that stood in the plans then, and from the last one that came before it.

    `plan` is outside.plans(), or just release times that were known all along. Inside the spells in `unsure` the next one is empty."""
    ends = nanoseconds(ends)
    if not isinstance(plan, pd.DataFrame):
        plan = pd.DataFrame(dict(release_utc=plan)).assign(seen_to=pd.Timestamp("2200-01-01", tz="UTC"), came=True)
    due, last = nanoseconds(plan.release_utc), nanoseconds(plan.seen_to)
    after, edges = np.full(len(ends), np.nan), np.unique(last)
    spell = np.searchsorted(edges, ends, side="right")  # inside one spell the plans do not change
    for s in np.unique(spell):
        here, seen = spell == s, np.unique(due[last >= edges[s]]) if s < len(edges) else due[:0]
        at = np.searchsorted(seen, ends[here], side="left")
        after[here] = np.where(at < len(seen), (np.r_[seen, 0][at] - ends[here]) / 6e10, np.nan)
    for first, told in unsure:
        after[(ends >= nanoseconds([first])[0]) & (ends < nanoseconds([told])[0])] = np.nan
    came = np.unique(due[plan.came.to_numpy(bool)])
    at = np.searchsorted(came, ends, side="left")
    before = np.where(at > 0, (ends - np.r_[0, came][at]) / 6e10, np.nan)
    return np.where(at > 0, after, np.nan), before


def fields(bars, base, note=None, releases=None):
    """`base` is the 61 fields of the same bars. Notes and news dates are read with checksum unless they are given."""
    note = outside.notes() if note is None else note
    releases, unsure = (outside.plans(), outside.UNSURE) if releases is None else (releases, ())
    chart = closed_bars.closed(bars, "H1")
    at, minute, ends = closed_bars.newest(bars, chart, "H1"), new_york.minute(bars.time), pd.DatetimeIndex(bars.time) + closed_bars.FIVE
    price = outside.seen(note, ends, "20min")
    out = {k: base[k].to_numpy() for k in FROM_61}
    out.update(bb_width_atr_h1=closed_bars.seen(width(chart), at), atr_z_h1=closed_bars.seen(swing_z(chart), at), ny_hour=minute // 60, ny_minute=minute % 60, session_minutes=session(minute),
               hour_sin=np.sin(minute * np.pi / 720), hour_cos=np.cos(minute * np.pi / 720), dow_sin=np.sin(new_york.weekday(bars.time) * 2 * np.pi / 7), volz_tod=against_the_clock(bars.volume, minute))
    for name, n in (("note_1h", 12), ("note_4h", 48)):
        out[name] = pd.Series(price).diff(n).to_numpy() / usual(price, n)
    out["news_next_minutes"], out["news_last_minutes"] = minutes_to_and_from(ends, releases, unsure)
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)[list(NAMES)].astype("float32")
