"""Do the clocks of the gold bars, the calendar and the ten-year note agree to the minute? A check of the files, not of the market. Part 0 of `phase_1c_v1`.

RELEASE  around each release of the calendar: the range of every one-minute bar of gold from 90 minutes before to 90 after, over the middle range of that same span. The profile is the
         middle of it over the releases. JUMP is the larger of the first two minutes over the mean of the ten minutes before, at T, an hour early and an hour late
AWAY     of the releases, how many have a jump an hour away that is more than twice the one at T
NOTE     gold and USB10Y_USD, five-minute log moves by the end of the bar, from 30 minutes before to 60 minutes after the releases: how they go together at the same bar, and with the
         note up to 12 bars earlier or later. Bars of five minutes show a fault of about three minutes or more, not of one or two

SEASONS  SUMMER and WINTER: New York and London both on, or both off, summer time. BETWEEN: the three to four weeks a year when only one of them is. A fault of an hour shows in one of these
PASSED   from 75 minutes before to 29 after, the profile is highest in minute 0 or 1 and the five-minute profile in the bar of T, and JUMP at T is at least 1.5 times that an hour away: for CPI, NFP
         and FOMC in every epoch, and for all kinds together in every season. Later than 29 minutes is not asked, for the Fed meets the press after 30. AWAY is at most a third, and one
         standard error more, for every
         kind in every epoch, every season of every epoch, and every year, where there are 8 or more. Gold was open at 97 of 100 releases, as a wrong date would not be. Gold and the note go most together at the same bar, in every epoch and season, and in both files of the note

One-minute bars are read for this check only. They are never used for a direction, and no size is told here, only when it is largest.
"""

import numpy as np
import pandas as pd

ZONE, LONDON = "America/New_York", "Europe/London"
EPOCHS, SEASONS, MAIN = ("2011-2021", "2022-2024", "2025-2026H1"), ("SUMMER", "WINTER", "BETWEEN"), ("cpi", "nfp", "fomc")
ROUND, TEN, LAGS, ODD = 90, 10, 12, 3  # minutes, minutes, bars, and how many times larger a jump an hour away must be to be told
EARLIEST, LATEST, OVER, TWICE, THIRD, FEW, SHUT = -75, 29, 1.5, 2, 1 / 3, 8, 0.03  # minutes, minutes, times, times, share, releases, share
NOTE_JOINED = pd.Timestamp("2015-10-01", tz="UTC")  # the notes are two files, one to here and one from here
MINUTE = 60 * 10**9


def stamps(time):
    return pd.DatetimeIndex(time).as_unit("ns").asi8


def season(time):
    """Which of the two cities is on summer time."""
    t = pd.DatetimeIndex(time)
    york, london = (np.array([x.dst() != pd.Timedelta(0) for x in t.tz_convert(z)]) for z in (ZONE, LONDON))
    return np.select([york & london, ~york & ~london], SEASONS[:2], SEASONS[2])


def epoch(time):
    year = pd.DatetimeIndex(time).tz_convert(ZONE).year
    return np.select([year <= 2021, year <= 2024], EPOCHS[:2], EPOCHS[2])


def grid(opened, value, at, steps, step):
    """Value of the bar that opened `steps` x `step` minutes from each time. NaN where there is none."""
    want = at[:, None] + steps * step * MINUTE
    i = np.minimum(np.searchsorted(opened, want), len(opened) - 1)
    return np.where(opened[i] == want, value[i], np.nan)


def profile(bars, at, step):
    """Range of each bar round each time, over the middle range of that span."""
    steps = np.arange(-ROUND // step, ROUND // step + 1)
    v = grid(stamps(bars.time), (bars.high - bars.low).to_numpy(float), at, steps, step)
    with np.errstate(invalid="ignore", divide="ignore"):
        return steps * step, v / np.nanmedian(v, 1, keepdims=True)


def jump(bars, at):
    v = grid(stamps(bars.time), (bars.high - bars.low).to_numpy(float), at, np.arange(-TEN, 2), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmax(v[:, TEN:], 1) / np.nanmean(v[:, :TEN], 1)


def parts(events):
    """Groups of releases that are looked at: each kind in each epoch, all in each season, each season of each epoch, and each year."""
    kind, when, part = events.event.to_numpy(), epoch(events.release_utc), season(events.release_utc)
    year = pd.DatetimeIndex(events.release_utc).tz_convert(ZONE).year.to_numpy()
    out = {(k, e): (kind == k) & (when == e) for k in dict.fromkeys(kind) for e in EPOCHS} | {("all", s): part == s for s in SEASONS}
    return out | {("season", f"{e} {s}"): (when == e) & (part == s) for e in EPOCHS for s in SEASONS} | {("year", str(y)): year == y for y in np.unique(year)}


def releases(minutes, five, events):
    at = stamps(events.release_utc)
    traded = np.isfinite(grid(stamps(minutes.time), minutes.close.to_numpy(float), at, np.arange(-TEN, 2), 1)).sum(1) >= TEN
    shut = events[~traded]
    events, at = events[traded].reset_index(drop=True), at[traded]
    off, one = profile(minutes, at, 1)
    off5, bar = profile(five, at, 5)
    now, early, late = (jump(minutes, at + k * 60 * MINUTE) for k in (0, -1, 1))
    away, near, near5 = np.fmax(early, late) > TWICE * now, (off >= EARLIEST) & (off <= LATEST), (off5 >= EARLIEST) & (off5 <= LATEST)
    rows = []
    for (kind, part), on in parts(events).items():
        if not on.any():
            continue
        line, line5 = np.nanmedian(one[on], 0), np.nanmedian(bar[on], 0)
        best, best5 = (o[w][np.where(np.isfinite(v[on][:, w]), v[on][:, w], -1).argmax(1)] for o, v, w in ((off, one, near), (off5, bar, near5)))
        j, e, l_ = (float(np.nanmedian(v[on])) for v in (now, early, late))
        peak, peak5 = int(off[near][np.nanargmax(line[near])]), int(off5[near5][np.nanargmax(line5[near5])])
        share, asked = float(away[on].mean()), kind in (*MAIN, "all")
        rows.append(dict(kind=kind, part=part, releases=int(on.sum()), peak_minute=peak, peak_bar=peak5, peak_minute_of_all=int(off[np.nanargmax(line)]), **{f"at_{k}": 100 * float((best == k).mean()) for k in (-1, 0, 1)},
                         at_bar_0=100 * float((best5 == 0).mean()), jump=j, jump_hour_early=e, jump_hour_late=l_, away=100 * share, peak_asked=asked,
                         PASSED=(not asked or (peak in (0, 1) and peak5 == 0 and j >= OVER * max(e, l_))) and (share <= THIRD + np.sqrt(THIRD * (1 - THIRD) / on.sum()) or on.sum() < FEW)))
    odd = events[np.fmax(early, late) > ODD * np.fmax(now, 1)]
    def told(x):
        return [f"{k} {v.tz_convert(ZONE):%Y-%m-%d %H:%M}" for v, k in zip(x.release_utc, x.event)]
    return pd.DataFrame(rows), dict(looks_an_hour_off=told(odd), no_trading=told(shut))


def moves(ends, log_close):
    """Five-minute moves by the end of the bar, only where the bar before ended five minutes earlier."""
    e, v = stamps(ends), np.asarray(log_close, float)
    return e[1:], np.where(np.diff(e) == 5 * MINUTE, np.diff(v), np.nan)


def together(gold, note, events):
    """Correlation of the two at each lag, in bars. Over 0: the note's bar ended later than gold's."""
    (ends, g), (when, n) = moves(*gold), moves(*note)
    at, steps = stamps(events.release_utc), np.arange(-5, 13)
    own = grid(ends, g, at, steps, 5)
    lags = np.arange(-LAGS, LAGS + 1)
    others = np.stack([grid(when, n, at, steps + k, 5) for k in lags])
    rows = []
    old = (pd.DatetimeIndex(events.release_utc) < NOTE_JOINED)
    groups = {e: epoch(events.release_utc) == e for e in EPOCHS} | {s: season(events.release_utc) == s for s in SEASONS} | {"OLD_NOTE_FILE": old, "NEW_NOTE_FILE": ~old}
    for part, on in groups.items():
        r = []
        for x in others:
            both = np.isfinite(own[on]) & np.isfinite(x[on])
            r.append(np.corrcoef(own[on][both], x[on][both])[0, 1] if both.sum() > 30 else np.nan)
        r = np.array(r)
        if not np.isfinite(r).any():
            continue
        top = int(lags[np.nanargmax(np.abs(r))])
        rows.append(dict(part=part, pairs=int((np.isfinite(own[on]) & np.isfinite(others[LAGS][on])).sum()), strongest_lag=top, **{f"lag_{k:+d}": float(r[LAGS + k]) for k in (-12, -2, -1, 0, 1, 2, 12)}, largest_other=float(np.nanmax(np.abs(np.delete(r, LAGS)))), PASSED=top == 0))
    return pd.DataFrame(rows)


def study(minutes, five, note, events):
    """(releases, those whose jump looks an hour off or that came while gold was shut, note against gold, all passed)."""
    events = events[(events.release_utc >= minutes.time.iloc[0]) & (events.release_utc >= pd.Timestamp("2011-01-01", tz=ZONE))].reset_index(drop=True)
    table, odd = releases(minutes, five, events)
    link = together((pd.DatetimeIndex(five.time) + pd.Timedelta("5min"), np.log(five.close.to_numpy(float))), (note.index, note.to_numpy()), events)
    return table, odd, link, bool(table.PASSED.all() and link.PASSED.all() and len(odd["no_trading"]) <= SHUT * len(events))