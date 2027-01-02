"""Gold has begun to break out of an hour that was told to be wild. What is known at that very moment, and did it go on or snap back? No orders, stops, targets, lots, spread or money.

HOUR      60 minutes from a full or half hour, T0. P0 is its open. WILD: the chance PLAIN of phase_1d_v2, as it was told year by year, is over the limit that held the top 15 percent of the
          year before. Everything is measured in the RULER, the mean H1 ATR of 20 trading days as it was at T0
TRIGGER   the first M5 bar of the hour that closes 0.4 or more from P0. T is when it closes, P that close, and SIDE the way it went. The bar that opens at a release is passed over, for
          its prices are the first five minutes after it, and so is the last bar of the hour
ON        the price goes 1.2 further the same way before it goes 0.5 back, within 60 minutes from T (HIT) or within what is left of the hour (HIT_REST). A bar that reaches both counts as back first
BACK      0.5 back came first. STILL: neither came. MIRROR: 1.2 back before 0.5 further, which is ON for somebody who bets against the break. ENDED: how far on the 60 minutes ended
LUCK      how often the same bars after T would have given ON, had a coin said of each of them whether it went on or back

Every field is known at T, and one with a way is turned so that plus is the way of the break.

BASE      ny_minute, bar (bars since T0), odds (of PLAIN), h1_vs_20d (at T0)
PRICE     move (P from P0), body (close minus open over the range of the trigger bar), wick (how much of that range lies beyond the close), reach (that range), straight (move over the whole
          range since T0), dip (furthest against the break since T0), hour_before (the 60 minutes before T0), volume_bar and volume_hour (log of ticks over what the last 20 days had at the same clock)
CONFIRM   note_5, silver_5: the ten-year note (its price: up when the yield falls) and silver in the last five minutes. note_hour, silver_hour: since T0. Over the usual step of 20 days times the
          root of the steps. agree: how many of the two went the way of the break in the last five minutes
BOOK      gold futures, best bid and ask, over the last 1 and 5 minutes. delta: net taken over all taken. cvd: net taken over what is usual. ofi: change in best-quote support over all quote changes.
          refill: new contracts at the best price behind the break against those in front of it. imbalance: waiting contracts, the same way. volume: log over the usual.
          absorb: net taken with the break over that plus how far the price went with it, both over the usual. 1 is much taken and no move, 0 is a move that nobody had to pay for
"""

import io
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM, checked, need, outside
from gx1.features import new_york
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees, steady_expansion as steady
from gx1.studies import big_moves_book_state_v1 as old_book, expansion_score_v1 as score, phase_1d_v1, phase_1d_v2

TOLD = phase_1d_v2.BEFORE.parent / "PHASE_1D_V2_20270102_001"
SHA = {"TREES.npz": "bcdd2ad571f5a2efb69312dd791e454ca63c7cdf008ab4438c338939bb6f0348", "NET_1/NET_1.npz": "1ca8327addf2c097f3b44db7eda756ec14f4b540c9a6fdd04725667f1dd2883a",
       "NET_2/NET_2.npz": "0aa13cf60fa9adf674df6a72a9c0e2289c04ca3bb19680be73be94a7d3879f6c", "NET_3/NET_3.npz": "670eb118731056f6f05a3710dffcceb3a3c8110f4c7a3489471e62fad695df12"}
SHARE, OUT, FAR, NEAR = 0.15, 0.4, 1.2, 0.5
BARS, FIVE, MINUTE = label.LONG, label.FIVE, 60 * 10**9
USUAL, DAYS, OLDEST = 5520, 20, "10min"
RACES = ("hit", "back", "still", "mirror", "same_bar", "ended")
GROUPS = dict(BASE=("ny_minute", "bar", "odds", "h1_vs_20d"), PRICE=("move", "body", "wick", "reach", "straight", "dip", "hour_before", "volume_bar", "volume_hour"),
              CONFIRM=("note_5", "silver_5", "note_hour", "silver_hour", "agree"))
LAST = (1, 5)  # minutes
BOOK = tuple(f"{k}_{n}m" for n in LAST for k in ("delta", "cvd", "ofi", "refill", "imbalance", "volume", "absorb"))
MONTH, WEEK = 27600, 6900  # minutes of trade in 20 and 5 days
UNKNOWN = 0.2  # of the volume. Trades where nobody knows who took are left out of net and taken, and a minute with more of them than this is not good
LINES, LONG = ("move", "taken", "ofi", "volume", "imbalance"), 15  # what the network-like model sees of each of the last 15 minutes
COLUMNS = ("bar_start_ns", "contract_index", "volume", "buy", "sell", "unknown", "volume_valid", "ofi_valid", "bbo_valid", "covered_ns", "opening_mid_tick", "closing_mid_tick", "ofi_contracts",
           "bid_refill_contracts", "ask_refill_contracts", "bid_depletion_contracts", "ask_depletion_contracts", "tw_imbalance")


class State(NamedTuple):
    rows: pd.DataFrame  # one line per trigger, by T
    x: pd.DataFrame
    path: np.ndarray  # the 12 bars after T: furthest on, furthest back, close, all from P, plus is the way of the break
    there: np.ndarray


def told(rows):
    """Chance and log odds of PLAIN for each start, as phase_1d_v2 said them, and which hours are WILD."""
    for name, sha in SHA.items():
        checked.raw(TOLD / name, sha)
    at = np.load(TOLD / "TREES.npz")["at"]
    where = np.minimum(np.searchsorted(at, rows["at"]), len(at) - 1)
    need(np.array_equal(at[where], rows["at"]), "HOURS_THAT_WERE_NEVER_TOLD")
    raw = phase_1d_v1.forecasts(TOLD, pd.DataFrame(dict(at=at)), main="TREES")[0]["BLEND"][where]
    return wild(raw, rows)


def wild(raw, rows):
    chance = score.calibrated(raw, rows.clean, rows.year, trees.FIRST)
    chance = np.where(rows["bars"] == BARS, chance, np.nan)
    return chance, np.nan_to_num(score.top_before(chance, rows.year, SHARE)) > 0.5


def found(bars, ruler, rows, releases):
    """The trigger of each hour in `rows`: number of the hour's line, bar in the hour, row of the bar, SIDE. Hours without one are left out."""
    opened, at = pd.DatetimeIndex(bars.time).as_unit("ns").asi8, rows["at"].to_numpy()
    row, there = label._window(opened, at, rows["bars"].to_numpy())
    close, first = bars.close.to_numpy(float), bars.open.to_numpy(float)[at]
    move = (close[row] - first[:, None]) / ruler[at - 1][:, None]
    on = there & (np.abs(move) >= OUT - 1e-9) & ~np.isin(opened[row], pd.DatetimeIndex(releases).as_unit("ns").asi8) & (np.arange(BARS) < BARS - 1)
    hour = np.flatnonzero(on.any(1) & (rows["bars"].to_numpy() == BARS))
    bar = on[hour].argmax(1)
    return hour, bar, row[hour, bar], np.sign(move[hour, bar])


def after(bars, k, side, unit):
    """The 12 bars after the bars `k`, and which of the lines may count: the last one is there, and no more than one is missing."""
    opened = pd.DatetimeIndex(bars.time).as_unit("ns").asi8
    want = opened[k][:, None] + FIVE * np.arange(1, BARS + 1)
    row = np.minimum(np.searchsorted(opened, want), len(opened) - 1)
    there = opened[row] == want
    high, low, close = ((bars[c].to_numpy(float)[row] - bars.close.to_numpy(float)[k][:, None]) / unit[:, None] for c in ("high", "low", "close"))
    up = side[:, None] > 0
    path = np.stack([np.where(up, high, -low), np.where(up, -low, high), np.where(up, close, -close)], 2)
    path[~there] = 0.0
    return path, there, there[:, -1] & (there.sum(1) >= BARS - 1)


@numba.njit
def _race(path, there, n):
    """HIT, BACK, STILL, MIRROR, the same bar reached both, ENDED. The first `n` bars."""
    on = back = near = far = -1
    ended = 0.0
    for i in range(n):
        if there[i]:
            a, b, ended = path[i, 0], path[i, 1], path[i, 2]
            if on < 0 and a >= FAR:
                on = i
            if near < 0 and a >= NEAR:
                near = i
            if back < 0 and b >= NEAR:
                back = i
            if far < 0 and b >= FAR:
                far = i
    hit = on >= 0 and (back < 0 or on < back)
    return np.array([hit, back >= 0 and not hit, on < 0 and back < 0, far >= 0 and (near < 0 or far < near), on >= 0 and on == back, ended], np.float64)


@numba.njit
def _tossed(path, there, n, bits):
    """HIT when every bar whose bit is set goes the other way, from where the last one ended."""
    was = now = 0.0
    for i in range(n):
        if there[i]:
            way = -1.0 if (bits >> np.uint64(i)) & np.uint64(1) else 1.0
            one, two = now + (path[i, 0] - was) * way, now + (-path[i, 1] - was) * way
            if min(one, two) <= -NEAR:
                return False
            if max(one, two) >= FAR:
                return True
            was, now = path[i, 2], now + (path[i, 2] - was) * way
    return False


@numba.njit(parallel=True)
def race(path, there, many, draws=400, seed=23):
    """(rows, len(RACES)) and LUCK, over the first `many` bars of each row."""
    out, luck = np.zeros((len(path), len(RACES))), np.zeros(len(path))
    for i in numba.prange(len(path)):
        out[i] = _race(path[i], there[i], many[i])
        hits = 0
        for d in range(draws):
            hits += _tossed(path[i], there[i], many[i], label._bits(seed, i, d))
        luck[i] = hits / draws
    return out, luck


@numba.njit
def one_coin(path, there, many, seed):
    """Invented answers: ON as one throw of the coin gave it. The size of the bars is real, which way they went is not."""
    out = np.zeros(len(path))
    for i in range(len(path)):
        out[i] = _tossed(path[i], there[i], many[i], label._bits(seed, i, 10**6))
    return out


# Fields


def usual_volume(bars):
    """Mean ticks of the bars that opened at the same New York time on the last 20 days that had one."""
    v = pd.Series(bars.volume.to_numpy(float))
    return v.groupby(new_york.minute(bars.time)).transform(lambda g: g.shift().rolling(DAYS, min_periods=DAYS // 2).mean()).to_numpy()


def price_fields(bars, at, bar, k, side, unit, usual):
    first, last = at, k
    start, high, low, close, v = (bars[n].to_numpy(float) for n in ("open", "high", "low", "close", "volume"))
    p0, reach = start[first], high[last] - low[last]
    top, floor, ticks, normal = high[last], low[last], v[last], usual[last]  # copies
    for back in range(1, BARS):  # the bars of the hour before the trigger bar
        here = last - back >= first
        b = last[here] - back
        top[here], floor[here] = np.maximum(top[here], high[b]), np.minimum(floor[here], low[b])
        ticks[here] += v[b]
        normal[here] += usual[b]
    with np.errstate(invalid="ignore", divide="ignore"):
        beyond = np.where(side > 0, high[last] - close[last], close[last] - low[last])
        return dict(move=side * (close[last] - p0) / unit, body=np.where(reach > 0, side * (close[last] - start[last]) / reach, 0.0), wick=np.where(reach > 0, beyond / reach, 0.0), reach=reach / unit,
                    straight=side * (close[last] - p0) / (top - floor), dip=np.where(side > 0, p0 - floor, top - p0) / unit, hour_before=side * (p0 - start[np.maximum(first - BARS, 0)]) / unit,
                    volume_bar=np.log(np.maximum(v[last], 1) / usual[last]), volume_hour=np.log(np.maximum(ticks, 1) / normal))


def went(close, begin, end, side):
    """How far another market went between two times, over its usual step times the root of the steps. Empty when a price is more than ten minutes old."""
    gap = np.diff(close.index.as_unit("ns").asi8, prepend=0)
    step = pd.Series(np.where(gap <= 4 * FIVE, np.diff(close.to_numpy(float), prepend=np.nan), np.nan), close.index)
    wide = np.sqrt((step**2).rolling(USUAL, min_periods=USUAL // 2).mean())
    steps = np.maximum((pd.DatetimeIndex(end) - pd.DatetimeIndex(begin)) / pd.Timedelta("5min"), 1)
    return side * (outside.seen(close, end, OLDEST) - outside.seen(close, begin, OLDEST)) / (outside.seen(wide, end, OLDEST) * np.sqrt(steps))


def confirm_fields(begin, now, side, markets):
    x = {}
    for name, close in markets.items():
        x[f"{name}_5"], x[f"{name}_hour"] = went(close, now - pd.Timedelta("5min"), now, side), went(close, begin, now, side)
    known = np.isfinite(x["note_5"]) & np.isfinite(x["silver_5"])
    return x | dict(agree=np.where(known, (np.nan_to_num(x["note_5"]) > 0) * 1.0 + (np.nan_to_num(x["silver_5"]) > 0), np.nan))


def minutes():
    """Every minute of the futures, from a file whose checksum is known."""
    data = checked.raw(old_book.FOLDER / "M1_GC_INPUTS.parquet", old_book.SHA["M1_GC_INPUTS"])
    m = pd.read_parquet(io.BytesIO(data), columns=list(COLUMNS), filters=[("bar_start_ns", "<", SEALED_FROM.value)])
    need((np.diff(m.bar_start_ns.to_numpy()) > 0).all(), "MINUTES_IN_ORDER")
    return m.reset_index(drop=True)


class Book:
    """Sums over the minutes before a time, and what is usual for them over the last 20 days of trade."""

    def __init__(self, m):
        self.start, self.contract = m.bar_start_ns.to_numpy(), m.contract_index.to_numpy()
        value = lambda k, ok: np.where(ok, np.nan_to_num(m[k].to_numpy(float)), 0.0)  # noqa: E731
        trade, quote, mid = m.volume.to_numpy() > 0, m.ofi_valid.to_numpy(bool), m.bbo_valid.to_numpy(bool)
        signed = trade & m.volume_valid.to_numpy(bool) & (m.unknown.to_numpy(float) <= UNKNOWN * m.volume.to_numpy(float))
        bid, ask = value("bid_refill_contracts", quote), value("ask_refill_contracts", quote)
        held = value("covered_ns", mid)
        self.of = dict(volume=value("volume", trade), net=value("buy", signed) - value("sell", signed), taken=value("buy", signed) + value("sell", signed), ofi=value("ofi_contracts", quote),
                       quotes=bid + ask + value("bid_depletion_contracts", quote) + value("ask_depletion_contracts", quote), refill=bid - ask, refills=bid + ask,
                       waiting=value("tw_imbalance", mid) * held, held=held, good=(signed & quote & mid).astype(float))
        self.sum = {k: np.r_[0.0, np.cumsum(v)] for k, v in self.of.items()}
        self.open, self.close = (np.where(mid, m[k].to_numpy(float), np.nan) for k in ("opening_mid_tick", "closing_mid_tick"))
        self.scale = {n: self._scale(n) for n in LAST}

    def _ends(self, now, n):
        b, a = (np.searchsorted(self.start, np.asarray(now) - s * MINUTE) for s in (0, n))
        return a, b

    def _raw(self, a, b, n):
        """Sums over the minutes a to b - 1, how far the mid price went, and whether enough of them are good."""
        s = {k: v[b] - v[a] for k, v in self.sum.items()}
        last, first = np.maximum(b - 1, 0), np.minimum(a, len(self.start) - 1)
        move = np.where(self.contract[last] == self.contract[first], self.close[last] - self.open[first], np.nan)
        return s, move, (b - a == n) & (s["good"] >= n - (n > 1)) & np.isfinite(move)

    def _scale(self, n):
        """Root mean square of net taken and of the move, and the mean volume, over the last 20 days, by the last minute of the window."""
        b = np.arange(n, len(self.start) + 1)
        whole = self.start[b - 1] - self.start[b - n] == (n - 1) * MINUTE
        s, move, ok = self._raw(b - n, b, n)
        d = pd.DataFrame(dict(net=s["net"] ** 2, move=move**2, volume=s["volume"]))[whole & ok]
        mean = d.rolling(MONTH, min_periods=WEEK).mean()
        out = pd.DataFrame(np.nan, range(len(self.start)), d.columns)
        out.iloc[b[whole & ok] - 1] = mean.to_numpy()
        out = out.ffill()
        return dict(net=np.sqrt(out.net.to_numpy()), move=np.sqrt(out.move.to_numpy()), volume=out.volume.to_numpy())

    def fields(self, now, side):
        """One line for each time, in nanoseconds. A window is empty when a minute in it is not good, or one of five."""
        x = {}
        for n in LAST:
            a, b = self._ends(now, n)
            s, move, ok = self._raw(a, b, n)
            usual = {k: v[np.maximum(b - 1, 0)] for k, v in self.scale[n].items()}
            with np.errstate(invalid="ignore", divide="ignore"):
                net, far = np.maximum(side * s["net"] / usual["net"], 0), np.maximum(side * move / usual["move"], 0)
                v = dict(delta=side * s["net"] / s["taken"], cvd=side * s["net"] / usual["net"], ofi=side * s["ofi"] / s["quotes"], refill=side * s["refill"] / s["refills"],
                         imbalance=side * s["waiting"] / s["held"], volume=np.log(s["volume"] / usual["volume"]), absorb=net / (net + far))
            x |= {f"{k}_{n}m": np.where(ok, q, np.nan) for k, q in v.items()}
        return pd.DataFrame(x)[list(BOOK)].replace([np.inf, -np.inf], np.nan)

    def lines(self, now, side):
        """(times, LINES, 15): each of the last 15 minutes, the newest last. And whether at least 13 of them are good: only then is it told."""
        out, good = np.zeros((len(now), len(LINES), LONG)), np.zeros(len(now))
        for j in range(LONG):
            f = self.fields_of_minute(np.asarray(now) - (LONG - 1 - j) * MINUTE, side)
            good += np.isfinite(f).all(1)
            out[:, :, j] = np.nan_to_num(f).clip(-5, 5)
        return out, good >= LONG - 2

    def fields_of_minute(self, now, side):
        a, b = self._ends(now, 1)
        s, move, ok = self._raw(a, b, 1)
        usual = {k: v[np.maximum(b - 1, 0)] for k, v in self.scale[1].items()}
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.c_[side * move / usual["move"], side * s["net"] / usual["net"], side * s["ofi"] / s["quotes"], np.log(s["volume"] / usual["volume"]), side * s["waiting"] / s["held"]]
        return np.where(ok[:, None] & np.isfinite(f), f, np.nan)


# All of it


def made(bars, ruler, rows, over, chance, is_wild, releases, markets):
    """The triggers of every hour, with fields and answers."""
    hour, bar, k, side = found(bars, ruler, rows, releases)
    path, there, whole = after(bars, k, side, ruler[rows["at"].to_numpy()[hour] - 1])
    hour, bar, k, side, path, there = (v[whole] for v in (hour, bar, k, side, path, there))
    r = rows.iloc[hour].reset_index(drop=True)
    at, unit, begin = r["at"].to_numpy(), ruler[r["at"].to_numpy() - 1], pd.DatetimeIndex(r.time)
    now = pd.DatetimeIndex(bars.time)[k] + pd.Timedelta("5min")
    order = np.lexsort((begin.asi8, now.asi8))
    full, rest = (race(path, there, n) for n in (np.full(len(k), BARS), BARS - 1 - bar))
    out = pd.DataFrame(dict(begin=begin, time=now, end=now + pd.Timedelta("60min"), at=at, k=k, bar=bar, side=side, p0=bars.open.to_numpy(float)[at], p=bars.close.to_numpy(float)[k], ruler=unit,
                            wild=is_wild[hour], chance=chance[hour], whole_hour=new_york.minute(begin) % 60 == 0, week=r.week, year=r.year, epoch=r.epoch,
                            **{n: full[0][:, i] for i, n in enumerate(RACES)}, luck=full[1], **{f"{n}_rest": rest[0][:, i] for i, n in enumerate(RACES)}, luck_rest=rest[1]))
    p = np.clip(chance[hour], 1e-6, 1 - 1e-6)
    x = pd.DataFrame(dict(ny_minute=new_york.minute(now), bar=bar, odds=np.log(p / (1 - p)), h1_vs_20d=over[hour]) | price_fields(bars, at, bar, k, side, unit, usual_volume(bars)) | confirm_fields(begin, now, side, markets))
    x = x[[n for g in GROUPS.values() for n in g]].replace([np.inf, -np.inf], np.nan)
    return State(out.iloc[order].reset_index(drop=True), x.iloc[order].reset_index(drop=True), path[order], there[order])


def load(end=SEALED_FROM):
    """Every trigger from 2011 whose prices are all from before `end`, and the hours they come from."""
    t = steady.ready(end)
    chance, is_wild = told(t.rows)
    return made(t.bars, t.atr, t.rows, t.x.h1_vs_20d.to_numpy(float), chance, is_wild, outside.events().release_utc.unique(), dict(note=outside.notes(), silver=outside.five_minute("XAG_USD"))), t.rows.assign(wild=is_wild)
