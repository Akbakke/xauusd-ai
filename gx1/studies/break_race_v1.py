"""When gold breaks yesterday's or the last 12 hours' high or low, how far does it run each way, and which way first? No orders, stops, targets or costs. Part 2 of `phase_1c_v1`.

BREAK    an M5 bar closes outside the level. YESTERDAY: the last whole trading day, 17:00 to 17:00 in New York, and one of the three closes before was inside. RANGE_12H: the 144 bars before.
         None of the 12 bars before did the same that way. Only the first each way in a window that is clear of releases. P is that close, and the H1 ATR is the last one known then
WINDOW   LONDON 03:00 to 05:00 and NEW_YORK 08:00 to 10:30 by the clock of New York, no release from an hour before to two hours after
RACE     the next 60 or 120 minutes, in H1 ATR from P, FORWARD being the way of the break
  RAN        1.5 forward before 0.5 against
  RAN_LATE   0.5 against first, and then 1.5 forward before 1.5 against: shaken out first, and then right
  HUNT       0.5 against first, and then 1.5 against before 1.5 forward: a false break that runs the other way
  FELL_BACK  0.5 against first, and neither end in time
  STILL      none of it in time. These five are all there is
  MIRROR     1.5 against before 0.5 forward: RAN the other way
  WENT_ON    1.5 forward before 1.5 against, which is RAN and RAN_LATE together: HUNT the other way, since 1.5 against always passes 0.5 first. A bar that reaches 1.5 both ways is
             HUNT and WENT_ON both, so that the two are treated alike
  HUNT_FAR   as HUNT, but 2.0 against: 1.5 further from where it turned
  FURTHER    it went further forward than against
         A bar that reaches both marks counts as against first, here and in every yardstick
MFE, MAE the furthest forward, and the furthest against. ENDED: how far forward the window ended, under 0 when against. Its mean is 0 when a break says nothing

HUNT is more common than RAN when nothing is known: it asks for 1.5 and bears a swing of 1.5 the other way, and RAN bears 0.5. So RAN is held against MIRROR, and HUNT against WENT_ON, on the same
breaks. A break that says nothing makes each pair alike, however large the bars are, as long as they are as large outside the level as inside. Larger bars outside alone make RAN and WENT_ON more
common, and then ENDED still has a mean of 0

ORDINARY   full and half hours with no opening and no release, each counted as a break both ways. Bars are larger in London and New York and after a break, and larger bars run further both
           ways. So a difference from here says how common it is, and not that the level means something
SAME_CLOCK all bars of the same window, both ways, each half hour as heavy as among the breaks (in the answers, and plain in the table of numbers)
COIN       the same windows after the break, each bar as large as it was, where a coin says whether it went up or down

An interval takes a week as one observation, and is never narrower than that of two shares with each break as one
"""

import numba
import numpy as np
import pandas as pd

from gx1.features import new_york
from gx1.gbdt import data
from gx1.studies import big_moves_v1 as moves
from gx1.studies import expansion_state_v1 as expansion
from gx1.studies import range_anatomy_v1 as anatomy

RUN, AGAINST, FAR = 1.5, 0.5, 2.0  # H1 ATR
WINDOWS = {"LONDON": (180, 300), "NEW_YORK": (480, 630)}  # the bar closes after the first and not after the second, minutes of the day in New York
MINUTES = (60, 120)
RACES = ("ran", "ran_late", "hunt", "fell_back", "still", "mirror", "went_on", "hunt_far", "further", "same_bar", "mfe", "mae", "ended")
NAMES = tuple(f"{n}_{w}" for w in MINUTES for n in RACES)
AT = {n: i for i, n in enumerate(NAMES)}
SHARES = RACES[:-3]
OTHER_WAY = {"ran": "mirror", "hunt": "went_on"}
LEVELS = ("YESTERDAY", "RANGE_12H")
CHECKS = tuple(f"{k}_TOUCH" for k in LEVELS)  # the bar only has to trade outside


@numba.njit
def _race(path, there, side, out):
    forward = against = ended = 0.0
    up = half = down = far = back = -1  # the bar where each mark is reached
    k = 0
    for i in range(path.shape[0]):
        if there[i]:
            a, b = (path[i, 1], -path[i, 2]) if side > 0 else (-path[i, 2], path[i, 1])
            forward, against, ended = max(forward, a), max(against, b), path[i, 3] * side
            if up < 0 and a >= RUN:
                up = i
            if half < 0 and b >= AGAINST:
                half = i
            if down < 0 and b >= RUN:
                down = i
            if far < 0 and b >= FAR:
                far = i
            if back < 0 and a >= AGAINST:
                back = i
        if i + 1 == MINUTES[k] // 5:
            at = len(RACES) * k
            ran = up >= 0 and (half < 0 or up < half)
            first = half >= 0 and not ran
            hunt = first and down >= 0 and (up < 0 or down <= up)
            late = first and not hunt and up >= 0
            out[at], out[at + 1], out[at + 2], out[at + 3], out[at + 4] = ran, late, hunt, first and not hunt and not late, not ran and not first
            out[at + 5] = down >= 0 and (back < 0 or down < back)
            out[at + 6] = up >= 0 and (down < 0 or up <= down)
            out[at + 7] = first and far >= 0 and (up < 0 or far <= up)
            out[at + 8] = 1.0 if forward > against else 0.5 if forward == against else 0.0
            out[at + 9], out[at + 10], out[at + 11], out[at + 12] = up >= 0 and up == half, forward, against, ended
            k += 1
            if k == len(MINUTES):
                break


@numba.njit(parallel=True)
def race(path, there, side):
    out = np.zeros((len(path), len(NAMES)))
    for i in numba.prange(len(path)):
        _race(path[i], there[i], side[i], out[i])
    return out


def breaks(bars):
    """+1, -1 or 0 on every bar for each level."""
    t, close = moves.tape(bars), bars.close.to_numpy(float)
    high, low = bars.high.to_numpy(float), bars.low.to_numpy(float)
    n = expansion.RANGES["RANGE_12H"]
    top, floor = new_york.yesterday(bars)
    roof, ground = expansion.before(high, n, "max"), expansion.before(low, n, "min")
    def touch(a, b):
        with np.errstate(invalid="ignore"):
            out = expansion.both((high > a) & (expansion.before(high, 3, "max") <= a), (low < b) & (expansion.before(low, 3, "min") >= b))
        return out
    with np.errstate(invalid="ignore"):
        raw = dict(YESTERDAY=expansion.crosses(t, close, top, floor), RANGE_12H=expansion.both(close > roof, close < ground), YESTERDAY_TOUCH=touch(top, floor), RANGE_12H_TOUCH=expansion.both(high > roof, low < ground))
    return {k: expansion.fresh(np.asarray(v, np.int8), expansion.HOUR) for k, v in raw.items()}


def starts(bars, events):
    """Every break, and every bar of the windows. The time is when the bar closed."""
    ends = pd.DatetimeIndex(bars.time) + pd.Timedelta("5min")
    minute, date = new_york.minute(ends), new_york.local(ends).dt.floor("D").to_numpy()
    calm = anatomy.free(ends, events.release_utc)
    parts = []
    for window, (a, b) in WINDOWS.items():
        on = calm & (minute > a) & (minute <= b)
        parts.append(pd.DataFrame(dict(level="SAME_CLOCK", window=window, time=ends[on], side=0)))
        for level, side in breaks(bars).items():
            i = np.flatnonzero(on & (side != 0))
            d = pd.DataFrame(dict(level=level, window=window, time=ends[i], side=side[i], date=date[i]))
            parts.append(d.drop_duplicates(["date", "side"]).drop(columns="date"))
    s = pd.concat(parts, ignore_index=True)
    plain = anatomy.starts("2011-01-01", bars.time.iloc[-1].tz_convert(anatomy.ZONE).strftime("%Y-%m-%d"), events)
    plain = plain[plain.group == "ORDINARY"].assign(level="ORDINARY", window="ANY", side=0).drop(columns="group")
    s = pd.concat([s[s.time >= pd.Timestamp("2011-01-01", tz=anatomy.ZONE)], plain], ignore_index=True)
    return s.assign(half_hour=new_york.minute(s.time - pd.Timedelta("1min")) // 30)


def prepare(bars, events):
    return anatomy.windows(bars, data.atr(bars), starts(bars, anatomy.since(events)), from_close=True)[:3]


class Outcome:
    """Numbers of each start. A yardstick is a break up and a break down, each half as heavy."""

    def __init__(self, s, path, there):
        self.side, ones = s.side.to_numpy(float), np.ones(len(path))
        self.up, self.down = race(path, there, ones), race(path, there, -ones)
        side = self.side[:, None]
        self.mean = np.where(side == 0, (self.up + self.down) / 2, np.where(side > 0, self.up, self.down))

    def each(self, at):
        """One row for each way a start is counted. A median must be taken of these: the mean of the two ways is half the range, and no MFE."""
        side = self.side[at]
        return np.vstack([self.up[at[side >= 0]], self.down[at[side <= 0]]])


def groups(level_names=(*LEVELS, *CHECKS)):
    return [(k, w) for k in level_names for w in WINDOWS]


def weights(s, rows, like):
    """How heavy each row of a yardstick is, so that every half hour counts as much as it does among the breaks."""
    half, own = s.half_hour.to_numpy(), np.bincount(s.half_hour.to_numpy()[like], minlength=48)
    there = np.bincount(half[rows], minlength=48)
    return np.divide(own, there, out=np.zeros(48), where=there > 0)[half[rows]]


def share(v, w, week, weight):
    """Percent, and the same in each draw of weeks."""
    n = weight.shape[1]
    top, under = np.bincount(week, v * w, n), np.bincount(week, w, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * top.sum() / under.sum(), 100 * (weight @ top) / (weight @ under)


def wider(spread, one, n, two, m):
    """The interval of a gap between two shares: by weeks, and never narrower than with each case as one. Few hits make the weekly one far too narrow."""
    return tuple(float(f(v)) for f, v in zip((min, max), zip(anatomy.span(spread), anatomy.apart(one, n, two, m))))


def study(s, path, there, coins=anatomy.COINS, draws=anatomy.DRAWS, seed=29):
    """(numbers of each group and epoch, answers, every break with its numbers)."""
    x, level, window, way = Outcome(s, path, there), s.level.to_numpy(), s.window.to_numpy(), s.side.to_numpy()
    rng, broke = np.random.default_rng(seed), np.flatnonzero(way != 0)
    side = way[broke].astype(float)
    luck = np.stack([race(anatomy.turned(path[broke], there[broke], rng.choice((-1.0, 1.0), there[broke].shape)), there[broke], side) for _ in range(coins)])
    place = np.full(len(s), -1)
    place[broke] = np.arange(len(broke))
    numbers, answers = [], []
    for epoch, on in anatomy.epochs(s).items():
        week, weight = anatomy.draws_of(s, on, draws)

        def tell(level_, window_, at, way_="BOTH"):
            own = x.each(at)
            row = dict(level=level_, window=window_, way=way_, epoch=epoch, breaks=len(at), weeks=len(np.unique(week[at]))) | told(own)
            if level_ not in ("ORDINARY", "SAME_CLOCK"):
                for m in MINUTES:
                    row[f"mfe_minus_mae_{m}_95"] = anatomy.span(anatomy.drawn(x.mean[at, AT[f"mfe_{m}"]] - x.mean[at, AT[f"mae_{m}"]], week[at], weight, 0.5))
                    row[f"ended_{m}_95"] = anatomy.span(anatomy.drawn(x.mean[at, AT[f"ended_{m}"]], week[at], weight))
                    for n in ("ran", "ran_late", "hunt", "went_on", "further"):
                        share_, spread = share(x.mean[at, AT[f"{n}_{m}"]], np.ones(len(at)), week[at], weight)
                        row[f"{n}_{m}_95"] = [round(float(f(v)), 4) for f, v in zip((min, max), zip(anatomy.span(spread), anatomy.wilson(share_, len(at))))]
            numbers.append(row)

        ordinary = np.flatnonzero(on & (level == "ORDINARY"))
        tell("ORDINARY", "ANY", ordinary)
        for k, w in groups():
            at = np.flatnonzero(on & (level == k) & (window == w))
            clock = np.flatnonzero(on & (level == "SAME_CLOCK") & (window == w))
            if not len(at):
                continue
            if k == LEVELS[0]:
                tell("SAME_CLOCK", w, clock)
            tell(k, w, at)
            for name, one in (("HIGH", 1), ("LOW", -1)) if k in LEVELS else ():
                if (way[at] == one).any():
                    tell(k, w, at[way[at] == one], name)
            heavy, enough = {"ORDINARY": (ordinary, np.ones(len(ordinary))), "SAME_CLOCK": (clock, weights(s, clock, at))}, len(at) >= anatomy.LEAST
            for m in MINUTES:
                for n in ("ran", "hunt", "ran_late", "went_on", "mirror", "hunt_far", "further"):
                    j = AT[f"{n}_{m}"]
                    mine, spread = share(x.mean[at, j], np.ones(len(at)), week[at], weight)
                    row = dict(level=k, window=w, epoch=epoch, minutes=m, question=n, breaks=len(at), value=mine)

                    def answer(against, other, low, high):
                        answers.append(row | dict(against=against, other=other, gap=mine - other, low=low, high=high, side=(int(low > 0) - int(high < 0)) * enough))

                    for name, (r, v) in heavy.items():
                        other, other_spread = share(x.mean[r, j], v, week[r], weight)
                        answer(name, other, *wider(spread - other_spread, mine, len(at), other, v.sum() ** 2 / (v**2).sum()))
                    made = 100 * luck[:, place[at], j].mean(1)
                    low, high = anatomy.span(made)
                    answer("COIN", made.mean(), mine - high, mine - low)
                    if n in OTHER_WAY:
                        other, other_spread = share(x.mean[at, AT[f"{OTHER_WAY[n]}_{m}"]], np.ones(len(at)), week[at], weight)
                        answer("MIRROR", other, *wider(spread - other_spread, mine, len(at), other, len(at)))
    return pd.DataFrame(numbers), clear(pd.DataFrame(answers)), s.iloc[broke].assign(**{n: x.mean[broke, i] for n, i in AT.items()})


def told(x):
    """Shares in percent, and the middle and upper quarter of how far it went. One row of `x` for each break."""
    out = {}
    for m in MINUTES:
        far = {n: x[:, AT[f"{n}_{m}"]] for n in ("mfe", "mae")}
        out |= {f"{n}_{m}": 100 * x[:, AT[f"{n}_{m}"]].mean() for n in SHARES}
        out |= {f"{n}_{m}_{q}": float(np.percentile(v, p)) for n, v in far.items() for q, p in (("median", 50), ("p75", 75))}
        out[f"mfe_minus_mae_{m}_median"], out[f"ended_{m}_mean"] = float(np.median(far["mfe"] - far["mae"])), float(x[:, AT[f"ended_{m}"]].mean())
    return out


def clear(t):
    """CLEAR is 1 or -1 when both new epochs are on that side. MAIN are the questions set before the run."""
    keys = ["level", "window", "minutes", "question", "against"]
    both = t[t.epoch.isin(anatomy.EPOCHS[1:])].groupby(keys).side.agg(["min", "max"])
    t = t.merge(both.assign(CLEAR=np.where(both["min"] == 1, 1, np.where(both["max"] == -1, -1, 0)))[["CLEAR"]].reset_index(), on=keys)
    return t.assign(MAIN=t.level.isin(LEVELS) & t.question.isin(("ran", "hunt")) & t.against.isin(("ORDINARY", "COIN", "MIRROR")))


def wolf(s, path, there, tries=200, draws=600, seed=31):
    """Bars of the windows drawn at random and given a side by a coin, as many as the breaks of yesterday's range. How often are they said to differ from the rest?"""
    rng, level, window, epoch = np.random.default_rng(seed), s.level.to_numpy(), s.window.to_numpy(), s.epoch.to_numpy()
    plain = np.flatnonzero(level == "SAME_CLOCK")
    t, hits, x = s.iloc[plain].reset_index(drop=True), [], Outcome(s.iloc[plain], path[plain], there[plain])
    for e in (1, 2):
        week, weight = anatomy.draws_of(t, (t.epoch == e).to_numpy(), draws)
        for w in WINDOWS:
            here, many = np.flatnonzero((t.epoch == e) & (t.window == w)), int(((level == LEVELS[0]) & (window == w) & (epoch == e)).sum())
            usual = {n: share(x.mean[here, AT[n]], np.ones(len(here)), week[here], weight) for n in ("ran_60", "hunt_120")}
            for i in range(tries):
                at, up = rng.choice(here, many, replace=False), rng.random(many) < 0.5
                for n, (other, b) in usual.items():
                    mine, a = share(np.where(up, x.up[at, AT[n]], x.down[at, AT[n]]), np.ones(many), week[at], weight)
                    low, high = wider(a - b, mine, many, other, len(here))
                    hits.append((w, n, anatomy.EPOCHS[e], i, int(low > 0) - int(high < 0), high - low))
    d = pd.DataFrame(hits, columns=["window", "question", "epoch", "run", "side", "width"])
    both = d.groupby(["window", "question", "run"]).side.sum().abs().eq(2).groupby(["window", "question"]).mean()
    return d.assign(hit=d.side != 0).groupby(["window", "question", "epoch"]).agg(one_sided=("hit", "mean"), width=("width", "median")).round(3), both
