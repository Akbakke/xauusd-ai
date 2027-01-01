"""Do rates, other markets or gold's own trend tell which way gold goes over the next 1, 3 and 5 trading days? No trades, no costs. Part 3 of `phase_1c_v1`.

DAY      a trading day ends 17:00 in New York and has at least 100 five-minute bars. All is as known then, and every day is a start
MOVE     the close 1, 3 or 5 trading days later minus this close, in D1 ATR14 as known now
SIGNS    read so that UP is what usually goes with higher gold. The opposite is seen just as well: it has fewer right than luck
  REAL_YIELD_nD, NOTE_nD   the real ten-year yield fell, or the ten-year note rose, over the last n days. The yield of a day is known 17:00 the next working day
  VIX_HIGH, VIX_nD         the VIX is over its middle of 250 days, or rose over n days
  SILVER_nD, COPPER_nD, OIL_nD   did better than gold over n days: UP. STOCKS_nD: S&P 500 did better than gold: DOWN
  GOLD_nD                  gold's own move over n days goes on
  OVER_20D, OVER_50D       gold over its mean of 20 or 50 days. TREND_D1: both agree. TREND_W1: over the mean of the last 20 whole weeks
  TREND_WILD, TREND_CALM   TREND_D1 while D1 ATR in percent of the price is over or under its middle of 250 days
  VOTE                     at least two more of REAL_YIELD_5D, NOTE_5D, SILVER_5D and TREND_D1 one way than the other
         UP_MOVE and DOWN_MOVE are the mean move after each, and MEAN_MOVE the mean with a DOWN turned
POINTS   percent right minus what the same number of ups and downs gets by luck in that epoch. Gold rose for years, so percent right alone says little

Days lie on top of each other, so an uncertainty takes four calendar weeks as one observation. SCORE: the lower of |points / uncertainty| in 2022-2024 and 2025-June 2026, 0 when they
disagree on the side. The CEILING is what the best of all cells gets in 95 of 100 runs when the moves are shifted in time inside each epoch. STABLE: over it, and the same side in 2011-2021
"""

import numba
import numpy as np
import pandas as pd
from scipy.stats import t as student

from gx1.data import need, outside
from gx1.features import new_york
from gx1.features import outside_markets_v1 as panel

EPOCHS = ("2011-2021", "2022-2024", "2025-2026H1")
AHEAD, AGO, MIDDLE, BLOCK = (1, 3, 5), (1, 3, 5), 250, 4  # days, days, days, weeks
SHIFTS, LEAST_SHIFT, PERCENT = 4000, 30, 95.0
MARKETS = {"NOTE": "USB10Y_USD", "SILVER": "XAG_USD", "COPPER": "XCU_USD", "OIL": "WTICO_USD", "STOCKS": "SPX500_USD"}
AGAINST_GOLD = {"SILVER": 1, "COPPER": 1, "OIL": 1, "STOCKS": -1}


def days(bars):
    """Trading days by when they ended, with close and D1 ATR14 (Wilder)."""
    day = (new_york.local(bars.time) + new_york.SEVEN).dt.floor("D")
    d = pd.DataFrame(dict(high=bars.high.to_numpy(float), low=bars.low.to_numpy(float), close=bars.close.to_numpy(float))).groupby(day.to_numpy()).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "size"))
    d = d[d.n >= new_york.LEAST_BARS]
    was = d.close.shift()
    span = pd.concat([d.high - d.low, (d.high - was).abs(), (d.low - was).abs()], axis=1).max(axis=1)
    return d.assign(atr=span.ewm(alpha=1 / 14, adjust=False).mean(), end=(d.index + pd.Timedelta("17h")).tz_localize(new_york.ZONE).tz_convert("UTC"))


def load():
    return {k: panel.load(v)[0] for k, v in MARKETS.items()} | {k: outside.daily(v) for k, v in (("VIX", "VIXCLS"), ("REAL_YIELD", "DFII10"))}


def signs(d, o):
    """+1, -1 or 0 at the end of every day."""
    gold, out = np.log(d.close), {}
    x = {k: pd.Series(outside.seen(o[k], d.end, "5D" if k in ("VIX", "REAL_YIELD") else "1D"), d.index) for k in o}
    for n in AGO:
        out |= {f"REAL_YIELD_{n}D": -x["REAL_YIELD"].diff(n), f"NOTE_{n}D": x["NOTE"].diff(n), f"VIX_{n}D": x["VIX"].diff(n)}
        out |= {f"{k}_{n}D": way * (x[k].diff(n) - gold.diff(n)) for k, way in AGAINST_GOLD.items()}
        out[f"GOLD_{n}D"] = gold.diff(n)
    out["VIX_HIGH"] = x["VIX"] - x["VIX"].rolling(MIDDLE, min_periods=MIDDLE // 2).median()
    out["GOLD_20D"] = gold.diff(20)
    for n in (20, 50):
        out[f"OVER_{n}D"] = d.close - d.close.rolling(n).mean()
    out = {k: np.sign(np.nan_to_num(v.to_numpy(float))) for k, v in out.items()}
    week = d.index - pd.to_timedelta(d.index.dayofweek, unit="D")
    whole = d.close.groupby(week).last().rolling(20).mean().shift()  # the mean of the 20 weeks before this one
    out["TREND_W1"] = np.sign(np.nan_to_num((d.close.to_numpy() - whole.reindex(week).to_numpy())))
    out["TREND_D1"] = np.where(out["OVER_20D"] == out["OVER_50D"], out["OVER_20D"], 0)
    size = d.atr / d.close
    middle = size.rolling(MIDDLE, min_periods=MIDDLE // 2).median()
    out |= {"TREND_WILD": np.where(size > middle, out["TREND_D1"], 0), "TREND_CALM": np.where(size <= middle, out["TREND_D1"], 0)}
    votes = sum(out[k] for k in ("REAL_YIELD_5D", "NOTE_5D", "SILVER_5D", "TREND_D1"))
    out["VOTE"] = np.where(np.abs(votes) >= 2, np.sign(votes), 0)
    return {k: np.asarray(v, float) for k, v in out.items()}


class Table:
    """Days from 2011 on with a sign, the moves that follow, and the blocks of weeks."""

    def __init__(self, bars, o):
        d = days(bars)
        every = signs(d, o)
        close = d.close.to_numpy()
        ahead = {h: np.r_[close[h:] - close[:-h], np.full(h, np.nan)] / d.atr.to_numpy() for h in AHEAD}
        on = (d.index >= "2011-01-01")
        self.day, self.names = d.index[on], tuple(every)
        self.sign = np.stack([every[k][on] for k in self.names])
        self.move = {h: v[on] for h, v in ahead.items()}
        self.epoch = np.select([self.day.year <= 2021, self.day.year <= 2024], [0, 1], 2)
        self.block = ((self.day - pd.Timestamp("2010-12-27")).days // (7 * BLOCK)).to_numpy()
        need(len(self.day) > 0, "NO_DAYS")


@numba.njit
def _points(sign, y, block, blocks):
    """Points over luck of one sign, as a share from -1 to 1, and its uncertainty. `y` is the side of each move."""
    n, up, hit, call, total = 0, 0.0, 0.0, 0.0, len(y)
    for i in range(total):
        up += y[i]
        if sign[i] != 0:
            n += 1
            hit += sign[i] * y[i]
            call += sign[i]
    if n < 2:
        return np.nan, np.nan
    mean = up / total
    points, left = (hit - mean * call) / n, np.zeros(blocks)
    for i in range(total):
        e = y[i] - mean
        left[block[i]] += ((sign[i] * e - points) / n if sign[i] != 0 else 0.0) - call / n * e / total
    return points, np.sqrt((left**2).sum() * blocks / (blocks - 1))


@numba.njit(parallel=True)
def _shifted(sign, y, block, blocks, by):
    out = np.zeros((len(by), len(sign)))
    for k in numba.prange(len(by)):
        rolled = np.roll(y, by[k])
        for j in range(len(sign)):
            p, u = _points(sign[j], rolled, block, blocks)
            out[k, j] = p / u if u > 1e-12 else 0.0
    return out


def part(t, e, h):
    """The days of an epoch whose move is known, numbered blocks, and the side of each move."""
    on = np.flatnonzero((t.epoch == e) & np.isfinite(t.move[h]))
    _, block = np.unique(t.block[on], return_inverse=True)
    return on, block, int(block.max()) + 1, np.sign(t.move[h][on])


def lowest(a, b):
    """The weaker of two, when they are on the same side."""
    return np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0.0)


def ceiling(t, shifts=SHIFTS, seed=37):
    """What the best cell gets when the moves are shifted in time, and how many cells get there. The same shift for every sign and horizon in an epoch."""
    rng, best = np.random.default_rng(seed), []
    days_ = {e: min(len(part(t, e, h)[0]) for h in AHEAD) for e in (1, 2)}
    by = {e: rng.integers(LEAST_SHIFT, n - LEAST_SHIFT, shifts) for e, n in days_.items()}
    for h in AHEAD:
        two = []
        for e in (1, 2):
            on, block, blocks, y = part(t, e, h)
            two.append(_shifted(t.sign[:, on], y, block, blocks, by[e]))
        best.append(lowest(*two))
    all_ = np.concatenate(best, 1)
    return float(np.percentile(all_.max(1), PERCENT)), all_


def numbers(t):
    """Every sign, horizon and epoch."""
    rows = []
    for h in AHEAD:
        for e, name in enumerate(EPOCHS):
            on, block, blocks, y = part(t, e, h)
            move, far = t.move[h][on], student.ppf(0.5 + PERCENT / 200, blocks - 1)
            for j, sign in enumerate(t.names):
                s = t.sign[j, on]
                up, down, n = s > 0, s < 0, int((s != 0).sum())
                p, u = _points(s, y, block, blocks)
                over, unsure = _points(s, move, block, blocks)  # the same with the size of each move in place of its side
                with np.errstate(invalid="ignore"):
                    rows.append(dict(sign=sign, days=h, epoch=name, n=n, blocks=blocks, up=int(up.sum()), up_right=50 + 50 * y[up].mean() if up.any() else np.nan, down=int(down.sum()), down_right=50 - 50 * y[down].mean() if down.any() else np.nan,
                                     right=50 + 50 * (s * y)[s != 0].mean() if n else np.nan, luck=50 + 50 * y.mean() * s.sum() / n if n else np.nan, points=50 * p, low=50 * (p - far * u), high=50 * (p + far * u), score=p / u if u > 1e-12 else 0.0,
                                     mean_move=(s * move)[s != 0].mean() if n else np.nan, up_move=move[up].mean() if up.any() else np.nan, down_move=move[down].mean() if down.any() else np.nan, mean_move_over_luck=over, mean_move_over_luck_low=over - far * unsure, mean_move_over_luck_high=over + far * unsure, all_up=50 + 50 * y.mean(), all_mean=move.mean()))
    return pd.DataFrame(rows)


def study(bars, o=None, shifts=SHIFTS):
    """(every cell, the verdicts, ceiling)."""
    t = Table(bars, o or load())
    table, (top, luck) = numbers(t), ceiling(t, shifts)
    z = table.pivot(index=["sign", "days"], columns="epoch", values="score")
    score = lowest(z[EPOCHS[1]].to_numpy(), z[EPOCHS[2]].to_numpy())
    v = z.rename(columns=lambda k: f"z {k}").assign(score=score, side=np.sign(z[EPOCHS[1]]) * (score > 0), OVER_CEILING=score > top, STABLE=(score > top) & (z[EPOCHS[0]] * z[EPOCHS[1]] > 0)).reset_index()
    both = float(((luck > 2).sum(1)).mean())
    return table, v.sort_values("score", ascending=False), dict(ceiling=round(top, 4), cells=len(v), best=round(float(score.max()), 4), stable=int(v.STABLE.sum()), over_2=int((score > 2).sum()), over_2_by_luck=round(both, 3), luck_best_middle=round(float(np.median(luck.max(1))), 4))


def rehearse(bars, o=None):
    """Counts and how unsure the points are. No right or wrong is told."""
    t = Table(bars, o or load())
    table, (top, luck) = numbers(t), ceiling(t, 1000)
    table["half_width"] = (table.high - table.low) / 2
    return table.groupby(["days", "epoch"])[["n", "blocks", "half_width"]].median().round(1), dict(ceiling=round(top, 3), one_cell_over_2=round(float((luck > 2).mean()), 5)), table.pivot_table(index="sign", columns="epoch", values="n", aggfunc="first")