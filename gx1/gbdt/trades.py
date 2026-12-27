"""PARKED until the direction is good enough: triple barrier on real bid and ask, and what trades would have been worth.

The user, 27 December 2026: direction first, trades after. Nothing in the pipeline uses this module.

The model decides at the close of bar i. The trade opens at the open of bar i + 1, a buy at the ask and a sell at the
bid, and closes on the other side of the quote. The spread is therefore paid in every outcome. ATR is known at bar i.
When both limits are touched inside one bar, the stop counts. A gap through the stop is filled at the open.
"""

from dataclasses import dataclass

import numba
import numpy as np

from gx1.gbdt.evaluate import interval
from gx1.gbdt.labels import can_be_followed


@dataclass(frozen=True)
class Outcome:
    hit: np.ndarray  # 1 when take profit came first, else 0
    r: np.ndarray  # result after spread and `cost`, in units of the stop distance
    last: np.ndarray  # the bar where the trade was over
    known: np.ndarray  # False where ATR or later bars are missing

@numba.njit
def _race(entry, open_, high, low, close, size, take, stop, bars, usable, cost):
    n = len(entry)
    hit, r, last = np.zeros(n, np.int8), np.full(n, np.nan), np.arange(n)
    for i in np.flatnonzero(usable):
        paid = entry[i + 1]
        top, floor = paid + take * size[i], paid - stop * size[i]
        done, at = close[i + bars], i + bars
        for k in range(i + 1, i + bars + 1):
            if low[k] <= floor:
                done, at = min(open_[k], floor), k
                break
            if high[k] >= top:
                done, at, hit[i] = top, k, 1
                break
        r[i], last[i] = (done - paid - cost) / (stop * size[i]), at
    return hit, r, last


def triple_barrier(bars, atr, take, stop, length, side, cost=0.0):
    """`side` is +1 for a buy and -1 for a sell. `take` and `stop` are in ATR. `cost` is dollars per ounce besides the spread."""
    usable = can_be_followed(bars, atr, length)
    q = {k: bars[k].to_numpy(float) for k in bars.columns if k[:4] in ("bid_", "ask_")}
    if side > 0:
        prices = q["ask_open"], q["bid_open"], q["bid_high"], q["bid_low"], q["bid_close"]
    else:  # a sell is a buy in the mirrored price
        prices = -q["bid_open"], -q["ask_open"], -q["ask_low"], -q["ask_high"], -q["ask_close"]
    hit, r, last = _race(*prices, np.asarray(atr, float), take, stop, length, usable, cost)
    return Outcome(hit, r, last, usable)

def one_at_a_time(rows, side, last):
    """Take a signal only when no trade is open. `last` is the closing bar of each signal."""
    keep, free = np.zeros(len(rows), bool), -1
    for i in np.flatnonzero(side):
        if rows[i] >= free:
            keep[i], free = True, last[i]
    return keep


def page(r, hit, week, chance=None):
    """Precision, expectancy, profit factor and deepest fall for trades in time order."""
    if len(r) == 0:
        return dict(trades=0)
    curve = np.r_[0.0, np.cumsum(r)]
    lost = -r[r < 0].sum()
    out = dict(trades=len(r), take_profit_first=round(float(hit.mean()), 4), in_profit=round(float((r > 0).mean()), 4),
               expectancy_r=round(float(r.mean()), 4), expectancy_95=interval(r, week), total_r=round(float(r.sum()), 1),
               profit_factor=round(float(r[r > 0].sum() / lost), 3) if lost > 0 else None,
               max_drawdown_r=round(float((np.maximum.accumulate(curve) - curve).max()), 1))
    if chance is not None:
        out["promised"] = round(float(chance.mean()), 4)
    return out
