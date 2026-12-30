"""The move from the next bar's open to a later close, in H1 ATR known when the call is made, and what the spread costs.

At the close of bar t the first price anyone can trade is the open of bar t+1. ATR is that of the last H1 bar already closed.
"""

from dataclasses import dataclass

import numpy as np

from gx1.gbdt import labels

MOST = 3.0  # a model learns moves cut at this many H1 ATR, so a few news days do not decide. They are judged uncut


@dataclass(frozen=True)
class Outcome:
    move: np.ndarray  # close[t+H] - open[t+1] in dollars, mid prices. NaN where not known
    size: np.ndarray  # the same in H1 ATR known at t
    cost: np.ndarray  # half the spread at that open and half at that close, in dollars
    known: np.ndarray


def outcome(bars, atr, length):
    """The two prices and nothing between them."""
    known, n = labels.can_be_followed(bars, atr, length), len(bars)
    row = np.flatnonzero(known)
    start, stop = bars.open.to_numpy(float), bars.close.to_numpy(float)
    wide_open, wide_close = ((bars[f"ask_{k}"] - bars[f"bid_{k}"]).to_numpy(float) for k in ("open", "close"))
    move, cost = np.full(n, np.nan), np.full(n, np.nan)
    move[row] = stop[row + length] - start[row + 1]
    cost[row] = (wide_open[row + 1] + wide_close[row + length]) / 2
    return Outcome(move, move / np.where(known, atr, np.nan), cost, known)


def target(size):
    """What a model learns: the move itself, with its sign, not only up or down."""
    return np.clip(size, -MOST, MOST)
