"""Which way does the market go first?

From the close of bar i, limits lie the same distance above and below, scaled by the H1 ATR known at that moment. The side
reached first within the time limit is the answer. When neither is reached, or both inside one bar, there is no answer to
learn from, but `later` still says where the price stood when the time was out, so every call can be judged.

Nobody knows beforehand which moments will be decided. A model can be right in 62 percent of the decided ones and in half of
all. With END and MOVE every moment has an answer: the sign of the move from the close to where time ran out.
"""

from dataclasses import dataclass

import numba
import numpy as np

BAR_NS = 5 * 60 * 10**9
SPARE_NS = 75 * 60 * 10**9  # the daily break may lie inside the time limit, a weekend may not


@dataclass(frozen=True)
class Direction:
    side: np.ndarray  # +1 up first, -1 down first, 0 undecided
    later: np.ndarray  # the side, or for undecided rows the sign of the move when time was out
    last: np.ndarray  # the bar where the answer was known
    known: np.ndarray  # False where ATR or later bars are missing
    move: np.ndarray = None  # from the close to where time ran out, in H1 ATR. NaN where not known


def can_be_followed(bars, atr, length):
    n = len(bars)
    clock = bars.time.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    usable = np.isfinite(atr) & (atr > 0) & (np.arange(n) < n - length)
    usable[: n - length] &= clock[length:] - clock[: n - length] <= length * BAR_NS + SPARE_NS
    return usable


@numba.njit
def _first(close, high, low, reach, length, usable):
    n = len(close)
    side, last = np.zeros(n, np.int8), np.arange(n)
    for i in np.flatnonzero(usable):
        last[i] = i + length
        for k in range(i + 1, i + length + 1):
            up, down = high[k] >= close[i] + reach[i], low[k] <= close[i] - reach[i]
            if up or down:
                last[i] = k
                side[i] = 0 if up and down else (1 if up else -1)
                break
    return side, last


def direction(bars, atr, horizon, answer="FIRST"):
    close, high, low = (bars[k].to_numpy(float) for k in ("close", "high", "low"))
    known = can_be_followed(bars, atr, horizon.bars)
    side, last = _first(close, high, low, horizon.reach * np.asarray(atr, float), horizon.bars, known)
    move = np.zeros(len(close))
    move[: -horizon.bars] = close[horizon.bars :] - close[: -horizon.bars]
    later = np.where(side != 0, side, np.where(known, np.sign(move), 0)).astype(np.int8)
    size = np.where(known, move / np.where(known, atr, 1), np.nan)
    if answer != "FIRST":
        side, last = np.where(known, np.sign(move), 0).astype(np.int8), np.where(known, np.arange(len(close)) + horizon.bars, np.arange(len(close)))
    return Direction(side, side if answer != "FIRST" else later, last, known, size)


def uniqueness(answer):
    """Weight per row: the average share of the market move that no other open answer also describes."""
    n, rows = len(answer.last), np.flatnonzero(answer.known)
    change = np.zeros(n + 2)
    np.add.at(change, rows + 1, 1)
    np.add.at(change, answer.last[rows] + 1, -1)
    open_ = np.cumsum(change)[: n + 1]
    share = np.r_[0.0, np.cumsum(1 / np.maximum(open_, 1))]
    weight = np.zeros(n)
    weight[rows] = (share[answer.last[rows] + 1] - share[rows + 1]) / (answer.last[rows] - rows)
    return weight


def fade(age_months, half_life_months):
    """Weight of a row that is `age_months` old when half of it is gone after `half_life_months`."""
    return 0.5 ** (np.asarray(age_months, float) / half_life_months)


def weights(answer, cfg):
    w = uniqueness(answer) if cfg.overlap_weights else answer.known.astype(float)
    return w * np.minimum(np.abs(np.nan_to_num(answer.move)), 3) if cfg.answer == "MOVE" else w
