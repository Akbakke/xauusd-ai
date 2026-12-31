"""Which way does gold go at least 100 pips first, and how far against the call does it go before that?

From the open of bar t+1, the first price anyone can trade, one limit lies the same distance above and below:

    reach = the larger of 10 dollars (100 pips) and 2 H1 ATR known when bar t closed

So a move is never under 100 pips, and it stays a real move when gold is wild: in the first half of 2026 gold went 10 dollars in half an
hour. `side` is the limit reached first within 1,380 M5 bars, five trading days, over breaks and weekends. It is 0 when neither was, or
when one bar touched both and did not open beyond one of them. The last 1,381 bars have no answer at all, also those that were decided
early: keeping only the decided ones would keep the fast moves and lose the slow ones.

`pull` is what the models learn: how far the price has gone after four and after twelve hours, in H1 ATR with its sign, stopped at plus
or minus 2 where it first got there. The mean of the two. It asks the same as `side`, with less noise in the answer.

`against_up` is how far below the start the price went before the upper limit was reached, in dollars, the low of the last bar with it.
`against_down` is the same for a call down. `tight_up` says if the upper limit came before the price had gone half as far down.
"""

from dataclasses import dataclass

import numba
import numpy as np

PIP = 0.1  # dollars
LEAST, ATRS = 100 * PIP, 2.0
MOST = 1380  # M5 bars, five trading days
SHORT, LONG = 48, 144  # where the pull is read, four and twelve hours
NEAR = 96  # "soon" is eight hours of open market


@dataclass(frozen=True)
class Answer:
    side: np.ndarray  # +1 up first, -1 down first, 0 neither
    took: np.ndarray  # bars until then, MOST where neither
    reach: np.ndarray  # dollars
    pull: np.ndarray  # what is learned. NaN where not known
    against_up: np.ndarray  # dollars. NaN where the upper limit was not reached first
    against_down: np.ndarray
    tight_up: np.ndarray  # the upper limit before half the distance down
    tight_down: np.ndarray
    known: np.ndarray


@numba.njit
def _walk(o, h, l, c, reach, unit, known):
    n = len(o)
    side, took, pull = np.zeros(n, np.int8), np.full(n, MOST, np.int32), np.full(n, np.nan)
    against = np.full((2, n), np.nan)
    tight = np.zeros((2, n), np.bool_)
    for t in np.flatnonzero(known):
        a, r, half, near = o[t + 1], reach[t], reach[t] / 2, ATRS * unit[t]
        low, high, stopped, early = 0.0, 0.0, 0.0, 0.0
        up_open, down_open, going = True, True, True
        for k in range(t + 1, t + 1 + MOST):
            low, high = max(low, a - l[k]), max(high, h[k] - a)
            # the pull, stopped at 2 ATR
            if stopped == 0 and k <= t + LONG:
                u, d = h[k] >= a + near, l[k] <= a - near
                if u and d:
                    stopped = 1.0 if o[k] >= a + near else (-1.0 if o[k] <= a - near else 9.0)
                elif u or d:
                    stopped = 1.0 if u else -1.0
            if k == t + SHORT or k == t + LONG:
                if stopped == 9:
                    now = 0.0
                elif stopped != 0:
                    now = stopped * ATRS
                else:
                    now = min(max((c[k] - a) / unit[t], -ATRS), ATRS)
                if k == t + SHORT:
                    early = now
                else:
                    pull[t] = (early + now) / 2
            # half the distance against. A bar with both does not count as reached
            if up_open and (l[k] <= a - half or h[k] >= a + r):
                tight[0, t], up_open = h[k] >= a + r and l[k] > a - half, False
            if down_open and (h[k] >= a + half or l[k] <= a - r):
                tight[1, t], down_open = l[k] <= a - r and h[k] < a + half, False
            # the race itself
            if going:
                u, d = h[k] >= a + r, l[k] <= a - r
                if u or d:
                    going, took[t] = False, k - t
                    if u and d:
                        side[t] = 1 if o[k] >= a + r else (-1 if o[k] <= a - r else 0)
                    else:
                        side[t] = 1 if u else -1
                    if side[t] == 1:
                        against[0, t] = low
                    elif side[t] == -1:
                        against[1, t] = high
            if not going and k >= t + LONG and not up_open and not down_open:
                break
    return side, took, pull, against, tight


def answer(bars, atr, least=LEAST, atrs=ATRS):
    """Every bar's answer. `atrs` 0 gives the plain distance in dollars, for comparison only."""
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))  # noqa: E741
    atr, n = np.asarray(atr, float), len(o)
    known = np.isfinite(atr) & (atr > 0) & (np.arange(n) < n - MOST - 1)
    reach = np.where(known, np.maximum(least, atrs * np.where(known, atr, 0)), np.nan)
    side, took, pull, against, tight = _walk(o, h, l, c, reach, atr, known)
    return Answer(side, took, reach, pull, against[0], against[1], tight[0], tight[1], known)
