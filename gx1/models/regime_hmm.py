"""Is the market calm, usual or wild just now? A hidden Markov model over how large each hour was, learned from the past and read forward only.

HOUR     one number for each H1 bar: log(range / price) against the same New York hour lately (`gx1.features.unrest_v1.hours`). An hour without a number says nothing: the
         chain takes its step and nothing is heard. The night and the weekend are no step, since the chain goes from one bar to the next
STATE    each state has a middle and a spread of its own, and a chance of going to each of the others when an hour has passed. They are numbered from the calmest middle to the wildest
LEARN    EM: from the numbers of now, how likely is each state in each hour, and from that new numbers, until little more is won. It begins at quantiles with states that last, and
         nothing is drawn by chance, so the same hours give the same numbers. A spread never falls under a tenth of the spread of all hours, and no way between two states is ever quite shut
LOSS     minus the log likelihood for each hour that was heard, for the numbers each round began with. The last one belongs to the numbers given back
FILTERED the chance of each state when an hour has just ended, from that hour and those before it. Smoothing looks at later hours too. It is used to learn, where all hours are
         history, and never to tell the state
"""

from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd

from gx1.data import need

NAMES = ("calm", "wild", "regime_mean", "regime_hours")
STAY = 0.95  # where learning begins: a state lasts twenty hours
LEAST = 0.1  # of the spread of all hours, the narrowest a state can be
OPEN = 1e-9  # the smallest chance of going from one state to another
ENOUGH = 1e-6  # won in a round, in log likelihood for each hour. Less than this and learning stops
FEWEST = 100  # hours with a number


@dataclass(frozen=True)
class Regimes:
    start: np.ndarray  # chance of each state in the first hour
    move: np.ndarray  # from the state of the row to the state of the column
    middle: np.ndarray
    spread: np.ndarray
    loss: np.ndarray


@numba.njit(cache=True)
def _forward(x, start, move, middle, spread, chance, ahead):
    """Writes the chance of each state before (`ahead`) and after (`chance`) each hour is heard. Gives the log likelihood."""
    states, total, fit = len(start), 0.0, np.empty(len(start))
    for i in range(len(x)):
        for k in range(states):
            ahead[i, k] = start[k] if i == 0 else 0.0
            if i:
                for j in range(states):
                    ahead[i, k] += chance[i - 1, j] * move[j, k]
        if not np.isfinite(x[i]):
            chance[i] = ahead[i]
            continue
        for k in range(states):
            fit[k] = -0.5 * ((x[i] - middle[k]) / spread[k]) ** 2 - np.log(spread[k])
        best, whole = fit.max(), 0.0  # against the best state, so that an hour far from all of them does not become 0 / 0
        for k in range(states):
            chance[i, k] = ahead[i, k] * np.exp(fit[k] - best)
            whole += chance[i, k]
        for k in range(states):
            chance[i, k] /= whole
        total += best + np.log(whole) - 0.5 * np.log(2 * np.pi)
    return total


@numba.njit(cache=True)
def _counted(x, move, chance, ahead):
    """From the last hour back to the first: the chance of each state given all hours. Gives that of the first hour, the steps expected between the states, and for
    each state the hours heard in it, their sum and their sum of squares."""
    states = len(move)
    now, later, steps = chance[-1].copy(), np.empty(states), np.zeros((states, states))
    hours, first, second = np.zeros(states), np.zeros(states), np.zeros(states)
    for i in range(len(x) - 1, -1, -1):
        if i < len(x) - 1:
            later[:] = now / ahead[i + 1]
            for j in range(states):
                now[j] = 0.0
                for k in range(states):
                    step = chance[i, j] * move[j, k] * later[k]
                    steps[j, k] += step
                    now[j] += step
        if np.isfinite(x[i]):
            hours += now
            first += now * x[i]
            second += now * x[i] ** 2
    return now, steps, hours, first, second


def _plain(x):
    """One kind of array, so that the loops are built once."""
    return np.array(x, np.float64)


def learn(x, states=3, rounds=60):
    """The regimes of these hours, oldest first. All of them are looked at, so give it only hours that had closed."""
    x = _plain(x)
    heard = x[np.isfinite(x)]
    need(len(heard) >= FEWEST, f"TOO_FEW_HOURS {len(heard)}")
    least = max(LEAST * heard.std(), 1e-6)
    start, move = np.full(states, 1 / states), np.full((states, states), (1 - STAY) / max(states - 1, 1))
    np.fill_diagonal(move, STAY if states > 1 else 1.0)
    middle, spread = np.quantile(heard, (np.arange(states) + 0.5) / states), np.full(states, max(heard.std(), least))
    chance, ahead, loss = np.empty((len(x), states)), np.empty((len(x), states)), []
    while True:
        loss.append(-_forward(x, start, move, middle, spread, chance, ahead) / len(heard))
        if len(loss) >= rounds or (len(loss) > 1 and loss[-2] - loss[-1] < ENOUGH):
            break
        start, steps, hours, first, second = _counted(x, move, chance, ahead)
        start = _open(start)
        left = steps.sum(1)
        move = np.where(left[:, None] > 1, _open(steps / np.maximum(left, 1)[:, None]), move)  # a state that is hardly ever there keeps its numbers
        mean, there = first / np.maximum(hours, 1), hours > 1
        middle = np.where(there, mean, middle)
        spread = np.where(there, np.sqrt(np.maximum(second / np.maximum(hours, 1) - mean**2, least**2)), spread)
    order = np.argsort(middle, kind="stable")
    return Regimes(start[order], move[np.ix_(order, order)], middle[order], spread[order], np.array(loss))


def _open(chance):
    chance = np.maximum(chance, OPEN)
    return chance / chance.sum(-1, keepdims=True)


def filtered(x, regimes):
    """Chance of each state after each hour. What comes later changes nothing."""
    x = _plain(x)
    chance, ahead = np.empty((len(x), len(regimes.start))), np.empty((len(x), len(regimes.start)))
    _forward(x, regimes.start, regimes.move, regimes.middle, regimes.spread, chance, ahead)
    return chance


def fields(hours, until, times):
    """What the last hour that had closed at each of `times` says of the hour that comes, with numbers learned from the hours that had closed at `until`.

    calm, wild    chance that the next hour is in the calmest or the wildest state
    regime_mean   the number expected of the next hour
    regime_hours  bars since the most likely state became another, 0 when the last one did it. Counted from the first hour there is when it never has
    Empty before the first hour."""
    known, asked = (pd.DatetimeIndex(t).as_unit("ns").asi8 for t in (hours.known, times))
    need((np.diff(known) > 0).all(), "HOURS_OUT_OF_ORDER")
    regimes = learn(hours.x[(hours.known <= until).to_numpy()])
    chance = filtered(hours.x, regimes)
    ahead, likely, row = chance @ regimes.move, chance.argmax(1), np.arange(len(chance))
    since = row - np.maximum.accumulate(np.where(np.r_[False, likely[1:] != likely[:-1]], row, 0))
    at = np.searchsorted(known, asked, "right") - 1
    told = np.column_stack([ahead[:, 0], ahead[:, -1], ahead @ regimes.middle, since])
    return pd.DataFrame(np.where(at[:, None] >= 0, told[at], np.nan), index=getattr(times, "index", None), columns=list(NAMES), dtype="float32")
