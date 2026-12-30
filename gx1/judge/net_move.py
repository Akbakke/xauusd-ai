"""Does a model earn more than gold's own rise and the spread? Nothing else passes or fails it.

For every call, in H1 ATR known when it was made:

    left = way * (move - drift) - spread

`move` runs from the next bar's open to the later close. `drift` is the mean move of every tested bar of that year, so a model
gets nothing for gold having risen. `spread` is half the quoted spread at that open and half at that close.

EARNS_AFTER_SPREAD: the mean of `left` is above zero with a 95 percent interval above zero, whole weeks drawn, both for all of
2016-June 2026 and for 2022-June 2026 alone. Both periods must be there in full: no hole of more than a week, ends included, and at
least 99.9 percent of all bars with a known outcome tested, so a run that wants to skip a bar hands it in with call 0. An interval from a handful of weeks says nothing, so calls are needed in every
year, if only one, and they must weigh at least 30 weeks in 2016-2021 as well as in 2022-June 2026. Weight is (sum of calls)^2 / sum of (calls in each
week)^2: 40 weeks with as many calls each weigh 40, but four full weeks and 36 with one call each weigh four.
The share of right calls is shown beside it and decides nothing.

Good to know when a pass is near the limit
- `with_drift_atr` is the plain result with gold's rise left in. A model that mostly sells in a rising year can have `left` above
  zero and still have lost money, since its share of the rise is given back to it.
- The drift of a year also holds the bars before the call. That gives a rule that sells after rises about 0.02 ATR for nothing on
  four hours, and takes as much from one that buys after rises. `left_one_drift_atr` uses one drift for the whole period instead.
- Financing overnight and slippage are not in `spread`. These years have judged many models: a pass here is not proof.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from gx1.data import need
from gx1.gbdt import evaluate

DEMANDS = {"2016-2026H1": (2016, 2026), "2022-2026H1": (2022, 2026)}
SHOWN = {"2016-2021": (2016, 2021)}  # beside the two. It must be tested as fully, but may be above or below zero
LAST = pd.Timestamp("2026-07-01")  # where 2026 ends
PERCENT, MOST_HOLE, LEAST_TESTED, LEAST_WEEKS = 95.0, 7.0, 0.999, 30


class When(NamedTuple):
    day: np.ndarray  # since 1970, with the time of day
    year: np.ndarray
    week: np.ndarray  # from Saturday to Friday, so no trading week is cut in two


def when(time):
    t = pd.DatetimeIndex(time)
    day = t.as_unit("ns").asi8 / 864e11
    return When(day, t.year.to_numpy(), np.floor((day - 2) / 7).astype(int))


def drift(size, year):
    """Mean move of all these bars in the year of each bar."""
    out = np.zeros(len(size))
    for y in np.unique(year):
        at = year == y
        out[at] = size[at].mean()
    return out


def left(call, size, usual, spread):
    return call * (size - usual) - spread


def hole(day, first, last):
    """Longest stretch in days without a tested bar, from the first moment of one year to the last of the other."""
    start, stop = pd.Timestamp(first, 1, 1), min(pd.Timestamp(last + 1, 1, 1), LAST)
    return float(np.diff(np.r_[start.value / 864e11, np.sort(day), stop.value / 864e11]).max())


def weight(week):
    """How many weeks with equally many calls these calls are worth."""
    n = np.unique(week, return_counts=True)[1].astype(float)
    return float(n.sum() ** 2 / (n**2).sum())


def judge(row, call, out, atr, at, percent=PERCENT):
    """`row` is every tested bar and `call` +1, -1 or 0 for each. `out` is a gx1.labels.net_move.Outcome and `at` a When of all bars."""
    row, call = np.asarray(row), np.asarray(call)
    need(len(np.unique(row)) == len(row), "BAR_TOLD_TWICE")
    need(np.isin(call, (-1, 0, 1)).all(), "CALL_IS_NOT_A_SIDE")
    ok = out.known[row]
    row, call = row[ok], call[ok]
    size, y, week = out.size[row], at.year[row], at.week[row]
    usual, spread, pages = drift(size, y), out.cost[row] / atr[row], {}
    for name, (a, b) in {**DEMANDS, **SHOWN}.items():
        inside = (y >= a) & (y <= b)
        on = inside & (call != 0)
        if not on.any():
            continue
        c, moved, got = call[on], size[on] != 0, left(call[on], size[on], usual[on], spread[on])
        called = np.unique(y[on])
        yearly = [got[y[on] == v].mean() for v in called]
        ups, downs = ({v: way(size[y == v]).mean() for v in called} for way in (lambda s: s > 0, lambda s: s < 0))
        by_luck = np.where(c > 0, np.vectorize(ups.get)(y[on]), np.vectorize(downs.get)(y[on]))
        mean = lambda v: round(float(v.mean()), 4)  # noqa: E731
        could = out.known & (at.year >= a) & (at.year <= b)
        pages[name] = dict(longest_hole_days=round(hole(at.day[row[inside]], a, b), 4), tested_share=round(float(inside.sum() / could.sum()), 6), years_with_calls=len(called), weeks_with_calls=len(np.unique(week[on])),
                           weeks_by_weight=round(weight(week[on]), 4), calls=int(on.sum()), called=round(float(on.sum() / inside.sum()), 4),
                           ups=round(float((c > 0).mean()), 3), left_atr=mean(got), left_ci=evaluate.interval(got, week[on], draws=4000, percent=percent), years_above_zero=f"{sum(v > 0 for v in yearly)} of {len(yearly)}",
                           move_without_drift_atr=mean(c * (size[on] - usual[on])), spread_atr=mean(spread[on]), with_drift_atr=mean(c * size[on] - spread[on]),
                           for_information=dict(right=mean(c * size[on] > 0), right_by_luck=mean(by_luck), unchanged=mean(~moved), left_one_drift_atr=mean(left(c, size[on], size[inside].mean(), spread[on])),
                                                usd=mean(c * out.move[row[on]]), spread_usd=mean(out.cost[row[on]])))
    return pages


def enough(page, span):
    """Is the period there in full, and are there calls enough for an interval to mean anything?"""
    return page["longest_hole_days"] <= MOST_HOLE and page["tested_share"] >= LEAST_TESTED and page["years_with_calls"] == span[1] - span[0] + 1 and page["weeks_by_weight"] >= LEAST_WEEKS


def verdict(pages):
    whole = all(name in pages and enough(pages[name], span) for name, span in {**DEMANDS, **SHOWN}.items())
    return dict(EARNS_AFTER_SPREAD=bool(whole and all(pages[k]["left_atr"] > 0 and pages[k]["left_ci"][0] > 0 for k in DEMANDS)))


def line(page):
    """One period in one line, the deciding numbers first."""
    p = page["for_information"]
    return (f"left {page['left_atr']:+.3f} {list(page['left_ci'])} = move {page['move_without_drift_atr']:+.3f} - spread {page['spread_atr']:.3f} H1 ATR, "
            f"{page['years_above_zero']} years, {page['calls']} calls worth {page['weeks_by_weight']:.0f} weeks (gold's rise left in {page['with_drift_atr']:+.3f}, right {100 * p['right']:.1f} %, luck {100 * p['right_by_luck']:.1f} %)")
