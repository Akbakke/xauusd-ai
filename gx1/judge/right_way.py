"""Do the calls point the way gold goes at least 100 pips? Direction only. A pass here approves nothing for trading.

For every call, in points:

    points = 50 * way * (side - usual)

`side` is +1, -1 or 0 from gx1.labels.hundred_pips and `usual` is its mean over all tested bars of the twelve months from the call on, cut
where the data ends. That equals the share of right calls, neither counted as half, minus what a call the same way at another moment of those
months would have got by luck. Months when gold rose give nothing for buying.

Why not the calendar year: it also holds the bars before the call. On invented tapes where the past tells nothing, that gave a rule against the
last 20 to 120 days 1.0 to 1.6 points for nothing, and took as much from one that follows them. With the months ahead 0.2 to 0.4 is left.

POINTS_THE_WAY, for January 2022 to June 2026: all of these
1. the mean is above zero with an interval above zero, blocks of four whole weeks drawn 4,000 times
2. buys alone and sells alone are each above zero, and each side is at least a tenth of the calls
3. the period is there in full (no hole over 7 days, 99.9 percent of the bars tested), with calls in every year that weigh at least 30 weeks

HELD_BEFORE_2022 says the same of 2016-2021. It is told beside the verdict and decides nothing, since the market may have changed in 2022. That
is the plan's own choice, and milder than rule 5 of GX1_RULES.md, which asks for both periods. The years are used ones: a pass is not proof.
"""

import numpy as np
import pandas as pd

from gx1.data import need
from gx1.gbdt import evaluate
from gx1.judge import net_move
from gx1.labels.hundred_pips import NEAR, PIP

NOW, BEFORE = "2022-2026H1", "2016-2021"
SPANS = {NOW: (2022, 2026), BEFORE: (2016, 2021)}
PERCENT, LEAST_SIDE, BLOCK = 95.0, 0.10, 4
AHEAD = 365  # days that say what luck gives
LEAST_NEAR = 0.01  # share of the bars that must be promised, or a promise kept says nothing


def points(call, side, usual):
    return 50.0 * call * (side - usual)


def coming(value, day):
    """Mean of `value` over the bars from each bar on, `AHEAD` days or to the end. `day` must rise."""
    total, stop = np.r_[0.0, np.cumsum(value, dtype=float)], np.searchsorted(day, day + AHEAD, "right")
    return (total[stop] - total[:-1]) / (stop - np.arange(len(day)))


def _whole(handed, ans, at, a, b):
    """Is the period there in full? The longest hole in what was handed in, and the share of the bars with an answer that was."""
    tested, could = handed[(at.year[handed] >= a) & (at.year[handed] <= b)], ans.known & (at.year >= a) & (at.year <= b)
    return dict(longest_hole_days=round(net_move.hole(at.day[tested], a, b), 4), tested_share=round(float(ans.known[tested].sum() / could.sum()), 6))


def _full(page):
    return page["longest_hole_days"] <= net_move.MOST_HOLE and page["tested_share"] >= net_move.LEAST_TESTED


def _against(call, ans, row):
    """How far against the call the price went before it was right, for the right calls."""
    got = np.where(call > 0, ans.against_up[row], ans.against_down[row])
    ok = ans.side[row] == call
    if not ok.any():
        return None
    share = got[ok] / ans.reach[row][ok]
    return dict(median_pips=round(float(np.median(got[ok]) / PIP), 1), median_share_of_reach=round(float(np.median(share)), 3), three_of_four_under=round(float(np.quantile(share, 0.75)), 3), nine_of_ten_under=round(float(np.quantile(share, 0.90)), 3))


def judge(row, call, ans, at, percent=PERCENT):
    """`row` is every tested bar and `call` +1, -1 or 0 for each. `ans` is a hundred_pips.Answer and `at` a net_move.When of all bars."""
    row, call = np.asarray(row), np.asarray(call)
    need(len(np.unique(row)) == len(row), "BAR_TOLD_TWICE")
    need(np.isin(call, (-1, 0, 1)).all(), "CALL_IS_NOT_A_SIDE")
    order, pages = np.argsort(row), {}
    handed, call = row[order], call[order]
    ok = ans.known[handed]
    row, call = handed[ok], call[ok]
    side, y, block = ans.side[row].astype(float), at.year[row], at.week[row] // BLOCK
    usual, tight_up, tight_down = (coming(v, at.day[row]) for v in (side, ans.tight_up[row], ans.tight_down[row]))
    for name, (a, b) in SPANS.items():
        inside = (y >= a) & (y <= b)
        on = inside & (call != 0)
        if not on.any():
            continue
        c, s, u, r, w = call[on], side[on], usual[on], row[on], block[on]
        got = points(c, s, u)
        buy = c > 0
        tight, by_luck = np.where(buy, ans.tight_up[r], ans.tight_down[r]), np.where(buy, tight_up[on], tight_down[on])
        mean = lambda v: round(float(np.mean(v)), 3) if len(v) else None  # noqa: E731
        pages[name] = dict(
            calls=int(on.sum()), called=round(float(on.sum() / inside.sum()), 4), points=mean(got), points_ci=evaluate.interval(got, w, draws=4000, percent=percent),
            buys=round(float(buy.mean()), 3), points_buys=mean(got[buy]), points_sells=mean(got[~buy]),
            right=mean(100 * (c * s > 0)), wrong=mean(100 * (c * s < 0)), neither=mean(100 * (s == 0)), luck=mean(50 + 50 * c * u), always_buying_the_same_bars=mean(50 + 50 * s),
            more_than_always_buying=mean(50 * (c - 1) * s), more_than_always_buying_ci=evaluate.interval(50 * (c - 1) * s, w, draws=4000, percent=percent),
            hours_to_the_move=[round(float(v) / 12, 1) for v in np.quantile(ans.took[r][c * s > 0], (0.25, 0.5, 0.75))] if (c * s > 0).any() else None,
            reach_pips=round(float(np.median(ans.reach[r]) / PIP), 1), went_against=_against(c, ans, r),
            half_against=dict(right=mean(100 * tight), luck=mean(100 * by_luck)),
            years={int(v): dict(calls=int((y[on] == v).sum()), called=round(float((y[on] == v).sum() / (y == v).sum()), 3), buys=round(float(buy[y[on] == v].mean()), 2), points=mean(got[y[on] == v]), right=mean(100 * (c * s > 0)[y[on] == v])) for v in np.unique(y[on])},
            weeks_by_weight=round(net_move.weight(at.week[r]), 2), **_whole(handed, ans, at, a, b))
    return pages


def holds(page, span):
    """One period: surely above zero, both ways carry, and the period is there in full."""
    whole = _full(page) and len(page["years"]) == span[1] - span[0] + 1 and page["weeks_by_weight"] >= net_move.LEAST_WEEKS
    both = LEAST_SIDE <= page["buys"] <= 1 - LEAST_SIDE and page["points_buys"] > 0 and page["points_sells"] > 0
    return bool(whole and both and page["points"] > 0 and page["points_ci"][0] > 0)


def verdict(pages):
    return dict(POINTS_THE_WAY=NOW in pages and holds(pages[NOW], SPANS[NOW]), HELD_BEFORE_2022=BEFORE in pages and holds(pages[BEFORE], SPANS[BEFORE]))


def gap(one, two, row, ans, at, percent=PERCENT):
    """Points of the calls `one` minus those of `two` on the same bars, the same blocks drawn for both."""
    order = np.argsort(row)
    row, one, two = (np.asarray(v)[order] for v in (row, one, two))
    ok = ans.known[row]
    row, y, out = row[ok], at.year[row][ok], {}
    side = ans.side[row].astype(float)
    usual = coming(side, at.day[row])
    for name, (a, b) in SPANS.items():
        inside = (y >= a) & (y <= b)
        sets = []
        for call in (one[ok], two[ok]):
            at_ = np.flatnonzero(inside & (call != 0))
            sets.append((points(call[at_], side[at_], usual[at_]), at_))
        if min(len(s[1]) for s in sets):
            block = at.week[row] // BLOCK
            block = np.where(inside, block, block[inside][0])
            out[name] = evaluate.gap(*sets, block, percent, scale=1, digits=2)
    return out


def line(p):
    return (f"{p['points']:+.2f} points {list(p['points_ci'])}, right {p['right']:.1f} % (luck {p['luck']:.1f}, always buying {p['always_buying_the_same_bars']:.1f}), {p['calls']} calls, buys {100 * p['buys']:.0f} % "
            f"({p['points_buys']} / sells {p['points_sells']}), median {p['reach_pips']:.0f} pips in {p['hours_to_the_move']} h, against {p['went_against']}, half against {p['half_against']}")


def when(chance, plain, row, ans, at, percent=PERCENT):
    """Is it seen coming that the limit is reached, either way, within eight hours?

    KNOWS_WHEN, in both periods, each there in full: better than a table of the clock and the distance with an interval above zero, and at least
    one bar in a hundred is promised with 50 percent or more, of which at least half came."""
    row = handed = np.asarray(row)
    ok = ans.known[row]
    row, chance, plain = row[ok], np.asarray(chance, float)[ok], np.asarray(plain, float)[ok]
    came, y, block, pages = (ans.took[row] <= NEAR).astype(float), at.year[row], at.week[row] // BLOCK, {}
    for name, (a, b) in SPANS.items():
        on = (y >= a) & (y <= b)
        if not on.any():
            continue
        better, near = ((plain - came) ** 2 - (chance - came) ** 2)[on], on & (chance >= 0.5)
        pages[name] = dict(**_whole(np.sort(handed), ans, at, a, b), came=round(float(came[on].mean()), 4), better=round(float(better.mean()), 5), better_ci=tuple(round(v, 5) for v in _fine(better, block[on], percent)), near_share=round(float(near.sum() / on.sum()), 4),
                           near_came=round(float(came[near].mean()), 4) if near.any() else None, auc=round(evaluate.auc(chance[on], came[on] > 0), 4), auc_plain=round(evaluate.auc(plain[on], came[on] > 0), 4),
                           by_promise={f"{lo:.1f}-{lo + 0.2:.1f}": (int(k.sum()), round(float(chance[k].mean()), 3), round(float(came[k].mean()), 3)) for lo in (0.0, 0.2, 0.4, 0.6, 0.8) if (k := on & (chance >= lo) & (chance < lo + 0.2 + 1e-9 * (lo == 0.8))).any()})
    seen = all(k in pages and _full(pages[k]) and pages[k]["better_ci"][0] > 0 and pages[k]["near_share"] >= LEAST_NEAR and pages[k]["near_came"] >= 0.5 for k in SPANS)
    return dict(pages=pages, KNOWS_WHEN=bool(seen))


def _fine(value, block, percent):
    """evaluate.interval rounds to four digits, too few for a Brier score."""
    low, high = evaluate.interval(np.asarray(value) * 1000, block, draws=4000, percent=percent)
    return low / 1000, high / 1000


def calendar(time):
    return net_move.when(pd.DatetimeIndex(time))
