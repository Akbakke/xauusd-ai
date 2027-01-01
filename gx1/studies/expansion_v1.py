"""Does a trigger that goes off the way the trend points tell which way gold goes? Direction only: no trades, no stops, no targets, no costs.

    python -m gx1.studies.expansion_v1 --rehearse              counts, ceiling and power from scrambled weeks. No direction is told
    python -m gx1.studies.expansion_v1 --coins 15              the whole study on gold where a coin has chosen the side of every bar
    python -m gx1.studies.expansion_v1 --out NEW_FOLDER        the one run

SIGNAL   a trigger goes off, in the window, and the filter points the same way. Otherwise WAIT. The same rule is silent the same way for two hours after
RIGHT    the price 60 or 120 minutes later is on the side the signal said. ALL signals count, not only those that became large
POINTS   percent right minus what the same number of ups and downs gets by luck in that window and epoch
LARGE    the move over the window is over 1.5 or 2.0 H1 ATR, as known at the signal. The right way or the wrong way. Held against all bars at the same half hours
LIFT     points minus the points of the filter alone at the same half hours of the day. Without a filter: minus the last 15 minutes going on

An uncertainty always takes a week as one observation. A cell is a trigger, a filter, a window and 60 or 120 minutes. Its SCORE is the lower of two numbers,
points / uncertainty in 2022-2024 and in 2025-June 2026. The CEILING is what the best of all cells gets in 95 of 100 runs when gold is turned upside down in
random weeks. STABLE: at least 40 signals in 20 weeks in both epochs, a score over the ceiling, and more right than luck in 2011-2021 as well.

MAIN     four questions set before the run, with no ceiling since they were not picked: any trigger with the trend, and any trigger with one of the three filters of
         step 1, in the three windows together, on 60 and 120 minutes. YES when right more than luck in all three epochs and the 98.75 percent interval of
         2022-June 2026 is over 0. ADDS when the same interval of the lift is over 0 as well. Only then is it the trigger that works
SORTER   small trees that see every field at the trigger and learn on the years before which breaks go on. SORTS when the surest fifth does better than all breaks
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd
from scipy.stats import norm

from gx1.data import checked, need
from gx1.gbdt import data
from gx1.studies import big_moves_book_state_v1 as book
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import big_moves_v1 as moves
from gx1.studies import expansion_state_v1 as expansion
from gx1.studies import us10y_lead_v1 as lead

EPOCHS, RECENT = ("2011-2021", "2022-2024", "2025-2026H1"), (1, 2)
TOGETHER = "2022-2026H1"
WINDOWS, LARGE, WAIT = (60, 120), (1.5, 2.0), 24  # minutes, H1 ATR, bars
LEAST, LEAST_WEEKS, PERCENT = 40, 20, 95.0
DRAWS, FLIPS, BEST = 4000, 4000, 20
MAIN = tuple(("ANY", f, "ALL_THREE", w) for f in ("TREND", "ANY_FILTER") for w in WINDOWS)
MAIN_PERCENT, SORTER_PERCENT = 98.75, 97.5
NONE = "NONE"
FILTERS = (NONE, "TREND", "NOTE", "QUIET_NIGHT", "LEVELS_RSI", "NOTE_GOLD_4H", "ANY_FILTER")
PLACES, AFTER = ("NEW_YORK", "LONDON", "RELEASE", "ALL_THREE"), ("RELEASE", "RELEASE_HOUR")
SUMS = ("n", "hit", "call", *(f"{k}_{x:g}" for x in LARGE for k in ("good", "bad")), "got")  # per week


class Arm(NamedTuple):
    trigger: str
    filter: str
    place: str
    row: np.ndarray
    side: np.ndarray


class Market(NamedTuple):
    t: moves.Tape
    size: dict  # minutes -> move with its sign, H1 ATR
    known: np.ndarray
    s: state.State
    fired: dict
    filters: dict
    windows: dict
    book_from: int = 0  # first week with the order book


@numba.njit
def apart(side, wait):
    """Rows of the signals. After one, the same side is silent for `wait` bars. The other side is not."""
    keep, last = [], np.full(2, -(10**9))
    for i in range(len(side)):
        if side[i] != 0:
            k = 0 if side[i] > 0 else 1
            if i - last[k] >= wait:
                keep.append(i)
                last[k] = i
    return np.array(keep, np.int64)


def prepare(seed=None, bars=None, outside=None, with_book=True):
    """`seed` gives a market where a coin chose the way of every bar. `outside` is (notes, plans, releases) of an invented one."""
    bars = data.load(lead.SEALED_FROM, "2010-01-01")[["time", "open", "high", "low", "close", "volume"]] if bars is None else bars
    need(bars.time.iloc[-1] < lead.SEALED_FROM, "SEALED_PRICES")
    minutes, ladder = book.load() if with_book else (None, None)
    if seed is not None:
        if with_book:
            minutes, ladder = book.coin_book(lead.tape(bars, moves.START), minutes, ladder, seed)
        bars = moves.coin_bars(bars, seed)
    t = moves.tape(bars)
    t = t._replace(epoch=np.maximum(t.epoch - 1, 0), names=EPOCHS)
    m = {w: moves.moves(t, w) for w in WINDOWS}
    futures, first = None, 0
    if with_book:
        price, move = book.futures(t, minutes)
        futures = price.close.to_numpy(float), expansion.futures_days(t, ladder, move)
        first = int(t.week[np.isfinite(futures[0]) & (t.week >= 0)].min())
    s, fired, filters, windows, _ = expansion.read(t, m[60].known, *(outside or (None, None, None)), futures)
    return Market(t, {w: m[w].size for w in WINDOWS}, m[60].known & m[120].known, s, fired, filters, windows, first)


def places(trigger):
    """Where a trigger is asked, and with which filters."""
    if trigger.startswith("EVENT"):
        return [(p, f) for p in AFTER for f in FILTERS]
    return [(p, f) for p in PLACES for f in FILTERS] + ([] if trigger.startswith("ASIA") else [("ASIA", "QUIET_NOW")])


def arms(k):
    """Every rule, with its signals."""
    out = []
    for name, side in k.fired.items():
        for place, f in places(name):
            on = k.known & k.windows[place] & (side != 0)
            if f != NONE:
                on &= k.filters[f] == side
            row = apart(np.where(on, side, 0).astype(np.int8), WAIT)
            out.append(Arm(name, f, place, row, side[row]))
    return out


def alone(k):
    """The filters without a trigger, on every bar of each window and of the whole day. For no filter at all: gold goes on the way of the last 15 minutes."""
    ways = {NONE: k.s.sides["GOLD_15M"]} | k.filters
    asked = {(p, f) for name in k.fired for p, f in places(name)} | {("WHOLE_DAY", f) for f in ways}
    out = {}
    for place, f in sorted(asked):
        row = np.flatnonzero(k.known & (ways[f] != 0) & (True if place == "WHOLE_DAY" else k.windows[place]))
        out[place, f] = Arm("", f, place, row, ways[f][row])
    return out


def views(k):
    """All of it, and the weeks with the order book. A trigger from the book is held against those weeks only."""
    return {False: k, True: k._replace(known=k.known & (k.t.week >= k.book_from))}


def of_book(a):
    return a.trigger.endswith("FUTURES")


def clocked(k, row, parts):
    """Sums of each part for each half hour of the day and each week."""
    weeks = len(k.t.epoch)
    key = moves.half_hours(k.t)[row] * weeks + k.t.week[row]
    return np.stack([np.bincount(key, np.asarray(v, float), 48 * weeks).reshape(48, weeks) for v in parts])


def sums(k, a, w):
    """What a rule got: each name in SUMS x half hour x week."""
    got = k.size[w][a.row] * a.side
    return clocked(k, a.row, [np.ones(len(got)), np.sign(got), a.side, *(v for x in LARGE for v in (got > x, got < -x)), got])


def usual(k, place, w):
    """The same window with no rule: starts, ups minus downs, and large moves x half hour x week."""
    row = np.flatnonzero(k.known & (True if place == "WHOLE_DAY" else k.windows[place]))
    v = k.size[w][row]
    return clocked(k, row, [np.ones(len(v)), np.sign(v), *(np.abs(v) > y for y in LARGE)])


def same_clock(t, own, other):
    """Weekly sums of `other` where each half hour weighs as much as it does among the signals of the rule in that epoch."""
    out = np.zeros((len(other), len(t.epoch)))
    for e in moves.epochs_of(t):
        there = other[0][:, e].sum(1)
        weight = np.divide(own[0][:, e].sum(1), there, out=np.zeros(48), where=there > 0)
        out[:, e] = np.einsum("h,shw->sw", weight, other[:, :, e])
    return out


def told(own, base, every, beside):
    """Everything that is told of a rule, for each epoch and for the last two together. Sums of the rule, of the filter alone, of the window, and of the window at the same
    half hours. Luck is always that of the epoch."""
    def joined(v):
        return np.concatenate([v, v[list(RECENT)].sum(0, keepdims=True)])
    o, b = dict(zip(SUMS, own)), dict(zip(SUMS, base))
    with np.errstate(invalid="ignore", divide="ignore"):
        up = every[1] / every[0]
        points, alone_ = (50 * joined(v["hit"] - up * v["call"]) / joined(v["n"]) for v in (o, b))
        o, b, beside = {n: joined(v) for n, v in o.items()}, {n: joined(v) for n, v in b.items()}, [joined(v) for v in beside]
        out = dict(right=50 + 50 * o["hit"] / o["n"], points=points, mean_move=o["got"] / o["n"], right_alone=50 + 50 * b["hit"] / b["n"], points_alone=alone_, lift=points - alone_, mean_move_alone=b["got"] / b["n"])
        for i, x in enumerate(LARGE):
            good, bad = o[f"good_{x:g}"], o[f"bad_{x:g}"]
            large, all_ = (good + bad) / o["n"], beside[2 + i] / beside[0]
            out |= {f"large_{x:g}": 100 * large, f"large_{x:g}_usual": 100 * all_, f"large_{x:g}_alone": 100 * (b[f"good_{x:g}"] + b[f"bad_{x:g}"]) / b["n"], f"large_{x:g}_times": large / all_,
                    f"good_{x:g}": 100 * good / o["n"], f"bad_{x:g}": 100 * bad / o["n"], f"right_in_large_{x:g}": 100 * good / (good + bad)}
    return out


INTERVALS = ("right", "points", "lift", "mean_move", "large_1.5_times", "large_2_times")


def lines(k, a, w, base, every, draws=2000, percent=95.0):
    """One line for each epoch and one for the last two together. `base` is the filter alone (`sums`) and `every` the window (`usual`)."""
    own = sums(k, a, w)
    parts = [own.sum(1), same_clock(k.t, own, base), every.sum(1), same_clock(k.t, own, every)]
    at = np.cumsum([len(v) for v in parts])[:-1]
    parts = np.concatenate(parts)
    real = told(*np.split(np.stack([parts[:, e].sum(1) for e in moves.epochs_of(k.t)], 1), at))
    again = told(*np.split(moves.drawn(k.t, parts, draws), at))
    week, got, out = k.t.week[a.row], k.size[w][a.row] * a.side, []
    weeks = np.bincount(k.t.epoch[np.unique(k.t.week[k.known])], minlength=len(EPOCHS))
    for e, name in enumerate((*EPOCHS, TOGETHER)):
        of = RECENT if e == len(EPOCHS) else (e,)
        here = np.isin(k.t.epoch[week], of)
        up = here & (a.side > 0)
        out.append(dict(trigger=a.trigger, filter=a.filter, place=a.place, minutes=w, epoch=name, signals=int(here.sum()), weeks=len(np.unique(week[here])), a_week=here.sum() / max(sum(weeks[i] for i in of), 1), says_up=100 * up.sum() / max(here.sum(), 1),
                        up_right=100 * (np.sign(got[up]) + 1).mean() / 2 if up.any() else np.nan, down_right=100 * (np.sign(got[here & ~up]) + 1).mean() / 2 if (here & ~up).any() else np.nan, **{n: v[e] for n, v in real.items()}, **{f"{n}_{percent:g}": moves.interval(again[n][e], percent) for n in INTERVALS}))
    return out


def enough(k, a):
    """Signals and weeks in the two last epochs."""
    e = k.t.epoch[k.t.week[a.row]]
    return all((e == r).sum() >= LEAST and len(np.unique(k.t.week[a.row[e == r]])) >= LEAST_WEEKS for r in RECENT)


def groups(k, rules):
    """Rules that can be judged, gathered by what shares the same luck: (place, minutes, from the book) -> (numbers, sums, starts, ups)."""
    seen, out = views(k), {}
    for i, a in enumerate(rules):
        if enough(k, a):
            for w in WINDOWS:
                out.setdefault((a.place, w, of_book(a)), []).append((i, sums(k, a, w)[:3].sum(1)))
    return {(p, w, b): (np.array([i for i, _ in v]), moves.Sums(*np.stack([x for _, x in v], 1)), *usual(seen[b], p, w)[:2].sum(1)) for (p, w, b), v in out.items()}


def scores(made, on, coin=None):
    """Points / uncertainty of every cell in each epoch: epoch x cell x draw."""
    return np.stack([np.concatenate([moves.score(x, every, ups, e, None if coin is None else coin[e])[1] for _, x, every, ups in made.values()]) for e in on])


def ceiling(made, on, draws, seed=909, few=250):
    best, worst = [], []
    for a in range(0, draws, few):
        z = scores(made, [on[e] for e in RECENT], moves.coins(len(on[0]), few, seed + a))
        best.append(z.min(0).max(0))
        worst.append((-z).min(0).max(0))
    return tuple(float(np.percentile(np.concatenate(v), PERCENT)) for v in (best, worst))


def carries_on(made, on, draws=1000, seed=707):
    """The 20 best cells of the years before, and their points in the years after. And the same when weeks are upside down."""
    out = {}
    for name, learn, tries in (("2011-2021 -> 2022-2024", [0], 1), ("2011-2021 -> 2025-2026H1", [0], 2), ("2011-2024 -> 2025-2026H1", [0, 1], 2)):
        before = np.any([on[e] for e in learn], axis=0)
        def mean(coin):
            z = np.concatenate([moves.score(x, every, ups, before, None if coin is None else coin[before])[1] for _, x, every, ups in made.values()])
            p = np.concatenate([moves.score(x, every, ups, on[tries], None if coin is None else coin[on[tries]])[0] for _, x, every, ups in made.values()])
            top = np.argsort(-z, 0, kind="stable")[:BEST]
            return np.take_along_axis(p, top, 0).mean(0)
        out[name] = dict(points=round(float(mean(None)[0]), 2), by_luck=moves.interval(np.concatenate([mean(moves.coins(len(on[0]), 250, seed + a)) for a in range(0, draws, 250)])))
    return out


def oriented(k, row, side):
    """Every field at the trigger, with the market turned so that the trigger always points up."""
    now, back = k.s.fields.iloc[row].reset_index(drop=True), state.turned(k.s.fields.iloc[row]).reset_index(drop=True)[list(k.s.fields)]
    b, atr = k.t.bars.iloc[row], k.t.atr[row]
    x = now.where(pd.Series(side > 0), back).astype("float32")
    own = dict(body=(b.close - b.open).to_numpy(float) * side / atr, length=(b.high - b.low).to_numpy(float) / atr)
    own |= {f"fired_{n}": (v[row] == side) for n, v in k.fired.items() if n != "ANY" and not n.endswith("FUTURES")} | {f"agrees_{n}": v[row] * side for n, v in k.filters.items()}
    return pd.concat([x, pd.DataFrame(own).astype("float32")], axis=1)


def better_than_all(t, points, week, sure):
    """Points of the surest breaks minus those of all breaks in the same epoch. An edge that every break shares is no sorting."""
    parts = np.stack([np.bincount(week[on], v[on], len(t.epoch)) for on in (sure, sure | True) for v in (points, np.ones(len(points)))])
    def gap(v):
        with np.errstate(invalid="ignore", divide="ignore"):
            each = (v[0] / v[1] - v[2] / v[3])[list(RECENT)]
        n = v[1][list(RECENT)]
        return each, (n * each).sum(0) / n.sum(0)
    (each, both), (_, again) = gap(np.stack([parts[:, e].sum(1) for e in moves.epochs_of(t)], 1)), gap(moves.drawn(t, parts))
    spread = moves.interval(again, SORTER_PERCENT)
    return dict(over_all=round(float(both), 2), over_all_97_5=spread, over_all_each=[round(float(v), 2) for v in each], SORTS=bool(each.min() > 0 and spread[0] > 0))


def sorter(k, cores=8):
    """Learn on every break of the years before, try on those in the three windows. RIGHT: does it go the way it broke? The surest are ranked inside the epoch that is tried."""
    import lightgbm

    out, fired = {}, k.fired["ANY"]
    row = np.flatnonzero(k.known & (fired != 0))
    side, week = fired[row], k.t.week[row]
    epoch, x, there = k.t.epoch[week], oriented(k, row, side), k.windows["ALL_THREE"][row]
    for w in WINDOWS:
        got, kept = k.size[w][row] * side, []
        for e in RECENT:
            learn, tries = np.flatnonzero((epoch < e) & (got != 0)), np.flatnonzero((epoch == e) & there)
            p = lightgbm.LGBMClassifier(**moves.TREES | dict(n_jobs=cores)).fit(x.iloc[learn], got[learn] > 0).predict_proba(x.iloc[tries])[:, 1]
            up = usual(k, "ALL_THREE", w)[:2].sum(1)[:, k.t.epoch == e].sum(1)
            points = 50 * (np.sign(got[tries]) - side[tries] * up[1] / up[0])
            part = {"ALL": p > -1, "SUREST_HALF": p >= np.quantile(p, 0.5), "SUREST_FIFTH": p >= np.quantile(p, 0.8), "LEAST_SURE_FIFTH": p <= np.quantile(p, 0.2)}
            out[f"{w} {EPOCHS[e]}"] = dict(learned=len(learn), signals=len(tries), auc=round(moves.auc(p, got[tries] > 0), 4),
                                           **{n: dict(signals=int(q.sum()), right=round(float(50 + 50 * np.sign(got[tries][q]).mean()), 2), points=round(float(points[q].mean()), 2), points_95=moves.interval_of_mean(points[q], week[tries][q]), large_2=round(100 * float((np.abs(got[tries][q]) > 2).mean()), 2), mean_move=round(float(got[tries][q].mean()), 4)) for n, q in part.items()})
            kept.append((points, week[tries], part["SUREST_FIFTH"]))
        points, when, sure = (np.concatenate([v[i] for v in kept]) for i in range(3))
        out[f"{w} {TOGETHER}"] = dict(points=round(float(points[sure].mean()), 2), points_97_5=moves.interval_of_mean(points[sure], when[sure], SORTER_PERCENT)) | better_than_all(k.t, points, when, sure)
    return out


def study(k, draws=FLIPS, real=True):
    """Ceiling first. With `real` every cell, the filters alone, the four main questions, and what carries on."""
    rules, on = arms(k), moves.epochs_of(k.t)
    made = groups(k, rules)
    top, floor = ceiling(made, on, draws)
    out = dict(cells=2 * len(rules), judged=sum(len(v[0]) for v in made.values()), ceiling=round(top, 4), ceiling_worse=round(floor, 4))
    if not real:
        return out, rules, made, None
    z = scores(made, on)[:, :, 0]
    table = pd.DataFrame([dict(number=i, place=p, minutes=w) for (p, w, _), v in made.items() for i in v[0]])
    table = table.assign(trigger=[rules[i].trigger for i in table.number], filter=[rules[i].filter for i in table.number], **{f"z {n}": z[e] for e, n in enumerate(EPOCHS)}, score=z[1:].min(0), worse=(-z[1:]).min(0))
    before = np.array([(k.t.epoch[k.t.week[rules[i].row]] == 0).sum() >= LEAST for i in table.number])
    table["KNOWN_BEFORE"] = before  # the order book is not, so those cells cannot be checked on 2011-2021
    table["STABLE"] = (table.score > max(top, 0)) & (~before | (z[0] > 0))
    table["CLEARLY_WORSE"] = (table.worse > max(floor, 0)) & (~before | (z[0] < 0))
    out |= dict(stable=int(table.STABLE.sum()), clearly_worse=int(table.CLEARLY_WORSE.sum()), best_score=round(float(table.score.max()), 4), best_worse=round(float(table.worse.max()), 4), over_luck_in_all_epochs=int(((z > 0) | (~before & (np.arange(3) == 0)[:, None])).all(0).sum()))
    out["carries_on"] = carries_on(made, on)
    out["main"] = {}
    filters_alone = alone(k)
    for trigger, f, place, w in MAIN:
        a = next(r for r in rules if (r.trigger, r.filter, r.place) == (trigger, f, place))
        told_ = lines(k, a, w, sums(k, filters_alone[place, f], w), usual(k, place, w), DRAWS, MAIN_PERCENT)
        yes = min(v["points"] for v in told_) > 0 and told_[-1][f"points_{MAIN_PERCENT:g}"][0] > 0
        out["main"][f"{trigger} WITH {f} {place} {w}"] = dict(epochs=told_, YES=bool(yes), ADDS=bool(yes and told_[-1][f"lift_{MAIN_PERCENT:g}"][0] > 0))
    return out, rules, made, table


def every_cell(k, rules, draws=2000):
    """All the numbers of every rule, and of every filter alone."""
    seen, out, plain = views(k), [], []
    filters_alone = {(b, *key): a for b in {of_book(a) for a in rules} for key, a in alone(seen[b]).items()}
    base = {(key, w): sums(k, a, w) for key, a in filters_alone.items() for w in WINDOWS}
    every = {(b, p, w): usual(seen[b], p, w) for b, p in {key[:2] for key in filters_alone} for w in WINDOWS}
    for a in rules:
        for w in WINDOWS:
            b = of_book(a)
            out += lines(seen[b], a, w, base[(b, a.place, a.filter), w], every[b, a.place, w], draws)
    for (b, place, f), a in filters_alone.items():
        for w in WINDOWS:
            plain += lines(seen[b], a._replace(trigger="NO_TRIGGER_FROM_MAY_2024" if b else "NO_TRIGGER"), w, base[(b, place, f), w], every[b, place, w], draws)
    return pd.DataFrame(out), pd.DataFrame(plain)


def better_than_filter(table, cells):
    """STABLE, and the whole interval of the lift in 2022-June 2026 is over 0."""
    names = ["trigger", "filter", "place", "minutes"]
    last = cells[cells.epoch == TOGETHER].set_index(names)
    here = pd.MultiIndex.from_frame(table[names])
    low = np.array([v[0] if v[0] is not None else np.nan for v in last.lift_95.reindex(here)], float)
    return table.assign(lift=last.lift.reindex(here).to_numpy(), lift_low=low, BETTER_THAN_FILTER=table.STABLE.to_numpy() & (low > 0))


def power(k, made, top):
    """Points over luck, the same in both last epochs, before a cell is stable in 50 and 80 of 100 cases. From scrambled weeks."""
    on, coin, out = moves.epochs_of(k.t), moves.coins(len(k.t.epoch), 40, 5), []
    for (place, w, _), (_, x, every, ups) in made.items():
        unsure = []
        for e in RECENT:
            with np.errstate(invalid="ignore", divide="ignore"):
                p, z = moves.score(x, every, ups, on[e], coin[on[e]])
                unsure.append(np.nanmedian(np.abs(p / z), 1))
        for i in range(len(x.n)):
            tries = np.arange(0.5, 40, 0.1)
            chance = norm.cdf(tries / unsure[0][i] - top) * norm.cdf(tries / unsure[1][i] - top)
            half, most = (float(tries[(chance >= c).argmax()]) if chance[-1] >= c else np.inf for c in (0.5, 0.8))
            out.append(dict(place=place, minutes=w, a_week=float(x.n[i][on[1] | on[2]].sum() / (on[1] | on[2]).sum()), half=half, eight_of_ten=most))
    return pd.DataFrame(out)


def power_of_main(k, rules, draws=1000):
    """The same for the four main questions: how unsure the points of 2022-June 2026 are when weeks are scrambled, and what is found in 50 and 80 of 100."""
    on, coin, out, limit = moves.epochs_of(k.t), moves.coins(len(k.t.epoch), draws, 6), {}, norm.ppf(0.5 + MAIN_PERCENT / 200)
    for trigger, f, place, w in MAIN:
        a = next(r for r in rules if (r.trigger, r.filter, r.place) == (trigger, f, place))
        x = moves.Sums(*sums(k, a, w)[:3].sum(1)[:, None])
        p, n = np.stack([moves.score(x, *usual(k, place, w)[:2].sum(1), on[e], coin[on[e]])[0][0] for e in RECENT]), np.array([x.n[0][on[e]].sum() for e in RECENT])
        unsure = float((n @ p / n.sum()).std())
        out[f"{trigger} WITH {f} {place} {w}"] = dict(unsure=round(unsure, 2), half=round(limit * unsure, 1), eight_of_ten=round((limit + norm.ppf(0.8)) * unsure, 1))
    return out


def large_of(k, rules):
    """How many times as often as usual at that hour a signal is followed by a large move. On a coin market: what wide bars give by themselves."""
    some = [a for a in rules if a.filter in (NONE, "TREND", "ANY_FILTER") and a.place == ("RELEASE_HOUR" if a.trigger.startswith("EVENT") else "ALL_THREE")]
    cells = every_cell(k, some, 10)[0]
    last = cells[cells.epoch == TOGETHER]
    return {f"{a.trigger} {a.filter} {a.minutes}": [round(float(a._asdict()[n]), 2) for n in ("large_15_times", "large_2_times")] for a in last.rename(columns={"large_1.5_times": "large_15_times"}).itertuples()}


def coin_market(seed, cores=8):
    """The whole study on one coin market, in short."""
    k = prepare(seed)
    found, rules, *_ = study(k, 500)
    sorts = sorter(k, cores)
    return {n: v for n, v in found.items() if n not in ("main", "carries_on")} | dict(main=[v["YES"] for v in found["main"].values()], adds=[v["ADDS"] for v in found["main"].values()], sorts=[sorts[f"{w} {TOGETHER}"]["SORTS"] for w in WINDOWS], large=large_of(k, rules))


def tell_coins(seeds, made, began):
    for seed, v in zip(seeds, made):
        print(seed, json.dumps(v), round(time.time() - began), flush=True)
        yield v


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--coins", type=int, default=0, help="this many coin markets")
    parser.add_argument("--first", type=int, default=0, help="first seed of --coins")
    parser.add_argument("--workers", type=int, default=1, help="coin markets side by side, about 4 GB each")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if sum(map(bool, (a.rehearse, a.coins, a.out))) != 1:
        parser.error("choose one of --rehearse, --coins and --out")
    began = time.time()
    if a.coins:
        seeds = range(a.first, a.first + a.coins)
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers, get_context("spawn")) as pool:
                made = list(tell_coins(seeds, pool.map(coin_market, seeds, [8 // a.workers] * a.coins), began))
        else:
            made = list(tell_coins(seeds, map(coin_market, seeds), began))
        print("coins", len(made))
        return
    if a.out:
        a.out.mkdir()
    k = prepare()
    print("bars", int(k.known.sum()), "last", k.t.bars.time.iloc[-1], "weeks", np.bincount(k.t.epoch).tolist(), "seconds", round(time.time() - began), flush=True)
    found, rules, made, table = study(k, real=a.out is not None)
    for r in rules:
        e = k.t.epoch[k.t.week[r.row]]
        print(f"{r.trigger:22}{r.filter:14}{r.place:14}", " ".join(f"{(e == i).sum():6}" for i in range(3)), "" if enough(k, r) else "too few")
    if a.rehearse:
        need_ = power(k, made, found["ceiling"])
        need_["size"] = pd.cut(need_.a_week, (0, 1, 2, 5, 10, 100))
        print(json.dumps(found), "\n", need_.groupby(["minutes", "size"], observed=True)[["half", "eight_of_ten"]].median().round(1), "\n", json.dumps(power_of_main(k, rules)), "\nseconds", round(time.time() - began))
        return
    cells, plain = every_cell(k, rules)
    table = better_than_filter(table, cells)
    found["better_than_filter"] = int(table.BETTER_THAN_FILTER.sum())
    table.sort_values("score", ascending=False).to_csv(a.out / "SCORES.csv", index=False)
    cells.to_csv(a.out / "CELLS.csv", index=False)
    plain.to_csv(a.out / "FILTERS_ALONE.csv", index=False)
    result = dict(plan=__doc__, found=found, sorter=sorter(k), source=checked.code(), seconds=round(time.time() - began))
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    print("seconds", result["seconds"])


if __name__ == "__main__":
    main()