"""Which rules of at most three conditions earn on gold in all four epochs, after the spread and without gold's own rise? No model, no orders.

    python -m gx1.studies.rule_miner_v1 --rehearse                 counts, ceilings and power on scrambled weeks. No real outcome is told
    python -m gx1.studies.rule_miner_v1 --out NEW_FOLDER           the one run

A RULE has one condition from the ten-year note or the release calendar (MACRO), and may have one from the clock, volume or volatility (TIME) and one
from levels or the shape of the price (LEVEL). It is written for buying, and selling is the same rule with the note and the chart upside down.
A condition with a side can point WITH the trade or AGAINST it. A rule needs at least one condition with a side, or it would not know which way to go.
The rules are listed by `rules()`, all of them, before any outcome is read. At most one trade in two hours for each rule.

The three ways out, LEFT, the epochs, the min-epoch score, the two ways to scramble the data and the answers APPROVED, SURE and DIRECTION are those of
gx1.studies.us10y_lead_v1. Here a try is a rule with a way out, and the ceiling is what the best of all tries gets in 95 of 100 runs on scrambled data.

FINDS    the APPROVED tries from the best score down. One belongs to an earlier find when more than half of its own trades, same bar and side, are among
         those of the first rule of that find. The ways out of one rule are always one find

Told beside it, and decides nothing: how many tries are above zero in all epochs against how many scrambled data give, the best tries whatever they
got, and UNSEEN: the 20 best tries of three epochs, tried on the fourth, against the same on weeks turned upside down.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd

from gx1.data import checked, outside
from gx1.features import new_york
from gx1.setups import leads, market
from gx1.setups import rules as setups
from gx1.studies import us10y_lead_v1 as lead

FLIPS, MOVES, BEST, UNSEEN = 2000, 300, 20, 200
RECENT = 3  # bars. A break, a sweep or a new high counts for a quarter of an hour
ANY = "ANY"


class Rule(NamedTuple):
    macro: str
    macro_way: int  # +1 with the trade, -1 against it, 0 has no side
    time: str
    level: str
    level_way: int

    def __str__(self):
        way = {1: "+", -1: "-", 0: ""}
        return " & ".join(x for x in (way[self.macro_way] + self.macro, self.time, way[self.level_way] + self.level) if x != ANY)


def lately(x, bars=RECENT):
    return pd.Series(np.asarray(x, float)).rolling(bars, min_periods=1).max().to_numpy() > 0


# MACRO


def planned(t, plans=None):
    """For each bar: minutes to the next release that stood in the plans when the bar closed, and if one was due that trading day or had come."""
    p = outside.plans() if plans is None else plans
    now = t.clock + lead.FIVE
    due, since, gone = (pd.DatetimeIndex(p[k]).as_unit("ns").asi8 for k in ("release_utc", "known_from", "seen_to"))
    ahead, today = np.full(len(now), np.inf), np.zeros(len(now), bool)
    trading = (new_york.local(t.bars.time) + new_york.SEVEN).dt.floor("D").to_numpy()
    release_day = (new_york.local(pd.DatetimeIndex(p.release_utc)) + new_york.SEVEN).dt.floor("D").to_numpy()
    first, last = np.searchsorted(trading, release_day, "left"), np.searchsorted(trading, release_day, "right")
    for d, a, b, i, j, came in zip(due, since, gone, first, last, p.came):
        here = slice(i, j)
        known = (now[here] >= a) & (now[here] < b)
        today[here] |= known | (came & (now[here] > d))
        on = slice(*np.searchsorted(now, (d - 120 * 60 * 10**9, d)))
        wait = np.where((now[on] >= a) & (now[on] < b), (d - now[on]) / 6e10, np.inf)
        ahead[on] = np.minimum(ahead[on], wait)
    return ahead, today


def note_levels(t, note):
    """+1 when the note is above everything it closed at yesterday, -1 when below."""
    g = pd.Series(note).groupby(t.day)
    high, low = (getattr(g, k)().where(g.count() >= new_york.LEAST_BARS).ffill().shift().to_numpy()[t.day] for k in ("max", "min"))
    with np.errstate(invalid="ignore"):
        return (note > high).astype(np.int8) - (note < low).astype(np.int8)


def surprise(t, note, since):
    """The way the note has gone since the last close before a release, up to two hours after it, when that is three times its usual 15 minutes."""
    n = np.where(np.isfinite(since), np.minimum(np.ceil(since / 5), 10**6), 10**6).astype(np.int64)
    row, on = np.arange(len(note)), (since <= 120)
    on &= row >= n
    move = np.full(len(note), np.nan)
    move[on] = note[on] - note[row[on] - n[on]]
    size = lead.usual(lead.moved(t, note, 3), 3)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(move) >= 3 * size, np.sign(move), 0).astype(np.int8)


def macro(t, note, since, plans=None):
    """Conditions with a side (+1 for buying, -1 for selling), and conditions without one."""
    close = t.bars.close.to_numpy(float)
    gold, unit = np.log(close), t.atr / close
    four, other = (lead.moved(t, x, 48, 75) for x in (note, gold))
    trend = pd.Series(note).ewm(span=lead.MONTH, ignore_na=True).mean().to_numpy()
    week = lead.moved(t, note, 5 * 276, 5 * 1440)
    ahead, today = planned(t, plans)
    with np.errstate(invalid="ignore"):
        sided = dict(
            NOTE_5M=lead.jerk(t, note, 1),
            NOTE_15M=lead.jerk(t, note, 3),
            NOTE_1H=lead.jerk(t, note, 12, 3.0),
            NOTE_4H=lead.jerk(t, note, 48, 2.0, 75),
            NOTE_BEYOND_YESTERDAY=note_levels(t, note),
            NOTE_TREND=np.where(np.sign(note - trend) == np.sign(week), np.sign(week), 0),
            NOTE_LEADS_15M=leads.lead(gold, note, unit, 3),
            NOTE_LEADS_30M=leads.lead(gold, note, unit, 6),
            GOLD_WENT_OTHER_WAY=np.where((np.abs(four) >= 1.5 * lead.usual(four, 48)) & (np.sign(other) == -np.sign(four)), np.sign(four), 0),
            NOTE_SINCE_RELEASE=surprise(t, note, since),
        )
    plain = dict(RELEASE_LAST_30M=since <= 30, RELEASE_30_TO_120M=(since > 30) & (since <= 120), RELEASE_NEXT_2H=ahead <= 120, RELEASE_DAY=today, NO_RELEASE_DAY=~today)
    return {k: np.nan_to_num(v).astype(np.int8) for k, v in sided.items()}, plain


# TIME


def clock_and_volume(t):
    volume, ratio = pd.Series(t.bars.volume.to_numpy(float)).rolling(3).sum(), pd.Series(t.atr / t.bars.close.to_numpy(float))
    usual = volume.groupby(t.ny).transform(lambda v: v.rolling(20, min_periods=15).mean().shift())  # the same time of day, the 20 days before
    busy, wide = (volume / usual).to_numpy(), (ratio / ratio.rolling(lead.MONTH, min_periods=lead.MONTH // 2).mean()).to_numpy()
    london, new_york_ = (t.london >= 480) & (t.ny < 500), (t.ny >= 500) & (t.ny <= 900)
    with np.errstate(invalid="ignore"):
        return {ANY: np.ones(len(t.clock), bool), "ASIA": ~(london | new_york_), "LONDON": london, "NEW_YORK_MORNING": new_york_ & (t.ny < 720), "NEW_YORK_AFTERNOON": new_york_ & (t.ny >= 720),
                "LONDON_FIRST_HOUR": london & (t.london < 540), "NEW_YORK_OPENINGS": new_york_ & (t.ny < 630), "VOLUME_HIGH": busy >= 1.5, "VOLUME_LOW": busy <= 0.67, "ATR_HIGH": wide >= 1.25, "ATR_LOW": wide <= 0.8}


# LEVEL, written for buying


def levels(m):
    near, size = m.day_high - m.close, m.day_high - m.day_low
    return dict(
        ABOVE_PDH=m.close > m.day_high,
        BREAKS_PDH=(m.close > m.day_high + 0.1 * m.unit) & (setups.back(m.close, RECENT) <= m.day_high),
        SWEPT_PDL=lately(setups.day_sweep(m, 6, 0.0)),
        CLOSE_UNDER_PDH=(near >= 0) & (near <= 0.25 * m.unit),
        UPPER_THIRD_OF_YESTERDAY=(near >= 0) & (near <= size / 3),
        ABOVE_ASIA=m.close > m.asia_high,
        SWEPT_ASIA_LOW=lately(setups.asia_sweep(m, 6, 0.0)),
        ABOVE_LONDON=m.close > m.london_high,
        TREND_UP=setups.trend_up(m),
        FAR_OVER_VWAP=m.close > m.vwap + 1.5 * m.unit,
        ROSE_LAST_HOUR=m.close - setups.back(m.close, 12) >= m.unit,
        NEW_24H_HIGH=lately(m.close > setups.back(setups.highest(m.high, 276))),
        REJECTS_LOWER=setups.turns_up(m),
    )


def structure(t):
    m = market.read(t.bars)
    with np.errstate(invalid="ignore"):
        up, down = levels(m), levels(m.mirrored())
    return {k: np.asarray(up[k], np.int8) - np.asarray(down[k], np.int8) for k in up}


def rules(sided, plain, when, level):
    """Every rule, in a fixed order."""
    out = []
    for b in when:
        for a in sided:
            for way in (1, -1):
                out.append(Rule(a, way, b, ANY, 0))
                out += [Rule(a, way, b, c, side) for c in level for side in (1, -1)]
        out += [Rule(a, 0, b, c, side) for a in plain for c in level for side in (1, -1)]
    return out


@numba.njit(parallel=True)
def _find(a, b, c, code, wait):
    """Counts first, then the rows. `code` is one line per rule: which macro and its way, time, level and its way."""
    many = np.zeros(len(code), np.int64)
    for r in numba.prange(len(code)):
        many[r] = _walk(a[code[r, 0]], b[code[r, 2]], c[code[r, 3]], code[r, 1], code[r, 4], wait, None)
    start = np.zeros(len(code) + 1, np.int64)
    start[1:] = np.cumsum(many)
    row = np.zeros(start[-1], np.int64)
    for r in numba.prange(len(code)):
        _walk(a[code[r, 0]], b[code[r, 2]], c[code[r, 3]], code[r, 1], code[r, 4], wait, row[start[r] : start[r + 1]])
    return start, row


@numba.njit
def _walk(a, b, c, way, side, wait, put):
    free, n = -1, 0
    for i in range(len(b)):
        if i < free or not b[i] or a[i] == 0 or c[i] == 0:
            continue
        one, two = a[i] * way, c[i] * side
        if way != 0 and side != 0 and one != two:
            continue
        s = one if way != 0 else two
        if put is not None:
            put[n] = i if s > 0 else -i - 1  # the sign carries the side
        n += 1
        free = i + wait
    return n


def found(t, sided, plain, when, level, listed):
    """Rows and sides of every rule."""
    ones = np.ones(len(t.clock), np.int8)
    one, two, three = list(sided) + list(plain), list(when), [ANY, *level]
    a = np.stack([*sided.values(), *(np.asarray(v, np.int8) for v in plain.values())])
    b = np.stack([np.asarray(v, bool) & t.open_for for v in when.values()])
    c = np.stack([ones, *level.values()])
    code = np.array([(one.index(r.macro), r.macro_way, two.index(r.time), three.index(r.level), r.level_way) for r in listed], np.int64)
    start, row = _find(a, b, c, code, lead.COOLDOWN)
    side = np.where(row >= 0, 1, -1).astype(np.int8)
    row = np.where(row >= 0, row, -row - 1)
    return [(row[x:y], side[x:y]) for x, y in zip(start[:-1], start[1:])]


def unseen(w, epoch, use, best=BEST):
    """The best tries of three epochs, by their lowest score there, and what they gave in the fourth."""
    n, _, mean, score = lead.epochs(w, epoch)
    out = {}
    for e, name in enumerate(lead.EPOCHS):
        others = [k for k in range(len(lead.EPOCHS)) if k != e]
        low = np.where(use, score[:, others].min(1), -np.inf)
        top = np.argsort(-low)[:best]
        out[name] = dict(left=round(float(mean[top, e].mean()), 4), above_zero=int((mean[top, e] > 0).sum()), of=best, left_where_found=round(float(mean[top][:, others].mean()), 4), every_try=round(float(mean[use, e].mean()), 4))
    return out


def unseen_by_luck(w, epoch, use, best=BEST, draws=UNSEEN, seed=505):
    """The same when gold is upside down in random weeks: the middle and the 95 percent band of what the fourth epoch gives."""
    some, turn = [v[use] for v in w], lead.coins(epoch, draws, seed)
    score, mean = zip(*(lead.flip(some, epoch == e, turn[e]) for e in range(len(lead.EPOCHS))))
    out = {}
    for e, name in enumerate(lead.EPOCHS):
        low = np.min([score[k] for k in range(len(score)) if k != e], 0)
        top = np.argsort(-low, 0)[:best]
        got = np.take_along_axis(mean[e], top, 0).mean(0)
        out[name] = {k: round(float(np.percentile(got, q)), 4) for k, q in (("low", 2.5), ("middle", 50), ("high", 97.5))}
    return out


def finds(order, trades):
    """`order` is the approved tries, the best first. Gives the tries of each find."""
    out, first = [], []
    for i in order:
        r = i // len(lead.FORMS)
        own = set((trades[r][0] * trades[r][1].astype(np.int64)).tolist())  # the sign carries the side, and row 0 never trades
        for k, (rule, there) in enumerate(first):
            if rule == r or 2 * len(own & there) > len(own):
                out[k].append(i)
                break
        else:
            first.append((r, own))
            out.append([i])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.rehearse == (a.out is not None):
        parser.error("choose --rehearse or --out")
    if a.out:
        a.out.mkdir()
    began, t = time.time(), lead.tape()
    now = lead.tell(t)
    note, since = lead.note_seen(t), lead.since_release(t)
    (sided, plain), when, level = macro(t, note, since), clock_and_volume(t), structure(t)
    listed = rules(sided, plain, when, level)
    trades = found(t, sided, plain, when, level, listed)
    print("rules", len(listed), "tries", len(listed) * len(lead.FORMS), "seconds", round(time.time() - began), flush=True)
    for name, group in (("MACRO", {**sided, **plain}), ("TIME", when), ("LEVEL", level)):
        for k, v in group.items():
            on = (np.asarray(v) != 0) & t.open_for
            print(f"{name:6}{k:26}", " ".join(f"{100 * on[t.open_for & (t.epoch[t.week.clip(0)] == e)].mean():6.2f} %" for e in range(len(lead.EPOCHS))))
    w, bare, use, told = lead.ceilings(t, trades, now.real, now.plain, FLIPS, MOVES)
    print(json.dumps(told, indent=1), flush=True)
    if a.rehearse:
        print("unseen on scrambled weeks", json.dumps(unseen_by_luck(w, t.epoch, use)))
        print("seconds", round(time.time() - began))
        return
    names = pd.DataFrame([(str(r), *r, f) for r in listed for f in lead.FORMS], columns=["rule", "macro", "macro_way", "time", "level", "level_way", "form"])
    table = pd.concat([names, lead.verdicts(t, w, bare, lead.sums(t, trades, np.nan_to_num(now.one)), use, told)], axis=1)
    table.to_parquet(a.out / "TRIES.parquet")
    ranked = table[table.use].sort_values("score", ascending=False)
    late, pages, name = lead.tell(t, late=1), {}, lambda i: f"{table.rule[i]} | {table.form[i]}"
    approved = finds([int(i) for i in ranked.index[table.loc[ranked.index, "APPROVED"]]], trades)
    for i in dict.fromkeys([*ranked.index[table.loc[ranked.index, "APPROVED"]][:100], *ranked.index[:BEST], *table[table.use].sort_values("score_before_spread", ascending=False).index[:BEST]]):
        f, (row, side) = i % len(lead.FORMS), trades[i // len(lead.FORMS)]
        pages[name(i)] = lead.both_pages(t, row, side, now, late, f)
    above = table[table.use & (table.score > 0)]
    result = dict(plan=__doc__, luck=told, above_zero_in_all_epochs=len(above), above_zero_before_the_spread=int((table.use & (table.score_before_spread > 0)).sum()), approved=int(table.APPROVED.sum()), finds=[[name(i) for i in x] for x in approved], sure=int(table.SURE.sum()), direction=int(table.DIRECTION.sum()),
                  best_score=round(float(ranked.score.iloc[0]), 4), best_score_before_spread=round(float(table.score_before_spread.max()), 4), unseen=unseen(w, t.epoch, use),
                  unseen_by_luck=unseen_by_luck(w, t.epoch, use), pages=pages,
                  source=checked.code(), tries_sha256=hashlib.sha256((a.out / "TRIES.parquet").read_bytes()).hexdigest(), seconds=round(time.time() - began))
    (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    show = ["rule", "form", "trades", *(f"left {e}" for e in lead.EPOCHS), "left", "before", "score", "score_before_spread", "APPROVED", "SURE", "DIRECTION"]
    print(ranked[show].head(BEST).round(3).to_string())
    print(table[table.use].sort_values("score_before_spread", ascending=False)[show].head(BEST).round(3).to_string())
    print(json.dumps({k: v for k, v in result.items() if k not in ("plan", "pages", "source")}, indent=1))


if __name__ == "__main__":
    main()
