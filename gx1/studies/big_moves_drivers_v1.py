"""Do other markets, the fixed times of the day and US releases tell which way a large move in gold goes? Statistics only: no trades, no stops, no targets, no costs.

    python -m gx1.studies.big_moves_drivers_v1 --rehearse              counts, and ceilings from scrambled weeks. No direction is told
    python -m gx1.studies.big_moves_drivers_v1 --coins 10              the whole study where a coin has chosen the side of every bar, the same for gold and the other markets
    python -m gx1.studies.big_moves_drivers_v1 --out NEW_FOLDER        the one run

The starts, the moves, the words BIG, STABLE and CEILING, and the sums are those of gx1.studies.big_moves_v1. What differs:

FAMILIES  six, each with its own ceiling: what the best of its tries gets in 99.2 of 100 runs when gold is turned upside down in random weeks. All six together find something in about one of
          twenty runs when there is nothing to find
ALL       signs that speak once a day or once a release are also measured on every move after them, large or small, since large ones alone are too few
2016      yen, silver, pound and Canadian dollar have five-minute bars only from October 2015. Their family is measured in three epochs, and the weeks of 2015 are left out. STABLE there is
          not the same as in four
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked, need, outside
from gx1.gbdt import data
from gx1.studies import big_moves_drivers_state_v1 as drivers
from gx1.studies import big_moves_v1 as moves
from gx1.studies import us10y_lead_v1 as lead

START = lead.START  # December 2011: the notes begin 1 November, and the usual size of a move needs a month
ALL, BIG, EXTREME = 0.0, moves.BIG, moves.EXTREME
SIZES = dict(FIXED_TIMES=(ALL, BIG, EXTREME), WITH_MARKETS=(ALL, BIG), NEWS=(ALL, BIG, EXTREME), MARKETS=(BIG, EXTREME), HOURS=(BIG, EXTREME), MARKETS_FROM_2016=(BIG, EXTREME))
THREE = ("MARKETS_FROM_2016",)  # measured in the last three epochs
PARTNERS = ("NOTE_15M", "EURO_15M", "PAIR_15M")
PERCENT, DRAWS = 99.2, 4000
OFFSETS = (-60, -30, -15, -10, -5, 5, 10, 15, 30, 60)  # minutes from the start of a move
LUCK = 20  # coin markets that say what the table of who goes first shows when nobody leads
LAGS = range(-3, 4)
KEYS = dict(ORDER=["window", "limit", "market", "epoch"], LEADS=["market", "epoch"], CLEAN=["window", "group", "epoch"])
FAR = ("pre", "pre_30", "first_5", "first_15", "hour", "two_hours", "hour_after_5", "two_hours_after_5")
PAIRS_OF_TIMES = (("pre", "hour"), ("pre", "two_hours"), ("pre_30", "first_15"), ("pre_30", "hour"), ("clear_pre_30", "first_15"), ("clear_pre_30", "hour"), ("first_5", "hour_after_5"), ("first_5", "two_hours_after_5"), ("first_15", "hour_after_15"))
TIMED = ("MARKETS", "MARKETS_FROM_2016")  # also tried in each part of the day around the fixed times and the releases


# The tries


def from_2016(name):
    return any(k in name for k in ("TRIO", "FOUR", "SIX"))


def without_2015(t, s):
    """The markets that begin in October 2015 say nothing in the first epoch. Eleven weeks are not four years."""
    first = t.epoch[np.maximum(t.week, 0)] == 0
    return s._replace(sides=s.sides | {k: {name: np.where(first, 0, v).astype(np.int8) for name, v in s.sides[k].items()} for k in THREE}, context={k: v & ~first if from_2016(k) else v for k, v in s.context.items()})


def tries(s, family):
    """Name and sign on every bar of each try, as it is usually read. Always up is no sign, and up at one time of day is."""
    if family == "WITH_MARKETS":
        for k, v in s.sides["FIXED_TIMES"].items():
            if not k.startswith("UP_"):
                for p in PARTNERS:
                    w = s.sides["MARKETS"][p]
                    yield f"{k} WITH {p}", np.where(v == w, v, 0).astype(np.int8)
                    yield f"{k} AGAINST {p}", np.where(v == -w, v, 0).astype(np.int8)
        return
    for k, v in s.sides[family].items():
        yield k, v
        if family in TIMED and "_AFTER_" not in k:
            for name, on in s.time.items():
                yield f"{k} & {name}", v * on.astype(np.int8)


def counted(t, c, listed):
    """Sums per try and week, and per epoch the separate moves and the sum of sides where it speaks."""
    weeks, names = len(t.epoch), []
    n, hit, call, many, went = [], [], [], [], []
    for name, v in listed:
        v = v[c.row]
        at = np.flatnonzero(v)
        week, side, way = c.week[at], c.side[at].astype(float), v[at].astype(float)
        names.append(name)
        n.append(np.bincount(week, minlength=weeks).astype(np.float32))
        hit.append(np.bincount(week, way * side, weeks).astype(np.float32))
        call.append(np.bincount(week, way, weeks).astype(np.float32))
        many.append(np.bincount(np.unique(c.move[at] * 4 + c.epoch[at]) % 4, minlength=4))
        went.append(np.bincount(c.epoch[at], side, 4))
    return names, moves.Sums(np.stack(n), np.stack(hit), np.stack(call)), np.stack(many), np.stack(went)


def study(t, s, m, real=True, draws=DRAWS):
    """Every family: how many tries there are, the ceiling, and with `real` how each of them did."""
    on, out, tables = moves.epochs_of(t), {}, {}
    cases = {(w, size): moves.case(t, m[w], w, size) for w in moves.WINDOWS for size in (ALL, BIG, EXTREME)}
    for number, (family, sizes) in enumerate(SIZES.items()):
        these = range(1, 4) if family in THREE else range(4)
        here, kept, few = [on[e] for e in these], [], {}
        for w in moves.WINDOWS:
            for size in sizes:
                c = cases[w, size]
                names, x, many, went = counted(t, c, tries(s, family))
                use = moves.enough(x, many[:, list(these)], here, t.least_weeks)
                few[f"{w} {size:g}"] = [k for k, u in zip(names, use) if not u]
                kept.append(((w, size), moves.Sums(*(v[use] for v in x)), *moves.totals(c, len(t.epoch)), [k for k, u in zip(names, use) if u], many[use], went[use]))
        best, lucky = moves.luck([g[1:4] for g in kept], here, draws, 1000 + number)
        ceiling = max(float(np.percentile(best, PERCENT)), 0) if any(g[4] for g in kept) else 0.0
        out[family] = dict(epochs=[t.names[e] for e in these], tries=2 * sum(len(g[4]) for g in kept), in_each={f"{g[0][0]} {g[0][1]:g}": len(g[4]) for g in kept}, ceiling=round(ceiling, 4),
                           over_luck_in_all_epochs_by_luck=dict(mean=round(float(lucky.mean()), 1), top_5_percent=round(float(np.percentile(lucky, 95)), 1)), too_few={k: len(v) for k, v in few.items()}, TOO_FEW=few)
        if not real:
            continue
        lines = [line for g in kept for line in told(t, family, g, list(these), ceiling)]
        tables[family] = pd.DataFrame(lines, columns=None if lines else ["window", "limit", "name", "of", "way", "score", "STABLE", "lowest_points"]).astype(dict(score=float, STABLE=bool)).sort_values("score", ascending=False, ignore_index=True)
        out[family] |= dict(stable=int(tables[family].STABLE.sum()), best_score=round(float(tables[family].score.max()), 4), over_luck_in_all_epochs=int((tables[family].score > 0).sum()))
    return out, tables, cases


def told(t, family, group, these, ceiling):
    """One line for each try, read the way it was right most evenly in the epochs `these`."""
    (w, size), x, every, ups, names, many, went = group
    if not names:
        return
    on = moves.epochs_of(t)
    low = moves.lowest(x, every, ups, [on[e] for e in these])[:, :, 0]
    way = np.where(low[0] >= low[1], 1, -1)
    points = np.stack([moves.score(x, every, ups, e)[0][:, 0] for e in on], 1)
    n, hit, call = (np.stack([v[:, e].sum(1) for e in on], 1).astype(float) for v in x)
    for i, name in enumerate(names):
        h, q = way[i] * hit[i], way[i] * call[i]
        up, down, good_up, good_down = (n[i] + q) / 2, (n[i] - q) / 2, (h + went[i]) / 2, (h - went[i]) / 2
        with np.errstate(invalid="ignore", divide="ignore"):
            parts = dict(right=50 + 50 * h / n[i], up_right=50 + 50 * good_up / up, down_right=50 + 50 * good_down / down, points=way[i] * points[i], says_up=100 * up / n[i])
        down_at = name.startswith("UP_") and way[i] < 0
        line = dict(family=family, window=w, limit=size, name=f"DOWN_{name[3:]}" if down_at else name if way[i] > 0 else f"OPPOSITE OF ({name})", of=name, way=int(way[i]), score=float(low[:, i].max()), STABLE=bool(low[:, i].max() > ceiling))
        line |= {f"{k} {e}": v[j] for k, v in parts.items() for j, e in enumerate(t.names)} | {f"moves {e}": int(many[i, j]) for j, e in enumerate(t.names)}
        yield line | dict(lowest_points=min(parts["points"][e] for e in these))


# When, and what the day looks like


def when(t, m, s, limit, minutes):
    """The contexts, as in the other study. Those of markets that begin in October 2015 are asked in three epochs, and the fixed times are the time of day itself."""
    table = moves.when(t, m, s.context, limit, minutes, clock=s.clock)
    late = table.context.map(from_2016)
    three = table[late & (table.epoch != t.names[0])]
    every = pd.concat([moves.holds(three, k) for k in moves.LIFTS], axis=1)
    table.loc[late, "holds"] = table.context[late].map((every == 1).all(axis=1).astype(int) - (every == -1).all(axis=1).astype(int))
    return table.assign(epochs=np.where(late, 3, 4))


def minutes_of_day(t, m, cases, least=50):
    """Each five minutes of the New York day: how far gold usually goes in them, against the mean of the day, and how many of the separate large moves had their largest bar there."""
    close, atr = t.bars.close.to_numpy(float), np.r_[np.nan, t.atr[:-1]]
    size = np.abs(lead.moved(t, close, 1)) / atr
    slot, epoch, lines = (t.ny % 1440) // 5, t.epoch[np.maximum(t.week, 0)], []
    ok = np.isfinite(size) & (t.week >= 0)
    c = cases[60, BIG]
    first = np.unique(c.move, return_index=True)[1]
    at = np.minimum(c.row[first][:, None] + np.arange(13), m[60].end[c.row[first]][:, None])
    largest = at[np.arange(len(at)), np.abs(np.diff(close[at], axis=1)).argmax(1) + 1]
    for e, name in enumerate(t.names):
        here = ok & (epoch == e)
        mean, n = size[here].mean(), np.bincount(slot[here], minlength=288)
        total, large = np.bincount(slot[here], size[here], 288), np.bincount(slot[here], size[here] > 1, 288)
        top = np.bincount(slot[largest[epoch[largest] == e]], minlength=288)
        lines += [dict(epoch=name, closes=f"{k // 12:02}:{k % 12 * 5:02}", bars=int(n[k]), against_mean=total[k] / n[k] / mean, over_1_atr=100 * large[k] / n[k], share_of_largest_bars=100 * top[k] / top.sum()) for k in range(288) if n[k] >= least]
    return pd.DataFrame(lines)


def at_times(t, groups):
    """Each moment as one observation: the hour and the half hour before it, the first answer, and the two hours after it. `groups` gives the moments, and others to stand beside them."""
    close, lines, epoch, week = t.bars.close.to_numpy(float), [], t.epoch[np.maximum(t.week, 0)], np.maximum(t.week, 0)
    def ahead(minutes):
        want = t.clock + minutes * drivers.MINUTE
        at = np.minimum(np.searchsorted(t.clock, want), len(want) - 1)
        return np.where(t.clock[at] == want, close[at], np.nan)
    x = dict(pre=close - drivers.before(t, close, 60), pre_30=close - drivers.before(t, close, 30), first_5=ahead(5) - close, first_15=ahead(15) - close, hour=ahead(60) - close, two_hours=ahead(120) - close)
    x |= dict(hour_after_5=ahead(65) - ahead(5), two_hours_after_5=ahead(125) - ahead(5), hour_after_15=ahead(75) - ahead(15))
    x = {k: v / t.atr for k, v in x.items()}
    x["clear_pre_30"] = np.where(np.abs(np.nan_to_num(x["pre_30"])) >= 0.75, x["pre_30"], np.nan)
    for name, (on, beside) in groups.items():
        for e, label in enumerate((*t.names, "ALL")):
            here = ((epoch == e) | (e == len(t.names))) & (t.week >= 0)
            a = on & here
            line = dict(at=name, epoch=label, times=int(a.sum()), clear_pushes=int(np.isfinite(x["clear_pre_30"][a]).sum()))
            for k in FAR:
                line |= {f"middle_{k}": middle(x[k][a])} | ({} if beside is None else {f"middle_{k}_without": middle(x[k][beside & here])})
            for k in ("pre", "hour", "two_hours"):
                v = np.abs(x[k][a])
                line |= {f"over_2_atr_{k}": 100 * float((v[np.isfinite(v)] > BIG).mean()) if np.isfinite(v).any() else np.nan, f"up_{k}": share(x[k][a], np.ones(int(a.sum())))}
            for k, of in PAIRS_OF_TIMES:
                key, v = f"{of}_goes_the_way_of_{k}", np.sign(x[of][a]) * np.sign(x[k][a])
                ok = np.isfinite(v) & (v != 0)
                line |= {key: share(x[of][a], x[k][a]), f"{key}_95": moves.interval_of_mean(50 + 50 * v[ok], week[a][ok], draws=1000) if ok.sum() >= moves.LEAST else [None, None]}
            lines.append(line | dict(others=0 if beside is None else int((beside & here).sum())))
    return pd.DataFrame(lines)


def middle(v):
    return float(np.median(np.abs(v[np.isfinite(v)]))) if np.isfinite(v).any() else np.nan


def at_releases(t, releases):
    """The releases. Beside them the same clock on days without any, and not on Thursdays, when the jobless claims come."""
    day, thursday = drivers.new_york_day(t), pd.DatetimeIndex(drivers.new_york_day(t)).dayofweek.to_numpy() == 3
    free, groups = ~np.isin(day, np.unique(day[drivers.release_clock(t, releases, outside.EVENTS)[0] == 0])) & ~thursday, {}
    for name, kinds in ({"ALL_AT_0830": drivers.POOLED["NUMBERS"]} | {k.upper(): (k,) for k in outside.EVENTS}).items():
        on = (drivers.release_clock(t, releases, kinds)[0] == 0) & (t.week >= 0)
        groups[name] = on, free & np.isin(t.ny, np.unique(t.ny[on]))
    return at_times(t, groups)


def at_fixed_times(t, releases):
    """The fixed times, each day as one. 10:00 in New York and the afternoon fix are the same moment except some weeks a year, and then they stand apart."""
    at, days, ny = {k: v == 0 for k, v in drivers.since(t).items()}, drivers.kinds_of_day(t, releases), t.ny % 1440
    groups = dict(at) | {f"COMEX_OPEN_{k}": at["COMEX_OPEN"] & v for k, v in days.items()} | {f"NEW_YORK_08:30_{k}": (ny == 510) & v for k, v in days.items()}
    groups |= {"LBMA_PM AT NEW_YORK_10:00": at["LBMA_PM"] & (ny == 600), "LBMA_PM NOT AT NEW_YORK_10:00": at["LBMA_PM"] & (ny != 600), "NEW_YORK_10:00 WITHOUT THE FIX": (ny == 600) & ~at["LBMA_PM"]}
    return at_times(t, {k: (v, None) for k, v in groups.items()})


def share(a, b):
    """Of the pairs where both moved, the share that went the same way."""
    v = np.sign(a) * np.sign(b)
    v = v[np.isfinite(v) & (v != 0)]
    return 50 + 50 * float(v.mean()) if len(v) else np.nan


# Who goes first


def leads(t, prices, gold):
    """Correlation of gold's five-minute change with the change of each market some bars before (lag below 0) or after it, in each epoch. Changes over their usual size, at most 10. The first
    epoch also in two: until 2012 the note mostly went against gold."""
    own, lines, epoch, year = np.clip(drivers.even(t, gold, 1), -10, 10), [], t.epoch[np.maximum(t.week, 0)], drivers.ends(t).year.to_numpy()
    for k, v in prices.items():
        x = np.clip(drivers.even(t, v, 1), -10, 10)
        parts = {name: epoch == e for e, name in enumerate(t.names)}
        if k in drivers.LATER:
            del parts[t.names[0]]
        else:
            parts |= {"2011-2012": parts[t.names[0]] & (year <= 2012), "2013-2015": parts[t.names[0]] & (year >= 2013)}
        for name, here in parts.items():
            line = dict(market=k, epoch=name)
            for lag in LAGS:
                a, b = own[max(-lag, 0) : len(own) - max(lag, 0)], x[max(lag, 0) : len(x) - max(-lag, 0)]
                at, other = slice(max(-lag, 0), len(own) - max(lag, 0)), slice(max(lag, 0), len(x) - max(-lag, 0))
                ok = (t.clock[at] - t.clock[other] == -lag * lead.FIVE) & np.isfinite(a) & np.isfinite(b) & here[at] & (t.week[at] >= 0)
                line |= {f"lag {lag:+d}": float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 1000 else np.nan, "bars": int(ok.sum())}
            lines.append(line)
    return pd.DataFrame(lines)


def order(t, c, prices, gold):
    """Around the first start of each separate move, so with the answer in hand: how often each market went the way of the move before and after it, how far in its usual five-minute
    moves, and whether its first clear bar that way came before, with or after gold's. The first start is a turn by choice, so before it everything that follows gold went the wrong way. Only what
    differs from `by_luck` says something."""
    first = np.unique(c.move, return_index=True)[1]
    row, side, epoch, lines = c.row[first], c.side[first], c.epoch[first], []
    n, bars = len(t.clock), np.arange(-2, 7)
    def clear(x, way):
        at = np.clip(row[:, None] + bars, 0, n - 1)
        hit = np.nan_to_num(x[at]) * side[:, None] * way >= drivers.CLEAR
        return np.where(hit.any(1), hit.argmax(1), 99)
    jump = {k: drivers.even(t, v, 1) for k, v in (("GOLD", gold), *prices.items())}
    gold_first = clear(jump["GOLD"], 1)
    for k, v in (("GOLD", gold), *prices.items()):
        usual, right, wrong = lead.usual(lead.moved(t, v, 1), 1)[row], clear(jump[k], 1), clear(jump[k], -1)
        known = np.isfinite(v[row]) & np.isfinite(usual)
        for e, name in enumerate(t.names):
            here = known & (epoch == e)
            if here.sum() < moves.LEAST or (k in drivers.LATER and not e):
                continue
            line = dict(market=k, epoch=name, moves=int(here.sum()))
            for o in OFFSETS:
                other = np.clip(row + o // 5, 0, n - 1)
                good = here & (np.abs(t.clock[other] - t.clock[row]) == abs(o) * drivers.MINUTE)
                went = (v[other] - v[row]) * np.sign(o) * side / usual
                line |= {f"same way {o:+d}": share(went[good], np.ones(int(good.sum()))), f"size {o:+d}": float(np.nanmean(went[good])) if np.isfinite(went[good]).any() else np.nan}
            both = here & (gold_first < 99)
            lines.append(line | dict(clear_before_gold=100 * (right < gold_first)[both].mean(), clear_with_gold=100 * (right == gold_first)[both].mean(), clear_after_gold=100 * ((right > gold_first) & (right < 99))[both].mean(),
                                     never_clear=100 * (right == 99)[both].mean(), wrong_way_before_gold=100 * (wrong < gold_first)[both].mean()))
    return pd.DataFrame(lines)


def clean(t, m, minutes, sides, prices, limit=BIG):
    """How straight the large moves ran: the way from start to end over all the way gold went, 1 when it never turned. By what gold and the others had done before the start, and by what the
    others did meanwhile, which is no forecast."""
    c, close, lines = moves.case(t, m, minutes, limit), t.bars.close.to_numpy(float), []
    path = np.r_[0, np.cumsum(np.abs(np.diff(close)))]
    straight = np.abs(m.usd[c.row]) / (path[m.end[c.row]] - path[c.row])
    groups = {}
    for part, names in (("MARKETS", ("PAIR",)), ("MARKETS_FROM_2016", ("TRIO", "FOUR", "SIX"))):
        for k in names:
            for span in drivers.AGO:
                groups |= {f"{how}_BEFORE {k} {span}": sides[part][f"GOLD_{span}_{how}_{k}"][c.row] * c.side for how in drivers.HOW}
    for k, (members, enough) in drivers.GROUPS.items():
        went = np.stack([prices[q][m.end[c.row]] - prices[q][c.row] for q in members])
        with np.errstate(invalid="ignore"):
            known, along, other = np.isfinite(went).all(0), (np.sign(went) * c.side > 0).sum(0), (np.sign(went) * c.side < 0).sum(0)
        groups |= {f"WITH_MEANWHILE {k}": known & (along >= enough), f"ALONE_MEANWHILE {k}": known & (2 * along < len(members)), f"AGAINST_MEANWHILE {k}": known & (2 * other > len(members))}
    for name, v in groups.items():
        forecast = "BEFORE" in name
        for e, epoch in enumerate(t.names):
            here = (c.epoch == e) & (v != 0)
            if len(np.unique(c.move[here])) < moves.LEAST or (from_2016(name) and not e):
                continue
            line = dict(window=minutes, group=name, epoch=epoch, starts=int(here.sum()), moves=len(np.unique(c.move[here])), share_of_big=100 * here.sum() / (c.epoch == e).sum(), straight=float(np.median(straight[here])),
                        straight_of_all=float(np.median(straight[c.epoch == e])), middle_size=float(np.median(np.abs(m.size[c.row[here]]))), middle_size_of_all=float(np.median(np.abs(m.size[c.row[c.epoch == e]]))))
            lines.append(line | dict(went_on=100 * float((v[here] > 0).mean()) if forecast else np.nan))
    return pd.DataFrame(lines)


def who_goes_first(t, m, prices, sides):
    gold = np.log(t.bars.close.to_numpy(float))
    return dict(ORDER=pd.concat([order(t, moves.case(t, m[w], w, size), prices, gold).assign(window=w, limit=size) for w in moves.WINDOWS for size in (BIG, EXTREME)], ignore_index=True),
                LEADS=leads(t, prices, gold), CLEAN=pd.concat([clean(t, m[w], w, sides, prices) for w in moves.WINDOWS], ignore_index=True))


def by_luck(t, m, prices, sides, draws=LUCK):
    """Who goes first, and how straight the moves ran. Beside each number the mean and the spread of it on coin markets where gold and the others move together and nobody leads. `beyond` is the
    distance in spreads. Of a hundred such distances some five are over 2 when there is nothing to find."""
    real, made, out = who_goes_first(t, m, prices, sides), {k: [] for k in KEYS}, {}
    for seed in range(5000, 5000 + draws):
        q = moves.tape(moves.coin_bars(t.bars, seed), START if t.bars.time.iloc[0] < START else t.bars.time.iloc[0], t.names, t.least_weeks)._replace(epoch=t.epoch)
        others = coin_prices(t, prices, seed)
        whole, later, _ = drivers.markets(q, np.log(q.bars.close.to_numpy(float)), others)
        for k, v in who_goes_first(q, {w: moves.moves(q, w) for w in moves.WINDOWS}, others, dict(MARKETS=whole, MARKETS_FROM_2016=later)).items():
            made[k].append(v.set_index(KEYS[k]))
    for name, key in KEYS.items():
        every = pd.concat(made[name]).drop(columns=["moves", "starts", "bars"], errors="ignore").groupby(level=key)
        mean, spread, out[name] = every.mean(), every.std(), real[name].set_index(key)
        luck = {f"{k} luck": mean[k] for k in mean} | {f"{k} beyond": (out[name][k] - mean[k]) / spread[k] for k in mean}
        out[name] = out[name].join(pd.DataFrame(luck)).reset_index()
    return out


# The run


def coin_prices(t, prices, seed):
    """The log prices of the other markets at each gold bar, with the coin of `coin_bars(bars, seed)`: where it turned a gold bar it turns their change in the same five minutes."""
    way, out = np.random.default_rng(seed).choice((-1.0, 1.0), len(t.clock)), {}
    for k, v in prices.items():
        at = np.flatnonzero(np.isfinite(v))
        out[k] = np.full(len(v), np.nan)
        out[k][at] = v[at[0]] + np.r_[0, np.cumsum(np.diff(v[at]) * way[at[1:]])]
    return out


def coin_outside(t, o, seed):
    """Other markets on a coin market. They still move together with gold, and nobody leads. What is only known by the hour or the day gets a coin of its own."""
    seen, rng = drivers.ends(t), np.random.default_rng(seed + 10**6)
    five = {k: pd.Series(v, seen).dropna() for k, v in coin_prices(t, {k: outside.seen(v, seen, "20min") for k, v in o.five.items()}, seed).items()}
    def turn_slow(k, series):
        change = series.diff().fillna(0) * rng.choice((-1.0, 1.0), len(series))
        if k in five:
            same = pd.Series(outside.seen(five[k], series.index, "1h"), series.index).diff()
            change = same.where(same.notna(), change)
        return series.iloc[0] + change.cumsum()
    return o._replace(five=five, hourly={k: turn_slow(k, v) for k, v in o.hourly.items()}, daily={k: turn_slow("", v) for k, v in o.daily.items()})


def prepare(seed=None, bars=None, o=None, start=START):
    bars = data.load(lead.SEALED_FROM, "2010-01-01")[["time", "open", "high", "low", "close", "volume"]] if bars is None else bars
    o = drivers.load() if o is None else o
    if seed is not None:
        bars = moves.coin_bars(bars, seed)
    t = moves.tape(bars, start)
    if seed is not None:
        o = coin_outside(t, o, seed)
    return t, {w: moves.moves(t, w) for w in moves.WINDOWS}, without_2015(t, drivers.read(t, o)), o


def short(found, tables):
    points = {k: round(float(pd.concat([v[q] * v.way for q in v if q.startswith("points ")]).mean()), 3) for k, v in tables.items()}
    return json.dumps({k: {q: v[q] for q in ("ceiling", "best_score", "stable", "over_luck_in_all_epochs")} | dict(mean_points=points[k]) for k, v in found.items()})


def shares(t, m, s):
    """How often each sign and context is there. Nothing about what came after."""
    epoch = t.epoch[np.maximum(t.week, 0)]
    for name, group in (("TIME", s.time), ("CONTEXT", s.context), *s.sides.items()):
        for k, v in group.items():
            print(f"{name:18}{k:44}", " ".join(f"{100 * (np.asarray(v) != 0)[m[60].known & (epoch == e)].mean():6.2f} %" for e in range(4)))


def tell(t, m, s, o, found, tables, cases, folder, began):
    close, note = t.bars.close.to_numpy(float), lead.note_seen(t, o.five["NOTE"])
    result = dict(plan=__doc__, found=found, anatomy={}, signs={}, signs_on_all_starts={}, best={}, best_on_all_starts={}, together={})
    for w in moves.WINDOWS:
        result["anatomy"] |= moves.anatomy(t, m[w], w, note, close)
        for limit in (BIG, EXTREME):
            when(t, m[w], s, limit, w).to_csv(folder / f"WHEN_{w}_{limit:g}.csv", index=False)
        for family, group in s.sides.items():
            for k, v in group.items():
                result["signs_on_all_starts"][f"{family} | {k} | {w}"] = moves.whole(t, m[w], v)
                for limit in SIZES[family]:
                    result["signs"][f"{family} | {k} | {w} | {limit:g}"] = moves.page(t, cases[w, limit], v[cases[w, limit].row].astype(float))
        print("window", w, "counted, seconds", round(time.time() - began), flush=True)
    for family, table in tables.items():
        table.to_parquet(folder / f"{family}.parquet")
        made, top = dict(tries(s, family)), pd.concat([table.head(25), table.sort_values("lowest_points", ascending=False).head(25)]).drop_duplicates(["window", "limit", "of"])
        for _, line in top.iterrows():
            v, c, key = made[line.of] * np.int8(line.way), cases[line.window, line.limit], f"{family} | {line['name']} | {line.window} | {line.limit:g}"
            result["best"][key], result["best_on_all_starts"][key] = moves.page(t, c, v[c.row].astype(float)), moves.whole(t, m[line.window], v)
    minutes_of_day(t, m, cases).to_csv(folder / "MINUTES.csv", index=False)
    at_releases(t, o.releases).to_csv(folder / "RELEASES.csv", index=False)
    at_fixed_times(t, o.releases).to_csv(folder / "AT_FIXED_TIMES.csv", index=False)
    for name, table in by_luck(t, m, s.prices, s.sides).items():
        table.to_csv(folder / f"{name}.csv", index=False)
    print("tables, seconds", round(time.time() - began), flush=True)
    for w in moves.WINDOWS:
        result["together"][w] = moves.together(t, s.fields, drivers.turned(s.fields), m, w)
        print("window", w, "trees, seconds", round(time.time() - began), flush=True)
    result |= dict(source=checked.code(), seconds=round(time.time() - began))
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
    print("seconds", result["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--coins", type=int, default=0, help="this many coin markets. With --out one of them in full")
    parser.add_argument("--first", type=int, default=0, help="first seed of --coins")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if not (a.rehearse or a.coins or a.out) or (a.rehearse and (a.coins or a.out)) or (a.out and a.coins > 1):
        parser.error("choose --rehearse, --coins or --out. Only --coins 1 goes with --out")
    began = time.time()
    if a.coins and not a.out:
        for seed in range(a.first, a.first + a.coins):
            t, m, s, _ = prepare(seed)
            print(seed, short(*study(t, s, m, draws=1000)[:2]), round(time.time() - began), flush=True)
        return
    if a.out:
        a.out.mkdir()
    t, m, s, o = prepare(a.first if a.coins else None)
    need(t.bars.time.iloc[-1] < lead.SEALED_FROM and all(v.index[-1] <= lead.SEALED_FROM for v in (*o.five.values(), *o.hourly.values(), *o.daily.values())), "SEALED_PRICES")
    print("bars", int(m[60].known.sum()), "last", t.bars.time.iloc[-1], "weeks", np.bincount(t.epoch).tolist(), "seconds", round(time.time() - began), flush=True)
    shares(t, m, s)
    found, tables, cases = study(t, s, m, real=a.out is not None)
    print(json.dumps(found, indent=1), "seconds", round(time.time() - began), flush=True)
    if a.out:
        tell(t, m, s, o, found, tables, cases, a.out, began)


if __name__ == "__main__":
    main()
