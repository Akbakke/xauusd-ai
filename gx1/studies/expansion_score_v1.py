"""How well is a large and clean hour in gold told ahead? Scores of finished forecasts: no price is read and nothing is learned but the line that turns a raw score into a chance.

CHANCE    of CLEAN, from the raw log odds of a model through a line learned on its own forecasts of the up to three years before. Every model is treated the same way
AUC       how often a clean row has a higher chance than one that is not. Ties count half
BRIER     mean squared miss of the chance. SKILL: how much of the miss of always saying the base rate is gone, a base rate that is known only afterwards. SKILL_CLOCK: the same against CLOCK
TOP       the share of CLEAN among the 10 or 20 percent of the rows with the highest chance, in their own epoch and set. Rows with the same chance at the limit share the places evenly.
          In a column `lift10` or `live_lift10`: that over the base rate
LIVE      the same with the limit of the year before, as it could have been used, over the years that have one before them. CALLED: how many of their rows were over it
          Who is in TOP is known only when the epoch is over. Who is in LIVE was known before
SLOPE     of the line from the log odds of the chance to what came. 1, and an INTERCEPT of 0, is a chance that keeps its word. GAP: mean chance minus base rate
ECE       how far from its word the chance is in ten equally large groups, on average
DRAWS     whole weeks of an epoch, or `block` weeks in a row, drawn again, the same draws for every model and set. The top is found anew in each. An interval holds the middle 95 percent of
          them. ECE has none, and where rows are weighted by a top that was found once (LIVE, COIN, IN_PRICE) the top stays as it was
AGAINST   one model minus another on the same rows and draws, turned so that plus is better for the first. SIDE: 1 or -1 when the interval is on one side of zero
LIFT      verdict: AUC and BRIER (PINBALL for sizes) both on the good side in 2022-2024 and in 2025-June 2026. WORSE: all on the bad side. 0 otherwise.
          phase_1d_v1 also asks for a gap of 0.002 in AUC in both
          No SIDE when the clean rows, or the others, lie in fewer than 10 weeks

A row counts only when every model has a forecast for it, so all are asked the same. LACKING says how many were left out.
"""

from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from gx1.data import need
from gx1.labels.clean_expansion import FAR, LONG, NEAR, ZONE

EPOCHS = ("2011-2021", "2022-2024", "2025-2026H1")
DRAWS, SEED, PERCENT, LEAST = 2000, 29, 95.0, 10
BACK, GROUPS, EDGE = 3, 10, 1e-6  # years a chance is learned on, groups of ECE, and how near 0 or 1 a chance may come in the log loss
SHARES, QUANTILES, CLOCK = (0.1, 0.2), (0.5, 0.75, 0.9), "CLOCK"
LIFT, WORSE = 1, -1
SLOTS = {"NY_0300": 180, "NY_0830_NO_RELEASE": 510, "NY_0930": 570, "NY_1000": 600, "NY_1400": 840}  # minutes of the New York clock
BETTER = {"auc": 1, "brier": -1, "logloss": -1, "top10": 1, "top20": 1, "live10": 1, "live20": 1, "pinball": -1, "pinball50": -1, "pinball75": -1, "pinball90": -1}
DECIDES = ("auc", "brier", "pinball")


# From raw scores to chances


def line(score, y):
    """(a, b) of the chance expit(a + b * score) that fits best. No slope when all scores are the same, and NaN when all answers are."""
    if not len(y) or y.min() == y.max():
        return np.nan, np.nan
    if score.min() == score.max():
        return float(logit(y.mean())), 0.0
    middle, wide = score.mean(), score.std()
    z = (score - middle) / wide
    now = np.array([logit(y.mean()), 0.0])
    for _ in range(30):
        said = now[0] + now[1] * z
        p = expit(said)
        w = p * (1 - p)
        cross = (w * z).sum()
        step = np.linalg.lstsq([[w.sum(), cross], [cross, (w * z * z).sum()]], [(y - p).sum(), ((y - p) * z).sum()], rcond=None)[0]  # has an answer also when the score parts the two kinds fully
        loss = (np.logaddexp(0, said) - y * said).sum()
        while (np.logaddexp(0, said + step[0] + step[1] * z) - y * (said + step[0] + step[1] * z)).sum() > loss + 1e-9 * abs(loss):
            step = step / 2
        now = now + step
        if np.abs(step).max() < 1e-9:
            break
    return float(now[0] - now[1] * middle / wide), float(now[1] / wide)


def calibrated(score, clean, year, first):
    """The chance of each row. The year `first`, and a year whose past holds only one answer, keep the raw score. No chance before `first` or where there is no score."""
    score, clean, year = np.asarray(score, float), np.asarray(clean, float), np.asarray(year)
    need(not np.isinf(score).any(), "SCORE_WITHOUT_END")
    told, out = np.isfinite(score) & (year >= first), np.full(len(score), np.nan)
    for y in np.unique(year[told]):
        now, past = told & (year == y), told & (year < y) & (year >= y - BACK)
        a, b = line(score[past], clean[past])
        out[now] = expit(score[now] if np.isnan(a) else a + b * score[now])
    return out


def shifted(size_q, log_size, year):
    """Each quantile of the log of the size, moved by that quantile of its own misses in the up to three years before. The first year stays as it is."""
    size_q, log_size, year = np.asarray(size_q, float), np.asarray(log_size, float), np.asarray(year)
    told, out = np.isfinite(size_q).all(1), np.full(size_q.shape, np.nan)
    for y in np.unique(year[told]):
        now, past = told & (year == y), told & (year < y) & (year >= y - BACK) & np.isfinite(log_size)
        out[now] = size_q[now] + ([np.quantile(log_size[past] - size_q[past, k], q) for k, q in enumerate(QUANTILES)] if past.any() else 0.0)
    return out


# One sample


def auc(score, y, weight=None):
    """Chance that a clean row has a higher score than another, each row counting `weight`. Ties count half. NaN when one of the two is missing."""
    score, y = np.asarray(score, float), np.asarray(y, float)
    need(not np.isnan(score).any(), "NO_SCORE")  # a row with no forecast would stand over all others
    weight = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    _, k = np.unique(score, return_inverse=True)
    yes, no = np.bincount(k, weight * y), np.bincount(k, weight * (1 - y))
    pairs = yes.sum() * no.sum()
    return float((yes * (np.cumsum(no) - no / 2)).sum() / pairs) if pairs > 0 else np.nan


def _places(chance):
    """For every different chance, from the highest: how many rows are over it and how many have it. And which of them each row has."""
    _, k, many = np.unique(-chance, return_inverse=True, return_counts=True)
    return np.cumsum(many) - many, many, k


def top(chance, share, epoch=None):
    """How much of each row is in the top `share` of its epoch, or of all when no epoch is given. 1 over the limit, 0 under it, and rows that tie at the
    limit share what is left. 0 with no chance."""
    chance = np.asarray(chance, float)
    epoch, out = np.zeros(len(chance)) if epoch is None else np.asarray(epoch), np.zeros(len(chance))
    for e in np.unique(epoch):
        at = np.flatnonzero((epoch == e) & np.isfinite(chance))
        over, many, k = _places(chance[at])
        out[at] = (np.clip(share * len(at) - over, 0, many) / many)[k]
    return out


def top_before(chance, year, share):
    """The same with the limit of the year before, as it could have been used: the rows over it, and of those right at it as much as had a place then.
    NaN with no year before or no chance."""
    chance, year, out = np.asarray(chance, float), np.asarray(year), np.full(len(chance), np.nan)
    told = np.isfinite(chance)
    for y in np.unique(year[told]):
        was, now = chance[told & (year == y - 1)], told & (year == y)
        if len(was):
            had = top(was, share)
            limit = was[had > 0].min()
            out[now] = np.where(chance[now] == limit, had[was == limit][0], chance[now] > limit)
    return out


def tenths(chance):
    """How much of each row is in each of ten equally large groups, the lowest chances first. Ties share the places evenly."""
    need(not np.isnan(chance).any(), "NO_SCORE")
    over, many, k = _places(np.asarray(chance, float))
    limits = len(chance) * np.arange(GROUPS + 1)[:, None] / GROUPS
    return np.diff(np.clip(limits - over, 0, many) / many, axis=0)[::-1, k]


def pinball(size_q, log_size):
    """The loss of each quantile for each row."""
    miss, q = np.asarray(log_size, float)[:, None] - np.asarray(size_q, float), np.array(QUANTILES)
    return np.maximum(q * miss, (q - 1) * miss)


# Weeks drawn again


def weeks(week, epoch, draws=DRAWS, seed=SEED, block=1):
    """For each epoch: the number of each row's week, -1 in another epoch, and how many times each week stands in each draw. Draw 0 is the weeks as they were.
    `block` weeks in a row are drawn together, since calm and wild months last longer than a week."""
    week, epoch, out = np.asarray(week), np.asarray(epoch), []
    for e in range(len(EPOCHS)):
        on = epoch == e
        names, k = np.unique(week[on], return_inverse=True)
        number, n = np.full(len(week), -1), len(names)
        number[on] = k
        parts = -(-n // block)
        drawn = np.random.default_rng([seed, e]).multinomial(parts, np.full(parts, 1 / parts), draws)[:, np.arange(n) // block] if n else np.zeros((draws, 0), np.int64)
        out.append((number, np.vstack([np.ones((1, n), np.int64), drawn])))
    return out


@numba.njit(parallel=True)
def _walked(y, week, last, many, place):
    """In each draw: the AUC, and the share of clean among the first `place` rows. Rows come from the highest chance down and stand there as often as their week was drawn.
    `last`: the next chance is another."""
    out, most = np.full((len(many), 1 + place.shape[1]), np.nan), place.shape[1] - 1
    for d in numba.prange(len(many)):
        w, got = many[d], np.zeros(place.shape[1])
        yes, no, here_yes, here_no, twice = 0, 0, 0, 0, 0
        for i in range(len(y)):
            v = w[week[i]]
            here_yes += v * y[i]
            here_no += v * (1 - y[i])
            if last[i]:
                if yes + no < place[d, most] and here_yes > 0:
                    for k in range(most + 1):
                        got[k] += here_yes * min(1.0, max(0.0, (place[d, k] - yes - no) / (here_yes + here_no)))
                twice += here_no * (2 * yes + here_yes)
                yes += here_yes
                no += here_no
                here_yes, here_no = 0, 0
        if yes * no > 0:
            out[d, 0] = twice / (2.0 * yes * no)
        for k in range(most + 1):
            if place[d, k] > 0:
                out[d, 1 + k] = got[k] / place[d, k]
    return out


def walked(chance, clean, week, many):
    """(1 + draws, 1 + shares): AUC and the share of clean in each top share."""
    order = np.argsort(-chance, kind="stable")
    c, rows = chance[order], many @ np.bincount(week, minlength=many.shape[1])
    return _walked(clean[order].astype(np.int8), week[order].astype(np.int16), np.r_[c[1:] != c[:-1], np.ones(min(len(c), 1), bool)], many, rows[:, None] * np.array(SHARES))


def means(v, heavy, week, many):
    """The mean of `v` in each draw, where each row counts `heavy` times the draws of its week."""
    n = many.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return many @ np.bincount(week, heavy * v, n) / (many @ np.bincount(week, heavy, n))


def span(x):
    x = x[np.isfinite(x)]
    return tuple(float(v) for v in np.percentile(x, [50 - PERCENT / 2, 50 + PERCENT / 2])) if len(x) else (np.nan, np.nan)


# Models side by side


@dataclass(frozen=True)
class Drawn:
    """`numbers[set, epoch][name]` is (models, 1 + draws), the first the sample itself. `plain[set, epoch][model]` is what is not drawn. `enough[set, epoch]`: a SIDE may be told."""
    models: tuple
    numbers: dict
    plain: dict
    enough: dict


def sets(rows, releases):
    """Which rows each table is about. `releases` are the UTC times of the releases. All but AFTER5 are windows of 60 minutes, and REST is what none of the others but ALL60 holds."""
    time = pd.DatetimeIndex(rows.time)
    clock, ns = time.tz_convert(ZONE), time.as_unit("ns").asi8
    due = pd.DatetimeIndex(releases).as_unit("ns").asi8
    minute, hour = (clock.hour * 60 + clock.minute).to_numpy(), rows["bars"].to_numpy() == LONG
    release = hour & np.isin(ns, due)
    slots = {name: hour & (minute == at) & (~release if name.endswith("NO_RELEASE") else True) for name, at in SLOTS.items()}
    return {"ALL60": hour, "RELEASE": release, "AFTER5": ~hour & np.isin(ns - 5 * 60 * 10**9, due), **slots, "REST": hour & ~release & ~np.isin(minute, list(SLOTS.values()))}


def _asked(rows, told, sets, draws, seed, block):
    """Every set and epoch with its rows, the week of each of them, the draws, and how many rows were left out."""
    drawn = weeks(rows.week.to_numpy(), rows.epoch.to_numpy(), draws, seed, block)
    for name, on in sets.items():
        for epoch, (week, many) in zip(EPOCHS, drawn):
            whole = np.asarray(on) & (week >= 0)
            at = np.flatnonzero(whole & told)
            yield name, epoch, at, week[at], many, int(whole.sum()) - len(at)


def slopes(chance, clean, week, many):
    """SLOPE and INTERCEPT in each draw. The line of the sample is fitted in full. That of a draw is one step of the fit away from it, and two more that count how the
    loss bends. With thousands of rows the ends of an interval are within 2 percent of its width of those from whole new fits. With under a hundred they can be a tenth or more off."""
    x, n = logit(np.clip(chance, EDGE, 1 - EDGE)), many.shape[1]
    middle = x.mean() if len(x) else 0.0
    x = x - middle
    a, b = line(x, clean)
    p = expit(a + b * x)
    w, miss = p * (1 - p), clean - p
    flat, cross, steep, up, turn = (many @ np.bincount(week, v, n) for v in (w, w * x, w * x * x, miss, miss * x))
    bend = [many @ np.bincount(week, w * (0.5 - p) * x**k, n) for k in range(4)]
    da, db = np.zeros(len(many)), np.zeros(len(many))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        area = flat * steep - cross**2
        for _ in range(3):
            one, two = (v - bend[k] * da**2 - 2 * bend[k + 1] * da * db - bend[k + 2] * db**2 for k, v in enumerate((up, turn)))
            da, db = (steep * one - cross * two) / area, (flat * two - cross * one) / area
        slope, height = b + db, a + da
        slope[0], height[0] = b, a
        return dict(slope=slope, intercept=height - slope * middle)


def judged(rows, chance, sets, draws=DRAWS, seed=SEED, block=1):
    """Every number of every model in every set and epoch, in the sample and in each draw. `chance` is a dict of one array per model."""
    models, p = tuple(chance), np.stack([np.asarray(c, float) for c in chance.values()])
    told, clean, year = np.isfinite(p).all(0), rows["clean"].to_numpy(float), rows["year"].to_numpy()
    need(((p[:, told] >= 0) & (p[:, told] <= 1)).all(), "NOT_A_CHANCE")
    q = np.clip(p, EDGE, 1 - EDGE)
    brier, logloss, live = (p - clean) ** 2, -np.log(np.where(clean > 0, q, 1 - q)), {}
    for name, on in sets.items():
        on = np.flatnonzero(np.asarray(on) & told)
        live[name] = on, np.array([[top_before(c[on], year[on], s) for s in SHARES] for c in p])
    numbers, plain, enough = {}, {}, {}
    for name, epoch, at, week, many, lacking in _asked(rows, told, sets, draws, seed, block):
        y, one, real = clean[at], np.ones(len(at)), many.astype(float)
        walk = np.stack([walked(c[at], y, week, many) for c in p])
        used = live[name][1][:, :, np.searchsorted(live[name][0], at)]
        known = np.isfinite(used)
        used = np.where(known, used, 0.0)
        later = means(y, known[0, 0].astype(float), week, real)  # the base rate of the years that have one before them: LIVE is about no others
        base = np.broadcast_to(means(y, one, week, real), walk.shape[:2])
        v = dict(auc=walk[:, :, 0], base=base)
        v |= {n: np.stack([means(x[at], one, week, real) for x in of]) for n, of in (("brier", brier), ("logloss", logloss), ("mean", p))}
        word = [slopes(c[at], y, week, real) for c in p]
        v |= {n: np.stack([w[n] for w in word]) for n in ("slope", "intercept")}
        clock = v["brier"][models.index(CLOCK)] if CLOCK in models else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            v |= dict(gap=v["mean"] - base, skill=1 - v["brier"] / (base * (1 - base)), skill_clock=1 - v["brier"] / clock)
            for k, s in enumerate(SHARES):
                n = f"{100 * s:.0f}"
                v |= {f"top{n}": walk[:, :, 1 + k], f"lift{n}": walk[:, :, 1 + k] / base, f"live{n}": np.stack([means(y, u[k], week, real) for u in used])}
                v |= {f"live_lift{n}": v[f"live{n}"] / later, f"called{n}": np.stack([means(u[k], w[k].astype(float), week, real) for u, w in zip(used, known)])}
        held = [len(np.unique(week[y == a])) for a in (1, 0)]
        numbers[name, epoch], enough[name, epoch] = v, min(held) >= LEAST
        plain[name, epoch] = {m: dict(rows=len(at), lacking=lacking, clean=int(y.sum()), clean_weeks=held[0], ece=float(np.abs(tenths(c[at]) @ (c[at] - y)).sum() / max(len(at), 1))) for m, c in zip(models, p)}
    return Drawn(models, numbers, plain, enough)


def sized(rows, sizes, sets, draws=DRAWS, seed=SEED, block=1):
    """The same for the size. `sizes` is a dict of (rows, 3) quantiles of the log of the size. PINBALL is the mean loss of the three, UNDER the share of the
    sizes under each. A window that never moved is left out."""
    size = rows["size"].to_numpy(float)
    log_size = np.log(np.where(size > 0, size, np.nan))
    models, q = tuple(sizes), np.stack([np.asarray(s, float) for s in sizes.values()])
    told = np.isfinite(q).all((0, 2)) & np.isfinite(log_size)
    loss, numbers, plain, enough = [pinball(s, log_size) for s in q], {}, {}, {}
    for name, epoch, at, week, many, lacking in _asked(rows, told, sets, draws, seed, block):
        one, real = np.ones(len(at)), many.astype(float)
        v = {"pinball": np.stack([means(x[at].mean(1), one, week, real) for x in loss])}
        with np.errstate(invalid="ignore", divide="ignore"):
            v["skill_clock"] = 1 - v["pinball"] / (v["pinball"][models.index(CLOCK)] if CLOCK in models else np.nan)
        for k, level in enumerate(QUANTILES):
            n = f"{100 * level:.0f}"
            v[f"pinball{n}"] = np.stack([means(x[at, k], one, week, real) for x in loss])
            v[f"under{n}"] = np.stack([means((log_size[at] < s[at, k]).astype(float), one, week, real) for s in q])
        numbers[name, epoch], enough[name, epoch] = v, len(np.unique(week)) >= LEAST
        plain[name, epoch] = {m: dict(rows=len(at), lacking=lacking) for m in models}
    return Drawn(models, numbers, plain, enough)


def page(drawn):
    """One line per set, epoch and model: what is not drawn, then every number with its interval in `_low` and `_high`."""
    out = []
    for (name, epoch), v in drawn.numbers.items():
        for i, m in enumerate(drawn.models):
            row = dict(set=name, epoch=epoch, model=m, **drawn.plain[name, epoch][m])
            for n, x in v.items():
                row[n], (row[f"{n}_low"], row[f"{n}_high"]) = float(x[i, 0]), span(x[i, 1:])
            out.append(row)
    return pd.DataFrame(out)


def against(one, two, drawn):
    """`one` held against `two`: one line per set, epoch and number, and the verdict of the set on each of its lines."""
    i, j, out = drawn.models.index(one), drawn.models.index(two), []
    for (name, epoch), v in drawn.numbers.items():
        for n in (k for k in BETTER if k in v):
            gap = BETTER[n] * (v[n][i] - v[n][j])
            low, high = span(gap[1:])
            side = (int(low > 0) - int(high < 0)) * int(drawn.enough[name, epoch])
            out.append(dict(one=one, two=two, set=name, epoch=epoch, number=n, value=float(v[n][i, 0]), other=float(v[n][j, 0]), gap=float(gap[0]), low=low, high=high, side=side))
    t = pd.DataFrame(out)
    side = t[t.number.isin(DECIDES) & t.epoch.isin(EPOCHS[1:])].groupby("set").side.agg(["min", "max"])
    verdict = pd.Series(np.select([side["min"] == 1, side["max"] == -1], [LIFT, WORSE], 0), side.index)
    return t.assign(verdict=t.set.map(verdict))


def reliability(rows, chance, sets, draws=DRAWS, seed=SEED, block=1):
    """Ten equally large groups of each model, set and epoch, the lowest chances first: what was promised and what was seen."""
    p, out = {m: np.asarray(c, float) for m, c in chance.items()}, []
    for name, epoch, at, week, many, _ in _asked(rows, np.isfinite(list(p.values())).all(0), sets, draws, seed, block):
        y, real = rows["clean"].to_numpy(float)[at], many.astype(float)
        for m, c in p.items() if len(at) else ():
            for g, part in enumerate(tenths(c[at])):
                seen = means(y, part, week, real)
                low, high = span(seen[1:])
                out.append(dict(set=name, epoch=epoch, model=m, group=g + 1, rows=float(part.sum()), promised=float(part @ c[at] / part.sum()), seen=float(seen[0]), seen_low=low, seen_high=high))
    return pd.DataFrame(out)


# What the top is made of


def makeup(chance, rows, share):
    """Of the top `share` of each epoch, and of all its rows: how many are CLEAN, went far but also NEAR or more the other way (BOTH_WAYS), went NEAR or more both ways and
    never far (CHOP), or were QUIET. `chance` is of the same lines as `rows`."""
    clean, far, back, epoch, out = rows["clean"].to_numpy() > 0, rows["dominant"].to_numpy() >= FAR, rows["opposite"].to_numpy() >= NEAR, rows["epoch"].to_numpy(), []
    told = np.isfinite(np.asarray(chance, float)).astype(float)
    for part, weight in (("TOP", top(chance, share, epoch)), ("ALL", told)):
        for e, name in enumerate(EPOCHS):
            w = weight * (epoch == e)
            many = w.sum()
            shares = {k: float(w @ v / many) if many else np.nan for k, v in (("CLEAN", clean), ("BOTH_WAYS", far & ~clean), ("CHOP", ~far & back), ("QUIET", ~far & ~back))}
            out.append(dict(part=part, epoch=name, rows=float(many), **shares))
    return pd.DataFrame(out)


def inside_large(rows, chance, draws=DRAWS, seed=SEED):
    """AUC for CLEAN among the hours that did go far one way. Which they are is known only afterwards: this asks if a model knows clean from whipsaw, or only large from small."""
    t = page(judged(rows, chance, {"INSIDE_LARGE": (rows["bars"].to_numpy() == LONG) & (rows["dominant"].to_numpy() >= FAR)}, draws, seed))
    return t[["epoch", "model", "rows", "clean", "base", "auc", "auc_low", "auc_high"]]


def by_year(rows, chance):
    """Each calendar year by itself, with no interval: years that are wrong in opposite ways hide each other in an epoch."""
    year, clean, out = rows["year"].to_numpy(), rows["clean"].to_numpy(float), []
    for y in np.unique(year[rows["epoch"].to_numpy() >= 0]):
        for m, c in chance.items():
            at = np.flatnonzero((year == y) & np.isfinite(c))
            p = np.clip(c[at], EDGE, 1 - EDGE)
            out.append(dict(year=int(y), model=m, rows=len(at), promised=float(c[at].mean()), seen=float(clean[at].mean()), slope=line(logit(p), clean[at])[1], auc=auc(c[at], clean[at])))
    return pd.DataFrame(out)


def against_coin(weight, clean, coin_share, week, epoch, draws=DRAWS, seed=SEED, block=1, every=None):
    """CLEAN seen minus what a coin gives with bars of the same size, over rows that count `weight` (from `top`), which stays as it is in every draw.
    BEYOND: that gap minus the gap of `every` row. Gold as a whole may be cleaner than the coin with no model to choose the hours, so a model that knows clean hours has both over zero."""
    weight, clean, coin_share = (np.asarray(v, float) for v in (weight, clean, coin_share))
    every, out = np.ones(len(clean)) if every is None else np.asarray(every, float), []
    for name, (number, many) in zip(EPOCHS, weeks(week, epoch, draws, seed, block)):
        at = np.flatnonzero((number >= 0) & (weight > 0))
        seen, coin = (means(v[at], weight[at], number[at], many) for v in (clean, coin_share))
        (low, high), enough = span((seen - coin)[1:]), len(np.unique(number[at][clean[at] > 0])) >= LEAST
        all_ = np.flatnonzero((number >= 0) & (every > 0))
        beyond = seen - coin - means((clean - coin_share)[all_], every[all_], number[all_], many)
        more, told = span(beyond[1:]), lambda a, b: (int(a > 0) - int(b < 0)) * int(enough)
        out.append(dict(epoch=name, rows=float(weight[at].sum()), seen=float(seen[0]), coin=float(coin[0]), gap=float(seen[0] - coin[0]), low=low, high=high, side=told(low, high),
                        beyond=float(beyond[0]), beyond_low=more[0], beyond_high=more[1], beyond_side=told(*more)))
    return pd.DataFrame(out)


def in_price(rows, chance, draws=DRAWS, seed=SEED, block=1):
    """How far the price went in the top rows of each model, in hundredths of a percent of the price (BPS) and in H1 ATR, how the H1 ATR stood against its mean of 20 days (RULER),
    and how far the price went in that mean (STEADY).
    CLEAN asks for a move that is large against the last hours. A model can find it in hours after a calm stretch, where the same move in price counts for more. GAP: minus the same of CLOCK."""
    epoch, out = rows["epoch"].to_numpy(), []
    what = {"bps": 1e4 * rows["reach"].to_numpy(float), "size": rows["size"].to_numpy(float), "ruler": rows["ruler"].to_numpy(float), "steady": (rows["size"] * rows["ruler"]).to_numpy(float)}
    drawn = weeks(rows.week.to_numpy(), epoch, draws, seed, block)
    for share in (*SHARES, 1.0):
        weight = {m: top(c, share, epoch) for m, c in chance.items()}
        for e, (name, (week, many)) in enumerate(zip(EPOCHS, drawn)):
            at = np.flatnonzero(epoch == e)
            mean = {m: {k: means(v[at], w[at], week[at], many) for k, v in what.items()} for m, w in weight.items()}
            for m, v in mean.items():
                line = dict(epoch=name, model=m, share=share, **{k: float(x[0]) for k, x in v.items()})
                for k in ("bps", "steady"):
                    gap = v[k] - mean[CLOCK][k]
                    line |= {f"{k}_gap": float(gap[0]), **dict(zip((f"{k}_gap_low", f"{k}_gap_high"), span(gap[1:])))}
                out.append(line)
    return pd.DataFrame(out)
