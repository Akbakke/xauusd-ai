"""The question of gx1.models.clean_expansion on a steady ruler: how far is far is the mean H1 ATR of the last 20 trading days, not the H1 ATR of now. A calm hour no longer makes a small move large.

RULER     mean of the H1 ATR over the last 5520 bars that had closed at T. `size`, `dominant`, `opposite` and `clean` of gx1.labels.clean_expansion are in it, and so is the coin
FIELDS    those of gx1.features.unrest_v1 without the other markets, and no HMM. What they hold in the H1 ATR of now, r5 to r240 and slot_reach, is turned into the ruler.
          h1_vs_20d says how wild it is now against the ruler
TREES     clock, calendar and unrest. CLOCK: clock and calendar. TABLE: no learning library. All three as in clean_expansion, with the same folds and settings
RULE      no learning library either: a line, bent once, through what TABLE says, how far gold went in the last 15 and 60 minutes, how far it used to go at this time of the day, and h1_vs_20d.
          What TABLE says of a start that RULE learns from is counted without that fifth of the learning years, so RULE never sees an answer inside TABLE
RELEASES  the chance of a window with a release in it or five minutes before it is moved up or down for each kind of release, by how far the same model missed on that kind in the
          test years before. Few cases move it little: a move is held to 0 as if it came from a spread of 1 for AT, AFTER and BEFORE, and 0.5 for each kind within them, in log odds
"""

import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from gx1.data import need, outside
from gx1.features import unrest_v1
from gx1.gbdt import data
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees

SETS = {"CLOCK": ("CLOCK", "CALENDAR"), "TREES": ("CLOCK", "CALENDAR", "VOLATILITY")}
NO_MARKETS = dict.fromkeys(unrest_v1.MARKETS, pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
IN_ATR = (*(f"r{n}" for n in unrest_v1.RANGES), "slot_reach")
RULED = ("r15", "r60", "slot_reach", "h1_vs_20d")  # what RULE sees besides TABLE, the first three as logs
PARTS = 5  # pieces of the learning years that TABLE is counted without, one at a time, when RULE learns to trust it
PHASES, OF_PHASE, OF_KIND = ("AT", "AFTER", "BEFORE"), 1.0, 0.5
EDGE = 1e-6


def ruler(atr):
    return pd.Series(np.asarray(atr, float)).rolling(unrest_v1.USUAL, min_periods=unrest_v1.USUAL // 2).mean().to_numpy()


def ready(end):
    """Everything the models learn from and are asked about, from prices before `end`. `atr` is the ruler here, and there are no hours for a HMM."""
    return made(data.load(end, trees.SINCE))


def made(bars, **given):
    """The same from any bars. `plans` and `vix` are read when they are not given."""
    atr = data.atr(bars)
    wide = ruler(atr)
    rows = label.rows(bars, wide)
    return trees.Ready(bars, wide, rows, fields(bars, atr, rows, **given), None)


def fields(bars, atr, rows, **given):
    x = unrest_v1.fields(bars, atr, rows, markets=NO_MARKETS, **given)[trees.names(SETS["TREES"])]
    over = np.exp(x.h1_vs_20d)
    return x.assign(**{k: x[k] * over for k in IN_ATR})


# What is learned


def fitted(z, y, offset=0.0, hold=1e-3):
    """Weights of a logistic regression that starts from `offset`, each held to 0 with the strength `hold`, one over its variance."""
    hold, w = np.broadcast_to(hold, z.shape[1]).astype(float), np.zeros(z.shape[1])
    lost = lambda w: (np.logaddexp(0, offset + z @ w) - y * (offset + z @ w)).sum() + (hold * w * w).sum() / 2  # noqa: E731
    for _ in range(100):
        p = expit(offset + z @ w)
        step = np.linalg.solve((z.T * (p * (1 - p))) @ z + np.diag(hold), z.T @ (y - p) - hold * w)
        while lost(w + step) > lost(w) + 1e-9 * abs(lost(w)):
            step = step / 2
        w = w + step
        if np.abs(step).max() < 1e-9:
            return w
    need(False, "NO_ANSWER_FOUND")


def unseen(odds, cell, due, clean, learn):
    """`odds`, but what TABLE says of each start in `learn` is counted without the piece of the learning years it lies in."""
    out = odds.copy()
    for part in np.array_split(learn, PARTS):
        out[part] = trees.table(cell, due, clean, np.setdiff1d(learn, part), part)
    return out


def rule(odds, x, clean, learn, asked):
    """Log odds of RULE for the starts in `asked`. `odds` is what TABLE says of every start. Every scale is measured on `learn`, and a number that is missing counts as the usual one."""
    v = five(odds, x)
    z = bent(v, *scale(v[learn]))
    return z[asked] @ fitted(z[learn], clean[learn])


def five(odds, x):
    """The numbers RULE sees."""
    return np.c_[odds, np.log(np.maximum(x[list(RULED[:3])].to_numpy(float), 1e-3)), x[RULED[3]].to_numpy(float)]


def scale(v):
    return np.nanmean(v, 0), np.nanstd(v, 0)


def bent(v, middle, wide):
    """What RULE gives a weight: one, each number on its scale, and its square."""
    z = np.nan_to_num((v - middle) / wide).clip(-5, 5)
    return np.c_[np.ones(len(z)), z, z**2]


def one_fold(year):
    """Every forecast for one test year. It sees what `shared` gave."""
    began = time.time()
    rows, x, columns, cell, due, ruled, how = (trees._SHARED[k] for k in ("rows", "x", "columns", "cell", "due", "ruled", "how"))
    fold, = trees.folds(rows, [year])
    clean, size = rows.clean.to_numpy(float), np.log(np.maximum(rows["size"].to_numpy(float), trees.SMALLEST))
    odds = trees.table(cell, due, clean, fold.learn, np.arange(len(rows)))
    scores, sizes = {"TABLE": odds[fold.test], "RULE": rule(unseen(odds, cell, due, clean, fold.learn), ruled, clean, fold.learn, fold.test)}, {}
    note = dict(year=year, rows={k: len(getattr(fold, k)) for k in ("fit", "stop", "learn", "test")}, trees={}, size_trees={})
    for name, groups in SETS.items():
        own = [columns.index(n) for n in trees.names(groups)]
        see = lambda part, k, own=own: x[np.ix_(part, own)]  # noqa: E731
        told, note["trees"][name], gain = trees.grown(see, clean, fold, [dict(how, seed=s) for s in trees.SEEDS])
        scores[name] = told.mean(0)
        told, note["size_trees"][name], _ = trees.grown(see, size, fold, [dict(how, objective="quantile", metric="quantile", alpha=q, seed=trees.SEEDS[0]) for q in trees.QUANTILES])
        sizes[name] = told.T
    note["strongest"] = {n: round(float(v), 4) for n, v in pd.Series(gain / gain.sum(), trees.names(groups)).sort_values(ascending=False, kind="stable")[:15].items()}
    return fold.test, scores, sizes, dict(note, seconds=round(time.time() - began, 1))


def shared(rows, x):
    """What every process needs, and no more."""
    need(list(x.columns) == trees.names(SETS["TREES"]) and len(x) == len(rows), "FIELDS_DIFFER")
    cell, due = trees.cells(rows, x)
    return dict(rows=rows[["time", "end", "clean", "size"]], x=np.ascontiguousarray(x.to_numpy(np.float32)), columns=list(x.columns), cell=cell, due=due, ruled=x[list(RULED)], how=trees.HOW)


# Releases


def kinds(rows, x):
    """Which releases each start has to do with: one column for each of PHASES, then one for each phase and kind.
    AT: due at T itself. AFTER: came five minutes before T. BEFORE: due later in the window."""
    to, since = (x[[f"{way}_{k}" for k in outside.EVENTS]].to_numpy() for way in ("to", "since"))
    each = [to == 0, since == 5, (to > 0) & (to < 5 * rows["bars"].to_numpy()[:, None])]
    return np.c_[np.stack([v.any(1) for v in each], 1), np.concatenate(each, 1)].astype(float)


def released(chance, clean, year, kind, first):
    """The chance of each row, moved for the releases it has to do with. Learned on the test years after `first` and before its own. Up to the year after `first` nothing is moved."""
    chance, clean, year = np.asarray(chance, float), np.asarray(clean, float), np.asarray(year)
    told, near, out = np.isfinite(chance), kind.any(1), chance.copy()
    odds = logit(np.clip(chance, EDGE, 1 - EDGE))
    hold = 1 / np.r_[np.full(len(PHASES), OF_PHASE), np.full(kind.shape[1] - len(PHASES), OF_KIND)] ** 2
    for y in np.unique(year[told]):
        past, now = (told & near & on for on in ((year > first) & (year < y), year == y))
        if past.any() and now.any():
            out[now] = expit(odds[now] + kind[now] @ fitted(kind[past], clean[past], odds[past], hold))
    return out
