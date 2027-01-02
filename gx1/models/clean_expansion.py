"""The chance of a large and clean move in gold within the hour, from trees. Each year is told by models that learned only from the years before it.

`rows` are the starts of gx1.labels.clean_expansion, `x` the fields of gx1.features.unrest_v1, and `hours` what the HMM of gx1.models.regime_hmm learns from. Size only, never a direction.

FOLD     test: every start in one calendar year, UTC. learn: every window that ended GAP or more before that year. stop: the last 12 months of learn, or its last quarter in time when learn
         spans less than 36 months. fit: every window that ended GAP or more before the first start of stop
SETS     which groups of fields a model sees. CLOCK knows the clock and the release calendar and nothing of the market: it is what the others are held against.
         MEMORY also knows how often it was clean at the same time of the day in the last weeks: what the others win over it is more than a fresher clock
TREES    learned on fit until PATIENCE more trees had not helped on stop, then learned again on learn with that number of trees. A forecast is the mean log odds of three seeds
         over the same data. Above 200,000 rows the bins are measured on a sample, drawn once with the first seed
REGIME   the HMM learns too, so its fields are made anew in every fold: from the hours until the end of fit when the number of trees is found, and until the end of learn for the forecast
TABLE    no learning library: how often the move was clean at the same half-hour of the New York clock with no release near, or with the same releases equally many minutes away: due in
         the window, or five minutes ago. Few cases are drawn towards the share of all starts, or of all starts with a release
SIZE     the same trees asked how large: the log of the size that half, a quarter and a tenth of the windows pass

Everything here is raw. The chances are put right in the score, with forecasts from the years before.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
import os
import time
from typing import NamedTuple

import lightgbm
import numpy as np
import pandas as pd
from scipy.special import logit

from gx1.data import need, outside
from gx1.features import unrest_v1
from gx1.gbdt import data
from gx1.labels import clean_expansion as label
from gx1.models import regime_hmm

GAP = pd.Timedelta("5D")
FIRST, LAST = 2010, 2026  # test years
SINCE = "2009-06-01"  # the first bar anything here learns from
GROUPS = dict(unrest_v1.GROUPS, REGIME=regime_hmm.NAMES)
SETS = {"CLOCK": ("CLOCK", "CALENDAR"), "MEMORY": ("CLOCK", "CALENDAR", "slot_clean"), "HMM": ("CLOCK", "CALENDAR", "REGIME"), "VOL": ("CLOCK", "CALENDAR", "VOLATILITY"), "NO_HMM": ("CLOCK", "CALENDAR", "VOLATILITY", "CROSS"),
        "NO_CROSS": ("CLOCK", "CALENDAR", "VOLATILITY", "REGIME"), "FULL": ("CLOCK", "CALENDAR", "VOLATILITY", "CROSS", "REGIME")}  # REGIME stands last: its fields come after those of `x`
HOW = dict(objective="binary", metric="binary_logloss", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, max_bin=127,
           deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1)
LEAST, MOST, PATIENCE = 20, 1500, 60  # trees
SEEDS = (1, 2, 3)
SIZED, QUANTILES = ("CLOCK", "FULL"), (0.5, 0.75, 0.9)
SMALLEST = 0.01  # H1 ATR. A window where the price stood still has no log
SLOT_ROWS, RELEASE_ROWS = 50, 20  # how many starts of the usual share are added to each line of TABLE
SURE = 1e-3  # TABLE never says less than this, or more than one minus this
ALONE = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"), "1")
_SHARED = {}


class Ready(NamedTuple):
    bars: pd.DataFrame
    atr: np.ndarray
    rows: pd.DataFrame
    x: pd.DataFrame
    hours: pd.DataFrame


def ready(end):
    """Everything the models learn from and are asked about, from prices before `end`."""
    bars = data.load(end, SINCE)
    atr = data.atr(bars)
    rows = label.rows(bars, atr)
    return Ready(bars, atr, rows, unrest_v1.fields(bars, atr, rows), unrest_v1.hours(bars))


def names(groups):
    """The fields of some groups, in order. A name that is no group is a field."""
    return [n for g in groups for n in GROUPS.get(g, (g,))]


@dataclass(frozen=True)
class Fold:
    year: int
    fit: np.ndarray
    stop: np.ndarray
    learn: np.ndarray
    test: np.ndarray


def folds(rows, years):
    """One Fold for each test year, as row numbers."""
    return [fold(rows, pd.Timestamp(year=year, month=1, day=1, tz="UTC")) for year in years]


def fold(rows, first, asked=True):
    """The Fold of the year that begins at `first`. It may begin on any day when nothing of it is `asked`: then there is no test, and the models are to be kept for later."""
    begins, ends, name, last = pd.DatetimeIndex(rows.time), pd.DatetimeIndex(rows.end), first.year, first - GAP
    learn, test = ends <= last, (begins >= first) & (begins < first + pd.DateOffset(years=1)) & asked
    need(learn.any() and (test.any() or not asked), f"EMPTY_YEAR {name}")
    oldest = begins[learn].min()
    stop = learn & (begins >= (last - pd.DateOffset(months=12) if oldest + pd.DateOffset(months=36) <= last else last - (last - oldest) / 4))
    need(stop.any(), f"NOTHING_TO_STOP_ON {name}")
    fit = ends <= begins[stop].min() - GAP
    need(fit.any(), f"NOTHING_TO_FIT {name}")
    return Fold(name, *map(np.flatnonzero, (fit, stop, learn, test)))


def cells(rows, x):
    """Which line of TABLE each start belongs to, and whether a release is due in its window or came five minutes before it."""
    of, due = lines(rows, x)
    return of.groupby(list(of), sort=False).ngroup().to_numpy(), due


def lines(rows, x):
    """The same, each line by what it stands for: bars in the window, half-hour or -1 with a release, and the minutes to each kind, -5 when it came five minutes ago and -1 when it is not near."""
    waits, been = (x[[f"{way}_{k}" for k in outside.EVENTS]].to_numpy() for way in ("to", "since"))
    waits = np.where(waits < x.offset.to_numpy()[:, None], waits, np.where(been == 5, -5, -1))
    due = (waits != -1).any(1)
    return pd.DataFrame(np.c_[rows.bars, np.where(due, -1, x.ny_minute // 30), waits]), due


def table(cell, due, clean, learn, asked):
    """Log odds of TABLE for the starts in `asked`, counted in `learn`."""
    often, good = (np.bincount(cell[learn], w, cell.max() + 1)[cell[asked]] for w in (None, clean[learn]))
    return drawn(often, good, due[asked], *shares(clean[learn], due[learn]))


def shares(clean, due):
    """The share of clean among all starts, and among those with a release."""
    return clean.mean(), clean[due].mean() if due.any() else clean.mean()


def drawn(often, good, due, usual, release):
    """Log odds of a line that was seen `often` times and was clean `good` of them, drawn towards the usual share."""
    extra, towards = np.where(due, RELEASE_ROWS, SLOT_ROWS), np.where(due, release, usual)
    return logit(np.clip((good + extra * towards) / (often + extra), SURE, 1 - SURE))


def grown(see, y, fold, hows):
    """One model for each of `hows`: raw forecasts of the test rows, how many trees, and how much each field took off the loss."""
    models, trees = learned(see, y, fold, hows)
    test = see(fold.test, 1)
    return np.array([m.predict(test, raw_score=True, num_threads=1) for m in models]), trees, np.sum([m.feature_importance("gain") for m in models], 0)


def learned(see, y, fold, hows):
    """One model for each of `hows`, which differ in seed or question only, and how many trees each has.

    `see` gives the fields of a part, with the HMM as it was learned until the end of `fit` (0) or of `learn` (1)."""
    fit, learn = (lightgbm.Dataset(see(part, k), y[part], params=hows[0]) for k, part in enumerate((fold.fit, fold.learn)))
    stop, models, trees = lightgbm.Dataset(see(fold.stop, 0), y[fold.stop], reference=fit, params=hows[0]), [], []
    for how in hows:
        first = lightgbm.train(how, fit, MOST, valid_sets=[stop], callbacks=[lightgbm.early_stopping(PATIENCE, verbose=False)])
        trees.append(max(LEAST, first.best_iteration))
        models.append(lightgbm.train(how, learn, trees[-1]))
    return models, trees


def one_fold(year):
    """Every forecast for one test year. It sees what `_hold` was given."""
    began = time.time()
    rows, x, columns, hours, cell, due, how = (_SHARED[k] for k in ("rows", "x", "columns", "hours", "cell", "due", "how"))
    fold, = folds(rows, [year])
    clean, size = rows.clean.to_numpy(float), np.log(np.maximum(rows["size"].to_numpy(float), SMALLEST))
    regime = [regime_hmm.fields(hours, rows.end.iloc[part].max(), rows.time).to_numpy(np.float32) for part in (fold.fit, fold.learn)]

    def see(groups):
        own = [columns.index(n) for n in names(groups) if n in columns]
        return lambda part, k: np.concatenate([x[np.ix_(part, own)], *([regime[k][part]] if "REGIME" in groups else [])], axis=1)

    scores = {"TABLE": table(cell, due, clean, fold.learn, fold.test)}
    sizes, note = {}, dict(year=year, rows={k: len(getattr(fold, k)) for k in ("fit", "stop", "learn", "test")}, trees={}, size_trees={})
    for name, groups in SETS.items():
        told, note["trees"][name], gain = grown(see(groups), clean, fold, [dict(how, seed=s) for s in SEEDS])
        scores[name] = told.mean(0)
        if name in SIZED:
            told, note["size_trees"][name], _ = grown(see(groups), size, fold, [dict(how, objective="quantile", metric="quantile", alpha=q, seed=SEEDS[0]) for q in QUANTILES])
            sizes[name] = told.T
        if name == "FULL":
            share = pd.Series(gain / gain.sum(), names(groups))
            note["groups"] = {g: round(float(share[list(GROUPS[g])].sum()), 4) for g in groups}
            note["strongest"] = {n: round(float(v), 4) for n, v in share.sort_values(ascending=False, kind="stable")[:15].items()}
    return fold.test, scores, sizes, dict(note, seconds=round(time.time() - began, 1))


def _hold(what):
    _SHARED.update(what)


def shared(rows, x, hours):
    """What every process needs, and no more."""
    need(sorted(x.columns) == sorted(names(g for g in GROUPS if g != "REGIME")) and len(x) == len(rows), "FIELDS_DIFFER")
    cell, due = cells(rows, x)
    return dict(rows=rows[["time", "end", "clean", "size"]], x=np.ascontiguousarray(x.to_numpy(np.float32)), columns=list(x.columns), hours=hours, cell=cell, due=due, how=HOW)


def walk(rows, x, hours, years=range(FIRST, LAST + 1), processes=7, job=None, what=None):
    """Forecasts for every start in `years`: {model: log odds}, {model: three quantiles of log size}, and a note for each year. NaN for starts in no test year.
    Another study may bring its own `job` for one year, and `what` it needs."""
    began, before = time.time(), dict(os.environ)
    scores, sizes, notes = {}, {}, []
    os.environ.update(ALONE)  # read by each process when it starts. The guarded runner allows 64 threads to all of them together
    try:
        with ProcessPoolExecutor(processes, get_context("spawn"), _hold, (shared(rows, x, hours) if what is None else what,)) as pool:
            for test, told, large, note in pool.map(job or one_fold, sorted(years, reverse=True)):  # the longest first
                for whole, part in ((scores, told), (sizes, large)):
                    for name, v in part.items():
                        if name not in whole:
                            whole[name] = np.full((len(rows), *v.shape[1:]), np.nan, np.float32)
                        whole[name][test] = v
                notes.append(note)
                print("trees", note["year"], "done after", round(time.time() - began), "seconds", flush=True)
    finally:
        os.environ.clear()
        os.environ.update(before)
    return scores, sizes, notes[::-1]
