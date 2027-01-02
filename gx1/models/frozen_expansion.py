"""The models of steady_expansion, learned once and kept, to be asked about times that are still to come. Size only, never a direction.

KEPT     everything that is needed to answer without the prices it was learned from: how often each line of TABLE was clean, the scales and weights of RULE, and the trees of CLOCK and TREES as text.
         The networks are kept by gx1.audit.expansion_tcn_v1.keep, one file for each seed
LEARNED  as one fold of the yearly walk, with the same settings: on every window that ended five days or more before the day `first`. What the walk said of a year is what the models kept on its
         first day say of it
TOLD     raw log odds of clean, and the quantiles of log(size). They are put right by whoever asks
"""

from concurrent.futures import ThreadPoolExecutor

import lightgbm
import numpy as np

from gx1.data import need
from gx1.models import clean_expansion as trees, steady_expansion as steady

KINDS = ("clean", "size")


def learn(ready, first):
    """KEPT, as plain numbers and text."""
    rows, x = ready.rows, ready.x
    fold = trees.fold(rows, first, asked=False)
    clean, size = rows.clean.to_numpy(float), np.log(np.maximum(rows["size"].to_numpy(float), trees.SMALLEST))
    shared = steady.shared(rows, x)
    cell, due, values, columns = (shared[k] for k in ("cell", "due", "x", "columns"))
    of = trees.lines(rows, x)[0].iloc[fold.learn].astype(int)
    many = of.assign(clean=clean[fold.learn]).groupby(list(of)).clean.agg(["size", "sum"])
    odds = trees.table(cell, due, clean, fold.learn, np.arange(len(rows)))
    v = steady.five(steady.unseen(odds, cell, due, clean, fold.learn), x)[fold.learn]
    middle, wide = steady.scale(v)

    def grow(job):
        name, kind = job
        own = [columns.index(n) for n in trees.names(steady.SETS[name])]
        hows = [dict(trees.HOW, seed=s) for s in trees.SEEDS] if kind == "clean" else [dict(trees.HOW, objective="quantile", metric="quantile", alpha=q, seed=trees.SEEDS[0]) for q in trees.QUANTILES]
        return trees.learned(lambda part, k: values[np.ix_(part, own)], clean if kind == "clean" else size, fold, hows)

    jobs = [(name, kind) for name in steady.SETS for kind in KINDS]
    with ThreadPoolExecutor(len(jobs)) as pool:  # each job has one thread, as in the walk
        grown = dict(zip(jobs, pool.map(grow, jobs)))
    usual, release = trees.shares(clean[fold.learn], due[fold.learn])
    return dict(first=str(first), last=str(rows.end.iloc[fold.learn].max()), rows={k: len(getattr(fold, k)) for k in ("fit", "stop", "learn")}, columns=columns,
                table=dict(usual=float(usual), release=float(release), lines=[[*map(int, k), int(n), int(c)] for k, n, c in many.itertuples()]),
                rule=dict(middle=middle.tolist(), wide=wide.tolist(), weight=steady.fitted(steady.bent(v, middle, wide), clean[fold.learn]).tolist()),
                trees={f"{name} {kind}": [m.model_to_string() for m in models] for (name, kind), (models, _) in grown.items()}, many={f"{name} {kind}": n for (name, kind), (_, n) in grown.items()})


def tell(kept, rows, x, threads=4):
    """({model: log odds}, {model: three quantiles of log(size)}) of every row."""
    need(list(x.columns) == kept["columns"] == trees.names(steady.SETS["TREES"]) and len(x) == len(rows), "FIELDS_DIFFER")
    of, due = trees.lines(rows, x)
    table, seen = kept["table"], {tuple(k): v for *k, n, c in kept["table"]["lines"] for v in [(n, c)]}
    often, good = np.array([seen.get(k, (0, 0)) for k in of.astype(int).itertuples(index=False, name=None)], float).T
    scores = {"TABLE": trees.drawn(often, good, due, table["usual"], table["release"])}
    rule = {k: np.array(v) for k, v in kept["rule"].items()}
    scores["RULE"], sizes = steady.bent(steady.five(scores["TABLE"], x), rule["middle"], rule["wide"]) @ rule["weight"], {}
    for name, groups in steady.SETS.items():
        own = x[trees.names(groups)].to_numpy(np.float32)
        clean, size = (np.array([lightgbm.Booster(model_str=m).predict(own, raw_score=True, num_threads=threads) for m in kept["trees"][f"{name} {kind}"]]) for kind in KINDS)
        scores[name], sizes[name] = clean.mean(0), size.T
    return scores, sizes
