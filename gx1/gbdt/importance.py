"""Which fields carry something? SHAP says what a model uses, permutation says what it would miss. Both on rows it did not learn from."""

import numpy as np
from scipy.stats import rankdata


def log_loss(score, y, w):
    return float((w * (np.logaddexp(0, score) - y * score)).sum() / w.sum())


def shap_share(model, x):
    size = np.abs(model.shap(x)).mean(0)
    return size / max(size.sum(), 1e-12)


def permutation(model, x, y, w, rng, pieces=3, repeats=2):
    """Rise in loss when one field is shuffled, in each of `pieces` stretches of time. Shape (pieces, fields)."""
    out = np.zeros((pieces, x.shape[1]))
    for p, rows in enumerate(np.array_split(np.arange(len(x)), pieces)):
        base = log_loss(model.score(x[rows]), y[rows], w[rows])
        n = len(rows)
        for j in range(x.shape[1]):  # all repeats of a field in one call
            z = np.tile(x[rows], (repeats, 1))
            z[:, j] = np.concatenate([x[rows][rng.permutation(n), j] for _ in range(repeats)])
            out[p, j] = log_loss(model.score(z), np.tile(y[rows], repeats), np.tile(w[rows], repeats)) - base
    return out


def choose(shaps, permutations, x, keep, alike):
    """The `keep` best by average rank. Fields that help in more stretches of time come first, near copies are skipped."""
    perm = np.concatenate(permutations)
    steady = (perm > 0).mean(0)
    merit = sum(rankdata(s) for s in shaps) / len(shaps) + rankdata(perm.mean(0)) + rankdata(steady)
    filled = np.where(np.isnan(x), np.nanmedian(x, 0), x)
    corr = np.abs(np.corrcoef(np.apply_along_axis(rankdata, 0, filled), rowvar=False))
    chosen = []
    for j in np.argsort(-merit, kind="stable"):
        if len(chosen) < keep and all(not corr[j, k] > alike for k in chosen):
            chosen.append(int(j))
    return np.array(sorted(chosen))
