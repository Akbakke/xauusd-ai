"""Which fields may a round use? First one of each pair of twins goes, then CatBoost is the judge. Only rows from before the test."""

import numpy as np
from scipy.stats import rankdata


def rank_correlation(x):
    filled = np.where(np.isnan(x), np.nanmedian(x, 0), x)
    ranks = np.apply_along_axis(rankdata, 0, filled)
    flat = ranks.std(0) == 0
    corr = np.abs(np.corrcoef(ranks + np.where(flat, np.arange(len(ranks))[:, None] * 1e-9, 0), rowvar=False))
    return corr


def without_twins(x, limit):
    """Fields to keep so that no two are more alike than `limit`. No answers are used.

    The field with most twins stands for its group, and the group is removed. Then the next one.
    """
    alike = rank_correlation(x) > limit
    np.fill_diagonal(alike, False)
    left, kept = np.ones(len(alike), bool), []
    while left.any():
        count = np.where(left, (alike & left).sum(1), -1)
        j = int(count.argmax())
        kept.append(j)
        left[j] = False
        left &= ~alike[j]
    return np.array(sorted(kept))


def shap_share(model, x, w):
    """Mean size of the SHAP value per field, as shares of one."""
    size = (np.abs(model.shap(x)) * w[:, None]).sum(0)
    return size / max(size.sum(), 1e-12)


def missed(model, x, y, w, rng, repeats=2):
    """Rise in loss when a field is shuffled. A control on the judge's choice, never used to choose."""
    def loss(score, k=1):
        return float((np.tile(w, k) * (np.logaddexp(0, score) - np.tile(y, k) * score)).sum() / (k * w.sum()))

    base, out = loss(model.score(x)), np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        z = np.tile(x, (repeats, 1))
        z[:, j] = np.concatenate([x[rng.permutation(len(x)), j] for _ in range(repeats)])
        out[j] = loss(model.score(z), repeats) - base
    return out
