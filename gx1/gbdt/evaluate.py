"""How often is the called direction right, and is that more than luck?"""

import numpy as np
from scipy.stats import rankdata


def auc(score, up):
    """Chance that a random up row has a higher score than a random down row. Equal scores share their rank, so a tie counts half."""
    up = np.asarray(up, bool)
    n1 = up.sum()
    return float((rankdata(score)[up].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(up) - n1)))


def calls(chance_up, limit):
    """+1 up, -1 down, 0 unsure. Strictly beyond the limit, so a model without an opinion never calls."""
    lean = chance_up - 0.5
    return np.where(np.abs(lean) > limit, np.sign(lean), 0).astype(np.int8)


def interval(value, week, draws=2000, seed=11, percent=95.0):
    """Block bootstrap: interval of the mean when whole weeks (or months) are drawn, since calls close in time share the same move."""
    if len(value) == 0:
        return None, None
    _, k = np.unique(week, return_inverse=True)
    total, count = np.bincount(k, value), np.bincount(k)
    pick = np.random.default_rng(seed).integers(0, len(total), (draws, len(total)))
    low, high = np.percentile(total[pick].sum(1) / count[pick].sum(1), [50 - percent / 2, 50 + percent / 2])
    return round(float(low), 4), round(float(high), 4)


def gap(one, two, week, percent, draws=4000, seed=12, scale=100, digits=2):
    """Mean of `one` minus mean of `two`, two sets of (value, rows), with whole weeks drawn together for both. In points, unless `scale` says otherwise."""
    _, k = np.unique(week, return_inverse=True)
    pick, means, plain = np.random.default_rng(seed).integers(0, k.max() + 1, (draws, k.max() + 1)), [], []
    for value, rows in (one, two):
        total, count = np.bincount(k[rows], value, k.max() + 1), np.bincount(k[rows], minlength=k.max() + 1)
        means.append(total[pick].sum(1) / np.maximum(count[pick].sum(1), 1))
        plain.append(value.mean())
    low, high = np.percentile(means[0] - means[1], [50 - percent / 2, 50 + percent / 2])
    return dict(points=round(scale * float(plain[0] - plain[1]), digits), low=round(scale * float(low), digits), high=round(scale * float(high), digits))


def luck(call, side, year):
    """Chance of a right call for calls drawn at random with the same share of ups in the same year. Decided rows only."""
    out = np.zeros(len(call))
    for y in np.unique(year):
        here = year == y
        up = (side[here & (side != 0)] > 0).mean() if (here & (side != 0)).any() else 0.5
        out[here] = np.where(call[here] > 0, up, 1 - up)
    return out


def first_of_run(rows, call, length):
    """The first call after `length` bars without a call the same way."""
    out = np.zeros(len(rows), bool)
    for way in (1, -1):
        at = np.flatnonzero(call == way)
        if len(at):
            out[at[np.r_[np.inf, np.diff(rows[at])] > length]] = True
    return out


def page(call, side, later, by_luck, week, month, chance=None):
    """`right` counts calls where a side was reached, `right_all` every call by where the price ended."""
    on = call != 0
    done, moved = on & (side != 0), on & (later != 0)
    if not done.any():
        return dict(calls=int(on.sum()), decided=0)
    hit = (call[done] == side[done]).astype(float)
    out = dict(calls=int(on.sum()), decided=int(done.sum()), ups=round(float((call[on] > 0).mean()), 3), right=round(float(hit.mean()), 4), right_95=interval(hit, week[done]),
               over_luck=round(float((hit - by_luck[done]).mean()), 4), over_luck_95=interval(hit - by_luck[done], week[done]), over_luck_month_95=interval(hit - by_luck[done], month[done]),
               right_all=round(float((call[moved] == later[moved]).mean()), 4))
    if chance is not None:
        out["promised"] = round(float(np.maximum(chance, 1 - chance)[done].mean()), 4)
    return out


def by_group(group, *arrays):
    return {str(g): page(*(a[group == g] for a in arrays)) for g in np.unique(group)}


def moved(call, move, year, week, month):
    """How far the price went the called way, in H1 ATR, over every call. `over_drift` is without the usual move of that year."""
    on = call != 0
    if not on.any():
        return dict(calls=0)
    usual = np.zeros(len(call))
    for y in np.unique(year):
        usual[year == y] = move[year == y].mean()
    got, more = (call * move)[on], (call * (move - usual))[on]
    return dict(calls=int(on.sum()), right=round(float((got[got != 0] > 0).mean()), 4), mean=round(float(got.mean()), 4), median=round(float(np.median(got)), 4),
                over_drift=round(float(more.mean()), 4), over_drift_95=interval(more, week[on]), over_drift_month_95=interval(more, month[on]))
