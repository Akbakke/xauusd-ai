"""Paired diagnostics on already aligned and frozen hybrid forecasts. No fitting."""
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from gx1.audit import native_m5_hybrid_v1 as h


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def _proper(truth, pred):
    realized = np.where(truth, pred, 1-pred)
    h.need(np.all(realized > 0), "ZERO_OBSERVED_MASS")
    return dict(n=len(truth), positive=int(truth.sum()), logloss=_mean(-np.log(realized)),
                brier=_mean((pred-truth)**2))


def _calibration(truth, pred):
    # [0,.1), ... [.9,1]. Include the empty bins.
    ids = np.minimum((pred*10).astype(int), 9)
    counts = np.bincount(ids, minlength=10)
    hits = np.bincount(ids, weights=truth, minlength=10)
    sums = np.bincount(ids, weights=pred, minlength=10)
    return [dict(lower=i/10, n=int(n), hits=int(hits[i]),
                 mean=float(sums[i]/n) if n else None,
                 rate=float(hits[i]/n) if n else None) for i, n in enumerate(counts)]


def _direction(truth, pick):
    high, low = pick > 0, pick < 0
    correct = np.where(truth, high, low)
    up, down = _mean(high[truth]), _mean(low[~truth])
    return dict(n=len(truth), correct=int(correct.sum()), accuracy=_mean(correct),
                actual_up=int(truth.sum()), selected_up=int(high.sum()), ties=int((pick == 0).sum()),
                actual_up_fraction=_mean(truth), selected_up_fraction=_mean(high),
                correct_up=int((truth & high).sum()), correct_down=int((~truth & low).sum()),
                recall_up=up, recall_down=down,
                balanced_accuracy=None if up is None or down is None else (up+down)/2)


def _binary(truth, pred, detail=False, direction=False):
    s = _proper(truth, pred)
    if detail:
        s["calibration"] = _calibration(truth, pred)
    if direction:
        n = s["positive"]
        auc = None
        if 0 < n < len(pred):
            auc = (rankdata(pred)[truth].sum()-n*(n+1)/2)/(n*(len(pred)-n))
        s.update(_direction(truth, np.sign(pred-.5)), auc=None if auc is None else float(auc),
                 ties=int((pred == .5).sum()))
    return s


def _six(s, p):
    prob = p[np.arange(len(s)), s]
    h.need(np.all(prob > 0), "ZERO_OBSERVED_MASS")
    return dict(n=len(s), logloss=_mean(-np.log(prob)),
                brier=_mean(((np.eye(6)[s]-p)**2).sum(1)))


def _follow(truth, pred, prior):
    same = truth == prior
    right = np.where(truth, pred > .5, pred < .5)
    gain = int((~same & right).sum())
    lost = int((same & ~right).sum())
    return dict(_binary(truth, pred, direction=True),
                continuations=int(same.sum()), reversals=int((~same).sum()),
                caught_reversals=gain, kept_continuations=int((same & right).sum()),
                lost_continuations=lost, false_reversals=int((same & ~right & (pred != .5)).sum()),
                missed_reversals=int((~same & ~right).sum()), net_vs_continuation=gain-lost)


def _path(book, full, pick):
    first = book["first"][full]
    other = np.where(first > 0, first, 13).min(1)
    hit = other <= 12
    both = (first > 0).all(1)
    rise, fall = book["rise"][full], book["fall"][full]
    active = pick[full] != 0
    selected = np.where(pick[full] > 0, 0, 1)
    rows = np.arange(len(first))
    reached = (first[rows, selected] > 0) & active
    adverse = book["adverse"][full][rows, selected][reached]
    h.need(np.isfinite(adverse).all() and np.isfinite(rise).all()
           and np.isfinite(fall).all() and np.isfinite(book["net"][full]).all(), "PATH")
    return dict(first_n=int(hit.sum()), first_minutes=_mean(other[hit]*5),
                both_n=int(both.sum()), opposite_minutes_from_issue=_mean(first[both].max(1)*5),
                minutes_between_hits=_mean((first[both].max(1)-other[both])*5),
                net_price=_mean(book["net"][full]),
                rise_price=_mean(rise), fall_price=_mean(fall),
                selected_n=int(active.sum()), favorable_price=_mean(np.where(selected == 0, rise, fall)[active]),
                adverse_price=_mean(np.where(selected == 0, fall, rise)[active]),
                selected_hit_n=int(reached.sum()),
                adverse_before_selected_hit_lower_T75=_mean(adverse[:, 0]),
                adverse_before_selected_hit_upper_T75=_mean(adverse[:, 1]))


def report(book, q, p, base, detail=True):
    """The caller supplies the same issue slice for all arguments, including its TRAIN rates."""
    s = np.asarray(book["state"])
    y, masks = h.labels(s)
    q, p = h.validate(q, 5), h.validate(p, 6, simplex=True)
    base = h.validate(base, 5)
    h.need(len(s) == len(p) == len(q) == len(base) and s.dtype.kind in "iu"
           and np.allclose(h.law(q), p, atol=2*h.EPS, rtol=0), "SCORE_ALIGNMENT")
    if "mask" in book:
        h.need(np.array_equal(masks, book["mask"]), "SCORE_MASK")
    full, side = masks[:, 0], masks[:, 2]
    up, pick = y[:, 2], np.sign(q[:, 2]-.5)
    complete, mass = s[full], p[full]
    tasks = {name: _binary(y[m, j], q[m, j], detail, name == "U")
             for j, (name, m) in enumerate(zip(h.HEADS, masks.T, strict=True))}
    observed = h.marginals(np.eye(6)[complete])
    predicted = h.marginals(mass)
    marginal = {k: _binary(v.astype(bool), predicted[k].clip(0, 1), detail)
                for k, v in observed.items()}
    # Keep all conditional forecasts except U. Activity is invariant by construction.
    control = q[full].copy()
    control[:, 2] = base[full, 2]
    ctrl = h.law(control)
    ref = dict(six=_six(complete, ctrl), U=_binary(up[side], base[side, 2], direction=True),
               marginals={k: _proper(observed[k].astype(bool), v.clip(0, 1))
                          for k, v in h.marginals(ctrl).items()})
    recheck, past, valid = (book[k] for k in ("recheck", "past", "valid"))
    h.need(valid.dtype == bool and all(a.shape == s.shape for a in (recheck, past, valid))
           and np.isin(recheck, (-1, 0, 1)).all() and np.isin(past[valid], (-1, 0, 1)).all(),
           "REFERENCE")
    after = {}
    for name, event in (("up", recheck == 1), ("down", recheck == -1), ("all", recheck != 0)):
        sel = side & event
        after[name] = dict(_follow(up[sel], q[sel, 2], recheck[sel] > 0),
                           issues=int(event.sum()), complete=int((event & full).sum()))
    common = side & valid
    last = dict(reference=_direction(up[common], past[common]),
                model=_direction(up[common], pick[common]),
                ties=int((side & valid & (past == 0)).sum()), unavailable=int((side & ~valid).sum()))
    ordered = (s == 3) | (s == 4)
    denominator = p[:, 3]+p[:, 4]
    known = ordered & (denominator > h.EPS)
    order = dict(_binary(s[known] == 3, p[known, 3]/denominator[known], detail, True),
                 zero_mass=int((ordered & ~known).sum()), simultaneous=int((s == 5).sum()),
                 first_side_correct=int((pick[ordered] == np.where(up[ordered], 1, -1)).sum()))
    rare = h.condition(p, base)[1]
    out = dict(issues=len(s), missing_forecasts=0, incomplete=int((~full).sum()),
               near_zero_denominator={k: int(r.sum()) for k, r in zip(h.HEADS, rare.T, strict=True)},
               tasks=tasks, six=_six(complete, mass), marginals=marginal,
               without_direction=ref, followup=after, last_hour=last, order=order)
    if detail:
        out.update(path=_path(book, full, pick), last_issue_ns=int(book["issue"].max()) if len(s) else None,
                   last_mature_ns=int(book["mature_ns"][full].max()) if full.any() else None)
    return out


def pairs(book, forecasts):
    """First-side comparison on the same uniquely resolved rows. A=T1 for its contrasts."""
    h.need("T1" in forecasts, "MISSING_T1")
    y, masks = h.labels(book["state"])
    rows = masks[:, 2]
    truth = y[rows, 2]
    data = {}
    for name in ["T1", *sorted(set(forecasts)-{"T1"})]:
        q = h.validate(forecasts[name], 5)
        h.need(len(q) == len(rows), "PAIR_ROWS")
        v = q[rows, 2]
        data[name] = (v-truth, np.where(truth, v <= .5, v >= .5), np.sign(v-.5))
    out = {}
    for a, b in combinations(data, 2):
        r, ea, pa = data[a]
        s, eb, pb = data[b]
        corr = float(np.corrcoef(r, s)[0, 1]) if len(r) and r.std() and s.std() else None
        out[a+"__"+b] = dict(a=a, b=b, n=len(r), probability_error_correlation=corr,
                             disagreement=int((pa != pb).sum()), both_wrong=int((ea & eb).sum()),
                             both_correct=int((~ea & ~eb).sum()), fixed_by_b=int((ea & ~eb).sum()),
                             broken_by_b=int((~ea & eb).sum()))
    return out
