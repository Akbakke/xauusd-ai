"""Within-month ordering of frozen TRAIN forecasts on two matched outcomes."""

import numpy as np
from gx1.audit import native_m5_post_hit_fresh_metrics_v1 as fresh

pool, blocks, need, YEARS = fresh.pool, fresh.blocks, fresh.need, fresh.YEARS
PANELS = ("alignment", "original", "control", "shared")


def protocol():
    return dict(
        hypothesis="The chronological +5 to +60 gap ranks fresh first UP versus first DOWN within month.",
        rows="Replay both original populations and all 36 months before intersection. Match known unequal closes to complete, unique first sides on the same issues.",
        comparisons="Primary recent gap on fresh truth. Same gap on original truth and both frozen fresh heads on fresh truth. Differences are primary minus comparator.",
        statistic="Mann-Whitney wins with half credit for ties. Sum wins and UP times DOWN pairs separately across UTC months before division, including in every resample.",
        uncertainty=pool.protocol()["blocks"],
        draws=blocks.DRAWS, seed=blocks.SEED, block=blocks.BLOCK,
        support="Each class needs 100 rows across eight UTC weeks per year on common issues. Undefined uncertainty is unresolved.",
        gate="Require primary AUC above 0.5 in every year and pooled. The fifth percentile must exceed 0.5 pooled, in 2024 and in at least one earlier year.",
        limit="Descriptive TRAIN replay only. FRESH_SCORE remains rejected. No fit, tuning, replacement, scaling, DEV, TEST or trading.",
    )


def support(up, week):
    n, m = int(up.sum()), int((~up).sum())
    a, b = len(np.unique(week[up])), len(np.unique(week[~up]))
    return dict(up=n, down=m, up_weeks=a, down_weeks=b, supported=min(n, m) >= 100 and min(a, b) >= 8)


def pair_totals(gap, up, slots, weights):
    """Within one month only. Reduce to its active week columns before resampling."""
    need(
        up.dtype == bool and gap.shape == up.shape == slots.shape
        and np.isfinite(gap).all() and ((slots >= 0) & (slots < weights.shape[1])).all(),
        "ALIGNMENT_INPUT",
    )
    active, week = np.unique(slots, return_inverse=True)
    wt = weights[:, active]
    pairs = (wt @ np.bincount(week[up], minlength=len(active))) * (
        wt @ np.bincount(week[~up], minlength=len(active))
    )
    auc = blocks.weighted_auc(week, gap, up, wt)
    need(np.array_equal(np.isfinite(auc), pairs > 0), "ALIGNMENT_PAIRS")
    # Integer week multiplicities imply exact half-integer wins, even after ties.
    wins = np.where(pairs > 0, np.rint(2 * auc * pairs) / 2, 0.0)
    return wins, pairs


def month(d, side, slots, weights):
    take = (d["side"] > 0) & (side >= 0)
    old, up = d["side"][take] == 1, side[take] == 1
    gap = d["recent"][take]
    scores = ((gap, up), (gap, old), (d["control_fresh"][take], up), (d["shared_fresh"][take], up))
    return {
        name: pair_totals(x, y, slots[take], weights)
        for name, (x, y) in zip(PANELS, scores, strict=True)
    }


def replay(d, side, week, name, previous):
    """Require untouched monthly binary scores before looking at common rows."""
    i, j = d["side"] > 0, side >= 0
    old = pool.scored.score.binary(d["recent"][i], d["side"][i] == 1)
    prior = previous["fresh"]["months"][name]
    need(
        old == previous["months"][name]["direction"]["recent"]
        and len(side) == prior["rows"] and int(j.sum()) == prior["n"]
        and int((side == 1).sum()) == prior["up"] and int((side == 0).sum()) == prior["down"],
        "ALIGNMENT_REPLAY:" + name,
    )
    scores = dict(original=old)
    x = np.column_stack((d["control_fresh"], d["shared_fresh"]))[j]
    for key, gap in zip(fresh.ARMS, x.T, strict=True):
        scores[key] = fresh.arm(gap, side[j] == 1, week[j])
        need(scores[key] == prior[key], "ALIGNMENT_REPLAY:" + name + "_" + key)
    return {k: {f: v.get(f) for f in ("n", "up", "auc", "ties")} for k, v in scores.items()}


def interval(values, field):
    low, high = (np.quantile(values[1:], [0.05, 0.95]).tolist()
                 if np.isfinite(values[1:]).all() else (None, None))
    return {field: float(values[0]) if np.isfinite(values[0]) else None,
            "lower95": low, "upper95": high}


def report(totals, up, old, weeks):
    page = support(up, weeks)
    page["n"] = len(up)
    page["original_support"] = support(old, weeks)
    page["supported"] = page["supported"] and page["original_support"]["supported"]
    values = {}
    for name, (wins, pairs) in totals.items():
        values[name] = np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0)
        page[name] = dict(interval(values[name], "auc"), pairs=int(pairs[0]))
    page["paired"] = {
        k: interval(values["alignment"] - values[k], "delta") for k in PANELS[1:]
    }
    return page


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "ALIGNMENT_WINDOWS")
    missing, checks, clear = [], {}, {}
    for key in pool.WINDOWS:
        page = pages[key]
        v = page["alignment"]
        if not page["supported"] or v["auc"] is None or v["lower95"] is None:
            missing.append(key)
        checks[key + "_positive"] = v["auc"] is not None and v["auc"] > 0.5
        clear[key] = v["lower95"] is not None and v["lower95"] > 0.5
    checks.update(pooled_bound=clear["pooled"], latest_bound=clear["2024"],
                  earlier_bound=clear["2022"] or clear["2023"])
    stops = sorted(k for k, ok in checks.items() if not ok)
    return dict(status="UNRESOLVED" if missing else "FAIL" if stops else "ALIGNMENT_ONLY",
                missing=missing, stops=stops, checks=checks)


def evaluate(arrays, targets, previous):
    need(set(arrays) == set(targets) == set(YEARS), "ALIGNMENT_YEARS")
    weeks, slots, draws = pool.stratified([arrays[y]["issue"] for y in YEARS])
    weights = np.vstack((np.ones(draws.shape[1]), draws))
    months, spans, pages = {}, {}, {}
    offset = 0
    for y in YEARS:
        d, side = arrays[y], fresh.prefix.sides(targets[y])
        n = len(side)
        need(d["issue"].shape == d["side"].shape == (n,), "ALIGNMENT_AXIS")
        for name, sl in blocks.w._issue_months(d["issue"], int(y)).items():
            span = slice(offset + sl.start, offset + sl.stop)
            part = {k: d[k][sl] for k in ("side", "recent", "control_fresh", "shared_fresh")}
            months[name] = dict(replay=replay(part, side[sl], weeks[span], name, previous))
            spans[name] = part, side[sl], span
        offset += n
    need(len(months) == 36 and set(months) == set(previous["months"]) == set(previous["fresh"]["months"]),
         "ALIGNMENT_MONTHS")
    totals = {y: {k: np.zeros((2, len(weights))) for k in PANELS} for y in pool.WINDOWS}
    outcomes = []
    for name, (d, side, span) in spans.items():
        take = (d["side"] > 0) & (side >= 0)
        up, old = side[take] == 1, d["side"][take] == 1
        outcomes.append((up, old, weeks[span][take]))
        row = months[name]
        row.update(n=len(up), up=int(up.sum()), down=int((~up).sum()), original_up=int(old.sum()))
        for key, (wins, pairs) in month(d, side, slots[span], weights).items():
            truth = old if key == "original" else up
            need(pairs[0] == int(truth.sum()) * int((~truth).sum()), "ALIGNMENT_PAIR_COUNT")
            row[key] = dict(auc=float(wins[0] / pairs[0]) if pairs[0] else None, pairs=int(pairs[0]))
            totals[name[:4]][key] += (wins, pairs)
            totals["pooled"][key] += (wins, pairs)
    for i, y in enumerate(pool.WINDOWS):
        parts = outcomes if y == "pooled" else outcomes[i * 12:(i + 1) * 12]
        pages[y] = report(totals[y], *(np.concatenate(v) for v in zip(*parts, strict=True)))
    return dict(pages=pages, months=months, decision=verdict(pages))
