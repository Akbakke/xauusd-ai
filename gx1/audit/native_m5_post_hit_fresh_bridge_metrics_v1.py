"""Locate the within-month AUC loss on identical frozen TRAIN issues."""

import numpy as np
from gx1.audit import native_m5_post_hit_fresh_alignment_metrics_v1 as align

pool, blocks, need, YEARS = align.pool, align.blocks, align.need, align.YEARS


def protocol():
    prior = align.protocol()
    return dict(
        **{k: prior[k] for k in ("statistic", "uncertainty", "draws", "seed", "block")},
        rows="Restore monthly A and C on the original intersection first. Use the same chronological gap on A (+5 to +60), B (now to +60), C (fully observed unique first side). Only exact B ties leave that intersection.",
        contrast="Report sign changes and A-B, B-C, A-C. Primary (B-C)-(A-B) = 2B-A-C. Recompute on every paired draw. Two-sided 95% percentile intervals.",
        support="Each target and year needs at least 100 outcomes over eight UTC weeks per direction. Missing support or uncertainty is unresolved.",
        gate="Require A-C positive and consistent nonzero contrast sign in all years and pooled. Require the entire contrast interval on that side pooled, in 2024 and in at least one earlier year. Positive means larger event loss, negative means larger anchor loss.",
        limit="Diagnostic only. FRESH_SCORE and FRESH_ALIGNMENT remain rejected. No fitting, selection, thresholds, scaling, DEV, TEST or trading.",
    )


def replay(gap, labels, previous):
    take = (labels["a"] > 0) & (labels["c"] > 0)
    n = int(take.sum())
    need(n == previous["n"], "BRIDGE_COUNT")
    for k, name, count in (("a", "original", "original_up"), ("c", "alignment", "up")):
        up = labels[k][take] == 1
        m = int(up.sum())
        auc = pool.scored.score.w.side_metrics.exact_auc(gap[take], up)
        need(
            m == previous[count] and previous[name] == dict(auc=auc, pairs=m * (n - m))
            and (k != "c" or n - m == previous["down"]),
            "BRIDGE_REPLAY:" + name,
        )


def counts(labels):
    ac = (labels["a"] > 0) & (labels["c"] > 0)
    need((labels["b"][ac] >= 0).all(), "BRIDGE_MISSING_B")
    take = ac & (labels["b"] > 0)
    a, b, c = (labels[k][take] for k in "abc")
    n = len(a)
    ab, bc = int((a != b).sum()), int((b != c).sum())
    return take, dict(
        ac_n=int(ac.sum()), n=n, b_equal=int((labels["b"][ac] == 0).sum()),
        ab_flips=ab, bc_flips=bc, ab_rate=ab / n if n else None, bc_rate=bc / n if n else None,
    )


def month(gap, labels, slots, weights):
    take, row = counts(labels)
    totals = {}
    for k in "abc":
        up = labels[k][take] == 1
        wins, pairs = totals[k] = align.pair_totals(gap[take], up, slots[take], weights)
        m = int(up.sum())
        need(pairs[0] == m * (row["n"] - m), "BRIDGE_PAIRS")
        row[k] = dict(auc=float(wins[0] / pairs[0]) if pairs[0] else None, pairs=int(pairs[0]), up=m)
    return row, totals


def contrasts(a, b, c):
    result = {}
    for k, x in (("ab", a - b), ("bc", b - c), ("ac", a - c), ("contrast", 2 * b - a - c)):
        lo, hi = np.quantile(x[1:], [0.025, 0.975]).tolist() if np.isfinite(x[1:]).all() else (None, None)
        result[k] = dict(point=float(x[0]) if np.isfinite(x[0]) else None, lo=lo, hi=hi)
    return result


def report(labels, weeks, totals):
    take, page = counts(labels)
    page["support"] = {}
    auc = {}
    for k in "abc":
        v = page["support"][k] = align.support(labels[k][take] == 1, weeks[take])
        wins, pairs = totals[k]
        x = auc[k] = np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0)
        page[k] = dict(auc=float(x[0]) if pairs[0] else None, pairs=int(pairs[0]), up=v["up"])
    return dict(page, supported=all(v["supported"] for v in page["support"].values()), **contrasts(**auc))


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "BRIDGE_WINDOWS")
    missing, clear, checks = [], {}, {}
    point = pages["pooled"]["contrast"]["point"]
    event = point is not None and point > 0
    for y in pool.WINDOWS:
        p = pages[y]
        loss = p["ac"]["point"]
        x = p["contrast"]
        if not p["supported"] or loss is None or any(x[k] is None for k in ("point", "lo", "hi")):
            missing.append(y)
            clear[y] = False
            continue
        checks[y + "_loss"] = loss > 0
        checks[y + "_sign"] = x["point"] > 0 if event else x["point"] < 0
        clear[y] = x["lo"] > 0 if event else x["hi"] < 0
    checks.update(pooled=clear["pooled"], latest=clear["2024"], earlier=clear["2022"] or clear["2023"])
    stops = sorted(k for k, v in checks.items() if not v)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "DIAGNOSTIC_ONLY",
        driver=None if missing or stops else "event" if event else "anchor",
        checks=checks, stops=stops, missing=missing,
    )


def evaluate(arrays, targets, previous):
    need(set(arrays) == set(targets) == set(YEARS), "BRIDGE_YEARS")
    issues = [arrays[y]["issue"] for y in YEARS]
    gap = np.concatenate([arrays[y]["recent"] for y in YEARS])
    labels = {k: np.concatenate([targets[y][k] for y in YEARS]) for k in "abc"}
    spans, windows, start = {}, {"pooled": slice(None)}, 0
    for y, issue in zip(YEARS, issues, strict=True):
        need(
            np.array_equal(targets[y]["a"], arrays[y]["side"])
            and all(targets[y][k].shape == issue.shape and np.isin(targets[y][k], (-1, 0, 1, 2)).all() for k in "abc"),
            "BRIDGE_LABELS",
        )
        windows[y] = slice(start, start + len(issue))
        for name, sl in blocks.w._issue_months(issue, int(y)).items():
            span = spans[name] = slice(start + sl.start, start + sl.stop)
            replay(gap[span], {k: v[span] for k, v in labels.items()}, previous["months"][name])
        start += len(issue)
    need(len(spans) == 36 and set(spans) == set(previous["months"]), "BRIDGE_MONTHS")
    weeks, slots, draws = pool.stratified(issues)
    weights = np.vstack((np.ones(draws.shape[1]), draws))
    totals = {y: {k: np.zeros((2, len(weights))) for k in "abc"} for y in windows}
    months, pages = {}, {}
    for name, sl in spans.items():
        months[name], part = month(gap[sl], {k: v[sl] for k, v in labels.items()}, slots[sl], weights)
        for k in "abc":
            totals[name[:4]][k] += part[k]
            totals["pooled"][k] += part[k]
    for y, sl in windows.items():
        pages[y] = report({k: v[sl] for k, v in labels.items()}, weeks[sl], totals[y])
    return dict(pages=pages, months=months, decision=verdict(pages))
