"""Separate rolling-hour coverage from frozen directional ranking."""

import numpy as np
from gx1.audit import native_m5_post_hit_fresh_bridge_metrics_v1 as bridge

align, pool, blocks, need, YEARS = bridge.align, bridge.pool, bridge.blocks, bridge.need, bridge.YEARS
SCALES = ("m5", "h1")
PANELS = ("up", "down", "first")
GROUPS = (*PANELS, "quiet", "neither", "both", "after_up", "after_down")


def protocol():
    prior = align.protocol()
    return dict(
        **{k: prior[k] for k in ("statistic", "uncertainty", "draws", "seed", "block")},
        geometry="Require 100 of each class in eight UTC weeks apiece per year for H1 quiet, each touch, unique first, neither, both and opposite touch after each preceding 15 minute sign. Support up/down fields mean positive/negative.",
        ranking="Recent gap for UP touch and unique UP first, negative gap for DOWN touch. Touches share all complete hours including simultaneous hits. First uses each scale's own unique outcomes. Report common first rows and switches.",
        gate="H1 AUC above 0.5 for every endpoint in every year and pooled. All three lower one-sided 95% bounds above 0.5 pooled, in 2024 and in the same earlier year.",
        paired="H1 minus M5 with identical weekly draws and separate one-sided bounds. Unique-first populations can differ. Descriptive only.",
        limit="Geometry and ranking are separate diagnostics. No scale selection, fit, threshold change, DEV, TEST or trading.",
    )


def events(state):
    full = state >= 0
    return dict(
        up=(full, (state == 1) | (state >= 3)),
        down=(full, state >= 2),
        first=((state >= 1) & (state <= 4), (state == 1) | (state == 3)),
    )


def support(state, quiet, past, week):
    full = state >= 0
    groups = events(state)
    groups.update(
        quiet=(full, quiet), neither=(full, state == 0), both=(full, state >= 3),
        after_up=(full & (past == 1), groups["down"][1]),
        after_down=(full & (past == -1), groups["up"][1]),
    )
    return {k: align.support(hit[mask], week[mask]) for k, (mask, hit) in groups.items()}


def month(gap, state, slots, weights):
    row, totals = {}, {}
    for k, (take, hit) in events(state).items():
        score = -gap[take] if k == "down" else gap[take]
        wins, pairs = totals[k] = align.pair_totals(score, hit[take], slots[take], weights)
        n, positive = len(score), int(hit[take].sum())
        need(pairs[0] == positive * (n - positive), "SCALE_PAIRS")
        row[k] = dict(n=n, positive=positive, pairs=int(pairs[0]),
                      auc=float(wins[0] / pairs[0]) if pairs[0] else None)
    return row, totals


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "SCALE_WINDOWS")
    missing, unknown, checks, clear = [], [], {}, {}
    for y in pool.WINDOWS:
        row = pages[y]["h1"]
        missing.extend(y + "_" + k for k in GROUPS if not row["support"][k]["supported"])
        clear[y] = True
        for k in PANELS:
            v = row[k]
            if not row["support"][k]["supported"] or v["auc"] is None or v["lower95"] is None:
                unknown.append(y + "_" + k)
            checks[y + "_" + k] = v["auc"] is not None and v["auc"] > 0.5
            clear[y] = clear[y] and v["lower95"] is not None and v["lower95"] > 0.5
    checks.update(pooled=clear["pooled"], latest=clear["2024"], earlier=clear["2022"] or clear["2023"])
    stops = sorted(k for k, ok in checks.items() if not ok)
    geometry = "UNRESOLVED" if missing else "GEOMETRY_ONLY"
    return dict(
        status=geometry, geometry=geometry, missing=missing,
        ranking="UNRESOLVED" if unknown else "FAIL" if stops else "DIAGNOSTIC_ONLY",
        ranking_missing=unknown, checks=checks, stops=stops,
    )


def evaluate(arrays, targets, previous):
    need(set(arrays) == set(targets) == set(YEARS), "SCALE_YEARS")
    issues = [arrays[y]["issue"] for y in YEARS]
    gap = np.concatenate([arrays[y]["recent"] for y in YEARS])
    spans, windows, start = {}, {"pooled": slice(None)}, 0
    for y, issue in zip(YEARS, issues, strict=True):
        m, h = (targets[y][s] for s in SCALES)
        need(
            np.array_equal(m["a"], arrays[y]["side"])
            and all(np.array_equal(m[k], h[k]) for k in ("a", "b"))
            and np.array_equal(m["state"] < 0, h["state"] < 0),
            "SCALE_MATCH",
        )
        windows[y] = slice(start, start + len(issue))
        for name, sl in blocks.w._issue_months(issue, int(y)).items():
            span = spans[name] = slice(start + sl.start, start + sl.stop)
            labels = {k: m[k][sl] for k in "abc"}
            row, _ = bridge.month(gap[span], labels, np.zeros(len(gap[span]), int), np.ones((1, 1)))
            need(row == previous["months"][name], "SCALE_REPLAY:" + name)
        start += len(issue)
    need(len(spans) == 36 and set(spans) == set(previous["months"]), "SCALE_MONTHS")
    weeks, slots, draws = pool.stratified(issues)
    weights = np.vstack((np.ones(draws.shape[1]), draws))
    months, pages = {k: {} for k in spans}, {k: {} for k in windows}
    curves, first = {}, {}
    for scale in SCALES:
        state, quiet, past = (
            np.concatenate([targets[y][scale][k] for y in YEARS]) for k in ("state", "quiet", "past")
        )
        need(
            state.shape == quiet.shape == past.shape == gap.shape == slots.shape
            and np.isin(state, np.arange(-1, 6)).all() and np.isin(past, (-1, 0, 1)).all()
            and quiet.dtype == bool,
            "SCALE_TARGETS",
        )
        first[scale] = events(state)["first"]
        totals = {y: {k: np.zeros((2, len(weights))) for k in PANELS} for y in windows}
        for name, sl in spans.items():
            months[name][scale], part = month(gap[sl], state[sl], slots[sl], weights)
            for k in PANELS:
                totals[name[:4]][k] += part[k]
                totals["pooled"][k] += part[k]
        for y, sl in windows.items():
            counts = support(state[sl], quiet[sl], past[sl], weeks[sl])
            row = pages[y][scale] = dict(support=counts)
            for k, (wins, pairs) in totals[y].items():
                values = curves[y, scale, k] = np.divide(
                    wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0
                )
                v = counts[k]
                row[k] = dict(align.interval(values, "auc"), pairs=int(pairs[0]),
                              n=v["up"] + v["down"], positive=v["up"])
    common = first["m5"][0] & first["h1"][0]
    changed = common & (first["m5"][1] != first["h1"][1])
    for y, sl in windows.items():
        pages[y].update(
            first_common=int(common[sl].sum()), first_changed=int(changed[sl].sum()),
            paired={k: align.interval(curves[y, "h1", k] - curves[y, "m5", k], "delta") for k in PANELS},
        )
    return dict(pages=pages, months=months, decision=verdict(pages))
