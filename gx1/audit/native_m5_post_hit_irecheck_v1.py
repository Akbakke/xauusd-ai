"""One recheck per observed first-hit close, using only information through that close."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_post_hit_iread_sign_v1 as previous

h, ref, read, need = previous.h, previous.ref, previous.read, previous.need
boot, diag, ir, blocks = previous.boot, previous.diag, previous.ir, previous.blocks
turns, score = ir.turns, ir.score
NAME, PARENT = boot.IRECHECK, boot.IRECHECK_PARENT
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
BAR = turns.BAR
SIDES = (("up", 1), ("down", -1))


def protocol():
    return dict(
        scope="IRECHECK 001. Does the unchanged IREAD control discriminate change from continuation given the observed hit side at a distinct M5 close? TRAIN July-December 2022-24 only. No new model, threshold, selection, DEV or TEST.",
        clock="Within each half start with no pending origins. Each origin stays open for at most 12 consecutive M5 bars until its first crossing of 0.75 closed H1 ATR14 from its own close. Stop at gaps. At j count each close once. All new first hits must agree, any simultaneous or conflicting hits unresolved. Never require later observations to admit j.",
        target="New hour after j with its own scale. Report all clocks. Score UP-first only when uniquely ordered on complete future hours. Zero score is a miss. Report changes, continuations, both prior sides, months and the 50 fixed groups. Labels are never inputs to the clock.",
        controls="Previous hit persists. Also compare trailing hour sign on common valid histories. Compare probability to the preceding fit-half UP frequency within hit side, using only rechecks with 24h maturity before July. No learned adjustment.",
        gate="Conjunction. Each prior side needs >=100 of each outcome over >=8 weeks per outcome in each year. Pooled and 2024 require both side AUC lower bounds above 0.5, both probability losses below the fit reference with upper bounds below zero, paired accuracy lower bounds above zero versus both sign controls. No loss of UP or DOWN recall versus either on matched rows. Both AUC and loss point improvements jointly in at least one earlier year. Missing support unresolved. At most descriptive on reused TRAIN.",
        uncertainty="Same four-week within-year blocks at j, 10000 draws seed 20261221, two-sided 95% intervals. Holm worsening for Brier and log loss over all 50 groups x 4 windows. Use p=1 for thin cells, report unsupported groups. Any adjusted worsening at 5% stops. No scale or trading authority.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    dec = program["decade"]
    lane = score.scored.check.closed(policy, previous.NAME, PARENT)
    p, result = read(lane["plan"]), read(lane["result"])
    need(work["latest_terminal"] == PARENT and lane["result"] == dec["iread_sign_evidence"]
         == goal["evidence"]["post_hit_iread_sign"]["result"]
         and p["protocol"] == previous.protocol() == dec["iread_sign_gate"]
         and p["parent_result"] == dec["iread_evidence"] and result["plan"] == lane["plan"]
         and result["source_unchanged"] and result["claim"] == lane["claim"]
         and result["decision"] == previous.decision(result["pages"]) and result["decision"]["status"] == "FAIL"
         and not any(result[k] for k in ("optimizer_updates", "test_data_used", "dev_scored", "selection"))
         and len(p["inputs"]) == 23 and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
         and not (program["launch_authority"] or program["regime_robustness"]["scale_authority"] or dec["scaling_authorized"])
         and (blocks.BLOCK, blocks.SEED, blocks.DRAWS) == (4, 20261221, 10000), "IRECHECK_PARENT")
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=previous.NAME)
    need(q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol() == dec["irecheck_gate"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"]
         and all(ref(h.typed(s)) == s for s in q["sources"]), "IRECHECK_SOURCE")
    ctx = boot.irecheck_boot()
    reboot = ref(ctx.post_path)
    post = boot.require_current_boot(reboot, source_commit=head, source_qualification=ref(QUALIFICATION), context=ctx)
    intent = read(read(post["dispatch"])["intent"])
    reservation = read(intent["daily_reservation"])
    need(post["before"] == p["expected_boot"] == reservation["before"] and reservation["scope"] == post["scope"]
         and not reservation["retry_authorized"] and post["after"] == h.current_live_boot(), "IRECHECK_BOOT")
    return dict(p, name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
                parent_terminal=PARENT, parent_plan=lane["plan"], parent_result=lane["result"],
                parent_final=lane["final_archive"], iread_result=p["parent_result"], output_root=str(ROOT),
                expected_boot=post["after"], reboot=reboot,
                evidence=[*boot.boot_archive_refs(reboot, context=ctx), intent["daily_reservation"], p["parent_result"],
                          p["parent_terminal"], p["parent_plan"], p["parent_final"], *p["evidence"]])


def clock(t, px, distance, *, with_held=False, origins=None):
    """Look back from j. A future gap cannot invalidate a crossing already seen."""
    n = len(t)
    need(n > 0 and t.dtype == np.int64 and t.shape == distance.shape == (n,)
         and (np.diff(t) >= BAR).all() and not (t % BAR).any() and px.shape == (n, 4)
         and np.isfinite(px).all() and (px[:, 1] >= px[:, 3]).all() and (px[:, 3] >= px[:, 2]).all()
         and np.isfinite(distance).all() and (distance > 0).all(), "IRECHECK_GRID")
    counts = np.zeros((n, 3), np.int16)  # up only, down only, simultaneous
    if origins is not None:
        need(origins.dtype == bool and origins.shape == (n, 12) and not origins.any(), "IRECHECK_ORIGINS")
    held = np.zeros(n, np.int16) if with_held else None
    high, low = np.full(n, -np.inf), np.full(n, np.inf)
    for lag in range(1, min(13, n)):
        j = np.arange(lag, n)
        i = j - lag
        c, d = px[i, 3], distance[i]
        pending = (t[j] - t[i] == lag * BAR) & (high[j] - c < d) & (c - low[j] < d)
        up, down = px[j, 1] - c >= d, c - px[j, 2] >= d
        counts[j] += np.column_stack((pending & up & ~down, pending & down & ~up, pending & up & down))
        if origins is not None:
            origins[j, lag-1] = pending & (up != down)
        if with_held:
            beyond = (up & (px[j, 3] - c >= d)) | (down & (c - px[j, 3] >= d))
            held[j] += pending & (up != down) & beyond
        high[j] = np.maximum(high[j], px[i, 1])
        low[j] = np.minimum(low[j], px[i, 2])
    up, down, tie = (counts > 0).T
    side = np.where(tie, 0, up.astype(np.int8) - down.astype(np.int8))
    return (side, counts, held) if with_held else (side, counts)


def score_change(gap, origins, side):
    """One mean across only those earlier forecasts reaching their first boundary now."""
    j, offset = np.nonzero(origins & (side != 0)[:, None])
    i = j - offset - 1
    need(np.all(i >= 0) and np.all(i < j) and np.isfinite(gap).all(), "IRECHECK_CHANGE_INPUT")
    n = np.bincount(j, minlength=len(side))
    need(np.array_equal(n > 0, side != 0), "IRECHECK_CHANGE_SUPPORT")
    total = np.bincount(j, weights=gap[j] - gap[i], minlength=len(side))
    delta = np.divide(total, n, out=np.zeros(len(side)), where=n > 0)
    delta.setflags(write=False)
    return delta


def verify_clock(t, px, distance, counts, z, *, held=None, change=None, elapsed=None):
    """Independent origin-first walk. Check the legacy reference only on full in-split windows."""
    raw = np.zeros_like(counts)
    lead = np.zeros(len(t), np.int8)
    kind = np.full(len(t), -1, np.int8)
    pending = np.arange(len(t))
    for step in range(1, 13):
        i = pending[pending + step < len(t)]
        i = i[t[i + step] == t[i] + step * BAR]
        j = i + step
        u = px[j, 1] - px[i, 3] >= distance[i]
        d = px[i, 3] - px[j, 2] >= distance[i]
        take = u | d
        k = i[take]
        lead[k] = step
        kind[k] = np.select([u[take] & d[take], d[take]], [2, 1], default=0)
        raw[j[take], kind[k]] += 1
        pending = i[~take]
    need(np.array_equal(raw, counts), "IRECHECK_ORACLE")
    if change is not None:
        gap, delta, side, origins = change
        i = np.flatnonzero((lead > 0) & (kind != 2))
        j = i + lead[i]
        need(origins.sum() == len(i) and origins[j, lead[i]-1].all(), "IRECHECK_ORIGIN_LINKS")
        take = np.flatnonzero(side)
        total = np.bincount(j, weights=gap[i], minlength=len(t))
        expected = gap[take] - total[take] / counts[take].sum(1)
        need(np.allclose(delta[take], expected, atol=1e-12, rtol=0), "IRECHECK_CHANGE_ORACLE")
    if elapsed is not None:
        lag, side, origins = elapsed
        i = np.flatnonzero((lead > 0) & (kind != 2))
        j = i + lead[i]
        need(origins.sum() == len(i) and origins[j, lead[i]-1].all(), "IRECHECK_LAG_LINKS")
        take = side != 0
        total = np.bincount(j, weights=lead[i], minlength=len(t))
        need(np.array_equal(lag[take], total[take]/counts[take].sum(1)) and not lag[~take].any(),
             "IRECHECK_LAG_ORACLE")
    if held is not None:
        i = np.flatnonzero((lead > 0) & (kind != 2))
        j = i + lead[i]
        confirmed = (px[j, 3] - px[i, 3]) * np.where(kind[i] == 0, 1., -1.) >= distance[i]
        need(np.array_equal(held, np.bincount(j[confirmed], minlength=len(t))), "IRECHECK_CLOSE_ORACLE")
    full = z["seen"].all(1)
    a, b = np.where(z["first"] > 0, z["first"], 13).T
    first = np.minimum(a, b)
    use = full & (first <= 12) & (np.arange(len(t)) + first < len(t))
    expect = np.select([a == b, b < a], [2, 1], default=0)
    need(np.array_equal(first[use], lead[use]) and np.array_equal(expect[use], kind[use])
         and np.array_equal(use, full & (lead > 0)), "IRECHECK_OLD_FIRST")
    return dict(complete_origins=int(use.sum()), already_hit_before_missing=int(((lead > 0) & ~full).sum()))


def coverage(side, counts, z):
    up, down, same = (counts > 0).T
    active = (side != 0)
    full = z["seen"].all(1)
    state = z["state"]
    report = dict(rows=len(side), origins=int(counts.sum()), distinct=int((up | down | same).sum()),
                  simultaneous=int(same.sum()), conflict=int((up & down & ~same).sum()),
                  agreed=int(active.sum()), repeats=int(counts[active].sum() - active.sum()),
                  incomplete=int((active & ~full).sum()), neither=int((active & full & (state == 0)).sum()),
                  ambiguous=int((active & full & (state == 5)).sum()),
                  scored=int((active & (ir.metrics.prefix.sides(z) >= 0)).sum()))
    need(report["distinct"] == report["agreed"] + report["simultaneous"] + report["conflict"]
         and report["agreed"] == sum(report[k] for k in ("scored", "incomplete", "neither", "ambiguous")),
         "IRECHECK_COVERAGE")
    return report


def loss_bounds(values, slots, wt):
    width = wt.shape[1]
    n = wt @ np.bincount(slots, minlength=width)
    if not (n > 0).all():
        return None
    total = wt @ np.bincount(slots, weights=values, minlength=width)
    return blocks.summary(float(values.mean()), total / n)


def supported(y, weeks):
    return all(k.sum() >= 100 and len(np.unique(weeks[k])) >= 8 for k in (y, ~y))


def panel(data, take, weights=None, *, detail=False):
    use = take & data["known"] & data["valid"]
    g, prior, y = data["shared"][use], data["prior"][use], data["first"][use] == 1
    report = previous.score.scored.score.binary(g, y)
    report["issued"] = int((take & data["valid"]).sum())
    weeks, slots = data["weeks"][use], data["slots"][use]
    report["supported"] = supported(y, weeks)
    if not len(y):
        return report
    stay = data["net"][use] == data["first"][use]
    hit = np.sign(g) == data["first"][use]
    report.update(continuations=int(stay.sum()), continuation_hits=int((hit & stay).sum()),
                  change_hits=int((hit & ~stay).sum()))
    for k, values in (("brier", np.square(prior - y)),
                      ("log_loss", -np.log(np.where(y, prior, 1 - prior)))):
        delta = (np.square(blocks.prob(g) - y) if k == "brier" else np.logaddexp(0., np.where(y, -g, g))) - values
        report["fit_" + k] = float(values.mean())
        need(abs(delta.mean() - (report[k] - values.mean())) < 1e-12, "IRECHECK_LOSS")
        report[k + "_delta"] = loss_bounds(delta, slots, weights) if weights is not None and report["supported"] else None
    if not detail:
        return report
    report["conditioned"] = previous.rank(data, take, weights)
    for k, raw in (("carry", data["net"][use]), ("hour", data["hour"][use])):
        ok = np.isfinite(raw)
        baseline = np.sign(raw) == data["first"][use]
        match = report[k] = turns.paired(hit[ok], baseline[ok], weeks[ok], slots[ok], weights)
        match["supported"] = supported(y[ok], weeks[ok])
        for label, side in (("up", y), ("down", ~y)):
            mask = ok & side
            match[label] = dict(n=int(mask.sum()), correct=int(hit[mask].sum()), reference=int(baseline[mask].sum()))
    return report


def verdict(pages, harm):
    need(set(pages) == set(score.pool.WINDOWS), "IRECHECK_WINDOWS")
    missing, stops, earlier = [], [], False
    for y, v in pages.items():
        if not v.get("n"):
            missing.append(y)
            continue
        primary = y in ("pooled", "2024")
        improved = True
        for k, _ in SIDES:
            r = v["conditioned"][k]
            if not r["supported"] or r["interval"] is None:
                missing.append(y + "_" + k)
                improved = False
            else:
                improved &= r["auc"] > .5
                if primary and r["interval"]["lo"] <= .5:
                    stops.append(y + "_auc_" + k)
        for loss in ("brier", "log_loss"):
            b = v[loss + "_delta"]
            if b is None:
                missing.append(y + "_" + loss)
                improved = False
            else:
                improved &= b["point"] < 0
                if primary and b["hi"] >= 0:
                    stops.append(y + "_" + loss)
        for control in ("carry", "hour"):
            c = v[control]
            if not c["supported"] or c["delta"] is None:
                missing.append(y + "_" + control)
            elif primary:
                if c["delta"]["lo"] <= 0:
                    stops.append(y + "_" + control)
                for k, _ in SIDES:
                    if c[k]["correct"] < c[k]["reference"]:
                        stops.append(y + "_" + control + "_" + k)
        earlier |= not primary and improved
    if not earlier:
        stops.append("earlier")
    if harm["worsening"]:
        stops.append("holm")
    return dict(status="UNRESOLVED" if missing else "FAIL" if stops else "DESCRIPTIVE_ONLY",
                missing=sorted(missing), stops=sorted(stops))


def collect(p, guard, *, with_held=False, with_change=False, with_lag=False):
    prior = read(p["iread_result"])
    key = ir.r.INDICATOR_CK
    ck = ir.a.load_named(p["inputs"][key], guard, prior["outputs"][key]["array_headers"])
    need(ir.w.digest(ck) == prior["checkpoint_sha256"], "IRECHECK_CHECKPOINT")
    predictions = {}
    for y, file in zip(ir.YEARS, ir.r.prior.grad.FILES, strict=True):
        cache = ir.a.load_named(p["inputs"][file], guard, ir.r.prior.grad.KEYS)
        rows, issue = cache["rows"], cache["issue"]
        tag = ir.tag_for(y, "control")
        need(score.scored.check.decade.year_axis(y, rows, issue) == p["axes"][y], "IRECHECK_AXIS")
        gap = ir.predict(cache["hidden"], {k[len(tag):]: v for k, v in ck.items() if k.startswith(tag)})
        predictions[y] = rows, issue, gap
    t, prices, m5 = score.hour.moves.size_source(p, guard)
    scale = ir.first.scale.checked_h1(t, prices)
    return replay(p, guard, prior, predictions, t, prices, m5, scale,
                  with_held=with_held, with_change=with_change, with_lag=with_lag)


def replay(p, guard, prior, predictions, t, prices, m5, scale, *,
           with_held=False, with_change=False, with_lag=False, with_state=False):
    frozen = ir.w.digest({y: v[-1] for y, v in predictions.items()})
    groups, folds, audit = {}, [], {}
    for y, (rows, issue, gaps) in predictions.items():
        entry = p["folds"][y]
        d = ir.a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        need(np.array_equal(t[rows], issue) and np.array_equal(rows, d["rows"]) and np.array_equal(issue, d["issue"])
             and np.all(np.diff(rows) == 1), "IRECHECK_ROWS")
        ir.first.scale.verify_context(t, prices, rows, m5, scale, d["context"])
        fit, later = ir.r.prior.split(issue, int(y))
        # Seal eligibility and observed side before calculating any subsequent outcomes.
        inputs = [(issue[s], prices[rows[s]], .75 * scale[0][rows[s]]) for s in (fit, later)]
        origins = np.zeros((len(gaps[later]), 12), bool) if with_change or with_lag else None
        pending = [clock(*inputs[0]), clock(*inputs[1], with_held=with_held, origins=origins)]
        if with_lag:
            lag = score_change(np.arange(len(origins)), origins, pending[1][0])
        if with_change:
            delta = score_change(gaps[later], origins, pending[1][0])
        if with_held:
            hit, multiplicity, held = pending[1]
            pending[1] = (hit, multiplicity)
            total = multiplicity.sum(1)
            strength = np.divide(2 * held - total, total, out=np.zeros(len(hit)), where=hit != 0)
            need(np.all(abs(strength) <= 1), "IRECHECK_CLOSE_RANGE")
            strength.setflags(write=False)
        birth = ir.w.digest({str(i): b for i, b in enumerate(v for pair in pending for v in pair)})
        end = int(ir.a.base.year_bounds(int(y))[1])
        old = score.hour.task.targets(t, prices, rows, scale[0][rows], cutoff=end)
        z, summary = ir.first.paths.retarget(t, prices, rows, scale[0], end, old)
        need(summary["target_sha256"] == prior["axis"][y]["target_sha256"], "IRECHECK_TARGET")
        side = ir.metrics.prefix.sides(z)
        previous.reconcile(gaps[fit], side[fit], prior["fit"][y]["control"])
        previous.reconcile(gaps[later], side[later], prior["fresh"]["pages"][y]["all"]["control"])
        book = audit[y] = dict(clock_sha256=birth, prior={})
        for k, sl, a, (observed, counts) in zip(("fit", "later"), (fit, later), inputs, pending, strict=True):
            target = {name: v[sl] for name, v in z.items()}
            book[k] = dict(**coverage(observed, counts, target), **verify_clock(
                *a, counts, target, held=held if with_held and k == "later" else None,
                elapsed=(lag, observed, origins) if with_lag and k == "later" else None,
                change=(gaps[later], delta, observed, origins) if with_change and k == "later" else None))
        prior_hit, hit = pending[0][0], pending[1][0]
        base = np.full(len(hit), np.nan)
        for k, sign in SIDES:
            known = (prior_hit == sign) & (side[fit] >= 0)
            n, up = int(known.sum()), int((side[fit][known] == 1).sum())
            need(0 < up < n and issue[fit][-1] + ir.r.prior.DAY < issue[later][0], "IRECHECK_PRIOR")
            base[hit == sign] = up / n
            book["prior"][k] = dict(n=n, up=up, p=up / n)
        past = turns.prev.past(t, prices[:, 3], rows[later])
        folds.append(dict(issue=issue[later], year=np.full(len(hit), int(y)), first=2 * side[later] - 1,
                          known=side[later] >= 0, valid=hit != 0, net=hit, shared=gaps[later], prior=base,
                          hour=np.where(past["valid"], past["net"], np.nan)))
        if with_held:
            folds[-1]["strength"] = strength
        if with_change:
            folds[-1]["change"] = delta
        if with_lag:
            folds[-1]["elapsed"] = lag
        if with_state:
            folds[-1]["state"] = np.where(z["seen"].all(1), z["state"], -1)[later]
        cuts = read(entry["plan"])
        groups[y] = {k: m[later] for k, m in blocks.masks(d, cuts["cuts"], cuts["limits"])}
        need(len(groups[y]) == 50 and groups[y]["all"].all() and
             birth == ir.w.digest({str(i): b for i, b in enumerate(v for pair in pending for v in pair)}),
             "IRECHECK_FROZEN")
    need(frozen == ir.w.digest({y: v[-1] for y, v in predictions.items()}), "IRECHECK_SCORES")
    return folds, groups, audit, frozen


def measure(p, guard):
    folds, groups, audit, frozen = collect(p, guard)
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    data["weeks"], data["slots"], weights = score.pool.stratified([f["issue"] for f in folds])
    masks = {k: np.concatenate([groups[y][k] for y in ir.YEARS]) for k in groups["2022"]}
    pages, contexts, months, tests = {}, {}, {}, {}
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else data["year"] == int(y)
        page = pages[y] = panel(data, take, weights, detail=True)
        contexts[y] = {}
        for name, mask in masks.items():
            cell = contexts[y][name] = page if name == "all" else panel(data, take & mask, weights)
            for loss in ("brier", "log_loss"):
                tests[(y, name, loss)] = cell.get(loss + "_delta")
        if y == "pooled":
            continue
        need(page["n"] == audit[y]["later"]["scored"] and page["issued"] == audit[y]["later"]["agreed"],
             "IRECHECK_COUNTS")
        for m, sl in ir.w._issue_months(data["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            months[m] = panel(data, at)
    for y, page in pages.items():
        cells = [v for m, v in months.items() if y == "pooled" or m.startswith(y)]
        for key in ("issued", "n", "correct", "up", "ties", "up_calls", "continuation_hits", "change_hits", "continuations"):
            need(sum(c.get(key, 0) for c in cells) == page.get(key, 0), "IRECHECK_MONTHS")
    adjusted = blocks.holm([x["p_worse"] if x else 1. for x in tests.values()])
    harm = dict(family=len(tests), estimable=sum(x is not None for x in tests.values()),
                worsening=[list(k) for k, v in zip(tests, adjusted, strict=True) if v <= .05])
    need(len(months) == 18 and harm["family"] == 400 and len(data["issue"]) == 106901
         and data["known"].sum() == 41637 and h.current_live_boot() == p["expected_boot"]
         and not guard["denied_attempts"] and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
         "IRECHECK_COMPLETE")
    return dict(pages=pages, months=months, contexts=contexts, coverage=audit, frozen_sha256=frozen,
                decision=verdict(pages, harm), holm=harm, model_forwards=0, gradient_calls=0, optimizer_updates=0,
                training_authorized=False, selection=False, dev_scored=False, test_data_used=False,
                scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "IRECHECK_ENTRY")
    post = read(ref(boot.irecheck_boot().post_path))
    h.fresh(post["observation"]["completed_utc"])
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
