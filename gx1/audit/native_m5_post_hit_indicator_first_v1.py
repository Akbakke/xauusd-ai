"""Matched TRAIN readout of closed indicator values and frozen chronological states."""

import numpy as np

from gx1.audit import native_m5_post_hit_h1_t75_first_score_v1 as first
from gx1.audit import native_m5_post_hit_indicator_inputs_v1 as direct

score, turns = first.score, first.turns
r, a, w, metrics = score.rolling.r, score.a, score.w, score.metrics
need, read, h = first.need, first.read, first.h
YEARS = metrics.YEARS
SOURCES = {
    "h1_t75_first_score": (first.NAME, "3f6c8313586385059138c45f7843065434bc3c24b020f69e56080b9fd0c9f2e8"),
    "clock_grad": (r.prior.grad.NAME, "ea3afab10abda69975903dcb16656559f6a2dd798b154ccc78a41d02664fa1b2"),
    "h1read": (r.boot.H1READ, "7dfb7a9804900e8f71a6a830ed0bd1c1fc47b60028f7c66662111b4e7f146166"),
}


def recipe():
    return dict(
        role=r.INDICATOR,
        scope="IREAD 001. Can the latest closed indicators predict first direction better than the frozen chronological states on the same later TRAIN rows? Reused development years only.",
        target=first.labels.protocol()["side"],
        split="2022, 2023, 2024 separately. Fit only unique firsts with issue plus 24h strictly before July 1 UTC. Predict July to December through the original cutoff before producing their labels. No pooling across years for learning.",
        control="control is the 128 CLOCK_GRAD 002 coordinates from the original sequence frozen before each year. shared is the complete direct indicator matrix from the same provider. All five close clocks, eight families and D1. Remove exact shared aliases once. Keep indicator masks. Representation width differs.",
        width=direct.WIDTH,
        fit="One paired ridge logistic fit per year. Identical fit rows, empirical log odds offset, fit-only z scores, observed range values only, masked ranges zero after standardization, unit scale for constants. Same curvature ridge and 12 zero-start Newton steps with guarded Armijo fallback. Require gradient below 1e-9. Read back before scoring. No sequence updates.",
        primary="Apply the locked first-direction probability, support, calibration, bias and post-move tests against frozen-state readout and fit prevalence on the 18 later months. Require pooled and 2024 AUC and balanced accuracy above 0.5 and control. Both recalls positive each year and no loss pooled or 2024. Brier and log loss below both controls pooled, 2024 and one earlier year. All four pooled one-sided upper bounds below zero.",
        direction="Strict signs, zero misses. Apply H1_T75_TURNS on matching histories against the preceding hour sign and frozen readout. Require positive lower 95% accuracy and both-correct reversal differences pooled and in 2024, no deterioration in either recall, reversal order or continuation. Require at least 100 cases and 8 weeks per endpoint per year.",
        uncertainty="Paired four-week moving blocks within years, 10000 draws, seed 20261221. Retain all 50 groups. Holm harm check at 5 percent on the two probability losses in each supported group and window, unavailable cells retained with p=1.",
        stop="Conjunction only. Unsupported required endpoints unresolved. At most a diagnostic TRAIN finding. No threshold, filter, seed selection, refit, DEV, TEST, scaling or trading.",
    )


def sources(policy, ctx):
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    dec = program["decade"]
    need(
        dec["iread_gate"] == recipe() and goal["automatic_offline"]["train_on_train"]
        and not (program["launch_authority"] or dec["scaling_authorized"] or program["regime_robustness"]["scale_authority"])
        and (turns.blocks.SEED, turns.blocks.BLOCK, turns.blocks.DRAWS) == (20261221, 4, 10000),
        "IREAD_GATE",
    )
    links, plans, results, evidence = {}, {}, {}, []
    for key, (name, digest) in SOURCES.items():
        term = dict(path=str(h.EVIDENCE / name / "TERMINAL.json"), sha256=digest)
        lane = links[key] = score.scored.check.closed(policy, name, term)
        p = plans[key] = read(lane["plan"])
        out = results[key] = read(lane["result"])
        need(
            lane["result"] == dec[key + "_evidence"] == goal["evidence"]["post_hit_" + key]["result"]
            and p["name"] == name and p["maximum_invocations"] == 1 and not p["TEST_authorized"]
            and out["plan"] == lane["plan"] and out["claim"] == lane["claim"] and out["source_unchanged"]
            and not (out["test_data_used"] or out["dev_scored"] or out["scaling_authorized"]),
            "IREAD_CHAIN:" + key,
        )
        first.diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=name)
        evidence.extend((term, lane["plan"], lane["result"], lane["final_archive"]))
    lane, old, out = (v["h1_t75_first_score"] for v in (links, plans, results))
    hidden, split = plans["clock_grad"], plans["h1read"]
    cache = results["clock_grad"]
    need(
        lane["terminal"] == ctx.previous_terminal == work["latest_terminal"]
        and old["protocol"] == first.protocol() and out["decision"]["status"] == "FAIL"
        and out["control_exact"] and out["model_weights_unchanged"] and not out["optimizer_updates"]
        and old["axes"] == hidden["axes"] and old["snapshot"] == hidden["snapshot"]
        and cache["predictions_identical"]
        and cache["model_weights_unchanged"] and cache["optimizer_updates"] == 0
        and old["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
        and read(old["snapshot"])["archive"] == old["inputs"]["archive"]
        and set(old["axes"]) == set(YEARS),
        "IREAD_ANCHOR",
    )
    inputs = {k: v for k, v in old["inputs"].items() if k.startswith("year=") or k == "archive"}
    evidence.extend((old["snapshot"], old["source_spec"]["manifest"]))
    for y, file in zip(YEARS, r.prior.grad.FILES, strict=True):
        fold = old["folds"][y]
        key, axis = fold["file"], old["axes"][y]
        arm = read(fold["plan"])["arms"]["recent"]
        meta = cache["outputs"][file]
        hdr = meta["array_headers"]
        need(
            hidden["folds"][y] == split["folds"][y] == {k: fold[k] for k in split["folds"][y]}
            and fold["axis"] == axis and arm["steps"] == r.prior.recipe()["backbones"][y]
            and read(arm["plan"])["chronology"][y]["recent"]["last_target_maturity_ns"] < axis["first_issue_ns"]
            and old["inputs"][key] == split["inputs"][key] == hidden["inputs"][key]
            and meta["arrays"] == split["inputs"][file]
            and hdr["hidden"]["shape"] == [axis["rows"], 128]
            and hdr["rows"]["sha256"] == axis["source_rows_sha256"]
            and hdr["issue"]["sha256"] == axis["issue_ns_sha256"],
            "IREAD_AXIS:" + y,
        )
        inputs.update({file: meta["arrays"], key: old["inputs"][key]})
        evidence.extend((fold["plan"], fold["result"], arm["plan"]))
    need(len(inputs) == len({i["path"] for i in inputs.values()}) == 23, "IREAD_INPUTS")
    return lane, dict(old, hidden_result=links["clock_grad"]["result"], split_result=links["h1read"]["result"]), inputs, evidence


def normalize(x, center, scale, ranges):
    z = (x - center) / scale
    for j, mask in ranges:
        z[x[:, mask] == 0, j] = 0
    need(np.isfinite(z).all(), "IREAD_NORMALIZED")
    return z


def fit(x, side, ranges=()):
    need(x.ndim == 2 and side.shape == (len(x),) and np.isin(side, (-1, 0, 1)).all(), "IREAD_FIT_AXIS")
    mask = side >= 0
    v = x[mask].astype(np.float64)
    y = side[mask] == 1
    need(len(y) > v.shape[1] and y.any() and not y.all() and np.isfinite(v).all(), "IREAD_FIT_SUPPORT")
    mu, sd = v.mean(0), v.std(0)
    for j, observed in ranges:
        need(np.isin(v[:, observed], (0, 1)).all(), "IREAD_RANGE_MASK")
        ok = v[v[:, observed] == 1, j]
        mu[j], sd[j] = (ok.mean(), ok.std()) if len(ok) else (0., 0.)
    constant = sd == 0
    sd[constant] = 1.
    prior = np.log(y.mean() / (1 - y.mean()))
    beta, trace = r.solver.fit(normalize(v, mu, sd, ranges), y, np.ones(len(y)), np.full(len(y), prior),
                               steps=r.STEPS, backtrack=True)
    need(np.all(beta[constant] == 0), "IREAD_FLAT_COLUMN")
    return dict(mu=mu, sd=sd, beta=beta, prior=np.array([prior])), dict(
        trace, constants=int(constant.sum()), nonzero=int(np.count_nonzero(beta)), width=len(beta)
    )


def tag_for(y, arm):
    need(y in YEARS and arm in metrics.ARMS, "IREAD_TAG")
    return f"first_{y}_{arm}_"


def predict(x, ck, ranges=()):
    z = normalize(x, ck["mu"], ck["sd"], ranges)
    gap = z @ ck["beta"] + ck["prior"][0]
    need(np.isfinite(gap).all() and gap.shape == (len(x),), "IREAD_LOGITS")
    return gap

def linked_record(issue, z, gaps, past):
    side = metrics.prefix.sides(z)
    known = side >= 0
    truth = np.where(known, 2 * side - 1, 0)
    lead = np.where(known, np.where(side == 1, z["first"][:, 0], z["first"][:, 1]), 0)
    i, j = turns.links(issue, truth, lead)
    step = np.zeros(len(issue), np.int64)
    step[i] = j - i
    return dict(issue=issue, step=step, first=truth, known=known, full=z["seen"].all(1),
                valid=past["valid"], sign=past["net"], control=gaps[:, 0], shared=gaps[:, 1])


def comparisons(folds):
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    data["weeks"], data["slots"], weights = score.pool.stratified([f["issue"] for f in folds])
    result = {}
    for k in ("control", "sign"):
        paired = dict(data, net=data[k])
        idx, linked, events = turns.samples(paired)
        pages = {}
        for y in score.pool.WINDOWS:
            take = np.ones(len(idx), bool) if y == "pooled" else data["year"] == int(y)
            pages[y] = turns.evaluate(paired, take, idx, linked, events, weights)
        result[k] = dict(pages=pages, decision=turns.verdict(pages))
    return result


def harm(fresh, folds, masks):
    """Keep unsupported panels in the family. Use identical resamples for all groups."""
    _, slots, weights = score.pool.stratified([f["issue"] for f in folds])
    data = {k: np.concatenate([f[k] for f in folds]) for k in ("year", "state", "prior", "gaps")}
    tests = {}
    for y, page in fresh["pages"].items():
        year = np.ones(len(slots), bool) if y == "pooled" else data["year"] == int(y)
        for group, cell in page.items():
            use = year & np.concatenate([masks[i][group] for i in YEARS])
            need(use.sum() == cell["rows"], "IREAD_GROUP_ROWS")
            bounds = {}
            if cell["supported"]:
                bounds = metrics.paired_bounds(data["state"][use], data["gaps"][use], data["prior"][use],
                                               slots[use], weights)
            for loss in metrics.LOSSES:
                b = bounds.get(loss)
                if b is not None:
                    need(abs(b["point"] - cell["shared"][loss] + cell["control"][loss]) < 1e-11, "IREAD_DELTA")
                tests[(y, group, loss)] = b
    adjusted = turns.blocks.holm([v["p_worse"] if v else 1.0 for v in tests.values()])
    return dict(family=len(tests), estimable=sum(v is not None for v in tests.values()),
                worsening=[list(k) for k, p in zip(tests, adjusted, strict=True) if p <= .05])


def verdict(fresh, matched, holm):
    tests = dict(probability=metrics.decision(fresh["pages"], fresh["months"], fresh["bounds"], later_half=True))
    need(tests["probability"] == fresh["decision"] and set(matched) == {"control", "sign"}, "IREAD_PRIMARY")
    for k, v in matched.items():
        tests[k] = turns.verdict(v["pages"])
        need(tests[k] == v["decision"], "IREAD_REFERENCE")
    stops = [k + "_" + reason for k, test in tests.items() for reason in test["stops"]]
    missing = [k + "_" + reason for k, test in tests.items() for reason in test["missing"]]
    if holm["worsening"]:
        stops.append("holm")
    return dict(status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
                missing=sorted(missing), stops=sorted(stops))


def inputs(p, guard):
    provider = score.scored.check.load_provider(p, "archive", guard)
    split = read(p["split_result"])["axis"]
    previous = read(p["previous_result"])
    hidden = read(p["hidden_result"])["outputs"]
    matrices, clocks, proof = {}, {}, {}
    for y, file in zip(YEARS, r.prior.grad.FILES, strict=True):
        axis = p["axes"][y]
        rows, issue = score.scored.check.axis_rows(axis, int(y), provider, False)
        sl, later = r.prior.split(issue, int(y))
        cache = a.load_named(p["inputs"][file], guard, r.prior.grad.KEYS)
        need(
            score.scored.check.check_tails(provider, rows, issue) == previous["tails"][y]
            and p["inputs"][file] == hidden[file]["arrays"]
            and np.array_equal(rows, cache["rows"]) and np.array_equal(issue, cache["issue"])
            and cache["hidden"].shape == (len(rows), 128) and np.isfinite(cache["hidden"]).all()
            and (sl.stop, later.start - sl.stop, len(rows) - later.start, int(issue[later.start]),
                 int(issue[sl.stop-1]) + r.prior.DAY) == tuple(split[y][k] for k in
                 ("fit", "purged", "later", "first_assessed", "last_fit_mature")),
            "IREAD_INPUTS:" + y,
        )
        x, proof[y] = direct.indicator_matrix(provider, rows, issue)
        matrices[y] = (cache["hidden"], x)
        clocks[y] = rows, issue, sl, later
    need(len({v["column_sha256"] for v in proof.values()}) == 1, "IREAD_COLUMNS")
    return matrices, clocks, proof


def measure(p, guard):
    need(p["role"] == r.INDICATOR and p["trajectory"]["recipe"] == recipe()
         and p["output_names"] == [r.INDICATOR_CK] and p["updates_per_arm"] == r.STEPS == 12
         and not any(p[k] for k in ("TEST_authorized", "full_epoch", "selection", "dev_scored", "scaling_authorized")),
         "IREAD_PLAN")
    matrices, clocks, proof = inputs(p, guard)
    t, prices, m5 = score.hour.moves.size_source(p, guard)
    scale = first.scale.checked_h1(t, prices)
    atr = scale[0]
    checkpoint, trace, priors, fit_side = {}, {}, {}, {}
    ranges = ((), direct.range_pairs())
    for y, (rows, issue, fit_rows, later) in clocks.items():
        cut = int(np.datetime64(y + "-07-01", "ns").astype(np.int64))
        stop = int(np.searchsorted(t, cut))
        train = rows[fit_rows]
        need(np.array_equal(t[rows], issue) and t[train[-1]] + r.prior.DAY < cut <= issue[later.start],
             "IREAD_PURGE")
        # Only the pre-July tape can supply labels to the fit.
        z = score.hour.task.targets(t[:stop], prices[:stop], train, .75 * atr[train], cutoff=cut)
        side = fit_side[y] = metrics.prefix.sides(z)
        priors[y] = float(side[side >= 0].mean())
        trace[y] = {}
        for k, x, pairs in zip(metrics.ARMS, matrices[y], ranges, strict=True):
            ck, trace[y][k] = fit(x[fit_rows], side, pairs)
            checkpoint.update({tag_for(y, k) + key: v for key, v in ck.items()})
        print("IREAD fitted", y, len(train), flush=True)
    output = a.save(p, r.INDICATOR_CK, checkpoint)
    saved = a.load_named(output["arrays"], guard, tuple(checkpoint))
    digest = w.digest(checkpoint)
    need(digest == w.digest(saved), "IREAD_RELOAD")
    logits = {}
    for y in YEARS:
        predictions = []
        for k, x, pairs in zip(metrics.ARMS, matrices.pop(y), ranges, strict=True):
            tag = tag_for(y, k)
            ck = {key.removeprefix(tag): v for key, v in saved.items() if key.startswith(tag)}
            if k == "shared":
                proof[y]["coefficients"] = direct.coefficient_coverage(ck["beta"], proof[y]["d1"]["columns"])
            predictions.append(predict(x, ck, pairs))
        logits[y] = np.column_stack(predictions)
    frozen = w.digest(logits)
    # No second-half labels or paired outcomes enter either predictor.
    arrays, masks, forecasts, targets, moves, folds, training, axis = {}, {}, {}, {}, {}, [], {}, {}
    reduced = read(p["previous_result"])["reduced"]
    for y, (rows, issue, sl, later) in clocks.items():
        fold = p["folds"][y]
        d = a.load_named(p["inputs"][fold["file"]], guard, score.pair.KEYS)
        need(np.array_equal(d["issue"], issue) and np.array_equal(d["rows"], rows)
             and score.scored.tables(d, int(y)) == read(fold["result"])["table"], "IREAD_PAIRED")
        first.scale.verify_context(t, prices, rows, m5, scale, d["context"])
        end = int(a.base.year_bounds(int(y))[1])
        old = score.hour.task.targets(t, prices, rows, atr[rows], cutoff=end)
        need(w.digest(old) == p["frozen_targets"][y], "IREAD_OLD_TARGET")
        z, summary = first.paths.retarget(t, prices, rows, atr, end, old)
        need(summary == reduced[y] and np.array_equal(metrics.prefix.sides(z)[sl], fit_side[y]), "IREAD_TARGETS")
        cut = read(fold["plan"])
        masks[y] = {k: mask[later] for k, mask in score.blocks.masks(d, cut["cuts"], cut["limits"])}
        need(len(masks[y]) == 50, "IREAD_PANELS")
        arrays[y] = dict(issue=issue[later])
        targets[y] = {k: v[later] for k, v in z.items()}
        forecasts[y] = logits[y][later]
        past = score.rolling.previous_move(issue, rows, prices, atr)
        moves[y] = past[later]
        prev = turns.prev.past(t, prices[:, 3], rows[later])
        link = linked_record(issue[later], targets[y], forecasts[y], prev)
        state = np.where(z["seen"].all(1), z["state"], -1)
        n = len(issue[later])
        link.update(year=np.full(n, int(y)), state=state[later], prior=np.full(n, priors[y]), gaps=forecasts[y])
        folds.append(link)
        weeks = score.pool.stratified([issue[sl]], draws=1)[0]
        training[y] = metrics.panel(state[sl], logits[y][sl], priors[y], past[sl], weeks, strict=True)
        axis[y] = dict(fit=sl.stop, purged=later.start-sl.stop, later=n, first_later=int(issue[later.start]),
                       last_fit_mature=int(issue[sl.stop-1])+r.prior.DAY, last_issue=int(issue[-1]),
                       target_sha256=summary["target_sha256"])
    fresh = metrics.evaluate(arrays, masks, forecasts, targets, moves, priors, strict=True, later_half=True)
    matched = comparisons(folds)
    for y, pages in fresh["pages"].items():
        panel = pages["all"]
        months = [v for k, v in fresh["months"].items() if y == "pooled" or k.startswith(y)]
        for key in ("rows", "n", "up", "down", "incomplete"):
            need(panel[key] == sum(v[key] for v in months), "IREAD_COUNTS")
        for arm in metrics.ARMS:
            for k in ("correct", "calls_up", "ties"):
                need(panel[arm][k] == sum(v[arm][k] for v in months if v["n"]), "IREAD_CALLS")
        reference = matched["control"]["pages"][y]["metrics"]
        baseline = matched["sign"]["pages"][y]["metrics"]
        need(all((x["n"], x["shared"]) == (baseline[k]["n"], baseline[k]["shared"])
                 for k, x in reference.items()), "IREAD_MATCHED_PAIRS")
    holm = harm(fresh, folds, masks)
    need(w.digest(logits) == frozen and w.digest(saved) == digest and not guard["denied_attempts"]
         and fresh["pages"]["pooled"]["all"]["rows"] == 106901 and holm["family"] == 400, "IREAD_COMPLETE")
    return dict(role=p["role"], trajectory=p["trajectory"], outputs={r.INDICATOR_CK: output},
                checkpoint_sha256=digest, logits_sha256=frozen, axis=axis, inputs_verified=proof, trace=trace,
                fit=training, fresh=fresh, matched=matched, holm=holm, decision=verdict(fresh, matched, holm),
                native_forwards=0, sequence_updates=0, updates_per_arm=r.STEPS, optimizer_updates=6*r.STEPS,
                full_epoch=False, selection=False, dev_scored=False, test_data_used=False, scaling_authorized=False,
                economic_edge_proven=False, independent_confirmation=False)
