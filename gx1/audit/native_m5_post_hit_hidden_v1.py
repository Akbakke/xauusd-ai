"""One strictly chronological residual readout per earlier-only TRAIN backbone."""

import numpy as np
from gx1.audit import native_m5_post_hit_clock_lag_v1 as lag
from gx1.audit import native_m5_post_hit_residual_v1 as residual

h, need, ref, read = lag.h, lag.need, lag.ref, lag.read
grad, pool, a, scored, blocks = lag.grad, lag.pool, lag.a, lag.scored, lag.blocks
run, boot, w = pool.first.fit.run, pool.first.fit.run.boot, grad.w
ROLE = "hread"
CK = "HIDDEN_READOUT.npz"
DAY = grad.DAY
SCOPE = "One fixed test of incremental +5 to +60 direction information in the 128 frozen hidden coordinates on later TRAIN months. No DEV or TEST, no change to the backbone, no tuning or scaling."


def recipe():
    return dict(
        role=ROLE,
        scope=SCOPE,
        backbones={str(k): v for k, v in zip(grad.YEARS, (276, 554, 831), strict=True)},
        split="For each year independently fit on all issued unequal known outcomes with UTC issue plus 24h strictly before July 1. Assess on July through December of that year. Require full maturity before next year. No use of event or later outcomes to select forecasts.",
        hypothesis="One linear correction without intercept can extract more direction information than the native marginal logit. Same regularized solver as PRESID, raw hidden states, unit weights, native log odds offset. No rolling centering.",
        solver="Start at zero independently. L2 is trace of initial fit-only mean logistic Hessian divided by 128. Four Newton updates in float64. Fixed 0.5 call threshold. Save and reload all coefficients before scoring later months.",
        preservation="Replace only +60 conditional UP versus DOWN mass. Equality mass, first and both ordered events unchanged. No change to issued forecasts or inputs.",
        uncertainty="Paired moving blocks of four consecutive UTC weeks stratified by year. Unadjusted two-sided 95 percent intervals. Both calls and outcomes on each side require 100 rows and eight weeks.",
        draws=blocks.DRAWS,
        seed=blocks.SEED,
        decision="In every year and pooled require higher AUC and lower Brier and log loss than the native head. In 2024 and pooled all three intervals must exclude zero in favor. Neither side loss, ordered-event loss, balanced accuracy, number correct, absolute call bias or mean monthly absolute call bias may deteriorate. No fewer correct ordered cases. Unsupported is inconclusive. Also report both recalls and separate prior, PCONTRAST and longer-history controls. No selection or automatic follow-up.",
        limits="Earlier-only features, reused TRAIN diagnostic. The different 1109 and full PCONTRAST references already saw these years. Do not use them as held-out controls. No independent or economic claim.",
    )


def frozen(policy, ctx):
    lane = pool.first.pcfit.ten.previous(ctx, policy)
    plan = read(lane["plan"], lag.PLAN)
    out = read(lane["result"], lag.ROOT / "RESULT.json")
    folds, inputs, evidence = lag.frozen(policy)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    prog = goal["direction_program"]
    need(
        plan["protocol"] == lag.protocol()
        and plan["folds"] == folds
        and plan["inputs"] == inputs
        and plan["evidence"] == evidence
        and lane["result"]
        == goal["evidence"]["post_hit_clock_lag"]["result"]
        == prog["decade"]["clock_lag_evidence"]
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and out["decision"] == grad.verdict(out["pages"])
        and out["decision"]["status"] == "FAIL"
        and not any(
            out[k] for k in ("optimizer_updates", "dev_scored", "test_data_used", "scaling_authorized")
        )
        and not prog["launch_authority"]
        and not prog["regime_robustness"]["scale_authority"]
        and not prog["decade"]["scaling_authorized"]
        and prog["decade"]["one_epoch_gate"] == pool.first.pcfit.ten.evaluation()
        and goal["automatic_offline"]["train_on_train"],
        "HREAD_SOURCE",
    )
    files = [f["file"] for f in folds.values()] + list(grad.FILES)
    need(len(set(files)) == 6 and set(folds) == set(recipe()["backbones"]), "HREAD_FILES")
    for k, fold in folds.items():
        arm = read(fold["plan"])["arms"]["recent"]
        need(
            arm["steps"] == recipe()["backbones"][k]
            and read(arm["plan"])["chronology"][k]["recent"]["last_target_maturity_ns"]
            < fold["axis"]["first_issue_ns"],
            "HREAD_BACKBONE",
        )
    evidence.extend(
        [
            ctx.previous_terminal,
            lane["plan"],
            lane["result"],
            lane["final_archive"],
            plan["parent_plan"],
            plan["parent_result"],
            plan["parent_final"],
        ]
    )
    return lane, folds, {f: inputs[f] for f in files}, evidence


def make():
    name = run.ROLES[ROLE]
    ctx = boot.passage_boot(name)
    qr = ref(ctx.qual_path)
    q = read(qr)
    head = q["source_commit"]
    h.head_clear(head)
    need(
        q["name"] == name
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and not q["real_models_or_data_loaded"]
        and q["cases_passed"] > 0
        and q["recipe"] == recipe()
        and q["evaluation"] == pool.first.pcfit.ten.evaluation()
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"]),
        "HREAD_QUALIFICATION",
    )
    reboot = ref(ctx.post_path)
    proof = boot.require_current_boot(reboot, source_commit=head, source_qualification=qr, context=ctx)
    rt = ref(run.side(name, "RUNTIME"))
    live = read(rt)
    run.cuda.core.future_cuda_require_runtime(live)
    lane, folds, inputs, evidence = frozen(read(ref(h.POLICY)), ctx)
    need(
        live["source_commit"] == head
        and all(live[k] == proof["after"][k] for k in ("wsl_boot_id", "physical_windows_boot_id")),
        "HREAD_BOOT",
    )
    return dict(
        schema="gx1_prior_hidden_readout_v1",
        name=name,
        role=ROLE,
        source_commit=head,
        qualification=qr,
        previous_terminal=ctx.previous_terminal,
        previous_result=lane["result"],
        parent_final=lane["final_archive"],
        reboot=reboot,
        runtime=rt,
        metadata=dict(runtime=live),
        evidence=evidence,
        inputs=inputs,
        output_root=str(h.EVIDENCE / name),
        output_names=[CK],
        folds=folds,
        trajectory=dict(recipe=recipe(), evaluation=pool.first.pcfit.ten.evaluation()),
        updates_per_arm=residual.STEPS,
        full_epoch=False,
        maximum_invocations=1,
        execution=dict(guard_limits=run.limits(ROLE), memory="20G", swap="512M", job_class="trainer"),
        TEST_authorized=False,
        scaling_authorized=False,
        dev_scored=False,
        selection=False,
    )


def split(issue, year):
    cut = int(np.datetime64(f"{year}-07-01", "ns").astype(np.int64))
    lo, hi, _ = a.base.year_bounds(year)
    need(
        year in grad.YEARS
        and issue.ndim == 1
        and issue.dtype == np.int64
        and len(issue) > 1
        and lo <= issue[0]
        and issue[-1] + DAY < hi
        and (np.diff(issue) > 0).all(),
        "HREAD_YEAR",
    )
    first, last = map(int, np.searchsorted(issue, [cut - DAY, cut]))
    need(0 < first <= last < len(issue) and issue[first - 1] + DAY < cut <= issue[last], "HREAD_PURGE")
    return slice(0, first), slice(last, None)


def fit_prefix(d, hidden, sl):
    side = d["side"][sl]
    keep = side > 0
    y = side[keep] == 1
    need(np.isin(side, [-1, 0, 1, 2]).all() and d["issued"][sl][keep].all(), "HREAD_LABELS")
    x = hidden[sl][keep].astype(np.float64)
    need(x.shape == (len(y), residual.WIDTH), "HREAD_WIDTH")
    return residual.fit(x, y, np.ones(len(y)), d["recent"][sl][keep].astype(np.float64))


def predict(raw, hidden, prob, beta):
    need(
        hidden.shape == (len(raw), residual.WIDTH)
        and beta.shape == (residual.WIDTH,)
        and np.isfinite(hidden).all()
        and np.isfinite(beta).all()
        and np.allclose(raw, np.log(prob[:, 1]) - np.log(prob[:, 2]), rtol=0, atol=1e-12),
        "HREAD_RAW",
    )
    gap = raw + hidden.astype(np.float64) @ beta
    corrected = residual.level.replace_side(prob, gap)
    need(
        np.array_equal(prob[:, 0], corrected[:, 0])
        and np.allclose(np.log(corrected[:, 1]) - np.log(corrected[:, 2]), gap, rtol=0, atol=1e-12),
        "HREAD_MASS",
    )
    return gap


def summary(d, wt):
    valid = d["side"] > 0
    x = grad.summary(dict(d, trial=d["candidate"], control=d["recent"], original=d["recent"]), wt)
    ordered = valid & np.isin(d["state"], [5, 6])
    x["ordered_scores"] = grad.previous.scores(d, ordered)
    need(
        x["scores"].pop("original") == x["scores"]["control"] and d["issued"][valid].all(), "HREAD_CONTROL"
    )
    return x


def decision(pages, months):
    stops = grad.verdict(pages)["stops"]
    for key, p in pages.items():
        if p["scores"]["trial"]["correct"] < p["scores"]["control"]["correct"]:
            stops.append(key + "_accuracy")
        if p["ordered_scores"]["candidate"]["correct"] < p["ordered_scores"]["recent"]["correct"]:
            stops.append(key + "_ordered_correct")
        group = [v for m, v in months.items() if key == "pooled" or m.startswith(key + "-")]
        need(len(group) == (18 if key == "pooled" else 6), "HREAD_MONTHS")

        def bias(k):
            return sum(abs(x[k]["up_bias"]) for x in group) / len(group)

        if bias("candidate") > bias("recent"):
            stops.append(key + "_monthly_bias")
    return dict(status="FAIL" if stops else "TRAIN_ONLY", stops=stops)


def measure(p, guard):
    need(
        p["role"] == ROLE
        and p["trajectory"]["recipe"] == recipe()
        and p["output_names"] == [CK]
        and p["updates_per_arm"] == residual.STEPS == 4
        and not any(
            p[k] for k in ("selection", "dev_scored", "TEST_authorized", "full_epoch", "scaling_authorized")
        ),
        "HREAD_PLAN",
    )
    data, coeff, trace = {}, {}, {}
    for year, file in zip(grad.YEARS, grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, grad.KEYS)
        need(
            all(np.array_equal(d[k], cache[k]) for k in ("issue", "rows"))
            and scored.check.decade.digest(d["issue"]) == entry["axis"]["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == entry["axis"]["source_rows_sha256"],
            "HREAD_AXIS",
        )
        signature = (w.digest(d), w.digest(cache))
        fit, later = split(d["issue"], year)
        coeff["beta_" + key], trace[key] = fit_prefix(d, cache["hidden"], fit)
        data[key] = d, cache, fit, later, signature
    need(
        set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"],
        "HREAD_INPUTS",
    )
    item = a.save(p, CK, coeff)
    back = a.load_named(item["arrays"], guard, tuple(coeff))
    digest = w.digest(coeff)
    need(w.digest(back) == digest, "HREAD_READBACK")
    pages, months, axis = {}, {}, {}
    rows = []
    for key, (d, cache, fit, later, signature) in data.items():
        year = int(key)
        beta = back["beta_" + key]
        beta.setflags(write=False)
        pred = predict(d["recent"], cache["hidden"], cache["probs"], beta)
        need(
            scored.tables(d, year) == read(p["folds"][key]["result"])["table"]
            and signature == (w.digest(d), w.digest(cache)),
            "HREAD_MATCH",
        )
        sample = {
            k: d[k]
            for k in ("recent", "history", "pcontrast", "recent_prior", "side", "issued", "state", "issue")
        }
        sample["candidate"] = pred
        mask = np.arange(len(pred)) < fit.stop
        trace[key]["fit_scores"] = grad.previous.scores(sample, mask & (d["side"] > 0))
        axis[key] = dict(
            total=len(pred),
            fit=fit.stop,
            purged=later.start - fit.stop,
            later=len(pred) - later.start,
            last_fit_mature=int(d["issue"][fit.stop - 1] + DAY),
            first_assessed=int(d["issue"][later.start]),
            last_issue=int(d["issue"][-1]),
            last_mature=int(d["issue"][-1] + DAY),
        )
        row = {k: v[later] for k, v in sample.items()}
        rows.append(row)
        for m, sl in w._issue_months(row["issue"], year).items():
            if sl.stop > sl.start:
                need(sl.start >= 0 and m >= f"{year}-07", "HREAD_CALENDAR")
                months[m] = grad.previous.scores({k: v[sl] for k, v in row.items()}, row["side"][sl] > 0)
    _, slots, wt = pool.stratified([d["issue"] for d in rows])
    cursor = 0
    for key, row in zip(data, rows, strict=True):
        n = len(row["issue"])
        x = slots[cursor : cursor + n]
        row["week"] = x
        pages[key] = summary(dict(row, week=x - x[0]), wt[:, x[0] : x[-1] + 1])
        cursor += n
    joint = {k: np.concatenate([d[k] for d in rows]) for k in rows[0]}
    pages["pooled"] = summary(joint, wt)
    need(
        w.digest(back) == digest
        and not guard["denied_attempts"]
        and sum(m["recent"]["n"] for m in months.values()) == pages["pooled"]["scores"]["control"]["n"],
        "HREAD_COMPLETE",
    )
    return dict(
        role=ROLE,
        trajectory=p["trajectory"],
        outputs={CK: item},
        checkpoint_sha256=digest,
        trace=trace,
        axis=axis,
        pages=pages,
        months=months,
        decision=decision(pages, months),
        matched_inputs_unchanged=True,
        equal_unchanged=True,
        first_and_turn_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=residual.STEPS,
        optimizer_updates=len(data) * residual.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
