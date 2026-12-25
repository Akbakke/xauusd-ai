"""One change to the frozen-state readout. Only observed rechecks contribute to the fit loss."""

import numpy as np
from threadpoolctl import threadpool_limits
from gx1.audit import native_m5_post_hit_hit_lag_v1 as lag

paired, check, score = lag.prev, lag.check, lag.score
ir, blocks, boot, need, read = check.ir, check.blocks, check.boot, check.need, check.read
r, w, h, metrics, precision = ir.r, ir.w, ir.h, ir.metrics, paired.precision
ROLE, CK = r.RECHECK, r.RECHECK_CK
FIT_ROWS = {"2022": 3041, "2023": 3029, "2024": 3064}
REFERENCES = {
    "hit_lag": (lag.NAME, boot.RFIT_PARENT),
    "irecheck": (
        check.NAME,
        dict(
            path=str(check.ROOT / "TERMINAL.json"),
            sha256="7fa9a2a01c8db91564e6906a4cb2d9af8c008e59e18db0a2d242c136f4dbe0d5",
        ),
    ),
    "iread": (boot.IREAD, check.previous.PARENT),
}
RISKS = tuple(scope + "_" + metric for scope in ("all", "recheck") for metric in (*metrics.LOSSES, "error"))


def recipe():
    return dict(
        role=ROLE,
        replay="One BLAS thread for both inference paths, exactly as IRECHECK. Unchanged eight-thread trainer for coefficient estimation. Reject nonidentical reference before specialist fit.",
        scope="RFIT 003. Does learning only at observed first passages improve the next hour after a hit? Reused TRAIN 2022-24 only. No DEV, TEST, model selection, threshold changes, additional fits, trading or scaling.",
        target=check.protocol()["target"],
        clock=check.protocol()["clock"],
        split=ir.recipe()["split"],
        fit_rows=FIT_ROWS.copy(),
        change="Restrict mean logistic loss to eligible unique rechecks with resolved first direction. Reuse the 128 frozen chronological coordinates, all-issue fit normalization, prior log odds and exact ridge from the original control. Verify independently on all fit firsts. Zero start, 12 Newton steps with identical line search per year. Three fits. No sequence updates. Save and read back before later labels.",
        reference="Use original IREAD control logits and IRECHECK conditional prior, continuation and trailing hour on identical rows. All 106901 later issues remain, with 41637 unique firsts, 16248 agreed clocks and 9644 resolved rechecks.",
        gate=check.protocol()["gate"],
        extra="Conjunction. Also require later pooled and 2024 paired 95 percent lower limits above zero for accuracy and side-specific AUC gains vs IREAD, upper limits below zero for Brier and log loss deltas. No UP, DOWN, change or continuation recall loss vs IREAD. Improve both losses and both conditional AUCs vs IREAD and beat previous-side prior on both losses and AUC 0.5 on both sides simultaneously in one earlier year. On all M5 firsts require no worse Brier, log loss, accuracy or AUC vs control pooled and 2024.",
        uncertainty="At issue time, paired 4-week moving blocks within each year, seed 20261221. 10000 common draws for intervals. Single Holm family at 5 percent on higher Brier, log loss and direction error vs frozen control across 50 fixed groups x 4 windows x all and rechecks. 1000000 draws including original 10000. Unsupported or empty cells remain as p=1. Any adjusted worsening stops. Show weakest covered cells. A pass would be exploratory TRAIN evidence only.",
    )


def sources(policy, ctx):
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    dec = program["decade"]
    need(
        ctx.name == boot.RFIT
        and ctx.previous_terminal == work["latest_terminal"] == goal["evidence"]["post_hit_hybrid_t"]["terminal"]
        and ctx.previous_terminal["sha256"] == "9acb35084345a492f6a58d06ee27c7d29f66dcd3392c860d97f61c45d4f44366"
        and dec["rfit_gate"] == recipe()
        and goal["automatic_offline"]["train_on_train"]
        and not (
            program["launch_authority"]
            or dec["scaling_authorized"]
            or program["regime_robustness"]["scale_authority"]
        )
        and (blocks.SEED, blocks.BLOCK, blocks.DRAWS, precision.DRAWS) == (20261221, 4, 10000, 1000000),
        "RFIT_GATE",
    )
    precision.require_resolution(1200, precision.DRAWS)
    links, plans, results, evidence = {}, {}, {}, []
    for k, (name, terminal) in REFERENCES.items():
        link = links[k] = score.scored.check.closed(policy, name, terminal)
        p = plans[k] = read(link["plan"])
        out = results[k] = read(link["result"])
        need(
            link["result"] == goal["evidence"]["post_hit_" + k]["result"] == dec[k + "_evidence"]
            and out["plan"] == link["plan"]
            and out["claim"] == link["claim"]
            and out["source_unchanged"]
            and p["maximum_invocations"] == 1
            and not p["TEST_authorized"]
            and not (out["test_data_used"] or out["dev_scored"] or out["scaling_authorized"]),
            "RFIT_CHAIN:" + k,
        )
        check.diag.context.archive_verified(link["final_archive"], link["plan"], "FINAL", name=name)
        evidence.extend((terminal, link["plan"], link["result"], link["final_archive"]))
    p, base, ctrl = plans["hit_lag"], plans["irecheck"], plans["iread"]
    last, old, original = results["hit_lag"], results["irecheck"], results["iread"]
    need(
        p["protocol"] == lag.protocol() == dec["hit_lag_gate"]
        and last["decision"] == lag.verdict(last["pages"])
        and base["protocol"] == check.protocol() == dec["irecheck_gate"]
        and ctrl["trajectory"]["recipe"] == ir.recipe() == dec["iread_gate"]
        and all(x["decision"]["status"] == "FAIL" for x in results.values())
        and p["inputs"] == base["inputs"]
        and len(p["inputs"]) == 23
        and p["iread_result"] == links["iread"]["result"]
        and p["recheck_result"] == links["irecheck"]["result"]
        and all(p[k] == base[k] == ctrl[k] for k in ("axes", "folds", "source_spec", "source_metadata"))
        and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
        and p["inputs"][r.INDICATOR_CK] == original["outputs"][r.INDICATOR_CK]["arrays"]
        and all(v == ctrl["inputs"][k] for k, v in p["inputs"].items() if k != r.INDICATOR_CK)
        and old["coverage"] == last["coverage"]
        and old["frozen_sha256"] == last["frozen_sha256"]
        and {k: v["fit"]["scored"] for k, v in old["coverage"].items()} == FIT_ROWS
        and ctrl["updates_per_arm"] == r.STEPS == 12
        and original["sequence_updates"] == 0,
        "RFIT_ORIGINAL",
    )
    for suffix, sha, failure in (
        ("001", "48f34e99d62db72bd0022a8075c936ff33dcad78b51660732030f809382e9e82",
         "EARLY_DEVELOPMENT_DATA_RFIT_CONTROL_FIRST"),
        ("002", "0a3665ac63ebb2e7b311494911d6fbab77187db203d783b83573d1c9d7f848d9",
         "FULL_DIRECTION_STUDY_DIRECTION_PATH_NPZ_ARRAY_NAME"),
    ):
        name = "M5_FIRST_PASSAGE_RFIT_20261225_" + suffix
        old = policy[name.lower()]
        term = read(old["terminal"], h.EVIDENCE / name / "TERMINAL.json")
        need(old == work["direction_low_adverse_work"][name.lower()] and old["state"] == "FAILED_CONSUMED"
             and old["terminal"]["sha256"] == sha and term["status"] == "ABORTED" and term["failure"] == failure
             and old["remaining_invocations"] == term["remaining_invocations"] == 0
             and not any(old[k] for k in ("execution_authorized", "training_authorized", "relaunch_allowed"))
             and term["plan"] == old["plan"] and term["claim"] == old["claim"]
             and read(old["plan"])["inputs"] == p["inputs"], "RFIT_STOP:" + suffix)
        check.diag.context.archive_verified(old["final_archive"], old["plan"], "FINAL", name=name)
        evidence.extend(old[k] for k in ("plan", "terminal", "claim", "final_archive"))
    return links["hit_lag"], p, p["inputs"], list({v["path"]: v for v in evidence + p["evidence"]}.values())


def checkpoint_tag(year):
    """The immutable direction archive requires an identifier, never a leading digit."""
    need(year in FIT_ROWS, "RFIT_YEAR")
    return "recheck_" + year + "_"


def predict(x, ck):
    with threadpool_limits(limits=1, user_api="blas"):
        return ir.predict(x, ck)


def fit(x, side, hit, control, trace):
    """Hold the reference penalty fixed even though the selected covariance differs."""
    need(side.shape == hit.shape == (len(x),) and np.isin(side, (-1, 0, 1)).all(), "RFIT_LABELS")
    full = side >= 0
    use = hit[full] != 0
    raw = x[full].astype(np.float64)
    y = side[full] == 1
    prior = control["prior"][0]
    offset = np.full(len(y), prior)
    mu, sd = raw.mean(0), raw.std(0)
    sd[sd == 0] = 1.0
    need(
        trace["rows"] == len(y)
        and trace["width"] == x.shape[1]
        and np.isin(hit, (-1, 0, 1)).all()
        and np.array_equal(mu, control["mu"])
        and np.array_equal(sd, control["sd"])
        and prior == np.log(y.mean() / (1 - y.mean())),
        "RFIT_SAME_START",
    )
    z = ir.normalize(raw, mu, sd, ())
    zero = np.zeros(z.shape[1])
    solver = r.solver
    curvature = solver.pc.objective(zero, z, y, np.ones(len(y)), offset)[2]
    ridge = float(np.trace(curvature) / len(zero))
    _, grad, _ = solver.objective(control["beta"], z, y, np.ones(len(y)), offset, ridge)
    need(ridge == trace["ridge"] and np.max(abs(grad)) < 1e-9, "RFIT_REFERENCE")
    beta, info = solver.fit(
        z[use], y[use], np.ones(int(use.sum())), offset[use], steps=r.STEPS, backtrack=True, reference_ridge=ridge
    )
    need(
        info["ridge"] == ridge and len(info["objective"]) == r.STEPS + 1 and info["max_gradient"] < 1e-9,
        "RFIT_LOCKED_PENALTY",
    )
    return dict(control, beta=beta), dict(
        info, reference_rows=len(y), up=int(y[use].sum()), reference_gradient=float(np.max(abs(grad)))
    )


def vector_losses(d):
    up = d["first"] == 1
    losses = {}
    for name in ("shared", "trial"):
        z = d[name]
        losses[name] = dict(
            brier=(blocks.prob(z) - up) ** 2,
            log_loss=np.logaddexp(0.0, np.where(up, -z, z)),
            error=(np.sign(z) != d["first"]).astype(float),
        )
    return {
        scope + "_" + metric: (mask, losses["trial"][metric] - losses["shared"][metric])
        for scope, mask in (("all", d["known"]), ("recheck", d["known"] & d["valid"]))
        for metric in (*metrics.LOSSES, "error")
    }


def risk(d, masks, sizes, wt):
    """Use the original common weekly draws for both scopes and all six losses."""
    vectors = vector_losses(d)
    pages, tables = {}, []
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else d["year"] == int(y)
        local = {k: take & m for k, m in masks.items()}
        page = pages[y] = {}
        for name, mask in local.items():
            entry = page[name] = dict(inference={}, support={})
            for k, (ok, delta) in vectors.items():
                scope = k.split("_")[0]
                use = mask & ok
                if scope not in entry["support"]:
                    truth = d["first"][use] == 1
                    entry["support"][scope] = dict(
                        n=len(truth), up=int(truth.sum()), supported=check.supported(truth, d["weeks"][use])
                    )
                if entry["support"][scope]["supported"]:
                    entry["inference"][k] = check.loss_bounds(delta[use], d["slots"][use], wt)
        tables.append(precision.weekly_vectors(vectors, local, d["slots"], sum(sizes), page, RISKS))
    labels = [(y, *key) for y, table in zip(score.pool.WINDOWS, tables, strict=True) for key in table[0]]
    table = (labels, *[np.concatenate([t[i] for t in tables], axis=-1) for i in range(1, 5)])
    counts = precision.risk_counts(sizes, table)
    tested = {y: {} for y in score.pool.WINDOWS}
    for (y, name, k), value in counts.items():
        tested[y][name, k] = value
    harm = precision.adjust(pages, tested, metrics=RISKS)
    harm.update(replayed=len(labels), estimable=sum(not empty for count, empty in counts.values()))
    return pages, harm


def report(d, take, wt=None):
    binary = score.scored.score.binary
    all_first = take & d["known"]
    truth = d["first"][all_first] == 1
    full = {k: binary(d[k][all_first], truth) for k in ("shared", "trial")}
    follow = all_first & d["valid"]
    stay = d["net"] == d["first"]
    out = dict(
        issued=int(take.sum()),
        all=full,
        control=check.panel(d, take),
        trial=check.panel(dict(d, shared=d["trial"]), take, wt, detail=wt is not None),
    )
    if wt is None:
        return out
    out["rank"] = paired.ranked(d, take, wt, signal="trial")
    out["paired"] = {}
    for label, use in (
        ("resolved", follow),
        ("switch", follow & ~stay),
        ("stay", follow & stay),
        ("up", follow & (d["first"] == 1)),
        ("down", follow & (d["first"] == -1)),
    ):
        def good(k):
            return np.sign(d[k][use]) == d["first"][use]
        out["paired"][label] = check.turns.paired(
            good("trial"), good("shared"), d["weeks"][use], d["slots"][use], wt
        )
    for k, field in (("resolved", "correct"), ("switch", "change_hits"), ("stay", "continuation_hits")):
        pair = out["paired"][k]
        need(pair["shared"] == out["trial"][field] and pair["net"] == out["control"][field], "RFIT_PAIRED")
    return out


def decision(pages, contexts, harm):
    base = check.verdict({y: v["trial"] for y, v in pages.items()}, harm)
    stops, missing = base["stops"][:], base["missing"][:]
    earlier = False
    for y, page in pages.items():
        primary = y in ("2024", "pooled")
        ok = True
        for key, _ in check.SIDES:
            row = page["rank"][key]
            if row["delta"] is None or row["auc"] is None:
                missing.append(y + "_delta_" + key)
                ok = False
            else:
                ok &= row["delta"]["point"] > 0 and row["auc"]["point"] > 0.5
                if primary and row["delta"]["lo"] <= 0:
                    stops.append(y + "_vs_iread_auc_" + key)
        for loss in metrics.LOSSES:
            item = contexts[y]["all"]["inference"].get("recheck_" + loss)
            if not item:
                missing.append(y + "_iread_" + loss)
                ok = False
            else:
                ok &= item["point"] < 0 and page["trial"][loss] < page["trial"]["fit_" + loss]
                if primary and item["hi"] >= 0:
                    stops.append(y + "_vs_iread_" + loss)
        earlier |= not primary and ok
        if not primary:
            continue
        for k, v in page["paired"].items():
            if v["delta"] is None or v["n"] < 100 or v["weeks"] < 8:
                missing.append(y + "_pair_" + k)
            elif v["shared"] < v["net"] or (k == "resolved" and v["delta"]["lo"] <= 0):
                stops.append(y + "_vs_iread_" + k)
        for k in (*metrics.LOSSES, "accuracy", "auc"):
            v = page["all"]
            delta = v["trial"][k] - v["shared"][k]
            if (delta if k in metrics.LOSSES else -delta) > 0:
                stops.append(y + "_all_" + k)
    if not earlier:
        stops.append("earlier_joint")
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
        missing=sorted(missing),
        stops=sorted(stops),
    )


def assess(folds, groups, old, prior):
    d = {k: np.concatenate([v[k] for v in folds]) for k in folds[0]}
    d["weeks"], d["slots"], wt = score.pool.stratified([f["issue"] for f in folds])
    masks = {k: np.concatenate([groups[y][k] for y in ir.YEARS]) for k in groups["2022"]}
    pages, months, sizes = {}, {}, []
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else d["year"] == int(y)
        p = pages[y] = report(d, take, wt)
        ref = old["pages"][y]
        for k in ("n", "up", "correct", "change_hits", "continuation_hits", "issued", "up_calls"):
            need(p["control"][k] == ref[k], "RFIT_RECHECK:" + k)
        for key, _ in check.SIDES:
            rank = p["rank"][key]
            if rank["level"] is not None:
                need(abs(rank["level"]["point"] - ref["conditioned"][key]["auc"]) < 1e-12, "RFIT_LEVEL")
        if y == "pooled":
            continue
        need(d["slots"][take][0] == sum(sizes), "RFIT_WEEKS")
        sizes.append(int(np.ptp(d["slots"][take])) + 1)
        for m, sl in w._issue_months(d["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            row = months[m] = report(d, at)
            need(
                row["control"]["correct"] == old["months"][m]["correct"]
                and row["all"]["shared"]["correct"] == prior["fresh"]["months"][m]["control"]["correct"],
                "RFIT_MONTH",
            )
    for y, p in pages.items():
        parts = [v for k, v in months.items() if y == "pooled" or k.startswith(y)]
        for key in ("trial", "control"):
            need(
                all(
                    sum(v[key][f] for v in parts) == p[key][f]
                    for f in ("n", "correct", "up", "issued", "up_calls", "continuation_hits", "change_hits")
                ),
                "RFIT_MONTHS",
            )
    contexts, harm = risk(d, masks, sizes, wt)
    for y, p in pages.items():
        for scope, trial, ref in (
            ("all", p["all"]["trial"], p["all"]["shared"]),
            ("recheck", p["trial"], p["control"]),
        ):
            all_rows = contexts[y]["all"]
            need(trial["n"] == ref["n"] == all_rows["support"][scope]["n"], "RFIT_N")
            for key in (*metrics.LOSSES, "error"):
                delta = trial[key] - ref[key] if key != "error" else ref["accuracy"] - trial["accuracy"]
                need(abs(delta - all_rows["inference"][scope + "_" + key]["point"]) < 1e-12, "RFIT_LOSS")
    return dict(pages=pages, months=months, contexts=contexts, holm=harm, decision=decision(pages, contexts, harm))


def measure(p, guard):
    need(
        p["role"] == ROLE
        and p["trajectory"]["recipe"] == recipe()
        and p["output_names"] == [CK]
        and p["updates_per_arm"] == r.STEPS == 12
        and not any(
            p[k] for k in ("TEST_authorized", "full_epoch", "selection", "dev_scored", "scaling_authorized")
        ),
        "RFIT_PLAN",
    )
    prior = read(p["iread_result"])
    key = r.INDICATOR_CK
    original = ir.a.load_named(p["inputs"][key], guard, prior["outputs"][key]["array_headers"])
    need(w.digest(original) == prior["checkpoint_sha256"], "RFIT_CHECKPOINT")
    t, prices, m5 = score.hour.moves.size_source(p, guard)
    scale = ir.first.scale.checked_h1(t, prices)
    traces, save, controls, cache, train = {}, {}, {}, {}, {}
    predictions, parallel = {}, {}
    for y, file in zip(ir.YEARS, r.prior.grad.FILES, strict=True):
        d = cache[y] = ir.a.load_named(p["inputs"][file], guard, r.prior.grad.KEYS)
        rows, issue, x = d["rows"], d["issue"], d["hidden"]
        need(
            score.scored.check.decade.year_axis(y, rows, issue) == p["axes"][y]
            and np.array_equal(t[rows], issue)
            and np.all(np.diff(rows) == 1)
            and x.shape == (len(rows), 128)
            and np.isfinite(x).all(),
            "RFIT_AXIS",
        )
        sl, later = r.prior.split(issue, int(y))
        cut = int(np.datetime64(y + "-07-01", "ns").astype(np.int64))
        stop = int(np.searchsorted(t, cut))
        idx = rows[sl]
        need(
            t[idx[-1]] + r.prior.DAY < cut <= issue[later.start] and sl.stop == prior["axis"][y]["fit"],
            "RFIT_PURGE",
        )
        a = (issue[sl], prices[idx], 0.75 * scale[0][idx])
        hit, counts = check.clock(*a)
        z = score.hour.task.targets(t[:stop], prices[:stop], idx, a[2], cutoff=cut)
        check.verify_clock(*a, counts, z)
        side = metrics.prefix.sides(z)
        prefix = ir.tag_for(y, "control")
        ctrl = controls[y] = {k[len(prefix) :]: v for k, v in original.items() if k.startswith(prefix)}
        predictions[y] = rows, issue, predict(x, ctrl)
        parallel[y] = ir.predict(x, ctrl)
        train[y] = (side, hit)
    old = read(p["recheck_result"])
    need(w.digest({y: v[-1] for y, v in predictions.items()}) == old["frozen_sha256"], "RFIT_CONTROL_FIRST")
    difference = {y: dict(unequal=int((v != predictions[y][-1]).sum()),
                          max_abs=float(abs(v - predictions[y][-1]).max())) for y, v in parallel.items()}
    need(all(d["max_abs"] < 1e-12 for d in difference.values()), "RFIT_PLATFORM")
    for y, (side, hit) in train.items():
        checkpoint, trace = fit(cache[y]["hidden"][:len(side)], side, hit, controls[y], prior["trace"][y]["control"])
        need(trace["rows"] == FIT_ROWS[y], "RFIT_ROWS")
        traces[y] = trace
        save.update({checkpoint_tag(y) + k: v for k, v in checkpoint.items()})
        print("RFIT", y, trace["rows"], flush=True)
    result = ir.a.save(p, CK, save)
    saved = ir.a.load_named(result["arrays"], guard, tuple(save))
    digest = w.digest(saved)
    need(w.digest(save) == digest, "RFIT_READBACK")
    logits, training = {}, {}
    for y, d in cache.items():
        tag = checkpoint_tag(y)
        ck = {k[len(tag) :]: v for k, v in saved.items() if k.startswith(tag)}
        need(all(np.array_equal(ck[k], controls[y][k]) for k in ("mu", "sd", "prior")), "RFIT_FROZEN")
        base = predictions[y][2]
        trial = logits[y] = predict(d["hidden"], ck)
        side, hit = train[y]
        take = (hit != 0) & (side >= 0)
        training[y] = {
            k: score.scored.score.binary(v[: len(side)][take], side[take] == 1)
            for k, v in (("shared", base), ("trial", trial))
        }
    frozen = w.digest(logits)
    # Later labels only after all three checkpoints and all forecasts have been frozen.
    folds, groups, coverage, raw = check.replay(p, guard, prior, predictions, t, prices, m5, scale, with_state=True)
    need(coverage == old["coverage"] and raw == old["frozen_sha256"], "RFIT_REPLAY")
    for y, d in zip(ir.YEARS, folds, strict=True):
        sl, later = r.prior.split(cache[y]["issue"], int(y))
        d["trial"] = logits[y][later]
        need(
            np.array_equal(d["issue"], cache[y]["issue"][later])
            and np.array_equal(d["known"], np.isin(d["state"], [1, 2, 3, 4])),
            "RFIT_LATER",
        )
    report = assess(folds, groups, old, prior)
    page = report["pages"]["pooled"]
    need(
        len(report["months"]) == 18
        and page["issued"] == 106901
        and page["all"]["trial"]["n"] == 41637
        and page["trial"]["issued"] == 16248
        and page["trial"]["n"] == 9644
        and report["holm"]["family"] == 1200
        and w.digest(logits) == frozen
        and w.digest(saved) == digest
        and w.digest(original) == prior["checkpoint_sha256"],
        "RFIT_BOOKEND",
    )
    return dict(
        **report,
        role=ROLE,
        trajectory=p["trajectory"],
        outputs={CK: result},
        trace=traces,
        control_blas_difference=difference,
        fit=training,
        coverage=coverage,
        checkpoint_sha256=digest,
        logits_sha256=frozen,
        frozen_sha256=raw,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=r.STEPS,
        optimizer_updates=len(traces) * r.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
