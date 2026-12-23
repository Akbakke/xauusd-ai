"""Compare large-move forecasts from a closed M5 range with and without the frozen sequence."""

import numpy as np
from gx1.audit import native_m5_post_hit_move_prior_v1 as moves
from gx1.audit import native_m5_post_hit_state_readout_v1 as r

need, read, pool, a = r.need, r.read, r.pool, r.a
grad = r.prior.grad


def recipe():
    return dict(
        role=r.MOVE,
        scope="MREAD 002. Test direct supervision of large versus smaller known +5 to +60 moves. Pair the last closed M5 range divided by issue ATR14 with and without 128 frozen chronological sequence coordinates. Fit only on mature first-half TRAIN in 2022, 2023, 2024, score later halves. Keep all directions, quiet states and ordered events unchanged. No threshold search, DEV, TEST, sequence update, selection or scaling.",
        target="Exactly MOVE_SIZE >=1 issue M5 ATR14 in absolute change from +5 to +60. Include equal as smaller. Unknown masked. Realized sign and reversal never predictors.",
        backbones=r.prior.recipe()["backbones"],
        split="Per year, issue plus one day strictly before July 1 UTC for learning. Assess July to December on all known pairs mature before January 1. HREAD split and frozen inputs. Report fit separately.",
        control="Logistic on last closed M5 high-low over issue ATR14. Trial adds 128 frozen coordinates. Common fit-only standardization and empirical large log odds offset. Same ridge rule, 12 zero-start Newton updates, unit weights, checkpoint reload before evaluation.",
        decision="One conjunction. Each year and each realized side including both together require AUC above 0.5 and control both annual and within month. Positive paired lower bounds for annual AUC differences in each later half. Require lower Brier and log loss on all known each year with upper bounds below zero. Report descriptive regimes, sessions, MTF and ordered. Any missing primary support unresolved. No threshold, tuning or scale.",
        support=moves.rank_protocol()["support"],
        uncertainty=pool.protocol()["blocks"],
        draws=r.blocks.DRAWS,
        seed=r.blocks.SEED,
    )


def sources(policy, ctx):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    links = []
    for name, tag in ((moves.RANK_NAME, "move_rank"), (r.boot.HREAD, "hread")):
        link = goal["evidence"]["post_hit_" + tag]
        lane = pool.scored.check.closed(policy, name, link["terminal"])
        need(
            lane["result"]
            == link["result"]
            == goal["direction_program"]["decade"][tag + "_evidence"],
            "MREAD_BINDING",
        )
        moves.diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=name
        )
        links.append(lane)
    parent, hidden = links
    aborted = policy[r.boot.MREAD_INITIAL.lower()]
    first = read(aborted["plan"])
    need(
        aborted
        == policy["current_work"]["direction_low_adverse_work"][
            r.boot.MREAD_INITIAL.lower()
        ]
        and aborted["state"] == "ABORTED_CONSUMED"
        and aborted["remaining_invocations"] == 0
        and aborted["terminal"]
        == ctx.previous_terminal
        == goal["evidence"]["post_hit_mread_abort"]["terminal"]
        and first["previous_terminal"] == parent["terminal"]
        and first["trajectory"]["recipe"]
        == dict(recipe(), scope=recipe()["scope"].replace("002.", "001."))
        and first["output_names"] == [r.MOVE_CK],
        "MREAD_RECOVERY",
    )
    moves.diag.context.archive_verified(
        aborted["final_archive"], aborted["plan"], "FINAL", name=r.boot.MREAD_INITIAL
    )
    pl = read(parent["plan"])
    prior = read(hidden["plan"])
    old = read(parent["result"])
    folds, inputs, evidence = pool.folds(policy)
    need(
        first["previous_result"] == parent["result"]
        and pl["protocol"] == moves.rank_protocol()
        and old["plan"] == parent["plan"]
        and old["decision"] == moves.rank_decision(old["pages"])
        and old["decision"]["status"] == "FAIL"
        and old["source_unchanged"]
        and hidden["terminal"]["sha256"]
        == "416bddff7f7feb60e6007af926fa5cceaa548b4bafcace1aed62aba65ea8d6c9"
        and prior["trajectory"]["recipe"] == r.prior.recipe()
        and prior["folds"] == folds == pl["folds"]
        and all(prior["inputs"][k] == pl["inputs"][k] == v for k, v in inputs.items())
        and pl["source_spec"]["cutoff_ns"] == moves.decade.END
        and len(pl["inputs"]) == 19
        and goal["automatic_offline"]["train_on_train"]
        and not goal["direction_program"]["decade"]["scaling_authorized"],
        "MREAD_CONTEXT",
    )
    for year, fold in folds.items():
        arm = read(fold["plan"])["arms"]["recent"]
        need(
            arm["steps"] == recipe()["backbones"][year]
            and read(arm["plan"])["chronology"][year]["recent"][
                "last_target_maturity_ns"
            ]
            < fold["axis"]["first_issue_ns"],
            "MREAD_TIME",
        )
    inputs = {**pl["inputs"], **prior["inputs"]}
    need(len(inputs) == 22 and all(f in inputs for f in grad.FILES), "MREAD_INPUTS")
    evidence.extend(
        x[k] for x in links for k in ("terminal", "plan", "result", "final_archive")
    )
    evidence.extend([pl["source_spec"]["manifest"], pl["parent_result"]])
    need(
        first["inputs"] == inputs
        and first["folds"] == folds
        and first["evidence"] == evidence
        and all(first[k] == pl[k] for k in ("source_metadata", "source_spec")),
        "MREAD_IDENTICAL",
    )
    evidence.extend(aborted[k] for k in ("terminal", "plan", "claim", "final_archive"))
    return parent, pl, inputs, evidence


def checkpoint_prefix(year):
    return f"move_{year}_"


def fit(x, net):
    known = net >= 0
    z = x[known]
    y = net[known] == 2
    need(
        z.shape == (len(y), 129) and np.isfinite(z).all() and 0 < y.sum() < len(y),
        "MREAD_FIT",
    )
    mu = z.mean(0)
    sd = z.std(0)
    sd[sd == 0] = 1.0
    z = (z - mu) / sd
    prior = np.log(y.mean() / (1 - y.mean()))
    ck = dict(mu=mu, sd=sd, prior=np.array([prior]))
    trace = {}
    for k, width in (("control", 1), ("trial", 129)):
        ck[k], trace[k] = r.solver.fit(
            z[:, :width], y, np.ones(len(y)), np.full(len(y), prior), steps=r.STEPS
        )
    return ck, trace


def predict(x, ck):
    z = (x - ck["mu"]) / ck["sd"]
    return np.column_stack((z[:, :1] @ ck["control"], z @ ck["trial"])) + ck["prior"][0]


def errors(logits, net, slots, wt):
    ok = net >= 0
    y = (net[ok] == 2)[:, None]
    z = logits[ok]
    p = np.exp(-np.logaddexp(0.0, -z))
    return {
        k: r.losses(e, slots[ok], wt)
        for k, e in (
            ("brier", (p - y) ** 2),
            ("log_loss", np.logaddexp(0.0, np.where(y, -z, z))),
        )
    }


def decision(pages):
    out = moves.rank_decision(pages)
    for year, page in pages.items():
        for metric, s in page["losses"].items():
            if s["delta"] >= 0 or s["ci"][1] >= 0:
                out["stops"].append(year + "_" + metric)
    out["status"] = (
        "UNRESOLVED" if out["missing"] else "FAIL" if out["stops"] else "SIZE_ONLY"
    )
    return out


def measure(p, guard):
    need(
        p["role"] == r.MOVE
        and p["trajectory"]["recipe"] == recipe()
        and p["updates_per_arm"] == r.STEPS == 12
        and p["output_names"] == [r.MOVE_CK]
        and not any(
            p[k]
            for k in (
                "TEST_authorized",
                "full_epoch",
                "selection",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "MREAD_PLAN",
    )
    t, prices, atr = moves.size_source(p, guard)
    previous = read(p["previous_result"])["pages"]
    data, coeff, trace, axis = {}, {}, {}, {}
    for year, file in zip(grad.YEARS, grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, grad.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            moves.decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue)
            and all(np.array_equal(cache[k], d[k]) for k in ("rows", "issue"))
            and pool.scored.tables(d, year) == read(entry["result"])["table"],
            "MREAD_AXIS",
        )
        b = moves.size_bands(t, prices, issue, atr[rows], d["side"], d["state"])
        net = b["net"]
        x = np.column_stack(
            ((prices[rows, 1] - prices[rows, 2]) / atr[rows], cache["hidden"])
        )
        ref = previous[key]["primary"]["all"]
        need(
            (net >= 0).sum() == ref["n"]
            and (net == 2).sum() == ref["large"]
            and pool.scored.score.w.side_metrics.exact_auc(
                x[net >= 0, 0], net[net >= 0] == 2
            )
            == ref["reference"],
            "MREAD_REFERENCE",
        )
        prefix, later = r.prior.split(issue, year)
        ck, trace[key] = fit(x[prefix], net[prefix])
        coeff.update({checkpoint_prefix(key) + k: v for k, v in ck.items()})
        axis[key] = dict(
            fit=prefix.stop,
            purged=later.start - prefix.stop,
            later=len(issue) - later.start,
            last_fit_mature=int(issue[prefix.stop - 1] + grad.DAY),
            first_assessed=int(issue[later.start]),
            last_issue=int(issue[-1]),
            last_mature=int(issue[-1] + grad.DAY),
        )
        data[key] = (d, x, net, prefix, later, r.w.digest(d))
    item = a.save(p, r.MOVE_CK, coeff)
    back = a.load_named(item["arrays"], guard, tuple(coeff))
    digest = r.w.digest(coeff)
    need(digest == r.w.digest(back), "MREAD_READBACK")
    pages = {}
    for key, (d, x, net, prefix, later, sig) in data.items():
        tag = checkpoint_prefix(key)
        ck = {k.removeprefix(tag): v for k, v in back.items() if k.startswith(tag)}
        logits = predict(x, ck)
        z = logits[later]
        subset = {k: v[later] for k, v in d.items()}
        _, slots, wt = pool.stratified([subset["issue"]])
        page = moves.rank_page(
            subset,
            dict(net=net[later]),
            x[later, 0],
            slots,
            wt,
            read(p["folds"][key]["plan"]),
            int(key),
            paired=z,
        )
        need(
            ck["control"][0] > 0
            and abs(
                page["primary"]["all"]["reference"]
                - pool.scored.score.w.side_metrics.exact_auc(
                    x[later, 0][net[later] >= 0], net[later][net[later] >= 0] == 2
                )
            )
            < 1e-12,
            "MREAD_RANGE_ORDER",
        )
        page["losses"] = errors(z, net[later], slots, wt)
        _, fit_slots, _ = pool.stratified([d["issue"][prefix]], draws=1)
        page["fit"] = moves.rank_panel(
            (logits[prefix, 1], logits[prefix, 0]),
            net[prefix],
            net[prefix] >= 0,
            fit_slots,
        )
        need(r.w.digest(d) == sig, "MREAD_PRESERVE")
        pages[key] = page
    need(r.w.digest(back) == digest and not guard["denied_attempts"], "MREAD_COMPLETE")
    return dict(
        role=r.MOVE,
        trajectory=p["trajectory"],
        outputs={r.MOVE_CK: item},
        checkpoint_sha256=digest,
        trace=trace,
        axis=axis,
        pages=pages,
        decision=decision(pages),
        matched_inputs_unchanged=True,
        first_and_turn_unchanged=True,
        direction_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=r.STEPS,
        optimizer_updates=6 * r.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
