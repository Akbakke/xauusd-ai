"""TRAIN-only, incremental state and first-turn information in fixed M5 sequences."""

import numpy as np
from gx1.audit import native_m5_post_hit_active_state_v1 as state
from gx1.audit import native_m5_post_hit_hidden_groups_v1 as groups

prior, pool = groups.prior, state.pool
h, need, ref, read, blocks, a = (
    state.h,
    state.need,
    state.ref,
    state.read,
    state.blocks,
    state.a,
)
run, boot, solver, w = prior.run, prior.boot, prior.residual, prior.w
ROLE, CK = "sread", "STATE_READOUT.npz"
STEPS = 12
SCALES = state.native.TIMEFRAMES
TASKS = ("activity", "side", "turn")


def recipe():
    return dict(
        role=ROLE,
        contract=state.protocol()["contract"],
        backbones=prior.recipe()["backbones"],
        split="Each TRAIN year 2022-24 separately. All scheduled issued forecasts including price ties. Fit only on issue + 24h strictly before July 1. Assess July to December with full maturity before January 1. No DEV, TEST, selection, sequence update or scaling.",
        control="Log odds with one pseudocount per class in every current activity x confirmed direction cell (unknown values separate). Report unseen cells and disallow a pass on them. Never infer future activity at issue.",
        trial="Same offset plus the 128 frozen coordinates. Twelve zero-start Newton steps per binary head. Unit weights, fit-only mean initial Hessian diagonal as ridge, no intercept. Save and verify all coefficients before later scores.",
        targets="Every scale at +60. Known activity, UP conditional on known active direction, first true reversal through +60 on observable risk including positives before censoring. DOWN, QUIET, UP mass from the first two heads. QUIET retains latent direction. No trading action.",
        support=blocks.protocol()["support"],
        uncertainty=pool.protocol()["blocks"],
        seed=blocks.SEED,
        decision="All five scales each year and pooled. Lower Brier and log loss on all three binary targets and the joint state. Paired 97.5 percentiles of each loss delta below zero in 2024 and pooled. Higher active side AUC. No deterioration in either side recall, absolute call bias, mean monthly absolute call bias or matched persistence accuracy. Require supported active side calls and outcomes and supported binary outcomes. No passing unseen fit cells. Inspect the 50 original direction groups without selection. No independent confirmation or economic claim.",
    )


def sources(policy, ctx):
    parent = boot.state_readout_initial()
    lane = pool.first.pcfit.ten.previous(parent, policy)
    old = read(lane["plan"], state.PLAN)
    result = read(lane["result"], state.ROOT / "RESULT.json")
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    folds, inputs, evidence = groups.frozen(policy)
    del inputs[prior.CK]
    target, cert, proof = state.certified(node)
    need(
        lane["result"]
        == goal["evidence"]["post_hit_active_state"]["result"]
        == goal["direction_program"]["decade"]["active_state_evidence"]
        and old["protocol"] == state.protocol()
        and old["folds"] == folds
        and result["decision"] == state.decision(result["pages"])
        and result["decision"]["status"] == "UP_EXCESS_PERSISTS"
        and old["state_certificate"] == cert
        and old["inputs"]["states"] == target
        and all(old["inputs"][k] == inputs[k] for k in old["inputs"] if k != "states")
        and len(inputs) == 6
        and old["train_rows"] == 1109657 - state.decade.PRIOR,
        "SREAD_FROZEN",
    )
    failed = policy[boot.SREAD_INITIAL.lower()]
    original = read(failed["plan"])
    need(
        failed == node[boot.SREAD_INITIAL.lower()]
        and failed["terminal"] == ctx.previous_terminal
        and failed["state"] == "FAILED_CONSUMED"
        and failed["remaining_invocations"] == 0
        and failed["result"] is None
        and failed["claim"] == read(ctx.previous_terminal)["claim"]
        and failed["final_archive"]["sha256"]
        == "806bfa209c9683ebab81df7df36c3edd03a3994b985b2fc25fe1cef4e93e8ff7"
        and not any(
            failed[k]
            for k in (
                "relaunch_allowed",
                "training_authorized",
                "execution_authorized",
                "research_fit_authorized",
                "TEST_authorized",
            )
        )
        and original["folds"] == folds
        and original["inputs"] == dict(inputs, states=target)
        and original["state_certificate"] == cert
        and original["train_rows"] == old["train_rows"]
        and original["trajectory"]["recipe"]
        == dict(
            recipe(),
            trial=recipe()["trial"].replace("Twelve zero-start", "Four zero-start"),
        ),
        "SREAD_UNCHANGED_DESIGN",
    )
    state.diag.context.archive_verified(
        failed["final_archive"], failed["plan"], "FINAL", name=boot.SREAD_INITIAL
    )
    evidence.extend(
        [
            ctx.previous_terminal,
            failed["plan"],
            failed["claim"],
            failed["final_archive"],
        ]
    )
    evidence.extend(
        [
            *proof,
            parent.previous_terminal,
            lane["plan"],
            lane["result"],
            lane["final_archive"],
        ]
    )
    return lane, old, dict(inputs, states=target), evidence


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
        "SREAD_SOURCE",
    )
    reboot = ref(ctx.post_path)
    proof = boot.require_current_boot(
        reboot, source_commit=head, source_qualification=qr, context=ctx
    )
    rt = ref(run.side(name, "RUNTIME"))
    live = read(rt)
    run.cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == head
        and all(
            live[k] == proof["after"][k]
            for k in ("wsl_boot_id", "physical_windows_boot_id")
        ),
        "SREAD_BOOT",
    )
    lane, old, inputs, evidence = sources(read(ref(h.POLICY)), ctx)
    return dict(
        schema="gx1_state_readout_v1",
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
        folds=old["folds"],
        state_certificate=old["state_certificate"],
        train_rows=old["train_rows"],
        trajectory=dict(recipe=recipe(), evaluation=q["evaluation"]),
        updates_per_arm=STEPS,
        full_epoch=False,
        maximum_invocations=1,
        execution=dict(
            guard_limits=run.limits(ROLE),
            memory="20G",
            swap="512M",
            job_class="trainer",
        ),
        TEST_authorized=False,
        scaling_authorized=False,
        dev_scored=False,
        selection=False,
    )


def cells(d, j):
    def encode(k):
        known = d["current_" + k + "_known"][:, j]
        value = d["current_" + ("up" if k == "direction" else k)][:, j]
        return np.where(known, 1 + value.astype(int), 0)

    return 3 * encode("activity") + encode("direction")


def labels(d, j):
    active = d["state_activity"][:, j]
    valid = d["issued"] & d["state_activity_known"][:, j]
    return dict(
        activity=(valid, active),
        side=(valid & active & d["state_direction_known"][:, j], d["state_up"][:, j]),
        turn=(d["issued"] & d["turn_known"][:, j], d["turn"][:, j]),
    )


def fit_cell(ids, x, y):
    need(x.shape == (len(y), solver.WIDTH) and ids.shape == y.shape, "SREAD_FIT")
    counts = np.bincount(ids, minlength=9)
    up = np.bincount(ids[y], minlength=9)
    offset = np.log(up + 1.0) - np.log(counts - up + 1.0)
    beta, trace = solver.fit(
        x.astype(float), y, np.ones(len(y)), offset[ids], steps=STEPS
    )
    trace.update(counts=counts.tolist(), positives=up.tolist())
    return np.r_[offset, beta], trace


def predict(ids, x, ck):
    base = ck[ids]
    trial = base + x.astype(float) @ ck[9:]
    need(ck.shape == (9 + solver.WIDTH,) and np.isfinite(trial).all(), "SREAD_LOGIT")
    return np.column_stack((base, trial))


def paired(delta, slots, wt):
    count = wt @ np.bincount(slots, minlength=wt.shape[1])
    total = wt @ np.bincount(slots, weights=delta, minlength=wt.shape[1])
    need((count > 0).all(), "SREAD_BLOCK_SUPPORT")
    return dict(
        delta=float(delta.mean()),
        ci=np.quantile(total / count, [0.025, 0.975]).tolist(),
    )


def losses(err, idx, wt):
    return dict(
        control=float(err[:, 0].mean()),
        trial=float(err[:, 1].mean()),
        **paired(err[:, 1] - err[:, 0], idx, wt),
    )


def market(gaps, targets):
    valid, active = targets["activity"]
    side, up = targets["side"]
    mask = side | (valid & ~active)
    pa, pu = (blocks.prob(gaps[k][mask]) for k in ("activity", "side"))
    p = np.stack((pa * (1 - pu), 1 - pa, pa * pu), axis=-1)
    y = np.where(active[mask], 2 * up[mask], 1).astype(int)
    need(
        (p > 0).all() and np.allclose(p.sum(axis=2), 1.0, atol=1e-14, rtol=0),
        "SREAD_MASS",
    )
    return mask, y, p


def side_counts(gap, y, week):
    z = blocks.counts(gap, y, week)
    u, v = z["up"], z["down"]
    n = len(y)
    return dict(
        n=n,
        up=u["outcomes"]["n"],
        up_calls=u["calls"]["n"],
        right_up=u["correct"],
        right_down=v["correct"],
        bias=(u["calls"]["n"] - u["outcomes"]["n"]) / n if n else None,
        supported=z["supported"],
    )


def panel(d, j, tf, weights):
    weeks, slots, wt = weights
    targets = labels(d, j)
    gaps = {task: d[tf + task] for task in TASKS}
    table = {}
    for task, (use, y) in targets.items():
        values = gaps[task][use]
        truth = y[use]
        up = truth[:, None]
        page = table[task] = dict(
            n=len(truth),
            positive=int(truth.sum()),
            unseen=int(d[tf + task + "_unseen"][use].sum()),
            brier=losses((blocks.prob(values) - up) ** 2, slots[use], wt),
            log=losses(
                np.logaddexp(0.0, np.where(up, -values, values)), slots[use], wt
            ),
        )
        for i, arm in enumerate(("control", "trial")):
            call = values[:, i]
            tally = blocks.counts(call, truth, weeks[use])
            page[arm] = dict(pool.first.dm.stats(call, truth), counts=tally)
        if task == "side":
            same = use & d["current_direction_known"][:, j]
            page.update(
                persistence=state.hits(np.where(d["current_up"][:, j], 1, -1), y, same),
                matched=state.hits(gaps[task][:, 1], y, same),
            )
    mask, y, p = market(gaps, targets)
    chosen = p[np.arange(len(y)), :, y]
    table["market"] = dict(
        n=len(y),
        counts=np.bincount(y, minlength=3).tolist(),
        brier=losses(
            np.square(p - np.eye(3)[y, None, :]).sum(axis=-1), slots[mask], wt
        ),
        log=losses(-np.log(chosen), slots[mask], wt),
        correct=(p.argmax(axis=-1) == y[:, None]).sum(axis=0).tolist(),
    )
    return table


def directions(d, j, tf, take, weeks):
    mask, y = labels(d, j)["side"]
    use = mask & take
    return {
        arm: side_counts(d[tf + "side"][use, i], y[use], weeks[use])
        for i, arm in enumerate(("control", "trial"))
    }


def decision(pages, months):
    stops, missing = [], []
    for key in pool.WINDOWS:
        group = [
            m for k, m in months.items() if key == "pooled" or k.startswith(key + "-")
        ]
        need(len(group) == (18 if key == "pooled" else 6), "SREAD_MONTHS")
        for tf in SCALES:
            prefix = key + "_" + tf + "_"
            page = pages[key][tf]
            for task in (*TASKS, "market"):
                z = page[task]
                for loss in ("brier", "log"):
                    if z[loss]["delta"] >= 0 or (
                        key in ("2024", "pooled") and z[loss]["ci"][1] >= 0
                    ):
                        stops.append(prefix + task + "_" + loss)
                if task == "market":
                    continue
                counts = z["control"]["counts"]
                if z["unseen"] or any(
                    counts[k]["outcomes"]["n"] < 100
                    or counts[k]["outcomes"]["weeks"] < 8
                    for k in ("up", "down")
                ):
                    missing.append(prefix + task)
            z = page["side"]
            c, t = z["control"], z["trial"]
            if not all(a["counts"]["supported"] for a in (c, t)) or any(
                m[tf]["trial"]["n"] == 0 for m in group
            ):
                missing.append(prefix + "calls")
                continue
            if t["auc"] <= c["auc"]:
                stops.append(prefix + "auc")
            for k in ("up", "down"):
                if t["counts"][k]["correct"] < c["counts"][k]["correct"]:
                    stops.append(prefix + k)
            if abs(t["positive"] - z["positive"]) > abs(c["positive"] - z["positive"]):
                stops.append(prefix + "bias")
            if sum(abs(m[tf]["trial"]["bias"]) for m in group) > sum(
                abs(m[tf]["control"]["bias"]) for m in group
            ):
                stops.append(prefix + "monthly_bias")
            if (
                sum(
                    z["matched"][k] - z["persistence"][k]
                    for k in ("right_up", "right_down")
                )
                < 0
            ):
                stops.append(prefix + "persistence")
    return dict(
        status="FAIL" if stops else "UNRESOLVED" if missing else "TRAIN_ONLY",
        stops=stops,
        missing=missing,
    )


def measure(p, guard):
    need(
        p["role"] == ROLE
        and p["trajectory"]["recipe"] == recipe()
        and p["output_names"] == [CK]
        and p["updates_per_arm"] == STEPS == 12
        and not any(
            p[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "full_epoch",
                "scaling_authorized",
            )
        ),
        "SREAD_PLAN",
    )
    states = state.states(p, guard)
    data, coeff, trace, axis = {}, {}, {}, {}
    for year, file in zip(prior.grad.YEARS, prior.grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        raw = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, prior.grad.KEYS)
        prob = cache["probs"]
        need(
            all(np.array_equal(raw[k], cache[k]) for k in ("issue", "rows"))
            and state.decade.year_axis(key, raw["rows"], raw["issue"]) == entry["axis"]
            and np.allclose(
                np.log(prob[:, 1]) - np.log(prob[:, 2]),
                raw["recent"],
                atol=1e-12,
                rtol=0,
            ),
            "SREAD_AXIS",
        )
        d = dict(state.align(states, raw), issued=raw["issued"])
        fit, later = prior.split(d["issue"], year)
        axis[key] = dict(
            total=len(prob),
            fit=fit.stop,
            purged=later.start - fit.stop,
            later=len(prob) - later.start,
            last_fit_mature=int(d["issue"][fit.stop - 1] + prior.DAY),
            first_assessed=int(d["issue"][later.start]),
            last_issue=int(d["issue"][-1]),
            last_mature=int(d["issue"][-1] + prior.DAY),
        )
        data[key] = (d, raw, cache, fit, later, w.digest(raw), w.digest(cache))
        for j, tf in enumerate(SCALES):
            ids = cells(d, j)[fit]
            for task, (use, y) in labels(d, j).items():
                k = key + tf + task
                mask = use[fit]
                coeff[k], trace[k] = fit_cell(
                    ids[mask], cache["hidden"][fit][mask], y[fit][mask]
                )
    need(
        len(coeff) == 45
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"],
        "SREAD_INPUTS",
    )
    item = a.save(p, CK, coeff)
    back = a.load_named(item["arrays"], guard, tuple(coeff))
    digest = w.digest(coeff)
    need(w.digest(back) == digest, "SREAD_CHECKPOINT")
    pages, masks, months, regimes, rows = {}, {}, {}, {}, {}
    for key, (d, raw, cache, fit, later, raw_sha, cache_sha) in data.items():
        entry = p["folds"][key]
        old = read(entry["plan"])
        for j, tf in enumerate(SCALES):
            ids = cells(d, j)
            for task, (use, y) in labels(d, j).items():
                k = key + tf + task
                back[k].setflags(write=False)
                gap = d[tf + task] = predict(ids, cache["hidden"], back[k])
                d[tf + task + "_unseen"] = np.array(trace[k]["counts"])[ids] == 0
                mask = use[fit]
                trace[k]["fit"] = {
                    arm: pool.first.dm.forecast_stats(gap[fit, i][mask], y[fit][mask])
                    for i, arm in enumerate(("control", "trial"))
                }
        need(
            pool.scored.tables(raw, int(key)) == read(entry["result"])["table"]
            and raw_sha == w.digest(raw)
            and cache_sha == w.digest(cache),
            "SREAD_UNCHANGED",
        )
        rows[key] = {k: v[later] for k, v in d.items()}
        masks[key] = {
            k: v[later] for k, v in blocks.masks(raw, old["cuts"], old["limits"])
        }
    for key in pool.WINDOWS:
        if key == "pooled":
            d = {k: np.concatenate([z[k] for z in rows.values()]) for k in rows["2022"]}
            take = {
                k: np.concatenate([z[k] for z in masks.values()]) for k in masks["2022"]
            }
            axes = [z["issue"] for z in rows.values()]
        else:
            d, take = rows[key], masks[key]
            axes = [d["issue"]]
        weights = pool.stratified(axes)
        pages[key] = {tf: panel(d, j, tf, weights) for j, tf in enumerate(SCALES)}
        regimes[key] = {
            tf: {k: directions(d, j, tf, v, weights[0]) for k, v in take.items()}
            for j, tf in enumerate(SCALES)
        }
        if key != "pooled":
            for month, sl in w._issue_months(d["issue"], int(key)).items():
                if sl.stop > sl.start:
                    sel = np.zeros(len(d["issue"]), bool)
                    sel[sl] = True
                    months[month] = {
                        tf: directions(d, j, tf, sel, weights[0])
                        for j, tf in enumerate(SCALES)
                    }
    need(
        w.digest(back) == digest
        and len(take) == 50
        and len(months) == 18
        and all(
            sum(m[tf]["trial"]["n"] for m in months.values())
            == pages["pooled"][tf]["side"]["n"]
            for tf in SCALES
        ),
        "SREAD_TOTAL",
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
        regimes=regimes,
        decision=decision(pages, months),
        matched_inputs_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=STEPS,
        optimizer_updates=len(coeff) * STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
