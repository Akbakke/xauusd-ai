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
ORIENT, PAIR = "oread", "ORIENTED_SIDE.npz"
DIRECT, DI_CK = "diread", "DIRECT_DI.npz"
PRICE, PRICE_CK = "difit", "PRICE_DI.npz"
MOVE, MOVE_CK = "mread", "MOVE_READOUT.npz"
ROLL, ROLL_CK = "rread", "ROLLING_READOUT.npz"
H1READ = "h1read"
H1CAL, CAL_CK = "h1cal", "H1_CALIBRATION.npz"
INDICATOR, INDICATOR_CK = "iread", "INDICATOR_FIRST.npz"
RECHECK, RECHECK_CK = "rfit", "RECHECK_FIT.npz"
STEPS = 12
SCALES = state.native.TIMEFRAMES
TASKS = ("activity", "side", "turn")


def recipe(role=ROLE):
    if role == RECHECK:
        from gx1.audit import native_m5_post_hit_recheck_fit_v1 as recheck_fit

        return recheck_fit.recipe()
    if role == INDICATOR:
        from gx1.audit import native_m5_post_hit_indicator_first_v1 as indicators

        return indicators.recipe()
    need(role in (ROLE, ORIENT, DIRECT, PRICE, MOVE, ROLL, H1READ, H1CAL), "SREAD_ROLE")
    if role in (ROLL, H1READ, H1CAL):
        from gx1.audit import native_m5_post_hit_rolling_readout_v1 as rolling

        return rolling.recipe(role)
    if role == MOVE:
        from gx1.audit import native_m5_post_hit_move_readout_v1 as movement

        return movement.recipe()
    if role == PRICE:
        from gx1.audit import native_m5_post_hit_di_close_v1 as di_close

        return di_close.price_recipe()
    if role == DIRECT:
        parent = recipe(ORIENT)
        return dict(
            parent,
            role=DIRECT,
            field="di_spread_signed",
            scales=list(SCALES),
            control="Exact uncentered OREAD control including the fixed prior, 128 coordinates, original activity, first reversal and unknown-start forecasts.",
            trial="Add only five slopes on the last closed signed DI spreads. Standardize by issued earlier fit rows within year. Fit only known starts with issued active known side, same 12 zero-start Newton steps with unit weights, initial mean Hessian diagonal as ridge, no intercept or threshold change. Reload all 15 heads before later assessment.",
            decision=parent["decision"]
            + " Also require strictly smaller absolute M5 bias in each year and pooled.",
        )
    if role == ORIENT:
        return dict(
            recipe(),
            role=ORIENT,
            control="SREAD 003 frozen checkpoint for activity, first reversal and unknown start. Fit the conditional side correction again on issued active labels with a known direction at issue, preserving the cell prior and the original 128 coordinates.",
            trial="The same fit with each row of hidden coordinates multiplied by +1 for known UP at issue or -1 for known DOWN. Same offset, ridge, 12 zero-start Newton steps, 0.5 threshold and masks in both fits. Save and reload all 30 corrections before later scores.",
            decision="Require lower side and joint Brier and log loss on every scale and year and pooled. Upper paired 97.5 percentiles below zero in 2024 and pooled. Higher side AUC. Neither recall, absolute bias, mean absolute monthly bias nor matched accuracy versus persistence may worsen. Require exact frozen activity and turn predictions and the same SREAD support. Reject jointly supported regimes with lower balanced accuracy and higher Brier and log loss together. Report endpoint switches and first reversals separately. No automatic scaling or selection.",
        )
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
    failed = policy[boot.SREAD_SOLVER.lower()]
    original = read(failed["plan"])
    need(
        failed == node[boot.SREAD_SOLVER.lower()]
        and failed["terminal"] == ctx.previous_terminal
        and failed["state"] == "FAILED_CONSUMED"
        and failed["remaining_invocations"] == 0
        and failed["result"] is None
        and failed["claim"] == read(ctx.previous_terminal)["claim"]
        and failed["final_archive"]["sha256"]
        == "82ec8b9515dc4d475f7ee195ca5d6b18e86bd3d3e7a5c2a81a818e0e8e14a5fa"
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
        and original["trajectory"]["recipe"] == recipe()
        and original["updates_per_arm"] == STEPS,
        "SREAD_UNCHANGED_DESIGN",
    )
    state.diag.context.archive_verified(
        failed["final_archive"], failed["plan"], "FINAL", name=boot.SREAD_SOLVER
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


def oriented_sources(policy, ctx):
    lane = pool.first.pcfit.ten.previous(ctx, policy)
    previous = read(lane["plan"], run.side(boot.SREAD, "PLAN"))
    result = read(lane["result"], h.EVIDENCE / boot.SREAD / "RESULT.json")
    _, old, inputs, evidence = sources(policy, boot.state_readout_boot())
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    need(
        lane["result"]
        == goal["evidence"]["post_hit_sread_state"]["result"]
        == goal["direction_program"]["decade"]["sread_state_evidence"]
        and previous["trajectory"]["recipe"] == recipe()
        and previous["inputs"] == inputs
        and previous["folds"] == old["folds"]
        and previous["state_certificate"] == old["state_certificate"]
        and previous["train_rows"] == old["train_rows"]
        and previous["evidence"] == evidence
        and result["decision"] == decision(result["pages"], result["months"])
        and result["matched_inputs_unchanged"]
        and not result["scaling_authorized"]
        and not result["payload"]["denied_attempts"],
        "OREAD_PARENT",
    )
    inputs[CK] = result["outputs"][CK]["arrays"]
    h.typed(inputs[CK], h.EVIDENCE / boot.SREAD / CK)
    evidence.extend(
        lane[k] for k in ("terminal", "plan", "claim", "result", "final_archive")
    )
    return lane, old, inputs, evidence


def make(role=ROLE):
    config = recipe(role)
    name = run.ROLES[role]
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
        and q["recipe"] == config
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
    source = oriented_sources if role == ORIENT else sources
    if role == DIRECT:
        from gx1.audit import native_m5_post_hit_side_prior_v1 as direct

        source = direct.direct_sources
    if role == PRICE:
        from gx1.audit import native_m5_post_hit_di_close_v1 as di_close

        source = di_close.price_sources
    if role == MOVE:
        from gx1.audit import native_m5_post_hit_move_readout_v1 as movement

        source = movement.sources
    if role in (ROLL, H1READ, H1CAL):
        from gx1.audit import native_m5_post_hit_rolling_readout_v1 as rolling

        source = rolling.sources
    if role == INDICATOR:
        from gx1.audit import native_m5_post_hit_indicator_first_v1 as indicators

        source = indicators.sources
    if role == RECHECK:
        from gx1.audit import native_m5_post_hit_recheck_fit_v1 as recheck_fit

        source = recheck_fit.sources
    lane, old, inputs, evidence = source(read(ref(h.POLICY)), ctx)
    return dict(
        schema="gx1_state_readout_v1",
        name=name,
        role=role,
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
        output_names=[
            {
                ROLE: CK,
                ORIENT: PAIR,
                DIRECT: DI_CK,
                PRICE: PRICE_CK,
                MOVE: MOVE_CK,
                ROLL: ROLL_CK,
                H1READ: ROLL_CK,
                H1CAL: CAL_CK,
                INDICATOR: INDICATOR_CK,
                RECHECK: RECHECK_CK,
            }[role]
        ],
        **(
            {k: old[k] for k in ("parent_result", "state_result")}
            if role == DIRECT
            else {}
        ),
        folds=old["folds"],
        **({k: old[k] for k in ("axes", "iread_result", "recheck_result")} if role == RECHECK else {}),
        **(
            {k: old[k] for k in ("snapshot", "axes", "hidden_result", "split_result", "frozen_targets")}
            if role == INDICATOR else {}
        ),
        **({k: old[k] for k in ("rread_result", "fit_states")} if role in (H1READ, H1CAL) else {}),
        **(
            {k: old[k] for k in ("scale_result", "h1read_result")}
            if role == H1CAL else {}
        ),
        **(
            {k: old[k] for k in ("state_certificate", "train_rows")}
            if role not in (PRICE, MOVE, ROLL, H1READ, H1CAL, INDICATOR, RECHECK)
            else {k: old[k] for k in ("source_spec", "source_metadata")}
            if role in (MOVE, ROLL, H1READ, H1CAL, INDICATOR, RECHECK)
            else {}
        ),
        trajectory=dict(recipe=config, evaluation=q["evaluation"]),
        updates_per_arm=STEPS,
        full_epoch=False,
        maximum_invocations=1,
        execution=dict(
            guard_limits=run.limits(role),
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


def orient_fit(ids, x, y, up):
    need(
        up.dtype == bool
        and up.shape == y.shape
        and np.array_equal(ids % 3, 1 + up.astype(int)),
        "OREAD_KNOWN",
    )
    control, ct = fit_cell(ids, x, y)
    trial, tr = fit_cell(ids, np.where(up[:, None], x, -x), y)
    need(
        np.array_equal(control[:9], trial[:9])
        and ct["counts"] == tr["counts"]
        and ct["ridge"] == tr["ridge"]
        and ct["objective"][0] == tr["objective"][0],
        "OREAD_MATCH",
    )
    return control, trial, ct, tr


def orient_predict(ids, x, source, control, trial):
    known = ids % 3 != 0
    sign = np.where(ids % 3 == 2, 1, -1)
    need(
        np.array_equal(source[ids[known]], control[ids[known]])
        and np.array_equal(control[:9], trial[:9]),
        "OREAD_SAME_PRIOR",
    )
    gap = np.repeat(predict(ids, x, source)[:, 1:2], 2, axis=1)
    # Score only with the current direction. The endpoint never enters these logits.
    observed = ids[known]
    gap[known, 0] = predict(observed, x[known], control)[:, 1]
    gap[known, 1] = predict(observed, x[known] * sign[known, None], trial)[:, 1]
    continued = sign[known] * source[observed] + x[known].astype(float) @ trial[9:]
    need(
        np.allclose(sign[known] * gap[known, 1], continued, atol=1e-12, rtol=0)
        and np.array_equal(gap[~known, 0], gap[~known, 1]),
        "OREAD_IDENTITY",
    )
    return gap


def switches(d, j, tf):
    active, y = labels(d, j)["side"]
    known = active & d["current_direction_known"][:, j]
    now = d["current_up"][known, j]
    changed = now != y[known]
    first = d["turn"][known, j]
    continuous = d["continuous"][known, j]
    result = dict(
        n=len(now),
        changed=int(changed.sum()),
        observed_first=int(first.sum()),
        first_and_changed=int((first & changed).sum()),
        returned=int((first & ~changed & continuous).sum()),
        unknown_start=int((active & ~d["current_direction_known"][:, j]).sum()),
    )
    for i, arm in enumerate(("control", "trial")):
        relative = d[tf + "side"][known, i] * np.where(now, 1, -1)
        result[arm] = dict(
            correct_switch=int(((relative < 0) & changed).sum()),
            wrong_switch=int(((relative < 0) & ~changed).sum()),
            tie_continuation=int(((relative == 0) & ~changed).sum()),
            change_auc=pool.first.dm.rank(-relative, changed)["auc"],
        )
    return result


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


def directions(d, j, tf, take, weeks, *, detailed=False):
    mask, y = labels(d, j)["side"]
    use = mask & take
    report = {}
    for i, arm in enumerate(("control", "trial")):
        gap = d[tf + "side"][use, i]
        report[arm] = side_counts(gap, y[use], weeks[use])
        if detailed and report[arm]["supported"]:
            stats = pool.first.dm.forecast_stats(gap, y[use])
            report[arm].update(
                {k: stats[k] for k in ("balanced", "brier", "log_loss", "auc")}
            )
    return report


def decision(pages, months, regimes=None):
    oriented = regimes is not None
    stops, missing = [], []
    for key in pool.WINDOWS:
        group = [
            m
            for k, m in sorted(months.items())
            if key == "pooled" or k.startswith(key + "-")
        ]
        need(len(group) == (18 if key == "pooled" else 6), "SREAD_MONTHS")
        for tf in SCALES:
            prefix = key + "_" + tf + "_"
            page = pages[key][tf]
            for task in (*TASKS, "market"):
                z = page[task]
                for loss in ("brier", "log"):
                    if oriented and task in ("activity", "turn"):
                        need(
                            z[loss]["delta"] == 0
                            and z[loss]["control"] == z[loss]["trial"],
                            "OREAD_INVARIANT",
                        )
                        continue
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
            if oriented:
                for name, arm in sorted(regimes[key][tf].items()):
                    c0, t0 = arm["control"], arm["trial"]
                    if (
                        c0["supported"]
                        and t0["supported"]
                        and t0["balanced"] < c0["balanced"]
                        and t0["brier"] > c0["brier"]
                        and t0["log_loss"] > c0["log_loss"]
                    ):
                        stops.append(prefix + "group_" + name)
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


def read_fold(p, guard, states, year, file):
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
    axis = dict(
        total=len(prob),
        fit=fit.stop,
        purged=later.start - fit.stop,
        later=len(prob) - later.start,
        last_fit_mature=int(d["issue"][fit.stop - 1] + prior.DAY),
        first_assessed=int(d["issue"][later.start]),
        last_issue=int(d["issue"][-1]),
        last_mature=int(d["issue"][-1] + prior.DAY),
    )
    return d, raw, cache, fit, later, axis


def assess(rows, masks, original=None):
    oriented = original is not None
    pages, months, regimes = {}, {}, {}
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
            tf: {
                k: directions(d, j, tf, v, weights[0], detailed=oriented)
                for k, v in take.items()
            }
            for j, tf in enumerate(SCALES)
        }
        if oriented:
            for j, tf in enumerate(SCALES):
                page = pages[key][tf]
                old_page = original["pages"][key][tf]
                page["switches"] = switches(d, j, tf)
                need(
                    page["side"]["persistence"] == old_page["side"]["persistence"]
                    and page["market"]["counts"] == old_page["market"]["counts"]
                    and all(
                        page[task]["control"]
                        == page[task]["trial"]
                        == old_page[task]["trial"]
                        and all(
                            abs(
                                page[task][loss]["trial"]
                                - old_page[task][loss]["trial"]
                            )
                            < 1e-12
                            for loss in ("brier", "log")
                        )
                        for task in ("activity", "turn")
                    ),
                    "OREAD_FROZEN_HEADS",
                )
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
        len(take) == 50
        and len(months) == 18
        and all(
            sum(m[tf]["trial"]["n"] for m in months.values())
            == pages["pooled"][tf]["side"]["n"]
            for tf in SCALES
        ),
        "SREAD_TOTAL",
    )
    return pages, months, regimes


def measure(p, guard):
    output = PAIR if p["role"] == ORIENT else CK
    need(
        p["trajectory"]["recipe"] == recipe(p["role"])
        and p["output_names"] == [output]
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
    oriented = p["role"] == ORIENT
    if oriented:
        original = read(p["previous_result"])
        saved = a.load_named(p["inputs"][CK], guard, tuple(original["trace"]))
        need(
            len(saved) == 45 and w.digest(saved) == original["checkpoint_sha256"],
            "OREAD_PARENT_CHECKPOINT",
        )
        for array in saved.values():
            array.setflags(write=False)
    states = state.states(p, guard)
    data, coeff, trace, axis = {}, {}, {}, {}
    for year, file in zip(prior.grad.YEARS, prior.grad.FILES, strict=True):
        key = str(year)
        d, raw, cache, fit, later, axis[key] = read_fold(p, guard, states, year, file)
        data[key] = (d, raw, cache, fit, later, w.digest(raw), w.digest(cache))
        for j, tf in enumerate(SCALES):
            ids = cells(d, j)[fit]
            for task, (use, y) in labels(d, j).items():
                k = "beta_" + key + "_" + tf + "_" + task
                mask = use[fit]
                if oriented:
                    if task != "side":
                        continue
                    mask = mask & d["current_direction_known"][fit, j]
                    (
                        coeff[k],
                        coeff[k + "_oriented"],
                        trace[k],
                        trace[k + "_oriented"],
                    ) = orient_fit(
                        ids[mask],
                        cache["hidden"][fit][mask],
                        y[fit][mask],
                        d["current_up"][fit, j][mask],
                    )
                    continue
                coeff[k], trace[k] = fit_cell(
                    ids[mask], cache["hidden"][fit][mask], y[fit][mask]
                )
    need(
        len(coeff) == (30 if oriented else 45)
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"],
        "SREAD_INPUTS",
    )
    item = a.save(p, output, coeff)
    back = a.load_named(item["arrays"], guard, tuple(coeff))
    digest = w.digest(coeff)
    need(w.digest(back) == digest, "SREAD_CHECKPOINT")
    masks, rows = {}, {}
    for key, (d, raw, cache, fit, later, raw_sha, cache_sha) in data.items():
        entry = p["folds"][key]
        old = read(entry["plan"])
        for j, tf in enumerate(SCALES):
            ids = cells(d, j)
            for task, (use, y) in labels(d, j).items():
                k = "beta_" + key + "_" + tf + "_" + task
                if oriented:
                    d[tf + task + "_unseen"] = (
                        np.array(original["trace"][k]["counts"])[ids] == 0
                    )
                    if task != "side":
                        d[tf + task] = np.repeat(
                            predict(ids, cache["hidden"], saved[k])[:, 1:2], 2, axis=1
                        )
                        continue
                    gap = d[tf + task] = orient_predict(
                        ids, cache["hidden"], saved[k], back[k], back[k + "_oriented"]
                    )
                    mask = use[fit] & d["current_direction_known"][fit, j]
                    for i, ck in enumerate((k, k + "_oriented")):
                        trace[ck]["fit"] = pool.first.dm.forecast_stats(
                            gap[fit, i][mask], y[fit][mask]
                        )
                    continue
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
    pages, months, regimes = assess(rows, masks, original if oriented else None)
    need(
        w.digest(back) == digest
        and (
            not oriented
            or (
                w.digest(saved) == original["checkpoint_sha256"]
                and axis == original["axis"]
            )
        ),
        "SREAD_FINAL_DIGEST",
    )
    return dict(
        role=p["role"],
        trajectory=p["trajectory"],
        outputs={output: item},
        checkpoint_sha256=digest,
        trace=trace,
        axis=axis,
        pages=pages,
        months=months,
        regimes=regimes,
        decision=decision(pages, months, regimes if oriented else None),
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
