"""Paired sequence starts on mature TRAIN prefixes with isolated cold replays."""

import time
import torch
from gx1.audit import native_m5_post_hit_prefix_initial_v1 as init
from gx1.audit import native_m5_post_hit_h22_initial_v1 as earlier

ten, a, h, w, need, read, ref = init.ten, init.a, init.h, init.w, init.need, init.read, init.ref
run, boot, post, epoch = ten.run, ten.boot, ten.post, ten.init.epoch
BUDGET = dict(f22w=4, f22c=2, f22r=init.STEPS, h22w=4, h22c=2, h22r=earlier.STEPS)
YEAR = 2021
BUDGET.update(f23w=4, f23c=2, f23r=554, h23w=4, h23c=2, h23r=2217)
BUDGET.update(f24w=4, f24c=2, f24r=831, h24w=4, h24c=2, h24r=2494)


BUDGET.update({role: BUDGET["f"+role[1:]] for role in run.SPREAD})


def recipe(full, *, history=False, cut=2022, spread=False):
    if spread:
        from gx1.audit import native_m5_post_hit_interleave_v1 as distribution
        need(not history, "SPREAD_RECENT_ONLY")
        original = recipe(full, cut=cut)
        return dict(original, role="s"+original["role"][1:],
                    order=distribution.protocol()["schedule"], allocation_seed=distribution.SEED)

    need(cut in (2022, 2023, 2024), "FOLD_RECIPE")
    if cut == 2024:
        tag = "h24" if history else "f24"
        start = 2015 if history else 2021
        return dict(
            ten.recipe(full),
            role=tag + ("r" if full else "_mechanics"),
            order=f"Mature {start}-2023 TRAIN in chronological order once" if full else
                  "Final four groups of 2023, local AdamW cursor only",
            checkpoint_after=list(range(start, cut)) if full else post.RESUME,
        )
    if cut == 2023 and history:
        return dict(
            recipe(full, history=True, cut=2022),
            role="h23r" if full else "h23_mechanics",
            order="Mature 2015-22 TRAIN once in chronological order, 566839 rows"
            if full
            else "Last three groups of 2019 and first of 2020, local AdamW cursor only",
            checkpoint_after=list(range(2015, cut)) if full else post.RESUME,
        )
    if cut == 2023:
        return dict(
            ten.recipe(full),
            role="f23r" if full else "f23_mechanics",
            order="Mature 2021-22 TRAIN once in chronological order, 141736 rows"
            if full
            else "Last three groups of 2021 and first of 2022, local AdamW cursor only",
            checkpoint_after=[2021, 2022] if full else post.RESUME,
        )
    if history:
        return dict(
            ten.recipe(full),
            role="h22r" if full else "h22_mechanics",
            order="Mature 2015-21 TRAIN once in chronological order, 495693 rows"
            if full
            else "Last three groups of 2019 and first of 2020, local AdamW cursor only",
            checkpoint_after=list(earlier.YEARS) if full else post.RESUME,
        )
    return dict(
        ten.recipe(full),
        role="f22r" if full else "f22_mechanics",
        order="Mature 2021 in chronological order, 70590 rows"
        if full
        else "Last four batches of the mature 2021 prefix, local AdamW cursor only",
        checkpoint_after=[YEAR] if full else post.RESUME,
    )


def visits(schedule, full, *, history=False, cut=2022):
    order = init.prefix.visits(schedule)
    need(cut in (2022, 2023, 2024), "FOLD_CUTOFF")
    if cut == 2024:
        prior = visits(schedule[:-1], True, history=history, cut=2023)
        need(order[:-277] == prior and schedule[-1]["year"] == 2023
             and schedule[-1]["rows"] == 70684
             and len(order) == BUDGET["h24r" if history else "f24r"]
             and sum(v[-1] for v in order) == (637523 if history else 212420)
             and [v[2:] for v in order[-4:]] ==
                 [[2023, 273, 256], [2023, 274, 256], [2023, 275, 256], [2023, 276, 28]],
             "F24_ORDER")
        return order if full else order[-4:]
    if cut == 2023 and history:
        recent = visits(schedule[-2:], True, cut=cut)
        need(
            [z["year"] for z in schedule] == list(range(2015, cut))
            and len(order) == BUDGET["h23r"] and sum(v[-1] for v in order) == 566839
            and [v[1:] for v in order[-len(recent):]] == [v[1:] for v in recent]
            and [v[2:] for v in order[1382:1386]]
            == [[2019, 274, 256], [2019, 275, 256], [2019, 276, 36], [2020, 0, 256]],
            "H23_ORDER",
        )
        return order if full else order[1382:1386]
    if cut == 2023:
        need(
            [(x["year"], x["rows"]) for x in schedule] == [(2021, 70855), (2022, 70881)]
            and len(order) == 554 and order[-1] == [554, 1, 2022, 276, 225]
            and [v[2:] for v in order[274:278]]
            == [[2021, 274, 256], [2021, 275, 256], [2021, 276, 199], [2022, 0, 256]],
            "F23_ORDER",
        )
        return order if full else order[274:278]
    if history:
        need(
            [z["year"] for z in schedule] == list(earlier.YEARS)
            and len(order) == earlier.STEPS
            and sum(v[-1] for v in order) == earlier.ROWS
            and order[-1] == [1939, 1, 2021, 275, 190]
            and [v[2:] for v in order[1382:1386]]
            == [[2019, 274, 256], [2019, 275, 256], [2019, 276, 36], [2020, 0, 256]],
            "H22_ORDER",
        )
        return order if full else order[1382:1386]
    need(
        len(schedule) == 1
        and len(order) == init.STEPS
        and sum(v[4] for v in order) == init.ROWS
        and order[-1] == [276, 1, 2021, 275, 190],
        "FOLD22_ORDER",
    )
    return order if full else order[-4:]


def evaluation(*, history=False, cut=2022, spread=False):
    if spread:
        need(not history and cut in init.prefix.CUTS, "SPREAD_ROLE")
        return dict(
            gate=ten.evaluation(), role=f"{cut}_recent",
            control=f"post_hit_f{cut%100}r", comparison="One fixed stratified order vs chronological. All truth labels, clocks and causal histories stay together. Dropout is position-dependent. No seed search.",
            period="One untouched start per TRAIN prefix from 2021. Hold out the next year, 2022/23/24 respectively. Maturity strictly before Jan 1. Score only after all three are frozen, no adaptive changes between folds.",
            mechanics="Same four rehearsal groups at the original cursors. Require replay of both steps, weights, AdamW and RNG from step two. Full fit from INITIAL only.",
            decision="On identical known unequal +60 versus +5 TRAIN pairs require less absolute UP call bias, higher balanced accuracy, no reduction of either recall, AUC or correct count, and no higher Brier or log loss, pooled and in 2024. Require lower monthly mean absolute bias and no worse +5 or +10 balanced accuracy, first-hit NLL or either ordered reversal Brier in both. Otherwise reject for expansion.",
            stability="Report each year, month, session and prebound trend, volatility and MTF groups as in HIDDEN_GROUPS. Use the existing paired week-block uncertainty and support rules. Missing support is inconclusive. No scaling on material deterioration in a supported regime. No inference from reused TRAIN alone.",
            estimate="Previous comparable fits 1802, 3598, 5386 seconds. Stop on any drift or monitor failure. No DEV, TEST, threshold fit, trading or scale.",
        )

    need(cut in (2022, 2023, 2024), "FOLD_ROLE")
    if cut == 2024:
        return dict(
            evaluation(cut=2023),
            role="2024_history" if history else "2024_recent",
            scope="One pass from the earlier-only INITIAL on " + ("637523 rows from 2015" if history else
                  "212420 rows from 2021") + " through 2023. No 2024 data.",
            mechanics="Exact step 2 cold replay through 256 rows and the 28-row 2023 tail. Fit from INITIAL only.",
        )
    if cut == 2023 and history:
        return dict(
            evaluation(cut=cut),
            role="2023_history",
            scope="One pass on the 566839 mature 2015-2022 TRAIN rows from their untouched start. Preserve both earlier-only references.",
            mechanics="Require independent replay of the 36-row 2019 tail and first 256 rows of 2020. No mechanics state used in fit.",
        )
    if cut == 2023:
        return dict(
            gate=ten.evaluation(),
            role="2023_recent",
            scope="Reference only. One pass over the complete 141736 mature 2021-22 rows from their untouched start. No statistics from 2023 or later.",
            mechanics="Require exact cold replay over the 199-row 2021 tail and first 256 rows of 2022. Fit from INITIAL only.",
            limits="No held-year prediction, intermediate selection, DEV, TEST, tuning, scaling or economic conclusion.",
        )
    if history:
        return dict(
            gate=ten.evaluation(),
            role=earlier.KEY,
            scope="Train 2015 to 2021 once from the purged INITIAL. Preserve the frozen recent and PCONTRAST references. Hold out 2022. Never initialize from the ten-year fit.",
            mechanics="Replay the 36-row 2019 tail and first 2020 group in a new process from local step two. Require identical outputs, weights, optimizer and random state. No mechanics state for the one-pass fit.",
            limits="No intermediate selection, held-year prediction, DEV, TEST, scaling or economic conclusion.",
        )
    return dict(
        gate=ten.evaluation(),
        role="2022_recent",
        scope="Train only on 70590 mature 2021 issues using the bound prefix INITIAL. Hold out 2022. Fixed one pass, no intermediate model selection. No prior model state or full-period thresholds.",
        mechanics="Exact final four chronological batches in separate qualification. Restore step two in a fresh process, match remaining steps and complete model, optimizer and random state. Fresh untouched weights for fit.",
        limits="Reference for one paired TRAIN comparison only. No evaluation in this job. Prior DEV rejection stands. No scale, DEV, TEST, trading or spending.",
    )


def make(role):
    history = role in run.HISTORY22 + run.HISTORY23 + run.HISTORY24
    paired = role in run.FOLD23 + run.HISTORY23 + run.FOLD24 + run.HISTORY24
    spread = role in run.SPREAD
    if spread:
        from gx1.audit import native_m5_post_hit_spread_initial_v1 as source
        cut = 2000 + int(role[1:3])
        paired, stages = True, boot.SPREAD
        roles = tuple(k for k in run.SPREAD if k[:3] == role[:3])
        arm, key, parent = f"{cut}_recent", "spread_initial", "interleave_evidence"
    elif role in run.FOLD24 + run.HISTORY24:
        from gx1.audit import native_m5_post_hit_f24_initial_v1 as source

        stages, cut = boot.FOLD24, source.CUT
        roles = run.HISTORY24 if history else run.FOLD24
        arm, key, parent = source.KEYS[1 if history else 0], "f24_initial", "paired23_evidence"
    elif paired:
        from gx1.audit import native_m5_post_hit_fold_initial_v1 as source

        stages, cut = boot.FOLD23, source.CUT
        roles = run.HISTORY23 if history else run.FOLD23
        arm, key, parent = source.KEYS[1 if history else 0], "f23_initial", "paired22_evidence"
    else:
        source = earlier if history else init
        stages, roles = (boot.HISTORY22, run.HISTORY22) if history else (boot.FOLD22, run.FOLD22)
        arm, cut = source.KEY, source.CUT
        key = "h22_initial" if history else "prefix_initial"
        parent = "f22pc_evidence" if history else "prefix_evidence"
    warm_role, cold_role, fit_role = roles
    full = role == fit_role
    name = run.ROLES[role]
    ctx = boot.passage_boot(name)
    qref = ref(ctx.qual_path)
    q = read(qref)
    head = q["source_commit"]
    h.head_clear(head)
    need(
        role in BUDGET
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and not q["real_models_or_data_loaded"]
        and q["cases_passed"] > 0
        and q["name"] == name
        and q["recipe"] == recipe(full, history=history, cut=cut, spread=spread)
        and q["evaluation"] == evaluation(history=history, cut=cut, spread=spread)
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"]),
        "FOLD22_SOURCES",
    )
    reboot = ref(ctx.post_path)
    proof = boot.require_current_boot(
        reboot, source_commit=head, source_qualification=qref, context=ctx
    )
    runtime = ref(run.side(name, "RUNTIME"))
    live = read(runtime)
    run.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    lane = ten.previous(ctx, policy)
    last = read(lane["result"])
    item = goal["evidence"]["post_hit_" + key]
    bound = boot.passage_boot(stages[0]).previous_terminal
    base = read(item["plan"], source.PLAN)
    initial = read(item["result"], source.ROOT / "RESULT.json")
    need(
        item["terminal"] == bound
        and item["result"] == read(bound)["result"] == program["decade"][key + "_evidence"]
        and item["plan"] == initial["plan"] == read(bound)["plan"]
        and source.check_result(initial, base)
        and base["protocol"] == source.protocol()
        and base["parent_result"] == program["decade"][parent]
        and not program["launch_authority"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["regime_robustness"]["scale_authority"]
        and live["source_commit"] == head
        and all(live[k] == proof["after"][k] for k in ("wsl_boot_id", "physical_windows_boot_id"))
        and all(live[k] == base["metadata"]["runtime"][k] for k in ("library_versions", "gpu"))
        and base["cublas_workspace_config"] == ":4096:8",
        "FOLD22_BASE",
    )
    if paired:
        years = tuple(range(2015 if history else 2021, cut))
        base = dict(
            base,
            years=list(years),
            initial_sha256=base["initial_sha256"][arm],
            schedule=base["schedules"][arm],
            axes={str(y): base["axes"][str(y)] for y in years},
            inputs={k: base["inputs"][k] for k in ("archive", arm, *map(str, years))},
        )
    else:
        years = earlier.YEARS if history else (YEAR,)
    tr = dict(
        initial_plan=item["plan"],
        initial_result=item["result"],
        post_hit_recipe=recipe(full, history=history, cut=cut, spread=spread),
        visits=visits(base["schedule"], full, history=history, cut=cut),
        initial_sha256=base["initial_sha256"],
        evaluation=evaluation(history=history, cut=cut, spread=spread),
    )
    need(
        tuple(base["years"]) == years
        and set(base["inputs"]) == {"archive", arm, *map(str, years)},
        "FOLD22_FILES",
    )
    inputs = {
        k: base["inputs"][k]
        for k in ("archive", arm, *sorted({str(v[2]) for v in tr["visits"]}))
    }
    refs = [
        bound,
        item["plan"],
        item["result"],
        ctx.previous_terminal,
        lane["plan"],
        lane["result"],
        lane["final_archive"],
        base["parent_plan"],
        base["parent_result"],
        base["starts"],
        base["snapshot"],
        base["label_result"],
    ]
    if spread:
        frozen = goal["evidence"][tr["evaluation"]["control"]]
        control = read(frozen["result"])
        old = control["trajectory"]
        need(frozen["result"] == program["decade"][f"f{cut%100}r_evidence"]
             and read(frozen["terminal"])["result"] == frozen["result"]
             and old["initial_result"] == base["controls"][arm]
             and old["initial_sha256"] == tr["initial_sha256"]
             and old["post_hit_recipe"] == recipe(True, cut=cut)
             and old["visits"] == visits(base["schedule"], True, cut=cut)
             and control["optimizer_updates"] == len(old["visits"])
             and control["final_sha256"] == frozen["final_sha256"]
             and control["full_epoch"] and not control["dev_scored"] and not control["test_data_used"],
             "SPREAD_MATCHED_CONTROL")
        refs.extend([frozen["terminal"], frozen["result"],old["initial_result"]])
    elif paired:
        refs.append(base["support_source"])
        if history:
            prior_fit = boot.HISTORY24 if cut == 2024 else boot.HISTORY23
            proof_pc = boot.passage_boot(prior_fit[0]).previous_terminal
            pc_role = "f24pc" if cut == 2024 else "f23pc"
            frozen = goal["evidence"]["post_hit_" + pc_role]
            need(
                frozen["terminal"] == proof_pc
                and frozen["result"] == read(proof_pc)["result"] == program["decade"][pc_role + "_evidence"]
                and read(frozen["result"])["checkpoint_sha256"] == frozen["checkpoint_sha256"],
                "HISTORY_CONTRAST",
            )
            refs.extend((proof_pc, frozen["result"]))
    elif history:
        refs.extend([base["recent_initial"], base["support_source"]])
    if role == cold_role:
        need(
            tr == last["trajectory"] and last["cursor"] == 4 and last["role"] == warm_role,
            "FOLD22_WARM",
        )
        inputs[post.CK] = last["outputs"][post.CK]["arrays"]
    elif full:
        warmref = read(lane["plan"])["previous_result"]
        warm = read(warmref)
        post.require_replay(last, warm)
        need(
            last["replay_exact"]
            and last["role"] == cold_role
            and warm["role"] == warm_role
            and last["rows"] == (284 if cut == 2024 else 292 if history else 455 if cut == 2023 else 446)
            and warm["rows"] == (796 if cut == 2024 else 804 if history else 967 if cut == 2023 else 958)
            and last["trajectory"]
            == dict(
                tr,
                post_hit_recipe=recipe(False, history=history, cut=cut, spread=spread),
                visits=visits(base["schedule"], False, history=history, cut=cut),
            )
            and post.CK not in inputs,
            "FOLD22_FRESH",
        )
        refs.append(warmref)
    outputs = [epoch.checkpoint(y) for y in years] if full else [post.CK] if role == warm_role else []
    return dict(
        {
            k: base[k]
            for k in (
                "axes",
                "factory",
                "snapshot",
                "starts",
                "schedule",
                "chronology",
                "initial_sha256",
                "label_result",
                "years",
                "cublas_workspace_config",
                *(() if history or paired else ("support",)),
            )
        },
        schema=f"gx1_{arm}_train_v1",
        name=name,
        role=role,
        source_commit=head,
        qualification=qref,
        previous_terminal=ctx.previous_terminal,
        previous_result=lane["result"],
        parent_final=lane["final_archive"],
        reboot=reboot,
        runtime=runtime,
        metadata=dict(runtime=live),
        trajectory=tr,
        inputs=inputs,
        output_root=str(h.EVIDENCE / name),
        output_names=outputs,
        updates_per_arm=BUDGET[role],
        full_epoch=full,
        maximum_invocations=1,
        evidence=list({x["path"]: x for x in refs}.values()),
        execution=dict(guard_limits=run.limits(role), memory="20G", swap="512M", job_class="trainer"),
        TEST_authorized=False,
        scaling_authorized=False,
        dev_scored=False,
        selection=False,
    )


def measure(p, guard):
    role, tr = p["role"], p["trajectory"]
    cold, full = role == "f22c", role == "f22r"
    need(
        p["full_epoch"] is full
        and (post.CK in p["inputs"]) is cold
        and tr["visits"] == visits(p["schedule"], full)
        and tr["post_hit_recipe"] == recipe(full),
        "FOLD22_ROLE",
    )
    provider, model = init.build(p, guard)
    rows, target, clock = init.training_data(p, guard, provider)
    data = (provider, dict(source_rows=rows), target, clock)
    models, opts = {"sequence": model}, {"sequence": w.optimizer(model)}
    need(
        not opts["sequence"].state and w.digest(a.state_arrays(model)) == tr["initial_sha256"],
        "FOLD22_START",
    )
    outputs, steps, times = {}, [], []
    checkpoint = None
    if cold:
        prior = read(p["previous_result"])
        item = prior["outputs"][post.CK]
        need(item["arrays"] == p["inputs"][post.CK], "FOLD22_COLD_FILE")
        arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
        checkpoint = prior["checkpoint_sha256"]
        w.restore(models, opts, arrays, post.RESUME, tr, checkpoint)
        del arrays
    for cursor, visit in enumerate(tr["visits"], 1):
        if cold and cursor <= post.RESUME:
            continue
        start = time.monotonic()
        number, _, year, index, size = visit
        support = epoch.support(target, clock, index, size)
        need(support == p["support"][index] and year == YEAR and number == index + 1, "FOLD22_SUPPORT")
        step = post.update(models, opts, data, cursor, index, size)
        need(step["support"] == support[0] and set(step["arms"]) == {"sequence"}, "FOLD22_STEP")
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        steps.append(dict(step, visit=visit, support_by_loss=support))
        if role == "f22w" and cursor == post.RESUME:
            saved = w.snapshot(models, opts, cursor, tr)
            checkpoint = w.digest(saved)
            outputs[post.CK] = a.save(p, post.CK, saved)
            back = a.load_named(outputs[post.CK]["arrays"], guard, tuple(saved))
            need(w.digest(back) == checkpoint, "FOLD22_SAVE")
            del saved, back
        if cursor <= 4 or cursor % 25 == 0 or cursor == init.STEPS:
            print("FOLD22", cursor, number, size, round(sum(times), 1), flush=True)
    if full:
        name, output, checkpoint = epoch.save(p, guard, models, opts, cursor, YEAR)
        outputs[name] = output
    final = w.digest(w.snapshot(models, opts, cursor, tr))
    n = sum(v["visit"][4] for v in steps)
    peak = torch.cuda.max_memory_reserved()
    need(
        len(steps) == p["updates_per_arm"] == BUDGET[role]
        and cursor == (init.STEPS if full else 4)
        and n == (init.ROWS if full else 446 if cold else 958)
        and set(outputs) == set(p["output_names"])
        and checkpoint
        and (final == checkpoint) == full
        and 0 < peak <= run.cuda.core.LARGER_VRAM_MAX,
        "FOLD22_COMPLETE",
    )
    out = dict(
        role=role,
        trajectory=tr,
        steps=steps,
        cursor=cursor,
        rows=n,
        optimizer_updates=len(steps),
        updates_per_arm=len(steps),
        checkpoint_sha256=checkpoint,
        final_sha256=final,
        replay_exact=cold,
        outputs=outputs,
        step_seconds=times,
        full_epoch=full,
        cuda_peak_reserved_bytes=peak,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    if cold:
        post.require_replay(out, prior)
    return out
