"""One native sequence model on the verified 2015-24 TRAIN issues."""

from pathlib import Path
import time
import numpy as np
import torch

from gx1.audit import native_m5_first_passage_training_run_v1 as run
from gx1.audit import native_m5_post_hit_ten_initial_v1 as init

post, boot, h, need = run.post, run.boot, run.h, run.need
a, w, ref, read = init.a, init.w, run.ref, run.read
YEARS, TOTAL = init.decade.YEARS, init.STEPS
BUDGET = dict(twarm=4, tcold=2, tepoch=TOTAL, tresume=278, h23s=1662)


def recipe(full):
    return dict(
        post.recipe(),
        role="tepoch" if full else "ten_mechanics",
        arms=["sequence"],
        versions=["post_hit"],
        order="2015-24 once, chronological with true tails" if full else
              "Last three batches of 2015 and first of 2016, local AdamW cursor",
        full_epoch=full,
        checkpoint_after=list(YEARS) if full else post.RESUME,
        checkpoint_unit="year" if full else "update",
    )


def evaluation():
    return dict(
        hypothesis="One pass from 2015 improves +5 to +60 sequence direction over one pass from 2021. This changes history, count of updates, rates and normalization together.",
        control="Same initialization of parameters, features, loss, learning rate, AdamW, order and true tails. Match the recent trajectory before reusing it. Report step 1109 and PCONTRAST separately.",
        chronology="Train 2015 or 2021 to strictly before each of 2022, 2023 and 2024. Purge immature labels and refit all preprocessing per cutoff. Compare on the subsequent year only. Full 2024 fit cannot validate those years.",
        primary="All identical known unequal +5 to +60 pairs. Lower conditional Brier and log loss than recent and own TRAIN prior, AUC and balanced accuracy above 0.5, both recalls positive. Fixed 0.5 cutoff. Report equality, gaps and coverage.",
        support="For each direction require at least 100 outcomes, 100 calls and observations in at least 8 UTC weeks per group. Otherwise unresolved. Report weakest supported period and group. No future filter at issue.",
        uncertainty="Paired differences on whole UTC weeks, contiguous four-week moving blocks within each year, 10000 draws, seed 20261221. One-sided 95% upper bounds below zero on both pooled primary loss deltas vs recent. Require point improvement on 2024 and at least one earlier fold. No subgroup selection.",
        preserve="On pooled folds and 2024 require no increase vs recent in first-hit +60 competing NLL, ordered opposite +60 Brier for each side, absolute pooled and mean absolute monthly UP call bias. Require no supported regime loss worsening with one-sided 95% lower bound above zero after Holm correction across groups and losses.",
        regimes="Frozen issue-time trend up, down, range, transition, volatility, Asia, Europe, US and M5/M15/H1/H4/D1 interactions. Report both recalls, separation, AUC, Brier, log loss, reversal and first hit on common rows. Use fixed TRAIN cutoffs for top 1/5/10/20 percent. Account for overlapping blocks and all attempts.",
        later="Only final weights. Separately require primary point improvement and preservation on reused DEV 2025, H1 2026 and Q2 2026. Report latest month, other months, timestamp and age. No tuning on DEV. No independent claim.",
        stop="Any failed gate, unsupported required comparison, weight or input drift, nonfinite state, missing contact, replay or guard failure stops escalation. No seed retries or intermediate selection. Separate decisions at 1, 3, 5, 10 and up to 30. TEST sealed.",
    )


def visits(schedule, full):
    need([x["year"] for x in schedule] == list(YEARS), "TEN_YEARS")
    rows, seq, stop = 0, [], None
    for item in schedule:
        y, n, count = item["year"], item["rows"], item["batches"]
        need(count == (n + a.B - 1) // a.B and n > 0
             and item["tail"] == n % a.B
             and item["stop"] - item["first"] == n
             and (stop is None or item["first"] == stop), "TEN_PARTITION")
        stop = item["stop"]
        for index in range(count):
            size = min(a.B, n - index * a.B)
            seq.append([len(seq) + 1, 1, y, index, size])
            rows += size
    need(len(seq) == TOTAL and rows == init.decade.ROWS, "TEN_COVERAGE")
    sample = seq[275:279]
    need([v[2:] for v in sample] == [
        [2015, 275, 256], [2015, 276, 256], [2015, 277, 195], [2016, 0, 256]
    ], "TEN_BOUNDARY")
    return seq if full else sample


def previous(ctx, policy):
    key = Path(ctx.previous_terminal["path"]).parent.name.lower()
    lane = policy[key]
    t = read(ctx.previous_terminal)
    need(lane == policy["current_work"]["direction_low_adverse_work"][key]
         and lane["terminal"] == ctx.previous_terminal and lane["plan"] == t["plan"]
         and lane["result"] == t["result"] and lane["state"] == "COMPLETE_CONSUMED"
         and lane["remaining_invocations"] == 0
         and not any(lane[k] for k in ("relaunch_allowed", "execution_authorized",
                                       "training_authorized", "TEST_authorized")), "TEN_PREVIOUS")
    init.diag.context.archive_verified(lane["final_archive"], t["plan"], "FINAL",
                                       name=read(t["plan"])["name"])
    return lane


PREFIX = 2494
RESUME_YEAR = 2024
LAST_STATE = "98af1aaaf82531f6a9e2b15696a4c42c89bcd4ac55710066d432dab993ade904"


def suffix(tr, item):
    seq = tr["visits"]
    tail = seq[PREFIX:]
    need(item["cursor"] == PREFIX and item["state_sha256"] == LAST_STATE
         and len(seq) == TOTAL and seq[PREFIX - 1][2] == RESUME_YEAR - 1
         and len(tail) == 278 and sum(v[-1] for v in tail) == 70943
         and all(row == [PREFIX + i + 1, 1, RESUME_YEAR, i, 256 if i < 277 else 31]
                 for i, row in enumerate(tail)), "TEN_RESUME_BOUNDARY")
    return tail


def resume_plan(policy, ctx, qref, reboot, runtime, live, head):
    parent = boot.TEN_STAGES[2]
    lane = policy[parent.lower()]
    node = policy["current_work"]["direction_low_adverse_work"]
    stop = read(boot.TEN_STOP)
    old = read(stop["plan"])
    tr = old["trajectory"]
    base = read(tr["initial_plan"], init.PLAN)
    prefix = stop["checkpoints"]["2023"]
    suffix(tr, prefix)
    name = init.epoch.checkpoint(2023)
    h.typed(prefix["arrays"], h.EVIDENCE / parent / name)
    init.diag.context.archive_verified(boot.TEN_STOP_FINAL, stop["plan"], "GUARD_STOP_FINAL", name=parent)
    origin = read(boot.ten_year_boot(boot.TEN_STAGES[0]).previous_terminal)
    need(lane == node[parent.lower()] and lane["terminal"] == ctx.previous_terminal == boot.TEN_STOP
         and lane["guard_stop_archive"] == boot.TEN_STOP_FINAL and lane["state"] == "FAILED_CONSUMED"
         and lane["remaining_invocations"] == 0 and lane["result"] is None
         and lane["plan"] == stop["plan"] and lane["claim"] == stop["claim"]
         and not any(lane[k] for k in ("execution_authorized", "training_authorized",
                                        "TEST_authorized", "relaunch_allowed"))
         and tr["initial_plan"] == origin["plan"] and tr["initial_result"] == origin["result"]
         and tr["post_hit_recipe"] == recipe(True)
         and tr["evaluation"] == evaluation() == node["paired_path_goal"]["direction_program"]["decade"]["one_epoch_gate"]
         and tr["visits"] == visits(base["schedule"], True)
         and old["inputs"] == base["inputs"] and live["source_commit"] == head
         and all(live[k] == old["metadata"]["runtime"][k]
                 for k in ("library_versions", "gpu", "physical_windows_boot_id", "wsl_boot_id")),
         "TEN_BOUND_RESUME")
    files = {k: old["inputs"][k] for k in ("archive", init.KEY, "2024")}
    files[name] = prefix["arrays"]
    return dict(old, role="tresume", name=ctx.name, source_commit=head, qualification=qref,
                previous_terminal=boot.TEN_STOP, previous_result=None, parent_final=boot.TEN_STOP_FINAL,
                reboot=reboot, runtime=runtime, metadata=dict(runtime=live), inputs=files,
                output_root=str(h.EVIDENCE / ctx.name), output_names=[post.CK],
                resume=prefix, updates_per_arm=BUDGET["tresume"],
                execution=dict(old["execution"], guard_limits=run.limits("tresume")),
                evidence=[boot.TEN_STOP, boot.TEN_STOP_FINAL, stop["plan"], stop["claim"],
                          stop["guard_log"], stop["trainer_stdio_log"], stop["launcher_log"],
                          tr["initial_plan"], tr["initial_result"], old["starts"],
                          old["snapshot"], old["label_result"]])


H23_CURSOR = 555
H23_STATE = "1e13a10ce6663cd5e2c1110d35296cb41d13f60f4e80df9e01da8fa307ccbcab"


def h23_suffix(tr, schedule, item):
    from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
    visits = fold.visits(schedule, True, history=True, cut=2023)
    tail = visits[H23_CURSOR:]
    need(item["cursor"] == H23_CURSOR and item["state_sha256"] == H23_STATE
         and tr["visits"] == visits and tr["post_hit_recipe"] == fold.recipe(True, history=True, cut=2023)
         and tr["evaluation"] == fold.evaluation(history=True, cut=2023)
         and visits[H23_CURSOR-1] == [555, 1, 2016, 276, 217]
         and tail[0] == [556, 1, 2017, 0, 256] and tail[-1] == [2217, 1, 2022, 276, 225]
         and len(tail) == BUDGET["h23s"] and sum(v[-1] for v in tail) == 424859,
         "H23_RESUME_BOUNDARY")
    return tail


def h23_resume_plan(policy, ctx, qref, reboot, runtime, live, head):
    from gx1.audit import native_m5_post_hit_fold_initial_v1 as source
    parent = boot.HISTORY23[-1]
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[parent.lower()]
    stop = read(boot.H23_STOP)
    old = read(stop["plan"])
    tr = old["trajectory"]
    base = read(tr["initial_plan"])
    key = source.KEYS[1]
    prefix = stop["checkpoints"]["2016"]
    h23_suffix(tr, old["schedule"], prefix)
    name = init.epoch.checkpoint(2016)
    h.typed(prefix["arrays"], h.EVIDENCE / parent / name)
    init.diag.context.archive_verified(boot.H23_STOP_FINAL, stop["plan"], "GUARD_STOP_FINAL", name=parent)
    origin = read(boot.passage_boot(boot.FOLD23[0]).previous_terminal)
    contrast = boot.passage_boot(boot.HISTORY23[0]).previous_terminal
    need(lane == node[parent.lower()] and lane["terminal"] == ctx.previous_terminal == boot.H23_STOP
         and lane["guard_stop_archive"] == boot.H23_STOP_FINAL and lane["state"] == "FAILED_CONSUMED"
         and lane["remaining_invocations"] == 0 and lane["result"] is None
         and lane["plan"] == stop["plan"] and lane["claim"] == stop["claim"]
         and not any(lane[k] for k in ("execution_authorized", "training_authorized", "research_fit_authorized",
                                        "TEST_authorized", "relaunch_allowed"))
         and old["full_epoch"] and old["updates_per_arm"] == 2217
         and set(stop["checkpoints"]) == {"2015", "2016"}
         and tr["initial_plan"] == origin["plan"] and tr["initial_result"] == origin["result"]
         and tr["initial_sha256"] == base["initial_sha256"][key] == old["initial_sha256"]
         and tr["evaluation"]["gate"] == goal["direction_program"]["decade"]["one_epoch_gate"]
         and contrast == goal["evidence"]["post_hit_f23pc"]["terminal"]
         and read(contrast)["result"] == goal["direction_program"]["decade"]["f23pc_evidence"]
         and old["schedule"] == base["schedules"][key]
         and old["inputs"] == {k: base["inputs"][k] for k in ("archive", key, *map(str, range(2015, 2023)))}
         and live["source_commit"] == head and all(live[k] == old["metadata"]["runtime"][k]
                 for k in ("library_versions", "gpu", "physical_windows_boot_id", "wsl_boot_id")),
         "H23_BOUND_RESUME")
    files = {k: old["inputs"][k] for k in ("archive", key, *map(str, range(2017, 2023)))}
    files[name] = prefix["arrays"]
    refs = [*old["evidence"], boot.H23_STOP, boot.H23_STOP_FINAL, stop["plan"], stop["claim"],
            stop["guard_log"], stop["trainer_stdio_log"], stop["launcher_log"], stop["SOURCE"]]
    return dict(old, role="h23s", name=ctx.name, source_commit=head, qualification=qref,
                previous_terminal=boot.H23_STOP, previous_result=None, parent_final=boot.H23_STOP_FINAL,
                reboot=reboot, runtime=runtime, metadata=dict(runtime=live), inputs=files,
                output_root=str(h.EVIDENCE / ctx.name), output_names=[init.epoch.checkpoint(y) for y in range(2017, 2023)],
                resume=prefix, updates_per_arm=BUDGET["h23s"],
                execution=dict(old["execution"], guard_limits=run.limits("h23s")),
                evidence=list({x["path"]: x for x in refs}.values()))


def restore_prefix(p, guard, models, opts):
    item = p["resume"]
    if p["role"] == "h23s":
        h23_suffix(p["trajectory"], p["schedule"], item)
        parent, stop, year, cursor, state = boot.HISTORY23[-1], boot.H23_STOP, 2016, H23_CURSOR, H23_STATE
    else:
        suffix(p["trajectory"], item)
        parent, stop, year, cursor, state = boot.TEN_STAGES[2], boot.TEN_STOP, 2023, PREFIX, LAST_STATE
    binding = p["inputs"][init.epoch.checkpoint(year)]
    need(binding == item["arrays"], "TEN_RESUME_FILE")
    guard["active_inputs"] = [binding["path"]]
    path = h.typed(binding, h.EVIDENCE / parent / init.epoch.checkpoint(year))
    need(ref(path) == binding, "TEN_RESUME_BYTES")
    with np.load(path, allow_pickle=False) as stored:
        need(len(set(stored.files)) == len(stored.files), "TEN_RESUME_KEYS")
        arrays = {k: stored[k] for k in stored.files}
    need(ref(path) == binding, "TEN_RESUME_BOOKEND")
    guard["active_inputs"] = []
    w.restore(models, opts, arrays, cursor, p["trajectory"], state)
    return {k: v["state_sha256"] for k, v in read(stop)["checkpoints"].items()}


def make(role):
    name = run.ROLES[role]
    full = role in ("tepoch", "tresume", "h23s")
    if role == "h23s":
        from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
        spec = fold.recipe(True, history=True, cut=2023)
        gate = fold.evaluation(history=True, cut=2023)
    else:
        spec, gate = recipe(full), evaluation()
    ctx = boot.passage_boot(name)
    qref = ref(ctx.qual_path)
    q = read(qref)
    head = q["source_commit"]
    h.head_clear(head)
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["real_models_or_data_loaded"] is False and q["cases_passed"] > 0
         and q["name"] == name and q["recipe"] == spec
         and q["evaluation"] == gate and q["sources"]
         and all(ref(h.typed(x)) == x for x in q["sources"]), "TEN_SOURCES")
    reboot = ref(ctx.post_path)
    proof = boot.require_current_boot(reboot, source_commit=head, source_qualification=qref, context=ctx)
    runtime = ref(run.side(name, "RUNTIME"))
    live = read(runtime)
    run.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    if role in ("tresume", "h23s"):
        need(all(live[k] == proof["after"][k] for k in ("wsl_boot_id", "physical_windows_boot_id")), "TEN_BOOT")
        build = h23_resume_plan if role == "h23s" else resume_plan
        return build(policy, ctx, qref, reboot, runtime, live, head)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = previous(ctx, policy)
    last = read(lane["result"])
    item = goal["evidence"]["post_hit_ten_initial"]
    bound = boot.ten_year_boot(boot.TEN_STAGES[0]).previous_terminal
    origin = read(bound)
    base = read(item["plan"], init.PLAN)
    initial = read(item["result"], init.ROOT / "RESULT.json")
    need(item["terminal"] == bound and item["result"] == origin["result"]
         and item["plan"] == origin["plan"] == initial["plan"]
         and init.check_result(initial, base)
         and live["source_commit"] == head
         and all(live[k] == proof["after"][k] for k in ("wsl_boot_id", "physical_windows_boot_id"))
         and all(live[k] == base["metadata"]["runtime"][k] for k in ("library_versions", "gpu"))
         and base["cublas_workspace_config"] == ":4096:8", "TEN_BASELINE")
    tr = dict(initial_plan=item["plan"], initial_result=item["result"],
              post_hit_recipe=recipe(full), visits=visits(base["schedule"], full),
              initial_sha256=base["initial_sha256"], evaluation=evaluation())
    files = {k: base["inputs"][k] for k in ("archive", init.KEY, *map(str, YEARS if full else YEARS[:2]))}
    if role == "tcold":
        need(tr == last["trajectory"] and last["cursor"] == 4, "TEN_WARM_LOCK")
        files[post.CK] = last["outputs"][post.CK]["arrays"]
    if full:
        warm = read(read(lane["plan"])["previous_result"])
        post.require_replay(last, warm)
        need(last["replay_exact"] and last["rows"] == 451 and warm["rows"] == 963
             and last["trajectory"] == dict(tr, post_hit_recipe=recipe(False),
                                             visits=visits(base["schedule"], False))
             and post.CK not in files and files == base["inputs"], "TEN_FRESH_FIT")
    refs = [bound, item["plan"], item["result"], ctx.previous_terminal, lane["plan"],
            lane["result"], lane["final_archive"], base["starts"], base["snapshot"], base["label_result"]]
    outputs = ([init.epoch.checkpoint(y) for y in YEARS] if full else
               [post.CK] if role == "twarm" else [])
    return dict(
        {k: base[k] for k in ("axes", "factory", "snapshot", "starts", "schedule", "chronology",
                              "initial_sha256", "label_result", "years", "cublas_workspace_config")},
        schema="gx1_ten_year_sequence_train_v1", name=name, role=role, source_commit=head,
        qualification=qref, previous_terminal=ctx.previous_terminal, previous_result=lane["result"],
        parent_final=lane["final_archive"], reboot=reboot, runtime=runtime, metadata=dict(runtime=live),
        trajectory=tr, inputs=files, output_root=str(h.EVIDENCE / name), output_names=outputs,
        updates_per_arm=BUDGET[role], full_epoch=full, maximum_invocations=1,
        evidence=list({x["path"]: x for x in refs}.values()),
        execution=dict(guard_limits=run.limits(role), memory="20G", swap="512M", job_class="trainer"),
        TEST_authorized=False, scaling_authorized=False, dev_scored=False, selection=False,
    )


def measure(p, guard):
    role, tr = p["role"], p["trajectory"]
    h23 = role == "h23s"
    resume = role == "tresume" or h23
    history = role in run.HISTORY22
    spread = role in run.SPREAD
    paired = spread or role in run.FOLD23 + run.HISTORY23 + run.FOLD24 + run.HISTORY24 or h23
    cold, full = role in ("tcold", "h22c", "f23c", "h23c", "f24c", "h24c"), role in ("tepoch", "h22r", "f23r", "h23r", "f24r", "h24r") or resume
    if spread:
        cold, full = role.endswith("c"), role.endswith("r")
    need(p["full_epoch"] is full and (post.CK in p["inputs"]) is cold, "TEN_MODE")
    if paired:
        from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
        earlier = role in run.HISTORY23 + run.HISTORY24 or h23
        cut = 2000+int(role[1:3]) if spread else 2024 if role in run.FOLD24 + run.HISTORY24 else 2023
        arm = f"{cut}_history" if earlier else f"{cut}_recent"
        need(tr["visits"] == fold.visits(p["schedule"], full, history=earlier, cut=cut)
             and tr["post_hit_recipe"] == fold.recipe(full, history=earlier, cut=cut, spread=spread), "FOLD_ORDER")
        years = tuple(range(2015 if earlier else 2021, cut))
        total = fold.BUDGET[("h" if earlier else "f") + str(cut)[2:] + "r"]
        budget = BUDGET[role] if h23 else fold.BUDGET[role]
        expected_rows = (566839 if full else 292 if cold else 804) if earlier else (141736 if full else 455 if cold else 967)
        if cut == 2022:
            expected_rows = 70590 if full else 446 if cold else 958
        elif cut == 2024:
            expected_rows = (637523 if earlier else 212420) if full else 284 if cold else 796
        elif h23:
            expected_rows = 424859
        provider, model = fold.init.build(p, guard, key=arm)
    elif history:
        from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
        need(tr["visits"] == fold.visits(p["schedule"], full, history=True)
             and tr["post_hit_recipe"] == fold.recipe(full, history=True), "H22_ORDER")
        years, total, budget = fold.earlier.YEARS, fold.earlier.STEPS, fold.BUDGET[role]
        expected_rows = fold.earlier.ROWS if full else 292 if cold else 804
        provider, model = fold.init.build(p, guard, key=fold.earlier.KEY)
    else:
        need(tr["visits"] == visits(p["schedule"], full)
             and tr["post_hit_recipe"] == recipe(full), "TEN_ORDER")
        years, total, budget = YEARS, TOTAL, BUDGET[role]
        expected_rows = 70943 if resume else init.decade.ROWS if full else 451 if cold else 963
        provider, model = init.build(p, guard)
    models, opts = {"sequence": model}, {"sequence": w.optimizer(model)}
    need(not opts["sequence"].state and w.digest(a.state_arrays(model)) == tr["initial_sha256"],
         "TEN_INITIAL_WEIGHTS")
    outputs, states, steps, times = {}, {}, [], []
    checkpoint = None
    if cold:
        prior = read(p["previous_result"])
        item = prior["outputs"][post.CK]
        need(item["arrays"] == p["inputs"][post.CK], "TEN_COLD_FILE")
        arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
        checkpoint = prior["checkpoint_sha256"]
        w.restore(models, opts, arrays, post.RESUME, tr, checkpoint)
        del arrays
    records = read(p["label_result"])["years"]
    initial = read(tr["initial_result"])
    baseline = (initial["arms"][arm] if paired else initial)["years"]
    if resume:
        states = restore_prefix(p, guard, models, opts)
    cursor = p["resume"]["cursor"] if resume else post.RESUME if cold else 0
    offset = tr["visits"][0][0] - 1
    visits_left = tr["visits"][cursor:] if resume else tr["visits"]
    visit_years = tuple(dict.fromkeys(v[2] for v in visits_left))
    for year in visit_years:
        key = str(year)
        if history:
            item = p["schedule"][years.index(year)]
            rows, target, clock = fold.earlier.partition(p, guard, item, provider)
        else:
            rows, target, clock = init.partition(p, guard, year, records[key], provider)
            if paired:
                rows, target, clock = fold.init.prefix.partition((rows, target, clock), p["schedule"][years.index(year)], provider, cut)
        if spread:
            from gx1.audit import native_m5_post_hit_spread_initial_v1 as replay
            order, (rows, target, clock) = replay.reorder(rows, target, clock, year)
            need(replay.digest(order) == baseline[key]["order_sha256"]
                 and replay.digest(rows) == baseline[key]["rows_sha256"]
                 and replay.digest(provider.issue_ns[rows]) == baseline[key]["issue_sha256"],
                 "SPREAD_TRAIN_ORDER")
        data = (provider, dict(source_rows=rows), target, clock)
        for visit in tr["visits"]:
            number, _, y, index, size = visit
            if y != year or (cold and number <= offset + post.RESUME):
                continue
            start = time.monotonic()
            cursor += 1
            support = init.epoch.support(target, clock, index, size)
            need(support == baseline[key]["support"][index]
                 and cursor == number - offset, "TEN_SCHEDULE")
            step = post.update(models, opts, data, cursor, index, size)
            need(step["support"] == support[0] and set(step["arms"]) == {"sequence"}, "TEN_SUPPORT")
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
            steps.append(dict(step, visit=visit, support_by_loss=support))
            if (role in ("twarm", "h22w", "f23w", "h23w", "f24w", "h24w") or (spread and role.endswith("w"))) and cursor == post.RESUME:
                saved = w.snapshot(models, opts, cursor, tr)
                checkpoint = w.digest(saved)
                outputs[post.CK] = a.save(p, post.CK, saved)
                back = a.load_named(outputs[post.CK]["arrays"], guard, tuple(saved))
                need(w.digest(back) == checkpoint, "TEN_SAVE")
                del saved, back
            if cursor <= 4 or cursor % 25 == 0:
                print("TEN_TRAIN", cursor, year, size, round(times[-1], 3), round(sum(times), 1), flush=True)
        del data, rows, target, clock
        if full:
            name, output, state = init.epoch.save(p, guard, models, opts, cursor, year)
            outputs[name], states[key] = output, state
            print("TEN_CHECKPOINT", cursor, year, state, flush=True)
    final = w.digest(w.snapshot(models, opts, cursor, tr))
    rows = sum(step["visit"][4] for step in steps)
    peak = torch.cuda.max_memory_reserved()
    if full:
        checkpoint = final
    if h23:
        need([x["visit"] for x in steps] == h23_suffix(tr, p["schedule"], p["resume"])
             and states["2016"] == H23_STATE, "H23_RESUME_SUFFIX")
    elif resume:
        need([x["visit"] for x in steps] == suffix(tr, p["resume"])
             and states["2023"] == LAST_STATE, "TEN_RESUME_SUFFIX")
    need(cursor == (total if full else 4)
         and len(steps) == p["updates_per_arm"] == budget
         and rows == expected_rows
         and set(outputs) == set(p["output_names"])
         and (len(set(states.values())) == len(years) and final == states[str(years[-1])]
              if full else checkpoint and checkpoint != final)
         and 0 < peak <= run.cuda.core.LARGER_VRAM_MAX, "TEN_COMPLETE")
    result = dict(role=role, trajectory=tr, steps=steps, cursor=cursor,
                  updates_per_arm=len(steps), optimizer_updates=len(steps),
                  checkpoint_sha256=checkpoint, annual_sha256=states, final_sha256=final,
                  replay_exact=cold, outputs=outputs, step_seconds=times, rows=rows,
                  full_epoch=full, cuda_peak_reserved_bytes=peak, dev_scored=False,
                  test_data_used=False, economic_edge_proven=False, selection=False,
                  scaling_authorized=False)
    if resume:
        retained = read(p["previous_terminal"])
        prefix_rows = retained["retained_rows"]
        prefix_cursor = retained["retained_cursor"]
        need(prefix_cursor + len(steps) == total and prefix_rows + rows == sum(v[-1] for v in tr["visits"]),
             "RESUME_TOTAL")
        result.update(resumed_from=p["previous_terminal"], retained_cursor=prefix_cursor,
                      retained_rows=prefix_rows, trajectory_rows=prefix_rows + rows,
                      trajectory_updates=prefix_cursor + len(steps))
    if cold:
        post.require_replay(result, prior)
    return result
