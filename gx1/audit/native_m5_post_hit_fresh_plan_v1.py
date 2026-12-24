"""Bind chronological rehearsals, exact cold replay and matched single epochs."""

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as initial
from gx1.audit import native_m5_post_hit_fresh_training_v1 as training
from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold

h, need, read, ref = initial.h, initial.need, initial.read, initial.ref
boot, run, ten = fold.boot, fold.run, fold.ten


def cold_inputs(prior, trajectory, role="freshc"):
    _, (warm, cold), _ = training.group(role)
    need(
        role == cold and prior["role"] == warm
        and prior["trajectory"] == trajectory
        and prior["cursor"] == prior["updates_per_arm"] == 4
        and prior["optimizer_updates"] == 24
        and prior["source_unchanged"] is True
        and prior["full_epoch"] is prior["replay_exact"] is False
        and set(prior["outputs"]) == set(training.FILES.values()),
        "FRESH_WARM_RECEIPT",
    )
    inputs = {}
    for name in training.FILES.values():
        inputs[name] = prior["outputs"][name]["arrays"]
        h.typed(inputs[name], h.EVIDENCE / run.ROLES[warm] / name)
    return inputs


def fit_files(role, base):
    keys = training.FIT_EPOCHS[role]
    schedules = base["schedules"]
    years = list(range(2021, int(keys[-1][:4])))
    need(
        all([r["year"] for r in schedules[k]] == list(range(2021, int(k[:4]))) for k in keys)
        and sum(r["batches"] for k in keys for r in schedules[k]) == training.BUDGET[role],
        "FRESH_FIT_FILES",
    )
    inputs = {k: base["inputs"][k] for k in ("archive", "fresh", *keys, *map(str, years))}
    outputs = [training.checkpoint(k, r["year"]) for k in keys for r in schedules[k]]
    return years, inputs, outputs


def receipt(policy, goal, role, refs):
    item = goal["evidence"]["post_hit_" + role]
    lane = initial.prefix.s.check.closed(policy, run.ROLES[role], item["terminal"])
    plan, out = read(item["plan"]), read(item["result"])
    need(
        item["result"] == lane["result"] == goal["direction_program"]["decade"][role + "_evidence"]
        and item["plan"] == lane["plan"] == out["plan"]
        and plan["role"] == out["role"] == role
        and plan["trajectory"] == out["trajectory"]
        and all(item[k] == out[k] for k in ("final_sha256", "checkpoint_sha256", "optimizer_updates"))
        and out["source_unchanged"] and not out["dev_scored"] and not out["test_data_used"],
        "FRESH_RECEIPT:" + role,
    )
    refs.extend((item["terminal"], item["plan"], item["result"]))
    return plan, out, item["result"]


def controls(policy, goal, base, role):
    """Match all visits against the original chronology without opening old weights."""
    visits, results, refs = {}, {}, []
    full = role in training.FIT_EPOCHS
    for key in training.FIT_EPOCHS.get(role, initial.CONTROLS):
        cut = initial.CONTROLS[key][0].CUT
        control = f"f{cut % 100}" + ("r" if full else "w")
        plan, out, results[key] = receipt(policy, goal, control, refs)
        old = out["trajectory"]
        visits[key] = fold.visits(base["schedules"][key], full, cut=cut)
        need(
            plan["schedule"] == base["schedules"][key]
            and all(base["inputs"][k] == v for k, v in plan["inputs"].items())
            and old["initial_result"] == base["controls"][key]
            and old["initial_sha256"] == base["initial_sha256"][key]
            and old["post_hit_recipe"] == fold.recipe(full, cut=cut)
            and old["visits"] == visits[key] == [s["visit"] for s in out["steps"]]
            and out["cursor"] == out["optimizer_updates"] == len(visits[key])
            and out["full_epoch"] is full and not out["replay_exact"],
            "FRESH_CONTROL:" + key,
        )
    return visits, results, refs


def require_mechanics(
    policy, goal, base, start, refs, fit_recipe, *,
    h1=False, touch=False, t75=False, equal=False, first=False,
):
    """Use the verified replay as evidence only. No rehearsal states enter fit."""
    flags = (h1, touch, t75, equal, first)
    need(all(type(v) is bool for v in flags) and sum(flags) <= 1, "FRESH_ROLE")
    tags = ("h1", "h1_touch", "h1_t75", "h1_t75_equal", "h1_t75_first")
    tag = tags[flags.index(True)] if any(flags) else "fresh"
    roles, _ = training.GROUPS[tag]
    item = goal["evidence"]["post_hit_" + tag + "_initial"]
    wp, warm, wr = receipt(policy, goal, roles[0], refs)
    cp, cold, cr = receipt(policy, goal, roles[1], refs)
    tr = warm["trajectory"]
    recipe = training.recipe(touch=touch or t75 or equal)
    changes = {"role", "full_epoch", "order", "checks", "checkpoint_unit", "checkpoint_after"}
    need(
        wp["previous_result"] == tr["initial_result"] == item["result"]
        and tr["initial_plan"] == item["plan"]
        and cp["previous_result"] == wr
        and tr == cold["trajectory"] and tr["post_hit_recipe"] == recipe
        and wp.get("equal_start", False) is cp.get("equal_start", False) is equal
        and fit_recipe.keys() == recipe.keys()
        and all(fit_recipe[k] == recipe[k] for k in recipe.keys() - changes)
        and tr["initial_sha256"] == base["initial_sha256"]
        and tr["fresh_sha256"] == {k: v["fresh_sha256"] for k, v in start["arms"].items()}
        and wp["inputs"] == base["inputs"]
        and warm["optimizer_updates"] == 24 and cold["optimizer_updates"] == 12
        and not warm["replay_exact"] and cold["replay_exact"]
        and not warm["full_epoch"] and not cold["full_epoch"]
        and warm["checkpoint_sha256"] == cold["checkpoint_sha256"]
        and warm["final_sha256"] == cold["final_sha256"]
        and set(warm["folds"]) == set(cold["folds"]) == set(initial.CONTROLS),
        "FRESH_REHEARSAL",
    )
    for key in initial.CONTROLS:
        fold.post.require_replay(
            dict(cold["folds"][key], trajectory=tr),
            dict(warm["folds"][key], trajectory=tr),
        )
    return cr


def make(role):
    tag, (warm, cold_role), fits = training.group(role)
    equal = tag == "h1_t75_equal"
    touch = equal or tag in ("h1_touch", "h1_t75")
    first = tag == "h1_t75_first"
    scoped = touch or first
    full = role in fits
    need(full or role in (warm, cold_role), "FRESH_ROLE")
    cold = role == cold_role
    name = run.ROLES[role]
    ctx = boot.passage_boot(name)
    qref, reboot = ref(ctx.qual_path), ref(ctx.post_path)
    q = read(qref)
    head = q["source_commit"]
    h.head_clear(head)
    need(
        q["name"] == name
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and q["recipe"] == training.recipe(full, touch=touch)
        and {__file__, training.__file__} <= {s["path"] for s in q["sources"]}
        and all(ref(h.typed(s)) == s for s in q["sources"]),
        "FRESH_SOURCE",
    )
    proof = boot.require_current_boot(
        reboot, source_commit=head, source_qualification=qref, context=ctx
    )
    runtime = ref(run.side(name, "RUNTIME"))
    live = read(runtime)
    run.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = ten.previous(ctx, policy)
    if first:
        from gx1.audit import native_m5_post_hit_h1_t75_first_initial_v1 as owner
    elif equal:
        from gx1.audit import native_m5_post_hit_h1_t75_equal_initial_v1 as owner
    elif tag == "h1_t75":
        from gx1.audit import native_m5_post_hit_h1_t75_initial_v1 as owner
    elif tag == "h1_touch":
        from gx1.audit import native_m5_post_hit_h1_touch_initial_v1 as owner
    elif tag == "h1":
        from gx1.audit import native_m5_post_hit_h1_initial_v1 as owner
    else:
        owner = initial
    if scoped:
        gate = program["decade"][tag + "_mechanics_gate"]
        need(
            q["mechanics"] == gate and (not first or isinstance(gate, dict) and bool(gate)),
            "FIRST75_MECHANICS_GATE" if first else "TOUCH_MECHANICS_GATE",
        )
    item = goal["evidence"]["post_hit_" + tag + "_initial"]
    bound = boot.passage_boot(run.ROLES[warm]).previous_terminal if cold or full else ctx.previous_terminal
    lane = initial.prefix.s.check.closed(policy, owner.NAME, bound)
    base = read(item["plan"], owner.PLAN)
    start = read(item["result"], owner.ROOT / "RESULT.json")
    h.typed(base["inputs"]["fresh"], owner.prev.ROOT / owner.prev.FILE)
    need(
        item["terminal"] == bound
        and item["plan"] == lane["plan"] == start["plan"]
        and item["result"] == lane["result"] == program["decade"][tag + "_initial_evidence"]
        and start["source_unchanged"] and owner.check_result(start, base)
        and base["protocol"] == owner.protocol()
        and base.get("equal_start", False) is equal
        and (
            base["target_result"] == program["decade"]["h1_t75_evidence"]
            and base["parent_result"] == program["decade"]["h1_t75_replay_003_evidence"]
            if equal else
            base["parent_result"] == program["decade"][tag + ("_evidence" if scoped else "_prefix_evidence")]
        )
        and base.get("touch", False) is touch
        and base["cublas_workspace_config"] == ":4096:8"
        and set(base["inputs"]) == {"archive", "fresh", *initial.CONTROLS, *map(str, owner.prev.YEARS)}
        and live["source_commit"] == head
        and all(live[k] == proof["after"][k] for k in ("wsl_boot_id", "physical_windows_boot_id"))
        and all(live[k] == base["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"],
        "FRESH_BASE",
    )
    visits, matched, refs = controls(policy, goal, base, role)
    trajectory = dict(
        initial_plan=item["plan"], initial_result=item["result"],
        initial_sha256={k: base["initial_sha256"][k] for k in visits},
        fresh_sha256={k: start["arms"][k]["fresh_sha256"] for k in visits},
        visits=visits, controls=matched, post_hit_recipe=q["recipe"],
    )
    if full:
        cold_result = require_mechanics(
            policy, goal, base, start, refs, q["recipe"],
            h1=tag == "h1", touch=tag == "h1_touch", t75=tag == "h1_t75",
            equal=equal, first=first,
        )
        gate = program["decade"][tag + ("_fit_gate" if scoped else "_first_gate")]
        need(isinstance(gate, dict) and gate and gate == q["evaluation"], "FRESH_FIT_GATE")
        trajectory["evaluation"] = gate
        if role == fits[0]:
            need(parent["result"] == cold_result, "FRESH_FIT_PARENT")
        else:
            previous = read(parent["plan"])
            need(
                previous["role"] == fits[0]
                and previous["previous_result"] == cold_result
                and previous["trajectory"]["initial_result"] == trajectory["initial_result"]
                and previous["trajectory"]["evaluation"] == gate
                and previous["trajectory"]["post_hit_recipe"] == trajectory["post_hit_recipe"],
                "FRESH_FIT_PAIR",
            )
        years, inputs, outputs = fit_files(role, base)
        updates = training.BUDGET[role]
    else:
        years, inputs = base["years"], dict(base["inputs"])
        outputs = [] if cold else list(training.FILES.values())
        updates = 2 if cold else 4
        if cold:
            inputs.update(cold_inputs(read(parent["result"]), trajectory, role))
    if equal:
        refs.extend([base["target_plan"], base["target_result"]])
    refs.extend([
        bound, item["plan"], item["result"], ctx.previous_terminal, parent["plan"],
        parent["result"], parent["final_archive"], base["parent_result"],
        base["starts"], base["restore"], base["snapshot"], base["label_result"],
        *(base["controls"][k] for k in visits),
    ])
    return dict(
        {k: base[k] for k in (
            "axes", "factory", "snapshot", "starts", "chronology",
            "label_result", "cublas_workspace_config", "pages",
        )},
        **({"equal_start": True} if equal else {}),
        years=years, initial_sha256=trajectory["initial_sha256"],
        schedules={k: base["schedules"][k] for k in visits},
        controls={k: base["controls"][k] for k in visits},
        schema=("gx1_" + tag if scoped else "gx1_fresh_first") + ("_epoch_v1" if full else "_mechanics_v1"),
        name=name, role=role, source_commit=head, qualification=qref,
        previous_terminal=ctx.previous_terminal, previous_result=parent["result"],
        parent_final=parent["final_archive"], reboot=reboot, runtime=runtime,
        metadata=dict(runtime=live), trajectory=trajectory, inputs=inputs,
        output_root=str(h.EVIDENCE / name),
        output_names=outputs, updates_per_arm=updates,
        full_epoch=full, maximum_invocations=1,
        evidence=list({r["path"]: r for r in refs}.values()),
        execution=dict(guard_limits=run.limits(role), memory="20G", swap="512M", job_class="trainer"),
        TEST_authorized=False, scaling_authorized=False, dev_scored=False, selection=False,
    )
