"""One chronological rehearsal per prefix and a separate exact cold replay."""

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as initial
from gx1.audit import native_m5_post_hit_fresh_training_v1 as training
from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold

h, need, read, ref = initial.h, initial.need, initial.read, initial.ref
boot, run, ten = fold.boot, fold.run, fold.ten


def cold_inputs(prior, trajectory):
    need(
        prior["role"] == "freshw"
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
        h.typed(inputs[name], h.EVIDENCE / boot.FRESH[0] / name)
    return inputs


def controls(policy, goal, base):
    """Bind the original four chronological visits, without opening old weights."""
    visits, results, refs = {}, {}, []
    for key, (job, _) in initial.CONTROLS.items():
        cut = job.CUT
        role = f"f{cut % 100}w"
        item = goal["evidence"]["post_hit_" + role]
        lane = initial.prefix.s.check.closed(policy, run.ROLES[role], item["terminal"])
        plan, out = read(item["plan"]), read(item["result"])
        old = out["trajectory"]
        visits[key] = fold.visits(base["schedules"][key], False, cut=cut)
        need(
            item["result"] == lane["result"] == goal["direction_program"]["decade"][role + "_evidence"]
            and item["plan"] == lane["plan"] == out["plan"]
            and plan["role"] == out["role"] == role
            and plan["trajectory"] == old
            and plan["schedule"] == base["schedules"][key]
            and all(base["inputs"][k] == v for k, v in plan["inputs"].items())
            and old["initial_result"] == base["controls"][key]
            and old["initial_sha256"] == base["initial_sha256"][key]
            and old["post_hit_recipe"] == fold.recipe(False, cut=cut)
            and old["visits"] == visits[key] == [s["visit"] for s in out["steps"]]
            and out["source_unchanged"]
            and out["cursor"] == out["optimizer_updates"] == 4
            and not out["full_epoch"] and not out["replay_exact"],
            "FRESH_CONTROL:" + key,
        )
        results[key] = item["result"]
        refs.extend((item["terminal"], item["plan"], item["result"]))
    return visits, results, refs


def make(role):
    need(role in run.FRESH, "FRESH_MECHANICS_ROLE")
    cold = role == "freshc"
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
        and q["recipe"] == training.recipe()
        and {__file__, training.__file__} <= {s["path"] for s in q["sources"]}
        and all(ref(h.typed(s)) == s for s in q["sources"]),
        "FRESH_MECHANICS_SOURCE",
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
    item = goal["evidence"]["post_hit_fresh_initial"]
    bound = boot.passage_boot(boot.FRESH[0]).previous_terminal if cold else ctx.previous_terminal
    lane = initial.prefix.s.check.closed(policy, initial.NAME, bound)
    base = read(item["plan"], initial.PLAN)
    start = read(item["result"], initial.ROOT / "RESULT.json")
    need(
        item["terminal"] == bound
        and item["plan"] == lane["plan"] == start["plan"]
        and item["result"] == lane["result"] == program["decade"]["fresh_initial_evidence"]
        and start["source_unchanged"] and initial.check_result(start, base)
        and base["protocol"] == initial.protocol()
        and base["parent_result"] == program["decade"]["fresh_prefix_evidence"]
        and base["cublas_workspace_config"] == ":4096:8"
        and set(base["inputs"]) == {"archive", "fresh", *initial.CONTROLS, *map(str, initial.prev.YEARS)}
        and live["source_commit"] == head
        and all(live[k] == proof["after"][k] for k in ("wsl_boot_id", "physical_windows_boot_id"))
        and all(live[k] == base["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"],
        "FRESH_MECHANICS_BASE",
    )
    visits, matched, refs = controls(policy, goal, base)
    trajectory = dict(
        initial_plan=item["plan"], initial_result=item["result"],
        initial_sha256=base["initial_sha256"],
        fresh_sha256={k: arm["fresh_sha256"] for k, arm in start["arms"].items()},
        visits=visits, controls=matched, post_hit_recipe=q["recipe"],
    )
    inputs = dict(base["inputs"])
    if cold:
        inputs.update(cold_inputs(read(parent["result"]), trajectory))
    refs.extend([
        bound, item["plan"], item["result"], ctx.previous_terminal, parent["plan"],
        parent["result"], parent["final_archive"], base["parent_result"],
        base["starts"], base["restore"], base["snapshot"], base["label_result"],
        *base["controls"].values(),
    ])
    return dict(
        {k: base[k] for k in (
            "axes", "factory", "snapshot", "starts", "schedules", "chronology",
            "initial_sha256", "label_result", "years", "cublas_workspace_config",
            "pages", "controls",
        )},
        schema="gx1_fresh_first_mechanics_v1",
        name=name, role=role, source_commit=head, qualification=qref,
        previous_terminal=ctx.previous_terminal, previous_result=parent["result"],
        parent_final=parent["final_archive"], reboot=reboot, runtime=runtime,
        metadata=dict(runtime=live), trajectory=trajectory, inputs=inputs,
        output_root=str(h.EVIDENCE / name),
        output_names=[] if cold else list(training.FILES.values()),
        updates_per_arm=2 if cold else 4, full_epoch=False, maximum_invocations=1,
        evidence=list({r["path"]: r for r in refs}.values()),
        execution=dict(guard_limits=run.limits(role), memory="20G", swap="512M", job_class="trainer"),
        TEST_authorized=False, scaling_authorized=False, dev_scored=False, selection=False,
    )
