"""Past-only PCONTRAST coefficients and fixed confidence cutoffs for each recent start."""

import numpy as np
from gx1.audit import native_m5_post_hit_f22_score_v1 as src

h, a, w, need, read, ref = src.h, src.a, src.w, src.need, src.read, src.ref
run, boot, ten, pre = src.fit.run, src.fit.boot, src.fit.ten, src.init.prefix
pc, strength, binary = src.s.pc, pre.strength, src.s.score.binary
ROLE = "f22pc"
INPUT = src.FILES[0]
CUT = 2022


def source(cut):
    if cut == CUT:
        return src, ROLE, src.init.ROWS, 67440
    if cut == 2024:
        from gx1.audit import native_m5_post_hit_f24_score_v1 as latest

        return latest, "f24pc", latest.ROWS, 202931
    need(cut == 2023, "FOLD_PC_CUTOFF")
    from gx1.audit import native_m5_post_hit_fold_score_v1 as multi

    return multi, "f23pc", multi.ROWS, 135406


def recipe(cut=CUT):
    origin, role, rows, _ = source(cut)
    step = src.init.STEPS if cut == CUT else origin.STEPS
    return dict(
        pc.recipe(),
        role=role,
        years=list(range(2021, cut)),
        dev=[],
        baseline=f"{cut}_recent step {step} on its own {rows} mature TRAIN rows. Also report training prior and unit slopes.",
        decision="Fit the existing two coefficients once. Freeze strength cutoffs on every scheduled issue. No selection, later year, DEV, TEST, trading, scaling or neural update.",
    )


def make(cut=CUT):
    origin, role, _, _ = source(cut)
    stage = role[:-2]
    name = run.ROLES[role]
    ctx = boot.passage_boot(name)
    qref = ref(ctx.qual_path)
    q = read(qref)
    head = q["source_commit"]
    h.head_clear(head)
    need(
        q["name"] == name
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and not q["real_models_or_data_loaded"]
        and q["cases_passed"] > 0
        and q["recipe"] == recipe(cut)
        and q["evaluation"] == ten.evaluation()
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"]),
        "F22PC_SOURCE",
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
    score = read(lane["result"], origin.ROOT / "RESULT.json")
    plan = read(lane["plan"], origin.PLAN)
    train = read(plan["parent_plan"])
    need(
        origin.check_result(score, plan)
        and plan["protocol"] == origin.protocol()
        and score["plan"] == lane["plan"]
        and plan["parent_terminal"] == origin.PARENT
        and lane["result"]
        == program["decade"][stage + "_score_evidence"]
        == goal["evidence"]["post_hit_" + stage + "_score"]["result"]
        and plan["parent_result"] == program["decade"][stage + "r_evidence"]
        and plan["prefix_result"] == program["decade"]["prefix_evidence"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and live["source_commit"] == head
        and all(
            live[k] == proof["after"][k]
            for k in ("wsl_boot_id", "physical_windows_boot_id")
        )
        and all(
            live[k] == plan["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        ),
        "F22PC_PARENT",
    )
    file = origin.FILES[0]
    inp = score["outputs"][file]["arrays"]
    h.typed(inp, origin.ROOT / file)
    return dict(
        schema=f"gx1_{cut}_recent_contrast_v1",
        name=name,
        role=role,
        source_commit=head,
        qualification=qref,
        previous_terminal=ctx.previous_terminal,
        previous_result=lane["result"],
        parent_final=lane["final_archive"],
        reboot=reboot,
        evidence=[
            ctx.previous_terminal,
            lane["result"],
            lane["plan"],
            lane["final_archive"],
            plan["parent_plan"],
            plan["parent_result"],
            plan["prefix_result"],
        ],
        runtime=runtime,
        metadata=dict(runtime=live),
        inputs={file: inp},
        output_root=str(h.EVIDENCE / name),
        output_names=[pc.CK],
        trajectory=dict(
            recipe=recipe(cut),
            prior=score["prior"],
            evaluation=ten.evaluation(),
            axis=train["chronology"][str(cut)]["recent"],
            lock=read(plan["prefix_result"])["locks"][str(cut)],
        ),
        updates_per_arm=pc.STEPS,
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


def validate_axis(d, axis, lock, cut=CUT):
    source(cut)
    t, issued, side = d["issue"], d["issued"], d["side"]
    need(
        t.ndim == 1
        and t.dtype == np.int64
        and t.shape == issued.shape == side.shape
        and issued.dtype == bool
        and 0 < len(t) == axis["rows"] == lock["fit_rows"]
        and (np.diff(t) > 0).all()
        and t[0] >= a.base.year_bounds(2021)[0]
        and t[-1] + pre.decade.DAY
        == axis["last_target_maturity_ns"]
        < pre.init.warm.cut_ns(cut)
        and pre.decade.digest(t) == axis["issue_ns_sha256"]
        and int(issued.sum()) == lock["issued"]
        and pre.decade.digest(t[issued]) == lock["scheduled_sha256"]
        and not ((side >= 0) & ~issued).any(),
        "F22PC_CLOCK",
    )


def report(d, pred, sl):
    side = d["side"][sl]
    take = side > 0
    y = side[take] == 1
    return {
        k: binary(g[sl][take], y)
        for k, g in (("raw", d["raw"]), ("unit", d["fixed"]), ("contrast", pred))
    }


def lock_scores(d, pred, axis, lock, cut=CUT):
    source(cut)
    cuts = pre.confidence_cuts(d["issue"], pred, axis, cut, lock)
    amount = strength.confidence(pred)
    groups = {}
    for key, c in cuts.items():
        selected = d["issued"] & (amount >= c["cut"])
        side = d["side"][selected]
        gap = pred[selected]
        need(len(gap) == c["selected"], "F22PC_BAND")
        groups[key] = dict(
            issued=len(gap),
            up_calls=int((gap > 0).sum()),
            down_calls=int((gap < 0).sum()),
            ties=int((gap == 0).sum()),
            counts=np.bincount(side.astype(np.int64) + 1, minlength=4).tolist(),
            score=binary(gap[side > 0], side[side > 0] == 1),
        )
    return cuts, groups


def measure(p, guard):
    cut = {"f22pc": 2022, "f23pc": 2023, "f24pc": 2024}[p["role"]]
    origin, role, rows, pairs = source(cut)
    file = origin.FILES[0]
    tr = p["trajectory"]
    prior = tr["prior"]
    frozen = read(p["previous_result"])
    need(
        tr["recipe"] == recipe(cut)
        and p["role"] == role
        and p["updates_per_arm"] == pc.STEPS == 4
        and not any(
            p[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "full_epoch",
                "scaling_authorized",
            )
        )
        and p["inputs"] == {file: frozen["outputs"][file]["arrays"]}
        and p["output_names"] == [pc.CK],
        "F22PC_PLAN",
    )
    d = a.load_named(p["inputs"][file], guard, origin.KEYS)
    validate_axis(d, tr["axis"], tr["lock"], cut)
    need(
        src.summarize(d, prior, slice(None)) == frozen["overall"]
        and len(d["issue"]) == rows,
        "F22PC_RAW",
    )
    before = w.digest(d)
    x, _ = pc.design(d, prior, None)
    keep, y, weight = pc.reweight(d["issue"], d["side"], prior)
    need(
        len(y) == pairs
        and set(guard["physical_payload_opens"]) == {p["inputs"][file]["path"]}
        and not guard["denied_attempts"],
        "F22PC_FIT_ONLY",
    )
    beta, trace = pc.fit(x[keep], y, weight, prior)
    state = dict(coefficients=beta, prior=np.array([prior]))
    item = a.save(p, pc.CK, state)
    back = a.load_named(item["arrays"], guard, tuple(state))
    signature = w.digest(state)
    need(w.digest(back) == signature, "F22PC_SAVE")
    back["coefficients"].setflags(write=False)
    pred, probs = pc.level.conditional_close(x, back["coefficients"], prior, d["probs"])
    cuts, groups = lock_scores(d, pred, tr["axis"], tr["lock"], cut)
    overall = report(d, pred, slice(None))
    if cut == CUT:
        dates = w._issue_months(d["issue"], 2021)
    else:
        from gx1.audit import native_m5_post_hit_fold_score_v1 as multi

        dates = multi.slices(d["issue"], origin.YEARS)[1]
    months = {k: report(d, pred, sl) for k, sl in dates.items()}
    need(
        overall["raw"] == frozen["overall"]["raw"]
        and len(months) == 12 * (cut - 2021)
        and all(v["raw"] == frozen["months"][k]["raw"] for k, v in months.items())
        and np.array_equal(probs[:, 0], d["probs"][:, 0])
        and w.digest(d) == before
        and w.digest(back) == signature,
        "F22PC_MATCH",
    )
    return dict(
        role=role,
        trajectory=tr,
        checkpoint_sha256=signature,
        outputs={pc.CK: item},
        trace=trace,
        rows=len(x),
        issued=int(d["issued"].sum()),
        cuts=cuts,
        groups=groups,
        overall=overall,
        months=months,
        matched_inputs_unchanged=True,
        equal_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=pc.STEPS,
        optimizer_updates=pc.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
