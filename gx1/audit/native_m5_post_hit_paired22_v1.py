"""Paired 2022 TRAIN readout with fold-local starts, time-ordered confidence and fixed checks."""

from pathlib import Path
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_f22_contrast_v1 as pcfit
from gx1.audit import native_m5_post_hit_ten_blocks_v1 as blocks
from gx1.audit import native_m5_passage_distance_metrics_v1 as dm

src, pre, pc = pcfit.src, pcfit.pre, pcfit.pc
fit, init, score = src.fit, pre.init, blocks.scored
h, diag, need, ref, read = src.h, pre.diag, src.need, src.ref, src.read
cuda, a, w = init.cuda, init.a, init.w
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAIRED22_20261222_001"
PARENT_NAME = fit.run.ROLES["h22r"]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="d13e6e8bc4ec2fabf6445e328d19d8160eedddfdcae954c664d2631dee104ee3",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
YEAR = 2022
FILES = ("PAIRED_2022.npz",)
FINAL = dict(
    history="337f72f9d70d86b58f21d72c26993df99c645b15bdd73541e5549570ad471c5d",
    recent=src.FINAL,
    pcontrast="90eaf745cb044625a0002a7db3e5d3e6c98ff2285760a64d0768e1f163088326",
)
KEYS = (
    "issue",
    "rows",
    "issued",
    "context",
    "state",
    "event",
    "side",
    "history_first",
    "history_turn",
    "recent_first",
    "recent_turn",
    *score.OWNERS,
)


def protocol():
    return dict(
        gate=fit.ten.evaluation(),
        year=YEAR,
        weights=FINAL,
        scope="First paired TRAIN year only. Two final networks trained exclusively before 2022, plus the earlier two-slope reference. No intermediate models or full-period cutoffs.",
        clock="Regimes and confidence frozen on the earlier recent arm. Carry 7 days of scores, including 265 purged issues only as unlabelled context available at the first 2022 issue. No contribution to fit, thresholds or estimates. Predict before opening validation outcomes.",
        analysis="Identical scheduled calendar, outcomes and issue times. Primary conditional close direction +5 to +60. Preserve first and ordered opposite hits through +60. Reuse the paired weekly-block estimator on all groups within 2022 only. Separate unadjusted descriptive intervals from any pooled decision.",
        support=blocks.protocol()["support"],
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block=blocks.BLOCK,
        limitation="Reused TRAIN history. No tuning or scaling from this fold. Pooled inference, multiplicity correction and 2024 criteria remain open. No DEV, TEST, selection, trade or independent confirmation.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    ev = goal["evidence"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and program["decade"]["one_epoch_gate"] == fit.ten.evaluation(),
        "PAIR22_SOURCE",
    )

    def completed(role, terminal):
        name = Path(terminal["path"]).parent.name
        lane = score.check.closed(policy, name, terminal)
        need(
            lane["result"] == ev["post_hit_" + role]["result"] == program["decade"][role + "_evidence"],
            "PAIR22_PARENT",
        )
        diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=name)
        return lane

    parent = completed("h22r", PARENT)
    recent = completed("f22r", src.PARENT)
    contrast = completed("f22pc", fit.earlier.PARENT)
    frozen = completed("f22_score", read(contrast["plan"])["previous_terminal"])
    prior = completed("prefix", fit.init.PARENT)
    base = read(prior["plan"], pre.PLAN)
    locked = read(prior["result"])
    cal = read(contrast["result"])
    training = read(frozen["result"])
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    year = str(YEAR)
    axis = base["axes"][year]
    scope = base["chronology"][year]
    need(
        live["source_commit"] == head
        and base["protocol"] == pre.protocol()
        and all(scope["validation"][k] == v for k, v in axis.items())
        and axis["rows"] == 70881
        and axis["last_target_maturity_ns"] < init.warm.cut_ns(YEAR + 1)
        and cal["checkpoint_sha256"] == FINAL["pcontrast"]
        and cal["trajectory"]["recipe"] == pcfit.recipe()
        and cal["trajectory"]["lock"] == locked["locks"][year]
        and cal["trajectory"]["prior"] == training["prior"]
        and cal["trajectory"]["axis"] == scope["recent"]
        and training["checkpoint_sha256"] == FINAL["recent"]
        and cal["matched_inputs_unchanged"]
        and not any(cal[k] for k in ("selection", "test_data_used", "dev_scored")),
        "PAIR22_REFERENCE",
    )
    inputs = dict(archive=base["inputs"]["archive"])
    arms = {}
    evidence = [ref(RUNTIME), base["snapshot"], base["starts"], base["label_result"]]
    for lane in (recent, contrast, frozen, prior):
        evidence.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
    for owner, lane, source in (("history", parent, fit.earlier), ("recent", recent, fit.init)):
        train = read(lane["plan"])
        out = read(lane["result"])
        tr = train["trajectory"]
        earlier = owner == "history"
        need(
            out["plan"] == lane["plan"]
            and train["full_epoch"]
            and out["full_epoch"]
            and tr == out["trajectory"]
            and tr["post_hit_recipe"] == fit.recipe(True, history=earlier)
            and tr["visits"] == fit.visits(train["schedule"], True, history=earlier)
            and out["final_sha256"] == out["checkpoint_sha256"] == FINAL[owner]
            and out["cursor"] == out["optimizer_updates"] == source.STEPS
            and out["rows"] == source.ROWS
            and train["starts"] == base["starts"]
            and train["snapshot"] == base["snapshot"]
            and train["inputs"]["archive"] == inputs["archive"]
            and train["chronology"][year][owner] == scope[owner]
            and scope[owner]["last_target_maturity_ns"]
            < init.warm.cut_ns(YEAR)
            <= axis["first_issue_ns"]
            and all(live[k] == train["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
            and train["cublas_workspace_config"] == ":4096:8"
            and not out["dev_scored"]
            and not out["test_data_used"],
            "PAIR22_FROZEN",
        )
        inputs[source.KEY] = train["inputs"][source.KEY]
        inputs[owner] = out["outputs"][src.CHECKPOINT]["arrays"]
        h.typed(inputs[owner], h.EVIDENCE / train["name"] / src.CHECKPOINT)
        arms[owner] = dict(plan=lane["plan"], result=lane["result"], steps=source.STEPS, key=source.KEY)
    inputs[pc.CK] = cal["outputs"][pc.CK]["arrays"]
    inputs[pcfit.INPUT] = training["outputs"][pcfit.INPUT]["arrays"]
    inputs[year] = base["inputs"][year]
    need(
        inputs[year] == read(base["label_result"])["years"][year]["output"]["arrays"]
        and read(contrast["plan"])["inputs"] == {pcfit.INPUT: inputs[pcfit.INPUT]}
        and axis["first_source_row"] - scope["recent"]["last_source_row"] - 1 == 265
        and inputs["archive"] == read(base["snapshot"])["archive"],
        "PAIR22_INPUTS",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        arms=arms,
        weights=FINAL,
        pc_result=contrast["result"],
        prefix=prior["result"],
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        execution=read(frozen["plan"])["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(ROOT),
        output_names=list(FILES),
        years=[YEAR],
        snapshot=base["snapshot"],
        axes={year: axis},
        label_result=base["label_result"],
        cuts=cal["cuts"],
        limits=locked["locks"][year]["limits"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=556,
        selection=False,
    )


def restore(p, guard, provider, owner):
    a.reset()
    arm = p["arms"][owner]
    train = read(arm["plan"])
    model, _ = init.cold.restore(
        train, arm["key"], read(train["starts"])["starts"][arm["key"]], guard, provider
    )
    models, opts = {"sequence": model}, {"sequence": w.optimizer(model)}
    item = read(arm["result"])["outputs"][src.CHECKPOINT]
    arrays = a.load_named(p["inputs"][owner], guard, tuple(item["array_headers"]))
    need(w.digest(arrays) == FINAL[owner] and not torch.cuda.is_initialized(), "PAIR22_STATE")
    rng = arrays.pop("rng_cuda")
    w.restore(models, opts, arrays, arm["steps"], train["trajectory"], w.digest(arrays))
    score.check.intact((models, opts, rng), train, arm["steps"], FINAL[owner])
    head = model.readout.close_base[score.AT].double()
    return model.eval(), a.state_arrays(model), float(head[1] - head[2])


def replay(p, guard, prior):
    state = a.load_named(p["inputs"][pc.CK], guard, ("coefficients", "prior"))
    old = a.load_named(p["inputs"][pcfit.INPUT], guard, src.KEYS)
    tr = read(p["pc_result"])["trajectory"]
    need(
        w.digest(state) == FINAL["pcontrast"] and state["prior"].tolist() == [prior] == [tr["prior"]],
        "PAIR22_PC",
    )
    pcfit.validate_axis(old, tr["axis"], tr["lock"])
    x, tail = pc.design(old, prior, None)
    beta = state["coefficients"]
    beta.setflags(write=False)
    gap, _ = pc.level.conditional_close(x, beta, prior, old["probs"])
    need(
        pre.confidence_cuts(old["issue"], gap, tr["axis"], YEAR, tr["lock"]) == p["cuts"], "PAIR22_CUTS"
    )
    return beta, tail


def causal_gap(tail, t, issued, raw, global_part, prior, beta):
    cols = (t, issued, raw, global_part)
    joint = tuple(np.concatenate([old, x]) for old, x in zip(tail, cols, strict=True))
    x, count = pc.level.innovations(*joint, prior)
    need((count[-len(t) :] > 0).all(), "PAIR22_WINDOW")
    return prior + x[-len(t) :] @ beta


def outcomes(y, clock):
    end, code, seen, cross, side = y
    states = []
    for i in range(0, len(end), 2048):
        sl = slice(i, i + 2048)
        e, o = end[sl].long(), code[sl].long()
        opened, real = clock[sl], seen[sl]
        _, hit = init.task.path.ordered.observed(e, o, opened, real, cross[sl].long())
        first = dm.state(e.numpy(), o.numpy(), 12)
        second = hit[:, :10].any((1, 2)).numpy()
        intact = real[:, 0] & (real[:, :12] | ~opened[:, :12]).all(1)
        lost = np.isin(first, [1, 2]) & ~second & ~intact.numpy()
        states.append(first + 4 * second + 6 * lost)
    state = np.concatenate(states)
    return state, score.first_labels(end.numpy(), code.numpy(), state), side[:, score.AT].numpy()


def check_result(out, p):
    year = out["table"]
    combined = year["overall"]
    months = year["months"]
    groups = out["analysis"]["groups"]
    need(
        out["weights"] == p["weights"] == FINAL
        and out["model_weights_unchanged"]
        and out["cuts_replayed"]
        and out["native_forwards"] == p["maximum_native_forwards"] == 556
        and out["unlabelled_context_rows"] == 265
        and set(out["outputs"]) == set(FILES)
        and set(out["outputs"][FILES[0]]["array_headers"]) == set(KEYS)
        and len(months) == 12
        and combined == groups["all"]["report"]
        and combined["rows"] == 70881
        and combined["issued"] == 70281
        and combined["up"] == 33282
        and combined["down"] == 34431
        and combined["equal"] == 51
        and year["decision"] == score.verdict(combined, list(months.values()))
        and all(
            combined[k] == sum(v[k] for v in months.values())
            for k in ("rows", "issued", "missing", "equal", "up", "down")
        )
        and all(g["report"]["issued"] <= combined["issued"] for g in groups.values())
        and all("top_" + k in groups for k in ("1", "5", "10", "20"))
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "gradient_calls",
                "training_authorized",
                "dev_scored",
                "test_data_used",
                "scaling_authorized",
                "selection",
                "independent_confirmation",
                "economic_edge_proven",
            )
        ),
        "PAIR22_RESULT",
    )
    for name, r in combined["direction"].items():
        need(
            r["n"] == 67713
            and all(
                abs(
                    r[k]
                    - sum(v["direction"][name][k] * v["direction"][name]["n"] for v in months.values())
                    / r["n"]
                )
                < 1e-12
                for k in ("log_loss", "brier", "mean_p_up", "accuracy", "up_bias")
            ),
            "PAIR22_MONTHS",
        )
    return True


@torch.no_grad()
def measure(p, guard):
    a.reset()
    provider = score.check.load_provider(p, "archive", guard)
    hist, hstate, hprior = restore(p, guard, provider, "history")
    recent, rstate, rprior = restore(p, guard, provider, "recent")
    beta, tail = replay(p, guard, rprior)
    key = str(YEAR)
    axis = p["axes"][key]
    rows = np.arange(axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64)
    issue = provider.issue_ns[rows]
    need(
        init.decade.year_axis(key, rows, issue) == axis and provider.input_ready[rows].all(),
        "PAIR22_AXIS",
    )
    clock = a.clock(issue)
    issued = (clock[:, 0] & clock[:, score.AT]).numpy()
    context, _ = pre.regime.closed_context(provider, issue, YEAR)
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    hist.to(device)
    recent.to(device)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    bridge = np.arange(int(rows[0]) - 265, int(rows[0]), dtype=np.int64)
    times = provider.issue_ns[bridge]
    need(
        provider.issue_ns[bridge[0] - 1] == tail[0][-1]
        and provider.input_ready[bridge].all()
        and times[-1] < init.warm.cut_ns(YEAR)
        and times[0] + init.decade.DAY >= init.warm.cut_ns(YEAR),
        "PAIR22_BRIDGE",
    )
    gap_clock = a.clock(times)
    previous, bridge_calls = src.level.unroll(
        recent, provider, dict(source_rows=bridge, issue_ns=times), gap_clock
    )
    prior_cols = (
        times,
        (gap_clock[:, 0] & gap_clock[:, score.AT]).numpy(),
        previous["raw"],
        previous["parts"][:, 3],
    )
    tail = tuple(np.concatenate([u, v]) for u, v in zip(tail, prior_cols, strict=True))
    new, n = score.forecast(hist, provider, rows, clock)
    refdata, m = src.level.unroll(recent, provider, dict(source_rows=rows, issue_ns=issue), clock)
    gap = causal_gap(tail, issue, issued, refdata["raw"], refdata["parts"][:, 3], rprior, beta)
    pc.level.replace_side(refdata["probs"], gap)
    a.bookend(hist, hstate)
    a.bookend(recent, rstate)
    need(
        n == m == 277
        and bridge_calls == 2
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and set(guard["physical_payload_opens"])
        == {v["path"] for k, v in p["inputs"].items() if k != key}
        and not guard["denied_attempts"],
        "PAIR22_FORECAST",
    )
    label = read(p["label_result"])["years"][key]
    check_rows, y, check_clock = init.partition(p, guard, YEAR, label, provider)
    state, event, side = outcomes(y, clock)
    need(
        np.array_equal(rows, check_rows)
        and torch.equal(clock, check_clock)
        and np.bincount(state, minlength=9).tolist() == label["hour_states"]
        and pre.coverage(context, issued, side, issue, p["limits"])
        == read(p["prefix"])["validation"][key],
        "PAIR22_OUTCOMES",
    )
    values = dict(
        new,
        issue=issue,
        rows=rows,
        issued=issued,
        side=side,
        event=event,
        state=state,
        context=context,
        recent=refdata["raw"],
        pcontrast=gap,
        history_prior=np.full(len(rows), hprior),
        recent_prior=np.full(len(rows), rprior),
        recent_first=refdata["first"],
        recent_turn=refdata["turn"],
    )
    need(set(values) == set(KEYS), "PAIR22_KEYS")
    data = {k: np.ascontiguousarray(values[k]) for k in KEYS}
    item = a.save(p, FILES[0], data)
    replayed = a.load_named(item["arrays"], guard, KEYS)
    need(w.digest(replayed) == w.digest(data), "PAIR22_READBACK")
    table = score.tables(replayed, YEAR)
    analysis = blocks.analyze(
        replayed,
        slice(None),
        p["cuts"],
        p["limits"],
        table["overall"],
        np.random.default_rng(blocks.SEED),
    )
    out = dict(
        table=table,
        analysis=analysis,
        weights=FINAL,
        model_weights_unchanged=True,
        cuts_replayed=True,
        native_forwards=n + m + bridge_calls,
        unlabelled_context_rows=len(bridge),
        outputs={FILES[0]: item},
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        gradient_calls=0,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        training_authorized=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
