"""Paired TRAIN readout with fold-local starts, time-ordered confidence and fixed checks."""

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
    return build_plan(NAME, PARENT, FILES, protocol())


def year_contract(cut):
    """Rows, scheduled, UP, DOWN, equal, extra context, forward calls."""
    need(cut in (2022, 2023, 2024), "PAIRED_YEAR")
    return {
        2022: (70881, 70281, 33282, 34431, 51, 265, 556),
        2023: (70684, 70084, 33526, 33999, 75, 0, 554),
        2024: (70943, 70343, 35412, 32376, 59, 0, 556),
    }[cut]


def build_plan(stage, previous, files, spec):
    cut, weights = spec["year"], spec["weights"]
    total_rows, _, _, _, _, gap_rows, calls = year_contract(cut)
    origin, pc_role, _, _ = pcfit.source(cut)
    earlier_cut = cut == YEAR
    qualification = fit.run.side(stage, "SOURCE_QUALIFICATION")
    runtime = fit.run.side(stage, "RUNTIME")
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(qualification))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    ev = goal["evidence"]
    need(
        q["name"] == stage
        and q["source_commit"] == head
        and q["protocol"] == spec
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and program["decade"]["one_epoch_gate"] == fit.ten.evaluation(),
        "PAIRED_SOURCE",
    )

    def completed(role, terminal):
        name = Path(terminal["path"]).parent.name
        lane = score.check.closed(policy, name, terminal)
        need(
            lane["result"] == ev["post_hit_" + role]["result"] == program["decade"][role + "_evidence"],
            "PAIRED_PARENT",
        )
        diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=name)
        return lane

    parent = completed({2022: "h22r", 2023: "h23s", 2024: "h24r"}[cut], previous)
    recent = completed(pc_role[:-2] + "r", origin.PARENT)
    pc_terminal = (
        fit.earlier.PARENT
        if earlier_cut
        else fit.boot.passage_boot((fit.boot.HISTORY24 if cut == 2024 else fit.boot.HISTORY23)[0]).previous_terminal
    )
    contrast = completed(pc_role, pc_terminal)
    frozen = completed(pc_role[:-2] + "_score", read(contrast["plan"])["previous_terminal"])
    prior = completed("prefix", fit.init.PARENT)
    base = read(prior["plan"], pre.PLAN)
    locked = read(prior["result"])
    cal = read(contrast["result"])
    training = read(frozen["result"])
    live = read(ref(runtime))
    cuda.core.future_cuda_require_runtime(live)
    year = str(cut)
    axis = base["axes"][year]
    scope = base["chronology"][year]
    need(
        live["source_commit"] == head
        and base["protocol"] == pre.protocol()
        and all(scope["validation"][k] == v for k, v in axis.items())
        and axis["rows"] == total_rows
        and axis["last_target_maturity_ns"] < init.warm.cut_ns(cut + 1)
        and cal["checkpoint_sha256"] == weights["pcontrast"]
        and cal["trajectory"]["recipe"] == pcfit.recipe(cut)
        and cal["trajectory"]["lock"] == locked["locks"][year]
        and cal["trajectory"]["prior"] == training["prior"]
        and cal["trajectory"]["axis"] == scope["recent"]
        and training["checkpoint_sha256"] == weights["recent"]
        and cal["matched_inputs_unchanged"]
        and not any(cal[k] for k in ("selection", "test_data_used", "dev_scored")),
        "PAIRED_REFERENCE",
    )
    inputs = dict(archive=base["inputs"]["archive"])
    arms = {}
    evidence = [ref(runtime), base["snapshot"], base["starts"], base["label_result"]]
    for lane in (recent, contrast, frozen, prior):
        evidence.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
    for owner, lane in (("history", parent), ("recent", recent)):
        train = read(lane["plan"])
        out = read(lane["result"])
        tr = train["trajectory"]
        earlier = owner == "history"
        key = f"{cut}_{owner}"
        steps = len(tr["visits"])
        rows = sum(v[-1] for v in tr["visits"])
        need(
            steps == fit.BUDGET[("h" if earlier else "f") + str(cut)[2:] + "r"]
            and rows == scope[owner]["rows"]
            and tr["evaluation"] == fit.evaluation(history=earlier, cut=cut),
            "PAIRED_BUDGET",
        )
        if cut == 2023 and earlier:
            stop = read(fit.boot.H23_STOP)
            prefix = stop["checkpoints"]["2016"]
            suffix = fit.ten.h23_suffix(tr, train["schedule"], prefix)
            need(
                out["resumed_from"] == train["previous_terminal"] == fit.boot.H23_STOP
                and train["resume"] == prefix
                and stop["retained_cursor"] == out["retained_cursor"] == 555
                and out["retained_rows"] == stop["retained_rows"] == 141980
                and tr == read(stop["plan"])["trajectory"]
                and out["trajectory_rows"] == rows == out["retained_rows"] + out["rows"]
                and out["trajectory_updates"]
                == steps
                == out["retained_cursor"] + out["optimizer_updates"]
                and all(
                    out["annual_sha256"][k] == v["state_sha256"] for k, v in stop["checkpoints"].items()
                )
                and [x["visit"] for x in out["steps"]] == suffix,
                "PAIRED_RESUMPTION",
            )
            evidence.extend((fit.boot.H23_STOP, fit.boot.H23_STOP_FINAL, stop["plan"]))
        else:
            need(
                out["optimizer_updates"] == steps and out["rows"] == rows
                and [x["visit"] for x in out["steps"]] == tr["visits"],
                "PAIRED_COMPLETE",
            )
        need(
            out["plan"] == lane["plan"]
            and train["full_epoch"]
            and out["full_epoch"]
            and tr == out["trajectory"]
            and tr["post_hit_recipe"] == fit.recipe(True, history=earlier, cut=cut)
            and tr["visits"] == fit.visits(train["schedule"], True, history=earlier, cut=cut)
            and out["final_sha256"] == out["checkpoint_sha256"] == weights[owner]
            and out["cursor"] == steps
            and train["starts"] == base["starts"]
            and train["snapshot"] == base["snapshot"]
            and train["inputs"]["archive"] == inputs["archive"]
            and train["chronology"][year][owner] == scope[owner]
            and scope[owner]["last_target_maturity_ns"] < init.warm.cut_ns(cut) <= axis["first_issue_ns"]
            and all(live[k] == train["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
            and train["cublas_workspace_config"] == ":4096:8"
            and not out["dev_scored"]
            and not out["test_data_used"],
            "PAIRED_FROZEN",
        )
        inputs[key] = train["inputs"][key]
        inputs[owner] = out["outputs"][origin.CHECKPOINT]["arrays"]
        h.typed(inputs[owner], h.EVIDENCE / train["name"] / origin.CHECKPOINT)
        arms[owner] = dict(plan=lane["plan"], result=lane["result"], steps=steps, key=key)
    inputs[pc.CK] = cal["outputs"][pc.CK]["arrays"]
    inputs[origin.FILES[0]] = training["outputs"][origin.FILES[0]]["arrays"]
    inputs[year] = base["inputs"][year]
    need(
        inputs[year] == read(base["label_result"])["years"][year]["output"]["arrays"]
        and read(contrast["plan"])["inputs"] == {origin.FILES[0]: inputs[origin.FILES[0]]}
        and axis["first_source_row"] - scope["recent"]["last_source_row"] - 1
        == gap_rows
        and scope["history"]["last_source_row"] == scope["recent"]["last_source_row"]
        and inputs["archive"] == read(base["snapshot"])["archive"],
        "PAIRED_INPUTS",
    )
    return dict(
        name=stage,
        source_commit=head,
        qualification=ref(qualification),
        protocol=spec,
        parent_terminal=previous,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        arms=arms,
        weights=weights,
        pc_result=contrast["result"],
        prefix=prior["result"],
        metadata=dict(runtime=live),
        runtime=ref(runtime),
        execution=read(frozen["plan"])["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(h.EVIDENCE / stage),
        output_names=list(files),
        years=[cut],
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
        maximum_native_forwards=calls,
        selection=False,
    )


def restore(p, guard, provider, owner, *, penultimate=False):
    a.reset()
    (year,) = p["years"]
    origin, _, _, _ = pcfit.source(year)
    arm = p["arms"][owner]
    train = read(arm["plan"])
    model, _ = init.cold.restore(
        train, arm["key"], read(train["starts"])["starts"][arm["key"]], guard, provider
    )
    models, opts = {"sequence": model}, {"sequence": w.optimizer(model)}
    result = read(arm["result"])
    filename, step, digest = origin.CHECKPOINT, arm["steps"], p["weights"][owner]
    if penultimate:
        need(
            owner == "recent"
            and year in (2023, 2024)
            and train["schedule"][-1]["year"] == year - 1
            and result["cursor"] == step
            and result["final_sha256"] == digest,
            "PAIRED_PENULTIMATE",
        )
        filename = f"PAIRED_STATE_{year - 2}.npz"
        step -= train["schedule"][-1]["batches"]
        digest = result["annual_sha256"][str(year - 2)]
    item = result["outputs"][filename]
    if not penultimate:
        need(p["inputs"][owner] == item["arrays"], "PAIRED_FINAL_PATH")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    need(w.digest(arrays) == digest and not torch.cuda.is_initialized(), "PAIRED_STATE")
    rng = arrays.pop("rng_cuda")
    w.restore(models, opts, arrays, step, train["trajectory"], w.digest(arrays))
    score.check.intact((models, opts, rng), train, step, digest)
    head = model.readout.close_base[score.AT].double()
    return model.eval(), a.state_arrays(model), float(head[1] - head[2])


def replay(p, guard, prior):
    (year,) = p["years"]
    origin, _, _, _ = pcfit.source(year)
    state = a.load_named(p["inputs"][pc.CK], guard, ("coefficients", "prior"))
    old = a.load_named(p["inputs"][origin.FILES[0]], guard, src.KEYS)
    tr = read(p["pc_result"])["trajectory"]
    need(
        w.digest(state) == p["weights"]["pcontrast"]
        and state["prior"].tolist() == [prior] == [tr["prior"]],
        "PAIRED_PC",
    )
    pcfit.validate_axis(old, tr["axis"], tr["lock"], year)
    x, tail = pc.design(old, prior, None)
    beta = state["coefficients"]
    beta.setflags(write=False)
    gap, _ = pc.level.conditional_close(x, beta, prior, old["probs"])
    need(
        pre.confidence_cuts(old["issue"], gap, tr["axis"], year, tr["lock"]) == p["cuts"], "PAIRED_CUTS"
    )
    return beta, tail


def causal_gap(tail, t, issued, raw, global_part, prior, beta):
    cols = (t, issued, raw, global_part)
    joint = tuple(np.concatenate([old, x]) for old, x in zip(tail, cols, strict=True))
    x, count = pc.level.innovations(*joint, prior)
    need((count[-len(t) :] > 0).all(), "PAIRED_WINDOW")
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
    return check_fold(out, p, protocol(), FILES)


def check_fold(out, p, spec, files):
    cut = spec["year"]
    pcfit.source(cut)
    rows, issued, up, down, equal, context, calls = year_contract(cut)
    year = out["table"]
    combined = year["overall"]
    months = year["months"]
    groups = out["analysis"]["groups"]
    need(
        p["years"] == [cut]
        and p["protocol"] == spec
        and out["weights"] == p["weights"] == spec["weights"]
        and out["model_weights_unchanged"]
        and out["cuts_replayed"]
        and out["native_forwards"] == p["maximum_native_forwards"] == calls
        and out["unlabelled_context_rows"] == context
        and set(out["outputs"]) == set(files)
        and set(out["outputs"][files[0]]["array_headers"]) == set(KEYS)
        and set(months) == {f"{cut}-{m:02d}" for m in range(1, 13)}
        and combined == groups["all"]["report"]
        and combined["rows"] == rows
        and combined["issued"] == issued
        and combined["up"] == up
        and combined["down"] == down
        and combined["equal"] == equal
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
        "PAIRED_RESULT",
    )
    for name, r in combined["direction"].items():
        need(
            r["n"] == up + down
            and all(
                abs(
                    r[k]
                    - sum(v["direction"][name][k] * v["direction"][name]["n"] for v in months.values())
                    / r["n"]
                )
                < 1e-12
                for k in ("log_loss", "brier", "mean_p_up", "accuracy", "up_bias")
            ),
            "PAIRED_MONTHS",
        )
    return True


@torch.no_grad()
def measure(p, guard):
    return measure_fold(p, guard, protocol(), FILES)


def check_tail(tail, provider, first, cut):
    gap_rows = year_contract(cut)[5]
    need(
        first > gap_rows
        and len(tail[0]) > 0
        and provider.issue_ns[first - gap_rows - 1] == tail[0][-1]
        and tail[0][-1] < init.warm.cut_ns(cut) <= provider.issue_ns[first],
        "PAIRED_WINDOW_HANDOFF",
    )
    return np.arange(first - gap_rows, first, dtype=np.int64)


@torch.no_grad()
def measure_fold(p, guard, spec, files):
    cut = spec["year"]
    need(
        p["years"] == [cut]
        and p["weights"] == spec["weights"]
        and p["protocol"] == spec
        and p["output_names"] == list(files),
        "PAIRED_FROZEN_SCOPE",
    )
    a.reset()
    provider = score.check.load_provider(p, "archive", guard)
    hist, hstate, hprior = restore(p, guard, provider, "history")
    recent, rstate, rprior = restore(p, guard, provider, "recent")
    beta, tail = replay(p, guard, rprior)
    key = str(cut)
    axis = p["axes"][key]
    rows = np.arange(axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64)
    issue = provider.issue_ns[rows]
    need(
        init.decade.year_axis(key, rows, issue) == axis and provider.input_ready[rows].all(),
        "PAIRED_AXIS",
    )
    clock = a.clock(issue)
    issued = (clock[:, 0] & clock[:, score.AT]).numpy()
    context, _ = pre.regime.closed_context(provider, issue, cut)
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    hist.to(device)
    recent.to(device)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    bridge = check_tail(tail, provider, int(rows[0]), cut)
    bridge_calls = 0
    if len(bridge):
        times = provider.issue_ns[bridge]
        need(
            provider.input_ready[bridge].all()
            and times[-1] < init.warm.cut_ns(cut)
            and times[0] + init.decade.DAY >= init.warm.cut_ns(cut),
            "PAIRED_BRIDGE",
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
        n == m == (len(rows) + a.B - 1) // a.B
        and bridge_calls == (2 if cut == YEAR else 0)
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and set(guard["physical_payload_opens"])
        == {v["path"] for k, v in p["inputs"].items() if k != key}
        and not guard["denied_attempts"],
        "PAIRED_FORECAST",
    )
    label = read(p["label_result"])["years"][key]
    check_rows, y, check_clock = init.partition(p, guard, cut, label, provider)
    state, event, side = outcomes(y, clock)
    need(
        np.array_equal(rows, check_rows)
        and torch.equal(clock, check_clock)
        and np.bincount(state, minlength=9).tolist() == label["hour_states"]
        and pre.coverage(context, issued, side, issue, p["limits"])
        == read(p["prefix"])["validation"][key],
        "PAIRED_OUTCOMES",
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
    need(set(values) == set(KEYS), "PAIRED_KEYS")
    data = {k: np.ascontiguousarray(values[k]) for k in KEYS}
    item = a.save(p, files[0], data)
    replayed = a.load_named(item["arrays"], guard, KEYS)
    need(w.digest(replayed) == w.digest(data), "PAIRED_READBACK")
    table = score.tables(replayed, cut)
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
        weights=spec["weights"],
        model_weights_unchanged=True,
        cuts_replayed=True,
        native_forwards=n + m + bridge_calls,
        unlabelled_context_rows=len(bridge),
        outputs={files[0]: item},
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
    check_fold(out, p, spec, files)
    return out
