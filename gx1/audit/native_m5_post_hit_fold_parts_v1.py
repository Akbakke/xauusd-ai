"""Frozen earlier-only close direction attribution on paired TRAIN issue clocks."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_paired_holm_v1 as previous

pool = previous.pool
pair, blocks, scored = pool.first, pool.blocks, pool.scored
level, cuda, a, w = pair.src.level, pair.cuda, pair.a, pair.w
h, diag, need, ref, read = pair.h, pair.diag, pair.need, pair.ref, pair.read
NAME = "M5_FIRST_PASSAGE_POST_HIT_FOLD_PARTS_20261222_001"
PARENT_NAME = previous.NAME
PARENT = dict(
    path=str(previous.ROOT / "TERMINAL.json"),
    sha256="046595282b8292809a495c4404fdb16b3f33b8ae46d78415c8f6f9fb79a8fd51",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    pair.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
OWNERS = ("history", "recent")
YEARS = (2022, 2023, 2024)
FILES = tuple(f"PARTS_{year}.npz" for year in YEARS)
SLOTS = ("zero", "local", "global_only", "interaction")
NAMES = ("prior", "bias", *level.PARTS, *SLOTS)
KEYS = ("issue", "rows", *OWNERS)
CALLS = 2 * sum((pair.year_contract(y)[0] + a.B - 1) // a.B for y in YEARS)


def protocol():
    return dict(
        years=list(YEARS),
        owners=list(OWNERS),
        columns=list(NAMES),
        forwards=CALLS,
        hypothesis="The direct global term tilts short-history 2024 UP choices. Subtracting it alone should reduce absolute UP bias and both proper losses without losing rank.",
        test="One sensitivity contrast only. Remove the realized global summand with the other realized terms fixed. Keep prior, learned bias, gates, first and ordered opposite hits. Compare with the untouched raw score on the same known unequal pairs. No threshold optimization.",
        gate="Require upper one-sided 95 percent bounds below zero for changes in absolute bias, Brier and log loss and nonnegative lower one-sided 95 percent AUC change in recent 2024. Also require no point deterioration on these four metrics in either history in any year and pooled. All cells must have support. Conjunction only. Any failure stops this hypothesis.",
        inference="Paired blocks of four adjacent UTC weeks within each year. Use common draws across models and terms. Preserve year sizes in pooled estimates. Monthly and term summaries descriptive only. No search for alternatives.",
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        support=blocks.protocol()["support"],
        decomposition="Log odds. Prior + close bias + five realized joint LayerNorm and GELU terms. Separately reconstruct the hidden contrast f(L,G) as f(0,0), two single-slot changes and their interaction. L is the first three inputs, G the final global slot. These overlap upstream. Zero inputs are algebraic anchors and may be off support. No causal interpretation.",
        limitation="Reused chronological TRAIN. Attribution only. No training, selection, promotion, DEV, TEST, independent or economic claim.",
    )


def frozen(policy, live):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    result = read(parent["result"], previous.ROOT / "RESULT.json")
    old = read(parent["plan"], previous.PLAN)
    folds, inputs, evidence = previous.original(policy)
    need(
        parent["result"]
        == goal["evidence"]["post_hit_paired_holm"]["result"]
        == goal["direction_program"]["decade"]["paired_holm_evidence"]
        and result["plan"] == parent["plan"]
        and result["source_unchanged"]
        and result["replayed"] == 785
        and result["draws"] == previous.DRAWS
        and result["initial_decision"]["status"] == "FAIL"
        and not any(result[k] for k in ("test_data_used", "dev_scored", "scaling_authorized"))
        and old["protocol"] == previous.protocol()
        and old["folds"] == folds
        and old["inputs"] == inputs
        and old["evidence"] == evidence,
        "PARTS_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    evidence.extend([old["parent_plan"], old["parent_result"]])
    base = read(folds["2022"]["plan"])
    inputs["archive"] = base["inputs"]["archive"]
    evidence.append(base["snapshot"])
    for key, entry in folds.items():
        cut = int(key)
        fold = read(entry["plan"])
        need(
            fold["snapshot"] == base["snapshot"]
            and fold["inputs"]["archive"] == inputs["archive"] == read(fold["snapshot"])["archive"]
            and fold["execution"] == base["execution"]
            and fold["cublas_workspace_config"] == ":4096:8"
            and entry["axis"]["last_target_maturity_ns"] < pair.init.warm.cut_ns(cut + 1)
            and all(fold["metadata"]["runtime"][k] == live[k] for k in ("gpu", "library_versions")),
            "PARTS_SNAPSHOT",
        )
        for owner in OWNERS:
            arm = fold["arms"][owner]
            name = arm["key"]
            train, out = read(arm["plan"]), read(arm["result"])
            origin = pair.pcfit.source(cut)[0]
            need(
                name == key + "_" + owner
                and train["snapshot"] == base["snapshot"]
                and train["inputs"][name] == fold["inputs"][name]
                and train["chronology"][key][owner]["last_target_maturity_ns"]
                < pair.init.warm.cut_ns(cut)
                <= entry["axis"]["first_issue_ns"]
                and out["plan"] == arm["plan"]
                and out["cursor"] == arm["steps"]
                and out["outputs"][origin.CHECKPOINT]["arrays"] == fold["inputs"][owner]
                and out["checkpoint_sha256"] == out["final_sha256"] == fold["weights"][owner],
                "PARTS_ARM",
            )
            inputs[name] = fold["inputs"][name]
            inputs[name + "_final"] = fold["inputs"][owner]
            evidence.extend([arm["plan"], arm["result"], train["starts"]])
    need(len(inputs) == len({v["path"] for v in inputs.values()}) == 16, "PARTS_INPUTS")
    return parent, folds, inputs, evidence, base


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == head
        and q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "PARTS_SCOPE",
    )
    parent, results, inputs, evidence, base = frozen(policy, live)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[ref(RUNTIME), *evidence],
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(ROOT),
        output_names=list(FILES),
        snapshot=base["snapshot"],
        execution=base["execution"],
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        cublas_workspace_config=":4096:8",
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        maximum_native_forwards=CALLS,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def slot_terms(net, head, x):
    """Finite differences at the joint layer only. Never call or modify the backbone again."""
    norm, layer = net.entry_q_joint_norm, net.entry_q_joint_in
    dim = layer.out_features
    need(x.shape == (len(x), 4 * dim), "PARTS_WIDTH")
    u = x.double()
    local, glob = u.clone(), u.clone()
    local[:, -dim:] = 0
    glob[:, :-dim] = 0
    full = torch.cat([torch.zeros_like(u), local, glob, u])
    z = torch.nn.functional.layer_norm(
        full, norm.normalized_shape, norm.weight.double(), norm.bias.double(), norm.eps
    )
    z = torch.nn.functional.linear(z, layer.weight.double(), layer.bias.double())
    t = level.AT * 3
    contrast = head.close_weight[t + 1].double() - head.close_weight[t + 2].double()
    zero, left, right, joint = (z * torch.special.ndtr(z) @ contrast).chunk(4)
    return torch.stack((zero, left - zero, right - zero, joint - left - right + zero), 1)


def replay(model, provider, rows, issue, clock, prior):
    slots = []

    def observe(layer, args):
        x = args[0]
        if x.ndim == 3:
            need(x.shape[1] == 5, "PARTS_AXIS")
            slots.append(slot_terms(model.backbone, model.readout, x[:, 0]).cpu().numpy())

    hook = model.backbone.entry_q_joint_norm.register_forward_pre_hook(observe)
    try:
        values, calls = level.unroll(model, provider, dict(source_rows=rows, issue_ns=issue), clock)
    finally:
        hook.remove()
    need(
        len(slots) == calls == (len(rows) + a.B - 1) // a.B
        and prior == values["prior"][0]
        and np.isfinite(values["hidden"]).all(),
        "PARTS_FORWARD",
    )
    parts = np.column_stack(
        (
            np.full(len(rows), prior),
            np.full(len(rows), values["bias"][0]),
            values["parts"],
            np.concatenate(slots),
        )
    )
    actual = values["raw"] - parts[:, 0] - parts[:, 1]
    errors = [float(np.max(np.abs(actual - x.sum(1)))) for x in (parts[:, 2:7], parts[:, 7:])]
    need(
        parts.shape == (len(rows), len(NAMES))
        and np.isfinite(parts).all()
        and max(errors) < 1e-5
        and np.ptp(parts[:, 7]) < 1e-10,
        "PARTS_RECONSTRUCTION",
    )
    return {k: values[k] for k in ("raw", "first", "turn")}, parts, errors, calls


def confirm(old, parts, replayed, owner):
    need(
        np.array_equal(old[owner + "_prior"], parts[:, 0])
        and all(
            np.array_equal(old[owner + suffix], replayed[k])
            for k, suffix in (("raw", ""), ("first", "_first"), ("turn", "_turn"))
        ),
        "PARTS_ORIGINAL_PREDICTIONS",
    )


def describe(gap, up, parts):
    raw = scored.score.binary(gap, up)
    shift = parts[:, NAMES.index("global")]
    other = gap - shift
    new = scored.score.binary(other, up)
    base = float(blocks.prob(parts[:, 0]).mean())
    mean = raw["mean_p_up"]
    calls = raw["up_calls"] / len(up)
    breakdown = dict(
        prior_error=base - float(up.mean()), probability_shift=mean - base, threshold=calls - mean
    )
    discriminant = gap[up].mean() - gap[~up].mean()
    differences = parts[up].mean(0) - parts[~up].mean(0)
    for start, stop in ((2, 7), (7, len(NAMES))):
        need(
            abs(sum(breakdown.values()) - raw["up_bias"]) < 1e-12
            and abs(differences[:2].sum() + differences[start:stop].sum() - discriminant) < 2e-5,
            "PARTS_IDENTITY",
        )
    return dict(
        raw=raw,
        without_direct_global=new,
        call_bias_parts=breakdown,
        switched_up=int(((gap <= 0) & (other > 0)).sum()),
        switched_from_up=int(((gap > 0) & (other <= 0)).sum()),
        mean_gap=float(gap.mean()),
        gap_separation=float(discriminant),
        terms={
            k: dict(mean=float(v.mean()), std=float(v.std()), up_minus_down=float(diff))
            for k, v, diff in zip(NAMES, parts.T, differences, strict=True)
        },
    )


def compare(gap, up, parts, week, draws):
    page = describe(gap, up, parts)
    alt = gap - parts[:, NAMES.index("global")]
    keys = ("raw", "without_direct_global")
    weights = np.vstack([np.ones(draws.shape[1]), draws])
    count = weights @ np.bincount(week, minlength=weights.shape[1])

    def mean(v):
        return (weights @ np.bincount(week, weights=v, minlength=weights.shape[1])) / count

    def estimates(g):
        return dict(
            abs_bias=np.abs(mean((g > 0).astype(float) - up)),
            brier=mean((blocks.prob(g) - up) ** 2),
            log_loss=mean(np.logaddexp(0.0, np.where(up, -g, g))),
            auc=blocks.weighted_auc(week, g, up, weights),
        )

    baseline, change = estimates(gap), estimates(alt)
    intervals = {}
    for k in baseline:
        delta = change[k] - baseline[k]
        for name, est in zip(keys, (baseline, change), strict=True):
            r = page[name]
            need(
                abs(est[k][0] - (abs(r["up_bias"]) if k == "abs_bias" else r[k])) < 1e-11,
                "PARTS_PAIRED_POINT",
            )
        ci = blocks.summary(delta[0], delta[1:], test=False)
        if ci is not None:
            ci["lower95"] = float(np.quantile(delta[1:], 0.05))
        intervals[k] = ci
    page["support"] = {k: blocks.counts(g, up, week) for k, g in zip(keys, (gap, alt), strict=True)}
    page["difference"] = intervals
    return page


def decision(pages):
    reasons = []
    for window in (*map(str, YEARS), "pooled"):
        for owner in OWNERS:
            page = pages[window][owner]
            label = window + "_" + owner
            if not all(page["support"][k]["supported"] for k in ("raw", "without_direct_global")):
                reasons.append(label + "_support")
            for k in ("abs_bias", "brier", "log_loss", "auc"):
                ci = page["difference"][k]
                if ci is None or (ci["point"] < 0 if k == "auc" else ci["point"] > 0):
                    reasons.append(label + "_" + k)
                if label == "2024_recent" and (
                    ci is None or (ci["lower95"] < 0 if k == "auc" else ci["upper95"] >= 0)
                ):
                    reasons.append(label + "_" + k + "_bound")
    return dict(status="FAIL" if reasons else "SUPPORTED_SENSITIVITY_ONLY", stops=reasons)


def check_result(out, p):
    pages = out["pages"]
    need(
        p["protocol"] == protocol()
        and p["years"] == list(YEARS)
        and p["maximum_native_forwards"] == out["native_forwards"] == CALLS == 1664
        and set(out["outputs"]) == set(FILES)
        and len(out["months"]) == 36
        and all(pages["pooled"][owner]["raw"]["n"] == 203026 for owner in OWNERS)
        and out["decision"] == decision(pages)
        and out["model_weights_unchanged"]
        and out["predictions_identical"]
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "gradient_calls",
                "training_authorized",
                "dev_scored",
                "test_data_used",
                "selection",
                "scaling_authorized",
                "independent_confirmation",
                "economic_edge_proven",
            )
        ),
        "PARTS_RESULT",
    )
    for year, file in zip(YEARS, FILES, strict=True):
        key = str(year)
        old = read(p["folds"][key]["result"])["table"]
        need(
            set(out["outputs"][file]["array_headers"]) == set(KEYS)
            and len(out["tails"][key]) == 5
            and len(old["months"]) == 12,
            "PARTS_COVERAGE",
        )
        for owner in OWNERS:
            need(
                max(out["errors"][key][owner]) < 1e-5
                and pages[key][owner]["raw"] == old["overall"]["direction"][owner]
                and all(
                    out["months"][m][owner]["raw"] == r["direction"][owner]
                    for m, r in old["months"].items()
                ),
                "PARTS_REPLAY",
            )
    return True


@torch.no_grad()
def measure(p, guard):
    need(
        p["protocol"] == protocol()
        and p["output_names"] == list(FILES)
        and p["years"] == list(YEARS)
        and p["expected_boot"] == h.current_live_boot(),
        "PARTS_SCOPE",
    )
    a.reset()
    provider = scored.check.load_provider(p, "archive", guard)
    models, axes, tails = {}, {}, {}
    for year in YEARS:
        key = str(year)
        fold = read(p["folds"][key]["plan"])
        rows, issue = scored.check.axis_rows(p["axes"][key], year, provider, False)
        need(pair.init.decade.year_axis(key, rows, issue) == p["axes"][key], "PARTS_CLOCK")
        tails[key] = scored.check.check_tails(provider, rows, issue)
        axes[key] = rows, issue, a.clock(issue)
        for owner in OWNERS:
            models[key, owner] = pair.restore(fold, guard, provider, owner)

    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    checks, arrays, errors = {}, {}, {}
    calls = 0
    for key, (rows, issue, clock) in axes.items():
        arrays[key] = dict(issue=issue, rows=rows)
        errors[key] = {}
        for owner in OWNERS:
            model, before, prior = models.pop((key, owner))
            result, parts, err, n = replay(model.to(device), provider, rows, issue, clock, prior)
            a.bookend(model, before)
            del model, before
            calls += n
            checks[key, owner] = result
            arrays[key][owner] = parts
            errors[key][owner] = err
            print("replayed", key, owner, n, flush=True)

    withheld = {v["file"] for v in p["folds"].values()}
    need(
        calls == CALLS
        and not models
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for k, v in p["inputs"].items() if k not in withheld},
        "PARTS_BEFORE_OUTCOMES",
    )

    pages, months, outputs = {}, {}, {}
    pooled, samples, offset = [], [], 0
    random = np.random.default_rng(blocks.SEED)
    for year, file in zip(YEARS, FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        old = a.load_named(p["inputs"][entry["file"]], guard, pair.KEYS)
        rows, issue, clock = axes[key]
        need(
            np.array_equal(rows, old["rows"])
            and np.array_equal(issue, old["issue"])
            and np.array_equal((clock[:, 0] & clock[:, scored.AT]).numpy(), old["issued"])
            and scored.tables(old, year) == read(entry["result"])["table"],
            "PARTS_PAIRED",
        )
        data = {k: np.ascontiguousarray(arrays[key][k]) for k in KEYS}
        for owner in OWNERS:
            confirm(old, data[owner], checks.pop((key, owner)), owner)
        item = a.save(p, file, data)
        back = a.load_named(item["arrays"], guard, KEYS)
        need(w.digest(data) == w.digest(back), "PARTS_READBACK")
        outputs[file] = item
        valid = old["side"] > 0
        target = old["side"] == 1
        ids = (issue + 3 * pair.init.decade.DAY) // blocks.WEEK
        ids = ids - ids[0]
        n = int(ids[-1]) + 1
        draws = blocks.draws(n, random)
        samples.append(draws)
        pages[key] = {
            k: compare(old[k][valid], target[valid], back[k][valid], ids[valid], draws) for k in OWNERS
        }
        pooled.append(
            dict(
                up=target[valid],
                week=ids[valid] + offset,
                **{k: old[k][valid] for k in OWNERS},
                **{k + "_parts": back[k][valid] for k in OWNERS},
            )
        )
        offset += n
        for m, sl in w._issue_months(issue, year).items():
            use = valid[sl]
            months[m] = {k: describe(old[k][sl][use], target[sl][use], back[k][sl][use]) for k in OWNERS}
    joint = {k: np.concatenate([x[k] for x in pooled]) for k in pooled[0]}
    weights = np.column_stack(samples)
    pages["pooled"] = {
        k: compare(joint[k], joint["up"], joint[k + "_parts"], joint["week"], weights) for k in OWNERS
    }
    out = dict(
        pages=pages,
        months=months,
        outputs=outputs,
        errors=errors,
        tails=tails,
        decision=decision(pages),
        model_weights_unchanged=True,
        predictions_identical=True,
        native_forwards=calls,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
