"""Paired zero-update baselines for whole mature TRAIN years before the next fold."""

import torch
from gx1.audit import native_m5_post_hit_h22_initial_v1 as earlier
from gx1.audit import native_m5_post_hit_paired22_v1 as previous

h, diag, need, read, ref = (
    earlier.h,
    earlier.diag,
    earlier.need,
    earlier.read,
    earlier.ref,
)
prefix, init, ten, a, w, cuda = (
    earlier.prefix,
    earlier.init,
    earlier.ten,
    earlier.a,
    earlier.w,
    earlier.cuda,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_F23_INITIAL_20261222_001"
PARENT_NAME = previous.NAME
PARENT = dict(
    path=str(previous.ROOT / "TERMINAL.json"),
    sha256="4715febb6d3c487f86ea27c80700768377cda5e4ff935a3a38e87338b61c5125",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
CUT = 2023
KEYS = ("2023_recent", "2023_history")
ROWS = (141736, 566839)
STEPS = (554, 2217)


def protocol():
    return dict(
        subject=list(KEYS),
        rows=list(ROWS),
        batches=list(STEPS),
        seed=init.base.SEED,
        gate=ten.evaluation(),
        scope="Two unchanged sequence starts and no optimizer. Compare on their own mature TRAIN history before January 2023. Reuse annual support only for complete years. No 2023 targets.",
        checks="Same trainable weights and RNG, own causal normalization and priors. Match all row and clock hashes and three zero-residual losses per year. Check all tails and gradients at both ends. No change to model or RNG.",
        limitation="No training, forecasts for the held year, selection, scale, DEV, TEST or economic inference.",
    )


def contract(holdout):
    if holdout == CUT:
        return KEYS, ROWS, STEPS
    need(holdout == 2024, "PAIR_INITIAL_CUTOFF")
    return ("2024_recent", "2024_history"), (212420, 637523), (831, 2494)


def check_pair(starts, schedules, chronology, axes, holdout=CUT):
    keys, counts, batches = contract(holdout)
    cut = init.warm.cut_ns(holdout)
    first, other = (starts[k] for k in keys)
    v = chronology["validation"]
    need(
        first["parameters_sha256"] == other["parameters_sha256"]
        and first["rng_sha256"] == other["rng_sha256"]
        and first["reference_sha256"] != other["reference_sha256"]
        and first["output"]["arrays"] != other["output"]["arrays"]
        and v["first_issue_ns"] >= cut
        and schedules[keys[1]][-len(schedules[keys[0]]) :] == schedules[keys[0]],
        "PAIR_INITIAL_COMMON",
    )
    for key, n, steps, start_year in zip(
        keys, counts, batches, (2021, 2015), strict=True
    ):
        axis = chronology[key.split("_")[1]]
        batch = schedules[key]
        order = prefix.visits(batch)
        pop = starts[key]["population"]
        need(
            [x["year"] for x in batch] == list(range(start_year, holdout))
            and len(order) == steps
            and sum(t[-1] for t in order) == n
            and batch[0]["first"] == axis["first_source_row"]
            and batch[-1]["stop"]
            == axis["last_source_row"] + 1
            == v["first_source_row"]
            and axis["excluded_tail"] == 0
            and pop["cutoff_ns"] == cut
            and pop["issue_rows"] == pop["context_rows"] == axis["rows"] == n
            and pop["local_rows"] == n + init.decade.features.MODEL_NATIVE_SEQ_LEN - 1
            and pop["selected_issue_ns_sha256"] == axis["issue_ns_sha256"]
            and pop["selected_source_rows_sha256"] == axis["source_rows_sha256"]
            and pop["first_issue_ns"] == axis["first_issue_ns"]
            and pop["last_issue_ns"] == axis["last_issue_ns"]
            and axis["last_issue_ns"] + init.decade.DAY
            == axis["last_target_maturity_ns"]
            < cut,
            "PAIR_INITIAL_CLOCK",
        )
        for item in batch:
            year = axes[str(item["year"])]
            need(
                year["rows"] == item["rows"]
                and year["first_source_row"] == item["first"]
                and year["last_source_row"] + 1 == item["stop"]
                and year["last_issue_ns"] + init.decade.DAY
                == year["last_target_maturity_ns"]
                < cut,
                "PAIR_INITIAL_YEAR",
            )
        need(
            axis["last_issue_ns"] == axes[str(holdout - 1)]["last_issue_ns"],
            "PAIR_INITIAL_EDGE",
        )


def plan():
    return build_plan(CUT, NAME, PARENT_NAME, PARENT, protocol())


def build_plan(holdout, stage, parent_name, terminal, spec):
    keys, counts, batches = contract(holdout)
    prior_key = "paired22" if holdout == CUT else "paired23"
    qualification = ten.run.side(stage, "SOURCE_QUALIFICATION")
    runtime = ten.run.side(stage, "RUNTIME")
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(qualification))
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    ev = goal["evidence"]
    parent = prefix.s.check.closed(p, parent_name, terminal)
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
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and parent["result"]
        == program["decade"][prior_key + "_evidence"]
        == ev["post_hit_" + prior_key]["result"],
        "PAIR_INITIAL_PARENT",
    )
    diag.context.archive_verified(
        parent["final_archive"], parent["plan"], "FINAL", name=parent_name
    )
    origin = ev["post_hit_prefix"]
    base = read(origin["plan"], prefix.PLAN)
    locked = read(origin["result"])
    cold = read(base["restore_plan"], init.cold.PLAN)
    prior = read(ev["post_hit_ten_initial"]["plan"], init.PLAN)
    starts = read(base["starts"])["starts"]
    labels = read(base["label_result"])
    live = read(ref(runtime))
    cuda.core.future_cuda_require_runtime(live)
    split = program["regime_robustness"]["train_prefix_reconciliation"]
    schedule = prefix.schedules(cold, starts, split["folds"])
    scope = base["chronology"][str(holdout)]
    check_pair(starts, schedule, scope, base["axes"], holdout)
    need(
        locked["plan"] == origin["plan"]
        and origin["result"] == program["decade"]["prefix_evidence"]
        and not locked["confidence_fitted"]
        and locked["locks"][str(holdout)]["fit_rows"] == counts[0]
        and base["protocol"] == prefix.protocol()
        and schedule == base["schedule"]
        and base["axes"] == cold["axes"]
        and base["chronology"] == cold["chronology"] == labels["chronology"]
        and base["label_result"]
        == ev["post_hit_labels"]["result"]
        == split["labels"]
        == prior["label_result"]
        and base["starts"]
        == ev["post_hit_starts"]["result"]
        == split["starts"]
        == prior["starts"]
        and base["initial"]
        == ev["post_hit_ten_initial"]["result"]
        == program["decade"]["initial_evidence"]
        and prior["factory"] == cold["factory"]
        and prior["snapshot"] == base["snapshot"] == cold["snapshot"]
        and live["source_commit"] == head
        and all(
            live[k] == prior["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prior["cublas_workspace_config"] == ":4096:8"
        and prior["execution"]["guard_limits"] == cuda.GUARD_LIMITS,
        "PAIR_INITIAL_SCOPE",
    )
    years = list(range(2015, holdout))
    files = {k: cold["inputs"][k] for k in ("archive", *keys, *map(str, years))}
    need(
        files["archive"] == read(base["snapshot"])["archive"]
        and all(files[k] == starts[k]["output"]["arrays"] for k in keys)
        and all(
            files[k] == labels["years"][k]["output"]["arrays"] == prior["inputs"][k]
            for k in map(str, years)
        ),
        "PAIR_INITIAL_FILES",
    )
    return dict(
        name=stage,
        source_commit=head,
        qualification=ref(qualification),
        protocol=spec,
        parent_terminal=terminal,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            ref(runtime),
            origin["plan"],
            origin["result"],
            base["restore_plan"],
            base["initial"],
            ev["post_hit_ten_initial"]["plan"],
            base["starts"],
            base["snapshot"],
            base["label_result"],
        ],
        metadata=dict(runtime=live),
        runtime=ref(runtime),
        execution=prior["execution"],
        cublas_workspace_config=":4096:8",
        inputs=files,
        output_root=str(h.EVIDENCE / stage),
        output_names=[],
        years=years,
        schedules={k: schedule[k] for k in keys},
        snapshot=base["snapshot"],
        factory=cold["factory"],
        starts=base["starts"],
        label_result=base["label_result"],
        initial_sha256={k: starts[k]["initial_sha256"] for k in keys},
        support_source=base["initial"],
        axes={k: base["axes"][k] for k in map(str, years)},
        chronology={str(holdout): scope},
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=sum(batches),
        selection=False,
    )


def baselines(p, holdout=CUT):
    keys, _, _ = contract(holdout)
    labels = read(p["label_result"])["years"]
    controls = read(p["support_source"])["years"]
    starts = read(p["starts"])["starts"]
    cut = p["chronology"][str(holdout)]
    check_pair(starts, p["schedules"], cut, p["axes"], holdout)
    result = {}
    for key in keys:
        schedule = p["schedules"][key]
        axis = cut[key.split("_")[1]]
        years = [str(x["year"]) for x in schedule]
        # Only support is independent of the model in the original ten-year measurement.
        result[key] = earlier.reference_losses(
            {y: labels[y] for y in years},
            {y: controls[y]["support"] for y in years},
            axis,
            starts[key],
            schedule,
            holdout,
        )
    return result


def check_result(out, p, holdout=CUT):
    keys, _, batches = contract(holdout)
    need(
        p["years"] == list(range(2015, holdout))
        and set(p["schedules"]) == set(keys)
        and set(out["arms"]) == set(keys)
        and out["model_weights_unchanged"]
        and out["full_train_forward"]
        and out["initial_sha256"] == p["initial_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"] == sum(batches)
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "test_data_used",
                "dev_scored",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
                "selection",
            )
        ),
        "PAIR_INITIAL_COMPLETE",
    )
    checks = baselines(p, holdout)
    for key in keys:
        rows = out["arms"][key]["years"]
        support, expected = checks[key]
        need(set(rows) == set(expected), "PAIR_INITIAL_RESULTS")
        for item in p["schedules"][key]:
            y = str(item["year"])
            init.check_year(rows[y], item, expected[y])
            need(rows[y]["support"] == support[y], "PAIR_INITIAL_SUPPORT")
    return True


def measure(p, guard, holdout=CUT):
    keys, _, _ = contract(holdout)
    need(
        p["years"] == list(range(2015, holdout))
        and set(p["inputs"]) == {"archive", *keys, *map(str, p["years"])},
        "PAIR_INITIAL_INPUTS",
    )
    checks = baselines(p, holdout)
    provider = prefix.s.check.load_provider(p, "archive", guard)
    starts = read(p["starts"])["starts"]
    models = {}
    for key in keys:
        a.reset()
        model, before = init.cold.restore(p, key, starts[key], guard, provider)
        need(
            w.digest(before) == p["initial_sha256"][key]
            and not torch.cuda.is_initialized()
            and not model.training,
            "PAIR_INITIAL_CPU",
        )
        models[key] = model
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for key, model in models.items():
        model.to(device)
        need(
            w.digest(a.state_arrays(model)) == p["initial_sha256"][key],
            "PAIR_INITIAL_GPU",
        )
    records = read(p["label_result"])["years"]
    arms = {k: dict(years={}) for k in keys}
    for item in p["schedules"][keys[1]]:
        y = str(item["year"])
        data = prefix.partition(
            init.partition(p, guard, item["year"], records[y], provider),
            item,
            provider,
            holdout,
        )
        for key, model in models.items():
            support, expected = checks[key]
            if y not in expected:
                continue
            row = arms[key]["years"][y] = init.evaluate(model, provider, *data)
            init.check_year(row, item, expected[y])
            need(row["support"] == support[y], "PAIR_INITIAL_BATCH")
            print("FOLD_INITIAL", key, y, row["rows"], row["batches"], flush=True)
        del data
    need(
        all(
            w.digest(a.state_arrays(m)) == p["initial_sha256"][k]
            and all(v.grad is None for v in m.parameters())
            for k, m in models.items()
        )
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "PAIR_INITIAL_FROZEN",
    )
    out = dict(
        arms=arms,
        initial_sha256=p["initial_sha256"],
        full_train_forward=True,
        model_weights_unchanged=True,
        native_forwards=sum(
            row["batches"] for arm in arms.values() for row in arm["years"].values()
        ),
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p, holdout)
    return out
