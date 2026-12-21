"""Full 2021 sequence INITIAL with 24-hour purge before January 2022."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_prefix_v1 as prefix

h, diag, need, read, ref = prefix.h, prefix.diag, prefix.need, prefix.read, prefix.ref
init, ten, a = prefix.init, prefix.ten, prefix.a
cuda, task, w = init.cuda, init.task, init.w
NAME = "M5_FIRST_PASSAGE_POST_HIT_PREFIX_INITIAL_20261221_001"
PARENT_NAME = prefix.NAME
PARENT = dict(
    path=str(prefix.ROOT / "TERMINAL.json"),
    sha256="772de3c7468a8544d328e4bbb37b4f37f95c5221308a3069c9b58c9834909f16",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
CUT, KEY = 2022, "2022_recent"
STEPS, ROWS = 276, 70590


def protocol():
    return dict(
        subject=KEY,
        seed=init.base.SEED,
        function=task.path.FUNCTION,
        scope="One forward through all 70590 strictly mature TRAIN issues of 2021. Trim labels, feature indices and calendar at the same exclusive cutoff. No 2022 evaluation.",
        verify="Compare all 276 batches against the bound support and zero residual priors. Independently count all three losses on this prefix. Check readout gradients on both ends including 190-row tail, unchanged parameters and RNG.",
        limitation="No optimizer, held-year forecasts, threshold fit, DEV, TEST, selection or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = prefix.s.check.closed(policy, PARENT_NAME, PARENT)
    prev = read(parent["plan"], prefix.PLAN)
    result = read(parent["result"])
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
        and parent["result"]
        == program["decade"]["prefix_evidence"]
        == goal["evidence"]["post_hit_prefix"]["result"]
        and prev["protocol"] == prefix.protocol()
        and result["plan"] == parent["plan"]
        and not result["confidence_fitted"],
        "PREFIX_INITIAL_SOURCES",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    ten_entry = goal["evidence"]["post_hit_ten_initial"]
    old = read(ten_entry["plan"], init.PLAN)
    cold = read(prev["restore_plan"], init.cold.PLAN)
    start = read(prev["starts"])["starts"][KEY]
    schedule = prev["schedule"][KEY]
    axis = prev["chronology"][str(CUT)]["recent"]
    inputs = {k: cold["inputs"][k] for k in ("archive", KEY, "2021")}
    need(
        head == live["source_commit"]
        and all(live[k] == old["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
        and old["cublas_workspace_config"] == ":4096:8"
        and old["snapshot"] == cold["snapshot"] == prev["snapshot"]
        and cold["schedule"][KEY] == schedule == init.cold.batches(prev["axes"], axis)
        and len(schedule) == 1
        and prefix.visits(schedule)[-1] == [STEPS, 1, 2021, 275, 190]
        and start["population"]["issue_rows"] == axis["rows"] == schedule[0]["rows"] == ROWS
        and start["population"]["cutoff_ns"] == init.warm.cut_ns(CUT) > axis["last_target_maturity_ns"]
        and result["locks"][str(CUT)]["fit_rows"] == ROWS
        and inputs[KEY] == start["output"]["arrays"]
        and all(inputs[k] == prev["inputs"][k] for k in ("archive", "2021")),
        "PREFIX_INITIAL_INPUTS",
    )
    expected = read(prev["initial"])["years"]["2021"]["support"][: STEPS - 1] + [
        result["checks"]["2021"]["last_train_support"]
    ]
    need(len(expected) == STEPS and all(min(v) > 0 for v in expected), "PREFIX_INITIAL_SUPPORT")
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            ref(RUNTIME),
            ten_entry["plan"],
            prev["initial"],
            prev["restore_plan"],
            prev["starts"],
            prev["label_result"],
            prev["snapshot"],
        ],
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        execution=old["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        years=[2021],
        schedule=schedule,
        support=expected,
        snapshot=prev["snapshot"],
        factory=cold["factory"],
        initial_sha256=start["initial_sha256"],
        label_result=prev["label_result"],
        starts=prev["starts"],
        axes={"2021": prev["axes"]["2021"]},
        chronology={str(CUT): {"recent": axis}},
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=STEPS,
        selection=False,
    )


def build(p, guard, *, key=KEY):
    a.reset()
    provider = prefix.s.check.load_provider(p, "archive", guard)
    start = read(p["starts"])["starts"][key]
    model, before = init.cold.restore(p, key, start, guard, provider)
    need(
        w.digest(before) == p["initial_sha256"]
        and not torch.cuda.is_initialized()
        and not model.training,
        "PREFIX_INITIAL_CPU",
    )
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    model.to(device)
    a.bookend(model, before)
    return provider, model


def training_data(p, guard, provider):
    record = read(p["label_result"])["years"]["2021"]
    annual = init.partition(p, guard, 2021, record, provider)
    rows, y, clock = prefix.partition(annual, p["schedule"][0], provider, CUT)
    axis = p["chronology"][str(CUT)]["recent"]
    need(
        init.decade.digest(rows) == axis["source_rows_sha256"]
        and init.decade.digest(provider.issue_ns[rows]) == axis["issue_ns_sha256"]
        and len(rows) == ROWS
        and len(clock) == len(rows),
        "PREFIX_INITIAL_DIGEST",
    )
    return rows, y, clock


def counts_for_prefix(issues, y, clock, start, axis):
    data = {k: t.numpy() for k, t in zip(init.warm.labels.FIELDS, y, strict=True)}
    data.update(issue_ns=issues, clock=clock.numpy())
    stats = init.warm.support(data, len(issues))
    references, _, _ = task.references(
        stats["counts"],
        stats["exposures"],
        stats["events"],
        last_maturity_ns=axis["last_target_maturity_ns"],
        first_issue_ns=init.warm.cut_ns(CUT),
    )
    need(
        w.digest({k: t.numpy() for k, t in references.items()}) == start["reference_sha256"]
        and stats["first_risk"].tolist() == start["first_risk"],
        "PREFIX_INITIAL_PRIORS",
    )
    return {k: t.tolist() for k, t in stats.items()}


def check_result(out, p):
    start = read(p["starts"])["starts"][KEY]
    r = out["years"]["2021"]
    counts = out["totals"]
    axis = p["chronology"][str(CUT)]["recent"]
    ref_values, _, _ = task.references(
        *(torch.tensor(counts[k], dtype=torch.long) for k in ("counts", "exposures", "events")),
        last_maturity_ns=axis["last_target_maturity_ns"],
        first_issue_ns=init.warm.cut_ns(CUT),
    )
    need(
        w.digest({k: t.numpy() for k, t in ref_values.items()}) == start["reference_sha256"]
        and counts["first_risk"] == start["first_risk"]
        and r["support"] == p["support"],
        "PREFIX_INITIAL_COUNTS",
    )
    observed = np.sum(r["support"], axis=0)
    need(
        observed.tolist() == [int(np.sum(counts[k])) for k in ("first_risk", "exposures", "counts")],
        "PREFIX_INITIAL_EVENTS",
    )
    want = init.expected({"2021": counts}, {"2021": axis}, first_issue_ns=init.warm.cut_ns(CUT))["2021"]
    init.check_year(r, p["schedule"][0], want)
    need(
        set(out["years"]) == {"2021"}
        and out["model_weights_unchanged"]
        and out["full_train_forward"]
        and out["initial_sha256"] == p["initial_sha256"]
        and out["native_forwards"] == r["batches"] == STEPS
        and r["rows"] == ROWS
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
        "PREFIX_INITIAL_COMPLETE",
    )
    return True


def measure(p, guard):
    provider, model = build(p, guard)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    rows, y, clock = training_data(p, guard, provider)
    start = read(p["starts"])["starts"][KEY]
    counts = counts_for_prefix(
        provider.issue_ns[rows], y, clock, start, p["chronology"][str(CUT)]["recent"]
    )
    r = init.evaluate(model, provider, rows, y, clock)
    need(
        w.digest(a.state_arrays(model)) == p["initial_sha256"]
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and all(v.grad is None for v in model.parameters()),
        "PREFIX_INITIAL_FROZEN",
    )
    out = dict(
        years={"2021": r},
        totals=counts,
        initial_sha256=p["initial_sha256"],
        model_weights_unchanged=True,
        full_train_forward=True,
        native_forwards=r["batches"],
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
