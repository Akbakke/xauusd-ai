"""Native INITIAL for the strictly earlier 2015 start paired with 2022_recent."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_prefix_initial_v1 as recent

h, diag, need, read, ref = recent.h, recent.diag, recent.need, recent.read, recent.ref
prefix, init, ten, a, w, cuda = recent.prefix, recent.init, recent.ten, recent.a, recent.w, recent.cuda
NAME = "M5_FIRST_PASSAGE_POST_HIT_H22_INITIAL_20261221_001"
PARENT_NAME = ten.boot.F22PC
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="b43bf8541f92e2596dc938dd9125e05c193db52900a144186a4579ab680daaf5",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
KEY, CUT, STEPS, ROWS = "2022_history", 2022, 1939, 495693
YEARS = tuple(range(2015, CUT))


def protocol():
    return dict(
        subject=KEY,
        seed=init.base.SEED,
        gate=ten.evaluation(),
        scope="One zero-update forward per batch. All 495693 mature TRAIN issues before 2022 with 2015 start. Same learned parameter and RNG start as 2022_recent. Own causal normalization and priors.",
        checks="Reconcile all loss counts and support with the complete earlier years and purged 2021 control. Evaluate three initial losses at actual cutoff. Verify gradients at both ends of every year, all annual tails, weights and RNG.",
        limitation="No fit, held-year forecasts, DEV, TEST, threshold change, trading, selection or escalation.",
    )


def check_start(starts, axis, schedule, control):
    start, base = starts[KEY], starts[recent.KEY]
    pop = start["population"]
    visits = prefix.visits(schedule)
    need(
        start["parameters_sha256"] == base["parameters_sha256"]
        and start["rng_sha256"] == base["rng_sha256"]
        and start["output"]["arrays"] != base["output"]["arrays"]
        and pop["cutoff_ns"] == base["population"]["cutoff_ns"] == init.warm.cut_ns(CUT)
        and pop["issue_rows"] == pop["context_rows"] == axis["rows"] == ROWS
        and pop["local_rows"] == ROWS + init.decade.features.MODEL_NATIVE_SEQ_LEN - 1
        and pop["selected_issue_ns_sha256"] == axis["issue_ns_sha256"]
        and pop["selected_source_rows_sha256"] == axis["source_rows_sha256"]
        and pop["last_issue_ns"] == base["population"]["last_issue_ns"] == axis["last_issue_ns"]
        and axis["last_issue_ns"] + init.decade.DAY
        == axis["last_target_maturity_ns"]
        < pop["cutoff_ns"]
        and [x["year"] for x in schedule] == list(YEARS)
        and schedule[-1:] == control
        and sum(v[-1] for v in visits) == ROWS
        and len(visits) == STEPS
        and visits[-1] == [STEPS, 1, 2021, 275, 190],
        "H22_START",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    ev = goal["evidence"]
    parent = prefix.s.check.closed(policy, PARENT_NAME, PARENT)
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
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and parent["result"] == program["decade"]["f22pc_evidence"] == ev["post_hit_f22pc"]["result"],
        "H22_SOURCE",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    control = ev["post_hit_prefix_initial"]
    base = read(control["plan"], recent.PLAN)
    initial = read(control["result"], recent.ROOT / "RESULT.json")
    prev = read(base["parent_plan"], prefix.PLAN)
    cold = read(prev["restore_plan"], init.cold.PLAN)
    starts = read(prev["starts"])["starts"]
    schedule = prev["schedule"][KEY]
    axis = prev["chronology"][str(CUT)]["history"]
    check_start(starts, axis, schedule, base["schedule"])
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    need(
        control["result"] == program["decade"]["prefix_initial_evidence"]
        and initial["plan"] == control["plan"]
        and base["protocol"] == recent.protocol()
        and recent.check_result(initial, base)
        and base["parent_result"] == program["decade"]["prefix_evidence"]
        and prev["protocol"] == prefix.protocol()
        and prev["starts"] == ev["post_hit_starts"]["result"] == base["starts"]
        and prev["label_result"] == ev["post_hit_labels"]["result"] == base["label_result"]
        and base["factory"] == cold["factory"]
        and base["snapshot"] == cold["snapshot"] == prev["snapshot"]
        and cold["schedule"][KEY] == schedule == init.cold.batches(prev["axes"], axis)
        and live["source_commit"] == head
        and all(live[k] == base["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
        and base["cublas_workspace_config"] == ":4096:8"
        and base["execution"]["guard_limits"] == cuda.GUARD_LIMITS,
        "H22_CONTROL",
    )
    labels = read(prev["label_result"])["years"]
    inputs = {k: cold["inputs"][k] for k in ("archive", KEY, *map(str, YEARS))}
    need(
        inputs["archive"] == base["inputs"]["archive"] == read(base["snapshot"])["archive"]
        and inputs[KEY] == starts[KEY]["output"]["arrays"]
        and all(inputs[k] == labels[k]["output"]["arrays"] for k in map(str, YEARS))
        and inputs["2021"] == base["inputs"]["2021"]
        and prev["initial"] == ev["post_hit_ten_initial"]["result"],
        "H22_INPUT",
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
        evidence=[
            ref(RUNTIME),
            control["plan"],
            control["result"],
            base["parent_plan"],
            prev["initial"],
            prev["restore_plan"],
            prev["starts"],
            prev["label_result"],
            prev["snapshot"],
        ],
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        execution=base["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        years=list(YEARS),
        schedule=schedule,
        snapshot=prev["snapshot"],
        factory=cold["factory"],
        initial_sha256=starts[KEY]["initial_sha256"],
        label_result=prev["label_result"],
        starts=prev["starts"],
        axes={str(y): prev["axes"][str(y)] for y in YEARS},
        chronology={str(CUT): {"history": axis}},
        support_source=prev["initial"],
        recent_initial=control["result"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=STEPS,
        selection=False,
    )


def baseline(p):
    # Never take the full December tensors for the last year.
    labels = read(p["label_result"])["years"]
    old = read(p["support_source"])["years"]
    matched = read(p["recent_initial"])
    records = {str(y): labels[str(y)] for y in YEARS[:-1]}
    records["2021"] = matched["totals"]
    support = {str(y): old[str(y)]["support"] for y in YEARS[:-1]}
    support["2021"] = matched["years"]["2021"]["support"]
    axis = p["chronology"][str(CUT)]["history"]
    start = read(p["starts"])["starts"][KEY]

    return reference_losses(records, support, axis, start, p["schedule"], CUT)


def reference_losses(records, support, axis, start, schedule, cut):
    need(set(records) == set(support) == {str(x["year"]) for x in schedule}, "INITIAL_SUPPORT_YEARS")

    def total(k):
        return torch.as_tensor(np.sum([r[k] for r in records.values()], axis=0, dtype=np.int64))

    upper = init.warm.cut_ns(cut)
    refs, _, _ = init.task.references(
        total("counts"),
        total("exposures"),
        total("events"),
        last_maturity_ns=axis["last_target_maturity_ns"],
        first_issue_ns=upper,
    )
    need(
        total("first_risk").tolist() == start["first_risk"]
        and w.digest({k: v.numpy() for k, v in refs.items()}) == start["reference_sha256"],
        "H22_PRIORS",
    )
    for item in schedule:
        k = str(item["year"])
        need(
            len(support[k]) == item["batches"]
            and np.sum(support[k], axis=0).tolist()
            == [int(np.sum(records[k][f])) for f in ("first_risk", "exposures", "counts")],
            "H22_SUPPORT",
        )
    return support, init.expected(records, {str(cut): axis}, first_issue_ns=upper)


def partition(p, guard, item, provider):
    y = item["year"]
    data = init.partition(p, guard, y, read(p["label_result"])["years"][str(y)], provider)
    return prefix.partition(data, item, provider, CUT)


def check_result(out, p):
    reports = out["years"]
    need(
        set(reports) == set(map(str, YEARS))
        and out["full_train_forward"]
        and out["model_weights_unchanged"]
        and out["initial_sha256"] == p["initial_sha256"]
        and sum(r["rows"] for r in reports.values()) == ROWS
        and sum(r["batches"] for r in reports.values())
        == out["native_forwards"]
        == p["maximum_native_forwards"]
        == STEPS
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
        "H22_COMPLETE",
    )
    support, expected = baseline(p)
    for item in p["schedule"]:
        k = str(item["year"])
        need(reports[k]["support"] == support[k], "H22_BATCH")
        init.check_year(reports[k], item, expected[k])
    return True


def measure(p, guard):
    support, expected = baseline(p)
    provider, model = recent.build(p, guard, key=KEY)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    reports = {}
    for item in p["schedule"]:
        k = str(item["year"])
        row = reports[k] = init.evaluate(model, provider, *partition(p, guard, item, provider))
        need(row["support"] == support[k], "H22_SUPPORT_DRIFT")
        init.check_year(row, item, expected[k])
        print("H22_INITIAL", k, row["rows"], row["batches"], flush=True)
    need(
        w.digest(a.state_arrays(model)) == p["initial_sha256"]
        and all(v.grad is None for v in model.parameters())
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "H22_FROZEN",
    )
    out = dict(
        years=reports,
        initial_sha256=p["initial_sha256"],
        model_weights_unchanged=True,
        full_train_forward=True,
        native_forwards=sum(r["batches"] for r in reports.values()),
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
