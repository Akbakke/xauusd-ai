"""Full zero-update native sequence INITIAL for 2015-24."""

import hashlib
import math
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_epoch_v1 as epoch
from gx1.audit import native_m5_post_hit_run_v1 as initial
from gx1.audit import native_m5_post_hit_restore_v1 as cold

warm, decade, task, a, base = cold.warm, cold.decade, cold.task, cold.a, cold.base
h, diag, need, ref, read = cold.h, cold.diag, cold.need, cold.ref, cold.read
w, cuda = task.train, task.train.f.cuda
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_INITIAL_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
RUNTIME = h.EVIDENCE / (NAME + "_RUNTIME.json")
PARENT_NAME = cold.NAME
PARENT = dict(
    path=str(cold.ROOT / "TERMINAL.json"),
    sha256="514c2f4ce35e677e06a70b99b4f30000c55a895e040ae12c32d7c52366b518fd",
)
KEY = "2025_history"
STEPS = 2772


def protocol():
    return dict(
        function=task.path.FUNCTION,
        seed=base.SEED,
        initial=KEY,
        scope="One frozen forward per batch. Entire 2015-24 TRAIN population, 708466 ordered rows and 2772 batches. One native sequence model. All 288 leads, no sampling or outcome selection.",
        controls="Read the restored start and exact label partitions. Verify every batch has all three losses supported. At zero residual require exact prior logits, independent loss sums per year, readout gradients on both end batches, unchanged weights and random states.",
        limitation="A complete initial baseline enables comparison only. No optimizer, fit, DEV, TEST, selection, trading or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]
    done = ev["post_hit_restore"]
    t = read(PARENT)
    prev = read(t["plan"])
    prior = read(t["result"])
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"]
        == prev["first_comparison"]
        == goal["direction_program"]["first_comparison"]
        and goal["direction_program"]["decade"]["restore_evidence"] == t["result"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"],
        "TEN_INITIAL_QUALIFICATION",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == done["terminal"] == PARENT
        and t["plan"] == done["plan"] == lane["plan"]
        and t["result"] == lane["result"] == done["result"]
        and t["result"]["sha256"]
        == "0e6260d9476fb3705e13548cd2df35de3192a159333cb6fd50ea91623bdf47de"
        and lane["final_archive"] == done["final_archive"]
        and lane["final_archive"]["sha256"]
        == "f5797cb8c371635af5f4d2b7d4279408937f4941fed1b959b10f8d65a34e7a8b"
        and t["status"] == "COMPLETE"
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["remaining_invocations"]
        == t["exit_code"]
        == lane["remaining_invocations"]
        == 0
        and t["source_unchanged"]
        and not any(
            (
                t["relaunch_allowed"],
                t["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
            )
        ),
        "TEN_INITIAL_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )

    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    old = read(ev["post_hit_shift"]["plan"])
    starts = read(prev["parent_result"])
    warm.check_result(starts, read(prev["parent_plan"]))
    start = starts["starts"][KEY]
    label_ref = read(prev["parent_plan"])["parent_result"]
    labels = read(label_ref)
    need(
        head == live["source_commit"]
        and all(
            live[k] == old["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and old["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and old["cublas_workspace_config"] == ":4096:8"
        and prior["starts"][KEY]["initial_sha256"] == start["initial_sha256"]
        and all(v["matched"] for v in prior["starts"].values())
        and not any(
            prior[k] for k in ("optimizer_updates", "test_data_used", "dev_scored")
        )
        and start["population"]["issue_rows"] == decade.ROWS
        and labels["batches_per_epoch"] == STEPS
        and label_ref == ev["post_hit_labels"]["result"],
        "TEN_INITIAL_START",
    )
    inputs = {k: prev["inputs"][k] for k in ("archive", KEY, *map(str, decade.YEARS))}
    need(
        len(inputs) == 12
        and all(h.typed(x).suffix == ".npz" for x in inputs.values())
        and all(
            labels["years"][str(y)]["output"]["arrays"] == inputs[str(y)]
            for y in decade.YEARS
        )
        and start["output"]["arrays"] == inputs[KEY]
        and read(prev["snapshot"])["archive"] == inputs["archive"],
        "TEN_INITIAL_INPUTS",
    )
    schedule = cold.batches(prev["axes"], prev["chronology"]["2025"]["history"])
    need(
        schedule == prev["schedule"][KEY]
        and sum(x["batches"] for x in schedule) == STEPS
        and sum(x["rows"] for x in schedule) == decade.ROWS,
        "TEN_INITIAL_STEPS",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        first_comparison=q["first_comparison"],
        parent_plan=t["plan"],
        parent_terminal=PARENT,
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        evidence=[
            ref(RUNTIME),
            ev["post_hit_shift"]["plan"],
            prev["parent_plan"],
            prev["parent_result"],
            prev["snapshot"],
            label_ref,
        ],
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        execution=old["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        snapshot=prev["snapshot"],
        chronology=prev["chronology"],
        axes=prev["axes"],
        years=list(decade.YEARS),
        schedule=schedule,
        starts=prev["parent_result"],
        label_result=label_ref,
        initial_sha256=start["initial_sha256"],
        factory=prev["factory"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=STEPS,
        selection=False,
    )


def build(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    start = read(p["starts"])["starts"][KEY]
    model, before = cold.restore(p, KEY, start, guard, provider)
    need(
        w.digest(before) == p["initial_sha256"]
        and not torch.cuda.is_initialized()
        and not model.training,
        "TEN_INITIAL_CPU",
    )
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    model.to(device)
    a.bookend(model, before)
    return provider, model


def partition(p, guard, year, record, provider):
    data = a.load_named(p["inputs"][str(year)], guard, warm.KEYS)
    targets = tuple(torch.from_numpy(data[k]) for k in warm.labels.FIELDS)
    clock = torch.from_numpy(data["clock"])
    rows = data["source_rows"]
    need(
        np.array_equal(provider.issue_ns[rows], data["issue_ns"])
        and np.all(provider.input_ready[rows])
        and decade.year_axis(str(year), rows, data["issue_ns"]) == p["axes"][str(year)]
        and torch.equal(a.clock(data["issue_ns"]), clock)
        and task.target_digest(data, clock, targets) == record["label_sha256"],
        "TEN_INITIAL_TARGETS",
    )
    return rows, targets, clock


def expected(records, axes, *, first_issue_ns=decade.END):
    def total(key):
        return torch.as_tensor(
            np.asarray([r[key] for r in records.values()], dtype=np.int64).sum(0),
            dtype=torch.long,
        )

    reference, _, _ = task.references(
        total("counts"),
        total("exposures"),
        total("events"),
        last_maturity_ns=max(x["last_target_maturity_ns"] for x in axes.values()),
        first_issue_ns=first_issue_ns,
    )
    logp = torch.log_softmax(
        a.risk.pooled_prior(total("first_risk")).log().float().double(), dim=-1
    ).numpy()
    return {
        yr: initial.expected_cost(
            r, reference, dict(prefix_nll_sum=-np.dot(r["first_risk"], logp))
        )
        for yr, r in records.items()
    }


def check_year(report, item, want):
    size = item["batches"]
    need(
        report["rows"] == item["rows"]
        and report["batches"] == size
        and len(report["hidden_sha256"]) == 64
        and len(report["support"]) == size
        and all(len(z) == 3 and min(z) > 0 for z in report["support"])
        and np.asarray(report["loss_sums"]).shape == (3,)
        and np.isfinite(want).all()
        and np.allclose(report["loss_sums"], want, atol=1e-6, rtol=0)
        and set(report["gradients"]) == {"0", str(size - 1)}
        and all(
            set(probe) == set(task.path.Output._fields)
            and all(math.isfinite(v) and v > 0 for v in probe.values())
            for probe in report["gradients"].values()
        ),
        "TEN_INITIAL_YEAR:" + str(item["year"]),
    )


def check_result(out, p):
    records = read(p["label_result"])["years"]
    want = expected(records, p["axes"])
    need(
        set(out["years"]) == set(records) == set(map(str, decade.YEARS))
        and out["model_weights_unchanged"]
        and out["full_train_forward"]
        and out["initial_sha256"] == p["initial_sha256"]
        and out["native_forwards"]
        == sum(x["batches"] for x in out["years"].values())
        == STEPS
        == p["maximum_native_forwards"]
        and sum(x["rows"] for x in out["years"].values()) == decade.ROWS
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
        "TEN_INITIAL_COMPLETE",
    )
    for item in p["schedule"]:
        key = str(item["year"])
        check_year(out["years"][key], item, want[key])
    return True


def evaluate(model, provider, rows, y, clock):
    device = model.readout.weight.device
    head = model.readout
    digest = hashlib.sha256()
    costs = np.zeros(3)
    probes = {}
    support = []
    for i, take in enumerate(a.batches(len(rows))):
        ids = rows[take]
        support.append(epoch.support(y, clock, i, len(ids)))
        target = tuple(
            t[take].to(
                device=device, dtype=torch.bool if t.dtype == torch.bool else torch.long
            )
            for t in y
        )
        opened = clock[take].to(device)
        with torch.inference_mode():
            raw = provider.gather(ids, max_rows=a.B)
            out, hidden = model(
                **{k: torch.from_numpy(v).to(device) for k, v in raw.items()}
            )
            digest.update(hidden.cpu().contiguous().numpy().tobytes())
            need(
                all(
                    torch.equal(v, b.expand_as(v))
                    for v, b in zip(
                        out,
                        (head.base_logits, head.opposite.reference, head.close_base),
                        strict=True,
                    )
                ),
                "TEN_INITIAL_ZERO_RESIDUAL",
            )
            scores = task.path.terms(out, *target, opened, nominal_batch_rows=a.B)
            costs += torch.stack(scores).cpu().numpy() * a.B
        if i == 0 or take.stop == len(rows):
            probes[str(i)] = initial.gradient_probe(head, hidden[:, 0], target, opened)
    return dict(
        rows=len(rows),
        batches=len(support),
        support=support,
        loss_sums=costs.tolist(),
        hidden_sha256=digest.hexdigest(),
        gradients=probes,
    )


def measure(p, guard):
    provider, model = build(p, guard)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    reports = {}
    records = read(p["label_result"])["years"]
    want = expected(records, p["axes"])
    for item in p["schedule"]:
        year = item["year"]
        key = str(year)
        data = partition(p, guard, year, records[key], provider)
        row = reports[key] = evaluate(model, provider, *data)
        del data
        check_year(row, item, want[key])
        print("TEN_INITIAL", year, row["rows"], row["batches"], flush=True)
    need(
        w.digest(a.state_arrays(model)) == p["initial_sha256"]
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "TEN_INITIAL_FROZEN",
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
