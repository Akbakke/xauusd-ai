"""A read-only, matched 32/80 TRAIN panel. Separate shared and head gradients."""

import hashlib
import numpy as np
import torch

from gx1.audit import native_m5_passage_diagnosis_v1 as d

w, a, h, need, read, ref, cuda, runner = (
    d.w,
    d.a,
    d.h,
    d.need,
    d.read,
    d.ref,
    d.cuda,
    d.runner,
)
NAME = "M5_FIRST_PASSAGE_GRADIENT_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = runner.side(NAME, "PLAN")
RUNTIME = runner.side(NAME, "RUNTIME")
QUALIFICATION = runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(d.ROOT / "TERMINAL.json"),
    sha256="2d40ea93a5ff57a38644241094db372e312f226cab986f6f9456d6dfa04f3f90",
)
PARTS = ("timing", "ambiguity", "side")
BLOCKS = 32
N = 8192


def sources():
    return sorted(
        [*d.sources(), ref(h.REPO / "gx1/audit/native_m5_passage_gradient_v1.py")],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref = ref(QUALIFICATION)
    q = read(qref)
    runtime = ref(RUNTIME)
    live = read(runtime)
    cuda.core.future_cuda_require_runtime(live)
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["sources"] == sources()
        and q["cases_passed"] > 0
        and q["name"] == NAME
        and q["real_models_or_data_loaded"] is False
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS",
        "PANEL_SOURCE",
    )
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    for job, terminal in (
        (d.NAME, PARENT),
        (runner.ROLES["scientific"], None),
        (runner.ROLES["extension"], d.PARENT),
    ):
        lane = policy[job.lower()]
        t = read(lane["terminal"], h.EVIDENCE / job / "TERMINAL.json")
        need(
            lane == node[job.lower()]
            and (terminal is None or lane["terminal"] == terminal)
            and lane["remaining_invocations"] == 0
            and t["status"] == "COMPLETE"
            and t["exit_code"] == 0
            and lane["execution_authorized"]
            is t["test_data_used"]
            is t["relaunch_allowed"]
            is False
            and t["plan"] == lane["plan"]
            and t["result"] == lane["result"]
            and t["source_unchanged"] is True,
            "PANEL_CONSUMED",
        )
        a.diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=job
        )
    parent = read(PARENT)
    old = read(parent["plan"])
    prior = read(parent["result"])
    short = policy[runner.ROLES["scientific"].lower()]["result"]
    early = read(short)
    trained = read(old["parent_result"])
    check = early["outputs"][w.CHECKPOINT]["arrays"]
    need(
        old["parent_terminal"] == d.PARENT
        and old["parent_result"] == read(d.PARENT)["result"]
        and prior["checkpoint_sha256"] == trained["final_sha256"]
        and prior["full_train_diagnosis"] is True
        and prior["model_weights_unchanged"] is True
        and prior["optimizer_updates"] == 0
        and trained["cursor"] == 80
        and early["cursor"] == 32
        and early["trajectory"] == trained["trajectory"]["parent"]
        and early["final_sha256"] == early["checkpoint_sha256"]
        and check == read(old["parent_plan"])["inputs"][w.CHECKPOINT]
        and all(
            old["metadata"]["runtime"][k] == live[k]
            for k in ("gpu", "library_versions")
        )
        and early["trajectory"]["recipe"] == w.recipe()
        and w.MICRO == 32
        and a.B == 256,
        "PANEL_MATCH",
    )
    seen = {v["path"]: v for v in q["sources"]}
    # The instrument and its guards may change. Reuse only byte-identical model,
    # checkpoint, normalization, optimizer, targets and the risk score itself.
    allowed = {
        "native_m5_first_passage_training_run_v1.py",
        "native_m5_first_passage_sequence_forward_run_v1.py",
        "native_m5_frozen_sequence_cuda_probe_run_v1.py",
        "gx1_capped_run.sh",
        "collect_gx1_handover_readonly.py",
        "test_native_m5_passage_diagnosis_v1.py",
        "test_gx1_passage_handover_status.py",
        "native_m5_passage_side_metrics_v1.py",
    }
    need(
        all(
            seen[v["path"]] == v or h.typed(v).name in allowed
            for v in read(old["qualification"])["sources"]
        ),
        "PANEL_UNCHANGED",
    )
    data = {k: v for k, v in old["inputs"].items() if k != "raw_tape"}
    data["step32"] = check
    need(
        len(data) == 13
        and data[w.CHECKPOINT] == trained["outputs"][w.CHECKPOINT]["arrays"]
        and old["blocks"]
        == {
            str(y): d.blocks(y, n)
            for y, n in zip(a.TRAIN, old["basis"]["rows_per_partition"], strict=True)
        }
        and sum(len(x["probe"]) for x in old["blocks"].values()) == BLOCKS,
        "PANEL_ROWS",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=policy[d.NAME.lower()]["final_archive"],
        short_result=short,
        long_result=old["parent_result"],
        inputs=data,
        **{
            k: old[k]
            for k in (
                "factory",
                "snapshot",
                "data_result",
                "scale_result",
                "sequence_result",
                "origins",
                "basis",
                "blocks",
                "execution",
                "years",
            )
        },
        output_names=[],
        output_root=str(ROOT),
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        selection=False,
        maximum_native_forwards=2 * N // w.MICRO,
        maximum_gradient_calls_per_arm=len(PARTS) * N // w.MICRO,
        question="On the same unvisited TRAIN blocks, did the UP gap already exist at 32? Do timing and direction gradients agree on shared parameters at 80?",
        stop="Use identical 32-row eval batches. Require exact checkpoint, state, RNG and loss decomposition. Never update, select or change thresholds.",
    )


def gradient_parts(model, logits, target, clock):
    use, labels = a.risk._observed(*target, clock)
    values = d.side.components(logits, use, labels[use], *target, clock)
    params = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    need(
        not model.training and all(v.grad is None for _, v in params), "EVAL_GRAD_ONLY"
    )
    vectors = {"shared": [], "readout": []}
    for i in range(len(PARTS)):
        grad = torch.autograd.grad(
            values[i],
            tuple(v for _, v in params),
            retain_graph=i + 1 < len(PARTS),
            allow_unused=True,
        )
        for group in vectors:
            flat = [
                (torch.zeros_like(p) if v is None else v).flatten()
                for (k, p), v in zip(params, grad, strict=True)
                if k.startswith("readout.") == (group == "readout")
            ]
            vectors[group].append(torch.cat(flat))
    result = {k: torch.stack(v).detach() for k, v in vectors.items()}
    need(
        all(bool(torch.isfinite(x).all()) for x in result.values()), "FINITE_GRADIENTS"
    )
    return result


def side_primary_gradients(model, logits, target, clock):
    """Unadmitted TRAIN candidate. Return gradients only, without setting .grad.

    Retain the four-way observed prefix for the readout. The shared parameters
    see only conditional side at observed unique hits, divided by the same
    nominal batch size. A group without support gets no gradient contribution.
    """
    named = {k: v for k, v in model.named_parameters() if v.requires_grad}
    head = {k: v for k, v in named.items() if k.startswith("readout.")}
    shared = {k: v for k, v in named.items() if k not in head}
    need(
        set(head) == {"readout.weight", "readout.bias"}
        and shared
        and isinstance(model.readout, a.risk.SharedTimePassageReadout)
        and all(not layer.training for layer in model.modules())
        and all(w.allowed(k) and v.grad is None for k, v in named.items())
        and 0 < len(logits) <= a.B
        and logits.requires_grad,
        "SIDE_PRIMARY_EVAL",
    )
    use, labels = a.risk._observed(*target, clock)
    actual = labels[use]
    parts = d.side.components(logits, use, actual, *target, clock)
    unique = int(((actual == 1) | (actual == 2)).sum())
    gradients = dict.fromkeys(named)
    if len(actual):
        full = torch.autograd.grad(
            parts[3] / a.B, tuple(head.values()), retain_graph=bool(unique)
        )
        gradients.update(zip(head, full, strict=True))
    if unique:
        side = torch.autograd.grad(
            parts[2] / a.B, tuple(shared.values()), allow_unused=True
        )
        need(any(x is not None for x in side), "SIDE_PRIMARY_DISCONNECTED")
        gradients.update(zip(shared, side, strict=True))
    need(
        all(v is None or bool(torch.isfinite(v).all()) for v in gradients.values()),
        "SIDE_PRIMARY_FINITE",
    )
    return gradients, dict(cells=len(actual), unique=unique, denominator=a.B)


def describe(matrix):
    need(
        matrix.ndim == 2
        and matrix.shape[0] == 3
        and bool(torch.isfinite(matrix).all()),
        "GRADIENT_AXIS",
    )
    v = matrix.to(dtype=torch.float64, device="cpu") / a.B
    v = torch.cat([v, v[:2].sum(0, keepdim=True), v.sum(0, keepdim=True)])
    gram = v @ v.T
    length = gram.diag().sqrt()

    def cosine(i, j):
        return (
            float(gram[i, j] / (length[i] * length[j]))
            if length[i] and length[j]
            else None
        )

    return dict(
        norm=dict(zip((*PARTS, "non_side", "total"), length.tolist(), strict=True)),
        timing_side_cos=cosine(0, 2),
        ambiguity_side_cos=cosine(1, 2),
        non_side_side_cos=cosine(3, 2),
        total_side_cos=cosine(4, 2),
        total_side_dot=float(gram[4, 2]),
    )


def panel(p, guard, first):
    collected = []
    for y in a.TRAIN:
        if y == 2021:
            pack, target, clock = first
        else:
            pack, z, clock = w.partition(p, guard, y)
            target = a.tensors(z)
        visit = p["blocks"][str(y)]
        ids = np.concatenate(
            [np.arange(i * a.B, (i + 1) * a.B) for i in visit["probe"]]
        )
        need(
            np.all(np.isin(ids, d.cohort(visit, len(clock))["unvisited"])),
            "PANEL_UNVISITED",
        )
        collected.append(
            (
                {
                    k: pack[k][ids]
                    for k in ("source_rows", "values", "issue_ns", "current_sign")
                },
                tuple(t[ids] for t in target),
                clock[ids],
            )
        )
    pack = {k: np.concatenate([v[0][k] for v in collected]) for k in collected[0][0]}
    targets = tuple(
        torch.cat(group) for group in zip(*(v[1] for v in collected), strict=True)
    )
    clock = torch.cat([v[2] for v in collected])
    need(
        len(clock) == N
        and all(np.all(np.diff(pack[k]) > 0) for k in ("source_rows", "issue_ns")),
        "PANEL_ORDER",
    )
    return pack, targets, clock


def measure(p, guard):
    models, provider, *first = w.build(p, guard)
    pack, target, clock = panel(p, guard, first)
    del first
    rows = pack["source_rows"]
    need(np.array_equal(provider.issue_ns[rows], pack["issue_ns"]), "PANEL_ISSUES")
    last = torch.tensor(pack["current_sign"], dtype=torch.int64) - 1
    scores = {}
    records = []
    calls = grad_calls = 0
    for step, name in ((32, "short_result"), (80, "long_result")):
        saved = read(p[name])
        entry = saved["outputs"][w.CHECKPOINT]
        arrays = a.load_named(entry["arrays"], guard, tuple(entry["array_headers"]))
        opts = {k: w.optimizer(m) for k, m in models.items()}
        w.restore(
            models, opts, arrays, step, saved["trajectory"], saved["final_sha256"]
        )
        del arrays
        for model in models.values():
            model.eval()
        laws = {k: [] for k in w.ARMS}
        mean = {}
        for i in range(BLOCKS):
            sums = {}
            for x, features, t, c in w.batches(
                provider, pack, target, clock, i, "cuda:0"
            ):
                outputs = w.forward(models, x, features)
                calls += 1
                for arm, logits in outputs.items():
                    laws[arm].append(logits.detach().cpu())
                    if step == 80:
                        parts = gradient_parts(models[arm], logits, t, c)
                        for k, vec in parts.items():
                            if (arm, k) not in sums:
                                sums[arm, k] = vec
                            else:
                                sums[arm, k].add_(vec)
                if step == 80:
                    grad_calls += len(PARTS)
                del outputs
            if step == 80:
                record = {}
                for (arm, k), vec in sums.items():
                    record.setdefault(arm, {})[k] = describe(vec)
                    if (arm, k) not in mean:
                        mean[arm, k] = vec.clone().double()
                    else:
                        mean[arm, k].add_(vec)
                records.append(record)
        calc = {}
        for arm, vals in laws.items():
            logit = torch.cat(vals)
            calc[arm] = d.summarize(models[arm], logit, target, clock, last)
        scores[str(step)] = calc
        need(
            w.digest(w.snapshot(models, opts, step, saved["trajectory"]))
            == saved["final_sha256"]
            and all(
                not module.training
                for model in models.values()
                for module in model.modules()
            )
            and all(
                param.grad is None
                for model in models.values()
                for param in model.parameters()
            ),
            "PANEL_FROZEN",
        )
        del opts
        print("PANEL", step, N, calls, grad_calls, flush=True)
    need(
        calls == p["maximum_native_forwards"]
        and grad_calls == p["maximum_gradient_calls_per_arm"]
        and len(records) == BLOCKS,
        "PANEL_CALLS",
    )
    aggregate = {
        arm: {k: describe(mean[arm, k] / BLOCKS) for k in ("shared", "readout")}
        for arm in w.ARMS
    }
    return dict(
        scores=scores,
        gradients=aggregate,
        per_batch=records,
        panel_rows=N,
        panel_rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        gradient_panel=True,
        checkpoint_sha256=read(p["long_result"])["final_sha256"],
        step32_sha256=read(p["short_result"])["final_sha256"],
        native_forwards=calls,
        gradient_calls_per_arm=grad_calls,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
