"""Local AdamW effects at a single frozen passage checkpoint. No steps or refits."""

import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from gx1.audit import native_m5_passage_side_primary_v1 as sp
from gx1.audit import native_m5_low_adverse_optimizer_geometry_v1 as geometry

g, w, d, a, h, need, read, ref = sp.g, sp.w, sp.d, sp.a, sp.h, sp.need, sp.read, sp.ref
NAME = "M5_FIRST_PASSAGE_ADAMW_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(sp.ROOT / "TERMINAL.json"),
    sha256="f72780c0c34f3262d697ad2c80278100c04f54572afb1911fe2f1ad3327f016d",
)
METRICS = ("prefix", "side", "gap60", "up60", "down60")
# Freeze +60 as in the matched direction comparison, including the +5 anchor.
INDEX = a.risk.HORIZONS.index(60)
CASES = ("native", "side_primary", "side_primary_protected")
DIRECTIONS = ("gradient", "blend", "incoming", "current", "adamw")


def sources():
    paths = [
        Path(__file__).resolve(),
        Path(geometry.__file__).resolve(),
        h.REPO / "gx1/audit/native_m5_low_adverse_gradient_metrics_v1.py",
    ]
    table = {v["path"]: v for v in sp.sources()}
    table.update({str(k): ref(k) for k in paths})
    return sorted(table.values(), key=lambda x: x["path"])


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and q["sources"] == sources(),
        "ADAMW_SOURCE",
    )
    policy = read(ref(h.POLICY))
    lane = policy[sp.NAME.lower()]
    t = read(PARENT)
    old = read(t["plan"], sp.PLAN)
    prior = read(t["result"], sp.ROOT / "RESULT.json")
    need(
        lane == policy["current_work"]["direction_low_adverse_work"][sp.NAME.lower()]
        and lane["terminal"] == PARENT
        and lane["state"] == "COMPLETE_CONSUMED"
        and lane["remaining_invocations"]
        == t["remaining_invocations"]
        == t["exit_code"]
        == 0
        and t["status"] == "COMPLETE"
        and lane["result"] == t["result"]
        and lane["plan"] == t["plan"] == prior["plan"]
        and t["claim"] == prior["claim"]
        and t["source_unchanged"] is prior["source_unchanged"] is True
        and t["relaunch_allowed"]
        is lane["execution_authorized"]
        is t["test_data_used"]
        is False
        and old["parent_terminal"] == sp.PARENT
        and old["parent_result"] == read(sp.PARENT)["result"]
        and sp.check_result(prior, old)
        and prior["contact_complete"] is True,
        "ADAMW_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=sp.NAME
    )
    after = {v["path"]: v for v in q["sources"]}
    editable = {
        "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
        "gx1/audit/native_m5_passage_side_primary_v1.py",
        "scripts/gx1_capped_run.sh",
        "scripts/collect_gx1_handover_readonly.py",
        "tests/test_gx1_passage_handover_status.py",
        "tests/test_native_m5_passage_diagnosis_v1.py",
    }
    need(
        all(
            after[v["path"]] == v
            or h.typed(v).relative_to(h.REPO).as_posix() in editable
            for v in read(old["qualification"])["sources"]
        )
        and ref(Path(sp.__file__).resolve())["sha256"]
        == "5c73f2374372b358d30a570c159660e979608cb7d1b1489065e3c82c8ba9f07f",
        "ADAMW_MODEL_SOURCE",
    )
    torch_root = Path(torch.__file__).resolve().parent
    pins = dict(
        torch_version=str(torch.__version__),
        adamw_py_sha256=ref(torch_root / "optim/adamw.py")["sha256"],
        clip_grad_py_sha256=ref(torch_root / "nn/utils/clip_grad.py")["sha256"],
    )
    saved = read(old["long_result"])
    need(
        pins == geometry.SOURCE_PINS
        and old["checkpoint_step"] == saved["cursor"] == 80
        and saved["final_sha256"]
        == saved["checkpoint_sha256"]
        == prior["checkpoint_sha256"]
        and old["inputs"][w.CHECKPOINT] == saved["outputs"][w.CHECKPOINT]["arrays"]
        and saved["trajectory"]["parent"]["recipe"] == w.recipe()
        and old["years"] == list(a.TRAIN)
        and "step32" not in old["inputs"]
        and len(old["inputs"]) == 12
        and old["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and all(
            live[k] == old["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and g.BLOCKS * a.B == g.N == 8192
        and a.B == 256
        and w.MICRO == 32,
        "ADAMW_PINS",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        component_result=old["parent_result"],
        torch_pins=pins,
        **{
            k: old[k]
            for k in (
                "inputs",
                "factory",
                "snapshot",
                "data_result",
                "scale_result",
                "sequence_result",
                "long_result",
                "origins",
                "basis",
                "blocks",
                "execution",
                "years",
                "checkpoint_step",
                "panel_rows_sha256",
            )
        },
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        selection=False,
        maximum_native_forwards=g.N // w.MICRO,
        maximum_gradient_calls_per_arm=len(METRICS) * g.N // w.MICRO,
        metrics=list(METRICS),
        cases=list(CASES),
        directions=list(DIRECTIONS),
        question="At fixed step 80 does AdamW point toward lower side NLL, reduced UP excess and better separation at +60 on the other 31 matched TRAIN batches?",
        stop="FP32 read-only proposals with the same incoming moments every time. Check replay, masks, unclipped norms, finite projections and exact state. No optimizer step, changed-weight forward, DEV, TEST or selection.",
        estimate="About 12-18 min from 576s for two forwards and three shared backward calls per microbatch. This check uses one forward, five gradient calls, and frozen vector products.",
    )


def measurements(logits, target, clock, last):
    """Separate a level shift on valid clocks from UP vs DOWN separation."""
    end, code = target
    side = (code == 1) | (code == 2)
    prefix = a.risk.prefix_nll(logits, *target, clock, nominal_batch_rows=a.B)
    binary = (
        cross_entropy(
            logits[side, end[side] - 2, 1:3].double(), code[side] - 1, reduction="sum"
        )
        / a.B
    )
    # Use the same deterministic CPU F64 cumulative kernel as the frozen report.
    time = clock.cpu()
    mass = a.risk.cumulative(logits.cpu(), time)[:, INDEX]
    gap = mass[:, 1] - mass[:, 2]
    valid = time[:, 0] & time[:, 1 : INDEX + 1].any(1)
    common = (side & (end <= INDEX + 1)).cpu() & (last.cpu().abs() == 1)
    masks = (valid, common & (code.cpu() == 1), common & (code.cpu() == 2))
    need(not (common & ~valid).any(), "ADAMW_CLOCK")
    return (prefix, binary, *(gap[mask].sum() / a.B for mask in masks)), [
        len(end),
        int(side.sum()),
        *(int(x.sum()) for x in masks),
    ]


def groups(model, opt):
    """Use actual state keys. The readout has one more step than the body."""
    cfg = opt.param_groups[0]
    need(
        len(opt.param_groups) == 1
        and all(
            (list(cfg[k]) if k == "betas" else cfg[k]) == v for k, v in w.OPT.items()
        )
        and all(cfg[k] is False for k in ("maximize", "capturable", "differentiable")),
        "ADAMW_PROFILE",
    )
    named = {k: v for k, v in model.named_parameters() if v.requires_grad}
    need(
        [id(v) for v in named.values()] == [id(v) for v in cfg["params"]]
        and set(opt.state) <= set(named.values()),
        "ADAMW_ORDER",
    )
    active = {k: v for k, v in named.items() if v in opt.state}
    need(
        list(active)[-2:] == ["readout.weight", "readout.bias"] and len(active) > 2,
        "ADAMW_READOUT",
    )
    for k, v in active.items():
        state = opt.state[v]
        need(
            state["step"].item() == (80 if k.startswith("readout.") else 79)
            and v.dtype == torch.float32
            and all(
                state[f].shape == v.shape and state[f].dtype == v.dtype
                for f in ("exp_avg", "exp_avg_sq")
            ),
            "ADAMW_COUNTER_" + k,
        )
    return named, active


def batch_gradients(values, named, active):
    chunks = []
    for i, loss in enumerate(values):
        grads = torch.autograd.grad(
            loss,
            tuple(named.values()),
            allow_unused=True,
            retain_graph=i + 1 < len(values),
        )
        need(
            [k for k, v in zip(named, grads, strict=True) if v is not None]
            == list(active),
            "ADAMW_SUPPORT_" + METRICS[i],
        )
        chunks.append(torch.cat([v.flatten() for v in grads if v is not None]))
    return torch.stack(chunks)


@torch.no_grad()
def directions(theta, m, v, step, grad):
    """Never assign to parameters, moments or counters. Same per-tensor FP32 operations."""
    b1, b2 = w.OPT["betas"]
    lr, wd = w.OPT["lr"], w.OPT["weight_decay"]
    rate = lr / (1 - b1 ** (step + 1))
    first = torch.lerp(m, grad, 1 - b1)
    second = (v * b2).addcmul(grad, grad, value=1 - b2)
    denominator = second.sqrt() / math.sqrt(1 - b2 ** (step + 1)) + w.OPT["eps"]
    decayed = theta * (1 - lr * wd)
    need(torch.equal(decayed, theta), "ADAMW_DECAY_CHANGED")
    delta = decayed.addcdiv(first, denominator, value=-rate) - theta
    # Additive components hold the same realized second moment denominator fixed.
    current = grad.double() * (-rate * (1 - b1)) / denominator.double()
    incoming = m.double() * (-rate * b1) / denominator.double()
    return (-grad.double(), -rate * first.double(), incoming, current, delta.double())


def clipped(active, raw):
    # Use the native clip owner on detached copies in optimizer parameter order.
    proxies = []
    for v in raw.values():
        scratch = torch.empty_like(v)
        scratch.grad = v.clone()
        proxies.append(scratch)
    total = torch.nn.utils.clip_grad_norm_(
        proxies, w.CLIP, error_if_nonfinite=True, foreach=False
    )
    return dict(zip(active, (x.grad for x in proxies), strict=True)), float(total)


def proposals(active, rows):
    lengths = [p.numel() for p in active.values()]

    def split(v):
        return {
            k: part.view_as(p)
            for (k, p), part in zip(active.items(), v.split(lengths), strict=True)
        }

    native = split(rows[0])
    side = split(rows[1])
    candidate = {
        k: v if k.startswith("readout.") else side[k] for k, v in native.items()
    }
    full, fn = clipped(active, native)
    isolated, sn = clipped(active, candidate)
    protected = sp.side_primary_clip(candidate)
    return dict(zip(CASES, (full, isolated, protected), strict=True)), dict(
        native=fn, side_primary=sn
    )


def state_vectors(active, opt):
    groups = {}
    for group in ("shared", "readout"):
        params = [
            p
            for k, p in active.items()
            if (group == "readout") == k.startswith("readout.")
        ]
        step = opt.state[params[0]]["step"].item()
        need(all(opt.state[v]["step"].item() == step for v in params), "ADAMW_STEPS")
        moments = [
            torch.cat([opt.state[v][k].flatten() for v in params])
            for k in ("exp_avg", "exp_avg_sq")
        ]
        need(
            torch.isfinite(moments[0]).all()
            and torch.isfinite(moments[1]).all()
            and (moments[1] >= 0).all(),
            "ADAMW_MOMENTS",
        )
        groups[group] = (
            torch.cat([v.detach().flatten() for v in params]),
            *moments,
            int(step),
        )
    return groups


def project(metrics, vectors):
    # Each metric is a sum divided by the nominal batch size until reporting.
    matrix = torch.stack(vectors)
    dots = (metrics @ matrix.T).cpu().numpy()
    lengths = torch.linalg.vector_norm(matrix, dim=1).cpu().numpy()
    need(np.isfinite(dots).all() and np.isfinite(lengths).all(), "ADAMW_FINITE")
    return dots, lengths


def effects(dots, counts):
    # Macro batches receive equal weight. Each within-batch rate uses true support.
    need(np.all(counts > 0), "ADAMW_METRIC_SUPPORT")
    change = dots * a.B / counts[:, None]
    return {
        key: dict(
            prefix=float(x), side=float(y), gap60=float(z), separation60=float(u - v)
        )
        for key, (x, y, z, u, v) in zip(DIRECTIONS, change.T, strict=True)
    }


def projections(state, grad, rows, total, counts, all_counts):
    pieces = {}
    start = 0
    for group, (theta, m, v, t) in state.items():
        stop = start + theta.numel()
        gg = torch.cat(
            [
                x.flatten()
                for k, x in grad.items()
                if (group == "readout") == k.startswith("readout.")
            ]
        )
        vectors = directions(theta, m, v, t, gg)
        jac = rows[:, start:stop].double()
        own, lengths = project(jac, vectors)
        other, _ = project(total[:, start:stop] - jac, vectors)
        pieces[group] = (own, other, lengths)
        start = stop
        del vectors, jac
    need(start == rows.shape[1], "ADAMW_FLAT_AXIS")
    pieces["all"] = (
        pieces["shared"][0] + pieces["readout"][0],
        pieces["shared"][1] + pieces["readout"][1],
        np.hypot(pieces["shared"][2], pieces["readout"][2]),
    )
    report = {}
    for group, (own, other, norms) in pieces.items():
        report[group] = dict(
            own=effects(own, counts),
            others=effects(other, all_counts - counts),
            norms=dict(zip(DIRECTIONS, norms.tolist(), strict=True)),
        )
    return report


def inspect_arm(active, opt, panels, total, support, previous, prior):
    state = state_vectors(active, opt)
    width = state["shared"][0].numel()
    records = []
    counts = np.array(support, dtype=np.int64)
    all_counts = counts.sum(0)
    for i, (values, n) in enumerate(zip(panels, counts, strict=True)):
        rows = values.to(total.device)
        raw_shared = float(rows[1, :width].double().norm())
        raw_readout = float(rows[0, width:].double().norm())
        need(
            math.isclose(
                raw_shared,
                previous["shared_norms"][i],
                rel_tol=sp.RTOL,
                abs_tol=sp.ATOL,
            )
            and math.isclose(
                raw_readout,
                prior[i]["readout"]["norm"]["total"],
                rel_tol=sp.RTOL,
                abs_tol=sp.ATOL,
            ),
            f"ADAMW_PRIOR_GRADIENTS batch={i} shared={raw_shared} readout={raw_readout}",
        )
        variants, norms = proposals(active, rows)
        record = dict(
            counts=n.tolist(),
            before_clip=norms,
            shared_side_norm=raw_shared,
            readout_norm=raw_readout,
            cases={
                name: projections(state, grad, rows, total, n, all_counts)
                for name, grad in variants.items()
            },
        )
        records.append(record)
    return dict(
        batches=records,
        counts=all_counts.tolist(),
        incoming_steps={k: v[3] for k, v in state.items()},
        active_parameters=len(active),
        summary=summary(records),
    )


def summary(records):
    """Means are one frozen proposal per batch. Never compose them."""
    result = {}
    for case in CASES:
        for group in ("shared", "readout", "all"):
            cc = [r["cases"][case][group] for r in records]
            block = {}
            for where in ("own", "others"):
                axes = {}
                for key in ("prefix", "side", "gap60", "separation60"):

                    def array(direction):
                        return np.array([v[where][direction][key] for v in cc])

                    raw, blend, old, new, adam = map(array, DIRECTIONS)
                    axes[key] = dict(
                        mean=float(adam.mean()),
                        negative=int((adam < 0).sum()),
                        positive=int((adam > 0).sum()),
                        incoming_mean=float(old.mean()),
                        current_mean=float(new.mean()),
                        max_abs_rounding_residual=float(np.abs(adam - old - new).max()),
                        raw_negative=int((raw < 0).sum()),
                        blend_negative=int((blend < 0).sum()),
                        current_negative=int((new < 0).sum()),
                        incoming_negative=int((old < 0).sum()),
                    )
                block[where] = axes
            result.setdefault(case, {})[group] = block
    return result


def check_result(out, p):
    prev = read(p["parent_result"])
    need(
        out["frozen_adamw"] is True
        and out["optimizer_updates"] == 0
        and out["model_weights_unchanged"] is True
        and out["test_data_used"]
        is out["dev_scored"]
        is out["training_authorized"]
        is False
        and out["panel_rows_sha256"]
        == prev["panel_rows_sha256"]
        == p["panel_rows_sha256"]
        and out["checkpoint_sha256"] == prev["checkpoint_sha256"] == out["after_sha256"]
        and out["panel_rows"] == prev["panel_rows"] == g.N
        and out["scores"] == prev["scores"]
        and out["logits_sha256"] == prev["replayed_logits_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["gradient_calls_per_arm"] == p["maximum_gradient_calls_per_arm"]
        and set(out["arms"]) == set(w.ARMS),
        "ADAMW_PARITY",
    )
    for key, rec in out["arms"].items():
        info = prev["scores"][key]["by_minute"]["60"]
        expected = [
            g.N,
            prev["arms"][key]["unique"],
            info["all_valid"]["rows"],
            info["common"]["actual_up"],
            info["common"]["actual_down"],
        ]
        need(
            rec["counts"] == expected
            and len(rec["batches"]) == g.BLOCKS
            and rec["incoming_steps"] == {"shared": 79, "readout": 80}
            and np.array([v["counts"] for v in rec["batches"]]).sum(0).tolist()
            == expected
            and rec["summary"] == summary(rec["batches"]),
            "ADAMW_SUMMARY",
        )
    return True


def forbid(*args, **kwargs):
    raise RuntimeError("ADAMW_NO_UPDATES")


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", forbid):
        return frozen(p, guard)


def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    pack, target, clock = g.panel(p, guard, first)
    del first
    rows = pack["source_rows"]
    row_hash = hashlib.sha256(rows.tobytes()).hexdigest()
    need(
        row_hash == p["panel_rows_sha256"]
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"]),
        "ADAMW_PANEL",
    )
    saved = read(p["long_result"])
    ck = saved["outputs"][w.CHECKPOINT]
    arrays = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    opts = {k: w.optimizer(m) for k, m in models.items()}
    w.restore(models, opts, arrays, 80, saved["trajectory"], saved["final_sha256"])
    del arrays
    for m in models.values():
        m.eval()
    last = torch.tensor(pack["current_sign"], dtype=torch.int64) - 1
    index = {k: groups(m, opts[k]) for k, m in models.items()}
    totals = {}
    panels, laws = ({k: [] for k in w.ARMS} for _ in range(2))
    support = []
    calls = 0
    for block in range(g.BLOCKS):
        sums = {}
        counts = np.zeros(len(METRICS), dtype=np.int64)
        for x, features, t, c in w.batches(
            provider, pack, target, clock, block, "cuda:0"
        ):
            outputs = w.forward(models, x, features)
            sl = slice(calls * w.MICRO, (calls + 1) * w.MICRO)
            for key, z in outputs.items():
                laws[key].append(z.detach().cpu())
                values, n = measurements(z, t, c, last[sl])
                grads = batch_gradients(values, *index[key])
                if key == "compact":
                    common = n
                else:
                    need(n == common, "ADAMW_MATCHED")
                if key in sums:
                    sums[key].add_(grads)
                else:
                    sums[key] = grads
                del grads, values
            counts += n
            calls += 1
            del outputs
        support.append(counts)
        for key, value in sums.items():
            need(torch.isfinite(value).all(), "ADAMW_GRADIENT")
            panels[key].append(value.cpu())
            if key in totals:
                totals[key].add_(value)
            else:
                totals[key] = value.double()
        if (block + 1) % d.PROBES == 0:
            print("ADAMW_PANEL", block + 1, calls, flush=True)
    del provider, pack, sums
    old = read(p["parent_result"])
    component = read(p["component_result"])
    scores, hashes, arms = {}, {}, {}
    for key in w.ARMS:
        z = torch.cat(laws[key])
        hashes[key] = hashlib.sha256(z.numpy().tobytes()).hexdigest()
        scores[key] = d.summarize(models[key], z, target, clock, last)
        need(
            hashes[key] == old["replayed_logits_sha256"][key]
            and scores[key] == old["scores"][key],
            "ADAMW_LOGITS",
        )
        arms[key] = inspect_arm(
            index[key][1],
            opts[key],
            panels.pop(key),
            totals.pop(key),
            support,
            old["arms"][key],
            [row[key] for row in component["per_batch"]],
        )
        print("ADAMW_FROZEN", key, arms[key]["counts"], flush=True)
    after = w.digest(w.snapshot(models, opts, 80, saved["trajectory"]))
    need(
        after == saved["final_sha256"]
        and all(not v.training for m in models.values() for v in m.modules())
        and all(v.grad is None for m in models.values() for v in m.parameters()),
        "ADAMW_BOOKEND",
    )
    out = dict(
        frozen_adamw=True,
        panel_rows=g.N,
        panel_rows_sha256=row_hash,
        checkpoint_sha256=saved["final_sha256"],
        after_sha256=after,
        native_forwards=calls,
        gradient_calls_per_arm=calls * len(METRICS),
        scores=scores,
        logits_sha256=hashes,
        arms=arms,
        optimizer_updates=0,
        model_weights_unchanged=True,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        limitations="Local derivatives at eval step 80. Each batch uses the same incoming moments. Other 31 batches have overlapping windows. No changed-weight forward, optimizer step, generalization, threshold selection or historical causal attribution.",
    )
    check_result(out, p)
    return out
