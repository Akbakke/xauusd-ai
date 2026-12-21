"""Local loss transfer through the frozen last shared affine map on separated TRAIN batches."""

import hashlib
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
from gx1.audit import native_m5_post_hit_lead_grad_v1 as g

a, w, h, read, ref, need = g.a, g.w, g.h, g.read, g.ref, g.need
base, path = g.base, g.path
NAME = "M5_FIRST_PASSAGE_POST_HIT_TRANSFER_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = g.NAME
PARENT = dict(
    path=str(g.ROOT / "TERMINAL.json"),
    sha256="8b4d1fb3a0ffdb1f2f27e659ff113d9096f8cb5f2bd3ea220f66a7523514229e",
)
YEAR = 2024
FILE = "CLOSE_LEVEL_2024.npz"
ARMS = ("equal", "hour", "equal_omit", "hour_omit")
TASKS = (
    "direction",
    "up",
    "down",
    "ordered",
    "separation",
    "first",
    "opposite",
    "later",
)
PAIRS = 48
EMBARGO = 288
GAP = base.task.TICK * path.H


def protocol():
    return dict(
        weights=g.protocol()["weights"],
        arms=list(ARMS),
        tasks=list(TASKS),
        sample="TRAIN 2024. Split each UTC month into four equal row ranges. Take the first 256, skip 288 then take 256 probes. Require full 1440 minute maturity before every following batch. Assign without looking at outcomes. All eight families and D1, original masks.",
        change="Same equal vs half nominal weight on the first hour. Omit only the +60 close term for two negative controls. First and opposite untouched.",
        method="Restore step 1109. Full evaluation-mode sequence forecasts. Replay joint_in weight and bias on their actual normalized inputs. Check projected values, GELU, logits and hand derivatives. Use the unit negative source gradient. A positive inner product of source gradient with subsequent loss gradient per unit source norm indicates local improvement. No update.",
        metrics="Equal pair weights. Direction loss per nominal row, split by side and ordered events. Separation is increase in mean UP minus DOWN conditional log odds. Opposite and first are actual passage losses. Later is the original contribution from leads 13..288.",
        gates="Require positive and better mean direction and separation, also without own +60, plus better UP, DOWN and ordered, better direction in Q4 and at least nine months, positive lower 2.5% circular three-month block difference. Require no mean deterioration for first, opposite or late. No pilot on failure.",
        limitation="Fixed checkpoint previously saw all TRAIN. Local affine derivatives only. No optimizer, independent inference, DEV, TEST or economic claim.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_lead_grad"]
    t = read(PARENT)
    prev = read(t["plan"], g.PLAN)
    result = read(t["result"])
    q = read(ref(QUALIFICATION))
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"]
        == prev["first_comparison"]
        == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and head == live["source_commit"] == q["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and prev["cublas_workspace_config"] == ":4096:8",
        "TRANSFER_SOURCE",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == ev["terminal"] == PARENT
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["status"] == "COMPLETE"
        and t["exit_code"]
        == t["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and t["source_unchanged"]
        and not any(
            (
                t["test_data_used"],
                t["relaunch_allowed"],
                lane["execution_authorized"],
                lane["training_authorized"],
            )
        )
        and t["plan"] == lane["plan"] == ev["plan"] == result["plan"]
        and t["plan"]["sha256"]
        == "e059c8c0c057e227c39ce98ba11e80e12854946794ca46e529e5070e5774003e"
        and t["result"] == lane["result"] == ev["result"]
        and t["result"]["sha256"]
        == "fb49b778e362897cfc0aaf9da60fbdbce5f49ee2b3596155f3a868efbd672a09"
        and lane["final_archive"] == ev["final_archive"]
        and lane["final_archive"]["sha256"]
        == "4381d79e08e9cdbd7f8f2470f80317c54df21a203e8ca9a4496f127dbee638ce"
        and g.check_result(result, prev)
        and result["decision"]["all_pass"],
        "TRANSFER_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    epoch = read(prev["train"])
    tpl = read(epoch["plan"])
    need(
        tpl["trajectory"] == prev["trajectory"] == epoch["trajectory"]
        and tpl["inputs"] == tpl["trajectory"]["inputs"]
        and tpl["axes"] == prev["axes"]
        and max(v["last_target_maturity_ns"] for v in tpl["axes"].values())
        < prev["start_dev"]
        <= a.first.hit.TEST_START_NS
        and epoch["final_sha256"] == base.FINAL
        and YEAR == a.TRAIN[-1]
        and a.TRAIN[0] == 2021
        and a.B == 256
        and EMBARGO == path.H == 288
        and g.AT == 11
        and GAP == 86400000000000,
        "TRANSFER_AXIS",
    )
    inputs = {
        k: prev["inputs"][k]
        for k in (
            "2021",
            "2024",
            a.TARGETS[0],
            a.TARGETS[-1],
            "raw_tape",
            FILE,
            w.CHECKPOINT,
        )
    }
    inputs.update(
        {k: tpl["inputs"][k] for k in ("feature_archive", a.SHARED_STATE, w.seq.STATE)}
    )
    proof = [
        ref(RUNTIME),
        *prev["evidence"],
        tpl["sequence_result"],
        *tpl["origins"].values(),
    ]
    need(
        len(inputs) == len({v["path"] for v in inputs.values()}) == 10
        and inputs[w.CHECKPOINT] == epoch["outputs"][w.CHECKPOINT]["arrays"]
        and all(h.typed(v).is_file() for v in inputs.values())
        and all(ref(h.typed(v)) == v for v in proof)
        and len({v["path"] for v in proof}) == len(proof),
        "TRANSFER_BIND",
    )
    return dict(
        name=NAME,
        source_commit=head,
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        protocol=protocol(),
        evidence=proof,
        output_root=str(ROOT),
        inputs=inputs,
        output_names=[],
        years=[YEAR],
        maximum_invocations=1,
        maximum_native_forwards=2 * PAIRS,
        readout_replays=2 * PAIRS,
        gradient_calls=PAIRS * (len(ARMS) + len(TASKS)),
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        selection=False,
        dev_scored=False,
        **{k: tpl[k] for k in ("factory", "sequence_result", "snapshot", "origins")},
        **{
            k: prev[k]
            for k in (
                "train",
                "source",
                "trajectory",
                "first_comparison",
                "cublas_workspace_config",
                "start_dev",
                "execution",
                "basis",
                "raw",
                "axes",
                "data_result",
                "scale_result",
                "first_later_issue_ns",
            )
        },
    )


def schedule(t):
    need(np.all(np.diff(t) >= base.task.TICK), "TRANSFER_CLOCK")
    pairs = []
    last = None
    for month, sl in w._issue_months(t, YEAR).items():
        edges = np.linspace(sl.start, sl.stop, 5, dtype=np.int64)
        for lo, end in zip(edges[:-1], edges[1:], strict=True):
            left = slice(int(lo), int(lo) + a.B)
            right = slice(left.stop + EMBARGO, left.stop + EMBARGO + a.B)
            need(
                right.stop <= end
                and (last is None or t[left.start] > last)
                and t[left.stop - 1] + GAP < t[right.start],
                "TRANSFER_OVERLAP",
            )
            last = t[right.stop - 1] + GAP
            pairs.append((month, left, right))
    need(len(pairs) == PAIRS, "TRANSFER_MONTHS")
    return pairs


def losses(out, y, clock, ordered):
    first, opp, close = path.terms(out, *y, clock, nominal_batch_rows=a.B)
    side = y[-1]
    raw = F.cross_entropy(
        out.close.double().transpose(1, 2), side, ignore_index=-1, reduction="none"
    ) / (a.B * path.H)
    before, at, later = (
        raw[:, : g.AT].sum(),
        raw[:, g.AT].sum(),
        raw[:, g.AT + 1 :].sum(),
    )
    need(torch.allclose(before + at + later, close, atol=1e-12, rtol=0), "TRANSFER_SUM")
    if ordered is None:
        fixed = first + opp
        return (
            fixed + close,
            fixed + g.NEAR * (before + at) + g.FAR * later,
            fixed + before + later,
            fixed + g.NEAR * before + g.FAR * later,
        )
    target = side[:, g.AT]
    up, down = target == 1, target == 2
    gap = out.close[:, g.AT, 1].double() - out.close[:, g.AT, 2].double()
    loss = (
        F.binary_cross_entropy_with_logits(gap, up.double(), reduction="none")
        * (target > 0)
        / a.B
    )
    need(up.any() and down.any() and (ordered & (target > 0)).any(), "TRANSFER_SUPPORT")
    return (
        loss.sum(),
        loss[up].sum(),
        loss[down].sum(),
        loss[ordered].sum(),
        gap[down].mean() - gap[up].mean(),
        first,
        opp,
        later,
    )


def level_loss(out, clock):
    issued = clock[:, 0] & clock[:, g.AT]
    need(issued.any(), "TRANSFER_ISSUED")
    logits = out.close[:, g.AT].double()
    return (logits[issued, 2] - logits[issued, 1]).mean()


def gradients(layer, head, x, y, clock, ordered, hidden, *, level=False):
    weights = [
        p.detach().clone().requires_grad_(True) for p in (layer.weight, layer.bias)
    ]
    z = F.linear(x, *weights)
    u = F.gelu(z)
    need(torch.allclose(u, hidden, rtol=2e-5, atol=5e-6), "TRANSFER_PROJECT")
    out = head(u)
    costs = losses(out, y, clock, ordered)
    if level:
        costs = (costs[:1] if ordered is None else costs) + (level_loss(out, clock),)
    vectors = []
    for i, v in enumerate(costs):
        dw, db = torch.autograd.grad(v, weights, retain_graph=i + 1 < len(costs))
        vectors.append(torch.cat((dw, db[:, None]), 1).double())
    with torch.no_grad():
        m = g.manual(head, out, y, clock)
        if ordered is None:
            first, opp, early, at, late, _ = m.unbind(1)
            ref = first + opp + g.NEAR * (early + at) + g.FAR * late
            check = vectors[1]
            if level:
                ref = first + opp + early + at + late
                check = vectors[0]
        else:
            ref = m[:, 5]
            check = vectors[0]
            need(
                torch.allclose(check, vectors[1] + vectors[2], rtol=1e-4, atol=2e-8),
                "TRANSFER_SPLIT",
            )
        q = z.double()
        slope = torch.special.ndtr(q) + q * torch.exp(-0.5 * q.square()) / np.sqrt(
            2 * np.pi
        )
        exact = (ref * slope).T @ F.pad(x.double(), (0, 1), value=1.0)
        error = (check - exact).abs().max().item()
        need(torch.allclose(check, exact, atol=2e-8, rtol=1e-4), "TRANSFER_BACKWARD")
        if level:
            issued = clock[:, 0] & clock[:, g.AT]
            r = head.close_weight.double().reshape(path.H, 3, -1)[g.AT]
            d = (r[2] - r[1]) * issued[:, None] / issued.sum()
            expected = (d * slope).T @ F.pad(x.double(), (0, 1), value=1.0)
            error = max(error, (vectors[-1] - expected).abs().max().item())
            need(
                torch.allclose(vectors[-1], expected, atol=2e-8, rtol=1e-4),
                "TRANSFER_LEVEL",
            )
        mat = torch.stack(vectors).flatten(1)
        need(
            torch.isfinite(mat).all() and (mat.norm(dim=1) > 0).all(), "TRANSFER_FINITE"
        )
        return mat, error


def batch(model, provider, record, y, clock, sl, probe, *, level=False):
    layer = model.backbone.entry_q_joint_in
    rows = record["rows"][sl]
    captured = []

    def capture(module, args, out):
        if args[0].ndim == 3:
            need(args[0].shape[1:] == (5, 512), "TRANSFER_JOINT")
            captured.append(args[0][:, 0].contiguous())

    with torch.no_grad():
        handle = layer.register_forward_hook(capture)
        try:
            data = {
                k: torch.from_numpy(v).to("cuda:0")
                for k, v in provider.gather(rows, max_rows=a.B).items()
            }
            out, hid = model(**data)
        finally:
            handle.remove()
        forecasts = base.issue_values({"sequence": out}, clock[sl])
        errors = [np.abs(hid[:, 0].cpu().numpy() - record["hidden"][sl]).max()]
        for k, tag in (
            ("gap", "raw"),
            ("close", "probs"),
            ("first", "first"),
            ("turn", "turn"),
        ):
            pred = forecasts["sequence_" + k]
            if k in ("gap", "close"):
                pred = pred[:, g.AT]
            errors.append(np.abs(pred - record[tag][sl]).max())
        need(
            len(captured) == 1 and np.isfinite(errors).all() and max(errors) < 5e-6,
            "TRANSFER_REPLAY",
        )
    labels = [v[sl].to("cuda:0") for v in y]
    labels[-2:] = [v.long() for v in labels[-2:]]
    ordered = (
        torch.from_numpy(np.isin(record["state"][sl], (5, 6))).to("cuda:0")
        if probe
        else None
    )
    mat, err = gradients(
        layer,
        model.readout,
        captured[0],
        labels,
        clock[sl].to("cuda:0"),
        ordered,
        hid[:, 0],
        level=level,
    )
    return mat, float(max(errors)), err


def effects(source, probe):
    norms = source.norm(dim=1)
    score = (source / norms[:, None]) @ probe.T
    need(
        torch.isfinite(score).all() and score.shape == (len(ARMS), len(TASKS)),
        "TRANSFER_EFFECTS",
    )
    return score.cpu().tolist(), norms.cpu().tolist()


def interval(delta):
    monthly = delta.reshape(12, 4).mean(1)
    blocks = (monthly + np.roll(monthly, -1) + np.roll(monthly, -2)) / 3
    samples = blocks[np.asarray(list(product(range(12), repeat=4)))].mean(1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def verdict(rows):
    v = np.asarray([z["scores"] for z in rows])
    need(
        v.shape == (48, 4, 8)
        and np.isfinite(v).all()
        and np.allclose(v[:, :, 0], v[:, :, 1] + v[:, :, 2], atol=1e-7, rtol=1e-4),
        "TRANSFER_VALUES",
    )
    means = v.mean(0)
    delta = v[:, 1, 0] - v[:, 0, 0]
    months = int((delta.reshape(12, 4).mean(1) > 0).sum())
    ci = interval(delta)
    checks = {
        task: bool(means[1, i] >= means[0, i] if i >= 5 else means[1, i] > means[0, i])
        for i, task in enumerate(TASKS)
    }
    for i in (0, 4):
        checks[TASKS[i] + "_positive"] = bool(means[1, i] > 0)
        checks[TASKS[i] + "_omit"] = bool(means[3, i] > max(0.0, means[2, i]))
    checks.update(months=months >= 9, q4=bool(delta[-12:].mean() > 0), block=ci[0] > 0)
    return dict(
        checks=checks,
        all_pass=all(checks.values()),
        months=months,
        q4=float(delta[-12:].mean()),
        interval=ci,
        means={
            k: dict(zip(TASKS, row.tolist(), strict=True))
            for k, row in zip(ARMS, means, strict=True)
        },
    )


def check_result(out, p):
    rows = out["pairs"]
    need(
        p["protocol"] == protocol()
        and p["years"] == [YEAR]
        and p["maximum_invocations"] == 1
        and not out["outputs"]
        and out["decision"] == verdict(rows)
        and out["checkpoint_sha256"] == base.FINAL
        and out["model_weights_unchanged"]
        and out["native_forwards"]
        == p["maximum_native_forwards"]
        == out["readout_replays"]
        == p["readout_replays"]
        == 2 * len(rows)
        == 96
        and out["gradient_calls"] == p["gradient_calls"] == 576
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "test_data_used",
                "training_authorized",
                "selection",
                "scaling_authorized",
                "economic_edge_proven",
                "dev_scored",
            )
        ),
        "TRANSFER_RESULT",
    )
    last = 0
    for i, z in enumerate(rows):
        x, y, u, v = z["times"]
        need(
            z["month"] == f"2024-{i // 4 + 1:02d}"
            and last < x < y
            and y + GAP < u < v
            and v + GAP < p["start_dev"]
            and 0 <= z["pred_error"] < 5e-6
            and 0 <= z["grad_error"] < 1e-5
            and 0 < z["ordered"] <= z["up"] + z["down"] <= a.B
            and min(z["up"], z["down"]) > 0
            and len(z["norms"]) == 4
            and all(np.isfinite(n) and n > 0 for n in z["norms"]),
            "TRANSFER_PAIRS",
        )
        last = v + GAP
    return True


def measure_pairs(p, guard, *, level_effects=None):
    refs = base.checked_reference(p)
    origins, provider, *remaining = w.build(p, guard)
    del remaining
    models, opts = base.post.twins(origins, refs)
    rec = read(p["train"])["outputs"][w.CHECKPOINT]
    arrays = a.load_named(rec["arrays"], guard, tuple(rec["array_headers"]))
    w.restore(models, opts, arrays, base.ep.STEPS, p["trajectory"], base.FINAL)
    del arrays
    model = models["sequence"].eval()
    layer = model.backbone.entry_q_joint_in
    need(
        layer.weight.requires_grad
        and layer.bias.requires_grad
        and torch.is_grad_enabled()
        and not torch.backends.cuda.matmul.allow_tf32,
        "TRANSFER_LAYER",
    )
    item = read(p["source"])["outputs"][FILE]
    record = a.load_named(p["inputs"][FILE], guard, tuple(item["array_headers"]))
    t = record["issue"]
    pairs = schedule(t)
    pack, y, clock, state = base.truth(
        p, guard, YEAR, base.task.native_train_tape(p, guard)
    )
    side = record["side"]
    need(
        all(
            hashlib.sha256(v.tobytes()).hexdigest()
            == item["array_headers"][k]["sha256"]
            for k, v in record.items()
        )
        and np.array_equal(provider.issue_ns[record["rows"]], t)
        and np.array_equal(pack["source_rows"], record["rows"])
        and np.array_equal(pack["issue_ns"], t)
        and np.array_equal(state, record["state"])
        and np.array_equal(side, y[-1][:, g.AT].numpy())
        and np.array_equal(record["issued"], (clock[:, 0] & clock[:, g.AT]).numpy())
        and t[-1] + GAP < p["start_dev"],
        "TRANSFER_INPUT",
    )
    rows = []
    level = level_effects is not None
    compare = level_effects if level else effects
    for month, left, right in pairs:
        source, e1, b1 = batch(
            model, provider, record, y, clock, left, False, level=level
        )
        probe, e2, b2 = batch(
            model, provider, record, y, clock, right, True, level=level
        )
        scores, norms = compare(source, probe)
        target = side[right]
        rows.append(
            dict(
                month=month,
                times=[
                    int(t[k])
                    for k in (left.start, left.stop - 1, right.start, right.stop - 1)
                ],
                up=int((target == 1).sum()),
                down=int((target == 2).sum()),
                ordered=int((np.isin(state[right], (5, 6)) & (target > 0)).sum()),
                pred_error=max(e1, e2),
                grad_error=max(b1, b2),
                scores=scores,
                norms=norms,
            )
        )
    need(
        w.digest(w.snapshot(models, opts, base.ep.STEPS, p["trajectory"])) == base.FINAL
        and all(p.grad is None for m in models.values() for p in m.parameters()),
        "TRANSFER_UNCHANGED",
    )
    return rows


def measure(p, guard):
    rows = measure_pairs(p, guard)
    out = dict(
        pairs=rows,
        decision=verdict(rows),
        outputs={},
        checkpoint_sha256=base.FINAL,
        model_weights_unchanged=True,
        native_forwards=len(rows) * 2,
        readout_replays=len(rows) * 2,
        gradient_calls=len(rows) * (len(ARMS) + len(TASKS)),
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
