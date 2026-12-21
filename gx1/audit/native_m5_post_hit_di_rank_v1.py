"""Frozen readout audit of the +60 M5-matched loss on TRAIN only."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_di_v1 as d
from gx1.models import native_m5_post_hit_di_rank_v1 as rank

a, w, h, need, read, ref = d.a, d.w, d.h, d.need, d.read, d.ref
base, r, c = d.base, d.r, d.c
NAME = "M5_FIRST_PASSAGE_POST_HIT_DI_RANK_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = d.NAME
PARENT = dict(
    path=str(d.ROOT / "TERMINAL.json"),
    sha256="92e1577b923cfaa208c194571d311bee3d7dd20e34a6f0558d20cc9e8cec0931",
)
FILES = c.src.FILES[: len(a.TRAIN)]


def protocol():
    return dict(
        trial="Add only the within-M5-sign pairwise logistic term to the sequence +60 lead. All existing losses, probabilities, support, chronological batches and nominal denominator unchanged.",
        pairs="Within original microbatch of 32, same nonzero last closed M5 DI sign and at least 60 minutes apart. Opposite observed unequal endpoints only. Capacity determined by eligible schedules before outcomes. Each unordered pair weighs two divided by larger eligible degree.",
        baseline="Step 1109, actual saved sequence hidden states, readout and targets. No network forward or update. Independent analytic gradient and complete TRAIN partitions with real tails.",
        screen="Compare unit negative readout gradients on 2021-23 against gradients of 2024 within-sign pairs, conditional log loss, Brier and ordered-pair closing log loss. Report both signs. Lower derivative is better. This is a local check at a checkpoint trained on all four years, not a fit or validation.",
        gate="Require exact support, finite analytic parity, zero group intercept gradient, nonzero feature contact, unchanged first and ordered supervision. No automatic scale. Review competing scores before any matched rehearsal.",
        anchor=5,
        horizon=60,
        nominal=a.B,
        micro=w.MICRO,
        denominator=rank.path.H * a.B,
        years=list(a.TRAIN),
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    base.recent.require_dev(goal)
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_di"]
    term = read(PARENT)
    prev = read(term["plan"], d.PLAN)
    out = read(term["result"])
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    q = read(ref(QUALIFICATION))
    first = goal["direction_program"]["first_comparison"]
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"] == first == prev["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["source_commit"] == head == live["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS,
        "DI_RANK_SOURCE",
    )
    need(
        lane["terminal"] == ev["terminal"] == PARENT
        and term["status"] == "COMPLETE"
        and term["source_unchanged"]
        and out["source_unchanged"]
        and term["exit_code"]
        == term["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                term["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
                lane["relaunch_allowed"],
            )
        )
        and term["plan"] == lane["plan"] == ev["plan"] == out["plan"]
        and term["result"] == lane["result"] == ev["result"]
        and term["result"]["sha256"]
        == "873e608f9178866ec3767ff5009ab57c5d8d4051a86a51d8a8d90dfc6eb4b2c5"
        and lane["final_archive"] == ev["final_archive"]
        and ev["lock"] == out["lock"]
        and out["lock"]["sha256"]
        == "1e31bb9234176bc3629d65d61a06604d386bd95650c30fd26179b896e376994d"
        and out["checkpoint_sha256"] == ev["checkpoint_sha256"]
        and d.check_result(out, prev),
        "DI_RANK_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], term["plan"], "FINAL", name=PARENT_NAME
    )
    train = goal["evidence"]["post_hit_pepoch"]["result"]
    checkpoint = read(train)
    archives = read(prev["source"])
    feat = prev["inputs"]["feature_archive"]
    snapshot = read(prev["snapshot"])
    need(
        train["sha256"]
        == "ce0e986378a038d7e6e1c2ad188a18bffe720fa3d7c272c48e6cbc215108aed9"
        and checkpoint["final_sha256"] == archives["checkpoint_sha256"] == base.FINAL
        and checkpoint["trajectory"]["visits"]
        == base.ep.visits(checkpoint["trajectory"]["basis"])
        and checkpoint["cursor"] == 1109
        and checkpoint["rows"] == 283363
        and prev["source"] == goal["evidence"]["post_hit_level"]["result"]
        and prev["snapshot"] == ev["feature_snapshot"]
        and feat == snapshot["archive"]
        and snapshot["timeframes"]["M5"]["columns"][rank.DI_INDEX] == "di_spread_signed"
        and rank.AT == c.src.AT == 11
        and rank.TICK == c.src.task.TICK
        and w.MICRO == 32
        and a.B == 256
        and rank.path.H == 288,
        "DI_RANK_BIND",
    )
    inputs = {k: archives["outputs"][k]["arrays"] for k in FILES}
    inputs.update(feature_archive=feat)
    inputs[w.CHECKPOINT] = checkpoint["outputs"][w.CHECKPOINT]["arrays"]
    need(
        all(h.typed(v).is_file() for v in inputs.values())
        and all(inputs[k] == prev["inputs"][k] for k in FILES),
        "DI_RANK_INPUTS",
    )
    proof = [
        ref(RUNTIME),
        train,
        prev["snapshot"],
        archives["plan"],
        prev["source"],
        out["lock"],
    ]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "DI_RANK_PROOF",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=term["plan"],
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        evidence=proof,
        protocol=protocol(),
        first_comparison=first,
        inputs=inputs,
        output_names=[],
        execution=prev["execution"],
        source=prev["source"],
        snapshot=prev["snapshot"],
        train=train,
        start_dev=prev["start_dev"],
        years=list(a.TRAIN),
        maximum_invocations=1,
        maximum_native_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        TEST_authorized=False,
        dev_scored=False,
    )


def oracle(gap, side, issued, t, di):
    """Independent chronological edge list and signed logistic derivatives."""
    i, j = np.triu_indices(len(t), 1)
    take = (
        issued[i] & issued[j] & (di[i] * di[j] > 0) & (t[j] - t[i] >= 3_600_000_000_000)
    )
    i, j = i[take], j[take]
    count = np.bincount(np.r_[i, j], minlength=len(t))
    keep = ((side[i] == 1) & (side[j] == 2)) | ((side[i] == 2) & (side[j] == 1))
    i, j = i[keep], j[keep]
    up = np.where(side[i] == 1, i, j)
    down = np.where(side[i] == 2, i, j)
    margin = gap[up] - gap[down]
    weight = 2.0 / np.maximum(count[up], count[down])
    amount = weight * np.exp(-np.logaddexp(0.0, margin))
    grad = np.bincount(down, weights=amount, minlength=len(t)) - np.bincount(
        up, weights=amount, minlength=len(t)
    )
    touch = np.bincount(np.r_[i, j], minlength=len(t)) > 0
    return float(weight @ np.logaddexp(0.0, -margin)), grad, touch, len(i)


def cell(logits, side, issued, t, di):
    x = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    loss, touch, total = rank.pairs(
        x,
        torch.tensor(side, dtype=torch.long),
        torch.tensor(issued),
        torch.tensor(t),
        torch.tensor(di),
        nominal_batch_rows=a.B,
    )
    scale = a.B * rank.path.H
    grad = torch.autograd.grad(loss * scale, x)[0].numpy()
    cost, z, seen, pairs = oracle(logits[:, 1] - logits[:, 2], side, issued, t, di)
    error = float(np.max(np.abs(grad - np.column_stack((np.zeros_like(z), z, -z)))))
    need(
        abs(loss.item() * scale - cost) < 1.0e-10
        and error < 1.0e-10
        and pairs == int(total)
        and np.array_equal(touch.numpy(), seen)
        and (grad[~seen] == 0).all()
        and np.max(abs(z)) <= 2 + 1.0e-12
        and all(abs(grad[di * sign > 0, 1].sum()) < 1.0e-10 for sign in (-1, 1)),
        "DI_RANK_AUTOGRAD",
    )
    return grad, seen, pairs, cost, error


def gradients(data, di, weight, intercept, visits):
    y, t, issued, hidden = (data[k] for k in ("side", "issue", "issued", "hidden"))
    gap = data["raw"]
    n = len(t)
    logits = hidden.astype(np.float64) @ weight.T + intercept
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(1, keepdims=True)
    error = float(np.max(abs(logits[:, 1] - logits[:, 2] - gap)))
    need(
        error < 1.0e-5 and np.allclose(prob, data["probs"], atol=1.0e-5, rtol=0),
        "DI_RANK_READOUT",
    )
    added = np.zeros_like(logits)
    touched = np.zeros(n, dtype=bool)
    loss = peak = 0.0
    cursor = pairs = micro = empty = 0
    for _, _, _, index, size in visits:
        need(index * a.B == cursor and size == min(n - cursor, a.B), "DI_RANK_VISIT")
        for start in range(cursor, cursor + size, w.MICRO):
            sl = slice(start, min(start + w.MICRO, cursor + size))
            added[sl], touched[sl], number, val, err = cell(
                logits[sl], y[sl], issued[sl], t[sl], di[sl]
            )
            pairs += number
            loss += val
            peak = max(peak, err)
            micro += 1
            empty += int(number == 0)
        cursor += size
    x = np.column_stack((hidden, np.ones(n)))

    def head(grad):
        return grad.T @ x

    known = y > 0
    original = prob.copy()
    original[y < 0] = 0
    valid = np.flatnonzero(y >= 0)
    original[valid, y[valid]] -= 1
    pair = head(added)
    contact = np.linalg.norm(added @ weight)
    need(
        cursor == n
        and pairs > 0
        and 0 < touched.sum() <= known.sum()
        and np.all((y[touched] > 0) & issued[touched])
        and not pair[0].any()
        and np.max(np.abs(pair[:, -1])) < 1.0e-8
        and np.isfinite(contact)
        and contact > 0
        and np.linalg.norm(pair) > 0,
        "DI_RANK_CONTACT",
    )
    target = y == 1
    probability = np.exp(-np.logaddexp(0.0, -gap))
    direction = np.where(known, probability - target, 0.0)

    def binary(u):
        return head(np.column_stack((np.zeros(n), u, -u)))

    parts = dict(
        base=head(original),
        pair=pair,
        side=binary(direction),
        brier=binary(2 * probability * (1 - probability) * direction),
        ordered=binary(direction * np.isin(data["state"], [5, 6])),
    )
    signals = {}
    for label, sgn in (("negative", -1), ("positive", 1)):
        mask = di * sgn > 0
        parts[label] = head(added * mask[:, None])
        parts[label + "_side"] = binary(direction * mask)
        signals[label] = dict(
            n=int((known & mask).sum()),
            up=int((target & mask).sum()),
            supported=int((touched & mask).sum()),
        )
    report = dict(
        rows=n,
        issued=int(issued.sum()),
        unequal=int(known.sum()),
        pairs=pairs,
        rows_with_pairs=int(touched.sum()),
        by_sign=signals,
        max_gradient_error=peak,
        max_logit_error=error,
        visits=len(visits),
        microbatches=micro,
        no_pairs=empty,
        auxiliary_loss_sum=loss / (rank.path.H * a.B),
        hidden_gradient_norm=float(contact / (rank.path.H * a.B)),
        head_bias_error=float(np.max(np.abs(pair[:, -1]))),
        head_gradient_norm=float(np.linalg.norm(pair) / (rank.path.H * a.B)),
    )
    return report, parts


def directions(matrices):
    """Fixed length gradient directions, no parameter assignment, AdamW or fitting."""
    train = {name: sum(d[name] for d in matrices[:-1]) for name in ("base", "pair")}
    val = matrices[-1]

    def unit(x):
        norm = np.linalg.norm(x)
        need(np.isfinite(norm) and norm > 0, "DI_RANK_NORM")
        return x / norm

    control = -unit(train["base"])
    alternate = -unit(train["base"] + train["pair"])
    readout = {}
    for k, grad in val.items():
        ref = unit(grad)
        a0 = float(np.vdot(ref, control))
        a1 = float(np.vdot(ref, alternate))
        readout[k] = dict(original=a0, candidate=a1, delta=a1 - a0)
    return readout


def check_result(out, p):
    years = out["years"]
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and p["years"] == list(a.TRAIN)
        and set(years) == set(map(str, a.TRAIN))
        and out["checkpoint_sha256"] == base.FINAL
        and sum(z["rows"] for z in years.values()) == 283363
        and sum(z["visits"] for z in years.values()) == 1109
        and sum(z["microbatches"] for z in years.values()) == out["gradient_calls"] > 0
        and out["optimizer_updates"] == out["native_forwards"] == 0
        and out["model_weights_unchanged"]
        and not out["outputs"]
        and out["training_authorized"]
        is out["dev_fit"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is out["selection"]
        is False,
        "DI_RANK_RESULT",
    )
    old = read(p["parent_result"])["years"]
    for k, v in years.items():
        need(
            v["issued"] == old[k]["issued"]
            and v["unequal"] == old[k]["all"]["n"]
            and v["rows_with_pairs"]
            == sum(z["supported"] for z in v["by_sign"].values())
            and all(
                z["n"] == old[k][side]["n"]
                and z["up"] == old[k][side]["up"]
                and 0 < z["supported"] <= z["n"]
                for side, z in v["by_sign"].items()
            )
            and v["max_gradient_error"] < 1.0e-10
            and v["max_logit_error"] < 1.0e-5
            and v["head_bias_error"] < 1.0e-8
            and v["hidden_gradient_norm"] > 0
            and v["head_gradient_norm"] > 0,
            "DI_RANK_PARITY",
        )
    need(
        set(out["directions"])
        == {
            "base",
            "pair",
            "side",
            "brier",
            "ordered",
            "positive",
            "negative",
            "positive_side",
            "negative_side",
        }
        and all(
            np.isfinite(list(x.values())).all()
            and x["candidate"] - x["original"] == x["delta"]
            for x in out["directions"].values()
        ),
        "DI_RANK_ANGLES",
    )
    return True


def measure(p, guard):
    archive = read(p["source"])
    epoch = read(p["train"])
    item = epoch["outputs"][w.CHECKPOINT]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    need(w.digest(state) == base.FINAL, "DI_RANK_STATE")

    def block(name):
        return state["sequence_model_readout__close_" + name].astype(np.float64)

    i = rank.AT
    weight = block("weight").reshape(288, 3, -1)[i]
    intercept = block("base")[i] + block("bias").reshape(288, 3)[i]
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    years = {}
    matrices = []
    for year, name in zip(a.TRAIN, FILES, strict=True):
        data = a.load_named(
            p["inputs"][name], guard, tuple(archive["outputs"][name]["array_headers"])
        )
        t = data["issue"]
        clk = a.clock(t)
        need(
            t[-1] + rank.TICK * rank.path.H
            < p["start_dev"]
            <= a.first.hit.TEST_START_NS
            and np.array_equal(provider.issue_ns[data["rows"]], t)
            and np.array_equal((clk[:, 0] & clk[:, i]).numpy(), data["issued"]),
            "DI_RANK_SCHEDULE",
        )
        ctx, _ = r.closed_context(provider, t, year)
        visits = [item for item in epoch["trajectory"]["visits"] if item[2] == year]
        report, m = gradients(data, ctx[:, 0, 0], weight, intercept, visits)
        years[str(year)] = report
        matrices.append(m)
        print(
            "DI_RANK_VERIFIED",
            year,
            report["rows_with_pairs"],
            report["pairs"],
            flush=True,
        )
    need(w.digest(state) == base.FINAL, "DI_RANK_WEIGHTS")
    result = dict(
        years=years,
        directions=directions(matrices),
        checkpoint_sha256=base.FINAL,
        outputs={},
        model_weights_unchanged=True,
        native_forwards=0,
        optimizer_updates=0,
        gradient_calls=sum(v["microbatches"] for v in years.values()),
        training_authorized=False,
        dev_scored=False,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        economic_edge_proven=False,
    )
    check_result(result, p)
    return result
