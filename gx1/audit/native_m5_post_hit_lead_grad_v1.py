"""Frozen TRAIN gradient transfer from other closing leads into +60 direction."""

import hashlib

import numpy as np
import torch
from torch.nn import functional as F
from gx1.audit import native_m5_post_hit_di_scale_v1 as prev_job

walk = prev_job.walk
a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
base, d = walk.base, walk.d
path = base.path
NAME = "M5_FIRST_PASSAGE_POST_HIT_LEAD_GRAD_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = prev_job.NAME
PARENT = dict(
    path=str(prev_job.ROOT / "TERMINAL.json"),
    sha256="191ed8f81cbc058f411c8fd415de6839781c915645b37005fc8312549e615e11",
)
YEARS = tuple(a.TRAIN)
FILES = tuple(f"CLOSE_LEVEL_{yr}.npz" for yr in YEARS)
COUNT = 1109
AT = 11
PARTS = ("first", "opposite", "before", "at", "later", "direction")
NEAR = path.H / (2 * (AT + 1))
FAR = path.H / (2 * (path.H - AT - 1))


def protocol():
    return dict(
        years=list(YEARS),
        primary=2024,
        anchor=5,
        horizon=60,
        parts=list(PARTS),
        question="Do the 276 later close leads dominate the direction gradient at the common hidden state? Does first-hour emphasis improve local alignment beyond self-weighting?",
        sample="Frozen step 1109. Restore actual sequence readout and replay its saved 128-D input. Validate all TRAIN labels on the market clock, first, ordered and raw +60 forecasts. No backbone forward or optimizer step.",
        weights=dict(early=NEAR, later=FAR, denominator=path.H * a.B),
        control="Equal 1/288 weights. Trial assigns half nominal mass to each band (+5 through +60 and +65 through +1440). Missing outcomes have zero gradient and do not change the divisor. Keep the two passage losses unchanged.",
        measure="Positive cosine with conditional higher/lower gradient at +60 means local descent. Compare full and leave-exact-lead-out totals on equal norms. Positive cosine does not imply useful rankings on other rows. Report late and early norms, signed contributions, first and opposite, both sides, ordered rows, months, hourly and Q4.",
        gates="Require stronger full and leave-out directional alignment in every TRAIN year, both sides and ordered events in 2024, Q4 and hourly 2024 and at least nine months in 2024. Preserve positive first, opposite and late alignment over whole years. Reject any failure. Passing only qualifies further study on shared parameters.",
        limitation="Local derivatives in hidden coordinates on reused TRAIN. No parameter Jacobian, optimizer, out-of-sample or economic claim.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    node = p["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_di_scale"]
    t = read(PARENT)
    prev = read(t["plan"], prev_job.PLAN)
    out = read(t["result"], prev_job.ROOT / "RESULT.json")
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
        and q["source_commit"] == head == live["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS,
        "LEAD_GRAD_SOURCE",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == ev["terminal"] == PARENT
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["status"] == "COMPLETE"
        and t["source_unchanged"]
        and out["source_unchanged"]
        and t["exit_code"]
        == t["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                lane["training_authorized"],
                lane["execution_authorized"],
                t["test_data_used"],
                t["relaunch_allowed"],
                out["decision"]["all_pass"],
            )
        )
        and t["plan"] == out["plan"] == ev["plan"] == lane["plan"]
        and t["claim"] == out["claim"] == lane["claim"]
        and t["result"] == ev["result"] == lane["result"]
        and lane["final_archive"] == ev["final_archive"]
        and t["plan"]["sha256"]
        == "d67ab5edb7f2130999033b676b848a71ac543672204f02de565f004e3bb00e1d"
        and t["result"]["sha256"]
        == "5a3c86f9ea095f43c5783c58d3036e45bf4e8a88ea231e1b51f4fa7ae00c8db5"
        and lane["final_archive"]["sha256"]
        == "92665ad7653a3a7b5c12ec46e96c626e2c84b7ec28f90174bab070fcbe17e8e8"
        and sum(
            not v
            for checks in out["decision"]["checks"].values()
            for v in checks.values()
        )
        == 24
        and prev_job.check_result(out, prev),
        "LEAD_GRAD_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    evs = goal["evidence"]
    train, source = (evs[k]["result"] for k in ("post_hit_pepoch", "post_hit_level"))
    epoch, archive = read(train), read(source)
    tpl = read(epoch["plan"])
    tr = epoch["trajectory"]
    need(
        train["sha256"]
        == "ce0e986378a038d7e6e1c2ad188a18bffe720fa3d7c272c48e6cbc215108aed9"
        and source["sha256"]
        == "fa4a5ba109c394093ee8f4b7091524d95247efeb7abfd4fbed710970c9b3a002"
        and tr == tpl["trajectory"]
        and tr["inputs"] == tpl["inputs"]
        and tr["visits"] == base.ep.visits(tpl["basis"])
        and tpl["first_later_issue_ns"]
        == prev["start_dev"]
        <= a.first.hit.TEST_START_NS
        and tpl["axes"] == prev["axes"]
        and set(tpl["axes"]) == set(map(str, YEARS))
        and max(z["last_target_maturity_ns"] for z in tpl["axes"].values())
        < prev["start_dev"]
        and epoch["final_sha256"] == archive["checkpoint_sha256"] == base.FINAL
        and epoch["cursor"] == len(tr["visits"]) == COUNT
        and epoch["rows"] == 283363
        and path.H == 288
        and path.risk.HORIZONS[AT] == 60
        and a.B == 256
        and all(not e["test_data_used"] for e in (epoch, archive)),
        "LEAD_GRAD_AXIS",
    )
    inputs = {k: tr["inputs"][k] for k in (*map(str, YEARS), *a.TARGETS, "raw_tape")}
    inputs[w.CHECKPOINT] = epoch["outputs"][w.CHECKPOINT]["arrays"]
    inputs.update({f: archive["outputs"][f]["arrays"] for f in FILES})
    proof = [
        ref(RUNTIME),
        train,
        source,
        epoch["plan"],
        archive["plan"],
        tr["initial_result"],
        tpl["scale_result"],
        tpl["data_result"],
    ]
    need(
        len(inputs) == len({v["path"] for v in inputs.values()}) == 14
        and all(h.typed(item).is_file() for item in inputs.values())
        and all(ref(h.typed(v)) == v for v in proof),
        "LEAD_GRAD_BIND",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        protocol=protocol(),
        evidence=proof,
        output_root=str(ROOT),
        source=source,
        train=train,
        start_dev=prev["start_dev"],
        first_comparison=prev["first_comparison"],
        execution=prev["execution"],
        inputs=inputs,
        output_names=[],
        years=list(YEARS),
        maximum_invocations=1,
        maximum_native_forwards=0,
        readout_forwards=COUNT,
        gradient_calls=7 * COUNT,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
        **{
            k: tpl[k]
            for k in (
                "basis",
                "raw",
                "axes",
                "data_result",
                "scale_result",
                "first_later_issue_ns",
                "trajectory",
            )
        },
    )


def restore(p, state):
    tr = p["trajectory"]
    refs, _, _ = base.task.year_reference(p, read(tr["initial_result"])["labels"])
    need(
        w.digest({k: z.numpy() for k, z in refs.items()}) == tr["reference_sha256"],
        "LEAD_GRAD_PRIOR",
    )
    prefix = "sequence_model_readout__"
    values = {
        k[len(prefix) :].replace("__", "."): torch.from_numpy(v)
        for k, v in state.items()
        if k.startswith(prefix)
    }
    head = path.PathReadout(128, values["train_counts"], **refs)
    need(
        all(
            torch.equal(head.state_dict()[k], values[k])
            for k in ("train_counts", "base_logits", "close_base", "opposite.reference")
        ),
        "LEAD_GRAD_BASE",
    )
    head.load_state_dict(values, strict=True)
    return head.eval().requires_grad_(False).to("cuda:0")


def categorical(logits, labels, keep):
    hot = F.one_hot(labels.clamp_min(0), logits.shape[-1])
    return (logits.double().softmax(-1) - hot) * keep[:, :, None]


def time_vjp(delta, weight):
    inv = torch.arange(
        1, delta.shape[1] + 1, device=delta.device, dtype=torch.float64
    ).reciprocal()
    early = (delta * inv[None, :, None]).sum(1)
    return torch.cat((early, delta.sum(1) - early), 1) @ weight.double() / a.B


@torch.no_grad()
def manual(head, out, y, clock):
    end, hit, seen, cross, side = y
    take, truth = path.risk._observed(end, hit, clock)
    first = time_vjp(categorical(out.first, truth, take), head.weight)
    take, event = path.ordered.observed(end, hit, clock, seen, cross)
    opposite = time_vjp(
        (out.opposite.double().sigmoid() - event.double()) * take, head.opposite.weight
    )
    weights = head.close_weight.double().reshape(path.H, 3, -1)
    delta = categorical(out.close, side, side >= 0)

    def impact(sl):
        return delta[:, sl].flatten(1) @ weights[sl].flatten(0, 1) / (a.B * path.H)

    gap = out.close[:, AT, 1].double() - out.close[:, AT, 2].double()
    target = side[:, AT]
    d = (gap.sigmoid() - (target == 1).double()) * (target > 0)
    direction = d[:, None] * (weights[AT, 1] - weights[AT, 2]) / a.B
    return torch.stack(
        (
            first,
            opposite,
            impact(slice(AT)),
            impact(slice(AT, AT + 1)),
            impact(slice(AT + 1, None)),
            direction,
        ),
        1,
    )


def gradient(head, hidden, y, clock):
    need(
        not head.training
        and not any(v.requires_grad for v in head.parameters())
        and hidden.dtype == torch.float32,
        "LEAD_GRAD_FROZEN",
    )
    h = hidden.detach().requires_grad_(True)
    out = head(h)
    cost = path.terms(out, *y, clock, nominal_batch_rows=a.B)
    side = y[-1]
    units = F.cross_entropy(
        out.close.double().transpose(1, 2), side, ignore_index=-1, reduction="none"
    ) / (a.B * path.H)
    before, at, later = (
        units[:, :AT].sum(),
        units[:, AT].sum(),
        units[:, AT + 1 :].sum(),
    )
    need(
        torch.allclose(before + at + later, cost.close, atol=1e-12, rtol=0),
        "LEAD_GRAD_LOSS",
    )
    trial = NEAR * (before + at) + FAR * later
    z = out.close[:, AT, 1:].double()
    target = side[:, AT]
    direction = (
        F.cross_entropy(
            z, torch.where(target > 0, target - 1, -1), ignore_index=-1, reduction="sum"
        )
        / a.B
    )
    terms = (cost.first, cost.opposite, before, at, later, direction, trial)
    grads = torch.stack(
        [
            torch.autograd.grad(v, h, retain_graph=i + 1 < len(terms))[0]
            for i, v in enumerate(terms)
        ],
        1,
    ).double()
    expected = manual(head, out, y, clock)
    joined = NEAR * (expected[:, 2] + expected[:, 3]) + FAR * expected[:, 4]
    checked = torch.cat((expected, joined[:, None]), 1)
    err = (grads - checked).abs()
    need(
        torch.isfinite(grads).all()
        and (err <= 1e-9 + 2e-5 * checked.abs()).all()
        and (grads[target <= 0, 5] == 0).all()
        and (grads[target > 0, 5].abs().sum(1) > 0).all(),
        "LEAD_GRAD_VJP",
    )
    with torch.no_grad():
        gram = grads[:, :6] @ grads[:, :6].transpose(1, 2)
        values = base.issue_values({"sequence": out}, clock.cpu())
    return gram.cpu().numpy(), err.amax((0, 2)).cpu().numpy(), values


def geometry(matrix):
    need(
        matrix.shape == (6, 6)
        and np.isfinite(matrix).all()
        and np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-15),
        "LEAD_GRAD_GRAM",
    )
    first, opp, early, at, late, direction = np.eye(6)

    def norm(x):
        return float(np.sqrt(max(x @ matrix @ x, 0.0)))

    def cosine(x, y):
        den = norm(x) * norm(y)
        need(den > 0, "LEAD_GRAD_SUPPORT")
        return float(x @ matrix @ y / den)

    result = dict(
        near_norm=norm(early + at),
        later_norm=norm(late),
        target_norm=norm(direction),
        near_other=cosine(early, direction),
        later=cosine(late, direction),
    )
    for label, a0, b0 in (("equal", 1.0, 1.0), ("hour", NEAR, FAR)):
        other = a0 * early + b0 * late
        total = first + opp + other + a0 * at
        result[label] = dict(
            full=cosine(total, direction),
            without=cosine(first + opp + other, direction),
            other_close=cosine(other, direction),
            first=cosine(first, total),
            opposite=cosine(opp, total),
            later=cosine(late, total),
            total_norm=norm(total),
            close_norm=norm(other + a0 * at),
        )
    return result


def panel(grams, indices):
    need(len(indices) > 0, "LEAD_GRAD_EMPTY")
    matrix = grams[indices].sum(0)
    return dict(n=len(indices), gram=matrix.tolist(), **geometry(matrix))


def improved(v):
    return all(v["hour"][k] > v["equal"][k] for k in ("full", "without"))


def verdict(years):
    checks = {}
    for k, v in years.items():
        checks[k] = dict(
            align=improved(v["unequal"]),
            **{
                label: v["all"]["hour"][label] > 0
                for label in ("first", "opposite", "later")
            },
        )
    z = years["2024"]
    checks["2024"].update(
        **{key: improved(z[key]) for key in ("up", "down", "ordered", "q4", "hourly")},
        months=sum(improved(pg) for pg in z["months"].values()) >= 9,
    )
    return dict(checks=checks, all_pass=all(all(t.values()) for t in checks.values()))


def measure_year(p, guard, head, source, tape, year, name):
    item = source["outputs"][name]
    record = a.load_named(p["inputs"][name], guard, tuple(item["array_headers"]))
    pack, y, clock, state = base.truth(p, guard, year, tape)
    t = record["issue"]
    n = len(t)
    side = record["side"]
    need(
        all(
            hashlib.sha256(v.tobytes()).hexdigest()
            == item["array_headers"][k]["sha256"]
            for k, v in record.items()
        )
        and np.array_equal(pack["issue_ns"], t)
        and np.array_equal(pack["source_rows"], record["rows"])
        and np.array_equal(side, y[-1][:, AT].numpy())
        and np.array_equal(state, record["state"])
        and np.array_equal(record["issued"], (clock[:, 0] & clock[:, AT]).numpy())
        and record["hidden"].shape == (n, 128)
        and t[-1] + base.task.TICK * path.H < p["start_dev"],
        "LEAD_GRAD_TARGETS",
    )
    err = np.zeros(7)
    gaps = np.zeros(4)
    calls = 0
    blocks = []
    for sl in a.batches(n):
        end, hit, seen, cross, close = y
        values = tuple(v[sl].to("cuda:0") for v in (end, hit, seen, cross, close))
        labels = (*values[:3], values[3].long(), values[4].long())
        hidden = torch.from_numpy(record["hidden"][sl]).to("cuda:0")
        m, diff, forecast = gradient(head, hidden, labels, clock[sl].to("cuda:0"))
        compare = (
            forecast["sequence_gap"][:, AT],
            forecast["sequence_close"][:, AT],
            forecast["sequence_first"],
            forecast["sequence_turn"],
        )
        gaps = np.maximum(
            gaps,
            [
                np.max(np.abs(u - record[key][sl]))
                for u, key in zip(
                    compare, ("raw", "probs", "first", "turn"), strict=True
                )
            ],
        )
        err = np.maximum(err, diff)
        blocks.append(m)
        calls += 1
    grams = np.concatenate(blocks)
    need(
        grams.shape == (n, 6, 6) and gaps.max() < 5e-6 and err.max() < 1e-8,
        "LEAD_GRAD_PARITY",
    )
    rows = np.flatnonzero(record["issued"] & (side > 0))
    issued = np.flatnonzero(record["issued"])
    hourly = issued[list(d.s.spaced(t[issued]))]
    months = w._issue_months(t, year)
    need(
        (np.diff(t[hourly]) >= 60 * d.level.MINUTE).all()
        and np.array_equal(rows, np.flatnonzero(side > 0)),
        "LEAD_GRAD_ISSUES",
    )

    def at(indices):
        return panel(grams, indices)

    return dict(
        rows=n,
        calls=calls,
        max_prediction_error=gaps.tolist(),
        max_gradient_error=err.tolist(),
        all=at(np.arange(n)),
        unequal=at(rows),
        up=at(rows[side[rows] == 1]),
        down=at(rows[side[rows] == 2]),
        ordered=at(rows[np.isin(state[rows], (5, 6))]),
        hourly=at(hourly[side[hourly] > 0]),
        q4=at(rows[rows >= months[f"{year}-10"].start]),
        months={
            k: at(rows[(rows >= sl.start) & (rows < sl.stop)])
            for k, sl in months.items()
        },
    )


def check_result(out, p):
    years = out["years"]
    archive = read(p["source"])["years"]
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and out["checkpoint_sha256"] == base.FINAL
        and p["maximum_native_forwards"]
        == out["native_forwards"]
        == out["optimizer_updates"]
        == 0
        and set(years) == set(map(str, YEARS))
        and out["readout_forwards"]
        == p["readout_forwards"]
        == sum(z["calls"] for z in years.values())
        == COUNT
        and out["gradient_calls"] == p["gradient_calls"] == 7 * COUNT
        and out["model_weights_unchanged"]
        and not out["outputs"]
        and not any(
            out[k]
            for k in (
                "dev_scored",
                "selection",
                "training_authorized",
                "test_data_used",
                "scaling_authorized",
                "economic_edge_proven",
            )
        )
        and out["decision"] == verdict(years),
        "LEAD_GRAD_RESULT",
    )
    for k, v in years.items():
        truth = archive[k]["raw"]
        need(
            v["rows"] == v["all"]["n"] == archive[k]["rows"]
            and v["calls"] == (v["rows"] + a.B - 1) // a.B
            and v["unequal"]["n"] == truth["n"] == v["up"]["n"] + v["down"]["n"]
            and v["up"]["n"] == truth["up"]
            and v["ordered"]["n"] == archive[k]["both"]["raw"]["n"]
            and len(v["months"]) == 12
            and max(v["max_prediction_error"]) < 5e-6
            and max(v["max_gradient_error"]) < 1e-8,
            "LEAD_GRAD_COUNTS",
        )
        for sub in (
            v["all"],
            v["unequal"],
            v["up"],
            v["down"],
            v["ordered"],
            v["hourly"],
            v["q4"],
            *v["months"].values(),
        ):
            matrix = np.array(sub["gram"])
            need(
                sub["n"] > 0
                and all(sub[g] == z for g, z in geometry(matrix).items())
                and np.linalg.eigvalsh(matrix).min() >= -1e-12,
                "LEAD_GRAD_GEOMETRY",
            )
        for parts in ([v["up"], v["down"]], list(v["months"].values())):
            need(
                sum(pg["n"] for pg in parts) == truth["n"]
                and np.allclose(
                    np.sum([pg["gram"] for pg in parts], 0),
                    v["unequal"]["gram"],
                    rtol=1e-10,
                    atol=1e-13,
                ),
                "LEAD_GRAD_REDUCE",
            )
    return True


def measure(p, guard):
    a.reset()
    need(
        torch.is_grad_enabled() and not torch.backends.cuda.matmul.allow_tf32,
        "LEAD_GRAD_MODE",
    )
    archive = read(p["source"])
    epoch = read(p["train"])
    item = epoch["outputs"][w.CHECKPOINT]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    need(w.digest(state) == base.FINAL, "LEAD_GRAD_CHECKPOINT")
    head = restore(p, state)
    tape = base.task.native_train_tape(p, guard)
    years = {}
    for year, name in zip(YEARS, FILES, strict=True):
        v = measure_year(p, guard, head, archive, tape, year, name)
        years[str(year)] = v
        print(
            "LEAD_GRAD",
            year,
            v["rows"],
            v["calls"],
            max(v["max_prediction_error"]),
            max(v["max_gradient_error"]),
            flush=True,
        )
    need(
        w.digest(state) == base.FINAL
        and all(
            np.array_equal(
                v.cpu().numpy(),
                state["sequence_model_readout__" + k.replace(".", "__")],
            )
            for k, v in head.state_dict().items()
        )
        and all(not v.requires_grad and v.grad is None for v in head.parameters()),
        "LEAD_GRAD_FROZEN_END",
    )
    calls = sum(z["calls"] for z in years.values())
    out = dict(
        years=years,
        decision=verdict(years),
        outputs={},
        checkpoint_sha256=base.FINAL,
        model_weights_unchanged=True,
        native_forwards=0,
        readout_forwards=calls,
        gradient_calls=7 * calls,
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
