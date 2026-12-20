"""Frozen TRAIN screen of an additional same-batch, same-lead ranking loss."""

import hashlib
import math
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_recent_v1 as parent
from gx1.audit import native_m5_passage_pair_scale_v1 as control

ta, ci, a, w, h = control.parent, control.ci, control.a, control.w, control.h
need, read, ref = control.need, control.read, control.ref
NAME = "M5_FIRST_PASSAGE_PAIR_RANK_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = ci.g.runner.side(NAME, "PLAN")
RUNTIME = ci.g.runner.side(NAME, "RUNTIME")
QUALIFICATION = ci.g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="95c1dbf2a80fea2dedb4ebaee87ad0d9a9419c9d9cfc46843186dd308215711b",
)
MONTHS = control.MONTHS
MODES = ("original", "rank")
FIELDS = control.FIELDS + ("month_auc", "timing_nll", "ambiguity_nll", "direction_nll")


def plan():
    p = ta.initial.session.admission(NAME, PARENT, parent.NAME)
    node = read(ref(h.POLICY))
    goal = node["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    prior = goal["evidence"]["passage_pair_scale"]
    previous = parent.replay.closed(node, control.NAME, prior["terminal"])
    old = read(prior["plan"], control.PLAN)
    live = read(ref(RUNTIME))
    ta.cuda.core.future_cuda_require_runtime(live)
    train = old["cohort"]["axes"]
    initial_contract = read(old["parent_plan"])["proposal"]
    need(
        goal["automatic_offline"]["train_on_train"] is True
        and goal["automatic_offline"]["train_on_dev"] is False
        and p["source_commit"] == live["source_commit"]
        and p["parent_result"]["sha256"]
        == "3eeb9b8156d7940aac91b0204ba902f2fbcb22333ce8bf94c6d3d61e25c8f745"
        and prior["result"] == read(prior["terminal"])["result"]
        and prior["result"]["sha256"]
        == "af65bb5a6c09b6d397e1867218457cc4225d28b6231f570d1f109b893dd0d515"
        and previous["plan"] == prior["plan"]
        and control.check_result(previous, old)
        and all(
            p[k] == old[k]
            for k in ("snapshot", "data_result", "timeframes", "horizons")
        )
        and initial_contract == dict(old["proposal"], batch_index=ta.INDEX)
        and old["proposal"]["optimizer"] == w.OPT
        and old["proposal"]["clip"] == w.CLIP
        and old["proposal"]["rows"] == a.B == 256
        and old["proposal"]["micro"] == w.MICRO == 32
        and old["proposal"]["previous_moments"] is False
        and old["specification"]["prior"]["function"] == a.risk.SHARED_FUNCTION
        and set(train) == {"2021", "2022", "2023"}
        and train["2023"] == old["axes"]["2023"]
        and max(x["last_target_maturity_ns"] for x in train.values())
        < old["axes"]["2024"]["first_issue_ns"]
        and old["years"] == [2023, 2024]
        and old["execution"]["guard_limits"] == ta.cuda.GUARD_LIMITS
        and set(old["inputs"])
        == {
            "2023",
            "2024",
            "PASSAGE_2023.npz",
            "PASSAGE_2024.npz",
            "feature_archive",
            ta.initial.prefix.OUTPUT,
            *ta.initial.STATES,
        },
        "PAIR_RANK_INPUTS",
    )
    p.update(
        {
            k: old[k]
            for k in (
                "years",
                "axes",
                "inputs",
                "specification",
                "cohort",
                "scale_result",
                "train_masks",
                "execution",
                "proposal",
                "sources",
                "maximum_native_forwards",
                "maximum_invocations",
            )
        }
    )
    p.update(
        runtime=ref(RUNTIME),
        metadata={"runtime": live},
        evidence=[
            ref(RUNTIME),
            *old["evidence"][1:],
            old["parent_plan"],
            old["parent_result"],
            prior["terminal"],
            prior["plan"],
            prior["result"],
        ],
        control_result=prior["result"],
        initial_contract=initial_contract,
        months=list(MONTHS),
        minutes=[60],
        selection=False,
        dev_scored=False,
        question="Does one pairwise direction term improve the initial sequence learning direction on later 2024 TRAIN without damaging calibration, timing or ambiguity?",
        mechanism="Retain full prefix NLL. Sequence only. Unique hits by +60, nonzero known last sign. Within the same 256 rows and exact elapsed lead, sum softplus(DOWN case margin minus UP case margin) over all opposite outcomes. Margin is the UP minus DOWN logit. Multiply each group sum by 2/group size and divide by 256. No future label enters predictions.",
        stop="Before evaluating 2024 require at least two leads with pairs and a majority of comparable rows paired per source. Require exact controls, improved positive separation and AUC above 0.5 and control within quarter and month at the same lead, lower negative Brier and direction log loss, no worse absolute calibration gap, absolute mean movement, timing NLL, ambiguity NLL and full prefix NLL slopes. Full 2024 and Q4 separately, mean of sources and each single omission. No refit, optimizer, DEV or TEST.",
        resources="96 shared microbatches and 278 evaluation batches. Twelve frozen full-batch ranking gradients only on the sequence readout. No training or outputs beyond the report.",
    )
    return p


def strata(target, clock, sign):
    """The observed lead is used for the loss only. Never pair unknown or ambiguous outcomes."""
    end, y = target
    use, labels = a.risk._observed(end, y, clock)
    last = torch.as_tensor(sign)
    need(last.shape == end.shape and ((last >= 0) & (last <= 3)).all(), "RANK_INPUT")
    valid = (last == 0) | (last == 2)
    groups = {}
    for idx in range(ci.ht.INDEX):
        keep = use[:, idx] & valid
        pos, neg = (torch.where(keep & (labels[:, idx] == side))[0] for side in (1, 2))
        if len(pos) + len(neg):
            groups[idx + 2] = (pos, neg)
    direct = valid & (end <= ci.ht.INDEX + 1) & ((y == 1) | (y == 2))
    need(
        sum(len(u) + len(d) for u, d in groups.values()) == int(direct.sum()),
        "RANK_COUNTS",
    )
    return groups


def population(groups):
    counts = {str(5 * j): [len(u), len(d)] for j, (u, d) in groups.items()}
    matched = [(u, d) for u, d in counts.values() if u * d]
    n = sum(u + d for u, d in counts.values())
    rows = sum(u + d for u, d in matched)
    return dict(
        counts=counts,
        eligible=n,
        paired=rows,
        pairs=sum(u * d for u, d in matched),
        passed=len(matched) >= 2 and rows * 2 > n,
    )


def rank_loss(hidden, weight, groups):
    """Exact log odds difference for the shared-time head. Both intercepts cancel."""
    need(weight.shape == (8, hidden.shape[1]) and len(hidden) == a.B, "RANK_SHAPE")
    delta = weight[1::4].double() - weight[2::4].double()
    margin = hidden.double() @ delta.T
    loss = margin.sum() * 0
    for j, (u, d) in groups.items():
        if len(u) and len(d):
            early = torch.tensor(j - 1, dtype=torch.float32).reciprocal()
            m = margin[:, 0] * early.double() + margin[:, 1] * (1 - early).double()
            loss = loss + torch.nn.functional.softplus(m[d, None] - m[u]).sum() * (
                2 / (len(u) + len(d))
            )
    return loss / a.B


def initial_gradient(hidden, weight, groups):
    need(not weight.count_nonzero() and not hidden.requires_grad, "RANK_INITIAL")
    loss = rank_loss(hidden, weight, groups)
    grad = torch.autograd.grad(loss, weight)[0]
    # At equal odds each UP row has slope -n_down/n, each DOWN row n_up/n.
    expected = torch.zeros_like(grad, dtype=torch.float64)
    support = 0.0
    for j, (u, d) in groups.items():
        n = len(u) + len(d)
        contrast = (
            hidden[d].double().sum(0) * len(u) - hidden[u].double().sum(0) * len(d)
        ) / (n * a.B)
        early = np.float32(1 / (j - 1))
        for k, t in ((1, early), (5, np.float32(1) - early)):
            expected[k] += float(t) * contrast
            expected[k + 1] -= float(t) * contrast
        support += 2 * len(u) * len(d) / n
    err = float((grad.double() - expected).abs().max())
    need(
        err < 1e-6
        and torch.isfinite(grad).all()
        and torch.equal(grad[1::4], -grad[2::4])
        and not grad[::4].count_nonzero()
        and not grad[3::4].count_nonzero()
        and abs(float(loss.detach()) - math.log(2) * support / a.B) < 1e-12,
        "RANK_GRADIENT",
    )
    return grad, dict(loss=float(loss.detach()), norm=float(grad.norm()), error=err)


def directions(models, data, index, groups):
    # Reuse the actual dropout representations. No second training-mode forward.
    hidden = []

    def capture(layer, args):
        hidden.append(args[0].detach().cpu())

    def proposal(gw, gb):
        base, norm, clip = ci.proposal(gw, gb)
        return (base, gw, gb), norm, clip

    head = models["sequence"].readout
    with head.register_forward_pre_hook(capture):
        start, parts = ci.first_batch(models, data, index=index, direction=proposal)
    x = torch.cat(hidden)
    need(
        hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        == start["sequence"]["hidden_sha256"]
        and not head.bias.count_nonzero(),
        "RANK_DROPOUT",
    )
    grad, audit = initial_gradient(
        x, head.weight.detach().cpu().requires_grad_(), groups
    )
    control_step = {k: v[0] for k, v in parts.items()}
    _, gw, gb = parts["sequence"]
    change, norm, clip = ci.proposal(gw + grad.to(gw), gb)
    candidate = dict(control_step, sequence=change)
    audit.update(clip=clip, combined_norm=norm)
    return start, audit, control_step, candidate


def passes(before, after):
    return (
        ta.improves(before, after)
        and after["month_auc"] > max(0.5, before["month_auc"])
        and all(
            after[k] <= before[k]
            for k in ("absolute_shift", "timing_nll", "ambiguity_nll", "prefix_slope")
        )
    )


def screens(reports):
    result = {}
    for window in ta.WINDOWS:
        cases = {}
        for skip in (None, *MONTHS):
            means = []
            for mode in MODES:
                rows = [
                    reports[m][mode]["sequence"][window] for m in MONTHS if m != skip
                ]
                avg = {k: math.fsum(v[k] for v in rows) / len(rows) for k in FIELDS}
                avg["absolute_shift"] = math.fsum(
                    abs(v["up_slope"]) for v in rows
                ) / len(rows)
                means.append(avg)
            cases[skip or "all"] = dict(
                original=means[0], rank=means[1], passed=passes(*means)
            )
        result[window] = cases
    return result


def check_result(out, p):
    previous = read(p["control_result"])
    need(
        out["optimizer_updates"] == 0
        and out["training_authorized"]
        is out["test_data_used"]
        is out["dev_scored"]
        is out["economic_edge_proven"]
        is False
        and out["model_weights_unchanged"] is out["rng_unchanged"] is True
        and out["states"] == out["final_states"] == previous["states"]
        and out["native_forwards"] == p["maximum_native_forwards"] == 374
        and out["evaluation_batches"] == 278
        and out["gradient_calls_per_arm"] == 96
        and out["additional_rank_gradients"] == 12
        and out["max_slope_error"] < 1e-11
        and 0 < out["peak"] <= ta.cuda.core.LARGER_VRAM_MAX
        and set(out["sources"]) == set(out["reports"]) == set(MONTHS),
        "RANK_RESULT",
    )
    for m in MONTHS:
        prev = previous["sources"][m]
        row = out["sources"][m]
        counts = row["support"]["counts"]
        need(
            all(row[k] == prev[k] for k in ("start", "batch_index", "rows_sha256"))
            and row["support"]
            == population(
                {int(k) // 5: (range(u), range(d)) for k, (u, d) in counts.items()}
            )
            and row["support"]["passed"]
            and row["gradient"]["error"] < 1e-6
            and row["gradient"]["norm"] > 0,
            "RANK_SOURCE",
        )
        both = out["reports"][m]
        need(both["original"]["compact"] == both["rank"]["compact"], "RANK_COMPACT")
        for arm in w.ARMS:
            for y in ta.WINDOWS:
                refrow = previous["reports"][m]["original"][arm][y]
                left, right = (both[k][arm][y] for k in MODES)
                need(
                    all(left[k] == v for k, v in refrow.items())
                    and all(
                        left[k] == right[k]
                        for k in (
                            "issues",
                            "common",
                            "up",
                            "matched_pairs",
                            "month_pairs",
                            "initial_up_gap",
                            "prefix_nll",
                            "hit_rows",
                            "hit_count",
                            "hit_probability",
                        )
                    ),
                    "RANK_REFERENCE",
                )
                for v in (left, right):
                    need(
                        np.isfinite(list(v.values())).all()
                        and v["matched_auc"]
                        == v["matched_wins2"] / (2 * v["matched_pairs"])
                        and v["month_auc"] == v["month_wins2"] / (2 * v["month_pairs"])
                        and abs(
                            sum(
                                v[k]
                                for k in (
                                    "timing_nll",
                                    "ambiguity_nll",
                                    "direction_nll",
                                )
                            )
                            - v["prefix_slope"]
                        )
                        < 1e-12,
                        "RANK_METRICS",
                    )
    need(out["screens"] == screens(out["reports"]), "RANK_SCREEN")
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    groups, provider, runtime = ta.build(p, guard, with_split=False)
    models = groups["pooled"]
    previous = read(p["control_result"])

    def digest():
        return w.digest(ci.state(models, p["initial_contract"]))

    state = digest()
    need(state == previous["states"], "RANK_INITIAL_ID")
    first = ta.partition(p, guard, provider, 2023)
    pack, target, clock = first
    starts = control.indices(pack["issue_ns"])
    sources, parts, moves = {}, {}, {}
    for m, idx in zip(MONTHS, starts, strict=True):
        sl = slice(idx * a.B, (idx + 1) * a.B)
        matched = strata(
            tuple(z[sl] for z in target), clock[sl], pack["current_sign"][sl]
        )
        rows = hashlib.sha256(pack["source_rows"][sl].tobytes()).hexdigest()
        support = population(matched)
        prev = previous["sources"][m]
        need(
            rows == prev["rows_sha256"]
            and idx == prev["batch_index"]
            and support["passed"],
            "RANK_SUPPORT_" + m,
        )
        sources[m] = dict(rows_sha256=rows, batch_index=idx, support=support)
        parts[m] = matched
    print(
        "PAIR_SUPPORT",
        sum(x["support"]["paired"] for x in sources.values()),
        flush=True,
    )
    for m, src in sources.items():
        start, audit, moves[m, "original"], moves[m, "rank"] = directions(
            models, (provider, *first), src["batch_index"], parts[m]
        )
        need(start == previous["sources"][m]["start"], "RANK_STEP")
        src.update(start=start, gradient=audit)
    del first, pack, target, clock
    need(
        state == digest()
        and all(
            not sub.training for model in models.values() for sub in model.modules()
        ),
        "RANK_REPLAY",
    )
    panel = ta.partition(p, guard, provider, 2024)
    values, batches, error = ta.evaluate(groups, moves, provider, *panel, details=True)
    reports = {m: {k: values[m, k] for k in MODES} for m in MONTHS}
    final = digest()
    need(
        final == state
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "RANK_FINAL",
    )
    calls = sum(v["start"]["sequence"]["calls"] for v in sources.values())
    out = dict(
        outputs={},
        states=state,
        final_states=final,
        runtime=runtime,
        sources=sources,
        reports=reports,
        screens=screens(reports),
        native_forwards=calls + batches,
        evaluation_batches=batches,
        gradient_calls_per_arm=calls,
        additional_rank_gradients=len(sources),
        max_slope_error=error,
        peak=torch.cuda.max_memory_reserved(),
        model_weights_unchanged=True,
        rng_unchanged=True,
        training_authorized=False,
        optimizer_updates=0,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        limits="Local TRAIN derivatives at the same frozen end-2023 INITIAL. Pair counts are dependent. No updated forecasts or independent evidence.",
    )
    check_result(out, p)
    return out
