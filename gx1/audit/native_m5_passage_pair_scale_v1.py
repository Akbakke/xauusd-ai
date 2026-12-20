"""Frozen first-step comparison with one denominator per UP/DOWN coordinate pair."""

import hashlib
import math
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_timing_adamw_v1 as parent

ci, a, w, h = parent.ci, parent.a, parent.w, parent.h
need, read, ref = parent.need, parent.read, parent.ref
NAME = "M5_FIRST_PASSAGE_PAIR_SCALE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = ci.g.runner.side(NAME, "PLAN")
RUNTIME = ci.g.runner.side(NAME, "RUNTIME")
QUALIFICATION = ci.g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="59c2a239b8e856861f0c393dc36032842e6a7b224a86231b660a4267b44caa74",
)
MODES = ("original", "paired")
MONTHS = tuple(f"{m:02d}" for m in range(1, 13))
PRIMARY = ("2024", "Q4")
FIELDS = (
    "separation",
    "matched_auc",
    "brier",
    "side_nll",
    "abs_gap_slope",
    "up_slope",
    "prefix_slope",
    "hit_brier",
)


def plan():
    p = parent.initial.session.admission(NAME, PARENT, parent.NAME)
    old = read(p["parent_plan"])
    original = read(p["parent_result"])
    parent.check_result(original, old)
    runtime = ref(RUNTIME)
    live = read(runtime)
    parent.cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == p["source_commit"]
        and p["parent_result"]["sha256"]
        == "134c5b8ed0a5aff28dd4dcded1177ff8ad5b7ab924a75eb905c12df896d08676"
        and not original["qualifies_direction_screen"]
        and all(
            old[k] == p[k]
            for k in ("snapshot", "data_result", "timeframes", "horizons")
        )
        and old["proposal"]["batch_index"] == parent.INDEX
        and old["proposal"]["optimizer"] == w.OPT
        and old["proposal"]["clip"] == w.CLIP
        and old["years"] == [2023, 2024]
        and old["evidence"][0] == old["runtime"]
        and old["functions"][0] == a.risk.SHARED_FUNCTION,
        "PAIR_LINEAGE",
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
            )
        }
    )
    p.update(
        runtime=runtime,
        metadata={"runtime": live},
        evidence=[runtime, *old["evidence"][1:]],
        proposal={k: v for k, v in old["proposal"].items() if k != "batch_index"},
        sources="Last complete 256-row aligned batch ending in each UTC month in 2023. Independent first directions under the same end-2023 basis. Exact December replay.",
        question="Does sharing the AdamW denominator between UP and DOWN improve separation and rank without a worse UP shift?",
        mechanism="Only the two side rows per time endpoint, weights and biases. Pairwise mean second moment before bias correction and square root. Same clipped gradient, numerator, epsilon, LR, zero incoming moments.",
        decision="Apply the TIMING_ADAMW direction criteria to arithmetic means of the 12 source metrics in both models, full 2024 and Q4. Repeat omitting every one source. No ensembling, no fit or later scoring.",
        maximum_native_forwards=12 * (a.B // w.MICRO) + 278,
        resources="One guarded CUDA evaluation. 96 native gradient probes, 278 evaluation batches, 24 directions shared over each frozen representation.",
    )
    return p


def indices(issue):
    need(issue.ndim == 1 and np.all(np.diff(issue) > 0), "PAIR_CLOCK")
    ends = (
        issue[a.B - 1 :: a.B]
        .astype("datetime64[ns]")
        .astype("datetime64[M]")
        .astype(int)
    )
    need(
        np.all(ends // 12 + 1970 == 2023) and len(np.unique(ends)) == 12, "PAIR_MONTHS"
    )
    return [int(np.flatnonzero(ends % 12 == i)[-1]) for i in range(12)]


def pair(grad, original):
    """Keep the exact FP32 numerator. Pool second moments only within each pair."""
    b1, b2 = w.OPT["betas"]
    first = torch.lerp(torch.zeros_like(grad), grad, 1 - b1)
    second = torch.zeros_like(grad).addcmul(grad, grad, value=1 - b2)

    def step(v):
        den = v.sqrt() / math.sqrt(1 - b2) + w.OPT["eps"]
        return (
            torch.zeros_like(grad)
            .addcdiv(first, den, value=-w.OPT["lr"] / (1 - b1))
            .double()
            .cpu()
        )

    need(torch.equal(step(second), original), "PAIR_NUMERATOR")
    second = second.view(2, 4, -1)
    second[:, 1:3] = second[:, 1:3].mean(1, keepdim=True)
    alternative = step(second.view_as(grad))
    idx = [0, 3, 4, 7]
    need(torch.equal(alternative[idx], original[idx]), "PAIR_FIXED")
    side = grad.view(2, 4, -1)[:, 1:3].double().cpu()
    direct = (
        -w.OPT["lr"]
        * side
        / (side.square().mean(1, keepdim=True).sqrt() + w.OPT["eps"])
    )
    error = float((alternative.view(2, 4, -1)[:, 1:3] - direct).abs().max())
    need(error < 1e-10, "PAIR_MATH")
    return alternative, error


def compare(gw, gb):
    old, norm, scale = ci.proposal(gw, gb)
    grads = [v * scale for v in (gw, gb)]
    pairs = [pair(g, d) for g, d in zip(grads, old, strict=True)]
    new = tuple(d for d, _ in pairs)

    def sides(tensors):
        return torch.cat(
            [
                v.cpu().double().reshape(2, 4, -1)[:, 1:3].transpose(0, 1).flatten(1)
                for v in tensors
            ],
            1,
        )

    g = sides(grads)
    same = (g[0] * g[1] > 0) & (g[0] != g[1])
    info = dict(
        pairs=g.shape[1],
        same_unequal=int(same.sum()),
        error=max(err for _, err in pairs),
    )
    for mode, move in zip(MODES, (old, new), strict=True):
        u, d = sides(move)
        info[mode] = dict(
            same_gap_sum=float((u - d)[same].abs().sum()),
            gap_sum=float((u - d).abs().sum()),
            equal_updates=int(((u == d) & same).sum()),
        )
    return dict(original=old, paired=new, diagnostic=info), norm, scale


def screens(reports):
    result = {}
    for arm in w.ARMS:
        result[arm] = {}
        for key in PRIMARY:
            cases = {}
            for skip in (None, *MONTHS):
                chosen = [m for m in MONTHS if m != skip]

                def mean(mode, metric):
                    return math.fsum(
                        reports[m][mode][arm][key][metric] for m in chosen
                    ) / len(chosen)

                means = [{k: mean(v, k) for k in FIELDS} for v in MODES]
                cases[skip or "all"] = dict(
                    zip(MODES, means, strict=True), passed=parent.improves(*means)
                )
            result[arm][key] = cases
    return result


def check_result(out, p):
    old = read(p["parent_result"])
    need(
        out["optimizer_updates"] == 0
        and out["training_authorized"]
        is out["test_data_used"]
        is out["dev_scored"]
        is out["economic_edge_proven"]
        is False
        and out["outputs"] == {}
        and out["model_weights_unchanged"] is out["rng_unchanged"] is True
        and out["native_forwards"] == p["maximum_native_forwards"] == 374
        and out["gradient_calls_per_arm"] == 96
        and out["states"] == out["final_states"] == old["states"]["pooled"]
        and out["sources"]["12"]["start"] == old["start"]["pooled"]
        and out["sources"]["12"]["rows_sha256"] == old["fit_rows_sha256"]
        and out["reports"]["12"]["original"] == old["reports"]["pooled"]
        and out["max_slope_error"] < 1e-11
        and 0 < out["peak"] <= parent.cuda.core.LARGER_VRAM_MAX
        and set(out["sources"]) == set(out["reports"]) == set(MONTHS)
        and out["screens"] == screens(out["reports"]),
        "PAIR_REPLAY",
    )
    template = old["reports"]["pooled"]["sequence"]
    for m in MONTHS:
        for arm in w.ARMS:
            row = out["sources"][m]
            need(
                row["start"][arm]["calls"] == 8
                and row["start"][arm]["cells"] > 0
                and row["diagnostic"][arm]["pairs"] == 258
                and row["diagnostic"][arm]["error"] < 1e-10,
                "PAIR_SUPPORT",
            )
            for mode in MODES:
                for y, k in template.items():
                    v = out["reports"][m][mode][arm][y]
                    need(
                        all(
                            v[t] == k[t]
                            for t in (
                                "issues",
                                "common",
                                "up",
                                "matched_pairs",
                                "initial_up_gap",
                                "prefix_nll",
                                "hit_probability",
                                "hit_rows",
                                "hit_count",
                            )
                        )
                        and np.isfinite(list(v.values())).all()
                        and v["matched_auc"]
                        == v["matched_wins2"] / (2 * v["matched_pairs"]),
                        "PAIR_SCORES",
                    )
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    groups, provider, runtime = parent.build(p, guard, with_split=False)
    models = groups["pooled"]
    reference = read(p["parent_plan"])["proposal"]

    def digest():
        return w.digest(ci.state(models, reference))

    state = digest()
    old = read(p["parent_result"])
    need(state == old["states"]["pooled"], "PAIR_INITIAL")
    first = parent.partition(p, guard, provider, 2023)
    starts = indices(first[0]["issue_ns"])
    need(starts[-1] == parent.INDEX, "PAIR_DECEMBER")
    moves, sources = {}, {}
    for month, idx in zip(MONTHS, starts, strict=True):
        start, pair_moves = ci.first_batch(
            models, (provider, *first), index=idx, direction=compare
        )
        s = slice(idx * a.B, (idx + 1) * a.B)
        sources[month] = dict(
            batch_index=idx,
            rows_sha256=hashlib.sha256(
                first[0]["source_rows"][s].tobytes()
            ).hexdigest(),
            start=start,
            diagnostic={arm: v["diagnostic"] for arm, v in pair_moves.items()},
        )
        for mode in MODES:
            moves[month, mode] = {arm: v[mode] for arm, v in pair_moves.items()}
    del first
    need(
        digest() == state
        and sources["12"]["start"] == old["start"]["pooled"]
        and all(not sub.training for m in models.values() for sub in m.modules()),
        "PAIR_PROPOSALS",
    )
    print("PAIRED", len(starts), flush=True)
    panel = parent.partition(p, guard, provider, 2024)
    values, batches, error = parent.evaluate(groups, moves, provider, *panel)
    reports = {month: {mode: values[month, mode] for mode in MODES} for month in MONTHS}
    final = digest()
    need(
        state == final
        and all(v.grad is None for m in models.values() for v in m.parameters()),
        "PAIR_FROZEN",
    )
    calls = sum(row["start"]["sequence"]["calls"] for row in sources.values())
    out = dict(
        outputs={},
        reports=reports,
        screens=screens(reports),
        states=state,
        final_states=final,
        model_weights_unchanged=True,
        rng_unchanged=True,
        sources=sources,
        gradient_calls_per_arm=calls,
        native_forwards=calls + batches,
        evaluation_batches=batches,
        max_slope_error=error,
        peak=torch.cuda.max_memory_reserved(),
        runtime=runtime,
        optimizer_updates=0,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
        limits="First-step TRAIN derivatives under the same end-2023 basis. No updated predictions or independent confirmation.",
    )
    check_result(out, p)
    return out
