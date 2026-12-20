"""Frozen sequence side derivative with a single pre-2024 issue-time anchor."""

import hashlib
import math
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_pair_scale_v1 as parent

ta, ci, a, w, h = parent.parent, parent.ci, parent.a, parent.w, parent.h
need, read, ref = parent.need, parent.read, parent.ref
NAME = "M5_FIRST_PASSAGE_SIDE_ANCHOR_20261220_002"
ROOT = h.EVIDENCE / NAME
PLAN = ci.g.runner.side(NAME, "PLAN")
RUNTIME = ci.g.runner.side(NAME, "RUNTIME")
QUALIFICATION = ci.g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="064472081f8274c705ce7af2a67fe654026dbbae2b3c369a943b47ae754fc6ee",
)
MONTHS = parent.MONTHS
MODES = ("original", "anchored")


def plan():
    p = ta.initial.session.admission(NAME, PARENT, parent.NAME)
    old = read(p["parent_plan"])
    original = read(p["parent_result"])
    parent.check_result(original, old)
    prior = read(old["parent_plan"])
    reference = prior["parent_result"]
    runtime = ref(RUNTIME)
    live = read(runtime)
    ta.cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == p["source_commit"]
        and p["parent_result"]["sha256"]
        == "af65bb5a6c09b6d397e1867218457cc4225d28b6231f570d1f109b893dd0d515"
        and all(
            old[k] == p[k]
            for k in ("snapshot", "data_result", "timeframes", "horizons")
        )
        and old["proposal"]["optimizer"] == w.OPT
        and old["proposal"]["clip"] == w.CLIP
        and old["years"] == [2023, 2024]
        and old["evidence"][0] == old["runtime"]
        and old["axes"]["2023"]["rows"]
        == read(reference)["years"]["2023"]["rows"]
        == 70684
        and old["axes"]["2023"]["last_target_maturity_ns"]
        < old["axes"]["2024"]["first_issue_ns"]
        and old["specification"]["prior"]["function"]
        == prior["functions"][0]
        == a.risk.SHARED_FUNCTION,
        "ANCHOR_LINEAGE",
    )
    p.update(
        {
            k: old[k]
            for k in (
                "specification",
                "cohort",
                "scale_result",
                "execution",
                "proposal",
            )
        }
    )
    inputs = {
        k: v for k, v in old["inputs"].items() if k not in ("2024", "PASSAGE_2024.npz")
    }
    need(len(inputs) == 6 and not any("2024" in k for k in inputs), "ANCHOR_INPUTS")
    p.update(
        runtime=runtime,
        metadata={"runtime": live},
        years=[2023],
        inputs=inputs,
        axes={"2023": old["axes"]["2023"]},
        train_masks={"2023": old["train_masks"]["2023"]},
        evidence=[runtime, *old["evidence"][1:], old["parent_plan"], reference],
        timing_plan=old["parent_plan"],
        forward_result=reference,
        question="Can an issue-time level correction reduce conditional UP drift while preserving the small 2024 sequence separation?",
        mechanism="Replay the twelve original pooled AdamW probes. Subtract the unweighted mean +60 sequence slope on 2023 issues with an open opportunity and nonzero known current direction. No outcome filter. Apply one constant per source to archived conditional-side metrics only.",
        decision="Require reduced mean absolute shift and lower, negative mean conditional Brier and NLL slopes, positive mean separation and matched AUC above 0.5 in full 2024 and Q4, for all sources and each single omission. Report each quarter. No promotion.",
        maximum_native_forwards=12 * (a.B // w.MICRO) + 277,
        resources="96 guarded gradient probes and 277 ordered sequence forward batches. No raw 2024 panel or optimizer step.",
    )
    return p


def eligible(clock, sign):
    opened = a.risk._clock(clock)[:, : ci.ht.INDEX].any(1)
    need(
        sign.shape == (len(clock),) and np.isin(sign, [0, 1, 2, 3]).all(), "ANCHOR_SIGN"
    )
    return opened & torch.from_numpy(np.isin(sign, [0, 2]))


def anchor(hidden, clock, move, base, mask):
    raw = ci.changes(hidden, clock, move, False, base)
    opened = a.risk._clock(clock)[:, : ci.ht.INDEX].any(1)
    need(mask.any() and not (mask & ~opened).any(), "ANCHOR_SUPPORT")
    level = raw[mask].mean()
    q = (base[1].double() - base[2].double()).sigmoid()
    # Redistribute UP and DOWN only. The probability-weighted logit
    # perturbation is zero at both endpoints, preserving timing to first order.
    adj = torch.zeros_like(move[1])
    adj[1::4] = -level / q
    adj[2::4] = level / (1 - q)
    timing = (adj.view(2, 4) @ base.double().softmax(0)).abs().max()
    updated = ci.changes(hidden, clock, (move[0], move[1] + adj), False, base)
    error = (updated - raw + opened.double() * level).abs().max()
    need(
        torch.isfinite(raw).all()
        and float(timing) < 1e-14
        and float(error) < 1e-13
        and abs(float(updated[mask].mean())) < 1e-13,
        "ANCHOR_TRANSLATION",
    )
    return dict(level=float(level), max_error=float(error), timing_error=float(timing))


def translate(row, level, prior):
    gap = row["initial_up_gap"]
    rate = row["up"] / row["common"]
    scale = prior * (1 - prior)
    start = row["up_slope"]
    # The constant cancels from every pair difference, including ties.
    spread = rate * (1 - rate) * row["separation"]
    need(
        0 < prior < 1
        and 0 < rate < 1
        and abs(prior - rate - gap) < 1e-14
        and abs(row["brier"] - 2 * (gap * start - spread)) < 1e-14
        and abs(row["side_nll"] - row["brier"] / (2 * scale)) < 1e-14
        and math.isfinite(level),
        "ANCHOR_IDENTITY",
    )
    result = {}
    for mode, c in zip(MODES, (0.0, level), strict=True):
        slope = start - c
        result[mode] = dict(
            up_slope=slope,
            absolute_shift=abs(slope),
            abs_gap_slope=math.copysign(1.0, gap) * slope if gap else abs(slope),
            brier=row["brier"] - 2 * gap * c,
            side_nll=row["side_nll"] - gap * c / scale,
            separation=row["separation"],
            matched_auc=row["matched_auc"],
        )
    return result


def summarize(original, anchors, prior):
    table = {
        m: {
            y: translate(v, anchors[m]["level"], prior)
            for y, v in original["reports"][m]["original"]["sequence"].items()
        }
        for m in MONTHS
    }
    screens = {}
    for y in ta.WINDOWS:
        cases = {}
        for skip in (None, *MONTHS):
            chosen = [table[m][y] for m in MONTHS if m != skip]
            before, after = (
                {
                    k: math.fsum(v[mode][k] for v in chosen) / len(chosen)
                    for k in chosen[0][mode]
                }
                for mode in MODES
            )
            passed = (
                after["absolute_shift"] < before["absolute_shift"]
                and after["separation"] > 0
                and after["matched_auc"] > 0.5
                and all(after[k] < min(0.0, before[k]) for k in ("brier", "side_nll"))
            )
            cases[skip or "all"] = dict(original=before, anchored=after, passed=passed)
        screens[y] = cases
    return dict(
        by_source=table,
        screens=screens,
        passed=all(
            case["passed"] for y in parent.PRIMARY for case in screens[y].values()
        ),
    )


def check_result(out, p):
    old = read(p["parent_result"])
    expected = read(p["forward_result"])["years"]["2023"]
    need(
        out["optimizer_updates"] == 0
        and out["training_authorized"]
        is out["test_data_used"]
        is out["dev_scored"]
        is out["economic_edge_proven"]
        is False
        and out["outputs"] == {}
        and out["model_weights_unchanged"] is out["rng_unchanged"] is True
        and out["native_forwards"] == p["maximum_native_forwards"] == 373
        and out["gradient_calls_per_arm"] == 96
        and out["evaluation_batches"] == expected["batches"] == 277
        and out["hidden_sha256"] == expected["hidden_sha256"]
        and out["states"] == out["final_states"] == old["states"]
        and out["sources"] == old["sources"]
        and 0 < out["peak"] <= ta.cuda.core.LARGER_VRAM_MAX
        and 0 < out["eligible"] <= out["rows"] == expected["rows"] == 70684
        and set(out["anchors"]) == set(MONTHS)
        and all(
            0 <= v["max_error"] < 1e-13 and 0 <= v["timing_error"] < 1e-14
            for v in out["anchors"].values()
        )
        and out["reports"] == summarize(old, out["anchors"], out["prior"]),
        "ANCHOR_REPLAY",
    )
    return True


@torch.inference_mode()
def representations(model, provider, rows):
    wrapper = ta.parent.f.OrderedForward(provider, model, rows)
    features = []

    def capture(layer, args):
        features.append(args[0].cpu())

    hook = model.readout.register_forward_pre_hook(capture)
    try:
        for sl in a.batches(len(rows)):
            logits = wrapper(torch.from_numpy(rows[sl]))
            need(
                torch.equal(logits, wrapper.readout.base_logits.expand_as(logits)),
                "ANCHOR_INITIAL",
            )
    finally:
        hook.remove()
    need(
        wrapper.visits == len(features) and wrapper.offset == len(rows), "ANCHOR_ORDER"
    )
    return torch.cat(features), wrapper.hidden.hexdigest(), wrapper.visits


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    groups, provider, runtime = ta.build(p, guard, with_split=False)
    models = groups["pooled"]
    reference = read(p["timing_plan"])["proposal"]

    def digest():
        return w.digest(ci.state(models, reference))

    state = digest()
    old = read(p["parent_result"])
    need(state == old["states"], "ANCHOR_INITIAL")
    pack, target, clock = ta.partition(p, guard, provider, 2023)
    rows = pack["source_rows"]
    moves, sources = {}, {}
    for m, idx in zip(MONTHS, parent.indices(pack["issue_ns"]), strict=True):
        start, pair = ci.first_batch(
            models, (provider, pack, target, clock), index=idx, direction=parent.compare
        )
        sl = slice(idx * a.B, (idx + 1) * a.B)
        sources[m] = dict(
            batch_index=idx,
            rows_sha256=hashlib.sha256(rows[sl].tobytes()).hexdigest(),
            start=start,
            diagnostic={k: v["diagnostic"] for k, v in pair.items()},
        )
        moves[m] = pair["sequence"]["original"]
    need(
        sources == old["sources"]
        and digest() == state
        and all(
            not sub.training for model in models.values() for sub in model.modules()
        ),
        "ANCHOR_PROBES",
    )
    print("REPLAY", len(sources), flush=True)
    model = models["sequence"]
    hidden, sha, batches = representations(model, provider, rows)
    base = model.readout.base_logits.cpu()
    prior = float((base[1].double() - base[2].double()).sigmoid())
    mask = eligible(clock, pack["current_sign"])
    anchors = {m: anchor(hidden, clock, v, base, mask) for m, v in moves.items()}
    final = digest()
    need(
        state == final
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "ANCHOR_FROZEN",
    )
    calls = sum(row["start"]["sequence"]["calls"] for row in sources.values())
    out = dict(
        outputs={},
        sources=sources,
        prior=prior,
        anchors=anchors,
        rows=len(rows),
        eligible=int(mask.sum()),
        reports=summarize(old, anchors, prior),
        hidden_sha256=sha,
        states=state,
        final_states=final,
        model_weights_unchanged=True,
        rng_unchanged=True,
        gradient_calls_per_arm=calls,
        native_forwards=calls + batches,
        evaluation_batches=batches,
        peak=torch.cuda.max_memory_reserved(),
        runtime=runtime,
        optimizer_updates=0,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
        limits="Local derivatives only. A level shift cannot improve ranking. No fitted predictions, no validation or profit claim.",
    )
    check_result(out, p)
    return out
