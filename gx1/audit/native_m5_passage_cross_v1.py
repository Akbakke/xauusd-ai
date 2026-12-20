"""Matched 2 by 2 readout diagnostic. Keep both native TRAIN states frozen."""

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_hit_time_v1 as ht

m, g, w, a, h, need, read, ref = ht.m, ht.g, ht.w, ht.a, ht.h, ht.need, ht.read, ht.ref
NAME = "M5_FIRST_PASSAGE_CROSS_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = m.run.side(NAME, "PLAN")
RUNTIME = m.run.side(NAME, "RUNTIME")
QUALIFICATION = m.run.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(ht.ROOT / "TERMINAL.json"),
    sha256="45a6e0522bb216dfe9334d234eacd25c9d8e07a66479f68e17f2ca5f9248443a",
)
CASES = ("32_32", "80_32", "32_80", "80_80")


def sources():
    return sorted(
        [
            *ht.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_cross_v1.py"),
        ],
        key=lambda x: x["path"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[ht.NAME.lower()]
    parent = m.closed(policy, ht.NAME, PARENT)
    prev = read(lane["plan"], ht.PLAN)
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["cases_passed"] > 0
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and ht.check_result(parent, prev),
        "CROSS_SOURCE",
    )
    pinned = {s["path"]: s for s in q["sources"]}
    changes = {
        str(h.REPO / f)
        for f in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    need(
        all(
            pinned[v["path"]] == v or v["path"] in changes
            for v in read(prev["qualification"])["sources"]
        ),
        "CROSS_DRIFT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=ht.NAME
    )
    files = dict(prev["inputs"])
    files.pop("reset80")
    need(
        len(files) == 13
        and prev["years"] == list(a.TRAIN)
        and prev["parent_terminal"] == ht.PARENT
        and prev["training_authorized"]
        is prev["dev_scored"]
        is prev["selection"]
        is prev["TEST_authorized"]
        is False
        and prev["optimizer_updates"] == 0
        and prev["maximum_invocations"] == 1,
        "CROSS_TRAIN",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_result=lane["result"],
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        inputs=files,
        output_root=str(ROOT),
        cases=list(CASES),
        maximum_native_forwards=2 * g.N // w.MICRO,
        maximum_readout_replays=4 * g.N // w.MICRO,
        question="Which changes accompany the loss of first-side ranking from step 32 to 80? Hold the representation or the readout fixed at each endpoint.",
        metrics="First index is the frozen sequence hidden state and second the frozen readout. Primary fixed +60 AUC pooled and within year and observed lead. Separate 2023, 2024, first possible hit and direct +10 forecast. Report both orders, interaction, timing, ambiguity and side losses. Reuse matched compact scores.",
        stop="Stop on any drift of either native logits or scores, support, weights, moments or RNG. Only cross in memory on the same rows. No optimization, selection, DEV or TEST.",
        estimate="Two frozen TRAIN panel passes plus four readout replays. About four minutes.",
    )


def effects(values):
    need(
        set(values) == set(CASES) and all(np.isfinite(x) for x in values.values()),
        "CROSS_VALUES",
    )
    start, shared, head, end = (values[k] for k in CASES)
    return dict(
        total=end - start,
        shared_at_32=shared - start,
        shared_at_80=end - head,
        head_at_32=head - start,
        head_at_80=end - shared,
        interaction=end - shared - head + start,
    )


def metrics(data):
    fixed = data["fixed"]
    at = data["at_hit"]
    scores = data["scores"]
    loss = scores["nll"]["model"]
    out = dict(
        pooled_auc=fixed["overall"]["auc"],
        matched_auc=fixed["matched"]["auc"],
        separation=fixed["matched"]["conditional_separation"],
        batch_matched_auc=fixed["batch_matched"]["auc"],
        direct10_auc=scores["by_minute"]["10"]["common"]["auc"],
        brier=fixed["overall"]["brier"],
        log_loss=fixed["overall"]["log_loss"],
        p_up=fixed["overall"]["mean_p_up"],
        prefix=loss["prefix_nll_per_issue"],
        side_per_hit=loss["side_per_directional_hit"],
        **{
            k: loss[k + "_sum"] / scores["rows"]
            for k in ("timing", "ambiguity", "side")
        },
    )
    for year in map(str, a.TRAIN):
        out["matched_" + year] = fixed["years"][year]["matched"]["auc"]
        for name, src in (("first_", fixed), ("direct10_", at)):
            row = src["strata"][year + "_10"]
            out[name + year] = row["rank2"] / (2 * row["pairs"])
    need(
        abs(sum(out[k] for k in ("timing", "ambiguity", "side")) - out["prefix"])
        < 1e-10,
        "CROSS_LOSS",
    )
    return out


def decompose(cases):
    values = {k: metrics(cases[k]) for k in CASES}
    return {
        axis: effects({k: v[axis] for k, v in values.items()})
        for axis in values["32_32"]
    }


def check_result(out, p):
    prev = read(p["parent_result"])
    grad = read(p["gradient_result"])
    cases = out["cases"]
    need(
        out["model_weights_unchanged"] is out["frozen_cross"] is True
        and out["test_data_used"]
        is out["dev_scored"]
        is out["training_authorized"]
        is False
        and out["gradient_calls"] == out["optimizer_updates"] == 0
        and out["panel_rows"] == g.N
        and out["panel_rows_sha256"] == p["panel_rows_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["readout_replays"] == p["maximum_readout_replays"]
        and out["checkpoint_sha256"] == out["after"]["80"] == grad["checkpoint_sha256"]
        and out["after"]["32"] == grad["step32_sha256"]
        and set(cases) == set(CASES)
        and out["effects"] == decompose(cases),
        "CROSS_COMPLETE",
    )
    for label, step, _, _ in ht.STATES[:2]:
        baseline = prev["runs"][label]["arms"]["sequence"]
        item = cases[f"{step}_{step}"]
        need(
            all(item[k] == v for k, v in baseline.items())
            and item["scores"] == grad["scores"][str(step)]["sequence"],
            "CROSS_NATIVE",
        )
    for case in cases.values():
        ht.check_ranks(case["fixed"], case["scores"]["by_minute"]["60"]["common"])
        for report in (case["fixed"], case["at_hit"]):
            ht.verify_strata(report)
            base = cases["32_32"]["fixed"]["strata"]
            need(
                set(report["strata"]) == set(base)
                and all(
                    row[k] == base[key][k]
                    for key, row in report["strata"].items()
                    for k in ("rows", "up", "last2", "pairs", "last_correct")
                ),
                "CROSS_SUPPORT",
            )
    return True


@torch.no_grad()
def replay(head, hidden):
    need(not head.training and all(not x.requires_grad for x in hidden), "CROSS_EVAL")
    return torch.cat([head(x).cpu() for x in hidden])


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", ht.ea.ad.forbid):
        return frozen(p, guard)


def frozen(p, guard):
    out = collect(p, guard, read(p["parent_result"]))
    check_result(out, p)
    return out


def collect(p, guard, previous, *, compare=None):
    """Share the guarded endpoint reconstruction with the rank audit."""
    models, provider, *initial = w.build(p, guard)
    pack, target, clock = g.panel(p, guard, initial)
    del initial
    rows = pack["source_rows"]
    digest = hashlib.sha256(rows.tobytes()).hexdigest()
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    need(
        digest == p["panel_rows_sha256"]
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and np.array_equal(years, np.repeat(a.TRAIN, 2048)),
        "CROSS_TRAIN_PANEL",
    )
    batches = np.arange(len(rows)) // a.B
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    hidden, heads, after = {}, {}, {}
    model = models["sequence"]
    for label, step, key, result in ht.STATES[:2]:
        saved = read(p[result])
        opts = m.restore(p, guard, models, saved, key, step)
        for sub in models.values():
            sub.eval()
        heads[step] = copy.deepcopy(model.readout).requires_grad_(False)
        hidden[step] = []
        original = hashlib.sha256()
        for i in range(g.BLOCKS):
            for _, features, _, _ in w.batches(
                provider, pack, target, clock, i, "cuda:0"
            ):
                z, h_all = model(**features)
                original.update(z.detach().cpu().numpy().tobytes())
                hidden[step].append(h_all[:, 0].detach())
                del z, h_all
        after[str(step)] = w.digest(w.snapshot(models, opts, step, saved["trajectory"]))
        need(
            after[str(step)] == saved["final_sha256"]
            and all(
                param.grad is None
                for sub in models.values()
                for param in sub.parameters()
            )
            and original.hexdigest()
            == previous["runs"][label]["arms"]["sequence"]["logits_sha256"],
            "CROSS_FORWARD",
        )
        print("CROSS_NATIVE", step, len(hidden[step]), flush=True)
    need(
        torch.equal(heads[32].base_logits, heads[80].base_logits)
        and not torch.equal(heads[32].weight, heads[80].weight),
        "CROSS_HEADS",
    )
    cases = {}
    calls = 0
    for case in CASES:
        trunk, output = map(int, case.split("_"))
        head = heads[output]
        z = replay(head, hidden[trunk])
        calls += len(hidden[trunk])
        prior = float(head.base_logits[1]) - float(head.base_logits[2])
        stats = ht.ea.d.summarize(SimpleNamespace(readout=head), z, target, clock, last)
        cases[case] = dict(
            logits_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
            scores=stats,
            **ht.reports(z, target, clock, last, years, batches, prior),
        )
        if compare is not None:
            cases[case]["rank_check"] = compare(z, target, clock, last, years)
        print("CROSS_READOUT", case, calls, flush=True)
    need(
        w.digest(w.snapshot(models, opts, 80, saved["trajectory"])) == after["80"],
        "CROSS_BOOKEND",
    )
    out = dict(
        frozen_cross=True,
        model_weights_unchanged=True,
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        panel_rows=len(rows),
        panel_rows_sha256=digest,
        native_forwards=sum(map(len, hidden.values())),
        readout_replays=calls,
        checkpoint_sha256=after["80"],
        after=after,
        cases=cases,
        effects=decompose(cases),
        limitations="Matched retrospective TRAIN diagnostic only. A mixed checkpoint is not a trained model. Interactions and coordinate drift prevent unique causal attribution. No later evaluation or trading inference.",
    )
    return out
