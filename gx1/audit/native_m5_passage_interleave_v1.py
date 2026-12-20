"""Frozen original model. Change only which source rows share a gradient."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_conditional_batches_v1 as cb

ci = cb.ci

h, x, g, a, w = ci.h, ci.x, ci.g, ci.a, ci.w
read, ref, need = ci.read, ci.ref, ci.need
NAME = "M5_FIRST_PASSAGE_INTERLEAVE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(cb.ROOT / "TERMINAL.json"),
    sha256="b18787502cdc927c0e645d325c94ab6cb714cb311c0d7f22086702fabfd814ea",
)


def sources():
    return sorted(
        [
            *cb.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_interleave_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[cb.NAME.lower()]
    old = x.m.closed(policy, cb.NAME, PARENT)
    prev = read(lane["plan"], cb.PLAN)
    fit = read(prev["short_result"])
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_conditional_batches"]
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and prev["parent_terminal"] == cb.PARENT
        and cb.check_result(old, prev)
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and proof["terminal"] == PARENT
        and proof["initial_sha256"] == old["initial_sha256"]
        and proof["decision"] == "REJECT_CONDITIONAL_READOUT_FOR_FIT"
        and old["fit_rows_sha256"] == proof["fit_rows_sha256"]
        and prev["initial"] == ci.specification(prev)
        and fit["role"] == "scientific"
        and fit["rows"] == g.N == 8192
        and fit["cursor"]
        == fit["updates_per_arm"]
        == len(fit["steps"])
        == g.BLOCKS
        == 32
        and prev["blocks"]["2021"]["visited"][: g.BLOCKS] == list(range(g.BLOCKS))
        and prev["years"] == list(a.TRAIN)
        and g.N == g.BLOCKS * a.B
        and prev["optimizer_updates"] == 0
        and prev["maximum_invocations"] == 1
        and prev["training_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is prev["TEST_authorized"]
        is False,
        "INTERLEAVE_REFERENCE",
    )
    changed = {
        str(h.REPO / name)
        for name in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    pinned = {v["path"]: v for v in q["sources"]}
    need(
        {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed,
        "INTERLEAVE_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=cb.NAME
    )
    inputs = dict(prev["inputs"])
    del inputs[ci.STATE]
    need(
        set(inputs)
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
        },
        "INTERLEAVE_INPUTS",
    )
    return dict(
        {
            k: prev[k]
            for k in (
                "years",
                "basis",
                "blocks",
                "factory",
                "origins",
                "snapshot",
                "data_result",
                "scale_result",
                "sequence_result",
                "short_result",
                "panel_rows_sha256",
                "execution",
                "rank_result",
            )
        },
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        fit_rows_sha256=old["fit_rows_sha256"],
        assignment_sha256=digest(assignment()),
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        maximum_native_forwards=(2 * g.N + a.B) // w.MICRO,
        maximum_gradient_calls_per_arm=(g.N + a.B) // w.MICRO,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        question="Does spreading 32 chronological sources across each original-model batch reduce swings in mean UP without damaging rank, separation and losses?",
        metrics="For each 256-row batch b and slot s take slot s of source batch (b+s//8) mod 32. No labels, all rows once, fixed dropout. Compare 32 independent first AdamW directions on the same 8192 TRAIN panel. Reproduce the first chronological control and every original hidden hash after inverse permutation. Mean absolute movement, Brier and side NLL slopes, separation and slope rank at +60 including within year and hit time.",
        stop="Stop on changed data, masks, model, hidden representation, RNG, prior, first control or mismatch in analytical gradients. Reject for fit if the sequence mean absolute shift does not fall or mean matched slope rank, separation or Brier deteriorate overall or in 2023 or 2024. No fitted-score inference, updates, DEV or TEST.",
        estimate="About 5 to 9 minutes from 598 s for 768 paired forwards and 512 gradient calls. This run has 520 forwards and 264 calls per arm.",
    )


def digest(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def assignment():
    """Cyclic assignment by position only, unchanged row position within every microbatch."""
    b = np.arange(g.BLOCKS, dtype=np.int64)[:, None]
    s = np.arange(a.B, dtype=np.int64)
    return (((b + s // 8) % g.BLOCKS) * a.B + s).ravel()


def check_order(order):
    table = order.reshape(g.BLOCKS, a.B)
    need(
        order.dtype == np.int64
        and np.array_equal(np.sort(order), np.arange(g.N))
        and np.all(table % a.B == np.arange(a.B))
        and all(
            np.all(np.bincount(row // a.B, minlength=g.BLOCKS) == 8) for row in table
        )
        and np.array_equal(order, assignment()),
        "INTERLEAVE_ORDER",
    )


def mix(first, order):
    check_order(order)
    pack, t, c = first
    return (
        {k: pack[k][order] for k in ("source_rows", "values", "issue_ns")},
        tuple(v[order] for v in t),
        c[order],
    )


def check_hidden(chunks, order, baseline):
    """Undo the assignment to compare every training-mode representation bit for bit."""
    check_order(order)
    inverse = np.argsort(order)
    for k in w.ARMS:
        all_rows = np.concatenate(chunks[k])
        need(len(all_rows) == g.N, "INTERLEAVE_HIDDEN_ROWS")
        for i, ids in enumerate(inverse.reshape(g.BLOCKS, a.B)):
            need(
                digest(all_rows[ids])
                == baseline[i]["start"]["reference"][k]["hidden_sha256"],
                f"INTERLEAVE_HIDDEN_{k}_{i}",
            )


def check_result(out, p):
    old = read(p["parent_result"])
    fixed = read(p["rank_result"])["cases"]["80_80"]["fixed"]
    orig = old["batches"]
    need(
        out["initial_sha256"] == out["checkpoint_sha256"]
        and len(out["initial_sha256"]) == 64
        and out["model_weights_unchanged"]
        is out["rng_unchanged"]
        is out["hidden_exact"]
        is out["control_exact"]
        is True
        and out["optimizer_updates"] == 0
        and out["training_authorized"]
        is out["dev_scored"]
        is out["selection"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["fit_rows"] == out["panel_rows"] == g.N
        and out["panel_overlap"] == 0
        and out["panel_rows_sha256"] == p["panel_rows_sha256"]
        and out["fit_rows_sha256"] == p["fit_rows_sha256"] == old["fit_rows_sha256"]
        and out["assignment_sha256"] == p["assignment_sha256"] == digest(assignment())
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["gradient_calls_per_arm"] == p["maximum_gradient_calls_per_arm"]
        and len(out["batches"]) == len(orig) == g.BLOCKS,
        "INTERLEAVE_COMPLETE",
    )
    for k in ("source_up", "source_down", "support"):
        need(
            sum(row[k] for row in out["batches"]) == sum(row[k] for row in orig),
            "INTERLEAVE_SUPPORT",
        )
    for i, row in enumerate(out["batches"]):
        need(
            row["index"] == i and 0 < row["source_up"] + row["source_down"] <= a.B,
            "INTERLEAVE_INDEX",
        )
        for arm in w.ARMS:
            s = row["start"][arm]
            need(
                s["cells"] == row["support"]
                and s["calls"] == a.B // w.MICRO
                and s["norm"] > 0
                and 0 < s["clip"] <= 1
                and s["gradient_error"] < 1e-6
                and s["dropout_rng_after"]
                == orig[i]["start"]["reference"][arm]["dropout_rng_after"],
                "INTERLEAVE_GRAD",
            )
            cb.check_scores(
                row["scores"][arm],
                orig[i]["scores"][arm]["reference"],
                fixed,
                first=False,
            )
        need(
            abs(row["start"]["sequence"]["loss"] - row["start"]["compact"]["loss"])
            < 1e-12,
            "INTERLEAVE_LOSS",
        )
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    orig = read(p["parent_result"])["batches"]
    models, provider, *first = w.build(p, guard)
    for m in models.values():
        m.eval()
    before = w.digest(ci.state(models, p["factory"]))
    pack, target, clock = g.panel(p, guard, first)
    rows = pack["source_rows"]
    fit = first[0]["source_rows"][: g.N]
    order = assignment()
    mixed = mix(first, order)
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    overlap = len(np.intersect1d(rows, fit))
    need(
        digest(rows) == p["panel_rows_sha256"]
        and digest(fit) == p["fit_rows_sha256"]
        and not overlap
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and np.array_equal(
            provider.issue_ns[mixed[0]["source_rows"]], mixed[0]["issue_ns"]
        )
        and np.array_equal(years, np.repeat(a.TRAIN, g.N // len(a.TRAIN))),
        "INTERLEAVE_ROWS",
    )
    captured = {k: [] for k in models}
    for i in range(g.BLOCKS):
        for x0, f, _, _ in w.batches(provider, pack, target, clock, i, "cuda:0"):
            out, z = ci.forward(models, (x0, f))
            for k, m in models.items():
                need(
                    torch.equal(out[k], m.readout.base_logits.expand_as(out[k])),
                    "INTERLEAVE_INITIAL",
                )
                captured[k].append(z[k].detach().cpu())
            del out, z
    hidden = {k: torch.cat(values) for k, values in captured.items()}

    def score(moves):
        report = {}
        for arm, m in models.items():
            base = m.readout.base_logits.cpu()
            delta = ci.changes(hidden[arm], clock, moves[arm], False, base)
            report[arm] = cb.slopes(delta, target, last, years, base)
        return report

    start, moves = ci.first_batch(models, (provider, *first))
    need(
        start == orig[0]["start"]["reference"]
        and score(moves) == {k: v["reference"] for k, v in orig[0]["scores"].items()},
        "INTERLEAVE_ANCHOR",
    )
    print("INTERLEAVE_REFERENCE", len(rows), flush=True)
    calls = start["sequence"]["calls"]
    batches = []
    chunks = {k: [] for k in models}

    def capture(key):
        def hook(layer, args):
            chunks[key].append(args[0].detach().cpu().contiguous().numpy().copy())

        return hook

    hooks = [m.readout.register_forward_pre_hook(capture(k)) for k, m in models.items()]
    try:
        for i in range(g.BLOCKS):
            sl = slice(i * a.B, (i + 1) * a.B)
            use, labels = a.risk._observed(*(v[sl] for v in mixed[1]), mixed[2][sl])
            start, moves = ci.first_batch(models, (provider, *mixed), index=i)
            calls += start["sequence"]["calls"]
            batches.append(
                dict(
                    index=i,
                    start=start,
                    scores=score(moves),
                    support=int(use.sum()),
                    source_up=int((labels[use] == 1).sum()),
                    source_down=int((labels[use] == 2).sum()),
                )
            )
    finally:
        for hook in hooks:
            hook.remove()
    check_hidden(chunks, order, orig)
    final = w.digest(ci.state(models, p["factory"]))
    need(
        final == before
        and all(v.grad is None for m in models.values() for v in m.parameters()),
        "INTERLEAVE_BOOKEND",
    )
    out = dict(
        initial_sha256=before,
        checkpoint_sha256=final,
        model_weights_unchanged=True,
        rng_unchanged=True,
        hidden_exact=True,
        control_exact=True,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        fit_rows=len(fit),
        fit_rows_sha256=digest(fit),
        panel_rows=len(rows),
        panel_rows_sha256=digest(rows),
        panel_overlap=overlap,
        assignment_sha256=digest(order),
        batches=batches,
        native_forwards=calls + len(captured["sequence"]),
        gradient_calls_per_arm=calls,
        limitation="Label-blind redistribution within TRAIN only. Frozen first directions with fixed dropout. Rank of local slopes, not predictive AUC. Reused overlapping panel.",
    )
    check_result(out, p)
    return out
