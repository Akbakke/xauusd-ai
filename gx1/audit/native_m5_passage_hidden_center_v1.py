"""Frozen INITIAL. Isolate a common hidden offset in the sequence weight gradient."""

from pathlib import Path
from unittest.mock import patch
import hashlib
import torch

import numpy as np

from gx1.audit import native_m5_passage_past_rank_v1 as past

from gx1.audit import native_m5_passage_conditional_batches_v1 as cb

ci = cb.ci
m = past.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_HIDDEN_CENTER_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(past.ROOT / "TERMINAL.json"),
    sha256="1ff0156990e38d7cdc850ab50c57bb6ec307c5ad3d07369ea09d178c1880b0c6",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
BATCH_PARENT = dict(
    path=str(cb.ROOT / "TERMINAL.json"),
    sha256="b18787502cdc927c0e645d325c94ab6cb714cb311c0d7f22086702fabfd814ea",
)


def sources():
    return sorted(
        [
            *past.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_hidden_center_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[past.NAME.lower()]
    old = x.m.closed(policy, past.NAME, PARENT)
    prev = read(lane["plan"], past.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_past_rank"]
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
        and proof["terminal"] == PARENT
        and proof["result"] == lane["result"]
        and old["plan"] == proof["plan"] == lane["plan"]
        and past.check_result(old, prev)
        and proof["decision"] == "REJECT_STABLE_DIRECTION_AGAINST_PAST_SCORES"
        and proof["summary"]["support"][3] == 204367
        and proof["validation"]["checks"] == 128
        and proof["order_review"]["decision"] == "REJECT_YEAR_ROUND_ROBIN"
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["distance"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 0
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"] == prev["optimizer_updates"] == 0,
        "CENTER_SCOPE",
    )
    changed = {
        str(h.REPO / s)
        for s in (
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
        "CENTER_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=past.NAME
    )
    original = policy[cb.NAME.lower()]
    receipt = goal["evidence"]["passage_conditional_batches"]
    batch = x.m.closed(policy, cb.NAME, BATCH_PARENT)
    b = read(original["plan"], cb.PLAN)
    need(
        b["parent_terminal"] == cb.PARENT
        and cb.check_result(batch, b)
        and original["result"] == receipt["result"]
        and receipt["terminal"] == BATCH_PARENT
        and original["plan"] == receipt["plan"] == batch["plan"]
        and receipt["decision"] == "REJECT_CONDITIONAL_READOUT_FOR_FIT"
        and b["initial"]["train_counts"] == read(b["sequence_result"])["train_counts"]
        and b["factory"]["prior"]["delay_bars"] == 1
        and b["factory"]["prior"]["threshold"] == 0.5
        and b["panel_rows_sha256"]
        == batch["panel_rows_sha256"]
        == receipt["panel_rows_sha256"]
        and b["years"] == prev["years"]
        and b["blocks"] == prev["blocks"]
        and b["execution"] == prev["execution"]
        and all(
            b[k] == prev[k] for k in ("sequence_result", "scale_result", "data_result")
        )
        and {
            v["path"]
            for v in read(b["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed
        and set(b["inputs"])
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
            ci.STATE,
        }
        and b["maximum_invocations"] == 1
        and b["optimizer_updates"] == 0
        and b["training_authorized"]
        is b["selection"]
        is b["TEST_authorized"]
        is b["dev_scored"]
        is False,
        "CENTER_INPUTS",
    )
    a.diag.context.archive_verified(
        original["final_archive"], original["plan"], "FINAL", name=cb.NAME
    )
    reuse = goal["evidence"]["passage_interleave"]
    previous = read(reuse["result"])
    need(
        reuse["terminal"]["sha256"]
        == "f1e9e840fa555949450553bfe08bdc19daaa2804a2949bb5292a68f13d122963"
        and read(reuse["terminal"])["result"] == reuse["result"]
        and previous["control_exact"]
        and previous["panel_rows_sha256"] == batch["panel_rows_sha256"]
        and previous["fit_rows_sha256"] == batch["fit_rows_sha256"],
        "CENTER_STATE",
    )
    original_only = dict(b)
    del original_only["initial"]
    original_only["inputs"] = {k: v for k, v in b["inputs"].items() if k != ci.STATE}
    return dict(
        original_only,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        batch_terminal=BATCH_PARENT,
        batch_plan=original["plan"],
        batch_final=original["final_archive"],
        batch_result=original["result"],
        state_result=reuse["result"],
        fit_rows_sha256=batch["fit_rows_sha256"],
        output_root=str(ROOT),
        maximum_native_forwards=2 * g.N // w.MICRO,
        maximum_gradient_calls_per_arm=g.N // w.MICRO,
        maximum_extra_sequence_readouts=g.N // w.MICRO,
        question="Does subtracting one fixed TRAIN hidden mean from the sequence readout inputs at INITIAL reduce level swings and improve first-direction discrimination?",
        metrics="Exact original 32 first gradients under repeated original dropout, all 8192 source rows in order. Compute the common input mean in FP64, then subtract its FP32 form from all 128 sequence inputs to both early and late readout rows. No use of probe rows to compute the center. Check identical logits, loss, independent analytical gradients and RNG. Evaluate both first AdamW slopes on the original disjoint 8192 probes at +60. Retain compact without centering. Compare matched AUC within year and lead, separation, Brier and side NLL, mean absolute probability slope. Require all improvements with no increase in NLL pooled, in 2023 and in 2024, including all leave-one-source-batch-out means.",
        stop="Stop on changed reference or state. No step, score adjustment, new fit, DEV, TEST, seed or schedule choice.",
        estimate="About six minutes based on 388 s for the previous two-panel interleave diagnostic. Reuse detached hidden inputs for 256 extra sequence readouts.",
    )


def source_center(rows):
    need(
        rows.ndim == 2
        and rows.dtype == torch.float32
        and not rows.requires_grad
        and torch.isfinite(rows).all()
        and len(rows) > 0,
        "CENTER_HIDDEN",
    )
    return rows.double().mean(0).float()


def gradient(head, block, center, t, c):
    """Only the detached original inputs to the zero readout are needed here."""
    need(
        not head.weight.count_nonzero()
        and not head.bias.count_nonzero()
        and center.shape == (block.shape[1],)
        and not center.requires_grad
        and not block.requires_grad,
        "CENTER_ZERO",
    )
    z = (block - center).requires_grad_()
    logits = head(z)
    need(torch.equal(logits, head.base_logits.expand_as(logits)), "CENTER_LOGITS")
    loss = a.risk.prefix_nll(logits, *t, c, nominal_batch_rows=a.B)
    gw, gb, dz = torch.autograd.grad(loss, (head.weight, head.bias, z))
    expected = ci.analytical(z, head.base_logits, t, c, False)
    err = max(
        float((v.cpu().double() - e).abs().max())
        for v, e in zip((gw, gb), expected, strict=True)
    )
    need(
        not dz.count_nonzero()
        and err < 1e-6
        and torch.isfinite(gw).all()
        and torch.isfinite(gb).all(),
        "CENTER_GRAD",
    )
    return gw, gb, float(loss.detach()), err


def proposal(head, block, center, t, c):
    device = head.weight.device
    weight = torch.zeros_like(head.weight)
    bias = torch.zeros_like(head.bias)
    errors = []
    loss = 0.0
    for i in range(0, a.B, w.MICRO):
        s = slice(i, i + w.MICRO)
        gw, gb, v, err = gradient(
            head,
            block[s].to(device),
            center.to(device),
            tuple(part[s].to(device) for part in t),
            c[s].to(device),
        )
        weight.add_(gw)
        bias.add_(gb)
        errors.append(err)
        loss += v
    delta, norm, scale = ci.proposal(weight, bias)
    return delta, dict(
        norm=norm, clip=scale, loss=loss, calls=len(errors), gradient_error=max(errors)
    )


def metrics(rows, reference):
    fields = ("mean_up", "matched_slope_auc", "separation", "brier", "side_nll")
    report = {}
    for key in ("all", *YEARS):
        control = np.array(
            [
                [row["scores"]["sequence"]["reference"][key][f] for f in fields]
                for row in reference
            ]
        )
        centered = np.array([[row["scores"][key][f] for f in fields] for row in rows])
        need(
            control.shape == centered.shape == (g.BLOCKS, len(fields))
            and np.isfinite(centered).all(),
            "CENTER_METRICS",
        )
        for full in (control, centered):
            full[:, 0] = np.abs(full[:, 0])
        gains = (centered - control) * np.array([-1, 1, 1, -1, -1])
        omit = (gains.sum(0) - gains) / (len(gains) - 1)
        worst = np.minimum(omit.min(0), gains.mean(0))
        report[key] = dict(
            reference=control.mean(0).tolist(),
            centered=centered.mean(0).tolist(),
            improves=(gains > 0).sum(0).tolist(),
            minimum_gain=worst.tolist(),
            passes=bool((worst[:4] > 0).all() and worst[4] >= 0),
        )
    return dict(
        by_year=report,
        passed=all(report[k]["passes"] for k in ("all", "2023", "2024")),
        order=["abs_mean_up", *fields[1:]],
    )


def check_result(out, p):
    ref = read(p["batch_result"])
    rows = out["batches"]
    need(
        p["parent_terminal"] == PARENT
        and p["batch_terminal"] == BATCH_PARENT
        and out["initial_sha256"]
        == out["checkpoint_sha256"]
        == read(p["state_result"])["initial_sha256"]
        and out["model_weights_unchanged"]
        is out["rng_unchanged"]
        is out["control_exact"]
        is True
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["optimizer_updates"] == out["panel_overlap"] == 0
        and out["native_forwards"] == p["maximum_native_forwards"] == 512
        and out["gradient_calls_per_arm"] == p["maximum_gradient_calls_per_arm"] == 256
        and out["extra_sequence_readouts"]
        == out["extra_sequence_gradients"]
        == p["maximum_extra_sequence_readouts"]
        == 256
        and out["panel_rows"] == out["fit_rows"] == g.N
        and len(rows) == g.BLOCKS
        and all(
            out[k] == p[k] == ref[k] for k in ("fit_rows_sha256", "panel_rows_sha256")
        )
        and len(out["center_sha256"]) == 64
        and 0 < out["center_norm"] < float("inf")
        and out["metrics"] == metrics(rows, ref["batches"]),
        "CENTER_RESULT",
    )
    fixed = read(p["rank_result"])["cases"]["80_80"]["fixed"]
    for i, (row, old) in enumerate(zip(rows, ref["batches"], strict=True)):
        baseline = old["start"]["reference"]["sequence"]
        s = row["step"]
        need(
            row["index"] == i
            and row["source_hidden_sha256"] == baseline["hidden_sha256"]
            and s["loss"] == baseline["loss"]
            and s["calls"] == baseline["calls"] == 8
            and 0 < s["norm"] < float("inf")
            and 0 < s["clip"] <= 1
            and 0 <= s["gradient_error"] < 1e-6,
            "CENTER_MATCH",
        )
        cb.check_scores(
            row["scores"], old["scores"]["sequence"]["reference"], fixed, first=False
        )
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    orig = read(p["batch_result"])["batches"]
    models, provider, *first = w.build(p, guard)
    for model in models.values():
        model.eval()
    before = w.digest(ci.state(models, p["factory"]))
    need(before == read(p["state_result"])["initial_sha256"], "CENTER_INITIAL")

    def digest(rows):
        return hashlib.sha256(rows.tobytes()).hexdigest()

    source = first[0]["source_rows"][: g.N]
    need(
        digest(source) == p["fit_rows_sha256"]
        and np.array_equal(provider.issue_ns[source], first[0]["issue_ns"][: g.N]),
        "CENTER_FIT",
    )
    seq = models["sequence"].readout
    # No probe features, targets or clocks have been loaded into the center.
    collected = []
    moves = []

    def capture(layer, args):
        collected.append(args[0].detach().cpu().clone())

    hook = seq.register_forward_pre_hook(capture)
    try:
        for i, row in enumerate(orig):
            meta, move = ci.first_batch(models, (provider, *first), index=i)
            need(meta == row["start"]["reference"], "CENTER_REFERENCE")
            moves.append(move)
    finally:
        hook.remove()
    train = torch.cat(collected)
    need(train.shape == (g.N, 128) and len(collected) == g.N // w.MICRO, "CENTER_DIM")
    center = source_center(train)
    print("SOURCE_ONLY_CENTER", len(train), flush=True)
    pack, target, clock = g.panel(p, guard, first)
    rows = pack["source_rows"]
    overlap = len(np.intersect1d(rows, source))
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    need(
        not overlap
        and digest(rows) == p["panel_rows_sha256"]
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and np.array_equal(years, np.repeat(a.TRAIN, g.N // len(a.TRAIN))),
        "CENTER_PANEL",
    )
    features = {k: [] for k in models}
    for i in range(g.BLOCKS):
        for x0, f, _, _ in w.batches(provider, pack, target, clock, i, "cuda:0"):
            logits, z = ci.forward(models, (x0, f))
            for k, model in models.items():
                need(
                    torch.equal(
                        logits[k], model.readout.base_logits.expand_as(logits[k])
                    ),
                    "CENTER_PANEL_PRIOR",
                )
                features[k].append(z[k].detach().cpu())
            del logits, z
    hidden = {k: torch.cat(v) for k, v in features.items()}

    def scores(arm, hid, move):
        base = models[arm].readout.base_logits.cpu()
        return cb.slopes(
            ci.changes(hid, clock, move, False, base), target, last, years, base
        )

    batches = []
    for i, row in enumerate(orig):
        for k in models:
            need(
                scores(k, hidden[k], moves[i][k]) == row["scores"][k]["reference"],
                "CENTER_REPLAY",
            )
        s = slice(i * a.B, (i + 1) * a.B)
        z = train[s]
        move, stats = proposal(
            seq, z, center, tuple(v[s] for v in first[1]), first[2][s]
        )
        batches.append(
            dict(
                index=i,
                source_hidden_sha256=digest(z.numpy()),
                step=stats,
                scores=scores("sequence", hidden["sequence"] - center, move),
            )
        )
    final = w.digest(ci.state(models, p["factory"]))
    need(
        before == final
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "CENTER_BOOKEND",
    )
    calls = sum(v["step"]["calls"] for v in batches)
    out = dict(
        initial_sha256=before,
        checkpoint_sha256=final,
        model_weights_unchanged=True,
        rng_unchanged=True,
        center_sha256=digest(center.numpy()),
        center_norm=float(center.double().norm()),
        control_exact=True,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        fit_rows=len(source),
        fit_rows_sha256=digest(source),
        panel_rows=len(rows),
        panel_rows_sha256=digest(rows),
        panel_overlap=overlap,
        batches=batches,
        metrics=metrics(batches, orig),
        native_forwards=len(features["sequence"]) + len(collected),
        gradient_calls_per_arm=len(collected),
        extra_sequence_gradients=calls,
        extra_sequence_readouts=calls,
        limitation="Sequence-only change of coordinates at zero readout. Frozen first slopes with a shared dropout stream on TRAIN. The center uses the entire original prefix. No fitted weights, independent validation or economic inference.",
    )
    check_result(out, p)
    return out
