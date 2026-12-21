"""Frozen 2021 control. Recover full steps, issue PCONTRAST inputs and audit the three losses."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_prefix_training_v1 as fit
from gx1.audit import native_m5_post_hit_level_v1 as level

init, h, a, w, read, ref, need = fit.init, fit.h, fit.a, fit.w, fit.read, fit.ref, fit.need
s, task, cuda = init.prefix.s, init.task, init.cuda
NAME = "M5_FIRST_PASSAGE_POST_HIT_F22_SCORE_20261221_001"
PARENT_NAME = fit.run.ROLES["f22r"]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="e2e2aa331b1b8d87763eee7f5e5e41404ad13fa8d7a352a0cef4771c2bfd3909",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
FINAL = "842689023812b0389abf28996b064424f8bac3be53efbb8c719cf9161e680e58"
CHECKPOINT = fit.epoch.checkpoint(2021)
FILES = ("F22_TRAIN.npz",)
KEYS = ("issue", "issued", "side", "raw", "parts", "probs", "count", "fixed", "first", "turn")


def protocol():
    return dict(
        scope="Frozen 2022_recent step 276 on its own 70590 mature 2021 TRAIN rows. Verify complete CPU, CUDA, optimizer and random state before and after.",
        scores="Compare three fixed losses with INITIAL. Resolve close cost at every lead. Measure conditional direction +5 to +60 on known unequal pairs against the same TRAIN prior, annual and monthly. Keep missing and equal counts.",
        archive="Output scheduled indicators, direct global contribution and residual ingredients for later PCONTRAST. No fitted coefficients, tuning or signal cutoffs.",
        limitation="Training fit only. No held-year model calls, DEV, TEST, optimizer step, economics or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = s.check.closed(p, PARENT_NAME, PARENT)
    train = read(parent["plan"], fit.run.side(PARENT_NAME, "PLAN"))
    result = read(parent["result"])
    tr = result["trajectory"]
    base = read(tr["initial_plan"], init.PLAN)
    initial = read(tr["initial_result"])
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"],
        "F22_SCORE_SOURCE",
    )
    diag = init.diag
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    need(
        head == live["source_commit"]
        and all(live[k] == base["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
        and base["protocol"] == init.protocol()
        and base["cublas_workspace_config"] == ":4096:8"
        and parent["result"]
        == program["decade"]["f22r_evidence"]
        == goal["evidence"]["post_hit_f22r"]["result"]
        and result["plan"] == parent["plan"]
        and result["final_sha256"] == result["checkpoint_sha256"] == FINAL
        and result["cursor"] == result["optimizer_updates"] == init.STEPS
        and result["rows"] == init.ROWS
        and tr == train["trajectory"]
        and tr["visits"] == fit.visits(base["schedule"], True)
        and tr["post_hit_recipe"] == fit.recipe(True)
        and train["inputs"] == base["inputs"]
        and tr["initial_result"] == program["decade"]["prefix_initial_evidence"]
        and tr["initial_plan"] == initial["plan"]
        and init.check_result(initial, base),
        "F22_SCORE_FIT",
    )
    inputs = dict(base["inputs"])
    inputs[CHECKPOINT] = result["outputs"][CHECKPOINT]["arrays"]
    h.typed(inputs[CHECKPOINT], h.EVIDENCE / PARENT_NAME / CHECKPOINT)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            ref(RUNTIME),
            tr["initial_plan"],
            tr["initial_result"],
            base["starts"],
            base["snapshot"],
            base["label_result"],
            base["parent_result"],
        ],
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        execution=base["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(ROOT),
        output_names=list(FILES),
        years=[2021],
        schedule=base["schedule"],
        initial=tr["initial_result"],
        prefix_result=base["parent_result"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=init.STEPS,
        selection=False,
    )


def lead_losses(scores, y):
    """Independent categorical log normalizer minus observed logit. Never renormalize for gaps."""
    need(
        scores.shape == (*y.shape, 3) and y.shape[1] == 288 and ((y >= -1) & (y < 3)).all(), "F22_LABEL"
    )
    valid = y >= 0
    z = torch.where(valid[..., None], scores.double(), 0.0)
    chosen = z.gather(2, y.long().clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.where(valid, z.logsumexp(-1) - chosen, 0.0).sum(0).cpu().numpy()


def forward(model, provider, rows, y, clock):
    costs = np.zeros(3)
    leads = np.zeros(288)
    chunks = []
    captured = []

    def retain(_, args, result):
        captured.append(result[0])

    hook = model.register_forward_hook(retain)
    try:
        for sl in a.batches(len(rows)):
            pack = dict(source_rows=rows[sl], issue_ns=provider.issue_ns[rows[sl]])
            raw, calls = level.unroll(model, provider, pack, clock[sl])
            need(calls == len(captured) == 1, "F22_FORWARD")
            out = captured.pop()
            target = tuple(
                v[sl].to(
                    device=out.close.device, dtype=torch.bool if v.dtype == torch.bool else torch.long
                )
                for v in y
            )
            terms = task.path.terms(
                out, *target, clock[sl].to(out.close.device), nominal_batch_rows=a.B
            )
            costs += torch.stack(terms).cpu().numpy() * a.B
            leads += lead_losses(out.close, target[-1])
            del raw["hidden"], raw["constant"]
            chunks.append(raw)
    finally:
        hook.remove()
    all_rows = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    need(
        np.isfinite(costs).all()
        and np.isfinite(leads).all()
        and abs(leads.mean() - costs[2]) < 1e-7
        and np.ptp(all_rows["prior"]) == np.ptp(all_rows["bias"]) == 0,
        "F22_LOSS",
    )
    return all_rows, costs, leads, len(chunks)


def summarize(data, prior, sl):
    y = data["side"][sl]
    use = y > 0
    gap = data["raw"][sl][use]
    return dict(
        rows=len(y),
        issued=int(data["issued"][sl].sum()),
        counts=np.bincount(y.astype(np.int64) + 1, minlength=4).tolist(),
        raw=s.score.binary(gap, y[use] == 1),
        prior=s.score.binary(np.full_like(gap, prior), y[use] == 1),
    )


def prepare(raw, issue, side, issued, prior):
    gap = raw["raw"]
    need(
        issued.dtype == np.bool_
        and len(issue) == len(gap) == len(side) == len(issued)
        and np.isin(side, [-1, 0, 1, 2]).all()
        and not ((side >= 0) & ~issued).any()
        and np.allclose(
            np.log(raw["probs"][:, 1]) - np.log(raw["probs"][:, 2]), gap, atol=1e-12, rtol=0
        ),
        "F22_PAIR",
    )
    drift, count = level.level.gap_from_history(issue, issued, gap - prior)
    fixed = np.where(count > 0, gap - drift, prior)
    data = dict(raw, issue=issue, issued=issued, side=side, count=count, fixed=fixed)
    data = {k: np.ascontiguousarray(data[k]) for k in KEYS}
    x, _ = s.pc.design(data, prior, None)
    need(x.shape == (len(issue), 2) and np.isfinite(x).all(), "F22_DESIGN")
    return data


def check_result(out, p):
    r = out["overall"]
    initial = read(p["initial"])
    counts = initial["totals"]["counts"][s.AT]
    counts = [init.ROWS - sum(counts), *counts]
    observed = np.array(out["lead_nll_sums"])
    need(
        len(out["months"]) == 12
        and np.array_equal(np.sum([v["counts"] for v in out["months"].values()], 0), counts)
        and r["counts"] == counts
        and r["issued"] == 70014
        and r["rows"] == init.ROWS
        and r["raw"]["n"] == r["prior"]["n"] == sum(counts[2:])
        and observed.shape == (288,)
        and np.isfinite(observed).all()
        and np.min(observed) > 0
        and abs(observed.mean() - out["loss_sums"][2]) < 1e-7
        and abs(
            r["raw"]["brier"]
            - sum(v["raw"]["brier"] * v["raw"]["n"] for v in out["months"].values()) / r["raw"]["n"]
        )
        < 1e-12
        and out["checkpoint_sha256"] == FINAL
        and out["model_weights_unchanged"]
        and out["native_forwards"] == init.STEPS == p["maximum_native_forwards"]
        and set(out["outputs"]) == set(FILES)
        and set(out["outputs"][FILES[0]]["array_headers"]) == set(KEYS)
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "test_data_used",
                "dev_scored",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
                "selection",
                "confidence_fitted",
            )
        ),
        "F22_SCORE_COMPLETE",
    )
    return True


def measure(p, guard):
    train = read(p["parent_plan"])
    result = read(p["parent_result"])
    provider, model = init.build(train, guard)
    rows, y, clock = init.training_data(train, guard, provider)
    models, opts = {"sequence": model}, {"sequence": w.optimizer(model)}
    item = result["outputs"][CHECKPOINT]
    arrays = a.load_named(p["inputs"][CHECKPOINT], guard, tuple(item["array_headers"]))
    w.restore(models, opts, arrays, init.STEPS, train["trajectory"], FINAL)
    del arrays
    model.eval()
    with torch.inference_mode():
        raw, costs, leads, calls = forward(model, provider, rows, y, clock)
    issue = provider.issue_ns[rows]
    mask = (clock[:, 0] & clock[:, s.AT]).numpy()
    prior = float(raw["prior"][0])
    lock = read(p["prefix_result"])["locks"]["2022"]
    need(
        init.prefix.decade.digest(issue[mask]) == lock["scheduled_sha256"]
        and int(mask.sum()) == lock["issued"]
        and w.digest(w.snapshot(models, opts, init.STEPS, train["trajectory"])) == FINAL,
        "F22_SCORE_BOOKEND",
    )
    data = prepare(raw, issue, y[-1][:, s.AT].numpy(), mask, prior)
    output = a.save(p, FILES[0], data)
    back = a.load_named(output["arrays"], guard, KEYS)
    need(w.digest(data) == w.digest(back), "F22_SCORE_ARCHIVE")
    out = dict(
        overall=summarize(data, prior, slice(None)),
        prior=prior,
        learned_bias=float(raw["bias"][0]),
        max_decomposition_error=float(raw["error"].max()),
        loss_sums=costs.tolist(),
        lead_nll_sums=leads.tolist(),
        months={k: summarize(data, prior, v) for k, v in w._issue_months(issue, 2021).items()},
        outputs={FILES[0]: output},
        checkpoint_sha256=FINAL,
        model_weights_unchanged=True,
        native_forwards=calls,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        confidence_fitted=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
