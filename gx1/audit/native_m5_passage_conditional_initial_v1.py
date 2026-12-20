"""Zero-step TRAIN identity, mask and gradient check for conditional first passage."""

import copy
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_rank_v1 as rank
from gx1.models import native_m5_first_passage_conditional_v1 as alt

x, ht, h, need, read, ref = rank.x, rank.ht, rank.h, rank.need, rank.read, rank.ref
g, w, a, sm = x.g, x.w, x.a, ht.ea.d.side
NAME = "M5_FIRST_PASSAGE_CONDITIONAL_INITIAL_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(rank.ROOT / "TERMINAL.json"),
    sha256="58fa4acf66d4631081af186a059421054ce67bffd9520bb41f00c85b0b0148d0",
)
STATE = "CONDITIONAL_INITIAL.npz"
FUNCTION = "paired_m5_first_passage_conditional_initial_v1"


class ScoredReadout(alt.ConditionalPassageReadout):
    """Both native wrappers call readout(hidden). Keep the exact side for scoring."""

    def forward(self, hidden):
        return super().forward(hidden, with_side=True)


def sources():
    return sorted(
        [
            *rank.sources(),
            ref(Path(__file__).resolve()),
            *[
                ref(h.REPO / f)
                for f in (
                    "tests/test_native_m5_passage_conditional_initial_v1.py",
                    "tests/test_native_m5_passage_conditional_paths_v1.py",
                    "tests/test_entry_model_native_input_normalization.py",
                )
            ],
        ],
        key=lambda v: v["path"],
    )


def specification(prev):
    control = read(prev["short_result"])
    trajectory = control["trajectory"]
    original = prev["factory"]
    verified = read(prev["sequence_result"])
    ledger = read(prev["scale_result"])["years"]
    counts = np.array(
        [ledger[str(y)]["control"]["by_lead"] for y in a.TRAIN], dtype=np.int64
    )
    need(
        trajectory["factory"] == original["contract_sha256"]
        and trajectory["origins"] == prev["origins"]
        and trajectory["basis"] == prev["basis"]
        and trajectory["recipe"] == w.recipe()
        and original["function"] == w.seq.FUNCTION
        and original["prior"]["function"] == a.risk.SHARED_FUNCTION
        and original["prior"]["delay_bars"] == 1
        and original["prior"]["threshold"] == 0.5
        and counts.shape == (4, 287, 4)
        and counts.sum((0, 1)).tolist() == verified["train_counts"]
        and original["profile"] == verified["input_binding"]["execution_profile"]
        and verified["independent_restore_exact"]
        and control["steps"][0]["cursor"] == 1,
        "COND_REFERENCE",
    )
    return dict(
        function=FUNCTION,
        readout=alt.MODEL_FUNCTION,
        coordinates=list(alt.COORDINATES),
        body_factory=original["contract_sha256"],
        input_contract=verified["input_binding"]["contract_sha256"],
        basis=prev["basis"],
        origins=prev["origins"],
        source=ref(Path(alt.__file__).resolve()),
        score_source=ref(Path(sm.__file__).resolve()),
        train_counts=verified["train_counts"],
        arms=list(w.ARMS),
        prior="original pooled FP32 log prior",
        outputs="two FP32 endpoints, FP64 log joint law and raw conditional log odds",
        loss="direct observed prefix NLL divided by nominal 256",
        score="conditional_summary",
        cursor=0,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[rank.NAME.lower()]
    parent = x.m.closed(policy, rank.NAME, PARENT)
    prev = read(lane["plan"], rank.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    probes = goal["evidence"]["passage_conditional_paths"]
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
        and prev["parent_terminal"] == rank.PARENT
        and rank.check_result(parent, prev)
        and probes["focused_tests_passed"] == 3
        and probes["optimizer_updates"] == 0
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False,
        "COND_ADMISSION",
    )
    pinned = {v["path"]: v for v in q["sources"]}
    changes = {
        str(h.REPO / f)
        for f in [
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        ]
    }
    need(
        all(v in q["sources"] for v in probes["sources"])
        and {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changes,
        "COND_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=rank.NAME
    )
    inputs = dict(prev["inputs"])
    del inputs[w.CHECKPOINT], inputs["control80"]
    need(
        set(inputs)
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
        }
        and prev["years"] == list(a.TRAIN)
        and prev["maximum_invocations"] == 1
        and prev["training_authorized"]
        is prev["dev_scored"]
        is prev["selection"]
        is prev["TEST_authorized"]
        is False
        and prev["optimizer_updates"] == 0
        and a.B == 256
        and w.MICRO == 32
        and g.N == 8192,
        "COND_TRAIN",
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
            )
        },
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_result=lane["result"],
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        initial=specification(prev),
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[STATE],
        maximum_invocations=1,
        maximum_native_forwards=(2 * a.B + g.N) // w.MICRO,
        maximum_gradient_calls_per_arm=(2 * a.B + 2 * g.N) // w.MICRO,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        question="Can the conditional coordinates isolate observed side on real TRAIN with identical initial law and how does the first gradient affect directional separation?",
        metrics="Original dropout and first 256 rows for matched gradients. No step. On disjoint 8192 TRAIN probe rows verify the masks and initial scores. Evaluate the first-order change in conditional UP at +60 for the two first-batch AdamW directions, separately by year. No fitted forecast.",
        stop="Stop on drift in data, masks, prior, dropout, RNG, original gradient, analytical gradient, direct side support or checkpoint. No trained inputs, optimization, DEV or TEST.",
        estimate="One panel plus two first-batch forwards. About three to six minutes from the 250 s two-panel rank control.",
    )


def candidate(models, counts):
    need(set(models) == set(w.ARMS), "COND_ARMS")
    result = {}
    for arm, m in models.items():
        old = m.readout
        need(
            type(old) is a.risk.SharedTimePassageReadout
            and old.train_counts.tolist() == counts
            and not old.weight.count_nonzero()
            and not old.bias.count_nonzero(),
            "COND_UNTRAINED",
        )
        obj = copy.deepcopy(m)
        obj.readout = ScoredReadout(old.weight.shape[1], old.train_counts.cpu()).to(
            old.weight.device
        )
        need(torch.equal(old.base_logits, obj.readout.base_logits), "COND_PRIOR")
        result[arm] = obj.eval()
    return result


def state(models, spec):
    """Bind candidate model function, weights, normalization identity and RNG."""
    arrays = {
        "identity": np.frombuffer(h.encoded(spec), dtype=np.uint8),
        "rng_cpu": torch.get_rng_state().numpy().copy(),
    }
    if next(iter(models.values())).readout.weight.is_cuda:
        arrays["rng_cuda"] = torch.cuda.get_rng_state().cpu().numpy().copy()
    for arm, m in models.items():
        arrays.update({arm + "_" + k: v for k, v in a.state_arrays(m).items()})
    return arrays


def verify_initial(models, spec, arrays, digest):
    need(
        w.digest(arrays) == digest == w.digest(state(models, spec))
        and arrays["identity"].tobytes() == h.encoded(spec)
        and spec["function"] == FUNCTION
        and spec["readout"] == alt.MODEL_FUNCTION
        and all(
            type(m.readout) is ScoredReadout and not m.training for m in models.values()
        ),
        "COND_INITIAL",
    )
    for k, m in models.items():
        a.restore_exact(
            m,
            {
                name[len(k) + 1 :]: v
                for name, v in arrays.items()
                if name.startswith(k + "_")
            },
        )
    need(digest == w.digest(state(models, spec)), "COND_RESTORE")


def forward(models, features):
    # Capture exactly the representation used by the two real wrappers.
    hidden = {}
    hooks = []
    for name, m in models.items():

        def capture(layer, args, key=name):
            need(key not in hidden, "COND_DUPLICATE")
            hidden[key] = args[0]

        hooks.append(m.readout.register_forward_pre_hook(capture))
    try:
        values = w.forward(models, *features)
    finally:
        for hook in hooks:
            hook.remove()
    need(set(hidden) == set(values) == set(w.ARMS), "COND_HIDDEN")
    return values, hidden


def analytical(hidden, base, target, clock, conditional):
    """Independent derivative from the inclusive observed clock, without softmax autograd."""
    end, y = (v.cpu() for v in target)
    c = clock.cpu()
    leads = torch.arange(2, a.risk.H + 1)
    prefix = (leads <= end[:, None]) & c[:, :1] & c[:, 1:]
    labels = torch.where((leads == end[:, None]) & (y[:, None] > 0), y[:, None], 0)
    use, codes = a.risk._observed(end, y, c)
    need(torch.equal(use, prefix) and torch.equal(labels[use], codes[use]), "COND_MASK")
    # A timing-only prior is [lead, outcome]. Normalize within each lead.
    p = base.detach().cpu().double().softmax(-1)
    hit = labels != 0
    unique = (labels == 1) | (labels == 2)
    if conditional:
        derivative = torch.stack(
            (
                1 - p[0] - hit.double(),
                hit * (p[3] / p[1:].sum() - (labels == 3).double()),
                unique * (p[1] / p[1:3].sum() - (labels == 1).double()),
            ),
            dim=2,
        )
    else:
        derivative = p - torch.nn.functional.one_hot(labels, 4).double()
    slope = derivative * prefix[:, :, None]
    early = (leads.double() - 1).reciprocal()[:, None]
    rows = torch.cat(((slope * early).sum(1), (slope * (1 - early)).sum(1)), 1) / a.B
    return rows.T @ hidden.detach().cpu().double(), rows.sum(0)


def probe(model, out, hidden, t, c, *, startup):
    head = model.readout
    cond = isinstance(head, ScoredReadout)
    if cond:
        z, side = out
        need(
            torch.equal(
                side,
                (head.base_logits[1].double() - head.base_logits[2].double()).expand_as(
                    side
                ),
            ),
            "COND_SIDE",
        )
        loss = alt.prefix_nll(z, *t, c, nominal_batch_rows=a.B)
    else:
        z = out
        need(torch.equal(z, head.base_logits.expand_as(z)), "COND_ORIGINAL")
        loss = a.risk.prefix_nll(z, *t, c, nominal_batch_rows=a.B)
    use, label = a.risk._observed(*t, c)
    params = (head.weight, head.bias)
    blind_max = 0.0
    if not startup:
        unknown = use & ((label == 0) | (label == 3))
        selected = z[unknown]
        loss_without_side = -selected.gather(1, label[unknown].unsqueeze(1)).sum() / a.B
        blind = torch.autograd.grad(loss_without_side, params, retain_graph=True)
        blind_max = max(float(v[2::3].abs().max()) for v in blind)
        need(
            all(not v[2::3].count_nonzero() and torch.isfinite(v).all() for v in blind)
            and (not unknown.any() or blind[1][::3].count_nonzero()),
            "COND_UNKNOWN_SIDE",
        )
    shared = (
        tuple(
            v
            for n, v in model.named_parameters()
            if v.requires_grad and w.allowed(n) and not n.startswith("readout.")
        )
        if startup
        else ()
    )
    requested = (*params, hidden, *shared)
    gw, gb, gh, *rest = torch.autograd.grad(
        loss, (*requested, side) if cond else requested, allow_unused=True
    )
    if cond:
        direction = rest.pop()
        observed = use & ((label == 1) | (label == 2))
        need(
            direction is not None
            and torch.equal(direction != 0, observed)
            and torch.equal(direction < 0, use & (label == 1))
            and torch.isfinite(direction).all(),
            "COND_SIDE_SUPPORT",
        )
    need(
        gh is not None
        and not gh.count_nonzero()
        and all(v is None or not v.count_nonzero() for v in rest)
        and (not startup or any(v is not None for v in rest)),
        "COND_ZERO_SHARED",
    )
    expected = analytical(hidden, head.base_logits, t, c, cond)
    error = max(
        float((v.cpu().double() - e).abs().max())
        for v, e in zip((gw, gb), expected, strict=True)
    )
    need(
        np.isfinite(error)
        and error < 1e-6
        and torch.isfinite(gw).all()
        and torch.isfinite(gb).all(),
        "COND_GRADIENT",
    )
    return gw, gb, float(loss.detach()), error, int(use.sum()), blind_max


def proposal(gw, gb):
    """First AdamW direction only. No optimizer object or parameter assignment."""
    norm = torch.stack((gw.norm(), gb.norm())).norm()
    scale = torch.clamp(w.CLIP / (norm + 1e-6), max=1.0)

    def direction(value):
        zero = torch.zeros_like(value)
        grad = value * scale
        delta = ht.ea.ad.directions(zero, zero, zero, 0, grad)[-1]
        direct = -w.OPT["lr"] * grad.double() / (grad.double().abs() + w.OPT["eps"])
        need(
            torch.isfinite(delta).all() and float((delta - direct).abs().max()) < 1e-10,
            "COND_ADAMW",
        )
        return delta.cpu()

    return (direction(gw), direction(gb)), float(norm), float(scale)


def first_batch(models, data, *, index=0, direction=proposal):
    records = {}
    accum = {}
    hashes = {k: hashlib.sha256() for k in models}
    for m in models.values():
        m.train()
    # Use the original dropout stream for both arms, then rewind it. No updates.
    with torch.random.fork_rng(devices=[0]):
        for x0, f, t, c in w.batches(*data, index, "cuda:0"):
            vals, features = forward(models, (x0, f))
            for arm, m in models.items():
                z = features[arm]
                hashes[arm].update(z.detach().cpu().contiguous().numpy().tobytes())
                gw, gb, loss, err, n, blind_max = probe(
                    m, vals[arm], z, t, c, startup=True
                )
                totals = accum.setdefault(
                    arm, (torch.zeros_like(gw), torch.zeros_like(gb))
                )
                totals[0].add_(gw)
                totals[1].add_(gb)
                row = records.setdefault(
                    arm, dict(loss=0.0, gradient_error=0.0, cells=0, calls=0)
                )
                row.update(
                    loss=row["loss"] + loss,
                    gradient_error=max(row["gradient_error"], err),
                    cells=row["cells"] + n,
                    calls=row["calls"] + 1,
                )
            del vals, features
        rng_after = hashlib.sha256(
            torch.cuda.get_rng_state().cpu().numpy().tobytes()
        ).hexdigest()
    moves = {}
    for arm, m in models.items():
        m.eval()
        moves[arm], norm, scale = direction(*accum[arm])
        records[arm].update(
            norm=norm,
            clip=scale,
            hidden_sha256=hashes[arm].hexdigest(),
            dropout_rng_after=rng_after,
        )
    return records, moves


def changes(hidden, clock, move, conditional, base):
    """Derivative of conditional UP probability at a time-constant initial prior.

    The common timing and ambiguity terms cancel at that point. The remaining
    margin derivative is averaged with initial first-hit masses over open leads.
    """
    weight, bias = move
    residual = hidden.double() @ weight.T + bias
    endpoints = (
        residual[:, 2::3] if conditional else residual[:, 1::4] - residual[:, 2::4]
    )
    k = ht.INDEX
    opened = (clock[:, 1 : k + 1] & clock[:, :1]).double()
    p = base.double().softmax(0)
    survival = p[0] ** (opened.cumsum(1) - opened)
    mass = survival * opened
    early = torch.arange(1, k + 1, dtype=torch.float32).reciprocal().double()
    mix = (mass * early).sum(1) / mass.sum(1).clamp_min(1.0)
    slope = mix * endpoints[:, 0] + (1 - mix) * endpoints[:, 1]
    up = p[1] / p[1:3].sum()
    return torch.where(opened.any(1), slope * up * (1 - up), 0.0)


def derivative_report(delta, t, last, years, base):
    end, y = t
    take = ((y == 1) | (y == 2)) & (end <= ht.INDEX + 1) & (last.abs() == 1)
    prior = float(torch.sigmoid(base[1].double() - base[2].double()))
    reports = {}
    for year in ("all", *a.TRAIN):
        keep = take if year == "all" else take & torch.from_numpy(years == year)
        up = y[keep] == 1
        d = delta[keep]
        need(
            torch.isfinite(d).all() and up.any() and (~up).any(),
            "COND_DERIVATIVE_SUPPORT",
        )
        reports[str(year)] = dict(
            rows=len(d),
            actual_up=int(up.sum()),
            mean_up=float(d.mean()),
            on_up=float(d[up].mean()),
            on_down=float(d[~up].mean()),
            separation=float(d[up].mean() - d[~up].mean()),
            brier=float((2 * (prior - up.double()) * d).mean()),
            side_nll=float(((prior - up.double()) * d / (prior * (1 - prior))).mean()),
        )
    return reports


def panel(models, provider, pack, t, c, moves):
    rows = pack["source_rows"]
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    need(
        np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and np.array_equal(years, np.repeat(a.TRAIN, 2048)),
        "COND_YEAR",
    )
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    arrays = {arm: [] for arm in models}
    for i in range(g.BLOCKS):
        for x0, f, t0, c0 in w.batches(provider, pack, t, c, i, "cuda:0"):
            values, hidden = forward(models, (x0, f))
            for k, m in models.items():
                z, side = values[k]
                gw, gb, loss, err, n, blind_max = probe(
                    m, values[k], hidden[k], t0, c0, startup=False
                )
                arrays[k].append(
                    (
                        z.detach().cpu(),
                        side.detach().cpu(),
                        hidden[k].detach().cpu(),
                        loss,
                        err,
                        n,
                        blind_max,
                    )
                )
            del values, hidden, gw, gb
    report = {}
    for arm, m in models.items():
        obs = arrays.pop(arm)
        z, raw, hidden = (torch.cat([row[i] for row in obs]) for i in range(3))
        base = m.readout.base_logits.cpu()
        bias = m.readout.bias.detach().cpu()
        initial = base.double().log_softmax(0)
        max_log = float((z - initial).abs().max())
        max_cdf = 0.0
        for sl in a.batches(len(rows)):
            actual = a.risk.cumulative(z[sl], c[sl])
            ref_cdf = a.risk.cumulative(base.expand_as(z[sl]), c[sl])
            max_cdf = max(max_cdf, float((actual - ref_cdf).abs().max()))
        scores = sm.conditional_summary(z, *t, c, base, last, bias, side=raw)
        report[arm] = dict(
            scores=scores,
            max_log_error=max_log,
            max_cdf_error=max_cdf,
            prefix=sum(o[3] for o in obs) / g.BLOCKS,
            gradient_error=max(o[4] for o in obs),
            cells=sum(o[5] for o in obs),
            microbatches=len(obs),
            unknown_side_gradient=max(o[6] for o in obs),
            log_mass_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
            directional_derivatives={
                key: derivative_report(
                    changes(hidden, c, v[arm], key == "conditional", base),
                    t,
                    last,
                    years,
                    base,
                )
                for key, v in moves.items()
            },
        )
    return report


def check_start(start, baseline):
    for arm in w.ARMS:
        old, new = (start[key][arm] for key in ("reference", "conditional"))
        need(
            old["cells"] == new["cells"] == baseline["support"]
            and old["calls"] == new["calls"] == a.B // w.MICRO
            and old["hidden_sha256"] == new["hidden_sha256"]
            and old["dropout_rng_after"] == new["dropout_rng_after"]
            and abs(old["loss"] - baseline["losses"][arm]) < 1e-12
            and abs(new["loss"] - old["loss"]) < 1e-12
            and abs(old["norm"] - baseline["arms"][arm]["norm_before_clip"]) < 1e-6
            and all(
                row["gradient_error"] < 1e-6
                and 0 < row["norm"] < 1e6
                and 0 < row["clip"] <= 1
                for row in (old, new)
            ),
            f"COND_FIRST_{arm} cells={old['cells'], new['cells'], baseline['support']} "
            f"calls={old['calls'], new['calls']} same_hidden={old['hidden_sha256'] == new['hidden_sha256']} "
            f"same_rng={old['dropout_rng_after'] == new['dropout_rng_after']} "
            f"loss={old['loss'], new['loss'], baseline['losses'][arm]} "
            f"norm={old['norm'], new['norm'], baseline['arms'][arm]['norm_before_clip']} "
            f"gradient_error={old['gradient_error'], new['gradient_error']}",
        )


def check_result(out, p):
    reference = read(p["parent_result"])["cases"]["80_80"]["scores"]
    check_start(out["start"], read(p["short_result"])["steps"][0])
    need(
        out["initial"] == p["initial"]
        and out["initial_readback"]
        is out["model_weights_unchanged"]
        is out["rng_unchanged"]
        is True
        and out["initial_sha256"] == out["checkpoint_sha256"]
        and len(out["initial_sha256"]) == 64
        and set(out["outputs"]) == {STATE}
        and out["outputs"][STATE]["arrays"]["path"] == str(ROOT / STATE)
        and out["optimizer_updates"] == 0
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is False
        and out["panel_rows_sha256"] == p["panel_rows_sha256"]
        and out["panel_rows"] == g.N
        and out["fit_rows"] == a.B
        and out["panel_overlap"] == 0
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["gradient_calls_per_arm"] == p["maximum_gradient_calls_per_arm"],
        "COND_COMPLETE",
    )
    same = out["panel"]["compact"]
    for arm in w.ARMS:
        item = out["panel"][arm]
        result = item["scores"]
        need(
            item["microbatches"] == g.N // w.MICRO
            and item["cells"] == reference["nll"]["observed_cells"]
            and item["gradient_error"] < 1e-6
            and item["unknown_side_gradient"] == 0.0
            and item["max_log_error"] < 1e-12
            and item["max_cdf_error"] < 1e-12
            and item["log_mass_sha256"] == same["log_mass_sha256"]
            and result == same["scores"]
            and result["nll"]["cells_by_class"] == reference["nll"]["cells_by_class"]
            and abs(item["prefix"] - reference["nll"]["prior"]["prefix_nll_per_issue"])
            < 1e-12
            and abs(item["prefix"] - result["nll"]["model"]["prefix_nll_per_issue"])
            < 1e-12,
            "COND_PANEL",
        )
        for minute, expected in reference["by_minute"].items():
            report = result["by_minute"][minute]
            for scope in ("known_side", "common"):
                v = report[scope]
                need(
                    all(
                        v[k] == expected[scope][k]
                        for k in ("rows", "actual_up", "actual_down")
                    )
                    and v["auc"] == 0.5
                    and v["rank_spearman"] is None
                    and all(
                        abs(v[k] - v["prior"][k]) < 1e-12
                        for k in ("mean_p_up", "brier", "log_loss")
                    ),
                    "COND_PRIOR_SCORE",
                )
        for row in item["directional_derivatives"].values():
            need(
                set(row) == {"all", *map(str, a.TRAIN)}
                and row["all"]["rows"] == reference["by_minute"]["60"]["common"]["rows"]
                and sum(row[str(y)]["rows"] for y in a.TRAIN) == row["all"]["rows"]
                and all(
                    abs(d["on_up"] - d["on_down"] - d["separation"]) < 1e-14
                    for d in row.values()
                ),
                "COND_SUPPORT",
            )
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ht.ea.ad.forbid),
        patch.object(w, "optimizer", ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    originals, provider, *first = w.build(p, guard)
    spec = p["initial"]
    original = w.digest(state(originals, spec))
    models = candidate(originals, spec["train_counts"])
    saved = state(models, spec)
    digest = w.digest(saved)
    need(digest != original, "COND_NEW_STATE")
    artifact = a.save(p, STATE, saved)
    reloaded = a.load_named(artifact["arrays"], guard, tuple(saved))
    verify_initial(models, spec, reloaded, digest)
    del saved, reloaded
    pack, t, c = g.panel(p, guard, first)
    rows = pack["source_rows"]
    fit = first[0]["source_rows"][: a.B]
    order = hashlib.sha256(rows.tobytes()).hexdigest()
    overlap = len(np.intersect1d(fit, rows))
    need(
        order == p["panel_rows_sha256"]
        and len(fit) == a.B
        and not overlap
        and np.array_equal(provider.issue_ns[fit], first[0]["issue_ns"][: a.B]),
        "COND_MATCH",
    )
    start = {}
    moves = {}
    for name, group in (("reference", originals), ("conditional", models)):
        start[name], moves[name] = first_batch(group, (provider, *first))
    check_start(start, read(p["short_result"])["steps"][0])
    need(
        w.digest(state(originals, spec)) == original
        and w.digest(state(models, spec)) == digest,
        "COND_START_BOOKEND",
    )
    print("CONDITIONAL_FIRST", a.B, flush=True)
    del first
    report = panel(models, provider, pack, t, c, moves)
    final = w.digest(state(models, spec))
    need(
        final == digest
        and w.digest(state(originals, spec)) == original
        and all(
            v.grad is None
            for group in (models, originals)
            for m in group.values()
            for v in m.parameters()
        ),
        "COND_BOOKEND",
    )
    calls = sum(x["sequence"]["calls"] for x in start.values())
    probes = report["sequence"]["microbatches"]
    out = dict(
        initial=spec,
        initial_sha256=digest,
        checkpoint_sha256=final,
        outputs={STATE: artifact},
        initial_readback=True,
        model_weights_unchanged=True,
        rng_unchanged=True,
        native_forwards=calls + probes,
        gradient_calls_per_arm=calls + 2 * probes,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        selection=False,
        panel_rows=len(rows),
        panel_rows_sha256=order,
        fit_rows=len(fit),
        fit_rows_sha256=hashlib.sha256(fit.tobytes()).hexdigest(),
        panel_overlap=overlap,
        start=start,
        panel=report,
        limitation="One initial gradient. Local derivatives only, not an update or a fitted score. The reused TRAIN panel has overlapping windows and cannot confirm edge.",
    )
    check_result(out, p)
    return out
