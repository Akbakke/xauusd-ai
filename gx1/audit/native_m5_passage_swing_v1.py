"""Trace swing codes to the frozen directional loss on the original step-80 panel."""

from contextlib import ExitStack
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from gx1.audit import native_m5_passage_adamw_v1 as adam
from gx1.audit import native_m5_passage_momentum_v1 as matched
from gx1.audit import native_m5_passage_path_history_v1 as path_history
from gx1.audit import native_m5_passage_rank_v1 as rank
from gx1.audit import native_m5_passage_side_primary_v1 as primary

g, d, a, w = primary.g, primary.d, primary.a, primary.w
h, need, read, ref = primary.h, primary.need, primary.read, primary.ref
ABORTED = "M5_FIRST_PASSAGE_SWING_20261220_001"
NAME = "M5_FIRST_PASSAGE_SWING_20261220_002"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(h.EVIDENCE / ABORTED / "TERMINAL.json"),
    sha256="497cf7ffd5e05091826a7a41ecdf48ba06b585f06040215446c0033bb08dd217",
)
RANK = dict(
    path=str(rank.ROOT / "TERMINAL.json"),
    sha256="58fa4acf66d4631081af186a059421054ce67bffd9520bb41f00c85b0b0148d0",
)
REFERENCE = dict(
    path=str(path_history.ROOT / "TERMINAL.json"),
    sha256="7c565b6b20f42645d0dbe49ec55713e1130f128ff66a5ee0a02bfd68c728b5c7",
)
SIDE = dict(
    path=str(primary.ROOT / "TERMINAL.json"),
    sha256="f72780c0c34f3262d697ad2c80278100c04f54572afb1911fe2f1ad3327f016d",
)
TF = ("M5", "M15", "H1", "H4", "D1")
LANES = ("signal", *TF)
CASES = ("original", "pooled")
WINDOWS = dict(signal=96, M5=16, M15=64, H1=96, H4=96, D1=252)
CODE = "mtf_smc_swing_state"
LOCAL = "smc_swing_state"
LEVELS = tuple(range(5))


def sources():
    files = [
        Path(__file__).resolve(),
        h.REPO / "tests/test_native_m5_passage_swing_v1.py",
        h.REPO / "gx1/features/smc_v1.py",
        h.REPO / "tests/test_entry_v10_ctx_model_shapes.py",
    ]
    return sorted([*path_history.sources(), *map(ref, files)], key=lambda v: v["path"])


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = policy[path_history.NAME.lower()]
    prev = read(lane["plan"], path_history.PLAN)
    past = matched.closed(policy, path_history.NAME, REFERENCE)
    proof = goal["evidence"]["side_primary"]
    old = matched.closed(policy, primary.NAME, SIDE)
    source = policy[primary.NAME.lower()]
    base = read(source["plan"], primary.PLAN)
    failed = policy[ABORTED.lower()]
    terminal = read(PARENT)
    need(
        failed == policy["current_work"]["direction_low_adverse_work"][ABORTED.lower()]
        and failed["terminal"] == PARENT
        and failed["plan"] == terminal["plan"]
        and failed["claim"] == terminal["claim"]
        and failed["state"] == "ABORTED_CONSUMED"
        and terminal["status"] == "ABORTED"
        and failed["failure"]
        == terminal["failure"]
        == "EARLY_DEVELOPMENT_DATA_SWING_STATE"
        and failed["execution_authorized"]
        is failed["relaunch_allowed"]
        is terminal["relaunch_allowed"]
        is terminal["test_data_used"]
        is False
        and terminal["exit_code"] == 1
        and failed["remaining_invocations"] == terminal["remaining_invocations"] == 0,
        "SWING_ABORT_BINDING",
    )
    a.diag.context.archive_verified(
        failed["final_archive"], failed["plan"], "FINAL", name=ABORTED
    )
    prior = read(failed["plan"])
    ranked = matched.closed(policy, rank.NAME, RANK)
    current = ranked["cases"]["80_80"]
    ranked_plan = read(ranked["plan"], rank.PLAN)
    need(
        rank.check_result(ranked, ranked_plan)
        and ranked_plan["long_result"] == base["long_result"] == prior["long_result"]
        and ranked["panel_rows_sha256"]
        == prior["panel_rows_sha256"]
        == old["panel_rows_sha256"]
        and prior["inputs"] == base["inputs"]
        and prior["side_result"] == source["result"]
        and current["logits_sha256"] == old["replayed_logits_sha256"]["sequence"]
        and current["scores"] != old["scores"]["sequence"]
        and current["scores"]["by_minute"]["60"]
        == old["scores"]["sequence"]["by_minute"]["60"],
        "SWING_RANK_REFERENCE",
    )
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == base["metadata"]["runtime"][k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and base["execution"] == prev["execution"]
        and base["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and goal["evidence"]["passage_path_history"]["terminal"] == REFERENCE
        and path_history.check_result(past, prev)
        and proof["terminal"] == SIDE
        and proof["result"] == source["result"]
        and old["plan"] == source["plan"]
        and primary.check_result(old, base)
        and proof["panel_rows_sha256"]
        == old["panel_rows_sha256"]
        == base["panel_rows_sha256"]
        and old["panel_rows"] == g.N == 8192
        and g.BLOCKS == 32
        and w.MICRO == 32
        and a.B == 256
        and old["contact_complete"]
        and proof["categorical_embedding_names"] == [CODE]
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False,
        "SWING_SCOPE",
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
    before = {v["path"]: v for v in read(prior["qualification"])["sources"]}
    need(
        before.keys() == pinned.keys()
        and {k for k, v in before.items() if v != pinned[k]}
        == {
            str(h.REPO / s)
            for s in (
                "gx1/audit/native_m5_passage_swing_v1.py",
                "tests/test_native_m5_passage_swing_v1.py",
                "scripts/gx1_capped_run.sh",
                "tests/test_gx1_passage_handover_status.py",
            )
        },
        "SWING_FIX_ONLY",
    )
    need(
        {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed,
        "SWING_SOURCE",
    )
    for receipt, name in (
        (lane, path_history.NAME),
        (source, primary.NAME),
        (policy[rank.NAME.lower()], rank.NAME),
    ):
        a.diag.context.archive_verified(
            receipt["final_archive"], receipt["plan"], "FINAL", name=name
        )
    saved = read(base["long_result"])
    need(
        all(
            base[k] == prev[k]
            for k in (
                "long_result",
                "data_result",
                "basis",
                "blocks",
                "sequence_result",
                "scale_result",
            )
        )
        and base["years"] == list(a.TRAIN)
        and tuple(a.base.TIMEFRAMES) == TF
        and base["blocks"]
        == {
            str(y): d.blocks(y, n)
            for y, n in zip(a.TRAIN, base["basis"]["rows_per_partition"], strict=True)
        }
        and base["checkpoint_step"] == saved["cursor"] == 80
        and proof["checkpoint_sha256"]
        == saved["final_sha256"]
        == old["checkpoint_sha256"]
        == past["checkpoint_sha256"]
        and saved["trajectory"]["parent"]["recipe"] == w.recipe()
        and base["inputs"][w.CHECKPOINT] == saved["outputs"][w.CHECKPOINT]["arrays"]
        and set(base["inputs"])
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            a.SHARED_STATE,
            w.seq.STATE,
            "feature_archive",
            w.CHECKPOINT,
        }
        and base["maximum_invocations"] == 1
        and base["output_names"] == []
        and base["optimizer_updates"] == 0
        and base["training_authorized"]
        is base["dev_scored"]
        is base["TEST_authorized"]
        is base["selection"]
        is False,
        "SWING_BIND",
    )
    return dict(
        base,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        abort_plan=failed["plan"],
        abort_final=failed["final_archive"],
        reference_terminal=REFERENCE,
        rank_terminal=RANK,
        rank_result=policy[rank.NAME.lower()]["result"],
        rank_plan=ranked["plan"],
        rank_final=policy[rank.NAME.lower()]["final_archive"],
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        side_terminal=SIDE,
        side_plan=source["plan"],
        side_result=source["result"],
        side_final=source["final_archive"],
        gradient_result=base["parent_result"],
        output_root=str(ROOT),
        maximum_native_forwards=2 * g.N // w.MICRO,
        maximum_gradient_calls_per_arm=g.N // w.MICRO,
        question="Do all five swing codes reach both frozen models and the observed direction loss, and is distinguishing expansion from contraction useful on the same 8192 issues?",
        metrics="Check implicit M5 duplicate, all local and TF lookup indices, compact current and history values. Count support by code and nonzero conditional side gradients on used embedding outputs or occupied compact columns. Compare original with equal pooling of 1 and 2 for this field only, in every occurrence in both arms. All years, 2023 and aggregate. Check first-side NLL, full NLL, +60 direction Brier, AUC, UP bias and hit calibration.",
        criterion="Require original logits and historical scores exactly for both arms, and current sequence scores exactly as in RANK 80_80. Only use current scores to compare. Report zeros and missing codes separately. Only consistent improvement of original side NLL and +60 side Brier in all years would support retaining the distinction for predictive reasons on this panel. No model change or selection regardless of result.",
        stop="No optimizer or model changes, training, DEV scoring, TEST or trading. Never overwrite the archive.",
        estimate="About 4 to 9 minutes. Two paired forwards per microbatch, one joint call for the observed side derivatives.",
    )


def columns(layout):
    names = layout["names"]
    need(
        layout["windows"] == WINDOWS
        and len(names) == a.base.WIDTH
        and (13, 86) in layout["m5_aliases"]
        and layout["fields"]["signal"][13] == LOCAL
        and layout["fields"]["mtf"][86] == CODE
        and primary.norm_contract.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS[LOCAL]
        == primary.norm_contract.MTF_SEMANTIC_CATEGORICAL_DOMAINS[CODE]
        == LEVELS,
        "SWING_FIELDS",
    )
    out = {}
    for lane in LANES:
        field = LOCAL if lane == "signal" else CODE
        for part in ("snapshot", "history"):
            tag = f"{part}:{lane}"
            ids = [name for name in names if name.startswith(f"{tag}:{field}=")]
            if part == "snapshot" and lane == "M5":
                need(not ids, "SWING_DUPLICATE")
                continue
            need(ids == [f"{tag}:{field}={j}" for j in LEVELS], "SWING_LEVELS")
            out[tag] = [names.index(name) for name in ids]
    return out


def codes(features):
    out = {}
    for lane in LANES:
        raw = features["seq_x" if lane == "signal" else "seq_" + lane.lower()][
            ..., 13 if lane == "signal" else 86
        ]
        need(
            raw.ndim == 2
            and raw.shape[1] == WINDOWS[lane]
            and torch.isfinite(raw).all()
            and torch.equal(raw, raw.round())
            and (raw >= 0).all()
            and (raw <= 4).all(),
            "SWING_DOMAIN",
        )
        out[lane] = raw.long()
    need(
        torch.equal(out["signal"][:, -WINDOWS["M5"] :], out["M5"])
        and torch.equal(features["snap_x"][:, 13], out["signal"][:, -1]),
        "SWING_M5_ALIAS",
    )
    return out


def compact_values(x, indices, raw):
    """Compare all compact codes with direct sums over the same gathered windows."""
    values = x.detach().cpu().numpy()
    labels = {k: v.cpu().numpy() for k, v in raw.items()}
    for key, which in indices.items():
        part, lane = key.split(":")
        rows = labels[lane]
        if part == "snapshot":
            expected = rows[:, -1, None] == LEVELS
        else:
            expected = np.mean(rows[:, :-1, None] == LEVELS, axis=1, dtype=np.float64)
        need(
            np.array_equal(values[:, which], expected.astype(np.float32)),
            "SWING_COMPACT_" + key,
        )
    return labels


def pooled_compact(x, indices):
    # Pool the two expansion/contraction coordinates before the original scaler.
    i, j = zip(*[(v[1], v[2]) for v in indices.values()], strict=True)
    pooled = x.detach().clone()
    mean = (x[:, list(i)] + x[:, list(j)]) * 0.5
    pooled[:, list(i)] = mean
    pooled[:, list(j)] = mean
    return pooled


def evaluate(models, x, features, raw, pool):
    body = models["sequence"].backbone
    layers = {
        "signal": body.signal_nominal_embeddings["13"],
        **{tf: body.mtf_nominal_embeddings[tf.lower() + "_86"] for tf in TF},
    }
    captured = {k: [] for k in LANES}

    def hook(lane):
        def verify(layer, args, value):
            ids = args[0]
            expected = raw[lane] if ids.ndim == 2 else raw[lane][:, -1]
            need(
                ids.dtype == torch.long
                and torch.equal(ids, expected)
                and layer.num_embeddings == 5
                and torch.equal(value, layer.weight[ids]),
                "SWING_LOOKUP_" + lane,
            )
            captured[lane].append(value)
            if pool:
                midpoint = (layer.weight[1] + layer.weight[2]) * 0.5
                return torch.where(
                    ((ids == 1) | (ids == 2)).unsqueeze(-1), midpoint, value
                )

        return verify

    with ExitStack() as stack:
        for key, layer in layers.items():
            stack.callback(layer.register_forward_hook(hook(key)).remove)
        result = w.forward(models, x, features)
    need(
        all(len(captured[tf]) == 1 and captured[tf][0].ndim == 3 for tf in TF)
        and any(v.ndim == 3 for v in captured["signal"]),
        "SWING_CALLS",
    )
    return result, captured


def contacts(x, outputs, trace, labels, indices, target, clock):
    end, code = target
    primary.observed(target, clock)
    unique = (code == 1) | (code == 2)
    taps = [(k, v) for k, vs in trace.items() for v in vs]
    blocks = [x, *[v for _, v in taps]]
    if unique.any():
        loss = (
            sum(
                cross_entropy(
                    z[unique, end[unique] - 2, 1:3].double(),
                    code[unique] - 1,
                    reduction="sum",
                )
                for z in outputs.values()
            )
            / a.B
        )
        grads = torch.autograd.grad(loss, blocks, allow_unused=True)
        need(grads[0] is not None, "SWING_GRAD_COMPACT")
    else:
        grads = [None] * len(blocks)
    need(
        all(grad is None or torch.isfinite(grad).all() for grad in grads),
        "SWING_FINITE",
    )
    present = unique.cpu().numpy()
    compact = (
        np.zeros(x.shape, bool) if grads[0] is None else grads[0].ne(0).cpu().numpy()
    )
    sequence = {k: np.zeros_like(v, bool) for k, v in labels.items()}
    for (lane, value), grad in zip(taps, grads[1:], strict=True):
        if grad is not None:
            mask = grad.ne(0).any(-1).cpu().numpy()
            if value.ndim == 3:
                sequence[lane] |= mask
            else:
                sequence[lane][:, -1] |= mask
    need(
        not compact[~present].any()
        and not any(v[~present].any() for v in sequence.values()),
        "SWING_MASK",
    )
    result = {}

    def counts(name, occupied, active):
        # Count issues once per code, including when a code occurs many times.
        result[name] = np.stack(
            [occupied.sum(0), occupied[present].sum(0), (occupied & active).sum(0)]
        )

    for lane, ids in labels.items():
        for part, sl in (("snapshot", slice(-1, None)), ("history", slice(None, -1))):
            key = part + ":" + lane
            codes0 = ids[:, sl, None] == LEVELS
            occupied = codes0.any(1)
            counts(
                "sequence:" + key,
                occupied,
                (codes0 & sequence[lane][:, sl, None]).any(1),
            )
            if key in indices:
                counts("compact:" + key, occupied, compact[:, indices[key]])
    return result


def compare(models, x, features, indices, target, clock):
    raw = codes(features)
    labels = compact_values(x, indices, raw)
    original = x.detach().requires_grad_()
    z, trace = evaluate(models, original, features, raw, False)
    stats = contacts(original, z, trace, labels, indices, target, clock)
    baseline = {k: v.detach().cpu() for k, v in z.items()}
    del trace, z
    alternative, _ = evaluate(models, pooled_compact(x, indices), features, raw, True)
    return {
        "original": baseline,
        "pooled": {k: v.detach().cpu() for k, v in alternative.items()},
    }, stats


def metrics(model, z, target, clock, last):
    scores = d.summarize(model, z, target, clock, last)
    end, code = target
    known = (end >= 12) | ((code > 0) & (end <= 12))
    valid = clock[:, 0] & clock[:, 1:12].any(1)
    take = known & valid
    hit = (code > 0) & (end <= 12)
    mass = a.risk.cumulative(z, clock)[:, 11]
    truth = hit[take].double()
    probability = 1 - mass[take, 0]
    common = scores["by_minute"]["60"]["common"]
    nll = scores["nll"]
    return scores, dict(
        rows=len(z),
        unique=nll["directional_hits"],
        prefix=nll["model"]["prefix_nll_per_issue"],
        side=nll["model"]["side_per_directional_hit"],
        all_valid=scores["by_minute"]["60"]["all_valid"],
        **{
            k: common[k]
            for k in (
                "actual_up",
                "actual_down",
                "up",
                "down",
                "brier",
                "auc",
                "mean_p_up",
                "log_loss",
            )
        },
        known_hit=int(take.sum()),
        hits=int(truth.sum()),
        mean_hit=float(probability.mean()),
        hit_brier=float(((probability - truth) ** 2).mean()),
    )


def historical_scores(model, z, target, clock, last):
    """Reproduce SIDE_PRIMARY before 7a728151e. Never use it to rank the arms."""
    # NaN selects the original mass-ratio calculation, including for the prior.
    calculate = d.side._side_metrics

    def original(up, down, positive, previous, constant):
        return calculate(up, down, positive, previous, np.full_like(constant, np.nan))

    with (
        patch.object(
            d.side, "constant_gap", lambda gap, c, k: np.full(len(gap), np.nan)
        ),
        patch.object(d.side, "_side_metrics", original),
    ):
        return d.summarize(model, z, target, clock, last)


def check_result(out, p):
    old = read(p["side_result"])
    current = read(p["rank_result"])["cases"]["80_80"]
    need(out["replayed_logits_sha256"] == old["replayed_logits_sha256"], "SWING_LOGITS")
    need(out["historical_scores"] == old["scores"], "SWING_HISTORICAL")
    need(
        out["scores"]["sequence"] == current["scores"]
        and current["logits_sha256"] == out["replayed_logits_sha256"]["sequence"],
        "SWING_CURRENT",
    )
    need(
        all(
            out["scores"][arm][key] == old["scores"][arm][key]
            for arm in w.ARMS
            for key in ("nll", "gaps", "rows")
        ),
        "SWING_NLL",
    )
    need(
        p["parent_terminal"] == PARENT
        and p["side_terminal"] == SIDE
        and out["checkpoint_sha256"]
        == old["checkpoint_sha256"]
        == out["restored_after_sha256"]
        and out["panel_rows_sha256"]
        == old["panel_rows_sha256"]
        == p["panel_rows_sha256"]
        and out["panel_rows"] == old["panel_rows"] == g.N
        and out["native_forwards"] == p["maximum_native_forwards"] == 512
        and out["gradient_calls"] == p["maximum_gradient_calls_per_arm"] == 256
        and out["optimizer_updates"] == 0
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is False,
        "SWING_STATE",
    )
    years = tuple(map(str, a.TRAIN))
    data = out["reports"]
    keys = {
        f"{arm}:{part}:{lane}"
        for arm in w.ARMS
        for part in ("snapshot", "history")
        for lane in LANES
        if (arm, part, lane) != ("compact", "snapshot", "M5")
    }
    need(set(data) == {*years, "all"} and len(keys) == 23, "SWING_YEARS")
    for year, item in data.items():
        n = 8192 if year == "all" else 2048
        obs = item["support"]
        need(set(obs) == keys, "SWING_KEYS")
        for key, counts in obs.items():
            table = np.array(counts)
            need(
                table.shape == (3, 5)
                and np.issubdtype(table.dtype, np.integer)
                and (table >= 0).all()
                and (table[:-1] >= table[1:]).all()
                and (table <= n).all(),
                "SWING_SUPPORT",
            )
            if year == "all":
                need(
                    np.array_equal(
                        table, sum(np.array(data[y]["support"][key]) for y in years)
                    ),
                    "SWING_TOTAL",
                )
            if key.startswith("compact:"):
                need(
                    counts[:2] == obs[key.replace("compact:", "sequence:")][:2],
                    "SWING_JOIN",
                )
            if ":snapshot:" in key:
                need(
                    sum(counts[0]) == n
                    and sum(counts[1]) == item["original"]["compact"]["unique"],
                    "SWING_SNAPSHOT",
                )
        need(
            obs["sequence:snapshot:signal"][:2] == obs["sequence:snapshot:M5"][:2],
            "SWING_ALIASES",
        )
        for arm in w.ARMS:
            actual = item["original"][arm]
            pooled = item["pooled"][arm]
            need(
                actual["rows"] == n
                and all(
                    actual[k] == pooled[k]
                    for k in (
                        "rows",
                        "unique",
                        "actual_up",
                        "actual_down",
                        "known_hit",
                        "hits",
                    )
                )
                and 0 <= item["changed"][arm] <= n,
                "SWING_MATCHED",
            )
    return True


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", adam.forbid):
        return frozen(p, guard)


def frozen(p, guard):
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
        "SWING_PANEL",
    )
    layout = a.base.previous.genuine._layout(provider.surfaces)
    need(
        layout["names"] == read(p["data_result"])["columns"]
        and provider.profile == layout["profile"],
        "SWING_LAYOUT",
    )
    indices = columns(layout)
    saved = read(p["long_result"])
    opts = matched.restore(p, guard, models, saved, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    calls = 0
    laws = {case: {arm: [] for arm in w.ARMS} for case in CASES}
    blocks = []
    for block in range(g.BLOCKS):
        support = {}
        for x, features, t, c in w.batches(
            provider, pack, target, clock, block, "cuda:0"
        ):
            values, found = compare(models, x, features, indices, t, c)
            for key, counts in found.items():
                support[key] = support.get(key, 0) + counts
            for case in CASES:
                for arm in w.ARMS:
                    laws[case][arm].append(values[case][arm])
            calls += 1
        blocks.append(support)
        if (block + 1) % d.PROBES == 0:
            print("SWING", block + 1, calls, flush=True)
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    scores, hashes, reports, historical = {}, {}, {}, {}
    for case in CASES:
        for arm in w.ARMS:
            laws[case][arm] = torch.cat(laws[case][arm])
    for year in (*a.TRAIN, "all"):
        take = np.ones(len(rows), bool) if year == "all" else years == year
        part = [blocks[i] for i in np.flatnonzero(take[:: a.B])]
        item = dict(
            support={k: sum(v[k] for v in part).tolist() for k in blocks[0]}, changed={}
        )
        for case in CASES:
            item[case] = {}
            for arm in w.ARMS:
                z = laws[case][arm][take]
                base, metrics0 = metrics(
                    models[arm],
                    z,
                    tuple(v[take] for v in target),
                    clock[take],
                    last[take],
                )
                item[case][arm] = metrics0
                if year == "all" and case == "original":
                    scores[arm] = base
                    historical[arm] = historical_scores(
                        models[arm], z, target, clock, last
                    )
                    hashes[arm] = hashlib.sha256(z.numpy().tobytes()).hexdigest()
        for arm in w.ARMS:
            item["changed"][arm] = int(
                (laws["original"][arm][take] != laws["pooled"][arm][take])
                .any((1, 2))
                .sum()
            )
        reports[str(year)] = item
    after = w.digest(w.snapshot(models, opts, 80, saved["trajectory"]))
    need(
        after == saved["final_sha256"]
        and all(
            not sub.training for model in models.values() for sub in model.modules()
        )
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "SWING_FROZEN",
    )
    out = dict(
        panel_rows=len(rows),
        panel_rows_sha256=digest,
        checkpoint_sha256=saved["final_sha256"],
        restored_after_sha256=after,
        scores=scores,
        historical_scores=historical,
        replayed_logits_sha256=hashes,
        reports=reports,
        columns=indices,
        gradient_calls=calls,
        native_forwards=calls * 2,
        model_weights_unchanged=True,
        reference_replay=True,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        limitation="TRAIN diagnostic of a fixed checkpoint. Pooling changes these inputs or lookup outputs only. Other fields can still describe the same state. Derivative contact does not prove predictive utility.",
    )
    check_result(out, p)
    return out
