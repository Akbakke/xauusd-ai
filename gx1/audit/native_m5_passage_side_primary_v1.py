"""Independent, frozen side-primary check on the matched step-80 TRAIN panel."""

import hashlib
import math

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from gx1.audit import native_m5_passage_gradient_v1 as g
from gx1.contracts import entry_model_native_input_normalization_v1 as norm_contract

w, d, a, h, need, read, ref = g.w, g.d, g.a, g.h, g.need, g.read, g.ref
NAME = "M5_FIRST_PASSAGE_SIDE_PRIMARY_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(g.ROOT / "TERMINAL.json"),
    sha256="3acffc6f66422257834cf4c755f7a39d80f0716b7bee61d5279449c7ebef537f",
)
# The existing independent double-precision direction-loss test sets this bound.
ATOL, RTOL = 1e-9, 1e-5


def sources():
    return sorted(
        [*g.sources(), ref(h.REPO / "gx1/audit/native_m5_passage_side_primary_v1.py")],
        key=lambda x: x["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    need(
        q["name"] == NAME
        and q["source_commit"] == live["source_commit"] == head
        and q["sources"] == sources()
        and q["cases_passed"] > 0
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["real_models_or_data_loaded"] is False,
        "SIDE_SOURCE",
    )
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    lane = policy[g.NAME.lower()]
    t = read(PARENT)
    old = read(t["plan"], g.PLAN)
    prior = read(t["result"], g.ROOT / "RESULT.json")
    need(
        lane == node[g.NAME.lower()]
        and lane["terminal"] == PARENT
        and lane["plan"] == t["plan"] == prior["plan"]
        and lane["result"] == t["result"]
        and lane["remaining_invocations"] == t["remaining_invocations"] == 0
        and t["status"] == "COMPLETE"
        and t["exit_code"] == 0
        and lane["execution_authorized"]
        is t["relaunch_allowed"]
        is t["test_data_used"]
        is prior["dev_scored"]
        is prior["training_authorized"]
        is False
        and t["source_unchanged"]
        is prior["gradient_panel"]
        is prior["model_weights_unchanged"]
        is True
        and prior["optimizer_updates"] == 0,
        "SIDE_CONSUMED",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=g.NAME
    )
    before = {h.typed(v): v for v in read(old["qualification"])["sources"]}
    after = {h.typed(v): v for v in q["sources"]}
    need(
        set(before) <= set(after)
        and all(
            before[k] == after[k]
            or k.relative_to(h.REPO).as_posix()
            in {
                "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
                "gx1/audit/native_m5_passage_gradient_v1.py",
                "scripts/collect_gx1_handover_readonly.py",
                "scripts/gx1_capped_run.sh",
                "scripts/gx1_handover.sh",
                "tests/test_gx1_passage_handover_status.py",
                "tests/test_native_m5_passage_diagnosis_v1.py",
            }
            for k in before
        )
        and after[h.REPO / "gx1/audit/native_m5_passage_gradient_v1.py"]["sha256"]
        == "e7fe37d4e0b3269af4dfff4465c9938cb52de0db5f5a8cf5ef6a218988025e70",
        "SIDE_UNCHANGED",
    )
    saved = read(old["long_result"])
    data = {k: v for k, v in old["inputs"].items() if k != "step32"}
    need(
        old["name"] == g.NAME
        and old["years"] == list(a.TRAIN)
        and set(data)
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            a.SHARED_STATE,
            w.seq.STATE,
            "feature_archive",
            w.CHECKPOINT,
        }
        and data[w.CHECKPOINT] == saved["outputs"][w.CHECKPOINT]["arrays"]
        and saved["cursor"] == 80
        and saved["final_sha256"]
        == prior["checkpoint_sha256"]
        == saved["checkpoint_sha256"]
        and saved["trajectory"]["parent"]["recipe"] == w.recipe()
        and all(
            live[k] == old["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and old["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and g.N == prior["panel_rows"] == g.BLOCKS * a.B == 8192
        and a.B == 256
        and w.MICRO == 32
        and old["blocks"]
        == {
            str(y): d.blocks(y, n)
            for y, n in zip(a.TRAIN, old["basis"]["rows_per_partition"], strict=True)
        },
        "SIDE_STEP80",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        inputs=data,
        **{
            k: old[k]
            for k in (
                "factory",
                "snapshot",
                "data_result",
                "scale_result",
                "sequence_result",
                "long_result",
                "origins",
                "basis",
                "blocks",
                "execution",
                "years",
            )
        },
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        selection=False,
        checkpoint_step=80,
        panel_rows_sha256=prior["panel_rows_sha256"],
        maximum_native_forwards=2 * g.N // w.MICRO,
        maximum_gradient_calls_per_arm=6 * g.N // w.MICRO,
        shared_atol=ATOL,
        shared_rtol=RTOL,
        question="At frozen step 80 do all shared gradients match independent unique-side CE, and the readout the four-way observed prefix, each divided by 256?",
        stop="Check masks, empty and ambiguous subsets, both arms, eight families, five TF, exact replay, prior summaries and state. No updates or selection.",
        estimate="About 10 min from 576.44s for the same 512 paired forwards and three shared backward passes per microbatch. Here two shared plus readout checks.",
    )


def observed(target, clock):
    """Build the reference from row ends and weekly clock independently."""
    end, code = target
    lead = torch.arange(2, clock.shape[1] + 1, device=clock.device)
    use = clock[:, :1] & clock[:, 1:] & (lead <= end[:, None])
    hit = (code > 0)[:, None] & (lead == end[:, None])
    labels = torch.where(hit, code[:, None], 0)
    native, actual = a.risk._observed(*target, clock)
    need(
        torch.equal(native, use)
        and torch.equal(actual, labels)
        and not (hit & ~use).any(),
        "SIDE_MASK",
    )
    return use, labels


def independent(model, logits, target, clock, inputs):
    """Use original event indices for binary CE. No candidate decomposition."""
    use, labels = observed(target, clock)
    end, code = target
    side = (code == 1) | (code == 2)
    named = {k: p for k, p in model.named_parameters() if p.requires_grad}
    head = {k: p for k, p in named.items() if k.startswith("readout.")}
    shared = {k: p for k, p in named.items() if k not in head}
    expected = dict.fromkeys(named)
    contact = {}
    if use.any():
        loss = cross_entropy(logits[use].double(), labels[use], reduction="sum") / a.B
        grad = torch.autograd.grad(loss, tuple(head.values()), retain_graph=True)
        expected.update(zip(head, grad, strict=True))
    if side.any():
        # A hit at original lead two uses the first post-anchor logit.
        z = logits[side, end[side] - 2, 1:3].double()
        loss = cross_entropy(z, code[side] - 1, reduction="sum") / a.B
        grad = torch.autograd.grad(
            loss,
            (*shared.values(), *inputs.values()),
            allow_unused=True,
            retain_graph=True,
        )
        expected.update(zip(shared, grad[: len(shared)], strict=True))
        for key, v in zip(inputs, grad[len(shared) :], strict=True):
            need(v is not None and torch.isfinite(v).all(), "SIDE_INPUT_" + key)
            contact[key] = v.ne(0).flatten(0, -2).any(0)
    return (
        expected,
        dict(cells=int(use.sum()), unique=int(side.sum()), denominator=a.B),
        contact,
    )


def compare(actual, expected):
    need(
        actual.keys() == expected.keys()
        and all(
            (v is None and expected[k] is None)
            or (
                v is not None
                and expected[k] is not None
                and v.shape == expected[k].shape
                and v.dtype == expected[k].dtype
                and v.device == expected[k].device
            )
            for k, v in actual.items()
        ),
        "SIDE_PARAMETER_SUPPORT",
    )
    checks = {}
    for group in ("shared", "readout"):
        names = [
            k
            for k, v in actual.items()
            if v is not None and k.startswith("readout.") == (group == "readout")
        ]
        if not names:
            continue
        left, right = (
            torch.cat([mapping[k].flatten() for k in names])
            for mapping in (actual, expected)
        )
        delta = (left - right).abs()
        maximum = float(delta.max())
        ok = maximum == 0 or (
            group == "shared" and torch.allclose(left, right, atol=ATOL, rtol=RTOL)
        )
        need(
            ok and bool(torch.isfinite(right).all()),
            f"SIDE_MISMATCH {group} max_abs={maximum}",
        )
        checks[group] = dict(
            max_abs=maximum,
            different=int(delta.count_nonzero()),
            elements=delta.numel(),
            tensors=len(names),
        )
    return checks


def check_micro(model, candidate, logits, replay, target, clock, inputs):
    """Use only existing rows. Splits are extra support checks, never score rows."""
    need(
        torch.equal(
            logits.detach().view(torch.int32), replay.detach().view(torch.int32)
        ),
        "SIDE_OUTPUT",
    )
    actual, support = candidate
    expected, counts, contact = independent(model, replay, target, clock, inputs)
    need(support == counts, "SIDE_COUNTS")
    checks = compare(actual, expected)
    calls = 2 * len(checks)
    use, _ = observed(target, clock)
    active = use.any(1)
    code = target[1]
    subsets = {"no_cells": ~active, "no_unique": active & ((code == 3) | (code <= 0))}
    extra = {}
    for role, mask in subsets.items():
        if not mask.any():
            continue
        z = replay[mask]
        t, c = tuple(v[mask] for v in target), clock[mask]
        truth, info, _ = independent(model, z, t, c, {})
        result, got = g.side_primary_gradients(model, z, t, c)
        groups = compare(result, truth)
        need(
            got == info
            and info["unique"] == 0
            and set(groups) == ({"readout"} if role == "no_unique" else set()),
            "SIDE_UNSUPPORTED",
        )
        calls += 2 * len(groups)
        extra[role] = int(mask.sum())
    return actual, contact, dict(**counts, **extra, comparisons=checks, calls=calls)


def coverage(profile, groups, seen, touched):
    families = profile["mtf_indices_by_specialist"]

    def found(group):
        return sorted(
            name
            for name in families
            if any(
                k.startswith("backbone." + group + "." + name + ".") for k in touched
            )
        )

    local, mtf = found("specialist_encoder"), found("mtf_family_encoder")
    tf_fields = {
        tf: {
            key: int(seen[tf][list(ids)].count_nonzero())
            for key, ids in families.items()
        }
        for tf in a.base.TIMEFRAMES
    }
    columns = {
        k: int(seen["compact"][idx].count_nonzero()) for k, idx in groups.items()
    }
    return dict(
        local=local, mtf=mtf, sequence_fields=tf_fields, compact_columns=columns
    )


def require_coverage(paths):
    profile = a.profiles.compile_technical_only_entry_execution_profile()
    families = profile["mtf_indices_by_specialist"]
    fields, cols = paths["sequence_fields"], paths["compact_columns"]
    # Categorical swing-state codes are integer indices into embeddings.
    domains = norm_contract.MTF_SEMANTIC_CATEGORICAL_DOMAINS
    names = profile["physical_field_names"]["mtf"]
    categorical = {names.index(field) for field in domains}
    widths = {k: len(set(ids) - categorical) for k, ids in families.items()}
    need(
        len(families) == 8
        and set(fields) == set(a.base.TIMEFRAMES)
        and all(
            set(v) == set(families)
            and all(type(n) is int and 0 <= n <= widths[k] for k, n in v.items())
            for v in fields.values()
        )
        and set(cols)
        == {
            "native_D1",
            *("tf:" + tf for tf in fields),
            *("family:" + k for k in families),
        }
        and all(type(n) is int and 0 <= n <= a.base.WIDTH for n in cols.values())
        and all(set(paths[k]) <= set(families) for k in ("local", "mtf")),
        "SIDE_COVERAGE",
    )
    # Preserve a real zero as a finding, separately from a missing measurement.
    return (
        all(set(paths[k]) == set(families) for k in ("local", "mtf"))
        and all(v == widths for v in fields.values())
        and all(cols.values())
    )


def check_result(out, p):
    prior = read(p["parent_result"])
    need(
        out["side_primary_check"] is True
        and out["panel_rows"] == prior["panel_rows"] == g.N
        and out["panel_rows_sha256"]
        == p["panel_rows_sha256"]
        == prior["panel_rows_sha256"]
        and out["checkpoint_sha256"]
        == prior["checkpoint_sha256"]
        == out["restored_after_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["optimizer_updates"] == 0
        and out["model_weights_unchanged"] is True
        and out["scores"] == prior["scores"]["80"]
        and out["test_data_used"]
        is out["training_authorized"]
        is out["dev_scored"]
        is False
        and set(out["arms"]) == set(w.ARMS)
        and set(out.get("replayed_logits_sha256", {})) == set(w.ARMS)
        and "coverage" in out
        and require_coverage(out["coverage"]) is out["contact_complete"],
        "SIDE_PARITY",
    )
    for key, rec in out["arms"].items():
        nll = prior["scores"]["80"][key]["nll"]
        need(
            rec["cells"] == nll["observed_cells"]
            and rec["unique"] == nll["directional_hits"]
            and rec["microbatches"] == g.N // w.MICRO
            and rec["no_unique"] + rec["no_cells"] + rec["unique"] == g.N
            and rec["no_unique"] >= nll["cells_by_class"][3]
            and rec["calls"]
            == 2
            * (
                rec["comparisons"]["shared"]["microbatches"]
                + rec["comparisons"]["readout"]["microbatches"]
                + rec["no_unique_checks"]
            )
            and 0 < rec["no_unique_checks"] <= rec["microbatches"]
            and rec["calls"] <= p["maximum_gradient_calls_per_arm"]
            and len(rec["shared_norms"]) == len(prior["per_batch"]) == g.BLOCKS
            and np.allclose(
                rec["shared_norms"],
                [v[key]["shared"]["norm"]["side"] for v in prior["per_batch"]],
                atol=ATOL,
                rtol=RTOL,
            )
            and all(
                rec["comparisons"][k]["elements"] > 0 for k in ("shared", "readout")
            )
            and rec["comparisons"]["readout"]["different"] == 0,
            "SIDE_TOTALS",
        )
    return True


def summarize(records):
    values = {
        k: sum(r.get(k, 0) for r in records)
        for k in ("cells", "unique", "no_cells", "no_unique", "calls")
    }
    checks = {}
    for group in ("shared", "readout"):
        entries = [
            r["comparisons"][group] for r in records if group in r["comparisons"]
        ]
        checks[group] = dict(
            microbatches=len(entries),
            max_abs=max(v["max_abs"] for v in entries),
            **{
                k: sum(v[k] for v in entries)
                for k in ("tensors", "elements", "different")
            },
        )
    return dict(
        **values,
        microbatches=len(records),
        comparisons=checks,
        no_unique_checks=sum("no_unique" in r for r in records),
    )


def measure(p, guard):
    models, provider, *first = w.build(p, guard)
    pack, target, clock = g.panel(p, guard, first)
    del first
    rows = pack["source_rows"]
    row_hash = hashlib.sha256(rows.tobytes()).hexdigest()
    need(
        row_hash == p["panel_rows_sha256"]
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"]),
        "SIDE_PANEL",
    )
    saved = read(p["long_result"])
    ck = saved["outputs"][w.CHECKPOINT]
    arrays = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    opts = {k: w.optimizer(m) for k, m in models.items()}
    w.restore(models, opts, arrays, 80, saved["trajectory"], saved["final_sha256"])
    del arrays
    for m in models.values():
        m.eval()
    groups = d.compact_routes(
        provider.profile,
        read(p["data_result"])["columns"],
        d.donor.routes(provider.profile),
    )
    laws, records = ({k: [] for k in w.ARMS} for _ in range(2))
    seen, touched = {}, {}
    norms = {k: [] for k in w.ARMS}
    forwards = 0
    for block in range(g.BLOCKS):
        sums = {}
        for x, features, t, c in w.batches(
            provider, pack, target, clock, block, "cuda:0"
        ):
            outputs = w.forward(models, x, features)
            candidate = {
                arm: g.side_primary_gradients(models[arm], z, t, c)
                for arm, z in outputs.items()
            }
            # Independent graph after candidate, with TF derivatives only on the reference pass.
            xf = x.detach().requires_grad_()
            raw = dict(features)
            inputs = {"compact": {"compact": xf}, "sequence": {}}
            for tf in a.base.TIMEFRAMES:
                lane = "seq_" + tf.lower()
                raw[lane] = features[lane].detach().requires_grad_()
                inputs["sequence"][tf] = raw[lane]
            replay = w.forward(models, xf, raw)
            forwards += 2
            for arm in w.ARMS:
                grads, contact, record = check_micro(
                    models[arm],
                    candidate.pop(arm),
                    outputs[arm],
                    replay[arm],
                    t,
                    c,
                    inputs[arm],
                )
                laws[arm].append(outputs[arm].detach().cpu())
                records[arm].append(record)
                for field, v in contact.items():
                    if field in seen:
                        seen[field].logical_or_(v)
                    else:
                        seen[field] = v
                if arm == "sequence":
                    for k, v in grads.items():
                        if v is not None and k.startswith(
                            (
                                "backbone.specialist_encoder.",
                                "backbone.mtf_family_encoder.",
                            )
                        ):
                            live = v.ne(0).any()
                            if k in touched:
                                touched[k].logical_or_(live)
                            else:
                                touched[k] = live
                # Same parameter order as GRADIENT 001, already divided by 256.
                vector = torch.cat(
                    [
                        (
                            torch.zeros_like(v) if grads[k] is None else grads[k]
                        ).flatten()
                        for k, v in models[arm].named_parameters()
                        if v.requires_grad and not k.startswith("readout.")
                    ]
                )
                if arm in sums:
                    sums[arm].add_(vector)
                else:
                    sums[arm] = vector
                del grads, vector
            del outputs, replay, candidate
        for arm, v in sums.items():
            norms[arm].append(float(torch.linalg.vector_norm(v.cpu().double())))
        if (block + 1) % d.PROBES == 0:
            print("SIDE_PRIMARY", block + 1, forwards, flush=True)
    scores, hashes = {}, {}
    last = torch.tensor(pack["current_sign"], dtype=torch.int64) - 1
    for arm, values in laws.items():
        z = torch.cat(values)
        scores[arm] = d.summarize(models[arm], z, target, clock, last)
        hashes[arm] = hashlib.sha256(z.numpy().tobytes()).hexdigest()
    after = w.digest(w.snapshot(models, opts, 80, saved["trajectory"]))
    need(
        after == saved["final_sha256"]
        and all(not sub.training for m in models.values() for sub in m.modules())
        and all(v.grad is None for m in models.values() for v in m.parameters()),
        "SIDE_FROZEN",
    )
    paths = coverage(
        provider.profile,
        groups,
        {k: v.cpu() for k, v in seen.items()},
        {k for k, v in touched.items() if bool(v)},
    )
    out = dict(
        side_primary_check=True,
        panel_rows=g.N,
        panel_rows_sha256=row_hash,
        checkpoint_sha256=saved["final_sha256"],
        restored_after_sha256=after,
        native_forwards=forwards,
        arms={k: dict(summarize(v), shared_norms=norms[k]) for k, v in records.items()},
        contact_complete=require_coverage(paths),
        coverage=paths,
        scores=scores,
        replayed_logits_sha256=hashes,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out


@torch.no_grad()
def side_primary_clip(gradients):
    """Offline alternative for a summed nominal batch. Never touch model .grad.

    Preserve the shared vector. Limit the four-way readout to the remaining
    L2 radius. If the shared vector alone consumes the ceiling we cannot keep
    it intact and leave room for a readout. Do not silently drop either.
    """
    out = {k: None if v is None else v.detach().clone() for k, v in gradients.items()}
    live = {k: v for k, v in out.items() if v is not None}
    if not live:
        return out
    heads = [v for k, v in live.items() if k.startswith("readout.")]
    shared = [v for k, v in live.items() if not k.startswith("readout.")]
    need(
        heads and all(w.allowed(k) and v.is_floating_point() for k, v in live.items()),
        "SIDE_CLIP_GROUPS",
    )

    def norm(vectors):
        if not vectors:
            return 0.0
        lengths = torch.stack(
            [torch.linalg.vector_norm(v, dtype=torch.float64) for v in vectors]
        )
        return float(torch.linalg.vector_norm(lengths))

    s = norm(shared)
    need(s < w.CLIP, "SIDE_CLIP_NO_HEAD_ROOM")
    # Same native clip operation, only the readout radius changes.
    scratch = []
    for v in heads:
        proxy = torch.empty_like(v)
        proxy.grad = v
        scratch.append(proxy)
    torch.nn.utils.clip_grad_norm_(
        scratch,
        math.sqrt((w.CLIP - s) * (w.CLIP + s)),
        error_if_nonfinite=True,
        foreach=False,
    )
    need(math.hypot(s, norm(heads)) <= w.CLIP, "SIDE_CLIP_CEILING")
    return out


def clip_comparison():
    """Reconstruct L2 coupling from stored group norms, not an AdamW step.

    The readout total is from GRADIENT 001's component sum. Its rounding can
    differ from native FP32 accumulation. No claim about a learned change.
    """
    lane = read(ref(h.POLICY))[NAME.lower()]
    terminal = read(lane["terminal"], ROOT / "TERMINAL.json")
    p = read(terminal["plan"], PLAN)
    out = read(terminal["result"], ROOT / "RESULT.json")
    need(
        lane["state"] == "COMPLETE_CONSUMED"
        and not lane["remaining_invocations"]
        and terminal["status"] == "COMPLETE"
        and terminal["exit_code"] == 0
        and terminal["result"] == lane["result"]
        and terminal["plan"] == lane["plan"] == out["plan"]
        and p["parent_terminal"] == PARENT
        and p["parent_result"] == read(PARENT)["result"]
        and terminal["claim"] == out["claim"],
        "SIDE_CLIP_RECEIPT",
    )
    check_result(out, p)
    prior = read(p["parent_result"])
    saved = read(p["long_result"])
    need(
        saved["trajectory"]["parent"]["recipe"] == w.recipe()
        and saved["final_sha256"] == out["checkpoint_sha256"],
        "SIDE_CLIP_RECIPE",
    )
    report = {}
    for arm in w.ARMS:
        pairs = []
        for s, row in zip(
            out["arms"][arm]["shared_norms"], prior["per_batch"], strict=True
        ):
            head = row[arm]["readout"]["norm"]["total"]
            need(
                math.isfinite(s) and s > 0 and math.isfinite(head) and head >= 0,
                "SIDE_NORMS",
            )
            values = torch.tensor([s, head], dtype=torch.float64)
            joint = torch.empty_like(values)
            joint.grad = values.clone()
            torch.nn.utils.clip_grad_norm_(
                [joint], w.CLIP, error_if_nonfinite=True, foreach=False
            )
            protected = side_primary_clip(
                {"shared.weight": values[:1], "readout.weight": values[1:]}
            )
            need(protected["shared.weight"].item() == s, "SIDE_CLIP_SHARED_CHANGED")
            pairs.append(
                (
                    head > w.CLIP,
                    joint.grad[0].item() / s,
                    math.hypot(s, protected["readout.weight"].item()),
                )
            )
        original = [v["arms"][arm]["norm_before_clip"] for v in saved["steps"]]
        report[arm] = dict(
            batches=len(pairs),
            readout_alone_over_clip=sum(x[0] for x in pairs),
            joint_reduced_shared=sum(x[1] < 1 for x in pairs),
            joint_median_shared_fraction=float(np.median([x[1] for x in pairs])),
            protected_shared_exact=len(pairs),
            max_protected_total=max(x[2] for x in pairs),
            historical_steps=len(original),
            historical_above_clip=sum(x > w.CLIP for x in original),
        )
    return report
