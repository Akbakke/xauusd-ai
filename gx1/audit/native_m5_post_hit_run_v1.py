"""Frozen TRAIN label, INITIAL and gradient checks for the post-hit law. No fit."""

import hashlib
import math
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_v1 as task
from gx1.audit import native_m5_first_passage_training_run_v1 as trainer
from gx1.audit import native_m5_passage_pair_rank_v1 as parent
from gx1.audit import native_m5_historical_path_session_v1 as session

w, path, a = task.train, task.path, task.a
h, need, read, ref = trainer.h, trainer.need, trainer.read, trainer.ref
NAME = "M5_FIRST_PASSAGE_POST_HIT_INITIAL_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = trainer.side(NAME, "PLAN")
RUNTIME = trainer.side(NAME, "RUNTIME")
QUALIFICATION = trainer.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="5cae69db0daff99e395db4c354ef15535833b2846cb367b402ebbf762bb84cf2",
)


def plan():
    p = session.admission(NAME, PARENT, parent.NAME)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    e = goal["evidence"]
    prior = e["passage_recent_readout_spec"]
    order = e["passage_opposite"]
    lead = e["passage_lead_coverage"]
    old = read(order["plan"])
    full, origins, initial = trainer.verify_base()
    q = read(p["qualification"])
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    keys = {str(y) for y in a.TRAIN} | set(a.TARGETS) | {"feature_archive", w.seq.STATE}
    need(
        p["parent_result"] == e["passage_pair_rank"]["result"]
        and parent.check_result(read(p["parent_result"]), read(p["parent_plan"]))
        and e["full_epoch_readiness"]["decision"]
        == "NOT_READY_FOR_FULL_DIRECTION_EPOCH"
        and q["name"] == NAME
        and live["source_commit"] == p["source_commit"]
        and all(
            live[k] == full["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and p["timeframes"] == ["M5", "M15", "H1", "H4", "D1"]
        and p["horizons"] == list(path.risk.HORIZONS)
        and all(
            p[k] == full[k]
            for k in ("snapshot", "data_result", "timeframes", "horizons")
        )
        and full["basis"] == old["basis"]
        and full["years"] == list(a.TRAIN) == [2021, 2022, 2023, 2024]
        and set(full["inputs"]) == keys
        and old["raw"]["raw_tape"] == prior["bindings"]["raw_tape"]
        and old["distance"] == a.first.hit.THRESHOLD == 0.5
        and full["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and read(order["terminal"])["result"] == order["result"]
        and read(lead["terminal"])["result"] == lead["result"]
        and initial["sequence"] == e["full_epoch_readiness"]["sources"]["sequence"]
        and origins["sequence"] in full["evidence"]
        and full["maximum_native_forwards"] == 1109,
        "POST_BASE",
    )
    compact = read(origins["compact"])["outputs"][a.SHARED_STATE]["arrays"]
    p.update(
        {
            k: full[k]
            for k in (
                "years",
                "basis",
                "factory",
                "scale_result",
                "train_masks",
                "sequence_result",
                "execution",
                "maximum_native_forwards",
            )
        }
    )
    p.update(
        inputs={
            **full["inputs"],
            "raw_tape": old["raw"]["raw_tape"],
            a.SHARED_STATE: compact,
        },
        origins=origins,
        raw=old["raw"],
        axes=old["axes"],
        blocks=old["blocks"],
        runtime=ref(RUNTIME),
        metadata={"runtime": live},
        sequence_control=initial["sequence"],
        order_result=order["result"],
        lead_result=lead["result"],
        evidence=[
            ref(RUNTIME),
            order["terminal"],
            order["plan"],
            order["result"],
            lead["terminal"],
            lead["result"],
            initial["sequence"],
            origins["compact"],
            *full["evidence"],
        ],
        first_later_issue_ns=prior["dev_axes"]["2025"]["first_issue_ns"],
        function=path.FUNCTION,
        selection=False,
        dev_scored=False,
        question="Do both native TRAIN models reproduce INITIAL and distinguish later direction and subsequent opposite touches without any future input?",
        mechanism="Unchanged first passage plus conditional opposite-touch likelihood after unique first and a direct three-class close log score divided by 288. Original 256 nominal rows including tails. Price comparison at +5 vs issue, then vs +5. Exact equality is separate from local quiet. Gaps censor unresolved paths, never an observed endpoint pair. TRAIN prior only. No future price, availability or event in forward.",
        stop="Exact matched first forecasts, hidden hashes, all observed prices, ordered support and purged controls. Independent full scores and nonzero separate output gradients on actual TRAIN. No optimizer, DEV score, TEST or model selection.",
        resources="1109 frozen forward batches per arm with the four real tails. Reuse first and last batch computations for gradient probes at the readouts. Full guarded route.",
    )
    return p


def expected_cost(record, reference, control):
    # Independent binary log score by event totals, plus three categorical
    # counts per horizon. Work in double from the exact INITIAL float logits.
    n = np.asarray(record["exposures"])
    k = np.asarray(record["events"])
    z = reference["opposite_logits"].numpy().astype(np.float64)
    second = (np.logaddexp(0, z) * (n - k) + np.logaddexp(0, -z) * k).sum()
    rates = reference["close_counts"].numpy().astype(np.float64)
    base = (
        np.log(rates / rates.sum(1, keepdims=True))
        .astype(np.float32)
        .astype(np.float64)
    )
    close = (
        (np.logaddexp.reduce(base, axis=1, keepdims=True) - base)
        * np.asarray(record["counts"])
    ).sum() / path.H
    return np.array([control["prefix_nll_sum"], second, close])


def gradient_probe(head, hidden, target, clock):
    values = path.terms(head(hidden.clone()), *target, clock, nominal_batch_rows=a.B)
    out = {}
    for tag, loss, weight in zip(
        path.Output._fields,
        values,
        (head.weight, head.opposite.weight, head.close_weight),
        strict=True,
    ):
        (g,) = torch.autograd.grad(loss, weight)
        need(torch.isfinite(g).all(), "POST_GRAD_FINITE")
        out[tag] = float(g.norm())
    return out


def evaluate(models, provider, pack, y, clock):
    rows = pack["source_rows"]
    device = models["sequence"].readout.weight.device
    digest = hashlib.sha256()
    costs = np.zeros(3)
    probes = {}
    batches = 0
    for take in a.batches(len(rows)):
        ids = rows[take]
        target = tuple(
            t[take].to(
                device=device, dtype=torch.bool if t.dtype == torch.bool else torch.long
            )
            for t in y
        )
        opened = clock[take].to(device)
        with torch.inference_mode():
            raw = provider.gather(ids, max_rows=a.B)
            seq, hidden = models["sequence"](
                **{k: torch.from_numpy(v).to(device) for k, v in raw.items()}
            )
            x = torch.from_numpy(pack["values"][take]).to(device)
            compact = models["compact"](x)
            digest.update(hidden.cpu().contiguous().numpy().tobytes())
            head = models["sequence"].readout
            need(
                all(torch.equal(u, v) for u, v in zip(seq, compact, strict=True))
                and all(
                    torch.equal(v, b.expand_as(v))
                    for v, b in zip(
                        seq,
                        (head.base_logits, head.opposite.reference, head.close_base),
                        strict=True,
                    )
                ),
                "POST_ZERO_RESIDUAL",
            )
            scores = path.terms(seq, *target, opened, nominal_batch_rows=a.B)
            costs += torch.stack(scores).cpu().numpy() * a.B
        if batches == 0 or take.stop == len(rows):
            model = models["compact"]
            with torch.no_grad():
                h = model.shared(
                    a.base.normalize_compact(
                        x, model.input_mean, model.input_scale, model.range_pairs
                    )
                )
            probes[str(batches)] = {
                arm: gradient_probe(models[arm].readout, rep, target, opened)
                for arm, rep in (("compact", h), ("sequence", hidden[:, 0]))
            }
        batches += 1
    return dict(
        hidden_sha256=digest.hexdigest(),
        batches=batches,
        loss_sums=costs.tolist(),
        gradients=probes,
    )


def check_result(result, p):
    records = result["labels"]
    reference, empty, single = task.year_reference(p, records)
    control = read(p["sequence_control"])["years"]
    order = read(p["order_result"])["years"]
    need(
        result["function"] == p["function"] == path.FUNCTION
        and result["train_masks"] == p["train_masks"]
        and result["model_weights_unchanged"] is result["full_train_forward"] is True
        and result["optimizer_updates"] == 0
        and result["outputs"] == {}
        and all(
            result[k] is False
            for k in (
                "dev_scored",
                "test_data_used",
                "training_authorized",
                "economic_edge_proven",
            )
        )
        and result["reference_sha256"]
        == w.digest({k: v.numpy() for k, v in reference.items()})
        and result["empty"] == empty.sum(0).tolist()
        and result["single"] == single.sum(0).tolist()
        and set(records) == set(result["years"]) == set(control)
        and sum(row["batches"] for row in result["years"].values())
        == p["maximum_native_forwards"]
        and sum(v["rows"] for v in records.values()) == p["basis"]["fit_rows"]
        and 0 < result["cuda_peak_reserved_bytes"] <= w.f.cuda.core.LARGER_VRAM_MAX,
        "POST_INITIAL_RESULT",
    )
    for year, report in result["years"].items():
        actual = records[year]
        old = control[year]
        want = expected_cost(actual, reference, old)
        need(
            report["hidden_sha256"] == old["hidden_sha256"]
            and report["batches"] == old["batches"]
            and actual["rows"] == old["rows"] == p["axes"][year]["rows"]
            and actual["hour_states"] == order[year]["states"][task.HOUR - 1]
            and sum(actual["hour_states"]) == sum(actual["hour_sides"])
            and len(actual["label_sha256"]) == 64
            and np.asarray(report["loss_sums"]).shape == (3,)
            and np.allclose(report["loss_sums"], want, atol=1.0e-6, rtol=0)
            and set(report["gradients"]) == {"0", str(old["batches"] - 1)}
            and all(
                set(arms) == set(w.ARMS)
                and all(
                    set(probe) == set(path.Output._fields)
                    and all(math.isfinite(v) and v > 0 for v in probe.values())
                    for probe in arms.values()
                )
                for arms in report["gradients"].values()
            ),
            "POST_INITIAL_REPLAY_" + year,
        )
    return True


def measure(p, guard):
    a.reset()
    tape = task.native_train_tape(p, guard)
    keep = task.retained_rows(p, tape)
    facts, records = {}, {}
    for year in p["years"]:
        facts[year], records[str(year)] = task.prepare_year(
            p, guard, year, tape, keep[year]
        )
        print("POST_LABELS", year, records[str(year)]["hour_sides"], flush=True)
    del tape
    reference, empty, single = task.year_reference(p, records)
    models, provider, pack, base, clock = w.build(p, guard)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for m in models.values():
        task.attach(m, reference)

    def identity():
        return {k: w.digest(a.state_arrays(m)) for k, m in models.items()}

    before = identity()
    reports = {}
    for year in p["years"]:
        if year != a.TRAIN[0]:
            pack, z, clock = w.partition(p, guard, year)
            base = a.tensors(z)
            del z
        y = facts.pop(year)
        need(
            all(torch.equal(u, v) for u, v in zip(base, y[:2], strict=True))
            and task.target_digest(pack, clock, y) == records[str(year)]["label_sha256"]
            and np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"])
            and not any(
                layer.training for m in models.values() for layer in m.modules()
            ),
            "POST_FORWARD_JOIN",
        )
        reports[str(year)] = evaluate(models, provider, pack, y, clock)
        print("POST_INITIAL", year, reports[str(year)]["loss_sums"], flush=True)
        del pack, base, y, clock
    need(
        before == identity()
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "POST_INITIAL_IMMUTABLE",
    )
    out = dict(
        function=path.FUNCTION,
        labels=records,
        years=reports,
        train_masks=p["train_masks"],
        reference_sha256=w.digest({k: v.numpy() for k, v in reference.items()}),
        initial_sha256=before,
        empty=empty.sum(0).tolist(),
        single=single.sum(0).tolist(),
        model_weights_unchanged=True,
        full_train_forward=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        outputs={},
    )
    check_result(out, p)
    return out
