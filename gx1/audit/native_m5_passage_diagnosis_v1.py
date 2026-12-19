"""One frozen step-80 attribution on TRAIN. No model selection or optimizer steps."""

import hashlib
import numpy as np
import torch
from gx1.audit import native_m5_first_passage_training_run_v1 as runner
from gx1.audit import native_m5_passage_donors_v1 as donor
from gx1.audit import native_m5_passage_scale_transfer_v1 as transfer
from gx1.audit import native_m5_passage_side_metrics_v1 as side

w, a, h, cuda, need, read, ref = (
    runner.work,
    runner.a,
    runner.h,
    runner.cuda,
    runner.need,
    runner.read,
    runner.ref,
)
NAME = "M5_FIRST_PASSAGE_DIAGNOSIS_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = runner.side(NAME, "PLAN")
RUNTIME = runner.side(NAME, "RUNTIME")
QUALIFICATION = runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(h.EVIDENCE / runner.ROLES["extension"] / "TERMINAL.json"),
    sha256="baab01edbaf22cf0fded92c779abe214f54a09baacf5a5e07a650bf7222e2d1f",
)
PROBES = 8
OFFSET = 16


def sources():
    policy = read(ref(h.POLICY))
    old = policy[runner.ROLES["extension"].lower()]
    previous = read(read(read(PARENT)["plan"])["qualification"])
    need(
        old["terminal"] == PARENT and len(previous["sources"]) == 85,
        "DIAGNOSTIC_SOURCE_ROOT",
    )
    paths = {h.typed(x) for x in previous["sources"]}
    paths.update(
        h.REPO / p
        for p in [
            "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/gx1_capped_run.sh",
            "scripts/gx1_guarded_trainer_exec.sh",
            "scripts/gx1_host_telemetry_bridge_query.sh",
            "scripts/gx1_passage_telemetry_ready.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_handover.sh",
            "tests/test_collect_gx1_handover_readonly.py",
            "tests/test_gx1_passage_handover_status.py",
        ]
    )
    for name in ("diagnosis", "donors", "scale_transfer", "side_metrics"):
        for prefix in ("gx1/audit/", "tests/test_"):
            paths.add(h.REPO / (prefix + "native_m5_passage_" + name + "_v1.py"))
    return [ref(path) for path in sorted(paths)]


def blocks(year, n):
    s = w.schedule([70855, 70881, 70684, 70943])
    seen = (list(range(32)) if year == 2021 else []) + s["extra_batches"][str(year)]
    rest = [i for i in range(OFFSET, n // a.B) if i not in seen]
    probes = [rest[(2 * j + 1) * len(rest) // (2 * PROBES)] for j in range(PROBES)]
    need(
        len(set(probes)) == PROBES and seen[-1] < n // a.B and min(probes) >= OFFSET,
        "DONOR_BUDGET",
    )
    return dict(visited=seen, probe=probes)


def plan():
    qref = ref(QUALIFICATION)
    q = read(qref)
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    runtime = ref(RUNTIME)
    live = read(runtime)
    cuda.core.future_cuda_require_runtime(live)
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS",
        "FROZEN_Q",
    )
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    prev = read(PARENT)
    lane = policy[runner.ROLES["extension"].lower()]
    old = read(prev["plan"])
    fit = read(prev["result"])
    need(
        prev["status"] == "COMPLETE"
        and prev["exit_code"] == 0
        and prev["source_unchanged"] is True
        and prev["test_data_used"] is prev["relaunch_allowed"] is False
        and lane == node[old["name"].lower()]
        and lane["result"] == prev["result"]
        and lane["plan"] == fit["plan"] == prev["plan"]
        and lane["remaining_invocations"] == 0
        and lane["execution_authorized"] is False
        and fit["cursor"] == 80
        and fit["rows"] == 20480
        and fit["final_sha256"] == fit["checkpoint_sha256"]
        and fit["trajectory"] == old["trajectory"]
        and fit["dev_fit"] is fit["test_data_used"] is False,
        "STEP80",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=old["name"]
    )
    full, origins, initial = runner.verify_base()
    basis = full["basis"]
    need(
        old["basis"] == basis
        and old["origins"] == origins
        and old["trajectory"]["parent"]["initial"] == initial
        and old["trajectory"]["continuation"] == w.schedule(basis["rows_per_partition"])
        and old["trajectory"]["parent"]["recipe"] == w.recipe()
        and all(
            live[x] == old["metadata"]["runtime"][x]
            for x in ("gpu", "library_versions")
        ),
        "FROZEN_BASIS",
    )
    ck = fit["outputs"][w.CHECKPOINT]["arrays"]
    h.typed(ck, h.EVIDENCE / old["name"] / w.CHECKPOINT)
    need(ck != old["inputs"][w.CHECKPOINT], "NO_STEP32")
    scale = policy[a.SCALE.lower()]
    measure = read(scale["plan"])
    raw = {k: measure["inputs"][k] for k in ("raw_tape", "raw_plan", "raw_result")}
    need(
        scale["result"] == old["scale_result"]
        and measure["years"] == list(a.TRAIN)
        and raw["raw_tape"] == old["inputs"]["raw_tape"],
        "TRAIN_SCALE",
    )
    files = {
        k: old["inputs"][k]
        for k in (
            *map(str, a.TRAIN),
            *a.TARGETS,
            a.SHARED_STATE,
            w.seq.STATE,
            "feature_archive",
        )
    }
    need(
        all(
            old[k] == full[k]
            for k in (
                "factory",
                "snapshot",
                "data_result",
                "sequence_result",
                "scale_result",
            )
        )
        and all(files[k] == v for k, v in full["inputs"].items()),
        "REUSE_BOUND_INPUTS",
    )
    files.update({w.CHECKPOINT: ck, "raw_tape": raw["raw_tape"]})
    visits = {
        str(y): blocks(y, n)
        for y, n in zip(a.TRAIN, basis["rows_per_partition"], strict=True)
    }
    need(
        [dict(year=s["year"], batch_index=s["batch_index"]) for s in fit["steps"]]
        == [
            dict(year=y, batch_index=i)
            for y in a.TRAIN
            for i in old["trajectory"]["continuation"]["extra_batches"][str(y)]
        ],
        "ORIGINAL_ORDER",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=prev["plan"],
        parent_result=prev["result"],
        parent_final=lane["final_archive"],
        scale_plan=scale["plan"],
        raw=raw,
        inputs=files,
        origins=origins,
        basis=basis,
        **{
            k: full[k]
            for k in (
                "factory",
                "snapshot",
                "data_result",
                "sequence_result",
                "scale_result",
            )
        },
        output_names=[],
        output_root=str(ROOT),
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        selection=False,
        years=list(a.TRAIN),
        blocks=visits,
        donor_lag_rows=a.B * OFFSET,
        maximum_native_forwards=1109 + 4 * PROBES * 14,
        interventions="Earlier raw histories per route on eight predetermined nonvisited full batches per TRAIN year. Positive delta = higher loss after substitution. No feature selection.",
        scales=["control", "M15", "H1"],
        minutes=list(side.MINUTES),
        question="Which part of the four-way loss improves, what drives UP and how do groups and larger barriers change ranks?",
        stop="No updates. Require step 80, chronological donor, exact FIT reconstruction, clocks, mask, risk mass, weights, RNG, source, runtime and log checks.",
        execution={
            "guard_limits": cuda.GUARD_LIMITS,
            "class": "trainer",
            "memory": "20G",
            "swap": "512M",
        },
    )


def cohort(visit, n):
    fit = np.zeros(n, bool)
    for i in visit["visited"]:
        fit[i * a.B : (i + 1) * a.B] = True
    need(fit.sum() == len(visit["visited"]) * a.B, "FULL_FIT_BATCHES")
    return dict(visited=np.flatnonzero(fit), unvisited=np.flatnonzero(~fit))


def compact_routes(profile, columns, specs):
    names = profile["physical_field_names"]
    positions = {}
    for j, name in enumerate(columns):
        _, lane, field = name.split(":", 2)
        group = lane if lane in ("signal", "ctx_cat") else "mtf"
        key = (
            "seq_x"
            if lane == "signal"
            else "ctx_cat"
            if lane == "ctx_cat"
            else "seq_" + lane.lower()
        )
        positions[j] = (key, names[group].index(field.split("=")[0]))
    groups = {
        k: [i for i, (lane, j) in positions.items() if j in r[lane]]
        for k, r in specs.items()
    }
    pairs = a.base.range_pairs(columns)
    need(
        all(
            len(cols) > 0 and all((i in cols) == (j in cols) for i, j in pairs)
            for cols in groups.values()
        ),
        "COMPACT_ROUTES",
    )
    for group in ("tf:", "family:"):
        need(
            set().union(*(set(v) for k, v in groups.items() if k.startswith(group)))
            == set(range(len(columns))),
            "ALL_COLUMNS",
        )
    return groups


def to_gpu(raw):
    return {k: torch.from_numpy(x).to("cuda:0") for k, x in raw.items()}


def summarize(model, scores, target, clock, last):
    return side.summary(
        scores,
        *target,
        clock,
        model.readout.base_logits.detach().cpu(),
        last,
        model.readout.bias.detach().cpu(),
    )


def loss_triplet(logits, target, clock):
    use, truth = a.risk._observed(*target, clock)
    sums = side._parts(logits, use, truth[use], *target, clock)
    return sums


def changes(models, base, raw, alternative, x, other, groups, routes, target, clock):
    result = {}
    for name, route in routes.items():
        changed = donor.replace(raw, alternative, route)
        compact = x.clone()
        idx = groups[name]
        compact[:, idx] = other[:, idx]
        values = w.forward(models, compact, to_gpu(changed))
        result[name] = {}
        for arm, z in values.items():
            c = z.cpu()
            result[name][arm] = dict(
                parts=loss_triplet(c, target, clock),
                mean_shift=float((c - base[arm]).abs().mean()),
                changed=int(((c - base[arm]).abs().amax((1, 2)) > 0).sum()),
            )
    return result


def interventions(records):
    keys = list(records[0]["changes"])
    out = {}
    for name in keys:
        out[name] = {}
        for arm in w.ARMS:
            vals = [row["changes"][name][arm] for row in records]
            delta = (
                np.stack(
                    [
                        v["parts"] - rec["reference"][arm]
                        for v, rec in zip(vals, records, strict=True)
                    ]
                )
                / a.B
            )
            out[name][arm] = dict(
                changed_rows=sum(x["changed"] for x in vals),
                mean_abs_logit_change=float(np.mean([x["mean_shift"] for x in vals])),
                delta_nll_per_issue=dict(
                    zip(
                        ["timing", "ambiguity", "side", "total"],
                        delta.mean(0).tolist(),
                        strict=True,
                    )
                ),
                positive_blocks=(delta > 0).sum(0).tolist(),
                batches=len(vals),
            )
    return out


def forecast_year(models, provider, pack, target, clock, visit, groups, routes):
    rows = pack["source_rows"]
    issue = pack["issue_ns"]
    need(np.array_equal(provider.issue_ns[rows], issue), "NATIVE_AXIS")
    vals = {k: [] for k in w.ARMS}
    records = []
    count = 0
    for i, sl in enumerate(a.batches(len(rows))):
        raw = provider.gather(rows[sl], max_rows=a.B)
        x = torch.from_numpy(pack["values"][sl]).to("cuda:0")
        raw_logits = w.forward(models, x, to_gpu(raw))
        count += 1
        actual = {k: v.cpu() for k, v in raw_logits.items()}
        for k, v in actual.items():
            vals[k].append(v)
        if i not in visit["probe"]:
            continue
        ds = slice(sl.start - a.B * OFFSET, sl.stop - a.B * OFFSET)
        need(
            ds.start >= 0
            and len(issue[sl]) == a.B
            and issue[ds][-1] < issue[sl][0]
            and i not in visit["visited"],
            "EARLIER_DONOR",
        )
        other = torch.from_numpy(pack["values"][ds]).to("cuda:0")
        previous = provider.gather(rows[ds], max_rows=a.B)
        y = tuple(t[sl] for t in target)
        ref_parts = {k: loss_triplet(z, y, clock[sl]) for k, z in actual.items()}
        change = changes(
            models, actual, raw, previous, x, other, groups, routes, y, clock[sl]
        )
        count += len(change)
        records.append(dict(changes=change, reference=ref_parts))
    need(len(records) == PROBES, "ALL_PROBES")
    return {k: torch.cat(v) for k, v in vals.items()}, records, count


def measure(p, guard):
    models, provider, first_pack, first_target, first_clock = w.build(p, guard)
    opts = {k: w.optimizer(v) for k, v in models.items()}
    old = read(p["parent_result"])
    ck = old["outputs"][w.CHECKPOINT]
    saved = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    w.restore(models, opts, saved, 80, old["trajectory"], old["final_sha256"])
    del saved
    for model in models.values():
        model.eval()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    expected = read(p["scale_result"])["years"]
    routes = donor.routes(provider.profile)
    groups = compact_routes(provider.profile, read(p["data_result"])["columns"], routes)
    output = {}
    records = []
    visits = []
    forward_count = 0
    all_fit = {k: [] for k in w.ARMS}
    axes = []
    with torch.no_grad():
        for y in a.TRAIN:
            if y == 2021:
                pack, clock, target = first_pack, first_clock, first_target
                del first_pack, first_clock, first_target
                z = a.load_named(
                    p["inputs"][a.TARGETS[0]],
                    guard,
                    (
                        "issue_ns",
                        "source_rows",
                        "outcome",
                        "event_lead",
                        "risk_end_lead",
                        "anchor_known",
                        "atr_asof",
                        "risk_mark_atr",
                    ),
                )
                need(
                    all(
                        torch.equal(i, j)
                        for i, j in zip(target, a.tensors(z), strict=True)
                    ),
                    "FIRST_LEDGER",
                )
            else:
                pack, z, clock = w.partition(p, guard, y)
                target = a.tensors(z)
            key = str(y)
            visit = p["blocks"][key]
            last = torch.tensor(pack["current_sign"], dtype=torch.int64) - 1
            index = cohort(visit, len(last))
            vals, changes_year, count = forecast_year(
                models, provider, pack, target, clock, visit, groups, routes
            )
            forward_count += count
            records.extend(changes_year)
            logits = {
                part: {k: v[ids] for k, v in vals.items()}
                for part, ids in index.items()
            }
            del vals
            score = {
                part: {
                    k: summarize(
                        models[k],
                        scores,
                        tuple(t[idx] for t in target),
                        clock[idx],
                        last[idx],
                    )
                    for k, scores in logits[part].items()
                }
                for part, idx in index.items()
            }
            fit = index["visited"]
            visits.append(pack["source_rows"][fit])
            for k in w.ARMS:
                all_fit[k].append(logits["visited"][k])
            axes.append([target[0][fit], target[1][fit], clock[fit], last[fit]])
            output[key] = dict(
                sides=score,
                scale=transfer.transfer(
                    tape, pack, clock, z, expected[key], index, logits
                ),
                routes=interventions(changes_year),
            )
            print("DIAGNOSED", y, len(last), len(fit), forward_count, flush=True)
            del pack, clock, last, target, z, logits
    joined = np.concatenate(visits)
    need(
        len(joined) == old["rows"] == 20480
        and hashlib.sha256(joined.tobytes()).hexdigest() == old["visited_rows_sha256"],
        "EXACT_VISITS",
    )
    end, outcome, clock, last = [
        torch.cat(column) for column in zip(*axes, strict=True)
    ]
    fit = {
        k: summarize(models[k], torch.cat(all_fit[k]), (end, outcome), clock, last)
        for k in w.ARMS
    }
    for k, v in fit.items():
        for field, source in (("model", k), ("prior", "prior")):
            need(
                abs(
                    v["nll"][field]["prefix_nll_per_issue"]
                    - old["train_prefix_nll"][source]
                )
                < 1e-10,
                "REPRODUCE_FIT",
            )
    need(
        forward_count == p["maximum_native_forwards"]
        and all(not m.training for model in models.values() for m in model.modules())
        and all(
            param.grad is None
            for model in models.values()
            for param in model.parameters()
        )
        and w.digest(w.snapshot(models, opts, 80, old["trajectory"]))
        == old["final_sha256"],
        "FROZEN_80",
    )
    return dict(
        years=output,
        fit=fit,
        interventions=interventions(records),
        columns={
            key: dict(
                compact=len(groups[key]),
                sequence={lane: len(v) for lane, v in route.items()},
            )
            for key, route in routes.items()
        },
        checkpoint_sha256=old["final_sha256"],
        native_forwards=forward_count,
        full_train_diagnosis=True,
        model_weights_unchanged=True,
        training_authorized=False,
        optimizer_updates=0,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
