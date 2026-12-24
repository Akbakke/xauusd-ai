"""Independent CPU restore and source-to-hidden sensitivity of all eight starts."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_starts_v1 as warm

decade, task, a, base, seq = warm.decade, warm.task, warm.a, warm.base, warm.seq
h, diag, boot, need, ref, read = (
    warm.h,
    warm.diag,
    warm.boot,
    warm.need,
    warm.ref,
    warm.read,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_RESTORE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT_NAME = warm.NAME
PARENT = dict(
    path=str(warm.ROOT / "TERMINAL.json"),
    sha256="da56685d4672ebb0e1b6758784c1684c659b57ab6fdb83b43a3f056afe4a1c30",
)
COUNTS = ("first_risk", "counts", "exposures", "events")


def protocol():
    return dict(
        function=task.path.FUNCTION,
        starts=list(warm.NAMES),
        seed=base.SEED,
        scope="Independent zero-update CPU process. Restore each TRAIN-only state, normalization, generator and priors. No refit. Preserve the sequence-only forecast function and all clocks. Never condition the issued features on outcomes.",
        checks="One replay of the original three TRAIN positions per start. Hidden, first, three losses and gradient support must reproduce exactly. Identify missing continuous paths by name. Test each category via the gradient of the M5 representation to the actual embedding table and touched codes.",
        schedule="Exactly one chronological pass for the ten-year candidate. 256 nominal rows per update with the actual year tails. Full 2021-24 control must reproduce 1109 steps. Separate fit admission mandatory.",
        limitation="No optimization or full INITIAL. Input contact is not learned utility, future performance or authority for 30 epochs.",
    )


def batches(axes, axis):
    """Preserve historical year tails and exclusive index bounds."""
    first = cursor = axis["first_source_row"]
    stop = axis["last_source_row"] + 1
    records = []
    for year, z in sorted(axes.items()):
        lo = max(first, z["first_source_row"])
        hi = min(stop, z["last_source_row"] + 1)
        if hi <= lo:
            continue
        need(
            lo == cursor
            and hi - lo <= z["rows"]
            and z["rows"] == z["last_source_row"] - z["first_source_row"] + 1,
            "RESTORE_CONTIGUOUS",
        )
        whole, tail = divmod(hi - lo, a.B)
        records.append(
            dict(
                year=int(year),
                first=lo,
                stop=hi,
                rows=hi - lo,
                batches=whole + int(tail > 0),
                tail=tail,
            )
        )
        cursor = hi
    need(
        cursor == stop
        and sum(r["rows"] for r in records) == axis["rows"] == stop - first
        and records,
        "RESTORE_COVERAGE",
    )
    return records


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]
    done = ev["post_hit_starts"]
    t = read(PARENT)
    prev = read(t["plan"])
    prior = read(t["result"])
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"]
        == prev["first_comparison"]
        == goal["direction_program"]["first_comparison"]
        and goal["direction_program"]["decade"]["starts_evidence"] == t["result"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"],
        "RESTORE_QUALIFICATION",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == done["terminal"] == PARENT
        and t["plan"] == done["plan"] == lane["plan"]
        and t["result"] == lane["result"] == done["result"]
        and t["result"]["sha256"]
        == "a29b28dcc57b38db23d07c59ddba34491097883f5479112d3b9acabd6d805eee"
        and lane["final_archive"] == done["final_archive"]
        and lane["final_archive"]["sha256"]
        == "033c8dfaede14d5f3b2c3a87b3d91512d2dd739fbce1a33f8e8b15819216efe8"
        and t["status"] == "COMPLETE"
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["remaining_invocations"]
        == t["exit_code"]
        == lane["remaining_invocations"]
        == 0
        and t["source_unchanged"]
        and not any(
            (
                t["relaunch_allowed"],
                t["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
            )
        ),
        "RESTORE_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )

    warm.check_result(prior, prev)
    inputs = {k: v for k, v in prev["inputs"].items() if k != "witness"}
    inputs.update({k: v["output"]["arrays"] for k, v in prior["starts"].items()})
    need(
        len(inputs) == 19 and all(h.typed(x).suffix == ".npz" for x in inputs.values()),
        "RESTORE_INPUTS",
    )
    schedule = {}
    for key in warm.NAMES:
        year, scope = key.split("_")
        schedule[key] = batches(prev["axes"], prev["chronology"][year][scope])
    need(
        [sum(x["batches"] for x in schedule["2025_" + k]) for k in warm.SCOPES]
        == [1109, 2772],
        "RESTORE_UPDATES",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        first_comparison=q["first_comparison"],
        parent_plan=t["plan"],
        parent_terminal=PARENT,
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        evidence=[
            prev["parent_plan"],
            prev["parent_result"],
            prev["snapshot"],
            prev["original"],
            prev["sequence"],
        ],
        expected_boot=read(q["host_observation"])["boot"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        snapshot=prev["snapshot"],
        chronology=prev["chronology"],
        axes=prev["axes"],
        years=list(decade.YEARS),
        schedule=schedule,
        factory=prev["factory"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        model_forwards=8,
        selection=False,
    )


def restore(p, key, record, guard, provider):
    """Use the exact model factory and recheck every stored tensor before loading."""
    arrays = a.load_named(
        p["inputs"][key], guard, tuple(record["output"]["array_headers"])
    )
    norm = json.loads(arrays.pop("normalization").tobytes())
    rng = arrays.pop("rng")
    counts = {k: torch.from_numpy(arrays.pop(k)) for k in COUNTS}
    year, scope = key.split("_")
    axis = p["chronology"][year][scope]
    warm.fit_axis(axis, int(year), scope, provider.issue_ns)
    binding = provider.input_binding(norm)
    need(
        norm["fit_population"] == record["population"]
        and binding == record["input_binding"]
        and task.train.digest(arrays) == record["initial_sha256"]
        and decade.digest(rng) == record["rng_sha256"],
        "RESTORE_ARTIFACTS",
    )
    reference, _, _ = task.references(
        counts["counts"],
        counts["exposures"],
        counts["events"],
        last_maturity_ns=axis["last_target_maturity_ns"],
        first_issue_ns=warm.cut_ns(int(year)),
    )
    need(
        task.train.digest({k: v.numpy() for k, v in reference.items()})
        == record["reference_sha256"],
        "RESTORE_RATES",
    )
    model = seq.factory(p["factory"], norm, binding, counts["first_risk"])
    task.attach(model, reference)
    need(np.array_equal(rng, torch.get_rng_state().numpy()), "RESTORE_RNG")
    a.restore_exact(model, arrays)
    need(
        task.train.digest(
            {
                k: v.detach().numpy()
                for k, v in model.named_parameters()
                if v.requires_grad
            }
        )
        == record["parameters_sha256"],
        "RESTORE_PARAMETERS",
    )
    return model, arrays


def touched(gradient, codes):
    need(
        gradient is not None and gradient.ndim == 2 and torch.isfinite(gradient).all(),
        "RESTORE_EMBEDDING",
    )
    observed = torch.unique(codes).cpu()
    active = torch.nonzero(gradient.abs().sum(1)).flatten().cpu()
    need(
        len(active) > 0 and torch.equal(active.to(observed.dtype), observed),
        "RESTORE_CODE_ROWS",
    )
    return active.tolist()


def exact_columns(gradient, expected):
    need(
        gradient is not None and torch.isfinite(gradient).all(),
        "RESTORE_INPUT_GRADIENT",
    )
    found = torch.nonzero(gradient.flatten(0, -2).abs().sum(0)).flatten().tolist()
    need(found == sorted(expected), "RESTORE_FIELDS")
    return len(found)


def _contact_inputs(model, provider, features):
    profile = provider.profile
    f = profile["physical_field_names"]
    local = f["signal"].index("smc_swing_state")
    higher = f["mtf"].index("mtf_smc_swing_state")
    need(
        tuple(f["ctx_cat"]) == ("session_id",) and (local, higher) == (13, 86),
        "RESTORE_DOMAINS",
    )
    net = model.backbone
    active = {
        "seq_x": set(range(len(f["signal"]))) - {local},
        "snap_x": set(profile["generic_snap_signal_indices"]) - {local},
        "ctx_cont": set(range(len(f["ctx_cont"]))),
    }
    tables = {
        "signal": (
            net.signal_nominal_embeddings[str(local)],
            features["seq_x"][..., local],
        ),
        "session": (net.ctx_cat_embeddings[0], features["ctx_cat"][:, 0]),
    }
    for tf in base.TIMEFRAMES:
        lane = "seq_" + tf.lower()
        active[lane] = set(range(len(f["mtf"]))) - {higher}
        tables[tf] = (
            net.mtf_nominal_embeddings[f"{tf.lower()}_{higher}"],
            features[lane][..., higher],
        )
    variables = [features[k] for k in active] + [m.weight for m, _ in tables.values()]
    return active, tables, variables


def contact(model, provider, features, hidden):
    active, tables, variables = _contact_inputs(model, provider, features)
    gradients = torch.autograd.grad(
        hidden[:, 0].square().sum(), variables, allow_unused=True
    )
    numeric = {
        k: exact_columns(g, ids)
        for (k, ids), g in zip(active.items(), gradients[: len(active)], strict=True)
    }
    embedded = {
        k: touched(g, values)
        for (k, (_, values)), g in zip(
            tables.items(), gradients[len(active) :], strict=True
        )
    }
    return numeric, embedded


def logit_contact(model, provider, features, logit, *, retain_graph=False, encoders=None):
    """Raw-window variation and logit sensitivity. Shared codes have net gradients."""
    need(
        not model.training
        and logit.shape == (3,)
        and logit.dtype == torch.float32
        and logit.requires_grad
        and torch.isfinite(logit).all(),
        "RESTORE_LOGIT",
    )
    f = provider.profile["physical_field_names"]
    fields = dict(
        seq_x=f["signal"],
        snap_x=f["signal"],
        ctx_cont=f["ctx_cont"],
        ctx_cat=f["ctx_cat"],
    )
    fields.update({"seq_" + tf.lower(): f["mtf"] for tf in base.TIMEFRAMES})
    need(features.keys() == fields.keys(), "RESTORE_FIELDS")
    for key, x in features.items():
        names = fields[key]
        need(
            x.ndim == (3 if key.startswith("seq_") else 2)
            and x.shape[0] == 3
            and x.numel() > 0
            and x.shape[-1] == len(names) == len(set(names))
            and x.dtype == (torch.long if key == "ctx_cat" else torch.float32)
            and torch.isfinite(x).all(),
            "RESTORE_FIELDS",
        )
    active, tables, variables = _contact_inputs(model, provider, features)
    snap = provider.profile["generic_snap_signal_indices"]
    need(
        torch.equal(features["seq_x"][:, -1], features["snap_x"])
        and len(snap) == len(set(snap))
        and set(snap) <= set(range(len(f["signal"])))
        and all(v.requires_grad and v.device == logit.device for v in variables),
        "RESTORE_FIELDS",
    )
    outputs = list(encoders.values()) if encoders else []
    grads = torch.autograd.grad(
        logit.sum(), variables + outputs, allow_unused=True, retain_graph=retain_graph
    )
    need(
        all(g is None or torch.isfinite(g).all() for g in grads),
        "RESTORE_INPUT_GRADIENT",
    )

    def indices(mask):
        return set(mask.nonzero().flatten().tolist())

    grads, extra = grads[:len(variables)], grads[len(variables):]
    numeric, embedded = {}, {}
    for (key, ids), g in zip(active.items(), grads[: len(active)], strict=True):
        names = fields[key]
        x = features[key].detach().flatten(0, -2)
        varying = indices((x != x[:1]).any(0)) & ids
        found = set() if g is None else indices(g.flatten(0, -2).any(0))
        need(found <= ids, "RESTORE_FIELDS")
        numeric[key] = dict(
            expected=len(ids),
            contact=len(found),
            missing=[names[i] for i in sorted(ids - found)],
            varying=len(varying),
            constant=[names[i] for i in sorted(ids - varying)],
        )
    for (key, (table, codes)), g in zip(
        tables.items(), grads[len(active) :], strict=True
    ):
        need(
            torch.equal(codes, codes.long())
            and (codes >= 0).all()
            and (codes < table.num_embeddings).all(),
            "RESTORE_CODE_ROWS",
        )
        observed = set(codes.long().unique().tolist())
        found = set() if g is None else indices(g.any(1))
        need(found <= observed, "RESTORE_CODE_ROWS")
        embedded[key] = dict(
            expected=len(observed),
            contact=len(found),
            missing=sorted(observed - found),
            varying=len(observed) > 1,
        )
    report = dict(numeric=numeric, embedded=embedded)
    if encoders:
        # Only the three actual issues can affect the probe. The rest are padding.
        need(all(g is None or not g[3:].any() for g in extra), "RESTORE_PADDING")
        report["families"] = {
            name: 0.0 if g is None else float(g[:3].double().norm())
            for name, g in zip(encoders, extra, strict=True)
        }
    return report


def replay(p, key, record, provider, probes, guard):
    model, before = restore(p, key, record, guard, provider)
    previous = record["probe"]
    rows = np.array(previous["rows"], dtype=np.int64)
    data = {k: np.stack([probes[int(i)][k] for i in rows]) for k in warm.KEYS}
    need(
        np.array_equal(rows, data["source_rows"])
        and np.array_equal(data["issue_ns"], provider.issue_ns[rows]),
        "RESTORE_PROBE_AXIS",
    )
    features = {
        k: torch.from_numpy(v).requires_grad_(v.dtype == np.float32)
        for k, v in provider.gather(rows, max_rows=a.B).items()
    }
    out, hidden = model(**features)
    targets = [
        torch.from_numpy(data[k]).to(
            dtype=torch.bool if k == "present" else torch.int64
        )
        for k in warm.labels.FIELDS
    ]
    losses = task.path.terms(
        out, *targets, torch.from_numpy(data["clock"]), nominal_batch_rows=a.B
    )
    gradients = torch.autograd.grad(sum(losses), tuple(out), retain_graph=True)
    need(
        decade.digest(hidden.detach().numpy()) == previous["hidden_sha256"]
        and decade.digest(out.first.detach().numpy()) == previous["logits_sha256"]
        and [float(v.detach()) for v in losses] == previous["losses"]
        and [int(g.count_nonzero()) for g in gradients] == previous["gradient_entries"]
        and all(torch.isfinite(g).all() for g in gradients),
        "RESTORE_PROBE",
    )
    numeric, embedded = contact(model, provider, features, hidden)
    need(
        numeric == previous["sensitivity_fields"]
        and decade.digest(torch.get_rng_state().numpy()) == record["rng_sha256"],
        "RESTORE_CONTACT",
    )
    a.bookend(model, before)
    return dict(
        rows=rows.tolist(),
        numeric=numeric,
        embedded=embedded,
        initial_sha256=record["initial_sha256"],
        matched=True,
    )


def measure(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    prev = read(p["parent_plan"])
    _, probes = warm.load_support(prev, guard, provider)
    records = read(p["parent_result"])["starts"]
    results = {}
    for key in warm.NAMES:
        results[key] = replay(p, key, records[key], provider, probes, guard)
        print("RESTORED", key, results[key]["numeric"], flush=True)
    need(
        set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "RESTORE_BOOKEND",
    )
    return dict(
        starts=results,
        model_forwards=8,
        model_weights_unchanged=True,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        scaling_authorized=False,
    )


def main():
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "RESTORE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "RESTORE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)


if __name__ == "__main__":
    main()
