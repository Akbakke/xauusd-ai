"""One frozen, matched check of the stratified TRAIN order before each cutoff."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_interleave_v1 as spread
from gx1.audit import native_m5_post_hit_prefix_initial_v1 as first
from gx1.audit import native_m5_post_hit_fold_initial_v1 as second
from gx1.audit import native_m5_post_hit_f24_initial_v1 as third

init, prefix, ten, cuda = first.init, first.prefix, first.ten, first.cuda
h, need, read, ref, diag = first.h, first.need, first.read, first.ref, first.diag
a, w, digest = init.a, init.w, init.decade.digest
NAME = "M5_FIRST_PASSAGE_POST_HIT_SPREAD_INITIAL_20261222_001"
PARENT = dict(
    path=str(spread.ROOT / "TERMINAL.json"),
    sha256="d3d1bc1e7fefbb4d01fd430ebf7beb777df33fed485720a2d87ef3d0de889c62",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
CONTROLS = {
    "2022_recent": (first, "prefix_initial"),
    "2023_recent": (second, "f23_initial"),
    "2024_recent": (third, "f24_initial"),
}
TF = tuple(init.cold.base.TIMEFRAMES)


def protocol():
    return dict(
        order=spread.protocol()["schedule"],
        seed=spread.SEED,
        starts=list(CONTROLS),
        scope="Only mature earlier TRAIN issues. One pass per recent INITIAL, no updates, DEV, TEST or selection.",
        checks="Invert every ordered row, label, mask and clock. Restore all five hidden states to chronological order and match each frozen annual digest. Same three support totals and INITIAL loss checks. Verify all family contacts, normalization, priors, weights and RNG.",
        tails="Only on a digest mismatch, re-evaluate the old tail and the rows moved into the new tail at their original batch widths. Require float32 torch.testing.assert_close and exact original hash after replacing only changed-width rows. All other differences stop.",
        estimate="1661 batches at the F24 INITIAL rate (1725 s for 3325), about 862 s plus setup. At most 12 width checks and 3 CPU contact probes.",
        limit="No inference on bias, forecast quality, optimizer trajectory or net. WARM and independent COLD require separate admission.",
    )


def control_rows(result, key):
    return result["years"] if key == first.KEY else result["arms"][key]["years"]


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, live, policy = read(ref(QUALIFICATION)), read(ref(RUNTIME)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program, ev = goal["direction_program"], goal["evidence"]
    closed = prefix.s.check.closed
    parent = closed(policy, spread.NAME, PARENT)
    cuda.core.future_cuda_require_runtime(live)
    host = read(q["host_observation"])
    spread.boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    need(
        q["name"] == NAME
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == protocol()
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and host["blocker_count"] == 0
        and not host["training_authority"]
        and all(
            host["boot"][k] == live[k]
            for k in ("physical_windows_boot_id", "wsl_boot_id")
        )
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"]
        and ev["post_hit_interleave"]["result"] == parent["result"]
        and read(parent["result"])["decision"]
        == dict(status="MECHANICS_ONLY", stops=[])
        and read(parent["plan"])["protocol"] == spread.protocol(),
        "SPREAD_INITIAL_SCOPE",
    )
    diag.context.archive_verified(
        parent["final_archive"], parent["plan"], "FINAL", name=spread.NAME
    )
    source = ev["post_hit_restore"]
    need(
        closed(policy, init.cold.NAME, source["terminal"])["result"]
        == source["result"],
        "SPREAD_RESTORE",
    )
    origin = read(source["plan"], init.cold.PLAN)
    base = read(ev["post_hit_prefix"]["plan"], prefix.PLAN)
    need(
        base["restore_plan"] == source["plan"]
        and base["starts"] == origin["parent_result"] == ev["post_hit_starts"]["result"]
        and base["label_result"] == ev["post_hit_labels"]["result"],
        "SPREAD_BASIS",
    )
    starts = read(base["starts"])["starts"]
    schedules = prefix.schedules(
        origin,
        starts,
        program["regime_robustness"]["train_prefix_reconciliation"]["folds"],
    )
    years = list(range(2021, third.CUT))
    inputs = {k: origin["inputs"][k] for k in ("archive", *map(str, years), *CONTROLS)}
    evidence = [
        ref(RUNTIME),
        q["host_observation"],
        source["plan"],
        source["result"],
        ev["post_hit_prefix"]["plan"],
        base["starts"],
        origin["snapshot"],
        base["label_result"],
    ]
    controls = {}
    for key, (job, tag) in CONTROLS.items():
        record = ev["post_hit_" + tag]
        layer = closed(policy, job.NAME, record["terminal"])
        old = read(layer["plan"], job.PLAN)
        result = read(layer["result"])
        used = ["archive", key, *map(str, range(2021, job.CUT))]
        need(
            layer["result"] == record["result"]
            and layer["plan"] == result["plan"] == record["plan"]
            and result["source_unchanged"]
            and job.check_result(result, old)
            and old["protocol"] == job.protocol()
            and (old["schedule"] if job is first else old["schedules"][key])
            == schedules[key]
            and (old["initial_sha256"] if job is first else old["initial_sha256"][key])
            == starts[key]["initial_sha256"]
            and old["chronology"][str(job.CUT)]["recent"]
            == origin["chronology"][str(job.CUT)]["recent"]
            and all(old[k] == origin[k] for k in ("snapshot", "factory"))
            and all(old[k] == base[k] for k in ("label_result", "starts"))
            and all(old["inputs"][k] == inputs[k] for k in used)
            and all(
                old["metadata"]["runtime"][k] == live[k]
                for k in ("gpu", "library_versions")
            )
            and old["execution"]["guard_limits"] == cuda.GUARD_LIMITS
            and old["cublas_workspace_config"] == ":4096:8",
            "SPREAD_BASELINE:" + key,
        )
        controls[key] = layer["result"]
        evidence.extend([layer["terminal"], layer["plan"], layer["result"]])
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        controls=controls,
        restore=source["result"],
        metadata=dict(runtime=live),
        runtime=ref(RUNTIME),
        execution=old["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        years=years,
        schedules={k: schedules[k] for k in CONTROLS},
        snapshot=origin["snapshot"],
        factory=origin["factory"],
        starts=base["starts"],
        label_result=base["label_result"],
        initial_sha256={k: starts[k]["initial_sha256"] for k in CONTROLS},
        axes={str(y): origin["axes"][str(y)] for y in years},
        chronology={str(c): origin["chronology"][str(c)] for c in prefix.CUTS},
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=1661 + 12 + 3,
        selection=False,
    )


def reorder(rows, targets, clock, year):
    order = spread.allocation(len(rows), year)
    back = np.argsort(order)
    ids = rows[order]
    y = tuple(v.index_select(0, torch.from_numpy(order)) for v in targets)
    t = clock.index_select(0, torch.from_numpy(order))
    need(
        np.array_equal(ids[back], rows)
        and torch.equal(t[back], clock)
        and all(torch.equal(v[back], u) for v, u in zip(y, targets, strict=True)),
        "SPREAD_INVERSE",
    )
    return order, (ids, y, t)


def reconcile(hidden, order, expected, replay):
    """Compare every row. Batch shape can change only for the symmetric difference of the tails."""
    canonical = hidden[np.argsort(order)]
    actual = digest(canonical)
    probes, changed, delta = 0, 0, 0.0
    if actual != expected:
        r = len(order) % a.B
        need(r > 0, "SPREAD_FULL_WIDTH")
        tail = np.arange(len(order) - r, len(order))
        old = np.setdiff1d(tail, order[-r:])
        new = np.setdiff1d(order[-r:], tail)
        need(0 < len(old) == len(new), "SPREAD_TAIL_SWAP")
        full = np.sort(np.r_[new, np.setdiff1d(np.arange(a.B), new)[: a.B - len(new)]])
        for batch, affected in ((tail, old), (full, new)):
            original = replay(batch)[np.searchsorted(batch, affected)]
            observed = canonical[affected]
            torch.testing.assert_close(
                torch.from_numpy(observed), torch.from_numpy(original)
            )
            changed += int(np.any(observed != original, axis=(1, 2)).sum())
            delta = max(delta, float(np.max(np.abs(observed - original))))
            canonical[affected] = original
            probes += 1
        need(digest(canonical) == expected, "SPREAD_HIDDEN_DRIFT")
    return dict(
        restored_sha256=actual,
        verified_sha256=expected,
        width_probes=probes,
        changed_width_rows=changed,
        max_abs=delta,
    )


def contact(model, provider, record, prior):
    rows = np.asarray(record["probe"]["rows"], np.int64)
    features = {
        k: torch.from_numpy(v).requires_grad_(v.dtype == np.float32)
        for k, v in provider.gather(rows, max_rows=a.B).items()
    }
    _, hidden = model(**features)
    numeric, embedded = init.cold.contact(model, provider, features, hidden)
    nominal = provider.profile["physical_field_names"]["mtf"].index(
        "mtf_smc_swing_state"
    )
    paths = {
        tf: {
            name: len(set(ids) - {nominal})
            for name, ids in provider.profile["mtf_indices_by_specialist"].items()
        }
        for tf in TF
    }
    need(paths == record["probe"]["family_contact"], "SPREAD_FAMILY_PATHS")
    need(
        prior["matched"]
        and prior["initial_sha256"] == record["initial_sha256"]
        and digest(hidden.detach().numpy()) == record["probe"]["hidden_sha256"]
        and numeric == prior["numeric"] == record["probe"]["sensitivity_fields"]
        and embedded == prior["embedded"]
        and set(paths) == set(TF)
        and len(TF) == 5
        and all(
            set(v) == set(provider.profile["mtf_indices_by_specialist"])
            and len(v) == 8
            and min(v.values()) > 0
            for v in paths.values()
        ),
        "SPREAD_CONTACT",
    )
    return dict(numeric=numeric, embedded=embedded, family_contact=paths)


def evaluate(model, provider, data, item, control):
    rows, y, clock = data
    issue = provider.issue_ns[rows]
    tails = prefix.s.check.check_tails(provider, rows, issue)
    order, moved = reorder(rows, y, clock, item["year"])
    need(
        np.array_equal(provider.issue_ns[moved[0]], issue[order])
        and torch.equal(clock[order], moved[2]),
        "SPREAD_CLOCK",
    )
    hidden = np.empty((len(rows), len(TF), model.width), np.float32)
    cursor = 0

    def capture(module, args, output):
        nonlocal cursor
        z = output[1].detach().cpu().numpy()
        hidden[cursor : cursor + len(z)] = z
        cursor += len(z)

    with model.register_forward_hook(capture):
        measured = init.evaluate(model, provider, *moved)
    need(
        cursor == len(rows) and measured["hidden_sha256"] == digest(hidden),
        "SPREAD_CAPTURE",
    )

    @torch.inference_mode()
    def replay(batch):
        raw = provider.gather(rows[batch], max_rows=a.B)
        return (
            model(
                **{
                    k: torch.from_numpy(v).to(model.readout.weight.device)
                    for k, v in raw.items()
                }
            )[1]
            .cpu()
            .numpy()
        )

    return dict(
        measured,
        **reconcile(hidden, order, control["hidden_sha256"], replay),
        tails=tails,
        order_sha256=digest(order),
        rows_sha256=digest(moved[0]),
        issue_sha256=digest(issue[order]),
    )


def check_year(row, item, control):
    init.check_year(row, item, control["loss_sums"])
    order = spread.allocation(item["rows"], item["year"])
    need(
        row["order_sha256"] == digest(order)
        and row["rows_sha256"] == digest(order + item["first"])
        and len(row["issue_sha256"]) == 64
        and set(row["tails"]) == set(TF)
        and np.array_equal(np.sum(row["support"], 0), np.sum(control["support"], 0))
        and row["verified_sha256"] == control["hidden_sha256"]
        and row["width_probes"] in (0, 2)
        and (row["restored_sha256"] == row["verified_sha256"])
        == (row["width_probes"] == 0)
        and 0 <= row["changed_width_rows"] <= item["tail"] * row["width_probes"]
        and np.isfinite(row["max_abs"])
        and row["max_abs"] >= 0,
        "SPREAD_CONTROL",
    )


def check_result(out, p):
    starts, restored = read(p["starts"])["starts"], read(p["restore"])["starts"]
    calls = len(CONTROLS)
    need(
        set(out["arms"]) == set(CONTROLS)
        and out["model_weights_unchanged"]
        and out["initial_sha256"] == p["initial_sha256"]
        and out["full_train_forward"]
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "test_data_used",
                "dev_scored",
                "selection",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
            )
        ),
        "SPREAD_STATE",
    )
    for key, arm in out["arms"].items():
        control = control_rows(read(p["controls"][key]), key)
        need(
            set(arm["years"]) == set(control)
            and arm["contact"]["family_contact"]
            == starts[key]["probe"]["family_contact"]
            and all(
                arm["contact"][k] == restored[key][k] for k in ("numeric", "embedded")
            ),
            "SPREAD_ARM",
        )
        for item in p["schedules"][key]:
            y = str(item["year"])
            row = arm["years"][y]
            check_year(row, item, control[y])
            calls += row["batches"] + row["width_probes"]
    need(
        calls == out["native_forwards"] <= p["maximum_native_forwards"], "SPREAD_CALLS"
    )
    return True


def measure(p, guard):
    provider = prefix.s.check.load_provider(p, "archive", guard)
    starts, restored = read(p["starts"])["starts"], read(p["restore"])["starts"]
    models, arms, controls = {}, {}, {}
    for key in CONTROLS:
        a.reset()
        model, before = init.cold.restore(p, key, starts[key], guard, provider)
        need(
            w.digest(before) == p["initial_sha256"][key]
            and not torch.cuda.is_initialized()
            and not model.training,
            "SPREAD_CPU_START",
        )
        models[key] = model
        arms[key] = dict(
            years={}, contact=contact(model, provider, starts[key], restored[key])
        )
        controls[key] = control_rows(read(p["controls"][key]), key)
        del before
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for key, model in models.items():
        model.to(device)
        need(
            w.digest(a.state_arrays(model)) == p["initial_sha256"][key],
            "SPREAD_GPU_START",
        )
    records = read(p["label_result"])["years"]
    calls = len(models)
    for year in p["years"]:
        y = str(year)
        annual = init.partition(p, guard, year, records[y], provider)
        for key, (job, _) in CONTROLS.items():
            if year >= job.CUT:
                continue
            item = p["schedules"][key][year - 2021]
            data = prefix.partition(annual, item, provider, job.CUT)
            row = evaluate(models[key], provider, data, item, controls[key][y])
            check_year(row, item, controls[key][y])
            arms[key]["years"][y] = row
            calls += row["batches"] + row["width_probes"]
            print(
                "SPREAD_INITIAL",
                key,
                y,
                row["rows"],
                row["batches"],
                row["width_probes"],
                row["max_abs"],
                flush=True,
            )
            del data
        del annual
    need(
        all(
            w.digest(a.state_arrays(m)) == p["initial_sha256"][k]
            and all(v.grad is None for v in m.parameters())
            for k, m in models.items()
        )
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "SPREAD_FROZEN",
    )
    out = dict(
        arms=arms,
        initial_sha256=p["initial_sha256"],
        native_forwards=calls,
        full_train_forward=True,
        model_weights_unchanged=True,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
