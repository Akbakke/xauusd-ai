"""Fit chronology-specific TRAIN input statistics and freeze matched sequence starts."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_labels_v1 as labels
from gx1.audit import native_m5_first_passage_sequence_v1 as seq

decade, task, a, base, source = (
    labels.decade,
    labels.task,
    labels.a,
    labels.base,
    labels.source,
)
h, diag, boot, need, ref, read = (
    labels.h,
    labels.diag,
    labels.boot,
    labels.need,
    labels.ref,
    labels.read,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_STARTS_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT_NAME = labels.NAME
PARENT = dict(
    path=str(labels.ROOT / "TERMINAL.json"),
    sha256="539bf24c7e34020c991230cd6b9095bfda8502d9f5c98e24ccd1b65bf3d92742",
)
SCOPES = ("recent", "history")
CUTS = labels.CUTS
NAMES = tuple(f"{cut}_{name}" for cut in CUTS for name in SCOPES)
KEYS = ("issue_ns", "source_rows", "clock", *labels.FIELDS)


def filename(key):
    return f"START_{key}.npz"


def protocol():
    return dict(
        function=task.path.FUNCTION,
        starts=list(NAMES),
        seed=base.SEED,
        scope="Fit native normalization once on the full earlier mature TRAIN window union of each arm and cutoff. Recompute risk counts on the identical issues. No fitting on validation, no outcome selection.",
        design="Identical trainable parameter initialization and fixed objective. Only 2015 vs 2021 start differs, with the corresponding population statistics and empirical priors. Cut strictly before 2022, 2023, 2024 and 2025 respectively. Final cut supplies full TRAIN.",
        checks="Reconcile every frozen label archive and first, second and close counts, verify exact axes and held-year exclusion, reproduce recent full TRAIN normalization values and prior. Freeze eight CPU starts. Probe first, middle and final earlier TRAIN rows before and after attaching the post-hit outputs.",
        limitation="Probes at initialization do not replace the independent restore, full INITIAL, training qualification, or evaluation. No optimizer, DEV scoring, TEST or scale.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]
    done = ev["post_hit_labels"]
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
        and goal["direction_program"]["decade"]["label_evidence"] == t["result"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"],
        "START_QUALIFICATION",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == done["terminal"] == PARENT
        and t["plan"] == done["plan"] == lane["plan"]
        and t["result"] == lane["result"] == done["result"]
        and t["result"]["sha256"]
        == "ee7c5c025e590f411078618c468af8b9fe7d8b68326b5412fb859d140163fef7"
        and lane["final_archive"] == done["final_archive"]
        and lane["final_archive"]["sha256"]
        == "633f77cec7b7b9f53b1620cadc6d47789b450b60600f2be5c52dba9a4890f41b"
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
        "START_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )

    labels.check_result(prior, prev)
    saved = ev["post_hit_decade"]
    dr = read(prev["parent_result"])
    decade.check_result(dr, read(prev["parent_plan"]))
    original = ev["post_hit_initial"]
    spec = read(original["plan"])
    proof = read(original["result"])
    cold = read(spec["sequence_result"])
    need(
        saved["result"] == prev["parent_result"]
        and saved["snapshot"] == dr["snapshot"]
        and saved["archive"] == dr["archive"] == read(dr["snapshot"])["archive"]
        and prev["axes"] == dr["axes"]
        and spec["function"] == task.path.FUNCTION
        and spec["factory"] == cold["specification"]
        and cold["independent_restore_exact"]
        and cold["train_counts"] == prior["original_first"]
        and spec["factory"]["prior"]["seed"] == base.SEED == 20260911
        and prev["original"] == original["result"]
        and proof["plan"] == original["plan"]
        and spec["sequence_result"]["sha256"]
        == "c690c86335fc3aed84cbfc9e897017050f7d8c736cb38262eab3ca9aeb52138f"
        and spec["inputs"][seq.STATE]["sha256"]
        == "435bace27d1d6fbb0bf64f99a1eb2173fe04c87e31326153f0cd0eee50993716",
        "START_WITNESSES",
    )
    inputs = {y: r["output"]["arrays"] for y, r in prior["years"].items()}
    inputs.update(archive=dr["archive"], witness=spec["inputs"][seq.STATE])
    need(
        len(inputs) == 12 and all(h.typed(x).suffix == ".npz" for x in inputs.values()),
        "START_PAYLOADS",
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
            original["result"],
            original["plan"],
            spec["sequence_result"],
            dr["snapshot"],
        ],
        expected_boot=read(q["host_observation"])["boot"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[filename(k) for k in NAMES],
        snapshot=dr["snapshot"],
        chronology=prior["chronology"],
        axes=dr["axes"],
        years=list(decade.YEARS),
        factory=spec["factory"],
        sequence=spec["sequence_result"],
        original=original["result"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        model_forwards=16,
        selection=False,
    )


def cut_ns(cut):
    need(cut in CUTS, "START_CUTOFF")
    return source.ns(f"{cut}-01-01T00:00:00+00:00")


def fit_axis(axis, cut, scope, clock):
    lo, hi = axis["first_source_row"], axis["last_source_row"] + 1
    need(
        scope in SCOPES
        and lo == (decade.FIRST if scope == "history" else decade.PRIOR)
        and lo < hi <= len(clock),
        "START_BOUNDS",
    )
    rows = np.arange(lo, hi, dtype=np.int64)
    issues = clock[rows]
    upper = cut_ns(cut)
    need(
        len(rows) == axis["rows"]
        and (np.diff(issues) > 0).all()
        and issues[0] == axis["first_issue_ns"]
        and issues[-1] == axis["last_issue_ns"]
        and int(issues[-1]) + decade.DAY == axis["last_target_maturity_ns"] < upper
        and hi == np.searchsorted(clock, upper - decade.DAY)
        and axis["issue_ns_sha256"] == decade.digest(issues)
        and axis["source_rows_sha256"] == decade.digest(rows),
        "START_AXIS",
    )
    return rows


def support(data, n):
    need(0 < n <= len(data["issue_ns"]), "START_N")
    first = torch.zeros(4, dtype=torch.int64)
    counts = torch.zeros((task.H, 3), dtype=torch.int64)
    exposures = torch.zeros((task.H - 2, 2), dtype=torch.int64)
    events = torch.zeros_like(exposures)
    for i in range(0, n, 2048):
        take = slice(i, min(i + 2048, n))
        end, outcome, seen, cross, side = (
            torch.from_numpy(data[k][take]) for k in labels.FIELDS
        )
        opened = torch.from_numpy(data["clock"][take])
        need(torch.equal(side >= 0, seen & seen[:, :1]), "START_SEEN")
        first += a.risk.exposure_counts(end, outcome, opened)
        use, hit = task.path.ordered.observed(end, outcome, opened, seen, cross.long())
        exposures += use.sum(0)
        events += hit.sum(0)
        for k in range(3):
            counts[:, k] += (side == k).sum(0)
    return dict(first_risk=first, counts=counts, exposures=exposures, events=events)


def load_support(p, guard, provider):
    records = read(p["parent_result"])["years"]
    pieces = {}
    probes = {}
    for year in decade.YEARS:
        yr = str(year)
        data = a.load_named(p["inputs"][yr], guard, KEYS)
        rows = data["source_rows"]
        issues = data["issue_ns"]
        n = len(rows)
        targets = tuple(torch.from_numpy(data[k]) for k in labels.FIELDS)
        clock = torch.from_numpy(data["clock"])
        need(
            decade.year_axis(yr, rows, issues) == p["axes"][yr]
            and np.array_equal(provider.issue_ns[rows], issues)
            and torch.equal(a.clock(issues), clock)
            and task.target_digest(data, clock, targets) == records[yr]["label_sha256"],
            "START_LABELS",
        )
        full = support(data, n)
        need(
            all(x.tolist() == records[yr][k] for k, x in full.items()),
            "START_REFERENCE_COUNTS",
        )
        pieces[year, n] = full
        for cut in CUTS:
            for scope in SCOPES:
                axis = p["chronology"][str(cut)][scope]
                if rows[0] <= axis["last_source_row"] <= rows[-1]:
                    size = axis["last_source_row"] - int(rows[0]) + 1
                    if (year, size) not in pieces:
                        need(
                            np.searchsorted(issues, cut_ns(cut) - decade.DAY) == size,
                            "START_PURGE",
                        )
                        pieces[year, size] = support(data, size)
                for row in probe_rows(axis):
                    if rows[0] <= row <= rows[-1]:
                        i = row - int(rows[0])
                        probes[int(row)] = {
                            k: np.array(data[k][i], copy=True) for k in KEYS
                        }
        del data, targets, clock
    return pieces, probes


def probe_rows(axis):
    lo = axis["first_source_row"]
    return lo + seq.select(axis["rows"])


def total_counts(p, pieces, axis):
    totals = {}
    size = 0
    for year in decade.YEARS:
        meta = p["axes"][str(year)]
        if (
            meta["first_source_row"] < axis["first_source_row"]
            or meta["first_source_row"] > axis["last_source_row"]
        ):
            continue
        n = (
            min(axis["last_source_row"], meta["last_source_row"])
            - meta["first_source_row"]
            + 1
        )
        for k, t in pieces[year, n].items():
            totals[k] = totals.get(k, 0) + t
        size += n
    need(size == axis["rows"], "START_COUNT_SCOPE")
    return totals


def compare_recent(model, norm, reference, p, guard):
    old = read(p["sequence"])
    need(
        norm["fit_population"] == old["population"]
        and reference == read(p["original"])["reference_sha256"],
        "START_ORIGINAL_COUNTS",
    )
    witness = p["inputs"]["witness"]
    guard["active_inputs"] = [witness["path"]]
    need(ref(h.typed(witness)) == witness, "START_OLD_BYTES")
    with np.load(witness["path"], allow_pickle=False) as stored:
        previous = json.loads(stored["normalization"].tobytes())
        need(
            previous["contract_sha256"]
            == old["input_binding"]["input_normalization_sha256"]
            and comparable(previous) == comparable(norm)
            and all(
                np.array_equal(value.detach().numpy(), stored[base.state_key(key)])
                for key, value in model.named_parameters()
            ),
            "START_FULL_MATCH",
        )
    guard["active_inputs"] = []


def comparable(norm):
    # The bounded TRAIN archive has a new source axis identity. Ignore only that provenance and its outer hash for this equality test.
    return {
        k: v
        for k, v in norm.items()
        if k not in ("source_axes_sha256", "contract_sha256")
    }


def probe(model, provider, axis, probes, reference):
    rows = probe_rows(axis)
    data = {k: np.stack([probes[int(i)][k] for i in rows]) for k in KEYS}
    need(
        np.array_equal(rows, data["source_rows"])
        and np.array_equal(data["issue_ns"], provider.issue_ns[rows]),
        "START_PROBE_AXIS",
    )
    raw = provider.gather(rows, max_rows=a.B)
    features = {
        k: torch.from_numpy(v).requires_grad_(v.dtype == np.float32)
        for k, v in raw.items()
    }
    clock = torch.from_numpy(data["clock"])
    report, contact = seq.probe(
        model, features, dict(risk_end_lead=data["end"], outcome=data["outcome"]), clock
    )
    paths = {
        tf: {
            name: int(contact["seq_" + tf.lower()][list(ids)].count_nonzero())
            for name, ids in provider.profile["mtf_indices_by_specialist"].items()
        }
        for tf in base.TIMEFRAMES
    }
    need(
        len(paths) == 5
        and all(len(v) == 8 and min(v.values()) > 0 for v in paths.values())
        and report["head_contact"] > 0,
        "START_CONTACT",
    )
    task.attach(model, reference)
    before = a.state_arrays(model)
    out, hidden = model(**features)
    targets = [
        torch.from_numpy(data[k]).to(
            dtype=torch.bool if k == "present" else torch.int64
        )
        for k in labels.FIELDS
    ]
    losses = task.path.terms(out, *targets, clock, nominal_batch_rows=a.B)
    need(
        decade.digest(hidden.detach().numpy()) == report["hidden_sha256"]
        and decade.digest(out.first.detach().numpy()) == report["logits_sha256"]
        and torch.equal(out.close, model.readout.close_base.expand_as(out.close))
        and torch.equal(
            out.opposite, reference["opposite_logits"].expand_as(out.opposite)
        )
        and bool(torch.isfinite(torch.stack(losses)).all()),
        "START_FORECAST",
    )
    grads = torch.autograd.grad(sum(losses), tuple(out))
    need(all(torch.isfinite(g).all() for g in grads), "START_GRADIENT")
    a.bookend(model, before)
    return dict(
        **report,
        family_contact=paths,
        rows=rows.tolist(),
        losses=[float(v.detach()) for v in losses],
        gradient_entries=[int(g.count_nonzero()) for g in grads],
    ), before


def prepare(p, guard, provider, pieces, probes, cut, scope):
    key = f"{cut}_{scope}"
    axis = p["chronology"][str(cut)][scope]
    rows = fit_axis(axis, cut, scope, provider.issue_ns)
    counts = total_counts(p, pieces, axis)
    reference, missing, single = task.references(
        counts["counts"],
        counts["exposures"],
        counts["events"],
        last_maturity_ns=axis["last_target_maturity_ns"],
        first_issue_ns=cut_ns(cut),
    )
    digest = task.train.digest({k: v.numpy() for k, v in reference.items()})
    norm = decade.features.fit_native_m5_feature_normalization(
        provider, fit_source_rows=rows, cutoff_ns=cut_ns(cut)
    )
    pop = norm["fit_population"]
    need(
        pop["cutoff_ns"] == cut_ns(cut)
        and pop["issue_rows"] == pop["context_rows"] == len(rows)
        and pop["local_rows"] == len(rows) + decade.features.MODEL_NATIVE_SEQ_LEN - 1
        and pop["selected_issue_ns_sha256"] == axis["issue_ns_sha256"]
        and pop["selected_source_rows_sha256"] == axis["source_rows_sha256"],
        "START_POPULATION",
    )
    binding = provider.input_binding(norm)
    model = seq.factory(p["factory"], norm, binding, counts["first_risk"])
    if key == "2025_recent":
        compare_recent(model, norm, digest, p, guard)
    rng = torch.get_rng_state().numpy().copy()
    report, state = probe(model, provider, axis, probes, reference)
    need(np.array_equal(torch.get_rng_state().numpy(), rng), "START_RNG")
    params = task.train.digest(
        {k: v.detach().numpy() for k, v in model.named_parameters() if v.requires_grad}
    )
    arrays = {k: np.require(v, requirements=["C"]) for k, v in state.items()}
    arrays.update(
        rng=rng,
        normalization=np.frombuffer(h.encoded(norm), dtype=np.uint8),
        **{k: v.numpy() for k, v in counts.items()},
    )
    result = a.save(p, filename(key), arrays)
    loaded = a.load_named(result["arrays"], guard, tuple(arrays))
    need(task.train.digest(loaded) == task.train.digest(arrays), "START_ROUNDTRIP")
    return dict(
        output=result,
        probe=report,
        parameters_sha256=params,
        reference_sha256=digest,
        initial_sha256=task.train.digest(state),
        rng_sha256=decade.digest(rng),
        population=pop,
        input_binding=binding,
        first_risk=counts["first_risk"].tolist(),
        empty=missing.sum(0).tolist(),
        single=single.sum(0).tolist(),
    )


def check_result(r, p):
    records = r["starts"]
    need(
        set(records) == set(NAMES)
        and len({v["parameters_sha256"] for v in records.values()})
        == len({v["rng_sha256"] for v in records.values()})
        == 1
        and len(
            {v["input_binding"]["input_normalization_sha256"] for v in records.values()}
        )
        == 8
        and records["2025_recent"]["reference_sha256"]
        == read(p["original"])["reference_sha256"]
        and r["model_forwards"] == 16
        and r["model_weights_unchanged"]
        and not any(
            r[k]
            for k in (
                "optimizer_updates",
                "selection",
                "training_authorized",
                "test_data_used",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "START_RESULT",
    )
    for key, item in records.items():
        h.typed(item["output"]["arrays"], ROOT / filename(key))
        year, scope = key.split("_")
        axis = p["chronology"][year][scope]
        need(
            item["population"]["issue_rows"] == axis["rows"]
            and item["probe"]["rows"] == probe_rows(axis).tolist()
            and item["population"]["selected_issue_ns_sha256"]
            == axis["issue_ns_sha256"],
            "START_RESULT_FOLD",
        )


def measure(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    pieces, probes = load_support(p, guard, provider)
    print("START_COUNTS_CHECKED", len(pieces), flush=True)
    records = {}
    for cut in CUTS:
        for scope in SCOPES:
            key = f"{cut}_{scope}"
            item = prepare(p, guard, provider, pieces, probes, cut, scope)
            records[key] = item
            print(
                "START_FROZEN",
                key,
                item["population"]["issue_rows"],
                item["parameters_sha256"][:12],
                flush=True,
            )
    r = dict(
        starts=records,
        model_forwards=16,
        model_weights_unchanged=True,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        scaling_authorized=False,
    )
    check_result(r, p)
    need(
        set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()}
        | {str(ROOT / name) for name in p["output_names"]}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "START_BOOKEND",
    )
    return r


def main():
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "START_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "START_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)


if __name__ == "__main__":
    main()
