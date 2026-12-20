"""Paired, untrained first-passage models with a strictly pre-2024 TRAIN basis."""

import json
import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_passage_prefix_v1 as prefix
from gx1.audit import native_m5_first_passage_training_v1 as train

a, base, seq, session = prefix.a, prefix.base, prefix.seq, prefix.session
host, need, read = prefix.host, prefix.need, prefix.read
WARM = "M5_FIRST_PASSAGE_PREFIX_INITIAL_20261220_001"
COLD = "M5_FIRST_PASSAGE_PREFIX_RESTORE_20261220_001"
PARENT = dict(
    path=str(host.EVIDENCE / prefix.NAME / "TERMINAL.json"),
    sha256="0b7501879a8c139555b6a269dde94fac9665700781459aeecfc261a3a9a0f2a4",
)
STATES = (a.SHARED_STATE, seq.STATE)


def plan(parent, cold):
    name, prev = (COLD, WARM) if cold else (WARM, prefix.NAME)
    p = session.admission(name, parent, prev)
    policy = read(host.file_ref(host.POLICY))
    lane = policy[prefix.NAME.lower()]
    t = read(PARENT)
    q, proof = read(t["plan"]), read(t["result"])
    scale = policy[a.SCALE.lower()]
    original = policy[seq.WARM.lower()]
    prior_plan, _ = a._closed_passage(policy, seq.WARM, scale)
    source = prior_plan["specification"]
    seed_spec = source["prior"]
    need(
        t["status"] == "COMPLETE"
        and t["exit_code"] == 0
        and t["source_unchanged"]
        and not t["test_data_used"]
        and lane["terminal"] == PARENT
        and lane["result"] == t["result"]
        and lane["plan"] == proof["plan"] == t["plan"]
        and lane["remaining_invocations"] == 0
        and not lane["execution_authorized"]
        and proof["compact_bit_exact"]
        and proof["immutable_readback"]
        and proof["model_forwards"] == proof["optimizer_updates"] == 0
        and not proof["dev_scored"]
        and q["years"] == list(prefix.YEARS)
        and q["fit_cutoff_ns"] == prefix.CUTOFF
        and proof["counts"] == q["cohort"]["counts"]
        and proof["population"]["issue_rows"] == q["cohort"]["rows"]
        and prior_plan["scale_result"] == scale["result"]
        and all(
            prior_plan[k] == q[k] == p[k]
            for k in ("timeframes", "horizons", "data_result", "snapshot")
        )
        and prior_plan["inputs"]["feature_archive"] == q["inputs"]["feature_archive"]
        and source["profile"] == proof["input_binding"]["execution_profile"]
        and all(
            seed_spec[k] == v
            for k, v in a.design().items()
            if k not in ("function", "contract_sha256")
        )
        and seed_spec["function"] == a.risk.SHARED_FUNCTION,
        "PREFIX_FACTORY",
    )
    payload = {
        k: prior_plan["inputs"][k]
        for y in prefix.YEARS
        for k in (str(y), f"PASSAGE_{y}.npz")
    }
    payload.update(q["inputs"])
    payload[prefix.OUTPUT] = proof["outputs"][prefix.OUTPUT]["arrays"]
    host.typed(payload[prefix.OUTPUT], host.EVIDENCE / prefix.NAME / prefix.OUTPUT)
    factory = base.path_targets._seal(
        dict(
            function=seq.FUNCTION,
            architecture=source["architecture"],
            profile=source["profile"],
            hidden_width=base.HIDDEN,
            prior=seed_spec,
            years=q["years"],
            cutoff_ns=prefix.CUTOFF,
            prefix_result=t["result"],
            normalization_sha256=payload[prefix.OUTPUT]["sha256"],
            probe="first, middle and last issue in each prefix year",
            coverage="Full compact predictions and gradients. Sequence probes and all ordered TRAIN masks.",
            training_authorized=False,
            optimizer_updates=0,
            TEST_authorized=False,
        )
    )
    if cold:
        first, report = a._closed_passage(policy, WARM, lane)
        need(
            first["specification"] == factory
            and first["inputs"] == payload
            and first["source_commit"] == p["source_commit"]
            and report["initial_readback"]
            and not report["independent_restore_exact"]
            and set(report["outputs"]) == set(STATES),
            "PREFIX_RESTORE",
        )
        for filename in STATES:
            payload[filename] = report["outputs"][filename]["arrays"]
            host.typed(payload[filename], host.EVIDENCE / WARM / filename)
    p.update(
        inputs=payload,
        years=q["years"],
        specification=factory,
        cohort=q["cohort"],
        scale_result=scale["result"],
        evidence=[
            p["snapshot"],
            PARENT,
            t["plan"],
            t["result"],
            lane["final_archive"],
            scale["result"],
            original["terminal"],
            original["plan"],
            original["result"],
        ],
        output_names=[] if cold else list(STATES),
        question="Can both earlier INITIAL models reproduce the same law and replay all frozen CPU checks?",
        resources="12 GiB CPU producer, single numerical thread, 512 MiB swap. Three mature TRAIN years.",
        stop="No fit, optimizer, later scoring, TEST or relaunch. Stop on any state, RNG, gradient, mask, loss or probe mismatch.",
    )
    return p


def initialize(p, guard, provider):
    frozen = read(p["specification"]["prefix_result"])
    source = frozen["outputs"][prefix.OUTPUT]
    need(source["arrays"] == p["inputs"][prefix.OUTPUT], "PREFIX_FILE")
    values = a.load_named(source["arrays"], guard, tuple(source["array_headers"]))
    counts = torch.from_numpy(values.pop("counts"))
    logits = values.pop("base_logits")
    buf = values.pop("normalization")
    norm = json.loads(buf.tobytes())
    binding = provider.input_binding(norm)
    ids = np.concatenate(
        [prefix.axis_rows(p["cohort"]["axes"][str(y)], y) for y in prefix.YEARS]
    )
    prefix.verify_population(norm["fit_population"], ids, provider.issue_ns[ids])
    need(
        binding == frozen["input_binding"]
        and norm["fit_population"] == frozen["population"]
        and counts.tolist() == frozen["counts"]
        and np.array_equal(logits, a.risk.pooled_prior(counts).log().float().numpy()),
        "PREFIX_PRIOR",
    )
    models, states = {}, {}
    for key in STATES:
        if key == a.SHARED_STATE:
            torch.manual_seed(base.SEED)
            model = a.CompactPassage(values, counts, shared_time=True).eval()
        else:
            model = seq.factory(p["specification"], norm, binding, counts)
        need(
            not any(m.training for m in model.modules())
            and not torch.cuda.is_initialized()
            and np.array_equal(logits, model.readout.base_logits.numpy())
            and not model.readout.weight.count_nonzero()
            and not model.readout.bias.count_nonzero(),
            "INITIAL_HEAD",
        )
        models[key] = model
        states[key] = dict(
            **a.state_arrays(model), rng=torch.get_rng_state().numpy().copy()
        )
    states[seq.STATE]["normalization"] = buf
    return models, states


def readback(model, expected, saved):
    need(
        expected.keys() == saved.keys()
        and all(
            x.dtype == saved[k].dtype
            and x.shape == saved[k].shape
            and x.tobytes() == saved[k].tobytes()
            for k, x in expected.items()
        ),
        "INITIAL_BYTES",
    )
    a.restore_exact(
        model, {k: v for k, v in saved.items() if k not in ("normalization", "rng")}
    )


def probes(provider, compact, sequence, pack, z, opened):
    idx = seq.select(len(opened))
    rows = pack["source_rows"][idx]
    features = {
        k: torch.from_numpy(v).requires_grad_(v.dtype == np.float32)
        for k, v in provider.gather(rows, max_rows=a.B).items()
    }
    labels = {k: v[idx] for k, v in z.items()}
    report, contact = seq.probe(sequence, features, labels, opened[idx])
    with torch.no_grad():
        logits = compact(torch.from_numpy(pack["values"][idx]))
        loss = a.risk.prefix_nll(
            logits, *a.tensors(labels), opened[idx], nominal_batch_rows=a.B
        )
    need(
        report["logits_sha256"] == prefix.digest(logits.contiguous().numpy())
        and report["prefix_nll_sum"] == float(loss) * a.B
        and report["head_contact"] > 0,
        "PAIRED_PROBE",
    )
    profile = provider.profile
    ctx = profile["physical_field_names"]["ctx_cont"]
    d1 = profile["native_xau_d1_context_fields"]
    need(
        "ctx_cont" in contact
        and len(set(d1)) == 4
        and all(f in ctx and contact["ctx_cont"][ctx.index(f)] > 0 for f in d1),
        "PROBE_COVERAGE_D1_CONTEXT",
    )
    widths = {}
    for tf in base.TIMEFRAMES:
        lane = "seq_" + tf.lower()
        need(lane in contact, "PROBE_COVERAGE_" + tf)
        widths[tf] = {
            k: int(contact[lane][list(v)].count_nonzero())
            for k, v in profile["mtf_indices_by_specialist"].items()
        }
        need(
            len(widths[tf]) == 8 and min(widths[tf].values()) > 0,
            "PROBE_FAMILIES_" + tf,
        )
    return dict(
        report,
        probe_rows=len(rows),
        source_sha256=prefix.digest(rows),
        mtf_fields_with_sensitivity=widths,
        native_D1_context_fields=list(d1),
    )


def measure(p, guard):
    a.reset()
    cold = p["name"] == COLD
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    models, states = initialize(p, guard, provider)
    if cold:
        for filename, model in models.items():
            readback(
                model,
                states[filename],
                a.load_named(p["inputs"][filename], guard, tuple(states[filename])),
            )
    compact, sequence = (models[k] for k in STATES)
    initial_rng = torch.get_rng_state().clone()
    years = {}
    ref = read(p["scale_result"])["years"]
    for y in prefix.YEARS:
        pack, z, opened = train.partition(p, guard, y)
        key = str(y)
        axis = p["cohort"]["axes"][key]
        control = ref[key]["control"]
        need(
            base.previous.model._axis_report(pack["issue_ns"], pack["source_rows"])
            == axis
            and np.array_equal(
                provider.issue_ns[pack["source_rows"]], pack["issue_ns"]
            ),
            "PREFIX_JOIN",
        )
        score = a.population_score(compact, pack["values"], z, opened, gradients=True)
        a._reference_year(score, compact.readout.base_logits, None)
        need(
            score["by_lead"] == control["by_lead"]
            and score["rows"] == axis["rows"]
            and score["batches"] == score["head_contact_batches"]
            and score["readout_parameters"]
            == score["active_readout_parameters"]
            == 2 * a.risk.K * (1 + base.HIDDEN),
            "PREFIX_COMPACT",
        )
        years[key] = dict(
            compact=score,
            sequence=probes(provider, compact, sequence, pack, z, opened),
            masks=control["row_masks_sha256"],
        )
        print("INITIAL", y, score["rows"], score["batches"], flush=True)
        del pack, z, opened
    totals = np.sum([v["compact"]["counts"] for v in years.values()], axis=0)
    need(
        totals.tolist() == p["cohort"]["counts"]
        and torch.equal(initial_rng, torch.get_rng_state()),
        "PREFIX_TOTALS",
    )
    outputs = {}
    for key, model in models.items():
        a.bookend(
            model,
            {k: v for k, v in states[key].items() if k not in ("normalization", "rng")},
        )
        if not cold:
            rec = outputs[key] = a.save(p, key, states[key])
            readback(
                model,
                states[key],
                base.previous.prior.load(rec["arrays"], tuple(states[key])),
            )
    if cold:
        need(read(p["parent_result"])["years"] == years, "PREFIX_EXACT_REPLAY")
    return dict(
        years=years,
        outputs=outputs,
        specification=p["specification"],
        initial_readback=True,
        independent_restore_exact=cold,
        full_train_forward=False,
        full_compact_forward=True,
        identical_probe_predictions=True,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        scaling_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(len(sys.argv) == 3 and sys.argv[1] in ("initial", "restore"), "PREFIX_CLI")
    cold = sys.argv.pop(1) == "restore"
    parent = (
        read(host.file_ref(host.POLICY))[WARM.lower()]["terminal"] if cold else PARENT
    )
    session.diag.execute(
        COLD if cold else WARM, parent, lambda: plan(parent, cold), measure, FIREWALL
    )
