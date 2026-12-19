"""Native sequence first-passage mechanics. No fitting, trading or DEV payloads."""

import hashlib
import json
import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from torch import nn

from gx1.audit import native_m5_first_passage_initial_v1 as audit
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as inputs
from gx1.contracts import market_state_ta_integrated_model_v1 as native

base, risk, need, host, read = (
    audit.base,
    audit.risk,
    audit.need,
    audit.host,
    audit.read,
)
WARM = "M5_FIRST_PASSAGE_SEQUENCE_20261219_001"
COLD = "M5_FIRST_PASSAGE_SEQUENCE_RESTORE_20261219_001"
STATE = "SEQUENCE_INITIAL.npz"
FUNCTION = "native_m5_sequence_first_passage_shared_time_v1"


def plan(parent, cold):
    name, prev = (COLD, WARM) if cold else (WARM, audit.SCALE)
    p = audit.gates.session.admission(name, parent, prev)
    policy = read(host.file_ref(host.POLICY))
    scale = policy[audit.SCALE.lower()]
    original = policy[audit.INITIAL.lower()]["plan"]
    source = read(original)
    study = read(scale["plan"])
    report = read(scale["result"])
    basis = audit.matched_train_basis()
    sci = policy[audit.gates.SCI]["plan"]
    spec = read(sci)
    old = spec["metadata"]["model_contract"]
    need(
        study["basis"] == basis
        and study["data_result"] == p["data_result"] == source["data_result"]
        and study["years"] == list(audit.TRAIN)
        and report["plan"] == scale["plan"]
        and report["optimizer_updates"] == 0
        and report["test_data_used"] is False
        and p["snapshot"] == source["snapshot"]
        and read(p["snapshot"])["archive"] == source["inputs"]["feature_archive"]
        and spec["architecture"] == old["architecture"]
        and old["d_model"] == base.HIDDEN
        and old["input_binding"]["execution_profile"]["contract_sha256"]
        == source["gc_projection"]["ta_profile_sha256"]
        and old["backbone_geometry"] == native.native_bar_backbone_geometry()
        and p["timeframes"] == list(base.TIMEFRAMES)
        and p["horizons"] == list(base.HORIZONS),
        "SEQUENCE_SCOPE",
    )
    payload = {
        k: study["inputs"][k]
        for y, filename in zip(audit.TRAIN, audit.TARGETS, strict=True)
        for k in (str(y), filename)
    }
    payload["feature_archive"] = source["inputs"]["feature_archive"]
    shared = read(study["parent_plan"])
    specification = base.path_targets._seal(
        dict(
            function=FUNCTION,
            architecture=spec["architecture"],
            prior=shared["specification"],
            profile=old["input_binding"]["execution_profile"],
            hidden_width=old["d_model"],
            factory="native five-TF globally fused M5 hidden through shared-time residual; fresh parameters",
            normalization="native full TRAIN issue population, window unions, shared alias owner",
            probe="first, middle, final row per TRAIN year; no selection on outcome; eval with gradients",
            coverage="all ordered TRAIN risk, known, side and common-side masks; no full TRAIN forward",
            optimizer_updates=0,
            training_authorized=False,
            TEST_authorized=False,
        )
    )
    if cold:
        prior = read(p["parent_plan"])
        result = read(p["parent_result"])
        need(
            prior["specification"] == specification == result["specification"]
            and prior["inputs"] == payload
            and prior["parent_terminal"] == scale["terminal"]
            and result["initial_readback"] is True
            and result["plan"] == p["parent_plan"],
            "SEQUENCE_PARENT",
        )
        payload[STATE] = result["outputs"][STATE]["arrays"]
        host.typed(payload[STATE], host.EVIDENCE / WARM / STATE)
    p.update(
        years=list(audit.TRAIN),
        inputs=payload,
        basis=basis,
        specification=specification,
        scale_result=scale["result"],
        evidence=[
            sci,
            original,
            p["snapshot"],
            scale["plan"],
            scale["result"],
            study["parent_plan"],
        ],
        output_names=[] if cold else [STATE],
        question="Does the native sequence path start at the identical fixed TRAIN law on deterministic boundary rows and preserve the five TF and eight families?",
        stop="Stop on any row, mask, profile, prior, gradient, state or clock mismatch. No training or DEV payloads. Probe does not qualify full forward.",
        resources="12GiB one-thread CPU. Existing full-axis audit 84s, additional snapshot normalization and twelve probe rows. Estimate 60-360s.",
    )
    return p


class SequencePassage(nn.Module):
    def __init__(self, backbone, counts, keys, width):
        super().__init__()
        self.backbone = backbone
        self.readout = risk.SharedTimePassageReadout(width, counts)
        self.keys = frozenset(keys)
        self.width = width

    def forward(self, **features):
        need(
            features.keys() == self.keys
            and all(isinstance(x, torch.Tensor) for x in features.values()),
            "SEQUENCE_FEATURES",
        )
        out = self.backbone(
            **features,
            research_representation_only=True,
            research_timeframe_representations=True,
        )
        h = out["entry_q_timeframe_hidden"]
        need(
            h.shape == (len(features["seq_x"]), len(base.TIMEFRAMES), self.width)
            and h.dtype == torch.float32
            and torch.isfinite(h).all(),
            "SEQUENCE_HIDDEN",
        )
        return self.readout(h[:, 0]), h


def factory(spec, norm, binding, counts):
    need(
        spec["function"] == FUNCTION
        and binding["execution_profile"] == spec["profile"] == norm["execution_profile"]
        and binding["input_normalization_sha256"] == norm["contract_sha256"]
        and binding["warmstart_used"] is False
        and spec["prior"]["function"] == risk.SHARED_FUNCTION,
        "SEQUENCE_IDENTITY",
    )
    torch.manual_seed(spec["prior"]["seed"])
    body = native.build_native_bar_direction_model(
        input_normalization=norm,
        input_binding=binding,
        architecture=spec["architecture"],
        device="cpu",
        return_backbone_only=True,
    )
    need(
        body.cfg.d_model == spec["hidden_width"] and len(body.specialist_encoder) == 8,
        "SEQUENCE_FACTORY",
    )
    return SequencePassage(
        body, counts, native._native_bar_feature_keys(binding), body.cfg.d_model
    ).eval()


def select(n):
    need(type(n) is int and n >= 3, "PROBE_ROWS")
    return np.array([0, n // 2, n - 1], dtype=np.int64)


def probe(model, features, z, opened):
    logits, hidden = model(**features)
    need(
        torch.equal(logits, model.readout.base_logits.expand_as(logits)),
        "SEQUENCE_PRIOR",
    )
    loss = risk.prefix_nll(
        logits, *audit.tensors(z), opened, nominal_batch_rows=audit.B
    )
    gradients = torch.autograd.grad(
        loss, (hidden, *model.readout.parameters()), retain_graph=True
    )
    need(
        all(torch.isfinite(g).all() for g in gradients)
        and not gradients[0].count_nonzero(),
        "SEQUENCE_RESIDUAL",
    )
    # Sensitivity of the hidden representation is distinct from a fitted forecast.
    x = {k: v for k, v in features.items() if v.requires_grad}
    jac = torch.autograd.grad(
        hidden[:, 0].square().sum(), tuple(x.values()), allow_unused=True
    )
    contact = {}
    for k, g in zip(x, jac, strict=True):
        if g is not None:
            need(torch.isfinite(g).all(), "SEQUENCE_JACOBIAN")
            contact[k] = (
                g.detach().abs().sum(dim=(0, 1))
                if g.ndim == 3
                else g.detach().abs().sum(0)
            )

    def sha(tensor):
        return hashlib.sha256(
            tensor.detach().contiguous().numpy().tobytes()
        ).hexdigest()

    return dict(
        hidden_sha256=sha(hidden),
        logits_sha256=sha(logits),
        gradient_sha256=[sha(g) for g in gradients],
        head_contact=sum(int(g.count_nonzero()) for g in gradients[1:]),
        prefix_nll_sum=float(loss.detach()) * audit.B,
        sensitivity_fields={k: int(v.count_nonzero()) for k, v in contact.items()},
    ), contact


def measure(p, guard):
    audit.reset()
    cold = p["name"] == COLD
    reference = read(p["scale_result"])["years"]
    rows, issues, probes = [], [], {}
    counts = torch.zeros(risk.K, dtype=torch.int64)
    for y, name in zip(audit.TRAIN, audit.TARGETS, strict=True):
        key = str(y)
        pack = audit.bind_pack(p, guard, y)
        del pack["values"], pack["target_bps"]
        z = audit.load_named(
            p["inputs"][name],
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
            all(np.array_equal(z[k], pack[k]) for k in ("issue_ns", "source_rows")),
            "SEQUENCE_SOURCE",
        )
        opened = audit.clock(pack["issue_ns"])
        digest, ledger = audit.passage_masks(pack, z, opened)
        control = reference[key]["control"]
        need(
            control["row_masks_sha256"] == digest
            and ledger.tolist() == control["by_lead"],
            "SEQUENCE_MASKS",
        )
        counts += torch.from_numpy(ledger.sum(0))
        rows.append(pack["source_rows"])
        issues.append(pack["issue_ns"])
        i = select(len(rows[-1]))
        probes[key] = (rows[-1][i], {k: v[i] for k, v in z.items()}, opened[i], digest)
        del z, opened, pack
    indices = np.concatenate(rows)
    times = np.concatenate(issues)
    need(
        len(indices) == p["basis"]["fit_rows"]
        and np.all(np.diff(indices) > 0)
        and times[-1] + base.H * base.BAR < base.FIT_END,
        "TRAIN_MATURITY",
    )
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    need(
        np.array_equal(provider.issue_ns[indices], times)
        and provider.profile["contract_sha256"]
        == p["specification"]["profile"]["contract_sha256"],
        "SEQUENCE_PROVIDER",
    )
    print("BOUND", len(times), counts.tolist(), flush=True)
    if cold:
        warm = read(p["parent_result"])
        saved = audit.load_named(
            p["inputs"][STATE], guard, tuple(warm["outputs"][STATE]["array_headers"])
        )
        norm = json.loads(saved.pop("normalization").tobytes())
        rng = saved.pop("rng")
    else:
        norm = inputs.fit_native_m5_feature_normalization(
            provider, fit_source_rows=indices, cutoff_ns=base.FIT_END
        )
    population = norm["fit_population"]
    need(
        population["cutoff_ns"] == base.FIT_END
        and population["issue_rows"] == len(times)
        and population["selected_issue_ns_sha256"]
        == hashlib.sha256(times.tobytes()).hexdigest()
        and population["selected_source_rows_sha256"]
        == hashlib.sha256(indices.tobytes()).hexdigest(),
        "NORMALIZED_COHORT",
    )
    binding = provider.input_binding(norm)
    model = factory(p["specification"], norm, binding, counts)
    before = audit.state_arrays(model)
    initial_rng = torch.get_rng_state().numpy().copy()
    if cold:
        need(np.array_equal(rng, initial_rng), "SEQUENCE_RNG")
        audit.restore_exact(model, saved)
    reports = {}
    for key, (take, z, opened, digest) in probes.items():
        raw = provider.gather(take, max_rows=audit.B)
        features = {
            k: torch.from_numpy(v).requires_grad_(v.dtype == np.float32)
            for k, v in raw.items()
        }
        report, contact = probe(model, features, z, opened)
        paths = {}
        for tf in base.TIMEFRAMES:
            lane = "seq_" + tf.lower()
            if lane in contact:
                paths[tf] = {
                    f: int(contact[lane][list(ids)].count_nonzero())
                    for f, ids in provider.profile["mtf_indices_by_specialist"].items()
                }
        report.update(
            ordered_masks_sha256=digest,
            probe_rows=len(take),
            probe_source_sha256=hashlib.sha256(take.tobytes()).hexdigest(),
            mtf_fields_with_sensitivity=paths,
        )
        reports[key] = report
        print(
            "PROBE",
            key,
            report["head_contact"],
            report["sensitivity_fields"],
            flush=True,
        )
    audit.bookend(model, before)
    need(
        np.array_equal(initial_rng, torch.get_rng_state().numpy()),
        "SEQUENCE_RNG_STABLE",
    )
    outputs = {}
    if cold:
        need(
            warm["probes"] == reports
            and warm["input_binding"] == binding
            and warm["population"] == population,
            "SEQUENCE_RESTORE",
        )
    else:
        arrays = {k: np.require(v, requirements=["C"]) for k, v in before.items()}
        arrays.update(
            rng=initial_rng,
            normalization=np.frombuffer(host.encoded(norm), dtype=np.uint8),
        )
        outputs[STATE] = audit.save(p, STATE, arrays)
        saved = base.previous.prior.load(outputs[STATE]["arrays"], tuple(arrays))
        need(
            np.array_equal(saved.pop("rng"), initial_rng)
            and json.loads(saved.pop("normalization").tobytes()) == norm,
            "SEQUENCE_READBACK",
        )
        audit.restore_exact(model, saved)
    return dict(
        outputs=outputs,
        probes=reports,
        specification=p["specification"],
        input_binding=binding,
        population=population,
        train_counts=counts.tolist(),
        initial_readback=True,
        independent_restore_exact=cold,
        full_train_forward=False,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(len(sys.argv) == 3 and sys.argv[1] in ("warm", "cold"), "SEQUENCE_CLI")
    cold = sys.argv.pop(1) == "cold"
    prev = WARM if cold else audit.SCALE
    parent = read(host.file_ref(host.POLICY))[prev.lower()]["terminal"]
    host.typed(parent, host.EVIDENCE / prev / "TERMINAL.json")
    audit.diag.execute(
        COLD if cold else WARM, parent, lambda: plan(parent, cold), measure, FIREWALL
    )
