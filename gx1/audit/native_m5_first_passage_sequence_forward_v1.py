"""Compare frozen first-passage forecasts on the entire ordered TRAIN population."""

import hashlib
import json
import sys
from types import SimpleNamespace

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from gx1.audit import native_m5_first_passage_sequence_v1 as seq
from gx1.audit import native_m5_first_passage_frozen_sides_v1 as previous
from gx1.audit import native_m5_frozen_sequence_cache_run_v1 as cuda

a, h, read, need = seq.audit, seq.host, seq.read, seq.need
NAME = "M5_FIRST_PASSAGE_SEQUENCE_FORWARD_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
RUNTIME = h.EVIDENCE / (NAME + "_RUNTIME.json")
PARENT = dict(
    path=str(h.EVIDENCE / previous.NAME / "TERMINAL.json"),
    sha256="2129d3ff8684f4a4f5d164bb73f93020b1d397dbc2591d06d0e5791ab4e25580",
)


def plan():
    p = a.gates.session.admission(NAME, PARENT, previous.NAME)
    policy = read(h.file_ref(h.POLICY))
    cold = policy[seq.COLD.lower()]
    compact = policy[a.SHARED_COLD.lower()]
    old = read(cold["plan"])
    verified = read(cold["result"])
    warm = read(old["parent_result"])
    basis = a.matched_train_basis()
    runtime = h.file_ref(RUNTIME)
    live = read(runtime)
    cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == p["source_commit"]
        and read(p["parent_plan"])["parent_terminal"] == cold["terminal"]
        and read(cold["terminal"])["result"] == cold["result"]
        and verified["plan"] == cold["plan"]
        and verified["independent_restore_exact"]
        and verified["model_weights_unchanged"]
        and verified["specification"] == old["specification"] == warm["specification"]
        and old["inputs"][seq.STATE] == warm["outputs"][seq.STATE]["arrays"]
        and old["basis"] == basis
        and old["years"] == list(a.TRAIN)
        and old["snapshot"] == p["snapshot"]
        and old["data_result"] == p["data_result"]
        and old["inputs"]["feature_archive"] == read(p["snapshot"])["archive"]
        and basis["batch_rows"] == a.B == 256
        and basis["fit_rows"] == 283363
        and set(old["inputs"])
        == {*map(str, a.TRAIN), *a.TARGETS, seq.STATE, "feature_archive"},
        "FROZEN_SEQUENCE_LINEAGE",
    )
    p.update(
        years=list(a.TRAIN),
        inputs=old["inputs"],
        basis=basis,
        train_masks=a.matched_train_masks(basis),
        factory=old["specification"],
        sequence_result=cold["result"],
        compact_result=compact["result"],
        warm_result=old["parent_result"],
        scale_result=old["scale_result"],
        metadata={"runtime": live},
        evidence=[
            runtime,
            cold["terminal"],
            cold["plan"],
            cold["result"],
            compact["result"],
            old["parent_result"],
            old["scale_result"],
            p["snapshot"],
        ],
        execution={
            "guard_limits": cuda.GUARD_LIMITS,
            "class": "trainer",
            "memory": "20G",
            "swap": "512M",
        },
        maximum_native_forwards=sum(
            (n + a.B - 1) // a.B for n in basis["rows_per_partition"]
        ),
        question="Can initial architecture alone alter the first-side baseline or prefix scores on any TRAIN row before matched learning?",
        stop="Fail on any ordered mask, row, forecast, score, weight, RNG, boot or guard discrepancy. No fitting, DEV or TEST.",
        resources="Prior measured 256-row native CUDA forward plus transfer 0.385s. 1109 batches plus verified inputs and CPU scoring estimated 9-18 min. Guard 2400s.",
    )
    return p


class OrderedForward:
    """Use the native backbone and readout, then the identical CPU score reducer."""

    def __init__(self, provider, model, rows):
        self.provider = provider
        self.model = model
        self.rows = rows
        self.offset = 0
        self.visits = 0
        self.readout = SimpleNamespace(
            base_logits=model.readout.base_logits.detach().cpu()
        )
        self.hidden = hashlib.sha256()

    def __call__(self, x):
        batch = x.numpy()
        end = self.offset + len(batch)
        need(
            not torch.is_grad_enabled()
            and not self.model.training
            and np.array_equal(batch, self.rows[self.offset : end])
            and len(batch) == min(a.B, len(self.rows) - self.offset),
            "FROZEN_VISIT_ORDER",
        )
        raw = self.provider.gather(batch, max_rows=a.B)
        logits, hidden = self.model(
            **{
                k: torch.from_numpy(v).to(self.model.readout.weight.device)
                for k, v in raw.items()
            }
        )
        self.hidden.update(hidden.cpu().contiguous().numpy().tobytes())
        self.offset = end
        self.visits += 1
        return logits.cpu()


def compare(report, expected):
    gradient_fields = {
        "gradient_sha256",
        "head_contact_batches",
        "shared_contact_batches",
        "active_readout_parameters",
        "readout_parameters",
    }
    need(
        report == {k: v for k, v in expected.items() if k not in gradient_fields},
        "FULL_INITIAL_SCORES",
    )


def measure(p, guard):
    a.reset()
    packs = {}
    labels = a.read_targets(p, guard, packs)
    rows = []
    times = []
    opened = {}
    counts = np.zeros(a.risk.K, dtype=np.int64)
    reference = read(p["scale_result"])["years"]
    verified = read(p["sequence_result"])
    compact = read(p["compact_result"])
    for y in a.TRAIN:
        pack = packs.pop(y)
        rows.append(pack["source_rows"])
        times.append(pack["issue_ns"])
        opened[y] = a.clock(times[-1])
        mask, ledger = a.passage_masks(pack, labels[y], opened[y])
        control = reference[str(y)]["control"]
        need(
            mask
            == control["row_masks_sha256"]
            == verified["probes"][str(y)]["ordered_masks_sha256"]
            and ledger.tolist() == control["by_lead"],
            "FULL_MASKS",
        )
        counts += ledger.sum(0)
        del pack
    indices = np.concatenate(rows)
    issues = np.concatenate(times)
    need(
        np.all(np.diff(indices) > 0)
        and np.all(np.diff(issues) > 0)
        and issues[-1] + a.base.H * a.base.BAR < a.base.FIT_END
        and list(map(len, rows)) == p["basis"]["rows_per_partition"]
        and counts.tolist() == verified["train_counts"],
        "FULL_AXIS",
    )
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    saved = a.load_named(
        p["inputs"][seq.STATE],
        guard,
        tuple(read(p["warm_result"])["outputs"][seq.STATE]["array_headers"]),
    )
    norm = json.loads(saved.pop("normalization").tobytes())
    rng = saved.pop("rng")
    binding = provider.input_binding(norm)
    population = norm["fit_population"]
    need(
        binding == verified["input_binding"]
        and population == verified["population"]
        and population["selected_source_rows_sha256"]
        == hashlib.sha256(indices.tobytes()).hexdigest()
        and population["selected_issue_ns_sha256"]
        == hashlib.sha256(issues.tobytes()).hexdigest()
        and np.array_equal(provider.issue_ns[indices], issues),
        "FULL_BINDING",
    )
    model = seq.factory(p["factory"], norm, binding, torch.from_numpy(counts))
    a.restore_exact(model, saved)
    need(
        np.array_equal(rng, torch.get_rng_state().numpy())
        and not torch.cuda.is_initialized(),
        "FULL_CPU_RESTORE",
    )
    return frozen_forward(
        p,
        provider,
        model,
        saved,
        counts,
        rows,
        labels,
        opened,
        compact["years"],
        p["basis"]["seed"],
    )


SCORE_FIELDS = (
    "rows",
    "batches",
    "tail",
    "sha256",
    "prefix_nll_sum",
    "prefix_nll_per_issue",
)


def frozen_forward(
    p, provider, model, saved, counts, rows, labels, opened, compact, seed
):
    """Same inference, comparisons and final state checks for both bound cohorts."""
    runtime = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=seed), metadata=p["metadata"])
    )
    torch.set_num_threads(1)
    model.to(runtime["device"])
    a.bookend(model, saved)
    cpu_state = torch.get_rng_state()
    gpu_state = torch.cuda.get_rng_state()
    need(all(not m.training for m in model.modules()), "FROZEN_MODES")
    reports = {}
    print("BOUND", sum(map(len, rows)), counts.tolist(), flush=True)
    for y, axis in zip(p["years"], rows, strict=True):
        wrapper = OrderedForward(provider, model, axis)
        with torch.inference_mode():
            score = a.population_score(
                wrapper, axis, labels[y], opened[y], gradients=False
            )
        compare(score, compact[str(y)])
        need(
            wrapper.offset == len(axis) and wrapper.visits == score["batches"],
            "FULL_VISITS",
        )
        reports[str(y)] = {k: score[k] for k in SCORE_FIELDS}
        reports[str(y)]["hidden_sha256"] = wrapper.hidden.hexdigest()
        print("MATCHED", y, wrapper.visits, len(axis), flush=True)
    a.bookend(model, saved)
    peak = torch.cuda.max_memory_reserved()
    need(
        torch.equal(cpu_state, torch.get_rng_state())
        and torch.equal(gpu_state, torch.cuda.get_rng_state())
        and all(not m.training for m in model.modules())
        and peak <= cuda.core.LARGER_VRAM_MAX
        and sum(v["batches"] for v in reports.values()) == p["maximum_native_forwards"],
        "FULL_FROZEN_STATE",
    )
    return dict(
        years=reports,
        train_row_masks_sha256=p["train_masks"],
        full_train_forward=True,
        identical_initial_predictions=True,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        cuda_peak_reserved_bytes=peak,
        runtime=runtime,
        outputs={},
    )


def metadata_phase(args, firewall):
    need(args in (["plan"], ["preflight"], ["final"]), "METADATA_ONLY")
    if args == ["final"]:
        from gx1.audit import native_m5_first_passage_sequence_forward_run_v1 as runner

        guard = a.diag.data.frozen._price_fact_dev_payload_guard(
            dict(inputs={}, output_root=str(ROOT), output_names=[])
        )
        receipt = runner.finalize(h.file_ref(PLAN))
        need(
            not guard["denied_attempts"] and not firewall["denied_attempts"],
            "FINAL_READ_ONLY",
        )
        print(receipt)
        return
    a.diag.execute(NAME, PARENT, plan, None, firewall)


if __name__ == "__main__":
    metadata_phase(sys.argv[1:], FIREWALL)
