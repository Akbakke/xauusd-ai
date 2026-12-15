"""Measure archived chronological AUX0 prefixes on the five fixed TRAIN panels."""

import math
import random

import numpy as np
import torch

from gx1.audit import native_m5_price_fact_session_gate_v1 as gate

CURSORS = (3328, 3584)
PRE2025_CURSOR = 2816
PANEL_COUNT = 5
PRE2025_FORWARDS = PANEL_COUNT
FORWARDS = PANEL_COUNT * (1 + 2 * len(CURSORS))
MODEL_DOCUMENTS = (
    "normalization",
    "input_binding",
    "task_contract",
    "target_certificate",
    "fit_statistics",
    "direction_path_task_contract",
    "direction_path_fit_statistics",
    "price_fact_task_contract",
    "price_fact_fit_statistics",
)
SUPPORT_KEYS = ("known", "actual_UP", "comparable_pairs", "AUC_supported_leads")


def prepare(*, gate_plan_ref, aux0_plan_ref, checkpoints, train_evidence_ref):
    """Validate the consumed two-cursor control inputs without opening payloads."""
    return _prepare(gate_plan_ref, aux0_plan_ref, checkpoints, train_evidence_ref, CURSORS, include_initial=True)


def prepare_pre2025(*, gate_plan_ref, aux0_plan_ref, checkpoint, train_evidence_ref):
    """Bind just the original checkpoint before the first 2025 training batch."""
    return _prepare(gate_plan_ref, aux0_plan_ref, (checkpoint,), train_evidence_ref,
                    (PRE2025_CURSOR,), include_initial=False)


def _prepare(gate_plan_ref, aux0_plan_ref, checkpoints, train_evidence_ref, cursors, *, include_initial):
    plan = gate.read(gate_plan_ref)
    aux0 = gate.read(aux0_plan_ref)
    diagnosis = gate.read(plan["inputs"]["diagnosis_plan"])
    evidence = gate.read(train_evidence_ref)
    panels = gate.panels.price_panels()
    gate.need(plan["panels"] == diagnosis["metadata"]["panels"] == panels
              and len(panels) == len(diagnosis["metadata"]["panel_axes"]) == PANEL_COUNT
              and all(panel["stop"] - panel["start"] == gate.BATCH for panel in panels),
              "EXACT_AUX0_TRAIN_PANEL_SCOPE")
    gate.need(evidence["plan"] == gate_plan_ref and aux0["role"] == "scientific"
              and aux0["training_objective"] == {"auxiliary_loss_weight": 0.0}
              and plan["inputs"]["feature_archive"] == aux0["inputs"]["feature_archive"]
              and plan["inputs"]["train_truth"] == aux0["inputs"]["price_fact_target_arrays"]
              and plan["inputs"]["initial_result"] == aux0["inputs"]["initial_result"]
              and diagnosis["inputs"]["feature_snapshot"] == aux0["inputs"]["feature_snapshot"],
              "EXACT_AUX0_TRAIN_INPUTS")
    gate.need(tuple(pin["cursor"] for pin in checkpoints) == cursors, "EXACT_AUX0_CURSORS")
    for pin in checkpoints:
        receipt = gate.read(pin["receipt"])
        gate.need(receipt["plan"] == aux0_plan_ref and receipt["checkpoint"] == pin["checkpoint"]
                  and receipt["cursor"] == pin["cursor"]
                  and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
                  and receipt["selected_canonical_batches"] == [], "EXACT_AUX0_CURSOR_RECEIPT")
        if not include_initial:
            gate.need(set(receipt["proof"]) == gate.june.FULL10, "EXACT_AUX0_PRE2025_FULL10")
    initial_metadata = {}
    payload_names = ("feature_archive", "train_truth")
    if include_initial:
        initial = gate.read(plan["inputs"]["initial_result"])
        gate.need(initial["initial_checkpoint"] == plan["inputs"]["initial_checkpoint"]
                  and initial["complete"] is True and initial["counts"]["optimizer_updates"] == 0
                  and initial["test_data_used"] is False, "EXACT_AUX0_TRAIN_INITIAL")
        initial_metadata["initial"] = initial
        payload_names += ("initial_checkpoint",)
    docs = {key: gate.read(aux0["inputs"][key]) for key in MODEL_DOCUMENTS}
    payloads = {name: plan["inputs"][name] for name in payload_names}
    payloads.update({f"cursor_{pin['cursor']}": pin["checkpoint"] for pin in checkpoints})
    return {
        "aux0_plan_ref": aux0_plan_ref,
        "aux0_plan": aux0,
        "checkpoints": tuple(checkpoints),
        **initial_metadata,
        "docs": docs,
        "payloads": payloads,
        "panels": panels,
        "panel_axes": diagnosis["metadata"]["panel_axes"],
        "archived_initial": evidence["initial_train"],
        "archived_final": evidence["aux0_train"],
        "train_evidence_ref": train_evidence_ref,
    }


def _outputs(model, provider, rows, binding, counts, target=None):
    gate.need(rows.shape == (PANEL_COUNT * gate.BATCH,)
              and (target is None or target.shape == rows.shape), "EXACT_AUX0_FORWARD_AXES")
    pieces = []
    for start in range(0, len(rows), gate.BATCH):
        part = slice(start, start + gate.BATCH)
        desired = None if target is None else torch.from_numpy(target[part])
        pieces.append(gate.forward(model, provider, rows[part], binding, counts, desired))
    return gate.cat(pieces)


def _scored(clean, clamp, initial, fitted, factory, truth):
    return {
        "natural": gate.stats(clean, truth),
        "clamped": gate.stats(clamp, truth),
        "UP_projection": gate.decomposition(clean, clamp, initial, fitted, factory, truth),
    }


def _verify_support(report, archived, *, arms=("natural", "clamped")):
    gate.need(set(report["panel"]) == set(archived["panel"]), "EXACT_AUX0_REPORT_PANEL_IDS")
    for name, score in [("pooled", report["pooled"]), *report["panel"].items()]:
        expected = archived["pooled"] if name == "pooled" else archived["panel"][name]
        gate.need(all(score[arm][key] == expected["natural"][key]
                      for arm in arms
                      for key in SUPPORT_KEYS), "EXACT_AUX0_REPORT_SUPPORT:" + name)


def _train_inputs(prepared):
    aux0, docs = prepared["aux0_plan"], prepared["docs"]
    counts = dict.fromkeys(("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
                            "provider_packet_gathers", "NN_forwards", "forward_rows"), 0)
    provider = gate.june._load_provider(aux0, counts)
    ref = prepared["payloads"]["train_truth"]
    all_train = gate.arrays(ref, docs["price_fact_task_contract"]["array_headers"], gate.TRUTH)
    indices = np.concatenate([np.arange(panel["start"], panel["stop"]) for panel in prepared["panels"]])
    truth = {name: array[indices] for name, array in all_train.items()}
    del all_train
    for i, axis in enumerate(prepared["panel_axes"]):
        part = slice(i * gate.BATCH, (i + 1) * gate.BATCH)
        gate.need(all(gate.BASE.digest(truth[key][part]) == axis[key + "_sha256"]
                      for key in gate.AXES), "EXACT_AUX0_TRAIN_PANEL_AXES")
    binding = docs["input_binding"]
    gate.june._qualify_provider(provider, truth["issue_ns"], truth["source_rows"], docs["normalization"], binding)
    return provider, truth, binding, counts


def _frozen_model(prepared):
    aux0, docs = prepared["aux0_plan"], prepared["docs"]
    seed = aux0["recipe"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = gate.price._build_price_model(aux0, docs, {}, torch.device("cpu"))
    model.eval()
    return model


def _verify_frozen_state(model, state_sha, rng):
    gate.need(gate.core.state_sha(model.state_dict()) == state_sha and torch.equal(torch.random.get_rng_state(), rng)
              and all(not module.training for module in model.modules())
              and all(p.grad is None for p in model.parameters()), "AUX0_CURSOR_FROZEN_STATE_AND_RNG")


def _verify_forward_budget(counts, forwards):
    gate.need(counts["NN_forwards"] == counts["provider_packet_gathers"] == forwards
              and counts["forward_rows"] == forwards * gate.BATCH
              and not torch.cuda.is_initialized(), "EXACT_AUX0_FROZEN_CPU_WORK")


def measure(prepared):
    """Run INITIAL and natural/INITIAL-gate readouts per cursor with no update."""
    aux0 = prepared["aux0_plan"]
    provider, truth, binding, counts = _train_inputs(prepared)
    model = _frozen_model(prepared)
    initial = prepared["initial"]
    source = torch.load(prepared["payloads"]["initial_checkpoint"]["path"], map_location="cpu", weights_only=True)
    gate.need(source["plan"] == initial["plan"] and source["model_contract"] == model.research_objective
              and source["forward_capture"]["factory"] == initial["factory"]
              and source["optimizer_updates"] == 0, "EXACT_AUX0_INITIAL_CAPSULE")
    initial_state_sha = initial["factory"]["factory_state"]["state"]
    gate.load_model_state(model, source["model_state"], initial_state_sha)
    del source
    factory = gate.projection(model)
    gate.need(all(np.count_nonzero(factory[key][0]) == 0 for key in (gate.UP, gate.NONZERO)),
              "ZERO_INITIAL_PRICE_WEIGHTS")

    source_rows = truth["source_rows"]
    rng = torch.random.get_rng_state().clone()
    baseline = _outputs(model, provider, source_rows, binding, counts)
    initial_stats = gate.stats(baseline, truth)
    gate.need(all(initial_stats[key] == prepared["archived_initial"][key] for key in SUPPORT_KEYS)
              and gate.core.state_sha(model.state_dict()) == initial_state_sha,
              "EXACT_AUX0_INITIAL_SUPPORT_AND_STATE")
    result = {}
    for pin in prepared["checkpoints"]:
        gate.restore_original(model, pin, prepared["aux0_plan_ref"], aux0)
        state_sha = gate.core.state_sha(model.state_dict())
        natural = _outputs(model, provider, source_rows, binding, counts)
        clamped = _outputs(model, provider, source_rows, binding, counts, baseline["session"])
        fitted = gate.projection(model)
        panel_reports = {}
        for i, panel in enumerate(prepared["panels"]):
            part = slice(i * gate.BATCH, (i + 1) * gate.BATCH)
            natural_panel, clamped_panel, baseline_panel, truth_panel = (
                {key: value[part] for key, value in arm.items()} for arm in (natural, clamped, baseline, truth)
            )
            panel_reports[str(panel["canonical_batch"])] = _scored(
                natural_panel, clamped_panel, baseline_panel, fitted, factory, truth_panel,
            )
        report = {"panel": panel_reports, "pooled": _scored(natural, clamped, baseline, fitted, factory, truth)}
        _verify_support(report, prepared["archived_final"])
        _verify_frozen_state(model, state_sha, rng)
        result[str(pin["cursor"])] = report
    _verify_forward_budget(counts, FORWARDS)
    return {
        "initial_train": initial_stats,
        "aux0_train_cursors": result,
        "archived_final_train": prepared["archived_final"],
        "archived_final_train_ref": prepared["train_evidence_ref"],
        "counts": counts,
        "updates": 0,
        "test_data_used": False,
    }



def measure_pre2025(prepared):
    """Run five natural forwards on the original pre-2025 scientific cursor."""
    (pin,) = prepared["checkpoints"]
    gate.need(pin["cursor"] == PRE2025_CURSOR and "initial" not in prepared
              and prepared["payloads"].get(f"cursor_{PRE2025_CURSOR}") == pin["checkpoint"]
              and set(prepared["payloads"]) == {"feature_archive", "train_truth", f"cursor_{PRE2025_CURSOR}"},
              "EXACT_AUX0_PRE2025_INPUTS")
    provider, truth, binding, counts = _train_inputs(prepared)
    model = _frozen_model(prepared)
    rng = torch.random.get_rng_state().clone()
    gate.restore_original(model, pin, prepared["aux0_plan_ref"], prepared["aux0_plan"])
    state_sha = gate.core.state_sha(model.state_dict())
    natural = _outputs(model, provider, truth["source_rows"], binding, counts)
    _verify_frozen_state(model, state_sha, rng)
    _verify_forward_budget(counts, PRE2025_FORWARDS)

    panel_reports = {}
    for i, panel in enumerate(prepared["panels"]):
        part = slice(i * gate.BATCH, (i + 1) * gate.BATCH)
        natural_panel, truth_panel = (
            {key: value[part] for key, value in arm.items()} for arm in (natural, truth)
        )
        panel_reports[str(panel["canonical_batch"])] = {"natural": gate.stats(natural_panel, truth_panel)}
    report = {"panel": panel_reports, "pooled": {"natural": gate.stats(natural, truth)}}
    _verify_support(report, prepared["archived_final"], arms=("natural",))

    supported = [item["natural"] for item in panel_reports.values() if item["natural"]["comparable_pairs"]]
    pairs = sum(item["comparable_pairs"] for item in supported)
    report["within_panel_comparable_pairs"] = pairs
    report["within_panel_pair_weighted_UP_AUC"] = (
        math.fsum(item["comparable_pairs"] * item["pair_weighted_UP_AUC"] for item in supported) / pairs
        if pairs else None
    )
    return {
        "cursor": PRE2025_CURSOR,
        "pre2025_train": report,
        "archived_final_train_ref": prepared["train_evidence_ref"],
        "counts": counts,
        "updates": 0,
        "test_data_used": False,
    }
