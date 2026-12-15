"""Capture the original AUX0 UP-head input on six frozen native B96 packets."""

from time import perf_counter

import numpy as np

from gx1.audit import native_m5_price_fact_aux0_cursor_measure_v1 as cursor
from gx1.audit import native_m5_price_fact_session_gate_v1 as gate
from gx1.audit.native_m5_price_fact_frozen_side_readout_v1 import capture_up_input
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS


PAYLOAD_KEYS = ("feature_archive", "train_truth", "june_aux0_prediction", "aux0_checkpoint")
INPUT_KEYS = ("gate_plan", "gate_result", "aux0_plan", "aux0_checkpoint_receipt", *PAYLOAD_KEYS)
CURSOR = 3694
PRICE_LOGITS = (gate.UP, gate.NONZERO)


def prepare(inputs):
    """Authenticate the frozen inputs without opening any binary payload or building a model."""
    gate.need(set(inputs) == set(INPUT_KEYS), "EXACT_AUX0_CAPTURE_INPUTS")
    parent = gate.read(inputs["gate_plan"])
    earlier = gate.read(inputs["gate_result"])
    aux0 = gate.read(inputs["aux0_plan"])
    receipt = gate.read(inputs["aux0_checkpoint_receipt"])
    scope = parent["inputs"]
    diagnosis = gate.read(scope["diagnosis_plan"])
    june = gate.read(scope["june_result"])
    panels = gate.panels.price_panels()
    gate.need(
        parent["name"] == gate.NAME and parent["panels"] == diagnosis["metadata"]["panels"] == panels
        and len(panels) == len(diagnosis["metadata"]["panel_axes"]) == cursor.PANEL_COUNT
        and all(inputs[key] == scope[key] for key in PAYLOAD_KEYS)
        and earlier["plan"] == inputs["gate_plan"] and earlier["test_data_used"] is False
        and earlier["updates"] == 0,
        "EXACT_CAPTURE_GATE_AND_PANELS",
    )
    aux_inputs = aux0["inputs"]
    gate.need(
        aux0["role"] == "scientific" and aux0["training_objective"] == {"auxiliary_loss_weight": 0.0}
        and aux_inputs["feature_archive"] == diagnosis["inputs"]["feature_archive"] == inputs["feature_archive"]
        and aux_inputs["feature_snapshot"] == diagnosis["inputs"]["feature_snapshot"]
        and aux_inputs["price_fact_target_arrays"] == diagnosis["inputs"]["price_fact_target_arrays"] == inputs["train_truth"]
        and receipt["plan"] == inputs["aux0_plan"] and receipt["checkpoint"] == inputs["aux0_checkpoint"]
        and receipt["cursor"] == CURSOR and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
        and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == gate.june.FULL10,
        "EXACT_CAPTURE_AUX0_FULL10_METADATA",
    )
    snapshot = gate.read(aux_inputs["feature_snapshot"])
    source_spec = snapshot["surfaces_metadata"]["source_binding"]["source_spec"]
    gate.need(snapshot["archive"] == inputs["feature_archive"]
              and source_spec["cutoff_ns"] == gate.june.contract.UPPER_NS, "EXACT_PRETEST_FEATURE_SNAPSHOT")
    matched = june["matched_ablation"]
    auth = gate.read(matched["checkpoint_authentication"])
    gate.need(
        june["plan"] == scope["june_plan"] and june["complete"] is True
        and june["test_data_used"] is june["training_performed"] is False
        and june["rows"] == matched["rows"] == gate.june.contract.REGISTERED_ROWS
        and matched["population_role"] == "DEV_JUNE2026" and matched["June_is_reused_development"] is True
        and matched["training_performed"] is False and matched["prediction"]["arrays"] == inputs["june_aux0_prediction"]
        and auth["checkpoint"] == receipt["checkpoint"] and auth["original_plan"] == receipt["plan"]
        and auth["cursor"] == CURSOR and auth["full10_proof"] == receipt["proof"]
        and auth["model_state_strict_restored"] is True,
        "EXACT_AUX0_ARCHIVED_JUNE_PREDICTION",
    )
    docs = {key: gate.read(aux_inputs[key]) for key in cursor.MODEL_DOCUMENTS}
    return aux0, docs, receipt, diagnosis["metadata"]["panel_axes"], matched["prediction"]["array_headers"], earlier


def _axes(inputs, docs, panel_axes, june_headers):
    task = docs["price_fact_task_contract"]
    train = gate.arrays(inputs["train_truth"], task["array_headers"], gate.AXES)
    gate.need(
        task["fit_cutoff_ns"] == gate.june.contract.TRAIN_UPPER_NS
        and all(train[key].shape == (task["rows"],) and train[key].dtype == np.int64
                and np.all(np.diff(train[key]) > 0)
                and gate.BASE.digest(train[key]) == task[key + "_sha256"] for key in gate.AXES)
        and train["issue_ns"][-1] < task["fit_cutoff_ns"],
        "EXACT_CAPTURE_TRAIN_AXIS",
    )
    train_parts = []
    for panel, reference in zip(gate.panels.price_panels(), panel_axes, strict=True):
        part = {key: column[panel["start"]:panel["stop"]] for key, column in train.items()}
        gate.need(
            reference["panel"] == panel and all(len(part[key]) == gate.BATCH
                and gate.BASE.digest(part[key]) == reference[key + "_sha256"] for key in gate.AXES),
            "EXACT_CAPTURE_TRAIN_PANEL_AXIS",
        )
        train_parts.append(part)

    original = gate.arrays(inputs["june_aux0_prediction"], june_headers, (*gate.AXES, *PRICE_LOGITS))
    n = gate.june.contract.REGISTERED_ROWS
    gate.need(
        all(original[key].shape == (n,) and original[key].dtype == np.int64
            and np.all(np.diff(original[key]) > 0) for key in gate.AXES)
        and gate.june.contract.LOWER_NS <= original["issue_ns"][0]
        and original["issue_ns"][-1] < gate.june.contract.UPPER_NS
        and all(original[key].shape == (n, len(PRICE_FACT_HORIZONS))
                and original[key].dtype == np.float32 and np.isfinite(original[key]).all() for key in PRICE_LOGITS),
        "EXACT_CAPTURE_JUNE_PREDICTION_AXIS",
    )
    june_packet = {key: values[:gate.BATCH] for key, values in original.items()}
    axes = gate.cat([*train_parts, {key: june_packet[key] for key in gate.AXES}])
    return axes, june_packet


def _checkpoint_state(model):
    persistent = model.state_dict()
    outside = {key: value for key, value in model.named_buffers() if key not in persistent}
    return {
        "model_state": gate.core.state_sha(persistent),
        "nonpersistent_buffers": gate.core.state_sha(outside),
        "RNG": gate.core.state_sha(gate.core.training_rng()),
        "evaluation_mode": all(not module.training for module in model.modules()),
        "gradients_absent": all(param.grad is None for param in model.parameters()),
    }


def capture(inputs):
    """Return measured CPU evidence and axes/hidden arrays. The caller owns admission and publication."""
    started = perf_counter()
    torch = gate.torch
    gate.need(not torch.cuda.is_initialized() and torch.cuda.device_count() == 0, "EXACT_CAPTURE_CPU_ONLY")
    aux0, docs, receipt, panel_axes, june_headers, earlier = prepare(inputs)
    axes, june = _axes(inputs, docs, panel_axes, june_headers)
    counts = dict.fromkeys(("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
                            "provider_packet_gathers", "NN_forwards", "forward_rows"), 0)
    provider = gate.june._load_provider(aux0, counts)
    binding = docs["input_binding"]
    axis_proof = gate.june._qualify_provider(
        provider, axes["issue_ns"], axes["source_rows"], docs["normalization"], binding,
    )
    hydrated = perf_counter()
    model = cursor._frozen_model({"aux0_plan": aux0, "docs": docs})
    gate.need(gate.BASE.ref(inputs["aux0_checkpoint"]["path"]) == inputs["aux0_checkpoint"],
              "EXACT_CAPTURE_CHECKPOINT_BYTES")
    pin = {"cursor": CURSOR, "checkpoint": inputs["aux0_checkpoint"], "receipt": inputs["aux0_checkpoint_receipt"]}
    gate.restore_original(model, pin, inputs["aux0_plan"], aux0)
    before = _checkpoint_state(model)
    gate.need(before["model_state"] == receipt["proof"]["model_state"]
              and before["evaluation_mode"] and before["gradients_absent"], "EXACT_CAPTURE_FROZEN_MODEL")
    ready = perf_counter()
    width = model.research_objective["d_model"]
    forward_count = cursor.PANEL_COUNT + 1
    hidden = np.empty((forward_count * gate.BATCH, width), dtype=np.float32)
    forwards = []
    for i in range(forward_count):
        started_forward = perf_counter()
        packet = slice(i * gate.BATCH, (i + 1) * gate.BATCH)
        with capture_up_input(model, gate.BATCH, verify_backbone=True) as trace:
            replayed = gate.forward(model, provider, axes["source_rows"][packet], binding, counts)
        values = trace["hidden"].numpy()
        gate.need(values.shape == (gate.BATCH, width) and values.dtype == np.float32
                  and np.isfinite(values).all(), "EXACT_CAPTURE_FINITE_UP_INPUT")
        hidden[packet] = values
        forwards.append({
            "first_issue_ns": int(axes["issue_ns"][packet][0]),
            "last_issue_ns": int(axes["issue_ns"][packet][-1]),
            "session_mass": float(replayed["session"].mean()),
            "forward_seconds": perf_counter() - started_forward,
        })

    limits = earlier["measured"]["CPU_vs_archived_GPU_max_abs_logits"]
    drift = {key: float(np.abs(replayed[key] - june[key]).max()) for key in PRICE_LOGITS}
    gate.need(set(limits) == set(PRICE_LOGITS) and all(
        np.isfinite(limits[key]) and 0 <= drift[key] <= limits[key] for key in PRICE_LOGITS
    ), "CAPTURE_CUDA_JUNE_LOGIT_DRIFT")
    cursor._verify_forward_budget(counts, forward_count)
    gate.need(_checkpoint_state(model) == before and not torch.cuda.is_initialized(),
              "EXACT_CAPTURE_FROZEN_STATE_RNG_MODES")
    return {
        "cursor": CURSOR,
        "train_panels": gate.panels.price_panels(),
        "june_capture": "first B96 of archived June DEV prediction axis",
        "counts": counts,
        "axis_proof": {key: axis_proof[key] for key in ("input_ready_all", "causal_windows",
                                                       "issue_ns_sha256", "source_rows_sha256")},
        "frozen_state": before,
        "exact_backbone_and_up_input_bytes": True,
        "CPU_vs_archived_GPU_max_abs_logits": drift,
        "archived_whole_june_max_abs_logits": limits,
        "updates": 0,
        "optimizer_constructions": 0,
        "fit_calls": 0,
        "cuda_initialized": False,
        "test_data_used": False,
        "june_outcome_arrays_decoded": 0,
        "train_target_archive_members_decoded": list(gate.AXES),
        "input_prepare_seconds": hydrated - started,
        "restore_seconds": ready - hydrated,
        "torch_threads": torch.get_num_threads(),
        "packets": forwards,
    }, {**axes, "hidden": hidden}
