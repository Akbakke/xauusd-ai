"""Six signed CUDA B96 forwards from the frozen AUX0 price model."""

from time import perf_counter

import numpy as np

from gx1.audit import native_m5_full_direction_study_v1 as legacy
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as cuda_owner
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_readout_v1 import capture_up_input
from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, NONZERO, UP
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import price_panels
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS


PAYLOAD_KEYS = ("feature_archive", "train_truth", "june_aux0_prediction", "aux0_checkpoint")
INPUT_KEYS = ("gate_plan", "gate_result", "aux0_plan", "aux0_checkpoint_receipt", *PAYLOAD_KEYS)
BATCH = frozen.contract.BATCH_ROWS
FORWARDS = 6
CURSOR = 3694
PRICE_LOGITS = (UP, NONZERO)
MODEL_DOCUMENTS = (
    "normalization", "input_binding", "task_contract", "target_certificate", "fit_statistics",
    "direction_path_task_contract", "direction_path_fit_statistics",
    "price_fact_task_contract", "price_fact_fit_statistics",
)


def prepare(inputs):
    """Bind metadata before any checkpoint, model, feature array, or CUDA access."""
    frozen.need(set(inputs) == set(INPUT_KEYS), "CUDA_CAPTURE_INPUT_KEYS")
    gate_plan, gate_result, aux0, receipt = (frozen._read(inputs[key]) for key in INPUT_KEYS[:4])
    scope = gate_plan["inputs"]
    diagnosis = frozen._read(scope["diagnosis_plan"])
    june_plan = frozen._read(scope["june_plan"])
    june_result = frozen._read(scope["june_result"])
    panels = price_panels()
    frozen.need(
        gate_plan["panels"] == diagnosis["metadata"]["panels"] == panels
        and len(diagnosis["metadata"]["panel_axes"]) == len(panels) == FORWARDS - 1
        and all(inputs[key] == scope[key] for key in PAYLOAD_KEYS)
        and gate_result["plan"] == inputs["gate_plan"] and gate_result["test_data_used"] is False
        and gate_result["updates"] == 0,
        "CUDA_CAPTURE_BOUND_GATE_AND_PANELS",
    )
    aux_inputs = aux0["inputs"]
    snapshot = frozen._read(aux_inputs["feature_snapshot"])
    frozen.need(
        aux0["role"] == "scientific" and aux0["training_objective"] == {"auxiliary_loss_weight": 0.0}
        and aux_inputs["feature_archive"] == diagnosis["inputs"]["feature_archive"]
        == snapshot["archive"] == inputs["feature_archive"]
        and aux_inputs["feature_snapshot"] == diagnosis["inputs"]["feature_snapshot"]
        and snapshot["surfaces_metadata"]["source_binding"]["source_spec"]["cutoff_ns"] == frozen.contract.UPPER_NS
        and aux_inputs["price_fact_target_arrays"] == diagnosis["inputs"]["price_fact_target_arrays"] == inputs["train_truth"]
        and receipt["plan"] == inputs["aux0_plan"] and receipt["checkpoint"] == inputs["aux0_checkpoint"]
        and receipt["cursor"] == CURSOR and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
        and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10,
        "CUDA_CAPTURE_BOUND_AUX0_FULL10_METADATA",
    )
    restore_plan, _ = frozen._ablation_restore_inputs(june_plan, {})
    restore_inputs = restore_plan["inputs"]
    matched = june_result["matched_ablation"]
    auth = frozen._read(matched["checkpoint_authentication"])
    frozen.need(
        june_result["plan"] == scope["june_plan"] and june_result["complete"] is True
        and june_result["test_data_used"] is june_result["training_performed"] is False
        and june_result["rows"] == matched["rows"] == frozen.contract.REGISTERED_ROWS
        and matched["population_role"] == "DEV_JUNE2026" and matched["training_performed"] is False
        and matched["prediction"]["arrays"] == inputs["june_aux0_prediction"]
        and auth["checkpoint"] == restore_inputs["checkpoint"] == receipt["checkpoint"]
        and auth["original_plan"] == restore_inputs["parent_scientific_plan"] == receipt["plan"]
        and restore_inputs["checkpoint_receipt"] == inputs["aux0_checkpoint_receipt"]
        and auth["cursor"] == CURSOR and auth["full10_proof"] == receipt["proof"]
        and auth["model_state_strict_restored"] is True,
        "CUDA_CAPTURE_BOUND_ARCHIVED_JUNE_PREDICTION",
    )
    return {
        "aux0": aux0,
        "receipt": receipt,
        "docs": {key: frozen._read(aux_inputs[key]) for key in MODEL_DOCUMENTS},
        "restore_plan": restore_plan,
        "panel_axes": diagnosis["metadata"]["panel_axes"],
        "june_headers": matched["prediction"]["array_headers"],
    }


def _axes(inputs, prepared):
    task = prepared["docs"]["price_fact_task_contract"]
    train = decode_selected(inputs["train_truth"], task["array_headers"], AXES)
    frozen.need(
        task["fit_cutoff_ns"] == frozen.contract.TRAIN_UPPER_NS
        and all(train[key].shape == (task["rows"],) and train[key].dtype == np.int64
                and np.all(np.diff(train[key]) > 0)
                and frozen.digest(train[key]) == task[key + "_sha256"] for key in AXES)
        and train["issue_ns"][-1] < task["fit_cutoff_ns"],
        "CUDA_CAPTURE_TRAIN_AXIS",
    )
    train_parts = []
    for panel, reference in zip(price_panels(), prepared["panel_axes"], strict=True):
        part = {key: column[panel["start"]:panel["stop"]] for key, column in train.items()}
        frozen.need(
            reference["panel"] == panel and all(len(part[key]) == BATCH
                and frozen.digest(part[key]) == reference[key + "_sha256"] for key in AXES),
            "CUDA_CAPTURE_TRAIN_PANEL_AXIS",
        )
        train_parts.append(part)

    original = decode_selected(inputs["june_aux0_prediction"], prepared["june_headers"], (*AXES, *PRICE_LOGITS))
    rows = frozen.contract.REGISTERED_ROWS
    frozen.need(
        all(original[key].shape == (rows,) and original[key].dtype == np.int64
            and np.all(np.diff(original[key]) > 0) for key in AXES)
        and frozen.contract.LOWER_NS <= original["issue_ns"][0]
        and original["issue_ns"][-1] < frozen.contract.UPPER_NS
        and all(original[key].shape == (rows, len(PRICE_FACT_HORIZONS))
                and original[key].dtype == np.float32 and np.isfinite(original[key]).all() for key in PRICE_LOGITS),
        "CUDA_CAPTURE_JUNE_PREDICTION_AXIS",
    )
    june = {key: values[:BATCH].copy() for key, values in original.items()}
    axes = {key: np.concatenate([*(part[key] for part in train_parts), june[key]]) for key in AXES}
    return axes, june


def _restored_model(inputs, prepared, runtime):
    import torch

    aux0, restore_plan, receipt = (prepared[key] for key in ("aux0", "restore_plan", "receipt"))
    result = frozen._read(restore_plan["inputs"]["parent_scientific_result"])
    frozen.need(result["plan"] == inputs["aux0_plan"]
                and result["checkpoints"]["FINAL003694"]["receipt_document"] == receipt,
                "CUDA_CAPTURE_AUTHENTIC_SCI_RESULT")
    restore_docs = {
        **prepared["docs"], "parent_scientific_plan": aux0, "parent_scientific_result": result,
        "checkpoint_receipt": receipt,
    }
    restore_plan = {**restore_plan, "metadata": {**restore_plan["metadata"], "runtime": runtime}}
    device_runtime = cuda_owner.future_cuda_seed_and_runtime(restore_plan)
    model = price._build_price_model(aux0, prepared["docs"], {}, torch.device(device_runtime["device"]))
    cuda_owner.require_checkpoint_parent_stopped(receipt["parent_process"])
    path = inputs["aux0_checkpoint"]["path"]
    frozen.need(frozen.ref(path) == inputs["aux0_checkpoint"], "CUDA_CAPTURE_CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    frozen.need(frozen.ref(path) == inputs["aux0_checkpoint"], "CUDA_CAPTURE_CHECKPOINT_AFTER_SHA")
    proof = frozen._price_fact_dev_restore(model, checkpoint, restore_plan, restore_docs)
    return model.eval(), device_runtime, proof


def capture(inputs, *, runtime):
    """Run the six exact packets after signed admission; return evidence and F32 hidden rows."""
    import torch

    started = perf_counter()
    frozen.need(not torch.cuda.is_initialized(), "CUDA_CAPTURE_NO_EARLY_CONTEXT")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs)
    axes, june = _axes(inputs, prepared)
    aux0, docs, receipt = (prepared[key] for key in ("aux0", "docs", "receipt"))
    counts = dict.fromkeys(("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
                            "provider_packet_gathers", "NN_forwards", "forward_rows"), 0)
    provider = frozen._load_provider(aux0, counts)
    binding = docs["input_binding"]
    axis_proof = frozen._qualify_provider(provider, axes["issue_ns"], axes["source_rows"], docs["normalization"], binding)
    hydrated = perf_counter()
    model, device_runtime, restore_proof = _restored_model(inputs, prepared, runtime)
    device = torch.device(device_runtime["device"])
    torch.cuda.synchronize(device)
    before = legacy.cuda_state(model)
    frozen.need(before["state"] == receipt["proof"]["model_state"] and before["grad_none"]
                and not any(before["modes"].values())
                and all(p.dtype == torch.float32 and p.device == device for p in model.parameters()),
                "CUDA_CAPTURE_FROZEN_EVAL_MODEL")
    ready = perf_counter()
    width = model.research_objective["d_model"]
    hidden = np.empty((FORWARDS * BATCH, width), dtype=np.float32)
    forwards = []
    context = {"provider": provider, "input_binding": binding, "target": {"source_rows": axes["source_rows"]}}
    with torch.inference_mode():
        for i in range(FORWARDS):
            take = np.arange(i * BATCH, (i + 1) * BATCH)
            torch.cuda.synchronize(device)
            began = perf_counter()
            with capture_up_input(model, BATCH, verify_backbone=True) as trace:
                output = price._price_forward(model, context, take, counts)
            torch.cuda.synchronize(device)
            forward_done = perf_counter()
            values = trace["hidden"].cpu().numpy()
            frozen.need(values.shape == (BATCH, width) and values.dtype == np.float32
                        and np.isfinite(values).all(), "CUDA_CAPTURE_FINITE_UP_INPUT")
            hidden[take] = values
            forwards.append({
                "first_issue_ns": int(axes["issue_ns"][take[0]]),
                "last_issue_ns": int(axes["issue_ns"][take[-1]]),
                "synchronized_forward_seconds": forward_done - began,
                "hidden_copy_and_check_seconds": perf_counter() - forward_done,
            })

        replay = {key: output[key].cpu().numpy() for key in PRICE_LOGITS}
    drift = {key: float(np.abs(replay[key] - june[key]).max()) for key in PRICE_LOGITS}
    june_exact = all(np.array_equal(replay[key].view(np.uint32), june[key].view(np.uint32)) for key in PRICE_LOGITS)
    frozen.need(june_exact, f"CUDA_CAPTURE_EXACT_ARCHIVED_JUNE_LOGITS {drift}")
    peak_reserved = torch.cuda.max_memory_reserved(device)
    frozen.need(counts["NN_forwards"] == counts["provider_packet_gathers"] == FORWARDS
                and counts["forward_rows"] == FORWARDS * BATCH
                and peak_reserved <= cuda_owner.LARGER_VRAM_MAX and legacy.cuda_state(model) == before,
                "CUDA_CAPTURE_EXACT_BUDGET_AND_FROZEN_STATE")
    return {
        "cursor": CURSOR,
        "counts": counts,
        "train_panels": price_panels(),
        "june_capture": "first B96 of archived June DEV prediction axis",
        "axis_proof": {key: axis_proof[key] for key in (
            "input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256",
        )},
        "restore_proof": restore_proof,
        "frozen_state": before,
        "exact_backbone_and_up_input_bytes": True,
        "exact_archived_june_cuda_logits": june_exact,
        "GPU_vs_archived_GPU_max_abs_logits": drift,
        "cuda_runtime": device_runtime,
        "cuda_initialized": True,
        "cuda_peak_reserved_bytes": peak_reserved,
        "updates": 0,
        "optimizer_constructions": 0,
        "fit_calls": 0,
        "test_data_used": False,
        "june_outcome_arrays_decoded": 0,
        "train_target_archive_members_decoded": list(AXES),
        "input_prepare_seconds": hydrated - started,
        "restore_and_device_setup_seconds": ready - hydrated,
        "packets": forwards,
    }, {**axes, "hidden": hidden}
