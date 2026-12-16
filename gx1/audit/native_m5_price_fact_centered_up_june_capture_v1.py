"""Capture the centered-UP scientific FINAL on the registered June axes without outcomes."""

from pathlib import Path
from time import perf_counter

import numpy as np

from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_v1 as cuda_capture
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_cuda_capture_v1 import (
    AXES, BATCH, CURSOR, MODEL_DOCUMENTS, cuda_owner, frozen, legacy,
)
from gx1.contracts import native_m5_price_fact_execution_v1 as execution


PAYLOAD_KEYS = ("feature_archive", "checkpoint", "june_axis")
INPUT_KEYS = (
    "scientific_plan", "scientific_result", "scientific_terminal", "checkpoint_receipt",
    "reference_june_result", *PAYLOAD_KEYS,
)
COUNT_KEYS = (
    "context_loads", "feature_archive_decodes", "feature_arrays_decoded",
    "provider_packet_gathers", "NN_forwards", "forward_rows",
)
ROWS = frozen.contract.REGISTERED_ROWS
FORWARDS, TAIL = 63, 72
QUIET_FIELDS = ("direction_path_activity_logit", "direction_path_quiet_up_logit")
AXIS_SHA = {
    "issue_ns": "971cf3ba532419a0ac5e5d7161c9b7dcebef8a293ec859c52e2b799f2df83f69",
    "source_rows": "db20dd2b54a70f34583330654d32b2944d4a38f10c310992ab6329d1c37e82d7",
}


def prepare(inputs):
    """Authenticate small metadata only; strict restore reads the large SCI result once."""
    frozen.need(set(inputs) == set(INPUT_KEYS), "CENTERED_JUNE_INPUT_ROLES")
    for binding in inputs.values():
        frozen._typed(binding)
    candidate, terminal, receipt, reference = (
        frozen._read(inputs[key]) for key in (
            "scientific_plan", "scientific_terminal", "checkpoint_receipt", "reference_june_result",
        )
    )
    scientific_inputs = candidate["inputs"]
    snapshot = frozen._read(scientific_inputs["feature_snapshot"])
    output_root = Path(candidate["output_root"])
    frozen.need(
        execution.is_centered_up_scientific(candidate) and execution.training_auxiliary_loss_weight(candidate) == 0.0
        and all(candidate[key] is False for key in ("TEST_authorized", "TEST_read_allowed", "M1_used", "GC_used"))
        and terminal["status"] == "COMPLETE" and type(terminal["exit_code"]) is int and terminal["exit_code"] == 0
        and terminal["source_unchanged"] is True and terminal["test_data_used"] is False
        and terminal["plan"] == receipt["plan"] == inputs["scientific_plan"]
        and terminal["result"] == inputs["scientific_result"]
        and Path(inputs["scientific_result"]["path"]) == output_root / "RESULT.json"
        and receipt["checkpoint"] == inputs["checkpoint"]
        and Path(inputs["checkpoint"]["path"]) == output_root / "FINAL003694.pt"
        and Path(inputs["checkpoint_receipt"]["path"]) == output_root / "FINAL003694_RECEIPT.json"
        and receipt["cursor"] == CURSOR and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
        and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10
        and scientific_inputs["feature_archive"] == snapshot["archive"] == inputs["feature_archive"]
        and snapshot["surfaces_metadata"]["source_binding"]["source_spec"]["cutoff_ns"] == frozen.contract.UPPER_NS,
        "CENTERED_JUNE_EXACT_FINAL_AND_FEATURE_VINTAGE",
    )
    matched = reference["matched_ablation"]
    prediction = matched["prediction"]
    headers = prediction["array_headers"]
    prototype = price._factory_outputs(candidate["metadata"]["model_contract"])
    expected = {key: ([ROWS, *value.shape], value.dtype.str) for key, value in prototype.items()}
    expected.update({key: ([ROWS], np.dtype(np.int64).str) for key in AXES})
    frozen.need(
        Path(reference["plan"]["path"]).name == frozen.contract.MATCHED_NAME + "_PLAN.json"
        and reference["complete"] is True and reference["test_data_used"] is reference["training_performed"] is False
        and matched["population_role"] == "DEV_JUNE2026" and matched["training_performed"] is False
        and matched["June_is_reused_development"] is True and reference["rows"] == matched["rows"] == ROWS
        and prediction["arrays"] == inputs["june_axis"]
        and len(expected) == 16 and set(headers) == set(expected) and set(QUIET_FIELDS) <= set(prototype)
        and all((headers[key]["shape"], headers[key]["dtype"]) == spec for key, spec in expected.items())
        and all(headers[key]["sha256"] == AXIS_SHA[key] for key in AXES),
        "CENTERED_JUNE_EXACT_SCI005_AXIS_AND_PREDICTION_HEADERS",
    )
    return {
        "aux0": candidate, "receipt": receipt, "headers": headers,
        "docs": {key: frozen._read(scientific_inputs[key]) for key in MODEL_DOCUMENTS},
        "restore_plan": {
            "recipe": candidate["recipe"], "metadata": {},
            "inputs": {
                "parent_scientific_plan": inputs["scientific_plan"],
                "parent_scientific_result": inputs["scientific_result"],
                "checkpoint": inputs["checkpoint"], "initial_result": scientific_inputs["initial_result"],
            },
        },
    }


def _read_axes(inputs, headers):
    axes = decode_selected(inputs["june_axis"], headers, AXES)
    issue = axes["issue_ns"]
    frozen.need(
        all(axes[key].dtype == np.int64 and axes[key].shape == (ROWS,)
            and np.all(np.diff(axes[key]) > 0) and frozen.digest(axes[key]) == headers[key]["sha256"]
            for key in AXES)
        and frozen.contract.LOWER_NS <= issue[0] and issue[-1] < frozen.contract.UPPER_NS
        and axes["source_rows"][0] >= 0,
        "CENTERED_JUNE_EXACT_FROZEN_ISSUE_AND_SOURCE_CLOCK",
    )
    return axes


def _capture_outputs(model, provider, binding, counts, device, axes, headers):
    import torch

    outputs = {
        key: np.empty(header["shape"], dtype=header["dtype"])
        for key, header in headers.items() if key not in AXES
    }
    context = {"provider": provider, "input_binding": binding, "target": {"source_rows": axes["source_rows"]}}
    with torch.inference_mode():
        for left in range(0, ROWS, BATCH):
            stop = min(left + BATCH, ROWS)
            out = price._price_forward(model, context, np.arange(left, stop, dtype=np.int64), counts)
            frozen.need(set(out) == set(outputs), "CENTERED_JUNE_EXACT_FOURTEEN_FORWARD_FIELDS")
            for key, column in outputs.items():
                tensor = out[key]
                frozen.need(isinstance(tensor, torch.Tensor) and tensor.device == device,
                            "CENTERED_JUNE_FORWARD_DEVICE:" + key)
                value = tensor.cpu().numpy()
                frozen.need(value.shape == (stop - left, *column.shape[1:]) and value.dtype == column.dtype
                            and np.isfinite(value).all(), "CENTERED_JUNE_FORWARD_HEADER_OR_VALUE:" + key)
                column[left:stop] = value
    return {**axes, **outputs}


def capture(inputs, *, runtime):
    """Restore and capture all predictions once after caller admission."""
    import torch

    start = perf_counter()
    frozen.need(not torch.cuda.is_initialized(), "CENTERED_JUNE_NO_EARLY_CUDA_CONTEXT")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs)
    axes = _read_axes(inputs, prepared["headers"])
    docs = prepared["docs"]
    binding = docs["input_binding"]
    counts = dict.fromkeys(COUNT_KEYS, 0)
    provider = frozen._load_provider(prepared["aux0"], counts)
    qualified = frozen._qualify_provider(provider, axes["issue_ns"], axes["source_rows"], docs["normalization"], binding)
    hydrated = perf_counter()
    restore_inputs = {"aux0_plan": inputs["scientific_plan"], "aux0_checkpoint": inputs["checkpoint"]}
    model, device_runtime, restore_proof = cuda_capture._restored_model(restore_inputs, prepared, runtime)
    device = torch.device(device_runtime["device"])
    torch.cuda.synchronize(device)
    state = legacy.cuda_state(model)
    frozen.need(state["state"] == prepared["receipt"]["proof"]["model_state"] and state["grad_none"]
                and not any(state["modes"].values())
                and all(param.dtype == torch.float32 and param.device == device for param in model.parameters()),
                "CENTERED_JUNE_EXACT_FROZEN_EVAL_MODEL")
    ready = perf_counter()
    arrays = _capture_outputs(model, provider, binding, counts, device, axes, prepared["headers"])
    torch.cuda.synchronize(device)
    forward_done = perf_counter()
    peak = torch.cuda.max_memory_reserved(device)
    frozen.need(counts["context_loads"] == counts["feature_archive_decodes"] == 1
                and counts["feature_arrays_decoded"] == 27 and len(arrays) == 16
                and counts["NN_forwards"] == counts["provider_packet_gathers"] == FORWARDS
                and counts["forward_rows"] == ROWS == (FORWARDS - 1) * BATCH + TAIL
                and 0 < peak <= cuda_owner.LARGER_VRAM_MAX and legacy.cuda_state(model) == state,
                "CENTERED_JUNE_EXACT_BUDGET_AND_FROZEN_STATE")
    for array in arrays.values():
        array.flags.writeable = False
    return {
        "cursor": CURSOR, "rows": ROWS, "forwards": FORWARDS, "batch_rows": BATCH, "tail_rows": TAIL,
        "counts": counts, "cuda_runtime": device_runtime, "cuda_peak_reserved_bytes": peak,
        "axis_proof": {key: qualified[key] for key in (
            "input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256",
        )},
        "restore_proof": restore_proof, "frozen_state": state, "frozen_state_preserved": True,
        "prediction_array_count": len(arrays), "QUIET_logits_captured": True, "quiet_head_fields": list(QUIET_FIELDS),
        "input_prepare_seconds": hydrated - start, "restore_and_device_setup_seconds": ready - hydrated,
        "capture_seconds": forward_done - ready,
        "updates": 0, "optimizer_constructions": 0, "fit_calls": 0, "score_calls": 0,
        "target_arrays_decoded": 0, "june_outcome_arrays_decoded": 0, "test_data_used": False,
    }, arrays
