"""Signed CUDA capture of UP-head inputs from the frozen AUX0 price model."""

from math import fsum
from statistics import median
from time import perf_counter

import numpy as np

from gx1.audit import native_m5_full_direction_study_v1 as legacy
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as cuda_owner
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_readout_v1 import capture_up_input
from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, NONZERO, UP
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import PRICE_TRAIN_ROWS, price_panels
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS


PAYLOAD_KEYS = ("feature_archive", "train_truth", "june_aux0_prediction", "aux0_checkpoint")
INPUT_KEYS = ("gate_plan", "gate_result", "aux0_plan", "aux0_checkpoint_receipt", *PAYLOAD_KEYS)
BATCH = frozen.contract.BATCH_ROWS
FORWARDS = 6
FULL_COHORT_ROWS = {"train": PRICE_TRAIN_ROWS, "june": frozen.contract.REGISTERED_ROWS}
FULL_FORWARDS = sum((rows + BATCH - 1) // BATCH for rows in FULL_COHORT_ROWS.values())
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


def _axes(inputs, prepared, *, full=False):
    task = prepared["docs"]["price_fact_task_contract"]
    train = decode_selected(inputs["train_truth"], task["array_headers"], AXES)
    frozen.need(
        task["rows"] == PRICE_TRAIN_ROWS and task["fit_cutoff_ns"] == frozen.contract.TRAIN_UPPER_NS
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
    frozen.need(all(train[key][-1] < original[key][0] for key in AXES), "CUDA_CAPTURE_DISJOINT_TRAIN_AND_JUNE")
    if full:
        return train, original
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


def _capture_cohort(model, provider, binding, counts, device, axes, archived_june):
    import torch

    issue_ns, source_rows = (axes[key] for key in AXES)
    width = model.research_objective["d_model"]
    hidden = np.empty((len(issue_ns), width), dtype=np.float32)
    timings = {"synchronized_forward_seconds": [], "hidden_copy_and_check_seconds": []}
    june_rows = len(archived_june["issue_ns"]) if archived_june is not None else 0
    june_start = len(issue_ns) - june_rows
    frozen.need(june_start >= 0 and (not june_rows or june_start % BATCH == 0
                and all(np.array_equal(axes[key][june_start:], archived_june[key]) for key in AXES)),
                "CUDA_CAPTURE_EXACT_JUNE_PACKET_ALIGNMENT")
    checked_rows = 0
    context = {"provider": provider, "input_binding": binding, "target": {"source_rows": source_rows}}
    with torch.inference_mode():
        for left in range(0, len(issue_ns), BATCH):
            stop = min(left + BATCH, len(issue_ns))
            take = np.arange(left, stop, dtype=np.int64)
            torch.cuda.synchronize(device)
            began = perf_counter()
            with capture_up_input(model, len(take), verify_backbone=True) as trace:
                output = price._price_forward(model, context, take, counts)
            torch.cuda.synchronize(device)
            forward_done = perf_counter()
            values = trace["hidden"].cpu().numpy()
            frozen.need(values.shape == (len(take), width) and values.dtype == np.float32
                        and np.isfinite(values).all(), "CUDA_CAPTURE_FINITE_UP_INPUT")
            hidden[left:stop] = values
            timings["synchronized_forward_seconds"].append(forward_done - began)
            timings["hidden_copy_and_check_seconds"].append(perf_counter() - forward_done)

            if left >= june_start:
                june_slice = slice(left - june_start, stop - june_start)
                for key in PRICE_LOGITS:
                    replay = output[key].cpu().numpy()
                    original = archived_june[key][june_slice]
                    if not np.array_equal(replay.view(np.uint32), original.view(np.uint32)):
                        drift = float(np.abs(replay - original).max())
                        raise RuntimeError(f"CUDA_CAPTURE_ARCHIVED_JUNE_LOGIT_DRIFT:{key}:{left-june_start}:{drift}")
                checked_rows += len(take)
            del output, trace
    frozen.need(checked_rows == june_rows, "CUDA_CAPTURE_ALL_JUNE_LOGITS_CHECKED")
    return {**axes, "hidden": hidden}, timings, checked_rows


def _timing_summary(samples):
    return {
        "total": fsum(samples),
        "min": min(samples),
        "median": median(samples),
        "max": max(samples),
        "first_packet": samples[0],
        "tail_packet": samples[-1],
    }


def _capture(inputs, runtime, *, full):
    import torch

    started = perf_counter()
    frozen.need(not torch.cuda.is_initialized(), "CUDA_CAPTURE_NO_EARLY_CONTEXT")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs)
    axes, june = _axes(inputs, prepared, full=full)
    # Check the archived June logits first so a numerical mismatch is caught before the longer TRAIN pass.
    cohorts = {"june": {key: june[key] for key in AXES}, "train": axes} if full else {"witness": axes}
    if full:
        frozen.need({key: len(value["issue_ns"]) for key, value in cohorts.items()} == FULL_COHORT_ROWS,
                    "CUDA_CAPTURE_EXACT_FULL_COHORT_ROWS")
    aux0, docs, receipt = (prepared[key] for key in ("aux0", "docs", "receipt"))
    counts = dict.fromkeys(("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
                            "provider_packet_gathers", "NN_forwards", "forward_rows"), 0)
    provider = frozen._load_provider(aux0, counts)
    binding = docs["input_binding"]
    axis_proofs = {}
    for name, cohort in cohorts.items():
        axis_proof = frozen._qualify_provider(
            provider, cohort["issue_ns"], cohort["source_rows"], docs["normalization"], binding,
        )
        axis_proofs[name] = {key: axis_proof[key] for key in (
            "input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256",
        )}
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

    outputs, cohort_reports = {}, {}
    checked_rows = 0
    for name, cohort in cohorts.items():
        batch_start = counts["NN_forwards"]
        outputs[name], timings, checked = _capture_cohort(
            model, provider, binding, counts, device, cohort, None if name == "train" else june,
        )
        checked_rows += checked
        rows = len(cohort["issue_ns"])
        forwards = counts["NN_forwards"] - batch_start
        frozen.need(forwards == (rows + BATCH - 1) // BATCH, "CUDA_CAPTURE_EXACT_COHORT_FORWARD_COUNT")
        if full:
            cohort_reports[name] = {
                "rows": rows,
                "forwards": forwards,
                "tail_rows": (rows - 1) % BATCH + 1,
                **{key + "_sha256": axis_proofs[name][key + "_sha256"] for key in AXES},
                "timings": {key: _timing_summary(samples) for key, samples in timings.items()},
            }

    expected_forwards = FULL_FORWARDS if full else FORWARDS
    expected_rows = sum(FULL_COHORT_ROWS.values()) if full else FORWARDS * BATCH
    expected_june_rows = FULL_COHORT_ROWS["june"] if full else BATCH
    peak_reserved = torch.cuda.max_memory_reserved(device)
    frozen.need(counts["NN_forwards"] == counts["provider_packet_gathers"] == expected_forwards
                and counts["forward_rows"] == expected_rows and checked_rows == expected_june_rows
                and peak_reserved <= cuda_owner.LARGER_VRAM_MAX and legacy.cuda_state(model) == before,
                "CUDA_CAPTURE_EXACT_BUDGET_AND_FROZEN_STATE")
    measured = {
        "cursor": CURSOR,
        "counts": counts,
        "train_panels": price_panels(),
        "june_capture": "full archived June DEV prediction axis" if full else "first B96 of archived June DEV prediction axis",
        "axis_proof": axis_proofs if full else axis_proofs["witness"],
        "restore_proof": restore_proof,
        "frozen_state": before,
        "exact_backbone_and_up_input_bytes": True,
        "exact_archived_june_cuda_logits": True,
        "GPU_vs_archived_GPU_max_abs_logits": {key: 0.0 for key in PRICE_LOGITS},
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
    }
    if full:
        return {**measured, "cohorts": cohort_reports, "june_archive_logits_checked_rows": checked_rows}, outputs
    measured["packets"] = [
        {"first_issue_ns": int(axes["issue_ns"][left]),
         "last_issue_ns": int(axes["issue_ns"][left + BATCH - 1]),
         **{key: samples[i] for key, samples in timings.items()}}
        for i, left in enumerate(range(0, expected_rows, BATCH))
    ]
    return measured, outputs["witness"]


def capture(inputs, *, runtime):
    """Run the original six B96 witness packets after signed admission."""
    return _capture(inputs, runtime, full=False)


def capture_full(inputs, *, runtime):
    """Capture TRAIN and June separately with the original B96 packets and tails."""
    return _capture(inputs, runtime, full=True)
