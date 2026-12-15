"""Capture frozen AUX0 hidden values and original price logits on mature Jan–May DEV."""

from time import perf_counter

import numpy as np

from gx1.audit import native_m5_frozen_sequence_cache_axes_v1 as axis_owner
from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_v1 as cuda_capture
from gx1.audit.native_m5_price_fact_frozen_side_cuda_capture_v1 import (
    AXES, BATCH, CURSOR, MODEL_DOCUMENTS, PRICE_FACT_HORIZONS, PRICE_LOGITS,
    cuda_owner, frozen, legacy,
)


PAYLOAD_KEYS = ("aux0_checkpoint", "feature_archive")
INPUT_KEYS = ("aux0_plan", "aux0_result", "aux0_checkpoint_receipt",
              "later_axis_result", "later_axis_terminal", *PAYLOAD_KEYS)
COUNT_KEYS = ("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
              "provider_packet_gathers", "NN_forwards", "forward_rows")


def prepare(inputs):
    """Authenticate the frozen model and month clock using JSON metadata only."""
    frozen.need(set(inputs) == set(INPUT_KEYS), "AUX0_LATER_INPUTS")
    aux0, result, receipt, axis_result, axis_terminal = (
        frozen._read(inputs[key]) for key in INPUT_KEYS if key not in PAYLOAD_KEYS
    )
    aux_inputs = aux0["inputs"]
    final = result["checkpoints"]["FINAL003694"]
    snapshot = frozen._read(aux_inputs["feature_snapshot"])
    frozen.need(aux0["role"] == "scientific" and aux0["training_objective"] == {"auxiliary_loss_weight": 0.0}
                and all(aux0[key] is False for key in ("TEST_authorized", "TEST_read_allowed", "M1_used", "GC_used"))
                and result["plan"] == receipt["plan"] == inputs["aux0_plan"]
                and result["complete"] is True and result["test_data_used"] is False
                and final["receipt"] == inputs["aux0_checkpoint_receipt"] and final["receipt_document"] == receipt
                and final["checkpoint"] == receipt["checkpoint"] == inputs["aux0_checkpoint"]
                and receipt["cursor"] == CURSOR and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
                and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10
                and aux_inputs["feature_archive"] == snapshot["archive"] == inputs["feature_archive"]
                and snapshot["surfaces_metadata"]["source_binding"]["source_spec"]["cutoff_ns"]
                == frozen.contract.UPPER_NS, "AUX0_LATER_EXACT_FULL10_AND_FEATURE_VINTAGE")
    frozen.need(axis_terminal["status"] == "COMPLETE" and type(axis_terminal["exit_code"]) is int
                and axis_terminal["exit_code"] == 0 and axis_terminal["source_unchanged"] is True
                and axis_terminal["result"] == inputs["later_axis_result"]
                and axis_terminal["test_data_used"] is axis_result["test_data_used"] is False
                and axis_terminal["plan"] == axis_result["plan"] and axis_terminal["claim"] == axis_result["claim"],
                "AUX0_LATER_COMPLETE_AXIS_OWNER")
    axis_plan = frozen._read(axis_result["plan"])
    coverage = axis_result["coverage"]
    clock = coverage["native_queries"]
    mature = axis_result["capture_axis"]
    frozen.need(axis_plan["inputs"]["feature_snapshot"] == aux_inputs["feature_snapshot"]
                and axis_plan["capture_axis"] == mature and axis_plan["archived_native_coverage"] == clock
                and coverage["exclusive_month_cutoffs"] is True and clock["test_data_used"] is False
                and clock["state_observation_cutoff_exclusive_ns"] == axis_owner.later.UPPER_NS
                and clock["common_maturity_purge_minutes"] == max(PRICE_FACT_HORIZONS)
                and mature["rows"] == coverage["mature_rows"] == axis_owner.COHORT_ROWS["LATER"]
                and all(mature[key + "_sha256"] == coverage["mature_" + key + "_sha256"] for key in AXES),
                "AUX0_LATER_EXACT_MATURE_AXIS_METADATA")
    restore_plan = {
        "recipe": aux0["recipe"],
        "metadata": {},
        "inputs": {
            "parent_scientific_plan": inputs["aux0_plan"],
            "parent_scientific_result": inputs["aux0_result"],
            "checkpoint": inputs["aux0_checkpoint"],
            "initial_result": aux_inputs["initial_result"],
        },
    }
    return {
        "aux0": aux0, "receipt": receipt, "restore_plan": restore_plan,
        "docs": {key: frozen._read(aux_inputs[key]) for key in MODEL_DOCUMENTS},
        "snapshot_axes": snapshot["surfaces_metadata"]["axes"], "capture_axis": mature, "later_coverage": clock,
    }


def _axes(provider, prepared):
    frozen.need(provider.surfaces["axes"] == prepared["snapshot_axes"], "AUX0_LATER_EXACT_PROVIDER")
    retained = provider.surfaces["retained_issue_rows"]
    lower, upper = np.searchsorted(provider.issue_ns, (axis_owner.later.LOWER_NS, axis_owner.later.UPPER_NS))
    rows = retained[(retained >= lower) & (retained < upper)]
    issue = provider.issue_ns[rows]
    frozen.need(issue.dtype == rows.dtype == np.int64 and len(issue) > 0
                and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0)
                and np.array_equal(provider.source_row[rows], rows), "AUX0_LATER_RETAINED_PROVIDER_AXIS")
    mature = axis_owner._later_mature(issue, rows, prepared["later_coverage"])
    axes = {"issue_ns": issue[mature], "source_rows": rows[mature]}
    actual = {"rows": len(axes["issue_ns"]), **{key + "_sha256": frozen.digest(axes[key]) for key in AXES}}
    frozen.need(actual == prepared["capture_axis"] and provider.input_ready[axes["source_rows"]].all(),
                "AUX0_LATER_EXACT_MATURE_PROVIDER_AXIS")
    for value in axes.values():
        value.flags.writeable = False
    return axes


def _capture_outputs(model, provider, binding, counts, device, axes):
    rows = len(axes["issue_ns"])
    width = len(PRICE_FACT_HORIZONS)
    logits = {key: np.empty((rows, width), dtype=np.float32) for key in PRICE_LOGITS}
    stored = 0

    def capture_price_logits(_module, _args, output):
        nonlocal stored
        size = min(BATCH, rows - stored)
        frozen.need(size > 0, "AUX0_LATER_UNEXPECTED_LOGIT_PACKET")
        for key in PRICE_LOGITS:
            values = output[key].detach().cpu().numpy()
            frozen.need(values.shape == (size, width) and values.dtype == np.float32,
                        "AUX0_LATER_LOGIT_PACKET_HEADER")
            logits[key][stored:stored + size] = values
        stored += size

    handle = model.register_forward_hook(capture_price_logits)
    try:
        captured, timings, compared = cuda_capture._capture_cohort(model, provider, binding, counts, device, axes, None)
    finally:
        handle.remove()
    frozen.need(stored == rows and compared == 0 and all(np.isfinite(value).all() for value in logits.values()),
                "AUX0_LATER_ALL_LOGITS_WITHOUT_JUNE_REPLAY")
    return {**captured, **logits}, timings


def capture(inputs, *, runtime):
    """Run a single frozen B96 capture after caller admission."""
    import torch

    start = perf_counter()
    frozen.need(not torch.cuda.is_initialized(), "AUX0_LATER_NO_EARLY_CUDA_CONTEXT")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared = prepare(inputs)
    counts = dict.fromkeys(COUNT_KEYS, 0)
    provider = frozen._load_provider(prepared["aux0"], counts)
    axes = _axes(provider, prepared)
    docs = prepared["docs"]
    binding = docs["input_binding"]
    qualified = frozen._qualify_provider(provider, axes["issue_ns"], axes["source_rows"], docs["normalization"], binding)
    proof = {key: qualified[key] for key in ("input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256")}
    hydrated = perf_counter()
    model, device_runtime, restore_proof = cuda_capture._restored_model(inputs, prepared, runtime)
    device = torch.device(device_runtime["device"])
    torch.cuda.synchronize(device)
    state = legacy.cuda_state(model)
    frozen.need(state["state"] == prepared["receipt"]["proof"]["model_state"] and state["grad_none"]
                and not any(state["modes"].values())
                and all(param.dtype == torch.float32 and param.device == device for param in model.parameters()),
                "AUX0_LATER_EXACT_FROZEN_EVAL_MODEL")
    ready = perf_counter()
    arrays, timings = _capture_outputs(model, provider, binding, counts, device, axes)
    rows = len(axes["issue_ns"])
    forwards = (rows + BATCH - 1) // BATCH
    tail = (rows - 1) % BATCH + 1
    peak = torch.cuda.max_memory_reserved(device)
    frozen.need(counts["context_loads"] == counts["feature_archive_decodes"] == 1
                and counts["feature_arrays_decoded"] == 27
                and counts["NN_forwards"] == counts["provider_packet_gathers"] == forwards
                and counts["forward_rows"] == rows and 0 < peak <= cuda_owner.LARGER_VRAM_MAX
                and all(len(samples) == forwards for samples in timings.values())
                and legacy.cuda_state(model) == state, "AUX0_LATER_EXACT_BUDGET_AND_FROZEN_STATE")
    for value in arrays.values():
        value.flags.writeable = False
    return {
        "cursor": CURSOR,
        "counts": counts,
        "rows": rows,
        "forwards": forwards,
        "batch_rows": BATCH,
        "tail_rows": tail,
        "axis_proof": proof,
        "restore_proof": restore_proof,
        "frozen_state": state,
        "exact_backbone_and_up_input_bytes": True,
        "same_forward_original_price_logits": True,
        "cuda_runtime": device_runtime,
        "cuda_initialized": True,
        "cuda_peak_reserved_bytes": peak,
        "updates": 0,
        "optimizer_constructions": 0,
        "fit_calls": 0,
        "target_arrays_decoded": 0,
        "june_outcome_arrays_decoded": 0,
        "test_data_used": False,
        "input_prepare_seconds": hydrated - start,
        "restore_and_device_setup_seconds": ready - hydrated,
        "timings": {key: cuda_capture._timing_summary(samples) for key, samples in timings.items()},
    }, arrays
