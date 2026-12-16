"""Replay the two frozen UP heads on both exact native June representations."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_centered_up_june_capture_v1 as june
from gx1.audit import native_m5_price_fact_frozen_side_cuda_capture_v1 as cuda_capture
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_readout_v1 import LEAD_COLUMNS, capture_up_input
from gx1.audit.native_m5_price_fact_order_scores_v1 import UP
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS


frozen, cuda_owner, legacy = june.frozen, june.cuda_owner, june.legacy
AXES, ROWS, BATCH, FORWARDS, TAIL = june.AXES, june.ROWS, june.BATCH, june.FORWARDS, june.TAIL
PAYLOAD_KEYS = (*june.PAYLOAD_KEYS, "centered_june_forecast", "sci005_hidden", "sci005_checkpoint")
INPUT_KEYS = (*june.INPUT_KEYS, "centered_june_forecast", "sci005_hidden", "sci005_checkpoint", "sci005_checkpoint_receipt")
METADATA_KEYS = ("centered_forecast_headers", "sci005_hidden_headers")
CENTERED = "centered_head_centered_hidden"
SCI = "sci_head_sci_hidden"
CENTERED_ON_SCI = "centered_head_sci_hidden"
SCI_ON_CENTERED = "sci_head_centered_hidden"
ARMS = (CENTERED, SCI, CENTERED_ON_SCI, SCI_ON_CENTERED)
FORECAST_FIELDS = (*AXES, UP, *june.QUIET_FIELDS)
UP_WIDTH = len(PRICE_FACT_HORIZONS)
HIDDEN_WIDTH = 128


def prepare(inputs, metadata):
    """Check scientific lineage and row headers without opening any binary role."""
    frozen.need(set(inputs) == set(INPUT_KEYS) and set(metadata) == set(METADATA_KEYS), "CROSS_EXACT_INPUT_ROLES")
    for binding in inputs.values():
        frozen._typed(binding)
    common = june.prepare({key: inputs[key] for key in june.INPUT_KEYS})
    matched = frozen._read(inputs["reference_june_result"])["matched_ablation"]
    auth = frozen._read(matched["checkpoint_authentication"])
    receipt = frozen._read(inputs["sci005_checkpoint_receipt"])
    frozen.need(
        Path(receipt["plan"]["path"]).name == frozen.contract.MATCHED_CANDIDATE_NAME + "_PLAN.json"
        and receipt["plan"] == auth["original_plan"]
        and receipt["checkpoint"] == auth["checkpoint"] == inputs["sci005_checkpoint"]
        and Path(inputs["sci005_checkpoint_receipt"]["path"]) ==
        Path(inputs["sci005_checkpoint"]["path"]).with_name("FINAL003694_RECEIPT.json")
        and receipt["cursor"] == auth["cursor"] == june.CURSOR
        and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
        and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10
        and receipt["proof"] == auth["full10_proof"] and auth["model_state_strict_restored"] is True,
        "CROSS_SCI005_MATCHED_FULL10",
    )
    old_headers = common["headers"]
    centered = metadata["centered_forecast_headers"]
    hidden = metadata["sci005_hidden_headers"]
    frozen.need(
        set(centered) == set(old_headers) and set(hidden) == {*AXES, "hidden"}
        and all(centered[key] == hidden[key] == old_headers[key] for key in AXES)
        and all((entry["shape"], entry["dtype"]) == (old_headers[key]["shape"], old_headers[key]["dtype"])
                for key, entry in centered.items())
        and hidden["hidden"]["shape"] == [ROWS, HIDDEN_WIDTH] and hidden["hidden"]["dtype"] == "<f4"
        and common["aux0"]["metadata"]["model_contract"]["d_model"] == HIDDEN_WIDTH,
        "CROSS_EXACT_ARCHIVED_AXES_AND_HEADERS",
    )
    return common, receipt


def _sci005_head(binding, receipt):
    """Authenticate the original FULL10 on CPU and retain only its affine UP tensors."""
    import torch

    from gx1.audit import native_future_state_training_v1 as train

    cuda_owner.require_checkpoint_parent_stopped(receipt["parent_process"])
    path = binding["path"]
    frozen.need(frozen.ref(path) == binding, "CROSS_ORIGINAL_CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    frozen.need(frozen.ref(path) == binding, "CROSS_ORIGINAL_CHECKPOINT_AFTER_SHA")
    trajectory = checkpoint["trajectory"]
    frozen.need(
        checkpoint["schema_version"] == "gx1_native_future_state_training_checkpoint_v1"
        and checkpoint["producer"]["original_plan"] == receipt["plan"] and checkpoint["training"] is True
        and checkpoint["position"] == train.position(trajectory["schedule"], june.CURSOR)
        and trajectory["training_objective"] == {"auxiliary_loss_weight": 0.0}
        and "up_gradient_routing" not in trajectory and train.checkpoint_proof(checkpoint) == receipt["proof"],
        "CROSS_ORIGINAL_AUTHENTIC_FULL10",
    )
    prefix = "readout.price_fact_heads." + UP + "."
    weight, bias = (checkpoint["model_state"][prefix + suffix] for suffix in ("weight", "bias"))
    frozen.need(
        all(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.float32
            and value.is_contiguous() and bool(torch.isfinite(value).all()) for value in (weight, bias))
        and tuple(weight.shape) == (UP_WIDTH, HIDDEN_WIDTH) and tuple(bias.shape) == (UP_WIDTH,),
        "CROSS_ORIGINAL_FULL_WIDTH_AFFINE_UP_HEAD",
    )
    return weight.detach().clone(), bias.detach().clone()


def _diagonal_proof(replayed, archived):
    frozen.need(replayed.shape == archived.shape and replayed.dtype == archived.dtype == np.float32
                and np.isfinite(replayed).all() and np.isfinite(archived).all(), "CROSS_DIAGONAL_F32_VALUES")
    order_replay, order_archive = (np.argsort(values, axis=0, kind="stable") for values in (replayed, archived))
    sorted_replay = np.take_along_axis(replayed, order_replay, axis=0)
    sorted_archive = np.take_along_axis(archived, order_archive, axis=0)
    same_order = np.array_equal(order_replay, order_archive)
    same_ties = np.array_equal(sorted_replay[1:] == sorted_replay[:-1], sorted_archive[1:] == sorted_archive[:-1])
    frozen.need(same_order and same_ties, "CROSS_ARCHIVED_DIAGONAL_ORDER_AND_TIES")
    return {"bit_exact": np.array_equal(replayed.view(np.uint32), archived.view(np.uint32)),
            "stable_order_exact": same_order, "ties_exact": same_ties,
            "max_abs_difference": float(np.max(np.abs(replayed.astype(np.float64) - archived)))}


def _forward(model, provider, binding, counts, sci_hidden, sci_head, centered_forecast, sci_forecast):
    import torch
    from torch.nn.functional import linear

    centered_head = model.readout.price_fact_heads[UP]
    device = centered_head.weight.device
    source_rows = sci_forecast["source_rows"]
    context = {"provider": provider, "input_binding": binding, "target": {"source_rows": source_rows}}
    out = {arm: np.empty((ROWS, len(LEAD_COLUMNS)), np.float32) for arm in ARMS}
    with torch.inference_mode():
        old_weight, old_bias = (value.to(device=device) for value in sci_head)
        for left in range(0, ROWS, BATCH):
            stop = min(left + BATCH, ROWS)
            part = slice(left, stop)
            with capture_up_input(model, stop - left, verify_backbone=True) as trace:
                live = price._price_forward(model, context, np.arange(left, stop, dtype=np.int64), counts)
            hidden = trace["hidden"]
            archived_hidden = torch.empty_strided(hidden.shape, hidden.stride(), dtype=torch.float32, device=device)
            archived_hidden.copy_(torch.from_numpy(sci_hidden[part].copy()))
            # Both off-diagonals use the original full head geometry before selecting five leads.
            arms = {
                CENTERED: live[UP], SCI: linear(archived_hidden, old_weight, old_bias),
                CENTERED_ON_SCI: centered_head(archived_hidden),
                SCI_ON_CENTERED: linear(hidden, old_weight, old_bias),
            }
            for arm, values in arms.items():
                frozen.need(values.dtype == torch.float32 and tuple(values.shape) == (stop - left, UP_WIDTH)
                            and values.device == device and bool(torch.isfinite(values).all()), "CROSS_FULL_WIDTH_F32:" + arm)
                out[arm][part] = values[:, LEAD_COLUMNS].cpu().numpy()
            for key in june.QUIET_FIELDS:
                live_bits = live[key].cpu().numpy().view(np.uint32)
                frozen.need(np.array_equal(live_bits, centered_forecast[key][part].view(np.uint32))
                            and np.array_equal(live_bits, sci_forecast[key][part].view(np.uint32)), "CROSS_UNCHANGED_NATIVE:" + key)
    return out


def capture(inputs, metadata, *, runtime):
    """Capture four frozen affine forecasts using the single admitted natural forward."""
    import torch

    frozen.need(not torch.cuda.is_initialized(), "CROSS_NO_EARLY_CUDA_CONTEXT")
    cuda_owner.future_cuda_require_runtime(runtime)
    prepared, original_receipt = prepare(inputs, metadata)
    original = decode_selected(inputs["june_axis"], prepared["headers"], FORECAST_FIELDS)
    centered = decode_selected(inputs["centered_june_forecast"], metadata["centered_forecast_headers"], FORECAST_FIELDS)
    hidden = decode_selected(inputs["sci005_hidden"], metadata["sci005_hidden_headers"], (*AXES, "hidden"))
    frozen.need(all(np.array_equal(original[key], centered[key]) and np.array_equal(original[key], hidden[key])
                    for key in AXES) and np.isfinite(hidden["hidden"]).all()
                and frozen.contract.LOWER_NS <= original["issue_ns"][0] < original["issue_ns"][-1] < frozen.contract.UPPER_NS,
                "CROSS_EXACT_JUNE_ARCHIVE_AXES")
    original_head = _sci005_head(inputs["sci005_checkpoint"], original_receipt)
    docs = prepared["docs"]
    binding = docs["input_binding"]
    counts = dict.fromkeys(june.COUNT_KEYS, 0)
    provider = frozen._load_provider(prepared["aux0"], counts)
    qualified = frozen._qualify_provider(provider, original["issue_ns"], original["source_rows"], docs["normalization"], binding)
    restore_inputs = {"aux0_plan": inputs["scientific_plan"], "aux0_checkpoint": inputs["checkpoint"]}
    model, device_runtime, restore_proof = cuda_capture._restored_model(restore_inputs, prepared, runtime)
    device = torch.device(device_runtime["device"])
    torch.cuda.synchronize(device)
    state = legacy.cuda_state(model)
    frozen.need(state["state"] == prepared["receipt"]["proof"]["model_state"] and state["grad_none"]
                and not any(state["modes"].values())
                and all(param.dtype == torch.float32 and param.device == device for param in model.parameters()),
                "CROSS_EXACT_FROZEN_EVAL_MODEL")
    arms = _forward(model, provider, binding, counts, hidden["hidden"], original_head, centered, original)
    torch.cuda.synchronize(device)
    diagonal = {CENTERED: _diagonal_proof(arms[CENTERED], centered[UP][:, LEAD_COLUMNS]),
                SCI: _diagonal_proof(arms[SCI], original[UP][:, LEAD_COLUMNS])}
    peak = torch.cuda.max_memory_reserved(device)
    frozen.need(counts["context_loads"] == counts["feature_archive_decodes"] == 1
                and counts["feature_arrays_decoded"] == 27 and counts["forward_rows"] == ROWS
                and counts["NN_forwards"] == counts["provider_packet_gathers"] == FORWARDS
                and ROWS == (FORWARDS - 1) * BATCH + TAIL and 0 < peak <= cuda_owner.LARGER_VRAM_MAX
                and legacy.cuda_state(model) == state, "CROSS_EXACT_BUDGET_AND_FROZEN_STATE")
    arrays = {**{key: original[key] for key in AXES}, **arms}
    for array in arrays.values():
        array.flags.writeable = False
    return {
        "rows": ROWS, "forwards": FORWARDS, "batch_rows": BATCH, "tail_rows": TAIL, "counts": counts,
        "diagonal_order_and_ties_preserved": True, "diagonal_proof": diagonal, "quiet_preserved": True,
        "frozen_state_preserved": True, "frozen_state": state, "restore_proof": restore_proof,
        "sci005_checkpoint_full10_proof": original_receipt["proof"],
        "axis_proof": {key: qualified[key] for key in (
            "input_ready_all", "causal_windows", "issue_ns_sha256", "source_rows_sha256",
        )},
        "cuda_runtime": device_runtime, "cuda_peak_reserved_bytes": peak,
        "updates": 0, "optimizer_constructions": 0, "fit_calls": 0, "score_calls": 0,
        "target_arrays_decoded": 0, "june_outcome_arrays_decoded": 0, "test_data_used": False,
    }, arrays
