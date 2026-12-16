"""Replay both frozen native UP heads on the exact SCI005 TRAIN representation."""

from pathlib import Path
from time import perf_counter

import numpy as np

from gx1.audit import native_m5_price_fact_centered_up_cross_worker_v1 as cross
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_train_up_gradient_v1 import TRAIN_LOWER_NS
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts.entry_exit_feature_base_v1 import ENTRY_MTF_CONTEXT_TIMEFRAMES
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import PRICE_TRAIN_ROWS


AXES, BATCH, HIDDEN_WIDTH, UP_WIDTH = cross.AXES, cross.BATCH, cross.HIDDEN_WIDTH, cross.UP_WIDTH
LEAD_COLUMNS, UP = cross.LEAD_COLUMNS, cross.UP
SCI, CENTERED_ON_SCI = cross.SCI, cross.CENTERED_ON_SCI
frozen, cuda_owner = cross.frozen, cross.cuda_owner
ROWS, PACKETS, TAIL = PRICE_TRAIN_ROWS, cross.june.CURSOR, 22
NATIVE_ROW_STRIDE = len(ENTRY_MTF_CONTEXT_TIMEFRAMES) * HIDDEN_WIDTH
PAYLOAD_KEYS = ("sci005_hidden", "sci005_train_forecast", "sci005_checkpoint", "centered_checkpoint")
INPUT_KEYS = (*PAYLOAD_KEYS, "sci005_checkpoint_receipt", "centered_checkpoint_receipt")
METADATA_KEYS = ("sci005_hidden_headers", "sci005_train_forecast_headers")
HEADS = (
    ("sci005", SCI, execution.ABLATION_SCI_005_NAME, {}),
    ("centered", CENTERED_ON_SCI, execution.CENTERED_UP_SCI_NAME,
     {"up_gradient_routing": execution.CENTERED_UP_ROUTING_ID}),
)


def prepare(inputs, metadata):
    """Bind both FULL10 receipts and matching original TRAIN headers before binary access."""
    frozen.need(set(inputs) == set(INPUT_KEYS) and set(metadata) == set(METADATA_KEYS), "TRAIN_HEAD_INPUT_ROLES")
    for ref in inputs.values():
        frozen._typed(ref)
    hidden, prediction = (metadata[key] for key in METADATA_KEYS)
    frozen.need(
        set(hidden) == {*AXES, "hidden"} and len(prediction) == 16
        and all(hidden[key] == prediction[key] and hidden[key]["shape"] == [ROWS] and hidden[key]["dtype"] == "<i8"
                for key in AXES)
        and hidden["hidden"]["shape"] == [ROWS, HIDDEN_WIDTH] and hidden["hidden"]["dtype"] == "<f4"
        and prediction[UP]["shape"] == [ROWS, UP_WIDTH] and prediction[UP]["dtype"] == "<f4",
        "TRAIN_HEAD_PAIRED_SCI005_ARCHIVE_HEADERS",
    )
    receipts = {}
    for role, arm, name, _ in HEADS:
        ref = inputs[role + "_checkpoint_receipt"]
        checkpoint = inputs[role + "_checkpoint"]
        receipt = frozen._read(ref)
        path = Path(checkpoint["path"])
        frozen.need(
            Path(receipt["plan"]["path"]).name == name + "_PLAN.json"
            and path.parent.name == name and path.name == "FINAL003694.pt"
            and Path(ref["path"]) == path.with_name("FINAL003694_RECEIPT.json")
            and receipt["checkpoint"] == checkpoint and receipt["cursor"] == PACKETS
            and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
            and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10,
            "TRAIN_HEAD_EXACT_FULL10_RECEIPT:" + role,
        )
        receipts[arm] = receipt
    return receipts


def _extract_head(binding, receipt, routing, runtime):
    """Verify the canonical FULL10 entirely on CPU and retain only UP weight and bias."""
    import torch

    from gx1.audit import native_future_state_training_v1 as train

    cuda_owner.require_checkpoint_parent_stopped(receipt["parent_process"])
    path = binding["path"]
    frozen.need(frozen.ref(path) == binding, "TRAIN_HEAD_CHECKPOINT_BEFORE_SHA")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    frozen.need(frozen.ref(path) == binding, "TRAIN_HEAD_CHECKPOINT_AFTER_SHA")
    trajectory = checkpoint["trajectory"]
    schedule = trajectory["schedule"]
    frozen.need(
        checkpoint["schema_version"] == "gx1_native_future_state_training_checkpoint_v1"
        and checkpoint["producer"]["original_plan"] == receipt["plan"] and checkpoint["training"] is True
        and checkpoint["position"] == train.position(schedule, PACKETS)
        and trajectory["recipe"] == execution.RECIPE and trajectory["training_objective"] == {"auxiliary_loss_weight": 0.0}
        and {key: trajectory[key] for key in ("up_gradient_routing",) if key in trajectory} == routing
        and schedule["logical_batches"] == schedule["batches_per_pass"] == PACKETS and schedule["passes"] == 1
        and schedule["batch_rows"] == BATCH and schedule["tail_rows"] == TAIL
        and train.checkpoint_proof(checkpoint) == receipt["proof"],
        "TRAIN_HEAD_AUTHENTIC_FULL10",
    )
    train.runtime_compatible(trajectory["runtime_compatibility"], runtime)
    prefix = "readout.price_fact_heads." + UP + "."
    weight, bias = (checkpoint["model_state"][prefix + key] for key in ("weight", "bias"))
    frozen.need(
        all(isinstance(value, torch.Tensor) and value.dtype == torch.float32 and value.device.type == "cpu"
            and value.is_contiguous() and bool(torch.isfinite(value).all()) for value in (weight, bias))
        and tuple(weight.shape) == (UP_WIDTH, HIDDEN_WIDTH) and tuple(bias.shape) == (UP_WIDTH,),
        "TRAIN_HEAD_FULL_WIDTH_CPU_WEIGHT_BIAS",
    )
    return weight.detach().clone(), bias.detach().clone()


def _replay(hidden, heads, device, counts):
    import torch
    from torch.nn.functional import linear

    outputs = {arm: np.empty((ROWS, len(LEAD_COLUMNS)), dtype=np.float32) for arm in heads}
    with torch.inference_mode():
        for left in range(0, ROWS, BATCH):
            stop = min(left + BATCH, ROWS)
            size = stop - left
            packet = torch.empty_strided((size, HIDDEN_WIDTH), (NATIVE_ROW_STRIDE, 1), dtype=torch.float32, device=device)
            packet.copy_(torch.from_numpy(hidden[left:stop].copy()))
            for arm, (weight, bias) in heads.items():
                logits = linear(packet, weight, bias)
                frozen.need(logits.dtype == torch.float32 and logits.device == device
                            and tuple(logits.shape) == (size, UP_WIDTH) and bool(torch.isfinite(logits).all()),
                            "TRAIN_HEAD_FULL_WIDTH_F32:" + arm)
                outputs[arm][left:stop] = logits[:, LEAD_COLUMNS].cpu().numpy()
                counts["full_width_affine_calls"] += 1
            counts["head_replay_rows"] += size
    return outputs


def capture(inputs, metadata, *, runtime):
    """Project both native heads, then prove original TRAIN rank and tie parity."""
    import torch

    start = perf_counter()
    frozen.need(not torch.cuda.is_initialized(), "TRAIN_HEAD_NO_EARLY_CUDA_CONTEXT")
    cuda_owner.future_cuda_require_runtime(runtime)
    receipts = prepare(inputs, metadata)
    heads_cpu = {arm: _extract_head(inputs[role + "_checkpoint"], receipts[arm], routing, runtime)
                 for role, arm, _, routing in HEADS}
    captured = decode_selected(inputs["sci005_hidden"], metadata["sci005_hidden_headers"], (*AXES, "hidden"))
    original = decode_selected(inputs["sci005_train_forecast"], metadata["sci005_train_forecast_headers"], (*AXES, UP))
    issue, source = (captured[key] for key in AXES)
    frozen.need(
        all(np.array_equal(captured[key], original[key]) for key in AXES)
        and TRAIN_LOWER_NS <= issue[0] < issue[-1] < frozen.contract.TRAIN_UPPER_NS
        and np.all(np.diff(issue) > 0) and source[0] >= 0 and np.all(np.diff(source) == 1)
        and np.isfinite(captured["hidden"]).all(), "TRAIN_HEAD_EXACT_FINITE_TRAIN_AXIS",
    )
    archived_logits = np.ascontiguousarray(original[UP][:, LEAD_COLUMNS])
    del original
    hydrated = perf_counter()
    device_runtime = cuda_owner.future_cuda_seed_and_runtime({"recipe": execution.RECIPE, "metadata": {"runtime": runtime}})
    device = torch.device(device_runtime["device"])
    with torch.inference_mode():
        heads = {arm: tuple(tensor.to(device=device) for tensor in pair) for arm, pair in heads_cpu.items()}
    before = cuda_owner.state_sha((heads, cuda_owner.training_rng()))
    counts = dict.fromkeys(("NN_forwards", "forward_rows", "full_width_affine_calls", "head_replay_rows"), 0)
    torch.cuda.synchronize(device)
    ready = perf_counter()
    outputs = _replay(captured["hidden"], heads, device, counts)
    torch.cuda.synchronize(device)
    projected = perf_counter()
    diagonal = cross._diagonal_proof(outputs[SCI], archived_logits)
    peak = torch.cuda.max_memory_reserved(device)
    frozen.need(
        counts == {"NN_forwards": 0, "forward_rows": 0, "full_width_affine_calls": len(HEADS) * PACKETS,
                   "head_replay_rows": ROWS}
        and ROWS == (PACKETS - 1) * BATCH + TAIL and 0 < peak <= cuda_owner.LARGER_VRAM_MAX
        and cuda_owner.state_sha((heads, cuda_owner.training_rng())) == before,
        "TRAIN_HEAD_EXACT_REPLAY_BUDGET_AND_STATE",
    )
    # Preserve the original proper-score baseline after proving the native replay order and ties.
    outputs[SCI] = archived_logits
    arrays = {**{key: captured[key] for key in AXES}, **outputs}
    for value in arrays.values():
        value.flags.writeable = False
    return {
        "rows": ROWS, "batch_rows": BATCH, "tail_rows": TAIL, "packets": PACKETS, "counts": counts,
        "diagonal_order_and_ties_preserved": True, "diagonal_proof": diagonal, "runtime_state_preserved": True,
        "frozen_state_preserved": True, "checkpoint_count": len(receipts), "sci005_arm_uses_archived_logits": True,
        "checkpoint_full10_proofs": {arm: receipt["proof"] for arm, receipt in receipts.items()},
        "axis_proof": {key + "_sha256": metadata["sci005_hidden_headers"][key]["sha256"] for key in AXES},
        "cuda_runtime": device_runtime, "cuda_peak_reserved_bytes": peak,
        "input_prepare_seconds": hydrated - start, "head_replay_seconds": projected - ready,
        "updates": 0, "optimizer_constructions": 0, "fit_calls": 0, "score_calls": 0,
        "target_arrays_decoded": 0, "june_outcome_arrays_decoded": 0, "test_data_used": False,
    }, arrays
