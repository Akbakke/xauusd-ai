"""Seal the candidate's native outputs using a qualified provider and no outcomes."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_price_fact_whole_h1_mechanics_v1 import BATCH
from gx1.audit.native_m5_untouched_oanda_side_score_v1 import (
    TIMEFRAMES, validate_past_state, validate_study_start,
)
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS


FORECAST_NAME = "FROZEN_OANDA_FORECAST.npz"
STATE_KEYS = ("activity_logits", "certifiability_logits", "side_logits")


def _need(ok, reason):
    if not ok:
        raise ValueError("UNTOUCHED_OANDA_FORECAST_" + reason)


def restore_candidate_weights(model, candidate):
    """Authenticate the bound TRAIN capsule and restore only its model state."""
    import random

    import torch

    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_m5_price_fact_order_host_v1 as host

    ref = candidate["training_plan"]
    plan = host.read(ref)
    terminal = host.read(candidate["training_terminal"])
    result = host.read(candidate["training_result"])
    receipt = host.read(candidate["checkpoint_receipt"])
    checkpoint_ref = candidate["checkpoint"]
    trajectory = result["measured"]["trajectory"]
    cursor = receipt["cursor"]
    _need(plan["TEST_authorized"] is terminal["test_data_used"] is result["test_data_used"] is False
          and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["source_unchanged"] is True
          and terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
          and terminal["plan"] == result["plan"] == receipt["plan"] == ref
          and terminal["result"] == candidate["training_result"]
          and result["measured"]["strict_final_restore_verified"] is True
          and result["measured"]["year_arm"] == "earlier"
          and type(cursor) is int and cursor == result["optimizer_updates"]
          and result["measured"]["checkpoints"][f"FINAL{cursor:06d}"]["receipt"] == candidate["checkpoint_receipt"]
          and model.research_objective == trajectory["model_contract"]
          and candidate["input_binding"] == trajectory["data_refs"]["input_binding"]
          and candidate["normalization"] == trajectory["data_refs"]["normalization"]
          and receipt["checkpoint"] == checkpoint_ref, "ACCEPTED_FROZEN_PARENT")

    core = train.core

    def rng_sha():
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
        return core.state_sha((random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda_rng))

    rng_before = rng_sha()

    path = host.typed(checkpoint_ref, Path(plan["output_root"]) / f"FINAL{cursor:06d}.pt")
    _need(host.file_ref(path) == checkpoint_ref, "CHECKPOINT_BEFORE_OPEN")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _need(payload["trajectory"] == trajectory and payload["producer"]["original_plan"] == ref
          and payload["position"] == train.position(trajectory["schedule"], cursor)
          and payload["optimizer_parameter_names"] == trajectory["optimizer_parameter_names"]
          and train.checkpoint_proof(payload) == receipt["proof"], "AUTHENTIC_FULL10_BEFORE_COPY")

    old = price._old()
    expected, state = model.state_dict(), payload["model_state"]
    _need(set(state) == set(expected)
          and all(isinstance(v, torch.Tensor) and v.device.type == "cpu" and v.shape == expected[k].shape
                  and v.dtype == expected[k].dtype and bool(torch.isfinite(v).all()) for k, v in state.items()),
          "EXACT_MODEL_TENSORS")
    buffers = dict(model.named_buffers(remove_duplicate=False))
    addresses = {key: value.data_ptr() for key, value in buffers.items()}
    _need(all(torch.equal(state[key], value.detach().cpu()) for key, value in buffers.items() if key in state)
          and old._outside(model) == receipt["outside"], "IMMUTABLE_FACTORY_STATE")
    model.load_state_dict(state, strict=True)
    after = dict(model.named_buffers(remove_duplicate=False))
    _need(after.keys() == buffers.keys() and all(after[key] is value and value.data_ptr() == addresses[key]
                                                for key, value in buffers.items())
          and core.state_sha(model.state_dict()) == receipt["proof"]["model_state"]
          and old._outside(model) == receipt["outside"] and rng_sha() == rng_before
          and host.file_ref(path) == checkpoint_ref, "STRICT_MODEL_ONLY_RESTORE")
    return {"checkpoint": checkpoint_ref, "receipt": candidate["checkpoint_receipt"], "cursor": cursor,
            "model_state_sha256": receipt["proof"]["model_state"],
            "full_checkpoint_proof_verified": True, "factory_buffers_preserved": True,
            "process_rng_and_modes_preserved": True}


def capture_month(model, provider, input_binding, checkpoint_receipt, *, output_root, axes, past_state,
                  past_state_available_ns):
    """Publish one immutable forecast. Only the admitted caller opens its feature source.

    The caller verifies the checkpoint receipt and licensed payloads against the
    plan, restores the exact frozen model, and qualifies the provider and its
    five readiness masks against the same frozen normalization. The provider
    serves feature packets and never supplies outcomes to this function.
    """
    import torch

    _need(set(axes) == {"issue_ns", "source_rows"}, "AXIS_KEYS")
    issue, rows = axes["issue_ns"], axes["source_rows"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and issue.size > 0 and np.all(issue > 0) and np.all(np.diff(issue) > 0)
          and np.all(issue % TICK_NS == 0) and isinstance(rows, np.ndarray)
          and rows.dtype == np.int64 and rows.shape == issue.shape and np.all(rows >= 0)
          and np.all(np.diff(rows) > 0) and rows[-1] < len(provider.issue_ns)
          and np.array_equal(provider.issue_ns[rows], issue) and provider.input_ready[rows].all(),
          "MATCHED_READY_INPUTS")
    validate_study_start(int(issue[0]))
    months = issue[[0, -1]].astype("datetime64[ns]").astype("datetime64[M]")
    _need(months[0] == months[1], "ONE_UTC_MONTH")
    validate_past_state(issue, past_state, past_state_available_ns)

    old = price._old()
    before, outside = old._state(model), old._outside(model)
    _need(before["state"] == checkpoint_receipt["proof"]["model_state"] and before["grad_none"]
          and outside == checkpoint_receipt["outside"], "FROZEN_MODEL_IDENTITY")
    issue, rows = issue.copy(), rows.copy()
    forecast = {"issue_ns": issue, "source_rows": rows, "past_state": past_state.copy(),
                "past_state_available_ns": past_state_available_ns.copy()}
    forecast.update({key: np.empty((len(issue), len(TIMEFRAMES)), np.float32) for key in STATE_KEYS})
    forecast.update({key: np.empty((len(issue), 288), np.float32) for key in price.PRICE_KEYS})
    counts = dict.fromkeys(("provider_packet_gathers", "NN_forwards", "forward_rows"), 0)
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(rows), BATCH):
                stop = min(start + BATCH, len(rows))
                take = rows[start:stop]
                features = provider.gather(take, max_rows=len(take))
                pack = price._price_packet_forward(model, input_binding, features, len(take), counts)
                for key in (*STATE_KEYS, *price.PRICE_KEYS):
                    forecast[key][start:stop] = pack[key].cpu().numpy()
    finally:
        for key, module in model.named_modules():
            module.training = before["modes"][key]

    _need(old._state(model) == before and old._outside(model) == outside, "FROZEN_STATE_AFTER_FORECAST")
    _need(counts == {"provider_packet_gathers": (len(rows) + BATCH - 1) // BATCH,
                     "NN_forwards": (len(rows) + BATCH - 1) // BATCH, "forward_rows": len(rows)},
          "EXACT_FORWARD_COUNTS")
    sealed = old._publish_direction_path_npz(output_root, FORECAST_NAME, forecast)
    return {"forecast": sealed, "counts": counts, "checkpoint": checkpoint_receipt["checkpoint"]}
