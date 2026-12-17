"""Seal the candidate's native outputs using a qualified provider and no outcomes."""

import numpy as np

from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_price_fact_whole_h1_mechanics_v1 import BATCH
from gx1.audit.native_m5_untouched_oanda_side_score_v1 import TIMEFRAMES, validate_past_state
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS


FORECAST_NAME = "FROZEN_OANDA_FORECAST.npz"
STATE_KEYS = ("activity_logits", "certifiability_logits", "side_logits")


def _need(ok, reason):
    if not ok:
        raise ValueError("UNTOUCHED_OANDA_FORECAST_" + reason)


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
