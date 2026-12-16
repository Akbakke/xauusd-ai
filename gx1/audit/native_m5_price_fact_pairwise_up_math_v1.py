"""Five frozen-feature UP rows with a mixed-batch pairwise weight gradient."""

import torch
from torch import nn
from torch.nn.functional import softplus

from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES


BATCH_ROWS = execution.RECIPE["train_batch_rows"]
CLIP_NORM = execution.RECIPE["gradient_clip_norm"]
ADAMW_OPTIONS = {**execution.RECIPE["optimizer"], "betas": tuple(execution.RECIPE["optimizer"]["betas"])}
HIDDEN_WIDTH = 128


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("PAIRWISE_UP_" + reason)


def _head_parameters(head):
    _need(isinstance(head, nn.Linear) and head.in_features == HIDDEN_WIDTH and head.out_features == len(LEAD_MINUTES)
          and head.bias is not None, "FIVE_NATIVE_UP_ROWS")
    parameters = (head.weight, head.bias)
    _need(all(value.device.type == "cpu" and value.dtype == torch.float32 and value.is_leaf
              and value.requires_grad and bool(torch.isfinite(value).all()) for value in parameters),
          "FINITE_CPU_F32_PARAMETERS")
    return parameters


def build_optimizer(head):
    """Use the native AdamW recipe on these two compact parameter tensors."""
    return torch.optim.AdamW(_head_parameters(head), **ADAMW_OPTIONS)


def _validate_batch(hidden, net, known, fit_rows, train_m, candidate):
    _need(
        all(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and not tensor.requires_grad
            for tensor in (hidden, net, known))
        and hidden.dtype == torch.float32 and hidden.ndim == 2 and hidden.shape[1] == HIDDEN_WIDTH
        and 0 < len(hidden) <= BATCH_ROWS and net.shape == known.shape == (len(hidden), len(LEAD_MINUTES))
        and net.dtype == torch.float64 and known.dtype == torch.bool
        and torch.isfinite(hidden).all() and torch.isfinite(net[known]).all(), "FINITE_FROZEN_BATCH",
    )
    _need(type(fit_rows) is int and fit_rows >= len(hidden) and type(train_m) is int and train_m > 0
          and type(candidate) is bool, "NATIVE_FROZEN_LOSS_SCALE_AND_ROUTE")


def _pairwise_weight(hidden, logits, up, down, known_nonzero, pair_counts, native_scale):
    """Fold the exact Cartesian pair derivatives through the affine weight in F64."""
    lead_logits = logits.detach().to(torch.float64).T
    margin = lead_logits[:, :, None] - lead_logits[:, None, :]
    pairs = up.T[:, :, None] & down.T[:, None, :]
    upper_derivative = torch.where(pairs, -torch.sigmoid(-margin), 0.0)
    logit_derivative = upper_derivative.sum(dim=2) - upper_derivative.sum(dim=1)
    # Match the native unaveraged support scale, including the B96-denominated tail.
    lead_scale = native_scale * known_nonzero.to(torch.float64) / pair_counts.clamp_min(1)
    return ((logit_derivative * lead_scale[:, None]) @ hidden.to(torch.float64)).to(torch.float32)


def gradients(head, hidden, net, known, *, fit_rows, train_m, candidate):
    """Return ordinary bias and mixed-only pairwise W before shared norm clipping."""
    parameters = _head_parameters(head)
    _validate_batch(hidden, net, known, fit_rows, train_m, candidate)
    labels = torch.where(known, net, 0.0)
    up, down = labels > 0, labels < 0
    side = up | down
    known_nonzero = side.sum(dim=0)
    pair_counts = up.sum(dim=0) * down.sum(dim=0)
    mixed = pair_counts > 0
    with torch.enable_grad():
        logits = head(hidden)
        _need(bool(torch.isfinite(logits).all()), "FINITE_NATIVE_AFFINE_LOGITS")
        selected = logits[side].to(torch.float64)
        ordinary_sum = softplus(torch.where(up[side], -selected, selected)).sum()
        factor = fit_rows / BATCH_ROWS
        loss = factor * ordinary_sum / train_m
        weight, bias = torch.autograd.grad(loss, parameters)
    if candidate and bool(mixed.any()):
        pairwise = _pairwise_weight(hidden, logits, up, down, known_nonzero, pair_counts, factor / train_m)
        weight = torch.where(mixed[:, None], pairwise, weight)
    _need(torch.isfinite(weight).all() and torch.isfinite(bias).all(), "FINITE_PRECLIP_GRADIENTS")
    return {
        "weight": weight, "bias": bias, "ordinary_loss": float(loss.detach()),
        "known_nonzero": known_nonzero.tolist(), "pair_counts": pair_counts.tolist(),
        "mixed_leads": [lead for lead, eligible in zip(LEAD_MINUTES, mixed.tolist(), strict=True) if eligible],
    }


def step(head, optimizer, hidden, net, known, *, fit_rows, train_m, candidate, expected_update):
    """Apply the same native AdamW step and compact global clip in both arms."""
    parameters = _head_parameters(head)
    _need(type(expected_update) is bool and isinstance(optimizer, torch.optim.AdamW)
          and len(optimizer.param_groups) == 1, "EXACT_OPTIMIZER_AND_SCHEDULE_FLAG")
    group = optimizer.param_groups[0]
    _need(len(group["params"]) == len(parameters)
          and all(actual is expected for actual, expected in zip(group["params"], parameters, strict=True))
          and all(group[key] == value for key, value in ADAMW_OPTIONS.items()), "EXACT_COMPACT_ADAMW_RECIPE")
    optimizer.zero_grad(set_to_none=True)
    proof = gradients(head, hidden, net, known, fit_rows=fit_rows, train_m=train_m, candidate=candidate)
    weight, bias = proof.pop("weight"), proof.pop("bias")
    norm, clip_scale = None, None
    if expected_update:
        parameters[0].grad, parameters[1].grad = weight, bias
        try:
            norm = nn.utils.clip_grad_norm_(parameters, CLIP_NORM, error_if_nonfinite=True)
            clip_scale = float((CLIP_NORM / (norm + 1e-6)).clamp(max=1.0))
            optimizer.step()
        finally:
            optimizer.zero_grad(set_to_none=True)
    else:
        _need(not bool(known.any()), "SKIPPED_FULL_WIDTH_BATCH_HAS_SELECTED_KNOWN")
    return {**proof, "optimizer_update_applied": expected_update,
            "preclip_total_norm": None if norm is None else float(norm), "applied_clip_scale": clip_scale}
