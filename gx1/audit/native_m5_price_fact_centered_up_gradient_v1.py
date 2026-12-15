"""Training-only conditional-UP gradient routing for the five registered price leads."""

import torch
from torch.autograd.function import once_differentiable

from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS


ROUTING_ID = "mixed_known_nonzero_B96_centered_up_weight_hidden_v1"
LEAD_COLUMNS = tuple(PRICE_FACT_HORIZONS.index(lead) for lead in LEAD_MINUTES)


def centered_up_correction(incoming, mixed_support):
    """Return the F64 correction on the already selected batch rows and leads."""
    selected = torch.where(mixed_support, incoming.to(torch.float64), 0.0)
    mean = selected.sum(dim=0) / mixed_support.sum(dim=0).clamp_min(1)
    return torch.where(mixed_support, -mean, 0.0)


class _CenteredUpGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_logits, hidden, weight, columns, mixed_support):
        ctx.save_for_backward(hidden, weight, columns, mixed_support)
        return up_logits

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        hidden, weight, columns, mixed_support = ctx.saved_tensors
        correction = centered_up_correction(incoming.index_select(1, columns), mixed_support)
        hidden_delta = correction @ weight.index_select(0, columns).to(torch.float64)
        selected_weight_delta = correction.T @ hidden.to(torch.float64)
        weight_delta = torch.zeros_like(weight).index_copy_(0, columns, selected_weight_delta.to(weight.dtype))
        # Leave the native affine backward in place, including its exact bias reduction.
        return incoming, hidden_delta.to(hidden.dtype), weight_delta, None, None


def route_centered_up_gradient(up_logits, hidden, weight, net, known):
    """Keep the original affine logits and route only the selected weight and hidden VJPs."""
    inputs = (up_logits, hidden, weight, net, known)
    if not all(isinstance(value, torch.Tensor) and value.ndim == 2 for value in inputs):
        raise ValueError("CENTERED_UP_MATRIX_INPUTS")
    rows, width = up_logits.shape
    if not (0 < rows and width == len(PRICE_FACT_HORIZONS)
            and hidden.shape[0] == rows and hidden.shape[1] > 0 and weight.shape == (width, hidden.shape[1])
            and net.shape == known.shape == up_logits.shape
            and hidden.dtype == weight.dtype == up_logits.dtype and up_logits.dtype in (torch.float32, torch.float64)
            and net.dtype == torch.float64 and known.dtype == torch.bool
            and all(value.device == up_logits.device for value in inputs)):
        raise ValueError("CENTERED_UP_NATIVE_AXES_AND_DTYPES")
    if not (torch.is_grad_enabled() and all(value.requires_grad for value in (up_logits, hidden, weight))):
        raise ValueError("CENTERED_UP_LIVE_AFFINE_GRAPH")

    columns = torch.tensor(LEAD_COLUMNS, dtype=torch.long, device=up_logits.device)
    observed = known.index_select(1, columns)
    returns = net.index_select(1, columns)
    up, down = observed & (returns > 0), observed & (returns < 0)
    mixed_support = (up | down) & (up.any(dim=0) & down.any(dim=0))
    return _CenteredUpGradient.apply(up_logits, hidden, weight, columns, mixed_support)
