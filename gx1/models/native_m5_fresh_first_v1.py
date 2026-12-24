"""Rolling-hour first side and marginal touches from each new M5 close."""

import torch
from torch import nn
from torch.nn import functional as F

from gx1.models.native_m5_first_passage_risk_v1 import _need as need

FUNCTION = "native_m5_fresh_first_v1"


class _FreshLogits(nn.Module):
    """Zero residuals on frozen TRAIN odds for one or more binary events."""

    def __init__(self, width, counts):
        super().__init__()
        need(type(width) is int and width > 0, "HIDDEN_WIDTH")
        need(
            isinstance(counts, torch.Tensor)
            and counts.dtype == torch.int64
            and counts.shape == self.counts_shape
            and (counts > 0).all(),
            "FRESH_TRAIN_SUPPORT",
        )
        negative, positive = counts.double().unbind(-1)
        base = (positive / negative).log().float()
        self.register_buffer("base_log_odds", base)
        # Preserve the backbone's random stream in both arms.
        self.weight = nn.Parameter(base.new_zeros((base.numel(), width)))
        self.bias = nn.Parameter(base.new_zeros(base.numel()))

    def forward(self, hidden, *, shared):
        need(
            type(shared) is bool
            and isinstance(hidden, torch.Tensor)
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.shape[1] == self.weight.shape[1]
            and hidden.dtype
            == self.weight.dtype
            == self.bias.dtype
            == self.base_log_odds.dtype
            == torch.float32
            and hidden.device
            == self.weight.device
            == self.bias.device
            == self.base_log_odds.device
            and torch.isfinite(hidden).all(),
            "FRESH_HIDDEN",
        )
        residual = F.linear(
            hidden if shared else hidden.detach(), self.weight, self.bias
        )
        logit = self.base_log_odds + residual.squeeze(-1)
        need(torch.isfinite(logit).all(), "FRESH_LOGIT")
        return logit


class FreshFirst(_FreshLogits):
    """One UP logit over the frozen TRAIN odds among resolved first hits."""

    counts_shape = (2,)


class FreshTouch(_FreshLogits):
    """UP and DOWN touch logits. Each row of counts is [no touch, touch]."""

    counts_shape = (2, 2)


def first_nll(logit, side, *, nominal_batch_rows):
    """Sum conditional BCE over DOWN=0 and UP=1. Omitted rows (-1) have zero weight."""
    need(
        isinstance(logit, torch.Tensor)
        and logit.ndim == 1
        and logit.dtype in (torch.float32, torch.float64)
        and type(nominal_batch_rows) is int
        and nominal_batch_rows >= len(logit) > 0
        and isinstance(side, torch.Tensor)
        and side.shape == logit.shape
        and side.dtype == torch.int64
        and side.device == logit.device
        and ((side >= -1) & (side <= 1)).all(),
        "FRESH_AXIS",
    )
    valid = side >= 0
    # Mask before BCE so even an omitted NaN cannot contaminate its gradient.
    safe = torch.where(valid, logit, 0.0).double()
    need(torch.isfinite(safe).all(), "FRESH_LOGIT")
    terms = F.binary_cross_entropy_with_logits(
        safe, (side == 1).double(), reduction="none"
    )
    return torch.where(valid, terms, 0.0).sum() / nominal_batch_rows


def touch_brier(logits, touch, *, nominal_batch_rows):
    """Mean of the two marginal Brier losses. Only [-1, -1] masks an hour."""
    need(
        isinstance(logits, torch.Tensor)
        and logits.ndim == 2
        and logits.shape[1] == 2
        and logits.dtype in (torch.float32, torch.float64)
        and type(nominal_batch_rows) is int
        and nominal_batch_rows >= len(logits) > 0
        and isinstance(touch, torch.Tensor)
        and touch.shape == logits.shape
        and touch.dtype == torch.int64
        and touch.device == logits.device
        and ((touch >= -1) & (touch <= 1)).all()
        and torch.equal(touch[:, 0] < 0, touch[:, 1] < 0),
        "TOUCH_AXIS",
    )
    valid = touch >= 0
    safe = torch.where(valid, logits, 0.0).double()
    need(torch.isfinite(safe).all(), "FRESH_LOGIT")
    terms = (safe.sigmoid() - touch).square()
    return torch.where(valid, terms, 0.0).sum() / (2 * nominal_batch_rows)
