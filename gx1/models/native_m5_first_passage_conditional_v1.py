"""Synthetic candidate for the native M5 first-passage law. No trainer admission.

At each open lead predict hit, same-bar given hit and UP given a unique hit.
The four joint log masses use the existing class order and clock. The prefix
loss indexes those masses directly so that an unobserved side has no direct
gradient to either side coordinate. Shared representations can still change.
"""

import torch
from torch import nn
from torch.nn import functional as F

from gx1.models import native_m5_first_passage_risk_v1 as risk


MODEL_FUNCTION = "native_m5_first_passage_conditional_v1"
COORDINATES = ("hit", "same_given_hit", "up_given_unique")


class ConditionalPassageReadout(nn.Module):
    """Two trainable endpoints with the same 1/j mixing as the joint baseline."""

    def __init__(self, hidden_width, counts):
        super().__init__()
        risk._need(type(hidden_width) is int and hidden_width > 0, "HIDDEN_WIDTH")
        base = risk.pooled_prior(counts).log().float()
        self.register_buffer("base_logits", base)
        self.register_buffer("train_counts", counts.clone())
        self.weight = nn.Parameter(base.new_zeros((6, hidden_width)))
        self.bias = nn.Parameter(base.new_zeros(6))

    def forward(self, hidden, *, with_side=False):
        """Keep the raw side coordinate for ranking before adding common log mass."""
        risk._need(
            isinstance(hidden, torch.Tensor)
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.shape[1] == self.weight.shape[1]
            and hidden.device == self.weight.device
            and hidden.dtype == self.weight.dtype == self.bias.dtype == torch.float32
            and torch.isfinite(hidden).all(),
            "HIDDEN",
        )
        risk._need(
            self.base_logits.dtype == torch.float32
            and torch.equal(
                self.base_logits, risk.pooled_prior(self.train_counts).log().float()
            ),
            "PRIOR_BINDING",
        )
        # Use the original rounded prior logits. Preserve the same INITIAL law.
        base = self.base_logits.double()
        offset = torch.stack(
            (
                torch.logsumexp(base[1:], 0) - base[0],
                base[3] - torch.logsumexp(base[1:3], 0),
                base[1] - base[2],
            )
        )
        first, late = (
            F.linear(hidden, self.weight, self.bias)
            .reshape(len(hidden), 2, 3)
            .unbind(1)
        )
        age = torch.arange(1, risk.H, device=hidden.device, dtype=hidden.dtype)
        mix = age.reciprocal()[None, :, None]
        # Equal endpoints must stay exactly equal at every age.
        residual = torch.lerp(late[:, None], first[:, None], mix)
        hit, same, side = (offset + residual.double()).unbind(-1)
        crossed = F.logsigmoid(hit)
        unique = crossed + F.logsigmoid(-same)
        log_mass = torch.stack(
            (
                F.logsigmoid(-hit),
                unique + F.logsigmoid(side),
                unique + F.logsigmoid(-side),
                crossed + F.logsigmoid(same),
            ),
            dim=-1,
        )
        risk._need(torch.isfinite(log_mass).all(), "NONFINITE_LOG_MASS")
        return (log_mass, side) if with_side else log_mass


def prefix_nll(log_mass, end, outcome, opened, *, nominal_batch_rows):
    """Score only observed joint log masses. Do not reapply a log softmax."""
    risk._forecast(log_mass, opened)
    risk._need(
        type(nominal_batch_rows) is int and nominal_batch_rows >= len(log_mass),
        "NOMINAL_BATCH",
    )
    use, labels = risk._observed(end, outcome, opened)
    active = log_mass[use]
    risk._need(
        active.dtype == torch.float64
        and torch.isfinite(active).all()
        and (torch.logsumexp(active, dim=-1).abs() < 1e-11).all(),
        "NORMALIZED_MASS",
    )
    return -active.gather(1, labels[use].unsqueeze(1)).sum() / nominal_batch_rows
