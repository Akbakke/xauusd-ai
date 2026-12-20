"""Causal post-hit forecasts. Future prices and observation masks enter only loss."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from gx1.models import native_m5_ordered_passage_v1 as ordered

risk = ordered.risk
need, H = risk._need, risk.H
FUNCTION = "native_m5_post_hit_v1"
CLOSE = ("equal", "higher", "lower")


class Output(NamedTuple):
    first: torch.Tensor
    opposite: torch.Tensor
    close: torch.Tensor


class SharedOpposite(ordered.OppositeReadout):
    """Here the second crossing must teach the same latent state as the first."""

    def forward(self, hidden):
        return self._logits(hidden, shared=True)


class PathReadout(risk.SharedTimePassageReadout):
    """Preserve the original first-risk parameters and initialize zero residuals.

    Opposite touch uses the existing ordered hazard. The closing price is a
    marginal forecast at every lead, never conditioned on realized barrier order.
    Raw equality is not a local quiet-market classification.
    """

    def __init__(self, width, counts, opposite_logits, close_counts):
        super().__init__(width, counts)
        self.opposite = SharedOpposite(width, opposite_logits)
        need(
            close_counts.shape == (H, len(CLOSE))
            and close_counts.dtype == torch.int64
            and close_counts.device == self.weight.device
            and (close_counts > 0).all(),
            "POST_CLOSE_SUPPORT",
        )
        rates = close_counts.double() / close_counts.sum(-1, keepdim=True)
        self.register_buffer("close_base", rates.log().float())
        # Do not consume a random draw or disturb the matched backbone dropout.
        self.close_weight = nn.Parameter(self.weight.new_zeros((H * len(CLOSE), width)))
        self.close_bias = nn.Parameter(self.bias.new_zeros(H * len(CLOSE)))

    def forward(self, hidden):
        first = super().forward(hidden)
        residual = F.linear(hidden, self.close_weight, self.close_bias)
        close = self.close_base + residual.view(len(hidden), H, len(CLOSE))
        need(torch.isfinite(close).all(), "POST_CLOSE_LOGITS")
        return Output(first, self.opposite(hidden), close)


def forecast_at_issue(out, issue_ns):
    """Return probabilities and issued masks without any future fields."""
    states, anchor = ordered.forecast_at_issue(out.first, out.opposite, issue_ns)
    if isinstance(issue_ns, torch.Tensor):
        issue_ns = issue_ns.detach().cpu().numpy()
    opened = torch.tensor(
        risk.hit.declared_open_mask(issue_ns, risk.HORIZONS),
        dtype=torch.bool,
        device=out.close.device,
    )
    need(
        out.close.shape == (*opened.shape, len(CLOSE))
        and out.close.device == states.device
        and torch.isfinite(out.close).all(),
        "POST_ISSUE_AXIS",
    )
    return states, anchor, out.close.double().softmax(-1), opened & anchor[:, None]


def close_nll(logits, side, opened, *, nominal_batch_rows):
    """Fixed 288-lead denominator. A gap never upweights other observations.

    All scheduled leads count, including +5 relative to the issue. +10 onward
    compares with +5. No conditioning on whether either boundary was reached.
    """
    risk._clock(opened)
    need(
        type(nominal_batch_rows) is int
        and nominal_batch_rows >= len(opened)
        and side.shape == opened.shape
        and side.dtype == torch.int64
        and side.device == logits.device == opened.device
        and logits.shape == (*opened.shape, len(CLOSE))
        and logits.dtype in (torch.float32, torch.float64)
        and ((side >= -1) & (side < len(CLOSE))).all(),
        "POST_CLOSE_AXIS",
    )
    valid = side >= 0
    need(
        not (valid & (~opened | ~valid[:, :1])).any()
        and torch.isfinite(logits[valid]).all(),
        "POST_CLOSE_MASK",
    )
    # Unobserved logits cannot affect the loss or carry NaN gradients.
    safe = torch.where(valid[..., None], logits, 0.0).double()
    cost = F.cross_entropy(
        safe.transpose(1, 2), side, reduction="none", ignore_index=-1
    )
    return cost.sum() / (H * nominal_batch_rows)


def terms(out, end, outcome, present, crossings, side, opened, *, nominal_batch_rows):
    """Original first loss, conditional second loss, and marginal closing score."""
    need(
        present.shape == opened.shape
        and torch.equal(side >= 0, present & present[:, :1]),
        "POST_PAIR_MEMBERSHIP",
    )
    scale = dict(nominal_batch_rows=nominal_batch_rows)
    return Output(
        risk.prefix_nll(out.first, end, outcome, opened, **scale),
        ordered.second_nll(
            out.opposite, end, outcome, opened, present, crossings, **scale
        ),
        close_nll(out.close, side, opened, **scale),
    )
