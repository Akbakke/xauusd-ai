"""One +60 order loss. Closed-form second-touch probabilities under the existing hazards."""

import torch
from torch.nn import functional as F
from gx1.models import native_m5_post_hit_v1 as path

HOUR = path.risk.HORIZONS.index(60) + 1
need = path.need


def probabilities(out, opened):
    """UD and DU at issue. As in ordered.distribution, detach the first hazard."""
    schedule = path.ordered._axis(out.opposite, opened)[:, : HOUR - 1]
    path.risk._forecast(out.first, opened)
    first = torch.where(
        schedule[..., None], out.first[:, : HOUR - 1].detach(), 0.0
    ).double()
    # Each possible first arrival contributes its mass times the probability
    # that at least one later opposite hazard fires by the hour.
    step = first.softmax(-1)
    remaining = torch.where(schedule, step[..., 0], 1.0).cumprod(1)
    before = torch.cat((torch.ones_like(remaining[:, :1]), remaining[:, :-1]), 1)
    arrival = before[:, :-1, None] * torch.where(
        schedule[:, :-1, None], step[:, :-1, 1:3], 0.0
    )
    possible = schedule[:, 1:] & (schedule[:, :-1].int().cumsum(1) > 0)
    second = torch.where(possible[..., None], out.opposite[:, : HOUR - 2], 0.0).double()
    log_survive = torch.where(possible[..., None], F.logsigmoid(-second), 0.0)
    future = -torch.expm1(log_survive.flip(1).cumsum(1).flip(1))
    pair = (arrival * future).sum(1)
    need(
        torch.isfinite(pair).all()
        and (pair >= 0).all()
        and (pair.sum(1) <= 1 + 1e-12).all(),
        "SIGNED_PAIR",
    )
    return pair


def labels(end, outcome, opened, present, crossings):
    """Known second before a later gap survives. Censored order is never a zero."""
    _, events = path.ordered.observed(end, outcome, opened, present, crossings)
    pair = events[:, : HOUR - 2].any(1)
    first = torch.where(
        (outcome > 0) & (end <= HOUR), outcome, torch.where(end >= HOUR, 0, 4)
    )
    gap = (opened[:, :HOUR] & ~present[:, :HOUR]).any(1)
    second = pair.any(1)
    lost = ((first == 1) | (first == 2)) & ~second & gap
    state = first + 4 * second.long() + 6 * lost.long()
    keep = opened[:, 0] & opened[:, HOUR - 1] & (state != 4) & (state < 7)
    need(
        not (pair.all(1)).any() and not (second & (first != 1) & (first != 2)).any(),
        "SIGNED_LABELS",
    )
    return state, keep


def loss(out, opened, state, keep, *, nominal_batch_rows):
    pair = probabilities(out, opened)
    need(
        type(nominal_batch_rows) is int
        and 0 < len(pair) <= nominal_batch_rows
        and state.shape == keep.shape == (len(pair),)
        and state.dtype == torch.long
        and keep.dtype == torch.bool
        and state.device == keep.device == pair.device
        and ((state >= 0) & (state <= 8)).all()
        and torch.equal(
            keep, opened[:, 0] & opened[:, HOUR - 1] & (state != 4) & (state < 7)
        ),
        "SIGNED_SUPPORT",
    )
    y = (state == 6).double() - (state == 5).double()
    err = pair[:, 1] - pair[:, 0] - y
    return 0.5 * err[keep].square().sum() / nominal_batch_rows
