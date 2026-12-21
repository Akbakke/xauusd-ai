"""One auxiliary +60 direction loss within the same observed M5 DI sign."""

import torch
from torch.nn import functional as F

from gx1.models import native_m5_post_hit_v1 as path

AT = 11
TICK = 300_000_000_000
DI_INDEX = 22
need = path.need


def pairs(logits, side, issued, issue_ns, di, *, nominal_batch_rows):
    """Use one chronological microbatch. Partner capacity never depends on outcomes."""
    n = len(side)
    need(
        type(nominal_batch_rows) is int
        and 0 < n <= nominal_batch_rows
        and logits.shape == (n, 3)
        and logits.dtype in (torch.float32, torch.float64)
        and all(
            x.shape == (n,) and x.device == logits.device
            for x in (side, issued, issue_ns, di)
        )
        and side.dtype == issue_ns.dtype == torch.long
        and issued.dtype == torch.bool
        and di.dtype in (torch.float32, torch.float64)
        and not di.requires_grad,
        "DI_RANK_AXIS",
    )
    need(
        torch.all((side >= -1) & (side <= 2) & ((side == -1) | issued))
        and torch.all(torch.isfinite(di) & (di.abs() <= 1))
        and torch.all(issue_ns[1:] > issue_ns[:-1])
        and torch.all(issue_ns % TICK == 0),
        "DI_RANK_CLOCK",
    )
    # Starts at least one hour apart imply disjoint +5 to +60 windows.
    same = di.sign()[:, None] == di.sign()[None, :]
    ok = issued & (di != 0)
    allowed = (
        ok[:, None]
        & ok[None, :]
        & same
        & ((issue_ns[:, None] - issue_ns[None, :]).abs() >= (AT + 1) * TICK)
    )
    degree = allowed.sum(1)
    # Count each unordered pair once, always higher-price outcome first.
    opposite = allowed & (side[:, None] == 1) & (side[None, :] == 2)
    denom = torch.maximum(degree[:, None], degree[None, :]).clamp_min(1)
    used = opposite.any(1) | opposite.any(0)
    safe = torch.where(used[:, None], logits[:, 1:], 0.0).double()
    need(torch.isfinite(safe).all(), "DI_RANK_LOGITS")
    gap = safe[:, 0] - safe[:, 1]
    weight = opposite.double() / denom
    value = (F.softplus(gap[None, :] - gap[:, None]) * weight).sum()
    return 2 * value / (path.H * nominal_batch_rows), used, opposite.sum()


def terms(
    out,
    end,
    outcome,
    present,
    crossings,
    side,
    opened,
    *,
    issue_ns,
    seq_m5,
    nominal_batch_rows,
):
    """No change to the issued model or the original three proper scores."""
    original = path.terms(
        out,
        end,
        outcome,
        present,
        crossings,
        side,
        opened,
        nominal_batch_rows=nominal_batch_rows,
    )
    need(
        seq_m5.ndim == 3
        and seq_m5.shape[0] == len(side)
        and seq_m5.shape[-1] > DI_INDEX,
        "DI_RANK_FEATURES",
    )
    loss, _, _ = pairs(
        out.close[:, AT],
        side[:, AT],
        opened[:, 0] & opened[:, AT],
        issue_ns,
        seq_m5[:, -1, DI_INDEX].detach(),
        nominal_batch_rows=nominal_batch_rows,
    )
    return (*original, loss)
