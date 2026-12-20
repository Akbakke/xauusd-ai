"""Isolated synthetic candidate for a later passage of the opposite barrier.

At issue, two hazards depend on issue features, elapsed lead and assumed first
side. The law pools first-hit times within each surviving side. Actual first
events and missing prices are labels only. No training route or fitted prior.
"""

import torch
from torch import nn
from torch.nn import functional as F

from gx1.models import native_m5_first_passage_risk_v1 as risk


MODEL_FUNCTION = "native_m5_ordered_passage_v1"
STATES = ("remaining", "up_only", "down_only", "same_M5", "up_down", "down_up")
H = risk.H
need = risk._need


def inverse_age_reference(exposures, events, *, last_maturity_ns, first_issue_ns):
    """Fixed TRAIN benchmark for DOWN after UP and UP after DOWN, in that order.

    Counts cover +15 through +1440 and must be bound to mature prior years
    by the caller. Return logits, an extrapolation mask and a single-class
    mask. No unsupported cell may be presented as direct evidence.
    """
    need(
        type(last_maturity_ns) is type(first_issue_ns) is int
        and 0 < last_maturity_ns < first_issue_ns
        and first_issue_ns + H * risk.hit.TICK_NS < risk.hit.TEST_START_NS
        and last_maturity_ns % risk.hit.TICK_NS
        == first_issue_ns % risk.hit.TICK_NS
        == 0,
        "SECOND_MATURITY",
    )
    need(
        all(
            isinstance(v, torch.Tensor)
            and v.shape == (H - 2, 2)
            and v.dtype == torch.int64
            and v.device.type == "cpu"
            and (v >= 0).all()
            for v in (exposures, events)
        )
        and (events <= exposures).all(),
        "SECOND_COUNTS",
    )
    # The original risk clock counts from the +5 close. Two bars have
    # elapsed at the earliest possible ordered pair, at +15.
    age = torch.arange(2, H, dtype=torch.float64)[:, None]
    total = events.double().sum(0)
    weight = (exposures.double() / age).sum(0)
    need((total > 0).all() and (weight > 0).all(), "SECOND_SUPPORT")
    probability = (total / weight) / age
    need(((probability > 0) & (probability < 1)).all(), "SECOND_PROBABILITY")
    empty = exposures == 0
    single = (~empty) & ((events == 0) | (events == exposures))
    return torch.logit(probability).float(), empty, single


def empirical_first_hour_reference(
    exposures, events, *, last_maturity_ns, first_issue_ns
):
    """Use previous TRAIN risk sets through +60, then the unchanged inverse age.

    Column 0 is DOWN after UP, column 1 is UP after DOWN. Each probability
    is conditional on still being at risk at this lead. Require both outcomes
    in each changed cell. The clock is relative to issue, not to the first hit.
    """
    logits, empty, single = inverse_age_reference(
        exposures,
        events,
        last_maturity_ns=last_maturity_ns,
        first_issue_ns=first_issue_ns,
    )
    # OppositeReadout starts at +15. The +60 interval is included.
    hour = slice(0, risk.HORIZONS.index(60) - risk.HORIZONS.index(15) + 1)
    need(not (empty[hour] | single[hour]).any(), "SECOND_HOUR_SUPPORT")
    observed = events[hour]
    survived = exposures[hour] - observed
    logits[hour] = (observed.double().log() - survived.double().log()).float()
    need(torch.isfinite(logits).all(), "SECOND_HOUR_LOGITS")
    return logits, empty, single


class OppositeReadout(nn.Module):
    """Zero residual over a caller-supplied, frozen baseline from +15 through +1440.

    Use the same two-endpoint time basis as the original readout, starting at
    the first possible second touch. No default baseline or backbone updates.
    """

    def __init__(self, hidden_width, reference):
        super().__init__()
        need(type(hidden_width) is int and hidden_width > 0, "HIDDEN_WIDTH")
        need(
            isinstance(reference, torch.Tensor)
            and reference.shape == (H - 2, 2)
            and reference.dtype == torch.float32
            and not reference.requires_grad
            and torch.isfinite(reference).all(),
            "SECOND_REFERENCE",
        )
        self.register_buffer("reference", reference.clone())
        self.weight = nn.Parameter(reference.new_zeros((4, hidden_width)))
        self.bias = nn.Parameter(reference.new_zeros(4))

    def forward(self, hidden):
        return self._logits(hidden, shared=False)

    def _logits(self, hidden, *, shared):
        need(
            isinstance(hidden, torch.Tensor)
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.shape[1] == self.weight.shape[1]
            and hidden.dtype
            == self.weight.dtype
            == self.bias.dtype
            == self.reference.dtype
            == torch.float32
            and hidden.device == self.weight.device
            and torch.isfinite(hidden).all(),
            "SECOND_HIDDEN",
        )
        first, late = (
            F.linear(hidden if shared else hidden.detach(), self.weight, self.bias)
            .reshape(len(hidden), 2, 2)
            .unbind(1)
        )
        age = torch.arange(1, H - 1, device=hidden.device, dtype=hidden.dtype)
        logits = self.reference + torch.lerp(
            late[:, None], first[:, None], age.reciprocal()[None, :, None]
        )
        need(torch.isfinite(logits).all(), "SECOND_FINITE")
        return logits


def _axis(second, opened):
    scheduled = risk._clock(opened)
    need(
        isinstance(second, torch.Tensor)
        and second.shape == (len(opened), H - 2, 2)
        and second.device == opened.device
        and second.dtype in (torch.float32, torch.float64),
        "SECOND_AXIS",
    )
    return scheduled


def distribution(logits, second, opened):
    """Integrate over all possible first events using only the issue-time clock."""
    schedule = _axis(second, opened)
    prior = risk.cumulative(logits, opened).detach()
    possible = schedule[:, 1:] & (schedule[:, :-1].int().cumsum(1) > 0)
    safe = torch.where(possible[..., None], second, 0.0).double()
    need(torch.isfinite(safe).all(), "SECOND_OPEN_LOGIT")
    hazard = torch.where(possible[..., None], safe.sigmoid(), 0.0)
    # 1 - sigmoid(x) loses the remaining probability for large positive x.
    stay = torch.where(possible[..., None], (-safe).sigmoid(), 1.0)
    # Only previous unresolved first-side mass can transition on this bar.
    # Newly arriving mass starts to be at risk on the next open bar.
    # A difference of cumulative probabilities can round small arrivals to zero.
    # A first event can also occur on the first open after a scheduled closure.
    arrivals_open = schedule[:, 1:, None]
    step = torch.where(arrivals_open, logits.detach()[:, 1:], 0.0).double()
    arrivals = prior[:, 1:-1, :1] * torch.where(
        arrivals_open, step.softmax(-1)[..., 1:3], 0.0
    )
    unresolved = prior[:, 1, 1:3]
    ordered = torch.zeros_like(unresolved)
    pending_rows = [ordered, unresolved]
    moved_rows = [ordered, ordered]
    for move, keep, new in zip(
        hazard.unbind(1), stay.unbind(1), arrivals.unbind(1), strict=True
    ):
        ordered = ordered + unresolved * move
        unresolved = unresolved * keep + new
        pending_rows.append(unresolved)
        moved_rows.append(ordered)
    return torch.cat(
        (
            prior[:, :, :1],
            torch.stack(pending_rows, 1),
            prior[:, :, 3:],
            torch.stack(moved_rows, 1),
        ),
        2,
    )


def forecast_at_issue(logits, second, issue_ns):
    """Do not accept the realized first side, anchor, price path or availability."""
    if isinstance(issue_ns, torch.Tensor):
        issue_ns = issue_ns.detach().cpu().numpy()
    opened = risk.hit.declared_open_mask(issue_ns, risk.HORIZONS)
    need(
        (issue_ns + H * risk.hit.TICK_NS < risk.hit.TEST_START_NS).all(), "PRETEST_ONLY"
    )
    clock = torch.tensor(opened, dtype=torch.bool, device=logits.device)
    return distribution(logits, second, clock), clock[:, 0]


def observed(end, outcome, opened, present, crossings):
    """Return the second at-risk mask and event flag, indexed by initial side.

    present includes +5. crossings starts at +10 and records 0/1/2/3 for
    neither/up/down/both at each observed prefix bar. Require -1 elsewhere.
    A missing expected open ends the prefix even if a later close exists.
    """
    first_use, labels = risk._observed(end, outcome, opened)
    need(
        isinstance(present, torch.Tensor)
        and present.shape == opened.shape
        and present.dtype == torch.bool
        and present.device == opened.device
        and not (present & ~opened).any()
        and isinstance(crossings, torch.Tensor)
        and crossings.shape == labels.shape
        and crossings.dtype == torch.int64
        and crossings.device == opened.device,
        "SECOND_LABELS",
    )
    intact = ((opened & ~present).int().cumsum(1) == 0) & present[:, :1]
    valid = intact[:, 1:] & present[:, 1:]
    need(
        torch.equal((crossings >= 0) & (crossings <= 3), valid)
        and (crossings[~valid] == -1).all(),
        "SECOND_PREFIX",
    )
    events = crossings > 0
    expected = valid & (events.int().cumsum(1) == events.long())
    need(
        torch.equal(expected, first_use)
        and torch.equal(crossings[expected], labels[expected]),
        "SECOND_FIRST_MISMATCH",
    )
    # Reject contradictory no-hit and censored labels even on a closed tail.
    no_event = ~events.any(1)
    prefix_end = intact.sum(1) * valid.any(1)
    need(torch.equal(end[no_event], prefix_end[no_event]), "SECOND_END")
    leads = torch.arange(3, H + 1, device=opened.device)
    unique = (outcome == 1) | (outcome == 2)
    after = valid[:, 1:] & unique[:, None] & (leads > end[:, None])
    touch = after & (
        (crossings[:, 1:] == 3) | (crossings[:, 1:] == (3 - outcome[:, None]))
    )
    use = after & (touch.int().cumsum(1) == touch.long())
    sides = torch.tensor([1, 2], device=opened.device)
    use = use[..., None] & (outcome[:, None, None] == sides)
    return use, use & touch[..., None]


def second_nll(second, end, outcome, opened, present, crossings, *, nominal_batch_rows):
    """Separate loss. No first-side parameters or inferred intrabar order."""
    _axis(second, opened)
    need(
        type(nominal_batch_rows) is int and nominal_batch_rows >= len(opened),
        "NOMINAL_BATCH",
    )
    use, event = observed(end, outcome, opened, present, crossings)
    active = second[use].double()
    need(torch.isfinite(active).all(), "SECOND_OBSERVED_LOGIT")
    return (
        F.binary_cross_entropy_with_logits(active, event[use].double(), reduction="sum")
        / nominal_batch_rows
    )
