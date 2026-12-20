"""Joint first-passage readout after the +5 reference, with no optimizer or IO.

The four outcomes compete at every scheduled open step of the observed prefix.
Neither two independent hazards nor the sign of a final excursion defines this law.
"""

import torch
from torch import nn
from torch.nn import functional as F

from gx1.contracts.native_m5_event_probability_v1 import HORIZONS, hit


MODEL_FUNCTION = "native_m5_first_passage_risk_v1"
SHARED_FUNCTION = "native_m5_first_passage_shared_time_v1"
TIMING_FUNCTION = "native_m5_first_passage_first_step_timing_v1"
CLASSES = ("remaining", "up_first", "down_first", "same_M5")
H = len(HORIZONS)
K = len(CLASSES)


def _need(ok, reason):
    if not ok:
        raise ValueError("M5_FIRST_PASSAGE_" + reason)


def pooled_prior(counts):
    """One empirical distribution over TRAIN at-risk open cells, in float64."""
    _need(
        isinstance(counts, torch.Tensor)
        and counts.dtype == torch.int64
        and counts.shape == (K,)
        and (counts > 0).all(),
        "TRAIN_SUPPORT",
    )
    totals = counts.double()
    return totals / totals.sum()


class FirstPassageReadout(nn.Module):
    """One zero-residual head for a precomputed causal hidden vector per issue."""

    blocks = H - 1

    def _steps(self, delta):
        return delta.reshape(len(delta), H - 1, K)

    def __init__(self, hidden_width, counts):
        super().__init__()
        _need(type(hidden_width) is int and hidden_width > 0, "HIDDEN_WIDTH")
        base = pooled_prior(counts).log().float()
        self.register_buffer("base_logits", base)
        self.register_buffer("train_counts", counts.clone())
        # Avoid consuming any random draws from the backbone factory.
        self.weight = nn.Parameter(base.new_zeros((self.blocks * K, hidden_width)))
        self.bias = nn.Parameter(base.new_zeros(self.blocks * K))

    def _prior_logits(self):
        return pooled_prior(self.train_counts).log().float()

    def forward(self, hidden):
        _need(
            isinstance(hidden, torch.Tensor)
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.shape[1] == self.weight.shape[1]
            and hidden.device == self.weight.device
            and hidden.dtype == self.weight.dtype == self.bias.dtype == torch.float32
            and torch.isfinite(hidden).all(),
            "HIDDEN",
        )
        _need(
            self.base_logits.dtype == torch.float32
            and torch.equal(self.base_logits, self._prior_logits()),
            "PRIOR_BINDING",
        )
        delta = F.linear(hidden, self.weight, self.bias)
        logits = self.base_logits + self._steps(delta)
        _need(torch.isfinite(logits).all(), "NONFINITE_LOGITS")
        return logits


class SharedTimePassageReadout(FirstPassageReadout):
    """Share two residuals across all leads, including unobserved late risk.

    j counts wall-clock M5 intervals since the reference. The first residual
    has weight 1/j and the long-run residual has weight 1 - 1/j. The extrapolation
    is bounded by those two outputs. No future mask enters this function.
    """

    blocks = 2

    def _steps(self, delta):
        first, later = delta.reshape(len(delta), 2, K).unbind(1)
        age = torch.arange(1, H, dtype=delta.dtype, device=delta.device)
        weight = age.reciprocal()[None, :, None]
        return weight * first[:, None] + (1 - weight) * later[:, None]


def shared_time_support(by_lead):
    """Require rank two for each outcome. Positive support at two distinct
    elapsed indices gives two linearly independent rows [1/j, 1-1/j].
    """
    _need(
        isinstance(by_lead, torch.Tensor)
        and by_lead.dtype == torch.int64
        and by_lead.shape == (H - 1, K)
        and (by_lead >= 0).all(),
        "SUPPORT_SHAPE",
    )
    positive = by_lead > 0
    n = positive.sum(0)
    _need((n >= 2).all(), "TIME_RANK")
    return dict(
        leads_per_class=n.tolist(),
        observed_open_risk=positive.any(1).tolist(),
        complete_classes=positive.all(1).tolist(),
        extrapolation_is_observation=False,
    )


class FirstStepTimingReadout(SharedTimePassageReadout):
    """Vary only the no-hit intercept at +10 vs later scheduled M5 steps.

    The phase is elapsed time since the +5 reference, never a realized
    hit time or a count of open steps. Supply earlier TRAIN counts only.
    """

    def __init__(self, hidden_width, counts, by_lead):
        super().__init__(hidden_width, counts)
        shared_time_support(by_lead)
        _need(
            by_lead.device == counts.device
            and by_lead.double().sum() < 2**53
            and torch.equal(by_lead.sum(0), counts),
            "TIMING_COUNTS",
        )
        self.register_buffer(
            "phase_counts", torch.stack((by_lead[0], by_lead[1:].sum(0)))
        )
        self.base_logits = self._prior_logits()

    def _prior_logits(self):
        groups = self.phase_counts
        _need(
            groups.dtype == torch.int64
            and groups.shape == (2, K)
            and (groups >= 0).all()
            and (groups[:, 0] > 0).all()
            and (groups[:, 1:].sum(1) > 0).all()
            and torch.equal(groups.sum(0), self.train_counts),
            "TIMING_SUPPORT",
        )
        # Adjust the pooled float32 odds. All three hit logits stay bitwise
        # identical, even when the direction probabilities are nearly tied.
        pooled = super()._prior_logits()
        odds = groups[:, 0].double() / groups[:, 1:].sum(1).double()
        total = self.train_counts.double()
        shift = (odds / (total[0] / total[1:].sum())).log()
        base = pooled.expand(H - 1, K).clone()
        base[0, 0] = pooled[0].double() + shift[0]
        base[1:, 0] = pooled[0].double() + shift[1]
        return base


def _clock(opened):
    _need(
        isinstance(opened, torch.Tensor)
        and opened.dtype == torch.bool
        and opened.ndim == 2
        and opened.shape[0] > 0
        and opened.shape[1] == H,
        "WEEKLY_AXIS",
    )
    return opened[:, :1] & opened[:, 1:]


def _forecast(logits, opened):
    scheduled = _clock(opened)
    _need(
        isinstance(logits, torch.Tensor)
        and logits.shape == (*scheduled.shape, K)
        and logits.dtype in (torch.float32, torch.float64)
        and logits.device == opened.device,
        "LOGIT_AXIS",
    )
    return scheduled


def cumulative(logits, opened):
    """Pure float64 kernel. Caller supplies only the declared issue-time clock.

    +5 is the reference, so has no risk step. A closed reference yields only the
    identity vector. The public forecast_at_issue also returns its validity.
    """
    scheduled = _forecast(logits, opened)
    safe = torch.where(scheduled[..., None], logits, 0.0).double()
    _need(torch.isfinite(safe).all(), "OPEN_LOGIT")
    step = F.softmax(safe, dim=-1)
    survive = torch.where(scheduled, step[..., 0], 1.0)
    one = torch.ones_like(survive[:, :1])
    remaining = torch.cat((one, survive.cumprod(1)), dim=1)
    mass = torch.where(scheduled[..., None], step[..., 1:], 0.0)
    first = (remaining[:, :-1, None] * mass).cumsum(1)
    first = torch.cat((torch.zeros_like(first[:, :1]), first), dim=1)
    return torch.cat((remaining[..., None], first), dim=-1)


def forecast_at_issue(logits, issue_ns):
    """Use the existing manifest weekly clock. No observed coverage is an input."""
    if isinstance(issue_ns, torch.Tensor):
        issue_ns = issue_ns.detach().cpu().numpy()
    opened = hit.declared_open_mask(issue_ns, HORIZONS)
    _need((issue_ns + H * hit.TICK_NS < hit.TEST_START_NS).all(), "PRETEST_ONLY")
    clock = torch.tensor(opened, dtype=torch.bool, device=logits.device)
    return cumulative(logits, clock), clock[:, 0]


def _observed(end, outcome, opened):
    """end is the last known inclusive ORIGINAL lead, counted from one.

    -1 is a censored prefix, 0 means complete with no hit, 1..3 mark an exact
    event at end. A known prefix may end on a closed step but a hit cannot.
    """
    scheduled = _clock(opened)
    _need(
        all(
            isinstance(x, torch.Tensor)
            and x.dtype == torch.int64
            and x.device == opened.device
            and x.shape == (len(opened),)
            for x in (end, outcome)
        ),
        "LABEL_AXIS",
    )
    event = (outcome > 0) & (outcome < K)
    _need(
        (
            (end >= 0)
            & (end <= H)
            & (
                ((outcome == -1) & (end < H))
                | ((outcome == 0) & (end == H))
                | (event & (end >= 2))
            )
            & (opened[:, 0] | (end < 2))
        ).all(),
        "INCLUSIVE_END",
    )
    lead = torch.arange(2, H + 1, device=opened.device)
    use = scheduled & (lead <= end[:, None])
    exact = event[:, None] & (lead == end[:, None])
    _need(not (exact & ~use).any(), "CLOSED_HIT")
    return use, torch.where(exact, outcome[:, None], 0)


def exposure_counts(end, outcome, opened):
    """Count known risk steps by outcome. An unobserved prefix contributes zero."""
    use, labels = _observed(end, outcome, opened)
    return torch.bincount(labels[use], minlength=K)


def prefix_nll(logits, end, outcome, opened, *, nominal_batch_rows):
    """Sum of observed categorical NLL divided by the declared nominal batch.

    Empty support produces differentiable zero. Any later optimizer must skip
    the entire step on such a batch. The tail never changes the denominator.
    """
    _forecast(logits, opened)
    _need(
        type(nominal_batch_rows) is int and nominal_batch_rows >= len(logits),
        "NOMINAL_BATCH",
    )
    use, labels = _observed(end, outcome, opened)
    active = logits[use].double()
    _need(torch.isfinite(active).all(), "OBSERVED_LOGIT")
    if not len(active):
        return active.sum()
    return F.cross_entropy(active, labels[use], reduction="sum") / nominal_batch_rows
