"""Synthetic first-passage identities. No model training or dataset reads."""

import math

import numpy as np
import pytest
import torch

from gx1.models import native_m5_first_passage_risk_v1 as risk


def clock(n):
    return torch.ones((n, 288), dtype=torch.bool)


def test_prefix_censoring_and_scheduled_step_accounting():
    opened = clock(6)
    opened[1, 1] = False
    opened[4, 0] = False
    end = torch.tensor([2, 4, 3, 3, 0, 288])
    outcome = torch.tensor([1, 2, 3, -1, -1, 0])
    counts = risk.exposure_counts(end, outcome, opened)
    # 0 + 1 + 1 + 2 + 0 + 287 survival steps. Tied bars have their own cell.
    assert counts.tolist() == [291, 1, 1, 1]
    z = torch.zeros(6, 287, 4, requires_grad=True)
    loss = risk.prefix_nll(z, end, outcome, opened, nominal_batch_rows=256)
    assert loss.item() == pytest.approx(294 * math.log(4) / 256)
    (g,) = torch.autograd.grad(loss, z)
    assert (g.abs().sum(-1) > 0).sum(1).tolist() == [1, 2, 2, 2, 0, 287]
    assert g[1, 0].count_nonzero() == 0
    assert g[2, 1, 3] < 0 and g[3, 1, 0] < 0
    # Splitting the batch, including a tail, does not change the total.
    pieces = [
        risk.prefix_nll(z[sl], end[sl], outcome[sl], opened[sl], nominal_batch_rows=256)
        for sl in (slice(None, 5), slice(5, None))
    ]
    assert sum(pieces).item() == pytest.approx(loss.item())


def test_pooled_factory_single_draw_free_readout_and_true_gradient():
    counts = torch.tensor([3, 4, 2, 1])
    expected = torch.tensor([0.3, 0.4, 0.2, 0.1], dtype=torch.float64)
    assert torch.equal(risk.pooled_prior(counts), expected)
    rng = torch.get_rng_state()
    model = risk.FirstPassageReadout(2, counts)
    assert torch.equal(torch.get_rng_state(), rng)
    counts[0] = 1
    hidden = torch.tensor([[1.0, 2.0], [2.0, 1.0]], requires_grad=True)
    logits = model(hidden)
    assert logits.shape == (2, 287, 4)
    assert torch.equal(logits, expected.log().float().expand_as(logits))
    end = torch.tensor([2, 4])
    outcome = torch.tensor([2, -1])
    loss = risk.prefix_nll(logits, end, outcome, clock(2), nominal_batch_rows=2)
    assert loss.item() == pytest.approx(-(math.log(0.2) + 3 * math.log(0.3)) / 2)
    weight, bias, x = torch.autograd.grad(loss, (model.weight, model.bias, hidden))
    assert weight.count_nonzero() > 0 and bias.count_nonzero() > 0
    assert not x.count_nonzero()  # zero residual blocks the initial hidden gradient
    model.base_logits.add_(1)
    with pytest.raises(ValueError, match="PRIOR_BINDING"):
        model(hidden)


def test_joint_cdf_skips_closed_steps_and_absorbs_hit_only_once():
    opened = clock(2)
    opened[0, 2] = False
    opened[1, 0] = False
    z = torch.zeros(2, 287, 4)
    z[0, 1] = torch.nan
    z[1] = torch.nan
    probs = risk.cumulative(z, opened)
    assert probs.shape == (2, 288, 4) and probs.dtype == torch.float64
    assert probs[0, 0].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert probs[0, 1].tolist() == [0.25] * 4
    assert torch.equal(probs[0, 2], probs[0, 1])
    assert probs[0, 3].tolist() == [0.0625, 0.3125, 0.3125, 0.3125]
    assert (probs[1, :, 0] == 1).all()
    assert (probs[:, :, 1:].diff(dim=1) >= 0).all()
    assert (probs[:, :, 0].diff(dim=1) <= 0).all()
    torch.testing.assert_close(
        probs.sum(-1), torch.ones_like(probs[:, :, 0]), rtol=0, atol=1e-14
    )
    z[0, 0] = torch.nan
    with pytest.raises(ValueError, match="OPEN_LOGIT"):
        risk.cumulative(z, opened)


def test_public_clock_masks_weekend_reference_and_rejects_test_overlap():
    # Friday 16:55 and 17:00 EST. The second +5 close is unavailable by schedule.
    axis = np.array(
        ["2025-01-10T21:55", "2025-01-10T22:00"], dtype="datetime64[ns]"
    ).view(np.int64)
    z = torch.zeros(2, 287, 4)
    probabilities, available = risk.forecast_at_issue(z, axis)
    assert available.tolist() == [True, False]
    assert (probabilities[..., 0] == 1).all()
    boundary = np.array(
        [risk.hit.TEST_START_NS - 288 * risk.hit.TICK_NS], dtype=np.int64
    )
    with pytest.raises(ValueError, match="PRETEST_ONLY"):
        risk.forecast_at_issue(z[:1], boundary)


def test_no_support_and_unknown_after_end_never_change_loss():
    z = torch.full((1, 287, 4), torch.nan, requires_grad=True)
    empty = risk.prefix_nll(
        z, torch.tensor([1]), torch.tensor([-1]), clock(1), nominal_batch_rows=1
    )
    assert empty.item() == 0.0
    assert torch.autograd.grad(empty, z)[0].count_nonzero() == 0
    known = z.detach().clone()
    known[0, 0] = torch.tensor([0.0, -1000.0, 0.0, 0.0])
    loss = risk.prefix_nll(
        known, torch.tensor([2]), torch.tensor([1]), clock(1), nominal_batch_rows=1
    )
    assert loss.item() == pytest.approx(1000 + math.log(3))


@pytest.mark.parametrize(
    "end, label", [(0, 0), (1, 1), (287, 0), (288, -1), (289, 1), (3, 4), (3, -2)]
)
def test_invalid_event_or_censoring_cannot_supply_support(end, label):
    with pytest.raises(ValueError, match="INCLUSIVE_END"):
        risk.exposure_counts(torch.tensor([end]), torch.tensor([label]), clock(1))


def test_false_clocks_invalid_counts_and_tail_denominators_rejected():
    end, label = torch.tensor([2]), torch.tensor([3])
    opened = clock(1)
    opened[0, 1] = False
    with pytest.raises(ValueError, match="CLOSED_HIT"):
        risk.exposure_counts(end, label, opened)
    opened[0, 0] = False
    with pytest.raises(ValueError, match="INCLUSIVE_END"):
        risk.exposure_counts(end, label, opened)
    with pytest.raises(ValueError, match="TRAIN_SUPPORT"):
        risk.pooled_prior(torch.tensor([5, 1, 2, 0]))
    with pytest.raises(ValueError, match="NOMINAL_BATCH"):
        risk.prefix_nll(
            torch.zeros(1, 287, 4), end, label, clock(1), nominal_batch_rows=0
        )


def test_shared_interpolation_and_gradient_match_expanded_coefficients():
    counts = torch.tensor([92, 101, 109, 9])
    tied = risk.SharedTimePassageReadout(3, counts)
    separate = risk.FirstPassageReadout(3, counts)
    x = torch.tensor(
        [[0.5, 0.75, -1.25], [1.0, 0.25, 0.5], [1.5, 1.0, 0.5], [1.0, 2.0, 3.0]]
    )
    assert torch.equal(separate(x), tied(x))
    times = torch.arange(1, 288, dtype=torch.float32)
    mix = torch.stack((1 / times, 1 - 1 / times), dim=1)
    with torch.no_grad():
        tied.weight.copy_(torch.arange(24).reshape(8, 3) / 40.0)
        tied.bias.copy_(torch.arange(8) / 50.0)
        for a, b in zip(tied.parameters(), separate.parameters(), strict=True):
            b.copy_((mix @ a.view(2, -1)).reshape_as(b))
    torch.testing.assert_close(tied(x), separate(x))
    end = torch.tensor([2, 6, 9, 288])
    event = torch.tensor([1, 3, -1, 2])

    def grad(model):
        loss = risk.prefix_nll(model(x), end, event, clock(4), nominal_batch_rows=256)
        return torch.autograd.grad(loss, tuple(model.parameters()))

    for a, b in zip(grad(tied), grad(separate), strict=True):
        torch.testing.assert_close(
            a, (mix.T @ b.reshape(287, -1)).reshape_as(a), atol=2e-6, rtol=2e-5
        )
    with pytest.raises(RuntimeError, match="size mismatch"):
        tied.load_state_dict(separate.state_dict(), strict=True)


def test_shared_temporal_rank_exposes_unsupported_leads():
    rows = torch.zeros((287, 4), dtype=torch.int64)
    rows[0] = torch.tensor([19, 2, 4, 5])
    rows[7] = torch.tensor([12, 1, 1, 0])
    with pytest.raises(ValueError, match="TIME_RANK"):
        risk.shared_time_support(rows)
    rows[9, 3] = 1
    s = risk.shared_time_support(rows)
    assert s["leads_per_class"] == [2] * 4 and sum(s["observed_open_risk"]) == 3
    assert sum(s["complete_classes"]) == 1 and not s["extrapolation_is_observation"]
    with pytest.raises(ValueError, match="SUPPORT_SHAPE"):
        risk.shared_time_support(rows.float())
