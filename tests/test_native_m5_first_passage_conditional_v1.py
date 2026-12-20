"""No payloads. Differentiate the actual trainable heads, including both endpoints."""

import pytest
import torch
from torch.nn import functional as F

from gx1.audit import native_m5_first_passage_training_v1 as trainer
from gx1.models import native_m5_first_passage_conditional_v1 as alt
from gx1.models import native_m5_first_passage_risk_v1 as risk


COUNTS = torch.tensor([128043, 130279, 130304, 19622])
X = torch.tensor([[1.0, -0.35, 0.6]])


def model():
    head = alt.ConditionalPassageReadout(3, COUNTS)
    with torch.no_grad():
        head.weight.copy_(torch.arange(18).view(6, 3) / 25 - 0.4)
        head.bias.copy_(torch.tensor([0.25, -0.4, 0.7, -0.6, 0.2, -0.8]))
    return head


def clock(n):
    return torch.ones(n, risk.H, dtype=torch.bool)


@pytest.mark.parametrize("code", [-1, 3])
@pytest.mark.parametrize("gap", [-0.08534155249, 0.08534155249])
def test_free_logit_contrast_on_unknown_side(code, gap):
    joint = risk.SharedTimePassageReadout(3, COUNTS)
    with torch.no_grad():
        change = (gap - float(joint.base_logits[1] - joint.base_logits[2])) / 2
        joint.weight[1, 0] = change
        joint.weight[2, 0] = -change
    z = joint(X)
    loss = risk.prefix_nll(
        z, torch.tensor([2]), torch.tensor([code]), clock(1), nominal_batch_rows=1
    )
    gw, gb = torch.autograd.grad(loss, (joint.weight, joint.bias))
    p = z[0, 0].double().softmax(0)
    assert abs(float(gb[1] - gb[2])) > 0.02
    assert float(gb[1] - gb[2]) == pytest.approx(
        float((p[1] - p[2]).detach()), abs=1e-7
    )
    # Check both FP32 products before subtraction, in the linear layer's order.
    assert torch.equal(gw[1:3], gb[1:3, None] * X)
    assert float(gw[1, 0] - gw[2, 0]) == float(gb[1] - gb[2])


@pytest.mark.parametrize(
    "end,code",
    [
        (0, -1),
        (1, -1),
        (2, -1),
        (11, -1),
        (288, 0),
        (2, 3),
        (8, 3),
        (288, 3),
        (2, 1),
        (6, 2),
        (288, 1),
    ],
)
def test_actual_parameter_support(end, code):
    h = model()
    x = X.clone().requires_grad_()
    opened = clock(1)
    if end == 0:
        opened[:] = False
    if end > 4:
        opened[0, 2] = False
    z = h(x)
    a, b = torch.tensor([end]), torch.tensor([code])
    loss = alt.prefix_nll(z, a, b, opened, nominal_batch_rows=256)
    assert loss.item() == pytest.approx(
        risk.prefix_nll(z, a, b, opened, nominal_batch_rows=256).item(), abs=1e-12
    )
    weight, bias, shared = torch.autograd.grad(loss, (h.weight, h.bias, x))
    assert bool(shared.count_nonzero()) == (end >= 2)
    for gradient in (weight, bias):
        assert bool(gradient[0::3].count_nonzero()) == (end >= 2)
        assert bool(gradient[1::3].count_nonzero()) == (code in (1, 2, 3))
        assert bool(gradient[2::3].count_nonzero()) == (code in (1, 2))
        if end == 2:
            assert not gradient[3:].count_nonzero()
        if end > 2:
            assert gradient[3].count_nonzero()
    if code in (1, 2):
        assert (bias[2] < 0).item() == (code == 1)
        assert bool(bias[5].count_nonzero()) == (end > 2)


def test_matched_initial_rng_and_cdf():
    before = torch.get_rng_state()
    joint = risk.SharedTimePassageReadout(3, COUNTS)
    h = alt.ConditionalPassageReadout(3, COUNTS)
    assert torch.equal(before, torch.get_rng_state()) and torch.equal(
        h.base_logits, joint.base_logits
    )
    assert alt.MODEL_FUNCTION != risk.SHARED_FUNCTION
    x = X.repeat(3, 1)
    c = clock(3)
    c[1, 1:5] = False
    c[2, :] = False
    z = h(x)
    torch.testing.assert_close(z, joint(x).double().log_softmax(-1), atol=2e-15, rtol=0)
    torch.testing.assert_close(
        risk.cumulative(z, c), risk.cumulative(joint(x), c), atol=2e-15, rtol=0
    )
    with pytest.raises(RuntimeError, match="size mismatch"):
        h.load_state_dict(joint.state_dict(), strict=True)


def test_side_only_moves_unique_direction_and_not_hit_time_or_same_bar_mass():
    h = model()
    c = clock(1)
    c[0, 3:7] = False
    a = h(X)
    with torch.no_grad():
        h.weight[2::3, 0].add_(1.0)
    b = h(X)
    x, y = risk.cumulative(a, c), risk.cumulative(b, c)
    assert y[0, 1, 1] > x[0, 1, 1]
    torch.testing.assert_close(x[:, :, [0, 3]], y[:, :, [0, 3]], atol=2e-15, rtol=0)
    torch.testing.assert_close(
        x[:, :, 1:3].sum(-1), y[:, :, 1:3].sum(-1), atol=2e-15, rtol=0
    )
    assert torch.equal(a[:, :, [0, 3]], b[:, :, [0, 3]])
    with torch.no_grad():
        h.bias[0::3].add_(1.0)
        h.bias[1::3].sub_(0.7)
    z = h(X)
    torch.testing.assert_close(
        z[:, :, 1] - z[:, :, 2], b[:, :, 1] - b[:, :, 2], atol=2e-15, rtol=0
    )


def test_mixed_support_matches_independent_binary_loss_and_gradients():
    h = model()
    x = X.repeat(6, 1).requires_grad_()
    c = clock(6)
    c[2, 1] = False
    c[5, :] = False
    end = torch.tensor([2, 6, 4, 9, 288, 0])
    y = torch.tensor([1, 3, 2, -1, 0, -1])
    z = h(x)
    actual = alt.prefix_nll(z, end, y, c, nominal_batch_rows=256)
    base = h.base_logits.double().exp()
    odds = torch.stack(
        (
            (base[1:].sum() / base[0]).log(),
            (base[3] / base[1:3].sum()).log(),
            (base[1] / base[2]).log(),
        )
    )
    early, late = F.linear(x, h.weight, h.bias).double().chunk(2, dim=-1)
    independent = 0.0
    for i in range(len(end)):
        for lead in range(2, int(end[i]) + 1):
            if not c[i, lead - 1]:
                continue
            t, s, d = odds + late[i] + (early[i] - late[i]) / (lead - 1)
            event = lead == int(end[i]) and y[i] > 0
            independent = independent + F.softplus(-t if event else t)
            if event:
                independent = independent + F.softplus(-s if y[i] == 3 else s)
                if y[i] != 3:
                    independent = independent + F.softplus(-d if y[i] == 1 else d)
    expected = independent / 256
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=0)
    params = h.weight, h.bias, x
    for left, right in zip(
        torch.autograd.grad(actual, params),
        torch.autograd.grad(expected, params),
        strict=True,
    ):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)
    pieces = sum(
        alt.prefix_nll(
            z[i : i + 1],
            end[i : i + 1],
            y[i : i + 1],
            c[i : i + 1],
            nominal_batch_rows=256,
        )
        for i in range(len(x))
    )
    torch.testing.assert_close(actual, pieces, rtol=0, atol=1e-13)


def test_invalid_masses_extreme_logits_and_censoring():
    h = model()
    with torch.no_grad():
        h.bias.copy_(torch.tensor([900.0, -900.0, 900.0, -900.0, 900.0, -900.0]))
    c = clock(1)
    end, y = torch.tensor([2]), torch.tensor([2])
    z = h(X)
    assert alt.prefix_nll(z, end, y, c, nominal_batch_rows=1) > 800
    with pytest.raises(ValueError, match="NORMALIZED_MASS"):
        alt.prefix_nll(z + 1.0, end, y, c, nominal_batch_rows=1)
    with pytest.raises(ValueError, match="NOMINAL_BATCH"):
        alt.prefix_nll(z, end, y, c, nominal_batch_rows=0)
    c[0, 1] = False
    with pytest.raises(ValueError, match="CLOSED_HIT"):
        alt.prefix_nll(z, end, y, c, nominal_batch_rows=1)
    h.base_logits.add_(0.1)
    with pytest.raises(ValueError, match="PRIOR_BINDING"):
        h(X)


@pytest.mark.parametrize(
    "up,down,joint_delta,conditional_delta",
    [
        (84, 80, 4e-4, 2e-4),
        (105, 100, 0.0, 2e-4),
        (80, 84, -4e-4, -2e-4),
        (100, 105, 0.0, -2e-4),
        # Pooled TRAIN odds start slightly below even. A tie can overshoot.
        (128, 128, 0.0, 1.99958e-4),
    ],
)
def test_initial_adamw_margin_at_fixed_side_share(
    up, down, joint_delta, conditional_delta
):
    """Synthetic +10 only. Compute first-step proposals without any optimizer step."""
    n = trainer.a.B
    assert n == 256 and trainer.MICRO == 32
    x = torch.zeros(n, 128)
    x[:, 0] = 1
    c = clock(n)
    end = torch.full((n,), 2)
    y = torch.tensor([1] * up + [2] * down + [-1] * (n - up - down))

    def proposal(head, score):
        weight, bias = torch.zeros_like(head.weight), torch.zeros_like(head.bias)
        for start in range(0, n, trainer.MICRO):
            sl = slice(start, start + trainer.MICRO)
            loss = score(head(x[sl]), end[sl], y[sl], c[sl], nominal_batch_rows=n)
            w, b = torch.autograd.grad(loss, (head.weight, head.bias))
            weight += w
            bias += b
        assert torch.stack([weight.norm(), bias.norm()]).norm() + 1e-6 < trainer.CLIP
        assert not weight[:, 1:].count_nonzero()
        torch.testing.assert_close(weight[:, 0], bias, rtol=0, atol=5e-7)
        # With zero initial parameters and moments, the bias-corrected AdamW
        # proposal for each coordinate reduces to -lr * g / (abs(g) + eps).
        g = torch.stack((weight[:, 0], bias)).double()
        move = -trainer.OPT["lr"] * g / (g.abs() + trainer.OPT["eps"])
        assert not any(p.count_nonzero() for p in head.parameters())
        return move.sum(0)

    joint = risk.SharedTimePassageReadout(128, COUNTS)
    conditional = alt.ConditionalPassageReadout(128, COUNTS)
    orig = proposal(joint, risk.prefix_nll)
    new = proposal(conditional, alt.prefix_nll)
    assert float(orig[1] - orig[2]) == pytest.approx(joint_delta, abs=1e-9)
    assert float(new[2]) == pytest.approx(conditional_delta, abs=1e-9)
    if up == down:
        base = conditional.base_logits.double()
        assert -new[2] < base[1] - base[2] < 0
