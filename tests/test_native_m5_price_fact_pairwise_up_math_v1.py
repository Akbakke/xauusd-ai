"""Focused checks for the compact native conditional-UP optimizer contrast."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn.functional import softplus

from gx1.audit import native_m5_price_fact_pairwise_up_math_v1 as work


FIT_ROWS, TRAIN_M = 354550, 17_000_003


def _batch():
    hidden = torch.zeros((6, work.HIDDEN_WIDTH), dtype=torch.float32)
    hidden[:, :2] = torch.tensor([[-2, 3], [1, 0], [2, -2], [1, 1], [-1, -3], [4, -4]], dtype=torch.float32)
    x = float("nan")
    net = torch.tensor([[1, 1, 0, x, -1], [-1, 2, 0, x, -2], [2, x, 0, x, 2],
                        [0, 0, -1, x, x], [x, 1, x, x, 1], [-2, 0, 0, x, 0]], dtype=torch.float64)
    return hidden, net, torch.isfinite(net)


def _head():
    head = nn.Linear(work.HIDDEN_WIDTH, len(work.LEAD_MINUTES), device="cpu", dtype=torch.float32)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor([-0.25, 0.25, 2, -2, 0.5], dtype=torch.float32))
    return head


def _grad(head, hidden, net, known, *, candidate):
    return work.gradients(head, hidden, net, known, fit_rows=FIT_ROWS, train_m=TRAIN_M, candidate=candidate)


def _step(head, optimizer, hidden, net, known, *, candidate, expected_update=True):
    return work.step(head, optimizer, hidden, net, known, fit_rows=FIT_ROWS, train_m=TRAIN_M,
                     candidate=candidate, expected_update=expected_update)


def test_ordinary_mask_gradient_and_independent_pairwise_loss_oracle():
    hidden, net, known = _batch()
    head = _head()
    with torch.no_grad():
        head.weight[:, :2] = torch.tensor([[0.5, -0.25], [0, 0.25], [-0.5, 0], [0.25, 0], [0.25, 0.5]])
    ordinary = _grad(head, hidden, net, known, candidate=False)
    candidate = _grad(head, hidden, net, known, candidate=True)
    scale = FIT_ROWS / work.BATCH_ROWS / TRAIN_M
    with torch.no_grad():
        u = head(hidden).to(torch.float64)
        residual = torch.zeros_like(u)
        residual[known & (net > 0)] = -torch.sigmoid(-u[known & (net > 0)])
        residual[known & (net < 0)] = torch.sigmoid(u[known & (net < 0)])
        ordinary_logit_grad = (residual * scale).to(torch.float32)
    torch.testing.assert_close(ordinary["weight"], ordinary_logit_grad.T @ hidden)
    torch.testing.assert_close(ordinary["bias"], ordinary_logit_grad.sum(dim=0))
    assert torch.equal(ordinary["bias"], candidate["bias"])
    assert ordinary["ordinary_loss"] == candidate["ordinary_loss"]
    assert candidate["known_nonzero"] == [4, 3, 1, 0, 4]
    assert candidate["pair_counts"] == [4, 0, 0, 0, 4]
    assert candidate["mixed_leads"] == [work.LEAD_MINUTES[0], work.LEAD_MINUTES[-1]]
    assert torch.equal(ordinary["weight"][1:4], candidate["weight"][1:4])
    assert not torch.equal(ordinary["weight"][[0, 4]], candidate["weight"][[0, 4]])

    for lead in (0, 4):
        up = hidden[known[:, lead] & (net[:, lead] > 0)].to(torch.float64)
        down = hidden[known[:, lead] & (net[:, lead] < 0)].to(torch.float64)
        weight = head.weight[lead].detach().to(torch.float64).requires_grad_()
        comparisons = torch.stack([softplus((negative - positive) @ weight) for positive in up for negative in down])
        loss = scale * (len(up) + len(down)) * comparisons.mean()
        (oracle,) = torch.autograd.grad(loss, weight)
        torch.testing.assert_close(candidate["weight"][lead], oracle.to(torch.float32), atol=1e-10, rtol=1e-6)
    assert head.weight.grad is head.bias.grad is None and not hidden.requires_grad


def test_common_adamw_clip_matches_direct_ordinary_and_pair_updates():
    hidden, net, known = _batch()
    hidden = hidden * 1_000_000
    for candidate in (False, True):
        actual = _head()
        reference = deepcopy(actual)
        actual_optimizer = work.build_optimizer(actual)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), **work.ADAMW_OPTIONS)
        report = _grad(reference, hidden, net, known, candidate=candidate)
        reference.weight.grad, reference.bias.grad = report["weight"], report["bias"]
        expected_norm = nn.utils.clip_grad_norm_(reference.parameters(), work.CLIP_NORM, error_if_nonfinite=True)
        expected_clip = float((work.CLIP_NORM / (expected_norm + 1e-6)).clamp(max=1))
        reference_optimizer.step()
        proof = _step(actual, actual_optimizer, hidden, net, known, candidate=candidate)
        assert proof["optimizer_update_applied"] and 0 < proof["applied_clip_scale"] == expected_clip < 1
        assert proof["preclip_total_norm"] == float(expected_norm)
        assert torch.equal(actual.weight, reference.weight) and torch.equal(actual.bias, reference.bias)
        assert actual.weight.grad is actual.bias.grad is None


def test_scheduled_unknown_packet_retains_adamw_state_transition_and_skip():
    hidden, net, known = _batch()
    head = _head()
    optimizer = work.build_optimizer(head)
    _step(head, optimizer, hidden, net, known, candidate=True)
    before = head.weight.detach().clone()
    unknown = torch.full_like(net, float("nan"))
    missing = torch.zeros_like(known)
    skipped = _step(head, optimizer, hidden, unknown, missing, candidate=True, expected_update=False)
    assert not skipped["optimizer_update_applied"] and skipped["applied_clip_scale"] is None
    assert torch.equal(head.weight, before) and int(optimizer.state[head.weight]["step"]) == 1

    applied = _step(head, optimizer, hidden, unknown, missing, candidate=True)
    assert applied["optimizer_update_applied"] and applied["ordinary_loss"] == applied["preclip_total_norm"] == 0.0
    assert applied["mixed_leads"] == [] and applied["known_nonzero"] == [0] * 5
    assert not torch.equal(head.weight, before) and int(optimizer.state[head.weight]["step"]) == 2
