"""Fresh first side, synthetic rows only."""

import math

import pytest
import torch

from gx1.models.native_m5_fresh_first_v1 import FreshFirst, first_nll


def test_fresh_first_prior_and_paired_gradient_path():
    hidden = torch.tensor([[1.0, 2.0], [-1.0, 1.0], [4.0, 3.0]], requires_grad=True)
    side = torch.tensor([0, 1, -1])
    rng = torch.get_rng_state()
    head = FreshFirst(2, torch.tensor([3, 1]))
    assert torch.equal(rng, torch.get_rng_state())
    assert not head.weight.count_nonzero() and not head.bias.count_nonzero()
    assert "base_log_odds" in dict(head.named_buffers())
    start = head(hidden, shared=True)
    torch.testing.assert_close(start, torch.full((3,), -math.log(3)))
    assert torch.equal(start, head(hidden, shared=False))
    loss = first_nll(start, side, nominal_batch_rows=8)
    dw, db, dh = torch.autograd.grad(loss, (head.weight, head.bias, hidden))
    assert not dh.count_nonzero()
    torch.testing.assert_close(dw, torch.tensor([[1.0, -0.25]]) / 8)
    torch.testing.assert_close(db, torch.tensor([-0.5]) / 8)

    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.5, -0.25]]))

    def probe(shared):
        logit = head(hidden, shared=shared)
        loss = first_nll(logit, side, nominal_batch_rows=8)
        return logit, *torch.autograd.grad(
            loss, (head.weight, head.bias, hidden), allow_unused=True
        )

    control, trial = probe(False), probe(True)
    assert all(torch.equal(a, b) for a, b in zip(control[:3], trial[:3], strict=True))
    assert control[3] is None
    residual = (trial[0].sigmoid() - side).masked_fill(side < 0, 0.0)
    torch.testing.assert_close(trial[3], residual[:, None] * head.weight / 8)
    assert trial[3][:2].count_nonzero() and not trial[3][2].count_nonzero()
    assert torch.equal(rng, torch.get_rng_state())


def test_fresh_first_stable_tail_and_unsupported_microbatch():
    logit = torch.tensor([1000.0, -1000.0, 0.0, float("nan")], requires_grad=True)
    side = torch.tensor([0, 1, 0, -1])
    loss = first_nll(logit, side, nominal_batch_rows=256)
    assert loss.item() == pytest.approx((2000 + math.log(2)) / 256)
    (grad,) = torch.autograd.grad(loss, logit)
    torch.testing.assert_close(grad, torch.tensor([1.0, -1.0, 0.5, 0.0]) / 256)
    empty = first_nll(logit[-1:], side[-1:], nominal_batch_rows=256)
    assert (
        empty.item() == 0 and not torch.autograd.grad(empty, logit)[0].count_nonzero()
    )


def test_fresh_first_rejects_invalid_labels_and_missing_prior_support():
    with pytest.raises(ValueError):
        FreshFirst(2, torch.tensor([3, 0]))
    for side in (torch.tensor([2]), torch.tensor([-2]), torch.tensor([0.0])):
        with pytest.raises(ValueError):
            first_nll(torch.zeros(1), side, nominal_batch_rows=256)
    with pytest.raises(ValueError):
        first_nll(
            torch.tensor([float("nan")]), torch.tensor([0]), nominal_batch_rows=256
        )


def test_fresh_prefix_full_tie_missing_neither_and_order():
    import numpy as np
    from gx1.audit import native_m5_post_hit_fresh_prefix_v1 as q

    z = dict(
        seen=np.ones((8, 12), bool),
        state=np.array([0, 1, 2, 3, 4, 5, 1, -1]),
        first=np.array(
            [[0, 0], [2, 0], [0, 12], [1, 12], [6, 2], [3, 3], [1, 0], [-1, 4]]
        ),
    )
    z["seen"][6:, 4] = False
    assert q.sides(z).tolist() == [-1, 1, 0, 1, 0, -1, -1, -1]
    z["first"][3] = [12, 1]
    with pytest.raises(ValueError, match="PREFIX_FIRST"):
        q.sides(z)


def test_fresh_prefix_visits_check_every_tail_and_prior():
    import numpy as np
    from gx1.audit import native_m5_post_hit_fresh_prefix_v1 as q

    side = np.array([1, 0, 1, -1] * 64 + [-1, -1, 0], dtype=np.int8)
    plan = [
        dict(year=2021, first=2, stop=260, rows=258, batches=2, tail=2),
        dict(year=2022, first=260, stop=261, rows=1, batches=1, tail=1),
    ]
    r = q.check_batches(side, plan)
    assert (r["batches"], r["rows"], r["tails"], r["masked"]) == (3, 259, [2, 1], 66)
    assert r["prior_up"] == 128 / 193
    assert r["max_gradient_error"] <= 1e-14
    assert q.check_batches(side[:-1], plan[:1])["prior_up"] == 2 / 3
    with pytest.raises(ValueError, match="PREFIX_SUPPORT"):
        q.check_batches(side[:-1], plan)
    with pytest.raises(ValueError, match="PREFIX_ORDER"):
        q.check_batches(side, [dict(plan[0], tail=1), plan[1]])
