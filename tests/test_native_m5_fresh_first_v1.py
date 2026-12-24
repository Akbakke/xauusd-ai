"""Fresh first side and both hourly touches, synthetic rows only."""

import math

import pytest
import torch

from gx1.models.native_m5_fresh_first_v1 import (
    FreshFirst,
    FreshTouch,
    first_nll,
    touch_brier,
)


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
    from gx1.audit import native_m5_post_hit_h1_touch_v1 as touch

    rows = np.arange(8) * 13
    prices = np.full((104, 4), 100.0)
    z["observed"] = np.maximum(z["first"], 0)
    for i, (u, d) in enumerate(z["observed"]):
        if u:
            prices[rows[i] + u, 1] = 102
        if d:
            prices[rows[i] + d, 2] = 98
    atr = np.full(len(prices), 2.0)
    labels = touch.targets(z, rows, prices, atr)
    assert labels.tolist() == [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
        [1, 1],
        [1, 1],
        [-1, -1],
        [-1, -1],
    ]
    assert touch.support(labels) == [2, 1, 1, 1, 3]
    prices[rows[2] + 12, 2] = 98.01
    with pytest.raises(ValueError, match="TOUCH_CROSSINGS"):
        touch.targets(z, rows, prices, atr)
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


def test_fresh_touch_independent_priors_and_detached_control():
    x = torch.tensor([[1.0, -2.0], [2.0, 1.0]], requires_grad=True)
    y = torch.tensor([[1, 1], [0, 0]])
    rng = torch.get_rng_state()
    head = FreshTouch(2, torch.tensor([[3, 1], [2, 2]]))
    assert not head.weight.count_nonzero() and not head.bias.count_nonzero()
    start = head(x, shared=True)
    torch.testing.assert_close(start.sigmoid(), torch.tensor([[0.25, 0.5]] * 2))
    assert not torch.autograd.grad(start.sum(), x)[0].count_nonzero()
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))

    def probe(shared):
        logits = head(x, shared=shared)
        loss = touch_brier(logits, y, nominal_batch_rows=8)
        return logits, *torch.autograd.grad(
            loss, (head.weight, head.bias, x), allow_unused=True
        )

    control, trial = probe(False), probe(True)
    assert all(torch.equal(a, b) for a, b in zip(control[:3], trial[:3], strict=True))
    torch.testing.assert_close(trial[0], start + x)
    assert control[3] is None and trial[3].count_nonzero() == 4
    torch.testing.assert_close(trial[1], trial[3].T @ x)
    torch.testing.assert_close(trial[2], trial[3].sum(0))
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_touch_brier_both_neither_mirror_and_masked_tail(dtype):
    x = torch.tensor(
        [[1, 0], [-1, 2], [0, 3], [2, -2], [math.nan, math.inf]],
        dtype=dtype,
        requires_grad=True,
    )
    y = torch.tensor([[1, 1], [0, 0], [1, 0], [0, 1], [-1, -1]])
    loss = touch_brier(x, y, nominal_batch_rows=256)
    p = x[:4].double().sigmoid()
    residual = p - y[:4]
    torch.testing.assert_close(loss, residual.square().sum() / 512, atol=1e-15, rtol=0)
    grad = torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(grad[:4], (residual * p * (1 - p) / 256).to(dtype))
    assert not grad[-1].count_nonzero()
    mirror = touch_brier(x.flip(1), y.flip(1), nominal_batch_rows=256)
    torch.testing.assert_close(mirror, loss)
    empty = touch_brier(x[-1:], y[-1:], nominal_batch_rows=256)
    assert empty.item() == 0 and not torch.autograd.grad(empty, x)[0].count_nonzero()


def test_fresh_touch_rejects_missing_class_partial_mask_and_bad_observations():
    for counts in (
        torch.tensor([[1, 1], [2, 0]]),
        torch.ones(2, 2),
        torch.ones(2, dtype=torch.long),
    ):
        with pytest.raises(ValueError):
            FreshTouch(2, counts)
    for y in ([-1, 0], [1, -1], [2, 0], [0.0, 1.0]):
        with pytest.raises(ValueError):
            touch_brier(torch.zeros(1, 2), torch.tensor([y]), nominal_batch_rows=1)
    with pytest.raises(ValueError):
        touch_brier(
            torch.tensor([[math.inf, 0]]), torch.tensor([[1, 1]]), nominal_batch_rows=1
        )


def test_t75_exact_endpoints_same_bar_and_incomplete_clock():
    import numpy as np
    from gx1.audit import native_m5_post_hit_h1_prefix_v1 as h1
    from gx1.audit import native_m5_post_hit_h1_t75_v1 as t75
    from tests.test_native_m5_rolling_hour_v1 import B, path

    t, prices = path(65)
    rows = np.arange(0, 65, 13)
    atr = np.full(len(t), 2.0)
    prices[1, 1], prices[12, 2] = 101.5, 98.5
    prices[14, 1] = 100.875  # Quiet at half the full ATR, not half the scaled ATR.
    prices[26, 1] = 102.0  # +65 for the quiet row, issue bar for the next.
    atr[26] = 4.0
    prices[29, 1:3] = [103.0, 97.0]
    prices[51, 2] = 98.0
    prices[53, 1] = 102.0
    t[54:] += B
    cutoff = int(t[rows[-1]] + 289 * B)
    z = h1.old.task.targets(t, prices, rows, atr[rows], cutoff=cutoff)
    args = t, prices, rows, atr, cutoff
    labels, audit = h1.t75(*args, z)
    assert labels.tolist() == [[1, 1], [0, 0], [1, 1], [0, 1], [-1, -1]]
    assert audit["full_states"] == [1, 0, 1, 1, 0, 1]
    assert audit["added_up"] == audit["added_down"] == audit["added_either"] == 2
    assert audit["unique_first"] == 2 and audit["incomplete"] == 1
    new, report = t75.retarget(*args, z)
    assert report["target_sha256"] == audit["target_sha256"]
    assert new["first"][0].tolist() == [1, 12] and z["first"][0].tolist() == [0, 0]
    assert (report["full"], report["incomplete"], report["quiet"]) == (4, 1, 1)
    assert (report["up"], report["down"], report["both"], report["neither"]) == (2, 3, 2, 1)
    assert (report["up_down"], report["down_up"], report["ambiguous"]) == (1, 0, 1)
    assert (report["delta_unique"], report["delta_ambiguous"], report["delta_both"]) == (1, 1, 2)
    with pytest.raises(ValueError, match="T75_MATURITY"):
        t75.retarget(t, prices, rows, atr, cutoff - B, z)
    z["first"][3, 1] = 11
    with pytest.raises(ValueError, match="TOUCH75_INCLUSION"):
        h1.t75(*args, z)
    z["first"][3, 1] = 12
    z["seen"][0, 0] = False
    with pytest.raises(ValueError, match="TOUCH75_COVERAGE"):
        h1.t75(*args, z)


def test_t75_reissues_require_two_strict_signs_and_never_cross_years():
    import numpy as np
    from gx1.audit import native_m5_post_hit_h1_score_v1 as h1
    from gx1.audit import native_m5_post_hit_h1_t75_v1 as t75

    years = ("2022", "2023", "2024")
    issue = np.arange(5) * h1.score.hour.task.BAR
    z = dict(
        first=np.array([[1, 0], [0, 1], [1, 0], [1, 1], [0, 1]]),
        state=np.array([1, 2, 1, 5, 2]),
        seen=np.ones((5, 12), bool),
    )
    logits = np.zeros((5, 2, 2))
    logits[0, 0] = [2, 1]
    logits[:3, 1] = [[-1, -2], [1, 2], [2, 1]]
    pairs = t75.rolling_pairs(
        dict.fromkeys(years, dict(issue=issue)),
        dict.fromkeys(years, logits),
        dict.fromkeys(years, z),
    )["2024"]
    assert h1.check_pairs(pairs, dict(up=2, down=2))
    up, down = pairs["up_down"], pairs["down_up"]
    assert (up["opposite_touch"], up["opposite_first"], down["in_year"]) == (2, 1, 1)
    assert up["control"] == dict(first=1, second=0, both=0)
    assert down["control"] == dict(first=0, second=0, both=0)
    assert up["shared"]["both"] == down["shared"]["both"] == 1
    up["opposite_touch"] = 0
    with pytest.raises(ValueError, match="H1_PAIR_COUNTS"):
        h1.check_pairs(pairs, dict(up=2, down=2))
