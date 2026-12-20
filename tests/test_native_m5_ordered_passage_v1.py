"""Synthetic paths only. No checkpoint, source prices, fit or optimizer."""

import itertools
import math

import numpy as np
import pytest
import torch

from gx1.models import native_m5_first_passage_risk_v1 as risk
from gx1.models import native_m5_ordered_passage_v1 as model

H = risk.H


def clock(n=1):
    return torch.ones((n, H), dtype=torch.bool)


def test_ordered_distribution_by_path_enumeration():
    # Independently sum every possible first time and later opposite time.
    opened = clock()
    opened[:, 3] = False
    opened[:, 7:] = False
    first = (
        torch.arange((H - 1) * 4, dtype=torch.float64).remainder(7).reshape(1, H - 1, 4)
        / 3
    )
    second = (
        torch.arange((H - 2) * 2, dtype=torch.float64)
        .remainder(13)
        .reshape(1, H - 2, 2)
        / 5
        - 1
    )
    p = first[0].softmax(-1)
    q = second[0].sigmoid()
    pred = model.distribution(first, second, opened)[0]
    for k in range(8):
        bars = [i for i in range(1, k + 1) if opened[0, i]]
        expected = torch.zeros(6, dtype=torch.double)
        expected[0] = math.prod(float(p[i - 1, 0]) for i in bars)
        for start in bars:
            survive = math.prod(float(p[i - 1, 0]) for i in bars if i < start)
            expected[3] += survive * p[start - 1, 3]
            for side in range(2):
                first_mass = survive * p[start - 1, 1 + side]
                later = [i for i in bars if i > start]
                expected[1 + side] += first_mass * math.prod(
                    float(1 - q[i - 2, side]) for i in later
                )
                for stop in later:
                    expected[4 + side] += (
                        first_mass
                        * math.prod(
                            float(1 - q[i - 2, side]) for i in later if i < stop
                        )
                        * q[stop - 2, side]
                    )
        torch.testing.assert_close(pred[k], expected, rtol=0, atol=1e-14)
    assert pred[:2, 4:].count_nonzero() == 0
    assert torch.equal(pred[2], pred[3])
    assert torch.equal(pred[6], pred[-1])


@pytest.mark.parametrize("scale", [0.0, 1.0, 1000.0])
def test_first_probability_is_conserved_even_with_weekend_or_extreme_logits(scale):
    g = torch.Generator().manual_seed(7)
    first = torch.randn(4, H - 1, 4, generator=g) * scale
    second = torch.randn(4, H - 2, 2, generator=g) * scale
    opened = clock(4)
    opened[1, 0] = False
    opened[2, 1:4] = False
    opened[3, 20:50] = False
    first[1] = torch.nan
    second[1] = torch.nan
    second[2, :3] = torch.nan
    second[3, 18:48] = torch.nan
    before = risk.cumulative(first, opened)
    p = model.distribution(first, second, opened)
    assert p.shape == (4, H, 6) and p.dtype == torch.double and (p >= 0).all()
    merged = torch.cat((p[:, :, :1], p[:, :, 1:3] + p[:, :, 4:], p[:, :, 3:4]), 2)
    torch.testing.assert_close(merged, before, rtol=0, atol=2e-14)
    torch.testing.assert_close(
        p.sum(-1), torch.ones_like(p[:, :, 0]), rtol=0, atol=3e-14
    )
    assert (p[:, :, 4:].diff(dim=1) >= 0).all() and not p[2, :5, 4:].any()
    second[0, 0] = torch.nan
    with pytest.raises(ValueError, match="OPEN_LOGIT"):
        model.distribution(first, second, opened)


def test_public_clock_rejects_test_and_never_needs_the_first_observation():
    axis = np.array(
        ["2023-01-10T20:00", "2023-01-13T22:00"], dtype="datetime64[ns]"
    ).view(np.int64)
    first = torch.zeros(2, H - 1, 4)
    second = torch.zeros(2, H - 2, 2)
    p, mask = model.forecast_at_issue(first, second, axis)
    assert mask.tolist() == [True, False] and p[1, :, 0].eq(1).all()
    assert p[0, 2, 4:].tolist() == [0.125, 0.125]
    second[0, 1:] = 50
    q, _ = model.forecast_at_issue(first, second, torch.tensor(axis))
    assert torch.equal(p[:, :3], q[:, :3]) and not torch.equal(p[:, 3], q[:, 3])
    boundary = np.array([risk.hit.TEST_START_NS - H * risk.hit.TICK_NS], dtype=np.int64)
    with pytest.raises(ValueError, match="PRETEST_ONLY"):
        model.forecast_at_issue(first[:1], second[:1], boundary)


def test_tiny_survival_and_new_arrivals_do_not_cancel():
    f = torch.full((1, H - 1, 4), -1000.0)
    f[:, :, 0] = 0
    f[:, 0, 1] = 0
    f[:, 1, 1] = -40
    z = torch.full((1, H - 2, 2), 40.0)
    p = model.distribution(f, z, clock())
    # Half survives as UP only with a tiny probability. The other half can just arrive.
    assert float(p[0, 2, 1]) == pytest.approx(math.exp(-40), abs=0, rel=1e-14)


def test_known_no_hit_includes_scheduled_closure_before_a_gap():
    opened = clock()
    opened[0, 2] = False
    present = opened.clone()
    present[0, 3] = False
    codes = torch.full((1, H - 1), -1, dtype=torch.long)
    codes[0, 0] = 0
    args = (torch.tensor([-1]), opened, present, codes)
    assert not model.observed(torch.tensor([3]), *args)[0].any()
    with pytest.raises(ValueError, match="SECOND_END"):
        model.observed(torch.tensor([2]), *args)


def cases():
    # Independently construct prefixes using an explicit scalar walk.
    patterns = list(itertools.product((-2, -1, 0, 1, 2, 3), repeat=3))
    n = len(patterns)
    opened = clock(n)
    present = clock(n)
    codes = torch.full((n, H - 1), -1, dtype=torch.long)
    opened[:, 4:] = False
    present[:, 4:] = False
    end = torch.zeros(n, dtype=torch.long)
    outcome = torch.full_like(end, -1)
    risk_mask = torch.zeros(n, H - 2, 2, dtype=torch.bool)
    hits = torch.zeros_like(risk_mask)
    for i, row in enumerate(patterns):
        lost = False
        stop = False
        for k, value in enumerate(row, 1):
            opened[i, k] = value != -2
            present[i, k] = value >= 0
            lost |= value == -1
            if not lost and value == -2 and outcome[i] < 0 and end[i] > 0:
                end[i] = k + 1
            if lost or value < 0:
                continue
            codes[i, k - 1] = value
            if outcome[i] < 0:
                end[i] = k + 1
                if value:
                    outcome[i] = value
            elif outcome[i] != 3 and not stop:
                side = int(outcome[i])
                risk_mask[i, k - 2, side - 1] = True
                if value in (3, 3 - side):
                    hits[i, k - 2, side - 1] = True
                    stop = True
        if outcome[i] < 0 and not lost and end[i] > 0:
            end[i] = H
            outcome[i] = 0
    return (end, outcome, opened, present, codes), risk_mask, hits


def test_216_short_histories_and_exact_gradient_signs():
    args, mask, events = cases()
    use, hit = model.observed(*args)
    assert torch.equal(use, mask) and torch.equal(hit, events)
    z = torch.zeros_like(mask, dtype=torch.float32)
    z[~mask] = torch.nan
    z.requires_grad_()
    loss = model.second_nll(z, *args, nominal_batch_rows=256)
    assert float(loss.detach()) == pytest.approx(
        int(mask.sum()) * math.log(2) / 256, abs=1e-14
    )
    (grad,) = torch.autograd.grad(loss, z)
    assert torch.equal(grad, (mask.float() * 0.5 - events.float()) / 256)


def examples():
    end = torch.tensor([2, 2, 2, 0, 0, 3])
    side = torch.tensor([1, 2, 3, -1, -1, -1])
    opened = clock(6)
    present = clock(6)
    present[3, 0] = False
    present[4, 1] = False
    present[5, 3] = False
    crossed = torch.zeros(6, H - 1, dtype=torch.long)
    crossed[:3, 0] = side[:3]
    crossed[3:5] = -1
    crossed[5, 2:] = -1
    crossed[0, -1] = 2
    crossed[1, 1] = 3
    return end, side, opened, present, crossed


def test_isolation_late_gradient_restore_and_exact_reference():
    args = examples()
    base = torch.linspace(-3.0, 0.0, 2 * (H - 2)).reshape(-1, 2)
    rng = torch.get_rng_state()
    head = model.OppositeReadout(3, base)
    assert torch.equal(torch.get_rng_state(), rng)
    hidden = torch.arange(18, dtype=torch.float32).reshape(-1, 3).requires_grad_()
    assert torch.equal(head(hidden), base.expand(len(hidden), -1, -1))
    with torch.no_grad():
        head.weight.fill_(0.25)
    second = head(hidden)
    assert torch.equal(second, base + hidden.detach().sum(1)[:, None, None] * 0.25)
    loss = model.second_nll(second, *args, nominal_batch_rows=256)
    g, gw, gb, shared = torch.autograd.grad(
        loss, (second, head.weight, head.bias, hidden), allow_unused=True
    )
    assert shared is None and gw.any() and gb.any()
    assert g[0, -1, 0] < 0 and (g[0, :-1, 0] > 0).all() and not g[0, :, 1].any()
    assert g[1, 0, 1] < 0 and not g[1, 1:].any() and not g[2:].any()
    first = torch.zeros(6, H - 1, 4, requires_grad=True)
    prob = model.distribution(first, head(hidden), args[2])
    x, w = torch.autograd.grad(prob[0, 2, 4], (first, head.bias), allow_unused=True)
    assert x is None and w[0] > 0
    new = model.OppositeReadout(3, torch.zeros_like(base))
    new.load_state_dict(head.state_dict(), strict=True)
    assert torch.equal(new(hidden), second)


def test_empty_is_differentiable_zero_and_unsupported_sides_are_not_negatives():
    args = tuple(x[2:] for x in examples())
    z = torch.full((4, H - 2, 2), torch.nan, requires_grad=True)
    loss = model.second_nll(z, *args, nominal_batch_rows=4)
    assert loss == 0
    (grad,) = torch.autograd.grad(loss, z)
    assert not grad.any()


@pytest.mark.parametrize(
    "bad",
    [
        "first",
        "side",
        "closed",
        "gap",
        "support",
        "anchor",
        "nominal",
        "finite",
        "axis",
        "tail",
        "count",
    ],
)
def test_rejects_bad_bindings(bad):
    args = examples()
    end, side, opened, present, codes = args
    z = torch.zeros(6, H - 2, 2)
    if bad == "first":
        end[0] = 3
    if bad == "side":
        side[0] = 2
    if bad == "closed":
        opened[0, 6] = False
    if bad == "gap":
        codes[5, -1] = 0
    if bad == "support":
        codes[1, 2] = 4
    if bad == "anchor":
        present[0, 0] = False
    if bad == "finite":
        z[0, -1, 0] = torch.nan
    if bad == "axis":
        z = z[:, 1:]
    if bad == "tail":
        opened[5, 3:] = False
        present[5, 3:] = False
    with pytest.raises(ValueError, match="M5_FIRST_PASSAGE_"):
        if bad == "count":
            model.OppositeReadout(2, torch.zeros(H - 1, 2))
        else:
            model.second_nll(z, *args, nominal_batch_rows=5 if bad == "nominal" else 6)


def prior_counts():
    n = torch.zeros((H - 2, 2), dtype=torch.long)
    n[0] = 100
    n[2] = 200
    hits = torch.zeros_like(n)
    hits[0] = torch.tensor([30, 0])
    hits[2] = torch.tensor([0, 60])
    return (
        n,
        hits,
        dict(
            last_maturity_ns=100 * risk.hit.TICK_NS,
            first_issue_ns=101 * risk.hit.TICK_NS,
        ),
    )


def test_time_reference_preserves_prior_event_totals_with_explicit_missing_support():
    n, hits, kw = prior_counts()
    z, empty, single = model.inverse_age_reference(n, hits, **kw)
    assert torch.equal(empty, n == 0) and int(single.sum()) == 2
    assert single[0, 1] and single[2, 0] and not single[1].any()
    p = z.double().sigmoid()
    torch.testing.assert_close((p * n).sum(0), hits.sum(0).double(), atol=2e-6, rtol=0)
    # Weighted exposures are 100/2 + 200/4 = 100 per side.
    for i in (0, 2, H - 3):
        torch.testing.assert_close(
            p[i],
            torch.tensor([0.3, 0.6], dtype=torch.double) / (2 + i),
            atol=0,
            rtol=5e-7,
        )
    assert torch.equal(model.OppositeReadout(1, z)(torch.ones(1, 1))[0], z)


@pytest.mark.parametrize(
    "case",
    [
        "overlap",
        "cutoff",
        "unaligned",
        "one_side",
        "excess",
        "negative",
        "float",
        "saturated",
    ],
)
def test_no_fallback_time_reference(case):
    n, hits, kw = prior_counts()
    if case == "overlap":
        kw["last_maturity_ns"] = kw["first_issue_ns"]
    if case == "cutoff":
        kw["first_issue_ns"] = risk.hit.TEST_START_NS - H * risk.hit.TICK_NS
    if case == "unaligned":
        kw["first_issue_ns"] += 1
    if case == "one_side":
        hits[:, 0] = 0
    if case == "excess":
        hits[2, 1] = 201
    if case == "negative":
        hits[0, 1] = -1
    if case == "float":
        n = n.float()
    if case == "saturated":
        hits[:, 0] = n[:, 0]
    with pytest.raises(ValueError, match="SECOND_"):
        model.inverse_age_reference(n, hits, **kw)


def hour_counts():
    n, hits, kw = prior_counts()
    n[:10] = 1000
    hits[:10] = torch.arange(20).reshape(10, 2) + 30
    n[10] = 400
    return n, hits, kw


def test_empirical_first_hour_binds_to_opposite_readout_and_leaves_tail_identical():
    n, hits, kw = hour_counts()
    initial = n.clone(), hits.clone()
    before = model.inverse_age_reference(n, hits, **kw)
    z, empty, single = model.empirical_first_hour_reference(n, hits, **kw)
    assert risk.HORIZONS[2:12] == tuple(range(15, 61, 5))
    assert torch.equal(empty, before[1]) and torch.equal(single, before[2])
    assert single[10].all() and empty[-1].all()
    assert torch.equal(z[10:], before[0][10:])
    torch.testing.assert_close(
        z[:10].double().sigmoid(), hits[:10].double() / n[:10], atol=1e-8, rtol=0
    )
    head = model.OppositeReadout(3, z)
    x = torch.ones((6, 3), requires_grad=True)
    second = head(x)
    assert torch.equal(second, z.expand_as(second))
    use, event = model.observed(*examples())
    loss = model.second_nll(second, *examples(), nominal_batch_rows=256)
    grad, shared = torch.autograd.grad(loss, (second, x), allow_unused=True)
    assert shared is None
    torch.testing.assert_close(
        grad,
        ((second.detach().double().sigmoid() - event.double()) * use / 256).float(),
    )
    assert torch.equal(n, initial[0]) and torch.equal(hits, initial[1])


@pytest.mark.parametrize("age,side", [(0, 0), (9, 1)])
@pytest.mark.parametrize("missing", ["empty", "no_hit", "all_hit"])
def test_unsupported_first_hour_cell_never_uses_a_fallback(age, side, missing):
    n, hits, kw = hour_counts()
    if missing == "empty":
        n[age, side] = 0
    hits[age, side] = n[age, side] if missing == "all_hit" else 0
    with pytest.raises(ValueError, match="SECOND_HOUR_SUPPORT"):
        model.empirical_first_hour_reference(n, hits, **kw)


def test_first_hour_rejects_overlapping_counts_and_is_local_inside_hour():
    n, hits, kw = hour_counts()
    before = model.empirical_first_hour_reference(n, hits, **kw)[0]
    hits[9, 1] += 1
    after = model.empirical_first_hour_reference(n, hits, **kw)[0]
    assert torch.nonzero(before[:10] != after[:10]).tolist() == [[9, 1]]
    kw["last_maturity_ns"] = kw["first_issue_ns"]
    with pytest.raises(ValueError, match="SECOND_MATURITY"):
        model.empirical_first_hour_reference(n, hits, **kw)
