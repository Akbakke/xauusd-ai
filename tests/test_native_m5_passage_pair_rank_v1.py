"""Pairwise loss, independent gradient and matched frozen-screen checks."""

import math
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_pair_rank_v1 as job
from tests.test_native_m5_passage_conditional_initial_v1 import Toy, cases


def panel():
    end = torch.full((256,), 288, dtype=torch.long)
    code = torch.zeros(256, dtype=torch.long)
    sign = np.full(256, 2, dtype=np.int8)
    clock = torch.ones(256, 288, dtype=torch.bool)
    end[:12] = torch.tensor([2, 2, 2, 2, 4, 4, 2, 2, 13, 12, 12, 2])
    code[:12] = torch.tensor([1, 1, 2, 3, 1, 2, -1, 2, 1, 1, 2, 1])
    sign[[7, 11]] = [3, 1]
    clock[4, 1:3] = False
    return (end, code), clock, sign


def test_pair_support_uses_only_observed_opposites():
    target, c, s = panel()
    g = job.strata(target, c, s)
    assert job.population(g) == dict(
        counts={"10": [2, 1], "20": [1, 1], "60": [1, 1]},
        eligible=7,
        paired=7,
        pairs=4,
        passed=True,
    )
    assert g[2][0].tolist() == [0, 1] and g[2][1].tolist() == [2]
    assert not job.population({2: g[2]})["passed"]
    assert not job.population({**g, 3: (range(7), range(0))})["passed"]
    c[2, 1] = False
    with pytest.raises(ValueError, match="CLOSED_HIT"):
        job.strata(target, c, s)


@pytest.mark.parametrize("moved", [False, True])
def test_auxiliary_against_each_raw_head_pair(moved):
    target, clock, sign = panel()
    g = job.strata(target, clock, sign)
    head = Toy(True).readout
    hidden = torch.randn(256, 11, generator=torch.Generator().manual_seed(77))
    if moved:
        with torch.no_grad():
            head.weight.copy_(torch.arange(88).reshape(8, -1) / 500)
            head.bias.copy_(torch.arange(8) / 10)
    loss = job.rank_loss(hidden, head.weight, g)
    logits = head(hidden)
    margin = logits[:, :, 1].double() - logits[:, :, 2].double()
    terms = []
    for i, j, k, n in ((0, 2, 0, 3), (1, 2, 0, 3), (4, 5, 2, 2), (9, 10, 10, 2)):
        terms.append(2 * torch.nn.functional.softplus(margin[j, k] - margin[i, k]) / n)
    ref = sum(terms) / 256
    dw, db = torch.autograd.grad(loss, (head.weight, head.bias), allow_unused=True)
    ref_w, ref_b = torch.autograd.grad(ref, (head.weight, head.bias))
    assert db is None and ref_b.abs().max() < 1e-8
    assert abs(float((ref - loss).detach())) < 1e-8
    torch.testing.assert_close(dw, ref_w, rtol=1e-5, atol=1e-8)
    assert not dw[::4].count_nonzero() and not dw[3::4].count_nonzero()
    if not moved:
        grad, audit = job.initial_gradient(hidden, head.weight, g)
        assert torch.equal(grad, dw) and audit["norm"] > 0 and audit["error"] < 1e-8
        assert math.isclose(audit["loss"], math.log(2) * (4 / 3 + 2) / 256)
        assert torch.equal(grad[1::4], -grad[2::4])
        assert job.rank_loss(hidden, head.weight, {}) == 0


def test_decomposition_by_independent_log_probabilities():
    target, clock = cases()
    head = Toy(False).readout
    hidden = torch.arange(88, dtype=torch.float32).view(8, 11) / 100
    gw = torch.arange(88, dtype=torch.float64).reshape(8, 11).sin() * 1e-4
    gb = torch.arange(8, dtype=torch.float64).cos() * 1e-4
    args = (hidden, head.base_logits, (gw, gb), target, clock)
    result = job.ta.slopes(*args, details=True)
    assert torch.equal(result[:, :5], job.ta.slopes(*args))
    alpha = torch.zeros(8, dtype=torch.float64, requires_grad=True)
    early, late = (hidden.double() @ gw.T + gb).chunk(2, 1)
    t = torch.arange(1, 288, dtype=torch.float32).reciprocal().double()
    v = early[:, None] * t[None, :, None] + late[:, None] * (1 - t[None, :, None])
    z = head.base_logits.double() + alpha[:, None, None] * v
    law = z.softmax(-1)
    use, labels = job.a.risk._observed(*target, clock)
    amb = use & (labels > 0)
    side = amb & (labels != 3)
    hit = law[:, :, 1:].sum(-1)
    uniq = law[:, :, 1:3].sum(-1)
    losses = [
        -torch.where(amb, hit, law[:, :, 0])[use].log().sum(),
        -(torch.where(side, uniq, law[:, :, 3]) / hit)[amb].log().sum(),
        -(torch.where(labels == 1, law[:, :, 1], law[:, :, 2]) / uniq)[side]
        .log()
        .sum(),
    ]
    for i, term in enumerate(losses, 5):
        actual = torch.autograd.grad(term, alpha, retain_graph=True)[0]
        torch.testing.assert_close(result[:, i], actual, rtol=0, atol=1e-14)
    assert torch.allclose(result[:, 5:].sum(1), result[:, 3], rtol=0, atol=1e-14)


def test_monthly_pairs_are_not_cross_month_and_include_exact_ties():
    quarter = np.repeat(np.arange(1, 5), 4)
    month = np.repeat(np.arange(8), 2)
    y = torch.tensor([1, 2] * 8)
    target = (2 * torch.ones_like(y), y)
    clock = torch.ones(16, 288, dtype=torch.bool)
    obs = torch.zeros(16, 8, dtype=torch.float64)
    obs[:, 0] = torch.tensor([1.0, 0.0, 2.0, 2.0] * 4)
    rows = job.ta.summarize(obs, target, clock, np.ones(16), quarter, 0.5, months=month)
    assert rows["2024"]["month_pairs"] == 8
    assert rows["2024"]["matched_pairs"] == 16
    assert all(v["month_auc"] == 0.75 for v in rows.values())


def test_reject_direction_gain_if_calibration_or_nuisance_worsens():
    base = {k: 0.0 for k in job.FIELDS}
    base.update(matched_auc=0.5, month_auc=0.5)
    trial = dict(
        base,
        matched_auc=0.51,
        month_auc=0.51,
        separation=0.001,
        brier=-0.001,
        side_nll=-0.002,
    )
    reports = {
        m: {
            "original": {"sequence": {k: base for k in job.ta.WINDOWS}},
            "rank": {"sequence": {k: trial.copy() for k in job.ta.WINDOWS}},
        }
        for m in job.MONTHS
    }
    assert job.screens(reports)["2024"]["all"]["passed"]
    for field in (
        "timing_nll",
        "ambiguity_nll",
        "prefix_slope",
        "abs_gap_slope",
        "up_slope",
    ):
        case = reports["12"]["rank"]["sequence"]["Q4"]
        case[field] = 0.1
        scores = job.screens(reports)["Q4"]
        assert not scores["all"]["passed"] and scores["12"]["passed"]
        case[field] = 0.0


def test_matched_direction_replays_both_wrappers_and_unchanged_state(monkeypatch):
    from tests.test_native_m5_passage_conditional_initial_v1 import toys

    models = toys()
    original = dict(step=1, batch_index=job.ta.INDEX)
    digest = job.w.digest(job.ci.state(models, original))
    assert digest != job.w.digest(job.ci.state(models, dict(step=1)))
    target, clock, sign = panel()
    # Fill remaining microbatches with short, observed hits on both sides.
    target[0][12:] = 3
    target[1][12:] = torch.tensor([1, 2] * 122)
    g = job.strata(target, clock, sign)
    seq = torch.arange(256 * 7, dtype=torch.float32).reshape(256, 7) / 500

    def batches(index, device):
        for start in range(0, 256, 32):
            sl = slice(start, start + 32)
            yield seq[sl], dict(x=seq[sl]), tuple(t[sl] for t in target), clock[sl]

    fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: fork(devices=[]))
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(job.w, "batches", batches)
    prior, moves = job.ci.first_batch(
        models, (), index=0, direction=job.control.compare
    )
    start, audit, left, right = job.directions(models, (), 0, g)
    assert start == prior and audit["norm"] > 0
    for arm in models:
        for x, y in zip(left[arm], moves[arm]["original"], strict=True):
            assert torch.equal(x, y)
    assert left["compact"] is right["compact"]
    assert not torch.equal(left["sequence"][0], right["sequence"][0])
    assert digest == job.w.digest(job.ci.state(models, original))
    assert all(v.grad is None for m in models.values() for v in m.parameters())
