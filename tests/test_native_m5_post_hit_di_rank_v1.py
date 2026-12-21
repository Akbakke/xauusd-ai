"""New within-sign term with causal price pairs and a real sequence backbone."""

import math
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_di_rank_v1 as job
from gx1.models import native_m5_post_hit_di_rank_v1 as r
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests import test_native_m5_post_hit_v1 as old
from tests.test_native_m5_passage_conditional_paths_v1 import sequence


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def example(y=(1, 2), t=(0, 12), di=(0.3, 0.7), mask=(True, True)):
    return (
        torch.tensor(y),
        torch.tensor(mask),
        torch.tensor(t) * r.TICK,
        torch.tensor(di),
    )


@pytest.mark.parametrize("delta,eligible", [(11, False), (12, True), (13, True)])
def test_nonoverlap_and_direction_of_gradient(delta, eligible):
    logits = torch.zeros((2, 3), dtype=torch.float64, requires_grad=True)
    loss, seen, n = r.pairs(logits, *example(t=(0, delta)), nominal_batch_rows=256)
    grad = torch.autograd.grad(loss, logits)[0] * 256 * 288
    assert n == int(eligible) and bool(seen.any()) == eligible
    assert loss.item() * 256 * 288 == pytest.approx(2 * math.log(2) * eligible)
    expected = torch.tensor([[0.0, -1.0, 1.0], [0.0, 1.0, -1.0]], dtype=torch.float64)
    assert torch.equal(grad, expected * eligible)


@pytest.mark.parametrize(
    "kw",
    [
        dict(y=(1, 0)),
        dict(y=(2, 2)),
        dict(y=(-1, 2)),
        dict(di=(-0.2, 0.1)),
        dict(di=(0.0, 0.3)),
    ],
)
def test_only_unequal_opponents_with_same_direction(kw):
    logits = torch.full((2, 3), float("nan"), requires_grad=True)
    loss, seen, n = r.pairs(logits, *example(**kw), nominal_batch_rows=256)
    assert n == 0 and not seen.any() and loss == 0
    assert not torch.autograd.grad(loss, logits)[0].count_nonzero()


def test_absent_label_never_increases_other_pair_weight():
    def value(y):
        src = example(
            y=y, t=(0, 12, 24), di=(-0.3, -0.2, -0.1), mask=(True, True, True)
        )
        return r.pairs(torch.zeros((3, 3)), *src, nominal_batch_rows=256)[0].item()

    assert (
        value((1, 2, -1)) == value((1, 2, 0)) == pytest.approx(0.5 * value((1, 2, 2)))
    )
    with pytest.raises(ValueError, match="DI_RANK_CLOCK"):
        r.pairs(
            torch.zeros((2, 3)), *example(mask=(True, False)), nominal_batch_rows=256
        )
    with pytest.raises(ValueError, match="DI_RANK_CLOCK"):
        r.pairs(torch.zeros((2, 3)), *example(t=(1, 1)), nominal_batch_rows=256)


def test_gradient_exact_finite_difference_with_missing_outcomes_and_sign_specific_shift():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 3))
    y = rng.choice([-1, 0, 1, 2], size=32)
    d = rng.choice([-0.5, 0.5], size=32)
    issued = np.ones(32, bool)
    t = np.arange(32) * r.TICK

    def audit(a):
        return job.cell(a, y, issued, t, d)

    grad, seen, n, value, _ = audit(x)
    assert n > 0 and 0 < seen.sum() < 32
    shift = x.copy()
    shift[:, 1] += np.where(d > 0, 0.25, -0.6)
    assert audit(shift)[3] == pytest.approx(value)
    u = rng.normal(size=x.shape)
    numerical = (audit(x + 1.0e-5 * u)[3] - audit(x - 1.0e-5 * u)[3]) / 2.0e-5
    assert numerical == pytest.approx(np.sum(grad * u), abs=1.0e-8)


def test_native_sequence_first_turn_and_all_leads_except_sixty_unchanged():
    with torch.random.fork_rng(devices=[]):
        model, go, inputs = sequence()
        model.eval()
        old.task.attach(model, old.refs())
        _, go2, inputs2 = sequence()
        with torch.no_grad():
            inputs[1][0, -1, r.DI_INDEX] = 0.2
            inputs2[1][0, -1, r.DI_INDEX] = 0.7
        samples = [
            old.data(old.up, 100.75, old.down),
            old.data(old.down, 99.25, old.up),
        ]
        targets = tuple(
            torch.cat(pair) for pair in zip(*(z[0] for z in samples), strict=True)
        )
        clock = torch.cat([z[1] for z in samples])

        def measure():
            output = r.path.Output(
                *(
                    torch.cat((v, w))
                    for v, w in zip(go(model)[0], go2(model)[0], strict=True)
                )
            )
            terms = r.terms(
                output,
                *targets,
                clock,
                issue_ns=torch.tensor([0, 12]) * r.TICK,
                seq_m5=torch.cat((inputs[1], inputs2[1])),
                nominal_batch_rows=256,
            )
            ref = r.path.terms(output, *targets, clock, nominal_batch_rows=256)
            assert all(torch.equal(a, b) for a, b in zip(ref, terms[:3], strict=True))
            assert terms[-1] > 0
            return output, terms[-1]

        out, aux = measure()
        head = model.readout
        grad = torch.autograd.grad(
            aux,
            (head.close_weight, head.close_bias, head.weight, head.opposite.weight),
            allow_unused=True,
        )
        assert grad[2:] == (None, None) and not grad[1].count_nonzero()
        rows = grad[0].reshape(288, 3, -1)
        assert (
            rows[11, 1:].count_nonzero()
            and not rows[:, 0].count_nonzero()
            and not rows[torch.arange(288) != 11].count_nonzero()
        )
        with torch.no_grad():
            head.close_weight.add_(grad[0], alpha=-1.0)
        after, new = measure()
        assert (
            new < aux
            and torch.equal(out.first, after.first)
            and torch.equal(out.opposite, after.opposite)
        )
        assert torch.equal(
            out.close[:, torch.arange(288) != 11],
            after.close[:, torch.arange(288) != 11],
        )
        grad = torch.autograd.grad(new, inputs)
        assert len(grad) == 6 and all(
            torch.isfinite(v).all() and v.count_nonzero() for v in grad
        )
