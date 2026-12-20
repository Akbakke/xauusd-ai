"""CPU-only tests for the new INITIAL, including independently differentiated +60."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_conditional_initial_v1 as ci
from tests.test_native_m5_passage_conditional_paths_v1 import COUNTS, compact, sequence

risk = ci.a.risk


def cases():
    end = torch.tensor([2, 4, 7, 3, 0, 1, 288, 288])
    y = torch.tensor([1, 2, 3, -1, -1, -1, 0, 2])
    clock = torch.ones(8, 288, dtype=torch.bool)
    clock[4] = False
    clock[1, 1:3] = False
    clock[6:, 3:23] = False
    return (end, y), clock


class Toy(torch.nn.Module):
    def __init__(self, sequence_arm):
        super().__init__()
        self.sequence_arm = sequence_arm
        self.shared = torch.nn.Linear(7, 11)
        self.readout = risk.SharedTimePassageReadout(11, COUNTS)

    def forward(self, x):
        hidden = self.shared(x)
        out = self.readout(hidden)
        return (out, hidden) if self.sequence_arm else out


def toys():
    return {k: Toy(k == "sequence").eval() for k in ci.w.ARMS}


def test_published_initial_binds_prior_arms_rng_and_source(tmp_path):
    original = toys()
    spec = dict(function=ci.FUNCTION, readout=ci.alt.MODEL_FUNCTION)
    old = ci.state(original, spec)
    models = ci.candidate(original, COUNTS.tolist())
    state = ci.state(models, spec)
    digest = ci.w.digest(state)
    assert digest != ci.w.digest(old)
    p = dict(output_names=[ci.STATE], output_root=str(tmp_path))
    artifact = ci.a.save(p, ci.STATE, state)
    fresh = ci.a.load_named(artifact["arrays"], {}, tuple(state))
    ci.verify_initial(models, spec, fresh, digest)
    for replacement in (
        old,
        dict(state, rng_cpu=state["rng_cpu"][::-1]),
        dict(state, identity=np.arange(4)),
    ):
        with pytest.raises(ValueError, match="COND_INITIAL"):
            ci.verify_initial(models, spec, replacement, ci.w.digest(replacement))
    with pytest.raises(ValueError, match="COND_INITIAL"):
        ci.verify_initial(models, dict(spec, function="reference"), fresh, digest)
    assert ci.w.digest(ci.state(original, spec)) == ci.w.digest(old)
    with torch.no_grad():
        original["compact"].readout.bias[0] = 1.0
    with pytest.raises(ValueError, match="COND_UNTRAINED"):
        ci.candidate(original, COUNTS.tolist())


@pytest.mark.parametrize(
    "startup,conditional", [(True, False), (True, True), (False, True)]
)
def test_autograd_matches_independent_binary_ledger_and_closed_step_masks(
    startup, conditional
):
    original = toys()
    models = ci.candidate(original, COUNTS.tolist()) if conditional else original
    t, c = cases()
    x = torch.arange(56, dtype=torch.float32).reshape(8, 7) / 56
    vals, hidden = ci.forward(models, (x, dict(x=x)))
    for k, m in models.items():
        w, b, loss, err, n, blind = ci.probe(
            m, vals[k], hidden[k], t, c, startup=startup
        )
        assert err < 1e-6 and loss > 0 and n == int(risk.exposure_counts(*t, c).sum())
        assert w.abs().max() > 0 and b.abs().max() > 0 and blind == 0.0
        assert not m.readout._forward_pre_hooks and all(
            v.grad is None for v in m.parameters()
        )


@pytest.mark.parametrize("conditional", [True, False])
def test_analytic_first_order_against_actual_cumulative_autograd(conditional):
    t, c = cases()
    head = (ci.ScoredReadout if conditional else risk.SharedTimePassageReadout)(
        3, COUNTS
    )
    hidden = torch.arange(len(c) * 3).reshape(len(c), 3).float() / 11
    out = head(hidden)
    z = out[0] if conditional else out
    fn = ci.alt.prefix_nll if conditional else risk.prefix_nll
    params = (head.weight, head.bias)
    grads = torch.autograd.grad(
        fn(z, *t, c, nominal_batch_rows=256), params, retain_graph=True
    )
    (dw, db), norm, scale = ci.proposal(*grads)
    assert norm > 0 and 0 < scale <= 1
    delta = ci.changes(hidden, c, (dw, db), conditional, head.base_logits)
    up, down = risk.cumulative(z, c)[:, ci.ht.INDEX, 1:3].T
    for i in range(len(c)):
        if up[i] + down[i] == 0:
            assert delta[i] == 0
            continue
        w, b = torch.autograd.grad(up[i] / (up[i] + down[i]), params, retain_graph=True)
        expected = (w * dw).sum() + (b * db).sum()
        torch.testing.assert_close(delta[i], expected, rtol=1e-5, atol=1e-10)
    assert not head.weight.count_nonzero() and not head.bias.count_nonzero()


def test_prior_gradient_denominator_clip_and_no_parameter_assignment():
    w = torch.tensor([[0.0, 2.0], [-3.0, 0.01]])
    b = torch.tensor([1.0, 0.0])
    (dw, db), n, factor = ci.proposal(w, b)
    assert n > 1 and 0 < factor < 1
    for g, d in ((w, dw), (b, db)):
        v = g.double() * factor
        torch.testing.assert_close(d, -1e-4 * v / (v.abs() + 1e-8), rtol=0, atol=1e-10)
    assert w[1, 0] == -3 and b[0] == 1


def test_derivatives_use_only_common_known_first_hits():
    t, c = cases()
    end, y = t
    years = np.repeat(ci.a.TRAIN, len(c))
    n = len(years)
    last = torch.ones(n, dtype=torch.long)
    base = COUNTS.double().log()
    d = torch.tensor(
        [0.1, -0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0], dtype=torch.float64
    ).repeat(4)
    out = ci.derivative_report(d, (end.repeat(4), y.repeat(4)), last, years, base)
    assert out["all"]["rows"] == 8 and out["2023"]["rows"] == 2
    assert out["all"]["separation"] == pytest.approx(0.3) and out["all"]["brier"] < 0
    last[0] = 0
    with pytest.raises(ValueError, match="COND_DERIVATIVE_SUPPORT"):
        ci.derivative_report(d, (end.repeat(4), y.repeat(4)), last, years, base)


def test_all_native_wrappers_start_from_untrained_state_and_preserve_dropout():
    with torch.random.fork_rng(devices=[]):
        compact_model, run_c, _ = compact()
        seq_model, run_s, _ = sequence()
        original = dict(compact=compact_model, sequence=seq_model)
        states = ci.candidate(original, COUNTS.tolist())
        target = (torch.tensor([3]), torch.tensor([2]))
        clock = torch.ones(1, 288, dtype=torch.bool)
        runs = {"compact": run_c, "sequence": run_s}
        for arm, run in runs.items():
            seen = []
            result = []
            for group in (original, states):
                with torch.random.fork_rng(devices=[]):
                    m = group[arm].train()
                    hook = m.readout.register_forward_pre_hook(
                        lambda layer, args: seen.append(args[0])
                    )
                    try:
                        v, _ = run(m)
                    finally:
                        hook.remove()
                    result.append(
                        ci.probe(m, v, seen[-1], target, clock, startup=True)[2]
                    )
            assert torch.equal(*seen) and result[0] == pytest.approx(
                result[1], abs=1e-12
            )
