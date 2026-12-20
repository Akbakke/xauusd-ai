"""Synthetic counterfactuals and exact native target clocks. No market I/O."""

import math
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_v1 as task
from tests.test_native_m5_first_side_diagnostic_v1 import _cohort, _passage_tape
from tests.test_native_m5_passage_conditional_initial_v1 import toys

p = task.path
H = p.H
up = [100.0, 100.75, 99.875, 100.0]
down = [100.0, 100.125, 99.25, 100.0]
both = [100.0, 100.75, 99.25, 100.0]


def sample(first=up, finish=100.75, opposite=None, missing=(), anchor=100.0):
    bars = {
        31: [100.0, max(anchor, 100.0), min(anchor, 100.0), anchor],
        33: first,
        42: [100.0, 100.75, 99.25, finish],
    }
    if opposite is not None:
        bars[35] = opposite
    tape = _passage_tape(bars=bars, missing=missing)
    pack = _cohort(tape, [30])
    z = task.a.first.competing_passage(tape, pack, tape.cutoff_ns, delay=1)
    z.update(pack)
    issue = pack["issue_ns"]
    expected = np.full((1, H, 7), np.nan, np.float32)
    observed = dict(zip(tape.issue_ns, tape.ohlc[:, 3], strict=True))
    for i in range(H):
        expected[0, i, 0] = (
            observed.get(issue[0] + (i + 1) * task.TICK, np.nan) - 100.0
        ) * 100
    pack["target_bps"] = expected
    return tape, pack, z, task.a.clock(issue)


def data(*args, **kwargs):
    src = sample(*args, **kwargs)
    y, use, evt, state = task.labels(*src, slice(None))
    return y, src[-1], use, evt, state


def refs():
    return dict(
        close_counts=torch.tensor([[1, 4, 5]] * H),
        opposite_logits=torch.zeros((H - 2, 2)),
    )


def make():
    return p.PathReadout(2, torch.tensor([8, 5, 4, 1]), **refs())


def grads(model, *args, **kwargs):
    y, clock, *_ = data(*args, **kwargs)
    out = model(torch.tensor([[1.0, -0.5]]))
    loss = p.terms(out, *y, clock, nominal_batch_rows=256)
    return torch.autograd.grad(
        sum(loss), (model.weight, model.opposite.weight, model.close_weight)
    )


@pytest.mark.parametrize("first", [up, down])
def test_only_close_changed_after_hit(first):
    m = make()
    pos = grads(m, first, 100.75)
    neg = grads(m, first, 99.25)
    assert all(
        torch.equal(a, b) and a.count_nonzero()
        for a, b in zip(pos[:2], neg[:2], strict=True)
    )
    delta = (pos[2] - neg[2]).reshape(H, 3, 2)
    assert delta[torch.arange(H) != 11].count_nonzero() == 0
    expected = torch.tensor([[0.0, 0.0], [-1.0, 0.5], [1.0, -0.5]]) / (H * 256)
    torch.testing.assert_close(delta[11], expected, rtol=1e-6, atol=1.0e-12)


@pytest.mark.parametrize(("first", "turn", "column"), [(up, down, 0), (down, up, 1)])
def test_only_earlier_opposite_touch_changed_same_closes(first, turn, column):
    m = make()
    # The +60 high and low span both boundaries in both examples.
    original = grads(m, first, 100.0)
    moved = grads(m, first, 100.0, turn)
    assert torch.equal(original[0], moved[0]) and torch.equal(original[2], moved[2])
    assert not torch.equal(original[1], moved[1])
    a, clock, use, hit, state = data(first, 100.0, turn)
    assert hit[0, 2, column] and use.sum() == 2 and hit.sum() == 1
    assert state.item() == 5 + column and a[-1][0, 11] == 0
    # Check real flow to the hidden vector also after the first update.
    with torch.no_grad():
        m.opposite.weight[:, 0].fill_(0.25)
        m.close_weight[1::3, 1].fill_(0.25)
    h = torch.tensor([[0.2, 0.3]], requires_grad=True)
    out = m(h)
    second, close = p.terms(out, *a, clock, nominal_batch_rows=1)[1:]
    for v in (second, close):
        assert torch.autograd.grad(v, h, retain_graph=True)[0].abs().max() > 0


def test_tie_gap_zero_missing_anchor_and_missing_end_are_distinct():
    y, clk, use, hit, state = data(both)
    assert state.item() == 3 and y[1].item() == 3 and not use.any() and not hit.any()
    assert y[-1][0, 11] == 1 and y[-1][0, 1] == 0
    y, _, use, hit, state = data(missing=(34,))
    assert state.item() == 7 and not use.any() and not hit.any()
    assert y[-1][0, 3] == -1 and y[-1][0, 11] == 1
    y, _, *_ = data(missing=(42,))
    assert y[-1][0, 11] == -1 and y[-1][0, 12] == 0
    y, _, *_ = data(missing=(31,))
    assert y[-1].eq(-1).all()
    cost = p.terms(make()(torch.ones((1, 2))), *y, clk, nominal_batch_rows=256)
    assert all(x.item() == 0 for x in cost)
    y, _, *_ = data(anchor=100.25)
    assert y[-1][0, :2].tolist() == [1, 2]


def test_timestamp_source_identity_end_and_price_corruption():
    tape, pack, z, opened = sample()
    pack["target_bps"][0, 11, 0] += 1
    with pytest.raises(ValueError, match="POST_PRICE_PARITY"):
        task.labels(tape, pack, z, opened, slice(None))
    for field in ("risk_end_lead", "outcome"):
        tape, pack, z, opened = sample()
        z[field] = z[field] + 1
        with pytest.raises(ValueError, match="SECOND_FIRST_MISMATCH"):
            task.labels(tape, pack, z, opened, slice(None))
    with pytest.raises(ValueError, match="POST_LABEL_AXIS"):
        task.labels(
            tape,
            dict(pack, source_rows=pack["source_rows"] + 1),
            z,
            opened,
            slice(None),
        )


def test_close_score_and_masking_use_fixed_lead_and_batch_denominators():
    logits = torch.zeros((2, H, 3), requires_grad=True)
    side = torch.full((2, H), -1, dtype=torch.long)
    side[0, :2] = torch.tensor([0, 2])
    side[1, 0] = 1
    opened = torch.ones_like(side, dtype=torch.bool)
    loss = p.close_nll(logits, side, opened, nominal_batch_rows=256)
    assert loss.item() == pytest.approx(math.log(3) * 3 / (256 * H))
    grad = torch.autograd.grad(loss, logits)[0]
    assert (
        not grad[side < 0].count_nonzero() and grad[0, 0, 0] < 0 and grad[1, 0, 1] < 0
    )
    opened[0, 1] = False
    with pytest.raises(ValueError, match="POST_CLOSE_MASK"):
        p.close_nll(logits, side, opened, nominal_batch_rows=256)


def test_fresh_control_equivalence_issue_only_and_ownership():
    models = toys()
    x = torch.ones((1, 7))
    init = task.train.forward(models, x, {"x": x})
    rng = torch.get_rng_state()
    for model in models.values():
        task.attach(model, refs())
        names = {id(t): k for k, t in model.named_parameters()}
        selected = {
            names[id(t)] for t in task.train.optimizer(model).param_groups[0]["params"]
        }
        assert selected == set(names.values())
        with pytest.raises(ValueError, match="POST_INITIAL_ONLY"):
            task.attach(model, refs())
    assert torch.equal(rng, torch.get_rng_state())
    for name, out in task.train.forward(models, x, {"x": x}).items():
        assert torch.equal(out.first, init[name])
        axis = sample()[1]["issue_ns"]
        probs, anchor, closing, valid = p.forecast_at_issue(out, axis)
        assert anchor.all() and valid.all()
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
        torch.testing.assert_close(
            closing,
            torch.tensor([0.1, 0.4, 0.5], dtype=torch.float64).expand_as(closing),
        )
        with pytest.raises(ValueError, match="PRETEST_ONLY"):
            p.forecast_at_issue(
                out, np.array([p.risk.hit.TEST_START_NS - H * task.TICK])
            )


@pytest.mark.parametrize("variant", ["compact", "sequence"])
def test_native_initial_and_each_post_hit_signal_reaches_features_after_head_change(
    variant,
):
    from tests.test_native_m5_passage_conditional_paths_v1 import compact, sequence
    from gx1.audit import native_m5_post_hit_run_v1 as run

    with torch.random.fork_rng(devices=[]):
        model, go, inputs = (compact if variant == "compact" else sequence)()
        model.eval()
        y, clk, *_ = data(up, 100.0, down)
        with torch.inference_mode():
            orig, hidden = go(model)
        task.attach(model, refs())
        with torch.inference_mode():
            output, h = go(model)
        assert torch.equal(orig, output.first)
        if h is not None:
            assert torch.equal(hidden, h)
            probes = run.gradient_probe(model.readout, h[:, 0], y, clk)
            assert all(v > 0 for v in probes.values())
        # Perturb only the new weights by their own gradient on synthetic data.
        scores = p.terms(go(model)[0], *y, clk, nominal_batch_rows=1)
        heads = model.readout.opposite.weight, model.readout.close_weight
        grads = torch.autograd.grad(sum(scores), heads)
        assert all(g.count_nonzero() for g in grads)
        with torch.no_grad():
            for param, g in zip(heads, grads, strict=True):
                param.add_(g, alpha=-1.0e-3)
        new = go(model)[0]
        assert torch.equal(new.first, go(model)[0].first)
        after = p.terms(new, *y, clk, nominal_batch_rows=1)
        assert after.first == scores.first
        for value, old in zip(after[1:], scores[1:], strict=True):
            assert value < old
            contact = torch.autograd.grad(value, inputs, retain_graph=True)
            assert all(x.count_nonzero() and torch.isfinite(x).all() for x in contact)


def test_initial_loss_from_independent_counts_and_literal_tail_matches_both_heads():
    from gx1.audit import native_m5_post_hit_run_v1 as run
    from tests.test_native_m5_passage_conditional_paths_v1 import compact

    model, _, x = compact()

    class Seq(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = p.risk.SharedTimePassageReadout(
                128, model.readout.train_counts
            )

        def forward(self, features):
            return self.readout(features), features[:, None]

    class Provider:
        def gather(self, rows, *, max_rows):
            return {"features": np.ones((len(rows), 128), np.float32)}

    models = dict(compact=model, sequence=Seq().eval())
    reference = refs()
    for m in models.values():
        task.attach(m, reference)
    y, clk, use, hit, _ = data(up, 100.0, down)
    n = 259
    batch = tuple(t.repeat(n, *([1] * (t.ndim - 1))) for t in y)
    pack = dict(
        source_rows=np.arange(n), values=x[0].detach().numpy().repeat(n, axis=0)
    )
    result = run.evaluate(models, Provider(), pack, batch, clk.repeat(n, 1))
    assert result["batches"] == 2 and set(result["gradients"]) == {"0", "1"}
    record = dict(
        counts=torch.nn.functional.one_hot(y[-1], 3).sum(0).numpy() * n,
        exposures=use.sum(0).numpy() * n,
        events=hit.sum(0).numpy() * n,
    )
    forecast = model.readout(torch.zeros((1, 128)))
    loss = p.risk.prefix_nll(forecast.first, *y[:2], clk, nominal_batch_rows=1)
    analytical = run.expected_cost(
        record, reference, dict(prefix_nll_sum=float(loss.detach()) * n)
    )
    np.testing.assert_allclose(analytical, result["loss_sums"], atol=1.0e-9, rtol=0)
    for arm in models:
        assert all(v > 0 for v in result["gradients"]["1"][arm].values())


def test_pretest_maturity_and_empirical_opposite_reference():
    close = refs()["close_counts"]
    counts = torch.full((H - 2, 2), 100, dtype=torch.long)
    events = torch.zeros_like(counts)
    events[:10] = 6
    first = int(np.datetime64("2025-01-02", "ns").astype(int))
    args = dict(first_issue_ns=first, last_maturity_ns=first - task.TICK)
    ref, missing, single = task.references(close, counts, events, **args)
    assert not missing.any() and single[10:].all()
    torch.testing.assert_close(
        ref["opposite_logits"][:10].sigmoid(), torch.full((10, 2), 0.06)
    )
    args["last_maturity_ns"] = first
    with pytest.raises(ValueError, match="MATURITY"):
        task.references(close, counts, events, **args)
