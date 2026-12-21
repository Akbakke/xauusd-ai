"""Exact issue-time law, target masks and optimizer replay on synthetic data."""

import pytest
import torch
from gx1.audit import native_m5_post_hit_signed_pilot_v1 as sp
from tests import test_native_m5_post_hit_rank_pilot_v1 as pilot
from tests import test_native_m5_post_hit_v1 as old

s = sp.signed


@pytest.mark.parametrize(
    "first,second,missing,expected",
    [
        (old.down, old.up, (), 6),
        (old.up, old.down, (), 5),
        (old.both, None, (), 3),
        (old.down, old.up, (37,), 6),
        (old.up, None, (34,), 7),
        (old.down, None, (34,), 8),
        (old.up, None, (32,), 4),
        (old.both, None, (37,), 3),
    ],
)
def test_independent_raw_bar_labels(first, second, missing, expected):
    y, clock, _, _, state = old.data(first, 100.0, second, missing=missing)
    seen, known = s.labels(y[0], y[1], clock, y[2], y[3].long())
    assert seen.item() == state.item() == expected
    assert known.item() == (expected in (3, 5, 6))
    model = old.make()
    out = model(torch.ones(1, 2))
    val = s.loss(out, clock, seen, known, nominal_batch_rows=1)
    gradient = torch.autograd.grad(
        val, (out.first, out.opposite, out.close), allow_unused=True
    )
    assert gradient[0] is gradient[2] is None
    assert not gradient[1][:, 10:].count_nonzero()
    if expected in (5, 6):
        assert gradient[1][0, 0, 0].sign().item() == (1 if expected == 6 else -1)
        assert gradient[1][0, 0, 0].sign() == -gradient[1][0, 0, 1].sign()
    if not known.item():
        assert not val and not gradient[1].count_nonzero()


def test_prefix_probabilities_and_derivatives_match_full_recurrence():
    torch.manual_seed(167)
    n, H = 19, s.path.H
    opened = torch.rand(n, H) > 0.26
    opened[:3] = False
    opened[1, :2] = True
    opened[2, [0, 3, 11]] = True
    first = torch.randn(n, H - 1, 4, dtype=torch.double, requires_grad=True)
    second = torch.randn(n, H - 2, 2, dtype=torch.double, requires_grad=True)
    close = torch.randn(n, H, 3, dtype=torch.double, requires_grad=True)
    out = s.path.Output(first, second, close)
    actual = s.probabilities(out, opened)
    full = s.path.ordered.distribution(first, second, opened)[:, 11, 4:]
    torch.testing.assert_close(actual, full, rtol=0, atol=1e-13)

    def gradient(pair):
        return torch.autograd.grad((pair[:, 1] - pair[:, 0]).sum(), second)[0]

    torch.testing.assert_close(gradient(actual), gradient(full), rtol=0, atol=1e-13)
    assert not actual[:2].count_nonzero()
    with torch.no_grad():
        second[:, 10:] = float("nan")
        first[:, 11:] = float("nan")
        close.zero_()
    assert torch.equal(s.probabilities(out, opened), actual)
    with pytest.raises(ValueError, match="SUPPORT"):
        s.loss(
            out,
            opened,
            torch.zeros(n, dtype=torch.long),
            torch.ones(n, dtype=torch.bool),
            nominal_batch_rows=n,
        )


def test_cursor_and_optimizer_fork_without_shared_storage(monkeypatch):
    torch.manual_seed(41)
    monkeypatch.setattr(sp, "START", 2)
    batch = pilot.data()
    models, opts = pilot.p.twins(pilot.Tiny())
    for i in range(2):
        pilot.p.train_step(models, opts, batch, [i + 1, 1, 2021, i, 256], {})
    a, b = sp.branch(models["control_sequence"], opts["control_sequence"])
    state, keep = sp.order_labels(*batch[2:])
    sample = (*batch[:2], (*batch[2], state, keep), batch[3])
    tr = {"post_hit_recipe": sp.recipe()}
    before = sp.w.snapshot(a, b, 2, tr)
    digest = sp.w.digest(before)
    probes = {}
    report = sp.update(a, b, sample, [3, 1, 2023, 0, 256], probes)
    final = sp.w.digest(sp.w.snapshot(a, b, 3, tr))
    assert probes["norms"]["shared"] > 0 and probes["maximum_error"] < 1e-12
    assert report["support"] == 256 and report["opposite_weight_delta"] > 0
    assert (
        report["losses"]["control_sequence"][3] == 0 < report["losses"]["sequence"][3]
    )
    sp.w.restore(a, b, before, 2, tr, digest)
    assert sp.update(a, b, sample, [3, 1, 2023, 0, 256], {}) == report
    assert sp.w.digest(sp.w.snapshot(a, b, 3, tr)) == final
    with pytest.raises(ValueError, match="TS_ORDER"):
        sp.update(a, b, sample, [3, 1, 2024, 0, 256], {})
    with pytest.raises(ValueError, match="CONTRACT"):
        sp.w.snapshot(a, b, 3, dict(post_hit_recipe=dict(sp.recipe(), start=0)))


def test_matured_model_transmits_signal_to_all_sixteen_groups():
    from tests.test_native_m5_passage_conditional_paths_v1 import sequence

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(492)
        model, go, _ = sequence()
        old.task.attach(model, old.refs())
        # Exercise the trained, nonzero projection regime with synthetic inputs only.
        with torch.no_grad():
            model.readout.opposite.weight.normal_(0, 0.007)
            model.backbone.specialist_out.weight.normal_(0, 0.007)
        out = go(model)[0]
        y, clock, *_ = old.data(old.down, 100.75, old.up)
        state, known = s.labels(y[0], y[1], clock, y[2], y[3].long())
        loss = s.loss(out, clock, state, known, nominal_batch_rows=256)
        info = sp.check_contact(model, out, clock, loss)
        assert len(info["norms"]) == 16 and min(info["norms"].values()) > 0


def test_exact_design():
    assert sp.START == 554 and sp.STEPS * sp.a.B == 8192
    assert (
        sp.recipe()["lead"] == 12 and not sp.recipe()["DEV"] and not sp.recipe()["TEST"]
    )
