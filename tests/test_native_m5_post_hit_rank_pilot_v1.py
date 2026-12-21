"""Synthetic matched AdamW, checkpoint identity and negative controls."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_rank_pilot_v1 as p
from tests import test_native_m5_post_hit_v1 as old


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.1))
        self.readout = old.make()

    def forward(self, seq_m5):
        h = self.shared(seq_m5[:, 0, :2])
        return self.readout(h), h


class Provider:
    def gather(self, rows, *, max_rows):
        v = np.ones((len(rows), 1, 256), np.float32)
        v[:, 0, 0] = np.where(rows % 2 == 0, 1.0, -1.0)
        v[:, 0, 1] = (rows % 17) / 17
        return dict(seq_m5=v)


def data():
    pos = old.data(old.up, 100.75, old.down)
    neg = old.data(old.down, 99.25, old.up)

    def repeat(a, b):
        return torch.cat([a, b] * 384, dim=0)

    y = tuple(repeat(a, b) for a, b in zip(pos[0], neg[0], strict=True))
    rows = np.arange(768)
    pack = dict(source_rows=rows, values=rows[:, None], issue_ns=rows * p.rank.TICK)
    return Provider(), pack, y, repeat(pos[1], neg[1])


def test_same_rng_only_one_arm_changes_and_checkpoint_replays():
    torch.manual_seed(37)
    models, opts = p.twins(Tiny())
    tr = {"post_hit_recipe": p.recipe()}
    batch = data()
    probes = {}
    first = p.train_step(models, opts, batch, [1, 1, 2021, 0, 256], probes)
    assert not probes and first["max_side_weight_difference"] > 0
    assert (
        first["losses"]["sequence"][-1] > 0
        and first["losses"]["control_sequence"][-1] == 0
    )
    saved = p.w.snapshot(models, opts, 1, tr)
    sha = p.w.digest(saved)
    report = p.train_step(models, opts, batch, [2, 1, 2021, 1, 256], probes)
    assert not probes
    digest = p.w.digest(p.w.snapshot(models, opts, 2, tr))
    second = p.twins(Tiny())
    p.w.restore(*second, saved, 1, tr, sha)
    assert p.train_step(*second, batch, [2, 1, 2021, 1, 256], {}) == report
    assert p.w.digest(p.w.snapshot(*second, 2, tr)) == digest
    p.train_step(models, opts, batch, [3, 1, 2021, 2, 256], probes)
    assert probes["step"] == 3 and probes["norms"]["shared"] > 0
    with pytest.raises(ValueError, match="POST_CHECKPOINT_CONTRACT"):
        p.w.snapshot(*second, 2, dict(post_hit_recipe={**p.recipe(), "steps": 99}))


def test_zero_projection_then_direct_contact_in_real_sequence():
    with torch.random.fork_rng(devices=[]):
        from tests.test_native_m5_passage_conditional_paths_v1 import sequence

        torch.manual_seed(808)
        model, go, x = sequence()
        _, go2, z = sequence()
        model.train()
        old.task.attach(model, old.refs())
        with torch.no_grad():
            x[1][0, -1, p.rank.DI_INDEX] = 0.2
            z[1][0, -1, p.rank.DI_INDEX] = 0.7
        t = torch.tensor([0, 12]) * p.rank.TICK
        head = model.readout.close_weight
        proj = model.backbone.specialist_out.weight
        assert not proj.count_nonzero() and not head.count_nonzero()

        def aux():
            vals = torch.cat((go(model)[0].close, go2(model)[0].close))
            return p.rank.pairs(
                vals[:, 11],
                torch.tensor([1, 2]),
                torch.ones(2, dtype=torch.bool),
                t,
                torch.tensor([0.2, 0.7]),
                nominal_batch_rows=256,
            )[0]

        for w in (head, proj):
            loss = aux()
            if w is proj:
                with pytest.raises(ValueError, match="POST_DIRECT_GRADIENTS"):
                    p.post.contact(model, loss)
                step2 = p.projection_contact(model, loss)
                assert (
                    step2["projection"] > 0
                    and sum(v > 0 for v in step2["norms"].values()) == 8
                )
            change = torch.autograd.grad(loss, w)[0]
            assert torch.isfinite(change).all() and change.count_nonzero()
            with torch.no_grad():
                w.add_(change / float(change.norm()), alpha=-0.001)
        loss = aux()
        assert len(p.post.contact(model, loss)) == 16
        with pytest.raises(ValueError, match="EXPECT_ZERO_PROJECTION"):
            p.projection_contact(model, loss)


def test_shifted_cursor_and_wrong_partition_fail_before_training():
    pair = p.twins(Tiny())
    for visit in ([1, 1, 2021, 1, 256], [1, 1, 2024, 0, 256], [1, 1, 2021, 0, 255]):
        with pytest.raises(ValueError, match="DRPILOT_ORDER"):
            p.train_step(*pair, None, visit, {})
    assert all(not o.state for o in pair[1].values())


def test_no_fitted_parameters_or_shared_storage_at_start():
    models, opts = p.twins(Tiny())
    x, z = models.values()
    assert all(
        torch.equal(a, b) and a.data_ptr() != b.data_ptr()
        for a, b in zip(x.parameters(), z.parameters(), strict=True)
    )
    assert all(not opt.state for opt in opts.values())
    assert p.STEPS * p.a.B == 8192 and p.recipe()["DEV"] is p.recipe()["TEST"] is False
