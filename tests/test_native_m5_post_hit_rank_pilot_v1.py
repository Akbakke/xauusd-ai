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
        return torch.cat([a, b] * 256, dim=0)

    y = tuple(repeat(a, b) for a, b in zip(pos[0], neg[0], strict=True))
    rows = np.arange(512)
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
    assert probes["step"] == 2 and probes["norms"]["shared"] > 0
    digest = p.w.digest(p.w.snapshot(models, opts, 2, tr))
    second = p.twins(Tiny())
    p.w.restore(*second, saved, 1, tr, sha)
    assert p.train_step(*second, batch, [2, 1, 2021, 1, 256], {}) == report
    assert p.w.digest(p.w.snapshot(*second, 2, tr)) == digest
    with pytest.raises(ValueError, match="POST_CHECKPOINT_CONTRACT"):
        p.w.snapshot(*second, 2, dict(post_hit_recipe={**p.recipe(), "steps": 99}))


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
