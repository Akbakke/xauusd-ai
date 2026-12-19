"""Synthetic readout and interaction checks. No GX1 files."""

import copy
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_cross_v1 as x


def test_interaction_both_orders():
    v = x.effects(dict(zip(x.CASES, [4.0, 2.0, 5.0, 10.0], strict=True)))
    assert v["total"] == 6
    assert v["shared_at_32"] == -2 and v["head_at_32"] == 1
    assert v["shared_at_80"] == 5 and v["head_at_80"] == 8
    assert v["interaction"] == 7
    assert (
        v["shared_at_32"] + v["head_at_80"] == v["head_at_32"] + v["shared_at_80"] == 6
    )


@pytest.mark.parametrize(
    "bad", [{"32_32": 0.1}, dict(zip(x.CASES, [0.0, 1.0, np.inf, 1.0], strict=True))]
)
def test_requires_complete_finite_grid(bad):
    with pytest.raises(ValueError, match="CROSS_VALUES"):
        x.effects(bad)


def test_frozen_projection_both_endpoints_and_cross():
    torch.manual_seed(941)
    head = x.a.risk.SharedTimePassageReadout(
        128, torch.tensor([9, 4, 6, 2], dtype=torch.int64)
    ).eval()
    features = [torch.randn(32, 5, 128) for _ in range(2)]
    h = [z[:, 0].detach() for z in features]
    native = torch.cat([head(z) for z in h])
    saved = copy.deepcopy(head).requires_grad_(False)
    assert torch.equal(x.replay(saved, h), native)
    with torch.no_grad():
        head.weight[1, 0] = 0.8
    cross = x.replay(head, h)
    assert not cross.requires_grad and torch.equal(x.replay(saved, h), native)
    assert torch.allclose(cross[:, 0, 1], native[:, 0, 1] + torch.cat(h)[:, 0] * 0.8)
    assert torch.equal(cross[:, :, 2], native[:, :, 2])
    assert not torch.equal(cross, x.replay(head, [v.flip(0) for v in h]))
    with pytest.raises(ValueError, match="CROSS_EVAL"):
        x.replay(head, [h[0].requires_grad_()])
    with pytest.raises(ValueError, match="CROSS_EVAL"):
        x.replay(head.train(), [h[1]])
