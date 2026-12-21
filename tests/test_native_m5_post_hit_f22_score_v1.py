"""Matched frozen loss, chronology of forecast history and guarded route."""

import pytest
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_f22_score_v1 as j


def test_missing_and_equal_at_every_lead():
    y = torch.arange(7 * 288).view(7, 288) % 4 - 1
    values = torch.randn((7, 288, 3), generator=torch.Generator().manual_seed(42))
    values[y < 0] = float("nan")
    want = torch.nn.functional.cross_entropy(
        values.double().transpose(1, 2), y, ignore_index=-1, reduction="none"
    )
    assert np.allclose(j.lead_losses(values, y), want.sum(0).numpy(), atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="F22_LABEL"):
        j.lead_losses(values, y + 1)


def test_frozen_capture_and_cleanup(monkeypatch):
    from tests.test_native_m5_post_hit_ten_initial_v1 import synthetic

    model, provider, y, clock = synthetic()
    rows = np.arange(len(clock))
    provider.issue_ns = rows.copy()

    def evaluate(model, provider, pack, clock):
        values = torch.from_numpy(provider.gather(pack["source_rows"], max_rows=256)["seq_x"])
        model(seq_x=values)
        return dict(prior=np.zeros(1), bias=np.zeros(1), hidden=None, constant=None), 1

    monkeypatch.setattr(j.level, "unroll", evaluate)
    with torch.inference_mode():
        _, costs, leads, calls = j.forward(model, provider, rows, y, clock)
    ref = j.init.prefix.init.evaluate(model, provider, rows, y, clock)
    assert calls == 1 and not model._forward_hooks
    assert np.allclose(costs, ref["loss_sums"], rtol=0, atol=1e-9) and np.isclose(
        leads.mean(), costs[-1]
    )


def test_scheduled_inputs_independent_of_known_side():
    t = np.arange(10, dtype=np.int64) * j.task.TICK + int(
        np.datetime64("2021-01-11", "ns").astype(np.int64)
    )
    y = np.array([1, 2, -1, 1, 2, 0, 1, 2, 1, 2], dtype=np.int8)
    issued = np.ones(len(t), dtype=bool)
    issued[2] = False
    gap = np.linspace(-0.1, 0.1, len(t))
    probs = np.ones((len(t), 3))
    probs[:, 1] = np.exp(gap)
    probs /= probs.sum(1)[:, None]
    raw = dict(
        raw=gap,
        probs=probs,
        parts=np.zeros((len(t), 5)),
        first=np.zeros((len(t), 4)),
        turn=np.zeros((len(t), 2)),
    )
    original = j.prepare(raw, t, y, issued, 0.013)
    other = j.prepare(raw, t, np.full_like(y, -1), issued, 0.013)
    assert all(np.array_equal(original[k], other[k]) for k in j.KEYS if k != "side")
    assert original["count"].tolist() == [0, 1, 2, 2, 3, 4, 5, 6, 7, 8]
    assert j.summarize(original, 0.013, slice(None))["raw"]["n"] == 8
    with pytest.raises(ValueError, match="F22_PAIR"):
        j.prepare(raw, t, np.ones_like(y), issued, 0.013)


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    from tests import test_native_m5_post_hit_ten_initial_v1 as original

    monkeypatch.setattr(original, "j", j)
    original.test_protected_route(monkeypatch, tmp_path, dry)
