"""Synthetic paired fresh-hour heads on the existing chronological INITIAL fixture."""

import math

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def test_probe_rejects_hidden_gradient_even_with_unchanged_logits():
    rng = torch.get_rng_state()
    pair = j.heads(2, torch.tensor([1, 1]))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(not h.training for h in pair)
    assert pair[0].weight.data_ptr() != pair[1].weight.data_ptr()
    hidden = torch.tensor([[1.0, 2.0], [3.0, 1.0], [100.0, 100.0], [1.0, 0.0]])
    side = torch.tensor([0, 1, -1, 0])
    probe = j.probe(pair, hidden, side)
    assert probe["weight_norm"] == pytest.approx(math.sqrt(0.5) / 256)
    assert probe["bias_norm"] == pytest.approx(0.5 / 256)
    assert all(p.grad is None for h in pair for p in h.parameters())

    def leak(module, args, logit):
        x = args[0][:, 0]
        return logit + (x - x.detach())

    with (
        pair[1].register_forward_hook(leak),
        pytest.raises(ValueError, match="FRESH_HIDDEN_GRADIENT"),
    ):
        j.probe(pair, hidden, side)


def test_frozen_chronology_with_distinct_tail_support(monkeypatch):
    model, provider, y, clock = full.synthetic()
    model.width = 9
    rows = np.arange(264, dtype=np.int64)
    provider.issue_ns = rows + 5
    gather = provider.gather
    provider.gather = lambda ids, max_rows: gather(ids % len(clock), max_rows)
    index = rows % len(clock)
    data = rows, tuple(t[index] for t in y), clock[index]

    def forward(seq_x):
        return model.readout(seq_x), seq_x[:, None] + torch.arange(5)[None, :, None]

    monkeypatch.setattr(model, "forward", forward)
    monkeypatch.setattr(
        j.prefix.s.check, "check_tails", lambda *args: dict.fromkeys(j.TF, {})
    )
    item = dict(year=2021, first=0, stop=len(rows), rows=len(rows), batches=2, tail=8)
    control = j.init.evaluate(model, provider, *data)
    support = [[16, 128, 112], [3, 1, 4]]
    side = np.concatenate(
        [np.repeat(np.array([-1, 0, 1], np.int8), n) for n in support]
    )
    counts = [129, 116]
    pair = j.heads(model.width, torch.tensor(counts))
    row = j.evaluate(model, provider, data, pair, side)
    assert j.check_year(row, item, control, counts)
    assert not model._forward_hooks
    fresh = row["fresh"]
    assert fresh["support"] == support
    assert fresh["nll_sum"] == pytest.approx(
        sum(-n * math.log(n / sum(counts)) for n in counts) / 256
    )
    assert fresh["side_sha256"] == j.init.decade.digest(side)
    with pytest.raises(ValueError, match="FRESH_AXIS"):
        j.evaluate(model, provider, (np.roll(rows, 1), *data[1:]), pair, side)
    for defect in (
        dict(rows_sha256=j.init.decade.digest(rows + 1)),
        dict(hidden_sha256="0" * 64),
        dict(fresh=dict(fresh, support=support[::-1])),
    ):
        with pytest.raises(ValueError, match="FRESH_CONTROL"):
            j.check_year(dict(row, **defect), item, control, counts)
    with pytest.raises(ValueError, match="FRESH_LOSS"):
        j.check_year(row, item, control, counts[::-1])
