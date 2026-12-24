"""Synthetic paired fresh-hour heads on the existing chronological INITIAL fixture."""

import math

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as j
from gx1.audit import native_m5_post_hit_h1_initial_v1 as h1
from gx1.audit import native_m5_post_hit_h1_touch_initial_v1 as both
from gx1.audit import native_m5_post_hit_h1_t75_initial_v1 as small
from gx1.audit import native_m5_post_hit_h1_t75_equal_initial_v1 as equal
from gx1.audit import native_m5_post_hit_h1_t75_first_initial_v1 as first75
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize(
    "job", [j, h1, both, small, equal, first75], ids=["m5", "h1", "touch", "t75", "equal", "first75"]
)
@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry, job):
    monkeypatch.setattr(full, "j", job)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def test_initial_binds_its_own_prefix(monkeypatch):
    monkeypatch.setattr(j, "bound_plan", lambda job, prev, tag: (job, prev, tag))
    assert j.plan() == (j, j.prev, "fresh_prefix")
    assert h1.plan() == (h1, h1.prev, "h1_prefix")
    assert h1.PLAN != j.PLAN and h1.PARENT != j.PARENT
    assert both.plan() == (both, both.prev, "h1_touch")
    assert first75.plan() == (first75, first75.prev, "h1_t75_first")
    assert first75.prev.FILE == h1.prev.FILE != small.prev.FILE
    assert first75.protocol()["loss"] == h1.protocol()["loss"]
    assert first75.protocol()["target"] == first75.prev.protocol()["side"] != h1.protocol()["target"]
    assert small.plan() == (small, small.prev, "h1_t75")
    assert equal.NAME == "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_INITIAL_20261224_001"
    assert equal.prev is small.prev
    assert equal.TARGET == small.PARENT != equal.PARENT
    cfg = dict(protocol=equal.protocol(), touch=True, equal_start=True)
    assert j._equal_start(cfg)
    for bad in (dict(touch=False), dict(equal_start=False), dict(protocol=small.protocol())):
        with pytest.raises(ValueError, match="FRESH_EQUAL_ROLE"):
            j._equal_start(dict(cfg, **bad))
    assert equal.protocol()["target"] == small.protocol()["target"]
    assert (
        small.protocol()["target"]
        == small.prev.protocol()["side"]
        != both.protocol()["target"]
    )
    assert small.PLAN != both.PLAN and small.PARENT != both.PARENT
    assert small.protocol()["loss"] == both.protocol()["loss"]
    assert (
        both.protocol()["target"]
        == both.prev.protocol()["side"]
        != h1.protocol()["target"]
    )
    assert h1.protocol()["target"] == h1.prev.protocol()["side"]
    assert (
        j.protocol()["target"] == j.prev.protocol()["side"] != h1.protocol()["target"]
    )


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


def chronology(monkeypatch, n):
    model, provider, y, clock = full.synthetic()
    model.width = 9
    rows = np.arange(n, dtype=np.int64)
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
    item = dict(year=2021, first=0, stop=n, rows=n, batches=n // 256 + 1, tail=8)
    return model, provider, data, item, j.init.evaluate(model, provider, *data)


def test_masked_endpoints_keep_a_real_probe_and_require_support(monkeypatch):
    model, provider, data, item, control = chronology(monkeypatch, 520)
    counts = [2, 1]
    pair = j.heads(model.width, torch.tensor(counts))
    side = np.full(520, -1, np.int8)
    with pytest.raises(ValueError, match="FRESH_PROBE_SUPPORT"):
        j.evaluate(model, provider, data, pair, side, allow_masked=True)
    side[256:259] = [0, 1, 0]
    with pytest.raises(ValueError, match="FRESH_PROBE_SUPPORT"):
        j.evaluate(model, provider, data, pair, side)
    row = j.evaluate(model, provider, data, pair, side, allow_masked=True)
    assert j.check_year(row, item, control, counts, allow_masked=True)
    f = row["fresh"]
    assert f["support"] == [[256, 0, 0], [253, 2, 1], [8, 0, 0]]
    assert f["probe_batches"] == [0, 1, 2]
    left, real, tail = f["gradients"]
    assert left == tail == dict(weight_norm=0, bias_norm=0, max_error=0)
    assert real["weight_norm"] > 0
    bad = dict(f, gradients=[left, real, dict(tail, bias_norm=1.0)])
    with pytest.raises(ValueError, match="FRESH_CONTROL"):
        j.check_year(dict(row, fresh=bad), item, control, counts, allow_masked=True)


def test_frozen_chronology_with_distinct_tail_support(monkeypatch):
    model, provider, data, item, control = chronology(monkeypatch, 264)
    rows = data[0]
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


@pytest.mark.parametrize("pooled", [False, True], ids=["original", "equal"])
def test_h1_touch_initial_counts_both_marginals_and_masks_the_tail(monkeypatch, pooled):
    model, provider, data, item, control = chronology(monkeypatch, 264)
    touch = np.full((264, 2), -1, np.int8)
    touch[:8] = [[0, 0]] * 2 + [[1, 0]] + [[0, 1]] * 4 + [[1, 1]]
    page = dict(counts=[[6, 2], [3, 5]], prior=[0.25, 0.625], support=[256, 2, 1, 4, 1])
    counts = j.start_counts(page, equal=pooled)
    assert counts == ([[9, 7], [9, 7]] if pooled else [[6, 2], [3, 5]])
    assert page["counts"] == [[6, 2], [3, 5]] and page["prior"] == [0.25, 0.625]
    pair = j.heads(model.width, torch.tensor(counts))
    prob = [7 / 16, 7 / 16] if pooled else page["prior"]
    for head in pair:
        torch.testing.assert_close(head.base_log_odds.sigmoid(), torch.tensor(prob))
    row = j.evaluate(model, provider, data, pair, touch, allow_masked=True)
    assert j.check_year(row, item, control, counts, allow_masked=True)
    f = row["fresh"]
    assert f["support"] == [[248, 2, 1, 4, 1], [8, 0, 0, 0, 0]]
    assert f["touch_sha256"] == j.init.decade.digest(touch)
    assert np.sum(f["support"], axis=0).tolist() == page["support"]
    assert f["brier_sum"] == pytest.approx(np.square(touch[:8] - prob).sum() / 512)
    active, tail = f["gradients"]
    assert active["weight_norm"] > 0
    assert tail == dict(weight_norm=0, bias_norm=0, max_error=0)
    with pytest.raises(ValueError, match="FRESH_LOSS"):
        wrong = page["counts"] if pooled else counts[::-1]
        j.check_year(row, item, control, wrong, allow_masked=True)


def test_equal_start_rejects_missing_classes_and_mismatched_hours():
    for counts in (
        [[8, 0], [3, 5]],
        [[6, 2], [3, 4]],
        [[6, 2]],
        [[6.5, 1.5], [3, 5]],
    ):
        with pytest.raises(ValueError, match="FRESH_EQUAL_SUPPORT"):
            j.start_counts(dict(counts=counts), equal=True)


def test_first75_reconciles_each_batch_with_the_prior_target(monkeypatch):
    monkeypatch.setattr(j, "check_result", lambda out, plan: True)
    key = next(iter(j.CONTROLS))
    cut = str(j.CONTROLS[key][0].CUT)
    monkeypatch.setattr(first75, "read", lambda _: dict(batch_support={cut: dict(empty=[], one_sided=1)}))
    fresh = dict(support=[[128, 64, 64], [27, 1, 0]], gradients=[dict(weight_norm=1.0)])
    out = dict(arms={key: dict(years={"2021": dict(fresh=fresh)})})
    plan = dict(parent_result={})
    assert first75.check_result(out, plan)
    for row in ([28, 0, 0], [26, 1, 1]):
        fresh["support"][-1] = row
        with pytest.raises(ValueError, match="FIRST75_INITIAL_SUPPORT"):
            first75.check_result(out, plan)
    fresh["support"][-1] = [27, 1, 0]
    fresh["gradients"][0]["weight_norm"] = 0
    with pytest.raises(ValueError, match="FIRST75_INITIAL_SUPPORT"):
        first75.check_result(out, plan)
