"""Synthetic TRAIN mechanics only. No market artifacts, CUDA or policy writes."""

import pytest
import torch
from gx1.audit import native_m5_post_hit_ten_training_v1 as ten
from tests.test_native_m5_post_hit_training_v1 import synthetic, make

post, w = ten.post, ten.w


def schedule():
    counts = (71107, 70873, 70568, 70830, 70692, 71033, 70855, 70881, 70684, 70943)
    return [
        dict(year=2015 + i, rows=n, first=sum(counts[:i]), stop=sum(counts[:i+1]),
             batches=(n + 255) // 256, tail=n % 256)
        for i, n in enumerate(counts)
    ]


def test_exact_train_once_and_short_boundary():
    plan = schedule()
    full = ten.visits(plan, True)
    assert len(full) == 2772 and sum(x[-1] for x in full) == 708466
    assert ten.visits(plan, False) == full[275:279]
    assert [x[-1] for x in full[275:279]] == [256, 256, 195, 256]
    assert full[-1][2:] == [2024, 277, 31]
    assert ten.recipe(True)["parameters"] == post.recipe()["parameters"]
    assert ten.recipe(True)["arms"] == ["sequence"]


@pytest.mark.parametrize("key", ["tail", "year", "first", "stop", "batches", "rows"])
def test_year_drift(key):
    bad = schedule()
    bad[5][key] += 1
    with pytest.raises(ValueError, match="TEN_"):
        ten.visits(bad, True)


def single():
    m, o = make()
    return {"sequence": m["sequence"]}, {"sequence": o["sequence"]}


def test_real_single_sequence_adam_restart(monkeypatch):
    torch.manual_seed(1284)
    batches = w.batches

    def cpu(provider, pack, targets, clock, index, device, *, expected_rows, sequence_only):
        assert device == "cuda:0" and sequence_only and "values" not in pack
        return batches(provider, pack, targets, clock, 0, "cpu",
                       expected_rows=expected_rows, sequence_only=True)

    monkeypatch.setattr(w, "batches", cpu)
    seq = ten.visits(schedule(), False)
    tr = dict(post_hit_recipe=ten.recipe(False), visits=seq)

    def update(pair, n):
        _, _, _, index, size = seq[n-1]
        provider, pack, y, clock = synthetic(size, n)
        del pack["values"]
        return post.update(*pair, (provider, pack, y, clock), n, index, size)

    warm = single()
    update(warm, 1)
    update(warm, 2)
    saved = w.snapshot(*warm, 2, tr)
    expected = [update(warm, 3), update(warm, 4)]
    assert set(expected[0]["contacts"]["sequence"]) == {"opposite", "close"}
    final = w.digest(w.snapshot(*warm, 4, tr))
    cold = single()
    with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
        w.restore(*cold, saved, 2, dict(tr, post_hit_recipe=ten.recipe(True)), w.digest(saved))
    w.restore(*cold, saved, 2, tr, w.digest(saved))
    assert expected == [update(cold, 3), update(cold, 4)]
    assert final == w.digest(w.snapshot(*cold, 4, tr))


def test_reject_undeclared_compact_features():
    provider, pack, target, clock = synthetic(9, 1)
    with pytest.raises(ValueError, match="BATCH_AXES"):
        list(w.batches(provider, pack, target, clock, 0, "cpu", expected_rows=9, sequence_only=True))
    with pytest.raises(ValueError, match="TEN_FORWARD"):
        w.forward({"compact": None}, None, {})
