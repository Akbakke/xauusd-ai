"""Proof of the actual partial prefix and checkpoint identity on CPU synthetic rows."""

import pytest
import torch
from gx1.audit import native_m5_post_hit_prefix_training_v1 as fit
from tests import test_native_m5_post_hit_ten_training_v1 as base


def schedule():
    return [dict(first=826029, stop=896619, year=2021, rows=70590, batches=276, tail=190)]


def test_replay_matches_tail_and_single_owner():
    full = fit.visits(schedule(), True)
    short = fit.visits(schedule(), False)
    assert (
        short == full[-4:] and sum(r[-1] for r in short) == 958 and sum(r[-1] for r in short[2:]) == 446
    )
    assert sum(r[-1] for r in full) == 70590
    for field, v in (
        ("stop", 896884),
        ("rows", 70855),
        ("year", 2022),
        ("batches", 277),
        ("tail", 199),
    ):
        with pytest.raises(ValueError):
            fit.visits([dict(schedule()[0], **{field: v})], False)
    assert fit.recipe(True)["arms"] == ["sequence"] and fit.recipe(True)["parameters"] == fit.w.OPT


def test_real_adam_warm_and_cold_with_short_last_batch(monkeypatch):
    torch.manual_seed(1284)
    w = fit.w
    batches = w.batches

    def cpu(provider, pack, targets, clock, index, device, *, expected_rows, sequence_only):
        assert device == "cuda:0" and sequence_only and expected_rows == (190 if index == 275 else 256)
        return batches(
            provider, pack, targets, clock, 0, "cpu", expected_rows=expected_rows, sequence_only=True
        )

    monkeypatch.setattr(w, "batches", cpu)
    v = fit.visits(schedule(), False)
    tr = dict(post_hit_recipe=fit.recipe(False), visits=v)

    def step(pair, i):
        _, _, _, k, n = v[i - 1]
        provider, pack, y, clock = base.synthetic(n, i)
        del pack["values"]
        return fit.post.update(*pair, (provider, pack, y, clock), i, k, n)

    warm = base.single()
    step(warm, 1)
    step(warm, 2)
    saved = w.snapshot(*warm, 2, tr)
    expected = [step(warm, 3), step(warm, 4)]
    final = w.digest(w.snapshot(*warm, 4, tr))
    cold = base.single()
    with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
        w.restore(*cold, saved, 2, dict(tr, post_hit_recipe=fit.recipe(True)), w.digest(saved))
    w.restore(*cold, saved, 2, tr, w.digest(saved))
    assert expected == [step(cold, 3), step(cold, 4)]
    assert w.digest(w.snapshot(*cold, 4, tr)) == final
