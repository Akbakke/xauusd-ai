"""Exact pre-2022 chronological pass and 36-row year-end replay."""

import torch
import pytest
from gx1.audit import native_m5_post_hit_prefix_training_v1 as j
from tests import test_native_m5_post_hit_ten_training_v1 as base


def history():
    sched = base.schedule()[:7]
    last = sched[-1]
    last.update(rows=70590, batches=276, tail=190, stop=last["first"] + 70590)
    return sched


def test_unpadded_earlier_history_and_matched_control():
    full = j.visits(history(), True, history=True)
    brief = j.visits(history(), False, history=True)
    assert len(full) == 1939 and sum(v[-1] for v in full) == 495693
    assert brief == full[1382:1386] and [v[-1] for v in brief] == [256, 256, 36, 256]
    assert full[-1] == [1939, 1, 2021, 275, 190]
    assert j.recipe(True, history=True)["checkpoint_after"] == list(range(2015, 2022))
    assert j.evaluation(history=True)["gate"] == j.evaluation()["gate"]
    a, b = j.recipe(True, history=True), j.recipe(True)
    assert {k for k in a if a[k] != b[k]} == {"role", "order", "checkpoint_after"}
    for rows in (base.schedule()[:7], base.schedule(), history()[1:], history()[:-1]):
        with pytest.raises(ValueError):
            j.visits(rows, True, history=True)
    with pytest.raises(ValueError):
        j.visits(history(), True)


def test_replay_through_shortest_tail(monkeypatch):
    torch.manual_seed(1284)
    w = j.w
    batches = w.batches

    def cpu(provider, pack, target, clock, index, device, *, expected_rows, sequence_only):
        assert device == "cuda:0" and sequence_only and index in (274, 275, 276, 0)
        return batches(
            provider, pack, target, clock, 0, "cpu", expected_rows=expected_rows, sequence_only=True
        )

    monkeypatch.setattr(w, "batches", cpu)
    visits = j.visits(history(), False, history=True)
    tr = dict(visits=visits, post_hit_recipe=j.recipe(False, history=True))

    def apply(pair, cursor):
        _, _, _, idx, n = visits[cursor - 1]
        provider, pack, target, clock = base.synthetic(n, cursor)
        del pack["values"]
        return j.post.update(*pair, (provider, pack, target, clock), cursor, idx, n)

    model = base.single()
    apply(model, 1)
    apply(model, 2)
    saved = w.snapshot(*model, 2, tr)
    expected = [apply(model, 3), apply(model, 4)]
    digest = w.digest(w.snapshot(*model, 4, tr))
    cold = base.single()
    for other in (j.recipe(True, history=True), j.recipe(False), j.ten.recipe(False)):
        with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
            w.restore(*cold, saved, 2, dict(tr, post_hit_recipe=other), w.digest(saved))
    w.restore(*cold, saved, 2, tr, w.digest(saved))
    assert expected == [apply(cold, 3), apply(cold, 4)]
    assert digest == w.digest(w.snapshot(*cold, 4, tr))
