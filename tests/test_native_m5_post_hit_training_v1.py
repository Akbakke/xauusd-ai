"""No market inputs. Exercise restart, optimizer ownership and shared dropout."""

import copy
import json
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_training_v1 as post
from tests.test_native_m5_post_hit_v1 import refs, data, up, down
from tests.test_native_m5_passage_conditional_initial_v1 import toys

w = post.w


def basis():
    return dict(
        rows_per_partition=[70855, 70881, 70684, 70943],
        fit_rows=283363,
        batch_rows=256,
        skipped_unsupported_batches=[],
    )


def make():
    original = toys()
    for model in original.values():
        model.shared = torch.nn.Sequential(model.shared, torch.nn.Dropout(0.25))
    return post.twins(original, refs())


def synthetic(count, seed):
    x = np.random.default_rng(seed).normal(size=(count, 7)).astype(np.float32)

    class Provider:
        def gather(self, rows, *, max_rows):
            return {"x": x[rows]}

    targets, clock, *_ = data(up, 99.25, down)
    target = tuple(t.repeat(count, *([1] * (t.ndim - 1))) for t in targets)
    return (
        Provider(),
        dict(values=x, source_rows=np.arange(count)),
        target,
        clock.repeat(count, 1),
    )


def test_real_tail_and_actual_adam_slots_replay_with_matched_dropout(monkeypatch):
    steps = post.visits(basis())
    assert [row[4] for row in steps] == [256, 256, 199, 256]
    assert steps[-1][2:4] == [2022, 0]
    tr = dict(post_hit_recipe=post.recipe(), visits=steps)
    gen = w.batches

    def cpu(provider, pack, targets, clock, index, device, *, expected_rows):
        assert device == "cuda:0" and index in [274, 275, 276, 0]
        return gen(
            provider, pack, targets, clock, 0, "cpu", expected_rows=expected_rows
        )

    monkeypatch.setattr(w, "batches", cpu)
    torch.manual_seed(8962)
    joint = make()
    original = []
    for cursor, position in enumerate(steps, 1):
        result = post.step(*joint, synthetic(position[4], cursor), cursor, position)
        original.append(result)
        if cursor == 2:
            saved = w.snapshot(*joint, cursor, tr)
    assert json.loads(saved["manifest"].tobytes())["recipe"] == tr["post_hit_recipe"]
    expected = w.digest(w.snapshot(*joint, 4, tr))
    cold = make()
    with pytest.raises(ValueError, match="POST_CHECKPOINT_CONTRACT"):
        w.snapshot(*cold, 0, {})
    with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
        w.restore(*cold, saved, 2, {**tr, "visits": steps[::-1]}, w.digest(saved))
    w.restore(*cold, saved, 2, tr, w.digest(saved))
    observed = []
    for cursor, visit in enumerate(steps[2:], 3):
        observed.append(post.step(*cold, synthetic(visit[-1], cursor), cursor, visit))
    assert expected == w.digest(w.snapshot(*cold, 4, tr))
    warm = dict(
        trajectory=tr,
        cursor=4,
        steps=original,
        final_sha256=expected,
        checkpoint_sha256=w.digest(saved),
    )
    result = dict(warm, steps=observed)
    post.require_replay(result, warm)
    assert all(
        set(group) == {"opposite", "close"}
        for group in observed[0]["candidate"]["contacts"].values()
    )
    for name in ("trajectory", "steps", "final_sha256", "checkpoint_sha256", "cursor"):
        with pytest.raises(ValueError, match="POST_EXACT_REPLAY"):
            post.require_replay({**result, name: None}, warm)


def test_real_native_family_gradients_from_each_new_term():
    from tests.test_native_m5_passage_conditional_paths_v1 import sequence

    model, run, _ = sequence()
    post.task.attach(model, refs())
    y, clock, *_ = data(up, 99.25, down)
    with torch.no_grad():
        model.readout.opposite.weight.normal_(std=0.003)
        model.readout.close_weight.normal_(std=0.003)
        model.backbone.specialist_out.weight.normal_(std=0.003)
    output, _ = run(model)
    values = post.path.terms(output, *y, clock, nominal_batch_rows=256)
    for cost in values[1:]:
        norms = post.contact(model, cost)
        assert len(norms) == 16 and min(norms.values()) > 0
    assert not any(v.grad is not None for v in model.parameters())


def test_inputs_reject_schedule_or_budget_drift():
    for key, value in (
        ("fit_rows", 280000),
        ("batch_rows", 128),
        ("skipped_unsupported_batches", [2]),
    ):
        with pytest.raises(ValueError, match="EPOCH_BASIS"):
            post.visits({**basis(), key: value})
    counts = copy.deepcopy(basis())
    counts["rows_per_partition"][0] += 1
    counts["rows_per_partition"][1] -= 1
    with pytest.raises(ValueError, match="POST_MECHANICS_ORDER"):
        post.visits(counts)
