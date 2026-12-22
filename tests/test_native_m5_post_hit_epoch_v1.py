"""The full matched traversal is distinct from the short mechanics jobs."""

import pytest
import torch
from gx1.audit import native_m5_post_hit_epoch_v1 as ep
from gx1.audit import native_m5_first_passage_training_run_v1 as run
from tests.test_native_m5_post_hit_training_v1 import basis, make, synthetic
from tests.test_native_m5_post_hit_v1 import both, data


def test_every_real_visit_and_its_tail():
    ordered = ep.visits(basis())
    assert len(ordered) == 1109
    offset = 0
    for year, n in enumerate(basis()["rows_per_partition"], 2021):
        for j in range(0, n, 256):
            assert ordered[offset] == [offset + 1, 1, year, j // 256, min(256, n - j)]
            offset += 1
    assert offset == 1109
    assert ordered[274:278] == ep.post.visits(basis())
    for delta in (1, -1):
        bad = basis()
        bad["rows_per_partition"][2] += delta
        bad["rows_per_partition"][3] -= delta
        with pytest.raises(ValueError, match="ONE_EPOCH"):
            ep.visits(bad)


def test_deadline_changes_only_for_registered_epochs():
    changed = run.limits(ep.ROLE)
    assert {k for k, v in changed.items() if run.LIMITS[k] != v} == {
        "MODEL_MAX_WALL_SECONDS",
        "MAX_WALL_SECONDS",
    }
    assert (changed["MAX_WALL_SECONDS"], changed["MODEL_MAX_WALL_SECONDS"]) == (
        21630,
        21600,
    )
    assert run.limits("tepoch") == changed
    assert run.ROLES["tepoch"] == "M5_FIRST_PASSAGE_TEPOCH_20261221_001"
    assert run.limits("tresume") == dict(run.LIMITS, MAX_WALL_SECONDS=3630, MODEL_MAX_WALL_SECONDS=3600)
    assert run.limits("f22r") == run.limits("tresume")
    assert run.limits("h22r") == changed
    assert run.limits("f23r") == changed
    assert run.limits("h23r") == run.limits("h23s") == run.limits("f24r") == run.limits("h24r") == changed
    for role in set(run.ROLES) - {ep.ROLE, "tepoch", "tresume", "f22r", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r"}:
        assert run.limits(role) == run.LIMITS
    assert run.ROLES[ep.ROLE] == "M5_FIRST_PASSAGE_PEPOCH_20261220_001"
    with pytest.raises(ValueError, match="REGISTERED_TRAINER"):
        run.limits("pepoch2")
    assert ep.recipe() == dict(
        ep.post.recipe(),
        order=ep.recipe()["order"],
        checkpoint_after=[277, 554, 831, 1109],
        full_epoch=True,
        updates_per_arm=1109,
    )
    assert not ep.recipe()["DEV"] and not ep.evaluation()["TEST"]


def test_preparation_detects_a_batch_without_a_second_risk():
    y, clock, *_ = data(first=both)
    with pytest.raises(ValueError, match="EPOCH_EMPTY_COMPONENT"):
        ep.support(y, clock, 0, 1)
    _, _, target, opened = synthetic(28, 7)
    assert min(ep.support(target, opened, 0, 28)) > 0
    with pytest.raises(ValueError, match="EPOCH_BATCH_SIZE"):
        ep.support(target, opened, 0, 27)


def test_epoch_offset_and_state_can_never_accept_rehearsal(monkeypatch, tmp_path):
    torch.manual_seed(243)
    pair = make()
    w = ep.w
    gen = w.batches

    def cpu(provider, pack, targets, clock, index, device, *, expected_rows):
        return gen(
            provider, pack, targets, clock, 0, "cpu", expected_rows=expected_rows
        )

    monkeypatch.setattr(w, "batches", cpu)
    tr = dict(post_hit_recipe=ep.recipe(), visits=ep.visits(basis()))
    plan = dict(
        trajectory=tr,
        output_names=[ep.checkpoint(y) for y in ep.a.TRAIN],
        output_root=str(tmp_path),
    )
    original = synthetic(256, 2)
    with pytest.raises(ValueError, match="POST_STEP"):
        ep.post.step(*pair, original, 1, ep.post.visits(basis())[0], full_epoch=True)
    ep.post.step(*pair, original, 1, tr["visits"][0], full_epoch=True)
    saved = w.snapshot(*pair, 1, tr)
    digest = w.digest(saved)
    name, rec, actual = ep.save(plan, {}, *pair, 1, 2021)
    assert rec["arrays"]["path"] == str(tmp_path / name)
    assert actual == digest == w.digest(w.snapshot(*pair, 1, tr))
    with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
        w.restore(*pair, saved, 1, dict(tr, post_hit_recipe=ep.post.recipe()), digest)
    with pytest.raises(ValueError, match="POST_CHECKPOINT_CONTRACT"):
        w.snapshot(
            *pair, 1, dict(tr, post_hit_recipe=dict(ep.recipe(), updates_per_arm=1110))
        )
    ep.post.step(*pair, synthetic(28, 3), 2, [2, 1, 2023, 276, 28], full_epoch=True)
    assert all(
        int(opt.state[model.readout.weight]["step"]) == 2
        for model, opt in zip(pair[0].values(), pair[1].values(), strict=True)
    )
