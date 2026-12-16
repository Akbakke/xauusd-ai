from copy import deepcopy

import pytest
import torch

from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as work


def test_trajectory_preserves_all_price_visits_and_exact_sparse_h1_schedule(monkeypatch):
    schedule = {"logical_batches": 3694, "batches_per_pass": 3694, "batch_rows": 96,
                "tail_rows": 22, "passes": 1, "qualification_batch_order": [], "update_flags": [True] * 3694}
    baseline = {"schedule": schedule, "training_objective": {"auxiliary_loss_weight": 0.0},
                "data_refs": {"fit_statistics": {"fixture": "original JOINT FIT"}}}
    original = deepcopy(baseline)
    monkeypatch.setattr(work.price, "_price_training_trajectory", lambda *_: baseline)
    empty = {228, 328, 441, 452, 514, 535, 821, 1542, 1791, 1854, 2261, 2573, 2965, 3406}
    known = [0 if index in empty else 10 for index in range(3694)]
    support = {"fixture": "bound support"}
    trajectory = work._trajectory({}, {}, ["price"], {"library_versions": {}, "gpu": {}}, support, known)
    assert trajectory["schedule"] == {**schedule, "scope": "one_complete_chronological_whole_h1_TRAIN_pass"}
    h1 = trajectory["whole_h1_side_supervision"]
    assert h1["tf_index"] == 2 and h1["output"] == "side_logits"
    assert {index for index, flag in enumerate(h1["update_flags"]) if not flag} == empty
    assert sum(h1["update_flags"]) == 3680
    assert trajectory["whole_h1_support_result"] == support and trajectory["data_refs"] == baseline["data_refs"]
    assert baseline == original
    assert len(work.CHECKPOINT_NAMES) == 15
    assert work.CHECKPOINT_NAMES[0] == "CURSOR000256" and work.CHECKPOINT_NAMES[-1] == "FINAL003694"


def test_prefix_roundtrip_requires_exact_live_state_after_canonical_restore(monkeypatch):
    checkpoint = {"path": "/synthetic/CURSOR000256.pt", "sha256": "1" * 64}
    binding = {"path": "/synthetic/plan.json", "sha256": "2" * 64}
    proof = dict.fromkeys(work.frozen.FULL10, "3" * 64)
    receipt = {"cursor": 256, "plan": binding, "checkpoint": checkpoint, "selected_canonical_batches": [],
               "proof": proof, "outside": {"frozen": True}}
    saved = {"receipt_document": receipt}
    steps = [{"canonical_batch": index} for index in range(256)]
    trajectory = {"schedule": {"logical_batches": 3694, "batches_per_pass": 3694, "update_flags": [True] * 3694},
                  "optimizer_parameter_names": ["selected"]}
    checkpoint_reads = []
    restores = []

    def load(path, **kwargs):
        assert path == checkpoint["path"] and kwargs == {"map_location": "cpu", "weights_only": True}
        checkpoint_reads.append(path)
        return {"disk": "checkpoint"}

    def restore(_model, _optimizer, payload, **kwargs):
        assert payload == {"disk": "checkpoint"}
        assert kwargs["expected_cursor"] == 256 and kwargs["expected_state_proof"] == proof
        assert kwargs["original_plan_ref"] == binding and kwargs["trajectory"] == trajectory
        restores.append(True)
        return work.train.position(trajectory["schedule"], 256)

    monkeypatch.setattr(work.frozen, "ref", lambda _: checkpoint)
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(work.train, "strict_restore", restore)
    monkeypatch.setattr(work.train, "make_checkpoint", lambda *_, **__: proof)
    monkeypatch.setattr(work.train, "checkpoint_proof", lambda capsule: capsule)
    monkeypatch.setattr(work.price, "_old", lambda: type("Old", (), {"_outside": staticmethod(lambda _: receipt["outside"])})())
    counts = {"checkpoint_loads": 0, "model_restores": 0}
    result = work._strict_prefix_roundtrip(None, None, trajectory, binding, saved, {}, {}, steps, {}, counts)
    assert checkpoint_reads == [checkpoint["path"]] and restores == [True]
    assert result["cursor"] == result["next_canonical_batch"] == 256 and result["full10"] == proof
    assert counts == {"checkpoint_loads": 1, "model_restores": 1}
    before_after = iter([proof, {**proof, "optimizer_state": "4" * 64}])
    monkeypatch.setattr(work.train, "make_checkpoint", lambda *_, **__: next(before_after))
    with pytest.raises(RuntimeError, match="PREFIX_DISK_TO_LIVE_BITEXACT"):
        work._strict_prefix_roundtrip(None, None, trajectory, binding, saved, {}, {}, steps, {}, counts)
