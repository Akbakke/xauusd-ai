"""Synthetic CPU checks for the centered-UP WARM/COLD mechanics owner."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_future_state_training_v1 as training
from gx1.audit import native_m5_price_fact_centered_up_gradient_v1 as route
from gx1.audit import native_m5_price_fact_centered_up_mechanics_work_v1 as work
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS, TICK_NS
from tests.test_native_future_state_cuda_qualification_v1 import fake_cuda_rng
from tests.test_native_m5_price_fact_centered_up_gradient_probe_work_v1 import WIDTH, _Surrogate, _truth


FIT_ROWS = 354_550
TRAIN_M = 212_730_000
RUNTIME = {"library_versions": {"synthetic": "same"}, "gpu": {"name": "synthetic"}}
PLAN = {"path": "/synthetic/WARM_PLAN.json", "sha256": "a" * 64}
CHECKPOINT_NAME = "CURSOR001.pt"


class _TrainingSurrogate(_Surrogate):
    def __init__(self):
        super().__init__()
        with torch.no_grad():
            for head in self.readout.price_fact_heads.values():
                head.weight.zero_()
                head.bias.zero_()

    def trainable_parameters(self):
        return [parameter for _, parameter in self.trainable_named_parameters()]

    def forward(self, projection_input):
        projection_output = self.backbone.entry_q_joint_in(projection_input)
        hidden = torch.nn.functional.gelu(projection_output)
        heads = self.readout.price_fact_heads
        inputs = {key: hidden[:, 0, :] for key in heads}
        output = {key: head(inputs[key]) for key, head in heads.items()}
        output["activity_logits"] = self.readout.auxiliary(hidden[:, 0, :])
        return output, inputs[work.UP], projection_output


def _factory(contract):
    torch.manual_seed(67)
    model = _TrainingSurrogate().train()
    model.research_objective = contract
    recipe = deepcopy(execution.RECIPE)
    return model, torch.optim.AdamW(model.trainable_parameters(), **recipe["optimizer"])


@pytest.fixture
def mechanics(monkeypatch):
    fake_cuda_rng(monkeypatch)
    monkeypatch.setattr(training.core, "future_cuda_require_runtime", lambda _runtime: None)
    monkeypatch.setattr(execution, "require_model_contract", lambda contract: contract)

    def cpu_state(model):
        return training.core.state_sha({
            "model": model.state_dict(), "rng": training.core.training_rng(),
            "modes": {name: module.training for name, module in model.named_modules()},
            "grad_none": all(parameter.grad is None for parameter in model.parameters()),
        })

    monkeypatch.setattr(work.legacy, "cuda_state", cpu_state)
    monkeypatch.setattr(work.price._old(), "_outside", lambda _model: {"synthetic_frozen_surface": True})
    batches = {0: _truth(96), 2: _truth(96), 3693: _truth(22)}
    batches[0]["net_change_bps"][:, -1] = 3.0
    batches[2]["issue_ns"] += 2 * 96 * TICK_NS
    batches[3693]["issue_ns"] += 2 * 288 * TICK_NS
    for canonical, truth in batches.items():
        truth["source_rows"] += canonical * 96
        truth["net_change_bps"][:, 1] *= 1e6

    def forward(model, ctx, take, counts):
        rows = len(take)
        features = torch.randn(rows, 5, 4 * WIDTH, dtype=torch.float32,
                               generator=torch.Generator().manual_seed(rows))
        if model.training and torch.is_grad_enabled():
            features = features + torch.rand((), dtype=features.dtype)
        output, _, _ = model(features)
        counts["provider_packet_gathers"] += 1
        counts["NN_forwards"] += 1
        counts["forward_rows"] += rows
        return output

    monkeypatch.setattr(work.price, "_price_forward", forward)
    context = {
        "provider": object(), "input_binding": {},
        "price_statistics": {"RMS_bps_float64": [1.0] * len(PRICE_FACT_HORIZONS),
                             "fit_cutoff_ns": TRAIN_UPPER_NS, "rows": FIT_ROWS, "global_TRAIN_M": TRAIN_M},
    }
    return batches, context


def _step(mechanics, model, optimizer, counts, *, logical, canonical):
    batches, context = mechanics
    return work._training_step(model, optimizer, context, batches[canonical], counts,
                               logical=logical, canonical=canonical, recipe=execution.RECIPE)


def _checkpoint(model, optimizer, trajectory, steps):
    return training.make_checkpoint(model, optimizer, trajectory=trajectory, original_plan_ref=PLAN,
                                    lane="qualification", cursor=len(steps), steps=steps, scores={},
                                    producer_runtime=RUNTIME, optimizer_parameter_names=trajectory["optimizer_parameter_names"])


def _file_ref(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def _trajectory(model, mechanics):
    batches, context = mechanics
    names = [name for name, _ in model.trainable_named_parameters()]
    contract = model.research_objective
    contract["price_fact_task_contract"] = {"issue_ns_sha256": "b" * 64, "source_rows_sha256": "c" * 64}
    contract["price_fact_fit_statistics"] = context["price_statistics"]
    refs = dict.fromkeys((
        "normalization", "input_binding", "target_arrays", "target_certificate", "task_contract", "fit_statistics",
        "direction_path_task_contract", "direction_path_target_certificate", "direction_path_fit_statistics",
        "direction_path_target_arrays", "price_fact_task_contract", "price_fact_target_certificate",
        "price_fact_fit_statistics", "price_fact_target_arrays", "initial_plan", "initial_result",
        "initial_terminal", "initial_prediction",
    ), {"path": "/synthetic/FIXTURE.json", "sha256": "d" * 64})
    owners = {"synthetic_worker.py": "e" * 64}
    aux0 = {
        "name": execution.ABLATION_SCI_005_NAME, "schema_version": execution.TRAINING_SCHEMA,
        "model_function": execution.MODEL_FUNCTION, "role": "scientific", "recipe": execution.RECIPE,
        "training_objective": {"auxiliary_loss_weight": 0.0}, "source_owners": owners, "inputs": refs,
        "metadata": {"model_contract": contract, "runtime": RUNTIME,
                     "batch_support": {"batches": 3694, "tail_rows": 22, "any_known_by_batch": [True] * 3694}},
    }
    panels = {index: {"rows": len(truth["issue_ns"])} for index, truth in batches.items()}
    return work._trajectory(aux0, owners, names, panels, RUNTIME)


def _receipt(checkpoint, *, binding, parent):
    cursor = checkpoint["position"]["logical_cursor"]
    return {"plan": PLAN, "checkpoint": binding, "proof": training.checkpoint_proof(checkpoint),
            "cursor": cursor, "outside": {"synthetic_frozen_surface": True}, "parent_process": parent,
            "selected_canonical_batches": [0, 2, 3693],
            "cursor_semantics": "selected_qualification_batch_count_not_scientific_TRAIN_prefix"}


@pytest.fixture
def warm(tmp_path, mechanics):
    model, optimizer = _factory({"price_fact_output_keys": list(work.PRICE_KEYS)})
    trajectory = _trajectory(model, mechanics)
    counts = defaultdict(int)
    first = _step(mechanics, model, optimizer, counts, logical=0, canonical=0)
    first_path = tmp_path / CHECKPOINT_NAME
    cursor_one = _checkpoint(model, optimizer, trajectory, [first])
    torch.save(cursor_one, first_path)
    parent = {"pid": 7001, "start_ticks": 123}
    receipt = _receipt(cursor_one, binding=_file_ref(first_path), parent=parent)
    mixed = _step(mechanics, model, optimizer, counts, logical=1, canonical=2)
    tail = _step(mechanics, model, optimizer, counts, logical=2, canonical=3693)
    steps = [first, mixed, tail]
    reference = _receipt(_checkpoint(model, optimizer, trajectory, steps),
                         binding={"path": "/synthetic/REFERENCE_CURSOR003.pt", "sha256": "f" * 64}, parent=parent)
    result = {"trajectory": trajectory, "steps": steps}
    prepared = {"warm": {"plan": PLAN, "result": result, "checkpoint": receipt, "reference": reference}}
    return SimpleNamespace(model=model, optimizer=optimizer, counts=counts, trajectory=trajectory, prepared=prepared,
                           checkpoint_path=first_path, steps=steps, reference=reference)


def test_real_warm_steps_and_restored_tail_match_all_ten_checkpoint_proofs(warm, mechanics, monkeypatch):
    assert warm.trajectory["training_objective"] == {"auxiliary_loss_weight": 0.0}
    assert warm.trajectory["schedule"]["qualification_batch_order"] == [0, 2, 3693]
    assert warm.trajectory["up_gradient_routing"]["method"] == route.ROUTING_ID
    assert [step["canonical_batch"] for step in warm.steps] == [0, 2, 3693]
    assert [step["rows"] for step in warm.steps] == [96, 96, 22]
    assert warm.counts["optimizer_updates"] == 3
    assert all(step["native_forward_bitexact"] and 0. < step["applied_clip_scale"] < 1. for step in warm.steps)
    factory, mixed, tail = (step["preclip"] for step in warm.steps)
    assert all(step["preclip"]["live_hidden_vjp_oracle"] for step in warm.steps)
    assert factory["hidden_vjp_l2"] == factory["route_delta_l2"] == 0.
    assert all(value > 0. for value in mixed["long_hidden_correction_l2"].values())
    assert tail["long_hidden_correction_l2"] == {"240": 0., "1440": 0.}
    assert all(parameter.grad is None for parameter in warm.model.parameters())
    assert not any(parameter in warm.optimizer.state for parameter in warm.model.readout.auxiliary.parameters())

    stopped = []
    monkeypatch.setattr(training.core, "require_checkpoint_parent_stopped", stopped.append)
    cold, optimizer = _factory(warm.model.research_objective)
    counts = defaultdict(int)
    steps, scores, restored_proof = work._restore_warm(cold, optimizer, warm.trajectory, warm.prepared, RUNTIME, counts)
    assert restored_proof == warm.prepared["warm"]["checkpoint"]["proof"] and len(restored_proof) == 10
    assert stopped == [warm.prepared["warm"]["checkpoint"]["parent_process"]]
    assert steps == warm.steps[:1] and scores == {}
    steps.append(_step(mechanics, cold, optimizer, counts, logical=1, canonical=2))
    steps.append(_step(mechanics, cold, optimizer, counts, logical=2, canonical=3693))
    assert counts["optimizer_updates"] == 2
    capsule = _checkpoint(cold, optimizer, warm.trajectory, steps)
    replay = _receipt(capsule,
                      binding={"path": "/synthetic/REPLAYED_CURSOR003.pt", "sha256": "1" * 64},
                      parent={"pid": 7002, "start_ticks": 124})
    work._cold_parity(replay, warm.reference, steps, warm.steps)
    assert replay["proof"] == warm.reference["proof"]
    assert all(parameter.grad is None for parameter in cold.parameters())

    changed = deepcopy(capsule)
    slot = next(iter(changed["optimizer_state"]["state"].values()))["exp_avg"].flatten()
    slot[0] = torch.nextafter(slot[0], torch.full_like(slot[0], float("inf")))
    approximate = {**replay, "proof": training.checkpoint_proof(changed)}
    assert approximate["proof"]["optimizer_state"] != replay["proof"]["optimizer_state"]
    with pytest.raises(RuntimeError, match="COLD_FULL10_BITEXACT"):
        work._cold_parity(approximate, warm.reference, steps, warm.steps)


def test_cold_rejects_a_resealed_bad_optimizer_slot_before_model_copy(warm, monkeypatch):
    checkpoint = torch.load(warm.checkpoint_path, weights_only=True, map_location="cpu")
    moments = next(iter(checkpoint["optimizer_state"]["state"].values()))
    moments["exp_avg"] = torch.zeros(1, dtype=torch.float32)
    torch.save(checkpoint, warm.checkpoint_path)
    receipt = warm.prepared["warm"]["checkpoint"]
    receipt.update(checkpoint=_file_ref(warm.checkpoint_path), proof=training.checkpoint_proof(checkpoint))
    monkeypatch.setattr(training.core, "require_checkpoint_parent_stopped", lambda _identity: None)
    model, optimizer = _factory(warm.model.research_objective)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Invalid optimizer slots reached parameter copy")

    monkeypatch.setattr(model, "load_state_dict", forbidden)
    with pytest.raises(ValueError, match="CHECKPOINT_OPTIMIZER_SLOTS"):
        work._restore_warm(model, optimizer, warm.trajectory, warm.prepared, RUNTIME, defaultdict(int))
    assert optimizer.state == {}


def test_factory_initial_forward_reuses_exact_archive_and_rejects_one_ulp_difference(mechanics):
    batches, context = mechanics
    model, optimizer = _factory({"price_fact_output_keys": list(work.PRICE_KEYS)})
    batch = batches[2]
    with torch.no_grad():
        output = work.price._price_forward(model, context, np.arange(96), defaultdict(int))
    expected = {key: value.detach().numpy().copy() for key, value in output.items()}
    reference = {key: np.concatenate((np.zeros((192, *value.shape[1:]), dtype=value.dtype), value))
                 for key, value in expected.items()}
    counts = defaultdict(int)
    proof = work._initial_forward(model, context, batch, reference, counts)
    assert proof["exact_logits"] and counts["NN_forwards"] == 1 and counts["optimizer_updates"] == 0
    assert optimizer.state == {} and all(parameter.grad is None for parameter in model.parameters())

    logits = reference[work.UP]
    row, column = 192, 0
    logits[row, column] = np.nextafter(logits[row, column], np.float32(np.inf))
    with pytest.raises(RuntimeError, match="EXACT_NATIVE_INITIAL_LOGITS"):
        work._initial_forward(model, context, batch, reference, counts)
    assert counts["optimizer_updates"] == 0 and optimizer.state == {}


def test_mixed_update_rejects_reusing_one_m5_view_across_price_heads(mechanics, monkeypatch):
    model, optimizer = _factory({"price_fact_output_keys": list(work.PRICE_KEYS)})
    counts = defaultdict(int)
    _step(mechanics, model, optimizer, counts, logical=0, canonical=0)

    before = training.core.state_sha((model.state_dict(), optimizer.state_dict()))
    monkeypatch.setattr(model, "forward", lambda values: _Surrogate.forward(model, values))
    with pytest.raises(RuntimeError, match="CENTERED_UP_MECHANICS_PRECLIP_UP_VIEW_ORACLE"):
        _step(mechanics, model, optimizer, counts, logical=1, canonical=2)
    assert counts["backward_calls"] == 2 and counts["optimizer_updates"] == 1
    assert training.core.state_sha((model.state_dict(), optimizer.state_dict())) == before
