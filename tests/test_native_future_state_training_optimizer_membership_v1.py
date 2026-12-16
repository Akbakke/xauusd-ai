"""Tiny synthetic AdamW membership checks; no native data/model or GPU work."""
import copy
import hashlib
import io
import json
import random

import numpy as np
import pytest
import torch
from torch import nn

from gx1.audit import native_future_state_training_v1 as owner
from tests.test_native_future_state_training_v1 import fake_rng, reference, runtime


class TinySubset(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(2, 3), nn.Dropout(.2))
        self.readout = nn.Linear(3, 1)
        self.unused = nn.Linear(3, 1)
        self.unused.requires_grad_(False)

    def forward(self, x):
        return self.readout(self.backbone(x))


def fresh():
    torch.manual_seed(29); random.seed(29); np.random.seed(29)
    model = TinySubset()
    named = tuple((n, p) for n, p in model.named_parameters() if p.requires_grad)
    options = {**owner.core.ADAMW_RECIPE, 'betas': tuple(owner.core.ADAMW_RECIPE['betas'])}
    return model, torch.optim.AdamW([p for _, p in named], **options), [n for n, _ in named]


def step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    # Exercise all stochastic generators authenticated by existing restore.
    value = random.random() + np.random.random() + torch.rand(()).item()
    x = torch.tensor([[value, 1.], [-1., value]])
    loss = nn.functional.binary_cross_entropy_with_logits(model(x), torch.tensor([[1.], [0.]]))
    loss.backward(); optimizer.step()
    return {'loss': float(loss.detach())}


def capsule(monkeypatch):
    fake_rng(monkeypatch)
    model, optimizer, names = fresh()
    first = step(model, optimizer)
    schedule = {'logical_batches': 2, 'batches_per_pass': 2, 'update_flags': [True, True]}
    trajectory = owner.seal({'schedule': schedule, 'optimizer_parameter_names': names,
        'runtime_compatibility': {k: runtime()[k] for k in ('library_versions', 'gpu')}})
    checkpoint = owner.make_checkpoint(model, optimizer, trajectory=trajectory,
        original_plan_ref=reference('original.json'), lane='synthetic', cursor=1,
        steps=[first], scores={}, producer_runtime=runtime(), optimizer_parameter_names=tuple(names))
    stream = io.BytesIO(); torch.save(checkpoint, stream)
    checkpoint = torch.load(io.BytesIO(stream.getvalue()), map_location='cpu', weights_only=True)
    return model, optimizer, names, trajectory, checkpoint


def restore(model, optimizer, names, trajectory, checkpoint):
    return owner.strict_restore(model, optimizer, checkpoint, trajectory=trajectory,
        original_plan_ref=reference('original.json'), expected_cursor=1, current_runtime=runtime(702),
        expected_state_proof=owner.checkpoint_proof(checkpoint), optimizer_parameter_names=names)


def test_subset_roundtrip_preserves_ten_proofs_rng_next_step_and_frozen_heads(monkeypatch):
    model, optimizer, names, trajectory, checkpoint = capsule(monkeypatch)
    assert checkpoint['optimizer_parameter_names'] == names
    assert len(owner.checkpoint_proof(checkpoint)) == 10
    frozen = copy.deepcopy(model.unused.state_dict())
    next_step = step(model, optimizer)
    expected = owner.core.state_sha((model.state_dict(), optimizer.state_dict(), owner.core.training_rng()))
    restored, other_opt, other_names = fresh()
    restore(restored, other_opt, tuple(other_names), trajectory, checkpoint)
    assert step(restored, other_opt) == next_step
    assert owner.core.state_sha((restored.state_dict(), other_opt.state_dict(), owner.core.training_rng())) == expected
    assert all(torch.equal(v, restored.unused.state_dict()[k]) for k, v in frozen.items())
    assert not any(p in other_opt.state for p in restored.unused.parameters())


@pytest.mark.parametrize('bad', ['duplicate', 'missing', 'frozen_extra', 'unknown', 'reverse'])
def test_explicit_names_reject_before_parameter_copy(monkeypatch, bad):
    model, optimizer, names, trajectory, checkpoint = capsule(monkeypatch)
    chosen = names.copy()
    if bad == 'duplicate': chosen.append(names[0])
    elif bad == 'missing': chosen.pop()
    elif bad == 'frozen_extra': chosen.append('unused.weight')
    elif bad == 'unknown': chosen[-1] = 'absent.weight'
    else: chosen.reverse()
    monkeypatch.setattr(model, 'load_state_dict', lambda *a, **k: pytest.fail('parameter copy'))
    with pytest.raises(ValueError, match='OPTIMIZER_EXACT_TRAINABLE_NAMES'):
        restore(model, optimizer, chosen, trajectory, checkpoint)


@pytest.mark.parametrize('bad', ['wrong_trajectory', 'missing_explicit', 'missing_bound_names'])
def test_subset_membership_is_explicit_and_trajectory_bound(monkeypatch, bad):
    model, optimizer, names, trajectory, checkpoint = capsule(monkeypatch)
    if bad == 'missing_explicit': chosen = None
    else:
        chosen = names
        trajectory = copy.deepcopy(trajectory)
        if bad == 'wrong_trajectory': trajectory['optimizer_parameter_names'] = names[::-1]
        else: trajectory.pop('optimizer_parameter_names')
    # Exercise creation, so no unrelated restore-trajectory check can mask this gate.
    with pytest.raises(ValueError, match='OPTIMIZER.*MEMBERSHIP'):
        owner.make_checkpoint(model, optimizer, trajectory=trajectory, original_plan_ref=reference(),
            lane='synthetic', cursor=1, steps=[{}], scores={}, producer_runtime=runtime(),
            optimizer_parameter_names=chosen)


@pytest.mark.parametrize('bad', ['reverse', 'duplicate', 'missing', 'frozen_extra', 'multiple_groups'])
def test_actual_optimizer_object_identity_and_order_are_checked(monkeypatch, bad):
    model, optimizer, names, trajectory, checkpoint = capsule(monkeypatch)
    params = optimizer.param_groups[0]['params']
    if bad == 'reverse': params.reverse()
    elif bad == 'duplicate': params.append(params[0])
    elif bad == 'missing': params.pop()
    elif bad == 'frozen_extra': params.append(model.unused.weight)
    else: optimizer.add_param_group({'params': list(model.unused.parameters())})
    monkeypatch.setattr(model, 'load_state_dict', lambda *a, **k: pytest.fail('parameter copy'))
    with pytest.raises(ValueError, match='OPTIMIZER_(EXACT_PARAMETER_OBJECTS|SINGLE_PARAMETER_GROUP)'):
        restore(model, optimizer, names, trajectory, checkpoint)


def test_subset_slot_shape_rejected_before_copy_with_matching_proof(monkeypatch):
    model, optimizer, names, trajectory, checkpoint = capsule(monkeypatch)
    next(iter(checkpoint['optimizer_state']['state'].values()))['exp_avg'] = torch.zeros(1)
    monkeypatch.setattr(model, 'load_state_dict', lambda *a, **k: pytest.fail('parameter copy'))
    with pytest.raises(ValueError, match='CHECKPOINT_OPTIMIZER_SLOTS'):
        restore(model, optimizer, names, trajectory, checkpoint)


def test_legacy_default_still_checkpoints_all_parameters(monkeypatch):
    fake_rng(monkeypatch)
    model, _, _ = fresh()
    optimizer = torch.optim.AdamW(model.parameters(), **{
        **owner.core.ADAMW_RECIPE, 'betas': tuple(owner.core.ADAMW_RECIPE['betas'])})
    trajectory = {'schedule': {'logical_batches': 1, 'batches_per_pass': 1, 'update_flags': [False]}}
    checkpoint = owner.make_checkpoint(model, optimizer, trajectory=trajectory,
        original_plan_ref=reference(), lane='legacy', cursor=0, steps=[], scores={}, producer_runtime=runtime())
    assert checkpoint['optimizer_parameter_names'] == [n for n, _ in model.named_parameters()]
    assert len(checkpoint['optimizer_parameter_names']) > len([p for p in model.parameters() if p.requires_grad])

@pytest.fixture
def aux0_capsule(monkeypatch):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    from gx1.contracts.native_m5_price_fact_objective_v1 import PRICE_FACT_OUTPUT_KEYS

    fake_rng(monkeypatch)
    model_contract = {'price_fact_output_keys': list(PRICE_FACT_OUTPUT_KEYS)}
    def verify_contract(value):
        assert value == model_contract
        return value
    monkeypatch.setattr(price, 'require_model_contract', verify_contract)

    class TinyPrice(nn.Module):
        def __init__(self):
            super().__init__()
            self.research_objective = copy.deepcopy(model_contract)
            self.backbone = nn.Sequential(nn.Linear(2, 3), nn.Dropout(.2))
            self.readout = nn.Module()
            self.readout.auxiliary = nn.Linear(3, 1)
            self.readout.price_fact_heads = nn.ModuleDict({
                key: nn.Linear(3, 2) for key in PRICE_FACT_OUTPUT_KEYS
            })

        def forward(self, x):
            hidden = self.backbone(x)
            return self.readout.auxiliary(hidden), [layer(hidden) for layer in self.readout.price_fact_heads.values()]

    def create():
        torch.manual_seed(29); random.seed(29); np.random.seed(29)
        model = TinyPrice()
        return model, torch.optim.AdamW(model.parameters(), **price.RECIPE['optimizer'])

    def price_step(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        value = random.random() + np.random.random() + torch.rand(()).item()
        _, heads = model(torch.tensor([[value, 1.], [-1., value]]))
        loss = sum(head.square().mean() for head in heads)
        loss.backward()
        optimizer.step()
        return {'loss': float(loss.detach())}

    def save(cursor=1):
        model, optimizer = create()
        names = [name for name, _ in model.named_parameters()]
        trajectory = {
            'schema_version': price.TRAINING_SCHEMA + '_trajectory',
            'model_function': price.MODEL_FUNCTION,
            'raw_scalar_outputs': 7250,
            'model_contract': model.research_objective,
            'recipe': price.RECIPE,
            'training_objective': price.ABLATION_TRAINING_OBJECTIVE.copy(),
            'schedule': {'logical_batches': 2, 'batches_per_pass': 2, 'update_flags': [True, True]},
            'optimizer_parameter_names': names,
            'runtime_compatibility': {k: runtime()[k] for k in ('library_versions', 'gpu')},
        }
        steps = [price_step(model, optimizer) for _ in range(cursor)]
        checkpoint = owner.make_checkpoint(
            model, optimizer, trajectory=trajectory, original_plan_ref=reference('original.json'),
            lane='synthetic', cursor=cursor, steps=steps, scores={}, producer_runtime=runtime(),
            optimizer_parameter_names=names,
        )
        stream = io.BytesIO()
        torch.save(checkpoint, stream)
        checkpoint = torch.load(io.BytesIO(stream.getvalue()), map_location='cpu', weights_only=True)
        return model, optimizer, checkpoint

    def replay(model, optimizer, checkpoint):
        return owner.strict_restore(
            model, optimizer, checkpoint, trajectory=checkpoint['trajectory'],
            original_plan_ref=reference('original.json'),
            expected_cursor=checkpoint['position']['logical_cursor'],
            current_runtime=runtime(702), expected_state_proof=owner.checkpoint_proof(checkpoint),
            optimizer_parameter_names=checkpoint['optimizer_parameter_names'],
        )

    return create, price_step, save, replay


def test_aux0_replays_the_exact_next_step_with_only_price_readout_adamw_state(aux0_capsule):
    create, step, save, replay = aux0_capsule
    warm, warm_opt, checkpoint = save()
    expected = step(warm, warm_opt)
    expected_hash = owner.core.state_sha((warm.state_dict(), warm_opt.state_dict(), owner.core.training_rng()))
    cold, cold_opt = create()
    assert replay(cold, cold_opt, checkpoint) == checkpoint['position']
    actual_heads = {name for name, p in cold.named_parameters()
                    if p in cold_opt.state and name.startswith('readout.')}
    assert len(actual_heads) == 6 and all(name.startswith('readout.price_fact_heads.') for name in actual_heads)
    assert step(cold, cold_opt) == expected
    assert owner.core.state_sha((cold.state_dict(), cold_opt.state_dict(), owner.core.training_rng())) == expected_hash


def test_aux0_cursor_zero_requires_and_preserves_empty_adamw_state(aux0_capsule):
    create, _, save, replay = aux0_capsule
    _, _, checkpoint = save(cursor=0)
    cold, cold_opt = create()
    assert replay(cold, cold_opt, checkpoint)['optimizer_updates'] == 0
    assert not cold_opt.state


@pytest.mark.parametrize('fault,reason', [
    ('missing_price', 'CHECKPOINT_AUX0_READOUT_STEP_POSITION'),
    ('auxiliary_slot', 'CHECKPOINT_AUX0_READOUT_STEP_POSITION'),
    ('behind_price_step', 'CHECKPOINT_AUX0_READOUT_STEP_POSITION'),
    ('wrong_method', 'EXACT_ABLATION_AUXILIARY_LOSS_WEIGHT'),
    ('wrong_schema', 'CHECKPOINT_AUX0_TRAJECTORY'),
    ('wrong_model', 'CHECKPOINT_AUX0_TRAJECTORY'),
    ('unbound_no_method', 'CHECKPOINT_READOUT_STEP_POSITION'),
])
def test_bad_aux0_slot_and_method_binding_fail_before_any_copy(aux0_capsule, monkeypatch, fault, reason):
    create, _, save, replay = aux0_capsule
    _, _, checkpoint = save(cursor=2)
    cold, cold_opt = create()
    slots = checkpoint['optimizer_state']['state']
    ids = checkpoint['optimizer_state']['param_groups'][0]['params']
    by_name = dict(zip(checkpoint['optimizer_parameter_names'], ids))
    if fault == 'missing_price':
        del slots[by_name['readout.price_fact_heads.net_price_mean_bps.bias']]
    elif fault == 'auxiliary_slot':
        parameter = cold.readout.auxiliary.bias
        slots[by_name['readout.auxiliary.bias']] = {
            'step': torch.tensor(2.0), 'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.zeros_like(parameter),
        }
    elif fault == 'behind_price_step':
        slots[by_name['readout.price_fact_heads.net_price_mean_bps.bias']]['step'].fill_(1)
    elif fault == 'wrong_method':
        checkpoint['trajectory']['training_objective']['auxiliary_loss_weight'] = 1.0
    elif fault == 'wrong_schema':
        checkpoint['trajectory']['schema_version'] = 'unbound'
    elif fault == 'wrong_model':
        checkpoint['trajectory']['model_contract']['candidate'] = 'unbound'
    else:
        del checkpoint['trajectory']['training_objective']
    monkeypatch.setattr(cold, 'load_state_dict', lambda *a, **k: pytest.fail('parameter copy'))
    monkeypatch.setattr(cold_opt, 'load_state_dict', lambda *a, **k: pytest.fail('optimizer copy'))
    with pytest.raises(ValueError, match=reason):
        replay(cold, cold_opt, checkpoint)


@pytest.mark.parametrize("cursor,fault", [
    (0, None), (1, None), (3, None), (4, None),
    (3, "missing_h1"), (3, "wrong_h1_step"), (3, "wrong_schedule"), (3, "wrong_support"),
])
def test_whole_h1_restore_requires_exact_support_prefix_and_separate_slot_steps(aux0_capsule, monkeypatch, cursor, fault):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price

    create, _, save, replay = aux0_capsule

    def fresh_whole_h1():
        model, _ = create()
        model.readout.state = nn.Module()
        model.readout.state.side_heads = nn.ModuleDict({"H1": nn.Linear(3, 1)})
        return model, torch.optim.AdamW(model.parameters(), **price.RECIPE["optimizer"])

    _, _, original = save(cursor=0)
    trajectory = original["trajectory"]
    model, optimizer = fresh_whole_h1()
    names = [name for name, _ in model.named_parameters()]
    flags = [True, True, False, True]
    trajectory.update(
        optimizer_parameter_names=names,
        schedule={"logical_batches": 4, "batches_per_pass": 3694, "update_flags": [True] * 4,
                  "scope": "whole_H1_certified_S_only_qualification",
                  "qualification_batch_order": [1, 2, 228, 3693]},
        whole_h1_side_supervision={"method": "whole_provider_H1_certified_S_only_v1", "tf_index": 2,
                                   "output": "side_logits", "update_flags": flags},
        whole_h1_support_result={
            "path": "/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/"
                    "M5_PRICE_FACT_AUX0_WHOLE_H1_SUPPORT_20261216_002/RESULT.json",
            "sha256": "97a391e726330c8114abaeb614717e4f41cf6db4f46df8d9ca951809a23505ea",
        },
    )
    x = torch.tensor([[1., 2.], [3., 4.]])
    for train_h1 in flags[:cursor]:
        optimizer.zero_grad(set_to_none=True)
        hidden = model.backbone(x)
        loss = sum(head(hidden).square().mean() for head in model.readout.price_fact_heads.values())
        if train_h1:
            loss = loss + model.readout.state.side_heads["H1"](hidden).square().mean()
        loss.backward()
        optimizer.step()
    checkpoint = owner.make_checkpoint(model, optimizer, trajectory=trajectory,
        original_plan_ref=reference("original.json"), lane="qualification", cursor=cursor, steps=[{}] * cursor,
        scores={}, producer_runtime=runtime(), optimizer_parameter_names=names)
    checkpoint = copy.deepcopy(checkpoint)
    state = checkpoint["optimizer_state"]["state"]
    h1_id = names.index("readout.state.side_heads.H1.weight")
    if fault == "missing_h1":
        state.pop(h1_id)
    elif fault == "wrong_h1_step":
        state[h1_id]["step"].fill_(cursor)
    elif fault == "wrong_schedule":
        checkpoint["trajectory"]["schedule"]["qualification_batch_order"][2] = 229
    elif fault == "wrong_support":
        checkpoint["trajectory"]["whole_h1_support_result"]["sha256"] = "0" * 64

    cold, cold_optimizer = fresh_whole_h1()
    if fault:
        monkeypatch.setattr(cold, "load_state_dict", lambda *a, **k: pytest.fail("parameter copy"))
        with pytest.raises(ValueError, match="CHECKPOINT_WHOLE_H1_(READOUT_STEP_POSITION|TRAJECTORY)"):
            replay(cold, cold_optimizer, checkpoint)
    else:
        assert replay(cold, cold_optimizer, checkpoint) == checkpoint["position"]
        assert owner.core.state_sha(cold_optimizer.state_dict()) == owner.core.state_sha(checkpoint["optimizer_state"])


def _whole_h1_scientific_capsule(aux0_capsule, cursor, *, extra_flags=None):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price

    create, _, save, replay = aux0_capsule

    def fresh():
        model, _ = create()
        model.readout.state = nn.Module()
        timeframes = ("H1", *extra_flags) if extra_flags is not None else ("H1",)
        model.readout.state.side_heads = nn.ModuleDict({name: nn.Linear(3, 1) for name in timeframes})
        return model, torch.optim.AdamW(model.parameters(), **price.RECIPE["optimizer"])

    _, _, original = save(cursor=0)
    empty = {228, 328, 441, 452, 514, 535, 821, 1542, 1791, 1854, 2261, 2573, 2965, 3406}
    flags = [i not in empty for i in range(3694)]
    model, optimizer = fresh()
    names = [name for name, _ in model.named_parameters()]
    trajectory = {**original["trajectory"], "optimizer_parameter_names": names,
                  "schedule": {"batch_rows": 96, "batches_per_pass": 3694, "logical_batches": 3694,
                               "passes": 1, "tail_rows": 22, "qualification_batch_order": [],
                               "scope": "one_complete_chronological_whole_h1_TRAIN_pass",
                               "update_flags": [True] * 3694},
                  "whole_h1_side_supervision": {"method": "whole_provider_H1_certified_S_only_v1",
                                                "tf_index": 2, "output": "side_logits", "update_flags": flags},
                  "whole_h1_support_result": dict(owner._WHOLE_H1_SUPPORT_RESULT),
                  "data_refs": {"fit_statistics": dict(owner._WHOLE_H1_JOINT_FIT)}}
    h1_updates = 0
    steps = []
    for i in range(cursor):
        h1_updates += int(flags[i])
        steps.append({"logical_index": i, "canonical_batch": i, "rows": 22 if i == 3693 else 96,
                      "optimizer_update_applied": True, "price_optimizer_step": i + 1, "h1_optimizer_step": h1_updates})
    if extra_flags is not None:
        trajectory["whole_five_tf_side_continuation"] = {
            "method": "price_with_all_five_certified_whole_bar_S_v1",
            "start_cursor": 256, "stop_cursor": 512,
            "extra_update_flags": extra_flags,
            "support_result": dict(owner._WHOLE_FIVE_TF_SIDE_SUPPORT_RESULT),
        }
        for offset, step in enumerate(steps[256:512]):
            step["extra_side_support"] = {
                tf: {"known": 3, "DOWN": 2, "UP": 1} if flags[offset]
                else {"known": 0, "DOWN": 0, "UP": 0}
                for tf, flags in extra_flags.items()
            }
    # Construct tiny CPU slots with real AdamW layout; no synthetic full-epoch training.
    for name, parameter in model.named_parameters():
        if name.startswith("readout.price_fact_heads."):
            count = cursor
        elif name.startswith("readout.state.side_heads.H1."):
            count = h1_updates
        elif extra_flags is not None and name.startswith("readout.state.side_heads."):
            tf = name.split(".")[-2]
            count = sum(extra_flags[tf][:max(cursor - 256, 0)])
        else:
            continue
        if count:
            optimizer.state[parameter] = {"step": torch.tensor(float(count)), "exp_avg": torch.ones_like(parameter),
                                          "exp_avg_sq": torch.ones_like(parameter)}
    checkpoint = owner.make_checkpoint(model, optimizer, trajectory=trajectory,
        original_plan_ref=reference("original.json"), lane="scientific", cursor=cursor, steps=steps,
        scores={}, producer_runtime=runtime(), optimizer_parameter_names=names)
    return fresh, replay, checkpoint


@pytest.mark.parametrize("cursor,h1_updates", [(0, 0), (228, 228), (229, 228), (256, 255), (3694, 3680)])
def test_whole_h1_scientific_restore_binds_real_chronological_prefix(aux0_capsule, cursor, h1_updates):
    fresh, replay, checkpoint = _whole_h1_scientific_capsule(aux0_capsule, cursor)
    cold, optimizer = fresh()
    position = replay(cold, optimizer, checkpoint)
    assert position["logical_cursor"] == position["optimizer_updates"] == cursor
    assert position["completed_passes"] == int(cursor == 3694)
    assert position["next_batch_in_pass"] == cursor % 3694
    if cursor:
        assert all(int(optimizer.state[parameter]["step"]) == h1_updates
                   for parameter in cold.readout.state.side_heads["H1"].parameters())
    else:
        assert not optimizer.state
    assert owner.core.state_sha(optimizer.state_dict()) == owner.core.state_sha(checkpoint["optimizer_state"])


@pytest.mark.parametrize("fault,reason", [
    ("same_count_different_mask", "CHECKPOINT_WHOLE_H1_TRAJECTORY"),
    ("wrong_fit_statistics", "CHECKPOINT_WHOLE_H1_SCIENCE_SCHEDULE"),
    ("reordered_partial_prefix", "CHECKPOINT_WHOLE_H1_SCIENCE_PREFIX"),
    ("wrong_prefix_counter", "CHECKPOINT_WHOLE_H1_SCIENCE_PREFIX"),
    ("wrong_final_tail", "CHECKPOINT_WHOLE_H1_SCIENCE_PREFIX"),
    ("h1_slot_at_price_step", "CHECKPOINT_WHOLE_H1_READOUT_STEP_POSITION"),
])
def test_whole_h1_scientific_restore_rejects_drift_before_copy(aux0_capsule, monkeypatch, fault, reason):
    cursor = 3694 if fault == "wrong_final_tail" else 256
    fresh, replay, checkpoint = _whole_h1_scientific_capsule(aux0_capsule, cursor)
    trajectory = checkpoint["trajectory"]
    if fault == "same_count_different_mask":
        flags = trajectory["whole_h1_side_supervision"]["update_flags"]
        flags[228], flags[229] = flags[229], flags[228]
    elif fault == "wrong_fit_statistics":
        trajectory["data_refs"]["fit_statistics"]["sha256"] = "0" * 64
    elif fault == "reordered_partial_prefix":
        checkpoint["steps"][228]["canonical_batch"] = 229
    elif fault == "wrong_prefix_counter":
        checkpoint["steps"][228]["h1_optimizer_step"] = 229
    elif fault == "wrong_final_tail":
        checkpoint["steps"][-1]["rows"] = 96
    else:
        h1_id = checkpoint["optimizer_parameter_names"].index("readout.state.side_heads.H1.weight")
        checkpoint["optimizer_state"]["state"][h1_id]["step"].fill_(cursor)
    cold, optimizer = fresh()
    monkeypatch.setattr(cold, "load_state_dict", lambda *a, **k: pytest.fail("parameter copy"))
    monkeypatch.setattr(optimizer, "load_state_dict", lambda *a, **k: pytest.fail("optimizer copy"))
    with pytest.raises(ValueError, match=reason):
        replay(cold, optimizer, checkpoint)


def _whole_five_tf_side_capsule(aux0_capsule, monkeypatch, cursor):
    extra_flags = {
        "M5": [True] * 256,
        "M15": [True, False] * 128,
        "H4": [False, True, True, False] * 64,
        "D1": [False] * 256,
    }
    fresh, replay, checkpoint = _whole_h1_scientific_capsule(aux0_capsule, cursor, extra_flags=extra_flags)
    # Bind the synthetic inherited records without weakening the production SHA pin.
    digest = owner.core.state_sha(checkpoint["steps"][:256])
    monkeypatch.setattr(owner, "_WHOLE_FIVE_TF_SIDE_INHERITED_STEPS", digest)
    return fresh, replay, checkpoint


@pytest.mark.parametrize("cursor,expected", [
    (256, {}),
    (257, {"M5": 1, "M15": 1}),
    (512, {"M5": 256, "M15": 128, "H4": 128}),
])
def test_whole_five_tf_side_restore_checks_completed_extra_slots(aux0_capsule, monkeypatch, cursor, expected):
    fresh, replay, checkpoint = _whole_five_tf_side_capsule(aux0_capsule, monkeypatch, cursor)
    model, optimizer = fresh()
    assert replay(model, optimizer, checkpoint) == checkpoint["position"]
    for tf in ("M5", "M15", "H4", "D1"):
        for parameter in model.readout.state.side_heads[tf].parameters():
            if tf in expected:
                assert optimizer.state[parameter]["step"].item() == expected[tf]
            else:
                assert parameter not in optimizer.state
    assert owner.core.state_sha(optimizer.state_dict()) == owner.core.state_sha(checkpoint["optimizer_state"])


@pytest.mark.parametrize("fault,reason", [
    ("reference", "SIDE_CONTINUATION"),
    ("cursor", "SIDE_CONTINUATION"),
    ("projection", "SIDE_SCIENCE_SCOPE"),
    ("nonbool", "SIDE_UPDATE_FLAGS"),
    ("inherited", "SIDE_INHERITED_PREFIX"),
    ("inherited_support", "SIDE_INHERITED_PREFIX"),
    ("counts", "SIDE_SUPPORT"),
    ("flag", "SIDE_SUPPORT"),
    ("missing_bias", "H1_READOUT_STEP_POSITION"),
    ("wrong_step", "H1_READOUT_STEP_POSITION"),
    ("unexpected_head", "H1_READOUT_STEP_POSITION"),
])
def test_whole_five_tf_side_rejects_drift_before_state_copy(aux0_capsule, monkeypatch, fault, reason):
    cursor = 513 if fault == "cursor" else 512
    fresh, replay, checkpoint = _whole_five_tf_side_capsule(aux0_capsule, monkeypatch, cursor)
    trajectory = checkpoint["trajectory"]
    extension = trajectory["whole_five_tf_side_continuation"]
    steps = checkpoint["steps"]
    slots = checkpoint["optimizer_state"]["state"]
    names = checkpoint["optimizer_parameter_names"]
    extra_bias_id = names.index("readout.state.side_heads.M15.bias")
    if fault == "reference":
        extension["support_result"]["sha256"] = "0" * 64
    elif fault == "projection":
        trajectory["whole_h1_shared_gradient_projection"] = {}
    elif fault == "nonbool":
        extension["extra_update_flags"]["M5"][0] = 1
    elif fault == "inherited":
        steps[0]["loss"] = 0.1
    elif fault == "inherited_support":
        steps[255]["extra_side_support"] = copy.deepcopy(steps[256]["extra_side_support"])
    elif fault == "counts":
        steps[256]["extra_side_support"]["M5"]["UP"] = 14
    elif fault == "flag":
        steps[256]["extra_side_support"]["M5"] = {"known": 0, "DOWN": 0, "UP": 0}
    elif fault == "missing_bias":
        del slots[extra_bias_id]
    elif fault == "wrong_step":
        slots[extra_bias_id]["step"].fill_(129)
    elif fault == "unexpected_head":
        slots[names.index("readout.auxiliary.bias")] = copy.deepcopy(slots[extra_bias_id])
    model, optimizer = fresh()
    monkeypatch.setattr(model, "load_state_dict", lambda *a, **k: pytest.fail("parameter copy"))
    monkeypatch.setattr(optimizer, "load_state_dict", lambda *a, **k: pytest.fail("optimizer copy"))
    with pytest.raises(ValueError, match="CHECKPOINT_WHOLE_(FIVE_TF_|)" + reason):
        replay(model, optimizer, checkpoint)


def _whole_five_tf_side_replay_capsule(aux0_capsule, monkeypatch):
    fresh, restore, capsule = _whole_five_tf_side_capsule(aux0_capsule, monkeypatch, 512)
    steps = capsule["steps"]
    h1_flags = capsule["trajectory"]["whole_h1_side_supervision"]["update_flags"]
    for step in steps[256:]:
        canonical = step["canonical_batch"]
        count = int(h1_flags[canonical])
        step.update(observed_denominator=1, h1_known=count, h1_DOWN=count, h1_UP=0,
                    h1_state_preserved_without_support=None if count else True,
                    issue_ns_sha256=f"{canonical:064x}", source_rows_sha256=f"{canonical + 1000:064x}")
    digest = owner.core.state_sha(steps)
    monkeypatch.setattr(owner, "_WHOLE_FIVE_TF_SIDE_REPLAY_INHERITED_STEPS", digest)
    capsule["trajectory"]["whole_five_tf_side_replay"] = {
        "method": "repeat_five_certified_whole_bar_S_256_512_v1",
        "start_cursor": 512, "stop_cursor": 768,
        "source_start_cursor": 256, "source_stop_cursor": 512,
        "parent_checkpoint_receipt": dict(owner._WHOLE_FIVE_TF_SIDE_REPLAY_PARENT_RECEIPT),
    }

    h1_steps = steps[-1]["h1_optimizer_step"]
    for logical, canonical in enumerate(range(256, 512), 512):
        h1_steps += int(h1_flags[canonical])
        step = copy.deepcopy(steps[canonical])
        step.update(logical_index=logical, price_optimizer_step=logical + 1, h1_optimizer_step=h1_steps)
        steps.append(step)
    for index, slot in capsule["optimizer_state"]["state"].items():
        name = capsule["optimizer_parameter_names"][index]
        if name.startswith("readout.price_fact_heads."):
            slot["step"].fill_(768)
        elif name.startswith("readout.state.side_heads.H1."):
            slot["step"].fill_(h1_steps)
        else:
            slot["step"].mul_(2)
    capsule["position"] = owner._checkpoint_position(capsule["trajectory"], 768)
    return fresh, restore, capsule


def test_whole_five_tf_side_replay_is_an_exact_terminal_restore(aux0_capsule, monkeypatch):
    fresh, restore, capsule = _whole_five_tf_side_replay_capsule(aux0_capsule, monkeypatch)
    model, optimizer = fresh()
    actual = restore(model, optimizer, capsule)
    base = owner.position(capsule["trajectory"]["schedule"], 768)
    assert actual == {**base, "next_batch_in_pass": -1, "scoped_replay_terminal": 1}
    assert owner.core.state_sha(optimizer.state_dict()) == owner.core.state_sha(capsule["optimizer_state"])
    for tf, expected in {"M5": 512, "M15": 256, "H1": 761, "H4": 256}.items():
        for parameter in model.readout.state.side_heads[tf].parameters():
            assert optimizer.state[parameter]["step"].item() == expected
    assert all(parameter not in optimizer.state for parameter in model.readout.state.side_heads["D1"].parameters())


@pytest.mark.parametrize("fault,reason", [
    ("parent_receipt", "SIDE_REPLAY_TRAJECTORY"),
    ("parent_steps", "SIDE_REPLAY_INHERITED_PREFIX"),
    ("logical_order", "SIDE_REPLAY_VISIT"),
    ("canonical_order", "SIDE_REPLAY_VISIT"),
    ("axis", "SIDE_REPLAY_VISIT"),
    ("support_type", "SIDE_REPLAY_VISIT"),
    ("continuation_missing", "SIDE_REPLAY_SCOPE"),
    ("cursor", "SIDE_REPLAY_ENDPOINT"),
    ("native_position", "TRAJECTORY_CURSOR"),
    ("h1_step", "WHOLE_H1_READOUT_STEP_POSITION"),
    ("extra_step", "WHOLE_H1_READOUT_STEP_POSITION"),
])
def test_whole_five_tf_side_replay_refuses_nonterminal_or_resealed_drift(aux0_capsule, monkeypatch, fault, reason):
    fresh, restore, capsule = _whole_five_tf_side_replay_capsule(aux0_capsule, monkeypatch)
    trajectory, steps = capsule["trajectory"], capsule["steps"]
    if fault == "parent_receipt":
        trajectory["whole_five_tf_side_replay"]["parent_checkpoint_receipt"]["sha256"] = "0" * 64
    elif fault == "parent_steps":
        steps[511]["loss"] = 0.1
    elif fault == "logical_order":
        steps[512]["logical_index"] = 256
    elif fault == "canonical_order":
        steps[512]["canonical_batch"] = 512
    elif fault == "axis":
        steps[767]["issue_ns_sha256"] = steps[766]["issue_ns_sha256"]
    elif fault == "support_type":
        steps[512]["extra_side_support"]["M5"]["UP"] = True
    elif fault == "continuation_missing":
        del trajectory["whole_five_tf_side_continuation"]
    elif fault == "cursor":
        capsule["position"]["logical_cursor"] = 767
    elif fault == "native_position":
        capsule["position"] = owner.position(trajectory["schedule"], 768)
    else:
        head = "H1" if fault == "h1_step" else "M5"
        index = capsule["optimizer_parameter_names"].index(f"readout.state.side_heads.{head}.weight")
        capsule["optimizer_state"]["state"][index]["step"].sub_(1)
    model, optimizer = fresh()
    monkeypatch.setattr(model, "load_state_dict", lambda *a, **k: pytest.fail("parameter copy"))
    monkeypatch.setattr(optimizer, "load_state_dict", lambda *a, **k: pytest.fail("optimizer copy"))
    with pytest.raises(ValueError, match=r"CHECKPOINT_(?:WHOLE_FIVE_TF_)?" + reason):
        restore(model, optimizer, capsule)


def _whole_h1_year_boundary_capsule(aux0_capsule):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price

    create, _, save, restore = aux0_capsule

    def fresh():
        model, _ = create()
        model.readout.state = nn.Module()
        model.readout.state.side_heads = nn.ModuleDict({"H1": nn.Linear(3, 1)})
        return model, torch.optim.AdamW(model.parameters(), **price.RECIPE["optimizer"])

    _, _, original = save(cursor=0)
    model, optimizer = fresh()
    names = [name for name, _ in model.named_parameters()]
    trajectory = {
        **original["trajectory"], "optimizer_parameter_names": names,
        "schedule": {"batch_rows": 96, "batches_per_pass": 5171, "logical_batches": 3, "passes": 1, "tail_rows": 22,
                     "qualification_batch_order": [0, 1476, 1477], "scope": "whole_H1_year_boundary_qualification",
                     "update_flags": [True, True, True]},
        "whole_h1_side_supervision": {"method": "whole_provider_H1_certified_S_only_v1", "tf_index": 2,
                                      "output": "side_logits", "update_flags": [True, True, True]},
        "whole_h1_support_result": dict(owner._WHOLE_H1_SUPPORT_RESULT),
        "year_contrast_visit_schedule": dict(owner._WHOLE_H1_YEAR_VISIT_SCHEDULE),
        "data_refs": {"fit_statistics": dict(owner._WHOLE_H1_JOINT_FIT)},
    }

    def step(model, optimizer, i):
        visit = owner._WHOLE_H1_YEAR_BOUNDARY_VISITS[i]
        optimizer.zero_grad(set_to_none=True)
        signal = torch.rand(visit["rows"], 2) + random.random() + np.random.random()
        hidden = model.backbone(signal)
        loss = sum(layer(hidden).square().mean() for layer in model.readout.price_fact_heads.values())
        loss = loss + model.readout.state.side_heads["H1"](hidden).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return {**visit, "logical_index": i, "optimizer_update_applied": True, "h1_state_preserved_without_support": None,
                "price_optimizer_step": i + 1, "h1_optimizer_step": i + 1, "synthetic_loss": float(loss.detach())}

    def state(model, optimizer, steps):
        capsule = owner.make_checkpoint(model, optimizer, trajectory=trajectory,
            original_plan_ref=reference("original.json"), lane="qualification", cursor=len(steps), steps=steps,
            scores={}, producer_runtime=runtime(), optimizer_parameter_names=names)
        return copy.deepcopy(capsule)

    steps = [step(model, optimizer, i) for i in range(2)]
    checkpoint = state(model, optimizer, steps)
    steps.append(step(model, optimizer, 2))
    return fresh, restore, step, state, checkpoint, state(model, optimizer, steps)


def test_whole_h1_year_boundary_restores_b29_prefix_and_replays_first_original_packet(aux0_capsule):
    fresh, restore, step, state, checkpoint, expected = _whole_h1_year_boundary_capsule(aux0_capsule)
    cold, optimizer = fresh()
    assert [record["rows"] for record in checkpoint["steps"]] == [96, 29]
    assert restore(cold, optimizer, checkpoint)["optimizer_updates"] == 2
    steps = [*checkpoint["steps"], step(cold, optimizer, 2)]
    actual = state(cold, optimizer, steps)
    assert actual["position"]["logical_cursor"] == 3
    assert [record["canonical_batch"] for record in actual["steps"]] == [0, 1476, 1477]
    assert owner.checkpoint_proof(actual) == owner.checkpoint_proof(expected)


@pytest.mark.parametrize("fault,reason", [
    ("visit_schedule", "SCHEDULE"), ("visit_order", "SCHEDULE"),
    ("tail_rows", "PREFIX"), ("mask_bits", "PREFIX"), ("side_counts", "PREFIX"),
    ("h1_slots", "READOUT_STEP_POSITION"),
])
def test_whole_h1_year_boundary_rejects_resealed_drift_before_state_copy(aux0_capsule, monkeypatch, fault, reason):
    fresh, restore, _, _, checkpoint, _ = _whole_h1_year_boundary_capsule(aux0_capsule)
    if fault == "visit_schedule":
        checkpoint["trajectory"]["year_contrast_visit_schedule"]["sha256"] = "0" * 64
    elif fault == "visit_order":
        checkpoint["trajectory"]["schedule"]["qualification_batch_order"] = [0, 1477, 1476]
    elif fault == "tail_rows":
        checkpoint["steps"][1]["rows"] = 96
    elif fault == "mask_bits":
        checkpoint["steps"][1]["h1_up_sha256"] = "0" * 64
    elif fault == "side_counts":
        checkpoint["steps"][1].update(h1_DOWN=17, h1_UP=12)
    else:
        slot = checkpoint["optimizer_parameter_names"].index("readout.state.side_heads.H1.weight")
        checkpoint["optimizer_state"]["state"][slot]["step"].fill_(1)
    cold, optimizer = fresh()
    monkeypatch.setattr(cold, "load_state_dict", lambda *a, **k: pytest.fail("parameter copy"))
    monkeypatch.setattr(optimizer, "load_state_dict", lambda *a, **k: pytest.fail("optimizer copy"))
    with pytest.raises(ValueError, match=f"CHECKPOINT_WHOLE_H1_(YEAR_BOUNDARY_)?{reason}"):
        restore(cold, optimizer, checkpoint)


@pytest.fixture(scope="module")
def year_science_visits():
    def segment(size, tail, skipped, seed, start=0):
        visits = []
        for batch in range(size):
            known = batch not in skipped
            rows = tail if batch == size - 1 else 96
            digests = {key: hashlib.sha256(f"{seed}:{batch}:{key}".encode()).hexdigest()
                       for key in ("issue_ns_sha256", "source_rows_sha256", "price_known_sha256",
                                   "h1_known_sha256", "h1_up_sha256")}
            visits.append({"global_visit": start + batch, "segment_batch": batch, "rows": rows,
                           "observed_denominator": rows * 2, "h1_known": 2 * int(known),
                           "h1_DOWN": int(known), "h1_UP": int(known), "h1_update": known, "price_update": True,
                           **digests})
        return visits

    arms = {"earlier_2019_2020": segment(1477, 29, {2, 100, 1400}, "earlier"),
            "matched_budget_original_prefix": segment(1477, 29, set(range(7)), "repeat")}
    suffix = segment(3694, 22, owner._WHOLE_H1_EMPTY_SCIENCE_BATCHES, "original", start=1477)
    raw = json.dumps({"census": {"prefixes": {arm: {"visits": visits} for arm, visits in arms.items()},
                                  "shared_original_suffix": {"visits": suffix},
                                  "visits_per_arm": 5171, "rows_per_arm": 496275,
                                  "original_steps_verified": 3694, "test_data_used": False}}).encode()
    return raw, arms, suffix


def _year_science_capsule(aux0_capsule, monkeypatch, fixture, arm, cursor):
    fresh, _, checkpoint = _whole_h1_scientific_capsule(aux0_capsule, 2)
    raw, arms, suffix = fixture
    visit_ref = {"path": "/synthetic/VISITS.json", "sha256": hashlib.sha256(raw).hexdigest()}
    monkeypatch.setattr(owner, "_WHOLE_H1_YEAR_VISIT_SCHEDULE", visit_ref)
    visits = arms[arm] + suffix
    flags = [visit["h1_update"] for visit in visits]
    trajectory = checkpoint["trajectory"]
    trajectory["year_contrast_arm"] = arm
    trajectory["year_contrast_visit_schedule"] = dict(visit_ref)
    trajectory["schedule"].update(batches_per_pass=5171, logical_batches=5171, update_flags=[True] * 5171,
                                 scope="one_complete_whole_H1_year_contrast_TRAIN_pass")
    trajectory["whole_h1_side_supervision"]["update_flags"] = flags
    steps, h1_steps = [], 0
    for index, visit in enumerate(visits[:cursor]):
        h1_steps += int(visit["h1_update"])
        steps.append({**visit, "canonical_batch": index, "logical_index": index, "optimizer_update_applied": True,
                      "price_optimizer_step": index + 1, "h1_optimizer_step": h1_steps,
                      "h1_state_preserved_without_support": None if visit["h1_update"] else True})
    checkpoint["steps"] = steps
    checkpoint["position"] = owner.position(trajectory["schedule"], cursor)
    for slot, state in checkpoint["optimizer_state"]["state"].items():
        name = checkpoint["optimizer_parameter_names"][slot]
        state["step"].fill_(h1_steps if name.startswith("readout.state.side_heads.H1.") else cursor)

    def restore(model, optimizer, *, visit_bytes):
        return owner.strict_restore(model, optimizer, checkpoint, trajectory=trajectory,
            original_plan_ref=reference("original.json"), expected_cursor=cursor, current_runtime=runtime(702),
            expected_state_proof=owner.checkpoint_proof(checkpoint),
            optimizer_parameter_names=checkpoint["optimizer_parameter_names"], year_contrast_visit_bytes=visit_bytes)

    return fresh, checkpoint, restore


@pytest.mark.parametrize("arm,cursor,h1_steps", [
    ("earlier_2019_2020", 1478, 1475), ("matched_budget_original_prefix", 5171, 5150),
])
def test_whole_h1_year_science_restore_uses_exact_prefix_and_per_arm_slot_history(
        aux0_capsule, monkeypatch, year_science_visits, arm, cursor, h1_steps):
    fresh, checkpoint, restore = _year_science_capsule(aux0_capsule, monkeypatch, year_science_visits, arm, cursor)
    model, optimizer = fresh()
    position = restore(model, optimizer, visit_bytes=year_science_visits[0])
    assert position["optimizer_updates"] == cursor
    assert checkpoint["steps"][1476]["rows"] == 29
    assert checkpoint["steps"][1477]["segment_batch"] == 0
    if cursor == 5171:
        assert checkpoint["steps"][-1]["rows"] == 22
    assert all(int(optimizer.state[p]["step"]) == h1_steps for p in model.readout.state.side_heads["H1"].parameters())


@pytest.mark.parametrize("fault,reason", [
    ("wrong_arm", "SUPPORT_TRAJECTORY"), ("wrong_bytes", "VISIT_BYTES"), ("missing_bytes", "BYTES_SCOPE"),
    ("known_mask", "PREFIX"), ("zero_support_movement", "PREFIX"), ("h1_slot", "READOUT_STEP_POSITION"),
])
def test_whole_h1_year_science_restore_rejects_resealed_drift_before_copy(
        aux0_capsule, monkeypatch, year_science_visits, fault, reason):
    fresh, checkpoint, restore = _year_science_capsule(
        aux0_capsule, monkeypatch, year_science_visits, "earlier_2019_2020", 256,
    )
    raw = year_science_visits[0]
    if fault == "wrong_arm":
        checkpoint["trajectory"]["year_contrast_arm"] = "matched_budget_original_prefix"
    elif fault == "wrong_bytes":
        raw += b"\n"
    elif fault == "missing_bytes":
        raw = None
    elif fault == "known_mask":
        checkpoint["steps"][3]["h1_known_sha256"] = "0" * 64
    elif fault == "zero_support_movement":
        checkpoint["steps"][2]["h1_state_preserved_without_support"] = False
    else:
        slot = checkpoint["optimizer_parameter_names"].index("readout.state.side_heads.H1.weight")
        checkpoint["optimizer_state"]["state"][slot]["step"].fill_(256)
    model, optimizer = fresh()
    monkeypatch.setattr(model, "load_state_dict", lambda *a, **k: pytest.fail("parameter copy"))
    monkeypatch.setattr(optimizer, "load_state_dict", lambda *a, **k: pytest.fail("optimizer copy"))
    with pytest.raises(ValueError, match=f"CHECKPOINT_WHOLE_H1_(YEAR_SCIENCE_)?{reason}"):
        restore(model, optimizer, visit_bytes=raw)
