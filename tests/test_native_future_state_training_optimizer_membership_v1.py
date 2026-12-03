"""Tiny synthetic AdamW membership checks; no native data/model or GPU work."""
import copy
import io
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
