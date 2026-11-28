"""Opt-in dispatch/observer checks on tiny CPU tensors; no native model or payload."""
import copy
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_future_state_step_observer_v1 as observer_owner
from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective

TF = observer_owner.TF
CANDIDATE = 'M5_side_mean'
CONTRACTS = {key: hashlib.sha256(str(key).encode()).hexdigest() for key in (None, CANDIDATE)}


def synthetic_step(monkeypatch, selector, *, zero_m5=False, empty=False):
    class Readout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.side_heads = torch.nn.ModuleDict({tf: torch.nn.Linear(4, 1) for tf in TF})
            self.activity_heads = torch.nn.ModuleDict({tf: torch.nn.Linear(4, 1) for tf in TF})

        def forward(self, x):
            return {task + '_logits': torch.cat([heads[tf](x) for tf in TF], dim=1)
                    for task, heads in (('activity', self.activity_heads), ('side', self.side_heads))}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(.05))
            self.readout = Readout()
            self.training_objective = selector
            self.bound_objective = selector

        @property
        def research_objective(self):
            sha = CONTRACTS[self.bound_objective]
            bound = {'objective_contract_sha256': sha, 'readout': {'objective_contract_sha256': sha}}
            if self.bound_objective is not None:
                for part in (bound, bound['readout']):
                    part.update(training_objective=self.bound_objective,
                                scoring_objective_contract_sha256=CONTRACTS[None])
            return bound

        def forward(self, x):
            return self.readout(self.backbone(x))

    torch.manual_seed(314159)
    model = Model()
    features = torch.linspace(-2, 2, 28, dtype=torch.float32).reshape(7, 4)
    activity = np.ones((7, 5), np.bool_)
    activity[-1, 4] = False
    side = activity.copy()
    side[:4, 0] = False
    side[1::2, 2] = False
    side[:2, 4] = False
    if zero_m5:
        side[:, 0] = False
    if empty:
        activity[:] = False
        side[:] = False
    masks = {'activity': activity, 'side': side}
    labels = (np.arange(7)[:, None] + np.arange(5)[None, :]) % 3 == 0
    truth = {'issue_ns': np.arange(7, dtype=np.int64),
             'activity': np.ones((7, 5), np.bool_), 'side_up': labels}
    monkeypatch.setattr(objective, '_native_future_state_truth', lambda *a, **k: masks)
    monkeypatch.setattr(objective, 'native_future_state_objective_contract',
                        lambda *, training_objective=None, **k:
                        {'contract_sha256': CONTRACTS[training_objective]})
    monkeypatch.setattr(core, 'future_cuda_forward', lambda m, f: (m(f), None, None))
    calls = []
    actual_loss = objective.native_future_state_loss

    def loss_spy(**kwargs):
        calls.append({k: v for k, v in kwargs.items() if k == 'training_objective'})
        return actual_loss(**kwargs)

    monkeypatch.setattr(objective, 'native_future_state_loss', loss_spy)
    plan = {'metadata': {'target_contract': {'schema_version': 'synthetic_cpu_m5_side_mean'}},
            'recipe': {'gradient_clip_norm': .03,
                       'optimizer': {'lr': .001, 'betas': (.9, .999), 'weight_decay': .01}}}
    if selector is not None:
        plan.update(training_objective=selector, model_contract=model.research_objective)
    return model, features, truth, masks, plan, calls


def execute(model, features, truth, plan, callback):
    optimizer = torch.optim.AdamW(model.parameters(), **plan['recipe']['optimizer'])
    counts = {'backward_calls': 0, 'optimizer_steps': 0}
    trace = []
    backward = torch.Tensor.backward
    clip = torch.nn.utils.clip_grad_norm_
    step = optimizer.step
    zero = optimizer.zero_grad
    training = model.train
    forward = core.future_cuda_forward

    def traced(label, function):
        def call(*a, **k):
            trace.append(label)
            return function(*a, **k)
        return call

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, 'backward', traced('backward', backward))
        patch.setattr(torch.nn.utils, 'clip_grad_norm_', traced('clip', clip))
        patch.setattr(optimizer, 'step', traced('step', step))
        patch.setattr(optimizer, 'zero_grad', traced('zero', zero))
        patch.setattr(model, 'train', traced('train', training))
        patch.setattr(core, 'future_cuda_forward', traced('forward', forward))
        result = core.future_cuda_step(model, optimizer, {'features': features, 'truth': truth},
                                       plan, counts, 216, observer=callback)
    return optimizer, counts, trace, result


@pytest.mark.parametrize('selector', [None, CANDIDATE])
@pytest.mark.parametrize('zero_m5', [False, True])
def test_actual_dispatch_and_observer_use_native_preclip_denominators(monkeypatch, selector, zero_m5):
    model, features, truth, masks, plan, calls = synthetic_step(monkeypatch, selector, zero_m5=zero_m5)
    observer = observer_owner.NativeFutureStateStepObserver()
    seen = {}

    def callback(phase, **kwargs):
        if phase == 'forward_loss':
            seen['side_logits'] = kwargs['output']['side_logits'].detach().clone()
        if phase == 'backward':
            seen['all_side_grad_tensors'] = all(model.readout.side_heads[tf].bias.grad is not None for tf in TF)
        observer(phase, **kwargs)

    optimizer, counts, trace, result = execute(model, features, truth, plan, callback)
    assert calls == ([{}] if selector is None else [{'training_objective': CANDIDATE}])
    assert trace == ['zero', 'train', 'forward', 'backward', 'clip', 'step', 'zero']
    assert counts == {'backward_calls': 1, 'optimizer_steps': 1}
    assert seen['all_side_grad_tensors']
    assert all(p.grad is None for p in model.parameters())
    record = observer.reports[0]
    A = int(masks['activity'].sum())
    assert record['A_b'] == A and record['logical_index'] == 216
    probability = torch.sigmoid(seen['side_logits']).numpy()
    for j, tf in enumerate(TF):
        cell = record['per_tf'][tf]
        mask = masks['side'][:, j]
        N = int(mask.sum())
        denominator = max(N, 1) if selector == CANDIDATE and tf == 'M5' else A
        expected = math.fsum(float(p) - float(y) for p, y in
                             zip(probability[mask, j], truth['side_up'][mask, j])) / denominator
        check = cell['raw_side_bias_gradient_check']
        assert check['analytic_from_actual_F32_sigmoid'] == pytest.approx(expected, rel=0., abs=1e-16)
        assert abs(cell['bias_gradient_pre_clip'] - expected) <= check['absolute_error_bound']
        assert check['within_F32_bound'] and cell['side_known'] == N and cell['A_b'] == A
        assert record['after_optimizer_step'][tf]['AdamW']['step'] == 1.
        if selector is None:
            assert 'side_bias_gradient_denominator' not in cell
        else:
            assert cell['side_bias_gradient_denominator'] == denominator
            assert cell['side_bias_gradient_denominator_rule'] == ('max(N_side_M5,1)' if tf == 'M5' else 'A_b')
    if zero_m5:
        assert record['per_tf']['M5']['bias_gradient_pre_clip'] == 0.
        assert record['per_tf']['M5']['mean_probability_UP'] is None
    if selector is None:
        assert 'training_objective' not in record and 'training_objective' not in result
    else:
        assert record['training_objective'] == result['training_objective'] == CANDIDATE
        assert record['training_objective_contract_sha256'] == result['training_objective_contract_sha256'] == CONTRACTS[CANDIDATE]
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert all(float(optimizer.state[p]['step']) == 1. for p in model.readout.parameters())


def test_candidate_observer_on_off_preserves_step_state_rng_and_operation_order(monkeypatch):
    model, features, truth, masks, plan, calls = synthetic_step(monkeypatch, CANDIDATE)
    observed_model = copy.deepcopy(model)
    rng = torch.get_rng_state().clone()
    without = execute(model, features, truth, plan, None)
    after_without = torch.get_rng_state().clone()
    torch.set_rng_state(rng)
    observer = observer_owner.NativeFutureStateStepObserver()
    observed = execute(observed_model, features, truth, plan, observer)
    assert without[1:] == observed[1:]
    assert core.state_sha(model.state_dict()) == core.state_sha(observed_model.state_dict())
    assert core.state_sha(without[0].state_dict()) == core.state_sha(observed[0].state_dict())
    assert torch.equal(torch.get_rng_state(), after_without)
    assert len(observer.reports) == 1 and observer._pending is None


@pytest.mark.parametrize('defect', ['selector', 'model_binding', 'readout_binding', 'legacy_model', 'legacy_plan', 'missing_plan_selector', 'plan_model_contract'])
def test_candidate_free_selector_or_identity_mismatch_fails_before_forward(monkeypatch, defect):
    model, features, truth, masks, plan, calls = synthetic_step(monkeypatch, CANDIDATE)
    if defect == 'selector':
        model.training_objective = True
    elif defect == 'model_binding':
        model.bound_objective = None
    elif defect == 'legacy_model':
        model.training_objective = None
        model.bound_objective = None
    elif defect == 'legacy_plan':
        plan.pop('training_objective')
        plan.pop('model_contract')
    elif defect == 'missing_plan_selector':
        plan.pop('training_objective')
    elif defect == 'plan_model_contract':
        plan['model_contract']['objective_contract_sha256'] = CONTRACTS[None]
    else:
        bound = model.research_objective
        bound['readout']['objective_contract_sha256'] = CONTRACTS[None]
        monkeypatch.setattr(type(model), 'research_objective', property(lambda self: bound))
    monkeypatch.setattr(core, 'future_cuda_forward', lambda *a, **k: pytest.fail('unexpected forward'))
    optimizer = torch.optim.AdamW(model.parameters(), **plan['recipe']['optimizer'])
    before = core.state_sha(model.state_dict())
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match='FUTURE_CUDA_TRAINING_OBJECTIVE'):
        core.future_cuda_step(model, optimizer, {'features': features, 'truth': truth}, plan,
                              {'backward_calls': 0, 'optimizer_steps': 0}, 216)
    assert not calls and not optimizer.state
    assert core.state_sha(model.state_dict()) == before and torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize('selector', [None, CANDIDATE])
def test_wholly_unsupported_training_wrapper_keeps_native_skip_and_candidate_identity(monkeypatch, selector):
    model, features, truth, masks, plan, calls = synthetic_step(monkeypatch, selector, empty=True)
    optimizer = torch.optim.AdamW(model.parameters(), **plan['recipe']['optimizer'])
    counts = {'skipped_batches': 0, 'backward_calls': 0, 'optimizer_steps': 0}
    before = core.state_sha(model.state_dict())
    monkeypatch.setattr(core, 'future_cuda_step', lambda *a, **k: pytest.fail('unsupported batch entered update'))
    result = train.training_step(model, optimizer, {'features': features, 'truth': truth}, plan, counts, 0)
    assert calls == ([{}] if selector is None else [{'training_objective': CANDIDATE}])
    assert result['skip_update'] is True and result['loss'] == 0.
    assert counts == {'skipped_batches': 1, 'backward_calls': 0, 'optimizer_steps': 0}
    assert not optimizer.state and all(p.grad is None for p in model.parameters())
    assert core.state_sha(model.state_dict()) == before
    if selector is None:
        assert set(result) == {'logical_step', 'skip_update', 'loss', 'support', 'output_sha256'}
    else:
        assert result['training_objective'] == CANDIDATE
        assert result['training_objective_contract_sha256'] == CONTRACTS[CANDIDATE]


def test_default_kwargs_need_no_new_model_property_or_contract_lookup():
    assert core.future_cuda_training_objective_kwargs(SimpleNamespace(), {}) == {}
    assert core.future_cuda_training_objective_kwargs(SimpleNamespace(training_objective=None), {}) == {}
