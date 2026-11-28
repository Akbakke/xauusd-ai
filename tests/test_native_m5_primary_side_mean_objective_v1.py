"""Opt-in M5 side mean: native F32 arithmetic, masks and model identity."""
import ast
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
from tests.test_market_state_ta_integrated_objective_v1 import _future_state_inputs
from tests.test_market_state_ta_integrated_model_v1 import (
    _future_readout_inputs, _future_native_full_packet,
)

SELECTOR = 'M5_side_mean'
BASE = '41798757a'
REPO = Path(__file__).resolve().parents[1]


def _old_definitions(owner, names):
    """Use the immutable predecessor, rather than a restatement of its defaults."""
    relative = Path(owner.__file__).resolve().relative_to(REPO)
    source = subprocess.check_output(['git', 'show', BASE + ':' + str(relative)],
        cwd=REPO, text=True)
    nodes = [node for node in ast.parse(source).body if isinstance(node,
        (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    namespace = dict(vars(owner))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(relative), 'exec'), namespace)
    return namespace


def _case(kind='mixed'):
    kwargs = _future_state_inputs()
    truth = kwargs['truth']
    if kind == 'mixed':
        truth['side_known'][0, [0, 2]] = True
        truth['side_up'][0, 2] = True
        truth['activity_known'][1, 3] = False
    elif kind == 'zero_M5':
        truth['side_known'][:, 0] = False
        truth['side_up'][:, 0] = False
    elif kind == 'unknown':
        for name in ('activity_known', 'activity', 'side_known', 'side_up'):
            truth[name][:] = False
    elif kind != 'supported':
        raise AssertionError(kind)
    kwargs['model_output'] = {
        'activity_logits': torch.linspace(-1.25, 1.75, 15, dtype=torch.float32).reshape(3, 5).requires_grad_(),
        'side_logits': torch.linspace(1.5, -1., 15, dtype=torch.float32).reshape(3, 5).requires_grad_(),
    }
    return kwargs


def _independent_loss(output, truth):
    # Intentionally sum selected individual cells directly, independently of the
    # owner's per-TF masked reduction. F32 reduction order can differ by ULPs.
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    activity = bce(output['activity_logits'], torch.from_numpy(truth['activity']).float(), reduction='none')
    side = bce(output['side_logits'], torch.from_numpy(truth['side_up']).float(), reduction='none')
    known_a, known_s = map(torch.from_numpy, (truth['activity_known'], truth['side_known']))
    n = max(int(known_s[:, 0].sum()), 1)
    a = max(int(known_a.sum()), 1)
    return side[:, 0][known_s[:, 0]].sum() / n + (
        activity[known_a].sum() + side[:, 1:][known_s[:, 1:]].sum()) / a


@pytest.mark.parametrize('kind', ['supported', 'mixed', 'zero_M5', 'unknown'])
def test_candidate_matches_independent_native_f32_scalar_autograd_and_masks(kind):
    kwargs = _case(kind)
    output, truth = kwargs['model_output'], kwargs['truth']
    independent = {key: value.detach().clone().requires_grad_() for key, value in output.items()}
    actual = objective.native_future_state_loss(**kwargs, training_objective=SELECTOR)
    expected = _independent_loss(independent, truth)
    assert actual['loss'].dtype == expected.dtype == torch.float32
    torch.testing.assert_close(actual['loss'], expected, rtol=4 * torch.finfo(torch.float32).eps, atol=0)
    actual['loss'].backward()
    expected.backward()
    for key in output:
        torch.testing.assert_close(output[key].grad, independent[key].grad, rtol=0, atol=0)
        mask = torch.from_numpy(truth['activity_known' if key == 'activity_logits' else 'side_known'])
        assert torch.count_nonzero(output[key].grad[~mask]) == 0
    assert actual['count'] == int(truth['activity_known'].sum())
    assert actual['skip_update'] is (kind == 'unknown')
    assert actual['counts']['side'].tolist() == truth['side_known'].sum(0).tolist()
    assert actual['contract_sha256'] == objective.native_future_state_objective_contract(
        target_contract=kwargs['target_contract'], training_objective=SELECTOR)['contract_sha256']
    # Direct logit derivative has N_M5 only for M5; all other nine retain A_b.
    n, a = max(int(truth['side_known'][:, 0].sum()), 1), max(actual['count'], 1)
    side = output['side_logits'].detach()
    direct = (side.sigmoid() - torch.from_numpy(truth['side_up']).float()) * torch.from_numpy(truth['side_known'])
    direct[:, 0] /= n
    direct[:, 1:] /= a
    torch.testing.assert_close(output['side_logits'].grad, direct, rtol=2 * torch.finfo(torch.float32).eps, atol=0)
    if kind == 'unknown':
        assert actual['loss'].item() == 0
        assert all(torch.equal(value.grad, torch.zeros_like(value)) for value in output.values())
    elif kind == 'zero_M5':
        assert torch.count_nonzero(output['side_logits'].grad[:, 0]) == 0
        assert torch.count_nonzero(output['side_logits'].grad[:, 1:]) > 0
        assert torch.count_nonzero(output['activity_logits'].grad) > 0


def test_default_contract_loss_and_gradients_are_exact_predecessor():
    old = _old_definitions(objective, ['native_future_state_objective_contract', 'native_future_state_loss'])
    kwargs = _case()
    original = {key: value.detach().clone().requires_grad_() for key, value in kwargs['model_output'].items()}
    expected = old['native_future_state_loss'](**{**kwargs, 'model_output': original})
    actual = objective.native_future_state_loss(**kwargs)
    explicit = objective.native_future_state_loss(**kwargs, training_objective=None)
    assert set(actual) == set(expected) == set(explicit)
    for key in ('count', 'skip_update', 'contract_sha256'):
        assert actual[key] == expected[key] == explicit[key]
    for key in ('loss_sums', 'counts'):
        assert all(torch.equal(actual[key][task], expected[key][task]) for task in ('activity', 'side'))
    assert torch.equal(actual['loss'], expected['loss']) and torch.equal(actual['loss'], explicit['loss'])
    expected['loss'].backward()
    actual['loss'].backward()
    assert all(torch.equal(value.grad, original[key].grad) for key, value in kwargs['model_output'].items())
    spec = kwargs['target_contract']
    assert objective.native_future_state_objective_contract(target_contract=spec) == old['native_future_state_objective_contract'](target_contract=spec)
    # The new denominator changes only side.M5's primitive gradient.
    candidate = {key: value.detach().clone().requires_grad_() for key, value in original.items()}
    objective.native_future_state_loss(**{**kwargs, 'model_output': candidate}, training_objective=SELECTOR)['loss'].backward()
    assert torch.equal(candidate['activity_logits'].grad, original['activity_logits'].grad)
    assert torch.equal(candidate['side_logits'].grad[:, 1:], original['side_logits'].grad[:, 1:])
    assert not torch.equal(candidate['side_logits'].grad[:, 0], original['side_logits'].grad[:, 0])


@pytest.mark.parametrize('selector', [True, False, 0, 1, '', 'm5_side_mean', 'M5_primary', {}])
def test_rejects_unrecognized_or_untyped_training_objective(selector):
    kwargs = _case()
    with pytest.raises(ValueError, match='TRAINING_OBJECTIVE'):
        objective.native_future_state_objective_contract(target_contract=kwargs['target_contract'], training_objective=selector)
    with pytest.raises(ValueError, match='TRAINING_OBJECTIVE'):
        objective.native_future_state_loss(**kwargs, training_objective=selector)


def test_real_synthetic_all_tf_certificate_masks_and_legacy_scoring_stay_bound(monkeypatch):
    from tests.test_native_future_state_provider_hlc_all_tf_v3 import _project
    _, truth, certificate, upper = _project(monkeypatch)
    spec = truth['future_state_contract']
    output = {key: torch.linspace(-1, 1, 40).reshape(8, 5).requires_grad_()
        for key in ('activity_logits', 'side_logits')}
    kwargs = dict(model_output=output, truth=truth, fold_upper_ns=upper, target_contract=spec)
    prior = objective.fit_native_future_state_train_prior(**{key: value for key, value in kwargs.items() if key != 'model_output'})
    scores_before = objective.native_future_state_score_sums(**kwargs)
    candidate = objective.native_future_state_loss(**kwargs, training_objective=SELECTOR)
    torch.testing.assert_close(candidate['loss'], _independent_loss(output, truth), rtol=4 * torch.finfo(torch.float32).eps, atol=0)
    candidate['loss'].backward()
    assert candidate['target_observation_certificate_ref'] == certificate['ref']
    assert candidate['truth_sha256'] == objective.native_future_state_truth_sha256(truth, target_contract=spec)
    assert candidate['counts']['activity'].tolist() == [7] * 5
    assert candidate['counts']['side'].tolist() == [3] * 5
    assert all(torch.count_nonzero(output[key].grad[~torch.from_numpy(truth[mask])]) == 0
        for key, mask in (('activity_logits', 'activity_known'), ('side_logits', 'side_known')))
    assert objective.native_future_state_score_sums(**kwargs) == scores_before
    assert objective.require_native_future_state_train_prior(prior, target_contract=spec) == prior
    assert prior['objective_contract_sha256'] == objective.native_future_state_objective_contract(target_contract=spec)['contract_sha256']
    assert candidate['contract_sha256'] != prior['objective_contract_sha256']


def test_readout_default_exact_old_state_rng_and_candidate_legacy_prior_identity():
    kwargs, prior, hidden = _future_readout_inputs()
    old = _old_definitions(model_owner, ['native_future_state_readout_contract', 'NativeFutureStateReadout'])
    args = dict(d_model=4, target_contract=kwargs['target_contract'], train_prior=prior)
    rng = torch.random.get_rng_state().clone()
    default = model_owner.NativeFutureStateReadout(**args)
    predecessor = old['NativeFutureStateReadout'](**args)
    candidate = model_owner.NativeFutureStateReadout(**args, training_objective=SELECTOR)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert default.training_objective is None and candidate.training_objective == SELECTOR
    assert default.readout_contract == predecessor.readout_contract
    assert set(default.state_dict()) == set(predecessor.state_dict()) == set(candidate.state_dict())
    assert all(torch.equal(value, predecessor.state_dict()[key]) for key, value in default.state_dict().items())
    differing = {key for key, value in candidate.state_dict().items() if not torch.equal(value, default.state_dict()[key])}
    assert differing == {'future_state_objective_sha256', 'future_state_readout_sha256'}
    spec = candidate.readout_contract
    assert spec['objective_contract_sha256'] != prior['objective_contract_sha256']
    assert spec['scoring_objective_contract_sha256'] == prior['objective_contract_sha256']
    assert spec['train_prior_sha256'] == default.readout_contract['train_prior_sha256']
    assert all(torch.equal(candidate(hidden)[key], default(hidden)[key]) for key in candidate(hidden))


@pytest.mark.parametrize('candidate_destination', [False, True])
def test_readout_rejects_other_objective_before_any_parameter_copy(candidate_destination):
    kwargs, prior, _ = _future_readout_inputs()
    args = dict(d_model=4, target_contract=kwargs['target_contract'], train_prior=prior)
    destination = model_owner.NativeFutureStateReadout(**args,
        training_objective=SELECTOR if candidate_destination else None)
    incoming = model_owner.NativeFutureStateReadout(**args,
        training_objective=None if candidate_destination else SELECTOR).state_dict()
    incoming['activity_heads.M5.weight'].fill_(42)
    before = {key: value.clone() for key, value in destination.state_dict().items()}
    with pytest.raises(ValueError, match='STATE_IDENTITY'):
        destination.load_state_dict(incoming)
    assert all(torch.equal(value, before[key]) for key, value in destination.state_dict().items())


def test_zero_M5_side_keeps_all_other_heads_and_tf_hidden_attached():
    kwargs, prior, hidden = _future_readout_inputs()
    readout = model_owner.NativeFutureStateReadout(d_model=4,
        target_contract=kwargs['target_contract'], train_prior=prior, training_objective=SELECTOR)
    with torch.no_grad():
        for heads in (readout.activity_heads, readout.side_heads):
            for head in heads.values():
                head.weight.fill_(.001)
    hidden = hidden.clone().requires_grad_()
    kwargs['truth']['side_known'][:, 0] = False
    kwargs['truth']['side_up'][:, 0] = False
    report = objective.native_future_state_loss(model_output=readout(hidden), **kwargs, training_objective=SELECTOR)
    report['loss'].backward()
    assert report['skip_update'] is False
    for parameter in readout.side_heads['M5'].parameters():
        assert torch.equal(parameter.grad, torch.zeros_like(parameter))
    assert all(torch.count_nonzero(readout.activity_heads[tf].bias.grad) for tf in prior['timeframes'])
    assert all(torch.count_nonzero(readout.side_heads[tf].bias.grad) for tf in prior['timeframes'][1:])
    assert all(torch.count_nonzero(hidden.grad[:, index]) for index in range(5))
    readout.training_objective = None
    with pytest.raises(ValueError, match='TRAINING_OBJECTIVE_BINDING'):
        readout(hidden)


@pytest.fixture(scope='module')
def full_models():
    default, args, features, _ = _future_native_full_packet()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)  # Same existing synthetic factory fixture seed.
        candidate = model_owner.build_native_future_state_model(**args, training_objective=SELECTOR).eval()
    return default, candidate, args, features


def test_full_model_factory_preserves_default_contract_rng_all_features_and_none_coupling(full_models):
    default, candidate, args, _ = full_models
    old = _old_definitions(model_owner, ['native_future_state_readout_contract', 'native_future_state_model_contract'])
    contract_args = {key: args[key] for key in ('architecture', 'train_prior', 'target_contract')}
    expected = old['native_future_state_model_contract'](args['input_binding'], **contract_args)
    assert default.research_objective == expected
    assert default.training_objective is None and candidate.training_objective == SELECTOR
    spec = candidate.research_objective
    assert spec['objective_contract_sha256'] == spec['readout']['objective_contract_sha256']
    assert spec['objective_contract_sha256'] != args['train_prior']['objective_contract_sha256']
    assert spec['scoring_objective_contract_sha256'] == args['train_prior']['objective_contract_sha256']
    assert spec['forward_inputs'] == expected['forward_inputs'] and len(spec['forward_inputs']) == 9
    assert spec['timeframes'] == expected['timeframes'] == ['M5', 'M15', 'H1', 'H4', 'D1']
    for key in ('backbone_geometry', 'architecture', 'train_prior_sha256', 'input_binding_sha256', 'input_normalization_sha256'):
        assert spec[key] == expected[key]
    assert candidate._backbone_gradient_policy is None and 'backbone_gradient_policy' not in spec
    assert set(default.state_dict()) == set(candidate.state_dict())
    differing = {key for key, value in candidate.state_dict().items() if not torch.equal(value, default.state_dict()[key])}
    assert differing == {'future_state_model_sha256', 'readout.future_state_objective_sha256', 'readout.future_state_readout_sha256'}
    rng = torch.random.get_rng_state().clone()
    candidate._require_binding()
    assert torch.equal(torch.random.get_rng_state(), rng)
    with pytest.raises(ValueError, match='NONE_COUPLING'):
        model_owner.native_future_state_model_contract(args['input_binding'], **contract_args,
            training_objective=SELECTOR, backbone_gradient_policy='M5_primary')


@pytest.mark.parametrize('candidate_destination', [False, True])
def test_full_model_rejects_other_training_identity_before_backbone_copy(full_models, candidate_destination):
    default, candidate, _, _ = full_models
    destination, source = (candidate, default) if candidate_destination else (default, candidate)
    before = destination.backbone.entry_q_joint_in.weight.detach().clone()
    incoming = {key: value.clone() for key, value in source.state_dict().items()}
    incoming['backbone.entry_q_joint_in.weight'].fill_(42)
    with pytest.raises(ValueError, match='STATE_IDENTITY'):
        destination.load_state_dict(incoming)
    assert torch.equal(destination.backbone.entry_q_joint_in.weight, before)


def test_full_model_rejects_live_selector_drift_before_encode(full_models, monkeypatch):
    _, candidate, _, features = full_models
    def forbidden(*args, **kwargs):
        raise AssertionError('backbone must not run')
    monkeypatch.setattr(model_owner.EntryV10CtxHybridTransformer, 'forward', forbidden)
    candidate.training_objective = None
    try:
        with pytest.raises(ValueError, match='BINDING|IDENTITY'):
            candidate(**features)
    finally:
        candidate.training_objective = SELECTOR
