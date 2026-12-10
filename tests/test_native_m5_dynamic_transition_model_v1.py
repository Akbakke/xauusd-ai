"""Synthetic math/readout checks; no genuine IO, CUDA or native model factory.

Existing tiny joint fixtures mock only the input/data boundary. These tests do
not qualify genuine dynamic targets, fullnative gradients or predictive value.
"""
import copy
import hashlib

import numpy as np
import pytest
import torch
from torch import nn

from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
from gx1.models import native_m5_low_adverse_mean_v1 as owner
from tests.test_native_m5_low_adverse_mean_v1 import setup, joint_setup, _joint_features
from tests.test_market_state_ta_integrated_objective_v1 import _joint_objective_inputs


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _truth(issues):
    n = len(issues); shape = (n, 5); row = np.arange(n) % 4
    value = {key: np.zeros((n,) if key in ('issue_ns', 'source_rows') else shape, dtype=dtype)
        for key, dtype in objective._DYNAMIC_ARRAY_DTYPES.items()}
    value['issue_ns'] = issues.copy(); value['source_rows'] = np.arange(n, dtype=np.int64)
    value['endpoint_ns'] = issues[:, None] + np.asarray([5, 15, 60, 240, 1440], np.int64)[None] * 60_000_000_000
    value['state_activity'][:] = (row >= 2)[:, None]
    value['state_direction'][:] = np.where(row % 2, 1, -1)[:, None]
    for key in ('state_activity_known', 'state_direction_known', 'first_turn_known',
                'endpoint_observed', 'reversal_count_known', 'current_activity_known', 'current_direction_known'):
        value[key][:] = True
    value['first_turn'][:] = (row % 2 == 1)[:, None]
    value['first_turn_ns'][:] = np.where(value['first_turn'], issues[:, None]+300_000_000_000, -1)
    value['first_turn_id'][:] = np.where(value['first_turn'], b'synthetic_real_opposite_confirmation', b'')
    value['first_turn_risk_end_ns'][:] = value['endpoint_ns']
    value['reversal_count'][:] = np.where(value['first_turn'], 2, 0)
    value['current_direction'][:] = value['state_direction']
    value['current_segment_id'][:] = 0; value['target_segment_id'][:] = 2
    for key in ('current_available_ns', 'current_atr_available_ns', 'current_anchor_atr_available_ns'):
        value[key][:] = issues[:, None]
    return value


def _metadata(truth, base_task, base_cert, base_stats):
    refs = {key: {'path': '/synthetic/'+key+'.json', 'sha256': str(j+1)*64}
        for j, key in enumerate(('native_source', 'dynamic_target_arrays', 'dynamic_target_certificate'))}
    task = objective.dynamic_transition_task_contract(base_task_contract=base_task,
        base_target_certificate=base_cert, base_fit_statistics=base_stats,
        source_refs=refs, array_headers=objective._dynamic_array_headers(truth), lower_ns=base_task['lower_ns'])
    stats = objective.dynamic_transition_fit_statistics(dynamic_truth=truth,
        dynamic_task_contract=task, base_joint_fit_statistics=base_stats)
    return task, stats


@pytest.fixture
def dynamic_setup(joint_setup):
    args = copy.deepcopy(joint_setup[0]); n = args['task_contract']['rows']
    issues = np.arange(1, n+1, dtype=np.int64)*300_000_000_000
    truth = _truth(issues)
    task, stats = _metadata(truth, args['task_contract'], args['target_certificate'], args['fit_statistics'])
    args.update(dynamic_task_contract=task, dynamic_fit_statistics=stats)
    return args, joint_setup[1], truth


def _build(context):
    torch.manual_seed(20260911)
    return owner.build_dynamic_transition_model(**context[0])


def _dynamic_outputs(n=4, dtype=torch.float32):
    return {key: torch.full((n, 5), (.2, -.7, 1.1, -.3)[j], dtype=dtype, requires_grad=True)
        for j, key in enumerate(objective.DYNAMIC_LOGIT_KEYS)}


def test_all70_fresh_factory_same_single_body_and_old50_preserved(dynamic_setup):
    model = _build(dynamic_setup); result = model(**_joint_features())
    assert dynamic_setup[1] == ['joint_existing_backbone_factory_stub'] and model.backbone.calls == 1
    assert model.research_objective['model_function'] == owner.DYNAMIC_MODEL_FUNCTION
    assert model.research_objective['base_joint_model_contract']['model_function'] == owner.JOINT_MODEL_FUNCTION
    assert sum(result[k][0].numel() for k in result if k != owner.JOINT_VALID_KEY) == 70
    for j, key in enumerate(objective.DYNAMIC_LOGIT_KEYS):
        assert torch.equal(result[key], model.dynamic_factory_logits[j][None].expand(2, -1))
        for head in model.readout.dynamic_heads[key].values():
            assert head.weight.count_nonzero() == 0
    for j, key in enumerate(('activity_logits', 'certifiability_logits', 'side_logits')):
        assert torch.equal(result[key], model.joint_state_factory_logits[j][None].expand(2, -1))
    assert torch.equal(result[owner.JOINT_PATH_KEY], model.joint_factory_mean_atr[None].expand(2, -1, -1))
    assert model.dynamic_prior_probability.dtype == torch.float64
    assert int(model.dynamic_global_TRAIN_M[0]) == dynamic_setup[0]['dynamic_fit_statistics']['global_TRAIN_M']
    names = [name for name, _ in model.trainable_named_parameters()]
    assert all(name.startswith(('backbone.', 'readout.')) for name in names)
    assert sum(name.startswith('readout.dynamic_heads.') for name in names) == 40


def test_all_new_heads_share_same_hidden_and_all_TF_graph_without_second_body(dynamic_setup):
    model = _build(dynamic_setup); seen = []; handles = []
    for group in model.readout.dynamic_heads.values():
        for j, tf in enumerate(owner.TIMEFRAMES):
            handles.append(group[tf].register_forward_pre_hook(lambda module, values, j=j: seen.append((j, values[0]))))
            with torch.no_grad(): group[tf].weight.fill_(.01)
    features = _joint_features(gradients=True); result = model(**features)
    assert model.backbone.calls == 1 and len(seen) == 20
    assert all(torch.equal(value, model.backbone.last_hidden[:, j]) for j, value in seen)
    result['first_turn_logits'][:, 0].sum().backward()
    assert all(v.grad is not None and v.grad.count_nonzero() for v in features.values())
    for handle in handles: handle.remove()


@pytest.mark.parametrize('fault', ['model_identity', 'factory_logits', 'prior_fitted', 'global_M', 'head_width', 'missing_head'])
def test_strict_dynamic_restore_rejects_poison_before_copy(dynamic_setup, fault):
    model = _build(dynamic_setup); before = copy.deepcopy(model.state_dict()); incoming = copy.deepcopy(before)
    if fault == 'model_identity': incoming['joint_model_sha256'][0] ^= 1
    elif fault == 'factory_logits': incoming['dynamic_factory_logits'][0, 0] += 1
    elif fault == 'prior_fitted': incoming['dynamic_prior_fitted'][0, 0] = False
    elif fault == 'global_M': incoming['dynamic_global_TRAIN_M'][0] += 1
    elif fault == 'head_width': incoming['readout.dynamic_heads.first_turn_logits.M5.weight'] = torch.zeros(2, model._spec['d_model'])
    else: incoming.pop('readout.dynamic_heads.first_turn_logits.M5.weight')
    with pytest.raises(ValueError): model.load_state_dict(incoming)
    assert all(torch.equal(v, model.state_dict()[key]) for key, v in before.items())


def test_old_joint_state_cannot_restore_and_exact_dynamic_state_can(dynamic_setup):
    first = _build(dynamic_setup); second = _build(dynamic_setup)
    second.load_state_dict(first.state_dict())
    assert all(torch.equal(v, second.state_dict()[key]) for key, v in first.state_dict().items())
    args = {k:v for k,v in dynamic_setup[0].items() if k not in ('dynamic_task_contract', 'dynamic_fit_statistics')}
    old = owner.build_joint_model(**args)
    with pytest.raises(ValueError): first.load_state_dict(old.state_dict())
    with pytest.raises(ValueError): old.load_state_dict(first.state_dict())
    with pytest.raises(ValueError, match='STRICT_RESTORE_ONLY'): first.load_state_dict(first.state_dict(), strict=False)


def test_task_mutated_header_or_wrong_base_rejected_before_factory(dynamic_setup):
    args = copy.deepcopy(dynamic_setup[0]); args['dynamic_task_contract']['array_headers']['state_direction']['sha256'] = '0'*64
    with pytest.raises(ValueError): owner.build_dynamic_transition_model(**args)
    assert dynamic_setup[1] == []


def test_A_only_has_positive_activity_gradient_and_exact_zero_direction_gradient():
    truth = _truth(np.arange(1, 5, dtype=np.int64)*300_000_000_000)
    truth['state_direction_known'][:] = False; truth['state_direction'][:] = 0
    out = _dynamic_outputs(); packet = objective.dynamic_transition_loss_sums(model_output=out, dynamic_truth=truth)
    packet['state_loss_sums'].sum().backward()
    assert out['dynamic_activity_logits'].grad.count_nonzero() == 20
    assert torch.count_nonzero(out['dynamic_quiet_direction_logits'].grad) == 0
    assert torch.count_nonzero(out['dynamic_active_direction_logits'].grad) == 0
    assert torch.count_nonzero(out['first_turn_logits'].grad) == 0


def test_partial_D_only_F64_likelihood_matches_independent_numpy_oracle():
    truth = _truth(np.arange(1, 5, dtype=np.int64)*300_000_000_000)
    truth['state_activity_known'][1] = False; truth['state_activity'][1] = False
    truth['state_direction_known'][2] = False; truth['state_direction'][2] = 0
    truth['state_activity_known'][3] = False; truth['state_activity'][3] = False
    truth['state_direction_known'][3] = False; truth['state_direction'][3] = 0
    truth['first_turn_known'][:] = False; truth['first_turn'][:] = False
    out = _dynamic_outputs(dtype=torch.float64)
    packet = objective.dynamic_transition_loss_sums(model_output=out, dynamic_truth=truth)
    sigmoid = lambda z: 1/(1+np.exp(-z))
    a, q, s = (sigmoid(v) for v in (.2, -.7, 1.1))
    # row0 quietDOWN; row1 onlyUP; row2 onlyACTIVE; row3 completelyUNKNOWN.
    expected = -np.log((1-a)*(1-q)) - np.log((1-a)*q+a*s) - np.log(a)
    assert packet['numerator'].dtype == torch.float64
    assert packet['numerator'].item() == pytest.approx(5*expected, rel=1e-14)
    assert packet['state_known_counts'].tolist() == [3]*5
    packet['numerator'].backward()
    assert all(torch.isfinite(v.grad).all() for v in out.values())
    assert all(torch.count_nonzero(v.grad[3]) == 0 for v in out.values())
    assert out['dynamic_activity_logits'].grad[1].count_nonzero() == 5
    assert out['dynamic_quiet_direction_logits'].grad[1].count_nonzero() == 5
    assert out['dynamic_active_direction_logits'].grad[1].count_nonzero() == 5


def test_extreme_logits_stable_and_probabilities_sum_exactly_in_logspace():
    truth = _truth(np.arange(1, 5, dtype=np.int64)*300_000_000_000)
    truth['state_activity_known'][1] = False; truth['state_activity'][1] = False
    out = {key: torch.tensor([[1e30]*5, [-1e30]*5, [0.]*5, [1e30]*5], requires_grad=True)
        for key in objective.DYNAMIC_LOGIT_KEYS}
    packet = objective.dynamic_transition_loss_sums(model_output=out, dynamic_truth=truth)
    logp = objective.dynamic_transition_log_probabilities(model_output=out)
    assert torch.isfinite(packet['numerator']) and torch.isfinite(logp).all()
    assert torch.allclose(torch.logsumexp(logp, dim=-1), torch.zeros(4, 5, dtype=torch.float64), atol=1e-14, rtol=0)
    packet['numerator'].backward(); assert all(torch.isfinite(v.grad).all() for v in out.values())


def test_real_first_turn_not_erased_when_endpoint_direction_returns_to_current():
    truth = _truth(np.arange(1, 5, dtype=np.int64)*300_000_000_000)
    assert np.array_equal(truth['state_direction'], truth['current_direction'])
    assert truth['first_turn'][1].all() and (truth['reversal_count'][1] == 2).all()
    out = _dynamic_outputs(); packet = objective.dynamic_transition_loss_sums(model_output=out, dynamic_truth=truth)
    packet['first_turn_loss_sums'].sum().backward()
    assert (out['first_turn_logits'].grad[1] < 0).all()
    assert all(torch.count_nonzero(out[key].grad) == 0 for key in objective.DYNAMIC_LOGIT_KEYS[:3])


def test_D_only_not_fabricated_into_conditional_prior_and_one_class_is_supported(dynamic_setup):
    args, _, truth = dynamic_setup; truth = copy.deepcopy(truth)
    truth['state_activity_known'][0] = False; truth['state_activity'][0] = False
    task, stats = _metadata(truth, args['task_contract'], args['target_certificate'], args['fit_statistics'])
    assert stats['prior_class_counts']['dynamic_quiet_direction_logits'] == [[0, 1]]*5
    assert stats['prior_probability_float64']['dynamic_quiet_direction_logits'] == [2/3]*5
    assert stats['state_union_known_counts'] == [4]*5
    truth['state_direction_known'][:2] = False; truth['state_direction'][:2] = 0
    task = copy.deepcopy(task); task['array_headers'] = objective._dynamic_array_headers(truth)
    task = objective._native_prior_seal({k:v for k,v in task.items() if k != 'contract_sha256'})
    unsupported = objective.dynamic_transition_fit_statistics(dynamic_truth=truth, dynamic_task_contract=task,
        base_joint_fit_statistics=args['fit_statistics'])
    assert unsupported['prior_class_counts']['dynamic_quiet_direction_logits'] == [[0, 0]]*5
    assert unsupported['prior_fit_status']['dynamic_quiet_direction_logits'] == [objective.DYNAMIC_PRIOR_UNFITTED_STATUS]*5
    assert unsupported['state_union_known_counts'] == [3]*5


def test_full_B96_tail22_one_global_denominator_and_unaveraged_old_numerator(monkeypatch):
    n = 214; case = _joint_objective_inputs(n); truth = _truth(case['truth']['issue_ns'])
    base_task = {'contract_sha256':'a'*64, 'rows':n, 'lower_ns':int(truth['issue_ns'][0]),
        'fit_cutoff_ns':case['fold_upper_ns'], 'issue_ns_sha256':_digest(truth['issue_ns']),
        'source_rows_sha256':_digest(truth['source_rows'])}
    base_cert = {'contract_sha256':'b'*64}; base_stats = {'contract_sha256':'c'*64, 'global_TRAIN_M':case['train_M']}
    monkeypatch.setattr(owner.targets, 'require_joint_model_data', lambda *args: copy.deepcopy(args))
    task, stats = _metadata(truth, base_task, base_cert, base_stats)
    case['model_output'].update(_dynamic_outputs(n)); numerators = []; losses = []
    for start in (0, 96, 192):
        stop = min(start+96, n); batch = dict(case)
        batch['model_output'] = {k:v[start:stop] for k,v in case['model_output'].items()}
        batch['truth'] = {k:v[start:stop] if isinstance(v,np.ndarray) else v for k,v in case['truth'].items()}
        batch['target_atr'] = case['target_atr'][start:stop]; batch['target_known'] = case['target_known'][start:stop]
        batch.update(train_M=stats['global_TRAIN_M'], dynamic_truth={k:v[start:stop] for k,v in truth.items()},
            dynamic_task_contract=task, dynamic_fit_statistics=stats)
        result = objective.dynamic_state_transition_loss(**batch)
        assert result['frozen_TRAIN_M'] == n*50 and result['observed_denominator'] == (stop-start)*50
        assert result['numerator'].item() == pytest.approx(result['base_joint']['numerator'].item()+result['dynamic']['numerator'].item(), rel=1e-14)
        numerators.append(result['numerator'].item()); losses.append(result['loss'].item())
    assert sum(losses) == pytest.approx((n/96)*sum(numerators)/stats['global_TRAIN_M'], rel=1e-14)


def test_dynamic_target_task_and_statistics_JSON_roundtrip_preserves_exact_identity(dynamic_setup):
    import json
    from gx1.contracts.market_state_native_m5_targets_v1 import dynamic_transition_contract
    args = dynamic_setup[0]; target = dynamic_transition_contract()
    assert json.loads(json.dumps(target)) == target
    task = args['dynamic_task_contract']; parsed = json.loads(json.dumps(task))
    assert parsed == task and parsed['target_contract'] == target
    assert objective.require_dynamic_transition_task(parsed) == task
    stats = args['dynamic_fit_statistics']; parsed_stats = json.loads(json.dumps(stats))
    assert objective.require_dynamic_transition_statistics(parsed_stats,
        dynamic_task_contract=parsed, base_joint_fit_statistics=args['fit_statistics']) == stats


def _empty_D1_quiet_metadata(dynamic_setup):
    args, _, original = dynamic_setup; truth = copy.deepcopy(original)
    truth['state_activity'][:, 4] = True
    task, stats = _metadata(truth, args['task_contract'], args['target_certificate'], args['fit_statistics'])
    return truth, task, stats


def test_empty_quiet_prior_is_explicit_UNFITTED_reference_not_fitted_and_binds_restore(dynamic_setup):
    args, _, _ = dynamic_setup; truth, task, stats = _empty_D1_quiet_metadata(dynamic_setup)
    key = 'dynamic_quiet_direction_logits'
    assert stats['prior_class_counts'][key][4] == [0, 0]
    assert stats['prior_fit_status'][key] == [objective.DYNAMIC_PRIOR_FITTED_STATUS]*4 + [objective.DYNAMIC_PRIOR_UNFITTED_STATUS]
    assert stats['prior_probability_float64'][key][4] == .5 and stats['factory_logits_float32'][key][4] == 0.
    assert stats['state_union_known_counts'] == [4]*5 and stats['first_turn_known_counts'] == [4]*5
    assert stats['global_TRAIN_M'] == stats['base_joint_TRAIN_M'] + 40
    model_args = {**copy.deepcopy(args), 'dynamic_task_contract': task, 'dynamic_fit_statistics': stats}
    model = owner.build_dynamic_transition_model(**model_args)
    expected = torch.ones(4, 5, dtype=torch.bool); expected[1, 4] = False
    assert torch.equal(model.dynamic_prior_fitted, expected)
    assert model.research_objective['dynamic_prior_fit_status'] == stats['prior_fit_status']
    assert model.research_objective['unfitted_prior_is_fitted_probability'] is False
    output = model(**_joint_features())
    assert torch.count_nonzero(output[key][:, 4]) == 0
    incoming = copy.deepcopy(model.state_dict()); before = copy.deepcopy(incoming)
    incoming['dynamic_prior_fitted'][1, 4] = True
    with pytest.raises(ValueError): model.load_state_dict(incoming)
    assert all(torch.equal(v, model.state_dict()[name]) for name, v in before.items())


@pytest.mark.parametrize('fault', ['false_FITTED', 'false_UNFITTED', 'wrong_uniform_probability', 'wrong_factory_logit'])
def test_unfitted_quiet_status_counts_and_factory_cannot_be_forged(dynamic_setup, fault):
    args = dynamic_setup[0]; _, task, stats = _empty_D1_quiet_metadata(dynamic_setup)
    broken = copy.deepcopy(stats); key = 'dynamic_quiet_direction_logits'
    if fault == 'false_FITTED': broken['prior_fit_status'][key][4] = objective.DYNAMIC_PRIOR_FITTED_STATUS
    elif fault == 'false_UNFITTED': broken['prior_fit_status'][key][0] = objective.DYNAMIC_PRIOR_UNFITTED_STATUS
    elif fault == 'wrong_uniform_probability': broken['prior_probability_float64'][key][4] = .6
    else: broken['factory_logits_float32'][key][4] = .25
    broken = objective._native_prior_seal({k:v for k,v in broken.items() if k != 'contract_sha256'})
    with pytest.raises(ValueError): objective.require_dynamic_transition_statistics(broken,
        dynamic_task_contract=task, base_joint_fit_statistics=args['fit_statistics'])


@pytest.mark.parametrize('empty_head', ['dynamic_activity_logits', 'dynamic_active_direction_logits', 'first_turn_logits'])
def test_empty_prior_exception_does_not_open_other_head_support(dynamic_setup, empty_head):
    args, _, original = dynamic_setup; truth = copy.deepcopy(original)
    if empty_head == 'dynamic_activity_logits':
        truth['state_activity_known'][:] = False; truth['state_activity'][:] = False
    elif empty_head == 'dynamic_active_direction_logits':
        truth['state_activity'][:] = False
    else:
        truth['first_turn_known'][:] = False; truth['first_turn'][:] = False
        truth['first_turn_ns'][:] = -1; truth['first_turn_id'][:] = b''
    with pytest.raises(ValueError, match='DYNAMIC_SUPPORTED_PRIOR:' + empty_head):
        _metadata(truth, args['task_contract'], args['target_certificate'], args['fit_statistics'])


def test_UNFITTED_quiet_reference_JSON_roundtrip_preserves_status_and_real_counts(dynamic_setup):
    import json
    args = dynamic_setup[0]; _, task, stats = _empty_D1_quiet_metadata(dynamic_setup)
    parsed = json.loads(json.dumps(stats))
    assert objective.require_dynamic_transition_statistics(parsed, dynamic_task_contract=task,
        base_joint_fit_statistics=args['fit_statistics']) == stats
    assert parsed['prior_fit_status']['dynamic_quiet_direction_logits'][4] == objective.DYNAMIC_PRIOR_UNFITTED_STATUS
    assert parsed['prior_class_counts']['dynamic_quiet_direction_logits'][4] == [0, 0]


# Direction-path model unit tests share the genuine compact math-schema fixture;
# they exercise only the existing tiny backbone boundary, never native payload.
def _path_metadata(truth, args):
    refs = {key: {'path': '/synthetic/'+key+('.npz' if key.endswith('arrays') else '.json'),
                 'sha256':str(j+1)*64}
        for j,key in enumerate(('native_source','direction_path_target_arrays','direction_path_target_certificate'))}
    task = objective.direction_path_task_contract(base_task_contract=args['task_contract'],
        base_target_certificate=args['target_certificate'], base_fit_statistics=args['fit_statistics'],
        source_refs=refs, array_headers=objective._direction_path_array_headers(truth),
        lower_ns=args['task_contract']['lower_ns'])
    stats = objective.direction_path_fit_statistics(direction_truth=truth,
        direction_path_task_contract=task, base_joint_fit_statistics=args['fit_statistics'])
    return task,stats


@pytest.fixture
def direction_path_setup(joint_setup):
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_truth
    args = copy.deepcopy(joint_setup[0]); truth = _direction_path_truth(n=args['task_contract']['rows'])
    task,stats = _path_metadata(truth,args)
    args.update(direction_path_task_contract=task,direction_path_fit_statistics=stats)
    return args,joint_setup[1],truth


def _path_build(context):
    torch.manual_seed(20260911)
    return owner.build_direction_path_model(**context[0])


def test_direction_full_day6386_fresh_F32_factory_single_body_preserves_old50(direction_path_setup):
    import json
    model = _path_build(direction_path_setup); result = model(**_joint_features())
    assert direction_path_setup[1] == ['joint_existing_backbone_factory_stub'] and model.backbone.calls == 1
    spec = model.research_objective
    assert spec['model_function'] == 'native_m5_direction_full_day' and spec['raw_scalar_outputs'] == 6386
    assert spec['schema_version'] == 'gx1_native_m5_direction_full_day_v1'
    assert spec['state_horizon_minutes'] == spec['hazard_horizon_minutes'] == spec['increment_horizon_minutes'] == list(range(5,1441,5))
    assert spec['native_state_query_indices'] == spec['native_hazard_query_indices'] == [0,2,11,47,287]
    assert json.loads(json.dumps(spec)) == spec
    assert spec['base_joint_model_contract']['model_function'] == owner.JOINT_MODEL_FUNCTION
    assert spec['state_class_order'] == spec['base_joint_model_contract']['state_class_order']
    assert set(result) == {owner.JOINT_PATH_KEY,owner.JOINT_VALID_KEY,'activity_logits','certifiability_logits','side_logits',*owner.DIRECTION_PATH_OUTPUT_KEYS}
    assert sum(v[0].numel() for k,v in result.items() if k != owner.JOINT_VALID_KEY) == 6386
    assert sum(isinstance(module,nn.Linear) for module in model.readout.modules()) == 42
    for j,key in enumerate(owner.DIRECTION_PATH_STATE_KEYS):
        assert result[key].shape == (2,5,288)
        assert torch.equal(result[key],model.direction_path_factory_state_logits[j][None].expand(2,-1,-1))
    assert torch.equal(result[owner.DIRECTION_PATH_HAZARD_KEY],model.direction_path_factory_hazard_logits[None].expand(2,-1,-1))
    assert result[owner.DIRECTION_PATH_HAZARD_KEY].shape == (2,5,288)
    for j,key in enumerate(owner.DIRECTION_PATH_INCREMENT_KEYS):
        assert result[key].shape == (2,288)
        assert torch.equal(result[key],model.direction_path_factory_increment_logits[j][None].expand(2,-1))
    for j,key in enumerate(('activity_logits','certifiability_logits','side_logits')):
        assert torch.equal(result[key],model.joint_state_factory_logits[j][None].expand(2,-1))
    assert torch.equal(result[owner.JOINT_PATH_KEY],model.joint_factory_mean_atr[None].expand(2,-1,-1))
    assert model.direction_path_state_probability.dtype == model.direction_path_hazard_probability.dtype == model.direction_path_increment_probability.dtype == torch.float64
    assert int(model.direction_path_global_TRAIN_M[0]) == direction_path_setup[0]['direction_path_fit_statistics']['global_TRAIN_M']
    for group in model.readout.direction_path_state_heads.values():
        assert all(head.weight.count_nonzero() == 0 for head in group.values())
    assert all(head.weight.count_nonzero() == 0 for head in model.readout.direction_path_hazard_heads.values())
    assert all(head.weight.count_nonzero() == 0 for head in model.readout.direction_path_increment_heads.values())


def test_direction_path_heads_share_existing_TF_hidden_raw_uses_fused_M5_once(direction_path_setup):
    model = _path_build(direction_path_setup); seen=[];handles=[]
    def hook(j):return lambda module,values:seen.append((j,values[0]))
    groups=[(j,head)for group in model.readout.direction_path_state_heads.values()for j,head in enumerate(group.values())]
    groups += list(enumerate(model.readout.direction_path_hazard_heads.values()))
    groups += [(0,head)for head in model.readout.direction_path_increment_heads.values()]
    for j,head in groups:
        handles.append(head.register_forward_pre_hook(hook(j)))
        with torch.no_grad():head.weight.fill_(.01)
    features = _joint_features(gradients=True);out = model(**features)
    assert model.backbone.calls == 1 and len(seen) == 22
    assert all(torch.equal(value,model.backbone.last_hidden[:,j])for j,value in seen)
    (out[owner.DIRECTION_PATH_STATE_KEYS[2]][:,4,287].sum()
        +out[owner.DIRECTION_PATH_HAZARD_KEY][:,4,287].sum()
        +out[owner.DIRECTION_PATH_INCREMENT_KEYS[1]][:,287].sum()).backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all()and value.grad.count_nonzero()for value in features.values())
    for handle in handles:handle.remove()


@pytest.mark.parametrize('fault',['identity','state_factory','hazard_factory','raw_factory','fitted','M','head_shape','historical_state_width','historical_raw_width','historical_identity','missing_head'])
def test_direction_path_strict_restore_rejects_before_any_copy(direction_path_setup,fault):
    model = _path_build(direction_path_setup);before = copy.deepcopy(model.state_dict());incoming = copy.deepcopy(before)
    incoming['readout.direction_path_increment_heads.direction_path_increment_up_logit.bias'].add_(.25)
    if fault == 'identity':incoming['joint_model_sha256'][0] ^= 1
    elif fault == 'state_factory':incoming['direction_path_factory_state_logits'][0,0,0] += 1
    elif fault == 'hazard_factory':incoming['direction_path_factory_hazard_logits'][0,0] += 1
    elif fault == 'raw_factory':incoming['direction_path_factory_increment_logits'][0,0] += 1
    elif fault == 'fitted':incoming['direction_path_state_prior_fitted'][0,0,0] ^= True
    elif fault == 'M':incoming['direction_path_global_TRAIN_M'][0] += 1
    elif fault == 'head_shape':incoming['readout.direction_path_hazard_heads.M5.weight'] = torch.zeros(287,model._spec['d_model'])
    elif fault == 'historical_state_width':incoming['readout.direction_path_state_heads.direction_path_activity_logit.D1.weight'] = torch.zeros(49,model._spec['d_model'])
    elif fault == 'historical_raw_width':incoming['readout.direction_path_increment_heads.direction_path_increment_up_logit.weight'] = torch.zeros(48,model._spec['d_model'])
    elif fault == 'historical_identity':incoming['joint_model_sha256'] = torch.tensor(list(bytes.fromhex('ce310ac883c69b2a83522cebaf2891c54e397df92772025518b044d51e644641')),dtype=torch.uint8)
    else:incoming.pop('readout.direction_path_hazard_heads.M5.weight')
    with pytest.raises(ValueError):model.load_state_dict(incoming)
    assert all(torch.equal(value,model.state_dict()[key])for key,value in before.items())


def test_direction_path_exact_restore_accepts_own_state_and_rejects_legacy70(direction_path_setup,dynamic_setup):
    first = _path_build(direction_path_setup);second = _path_build(direction_path_setup)
    incoming = copy.deepcopy(first.state_dict());incoming['readout.direction_path_increment_heads.direction_path_increment_up_logit.weight'].add_(.125)
    second.load_state_dict(incoming)
    assert all(torch.equal(value,second.state_dict()[key])for key,value in incoming.items())
    old = _build(dynamic_setup)
    with pytest.raises(ValueError):second.load_state_dict(old.state_dict())
    with pytest.raises(ValueError):old.load_state_dict(second.state_dict())
    with pytest.raises(ValueError,match='STRICT_RESTORE_ONLY'):second.load_state_dict(second.state_dict(),strict=False)


def test_direction_path_N0_conditionals_keep_uniform_reference_heads_UNFITTED(direction_path_setup):
    args = copy.deepcopy(direction_path_setup[0]);truth = copy.deepcopy(direction_path_setup[2])
    truth['state_activity'][:,4,:] = True;truth['state_activity_known'][:,4,:] = True
    truth['increment_sign'][:] = 0;truth['increment_move_price'][:] = 0.;truth['increment_known'][:] = True
    task,stats = _path_metadata(truth,args);args.update(direction_path_task_contract=task,direction_path_fit_statistics=stats)
    model = owner.build_direction_path_model(**args)
    assert stats['prior_fit_status'][owner.DIRECTION_PATH_STATE_KEYS[1]][4] == [objective.DYNAMIC_PRIOR_UNFITTED_STATUS]*288
    assert stats['prior_fit_status'][owner.DIRECTION_PATH_INCREMENT_KEYS[1]] == [objective.DYNAMIC_PRIOR_UNFITTED_STATUS]*288
    assert not model.direction_path_state_prior_fitted[1,4].any()and not model.direction_path_increment_prior_fitted[1].any()
    assert torch.equal(model.direction_path_state_probability[1,4],torch.full((288,),.5,dtype=torch.float64))
    assert torch.equal(model.direction_path_increment_probability[1],torch.full((288,),.5,dtype=torch.float64))
    assert model.readout.direction_path_state_heads[owner.DIRECTION_PATH_STATE_KEYS[1]]['D1'].bias.count_nonzero() == 0
    assert model.readout.direction_path_increment_heads[owner.DIRECTION_PATH_INCREMENT_KEYS[1]].bias.count_nonzero() == 0


def test_direction_full_day_likelihood_masks_and_gradients_after_four_hours(direction_path_setup):
    # Independent clocks:245min,360min,1440min; no selected-hazard/CDF alias.
    args = copy.deepcopy(direction_path_setup[0]); truth = copy.deepcopy(direction_path_setup[2])
    tick = 300_000_000_000; q245,q360,q1440 = 48,71,287
    truth['first_event_observed'][0] = True
    truth['first_event_time_ns'][0] = truth['issue_ns'][0]+72*tick
    truth['first_event_source_rows'][0] = truth['source_rows'][0]+72
    truth['first_event_id'][0] = b'known-first-confirmation-at-360-minutes'
    truth['first_event_observed'][1] = False
    truth['first_event_time_ns'][1] = -1; truth['first_event_source_rows'][1] = -1
    truth['first_event_id'][1] = b''
    for key in ('state_activity','state_activity_known','state_up','state_direction_known'):
        truth[key][0,4,q245] = False
    truth['state_activity'][0,4,q360] = False
    truth['state_activity_known'][0,4,q360] = True
    truth['state_up'][0,4,q360] = True
    truth['state_direction_known'][0,4,q360] = True
    truth['increment_known'][0,q360] = False
    truth['increment_sign'][0,q360] = 0; truth['increment_move_price'][0,q360] = np.nan
    truth['increment_sign'][0,q245] = 1; truth['increment_move_price'][0,q245] = 1.
    truth['increment_sign'][1,q360] = -1; truth['increment_move_price'][1,q360] = -1.
    truth['increment_sign'][:2,q1440] = 0; truth['increment_move_price'][:2,q1440] = 0.
    task,stats = _path_metadata(truth,args)
    args.update(direction_path_task_contract=task,direction_path_fit_statistics=stats)
    model = owner.build_direction_path_model(**args); output = model(**_joint_features())
    for key in owner.DIRECTION_PATH_OUTPUT_KEYS: output[key].retain_grad()
    sums = objective.direction_path_loss_sums(model_output=output,
        direction_truth={k:v[:2] for k,v in truth.items()},fold_upper_ns=task['fit_cutoff_ns'])
    sums['numerator'].backward()
    activity,quiet,active = (output[k].grad for k in owner.DIRECTION_PATH_STATE_KEYS)
    assert all(g[0,4,q245] == 0 for g in (activity,quiet,active))
    assert activity[0,4,q360] != 0 and quiet[0,4,q360] != 0 and active[0,4,q360] == 0
    hazard = output[owner.DIRECTION_PATH_HAZARD_KEY].grad
    assert hazard[0,4,q360] != 0 and hazard[0,4,q360+1:].count_nonzero() == 0
    assert hazard[1,4,q1440] != 0
    nonzero,up = (output[k].grad for k in owner.DIRECTION_PATH_INCREMENT_KEYS)
    assert nonzero[0,q360] == up[0,q360] == 0
    assert nonzero[0,q245] != 0 and up[0,q245] != 0
    assert nonzero[1,q360] != 0 and up[1,q360] != 0
    assert (nonzero[:,q1440] != 0).all() and up[:,q1440].count_nonzero() == 0
    assert int(sums['support_counts']['state_union_known_counts'][4,q245]) == 1
    assert int(sums['support_counts']['hazard_risk_counts'][4,q1440]) == 1
    assert int(sums['support_counts']['increment_known_counts'][q360]) == 1


def test_direction_path_poisoned_task_rejected_before_native_factory(direction_path_setup):
    args = copy.deepcopy(direction_path_setup[0]);args['direction_path_task_contract']['array_headers']['state_up']['sha256'] = '0'*64
    with pytest.raises(ValueError):owner.build_direction_path_model(**args)
    assert direction_path_setup[1] == []


def test_direction_path_native20_projection_uses_full_hazard_CDF_without_clipping():
    n=2
    values={key:(torch.arange(n*5*288,dtype=torch.float32).reshape(n,5,288)+j).requires_grad_()
        for j,key in enumerate(owner.DIRECTION_PATH_STATE_KEYS)}
    hazard=torch.zeros(n,5,288,requires_grad=True);values[owner.DIRECTION_PATH_HAZARD_KEY]=hazard
    result=owner.native_direction_path_projection(values,chunk_rows=1)
    whole=owner.native_direction_path_projection(values,chunk_rows=96)
    assert all(torch.equal(v,whole[k])for k,v in result.items())
    for key,old in zip(owner.DIRECTION_PATH_STATE_KEYS,objective.DYNAMIC_LOGIT_KEYS[:3]):
        assert torch.equal(result[old],torch.stack([values[key][:,j,index]for j,index in enumerate((0,2,11,47,287))],dim=1))
    bins=np.asarray([1,3,12,48,288],np.float64);logS=-bins*np.log(2.)
    expected=np.log1p(-np.exp(logS))-logS
    assert result['first_turn_logits'].dtype == torch.float64
    np.testing.assert_allclose(result['first_turn_logits'].detach().numpy(),np.broadcast_to(expected,(n,5)),rtol=1e-14,atol=1e-14)
    assert not torch.equal(result['first_turn_logits'][:,1],hazard[:,1,2].to(torch.float64))
    (result['first_turn_logits'].sum()+sum(result[k].sum() for k in objective.DYNAMIC_LOGIT_KEYS[:3])).backward()
    for key in owner.DIRECTION_PATH_STATE_KEYS:
        expected_gradient = torch.zeros_like(values[key])
        for j,index in enumerate((0,2,11,47,287)): expected_gradient[:,j,index] = 1.
        assert torch.equal(values[key].grad,expected_gradient)
        assert values[key].grad[:,4,48].count_nonzero() == 0
    assert torch.isfinite(hazard.grad).all()
    for j,end in enumerate((1,3,12,48,288)):
        assert (hazard.grad[:,j,:end] > 0).all()
        assert hazard.grad[:,j,end:].count_nonzero() == 0


@pytest.mark.parametrize('value',[-1e30,1e30])
def test_direction_path_native_projection_extreme_finite_logits_no_epsilon(value):
    outputs={key:torch.full((2,5,288),value)for key in owner.DIRECTION_PATH_STATE_KEYS}
    outputs[owner.DIRECTION_PATH_HAZARD_KEY]=torch.full((2,5,288),value)
    result=owner.native_direction_path_projection(outputs)
    assert all(torch.isfinite(v).all()for v in result.values())
    if value > 0:assert result['first_turn_logits'][0,4] > result['first_turn_logits'][0,0]
    else:assert (result['first_turn_logits'] < 0).all()
