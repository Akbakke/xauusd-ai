"""Fixed integrated S/F plus masked structure objective arithmetic."""
import numpy as np
import pytest
import torch

from gx1.contracts.market_state_ta_integrated_model_v1 import masked_structure_hit_sums
from gx1.contracts.market_state_ta_integrated_objective_v1 import (
    STRUCTURE_WEIGHT, contract, integrated_loss,
)
from gx1.contracts.market_state_time_query_model_v2 import factorized_log_probabilities
from gx1.contracts.market_state_time_query_native_F_objective_v1 import combined_loss
from gx1.contracts.market_state_time_query_target_v1 import NATIVE_K


def _inputs():
    state = torch.randn(3, 5, 2, dtype=torch.float32, requires_grad=True)
    future = torch.randn(3, 5, 2, dtype=torch.float32, requires_grad=True)
    structure = torch.randn(3, 2, dtype=torch.float32, requires_grad=True)
    output = {'state_activity_side_logits': state,
              'state_log_probs': factorized_log_probabilities(state),
              'future_activity_side_logits': future,
              'future_log_probs': factorized_log_probabilities(future),
              'm5_structure_hit_logits': structure}
    allowed = np.array([[1, 4, 1, 4, 1], [4, 1, 4, 1, 4],
                        [2, 5, 7, 1, 4]], dtype=np.uint8)
    truth = {'allowed': allowed, 'eligible': np.ones((3, 5), dtype=np.bool_),
             'mature': np.ones((3, 5), dtype=np.bool_)}
    hits = np.array([[True, False], [False, True], [False, False]], dtype=np.bool_)
    observed = np.array([[True, True], [False, True], [False, False]], dtype=np.bool_)
    return output, truth, hits, observed, torch.tensor([NATIVE_K] * 3, dtype=torch.int64)


def test_integrated_loss_equals_bound_components_and_masks_unknown_gradients():
    output, truth, hits, observed, query = _inputs()
    report = integrated_loss(model_output=output, state_truth=truth,
        future_truth=truth, state_query_k=query,
        structure_hit=hits, structure_observed=observed)
    sf = combined_loss(state_raw=output['state_activity_side_logits'],
        future_raw=output['future_activity_side_logits'],
        state_truth=truth, future_truth=truth, state_query_k=query,
        future_weight=1.0, ta_only=True, dedicated_m5_side=True,
        dedicated_non_m5_side=True, dedicated_tf_activity=True,
        direct_tf_hidden=True, m5_equal_observation=True, fold_id=2)
    structural = masked_structure_hit_sums(output['m5_structure_hit_logits'],
        torch.from_numpy(hits), torch.from_numpy(observed))
    expected_structure = (structural['loss_sums'] /
                          structural['observed_counts'].clamp(min=1)).mean()
    assert torch.equal(report['S_F_loss'], sf['loss'])
    assert torch.equal(report['structure_loss'], expected_structure)
    assert torch.equal(report['loss'], sf['loss'] + STRUCTURE_WEIGHT * expected_structure)
    assert report['structure_observed_counts'].tolist() == [1, 2]
    assert report['contract_sha256'] == contract()['contract_sha256']
    report['loss'].backward()
    gradient = output['m5_structure_hit_logits'].grad
    assert gradient[1, 0] == gradient[2, 0] == gradient[2, 1] == 0
    assert gradient[0, 0] != 0 and gradient[0, 1] != 0 and gradient[1, 1] != 0
    assert torch.count_nonzero(output['state_activity_side_logits'].grad)
    assert torch.count_nonzero(output['future_activity_side_logits'].grad)


def test_integrated_loss_rejects_unobserved_positive_and_broken_factorization():
    output, truth, hits, observed, query = _inputs()
    hits[1, 0] = True
    with pytest.raises(ValueError, match='STRUCTURE'):
        integrated_loss(model_output=output, state_truth=truth, future_truth=truth,
                        state_query_k=query, structure_hit=hits,
                        structure_observed=observed)
    hits[1, 0] = False
    output['state_log_probs'] = output['state_log_probs'] + 1
    with pytest.raises(ValueError, match='FACTOR_PROBABILITIES'):
        integrated_loss(model_output=output, state_truth=truth, future_truth=truth,
                        state_query_k=query, structure_hit=hits,
                        structure_observed=observed)


def test_structure_readout_uses_bool_known_labels():
    from gx1.audit.run_market_state_ta_integrated_fold2_fit_v1 import structure_readout

    logits = np.array([[2.0, -2.0], [-2.0, 2.0], [100.0, -100.0]], dtype=np.float32)
    hit = np.array([[True, False], [False, True], [False, False]], dtype=bool)
    observed = np.array([[True, True], [True, True], [False, False]], dtype=bool)
    result = structure_readout(logits, hit, observed, np.array([.5, .5]))
    assert result['high']['observed'] == result['low']['observed'] == 2
    assert result['high']['auc'] == result['low']['auc'] == 1.0
    assert result['high']['hit'] == result['low']['hit'] == 1
    assert result['high']['brier'] < result['high']['prior_brier']


def _native_bar_truth():
    issues = np.array([1, 2, 3], dtype=np.int64) * 300_000_000_000
    validity = np.broadcast_to(issues[:, None] + 300_000_000_000, (3, 5)).copy()
    mature = validity < 1_200_000_000_000
    target_rows = np.full((3, 5), -1, dtype=np.int64)
    target_rows[:2] = [[2] * 5, [3] * 5]
    target_rows[:2, 1:] = 2
    previous = mature.copy()
    open_known = np.zeros((3, 5), dtype=np.bool_)
    open_known[:2, 1:] = True
    signs = np.array([[-1, 0, 1, -1, 0], [0, 1, -1, 0, 1], [0] * 5], dtype=np.int8)
    return {'issue_ns': issues, 'validity_ns': validity,
            'target_row': target_rows, 'target_present': np.ones((3, 5), dtype=np.bool_),
            'mature': mature, 'observed_previous': previous, 'eligible': mature.copy(),
            'open_known_at_issue': open_known, 'open_sign': signs, 'close_sign': signs.copy()}


def test_native_bar_loss_keeps_equality_masks_known_open_and_matches_proper_scores():
    from gx1.contracts.market_state_native_m5_targets_v1 import contract as target_contract
    from gx1.contracts.market_state_ta_integrated_objective_v1 import (
        native_bar_direction_loss, native_bar_direction_score_sums,
    )
    output = {key: torch.zeros(3, 5, 3, requires_grad=True)
              for key in ('open_logits', 'close_logits')}
    kwargs = {'model_output': output, 'truth': _native_bar_truth(), 'fold_upper_ns': 1_200_000_000_000,
              'target_contract_sha256': target_contract()['contract_sha256']}
    result = native_bar_direction_loss(**kwargs)
    assert result['counts']['open'].tolist() == [2, 0, 0, 0, 0]
    assert result['counts']['close'].tolist() == [2] * 5
    assert float(result['loss']) == pytest.approx(np.log(3))
    result['loss'].backward()
    assert torch.count_nonzero(output['open_logits'].grad[:, 1:]) == 0
    assert torch.count_nonzero(output['close_logits'].grad[-1]) == 0
    assert output['close_logits'].grad[0, 1, 1] < 0  # equality is class 1
    score = native_bar_direction_score_sums(**kwargs)['per_task']
    assert score['open']['M5']['count'] == 2
    assert score['open_known']['H4']['count'] == 2
    assert score['close']['H4']['count'] == 2
    assert score['close']['H4']['unique_target_rows'] == 1
    assert score['close']['H4']['max_logit_ties'] == 2
    assert score['close']['H4']['log_loss_sum'] == pytest.approx(2 * np.log(3))
    assert score['close']['H4']['brier_sum'] == pytest.approx(4 / 3)
    assert np.asarray(score['close']['H4']['confusion_truth_by_prediction']).sum() == 2


def test_native_bar_objective_rejects_old_target_identity_and_false_maturity():
    from gx1.contracts.market_state_native_m5_targets_v1 import contract as target_contract
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_bar_direction_loss
    output = {key: torch.zeros(3, 5, 3) for key in ('open_logits', 'close_logits')}
    kwargs = {'model_output': output, 'truth': _native_bar_truth(), 'fold_upper_ns': 1_200_000_000_000,
              'target_contract_sha256': '0' * 64}
    with pytest.raises(ValueError, match='TARGET_CONTRACT'):
        native_bar_direction_loss(**kwargs)
    kwargs['target_contract_sha256'] = target_contract()['contract_sha256']
    kwargs['truth']['mature'][0, 0] = False
    with pytest.raises(ValueError, match='OBSERVABILITY'):
        native_bar_direction_loss(**kwargs)


def test_native_train_prior_uses_three_classes_predictive_masks_and_issue_weighting():
    from copy import deepcopy
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    from gx1.contracts.market_state_native_m5_targets_v1 import contract as target_contract
    truth=_native_bar_truth();before=deepcopy(truth)
    prior=owner.fit_native_bar_train_prior(truth=truth,fold_upper_ns=1_200_000_000_000,
        target_contract_sha256=target_contract()['contract_sha256'])
    assert owner.require_native_bar_train_prior(prior)==prior
    assert prior['per_task']['close']['M5']['class_counts']==[1,1,0]
    assert prior['per_task']['close']['M5']['probabilities']==[.4,.4,.2]
    assert prior['per_task']['close']['M15']['count']==2
    assert prior['per_task']['close']['M15']['unique_target_rows']==1
    assert prior['per_task']['open']['M5']['class_counts']==[1,1,0]
    for tf in ('M15','H1','H4','D1'):
        cell=prior['per_task']['open'][tf]
        assert cell['count']==0 and cell['class_counts']==[0,0,0]
        assert cell['probabilities']==[1/3]*3 and cell['train_observations_available']is False
    for key in truth:np.testing.assert_array_equal(truth[key],before[key])
    logits=owner.native_bar_train_prior_logits(prior,rows=3)
    assert all(value.dtype==np.float32 and value.shape==(3,5,3) and np.isfinite(value).all()for value in logits.values())
    scores=owner.native_bar_direction_score_sums(model_output=logits,truth=truth,
        fold_upper_ns=1_200_000_000_000,target_contract_sha256=target_contract()['contract_sha256'])['per_task']
    assert scores['close']['M5']['log_loss_sum']==pytest.approx(-2*np.log(.4),abs=1e-7)
    assert scores['close']['M5']['brier_sum']==pytest.approx(1.12,abs=1e-7)
    assert scores['close']['M15']['unique_target_rows']==1
    assert scores['open']['H4']['count']==0 and scores['open_known']['H4']['count']==2


def test_native_train_prior_is_frozen_for_control_and_rejects_unmatched_or_future_fit():
    from copy import deepcopy
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_TRAIN_FIT_CUTOFF_NS
    from gx1.contracts.market_state_native_m5_targets_v1 import contract as target_contract
    truth=_native_bar_truth();target_sha=target_contract()['contract_sha256']
    prior=owner.fit_native_bar_train_prior(truth=truth,fold_upper_ns=1_200_000_000_000,
        target_contract_sha256=target_sha);before=deepcopy(prior)
    control=deepcopy(truth);control['issue_ns']+=1_200_000_000_000;control['validity_ns']+=1_200_000_000_000
    control['target_row'][control['mature']]+=100
    control['open_sign']*=-1;control['close_sign']*=-1
    score=owner.native_bar_direction_score_sums(model_output=owner.native_bar_train_prior_logits(prior,rows=3),
        truth=control,fold_upper_ns=2_400_000_000_000,target_contract_sha256=target_sha)
    assert score['per_task']['close']['M5']['count']==2 and prior==before
    with pytest.raises(ValueError,match='TRAIN_CUTOFF_OR_AXIS'):
        owner.fit_native_bar_train_prior(truth=truth,fold_upper_ns=NATIVE_M5_TRAIN_FIT_CUTOFF_NS+300_000_000_000,
            target_contract_sha256=target_sha)
    with pytest.raises(ValueError,match='TARGET_CONTRACT'):
        owner.fit_native_bar_train_prior(truth=truth,fold_upper_ns=1_200_000_000_000,target_contract_sha256='0'*64)
    bad=deepcopy(prior);bad['per_task']['close']['M5']['probabilities']=[1/3]*3
    with pytest.raises(ValueError,match='FIXED_LAPLACE_ONE'):owner.require_native_bar_train_prior(bad)
    bad=deepcopy(prior);bad['fit_population']['scope']='CONTROL'
    with pytest.raises(ValueError,match='POPULATION'):owner.require_native_bar_train_prior(bad)
    bad_truth={key:value[::-1].copy()for key,value in truth.items()}
    with pytest.raises(ValueError,match='ISSUE_ORDER'):
        owner.fit_native_bar_train_prior(truth=bad_truth,fold_upper_ns=1_200_000_000_000,target_contract_sha256=target_sha)


def _native_noise_truth_fixture():
    from gx1.contracts.market_state_native_m5_targets_v1 import noise_margin_dataset_contract
    spec=noise_margin_dataset_contract(.3);truth=_native_bar_truth();shape=truth['target_row'].shape
    truth['open_sign'][0,0]=0;truth['close_sign'][0,2]=0
    truth.update(m5_count=truth['mature'].astype(np.int64),source_gap=np.zeros(shape,np.bool_),
        noise_atr14_asof=np.ones(shape,np.float64),
        noise_atr_asof_row=np.broadcast_to(np.arange(3,dtype=np.int64)[:,None],shape).copy(),
        noise_atr_asof_available_ns=np.broadcast_to(truth['issue_ns'][:,None],shape).copy(),
        noise_margin_contract=spec['noise_margin_contract'])
    truth['noise_atr14_asof'][0,[0,2]]=np.nan
    truth['noise_margin_price']=.3*truth['noise_atr14_asof']
    for task in ('open','close'):
        delta=truth[task+'_sign'].astype(np.float64)*np.array([.2,.5,1.])[:,None]
        delta[~truth['eligible']]=np.nan
        truth['noise_'+task+'_delta']=delta
        sign=np.zeros(shape,np.int8);sign[1]=truth[task+'_sign'][1]
        truth['noise_'+task+'_sign']=sign
        known=truth['eligible'].copy();known[0,0 if task=='close'else 2]=False
        truth['noise_'+task+'_known']=known
        truth['noise_'+task+'_eligible']=known.copy()if task=='close'else known&~truth['open_known_at_issue']
    return truth,spec


def test_noise_objective_prior_and_score_use_per_task_masks_and_neutral_class():
    from copy import deepcopy
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    truth,spec=_native_noise_truth_fixture();before=deepcopy(truth)
    output={key:torch.zeros(3,5,3,requires_grad=True)for key in ('open_logits','close_logits')}
    args={'truth':truth,'fold_upper_ns':1_200_000_000_000,
        'target_contract_sha256':spec['contract_sha256'],'target_contract':spec}
    result=owner.native_bar_direction_loss(model_output=output,**args)
    assert result['counts']['open'].tolist()==[2,0,0,0,0]
    assert result['counts']['close'].tolist()==[1,2,2,2,2]
    assert float(result['loss'])==pytest.approx(np.log(3))
    result['loss'].backward()
    assert torch.count_nonzero(output['close_logits'].grad[0,0])==0
    assert output['open_logits'].grad[0,0,1]<0  # Exact zero is known without ATR.
    assert torch.count_nonzero(output['open_logits'].grad[:,1:])==0
    assert torch.count_nonzero(output['close_logits'].grad[2])==0
    score=owner.native_bar_direction_score_sums(model_output=output,**args)
    assert score['class_names']==['DOWN','NEUTRAL_NET','UP']
    assert score['per_task']['close']['M15']['unique_target_rows']==1
    assert score['per_task']['open_known']['H1']['count']==1
    assert score['per_task']['close']['M5']['brier_sum']==pytest.approx(2/3)
    prior=owner.fit_native_bar_train_prior(**args)
    assert prior['per_task']['close']['M5']['class_counts']==[0,1,0]
    assert prior['per_task']['open']['M5']['class_counts']==[0,2,0]
    assert prior['per_task']['close']['M15']['class_counts']==[0,1,1]
    assert prior['per_task']['open']['D1']['train_observations_available']is False
    assert owner.require_native_bar_train_prior(prior,target_contract=spec)==prior
    logits=owner.native_bar_train_prior_logits(prior,rows=3,target_contract=spec)
    scored=owner.native_bar_direction_score_sums(model_output=logits,**args)
    assert scored['class_names_sha256']==prior['class_names_sha256']
    assert scored['per_task']['close']['M5']['log_loss_sum']==pytest.approx(np.log(2),abs=1e-7)
    for name,value in before.items():
        if isinstance(value,np.ndarray):assert truth[name].tobytes()==value.tobytes()
        else:assert truth[name]==value


@pytest.mark.parametrize('field,index,value,reason',[
    ('noise_close_known',(0,0),True,'MASKS_close'),
    ('noise_close_sign',(1,1),0,'SIGNS_close'),
    ('noise_open_eligible',(0,1),True,'MASKS_open'),
    ('noise_atr_asof_available_ns',(0,0),600_000_000_000,'ATR_ASOF'),
    ('noise_margin_price',(1,1),.2,'MARGIN_VALUES'),
    ('noise_close_delta',(2,0),0.,'IMMATURE_DELTA_close'),
])
def test_noise_objective_rejects_false_labels_masks_future_scale_and_uncensored_tail(field,index,value,reason):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    truth,spec=_native_noise_truth_fixture();truth[field][index]=value
    output={key:torch.zeros(3,5,3)for key in ('open_logits','close_logits')}
    with pytest.raises(ValueError,match='NOISE_'+reason):
        owner.native_bar_direction_loss(model_output=output,truth=truth,fold_upper_ns=1_200_000_000_000,
            target_contract_sha256=spec['contract_sha256'],target_contract=spec)


def test_noise_contract_prior_and_raw_defaults_never_alias_equal_or_other_margin():
    from copy import deepcopy
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    from gx1.contracts.market_state_native_m5_targets_v1 import noise_margin_dataset_contract,contract
    truth,spec=_native_noise_truth_fixture();upper=1_200_000_000_000
    raw=owner.fit_native_bar_train_prior(truth=truth,fold_upper_ns=upper,target_contract_sha256=contract()['contract_sha256'])
    prior=owner.fit_native_bar_train_prior(truth=truth,fold_upper_ns=upper,
        target_contract_sha256=spec['contract_sha256'],target_contract=spec)
    assert owner.native_bar_objective_contract()==owner.native_bar_objective_contract(target_contract=None)
    assert owner.native_bar_train_prior_contract()==owner.native_bar_train_prior_contract(target_contract=None)
    assert 'class_names'not in raw and 'target_contract'not in raw
    assert raw['target_contract_sha256']!=prior['target_contract_sha256']
    for value,target in ((raw,spec),(prior,None),(prior,noise_margin_dataset_contract(.5))):
        with pytest.raises(ValueError,match='NATIVE_BAR_TRAIN_PRIOR_'):
            owner.require_native_bar_train_prior(value,target_contract=target)
    bad=deepcopy(prior);bad['class_names'][1]='FLAT'
    with pytest.raises(ValueError,match='NOISE_IDENTITY'):owner.require_native_bar_train_prior(bad,target_contract=spec)
    bad=deepcopy(prior);bad['per_task']['close']['M5']['probabilities']=[.5,.25,.25]
    with pytest.raises(ValueError,match='FIXED_LAPLACE_ONE'):owner.require_native_bar_train_prior(bad,target_contract=spec)
    output={key:torch.zeros(3,5,3)for key in ('open_logits','close_logits')}
    with pytest.raises(ValueError,match='NOISE_TARGET_CONTRACT'):
        owner.native_bar_direction_loss(model_output=output,truth=truth,fold_upper_ns=upper,
            target_contract_sha256=contract()['contract_sha256'],target_contract=spec)
    with pytest.raises(ValueError,match='TARGET_CONTRACT'):
        owner.native_bar_direction_loss(model_output=output,truth=truth,fold_upper_ns=upper,
            target_contract_sha256=spec['contract_sha256'])


def _future_state_inputs():
    from gx1.contracts.market_state_native_m5_targets_v1 import fully_future_state_contract
    spec = fully_future_state_contract()
    tick = 300_000_000_000
    issues = np.arange(1, 4, dtype=np.int64) * tick
    duration = np.asarray([spec['tf_duration_ns'][tf] for tf in spec['timeframes']], np.int64)
    origin = np.asarray([spec['tf_origin_ns'][tf] for tf in spec['timeframes']], np.int64)
    starts = ((issues[:, None] - origin + duration - 1) // duration) * duration + origin
    cutoff = 2 * int(duration.max()) + tick
    known = np.ones((3, 5), dtype=np.bool_)
    active = np.array([[True] * 5, [False] * 5, [True] * 5], dtype=np.bool_)
    side_known = np.zeros((3, 5), dtype=np.bool_)
    side_known[2] = True
    side_up = np.zeros((3, 5), dtype=np.bool_)
    side_up[2] = [True, False, True, False, True]
    truth = {'issue_ns': issues, 'target_start_ns': starts, 'validity_ns': starts + duration,
        'target_present': known.copy(), 'mature': known.copy(), 'nominal_complete': known.copy(),
        'state_window_complete': known.copy(), 'partial_range_active': np.zeros((3, 5), np.bool_),
        'activity_known': known.copy(), 'activity': active, 'side_known': side_known,
        'side_up': side_up}
    output = {key: torch.zeros(3, 5, dtype=torch.float32, requires_grad=True)
              for key in ('activity_logits', 'side_logits')}
    return {'model_output': output, 'truth': truth, 'fold_upper_ns': cutoff,
            'target_contract': spec}


def test_native_future_state_partial_likelihood_factorization_and_score_support():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    kwargs = _future_state_inputs()
    output = kwargs['model_output']
    logp = owner.native_future_state_log_probabilities(model_output=output,
        target_contract=kwargs['target_contract'])
    np.testing.assert_allclose(logp.detach().exp().numpy(),
        np.broadcast_to([.25, .5, .25], (3, 5, 3)), atol=1e-7)
    result = owner.native_future_state_loss(**kwargs)
    assert result['count'] == 15 and result['skip_update'] is False
    assert result['counts']['activity'].tolist() == [3] * 5
    assert result['counts']['side'].tolist() == [1] * 5
    assert float(result['loss']) == pytest.approx(20 * np.log(2) / 15)
    report = owner.native_future_state_score_sums(**kwargs)['per_tf']
    assert sum(cell['partial_log_loss_sum'] for cell in report.values()) == pytest.approx(
        float(result['loss']) * result['count'], abs=1e-6)
    assert sum(cell['activity']['brier_sum'] for cell in report.values()) == 15 / 4
    assert sum(cell['side']['brier_sum'] for cell in report.values()) == 5 / 4
    assert sum(cell['three_class']['count'] for cell in report.values()) == 10
    assert sum(cell['three_class']['brier_sum'] for cell in report.values()) == pytest.approx(6.25)
    assert report['D1']['activity']['unique_target_starts'] == 1
    result['loss'].backward()
    assert torch.count_nonzero(output['side_logits'].grad[:2]) == 0
    assert torch.count_nonzero(output['side_logits'].grad[2]) == 5


def test_native_future_state_unknown_side_has_zero_free_linear_parameter_gradient():
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    kwargs = _future_state_inputs()
    truth = kwargs['truth']
    truth['activity'][:] = True
    truth['side_known'][:] = False
    truth['side_up'][:] = False
    hidden = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    activity_head = torch.nn.Linear(4, 5)
    side_head = torch.nn.Linear(4, 5)
    with torch.no_grad():
        for head in (activity_head, side_head):
            head.weight.zero_()
            head.bias.zero_()
    kwargs['model_output'] = {'activity_logits': activity_head(hidden), 'side_logits': side_head(hidden)}
    result = native_future_state_loss(**kwargs)
    result['loss'].backward()
    assert torch.count_nonzero(activity_head.weight.grad) == activity_head.weight.numel()
    assert torch.count_nonzero(activity_head.bias.grad) == activity_head.bias.numel()
    assert torch.equal(side_head.weight.grad, torch.zeros_like(side_head.weight))
    assert torch.equal(side_head.bias.grad, torch.zeros_like(side_head.bias))


def test_native_future_state_all_unknown_skips_and_keeps_both_gradients_zero():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    kwargs = _future_state_inputs()
    for key in ('activity_known', 'activity', 'side_known', 'side_up'):
        kwargs['truth'][key][:] = False
    result = owner.native_future_state_loss(**kwargs)
    assert result['count'] == 0 and result['skip_update'] is True
    assert float(result['loss']) == 0
    result['loss'].backward()
    assert all(torch.equal(value.grad, torch.zeros_like(value))
               for value in kwargs['model_output'].values())
    report = owner.native_future_state_score_sums(**kwargs)['per_tf']
    assert all(cell['activity']['count'] == cell['side']['count'] ==
               cell['three_class']['count'] == 0 for cell in report.values())


@pytest.mark.parametrize('field,value', [
    ('activity_logits', torch.zeros(3, 5, dtype=torch.float64)),
    ('side_logits', torch.zeros(3, 4)),
    ('side_logits', torch.full((3, 5), float('nan'))),
])
def test_native_future_state_rejects_invalid_primitive_logits(field, value):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    kwargs = _future_state_inputs()
    kwargs['model_output'][field] = value
    with pytest.raises(ValueError, match='LOGITS'):
        native_future_state_loss(**kwargs)


@pytest.mark.parametrize('case', ['false_maturity', 'past_start', 'wrong_duration',
    'unknown_activity_value', 'uncertified_side_value', 'side_on_flat', 'incomplete_activity',
    'wrong_dtype', 'missing_axis', 'target_contract'])
def test_native_future_state_rejects_false_axes_masks_and_contract(case):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    kwargs = _future_state_inputs()
    truth = kwargs['truth']
    if case == 'false_maturity': truth['mature'][0, 0] = False
    elif case == 'past_start': truth['target_start_ns'][0, 0] = 0
    elif case == 'wrong_duration': truth['validity_ns'][0, 0] += 300_000_000_000
    elif case == 'unknown_activity_value': truth['activity_known'][0, 0] = False
    elif case == 'uncertified_side_value': truth['side_up'][0, 0] = True
    elif case == 'side_on_flat': truth['side_known'][1, 0] = True
    elif case == 'incomplete_activity':
        truth['nominal_complete'][0, 0] = False
        truth['state_window_complete'][0, 0] = False
    elif case == 'wrong_dtype': truth['activity'] = truth['activity'].astype(np.int8)
    elif case == 'missing_axis': del truth['target_start_ns']
    elif case == 'target_contract': kwargs['target_contract']['contract_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        native_future_state_loss(**kwargs)


def test_native_future_state_prior_uses_separate_train_support_and_frozen_output():
    from copy import deepcopy
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    kwargs = _future_state_inputs()
    truth = kwargs['truth']
    truth['activity_known'][:, 3] = False
    truth['activity'][:, 3] = False
    truth['side_known'][:, 3] = False
    truth['side_up'][:, 3] = False
    before = deepcopy(truth)
    fit_kwargs = {key: kwargs[key] for key in ('truth', 'fold_upper_ns', 'target_contract')}
    prior = owner.fit_native_future_state_train_prior(**fit_kwargs)
    assert owner.require_native_future_state_train_prior(prior,
        target_contract=kwargs['target_contract']) == prior
    assert prior['per_task']['activity']['M5']['class_counts'] == [1, 2]
    assert prior['per_task']['activity']['M5']['probabilities'] == [.4, .6]
    assert prior['per_task']['side']['M5']['class_counts'] == [0, 1]
    assert prior['per_task']['side']['M5']['probabilities'] == [1/3, 2/3]
    for task in ('activity', 'side'):
        assert prior['per_task'][task]['H4']['fit_status'] == 'UNFITTED'
        assert prior['per_task'][task]['H4']['probabilities'] == [.5, .5]
    for key in before: np.testing.assert_array_equal(truth[key], before[key])
    output = owner.native_future_state_train_prior_logits(prior, rows=3,
        target_contract=kwargs['target_contract'])
    assert all(value.dtype == torch.float32 and value.shape == (3, 5)
               and bool(torch.isfinite(value).all()) for value in output.values())
    score = owner.native_future_state_score_sums(**{**kwargs, 'model_output': output})
    assert score['per_tf']['M5']['partial_log_loss_sum'] == pytest.approx(
        -2*np.log(.6)-np.log(.4)-np.log(2/3), abs=1e-6)
    frozen = deepcopy(prior)
    truth['side_up'][2, 0] = False
    owner.native_future_state_score_sums(**{**kwargs, 'model_output': output})
    assert prior == frozen
    broken = deepcopy(prior)
    broken['per_task']['side']['M5']['probabilities'] = [.5, .5]
    with pytest.raises(ValueError, match='PRIOR_LAPLACE_ONE'):
        owner.require_native_future_state_train_prior(broken, target_contract=kwargs['target_contract'])
    broken = deepcopy(prior)
    broken['fit_population']['scope'] = 'CONTROL'
    with pytest.raises(ValueError, match='PRIOR_POPULATION'):
        owner.require_native_future_state_train_prior(broken, target_contract=kwargs['target_contract'])


def test_native_future_state_prior_rejects_later_fit_and_duplicate_issues():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as owner
    from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_TRAIN_FIT_CUTOFF_NS
    kwargs = _future_state_inputs()
    fit_kwargs = {key: kwargs[key] for key in ('truth', 'fold_upper_ns', 'target_contract')}
    with pytest.raises(ValueError, match='PRIOR_TRAIN_CUTOFF'):
        owner.fit_native_future_state_train_prior(**{**fit_kwargs,
            'fold_upper_ns': NATIVE_M5_TRAIN_FIT_CUTOFF_NS + 300_000_000_000})
    kwargs['truth']['issue_ns'][1] = kwargs['truth']['issue_ns'][0]
    with pytest.raises(ValueError, match='PRIOR_ISSUE_ORDER'):
        owner.fit_native_future_state_train_prior(**fit_kwargs)


def test_native_future_state_rejects_off_phase_h4_and_d1_bars():
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    for j in (3, 4):
        kwargs = _future_state_inputs()
        kwargs['truth']['target_start_ns'][0, j] += 300_000_000_000
        kwargs['truth']['validity_ns'][0, j] += 300_000_000_000
        with pytest.raises(ValueError, match='OBSERVABILITY'):
            native_future_state_loss(**kwargs)


def test_native_future_state_partial_positive_is_activity_only_and_needs_certificate():
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    kwargs = _future_state_inputs()
    truth = kwargs['truth']
    truth['nominal_complete'][0] = False
    truth['state_window_complete'][0] = False
    truth['partial_range_active'][0] = True
    out = native_future_state_loss(**kwargs)
    out['loss'].backward()
    assert out['count'] == 15
    assert torch.count_nonzero(kwargs['model_output']['side_logits'].grad[0]) == 0
    truth['activity'][0, 0] = False
    with pytest.raises(ValueError, match='STATE_MASKS'):
        native_future_state_loss(**kwargs)



def _joint_objective_inputs(n=4, *, role='TRAIN'):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
    from gx1.contracts.market_state_native_m5_targets_v1 import fully_future_state_contract
    from gx1.contracts.native_future_state_provider_hlc_v1 import all_tf_provider_hlc_state_contract
    train, dev = all_tf_provider_hlc_state_contract(), fully_future_state_contract()
    spec = train if role == 'TRAIN' else dev
    tick = 300_000_000_000
    lower = int(np.datetime64('2021-01-04T12:00', 'ns').astype(np.int64))
    issues = lower + np.arange(n, dtype=np.int64)*tick
    duration = np.asarray([spec['tf_duration_ns'][tf] for tf in spec['timeframes']], np.int64)
    origin = np.asarray([spec['tf_origin_ns'][tf] for tf in spec['timeframes']], np.int64)
    starts = ((issues[:, None]-origin+duration-1)//duration)*duration+origin
    kinds = np.arange(n) % 4
    truth = {'issue_ns': issues, 'target_start_ns': starts, 'validity_ns': starts+duration,
        **{k: np.ones((n, 5), bool) for k in ('target_present', 'mature', 'nominal_complete', 'state_window_complete', 'activity_known')},
        'partial_range_active': np.zeros((n, 5), bool),
        'activity': np.repeat((kinds != 0)[:, None], 5, axis=1),
        'side_known': np.repeat((kinds >= 2)[:, None], 5, axis=1),
        'side_up': np.repeat((kinds == 3)[:, None], 5, axis=1)}
    if role == 'TRAIN':
        truth.update(state_hlc_observed=np.ones((n, 5), bool),
            provider_hlc_observed=np.tile(np.asarray([False, True, True, True, True]), (n, 1)),
            target_observation_certificate_ref={'path': '/synthetic/ALL_TF_CERT.json', 'sha256': 'a'*64,
                'target_contract_sha256': train['contract_sha256'],
                'source_binding_sha256': train['provider_hlc_source_binding_sha256']})
    output = {k: torch.zeros(n, 5, dtype=torch.float32, requires_grad=True)
              for k in ('activity_logits', 'certifiability_logits', 'side_logits')}
    output['joint_path_mean_atr'] = torch.zeros(n, 5, 7, dtype=torch.float32, requires_grad=True)
    output['joint_path_prediction_valid'] = torch.ones(n, 5, 7, dtype=torch.bool)
    target = torch.zeros(n, 5, 7, dtype=torch.float64)
    target[:, :, (3, 6)] = 1
    known = torch.ones(n, 5, 7, dtype=torch.bool)
    a_count = truth['activity_known'].sum(axis=0)
    c_count = (truth['activity_known'] & truth['activity']).sum(axis=0)
    s_count = truth['side_known'].sum(axis=0)
    return {'model_output': output, 'truth': truth, 'target_atr': target, 'target_known': known,
        'fold_upper_ns': int(np.datetime64('2026-01-01', 'ns').astype(np.int64)),
        'observation_contracts': {'TRAIN': train, 'DEV': dev},
        'fit_rms_atr': torch.ones(5, 7, dtype=torch.float64),
        'train_known_counts': torch.full((5, 7), n, dtype=torch.int64),
        'train_state_known_counts': torch.from_numpy(np.stack((a_count, c_count, s_count)).copy()),
        'train_M': n*40, 'fit_rows': n, 'nominal_batch_rows': 96}


class TestJointStatePathObjective:
    def test_F64_ACT_C_S_partial_NLL_and_four_geometry_probabilities(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs()
        packet = joint.joint_state_path_loss(**case)
        expected = 45*np.log(2.)+40
        assert packet['numerator'].dtype == torch.float64
        assert float(packet['numerator']) == pytest.approx(expected, rel=1e-14)
        assert float(packet['loss']) == pytest.approx((4/96)*expected/160, rel=1e-14)
        assert packet['observed_denominator'] == 160
        logp = joint.joint_state_path_log_probabilities(model_output=case['model_output'],
            observation_contracts=case['observation_contracts'], observation_role='TRAIN')
        np.testing.assert_allclose(logp.exp().detach().numpy(), np.tile([.5, .25, .125, .125], (4, 5, 1)), rtol=1e-14, atol=0)
        np.testing.assert_allclose(logp.exp().sum(-1).detach().numpy(), 1., rtol=1e-14, atol=0)

    def test_UNKNOWN_poison_is_indexed_out_and_direct_gradients_are_zero(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs()
        case['truth']['activity_known'][0] = False
        case['target_known'][0] = False; case['target_atr'][0] = np.nan
        with torch.no_grad():
            for key in ('activity_logits', 'certifiability_logits', 'side_logits', 'joint_path_mean_atr'):
                case['model_output'][key][0] = float('nan')
            case['model_output']['side_logits'][1] = float('nan')
        packet = joint.joint_state_path_loss(**case)
        assert bool(torch.isfinite(packet['loss']))
        packet['loss'].backward()
        for key in ('activity_logits', 'certifiability_logits', 'side_logits', 'joint_path_mean_atr'):
            assert torch.equal(case['model_output'][key].grad[0], torch.zeros_like(case['model_output'][key].grad[0]))
        assert torch.equal(case['model_output']['side_logits'].grad[1], torch.zeros(5))
        assert bool((case['model_output']['certifiability_logits'].grad[1] > 0).all())

    def test_unsupported_outputs_get_graph_connected_zero_while_supported_heads_update(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs()
        case['truth']['side_known'][:] = False; case['truth']['side_up'][:] = False
        case['target_known'][:] = False; case['target_atr'][:] = np.nan
        with torch.no_grad():
            case['model_output']['side_logits'][:] = float('nan')
            case['model_output']['joint_path_mean_atr'][:] = float('nan')
        packet = joint.joint_state_path_loss(**case)
        assert packet['optimizer_step_allowed'] and not packet['all_null_batch']
        packet['loss'].backward()
        for key in ('side_logits', 'joint_path_mean_atr'):
            gradient = case['model_output'][key].grad
            assert gradient is not None and torch.equal(gradient, torch.zeros_like(gradient))
        assert bool((case['model_output']['activity_logits'].grad != 0).all())

    def test_partial_ACTIVE_without_HLC_is_C_UNKNOWN_in_native_DEV(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs(role='DEV')
        truth = case['truth']; truth['state_window_complete'][1] = False
        truth['nominal_complete'][1] = False; truth['partial_range_active'][1] = True
        score = joint.joint_state_path_score_sums(model_output=case['model_output'], truth=truth,
            target_atr=case['target_atr'].numpy(), target_known=case['target_known'].numpy(),
            fold_upper_ns=case['fold_upper_ns'], observation_contracts=case['observation_contracts'],
            observation_role='DEV', fit_rms_atr=np.ones((5, 7)),
            train_prior_probability={k: [.5]*5 for k in ('A', 'C', 'S')})
        for cell in score['per_tf'].values():
            assert cell['binary']['A']['known_count'] == 4
            assert cell['binary']['C']['known_count'] == 2
            assert cell['geometry4']['count'] == 3
            assert cell['binary']['C']['AUC'] is None
        assert score['observation_contract_sha256'] == case['observation_contracts']['DEV']['contract_sha256']

    def test_TRAIN_v3_cannot_be_relabelled_from_DEV_native_flags(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs(role='DEV')
        spec = case['observation_contracts']['TRAIN']; truth = case['truth']
        truth.update(provider_hlc_observed=np.zeros((4, 5), bool),
            state_hlc_observed=truth['state_window_complete'].copy(),
            target_observation_certificate_ref={'path': '/synthetic/CERT.json', 'sha256': 'a'*64,
                'target_contract_sha256': spec['contract_sha256'],
                'source_binding_sha256': spec['provider_hlc_source_binding_sha256']})
        with pytest.raises(ValueError, match='^NATIVE_FUTURE_STATE_ALL_TF_PROVIDER_HLC_OBSERVABILITY$'):
            joint.joint_state_path_loss(**case)
        bad = dict(case['observation_contracts']); bad['TRAIN'] = bad['DEV']
        with pytest.raises(ValueError, match='^NATIVE_FUTURE_STATE_JOINT_TRAIN_V3_DEV_V1_NO_PROVIDER_ALIAS$'):
            joint.joint_state_path_objective_contract(observation_contracts=bad)

    def test_B96_tail22_and_whole_population_sums_use_one_frozen_M(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs(214); numerators = []; losses = []
        for start in (0, 96, 192):
            stop = min(start+96, 214)
            batch = dict(case)
            batch['model_output'] = {k: v[start:stop] for k, v in case['model_output'].items()}
            batch['truth'] = {k: v[start:stop] if isinstance(v, np.ndarray) else v for k, v in case['truth'].items()}
            batch['target_atr'] = case['target_atr'][start:stop]
            batch['target_known'] = case['target_known'][start:stop]
            packet = joint.joint_state_path_loss(**batch)
            numerators.append(float(packet['numerator'])); losses.append(float(packet['loss']))
            assert packet['frozen_TRAIN_M'] == case['train_M']
        score = joint.joint_state_path_score_sums(model_output=case['model_output'], truth=case['truth'],
            target_atr=case['target_atr'].numpy(), target_known=case['target_known'].numpy(),
            fold_upper_ns=case['fold_upper_ns'], observation_contracts=case['observation_contracts'],
            observation_role='TRAIN', fit_rms_atr=np.ones((5, 7)),
            train_prior_probability={k: [.5]*5 for k in ('A', 'C', 'S')})
        assert sum(numerators) == pytest.approx(score['numerator'], rel=1e-14)
        assert score['denominator'] == case['train_M'] == 214*40
        assert sum(losses) == pytest.approx((214/96)*score['objective'], rel=1e-14)

    def test_one_class_proper_scores_remain_defined_but_AUC_is_null(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs(1)
        score = joint.joint_state_path_score_sums(model_output=case['model_output'], truth=case['truth'],
            target_atr=case['target_atr'].numpy(), target_known=case['target_known'].numpy(),
            fold_upper_ns=case['fold_upper_ns'], observation_contracts=case['observation_contracts'],
            observation_role='TRAIN', fit_rms_atr=np.ones((5, 7)),
            train_prior_probability={k: [.5]*5 for k in ('A', 'C', 'S')})
        for cell in score['per_tf'].values():
            assert cell['binary']['A']['AUC'] is None and cell['binary']['A']['log_loss_mean'] is not None
            assert cell['binary']['C']['log_loss_mean'] is None
            assert cell['geometry4']['Brier_mean'] is not None
            assert all(v['AUC'] is None and v['log_loss_mean'] is not None for v in cell['geometry4']['per_class'].values())

    def test_wholly_UNKNOWN_skips_optimizer_and_preserves_zero_anchors(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs(1)
        case['fold_upper_ns'] = int(case['truth']['issue_ns'][0]+300_000_000_000)
        for key in ('mature', 'state_window_complete', 'activity_known', 'activity', 'side_known',
                    'side_up', 'state_hlc_observed', 'provider_hlc_observed'):
            case['truth'][key][:] = False
        case['train_state_known_counts'] = torch.ones((3, 5), dtype=torch.int64)
        case['target_known'][:] = False; case['target_atr'][:] = np.nan
        packet = joint.joint_state_path_loss(**case)
        assert packet['loss'] is None and packet['all_null_batch'] and not packet['optimizer_step_allowed']
        packet['zero_loss_anchor'].backward()
        for key in ('activity_logits', 'certifiability_logits', 'side_logits', 'joint_path_mean_atr'):
            assert torch.equal(case['model_output'][key].grad, torch.zeros_like(case['model_output'][key]))

    @pytest.mark.parametrize('fault', ['M', 'RMS', 'mean_order', 'validity_filter', 'head_dtype', 'path_mask'])
    def test_negative_loss_boundaries_are_fail_closed(self, fault):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as joint
        case = _joint_objective_inputs()
        if fault == 'M': case['train_M'] += int(case['train_state_known_counts'][1:].sum())
        elif fault == 'RMS': case['fit_rms_atr'][0, 0] = 0
        elif fault == 'mean_order':
            with torch.no_grad(): case['model_output']['joint_path_mean_atr'][0, 0, 2] = 1
        elif fault == 'validity_filter': case['model_output']['joint_path_prediction_valid'][0, 0, 0] = False
        elif fault == 'head_dtype': case['model_output']['activity_logits'] = case['model_output']['activity_logits'].double()
        else: case['target_known'][0, 0, 1] = False
        reasons = {'M': 'JOINT_GLOBAL_M_WITHOUT_C_S_PSEUDOCOUNTS', 'RMS': 'JOINT_FIXED_RMS',
            'mean_order': 'JOINT_CONTINUOUS_MAE_ORDER',
            'validity_filter': 'JOINT_NO_NUMERICAL_VALIDITY_TARGET_FILTER',
            'head_dtype': 'JOINT_OUTPUT_STORAGE', 'path_mask': 'JOINT_CONTINUOUS_AXES_COMMON_PATH_MASK'}
        with pytest.raises(ValueError, match='^NATIVE_FUTURE_STATE_' + reasons[fault] + '$'):
            joint.joint_state_path_loss(**case)


# Explicit full-day direction candidate; existing joint50 examples above are reused.
def _direction_path_truth(n=4):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    tick=300_000_000_000;issues=(np.arange(n,dtype=np.int64)+1)*tick
    state_width=len(objective.DIRECTION_PATH_STATE_HORIZONS);increment_width=len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)
    kinds=np.arange(n)%4;active=np.broadcast_to((kinds>=2)[:,None,None],(n,5,state_width)).copy()
    up=np.broadcast_to((kinds%2==1)[:,None,None],(n,5,state_width)).copy()
    sign=np.zeros((n,increment_width),np.int8);sign[:,:2]=1;sign[:,2:4]=-1
    truth={'issue_ns':issues,'source_rows':np.arange(n,dtype=np.int64),
        'endpoint_source_rows':np.arange(n,dtype=np.int64)[:,None]+np.asarray(objective.DIRECTION_PATH_STATE_HORIZONS)[None]//5,
        'state_activity':active,'state_activity_known':np.ones((n,5,state_width),bool),'state_up':up,
        'state_direction_known':np.ones((n,5,state_width),bool),'first_event_observed':np.zeros((n,5),bool),
        'first_event_time_ns':np.full((n,5),-1,np.int64),'first_event_source_rows':np.full((n,5),-1,np.int64),
        'first_event_id':np.full((n,5),b'',dtype='S64'),
        'risk_known_through_ns':np.broadcast_to(issues[:,None]+288*tick,(n,5)).copy(),
        'issue_direction_known':np.ones((n,5),bool),'increment_sign':sign,
        'increment_known':np.ones((n,increment_width),bool),'increment_move_price':sign.astype(np.float64),
        'current_activity':np.zeros((n,5),bool),'current_activity_known':np.ones((n,5),bool),
        'current_up':np.zeros((n,5),bool),'current_direction_known':np.ones((n,5),bool),
        'current_increment_sign':np.ones(n,np.int8),'current_increment_known':np.ones(n,bool)}
    for row in range(min(n,2)):
        truth['first_event_observed'][row]=True;truth['first_event_time_ns'][row]=issues[row]+(row+1)*tick
        truth['first_event_source_rows'][row]=row+row+1
        for j in range(5):truth['first_event_id'][row,j]=f'event-{row}-{j}'.encode()
    return truth


def _direction_path_metadata(truth,base_m=None):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    n=len(truth['issue_ns']);headers=objective._direction_path_array_headers(truth)
    base={'contract_sha256':'c'*64,'global_TRAIN_M':n*40 if base_m is None else base_m}
    task=objective._native_prior_seal({'schema_version':objective.DIRECTION_PATH_SCHEMA+'_task',
        'model_function':objective.DIRECTION_PATH_MODEL_FUNCTION,'target_contract':objective._direction_path_target_contract(),
        'base_joint_task_contract_sha256':'a'*64,'base_joint_target_certificate_sha256':'b'*64,
        'base_joint_fit_statistics_sha256':base['contract_sha256'],'rows':n,'lower_ns':int(truth['issue_ns'][0]),
        'fit_cutoff_ns':int(truth['issue_ns'][-1]+2*86400_000_000_000),
        'issue_ns_sha256':headers['issue_ns']['sha256'],'source_rows_sha256':headers['source_rows']['sha256'],
        'source_refs':{k:{'path':'/synthetic/'+k+'.json','sha256':'d'*64} for k in
            ('native_source','direction_path_target_arrays','direction_path_target_certificate')},
        'array_headers':headers,'timeframes':list(objective.TIMEFRAMES),'nominal_batch_rows':96,'training_admitted':False})
    stats=objective.direction_path_fit_statistics(direction_truth=truth,direction_path_task_contract=task,base_joint_fit_statistics=base,chunk_rows=2)
    return task,stats,base


def _direction_path_outputs(n=4,value=0.):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    return {k:torch.full((n,*shape),value,dtype=torch.float64,requires_grad=True)
        for k,shape in zip(objective.DIRECTION_PATH_LOGIT_KEYS,objective._DIRECTION_PATH_SHAPES)}


def test_direction_path_uniform_loss_matches_independent_closed_form_and_single_counts():
    import math
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth();task,stats,_=_direction_path_metadata(truth);out=_direction_path_outputs()
    sums=objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=task['fit_cutoff_ns'])
    # Four known states:1/4; events at bins1,2,then two complete288-bin survivals.
    assert float(sums['state_sum'])==pytest.approx(4*5*len(objective.DIRECTION_PATH_STATE_HORIZONS)*math.log(4))
    assert float(sums['hazard_sum'])==pytest.approx(5*(1+2+288+288)*math.log(2))
    assert float(sums['increment_sum'])==pytest.approx(4*(4*math.log(4)+(len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)-4)*math.log(2)))
    assert int(sums['support_counts']['state_union_known_counts'].sum())==4*5*len(objective.DIRECTION_PATH_STATE_HORIZONS)
    assert int(sums['support_counts']['hazard_risk_counts'].sum())==5*579
    assert int(sums['support_counts']['increment_known_counts'].sum())==4*len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)
    assert stats['global_TRAIN_M']==160+4*5*len(objective.DIRECTION_PATH_STATE_HORIZONS)+5*579+4*len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)


def test_direction_path_unknown_side_has_zero_direct_gradient_but_activity_is_positive():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth();truth['state_direction_known'][:]=False;truth['state_up'][:]=False
    out=_direction_path_outputs();packet=objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=10**15)
    packet['numerator'].backward()
    assert torch.count_nonzero(out[objective.DIRECTION_PATH_LOGIT_KEYS[0]].grad)>0
    assert torch.count_nonzero(out[objective.DIRECTION_PATH_LOGIT_KEYS[1]].grad)==0
    assert torch.count_nonzero(out[objective.DIRECTION_PATH_LOGIT_KEYS[2]].grad)==0


def test_direction_path_direction_only_is_exact_marginal_and_all_unknown_has_graph_zero():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth();truth['state_activity_known'][:]=False;truth['state_activity'][:]=False
    out=_direction_path_outputs(value=1.7);packet=objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=10**15)
    logs=objective.direction_path_log_probabilities(model_output=out)['state_log_probabilities']
    wanted=-torch.where(torch.from_numpy(truth['state_up']),torch.logsumexp(logs[...,[1,3]],-1),torch.logsumexp(logs[...,[0,2]],-1)).sum()
    assert torch.equal(packet['state_sum'],wanted)
    truth['state_direction_known'][:]=False;truth['state_up'][:]=False;truth['increment_known'][:]=False;truth['increment_sign'][:]=0
    truth['increment_move_price'][:]=np.nan;truth['issue_direction_known'][:]=False;truth['current_direction_known'][:]=False
    truth['risk_known_through_ns'][:]=-1;truth['first_event_observed'][:]=False;truth['first_event_time_ns'][:]=-1
    truth['first_event_source_rows'][:]=-1;truth['first_event_id'][:]=b''
    out=_direction_path_outputs();packet=objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=10**15)
    packet['numerator'].backward();assert float(packet['numerator'])==0.
    assert all(v.grad is not None and torch.count_nonzero(v.grad)==0 for v in out.values())


def test_direction_path_hazard_is_normalized_monotone_and_stable_at_extreme_logits():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    for value in (-1000.,0.,1000.):
        decoded=objective.direction_path_log_probabilities(model_output=_direction_path_outputs(value=value))
        event=decoded['hazard_log_event_probability'].exp();survival=decoded['hazard_log_survival'].exp()
        assert torch.allclose(event.sum(-1)+survival[...,-1],torch.ones(4,5,dtype=torch.float64))
        assert bool((torch.diff(decoded['first_turn_log_CDF'],dim=-1)>=0).all())
        assert all(bool(torch.isfinite(v).all()) for v in decoded.values())


def test_direction_path_stats_roundtrip_zero_support_is_exact_unfitted_uniform_reference():
    import copy,json
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth();truth['state_activity'][:]=True
    task,stats,base=_direction_path_metadata(truth);task=json.loads(json.dumps(task));stats=json.loads(json.dumps(stats))
    assert objective.require_direction_path_task(task)==task
    assert objective.require_direction_path_statistics(stats,direction_path_task_contract=task,base_joint_fit_statistics=base)==stats
    quiet=objective.DIRECTION_PATH_LOGIT_KEYS[1]
    assert np.all(np.asarray(stats['prior_fit_status'][quiet])==objective.DYNAMIC_PRIOR_UNFITTED_STATUS)
    assert np.all(np.asarray(stats['factory_logits_float32'][quiet])==0)
    assert np.all(np.asarray(stats['prior_probability_float64'][quiet])==.5)
    bad=copy.deepcopy(stats);bad['prior_fit_status'][quiet][0][0]=objective.DYNAMIC_PRIOR_FITTED_STATUS
    bad=objective._native_prior_seal({k:v for k,v in bad.items() if k!='contract_sha256'})
    with pytest.raises(ValueError,match='DIRECTION_PATH_PRIOR_EXACT'):
        objective.require_direction_path_statistics(bad,direction_path_task_contract=task,base_joint_fit_statistics=base)


def test_direction_path_fixed_denominator_full_and_tail_sum_once_with_old50():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    args=_joint_objective_inputs();truth=_direction_path_truth();truth['issue_ns']=args['truth']['issue_ns'].copy()
    truth['risk_known_through_ns']=truth['issue_ns'][:,None]+np.full((4,5),288*300_000_000_000,np.int64)
    for r in range(2):truth['first_event_time_ns'][r]=truth['issue_ns'][r]+(r+1)*300_000_000_000
    task,stats,_=_direction_path_metadata(truth);task['fit_cutoff_ns']=args['fold_upper_ns']
    task=objective._native_prior_seal({k:v for k,v in task.items() if k!='contract_sha256'})
    stats=objective.direction_path_fit_statistics(direction_truth=truth,direction_path_task_contract=task,
        base_joint_fit_statistics={'contract_sha256':'c'*64,'global_TRAIN_M':160})
    args['model_output'].update({k:v.to(torch.float32) for k,v in _direction_path_outputs().items()});args['train_M']=stats['global_TRAIN_M']
    packet=objective.direction_path_loss(**args,direction_truth=truth,direction_path_task_contract=task,direction_path_fit_statistics=stats)
    assert float(packet['numerator'])==pytest.approx(float(packet['old50_sum']+packet['state_sum']+packet['hazard_sum']+packet['increment_sum']))
    assert float(packet['loss'])==pytest.approx((4/96)*float(packet['numerator'])/stats['global_TRAIN_M'])
    portions=[]
    for sl in (slice(0,3),slice(3,4)):
        sub=dict(args);sub['model_output']={k:v[sl] for k,v in args['model_output'].items()};sub['truth']={k:(v[sl] if isinstance(v,np.ndarray) else v) for k,v in args['truth'].items()}
        sub['target_atr']=args['target_atr'][sl];sub['target_known']=args['target_known'][sl]
        part=objective.direction_path_loss(**sub,direction_truth={k:v[sl] for k,v in truth.items()},direction_path_task_contract=task,direction_path_fit_statistics=stats)
        portions.append(part['loss'])
    assert float(sum(portions))==pytest.approx(float(packet['loss']))


def test_direction_full_day_tail_labels_receive_correct_masked_loss_and_gradient():
    import math
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth(n=1);out=_direction_path_outputs(n=1)
    queries=[48,286,287]  # h245/h1435/h1440, all outside old fine chronology.
    truth['state_activity_known'][:]=False;truth['state_activity'][:]=False
    truth['state_direction_known'][:]=False;truth['state_up'][:]=False
    truth['increment_known'][:]=False;truth['increment_sign'][:]=0;truth['increment_move_price'][:]=np.nan
    truth['issue_direction_known'][:]=False;truth['current_direction_known'][:]=False
    truth['risk_known_through_ns'][:]=-1;truth['first_event_observed'][:]=False
    truth['first_event_time_ns'][:]=-1;truth['first_event_source_rows'][:]=-1;truth['first_event_id'][:]=b''
    for q,is_up in zip(queries,(True,False,True)):
        truth['state_activity_known'][:,:,q]=True;truth['state_activity'][:,:,q]=True
        truth['state_direction_known'][:,:,q]=True;truth['state_up'][:,:,q]=is_up
    truth['increment_known'][0,queries]=True;truth['increment_sign'][0,queries]=[1,-1,0]
    truth['increment_move_price'][0,queries]=[2.,-2.,0.]
    packet=objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=10**15)
    assert float(packet['state_sum'])==pytest.approx(15*math.log(4))
    assert float(packet['increment_sum'])==pytest.approx(2*math.log(4)+math.log(2))
    assert float(packet['hazard_sum'])==0.
    packet['numerator'].backward()
    active=out[objective.DIRECTION_PATH_LOGIT_KEYS[2]].grad
    assert bool((active[:,:,queries[0]]<0).all()) and bool((active[:,:,queries[1]]>0).all())
    assert bool((active[:,:,queries[2]]<0).all()) and torch.count_nonzero(active[:,:,:48])==0
    raw=out[objective.DIRECTION_PATH_LOGIT_KEYS[5]].grad
    assert raw[0,48]<0 and raw[0,286]>0 and raw[0,287]==0
    assert objective.DIRECTION_PATH_SCHEMA=='gx1_native_m5_direction_full_day_v1'
    assert objective.DIRECTION_PATH_MODEL_FUNCTION=='native_m5_direction_full_day'


def test_direction_full_day_rejects_historical_output_shape_and_late_immaturity():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth(n=1);out=_direction_path_outputs(n=1)
    historical=dict(out)
    for key in objective.DIRECTION_PATH_LOGIT_KEYS[:3]:historical[key]=out[key][:,:,:49]
    with pytest.raises(ValueError,match='DIRECTION_PATH_OUTPUT_STORAGE'):
        objective.direction_path_loss_sums(model_output=historical,direction_truth=truth,fold_upper_ns=10**15)
    truth['state_activity_known'][:]=False;truth['state_activity'][:]=False
    truth['state_direction_known'][:]=False;truth['state_up'][:]=False
    cutoff=int(truth['issue_ns'][0]+1440*60_000_000_000)
    truth['risk_known_through_ns'][:]=cutoff-300_000_000_000
    with pytest.raises(ValueError,match='DIRECTION_PATH_INCREMENT_DOMAIN'):
        objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=cutoff)


def test_direction_full_day_memmap_header_and_statistics_use_row_chunks(tmp_path,monkeypatch):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth(n=5);task,expected,base=_direction_path_metadata(truth)
    mapped={}
    for key,value in truth.items():
        array=np.lib.format.open_memmap(tmp_path/(key+'.npy'),mode='w+',dtype=value.dtype,shape=value.shape)
        array[:]=value;array.flush();mapped[key]=array
    real=np.ascontiguousarray;sizes=[]
    def bounded(value,*args,**kwargs):
        if isinstance(value,np.ndarray) and value.ndim>1:
            sizes.append(len(value));assert len(value)<=2
        return real(value,*args,**kwargs)
    monkeypatch.setattr(objective.np,'ascontiguousarray',bounded)
    measured=objective.direction_path_fit_statistics(direction_truth=mapped,direction_path_task_contract=task,
        base_joint_fit_statistics=base,chunk_rows=2)
    assert measured==expected and sizes and max(sizes)==2
    assert measured['global_TRAIN_M']!=151128535
    assert len(measured['increment_known_counts'])==len(measured['state_union_known_counts'][0])==288
