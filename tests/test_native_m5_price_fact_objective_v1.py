"""Synthetic CPU math contracts only; no genuine payload or native factory."""
import copy
import numpy as np
import pytest
import torch
from gx1.contracts import native_m5_price_fact_objective_v1 as owner
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.models import native_m5_low_adverse_mean_v1 as base_model
from tests.test_native_m5_low_adverse_mean_v1 import setup,joint_setup
from tests.test_native_m5_dynamic_transition_model_v1 import direction_path_setup


def price_truth_case(issues=None,source_rows=None):
    tick=300_000_000_000
    issues=np.arange(10000,10004,dtype=np.int64)*tick if issues is None else issues.copy()
    n=len(issues);source_rows=np.arange(n,dtype=np.int64)if source_rows is None else source_rows.copy()
    y=np.asarray([-2.1,0.,1.3,3.7],np.float64)[np.arange(n)%4,None]*np.linspace(1.,2.,288)[None]
    known=np.ones_like(y,dtype=bool);known[-1,::5]=False;y[~known]=np.nan
    return {'issue_ns':issues,'source_rows':source_rows,'issue_close_price':np.full(n,2000.,np.float64),
        'net_change_bps':y,'net_price_known':known}


@pytest.fixture
def price_case(direction_path_setup):
    args=copy.deepcopy(direction_path_setup[0]);old=base_model.direction_path_contract(**{k:v for k,v in args.items()if k!='device'})
    truth=price_truth_case(direction_path_setup[2]['issue_ns'],direction_path_setup[2]['source_rows'])
    refs={key:{'path':'/synthetic/'+key+'.json','sha256':str(j+1)*64}for j,key in enumerate(
        ('native_source','base_full_day_DATA_result','price_fact_target_arrays','price_fact_target_certificate'))}
    task=targets.price_fact_task_contract(base_full_day_model_contract=old,source_refs=refs,
        array_headers=targets.price_fact_array_headers(truth))
    stats=targets.price_fact_fit_statistics(price_truth=truth,price_fact_task_contract=task,
        base_full_day_fit_statistics=old['direction_path_fit_statistics'])
    return args,old,truth,task,stats


def price_outputs(n,dtype=torch.float64,extreme=False):
    result={key:torch.linspace(-1.7+j*.2,2.1+j*.2,n*288,dtype=dtype).reshape(n,288).requires_grad_()
        for j,key in enumerate(owner.PRICE_FACT_OUTPUT_KEYS)}
    if extreme:
        for key in owner.PRICE_FACT_OUTPUT_KEYS[1:]:
            result[key]=torch.where(torch.arange(n*288).reshape(n,288)%2==0,80.,-80.).to(dtype).requires_grad_()
    return result


@pytest.mark.parametrize('extreme',[False,True])
def test_F64_price_gradient_oracle_unknown_zero_and_frozen_RMS(extreme):
    truth=price_truth_case();fold=int(truth['issue_ns'][-1]+2*86400_000_000_000)
    values=price_outputs(4,extreme=extreme);rms=torch.linspace(.7,2.3,288,dtype=torch.float64)
    packet=owner.price_fact_loss_sums(model_output=values,price_truth=truth,fit_rms_bps=rms,fold_upper_ns=fold)
    actual=torch.autograd.grad(packet['numerator'],tuple(values.values()))
    known=torch.from_numpy(truth['net_price_known']);y=torch.from_numpy(truth['net_change_bps'])
    mean,c,u=values.values();wanted=[torch.zeros_like(mean)for _ in range(3)]
    wanted[0][known]=2*(mean[known]-y[known])/rms[None].expand_as(mean)[known].square()
    wanted[1][known]=torch.sigmoid(c[known])-(y[known]!=0).to(torch.float64)
    wanted[2][known]=(torch.sigmoid(u[known])-(y[known]>0).to(torch.float64))*(y[known]!=0)
    for got,expected in zip(actual,wanted):
        torch.testing.assert_close(got,expected,rtol=2e-13,atol=2e-13)
        assert torch.count_nonzero(got[~known])==0
    assert torch.count_nonzero(actual[2][1])==0  # Exact known net zero is not UP/DOWN.
    assert packet['observed_denominator']==2*int(known.sum())
    assert torch.equal(rms,torch.linspace(.7,2.3,288,dtype=torch.float64))
    logs=owner.price_fact_log_probabilities(model_output=values)
    torch.testing.assert_close(torch.logsumexp(logs,dim=-1),torch.zeros_like(mean),rtol=0,atol=2e-14)


def test_all_unknown_price_packet_is_graph_connected_zero_without_invented_NEUTRAL():
    truth=price_truth_case();truth['net_price_known'][:]=False;truth['net_change_bps'][:]=np.nan
    output=price_outputs(4);packet=owner.price_fact_loss_sums(model_output=output,price_truth=truth,
        fit_rms_bps=torch.ones(288,dtype=torch.float64),fold_upper_ns=int(truth['issue_ns'][-1]+2*86400_000_000_000))
    assert packet['numerator']==0 and packet['observed_denominator']==0
    assert all(torch.count_nonzero(v)==0 for v in torch.autograd.grad(packet['numerator'],tuple(output.values())))


@pytest.mark.parametrize('fault',['zero','F32','learned'])
def test_zero_noncanonical_or_trainable_RMS_is_rejected(fault):
    truth=price_truth_case();rms=torch.ones(288,dtype=torch.float64)
    if fault=='zero':rms[17]=0
    elif fault=='F32':rms=rms.float()
    else:rms.requires_grad_()
    with pytest.raises(ValueError,match='FROZEN_F64_RMS'):
        owner.price_fact_loss_sums(model_output=price_outputs(4),price_truth=truth,fit_rms_bps=rms,
            fold_upper_ns=int(truth['issue_ns'][-1]+2*86400_000_000_000))


def test_price_sums_are_additive_across_unequal_chunks_and_keep_F64_truth_precision():
    truth=price_truth_case();truth['net_change_bps'][2,0]=1.+2.**-30
    output=price_outputs(4);output['net_price_mean_bps']=torch.ones(4,288,dtype=torch.float32,requires_grad=True)
    for key in owner.PRICE_FACT_OUTPUT_KEYS[1:]:output[key]=output[key].float().detach().requires_grad_()
    rms=torch.ones(288,dtype=torch.float64);fold=int(truth['issue_ns'][-1]+2*86400_000_000_000)
    whole=owner.price_fact_loss_sums(model_output=output,price_truth=truth,fit_rms_bps=rms,fold_upper_ns=fold)
    pieces=[owner.price_fact_loss_sums(model_output={k:v[sl]for k,v in output.items()},price_truth={k:v[sl]for k,v in truth.items()},
        fit_rms_bps=rms,fold_upper_ns=fold)for sl in(slice(0,3),slice(3,4))]
    assert whole['numerator'].detach().item()==pytest.approx(sum(v['numerator'].detach().item()for v in pieces),rel=2e-14)
    assert whole['observed_denominator']==sum(v['observed_denominator']for v in pieces)
    assert float((output['net_price_mean_bps'][2,0].double()-torch.tensor(truth['net_change_bps'][2,0])).square())==2.**-60


def _combined_outputs(price):
    n=len(price['net_price_mean_bps']);result={key:torch.zeros(n,5,dtype=torch.float64,requires_grad=True)
        for key in('activity_logits','certifiability_logits','side_logits')}
    result.update(joint_path_mean_atr=torch.zeros(n,5,7,dtype=torch.float64,requires_grad=True),
        joint_path_prediction_valid=torch.ones(n,5,7,dtype=torch.bool))
    result.update({key:torch.zeros(n,5,288,dtype=torch.float64,requires_grad=True)for key in owner.base.DIRECTION_PATH_LOGIT_KEYS[:4]})
    result.update({key:torch.zeros(n,288,dtype=torch.float64,requires_grad=True)for key in owner.base.DIRECTION_PATH_LOGIT_KEYS[4:]})
    return {**result,**price}


@pytest.mark.parametrize('weight',[1.0,0.0])
def test_composite_calls_base_once_and_uses_unaveraged_numerator_fixed_M_and_tail(price_case,monkeypatch,weight):
    _,old,truth,task,stats=price_case;calls=[]
    def original(**kwargs):
        calls.append(kwargs);n=len(kwargs['direction_truth']['issue_ns']);anchor=sum(v.reshape(-1)[:0].sum().double()for v in kwargs['model_output'].values())
        return {'loss':torch.tensor(1e9),'numerator':torch.tensor(7.*n)+anchor,'observed_denominator':3*n,'zero_loss_anchor':anchor}
    monkeypatch.setattr(owner.base,'direction_path_loss',original)
    outputs=_combined_outputs(price_outputs(4));context={'train_M':stats['base_full_day_global_TRAIN_M'],'fit_rows':4,
        'nominal_batch_rows':96,'fold_upper_ns':task['fit_cutoff_ns'],'direction_truth':{**{k:truth[k]for k in('issue_ns','source_rows')},'state_direction_known':np.zeros((4,5,288),bool)},
        'direction_path_fit_statistics':old['direction_path_fit_statistics']}
    whole=owner.price_fact_loss(model_output=outputs,price_truth=truth,price_fact_task_contract=task,
        price_fact_fit_statistics=stats,base_loss_kwargs=context,train_M=stats['global_TRAIN_M'],fit_rows=4,
        auxiliary_loss_weight=weight)
    assert len(calls)==1 and set(calls[0]['model_output'])==owner.BASE_OUTPUT_KEYS
    assert calls[0]['direction_truth']is context['direction_truth']and not calls[0]['direction_truth']['state_direction_known'].any()
    assert whole['price_fact']['known_price_points']==int(truth['net_price_known'].sum())
    assert whole['observed_denominator']==2*int(truth['net_price_known'].sum())+int(weight)*12
    assert torch.equal(whole['numerator'],whole['price_fact']['numerator']+weight*whole['base_full_day_sum'])
    assert float(whole['base_full_day_sum'])==28.0
    derivative=torch.autograd.grad(whole['loss'],outputs['activity_logits'],allow_unused=True)[0]
    assert (derivative is None)==(weight==0.0)
    assert whole['frozen_TRAIN_M']==stats['global_TRAIN_M']==stats['base_full_day_global_TRAIN_M']+2*sum(stats['known_counts'])
    assert float(whole['loss'])==pytest.approx((4/96)*float(whole['numerator'])/stats['global_TRAIN_M'])
    pieces=[]
    for sl in(slice(0,3),slice(3,4)):
        local={**context,'direction_truth':{k:v[sl]for k,v in context['direction_truth'].items()}}
        pieces.append(owner.price_fact_loss(model_output={k:v[sl]for k,v in outputs.items()},price_truth={k:v[sl]for k,v in truth.items()},
            price_fact_task_contract=task,price_fact_fit_statistics=stats,base_loss_kwargs=local,
            train_M=stats['global_TRAIN_M'],fit_rows=4,auxiliary_loss_weight=weight))
    assert float(whole['loss'])==pytest.approx(sum(float(v['loss'])for v in pieces),rel=2e-14)
    wrong=copy.deepcopy(context);wrong['direction_truth']['source_rows'][0]+=1
    with pytest.raises(ValueError,match='EXACT_BATCH_PRICE_BASE_AXES'):
        owner.price_fact_loss(model_output=outputs,price_truth=truth,price_fact_task_contract=task,
            price_fact_fit_statistics=stats,base_loss_kwargs=wrong,train_M=stats['global_TRAIN_M'],fit_rows=4)


@pytest.mark.parametrize(('weight','auxiliary_support'),[(1.0,0),(0.0,1)])
def test_all_active_outputs_unknown_has_no_optimizer_permission(price_case,monkeypatch,weight,auxiliary_support):
    _,old,truth,task,stats=price_case;truth=copy.deepcopy(truth)
    truth['net_price_known'][:]=False;truth['net_change_bps'][:]=np.nan
    outputs=_combined_outputs(price_outputs(4));calls=[]
    def empty(**kwargs):
        calls.append(kwargs)
        anchor=sum(v.reshape(-1)[:0].sum().double()for v in kwargs['model_output'].values())
        return {'loss':anchor if auxiliary_support else None,'numerator':anchor,
                'observed_denominator':auxiliary_support,'zero_loss_anchor':anchor}
    monkeypatch.setattr(owner.base,'direction_path_loss',empty)
    context={'train_M':stats['base_full_day_global_TRAIN_M'],'fit_rows':4,'nominal_batch_rows':96,
        'fold_upper_ns':task['fit_cutoff_ns'],'direction_truth':{k:truth[k]for k in('issue_ns','source_rows')},
        'direction_path_fit_statistics':old['direction_path_fit_statistics']}
    result=owner.price_fact_loss(model_output=outputs,price_truth=truth,price_fact_task_contract=task,
        price_fact_fit_statistics=stats,base_loss_kwargs=context,train_M=stats['global_TRAIN_M'],fit_rows=4,
        auxiliary_loss_weight=weight)
    assert result['base_full_day']['observed_denominator']==auxiliary_support
    assert len(calls)==1 and result['loss']is None and result['all_null_batch']is result['skip_update']is True
    assert result['optimizer_step_allowed']is False and result['observed_denominator']==0
    assert all(torch.count_nonzero(g)==0 for g in torch.autograd.grad(result['zero_loss_anchor'],
        tuple(outputs[k]for k in owner.PRICE_FACT_OUTPUT_KEYS)))



@pytest.mark.parametrize(('weight','outer_grad'),[(0.0,True),(1.0,True),(0.0,False),(1.0,False)])
def test_auxiliary_autograd_scope_preserves_real_objective_values_and_price_gradients(
        price_case,direction_path_setup,monkeypatch,weight,outer_grad):
    from tests.test_market_state_ta_integrated_objective_v1 import _joint_objective_inputs

    args,_,truth,task,stats=price_case
    joint=_joint_objective_inputs()
    outputs=joint.pop('model_output')
    state=joint['observation_contracts']['TRAIN']
    issue=truth['issue_ns']
    duration=np.asarray([state['tf_duration_ns'][tf] for tf in state['timeframes']],np.int64)
    origin=np.asarray([state['tf_origin_ns'][tf] for tf in state['timeframes']],np.int64)
    starts=((issue[:,None]-origin+duration-1)//duration)*duration+origin
    joint['truth'].update(issue_ns=issue,target_start_ns=starts,validity_ns=starts+duration)
    joint.update(fold_upper_ns=task['fit_cutoff_ns'],train_M=stats['base_full_day_global_TRAIN_M'],
        direction_truth=direction_path_setup[2],direction_path_task_contract=args['direction_path_task_contract'],
        direction_path_fit_statistics=args['direction_path_fit_statistics'])
    gen=torch.Generator().manual_seed(20260911)
    outputs.update({key:torch.randn((4,*shape),generator=gen,dtype=torch.float32).requires_grad_()
        for key,shape in zip(owner.base.DIRECTION_PATH_LOGIT_KEYS,owner.base._DIRECTION_PATH_SHAPES)})
    outputs.update(price_outputs(4,dtype=torch.float32))
    arguments=dict(model_output=outputs,price_truth=truth,price_fact_task_contract=task,
        price_fact_fit_statistics=stats,base_loss_kwargs=joint,train_M=stats['global_TRAIN_M'],
        fit_rows=4,auxiliary_loss_weight=weight)
    base_loss=owner.base.direction_path_loss

    def previous_parent(**kwargs):
        # The current AUX0 implementation disabled grad for the call. Restore
        # the caller's original mode to reproduce the earlier implementation.
        with torch.set_grad_enabled(outer_grad):
            return base_loss(**kwargs)

    with monkeypatch.context() as prior:
        prior.setattr(owner.base,'direction_path_loss',previous_parent)
        with torch.set_grad_enabled(outer_grad):
            previous=owner.price_fact_loss(**arguments)

    seen=[];saved=[]
    def observe_parent(**kwargs):
        seen.append(torch.is_grad_enabled())
        with torch.autograd.graph.saved_tensors_hooks(lambda value:saved.append(value.shape) or value,lambda value:value):
            return base_loss(**kwargs)

    monkeypatch.setattr(owner.base,'direction_path_loss',observe_parent)
    with torch.set_grad_enabled(outer_grad):
        result=owner.price_fact_loss(**arguments)
        assert torch.is_grad_enabled() is outer_grad

    def check_values(actual,expected):
        if isinstance(expected,dict):
            assert actual.keys()==expected.keys()
            for key in expected:
                check_values(actual[key],expected[key])
        elif isinstance(expected,torch.Tensor):
            assert actual.dtype==expected.dtype and actual.shape==expected.shape
            assert actual.detach().contiguous().numpy().tobytes()==expected.detach().contiguous().numpy().tobytes()
        else:
            assert actual==expected

    check_values(result,previous)
    parent_grad=outer_grad and weight==1.0
    assert seen==[parent_grad] and bool(saved) is parent_grad
    assert result['base_full_day_sum'].requires_grad is parent_grad
    assert (result['base_full_day']['zero_loss_anchor'].grad_fn is not None) is parent_grad
    assert result['base_full_day']['observed_denominator']>0
    assert result['loss'].requires_grad is outer_grad
    assert all(value.requires_grad for value in outputs.values() if value.is_floating_point())
    if outer_grad:
        direct=[outputs[key] for key in owner.PRICE_FACT_OUTPUT_KEYS]
        direct.append(outputs['activity_logits'])
        actual=torch.autograd.grad(result['loss'],direct,allow_unused=True)
        expected=torch.autograd.grad(previous['loss'],direct,allow_unused=True)
        for gradient,reference in zip(actual,expected):
            check_values(gradient,reference)
        assert all(gradient is not None for gradient in actual[:3])
        assert (actual[-1] is None) is (weight==0.0)
