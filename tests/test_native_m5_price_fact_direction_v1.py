"""Fresh synthetic7250 mechanics; no payload, genuine factory, CUDA or admission."""
import copy
import numpy as np
import pytest
import torch
from torch import nn
from gx1.models import native_m5_price_fact_direction_v1 as owner
from gx1.models import native_m5_low_adverse_mean_v1 as base
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from tests.test_native_m5_low_adverse_mean_v1 import setup,joint_setup,_joint_features
from tests.test_native_m5_dynamic_transition_model_v1 import direction_path_setup
from tests.test_native_m5_price_fact_objective_v1 import price_case


def arguments(case):
    args,_,_,task,stats=case
    return {**copy.deepcopy(args),'price_fact_task_contract':copy.deepcopy(task),'price_fact_fit_statistics':copy.deepcopy(stats)}


def build(case):
    torch.manual_seed(20260911)
    return owner.build_price_fact_model(**arguments(case))


def test_fresh7250_factory_one_body_same6386_F32_outputs_and_native_geometry(price_case,direction_path_setup):
    model=build(price_case);features=_joint_features();result=model(**features);spec=model.research_objective
    assert model.backbone.calls==1 and spec['model_function']=='native_m5_price_fact_full_day'
    assert spec['raw_scalar_outputs']==7250 and sum(value[0].numel()for key,value in result.items()if key!='joint_path_prediction_valid')==7250
    assert spec['base_full_day_model_contract']==price_case[1]
    assert spec['backbone_geometry']=={'local':96,'M5':16,'M15':64,'H1':96,'H4':96,'D1':252}
    assert spec['input_binding']==price_case[1]['input_binding']
    assert spec['global_TRAIN_M']==price_case[4]['global_TRAIN_M']>spec['base_full_day_global_TRAIN_M']
    assert spec['F64_TRAIN_mean_is_actual_F32_factory']is False and spec['F64_RMS_is_loss_only']is True
    torch.manual_seed(20260911);original=base.build_direction_path_model(**direction_path_setup[0])
    expected=original(**features)
    for key,value in expected.items():assert torch.equal(result[key],value),key
    assert tuple(model.readout.price_fact_heads)==owner.PRICE_FACT_OUTPUT_KEYS
    for index,key in enumerate(owner.PRICE_FACT_OUTPUT_KEYS):
        head=model.readout.price_fact_heads[key]
        assert type(head)is nn.Linear and head.in_features==spec['d_model']==128 and head.out_features==288
        assert head.weight.count_nonzero()==0 and result[key].shape==(2,288)
        wanted=model.price_fact_factory_mean_bps if index==0 else model.price_fact_factory_logits[index-1]
        assert torch.equal(result[key],wanted[None].expand(2,-1))
    assert sum(p.numel()for p in model.readout.price_fact_heads.parameters())==3*288*(128+1)
    assert model.price_fact_fit_rms_bps.dtype==torch.float64 and model.price_fact_factory_mean_bps.dtype==torch.float32
    assert np.any(np.asarray(price_case[4]['mean_bps_float64'])!=np.asarray(price_case[4]['factory_mean_bps_float32']))
    cloned=spec;cloned['raw_scalar_outputs']=6386
    assert model.research_objective['raw_scalar_outputs']==7250


def test_three_heads_use_same_M5_hidden_all_five_TF_graph_and_no_future_mask_input(price_case):
    model=build(price_case);seen=[];handles=[]
    for head in model.readout.price_fact_heads.values():
        handles.append(head.register_forward_pre_hook(lambda module,values:seen.append(values[0])))
        with torch.no_grad():head.weight.fill_(.01)
    features=_joint_features(gradients=True);result=model(**features)
    assert model.backbone.calls==1 and len(seen)==3
    assert all(torch.equal(value,model.backbone.last_hidden[:,0])for value in seen)
    result['net_price_mean_bps'].sum().backward()
    assert all(value.grad is not None and value.grad.count_nonzero()>0 for value in features.values())
    for handle in handles:handle.remove()
    with pytest.raises(ValueError,match='EXACT_GENUINE_FEATURE_KEYS'):
        model(**{**features,'net_price_known':torch.ones(2,288,dtype=torch.bool)})
    names=[name for name,_ in model.trainable_named_parameters()]
    assert all(name.startswith(('backbone.','readout.'))for name in names)
    assert sum(name.startswith('readout.price_fact_heads.')for name in names)==6


@pytest.mark.parametrize('fault',['new_identity','new_RMS','old_identity','legacy6386','new_head_shape','nonfinite'])
def test_strict_restore_rejects_wrong_generation_or_immutable_state_before_copy(price_case,fault):
    model=build(price_case);before=copy.deepcopy(model.state_dict());incoming=copy.deepcopy(before)
    incoming['readout.price_fact_heads.net_price_mean_bps.weight'].add_(1.)
    if fault=='new_identity':incoming['price_fact_model_sha256'][0]^=1
    elif fault=='new_RMS':incoming['price_fact_fit_rms_bps'][0]+=.1
    elif fault=='old_identity':incoming['joint_model_sha256'][0]^=1
    elif fault=='legacy6386':incoming={k:v for k,v in incoming.items()if not(k.startswith('price_fact_')or k.startswith('readout.price_fact_heads.'))}
    elif fault=='new_head_shape':incoming['readout.price_fact_heads.net_price_mean_bps.bias']=incoming['readout.price_fact_heads.net_price_mean_bps.bias'][:49]
    else:incoming['readout.price_fact_heads.net_price_mean_bps.bias'][0]=float('nan')
    with pytest.raises(ValueError):model.load_state_dict(incoming)
    assert all(torch.equal(model.state_dict()[key],value)for key,value in before.items())


def test_same7250_cold_state_preserves_new_heads_and_all_immutable_units(price_case):
    first=build(price_case);second=build(price_case);incoming=copy.deepcopy(first.state_dict())
    incoming['readout.price_fact_heads.net_price_up_logit.weight'].add_(.125)
    second.load_state_dict(incoming)
    assert torch.equal(second.readout.price_fact_heads['net_price_up_logit'].weight,incoming['readout.price_fact_heads.net_price_up_logit.weight'])
    for kwargs in({'strict':False},{'assign':True}):
        with pytest.raises(ValueError,match='STRICT_RESTORE_ONLY'):second.load_state_dict(incoming,**kwargs)


@pytest.mark.parametrize('fault',['wrong_base_identity','legacy_price_grid','price_RMS_poison','old_function_name'])
def test_price_identity_and_dimension_faults_fail_before_any_backbone_factory(price_case,direction_path_setup,fault):
    args=arguments(price_case);calls=direction_path_setup[1];assert calls==[]
    if fault=='wrong_base_identity':args['price_fact_task_contract']['base_model_contract_sha256']='0'*64
    elif fault=='legacy_price_grid':args['price_fact_task_contract']['array_headers']['net_change_bps']['shape'][1]=49
    elif fault=='price_RMS_poison':args['price_fact_fit_statistics']['RMS_bps_float64'][0]=0.
    else:args['price_fact_task_contract']['model_function']='native_m5_direction_full_day'
    with pytest.raises((ValueError,KeyError)):owner.build_price_fact_model(**args)
    assert calls==[]


def test_observed_all_zero_coordinate_is_not_given_an_epsilon_scale_or_fit_admission(price_case,direction_path_setup):
    args,old,truth,_,_=price_case;truth=copy.deepcopy(truth)
    truth['net_price_known'][:,0]=True;truth['net_change_bps'][:,0]=0.
    refs={key:{'path':'/synthetic/'+key+'.json','sha256':str(j+1)*64}for j,key in enumerate(
        ('native_source','base_full_day_DATA_result','price_fact_target_arrays','price_fact_target_certificate'))}
    task=targets.price_fact_task_contract(base_full_day_model_contract=old,source_refs=refs,
        array_headers=targets.price_fact_array_headers(truth))
    stats=targets.price_fact_fit_statistics(price_truth=truth,price_fact_task_contract=task,
        base_full_day_fit_statistics=old['direction_path_fit_statistics'])
    assert stats['RMS_bps_float64'][0]==0 and stats['per_lead_status'][0]=='ZERO_RMS'and stats['data_ready']is False
    changed={**args,'price_fact_task_contract':task,'price_fact_fit_statistics':stats}
    with pytest.raises(ValueError,match='READY_ALL_PRICE_LEADS'):owner.build_price_fact_model(**changed)
    assert direction_path_setup[1]==[]
