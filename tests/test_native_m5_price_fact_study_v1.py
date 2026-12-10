"""Synthetic runtime-core boundaries; no native model, real payload or hook leak."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from gx1.audit import native_m5_price_fact_study_v1 as w
from gx1.audit import native_m5_first_hit_opportunity_study_v1 as old
from gx1.audit import native_m5_full_direction_study_v1 as archive
from gx1.contracts import native_m5_price_fact_execution_v1 as execution
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.models import native_m5_price_fact_direction_v1 as model_owner
from tests.test_native_m5_low_adverse_mean_v1 import setup,joint_setup
from tests.test_native_m5_dynamic_transition_model_v1 import direction_path_setup
from tests.test_native_m5_price_fact_objective_v1 import price_case


def ref(name):return {'path':'/synthetic/'+name,'sha256':'a'*64}


def spec_from(case):
    args,_,_,task,stats=case
    return model_owner.price_fact_contract(**{k:v for k,v in args.items()if k!='device'},
        price_fact_task_contract=task,price_fact_fit_statistics=stats)


@pytest.fixture(autouse=True)
def canonical_old_owner(monkeypatch):monkeypatch.setattr(w,'_old',lambda:old)


def expected_factory(spec):
    base=spec['base_full_day_model_contract']
    result={key:np.asarray(base['state_factory_logits_float32'][label],np.float32)
        for key,label in zip(old.JOINT_OUTPUT_KEYS[:3],('A','C','S'))}
    result.update(joint_path_mean_atr=np.asarray(base['factory_decoded_mean_atr_float32'],np.float32),
        joint_path_prediction_valid=np.ones((5,7),bool))
    result.update({key:np.asarray(base['direction_path_fit_statistics']['factory_logits_float32'][key],np.float32)for key in old.DIRECTION_PATH_KEYS})
    result[w.PRICE_KEYS[0]]=np.asarray(spec['factory_mean_bps_float32'],np.float32)
    result.update({key:np.asarray(spec['factory_logits_float32'][key],np.float32)for key in w.PRICE_KEYS[1:]})
    return result


def test_factory_outputs_match_real_sealed_A_C_S_schema_all7250_and_bool35(price_case):
    spec=spec_from(price_case);actual=w._factory_outputs(spec);expected=expected_factory(spec)
    assert set(actual)==set(expected)and len(actual)==14
    for key in expected:assert actual[key].dtype==expected[key].dtype and np.array_equal(actual[key],expected[key]),key
    assert actual['joint_path_prediction_valid'].shape==(5,7)and actual['joint_path_prediction_valid'].dtype==np.bool_
    assert actual['joint_path_prediction_valid'].all()
    assert sum(v.size for k,v in actual.items()if k!='joint_path_prediction_valid')==7250


def test_price_context_keeps_base_provider_loads_five_once_and_freezes_actual_axes(price_case,monkeypatch):
    args,_,truth,task,stats=price_case;source={k:v.copy()for k,v in truth.items()};calls=[];provider=object()
    ctx={'rows':len(truth['issue_ns']),'target':{k:truth[k]for k in('issue_ns','source_rows')},
        'provider':provider,'direction_statistics':args['direction_path_fit_statistics'],'base_token':object()}
    plan={'model_function':execution.MODEL_FUNCTION,'inputs':{'price_fact_target_arrays':ref('PRICE_FACT_TARGETS.npz')}}
    docs={'price_fact_task_contract':task,'price_fact_fit_statistics':stats}
    monkeypatch.setattr(old,'_direction_path_context',lambda *values:calls.append(('base',values))or ctx)
    monkeypatch.setattr(archive,'decode_npz',lambda binding,headers:calls.append(('price',binding,headers))or source)
    counts={'price_fact_target_archive_decodes':0,'price_fact_target_arrays_decoded':0}
    out=w._price_context(plan,docs,counts)
    assert out['provider']is provider and out['base_token']is ctx['base_token']and out['price_fact']is True
    assert calls[1][1]==plan['inputs']['price_fact_target_arrays']and calls[1][2]==task['array_headers']
    assert counts=={'price_fact_target_archive_decodes':1,'price_fact_target_arrays_decoded':5}
    assert out['price_truth']is source and all(not v.flags.writeable for v in source.values())
    bad={k:v.copy()for k,v in truth.items()};bad['source_rows'][0]+=100
    monkeypatch.setattr(archive,'decode_npz',lambda *args:bad)
    with pytest.raises(ValueError,match='EXACT_PRICE_BASE_AXES'):w._price_context(plan,docs,dict.fromkeys(counts,0))


def nine_packets(n):
    result={'seq_x':np.full((n,96,261),.25,np.float32),'snap_x':np.full((n,261),.25,np.float32),
        'ctx_cont':np.full((n,75),.25,np.float32),'ctx_cat':np.zeros((n,1),np.int64)}
    result.update({'seq_'+tf:np.full((n,length,256),.25,np.float32)
        for tf,length in(('m5',16),('m15',64),('h1',96),('h4',96),('d1',252))})
    return result


@pytest.mark.parametrize('fault',[None,'raw_extra','raw_nan','legacy13','price49','valid_not_bool'])
def test_price_forward_uses_nine_native_packets_and_fourteen_outputs_never_legacy_dispatch(price_case,monkeypatch,fault):
    from gx1.contracts import market_state_ta_integrated_model_v1 as native
    values=expected_factory(spec_from(price_case));raw=nine_packets(2);seen=[]
    monkeypatch.setattr(native,'_native_bar_feature_keys',lambda _:set(nine_packets(1)))
    if fault=='raw_extra':raw['future_mask']=np.ones((2,1),bool)
    if fault=='raw_nan':raw['seq_d1'][0,0,0]=np.nan
    class Tiny(nn.Module):
        def __init__(self):super().__init__();self.marker=nn.Parameter(torch.zeros(()))
        def forward(self,**features):
            seen.append(features)
            result={key:torch.from_numpy(np.broadcast_to(v,(2,*v.shape)).copy())for key,v in values.items()}
            if fault=='legacy13':result.pop(w.PRICE_KEYS[-1])
            if fault=='price49':result[w.PRICE_KEYS[-1]]=result[w.PRICE_KEYS[-1]][:,:49]
            if fault=='valid_not_bool':result['joint_path_prediction_valid']=result['joint_path_prediction_valid'].float()
            return result
    gathers=[]
    provider=SimpleNamespace(gather=lambda rows,*,max_rows:gathers.append((rows.copy(),max_rows))or raw)
    ctx={'provider':provider,'target':{'source_rows':np.arange(4,dtype=np.int64)},'input_binding':{}}
    def forbidden(*args,**kwargs):raise AssertionError('new7250 must not use legacy _forward dispatch')
    monkeypatch.setattr(old,'_forward',forbidden);counts=dict.fromkeys(('provider_packet_gathers','NN_forwards','forward_rows'),0)
    if fault is None:
        out=w._price_forward(Tiny(),ctx,np.array([0,3]),counts)
        assert len(out)==14 and len(seen)==1 and set(seen[0])==set(nine_packets(1))
        assert all(v.dtype==(torch.int64 if key=='ctx_cat'else torch.float32)for key,v in seen[0].items())
        assert counts=={'provider_packet_gathers':1,'NN_forwards':1,'forward_rows':2}
        assert gathers[0][0].tolist()==[0,3]and gathers[0][1]==2
    else:
        with pytest.raises(ValueError):w._price_forward(Tiny(),ctx,np.array([0,3]),counts)
        if fault.startswith('raw_'):assert not seen


def test_price_components_pass_exact_unchanged_base_context_and_new_frozen_M(price_case,monkeypatch):
    args,_,truth,task,stats=price_case;seen={};take=np.array([1,3]);out={'activity_logits':torch.zeros(2,5)}
    base_context={'fold_upper_ns':task['fit_cutoff_ns'],'fit_rows':4,'nominal_batch_rows':96,
        'train_M':stats['base_full_day_global_TRAIN_M'],'direction_path_task_contract':args['direction_path_task_contract'],
        'direction_path_fit_statistics':args['direction_path_fit_statistics'],'old_context_token':object()}
    directions={'issue_ns':truth['issue_ns'],'source_rows':truth['source_rows'],'state_direction_known':np.zeros((4,5,288),bool)}
    ctx={'rows':4,'target':{'target_atr':np.ones((4,5,7),np.float64),'target_mask':np.ones((4,5,7),bool)},
        'direction_truth':directions,'direction_loss_context':base_context,'price_truth':truth,'price_task':task,'price_statistics':stats}
    monkeypatch.setattr(old,'_joint_batch_truth',lambda c,t:{'exact_old_truth':t.copy()})
    monkeypatch.setattr(objective,'price_fact_loss',lambda **kwargs:seen.update(kwargs)or{'pure_packet':True})
    assert w._price_components(out,ctx,take)=={'pure_packet':True}
    assert seen['model_output']is out and seen['train_M']==stats['global_TRAIN_M']and seen['fit_rows']==4 and seen['nominal_batch_rows']==96
    old_kwargs=seen['base_loss_kwargs'];assert old_kwargs['train_M']==stats['base_full_day_global_TRAIN_M']
    assert old_kwargs['old_context_token']is base_context['old_context_token']and not old_kwargs['direction_truth']['state_direction_known'].any()
    assert torch.equal(old_kwargs['target_known'],torch.ones(2,5,7,dtype=torch.bool))
    old_kwargs['target_atr'][0,0,0]+=1
    assert ctx['target']['target_atr'][1,0,0]==1  # The tensor must not mutate the source target.
    assert np.array_equal(seen['price_truth']['source_rows'],truth['source_rows'][take])


def price_packet(reference):
    return {'schema_version':'gx1_native_m5_price_fact_reference_evidence_v1','reference':reference,'rows':4,
        'queries':{str(h):{'cohorts':{'all_price_known':{'normalized_SSE':2.,'NLL_sum':3.,'normalized_known_count':4,'direction_known_count':4}}}
                   for h in range(5,1441,5)}}


def test_price_writer_preserves_three_complete_packets_and_actual_INITIAL_model_replay(tmp_path,monkeypatch):
    preserved=price_packet('model');binding=ref('PRICE_FACT_METRICS_MODEL.json');published=[]
    monkeypatch.setattr(old.base,'read',lambda value:copy.deepcopy(preserved))
    monkeypatch.setattr(old.base,'ref',lambda path:binding)
    monkeypatch.setattr(old.base,'publish_json',lambda root,name,packet:published.append((name,copy.deepcopy(packet)))or ref(name))
    initial={'readout':{'price_fact_metrics':{'references':{'model':binding}}}}
    writer,finish=w._price_panel_writer(tmp_path,initial)
    for reference in w.PRICE_REPORT_NAMES:writer(reference,price_packet(reference))
    storage,shadow=finish()
    assert len(published)==3 and {name for name,_ in published}==set(w.PRICE_REPORT_NAMES.values())
    assert storage['initial_packets_replayed']==[binding]and storage['complete_price_packets']==3
    assert all(value=={'numerator':288*5.,'observed_denominator':288*8}for value in shadow.values())
    assert published[1][1]['reference']=='own_INITIAL_F32'  # Publication retains its honest identity.
    with pytest.raises(ValueError,match='EXACT_PRICE_REPORT_REFERENCE'):writer('model',price_packet('model'))


@pytest.mark.parametrize('fault',['missing_reference','changed_INITIAL_value','changed_bookend'])
def test_price_writer_rejects_incomplete_or_non_authentic_INITIAL_packet(tmp_path,monkeypatch,fault):
    binding=ref('MODEL.json');baseline=price_packet('model');published=[]
    if fault=='changed_INITIAL_value':baseline['queries']['1440']['cohorts']['all_price_known']['NLL_sum']=100.
    monkeypatch.setattr(old.base,'read',lambda value:baseline)
    monkeypatch.setattr(old.base,'ref',lambda path:{**binding,'sha256':'b'*64}if fault=='changed_bookend'else binding)
    monkeypatch.setattr(old.base,'publish_json',lambda *args:published.append(args)or ref('panel.json'))
    writer,finish=w._price_panel_writer(tmp_path,{'readout':{'price_fact_metrics':{'references':{'model':binding}}}})
    if fault=='missing_reference':
        writer('model',price_packet('model'))
        with pytest.raises(ValueError,match='COMPLETE_PRICE_REPORTS'):finish()
    else:
        with pytest.raises(ValueError):writer('own_INITIAL_F32',price_packet('own_INITIAL_F32'))
        assert not published


def initial_case(case):
    spec=spec_from(case);truth=case[2];n=spec['price_fact_task_contract']['rows'];expected=expected_factory(spec)
    arrays={k:truth[k].copy()for k in('issue_ns','source_rows')}
    arrays.update({k:np.broadcast_to(v,(n,*v.shape)).copy()for k,v in expected.items()})
    inputs={key:ref(key+('.npz'if key=='initial_prediction'else'.json'))for key in('initial_plan','initial_result','initial_terminal','initial_prediction')}
    plan={'metadata':{'model_contract':spec},'inputs':inputs}
    record={'arrays':inputs['initial_prediction'],'array_headers':{key:{'shape':list(v.shape),'dtype':v.dtype.str,
        'sha256':hashlib.sha256(v.tobytes()).hexdigest()}for key,v in arrays.items()}}
    ep={'role':'initial','model_function':spec['model_function'],'metadata':{'model_contract':spec}}
    result={'role':'initial','factory':{'model_contract':spec},'complete':True,'training_performed':False,'old_weights_loaded':False,
        'plan':inputs['initial_plan'],'readout':{'prediction':record,'actual_device_7250_outputs_match_factory_exactly':True}}
    terminal={'status':'COMPLETE','exit_code':0,'result':inputs['initial_result'],'plan':inputs['initial_plan']}
    return plan,{'initial_plan':ep,'initial_result':result,'initial_terminal':terminal},arrays


def test_entire_own16_INITIAL_archive_verified_then_constants_copied_without_weights(price_case,monkeypatch):
    plan,docs,arrays=initial_case(price_case);calls=[]
    monkeypatch.setattr(archive,'decode_npz',lambda binding,headers:calls.append((binding,headers))or arrays)
    counts={'initial_prediction_archive_decodes':0,'initial_prediction_arrays_decoded':0}
    measured,proof=w._price_initial_constants(plan,docs,{'rows':2},counts)
    assert len(calls)==1 and calls[0][1]is docs['initial_result']['readout']['prediction']['array_headers']
    assert counts=={'initial_prediction_archive_decodes':1,'initial_prediction_arrays_decoded':16}
    assert proof['rows_verified']==4 and proof['arrays_verified']==16 and proof['axes_match_original_TRAIN']is True
    assert proof['new_prior_fit_or_INITIAL_weights_used']is False
    for key,value in measured.items():
        assert value.shape[0]==2 and value.strides[0]==0 and not value.flags.writeable
        assert not np.shares_memory(value,arrays[key])and np.array_equal(value[0],arrays[key][0])


@pytest.mark.parametrize('fault',['legacy13','missing_valid','F64_price','changed_last_price','wrong_axis','wrong_terminal','false_factory','bool_terminal_exit'])
def test_INITIAL_rejects_legacy_incomplete_mutated_or_wrong_chain_before_use(price_case,monkeypatch,fault):
    plan,docs,arrays=initial_case(price_case)
    if fault=='legacy13':
        for key in w.PRICE_KEYS:arrays.pop(key)
    elif fault=='missing_valid':arrays.pop('joint_path_prediction_valid')
    elif fault=='F64_price':arrays[w.PRICE_KEYS[0]]=arrays[w.PRICE_KEYS[0]].astype(np.float64)
    elif fault=='changed_last_price':arrays[w.PRICE_KEYS[-1]][-1,-1]+=np.float32(1.)
    elif fault=='wrong_axis':arrays['source_rows'][-1]+=1
    elif fault=='wrong_terminal':docs['initial_terminal']['result']=ref('OTHER_RESULT.json')
    elif fault=='bool_terminal_exit':docs['initial_terminal']['exit_code']=False
    else:docs['initial_result']['readout']['actual_device_7250_outputs_match_factory_exactly']=False
    monkeypatch.setattr(archive,'decode_npz',lambda *args:arrays)
    with pytest.raises(ValueError):w._price_initial_constants(plan,docs,{'rows':2},dict.fromkeys(('initial_prediction_archive_decodes','initial_prediction_arrays_decoded'),0))


def test_payload_scratch_guard_capture_has_five_exact_registered_single_open_paths_no_global_hook(monkeypatch):
    captured=[];monkeypatch.setattr(w.sys,'addaudithook',captured.append)
    plan={'model_function':execution.MODEL_FUNCTION,'inputs':{'price_fact_target_arrays':ref('PRICE_FACT_TARGETS.npz')},
        'output_root':'/synthetic/OUTPUT','output_names':['PRICE_FACT_TARGETS.npz']}
    guard=w._price_payload_guard(plan);assert len(captured)==1 and guard['enabled']is False
    audit=captured[0];flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
    with tempfile.TemporaryDirectory(prefix='gx1-price-fact-targets-',dir='/tmp')as directory:
        guard['enabled']=True
        paths=[str(Path(directory)/(key+'.gx1buf'))for key in targets.PRICE_FACT_ARRAY_DTYPES]
        guard['active_temporary_payloads']={path:{'shape':[1],'dtype':'<f8','bytes':8}for path in paths}
        for path in paths:audit('open',(path,None,flags))
        assert guard['temporary_payload_opens']==dict.fromkeys(paths,1)and guard['physical_payload_opens']=={}
        with pytest.raises(PermissionError):audit('open',(paths[0],None,flags))
        with pytest.raises(PermissionError):audit('open',(str(Path(directory)/'UNREGISTERED.gx1buf'),None,flags))
    assert guard['denied_attempts']==2


@pytest.mark.parametrize('fault',['disabled','mode','flags','wrong_model','permissions'])
def test_payload_guard_rejects_wrong_scratch_mode_flags_or_boundary_without_real_open(monkeypatch,fault):
    hooks=[];monkeypatch.setattr(w.sys,'addaudithook',hooks.append)
    plan={'model_function':execution.MODEL_FUNCTION,'inputs':{},'output_root':'/synthetic/OUTPUT','output_names':[]}
    state=w._price_payload_guard(plan);state['enabled']=fault!='disabled'
    with tempfile.TemporaryDirectory(prefix='gx1-price-fact-targets-',dir='/tmp')as directory:
        path=str(Path(directory)/'net_change_bps.gx1buf');state['active_temporary_payloads'][path]={}
        flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0);mode=None
        if fault=='flags':flags=os.O_WRONLY|os.O_CREAT
        if fault=='mode':mode='w+b'
        if fault=='wrong_model':plan['model_function']='native_m5_direction_full_day'
        if fault=='permissions':Path(directory).chmod(0o755)
        with pytest.raises(PermissionError):hooks[0]('open',(path,mode,flags))
    assert state['denied_attempts']==1


def training_plan(case,role):
    spec=spec_from(case);keys=('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics',
        'direction_path_task_contract','direction_path_target_certificate','direction_path_fit_statistics','direction_path_target_arrays',
        'price_fact_task_contract','price_fact_target_certificate','price_fact_fit_statistics','price_fact_target_arrays',
        'initial_plan','initial_result','initial_terminal','initial_prediction')
    return {'role':role,'recipe':copy.deepcopy(execution.RECIPE),'inputs':{key:ref(key+'.json')for key in keys},
        'source_owners':{'worker.py':'a'*64},'metadata':{'model_contract':spec,
        'runtime':{'library_versions':{'synthetic':'same'},'gpu':{'name':'synthetic'}},
        'batch_support':{'batches':3694,'tail_rows':22,'any_known_by_batch':[True]*3694}}}


def test_price_trajectory_binds_exact_source_refs_newM_and_same_WARM_COLD_schedule(price_case):
    warm=training_plan(price_case,'warm');cold=training_plan(price_case,'cold');names=['backbone.weight','readout.price_fact_heads.net_price_mean_bps.weight']
    one=w._price_training_trajectory(warm,names);two=w._price_training_trajectory(cold,names)
    assert one==two and one['raw_scalar_outputs']==7250 and one['frozen_TRAIN_M']==price_case[4]['global_TRAIN_M']
    assert one['schedule']['qualification_batch_order']==[0,3693]and one['schedule']['logical_batches']==2
    assert one['data_refs']['price_fact_target_arrays']==warm['inputs']['price_fact_target_arrays']
    assert one['source_owners']==warm['source_owners']and one['price_known_independent_of_FSM']is True
    scientific=w._price_training_trajectory(training_plan(price_case,'scientific'),names)
    assert scientific['schedule']['logical_batches']==3694 and scientific['schedule']['qualification_batch_order']==[]and scientific['schedule']['tail_rows']==22
    changed=copy.deepcopy(warm);changed['inputs']['price_fact_fit_statistics']['sha256']='b'*64
    assert w._price_training_trajectory(changed,names)!=one
    changed=copy.deepcopy(warm);changed['source_owners']['worker.py']='b'*64
    assert w._price_training_trajectory(changed,names)!=one
    with pytest.raises(ValueError):w._price_training_trajectory(warm,['duplicate','duplicate'])


def test_run_preflight_cannot_create_root_claim_decode_payload_or_construct_model(tmp_path,monkeypatch):
    from gx1.contracts import native_m5_direction_io_firewall_v1 as firewall
    path=tmp_path/'PLAN.json';binding={'path':str(path),'sha256':'a'*64};plan={'role':'data'};calls=[]
    bound={'plan':binding,'plan_value':plan,'output_root':str(tmp_path/'NEVER_CREATED'),'policy':ref('POLICY.json'),'payload_guard':{'enabled':False}}
    monkeypatch.setattr(firewall,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':0})
    monkeypatch.setattr(w,'inspect',lambda p,s,*,admitted:calls.append(('inspect',admitted))or bound)
    monkeypatch.setattr(execution,'require_execution',lambda p,s,r,**kwargs:calls.append(('require',r,kwargs['bound_metadata']))or{'preflight':True})
    def forbidden(*args,**kwargs):raise AssertionError('preflight must end before any write/model/payload')
    monkeypatch.setattr(w.Path,'mkdir',forbidden);monkeypatch.setattr(old.base,'publish_json',forbidden)
    monkeypatch.setattr(w,'execute_initial',forbidden);monkeypatch.setattr(w,'_price_context',forbidden)
    result=w.run(path,binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'
    assert calls==[('inspect',False),('require','data',bound)]and bound['payload_guard']['enabled']is False
