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
    return {'role':role,'name':execution.TRAINING_NAMES[role],
        'schema_version':execution.TRAINING_SCHEMA,'model_function':execution.MODEL_FUNCTION,
        'recipe':copy.deepcopy(execution.RECIPE),'inputs':{key:ref(key+'.json')for key in keys},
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


@pytest.mark.parametrize('fault',[None,'recipe','producer','support','runtime'])
def test_qualified_cold_recovery_uses_original_producer_trajectory(price_case,fault):
    names=['backbone.weight']
    warm=training_plan(price_case,'warm')
    warm.update(name=execution.ABLATION_TRAINING_NAMES['warm'],training_objective={'auxiliary_loss_weight':0.0})
    producer=w._price_training_trajectory(warm,names)
    cold=copy.deepcopy(warm)
    cold.update(role='cold',name=execution.ABLATION_COLD_RECOVERY_NAME,
        cold_recovery={},source_owners={'worker.py':'b'*64})
    docs={'warm_plan':warm,'warm_result':{'trajectory':copy.deepcopy(producer)}}
    if fault=='recipe':cold['recipe']['seed']+=1
    if fault=='producer':docs['warm_result']['trajectory']['source_owners']['worker.py']='c'*64
    if fault=='support':cold['metadata']['batch_support']['tail_rows']=21
    if fault=='runtime':cold['metadata']['runtime']['gpu']['name']='unexpected'
    if fault is None:
        obtained=w._price_training_trajectory_for_execution(cold,docs,names)
        assert obtained==producer and obtained['source_owners']!=cold['source_owners']
    else:
        with pytest.raises(ValueError):
            w._price_training_trajectory_for_execution(cold,docs,names)


def test_price_ablation_binds_method_and_requires_price_support_in_tail(price_case,monkeypatch):
    original = training_plan(price_case,'warm')
    plan = copy.deepcopy(original)
    plan.update(name=execution.ABLATION_TRAINING_NAMES['warm'],
                training_objective=copy.deepcopy(execution.ABLATION_TRAINING_OBJECTIVE))
    names = ['backbone.weight']
    original_trajectory = w._price_training_trajectory(original,names)
    assert w._price_training_trajectory(plan,names)=={
        **original_trajectory,'training_objective':{'auxiliary_loss_weight':0.0}}
    plan['metadata']['batch_support']['any_known_by_batch'] = [True,True]
    known = np.ones((97,288),dtype=np.bool_)
    monkeypatch.setattr(w,'_price_context',lambda *a:{'rows':97,'price_truth':{'net_price_known':known}})
    assert w._price_training_context(plan,{},{})['auxiliary_loss_weight']==0.0
    known[-1] = False
    with pytest.raises(ValueError,match='PRICE_ABLATION_SUPPORT_MATCHES_ALL_ORIGINAL_BATCHES'):
        w._price_training_context(plan,{},{})


def test_run_preflight_cannot_create_root_claim_decode_payload_or_construct_model(tmp_path,monkeypatch):
    from gx1.contracts import native_m5_direction_io_firewall_v1 as firewall
    path=tmp_path/'PLAN.json';binding={'path':str(path),'sha256':'a'*64};plan={'role':'data'};calls=[]
    bound={'plan':binding,'plan_value':plan,'output_root':str(tmp_path/'NEVER_CREATED'),'policy':ref('POLICY.json'),'payload_guard':{'enabled':False}}
    monkeypatch.setattr(firewall,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':0})
    monkeypatch.setattr(execution,'read_plan',lambda p,s:plan)
    monkeypatch.setattr(w,'inspect',lambda p,s,*,admitted:calls.append(('inspect',admitted))or bound)
    monkeypatch.setattr(execution,'require_execution',lambda p,s,r,**kwargs:calls.append(('require',r,kwargs['bound_metadata']))or{'preflight':True})
    def forbidden(*args,**kwargs):raise AssertionError('preflight must end before any write/model/payload')
    monkeypatch.setattr(w.Path,'mkdir',forbidden);monkeypatch.setattr(old.base,'publish_json',forbidden)
    monkeypatch.setattr(w,'execute_initial',forbidden);monkeypatch.setattr(w,'_price_context',forbidden)
    result=w.run(path,binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'
    assert calls==[('inspect',False),('require','data',bound)]and bound['payload_guard']['enabled']is False


@pytest.fixture
def early_capture_case(price_case,tmp_path,monkeypatch):
    """Tiny CPU execution seam with real NPZ/PT publication, never native/CUDA."""
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    spec=spec_from(price_case);truth=price_case[2];rows=spec['FIT_rows'];events=[]
    root=tmp_path/execution.NAMES['initial'];root.mkdir()
    def put(name,value):
        path=tmp_path/name
        raw=value if isinstance(value,bytes)else(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode()
        path.write_bytes(raw)
        return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}
    policy=put('POLICY.json',{'fixture':'admitted'});monkeypatch.setattr(old.base,'POLICY',Path(policy['path']))
    monkeypatch.setattr(execution,'EVIDENCE',tmp_path)
    process={'pid':os.getpid(),'start_ticks':123,'wsl_boot_id':'synthetic-boot','physical_windows_boot_id':20}
    monkeypatch.setattr(core,'checkpoint_process_identity',lambda:copy.deepcopy(process))
    initial_rng=torch.get_rng_state().clone()
    monkeypatch.setattr(core,'training_rng',lambda:{'torch_cpu':torch.get_rng_state().clone()})
    outside={'unchanged':True}
    def state(model):
        return {'state':core.state_sha(model.state_dict()),'full_RNG':core.state_sha(core.training_rng()),
            'modes':{k:v.training for k,v in model.named_modules()},'nonpersistent_buffers':core.state_sha({}),
            'grad_none':all(p.grad is None for p in model.parameters()),'CUDA_initialized':True}
    monkeypatch.setattr(old,'_state',state);monkeypatch.setattr(old,'_outside',lambda model:copy.deepcopy(outside))
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.marker=nn.Parameter(torch.zeros(()))
        @property
        def research_objective(self):return copy.deepcopy(spec)
        def trainable_named_parameters(self):return tuple(self.named_parameters())
        def load_state_dict(self,*args,**kwargs):
            result=super().load_state_dict(*args,**kwargs);events.append('checkpoint_restored');return result
    tiny=Tiny();runtime={'gpu':{'fixture':'CPU seam only'},'CUBLAS_WORKSPACE_CONFIG':':4096:8',
        'deterministic_algorithms':True,'cudnn_deterministic':True,'cudnn_benchmark':False,
        'matmul_allow_tf32':False,'cudnn_allow_tf32':False,'autocast':False,'parameter_dtype':'float32','device':'cuda:0'}
    monkeypatch.setattr(core,'future_cuda_seed_and_runtime',lambda plan:copy.deepcopy(runtime))
    limits=execution.role_limits('initial');batches=(rows+95)//96
    limits.update(NN_forwards=batches,forward_rows=rows,provider_packet_gathers=batches,native_projection_calls=batches)
    inputs={key:put(key+'.npz',b'fixture never decoded')for key in
        ('feature_archive','target_arrays','direction_path_target_arrays','price_fact_target_arrays')}
    inputs.update(normalization=put('normalization.json',{'fixture':True}),scope_authorization=put('scope.json',{'fixture':True}))
    q=put('Q.json',{'fixture':'qualified source only'})
    plan={'role':'initial','name':execution.NAMES['initial'],'output_root':str(root),'model_function':execution.MODEL_FUNCTION,
        'source_commit':'b'*40,'source_qualification':q,'source_owners':{'fixture.py':'c'*64},'source_owner_count':1,
        'inputs':inputs,'recipe':{'seed':7},'execution':execution.execution_profile('initial'),'limits':limits,
        'metadata':{'model_contract':spec,'runtime':{'gpu':runtime['gpu'],'wsl_boot_id':process['wsl_boot_id'],
            'physical_windows_boot_id':process['physical_windows_boot_id']}}}
    binding=put('INITIAL_PLAN.json',plan)
    claim={'plan':binding,'policy':policy,'role':'initial','pid':os.getpid(),'execution':{
        'plan':binding,'role':'initial','preflight':False,'execution':plan['execution'],'initial_baseline_authority_granted':True,
        'training_authority_granted':False,'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False,'power_proof':{'exact_power_verified_before_NN':True,'target_power_limit_w':200}}}
    (root/'CLAIM.json').write_text(json.dumps(claim,sort_keys=True)+'\n')
    ctx={'rows':rows,'target':{key:truth[key].copy()for key in('issue_ns','source_rows')}}
    pending={'NN_forwards','forward_rows','provider_packet_gathers','native_projection_calls','model_constructions',
        'prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations',
        'checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores','score_calls'}
    def context(plan,docs,counts):
        for key,value in limits.items():
            if key not in pending:counts[key]=value
        return ctx
    monkeypatch.setattr(w,'_price_context',context);monkeypatch.setattr(w,'_build_price_model',lambda *args:tiny)
    def forward(model,context,take,counts):
        old._count(counts,'provider_packet_gathers');old._count(counts,'NN_forwards');old._count(counts,'forward_rows',len(take))
        return {key:torch.from_numpy(np.broadcast_to(value,(len(take),*value.shape)).copy())for key,value in expected_factory(spec).items()}
    monkeypatch.setattr(w,'_price_forward',forward)
    monkeypatch.setattr(model_owner.base,'native_direction_path_projection',lambda output,chunk_rows:
        {key:torch.zeros((len(output['activity_logits']),5),dtype=torch.float64)for key in old.DYNAMIC_KEYS})
    monkeypatch.setattr(w,'_source',lambda plan:events.append('source_bookend'))
    publish_npz=old._publish_direction_path_npz;publish_checkpoint=core.publish_checkpoint
    def save_npz(*args):
        result=publish_npz(*args);events.append('NPZ_readback');return result
    def save_checkpoint(*args):
        result=publish_checkpoint(*args);events.append('checkpoint_published');return result
    monkeypatch.setattr(old,'_publish_direction_path_npz',save_npz);monkeypatch.setattr(core,'publish_checkpoint',save_checkpoint)
    def scores(prediction,context,counts,destination):
        events.append('score')
        assert (destination/'INITIAL_PREDICTIONS.npz').is_file()and(destination/'INITIAL.pt').is_file()
        assert counts['checkpoint_readbacks']==counts['model_restores']==1
        old._count(counts,'score_calls',4)
        return {'fixture_scores':True}
    monkeypatch.setattr(w,'_price_readout',scores)
    case=SimpleNamespace(plan=plan,binding=binding,root=root,ctx=ctx,model=tiny,events=events,runtime=runtime,
        process=process,outside=outside,counts=dict.fromkeys(limits,0),core=core,forward=forward,policy=policy)
    yield case
    torch.set_rng_state(initial_rng)


def test_actual_capture_archive_and_checkpoint_readback_precede_first_score(early_capture_case):
    c=early_capture_case;report=w.execute_initial(c.plan,c.binding,c.root,{},c.counts)
    assert c.events.index('NPZ_readback')<c.events.index('checkpoint_published')<c.events.index('checkpoint_restored')<c.events.index('score')
    assert c.events.count('NPZ_readback')==c.events.count('checkpoint_published')==1
    assert c.counts==c.plan['limits']
    checkpoint=torch.load(c.root/'INITIAL.pt',map_location='cpu',weights_only=True)
    capture=checkpoint['forward_capture'];body=copy.deepcopy(capture);digest=body.pop('contract_sha256')
    assert hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==digest
    assert capture['plan']==c.binding and capture['claim_document']['plan']==c.binding and capture['policy']==c.policy
    assert capture['inputs']==c.plan['inputs']and capture['source_qualification']==c.plan['source_qualification']
    assert capture['source_owners']==c.plan['source_owners']and capture['seed']==c.plan['recipe']['seed']
    assert capture['process']==c.process and capture['runtime']==c.runtime
    original_policy=capture['admitted_policy']['json_text'].encode(capture['admitted_policy']['encoding'])
    assert original_policy==Path(c.policy['path']).read_bytes()
    assert hashlib.sha256(original_policy).hexdigest()==capture['admitted_policy']['sha256']==capture['policy']['sha256']

    assert capture['counts_before_checkpoint']['score_calls']==capture['counts_before_checkpoint']['checkpoint_readbacks']==0
    assert capture['counts_before_checkpoint']['prediction_archive_readbacks']==1
    assert capture['complete_baseline']is capture['training_authority']is False
    assert capture['producer_checkpoint_readback_claimed_by_this_seal']is False
    assert report['readout']['forward_capture']['producer_checkpoint_readback_verified']is True
    assert c.core.state_sha(checkpoint['model_state'])==capture['factory']['factory_state']['state']
    assert c.core.state_sha(checkpoint['rng_state'])==capture['factory']['factory_state']['full_RNG']
    arrays=report['readout']['prediction'];assert arrays==capture['prediction']and len(arrays['array_headers'])==16
    with np.load(c.root/'INITIAL_PREDICTIONS.npz',allow_pickle=False)as archive_data:
        assert set(archive_data.files)==set(arrays['array_headers'])
        assert archive_data['joint_path_prediction_valid'].dtype==np.bool_
        for key,header in arrays['array_headers'].items():
            value=archive_data[key]
            assert header=={'shape':list(value.shape),'dtype':value.dtype.str,'sha256':hashlib.sha256(value.tobytes()).hexdigest()}
    assert len(execution.output_names('initial'))==26 and execution.physical_io(c.plan)['total_payload_opens']==18
    assert not(c.root/'RESULT.json').exists()and not(c.root/'TERMINAL.json').exists()
    # Root can later close its mutable policy without losing the actual admission bytes.
    Path(c.policy['path']).write_text('{"fixture":"closed consumed"}\n')
    persisted=torch.load(c.root/'INITIAL.pt',map_location='cpu',weights_only=True)['forward_capture']
    assert persisted['admitted_policy']['json_text'].encode('utf-8')==original_policy
    assert hashlib.sha256(original_policy).hexdigest()==persisted['claim_document']['policy']['sha256']


def test_scorer_failure_preserves_actual_arrays_and_own_state_without_a_complete_baseline(early_capture_case,price_case,monkeypatch):
    c=early_capture_case
    def fail(*args):raise RuntimeError('scorer stopped after authenticated capture')
    monkeypatch.setattr(w,'_price_readout',fail)
    with pytest.raises(RuntimeError,match='scorer stopped'):w.execute_initial(c.plan,c.binding,c.root,{},c.counts)
    assert(c.root/'INITIAL_PREDICTIONS.npz').is_file()and(c.root/'INITIAL.pt').is_file()
    checkpoint=torch.load(c.root/'INITIAL.pt',map_location='cpu',weights_only=True)
    assert checkpoint['forward_capture']['complete_baseline']is False
    assert c.counts['score_calls']==0 and c.counts['checkpoint_readbacks']==1
    assert not(c.root/'RESULT.json').exists()and not(c.root/'TERMINAL.json').exists()
    # Existing consumer remains fail-closed; a capture cannot replace its COMPLETE chain.
    plan,docs,_=initial_case(price_case);docs['initial_result']['complete']=False
    docs['initial_result']['readout']['forward_capture']=checkpoint['forward_capture']
    docs['initial_terminal']['status']='FAILED_CONSUMED'
    def forbidden_decode(*args):raise AssertionError('incomplete capture must fail before archive decoding')
    monkeypatch.setattr(archive,'decode_npz',forbidden_decode)
    with pytest.raises(ValueError,match='AUTHENTIC_OWN_INITIAL_CHAIN'):
        w._price_initial_constants(plan,docs,c.ctx,{})


@pytest.mark.parametrize('fault',['forward','state','RNG','outside'])
def test_forward_failure_or_bookend_mutation_has_no_capture_seal(early_capture_case,monkeypatch,fault):
    c=early_capture_case
    def forward(*args):
        if fault=='forward':raise RuntimeError('synthetic forward failure')
        result=c.forward(*args)
        if fault=='state':c.model.marker.data.add_(1)
        elif fault=='RNG':torch.rand(1)
        else:c.outside['unchanged']=False
        return result
    monkeypatch.setattr(w,'_price_forward',forward)
    with pytest.raises((RuntimeError,ValueError)):w.execute_initial(c.plan,c.binding,c.root,{},c.counts)
    assert not(c.root/'INITIAL_PREDICTIONS.npz').exists()and not(c.root/'INITIAL.pt').exists()
    assert 'score'not in c.events


@pytest.mark.parametrize('fault',['claim','policy','plan','source_Q','input','archive','axis_header','output_header','counts','bool_count','state','RNG','outside','boot'])
def test_early_capture_authentication_rejects_tampering_before_checkpoint(early_capture_case,monkeypatch,fault):
    c=early_capture_case;capture=w._price_capture
    def changed(*args):
        prediction,packet=capture(*args)
        if fault in('claim','policy','plan','source_Q'):
            path={'claim':c.root/'CLAIM.json','policy':Path(c.policy['path']),'plan':Path(c.binding['path']),
                'source_Q':Path(c.plan['source_qualification']['path'])}[fault]
            path.write_text('{"tampered":true}\n')
        elif fault=='input':Path(c.plan['inputs']['feature_archive']['path']).write_bytes(b'changed fixture')
        elif fault=='archive':
            with(c.root/'INITIAL_PREDICTIONS.npz').open('ab')as f:f.write(b'changed')
        elif fault=='axis_header':packet['readout']['prediction']['array_headers']['issue_ns']['sha256']='f'*64
        elif fault=='output_header':packet['readout']['prediction']['array_headers'].pop(w.PRICE_KEYS[-1])
        elif fault=='counts':c.counts['NN_forwards']-=1
        elif fault=='bool_count':c.counts['NN_forwards']=True
        elif fault=='state':c.model.marker.data.add_(1)
        elif fault=='RNG':torch.rand(1)
        elif fault=='outside':c.outside['unchanged']=False
        else:c.process['physical_windows_boot_id']+=1
        return prediction,packet
    monkeypatch.setattr(w,'_price_capture',changed)
    with pytest.raises((ValueError,KeyError)):
        w.execute_initial(c.plan,c.binding,c.root,{},c.counts)
    assert not(c.root/'INITIAL.pt').exists()and 'score'not in c.events


@pytest.mark.parametrize('fault',['model_state','rng_state','capture_metadata','named_modes','admitted_policy'])
def test_checkpoint_disk_readback_checks_actual_tree_before_any_scorer(early_capture_case,monkeypatch,fault):
    c=early_capture_case;publish=c.core.publish_checkpoint
    def changed(path,capsule):
        binding=publish(path,capsule);value=torch.load(path,map_location='cpu',weights_only=True)
        if fault=='model_state':value['model_state']['marker'].add_(1)
        elif fault=='rng_state':value['rng_state']['torch_cpu'][0]^=1
        elif fault=='capture_metadata':value['forward_capture']['seed']+=1
        elif fault=='admitted_policy':value['forward_capture']['admitted_policy']['json_text']='{}'
        else:value['named_modes']['']=not value['named_modes']['']
        torch.save(value,path)
        return binding
    monkeypatch.setattr(c.core,'publish_checkpoint',changed)
    with pytest.raises(ValueError,match='INITIAL_DISK_TREE'):
        w.execute_initial(c.plan,c.binding,c.root,{},c.counts)
    assert(c.root/'INITIAL_PREDICTIONS.npz').is_file()and 'score'not in c.events
    assert c.counts['checkpoint_readbacks']==c.counts['model_restores']==0



_REPORT_SCORER=w._price_readout
_REPORT_PAYLOAD_GUARD=w._price_payload_guard


@pytest.fixture
def cpu_report_case(early_capture_case,price_case,direction_path_setup,tmp_path,monkeypatch):
    """Worker seams only: real small NPZ/PT bytes; metadata authority is mocked.

    Mathematical target validators keep their existing dedicated coverage. This
    fixture mocks the joint certificate boundary, not source/policy admission.
    """
    import platform
    from gx1.contracts import native_m5_low_adverse_targets_v1 as joint
    from gx1.contracts import market_state_ta_integrated_objective_v1 as state_objective
    c=early_capture_case;args=price_case[0];truth=copy.deepcopy(price_case[2]);n=len(truth['issue_ns'])
    def put(name,value):
        path=tmp_path/name
        path.write_text(json.dumps(value,sort_keys=True,allow_nan=False)+'\n')
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    flat={key:truth[key].copy()for key in('issue_ns','source_rows')}
    flat.update({'fixture_'+str(j):np.full((n,1),float(j),np.float64)for j in range(17)})
    direction=copy.deepcopy(direction_path_setup[2]);packets={}
    for key,values in(('target_arrays',flat),('direction_path_target_arrays',direction),('price_fact_target_arrays',truth)):
        packets[key]=archive._publish_direction_path_npz(tmp_path,'report_'+key+'.npz',values)
    support={'fixture_rows':n};stats=copy.deepcopy(args['fit_statistics']);stats['prefit_batch_support']=support
    certificate={**copy.deepcopy(args['target_certificate']),'array_headers':packets['target_arrays']['array_headers']}
    metadata={'task_contract':args['task_contract'],'target_certificate':certificate,'fit_statistics':stats,
        'direction_path_task_contract':args['direction_path_task_contract'],
        'direction_path_target_certificate':{'array_headers':packets['direction_path_target_arrays']['array_headers']},
        'direction_path_fit_statistics':args['direction_path_fit_statistics'],'price_fact_task_contract':price_case[3],
        'price_fact_target_certificate':{'array_headers':packets['price_fact_target_arrays']['array_headers']},
        'price_fact_fit_statistics':price_case[4],'normalization':args['input_normalization'],'input_binding':args['input_binding'],
        'recipe_reference':{'fixture':True},'data_result':{'fixture':True},'data_terminal':{'fixture':True},'data_qualification':{'fixture':True}}
    shared={key:put('report_'+key+'.json',value)for key,value in metadata.items()}
    shared.update({key:packet['arrays']for key,packet in packets.items()})
    c.plan['inputs'].update(shared);c.plan['metadata']['batch_support']=support
    libraries={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'torch_cuda':torch.version.cuda}
    c.plan['metadata']['runtime']['library_versions']=libraries
    scope=put('REPORT_SCOPE.json',{'fixture':'source-only and unbound for genuine work'})
    c.plan['metadata']['report_source_scope']=scope
    c.binding=put('INITIAL_PLAN.json',c.plan)
    claim=json.loads((c.root/'CLAIM.json').read_text());claim['plan']=c.binding;claim['execution']['plan']=c.binding
    (c.root/'CLAIM.json').write_text(json.dumps(claim,sort_keys=True)+'\n')
    captured=w.execute_initial(c.plan,c.binding,c.root,{},c.counts)
    claim_ref=old.base.ref(c.root/'CLAIM.json');checkpoint=old.base.ref(c.root/'INITIAL.pt')
    inputs={'scope_authorization':scope,'capture_plan':c.binding,'capture_claim':claim_ref,'capture_checkpoint':checkpoint,
        'capture_prediction':captured['readout']['prediction']['arrays'],'capture_source_qualification':c.plan['source_qualification'],
        'capture_preservation_manifest':put('CAPTURE_MANIFEST.json',{'fixture':True}),
        'capture_preservation_receipt':put('CAPTURE_RECEIPT.json',{'fixture':True}),**shared}
    assert set(inputs)==execution.REPORT_INPUTS and len(inputs)==26
    name='SYNTHETIC_INITIAL_REPORT';report_root=tmp_path/name
    monkeypatch.setattr(execution,'REPORT_NAME',name);monkeypatch.setattr(execution,'REPORT_SCOPE',scope)
    limits=execution.report_role_limits();plan={'schema_version':execution.REPORT_SCHEMA,'role':execution.REPORT_ROLE,
        'name':name,'stage':name.lower(),'model_function':execution.MODEL_FUNCTION,'output_root':str(report_root),
        'source_commit':c.plan['source_commit'],'source_qualification':c.plan['source_qualification'],
        'source_owners':c.plan['source_owners'],'inputs':inputs,'metadata':{'model_contract':c.model.research_objective},
        'limits':limits,'execution':{'outer_seconds':120,'internal_seconds':100},'output_names':execution.report_output_names()}
    plan['physical_io']=execution.report_physical_io(plan);binding=put(name+'_PLAN.json',plan)
    docs={key:old.base.read(value)for key,value in inputs.items()if Path(value['path']).suffix=='.json'}
    report_node={'scope_authorization':scope,'source_qualification':plan['source_qualification'],
        'source_preparation_authorized':True,'plan':binding,'stage':plan['stage']}
    report_policy={**dict.fromkeys(execution.FLAGS,False),'fixture_unicode':'opprinnelig \u00e6rlig rapportpolicy',
        'current_work':{'direction_low_adverse_work':{'active_plan':binding,'active_stage':plan['stage'],'prepared_plan':None,
            'direction_path_work':{'price_fact_work':{'initial_report_work':report_node}}}},
        plan['stage']:{'plan':binding,'source_qualification':plan['source_qualification'],'status':'ADMITTED_ONE_USE',
            'execution_authorized':True,'training_authorized':False,'bounded_optimizer_updates_authorized':False,
            'scientific_fit_authorized':False,'TEST_authorized':False,'relaunch_authorized':False,
            'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}}
    old.base.POLICY.write_text(json.dumps(report_policy,sort_keys=True,indent=3,ensure_ascii=False)+'\n')
    # Keep the existing joint target math boundary explicit in this small IO seam.
    monkeypatch.setattr(joint,'require_joint_model_data',lambda task,cert,stats:(task,cert,stats))
    monkeypatch.setattr(joint,'unflatten_joint_targets',lambda values,task_contract:{key:values[key]for key in('issue_ns','source_rows')})
    monkeypatch.setattr(joint,'make_joint_target_certificate',lambda **kwargs:certificate)
    monkeypatch.setattr(old,'joint_batch_support',lambda target:support)
    stops=[]
    monkeypatch.setattr(c.core,'require_checkpoint_parent_stopped',lambda identity:stops.append(copy.deepcopy(identity)))
    def meta(plan,docs,seal):
        body=copy.deepcopy(seal);digest=body.pop('contract_sha256')
        need_digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if digest!=need_digest:raise ValueError('synthetic metadata seal mismatch')
        assert seal['plan']==plan['inputs']['capture_plan']and seal['inputs']==docs['capture_plan']['inputs']
        return {'forward_capture':seal,'model_contract':plan['metadata']['model_contract']}
    monkeypatch.setattr(execution,'require_report_forward_capture_metadata',meta)
    monkeypatch.setattr(execution,'require_report_capture_metadata',lambda plan,docs:{'model_contract':plan['metadata']['model_contract']})
    monkeypatch.setattr(execution,'report_launch_facts',lambda path,sha:{'output_root':str(report_root)})
    monkeypatch.setattr(execution,'report_source_bookends',lambda plan:None)
    monkeypatch.setattr(execution,'require_report_execution',lambda path,sha,**kwargs:{'role':execution.REPORT_ROLE,'plan':binding,'preflight':kwargs['bound_metadata']['preflight']})
    runtime={'schema_version':'gx1_price_fact_initial_report_cpu_runtime_v1','observed_utc':'2026-12-11T00:00:00+00:00',
        'source_commit':plan['source_commit'],'wsl_boot_id':'synthetic-report-boot','library_versions':libraries,
        'cuda_initialized':False,'no_model_or_checkpoint_opened':True,'cpu_only':True}
    monkeypatch.setattr(w,'report_cpu_runtime',lambda:copy.deepcopy(runtime))
    monkeypatch.setattr(w,'_price_readout',_REPORT_SCORER)
    guard={'enabled':False,'denied_attempts':0,'physical_payload_opens':{},'temporary_payload_cleanup_complete':True}
    monkeypatch.setattr(w,'_price_payload_guard',lambda plan:guard)
    return SimpleNamespace(plan=plan,binding=binding,docs=docs,root=report_root,capture=c,guard=guard,
        counts=dict.fromkeys(limits,0),packets=packets,stops=stops,put=put,report_policy=report_policy)


def test_report_authenticates_real_CPU_checkpoint_and_all16_arrays_without_restore(cpu_report_case,monkeypatch):
    c=cpu_report_case
    with w._price_report_zero_model(c.counts):
        prediction,auth,factory,projection=w._price_report_authenticate_capture(c.plan,c.docs,c.counts)
    assert len(prediction)==16 and all(not value.flags.writeable for value in prediction.values())
    assert auth['cpu_checkpoint_authenticated']is auth['original_process_stopped']is True
    assert auth['model_weights_restored']is auth['CPU_reconstruction_used_as_REFERENCE']is False
    assert factory==auth['forward_capture']['factory']and projection==auth['forward_capture']['native20_projection']
    assert c.stops==[auth['forward_capture']['process']]
    assert c.counts['checkpoint_loads']==c.counts['checkpoint_authentication_decodes']==1
    assert c.counts['prediction_archive_decodes']==1 and c.counts['prediction_arrays_decoded']==16
    assert all(c.counts[key]==0 for key in('model_constructions','NN_forwards','model_restores','CUDA_initializations','optimizer_constructions','backward_calls'))


@pytest.mark.parametrize('fault',['model','RNG','state_names','wrong_plan','optimizer','scheduler','updates_bool','bad_authority','seal','live_parent','array_hash'])
def test_report_rejects_invalid_capture_before_scoring(cpu_report_case,monkeypatch,fault):
    c=cpu_report_case;load=torch.load
    def changed(*args,**kwargs):
        value=load(*args,**kwargs)
        if fault=='model':value['model_state']['marker'].add_(1)
        elif fault=='RNG':value['rng_state']['torch_cpu'][0]^=1
        elif fault=='state_names':value['optimizer_parameter_names'].append('absent.parameter')
        elif fault=='wrong_plan':value['plan']={'path':'/synthetic/other.json','sha256':'f'*64}
        elif fault=='optimizer':value['optimizer_state']={}
        elif fault=='scheduler':value['scheduler_state']={}
        elif fault=='updates_bool':value['optimizer_updates']=False
        elif fault=='bad_authority':value['authority']='TRAIN'
        elif fault=='seal':value['forward_capture']['seed']+=1
        elif fault=='array_hash':value['forward_capture']['prediction']['array_headers'][w.PRICE_KEYS[-1]]['sha256']='f'*64
        return value
    monkeypatch.setattr(torch,'load',changed)
    if fault=='live_parent':
        def live(*args):raise ValueError('synthetic parent still running')
        monkeypatch.setattr(c.capture.core,'require_checkpoint_parent_stopped',live)
    with w._price_report_zero_model(c.counts):
        with pytest.raises((ValueError,KeyError,AssertionError)):
            w._price_report_authenticate_capture(c.plan,c.docs,c.counts)
    assert c.counts['score_calls']==0 and c.counts['model_restores']==0


def test_report_context_loads_only19_22_5_targets_matches_capture_and_freezes(cpu_report_case,monkeypatch):
    c=cpu_report_case
    def forbidden(*args,**kwargs):raise AssertionError('feature provider must not be loaded')
    monkeypatch.setattr(old,'_joint_context',forbidden);monkeypatch.setattr(w,'_price_context',forbidden)
    prediction,_,_,_=w._price_report_authenticate_capture(c.plan,c.docs,c.counts)
    ctx=w._price_report_context(c.plan,c.docs,c.counts,prediction)
    assert set(ctx)=={'rows','target','statistics','task','direction_statistics','direction_truth','direction_task','price_truth','price_task','price_statistics'}
    assert c.counts['target_arrays_decoded']==19 and c.counts['direction_path_target_arrays_decoded']==22 and c.counts['price_fact_target_arrays_decoded']==5
    assert c.counts['context_loads']==1 and c.counts['feature_archive_decodes']==c.counts['feature_arrays_decoded']==0
    assert not ctx['price_truth']['net_price_known'][-1,0]and np.isnan(ctx['price_truth']['net_change_bps'][-1,0])
    for packet in(ctx['target'],ctx['direction_truth'],ctx['price_truth']):
        assert all(not value.flags.writeable for value in packet.values())


@pytest.mark.parametrize('fault',['joint_axis','direction_axis','price_axis','UNKNOWN_as_zero','extra_price_array'])
def test_report_context_rejects_axis_and_truth_repair(cpu_report_case,monkeypatch,fault):
    c=cpu_report_case;decode=archive.decode_npz
    def changed(binding,headers):
        values=decode(binding,headers)
        role=next((key for key in('target_arrays','direction_path_target_arrays','price_fact_target_arrays')if c.plan['inputs'][key]==binding),None)
        if(fault=='joint_axis'and role=='target_arrays')or(fault=='direction_axis'and role=='direction_path_target_arrays')or(fault=='price_axis'and role=='price_fact_target_arrays'):
            values['source_rows']=values['source_rows']+1
        elif role=='price_fact_target_arrays'and fault=='UNKNOWN_as_zero':values['net_change_bps'][~values['net_price_known']]=0.
        elif role=='price_fact_target_arrays'and fault=='extra_price_array':values['future_feature']=values['issue_ns']
        return values
    monkeypatch.setattr(archive,'decode_npz',changed)
    prediction,_,_,_=w._price_report_authenticate_capture(c.plan,c.docs,c.counts)
    with pytest.raises(ValueError):w._price_report_context(c.plan,c.docs,c.counts,prediction)


@pytest.mark.parametrize('operation',['constructor','forward','restore','optimizer','CUDA','backward'])
def test_report_boundary_rejects_model_CUDA_restore_optimizer_and_backward(operation):
    counts=dict.fromkeys(execution.report_role_limits(),0)
    module=nn.Linear(1,1);tensor=torch.ones(1,requires_grad=True)
    with pytest.raises(RuntimeError,match='PRICE_FACT_REPORT_FORBIDDEN'):
        with w._price_report_zero_model(counts):
            if operation=='constructor':nn.Linear(1,1)
            elif operation=='forward':module(torch.ones(1))
            elif operation=='restore':module.load_state_dict(module.state_dict())
            elif operation=='optimizer':torch.optim.SGD(module.parameters(),lr=.1)
            elif operation=='CUDA':torch.cuda._lazy_init()
            else:tensor.sum().backward()
    assert sum(counts.values())==1


def test_report_preflight_performs_no_payload_decode_claim_root_or_model(cpu_report_case,monkeypatch):
    c=cpu_report_case
    def forbidden(*args,**kwargs):raise AssertionError('preflight must not perform real work')
    monkeypatch.setattr(w,'_price_report_authenticate_capture',forbidden);monkeypatch.setattr(w,'_price_report_context',forbidden)
    monkeypatch.setattr(old.base,'publish_json',forbidden)
    result=w.run_report(c.binding['path'],c.binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'and not c.root.exists()
    assert c.guard['physical_payload_opens']=={}and c.guard['enabled']is False


def test_real_report_payload_IO_is_exact15_and_completion_is_last(cpu_report_case,monkeypatch):
    import sys,traceback
    from gx1.contracts import native_m5_direction_io_firewall_v1 as io_firewall
    c=cpu_report_case;events=[];payload_open_events=[];hooks=[];active={'value':False}
    # Capture the actual production callback instead of leaving a permanent
    # payload-denial audit hook active in the pytest process after this test.
    with monkeypatch.context()as registration:
        registration.setattr(sys,'addaudithook',hooks.append)
        guard=_REPORT_PAYLOAD_GUARD(c.plan)
    assert len(hooks)==1
    c.guard=guard;monkeypatch.setattr(w,'_price_payload_guard',lambda plan:guard)
    binaries={value['path']for value in c.plan['inputs'].values()if Path(value['path']).suffix in('.npz','.pt')}
    feature=c.capture.plan['inputs']['feature_archive']['path']
    def audit(event,args):
        if not active['value']:return
        if event=='open'and args and not isinstance(args[0],int):
            name=os.fsdecode(os.fspath(args[0]));assert name!=feature,'report cannot open original feature archive'
            if name in binaries:
                payload_open_events.append({'path':name,'guard_enabled':guard['enabled'],
                    'callers':[Path(frame.filename).name+':'+str(frame.lineno)+':'+frame.name
                        for frame in traceback.extract_stack(limit=5)[:-1]]})
        hooks[0](event,args)
    sys.addaudithook(audit)
    original_need=w.need
    def diagnostic_need(ok,reason):
        if reason=='REPORT_EXACT_FIVE_PAYLOAD_IO_ZERO_CUDA'and not bool(ok):
            detail={'actual':guard['physical_payload_opens'],'expected':c.plan['physical_io']['per_path_open_counts'],
                'payload_denied_attempts':guard['denied_attempts'],
                'firewall':io_firewall._STATE,'cuda_initialized':torch.cuda.is_initialized(),'open_events':payload_open_events}
            original_need(False,reason+':'+json.dumps(detail,sort_keys=True,allow_nan=False))
        original_need(ok,reason)
    monkeypatch.setattr(w,'need',diagnostic_need)
    assert old.base.ref.__module__==old.base.sha.__module__=='gx1.audit.native_m5_price_path_research_v1'
    publish=old.base.publish_json
    def record(root,name,packet):
        events.append(name);return publish(root,name,packet)
    monkeypatch.setattr(old.base,'publish_json',record)
    def score(prediction,ctx,counts,root):
        assert len(prediction)==16 and ctx['rows']==4
        for name in set(execution.report_output_names())-{'CLAIM.json','RESULT.json','TERMINAL.json'}:
            old.base.publish_json(root,name,{'synthetic':True})
        old._count(counts,'score_calls',4)
        return {'report_storage':{'synthetic':True}}
    monkeypatch.setattr(w,'_price_readout',score)
    active['value']=True
    try:terminal=w.run_report(c.binding['path'],c.binding['sha256'])
    finally:active['value']=False
    assert terminal['status']=='COMPLETE'and events[0]=='CLAIM.json'and events[-2:]==['RESULT.json','TERMINAL.json']
    assert len(events)==24 and guard['physical_payload_opens']==c.plan['physical_io']['per_path_open_counts']
    assert sum(guard['physical_payload_opens'].values())==15 and len(guard['physical_payload_opens'])==5
    for path in binaries:
        observed=[event for event in payload_open_events if event['path']==path]
        assert len(observed)==3 and all(event['guard_enabled']is True for event in observed)
        assert sum(any(frame.startswith('native_m5_price_path_research_v1.py:')and frame.endswith(':sha')
            for frame in event['callers'])for event in observed)==2,observed
    result=old.base.read(terminal['result']);assert result['counts']==execution.report_role_limits()
    assert result['role']==execution.REPORT_ROLE and result['model_weights_restored']is False and result['checkpoint_authenticated_on_cpu']is True
    assert result['capture_authentication']['forward_capture']['plan']==c.plan['inputs']['capture_plan']
    admitted=result['admitted_policy'];claim=old.base.read(result['claim'])
    assert admitted['json_text'].encode('utf-8')==old.base.POLICY.read_bytes()
    old.base.POLICY.write_text(json.dumps({'status':'CLOSED_AFTER_REPORT'})+'\n')
    assert execution.require_report_admitted_policy(c.plan,claim,admitted)==c.report_policy


def test_report_scorer_failure_has_own_consumed_terminal_and_keeps_capture(cpu_report_case,monkeypatch):
    c=cpu_report_case;before={name:hashlib.sha256((c.capture.root/name).read_bytes()).hexdigest()for name in('INITIAL.pt','INITIAL_PREDICTIONS.npz')}
    def stopped(*args):raise RuntimeError('synthetic report stop')
    monkeypatch.setattr(w,'_price_readout',stopped)
    with pytest.raises(RuntimeError,match='synthetic report stop'):w.run_report(c.binding['path'],c.binding['sha256'])
    terminal=json.loads((c.root/'TERMINAL.json').read_text());assert terminal['status']=='FAILED_CONSUMED'
    assert not(c.root/'RESULT.json').exists()and terminal['counts']['NN_forwards']==terminal['counts']['model_restores']==0
    assert before=={name:hashlib.sha256((c.capture.root/name).read_bytes()).hexdigest()for name in before}


def test_explicit_composite_reference_decodes_actual16_without_weakening_legacy(price_case,monkeypatch):
    plan,docs,arrays=initial_case(price_case);called=[]
    report={'schema_version':execution.REPORT_SCHEMA+'_result','role':execution.REPORT_ROLE,'readout':docs['initial_result']['readout']}
    report_plan={'inputs':{key:ref(key+'.json')for key in('capture_plan','capture_claim','capture_checkpoint')}}
    docs['initial_result']=report
    def chain(candidate,documents):
        called.append((candidate,documents));return {'report_result':report,'report_plan':report_plan}
    monkeypatch.setattr(execution,'require_composite_initial_metadata',chain)
    monkeypatch.setattr(archive,'decode_npz',lambda binding,headers:arrays)
    counts={'initial_prediction_archive_decodes':0,'initial_prediction_arrays_decoded':0}
    measured,proof=w._price_initial_constants(plan,docs,{'rows':2},counts)
    assert called and proof['composite_initial_reference']is True and proof['capture_plan']==report_plan['inputs']['capture_plan']
    assert counts=={'initial_prediction_archive_decodes':1,'initial_prediction_arrays_decoded':16}
    assert proof['CPU_reconstruction_used_as_REFERENCE']is False and all(value.shape[0]==2 and value.strides[0]==0 for value in measured.values())


def test_incomplete_composite_chain_fails_before_any_prediction_decode(price_case,monkeypatch):
    plan,docs,_=initial_case(price_case);docs['initial_result']['schema_version']=execution.REPORT_SCHEMA+'_result'
    def incomplete(*args):raise ValueError('synthetic incomplete composite chain')
    def forbidden(*args):raise AssertionError('composite validation must precede archive decode')
    monkeypatch.setattr(execution,'require_composite_initial_metadata',incomplete);monkeypatch.setattr(archive,'decode_npz',forbidden)
    with pytest.raises(ValueError,match='incomplete composite'):w._price_initial_constants(plan,docs,{'rows':2},{})


def test_report_CPU_RNG_snapshot_and_runtime_never_query_CUDA(monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from unittest.mock import patch
    def forbidden(*args,**kwargs):raise AssertionError('CPU report must not query CUDA or its RNG')
    with patch.object(torch.cuda,'get_rng_state_all',forbidden),patch.object(torch.cuda,'get_rng_state',forbidden),\
         patch.object(torch.cuda,'device_count',forbidden),patch.object(torch.cuda,'is_available',forbidden):
        before=core.state_sha(w._price_report_cpu_rng())
        counts=dict.fromkeys(execution.report_role_limits(),0)
        with w._price_report_zero_model(counts):
            live=w.report_cpu_runtime()
            assert live['cuda_initialized']is False and live['cpu_only']is True
            assert live['no_model_or_checkpoint_opened']is True
            assert set(live['library_versions'])=={'python','numpy','torch','torch_cuda'}
        assert core.state_sha(w._price_report_cpu_rng())==before and not torch.cuda.is_initialized()
    assert all(value==0 for value in counts.values())


def test_report_actual_archive_byte_tamper_rejected_before_scoring(cpu_report_case):
    c=cpu_report_case;path=Path(c.plan['inputs']['capture_prediction']['path'])
    with path.open('ab')as output:output.write(b'corrupt authenticated archive')
    with pytest.raises(ValueError,match='PAYLOAD_SHA'):
        w._price_report_authenticate_capture(c.plan,c.docs,c.counts)
    assert c.counts['score_calls']==c.counts['prediction_archive_decodes']==0


def test_report_RNG_mutation_cannot_publish_complete_result(cpu_report_case,monkeypatch):
    c=cpu_report_case
    def score(prediction,ctx,counts,root):
        for name in set(execution.report_output_names())-{'CLAIM.json','RESULT.json','TERMINAL.json'}:
            old.base.publish_json(root,name,{'synthetic':True})
        old._count(counts,'score_calls',4);torch.rand(1)
        # The separate real-IO test observes all opens. Set only this census
        # seam here to reach the RNG bookend after all actual SHA checks.
        c.guard['physical_payload_opens']=copy.deepcopy(c.plan['physical_io']['per_path_open_counts'])
        return {'synthetic':True}
    monkeypatch.setattr(w,'_price_readout',score)
    with pytest.raises(ValueError,match='REPORT_RNG_UNCHANGED_BEFORE_COMPLETION'):
        w.run_report(c.binding['path'],c.binding['sha256'])
    assert not(c.root/'RESULT.json').exists()
    assert json.loads((c.root/'TERMINAL.json').read_text())['status']=='FAILED_CONSUMED'


def test_minimal_report_context_runs_unchanged_direction_and_price_scorers(cpu_report_case,monkeypatch):
    c=cpu_report_case
    # The inherited joint model fixture has synthetic metadata rather than
    # genuine joint19 labels. Keep that existing boundary explicit while the
    # full direction/price scorers consume only the target-only CPU context.
    def joint_scores(prediction,target,statistics,task):
        assert set(target)=={'issue_ns','source_rows'}
        return {'references':{key:{'numerator':1.,'denominator':statistics['global_TRAIN_M']}
            for key in('model_F32','own_INITIAL_F32','frozen_TRAIN_F64')}}
    monkeypatch.setattr(old,'joint_initial_scores',joint_scores)
    with w._price_report_zero_model(c.counts):
        prediction,_,_,_=w._price_report_authenticate_capture(c.plan,c.docs,c.counts)
        ctx=w._price_report_context(c.plan,c.docs,c.counts,prediction)
        c.root.mkdir();scores=_REPORT_SCORER(prediction,ctx,c.counts,c.root)
    assert c.counts['score_calls']==4 and len(list(c.root.iterdir()))==21
    assert scores['report_storage']['complete_reference_TF_raw_packets']==18
    assert scores['price_fact_report_storage']['complete_price_packets']==3
    assert all(cell['denominator']==ctx['price_statistics']['global_TRAIN_M']
        for cell in scores['full7250_objective']['references'].values())
    assert all(c.counts[key]==0 for key in('model_constructions','NN_forwards','model_restores','CUDA_initializations'))


def test_report_admitted_policy_exact_body_authenticates_after_mutable_policy_closes(cpu_report_case):
    c=cpu_report_case;raw=old.base.POLICY.read_bytes()
    claim={'plan':c.binding,'policy':old.base.ref(old.base.POLICY),'role':execution.REPORT_ROLE,'pid':os.getpid()}
    body=w._price_report_admitted_policy(c.plan,claim)
    assert body=={'encoding':'utf-8','sha256':hashlib.sha256(raw).hexdigest(),'json_text':raw.decode('utf-8')}
    old.base.POLICY.write_text(json.dumps({'closed':True})+'\n')
    admitted=execution.require_report_admitted_policy(c.plan,claim,body)
    assert admitted==c.report_policy and old.base.ref(old.base.POLICY)!=claim['policy']


@pytest.mark.parametrize('fault',['encoding','SHA','non_JSON','gate_bool','count_bool','remaining_float','global_truthy'])
def test_report_embedded_admitted_policy_rejects_tampering(cpu_report_case,fault):
    c=cpu_report_case;claim={'plan':c.binding,'policy':old.base.ref(old.base.POLICY),'role':execution.REPORT_ROLE,'pid':os.getpid()}
    body=w._price_report_admitted_policy(c.plan,claim)
    if fault=='encoding':body['encoding']='UTF-16'
    elif fault=='SHA':body['sha256']='f'*64
    else:
        value=copy.deepcopy(c.report_policy)
        if fault=='gate_bool':value[c.plan['stage']]['execution_authorized']=1
        elif fault=='count_bool':value[c.plan['stage']]['claimed_invocations']=False
        elif fault=='remaining_float':value[c.plan['stage']]['remaining_invocations']=1.
        elif fault=='global_truthy':value[execution.FLAGS[0]]=0
        body['json_text']='{malformed'if fault=='non_JSON'else json.dumps(value,sort_keys=True)+'\n'
        body['sha256']=hashlib.sha256(body['json_text'].encode()).hexdigest();claim['policy']['sha256']=body['sha256']
    with pytest.raises((ValueError,KeyError)):
        execution.require_report_admitted_policy(c.plan,claim,body)


def _aligned_price_training_truth(n=4):
    from tests.test_market_state_ta_integrated_objective_v1 import _joint_objective_inputs,_direction_path_truth
    from tests.test_native_m5_price_fact_objective_v1 import price_truth_case
    joint=_joint_objective_inputs(n)
    direction=_direction_path_truth(n)
    delta=int(joint['truth']['issue_ns'][0]-direction['issue_ns'][0])
    for key in('issue_ns','risk_known_through_ns'):
        direction[key]=direction[key]+delta
    observed=direction['first_event_observed']
    direction['first_event_time_ns'][observed]+=delta
    # A known observed PRICE point must survive unconfirmed FSM state.
    direction['state_activity_known'][0]=False;direction['state_activity'][0]=False
    direction['state_direction_known'][0]=False;direction['state_up'][0]=False
    facts=price_truth_case(joint['truth']['issue_ns'],direction['source_rows'])
    ctx={'rows':n,'task':{'fit_cutoff_ns':joint['fold_upper_ns'],
        'observation_contracts':joint['observation_contracts'],'timeframes':['M5','M15','H1','H4','D1']},
        'target':{'issue_ns':joint['truth']['issue_ns'],'source_rows':direction['source_rows'],
            'state_truth':joint['truth'],'target_mask':joint['target_known'].numpy()},
        'direction_truth':direction,'price_truth':facts}
    return joint,direction,facts,ctx



def _cpu_model_optimizer_digest(model,optimizer):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    return core.state_sha(model.state_dict()),core.state_sha(optimizer.state_dict())


@pytest.fixture
def price_step_case(price_case,monkeypatch):
    from tests.test_native_m5_price_fact_direction_v1 import build
    from tests.test_native_m5_low_adverse_mean_v1 import _joint_features
    model=build(price_case);args,base,facts,task,stats=price_case
    ctx={'price_fact':True,'joint':True,'rows':4,'price_truth':copy.deepcopy(facts),'price_task':task,'price_statistics':stats,
        'direction_truth':{key:value for key,value in facts.items()if key in('issue_ns','source_rows')},
        'target':{'state_truth':{},'target_atr':np.zeros((4,5,7),np.float32),'target_mask':np.ones((4,5,7),bool)},
        'direction_loss_context':{'direction_path_fit_statistics':base['direction_path_fit_statistics'],
            'train_M':stats['base_full_day_global_TRAIN_M'],'fit_rows':4,'nominal_batch_rows':96,'fold_upper_ns':task['fit_cutoff_ns']}}
    state={'empty_parent':False,'calls':0}
    def parent(**kwargs):
        state['calls']+=1;out=kwargs['model_output']
        numerator=sum(value.reshape(-1)[:0].sum().double()if state['empty_parent']else value.double().square().sum()for key,value in out.items()if key!='joint_path_prediction_valid')
        return {'numerator':numerator,'observed_denominator':0 if state['empty_parent']else 1,'zero_loss_anchor':numerator*0}
    monkeypatch.setattr(objective.base,'direction_path_loss',parent)
    monkeypatch.setattr(old,'_direction_path_step_sums',lambda packet:{'numerator':float(packet['numerator'].detach())})
    def forbidden(*a,**k):raise AssertionError('legacy loss dispatch must not run for7250')
    for key in('_joint_components','_direction_path_components','_dynamic_components'):monkeypatch.setattr(old,key,forbidden)
    features={key:torch.cat((value,value),dim=0)for key,value in _joint_features().items()}
    def forward(model,context,take,counts):
        old._count(counts,'NN_forwards');old._count(counts,'forward_rows',len(take))
        return model(**{key:value[take]for key,value in features.items()})
    monkeypatch.setattr(w,'_price_forward',forward)
    optimizer=torch.optim.AdamW(model.trainable_parameters(),lr=1e-4)
    counts=dict.fromkeys(('NN_forwards','forward_rows','backward_calls','optimizer_updates','all_null_batches','logical_batches_consumed'),0)
    return SimpleNamespace(model=model,optimizer=optimizer,ctx=ctx,state=state,counts=counts)


def test_explicit_price_step_uses_real_price_loss_and_updates_price_heads_despite_joint_flag(price_step_case):
    c=price_step_case;before={key:head.weight.detach().clone()for key,head in c.model.readout.price_fact_heads.items()}
    result=w._price_training_step(c.model,c.optimizer,c.ctx,np.arange(4),c.counts,logical=0,canonical=0,expected_update=True)
    assert c.ctx['joint']is True and c.state['calls']==1 and result['optimizer_update_applied']is True
    assert result['frozen_TRAIN_M']==c.ctx['price_statistics']['global_TRAIN_M']
    assert result['loss']==pytest.approx((4/96)*result['numerator']/result['frozen_TRAIN_M'])
    assert result['numerator']==pytest.approx(result['base_full_day']['numerator']+result['price_MSE_sum']+result['price_ternary_NLL_sum'])
    assert all(not torch.equal(before[key],head.weight)for key,head in c.model.readout.price_fact_heads.items())
    assert c.counts=={'NN_forwards':1,'forward_rows':4,'backward_calls':1,'optimizer_updates':1,'all_null_batches':0,'logical_batches_consumed':1}
    assert all(value.grad is None for value in c.model.parameters())


def test_price_ablation_step_preserves_auxiliary_parameters_and_uses_price_support(price_step_case):
    c = price_step_case
    c.ctx['auxiliary_loss_weight'] = 0.0
    auxiliary = {name:(p,p.detach().clone()) for name,p in c.model.trainable_named_parameters()
                 if name.startswith('readout.') and not name.startswith('readout.price_fact_heads.')}
    first = w._price_training_step(c.model,c.optimizer,c.ctx,np.arange(4),c.counts,
                                   logical=0,canonical=0,expected_update=True)
    assert first['price_ablation_initial_gradient']=={
        'price_head_weight_data_gradient_nonzero':True,'backbone_data_gradient_zero':True}
    assert first['numerator']==first['price_MSE_sum']+first['price_ternary_NLL_sum']
    assert first['observed_denominator']==2*sum(first['price_known_counts'])
    assert first['base_full_day']['numerator']>0
    assert auxiliary and all(torch.equal(p,before) and p not in c.optimizer.state
                             for p,before in auxiliary.values())
    c.ctx['price_truth']['net_price_known'][:] = False
    c.ctx['price_truth']['net_change_bps'][:] = np.nan
    before = _cpu_model_optimizer_digest(c.model,c.optimizer)
    step = w._price_training_step(c.model,c.optimizer,c.ctx,np.arange(4),c.counts,
                                  logical=1,canonical=1,expected_update=False)
    assert step['base_full_day']['numerator']>0 and step['observed_denominator']==0
    assert step['optimizer_update_applied'] is False and step['loss'] is None
    assert _cpu_model_optimizer_digest(c.model,c.optimizer)==before


def test_price_null_step_preserves_primed_adamw_with_deterministic_fixture(price_step_case):
    c=price_step_case;w._price_training_step(c.model,c.optimizer,c.ctx,np.arange(4),c.counts,logical=0,canonical=0,expected_update=True)
    assert c.optimizer.state
    c.state['empty_parent']=True;c.ctx['price_truth']['net_price_known'][:]=False;c.ctx['price_truth']['net_change_bps'][:]=np.nan
    before=_cpu_model_optimizer_digest(c.model,c.optimizer);rng=torch.get_rng_state().clone()
    result=w._price_training_step(c.model,c.optimizer,c.ctx,np.arange(3,4),c.counts,logical=1,canonical=1,expected_update=False)
    assert result['optimizer_update_applied']is False and result['loss']is result['preclip_total_norm']is None
    # This fixture has dropout0; a real null-batch forward may legitimately advance RNG.
    assert _cpu_model_optimizer_digest(c.model,c.optimizer)==before and torch.equal(torch.get_rng_state(),rng)
    assert c.counts['backward_calls']==c.counts['optimizer_updates']==1 and c.counts['all_null_batches']==1
    assert all(value.grad is None for value in c.model.parameters())


def test_price_support_mismatch_fails_before_backward_or_parameter_update(price_step_case):
    c=price_step_case;before=_cpu_model_optimizer_digest(c.model,c.optimizer)
    with pytest.raises(ValueError,match='EXACT_PRICE_POPULATION_SUPPORT_BEFORE_UPDATE'):
        w._price_training_step(c.model,c.optimizer,c.ctx,np.arange(4),c.counts,logical=0,canonical=0,expected_update=False)
    assert _cpu_model_optimizer_digest(c.model,c.optimizer)==before
    assert c.counts['backward_calls']==c.counts['optimizer_updates']==c.counts['logical_batches_consumed']==0


def test_price_probe_cohort_keeps_B96_and_last_unknown_row():
    _,_,_,ctx=_aligned_price_training_truth(100)
    original,_=old._direction_path_probe_indices(ctx);take,unsupported=w._price_probe_indices(ctx)
    assert len(take)==len(set(take.tolist()))==96 and 99 in take and 99 not in original
    assert np.all(np.diff(take)>0)
    assert all('price:'+label not in unsupported for label in('known','nonzero','down','exact_zero','up','unknown','known_FSM_unconfirmed'))


@pytest.mark.parametrize('weight',[1.0,0.0])
def test_price_probe_real13_autograd_and_encoder_contact_on_synthetic_native_model(price_case,monkeypatch,weight):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from tests.test_native_m5_price_fact_direction_v1 import build
    from tests.test_native_m5_low_adverse_mean_v1 import _joint_features
    price_worker=w;price_objective=globals()['objective']
    _,_,_,_,stats=price_case
    joint,direction,facts,_=_aligned_price_training_truth()
    joint['target_known'][-1,:,1:]=False;joint['target_atr'][~joint['target_known']]=float('nan')
    model=build(price_case);features={key:torch.cat((value,value),dim=0)for key,value in _joint_features().items()}
    optimizer=torch.optim.AdamW(model.trainable_parameters(),lr=1e-4)
    # Synthetic priming only establishes the post-head-update probe precondition.
    first=model(**features)
    sum(value.sum() for key,value in first.items() if
        key in price_worker.PRICE_KEYS or (weight == 1.0 and key != 'joint_path_prediction_valid')).backward()
    optimizer.step();optimizer.zero_grad(set_to_none=True);out=model(**features)
    jp=objective.joint_state_path_loss(**{**joint,'model_output':{key:out[key]for key in old.JOINT_OUTPUT_KEYS}})
    dp=objective.direction_path_loss_sums(model_output={key:out[key]for key in old.DIRECTION_PATH_KEYS},
        direction_truth=direction,fold_upper_ns=joint['fold_upper_ns'])
    rms=torch.tensor(stats['RMS_bps_float64'],dtype=torch.float64)
    pp=price_objective.price_fact_loss_sums(model_output={key:out[key]for key in price_worker.PRICE_KEYS},
        price_truth=facts,fit_rms_bps=rms,fold_upper_ns=joint['fold_upper_ns'])
    scale=(4/96)/stats['global_TRAIN_M']
    keys=old.JOINT_OUTPUT_KEYS[:4]+old.DIRECTION_PATH_KEYS+price_worker.PRICE_KEYS
    numerator = jp['numerator']+dp['numerator']+pp['numerator'] if weight == 1.0 else pp['numerator']
    got=torch.autograd.grad(numerator*scale,tuple(out[key]for key in keys),retain_graph=True,allow_unused=weight==0.0)
    masks=objective._joint_state_path_masks(joint['truth'],rows=4,fold_upper_ns=joint['fold_upper_ns'],
        observation_contracts=joint['observation_contracts'],observation_role='TRAIN')
    known=[torch.as_tensor(masks[key])for key in('A','C','S')]+[joint['target_known']]
    wanted=[]
    for key,label,mask in zip(keys[:3],('activity','side_known','side_up'),known[:3]):
        value=torch.zeros_like(out[key],dtype=torch.float64);z=out[key].detach().double();y=torch.as_tensor(joint['truth'][label])
        value[mask]=torch.where(y,-torch.sigmoid(-z),torch.sigmoid(z))[mask]*scale;wanted.append(value)
    mask=known[3];value=torch.zeros_like(out[keys[3]],dtype=torch.float64)
    value[mask]=2*(out[keys[3]].detach().double()[mask]-joint['target_atr'][mask])/joint['fit_rms_atr'].expand_as(value)[mask].square()*scale
    wanted.append(value)
    extra,extra_masks=old._direction_path_direct_oracle(out,direction,fold_upper_ns=joint['fold_upper_ns'],scale=scale)
    price,price_masks=w._price_direct_oracle(out,facts,fit_rms_bps=stats['RMS_bps_float64'],scale=scale)
    wanted+=extra+price;known+=list(extra_masks)+list(price_masks)
    assert len(got)==len(wanted)==len(known)==13
    # Exercise the probe on the real native autograd graph and real synthetic losses.
    _,_,_,ctx=_aligned_price_training_truth();ctx['target']['target_mask']=joint['target_known'].numpy();ctx['target']['target_atr']=joint['target_atr'].numpy()
    ctx.update(direction_statistics=price_case[1]['direction_path_fit_statistics'],price_statistics=stats,
        direction_loss_context={'fit_rms_atr':joint['fit_rms_atr']},auxiliary_loss_weight=weight)
    proxy=SimpleNamespace(**{key:getattr(old,key)for key in('JOINT_OUTPUT_KEYS','DIRECTION_PATH_KEYS','_count',
        '_joint_batch_truth','_direction_path_batch_truth','_direction_path_direct_oracle','base')})
    proxy._state=lambda value:{'state':_cpu_model_optimizer_digest(value,optimizer)[0],'RNG':archive.base.digest(torch.get_rng_state().numpy()),'modes':{name:module.training for name,module in value.named_modules()}}
    proxy._outside=lambda _:{};proxy._direction_path_step_sums=lambda _:{}
    monkeypatch.setattr(w,'_old',lambda:proxy);monkeypatch.setattr(w,'_price_forward',lambda *a:out)
    packet={'loss':numerator*scale,
        'base_full_day':{'observed_denominator':0},'observed_denominator':pp['observed_denominator'],
        'frozen_TRAIN_M':stats['global_TRAIN_M'],'price_MSE_sum':pp['price_MSE_sum'],
        'price_ternary_NLL_sum':pp['price_ternary_NLL_sum'],'price_fact':pp}
    monkeypatch.setattr(w,'_price_components',lambda *a:packet)
    counts=dict.fromkeys(('direct_loss_autograd_calls','backward_calls','gradient_probe_calls'),0)
    report=w._price_gradient_probe(model,optimizer,ctx,counts)
    assert report['direct_output_order']==list(keys)and len(report['F64_derivative_oracle'])==13
    assert counts=={'direct_loss_autograd_calls':1,'backward_calls':1,'gradient_probe_calls':1}
    assert report['frozen_TRAIN_M']==stats['global_TRAIN_M']and model.training is True
    assert report['parameter_gradient_witness']['encoder_data_gradient_L2']>0
    assert all(value.grad is None for value in model.parameters())
    assert report['direct_gradients_materialized']==[weight==1.0]*10+[True]*3
    if weight==0.0:
        assert report['auxiliary_output_gradients_absent'] is True
        assert report['auxiliary_readout_parameter_gradients_absent'] is True
        assert set(report['nonzero_direct_gradient_counts'])==set(price_worker.PRICE_KEYS)
    for key,actual,expected,mask in zip(keys,got,wanted,known):
        if weight==0.0 and key not in price_worker.PRICE_KEYS:
            assert actual is None
            continue
        bound=8*torch.finfo(torch.float32).eps*expected.abs().clamp_min(scale)
        assert bool(torch.isfinite(actual).all())and bool((actual[~mask]==0).all())
        assert bool(((actual.double()-expected).abs()<=bound).all())
    assert not direction['state_direction_known'][0].any()and facts['net_price_known'][0].all()
    assert torch.count_nonzero(got[-3][0])>0
    assert torch.count_nonzero(got[-1][1])==0  # Known exact-zero class has no conditionalUP target.
    assert not torch.equal(rms,torch.ones_like(rms))
    assert stats['global_TRAIN_M']>stats['base_full_day_global_TRAIN_M']
    wrong=wanted[-3]*(stats['global_TRAIN_M']/stats['base_full_day_global_TRAIN_M'])
    assert not torch.allclose(got[-3].double(),wrong,rtol=1e-6,atol=0)


@pytest.mark.parametrize('role',['warm','cold'])
def test_price_training_preflight_never_claims_opens_payload_or_constructs_model(tmp_path,monkeypatch,role):
    from gx1.contracts import native_m5_direction_io_firewall_v1 as firewall_owner
    root=tmp_path/role;plan={'schema_version':execution.TRAINING_SCHEMA,'model_function':execution.MODEL_FUNCTION,
        'role':role,'output_root':str(root)}
    binding=ref('PLAN.json');guard={'enabled':False,'physical_payload_opens':{}}
    bound={'plan':binding,'plan_value':plan,'output_root':str(root),'payload_guard':guard}
    monkeypatch.setattr(execution,'read_plan',lambda *a:plan)
    monkeypatch.setattr(firewall_owner,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':0})
    seen=[]
    def inspect(*args,admitted):assert admitted is False;return bound
    monkeypatch.setattr(w,'_inspect_price_training',inspect)
    monkeypatch.setattr(execution,'require_training_execution',lambda *args,**kw:seen.append((args,kw))or{'preflight':True})
    def forbidden(*args,**kw):pytest.fail('preflight performed model, numerical, or publication work')
    monkeypatch.setattr(w,'_execute_price_training',forbidden);monkeypatch.setattr(old.base,'publish_json',forbidden)
    monkeypatch.setattr(nn.Module,'__init__',forbidden)
    result=w.run(binding['path'],binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'and len(seen)==1
    assert not root.exists()and guard=={'enabled':False,'physical_payload_opens':{}}


def test_price_scientific_execution_rejects_before_context_factory_or_optimizer(monkeypatch):
    def forbidden(*a,**k):pytest.fail('scientific path must remain closed')
    monkeypatch.setattr(w,'_price_context',forbidden);monkeypatch.setattr(w,'_build_price_model',forbidden)
    with pytest.raises(ValueError,match='PRICE_WARM_COLD_ONLY'):
        w._execute_price_training({'role':'scientific','schema_version':execution.TRAINING_SCHEMA,
            'model_function':execution.MODEL_FUNCTION},{},Path('/never'),{}, {})


def test_price_loop_uses_real_full10_checkpoint_and_restore_for_WARM_COLD_endpoints(price_case,tmp_path,monkeypatch):
    """CPU plumbing proves the new calls; genuine CUDA/process parity remains WARM/COLD work."""
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    warm=training_plan(price_case,'warm');warm.update(schema_version=execution.TRAINING_SCHEMA,
        model_function=execution.MODEL_FUNCTION)
    cold=copy.deepcopy(warm);cold.update(role='cold',name=execution.WARM_COLD_NAMES['cold'])
    initial_ref=ref('INITIAL_RESULT.json');warm['inputs']['initial_result']=cold['inputs']['initial_result']=initial_ref
    runtime=warm['metadata']['runtime'];phase={'value':1};events=[];stopped=[]
    class LoopModel(nn.Module):
        def __init__(self):
            super().__init__();self.backbone=nn.Linear(1,1,bias=False);self.readout=nn.Linear(1,13,bias=False)
            self.research_objective=warm['metadata']['model_contract']
        def forward(self,x):return self.readout(self.backbone(x))
        def trainable_parameters(self):return self.parameters()
        def trainable_named_parameters(self):return self.named_parameters()
    def build(*args):
        events.append('factory');torch.manual_seed(20260911);return LoopModel()
    def rng():return {'torch_cpu':torch.get_rng_state().clone(),'torch_cuda':[]}
    def restore_rng(value):torch.set_rng_state(value['torch_cpu'])
    monkeypatch.setattr(core,'training_rng',rng);monkeypatch.setattr(core,'restore_training_rng',restore_rng)
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None)
    monkeypatch.setattr(core,'future_cuda_seed_and_runtime',lambda _:runtime)
    monkeypatch.setattr(core,'require_checkpoint_parent_stopped',lambda identity:stopped.append(identity))
    monkeypatch.setattr(core,'checkpoint_process_identity',lambda:{'pid':phase['value'],'start_ticks':phase['value']})
    def state(model):
        return {'state':core.state_sha(model.state_dict()),'full_RNG':core.state_sha(rng()),
            'modes':{name:module.training for name,module in model.named_modules()},'grad_none':all(p.grad is None for p in model.parameters())}
    monkeypatch.setattr(old,'_state',state);monkeypatch.setattr(old,'_outside',lambda _: {})
    monkeypatch.setattr(archive,'cuda_state',state);monkeypatch.setattr(archive,'_qualification_outside',lambda _: {})
    monkeypatch.setattr(w,'_build_price_model',build)
    rows=354550;axis=np.arange(rows,dtype=np.int64)
    ctx={'rows':rows,'target':{'issue_ns':axis,'source_rows':axis},'price_statistics':warm['metadata']['model_contract']['price_fact_fit_statistics'],
        'direction_statistics':{'prior_fit_status':'synthetic'}}
    monkeypatch.setattr(w,'_price_context',lambda *a:ctx.copy())
    def initial(*a):events.append('INITIAL16_authentication');return {},{'arrays_verified':16,'weights_loaded':False}
    monkeypatch.setattr(w,'_price_initial_constants',initial)
    monkeypatch.setattr(old,'_direction_path_loss_context',lambda *a:{})
    calls=[]
    def step(model,optimizer,context,take,counts,*,logical,canonical,expected_update):
        assert expected_update is True;calls.append((phase['value'],logical,canonical,len(take)))
        optimizer.zero_grad(set_to_none=True);loss=model(torch.ones(len(take),1)).square().mean();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),1.,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
        for key in('backward_calls','optimizer_updates','logical_batches_consumed'):old._count(counts,key)
        return {'logical_index':logical,'canonical_batch':canonical,'rows':len(take),'optimizer_update_applied':True,
            'loss':float(loss.detach()),'preclip_total_norm':float(norm)}
    monkeypatch.setattr(w,'_price_training_step',step)
    monkeypatch.setattr(w,'_price_gradient_probe',lambda *a:{'synthetic_probe_only':True})
    initial_model=build();factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER',
        'model_contract':initial_model.research_objective,'factory_state':state(initial_model),'outside':{},
        'optimizer_parameter_names':[name for name,_ in initial_model.trainable_named_parameters()]}
    docs={'initial_result':{'factory':factory}}
    counters=lambda:dict.fromkeys(('model_constructions','optimizer_constructions','backward_calls','optimizer_updates',
        'logical_batches_consumed','checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','checkpoint_loads','model_restores'),0)
    events.clear();warm_root=tmp_path/'WARM';warm_root.mkdir();wr=w._execute_price_training(warm,ref('WARM_PLAN.json'),warm_root,docs,counters())
    assert events[:2]==['INITIAL16_authentication','factory']
    cold['inputs'].update(warm_plan=ref('WARM_PLAN.json'),warm_checkpoint=wr['checkpoints']['CURSOR001']['checkpoint'])
    phase['value']=2;cold_root=tmp_path/'COLD';cold_root.mkdir();cr=w._execute_price_training(cold,ref('COLD_PLAN.json'),cold_root,
        {**docs,'warm_result':wr},counters())
    assert calls==[(1,0,0,96),(1,1,3693,22),(2,1,3693,22)]
    assert len(stopped)==1 and stopped[0]['pid']==1
    assert cr['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True}
    a=wr['checkpoints']['REFERENCE_CURSOR002']['receipt_document'];b=cr['checkpoints']['REPLAYED_CURSOR002']['receipt_document']
    assert len(a['proof'])==10 and a['proof']==b['proof']and a['outside']==b['outside']
    assert cr['restored_full10_proof']==wr['checkpoints']['CURSOR001']['receipt_document']['proof']
    assert [v['rows']for v in wr['phase_timing']['steps']]==[96,22]
    assert [v['rows']for v in cr['phase_timing']['steps']]==[22]
    assert len(wr['phase_timing']['checkpoints'])==2 and len(cr['phase_timing']['checkpoints'])==1
    assert 'gradient_probe_seconds'in wr['phase_timing']and 'restore_seconds'in cr['phase_timing']
    assert all('elapsed_seconds'not in step for step in wr['steps']+cr['steps'])


def test_phase_clock_waits_only_for_initialized_CUDA_and_preserves_CPU_RNG(monkeypatch):
    events=[];before=torch.get_rng_state().clone()
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:events.append('sync'))
    monkeypatch.setattr(w.time,'monotonic',lambda:events.append('clock')or 17.)
    assert w._price_phase_time()==17. and events==['sync','clock']
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False);events.clear()
    assert w._price_phase_time()==17. and events==['clock']
    assert torch.equal(before,torch.get_rng_state())


def test_scientific_one_complete_chronological_pass_has15_checkpoints_and_no_restore(price_case,tmp_path,monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    plan=training_plan(price_case,'scientific')
    plan.update(schema_version=execution.TRAINING_SCHEMA,model_function=execution.MODEL_FUNCTION,name=execution.SCI_NAME)
    axis=np.arange(354550,dtype=np.int64);reference={'authenticated':'INITIAL16'};proof={'arrays_verified':16}
    ctx={'rows':354550,'target':{'issue_ns':axis,'source_rows':axis},'price_fact':True,
        'price_statistics':plan['metadata']['model_contract']['price_fact_fit_statistics'],
        'direction_statistics':{'prior_fit_status':'synthetic'}}
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.parameter=nn.Parameter(torch.zeros(1));self.research_objective=plan['metadata']['model_contract']
        def trainable_parameters(self):return self.parameters()
        def trainable_named_parameters(self):return self.named_parameters()
    state=lambda model:{'state':core.state_sha(model.state_dict()),'modes':{k:v.training for k,v in model.named_modules()}}
    factory_model=Tiny();factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER',
        'model_contract':factory_model.research_objective,'factory_state':state(factory_model),'outside':{},
        'optimizer_parameter_names':[k for k,_ in factory_model.named_parameters()]}
    docs={'initial_result':{'factory':factory}}
    monkeypatch.setattr(old,'_state',state);monkeypatch.setattr(old,'_outside',lambda _: {})
    monkeypatch.setattr(w,'_price_context',lambda *a:ctx.copy())
    monkeypatch.setattr(w,'_price_initial_constants',lambda *a:(reference,proof))
    monkeypatch.setattr(w,'_build_price_model',lambda *a:Tiny())
    monkeypatch.setattr(core,'future_cuda_seed_and_runtime',lambda _:plan['metadata']['runtime'])
    monkeypatch.setattr(old,'_direction_path_loss_context',lambda *a:{})
    visits=[];saved=[]
    def step(model,optimizer,context,take,counts,*,logical,canonical,expected_update):
        assert expected_update is True and logical==canonical
        assert np.array_equal(take,np.arange(logical*96,min((logical+1)*96,354550)))
        visits.append((logical,len(take)))
        for key in('NN_forwards','provider_packet_gathers','backward_calls','optimizer_updates','logical_batches_consumed'):
            old._count(counts,key)
        old._count(counts,'forward_rows',len(take))
        return {'logical_index':logical,'canonical_batch':canonical,'rows':len(take)}
    def checkpoint(model,optimizer,trajectory,origin,cursor,steps,scores,runtime,root,name,counts):
        assert origin==ref('SCI_PLAN.json')and len(steps)==cursor and trajectory['schedule']['passes']==1
        saved.append((name,cursor))
        for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips'):old._count(counts,key)
        return {'synthetic_cursor':cursor}
    def readout(model,context,counts,root,initial,initial_ref):
        assert context['initial_reference']is reference and context['initial_reference_authentication']is proof
        for key in('NN_forwards','provider_packet_gathers','native_projection_calls'):old._count(counts,key,3694)
        old._count(counts,'forward_rows',354550);old._count(counts,'score_calls',5)
        for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):old._count(counts,key)
        return {'synthetic_scoring_only':True}
    def forbidden(*a,**k):pytest.fail('SCI must not restore technical weights or run WARM probes')
    monkeypatch.setattr(w,'_price_training_step',step);monkeypatch.setattr(old.previous,'_checkpoint',checkpoint)
    monkeypatch.setattr(w,'_price_trained_readout',readout);monkeypatch.setattr(train,'strict_restore',forbidden)
    monkeypatch.setattr(w,'_price_gradient_probe',forbidden)
    monkeypatch.setattr(train,'release_phase_allocator_cache',lambda model,optimizer,*,label:None)
    keys=('model_constructions','optimizer_constructions','model_fits','NN_forwards','forward_rows','provider_packet_gathers',
        'backward_calls','optimizer_updates','logical_batches_consumed','checkpoint_writes','checkpoint_readbacks',
        'checkpoint_prepublication_roundtrips','native_projection_calls','score_calls','prediction_archive_writes',
        'prediction_archive_readbacks','prediction_prepublication_validations','checkpoint_loads','model_restores')
    counts=dict.fromkeys(keys,0);report=w._execute_price_scientific(plan,ref('SCI_PLAN.json'),tmp_path,docs,counts)
    assert visits==[(i,96 if i<3693 else 22)for i in range(3694)]
    assert saved==[('CURSOR'+str(i).zfill(6),i)for i in range(256,3694,256)]+[('FINAL003694',3694)]
    assert counts['optimizer_updates']==counts['backward_calls']==counts['logical_batches_consumed']==3694
    assert counts['NN_forwards']==counts['provider_packet_gathers']==7388 and counts['forward_rows']==709100
    assert counts['checkpoint_writes']==counts['checkpoint_readbacks']==counts['checkpoint_prepublication_roundtrips']==15
    assert counts['checkpoint_loads']==counts['model_restores']==0 and counts['score_calls']==5
    assert report['one_epoch_completed']is True and report['old_weights_loaded']is False


@pytest.fixture
def scientific_readout_case(price_case,direction_path_setup,tmp_path,monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    args,base,truth,task,stats=price_case;spec=spec_from(price_case);n=len(truth['issue_ns']);events=[]
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.marker=nn.Parameter(torch.zeros(()));self.research_objective=spec
    model=Tiny()
    def state(value):
        return {'state':core.state_sha(value.state_dict()),'full_RNG':core.state_sha(torch.get_rng_state()),
            'modes':{k:v.training for k,v in value.named_modules()},'grad_none':all(p.grad is None for p in value.parameters())}
    monkeypatch.setattr(old,'_state',state);monkeypatch.setattr(old,'_outside',lambda _: {})
    monkeypatch.setattr(w,'_price_phase_time',w.time.monotonic)
    expected=w._factory_outputs(spec)
    original={key:np.broadcast_to(value,(n,*value.shape)).copy()for key,value in expected.items()}
    ctx={'rows':n,'target':{k:truth[k]for k in('issue_ns','source_rows')},'task':args['task_contract'],
        'statistics':args['fit_statistics'],'direction_task':args['direction_path_task_contract'],
        'direction_statistics':args['direction_path_fit_statistics'],'direction_truth':copy.deepcopy(direction_path_setup[2]),
        'price_task':task,'price_statistics':stats,'price_truth':copy.deepcopy(truth),'initial_reference':original,
        'initial_reference_authentication':{'arrays_verified':16,'all_original_TRAIN_rows_and_constants_verified':True,
            'trained_model_used_as_REFERENCE':False}}
    def joint_scores(*args):
        return {'references':{key:{'numerator':1.,'denominator':base['direction_path_fit_statistics']['base_global_TRAIN_M']}
            for key in('model_F32','own_INITIAL_F32','frozen_TRAIN_F64')}}
    monkeypatch.setattr(old,'joint_initial_scores',joint_scores)
    monkeypatch.setattr(old,'_dynamic_base_scores',lambda prediction,context:events.append('score')or joint_scores())
    initial_root=tmp_path/'INITIAL';initial_root.mkdir();baseline_counts={'score_calls':0}
    baseline=w._price_readout(original,ctx,baseline_counts,initial_root)
    baseline['prediction']={'arrays':ref('GENUINE_IN_TEST_INITIAL16.npz')}
    initial={'readout':baseline};trained={key:value.copy()for key,value in original.items()}
    # One known price observation differs while every INITIAL reference stays immutable.
    trained[w.PRICE_KEYS[0]][0,0]=np.float32(truth['net_change_bps'][0,0])
    def forward(model,context,take,counts):
        events.append('forward')
        for key in('NN_forwards','provider_packet_gathers'):old._count(counts,key)
        old._count(counts,'forward_rows',len(take))
        return {key:torch.from_numpy(value[take].copy())for key,value in trained.items()}
    monkeypatch.setattr(w,'_price_forward',forward)
    publish=old._publish_direction_path_npz
    def save(*args):
        result=publish(*args);events.append('archive_readback');return result
    monkeypatch.setattr(old,'_publish_direction_path_npz',save)
    root=tmp_path/'SCI';root.mkdir()
    counts=dict.fromkeys(('NN_forwards','provider_packet_gathers','forward_rows','native_projection_calls',
        'prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations','score_calls'),0)
    return SimpleNamespace(model=model,ctx=ctx,initial=initial,root=root,counts=counts,events=events,
        original=original,trained=trained,state=state)


def test_trained_readout_persists16_before_scoring_and_keeps_authentic_INITIAL_separate(scientific_readout_case):
    c=scientific_readout_case;before=c.state(c.model)
    result=w._price_trained_readout(c.model,c.ctx,c.counts,c.root,c.initial,ref('INITIAL_RESULT.json'))
    assert c.events.index('archive_readback')<c.events.index('score')and c.state(c.model)==before
    assert c.counts['score_calls']==5 and c.counts['NN_forwards']==1 and c.counts['forward_rows']==4
    assert len(list(c.root.iterdir()))==22 and len(result['prediction']['array_headers'])==16
    actual=archive.decode_npz(result['prediction']['arrays'],result['prediction']['array_headers'])
    for key,value in c.trained.items():assert np.array_equal(actual[key],value)
    assert all(np.array_equal(c.ctx['initial_reference'][key],value)for key,value in c.original.items())
    current=old.base.read(result['price_fact_metrics']['references']['model'])
    baseline=old.base.read(result['price_fact_metrics']['references']['own_INITIAL_F32'])
    a=current['queries']['5']['cohorts']['all_price_known'];b=baseline['queries']['5']['cohorts']['all_price_known']
    assert a['SSE_bps2']<b['SSE_bps2']and a['known_count']==b['known_count']
    assert result['full7250_objective']['global_TRAIN_M']==c.ctx['price_statistics']['global_TRAIN_M']
    assert result['native20_projection']['additional_training_observations']is False


@pytest.mark.parametrize('fault',['scorer_failure','parameter','RNG','mode'])
def test_trained_readout_failure_preserves_archive_without_complete_result(scientific_readout_case,monkeypatch,fault):
    c=scientific_readout_case;real=old._dynamic_base_scores;rng=torch.get_rng_state().clone()
    def scorer(*args):
        if fault=='scorer_failure':raise RuntimeError('synthetic scorer failure')
        if fault=='parameter':
            with torch.no_grad():c.model.marker.add_(1.)
        elif fault=='RNG':torch.rand(1)
        elif fault=='mode':c.model.train(False)
        return real(*args)
    monkeypatch.setattr(old,'_dynamic_base_scores',scorer)
    try:
        with pytest.raises((ValueError,RuntimeError)):
            w._price_trained_readout(c.model,c.ctx,c.counts,c.root,c.initial,ref('INITIAL_RESULT.json'))
    finally:torch.set_rng_state(rng)
    assert (c.root/'TRAIN_FINAL.npz').is_file()and not(c.root/'RESULT.json').exists()


def test_SCI_unbound_scope_fails_before_context_payload_or_model(tmp_path,monkeypatch):
    monkeypatch.setattr(execution,'SCI_SCOPE',None)
    from gx1.contracts import native_m5_direction_io_firewall_v1 as firewall_owner
    monkeypatch.setattr(firewall_owner,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':0})
    plan={'schema_version':execution.TRAINING_SCHEMA,'model_function':execution.MODEL_FUNCTION,
        'role':'scientific','name':execution.SCI_NAME,'output_root':str(tmp_path/'NO_CLAIM')}
    monkeypatch.setattr(execution,'read_plan',lambda *a:plan)
    def forbidden(*a,**k):pytest.fail('unqualified SCI entered payload or numerical work')
    monkeypatch.setattr(w,'_price_context',forbidden);monkeypatch.setattr(w,'_execute_price_scientific',forbidden)
    with pytest.raises((ValueError,RuntimeError)):
        w.run('/synthetic/SCI_PLAN.json','a'*64,preflight=True)
    assert not Path(plan['output_root']).exists()


def test_price_training_delta_is_only_exact_phase_observation_and_numerical_owners_are_unchanged():
    import ast
    from collections import Counter
    tree=ast.parse(Path(w.__file__).read_text());nodes={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    digest=lambda node:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
    immutable={
        '_build_price_model':'893cb2983bf682aa7bc97e68094e8446ad517b83da5a9741d4b546c2416eb987',
        '_price_forward':'1698a7419fb50753da45769752659537d11cdbb5217248ffd7e635b98e1f0732',
        '_price_initial_constants':'3c9d7a125876c9e44a521026348a349ae96ddb0767db217f8797f9c8f70246fb',
        '_price_capture':'ad29d1b67ad83823bbc43a3a7206a8444e7e2fce15540f65a0dde4c8d49433b2',
        '_price_readout':'1ad197806cf1ec05f5472fc5fb60de15a9b6489f818cfc8df8d09039382c3cde',
        '_price_step_sums':'59df956d9ac6241c60cb3a0b8731031d4fea7295ad45a055ed5664cb39eeaa5a'}
    assert {key:digest(nodes[key])for key in immutable}==immutable
    assert digest(nodes['_price_phase_time'])=='85e5504e43e68789f3fb33e04cbc4add48b9ea0eb1fe2166e931310e0700dd53'
    exact_timing_statements={
        '09547b4f4f0e6902f455bf9384563bc4efae7f6874777c86cd10bb07f79dcd10':1,
        '0b6cab8b06ef6bd834d785ffcb729edfacbc1196a607f865b6acd94045f08c71':1,
        '183ba2c40866482f47a3b366780a0d984b53f90d883d460835454af6fe658d97':1,
        '2a352f40d23ebd075003eb4e1e1a033609a970a298697c95602bf1455abd2493':1,
        '2b65aebec5e2664612a130220b443adc76b844b1441ef95116697638983f55cf':1,
        '80da4c8f93b27b713b2ea0981a707c5f53b35a453b51ff68ffaf5943d36fa79b':8,
        '9be6127e6fd5d74b9dfcceff477a368acdaa044ac90446d3ec9e43d051a84e48':1,
        'a0016659a5e5c791e632e6012709edf1097d74cf41e5f20c0b47e5bd41f6a41a':1,
        'aa25aa802cdee9fc2c794a2d7396f4cf6d365c77a7845adccb58477f1168613c':1,
        'b2ecef261f0df3727268ad1b3ac7db039ef434c8ac23a035a1ccf33c2e9cef3a':1,
        'baa760506dace3b6fbfb118eab1756dd998cc4b8767b17aa9dd99aec581f1a23':1}
    removed=Counter()
    class StripExactTiming(ast.NodeTransformer):
        def visit(self,node):
            value=digest(node)
            if isinstance(node,ast.stmt)and value in exact_timing_statements:
                removed[value]+=1;return None
            return super().visit(node)
    original=StripExactTiming().visit(copy.deepcopy(nodes['_execute_price_training']))
    assert dict(removed)==exact_timing_statements
    context_calls = [node.func for node in ast.walk(original) if isinstance(node,ast.Call)
                     and isinstance(node.func,ast.Name) and node.func.id=='_price_training_context']
    assert len(context_calls)==1
    context_calls[0].id='_price_context'
    recovery_calls=[node for node in ast.walk(original) if isinstance(node,ast.Call)
                    and isinstance(node.func,ast.Name) and node.func.id=='_price_training_trajectory_for_execution']
    assert len(recovery_calls)==1 and [arg.id for arg in recovery_calls[0].args]==['plan','docs','names']
    recovery_calls[0].func.id='_price_training_trajectory'
    recovery_calls[0].args.pop(1)
    assert digest(original)=='e1d045fbd6e3e0ecfdb7513944a7fb9f9d603f88bcd88c157a87a292c855919c'


@pytest.mark.parametrize('role',['warm','scientific'])
def test_SCI_original_input_backup_excludes_only_own_new_SOURCE_authorities(tmp_path,monkeypatch,role):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    plan={'schema_version':execution.TRAINING_SCHEMA,'model_function':execution.MODEL_FUNCTION,'role':role,
        'name':execution.SCI_NAME if role=='scientific'else execution.WARM_COLD_NAMES['warm'],
        'source_commit':'a'*40,'existing_input_physical_backup':{'fixture':'original physical copies'},
        'inputs':{key:ref(key+suffix)for key,suffix in(('scope_authorization','.json'),('source_bridge','.json'),
            ('mechanics_acceptance','.json'),('feature_archive','.npz'),('normalization','.json'),('target_arrays','.npz'))},
        'metadata':{'runtime':{}}}
    captured=[];guard={'physical_payload_opens':{}}
    monkeypatch.setattr(execution,'read_plan',lambda *a:plan)
    monkeypatch.setattr(execution,'training_launch_facts',lambda *a:{'output_root':str(tmp_path/'NO_CLAIM')})
    monkeypatch.setattr(w,'_price_payload_guard',lambda _:guard);monkeypatch.setattr(w,'_source',lambda _:None)
    monkeypatch.setattr(old.base,'REPO',Path.cwd().resolve())
    def git(*args):
        if args==('branch','--show-current'):return 'work/gx1-current'
        if args==('rev-parse','HEAD'):return 'a'*40
        assert args[0]=='diff';return ''
    monkeypatch.setattr(old.base,'git',git);monkeypatch.setattr(old.base,'read',lambda _: {})
    monkeypatch.setattr(old.base,'ref',lambda value:ref(str(value)))
    monkeypatch.setattr(old.previous,'_physical_backups',lambda backup,values:captured.append((backup,values)))
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    monkeypatch.setattr(core,'collect_future_cuda_runtime_metadata',lambda:{})
    monkeypatch.setattr(core,'future_cuda_runtime_matches',lambda *a:None)
    bound=w._inspect_price_training('/synthetic/PLAN.json','a'*64,admitted=False)
    kept={value['path']for value in captured[0][1]}
    omitted={'scope_authorization'}|({'source_bridge','mechanics_acceptance'}if role=='scientific'else set())
    assert kept=={value['path']for key,value in plan['inputs'].items()if key not in omitted}
    assert bound['payload_guard']['physical_payload_opens']=={}and not(tmp_path/'NO_CLAIM').exists()


@pytest.mark.parametrize('headers', ['exact', 'axis_mismatch', 'last_direction_ulp', 'missing'])
def test_ablation_train_shares_only_authenticated_direction_scores_and_keeps_matched_gate(
    scientific_readout_case, monkeypatch, headers,
):
    from contextlib import nullcontext
    from gx1.audit import native_m5_low_adverse_gradient_runtime_v1 as diagnosis
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.contracts import native_m5_low_adverse_gradient_diagnosis_v1 as contract

    case=scientific_readout_case
    case.ctx['auxiliary_loss_weight']=0.0
    initial_headers = archive._direction_path_npz_array_headers({**case.ctx['target'], **case.original})
    case.initial['readout']['prediction']['array_headers'] = initial_headers
    if headers == 'axis_mismatch':
        initial_headers['source_rows']['sha256'] = '0' * 64
    elif headers == 'last_direction_ulp':
        trained = case.trained[old.DIRECTION_PATH_KEYS[-1]]
        trained.flat[-1] = np.nextafter(trained.flat[-1], np.float32(np.inf))
    elif headers == 'missing':
        initial_headers.pop(old.DIRECTION_PATH_KEYS[0])

    calls = []
    score = evidence.direction_path_score_sums

    def observe_score(**kwargs):
        outputs = kwargs['model_output']
        own_initial = kwargs['reference_outputs']['own_INITIAL_F32']
        assert all((outputs[key] is own_initial[key]) is (headers == 'exact') for key in old.DIRECTION_PATH_KEYS)
        assert set(kwargs['reference_outputs']) == {'own_INITIAL_F32', 'frozen_TRAIN_F64'}
        calls.append(True)
        return score(**kwargs)

    monkeypatch.setattr(evidence, 'direction_path_score_sums', observe_score)
    panel={'canonical_batch':0,'start':0,'stop':4}
    gates={'specialist_gate':{'by_family':{'session_regime_encoder':{'mean':.25}}}}
    monkeypatch.setattr(contract,'price_panels',lambda:[panel])
    monkeypatch.setattr(diagnosis,'_layout',lambda ctx:{})
    monkeypatch.setattr(diagnosis,'_price_routes',lambda model,layout:nullcontext((None,None,None,gates,None)))

    def compare(prediction,ctx,panels):
        assert len(prediction)==16 and ctx is case.ctx
        assert panels==[{'panel':panel,'gates':gates,
            'issue_ns_sha256':old.base.digest(ctx['target']['issue_ns']),
            'source_rows_sha256':old.base.digest(ctx['target']['source_rows'])}]
        return {'calendar_rank_score_calls':1,'additional_model_forwards':0}

    monkeypatch.setattr(w,'_price_ablation_train_measurements',compare)
    result=w._price_trained_readout(case.model,case.ctx,case.counts,case.root,case.initial,ref('INITIAL_RESULT.json'))
    assert calls == [True]
    assert case.counts['NN_forwards']==1 and case.counts['score_calls']==5
    assert len(list(case.root.iterdir()))==22
    assert result['auxiliary_ablation_measurements']=={'calendar_rank_score_calls':1,'additional_model_forwards':0}
