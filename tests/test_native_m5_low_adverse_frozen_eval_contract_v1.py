"""Small supplied-array fixtures. Never reads private artifacts or real payloads."""
import copy
import json

import numpy as np
import pytest

from gx1.contracts import native_m5_low_adverse_frozen_eval_v1 as owner
from gx1.contracts import native_m5_low_adverse_targets_v1 as old
from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract


def _ref(name, digit='a'):
    return {'path':'/synthetic/'+name,'sha256':digit*64}


def _schema(fold):
    coords=[]
    for j,tf in enumerate(old.TIMEFRAMES):
        coords.append({'name':'terminal.'+tf+'.ATR','field':'terminal_move_atr','index':[j], 'mask':'terminal_observed&scale_known','unit':'issue_causal_TF_ATR'})
        for s,side in enumerate(('UP','DOWN')):
            for field in('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper'):
                coords.append({'name':field+'.'+tf+'.'+side+'.ATR','field':field+'_atr','index':[j,s], 'mask':'path_observed&scale_known','unit':'issue_causal_TF_ATR'})
    return old._seal({'schema_version':'gx1_native_m5_price_path_dataset_v1_model_schema','fold_id':fold,
        'base_target_contract_sha256':issue_path_contract()['contract_sha256'],'regression':coords,
        'regression_names':[c['name']for c in coords],'timeframes':list(old.TIMEFRAMES),'side_order':['UP','DOWN'],
        'model_input':False,'unknown_float':'NaN_with_false_mask','levels':_ref(fold+'_LEVELS.json','e')})


def _source(n, year, fold):
    lo=int(np.datetime64(str(year)+'-01-01','ns').astype(np.int64));hi=int(np.datetime64(str(year+1)+'-01-01','ns').astype(np.int64))
    issue=np.asarray([int(np.datetime64(f'{year}-{j//2+1:02d}-01','ns').astype(np.int64))+(j%2)*old.TICK_NS for j in range(n)],np.int64)
    values=np.asarray([[1.75,2.,0.,1.,1.,.25,2.],[-1.75,.5,.5,2.,2.,0.,.5],[2.75,3.,0.,0.,-1.,2.,3.],[-2.75,-1.,2.,3.,3.,0.,0.]],np.float64)
    y=np.zeros((n,35),np.float64);y[:,:7]=values[np.arange(n)%4]
    a={'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64)+100,
        'regression':y,'regression_mask':np.ones((n,35),bool),'regression_available_ns':np.repeat((issue+old.TICK_NS)[:,None],35,axis=1)}
    schema=_schema(fold);sr=_ref(fold+'_SCHEMA.json')
    cert={'schema_version':'gx1_native_m5_price_path_dataset_v1_population_certificate','fold_id':fold,
        'population_role':'FIT'if fold=='F1'else'SCORE','M1_used':False,'TEST_rows':0,'rows':n,'lower_ns':lo,'upper_ns':hi,
        'model_schema':sr,'target_contract_sha256':schema['contract_sha256'],'arrays':_ref(fold+'_TARGETS.npz','b'),
        'array_headers':old._headers(a),'issue_ns_sha256':old._array_sha(issue),'source_rows_sha256':old._array_sha(a['source_rows'])}
    return a,cert,schema,sr


def synthetic_case(n=24, *, unknown=True):
    """Shared real-validator fixture for the new frozen metrics/worker tests."""
    fa,fc,fs,fr=_source(8,2021,'F1')
    task=old.fit_task_contract(source_certificate=fc,source_certificate_ref=_ref('FIT_CERT.json'),source_schema=fs,source_schema_ref=fr,
        design_ref=_ref('OLD_DESIGN.json'),fit_cutoff_ns=fc['upper_ns'],expected_known_counts=[8]*7,batch_rows=4)
    ft,fit=old.project_fit_targets(source_arrays=fa,source_certificate=fc,source_schema=fs,task_contract=task,max_rows=8)
    stats=old.fit_statistics(targets=ft,target_certificate=fit,task_contract=task)
    a,c,s,sr=_source(n,2023,'F2');issue=a['issue_ns'];shape=(n,5)
    state={'issue_ns':issue.copy(),'source_rows':a['source_rows'].copy(),'target_start_ns':np.repeat(issue[:,None],5,axis=1),
        'validity_ns':np.repeat((issue+old.TICK_NS)[:,None],5,axis=1),'mature':np.ones(shape,bool),
        'activity_known':np.ones(shape,bool),'activity':np.ones(shape,bool),'side_known':np.ones(shape,bool),
        'side_up':np.repeat((a['regression'][:,0]>0)[:,None],5,axis=1)}
    if unknown:
        a['regression'][-1,:7]=np.nan;a['regression_mask'][-1,:7]=False;a['regression_available_ns'][-1,:7]=-1
        for key in('mature','activity_known','activity','side_known','side_up'):state[key][-1]=False
        state['target_start_ns'][-1]+=old.TICK_NS;state['validity_ns'][-1]+=old.TICK_NS
        c['array_headers']=old._headers(a)
    native={'schema_version':'gx1_native_future_state_oof_projection_certificate_v1','fold_id':'F2','population_role':'SCORE',
        'model_input':False,'rows':n,'lower_ns':c['lower_ns'],'upper_ns':c['upper_ns'],
        'issue_ns_sha256':c['issue_ns_sha256'],'source_rows_sha256':c['source_rows_sha256'],
        'arrays':_ref('STATE.npz','d'),'array_headers':old._headers(state)}
    scope={'reference':_ref('SCOPE.json'),'value':{'schema_version':'gx1_m5_frozen_2023_scope_authorization_v1',
        'source_preparation_and_focused_qualification_authorized':True,'integrator_automatic_exact_admission_after_qualification_authorized':True,
        'repeat_operator_confirmation_required':False,'development_start_inclusive_UTC':'2023-01-01','development_end_exclusive_UTC':'2024-01-01',
        'registered_issue_rows':n,'max_new_data_qualification_jobs':1,'max_new_frozen_inference_jobs':1,'max_new_research_models':0,
        **{k:False for k in('training_authorized','optimizer_constructions_authorized','optimizer_updates_authorized','backward_authorized',
            'new_normalization_or_target_statistics_fit_authorized','F2_fit_statistics_or_norm_authorized','TEST_authorized',
            'M1_GC_external_macro_authorized','threshold_or_winner_selection_on_SCORE_authorized','live_paper_broker_orders_spending_promotion_authorized',
            'consumed_plan_relaunch_authorized','new_arrays_or_checkpoint_load_before_exact_qualification_and_admission')}}}
    kwargs={'task_contract':task,'FIT_target_certificate':fit,'fit_statistics':stats,'fit_source_schema':fs,
        'source_certificate':c,'source_certificate_ref':_ref('F2_CERT.json'),'source_schema':s,'source_schema_ref':sr,
        'native_state_certificate':native,'native_state_certificate_ref':_ref('STATE_CERT.json'),'scope':scope,
        'expected_known_counts':a['regression_mask'][:,:7].sum(axis=0).tolist()}
    contract=owner.metadata(**kwargs);out,cert,join=owner.project(source_arrays=a,source_certificate=c,native_state=state,contract=contract)
    return {'metadata_kwargs':kwargs,'source_arrays':a,'native_state':state,'task_contract':task,'fit_certificate':fit,
        'fit_statistics':stats,'contract':contract,'targets':out,'target_certificate':cert,'state_join':join,
        'expected_months':[f'2023-{m:02d}'for m in range(1,13)]}


def test_public_projection_preserves_F1_model_identity_and_exact_F64_source():
    c=synthetic_case();task,cert,stats=owner.require_score_data(c['task_contract'],c['target_certificate'],c['fit_statistics'],targets=c['targets'])
    assert task==c['task_contract']and stats==c['fit_statistics']and task['fold_id']=='F1'
    assert cert['source_fold_id']=='F2'and cert['model_fit_fold_id']=='F1'and cert['population_role']=='FROZEN_F1_EVAL'
    assert np.array_equal(c['targets']['target_atr'],c['source_arrays']['regression'][:,:7],equal_nan=True)
    assert all(not a.flags.writeable for a in c['targets'].values())
    assert cert['known_counts']==[23]*7 and cert['unknown_counts']==[1]*7
    assert c['state_join']['exact_window_by_path_known_2x2']==[[1,0],[0,23]]
    assert c['contract']['input_selected_logical_bytes']==24*732 and c['contract']['target_output_logical_bytes']==24*135


def test_metadata_is_payload_free_and_no_fit_functions_are_called(monkeypatch):
    c=synthetic_case()
    def forbidden(*a,**kw):raise AssertionError('forbidden IO/fit')
    monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(old,'fit_task_contract',forbidden);monkeypatch.setattr(old,'fit_statistics',forbidden)
    with monkeypatch.context()as scoped:
        scoped.setattr(old,'_project',forbidden);scoped.setattr(old,'state_eval_masks',forbidden)
        assert owner.metadata(**c['metadata_kwargs'])==c['contract']
    out,cert,join=owner.project(source_arrays=c['source_arrays'],source_certificate=c['metadata_kwargs']['source_certificate'],native_state=c['native_state'],contract=c['contract'])
    owner.require_score_data(c['task_contract'],cert,c['fit_statistics'],targets=out)
    assert join['target_statistics_fits']==join['NN_forwards']==0 and join['training_filter']is False


def test_F64_precision_UNKNOWN_and_all_axis_are_not_quantized_or_filtered():
    c=synthetic_case();a=c['source_arrays'];a['regression'][0,0]=1+2**-40
    kw=c['metadata_kwargs'];kw['source_certificate']['array_headers']=old._headers(a)
    contract=owner.metadata(**kw);out,cert,_=owner.project(source_arrays=a,source_certificate=kw['source_certificate'],native_state=c['native_state'],contract=contract)
    assert out['target_atr'][0,0]==1+2**-40 and out['target_atr'][0,0]!=float(np.float32(1+2**-40))
    assert len(out['issue_ns'])==24 and np.isnan(out['target_atr'][-1]).all()
    assert not out['target_mask'][-1].any()and (out['target_available_ns'][-1]==-1).all()
    assert cert['target_storage_dtype']=='<f8'


@pytest.mark.parametrize('bad',['source_fold','schema_order','base_contract','native_axis','F64_dtype','scope_training','F1stats','expected_support'])
def test_wrong_prefix_source_semantics_and_authority_are_rejected(bad):
    c=synthetic_case();kw=copy.deepcopy(c['metadata_kwargs'])
    if bad=='source_fold':kw['source_certificate']['fold_id']='F1'
    elif bad=='schema_order':
        s=kw['source_schema'];s['regression'][0],s['regression'][1]=s['regression'][1],s['regression'][0]
        kw['source_schema']=old._seal({k:v for k,v in s.items()if k!='contract_sha256'})
        kw['source_certificate']['target_contract_sha256']=kw['source_schema']['contract_sha256']
    elif bad=='base_contract':
        s=kw['source_schema'];s['base_target_contract_sha256']='f'*64;kw['source_schema']=old._seal({k:v for k,v in s.items()if k!='contract_sha256'})
        kw['source_certificate']['target_contract_sha256']=kw['source_schema']['contract_sha256']
    elif bad=='native_axis':kw['native_state_certificate']['issue_ns_sha256']='f'*64
    elif bad=='F64_dtype':kw['source_certificate']['array_headers']['regression']['dtype']='<f4'
    elif bad=='scope_training':kw['scope']['value']['training_authorized']=True
    elif bad=='F1stats':
        s=kw['fit_statistics'];s['fit_cutoff_ns']=owner.LOWER_NS;kw['fit_statistics']=old._seal({k:v for k,v in s.items()if k!='contract_sha256'})
    else:kw['expected_known_counts']=[25]*7
    with pytest.raises(RuntimeError):owner.metadata(**kw)


@pytest.mark.parametrize('bad',['value','availability','state','target_cache','eval_fit_identity'])
def test_project_and_score_byte_binding_rejects_tampering(bad):
    c=synthetic_case()
    if bad=='value':c['source_arrays']['regression'][0,0]+=1
    elif bad=='availability':c['source_arrays']['regression_available_ns'][0,0]+=old.TICK_NS
    elif bad=='state':c['native_state']['side_up'][0,0]=False
    elif bad=='target_cache':
        c['targets']['target_atr'].flags.writeable=True;c['targets']['target_atr'][0,0]+=1
    else:
        x=c['target_certificate'];x['fit_task_contract_sha256']='f'*64;c['target_certificate']=old._seal({k:v for k,v in x.items()if k!='contract_sha256'})
    with pytest.raises(RuntimeError):
        if bad in('target_cache','eval_fit_identity'):owner.require_score_data(c['task_contract'],c['target_certificate'],c['fit_statistics'],targets=c['targets'])
        else:owner.project(source_arrays=c['source_arrays'],source_certificate=c['metadata_kwargs']['source_certificate'],native_state=c['native_state'],contract=c['contract'])


def _guard_case(role='inference',preflight=False):
    name='M5_FROZEN_2023_'+('DATA'if role=='data'else'INFERENCE')+'_20261206_001';path=str(owner.EVIDENCE/(name+'_PLAN.json'));sha='a'*64
    p={'schema_version':owner.SCHEMA,'kind':'native_m5_low_adverse_frozen_eval','model_function':owner.MODEL_FUNCTION,
        'profile':owner.profile(role),'role':role,'name':name,'stage':name.lower(),'output_root':str(owner.EVIDENCE/name),
        'execution':owner.execution_profile(role),'max_invocations':1,'limits':owner.required_limits(role),'metadata':{'runtime':{'observed_utc':'old','version':'same'}},
        **{k:False for k in('training_authorized','scientific_fit_authorized','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')}}
    bound={'plan':{'path':path,'sha256':sha},'plan_value':p,'output_root':p['output_root'],'preflight':preflight,'policy':_ref('POLICY.json'),'payload_guard':{},'live_runtime':{'observed_utc':'now','version':'same'}}
    argv=[str(owner.REPO/'gx1/audit/native_m5_low_adverse_frozen_eval_v1.py'),'--plan-json',path,'--plan-sha256',sha]+(['--preflight']if preflight else[])
    return {'plan_path':path,'plan_sha256':sha,'role':role,'bound_metadata':bound,'environ':owner.environment_binding(path,sha,role),'argv':argv,'executable':str(owner.REPO/'.venv/bin/python'),'cwd':str(owner.REPO)}


@pytest.mark.parametrize('role',['data','inference'])
@pytest.mark.parametrize('preflight',[False,True])
def test_exact_zero_training_role_metadata_and_generic_DATA_route(role,preflight):
    c=_guard_case(role,preflight);p=owner.require_execution(**c)
    assert p['metadata_verified']is True and p['training_authority_granted']is p['optimizer_authority_granted']is False
    assert p['optimizer_update_limit']==0 and 'actual_start_verified_before_NN'not in p
    assert p['forward_limit']==(277 if role=='inference' else 0)
    if role=='data':assert owner.PREFIX not in c['environ']and p['requires_actual_start_guard_before_NN']is False
    else:
        assert c['environ'][owner.PREFIX]=='true'and c['environ']['GX1_TRAINER_MAX_WALL_SECONDS']=='1800'
        assert c['environ']['GX1_TRAINER_MODEL_MAX_WALL_SECONDS']=='1770'
        prior=owner.old_execution.execution_profile('initial');new=owner.execution_profile('inference')
        assert {k:v for k,v in prior.items()if k not in('outer_seconds','internal_seconds')}=={k:v for k,v in new.items()if k not in('outer_seconds','internal_seconds')}


@pytest.mark.parametrize('bad',['fit','update','mixed_env','data_protected_prefix','runtime','argv','resource'])
def test_execution_attestation_rejects_training_authority_or_profile_drift(bad):
    c=_guard_case('data'if bad=='data_protected_prefix'else'inference');p=c['bound_metadata']['plan_value']
    if bad=='fit':p['limits']['model_fits']=1
    elif bad=='update':p['limits']['optimizer_updates']=1
    elif bad=='mixed_env':c['environ']['GX1_NATIVE_OTHER']='true'
    elif bad=='data_protected_prefix':c['environ'][owner.PREFIX]='true'
    elif bad=='runtime':c['bound_metadata']['live_runtime']['version']='different'
    elif bad=='argv':c['argv'].append('--extra')
    else:c['environ']['GX1_CAPPED_MEMORY_BYTES']='1'
    with pytest.raises(RuntimeError):owner.require_execution(**c)


def _delta_fixture(monkeypatch):
    import hashlib
    before='before\n';fragments=['fragment'+str(i)+'\n'for i in range(5)];after=''.join(fragments)+before
    value={'schema_version':'gx1_m5_frozen_2023_launch_only_source_delta_v1','exact_inserted_fragments':{str(i):v for i,v in enumerate(fragments)},
        'all_previous_shell_bytes_exact_after_removing_new_fragments':True,'original_model_data_target_loss_functions_changed':False,
        'hardware_watchdog_or_limits_weakened':False,'new_launcher':False,'data_audit_route_unchanged':True,
        'inference_outer_seconds':1800,'inference_internal_seconds':1770,'after_sha256':hashlib.sha256(after.encode()).hexdigest(),
        'before_sha256':hashlib.sha256(before.encode()).hexdigest(),'reconstructed_before_sha256':hashlib.sha256(before.encode()).hexdigest()}
    monkeypatch.setattr(owner,'LAUNCH_DELTA_VALUE_SHA256',old._sha(value))
    return before,after,{'reference':owner.LAUNCH_DELTA,'value':value}


def test_strict_five_fragment_source_projection_and_tamper_rejection(monkeypatch):
    before,after,delta=_delta_fixture(monkeypatch);assert owner.source_projection(after,delta)==before
    with pytest.raises(RuntimeError):owner.source_projection(after+'changed',delta)
    changed=copy.deepcopy(delta);changed['value']['inference_internal_seconds']=1771
    with pytest.raises(RuntimeError):owner.source_projection(after,changed)
    changed=copy.deepcopy(delta);changed['reference']['sha256']='0'*64
    with pytest.raises(RuntimeError):owner.source_projection(after,changed)


def test_original_F1_data_validator_stays_strict_and_new_eval_is_separate():
    c=synthetic_case()
    with pytest.raises(RuntimeError):old.require_model_data(c['task_contract'],c['target_certificate'],c['fit_statistics'])
    assert owner.require_score_data(c['task_contract'],c['target_certificate'],c['fit_statistics'])[0]==c['task_contract']
