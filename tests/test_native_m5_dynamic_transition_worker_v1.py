"""Small source/metadata/publication gates, never genuine payloads or CUDA."""
import copy
import dataclasses
from pathlib import Path
from types import MappingProxyType
import sys
import numpy as np
import pytest
from gx1.audit import native_m5_first_hit_opportunity_study_v1 as owner
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as execution
from gx1.contracts import market_state_native_m5_targets_v1 as native


def _ref(name):return {'path':'/synthetic/'+name,'sha256':'a'*64}


def _gate_case(admitted=False):
    binding=_ref('PLAN.json');qref=_ref('QUALIFICATION.json');op=_ref('worker.py')
    plan={'role':'data','stage':'dynamic_data','source_commit':'head','operator':op,'source_qualification':qref,
          'source_owners':{'worker.py':'a'*64},'inputs':{'scope_authorization':owner.DYNAMIC_SCOPE,'metadata':_ref('INPUT.json')}}
    gate={'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED','plan':binding,
        'execution_authorized':admitted,'training_authorized':False,'bounded_optimizer_updates_authorized':False,
        'scientific_fit_authorized':False,'TEST_authorized':False,'relaunch_authorized':False,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted),
        'source_qualification':qref,'SOURCE_backup_verified':admitted,'SOURCE_backup':{'receipt':_ref('S_R.json'),'manifest':_ref('S_M.json')}}
    node={'scope_authorization':owner.DYNAMIC_SCOPE,'source_preparation_authorized':True,'source_qualification':qref,
          'jobs':{'data':{'stage':plan['stage'],'plan':binding}}}
    work={'dynamic_state_transition_work':node,'active_stage':plan['stage']if admitted else None,
          'active_plan':binding if admitted else None,'prepared_plan':None}
    policy={**dict.fromkeys(owner.FLAGS,False),'current_work':{'direction_low_adverse_work':work},plan['stage']:gate}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':op,'source_commit':'head',
       'scope_authorization':owner.DYNAMIC_SCOPE,'source_owner_scopes':{execution.DYNAMIC_SCHEMA:plan['source_owners']}}
    return policy,plan,binding,q


@pytest.mark.parametrize('admitted',[False,True])
def test_exact_gate_preserves_zero_update_flags_and_requires_SOURCE(monkeypatch,admitted):
    policy,plan,binding,q=_gate_case(admitted);calls=[]
    monkeypatch.setattr(owner.base,'read',lambda _:q)
    monkeypatch.setattr(owner.previous,'_physical_backups',lambda refs,required:calls.append((refs,required)))
    owner._dynamic_gate(policy,plan,binding,admitted=admitted)
    assert bool(calls)==admitted
    if admitted:
        required=calls[0][1]
        assert binding in required and plan['source_qualification']in required and plan['inputs']['metadata']in required
        assert {'path':str(owner.base.REPO/'worker.py'),'sha256':'a'*64}in required
        policy[plan['stage']]['SOURCE_backup_verified']=False
        with pytest.raises(ValueError,match='DYNAMIC_ACTIVE_SOURCE'):owner._dynamic_gate(policy,plan,binding,admitted=True)


@pytest.mark.parametrize('fault',['role','schema','source','count','flag','job'])
def test_wrong_gate_source_schema_role_or_count_is_rejected(monkeypatch,fault):
    policy,plan,binding,q=_gate_case();monkeypatch.setattr(owner.base,'read',lambda _:q)
    if fault=='role':plan['role']='scientific'
    elif fault=='schema':q['source_owner_scopes']={'old_schema':plan['source_owners']}
    elif fault=='source':q['source_commit']='another'
    elif fault=='count':policy[plan['stage']]['remaining_invocations']=1
    elif fault=='flag':policy['training_enabled']=True
    elif fault=='job':policy['current_work']['direction_low_adverse_work']['dynamic_state_transition_work']['jobs']['data']['plan']=_ref('other.json')
    with pytest.raises(ValueError):owner._dynamic_gate(policy,plan,binding,admitted=False)


def test_physical_preservation_failure_is_not_bypassed(monkeypatch):
    policy,plan,binding,q=_gate_case(True);monkeypatch.setattr(owner.base,'read',lambda _:q)
    def missing(*a):raise ValueError('missing_actual_SOURCE_member')
    monkeypatch.setattr(owner.previous,'_physical_backups',missing)
    with pytest.raises(ValueError,match='missing_actual_SOURCE_member'):owner._dynamic_gate(policy,plan,binding,admitted=True)


def _metadata_case():
    task={'rows':execution.TRAIN_ROWS,'lower_ns':1,'fit_cutoff_ns':10,'issue_ns_sha256':'i','source_rows_sha256':'s'}
    cert={};stats={'prefit_batch_support':{'batches':3694,'tail_rows':22}}
    inputs={k:_ref(k+'.json')for k in('task_contract','target_certificate','fit_statistics','target_arrays','normalization','input_binding')}
    reference={'model_function':execution.JOINT_MODEL_FUNCTION,'role':'initial','recipe':execution.RECIPE,'architecture':{'x':1},'inputs':copy.deepcopy(inputs)}
    docs={'scope_authorization':{'source_preparation_authorized':True,'model_function':execution.DYNAMIC_MODEL_FUNCTION,
        'execution_authorized':False,'training_authorized':False,'heavy_payload_authorized':False,'TEST_authorized':False},
        'task_contract':task,'target_certificate':cert,'fit_statistics':stats,'recipe_reference':reference,
        'normalization':{'fit_population':{'issue_rows':task['rows'],'cutoff_ns':10,'selected_issue_ns_sha256':'i','selected_source_rows_sha256':'s'},'contract_sha256':'normal'},
        'input_binding':{'input_normalization_sha256':'normal'}}
    plan={'role':'data','inputs':dict(inputs,scope_authorization=owner.DYNAMIC_SCOPE),'recipe':execution.RECIPE,
        'architecture':{'x':1},'metadata':{'batch_support':stats['prefit_batch_support']}}
    return plan,docs,task,cert,stats


def test_metadata_binds_same_base_normalization_and_recipe_without_arrays(monkeypatch):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    plan,docs,task,cert,stats=_metadata_case()
    monkeypatch.setattr(targets,'require_joint_model_data',lambda *a:(task,cert,stats))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('metadata opened NPZ'))
    assert owner._dynamic_metadata(plan,docs)==(task,cert,stats)
    plan['inputs']['target_arrays']=_ref('different_arrays.npz')
    with pytest.raises(ValueError,match='DYNAMIC_EXACT_QUALIFIED_BASE'):owner._dynamic_metadata(plan,docs)


def test_preflight_routes_real_metadata_and_guard_without_CLAIM_or_payload(monkeypatch,tmp_path):
    plan={'role':'data','output_root':str(tmp_path/'NEVER_CREATED')};binding=_ref('PLAN.json')
    bound={'plan_value':plan,'plan':binding,'output_root':plan['output_root'],'payload_guard':{'physical_payload_opens':{}}}
    calls=[];monkeypatch.setattr(owner,'_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(owner,'inspect_dynamic',lambda *a,**k:(calls.append(('inspect',k['admitted']))or bound))
    monkeypatch.setattr(execution,'require_dynamic_execution',lambda *a,**k:(calls.append(('guard',k['bound_metadata']is bound))or {'guard':True}))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('preflight opened NPZ'))
    monkeypatch.setattr(owner,'execute_dynamic_data',lambda *a:pytest.fail('preflight executed DATA'))
    result=owner.run_dynamic(Path(binding['path']),binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'
    assert calls==[('inspect',False),('guard',True)] and not Path(plan['output_root']).exists()


def test_payload_guard_denies_before_enable_and_unbound_paths(monkeypatch,tmp_path):
    hooks=[];monkeypatch.setattr(sys,'addaudithook',hooks.append)
    plan={'inputs':{'raw_tape':_ref('SOURCE.npz')},'output_root':str(tmp_path), 'output_names':['DYNAMIC_TARGETS.npz']}
    guard=owner._dynamic_payload_guard(plan);hook=hooks[0]
    with pytest.raises(PermissionError):hook('open',('/synthetic/SOURCE.npz','r',0))
    assert guard['physical_payload_opens']=={}
    guard['enabled']=True;hook('open',('/synthetic/SOURCE.npz','r',0))
    assert guard['physical_payload_opens']=={'/synthetic/SOURCE.npz':1}
    with pytest.raises(PermissionError):hook('open',('/synthetic/OTHER.npz','r',0))
    with pytest.raises(PermissionError):hook('open',('/synthetic/SOURCE.npz','w',0))


def test_NaN_integer_S64_publisher_roundtrip_and_no_overwrite(tmp_path):
    arrays={'float':np.asarray([np.nan,1.25]),'id':np.asarray([b'',b'a'*64],dtype='S64'),
        'clock':np.asarray([1,2],np.int64),'known':np.asarray([False,True])}
    saved=owner._publish_dynamic_npz(tmp_path,'DYNAMIC_TARGETS.npz',arrays)
    with np.load(saved['arrays']['path'],allow_pickle=False)as archive:
        assert set(archive.files)==set(arrays)
        assert np.isnan(archive['float'][0])and archive['id'].dtype==np.dtype('S64')
        assert np.array_equal(archive['clock'],arrays['clock'])
    assert saved['array_headers']['id']['dtype']=='|S64'
    with pytest.raises(Exception):owner._publish_dynamic_npz(tmp_path,'DYNAMIC_TARGETS.npz',arrays)


def test_source_prefix_retains_raw_fields_and_previous_bar_before_cutoff():
    clock=np.arange(1,7,dtype=np.int64)*native.TICK_NS;values=np.ones((6,4),np.float64)
    previous=np.r_[np.nan,np.ones(5)]
    bars=native.NativeTFBarDirections(clock-native.TICK_NS,clock.copy(),clock.copy(),values,previous,previous,
        np.zeros(6,np.int8),np.zeros(6,np.int8),np.arange(6)>0,np.ones(6,np.int64),np.zeros(6,bool))
    tape=native.NativeM5Targets(clock,np.arange(6,dtype=np.int64),values,np.zeros(6,bool),
        MappingProxyType({tf:bars for tf in native.TIMEFRAMES}),MappingProxyType(_ref('manifest.json')),7*native.TICK_NS)
    result=owner._dynamic_train_prefix(tape,4*native.TICK_NS)
    assert result.source_row.tolist()==[0,1,2] and result.cutoff_ns==4*native.TICK_NS
    for tf,b in result.bars_by_timeframe.items():
        assert np.array_equal(b.previous_close,bars.previous_close[:3],equal_nan=True)
    assert len(tape.issue_ns)==6 and tape.cutoff_ns==7*native.TICK_NS


def test_actual_decodes_are_fields59_not_inventory76_and_limits_are_canonical():
    assert len(dataclasses.fields(native.NativeTFBarDirections))*5+4==59
    assert owner.dynamic_role_limits('data')==execution.dynamic_role_limits('data')
    assert owner.dynamic_role_limits('data')['raw_arrays_decoded']==0
    assert owner.dynamic_role_limits('data')['target_arrays_readback']==0
    assert owner.dynamic_role_limits('data')['failed_target_arrays_decoded']==25
    assert owner.dynamic_role_limits('data')['NPZ_file_SHA_checks']==5
    assert owner.dynamic_role_limits('initial')['dynamic_target_arrays_decoded']==25
    assert owner.dynamic_role_limits('initial')['score_calls']==3
    assert owner.dynamic_output_names('data')==execution.dynamic_output_names('data')
    assert len(owner.dynamic_output_names('data'))==6 and len(owner.dynamic_output_names('initial'))==5


def test_dynamic_context_reuses_provider_and_validates_axes_and_priors(monkeypatch):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.audit import native_m5_full_direction_study_v1 as old
    n=3;shape=(n,5);axis=np.arange(n,dtype=np.int64)
    arrays={'issue_ns':axis,'source_rows':axis.copy()}
    a=np.broadcast_to(np.asarray([0,1,0],bool)[:,None],shape)
    up=np.broadcast_to(np.asarray([0,1,1],bool)[:,None],shape);known=np.ones(shape,bool)
    turn=np.broadcast_to(np.asarray([0,1,0],bool)[:,None],shape)
    labels=(known,a,known,up,known,turn)
    masks=(known,~a,a,known);stats={'prior_class_counts':{}}
    for key,mask,label in zip(owner.DYNAMIC_KEYS,masks,(a,up,up,turn)):
        stats['prior_class_counts'][key]=[[int((mask[:,j]&~label[:,j]).sum()),int((mask[:,j]&label[:,j]).sum())]for j in range(5)]
    provider=object();basecontext={'provider':provider,'target':arrays}
    monkeypatch.setattr(owner,'_joint_context',lambda *a:basecontext)
    monkeypatch.setattr(old,'decode_npz',lambda *a:arrays)
    monkeypatch.setattr(objective,'_dynamic_full_truth',lambda *a:labels)
    docs={'dynamic_task_contract':{'array_headers':{}},'dynamic_fit_statistics':stats}
    plan={'inputs':{'dynamic_target_arrays':_ref('DYNAMIC.npz')}}
    counts={'dynamic_target_archive_decodes':0,'dynamic_target_arrays_decoded':0}
    result=owner._dynamic_context(plan,docs,counts)
    assert result['provider']is provider and result['dynamic_truth']is arrays
    assert counts=={'dynamic_target_archive_decodes':1,'dynamic_target_arrays_decoded':25}
    stats['prior_class_counts'][owner.DYNAMIC_KEYS[0]][0][0]+=1
    with pytest.raises(ValueError,match='DYNAMIC_ACTUAL_TRAIN_PRIOR_COHORT'):owner._dynamic_context(plan,docs,counts)


def _raw_lineage_case():
    source={'manifest':_ref('MANIFEST.json'),'cutoff_ns':int(np.datetime64('2026-07-01','ns').astype(np.int64))}
    plan={'inputs':{'raw_plan':_ref('RAW_PLAN.json'),'raw_tape':_ref('RAW_TARGETS.npz'),'native_manifest':source['manifest']}}
    result={'status':'COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT','source_unchanged':True,'test_data_used':False,
        'plan':plan['inputs']['raw_plan'],'target_tape':plan['inputs']['raw_tape'],'source_spec':copy.deepcopy(source)}
    return plan,{'raw_result':result,'raw_plan':{'source_spec':source}}


def test_original_raw_result_lineage_uses_actual_old_ABI_without_new_flags():
    plan,docs=_raw_lineage_case()
    owner._dynamic_raw_lineage(plan,docs)
    assert 'complete'not in docs['raw_result']and 'schema_version'not in docs['raw_result']


@pytest.mark.parametrize('fault',['original_plan','source_spec','status','source_unchanged','test_data_used','target_tape'])
def test_raw_result_must_match_its_actual_original_plan_source_and_completion(fault):
    plan,docs=_raw_lineage_case();result=docs['raw_result']
    if fault=='original_plan':result['plan']=_ref('OTHER_PLAN.json')
    elif fault=='source_spec':result['source_spec']['cutoff_ns']-=300_000_000_000
    elif fault=='status':result['status']='FAILED'
    elif fault=='source_unchanged':result['source_unchanged']=False
    elif fault=='test_data_used':result['test_data_used']=True
    elif fault=='target_tape':result['target_tape']=_ref('OTHER_TAPE.npz')
    with pytest.raises(ValueError,match='DYNAMIC_RAW_SOURCE_IDENTITY'):owner._dynamic_raw_lineage(plan,docs)


def _failed_case():
    inputs=copy.deepcopy(owner.DYNAMIC_FAILED_REFS)
    inputs.update({k:_ref(k+'.json')for k in('scope_authorization','task_contract','target_certificate','fit_statistics',
        'target_arrays','normalization','input_binding','recipe_reference','native_manifest')})
    inputs['scope_authorization']=owner.DYNAMIC_SCOPE
    name=execution.DYNAMIC_FAILED_DATA_NAME
    failed={'name':name,'stage':name.lower(),'role':'data','schema_version':execution.DYNAMIC_SCHEMA,
        'model_function':execution.DYNAMIC_MODEL_FUNCTION,'output_root':str(execution.EVIDENCE/name),
        'source_commit':'old-frozen-head','operator':_ref('old-worker.py'),'source_qualification':_ref('old-Q.json'),
        'source_owners':{'old-worker.py':'b'*64},'inputs':{k:inputs[k]for k in('scope_authorization','task_contract',
            'target_certificate','fit_statistics','target_arrays','normalization','input_binding','recipe_reference','native_manifest')}}
    rawplan=_ref('raw-plan.json');rawresult=_ref('raw-result.json')
    failed['inputs'].update(raw_plan=rawplan,raw_result=rawresult,raw_tape=_ref('raw-tape.npz'))
    claim={'plan':inputs['failed_plan'],'role':'data'}
    terminal={'plan':inputs['failed_plan'],'claim':inputs['failed_claim'],'status':'FAILED_CONSUMED','exit_code':1,
        'source_unchanged':None,'test_data_used':False,'error_type':'ValueError',
        'error':'NATIVE_FUTURE_STATE_DYNAMIC_SUPPORTED_PRIOR:dynamic_quiet_direction_logits',
        'counts':{'raw_archive_decodes':1,'raw_arrays_decoded':59,'state_tape_builds':1,'dynamic_projection_calls':1,
            'target_archive_writes':2,'target_arrays_readback':45,'NN_forwards':0,'optimizer_updates':0,
            'target_statistics_fits':0,'prior_fits':0,'TEST_rows':0}}
    task={'rows':3,'issue_ns_sha256':'i','source_rows_sha256':'s','fit_cutoff_ns':10}
    dc={'schema_version':execution.DYNAMIC_SCHEMA+'_target_certificate','target_contract':native.dynamic_transition_contract(),
        'target_arrays':inputs['failed_target_arrays'],'state_tape':{'arrays':inputs['failed_state_tape'],'array_headers':dict.fromkeys(range(20),{})},
        'array_headers':dict.fromkeys(range(25),{}),'source_manifest':inputs['native_manifest'],'raw_tape':failed['inputs']['raw_tape'],
        **task,'numeric_TRAIN_use_cutoff_ns':10,'physical_parent_cutoff_ns':20,
        'new_state_ATR_and_target_projection_after_TRAIN_cutoff':False,'M1_used':False,
        'future_target_metadata_as_forward_input':False,'TEST_rows':0}
    audit={'status':'MEASURED_UNSUPPORTED_PRIOR_TRAIN_ONLY','target_archive':inputs['failed_target_arrays'],
        'target_certificate':inputs['failed_target_certificate'],'rows':3,'headers_exact':True,'archive_unchanged':True,
        'decoded_arrays':25,'NN_or_optimizer_used':False,'TEST_used':False,'new_priors_fitted':False,
        'per_timeframe':[{'timeframe':tf}for tf in native.TIMEFRAMES]}
    gate={'status':'FAILED_CONSUMED_NO_RELAUNCH','plan':inputs['failed_plan'],'source_qualification':failed['source_qualification'],
        'SOURCE_backup_verified':True,'SOURCE_backup':{'manifest':_ref('old-source-manifest.json'),'receipt':_ref('old-source-receipt.json')},'max_invocations':1,'claimed_invocations':1,'completed_invocations':1,'remaining_invocations':0,
        **dict.fromkeys(('execution_authorized','training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized',
            'TEST_authorized','relaunch_authorized'),False)}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':failed['source_commit'],'operator':failed['operator'],
        'scope_authorization':owner.DYNAMIC_SCOPE,'source_owner_scopes':{execution.DYNAMIC_SCHEMA:failed['source_owners']}}
    docs={'failed_plan':failed,'failed_claim':claim,'failed_terminal':terminal,'failed_target_certificate':dc,
        'support_audit':audit,'task_contract':task}
    remote={failed['source_qualification']['path']:q,rawplan['path']:{'source_spec':{'cutoff_ns':20}},rawresult['path']:{}}
    return {'inputs':inputs,'metadata':{'failed_SOURCE_backup':gate['SOURCE_backup']}},docs,{failed['stage']:gate},remote


def test_recovery_metadata_keeps_actual_failure_and_frozen_source(monkeypatch):
    plan,docs,policy,remote=_failed_case()
    monkeypatch.setattr(owner.base,'read',lambda r:remote[r['path']])
    monkeypatch.setattr(owner,'_dynamic_raw_lineage',lambda *a:None)
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('metadata opened NPZ'))
    assert owner._dynamic_failed_ancestor(plan,docs,policy)is docs['failed_target_certificate']
    assert docs['failed_terminal']['source_unchanged']is None


@pytest.mark.parametrize('fault',['original_ref','terminal','claim','old_gate','old_Q','base_axis','certificate','support_audit'])
def test_recovery_rejects_wrong_original_failure_or_lineage(monkeypatch,fault):
    plan,docs,policy,remote=_failed_case();failed=docs['failed_plan']
    monkeypatch.setattr(owner.base,'read',lambda r:remote[r['path']])
    monkeypatch.setattr(owner,'_dynamic_raw_lineage',lambda *a:None)
    if fault=='original_ref':plan['inputs']['failed_state_tape']=_ref('substitute.npz')
    elif fault=='terminal':docs['failed_terminal']['source_unchanged']=True
    elif fault=='claim':docs['failed_claim']['plan']=_ref('different.json')
    elif fault=='old_gate':policy[failed['stage']]['remaining_invocations']=1
    elif fault=='old_Q':remote[failed['source_qualification']['path']]['source_commit']='current-but-not-original'
    elif fault=='base_axis':failed['inputs']['target_arrays']=_ref('different.npz')
    elif fault=='certificate':docs['failed_target_certificate']['state_tape']['arrays']=_ref('different.npz')
    elif fault=='support_audit':docs['support_audit']['archive_unchanged']=False
    with pytest.raises(ValueError):owner._dynamic_failed_ancestor(plan,docs,policy)


def test_recovery_decodes_only_base19_and_fixed25_without_state_build_or_publication(monkeypatch,tmp_path):
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    issue=np.asarray([1,2,3],np.int64);rows=np.asarray([7,8,9],np.int64)
    flat={'issue_ns':issue,'source_rows':rows};arrays={**flat,**{'field'+str(i):np.zeros((3,5))for i in range(23)}}
    task={'rows':3,'lower_ns':1,'fit_cutoff_ns':10,'issue_ns_sha256':owner.base.digest(issue),'source_rows_sha256':owner.base.digest(rows)}
    inputs={**copy.deepcopy(owner.DYNAMIC_FAILED_REFS),**{k:_ref(k+'.json')for k in('native_manifest','task_contract',
        'target_certificate','fit_statistics','normalization','input_binding')}}
    inputs['target_arrays']=_ref('BASE.npz')
    plan={'inputs':inputs,'metadata':{'batch_support':{'batches':1}}}
    support=[{'prior_support':{cohort:{'negative':0,'positive':0}for cohort in('activity','quiet_direction','active_direction','first_turn')}}for _ in range(5)]
    ds={'prior_class_counts':{k:[[0,0]]*5 for k in owner.DYNAMIC_KEYS},'prior_fit_status':{k:['FITTED']*5 for k in owner.DYNAMIC_KEYS},
        'first_turn_known_counts':[0]*5,'state_union_known_counts':[0]*5}
    dc={'array_headers':{k:{}for k in arrays},'physical_parent_cutoff_ns':20,'numeric_TRAIN_use_cutoff_ns':10,'raw_array_inventory':76}
    docs={'failed_target_certificate':dc,'support_audit':{'per_timeframe':support},'failed_terminal':{'source_unchanged':None}}
    monkeypatch.setattr(owner,'_dynamic_metadata',lambda *a:(task,{'array_headers':{}},{}))
    decoded=[]
    def decode(ref,headers):
        decoded.append(ref)
        return flat if ref==inputs['target_arrays']else arrays
    monkeypatch.setattr(old,'decode_npz',decode)
    monkeypatch.setattr(owner.base,'load_tape',lambda *a:pytest.fail('raw reload'))
    monkeypatch.setattr(native,'build_dynamic_transition_tape',lambda *a,**k:pytest.fail('FSM rebuild'))
    monkeypatch.setattr(native,'gather_dynamic_transition',lambda *a,**k:pytest.fail('new projection'))
    monkeypatch.setattr(owner,'_publish_dynamic_npz',lambda *a,**k:pytest.fail('NPZ republication'))
    monkeypatch.setattr(objective,'dynamic_transition_task_contract',lambda **k:{'source_refs':k['source_refs']})
    monkeypatch.setattr(objective,'dynamic_transition_fit_statistics',lambda **k:ds)
    counts=dict.fromkeys(execution.dynamic_role_limits('data'),0)
    result=owner.execute_dynamic_data(plan,docs,tmp_path,counts)
    assert decoded==[inputs['target_arrays'],inputs['failed_target_arrays']]
    assert counts['failed_target_arrays_decoded']==25 and counts['target_arrays_decoded']==19
    assert counts['NPZ_file_SHA_checks']==2 and counts['raw_arrays_decoded']==counts['state_tape_builds']==counts['dynamic_projection_calls']==0
    assert {p.name for p in tmp_path.iterdir()}=={'DYNAMIC_TASK_CONTRACT.json','DYNAMIC_FIT_STATISTICS.json','DATA_QUALIFICATION.json'}
    assert result['outputs']['dynamic_state_tape']==inputs['failed_state_tape']
    assert result['outputs']['dynamic_target_arrays']==inputs['failed_target_arrays']
    assert result['failed_producer_source_unchanged']is None and result['prior_fit_status']==ds['prior_fit_status']


# Full-day direction source route: small synthetic metadata/caller tests only.

def _direction_buffer_guard(monkeypatch,root):
    # Exercise the actual audit predicate without installing a permanent hook.
    import os
    hooks=[];monkeypatch.setattr(sys,'addaudithook',hooks.append)
    plan={'model_function':owner.DIRECTION_PATH_MODEL_FUNCTION,'inputs':{},'output_root':str(root),'output_names':[]}
    guard=owner._dynamic_payload_guard(plan);guard['enabled']=True;hook=hooks[0];real_open=os.open
    def opened(path,flags,*args,**kwargs):
        if Path(path).suffix=='.gx1buf':hook('open',(str(path),None,flags))
        return real_open(path,flags,*args,**kwargs)
    monkeypatch.setattr(os,'open',opened)
    return guard


def _direction_emit_score_packets(writer,score):
    result={'references':{}}
    for reference,names in execution.direction_path_report_names().items():
        tfrefs={tf:writer(reference,'per_tf',tf,{'timeframe':tf,'known_count':3,'NLL':.5})for tf in names['per_tf']}
        raw=writer(reference,'raw','M5',{'known_count':3,'raw_increment_queries':{'1440':{'known_count':3}}})
        result['references'][reference]={**score['references'][reference],'per_tf_panel_refs':tfrefs,'raw_panel_ref':raw}
    return result

def _direction_meta_case():
    task={'rows':execution.TRAIN_ROWS,'lower_ns':300_000_000_000,'fit_cutoff_ns':1767225600000000000,
        'issue_ns_sha256':'i','source_rows_sha256':'s'}
    stats={'prefit_batch_support':{'batches':3694,'tail_rows':22}}
    inputs={k:_ref(k+('.npz'if k in('target_arrays','raw_tape','state_tape')else'.json'))
        for k in owner.DIRECTION_PATH_DATA_INPUTS}
    inputs['scope_authorization']=owner.DIRECTION_PATH_SCOPE
    scope={'schema':owner.DIRECTION_PATH_SCHEMA,'model_function':owner.DIRECTION_PATH_MODEL_FUNCTION,
        'roles':['data','initial'],'names':owner.DIRECTION_PATH_NAMES,'source_preparation_authorized':True,
        'execution_authorized':False,'training_authorized':False,'heavy_payload_authorized':False,'TEST_authorized':False,
        'raw_scalar_outputs':6386,'recipe':execution.RECIPE,'architecture':{'synthetic':True},
        'base_recipe_reference':inputs['recipe_reference'],'base_data':copy.deepcopy(inputs),
        'qualified_full_state_tape':inputs['state_tape'],'qualified_full_state_certificate':inputs['state_certificate'],
        'design':_ref('DIRECTION_FULL_DAY_LEARNING_CONTRACT_20261210.json'),'state_horizon_minutes':list(native.DIRECTION_PATH_STATE_HORIZONS),
        'hazard_horizon_minutes':list(native.DIRECTION_PATH_HAZARD_HORIZONS),'increment_horizon_minutes':list(native.DIRECTION_PATH_INCREMENT_HORIZONS),
        'timeframes':list(native.TIMEFRAMES)}
    rawsource={'manifest':inputs['native_manifest'],'cutoff_ns':1782864000000000000}
    docs={'scope_authorization':scope,'task_contract':task,'target_certificate':{},'fit_statistics':stats,
        'recipe_reference':{'recipe':execution.RECIPE,'architecture':scope['architecture']},
        'normalization':{'fit_population':{'issue_rows':task['rows'],'cutoff_ns':task['fit_cutoff_ns'],
            'selected_issue_ns_sha256':'i','selected_source_rows_sha256':'s'},'contract_sha256':'norm'},
        'input_binding':{'input_normalization_sha256':'norm'},
        'raw_plan':{'source_spec':rawsource},
        'raw_result':{'status':'COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT','source_unchanged':True,
            'test_data_used':False,'plan':inputs['raw_plan'],'source_spec':rawsource,'target_tape':inputs['raw_tape']},
        'state_certificate':{'target_contract':native.dynamic_transition_contract(),
            'state_tape':{'arrays':inputs['state_tape'],'array_headers':{str(i):{}for i in range(20)}},
            'source_manifest':inputs['native_manifest'],'raw_tape':inputs['raw_tape'],'rows':task['rows'],
            'fit_cutoff_ns':task['fit_cutoff_ns'],'state_source_identity':{'cutoff_ns':task['fit_cutoff_ns']},
            'M1_used':False,'TEST_rows':0,'new_state_ATR_and_target_projection_after_TRAIN_cutoff':False}}
    plan={'role':'data','inputs':inputs,'recipe':execution.RECIPE,'architecture':scope['architecture'],
        'metadata':{'batch_support':stats['prefit_batch_support']}}
    design={k:scope[k]for k in('state_horizon_minutes','hazard_horizon_minutes','increment_horizon_minutes','timeframes')}
    design.update(candidate_model_function=owner.DIRECTION_PATH_MODEL_FUNCTION,raw_scalar_outputs=6386)
    return plan,docs,task,{},stats,design


def test_direction_path_metadata_binds_exact_base_and_existing_state20_without_payload(monkeypatch):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    plan,docs,task,cert,stats,design=_direction_meta_case()
    monkeypatch.setattr(targets,'require_joint_model_data',lambda *_:(task,cert,stats))
    monkeypatch.setattr(owner.base,'read',lambda _:design)
    monkeypatch.setattr(np,'load',lambda *_a,**_k:pytest.fail('metadata opened payload'))
    assert owner._direction_path_metadata(plan,docs)==(task,cert,stats)
    plan['inputs']['target_arrays']=_ref('changed_target.npz')
    with pytest.raises(ValueError,match='BASE_REFERENCE'):
        owner._direction_path_metadata(plan,docs)


@pytest.mark.parametrize('fault',['state_ref','state_cutoff','state_headers','raw_source','design'])
def test_direction_path_metadata_rejects_wrong_registered_fullstate_or_source(monkeypatch,fault):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    plan,docs,task,cert,stats,design=_direction_meta_case()
    monkeypatch.setattr(targets,'require_joint_model_data',lambda *_:(task,cert,stats))
    monkeypatch.setattr(owner.base,'read',lambda _:design)
    if fault=='state_ref':plan['inputs']['state_tape']=_ref('different_state.npz')
    elif fault=='state_cutoff':docs['state_certificate']['state_source_identity']['cutoff_ns']+=native.TICK_NS
    elif fault=='state_headers':docs['state_certificate']['state_tape']['array_headers'].pop('0')
    elif fault=='raw_source':docs['raw_result']['test_data_used']=True
    else:design['raw_scalar_outputs']=70
    with pytest.raises(ValueError):owner._direction_path_metadata(plan,docs)


@pytest.mark.parametrize('admitted',[False,True])
def test_direction_path_gate_exact_new_node_and_zero_optimizer_authority(monkeypatch,admitted):
    policy,plan,binding,q=_gate_case(admitted)
    work=policy['current_work']['direction_low_adverse_work'];node=work.pop('dynamic_state_transition_work')
    work['direction_path_work']=node;node['scope_authorization']=owner.DIRECTION_PATH_SCOPE
    plan['inputs']['scope_authorization']=owner.DIRECTION_PATH_SCOPE
    q['scope_authorization']=owner.DIRECTION_PATH_SCOPE
    q['source_owner_scopes']={owner.DIRECTION_PATH_SCHEMA:plan['source_owners']}
    calls=[];monkeypatch.setattr(owner.base,'read',lambda _:q)
    monkeypatch.setattr(owner.previous,'_physical_backups',lambda pair,required:calls.append(required))
    design=_ref('design.json');docs={'scope_authorization':{'design':design}}
    owner._direction_path_gate(policy,plan,binding,admitted=admitted,documents=docs)
    assert bool(calls)==admitted
    if admitted:assert design in calls[0]
    policy['training_enabled']=True
    with pytest.raises(ValueError,match='NORMATIVE_JOB'):
        owner._direction_path_gate(policy,plan,binding,admitted=admitted,documents=docs)


def test_direction_path_preflight_never_claims_reads_payload_or_executes_DATA(monkeypatch,tmp_path):
    plan={'role':'data','output_root':str(tmp_path/'NO_CLAIM')};binding=_ref('PLAN.json')
    bound={'plan_value':plan,'plan':binding,'output_root':plan['output_root'],
        'payload_guard':{'physical_payload_opens':{}}}
    calls=[];monkeypatch.setattr(owner,'_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(owner,'inspect_direction_path',lambda *_a,**k:calls.append(('inspect',k['admitted']))or bound)
    monkeypatch.setattr(execution,'require_direction_path_execution',lambda *_a,**k:calls.append(('guard',k['bound_metadata']is bound))or {'ok':True})
    monkeypatch.setattr(owner,'execute_direction_path_data',lambda *_a:pytest.fail('preflight DATA'))
    result=owner.run_direction_path(Path(binding['path']),binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'
    assert calls==[('inspect',False),('guard',True)]
    assert not Path(plan['output_root']).exists()


def _compact_path(n=3):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    arrays={k:np.zeros((n,*tail),dtype=dtype)for k,(dtype,tail)in objective._DIRECTION_PATH_ARRAYS.items()}
    arrays['issue_ns']=np.arange(1,n+1,dtype=np.int64)*native.TICK_NS
    arrays['source_rows']=np.arange(n,dtype=np.int64)
    arrays['increment_move_price'].fill(np.nan)
    return arrays


def test_direction_path_DATA_reuses_raw59_state20_and_releases_parents_before_publication(monkeypatch,tmp_path):
    import weakref
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.models import native_m5_low_adverse_mean_v1 as model
    truth=_compact_path(3);task={'rows':3,'lower_ns':native.TICK_NS,'fit_cutoff_ns':10*native.TICK_NS,
        'issue_ns_sha256':owner.base.digest(truth['issue_ns']),'source_rows_sha256':owner.base.digest(truth['source_rows'])}
    plan={'inputs':{k:_ref(k+('.npz'if k in('target_arrays','raw_tape','state_tape')else'.json'))
        for k in owner.DIRECTION_PATH_DATA_INPUTS},'architecture':{},'metadata':{'batch_support':{}}}
    dc={'state_tape':{'array_headers':{}},'target_contract':native.dynamic_transition_contract(),
        'state_source_identity':{'rows':3,'cutoff_ns':task['fit_cutoff_ns']}}
    docs={'state_certificate':dc,'normalization':{},'input_binding':{},'task_contract':{},'target_certificate':{},'fit_statistics':{}}
    monkeypatch.setattr(owner,'_direction_path_metadata',lambda *_:(task,{'array_headers':{}},{'global_TRAIN_M':7}))
    parents={};seen={};published={};guard=_direction_buffer_guard(monkeypatch,tmp_path)
    class Raw:pass
    def raw(_):
        value=Raw();parents['raw']=weakref.ref(value);return value
    monkeypatch.setattr(owner.base,'load_tape',raw)
    monkeypatch.setattr(owner,'_dynamic_train_prefix',lambda value,cutoff:value)
    def decode(binding,headers):
        if binding==plan['inputs']['target_arrays']:
            return {'issue_ns':truth['issue_ns'],'source_rows':truth['source_rows']}
        values={str(i):np.zeros((3,5),bool)for i in range(20)}
        parents['state_array']=weakref.ref(values['19']);return values
    monkeypatch.setattr(old,'decode_npz',decode)
    def project(raw,states,issue,**kwargs):
        assert isinstance(states,native.NativeDynamicTransitionTape)
        assert len(states.arrays)==20 and all(not a.flags.writeable for a in states.arrays.values())
        assert native._dynamic_plain(states.metadata['source_identity'])==dc['state_source_identity']
        assert np.array_equal(issue,truth['issue_ns'])and kwargs=={'fold_upper_ns':task['fit_cutoff_ns'],'max_rows':4096}
        seen['projection']=1;return truth
    monkeypatch.setattr(native,'project_direction_path_targets',project)
    monkeypatch.setattr(native,'build_dynamic_transition_tape',lambda *_a,**_k:pytest.fail('DATA regenerated FSM'))
    def capture(arrays):
        return {key:value.copy()for key,value in arrays.items()}
    def publish_arrays(root,name,arrays):
        assert parents['raw']()is None and parents['state_array']()is None
        assert arrays is not truth and len(arrays)==22 and all(not value.flags.writeable for value in arrays.values())
        seen['published_truth']=capture(arrays)
        return {'arrays':_ref(name),'array_headers':{k:{}for k in arrays}}
    monkeypatch.setattr(owner,'_publish_direction_path_npz',publish_arrays)
    monkeypatch.setattr(owner.base,'publish_json',lambda root,name,value:published.setdefault(name,value)and _ref(name))
    monkeypatch.setattr(owner.base,'read',lambda value:published[Path(value['path']).name])
    monkeypatch.setattr(objective,'direction_path_task_contract',lambda **kwargs:seen.update(task_kwargs=kwargs)or {'task':True})
    ds={'prior_fit_status':{k:['FITTED']for k in owner.DIRECTION_PATH_KEYS},
        'global_TRAIN_M':100,'state_union_known_counts':[],'hazard_risk_counts':[],'increment_known_counts':[]}
    def statistics(**kwargs):
        seen['stats_truth']=capture(kwargs['direction_truth']);return ds
    monkeypatch.setattr(objective,'direction_path_fit_statistics',statistics)
    monkeypatch.setattr(model,'direction_path_contract',lambda **kwargs:{'contract_sha256':'model'})
    counts=dict.fromkeys(execution.direction_path_role_limits('data'),0)
    result=owner.execute_direction_path_data(plan,docs,tmp_path,counts,buffer_guard=guard)
    assert result['data_qualified']is result['model_ready']is True and seen['projection']==1
    for captured in(seen['published_truth'],seen['stats_truth']):
        for key,value in truth.items():
            assert captured[key].dtype==value.dtype and captured[key].shape==value.shape
            assert captured[key].tobytes()==value.tobytes()
    assert guard['active_temporary_payloads']=={}and guard['temporary_payload_cleanup_complete']is True
    assert len(guard['temporary_payload_opens'])==22 and set(guard['temporary_payload_opens'].values())=={1}
    assert all(not Path(path).exists()for path in guard['temporary_payload_opens'])
    assert counts['raw_arrays_decoded']==59 and counts['state_tape_arrays_decoded']==20
    assert counts['target_arrays_decoded']==19 and counts['target_arrays_readback']==22
    assert counts['NPZ_file_SHA_checks']==3
    assert counts['output_payload_SHA_checks']==1 and counts['direction_path_projection_calls']==1
    assert set(result['outputs'])=={'direction_path_target_arrays','direction_path_target_certificate',
        'direction_path_task_contract','direction_path_fit_statistics','data_qualification'}
    assert published['DATA_QUALIFICATION.json']['fullstate_reused_without_rebuild']is True
    assert published['DIRECTION_PATH_TARGET_CERTIFICATE.json']['raw_array_inventory']==76


def test_direction_path_context_reuses_provider_and_validates_compact_chunks(monkeypatch):
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_compact_path(3);provider=object();ctx={'provider':provider,'target':truth,'rows':3}
    monkeypatch.setattr(owner,'_joint_context',lambda *_:ctx)
    monkeypatch.setattr(old,'decode_npz',lambda *_:truth);calls=[]
    monkeypatch.setattr(objective,'_direction_path_truth',lambda value,**kw:calls.append(kw))
    docs={'direction_path_task_contract':{'array_headers':{},'fit_cutoff_ns':10*native.TICK_NS},
        'direction_path_fit_statistics':{}}
    counts={'direction_path_target_archive_decodes':0,'direction_path_target_arrays_decoded':0}
    out=owner._direction_path_context({'inputs':{'direction_path_target_arrays':_ref('path.npz')}},docs,counts)
    assert out['provider']is provider and out['direction_truth']is truth
    assert calls==[{'rows':3,'fold_upper_ns':10*native.TICK_NS}]
    assert counts['direction_path_target_arrays_decoded']==22
    assert all(not a.flags.writeable for a in truth.values())


def _direction_score_packets():
    base={'references':{key:{'numerator':10.,'denominator':7}for key in('model_F32','own_INITIAL_F32','frozen_TRAIN_F64')}}
    path={'references':{key:{'new_objective':{'numerator':13.,'observed_denominator':9}}
        for key in('model','own_INITIAL_F32','frozen_TRAIN_F64')}}
    stats={'base_global_TRAIN_M':7,'global_TRAIN_M':16}
    return base,path,stats


def test_direction_path_full_objective_adds_raw_sums_once():
    base,path,stats=_direction_score_packets()
    report=owner._direction_path_full_objective(base,path,stats)
    assert report['references']['model_F32']=={'base_old50_numerator':10.,'direction_path_numerator':13.,
        'numerator':23.,'denominator':16,'objective':23/16}
    stats['global_TRAIN_M']=17
    with pytest.raises(ValueError,match='SAME_FROZEN_GLOBAL_M'):
        owner._direction_path_full_objective(base,path,stats)


def test_direction_path_initial_publishes_13_actual_F32_arrays_and_explicit_measured_reference(monkeypatch,tmp_path):
    import torch
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_m5_full_direction_study_v1 as old
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(1))
            self.joint_state_factory_logits=torch.zeros((3,5))
            self.joint_factory_mean_atr=torch.zeros((5,7))
            self.direction_path_factory_state_logits=torch.zeros((3,*owner._direction_path_shapes()[0]))
            self.direction_path_factory_hazard_logits=torch.zeros(owner._direction_path_shapes()[3])
            self.direction_path_factory_increment_logits=torch.zeros((2,*owner._direction_path_shapes()[4]))
    model=Model();n=3;truth=_compact_path(n);base,path,stats=_direction_score_packets()
    shapes=owner._direction_path_shapes()
    stats['prior_probability_float64']={k:np.full(shape,.5).tolist()for k,shape in zip(owner.DIRECTION_PATH_KEYS,shapes)}
    ctx={'rows':n,'target':truth,'direction_truth':truth,'statistics':{},'task':{'fit_cutoff_ns':10*native.TICK_NS},
        'direction_statistics':stats,'direction_task':{}}
    monkeypatch.setattr(owner,'_state',lambda m:{'modes':{'':m.training}})
    monkeypatch.setattr(owner,'_outside',lambda m:{'fixed':True})
    def forward(m,ctx,take,counts):
        owner._count(counts,'NN_forwards');owner._count(counts,'forward_rows',len(take))
        return {**{k:torch.zeros((len(take),5))for k in owner.JOINT_OUTPUT_KEYS[:3]},
            'joint_path_mean_atr':torch.zeros((len(take),5,7)),'joint_path_prediction_valid':torch.ones((len(take),5,7),dtype=torch.bool),
            **{k:torch.zeros((len(take),*shape))for k,shape in zip(owner.DIRECTION_PATH_KEYS,shapes)}}
    monkeypatch.setattr(owner,'_forward',forward)
    monkeypatch.setattr(owner,'joint_initial_scores',lambda *_:base)
    seen={}
    def score(**kwargs):
        assert kwargs['reference_outputs']['own_INITIAL_F32']is kwargs['model_output']
        assert all(a.dtype==np.float32 for a in kwargs['model_output'].values())
        assert all(a.dtype==np.float64 for a in kwargs['reference_outputs']['frozen_TRAIN_F64'].values())
        seen['score_kwargs']=kwargs;return _direction_emit_score_packets(kwargs['panel_writer'],path)
    monkeypatch.setattr(evidence,'direction_path_score_sums',score)
    def publish(root,name,arrays):
        assert name=='INITIAL_PREDICTIONS.npz'and len(arrays)==13
        assert set(arrays)=={'issue_ns','source_rows',*owner.JOINT_OUTPUT_KEYS,*owner.DIRECTION_PATH_KEYS}
        seen['prediction']=arrays
        return {'arrays':_ref(name),'array_headers':{}}
    monkeypatch.setattr(owner,'_publish_direction_path_npz',publish)
    counts=dict.fromkeys(execution.direction_path_role_limits('initial'),0)
    result=owner._direction_path_readout(model,ctx,counts,tmp_path)
    assert counts['NN_forwards']==counts['native_projection_calls']==1 and counts['forward_rows']==3
    assert counts['score_calls']==3
    assert result['actual_device_6386_outputs_match_factory_exactly']is True
    assert result['state_RNG_modes_preserved']is True and model.training
    projection=result['native20_projection']
    assert projection['first_turn_is_full_preceding_hazard_CDF']is True
    assert projection['additional_training_observations']is False
    assert projection['array_headers']['first_turn_logits']['dtype']=='<f8'
    assert result['full6386_objective']['references']['model_F32']['objective']==23/16
    assert result['report_storage']['complete_reference_TF_raw_packets']==18
    assert result['report_storage']['initial_packets_replayed']==[]
    assert len(list(tmp_path.glob('DIRECTION_PATH_METRICS_*.json')))==18


def test_direction_path_dispatch_preserves_old_routes(monkeypatch):
    monkeypatch.setattr(owner,'_before_direction_path_run',lambda *_a,**_k:'legacy')
    monkeypatch.setattr(owner,'run_direction_path',lambda *_a,**_k:'path')
    assert owner.run(Path('/synthetic/old_PLAN.json'),'a'*64)=='legacy'
    for name in owner.DIRECTION_PATH_NAMES.values():
        assert owner.run(Path('/synthetic/'+name+'_PLAN.json'),'a'*64)=='path'


def test_direction_path_training_metadata_reuses_initial_contract_view_without_changing_train_inputs(monkeypatch):
    roles=execution.DIRECTION_PATH_INITIAL_INPUTS
    inputs={key:_ref(key+('.npz'if key in('feature_archive','target_arrays','direction_path_target_arrays')else'.json'))for key in roles}
    inputs.update(scope_authorization=execution.DIRECTION_PATH_TRAINING_SCOPE,data_scope_authorization=owner.DIRECTION_PATH_SCOPE,
        **{key:_ref(key+('.npz'if key=='initial_prediction'else'.json'))for key in('initial_plan','initial_result','initial_terminal','initial_prediction')})
    plan={'role':'scientific','inputs':inputs,'metadata':{'model_contract':{'model':'full_day_synthetic_model'}}};before=copy.deepcopy(plan)
    data_scope={'source':'DATA58'};docs={'scope_authorization':{'source':'TRAIN1c3'},'data_scope_authorization':data_scope}
    seen=[]
    monkeypatch.setattr(owner,'_direction_path_training_scope',lambda p,s:seen.append(('training',p,s)))
    def metadata(view,documents):
        assert view['role']=='initial'and set(view['inputs'])==roles
        assert view['inputs']['scope_authorization']==owner.DIRECTION_PATH_SCOPE
        assert documents['scope_authorization']is data_scope and view['metadata']==plan['metadata']
        seen.append(('initial',view,documents));return ('task','certificate','stats')
    monkeypatch.setattr(owner,'_direction_path_metadata',metadata)
    assert owner._direction_path_training_metadata(plan,docs)==('task','certificate','stats')
    assert plan==before and len(plan['inputs'])==23 and len(seen)==2


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_direction_path_training_exact_dispatch_and_preflight_cannot_claim_or_open_payload(monkeypatch,tmp_path,role):
    name=execution.DIRECTION_PATH_TRAINING_NAMES[role];path=execution.EVIDENCE/(name+'_PLAN.json')
    root=tmp_path/name;plan={'schema_version':execution.DIRECTION_PATH_TRAINING_SCHEMA,'role':role,'model_function':owner.DIRECTION_PATH_MODEL_FUNCTION,'output_root':str(root)}
    bound={'plan_value':plan,'output_root':str(root),'plan':{'path':str(path),'sha256':'a'*64}}
    monkeypatch.setattr(owner,'_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(owner,'_inspect_training',lambda *a,**k:bound)
    called=[]
    def guard(p,d,r,**kwargs):
        assert p==path and r==role and kwargs['bound_metadata']is bound;called.append(r);return {'preflight':True}
    monkeypatch.setattr(execution,'require_direction_path_training_execution',guard)
    monkeypatch.setattr(owner,'_execute_training',lambda *a:pytest.fail('preflight executed optimizer/model context'))
    monkeypatch.setattr(owner.base,'publish_json',lambda *a:pytest.fail('preflight published CLAIM'))
    result=owner.run(path,'a'*64,preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'and called==[role]and not root.exists()


def test_direction_path_training_prerequisites_reject_wrong_or_partial_INITIAL13_before_arrays(monkeypatch):
    # The concrete initial discriminator is checked before accessing any payload.
    spec={'contract_sha256':'full_day_synthetic_model'}
    scope={'model_contract_sha256':'full_day_synthetic_model','own_INITIAL':{'name':execution.DIRECTION_PATH_NAMES['initial'],'role':'initial','actual_references_required_at_plan_admission':True}}
    inputs={key:_ref(key+'.json')for key in owner.DIRECTION_PATH_INITIAL_INPUTS}
    initial_plan={'schema_version':execution.DIRECTION_PATH_SCHEMA,'name':'WRONG_OLD_INITIAL','role':'initial'}
    plan={'inputs':inputs};docs={'scope_authorization':scope,'initial_result':{},'initial_terminal':{},'initial_plan':initial_plan}
    with pytest.raises(ValueError,match='DIRECTION_PATH_OWN6386_INITIAL_PLAN'):
        owner._direction_path_training_prerequisites(plan,docs,spec)


@pytest.mark.parametrize('fault',['count','missing','status','float_type','large_rounding','list_length','nonfinite'])
def test_direction_path_saved_score_replay_preserves_all_original_evidence(fault):
    import copy
    baseline={'count':7,'score':0.6313630335260343,'nested':[{'NLL':None,'status':'INFINITE_DETERMINISTIC_REFERENCE'}]}
    observed=copy.deepcopy(baseline)
    observed['new_alignment_diagnostic']={'source':'additive'}
    observed['score']+=1e-13
    assert owner._direction_path_preserved_score_equal(observed,baseline)
    if fault=='count':observed['count']=8
    elif fault=='missing':observed.pop('score')
    elif fault=='status':observed['nested'][0]['status']='FINITE'
    elif fault=='float_type':observed['count']=7.0
    elif fault=='large_rounding':observed['score']+=1e-5
    elif fault=='list_length':observed['nested'].append({})
    else:observed['score']=float('nan')
    assert not owner._direction_path_preserved_score_equal(observed,baseline)


def test_direction_full_day_disk_targets_chunk4096_tail_one_and_private_cleanup(monkeypatch,tmp_path):
    import mmap,weakref
    guard=_direction_buffer_guard(monkeypatch,tmp_path);n=4097;issue=np.arange(1,n+1,dtype=np.int64)*native.TICK_NS
    calls=[];weak=[];counts={'direction_path_projection_calls':0};folders=set();captured={}
    def project(tape,states,rows,**kwargs):
        assert kwargs=={'fold_upper_ns':int(issue[-1]+native.TICK_NS),'max_rows':4096}
        calls.append((len(rows),int(rows[0]),int(rows[-1])))
        values=_compact_path(len(rows));values['issue_ns'][:]=rows;values['source_rows'][:]=rows//native.TICK_NS-1
        weak.extend(weakref.ref(value)for value in values.values());return values
    monkeypatch.setattr(native,'project_direction_path_targets',project)
    with owner._direction_path_disk_targets(object(),object(),issue,fold_upper_ns=int(issue[-1]+native.TICK_NS),guard=guard,counts=counts)as store:
        assert calls==[(4096,int(issue[0]),int(issue[4095])),(1,int(issue[-1]),int(issue[-1]))]
        assert counts['direction_path_projection_calls']==2 and all(value()is None for value in weak)
        assert len(store)==len(guard['active_temporary_payloads'])==22
        assert all(isinstance(value.base,mmap.mmap)and not value.flags.writeable for value in store.values())
        for name,metadata in guard['active_temporary_payloads'].items():
            file=Path(name);folders.add(file.parent)
            assert file.parent.parent==Path('/tmp')and file.parent.stat().st_mode&0o777==0o700
            assert file.stat().st_size==metadata['bytes']
        captured={key:value[[0,4095,4096]].copy()for key,value in store.items()}
    assert captured['issue_ns'].tolist()==issue[[0,4095,4096]].tolist()
    assert captured['source_rows'].tolist()==[0,4095,4096]
    assert captured['increment_sign'].shape==(3,len(native.DIRECTION_PATH_INCREMENT_HORIZONS))
    assert np.isnan(captured['increment_move_price']).all()
    assert guard['temporary_payload_cleanup_complete']is True and guard['active_temporary_payloads']=={}
    assert len(guard['temporary_payload_opens'])==22 and set(guard['temporary_payload_opens'].values())=={1}
    assert all(not folder.exists()for folder in folders)


@pytest.mark.parametrize('failure',['projection_tail','consumer'])
def test_direction_full_day_disk_targets_cleanup_on_projection_or_consumer_failure(monkeypatch,tmp_path,failure):
    guard=_direction_buffer_guard(monkeypatch,tmp_path);n=4097 if failure=='projection_tail'else 3
    issue=np.arange(1,n+1,dtype=np.int64)*native.TICK_NS;calls=[];counts={'direction_path_projection_calls':0};folders=set()
    def project(tape,states,rows,**kwargs):
        calls.append(len(rows));folders.update(Path(p).parent for p in guard['active_temporary_payloads'])
        if len(calls)==2:raise RuntimeError('synthetic tail projection failure')
        values=_compact_path(len(rows));values['issue_ns'][:]=rows;return values
    monkeypatch.setattr(native,'project_direction_path_targets',project)
    with pytest.raises(RuntimeError,match='synthetic'):
        with owner._direction_path_disk_targets(object(),object(),issue,fold_upper_ns=int(issue[-1]+native.TICK_NS),guard=guard,counts=counts)as store:
            assert failure=='consumer'and len(store)==22
            raise RuntimeError('synthetic consumer failure')
    assert calls==([4096,1]if failure=='projection_tail'else[3])
    assert guard['active_temporary_payloads']=={}and guard['temporary_payload_cleanup_complete']is True
    assert len(guard['temporary_payload_opens'])==22 and all(not folder.exists()for folder in folders)


def test_direction_full_day_scratch_guard_denies_outside_reopen_wrong_mode_and_unregistered(monkeypatch,tmp_path):
    import os,tempfile
    hooks=[];monkeypatch.setattr(sys,'addaudithook',hooks.append)
    plan={'model_function':owner.DIRECTION_PATH_MODEL_FUNCTION,'inputs':{},'output_root':str(tmp_path),'output_names':[]}
    guard=owner._dynamic_payload_guard(plan);hook=hooks[0]
    flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
    with tempfile.TemporaryDirectory(prefix='gx1-direction-full-day-',dir='/tmp')as directory:
        file=Path(directory)/'issue_ns.gx1buf';guard['active_temporary_payloads'][str(file)]={'shape':[1],'dtype':'<i8','bytes':8}
        with pytest.raises(PermissionError):hook('open',(str(file),None,flags))
        guard['enabled']=True
        with pytest.raises(PermissionError):hook('open',(str(file),'w',flags))
        with pytest.raises(PermissionError):hook('open',(str(file),None,os.O_RDONLY))
        with pytest.raises(PermissionError):hook('open',(str(file.with_name('unregistered.gx1buf')),None,flags))
        hook('open',(str(file),None,flags))
        assert guard['temporary_payload_opens']=={str(file):1}
        with pytest.raises(PermissionError):hook('open',(str(file),None,flags))
        outside=tmp_path/'outside.gx1buf';guard['active_temporary_payloads'][str(outside)]={}
        with pytest.raises(PermissionError):hook('open',(str(outside),None,flags))
        before=dict(guard['temporary_payload_opens']);hook('open',(123,None,flags))
        assert guard['temporary_payload_opens']==before and not file.exists()and not outside.exists()
