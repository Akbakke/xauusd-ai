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
    assert owner.dynamic_role_limits('initial')['score_calls']==2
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
