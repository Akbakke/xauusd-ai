"""Synthetic metadata adapter gates only; no pack, Mac, archives or real payloads."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

SOURCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/gx1_dynamic_state_transition_backup_20261208_001.py')
spec=importlib.util.spec_from_file_location('gx1_dynamic_backup_test_owner',SOURCE)
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def ref(path):return {'path':str(path),'sha256':'a'*64}


def generic_member(path,digest,label,generated,*a,**k):
    owner.typed({'path':path,'sha256':digest})
    p=Path(path)
    if p.suffix in('.npz','.pt','.npy','.parquet'):
        owner.need(label=='FINAL'and generated.get(path)==digest,'GENERIC_GENERATED_ONLY')
    else:owner.need(not str(p).startswith('/home/andre2/GX1_DATA/'),'GENERIC_NO_DATA_PATH')


@pytest.mark.parametrize('kernel',['pack','mac'])
def test_same_exact_SOURCE_exception_for_both_kernels(kernel):
    validate=owner.scoped_member_validator(generic_member)
    validate(owner.MANIFEST['path'],owner.MANIFEST['sha256'],'SOURCE',{})
    for path,digest,label in[(owner.MANIFEST['path'],'b'*64,'SOURCE'),
            (owner.MANIFEST['path'].replace('MANIFEST.json','OTHER.json'),owner.MANIFEST['sha256'],'SOURCE'),
            (owner.MANIFEST['path'],owner.MANIFEST['sha256'],'FINAL')]:
        with pytest.raises(ValueError):validate(path,digest,label,{})
    with pytest.raises(ValueError):validate('/home/andre2/GX1_DATA/../outside.json','a'*64,'SOURCE',{})
    with pytest.raises(ValueError):validate(str(owner.E/'FOREIGN.npz'),'a'*64,'SOURCE',{})


def test_physical_source_rejects_symlink_and_parent_digest_before_import(tmp_path):
    p=tmp_path/'x.py';p.write_text('raise AssertionError("must_not_import")')
    link=tmp_path/'link.py';link.symlink_to(p)
    with pytest.raises(ValueError,match='PHYSICAL_REGULAR_FILE'):owner.physical(link)
    with pytest.raises(ValueError,match='FROZEN_PARENT_SHA'):owner.bind_parent(p)


def case():
    name=owner.NAMES['data'];epref=ref(owner.E/(name+'_PLAN.json'));bpref=ref(owner.E/(name+'_BACKUP_PLAN.json'))
    policyref=ref(owner.R/'NEXT_RUN_POLICY.json');qref=ref(owner.E/'SOURCE_Q.json')
    raw=ref(owner.E/'OLD_RAW.npz');base=ref(owner.E/'OLD_JOINT.npz');recipe=ref(owner.E/'OLD_INITIAL_PLAN.json')
    parent={'manifest':ref(owner.E/'PARENT_MANIFEST.json'),'receipt':ref(owner.E/'PARENT_RECEIPT.json')}
    ep={'schema_version':owner.SCHEMA,'name':name,'stage':name.lower(),'role':'data','model_function':owner.MODEL,'kind':owner.MODEL,
        'source_commit':'h','source_qualification':qref,'output_root':str(owner.E/name),'max_invocations':1,
        'output_names':sorted(owner.OUTPUTS['data']),'source_owners':{owner.WORKER:'a'*64},'source_owner_count':1,
        'operator':ref(owner.R/owner.WORKER),'inputs':{'scope_authorization':owner.SCOPE,'native_manifest':owner.MANIFEST,
            'raw_tape':raw,'target_arrays':base,'recipe_reference':recipe},'existing_input_physical_backup':{'parents':parent},
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','M1_used','GC_used','TEST_read_allowed'),False)}
    authority={'schema_version':owner.AUTHORITY_SCHEMA,'run_id':name,'name':name,'role':'data','model_function':owner.MODEL,
        'source_commit':'h','source_qualification':qref,'scope_authorization':owner.SCOPE,'physical_backup_scope':owner.OPS,
        'backup_operator':ref(owner.SELF),'backup_parent':owner.PARENT,'backup_cores':owner.CORES,'execution_plan':epref}
    scope={'source_preparation_authorized':True,'model_function':owner.MODEL,
        **dict.fromkeys(('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized'),False)}
    ops={'parent_scope':owner.SCOPE,'private_operator_path':str(owner.SELF),'backup_authority_schema':owner.AUTHORITY_SCHEMA,
        'execution_schema':owner.SCHEMA,'SOURCE_manifest_exception':owner.MANIFEST,'frozen_parent':owner.PARENT,
        'roles':list(owner.NAMES),'names':owner.NAMES,'model_function':owner.MODEL,'source_preparation_authorized':True,
        **dict.fromkeys(('actual_pack_or_mac_execution_authorized_by_this_document','training_authorized','TEST_authorized'),False)}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':owner.SCOPE,'source_commit':'h',
        'operator':ep['operator'],'source_owner_scopes':{owner.SCHEMA:ep['source_owners']}}
    gate={'plan':epref,'source_qualification':qref,'status':'PREPARED_NOT_ADMITTED',
        **dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'),False),
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0}
    node={'scope_authorization':owner.SCOPE,'source_qualification':qref,'jobs':{'data':{'stage':ep['stage'],'plan':epref}}}
    policy={**dict.fromkeys(owner.FLAGS,False),'current_work':{'direction_low_adverse_work':{'dynamic_state_transition_work':node}},ep['stage']:gate}
    parentmanifest={'plan':recipe,'files':[raw,base,recipe]};parentreceipt={'manifest_sha256':parent['manifest']['sha256'],'plan':recipe,
        'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'members_verified':3}
    docs={bpref['path']:authority,epref['path']:ep,owner.SCOPE['path']:scope,owner.OPS['path']:ops,
        qref['path']:q,policyref['path']:policy,parent['manifest']['path']:parentmanifest,parent['receipt']['path']:parentreceipt}
    read=lambda r:docs[r['path']]
    required=[bpref,policyref,*owner.source_refs(authority,read),owner.MANIFEST]
    unique={v['path']:v for v in required};conf={'run_id':name,'label':'SOURCE','plan':bpref,'files':list(unique.values()),'completion':None}
    confref=ref(owner.E/(name+'_SOURCE_CONFIGURATION.json'))
    return conf,confref,read,docs,ep,authority


def test_exact_SOURCE_closure_reuses_parents_and_no_payload():
    conf,binding,read,docs,ep,authority=case()
    core=SimpleNamespace(validate_member_path=owner.scoped_member_validator(generic_member))
    plan,_,completion,wanted,generated=owner.configuration(conf,binding,read,core,'a'*64)
    assert plan==authority and completion is None and generated=={}
    assert wanted[owner.MANIFEST['path']]==owner.MANIFEST['sha256']
    assert all(Path(p).suffix not in('.npz','.pt')for p in wanted)
    assert str(owner.R/owner.WORKER)in wanted
    assert owner.PARENT['path']in wanted and owner.OPS['path']in wanted
    assert ep['existing_input_physical_backup']['parents']['manifest']['path']in wanted


@pytest.mark.parametrize('fault',['schema','role','model','native_path','native_hash','SOURCE_payload','missing_owner','missing_parent','training'])
def test_wrong_authority_or_missing_closure_fails_closed(fault):
    conf,binding,read,docs,ep,authority=case()
    if fault=='schema':ep['schema_version']='old_joint_schema'
    elif fault=='role':ep['role']='scientific'
    elif fault=='model':ep['model_function']='native_m5_joint_state_path'
    elif fault=='native_path':ep['inputs']['native_manifest']=ref('/home/andre2/GX1_DATA/OTHER.json')
    elif fault=='native_hash':ep['inputs']['native_manifest']={**owner.MANIFEST,'sha256':'b'*64}
    elif fault=='SOURCE_payload':conf['files'].append(ep['inputs']['raw_tape'])
    elif fault=='missing_owner':conf['files']=[v for v in conf['files']if v['path']!=str(owner.R/owner.WORKER)]
    elif fault=='missing_parent':conf['files']=[v for v in conf['files']if v['path']!=ep['existing_input_physical_backup']['parents']['receipt']['path']]
    elif fault=='training':ep['training_authorized']=True
    core=SimpleNamespace(validate_member_path=owner.scoped_member_validator(generic_member))
    with pytest.raises(ValueError):owner.configuration(conf,binding,read,core,'a'*64)


RECOVERY_SOURCE=owner.E/'gx1_dynamic_state_transition_recovery_backup_20261209_001.py'
recovery_spec=importlib.util.spec_from_file_location('gx1_dynamic_recovery_backup_test_owner',RECOVERY_SOURCE)
recovery=importlib.util.module_from_spec(recovery_spec);recovery_spec.loader.exec_module(recovery)


def failure_case():
    name=recovery.PRESERVATION_NAME;epref=ref(owner.E/(name+'_PLAN.json'));binding=ref(owner.E/(name+'_BACKUP_PLAN.json'))
    policyref=ref(owner.R/'NEXT_RUN_POLICY.json');qref=ref(owner.E/'OLD_SOURCE_Q.json')
    sourcepair={'manifest':ref(owner.E/'OLD_SOURCE_MANIFEST.json'),'receipt':ref(owner.E/'OLD_SOURCE_RECEIPT.json')}
    original={'name':recovery.FAILED_NAME,'stage':recovery.FAILED_NAME.lower(),'role':'data','schema_version':recovery.SCHEMA,
        'kind':recovery.MODEL,'model_function':recovery.MODEL,'output_root':str(owner.E/recovery.FAILED_NAME),
        'source_commit':'oldHEAD','operator':ref(owner.R/owner.WORKER),'source_qualification':qref,'source_owners':{owner.WORKER:'a'*64}}
    ep={'schema_version':recovery.PRESERVATION_SCHEMA,'name':name,'kind':'failed_output_preservation','role':'failed_output_preservation',
        'output_root':original['output_root'],'output_names':sorted(recovery.FAILED_OUTPUTS),'scope_authorization':recovery.OPS,
        'source_commit':'currentHEAD','source_qualification':qref,'original_SOURCE_backup':sourcepair,**copy.deepcopy(recovery.FAILED_REFS),
        **dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
            'TEST_authorized','relaunch_authorized'),False)}
    authority={'schema_version':recovery.AUTHORITY_SCHEMA,'name':name,'run_id':name,'role':'failed_output_preservation',
        'source_commit':ep['source_commit'],'source_qualification':qref,'scope_authorization':recovery.OPS,
        'physical_backup_scope':recovery.OPS,'backup_operator':ref(recovery.SELF),'backup_parent':recovery.PARENT,
        'backup_cores':recovery.CORES,'frozen_dynamic_adapter':recovery.FROZEN_DYNAMIC,'execution_plan':epref}
    claim={'plan':ep['original_plan'],'role':'data'}
    terminal={'plan':ep['original_plan'],'claim':ep['original_claim'],'status':'FAILED_CONSUMED','exit_code':1,
        'source_unchanged':None,'test_data_used':False,'error_type':'ValueError',
        'error':'NATIVE_FUTURE_STATE_DYNAMIC_SUPPORTED_PRIOR:dynamic_quiet_direction_logits',
        'counts':{'raw_arrays_decoded':59,'state_tape_builds':1,'dynamic_projection_calls':1,'target_archive_writes':2,
            'target_arrays_readback':45,'prior_fits':0,'target_statistics_fits':0,'NN_forwards':0,'optimizer_updates':0,'TEST_rows':0}}
    cert={'state_tape':{'arrays':ep['original_state_tape'],'array_headers':dict.fromkeys(range(20),{})},
        'target_arrays':ep['original_target_arrays'],'array_headers':dict.fromkeys(range(25),{}),'rows':354550,'M1_used':False,'TEST_rows':0}
    audit={'rows':354550,'target_archive':ep['original_target_arrays'],'target_certificate':ep['original_certificate'],
        'status':'MEASURED_UNSUPPORTED_PRIOR_TRAIN_ONLY','decoded_arrays':25,'headers_exact':True,'archive_unchanged':True,
        'NN_or_optimizer_used':False,'TEST_used':False,'new_priors_fitted':False}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':'oldHEAD','operator':original['operator'],
        'source_owner_scopes':{recovery.SCHEMA:original['source_owners']}}
    ops={'private_operator_path':str(recovery.SELF),'backup_authority_schema':recovery.AUTHORITY_SCHEMA,
        'preservation_name':name,'preservation_plan_schema':recovery.PRESERVATION_SCHEMA,'frozen_parent':recovery.PARENT,
        'frozen_dynamic_adapter':recovery.FROZEN_DYNAMIC,'source_preparation_authorized':True,
        **dict.fromkeys(('actual_pack_or_mac_execution_authorized_by_this_document','training_authorized','TEST_authorized',
            'numerical_execution_authorized','raw_payload_or_model_rebuild_authorized'),False)}
    gate={'status':'FAILED_CONSUMED_NO_RELAUNCH','plan':ep['original_plan'],'source_qualification':qref,
        'SOURCE_backup':sourcepair,'SOURCE_backup_verified':True,'max_invocations':1,'claimed_invocations':1,
        'completed_invocations':1,'remaining_invocations':0,
        **dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
            'TEST_authorized','relaunch_authorized'),False)}
    node={'status':'PREPARED_EXACT_FAILED_OUTPUT_PRESERVATION','plan':epref,'backup_plan':binding,
        'scope_authorization':recovery.OPS,'backup_operator':authority['backup_operator'],'physical_preservation_authorized':True,
        **dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
            'TEST_authorized','relaunch_authorized'),False)}
    policy={**dict.fromkeys(owner.FLAGS,False),original['stage']:gate,
        'current_work':{'direction_low_adverse_work':{'dynamic_state_transition_work':{'failed_output_preservation':node}}}}
    sourcefiles=[ep['original_plan'],qref,original['operator']]
    manifest={'plan':ref(owner.E/'OLD_BACKUP_PLAN.json'),'files':sourcefiles}
    receipt={'manifest_sha256':sourcepair['manifest']['sha256'],'plan':manifest['plan'],'members_verified':len(sourcefiles),
        'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True}
    docs={binding['path']:authority,epref['path']:ep,ep['original_plan']['path']:original,
        ep['original_claim']['path']:claim,ep['original_terminal']['path']:terminal,ep['original_certificate']['path']:cert,
        ep['support_audit']['path']:audit,qref['path']:q,recovery.OPS['path']:ops,policyref['path']:policy,
        sourcepair['manifest']['path']:manifest,sourcepair['receipt']['path']:receipt}
    read=lambda r:docs[r['path']]
    completion={'claim':ep['original_claim'],'terminal':ep['original_terminal'],'target_certificate':ep['original_certificate']}
    required=[binding,epref,policyref,*recovery.source_refs(authority,read),*completion.values(),ep['original_state_tape'],ep['original_target_arrays']]
    conf={'run_id':name,'label':'FINAL','plan':binding,'completion':completion,'files':list({r['path']:r for r in required}.values())}
    return conf,ref(owner.E/(name+'_FINAL_CONFIGURATION.json')),read,docs,ep,authority


def test_preserve_actual_five_failed_outputs_without_fake_success_or_NN_plan():
    conf,confref,read,docs,ep,authority=failure_case()
    core=SimpleNamespace(validate_member_path=recovery.scoped_member_validator(generic_member))
    plan,_,completion,wanted,generated=recovery.configuration(conf,confref,read,core,'a'*64)
    assert plan==authority and 'result'not in completion and len(completion)==3
    assert set(generated)=={ep['original_state_tape']['path'],ep['original_target_arrays']['path']}
    assert docs[ep['original_terminal']['path']]['source_unchanged']is None
    assert 'model_function'not in ep and ep['output_root'].endswith(recovery.FAILED_NAME)
    assert {p for p in wanted if Path(p).parent==Path(ep['output_root'])}=={str(Path(ep['output_root'])/n)for n in recovery.FAILED_OUTPUTS}


@pytest.mark.parametrize('fault',['SOURCE','NN_relabel','substitute_payload','fake_success','fake_source_PASS','wrong_gate',
    'no_physical_authority','extra_payload','missing_original_SOURCE','traversal'])
def test_failed_preservation_rejects_relabel_or_unproven_original(fault):
    conf,confref,read,docs,ep,authority=failure_case()
    policy=docs[str(owner.R/'NEXT_RUN_POLICY.json')]
    if fault=='SOURCE':conf['label']='SOURCE'
    elif fault=='NN_relabel':ep['model_function']=recovery.MODEL
    elif fault=='substitute_payload':ep['original_state_tape']=ref(owner.E/'OTHER.npz')
    elif fault=='fake_success':docs[ep['original_terminal']['path']]['status']='COMPLETE'
    elif fault=='fake_source_PASS':docs[ep['original_terminal']['path']]['source_unchanged']=True
    elif fault=='wrong_gate':policy[recovery.FAILED_NAME.lower()]['remaining_invocations']=1
    elif fault=='no_physical_authority':policy['current_work']['direction_low_adverse_work']['dynamic_state_transition_work']['failed_output_preservation']['physical_preservation_authorized']=False
    elif fault=='extra_payload':conf['files'].append(ref(owner.E/'OTHER.npz'))
    elif fault=='missing_original_SOURCE':conf['files']=[r for r in conf['files']if r!=ep['original_SOURCE_backup']['receipt']]
    elif fault=='traversal':conf['files'].append(ref('/home/andre2/GX1_RUNS/../OTHER.json'))
    core=SimpleNamespace(validate_member_path=recovery.scoped_member_validator(generic_member))
    with pytest.raises(ValueError):recovery.configuration(conf,confref,read,core,'a'*64)


@pytest.mark.parametrize('kernel',['pack','mac'])
def test_recovery_same_exact_manifest_exception_and_frozen_parent_for_both_kernels(kernel,tmp_path):
    validate=recovery.scoped_member_validator(generic_member)
    validate(recovery.MANIFEST['path'],recovery.MANIFEST['sha256'],'SOURCE',{})
    with pytest.raises(ValueError):validate(recovery.MANIFEST['path'],'b'*64,'SOURCE',{})
    with pytest.raises(ValueError):validate(recovery.MANIFEST['path'],recovery.MANIFEST['sha256'],'FINAL',{})
    path=tmp_path/'untrusted.py';path.write_text('raise AssertionError("must not import")')
    link=tmp_path/'link.py';link.symlink_to(path)
    with pytest.raises(ValueError):recovery.physical(link)
    with pytest.raises(ValueError):recovery.bind_parent(path)


def recovery_data_case():
    _,_,_,docs,ep,authority=case()
    name=recovery.NAMES['data'];epref=ref(owner.E/(name+'_PLAN.json'));binding=ref(owner.E/(name+'_BACKUP_PLAN.json'))
    ep.update(name=name,stage=name.lower(),output_root=str(owner.E/name),output_names=sorted(recovery.OUTPUTS['data']))
    ep['inputs'].pop('raw_tape')
    mapping={'failed_state_tape':'original_state_tape','failed_target_arrays':'original_target_arrays',
        'failed_target_certificate':'original_certificate','failed_plan':'original_plan','failed_claim':'original_claim',
        'failed_terminal':'original_terminal','support_audit':'support_audit'}
    ep['inputs'].update({k:recovery.FAILED_REFS[v]for k,v in mapping.items()})
    pair={'manifest':ref(owner.E/'ORIGINAL_SOURCE_MANIFEST.json'),'receipt':ref(owner.E/'ORIGINAL_SOURCE_RECEIPT.json')}
    ep['metadata']={'failed_SOURCE_backup':pair}
    failed={'source_qualification':ep['source_qualification'],'inputs':{'raw_plan':ref(owner.E/'RAW_PLAN.json'),'raw_result':ref(owner.E/'RAW_RESULT.json')}}
    docs[ep['inputs']['failed_plan']['path']]=failed
    authority.update(name=name,run_id=name,execution_plan=epref,schema_version=recovery.AUTHORITY_SCHEMA,
        backup_operator=ref(recovery.SELF),physical_backup_scope=recovery.OPS,frozen_dynamic_adapter=recovery.FROZEN_DYNAMIC)
    ops=copy.deepcopy(docs[owner.OPS['path']]);ops.update(private_operator_path=str(recovery.SELF),
        backup_authority_schema=recovery.AUTHORITY_SCHEMA,names=recovery.NAMES,frozen_dynamic_adapter=recovery.FROZEN_DYNAMIC)
    docs[recovery.OPS['path']]=ops;docs[epref['path']]=ep;docs[binding['path']]=authority
    policy=docs[str(owner.R/'NEXT_RUN_POLICY.json')]
    gate=policy.pop(owner.NAMES['data'].lower());gate['plan']=epref
    policy[ep['stage']]=gate;policy[recovery.FAILED_NAME.lower()]={'SOURCE_backup':pair}
    policy['current_work']['direction_low_adverse_work']['dynamic_state_transition_work']['jobs']['data']={'stage':ep['stage'],'plan':epref}
    parent=ep['existing_input_physical_backup']['parents'];manifest=docs[parent['manifest']['path']]
    manifest['files']+=[ep['inputs'][k]for k in mapping]
    docs[parent['receipt']['path']]['members_verified']=len(manifest['files'])
    read=lambda r:docs[r['path']]
    required=[binding,ref(owner.R/'NEXT_RUN_POLICY.json'),*recovery.source_refs(authority,read),recovery.MANIFEST]
    conf={'run_id':name,'label':'SOURCE','plan':binding,'completion':None,'files':list({r['path']:r for r in required}.values())}
    return conf,ref(owner.E/(name+'_SOURCE_CONFIGURATION.json')),read,docs,ep,authority


def test_DATA002_SOURCE_closes_failed_lineage_metadata_without_payload_copy():
    conf,confref,read,docs,ep,authority=recovery_data_case()
    core=SimpleNamespace(validate_member_path=recovery.scoped_member_validator(generic_member))
    _,_,_,wanted,generated=recovery.configuration(conf,confref,read,core,'a'*64)
    failed=read(ep['inputs']['failed_plan'])
    for r in [failed['source_qualification'],*failed['inputs'].values(),*ep['metadata']['failed_SOURCE_backup'].values()]:
        assert wanted[r['path']]==r['sha256']
    assert generated=={} and all(Path(p).suffix not in('.npz','.pt')for p in wanted)
    assert recovery.FROZEN_DYNAMIC['path']in wanted
    conf['files'].append(ep['inputs']['failed_state_tape'])
    with pytest.raises(ValueError):recovery.configuration(conf,confref,read,core,'a'*64)


def test_DATA002_FINAL_preserves_only_six_JSON_and_refs_original_payloads():
    conf,_,read,docs,ep,authority=recovery_data_case();name=ep['name'];root=Path(ep['output_root'])
    keys={'claim':'CLAIM.json','result':'RESULT.json','terminal':'TERMINAL.json','dynamic_task_contract':'DYNAMIC_TASK_CONTRACT.json',
        'dynamic_fit_statistics':'DYNAMIC_FIT_STATISTICS.json','data_qualification':'DATA_QUALIFICATION.json'}
    completion={k:ref(root/v)for k,v in keys.items()};planref=authority['execution_plan']
    claim={'role':'data','plan':planref}
    result={'schema_version':recovery.SCHEMA+'_result','complete':True,'role':'data','plan':planref,'claim':completion['claim'],
        **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged',
            'data_qualified','model_ready','technical_data_readiness_is_not_full_class_learning'),True),
        **dict.fromkeys(('test_data_used','training_performed','old_weights_loaded','generalization_proven','economic_edge_proven'),False),
        'counts':{},'SCORE_rows':0,'scope_authorization':recovery.SCOPE,'base_statistics_refits':0,'failed_producer_source_unchanged':None,
        'outputs':{k:completion[k]for k in('dynamic_task_contract','dynamic_fit_statistics','data_qualification')}}
    result['outputs'].update(dynamic_state_tape=ep['inputs']['failed_state_tape'],dynamic_target_arrays=ep['inputs']['failed_target_arrays'],
        dynamic_target_certificate=ep['inputs']['failed_target_certificate'])
    terminal={'status':'COMPLETE','exit_code':0,'plan':planref,'claim':completion['claim'],'result':completion['result'],
        'source_unchanged':True,'test_data_used':False}
    docs.update({completion['claim']['path']:claim,completion['result']['path']:result,completion['terminal']['path']:terminal})
    ep['limits']={};policy=docs[str(owner.R/'NEXT_RUN_POLICY.json')];gate=policy[ep['stage']]
    gate.update(status='COMPLETE_CONSUMED_REVIEW_FINAL_PENDING',claimed_invocations=1,completed_invocations=1)
    conf.update(label='FINAL',completion=completion,
        files=[conf['plan'],planref,ref(owner.R/'NEXT_RUN_POLICY.json'),*completion.values()])
    core=SimpleNamespace(validate_member_path=recovery.scoped_member_validator(generic_member))
    _,_,_,wanted,generated=recovery.configuration(conf,ref(owner.E/(name+'_FINAL_CONFIGURATION.json')),read,core,'a'*64)
    assert generated=={} and len([p for p in wanted if Path(p).parent==root])==6
    assert not any(Path(p).suffix=='.npz'for p in wanted)


# New path candidate: metadata-only tests, no archives/model/native payload opens.
import hashlib
import json
DIRECTION_PATH_SOURCE=owner.E/'gx1_direction_path_data_initial_backup_20261209_001.py'
_direction_path_spec=importlib.util.spec_from_file_location('gx1_direction_path_backup_test_owner',DIRECTION_PATH_SOURCE)
direction_path=importlib.util.module_from_spec(_direction_path_spec);_direction_path_spec.loader.exec_module(direction_path)


def _direction_path_seal(value):
    return {**value,'contract_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}


def _direction_path_case(role='data',label='SOURCE'):
    dp=direction_path;scope=json.loads(Path(dp.SCOPE['path']).read_text());ops=json.loads(Path(dp.OPS['path']).read_text())
    data_name=dp.NAMES['data'];name=dp.NAMES[role];epref=ref(dp.E/(name+'_PLAN.json'));binding=ref(dp.E/(name+'_BACKUP_PLAN.json'))
    qref=ref(dp.E/'DIRECTION_PATH_SYNTHETIC_SOURCE_Q.json');policyref=ref(dp.R/'NEXT_RUN_POLICY.json')
    parent={'manifest':ref(dp.E/'DIRECTION_PATH_SYNTHETIC_PARENT_MANIFEST.json'),'receipt':ref(dp.E/'DIRECTION_PATH_SYNTHETIC_PARENT_RECEIPT.json')}
    payloads={k:scope['base_data'][k]for k in('raw_tape','target_arrays','recipe_reference')}
    payloads.update(state_tape=scope['qualified_full_state_tape'],state_certificate=scope['qualified_full_state_certificate'],feature_archive=ref(dp.E/'SYNTHETIC_FEATURES.npz'))
    files=list(payloads.values());manifest={'run_id':'SYNTHETIC_HISTORICAL_PARENT','label':'FINAL','plan':ref(dp.E/'HISTORICAL_BACKUP_PLAN.json'),
        'files':[{**v,'member':'FILES/'+str(i),'bytes':123}for i,v in enumerate(files)]}
    receipt={'run_id':manifest['run_id'],'label':'FINAL','plan':manifest['plan'],'manifest_sha256':parent['manifest']['sha256'],
        'members_verified':len(files),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True}
    docs={dp.SCOPE['path']:scope,dp.OPS['path']:ops,parent['manifest']['path']:manifest,parent['receipt']['path']:receipt}
    zero=('optimizer_constructions','optimizer_updates','backward_calls','model_fits','normalization_fits','base_statistics_refits')
    limits={**dict.fromkeys(zero,0),'model_constructions':0,'NN_forwards':0,'target_statistics_fits':1,'prior_fits':1}
    inp={k:scope['base_data'][k]for k in('task_contract','target_certificate','fit_statistics','target_arrays','native_manifest','normalization','input_binding','recipe_reference','raw_plan','raw_result','raw_tape')}
    inp.update(scope_authorization=dp.SCOPE,state_tape=payloads['state_tape'],state_certificate=payloads['state_certificate'])
    ep={'schema_version':dp.SCHEMA,'name':data_name,'stage':data_name.lower(),'role':'data','model_function':dp.MODEL,'kind':dp.MODEL,
        'source_commit':'syntheticHEAD','source_qualification':qref,'output_root':str(dp.E/data_name),'max_invocations':1,
        'output_names':sorted(dp.OUTPUTS['data']),'source_owners':{dp.WORKER:'a'*64},'source_owner_count':1,
        'operator':ref(dp.R/dp.WORKER),'inputs':inp,'existing_input_physical_backup':{'historical':parent},
        'recipe':scope['recipe'],'architecture':scope['architecture'],'metadata':{},'limits':limits,
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','M1_used','GC_used','TEST_read_allowed'),False)}
    ep['physical_io']=dp.physical_io(ep)
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':dp.SCOPE,'source_commit':ep['source_commit'],
        'operator':ep['operator'],'source_owner_scopes':{dp.SCHEMA:ep['source_owners']},
        'private_operators':{'backup_operator':ref(dp.SELF)},'physical_backup_scope':dp.OPS};docs[qref['path']]=q
    n=scope['TRAIN_rows'];axes={'rows':n,'fit_cutoff_ns':10**18,'issue_ns_sha256':'a'*64,'source_rows_sha256':'a'*64}
    docs[inp['task_contract']['path']]={'contract_sha256':'b'*64,**axes}
    docs[inp['target_certificate']['path']]={'contract_sha256':'c'*64}
    docs[inp['fit_statistics']['path']]={'contract_sha256':'d'*64,'global_TRAIN_M':11931025}
    dataref=ref(dp.E/(data_name+'_PLAN.json'));docs[dataref['path']]=ep
    def data_outputs():
        expected={'direction_path_target_arrays':'DIRECTION_PATH_TARGETS.npz','direction_path_target_certificate':'DIRECTION_PATH_TARGET_CERTIFICATE.json',
            'direction_path_task_contract':'DIRECTION_PATH_TASK_CONTRACT.json','direction_path_fit_statistics':'DIRECTION_PATH_FIT_STATISTICS.json','data_qualification':'DATA_QUALIFICATION.json'}
        outputs={k:ref(dp.E/data_name/v)for k,v in expected.items()};headers={str(i):{'shape':[n],'dtype':'|b1','sha256':'a'*64}for i in range(22)}
        target=_direction_path_seal({'design_sha256':dp.DESIGN['sha256']})
        task=_direction_path_seal({'schema_version':'gx1_native_m5_direction_path_v1_task','model_function':dp.MODEL,**axes,'lower_ns':1,
            'target_contract':target,'array_headers':headers,'base_joint_task_contract_sha256':'b'*64,'base_joint_target_certificate_sha256':'c'*64,
            'base_joint_fit_statistics_sha256':'d'*64,'source_refs':{'native_source':dp.MANIFEST,
                'direction_path_target_arrays':outputs['direction_path_target_arrays'],'direction_path_target_certificate':outputs['direction_path_target_certificate']}})
        stats=_direction_path_seal({'schema_version':'gx1_native_m5_direction_path_v1_FIT_statistics',**axes,
            'base_joint_fit_statistics_sha256':'d'*64,'direction_path_task_contract_sha256':task['contract_sha256'],
            'base_global_TRAIN_M':11931025,'global_TRAIN_M':11931026,'prior_fit_status':{}})
        model=_direction_path_seal({'model_function':dp.MODEL,'raw_scalar_outputs':2321,'direction_path_output_keys':list(dp.PATH_KEYS),
            'native20_is_additional_training_observation':False,'old_weights_may_initialize':False,'training_admitted':False,
            'direction_path_task_contract':task,'direction_path_fit_statistics':stats})
        cert={'target_contract':target,'target_arrays':outputs['direction_path_target_arrays'],'array_headers':headers,**axes,'lower_ns':1}
        qualification={'direction_path_array_headers':headers,'model_contract':model,'global_TRAIN_M':11931026,'prior_fit_status':{},
            **dict.fromkeys(('data_qualified','model_ready','all_issue_axis_and_UNKNOWN_preserved','old50_and_all35_unchanged','fullstate_reused_without_rebuild'),True),
            'input_normalization_refit':False,'future_target_metadata_as_forward_input':False,'base_statistics_refits':0,'target_statistics_fits':1,'prior_fits':1}
        for key,v in [('direction_path_target_certificate',cert),('direction_path_task_contract',task),('direction_path_fit_statistics',stats),('data_qualification',qualification)]:docs[outputs[key]['path']]=v
        return outputs,model
    outputs,model=data_outputs()
    def completion_for(plan,pref,report):
        root=Path(plan['output_root']);completion={k:ref(root/(k.upper()+'.json'))for k in('claim','result','terminal')}
        claim={'plan':pref,'role':plan['role']}
        result={'schema_version':dp.SCHEMA+'_result','role':plan['role'],'plan':pref,'claim':completion['claim'],'complete':True,
            **report,'counts':plan['limits'],'scope_authorization':dp.SCOPE,'SCORE_rows':0,
            'payload_guard':{'physical_payload_opens':plan['physical_io']['per_path_open_counts'],'denied_attempts':0},'direction_io_firewall':{'denied_attempts':0},
            **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'),True),
            **dict.fromkeys(('test_data_used','training_performed','old_weights_loaded','generalization_proven','economic_edge_proven'),False)}
        terminal={'status':'COMPLETE','exit_code':0,'plan':pref,'claim':completion['claim'],'result':completion['result'],'source_unchanged':True,'test_data_used':False}
        for key,v in [('claim',claim),('result',result),('terminal',terminal)]:docs[completion[key]['path']]=v
        return completion,result
    data_completion,data_result=completion_for(ep,dataref,{'outputs':outputs,'model_contract':model,'data_qualified':True,'model_ready':True,
        'fullstate_reused_without_rebuild':True,'base_statistics_refits':0,'prior_fit_status':{}})
    if role=='initial':
        data_members=[dataref,*data_completion.values(),*outputs.values()];pair={'manifest':ref(dp.E/'SYNTHETIC_OWN_DATA_FINAL_MANIFEST.json'),'receipt':ref(dp.E/'SYNTHETIC_OWN_DATA_FINAL_RECEIPT.json')}
        m={'run_id':data_name,'label':'FINAL','plan':ref(dp.E/(data_name+'_BACKUP_PLAN.json')),'files':data_members}
        rr={'run_id':data_name,'label':'FINAL','plan':m['plan'],'manifest_sha256':pair['manifest']['sha256'],'members_verified':len(data_members),
            'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True};docs[pair['manifest']['path']]=m;docs[pair['receipt']['path']]=rr
        ep=copy.deepcopy(ep);ep.update(name=name,stage=name.lower(),role=role,output_root=str(dp.E/name),output_names=sorted(dp.OUTPUTS[role]),metadata={'model_contract':model})
        ep['inputs']={k:inp[k]for k in dp.INITIAL_INPUTS if k in inp};ep['inputs'].update(outputs)
        ep['inputs'].update(data_result=data_completion['result'],data_terminal=data_completion['terminal'],feature_archive=payloads['feature_archive'],feature_snapshot=ref(dp.E/'SYNTHETIC_FEATURE_SNAPSHOT.json'))
        ep['existing_input_physical_backup']['own_data']=pair;ep['limits'].update(model_constructions=1,NN_forwards=3694,target_statistics_fits=0,prior_fits=0)
        ep['physical_io']=dp.physical_io(ep);docs[epref['path']]=ep
    authority={'schema_version':dp.AUTHORITY_SCHEMA,'run_id':name,'name':name,'role':role,'model_function':dp.MODEL,
        'source_commit':ep['source_commit'],'source_qualification':qref,'scope_authorization':dp.SCOPE,'physical_backup_scope':dp.OPS,
        'design':dp.DESIGN,'raw_scalar_outputs':2321,'backup_operator':ref(dp.SELF),'backup_parent':dp.PARENT,'backup_cores':dp.CORES,
        'frozen_dynamic_adapter':dp.FROZEN_DYNAMIC,'execution_plan':epref}
    if role=='initial':authority['model_contract_sha256']=model['contract_sha256']
    docs[binding['path']]=authority
    gate={'plan':epref,'source_qualification':qref,'status':'PREPARED_NOT_ADMITTED'if label=='SOURCE'else'COMPLETE_CONSUMED_REVIEW_FINAL_PENDING',
        **dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'),False),
        'max_invocations':1,'claimed_invocations':int(label=='FINAL'),'completed_invocations':int(label=='FINAL'),'remaining_invocations':0}
    node={'scope_authorization':dp.SCOPE,'source_qualification':qref,'source_preparation_authorized':True,'jobs':{role:{'stage':ep['stage'],'plan':epref}}}
    policy={**dict.fromkeys(dp.FLAGS,False),ep['stage']:gate,'current_work':{'direction_low_adverse_work':{'direction_path_work':node,'active_stage':None,'active_plan':None}}}
    docs[policyref['path']]=policy;read=lambda r:docs[r['path']]
    completion=None;generated={};sourcepair=[]
    if label=='SOURCE':required=[binding,policyref,*dp.source_refs(authority,read),dp.MANIFEST]
    else:
        if role=='data':completion=data_completion.copy();result=data_result;completion.update({k:v for k,v in outputs.items()if k!='direction_path_target_arrays'})
        else:
            root=dp.E/name;headers={'issue_ns':{'shape':[n],'dtype':'<i8','sha256':'a'*64},'source_rows':{'shape':[n],'dtype':'<i8','sha256':'a'*64}}
            headers.update({k:{'shape':[n,5],'dtype':'<f4','sha256':'a'*64}for k in('activity_logits','certifiability_logits','side_logits')})
            headers.update(joint_path_mean_atr={'shape':[n,5,7],'dtype':'<f4','sha256':'a'*64},joint_path_prediction_valid={'shape':[n,5,7],'dtype':'|b1','sha256':'a'*64})
            headers.update({k:{'shape':[n,*shape],'dtype':'<f4','sha256':'a'*64}for k,shape in zip(dp.PATH_KEYS,((5,49),(5,49),(5,49),(5,288),(48,),(48,)))})
            projected={k:{'shape':[n,5],'dtype':'<f8'if k=='first_turn_logits'else'<f4','sha256':'a'*64}for k in('dynamic_activity_logits','dynamic_quiet_direction_logits','dynamic_active_direction_logits','first_turn_logits')}
            report={'factory':{'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model},'initial_checkpoint':ref(root/'INITIAL.pt'),
                'readout':{'prediction':{'arrays':ref(root/'INITIAL_PREDICTIONS.npz'),'array_headers':headers},
                    **dict.fromkeys(('state_RNG_modes_preserved','all_raw_published_arrays_finite','actual_device_2321_outputs_match_factory_exactly','factory_output_equality_required'),True),
                    'native20_projection':{'state_query_indices':[0,2,11,47,48],'hazard_query_indices':[0,2,11,47,287],
                        'first_turn_is_full_preceding_hazard_CDF':True,'additional_training_observations':False,'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True,'array_headers':projected}}}
            completion,result=completion_for(ep,epref,report)
        pair={'manifest':ref(dp.E/(name+'_SOURCE_MANIFEST.json')),'receipt':ref(dp.E/(name+'_SOURCE_RECEIPT.json'))}
        m={'run_id':name,'label':'SOURCE','plan':binding,'files':[epref,qref,ep['operator'],dp.SCOPE,dp.OPS,dp.DESIGN]}
        rr={'run_id':name,'label':'SOURCE','plan':binding,'manifest_sha256':pair['manifest']['sha256'],'members_verified':len(m['files']),
            'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True};docs[pair['manifest']['path']]=m;docs[pair['receipt']['path']]=rr
        gate.update(SOURCE_backup=pair,SOURCE_backup_verified=True);sourcepair=list(pair.values());generated=dp._generated(ep,result,read)
        required=[binding,epref,policyref,*sourcepair,*completion.values(),*[{'path':p,'sha256':h}for p,h in generated.items()]]
    conf={'run_id':name,'label':label,'plan':binding,'files':list({r['path']:r for r in required}.values()),'completion':completion}
    return conf,ref(dp.E/(name+'_'+label+'_CONFIGURATION.json')),read,docs,ep,authority


@pytest.mark.parametrize('role',['data','initial'])
@pytest.mark.parametrize('label',['SOURCE','FINAL'])
def test_direction_path_backup_exact_own_role_SOURCE_FINAL_and_no_input_recopy(role,label):
    conf,confref,read,docs,ep,authority=_direction_path_case(role,label)
    core=SimpleNamespace(validate_member_path=direction_path.scoped_member_validator(generic_member))
    plan,_,_,wanted,generated=direction_path.configuration(conf,confref,read,core,'a'*64)
    assert plan==authority
    assert len(generated)==(0 if label=='SOURCE'else 1 if role=='data'else 2)
    assert not(set(generated)&{v['path']for v in ep['inputs'].values()})
    assert all(Path(p).suffix not in('.npz','.pt')for p in wanted)if label=='SOURCE'else True
    assert ep['physical_io']['total_payload_opens']==(12 if role=='data'else 15)
    assert ('model_contract_sha256'in authority)is(role=='initial')


@pytest.mark.parametrize('fault',['old_name','old_model','unknown_role','fake_pre_DATA_model','SOURCE_payload','missing_owner','missing_parent','training','Q_old_helper','IO','scope'])
def test_direction_path_backup_SOURCE_rejects_stale_identity_or_open_authority(fault):
    conf,confref,read,docs,ep,authority=_direction_path_case()
    if fault=='old_name':conf['run_id']=owner.NAMES['data']
    elif fault=='old_model':ep['model_function']=owner.MODEL
    elif fault=='unknown_role':ep['role']='scientific'
    elif fault=='fake_pre_DATA_model':ep['metadata']['model_contract']={'contract_sha256':'ade3'}
    elif fault=='SOURCE_payload':conf['files'].append(ep['inputs']['raw_tape'])
    elif fault=='missing_owner':conf['files']=[v for v in conf['files']if v!=ep['operator']]
    elif fault=='missing_parent':conf['files']=[v for v in conf['files']if v!=ep['existing_input_physical_backup']['historical']['receipt']]
    elif fault=='training':ep['training_authorized']=True
    elif fault=='Q_old_helper':docs[ep['source_qualification']['path']]['private_operators']['backup_operator']=owner.FROZEN_DYNAMIC if hasattr(owner,'FROZEN_DYNAMIC')else owner.PARENT
    elif fault=='IO':ep['physical_io']['total_payload_opens']=13
    elif fault=='scope':ep['inputs']['scope_authorization']=owner.SCOPE
    core=SimpleNamespace(validate_member_path=direction_path.scoped_member_validator(generic_member))
    with pytest.raises(ValueError):direction_path.configuration(conf,confref,read,core,'a'*64)


@pytest.mark.parametrize('role,fault',[('data','failed_terminal'),('data','wrong_task'),('data','extra_payload'),('data','missing_SOURCE'),
    ('initial','old_baseline'),('initial','CDF_hazard_alias'),('initial','missing_raw_head'),('initial','wrong_CDF_dtype')])
def test_direction_path_backup_FINAL_rejects_fabrication_or_missing_actual_proof(role,fault):
    conf,confref,read,docs,ep,authority=_direction_path_case(role,'FINAL');result=docs[conf['completion']['result']['path']]
    if fault=='failed_terminal':docs[conf['completion']['terminal']['path']]['status']='FAILED_CONSUMED'
    elif fault=='wrong_task':docs[result['outputs']['direction_path_task_contract']['path']]['rows']=1
    elif fault=='extra_payload':conf['files'].append(ep['inputs']['target_arrays'])
    elif fault=='missing_SOURCE':docs[str(direction_path.R/'NEXT_RUN_POLICY.json')][ep['stage']]['SOURCE_backup_verified']=False
    elif fault=='old_baseline':ep['metadata']['model_contract']=_direction_path_seal({'model_function':owner.MODEL,'raw_scalar_outputs':70})
    elif fault=='CDF_hazard_alias':result['readout']['native20_projection']['first_turn_is_full_preceding_hazard_CDF']=False
    elif fault=='missing_raw_head':result['readout']['prediction']['array_headers'].pop(direction_path.PATH_KEYS[-1])
    elif fault=='wrong_CDF_dtype':result['readout']['native20_projection']['array_headers']['first_turn_logits']['dtype']='<f4'
    core=SimpleNamespace(validate_member_path=direction_path.scoped_member_validator(generic_member))
    with pytest.raises(ValueError):direction_path.configuration(conf,confref,read,core,'a'*64)


@pytest.mark.parametrize('kernel',['pack','mac'])
def test_direction_path_backup_same_exact_native_manifest_exception_only(kernel,tmp_path):
    validate=direction_path.scoped_member_validator(generic_member);validate(direction_path.MANIFEST['path'],direction_path.MANIFEST['sha256'],'SOURCE',{})
    for path,digest,label in[(direction_path.MANIFEST['path'],'b'*64,'SOURCE'),(direction_path.MANIFEST['path'],direction_path.MANIFEST['sha256'],'FINAL'),
        (str(direction_path.E/'RAW_INPUT.npz'),'a'*64,'SOURCE'),('/home/andre2/GX1_DATA/../OTHER.json','a'*64,'SOURCE')]:
        with pytest.raises(ValueError):validate(path,digest,label,{})
    p=tmp_path/'never_import.py';p.write_text('raise AssertionError("must not import")');link=tmp_path/'link.py';link.symlink_to(p)
    with pytest.raises(ValueError):direction_path.physical(link)
    with pytest.raises(ValueError):direction_path.bind_parent(p)


def test_direction_path_backup_reuses_exact_frozen_physical_functions_and_no_top_level_work():
    import ast
    new=ast.parse(DIRECTION_PATH_SOURCE.read_text());old=ast.parse(SOURCE.read_text())
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False)for n in tree.body if isinstance(n,ast.FunctionDef)}
    actual,basis=functions(new),functions(old)
    for name in('typed','physical','sha','scoped_member_validator','bind_parent','main'):assert actual[name]==basis[name]
    assert not any(isinstance(n,ast.ImportFrom)and (n.module or'').startswith(('torch','gx1'))for n in new.body)
    assert direction_path.PARENT==owner.PARENT and direction_path.CORES==owner.CORES
