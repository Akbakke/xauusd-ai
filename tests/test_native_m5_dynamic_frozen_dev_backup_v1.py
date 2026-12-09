"""Synthetic backup metadata gates; no archives, packs, actual payloads or models."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

SOURCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/gx1_dynamic_state_transition_frozen_dev_backup_20261209_001.py')
spec=importlib.util.spec_from_file_location('gx1_dynamic_frozen_dev_backup_test_owner',SOURCE)
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def ref(path):return {'path':str(path),'sha256':'a'*64}


def seal(value):
    value={k:v for k,v in value.items()if k!='contract_sha256'}
    return {**value,'contract_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}


def generic(path,digest,label,generated,*args,**kwargs):
    owner.typed({'path':path,'sha256':digest});p=Path(path)
    if p.suffix in('.npz','.pt','.npy','.parquet'):
        owner.need(label=='FINAL'and generated.get(path)==digest,'GENERIC_OWN_OUTPUT_ONLY')
    else:owner.need(not str(p).startswith('/home/andre2/GX1_DATA/'),'GENERIC_NO_DATA_PATH')


def case(monkeypatch,label='SOURCE'):
    model=seal({'model_function':owner.MODEL,'synthetic_metadata_fixture':True});monkeypatch.setattr(owner,'MODEL_SHA',model['contract_sha256'])
    epref=ref(owner.E/(owner.NAME+'_PLAN.json'));binding=ref(owner.E/(owner.NAME+'_BACKUP_PLAN.json'));root=owner.E/owner.NAME
    inputs={k:ref(owner.E/('PARENT_'+k+'.json'))for k in owner.INPUTS}
    inputs.update(scope_authorization=owner.SCOPE,native_manifest=owner.MANIFEST,
        feature_archive=ref(owner.E/'PARENT_FEATURES.npz'),raw_tape=ref(owner.E/'PARENT_RAW.npz'),
        initial_prediction=ref(owner.E/owner.INITIAL_NAME/'INITIAL_PREDICTIONS.npz'),
        checkpoint=ref(owner.E/owner.SCI_NAME/'FINAL003694.pt'))
    for prefix,name in [('data',owner.DATA_NAME),('initial',owner.INITIAL_NAME),('parent_scientific',owner.SCI_NAME)]:
        for leaf in('result','terminal'):inputs[prefix+'_'+leaf]=ref(owner.E/name/(leaf.upper()+'.json'))
        if prefix!='data':inputs[prefix+'_plan']=ref(owner.E/(name+'_PLAN.json'))
    inputs['checkpoint_receipt']=ref(owner.E/owner.SCI_NAME/'FINAL003694_RECEIPT.json')
    counts={**dict.fromkeys(owner.ZERO_WORK,0),'DEV_rows':6024,'NN_forwards':63,'forward_rows':6024,
        'model_constructions':1,'model_restores':1,'checkpoint_loads':1,'score_calls':4}
    ep={'schema_version':owner.SCHEMA,'name':owner.NAME,'stage':owner.NAME.lower(),'role':owner.ROLE,'kind':owner.KIND,
        'model_function':owner.MODEL,'output_root':str(root),'max_invocations':1,'output_names':sorted(owner.OUTPUTS),
        'source_commit':'CURRENT_HEAD','source_qualification':ref(owner.E/'DEV_Q.json'),'operator':ref(owner.R/owner.WORKER),
        'source_owners':{owner.WORKER:'a'*64},'source_owner_count':1,'metadata':{'model_contract':model},'inputs':inputs,'limits':counts,
        'physical_io':{'per_path_open_counts':{inputs['feature_archive']['path']:4,inputs['raw_tape']['path']:3,
            inputs['initial_prediction']['path']:3,inputs['checkpoint']['path']:4,str(root/'DEV_JUNE_TARGETS.npz'):3,str(root/'DEV_JUNE.npz'):3}},
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','run_authority',
            'M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'),False)}
    authority={'schema_version':owner.AUTHORITY_SCHEMA,'name':owner.NAME,'run_id':owner.NAME,'role':owner.ROLE,'model_function':owner.MODEL,
        'source_commit':ep['source_commit'],'source_qualification':ep['source_qualification'],'scope_authorization':owner.SCOPE,
        'physical_backup_scope':owner.OPS,'backup_operator':ref(owner.SELF),'backup_parent':owner.PARENT,'backup_cores':owner.CORES,
        'frozen_provenance':owner.PROVENANCE,'execution_plan':epref}
    scope={'run_name':owner.NAME,'schema':owner.SCHEMA,'role':owner.ROLE,'model_contract_sha256':model['contract_sha256'],
        'source_preparation_authorized':True,**dict.fromkeys(('execution_authorized','training_authorized','genuine_payload_reads_authorized',
            'genuine_native_model_or_optimizer_work_authorized','TEST_authorized'),False)}
    ops={'private_operator_path':str(owner.SELF),'backup_authority_schema':owner.AUTHORITY_SCHEMA,'execution_scope':owner.SCOPE,
        'name':owner.NAME,'role':owner.ROLE,'model_contract_sha256':model['contract_sha256'],'frozen_parent':owner.PARENT,
        'frozen_provenance':owner.PROVENANCE,'SOURCE_manifest_exception':owner.MANIFEST,'source_preparation_authorized':True,
        **dict.fromkeys(('actual_pack_or_mac_execution_authorized_by_this_document','numerical_execution_authorized','training_authorized',
            'TEST_authorized','input_payload_recopy_authorized'),False)}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':ep['source_commit'],'scope_authorization':owner.SCOPE,
        'operator':ep['operator'],'source_owner_scopes':{owner.SCHEMA:ep['source_owners']},'private_operators':{'backup_operator':authority['backup_operator']}}
    docs={epref['path']:ep,binding['path']:authority,owner.SCOPE['path']:scope,owner.OPS['path']:ops,ep['source_qualification']['path']:q}
    factory={'initial_only':True,'model_contract':model,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    parent_results={}
    for prefix,name,role,schema in [('data',owner.DATA_NAME,'data',owner.BASE_SCHEMA),('initial',owner.INITIAL_NAME,'initial',owner.BASE_SCHEMA),
        ('parent_scientific',owner.SCI_NAME,'scientific',owner.TRAIN_SCHEMA)]:
        pref=ref(owner.E/(name+'_PLAN.json'));claim=ref(owner.E/name/'CLAIM.json');qref=ref(owner.E/(name+'_Q.json'))
        pc={'optimizer_updates':3694 if role=='scientific'else 0,'logical_batches_consumed':3694 if role=='scientific'else 0}
        pp={'name':name,'role':role,'schema_version':schema,'model_function':owner.MODEL,'output_root':str(owner.E/name),
            'source_qualification':qref,'source_commit':'PARENT_HEAD','operator':ref(owner.R/'gx1/audit/native_m5_first_hit_opportunity_study_v1.py'),
            'source_owners':{'gx1/audit/native_m5_first_hit_opportunity_study_v1.py':'a'*64},'limits':pc,'metadata':{'model_contract':model}}
        pr={'role':role,'schema_version':schema+'_result','complete':True,'plan':pref,'claim':claim,'counts':pc,'factory':factory,
            'training_performed':role=='scientific','old_weights_loaded':False,'test_data_used':False,
            **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'),True)}
        if role=='data':pr.update(data_qualified=True,model_ready=True)
        if role=='initial':pr['readout']={'actual_device_70_outputs_match_factory_exactly':True,'prediction':{'arrays':inputs['initial_prediction']}}
        if role=='scientific':
            receipt={'plan':pref,'checkpoint':inputs['checkpoint'],'cursor':3694,'cursor_semantics':'complete_consecutive_TRAIN_prefix',
                'selected_canonical_batches':[],'proof':dict.fromkeys(owner.FULL10,'b'*64)}
            pr.update(one_epoch_completed=True,checkpoints={'FINAL003694':{'checkpoint':inputs['checkpoint'],'receipt':inputs['checkpoint_receipt'],'receipt_document':receipt}})
            docs[inputs['checkpoint_receipt']['path']]=receipt
        terminal={'plan':pref,'claim':claim,'result':inputs[prefix+'_result'],'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False}
        docs.update({pref['path']:pp,inputs[prefix+'_result']['path']:pr,inputs[prefix+'_terminal']['path']:terminal,
            claim['path']:{'role':role,'plan':pref},qref['path']:{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':'PARENT_HEAD',
                'operator':pp['operator'],'source_owner_scopes':{schema:pp['source_owners']}}})
        parent_results[role]=pr
    pairs={}
    for name,files in [('BASE',list(v for k,v in inputs.items()if k!='scope_authorization')),
        (owner.DATA_NAME,[inputs[k]for k in('data_result','data_terminal','data_qualification')]),
        (owner.INITIAL_NAME,[inputs[k]for k in('initial_plan','initial_result','initial_terminal','initial_prediction')]),
        (owner.SCI_NAME,[inputs[k]for k in('parent_scientific_plan','parent_scientific_result','parent_scientific_terminal','checkpoint','checkpoint_receipt')])]:
        pair={'manifest':ref(owner.E/(name+'_FINAL_MANIFEST.json')),'receipt':ref(owner.E/(name+'_FINAL_RECEIPT.json'))};pairs[name]=pair
        bp=ref(owner.E/(name+'_BACKUP_PLAN.json'));docs[pair['manifest']['path']]={'plan':bp,'run_id':name,'label':'FINAL','files':files}
        docs[pair['receipt']['path']]={'plan':bp,'run_id':name,'label':'FINAL','manifest_sha256':pair['manifest']['sha256'],
            'members_verified':len(files),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True}
    ep['existing_input_physical_backup']=pairs
    node={'scope_authorization':owner.SCOPE,'source_preparation_authorized':True,'source_qualification':ep['source_qualification'],
        'jobs':{owner.ROLE:{'stage':ep['stage'],'plan':epref}}}
    gate={'plan':epref,'source_qualification':ep['source_qualification'],'status':'PREPARED_NOT_ADMITTED'if label=='SOURCE'else'COMPLETE_CONSUMED_REVIEW_FINAL_PENDING',
        'max_invocations':1,'claimed_invocations':int(label=='FINAL'),'completed_invocations':int(label=='FINAL'),'remaining_invocations':0,
        **dict.fromkeys(('execution_authorized','training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'),False)}
    policyref=ref(owner.R/'NEXT_RUN_POLICY.json');docs[policyref['path']]={**dict.fromkeys(owner.FLAGS,False),ep['stage']:gate,
        'current_work':{'direction_low_adverse_work':{'dynamic_state_transition_work':{'frozen_dev':node}}}}
    result=None;completion=None
    if label=='SOURCE':required=[binding,policyref,*owner.source_refs(authority,lambda r:docs[r['path']]),owner.MANIFEST]
    else:
        completion={n[:-5].lower():ref(root/n)for n in owner.OUTPUTS if n.endswith('.json')}
        own=lambda n:ref(root/n)
        certificate=seal({'schema_version':owner.SCHEMA+'_targets','target_arrays':own('DEV_JUNE_TARGETS.npz'),'array_headers':{str(i):{}for i in range(40)},
            'rows':6024,'population_role':'DEV_JUNE2026','lower_ns':1780272000000000000,'observation_cutoff_ns':1782864000000000000,
            'source_manifest':owner.MANIFEST,'raw_tape':inputs['raw_tape'],'TEST_rows':0,
            **dict.fromkeys(('whole_stored_pre_July_FSM_history','all_registered_June_issues_preserved','UNKNOWN_preserved'),True),
            **dict.fromkeys(('FSM_restart_at_June','TRAIN_statistics_modified','future_target_metadata_as_model_input'),False)})
        authentication={'checkpoint':inputs['checkpoint'],'original_plan':inputs['parent_scientific_plan'],'cursor':3694,
            'full10_proof':copy.deepcopy(docs[inputs['checkpoint_receipt']['path']]['proof']),
            **dict.fromkeys(('all10_authenticated_before_copy','all10_preserved_after_copy','model_state_strict_restored','process_RNG_and_modes_preserved','current_runtime_bound_to_DEV_plan'),True),
            **dict.fromkeys(('optimizer_constructed_or_restored','checkpoint_RNG_restored','new_cold_training_resume_claimed'),False)}
        initial={'TRAIN_rows':354550,'DEV_rows':6024,'actual_archive_arrays':11,**{k:inputs[k]for k in('initial_plan','initial_result','initial_prediction')},
            'reference_origin':'authenticated_own_INITIAL_actual_device_F32_values_broadcast_to_DEV','all_original_TRAIN_rows_and_constants_verified':True,
            'CPU_reconstruction_used_as_REFERENCE':False,'trained_model_used_as_REFERENCE':False}
        score={'schema_version':owner.SCHEMA+'_score','population_role':'DEV_JUNE2026','rows':6024,'June_is_reused_development':True,'full_requested_scope_qualified':False,
            **dict.fromkeys(('TRAIN_statistics_modified','threshold_or_checkpoint_selection','economic_edge_proven','trading_authority'),False)}
        docs.update({str(root/'DEV_JUNE_TARGET_CERTIFICATE.json'):certificate,str(root/'CHECKPOINT_AUTHENTICATION.json'):authentication,
            str(root/'INITIAL_REFERENCE_AUTHENTICATION.json'):initial,str(root/'DEV_JUNE_SCORE.json'):score,str(root/'INPUT_QUALIFICATION.json'):{}})
        result={'schema_version':owner.SCHEMA+'_result','complete':True,'role':owner.ROLE,'plan':epref,'claim':completion['claim'],
            'counts':counts,'scope_authorization':owner.SCOPE,'population_role':'DEV_JUNE2026','rows':6024,
            **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged','state_RNG_modes_outside_preserved','June_is_reused_development'),True),
            **dict.fromkeys(('test_data_used','TRAIN_statistics_modified','training_performed','generalization_proven','economic_edge_proven'),False),
            'payload_guard':{'denied_attempts':0,'physical_payload_opens':ep['physical_io']['per_path_open_counts']},'direction_io_firewall':{'denied_attempts':0},
            'target_arrays':own('DEV_JUNE_TARGETS.npz'),'target_certificate':own('DEV_JUNE_TARGET_CERTIFICATE.json'),
            'prediction':{'arrays':own('DEV_JUNE.npz'),'array_headers':dict.fromkeys(owner.PREDICTION_KEYS,{})},'score':own('DEV_JUNE_SCORE.json'),
            'checkpoint_authentication':own('CHECKPOINT_AUTHENTICATION.json'),'input_qualification':own('INPUT_QUALIFICATION.json'),
            'initial_reference_authentication':own('INITIAL_REFERENCE_AUTHENTICATION.json'),'full_requested_scope_qualified':False}
        docs[completion['claim']['path']]={'plan':epref,'role':owner.ROLE};docs[completion['result']['path']]=result
        docs[completion['terminal']['path']]={'plan':epref,'claim':completion['claim'],'result':completion['result'],'status':'COMPLETE',
            'exit_code':0,'source_unchanged':True,'test_data_used':False}
        required=[binding,epref,policyref,*completion.values(),own('DEV_JUNE_TARGETS.npz'),own('DEV_JUNE.npz')]
    conf={'run_id':owner.NAME,'label':label,'plan':binding,'files':list({r['path']:r for r in required}.values()),'completion':completion}
    return conf,ref(owner.E/(owner.NAME+'_'+label+'_CONFIGURATION.json')),lambda r:docs[r['path']],docs,ep,result


def validate(c):
    conf,binding,read,*_=c
    return owner.configuration(conf,binding,read,SimpleNamespace(validate_member_path=owner.scoped_member_validator(generic)),'a'*64)


def test_exact_SOURCE_has_all_parents_and_no_input_payload_recopy(monkeypatch):
    c=case(monkeypatch);_,_,_,wanted,generated=validate(c)
    assert generated=={}and all(Path(p).suffix not in('.npz','.pt')for p in wanted)
    assert owner.MANIFEST['path']in wanted and owner.PARENT['path']in wanted
    assert all(v['path']in wanted for pair in c[4]['existing_input_physical_backup'].values()for v in pair.values())


def test_exact_FINAL_keeps_own40_and11_archives_and_false_qualification(monkeypatch):
    c=case(monkeypatch,'FINAL');_,_,_,wanted,generated=validate(c)
    assert set(generated)=={str(owner.E/owner.NAME/n)for n in('DEV_JUNE_TARGETS.npz','DEV_JUNE.npz')}
    assert not any(Path(p).suffix=='.pt'for p in wanted)
    assert c[5]['full_requested_scope_qualified']is False and 'old_weights_loaded'not in c[5]


@pytest.mark.parametrize('fault',['old_name','wrong_role','wrong_schema','wrong_kind','wrong_model','model_hash','input_count',
    'wrong_native_hash','missing_owner','missing_parent','missing_preserved_payload','wrong_initial_FINAL','wrong_SCI_FINAL',
    'source_payload','global_training','open_gate','wrong_Q_operator','source_claim'])
def test_SOURCE_rejects_incomplete_or_substituted_authority(monkeypatch,fault):
    c=case(monkeypatch);conf,_,_,docs,ep,_=c
    if fault=='old_name':conf['run_id']=owner.INITIAL_NAME
    elif fault=='wrong_role':ep['role']='scientific'
    elif fault=='wrong_schema':ep['schema_version']=owner.TRAIN_SCHEMA
    elif fault=='wrong_kind':ep['kind']=owner.MODEL
    elif fault=='wrong_model':ep['model_function']='native_m5_joint_state_path'
    elif fault=='model_hash':ep['metadata']['model_contract']['contract_sha256']='b'*64
    elif fault=='input_count':ep['inputs'].pop('normalization')
    elif fault=='wrong_native_hash':ep['inputs']['native_manifest']={**owner.MANIFEST,'sha256':'b'*64}
    elif fault=='missing_owner':conf['files']=[v for v in conf['files']if v!=ep['operator']]
    elif fault=='missing_parent':conf['files']=[v for v in conf['files']if v!=ep['existing_input_physical_backup']['BASE']['receipt']]
    elif fault=='missing_preserved_payload':
        for pair in ep['existing_input_physical_backup'].values():
            m=docs[pair['manifest']['path']];m['files']=[v for v in m['files']if v!=ep['inputs']['raw_tape']];docs[pair['receipt']['path']]['members_verified']=len(m['files'])
    elif fault in('wrong_initial_FINAL','wrong_SCI_FINAL'):
        name=owner.INITIAL_NAME if fault=='wrong_initial_FINAL'else owner.SCI_NAME;pair=ep['existing_input_physical_backup'][name]
        docs[pair['manifest']['path']]['run_id']=docs[pair['receipt']['path']]['run_id']='FOREIGN'
    elif fault=='source_payload':conf['files'].append(ep['inputs']['checkpoint'])
    elif fault=='global_training':docs[str(owner.R/'NEXT_RUN_POLICY.json')]['training_enabled']=True
    elif fault=='open_gate':docs[str(owner.R/'NEXT_RUN_POLICY.json')][ep['stage']]['execution_authorized']=True
    elif fault=='wrong_Q_operator':docs[ep['source_qualification']['path']]['private_operators']['backup_operator']=owner.PARENT
    elif fault=='source_claim':conf['completion']={'claim':ref(owner.E/'CLAIM.json')}
    with pytest.raises(ValueError):validate(c)


@pytest.mark.parametrize('fault',['failed','null_source','optimizer','prior_fit','extra_checkpoint','input_archive',
    'optimizer_restore','RNG_restore','not_strict_model','false_full10','fake_INITIAL','false_acceptance','missing_completion','target_count'])
def test_FINAL_rejects_relabel_refit_input_copy_or_false_restore(monkeypatch,fault):
    c=case(monkeypatch,'FINAL');conf,_,_,docs,ep,result=c;root=owner.E/owner.NAME
    if fault=='failed':docs[str(root/'TERMINAL.json')]['status']='FAILED_CONSUMED'
    elif fault=='null_source':result['source_unchanged']=None
    elif fault=='optimizer':result['counts']['optimizer_updates']=1
    elif fault=='prior_fit':result['counts']['prior_fits']=1
    elif fault=='extra_checkpoint':conf['files'].append(ep['inputs']['checkpoint'])
    elif fault=='input_archive':result['target_arrays']=ep['inputs']['raw_tape']
    elif fault=='optimizer_restore':docs[str(root/'CHECKPOINT_AUTHENTICATION.json')]['optimizer_constructed_or_restored']=True
    elif fault=='RNG_restore':docs[str(root/'CHECKPOINT_AUTHENTICATION.json')]['checkpoint_RNG_restored']=True
    elif fault=='not_strict_model':docs[str(root/'CHECKPOINT_AUTHENTICATION.json')]['model_state_strict_restored']=False
    elif fault=='false_full10':docs[str(root/'CHECKPOINT_AUTHENTICATION.json')]['full10_proof']['model_state']='c'*64
    elif fault=='fake_INITIAL':docs[str(root/'INITIAL_REFERENCE_AUTHENTICATION.json')]['CPU_reconstruction_used_as_REFERENCE']=True
    elif fault=='false_acceptance':result['full_requested_scope_qualified']=True
    elif fault=='missing_completion':conf['completion'].pop('input_qualification')
    elif fault=='target_count':
        cert=docs[str(root/'DEV_JUNE_TARGET_CERTIFICATE.json')];cert['array_headers'].pop('0');docs[str(root/'DEV_JUNE_TARGET_CERTIFICATE.json')]=seal(cert)
    with pytest.raises(ValueError):validate(c)


@pytest.mark.parametrize('kernel',['pack','mac'])
def test_same_exact_manifest_exception_and_no_untrusted_import(kernel,tmp_path):
    check=owner.scoped_member_validator(generic);check(owner.MANIFEST['path'],owner.MANIFEST['sha256'],'SOURCE',{})
    for path,digest,label in[(owner.MANIFEST['path'],'b'*64,'SOURCE'),(owner.MANIFEST['path'],owner.MANIFEST['sha256'],'FINAL'),
        (owner.MANIFEST['path'].replace('MANIFEST.json','OTHER.json'),owner.MANIFEST['sha256'],'SOURCE'),('/home/andre2/GX1_RUNS/../OTHER.json','a'*64,'SOURCE')]:
        with pytest.raises(ValueError):check(path,digest,label,{})
    p=tmp_path/'untrusted.py';p.write_text('raise AssertionError("must not import")');link=tmp_path/'link.py';link.symlink_to(p)
    with pytest.raises(ValueError):owner.physical(link)
    with pytest.raises(ValueError,match='FROZEN_PARENT_SHA'):owner.bind_parent(p)


# Exact direction-path DEV wrapper; no actual packs or payloads in these tests.
DIRECTION_PATH_DEV_BACKUP_SOURCE=owner.E/'gx1_direction_path_frozen_dev_backup_20261209_001.py'
_direction_path_dev_backup_spec=importlib.util.spec_from_file_location('gx1_direction_path_dev_backup_test_owner',DIRECTION_PATH_DEV_BACKUP_SOURCE)
direction_path_dev_backup=importlib.util.module_from_spec(_direction_path_dev_backup_spec);_direction_path_dev_backup_spec.loader.exec_module(direction_path_dev_backup)

def _direction_path_dev_backup_case(monkeypatch,label='SOURCE'):
    model=seal({'model_function':direction_path_dev_backup.MODEL,'synthetic_metadata_fixture':True,'raw_scalar_outputs':2321,
        'direction_path_fit_statistics':{'global_TRAIN_M':151128535},'direction_path_task_contract':{'target_contract':{'synthetic':True}}});monkeypatch.setattr(direction_path_dev_backup,'MODEL_SHA',model['contract_sha256'])
    epref=ref(direction_path_dev_backup.E/(direction_path_dev_backup.NAME+'_PLAN.json'));binding=ref(direction_path_dev_backup.E/(direction_path_dev_backup.NAME+'_BACKUP_PLAN.json'));root=direction_path_dev_backup.E/direction_path_dev_backup.NAME
    inputs={k:ref(direction_path_dev_backup.E/('PARENT_'+k+'.json'))for k in direction_path_dev_backup.INPUTS}
    inputs.update(scope_authorization=direction_path_dev_backup.SCOPE,native_manifest=direction_path_dev_backup.MANIFEST,
        feature_archive=ref(direction_path_dev_backup.E/'PARENT_FEATURES.npz'),raw_tape=ref(direction_path_dev_backup.E/'PARENT_RAW.npz'),
        initial_prediction=ref(direction_path_dev_backup.E/direction_path_dev_backup.INITIAL_NAME/'INITIAL_PREDICTIONS.npz'),
        checkpoint=ref(direction_path_dev_backup.E/direction_path_dev_backup.SCI_NAME/'FINAL003694.pt'))
    for prefix,name in [('data',direction_path_dev_backup.DATA_NAME),('initial',direction_path_dev_backup.INITIAL_NAME),('parent_scientific',direction_path_dev_backup.SCI_NAME)]:
        for leaf in('result','terminal'):inputs[prefix+'_'+leaf]=ref(direction_path_dev_backup.E/name/(leaf.upper()+'.json'))
        if prefix!='data':inputs[prefix+'_plan']=ref(direction_path_dev_backup.E/(name+'_PLAN.json'))
    inputs['checkpoint_receipt']=ref(direction_path_dev_backup.E/direction_path_dev_backup.SCI_NAME/'FINAL003694_RECEIPT.json')
    counts={**dict.fromkeys(direction_path_dev_backup.ZERO_WORK,0),'DEV_rows':6024,'NN_forwards':63,'forward_rows':6024,
        'model_constructions':1,'model_restores':1,'checkpoint_loads':1,'score_calls':4}
    ep={'schema_version':direction_path_dev_backup.SCHEMA,'name':direction_path_dev_backup.NAME,'stage':direction_path_dev_backup.NAME.lower(),'role':direction_path_dev_backup.ROLE,'kind':direction_path_dev_backup.KIND,
        'model_function':direction_path_dev_backup.MODEL,'output_root':str(root),'max_invocations':1,'output_names':sorted(direction_path_dev_backup.OUTPUTS),
        'source_commit':'CURRENT_HEAD','source_qualification':ref(direction_path_dev_backup.E/'DEV_Q.json'),'operator':ref(direction_path_dev_backup.R/direction_path_dev_backup.WORKER),
        'source_owners':{direction_path_dev_backup.WORKER:'a'*64},'source_owner_count':1,'metadata':{'model_contract':model},'inputs':inputs,'limits':counts,
        'physical_io':{'per_path_open_counts':{inputs['feature_archive']['path']:4,inputs['raw_tape']['path']:3,
            inputs['initial_prediction']['path']:3,inputs['checkpoint']['path']:4,str(root/'DEV_JUNE_TARGETS.npz'):3,str(root/'DEV_JUNE.npz'):3}},
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','run_authority',
            'M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'),False)}
    authority={'schema_version':direction_path_dev_backup.AUTHORITY_SCHEMA,'name':direction_path_dev_backup.NAME,'run_id':direction_path_dev_backup.NAME,'role':direction_path_dev_backup.ROLE,'model_function':direction_path_dev_backup.MODEL,
        'source_commit':ep['source_commit'],'source_qualification':ep['source_qualification'],'scope_authorization':direction_path_dev_backup.SCOPE,
        'physical_backup_scope':direction_path_dev_backup.OPS,'backup_operator':ref(direction_path_dev_backup.SELF),'backup_parent':direction_path_dev_backup.PARENT,'backup_cores':direction_path_dev_backup.CORES,
        'frozen_provenance':direction_path_dev_backup.PROVENANCE,'execution_plan':epref}
    scope={'run_name':direction_path_dev_backup.NAME,'schema':direction_path_dev_backup.SCHEMA,'role':direction_path_dev_backup.ROLE,'model_contract_sha256':model['contract_sha256'],
        'source_preparation_authorized':True,**dict.fromkeys(('execution_authorized','training_authorized','genuine_payload_reads_authorized',
            'genuine_native_model_or_optimizer_work_authorized','TEST_authorized'),False)}
    ops={'private_operator_path':str(direction_path_dev_backup.SELF),'backup_authority_schema':direction_path_dev_backup.AUTHORITY_SCHEMA,'execution_scope':direction_path_dev_backup.SCOPE,
        'name':direction_path_dev_backup.NAME,'role':direction_path_dev_backup.ROLE,'model_contract_sha256':model['contract_sha256'],'frozen_parent':direction_path_dev_backup.PARENT,
        'frozen_provenance':direction_path_dev_backup.PROVENANCE,'SOURCE_manifest_exception':direction_path_dev_backup.MANIFEST,'source_preparation_authorized':True,
        **dict.fromkeys(('actual_pack_or_mac_execution_authorized_by_this_document','numerical_execution_authorized','training_authorized',
            'TEST_authorized','input_payload_recopy_authorized'),False)}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':ep['source_commit'],'scope_authorization':direction_path_dev_backup.SCOPE,
        'operator':ep['operator'],'source_owner_scopes':{direction_path_dev_backup.SCHEMA:ep['source_owners']},'private_operators':{'backup_operator':authority['backup_operator']}}
    docs={epref['path']:ep,binding['path']:authority,direction_path_dev_backup.SCOPE['path']:scope,direction_path_dev_backup.OPS['path']:ops,ep['source_qualification']['path']:q}
    factory={'initial_only':True,'model_contract':model,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    parent_results={}
    for prefix,name,role,schema in [('data',direction_path_dev_backup.DATA_NAME,'data',direction_path_dev_backup.BASE_SCHEMA),('initial',direction_path_dev_backup.INITIAL_NAME,'initial',direction_path_dev_backup.BASE_SCHEMA),
        ('parent_scientific',direction_path_dev_backup.SCI_NAME,'scientific',direction_path_dev_backup.TRAIN_SCHEMA)]:
        pref=ref(direction_path_dev_backup.E/(name+'_PLAN.json'));claim=ref(direction_path_dev_backup.E/name/'CLAIM.json');qref=ref(direction_path_dev_backup.E/(name+'_Q.json'))
        pc={'optimizer_updates':3694 if role=='scientific'else 0,'logical_batches_consumed':3694 if role=='scientific'else 0}
        pp={'name':name,'role':role,'schema_version':schema,'model_function':direction_path_dev_backup.MODEL,'output_root':str(direction_path_dev_backup.E/name),
            'source_qualification':qref,'source_commit':'PARENT_HEAD','operator':ref(direction_path_dev_backup.R/'gx1/audit/native_m5_first_hit_opportunity_study_v1.py'),
            'source_owners':{'gx1/audit/native_m5_first_hit_opportunity_study_v1.py':'a'*64},'limits':pc,'metadata':{'model_contract':model}}
        pr={'role':role,'schema_version':schema+'_result','complete':True,'plan':pref,'claim':claim,'counts':pc,'factory':factory,
            'training_performed':role=='scientific','old_weights_loaded':False,'test_data_used':False,
            **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'),True)}
        if role=='data':pr.update(data_qualified=True,model_ready=True,model_contract=model,
            outputs={k:inputs[k]for k in('direction_path_task_contract','direction_path_target_certificate','direction_path_fit_statistics','data_qualification')})
        if role=='initial':pr['readout']={'actual_device_2321_outputs_match_factory_exactly':True,'prediction':{'arrays':inputs['initial_prediction'],'array_headers':dict.fromkeys(direction_path_dev_backup.PREDICTION_KEYS,{})},
            'native20_projection':{'first_turn_is_full_preceding_hazard_CDF':True,'additional_training_observations':False}}
        if role=='scientific':
            receipt={'plan':pref,'checkpoint':inputs['checkpoint'],'cursor':3694,'cursor_semantics':'complete_consecutive_TRAIN_prefix',
                'selected_canonical_batches':[],'proof':dict.fromkeys(direction_path_dev_backup.FULL10,'b'*64)}
            pr.update(one_epoch_completed=True,checkpoints={'FINAL003694':{'checkpoint':inputs['checkpoint'],'receipt':inputs['checkpoint_receipt'],'receipt_document':receipt}})
            docs[inputs['checkpoint_receipt']['path']]=receipt
        terminal={'plan':pref,'claim':claim,'result':inputs[prefix+'_result'],'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False}
        docs.update({pref['path']:pp,inputs[prefix+'_result']['path']:pr,inputs[prefix+'_terminal']['path']:terminal,
            claim['path']:{'role':role,'plan':pref},qref['path']:{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':'PARENT_HEAD',
                'operator':pp['operator'],'source_owner_scopes':{schema:pp['source_owners']}}})
        parent_results[role]=pr
    pairs={}
    for name,files in [('BASE',list(v for k,v in inputs.items()if k!='scope_authorization')),
        (direction_path_dev_backup.DATA_NAME,[inputs[k]for k in('data_result','data_terminal','data_qualification')]),
        (direction_path_dev_backup.INITIAL_NAME,[inputs[k]for k in('initial_plan','initial_result','initial_terminal','initial_prediction')]),
        (direction_path_dev_backup.SCI_NAME,[inputs[k]for k in('parent_scientific_plan','parent_scientific_result','parent_scientific_terminal','checkpoint','checkpoint_receipt')])]:
        pair={'manifest':ref(direction_path_dev_backup.E/(name+'_FINAL_MANIFEST.json')),'receipt':ref(direction_path_dev_backup.E/(name+'_FINAL_RECEIPT.json'))};pairs[name]=pair
        bp=ref(direction_path_dev_backup.E/(name+'_BACKUP_PLAN.json'));docs[pair['manifest']['path']]={'plan':bp,'run_id':name,'label':'FINAL','files':files}
        docs[pair['receipt']['path']]={'plan':bp,'run_id':name,'label':'FINAL','manifest_sha256':pair['manifest']['sha256'],
            'members_verified':len(files),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True}
    ep['existing_input_physical_backup']=pairs
    node={'scope_authorization':direction_path_dev_backup.SCOPE,'source_preparation_authorized':True,'source_qualification':ep['source_qualification'],
        'jobs':{direction_path_dev_backup.ROLE:{'stage':ep['stage'],'plan':epref}}}
    gate={'plan':epref,'source_qualification':ep['source_qualification'],'status':'PREPARED_NOT_ADMITTED'if label=='SOURCE'else'COMPLETE_CONSUMED_REVIEW_FINAL_PENDING',
        'max_invocations':1,'claimed_invocations':int(label=='FINAL'),'completed_invocations':int(label=='FINAL'),'remaining_invocations':0,
        **dict.fromkeys(('execution_authorized','training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'),False)}
    policyref=ref(direction_path_dev_backup.R/'NEXT_RUN_POLICY.json');docs[policyref['path']]={**dict.fromkeys(direction_path_dev_backup.FLAGS,False),ep['stage']:gate,
        'current_work':{'direction_low_adverse_work':{'direction_path_work':{'frozen_dev':node}}}}
    result=None;completion=None
    if label=='SOURCE':required=[binding,policyref,*direction_path_dev_backup.source_refs(authority,lambda r:docs[r['path']]),direction_path_dev_backup.MANIFEST]
    else:
        completion={n[:-5].lower():ref(root/n)for n in direction_path_dev_backup.OUTPUTS if n.endswith('.json')}
        own=lambda n:ref(root/n)
        certificate=seal({'schema_version':direction_path_dev_backup.SCHEMA+'_targets','target_arrays':own('DEV_JUNE_TARGETS.npz'),'array_headers':{str(i):{}for i in range(37)},
            'rows':6024,'population_role':'DEV_JUNE2026','lower_ns':1780272000000000000,'observation_cutoff_ns':1782864000000000000,
            'source_manifest':direction_path_dev_backup.MANIFEST,'raw_tape':inputs['raw_tape'],'TEST_rows':0,
            'TRAIN_state_tape_extended_or_imputed':False,'raw_array_inventory':76,'raw_arrays_decoded':64,
            'direction_path_target_contract':model['direction_path_task_contract']['target_contract'],
            **dict.fromkeys(('whole_stored_pre_July_FSM_history','all_registered_June_issues_preserved','UNKNOWN_preserved'),True),
            **dict.fromkeys(('FSM_restart_at_June','TRAIN_statistics_modified','future_target_metadata_as_model_input'),False)})
        authentication={'checkpoint':inputs['checkpoint'],'original_plan':inputs['parent_scientific_plan'],'cursor':3694,
            'full10_proof':copy.deepcopy(docs[inputs['checkpoint_receipt']['path']]['proof']),
            **dict.fromkeys(('all10_authenticated_before_copy','all10_preserved_after_copy','model_state_strict_restored','process_RNG_and_modes_preserved','current_runtime_bound_to_DEV_plan'),True),
            **dict.fromkeys(('optimizer_constructed_or_restored','checkpoint_RNG_restored','new_cold_training_resume_claimed'),False)}
        initial={'TRAIN_rows':354550,'DEV_rows':6024,'actual_archive_arrays':13,**{k:inputs[k]for k in('initial_plan','initial_result','initial_prediction')},
            'reference_origin':'authenticated_own_INITIAL_actual_device_F32_values_broadcast_to_DEV','all_original_TRAIN_rows_and_constants_verified':True,
            'CPU_reconstruction_used_as_REFERENCE':False,'trained_model_used_as_REFERENCE':False}
        score={'qualification_status':'REPORT_ONLY_NO_NEW_PATH_SELECTION_RULE','frozen_TRAIN_global_M':151128535,'frozen_TRAIN_base_M':11931025,'schema_version':direction_path_dev_backup.SCHEMA+'_score','population_role':'DEV_JUNE2026','rows':6024,'June_is_reused_development':True,'full_requested_scope_qualified':False,
            **dict.fromkeys(('TRAIN_statistics_modified','threshold_or_checkpoint_selection','economic_edge_proven','trading_authority'),False)}
        docs.update({str(root/'DEV_JUNE_TARGET_CERTIFICATE.json'):certificate,str(root/'CHECKPOINT_AUTHENTICATION.json'):authentication,
            str(root/'INITIAL_REFERENCE_AUTHENTICATION.json'):initial,str(root/'DEV_JUNE_SCORE.json'):score,str(root/'INPUT_QUALIFICATION.json'):{}})
        result={'schema_version':direction_path_dev_backup.SCHEMA+'_result','complete':True,'role':direction_path_dev_backup.ROLE,'plan':epref,'claim':completion['claim'],
            'counts':counts,'scope_authorization':direction_path_dev_backup.SCOPE,'population_role':'DEV_JUNE2026','rows':6024,
            **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged','state_RNG_modes_outside_preserved','June_is_reused_development'),True),
            **dict.fromkeys(('test_data_used','TRAIN_statistics_modified','training_performed','generalization_proven','economic_edge_proven'),False),
            'payload_guard':{'denied_attempts':0,'physical_payload_opens':ep['physical_io']['per_path_open_counts']},'direction_io_firewall':{'denied_attempts':0},
            'target_arrays':own('DEV_JUNE_TARGETS.npz'),'target_certificate':own('DEV_JUNE_TARGET_CERTIFICATE.json'),
            'prediction':{'arrays':own('DEV_JUNE.npz'),'array_headers':dict.fromkeys(direction_path_dev_backup.PREDICTION_KEYS,{})},'score':own('DEV_JUNE_SCORE.json'),
            'checkpoint_authentication':own('CHECKPOINT_AUTHENTICATION.json'),'input_qualification':own('INPUT_QUALIFICATION.json'),
            'initial_reference_authentication':own('INITIAL_REFERENCE_AUTHENTICATION.json'),'full_requested_scope_qualified':False}
        docs[completion['claim']['path']]={'plan':epref,'role':direction_path_dev_backup.ROLE};docs[completion['result']['path']]=result
        docs[completion['terminal']['path']]={'plan':epref,'claim':completion['claim'],'result':completion['result'],'status':'COMPLETE',
            'exit_code':0,'source_unchanged':True,'test_data_used':False}
        pair={'manifest':ref(direction_path_dev_backup.E/'SYNTHETIC_DEV_SOURCE_MANIFEST.json'),'receipt':ref(direction_path_dev_backup.E/'SYNTHETIC_DEV_SOURCE_RECEIPT.json')}
        source_files=[epref,ep['source_qualification'],ep['operator'],direction_path_dev_backup.SCOPE,direction_path_dev_backup.OPS,direction_path_dev_backup.DESIGN]
        docs[pair['manifest']['path']]={'run_id':direction_path_dev_backup.NAME,'label':'SOURCE','plan':binding,'files':source_files}
        docs[pair['receipt']['path']]={'run_id':direction_path_dev_backup.NAME,'label':'SOURCE','plan':binding,'manifest_sha256':pair['manifest']['sha256'],
            'members_verified':len(source_files),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True}
        gate.update(SOURCE_backup=pair,SOURCE_backup_verified=True)
        required=[binding,epref,policyref,*pair.values(),*completion.values(),own('DEV_JUNE_TARGETS.npz'),own('DEV_JUNE.npz')]
    conf={'run_id':direction_path_dev_backup.NAME,'label':label,'plan':binding,'files':list({r['path']:r for r in required}.values()),'completion':completion}
    return conf,ref(direction_path_dev_backup.E/(direction_path_dev_backup.NAME+'_'+label+'_CONFIGURATION.json')),lambda r:docs[r['path']],docs,ep,result


def _direction_path_dev_backup_validate(case):
    conf,binding,read,*_=case
    return direction_path_dev_backup.configuration(conf,binding,read,SimpleNamespace(validate_member_path=direction_path_dev_backup.scoped_member_validator(generic)),'a'*64)


@pytest.mark.parametrize('label',['SOURCE','FINAL'])
def test_direction_path_DEV_backup_exact_new_SOURCE_or_own37target13prediction_FINAL(monkeypatch,label):
    case=_direction_path_dev_backup_case(monkeypatch,label);_,_,_,wanted,generated=_direction_path_dev_backup_validate(case)
    if label=='SOURCE':assert generated=={}and all(Path(p).suffix not in('.pt','.npz')for p in wanted)
    else:
        assert len(generated)==2 and not any(Path(p).suffix=='.pt'for p in wanted)
        assert case[5]['full_requested_scope_qualified']is False and 'old_weights_loaded'not in case[5]


@pytest.mark.parametrize('fault',['old_INITIAL','old_model','wrong_SCI','no_parent_FINAL','SOURCE_payload','open_gate','wrong_Q'])
def test_direction_path_DEV_backup_rejects_stale_parent_or_unknown_authority(monkeypatch,fault):
    case=_direction_path_dev_backup_case(monkeypatch);conf,_,_,docs,ep,_=case
    if fault=='old_INITIAL':ep['inputs']['initial_prediction']['path']=str(owner.E/owner.INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
    elif fault=='old_model':ep['model_function']=owner.MODEL
    elif fault=='wrong_SCI':ep['inputs']['checkpoint']['path']=str(owner.E/owner.SCI_NAME/'FINAL003694.pt')
    elif fault=='no_parent_FINAL':docs[ep['existing_input_physical_backup'][direction_path_dev_backup.SCI_NAME]['manifest']['path']]['label']='SOURCE'
    elif fault=='SOURCE_payload':conf['files'].append(ep['inputs']['raw_tape'])
    elif fault=='open_gate':docs[str(owner.R/'NEXT_RUN_POLICY.json')][ep['stage']]['execution_authorized']=True
    else:docs[ep['source_qualification']['path']]['private_operators']['backup_operator']=ref(owner.SELF)
    with pytest.raises(ValueError):_direction_path_dev_backup_validate(case)


@pytest.mark.parametrize('fault',['old11_initial','old40_targets','RNG_restore','optimizer_refit','claim_learning','missing_own_SOURCE'])
def test_direction_path_DEV_backup_FINAL_rejects_false_2321_auth_or_learning(monkeypatch,fault):
    case=_direction_path_dev_backup_case(monkeypatch,'FINAL');_,_,_,docs,ep,result=case
    if fault=='old11_initial':docs[result['initial_reference_authentication']['path']]['actual_archive_arrays']=11
    elif fault=='old40_targets':
        cert=docs[result['target_certificate']['path']];cert['array_headers'].update({str(i):{}for i in range(37,40)})
        docs[result['target_certificate']['path']]=seal(cert)
    elif fault=='RNG_restore':docs[result['checkpoint_authentication']['path']]['checkpoint_RNG_restored']=True
    elif fault=='optimizer_refit':result['counts']['optimizer_updates']=1
    elif fault=='claim_learning':docs[result['score']['path']]['full_requested_scope_qualified']=True
    else:docs[str(owner.R/'NEXT_RUN_POLICY.json')][ep['stage']]['SOURCE_backup_verified']=False
    with pytest.raises(ValueError):_direction_path_dev_backup_validate(case)
