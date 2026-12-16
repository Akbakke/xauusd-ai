"""One-use honest June development data and frozen first-hit readout; no fitting."""
from __future__ import annotations
_DIRECTION_FIREWALL=None


def _permuted_first_side_order(plan,docs,scope):
    prior,result=docs['parent_scientific_plan'],docs['parent_scientific_result'];trajectory=result['trajectory'];identity=prior['training_order_identity']
    order=contract.old_execution.first_side_training_order(prior)
    expected={'batch_rows':96,'batches_per_pass':3694,'tail_rows':22,'logical_batches':3694,'update_flags':[True]*3694,'passes':1,'qualification_batch_order':[],'scope':contract.old_execution.BATCH_ORDER_VISIT_SCOPE,'training_order_identity':identity,'canonical_batch_order':order}
    need(prior['name']==contract.old_execution.BATCH_ORDER_NAME and prior['inputs']['scope_authorization']==scope['parent_batch_order_scope']==contract.old_execution.BATCH_ORDER_SCOPE and identity==scope['training_order_identity']and trajectory['schedule']==expected and trajectory['source_owners']==prior['source_owners']==scope['scientific_source_owners']and trajectory['recipe']==prior['recipe']and trajectory['model_function']==contract.FIRST_SIDE_MODEL and trajectory['model_contract']==prior['metadata']['model_contract'],'FIRST_SIDE_AUTHENTIC_PERMUTED_SCI_TRAJECTORY')
    steps=result['steps'];need(type(steps)is list and len(steps)==3694 and all(type(v['logical_index'])is int and v['logical_index']==i and type(v['canonical_batch'])is int and v['canonical_batch']==order[i]and v['rows']==(22 if order[i]==3693 else 96)and v['optimizer_update_applied']is True for i,v in enumerate(steps)),'FIRST_SIDE_ALL3694_DECLARED_SCI_VISITS')
    return order

def _permuted_first_side_receipt_proof(plan,docs,value):
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    result=docs['parent_scientific_result'];trajectory=result['trajectory'];cursor=value['cursor']
    metadata={'trajectory':trajectory,'position':train.position(trajectory['schedule'],cursor),'steps':result['steps'][:cursor],'scores':{'INITIAL':plan['inputs']['initial_result']},'scheduler_state':None,'training':True,'optimizer_parameter_names':trajectory['optimizer_parameter_names']}
    need(all(value['proof'][key]==core.state_sha(data)for key,data in metadata.items()),'FIRST_SIDE_RECEIPT_FULL10_METADATA_COMPONENTS')

def _permuted_first_side_scope(plan,docs):
    scope=docs['scope_authorization'];candidate=contract.first_side_binding(plan)
    need(scope['schema_version']=='gx1_first_side_batch_order_dev_june_source_scope_v1'and scope['name']==candidate['name']and scope['source_preparation_authorized']is scope['synthetic_CPU_tests_authorized']is True and all(scope[k]is False for k in('training_authorized','TEST_authorized','actual_payload_reads_authorized','NN_genuine_forwards_authorized'))and scope['new_private_kernel_path']==candidate['kernel']['path'],'FIRST_SIDE004_EXACT_SCOPE')
    original=scope['scientific_source_owners'];owners=plan['source_owners'];before=scope['owners_before'];immutable=scope['immutable_owners']
    need(len(original)==len(owners)==296 and len(before)==4 and len(immutable)==292 and set(original)==set(owners)==set(before)|set(immutable)and set(before).isdisjoint(immutable)and all(original[k]==v['sha256']for k,v in before.items())and all(original[k]==owners[k]==v['sha256']for k,v in immutable.items())and{k for k in owners if owners[k]!=original[k]}==set(before),'FIRST_SIDE004_ONLY_FOUR_EVAL_OWNER_DELTAS')
    need(plan['inputs']['parent_scientific_terminal']==scope['scientific_terminal']and plan['inputs']['checkpoint_receipt']==scope['scientific_final_receipt']and plan['inputs']['initial_result']==scope['own_INITIAL_result']and plan['inputs']['recipe_reference']==scope['own_INITIAL_plan']and ref(contract.FIRST_SIDE_KERNEL['path'])==scope['old_private_kernel_immutable']==contract.FIRST_SIDE_KERNEL and ref(candidate['kernel']['path'])==candidate['kernel'],'FIRST_SIDE004_FROZEN_SOURCE_AND_INITIAL_REFS')
    for key in('parent_batch_order_scope','parent_readiness','prior_eval_source_qualification','scientific_source_qualification','scientific_independent_review'):_read(_typed(scope[key]))
    old_plan,old_result,strata=(_read(_typed(scope[k]))for k in('old_development_plan','old_development_result','old_development_strata_result'))
    need(old_plan['name']==contract.FIRST_SIDE_NAME and old_plan['inputs']['scope_authorization']==contract.FIRST_SIDE_SCOPE and old_result['complete']is True and old_result['plan']==scope['old_development_plan']and old_result['training_performed']is old_result['test_data_used']is False and strata['schema_version']=='gx1_first_side_conditional_dev_june_strata_audit_result_v1'and strata['status']=='PASS_SAVED_OUTPUT_STRATA_AUDIT_NO_NEW_MODEL_TEST'and strata['source_unchanged']is strata['all_input_bookends']is True and strata['training_performed']is strata['test_data_used']is False,'FIRST_SIDE004_FROZEN003_COMPARISON')
    headers=docs['eval_certificate']['array_headers']
    need(all(old_plan['inputs'][k]==plan['inputs'][k]for k in('eval_arrays','eval_certificate','eval_contract','feature_snapshot','feature_archive','normalization','input_binding','fit_statistics','initial_result'))and all(old_result['prediction']['array_headers'][k]==headers[k]for k in('issue_ns','source_rows')),'FIRST_SIDE004_SAME003_CURRENT_JUNE_AXES_AND_REFS')
    score=_read(_typed(old_result['score']));need(score['rows']==strata['report']['rows']==6024 and score['horizon_minutes']==strata['report']['horizon_minutes']==contract.HORIZONS and score['known_first_cells']==267100 and score['counts']==strata['report']['pooled']['counts'],'FIRST_SIDE004_SAME003_ALL48_COMPARISON_COHORTS')
    return [candidate['scope'],scope['old_private_kernel_immutable'],*[scope[k]for k in('parent_batch_order_scope','parent_readiness','prior_eval_source_qualification','scientific_source_qualification','scientific_independent_review','old_development_plan','old_development_result','old_development_strata_result')],old_result['score']]

if __name__=='__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL=install_native_m5_direction_io_firewall()
import argparse,copy,hashlib,io,json,math,os,re,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_frozen_eval_v1 as contract

REPO=contract.REPO;EVIDENCE=contract.EVIDENCE;POLICY=REPO/'NEXT_RUN_POLICY.json'
SCHEMA=contract.SCHEMA;SCOPE=contract.SCOPE;SELF=contract.WORKER
NODE='development_control'
FLAGS=('training_enabled','native_training_enabled','full_epoch_training_allowed','full_val_allowed','native_launch_authorized','exit_training_and_evaluation_this_wave')
BINARY=('.npz','.npy','.pt','.parquet','.safetensors')
FULL10={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
BAR_FIELDS=('bar_start_ns','available_ns','open_available_ns','ohlc','previous_open','previous_close','open_sign','close_sign','observed_previous','m5_count','source_gap')
RAW_FIELDS={'issue_ns','source_row','ohlc','source_gap'}|{'bars_'+tf+'_'+key for tf in('M5','M15','H1','H4','D1')for key in BAR_FIELDS+('row',)}
LOGIT_KEY='m5_first_hit_hazard_logits';MARK_KEY='m5_first_hit_risk_mean_atr';VALID_KEY='m5_first_hit_prediction_valid'
RAW_PARENT={'manifest':{'path':str(EVIDENCE/'M5_F1_RAW_CLOCK_PARENT_PRESERVATION_20261206_001_FINAL_MANIFEST.json'),'sha256':'3fab63b15016a1a458678f84b19740eda9b7047d3cc8003f259acb4fc2158015'},'receipt':{'path':str(EVIDENCE/'M5_F1_RAW_CLOCK_PARENT_PRESERVATION_20261206_001_FINAL_RECEIPT.json'),'sha256':'0afdd76a5790dd9394b806a76f473f237754609a1aa06aeeed0ba762785b6eb2'}}


def need(ok,reason):
    if not bool(ok):raise RuntimeError('FIRST_HIT_DEV_JUNE_'+reason)


def _typed(value):
    return contract.old_execution._typed_ref(value)


def digest(value):
    need(isinstance(value,np.ndarray)and value.flags.c_contiguous and not value.dtype.hasobject,'CANONICAL_ARRAY')
    return hashlib.sha256(memoryview(value).cast('B')).hexdigest()


def ref(path):
    path=Path(path);need(path.is_file()and not path.is_symlink()and path.resolve()==path,'CANONICAL_FILE')
    h=hashlib.sha256()
    with path.open('rb')as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return {'path':str(path),'sha256':h.hexdigest()}


def _read(binding):
    _typed(binding);need(Path(binding['path']).suffix=='.json','METADATA_JSON_ONLY')
    return contract.read_plan(binding['path'],binding['sha256'])


def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,text=True).strip()


def _count(counts,key,n=1):
    need(key in counts and type(n)is int and n>=0,'DECLARED_COUNT:'+key);counts[key]+=n


def publish(root,name,value):
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();path=Path(root)/name;_publish_bytes(path,raw)
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}


def _source(plan):
    need(git('branch','--show-current')=='work/gx1-current'and git('rev-parse','HEAD')==plan['source_commit'],'CURRENT_HEAD')
    dirty=set(git('diff','--name-only').splitlines())|set(git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'FROZEN_SOURCE')
    for path,sha in plan['source_owners'].items():
        need(not Path(path).is_absolute()and '..'not in Path(path).parts and ref(REPO/path)['sha256']==sha,'SOURCE_BOOKEND:'+path)


def _compatibility(plan,docs):
    scope=docs['scope_authorization'];proof=docs['target_extraction_compatibility'];key='gx1/contracts/native_m5_first_hit_opportunity_targets_v1.py'
    need(proof.get('status')=='PASS_MECHANICAL_EXTRACTION_AND_FOCUSED_TRAIN_PARITY'and proof.get('tests_executed')is True
        and type(proof.get('focused_parity_methods_passed'))is int and proof['focused_parity_methods_passed']==5,'FOCUSED_TRAIN_PARITY_REQUIRED')
    receipt=_read(_typed(proof['focused_test_receipt']));test_key='tests/test_native_m5_first_hit_opportunity_targets_v1.py'
    need(type(receipt.get('exit_code'))is int and receipt['exit_code']==0 and receipt.get('source_unchanged')is True
        and proof['current_test_owner']=={'path':str(REPO/test_key),'sha256':plan['source_owners'][test_key]}
        and all(receipt.get('source_before',{}).get(v['path'])==receipt.get('source_after',{}).get(v['path'])==v['sha256']
            for v in(proof['current_target_owner'],proof['current_test_owner'])),'FOCUSED_TRAIN_PARITY_RECEIPT')
    need(proof['scope_authorization']==SCOPE and proof['original_target_owner']['sha256']==scope['parent_scientific']['original_source_owners'][key]
        and proof['current_target_owner']=={'path':str(REPO/key),'sha256':plan['source_owners'][key]}
        and proof['full_original_inverse_sha256']==scope['prechange_owned_sources'][key]['sha256']
        and all(proof[k]is True for k in('full_original_inverse_byte_equality','derive_numerical_allocation_loop_output_readonly_AST_identical',
            'validator_full_predicate_AST_identical_under_explicit_argument_mapping','all_other_definitions_byte_identical',
            'all_original_nonfunction_AST_identical','TRAIN_definition_certificate_statistics_seal_owners_unchanged')),'MECHANICAL_TARGET_COMPATIBILITY')
    need(all(plan['source_owners'].get(k)==v for k,v in scope['immutable_original_training_source_owners'].items())
        and all(plan['source_owners'].get(k)==v['sha256']for k,v in scope['additional_immutable_math_owners'].items()),'IMMUTABLE_NN_AND_MATH_OWNERS')


def _physical_backups(backups,required):
    from gx1.audit.native_m5_horizon_path_study_v1 import _physical_backups as check
    check(backups,required)


def _documents(plan):
    docs={k:_read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'};scope=docs['scope_authorization']
    need(contract.source._sha(scope)==contract.SCOPE_VALUE_SHA256 and scope['population_role']=='DEV_JUNE2026'
        and scope['evaluation_lower_ns']==contract.LOWER_NS and scope['evaluation_upper_ns']==scope['observation_cutoff_ns']==contract.UPPER_NS
        and scope['frozen_TRAIN_upper_ns']==contract.TRAIN_UPPER_NS and scope['threshold_issue_M5_ATR14']==.5
        and scope['source_preparation_and_focused_CPU_tests_authorized']is True and all(scope[k]is False for k in
            ('training_authorized','TEST_authorized','genuine_payload_reads_authorized','genuine_native_model_construct_or_forward_authorized','actual_execution_authorized_by_this_document')),'SOURCE_SCOPE')
    train=scope['TRAIN_and_INITIAL_refs'];features=scope['feature_inputs'];parent=scope['parent_scientific']
    for k in('task_contract','target_certificate','fit_statistics','recipe_reference','initial_result','initial_terminal'):need(plan['inputs'][k]==train[k],'OWN_TRAIN_INITIAL_REF:'+k)
    for k in features:need(plan['inputs'][k]==features[k],'GENUINE_FEATURE_REF:'+k)
    for key,value in(('parent_scientific_plan','plan'),('parent_scientific_terminal','terminal'),('parent_scientific_review','integrated_review'),('checkpoint_receipt','checkpoint_receipt')):need(plan['inputs'][key]==parent[value],'OWN_SCI_REF:'+key)
    _compatibility(plan,docs)
    task,cert,stats=contract.original.require_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    initial,terminal,prior=docs['initial_result'],docs['initial_terminal'],docs['parent_scientific_plan'];pt=docs['parent_scientific_terminal'];receipt=docs['checkpoint_receipt']
    need(task['rows']==354550 and task['fit_cutoff_ns']==contract.TRAIN_UPPER_NS and initial['complete']is True and initial['role']=='initial'
        and initial['plan']==plan['inputs']['recipe_reference']and initial['test_data_used']is False and initial['factory']['initial_only']is True
        and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'and initial['readout']['actual_device_raw_logits_and_marks_match_factory_exactly']is True
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0 and terminal['test_data_used']is False
        and terminal['plan']==initial['plan']and terminal['result']==plan['inputs']['initial_result']and terminal['claim']==initial['claim'],'OWN_INITIAL_REFERENCE_NOT_WEIGHTS')
    spec=initial['factory']['model_contract'];need(plan['metadata']['model_contract']==spec==prior['metadata']['model_contract']
        and spec['task_contract_sha256']==task['contract_sha256']and spec['target_certificate_sha256']==cert['contract_sha256']
        and spec['fit_statistics_sha256']==stats['contract_sha256']and prior['architecture']==plan['architecture']==docs['recipe_reference']['architecture']
        and prior['recipe']==plan['recipe']==docs['recipe_reference']['recipe']and prior['source_owners']==parent['original_source_owners'],'FROZEN_ORIGINAL_MODEL_TUPLE')
    need(prior['role']=='scientific'and prior['limits']['logical_batches_consumed']==prior['limits']['optimizer_updates']==3694
        and pt['status']=='COMPLETE'and type(pt['exit_code'])is int and pt['exit_code']==0 and pt['source_unchanged']is True and pt['test_data_used']is False
        and pt['plan']==receipt['plan']==parent['plan']and pt['result']==parent['result']and receipt['checkpoint']==parent['checkpoint']
        and receipt['cursor']==3694 and receipt['cursor_semantics']=='complete_consecutive_TRAIN_prefix'and receipt['selected_canonical_batches']==[]
        and set(receipt['proof'])==FULL10 and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)for v in receipt['proof'].values()),'OWN_COMPLETE_FINAL3694_METADATA')
    need(docs['feature_snapshot']['archive']==plan['inputs']['feature_archive']and len(docs['feature_snapshot']['arrays'])==27
        and docs['normalization']['contract_sha256']==spec['input_normalization_sha256']and docs['input_binding']==spec['input_binding']
        and docs['normalization']['fit_population']['issue_rows']==354550 and docs['normalization']['fit_population']['cutoff_ns']==contract.TRAIN_UPPER_NS,'FROZEN_INPUT_TRANSFORMS')
    if plan['role']=='data':
        raw=scope['raw_source'];need(plan['inputs']['raw_plan']==raw['configuration']and plan['inputs']['raw_result']==raw['report']
            and plan['inputs']['raw_tape']==raw['archive_ref_copied_without_open_or_hash'],'RAW_NATIVE_BINDINGS')
        r,p=docs['raw_result'],docs['raw_plan'];need(r['target_tape']==plan['inputs']['raw_tape']and r['plan']==plan['inputs']['raw_plan']
            and r['status']=='COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT'and r['source_unchanged']is True and r['test_data_used']is False
            and p['source_spec']['cutoff_ns']==r['source_spec']['cutoff_ns']==contract.UPPER_NS
            and r['report']['fact_period_rows']['reused_development_VAL_2026_06']==contract.REGISTERED_ROWS,'RAW_COMPLETE_PRETEST_JUNE_FACTS')
    else:
        need(plan['inputs']['checkpoint']==parent['checkpoint'],'ONLY_OWN_FINAL3694_CHECKPOINT')
        data,dt,dq=docs['eval_data_result'],docs['eval_data_terminal'],docs['eval_qualification']
        need(data['complete']is data['data_qualified']is True and data['role']=='data'and data['population_role']=='DEV_JUNE2026'
            and all(data[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends'))and data['test_data_used']is False
            and dt['status']=='COMPLETE'and dt['exit_code']==0 and dt['plan']==data['plan']==plan['inputs']['eval_data_plan']
            and dt['result']==plan['inputs']['eval_data_result']and dt['claim']==data['claim']and dt['test_data_used']is False,'COMPLETE_OWN_DEV_DATA')
        for key,out in(('eval_contract','evaluation_contract'),('eval_source_certificate','source_certificate'),('eval_certificate','target_certificate'),('eval_arrays','targets'),('eval_qualification','data_qualification')):need(plan['inputs'][key]==data['outputs'][out],'OWN_DEV_OUTPUT:'+key)
        contract.require_score_data(task,docs['eval_certificate'],stats)
        need(dq['data_qualified']is True and dq['rows']==contract.REGISTERED_ROWS and dq['population_role']=='DEV_JUNE2026'
            and dq['all_registered_June_issues_preserved']is dq['all_issue_axis_and_UNKNOWN_preserved']is True
            and dq['source_certificate']==plan['inputs']['eval_source_certificate']and dq['target_certificate']==plan['inputs']['eval_certificate']
            and dq['evaluation_contract']==plan['inputs']['eval_contract']and docs['eval_certificate']['evaluation_contract']==docs['eval_contract']
            and docs['eval_contract']['source_certificate']==docs['eval_source_certificate'],'HONEST_DEV_CHAIN')
    required=[plan['inputs'][k]for k in('feature_archive','recipe_reference','initial_result','initial_terminal','parent_scientific_plan','parent_scientific_terminal','checkpoint_receipt')]
    if plan['role']=='data':required += [plan['inputs'][k]for k in('raw_plan','raw_result','raw_tape')]
    else:required += [plan['inputs'][k]for k in('checkpoint','eval_data_plan','eval_data_result','eval_data_terminal','eval_contract','eval_source_certificate','eval_certificate','eval_arrays','eval_qualification')]
    backups=plan['existing_input_physical_backup'];need(parent['FINAL']in backups.values()and all(pair in backups.values()for pair in scope['existing_parent_physical_backups'].values()),'DECLARED_PHYSICAL_PARENTS')
    if plan['role']=='data':need(RAW_PARENT in backups.values(),'ORIGINAL_RAW_ALREADY_PRESERVED')
    _physical_backups(backups,required);return docs


def build_plan(*,role,inputs,source_owners,source_qualification,existing_input_physical_backup,source_commit=None,runtime=None):
    need(role in contract.ROLES and set(inputs)==contract.INPUTS[role],'EXACT_BUILD_INPUTS')
    initial=_read(inputs['initial_result']);prior=_read(inputs['parent_scientific_plan']);metadata={'rows':contract.REGISTERED_ROWS,'model_contract':copy.deepcopy(initial['factory']['model_contract'])}
    if role=='frozen':metadata.update(runtime=copy.deepcopy(runtime),evaluation_contract=_read(inputs['eval_contract']),target_certificate=_read(inputs['eval_certificate']))
    name=contract.NAMES[role];plan={'schema_version':SCHEMA,'name':name,'stage':name.lower(),'kind':'native_m5_first_hit_opportunity_frozen_eval','model_function':contract.MODEL_FUNCTION,
        'profile':contract.profile(role),'role':role,'max_invocations':1,'output_root':str(EVIDENCE/name),'inputs':copy.deepcopy(inputs),'architecture':copy.deepcopy(prior['architecture']),
        'recipe':copy.deepcopy(prior['recipe']),'metadata':metadata,'source_commit':source_commit or git('rev-parse','HEAD'),'source_owners':copy.deepcopy(source_owners),
        'source_owner_count':len(source_owners),'operator':{'path':str(REPO/SELF),'sha256':source_owners[SELF]},'source_qualification':copy.deepcopy(source_qualification),
        'existing_input_physical_backup':copy.deepcopy(existing_input_physical_backup),'execution':contract.execution_profile(role),'limits':contract.role_limits(role,contract.REGISTERED_ROWS),'output_names':contract.output_names(role)}
    plan.update({k:False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')});plan['physical_io']=contract.physical_io(plan);return plan


def validate_gate(policy,plan,binding,*,admitted):
    need(all(policy.get(k)is False for k in FLAGS),'ALL_GLOBAL_FLAGS_CLOSED')
    node=policy['current_work']['direction_low_adverse_work']['multi_hour_path_alignment']['first_hit_learning_task'][NODE];gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(plan['role'],{})
    need(node['scope_authorization']==SCOPE and node['source_preparation_authorized']is True and job.get('role')==plan['role']
        and job.get('stage')==plan['stage']and job.get('plan')==gate.get('plan')==binding and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'NORMATIVE_SCOPE_ROLE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('execution_authorized')is admitted
        and all(gate.get(k)is False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'EXACT_ONE_USE_GATE')
    q=_read(plan['source_qualification']);need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['operator']==plan['operator']
        and q['source_commit']==plan['source_commit']and q['scope_authorization']==SCOPE and q['source_owner_scopes'][SCHEMA]==plan['source_owners'],'SOURCE_Q')
    if admitted:
        work=policy['current_work']['direction_low_adverse_work'];need(work['active_stage']==plan['stage']and work['active_plan']==binding and work['prepared_plan']is None
            and gate.get('SOURCE_backup_verified')is True,'ACTIVE_PHYSICAL_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']+[{'path':str(REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        _physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def payload_guard(plan):
    inputs={plan['inputs'][k]['path']for k in(('feature_archive','raw_tape')if plan['role']=='data'else('feature_archive','eval_arrays','checkpoint'))}
    root=Path(plan['output_root']);outputs={str(root/n)for n in plan['output_names']if Path(n).suffix in BINARY};state={'enabled':False,'denied_attempts':0,'physical_payload_opens':{}}
    def deny(path):state['denied_attempts']+=1;raise PermissionError('FIRST_HIT_DEV_UNBOUND_OR_WRITE_PAYLOAD:'+path)
    def audit(event,args):
        if event!='open'or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        p=Path(path);stage_like=any(ext+'.'in p.name.lower()for ext in BINARY)
        if p.suffix.lower()not in BINARY and not stage_like:return
        if not state['enabled']:deny(path)
        mode=args[1]if len(args)>1 else None;flags=args[2]if len(args)>2 else 0
        if stage_like:
            m=re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})',p.name);canonical=str(root/m.group(1))if m else None
            allowed=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
            if not m or p.parent!=root or path!=str(p)or canonical not in outputs or mode is not None or type(flags)is not int or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            path=canonical
        else:
            writing=isinstance(mode,str)and any(c in mode for c in'wa+x')or isinstance(flags,int)and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if path not in inputs|outputs or writing:deny(path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(audit);return state


def _data_import_guard():
    need(not any(k=='torch'or k.startswith('torch.')for k in sys.modules),'DATA_FRESH_PROCESS_NO_TORCH')
    def audit(event,args):
        if event=='import'and args and (args[0]=='torch'or args[0].startswith(('torch.','tensorflow','jax','sklearn'))):raise PermissionError('FIRST_HIT_DEV_DATA_NO_TORCH_OR_FIT_LIBRARY')
    sys.addaudithook(audit)


def inspect(path,sha256,*,admitted):
    facts=contract.launch_facts(path,sha256);plan=contract.read_plan(path,sha256);guard=payload_guard(plan);binding={'path':str(path),'sha256':sha256}
    need(Path.cwd()==REPO and type(plan.get('source_owner_count'))is int and len(plan['source_owners'])==plan['source_owner_count'],'CURRENT_AND_SOURCE_OWNER_COUNT');_source(plan)
    if plan['role']=='data':_data_import_guard()
    docs=_documents(plan);pref=ref(POLICY);validate_gate(_read(pref),plan,binding,admitted=admitted);live=None
    if plan['role']=='frozen':
        import torch
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        need(not torch.cuda.is_initialized(),'METADATA_NO_CUDA');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    need(guard['physical_payload_opens']=={},'METADATA_NO_PAYLOAD')
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,'live_runtime':live,'payload_guard':guard,'documents':docs}


def _qualify_provider(provider,issue,source_rows,normalization,binding):
    need(provider.input_binding(normalization)==binding,'EXACT_REGISTERED_ISSUE_PROVIDER_SOURCE_JOIN')
    return _qualify_provider_windows(provider,issue,source_rows,normalization)


def _qualify_provider_windows(provider,issue,source_rows,normalization):
    """Qualify a provider whose source and normalization lineage the caller has already bound."""
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
    from gx1.contracts import entry_model_native_input_normalization_v1 as norm
    from gx1.features import htf_features as htf
    positions=np.searchsorted(provider.issue_ns,issue)
    need(len(issue)>0 and np.all(np.diff(issue)>0)and np.all(np.diff(source_rows)>0)and np.all(positions<len(provider.issue_ns))
        and np.array_equal(provider.issue_ns[positions],issue)and np.array_equal(provider.source_row[positions],source_rows),
        'EXACT_REGISTERED_ISSUE_PROVIDER_SOURCE_JOIN')
    ready=provider.readiness_report(source_rows);support=provider.support_report(source_rows)
    need(provider.input_ready[positions].all()and ready['input_not_ready']==0 and all(v==0 for v in ready['failed_conditions'].values()),'ALL_REGISTERED_ISSUES_INPUT_READY')
    need(all(all(v==r['physical_rows']for v in r['observed_counts'])for r in support['surfaces'].values()),'FULL_OBSERVED_PHYSICAL_WINDOWS')
    pos=provider._feature_positions(source_rows);cat=provider.surfaces['ctx_cat'][pos];domains=normalization['ctx_cat']
    need(all(np.isin(cat[:,i],domains['domains'][name]).all()for i,name in enumerate(domains['field_names'])),'FROZEN_CATEGORY_DOMAINS')
    causal={}
    for tf in provider.tf_tails:
        tails=provider.tf_tails[tf][positions];left=tails-features.WINDOWS[tf]+1
        need(np.all(left>=0)and np.all(provider.tf_times[tf][tails]+int(htf.MULTI_TF_SHIFT[tf].value)<=issue)
            and np.all(provider.tf_source_rows[tf][tails]-provider.tf_source_rows[tf][left]==features.WINDOWS[tf]-1),'CAUSAL_CONSECUTIVE_NATIVE_WINDOW:'+tf)
        causal[tf]={'rows':len(issue),'window':features.WINDOWS[tf],'causal_closed_tails':len(issue),'consecutive_source_windows':len(issue)}
    need(set(causal)=={'M5','M15','H1','H4','D1'},'ALL_FIVE_TIMEFRAMES')
    surfaces=[('signal',provider.surfaces['signal'],provider._feature_positions(features._window_union(source_rows,features.MODEL_NATIVE_SEQ_LEN,len(provider.issue_ns)))),('ctx_cont',provider.surfaces['ctx_cont'],pos)];domain_rows={}
    for tf in provider.tf_tails:surfaces.append(('mtf_'+tf.lower(),provider.tf_values[tf],features._window_union(provider.tf_tails[tf][positions],features.WINDOWS[tf],len(provider.tf_times[tf]))))
    for name,values,take in surfaces:
        for left in range(0,len(take),2048):norm.apply_surface_normalization(values[take[left:left+2048]],normalization['surfaces'][name])
        domain_rows[name]=len(take)
    return {'rows':len(issue),'all_registered_June_issues_preserved':True,'all_issue_axis_preserved':True,'input_ready_all':True,'readiness':ready,'support':support,'causal_windows':causal,
        'frozen_transform_domain_physical_rows':domain_rows,'category_domain_all_rows':True,'issue_ns_sha256':digest(np.ascontiguousarray(issue)),'source_rows_sha256':digest(np.ascontiguousarray(source_rows)),
        'provider_gathers_before_model':0,'model_constructed_at_qualification':False,'input_normalization_refit':False}


def _load_provider(plan,counts):
    from gx1.audit.build_native_m5_ta_feature_cache_v1 import load_snapshot
    provider=load_snapshot(plan['inputs']['feature_snapshot']);_count(counts,'context_loads');_count(counts,'feature_archive_decodes');_count(counts,'feature_arrays_decoded',27);return provider


def _load_tape(plan,docs,counts):
    from gx1.audit.native_m5_price_path_research_v1 import load_tape
    original=np.load;decoded=set();binding=plan['inputs']['raw_tape'];shapes=docs['raw_result']['report']['array_shapes']
    class Archive:
        def __init__(self,a):self.a=a;self.files=a.files
        def __enter__(self):return self
        def __exit__(self,*args):self.a.close()
        def __getitem__(self,key):
            need(key in RAW_FIELDS and key not in decoded,'EXACT_RAW_FIELD_ONCE:'+key);value=self.a[key];need(list(value.shape)==shapes[key]and not value.dtype.hasobject,'RAW_FIELD_HEADER:'+key);decoded.add(key);return value
    def checked(path,*args,**kwargs):
        need(str(path)==binding['path']and args==()and kwargs=={'allow_pickle':False},'EXACT_RAW_LOAD');archive=Archive(original(path,*args,**kwargs));need(set(archive.files)==set(shapes),'COMPLETE_RAW_INVENTORY')
        try:
            need(docs['raw_result']['report']['source_first_bar_ns']==docs['raw_plan']['source_spec']['issue_start_ns'],'FULL_NATIVE_SOURCE_ORIGIN')
            for tf in('M5','M15','H1','H4','D1'):
                row=archive['bars_'+tf+'_row'];need(row.dtype==np.int64 and row.ndim==1 and np.array_equal(row,np.arange(len(row),dtype=np.int64))and list(row.shape)==shapes['bars_'+tf+'_available_ns'],'NATIVE_BAR_ROW:'+tf)
        except BaseException:archive.a.close();raise
        return archive
    np.load=checked
    try:tape=load_tape(plan)
    finally:np.load=original
    need(decoded==RAW_FIELDS and len(decoded)==64,'EXACT_64_RAW_FIELDS');_count(counts,'raw_tape_decodes');_count(counts,'raw_arrays_decoded',64);return tape


def _publish_target_npz(root,name,arrays,counts):
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    headers=contract.original._headers(arrays);stream=io.BytesIO();np.savez_compressed(stream,**arrays);raw=stream.getvalue();stream.close()
    with np.load(io.BytesIO(raw),allow_pickle=False)as saved:
        need(set(saved.files)==set(arrays)and all(contract.original._headers({k:saved[k]})[k]==headers[k]for k in arrays),'TARGET_PREPUBLICATION_HEADERS_BYTES')
    _count(counts,'target_prepublication_validations');path=Path(root)/name;_publish_bytes(path,raw);_count(counts,'target_archive_writes');binding=ref(path);need(binding['sha256']==hashlib.sha256(raw).hexdigest(),'TARGET_PUBLISHED_SHA')
    with np.load(path,allow_pickle=False)as saved:
        need(set(saved.files)==set(arrays)and all(contract.original._headers({k:saved[k]})[k]==headers[k]for k in arrays),'TARGET_DISK_READBACK_HEADERS_BYTES')
    _count(counts,'target_archive_readbacks');return binding


def materialize(plan,root,docs,counts):
    from gx1.contracts import native_m5_horizon_path_targets_v1 as horizons
    provider=_load_provider(plan,counts);tape=_load_tape(plan,docs,counts);take=np.flatnonzero((tape.issue_ns>=contract.LOWER_NS)&(tape.issue_ns<contract.UPPER_NS));issue=np.ascontiguousarray(tape.issue_ns[take]);rows=np.ascontiguousarray(tape.source_row[take])
    need(len(issue)==docs['raw_result']['report']['fact_period_rows']['reused_development_VAL_2026_06']==contract.REGISTERED_ROWS,'ALL_REGISTERED_JUNE_MEMBERSHIP_NO_FILTER')
    qualified=_qualify_provider(provider,issue,rows,docs['normalization'],docs['input_binding']);_count(counts,'full_input_qualifications')
    gathered=horizons.gather_horizon_path(tape,issue,source_rows=rows,horizon_minutes=contract.HORIZONS,fold_upper_ns=contract.UPPER_NS);_count(counts,'source_target_projections')
    bars=tape.bars_by_timeframe['M5'];closed=np.searchsorted(bars.available_ns,issue,side='right')-1
    need(np.all(closed>=0)and np.array_equal(gathered['native_source_rows'],rows)and np.array_equal(gathered['reference_price'],tape.ohlc[take,3])
        and np.array_equal(gathered['reference_available_ns'],issue)and np.array_equal(gathered['atr_asof_available_ns'],bars.available_ns[closed])
        and np.all(gathered['atr_asof_available_ns']<=issue)and np.isfinite(gathered['atr_asof']).all()and np.all(gathered['atr_asof']>0)and gathered['scale_known'].all(),'EXACT_ISSUE_CLOSE_CLOSED_M5_ATR14_SCALE')
    source_arrays=horizons.model_arrays(gathered);source_ref=_publish_target_npz(root,'DEV_JUNE_SOURCE_TARGETS.npz',source_arrays,counts);source_cert=contract.make_source_certificate(source_arrays,source_ref);source_cert_ref=publish(root,'DEV_JUNE_SOURCE_CERTIFICATE.json',source_cert)
    evaluation=contract.metadata(task_contract=docs['task_contract'],FIT_target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'],source_certificate=source_cert,source_certificate_ref=source_cert_ref,scope={'reference':SCOPE,'value':docs['scope_authorization']})
    evaluation_ref=publish(root,'EVALUATION_CONTRACT.json',evaluation);compact,_,projection=contract.project(source_arrays=source_arrays,source_certificate=source_cert,contract=evaluation,source_ref=None);_count(counts,'compact_target_projections')
    compact_ref=_publish_target_npz(root,'DEV_JUNE_TARGETS.npz',compact,counts);cert=contract.make_target_certificate(compact,evaluation,compact_ref);cert_ref=publish(root,'DEV_JUNE_TARGET_CERTIFICATE.json',cert);projection['target_certificate_sha256']=cert['contract_sha256']
    qualification={'schema_version':contract.TARGET_SCHEMA+'_data_qualification','population_role':'DEV_JUNE2026','data_qualified':True,'rows':len(issue),'lower_ns':contract.LOWER_NS,'upper_ns':contract.UPPER_NS,'observation_cutoff_ns':contract.UPPER_NS,'frozen_TRAIN_upper_ns':contract.TRAIN_UPPER_NS,
        'source_certificate':source_cert_ref,'target_certificate':cert_ref,'evaluation_contract':evaluation_ref,'all_registered_June_issues_preserved':True,'all_issue_axis_and_UNKNOWN_preserved':True,
        'input_qualification':qualified,'projection':projection,'batch_support':cert['batch_support'],'input_normalization':plan['inputs']['normalization'],'input_binding':plan['inputs']['input_binding'],
        'input_normalization_refit':False,'new_fit_statistics_created':False,'future_target_metadata_as_model_input':False,'June_is_reused_development':True,
        'raw_anchor_and_scale':{'raw_tape':plan['inputs']['raw_tape'],'issue_close_exact':True,'M5_closed_ATR14_all_finite_positive':True,'ATR_owner':'gx1.features.technical_indicators_v1.wilder_atr','ATR_period':14,'entire_stored_closed_prefix_no_June_restart':True,'shared_all_horizons':True,'ATR_sha256':digest(gathered['atr_asof']),'ATR_available_ns_sha256':digest(gathered['atr_asof_available_ns']),'reference_price_sha256':digest(gathered['reference_price']),'all_ATR_available_at_issue':True},'TEST_rows':0}
    dq_ref=publish(root,'DATA_QUALIFICATION.json',qualification);_count(counts,'DEV_rows',len(issue))
    return {'data_qualified':True,'population_role':'DEV_JUNE2026','rows':len(issue),'outputs':{'source_targets':source_ref,'source_certificate':source_cert_ref,'evaluation_contract':evaluation_ref,'targets':compact_ref,'target_certificate':cert_ref,'data_qualification':dq_ref}}


def qualify_context(plan,docs,counts):
    from gx1.audit.native_m5_full_direction_study_v1 import decode_npz
    provider=_load_provider(plan,counts);cert=docs['eval_certificate'];arrays=decode_npz(plan['inputs']['eval_arrays'],cert['array_headers']);_count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',9)
    _,_,stats=contract.require_score_data(docs['task_contract'],cert,docs['fit_statistics'],targets=arrays)
    for array in arrays.values():array.flags.writeable=False
    proof=_qualify_provider(provider,arrays['issue_ns'],arrays['source_rows'],docs['normalization'],docs['input_binding']);_count(counts,'full_input_qualifications')
    opened=contract.original.declared_open_mask(arrays['issue_ns'],contract.HORIZONS)
    need(contract.batch_support(arrays,opened,stats['hazard_exposure_counts'],stats['event_counts'])==cert['batch_support'],'ACTUAL_DEV_BATCH_SUPPORT')
    return {'provider':provider,'normalization':docs['normalization'],'input_binding':docs['input_binding'],'target':arrays,'statistics':stats,'rows':len(arrays['issue_ns']),'declared_open':opened},proof


def _checkpoint_trajectory(docs):
    p=docs['parent_scientific_plan'];task=docs['task_contract'];factory=docs['initial_result']['factory'];flags=p['metadata']['batch_support']['any_risk_by_batch']
    return {'schema_version':p['schema_version']+'_trajectory','model_function':contract.MODEL_FUNCTION,'model_contract':p['metadata']['model_contract'],'recipe':p['recipe'],
        'schedule':{'batch_rows':96,'batches_per_pass':3694,'tail_rows':22,'logical_batches':3694,'update_flags':flags,'passes':1,'qualification_batch_order':[],'scope':'one_complete_chronological_full_TRAIN_pass'},
        'optimizer_parameter_names':factory['optimizer_parameter_names'],'runtime_compatibility':{k:p['metadata']['runtime'][k]for k in('library_versions','gpu')},'source_owners':p['source_owners'],
        'data_refs':{k:p['inputs'][k]for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')},'TRAIN_issue_ns_sha256':task['issue_ns_sha256'],'TRAIN_source_rows_sha256':task['source_rows_sha256']}


def restore_frozen(model,checkpoint,plan,docs,current_runtime):
    import torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as first
    receipt=docs['checkpoint_receipt'];trajectory=_checkpoint_trajectory(docs);proof=receipt['proof'];expected_keys={'schema_version','trajectory','producer','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
    need(type(checkpoint)is dict and set(checkpoint)==expected_keys and checkpoint['schema_version']=='gx1_native_future_state_training_checkpoint_v1'
        and checkpoint['trajectory']==trajectory and checkpoint['producer']['original_plan']==plan['inputs']['parent_scientific_plan']
        and checkpoint['position']==train.position(trajectory['schedule'],3694)and checkpoint['scheduler_state']is None and checkpoint['training']is True
        and len(checkpoint['steps'])==3694 and train.checkpoint_proof(checkpoint)==proof,'AUTHENTIC_ALL10_BEFORE_MODEL_COPY')
    train.runtime_compatible(trajectory['runtime_compatibility'],current_runtime);need(checkpoint['optimizer_parameter_names']==[n for n,_ in model.trainable_named_parameters()],'EXACT_OPTIMIZER_PARAMETER_NAMES_NO_OPTIMIZER')
    expected=model.state_dict();state=checkpoint['model_state'];need(set(state)==set(expected),'STRICT_MODEL_KEYS')
    for key,value in state.items():need(isinstance(value,torch.Tensor)and value.device.type=='cpu'and value.shape==expected[key].shape and value.dtype==expected[key].dtype and bool(torch.isfinite(value).all()),'STRICT_MODEL_HEADER:'+key)
    for key,value in model.named_buffers():
        if key in expected:need(torch.equal(state[key],value.detach().cpu()),'FROZEN_IDENTITY_BUFFER:'+key)
    rng=core.state_sha(core.training_rng());modes={k:v.training for k,v in model.named_modules()};model.load_state_dict(state,strict=True)
    need(core.state_sha(model.state_dict())==proof['model_state']and core.state_sha(core.training_rng())==rng and {k:v.training for k,v in model.named_modules()}==modes
        and first._outside(model)==receipt['outside']and train.checkpoint_proof(checkpoint)==proof,'STRICT_MODEL_ONLY_RESTORE_FULL10_RNG_MODES_OUTSIDE')
    return {'checkpoint':plan['inputs']['checkpoint'],'original_plan':plan['inputs']['parent_scientific_plan'],'cursor':3694,'full10_proof':proof,'all10_authenticated_before_copy':True,'all10_preserved_after_copy':True,'model_state_strict_restored':True,'optimizer_constructed_or_restored':False,'process_RNG_and_modes_preserved':True,'checkpoint_RNG_opaque_preserved':True,'new_cold_training_resume_claimed':False,'target_extraction_compatibility':plan['inputs']['target_extraction_compatibility']}


def _batch_components(out,ctx,take):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as first
    target=ctx['target'];stats=ctx['statistics'];end=target['risk_end_lead'][take];event=target['event_lead'][take];lead=np.arange(1,49)[None,:,None]
    exposure=(ctx['declared_open'][take,:,None]&(lead<=end[:,None,:])).sum(axis=0,dtype=np.int64);events=((event[:,None,:]>0)&(lead==event[:,None,:])).sum(axis=0,dtype=np.int64)
    need(np.all(exposure<=np.asarray(stats['hazard_exposure_counts']))and np.all(events<=np.asarray(stats['event_counts'])),'EACH_ACTUAL_DEV_BATCH_WITHIN_FROZEN_TRAIN_SUPPORT')
    return first._components(out,target,take,stats,ctx['declared_open'])


def frozen_inference(plan,root,docs,counts):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as first
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.models import native_m5_first_hit_opportunity_v1 as model_owner
    ctx,input_proof=qualify_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    model=model_owner.build_model(input_normalization=docs['normalization'],input_binding=docs['input_binding'],architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'],device=torch.device('cuda:0'));_count(counts,'model_constructions')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,'factory_state':first._state(model),'outside':first._outside(model),'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()]}
    need(factory==docs['initial_result']['factory'],'UNCHANGED_FACTORY_ROUTE_NOT_INITIAL_WEIGHT_LOAD');core.require_checkpoint_parent_stopped(docs['checkpoint_receipt']['parent_process'])
    need(ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'CHECKPOINT_BEFORE_SHA');checkpoint=torch.load(plan['inputs']['checkpoint']['path'],map_location='cpu',weights_only=True);_count(counts,'checkpoint_loads');need(ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'CHECKPOINT_AFTER_SHA')
    authenticated=restore_frozen(model,checkpoint,plan,docs,plan['metadata']['runtime']);_count(counts,'model_restores');del checkpoint
    checkpoint_ref=publish(root,'CHECKPOINT_AUTHENTICATION.json',authenticated);qualification_ref=publish(root,'INPUT_QUALIFICATION.json',input_proof)
    n=ctx['rows'];target=ctx['target'];prediction={LOGIT_KEY:np.empty((n,48,2),np.float32),MARK_KEY:np.empty((n,48,2,2),np.float32),VALID_KEY:np.empty((n,48,2),bool),'issue_ns':target['issue_ns'],'source_rows':target['source_rows']}
    total=first._score_accumulator(48);total['per_horizon_raw_mark_squared_sums']=np.zeros((48,2,2),np.float64);before,outside=first._state(model),first._outside(model)
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=first._forward(model,ctx,take,counts);packet=_batch_components(out,ctx,take)
                for key in(LOGIT_KEY,MARK_KEY,VALID_KEY):prediction[key][take]=out[key].cpu().numpy()
                for key in first._score_accumulator(48):
                    if key=='evaluation_all_null_batches':total[key]+=int(packet['all_null_batch'])
                    else:total[key]+=packet[key].detach().cpu().numpy()
                rr,ss=np.nonzero(target['event_lead'][take]>0);jj=target['event_lead'][take][rr,ss].astype(np.int64)-1
                forecast=out[MARK_KEY].detach().cpu().numpy()[rr,jj,ss].astype(np.float64);truth=target['risk_mark_atr'][take][rr,ss];np.add.at(total['per_horizon_raw_mark_squared_sums'],(jj,ss),(forecast-truth)**2)
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(first._state(model)==before and first._outside(model)==outside,'FROZEN_FORWARD_STATE_RNG_MODES_OUTSIDE')
    score=contract.score_report(total,targets=target,task_contract=docs['task_contract'],target_certificate=docs['eval_certificate'],fit_statistics=docs['fit_statistics'],initial_model_contract=docs['initial_result']['factory']['model_contract']);_count(counts,'score_calls')
    saved=old._publish_qualification_npz(root,'DEV_JUNE.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(first._state(model)==before and first._outside(model)==outside,'FROZEN_PUBLICATION_STATE_BOOKENDS');score_ref=publish(root,'DEV_JUNE_SCORE.json',score);_count(counts,'DEV_rows',n)
    return {'population_role':'DEV_JUNE2026','rows':n,'prediction':saved,'score':score_ref,'checkpoint_authentication':checkpoint_ref,'input_qualification':qualification_ref,'state_RNG_modes_outside_preserved':True,'all_raw_published_arrays_finite':True,'training_performed':False,'June_is_reused_development':True}


def run(path,sha256,*,preflight=False):
    if Path(path).name in{contract.FIRST_SIDE_NAME+'_PLAN.json',contract.PERMUTED_FIRST_SIDE_NAME+'_PLAN.json'}:return _first_side_run(path,sha256,preflight=preflight)
    need(type(_DIRECTION_FIREWALL)is dict and _DIRECTION_FIREWALL.get('denied_attempts')==0,'NAMED_FIREWALL_REQUIRED')
    bound=inspect(path,sha256,admitted=not preflight);plan=bound['plan_value'];proof=contract.require_execution(path,sha256,plan['role'],bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root=Path(bound['output_root']);root.mkdir();claim=publish(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],'role':plan['role'],'pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof});guard=bound['payload_guard'];guard['enabled']=True;counts=dict.fromkeys(plan['limits'],0)
    def timeout(_s,_f):raise TimeoutError('DEV_JUNE_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        report=(materialize if plan['role']=='data'else frozen_inference)(plan,root,bound['documents'],counts)
        need(counts==plan['limits'],'EXACT_ROLE_WORK_COUNTS');_source(plan);need(ref(POLICY)==bound['policy']and ref(path)==bound['plan']and ref(plan['source_qualification']['path'])==plan['source_qualification'],'POLICY_PLAN_Q_BOOKENDS')
        for key,value in plan['inputs'].items():need(ref(value['path'])==value,'INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']and guard['denied_attempts']==_DIRECTION_FIREWALL['denied_attempts']==0,'EXACT_PHYSICAL_IO_AND_FIREWALL')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'EXACT_OWN_OUTPUT_INVENTORY')
        result=publish(root,'RESULT.json',{'schema_version':SCHEMA+'_result','complete':True,'role':plan['role'],'plan':bound['plan'],'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,
            'execution':proof,'payload_guard':guard,'direction_io_firewall':_DIRECTION_FIREWALL,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,'source_qualification_unchanged':True,
            'scope_authorization':SCOPE,'test_data_used':False,'TRAIN_statistics_modified':False,'training_performed':False,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False};publish(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        publish(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,'counts':counts,'error_type':type(exc).__name__,'error':str(exc),'source_unchanged':None,'test_data_used':False});raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,previous)


def main():
    a=argparse.ArgumentParser(allow_abbrev=False);a.add_argument('--plan-json',type=Path,required=True);a.add_argument('--plan-sha256',required=True);a.add_argument('--preflight',action='store_true');v=a.parse_args();print(json.dumps(run(v.plan_json,v.plan_sha256,preflight=v.preflight),sort_keys=True))


# Additive first-side frozen candidate; the June002 hazard/mark owner stays intact.
def _first_side_scientific_chain(plan,docs,scope):
    candidate=contract.first_side_binding(plan)
    prior,result,terminal,receipt=(docs[k]for k in('parent_scientific_plan','parent_scientific_result','parent_scientific_terminal','checkpoint_receipt'))
    old_owners={k:v['sha256']for group in('immutable_owners','owners_before')for k,v in scope[group].items()}
    need(plan['inputs']['parent_scientific_plan']==scope['scientific_plan']==candidate['scientific_plan']
        and plan['inputs']['parent_scientific_result']==scope['scientific_result']==candidate['scientific_result']
        and plan['inputs']['checkpoint']==scope['scientific_final_checkpoint'if candidate['permuted']else'frozen_checkpoint']==candidate['checkpoint']
        and prior['role']==result['role']=='scientific'and prior['name']==candidate['scientific_name']
        and prior['model_function']==contract.FIRST_SIDE_MODEL and prior['source_owners']==old_owners,'FIRST_SIDE_OWN_SCI_PARENT')
    need(result['complete']is True and all(result[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged','one_epoch_completed'))
        and result['training_performed']is True and result['old_weights_loaded']is result['test_data_used']is False
        and result['counts']==prior['limits']and all(type(v)is int for v in result['counts'].values())
        and result['counts']['optimizer_updates']==result['counts']['logical_batches_consumed']==3694
        and result['counts']['NN_forwards']==7388 and result['counts']['checkpoint_writes']==15
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['source_unchanged']is True and terminal['test_data_used']is False
        and terminal['plan']==result['plan']==plan['inputs']['parent_scientific_plan']
        and terminal['result']==plan['inputs']['parent_scientific_result']and terminal['claim']==result['claim'],'FIRST_SIDE_COMPLETE_SCI_CHAIN')
    order=_permuted_first_side_order(plan,docs,scope)if candidate['permuted']else None
    names=contract.old_execution.training_checkpoint_names('scientific');need(set(result['checkpoints'])==set(names),'FIRST_SIDE_FULL15_CHECKPOINT_CHAIN')
    refs=[]
    for name in names:
        slot=result['checkpoints'][name];cp=_typed(slot['checkpoint']);rr=_typed(slot['receipt']);value=_read(rr)
        need(cp['path']==str(Path(plan['inputs']['checkpoint']['path']).parent/(name+'.pt'))
            and rr['path']==str(Path(cp['path']).with_name(name+'_RECEIPT.json'))and value==slot['receipt_document']
            and value['checkpoint']==cp and value['plan']==plan['inputs']['parent_scientific_plan']
            and type(value['cursor'])is int and value['cursor']==int(name[-6:])
            and value['cursor_semantics']==(contract.old_execution.BATCH_ORDER_CURSOR if candidate['permuted']else'complete_consecutive_TRAIN_prefix')and value['selected_canonical_batches']==[]
            and value['outside']==result['factory']['outside']and set(value['proof'])==FULL10
            and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)for v in value['proof'].values()),'FIRST_SIDE_FULL15_RECEIPT_METADATA')
        if candidate['permuted']:
            need(value['consumed_canonical_batches']==order[:value['cursor']],'FIRST_SIDE_DECLARED_VISIT_PREFIX')
            _permuted_first_side_receipt_proof(plan,docs,value)
        refs.append(rr)
    final=result['checkpoints']['FINAL003694']
    need(final['checkpoint']==plan['inputs']['checkpoint']and final['receipt']==plan['inputs']['checkpoint_receipt']
        and final['receipt_document']==receipt and receipt['checkpoint']==plan['inputs']['checkpoint'],'FIRST_SIDE_EXACT_FINAL_RECEIPT_AND_PT')
    return refs


def _first_side_comparison_axes(plan,docs):
    old=docs['old_first_side_result'];opref=_typed(old['plan']);op=_read(opref)
    need(opref['path']==str(EVIDENCE/'M5_FIRST_HIT_FIRST_SIDE_AUDIT_20261207_001_PLAN.json')
        and op['name']=='M5_FIRST_HIT_FIRST_SIDE_AUDIT_20261207_001'
        and old['source_unchanged']is old['policy_unchanged']is old['all_input_bookends']is True
        and old['training_performed']is old['test_data_used']is False and old['NN_forwards']==old['fits']==old['model_imports']==0,'FIRST_SIDE_OLD_RANK_REPORT_PROVENANCE')
    inputs=op['inputs']
    need(inputs['dev_targets']==plan['inputs']['eval_arrays']and inputs['dev_certificate']==plan['inputs']['eval_certificate']
        and inputs['dev_evaluation_contract']==plan['inputs']['eval_contract'],'FIRST_SIDE_OLD_SAME_JUNE_LEDGER_REFS')
    previous,report,terminal=(_read(inputs[k])for k in('dev_plan','dev_result','dev_terminal'))
    need(previous['name']==contract.NAMES['frozen']and previous['schema_version']==contract.SCHEMA
        and previous['model_function']==contract.MODEL_FUNCTION and report['complete']is True and report['role']=='frozen'
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['plan']==report['plan']==inputs['dev_plan']and terminal['result']==inputs['dev_result']
        and terminal['claim']==report['claim']and report['prediction']['arrays']==inputs['dev_prediction']
        and all(previous['inputs'][k]==plan['inputs'][k]for k in('feature_snapshot','feature_archive','normalization','input_binding')),'FIRST_SIDE_OLD_JUNE002_PREDICTION_PROVENANCE')
    expected=docs['eval_certificate']['array_headers'];headers=report['prediction']['array_headers']
    for key in('issue_ns','source_rows'):
        need(headers[key]==expected[key]and headers[key]['shape']==[6024]and headers[key]['dtype']=='<i8'
            and headers[key]['sha256']==docs['eval_contract'][key+'_sha256'],'FIRST_SIDE_OLD_CURRENT_JUNE_AXIS:'+key)
    return [opref,*[_typed(inputs[k])for k in('dev_plan','dev_result','dev_terminal')]]


def _first_side_documents(plan):
    candidate=contract.first_side_binding(plan)
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    docs={k:_read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'};scope=docs['scope_authorization']
    extra_refs=_permuted_first_side_scope(plan,docs)if candidate['permuted']else[]
    if not candidate['permuted']:
        need(scope['schema_version']=='gx1_first_side_conditional_dev_june_source_scope_v1'
            and scope['source_preparation_authorized']is True and scope['training_authorized']is scope['TEST_authorized']is False
            and scope['actual_payload_model_NN_or_evaluation_authority_granted_by_this_scope']is False
            and scope['fresh_evaluation_name']==contract.FIRST_SIDE_NAME and scope['private_numerical_kernel']==contract.FIRST_SIDE_KERNEL
            and set(plan['source_owners'])==set(scope['immutable_owners'])|set(scope['owners_before'])
            and all(plan['source_owners'][k]==v['sha256']for k,v in scope['immutable_owners'].items()),'FIRST_SIDE_SCOPED_UNCHANGED_MATH')
    task,cert,stats=targets.require_first_side_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    prior=docs['parent_scientific_plan'];initial,it=docs['initial_result'],docs['initial_terminal'];spec=initial['factory']['model_contract']
    need(spec==plan['metadata']['model_contract']==prior['metadata']['model_contract']and spec['contract_sha256']==scope['model_contract_sha256']==contract.FIRST_SIDE_MODEL_SHA
        and spec['model_function']==contract.FIRST_SIDE_MODEL and spec['task_contract_sha256']==task['contract_sha256']
        and spec['target_certificate_sha256']==cert['contract_sha256']and spec['fit_statistics_sha256']==stats['contract_sha256']
        and task['rows']==354550 and task['fit_cutoff_ns']==contract.TRAIN_UPPER_NS
        and initial['complete']is True and initial['role']=='initial'and initial['plan']==plan['inputs']['recipe_reference']
        and initial['training_performed']is initial['old_weights_loaded']is initial['test_data_used']is False
        and initial['readout']['actual_device_raw_logits_match_factory_exactly']is True
        and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'and initial['factory']['initial_only']is True
        and it['status']=='COMPLETE'and type(it['exit_code'])is int and it['exit_code']==0 and it['test_data_used']is False
        and it['plan']==initial['plan']and it['result']==plan['inputs']['initial_result']and it['claim']==initial['claim']
        and prior['recipe']==plan['recipe']==docs['recipe_reference']['recipe']and prior['architecture']==plan['architecture']==docs['recipe_reference']['architecture']
        and all(prior['inputs'][k]==plan['inputs'][k]for k in('task_contract','target_certificate','fit_statistics','recipe_reference','initial_result','initial_terminal','normalization','input_binding')),'FIRST_SIDE_OWN_FROZEN_TRAIN_INITIAL_TUPLE')
    need(docs['normalization']['contract_sha256']==spec['input_normalization_sha256']and docs['input_binding']==spec['input_binding']
        and docs['normalization']['fit_population']['issue_rows']==354550 and docs['normalization']['fit_population']['cutoff_ns']==contract.TRAIN_UPPER_NS
        and docs['feature_snapshot']['archive']==plan['inputs']['feature_archive']and len(docs['feature_snapshot']['arrays'])==27,'FIRST_SIDE_FROZEN_INPUT_TRANSFORMS')
    data,dt,dq,dp=(docs[k]for k in('eval_data_result','eval_data_terminal','eval_qualification','eval_data_plan'))
    need(data['complete']is data['data_qualified']is True and data['role']=='data'and data['population_role']=='DEV_JUNE2026'
        and all(data[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends'))and data['test_data_used']is False
        and dp['name']==contract.NAMES['data']and dp['role']=='data'and dp['schema_version']==contract.SCHEMA
        and dt['status']=='COMPLETE'and type(dt['exit_code'])is int and dt['exit_code']==0
        and dt['plan']==data['plan']==plan['inputs']['eval_data_plan']and dt['result']==plan['inputs']['eval_data_result']
        and dt['claim']==data['claim']and dt['test_data_used']is False
        and all(dp['inputs'][k]==plan['inputs'][k]for k in('feature_snapshot','feature_archive','normalization','input_binding')),'FIRST_SIDE_ORIGINAL_QUALIFIED_JUNE_DATA')
    for key,out in(('eval_contract','evaluation_contract'),('eval_source_certificate','source_certificate'),('eval_certificate','target_certificate'),('eval_arrays','targets'),('eval_qualification','data_qualification')):
        need(plan['inputs'][key]==data['outputs'][out],'FIRST_SIDE_ORIGINAL_JUNE_OUTPUT:'+key)
    # Keep the existing June ledger contract as provenance; never relabel it as TRAIN first-side metadata.
    ec=contract._require_contract(docs['eval_contract']);evaluation=contract._sealed(docs['eval_certificate'],'FIRST_SIDE_EXISTING_JUNE_CERT_SEAL')
    need(evaluation['schema_version']==contract.TARGET_SCHEMA+'_target_certificate'and evaluation['evaluation_contract']==ec
        and evaluation['source_ref']==plan['inputs']['eval_arrays']and evaluation['rows']==6024 and evaluation['horizon_minutes']==contract.HORIZONS
        and dq['data_qualified']is True and dq['rows']==6024 and dq['population_role']=='DEV_JUNE2026'
        and dq['all_registered_June_issues_preserved']is dq['all_issue_axis_and_UNKNOWN_preserved']is True
        and dq['source_certificate']==plan['inputs']['eval_source_certificate']and dq['target_certificate']==plan['inputs']['eval_certificate']
        and dq['evaluation_contract']==plan['inputs']['eval_contract']and ec['source_certificate']==docs['eval_source_certificate'],'FIRST_SIDE_HONEST_EXISTING_JUNE_LEDGER')
    contract._headers(evaluation['array_headers'],contract._target_spec(6024));contract._require_support(evaluation['batch_support'],ec)
    refs=_first_side_scientific_chain(plan,docs,scope)+_first_side_comparison_axes(plan,docs)
    required=[plan['inputs'][k]for k in('feature_archive','eval_arrays','checkpoint','recipe_reference','initial_result','initial_terminal','parent_scientific_plan','parent_scientific_result','parent_scientific_terminal','checkpoint_receipt','eval_data_plan','eval_data_result','eval_data_terminal','eval_contract','eval_source_certificate','eval_certificate','eval_qualification')]
    need(scope['scientific_FINAL_backup']in plan['existing_input_physical_backup'].values(),'FIRST_SIDE_OWN_SCI_PHYSICAL_PARENT')
    _physical_backups(plan['existing_input_physical_backup'],required)
    docs['_first_side_required_source_refs']=[candidate['kernel'],*refs,*extra_refs];return docs


def _first_side_validate_gate(policy,plan,binding,*,admitted,documents=None):
    candidate=contract.first_side_binding(plan)
    need(plan['name']==candidate['name'] and plan['schema_version']==contract.FIRST_SIDE_SCHEMA
        and plan['model_function']==contract.FIRST_SIDE_MODEL and all(policy.get(k)is False for k in FLAGS),'FIRST_SIDE_ALL_GLOBAL_FLAGS_CLOSED')
    work=policy['current_work']['direction_low_adverse_work'];parent=work['next_first_side_candidate'];node=(parent['batch_order_candidate']if candidate['permuted']else parent)['development_control']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get('frozen',{})
    need(node['scope_authorization']==candidate['scope'] and node['source_preparation_authorized']is True
        and job.get('role')=='frozen'and job.get('stage')==plan['stage']and job.get('plan')==gate.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'FIRST_SIDE_NORMATIVE_NEW_ROLE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('execution_authorized')is admitted
        and all(gate.get(k)is False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'FIRST_SIDE_EXACT_ZERO_UPDATE_ONE_USE')
    q=_read(plan['source_qualification']);need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['operator']==plan['operator']
        and q['source_commit']==plan['source_commit']and q['scope_authorization']==candidate['scope']
        and q['source_owner_scopes'][contract.FIRST_SIDE_SCHEMA]==plan['source_owners']and q['private_numerical_kernel']==candidate['kernel'],'FIRST_SIDE_SOURCE_Q')
    if admitted:
        need(work['active_stage']==plan['stage']and work['active_plan']==binding and work['prepared_plan']is None and gate.get('SOURCE_backup_verified')is True,'FIRST_SIDE_ACTIVE_PHYSICAL_SOURCE')
        docs=_first_side_documents(plan)if documents is None else documents
        required=[binding,plan['source_qualification'],plan['operator'],*[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json'],*[{'path':str(REPO/k),'sha256':v}for k,v in plan['source_owners'].items()],*docs['_first_side_required_source_refs']]
        _physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _first_side_inspect(path,sha256,*,admitted):
    facts=contract.first_side_launch_facts(path,sha256);plan=contract.read_plan(path,sha256);guard=payload_guard(plan)
    need(Path.cwd()==REPO and type(plan.get('source_owner_count'))is int and len(plan['source_owners'])==plan['source_owner_count'],'FIRST_SIDE_CURRENT_OWNER_COUNT')
    _source(plan);docs=_first_side_documents(plan);pref=ref(POLICY);_first_side_validate_gate(_read(pref),plan,{'path':str(path),'sha256':sha256},admitted=admitted,documents=docs)
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(not torch.cuda.is_initialized(),'FIRST_SIDE_METADATA_NO_CUDA');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    need(guard['physical_payload_opens']=={},'FIRST_SIDE_METADATA_NO_PAYLOAD')
    return {'plan':{'path':str(path),'sha256':sha256},'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,'live_runtime':live,'payload_guard':guard,'documents':docs}


def _first_side_kernel(plan=None):
    import importlib.util
    binding=contract.first_side_binding(plan)['kernel'];need(ref(binding['path'])==binding,'FIRST_SIDE_PINNED_PRIVATE_KERNEL')
    spec=importlib.util.spec_from_file_location('gx1_first_side_june_exact_private_kernel',binding['path']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def _first_side_run(path,sha256,*,preflight=False):
    need(type(_DIRECTION_FIREWALL)is dict and _DIRECTION_FIREWALL.get('denied_attempts')==0,'FIRST_SIDE_NAMED_FIREWALL_REQUIRED')
    bound=_first_side_inspect(path,sha256,admitted=not preflight);plan=bound['plan_value'];candidate=contract.first_side_binding(plan);proof=contract.first_side_require_execution(path,sha256,bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root=Path(bound['output_root']);root.mkdir();claim=publish(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],'role':'frozen','pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof})
    guard=bound['payload_guard'];guard['enabled']=True;counts=dict.fromkeys(plan['limits'],0)
    def timeout(_s,_f):raise TimeoutError('FIRST_SIDE_JUNE_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        report=_first_side_kernel(plan).frozen_inference(plan,root,bound['documents'],counts)
        need(counts==plan['limits'],'FIRST_SIDE_EXACT_ROLE_WORK_COUNTS');_source(plan)
        need(ref(POLICY)==bound['policy']and ref(path)==bound['plan']and ref(plan['source_qualification']['path'])==plan['source_qualification'],'FIRST_SIDE_POLICY_PLAN_Q_BOOKENDS')
        for key,value in plan['inputs'].items():need(ref(value['path'])==value,'FIRST_SIDE_INPUT_BOOKEND:'+key)
        need(ref(candidate['kernel']['path'])==candidate['kernel'] and guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts']==_DIRECTION_FIREWALL['denied_attempts']==0,'FIRST_SIDE_EXACT_IO_AND_KERNEL_BOOKEND')
        if candidate['permuted']:
            need(all(ref(v['path'])==v for v in bound['documents']['_first_side_required_source_refs']),'FIRST_SIDE_EXTRA_METADATA_SOURCE_BOOKENDS')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'FIRST_SIDE_EXACT_OUTPUT_INVENTORY')
        result=publish(root,'RESULT.json',{'schema_version':contract.FIRST_SIDE_SCHEMA+'_result','complete':True,'role':'frozen','plan':bound['plan'],'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,
            'execution':proof,'payload_guard':guard,'direction_io_firewall':_DIRECTION_FIREWALL,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,'source_qualification_unchanged':True,
            'scope_authorization':candidate['scope'],'test_data_used':False,'TRAIN_statistics_modified':False,'training_performed':False,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False};publish(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        publish(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,'counts':counts,'error_type':type(exc).__name__,'error':str(exc),'source_unchanged':None,'test_data_used':False});raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,previous)



# Explicit single dynamic70 frozen DEV. No legacy 48H dispatch is reinterpreted.
def _dynamic_dev_documents(plan):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    docs = {k: _read(v) for k, v in plan['inputs'].items() if Path(v['path']).suffix == '.json'}
    scope = docs['scope_authorization']
    need(scope['run_name'] == contract.DYNAMIC_DEV_NAME
        and scope['source_preparation_authorized'] is True
        and scope['model_contract_sha256'] == contract.DYNAMIC_DEV_MODEL_SHA
        and scope['own_INITIAL']['name'] == contract.DYNAMIC_DEV_INITIAL_NAME
        and scope['scientific']['name'] == contract.DYNAMIC_DEV_SCI_NAME
        and scope['data']['result'] == plan['inputs']['data_result'] == contract.DYNAMIC_DEV_DATA_RESULT
        and scope['schema'] == contract.DYNAMIC_DEV_SCHEMA and scope['role'] == contract.DYNAMIC_DEV_ROLE
        and scope['recipe'] == plan['recipe'] and scope['architecture'] == plan['architecture']
        and all(scope[k] is False for k in ('execution_authorized', 'training_authorized',
            'genuine_payload_reads_authorized', 'genuine_native_model_or_optimizer_work_authorized', 'TEST_authorized')), 'DYNAMIC_DEV_SOURCE_SCOPE')
    need(all(plan['source_owners'].get(k) == v for k, v in scope['immutable_math_owners'].items())
        and all(plan['inputs'][k] == v for k, v in scope['native_source'].items())
        and plan['inputs']['data_terminal'] == scope['data']['terminal'], 'DYNAMIC_DEV_SCOPED_MATH_AND_NATIVE_INPUTS')
    task, cert, stats = targets.require_joint_model_data(docs['task_contract'], docs['target_certificate'], docs['fit_statistics'])
    dt = objective.require_dynamic_transition_task(docs['dynamic_task_contract'])
    ds = objective.require_dynamic_transition_statistics(docs['dynamic_fit_statistics'],
        dynamic_task_contract=dt, base_joint_fit_statistics=stats)
    need(task['rows'] == dt['rows'] == 354550 and task['fit_cutoff_ns'] == dt['fit_cutoff_ns'] == contract.TRAIN_UPPER_NS
        and dt['issue_ns_sha256'] == task['issue_ns_sha256']
        and dt['source_rows_sha256'] == task['source_rows_sha256']
        and ds['global_TRAIN_M'] == 14925463, 'DYNAMIC_DEV_FROZEN_TRAIN_POPULATION')
    data, terminal, q, dc = (docs[k] for k in ('data_result', 'data_terminal', 'data_qualification', 'dynamic_target_certificate'))
    need(data['complete'] is data['data_qualified'] is data['model_ready'] is True
        and data['training_performed'] is data['test_data_used'] is False
        and all(data[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
        and terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int and terminal['exit_code'] == 0
        and terminal['result'] == plan['inputs']['data_result'] and terminal['plan'] == data['plan']
        and terminal['claim'] == data['claim'] and terminal['test_data_used'] is False
        and q['data_qualified'] is q['model_ready'] is q['all_issue_axis_and_UNKNOWN_preserved'] is True
        and q['input_normalization_refit'] is q['future_target_metadata_as_forward_input'] is False
        and q['prior_fit_status'] == data['prior_fit_status'] == ds['prior_fit_status']
        and dc['array_headers'] == dt['array_headers'] == q['dynamic_array_headers']
        and dc['target_contract'] == dt['target_contract']
        and dc['source_manifest'] == plan['inputs']['native_manifest'], 'DYNAMIC_DEV_AUTHENTIC_DATA2')
    for key in ('dynamic_target_certificate', 'dynamic_task_contract', 'dynamic_fit_statistics', 'data_qualification'):
        need(data['outputs'][key] == plan['inputs'][key], 'DYNAMIC_DEV_DATA_OUTPUT:'+key)
    initial, it, ip = (docs[k] for k in ('initial_result', 'initial_terminal', 'initial_plan'))
    need(ip['name'] == contract.DYNAMIC_DEV_INITIAL_NAME and ip['role'] == 'initial'
        and ip['model_function'] == contract.DYNAMIC_DEV_MODEL and initial['complete'] is True
        and initial['role'] == 'initial' and initial['plan'] == plan['inputs']['initial_plan']
        and initial['training_performed'] is initial['old_weights_loaded'] is initial['test_data_used'] is False
        and initial['factory']['initial_only'] is True
        and initial['factory']['authority'] == 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
        and initial['readout']['actual_device_70_outputs_match_factory_exactly'] is True
        and initial['readout']['state_RNG_modes_preserved'] is True
        and initial['readout']['prediction']['arrays'] == plan['inputs']['initial_prediction']
        and initial['counts']['forward_rows'] == 354550 and initial['counts']['NN_forwards'] == 3694
        and initial['counts']['optimizer_updates'] == 0 and initial['counts'] == ip['limits']
        and all(initial[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends', 'plan_unchanged', 'source_qualification_unchanged')),
        'DYNAMIC_DEV_AUTHENTIC_OWN70_INITIAL')
    _dynamic_dev_terminal(initial, it, plan['inputs']['initial_plan'], plan['inputs']['initial_result'])
    prior, result, pt, receipt = (docs[k] for k in ('parent_scientific_plan', 'parent_scientific_result', 'parent_scientific_terminal', 'checkpoint_receipt'))
    need(prior['name'] == contract.DYNAMIC_DEV_SCI_NAME and prior['role'] == 'scientific'
        and prior['model_function'] == contract.DYNAMIC_DEV_MODEL
        and result['complete'] is result['source_unchanged'] is result['policy_unchanged'] is result['all_input_bookends'] is True
        and result['role'] == 'scientific' and result['test_data_used'] is False
        and result['old_weights_loaded'] is False and result['training_performed'] is True
        and result['plan_unchanged'] is result['source_qualification_unchanged'] is True
        and prior['inputs']['scope_authorization'] == scope['training_source_scope']
        and result['factory'] == initial['factory'] and result['counts'] == prior['limits']
        and result['plan'] == plan['inputs']['parent_scientific_plan']
        and result['counts']['logical_batches_consumed'] == result['counts']['optimizer_updates'] == 3694
        and receipt['plan'] == plan['inputs']['parent_scientific_plan'] and receipt['checkpoint'] == plan['inputs']['checkpoint']
        and receipt['cursor'] == 3694 and receipt['cursor_semantics'] == 'complete_consecutive_TRAIN_prefix'
        and receipt['selected_canonical_batches'] == [] and set(receipt['proof']) == FULL10
        and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) for v in receipt['proof'].values())
        and result['checkpoints']['FINAL003694']['checkpoint'] == plan['inputs']['checkpoint']
        and result['checkpoints']['FINAL003694']['receipt'] == plan['inputs']['checkpoint_receipt']
        and result['checkpoints']['FINAL003694']['receipt_document'] == receipt, 'DYNAMIC_DEV_OWN_SCI_FULL_FINAL')
    _dynamic_dev_terminal(result, pt, plan['inputs']['parent_scientific_plan'], plan['inputs']['parent_scientific_result'])
    spec = model_owner.dynamic_transition_contract(input_normalization=docs['normalization'], input_binding=docs['input_binding'],
        architecture=plan['architecture'], task_contract=task, target_certificate=cert, fit_statistics=stats,
        dynamic_task_contract=dt, dynamic_fit_statistics=ds)
    need(spec == plan['metadata']['model_contract'] == ip['metadata']['model_contract']
        == prior['metadata']['model_contract'] == initial['factory']['model_contract']
        and spec['contract_sha256'] == contract.DYNAMIC_DEV_MODEL_SHA
        and plan['recipe'] == prior['recipe'] == ip['recipe'] == docs['recipe_reference']['recipe']
        and plan['architecture'] == prior['architecture'] == ip['architecture'] == docs['recipe_reference']['architecture'],
        'DYNAMIC_DEV_EXACT70_FACTORY_AND_SCI')
    shared = ('task_contract', 'target_certificate', 'fit_statistics', 'dynamic_task_contract',
        'dynamic_target_certificate', 'dynamic_fit_statistics', 'normalization', 'input_binding',
        'feature_snapshot', 'feature_archive', 'recipe_reference')
    need(all(ip['inputs'][k] == prior['inputs'][k] == plan['inputs'][k] for k in shared)
        and all(prior['inputs'][k] == plan['inputs'][k] for k in ('initial_plan', 'initial_result', 'initial_terminal', 'initial_prediction'))
        and docs['feature_snapshot']['archive'] == plan['inputs']['feature_archive']
        and len(docs['feature_snapshot']['arrays']) == 27
        and docs['normalization']['fit_population']['issue_rows'] == 354550
        and docs['normalization']['fit_population']['cutoff_ns'] == contract.TRAIN_UPPER_NS,
        'DYNAMIC_DEV_IMMUTABLE_TRAIN_AND_INPUTS')
    study._dynamic_raw_lineage(plan, docs)
    need(docs['raw_plan']['source_spec']['cutoff_ns'] == contract.UPPER_NS
        and docs['raw_result']['report']['fact_period_rows']['reused_development_VAL_2026_06'] == 6024,
        'DYNAMIC_DEV_ORIGINAL_ALL_JUNE_NATIVE_SOURCE')
    required = [v for k, v in plan['inputs'].items() if k != 'scope_authorization']
    _physical_backups(plan['existing_input_physical_backup'], required)
    return docs


def _dynamic_dev_terminal(result, terminal, plan_ref, result_ref):
    need(terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int and terminal['exit_code'] == 0
        and terminal['plan'] == result['plan'] == plan_ref and terminal['result'] == result_ref
        and terminal['claim'] == result['claim'] and terminal['source_unchanged'] is True
        and terminal['test_data_used'] is False, 'DYNAMIC_DEV_EXACT_COMPLETE_PARENT_TERMINAL')


def _dynamic_dev_validate_gate(policy, plan, binding, *, admitted, documents):
    need(all(policy.get(k) is False for k in FLAGS), 'DYNAMIC_DEV_GLOBAL_FLAGS_CLOSED')
    work = policy['current_work']['direction_low_adverse_work']
    node = work['dynamic_state_transition_work']['frozen_dev']; gate = policy.get(plan['stage'], {})
    job = node.get('jobs', {}).get(contract.DYNAMIC_DEV_ROLE, {})
    need(node['scope_authorization'] == plan['inputs']['scope_authorization']
        and node['source_preparation_authorized'] is True
        and node['source_qualification'] == gate.get('source_qualification') == plan['source_qualification']
        and job.get('stage') == plan['stage'] and job.get('plan') == gate.get('plan') == binding,
        'DYNAMIC_DEV_NORMATIVE_JOB')
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
        and gate.get('execution_authorized') is admitted
        and all(gate.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
            'bounded_optimizer_updates_authorized', 'TEST_authorized', 'relaunch_authorized'))
        and all(type(gate.get(k)) is int and gate[k] == v for k, v in
            {'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0,
             'remaining_invocations': int(admitted)}.items()), 'DYNAMIC_DEV_ZERO_UPDATE_ONE_USE_GATE')
    q = _read(plan['source_qualification'])
    need(q['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS' and q['operator'] == plan['operator']
        and q['source_commit'] == plan['source_commit'] and q['scope_authorization'] == plan['inputs']['scope_authorization']
        and q['source_owner_scopes'][contract.DYNAMIC_DEV_SCHEMA] == plan['source_owners'], 'DYNAMIC_DEV_SOURCE_Q')
    if admitted:
        need(work['active_stage'] == plan['stage'] and work['active_plan'] == binding
            and work['prepared_plan'] is None and gate.get('SOURCE_backup_verified') is True, 'DYNAMIC_DEV_ACTIVE_SOURCE')
        required = [binding, plan['source_qualification'], plan['operator'],
            *[v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'],
            *[{'path': str(REPO/k), 'sha256': v} for k, v in plan['source_owners'].items()]]
        _physical_backups({'SOURCE': gate['SOURCE_backup']}, required)


def dynamic_dev_inspect(path, sha256, *, admitted):
    facts = contract.dynamic_dev_launch_facts(path, sha256); plan = contract.read_plan(path, sha256)
    guard = _dynamic_dev_payload_guard(plan)
    need(Path.cwd() == REPO, 'DYNAMIC_DEV_CURRENT'); _source(plan)
    docs = _dynamic_dev_documents(plan); pref = ref(POLICY)
    _dynamic_dev_validate_gate(_read(pref), plan, {'path': str(path), 'sha256': sha256}, admitted=admitted, documents=docs)
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(not torch.cuda.is_initialized(), 'DYNAMIC_DEV_METADATA_NO_CUDA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(plan['metadata']['runtime'], live)
    need(guard['physical_payload_opens'] == {}, 'DYNAMIC_DEV_METADATA_NO_PAYLOAD')
    return {'plan': {'path': str(path), 'sha256': sha256}, 'plan_value': plan, 'policy': pref,
        'output_root': facts['output_root'], 'preflight': not admitted, 'live_runtime': live,
        'payload_guard': guard, 'documents': docs}


def _dynamic_dev_payload_guard(plan):
    inputs = {v['path'] for v in plan['inputs'].values() if Path(v['path']).suffix in BINARY}
    root = Path(plan['output_root']); outputs = {str(root/n) for n in plan['output_names'] if Path(n).suffix in BINARY}
    state = {'enabled': False, 'denied_attempts': 0, 'physical_payload_opens': {}}
    def deny(path):
        state['denied_attempts'] += 1
        raise PermissionError('DYNAMIC_DEV_UNBOUND_OR_WRITE_PAYLOAD:'+path)
    def audit(event, args):
        if event != 'open' or not args or isinstance(args[0], int): return
        try: path = os.fsdecode(os.fspath(args[0]))
        except TypeError: return
        p = Path(path); staging = any(ext+'.' in p.name.lower() for ext in BINARY)
        if p.suffix.lower() not in BINARY and not staging: return
        if not state['enabled']: deny(path)
        mode = args[1] if len(args) > 1 else None; flags = args[2] if len(args) > 2 else 0
        if staging:
            m = re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})', p.name)
            canonical = str(root/m.group(1)) if m else None
            allowed = os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0)|getattr(os, 'O_BINARY', 0)
            if not m or p.parent != root or path != str(p) or canonical not in outputs or mode is not None or type(flags) is not int or flags not in (allowed, allowed|getattr(os, 'O_CLOEXEC', 0)): deny(path)
            path = canonical
        else:
            writing = isinstance(mode, str) and any(c in mode for c in 'wa+x') or isinstance(flags, int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if path not in inputs|outputs or writing: deny(path)
        state['physical_payload_opens'][path] = state['physical_payload_opens'].get(path, 0)+1
    sys.addaudithook(audit)
    return state


def dynamic_dev_initial_reference(arrays, *, task, dynamic_task, statistics, dynamic_statistics, rows):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    keys = ('issue_ns', 'source_rows')+study.JOINT_OUTPUT_KEYS+study.DYNAMIC_KEYS
    need(type(arrays) is dict and set(arrays) == set(keys) and type(rows) is int and rows > 0, 'DYNAMIC_DEV_INITIAL11_KEYS')
    n = task['rows']
    for key in ('issue_ns', 'source_rows'):
        a = arrays[key]
        need(a.dtype == np.int64 and a.shape == (n,) and np.all(np.diff(a) > 0)
            and digest(a) == task[key+'_sha256'] == dynamic_task[key+'_sha256'], 'DYNAMIC_DEV_INITIAL_TRAIN_AXIS:'+key)
    need(np.all(arrays['issue_ns'] >= task['lower_ns']) and np.all(arrays['issue_ns'] < task['fit_cutoff_ns']), 'DYNAMIC_DEV_INITIAL_TRAIN_ONLY')
    measured = {}; expected = {k: np.asarray(statistics['state_factory_logits_float32'][name], np.float32)
        for k, name in zip(study.JOINT_OUTPUT_KEYS[:3], ('A', 'C', 'S'))}
    expected['joint_path_mean_atr'] = np.asarray(statistics['factory_decoded_mean_atr_float32'], np.float32)
    expected['joint_path_prediction_valid'] = np.ones((5, 7), bool)
    expected.update({k: np.asarray(dynamic_statistics['factory_logits_float32'][k], np.float32) for k in study.DYNAMIC_KEYS})
    for key in study.JOINT_OUTPUT_KEYS+study.DYNAMIC_KEYS:
        a = arrays[key]; shape = expected[key].shape
        need(a.dtype == expected[key].dtype and a.shape == (n,)+shape
            and (a.dtype == bool or np.isfinite(a).all())
            and np.array_equal(a, np.broadcast_to(expected[key], a.shape)), 'DYNAMIC_DEV_INITIAL_ACTUAL_F32_CONSTANT:'+key)
        value = a[0].copy(); value.flags.writeable = False
        measured[key] = np.broadcast_to(value, (rows,)+shape)
    return measured, {'TRAIN_rows': n, 'DEV_rows': rows, 'actual_archive_arrays': 11,
        'TRAIN_issue_ns_sha256': digest(arrays['issue_ns']), 'TRAIN_source_rows_sha256': digest(arrays['source_rows']),
        'actual_F32_constants_sha256': {k: digest(arrays[k][0]) for k in expected},
        'reference_origin': 'authenticated_own_INITIAL_actual_device_F32_values_broadcast_to_DEV',
        'all_original_TRAIN_rows_and_constants_verified': True,
        'CPU_reconstruction_used_as_REFERENCE': False, 'trained_model_used_as_REFERENCE': False}


def dynamic_dev_legacy_projection(state, raw, issue, source_rows):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    n = len(issue); need(np.array_equal(state['issue_ns'], issue)
        and np.array_equal(raw['issue_ns'], issue) and np.array_equal(raw['source_row'], source_rows), 'DYNAMIC_DEV_LEGACY_AXES')
    need(np.array_equal(raw['horizon_minutes'], np.asarray(targets.JOINT_HORIZONS, np.int64))
        and np.array_equal(raw['endpoint_ns'], issue[:, None]+np.asarray(targets.JOINT_HORIZONS, np.int64)*60_000_000_000),
        'DYNAMIC_DEV_RAW35_FIXED_CLOCK')
    values, masks = [], []
    for coordinate in targets._joint_coordinates():
        at = (slice(None), *coordinate['index']); j = coordinate['index'][0]
        value = raw[coordinate['field']][at]
        known = (raw['terminal_observed'] if coordinate['field'] == 'terminal_move_atr' else raw['path_observed'])[:, j]&raw['scale_known'][:, j]
        need(np.all(~known | (raw['endpoint_ns'][:, j] < contract.UPPER_NS)) and np.isfinite(value[known]).all(), 'DYNAMIC_DEV_RAW35_STRICT_MATURITY')
        values.append(np.where(known, value, np.nan)); masks.append(known)
    y = np.stack(values, axis=1).reshape(n, 5, 7).astype(np.float64)
    mask = np.stack(masks, axis=1).reshape(n, 5, 7)
    truth = {k: state[k] for k in contract.DYNAMIC_DEV_STATE_KEYS}
    return {'issue_ns': issue, 'source_rows': source_rows, 'target_atr': y, 'target_mask': mask,
        'target_available_ns': np.where(mask, raw['endpoint_ns'][:, :, None], -1), 'state_truth': truth}


def _dynamic_dev_context(plan, docs, counts, root):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    provider = _load_provider(plan, counts); tape = _load_tape(plan, docs, counts)
    tape = study._dynamic_train_prefix(tape, contract.UPPER_NS)
    take = np.flatnonzero((tape.issue_ns >= contract.LOWER_NS)&(tape.issue_ns < contract.UPPER_NS))
    issue = np.ascontiguousarray(tape.issue_ns[take]); source_rows = np.ascontiguousarray(tape.source_row[take])
    need(len(issue) == contract.REGISTERED_ROWS and tape.issue_ns[0] < contract.LOWER_NS, 'DYNAMIC_DEV_ALL6024_WHOLE_HISTORY')
    qualification = _qualify_provider(provider, issue, source_rows, docs['normalization'], docs['input_binding'])
    _count(counts, 'full_input_qualifications')
    closure = docs['dynamic_task_contract']['target_contract']['closure_contract']
    state_tape = target.build_dynamic_transition_tape(tape, source_closure_contract=closure, max_rows=len(tape.issue_ns))
    _count(counts, 'dynamic_tape_builds')
    gathered = target.gather_dynamic_transition(tape, state_tape, issue, fold_upper_ns=contract.UPPER_NS)
    dynamic = {k: gathered[k] for k in objective._DYNAMIC_ARRAY_DTYPES}; _count(counts, 'dynamic_target_gathers')
    need(np.array_equal(dynamic['source_rows'], source_rows), 'DYNAMIC_DEV_DYNAMIC_SOURCE_ROW_JOIN')
    state = tape.gather_fully_future_state(issue, fold_upper_ns=contract.UPPER_NS, source_closure_contract=closure)
    _count(counts, 'legacy_state_gathers')
    raw = tape.gather_issue_path(issue, fold_upper_ns=contract.UPPER_NS, fit_levels=None); _count(counts, 'raw35_gathers')
    legacy = dynamic_dev_legacy_projection(state, raw, issue, source_rows)
    objective._joint_state_path_masks(legacy['state_truth'], rows=len(issue), fold_upper_ns=contract.UPPER_NS,
        observation_contracts=docs['task_contract']['observation_contracts'], observation_role='DEV')
    arrays = {**dynamic, **{'state__'+k: v for k, v in legacy['state_truth'].items()},
        **{k: legacy[k] for k in ('target_atr', 'target_mask', 'target_available_ns')}}
    need(len(arrays) == 40, 'DYNAMIC_DEV_EXACT40_TARGET_ARRAYS')
    target_ref = _publish_target_npz(root, 'DEV_JUNE_TARGETS.npz', arrays, counts)
    certificate = contract._seal({'schema_version': contract.DYNAMIC_DEV_SCHEMA+'_targets',
        'population_role': 'DEV_JUNE2026', 'rows': len(issue), 'lower_ns': contract.LOWER_NS,
        'observation_cutoff_ns': contract.UPPER_NS, 'target_arrays': target_ref,
        'array_headers': contract.original._headers(arrays), 'dynamic_target_contract': gathered['dynamic_transition_contract'],
        'legacy_state_observation_contract': docs['task_contract']['observation_contracts']['DEV'],
        'legacy_continuous_target_names': docs['task_contract']['target_names'],
        'source_manifest': plan['inputs']['native_manifest'], 'raw_tape': plan['inputs']['raw_tape'],
        'whole_stored_pre_July_FSM_history': True, 'FSM_restart_at_June': False,
        'all_registered_June_issues_preserved': True, 'UNKNOWN_preserved': True,
        'TRAIN_statistics_modified': False, 'future_target_metadata_as_model_input': False, 'TEST_rows': 0})
    cert_ref = publish(root, 'DEV_JUNE_TARGET_CERTIFICATE.json', certificate)
    for a in arrays.values(): a.flags.writeable = False
    return {'provider': provider, 'normalization': docs['normalization'], 'input_binding': docs['input_binding'],
        'target': legacy, 'dynamic_truth': dynamic, 'rows': len(issue)}, {
        'input_qualification': qualification, 'target_arrays': target_ref, 'target_certificate': cert_ref}


def _dynamic_dev_restore(model, checkpoint, plan, docs):
    import torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    prior, result, receipt = (docs[k] for k in ('parent_scientific_plan', 'parent_scientific_result', 'checkpoint_receipt'))
    trajectory = study._dynamic_training_trajectory(prior, [n for n, _ in model.trainable_named_parameters()])
    need(result['trajectory'] == trajectory, 'DYNAMIC_DEV_CANONICAL_SCI_TRAJECTORY')
    keys = {'schema_version', 'trajectory', 'producer', 'position', 'model_state', 'optimizer_state',
        'scheduler_state', 'rng_state', 'training', 'optimizer_parameter_names', 'steps', 'scores'}
    need(type(checkpoint) is dict and set(checkpoint) == keys
        and checkpoint['schema_version'] == 'gx1_native_future_state_training_checkpoint_v1'
        and checkpoint['trajectory'] == trajectory and checkpoint['producer']['original_plan'] == plan['inputs']['parent_scientific_plan']
        and checkpoint['position'] == train.position(trajectory['schedule'], 3694)
        and checkpoint['steps'] == result['steps'] and len(checkpoint['steps']) == 3694
        and checkpoint['scores'] == {'INITIAL': plan['inputs']['initial_result']}
        and checkpoint['scheduler_state'] is None and checkpoint['training'] is True
        and train.checkpoint_proof(checkpoint) == receipt['proof'], 'DYNAMIC_DEV_AUTHENTIC_FULL10_BEFORE_COPY')
    schedule = trajectory['schedule']
    need(all(type(record) is dict and type(record.get('logical_index')) is int
        and record['logical_index'] == i and type(record.get('canonical_batch')) is int
        and record['canonical_batch'] == i and type(record.get('rows')) is int
        and record['rows'] == (schedule['tail_rows'] if i == schedule['batches_per_pass']-1 else schedule['batch_rows'])
        and record.get('optimizer_update_applied') is schedule['update_flags'][i]
        for i, record in enumerate(checkpoint['steps'])), 'DYNAMIC_DEV_EXACT_CHRONOLOGICAL_SCI_STEP_RECORDS')
    # This is the DEV launch runtime, not a newly sampled or checkpoint runtime.
    train.runtime_compatible(trajectory['runtime_compatibility'], plan['metadata']['runtime'])
    need(checkpoint['optimizer_parameter_names'] == [n for n, _ in model.trainable_named_parameters()]
        == trajectory['optimizer_parameter_names'], 'DYNAMIC_DEV_PARAMETER_NAMES_NO_OPTIMIZER')
    expected = model.state_dict(); state = checkpoint['model_state']
    need(set(state) == set(expected), 'DYNAMIC_DEV_STRICT70_STATE_KEYS')
    for key, value in state.items():
        need(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
            and value.shape == expected[key].shape and value.dtype == expected[key].dtype
            and bool(torch.isfinite(value).all()), 'DYNAMIC_DEV_STRICT70_HEADER:'+key)
    for key, value in model.named_buffers():
        need(torch.equal(state[key], value.detach().cpu()), 'DYNAMIC_DEV_IMMUTABLE_IDENTITY:'+key)
    rng = core.state_sha(core.training_rng()); modes = {k: v.training for k, v in model.named_modules()}
    model.load_state_dict(state, strict=True)
    need(core.state_sha(model.state_dict()) == receipt['proof']['model_state']
        and core.state_sha(core.training_rng()) == rng and {k: v.training for k, v in model.named_modules()} == modes
        and study._outside(model) == receipt['outside'] and train.checkpoint_proof(checkpoint) == receipt['proof'],
        'DYNAMIC_DEV_MODEL_ONLY_FULL10_RNG_MODES_OUTSIDE')
    return {'checkpoint': plan['inputs']['checkpoint'], 'original_plan': plan['inputs']['parent_scientific_plan'],
        'cursor': 3694, 'full10_proof': receipt['proof'], 'all10_authenticated_before_copy': True,
        'all10_preserved_after_copy': True, 'model_state_strict_restored': True,
        'optimizer_constructed_or_restored': False, 'checkpoint_RNG_restored': False,
        'process_RNG_and_modes_preserved': True, 'current_runtime_bound_to_DEV_plan': True,
        'new_cold_training_resume_claimed': False}


def dynamic_dev_parent_acceptance(references):
    def compare(a, b, strict):
        return None if a is None or b is None else (a < b if strict else a <= b)
    checks = {}; current = references['model_F32']
    for tf, panel in current['per_tf'].items():
        for reference in ('own_INITIAL_F32', 'frozen_TRAIN_F64'):
            other = references[reference]['per_tf'][tf]; prefix = tf+'/'+reference+'/'
            for key, value, baseline in (
                ('coarsened_NLL', panel['coarsened_state_NLL'], other['coarsened_state_NLL']),
                ('geometry4_Brier', panel['geometry4']['Brier_mean'], other['geometry4']['Brier_mean']),
                ('mean7_normalized_MSE', panel['equal_mean_of_seven_normalized_MSE'], other['equal_mean_of_seven_normalized_MSE'])):
                checks[prefix+key] = compare(value, baseline, True)
            for key in ('A', 'C', 'S'):
                for metric in ('log_loss_mean', 'Brier_mean'):
                    checks[prefix+key+'/'+metric] = compare(panel['binary'][key][metric], other['binary'][key][metric], False)
            for key in panel['geometry4']['per_class']:
                for metric in ('log_loss_mean', 'Brier_mean'):
                    checks[prefix+'class/'+key+'/'+metric] = compare(panel['geometry4']['per_class'][key][metric], other['geometry4']['per_class'][key][metric], False)
            for j, cell in enumerate(panel['continuous']):
                checks[prefix+'coordinate'+str(j)] = compare(cell['normalized_MSE'], other['continuous'][j]['normalized_MSE'], False)
    for key in ('A', 'C', 'S'):
        auc = current['per_tf']['M5']['binary'][key]['AUC']
        checks['M5/'+key+'/AUC_above_half'] = None if auc is None else auc > .5
    status = 'FAIL' if any(v is False for v in checks.values()) else 'UNKNOWN_NOT_QUALIFIED' if any(v is None for v in checks.values()) else 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
    return {'status': status, 'checks': checks, 'rule_source': 'docs/NATIVE_LEARNING.md_joint50_frozen_DEV',
        'threshold_or_checkpoint_selection': False, 'economic_edge_proven': False}


def _dynamic_dev_scores(prediction, initial, ctx, docs):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    n = ctx['rows']; stats, ds = docs['fit_statistics'], docs['dynamic_fit_statistics']
    frozen = {}
    for key, name in zip(study.JOINT_OUTPUT_KEYS[:3], ('A', 'C', 'S')):
        p = np.asarray(stats['state_probability_float64'][name], np.float64)
        frozen[key] = np.broadcast_to(np.log(p)-np.log1p(-p), (n, 5))
    frozen['joint_path_mean_atr'] = np.broadcast_to(np.asarray(stats['fit_mean_atr_float64'], np.float64), (n, 5, 7))
    frozen['joint_path_prediction_valid'] = np.ones((n, 5, 7), bool)
    panels = {}
    for name, arrays in (('model_F32', prediction), ('own_INITIAL_F32', initial), ('frozen_TRAIN_F64', frozen)):
        panels[name] = objective.joint_state_path_score_sums(
            model_output={k: torch.from_numpy(np.array(arrays[k], copy=True)) for k in study.JOINT_OUTPUT_KEYS},
            truth=ctx['target']['state_truth'], target_atr=ctx['target']['target_atr'],
            target_known=ctx['target']['target_mask'], fold_upper_ns=contract.UPPER_NS,
            observation_contracts=docs['task_contract']['observation_contracts'], observation_role='DEV',
            fit_rms_atr=stats['fit_rms_atr_float64'], train_prior_probability=stats['state_probability_float64'])
    dynamic_prior = {}
    for key in study.DYNAMIC_KEYS:
        p = np.asarray(ds['prior_probability_float64'][key], np.float64)
        dynamic_prior[key] = np.broadcast_to(np.log(p)-np.log1p(-p), (n, 5))
    dynamic = evidence.dynamic_transition_score_sums(model_output={k: prediction[k] for k in study.DYNAMIC_KEYS},
        truth=ctx['dynamic_truth'], reference_outputs={'own_INITIAL_F32': {k: initial[k] for k in study.DYNAMIC_KEYS},
            'frozen_TRAIN_F64': dynamic_prior}, fold_upper_ns=contract.UPPER_NS,
        target_contract=docs['dynamic_task_contract']['target_contract'], train_support_status=ds['prior_fit_status'])
    parent_acceptance = dynamic_dev_parent_acceptance(panels); acceptance = evidence.dynamic_transition_acceptance(dynamic)
    return {'schema_version': contract.DYNAMIC_DEV_SCHEMA+'_score', 'population_role': 'DEV_JUNE2026',
        'rows': n, 'issue_ns_sha256': digest(ctx['target']['issue_ns']), 'source_rows_sha256': digest(ctx['target']['source_rows']),
        'base_joint50': {'references': panels, 'acceptance': parent_acceptance},
        'dynamic_metrics': dynamic, 'dynamic_acceptance': acceptance,
        'full_requested_scope_qualified': parent_acceptance['status'] == 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
            and acceptance['full_requested_scope_qualified'] is True,
        'June_is_reused_development': True, 'TRAIN_statistics_modified': False,
        'threshold_or_checkpoint_selection': False, 'economic_edge_proven': False, 'trading_authority': False}


def _dynamic_dev_inference(plan, root, docs, counts):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    ctx, data = _dynamic_dev_context(plan, docs, counts, root)
    actual = old.decode_npz(plan['inputs']['initial_prediction'], docs['initial_result']['readout']['prediction']['array_headers'])
    _count(counts, 'initial_prediction_archive_decodes'); _count(counts, 'initial_prediction_arrays_decoded', 11)
    initial, initial_proof = dynamic_dev_initial_reference(actual, task=docs['task_contract'],
        dynamic_task=docs['dynamic_task_contract'], statistics=docs['fit_statistics'],
        dynamic_statistics=docs['dynamic_fit_statistics'], rows=ctx['rows'])
    initial_ref = publish(root, 'INITIAL_REFERENCE_AUTHENTICATION.json', {
        **initial_proof, 'initial_plan': plan['inputs']['initial_plan'], 'initial_result': plan['inputs']['initial_result'],
        'initial_prediction': plan['inputs']['initial_prediction']}); del actual
    core.future_cuda_seed_and_runtime(plan)
    model = model_owner.build_dynamic_transition_model(input_normalization=docs['normalization'],
        input_binding=docs['input_binding'], architecture=plan['architecture'], task_contract=docs['task_contract'],
        target_certificate=docs['target_certificate'], fit_statistics=docs['fit_statistics'],
        dynamic_task_contract=docs['dynamic_task_contract'], dynamic_fit_statistics=docs['dynamic_fit_statistics'], device=torch.device('cuda:0'))
    _count(counts, 'model_constructions')
    need(model.research_objective == plan['metadata']['model_contract'], 'DYNAMIC_DEV_FRESH_MODEL_CONTRACT')
    core.require_checkpoint_parent_stopped(docs['checkpoint_receipt']['parent_process'])
    need(ref(plan['inputs']['checkpoint']['path']) == plan['inputs']['checkpoint'], 'DYNAMIC_DEV_CHECKPOINT_BEFORE_SHA')
    checkpoint = torch.load(plan['inputs']['checkpoint']['path'], map_location='cpu', weights_only=True)
    _count(counts, 'checkpoint_loads')
    need(ref(plan['inputs']['checkpoint']['path']) == plan['inputs']['checkpoint'], 'DYNAMIC_DEV_CHECKPOINT_AFTER_SHA')
    authenticated = _dynamic_dev_restore(model, checkpoint, plan, docs); _count(counts, 'model_restores'); del checkpoint
    checkpoint_ref = publish(root, 'CHECKPOINT_AUTHENTICATION.json', authenticated)
    qualification_ref = publish(root, 'INPUT_QUALIFICATION.json', data['input_qualification'])
    n = ctx['rows']; before, outside = study._state(model), study._outside(model)
    prediction = {'issue_ns': ctx['target']['issue_ns'], 'source_rows': ctx['target']['source_rows'],
        **{k: np.empty((n, 5), np.float32) for k in study.JOINT_OUTPUT_KEYS[:3]+study.DYNAMIC_KEYS},
        'joint_path_mean_atr': np.empty((n, 5, 7), np.float32), 'joint_path_prediction_valid': np.empty((n, 5, 7), bool)}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0, n, 96):
                take = np.arange(left, min(left+96, n), dtype=np.int64); out = study._forward(model, ctx, take, counts)
                for key in study.JOINT_OUTPUT_KEYS+study.DYNAMIC_KEYS: prediction[key][take] = out[key].cpu().numpy()
    finally:
        for key, module in model.named_modules(): module.training = before['modes'][key]
    need(study._state(model) == before and study._outside(model) == outside, 'DYNAMIC_DEV_FROZEN_STATE_RNG_MODES')
    scores = _dynamic_dev_scores(prediction, initial, ctx, docs); _count(counts, 'score_calls', 4)
    saved = old._publish_qualification_npz(root, 'DEV_JUNE.npz', prediction)
    for key in ('prediction_archive_writes', 'prediction_archive_readbacks', 'prediction_prepublication_validations'): _count(counts, key)
    need(study._state(model) == before and study._outside(model) == outside, 'DYNAMIC_DEV_PUBLICATION_BOOKEND')
    score_ref = publish(root, 'DEV_JUNE_SCORE.json', scores); _count(counts, 'DEV_rows', n)
    return {'population_role': 'DEV_JUNE2026', 'rows': n, 'prediction': saved, 'score': score_ref,
        **data, 'checkpoint_authentication': checkpoint_ref, 'input_qualification': qualification_ref,
        'initial_reference_authentication': initial_ref, 'state_RNG_modes_outside_preserved': True,
        'training_performed': False, 'June_is_reused_development': True,
        'full_requested_scope_qualified': scores['full_requested_scope_qualified']}


def dynamic_dev_run(path, sha256, *, preflight=False):
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get('denied_attempts') == 0, 'DYNAMIC_DEV_NAMED_FIREWALL')
    bound = dynamic_dev_inspect(path, sha256, admitted=not preflight); plan = bound['plan_value']
    proof = contract.dynamic_dev_require_execution(path, sha256, bound_metadata=bound)
    if preflight: return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL', 'plan': bound['plan'], 'execution': proof}
    root = Path(bound['output_root']); root.mkdir()
    claim = publish(root, 'CLAIM.json', {'plan': bound['plan'], 'policy': bound['policy'], 'role': contract.DYNAMIC_DEV_ROLE,
        'pid': os.getpid(), 'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': proof})
    counts = dict.fromkeys(plan['limits'], 0); guard = bound['payload_guard']; guard['enabled'] = True
    def timeout(_s, _f): raise TimeoutError('DYNAMIC_DEV_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); started = time.monotonic()
    try:
        report = _dynamic_dev_inference(plan, root, bound['documents'], counts)
        need(counts == plan['limits'], 'DYNAMIC_DEV_EXACT_WORK_COUNTS'); _source(plan)
        need(ref(POLICY) == bound['policy'] and ref(path) == bound['plan']
            and ref(plan['source_qualification']['path']) == plan['source_qualification'], 'DYNAMIC_DEV_POLICY_PLAN_Q_BOOKENDS')
        for key, value in plan['inputs'].items(): need(ref(value['path']) == value, 'DYNAMIC_DEV_INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens'] == plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts'] == _DIRECTION_FIREWALL['denied_attempts'] == 0, 'DYNAMIC_DEV_EXACT_IO_FIREWALL')
        need({p.name for p in root.iterdir()} == set(plan['output_names'])-{'RESULT.json', 'TERMINAL.json'}, 'DYNAMIC_DEV_OUTPUT_INVENTORY')
        result = publish(root, 'RESULT.json', {'schema_version': contract.DYNAMIC_DEV_SCHEMA+'_result',
            'complete': True, 'role': contract.DYNAMIC_DEV_ROLE, 'plan': bound['plan'], 'claim': claim, **report,
            'counts': counts, 'elapsed_seconds': time.monotonic()-started, 'execution': proof,
            'payload_guard': guard, 'direction_io_firewall': _DIRECTION_FIREWALL,
            'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'plan_unchanged': True, 'source_qualification_unchanged': True,
            'scope_authorization': plan['inputs']['scope_authorization'], 'test_data_used': False,
            'TRAIN_statistics_modified': False, 'training_performed': False,
            'generalization_proven': False, 'economic_edge_proven': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': bound['plan'], 'claim': claim,
            'result': result, 'source_unchanged': True, 'test_data_used': False}
        publish(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        publish(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1, 'plan': bound['plan'],
            'claim': claim, 'counts': counts, 'error_type': type(exc).__name__, 'error': str(exc),
            'source_unchanged': None, 'test_data_used': False})
        raise
    finally:
        guard['enabled'] = False; signal.alarm(0); signal.signal(signal.SIGALRM, previous)


_dynamic_dev_legacy_run = run
_dynamic_dev_legacy_inspect = inspect


def run(path, sha256, *, preflight=False):
    if Path(path).name == contract.DYNAMIC_DEV_NAME+'_PLAN.json':
        return dynamic_dev_run(path, sha256, preflight=preflight)
    return _dynamic_dev_legacy_run(path, sha256, preflight=preflight)


def inspect(path, sha256, *, admitted):
    if Path(path).name == contract.DYNAMIC_DEV_NAME+'_PLAN.json':
        return dynamic_dev_inspect(path, sha256, admitted=admitted)
    return _dynamic_dev_legacy_inspect(path, sha256, admitted=admitted)


# Own frozen chronological direction-path consumer; legacy implementations above stay unchanged.
def _direction_path_dev_documents(plan):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    docs = {k: _read(v) for k, v in plan['inputs'].items() if Path(v['path']).suffix == '.json'}
    scope = docs['scope_authorization']
    need(scope['run_name'] == contract.DIRECTION_PATH_DEV_NAME
        and scope['source_preparation_authorized'] is True
        and scope['model_contract_sha256'] == contract.DIRECTION_PATH_DEV_MODEL_SHA
        and scope['own_INITIAL']['name'] == contract.DIRECTION_PATH_DEV_INITIAL_NAME
        and scope['scientific']['name'] == contract.DIRECTION_PATH_DEV_SCI_NAME
        and scope['data']['result'] == plan['inputs']['data_result'] == contract.DIRECTION_PATH_DEV_DATA_RESULT
        and scope['schema'] == contract.DIRECTION_PATH_DEV_SCHEMA and scope['role'] == contract.DIRECTION_PATH_DEV_ROLE
        and scope['recipe'] == plan['recipe'] and scope['architecture'] == plan['architecture']
        and all(scope[k] is False for k in ('execution_authorized', 'training_authorized',
            'genuine_payload_reads_authorized', 'genuine_native_model_or_optimizer_work_authorized', 'TEST_authorized')), 'DIRECTION_PATH_DEV_SOURCE_SCOPE')
    need(all(plan['source_owners'].get(k) == v for k, v in scope['immutable_math_owners'].items())
        and all(plan['inputs'][k] == v for k, v in scope['native_source'].items())
        and all(plan['inputs'][k] == scope['direction_path_data_outputs'][k] for k in ('direction_path_task_contract','direction_path_target_certificate','direction_path_fit_statistics','data_qualification'))
        and plan['inputs']['data_terminal'] == scope['data']['terminal'], 'DIRECTION_PATH_DEV_SCOPED_MATH_AND_NATIVE_INPUTS')
    task, cert, stats = targets.require_joint_model_data(docs['task_contract'], docs['target_certificate'], docs['fit_statistics'])
    dt = objective.require_direction_path_task(docs['direction_path_task_contract'])
    ds = objective.require_direction_path_statistics(docs['direction_path_fit_statistics'],
        direction_path_task_contract=dt, base_joint_fit_statistics=stats)
    need(task['rows'] == dt['rows'] == 354550 and task['fit_cutoff_ns'] == dt['fit_cutoff_ns'] == contract.TRAIN_UPPER_NS
        and dt['issue_ns_sha256'] == task['issue_ns_sha256']
        and dt['source_rows_sha256'] == task['source_rows_sha256']
        and ds['global_TRAIN_M'] == scope['global_TRAIN_M']
        and ds['base_global_TRAIN_M'] == stats['global_TRAIN_M'] == 11931025, 'DIRECTION_PATH_DEV_FROZEN_TRAIN_POPULATION')
    data, terminal, q, dc = (docs[k] for k in ('data_result', 'data_terminal', 'data_qualification', 'direction_path_target_certificate'))
    need(data['complete'] is data['data_qualified'] is data['model_ready'] is True
        and data['model_contract'] == q['model_contract'] == plan['metadata']['model_contract']
        and data['training_performed'] is data['test_data_used'] is False
        and all(data[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
        and terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int and terminal['exit_code'] == 0
        and terminal['result'] == plan['inputs']['data_result'] and terminal['plan'] == data['plan']
        and terminal['claim'] == data['claim'] and terminal['test_data_used'] is False
        and q['data_qualified'] is q['model_ready'] is q['all_issue_axis_and_UNKNOWN_preserved'] is True
        and q['input_normalization_refit'] is q['future_target_metadata_as_forward_input'] is False
        and q['prior_fit_status'] == data['prior_fit_status'] == ds['prior_fit_status']
        and dc['array_headers'] == dt['array_headers'] == q['direction_path_array_headers']
        and dc['target_contract'] == dt['target_contract']
        and dc['source_manifest'] == plan['inputs']['native_manifest'], 'DIRECTION_PATH_DEV_AUTHENTIC_DATA2')
    for key in ('direction_path_target_certificate', 'direction_path_task_contract', 'direction_path_fit_statistics', 'data_qualification'):
        need(data['outputs'][key] == plan['inputs'][key], 'DIRECTION_PATH_DEV_DATA_OUTPUT:'+key)
    initial, it, ip = (docs[k] for k in ('initial_result', 'initial_terminal', 'initial_plan'))
    need(ip['name'] == contract.DIRECTION_PATH_DEV_INITIAL_NAME and ip['role'] == 'initial'
        and ip['model_function'] == contract.DIRECTION_PATH_DEV_MODEL and initial['complete'] is True
        and initial['role'] == 'initial' and initial['plan'] == plan['inputs']['initial_plan']
        and initial['training_performed'] is initial['old_weights_loaded'] is initial['test_data_used'] is False
        and initial['factory']['initial_only'] is True
        and initial['factory']['authority'] == 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
        and initial['readout']['actual_device_6386_outputs_match_factory_exactly'] is True
        and initial['readout']['state_RNG_modes_preserved'] is True
        and len(initial['readout']['prediction']['array_headers']) == 13
        and initial['readout']['native20_projection']['first_turn_is_full_preceding_hazard_CDF'] is True
        and initial['readout']['native20_projection']['additional_training_observations'] is False
        and initial['readout']['prediction']['arrays'] == plan['inputs']['initial_prediction']
        and initial['counts']['forward_rows'] == 354550 and initial['counts']['NN_forwards'] == 3694
        and initial['counts']['optimizer_updates'] == 0 and initial['counts'] == ip['limits']
        and all(initial[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends', 'plan_unchanged', 'source_qualification_unchanged')),
        'DIRECTION_PATH_DEV_AUTHENTIC_OWN6386_INITIAL')
    _direction_path_dev_terminal(initial, it, plan['inputs']['initial_plan'], plan['inputs']['initial_result'])
    prior, result, pt, receipt = (docs[k] for k in ('parent_scientific_plan', 'parent_scientific_result', 'parent_scientific_terminal', 'checkpoint_receipt'))
    need(prior['name'] == contract.DIRECTION_PATH_DEV_SCI_NAME and prior['role'] == 'scientific'
        and prior['model_function'] == contract.DIRECTION_PATH_DEV_MODEL
        and result['complete'] is result['source_unchanged'] is result['policy_unchanged'] is result['all_input_bookends'] is True
        and result['role'] == 'scientific' and result['test_data_used'] is False
        and result['old_weights_loaded'] is False and result['training_performed'] is True
        and result['plan_unchanged'] is result['source_qualification_unchanged'] is True
        and prior['inputs']['scope_authorization'] == scope['training_source_scope']
        and result['factory'] == initial['factory'] and result['counts'] == prior['limits']
        and result['plan'] == plan['inputs']['parent_scientific_plan']
        and result['counts']['logical_batches_consumed'] == result['counts']['optimizer_updates'] == 3694
        and receipt['plan'] == plan['inputs']['parent_scientific_plan'] and receipt['checkpoint'] == plan['inputs']['checkpoint']
        and receipt['cursor'] == 3694 and receipt['cursor_semantics'] == 'complete_consecutive_TRAIN_prefix'
        and receipt['selected_canonical_batches'] == [] and set(receipt['proof']) == FULL10
        and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) for v in receipt['proof'].values())
        and result['checkpoints']['FINAL003694']['checkpoint'] == plan['inputs']['checkpoint']
        and result['checkpoints']['FINAL003694']['receipt'] == plan['inputs']['checkpoint_receipt']
        and result['checkpoints']['FINAL003694']['receipt_document'] == receipt, 'DIRECTION_PATH_DEV_OWN_SCI_FULL_FINAL')
    _direction_path_dev_terminal(result, pt, plan['inputs']['parent_scientific_plan'], plan['inputs']['parent_scientific_result'])
    spec = model_owner.direction_path_contract(input_normalization=docs['normalization'], input_binding=docs['input_binding'],
        architecture=plan['architecture'], task_contract=task, target_certificate=cert, fit_statistics=stats,
        direction_path_task_contract=dt, direction_path_fit_statistics=ds)
    need(spec == plan['metadata']['model_contract'] == ip['metadata']['model_contract']
        == prior['metadata']['model_contract'] == initial['factory']['model_contract']
        and spec['contract_sha256'] == contract.DIRECTION_PATH_DEV_MODEL_SHA
        and plan['recipe'] == prior['recipe'] == ip['recipe'] == docs['recipe_reference']['recipe']
        and plan['architecture'] == prior['architecture'] == ip['architecture'] == docs['recipe_reference']['architecture'],
        'DIRECTION_PATH_DEV_EXACT6386_FACTORY_AND_SCI')
    shared = ('task_contract', 'target_certificate', 'fit_statistics', 'direction_path_task_contract',
        'direction_path_target_certificate', 'direction_path_fit_statistics', 'normalization', 'input_binding',
        'feature_snapshot', 'feature_archive', 'recipe_reference')
    need(all(ip['inputs'][k] == prior['inputs'][k] == plan['inputs'][k] for k in shared)
        and all(prior['inputs'][k] == plan['inputs'][k] for k in ('initial_plan', 'initial_result', 'initial_terminal', 'initial_prediction'))
        and docs['feature_snapshot']['archive'] == plan['inputs']['feature_archive']
        and len(docs['feature_snapshot']['arrays']) == 27
        and docs['normalization']['fit_population']['issue_rows'] == 354550
        and docs['normalization']['fit_population']['cutoff_ns'] == contract.TRAIN_UPPER_NS,
        'DIRECTION_PATH_DEV_IMMUTABLE_TRAIN_AND_INPUTS')
    study._dynamic_raw_lineage(plan, docs)
    need(docs['raw_plan']['source_spec']['cutoff_ns'] == contract.UPPER_NS
        and docs['raw_result']['report']['fact_period_rows']['reused_development_VAL_2026_06'] == 6024,
        'DIRECTION_PATH_DEV_ORIGINAL_ALL_JUNE_NATIVE_SOURCE')
    required = [v for k, v in plan['inputs'].items() if k != 'scope_authorization']
    _physical_backups(plan['existing_input_physical_backup'], required)
    return docs


def _direction_path_dev_terminal(result, terminal, plan_ref, result_ref):
    need(terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int and terminal['exit_code'] == 0
        and terminal['plan'] == result['plan'] == plan_ref and terminal['result'] == result_ref
        and terminal['claim'] == result['claim'] and terminal['source_unchanged'] is True
        and terminal['test_data_used'] is False, 'DIRECTION_PATH_DEV_EXACT_COMPLETE_PARENT_TERMINAL')


def _direction_path_dev_validate_gate(policy, plan, binding, *, admitted, documents):
    need(all(policy.get(k) is False for k in FLAGS), 'DIRECTION_PATH_DEV_GLOBAL_FLAGS_CLOSED')
    work = policy['current_work']['direction_low_adverse_work']
    node = work['direction_path_work']['frozen_dev']; gate = policy.get(plan['stage'], {})
    job = node.get('jobs', {}).get(contract.DIRECTION_PATH_DEV_ROLE, {})
    need(node['scope_authorization'] == plan['inputs']['scope_authorization']
        and node['source_preparation_authorized'] is True
        and node['source_qualification'] == gate.get('source_qualification') == plan['source_qualification']
        and job.get('stage') == plan['stage'] and job.get('plan') == gate.get('plan') == binding,
        'DIRECTION_PATH_DEV_NORMATIVE_JOB')
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
        and gate.get('execution_authorized') is admitted
        and all(gate.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
            'bounded_optimizer_updates_authorized', 'TEST_authorized', 'relaunch_authorized'))
        and all(type(gate.get(k)) is int and gate[k] == v for k, v in
            {'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0,
             'remaining_invocations': int(admitted)}.items()), 'DIRECTION_PATH_DEV_ZERO_UPDATE_ONE_USE_GATE')
    q = _read(plan['source_qualification'])
    need(q['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS' and q['operator'] == plan['operator']
        and q['source_commit'] == plan['source_commit'] and q['scope_authorization'] == plan['inputs']['scope_authorization']
        and q['source_owner_scopes'][contract.DIRECTION_PATH_DEV_SCHEMA] == plan['source_owners'], 'DIRECTION_PATH_DEV_SOURCE_Q')
    if admitted:
        need(work['active_stage'] == plan['stage'] and work['active_plan'] == binding
            and work['prepared_plan'] is None and gate.get('SOURCE_backup_verified') is True, 'DIRECTION_PATH_DEV_ACTIVE_SOURCE')
        required = [binding, plan['source_qualification'], plan['operator'],
            *[v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'],
            *[{'path': str(REPO/k), 'sha256': v} for k, v in plan['source_owners'].items()]]
        _physical_backups({'SOURCE': gate['SOURCE_backup']}, required)


def direction_path_dev_inspect(path, sha256, *, admitted):
    facts = contract.direction_path_dev_launch_facts(path, sha256); plan = contract.read_plan(path, sha256)
    guard = _direction_path_dev_payload_guard(plan)
    need(Path.cwd() == REPO, 'DIRECTION_PATH_DEV_CURRENT'); _source(plan)
    docs = _direction_path_dev_documents(plan); pref = ref(POLICY)
    _direction_path_dev_validate_gate(_read(pref), plan, {'path': str(path), 'sha256': sha256}, admitted=admitted, documents=docs)
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(not torch.cuda.is_initialized(), 'DIRECTION_PATH_DEV_METADATA_NO_CUDA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(plan['metadata']['runtime'], live)
    need(guard['physical_payload_opens'] == {}, 'DIRECTION_PATH_DEV_METADATA_NO_PAYLOAD')
    return {'plan': {'path': str(path), 'sha256': sha256}, 'plan_value': plan, 'policy': pref,
        'output_root': facts['output_root'], 'preflight': not admitted, 'live_runtime': live,
        'payload_guard': guard, 'documents': docs}


def _direction_path_dev_payload_guard(plan):
    inputs = {v['path'] for v in plan['inputs'].values() if Path(v['path']).suffix in BINARY}
    root = Path(plan['output_root']); outputs = {str(root/n) for n in plan['output_names'] if Path(n).suffix in BINARY}
    state = {'enabled': False, 'denied_attempts': 0, 'physical_payload_opens': {}}
    def deny(path):
        state['denied_attempts'] += 1
        raise PermissionError('DIRECTION_PATH_DEV_UNBOUND_OR_WRITE_PAYLOAD:'+path)
    def audit(event, args):
        if event != 'open' or not args or isinstance(args[0], int): return
        try: path = os.fsdecode(os.fspath(args[0]))
        except TypeError: return
        p = Path(path); staging = any(ext+'.' in p.name.lower() for ext in BINARY)
        if p.suffix.lower() not in BINARY and not staging: return
        if not state['enabled']: deny(path)
        mode = args[1] if len(args) > 1 else None; flags = args[2] if len(args) > 2 else 0
        if staging:
            m = re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})', p.name)
            canonical = str(root/m.group(1)) if m else None
            allowed = os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0)|getattr(os, 'O_BINARY', 0)
            if not m or p.parent != root or path != str(p) or canonical not in outputs or mode is not None or type(flags) is not int or flags not in (allowed, allowed|getattr(os, 'O_CLOEXEC', 0)): deny(path)
            path = canonical
        else:
            writing = isinstance(mode, str) and any(c in mode for c in 'wa+x') or isinstance(flags, int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if path not in inputs|outputs or writing: deny(path)
        state['physical_payload_opens'][path] = state['physical_payload_opens'].get(path, 0)+1
    sys.addaudithook(audit)
    return state


def direction_path_dev_initial_reference(arrays, *, task, direction_task, statistics, direction_statistics, rows):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    measured,proof=study.direction_path_training_initial_reference(arrays,task=task,direction_task=direction_task,
        statistics=statistics,direction_statistics=direction_statistics,rows=rows)
    need(proof['reference_rows']==rows and proof['actual_archive_arrays']==13,'DIRECTION_PATH_DEV_INITIAL_REFERENCE_ROWS')
    return measured,{**proof,'DEV_rows':rows,
        'constant_authentication_helper':'direction_path_training_initial_reference',
        'reference_origin':'authenticated_own_INITIAL_actual_device_F32_values_broadcast_to_DEV'}


def direction_path_dev_legacy_projection(state, raw, issue, source_rows):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    n = len(issue); need(np.array_equal(state['issue_ns'], issue)
        and np.array_equal(raw['issue_ns'], issue) and np.array_equal(raw['source_row'], source_rows), 'DIRECTION_PATH_DEV_LEGACY_AXES')
    need(np.array_equal(raw['horizon_minutes'], np.asarray(targets.JOINT_HORIZONS, np.int64))
        and np.array_equal(raw['endpoint_ns'], issue[:, None]+np.asarray(targets.JOINT_HORIZONS, np.int64)*60_000_000_000),
        'DIRECTION_PATH_DEV_RAW35_FIXED_CLOCK')
    values, masks = [], []
    for coordinate in targets._joint_coordinates():
        at = (slice(None), *coordinate['index']); j = coordinate['index'][0]
        value = raw[coordinate['field']][at]
        known = (raw['terminal_observed'] if coordinate['field'] == 'terminal_move_atr' else raw['path_observed'])[:, j]&raw['scale_known'][:, j]
        need(np.all(~known | (raw['endpoint_ns'][:, j] < contract.UPPER_NS)) and np.isfinite(value[known]).all(), 'DIRECTION_PATH_DEV_RAW35_STRICT_MATURITY')
        values.append(np.where(known, value, np.nan)); masks.append(known)
    y = np.stack(values, axis=1).reshape(n, 5, 7).astype(np.float64)
    mask = np.stack(masks, axis=1).reshape(n, 5, 7)
    truth = {k: state[k] for k in contract.DIRECTION_PATH_DEV_STATE_KEYS}
    return {'issue_ns': issue, 'source_rows': source_rows, 'target_atr': y, 'target_mask': mask,
        'target_available_ns': np.where(mask, raw['endpoint_ns'][:, :, None], -1), 'state_truth': truth}


def _direction_path_dev_context(plan, docs, counts, root):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    provider=_load_provider(plan,counts);tape=_load_tape(plan,docs,counts)
    tape=study._dynamic_train_prefix(tape,contract.UPPER_NS)
    take=np.flatnonzero((tape.issue_ns>=contract.LOWER_NS)&(tape.issue_ns<contract.UPPER_NS))
    issue=np.ascontiguousarray(tape.issue_ns[take]);source_rows=np.ascontiguousarray(tape.source_row[take])
    need(len(issue)==contract.REGISTERED_ROWS and tape.issue_ns[0]<contract.LOWER_NS,'DIRECTION_PATH_DEV_ALL6024_FULL_PREFIX')
    qualification=_qualify_provider(provider,issue,source_rows,docs['normalization'],docs['input_binding']);_count(counts,'full_input_qualifications')
    closure=target.dynamic_transition_contract()['closure_contract']
    need(docs['direction_path_task_contract']['target_contract']==target.direction_path_target_contract(),'DIRECTION_PATH_DEV_FROZEN_TARGET_SEMANTICS')
    state_tape=target.build_dynamic_transition_tape(tape,source_closure_contract=closure,max_rows=len(tape.issue_ns));_count(counts,'dynamic_tape_builds')
    chunk_rows=target.DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS
    direction={key:np.empty(target._direction_path_shape(key,len(issue)),dtype=dtype)
        for key,dtype in target.DIRECTION_PATH_ARRAY_DTYPES.items()}
    for left in range(0,len(issue),chunk_rows):
        right=min(left+chunk_rows,len(issue))
        chunk=target.project_direction_path_targets(tape,state_tape,issue[left:right],fold_upper_ns=contract.UPPER_NS,max_rows=chunk_rows)
        _count(counts,'direction_path_projection_calls')
        need(set(chunk)==set(direction) and np.array_equal(chunk['issue_ns'],issue[left:right])
            and np.array_equal(chunk['source_rows'],source_rows[left:right]),'DIRECTION_PATH_DEV_EXACT_JUNE_SOURCE_ROWS')
        for key in direction:direction[key][left:right]=chunk[key]
        del chunk
    state=tape.gather_fully_future_state(issue,fold_upper_ns=contract.UPPER_NS,source_closure_contract=closure);_count(counts,'legacy_state_gathers')
    raw=tape.gather_issue_path(issue,fold_upper_ns=contract.UPPER_NS,fit_levels=None);_count(counts,'raw35_gathers')
    legacy=direction_path_dev_legacy_projection(state,raw,issue,source_rows)
    for left in range(0,len(issue),chunk_rows):
        right=min(left+chunk_rows,len(issue))
        objective._direction_path_truth({key:value[left:right]for key,value in direction.items()},
            rows=right-left,fold_upper_ns=contract.UPPER_NS)
        objective._joint_state_path_masks({key:value[left:right]for key,value in legacy['state_truth'].items()},
            rows=right-left,fold_upper_ns=contract.UPPER_NS,
            observation_contracts=docs['task_contract']['observation_contracts'],observation_role='DEV')
    arrays={**direction,**{'state__'+k:v for k,v in legacy['state_truth'].items()},
        **{k:legacy[k]for k in('target_atr','target_mask','target_available_ns')}}
    need(len(arrays)==37,'DIRECTION_PATH_DEV_COMPACT22_PLUS_LEGACY15')
    published=study._publish_direction_path_npz(root,'DEV_JUNE_TARGETS.npz',arrays);target_ref=published['arrays']
    for key in ('target_prepublication_validations','target_archive_writes','target_archive_readbacks'):_count(counts,key)
    _count(counts,'target_arrays_readback',37)
    certificate=contract._seal({'schema_version':contract.DIRECTION_PATH_DEV_SCHEMA+'_targets','population_role':'DEV_JUNE2026',
        'rows':len(issue),'lower_ns':contract.LOWER_NS,'observation_cutoff_ns':contract.UPPER_NS,'target_arrays':target_ref,
        'array_headers':published['array_headers'],'direction_path_target_contract':target.direction_path_target_contract(),
        'legacy_state_observation_contract':docs['task_contract']['observation_contracts']['DEV'],
        'legacy_continuous_target_names':docs['task_contract']['target_names'],'source_manifest':plan['inputs']['native_manifest'],
        'raw_tape':plan['inputs']['raw_tape'],'raw_array_inventory':76,'raw_arrays_decoded':64,'raw_retained_arrays':59,'raw_row_validation_arrays':5,
        'whole_stored_pre_July_FSM_history':True,'FSM_restart_at_June':False,'TRAIN_state_tape_extended_or_imputed':False,
        'all_registered_June_issues_preserved':True,'UNKNOWN_preserved':True,'TRAIN_statistics_modified':False,
        'future_target_metadata_as_model_input':False,'TEST_rows':0})
    cert_ref=publish(root,'DEV_JUNE_TARGET_CERTIFICATE.json',certificate)
    for value in arrays.values():value.flags.writeable=False
    return {'provider':provider,'normalization':docs['normalization'],'input_binding':docs['input_binding'],
        'target':legacy,'direction_truth':direction,'rows':len(issue)}, {
        'input_qualification':qualification,'target_arrays':target_ref,'target_certificate':cert_ref}


def _direction_path_dev_restore(model, checkpoint, plan, docs):
    import torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    prior, result, receipt = (docs[k] for k in ('parent_scientific_plan', 'parent_scientific_result', 'checkpoint_receipt'))
    trajectory = study._direction_path_training_trajectory(prior, [n for n, _ in model.trainable_named_parameters()])
    need(result['trajectory'] == trajectory, 'DIRECTION_PATH_DEV_CANONICAL_SCI_TRAJECTORY')
    keys = {'schema_version', 'trajectory', 'producer', 'position', 'model_state', 'optimizer_state',
        'scheduler_state', 'rng_state', 'training', 'optimizer_parameter_names', 'steps', 'scores'}
    need(type(checkpoint) is dict and set(checkpoint) == keys
        and checkpoint['schema_version'] == 'gx1_native_future_state_training_checkpoint_v1'
        and checkpoint['trajectory'] == trajectory and checkpoint['producer']['original_plan'] == plan['inputs']['parent_scientific_plan']
        and checkpoint['position'] == train.position(trajectory['schedule'], 3694)
        and checkpoint['steps'] == result['steps'] and len(checkpoint['steps']) == 3694
        and checkpoint['scores'] == {'INITIAL': plan['inputs']['initial_result']}
        and checkpoint['scheduler_state'] is None and checkpoint['training'] is True
        and train.checkpoint_proof(checkpoint) == receipt['proof'], 'DIRECTION_PATH_DEV_AUTHENTIC_FULL10_BEFORE_COPY')
    schedule = trajectory['schedule']
    need(all(type(record) is dict and type(record.get('logical_index')) is int
        and record['logical_index'] == i and type(record.get('canonical_batch')) is int
        and record['canonical_batch'] == i and type(record.get('rows')) is int
        and record['rows'] == (schedule['tail_rows'] if i == schedule['batches_per_pass']-1 else schedule['batch_rows'])
        and record.get('optimizer_update_applied') is schedule['update_flags'][i]
        for i, record in enumerate(checkpoint['steps'])), 'DIRECTION_PATH_DEV_EXACT_CHRONOLOGICAL_SCI_STEP_RECORDS')
    # This is the DEV launch runtime, not a newly sampled or checkpoint runtime.
    train.runtime_compatible(trajectory['runtime_compatibility'], plan['metadata']['runtime'])
    need(checkpoint['optimizer_parameter_names'] == [n for n, _ in model.trainable_named_parameters()]
        == trajectory['optimizer_parameter_names'], 'DIRECTION_PATH_DEV_PARAMETER_NAMES_NO_OPTIMIZER')
    expected = model.state_dict(); state = checkpoint['model_state']
    need(set(state) == set(expected), 'DIRECTION_PATH_DEV_STRICT6386_STATE_KEYS')
    for key, value in state.items():
        need(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
            and value.shape == expected[key].shape and value.dtype == expected[key].dtype
            and bool(torch.isfinite(value).all()), 'DIRECTION_PATH_DEV_STRICT6386_HEADER:'+key)
    for key, value in model.named_buffers():
        need(torch.equal(state[key], value.detach().cpu()), 'DIRECTION_PATH_DEV_IMMUTABLE_IDENTITY:'+key)
    rng = core.state_sha(core.training_rng()); modes = {k: v.training for k, v in model.named_modules()}
    model.load_state_dict(state, strict=True)
    need(core.state_sha(model.state_dict()) == receipt['proof']['model_state']
        and core.state_sha(core.training_rng()) == rng and {k: v.training for k, v in model.named_modules()} == modes
        and study._outside(model) == receipt['outside'] and train.checkpoint_proof(checkpoint) == receipt['proof'],
        'DIRECTION_PATH_DEV_MODEL_ONLY_FULL10_RNG_MODES_OUTSIDE')
    return {'checkpoint': plan['inputs']['checkpoint'], 'original_plan': plan['inputs']['parent_scientific_plan'],
        'cursor': 3694, 'full10_proof': receipt['proof'], 'all10_authenticated_before_copy': True,
        'all10_preserved_after_copy': True, 'model_state_strict_restored': True,
        'optimizer_constructed_or_restored': False, 'checkpoint_RNG_restored': False,
        'process_RNG_and_modes_preserved': True, 'current_runtime_bound_to_DEV_plan': True,
        'new_cold_training_resume_claimed': False}


def direction_path_dev_parent_acceptance(references):
    def compare(a, b, strict):
        return None if a is None or b is None else (a < b if strict else a <= b)
    checks = {}; current = references['model_F32']
    for tf, panel in current['per_tf'].items():
        for reference in ('own_INITIAL_F32', 'frozen_TRAIN_F64'):
            other = references[reference]['per_tf'][tf]; prefix = tf+'/'+reference+'/'
            for key, value, baseline in (
                ('coarsened_NLL', panel['coarsened_state_NLL'], other['coarsened_state_NLL']),
                ('geometry4_Brier', panel['geometry4']['Brier_mean'], other['geometry4']['Brier_mean']),
                ('mean7_normalized_MSE', panel['equal_mean_of_seven_normalized_MSE'], other['equal_mean_of_seven_normalized_MSE'])):
                checks[prefix+key] = compare(value, baseline, True)
            for key in ('A', 'C', 'S'):
                for metric in ('log_loss_mean', 'Brier_mean'):
                    checks[prefix+key+'/'+metric] = compare(panel['binary'][key][metric], other['binary'][key][metric], False)
            for key in panel['geometry4']['per_class']:
                for metric in ('log_loss_mean', 'Brier_mean'):
                    checks[prefix+'class/'+key+'/'+metric] = compare(panel['geometry4']['per_class'][key][metric], other['geometry4']['per_class'][key][metric], False)
            for j, cell in enumerate(panel['continuous']):
                checks[prefix+'coordinate'+str(j)] = compare(cell['normalized_MSE'], other['continuous'][j]['normalized_MSE'], False)
    for key in ('A', 'C', 'S'):
        auc = current['per_tf']['M5']['binary'][key]['AUC']
        checks['M5/'+key+'/AUC_above_half'] = None if auc is None else auc > .5
    status = 'FAIL' if any(v is False for v in checks.values()) else 'UNKNOWN_NOT_QUALIFIED' if any(v is None for v in checks.values()) else 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
    return {'status': status, 'checks': checks, 'rule_source': 'docs/NATIVE_LEARNING.md_joint50_frozen_DEV',
        'threshold_or_checkpoint_selection': False, 'economic_edge_proven': False}


def direction_path_dev_direction_adverse(outputs,ctx):
    # Descriptive arithmetic on already decoded truth; no fit, selector or IO.
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner
    truth=ctx['direction_truth'];legacy=ctx['target'];issues=truth['issue_ns'];n=len(issues)
    need(np.array_equal(issues,legacy['issue_ns']) and np.array_equal(truth['source_rows'],legacy['source_rows']),
        'DIRECTION_PATH_DEV_ADVERSE_COMMON_ISSUE_AXIS')
    y=legacy['target_atr'];known=legacy['target_mask']
    need(y.shape==known.shape==(n,5,7),'DIRECTION_PATH_DEV_ADVERSE_OLD35')
    coordinate_names=('terminal','MFE_UP','preMAE_L_UP','preMAE_U_UP','MFE_DOWN','preMAE_L_DOWN','preMAE_U_DOWN')
    timeframes=('M5','M15','H1','H4','D1');result={}
    neg=lambda z:-np.logaddexp(0.,z);pos=lambda z:-np.logaddexp(0.,-z)
    for name,output in outputs.items():
        native={};primary={}
        for j,(tf,q) in enumerate(zip(timeframes,target_owner.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES)):
            h=target_owner.DIRECTION_PATH_STATE_HORIZONS[q]
            for view,direction_j in ((native,j),(primary,0)):
                a,b,c=(output[k][:,direction_j,q].astype(np.float64) for k in ('direction_path_activity_logit','direction_path_quiet_up_logit','direction_path_active_up_logit'))
                logup=np.logaddexp(neg(a)+pos(b),pos(a)+pos(c));logdown=np.logaddexp(neg(a)+neg(b),pos(a)+neg(c))
                mode=logup-logdown;forecast=np.where(mode==0,0,np.where(mode>0,1,-1));probability=np.exp(logup)
                confidence=np.maximum(probability,1-probability);bins=np.minimum((confidence*10).astype(np.int64),9)
                dk=truth['state_direction_known'][:,direction_j,q];up=truth['state_up'][:,direction_j,q]
                status=np.where(forecast==0,'UNRESOLVED_FORECAST',np.where(~dk,'UNKNOWN_DIRECTION_TRUTH',np.where((forecast>0)==up,'CORRECT_DIRECTION','WRONG_DIRECTION')))
                cells=[]
                for k in range(10):
                    selected=bins==k;groups=[]
                    for side,label in ((-1,'DOWN'),(0,'UNRESOLVED'),(1,'UP')):
                        for state in ('CORRECT_DIRECTION','WRONG_DIRECTION','UNKNOWN_DIRECTION_TRUTH','UNRESOLVED_FORECAST'):
                            use=selected&(forecast==side)&(status==state);count=int(use.sum())
                            if not count:continue
                            outcomes={}
                            for coordinate,coordinate_name in enumerate(coordinate_names):
                                available=use&known[:,j,coordinate];values=y[available,j,coordinate]
                                need(np.isfinite(values).all(),'DIRECTION_PATH_DEV_ADVERSE_KNOWN_FINITE')
                                outcomes[coordinate_name]={'known_count':len(values),'unknown_count':count-len(values),
                                    'sum':float(values.sum()),'mean':float(values.mean()) if len(values) else None,
                                    'minimum':float(values.min()) if len(values) else None,'maximum':float(values.max()) if len(values) else None}
                            groups.append({'forecast_direction':label,'direction_status':state,'row_count':count,
                                'unknown_direction_truth_count':int((use&~dk).sum()),'outcomes_both_sides':outcomes})
                    cells.append({'lower':k/10,'upper':(k+1)/10,'upper_inclusive':k==9,'row_count':int(selected.sum()),'groups':groups})
                view[tf]={'query_minutes':h,'forecast_timeframe':timeframes[direction_j],
                    'risk_truth_horizon_tf':tf,'risk_truth_horizon_minutes':h,'risk_units':tf+'_issue_causal_ATR',
                    'rows':n,'fixed_confidence_bins':cells,'direction_known_count':int(dk.sum()),
                    'unresolved_forecast_count':int((forecast==0).sum()),'outcome_known_counts':known[:,j].sum(axis=0,dtype=np.int64).tolist()}
        result[name]={'native_timeframe_context':native,'primary_M5_by_risk_horizon':primary}
    return {'references':result,'confidence':'FUTURE_ENDPOINT_DIRECTION_max_FSM_UP_or_DOWN_probability_existing_fixed_ten_bins_not_LONG_at_issue_or_action_confidence',
        'units':'risk_truth_horizon_TF_issue_causal_ATR_old35','outcome_anchor':'original_forecast_issue_not_predicted_turn_or_leg_start',
        'both_realized_sides_retained_no_future_winner_filter':True,'wrong_unknown_and_unresolved_forecasts_retained':True,
        'limits':'descriptive_observed_means_and_extrema_not_per_leg_risk_tail_probability_prediction_interval_or_trade_economics',
        'overlapping_issues_not_independent':True,'threshold_fit_or_trading_rule':False}


def _direction_path_dev_scores(prediction, initial, ctx, docs, *, root):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    n=ctx['rows'];stats=docs['fit_statistics'];direction_stats=docs['direction_path_fit_statistics'];frozen={}
    for key,name in zip(study.JOINT_OUTPUT_KEYS[:3],('A','C','S')):
        probability=np.asarray(stats['state_probability_float64'][name],np.float64)
        frozen[key]=np.broadcast_to(np.log(probability)-np.log1p(-probability),(n,5))
    frozen['joint_path_mean_atr']=np.broadcast_to(np.asarray(stats['fit_mean_atr_float64'],np.float64),(n,5,7))
    frozen['joint_path_prediction_valid']=np.ones((n,5,7),bool);panels={}
    for name,arrays in(('model_F32',prediction),('own_INITIAL_F32',initial),('frozen_TRAIN_F64',frozen)):
        panels[name]=objective.joint_state_path_score_sums(model_output={k:torch.from_numpy(np.array(arrays[k],copy=True))for k in study.JOINT_OUTPUT_KEYS},
            truth=ctx['target']['state_truth'],target_atr=ctx['target']['target_atr'],target_known=ctx['target']['target_mask'],
            fold_upper_ns=contract.UPPER_NS,observation_contracts=docs['task_contract']['observation_contracts'],observation_role='DEV',
            fit_rms_atr=stats['fit_rms_atr_float64'],train_prior_probability=stats['state_probability_float64'])
    direction_prior={}
    for key in study.DIRECTION_PATH_KEYS:
        probability=np.asarray(direction_stats['prior_probability_float64'][key],np.float64)
        direction_prior[key]=np.broadcast_to(np.log(probability)-np.log1p(-probability),(n,*probability.shape))
    panel_writer,finish_panels=study._direction_path_panel_writer(root)
    direction=evidence.direction_path_score_sums(model_output={k:prediction[k]for k in study.DIRECTION_PATH_KEYS},
        direction_truth=ctx['direction_truth'],task_contract=docs['direction_path_task_contract'],fit_statistics=direction_stats,
        fold_upper_ns=contract.UPPER_NS,reference_outputs={'own_INITIAL_F32':{k:initial[k]for k in study.DIRECTION_PATH_KEYS},
            'frozen_TRAIN_F64':direction_prior},chunk_rows=4096,panel_writer=panel_writer)
    adverse=direction_path_dev_direction_adverse({'model_F32':prediction,'own_INITIAL_F32':initial,'frozen_TRAIN_F64':direction_prior},ctx)
    return {'schema_version':contract.DIRECTION_PATH_DEV_SCHEMA+'_score','population_role':'DEV_JUNE2026','rows':n,
        'issue_ns_sha256':digest(ctx['target']['issue_ns']),'source_rows_sha256':digest(ctx['target']['source_rows']),
        'base_joint50':{'references':panels,'acceptance':direction_path_dev_parent_acceptance(panels)},
        'direction_path_metrics':direction,'report_storage':finish_panels(),'direction_confidence_realized_adverse':adverse,
        'current_phase_quality':direction['current_phase_quality'],'frozen_TRAIN_global_M':direction_stats['global_TRAIN_M'],
        'frozen_TRAIN_base_M':stats['global_TRAIN_M'],'TRAIN_M_is_not_DEV_observation_count':True,
        'native20_is_diagnostic_not_duplicate_training_observation':True,'full_requested_scope_qualified':False,
        'qualification_status':'DECLARED_PRIMARY_COMPARISON_REPORT_NOT_FULL_PATH_OR_TRADING_ACCEPTANCE','June_is_reused_development':True,
        'TRAIN_statistics_modified':False,'threshold_or_checkpoint_selection':False,'economic_edge_proven':False,'trading_authority':False}


def _direction_path_dev_inference(plan, root, docs, counts):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner
    ctx,data=_direction_path_dev_context(plan,docs,counts,root)
    actual=old.decode_npz(plan['inputs']['initial_prediction'],docs['initial_result']['readout']['prediction']['array_headers'])
    _count(counts,'initial_prediction_archive_decodes');_count(counts,'initial_prediction_arrays_decoded',13)
    initial,initial_proof=direction_path_dev_initial_reference(actual,task=docs['task_contract'],direction_task=docs['direction_path_task_contract'],
        statistics=docs['fit_statistics'],direction_statistics=docs['direction_path_fit_statistics'],rows=ctx['rows'])
    initial_ref=publish(root,'INITIAL_REFERENCE_AUTHENTICATION.json',{**initial_proof,'initial_plan':plan['inputs']['initial_plan'],
        'initial_result':plan['inputs']['initial_result'],'initial_prediction':plan['inputs']['initial_prediction']});del actual
    core.future_cuda_seed_and_runtime(plan)
    model=model_owner.build_direction_path_model(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
        architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'],
        direction_path_task_contract=docs['direction_path_task_contract'],direction_path_fit_statistics=docs['direction_path_fit_statistics'],device=torch.device('cuda:0'))
    _count(counts,'model_constructions');need(model.research_objective==plan['metadata']['model_contract'],'DIRECTION_PATH_DEV_FRESH_FACTORY_MODEL')
    core.require_checkpoint_parent_stopped(docs['checkpoint_receipt']['parent_process'])
    need(ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'DIRECTION_PATH_DEV_CHECKPOINT_BEFORE_SHA')
    checkpoint=torch.load(plan['inputs']['checkpoint']['path'],map_location='cpu',weights_only=True);_count(counts,'checkpoint_loads')
    need(ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'DIRECTION_PATH_DEV_CHECKPOINT_AFTER_SHA')
    authenticated=_direction_path_dev_restore(model,checkpoint,plan,docs);_count(counts,'model_restores');del checkpoint
    checkpoint_ref=publish(root,'CHECKPOINT_AUTHENTICATION.json',authenticated);qualification_ref=publish(root,'INPUT_QUALIFICATION.json',data['input_qualification'])
    n=ctx['rows'];before,outside=study._state(model),study._outside(model)
    prediction={'issue_ns':ctx['target']['issue_ns'],'source_rows':ctx['target']['source_rows'],
        **{k:np.empty((n,5),np.float32)for k in study.JOINT_OUTPUT_KEYS[:3]},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool),
        **{k:np.empty((n,*shape),np.float32)for k,shape in zip(study.DIRECTION_PATH_KEYS,objective._DIRECTION_PATH_SHAPES)}}
    hashes={k:hashlib.sha256()for k in study.DYNAMIC_KEYS};projection_dtypes={}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=study._forward(model,ctx,take,counts)
                for key in study.JOINT_OUTPUT_KEYS+study.DIRECTION_PATH_KEYS:prediction[key][take]=out[key].cpu().numpy()
                projected=model_owner.native_direction_path_projection(out,chunk_rows=96);_count(counts,'native_projection_calls')
                for key,value in projected.items():
                    array=np.ascontiguousarray(value.cpu().numpy());need(np.isfinite(array).all(),'DIRECTION_PATH_DEV_NATIVE20_FINITE')
                    hashes[key].update(memoryview(array).cast('B'));projection_dtypes[key]=array.dtype.str
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(study._state(model)==before and study._outside(model)==outside,'DIRECTION_PATH_DEV_FROZEN_MODEL_RNG_MODES_OUTSIDE')
    scores=_direction_path_dev_scores(prediction,initial,ctx,docs,root=root);_count(counts,'score_calls',4)
    saved=study._publish_direction_path_npz(root,'DEV_JUNE.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    _count(counts,'prediction_arrays_readback',13)
    need(study._state(model)==before and study._outside(model)==outside,'DIRECTION_PATH_DEV_PUBLICATION_BOOKEND')
    score_ref=publish(root,'DEV_JUNE_SCORE.json',scores);_count(counts,'DEV_rows',n)
    return {'population_role':'DEV_JUNE2026','rows':n,'prediction':saved,'score':score_ref,**data,
        'checkpoint_authentication':checkpoint_ref,'input_qualification':qualification_ref,'initial_reference_authentication':initial_ref,
        'report_storage':scores['report_storage'],
        'native20_projection':{'array_headers':{k:{'shape':[n,5],'dtype':projection_dtypes[k],'sha256':v.hexdigest()}for k,v in hashes.items()},
            'state_query_indices':list(target_owner.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES),'hazard_query_indices':list(target_owner.DIRECTION_PATH_NATIVE_HAZARD_QUERY_INDICES),'first_turn_is_full_preceding_hazard_CDF':True,
            'additional_training_observations':False,'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True},
        'state_RNG_modes_outside_preserved':True,'training_performed':False,'June_is_reused_development':True,'full_requested_scope_qualified':False}


def direction_path_dev_run(path, sha256, *, preflight=False):
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get('denied_attempts') == 0, 'DIRECTION_PATH_DEV_NAMED_FIREWALL')
    bound = direction_path_dev_inspect(path, sha256, admitted=not preflight); plan = bound['plan_value']
    proof = contract.direction_path_dev_require_execution(path, sha256, bound_metadata=bound)
    if preflight: return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL', 'plan': bound['plan'], 'execution': proof}
    root = Path(bound['output_root']); root.mkdir()
    claim = publish(root, 'CLAIM.json', {'plan': bound['plan'], 'policy': bound['policy'], 'role': contract.DIRECTION_PATH_DEV_ROLE,
        'pid': os.getpid(), 'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': proof})
    counts = dict.fromkeys(plan['limits'], 0); guard = bound['payload_guard']; guard['enabled'] = True
    def timeout(_s, _f): raise TimeoutError('DIRECTION_PATH_DEV_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); started = time.monotonic()
    try:
        report = _direction_path_dev_inference(plan, root, bound['documents'], counts)
        need(counts == plan['limits'], 'DIRECTION_PATH_DEV_EXACT_WORK_COUNTS'); _source(plan)
        need(ref(POLICY) == bound['policy'] and ref(path) == bound['plan']
            and ref(plan['source_qualification']['path']) == plan['source_qualification'], 'DIRECTION_PATH_DEV_POLICY_PLAN_Q_BOOKENDS')
        for key, value in plan['inputs'].items(): need(ref(value['path']) == value, 'DIRECTION_PATH_DEV_INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens'] == plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts'] == _DIRECTION_FIREWALL['denied_attempts'] == 0, 'DIRECTION_PATH_DEV_EXACT_IO_FIREWALL')
        need({p.name for p in root.iterdir()} == set(plan['output_names'])-{'RESULT.json', 'TERMINAL.json'}, 'DIRECTION_PATH_DEV_OUTPUT_INVENTORY')
        result = publish(root, 'RESULT.json', {'schema_version': contract.DIRECTION_PATH_DEV_SCHEMA+'_result',
            'complete': True, 'role': contract.DIRECTION_PATH_DEV_ROLE, 'plan': bound['plan'], 'claim': claim, **report,
            'counts': counts, 'elapsed_seconds': time.monotonic()-started, 'execution': proof,
            'payload_guard': guard, 'direction_io_firewall': _DIRECTION_FIREWALL,
            'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'plan_unchanged': True, 'source_qualification_unchanged': True,
            'scope_authorization': plan['inputs']['scope_authorization'], 'test_data_used': False,
            'TRAIN_statistics_modified': False, 'training_performed': False,
            'generalization_proven': False, 'economic_edge_proven': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': bound['plan'], 'claim': claim,
            'result': result, 'source_unchanged': True, 'test_data_used': False}
        publish(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        publish(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1, 'plan': bound['plan'],
            'claim': claim, 'counts': counts, 'error_type': type(exc).__name__, 'error': str(exc),
            'source_unchanged': None, 'test_data_used': False})
        raise
    finally:
        guard['enabled'] = False; signal.alarm(0); signal.signal(signal.SIGALRM, previous)


_direction_path_dev_previous_run = run
_direction_path_dev_previous_inspect = inspect


def run(path, sha256, *, preflight=False):
    if Path(path).name == contract.DIRECTION_PATH_DEV_NAME+'_PLAN.json':
        return direction_path_dev_run(path,sha256,preflight=preflight)
    return _direction_path_dev_previous_run(path,sha256,preflight=preflight)


def inspect(path, sha256, *, admitted):
    if Path(path).name == contract.DIRECTION_PATH_DEV_NAME+'_PLAN.json':
        return direction_path_dev_inspect(path,sha256,admitted=admitted)
    return _direction_path_dev_previous_inspect(path,sha256,admitted=admitted)

if __name__=='__main__':main()
