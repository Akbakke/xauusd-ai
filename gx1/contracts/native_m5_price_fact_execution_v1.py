"""Exact price-fact DATA/INITIAL admission; future optimizer roles stay closed.

This owner performs metadata checks only. It grants no policy admission and
never loads a payload, constructs a model, fits statistics or touches CUDA.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as old
from gx1.contracts import gx1_capped_execution_v1 as guards

SCHEMA='gx1_native_m5_price_fact_full_day_v1_plan'
TRAINING_SCHEMA='gx1_native_m5_price_fact_full_day_training_v1_plan'
MODEL_FUNCTION='native_m5_price_fact_full_day'
PREFIX=old.PREFIX
WORKER=old.WORKER
REPO=old.REPO
EVIDENCE=old.EVIDENCE
TRAIN_ROWS=old.TRAIN_ROWS
TRAIN_END_NS=1767225600000000000
RECIPE=copy.deepcopy(old.RECIPE)
NAMES={'data':'M5_PRICE_FACT_FULL_DAY_DATA_20261210_001','initial':'M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_001',
    'warm':'M5_PRICE_FACT_FULL_DAY_WARM_20261210_001','cold':'M5_PRICE_FACT_FULL_DAY_COLD_20261210_001',
    'scientific':'M5_PRICE_FACT_FULL_DAY_SCI_20261210_001'}
DATA_INITIAL_NAMES={k:NAMES[k]for k in('data','initial')}
TRAINING_NAMES={k:NAMES[k]for k in('warm','cold','scientific')}
# Root binds the immutable source scope only after source/CPU qualification.
SCOPE={'path':str(EVIDENCE/'M5_PRICE_FACT_FULL_DAY_SOURCE_20261210_001_SCOPE.json'),'sha256':'ecfb2f1b520bf7f6b8279bcbd69cfdb2d49ba294e24eb6a25595e86a3de9df51'}
TRAINING_SCOPE=None
BASE_MODEL_SHA='fa13e7a87eaa7c60a4c621c2f92dcc1df3f2babcf032d6f6c1825a2ce50be6b9'
BASE_FULL_DAY_M=568984363
_BASE_ROOT=EVIDENCE/'M5_DIRECTION_FULL_DAY_DATA_20261210_001'
BASE_DATA_REFS={'base_full_day_data_result':{'path':str(_BASE_ROOT/'RESULT.json'),'sha256':'ff7488513feccd02c6f1248c0647f6bf2dc9d3203e4a83d8ea761816de3558d4'},
    'base_full_day_data_terminal':{'path':str(_BASE_ROOT/'TERMINAL.json'),'sha256':'89e45f75b265d3cb04d94080bf84bc3a44c02b70146bab385e6a2dd50363b54b'},
    'base_full_day_data_qualification':{'path':str(_BASE_ROOT/'DATA_QUALIFICATION.json'),'sha256':'86c83e79692c526bea753703c605929882d031b1e0750413abbe944167e7d714'}}
DATA_INPUTS={'scope_authorization','task_contract','target_certificate','fit_statistics','target_arrays',
    'direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics',
    *BASE_DATA_REFS,'raw_plan','raw_result','raw_tape','native_manifest','normalization','input_binding','recipe_reference'}
INITIAL_INPUTS=(DATA_INPUTS-{'raw_plan','raw_result','raw_tape'})|{'feature_archive','feature_snapshot',
    'price_fact_target_arrays','price_fact_target_certificate','price_fact_task_contract','price_fact_fit_statistics',
    'data_result','data_terminal','data_qualification'}
DATA_LIMITS={'raw_archive_decodes':1,'raw_arrays_decoded':59,'base_axis_archives_streamed':1,'base_axis_arrays_streamed':2,
    'price_fact_projection_calls':(TRAIN_ROWS+4095)//4096,'target_statistics_fits':1,'prior_fits':1,
    'base_statistics_refits':0,'normalization_fits':0,'target_archive_writes':1,'target_archive_readbacks':1,
    'target_prepublication_validations':1,'target_arrays_readback':5,'NPZ_file_SHA_checks':4,'output_payload_SHA_checks':1,
    'model_constructions':0,'NN_forwards':0,'optimizer_constructions':0,'optimizer_updates':0,'backward_calls':0,'model_fits':0,'TEST_rows':0}
DATA_OUTPUTS=['CLAIM.json','RESULT.json','TERMINAL.json','PRICE_FACT_TARGETS.npz','PRICE_FACT_TARGET_CERTIFICATE.json',
    'PRICE_FACT_TASK_CONTRACT.json','PRICE_FACT_FIT_STATISTICS.json','DATA_QUALIFICATION.json']
PRICE_REPORTS={r:'PRICE_FACT_METRICS_'+tag+'.json'for r,tag in(('model','MODEL'),('own_INITIAL_F32','INITIAL'),('frozen_TRAIN_F64','TRAIN'))}
SCRATCH_CONTRACT={'directory_parent':'/tmp','directory_prefix':'gx1-price-fact-targets-',
    'leaf_names':[k+'.gx1buf'for k in('issue_ns','source_rows','issue_close_price','net_change_bps','net_price_known')],
    'per_path_open_count':1,'maximum_files':5,'cleanup_required':True}
FLAGS=('training_enabled','native_training_enabled','full_epoch_training_allowed','full_val_allowed','native_launch_authorized','exit_training_and_evaluation_this_wave')
NO_AUTHORITY=('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized',
    'run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')
SOURCE_REQUIRED={WORKER,'scripts/gx1_capped_run.sh','gx1/contracts/gx1_capped_execution_v1.py',
    'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py',
    'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/market_state_ta_integrated_objective_v1.py',
    'gx1/models/native_m5_low_adverse_mean_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
    'gx1/contracts/native_m5_price_fact_targets_v1.py','gx1/contracts/native_m5_price_fact_objective_v1.py',
    'gx1/contracts/native_m5_price_fact_execution_v1.py','gx1/models/native_m5_price_fact_direction_v1.py',
    'gx1/audit/native_m5_price_fact_data_v1.py','gx1/audit/native_m5_price_fact_evidence_v1.py'}
read_plan=old.read_plan


def need(ok,reason):
    if not bool(ok):raise ValueError('PRICE_FACT_EXECUTION_'+reason)


def typed_ref(value):
    old._typed_ref(value);p=Path(value['path'])
    need(str(p)==value['path']and '..'not in p.parts,'CANONICAL_REF')
    return value


def read_ref(value):
    typed_ref(value);return read_plan(value['path'],value['sha256'])


def sealed(value,reason):
    need(type(value)is dict and type(value.get('contract_sha256'))is str
         and re.fullmatch('[0-9a-f]{64}',value['contract_sha256'])and hashlib.sha256(json.dumps(
             {k:v for k,v in value.items()if k!='contract_sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==value['contract_sha256'],reason)
    return value


def is_price_fact(plan):return type(plan)is dict and plan.get('model_function')==MODEL_FUNCTION


def price_fact_role_limits(role):
    need(type(role)is str and role in DATA_INITIAL_NAMES,'DATA_INITIAL_ONLY_TRAINING_UNQUALIFIED')
    if role=='data':return copy.deepcopy(DATA_LIMITS)
    value=old.direction_path_role_limits('initial')
    value.update(price_fact_target_archive_decodes=1,price_fact_target_arrays_decoded=5,score_calls=4)
    return value


role_limits=price_fact_role_limits


def output_names(role):
    price_fact_role_limits(role)
    return sorted(DATA_OUTPUTS if role=='data'else old.direction_path_output_names('initial')+list(PRICE_REPORTS.values()))


def execution_profile(role):
    price_fact_role_limits(role)
    return copy.deepcopy(old.FIRST_SIDE_DATA_EXECUTION)if role=='data'else old.training_execution_profile('scientific')


def price_fact_physical_io(plan):
    role=plan.get('role');price_fact_role_limits(role);root=EVIDENCE/NAMES[role]
    need(is_price_fact(plan)and plan.get('name')==root.name and plan.get('output_root')==str(root),'EXACT_IO_IDENTITY')
    if role=='data':
        paths={plan['inputs']['raw_tape']['path']:3,plan['inputs']['direction_path_target_arrays']['path']:2,
            str(root/'PRICE_FACT_TARGETS.npz'):3};need(len(paths)==3,'DISTINCT_DATA_PAYLOADS')
    else:
        paths={plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3,
            plan['inputs']['direction_path_target_arrays']['path']:3,plan['inputs']['price_fact_target_arrays']['path']:3,
            str(root/'INITIAL.pt'):2,str(root/'INITIAL_PREDICTIONS.npz'):3};need(len(paths)==6,'DISTINCT_INITIAL_PAYLOADS')
    return {'per_path_open_counts':paths,'total_payload_opens':sum(paths.values())}


physical_io=price_fact_physical_io


def _base_provenance(plan,scope):
    need(all(plan['inputs'][key]==value for key,value in BASE_DATA_REFS.items()),'GENUINE_BASE_DATA_REFS')
    result=read_ref(BASE_DATA_REFS['base_full_day_data_result']);terminal=read_ref(BASE_DATA_REFS['base_full_day_data_terminal'])
    need(result['complete']is True and result['data_qualified']is True and result['training_performed']is False
         and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
         and terminal['result']==BASE_DATA_REFS['base_full_day_data_result']and terminal['claim']==result['claim']
         and result['model_contract']['contract_sha256']==BASE_MODEL_SHA
         and result['model_contract']['direction_path_fit_statistics']['global_TRAIN_M']==BASE_FULL_DAY_M,'QUALIFIED_BASE_FULL_DAY_CHAIN')
    base_plan=read_ref(result['plan'])
    inherited=('task_contract','target_certificate','fit_statistics','target_arrays','native_manifest','normalization','input_binding','recipe_reference','raw_plan','raw_result','raw_tape')
    need(all(plan['inputs'][k]==base_plan['inputs'][k]for k in inherited if k in plan['inputs'])
         and all(plan['inputs'][k]==result['outputs'][k]for k in('direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics')),'ACTUAL_BASE_PLAN_AND_22_OUTPUT_REFS')
    pair=scope['base_full_day_DATA_FINAL'];need(type(pair)is dict and set(pair)=={'manifest','receipt'},'BASE_FINAL_PAIR')
    manifest,receipt=(read_ref(pair[k])for k in('manifest','receipt'))
    need(manifest['run_id']==receipt['run_id']==_BASE_ROOT.name and manifest['label']==receipt['label']=='FINAL'
         and receipt['manifest_sha256']==pair['manifest']['sha256']and receipt['plan']==manifest['plan']
         and all(receipt[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
         and type(receipt['members_verified'])is int and receipt['members_verified']==len(manifest['files']),'BASE_ACTUAL_MAC_FINAL')
    members={(typed_ref({'path':v['path'],'sha256':v['sha256']})['path'],v['sha256'])for v in manifest['files']}
    need(all((v['path'],v['sha256'])in members for v in [*BASE_DATA_REFS.values(),result['plan'],
         *[result['outputs'][k]for k in('direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics')]]),'BASE_FINAL_COVERS_ACTUAL_DATA')


def require_model_contract(spec):
    sealed(spec,'MODEL_SEAL');base=sealed(spec['base_full_day_model_contract'],'BASE_MODEL_SEAL')
    task=sealed(spec['price_fact_task_contract'],'PRICE_TASK_SEAL');stats=sealed(spec['price_fact_fit_statistics'],'PRICE_STATS_SEAL')
    target=sealed(task['target_contract'],'PRICE_TARGET_SEAL');obj=sealed(spec['price_fact_objective_contract'],'PRICE_OBJECTIVE_SEAL')
    need(spec['schema_version']=='gx1_native_m5_price_fact_full_day_v1'and spec['model_function']==MODEL_FUNCTION
         and spec['raw_scalar_outputs']==7250 and spec['old_weights_may_initialize']is spec['training_admitted']is False
         and base['contract_sha256']==BASE_MODEL_SHA and base['model_function']=='native_m5_direction_full_day'
         and base['raw_scalar_outputs']==6386 and task['base_model_contract_sha256']==base['contract_sha256']
         and stats['base_model_contract_sha256']==base['contract_sha256']
         and stats['price_fact_task_contract_sha256']==task['contract_sha256']
         and task['schema_version']=='gx1_native_m5_price_fact_full_day_v1_task'and task['model_function']==MODEL_FUNCTION
         and stats['schema_version']=='gx1_native_m5_price_fact_full_day_v1_FIT_statistics'
         and target['model_function']==MODEL_FUNCTION and target['horizon_minutes']==list(range(5,1441,5))
         and obj['contract_sha256']==spec['objective_contract_sha256']and obj['model_function']==MODEL_FUNCTION
         and obj['price_fact_task_contract_sha256']==task['contract_sha256']
         and obj['price_fact_fit_statistics_sha256']==stats['contract_sha256']
         and obj['global_TRAIN_M']==stats['global_TRAIN_M'],'ACTUAL_7250_NOT_6386_RELABEL')
    need(task['rows']==spec['FIT_rows']==TRAIN_ROWS and task['fit_cutoff_ns']==spec['fit_cutoff_ns']==TRAIN_END_NS
         and task['issue_ns_sha256']==spec['FIT_issue_ns_sha256']and task['source_rows_sha256']==spec['FIT_source_rows_sha256']
         and stats['data_ready']is True and stats['per_lead_status']==['READY']*288
         and type(stats['known_counts'])is list and len(stats['known_counts'])==288
         and all(type(n)is int and 0<n<=TRAIN_ROWS for n in stats['known_counts'])
         and stats['base_full_day_global_TRAIN_M']==spec['base_full_day_global_TRAIN_M']==BASE_FULL_DAY_M
         and type(stats['global_TRAIN_M'])is int and stats['global_TRAIN_M']==spec['global_TRAIN_M']==BASE_FULL_DAY_M+2*sum(stats['known_counts'])
         and len(stats['RMS_bps_float64'])==288 and all(type(v)is float and math.isfinite(v)and v>0 for v in stats['RMS_bps_float64']),'NEW_MEASURED_M_SUPPORT_AND_RMS')
    expected={'issue_ns':([TRAIN_ROWS],'<i8'),'source_rows':([TRAIN_ROWS],'<i8'),
        'issue_close_price':([TRAIN_ROWS],'<f8'),'net_change_bps':([TRAIN_ROWS,288],'<f8'),'net_price_known':([TRAIN_ROWS,288],'|b1')}
    headers=task['array_headers'];need(type(headers)is dict and set(headers)==set(expected),'FIVE_PRICE_HEADERS')
    for key,(shape,dtype)in expected.items():
        h=headers[key];need(h['shape']==shape and h['dtype']==dtype and type(h['sha256'])is str
            and re.fullmatch('[0-9a-f]{64}',h['sha256']),'PRICE_HEADER:'+key)
    return spec


def _source(plan,scope):
    owners=plan['source_owners'];paths=scope['source_owner_paths']
    need(type(owners)is dict and SOURCE_REQUIRED<=set(owners)and type(paths)is list and len(set(paths))==len(paths)
         and set(owners)==set(paths)and type(plan['source_owner_count'])is int
         and plan['source_owner_count']==scope['source_owner_count']==len(owners),'EXACT_SOURCE_CLOSURE')
    for key,value in owners.items():
        need(type(key)is str and not Path(key).is_absolute()and str(Path(key))==key and '..'not in Path(key).parts
             and type(value)is str and re.fullmatch('[0-9a-f]{64}',value),'TYPED_SOURCE_OWNER')
    operator=typed_ref(plan['operator']);qref=typed_ref(plan['source_qualification'])
    need(operator=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}
         and Path(qref['path']).parent==EVIDENCE and Path(qref['path']).suffix=='.json','EXACT_OPERATOR_Q_PATH')
    q=read_ref(qref)
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['source_commit']==plan['source_commit']
         and q['scope_authorization']==SCOPE and q['operator']==operator and q['source_owner_scopes'][SCHEMA]==owners,'AUTHENTIC_SOURCE_Q')


def launch_facts(path,sha256):
    typed_ref(SCOPE)  # None is deliberately unbound; never substitute a guessed SHA.
    plan=read_plan(path,sha256);role=plan.get('role');price_fact_role_limits(role);name=NAMES[role];root=EVIDENCE/name
    need(is_price_fact(plan)and plan.get('schema_version')==SCHEMA and plan.get('kind')==MODEL_FUNCTION
         and plan.get('name')==name and plan.get('stage')==name.lower()and Path(path)==EVIDENCE/(name+'_PLAN.json')
         and plan.get('output_root')==str(root)and plan.get('profile')==MODEL_FUNCTION+('_data_cpu_v1'if role=='data'else'_initial_cuda_v1')
         and type(plan.get('max_invocations'))is int and plan['max_invocations']==1,'EXACT_PLAN_IDENTITY')
    inputs=plan['inputs'];need(type(inputs)is dict and set(inputs)==(DATA_INPUTS if role=='data'else INITIAL_INPUTS)
         and inputs['scope_authorization']==SCOPE,'EXACT_INPUT_ROLES')
    for value in inputs.values():
        typed_ref(value);p=Path(value['path']);need(p.is_file()and not p.is_symlink()and p.resolve()==p,'PHYSICAL_INPUT_METADATA')
    binary={key for key,v in inputs.items()if Path(v['path']).suffix!='.json'}
    need(binary==({'raw_tape','target_arrays','direction_path_target_arrays'}if role=='data'else
         {'feature_archive','target_arrays','direction_path_target_arrays','price_fact_target_arrays'})
         and all(Path(inputs[key]['path']).suffix=='.npz'for key in binary),'NO_WEIGHTS_OR_UNBOUND_PAYLOAD')
    scope=read_ref(SCOPE)
    need(scope['schema']==SCHEMA and scope['model_function']==MODEL_FUNCTION and scope['raw_scalar_outputs']==7250
         and scope['roles']==['data','initial']and scope['names']==DATA_INITIAL_NAMES and scope['TRAIN_rows']==TRAIN_ROWS
         and scope['source_preparation_authorized']is scope['source_only_not_job_admission']is True
         and all(scope[k]is False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')),'SOURCE_ONLY_SCOPE')
    need(set(scope['base_data'])==DATA_INPUTS-{'scope_authorization'}
         and all(inputs[k]==value for k,value in scope['base_data'].items()if k in inputs),'EXACT_QUALIFIED_BASE_INPUTS')
    _base_provenance(plan,scope);_source(plan,scope)
    if role=='initial':
        data=EVIDENCE/NAMES['data'];leaves={'data_result':'RESULT.json','data_terminal':'TERMINAL.json','data_qualification':'DATA_QUALIFICATION.json',
            'price_fact_target_arrays':'PRICE_FACT_TARGETS.npz','price_fact_target_certificate':'PRICE_FACT_TARGET_CERTIFICATE.json',
            'price_fact_task_contract':'PRICE_FACT_TASK_CONTRACT.json','price_fact_fit_statistics':'PRICE_FACT_FIT_STATISTICS.json'}
        need(all(inputs[k]['path']==str(data/leaf)for k,leaf in leaves.items()),'OWN_PRICE_DATA_PATHS')
        result=read_ref(inputs['data_result']);terminal=read_ref(inputs['data_terminal']);spec=require_model_contract(plan['metadata']['model_contract'])
        need(result['complete']is result['data_qualified']is result['model_ready']is True
             and result['model_contract']==spec and result['training_performed']is False
             and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
             and terminal['result']==inputs['data_result']and terminal['claim']==result['claim']
             and all(inputs[k]==v for k,v in result['outputs'].items()),'OWN_ACTUAL_PRICE_DATA_FACTORY')
        normal=read_ref(inputs['normalization']);binding=read_ref(inputs['input_binding']);population=normal['fit_population']
        need(binding==spec['input_binding']and normal['contract_sha256']==spec['input_normalization_sha256']
             and population['issue_rows']==spec['FIT_rows']and population['cutoff_ns']==spec['fit_cutoff_ns']
             and population['selected_issue_ns_sha256']==spec['FIT_issue_ns_sha256']
             and population['selected_source_rows_sha256']==spec['FIT_source_rows_sha256'],'EXACT_FROZEN_INPUT_NORMALIZATION')
        reference=read_ref(inputs['recipe_reference'])
        need(all(inputs[k]==reference['inputs'][k]for k in('feature_archive','feature_snapshot')),'EXACT_FEATURE_CACHE')
        need(type(plan['metadata']['runtime'])is dict,'INITIAL_RUNTIME_METADATA')
    old.joint_batch_support(plan['metadata']['batch_support'])
    profile=execution_profile(role)
    need(plan['execution']==profile and all(type(plan['execution'][k])is int for k,v in profile.items()if type(v)is int)
         and type(plan['execution']['cpu_affinity'])is list and all(type(v)is int for v in plan['execution']['cpu_affinity'])
         and plan['limits']==price_fact_role_limits(role)and all(type(v)is int for v in plan['limits'].values())
         and plan['output_names']==output_names(role)and plan['physical_io']==price_fact_physical_io(plan)
         and type(plan['physical_io']['total_payload_opens'])is int and all(type(v)is int for v in plan['physical_io']['per_path_open_counts'].values())
         and plan['recipe']==scope['recipe']==RECIPE and plan['architecture']==scope['architecture'],'EXACT_RESOURCES_RECIPE_IO_COUNTS')
    need(all(plan.get(k)is False for k in NO_AUTHORITY)and 'training_order_identity'not in plan,'ZERO_TRAINING_TEST_TRADING_AUTHORITY')
    need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FRESH_OWN_OUTPUT_ROOT')
    return {'role':role,'name':name,'output_root':str(root),'execution':profile}


def environment_binding(path,sha256,role,execution):
    need(execution==execution_profile(role),'EXACT_ENVIRONMENT_PROFILE')
    return old.direction_path_environment_binding(path,sha256,role,execution)


def _source_backup(gate,plan,binding):
    need(gate['SOURCE_backup_verified']is True,'SOURCE_PHYSICAL_PROOF_REQUIRED')
    pair=gate['SOURCE_backup'];manifest,receipt=(read_ref(pair[k])for k in('manifest','receipt'))
    need(manifest['run_id']==receipt['run_id']==plan['name']and manifest['label']==receipt['label']=='SOURCE'
         and manifest['plan']==receipt['plan']and receipt['manifest_sha256']==pair['manifest']['sha256']
         and receipt['members_verified']==len(manifest['files'])and type(receipt['members_verified'])is int
         and all(receipt[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback')),'OWN_AUTHENTIC_MAC_SOURCE')
    authority_ref=typed_ref(manifest['plan']);authority=read_ref(authority_ref)
    need(authority_ref['path']==str(EVIDENCE/(plan['name']+'_BACKUP_PLAN.json'))
         and authority['execution_plan']==binding and authority['name']==authority['run_id']==plan['name']
         and authority['role']==plan['role']and authority['model_function']==MODEL_FUNCTION
         and authority['source_commit']==plan['source_commit']and authority['source_qualification']==plan['source_qualification'],'SOURCE_BACKUP_AUTHORITY_EXECUTION_BINDING')
    members={(typed_ref({'path':v['path'],'sha256':v['sha256']})['path'],v['sha256'])for v in manifest['files']}
    need(len(members)==len(manifest['files']),'UNIQUE_SOURCE_MEMBERS')
    required=[binding,plan['operator'],plan['source_qualification'],*[{'path':str(REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]]
    need(all((v['path'],v['sha256'])in members for v in required),'SOURCE_COVERS_EXACT_PLAN_Q_ALL_OWNERS')


def require_execution(path,sha256,role,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None,trainer_check=None,power_check=None):
    facts=launch_facts(path,sha256);plan=read_plan(path,sha256);args=sys.argv if argv is None else argv
    preflight=args[-1:]==['--preflight'];expected_args=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(type(role)is str and role==facts['role']and Path(Path.cwd()if cwd is None else cwd)==REPO
         and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
         and len(args)==len(expected_args)+1 and Path(args[0])==REPO/WORKER and Path(args[0]).resolve()==REPO/WORKER
         and args[1:]==expected_args,'EXACT_CLI')
    b=bound_metadata;binding={'path':str(path),'sha256':sha256}
    need(type(b)is dict and b.get('plan')==binding and b.get('plan_value')==plan and b.get('preflight')is preflight
         and b.get('output_root')==facts['output_root']and type(b.get('policy'))is dict and type(b.get('documents'))is dict
         and type(b.get('payload_guard'))is dict and b['payload_guard'].get('physical_payload_opens')=={},'ZERO_PAYLOAD_INSPECTED_METADATA')
    policy=read_ref(b['policy']);gate=policy[plan['stage']]
    need(all(policy.get(k)is False for k in FLAGS)and gate['plan']==binding and gate['source_qualification']==plan['source_qualification']
         and all(gate[k]is False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
         and gate['status']==('PREPARED_NOT_ADMITTED'if preflight else'ADMITTED_ONE_USE')
         and gate['execution_authorized']is(not preflight)
         and all(type(gate[k])is int and gate[k]==v for k,v in {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0 if preflight else 1}.items()),'EXACT_CLOSED_GLOBAL_AUTHORITY')
    if not preflight:_source_backup(gate,plan,binding)
    env=os.environ if environ is None else environ;expected=environment_binding(path,sha256,role,facts['execution'])
    need(all(env.get(k)==v for k,v in expected.items())and all(not k.startswith(PREFIX)or k in expected for k in env)
         and all(v in('false','')for k,v in env.items()if k.startswith('GX1_NATIVE_')and not k.startswith(PREFIX)),'EXACT_PROTECTED_ENVIRONMENT')
    if role=='data':
        proof=guards.require_capped_cpu_audit_execution();old.require_first_side_data_kernel(proof);guards.require_capped_lock_ancestry()
        return {'role':role,'preflight':preflight,'execution':proof,'training_authority_granted':False,
            'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}
    live,recorded=b.get('live_runtime'),plan['metadata']['runtime']
    need(type(live)is dict and set(live)==set(recorded)and all(live[k]==recorded[k]for k in recorded if k!='observed_utc'),'EXACT_LIVE_RUNTIME')
    proof=(trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power=(power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(type(power)is dict and power.get('exact_power_verified_before_NN')is True
         and type(power.get('target_power_limit_w'))is int and power['target_power_limit_w']==200,'SIGNED_NVML_200W_BEFORE_NN')
    return {**proof,'role':role,'plan':binding,'preflight':preflight,'execution':facts['execution'],'power_proof':power,
        'initial_baseline_authority_granted':not preflight,'training_authority_granted':False,
        'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}


def training_launch_facts(*args,**kwargs):
    need(False,'TRAINING_UNQUALIFIED_NO_ACTUAL_PRICE_DATA_MODEL_M_SOURCE_SCOPE')
