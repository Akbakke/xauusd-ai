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
import stat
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
NAMES={'data':'M5_PRICE_FACT_FULL_DAY_DATA_20261210_001','initial':'M5_PRICE_FACT_FULL_DAY_INITIAL_20261211_001',
    'warm':'M5_PRICE_FACT_FULL_DAY_WARM_20261211_004','cold':'M5_PRICE_FACT_FULL_DAY_COLD_20261211_004',
    'scientific':'M5_PRICE_FACT_FULL_DAY_SCI_20261211_001'}
DATA_INITIAL_NAMES={k:NAMES[k]for k in('data','initial')}
TRAINING_NAMES={k:NAMES[k]for k in('warm','cold','scientific')}
# Root binds the immutable source scope only after source/CPU qualification.
SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_PRICE_FACT_FULL_DAY_SOURCE_20261211_002_SCOPE.json', 'sha256': 'd07d5a6b17f85485a315cf8225415ee082abc4f7950681a7ff3be4f6dec82c66'}
TRAINING_SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_PRICE_FACT_FULL_DAY_TRAIN_SOURCE_20261211_004_SCOPE.json', 'sha256': '7f340699975c81b5b431b6afedf996727118df7364341d690c2a552c0fab4a57'}
TRAINING_ROLES=('warm','cold')
WARM_COLD_NAMES={role:NAMES[role]for role in TRAINING_ROLES}
TRAINING_GUARD_PATH=EVIDENCE/'gx1_price_fact_training_execution_20261211_004.py'
# Scientific metadata stays closed until measured timing and its own source scope are bound.
SCI_SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_PRICE_FACT_FULL_DAY_SCI_SOURCE_SCOPE_20261211_001.json', 'sha256': 'f4c226b0fd556fb7e16729257605e6a5ba72d263c6ab2bfdf92a1808c6f38b39'}
SCI_NAME=NAMES['scientific']
SCI_GUARD_PATH=EVIDENCE/'gx1_price_fact_scientific_execution_20261211_001.py'
ABLATION_TRAINING_NAMES={
    'warm':'M5_PRICE_FACT_AUX0_WARM_20261212_001',
    'cold':'M5_PRICE_FACT_AUX0_COLD_20261212_001',
    'scientific':'M5_PRICE_FACT_AUX0_SCI_20261212_001',
}
ABLATION_TRAINING_OBJECTIVE={'auxiliary_loss_weight':0.0}
ABLATION_TRAINING_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_WARM_COLD_SOURCE_SCOPE_20261212_001.json'
ABLATION_SCI_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_SCI_SOURCE_SCOPE_20261212_001.json'
ABLATION_TRAINING_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_training_execution_20261212_001.py'
ABLATION_SCI_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_scientific_execution_20261212_001.py'
ABLATION_SCI_002_NAME='M5_PRICE_FACT_AUX0_SCI_20261212_002'
ABLATION_SCI_002_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_SCI_SOURCE_SCOPE_20261212_002.json'
ABLATION_SCI_002_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_scientific_execution_20261212_002.py'
ABLATION_SCI_003_NAME='M5_PRICE_FACT_AUX0_SCI_20261212_003'
ABLATION_SCI_003_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_SCI_SOURCE_SCOPE_20261212_003.json'
ABLATION_SCI_003_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_scientific_execution_20261212_003.py'
ABLATION_SCI_004_NAME='M5_PRICE_FACT_AUX0_SCI_20261212_004'
ABLATION_SCI_004_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_SCI_SOURCE_SCOPE_20261212_004.json'
ABLATION_SCI_004_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_scientific_execution_20261212_004.py'
ABLATION_SCI_005_NAME='M5_PRICE_FACT_AUX0_SCI_20261212_005'
ABLATION_SCI_005_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_SCI_SOURCE_SCOPE_20261212_005.json'
ABLATION_SCI_005_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_scientific_execution_20261212_005.py'
LOCAL_ARCHIVE_OPERATOR_PATH=EVIDENCE/'gx1_verified_local_archive_20261212_001.py'
LOCAL_ARCHIVE_RECEIPT_SCHEMA='gx1_verified_local_archive_receipt_v1'
CALENDAR_ORDER_NAME='M5_PRICE_FACT_AUX0_ORDER_20261213_001'
CENTERED_UP_SCI_NAME='M5_PRICE_FACT_AUX0_CENTERED_UP_SCI_20261215_001'
CENTERED_UP_SCI_SCOPE_PATH=EVIDENCE/(CENTERED_UP_SCI_NAME+'_SOURCE_SCOPE.json')
CENTERED_UP_ROUTING_ID='mixed_known_nonzero_B96_centered_up_weight_hidden_v1'
ABLATION_SCI_NAMES=(ABLATION_TRAINING_NAMES['scientific'],ABLATION_SCI_002_NAME,ABLATION_SCI_003_NAME,
    ABLATION_SCI_004_NAME,ABLATION_SCI_005_NAME,CALENDAR_ORDER_NAME,CENTERED_UP_SCI_NAME)
ABLATION_COLD_RECOVERY_NAME='M5_PRICE_FACT_AUX0_COLD_20261212_002'
ABLATION_COLD_RECOVERY_SCOPE_PATH=EVIDENCE/'M5_PRICE_FACT_AUX0_COLD_RECOVERY_SOURCE_SCOPE_20261212_002.json'
ABLATION_COLD_RECOVERY_GUARD_PATH=EVIDENCE/'gx1_price_fact_aux0_cold_recovery_execution_20261212_002.py'
COLD_RECOVERY_REQUIRED_SOURCE_DELTAS={
    'gx1/audit/native_future_state_training_v1.py',
    'gx1/audit/native_m5_price_fact_study_v1.py',
    'gx1/contracts/native_m5_price_fact_execution_v1.py',
    'scripts/gx1_capped_run.sh',
}
COLD_RECOVERY_ALLOWED_SOURCE_DELTAS=COLD_RECOVERY_REQUIRED_SOURCE_DELTAS|{
    'docs/NATIVE_LEARNING.md',
    'scripts/collect_gx1_handover_readonly.py',
    'tests/test_gx1_capped_run_contract.py',
    'tests/test_native_future_state_training_v1.py',
    'tests/test_native_future_state_bias_suffix_guard_v1.py',
    'tests/test_native_future_state_training_optimizer_membership_v1.py',
    'tests/test_native_m5_price_fact_study_v1.py',
    'tests/test_native_m5_price_fact_training_execution_v1.py',
}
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
        require_initial_report_scope(plan)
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
    need(all(plan.get(k)is False for k in NO_AUTHORITY)
        and not {'training_order_identity','up_gradient_routing'}&set(plan),'ZERO_TRAINING_TEST_TRADING_AUTHORITY')
    need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FRESH_OWN_OUTPUT_ROOT')
    return {'role':role,'name':name,'output_root':str(root),'execution':profile}


def environment_binding(path,sha256,role,execution):
    need(execution==execution_profile(role),'EXACT_ENVIRONMENT_PROFILE')
    return old.direction_path_environment_binding(path,sha256,role,execution)


def validate_local_archive_receipt(receipt,manifest,manifest_ref,*,run_id,label,authority):
    """Validate the exact, independently read-back archive on local 3090 storage."""
    need(type(run_id)is str and re.fullmatch('[A-Z][A-Z0-9_]+',run_id)
        and label in ('SOURCE','FINAL'),'LOCAL_ARCHIVE_RUN_AND_LABEL')
    manifest_ref=typed_ref(manifest_ref);authority=typed_ref(authority)
    need(manifest_ref['path']==str(EVIDENCE/(run_id+'_'+label+'_MANIFEST.json'))
        and authority['path']==str(EVIDENCE/(run_id+'_BACKUP_PLAN.json'))
        and read_ref(manifest_ref)==manifest,'LOCAL_ARCHIVE_MANIFEST_AND_AUTHORITY')
    need(type(receipt)is dict and receipt.get('schema_version')==LOCAL_ARCHIVE_RECEIPT_SCHEMA
        and receipt.get('storage_scope')=='local_3090'
        and all(receipt.get(key)is True for key in ('fsync','independent_member_readback'))
        and all(receipt.get(key)is False for key in ('separate_mac_disk','F_FULLFSYNC','outbound_transfer')),
        'LOCAL_ARCHIVE_RECEIPT_SCHEMA')
    files=manifest.get('files')
    need(type(files)is list and files and manifest.get('run_id')==receipt.get('run_id')==run_id
        and manifest.get('label')==receipt.get('label')==label
        and manifest.get('plan')==receipt.get('plan')==authority
        and receipt.get('manifest_sha256')==manifest_ref['sha256']
        and type(receipt.get('members_verified'))is int and receipt['members_verified']==len(files),
        'LOCAL_ARCHIVE_EXACT_MANIFEST_BINDING')
    archive=EVIDENCE/(run_id+'_'+label+'_ARCHIVE.tar.gz')
    archive_bytes=receipt.get('archive_bytes');archive_sha=receipt.get('archive_sha256')
    need(receipt.get('archive_path')==str(archive) and type(archive_bytes)is int and archive_bytes>0
        and type(archive_sha)is str and re.fullmatch('[0-9a-f]{64}',archive_sha)
        and archive.is_file() and not archive.is_symlink() and archive.resolve()==archive,
        'LOCAL_ARCHIVE_CANONICAL_PHYSICAL_FILE')
    def identity(info):
        return (info.st_dev,info.st_ino,info.st_mode,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
    before_path=archive.stat(follow_symlinks=False)
    descriptor=os.open(archive,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(descriptor,'rb')as source:
        before=os.fstat(source.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size==archive_bytes
            and identity(before)==identity(before_path),'LOCAL_ARCHIVE_PHYSICAL_SIZE_AND_IDENTITY')
        digest=hashlib.sha256()
        for block in iter(lambda:source.read(1024*1024),b''):
            digest.update(block)
        after=os.fstat(source.fileno())
        need(digest.hexdigest()==archive_sha and identity(after)==identity(before)
            ==identity(archive.stat(follow_symlinks=False)),'LOCAL_ARCHIVE_SHA_AND_BOOKEND')


def _source_backup(gate,plan,binding):
    need(gate['SOURCE_backup_verified']is True,'SOURCE_PHYSICAL_PROOF_REQUIRED')
    pair=gate['SOURCE_backup'];manifest,receipt=(read_ref(pair[k])for k in('manifest','receipt'))
    local=plan.get('name')==ABLATION_SCI_005_NAME
    if local:
        scope_ref,scope=ablation_training_scope(plan)
        q=read_ref(plan['source_qualification'])
        operator=typed_ref(scope['local_archive_operator'])
        owner=Path(operator['path'])
        need(scope['storage_scope']==q['storage_scope']=='local_3090'
            and q['scope_authorization']==scope_ref and q['source_commit']==plan['source_commit']
            and q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
            and operator==q['private_operators']['local_archive_operator']==q['local_archive_operator']
            and receipt.get('archive_operator')==operator
            and owner==LOCAL_ARCHIVE_OPERATOR_PATH and owner.is_file() and not owner.is_symlink()
            and owner.resolve()==owner and hashlib.sha256(owner.read_bytes()).hexdigest()==operator['sha256'],
            'EXACT_QUALIFIED_SCI005_LOCAL_ARCHIVE_OPERATOR')
    else:
        need(manifest['run_id']==receipt['run_id']==plan['name']and manifest['label']==receipt['label']=='SOURCE'
             and manifest['plan']==receipt['plan']and receipt['manifest_sha256']==pair['manifest']['sha256']
             and receipt['members_verified']==len(manifest['files'])and type(receipt['members_verified'])is int
             and all(receipt[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback')),'OWN_AUTHENTIC_MAC_SOURCE')
    authority_ref=typed_ref(manifest['plan']);authority=read_ref(authority_ref)
    need(authority_ref['path']==str(EVIDENCE/(plan['name']+'_BACKUP_PLAN.json'))
         and authority['execution_plan']==binding and authority['name']==authority['run_id']==plan['name']
         and authority['role']==plan['role']and authority['model_function']==MODEL_FUNCTION
         and authority['source_commit']==plan['source_commit']and authority['source_qualification']==plan['source_qualification'],'SOURCE_BACKUP_AUTHORITY_EXECUTION_BINDING')
    if local:
        need(authority['storage_scope']=='local_3090'and authority['local_archive_operator']==operator,
            'SCI005_LOCAL_BACKUP_AUTHORITY_STORAGE')
        validate_local_archive_receipt(receipt,manifest,pair['manifest'],run_id=plan['name'],
            label='SOURCE',authority=authority_ref)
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


def is_price_training(plan):
    return (type(plan)is dict and plan.get('schema_version')==TRAINING_SCHEMA
        and plan.get('model_function')==MODEL_FUNCTION and plan.get('role')in TRAINING_ROLES)


def is_ablation_cold_recovery(plan):
    return (is_price_training(plan) and plan['role']=='cold'
        and plan.get('name')==ABLATION_COLD_RECOVERY_NAME)


def is_ablation_training(plan):
    if is_ablation_cold_recovery(plan):
        return True
    if not (is_price_fact(plan)and plan.get('schema_version')==TRAINING_SCHEMA):
        return False
    role=plan.get('role')
    return type(role)is str and role in ABLATION_TRAINING_NAMES and (
        plan.get('name')==ABLATION_TRAINING_NAMES[role]
        or role=='scientific' and plan.get('name')in ABLATION_SCI_NAMES)


def _ablation_scientific_paths(name):
    return {
        ABLATION_TRAINING_NAMES['scientific']:(ABLATION_SCI_SCOPE_PATH,ABLATION_SCI_GUARD_PATH),
        ABLATION_SCI_002_NAME:(ABLATION_SCI_002_SCOPE_PATH,ABLATION_SCI_002_GUARD_PATH),
        ABLATION_SCI_003_NAME:(ABLATION_SCI_003_SCOPE_PATH,ABLATION_SCI_003_GUARD_PATH),
        ABLATION_SCI_004_NAME:(ABLATION_SCI_004_SCOPE_PATH,ABLATION_SCI_004_GUARD_PATH),
        ABLATION_SCI_005_NAME:(ABLATION_SCI_005_SCOPE_PATH,ABLATION_SCI_005_GUARD_PATH),
    }[name]


def _require_ablation_training_objective(value):
    need(type(value)is dict and set(value)==set(ABLATION_TRAINING_OBJECTIVE),'EXACT_ABLATION_TRAINING_OBJECTIVE')
    weight=value['auxiliary_loss_weight']
    need(type(weight)is float and weight==ABLATION_TRAINING_OBJECTIVE['auxiliary_loss_weight']
        and math.copysign(1.,weight)==1.,'EXACT_ABLATION_AUXILIARY_LOSS_WEIGHT')
    return weight


def training_auxiliary_loss_weight(plan):
    """Read the canonical method component of a price training plan."""
    _require_training_gradient_routing(plan)
    if is_ablation_training(plan):
        need(plan.get('recipe')==RECIPE,'EXACT_ABLATION_BASE_RECIPE')
        need(is_ablation_cold_recovery(plan)==('cold_recovery'in plan),'EXACT_ABLATION_COLD_RECOVERY_IDENTITY')
        return _require_ablation_training_objective(plan.get('training_objective'))
    need(is_price_fact(plan)and plan.get('schema_version')==TRAINING_SCHEMA
        and type(plan.get('role'))is str and plan['role']in TRAINING_NAMES
        and plan.get('name')==TRAINING_NAMES[plan['role']]and plan.get('recipe')==RECIPE
        and not {'training_objective','cold_recovery'}&set(plan),'ORIGINAL_TRAINING_OBJECTIVE')
    return 1.0


def ablation_training_scope(plan):
    """Read the pinned scope by exact plan SHA, before any private import."""
    need(is_ablation_training(plan),'EXACT_ABLATION_TRAINING_PLAN')
    weight=training_auxiliary_loss_weight(plan)
    scientific=plan['role']=='scientific'
    recovery=is_ablation_cold_recovery(plan)
    centered=is_centered_up_scientific(plan)
    if centered:
        expected_path=CENTERED_UP_SCI_SCOPE_PATH
    elif recovery:
        expected_path=ABLATION_COLD_RECOVERY_SCOPE_PATH
    elif scientific:
        expected_path,_=_ablation_scientific_paths(plan['name'])
    else:
        expected_path=ABLATION_TRAINING_SCOPE_PATH
    scope_ref=typed_ref(plan['inputs']['scope_authorization'])
    need(scope_ref['path']==str(expected_path),'EXACT_ABLATION_TRAINING_SCOPE_PATH')
    if centered:
        from gx1.contracts import native_m5_price_fact_centered_up_execution_v1 as centered_up
        qualified_ref,scope=centered_up.scope(plan)
        need(qualified_ref==scope_ref and scope.get('up_gradient_routing')==CENTERED_UP_ROUTING_ID,
            'EXACT_CENTERED_UP_SCOPE_ROUTING')
    else:
        scope=read_ref(scope_ref)
    roles=(plan['role'],) if scientific or recovery else TRAINING_ROLES
    names={plan['role']:plan['name']} if scientific or recovery else {
        role:ABLATION_TRAINING_NAMES[role]for role in roles}
    closed=('execution_authorized','genuine_payload_reads_authorized',
        'genuine_native_model_or_optimizer_work_authorized','training_authorized',
        'bounded_optimizer_updates_authorized','scientific_fit_authorized','heavy_payload_authorized',
        'TEST_authorized','TEST_read_allowed','M1_used','GC_used',
        'Entry_Exit_broker_orders_spending_promotion_authority')
    need(scope.get('schema')==TRAINING_SCHEMA and scope.get('model_function')==MODEL_FUNCTION
        and scope.get('raw_scalar_outputs')==7250 and scope.get('roles')==list(roles)
        and scope.get('names')==names
        and scope.get('recipe')==plan['recipe']
        and scope.get('source_only_not_job_admission')is scope.get('source_preparation_authorized')is True
        and all(scope.get(key)is False for key in closed),'EXACT_ABLATION_SOURCE_ONLY_SCOPE')
    need(_require_ablation_training_objective(scope.get('training_objective'))==weight,'EXACT_ABLATION_PLAN_SCOPE_OBJECTIVE')
    return scope_ref,scope


def training_role_limits(role,support):
    if role=='scientific':
        value=old.direction_path_training_limits(role,support)
        value.update(price_fact_target_archive_decodes=1,price_fact_target_arrays_decoded=5,initial_prediction_arrays_decoded=16,score_calls=5)
        return value
    need(role in TRAINING_ROLES,'WARM_COLD_ONLY_NO_SCI_DEV')
    # All3694 base6386 batches have observed support. Those labels remain a
    # subset of7250; price support cannot remove a supported base batch.
    value=old.direction_path_training_limits(role,support)
    value.update(price_fact_target_archive_decodes=1,price_fact_target_arrays_decoded=5,initial_prediction_arrays_decoded=16)
    return value


def training_output_names(role):
    if role=='scientific':return sorted(old.direction_path_training_output_names(role)+list(PRICE_REPORTS.values()))
    need(role in TRAINING_ROLES,'WARM_COLD_ONLY_NO_SCI_DEV')
    return old.direction_path_training_output_names(role)


def training_physical_io(plan):
    need(is_price_training(plan)or is_price_scientific(plan),'WARM_COLD_ONLY_NO_SCI_DEV')
    _require_training_gradient_routing(plan)
    role=plan['role']
    name=plan['name'] if is_ablation_training(plan) else TRAINING_NAMES[role]
    need(plan.get('name')==name and plan.get('output_root')==str(EVIDENCE/name),'TRAINING_IO_IDENTITY')
    paths={plan['inputs'][key]['path']:opens for key,opens in(('feature_archive',4),('target_arrays',3),
        ('direction_path_target_arrays',3),('price_fact_target_arrays',3),('initial_prediction',3))}
    if role=='cold':paths[plan['inputs']['warm_checkpoint']['path']]=4
    for label in old.training_checkpoint_names(role,RECIPE):paths[str(EVIDENCE/name/(label+'.pt'))]=2
    if role=='scientific':paths[str(EVIDENCE/name/'TRAIN_FINAL.npz')]=3
    need(len(paths)==5+int(role=='cold')+int(role=='scientific')+len(old.training_checkpoint_names(role,RECIPE)),'DISTINCT_TRAINING_PAYLOADS')
    return {'per_path_open_counts':paths,'total_payload_opens':sum(paths.values())}


def _training_guard(plan):
    """One source-qualified private WARM/COLD guard; no scope is admitted here."""
    import importlib.util
    need(type(TRAINING_SCOPE)is dict,'TRAINING_SCOPE_UNBOUND')
    typed_ref(TRAINING_SCOPE);scope=read_ref(TRAINING_SCOPE);binding=typed_ref(scope['private_training_guard_source'])
    q=read_ref(plan['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['scope_authorization']==TRAINING_SCOPE
        and q['source_commit']==plan['source_commit']and q['source_owner_scopes'][TRAINING_SCHEMA]==plan['source_owners']
        and q['private_operators']['training_execution_guard']==binding,'PRIVATE_TRAINING_GUARD_SOURCE_Q_BEFORE_IMPORT')
    p=Path(binding['path'])
    need(p==TRAINING_GUARD_PATH and p.is_file()and not p.is_symlink()and p.resolve()==p,'EXACT_PRIVATE_TRAINING_GUARD')
    def sha():return hashlib.sha256(p.read_bytes()).hexdigest()
    need(sha()==binding['sha256'],'PRIVATE_TRAINING_GUARD_SHA_BEFORE_IMPORT')
    module_spec=importlib.util.spec_from_file_location('_gx1_price_fact_qualified_warm_cold_guard',p)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    need(sha()==binding['sha256']and module.TRAINING_SCOPE==TRAINING_SCOPE
        and module.SCHEMA==TRAINING_SCHEMA and module.NAMES==WARM_COLD_NAMES,'PRIVATE_TRAINING_GUARD_IMPORT_BOOKEND')
    return module


def validate_ablation_cold_recovery(plan,scope,q):
    """Authenticate a failed consumer and its separate, preserved WARM producer."""
    need(is_ablation_cold_recovery(plan),'EXACT_ABLATION_COLD_RECOVERY_PLAN')
    recovery=plan['cold_recovery'];inputs=plan['inputs']
    need(type(recovery)is dict and set(recovery)=={'warm_producer_plan','failed_cold_plan','failed_cold_terminal'}
        and recovery==scope.get('cold_recovery')==q.get('cold_recovery')
        and recovery['warm_producer_plan']==inputs['warm_plan'],'EXACT_COLD_RECOVERY_REFERENCES')
    warm_name=ABLATION_TRAINING_NAMES['warm'];failed_name=ABLATION_TRAINING_NAMES['cold']
    paths={'warm_producer_plan':EVIDENCE/(warm_name+'_PLAN.json'),
        'failed_cold_plan':EVIDENCE/(failed_name+'_PLAN.json'),
        'failed_cold_terminal':EVIDENCE/failed_name/'TERMINAL.json'}
    need(all(typed_ref(recovery[key])['path']==str(path)for key,path in paths.items()),'COLD_RECOVERY_ORIGINAL_PATHS')
    warm,failed,terminal=(read_ref(recovery[key])for key in paths)
    need(all(typed_ref(inputs['warm_'+key])['path']==str(EVIDENCE/warm_name/(key.upper()+'.json'))
         for key in ('result','terminal'))
        and typed_ref(inputs['warm_checkpoint'])['path']==str(EVIDENCE/warm_name/'CURSOR001.pt'),
        'COLD_RECOVERY_AUTHENTIC_WARM_NAMESPACE')
    warm_result,warm_terminal=(read_ref(inputs['warm_'+key])for key in ('result','terminal'))
    need(warm['name']==warm_name and failed['name']==failed_name
        and warm['role']=='warm' and failed['role']=='cold'
        and training_auxiliary_loss_weight(warm)==training_auxiliary_loss_weight(failed)==0.0
        and warm['source_commit']==failed['source_commit']!=plan['source_commit']
        and warm['source_qualification']==failed['source_qualification']
        and warm['source_owners']==failed['source_owners'],'COLD_RECOVERY_ORIGINAL_SOURCE_IDENTITIES')
    warm_q=read_ref(warm['source_qualification'])
    need(warm_q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
        and warm_q['source_commit']==warm['source_commit']
        and warm_q['scope_authorization']==warm['inputs']['scope_authorization']==failed['inputs']['scope_authorization']
        and warm_q['source_owner_scopes'][TRAINING_SCHEMA]==warm['source_owners']
        and warm_q['operator']==warm['operator'],'COLD_RECOVERY_ORIGINAL_SOURCE_QUALIFICATION')
    need(set(inputs)==set(failed['inputs'])
        and all(inputs[k]==failed['inputs'][k]for k in inputs if k!='scope_authorization')
        and all(inputs[k]==v for k,v in warm['inputs'].items()if k!='scope_authorization')
        and all(warm[k]==failed[k]==plan[k]for k in ('architecture','recipe','training_objective'))
        and all(warm['metadata'][k]==failed['metadata'][k]==plan['metadata'][k]for k in ('model_contract','batch_support')),
        'COLD_RECOVERY_MATCHED_WARM_AND_FAILED_INPUTS')
    need(warm_terminal['status']=='COMPLETE' and type(warm_terminal['exit_code'])is int and warm_terminal['exit_code']==0
        and warm_terminal['plan']==warm_result['plan']==inputs['warm_plan']
        and warm_terminal['claim']==warm_result['claim'] and warm_terminal['result']==inputs['warm_result']
        and warm_terminal['source_unchanged'] is True and warm_result['complete'] is True
        and warm_result['test_data_used'] is warm_terminal['test_data_used'] is False
        and warm_result['trajectory']['source_owners']==warm['source_owners']
        and warm_result['checkpoints']['CURSOR001']['checkpoint']==inputs['warm_checkpoint'],
        'COLD_RECOVERY_COMPLETE_ORIGINAL_WARM')
    need(terminal['plan']==recovery['failed_cold_plan'] and terminal['status']=='FAILED_CONSUMED'
        and type(terminal['exit_code'])is int and terminal['exit_code']==1
        and terminal['test_data_used']is False and terminal['error']=='NATIVE_FUTURE_TRAIN_CHECKPOINT_READOUT_STEP_POSITION'
        and type(terminal['counts']['checkpoint_loads'])is int and terminal['counts']['checkpoint_loads']==1
        and all(type(terminal['counts'][key])is int and terminal['counts'][key]==0 for key in
            ('model_restores','NN_forwards','backward_calls','optimizer_updates','checkpoint_writes','TEST_rows')),
        'COLD_RECOVERY_EXACT_PRE_RESTORE_FAILED_TERMINAL')
    failed_claim=terminal['claim']
    need(typed_ref(failed_claim)['path']==str(EVIDENCE/failed_name/'CLAIM.json'),
        'COLD_RECOVERY_FAILED_CLAIM_PATH')
    claim=read_ref(failed_claim)
    need(claim['plan']==recovery['failed_cold_plan'] and claim['role']=='cold','COLD_RECOVERY_FAILED_CLAIM')
    before,after=warm['source_owners'],plan['source_owners']
    need(set(before)==set(after),'COLD_RECOVERY_SAME_SOURCE_OWNER_CLOSURE')
    deltas={key:{'before':before[key],'after':after[key]} for key in before if before[key]!=after[key]}
    need(COLD_RECOVERY_REQUIRED_SOURCE_DELTAS<=set(deltas)<=COLD_RECOVERY_ALLOWED_SOURCE_DELTAS
        and deltas==scope.get('cold_recovery_source_deltas')==q.get('cold_recovery_source_deltas'),
        'COLD_RECOVERY_EXACT_NAMED_SOURCE_DELTAS')
    prior_scope=read_ref(warm['inputs']['scope_authorization'])
    math_owners=prior_scope['immutable_math_owners']
    changed_math=set(math_owners)&set(deltas)
    need(changed_math<={
            'gx1/audit/native_future_state_training_v1.py',
            'tests/test_native_future_state_training_optimizer_membership_v1.py',
        }
        and scope.get('immutable_math_owners')=={key:value for key,value in math_owners.items()if key not in changed_math},
        'COLD_RECOVERY_UNCHANGED_INITIAL_MATH_AND_RESTORE_DELTA')
    return warm


def _ablation_training_guard(plan,path):
    import importlib.util
    scope_ref,scope=ablation_training_scope(plan)
    role=plan['role'];name=plan['name']
    need(str(path)==str(EVIDENCE/(name+'_PLAN.json'))
        and plan.get('stage')==name.lower()and plan.get('output_root')==str(EVIDENCE/name)
        and plan.get('profile')==MODEL_FUNCTION+'_training_cuda_v1','EXACT_ABLATION_EXECUTION_NAMESPACE')
    owners=plan['source_owners'];paths=scope['source_owner_paths']
    need(type(owners)is dict and type(paths)is list and paths==sorted(owners)
        and TRAINING_SOURCE_REQUIRED<=set(owners)
        and type(plan.get('source_owner_count'))is type(scope.get('source_owner_count'))is int
        and plan['source_owner_count']==scope['source_owner_count']==len(owners),'EXACT_ABLATION_SOURCE_CLOSURE')
    need(all(type(sha)is str and re.fullmatch('[0-9a-f]{64}',sha)for sha in owners.values())
        and type(plan.get('source_commit'))is str and re.fullmatch('[0-9a-f]{40}',plan['source_commit']),
        'TYPED_ABLATION_SOURCE')
    binding=typed_ref(scope['private_training_guard_source'])
    qref=typed_ref(plan['source_qualification']);q=read_ref(qref)
    need(Path(qref['path']).parent==EVIDENCE and Path(qref['path']).suffix=='.json'
        and plan['operator']=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}
        and q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['scope_authorization']==scope_ref
        and q['source_commit']==plan['source_commit']and q['operator']==plan['operator']
        and q['source_owner_scopes'][TRAINING_SCHEMA]==owners
        and q['private_operators']['training_execution_guard']==binding,'EXACT_ABLATION_Q_BEFORE_IMPORT')
    if is_ablation_cold_recovery(plan):
        validate_ablation_cold_recovery(plan,scope,q)
        expected_path=ABLATION_COLD_RECOVERY_GUARD_PATH
    elif role=='scientific':
        _,expected_path=_ablation_scientific_paths(name)
    else:
        expected_path=ABLATION_TRAINING_GUARD_PATH
    guard_path=Path(binding['path'])
    need(guard_path==expected_path and guard_path.is_file()and not guard_path.is_symlink()
        and guard_path.resolve()==guard_path,'EXACT_ABLATION_PRIVATE_GUARD_PATH')
    if role=='scientific':
        _scientific_execution_profile(scope)
    def sha():return hashlib.sha256(guard_path.read_bytes()).hexdigest()
    need(sha()==binding['sha256'],'ABLATION_GUARD_SHA_BEFORE_IMPORT')
    spec=importlib.util.spec_from_file_location('_gx1_price_fact_aux0_'+role+'_guard',guard_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    need(module.TRAINING_SCOPE_PATH==Path(scope_ref['path'])
        and module.SCHEMA==TRAINING_SCHEMA and module.NAMES==scope['names'],'ABLATION_GUARD_IMPORTED_IDENTITY')
    module.bind_scope(scope_ref)
    need(sha()==binding['sha256']and module.TRAINING_SCOPE==scope_ref,'ABLATION_GUARD_IMPORT_BOOKEND')
    return module


def is_calendar_order(plan):
    return is_price_scientific(plan) and plan.get('name') == CALENDAR_ORDER_NAME


def is_centered_up_scientific(plan):
    return is_price_scientific(plan) and plan.get('name')==CENTERED_UP_SCI_NAME


def _require_training_gradient_routing(plan):
    if is_centered_up_scientific(plan):
        routing=plan.get('up_gradient_routing')
        need(plan.get('stage')==CENTERED_UP_SCI_NAME.lower()
            and type(routing)is str and routing==CENTERED_UP_ROUTING_ID,'EXACT_CENTERED_UP_SCIENTIFIC_ROUTING')
    else:
        need(type(plan)is dict and 'up_gradient_routing'not in plan,'UNBOUND_UP_GRADIENT_ROUTING')


def training_launch_facts(path,sha256):
    plan=read_plan(path,sha256)
    _require_training_gradient_routing(plan)
    if is_centered_up_scientific(plan):
        from gx1.contracts import native_m5_price_fact_centered_up_execution_v1 as centered_up
        return centered_up.launch_facts(path,sha256)
    if is_calendar_order(plan):
        from gx1.contracts import native_m5_price_fact_order_execution_v1 as order
        return order.launch_facts(path, sha256)
    if is_ablation_training(plan):
        return _ablation_training_guard(plan,path).training_launch_facts(path,sha256)
    need(not {'training_objective','cold_recovery'}&set(plan),'UNBOUND_TRAINING_OBJECTIVE')
    if is_price_scientific(plan):return _scientific_guard(plan).training_launch_facts(path,sha256)
    need(is_price_training(plan),'WARM_COLD_ONLY_NO_SCI_DEV')
    return _training_guard(plan).training_launch_facts(path,sha256)


def require_training_execution(path,sha256,role,*,bound_metadata,**kwargs):
    plan=read_plan(path,sha256)
    _require_training_gradient_routing(plan)
    if is_centered_up_scientific(plan):
        need(role==plan['role'],'EXACT_ABLATION_ROLE')
        from gx1.contracts import native_m5_price_fact_centered_up_execution_v1 as centered_up
        return centered_up.require_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    if is_calendar_order(plan):
        from gx1.contracts import native_m5_price_fact_order_execution_v1 as order
        return order.require_execution(path, sha256, role, bound_metadata=bound_metadata, **kwargs)
    if is_ablation_training(plan):
        need(role==plan['role'],'EXACT_ABLATION_ROLE')
        return _ablation_training_guard(plan,path).require_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    need(not {'training_objective','cold_recovery'}&set(plan),'UNBOUND_TRAINING_OBJECTIVE')
    if is_price_scientific(plan):return _scientific_guard(plan).require_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    need(is_price_training(plan)and role==plan['role'],'WARM_COLD_ONLY_NO_SCI_DEV')
    return _training_guard(plan).require_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)


def is_price_scientific(plan):
    return (type(plan)is dict and plan.get('schema_version')==TRAINING_SCHEMA
        and plan.get('model_function')==MODEL_FUNCTION and plan.get('role')=='scientific'
        and plan.get('name')in(SCI_NAME,*ABLATION_SCI_NAMES))


def scientific_execution_profile(plan=None):
    """No guessed deadline: Root binds measured timing and the exact existing hardware profile."""
    if plan is not None:_require_training_gradient_routing(plan)
    if is_ablation_training(plan):
        need(plan['role']=='scientific','EXACT_ABLATION_SCIENTIFIC_PROFILE')
        _,scope=ablation_training_scope(plan)
    else:
        need(type(SCI_SCOPE)is dict,'SCI_SCOPE_AND_MEASURED_TIMING_UNBOUND')
        scope=read_ref(typed_ref(SCI_SCOPE))
    return _scientific_execution_profile(scope)


def _scientific_execution_profile(scope):
    timing=read_ref(typed_ref(scope['timing_budget_qualification']))
    value=scope['execution'];baseline=old.training_execution_profile('scientific');keys={'outer_seconds','internal_seconds'}
    need(timing['status']=='PASS_MEASURED_7250_PHASE_TIMING_BUDGET'
        and timing['model_contract_sha256']==scope['model_contract_sha256']
        and timing['execution']==value and type(value)is dict and set(value)==set(baseline)
        and all(value[k]==baseline[k]for k in baseline if k not in keys)
        and all(type(value[k])is int and value[k]>0 for k in keys)
        and value['outer_seconds']-value['internal_seconds']==baseline['outer_seconds']-baseline['internal_seconds'],
        'SCI_EXACT_MEASURED_DEADLINE_UNCHANGED_HARDWARE')
    return copy.deepcopy(value)


def _scientific_guard(plan):
    import importlib.util
    need(is_price_scientific(plan)and type(SCI_SCOPE)is dict,'SCI_SCOPE_AND_MEASURED_TIMING_UNBOUND')
    scope=read_ref(typed_ref(SCI_SCOPE));scientific_execution_profile()
    binding=typed_ref(scope['private_training_guard_source']);q=read_ref(plan['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['scope_authorization']==SCI_SCOPE
        and q['source_commit']==plan['source_commit']and q['source_owner_scopes'][TRAINING_SCHEMA]==plan['source_owners']
        and q['private_operators']['training_execution_guard']==binding,'SCI_CURRENT_SOURCE_Q_BEFORE_IMPORT')
    path=Path(binding['path']);need(path==SCI_GUARD_PATH and path.is_file()and not path.is_symlink()and path.resolve()==path,'SCI_EXACT_PRIVATE_GUARD')
    def sha():return hashlib.sha256(path.read_bytes()).hexdigest()
    need(sha()==binding['sha256'],'SCI_GUARD_SHA_BEFORE_IMPORT')
    spec=importlib.util.spec_from_file_location('_gx1_price_fact_scientific_guard',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    need(sha()==binding['sha256']and module.TRAINING_SCOPE==SCI_SCOPE and module.SCHEMA==TRAINING_SCHEMA
        and module.NAMES=={'scientific':SCI_NAME},'SCI_GUARD_IMPORT_BOOKEND')
    return module


# A distinct CPU-only completion role; Root binds its source scope before NN.
REPORT_SCHEMA='gx1_native_m5_price_fact_initial_report_v1_plan'
REPORT_ROLE='initial_report'
REPORT_NAME='M5_PRICE_FACT_FULL_DAY_INITIAL_REPORT_20261211_002'
REPORT_SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_PRICE_FACT_FULL_DAY_REPORT_SOURCE_20261211_002_SCOPE.json', 'sha256': '09a1936736bbdf068e4e377a54f67fb735d54393b96837fd89b95dc8f3de384a'}
REPORT_WORKER='gx1/audit/native_m5_price_fact_study_v1.py'
REPORT_MODULE='gx1.audit.native_m5_price_fact_study_v1'
REPORT_SOURCE_REQUIRED=SOURCE_REQUIRED|{REPORT_WORKER,'scripts/gx1_guarded_trainer_exec.sh',
    'scripts/gx1_host_telemetry_bridge_query.sh'}
TRAINING_SOURCE_REQUIRED=REPORT_SOURCE_REQUIRED|{'gx1/audit/native_m5_horizon_path_study_v1.py',
    'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'}
REPORT_SHARED_INPUTS={'task_contract','target_certificate','fit_statistics','target_arrays',
    'direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics',
    'price_fact_target_arrays','price_fact_target_certificate','price_fact_task_contract','price_fact_fit_statistics',
    'normalization','input_binding','recipe_reference','data_result','data_terminal','data_qualification'}
REPORT_CAPTURE_INPUTS={'scope_authorization','capture_plan','capture_claim','capture_checkpoint','capture_prediction',
    'capture_preservation_manifest','capture_preservation_receipt','capture_source_qualification'}
REPORT_INPUTS=REPORT_SHARED_INPUTS|REPORT_CAPTURE_INPUTS
REPORT_PAYLOADS={'target_arrays','direction_path_target_arrays','price_fact_target_arrays','capture_checkpoint','capture_prediction'}
REPORT_ZERO_WORK=('model_constructions','NN_forwards','forward_rows','backward_calls','optimizer_constructions',
    'optimizer_updates','model_restores','CUDA_initializations','feature_archive_decodes','feature_arrays_decoded',
    'raw_feature_materializations','target_statistics_fits','prior_fits','normalization_fits','checkpoint_writes',
    'prediction_archive_writes','TEST_rows','SCORE_rows')
REPORT_CPU_RESOURCES={'class':'producer','memory':'20G','swap':'512M','cpu_affinity':list(range(8)),
    'numerical_threads':1,'tasks_max':64,'device':'cpu','kill_after_seconds':10}
_REPORT_THREAD_ENV=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','ARROW_NUM_THREADS','POLARS_MAX_THREADS')


def require_initial_report_scope(plan):
    scope=_report_scope()
    need(plan['role']=='initial'and plan['name']==scope['capture_name']
        and plan['inputs']['scope_authorization']==scope['capture_scope_authorization']
        and plan['metadata'].get('report_source_scope')==REPORT_SCOPE
        and plan['metadata']['model_contract']['contract_sha256']==scope['model_contract_sha256'],
        'INITIAL_PREBOUND_EXACT_REPORT_SOURCE_SCOPE')
    return scope


def report_role_limits():
    return {**dict.fromkeys(REPORT_ZERO_WORK,0),'checkpoint_authentication_decodes':1,'checkpoint_loads':1,
        'prediction_archive_decodes':1,'prediction_arrays_decoded':16,'target_archive_decodes':1,'target_arrays_decoded':19,
        'direction_path_target_archive_decodes':1,'direction_path_target_arrays_decoded':22,
        'price_fact_target_archive_decodes':1,'price_fact_target_arrays_decoded':5,
        'context_loads':1,'score_calls':4,'report_packets_published':21}


def report_output_names():
    names=old.direction_path_report_names()
    return sorted(['CLAIM.json','RESULT.json','TERMINAL.json',*PRICE_REPORTS.values(),
        *[leaf for packet in names.values()for leaf in(*packet['per_tf'].values(),packet['raw'])]])


def report_physical_io(plan):
    inp=plan['inputs'];paths={inp[key]['path']:3 for key in REPORT_PAYLOADS}
    need(len(paths)==5,'REPORT_DISTINCT_FIVE_PAYLOADS')
    return {'per_path_open_counts':paths,'total_payload_opens':15}


def _report_scope():
    need(type(REPORT_NAME)is str and re.fullmatch(r'M5_PRICE_FACT_FULL_DAY_INITIAL_REPORT_[0-9]{8}_[0-9]{3}',REPORT_NAME)
        and not REPORT_NAME.endswith('_000')and type(REPORT_SCOPE)is dict,'REPORT_SCOPE_NOT_BOUND')
    typed_ref(REPORT_SCOPE)
    suffix=REPORT_NAME.removeprefix('M5_PRICE_FACT_FULL_DAY_INITIAL_REPORT_')
    need(REPORT_SCOPE['path']==str(EVIDENCE/('M5_PRICE_FACT_FULL_DAY_REPORT_SOURCE_'+suffix+'_SCOPE.json')),'REPORT_SCOPE_PATH')
    scope=read_ref(REPORT_SCOPE);execution=scope['execution']
    need(scope['schema']==REPORT_SCHEMA and scope['role']==REPORT_ROLE and scope['name']==REPORT_NAME
        and scope['model_function']==MODEL_FUNCTION and scope['source_preparation_authorized']is True
        and all(scope[k]is False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')),
        'REPORT_SOURCE_ONLY_SCOPE')
    need(type(execution)is dict and set(execution)==set(REPORT_CPU_RESOURCES)|{'outer_seconds','internal_seconds'}
        and all(type(execution[k])is type(v)and execution[k]==v for k,v in REPORT_CPU_RESOURCES.items())
        and type(execution['outer_seconds'])is int and type(execution['internal_seconds'])is int
        and 0<execution['internal_seconds']<execution['outer_seconds']
        and all(type(v)is int for v in execution['cpu_affinity']),'REPORT_EXACT_CPU_EXECUTION')
    need(scope['capture_name']==NAMES['initial']and scope['capture_name']not in
        ('M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_001','M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_002')
        and scope['capture_scope_authorization']==SCOPE,'REPORT_ONLY_FRESH_PREBOUND_CAPTURE')
    need(type(scope['capture_preservation_label'])is str and scope['capture_preservation_label']=='FORWARD_CAPTURE'
        and type(scope['capture_backup_authority_schema'])is str and scope['capture_backup_authority_schema'],
        'REPORT_EXPLICIT_CAPTURE_PRESERVATION')
    return scope


def _report_capture_preservation(plan,docs,scope):
    inp=plan['inputs'];manifest=docs['capture_preservation_manifest'];receipt=docs['capture_preservation_receipt']
    need(manifest['schema_version']=='gx1_native_path_physical_manifest_v1'
        and receipt['schema_version']=='gx1_price_fact_forward_capture_physical_receipt_v1'
        and manifest['baseline_qualified']is receipt['baseline_qualified']is False
        and manifest['forward_capture_authentication_deferred_to_report_cpu_consumer']is receipt['forward_capture_authentication_deferred_to_report_cpu_consumer']is True
        and all(v[k]is False for v in(manifest,receipt)for k in('numerical_job_authorized','original_plan_relaunch_authorized'))
        and all(v['preservation_only_no_reexecution']is True for v in(manifest,receipt))
        and manifest['run_id']==receipt['run_id']==scope['capture_name']
        and manifest['label']==receipt['label']==scope['capture_preservation_label']
        and manifest['plan']==receipt['plan']and receipt['manifest_sha256']==inp['capture_preservation_manifest']['sha256']
        and all(receipt[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
        and type(receipt['members_verified'])is int and receipt['members_verified']==len(manifest['files']),
        'REPORT_PHYSICAL_CAPTURE_PRESERVATION')
    authority=read_ref(manifest['plan'])
    need(authority['schema_version']==scope['capture_backup_authority_schema']and authority['phase']=='forward_capture'
        and authority['execution_plan']==inp['capture_plan']and authority['capture_checkpoint']==inp['capture_checkpoint']
        and authority['capture_prediction']==inp['capture_prediction'],'REPORT_CAPTURE_BACKUP_AUTHORITY')
    members={(typed_ref({'path':v['path'],'sha256':v['sha256']})['path'],v['sha256'])for v in manifest['files']}
    required=[inp[k]for k in('capture_plan','capture_claim','capture_checkpoint','capture_prediction','capture_source_qualification')]
    need(len(members)==len(manifest['files'])and all((v['path'],v['sha256'])in members for v in required),
        'REPORT_CAPTURE_REQUIRED_MEMBERS')
    return authority


def _report_plan_envelope(plan,scope):
    need(plan['schema_version']==REPORT_SCHEMA and plan['role']==REPORT_ROLE and plan['name']==REPORT_NAME
        and plan['kind']==MODEL_FUNCTION+'_initial_report'and plan['model_function']==MODEL_FUNCTION
        and plan['stage']==REPORT_NAME.lower()and plan['profile']==MODEL_FUNCTION+'_initial_report_cpu_v1'
        and plan['output_root']==str(EVIDENCE/REPORT_NAME)and type(plan['max_invocations'])is int and plan['max_invocations']==1
        and plan['execution']==scope['execution']and plan['limits']==report_role_limits()
        and all(type(v)is int for v in plan['limits'].values())and plan['output_names']==report_output_names()
        and plan['physical_io']==report_physical_io(plan)and all(plan[k]is False for k in NO_AUTHORITY),
        'REPORT_EXACT_HISTORICAL_PLAN_ENVELOPE')


def require_report_capture_metadata(plan,docs):
    """Pure historical metadata checks; no payload or current-source assumptions."""
    scope=_report_scope();inp=plan['inputs'];parent=docs['capture_plan'];claim=docs['capture_claim']
    _report_plan_envelope(plan,scope)
    need(set(inp)==REPORT_INPUTS and inp['scope_authorization']==REPORT_SCOPE,'REPORT_EXACT_INPUT_ROLES')
    for key,value in inp.items():
        typed_ref(value);need(Path(value['path']).suffix==('.pt'if key=='capture_checkpoint'else'.npz'if key in REPORT_PAYLOADS else'.json'),
            'REPORT_INPUT_SUFFIX:'+key)
    need(parent['schema_version']==SCHEMA and parent['role']=='initial'and parent['name']==scope['capture_name']
        and parent['model_function']==parent['kind']==MODEL_FUNCTION
        and parent['stage']==parent['name'].lower()and parent['profile']==MODEL_FUNCTION+'_initial_cuda_v1'
        and parent['output_root']==str(EVIDENCE/parent['name'])
        and type(parent['max_invocations'])is int and parent['max_invocations']==1
        and parent['execution']==execution_profile('initial')and all(parent[k]is False for k in NO_AUTHORITY)
        and parent['inputs']['scope_authorization']==scope['capture_scope_authorization']
        and parent['metadata']['report_source_scope']==REPORT_SCOPE
        and inp['capture_plan']['path']==str(EVIDENCE/(parent['name']+'_PLAN.json'))
        and inp['capture_claim']['path']==str(EVIDENCE/parent['name']/'CLAIM.json')
        and inp['capture_checkpoint']['path']==str(EVIDENCE/parent['name']/'INITIAL.pt')
        and inp['capture_prediction']['path']==str(EVIDENCE/parent['name']/'INITIAL_PREDICTIONS.npz'),
        'REPORT_EXACT_CAPTURE_PLAN_NAMESPACE')
    need(claim['plan']==inp['capture_plan']and claim['role']=='initial'and type(claim['pid'])is int and claim['pid']>0,
        'REPORT_CAPTURE_CLAIM')
    typed_ref(claim['policy'])
    spec=require_model_contract(plan['metadata']['model_contract']);owners=plan['source_owners'];paths=scope['source_owner_paths']
    need(spec==parent['metadata']['model_contract']and spec['contract_sha256']==scope['model_contract_sha256']
        and spec['global_TRAIN_M']==scope['global_TRAIN_M']and plan['recipe']==parent['recipe']==RECIPE
        and plan['architecture']==parent['architecture']and all(inp[k]==parent['inputs'][k]for k in REPORT_SHARED_INPUTS),
        'REPORT_UNCHANGED_MODEL_AND_ALL_SHARED_INPUTS')
    need(type(owners)is dict and REPORT_SOURCE_REQUIRED<=set(owners)and type(paths)is list
        and len(paths)==len(set(paths))and set(paths)==set(owners)and parent['source_owners']==owners
        and type(plan['source_owner_count'])is int
        and plan['source_owner_count']==scope['source_owner_count']==parent['source_owner_count']==len(owners)
        and plan['source_commit']==parent['source_commit'],'REPORT_FROZEN_COMPLETE_SOURCE_CLOSURE')
    need(plan['operator']=={'path':str(REPO/REPORT_WORKER),'sha256':owners[REPORT_WORKER]}
        and inp['capture_source_qualification']==parent['source_qualification'],'REPORT_OPERATORS_AND_CAPTURE_Q')
    for key,value in owners.items():
        need(type(key)is str and not Path(key).is_absolute()and '..'not in Path(key).parts
            and type(value)is str and re.fullmatch('[0-9a-f]{64}',value),'REPORT_SOURCE_OWNER')
    q=read_ref(plan['source_qualification']);cq=docs['capture_source_qualification']
    need(q['status']==cq['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
        and q['scope_authorization']==REPORT_SCOPE and cq['scope_authorization']==scope['capture_scope_authorization']
        and q['source_commit']==cq['source_commit']==plan['source_commit']and q['operator']==plan['operator']
        and cq['operator']==parent['operator']and q['source_owner_scopes'][REPORT_SCHEMA]==owners
        and cq['source_owner_scopes'][SCHEMA]==owners,'REPORT_EXACT_TWO_SOURCE_QUALIFICATIONS')
    cpu=plan['metadata']['cpu_runtime'];versions=parent['metadata']['runtime']['library_versions']
    need(cpu['schema_version']=='gx1_price_fact_initial_report_cpu_runtime_v1'
        and cpu['library_versions']=={k:versions[k]for k in('python','numpy','torch','torch_cuda')}
        and cpu['source_commit']==plan['source_commit']and cpu['cpu_only']is True
        and cpu['cuda_initialized']is False and cpu['no_model_or_checkpoint_opened']is True,
        'REPORT_CPU_RUNTIME_SAME_NUMERICAL_LIBRARIES')
    authority=_report_capture_preservation(plan,docs,scope)
    return {'scope':scope,'capture_plan':parent,'capture_claim':claim,'model_contract':spec,
        'capture_preservation_authority':authority}


def require_report_forward_capture_metadata(plan,docs,seal):
    """Validate the captured JSON seal, also used by later composite consumers."""
    meta=require_report_capture_metadata(plan,docs);parent=meta['capture_plan'];claim=meta['capture_claim'];inp=plan['inputs']
    sealed(seal,'REPORT_FORWARD_CAPTURE_SEAL');factory=seal['factory'];state=factory['factory_state']
    need(seal['schema_version']=='gx1_native_m5_price_fact_initial_forward_capture_v1'
        and seal['status']=='ACTUAL_FULL_TRAIN_FORWARD_CAPTURE_NOT_COMPLETE_BASELINE'
        and seal['complete_baseline']is seal['training_authority']is False
        and seal['plan']==inp['capture_plan']and seal['claim']==inp['capture_claim']and seal['claim_document']==claim
        and seal['source_commit']==parent['source_commit']and seal['source_qualification']==parent['source_qualification']
        and seal['source_owners']==parent['source_owners']and seal['source_owner_count']==parent['source_owner_count']
        and seal['inputs']==parent['inputs']and set(seal['input_identities'])==set(parent['inputs']),
        'REPORT_EXACT_CAPTURE_PROVENANCE')
    policy=seal['admitted_policy'];text=policy['json_text'];need(type(text)is str and policy['encoding']=='utf-8',
        'REPORT_ADMITTED_POLICY_ENCODING')
    need(hashlib.sha256(text.encode('utf-8')).hexdigest()==policy['sha256']==seal['policy']['sha256']
        and seal['policy']==claim['policy'],'REPORT_ADMITTED_POLICY_BYTES')
    admitted=json.loads(text);gate=admitted[parent['stage']];work=admitted['current_work']['direction_low_adverse_work']
    need(all(admitted.get(k)is False for k in FLAGS)and gate['status']=='ADMITTED_ONE_USE'
        and gate['execution_authorized']is True and gate['plan']==inp['capture_plan']
        and gate['source_qualification']==parent['source_qualification']
        and all(type(gate[k])is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}.items())
        and all(gate[k]is False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and work['active_plan']==inp['capture_plan']and work['active_stage']==parent['stage']and work.get('prepared_plan')is None,
        'REPORT_ORIGINAL_EXACT_ADMISSION')
    process=seal['process'];recorded=parent['metadata']['runtime'];runtime=seal['runtime'];proof=claim['execution']
    need(seal['planned_runtime']==recorded and seal['execution']==parent['execution']and seal['recipe']==parent['recipe']
        and type(seal['seed'])is int and seal['seed']==parent['recipe']['seed']
        and type(process['pid'])is int and process['pid']==claim['pid']and type(process['start_ticks'])is int and process['start_ticks']>0
        and process['wsl_boot_id']==recorded['wsl_boot_id']and type(process['physical_windows_boot_id'])is int
        and process['physical_windows_boot_id']==recorded['physical_windows_boot_id']and runtime['gpu']==recorded['gpu']
        and meta['capture_preservation_authority']['capture_process']==process,
        'REPORT_ORIGINAL_RUNTIME_PROCESS_SEED')
    flags={'CUBLAS_WORKSPACE_CONFIG':':4096:8','deterministic_algorithms':True,'cudnn_deterministic':True,
        'cudnn_benchmark':False,'matmul_allow_tf32':False,'cudnn_allow_tf32':False,'autocast':False,
        'parameter_dtype':'float32','device':'cuda:0'}
    need(set(runtime)==set(flags)|{'gpu','cuda_usable_memory_bytes'}
        and type(runtime['cuda_usable_memory_bytes'])is int
        and 12*1024**3<runtime['cuda_usable_memory_bytes']<=recorded['gpu']['total_memory_bytes']
        and all(type(runtime[k])is type(v)and runtime[k]==v for k,v in flags.items())
        and proof['plan']==inp['capture_plan']and proof['role']=='initial'and proof['preflight']is False
        and proof['execution']==parent['execution']and proof['initial_baseline_authority_granted']is True
        and all(proof[k]is False for k in('training_authority_granted','bounded_update_authority_granted','scientific_fit_authority_granted'))
        and proof['power_proof']['exact_power_verified_before_NN']is True
        and type(proof['power_proof']['target_power_limit_w'])is int and proof['power_proof']['target_power_limit_w']==200,
        'REPORT_ORIGINAL_GUARDED_CUDA_CAPTURE')
    need(factory['model_contract']==meta['model_contract']and seal['model_contract_sha256']==meta['model_contract']['contract_sha256']
        and factory['initial_only']is True and factory['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
        and seal['state_before']==seal['state_after']==state and seal['outside_before']==seal['outside_after']==factory['outside']
        and state['grad_none']is state['CUDA_initialized']is True,'REPORT_FACTORY_STATE_RNG_MODES')
    expected=role_limits('initial');deferred={'score_calls','checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'}
    rows=meta['model_contract']['FIT_rows'];counts=seal['counts_before_checkpoint']
    need(counts['forward_rows']==rows and counts['NN_forwards']==counts['provider_packet_gathers']==counts['native_projection_calls']==(rows+95)//96,
        'REPORT_FULL_TRAIN_FORWARD_GEOMETRY')
    need(parent['limits']==seal['planned_final_limits']==expected
        and seal['counts_before_checkpoint']=={k:0 if k in deferred else v for k,v in expected.items()}
        and all(type(v)is int for v in seal['counts_before_checkpoint'].values())
        and seal['checkpoint_disk_readback_required_on_any_reuse']is True
        and seal['producer_checkpoint_readback_claimed_by_this_seal']is False,'REPORT_EXACT_CAPTURE_COUNTERS')
    spec=meta['model_contract'];base=spec['base_full_day_model_contract'];rows=spec['FIT_rows']
    headers=seal['prediction']['array_headers'];layout={'issue_ns':([rows],'<i8'),'source_rows':([rows],'<i8'),
        **{key:([rows,5],'<f4')for key in('activity_logits','certifiability_logits','side_logits')},
        'joint_path_mean_atr':([rows,5,7],'<f4'),'joint_path_prediction_valid':([rows,5,7],'|b1'),
        **{key:([rows,5,len(base['state_horizon_minutes'])],'<f4')for key in base['direction_path_state_output_keys']},
        base['direction_path_hazard_output_key']:([rows,5,len(base['hazard_horizon_minutes'])],'<f4'),
        **{key:([rows,len(base['increment_horizon_minutes'])],'<f4')for key in base['direction_path_increment_output_keys']},
        **{key:([rows,288],'<f4')for key in spec['price_fact_output_keys']}}
    need(seal['prediction']['arrays']==inp['capture_prediction']and set(headers)==set(layout)and len(headers)==16,
        'REPORT_EXACT_SIXTEEN_HEADERS')
    for key,(shape,dtype)in layout.items():
        h=headers[key];need(set(h)=={'shape','dtype','sha256'}and h['shape']==shape and h['dtype']==dtype
            and type(h['sha256'])is str and re.fullmatch('[0-9a-f]{64}',h['sha256']),'REPORT_CAPTURE_HEADER:'+key)
    need(all(headers[k]['sha256']==spec['price_fact_task_contract'][k+'_sha256']for k in('issue_ns','source_rows')),
        'REPORT_CAPTURE_ORIGINAL_TRAIN_AXES')
    return {**meta,'forward_capture':seal}


def report_source_bookends(plan):
    import subprocess
    scope=_report_scope();owners=plan['source_owners'];q=read_ref(plan['source_qualification'])
    git=lambda *args:subprocess.check_output(['git',*args],cwd=REPO,text=True).strip()
    need(git('branch','--show-current')=='work/gx1-current'and git('rev-parse','HEAD')==plan['source_commit'],
        'REPORT_CURRENT_SOURCE_HEAD')
    need(set(git('diff','--name-only').splitlines())|set(git('diff','--cached','--name-only').splitlines())
        <={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'REPORT_FROZEN_SOURCE')
    need(q['source_owner_scopes'][REPORT_SCHEMA]==owners and q['scope_authorization']==REPORT_SCOPE
        and set(owners)==set(scope['source_owner_paths']),'REPORT_CURRENT_Q_CLOSURE')
    for name,digest in owners.items():
        path=REPO/name;need(path.is_file()and not path.is_symlink()and path.resolve()==path
            and hashlib.sha256(path.read_bytes()).hexdigest()==digest,'REPORT_CURRENT_SOURCE:'+name)
    return {'source_commit':plan['source_commit'],'source_qualification':plan['source_qualification'],'source_owner_count':len(owners)}


def report_launch_facts(path,sha256):
    plan=read_plan(path,sha256);scope=_report_scope();name=REPORT_NAME
    need(plan['schema_version']==REPORT_SCHEMA and plan['role']==REPORT_ROLE and plan['name']==name
        and plan['kind']==MODEL_FUNCTION+'_initial_report'and plan['model_function']==MODEL_FUNCTION
        and Path(path)==EVIDENCE/(name+'_PLAN.json')and plan['stage']==name.lower()
        and plan['profile']==MODEL_FUNCTION+'_initial_report_cpu_v1'and plan['output_root']==str(EVIDENCE/name)
        and type(plan['max_invocations'])is int and plan['max_invocations']==1,'REPORT_EXACT_PLAN_IDENTITY')
    docs={k:read_ref(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    require_report_capture_metadata(plan,docs);report_source_bookends(plan)
    need(plan['execution']==scope['execution']and plan['limits']==report_role_limits()
        and all(type(v)is int for v in plan['limits'].values())and plan['output_names']==report_output_names()
        and plan['physical_io']==report_physical_io(plan)and all(plan[k]is False for k in NO_AUTHORITY),
        'REPORT_EXACT_ZERO_MODEL_ENVELOPE')
    for value in plan['inputs'].values():
        p=Path(value['path']);need(p.is_file()and not p.is_symlink()and p.resolve()==p,'REPORT_CANONICAL_INPUT')
    root=Path(plan['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'REPORT_FRESH_OUTPUT_ROOT')
    return {'role':REPORT_ROLE,'name':name,'output_root':str(root),'execution':plan['execution']}


def report_hardware_environment():
    # Same existing safety owner and thresholds as INITIAL; this is a CPU child.
    return {'GX1_GPU_GUARD_PATH':str(REPO/'scripts/gx1_guarded_trainer_exec.sh'),
        'GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT':'true','GX1_TRAINER_ATTENDED_STAGE_REQUIRED':'false',
        'GX1_TRAINER_GPU_INDEX':'0','GX1_TRAINER_GPU_MAX_POWER_LIMIT_W':'250',
        'GX1_TRAINER_GPU_MAX_POWER_DRAW_W':'250','GX1_TRAINER_GPU_MAX_CORE_TEMP_C':'75',
        'GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C':'80','GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB':'12288',
        'GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS':'1','GX1_TRAINER_CPU_MAX_TEMP_C':'80',
        'GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W':'125','GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES':'8589934592',
        'GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES':'8589934592',
        'GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH':str(REPO/'scripts/gx1_host_telemetry_bridge_query.sh'),
        'GX1_TRAINER_HOST_TELEMETRY_URL':'http://172.30.224.1:38128/gx1/v1/telemetry/',
        'GX1_TRAINER_HOST_TELEMETRY_CERT_PATH':'/mnt/c/ProgramData/GX1/HostTelemetryBridgeV4/GX1HostTelemetryBridgePublic.pem',
        'GX1_TRAINER_HOST_TELEMETRY_CERT_SHA256':'25c9260c2168db53cf58c5f963f2008d5163d80aa69699c5726e0680ed74eb6e',
        'GX1_TRAINER_HOST_TELEMETRY_GPU_UUID':'GPU-8c6ac5f1-4254-6cec-9780-44b019cafd29',
        'GX1_TRAINER_HOST_TELEMETRY_TIMEOUT_SECONDS':'2'}


def require_report_producer_execution(*,environ=None,read_text=None):
    env=os.environ if environ is None else environ;memory=20*1024**3;swap=512*1024**2
    expected={'GX1_CAPPED_CLASS':'producer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cpu',
        **report_hardware_environment(),'GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_CAPPED_MEMORY_BYTES':str(memory),
        'GX1_CAPPED_SWAP_BYTES':str(swap),'GX1_CAPPED_TASKS_MAX':'64',**dict.fromkeys(_REPORT_THREAD_ENV,'1')}
    need(all(env.get(k)==v for k,v in expected.items()),'REPORT_EXACT_CPU_ENVIRONMENT')
    reader=read_text or(lambda p:p.read_text());proof=guards._require_capped_cgroup_limits(
        environ=env,read_text=reader,max_memory_bytes=memory,max_pids=64,error_prefix='GX1_PRICE_REPORT')
    need((proof['memory_max'],proof['memory_high'],proof['swap'],proof['pids'])==(memory,memory,swap,64),
        'REPORT_EXACT_CPU_CGROUP')
    need([v.split(':',1)[1].strip()for v in reader(Path('/proc/self/status')).splitlines()
        if v.startswith('Cpus_allowed_list:')]==['0-7'],'REPORT_EXACT_CPU_AFFINITY')
    return {**proof,'class':'producer','cpu_affinity':list(range(8)),'numerical_threads':1,'lock':guards.require_capped_lock_ancestry()}


def require_report_timeout_parent(plan_binding,execution,*,preflight=False,proc_root=Path('/proc'),parent_pid=None):
    import stat
    parent=os.getppid()if parent_pid is None else parent_pid;proc=proc_root/str(parent)
    def identity():return int((proc/'stat').read_text().rsplit(')',1)[1].split()[19])
    before=identity();actual=(proc/'exe').stat();known=Path('/usr/bin/timeout').stat()
    need(stat.S_ISREG(known.st_mode)and known.st_uid==0 and not(known.st_mode&0o022)
        and actual.st_dev==known.st_dev and actual.st_ino==known.st_ino,'REPORT_ACTUAL_TIMEOUT_BINARY')
    expected=['/usr/bin/timeout','--signal=TERM','--kill-after=10s',str(execution['outer_seconds'])+'s',
        str(REPO/'.venv/bin/python'),'-B','-m',REPORT_MODULE,'--report-plan-json',plan_binding['path'],
        '--report-plan-sha256',plan_binding['sha256']]+(['--preflight']if preflight else[])
    argv=(proc/'cmdline').read_bytes().split(b'\0')
    if argv[-1:]==[b'']:argv.pop()
    need([os.fsdecode(v)for v in argv]==expected and identity()==before
        and(parent_pid is not None or os.getppid()==parent),'REPORT_EXACT_TIMEOUT_PARENT')
    parent_fields=(proc/'stat').read_text().rsplit(')',1)[1].split();guard_pid=int(parent_fields[1])
    need(guard_pid>1,'REPORT_LIVE_HARDWARE_GUARD_PARENT')
    guard=proc_root/str(guard_pid)
    guard_before=int((guard/'stat').read_text().rsplit(')',1)[1].split()[19])
    bash=Path('/usr/bin/bash').stat();guard_exe=(guard/'exe').stat()
    guard_args=[os.fsdecode(v)for v in(guard/'cmdline').read_bytes().split(b'\0')if v]
    need(stat.S_ISREG(bash.st_mode)and bash.st_uid==0 and not(bash.st_mode&0o022)
        and(guard_exe.st_dev,guard_exe.st_ino)==(bash.st_dev,bash.st_ino)
        and guard_args[0]in('bash','/bin/bash','/usr/bin/bash')
        and guard_args[1:]==[str(REPO/'scripts/gx1_guarded_trainer_exec.sh'),*expected]
        and 0<guard_before<=before
        and int((guard/'stat').read_text().rsplit(')',1)[1].split()[19])==guard_before
        and identity()==before and int((proc/'stat').read_text().rsplit(')',1)[1].split()[1])==guard_pid,
        'REPORT_EXACT_LIVE_HARDWARE_GUARD_ANCESTRY')
    return {'parent_pid':parent,'parent_start_ticks':before,'timeout_argv':expected,
        'hardware_guard_pid':guard_pid,'hardware_guard_start_ticks':guard_before,
        'hardware_guard_path':str(REPO/'scripts/gx1_guarded_trainer_exec.sh')}


def require_report_execution(path,sha256,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None,
                             producer_check=None,timeout_check=None):
    facts=report_launch_facts(path,sha256);plan=read_plan(path,sha256);b=bound_metadata
    args=sys.argv if argv is None else argv;preflight=args[-1:]==['--preflight'];binding={'path':str(path),'sha256':sha256}
    expected=[str(REPO/REPORT_WORKER),'--report-plan-json',str(path),'--report-plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(args==expected and Path(Path.cwd()if cwd is None else cwd)==REPO
        and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python',
        'REPORT_EXACT_CPU_CLI')
    need(type(b)is dict and b['plan']==binding and b['plan_value']==plan and b['preflight']is preflight
        and b['output_root']==facts['output_root']and b['payload_guard']['physical_payload_opens']=={}
        and b['payload_guard']['denied_attempts']==0 and b['cuda_initialized']is False,'REPORT_ZERO_PAYLOAD_NO_CUDA_PREFLIGHT')
    recorded=plan['metadata']['cpu_runtime'];live=b['cpu_runtime']
    need(type(live)is dict and set(live)==set(recorded)and all(live[k]==recorded[k]for k in recorded if k!='observed_utc')
        and live['cuda_initialized']is False and live['no_model_or_checkpoint_opened']is True
        and live['source_commit']==plan['source_commit']and type(live['wsl_boot_id'])is str and bool(live['wsl_boot_id'])
        and type(live['observed_utc'])is str and bool(live['observed_utc'])
        and set(live['library_versions'])=={'python','numpy','torch','torch_cuda'},'REPORT_CURRENT_CPU_RUNTIME')
    policy=read_ref(b['policy']);gate=policy[plan['stage']];work=policy['current_work']['direction_low_adverse_work']
    node=work['direction_path_work']['price_fact_work']['initial_report_work']
    need(all(policy.get(k)is False for k in FLAGS)and node['scope_authorization']==REPORT_SCOPE
        and node['source_qualification']==plan['source_qualification']and node['source_preparation_authorized']is True
        and node['plan']==binding and node['stage']==plan['stage']and gate['plan']==binding
        and gate['source_qualification']==plan['source_qualification']
        and gate['status']==('PREPARED_NOT_ADMITTED'if preflight else'ADMITTED_ONE_USE')
        and gate['execution_authorized']is(not preflight)
        and all(gate[k]is False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate[k])is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,
            'completed_invocations':0,'remaining_invocations':int(not preflight)}.items()),'REPORT_EXACT_ONE_USE_POLICY')
    if not preflight:
        need(work['active_plan']==binding and work['active_stage']==plan['stage']and work.get('prepared_plan')is None,
            'REPORT_ACTIVE_EXACT_PLAN');_source_backup(gate,plan,binding)
    env=os.environ if environ is None else environ
    own={'GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT':'true',
        'GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT_PLAN_JSON':binding['path'],
        'GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT_PLAN_SHA256':binding['sha256']}
    need(all(env.get(k)==v for k,v in own.items())
        and all(value in('false','')for key,value in env.items()if key.startswith('GX1_NATIVE_')and key not in own)
        and env.get('GX1_TRAINER_OUT_BUNDLE_DIR')==facts['output_root']
        and env.get('GX1_TRAINER_MAX_WALL_SECONDS')==str(facts['execution']['outer_seconds'])
        and env.get('GX1_TRAINER_MODEL_MAX_WALL_SECONDS')==str(facts['execution']['internal_seconds']),
        'REPORT_EXACT_OWN_GUARD_AND_DEADLINES')
    cpu=(producer_check or require_report_producer_execution)(environ=env)
    deadline=(timeout_check or require_report_timeout_parent)(binding,plan['execution'],preflight=preflight)
    return {**cpu,'plan':binding,'role':REPORT_ROLE,'preflight':preflight,'execution':facts['execution'],
        'timeout_parent':deadline,'training_authority_granted':False,'bounded_update_authority_granted':False,
        'scientific_fit_authority_granted':False,'model_construction_authorized':False,'CUDA_initialization_authorized':False}


def require_report_admitted_policy(plan,report_claim,body):
    """Authenticate the original report admission after mutable policy closes."""
    binding=typed_ref(report_claim['plan']);policy_ref=typed_ref(report_claim['policy'])
    need(set(body)=={'encoding','json_text','sha256'}and body['encoding']=='utf-8'and type(body['json_text'])is str
        and hashlib.sha256(body['json_text'].encode('utf-8')).hexdigest()==body['sha256']==policy_ref['sha256']
        and binding['path']==str(EVIDENCE/(plan['name']+'_PLAN.json'))
        and report_claim['role']==REPORT_ROLE,'REPORT_ORIGINAL_ADMITTED_POLICY_BYTES')
    admitted=json.loads(body['json_text']);gate=admitted[plan['stage']]
    work=admitted['current_work']['direction_low_adverse_work']
    node=work['direction_path_work']['price_fact_work']['initial_report_work']
    need(all(admitted.get(k)is False for k in FLAGS)
        and node['scope_authorization']==plan['inputs']['scope_authorization']==REPORT_SCOPE
        and node['source_qualification']==plan['source_qualification']and node['source_preparation_authorized']is True
        and node['plan']==binding and node['stage']==plan['stage']
        and gate['status']=='ADMITTED_ONE_USE'and gate['execution_authorized']is True
        and gate['plan']==binding and gate['source_qualification']==plan['source_qualification']
        and all(type(gate[k])is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}.items())
        and all(gate[k]is False for k in('training_authorized','bounded_optimizer_updates_authorized',
            'scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and work['active_plan']==binding and work['active_stage']==plan['stage']and work.get('prepared_plan')is None,
        'REPORT_ORIGINAL_EXACT_ADMITTED_POLICY')
    return admitted


def require_composite_initial_metadata(plan,docs):
    """One explicit capture+CPU-report baseline; legacy INITIAL rules stay closed."""
    rp=docs['initial_plan'];result=docs['initial_result'];terminal=docs['initial_terminal'];inp=plan['inputs']
    need(rp['schema_version']==REPORT_SCHEMA and rp['role']==result['role']==REPORT_ROLE
        and result['schema_version']==REPORT_SCHEMA+'_result'and result['complete']is True
        and result['plan']==terminal['plan']==inp['initial_plan']and terminal['result']==inp['initial_result']
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['claim']==result['claim']and terminal['source_unchanged']is True and terminal['test_data_used']is False,
        'REPORT_COMPLETE_COMPOSITE_CHAIN')
    need(inp['initial_plan']['path']==str(EVIDENCE/(rp['name']+'_PLAN.json'))
        and inp['initial_result']['path']==str(Path(rp['output_root'])/'RESULT.json')
        and inp['initial_terminal']['path']==str(Path(rp['output_root'])/'TERMINAL.json')
        and result['claim']['path']==str(Path(rp['output_root'])/'CLAIM.json'),'REPORT_COMPOSITE_EXACT_NAMESPACES')
    report_claim=read_ref(result['claim']);proof=report_claim['execution']
    require_report_admitted_policy(rp,report_claim,result['admitted_policy'])
    need(report_claim['plan']==inp['initial_plan']and report_claim['role']==REPORT_ROLE
        and type(report_claim['pid'])is int and report_claim['pid']>0
        and proof['plan']==inp['initial_plan']and proof['role']==REPORT_ROLE and proof['preflight']is False
        and proof['execution']==rp['execution']and proof['class']=='producer'
        and proof['cpu_affinity']==list(range(8))and type(proof['numerical_threads'])is int and proof['numerical_threads']==1
        and all(type(proof[k])is int and proof[k]==v for k,v in
            {'memory_max':20*1024**3,'memory_high':20*1024**3,'swap':512*1024**2,'pids':64}.items())
        and proof['timeout_parent']['hardware_guard_path']==str(REPO/'scripts/gx1_guarded_trainer_exec.sh')
        and all(type(proof['timeout_parent'][k])is int and proof['timeout_parent'][k]>0 for k in
            ('parent_pid','parent_start_ticks','hardware_guard_pid','hardware_guard_start_ticks'))
        and all(proof[k]is False for k in('training_authority_granted','bounded_update_authority_granted',
            'scientific_fit_authority_granted','model_construction_authorized','CUDA_initialization_authorized')),
        'REPORT_COMPOSITE_REAL_CPU_CLAIM')
    rdocs={k:read_ref(v)for k,v in rp['inputs'].items()if Path(v['path']).suffix=='.json'}
    auth=result['capture_authentication'];seal=auth['forward_capture'];meta=require_report_forward_capture_metadata(rp,rdocs,seal)
    need(plan['metadata']['model_contract']==result['factory']['model_contract']==meta['model_contract']
        and result['factory']==seal['factory']and all(inp[k]==rp['inputs'][k]for k in REPORT_SHARED_INPUTS if k in inp)
        and all(inp[k]==rp['inputs'][k]for k in('normalization','input_binding'))
        and inp['initial_prediction']==rp['inputs']['capture_prediction']==result['readout']['prediction']['arrays'],
        'REPORT_COMPOSITE_CONSUMER_MODEL_AND_INPUTS')
    need(all(auth[k]is True for k in('cpu_checkpoint_authenticated','admitted_policy_verified','original_process_stopped','state_RNG_modes_preserved'))
        and auth['checkpoint_model_state_sha256']==seal['factory']['factory_state']['state']
        and auth['checkpoint_RNG_sha256']==seal['factory']['factory_state']['full_RNG']
        and all(result[k]==rp['inputs'][v]for k,v in(('capture_plan','capture_plan'),('capture_claim','capture_claim'),
            ('capture_checkpoint','capture_checkpoint'),('capture_prediction','capture_prediction')))
        and result['counts']==report_role_limits()and all(type(v)is int for v in result['counts'].values())
        and result['checkpoint_authenticated_on_cpu']is True and result['model_weights_restored']is result['training_performed']is False
        and all(result[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged')),
        'REPORT_CPU_AUTHENTICATION_AND_ZERO_MODEL_COUNTS')
    need(all(result['readout'][k]is True for k in('actual_device_7250_outputs_match_factory_exactly',
        'state_RNG_modes_preserved','all_raw_published_arrays_finite','factory_output_equality_required'))
        and result['readout']['prediction']==seal['prediction']and result['readout']['native20_projection']==seal['native20_projection'],
        'REPORT_ACTUAL_CAPTURE_REFERENCE_NOT_RECONSTRUCTION')
    sidecars=[];direction=result['readout']['direction_path_metrics']['references']
    for reference,names in old.direction_path_report_names().items():
        packet=direction[reference]
        need(set(packet['per_tf_panel_refs'])==set(names['per_tf']),'REPORT_COMPLETE_TF_REPORTS')
        for tf,leaf in names['per_tf'].items():sidecars.append((packet['per_tf_panel_refs'][tf],leaf))
        sidecars.append((packet['raw_panel_ref'],names['raw']))
    price=result['readout']['price_fact_metrics']['references']
    need(set(price)==set(PRICE_REPORTS),'REPORT_COMPLETE_PRICE_REPORTS')
    sidecars.extend((price[key],leaf)for key,leaf in PRICE_REPORTS.items())
    need(len(sidecars)==21 and len({ref['path']for ref,_ in sidecars})==21
        and all(typed_ref(ref)['path']==str(Path(rp['output_root'])/leaf)for ref,leaf in sidecars)
        and result['readout']['report_storage']['complete_reference_TF_raw_packets']==18
        and result['readout']['price_fact_report_storage']['complete_price_packets']==3,'REPORT_ALL21_AUTHENTIC_REPORT_BINDINGS')
    return {**meta,'report_plan':rp,'report_result':result,'report_terminal':terminal,'capture_authentication':auth}
