"""One-use frozen7250 June DEV consumer; no fit, refit or optimizer work.

The existing full-day numerical owners supply all6386 auxiliary predictions and
labels. New price facts use observed issue/endpoint quotes independently of FSM.
"""
from __future__ import annotations
_DIRECTION_FIREWALL=None
if __name__=='__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL=install_native_m5_direction_io_firewall()
import argparse,hashlib,json,os,re,signal,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as contract
from gx1.audit import native_m5_first_hit_opportunity_frozen_eval_v1 as base

REPO=contract.REPO;EVIDENCE=contract.EVIDENCE;POLICY=REPO/'NEXT_RUN_POLICY.json'
FLAGS=base.FLAGS;BINARY=base.BINARY;FULL10=base.FULL10
PRICE_KEYS=('net_price_mean_bps','net_price_nonzero_logit','net_price_up_logit')
CANDIDATE_BACKUPS={'SOURCE':'candidate_SCI_SOURCE','FINAL':'candidate_SCI_FINAL'}
_typed=base._typed;digest=base.digest;ref=base.ref;_read=base._read;git=base.git
_count=base._count;publish=base.publish;_source=base._source;_physical_backups=base._physical_backups
_load_provider=base._load_provider;_load_tape=base._load_tape;_qualify_provider=base._qualify_provider
price_fact_dev_legacy_projection=base.direction_path_dev_legacy_projection
_MAIN_WORKER=None


def need(ok,reason):
    if not bool(ok):raise RuntimeError('PRICE_FACT_FROZEN_DEV_'+reason)


def _main_worker():
    if _MAIN_WORKER is not None:return _MAIN_WORKER
    from gx1.audit import native_m5_price_fact_study_v1
    return native_m5_price_fact_study_v1


def _price_fact_dev_documents(plan):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.models import native_m5_price_fact_direction_v1 as model_owner
    from gx1.contracts import native_m5_price_fact_targets_v1 as price_targets
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    docs = {k: _read(v) for k, v in plan['inputs'].items() if Path(v['path']).suffix == '.json'}
    scope = contract.source_scope(plan,docs['scope_authorization'])
    need(scope['run_name'] == plan['name']
        and scope['source_preparation_authorized'] is True
        and scope['model_contract_sha256'] == plan['metadata']['model_contract']['contract_sha256']
        and scope['own_INITIAL']['name'] == contract.INITIAL_NAME
        and scope['scientific']['name'] == contract.SCI_NAME
        and scope['data']['result'] == plan['inputs']['data_result']
        and scope['schema'] == contract.schema_for(plan) and scope['role'] == contract.ROLE
        and scope['recipe'] == plan['recipe'] and scope['architecture'] == plan['architecture']
        and all(scope[k] is False for k in ('execution_authorized', 'training_authorized',
            'genuine_payload_reads_authorized', 'genuine_native_model_or_optimizer_work_authorized', 'TEST_authorized')), 'PRICE_FACT_DEV_SOURCE_SCOPE')
    need(all(plan['source_owners'].get(k) == v for k, v in scope['immutable_math_owners'].items())
        and all(plan['inputs'][k] == v for k, v in scope['native_source'].items())
        and all(plan['inputs'][k] == scope['direction_path_data_outputs'][k] for k in ('direction_path_task_contract','direction_path_target_certificate','direction_path_fit_statistics'))
        and plan['inputs']['data_terminal'] == scope['data']['terminal'], 'PRICE_FACT_DEV_SCOPED_MATH_AND_NATIVE_INPUTS')
    task, cert, stats = targets.require_joint_model_data(docs['task_contract'], docs['target_certificate'], docs['fit_statistics'])
    dt = objective.require_direction_path_task(docs['direction_path_task_contract'])
    ds = objective.require_direction_path_statistics(docs['direction_path_fit_statistics'],
        direction_path_task_contract=dt, base_joint_fit_statistics=stats)
    need(task['rows'] == dt['rows'] == 354550 and task['fit_cutoff_ns'] == dt['fit_cutoff_ns'] == contract.TRAIN_UPPER_NS
        and dt['issue_ns_sha256'] == task['issue_ns_sha256']
        and dt['source_rows_sha256'] == task['source_rows_sha256']
        and ds['global_TRAIN_M'] == scope['base_full_day_global_TRAIN_M']
        and ds['base_global_TRAIN_M'] == stats['global_TRAIN_M'] == 11931025, 'PRICE_FACT_DEV_FROZEN_TRAIN_POPULATION')
    # Base22/old19 are reused by reference; they were not produced by PRICE DATA.
    parent=scope['base_full_day_data']
    for value in(parent['plan'],parent['result'],parent['terminal']):_typed(value)
    bp,bd,bt=(_read(parent[k])for k in('plan','result','terminal'))
    _price_fact_dev_terminal(bd,bt,parent['plan'],parent['result'])
    need(bp['role']==bd['role']=='data'and bp['model_function']=='native_m5_direction_full_day'
        and bd['complete']is bd['data_qualified']is bd['model_ready']is True
        and bd['training_performed']is bd['test_data_used']is False
        and bd['model_contract']==plan['metadata']['model_contract']['base_full_day_model_contract']
        and all(bd[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends',
            'plan_unchanged','source_qualification_unchanged')),'GENUINE_REUSED_BASE_FULL_DAY_DATA')
    for key in('direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics'):
        need(bd['outputs'][key]==plan['inputs'][key],'REUSED_BASE_OUTPUT:'+key)
    bq=_read(bd['outputs']['data_qualification']);dc=docs['direction_path_target_certificate']
    need(bq['model_contract']==bd['model_contract']and bq['data_qualified']is bq['model_ready']is True
        and bq['direction_path_array_headers']==dc['array_headers']==dt['array_headers']
        and dc['target_contract']==dt['target_contract']and dc['source_manifest']==plan['inputs']['native_manifest']
        and bq['prior_fit_status']==ds['prior_fit_status'],'REUSED_BASE_CERTIFICATE_AND_PRIORS')
    data,terminal,q=(docs[k]for k in('data_result','data_terminal','data_qualification'))
    _price_fact_dev_terminal(data,terminal,data['plan'],plan['inputs']['data_result'])
    need(data['role']=='data'and data['complete']is data['data_qualified']is data['model_ready']is True
        and data['training_performed']is data['test_data_used']is False
        and data['model_contract']==q['model_contract']==plan['metadata']['model_contract']
        and all(data[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends',
            'plan_unchanged','source_qualification_unchanged')),'GENUINE_OWN_PRICE_DATA')
    for key in('price_fact_target_certificate','price_fact_task_contract','price_fact_fit_statistics','data_qualification'):
        need(data['outputs'][key]==plan['inputs'][key],'OWN_PRICE_DATA_OUTPUT:'+key)
    price_task=price_targets.require_price_fact_task(docs['price_fact_task_contract'])
    ps=price_targets.require_price_fact_statistics(docs['price_fact_fit_statistics'],
        price_fact_task_contract=price_task,base_full_day_fit_statistics=ds)
    _require_price_fact_source_certificate(docs['price_fact_target_certificate'],price_task,plan['inputs'],data['outputs'])
    need(ps['data_ready']is True and ps['global_TRAIN_M']==scope['global_TRAIN_M']
        and ps['base_full_day_global_TRAIN_M']==ds['global_TRAIN_M']
        and price_task['rows']==task['rows']and price_task['fit_cutoff_ns']==task['fit_cutoff_ns']
        and all(price_task[k]==task[k]for k in('issue_ns_sha256','source_rows_sha256'))
        and q['data_qualified']is q['model_ready']is q['all_issue_axis_and_UNKNOWN_preserved']is True
        and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False,
        'PRICE_FACT_FROZEN_TRAIN_STATISTICS_AND_CERTIFICATE')
    docs['base_full_day_data_plan']=bp;docs['base_full_day_data_result']=bd;docs['base_full_day_data_terminal']=bt
    initial, it, ip = (docs[k] for k in ('initial_result', 'initial_terminal', 'initial_plan'))
    need(ip['name'] == contract.INITIAL_NAME and ip['role'] == 'initial'
        and ip['model_function'] == contract.MODEL_FUNCTION and initial['complete'] is True
        and initial['role'] == 'initial' and initial['plan'] == plan['inputs']['initial_plan']
        and initial['training_performed'] is initial['old_weights_loaded'] is initial['test_data_used'] is False
        and initial['factory']['initial_only'] is True
        and initial['factory']['authority'] == 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
        and initial['readout']['actual_device_7250_outputs_match_factory_exactly'] is True
        and initial['readout']['state_RNG_modes_preserved'] is True
        and len(initial['readout']['prediction']['array_headers']) == 16
        and initial['readout']['native20_projection']['first_turn_is_full_preceding_hazard_CDF'] is True
        and initial['readout']['native20_projection']['additional_training_observations'] is False
        and initial['readout']['prediction']['arrays'] == plan['inputs']['initial_prediction']
        and initial['counts']['forward_rows'] == 354550 and initial['counts']['NN_forwards'] == 3694
        and initial['counts']['optimizer_updates'] == 0 and initial['counts'] == ip['limits']
        and all(initial[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends', 'plan_unchanged', 'source_qualification_unchanged')),
        'PRICE_FACT_DEV_AUTHENTIC_OWN7250_INITIAL')
    _price_fact_dev_terminal(initial, it, plan['inputs']['initial_plan'], plan['inputs']['initial_result'])
    prior, result, pt, receipt = (docs[k] for k in ('parent_scientific_plan', 'parent_scientific_result', 'parent_scientific_terminal', 'checkpoint_receipt'))
    need(prior['name'] == contract.SCI_NAME and prior['role'] == 'scientific'
        and prior['model_function'] == contract.MODEL_FUNCTION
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
        and result['checkpoints']['FINAL003694']['receipt_document'] == receipt, 'PRICE_FACT_DEV_OWN_SCI_FULL_FINAL')
    _price_fact_dev_terminal(result, pt, plan['inputs']['parent_scientific_plan'], plan['inputs']['parent_scientific_result'])
    spec = model_owner.price_fact_contract(input_normalization=docs['normalization'], input_binding=docs['input_binding'],
        architecture=plan['architecture'], task_contract=task, target_certificate=cert, fit_statistics=stats,
        direction_path_task_contract=dt, direction_path_fit_statistics=ds,
        price_fact_task_contract=price_task,price_fact_fit_statistics=ps)
    need(spec == plan['metadata']['model_contract'] == ip['metadata']['model_contract']
        == prior['metadata']['model_contract'] == initial['factory']['model_contract']
        and spec['contract_sha256'] == scope['model_contract_sha256']
        and plan['recipe'] == prior['recipe'] == ip['recipe'] == docs['recipe_reference']['recipe']
        and plan['architecture'] == prior['architecture'] == ip['architecture'] == docs['recipe_reference']['architecture'],
        'PRICE_FACT_DEV_EXACT7250_FACTORY_AND_SCI')
    shared = ('task_contract', 'target_certificate', 'fit_statistics', 'direction_path_task_contract',
        'direction_path_target_certificate', 'direction_path_fit_statistics',
        'price_fact_task_contract','price_fact_target_certificate','price_fact_fit_statistics','normalization', 'input_binding',
        'feature_snapshot', 'feature_archive', 'recipe_reference')
    need(all(ip['inputs'][k] == prior['inputs'][k] == plan['inputs'][k] for k in shared)
        and all(prior['inputs'][k] == plan['inputs'][k] for k in ('initial_plan', 'initial_result', 'initial_terminal', 'initial_prediction'))
        and docs['feature_snapshot']['archive'] == plan['inputs']['feature_archive']
        and len(docs['feature_snapshot']['arrays']) == 27
        and docs['normalization']['fit_population']['issue_rows'] == 354550
        and docs['normalization']['fit_population']['cutoff_ns'] == contract.TRAIN_UPPER_NS,
        'PRICE_FACT_DEV_IMMUTABLE_TRAIN_AND_INPUTS')
    study._dynamic_raw_lineage(plan, docs)
    need(docs['raw_plan']['source_spec']['cutoff_ns'] == contract.UPPER_NS
        and docs['raw_result']['report']['fact_period_rows']['reused_development_VAL_2026_06'] == 6024,
        'PRICE_FACT_DEV_ORIGINAL_ALL_JUNE_NATIVE_SOURCE')
    required = [v for k, v in plan['inputs'].items() if k != 'scope_authorization']
    required += [parent['plan'],parent['result'],parent['terminal'],bd['outputs']['data_qualification']]
    backups=plan['existing_input_physical_backup']
    if contract.is_matched(plan):
        candidate_refs={plan['inputs'][key]['path'] for key in contract.ABLATION_PARENT_INPUTS.values()}
        need(all(key in backups for key in CANDIDATE_BACKUPS.values()),'MATCHED_DEV_LOCAL_SCI_PARENT_PAIRS')
        original_backups={key:value for key,value in backups.items() if key not in CANDIDATE_BACKUPS.values()}
        _physical_backups(original_backups, [value for value in required if value['path'] not in candidate_refs])
        source_scope=_validate_ablation_final(plan, docs, shared)
        _validate_ablation_local_archives(plan, docs, source_scope)
    else:
        _physical_backups(backups, required)
    return docs


def _require_price_fact_source_certificate(certificate,task,inputs,data_outputs):
    from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_SCHEMA

    # The DATA producer publishes this certificate directly. Its exact file
    # SHA is authenticated by _read and by both DATA outputs and the sealed task.
    refs=task['source_refs']
    need(type(certificate) is dict
        and certificate.get('schema_version')==PRICE_FACT_SCHEMA+'_target_certificate'
        and inputs['price_fact_target_certificate']==data_outputs['price_fact_target_certificate']==refs['price_fact_target_certificate']
        and certificate.get('target_arrays')==data_outputs['price_fact_target_arrays']==refs['price_fact_target_arrays']
        and certificate.get('source_manifest')==inputs['native_manifest']==refs['native_source']
        and certificate.get('raw_tape')==inputs['raw_tape']
        and all(certificate.get(key)==task[key] for key in ('target_contract','array_headers','rows','lower_ns',
            'fit_cutoff_ns','issue_ns_sha256','source_rows_sha256'))
        and certificate.get('known_price_mask_independent_of_FSM_ATR_segments') is True
        and certificate.get('interior_gap_does_not_erase_known_endpoint') is True
        and all(certificate.get(key) is False for key in ('future_target_metadata_as_forward_input',
            'input_normalization_refit','M1_used'))
        and all(type(certificate.get(key)) is int and certificate[key]==0
            for key in ('FSM_ATR_builds','base_statistics_refits','TEST_rows')),
        'PRICE_FACT_DEV_BOUND_TRAIN_TARGET_CERTIFICATE')


def _validate_ablation_final(plan, docs, shared_inputs):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution

    def candidate(field):
        return docs[contract.ABLATION_PARENT_INPUTS[field]]

    control=docs['parent_scientific_plan']
    scope=docs['scope_authorization']['ablation_scientific']
    prior,result,terminal,receipt=(candidate(field) for field in ('plan','result','terminal','receipt'))
    _price_fact_dev_terminal(result,terminal,scope['plan'],scope['result'])
    need(execution.training_auxiliary_loss_weight(control)==1.0
        and execution.training_auxiliary_loss_weight(prior)==0.0
        and prior['name']==scope['name'] and control['role']==prior['role']=='scientific'
        and prior['model_function']==control['model_function']==contract.MODEL_FUNCTION
        and prior['recipe']==control['recipe'] and prior['architecture']==control['architecture']
        and prior['metadata']['model_contract']==control['metadata']['model_contract']
        and prior['inputs']['scope_authorization']==scope['training_source_scope'],
        'MATCHED_DEV_SCI_METHOD_ONLY')
    need(all(prior['inputs'][key]==control['inputs'][key] for key in (
        *shared_inputs,'initial_plan','initial_result','initial_terminal','initial_prediction'))
        and prior['limits']==control['limits'], 'MATCHED_DEV_SAME_TRAIN_INPUTS_AND_BUDGET')
    need(result['factory']==docs['initial_result']['factory']
        and result['complete'] is result['source_unchanged'] is result['policy_unchanged'] is result['all_input_bookends'] is True
        and result['plan_unchanged'] is result['source_qualification_unchanged'] is result['training_performed'] is True
        and result['role']=='scientific' and result['old_weights_loaded'] is result['test_data_used'] is False
        and result['counts']==prior['limits']
        and result['counts']['logical_batches_consumed']==result['counts']['optimizer_updates']==3694,
        'MATCHED_DEV_COMPLETE_ABLATION_SCI')
    need(receipt['plan']==scope['plan'] and receipt['checkpoint']==scope['checkpoint']
        and receipt['cursor']==3694 and receipt['cursor_semantics']=='complete_consecutive_TRAIN_prefix'
        and receipt['selected_canonical_batches']==[] and set(receipt['proof'])==FULL10
        and all(type(value) is str and re.fullmatch('[0-9a-f]{64}',value) for value in receipt['proof'].values())
        and result['checkpoints']['FINAL003694']['checkpoint']==scope['checkpoint']
        and result['checkpoints']['FINAL003694']['receipt']==scope['receipt']
        and result['checkpoints']['FINAL003694']['receipt_document']==receipt, 'MATCHED_DEV_COMPLETE_ABLATION_FINAL')
    return scope['training_source_scope']


def _local_archive_members(pair,plan,binding,q,writer,*,label,required):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution

    name=plan['name']
    need(type(pair) is dict and set(pair)=={'manifest','receipt'}
        and all(_typed(pair[key])['path']==str(EVIDENCE/(name+'_'+label+'_'+key.upper()+'.json'))
            for key in ('manifest','receipt')), 'MATCHED_DEV_EXACT_LOCAL_ARCHIVE_PAIR')
    manifest,receipt=(_read(pair[key]) for key in ('manifest','receipt'))
    authority_ref=_typed(manifest['plan']);authority=_read(authority_ref)
    schema=('gx1_price_fact_aux0_matched_dev_physical_backup_v1' if contract.is_matched(plan)
            else 'gx1_price_fact_scientific_physical_backup_v1')
    need(authority_ref['path']==str(EVIDENCE/(name+'_BACKUP_PLAN.json'))
        and authority['schema_version']==schema
        and authority['name']==authority['run_id']==name
        and authority['execution_plan']==binding and authority['source_qualification']==plan['source_qualification']
        and authority['source_commit']==plan['source_commit']==q['source_commit']
        and authority['scope_authorization']==plan['inputs']['scope_authorization']==q['scope_authorization']
        and authority['role']==plan['role'] and authority['model_function']==plan['model_function']==contract.MODEL_FUNCTION
        and authority['backup_operator']==q['private_operators']['backup_operator']
        and authority['storage_scope']==q['storage_scope']==contract.MATCHED_STORAGE_SCOPE
        and authority['local_archive_operator']==q['local_archive_operator']
            ==q['private_operators']['local_archive_operator']==receipt['archive_operator']==writer,
        'MATCHED_DEV_QUALIFIED_LOCAL_ARCHIVE_AUTHORITY')
    need(ref(writer['path'])==writer,'MATCHED_DEV_LOCAL_ARCHIVE_WRITER_BYTES')
    execution.validate_local_archive_receipt(receipt,manifest,pair['manifest'],
        run_id=name,label=label,authority=authority_ref)
    members={value['path']:_typed({'path':value['path'],'sha256':value['sha256']})
        for value in manifest['files']}
    need(len(members)==len(manifest['files'])
        and all(members.get(value['path'])==value for value in required),
        'MATCHED_DEV_LOCAL_ARCHIVE_MEMBER_CLOSURE')
    return manifest


def _validate_ablation_local_archives(plan,docs,source_scope):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution

    candidate=docs['scope_authorization']['ablation_scientific']
    prior=docs['ablation_scientific_plan']; result=docs['ablation_scientific_result']
    scope_ref,scope=execution.ablation_training_scope(prior)
    q=_read(prior['source_qualification']);writer=_typed(scope['local_archive_operator'])
    need(prior['name']==contract.MATCHED_CANDIDATE_NAME and scope_ref==source_scope
        and scope['storage_scope']==contract.MATCHED_STORAGE_SCOPE
        and writer['path']==str(execution.LOCAL_ARCHIVE_OPERATOR_PATH)
        and q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS' and q['operator']==prior['operator']
        and q['source_owner_scopes'][execution.TRAINING_SCHEMA]==prior['source_owners'],
        'MATCHED_DEV_EXACT_SCI005_SOURCE_Q_AND_WRITER')
    backups=plan['existing_input_physical_backup']
    source_required=[candidate['plan'],scope_ref,prior['source_qualification'],prior['operator'],writer,
        *[{'path':str(REPO/key),'sha256':value} for key,value in prior['source_owners'].items()]]
    _local_archive_members(backups[CANDIDATE_BACKUPS['SOURCE']],prior,candidate['plan'],q,writer,
        label='SOURCE',required=source_required)
    final_required=[candidate[key] for key in contract.ABLATION_PARENT_INPUTS] + [result['claim']]
    final=_local_archive_members(backups[CANDIDATE_BACKUPS['FINAL']],prior,candidate['plan'],q,writer,
        label='FINAL',required=final_required)
    need(all(final['completion'][key]==value for key,value in (
        ('claim',result['claim']),('result',candidate['result']),('terminal',candidate['terminal'])))
        and candidate['checkpoint'] in final['generated_outputs'],
        'MATCHED_DEV_EXACT_SCI005_FINAL_PRIMARY_SLOT')


def _require_ablation_closed_gate(policy,plan,docs):
    candidate=docs['scope_authorization']['ablation_scientific']
    prior=docs['ablation_scientific_plan']
    gate=policy[contract.MATCHED_CANDIDATE_NAME.lower()]
    backups=plan['existing_input_physical_backup']
    final={'manifest':gate['FINAL_manifest'],'receipt':gate['FINAL_receipt']}
    need(gate['status']=='COMPLETE_REVIEWED_FINAL_VERIFIED'
        and gate['SOURCE_backup_verified'] is gate['FINAL_backup_verified'] is True
        and all(gate[key]==candidate[key] for key in ('plan','result','terminal'))
        and gate['source_qualification']==prior['source_qualification']
        and gate['SOURCE_backup']==backups[CANDIDATE_BACKUPS['SOURCE']]
        and gate.get('FINAL_backup',final)==final==backups[CANDIDATE_BACKUPS['FINAL']]
        and all(type(gate[key]) is int and gate[key]==value for key,value in {
            'claimed_invocations':1,'completed_invocations':1,'remaining_invocations':0}.items())
        and all(gate[key] is False for key in ('execution_authorized','training_authorized',
            'scientific_fit_authorized','TEST_authorized','relaunch_authorized')),
        'MATCHED_DEV_CLOSED_PRESERVED_SCI005_PARENT')


def _ablation_restore_inputs(plan, docs):
    names={'plan':'parent_scientific_plan','result':'parent_scientific_result',
        'terminal':'parent_scientific_terminal','checkpoint':'checkpoint','receipt':'checkpoint_receipt'}
    translated={name:contract.ABLATION_PARENT_INPUTS[field] for field,name in names.items()}
    return ({**plan,'inputs':{**plan['inputs'],**{name:plan['inputs'][key] for name,key in translated.items()}}},
        {**docs,**{name:docs[key] for name,key in translated.items() if key in docs}})


def _price_fact_dev_terminal(result, terminal, plan_ref, result_ref):
    need(terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int and terminal['exit_code'] == 0
        and terminal['plan'] == result['plan'] == plan_ref and terminal['result'] == result_ref
        and terminal['claim'] == result['claim'] and terminal['source_unchanged'] is True
        and terminal['test_data_used'] is False, 'PRICE_FACT_DEV_EXACT_COMPLETE_PARENT_TERMINAL')


def _price_fact_dev_validate_gate(policy, plan, binding, *, admitted, documents):
    need(all(policy.get(k) is False for k in FLAGS), 'PRICE_FACT_DEV_GLOBAL_FLAGS_CLOSED')
    work = policy['current_work']['direction_low_adverse_work']
    node_key='price_fact_matched_dev' if contract.is_matched(plan) else 'price_fact_frozen_dev'
    node = work['direction_path_work'][node_key]; gate = policy.get(plan['stage'], {})
    job = node.get('jobs', {}).get(contract.ROLE, {})
    need(node['scope_authorization'] == plan['inputs']['scope_authorization']
        and node['source_preparation_authorized'] is True
        and node['source_qualification'] == gate.get('source_qualification') == plan['source_qualification']
        and job.get('stage') == plan['stage'] and job.get('plan') == gate.get('plan') == binding,
        'PRICE_FACT_DEV_NORMATIVE_JOB')
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
        and gate.get('execution_authorized') is admitted
        and all(gate.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
            'bounded_optimizer_updates_authorized', 'TEST_authorized', 'relaunch_authorized'))
        and all(type(gate.get(k)) is int and gate[k] == v for k, v in
            {'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0,
             'remaining_invocations': int(admitted)}.items()), 'PRICE_FACT_DEV_ZERO_UPDATE_ONE_USE_GATE')
    q = _read(plan['source_qualification'])
    need(q['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS' and q['operator'] == plan['operator']
        and q['source_commit'] == plan['source_commit'] and q['scope_authorization'] == plan['inputs']['scope_authorization']
        and q['source_owner_scopes'][contract.schema_for(plan)] == plan['source_owners'], 'PRICE_FACT_DEV_SOURCE_Q')
    matched=contract.is_matched(plan)
    if matched:
        _require_ablation_closed_gate(policy, plan, documents)
    if admitted:
        need(work['active_stage'] == plan['stage'] and work['active_plan'] == binding
            and work['prepared_plan'] is None and gate.get('SOURCE_backup_verified') is True, 'PRICE_FACT_DEV_ACTIVE_SOURCE')
        required = [binding, plan['source_qualification'], plan['operator'],
            *[v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'],
            *[{'path': str(REPO/k), 'sha256': v} for k, v in plan['source_owners'].items()]]
        if matched:
            writer=contract.validate_matched_archive_scope(documents['scope_authorization'])
            _local_archive_members(gate['SOURCE_backup'],plan,binding,q,writer,
                label='SOURCE',required=[*required,writer])
        else:
            _physical_backups({'SOURCE': gate['SOURCE_backup']}, required)


def price_fact_dev_inspect(path, sha256, *, admitted):
    facts = contract.launch_facts(path, sha256); plan = contract.read_plan(path, sha256)
    guard = _price_fact_dev_payload_guard(plan)
    need(Path.cwd() == REPO, 'PRICE_FACT_DEV_CURRENT'); _source(plan)
    docs = _price_fact_dev_documents(plan); pref = ref(POLICY)
    _price_fact_dev_validate_gate(_read(pref), plan, {'path': str(path), 'sha256': sha256}, admitted=admitted, documents=docs)
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(not torch.cuda.is_initialized(), 'PRICE_FACT_DEV_METADATA_NO_CUDA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(plan['metadata']['runtime'], live)
    need(guard['physical_payload_opens'] == {}, 'PRICE_FACT_DEV_METADATA_NO_PAYLOAD')
    return {'plan': {'path': str(path), 'sha256': sha256}, 'plan_value': plan, 'policy': pref,
        'output_root': facts['output_root'], 'preflight': not admitted, 'live_runtime': live,
        'payload_guard': guard, 'documents': docs}


def _price_fact_dev_payload_guard(plan):
    inputs = {v['path'] for v in plan['inputs'].values() if Path(v['path']).suffix in BINARY}
    root = Path(plan['output_root']); outputs = {str(root/n) for n in plan['output_names'] if Path(n).suffix in BINARY}
    state = {'enabled': False, 'denied_attempts': 0, 'physical_payload_opens': {}}
    def deny(path):
        state['denied_attempts'] += 1
        raise PermissionError('PRICE_FACT_DEV_UNBOUND_OR_WRITE_PAYLOAD:'+path)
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
            allowed = os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0)|getattr(os, 'O_BINARY', 0)
            canonical = str(p.parent/m.group(1)) if m else None
            if not m or path != str(p) or canonical not in outputs or mode is not None or type(flags) is not int or flags not in (allowed, allowed|getattr(os, 'O_CLOEXEC', 0)): deny(path)
            path = canonical
        else:
            writing = isinstance(mode, str) and any(c in mode for c in 'wa+x') or isinstance(flags, int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if path not in inputs|outputs or writing or (
                path in inputs and path not in state.get('active_inputs', inputs)
            ):
                deny(path)
        state['physical_payload_opens'][path] = state['physical_payload_opens'].get(path, 0)+1
    sys.addaudithook(audit)
    return state


def _price_fact_dev_context(plan, docs, counts, root):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import native_m5_price_fact_targets_v1 as price_targets
    provider=_load_provider(plan,counts);tape=_load_tape(plan,docs,counts)
    tape=study._dynamic_train_prefix(tape,contract.UPPER_NS)
    take=np.flatnonzero((tape.issue_ns>=contract.LOWER_NS)&(tape.issue_ns<contract.UPPER_NS))
    issue=np.ascontiguousarray(tape.issue_ns[take]);source_rows=np.ascontiguousarray(tape.source_row[take])
    need(len(issue)==contract.REGISTERED_ROWS and tape.issue_ns[0]<contract.LOWER_NS,'PRICE_FACT_DEV_ALL6024_FULL_PREFIX')
    qualification=_qualify_provider(provider,issue,source_rows,docs['normalization'],docs['input_binding']);_count(counts,'full_input_qualifications')
    closure=target.dynamic_transition_contract()['closure_contract']
    need(docs['direction_path_task_contract']['target_contract']==target.direction_path_target_contract(),'PRICE_FACT_DEV_FROZEN_TARGET_SEMANTICS')
    state_tape=target.build_dynamic_transition_tape(tape,source_closure_contract=closure,max_rows=len(tape.issue_ns));_count(counts,'dynamic_tape_builds')
    chunk_rows=target.DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS
    direction={key:np.empty(target._direction_path_shape(key,len(issue)),dtype=dtype)
        for key,dtype in target.DIRECTION_PATH_ARRAY_DTYPES.items()}
    price={'issue_ns':issue,'source_rows':source_rows,'issue_close_price':np.empty(len(issue),np.float64),
        'net_change_bps':np.empty((len(issue),288),np.float64),'net_price_known':np.empty((len(issue),288),bool)}
    for left in range(0,len(issue),chunk_rows):
        right=min(left+chunk_rows,len(issue))
        chunk=target.project_direction_path_targets(tape,state_tape,issue[left:right],fold_upper_ns=contract.UPPER_NS,max_rows=chunk_rows)
        _count(counts,'direction_path_projection_calls')
        need(set(chunk)==set(direction) and np.array_equal(chunk['issue_ns'],issue[left:right])
            and np.array_equal(chunk['source_rows'],source_rows[left:right]),'PRICE_FACT_DEV_EXACT_JUNE_SOURCE_ROWS')
        for key in direction:direction[key][left:right]=chunk[key]
        del chunk
        quote=price_targets.project_price_fact_targets(tape,issue[left:right],fold_upper_ns=contract.UPPER_NS,max_rows=chunk_rows)
        _count(counts,'price_fact_projection_calls')
        need(np.array_equal(quote['issue_ns'],issue[left:right])and np.array_equal(quote['source_rows'],source_rows[left:right]),'PRICE_EXACT_JUNE_SOURCE_JOIN')
        for key in('issue_close_price','net_change_bps','net_price_known'):price[key][left:right]=quote[key]
        del quote
    state=tape.gather_fully_future_state(issue,fold_upper_ns=contract.UPPER_NS,source_closure_contract=closure);_count(counts,'legacy_state_gathers')
    raw=tape.gather_issue_path(issue,fold_upper_ns=contract.UPPER_NS,fit_levels=None);_count(counts,'raw35_gathers')
    legacy=price_fact_dev_legacy_projection(state,raw,issue,source_rows)
    for left in range(0,len(issue),chunk_rows):
        right=min(left+chunk_rows,len(issue))
        objective._direction_path_truth({key:value[left:right]for key,value in direction.items()},
            rows=right-left,fold_upper_ns=contract.UPPER_NS)
        price_targets.require_price_fact_truth({key:value[left:right]for key,value in price.items()},fold_upper_ns=contract.UPPER_NS,max_rows=chunk_rows)
        objective._joint_state_path_masks({key:value[left:right]for key,value in legacy['state_truth'].items()},
            rows=right-left,fold_upper_ns=contract.UPPER_NS,
            observation_contracts=docs['task_contract']['observation_contracts'],observation_role='DEV')
    arrays={**direction,**{'state__'+k:v for k,v in legacy['state_truth'].items()},
        **{k:legacy[k]for k in('target_atr','target_mask','target_available_ns')}}
    arrays.update({key:price[key]for key in('issue_close_price','net_change_bps','net_price_known')})
    need(len(arrays)==40,'PRICE_FACT_DEV_COMPACT22_PLUS_LEGACY15')
    published=study._publish_direction_path_npz(root,'DEV_JUNE_TARGETS.npz',arrays);target_ref=published['arrays']
    for key in ('target_prepublication_validations','target_archive_writes','target_archive_readbacks'):_count(counts,key)
    _count(counts,'target_arrays_readback',40)
    certificate=contract._seal({'schema_version':contract.SCHEMA+'_targets','population_role':'DEV_JUNE2026',
        'rows':len(issue),'lower_ns':contract.LOWER_NS,'observation_cutoff_ns':contract.UPPER_NS,'target_arrays':target_ref,
        'array_headers':published['array_headers'],'direction_path_target_contract':target.direction_path_target_contract(),
        'price_fact_target_contract':price_targets.price_fact_target_contract(),
        'price_known_independent_of_FSM_ATR':True,'observed_endpoint_survives_missing_interior_bar':True,
        'legacy_state_observation_contract':docs['task_contract']['observation_contracts']['DEV'],
        'legacy_continuous_target_names':docs['task_contract']['target_names'],'source_manifest':plan['inputs']['native_manifest'],
        'raw_tape':plan['inputs']['raw_tape'],'raw_array_inventory':76,'raw_arrays_decoded':64,'raw_retained_arrays':59,'raw_row_validation_arrays':5,
        'whole_stored_pre_July_FSM_history':True,'FSM_restart_at_June':False,'TRAIN_state_tape_extended_or_imputed':False,
        'all_registered_June_issues_preserved':True,'UNKNOWN_preserved':True,'TRAIN_statistics_modified':False,
        'future_target_metadata_as_model_input':False,'TEST_rows':0})
    cert_ref=publish(root,'DEV_JUNE_TARGET_CERTIFICATE.json',certificate)
    for value in arrays.values():value.flags.writeable=False
    for value in price.values():value.flags.writeable=False
    return {'provider':provider,'normalization':docs['normalization'],'input_binding':docs['input_binding'],
        'target':legacy,'direction_truth':direction,'price_truth':price,'price_task':docs['price_fact_task_contract'],
        'price_statistics':docs['price_fact_fit_statistics'],'task':docs['task_contract'],
        'statistics':docs['fit_statistics'],'direction_task':docs['direction_path_task_contract'],
        'direction_statistics':docs['direction_path_fit_statistics'],'rows':len(issue)}, {
        'input_qualification':qualification,'target_arrays':target_ref,'target_certificate':cert_ref}


def _price_fact_dev_restore(model, checkpoint, plan, docs):
    import torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    prior, result, receipt = (docs[k] for k in ('parent_scientific_plan', 'parent_scientific_result', 'checkpoint_receipt'))
    trajectory = _main_worker()._price_training_trajectory(prior, [n for n, _ in model.trainable_named_parameters()])
    need(result['trajectory'] == trajectory, 'PRICE_FACT_DEV_CANONICAL_SCI_TRAJECTORY')
    keys = {'schema_version', 'trajectory', 'producer', 'position', 'model_state', 'optimizer_state',
        'scheduler_state', 'rng_state', 'training', 'optimizer_parameter_names', 'steps', 'scores'}
    need(type(checkpoint) is dict and set(checkpoint) == keys
        and checkpoint['schema_version'] == 'gx1_native_future_state_training_checkpoint_v1'
        and checkpoint['trajectory'] == trajectory and checkpoint['producer']['original_plan'] == plan['inputs']['parent_scientific_plan']
        and checkpoint['position'] == train.position(trajectory['schedule'], 3694)
        and checkpoint['steps'] == result['steps'] and len(checkpoint['steps']) == 3694
        and checkpoint['scores'] == {'INITIAL': plan['inputs']['initial_result']}
        and checkpoint['scheduler_state'] is None and checkpoint['training'] is True
        and train.checkpoint_proof(checkpoint) == receipt['proof'], 'PRICE_FACT_DEV_AUTHENTIC_FULL10_BEFORE_COPY')
    schedule = trajectory['schedule']
    need(all(type(record) is dict and type(record.get('logical_index')) is int
        and record['logical_index'] == i and type(record.get('canonical_batch')) is int
        and record['canonical_batch'] == i and type(record.get('rows')) is int
        and record['rows'] == (schedule['tail_rows'] if i == schedule['batches_per_pass']-1 else schedule['batch_rows'])
        and record.get('optimizer_update_applied') is schedule['update_flags'][i]
        for i, record in enumerate(checkpoint['steps'])), 'PRICE_FACT_DEV_EXACT_CHRONOLOGICAL_SCI_STEP_RECORDS')
    # This is the DEV launch runtime, not a newly sampled or checkpoint runtime.
    train.runtime_compatible(trajectory['runtime_compatibility'], plan['metadata']['runtime'])
    need(checkpoint['optimizer_parameter_names'] == [n for n, _ in model.trainable_named_parameters()]
        == trajectory['optimizer_parameter_names'], 'PRICE_FACT_DEV_PARAMETER_NAMES_NO_OPTIMIZER')
    expected = model.state_dict(); state = checkpoint['model_state']
    need(set(state) == set(expected), 'PRICE_FACT_DEV_STRICT7250_STATE_KEYS')
    for key, value in state.items():
        need(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
            and value.shape == expected[key].shape and value.dtype == expected[key].dtype
            and bool(torch.isfinite(value).all()), 'PRICE_FACT_DEV_STRICT7250_HEADER:'+key)
    modules = dict(model.named_modules(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    for key, value in buffers.items():
        owner, _, name = key.rpartition('.')
        persistent = name not in modules[owner]._non_persistent_buffers_set
        need((key in expected) is persistent, 'PRICE_FACT_DEV_BUFFER_PERSISTENCE:'+key)
        if persistent:
            need(core.state_sha(state[key]) == core.state_sha(value), 'PRICE_FACT_DEV_IMMUTABLE_IDENTITY:'+key)
    # Nonpersistent buffers come from the qualified factory and are absent from the checkpoint.
    need(study._outside(model) == receipt['outside'], 'PRICE_FACT_DEV_FACTORY_OUTSIDE_BEFORE_COPY')
    addresses = {key: value.data_ptr() for key, value in buffers.items()}
    rng = core.state_sha(core.training_rng()); modes = {k: v.training for k, v in modules.items()}
    model.load_state_dict(state, strict=True)
    restored_buffers = dict(model.named_buffers(remove_duplicate=False))
    need(restored_buffers.keys() == buffers.keys() and all(
        restored_buffers[key] is value and value.data_ptr() == addresses[key] for key, value in buffers.items()),
        'PRICE_FACT_DEV_BUFFER_ALIAS_IDENTITY_AFTER_COPY')
    need(core.state_sha(model.state_dict()) == receipt['proof']['model_state']
        and core.state_sha(core.training_rng()) == rng
        and {k: v.training for k, v in model.named_modules(remove_duplicate=False)} == modes
        and study._outside(model) == receipt['outside'] and train.checkpoint_proof(checkpoint) == receipt['proof'],
        'MODEL_FUNCTION_ONLY_FULL10_RNG_MODES_OUTSIDE')
    return {'checkpoint': plan['inputs']['checkpoint'], 'original_plan': plan['inputs']['parent_scientific_plan'],
        'cursor': 3694, 'full10_proof': receipt['proof'], 'all10_authenticated_before_copy': True,
        'all10_preserved_after_copy': True, 'model_state_strict_restored': True,
        'optimizer_constructed_or_restored': False, 'checkpoint_RNG_restored': False,
        'process_RNG_and_modes_preserved': True, 'current_runtime_bound_to_DEV_plan': True,
        'new_cold_training_resume_claimed': False}


def _price_panel_writer(root):
    from gx1.audit import native_m5_price_path_research_v1 as io_owner
    written=set()
    def writer(reference,packet):
        need(reference in contract.PRICE_REPORT_NAMES and reference not in written,'EXACT_PRICE_REPORT_ROLE')
        binding=io_owner.publish_json(root,contract.PRICE_REPORT_NAMES[reference],packet)
        written.add(reference);return binding
    def finish():
        need(written==set(contract.PRICE_REPORT_NAMES),'COMPLETE_THREE_PRICE_PACKETS')
        return {'complete_reference_packets':3,'plain_JSON_all_details_preserved':True,
                'large_detail_packets_embedded_in_RESULT':False}
    return writer,finish


def _price_fact_dev_scores(prediction,initial,ctx,docs,*,root):
    from gx1.audit import native_m5_price_fact_evidence_v1 as evidence
    scores=base._direction_path_dev_scores(prediction,initial,ctx,docs,root=root)
    writer,finish=_price_panel_writer(root)
    price=evidence.price_fact_score_sums(model_output={k:prediction[k]for k in PRICE_KEYS},
        initial_output={k:initial[k]for k in PRICE_KEYS},price_truth=ctx['price_truth'],direction_truth=ctx['direction_truth'],
        task_contract=docs['price_fact_task_contract'],fit_statistics=docs['price_fact_fit_statistics'],
        base_full_day_fit_statistics=docs['direction_path_fit_statistics'],fold_upper_ns=contract.UPPER_NS,
        chunk_rows=4096,panel_writer=writer)
    scores.update(schema_version=contract.SCHEMA+'_score',price_fact_metrics=price,price_report_storage=finish(),
        current_phase_quality=price['current_phase_quality'],auxiliary_direction_quality=scores['current_phase_quality'],
        frozen_TRAIN_global_M=docs['price_fact_fit_statistics']['global_TRAIN_M'],
        frozen_TRAIN_base_full_day_M=docs['direction_path_fit_statistics']['global_TRAIN_M'],
        qualification_status='DECLARED_PRIMARY_PRICE_COMPARISON_NOT_JOINT_PATH_OR_TRADING_ACCEPTANCE')
    return scores


def price_fact_dev_initial_reference(plan,docs,ctx,counts):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    measured,proof=_main_worker()._price_initial_constants(plan,docs,ctx,counts)
    task=docs['price_fact_task_contract'];n=ctx['rows']
    shapes={**{k:(n,5)for k in study.JOINT_OUTPUT_KEYS[:3]},
        'joint_path_mean_atr':(n,5,7),'joint_path_prediction_valid':(n,5,7),
        **{k:(n,*shape)for k,shape in zip(study.DIRECTION_PATH_KEYS,objective._DIRECTION_PATH_SHAPES)},
        **{k:(n,288)for k in PRICE_KEYS}}
    need(type(measured)is dict and set(measured)==set(shapes)
        and proof['actual_archive_arrays']==16 and proof['TRAIN_rows']==354550
        and proof['reference_rows']==n and proof['all_original_TRAIN_rows_and_constants_verified']is True
        and proof['CPU_reconstruction_used_as_REFERENCE']is proof['trained_model_used_as_REFERENCE']is False
        and all(proof['TRAIN_'+key+'_sha256']==task[key+'_sha256']for key in('issue_ns','source_rows'))
        and set(proof['actual_F32_constants_sha256'])==set(shapes),'ACTUAL_OWN_INITIAL_ALL16_ARCHIVE_AUTHENTICATED')
    for key,shape in shapes.items():
        value=measured[key];dtype=np.bool_ if key=='joint_path_prediction_valid'else np.float32
        need(isinstance(value,np.ndarray)and value.shape==shape and value.dtype==dtype
            and digest(np.ascontiguousarray(value[0]))==proof['actual_F32_constants_sha256'][key],
            'ACTUAL_INITIAL_MEASURED_CONSTANT:'+key)
        for left in range(0,n,96):
            block=value[left:left+96]
            need((value.dtype==np.bool_ or np.isfinite(block).all())
                and np.array_equal(block,np.broadcast_to(value[0],block.shape)),'ACTUAL_INITIAL_CONSTANT_ROWS:'+key)
    return measured,{**proof,'DEV_rows':n,
        'reference_origin':'authenticated_own_INITIAL_actual_device_F32_values_broadcast_to_DEV'}


def _price_fact_dev_inference(plan, root, docs, counts):
    ctx,data=_price_fact_dev_context(plan,docs,counts,root)
    initial,initial_proof=price_fact_dev_initial_reference(plan,docs,ctx,counts)
    initial_ref=publish(root,'INITIAL_REFERENCE_AUTHENTICATION.json',{**initial_proof,'initial_plan':plan['inputs']['initial_plan'],
        'initial_result':plan['inputs']['initial_result'],'initial_prediction':plan['inputs']['initial_prediction']})
    matched=contract.is_matched(plan)
    control,control_comparison=_price_fact_dev_arm(plan,root,docs,counts,ctx,initial,observe=matched)
    if matched:
        candidate_root=root/contract.ABLATION_OUTPUT_DIR
        candidate_root.mkdir()
        candidate_plan,candidate_docs=_ablation_restore_inputs(plan,docs)
        candidate,candidate_comparison=_price_fact_dev_arm(
            candidate_plan,candidate_root,candidate_docs,counts,ctx,initial,observe=True)
        comparison=_matched_price_comparison(control_comparison,candidate_comparison,ctx)
        control['matched_ablation']=candidate
        control['matched_comparison']=publish(root,contract.MATCHED_REPORT,comparison)
    qualification_ref=publish(root,'INPUT_QUALIFICATION.json',data['input_qualification'])
    _count(counts,'DEV_rows',ctx['rows'])
    return {**control,**data,'input_qualification':qualification_ref,
        'initial_reference_authentication':initial_ref}


def _price_fact_dev_arm(plan,root,docs,counts,ctx,initial,*,observe):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner

    core.future_cuda_seed_and_runtime(plan)
    model=_main_worker()._build_price_model(plan,docs,ctx,torch.device('cuda:0'))
    _count(counts,'model_constructions');need(model.research_objective==plan['metadata']['model_contract'],'PRICE_FACT_DEV_FRESH_FACTORY_MODEL')
    core.require_checkpoint_parent_stopped(docs['checkpoint_receipt']['parent_process'])
    need(ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'PRICE_FACT_DEV_CHECKPOINT_BEFORE_SHA')
    checkpoint=torch.load(plan['inputs']['checkpoint']['path'],map_location='cpu',weights_only=True);_count(counts,'checkpoint_loads')
    need(ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'PRICE_FACT_DEV_CHECKPOINT_AFTER_SHA')
    authenticated=_price_fact_dev_restore(model,checkpoint,plan,docs);_count(counts,'model_restores');del checkpoint
    checkpoint_ref=publish(root,'CHECKPOINT_AUTHENTICATION.json',authenticated)
    n=ctx['rows'];before,outside=study._state(model),study._outside(model)
    prediction={'issue_ns':ctx['target']['issue_ns'],'source_rows':ctx['target']['source_rows'],
        **{k:np.empty((n,5),np.float32)for k in study.JOINT_OUTPUT_KEYS[:3]},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool),
        **{k:np.empty((n,*shape),np.float32)for k,shape in zip(study.DIRECTION_PATH_KEYS,objective._DIRECTION_PATH_SHAPES)},
        **{key:np.empty((n,288),np.float32)for key in PRICE_KEYS}}
    hashes={k:hashlib.sha256()for k in study.DYNAMIC_KEYS};projection_dtypes={}
    gate_hook,gate_summary=_matched_gate_observer(model,counts,n) if observe else (None,None)
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_main_worker()._price_forward(model,ctx,take,counts)
                for key in study.JOINT_OUTPUT_KEYS+study.DIRECTION_PATH_KEYS+PRICE_KEYS:
                    value=out[key];dtype=torch.bool if key=='joint_path_prediction_valid'else torch.float32
                    need(isinstance(value,torch.Tensor)and value.dtype==dtype
                        and tuple(value.shape)==(len(take),*prediction[key].shape[1:])
                        and (dtype==torch.bool or bool(torch.isfinite(value).all())),'ALL16_RAW_OUTPUT_HEADERS:'+key)
                    prediction[key][take]=value.cpu().numpy()
                projected=model_owner.native_direction_path_projection(out,chunk_rows=96);_count(counts,'native_projection_calls')
                for key,value in projected.items():
                    array=np.ascontiguousarray(value.cpu().numpy());need(np.isfinite(array).all(),'PRICE_FACT_DEV_NATIVE20_FINITE')
                    hashes[key].update(memoryview(array).cast('B'));projection_dtypes[key]=array.dtype.str
    finally:
        if gate_hook is not None:
            gate_hook.remove()
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(study._state(model)==before and study._outside(model)==outside,'PRICE_FACT_DEV_FROZEN_MODEL_RNG_MODES_OUTSIDE')
    scores=_price_fact_dev_scores(prediction,initial,ctx,docs,root=root);_count(counts,'score_calls',5)
    saved=study._publish_direction_path_npz(root,'DEV_JUNE.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    _count(counts,'prediction_arrays_readback',16)
    need(study._state(model)==before and study._outside(model)==outside,'PRICE_FACT_DEV_PUBLICATION_BOOKEND')
    comparison=(_matched_arm_measurements(prediction,ctx,scores,gate_summary(),counts) if observe else None)
    score_ref=publish(root,'DEV_JUNE_SCORE.json',scores)
    return {'population_role':'DEV_JUNE2026','rows':n,'prediction':saved,'score':score_ref,
        'checkpoint_authentication':checkpoint_ref,
        'report_storage':scores['report_storage'],'price_report_storage':scores['price_report_storage'],
        'native20_projection':{'array_headers':{k:{'shape':[n,5],'dtype':projection_dtypes[k],'sha256':v.hexdigest()}for k,v in hashes.items()},
            'state_query_indices':list(target_owner.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES),'hazard_query_indices':list(target_owner.DIRECTION_PATH_NATIVE_HAZARD_QUERY_INDICES),'first_turn_is_full_preceding_hazard_CDF':True,
            'additional_training_observations':False,'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True},
        'state_RNG_modes_outside_preserved':True,'training_performed':False,'June_is_reused_development':True,
        'full_requested_scope_qualified':False},comparison


def _matched_gate_observer(model,counts,n):
    from gx1.contracts.entry_exit_feature_base_v1 import ENTRY_MTF_CONTEXT_TIMEFRAMES

    block=model.backbone
    families=tuple(block._specialist_names)
    timeframes=tuple(ENTRY_MTF_CONTEXT_TIMEFRAMES)
    need(len(families)==8 and 'session_regime_encoder' in families
        and tuple(block._mtf_specialist_names)==families and len(timeframes)==5,'MATCHED_DEV_GATE_AXES')
    sums={'specialist_gate':np.zeros(len(families),dtype=np.float64),
        'tf_gate':np.zeros(len(timeframes),dtype=np.float64),
        'family_tf_cooperation_gate':np.zeros(len(families)*len(timeframes),dtype=np.float64)}
    seen=0
    forwards=0

    def observe(_module,_args,output):
        nonlocal seen,forwards
        rows=len(output['specialist_gate'])
        need(0<rows<=contract.BATCH_ROWS and seen+rows<=n,'MATCHED_DEV_GATE_ROWS')
        for key,total in sums.items():
            gate=output[key].detach().cpu().numpy()
            need(gate.shape==(rows,len(total)) and np.isfinite(gate).all(),'MATCHED_DEV_GATE:'+key)
            total += gate.sum(axis=0,dtype=np.float64)
        seen += rows
        forwards += 1
        _count(counts,'gate_forward_observations')

    def finish():
        need(seen==n and forwards==(n+contract.BATCH_ROWS-1)//contract.BATCH_ROWS,'MATCHED_DEV_GATE_COVERAGE')
        grid=(sums['family_tf_cooperation_gate']/n).reshape(len(timeframes),len(families))
        return {'rows':seen,'forwards':forwards,
            'local_post_attention_by_family':dict(zip(families,(sums['specialist_gate']/n).tolist())),
            'by_timeframe':dict(zip(timeframes,(sums['tf_gate']/n).tolist())),
            'cooperation_by_timeframe_family':{tf:dict(zip(families,row.tolist())) for tf,row in zip(timeframes,grid)},
            'causal_feature_importance_claimed':False}

    return block.register_forward_hook(observe),finish


def _matched_arm_measurements(prediction,ctx,scores,gates,counts):
    from gx1.audit.native_m5_frozen_calendar_rank_v1 import calendar_price_rank_arrays

    ranked=calendar_price_rank_arrays(prediction=prediction,price_truth=ctx['price_truth'],
        rows=ctx['rows'],calendar_months=('2026-06',),fit_cutoff_ns=contract.UPPER_NS)
    _count(counts,'calendar_rank_score_calls')
    quality=scores['price_fact_metrics']['current_phase_quality']
    return {'rank':ranked['calendar_months']['2026-06']['per_lead'],'primary':quality['primary'],
        'supported_primary_price_gain':quality['supported_primary_price_gain'],'gates':gates}


def _matched_price_comparison(control,ablation,ctx):
    import math

    priors=('own_INITIAL_F32','frozen_TRAIN_F64')
    need(all(control['primary'][key]==ablation['primary'][key] for key in priors),'MATCHED_DEV_IDENTICAL_PRICE_PRIORS')
    c=control['primary']['model']['all_price_known']
    a=ablation['primary']['model']['all_price_known']
    need(c['direction_known_count']==a['direction_known_count']>0
        and c['class_counts_down_zero_up']==a['class_counts_down_zero_up'],'MATCHED_DEV_IDENTICAL_POOLED_PRICE_SUPPORT')
    need(set(control['rank'])==set(ablation['rank']),'MATCHED_DEV_IDENTICAL_RANK_LEADS')
    known=c['direction_known_count']

    def primary(packet):
        up=sum(row[2] for row in packet['confusion_true_by_prediction_with_unresolved'])
        return {'UP_predictions':up,'UP_prediction_share':up/known,'price_NLL':packet['ternary_NLL'],
            'price_Brier':packet['ternary_Brier'],'normalized_price_MSE':packet['MSE_over_TRAIN_RMS_squared'],
            'accuracy':packet['accuracy'],'observed_UP_share':packet['class_counts_down_zero_up'][2]/known}

    lead_report={}
    pairs=0
    for lead,c_rank in control['rank'].items():
        a_rank=ablation['rank'][lead]
        fields=('within_month_positive_negative_pairs','AUC_status','class_counts_DOWN_EXACT_ZERO_UP','unknown_count')
        need(all(c_rank[key]==a_rank[key] for key in fields),'MATCHED_DEV_IDENTICAL_RANK_SUPPORT:'+lead)
        pair_count=c_rank['within_month_positive_negative_pairs']
        old_auc=c_rank['scores']['net_price_up_logit']['AUC']
        new_auc=a_rank['scores']['net_price_up_logit']['AUC']
        lead_report[lead]={'pairs':pair_count,'status':c_rank['AUC_status'],'control_AUC':old_auc,
            'ablation_AUC':new_auc,'AUC_delta':new_auc-old_auc if pair_count else None}
        pairs += pair_count
    rank_delta=math.fsum(cell['pairs']*cell['AUC_delta'] for cell in lead_report.values() if cell['pairs'])/pairs if pairs else None
    c_primary,a_primary=primary(c),primary(a)
    prior_scores={key:primary(control['primary'][key]['all_price_known']) for key in priors}
    gate_key='session_regime_encoder'
    control_gate=control['gates']['local_post_attention_by_family'][gate_key]
    ablation_gate=ablation['gates']['local_post_attention_by_family'][gate_key]
    return {'schema_version':contract.MATCHED_SCHEMA+'_comparison','population_role':'DEV_JUNE2026','rows':ctx['rows'],
        'issue_ns_sha256':digest(ctx['price_truth']['issue_ns']),'source_rows_sha256':digest(ctx['price_truth']['source_rows']),
        'price_known_mask_sha256':digest(ctx['price_truth']['net_price_known']),'observation_cutoff_ns':contract.UPPER_NS,
        'known_price_outcomes':known,'primary':{'control':c_primary,'ablation':a_primary,**prior_scores},
        'ablation_minus_control':{key:a_primary[key]-c_primary[key] for key in
            ('UP_prediction_share','price_NLL','price_Brier','accuracy')},
        'lower_UP_prediction_share':a_primary['UP_predictions']<c_primary['UP_predictions'],
        'price_NLL_below_control_and_both_priors':all(a_primary['price_NLL']<ref['price_NLL']
            for ref in (c_primary,*prior_scores.values())),
        'ablation_supported_primary_price_gain':ablation['supported_primary_price_gain'],
        'calendar_rank':{'score':'net_price_up_logit','per_lead':lead_report,
            'within_month_pairs':pairs,'pair_weighted_delta_across_leads':rank_delta,
            'rank_at_least_control':None if rank_delta is None else rank_delta>=0},
        'gates':{'control':control['gates'],'ablation':ablation['gates'],
            'session_regime_local_weight_delta':ablation_gate-control_gate},
        'gate_is_descriptive':True,'training_performed':False,'TEST_rows':0,'June_is_reused_development':True}


def price_fact_dev_run(path, sha256, *, preflight=False, firewall=None):
    global _DIRECTION_FIREWALL
    if firewall is not None:_DIRECTION_FIREWALL=firewall
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get('denied_attempts') == 0, 'NAMED_FIREWALL')
    bound = price_fact_dev_inspect(path, sha256, admitted=not preflight); plan = bound['plan_value']
    proof = contract.require_execution(path, sha256, bound_metadata=bound)
    if preflight: return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL', 'plan': bound['plan'], 'execution': proof}
    root = Path(bound['output_root']); root.mkdir()
    claim = publish(root, 'CLAIM.json', {'plan': bound['plan'], 'policy': bound['policy'], 'role': contract.ROLE,
        'pid': os.getpid(), 'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': proof})
    counts = dict.fromkeys(plan['limits'], 0); guard = bound['payload_guard']; guard['enabled'] = True
    def timeout(_s, _f): raise TimeoutError('PRICE_FACT_DEV_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); started = time.monotonic()
    try:
        report = _price_fact_dev_inference(plan, root, bound['documents'], counts)
        need(counts == plan['limits'], 'PRICE_FACT_DEV_EXACT_WORK_COUNTS'); _source(plan)
        need(ref(POLICY) == bound['policy'] and ref(path) == bound['plan']
            and ref(plan['source_qualification']['path']) == plan['source_qualification'], 'PRICE_FACT_DEV_POLICY_PLAN_Q_BOOKENDS')
        for key, value in plan['inputs'].items(): need(ref(value['path']) == value, 'PRICE_FACT_DEV_INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens'] == plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts'] == _DIRECTION_FIREWALL['denied_attempts'] == 0, 'PRICE_FACT_DEV_EXACT_IO_FIREWALL')
        paths={str(p.relative_to(root)) for p in root.rglob('*')}
        directories={contract.ABLATION_OUTPUT_DIR} if contract.is_matched(plan) else set()
        need(paths == (set(plan['output_names'])-{'RESULT.json', 'TERMINAL.json'})|directories,
            'PRICE_FACT_DEV_OUTPUT_INVENTORY')
        result = publish(root, 'RESULT.json', {'schema_version': contract.schema_for(plan)+'_result',
            'complete': True, 'role': contract.ROLE, 'plan': bound['plan'], 'claim': claim, **report,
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


# Root registers these hooks in the existing capped dispatcher; old routes stay distinct.
inspect=price_fact_dev_inspect
run=price_fact_dev_run


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json',required=True);parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    result=run(args.plan_json,args.plan_sha256,preflight=args.preflight)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()
