"""One-use 2023 targets and zero-update inference with the frozen F1 model."""
from __future__ import annotations

_DIRECTION_FIREWALL = None
if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL = install_native_m5_direction_io_firewall()

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_direction_path_readout_v1 as ancestry
from gx1.audit import native_m5_low_adverse_data_v1 as data_owner
from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.audit import native_m5_low_adverse_runtime_v1 as runtime_owner
from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
from gx1.contracts import native_m5_low_adverse_frozen_eval_v1 as contract

SCHEMA = 'gx1_native_m5_low_adverse_frozen_eval_v1_plan'
SELF = 'gx1/audit/native_m5_low_adverse_frozen_eval_v1.py'
SELF_TEST = 'tests/test_native_m5_low_adverse_frozen_eval_v1.py'
NEW_SOURCES = {SELF, SELF_TEST, 'gx1/contracts/native_m5_low_adverse_frozen_eval_v1.py',
    'tests/test_native_m5_low_adverse_frozen_eval_contract_v1.py',
    'gx1/audit/native_m5_low_adverse_frozen_metrics_v1.py',
    'tests/test_native_m5_low_adverse_frozen_metrics_v1.py',
    'gx1/scripts/compare_entry_direction_saved_bps_v1.py',
    'gx1/scripts/compare_entry_direction_matched_exposure_v1.py'}
EVIDENCE = data_owner.EVIDENCE
WORK = 'direction_low_adverse_work'
NODE = 'next_M5_frozen_2023_evaluation'
DESIGN = {'path': str(EVIDENCE/'M5_FROZEN_2023_DESIGN_20261206_001.json'),
    'sha256': '56515aaa4f40ec3f46f9b224ea81470ad543165bd617c7f5934a77cb698b18de'}
SCOPE = {'path': str(EVIDENCE/'M5_FROZEN_2023_SCOPE_AUTHORIZATION_20261206_001.json'),
    'sha256': 'a89f104cb62209733be85331ff392e8ff1a7bc25f94bd6b123498d1a01dc3fc5'}
LAUNCH_DELTA = {'path': str(EVIDENCE/'M5_FROZEN_2023_LAUNCH_ONLY_SOURCE_DELTA_20261206_002.json'),
    'sha256': '4f98a5f67fdfc05954c49081d556bb03688699da52a0b5859fc4698af3b20756'}
NAMES = {r: 'M5_FROZEN_2023_'+r.upper()+'_20261206_001' for r in ('data','inference')}
MATCHED_NODE = 'next_M5_matched_loss_frozen_2023'
MATCHED_NAME = 'M5_FROZEN_2023_INFERENCE_20261206_002'
MATCHED_SCOPE = {'path': str(EVIDENCE/'M5_MATCHED_LOWER_FROZEN_2023_SCOPE_20261206_001.json'),
    'sha256': '61948b65041c1d8cb013d364701ea7a46bf729e47de0a66aa72fd43a140c51f5'}
MATCHED_DESIGN = {'path': str(EVIDENCE/'M5_MATCHED_LOWER_FROZEN_2023_DESIGN_20261206_001.json'),
    'sha256': '2d6de48d059d21ced41470b2f383ddbe432fe8f9dbdc756605fbfc23765c2309'}
MATCHED_PARENT_DELTAS = {'scripts/gx1_capped_run.sh',
    'gx1/models/native_m5_low_adverse_mean_v1.py', 'tests/test_native_m5_low_adverse_mean_v1.py',
    'gx1/audit/native_m5_low_adverse_runtime_v1.py', 'tests/test_native_m5_low_adverse_runtime_v1.py',
    'gx1/audit/native_m5_low_adverse_study_v1.py', 'tests/test_native_m5_low_adverse_study_v1.py',
    'gx1/contracts/native_m5_low_adverse_execution_v1.py', 'tests/test_native_m5_low_adverse_execution_v1.py'}
COMMON_OUTPUTS = ('CLAIM.json','RESULT.json','TERMINAL.json')
OUTPUTS = {'data': (*COMMON_OUTPUTS,'EVAL2023_TARGETS.npz','EVAL2023_TARGET_CERTIFICATE.json',
    'EVALUATION_CONTRACT.json','FULL_AXIS_PROOF.json','EXACT_STATE_WINDOW_JOIN.json'),
    'inference': (*COMMON_OUTPUTS,'INPUT_QUALIFICATION.json','CHECKPOINT_AUTHENTICATION.json',
    'EVAL2023.npz','EVAL2023_SCORE.json')}
ZERO_WORK = ('optimizer_constructions','optimizer_updates','backward_calls','autograd_grad_calls',
    'model_fits','normalization_fits','target_statistics_fits','SCORE_target_statistics_fits',
    'raw_feature_materializations','checkpoint_writes','checkpoint_readbacks','TEST_rows')


def need(ok, reason):
    if not bool(ok): raise RuntimeError('M5_FROZEN_2023_'+reason)


def _read(ref):
    need(type(ref) is dict and set(ref) == {'path','sha256'} and Path(ref['path']).suffix == '.json', 'JSON_ONLY_METADATA')
    return base.read(ref)


@contextmanager
def metadata_only():
    def forbidden(*a, **k): raise RuntimeError('M5_FROZEN_2023_METADATA_PAYLOAD_OR_MODEL_FORBIDDEN')
    with old.metadata_only(), patch.object(runtime_owner,'run_role',forbidden), \
         patch.object(data_owner.data,'load_context',forbidden), patch.object(data_owner.data,'packet',forbidden):
        yield


def _scope(policy, *, design=DESIGN):
    if design == MATCHED_DESIGN:
        node = policy['current_work'][WORK][MATCHED_NODE]; auth = _read(MATCHED_SCOPE)
        need(node.get('scope_authorization') == MATCHED_SCOPE and node.get('design') == MATCHED_DESIGN
            and node.get('source_preparation_authorized') is True
            and node.get('training_authorized') is False and node.get('TEST_authorized') is False
            and type(node.get('max_new_data_jobs')) is int and node['max_new_data_jobs'] == 0
            and type(node.get('max_new_inference_jobs')) is int and node['max_new_inference_jobs'] == 1,
            'MATCHED_OWN_SCOPE')
        need(auth.get('training_authorized') is False and auth.get('TEST_authorized') is False
            and auth.get('optimizer_constructions_authorized') is False and auth.get('backward_authorized') is False
            and type(auth.get('max_new_data_qualification_jobs')) is int and auth['max_new_data_qualification_jobs'] == 0
            and type(auth.get('max_new_frozen_inference_jobs')) is int and auth['max_new_frozen_inference_jobs'] == 1, 'MATCHED_SCOPE_NO_TRAINING')
        return node
    need(design == DESIGN, 'DESIGN')
    node = policy['current_work'][WORK][NODE]
    need(node.get('scope_authorization') == SCOPE and node.get('design') == DESIGN
         and node.get('source_preparation_authorized') is True
         and node.get('training_authorized') is False and node.get('TEST_authorized') is False, 'OWN_SCOPE')
    auth = _read(SCOPE)
    need(auth.get('training_authorized') is False and auth.get('TEST_authorized') is False, 'SCOPE_NO_TRAINING')
    return node


def _parent_result_complete(plan,result,label):
    if label=='events':
        # EVENTS completed target materialization, not the entire research program.
        return (plan.get('schema_version')=='gx1_native_m5_price_path_events_plan_v1'
            and plan.get('kind')=='events' and result.get('schema_version')=='gx1_native_m5_price_path_dataset_v1'
            and type(result.get('folds')) is dict and {'F1','F2'}<=set(result['folds']))
    return result.get('complete') is True and result.get('counts')==plan.get('limits')


def _closed(policy, job, label):
    claim = _read(job['claim']); pref = claim['plan']; p = _read(pref); gate = policy[p['stage']]
    need(job.get('status') == 'CLOSED_CONSUMED_COMPLETE'
         and gate.get('status') == 'CLOSED_CONSUMED_COMPLETE'
         and all(job.get(k) == gate.get(k) for k in ('claim','result','terminal'))
         and gate.get('plan') == pref
         and all(type(gate.get(k)) is int and gate[k] == v for k,v in
            {'claimed_invocations':1,'completed_invocations':1,'remaining_invocations':0}.items()), 'CLOSED_PARENT:'+label)
    refs = {k: gate[k] for k in ('plan','claim','result','terminal')}
    refs.update({tag+'_'+k:gate[tag+'_backup'][k] for tag in ('SOURCE','FINAL') for k in ('receipt','manifest')})
    prefix = 'parent_'+label+'_'; inputs = {prefix+k:v for k,v in refs.items()}
    docs = {k:_read(v) for k,v in inputs.items()}
    ancestry.validate_parents({'inputs':inputs,'parents':{label:{k:prefix+k for k in ancestry.PARENT_KEYS}}},policy,docs)
    pairs = {}
    for tag in ('SOURCE','FINAL'):
        receipt, manifest = (docs[prefix+tag+'_'+k] for k in ('receipt','manifest'))
        need(gate.get(tag+'_backup_verified') is True and receipt.get('label') == tag
             and receipt.get('plan') == manifest.get('plan') == pref
             and receipt.get('manifest_sha256') == refs[tag+'_manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
             and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']), 'PHYSICAL_PARENT:'+label+tag)
        pairs[tag] = {(v['path'],v['sha256']) for v in manifest['files']}
        need((pref['path'],pref['sha256']) in pairs[tag], 'PARENT_PLAN_MEMBER')
    result, terminal = docs[prefix+'result'], docs[prefix+'terminal']
    need(_parent_result_complete(p,result,label)
         and result.get('TEST_accessed') is False and terminal.get('test_data_used') is False
         and result.get('plan') == terminal.get('plan') == pref
         and terminal.get('result') == refs['result'] and terminal.get('status') == 'COMPLETE'
         and terminal.get('exit_code') == 0
         and all(result.get(k) is True for k in ('source_unchanged','policy_unchanged','all_input_bookends')),
         'COMPLETE_PARENT:'+label)
    return inputs, p, result, pairs


def source_compatibility(parent, current):
    need(type(parent) is dict and len(parent) == 252 and set(current) == set(parent)|NEW_SOURCES, 'ORIGINAL252_PLUS_INTRODUCED')
    shell = 'scripts/gx1_capped_run.sh'
    need(all(current[k] == v for k,v in parent.items() if k != shell), 'ORIGINAL251_BYTES')
    if current[shell] != parent[shell]:
        restored = contract.source_projection((base.REPO/shell).read_text(),{'reference':LAUNCH_DELTA,'value':_read(LAUNCH_DELTA)})
        need(hashlib.sha256(restored.encode()).hexdigest() == parent[shell], 'EXACT_LAUNCH_ONLY_PROJECTION')
    return {'original_source_count':252,'unchanged_nonlauncher_sources':251,
        'launcher_only_projected_delta':current[shell] != parent[shell], 'model_and_runtime_unchanged':True}


def _matched_source_compatibility(data_sources, scientific_sources, current):
    """Explicit historical objective/metadata delta plus two new opt-in owners."""
    own = {SELF, SELF_TEST}
    need(type(data_sources) is dict and len(data_sources) == 260
        and type(scientific_sources) is dict and len(scientific_sources) == 273
        and type(current) is dict and set(current) == set(scientific_sources)
        and set(data_sources) <= set(scientific_sources), 'MATCHED_SOURCE_SETS')
    changed = {k for k in data_sources if data_sources[k] != scientific_sources[k]}
    added = set(scientific_sources) - set(data_sources)
    need(changed == MATCHED_PARENT_DELTAS and len(added) == 13, 'MATCHED_HISTORICAL_OWNER_DELTAS')
    need(all(current[k] == v for k, v in scientific_sources.items() if k not in own)
        and all(current[k] != scientific_sources[k] and base.sha(base.REPO/k) == current[k] for k in own),
        'MATCHED_TWO_OPT_IN_SOURCES_ONLY')
    records = [{'path': k, 'data_creation_sha256': data_sources.get(k),
        'own_scientific_sha256': scientific_sources[k], 'current_sha256': current[k]}
        for k in sorted(changed | added | own)]
    return {'original_data_source_count': 260, 'own_scientific_source_count': 273,
        'current_source_count': 273, 'own_scientific_unchanged_sources': 271,
        'current_opt_in_owners': sorted(own),
        'original_data_unchanged_sources': sum(current[k] == v for k, v in data_sources.items()),
        'original_data_changed_shared_sources': sorted(changed | own),
        'original_data_added_sources': sorted(added), 'explicit_owner_deltas': records,
        'original_model_and_F1_factory_function_unchanged': False,
        'own_scientific_model_runtime_loss_metrics_and_guards_unchanged': True}


def _facts(policy, source_owners, role, *, design_ref=DESIGN):
    matched = design_ref == MATCHED_DESIGN
    node = _scope(policy, design=design_ref) if matched else _scope(policy)
    design = _read(design_ref)
    need(design.get('schema_version') == 'gx1_m5_frozen_2023_design_v1'
         and design.get('scope_authorization') == (MATCHED_SCOPE if matched else SCOPE)
         and design.get('registered_issue_rows') == 70684, 'DESIGN')
    if matched:
        need(role == 'inference' and design.get('canonical_job_names', {}).get('inference') == MATCHED_NAME
            and design.get('roles') == ['inference'] and design.get('original_data_creation_scope') == SCOPE
            and design.get('original_data_creation_design') == DESIGN, 'MATCHED_INFERENCE_ONLY')
        original = _read(DESIGN); auth = _read(MATCHED_SCOPE)
        preserved = ('registered_issue_rows', 'expected_known_counts', 'expected_UNKNOWN_counts', 'expected_months',
            'issue_ns_sha256', 'source_rows_sha256', 'target_names', 'frozen_F1_model_inputs', 'source_metadata',
            'uncertainty', 'descriptive_quantiles', 'exact_semantic_work_budget', 'inference_execution')
        need(all(design.get(k) == original[k] for k in preserved)
            and auth.get('parent_scientific') == design['parent_scientific']
            and auth.get('model_checkpoint') == design['checkpoint']
            and auth.get('existing_data_plan') == design['existing_data_plan']
            and auth.get('original_data_creation_scope') == SCOPE, 'MATCHED_LOCKED_ORIGINAL_EVALUATION')
    inputs = {}; past = {}
    jobs = policy['current_work'][WORK]['next_M5_primary_protocol']['jobs']
    scientific = (policy['current_work'][WORK]['next_M5_matched_loss_ablation_design']['jobs']['scientific']
        if matched else jobs['scientific'])
    if matched:
        refs = design['parent_scientific']
        need(type(refs) is dict and set(refs) == {'plan', 'claim', 'result', 'terminal'}
            and scientific.get('plan') == refs['plan']
            and all(k not in scientific or scientific[k] == v for k, v in refs.items()),
            'MATCHED_SCIENTIFIC_JOB_REFS')
        # The work node stores a short job; immutable refs supplement it without mutation.
        scientific = {**scientific, **refs}
    selected = [('data',jobs['data']),('scientific',scientific),
        ('bridge',policy['current_work'][WORK]['next_M5_direction_diagnosis']['jobs']['bridge']),
        ('events',policy['current_work']['twelve_point_research']['jobs']['EVENTS_001'])]
    if role == 'inference': selected.append(('evaluation_data',node['jobs']['data']))
    for label, job in selected:
        refs, p, result, pairs = _closed(policy,job,label); inputs.update(refs); past[label]=(p,result,pairs)
    dp, dr, dpairs = past['data']; sp,sr,spairs = past['scientific']; bp,_,_ = past['bridge']
    if matched:
        need(all(inputs['parent_scientific_'+k] == design['parent_scientific'][k]
                 for k in ('plan', 'claim', 'result', 'terminal'))
            and inputs['parent_evaluation_data_plan'] == design['existing_data_plan']
            and sp['metadata']['model_contract'].get('loss_variant') == design.get('loss_variant')
                == runtime_owner.means.LOSS_VARIANT_NO_DIRECT_LOWER
            and sp['metadata']['model_contract']['contract_sha256'] == design['model_contract_sha256'],
            'MATCHED_OWN_SCIENTIFIC')
        compat = _matched_source_compatibility(past['evaluation_data'][0]['source_owners'], sp['source_owners'], source_owners)
    else:
        compat = source_compatibility(bp['source_owners'],source_owners)
        need(len(sp['source_owners']) == 248 and all(bp['source_owners'][k] == v for k,v in sp['source_owners'].items()), 'ORIGINAL248_FUNCTION')
    f1 = _read(dp['inputs']['fold_manifest'])
    f2ref = past['events'][1]['folds']['F2']['old_fold_manifest']; f2 = _read(f2ref)
    need(f1['fold_id'] == 'F1' and f2['fold_id'] == 'F2' and f2['target_contract'] == f1['target_contract'], 'FOLD_AXES_ONLY')
    locked = design['frozen_F1_model_inputs']
    inputs.update(task_contract=locked['task_contract'],FIT_certificate=locked['FIT_certificate'],
        fit_statistics=locked['FIT_statistics'],normalization=locked['normalization'],
        input_binding=f1['input_binding_ref'],F1_manifest=dp['inputs']['fold_manifest'],F2_manifest=f2ref,
        source_schema=past['events'][1]['folds']['F2']['model_schema'],
        fit_source_schema=dp['inputs']['source_schema'],
        path_certificate=past['events'][1]['folds']['F2']['populations']['score']['certificate'],
        path_arrays=past['events'][1]['folds']['F2']['populations']['score']['arrays'],
        native_certificate=f2['score']['certificate'],native_arrays=f2['score']['arrays'],
        source_snapshot=f1['source_snapshot'],native_dataset=f2['source_dataset'])
    for key in ('task_contract','FIT_certificate','fit_statistics'):
        r = inputs[key]; need((r['path'],r['sha256']) in dpairs['FINAL'], 'F1_FACTORY_FINAL_MEMBER')
    source = design['source_metadata']
    need(inputs['path_certificate'] == source['target_certificate']
         and inputs['path_arrays'] == source['continuous_target_archive']
         and inputs['source_snapshot'] == source['native_feature_snapshot']
         and inputs['normalization'] == source['frozen2021_normalization'], 'LOCKED_SOURCE_REFS')
    snapshot = _read(inputs['source_snapshot']); inputs['feature_archive'] = snapshot['archive']
    need(inputs['feature_archive'] == source['native_feature_archive'], 'FEATURE_ARCHIVE_REF')
    docs = {k:_read(v) for k,v in inputs.items() if Path(v['path']).suffix == '.json'}
    task,fitcert,stats = targets.require_model_data(docs['task_contract'],docs['FIT_certificate'],docs['fit_statistics'])
    evaluation = contract.metadata(task_contract=task,FIT_target_certificate=fitcert,fit_statistics=stats,
        fit_source_schema=docs['fit_source_schema'],source_certificate=docs['path_certificate'],
        source_certificate_ref=inputs['path_certificate'],source_schema=docs['source_schema'],source_schema_ref=inputs['source_schema'],
        native_state_certificate=docs['native_certificate'],native_state_certificate_ref=inputs['native_certificate'],
        scope={'reference':SCOPE,'value':_read(SCOPE)},expected_known_counts=design['expected_known_counts'])
    descriptor=f2['score']
    need(descriptor['rows'] == 70684 and all(descriptor[k] == design[k] for k in ('issue_ns_sha256','source_rows_sha256'))
         and docs['native_certificate']['array_headers'] == descriptor['array_headers']
         and docs['input_binding'] == f1['input_binding']
         and docs['normalization']['contract_sha256'] == sp['metadata']['normalization_contract_sha256']
         and docs['input_binding']['contract_sha256'] == sp['metadata']['input_binding_contract_sha256'], 'F1_NORMALIZATION_F2_AXES')
    checkpoint=sr['checkpoints']['FINAL001472']; inputs['checkpoint']=checkpoint['checkpoint']; inputs['checkpoint_receipt']=checkpoint['receipt']
    need(inputs['checkpoint'] == design['checkpoint'] and all((r['path'],r['sha256']) in spairs['FINAL']
         for r in (inputs['checkpoint'],inputs['checkpoint_receipt'])), 'FIXED_FINAL_CHECKPOINT')
    receipt=_read(inputs['checkpoint_receipt'])
    need(receipt == checkpoint['receipt_document'] and receipt['cursor'] == 1472
         and receipt['checkpoint'] == inputs['checkpoint'] and receipt['plan'] == inputs['parent_scientific_plan'], 'CHECKPOINT_METADATA')
    if role == 'inference':
        ep,er,epairs=past['evaluation_data']
        need(ep['role'] == 'data' and ep['schema_version'] == SCHEMA
             and (ep['source_owners'] == source_owners if not matched else
                  ep['inputs']['design'] == DESIGN and ep['inputs']['scope_authorization'] == SCOPE)
             and er['evaluation_contract_value'] == evaluation, 'OWN_EVAL_DATA')
        for key, resultkey in (('eval_arrays','eval_arrays'),('eval_certificate','eval_certificate'),('full_axis_proof','full_axis_proof'),('exact_state_window_join','exact_state_window_join')):
            inputs[key]=er[resultkey];r=inputs[key];need((r['path'],r['sha256']) in epairs['FINAL'],'EVAL_DATA_FINAL_MEMBER')
    # Historical parent membership was checked before current scope/design are added.
    inputs.update(design=design_ref,scope_authorization=MATCHED_SCOPE if matched else SCOPE,launch_source_delta=LAUNCH_DELTA)
    if matched:
        inputs.update(original_data_creation_design=DESIGN, original_data_creation_scope=SCOPE)
    metadata={'evaluation_contract':evaluation,'native_descriptor':descriptor,
        'native_target_contract':f2['target_contract'],'target_observation_certificate_ref':docs['native_dataset']['target_observation_certificate_ref'],
        'source_headers':docs['path_certificate']['array_headers'], 'native_headers':descriptor['array_headers'],
        'feature_headers':snapshot['arrays'],'source_compatibility':compat,
        'uncertainty_method_sources':{k:source_owners[k] for k in sorted(NEW_SOURCES) if k.startswith('gx1/scripts/')},
        'model_contract':sp['metadata']['model_contract'],'factory':sp['factory'],'checkpoint_trajectory':sr['trajectory'],
        'checkpoint_proof':receipt['proof'],'checkpoint_outside':receipt['outside'],
        'reused_mechanics_evidence':{role:sp['inputs']['parent_'+role+'_result'] for role in ('initial','warm','cold')},
        'expected_months':design['expected_months'],'F1_normalization_contract_sha256':docs['normalization']['contract_sha256'],
        'F1_input_binding_contract_sha256':docs['input_binding']['contract_sha256']}
    if role=='inference':metadata['eval_headers']=_read(inputs['eval_certificate'])['array_headers']
    if matched:
        metadata.update(loss_variant=design['loss_variant'], original_data_creation_scope=SCOPE,
            original_model_and_F1_factory_function_unchanged=False,
            lower_output_role=sp['metadata']['model_contract']['lower_output_role'])
    return inputs,metadata,sp


def limits(role):
    values=dict.fromkeys((*ZERO_WORK,*contract.ZERO_WORK,'model_constructions','model_restores','checkpoint_loads','NN_forwards',
        'provider_packet_gathers','forward_rows','SCORE_rows','prediction_archive_writes','prediction_archive_readbacks',
        'score_calls','feature_archive_decodes','native_target_archive_decodes','own_target_archive_decodes',
        'input_npz_decodes','source_arrays_decoded','target_projections','state_exact_window_joins',
        'full_input_qualifications'),0)
    values.update(contract.required_limits(role))
    if role=='inference':values.update(input_npz_decodes=3,source_arrays_decoded=47,state_exact_window_joins=1,full_input_qualifications=1)
    return values


def physical_io(plan):
    # Existing loaders hash before/after decode; one final whole-job SHA closes each input.
    result={plan['inputs'][k]['path']:4 for k in plan['payload_keys']}
    name='EVAL2023_TARGETS.npz' if plan['role']=='data' else 'EVAL2023.npz'
    result[str(Path(plan['output_root'])/name)]=4 if plan['role']=='data' else 3
    return {'per_path_open_counts':result,'total_payload_opens':sum(result.values()),
        'input_file_SHA_calls':3*len(plan['payload_keys']),
        'input_container_loads':len(plan['payload_keys']),
        'output_write_calls':1,'output_SHA_calls':2 if plan['role']=='data' else 1,'output_readback_loads':1}


def build_plan(*,name,role,source_owners,design,runtime=None):
    matched = design == MATCHED_DESIGN
    need((matched and role == 'inference' and name == MATCHED_NAME)
        or (not matched and role in NAMES and name == NAMES[role] and design == DESIGN), 'EXACT_ROLE_NAME_DESIGN')
    need(type(source_owners) is dict and all(type(k) is str and not Path(k).is_absolute() and '..' not in Path(k).parts
         and type(v) is str and len(v)==64 and set(v)<=set('0123456789abcdef') for k,v in source_owners.items()), 'SOURCES')
    with metadata_only():
        policy=json.loads(base.POLICY.read_text())
        inputs,metadata,sp=(_facts(policy,source_owners,role,design_ref=design) if matched
            else _facts(policy,source_owners,role))
    if role=='inference':
        need(type(runtime) is dict,'FRESH_RUNTIME_REQUIRED');core.future_cuda_require_runtime(runtime)
        train.runtime_compatible(metadata['checkpoint_trajectory']['runtime_compatibility'],runtime)
        metadata['runtime']=runtime
    else:need(runtime is None,'CPU_NO_CUDA_RUNTIME')
    keys=['path_arrays','native_arrays'] if role=='data' else ['feature_archive','native_arrays','eval_arrays','checkpoint']
    plan={'schema_version':SCHEMA,'kind':'native_m5_low_adverse_frozen_eval','model_function':'native_m5_low_adverse_mean',
        'profile':contract.profile(role),'name':name,'stage':name.lower(),'role':role,
        'source_commit':base.git('rev-parse','HEAD'),'source_owners':dict(source_owners),'inputs':inputs,'metadata':metadata,
        'architecture':sp['architecture'],'recipe':sp['recipe'],'payload_keys':keys,
        'payload_stat':{k:old.payload_stat(inputs[k]) for k in keys},'limits':limits(role),
        'execution':contract.execution_profile(role),'output_root':str(EVIDENCE/name),'output_names':list(OUTPUTS[role]),
        'max_invocations':1,'training_authorized':False,'scientific_fit_authorized':False,'TEST_read_allowed':False,'M1_used':False,'GC_used':False,
        'Entry_Exit_broker_orders_spending_promotion_authority':False}
    plan['physical_io']=physical_io(plan)
    return plan


def validate_gate(policy,plan,binding,*,admitted):
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS),'GLOBAL_FLAGS')
    matched = plan.get('inputs', {}).get('design') == MATCHED_DESIGN
    node = _scope(policy, design=MATCHED_DESIGN) if matched else _scope(policy)
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(plan['role'],{})
    need(job.get('stage')==plan['stage'] and job.get('plan')==binding
         and node.get('source_qualification',{}).get(SCHEMA)==gate.get('source_qualification'),'OWN_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized') is admitted and gate.get('plan')==binding
         and all(gate.get(k) is False for k in ('training_authorized','scientific_fit_authorized','relaunch_authorized','TEST_authorized'))
         and all(type(gate.get(k)) is int and gate[k]==v for k,v in
         {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'ONE_USE_GATE')
    q=_read(gate['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes',{}).get(SCHEMA)==plan['source_owners'],'SOURCE_QUALIFICATION')
    if admitted:
        work=policy['current_work'][WORK]
        need(work.get('active_stage')==plan['stage'] and work.get('active_plan')==binding
             and work.get('prepared_plan') is None and gate.get('SOURCE_backup_verified') is True,'ACTIVE_SOURCE')
        r,m=(_read(gate['SOURCE_backup'][k]) for k in ('receipt','manifest'))
        need(r.get('label')=='SOURCE' and r.get('plan')==m.get('plan')==binding
             and r.get('manifest_sha256')==gate['SOURCE_backup']['manifest']['sha256']
             and all(r.get(k) is True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
             and type(r.get('members_verified')) is int and r['members_verified']==len(m['files']),'PHYSICAL_SOURCE')
        pairs={(v['path'],v['sha256']) for v in m['files']}
        required=[binding,gate['source_qualification']]+[v for v in plan['inputs'].values() if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v} for k,v in plan['source_owners'].items()]
        need(all((v['path'],v['sha256']) in pairs for v in required),'SOURCE_MEMBERS')


def payload_guard(plan):
    inputs=[plan['inputs'][k]['path'] for k in plan['payload_keys']]
    root=Path(plan['output_root'])
    outputs={str(root/n) for n in plan['output_names'] if Path(n).suffix in ('.npz','.pt')}
    allowed=set(inputs)|outputs
    suffixes=('.npz','.npy','.pt','.parquet','.safetensors')
    state={'allowed_payload_paths':sorted(allowed),'denied_attempts':0,'physical_payload_opens':{}}
    def deny(reason,path):
        state['denied_attempts']+=1
        raise PermissionError('M5_FROZEN_2023_'+reason+':'+path)
    def check(event,args):
        if event!='open' or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        candidate=Path(path);name=candidate.name
        stage_like=any(ext+'.' in name.lower() for ext in suffixes)
        if candidate.suffix.lower() not in suffixes and not stage_like:return
        mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 else 0
        if stage_like:
            match=re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})',name)
            canonical=str(root/match.group(1)) if match else None
            if not match or candidate.parent!=root or path!=str(candidate) or canonical not in outputs:
                deny('UNBOUND_OR_MALFORMED_STAGING_PAYLOAD',path)
            # Exactly the existing immutable publisher's exclusive os.open;
            # CPython may add O_CLOEXEC to its audit flags. Reads are forbidden.
            publisher_flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
            if mode is not None or type(flags) is not int or flags not in (publisher_flags,publisher_flags|getattr(os,'O_CLOEXEC',0)):
                deny('STAGING_WRITE_ONLY_PUBLISHER_FLAGS_REQUIRED',path)
            path=canonical
        else:
            if path not in allowed:deny('UNBOUND_PAYLOAD',path)
            writing=(isinstance(mode,str) and any(c in mode for c in 'wa+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
            if path in inputs and writing:deny('INPUT_WRITE_FORBIDDEN',path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(check);return state


def inspect(path,sha256,*,admitted):
    import torch
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current','CURRENT')
    binding={'path':str(path),'sha256':sha256}
    with metadata_only():
        path=Path(path)
        need(path.is_file() and not path.is_symlink() and path.resolve()==path,'CANONICAL_PLAN_FILE')
        p=_read(binding);root=Path(p['output_root'])
        need(p.get('schema_version')==SCHEMA and p.get('source_commit')==base.git('rev-parse','HEAD')
             and Path(path)==EVIDENCE/(p['name']+'_PLAN.json') and root==EVIDENCE/p['name']
             and root.resolve()==root and not root.exists() and not root.is_symlink(),'FRESH_CANONICAL')
        dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
        need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'}
             and all(base.sha(base.REPO/k)==v for k,v in p['source_owners'].items()),'FROZEN_SOURCE')
        pref=base.ref(base.POLICY);policy=_read(pref);validate_gate(policy,p,binding,admitted=admitted)
        rebuilt=build_plan(name=p['name'],role=p['role'],source_owners=p['source_owners'],design=p['inputs']['design'],runtime=p['metadata'].get('runtime'))
        need(p==rebuilt and not torch.cuda.is_initialized(),'CANONICAL_NO_PAYLOAD_NO_CUDA')
    live=None
    if p['role']=='inference':
        live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':p,'policy':pref,'output_root':str(root),'preflight':not admitted,
        'live_runtime':live,'payload_guard':payload_guard(p)}


@contextmanager
def no_training(*,data_only=False):
    import torch
    def forbidden(*a,**k):raise RuntimeError('M5_FROZEN_2023_TRAINING_OR_DATA_MODEL_FORBIDDEN')
    with patch.object(torch,'save',forbidden),patch.object(torch.optim.Optimizer,'__init__',forbidden),patch.object(torch.Tensor,'backward',forbidden), \
         patch.object(torch.autograd,'grad',forbidden),patch.object(torch.autograd,'backward',forbidden), \
         patch.object(targets,'fit_statistics',forbidden),patch.object(data_owner.data,'load_context',forbidden):
        if data_only:
            with patch.object(torch,'load',forbidden),patch.object(torch.nn.Module,'__init__',forbidden),patch.object(torch.cuda,'_lazy_init',forbidden):yield
        else:yield


def materialize(plan,binding,root,counts):
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    source=data_owner.decode_selected(plan['inputs']['path_arrays'],plan['metadata']['source_headers'],targets.SOURCE_KEYS)
    state=data_owner.decode_selected(plan['inputs']['native_arrays'],plan['metadata']['native_headers'],data_owner.STATE_KEYS)
    counts.update(input_npz_decodes=2,source_arrays_decoded=len(source)+len(state),PATH_arrays_decoded=len(source),STATE_arrays_decoded=len(state))
    out,cert,join=contract.project(source_arrays=source,source_certificate=_read(plan['inputs']['path_certificate']),
        native_state=state,contract=plan['metadata']['evaluation_contract'])
    counts.update(target_projections=1,state_exact_window_joins=1,SCORE_rows=len(out['issue_ns']))
    stream=io.BytesIO();np.savez_compressed(stream,**out);raw=stream.getvalue();stream.close()
    expected=old._strict_npz_bytes(raw,cert['array_headers']);counts['output_npz_prepublication_validations']+=1
    path=root/'EVAL2023_TARGETS.npz';_publish_bytes(path,raw)
    ref=base.ref(path);need(ref['sha256']==expected,'TARGET_PUBLISH_SHA')
    # Float UNKNOWNs are NaN; the original strict byte/header decoder validates them.
    checked=old.decode_npz(ref,cert['array_headers'])
    need(all(np.array_equal(a,checked[k],equal_nan=True) for k,a in out.items()),'TARGET_READBACK')
    counts.update(output_npz_writes=1,output_npz_readbacks=1)
    eref=base.publish_json(root,'EVALUATION_CONTRACT.json',plan['metadata']['evaluation_contract'])
    cref=base.publish_json(root,'EVAL2023_TARGET_CERTIFICATE.json',cert)
    jref=base.publish_json(root,'EXACT_STATE_WINDOW_JOIN.json',{'plan':binding,**join})
    proof=base.publish_json(root,'FULL_AXIS_PROOF.json',{'plan':binding,'eval_arrays':ref,'eval_certificate':cref,
        'rows':len(out['issue_ns']),'issue_ns_sha256':base.digest(out['issue_ns']),
        'source_rows_sha256':base.digest(out['source_rows']),'all_issue_axis_preserved':True,
        'target_mask_sha256':base.digest(out['target_mask']),'physical_feature_input_qualification_performed':False,
        'qualification_scope':'targets_axis_and_exact_state_join_only','F2_statistics_used':False})
    return {'eval_arrays':ref,'eval_certificate':cref,'evaluation_contract':eref,
        'evaluation_contract_value':plan['metadata']['evaluation_contract'],'exact_state_window_join':jref,'full_axis_proof':proof}


def qualify_context(plan,counts):
    from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.features import htf_features as htf
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as feature_owner
    from gx1.contracts import entry_model_native_input_normalization_v1 as norm
    provider=cache.load_snapshot(plan['inputs']['source_snapshot'])
    state=data_owner.decode_selected(plan['inputs']['native_arrays'],plan['metadata']['native_headers'],tuple(plan['metadata']['native_headers']))
    target=data_owner.decode_selected(plan['inputs']['eval_arrays'],plan['metadata']['eval_headers'],targets.TARGET_KEYS)
    task,cert,stats=contract.require_score_data(_read(plan['inputs']['task_contract']),_read(plan['inputs']['eval_certificate']),
        _read(plan['inputs']['fit_statistics']),targets=target)
    normalization=_read(plan['inputs']['normalization']);binding=_read(plan['inputs']['input_binding'])
    need(provider.input_binding(normalization)==binding,'EXACT_F1_PROVIDER_BINDING')
    rows=state['source_rows'];issue=state['issue_ns'];n=len(rows)
    need(n==70684 and np.array_equal(rows,target['source_rows']) and np.array_equal(issue,target['issue_ns'])
         and np.all(np.diff(rows)>0) and rows[0]>=0 and rows[-1]<len(provider.issue_ns)
         and np.array_equal(provider.issue_ns[rows],issue) and np.array_equal(provider.source_row[rows],rows),'FULL_INPUT_AXIS')
    ready=provider.readiness_report(rows)
    need(ready['input_not_ready']==0 and all(v==0 for v in ready['failed_conditions'].values()),'ALL_ROWS_INPUT_READY')
    support=provider.support_report(rows)
    need(all(all(v==r['physical_rows'] for v in r['observed_counts']) for r in support['surfaces'].values()),'PHYSICAL_WINDOWS_OBSERVED')
    pos=provider._feature_positions(rows)
    cat=provider.surfaces['ctx_cat'][pos];dom=normalization['ctx_cat']
    need(all(np.isin(cat[:,i],dom['domains'][name]).all() for i,name in enumerate(dom['field_names'])),'CATEGORY_DOMAIN')
    causal={}
    for tf in provider.tf_tails:
        tails=provider.tf_tails[tf][rows]
        left=tails-feature_owner.WINDOWS[tf]+1
        need(np.all(left>=0) and np.all(provider.tf_times[tf][tails]+int(htf.MULTI_TF_SHIFT[tf].value)<=issue)
             and np.all(provider.tf_source_rows[tf][tails]-provider.tf_source_rows[tf][left]==feature_owner.WINDOWS[tf]-1),'CAUSAL_NATIVE_WINDOW:'+tf)
        causal[tf]={'rows':n,'window':feature_owner.WINDOWS[tf],'causal_closed_tails':n,'consecutive_source_windows':n}
    # Validate frozen transforms on every consumed unique physical row, without extra provider gathers.
    domain_rows={}
    surfaces=[('signal',provider.surfaces['signal'],provider._feature_positions(feature_owner._window_union(rows,feature_owner.MODEL_NATIVE_SEQ_LEN,len(provider.issue_ns)))),
        ('ctx_cont',provider.surfaces['ctx_cont'],pos)]
    for tf in provider.tf_tails:
        take=feature_owner._window_union(provider.tf_tails[tf][rows],feature_owner.WINDOWS[tf],len(provider.tf_times[tf]))
        surfaces.append(('mtf_'+tf.lower(),provider.tf_values[tf],take))
    for name,matrix,take in surfaces:
        for start in range(0,len(take),2048):
            norm.apply_surface_normalization(matrix[take[start:start+2048]],normalization['surfaces'][name])
        domain_rows[name]=len(take)
    truth={k:v for k,v in state.items() if k!='source_rows'}
    truth['target_observation_certificate_ref']=plan['metadata']['target_observation_certificate_ref']
    descriptor=plan['metadata']['native_descriptor']
    objective._native_future_state_truth(truth,rows=n,fold_upper_ns=descriptor['upper_ns'],target_contract=plan['metadata']['native_target_contract'])
    ctx={'provider':provider,'normalization':normalization,'input_binding':binding,'target_contract':plan['metadata']['native_target_contract'],
        'truth':truth,'source_rows':rows,'rows':n,'fold_upper_ns':descriptor['upper_ns'],'population':'score',
        'task_contract':task,'target_certificate':cert,'lower_ns':descriptor['lower_ns']}
    counts.update(feature_archive_decodes=1,native_target_archive_decodes=1,own_target_archive_decodes=1,feature_fields_decoded=len(plan['metadata']['feature_headers']),native_target_arrays_decoded=len(state),own_target_arrays_decoded=len(target),
        input_npz_decodes=3,source_arrays_decoded=len(plan['metadata']['feature_headers'])+len(state)+len(target),full_input_qualifications=1)
    proof={'rows':n,'all_issue_axis_preserved':True,'F1_normalization_only':True,'F2_statistics_used':False,
        'normalization':plan['inputs']['normalization'],'input_binding':plan['inputs']['input_binding'],
        'readiness':ready,'support':support,'causal_windows':causal,'frozen_transform_domain_physical_rows':domain_rows,'category_domain_all_rows':True,
        'issue_ns_sha256':base.digest(issue),'source_rows_sha256':base.digest(rows),
        'feature_archive_decodes':1,'provider_gathers_before_model':0,'model_constructed_at_qualification':False}
    return ctx,target,stats,proof


def restore_frozen(model,checkpoint,plan,current_runtime):
    import torch
    trajectory=plan['metadata']['checkpoint_trajectory'];proof=plan['metadata']['checkpoint_proof']
    expected_keys={'schema_version','trajectory','producer','position','model_state','optimizer_state','scheduler_state',
        'rng_state','training','optimizer_parameter_names','steps','scores'}
    need(type(checkpoint) is dict and set(checkpoint)==expected_keys
         and checkpoint['schema_version']=='gx1_native_future_state_training_checkpoint_v1'
         and checkpoint['trajectory']==trajectory
         and checkpoint['producer']['original_plan']==plan['inputs']['parent_scientific_plan']
         and checkpoint['position']==train.position(trajectory['schedule'],1472)
         and checkpoint['scheduler_state'] is None and checkpoint['training'] is True
         and len(checkpoint['steps'])==1472 and train.checkpoint_proof(checkpoint)==proof,'FULL10_AUTHENTIC_BEFORE_MODEL_COPY')
    train.runtime_compatible(trajectory['runtime_compatibility'],current_runtime)
    need(checkpoint['optimizer_parameter_names']==[n for n,_ in model.trainable_named_parameters()],'CHECKPOINT_PARAMETER_NAMES')
    expected=model.state_dict();state=checkpoint['model_state']
    need(set(state)==set(expected),'STRICT_MODEL_KEYS')
    for k,v in state.items():
        need(isinstance(v,torch.Tensor) and v.device.type=='cpu' and v.shape==expected[k].shape
             and v.dtype==expected[k].dtype and bool(torch.isfinite(v).all()),'STRICT_MODEL_HEADER:'+k)
    for k,v in model.named_buffers():
        if k in expected:need(torch.equal(state[k],v.detach().cpu()),'FROZEN_IDENTITY_BUFFER:'+k)
    before_rng=core.state_sha(core.training_rng())
    model.load_state_dict(state,strict=True)
    need(core.state_sha(model.state_dict())==proof['model_state'] and core.state_sha(core.training_rng())==before_rng
         and old._qualification_outside(model)==plan['metadata']['checkpoint_outside'],'STRICT_MODEL_RESTORE')
    need(train.checkpoint_proof(checkpoint)==proof,'FULL10_PRESERVED_AFTER_COPY')
    return {'checkpoint':plan['inputs']['checkpoint'],'full10_proof':proof,'all10_authenticated_before_copy':True,
        'all10_preserved_after_copy':True,'model_state_strict_restored':True,'optimizer_constructed_or_restored':False,
        'checkpoint_RNG_opaque_preserved':True,'process_RNG_preserved_by_restore':True,'new_cold_training_resume_claimed':False}


def frozen_inference(plan,binding,root,counts):
    import torch
    from gx1.models import native_m5_low_adverse_mean_v1 as means
    from gx1.audit import native_m5_low_adverse_frozen_metrics_v1 as metrics
    ctx,target,stats,proof=qualify_context(plan,counts)
    inputproof=base.publish_json(root,'INPUT_QUALIFICATION.json',{'plan':binding,**proof})
    runtime=core.future_cuda_seed_and_runtime(plan)
    matched = plan['inputs']['design'] == MATCHED_DESIGN
    variant = plan['metadata']['model_contract'].get('loss_variant')
    need(variant == means.LOSS_VARIANT_NO_DIRECT_LOWER if matched else variant is None, 'INFERENCE_LOSS_VARIANT')
    model=means.build_model(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],
        architecture=plan['architecture'],task_contract=_read(plan['inputs']['task_contract']),
        target_certificate=_read(plan['inputs']['FIT_certificate']),fit_statistics=stats,device=torch.device('cuda:0'),
        **({'loss_variant': variant} if matched else {}))
    counts['model_constructions']+=1
    need(model.research_objective==plan['metadata']['model_contract']
         and old.cuda_state(model)==plan['metadata']['factory']['factory_state']
         and old._qualification_outside(model)==plan['metadata']['factory']['outside'],'ORIGINAL_F1_FACTORY_CONTRACT')
    need(base.ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'CHECKPOINT_FILE_BEFORE')
    checkpoint=torch.load(plan['inputs']['checkpoint']['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1
    restored=restore_frozen(model,checkpoint,plan,plan['metadata']['runtime']);counts['model_restores']+=1
    need(base.ref(plan['inputs']['checkpoint']['path'])==plan['inputs']['checkpoint'],'CHECKPOINT_FILE_AFTER')
    auth=base.publish_json(root,'CHECKPOINT_AUTHENTICATION.json',{'plan':binding,**restored})
    model.eval();before=old.cuda_state(model)
    def score(packet,target,statistics,context):
        report=metrics.score(packet,target,statistics,native_state=context['truth'],native_source_rows=context['source_rows'],
            expected_months=plan['metadata']['expected_months'],
            design={'reference':plan['inputs']['design'],'value':_read(plan['inputs']['design']),
                 'descriptive_quantiles':[0.,.5,.9,.95,.99,1.]},
            task_contract=context['task_contract'],target_certificate=context['target_certificate'])
        counts['state_exact_window_joins']+=1
        return report
    readout=runtime_owner._readout(model,ctx,target,stats,plan,root,'EVAL2023',counts,score,score=True)
    need(old.cuda_state(model)==before and train.checkpoint_proof(checkpoint)==plan['metadata']['checkpoint_proof'], 'FINAL_MODEL_RNG_MODES_FULL10_BOOKENDS')
    result = {'readout':readout,'input_qualification':inputproof,'checkpoint_authentication':auth,'runtime':runtime,
        'state_RNG_modes_preserved':True,'checkpoint_full10_preserved':True,'scientific_qualification':readout['metrics']['primary_status']}
    if matched:
        result.update(loss_variant=variant, source_model_code_changed=True,
            original_model_and_F1_factory_function_unchanged=False,
            original_data_creation_scope=SCOPE, lower_output_role=plan['metadata']['lower_output_role'])
    return result


def run(path,sha256,*,preflight=False):
    from gx1.contracts import gx1_capped_execution_v1 as guards
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get('denied_attempts')==0,'NAMED_FIREWALL_REQUIRED')
    bound=inspect(path,sha256,admitted=not preflight);plan,binding,pref,guard=(bound[k] for k in ('plan_value','plan','policy','payload_guard'))
    metadata=contract.require_execution(path,sha256,plan['role'],bound_metadata=bound,
        environ=dict(os.environ),argv=sys.argv,executable=sys.executable,cwd=str(Path.cwd()))
    if plan['role']=='data':execution=guards.require_capped_cpu_audit_execution()
    else:
        execution=guards.require_guarded_cuda_trainer_execution()
        power=guards._native_ta_accuracy_bias_evaluation_power_proof(bound)
        need(power.get('exact_power_verified_before_NN') is True and type(power.get('target_power_limit_w')) is int
             and power['target_power_limit_w']==200,'ACTUAL_START_POWER')
        execution={**execution,'power_proof':power,'actual_start_verified_before_NN':True}
    execution={**execution,'metadata_execution_binding':metadata}
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':binding,'execution':execution}
    root=Path(plan['output_root']);root.mkdir()
    claim=base.publish_json(root,'CLAIM.json',{'plan':binding,'policy':pref,'pid':os.getpid(),
        'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':execution})
    def timeout(_s,_f):raise TimeoutError('M5_FROZEN_2023_DEADLINE')
    previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        counts=dict.fromkeys(plan['limits'],0)
        with no_training(data_only=plan['role']=='data'):
            report=materialize(plan,binding,root,counts) if plan['role']=='data' else frozen_inference(plan,binding,root,counts)
        need(counts==plan['limits'],'EXACT_WORK_COUNTS')
        need(base.ref(base.POLICY)==pref and all(base.sha(base.REPO/k)==v for k,v in plan['source_owners'].items()),'SOURCE_POLICY_BOOKENDS')
        need(all(old.payload_stat(plan['inputs'][k])==v for k,v in plan['payload_stat'].items())
             and all(base.ref(v['path'])==v for v in plan['inputs'].values() if Path(v['path']).suffix=='.json')
             and all(base.ref(plan['inputs'][k]['path'])==plan['inputs'][k] for k in plan['payload_keys'])
             and guard['denied_attempts']==_DIRECTION_FIREWALL['denied_attempts']==0,'INPUT_BOOKENDS')
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts'],'EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'EXACT_OUTPUTS')
        result=base.publish_json(root,'RESULT.json',{'schema_version':SCHEMA+'_result','complete':True,'role':plan['role'],
            'plan':binding,'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,
            'execution':execution,'payload_guard':guard,'direction_io_firewall':_DIRECTION_FIREWALL,
            'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'TEST_accessed':False,
            'F2_statistics_used':False,'training_performed':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':binding,'claim':claim,'result':result,'test_data_used':False}
        base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':binding,'claim':claim,
            'error_type':type(exc).__name__,'error':str(exc),'test_data_used':False});raise
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)


def main():
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--plan-json',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    print(json.dumps(run(a.plan_json,a.plan_sha256,preflight=a.preflight),allow_nan=False))


if __name__=='__main__':main()
