"""One-use CPU saved-output diagnosis; no model, provider or fitting authority."""
from __future__ import annotations

_DIRECTION_FIREWALL = None
if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL = install_native_m5_direction_io_firewall()

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_direction_path_readout_v1 as ancestry
from gx1.contracts import native_m5_low_adverse_targets_v1 as targets

SCHEMA = 'gx1_native_m5_direction_price_path_diagnosis_v1'
KIND = 'saved_output_direction_price_path_diagnosis'
SELF = 'gx1/audit/native_m5_direction_price_path_diagnosis_v1.py'
SELF_TEST = 'tests/test_native_m5_direction_price_path_diagnosis_v1.py'
METRICS = 'gx1/audit/native_m5_direction_price_path_diagnosis_metrics_v1.py'
METRICS_TEST = 'tests/test_native_m5_direction_price_path_diagnosis_metrics_v1.py'
NEW_SOURCES = {SELF, SELF_TEST, METRICS, METRICS_TEST}
EVIDENCE = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
NAME = 'M5_DIRECTION_PATH_DIAG_20261205_001'
BRIDGE_NAME = 'M5_DIRECTION_PATH_BRIDGE_20261205_001'
DESIGN = {'path': str(EVIDENCE/'M5_DIRECTION_PRICE_PATH_DIAG_DESIGN_20261205_001.json'),
    'sha256': 'e2d636794864ddfc3bba74fd4be0da370ded04c768431e56650063e6ec91e1d3'}
SCOPE = {'path': str(EVIDENCE/'M5_DIRECTION_PRICE_PATH_DIAG_SCOPE_20261205_001.json'),
    'sha256': '6f698aec31b5ab2351faeca2b785f0f76f10b99da12e4e2571d4f9305afeb96c'}
BRIDGE_DESIGN = {'path': str(EVIDENCE/'M5_DIRECTION_SAME_COHORT_BRIDGE_DESIGN_20261205_001.json'),
    'sha256': '8e27bd56b4c920efa50e599129229e97da91e10cb3131f704477f72ca800b316'}
BRIDGE_SCOPE = {'path': str(EVIDENCE/'M5_DIRECTION_SAME_COHORT_BRIDGE_SCOPE_20261205_001.json'),
    'sha256': '2063a3df363a4d5da13910fc7e090738fb3bd7efda838dbc271f8c34e4a04a38'}
BRIDGE_ROLE = 'same_cohort_bridge'
WORK = 'direction_low_adverse_work'
NODE = 'next_M5_direction_diagnosis'
EXECUTION = {'class': 'audit', 'memory': '4G', 'swap': '512M', 'internal_seconds': 900}
PARENT_KEYS = (*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest')
PRED_KEYS = ('issue_ns', 'source_rows', 'm5_low_adverse_mean_atr', 'm5_low_adverse_prediction_valid')
STATE_KEYS = ('issue_ns', 'source_rows', 'target_start_ns', 'validity_ns', 'mature',
    'activity_known', 'activity', 'side_known', 'side_up')
POPULATIONS = ('FIT_PASS001', 'FIT_PASS002', 'SCORE2022')
PAYLOADS = ('prediction_pass1', 'prediction_pass2', 'prediction_score', 'fit_targets', 'score_targets', 'fit_state', 'score_state')
OUTPUTS = ('CLAIM.json', 'FIT_PASS001_DIAGNOSTIC.json', 'FIT_PASS002_DIAGNOSTIC.json',
    'SCORE2022_DIAGNOSTIC.json', 'SUMMARY.json', 'RESULT.json', 'TERMINAL.json')

BRIDGE_PAYLOADS = ('prediction_pass2','prediction_score','fit_targets','score_targets')
BRIDGE_OUTPUTS = ('CLAIM.json','FIT_PASS002_BRIDGE.json','SCORE2022_BRIDGE.json','SUMMARY.json','RESULT.json','TERMINAL.json')


def _payloads(plan):
    return BRIDGE_PAYLOADS if plan.get('role') == BRIDGE_ROLE else PAYLOADS


def need(ok, reason):
    if not bool(ok): raise RuntimeError('M5_DIRECTION_DIAG_' + reason)


def read_json(ref):
    need(type(ref) is dict and set(ref) == {'path', 'sha256'} and Path(ref['path']).suffix == '.json', 'JSON_ONLY_METADATA')
    return base.read(ref)


@contextmanager
def forbid_model_work(*, metadata=False):
    import torch
    def forbidden(*a, **k): raise RuntimeError('M5_DIRECTION_DIAG_NUMERICAL_AUTHORITY_FORBIDDEN')
    need(not torch.cuda.is_initialized(), 'NO_CUDA_CONTEXT')
    with patch.object(torch, 'load', forbidden), patch.object(torch, 'save', forbidden), \
         patch.object(torch.nn.Module, '__init__', forbidden), patch.object(torch.optim.Optimizer, '__init__', forbidden), \
         patch.object(torch.Tensor, 'backward', forbidden), patch.object(torch.autograd, 'grad', forbidden), \
         patch.object(torch.autograd, 'backward', forbidden), patch.object(torch.cuda, '_lazy_init', forbidden):
        if metadata:
            with patch.object(np, 'load', forbidden): yield
        else: yield
    need(not torch.cuda.is_initialized(), 'CUDA_CONTEXT_AFTER_SCOPE')


def _scope(policy, role='diagnostic'):
    need(role in ('diagnostic',BRIDGE_ROLE),'ROLE')
    bridge = role == BRIDGE_ROLE
    node = policy['current_work'][WORK][NODE]
    design, scope = (BRIDGE_DESIGN,BRIDGE_SCOPE) if bridge else (DESIGN,SCOPE)
    need(node.get('bridge_design' if bridge else 'design') == design
         and node.get('bridge_scope_authorization' if bridge else 'scope_authorization') == scope
         and node.get('training_authorized') is False and node.get('TEST_authorized') is False, 'OWN_SCOPE')
    auth = read_json(scope)
    flag = 'qualified_one_use_same_cohort_bridge_authorized' if bridge else 'qualified_one_use_CPU_saved_output_diagnosis_authorized'
    common = ('training_authorized','TEST_authorized','model_or_optimizer_construction_authorized',
        'NN_forward_backward_update_authorized','new_fit_calibration_or_target_statistics_fit_authorized')
    need(auth.get(flag) is True and all(auth.get(k) is False for k in common), 'SCOPE_AUTHORITY')
    if bridge:
        need(auth.get('base_scope') == SCOPE and type(auth.get('max_new_invocations')) is int
             and auth['max_new_invocations'] == 1 and auth.get('new_rule_threshold_or_winner_selection_authorized') is False,
             'BRIDGE_SCOPE_AUTHORITY')
    else:
        need(auth.get('source_and_JSON_audit_authorized') is True
             and auth.get('new_threshold_cohort_feature_TF_or_checkpoint_selection_authorized') is False, 'SCOPE_AUTHORITY')
    return node


def _stat(ref):
    path = Path(ref['path'])
    need(path.is_absolute() and path.resolve() == path and not path.is_symlink() and path.is_file(), 'PAYLOAD_PATH')
    s = path.stat()
    return {k: getattr(s, 'st_'+k) for k in ('dev', 'ino', 'mode', 'size', 'mtime_ns', 'ctime_ns')}


def _parent(policy, role):
    job = policy['current_work'][WORK][NODE]['jobs']['diagnostic'] if role == 'diagnostic' else policy['current_work'][WORK]['next_M5_primary_protocol']['jobs'][role]
    claim = read_json(job['claim']); plan_ref = claim['plan']; p = read_json(plan_ref); gate = policy[p['stage']]
    need(job.get('status') == 'CLOSED_CONSUMED_COMPLETE'
         and all(job.get(k) == gate.get(k) for k in ('claim', 'result', 'terminal'))
         and gate.get('plan') == plan_ref and p.get('role') == role, 'PARENT_JOB')
    refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    refs.update({label+'_'+k: gate[label+'_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    inputs = {'parent_'+role+'_'+k: v for k, v in refs.items()}
    docs = {k: read_json(v) for k, v in inputs.items()}
    keys = {k: 'parent_'+role+'_'+k for k in ancestry.PARENT_KEYS}
    ancestry.validate_parents({'inputs': inputs, 'parents': {role: keys}}, policy, docs)
    pairs = {}
    for label in ('SOURCE', 'FINAL'):
        receipt, manifest = (docs['parent_'+role+'_'+label+'_'+k] for k in ('receipt', 'manifest'))
        need(gate.get(label+'_backup_verified') is True and receipt.get('label') == label
             and receipt.get('plan') == manifest.get('plan') == plan_ref
             and receipt.get('manifest_sha256') == refs[label+'_manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
             and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']), 'PARENT_PHYSICAL')
        pairs[label] = {(v['path'], v['sha256']) for v in manifest['files']}
        need((plan_ref['path'], plan_ref['sha256']) in pairs[label], 'PARENT_PLAN_MEMBER')
    result = docs['parent_'+role+'_result']
    need(result.get('complete') is True and result.get('counts') == p['limits']
         and all(result.get(k) is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and result.get('TEST_accessed') is False, 'PARENT_COMPLETE')
    return inputs, keys, p, result, pairs


def _quantiles():
    # Reuse the literal without importing the old NN worker or constructing a model.
    path = base.REPO/'gx1/audit/native_m5_full_direction_study_v1.py'
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'SCI_QUANTILES' for t in n.targets)]
    need(len(nodes) == 1, 'QUANTILE_OWNER')
    q = ast.literal_eval(nodes[0].value)
    need(q == [0., .5, .9, .95, .99, 1.], 'FIXED_DESCRIPTIVE_QUANTILES')
    return q


def _facts(policy, source_owners, *, role='diagnostic'):
    bridge = role == BRIDGE_ROLE
    inputs = {}; parents = {}; past = {}
    for role in ('data', 'scientific'):
        added, keys, p, result, pairs = _parent(policy, role)
        inputs.update(added); parents[role] = keys; past[role] = (p, result, pairs)
    pp, result, pairs = past['scientific']; dp, dr, data_pairs = past['data']
    need(pp.get('model_function') == 'native_m5_low_adverse_mean' and len(pp['source_owners']) == 248
         and len(dp['source_owners']) == 240 and set(dp['source_owners']) <= set(pp['source_owners'])
         and all(pp['source_owners'][k] == v for k, v in dp['source_owners'].items())
         and set(source_owners) == set(pp['source_owners']) | NEW_SOURCES and len(source_owners) == 252
         and all(source_owners[k] == v for k, v in pp['source_owners'].items()), 'ORIGINAL248_AND_NEW4_SOURCE_SCOPE')
    headers = {}; inventory = {}
    blocks = [('prediction_pass2',result['readouts']['FIT_PASS002']),('prediction_score',result['SCORE'])]
    if not bridge: blocks.insert(0,('prediction_pass1',result['readouts']['FIT_PASS001']))
    for key, block in blocks:
        ref = block['prediction']['arrays']; inputs[key] = ref; inputs[key+'_score'] = block['score']
        need(all((r['path'], r['sha256']) in pairs['FINAL'] for r in (ref, block['score'])), 'SCI_SAVED_OUTPUT_MEMBERS')
        headers[key] = block['prediction']['array_headers']; inventory[key] = list(headers[key])
        need(set(headers[key]) == set(PRED_KEYS), 'PREDICTION_INVENTORY')
    documents = [('task_contract','task_contract'),('fit_certificate','FIT_target_certificate'),('score_certificate','SCORE_target_certificate'),('full_axis_proof','full_axis_proof')]
    if not bridge: documents += [('fit_statistics','FIT_statistics'),('state_join_proof','exact_state_window_join')]
    for key, result_key in documents:
        ref = dr[result_key]; need((ref['path'],ref['sha256']) in data_pairs['FINAL'], 'DATA_OUTPUT_MEMBER')
        inputs[key] = ref
    if bridge:
        task = targets._require_task(read_json(inputs['task_contract']))
        cert = targets._require_certificate(read_json(inputs['fit_certificate']),task,'FIT')
    else:
        task, cert, stats = targets.require_model_data(read_json(inputs['task_contract']),
            read_json(inputs['fit_certificate']),read_json(inputs['fit_statistics']))
    score_cert = targets._require_certificate(read_json(inputs['score_certificate']), task, 'SCORE')
    for pop, c in (('fit',cert), ('score',score_cert)):
        ref = dr[pop+'_arrays']; inputs[pop+'_targets'] = ref
        need((ref['path'],ref['sha256']) in data_pairs['FINAL'], 'TARGET_ARRAY_MEMBER')
        headers[pop+'_targets'] = c['array_headers']; inventory[pop+'_targets'] = list(c['array_headers'])
        if not bridge:
            inputs[pop+'_state'] = dp['inputs'][pop+'_state_arrays']
            inputs[pop+'_native_certificate'] = dp['inputs'][pop+'_state_certificate']
            need((inputs[pop+'_native_certificate']['path'],inputs[pop+'_native_certificate']['sha256']) in data_pairs['SOURCE'], 'STATE_SOURCE_METADATA_WITNESS')
            native = read_json(inputs[pop+'_native_certificate'])
            full = dp['metadata']['native_state_headers'][pop]
            need(native['arrays'] == inputs[pop+'_state'] and native['array_headers'] == full
                 and all(native[k] == c[k] for k in ('rows','issue_ns_sha256','source_rows_sha256','lower_ns','upper_ns')), 'NATIVE_TARGET_AXES')
            headers[pop+'_state'] = {k: full[k] for k in STATE_KEYS}; inventory[pop+'_state'] = list(full)
            for key in (pop+'_targets', pop+'_state'):
                for axis in ('issue_ns','source_rows'):
                    need(headers[key][axis] == c['array_headers'][axis], 'HEADER_AXIS_JOIN')
    comparisons = [('prediction_pass2','fit_targets'),('prediction_score','score_targets')]
    if not bridge: comparisons.insert(0,('prediction_pass1','fit_targets'))
    for pred, target in comparisons:
        n = headers[target]['issue_ns']['shape'][0]
        need(n == (70881 if pred == 'prediction_score' else 70579)
             and headers[pred]['m5_low_adverse_mean_atr']['shape'] == [n,7]
             and headers[pred]['m5_low_adverse_mean_atr']['dtype'] == '<f4'
             and headers[pred]['m5_low_adverse_prediction_valid']['shape'] == [n,7]
             and headers[pred]['m5_low_adverse_prediction_valid']['dtype'] == '|b1'
             and all(headers[pred][k] == headers[target][k] for k in ('issue_ns','source_rows')), 'SAVED_FORECAST_HEADERS')
    payloads = BRIDGE_PAYLOADS if bridge else PAYLOADS
    need(len({inputs[k]['path'] for k in payloads}) == (4 if bridge else 7)
         and sum(len(v) for v in headers.values()) == (18 if bridge else 40), 'EXACT_INPUT_BUDGET')
    if bridge:
        added, keys, original_plan, original_result, original_pairs = _parent(policy,'diagnostic')
        inputs.update(added); parents['diagnostic'] = keys
        expected = read_json(BRIDGE_DESIGN)['parent_diagnosis_result']
        need(inputs['parent_diagnostic_result'] == expected and original_plan.get('role') == 'diagnostic'
             and original_plan.get('kind') == KIND and original_plan.get('inputs',{}).get('design') == DESIGN
             and read_json(BRIDGE_SCOPE).get('parent_diagnosis_result') == expected,'ORIGINAL_DIAGNOSIS_PARENT')
        inputs['original_diagnosis_result'] = expected
    return inputs, parents, headers, inventory


def build_plan(*, name, source_owners, design):
    bridge = design == BRIDGE_DESIGN
    role = BRIDGE_ROLE if bridge else 'diagnostic'
    expected_name, scope = (BRIDGE_NAME,BRIDGE_SCOPE) if bridge else (NAME,SCOPE)
    need(name == expected_name and design == (BRIDGE_DESIGN if bridge else DESIGN) and type(source_owners) is dict and NEW_SOURCES <= set(source_owners)
         and all(type(k) is str and not Path(k).is_absolute() and '..' not in Path(k).parts
             and targets._hash(v) and base.sha(base.REPO/k) == v for k,v in source_owners.items()), 'NAME_DESIGN_SOURCE')
    with forbid_model_work(metadata=True):
        policy = json.loads(base.POLICY.read_text()); _scope(policy,role); spec = read_json(design)
        need(spec.get('schema_version') == ('gx1_m5_direction_same_cohort_bridge_design_v1' if bridge else 'gx1_m5_direction_price_path_diagnosis_design_v1')
             and spec['scope_authorization'] == scope and spec['input_archives'] == spec['container_decodes'] == (4 if bridge else 7)
             and spec['decoded_fields'] == (18 if bridge else 40) and spec['NPZ_file_SHA_bookends'] == (8 if bridge else 14)
             and spec['new_training_authorized'] is spec['TEST_authorized'] is False, 'LOCKED_DESIGN')
        inputs, parents, headers, inventory = _facts(policy,source_owners,role=role)
        # New authority refs are appended only after closed historical witnesses.
        inputs.update(design=design,scope_authorization=scope)
        quantiles = _quantiles()
    zero = set(spec['zero_work']) | {'classifier_fits','HPO_trials','feature_gathers','checkpoint_loads','output_NPZ_writes'}
    limits = dict.fromkeys(sorted(zero), 0)
    limits.update(input_container_decodes=4 if bridge else 7,input_fields_decoded=18 if bridge else 40,file_SHA_bookends=8 if bridge else 14,
        prediction_archives_decoded=2 if bridge else 3,prediction_fields_decoded=8 if bridge else 12,target_archives_decoded=2,
        target_fields_decoded=10,state_archives_decoded=0 if bridge else 2,state_fields_decoded=0 if bridge else 18,
        prediction_row_visits=141460 if bridge else 212039,unique_target_state_rows=141460,diagnosis_calls=2 if bridge else 3,
        population_reports_written=2 if bridge else 3,summary_reports_written=1)
    stat = {k:_stat(inputs[k]) for k in (BRIDGE_PAYLOADS if bridge else PAYLOADS)}
    return {'schema_version':SCHEMA+'_plan','kind':KIND,'role':role,'name':name,'stage':name.lower(),
        'source_commit':base.git('rev-parse','HEAD'),'source_owners':dict(source_owners),'inputs':inputs,'parents':parents,
        'output_root':str(EVIDENCE/name),'output_names':list(BRIDGE_OUTPUTS if bridge else OUTPUTS),'execution':dict(EXECUTION),'max_invocations':1,
        'metadata':{'array_headers':headers,'archive_inventory':inventory,'descriptive_quantiles':quantiles,
            'compressed_input_bytes':sum(v['size'] for v in stat.values()),'all_issue_axis_preserved':True},
        'payload_stat':stat,'limits':limits,'training_authorized':False,'TEST_read_allowed':False,
        'model_optimizer_or_fit_authorized':False,'Entry_Exit_broker_orders_spending_promotion_authority':False}


def validate_gate(policy, plan, binding, *, admitted):
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS), 'GLOBAL_FLAGS')
    role = plan.get('role','diagnostic')
    node = _scope(policy,role); gate = policy.get(plan['stage'],{}); job = node.get('jobs',{}).get('bridge' if role == BRIDGE_ROLE else 'diagnostic',{})
    need(job.get('stage') == plan['stage'] and job.get('plan') == binding
         and node.get('source_qualification',{}).get(SCHEMA) == gate.get('source_qualification'), 'OWN_STAGE_AND_QUALIFICATION')
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized') is admitted and gate.get('plan') == binding
         and all(gate.get(k) is False for k in ('training_authorized','relaunch_authorized','TEST_authorized'))
         and all(type(gate.get(k)) is int and gate[k] == v for k,v in
             {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()), 'ONE_USE_GATE')
    q = read_json(gate['source_qualification'])
    need(q.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes',{}).get(SCHEMA) == plan['source_owners'], 'SOURCE_QUALIFICATION')
    if admitted:
        work = policy['current_work'][WORK]
        need(work.get('active_stage') == plan['stage'] and work.get('active_plan') == binding
             and work.get('prepared_plan') is None and gate.get('SOURCE_backup_verified') is True, 'ACTIVE_SOURCE_OWNER')
        refs = gate['SOURCE_backup']; receipt, manifest = (read_json(refs[k]) for k in ('receipt','manifest'))
        need(receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == binding
             and receipt.get('manifest_sha256') == refs['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
             and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']), 'PHYSICAL_SOURCE')
        pairs = {(v['path'],v['sha256']) for v in manifest['files']}
        required = [binding,gate['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path':str(base.REPO/k),'sha256':v} for k,v in plan['source_owners'].items()]
        need(all((v['path'],v['sha256']) in pairs for v in required), 'SOURCE_MEMBERS')


def payload_guard(plan):
    paths = {plan['inputs'][k]['path'] for k in _payloads(plan)}
    state = {'allowed_input_payload_paths':sorted(paths),'denied_attempts':0,'NPZ_open_calls':0,
        'open_calls_by_path':{p:0 for p in sorted(paths)},'output_payloads_allowed':False}
    def check(event,args):
        if event != 'open' or not args or isinstance(args[0],int): return
        try: path = os.fsdecode(os.fspath(args[0]))
        except TypeError: return
        if Path(path).suffix.lower() in ('.npz','.npy','.pt','.parquet','.safetensors'):
            if path not in paths:
                state['denied_attempts'] += 1
                raise PermissionError('M5_DIRECTION_DIAG_UNBOUND_PAYLOAD:'+path)
            mode = args[1] if len(args)>1 else None
            flags = args[2] if len(args)>2 else 0
            if (isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):
                state['denied_attempts'] += 1
                raise PermissionError('M5_DIRECTION_DIAG_READ_ONLY_PAYLOAD:'+path)
            state['NPZ_open_calls'] += 1; state['open_calls_by_path'][path] += 1
    sys.addaudithook(check)
    return state


def inspect(path, sha256, *, admitted):
    need(Path.cwd().resolve() == base.REPO and base.git('branch','--show-current') == 'work/gx1-current', 'CURRENT')
    binding = {'path':str(path),'sha256':sha256}
    with forbid_model_work(metadata=True):
        p = read_json(binding); root = Path(p['output_root'])
        expected_name = BRIDGE_NAME if p.get('role') == BRIDGE_ROLE else NAME
        need(p.get('schema_version') == SCHEMA+'_plan' and p.get('kind') == KIND and p.get('role') in ('diagnostic',BRIDGE_ROLE)
             and p['source_commit'] == base.git('rev-parse','HEAD') and Path(path) == EVIDENCE/(expected_name+'_PLAN.json')
             and root == EVIDENCE/expected_name and root.resolve() == root and not root.exists() and not root.is_symlink(), 'CANONICAL_FRESH_PLAN')
        dirty = set(base.git('diff','--name-only').splitlines()) | set(base.git('diff','--cached','--name-only').splitlines())
        need(dirty <= {'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'}
             and all(base.sha(base.REPO/k) == v for k,v in p['source_owners'].items()), 'FROZEN_SOURCE')
        pref = base.ref(base.POLICY); validate_gate(read_json(pref),p,binding,admitted=admitted)
        rebuilt = build_plan(name=p['name'],source_owners=p['source_owners'],design=p['inputs']['design'])
        need(json.dumps(p,sort_keys=True,allow_nan=False) == json.dumps(rebuilt,sort_keys=True,allow_nan=False), 'CANONICAL_METADATA')
    return p,binding,pref,payload_guard(p)


def decode_once(plan, key):
    # File hashes are the explicit seven-before/seven-after bookends in run().
    with np.load(plan['inputs'][key]['path'],allow_pickle=False) as archive:
        need(len(archive.files) == len(plan['metadata']['archive_inventory'][key])
             and set(archive.files) == set(plan['metadata']['archive_inventory'][key]), 'ARCHIVE_INVENTORY')
        arrays = {k:archive[k] for k in plan['metadata']['array_headers'][key]}
    for k,a in arrays.items():
        h = plan['metadata']['array_headers'][key][k]
        need(not a.dtype.hasobject and a.dtype.str == h['dtype'] and list(a.shape) == h['shape']
             and base.digest(a) == h['sha256'], 'ARRAY_BYTES:'+key+':'+k)
        a.flags.writeable = False
    return arrays


def execution_proof():
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_audit_execution,require_capped_lock_ancestry
    proof = require_capped_cpu_audit_execution()
    need(proof['memory_max'] == proof['memory_high'] == 4*1024**3 and proof['swap'] == 512*1024**2
         and proof['pids'] == 64 and proof['cpu_affinity'] == list(range(8)) and proof['numerical_threads'] == 1, 'EXACT_AUDIT_PROFILE')
    return {**proof,'lock':require_capped_lock_ancestry()}


def analyze(plan,binding,root,counts):
    bridge = plan.get('role') == BRIDGE_ROLE
    if bridge:
        from gx1.audit.native_m5_direction_price_path_diagnosis_metrics_v1 import same_cohort_bridge
    else:
        from gx1.audit.native_m5_direction_price_path_diagnosis_metrics_v1 import diagnose
    arrays = {}
    for key in _payloads(plan):
        arrays[key] = decode_once(plan,key)
        counts['input_container_decodes'] += 1; counts['input_fields_decoded'] += len(arrays[key])
        label = 'prediction' if key.startswith('prediction_') else 'target' if key.endswith('_targets') else 'state'
        counts[label+'_archives_decoded'] += 1; counts[label+'_fields_decoded'] += len(arrays[key])
    counts['unique_target_state_rows'] = len(arrays['fit_targets']['issue_ns'])+len(arrays['score_targets']['issue_ns'])
    design, scope = (BRIDGE_DESIGN,BRIDGE_SCOPE) if bridge else (DESIGN,SCOPE)
    stats = None if bridge else read_json(plan['inputs']['fit_statistics'])
    wrapper = {'reference':design,'value':read_json(design),'descriptive_quantiles':plan['metadata']['descriptive_quantiles']}
    reports = {}
    populations = [('FIT_PASS002','prediction_pass2','fit','2021'),('SCORE2022','prediction_score','score','2022')]
    if not bridge: populations.insert(0,('FIT_PASS001','prediction_pass1','fit','2021'))
    for label,pred,pop,year in populations:
        months = [year+'-'+f'{m:02d}' for m in range(1,13)]
        if bridge:
            result = same_cohort_bridge(arrays[pred],arrays[pop+'_targets'],expected_months=months,design=wrapper)
        else:
            result = diagnose(arrays[pred],arrays[pop+'_targets'],stats,native_state=arrays[pop+'_state'],
                native_source_rows=arrays[pop+'_state']['source_rows'],expected_months=months,design=wrapper)
        counts['diagnosis_calls'] += 1; counts['prediction_row_visits'] += len(arrays[pred]['issue_ns'])
        reports[label] = base.publish_json(root,label+('_BRIDGE.json' if bridge else '_DIAGNOSTIC.json'),result)
        counts['population_reports_written'] += 1
    summary_doc = {'schema_version':SCHEMA+'_summary','plan':binding,'design':design,'scope_authorization':scope,
        'reports':reports,'primary_checkpoint_unchanged':'final_pass2','candidate_remains_rejected':True,
        'diagnostic_not_rule_selection':True,'training_or_trade_authority':False}
    if bridge: summary_doc.update(role=BRIDGE_ROLE,original_diagnosis_result=plan['inputs']['original_diagnosis_result'])
    summary = base.publish_json(root,'SUMMARY.json',summary_doc)
    counts['summary_reports_written'] += 1
    return {'reports':reports,'summary':summary,'counts':counts,'complete':True}


def run(path,sha256,*,preflight=False):
    need(_DIRECTION_FIREWALL is not None,'NAMED_FIREWALL_BEFORE_IMPORTS_REQUIRED')
    execution = execution_proof(); plan,binding,pref,guard = inspect(path,sha256,admitted=not preflight)
    if preflight:
        return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':binding,'execution':execution,
            'direction_io_firewall':_DIRECTION_FIREWALL,'payload_guard':guard}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root,'CLAIM.json',{'plan':binding,'policy':pref,'pid':os.getpid(),
        'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':execution})
    def timeout(*_): raise TimeoutError('M5_DIRECTION_DIAG_DEADLINE')
    previous = signal.signal(signal.SIGALRM,timeout); signal.alarm(900); started = time.monotonic()
    counts = dict.fromkeys(plan['limits'],0)
    try:
        with forbid_model_work():
            for k in _payloads(plan):
                need(base.ref(plan['inputs'][k]['path']) == plan['inputs'][k],'INPUT_SHA_BEFORE')
                counts['file_SHA_bookends'] += 1
            report = analyze(plan,binding,root,counts)
            for k in _payloads(plan):
                need(base.ref(plan['inputs'][k]['path']) == plan['inputs'][k],'INPUT_SHA_AFTER')
                counts['file_SHA_bookends'] += 1
        need(counts == plan['limits'] and guard['denied_attempts'] == 0 and guard['NPZ_open_calls'] == 3*len(_payloads(plan))
             and all(v == 3 for v in guard['open_calls_by_path'].values()), 'EXACT_WORK_AND_IO_COUNTS')
        need(base.ref(base.POLICY) == pref and all(base.sha(base.REPO/k) == v for k,v in plan['source_owners'].items()), 'SOURCE_POLICY_BOOKENDS')
        need(all(_stat(plan['inputs'][k]) == v for k,v in plan['payload_stat'].items())
             and all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'), 'INPUT_BOOKENDS')
        need({p.name for p in root.iterdir()} == set(plan['output_names'])-{'RESULT.json','TERMINAL.json'}, 'EXACT_OUTPUTS')
        need(_DIRECTION_FIREWALL.get('denied_attempts') == 0, 'NAMED_FIREWALL_DENIALS')
        result = base.publish_json(root,'RESULT.json',{**report,'schema_version':SCHEMA+'_result','kind':KIND,
            'plan':binding,'claim':claim,'execution':execution,'elapsed_seconds':time.monotonic()-started,
            'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'TEST_accessed':False,
            'model_fits':0,'NN_forwards':0,'optimizer_updates':0,'direction_io_firewall':_DIRECTION_FIREWALL,
            'payload_guard':guard,'economic_edge_proven':False,'Entry_authority':False})
        terminal = {'status':'COMPLETE','exit_code':0,'plan':binding,'claim':claim,'result':result,'test_data_used':False,
            'direction_io_firewall':_DIRECTION_FIREWALL}
        base.publish_json(root,'TERMINAL.json',terminal); return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':binding,'claim':claim,
            'error_type':type(exc).__name__,'error':str(exc),'test_data_used':False,'direction_io_firewall':_DIRECTION_FIREWALL})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM,previous)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json',type=Path,required=True); parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--preflight',action='store_true'); a = parser.parse_args()
    expected = ['--plan-json',str(a.plan_json),'--plan-sha256',a.plan_sha256]+(['--preflight'] if a.preflight else [])
    need(sys.argv[1:] == expected,'EXACT_CLI')
    print(json.dumps(run(a.plan_json,a.plan_sha256,preflight=a.preflight),allow_nan=False))


if __name__ == '__main__': main()
