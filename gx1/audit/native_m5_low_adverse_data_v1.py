"""One-use CPU-only M5 target/statistics materialization from closed F1 sources."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_direction_path_readout_v1 as ancestry
from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.audit import native_future_state_oof_prefix_data_v1 as data
from gx1.contracts import native_m5_low_adverse_targets_v1 as targets

SCHEMA = 'gx1_native_m5_low_adverse_data_v1'
PROFILE = 'native_m5_low_adverse_data_v1'
SELF = 'gx1/audit/native_m5_low_adverse_data_v1.py'
SELF_TEST = 'tests/test_native_m5_low_adverse_data_v1.py'
TARGET_OWNER = 'gx1/contracts/native_m5_low_adverse_targets_v1.py'
EVIDENCE = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
DESIGN = {'path': str(EVIDENCE/'M5_LOW_ADVERSE_MEAN_DESIGN_20261205_001.json'),
          'sha256': '02d06ee84da11213bdea5bf8ecb262299a34143eb93367ba7284f8b194982a91'}
EXECUTION = {'class': 'producer', 'memory': '12G', 'swap': '512M', 'device': 'cpu', 'internal_seconds': 900}
WORK = 'direction_low_adverse_work'
REQUIRED_SOURCE_OWNERS = {SELF, SELF_TEST, TARGET_OWNER,
    'gx1/audit/native_m5_price_path_research_v1.py', 'gx1/audit/native_m5_direction_path_readout_v1.py',
    'gx1/audit/native_m5_full_direction_study_v1.py', 'gx1/audit/native_future_state_oof_prefix_data_v1.py',
    'gx1/contracts/gx1_capped_execution_v1.py', 'gx1/contracts/immutable_event_authority_v1.py'}
PAYLOADS = ('fit_path_arrays', 'score_path_arrays', 'fit_state_arrays', 'score_state_arrays')
STATE_KEYS = ('issue_ns', 'source_rows', 'target_start_ns', 'validity_ns', 'mature',
              'activity_known', 'activity', 'side_known', 'side_up')
OUTPUT_NAMES = ('FIT_TARGETS.npz', 'SCORE_TARGETS.npz', 'TASK_CONTRACT.json',
                'FIT_TARGET_CERTIFICATE.json', 'SCORE_TARGET_CERTIFICATE.json', 'FIT_STATISTICS.json',
                'FULL_AXIS_PROOF.json', 'EXACT_STATE_WINDOW_JOIN.json', 'CLAIM.json', 'RESULT.json', 'TERMINAL.json')


def need(ok, why):
    if not bool(ok):
        raise RuntimeError('M5_LOW_ADVERSE_DATA_' + why)


def _scope(policy, design):
    scope = policy['current_work'][WORK]['next_M5_primary_protocol']
    need(scope.get('source_data_preparation_authorized') is True
         and scope.get('test_training_authorized_after_qualification') is True
         and scope.get('training_authorized') is False and scope.get('TEST_authorized') is False
         and type(scope.get('candidate_count_maximum')) is int and scope['candidate_count_maximum'] == 1
         and scope.get('scope_authorization') == design['scope_authorization'], 'M5_SCOPE')
    return scope


def _parent(policy, name, prefix):
    job = policy['current_work']['twelve_point_research']['jobs'][name]
    claim = base.read(job['claim']); plan_ref = claim['plan']; parent_plan = base.read(plan_ref)
    gate = policy[parent_plan['stage']]
    need(job.get('status') == 'CLOSED_CONSUMED_COMPLETE'
         and all(job.get(k) == gate.get(k) for k in ('claim', 'result', 'terminal'))
         and gate.get('plan') == plan_ref, 'PARENT_JOB_BINDING')
    refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    refs.update({'FINAL_' + k: gate['FINAL_backup'][k] for k in ('receipt', 'manifest')})
    refs.update({'SOURCE_' + k: gate['SOURCE_backup'][k] for k in ('receipt', 'manifest')})
    inputs = {prefix + '_' + k: v for k, v in refs.items()}
    documents = {k: base.read(v) for k, v in inputs.items()}
    source_receipt, source_manifest = (documents[prefix + '_SOURCE_' + k] for k in ('receipt', 'manifest'))
    need(gate.get('SOURCE_backup_verified') is True
         and source_receipt.get('label') == 'SOURCE'
         and source_receipt.get('plan') == source_manifest.get('plan') == plan_ref
         and source_receipt.get('manifest_sha256') == refs['SOURCE_manifest']['sha256']
         and all(source_receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
         and type(source_receipt.get('members_verified')) is int
         and source_receipt['members_verified'] == len(source_manifest['files'])
         and any(v.get('path') == plan_ref['path'] and v.get('sha256') == plan_ref['sha256']
                 for v in source_manifest['files']), 'PARENT_SOURCE')
    return inputs, {k: prefix + '_' + k for k in ancestry.PARENT_KEYS}, documents


def _facts(policy, design_ref):
    """Metadata-only authentication; new refs are appended after historical witness."""
    need(design_ref == DESIGN, 'EXACT_DESIGN_REF')
    design = base.read(design_ref)
    need(design.get('schema_version') == 'gx1_native_M5_low_adverse_mean_design_v1'
         and design.get('model_function') == 'native_m5_low_adverse_mean'
         and design.get('fold') == 'F1' and design.get('target_names') == list(targets.TARGET_NAMES), 'DESIGN')
    scope = _scope(policy, design)
    inputs, parents, documents = {}, {}, {}
    for job, prefix in (('EVENTS_001', 'events'), ('STUDY_F1_TCN_FEATURES_001', 'features')):
        added, parent, docs = _parent(policy, job, prefix)
        inputs.update(added); parents[prefix] = parent; documents.update(docs)
    events = documents['events_result']; feature = documents['features_result']; fold = events['folds']['F1']
    inputs['source_schema'] = fold['model_schema']; inputs['coverage'] = events['coverage']
    for pop in ('fit', 'score'):
        inputs[pop + '_path_arrays'] = fold['populations'][pop]['arrays']
        inputs[pop + '_path_certificate'] = fold['populations'][pop]['certificate']
    documents.update({k: base.read(v) for k, v in inputs.items()
                      if k not in documents and Path(v['path']).suffix == '.json'})
    # Only original closed-FINAL members enter this historical witness.
    ancestry.validate_parents({'inputs': inputs, 'parents': parents}, policy, documents)
    need(all(events.get(k) is True and feature.get(k) is True
             for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and feature['identity']['inputs']['old_fold_manifest'] == fold['old_fold_manifest'], 'CLOSED_IDENTITY_BOOKENDS')
    inputs['fold_manifest'] = fold['old_fold_manifest']
    checked = data.metadata(inputs['fold_manifest']); manifest = checked['manifest_value']
    need(manifest['fold_id'] == 'F1' and checked['normalization']['contract_sha256'] == feature['identity']['normalization_sha256'], 'OWN_F1_NORMALIZATION')
    for key in ('OOF_plan', 'normalization', 'prior', 'input_binding_ref', 'source_dataset', 'source_snapshot'):
        inputs['native_' + key] = manifest[key]
    for pop in ('fit', 'score'):
        inputs[pop + '_state_arrays'] = manifest[pop]['arrays']
        inputs[pop + '_state_certificate'] = manifest[pop]['certificate']
        cert = documents[pop + '_path_certificate']; expected = design[pop.upper()]
        cov = documents['coverage']['own_fold_populations']['F1_' + pop.upper()]['whole_population']['M5']
        known = [cov['terminal_ATR_usable']] + [cov['full_path_ATR_usable']] * 6
        need(cert['arrays'] == inputs[pop + '_path_arrays'] and cert['model_schema'] == inputs['source_schema']
             and cert['rows'] == expected['rows'] and cert['lower_ns'] == expected['lower_ns']
             and cert['upper_ns'] == expected['upper_ns'] and known == expected['expected_known_counts']
             and all(cert[k] == manifest[pop][k] == feature['identity']['populations'][pop][k]
                     for k in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256'))
             and set(STATE_KEYS) <= set(manifest[pop]['array_headers']), 'FULL_AXIS_METADATA:' + pop)
        targets._source_metadata(cert, inputs[pop + '_path_certificate'], documents['source_schema'],
            inputs['source_schema'], pop.upper())
        for key in STATE_KEYS:
            header = manifest[pop]['array_headers'][key]
            shape = [cert['rows']] if key in ('issue_ns', 'source_rows') else [cert['rows'], 5]
            dtype = '<i8' if key in ('issue_ns', 'source_rows', 'target_start_ns', 'validity_ns') else '|b1'
            need(set(header) == {'shape', 'dtype', 'sha256'} and header['shape'] == shape and header['dtype'] == dtype
                 and type(header['sha256']) is str and re.fullmatch('[0-9a-f]{64}', header['sha256']) is not None,
                 'STATE_HEADER:' + pop + ':' + key)
    # New authorization/design and native-fold-bound STATE refs were not old FINAL outputs.
    inputs.update(design=design_ref, scope_authorization=scope['scope_authorization'])
    documents.update({k: base.read(v) for k, v in inputs.items()
                      if k not in documents and Path(v['path']).suffix == '.json'})
    task = targets.fit_task_contract(source_certificate=documents['fit_path_certificate'],
        source_certificate_ref=inputs['fit_path_certificate'], source_schema=documents['source_schema'],
        source_schema_ref=inputs['source_schema'], design_ref=design_ref, fit_cutoff_ns=design['FIT']['upper_ns'],
        expected_known_counts=design['FIT']['expected_known_counts'], batch_rows=design['recipe']['train_batch_rows'])
    need(task['batch_rows'] == 96 and task['rows'] == 70579 and design['SCORE']['rows'] == 70881
         and task['expected_known_counts'] == [70311] * 7
         and design['SCORE']['expected_known_counts'] == [70614] * 7, 'FIXED_CANDIDATE_GEOMETRY')
    return inputs, parents, documents, checked, task, design


def build_plan(*, name, source_owners, design):
    need(type(name) is str and re.fullmatch(r'M5_LOW_ADVERSE_DATA_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'NAME')
    need(type(source_owners) is dict and REQUIRED_SOURCE_OWNERS <= set(source_owners)
         and all(type(k) is str and not Path(k).is_absolute() and '..' not in Path(k).parts
                 and type(v) is str and re.fullmatch('[0-9a-f]{64}', v) is not None for k, v in source_owners.items()), 'SOURCE_OWNERS')
    with old.metadata_only():
        policy = json.loads(base.POLICY.read_text())
        inputs, parents, documents, checked, task, adopted = _facts(policy, design)
    limits = dict.fromkeys(('model_constructions', 'NN_forwards', 'optimizer_constructions', 'optimizer_updates',
        'backward_calls', 'normalization_fits', 'provider_packet_gathers', 'raw_feature_materializations',
        'classifier_fits', 'prior_fits', 'SCORE_target_statistics_fits', 'TEST_rows'), 0)
    limits.update(input_npz_decodes=4, source_arrays_decoded=28, PATH_arrays_decoded=10, STATE_arrays_decoded=18,
        target_projections=2, state_exact_window_joins=2, target_statistics_fits=1,
        FIT_rows=70579, SCORE_rows=70881, output_npz_prepublication_validations=2,
        output_npz_writes=2, output_npz_readbacks=2)
    return {'schema_version': SCHEMA + '_plan', 'kind': 'native_m5_low_adverse_data', 'profile': PROFILE,
        'role': 'data', 'name': name, 'stage': name.lower(), 'source_commit': base.git('rev-parse', 'HEAD'),
        'source_owners': dict(source_owners), 'inputs': inputs, 'parents': parents, 'task_contract': task,
        'metadata': {'FIT': adopted['FIT'], 'SCORE': adopted['SCORE'],
            'native_state_headers': {p: checked['manifest_value'][p]['array_headers'] for p in ('fit', 'score')},
            'PATH_source_keys': list(targets.SOURCE_KEYS), 'STATE_source_keys': list(STATE_KEYS),
            'target_names': list(targets.TARGET_NAMES), 'normalization_ref': inputs['native_normalization'],
            'input_binding_ref': inputs['native_input_binding_ref'], 'all_issue_axis_preserved': True,
            'target_masks_are_own_coordinate_masks': True, 'SCORE_statistics': False},
        'payload_stat': {k: old.payload_stat(inputs[k]) for k in PAYLOADS},
        'output_root': str(EVIDENCE / name), 'output_names': list(OUTPUT_NAMES),
        'execution': dict(EXECUTION), 'max_invocations': 1, 'limits': limits,
        'target_statistics_authorized': True, 'training_authorized': False, 'scientific_fit_authorized': False,
        'input_normalization_refit': False, 'SCORE_read_allowed': True, 'TEST_read_allowed': False,
        'M1_used': False, 'GC_used': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def validate_gate(policy, plan, binding, *, admitted):
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS), 'GLOBAL_FLAGS')
    scope = _scope(policy, base.read(plan['inputs']['design']))
    gate = policy.get(plan['stage'], {})
    job = scope.get('jobs', {}).get('data', {})
    need(job.get('stage') == plan['stage'] and job.get('plan') == binding
         and scope.get('source_qualification', {}).get(SCHEMA) == gate.get('source_qualification'), 'OWN_SCOPE_JOB')
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized') is admitted and gate.get('target_statistics_authorized') is admitted
         and all(gate.get(k) is False for k in ('training_authorized', 'relaunch_authorized', 'TEST_authorized'))
         and gate.get('plan') == binding and all(type(gate.get(k)) is int and gate[k] == v for k, v in
            {'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0,
             'remaining_invocations': int(admitted)}.items()), 'ONE_USE_GATE')
    qualified = base.read(gate['source_qualification'])
    need(qualified.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and qualified.get('source_owner_scopes', {}).get(SCHEMA) == plan['source_owners'], 'SOURCE_QUALIFICATION')
    if admitted:
        work = policy['current_work'][WORK]
        need(work.get('active_stage') == plan['stage'] and work.get('active_plan') == binding, 'ACTIVE_OWNER')
        need(gate.get('SOURCE_backup_verified') is True and set(gate.get('SOURCE_backup', {})) == {'receipt', 'manifest'}, 'SOURCE_REQUIRED')
        receipt, manifest = (base.read(gate['SOURCE_backup'][k]) for k in ('receipt', 'manifest'))
        need(receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == binding
             and receipt.get('manifest_sha256') == gate['SOURCE_backup']['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
             and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']), 'SOURCE_PHYSICAL')
        members = {v['path']: v['sha256'] for v in manifest['files']}
        required = [binding, gate['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path': str(base.REPO / k), 'sha256': v} for k, v in plan['source_owners'].items()]
        need(all(members.get(v['path']) == v['sha256'] for v in required), 'SOURCE_MEMBERS')


def payload_guard(plan):
    paths = [plan['inputs'][k]['path'] for k in PAYLOADS] + [str(Path(plan['output_root']) / n) for n in ('FIT_TARGETS.npz', 'SCORE_TARGETS.npz')]
    state = {'allowed_array_paths': sorted(paths), 'input_payload_files': 4, 'output_payload_files': 2, 'denied_attempts': 0}
    def check(event, args):
        if event != 'open' or not args or isinstance(args[0], int): return
        try: path = os.fsdecode(os.fspath(args[0]))
        except TypeError: return
        if Path(path).suffix.lower() in ('.npz', '.npy', '.pt', '.parquet', '.safetensors') and path not in paths:
            state['denied_attempts'] += 1
            raise PermissionError('M5_LOW_ADVERSE_DATA_UNBOUND_PAYLOAD:' + path)
    sys.addaudithook(check)
    return state


def inspect(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'CURRENT')
    path = Path(path); binding = {'path': str(path), 'sha256': sha256}
    with old.metadata_only():
        p = base.read(binding)
        need(p.get('schema_version') == SCHEMA + '_plan' and p.get('profile') == PROFILE
             and p.get('kind') == 'native_m5_low_adverse_data' and p.get('role') == 'data'
             and p.get('source_commit') == base.git('rev-parse', 'HEAD'), 'SCHEMA_SOURCE')
        root = Path(p['output_root'])
        need(path == EVIDENCE / (p['name'] + '_PLAN.json') and root == EVIDENCE / p['name']
             and root.resolve() == root and not root.exists() and not root.is_symlink(), 'CANONICAL_FRESH')
        dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
        need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
             and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'FROZEN_SOURCE')
        pref = base.ref(base.POLICY); policy = base.read(pref)
        validate_gate(policy, p, binding, admitted=admitted)
        rebuilt = build_plan(name=p['name'], source_owners=p['source_owners'], design=p['inputs']['design'])
        need(json.dumps(p, sort_keys=True, allow_nan=False) == json.dumps(rebuilt, sort_keys=True, allow_nan=False)
             and not torch.cuda.is_initialized(), 'CANONICAL_METADATA_NO_CUDA')
    guard = payload_guard(p)
    return p, binding, pref, guard


def decode_selected(binding, all_headers, keys):
    """Four archive opens; decode only selected fields, while proving inventory."""
    need(base.ref(binding['path']) == binding, 'SOURCE_FILE_SHA')
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(set(archive.files) == set(all_headers) and set(keys) <= set(all_headers), 'SOURCE_INVENTORY')
        arrays = {k: archive[k] for k in keys}
    for k, a in arrays.items():
        h = all_headers[k]
        need(not a.dtype.hasobject and a.dtype.str == h['dtype'] and list(a.shape) == h['shape']
             and base.digest(a) == h['sha256'], 'SOURCE_ARRAY:' + k)
        a.flags.writeable = False
    need(base.ref(binding['path']) == binding, 'SOURCE_FILE_BOOKEND')
    return arrays


def materialize(plan, binding, root):
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    counts = dict.fromkeys(plan['limits'], 0); projected = {}; certificates = {}; joins = {}; refs = {}
    schema = base.read(plan['inputs']['source_schema'])
    task = plan['task_contract']; statistics = None
    for pop in ('fit', 'score'):
        source_cert = base.read(plan['inputs'][pop + '_path_certificate'])
        source = decode_selected(plan['inputs'][pop + '_path_arrays'], source_cert['array_headers'], targets.SOURCE_KEYS)
        counts['input_npz_decodes'] += 1; counts['source_arrays_decoded'] += 5; counts['PATH_arrays_decoded'] += 5
        if pop == 'fit':
            out, cert = targets.project_fit_targets(source_arrays=source, source_certificate=source_cert,
                source_schema=schema, task_contract=task, max_rows=plan['metadata']['FIT']['rows'])
            statistics = targets.fit_statistics(targets=out, target_certificate=cert, task_contract=task)
            counts['target_statistics_fits'] += 1
            targets.require_model_data(task, cert, statistics)
        else:
            out, cert = targets.project_score_targets(source_arrays=source, source_certificate=source_cert,
                source_certificate_ref=plan['inputs']['score_path_certificate'], source_schema=schema,
                task_contract=task, fit_target_certificate=certificates['fit'], fit_statistics=statistics,
                max_rows=plan['metadata']['SCORE']['rows'], expected_known_counts=plan['metadata']['SCORE']['expected_known_counts'])
        counts['target_projections'] += 1; counts[pop.upper() + '_rows'] = len(out['issue_ns'])
        state = decode_selected(plan['inputs'][pop + '_state_arrays'], plan['metadata']['native_state_headers'][pop], STATE_KEYS)
        counts['input_npz_decodes'] += 1; counts['source_arrays_decoded'] += 9; counts['STATE_arrays_decoded'] += 9
        joined = targets.state_eval_masks(targets=out, native_state=state, native_source_rows=state['source_rows'])
        counts['state_exact_window_joins'] += 1
        joins[pop] = {'source_state_arrays': plan['inputs'][pop + '_state_arrays'], **joined['report']}
        stream = io.BytesIO(); np.savez_compressed(stream, **out); raw = stream.getvalue(); stream.close()
        expected_sha = old._strict_npz_bytes(raw, cert['array_headers']); counts['output_npz_prepublication_validations'] += 1
        path = root / (pop.upper() + '_TARGETS.npz'); _publish_bytes(path, raw)
        arrays_ref = base.ref(path); counts['output_npz_writes'] += 1
        need(arrays_ref['sha256'] == expected_sha, 'OUTPUT_SHA')
        old.decode_npz(arrays_ref, cert['array_headers']); counts['output_npz_readbacks'] += 1
        refs[pop + '_arrays'] = arrays_ref; projected[pop] = out; certificates[pop] = cert
        del source, state, raw
    refs['task_contract'] = base.publish_json(root, 'TASK_CONTRACT.json', task)
    refs['FIT_target_certificate'] = base.publish_json(root, 'FIT_TARGET_CERTIFICATE.json', certificates['fit'])
    refs['SCORE_target_certificate'] = base.publish_json(root, 'SCORE_TARGET_CERTIFICATE.json', certificates['score'])
    refs['FIT_statistics'] = base.publish_json(root, 'FIT_STATISTICS.json', statistics)
    refs['exact_state_window_join'] = base.publish_json(root, 'EXACT_STATE_WINDOW_JOIN.json', {
        'schema_version': SCHEMA + '_state_join', 'plan': binding, 'populations': joins,
        'all_issue_axis_preserved': True, 'training_filter': False, 'state_targets_changed': False})
    proof = {'schema_version': SCHEMA + '_full_axis_proof', 'plan': binding, **refs,
        'populations': {p: {'rows': len(projected[p]['issue_ns']), 'known_counts': certificates[p]['known_counts'],
            'unknown_counts': certificates[p]['unknown_counts'], 'issue_ns_sha256': certificates[p]['issue_ns_sha256'],
            'source_rows_sha256': certificates[p]['source_rows_sha256'], 'target_mask_sha256': base.digest(projected[p]['target_mask']),
            'source_arrays': plan['inputs'][p + '_path_arrays'], 'source_certificate': plan['inputs'][p + '_path_certificate']}
            for p in ('fit', 'score')}, 'original_inputs_unchanged': True, 'all_issue_axis_preserved': True,
        'input_normalization_refit': False, 'SCORE_statistics': False, 'target_statistics_fits': 1,
        'model_constructions': 0, 'NN_forwards': 0, 'TEST_rows': 0}
    refs['full_axis_proof'] = base.publish_json(root, 'FULL_AXIS_PROOF.json', proof)
    need(counts == plan['limits'], 'EXACT_COUNTS')
    return {'schema_version': SCHEMA + '_result', 'kind': plan['kind'], 'complete': True, **refs,
        'counts': counts, 'source_array_keys_decoded': {'PATH': list(targets.SOURCE_KEYS), 'STATE': list(STATE_KEYS)},
        'target_statistics_fits': 1, 'SCORE_target_statistics_fits': 0, 'input_normalization_refit': False,
        'all_issue_axis_preserved': True, 'CUDA_initialized': False, 'NN_model_authority': False,
        'scientific_fit_authorized': False, 'TEST_payloads_decoded': 0}


def run(path, sha256, *, preflight=False):
    import torch
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution = require_capped_cpu_research_producer_execution()
    plan, binding, pref, guard = inspect(path, sha256, admitted=not preflight)
    if preflight:
        return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL', 'plan': binding, 'execution': execution}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': pref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame): raise TimeoutError('M5_LOW_ADVERSE_DATA_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(900); started = time.monotonic()
    def forbidden(*args, **kwargs): raise RuntimeError('M5_LOW_ADVERSE_DATA_MODEL_OR_TRAINING_FORBIDDEN')
    try:
        with patch.object(torch.cuda, '_lazy_init', forbidden), patch.object(torch, 'load', forbidden), \
             patch.object(torch.nn.Module, '__init__', forbidden), patch.object(torch.optim.Optimizer, '__init__', forbidden), \
             patch.object(torch.Tensor, 'backward', forbidden), patch.object(torch.autograd, 'grad', forbidden), \
             patch.object(torch.autograd, 'backward', forbidden):
            result = materialize(plan, binding, root)
        need(not torch.cuda.is_initialized() and base.ref(base.POLICY) == pref
             and all(base.sha(base.REPO/k) == v for k, v in plan['source_owners'].items()), 'SOURCE_POLICY_BOOKENDS')
        need(all(old.payload_stat(plan['inputs'][k]) == v for k, v in plan['payload_stat'].items())
             and all(base.ref(plan['inputs'][k]['path']) == plan['inputs'][k] for k in PAYLOADS)
             and all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json')
             and guard['denied_attempts'] == 0, 'INPUT_BOOKENDS')
        need({p.name for p in root.iterdir()} == set(OUTPUT_NAMES) - {'RESULT.json', 'TERMINAL.json'}, 'EXACT_OUTPUTS')
        rb = base.publish_json(root, 'RESULT.json', {**result, 'plan': binding, 'claim': claim,
            'elapsed_seconds': time.monotonic()-started, 'peak_RSS_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
            'execution': execution, 'payload_guard': guard, 'source_unchanged': True,
            'policy_unchanged': True, 'all_input_bookends': True, 'TEST_accessed': False, 'M1_used': False,
            'Entry_authority': False, 'economic_edge_proven': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': rb, 'test_data_used': False}
        base.publish_json(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1, 'plan': binding,
            'claim': claim, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    expected = ['--plan-json', str(args.plan_json), '--plan-sha256', args.plan_sha256]
    if args.preflight: expected.append('--preflight')
    need(sys.argv[1:] == expected, 'EXACT_CLI')
    print(json.dumps(run(args.plan_json, args.plan_sha256, preflight=args.preflight), allow_nan=False))


if __name__ == '__main__':
    main()
