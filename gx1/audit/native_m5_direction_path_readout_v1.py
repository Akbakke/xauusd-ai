"""One exact output-only direction/path readout; no model or trading authority.

This authority joins frozen, completed parent outputs. It neither reconstructs
features nor reopens the consumed parent campaigns. The integrator owns its
new immutable plan, qualification, physical backups and single-use policy gate.
"""
from __future__ import annotations

if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    install_native_m5_direction_io_firewall()

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

import numpy as np
from gx1.audit import native_m5_price_path_research_v1 as base

SCHEMA = 'gx1_native_m5_direction_path_readout_v1'
WORK_KEY = 'direction_low_adverse_work'
MODEL_NAMES = ('linear_logistic', 'tcn', 'patch', 'frozen_probe', 'lightgbm_side')
PARENT_NAMES = (*MODEL_NAMES, 'targets', 'events', 'episodes')
PARENT_KEYS = ('plan', 'claim', 'result', 'terminal', 'FINAL_receipt', 'FINAL_manifest')
DOCUMENT_KEYS = ('target_certificate', 'task_contract', 'fit_prior', 'event_certificate', 'episode_result')
PAYLOAD_KEYS = ('targets', 'events', 'episode_context', *('prediction_' + k for k in MODEL_NAMES))
EXECUTION = {'class': 'producer', 'memory': '12G', 'swap': '512M', 'internal_seconds': base.QUALIFICATION_SECONDS}
SELF_PATH = 'gx1/audit/native_m5_direction_path_readout_v1.py'
SELF_TEST = 'tests/test_native_m5_direction_path_readout_v1.py'


def need(ok, reason):
    if not bool(ok):
        raise ValueError('DIRECTION_PATH_READOUT_' + reason)


def at(document, path):
    need(type(path) is list and all(type(k) is str for k in path), 'METADATA_PATH')
    value = document
    for key in path:
        need(type(value) is dict and key in value, 'METADATA_KEY:' + key)
        value = value[key]
    return value


def validate_plan(plan):
    need(plan.get('schema_version') == SCHEMA + '_plan'
         and type(plan.get('name')) is str
         and re.fullmatch(r'DIRECTION_PATH_READOUT_[0-9]{8}_[0-9]{3}', plan['name']) is not None
         and plan.get('stage') == plan['name'].lower(), 'PLAN_IDENTITY')
    need(plan.get('execution') == EXECUTION and plan.get('max_invocations') == 1
         and type(plan.get('max_invocations')) is int, 'BOUNDED_EXECUTION')
    for key in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers'):
        need(type(plan.get(key)) is int and plan[key] == 0, 'ZERO_WORK:' + key)
    for key in ('training_authorized', 'TEST_read_allowed', 'M1_used', 'GC_used',
                'Entry_Exit_broker_orders_spending_promotion_authority'):
        need(plan.get(key) is False, 'CLOSED_AUTHORITY:' + key)
    need(type(plan.get('source_owners')) is dict and {SELF_PATH, SELF_TEST,
         'gx1/audit/native_ta_feature_evidence_v1.py'} <= set(plan['source_owners']), 'SOURCE_SCOPE')
    need(type(plan.get('inputs')) is dict and plan['inputs']
         and type(plan.get('parents')) is dict and set(plan['parents']) == set(PARENT_NAMES), 'INPUT_PARENTS')
    for parent in plan['parents'].values():
        need(type(parent) is dict and set(parent) == set(PARENT_KEYS)
             and all(type(k) is str and k in plan['inputs'] for k in parent.values()), 'PARENT_KEYS')
    need(type(plan.get('documents')) is dict and set(plan['documents']) == set(DOCUMENT_KEYS)
         and all(k in plan['inputs'] for k in plan['documents'].values()), 'DOCUMENT_KEYS')
    need(type(plan.get('model_results')) is dict and set(plan['model_results']) == set(MODEL_NAMES)
         and all(plan['model_results'][k] == plan['parents'][k]['result'] for k in MODEL_NAMES), 'MODEL_RESULTS')
    need(type(plan.get('payloads')) is dict and set(plan['payloads']) == set(PAYLOAD_KEYS), 'PAYLOAD_KEYS')
    for value in plan['payloads'].values():
        need(type(value) is dict and set(value) == {'input_key', 'metadata_key', 'arrays_path', 'headers_path'}
             and value['input_key'] in plan['inputs'] and value['metadata_key'] in plan['inputs'], 'PAYLOAD_DESCRIPTOR')
        need(Path(plan['inputs'][value['input_key']]['path']).suffix == '.npz', 'NPZ_ONLY')
    limits = plan.get('limits')
    need(type(limits) is dict and set(limits) == {'max_rows', 'max_legs'}
         and all(type(v) is int and v > 0 for v in limits.values()), 'LIMITS')
    root = Path(plan['output_root'])
    need(root.is_absolute() and root.resolve() == root and root.parent.parent == Path('/home/andre2/GX1_RUNS')
         and root.name == plan['name'], 'CANONICAL_OUTPUT')


def validate_gate(policy, plan, binding, *, admitted):
    for key in base.CLOSED_FLAGS:
        need(policy.get(key) is False, 'GLOBAL_FLAG:' + key)
    gate = policy.get(plan['stage'], {})
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('plan') == binding and gate.get('execution_authorized') is admitted
         and gate.get('training_authorized') is False and gate.get('relaunch_authorized') is False
         and gate.get('TEST_authorized') is False, 'EXACT_GATE')
    counters = {'remaining_invocations': int(admitted), 'max_invocations': 1,
                'claimed_invocations': 0, 'completed_invocations': 0}
    need(all(type(gate.get(k)) is int and gate[k] == v for k, v in counters.items()), 'ONE_USE_COUNTERS')
    qualification = base.read(gate['source_qualification'])
    need(qualification.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and qualification.get('source_owner_scopes', {}).get(SCHEMA) == plan['source_owners'], 'QUALIFIED_SCOPE')
    if admitted:
        work = policy.get('current_work', {}).get(WORK_KEY, {})
        need(work.get('active_stage') == plan['stage'] and work.get('active_plan') == binding, 'ACTIVE_WORK_OWNER')
        need(gate.get('SOURCE_backup_verified') is True
             and type(gate.get('SOURCE_backup')) is dict
             and set(gate['SOURCE_backup']) == {'receipt', 'manifest'}, 'SOURCE_BACKUP_REQUIRED')
        backup = gate['SOURCE_backup']
        receipt, manifest = base.read(backup['receipt']), base.read(backup['manifest'])
        need(receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == binding
             and receipt.get('manifest_sha256') == backup['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
             'SOURCE_BACKUP_PHYSICAL_PROOF')
        files = {v['path']: v['sha256'] for v in manifest['files']}
        required = [binding, gate['source_qualification']]
        required += [{'path': str(base.REPO / k), 'sha256': v} for k, v in plan['source_owners'].items()]
        required += [v for v in plan.get('inputs', {}).values() if Path(v['path']).suffix == '.json']
        need(type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
             and all(files.get(v['path']) == v['sha256'] for v in required), 'SOURCE_BACKUP_MEMBERS')


def validate_parents(plan, policy, documents):
    """Exact original closed ancestry and physically verified FINAL membership."""
    members = set()
    exempt = set()
    for name, keys in plan['parents'].items():
        refs = {k: plan['inputs'][v] for k, v in keys.items()}
        docs = {k: documents[v] for k, v in keys.items()}
        parent, result, terminal, claim = (docs[k] for k in ('plan', 'result', 'terminal', 'claim'))
        gate = policy.get(parent['stage'], {})
        need(terminal.get('status') == 'COMPLETE' and type(terminal.get('exit_code')) is int
             and terminal['exit_code'] == 0 and terminal.get('plan') == refs['plan']
             and terminal.get('claim') == refs['claim'] and terminal.get('result') == refs['result']
             and result.get('plan') == refs['plan'] and result.get('claim') == refs['claim']
             and claim.get('plan') == refs['plan'], 'PARENT_CHAIN:' + name)
        need(gate.get('status') == 'CLOSED_CONSUMED_COMPLETE'
             and gate.get('execution_authorized') is False and gate.get('training_authorized') is False
             and gate.get('relaunch_authorized') is False and gate.get('TEST_authorized') is False
             and gate.get('plan') == refs['plan'] and gate.get('claim') == refs['claim']
             and gate.get('result') == refs['result'] and gate.get('terminal') == refs['terminal']
             and all(type(gate.get(k)) is int and gate[k] == v for k, v in
                     {'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1}.items()),
             'CLOSED_PARENT_GATE:' + name)
        receipt, manifest = docs['FINAL_receipt'], docs['FINAL_manifest']
        final = {'receipt': refs['FINAL_receipt'], 'manifest': refs['FINAL_manifest']}
        need(gate.get('FINAL_backup_verified') is True and gate.get('FINAL_backup') == final
             and receipt.get('label') == 'FINAL' and receipt.get('plan') == manifest.get('plan') == refs['plan']
             and receipt.get('manifest_sha256') == refs['FINAL_manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
             'PARENT_PHYSICAL_FINAL:' + name)
        files = {v['path']: v for v in manifest['files']}
        need(all(files.get(refs[k]['path'], {}).get('sha256') == refs[k]['sha256']
                 for k in ('plan', 'claim', 'result', 'terminal')), 'PARENT_FINAL_MEMBERS:' + name)
        # A FINAL authenticates its historical mutable snapshots too. Only
        # declared immutable input pairs are reused, never a merged latest path.
        members.update((path, entry['sha256']) for path, entry in files.items())
        exempt.update(keys.values())
    for key, binding in plan['inputs'].items():
        need(key in exempt or (binding['path'], binding['sha256']) in members, 'UNWITNESSED_INPUT:' + key)


def payload_guard(plan):
    allowed = {plan['inputs'][v['input_key']]['path'] for v in plan['payloads'].values()}
    state = {'allowed_array_paths': sorted(allowed), 'denied_attempts': 0, 'model_payloads_authorized': False}
    def check(event, args):
        if event != 'open' or not args or isinstance(args[0], int):
            return
        try:
            path = os.fsdecode(os.fspath(args[0]))
        except TypeError:
            return
        if Path(path).suffix.lower() in ('.npz', '.npy', '.pt', '.parquet', '.safetensors') and path not in allowed:
            state['denied_attempts'] += 1
            raise PermissionError('DIRECTION_PATH_UNBOUND_OR_MODEL_PAYLOAD:' + path)
    sys.addaudithook(check)
    return state


def inspect(path, sha256, *, admitted):
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'CURRENT')
    binding = {'path': str(path), 'sha256': sha256}
    plan = base.read(binding)
    validate_plan(plan)
    need(base.git('rev-parse', 'HEAD') == plan['source_commit'], 'SOURCE_COMMIT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}, 'FROZEN_SOURCE')
    need(all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()), 'SOURCE_BYTES')
    need(not Path(plan['output_root']).exists(), 'FRESH_OUTPUT')
    policy_ref = base.ref(base.POLICY)
    policy = base.read(policy_ref)
    validate_gate(policy, plan, binding, admitted=admitted)
    guard = payload_guard(plan)
    documents = {}
    for key, value in plan['inputs'].items():
        need(base.ref(value['path']) == value, 'INPUT_SHA:' + key)
        if Path(value['path']).suffix == '.json':
            documents[key] = base.read(value)
    validate_parents(plan, policy, documents)
    for value in plan['payloads'].values():
        metadata = documents[value['metadata_key']]
        need(at(metadata, value['arrays_path']) == plan['inputs'][value['input_key']]
             and type(at(metadata, value['headers_path'])) is dict, 'PAYLOAD_METADATA')
    return plan, binding, policy_ref, documents, guard


def load_packets(plan, documents):
    packets = {}
    for name, spec in plan['payloads'].items():
        headers = at(documents[spec['metadata_key']], spec['headers_path'])
        with np.load(plan['inputs'][spec['input_key']]['path'], allow_pickle=False) as archive:
            need(set(archive.files) == set(headers), 'ARRAY_NAMES:' + name)
            packet = {k: archive[k] for k in archive.files}
        for key, value in packet.items():
            header = headers[key]
            need(not value.dtype.hasobject and list(value.shape) == header['shape']
                 and value.dtype.str == header['dtype'] and base.digest(value) == header['sha256'], 'ARRAY_BYTES:' + name + ':' + key)
            if 'descr' in header:
                need(json.loads(json.dumps(value.dtype.descr)) == header['descr'], 'ARRAY_DTYPE:' + key)
        packets[name] = packet
    return packets


def report(plan, documents, packets):
    from gx1.audit.native_ta_feature_evidence_v1 import review_conditional_direction_outputs
    docs = {k: documents[v] for k, v in plan['documents'].items()}
    results = {k: documents[v] for k, v in plan['model_results'].items()}
    episode = docs['episode_result']['context']
    episode_context = {'contract': episode['episode_contract'], 'identity': episode['episode_identity'],
                       'legs': packets['episode_context']['legs'], 'legs_sha256': episode['legs_sha256']}
    fit = {k: {'curves': v['curves']} if 'curves' in v else {'whole_FIT_metrics': v['whole_FIT_metrics']} for k, v in results.items()}
    return review_conditional_direction_outputs(
        targets=packets['targets'], target_certificate=docs['target_certificate'],
        task_contract=docs['task_contract'], fit_prior=docs['fit_prior'],
        predictions={k: packets['prediction_' + k] for k in MODEL_NAMES},
        prediction_metadata={k: v['SCORE_predictions'] for k, v in results.items()}, fit_aggregates=fit,
        events=packets['events'], event_certificate=docs['event_certificate'], episode_context=episode_context,
        **plan['limits'])


def run(path, sha256, *, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution = require_capped_cpu_research_producer_execution()
    plan, binding, policy_ref, documents, guard = inspect(path, sha256, admitted=not preflight)
    if preflight:
        return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE', 'plan': binding,
                'execution': execution, 'payload_guard': guard}
    root = Path(plan['output_root'])
    root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': policy_ref,
        'pid': os.getpid(), 'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame):
        raise TimeoutError('DIRECTION_PATH_READOUT_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(EXECUTION['internal_seconds'])
    start = time.monotonic()
    try:
        packets = load_packets(plan, documents)
        output = report(plan, documents, packets)
        need(type(output) is dict, 'REPORT_DOCUMENT')
        need(base.ref(base.POLICY) == policy_ref and all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()),
             'SOURCE_POLICY_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in plan['inputs'].values()) and guard['denied_attempts'] == 0, 'INPUT_BOOKENDS')
        result = base.publish_json(root, 'RESULT.json', {**output, 'plan': binding, 'claim': claim,
            'stage': plan['stage'], 'elapsed_seconds': time.monotonic() - start, 'execution': execution,
            'payload_guard': guard, 'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'model_fits': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'feature_gathers': 0,
            'TEST_accessed': False, 'M1_used': False, 'Entry_authority': False, 'economic_edge_proven': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': result, 'test_data_used': False}
        base.publish_json(root, 'TERMINAL.json', terminal)
        return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1,
            'plan': binding, 'claim': claim, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.plan_json, args.plan_sha256, preflight=args.preflight), allow_nan=False))


if __name__ == '__main__':
    main()
