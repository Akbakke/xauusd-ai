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
    if plan.get('kind') == H4_STABILITY_KIND:
        return validate_h4_stability_plan(plan)
    if plan.get('kind') == H4_FIT_TARGET_ALIGNMENT_KIND:
        return validate_h4_fit_target_alignment_plan(plan)
    if plan.get('kind') == H4_FIT_MARGIN_KIND:
        return validate_h4_fit_margin_plan(plan)
    if plan.get('kind') == H4_SAVED_KIND:
        return validate_h4_saved_plan(plan)
    if plan.get('kind') == 'act_side_readout':
        return validate_act_side_plan(plan)
    if plan.get('kind') == 'paired_mean_readout':
        return validate_paired_mean_plan(plan)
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
    if plan.get('kind') == H4_FIT_TARGET_ALIGNMENT_KIND:
        validate_h4_fit_target_alignment_metadata(plan, policy, documents)
        rebuilt = build_h4_fit_target_alignment_plan(name=plan['name'], source_owners=plan['source_owners'],
            design=plan['inputs']['design'], source_commit=plan['source_commit'])
        need(plan == rebuilt, 'H4_FIT_ALIGNMENT_CANONICAL_PLAN')
        return plan, binding, policy_ref, documents, guard
    if plan.get('kind') == H4_FIT_MARGIN_KIND:
        validate_h4_fit_margin_metadata(plan, policy, documents)
        rebuilt = build_h4_fit_margin_plan(name=plan['name'], source_owners=plan['source_owners'], design=plan['inputs']['design'], source_commit=plan['source_commit'])
        need(plan == rebuilt, 'H4_FIT_MARGIN_CANONICAL_PLAN')
        return plan, binding, policy_ref, documents, guard
    if plan.get('kind') == H4_SAVED_KIND:
        validate_h4_saved_metadata(plan, policy, documents)
        rebuilt = build_h4_saved_plan(name=plan['name'], source_owners=plan['source_owners'], source_commit=plan['source_commit'])
        need(plan == rebuilt, 'H4_SAVED_CANONICAL_PLAN')
        return plan, binding, policy_ref, documents, guard
    if plan.get('kind') == H4_STABILITY_KIND:
        validate_h4_stability_metadata(plan,policy,documents)
        rebuilt = build_h4_stability_plan(name=plan['name'],source_owners=plan['source_owners'],
            design=plan['inputs']['design'],source_commit=plan['source_commit'])
        need(plan == rebuilt,'H4_STABILITY_CANONICAL_PLAN')
        return plan,binding,policy_ref,documents,guard
    validate_parents(plan, policy, documents)
    for payload_name, value in plan['payloads'].items():
        metadata = documents[value['metadata_key']]
        need(at(metadata, value['arrays_path']) == plan['inputs'][value['input_key']], 'PAYLOAD_METADATA')
        if plan.get('kind') == 'act_side_readout' and payload_name == 'survival':
            need(survival_header_inventory(plan['inputs'][value['input_key']], plan['limits']['max_rows']) == plan['survival_headers'], 'SURVIVAL_HEADER_BOOKEND')
        elif plan.get('kind') == 'paired_mean_readout' and payload_name == 'primary':
            headers = primary_header_inventory(plan['inputs'][value['input_key']], plan['limits']['max_rows'], documents['geometry_result'])
            need(headers == plan['primary_headers'], 'PRIMARY_HEADER_BOOKEND')
        else:
            need(type(at(metadata, value['headers_path'])) is dict, 'PAYLOAD_METADATA')
    if plan.get('kind') == 'act_side_readout':
        validate_act_side_metadata(plan, documents)
        rebuilt = build_act_side_plan(name=plan['name'], source_owners=plan['source_owners'], source_commit=plan['source_commit'])
        need(plan == rebuilt, 'ACT_CANONICAL_PLAN')
    if plan.get('kind') == 'paired_mean_readout':
        validate_paired_mean_metadata(plan, documents)
        rebuilt = build_paired_mean_plan(name=plan['name'], source_owners=plan['source_owners'], source_commit=plan['source_commit'])
        need(plan == rebuilt, 'PAIRED_CANONICAL_PLAN')
    return plan, binding, policy_ref, documents, guard


def load_packets(plan, documents):
    if plan.get('kind') == H4_FIT_TARGET_ALIGNMENT_KIND:
        return load_h4_fit_target_alignment_packets(plan, documents)
    if plan.get('kind') == H4_FIT_MARGIN_KIND:
        return load_h4_fit_margin_packets(plan, documents)
    if plan.get('kind') == H4_SAVED_KIND:
        return load_h4_saved_packets(plan, documents)
    packets = {}
    for name, spec in plan['payloads'].items():
        survival_packet = plan.get('kind') == 'act_side_readout' and name == 'survival'
        primary_packet = plan.get('kind') == 'paired_mean_readout' and name == 'primary'
        headers = plan['survival_headers'] if survival_packet else (plan['primary_headers'] if primary_packet else at(documents[spec['metadata_key']], spec['headers_path']))
        with np.load(plan['inputs'][spec['input_key']]['path'], allow_pickle=False) as archive:
            need(set(archive.files) == set(headers), 'ARRAY_NAMES:' + name)
            packet = {k: archive[k] for k in (SURVIVAL_CONSUMED if survival_packet else (PRIMARY_CONSUMED if primary_packet else archive.files))}
        for key, value in packet.items():
            header = headers[key]
            need(not value.dtype.hasobject and list(value.shape) == header['shape']
                 and value.dtype.str == header['dtype']
                 and (survival_packet or base.digest(value) == header['sha256']), 'ARRAY_BYTES:' + name + ':' + key)
            if 'descr' in header:
                need(json.loads(json.dumps(value.dtype.descr)) == header['descr'], 'ARRAY_DTYPE:' + key)
        packets[name] = packet
    return packets


def report(plan, documents, packets):
    if plan.get('kind') == H4_STABILITY_KIND:
        return report_h4_stability(plan,documents,packets)
    if plan.get('kind') == H4_FIT_TARGET_ALIGNMENT_KIND:
        return report_h4_fit_target_alignment(plan, documents, packets)
    if plan.get('kind') == H4_FIT_MARGIN_KIND:
        return report_h4_fit_margin(plan, documents, packets)
    if plan.get('kind') == H4_SAVED_KIND:
        return report_h4_saved(plan, documents, packets)
    if plan.get('kind') == 'act_side_readout':
        return report_act_side(plan, documents, packets)
    if plan.get('kind') == 'paired_mean_readout':
        return report_paired_mean(plan, documents, packets)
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
    header = base.read({'path':str(path),'sha256':sha256})
    execution = _h4_stability_execution_proof() if header.get('kind') == H4_STABILITY_KIND else require_capped_cpu_research_producer_execution()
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



ACT_MODEL_NAMES = ('native_full_direction', *MODEL_NAMES)
ACT_PARENT_NAMES = (*PARENT_NAMES, 'template', 'native', 'survival')
ACT_PAYLOAD_KEYS = (*PAYLOAD_KEYS, 'prediction_native_full_direction', 'survival')
ACT_EDGES = [i / 20 for i in range(21)]
ACT_QUANTILES = [0., .5, .9, .95, .99, 1.]
SURVIVAL_PROCESSES = ['marginal_UP', 'marginal_DOWN', 'competing_ACT', 'competing_UP', 'competing_DOWN']
SURVIVAL_TIMEFRAMES = ['M5', 'M15', 'H1', 'H4', 'D1']
SURVIVAL_CONSUMED = ('issue_ns', 'source_rows', 'end_CDF', 'prediction_valid')


def survival_header_inventory(binding, rows):
    """Authenticated ZIP/NPY metadata only; existing SURVIVAL schema."""
    expected = {'issue_ns': ([rows], '<i8'), 'source_rows': ([rows], '<i8'),
        'end_CDF': ([rows, 5, 4, 5], '<f8'), 'prediction_valid': ([rows, 5, 4, 5], '|b1'),
        'first_hit_time_quantile_upper_lead': ([rows, 5, 4, 5, 4], '<i2'),
        'time_quantile_reached': ([rows, 5, 4, 5, 4], '|b1')}
    return _npz_header_inventory(binding, expected, 'SURVIVAL')


def _npz_header_inventory(binding, expected, prefix):
    import zipfile
    from numpy.lib import format as fmt
    need(base.ref(binding['path']) == binding, prefix + '_ARCHIVE_SHA')
    inventory = {}
    with zipfile.ZipFile(binding['path']) as archive:
        members = archive.infolist()
        need(len(members) == len(expected) and {v.filename for v in members} == {k + '.npy' for k in expected}, prefix + '_MEMBERS')
        for member in members:
            key = member.filename[:-4]
            need(not member.is_dir() and not member.flag_bits & 1
                and member.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), prefix + '_MEMBER_ENCODING')
            with archive.open(member) as stream:
                stream.MIN_READ_SIZE = 1  # Avoid ZipExtFile prefetch of array bodies.
                version = fmt.read_magic(stream)
                need(version in ((1, 0), (2, 0)), prefix + '_NPY_VERSION')
                shape, fortran, dtype = (fmt.read_array_header_1_0(stream) if version == (1, 0)
                    else fmt.read_array_header_2_0(stream))
                header_bytes = stream.tell()
            wanted_shape, wanted_dtype = expected[key]
            need(not dtype.hasobject and list(shape) == wanted_shape and dtype.str == wanted_dtype
                and fortran is False, prefix + '_NPY_HEADER:' + key)
            payload_bytes = int(np.prod(shape)) * dtype.itemsize
            need(member.file_size == header_bytes + payload_bytes, prefix + '_NPY_SIZE:' + key)
            inventory[key] = {'shape': list(shape), 'dtype': dtype.str, 'fortran_order': False,
                'member': member.filename, 'NPY_version': list(version), 'header_bytes': header_bytes,
                'payload_bytes': payload_bytes, 'uncompressed_bytes': member.file_size,
                'compressed_bytes': member.compress_size, 'CRC32': member.CRC, 'compression': member.compress_type}
    return inventory


def _act_parent(policy, stage):
    gate = policy[stage]
    refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    refs.update({'FINAL_' + k: gate['FINAL_backup'][k] for k in ('receipt', 'manifest')})
    return refs, gate['SOURCE_backup']


def build_act_side_plan(*, name, source_owners, source_commit=None):
    import copy
    need(type(name) is str and re.fullmatch(r'DIRECTION_ACT_SIDE_READOUT_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'ACT_PLAN_NAME')
    head = base.git('rev-parse', 'HEAD'); need(source_commit is None or source_commit == head, 'ACT_SOURCE_COMMIT')
    policy = json.loads(base.POLICY.read_text())
    template_ref = policy['direction_path_readout_20261203_002']['plan']; template = base.read(template_ref)
    validate_plan(template); plan = copy.deepcopy(template)
    plan.update(kind='act_side_readout', name=name, stage=name.lower(), source_commit=head, source_owners=source_owners,
        hypothesis='Does fixed native SIDE improve H1 MFE and conservative preMFE-MAE versus all five frozen controls and same-issue naive directions within all20 predeclared .05-wide published ACT bins plus unavailable? Output-only; no fit, winner, threshold selection or probability multiplication.',
        output_root=str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name))
    for role, stage in (('template', 'direction_path_readout_20261203_002'),
            ('native', 'native_full_direction_cuda_sci_20261203_002'),
            ('survival', 'native_m5_price_path_research_20261202_001_ext_f1_survival_tcn_scientific_001')):
        refs, source = _act_parent(policy, stage)
        keys = {k: role + '_' + k for k in refs}; plan['parents'][role] = keys
        plan['inputs'].update({keys[k]: value for k, value in refs.items()})
        plan['inputs'].update({role + '_SOURCE_' + k: value for k, value in source.items()})
    native = base.read(plan['inputs']['native_result']); survival = base.read(plan['inputs']['survival_result'])
    need(template_ref == plan['inputs']['template_plan'], 'ACT_TEMPLATE_IDENTITY')
    diagnostic = policy['current_work'][WORK_KEY]['next_diagnostic']
    need(diagnostic['cached_ACT_scientific_result'] == plan['inputs']['survival_result']
        and diagnostic['cached_ACT_SCORE_arrays'] == survival['SCORE_predictions']['arrays'], 'ACT_POLICY_PINNED_SURVIVAL')
    plan['inputs']['native_diagnostics'] = native['diagnostics']
    historical = base.read(native['diagnostics'])['models']; rows = plan['limits']['max_rows']
    need(set(historical) == set(ACT_MODEL_NAMES) and all(
        value['all_issue_sign_counts']['prediction_unavailable'] == value['all_issue_sign_counts']['tie_unresolved'] == 0
        and value['all_issue_sign_counts']['UP'] + value['all_issue_sign_counts']['DOWN'] == rows
        for value in historical.values()), 'ACT_HISTORICAL_COMMON_ISSUED_MASK')
    plan['shared_issued_mask_expected'] = {'rows': rows, 'sha256': base.digest(np.ones(rows, np.bool_)),
        'source_diagnostic': native['diagnostics'], 'scope': 'all six historical models valid/non-tie on every issue; decoded exact-mask verification still required'}
    plan['inputs']['native_arrays'] = native['SCORE_predictions']['arrays']
    plan['model_results']['native_full_direction'] = 'native_result'
    plan['payloads']['prediction_native_full_direction'] = {'input_key': 'native_arrays', 'metadata_key': 'native_result',
        'arrays_path': ['SCORE_predictions', 'arrays'], 'headers_path': ['SCORE_predictions', 'array_headers']}
    plan['inputs']['survival_arrays'] = survival['SCORE_predictions']['arrays']
    plan['payloads']['survival'] = {'input_key': 'survival_arrays', 'metadata_key': 'survival_result',
        'arrays_path': ['SCORE_predictions', 'arrays'], 'headers_path': None}
    plan['survival_headers'] = survival_header_inventory(plan['inputs']['survival_arrays'], plan['limits']['max_rows'])
    plan['act_definition'] = {'timeframe': 'H1', 'size_level': 'q90', 'canonical_process': 'competing_ACT',
        'CDF_index': [2, 3, 2], 'competing_cause_indices': [3, 4], 'time_interval': 'fixed source horizon endpoint; no future ledger or target mask',
        'probability_math': 'published CIF_any=1-S; competing_UP+competing_DOWN consistency audit only',
        'bin_edges': ACT_EDGES, 'bin_convention': 'left_closed_right_open_except_final_includes_1',
        'unavailable_stratum': 'ACT_unavailable', 'path_summary_quantiles': ACT_QUANTILES,
        'ACT_SIDE_probability_multiplication': False,
        'consistency_bound': {'arithmetic': 'IEEE754_float64_round_to_nearest', 'source_operations_bound': 'gamma_(5L+4)',
            'L': 12, 'n': 64, 'unit_roundoff': float(np.finfo(np.float64).eps / 2),
            'absolute_tolerance': float((64 * (np.finfo(np.float64).eps / 2)) / (1 - 64 * (np.finfo(np.float64).eps / 2)))}}
    plan['decode_budget'] = {'NPZ_archives': len(ACT_PAYLOAD_KEYS), 'SURVIVAL_arrays_consumed': list(SURVIVAL_CONSUMED),
        'SURVIVAL_consumed_bytes': sum(plan['survival_headers'][k]['payload_bytes'] for k in SURVIVAL_CONSUMED),
        'SURVIVAL_all_member_bytes': sum(v['payload_bytes'] for v in plan['survival_headers'].values()),
        'probability_bins': 20, 'unavailable_strata': 1, 'SIDE_models': len(ACT_MODEL_NAMES)}
    documents = {k: base.read(v) for k, v in plan['inputs'].items() if Path(v['path']).suffix == '.json'}
    validate_act_side_plan(plan); validate_parents(plan, policy, documents)
    validate_act_side_metadata(plan, documents)
    return plan


def validate_act_side_plan(plan):
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == 'act_side_readout'
        and re.fullmatch(r'DIRECTION_ACT_SIDE_READOUT_[0-9]{8}_(?!000)[0-9]{3}', plan['name']) is not None
        and plan['stage'] == plan['name'].lower(), 'ACT_PLAN_IDENTITY')
    root = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / plan['name']
    need(plan['output_root'] == str(root) and root.resolve() == root, 'ACT_CANONICAL_OUTPUT')
    need(plan['execution'] == EXECUTION and type(plan['max_invocations']) is int and plan['max_invocations'] == 1, 'ACT_BOUNDED_EXECUTION')
    need(all(type(plan[k]) is int and plan[k] == 0 for k in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers'))
        and all(plan[k] is False for k in ('training_authorized', 'TEST_read_allowed', 'M1_used', 'GC_used',
            'Entry_Exit_broker_orders_spending_promotion_authority')), 'ACT_ZERO_AUTHORITY')
    need({SELF_PATH, SELF_TEST, 'gx1/audit/native_ta_feature_evidence_v1.py'} <= set(plan['source_owners']), 'ACT_SOURCE_SCOPE')
    need(set(plan['parents']) == set(ACT_PARENT_NAMES) and all(set(v) == set(PARENT_KEYS)
        and all(k in plan['inputs'] for k in v.values()) for v in plan['parents'].values()), 'ACT_PARENTS')
    need(set(plan['documents']) == set(DOCUMENT_KEYS) and all(k in plan['inputs'] for k in plan['documents'].values()), 'ACT_DOCUMENTS')
    need(set(plan['model_results']) == set(ACT_MODEL_NAMES)
        and all(plan['model_results'][k] == plan['parents'][k if k != 'native_full_direction' else 'native']['result'] for k in ACT_MODEL_NAMES), 'ACT_MODEL_RESULTS')
    need(set(plan['payloads']) == set(ACT_PAYLOAD_KEYS), 'ACT_PAYLOAD_ROLES')
    for key, value in plan['payloads'].items():
        need(set(value) == {'input_key', 'metadata_key', 'arrays_path', 'headers_path'}
            and value['input_key'] in plan['inputs'] and value['metadata_key'] in plan['inputs']
            and Path(plan['inputs'][value['input_key']]['path']).suffix == '.npz'
            and (value['headers_path'] is None if key == 'survival' else type(value['headers_path']) is list), 'ACT_PAYLOAD_DESCRIPTOR')
    need(set(plan['limits']) == {'max_rows', 'max_legs'} and all(type(v) is int and v > 0 for v in plan['limits'].values())
        and plan['limits']['max_rows'] == 70881, 'ACT_LIMITS')
    definition = plan['act_definition']
    need(definition['CDF_index'] == [2, 3, 2] and definition['competing_cause_indices'] == [3, 4]
        and definition['canonical_process'] == 'competing_ACT' and definition['timeframe'] == 'H1' and definition['size_level'] == 'q90'
        and definition['bin_edges'] == ACT_EDGES and definition['path_summary_quantiles'] == ACT_QUANTILES
        and definition['bin_convention'] == 'left_closed_right_open_except_final_includes_1'
        and definition['ACT_SIDE_probability_multiplication'] is False, 'ACT_FIXED_DEFINITION')


def validate_act_side_metadata(plan, documents):
    _validate_original_sources(plan, documents, ('template', 'native', 'survival'))
    target = documents[plan['documents']['target_certificate']]; event = documents[plan['documents']['event_certificate']]
    survivor = documents['survival_result']; metadata = survivor['SCORE_predictions']['metadata']; identity = metadata['identity']
    population = identity['base_population_view_identity']['populations']['score']
    need(survivor['complete'] is True and survivor['kind'] == identity['kind'] == 'survival_tcn' and identity['fold_id'] == 'F1'
        and metadata['schema_version'] == 'gx1_native_m5_price_path_survival_study_v1_SCORE_predictions'
        and identity == survivor['identity'] and metadata['timeframes'] == SURVIVAL_TIMEFRAMES
        and metadata['size_level_names'] == ['q25', 'q50', 'q75', 'q90'] and metadata['processes'] == SURVIVAL_PROCESSES
        and metadata['wall_lead_slots'] == [1, 3, 12, 48, 288]
        and metadata['conditional_on_hit_renormalization'] is False and metadata['full_lead_tensor_saved'] is False
        and metadata['prediction_validity'] == 'finite own-FIT head support; independent of later target availability', 'ACT_SURVIVAL_PROVENANCE')
    need(population['rows'] == target['rows'] == plan['limits']['max_rows']
        and population['issue_ns_sha256'] == target['issue_ns_sha256'] and population['source_rows_sha256'] == target['source_rows_sha256']
        and population['upper_ns'] == target['upper_ns'] and identity['levels'] == target['levels'] == event['levels']
        and identity['base_population_view_identity']['inputs']['score_population_certificate'] == plan['inputs'][plan['documents']['event_certificate']], 'ACT_COMMON_POPULATION')
    for key in ACT_MODEL_NAMES:
        outer = documents[plan['model_results'][key]]['SCORE_predictions']; meta = outer['metadata'] if key == 'lightgbm_side' else outer
        headers = meta['array_headers']
        need(headers['issue_ns']['shape'] == [target['rows']] and headers['issue_ns']['sha256'] == target['issue_ns_sha256']
            and headers['source_rows']['sha256'] == target['source_rows_sha256']
            and headers['conditional_side_logits']['shape'] == [target['rows'], 1]
            and headers['conditional_side_logits']['dtype'] == ('<f4' if key == 'native_full_direction' else '<f8')
            and headers['conditional_side_prediction_valid']['shape'] == [target['rows'], 1]
            and meta['task_contract'] == target['task_contract'] and meta['model_schema'] == target['model_schema']
            and meta['FIT_CLASS_PRIOR' if key == 'lightgbm_side' else 'fit_class_prior'] == target['fit_class_prior'], 'ACT_SIDE_METADATA:' + key)


def act_strata(plan, documents, survival_packet):
    target = documents[plan['documents']['target_certificate']]
    need(base.digest(survival_packet['issue_ns']) == target['issue_ns_sha256']
        and base.digest(survival_packet['source_rows']) == target['source_rows_sha256'], 'ACT_DECODED_CLOCK')
    cdf, known = survival_packet['end_CDF'], survival_packet['prediction_valid']
    probability = cdf[:, 2, 3, 2]; valid = known[:, 2, 3, 2]
    need(np.isfinite(probability[valid]).all() and np.all((probability[valid] >= 0) & (probability[valid] <= 1)), 'ACT_PROBABILITY_DOMAIN')
    audit = valid & known[:, 2, 3, 3] & known[:, 2, 3, 4]
    up, down = cdf[:, 2, 3, 3], cdf[:, 2, 3, 4]
    need(np.isfinite(up[audit]).all() and np.isfinite(down[audit]).all()
        and np.all((up[audit] >= 0) & (up[audit] <= 1)) and np.all((down[audit] >= 0) & (down[audit] <= 1)), 'ACT_CAUSE_DOMAIN')
    residual = np.abs(probability[audit] - (up[audit] + down[audit]))
    tolerance = plan['act_definition']['consistency_bound']['absolute_tolerance']
    need(not len(residual) or bool(np.all(residual <= tolerance)), 'ACT_SOURCE_ARITHMETIC_IDENTITY')
    strata, bins = {}, []
    for i, (lower, upper) in enumerate(zip(ACT_EDGES, ACT_EDGES[1:])):
        label = f'ACT_{i:02d}_[{lower:.2f},{upper:.2f}' + (']' if i == 19 else ')')
        mask = valid & (probability >= lower) & ((probability <= upper) if i == 19 else (probability < upper))
        strata[label] = mask; bins.append({'name': label, 'lower': lower, 'upper': upper, 'upper_inclusive': i == 19, 'issues': int(mask.sum())})
    strata['ACT_unavailable'] = ~valid
    need(np.all(np.sum(np.stack(list(strata.values())), axis=0) == 1), 'ACT_ALL_ISSUE_PARTITION')
    provenance = {'schema_version': SCHEMA + '_published_ACT_strata', 'source_result': plan['inputs']['survival_result'],
        'source_arrays': plan['inputs']['survival_arrays'], 'definition': plan['act_definition'], 'bins': bins,
        'full_issues': len(valid), 'ACT_valid_issues': int(valid.sum()), 'ACT_unavailable_issues': int((~valid).sum()),
        'consistency_issues_all_three_valid': int(audit.sum()), 'ACT_valid_cause_unavailable': int((valid & ~audit).sum()),
        'max_abs_ACT_minus_competing_UP_DOWN': float(residual.max()) if len(residual) else None,
        'probability_clipping_or_renormalization': False, 'ACT_SIDE_probability_multiplication': False,
        'scope': 'fixed issue-clock published ACT probability only; no future outcome/episode selection or probability multiplication'}
    return strata, provenance


def report_act_side(plan, documents, packets):
    strata, provenance = act_strata(plan, documents, packets['survival'])
    output, shared = _six_side_causal_report(plan, documents, packets, strata, provenance)
    torch_module = sys.modules.get('torch')
    cuda_initialized = bool(torch_module.cuda.is_initialized()) if torch_module is not None else False
    need(not cuda_initialized, 'ACT_NO_CUDA_CONTEXT')
    return {**output, 'kind': 'act_side_readout', 'ACT_strata': provenance,
        'shared_issued_mask': {'rows': int(shared.sum()), 'sha256': base.digest(shared), 'identical_across_all_six_models': True},
        'SURVIVAL_observed_array_headers': {k: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': base.digest(a)} for k, a in packets['survival'].items()},
        'SURVIVAL_digest_scope': 'current admitted readout observations; original whole archive SHA authenticates historical bytes',
        'SURVIVAL_timing_payloads_decoded': False, 'model_constructions': 0, 'optimizer_constructions': 0,
        'backward_calls': 0, 'raw_feature_gathers': 0, 'CUDA_initialized': cuda_initialized}


def _validate_original_sources(plan, documents, roles):
    policy = json.loads(base.POLICY.read_text())
    for role in roles:
        refs = {k: plan['inputs'][role + '_SOURCE_' + k] for k in ('receipt', 'manifest')}
        parent = documents[plan['parents'][role]['plan']]; gate = policy[parent['stage']]
        receipt, manifest = (documents[role + '_SOURCE_' + k] for k in ('receipt', 'manifest'))
        binding = plan['inputs'][plan['parents'][role]['plan']]
        need(gate.get('SOURCE_backup_verified') is True and gate['SOURCE_backup'] == refs
            and receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == binding
            and receipt['manifest_sha256'] == refs['manifest']['sha256']
            and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
            and type(receipt['members_verified']) is int and receipt['members_verified'] == len(manifest['files'])
            and (binding['path'], binding['sha256']) in {(v['path'], v['sha256']) for v in manifest['files']}, 'ACT_ORIGINAL_SOURCE:' + role)


def _six_side_causal_report(plan, documents, packets, strata, provenance):
    from gx1.audit.native_ta_feature_evidence_v1 import review_conditional_direction_outputs
    docs = {k: documents[v] for k, v in plan['documents'].items()}
    results = {k: documents[v] for k, v in plan['model_results'].items()}; episode = docs['episode_result']['context']
    context = {'contract': episode['episode_contract'], 'identity': episode['episode_identity'],
        'legs': packets['episode_context']['legs'], 'legs_sha256': episode['legs_sha256']}
    fit = {key: {'curves': results[key]['curves']} if 'curves' in results[key] else {'whole_FIT_metrics': results[key]['whole_FIT_metrics']} for key in MODEL_NAMES}
    fit['native_full_direction'] = {'source_result': plan['inputs']['native_result'], 'passes': {
        name: {k: value[k] for k in ('rows', 'known_SIDE_rows', 'unknown_SIDE_rows', 'metrics', 'elapsed_seconds')}
        for name, value in results['native_full_direction']['FIT_scores'].items()}}
    shared = None
    for key in ACT_MODEL_NAMES:
        packet = packets['prediction_' + key]
        issued = packet['conditional_side_prediction_valid'][:, 0] & (packet['conditional_side_logits'][:, 0] != 0)
        need(shared is None or np.array_equal(shared, issued), 'ACT_IDENTICAL_ISSUED_MASK:' + key)
        if shared is None: shared = issued
    need(int(shared.sum()) == plan['shared_issued_mask_expected']['rows']
        and base.digest(shared) == plan['shared_issued_mask_expected']['sha256'], 'ACT_EXPECTED_ISSUED_MASK')
    output = review_conditional_direction_outputs(targets=packets['targets'], target_certificate=docs['target_certificate'],
        task_contract=docs['task_contract'], fit_prior=docs['fit_prior'],
        predictions={k: packets['prediction_' + k] for k in ACT_MODEL_NAMES},
        prediction_metadata={k: value['SCORE_predictions'] for k, value in results.items()}, fit_aggregates=fit,
        events=packets['events'], event_certificate=docs['event_certificate'], episode_context=context, **plan['limits'],
        model_names=ACT_MODEL_NAMES, path_summary_quantiles=ACT_QUANTILES,
        causal_strata=strata, causal_strata_metadata=provenance, h1_path_by_causal_strata=True)
    return output, shared


PRIMARY_CONSUMED = ('issue_ns', 'source_rows', 'regression', 'regression_prediction_valid')
PAIRED_PARENT_NAMES = (*PARENT_NAMES, 'template', 'native', 'primary', 'geometry')
PAIRED_PAYLOAD_KEYS = (*PAYLOAD_KEYS, 'prediction_native_full_direction', 'primary')
PAIRED_STRATA = ('preference_UP', 'preference_DOWN', 'valid_unresolved_tie_or_disagreement', 'primary_unavailable')
PAIRED_NAMES = ['mfe.H1.UP.ATR', 'pre_mfe_mae_lower.H1.UP.ATR', 'pre_mfe_mae_upper.H1.UP.ATR',
    'mfe.H1.DOWN.ATR', 'pre_mfe_mae_lower.H1.DOWN.ATR', 'pre_mfe_mae_upper.H1.DOWN.ATR']


def primary_header_inventory(binding, rows, geometry_result):
    expected = {'issue_ns': ([rows], '<i8'), 'source_rows': ([rows], '<i8'),
        'regression': ([rows, 35], '<f8'), 'regression_prediction_valid': ([rows, 35], '|b1'),
        'event_logits': ([rows, 40], '<f8'), 'event_prediction_valid': ([rows, 40], '|b1')}
    headers = _npz_header_inventory(binding, expected, 'PRIMARY')
    original = geometry_result['input_array_SHA']['predictions']
    need(set(original) == set(expected), 'PRIMARY_ORIGINAL_ARRAY_DIGESTS')
    for key in headers:
        digest = original[key]
        need(type(digest) is str and re.fullmatch('[0-9a-f]{64}', digest) is not None, 'PRIMARY_ORIGINAL_ARRAY_SHA')
        headers[key]['sha256'] = digest
    return headers


def authenticated_primary_fit_reference(primary_result, fit_certificate, provenance):
    """Reconstruct the original published stats hash; read no FIT array values."""
    import hashlib
    metadata = primary_result['SCORE_predictions']['metadata']; status = metadata['head_status']; identity = metadata['identity']
    regression, events = status['regression'], status['event']; n = fit_certificate['rows']
    need(n == identity['populations']['fit']['rows'] == 70579 and fit_certificate['population_role'] == 'FIT'
        and fit_certificate['upper_ns'] == identity['populations']['fit']['upper_ns']
        and all(v['status'] == 'SUPPORTED' and v['FIT_known'] + v['FIT_unknown'] == n for v in regression + events)
        and [v['name'] for v in regression] == metadata['regression_names']
        and [v['name'] for v in events] == metadata['event_names']
        and len(regression) == 35 and len(events) == 40 and metadata['regression_names'][15:21] == PAIRED_NAMES, 'PAIRED_ORIGINAL_SUPPORTED_FIT')
    active = {'regression': list(range(len(regression))), 'event': list(range(len(events)))}
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    need(digest({'status': status, 'active': active, 'no_fitted_prior_for_unsupported': True}) == identity['head_profile_sha256'], 'PAIRED_ORIGINAL_HEAD_PROFILE')
    axis = {'issue_ns_sha256': fit_certificate['issue_ns_sha256'],
        'train_rows_sha256': base.digest(np.arange(n, dtype=np.int64)),
        **{key + '_sha256': fit_certificate['array_headers'][key]['sha256'] for key in
            ('regression', 'regression_mask', 'regression_available_ns', 'event', 'event_mask', 'event_available_ns')}}
    original = {'schema_version': 'gx1_native_m5_price_path_research_v1_fit_stats',
        'target_contract_sha256': fit_certificate['target_contract_sha256'], 'cutoff_ns': fit_certificate['upper_ns'], 'rows': n,
        'identity': axis, 'regression_names': metadata['regression_names'], 'event_names': metadata['event_names'],
        'regression_mean': [v['FIT_mean'] for v in regression], 'regression_RMS': [v['FIT_RMS'] for v in regression],
        'regression_counts': [v['FIT_known'] for v in regression],
        'event_positive_probability': [v['empirical_FIT_positive_probability'] for v in events],
        'event_counts': [[v['FIT_negative'], v['FIT_positive']] for v in events]}
    need(digest(original) == identity['fit_stats_sha256'], 'PAIRED_EXACT_ORIGINAL_FIT_STATS_SHA')
    need(all(np.isfinite(v['FIT_mean']) and np.isfinite(v['FIT_RMS']) and v['FIT_RMS'] > 0 for v in regression), 'PAIRED_FINITE_ORIGINAL_MEAN_RMS')
    return {'means': {v['name']: v['FIT_mean'] for v in regression if v['name'] in PAIRED_NAMES},
        'fit_stats_sha256': identity['fit_stats_sha256'], 'provenance': {**provenance,
            'full_original_stats_digest_reconstructed': True, 'FIT_rows': n, 'FIT_payloads_read': 0,
            'H1_RMS': {v['name']: v['FIT_RMS'] for v in regression if v['name'] in PAIRED_NAMES},
            'H1_known_counts': {v['name']: v['FIT_known'] for v in regression if v['name'] in PAIRED_NAMES}}}


def build_paired_mean_plan(*, name, source_owners, source_commit=None):
    import copy
    need(type(name) is str and re.fullmatch(r'DIRECTION_PAIRED_MEAN_READOUT_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'PAIRED_PLAN_NAME')
    head = base.git('rev-parse', 'HEAD'); need(source_commit is None or source_commit == head, 'PAIRED_SOURCE_COMMIT')
    policy = json.loads(base.POLICY.read_text()); question = policy['current_work'][WORK_KEY]['next_question']
    template = base.read(policy['direction_path_readout_20261203_002']['plan']); validate_plan(template); plan = copy.deepcopy(template)
    primary = base.read(question['primary_result']); geometry = base.read(question['prior_geometry_result'])
    geometry_plan = base.read(geometry['plan'])
    plan.update(kind='paired_mean_readout', name=name, stage=name.lower(), source_commit=head, source_owners=source_owners,
        output_root=str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        hypothesis='Do frozen paired H1 MFE/preMAE means contain relative UP/DOWN information beyond their shared size component? Output-only original-coordinate errors and four forecast-only cohorts; no synthetic logits, utility weight, threshold, fit or winner.')
    for role, stage in (('template', 'direction_path_readout_20261203_002'), ('native', 'native_full_direction_cuda_sci_20261203_002'),
            ('primary', primary['stage']), ('geometry', geometry_plan['stage'])):
        refs, source = _act_parent(policy, stage); keys = {k: role + '_' + k for k in refs}
        plan['parents'][role] = keys; plan['inputs'].update({keys[k]: value for k, value in refs.items()})
        plan['inputs'].update({role + '_SOURCE_' + k: value for k, value in source.items()})
    need(plan['inputs']['primary_result'] == question['primary_result'] and plan['inputs']['geometry_result'] == question['prior_geometry_result'], 'PAIRED_POLICY_PARENTS')
    native = base.read(plan['inputs']['native_result']); primary_plan = base.read(plan['inputs']['primary_plan'])
    plan['inputs'].update(native_arrays=native['SCORE_predictions']['arrays'], native_diagnostics=native['diagnostics'],
        primary_arrays=primary['SCORE_predictions']['arrays'], primary_fit_certificate=primary['identity']['inputs']['fit_population_certificate'],
        primary_model_schema=geometry_plan['inputs']['model_schema'])
    need(plan['inputs']['primary_arrays'] == question['cached_primary_SCORE_arrays'] == geometry_plan['inputs']['predictions']
        and plan['inputs']['primary_result'] == geometry_plan['inputs']['scientific_result'], 'PAIRED_EXACT_FROZEN_ARCHIVE')
    plan['model_results']['native_full_direction'] = 'native_result'
    plan['payloads']['prediction_native_full_direction'] = {'input_key': 'native_arrays', 'metadata_key': 'native_result',
        'arrays_path': ['SCORE_predictions', 'arrays'], 'headers_path': ['SCORE_predictions', 'array_headers']}
    plan['payloads']['primary'] = {'input_key': 'primary_arrays', 'metadata_key': 'geometry_plan', 'arrays_path': ['inputs', 'predictions'], 'headers_path': None}
    plan['primary_headers'] = primary_header_inventory(plan['inputs']['primary_arrays'], plan['limits']['max_rows'], geometry)
    plan['fit_reference'] = authenticated_primary_fit_reference(primary, base.read(plan['inputs']['primary_fit_certificate']),
        {'primary_result': plan['inputs']['primary_result'], 'FIT_certificate': plan['inputs']['primary_fit_certificate'], 'original_identity': primary['identity']['identity_sha256']})
    historical = base.read(native['diagnostics'])['models']; rows = plan['limits']['max_rows']
    need(set(historical) == set(ACT_MODEL_NAMES) and all(v['all_issue_sign_counts']['prediction_unavailable'] == v['all_issue_sign_counts']['tie_unresolved'] == 0
        and v['all_issue_sign_counts']['UP'] + v['all_issue_sign_counts']['DOWN'] == rows for v in historical.values()), 'PAIRED_HISTORICAL_COMMON_MASK')
    plan['shared_issued_mask_expected'] = {'rows': rows, 'sha256': base.digest(np.ones(rows, bool)), 'source_diagnostic': native['diagnostics']}
    plan['paired_definition'] = {'timeframe': 'H1', 'columns': list(range(15, 21)), 'names': PAIRED_NAMES,
        'units': 'issue_causal_H1_ATR_after_original_TRAIN_RMS_export', 'causal_cohorts': list(PAIRED_STRATA),
        'path_summary_quantiles': ACT_QUANTILES, 'synthetic_conditional_logits': False, 'scalar_utility_or_operating_threshold': False,
        'chosen_path': {'preference_UP': 'always_UP_same_issues', 'preference_DOWN': 'always_DOWN_same_issues'},
        'no_pooled_quantile_or_groupmean_recombination': True}
    plan['units_source_owners'] = {key: primary_plan['source_owners'][key] for key in
        ('gx1/models/native_m5_price_path_research_v1.py', 'gx1/audit/native_m5_price_path_model_study_v1.py', 'gx1/audit/native_m5_price_path_dataset_v1.py')}
    plan['decode_budget'] = {'NPZ_archives': len(PAIRED_PAYLOAD_KEYS), 'primary_arrays_consumed': list(PRIMARY_CONSUMED),
        'primary_consumed_bytes': sum(plan['primary_headers'][k]['payload_bytes'] for k in PRIMARY_CONSUMED),
        'primary_all_member_bytes': sum(v['payload_bytes'] for v in plan['primary_headers'].values()), 'SIDE_models': 6, 'causal_cohorts': 4}
    documents = {k: base.read(v) for k, v in plan['inputs'].items() if Path(v['path']).suffix == '.json'}
    validate_paired_mean_plan(plan); validate_parents(plan, policy, documents); validate_paired_mean_metadata(plan, documents)
    return plan


def validate_paired_mean_plan(plan):
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == 'paired_mean_readout'
        and re.fullmatch(r'DIRECTION_PAIRED_MEAN_READOUT_[0-9]{8}_(?!000)[0-9]{3}', plan['name']) is not None
        and plan['stage'] == plan['name'].lower(), 'PAIRED_PLAN_IDENTITY')
    root = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / plan['name']
    need(plan['output_root'] == str(root) and root.resolve() == root, 'PAIRED_CANONICAL_OUTPUT')
    need(plan['execution'] == EXECUTION and type(plan['max_invocations']) is int and plan['max_invocations'] == 1
        and all(type(plan[k]) is int and plan[k] == 0 for k in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers'))
        and all(plan[k] is False for k in ('training_authorized', 'TEST_read_allowed', 'M1_used', 'GC_used', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'PAIRED_BOUNDED_ZERO_AUTHORITY')
    need({SELF_PATH, SELF_TEST, 'gx1/audit/native_ta_feature_evidence_v1.py', *plan['units_source_owners']} <= set(plan['source_owners']), 'PAIRED_SOURCE_SCOPE')
    need(set(plan['parents']) == set(PAIRED_PARENT_NAMES) and all(set(v) == set(PARENT_KEYS)
        and all(k in plan['inputs'] for k in v.values()) for v in plan['parents'].values()), 'PAIRED_PARENTS')
    need(set(plan['documents']) == set(DOCUMENT_KEYS) and set(plan['model_results']) == set(ACT_MODEL_NAMES)
        and all(plan['model_results'][key] == plan['parents'][key if key != 'native_full_direction' else 'native']['result'] for key in ACT_MODEL_NAMES), 'PAIRED_MODEL_RESULTS')
    need(set(plan['payloads']) == set(PAIRED_PAYLOAD_KEYS) and all(set(v) == {'input_key', 'metadata_key', 'arrays_path', 'headers_path'}
        and v['input_key'] in plan['inputs'] and v['metadata_key'] in plan['inputs'] and Path(plan['inputs'][v['input_key']]['path']).suffix == '.npz'
        and (v['headers_path'] is None if key == 'primary' else type(v['headers_path']) is list) for key, v in plan['payloads'].items()), 'PAIRED_PAYLOADS')
    need(plan['limits'] == {'max_rows': 70881, 'max_legs': 14164} and all(type(v) is int for v in plan['limits'].values()), 'PAIRED_LIMITS')
    d = plan['paired_definition']
    need(d['columns'] == list(range(15, 21)) and d['names'] == PAIRED_NAMES and d['causal_cohorts'] == list(PAIRED_STRATA)
        and d['path_summary_quantiles'] == ACT_QUANTILES and d['synthetic_conditional_logits'] is False
        and d['scalar_utility_or_operating_threshold'] is False and d['no_pooled_quantile_or_groupmean_recombination'] is True
        and d['timeframe'] == 'H1' and d['units'] == 'issue_causal_H1_ATR_after_original_TRAIN_RMS_export'
        and d['chosen_path'] == {'preference_UP': 'always_UP_same_issues', 'preference_DOWN': 'always_DOWN_same_issues'}, 'PAIRED_FIXED_DEFINITION')


def validate_paired_mean_metadata(plan, documents):
    _validate_original_sources(plan, documents, ('template', 'native', 'primary', 'geometry'))
    target = documents[plan['documents']['target_certificate']]; event = documents[plan['documents']['event_certificate']]
    primary, geometry, gp = (documents[k] for k in ('primary_result', 'geometry_result', 'geometry_plan'))
    meta = primary['SCORE_predictions']['metadata']; identity = primary['identity']; population = identity['populations']['score']
    schema = documents['primary_model_schema']; fit = documents['primary_fit_certificate']
    need(primary['complete'] is True and primary['kind'] == 'linear_logistic' and primary['role'] == 'scientific'
        and meta['identity'] == identity and identity['fold_id'] == 'F1'
        and identity['inputs']['score_population_certificate'] == plan['inputs'][plan['documents']['event_certificate']]
        and identity['inputs']['fit_population_certificate'] == plan['inputs']['primary_fit_certificate']
        and identity['target_contract_sha256'] == event['target_contract_sha256'] == schema['contract_sha256']
        and meta['regression_names'] == schema['regression_names'] and meta['regression_names'][15:21] == PAIRED_NAMES
        and identity['populations']['fit']['upper_ns'] == fit['upper_ns'] <= population['lower_ns']
        and population['rows'] == target['rows'] == 70881 and population['issue_ns_sha256'] == target['issue_ns_sha256']
        and population['source_rows_sha256'] == target['source_rows_sha256'] and population['upper_ns'] == target['upper_ns'], 'PAIRED_PRIMARY_PROVENANCE')
    expected_fields = ['mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr'] * 2
    for index, name, field in zip(range(15, 21), PAIRED_NAMES, expected_fields):
        coordinate = schema['regression'][index]
        need(coordinate['name'] == name and coordinate['field'] == field and coordinate['index'] == [2, int(index >= 18)]
            and coordinate['mask'] == 'path_observed&scale_known' and coordinate['unit'] == 'issue_causal_TF_ATR', 'PAIRED_EXACT_TARGET_COORDINATE')
    need(gp['inputs']['predictions'] == primary['SCORE_predictions']['arrays'] == plan['inputs']['primary_arrays']
        and gp['inputs']['scientific_result'] == plan['inputs']['primary_result']
        and gp['inputs']['score_certificate'] == identity['inputs']['score_population_certificate']
        and gp['inputs']['score_targets'] == plan['inputs'][plan['payloads']['events']['input_key']]
        and geometry['descriptor'] == gp['inputs']['descriptor'], 'PAIRED_ORIGINAL_GEOMETRY_BINDING')
    need(all(geometry['input_array_SHA']['targets'][key] == event['array_headers'][key]['sha256']
        for key in geometry['input_array_SHA']['targets']), 'PAIRED_ORIGINAL_TARGET_DIGESTS')
    checks = geometry['report']['mean_geometry']['H1']
    need(len(checks) == 9 and all(v['forecast']['comparable_rows'] == 70881 and v['forecast']['strict_violation_count'] == 0 for v in checks.values()), 'PAIRED_PRIOR_GEOMETRY_SCOPE')
    expected_reference = authenticated_primary_fit_reference(primary, fit, {'primary_result': plan['inputs']['primary_result'],
        'FIT_certificate': plan['inputs']['primary_fit_certificate'], 'original_identity': identity['identity_sha256']})
    need(plan['fit_reference'] == expected_reference, 'PAIRED_ORIGINAL_FIT_REFERENCE')
    need(all(base.sha(base.REPO / key) == value == plan['source_owners'][key] for key, value in plan['units_source_owners'].items()), 'PAIRED_UNCHANGED_UNITS_SOURCES')


def report_paired_mean(plan, documents, packets):
    from gx1.audit.native_ta_feature_evidence_v1 import paired_h1_mean_diagnostic
    metadata = documents['primary_result']['SCORE_predictions']['metadata']
    provenance = {'primary_result': plan['inputs']['primary_result'], 'primary_arrays': plan['inputs']['primary_arrays'],
        'original_geometry_result': plan['inputs']['geometry_result'], 'original_geometry_plan': plan['inputs']['geometry_plan'],
        'definition': plan['paired_definition'], 'units_source_owners': plan['units_source_owners'],
        'no_new_model_fit_or_target_statistics': True}
    strata, paired = paired_h1_mean_diagnostic(predictions=packets['primary'], prediction_metadata=metadata,
        prediction_array_headers=plan['primary_headers'], events=packets['events'],
        event_certificate=documents[plan['documents']['event_certificate']], max_rows=plan['limits']['max_rows'],
        provenance=provenance, fit_reference=plan['fit_reference'])
    need(tuple(strata) == PAIRED_STRATA and all(v.shape == (plan['limits']['max_rows'],) and v.dtype == np.bool_ for v in strata.values())
        and np.all(np.sum(np.stack(list(strata.values())), axis=0) == 1), 'PAIRED_FULL_AXIS_PARTITION')
    output, shared = _six_side_causal_report(plan, documents, packets, strata, provenance)
    torch_module = sys.modules.get('torch'); cuda_initialized = bool(torch_module.cuda.is_initialized()) if torch_module is not None else False
    need(not cuda_initialized, 'PAIRED_NO_CUDA_CONTEXT')
    return {**output, 'kind': 'paired_mean_readout', 'paired_mean_diagnostic': paired,
        'paired_chosen_path_references': {key: {'stratum': key, 'SIDE_model_container': 'native_full_direction',
            'reference': reference, 'path': ['models', 'native_full_direction', 'H1_path_by_causal_strata', key, 'path_outcomes', reference],
            'weighting_path': ['models', 'native_full_direction', 'H1_path_by_causal_strata', key, 'descriptive_path_weighting', reference],
            'scope': 'same causal cohort; use its existing fixed-direction reference, never pooled quantiles/group means or fabricated model outputs'}
            for key, reference in plan['paired_definition']['chosen_path'].items()},
        'shared_issued_mask': {'rows': int(shared.sum()), 'sha256': base.digest(shared), 'identical_across_all_six_models': True},
        'primary_arrays_consumed': list(PRIMARY_CONSUMED), 'primary_binary_logits_decoded': False,
        'model_constructions': 0, 'optimizer_constructions': 0, 'backward_calls': 0, 'raw_feature_gathers': 0, 'CUDA_initialized': cuda_initialized}


H4_SAVED_KIND = 'h4_saved_scientific_readout'
H4_SAVED_SCI_NAME = 'NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_005'
H4_SAVED_ROOT = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
H4_SAVED_DECODE = {'NPZ_archives': 11, 'selected_arrays': 52, 'saved_prediction_npz_decodes': 1,
    'saved_prediction_arrays_decoded': 4, 'SCORE_source_npz_decodes': 1, 'SCORE_source_arrays_decoded': 15,
    'SCORE_target_projections': 1, 'frozen_prediction_packet_loads': 7, 'frozen_prediction_arrays_decoded': 28,
    'episode_npz_decodes': 2, 'episode_arrays_decoded': 5}
H4_SAVED_DOCUMENTS = ('task_contract', 'h4_fit_certificate', 'h4_fit_class_prior', 'score_source_certificate',
    'score_source_schema', 'episode_context_result', 'episode_association_result', 'scientific_design',
    'reference_projection', 'reference_plan', 'initial_score')


def _h4_saved_inputs():
    policy = json.loads(base.POLICY.read_text()); gate = policy[H4_SAVED_SCI_NAME.lower()]
    original = base.read(gate['plan']); root = H4_SAVED_ROOT / H4_SAVED_SCI_NAME
    need(gate['plan']['path'] == str(H4_SAVED_ROOT / (H4_SAVED_SCI_NAME + '_PLAN.json'))
         and original['name'] == H4_SAVED_SCI_NAME and original['output_root'] == str(root), 'H4_SAVED_ORIGINAL_PATH')
    inputs = {'scientific_plan': gate['plan'], 'scientific_claim': gate['claim'], 'scientific_terminal': gate['terminal'],
        'scientific_source_qualification': gate['source_qualification']}
    for label in ('SOURCE', 'FINAL'):
        for key, ref in gate[label + '_backup'].items(): inputs['scientific_' + label + '_' + key] = ref
    for key, filename in [('admitted_policy', 'OPERATOR_ADMITTED_POLICY.json'), ('final_checkpoint_receipt', 'FINAL1256_RECEIPT.json'),
            ('FIT_PASS001_score', 'FIT_PASS001_SCORE.json'), ('FIT_PASS002_score', 'FIT_PASS002_SCORE.json'),
            ('SCORE_score', 'SCORE_PREDICTIONS_SCORE.json'), ('SCORE_certificate', 'SCORE_H4_PREFERENCE_CERTIFICATE.json')]:
        inputs[key] = base.ref(root / filename)
    for key in H4_SAVED_DOCUMENTS: inputs[key] = original['inputs'][key]
    for key in ('score_source_arrays', 'episode_context_arrays', 'episode_association_arrays'):
        inputs[key] = original['inputs'][key]
    for key, ref in original['inputs'].items():
        if key.endswith(('_SOURCE_manifest', '_FINAL_manifest')): inputs['upstream_' + key] = ref
    for name, descriptor in original['controls'].items():
        inputs[descriptor['input_key']] = original['inputs'][descriptor['input_key']]
        inputs['control_result_' + name] = descriptor['source_result']
    saved = base.read(inputs['SCORE_score']); inputs['own_score_arrays'] = saved['prediction']['arrays']
    documents = {key: base.read(ref) for key, ref in inputs.items() if Path(ref['path']).suffix == '.json'}
    return inputs, documents, policy


def build_h4_saved_plan(*, name, source_owners, source_commit=None):
    head = base.git('rev-parse', 'HEAD')
    need(type(name) is str and re.fullmatch(r'DIRECTION_H4_SAVED_READOUT_[0-9]{8}_(?!000)[0-9]{3}', name) is not None
         and (source_commit is None or source_commit == head), 'H4_SAVED_NAME_SOURCE')
    inputs, documents, policy = _h4_saved_inputs(); original = documents['scientific_plan']
    payload_keys = ('own_score_arrays', 'score_source_arrays', 'episode_context_arrays', 'episode_association_arrays',
                    *(v['input_key'] for v in original['controls'].values()))
    plan = {'schema_version': SCHEMA + '_plan', 'kind': H4_SAVED_KIND, 'name': name, 'stage': name.lower(),
        'source_commit': head, 'source_owners': source_owners, 'output_root': str(H4_SAVED_ROOT / name),
        'inputs': inputs, 'payloads': {key: {'input_key': key} for key in payload_keys},
        'execution': EXECUTION, 'max_invocations': 1, 'limits': {'max_rows': 70881, 'max_legs': 14164},
        'decode_budget': dict(H4_SAVED_DECODE), 'model_fits': 0, 'model_constructions': 0, 'NN_forwards': 0,
        'optimizer_updates': 0, 'checkpoint_loads': 0, 'normalization_fits': 0, 'target_statistics_fits': 0,
        'feature_gathers': 0, 'training_authorized': False, 'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False,
        'model_or_threshold_selection': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False,
        'hypothesis': 'Finish the adopted fixed H4 report from original saved SCI005 predictions; preserve its failed terminal, all forecast statuses and original negative results. No rerun/refit/reselection.'}
    validate_h4_saved_plan(plan); validate_h4_saved_metadata(plan, policy, documents)
    return plan


def validate_h4_saved_plan(plan):
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == H4_SAVED_KIND
         and re.fullmatch(r'DIRECTION_H4_SAVED_READOUT_[0-9]{8}_(?!000)[0-9]{3}', plan['name']) is not None
         and plan['stage'] == plan['name'].lower(), 'H4_SAVED_PLAN_IDENTITY')
    root = H4_SAVED_ROOT / plan['name']
    need(plan['output_root'] == str(root) and root.resolve() == root and plan['execution'] == EXECUTION
         and type(plan['max_invocations']) is int and plan['max_invocations'] == 1, 'H4_SAVED_EXECUTION')
    zero = ('model_fits', 'model_constructions', 'NN_forwards', 'optimizer_updates', 'checkpoint_loads',
            'normalization_fits', 'target_statistics_fits', 'feature_gathers')
    need(all(type(plan[k]) is int and plan[k] == 0 for k in zero)
         and all(plan[k] is False for k in ('training_authorized', 'TEST_read_allowed', 'M1_used', 'GC_used',
             'model_or_threshold_selection', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'H4_SAVED_ZERO_AUTHORITY')
    need({SELF_PATH, SELF_TEST, 'gx1/audit/native_m5_full_direction_study_v1.py', 'gx1/audit/native_ta_feature_evidence_v1.py'}
         <= set(plan['source_owners']) and plan['limits'] == {'max_rows': 70881, 'max_legs': 14164}
         and plan['decode_budget'] == H4_SAVED_DECODE and all(type(value) is int for value in plan['decode_budget'].values()), 'H4_SAVED_SCOPE')
    need(type(plan['payloads']) is dict and len(plan['payloads']) == 11
         and all(set(value) == {'input_key'} and value['input_key'] == key and key in plan['inputs']
             and Path(plan['inputs'][key]['path']).suffix == '.npz' for key, value in plan['payloads'].items())
         and len({plan['inputs'][key]['path'] for key in plan['payloads']}) == 11, 'H4_SAVED_PAYLOADS')


def _h4_saved_capsule(plan, policy, documents, label):
    refs = {key: plan['inputs']['scientific_' + label + '_' + key] for key in ('receipt', 'manifest')}
    receipt, manifest = (documents['scientific_' + label + '_' + key] for key in ('receipt', 'manifest'))
    gate = policy[H4_SAVED_SCI_NAME.lower()]; binding = plan['inputs']['scientific_plan']
    need(gate[label + '_backup_verified'] is True and gate[label + '_backup'] == refs
         and receipt['label'] == label and receipt['plan'] == manifest['plan'] == binding
         and receipt['manifest_sha256'] == refs['manifest']['sha256']
         and all(receipt.get(key) is True for key in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
         and type(receipt['members_verified']) is int and receipt['members_verified'] == len(manifest['files']), 'H4_SAVED_PHYSICAL_' + label)
    return {(item['path'], item['sha256']) for item in manifest['files']}


def _h4_saved_headers(original, documents):
    headers = {'own_score_arrays': documents['SCORE_score']['prediction']['array_headers'],
        'score_source_arrays': documents['score_source_certificate']['array_headers'],
        'episode_context_arrays': documents['episode_context_result']['private_arrays']['EPISODE_CONTEXT']['array_headers'],
        'episode_association_arrays': documents['episode_association_result']['private_arrays']['EPISODE_READOUT']['array_headers']}
    headers.update({descriptor['input_key']: descriptor['array_headers'] for descriptor in original['controls'].values()})
    return headers


def validate_h4_saved_metadata(plan, policy, documents):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    inputs = plan['inputs']; original, claim, terminal = (documents[key] for key in ('scientific_plan', 'scientific_claim', 'scientific_terminal'))
    binding = inputs['scientific_plan']; gate = policy[H4_SAVED_SCI_NAME.lower()]
    need(all(policy[key] is False for key in base.CLOSED_FLAGS) and gate['status'] == 'CLOSED_CONSUMED_FAILED'
         and all(gate[key] is False for key in ('execution_authorized', 'training_authorized', 'scientific_fit_authorized', 'relaunch_authorized', 'TEST_authorized'))
         and all(type(gate[key]) is int and gate[key] == value for key, value in
             {'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 0}.items()), 'H4_SAVED_FAILED_GATE')
    need(original['name'] == H4_SAVED_SCI_NAME and original['stage'] == H4_SAVED_SCI_NAME.lower()
         and original['schema_version'] == worker.SCHEMA + '_plan' and original['kind'] == 'cuda_scientific'
         and original['model_function'] == worker.H4_MODEL_FUNCTION and original['output_root'] == str(H4_SAVED_ROOT / H4_SAVED_SCI_NAME)
         and gate['plan'] == claim['plan'] == terminal['plan'] == binding
         and gate['claim'] == terminal['claim'] == inputs['scientific_claim'] and gate['terminal'] == inputs['scientific_terminal']
         and terminal['status'] == 'FAILED_CONSUMED' and type(terminal['exit_code']) is int and terminal['exit_code'] == 1
         and terminal['error_type'] == 'ValueError' and terminal['error'] == 'NATIVE_TA_EVIDENCE_H4_READOUT_CONTROL_SOURCE_AXIS'
         and terminal['test_data_used'] is False and 'result' not in terminal and 'result' not in gate, 'H4_SAVED_EXACT_FAILED_PARENT')
    source = _h4_saved_capsule(plan, policy, documents, 'SOURCE'); final = _h4_saved_capsule(plan, policy, documents, 'FINAL')
    pair = lambda ref: (ref['path'], ref['sha256'])
    need(all(pair(inputs[key]) in final for key in ('scientific_plan', 'scientific_claim', 'scientific_terminal', 'admitted_policy',
         'final_checkpoint_receipt', 'FIT_PASS001_score', 'FIT_PASS002_score', 'SCORE_score', 'SCORE_certificate', 'own_score_arrays')), 'H4_SAVED_FINAL_MEMBERS')
    qualification = documents['scientific_source_qualification']
    need(qualification['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and qualification['source_owner_scopes'][worker.SCHEMA] == original['source_owners']
         and pair(inputs['scientific_source_qualification']) in source
         and all((str(base.REPO / key), digest) in source for key, digest in original['source_owners'].items()), 'H4_SAVED_ORIGINAL_SOURCE')
    admitted = documents['admitted_policy']; admitted_gate = admitted[original['stage']]
    need(inputs['admitted_policy']['sha256'] == claim['policy']['sha256'] and claim['policy']['path'] == str(base.POLICY)
         and admitted_gate['plan'] == binding and admitted_gate['status'] == 'ADMITTED_ONE_USE'
         and admitted_gate['execution_authorized'] is True and admitted_gate['training_authorized'] is True
         and admitted_gate['scientific_fit_authorized'] is True
         and all(type(admitted_gate[key]) is int and admitted_gate[key] == value for key, value in
             {'remaining_invocations': 1, 'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0}.items())
         and all(admitted[key] is (key in ('training_enabled', 'native_training_enabled')) for key in base.CLOSED_FLAGS), 'H4_SAVED_ADMITTED_SNAPSHOT')
    cp = documents['final_checkpoint_receipt']
    need(type(cp['cursor']) is int and cp['cursor'] == original['schedule']['logical_batches'] == original['limits']['optimizer_updates'] == 1256
         and original['schedule']['passes'] == 2 and original['schedule']['checkpoint_after_updates'] == [256, 512, 768, 1024, 1256]
         and cp['plan'] == binding and cp['scientific_only'] is True and cp['qualification_weights_used'] is False
         and pair(cp['checkpoint']) in final and set(cp['proof']) == {'model_state', 'optimizer_parameter_names', 'optimizer_state',
             'position', 'rng_state', 'scheduler_state', 'scores', 'steps', 'training', 'trajectory'}, 'H4_SAVED_FINAL_CURSOR')
    members = source | final
    for key, ref in inputs.items():
        if key.startswith('upstream_'):
            need(pair(ref) in source and ref == original['inputs'][key.removeprefix('upstream_')], 'H4_SAVED_UPSTREAM_MANIFEST')
            members |= {(item['path'], item['sha256']) for item in documents[key]['files']}
    exempt = {'scientific_SOURCE_receipt', 'scientific_SOURCE_manifest', 'scientific_FINAL_receipt', 'scientific_FINAL_manifest'}
    need(all(key in exempt or pair(ref) in members for key, ref in inputs.items()), 'H4_SAVED_WITNESSED_INPUTS')
    need(all(inputs[key] == original['inputs'][key] for key in (*H4_SAVED_DOCUMENTS, 'score_source_arrays',
         'episode_context_arrays', 'episode_association_arrays')), 'H4_SAVED_ORIGINAL_INPUTS')
    score_cert, source_cert = documents['SCORE_certificate'], documents['score_source_certificate']
    need(score_cert['rows'] == original['metadata']['SCORE_rows'] == 70881
         and score_cert['known_rows'] == original['metadata']['SCORE_known_rows'] == 60694
         and score_cert['unknown_rows'] == original['metadata']['SCORE_unknown_rows'] == 10187
         and score_cert['source_arrays'] == inputs['score_source_arrays'] == source_cert['arrays']
         and score_cert['source_certificate'] == inputs['score_source_certificate'] and score_cert['source_schema'] == inputs['score_source_schema'], 'H4_SAVED_SCORE_CERTIFICATE')
    model_sha = original['metadata']['model_contract']['contract_sha256']; fit_cert = documents['h4_fit_certificate']
    for name, certificate, role in [('FIT_PASS001_score', fit_cert, 'FIT'), ('FIT_PASS002_score', fit_cert, 'FIT'), ('SCORE_score', score_cert, 'SCORE')]:
        saved = documents[name]; prediction = saved['prediction']
        need(saved['state_RNG_modes_buffers_preserved'] is True and saved['full_state_before'] == saved['full_state_after']
             and all(saved[key] == certificate[key] for key in ('rows', 'known_rows', 'unknown_rows', 'issue_ns_sha256', 'source_rows_sha256', 'common_known_mask_sha256'))
             and prediction['model_function'] == worker.H4_MODEL_FUNCTION and prediction['model_contract_sha256'] == model_sha
             and prediction['task_contract'] == inputs['task_contract'] and prediction['fit_class_prior'] == inputs['h4_fit_class_prior']
             and prediction['population_role'] == role and prediction['rows'] == certificate['rows'], 'H4_SAVED_COMPLETE_READOUT:' + name)
    need(documents['SCORE_score']['prediction']['arrays'] == inputs['own_score_arrays']
         and set(original['controls']) == {'original_primary_linear_logistic_H4_raw_coordinate_reference', 'native_full_direction', *worker.SCI_CONTROLS}, 'H4_SAVED_PREDICTION_CONTROLS')
    reference = documents['reference_plan']; headers = _h4_saved_headers(original, documents)
    for name, descriptor in original['controls'].items():
        role = 'primary' if name == 'original_primary_linear_logistic_H4_raw_coordinate_reference' else 'prediction_' + name
        old = reference['payloads'][role]; result = documents['control_result_' + name]
        wanted = reference['primary_headers'] if role == 'primary' else at(result, old['headers_path'])
        need(descriptor['source_result'] == inputs['control_result_' + name] == reference['inputs']['primary_result' if role == 'primary' else old['metadata_key']]
             and inputs[descriptor['input_key']] == original['inputs'][descriptor['input_key']] == reference['inputs'][old['input_key']]
             == result['SCORE_predictions']['arrays'] and descriptor['array_headers'] == wanted and len(descriptor['consumed']) == 4
             and all(all(wanted[key][field] == source_cert['array_headers'][key][field] for field in ('shape', 'dtype', 'sha256'))
                 for key in ('issue_ns', 'source_rows')), 'H4_SAVED_CONTROL_HEADERS:' + name)
    need(set(plan['payloads']) == set(headers) and set(headers['own_score_arrays']) == {'issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid'}
         and len(worker.H4_SCI_SOURCE_KEYS) == 15, 'H4_SAVED_EXACT_NUMERICAL_INPUTS')
    for key, inventory in headers.items():
        _npz_header_inventory(inputs[key], {name: (item['shape'], item['dtype']) for name, item in inventory.items()}, 'H4_SAVED_' + key)


def load_h4_saved_packets(plan, documents):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    original = documents['scientific_plan']; own = documents['SCORE_score']['prediction']
    prediction = worker._h4_scientific_views(plan['inputs']['own_score_arrays'], own['array_headers'], tuple(own['array_headers']))
    source = worker._h4_scientific_views(plan['inputs']['score_source_arrays'], documents['score_source_certificate']['array_headers'], worker.H4_SCI_SOURCE_KEYS)
    return {'prediction': prediction, 'source': source, 'decode_counts': {'saved_prediction_npz_decodes': 1,
        'saved_prediction_arrays_decoded': len(prediction), 'SCORE_source_npz_decodes': 1, 'SCORE_source_arrays_decoded': len(source)}}


def report_h4_saved(plan, documents, packets):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    from gx1.audit.native_ta_feature_evidence_v1 import project_h4_preference_score_targets
    original = documents['scientific_plan']; inputs = plan['inputs']; source = packets['source']
    counts = dict.fromkeys(H4_SAVED_DECODE, 0); counts.update(packets['decode_counts'])
    target, certificate = project_h4_preference_score_targets(source_arrays={key: source[key] for key in worker.RELATIVE_SOURCE_KEYS},
        source_certificate=documents['score_source_certificate'], source_certificate_ref=inputs['score_source_certificate'],
        source_schema=documents['score_source_schema'], source_schema_ref=inputs['score_source_schema'], fit_task_contract=documents['task_contract'],
        fit_target_certificate=documents['h4_fit_certificate'], fit_class_prior=documents['h4_fit_class_prior'], max_rows=plan['limits']['max_rows'],
        expected_known_rows=original['metadata']['SCORE_known_rows'])
    counts['SCORE_target_projections'] += 1
    need(certificate == documents['SCORE_certificate'], 'H4_SAVED_REPROJECTED_CERTIFICATE_EXACT')
    output = worker._h4_scientific_diagnostics(original, {'h4_source_events': source, 'h4_score_certificate': certificate}, target,
        packets['prediction'], documents['SCORE_score']['prediction'],
        {name: documents[name + '_score'] for name in ('FIT_PASS001', 'FIT_PASS002')}, counts)
    counts['frozen_prediction_arrays_decoded'] = sum(len(value['consumed']) for value in original['controls'].values())
    counts['NPZ_archives'] = counts['saved_prediction_npz_decodes'] + counts['SCORE_source_npz_decodes'] + counts['frozen_prediction_packet_loads'] + counts['episode_npz_decodes']
    counts['selected_arrays'] = counts['saved_prediction_arrays_decoded'] + counts['SCORE_source_arrays_decoded'] + counts['frozen_prediction_arrays_decoded'] + counts['episode_arrays_decoded']
    need(counts == plan['decode_budget'], 'H4_SAVED_ACTUAL_COUNTS')
    need(output['H4_forecast_and_path_report']['proper'] == documents['SCORE_score']['metrics'], 'H4_SAVED_REUSED_PROPER_EXACT')
    return {**output, 'saved_scientific_parent_status': documents['scientific_terminal']['status'],
        'saved_scientific_plan': inputs['scientific_plan'], 'saved_scientific_terminal': inputs['scientific_terminal'],
        'saved_final_checkpoint_receipt': inputs['final_checkpoint_receipt'], 'saved_SCORE_score': inputs['SCORE_score'],
        'SCORE_certificate_reproduced_exactly': True, 'counts': counts, 'model_constructions': 0,
        'checkpoint_loads': 0, 'normalization_fits': 0, 'target_statistics_fits': 0, 'source_array_targets_ephemeral': True}


H4_FIT_MARGIN_KIND = 'h4_fit_saved_margin_readout'
H4_FIT_DATA_NAME = 'H4_PREFERENCE_FIT_DATA_20261203_001'
H4_FIT_PASSES = ('FIT_PASS001', 'FIT_PASS002')
H4_FIT_PREDICTION_KEYS = ('issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid')
H4_FIT_TARGET_KEYS = ('issue_ns', 'source_rows', 'preference_class', 'preference_mask', 'preference_available_ns')
H4_FIT_MARGIN_DECODE = {'NPZ_archives': 3, 'selected_arrays': 13, 'FIT_prediction_npz_decodes': 2,
    'FIT_prediction_arrays_decoded': 8, 'FIT_target_npz_decodes': 1, 'FIT_target_arrays_decoded': 5, 'target_projections': 0}
H4_FIT_OUTPUTS = {'h4_fit_arrays': 'FIT_preference_arrays', 'task_contract': 'task_contract',
    'h4_fit_certificate': 'FIT_target_certificate', 'h4_fit_class_prior': 'FIT_class_prior', 'full_axis_proof': 'full_axis_proof'}


def _h4_fit_margin_inputs(design):
    policy = json.loads(base.POLICY.read_text()); adopted = base.read(design)
    inputs = {'design': design}
    for prefix, name in (('scientific', H4_SAVED_SCI_NAME), ('fit_data', H4_FIT_DATA_NAME)):
        gate = policy[name.lower()]
        for key in ('plan', 'claim', 'terminal', 'source_qualification'):
            inputs[prefix + '_' + key] = gate[key]
        if prefix == 'fit_data': inputs[prefix + '_result'] = gate['result']
        for label in ('SOURCE', 'FINAL'):
            for key in ('receipt', 'manifest'): inputs[prefix + '_' + label + '_' + key] = gate[label + '_backup'][key]
    original = base.read(inputs['scientific_plan']); root = H4_SAVED_ROOT / H4_SAVED_SCI_NAME
    for key, filename in [('admitted_policy', 'OPERATOR_ADMITTED_POLICY.json'), ('final_checkpoint_receipt', 'FINAL1256_RECEIPT.json'),
                          *((name + '_score', name + '_SCORE.json') for name in H4_FIT_PASSES)]:
        inputs[key] = base.ref(root / filename)
    result = base.read(inputs['fit_data_result'])
    for key, output in H4_FIT_OUTPUTS.items(): inputs[key] = result[output]
    for name in H4_FIT_PASSES: inputs[name + '_prediction'] = adopted['inputs'][name + '_prediction']
    inputs['initial_witness'] = original['inputs']['qualification_acceptance']
    documents = {key: base.read(ref) for key, ref in inputs.items() if Path(ref['path']).suffix == '.json'}
    return inputs, documents, policy


def build_h4_fit_margin_plan(*, name, source_owners, design, source_commit=None):
    head = base.git('rev-parse', 'HEAD')
    need(type(name) is str and re.fullmatch(r'DIRECTION_H4_FIT_MARGIN_[0-9]{8}_(?!000)[0-9]{3}', name) is not None
         and (source_commit is None or source_commit == head), 'H4_FIT_MARGIN_NAME_SOURCE')
    inputs, documents, policy = _h4_fit_margin_inputs(design)
    plan = {'schema_version': SCHEMA + '_plan', 'kind': H4_FIT_MARGIN_KIND, 'name': name, 'stage': name.lower(),
        'source_commit': head, 'source_owners': source_owners, 'output_root': str(H4_SAVED_ROOT / name), 'inputs': inputs,
        'parents': {'fit_data': {key: 'fit_data_' + key for key in PARENT_KEYS}},
        'payloads': {key: {'input_key': key} for key in ('h4_fit_arrays', *(name + '_prediction' for name in H4_FIT_PASSES))},
        'execution': EXECUTION, 'max_invocations': 1, 'limits': {'max_rows': 70579},
        'summary_quantiles': documents['design']['summary_quantiles'], 'decode_budget': dict(H4_FIT_MARGIN_DECODE),
        **dict(documents['design']['zero_authorities']), 'training_authorized': False, 'SCORE_read_allowed': False,
        'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False, 'model_or_threshold_selection': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False,
        'hypothesis': 'Explain both original full FIT all-UNRESOLVED readouts using frozen saved margins; no new target, fit, forecast rule or SCORE selection.'}
    validate_h4_fit_margin_plan(plan); validate_h4_fit_margin_metadata(plan, policy, documents)
    return plan


def validate_h4_fit_margin_plan(plan):
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == H4_FIT_MARGIN_KIND
         and re.fullmatch(r'DIRECTION_H4_FIT_MARGIN_[0-9]{8}_(?!000)[0-9]{3}', plan['name']) is not None
         and plan['stage'] == plan['name'].lower(), 'H4_FIT_MARGIN_IDENTITY')
    root = H4_SAVED_ROOT / plan['name']
    need(plan['output_root'] == str(root) and root.resolve() == root and plan['execution'] == EXECUTION
         and type(plan['max_invocations']) is int and plan['max_invocations'] == 1, 'H4_FIT_MARGIN_EXECUTION')
    zero = ('model_fits', 'model_constructions', 'NN_forwards', 'optimizer_updates', 'checkpoint_loads', 'normalization_fits',
            'target_statistics_fits', 'feature_gathers', 'provider_calls', 'SCORE_payload_decodes', 'TEST_rows')
    need(all(type(plan[key]) is int and plan[key] == 0 for key in zero)
         and all(plan[key] is False for key in ('training_authorized', 'SCORE_read_allowed', 'TEST_read_allowed', 'M1_used', 'GC_used',
             'model_or_threshold_selection', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'H4_FIT_MARGIN_ZERO_AUTHORITY')
    need({SELF_PATH, SELF_TEST, 'gx1/audit/native_m5_full_direction_study_v1.py', 'gx1/audit/native_ta_feature_evidence_v1.py',
          'tests/test_native_ta_feature_evidence_v1.py'} <= set(plan['source_owners'])
         and plan['limits'] == {'max_rows': 70579} and type(plan['limits']['max_rows']) is int
         and plan['summary_quantiles'] == ACT_QUANTILES and plan['decode_budget'] == H4_FIT_MARGIN_DECODE
         and all(type(value) is int for value in plan['decode_budget'].values()), 'H4_FIT_MARGIN_SCOPE')
    keys = {'h4_fit_arrays', *(name + '_prediction' for name in H4_FIT_PASSES)}
    need(set(plan['payloads']) == keys and plan['parents'] == {'fit_data': {key: 'fit_data_' + key for key in PARENT_KEYS}}
         and all(value == {'input_key': key} for key, value in plan['payloads'].items())
         and {key for key, value in plan['inputs'].items() if Path(value['path']).suffix == '.npz'} == keys
         and all(Path(value['path']).suffix in ('.npz', '.json') for value in plan['inputs'].values())
         and len({plan['inputs'][key]['path'] for key in keys}) == 3, 'H4_FIT_MARGIN_PAYLOADS')


def validate_h4_fit_margin_metadata(plan, policy, documents):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    inputs = plan['inputs']; design = documents['design']; original = documents['scientific_plan']
    binding = inputs['scientific_plan']; claim = documents['scientific_claim']; terminal = documents['scientific_terminal']
    gate = policy[H4_SAVED_SCI_NAME.lower()]; pair = lambda ref: (ref['path'], ref['sha256'])
    need(all(policy[key] is False for key in base.CLOSED_FLAGS) and gate['status'] == 'CLOSED_CONSUMED_FAILED'
         and all(gate[key] is False for key in ('execution_authorized', 'training_authorized', 'scientific_fit_authorized', 'relaunch_authorized', 'TEST_authorized'))
         and all(type(gate[key]) is int and gate[key] == value for key, value in
             {'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 0}.items()), 'H4_FIT_MARGIN_FAILED_GATE')
    need(original['name'] == H4_SAVED_SCI_NAME and original['stage'] == H4_SAVED_SCI_NAME.lower()
         and original['schema_version'] == worker.SCHEMA + '_plan' and original['kind'] == 'cuda_scientific'
         and original['model_function'] == worker.H4_MODEL_FUNCTION and original['output_root'] == str(H4_SAVED_ROOT / H4_SAVED_SCI_NAME)
         and gate['plan'] == claim['plan'] == terminal['plan'] == binding
         and gate['claim'] == terminal['claim'] == inputs['scientific_claim'] and gate['terminal'] == inputs['scientific_terminal']
         and terminal['status'] == 'FAILED_CONSUMED' and type(terminal['exit_code']) is int and terminal['exit_code'] == 1
         and terminal['error_type'] == 'ValueError' and terminal['error'] == 'NATIVE_TA_EVIDENCE_H4_READOUT_CONTROL_SOURCE_AXIS'
         and terminal['test_data_used'] is False and 'result' not in terminal and 'result' not in gate, 'H4_FIT_MARGIN_EXACT_FAILED_PARENT')
    source = _h4_saved_capsule(plan, policy, documents, 'SOURCE'); final = _h4_saved_capsule(plan, policy, documents, 'FINAL')
    final_keys = ('scientific_plan', 'scientific_claim', 'scientific_terminal', 'admitted_policy', 'final_checkpoint_receipt',
                  *(name + suffix for name in H4_FIT_PASSES for suffix in ('_score', '_prediction')))
    need(all(pair(inputs[key]) in final for key in final_keys), 'H4_FIT_MARGIN_FINAL_MEMBERS')
    qualification = documents['scientific_source_qualification']
    need(qualification['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and qualification['source_owner_scopes'][worker.SCHEMA] == original['source_owners']
         and pair(inputs['scientific_source_qualification']) in source
         and all((str(base.REPO / key), digest) in source for key, digest in original['source_owners'].items()), 'H4_FIT_MARGIN_ORIGINAL_SOURCE')
    admitted = documents['admitted_policy']; admitted_gate = admitted[original['stage']]
    need(inputs['admitted_policy']['sha256'] == claim['policy']['sha256'] and claim['policy']['path'] == str(base.POLICY)
         and admitted_gate['plan'] == binding and admitted_gate['status'] == 'ADMITTED_ONE_USE'
         and all(admitted_gate[key] is True for key in ('execution_authorized', 'training_authorized', 'scientific_fit_authorized'))
         and all(type(admitted_gate[key]) is int and admitted_gate[key] == value for key, value in
             {'remaining_invocations': 1, 'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0}.items())
         and all(admitted[key] is (key in ('training_enabled', 'native_training_enabled')) for key in base.CLOSED_FLAGS), 'H4_FIT_MARGIN_ADMITTED_SNAPSHOT')
    cp = documents['final_checkpoint_receipt']
    need(type(cp['cursor']) is int and cp['cursor'] == original['schedule']['logical_batches'] == original['limits']['optimizer_updates'] == 1256
         and original['schedule']['passes'] == 2 and original['schedule']['checkpoint_after_updates'] == [256, 512, 768, 1024, 1256]
         and cp['plan'] == binding and cp['scientific_only'] is True and cp['qualification_weights_used'] is False
         and pair(cp['checkpoint']) in final and set(cp['proof']) == {'model_state', 'optimizer_parameter_names', 'optimizer_state',
             'position', 'rng_state', 'scheduler_state', 'scores', 'steps', 'training', 'trajectory'}, 'H4_FIT_MARGIN_FINAL_CURSOR')
    data_keys = {value for parent in plan['parents'].values() for value in parent.values()}
    data_keys |= {'fit_data_SOURCE_receipt', 'fit_data_SOURCE_manifest', 'fit_data_source_qualification', *H4_FIT_OUTPUTS}
    worker.parent_metadata_witness({key: inputs[key] for key in data_keys}, plan['parents'], documents, policy)
    data_plan, result = documents['fit_data_plan'], documents['fit_data_result']
    need(data_plan['name'] == H4_FIT_DATA_NAME and data_plan['kind'] == result['kind'] == 'h4_preference_fit_data'
         and data_plan['output_root'] == str(H4_SAVED_ROOT / H4_FIT_DATA_NAME) and result['complete'] is True
         and documents['fit_data_source_qualification']['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and documents['fit_data_source_qualification']['source_owner_scopes'][worker.SCHEMA] == data_plan['source_owners']
         and all(result[value] == inputs[key] for key, value in H4_FIT_OUTPUTS.items())
         and all(inputs[key] == original['inputs'][key] for key in H4_FIT_OUTPUTS if key != 'full_axis_proof'), 'H4_FIT_MARGIN_QUALIFIED_DATA')
    need(design['schema_version'] == 'gx1_H4_FIT_saved_margin_diagnostic_design_v1'
         and design['status'] == 'ADOPTED_SOURCE_QUALIFICATION_ONLY_NO_PLAN_ADMISSION'
         and design['execution'] == plan['execution'] and design['decode_budget'] == plan['decode_budget']
         and all(type(value) is int and value == 0 and plan[key] == value for key, value in design['zero_authorities'].items())
         and all(design[key] is False for key in ('execution_authorized', 'training_authorized', 'candidate_or_threshold_selection_authorized'))
         and design['summary_quantiles'] == plan['summary_quantiles']
         and design['original_scientific_plan'] == binding and design['original_scientific_terminal'] == inputs['scientific_terminal']
         and design['qualified_FIT_data_plan'] == inputs['fit_data_plan'] and design['qualified_FIT_data_result'] == inputs['fit_data_result']
         and all(design['original_scientific_' + label] == {key: inputs['scientific_' + label + '_' + key] for key in ('receipt', 'manifest')}
                 and design['qualified_FIT_data_' + label] == {key: inputs['fit_data_' + label + '_' + key] for key in ('receipt', 'manifest')}
                 for label in ('SOURCE', 'FINAL')), 'H4_FIT_MARGIN_ADOPTED_DESIGN')
    scoped = policy['current_work'][WORK_KEY]['next_FIT_only_saved_output_diagnosis']
    need(inputs['design'] == scoped['design'] and design['inputs'] == scoped['inputs']
         and all(design['inputs']['qualified_FIT_outputs'][output] == inputs[key] for key, output in H4_FIT_OUTPUTS.items())
         and design['inputs']['task_contract'] == inputs['task_contract'] and design['inputs']['fit_class_prior'] == inputs['h4_fit_class_prior']
         and all(design['inputs'][name + '_prediction'] == inputs[name + '_prediction'] for name in H4_FIT_PASSES), 'H4_FIT_MARGIN_SCOPED_INPUTS')
    certificate = documents['h4_fit_certificate']; task = documents['task_contract']; prior = documents['h4_fit_class_prior']
    model = original['metadata']['model_contract']; witness = documents['initial_witness']; axis = documents['full_axis_proof']
    need(design['population'] == {'role': 'FIT', 'rows': 70579, 'known_rows': 60215, 'unknown_rows': 10364,
             'class_counts': [15176, 15959, 29080], 'class_order': ['UP', 'DOWN', 'UNRESOLVED'], 'passes': list(H4_FIT_PASSES)}
         and task['population_role'] == certificate['population_role'] == 'FIT'
         and all(certificate[key] == prior[key] == axis[key] == value for key, value in
                 {'known_rows': 60215, 'unknown_rows': 10364, 'class_counts': [15176, 15959, 29080]}.items())
         and certificate['rows'] == prior['rows'] == task['rows'] == axis['FIT_rows'] == original['metadata']['FIT_rows'] == 70579
         and certificate['fit_cutoff_ns'] == task['fit_cutoff_ns'] == prior['fit_cutoff_ns'] == axis['fit_cutoff_ns'] == model['fit_cutoff_ns']
         and all(axis[output] == inputs[key] for key, output in {'h4_fit_arrays': 'arrays', 'task_contract': 'task_contract',
             'h4_fit_certificate': 'target_certificate', 'h4_fit_class_prior': 'class_prior'}.items())
         and axis['plan'] == inputs['fit_data_plan'], 'H4_FIT_MARGIN_FULL_FIT')
    need(inputs['initial_witness'] == design['own_initial_mechanics_acceptance'] == original['inputs']['qualification_acceptance']
         and pair(inputs['initial_witness']) in source and witness['model_contract'] == model
         and witness['schema_version'] == 'gx1_native_H4_preference_model_mechanics_acceptance_v1'
         and witness['status'] == 'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE'
         and witness['full_FIT_axis'] == 70579 and witness['known_H4_rows'] == 60215 and witness['UNKNOWN_rows'] == 10364
         and design['model_contract_sha256'] == model['contract_sha256'], 'H4_FIT_MARGIN_OWN_INITIAL')
    headers = {'h4_fit_arrays': certificate['array_headers']}
    for name in H4_FIT_PASSES:
        saved = documents[name + '_score']; prediction = saved['prediction']; inventory = prediction['array_headers']
        need(saved['state_RNG_modes_buffers_preserved'] is True and saved['full_state_before'] == saved['full_state_after']
             and all(saved[key] == certificate[key] for key in ('rows', 'known_rows', 'unknown_rows', 'issue_ns_sha256', 'source_rows_sha256', 'common_known_mask_sha256'))
             and prediction['model_function'] == worker.H4_MODEL_FUNCTION and prediction['model_contract_sha256'] == model['contract_sha256']
             and prediction['task_contract'] == inputs['task_contract'] and prediction['fit_class_prior'] == inputs['h4_fit_class_prior']
             and prediction['population_role'] == 'FIT' and prediction['rows'] == 70579 and prediction['arrays'] == inputs[name + '_prediction']
             and set(inventory) == set(H4_FIT_PREDICTION_KEYS)
             and all(all(inventory[key][field] == certificate['array_headers'][key][field] for field in ('shape', 'dtype', 'sha256'))
                     for key in ('issue_ns', 'source_rows')), 'H4_FIT_MARGIN_COMPLETE_READOUT:' + name)
        headers[name + '_prediction'] = inventory
    need(set(certificate['array_headers']) == set(H4_FIT_TARGET_KEYS), 'H4_FIT_MARGIN_TARGET_INVENTORY')
    for key, inventory in headers.items():
        _npz_header_inventory(inputs[key], {name: (item['shape'], item['dtype']) for name, item in inventory.items()}, 'H4_FIT_MARGIN_' + key)


def load_h4_fit_margin_packets(plan, documents):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    predictions = {name: worker._h4_scientific_views(plan['inputs'][name + '_prediction'],
        documents[name + '_score']['prediction']['array_headers'], H4_FIT_PREDICTION_KEYS) for name in H4_FIT_PASSES}
    target = worker._h4_scientific_views(plan['inputs']['h4_fit_arrays'], documents['h4_fit_certificate']['array_headers'], H4_FIT_TARGET_KEYS)
    return {'predictions_by_pass': predictions, 'targets': target, 'decode_counts': {'NPZ_archives': len(predictions) + 1,
        'selected_arrays': sum(len(value) for value in predictions.values()) + len(target), 'FIT_prediction_npz_decodes': len(predictions),
        'FIT_prediction_arrays_decoded': sum(len(value) for value in predictions.values()), 'FIT_target_npz_decodes': 1,
        'FIT_target_arrays_decoded': len(target), 'target_projections': 0}}


def report_h4_fit_margin(plan, documents, packets):
    from gx1.audit.native_ta_feature_evidence_v1 import review_h4_preference_fit_margins
    inputs = plan['inputs']; need(packets['decode_counts'] == plan['decode_budget'], 'H4_FIT_MARGIN_ACTUAL_COUNTS')
    provenance = {'design': inputs['design'], 'fit_task_contract': inputs['task_contract'], 'fit_target_certificate': inputs['h4_fit_certificate'],
        'fit_class_prior': inputs['h4_fit_class_prior'], 'fit_arrays': inputs['h4_fit_arrays'], 'initial_witness': inputs['initial_witness'],
        'original_scientific_plan': inputs['scientific_plan'], **{name + '_prediction': inputs[name + '_prediction'] for name in H4_FIT_PASSES}}
    output = review_h4_preference_fit_margins(predictions_by_pass=packets['predictions_by_pass'],
        prediction_array_headers_by_pass={name: documents[name + '_score']['prediction']['array_headers'] for name in H4_FIT_PASSES},
        targets=packets['targets'], target_certificate=documents['h4_fit_certificate'], fit_task_contract=documents['task_contract'],
        fit_class_prior=documents['h4_fit_class_prior'], model_contract=documents['scientific_plan']['metadata']['model_contract'],
        summary_quantiles=plan['summary_quantiles'], max_rows=plan['limits']['max_rows'], provenance=provenance)
    need(all(output['passes'][name]['proper'] == documents[name + '_score']['metrics'] for name in H4_FIT_PASSES), 'H4_FIT_MARGIN_REUSED_PROPER_EXACT')
    return {**output, 'counts': packets['decode_counts'], 'saved_FIT_proper_reproduced_exactly': True,
        'saved_scientific_parent_status': documents['scientific_terminal']['status'], 'saved_scientific_plan': inputs['scientific_plan'],
        'saved_scientific_terminal': inputs['scientific_terminal'], 'saved_final_checkpoint_receipt': inputs['final_checkpoint_receipt'],
        'model_constructions': 0, 'checkpoint_loads': 0, 'normalization_fits': 0, 'target_statistics_fits': 0,
        'SCORE_payload_decodes': 0, 'target_projections': 0}

H4_FACTORED_FIXED_DESIGN_REF = {'path': str(H4_SAVED_ROOT / 'H4_FACTORED_FIXED_SCIENTIFIC_DESIGN_001.json'),
    'sha256': '62be3ee20e8772151cdd31c71c7a9920b93dd1e525d433d0d2101fe34050f6d8'}
_H4_ORIGINAL_CLOSED_READOUTS = {'saved': 'DIRECTION_H4_SAVED_READOUT_20261204_001', 'margin': 'DIRECTION_H4_FIT_MARGIN_20261204_001'}


def h4_factored_original_reference_inputs():
    """Metadata only; three authentic old packets after one exact failed science."""
    policy=json.loads(base.POLICY.read_text()); design=base.read(H4_FACTORED_FIXED_DESIGN_REF)
    adopted=design['evaluation']['original_H4_matched']; prefix='original_H4_'
    inputs={prefix+'fixed_design':H4_FACTORED_FIXED_DESIGN_REF}
    for kind,name in {'scientific':H4_SAVED_SCI_NAME,**_H4_ORIGINAL_CLOSED_READOUTS}.items():
        gate=policy[name.lower()]
        for key in ('plan','claim','terminal',*(('source_qualification',) if kind=='scientific' else ('result',))):inputs[prefix+kind+'_'+key]=gate[key]
        for label in ('SOURCE','FINAL'):
            for key in ('receipt','manifest'):inputs[prefix+kind+'_'+label+'_'+key]=gate[label+'_backup'][key]
    root=H4_SAVED_ROOT/H4_SAVED_SCI_NAME
    for key,filename in (('admitted_policy','OPERATOR_ADMITTED_POLICY.json'),('final_checkpoint_receipt','FINAL1256_RECEIPT.json')):inputs[prefix+key]=base.ref(root/filename)
    inputs.update({prefix+'INITIAL_score':adopted['original_INITIAL_score'],prefix+'factory_reference':adopted['original_factory_reference'],
        prefix+'SCORE_target_certificate':design['SCORE']['original_H4_projected_certificate']})
    for name,packet in adopted['packets'].items():
        inputs[prefix+name+'_prediction']=packet['prediction'];inputs[prefix+name+'_score']=packet['score']
    documents={key:base.read(ref) for key,ref in inputs.items() if Path(ref['path']).suffix=='.json'}
    return inputs,validate_h4_factored_original_references(inputs,documents,policy)


def validate_h4_factored_original_references(inputs, documents, policy):
    """Existing precise failed capsule and closed reproductions; no generic exception."""
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    prefix='original_H4_'; pair=lambda ref:(ref['path'],ref['sha256'])
    need(all(k.startswith(prefix) for k in inputs) and inputs[prefix+'fixed_design']==H4_FACTORED_FIXED_DESIGN_REF,'H4_FACTORED_ORIGINAL_EXACT_DESIGN')
    required={prefix+'fixed_design',prefix+'admitted_policy',prefix+'final_checkpoint_receipt',prefix+'INITIAL_score',
        prefix+'factory_reference',prefix+'SCORE_target_certificate',prefix+'scientific_source_qualification',
        *(prefix+'scientific_'+k for k in ('plan','claim','terminal','SOURCE_receipt','SOURCE_manifest','FINAL_receipt','FINAL_manifest')),
        *(prefix+kind+'_'+k for kind in _H4_ORIGINAL_CLOSED_READOUTS for k in ('plan','claim','terminal','result','SOURCE_receipt','SOURCE_manifest','FINAL_receipt','FINAL_manifest')),
        *(prefix+name+suffix for name in ('FIT_PASS001','FIT_PASS002','SCORE') for suffix in ('_score','_prediction'))}
    need(set(inputs)==required and set(documents)=={k for k,v in inputs.items() if Path(v['path']).suffix=='.json'},'H4_FACTORED_ORIGINAL_EXACT_INVENTORY')
    design=documents[prefix+'fixed_design']; adopted=design['evaluation']['original_H4_matched']
    original=documents[prefix+'scientific_plan'];binding=inputs[prefix+'scientific_plan'];gate=policy[H4_SAVED_SCI_NAME.lower()]
    claim,terminal=(documents[prefix+'scientific_'+k] for k in ('claim','terminal'))
    need(gate['status']=='CLOSED_CONSUMED_FAILED' and original['name']==H4_SAVED_SCI_NAME and original['stage']==H4_SAVED_SCI_NAME.lower()
        and original['kind']=='cuda_scientific' and original['model_function']==worker.H4_MODEL_FUNCTION
        and gate['plan']==claim['plan']==terminal['plan']==binding and gate['claim']==terminal['claim']==inputs[prefix+'scientific_claim']
        and gate['terminal']==inputs[prefix+'scientific_terminal']==adopted['own_original_scientific_failed_terminal']
        and terminal['status']=='FAILED_CONSUMED' and type(terminal['exit_code']) is int and terminal['exit_code']==1
        and terminal['error_type']=='ValueError' and terminal['error']=='NATIVE_TA_EVIDENCE_H4_READOUT_CONTROL_SOURCE_AXIS'
        and terminal['test_data_used'] is False and 'result' not in terminal and 'result' not in gate
        and all(gate[k] is False for k in ('execution_authorized','training_authorized','scientific_fit_authorized','relaunch_authorized','TEST_authorized'))
        and all(type(gate[k]) is int and gate[k]==v for k,v in {'remaining_invocations':0,'max_invocations':1,'claimed_invocations':1,'completed_invocations':0}.items()),'H4_FACTORED_ORIGINAL_EXACT_FAILED_PARENT')
    adapter={'inputs':{k.removeprefix(prefix):v for k,v in inputs.items()}};docs={k.removeprefix(prefix):v for k,v in documents.items()}
    source=_h4_saved_capsule(adapter,policy,docs,'SOURCE');final=_h4_saved_capsule(adapter,policy,docs,'FINAL')
    qualification=documents[prefix+'scientific_source_qualification']
    need(qualification['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
        and qualification['source_owner_scopes'][worker.SCHEMA]==original['source_owners']
        and gate['source_qualification']==inputs[prefix+'scientific_source_qualification']
        and pair(inputs[prefix+'scientific_source_qualification']) in source
        and all((str(base.REPO/k),sha) in source for k,sha in original['source_owners'].items()),'H4_FACTORED_ORIGINAL_SOURCE_OWNERS')
    admitted=documents[prefix+'admitted_policy'];ag=admitted[original['stage']]
    need(inputs[prefix+'admitted_policy']['sha256']==claim['policy']['sha256'] and claim['policy']['path']==str(base.POLICY)
        and ag['plan']==binding and ag['status']=='ADMITTED_ONE_USE'
        and all(ag[k] is True for k in ('execution_authorized','training_authorized','scientific_fit_authorized'))
        and all(type(ag[k]) is int and ag[k]==v for k,v in {'remaining_invocations':1,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0}.items())
        and all(admitted[k] is (k in ('training_enabled','native_training_enabled')) for k in base.CLOSED_FLAGS),'H4_FACTORED_ORIGINAL_ADMITTED_SNAPSHOT')
    cp=documents[prefix+'final_checkpoint_receipt']
    need(type(cp['cursor']) is int and cp['cursor']==original['schedule']['logical_batches']==original['limits']['optimizer_updates']==1256
        and original['schedule']['passes']==2 and original['schedule']['checkpoint_after_updates']==[256,512,768,1024,1256]
        and cp['plan']==binding and cp['scientific_only'] is True and cp['qualification_weights_used'] is False and pair(cp['checkpoint']) in final
        and set(cp['proof'])=={'model_state','optimizer_parameter_names','optimizer_state','position','rng_state','scheduler_state','scores','steps','training','trajectory'},'H4_FACTORED_ORIGINAL_FINAL_CURSOR')
    finalkeys=('scientific_plan','scientific_claim','scientific_terminal','admitted_policy','final_checkpoint_receipt','SCORE_target_certificate',
        *(n+s for n in ('FIT_PASS001','FIT_PASS002','SCORE') for s in ('_score','_prediction')))
    need(all(pair(inputs[prefix+k]) in final for k in finalkeys),'H4_FACTORED_ORIGINAL_FINAL_MEMBERS')
    closed={}
    for kind,name in _H4_ORIGINAL_CLOSED_READOUTS.items():
        refs={k:inputs[prefix+kind+'_'+k] for k in ('plan','claim','terminal','result')};d={k:documents[prefix+kind+'_'+k] for k in refs};g=policy[name.lower()]
        need(g['status']=='CLOSED_CONSUMED_COMPLETE' and d['plan']['name']==name and d['plan']['stage']==name.lower()
            and all(g[k]==refs[k] for k in refs)
            and all(type(g[k]) is int and g[k]==v for k,v in {'remaining_invocations':0,'max_invocations':1,'claimed_invocations':1,'completed_invocations':1}.items())
            and all(g[k] is False for k in ('execution_authorized','training_authorized','relaunch_authorized','TEST_authorized'))
            and d['claim']['plan']==d['terminal']['plan']==d['result']['plan']==refs['plan']
            and d['terminal']['claim']==d['result']['claim']==refs['claim'] and d['terminal']['result']==refs['result']
            and d['terminal']['status']=='COMPLETE' and type(d['terminal']['exit_code']) is int and d['terminal']['exit_code']==0
            and d['terminal']['test_data_used'] is False and d['result']['saved_scientific_plan']==binding
            and d['result']['saved_scientific_terminal']==inputs[prefix+'scientific_terminal'] and d['result']['saved_scientific_parent_status']=='FAILED_CONSUMED'
            and all(type(d['result'][k]) is int and d['result'][k]==0 for k in ('model_constructions','model_fits','NN_forwards','optimizer_updates','checkpoint_loads','normalization_fits','target_statistics_fits')),'H4_FACTORED_ORIGINAL_CLOSED_'+kind)
        for label in ('SOURCE','FINAL'):
            rec=documents[prefix+kind+'_'+label+'_receipt'];man=documents[prefix+kind+'_'+label+'_manifest'];bound={k:inputs[prefix+kind+'_'+label+'_'+k] for k in ('receipt','manifest')}
            need(g[label+'_backup_verified'] is True and g[label+'_backup']==bound and rec['plan']==man['plan']==refs['plan']
                and rec['label']==man['label']==label and rec['manifest_sha256']==bound['manifest']['sha256']
                and all(rec[k] is True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
                and type(rec['members_verified']) is int and rec['members_verified']==len(man['files']),'H4_FACTORED_ORIGINAL_CLOSED_PHYSICAL_'+kind+'_'+label)
            if label=='FINAL':need(all(pair(ref) in {(x['path'],x['sha256']) for x in man['files']} for ref in refs.values()),'H4_FACTORED_ORIGINAL_CLOSED_MEMBERS_'+kind)
        closed[kind]=d['result']
    need(inputs[prefix+'saved_result']==adopted['closed_saved_readout_result'] and inputs[prefix+'margin_result']==adopted['closed_FIT_margin_result']
        and closed['saved']['SCORE_certificate_reproduced_exactly'] is True and closed['margin']['saved_FIT_proper_reproduced_exactly'] is True,'H4_FACTORED_ORIGINAL_CLOSED_REPRODUCTION')
    model=original['metadata']['model_contract'];factory=documents[prefix+'factory_reference']
    need(model['contract_sha256']==adopted['original_model_contract_sha256'] and factory['model_contract']==model
        and inputs[prefix+'factory_reference']==adopted['original_factory_reference']
        and inputs[prefix+'INITIAL_score']==factory['initial_score']==adopted['original_INITIAL_score'],'H4_FACTORED_ORIGINAL_INITIAL')
    packets={}
    for name,ad in adopted['packets'].items():
        saved=documents[prefix+name+'_score'];pred=saved['prediction'];headers=pred['array_headers'];n=ad['rows']
        need(name in ('FIT_PASS001','FIT_PASS002','SCORE') and pred['model_function']==worker.H4_MODEL_FUNCTION
            and pred['model_contract_sha256']==model['contract_sha256'] and pred['rows']==n and pred['population_role']==ad['population_role']==('SCORE' if name=='SCORE' else 'FIT')
            and pred['arrays']==inputs[prefix+name+'_prediction']==ad['prediction'] and inputs[prefix+name+'_score']==ad['score'] and headers==ad['array_headers']
            and set(headers)==set(H4_FIT_PREDICTION_KEYS)
            and all(headers[k]['shape']==[n] and headers[k]['dtype']=='<i8' for k in ('issue_ns','source_rows'))
            and headers['h4_preference_logits']['shape']==[n,3] and headers['h4_preference_logits']['dtype']=='<f4'
            and headers['h4_preference_prediction_valid']['shape']==[n,1] and headers['h4_preference_prediction_valid']['dtype']=='|b1'
            and saved['state_RNG_modes_buffers_preserved'] is True and saved['full_state_before']==saved['full_state_after'],'H4_FACTORED_ORIGINAL_PACKET_'+name)
        reproduced=closed['saved']['H4_forecast_and_path_report']['proper'] if name=='SCORE' else closed['margin']['passes'][name]['proper']
        need(reproduced==saved['metrics'],'H4_FACTORED_ORIGINAL_PROPER_REPRODUCED_'+name)
        _npz_header_inventory(pred['arrays'],{k:(v['shape'],v['dtype']) for k,v in headers.items()},'H4_FACTORED_ORIGINAL_'+name)
        packets[name]={'arrays':pred['arrays'],'array_headers':headers,'score':inputs[prefix+name+'_score']}
    need(set(packets)=={'FIT_PASS001','FIT_PASS002','SCORE'} and len({v['arrays']['path'] for v in packets.values()})==3,'H4_FACTORED_ORIGINAL_THREE_PACKETS')
    need(inputs[prefix+'SCORE_target_certificate']==design['SCORE']['original_H4_projected_certificate'],'H4_FACTORED_ORIGINAL_RAM_ONLY_SCORE_CERTIFICATE')
    return {'predictions':packets,'model_contract':model,'SCORE_target_certificate':inputs[prefix+'SCORE_target_certificate'],
        'original_INITIAL_score':inputs[prefix+'INITIAL_score'],'original_factory_reference':inputs[prefix+'factory_reference'],
        'scientific_failed_terminal':inputs[prefix+'scientific_terminal'],'scientific_plan':binding,
        'closed_saved_readout_result':inputs[prefix+'saved_result'],'closed_FIT_margin_result':inputs[prefix+'margin_result'],
        'NPZ_archives':3,'selected_arrays':12,'old_weights_optimizer_RNG_loaded':False,'generic_failed_parent_relaxation':False}




H4_FIT_TARGET_ALIGNMENT_KIND = 'h4_fit_target_path_alignment'
H4_FIT_ALIGNMENT_DESIGN_REF = {'path': str(H4_SAVED_ROOT / 'H4_FIT_TARGET_PATH_ALIGNMENT_DESIGN_V002.json'),
    'sha256': '5fc02e3872bd732153d40f308618b65d348ac52606308ccf4f115787147160fd'}
H4_FIT_LEVEL_CLASS_DESIGN_REF = {'path': str(H4_SAVED_ROOT / 'H4_FIT_LEVEL_CLASS_PATH_DESIGN_001.json'),
    'sha256': 'c07591acd0685317054fa1dd319af0cae8f44f59cb3d408f430664d09ddb2869'}
H4_FIT_ALIGNMENT_LEVELS = {'path': '/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/RAW_001/F1_FIT_LEVELS.json',
    'sha256': '9feec8e9cc01de7566483f44b54f51ac491ecc5bcc377b75cddb624374bbc5a7'}
H4_FIT_ALIGNMENT_SOURCE_KEYS = ('issue_ns', 'source_rows', 'regression', 'regression_mask', 'regression_available_ns',
    'endpoint_ns', 'path_observed', 'path_mature', 'scale_known', 'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr',
    'mfe_bps', 'pre_mfe_mae_lower_bps', 'pre_mfe_mae_upper_bps')
H4_FIT_ALIGNMENT_DECODE = {'NPZ_archives': 2, 'selected_arrays': 20, 'FIT_source_npz_decodes': 1,
    'FIT_source_arrays_decoded': 15, 'FIT_target_npz_decodes': 1, 'FIT_target_arrays_decoded': 5, 'target_projections': 0}
H4_FIT_ALIGNMENT_INPUT_MAP = {'original_FIT_source_arrays': 'source_arrays', 'original_FIT_source_certificate': 'source_certificate',
    'original_source_schema': 'source_schema', 'existing_H4_FIT_targets': 'h4_fit_arrays', 'existing_H4_FIT_certificate': 'h4_fit_certificate',
    'existing_task_contract': 'task_contract', 'existing_FIT_prior': 'h4_fit_class_prior', 'existing_FIT_levels': 'fixed_levels'}


def _h4_fit_target_alignment_inputs(design):
    policy = json.loads(base.POLICY.read_text()); adopted = base.read(design); inputs = {'design': design}
    for name, stage in (('events', base.STAGE + '_events_001'), ('fit_data', H4_FIT_DATA_NAME.lower())):
        gate = policy[stage]; terminal = base.read(gate['terminal'])
        refs = {key: terminal[key] for key in ('plan', 'claim', 'result')}
        refs.update(terminal=gate['terminal'], source_qualification=gate['source_qualification'])
        refs.update({label + '_' + key: gate[label + '_backup'][key] for label in ('SOURCE', 'FINAL') for key in ('receipt', 'manifest')})
        inputs.update({name + '_' + key: value for key, value in refs.items()})
    gate = policy[base.STAGE + '_raw_001']; terminal = base.read(gate['terminal'])
    refs = {key: terminal[key] for key in ('plan', 'claim', 'result')}
    refs.update(terminal=gate['terminal'], source_qualification=gate['source_qualification'],
        SOURCE_receipt=gate['SOURCE_receipt'], SOURCE_manifest=base.ref(base.EVIDENCE / 'RAW_001_SOURCE_MANIFEST.json'))
    refs.update({'FINAL_' + key: gate['FINAL_backup'][key] for key in ('receipt', 'manifest')})
    inputs.update({'raw_' + key: value for key, value in refs.items()})
    raw = base.read(inputs['raw_result']); inputs['raw_phase_completion'] = raw['phase_completion']
    for key, value in H4_FIT_ALIGNMENT_INPUT_MAP.items(): inputs[value] = adopted['inputs'][key]
    inputs['full_axis_proof'] = base.read(inputs['fit_data_result'])['full_axis_proof']
    documents = {key: base.read(value) for key, value in inputs.items() if Path(value['path']).suffix == '.json'}
    return inputs, documents, policy


def build_h4_fit_target_alignment_plan(*, name, source_owners, design, source_commit=None):
    head = base.git('rev-parse', 'HEAD')
    need(type(name) is str and re.fullmatch(r'DIRECTION_H4_FIT_TARGET_ALIGNMENT_[0-9]{8}_(?!000)[0-9]{3}', name) is not None
         and source_commit in (None, head), 'H4_FIT_ALIGNMENT_NAME_SOURCE')
    inputs, documents, policy = _h4_fit_target_alignment_inputs(design)
    plan = {'schema_version': SCHEMA + '_plan', 'kind': H4_FIT_TARGET_ALIGNMENT_KIND, 'name': name, 'stage': name.lower(),
        'source_commit': head, 'source_owners': source_owners, 'output_root': str(H4_SAVED_ROOT / name), 'inputs': inputs,
        'parents': {role: {key: role + '_' + key for key in PARENT_KEYS} for role in ('events', 'fit_data')},
        'payloads': {key: {'input_key': key} for key in ('source_arrays', 'h4_fit_arrays')},
        'execution': EXECUTION, 'max_invocations': 1, 'limits': {'max_rows': 70579},
        'summary_quantiles': documents['design']['summary_quantiles'], 'decode_budget': dict(H4_FIT_ALIGNMENT_DECODE),
        **documents['design']['zero_authorities'], 'training_authorized': False, 'SCORE_read_allowed': False,
        'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False, 'model_or_threshold_selection': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False,
        'scope': 'Full original F1 FIT target/path alignment and existing fixed FIT levels; descriptive only, no forecast, projection, refit or decision rule.'}
    if inputs['design'] == H4_FIT_LEVEL_CLASS_DESIGN_REF: plan['level_class_intersections'] = True
    validate_h4_fit_target_alignment_plan(plan); validate_h4_fit_target_alignment_metadata(plan, policy, documents)
    return plan


def validate_h4_fit_target_alignment_plan(plan):
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == H4_FIT_TARGET_ALIGNMENT_KIND
         and re.fullmatch(r'DIRECTION_H4_FIT_TARGET_ALIGNMENT_[0-9]{8}_(?!000)[0-9]{3}', plan['name']) is not None
         and plan['stage'] == plan['name'].lower(), 'H4_FIT_ALIGNMENT_IDENTITY')
    need((plan['inputs']['design'] == H4_FIT_ALIGNMENT_DESIGN_REF and 'level_class_intersections' not in plan)
         or (plan['inputs']['design'] == H4_FIT_LEVEL_CLASS_DESIGN_REF and plan.get('level_class_intersections') is True),
         'H4_FIT_ALIGNMENT_EXACT_DESIGN_MODE')
    root = H4_SAVED_ROOT / plan['name']
    need(plan['output_root'] == str(root) and root.resolve() == root and plan['execution'] == EXECUTION
         and type(plan['max_invocations']) is int and plan['max_invocations'] == 1, 'H4_FIT_ALIGNMENT_EXECUTION')
    zero = ('model_fits', 'model_constructions', 'NN_forwards', 'optimizer_updates', 'checkpoint_loads', 'normalization_fits',
        'target_statistics_fits', 'feature_gathers', 'provider_calls', 'SCORE_payload_decodes', 'TEST_rows')
    need(all(type(plan[key]) is int and plan[key] == 0 for key in zero)
         and all(plan[key] is False for key in ('training_authorized', 'SCORE_read_allowed', 'TEST_read_allowed', 'M1_used', 'GC_used',
             'model_or_threshold_selection', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'H4_FIT_ALIGNMENT_ZERO_AUTHORITY')
    need({SELF_PATH, SELF_TEST, 'gx1/audit/native_m5_full_direction_study_v1.py', 'gx1/audit/native_ta_feature_evidence_v1.py',
          'tests/test_native_ta_feature_evidence_v1.py', 'gx1/audit/native_m5_price_path_research_v1.py'} <= set(plan['source_owners'])
         and plan['limits'] == {'max_rows': 70579} and type(plan['limits']['max_rows']) is int
         and plan['summary_quantiles'] == ACT_QUANTILES and plan['decode_budget'] == H4_FIT_ALIGNMENT_DECODE
         and all(type(value) is int for value in plan['decode_budget'].values()), 'H4_FIT_ALIGNMENT_SCOPE')
    keys = {'source_arrays', 'h4_fit_arrays'}
    need(set(plan['payloads']) == keys and all(value == {'input_key': key} for key, value in plan['payloads'].items())
         and {key for key, value in plan['inputs'].items() if Path(value['path']).suffix == '.npz'} == keys
         and all(Path(value['path']).suffix in ('.npz', '.json') for value in plan['inputs'].values())
         and len({plan['inputs'][key]['path'] for key in keys}) == 2
         and plan['parents'] == {role: {key: role + '_' + key for key in PARENT_KEYS} for role in ('events', 'fit_data')},
         'H4_FIT_ALIGNMENT_EXACT_TWO_PAYLOADS')


def validate_h4_fit_target_alignment_metadata(plan, policy, documents):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    inputs = plan['inputs']; design = documents['design']; work = policy['current_work'][WORK_KEY]
    original = work['next_FIT_target_path_alignment_diagnosis']; intersections = inputs['design'] == H4_FIT_LEVEL_CLASS_DESIGN_REF
    scoped = work['next_FIT_level_class_path_intersection_diagnosis'] if intersections else original
    need(((inputs['design'] == H4_FIT_ALIGNMENT_DESIGN_REF and 'level_class_intersections' not in plan
             and design['schema_version'] == 'gx1_H4_FIT_target_path_alignment_design_v1')
          or (intersections and plan.get('level_class_intersections') is True
             and design['schema_version'] == 'gx1_H4_FIT_level_class_path_intersections_design_v1'
             and design['extends_completed_design'] == H4_FIT_ALIGNMENT_DESIGN_REF == original['design']
             and design['reason_review'] == scoped['reason_review']))
         and inputs['design'] == scoped['design'] and design['inputs'] == original['inputs']
         and design['status'] == 'ADOPTED_SOURCE_QUALIFICATION_ONLY_NO_PLAN_ADMISSION'
         and design['execution'] == EXECUTION and design['summary_quantiles'] == ACT_QUANTILES
         and design['decode_budget'] == H4_FIT_ALIGNMENT_DECODE
         and design['source_keys'] == list(H4_FIT_ALIGNMENT_SOURCE_KEYS) and design['target_keys'] == list(H4_FIT_TARGET_KEYS)
         and all(type(value) is int and value == 0 and plan[key] == value for key, value in design['zero_authorities'].items())
         and all(design[key] is False for key in ('execution_authorized', 'training_authorized', 'model_or_threshold_selection', 'SCORE_read_allowed', 'TEST_authorized'))
         and all(inputs[value] == design['inputs'][key] for key, value in H4_FIT_ALIGNMENT_INPUT_MAP.items()),
         'H4_FIT_ALIGNMENT_ADOPTED_DESIGN')
    # The original RAW gate has a historical singular SOURCE receipt and no
    # claim field. Its existing closed-evidence owner retains that exact format.
    raw, raw_plan, raw_refs, raw_files = base._closed_evidence('RAW_001', 'raw', base.STAGE + '_raw_001')
    need(all(inputs['raw_' + key] == value for key, value in raw_refs.items())
         and raw == documents['raw_result'] and raw_plan == documents['raw_plan'], 'H4_FIT_ALIGNMENT_RAW_PARENT')
    raw_gate = policy[base.STAGE + '_raw_001']; receipt, manifest = documents['raw_SOURCE_receipt'], documents['raw_SOURCE_manifest']
    source_pairs = {(v['path'], v['sha256']) for v in manifest['files']}
    need(raw_gate['SOURCE_backup_verified'] is True and raw_gate['SOURCE_receipt'] == inputs['raw_SOURCE_receipt']
         and receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == inputs['raw_plan']
         and receipt['manifest_sha256'] == inputs['raw_SOURCE_manifest']['sha256']
         and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
         and receipt['members_verified'] == len(manifest['files'])
         and all((inputs[key]['path'], inputs[key]['sha256']) in source_pairs for key in ('raw_plan', 'raw_source_qualification'))
         and raw['phase_completion'] == inputs['raw_phase_completion']
         and raw_files[inputs['raw_phase_completion']['path']]['sha256'] == inputs['raw_phase_completion']['sha256'],
         'H4_FIT_ALIGNMENT_RAW_SOURCE')
    parent_inputs = {key: value for key, value in inputs.items() if key != 'design' and not key.startswith('raw_')}
    worker.parent_metadata_witness(parent_inputs, plan['parents'], documents, policy)
    need(all(documents[role + '_source_qualification']['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS' for role in ('events', 'raw', 'fit_data')),
         'H4_FIT_ALIGNMENT_QUALIFIED_PARENTS')
    events, data_result, data_plan = documents['events_result'], documents['fit_data_result'], documents['fit_data_plan']
    fit = events['folds']['F1']['populations']['fit']; event_plan = documents['events_plan']
    need(event_plan['kind'] == 'events' and event_plan['name'] == 'EVENTS_001' and data_plan['name'] == H4_FIT_DATA_NAME
         and data_plan['kind'] == data_result['kind'] == 'h4_preference_fit_data' and data_result['complete'] is True
         and all(data_result[output] == inputs[key] for key, output in H4_FIT_OUTPUTS.items())
         and fit['arrays'] == inputs['source_arrays'] and fit['certificate'] == inputs['source_certificate']
         and fit['model_schema'] == events['folds']['F1']['model_schema'] == inputs['source_schema']
         and data_plan['inputs']['fit_arrays'] == inputs['source_arrays'] and data_plan['inputs']['fit_certificate'] == inputs['source_certificate']
         and data_plan['inputs']['source_schema'] == inputs['source_schema'], 'H4_FIT_ALIGNMENT_ORIGINAL_DATA')
    cert, task, target, prior, axis, schema, levels = (documents[k] for k in
        ('source_certificate', 'task_contract', 'h4_fit_certificate', 'h4_fit_class_prior', 'full_axis_proof', 'source_schema', 'fixed_levels'))
    need(cert['arrays'] == inputs['source_arrays'] and cert['model_schema'] == inputs['source_schema']
         and cert['fold_id'] == task['fold_id'] == target['fold_id'] == 'F1'
         and cert['population_role'] == task['population_role'] == target['population_role'] == 'FIT'
         and cert['rows'] == task['rows'] == target['rows'] == prior['rows'] == axis['FIT_rows'] == 70579
         and cert['upper_ns'] == task['fit_cutoff_ns'] == target['fit_cutoff_ns'] == prior['fit_cutoff_ns'] == axis['fit_cutoff_ns'] == 1640995200000000000
         and cert['lower_ns'] == task['lower_ns'] == 1609459200000000000
         and all(target[k] == prior[k] == axis[k] == value for k, value in {'known_rows': 60215, 'unknown_rows': 10364, 'class_counts': [15176, 15959, 29080]}.items())
         and target['common_known_mask_sha256'] == prior['common_known_mask_sha256'] == axis['common_known_mask_sha256']
         and axis['plan'] == inputs['fit_data_plan'] and all(axis[output] == inputs[key] for key, output in
             {'h4_fit_arrays': 'arrays', 'task_contract': 'task_contract', 'h4_fit_certificate': 'target_certificate', 'h4_fit_class_prior': 'class_prior'}.items())
         and all(cert[k] == task[k] == target[k] == prior[k] == axis[k] for k in ('issue_ns_sha256', 'source_rows_sha256'))
         and all(doc['source_arrays'] == inputs['source_arrays'] and doc['source_certificate'] == inputs['source_certificate']
             and doc['source_schema'] == inputs['source_schema'] for doc in (task, target, prior, axis))
         and task['contract_sha256'] == target['task_contract_sha256'] == prior['task_contract_sha256']
         and target['contract_sha256'] == prior['target_certificate_sha256'] and prior['task_contract'] == inputs['task_contract']
         and schema['contract_sha256'] == cert['target_contract_sha256'] == task['original_target_contract_sha256'] == target['original_target_contract_sha256'] == prior['original_target_contract_sha256']
         and schema['base_target_contract_sha256'] == task['issue_path_contract_sha256'] == events['target_contract']['contract_sha256']
         and cert['raw_parent'] == event_plan['inputs']['raw_parent'] == inputs['raw_phase_completion']
         and cert['M1_used'] is False and cert['TEST_rows'] == task['TEST_rows'] == target['TEST_rows'] == prior['TEST_rows'] == 0,
         'H4_FIT_ALIGNMENT_FULL_FIT_IDENTITY')
    population = design['FIT_population']
    need(population == {'rows': 70579, 'known_rows': 60215, 'UNKNOWN_rows': 10364, 'class_counts': [15176, 15959, 29080],
        'lower_ns': cert['lower_ns'], 'upper_ns': cert['upper_ns'], 'timeframe': 'H4', 'timeframe_index': 3,
        'issue_relative_horizon_seconds': 14400, 'source_bar_seconds': 300}, 'H4_FIT_ALIGNMENT_DESIGN_POPULATION')
    need(design['fixed_levels']['reference'] == inputs['fixed_levels']
         and design['fixed_levels']['H4_levels_atr'] == levels['levels_atr'][3]
         and inputs['fixed_levels'] == H4_FIT_ALIGNMENT_LEVELS == cert['levels'] == schema['levels']
         == raw['folds']['F1']['levels'] == events['folds']['F1']['levels'] == event_plan['inputs']['F1_fit_levels']
         and levels['fold_id'] == 'F1' and levels['fit_cutoff_ns'] == cert['upper_ns']
         and levels['fit_issue_ns_sha256'] == cert['issue_ns_sha256'] and levels['fit_source_rows_sha256'] == cert['source_rows_sha256']
         and levels['quantiles'] == [.25, .5, .75, .9] and levels['level_names'] == ['q25', 'q50', 'q75', 'q90']
         and levels['timeframes'] == schema['timeframes'] == ['M5', 'M15', 'H1', 'H4', 'D1']
         and levels['side_order'] == schema['side_order'] == ['UP', 'DOWN'], 'H4_FIT_ALIGNMENT_FROZEN_LEVELS')
    need(tuple(worker.H4_SCI_SOURCE_KEYS) == H4_FIT_ALIGNMENT_SOURCE_KEYS
         and set(H4_FIT_ALIGNMENT_SOURCE_KEYS) <= set(cert['array_headers']) and set(target['array_headers']) == set(H4_FIT_TARGET_KEYS)
         and all(cert['array_headers'][key]['shape'][0] == 70579 for key in H4_FIT_ALIGNMENT_SOURCE_KEYS)
         and all(target['array_headers'][key]['shape'][0] == 70579 for key in H4_FIT_TARGET_KEYS)
         and all(all(cert['array_headers'][key][field] == target['array_headers'][key][field] for field in ('shape', 'dtype', 'sha256'))
             for key in ('issue_ns', 'source_rows')), 'H4_FIT_ALIGNMENT_ARRAY_HEADERS')


def load_h4_fit_target_alignment_packets(plan, documents):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    source = worker._h4_scientific_views(plan['inputs']['source_arrays'], documents['source_certificate']['array_headers'], H4_FIT_ALIGNMENT_SOURCE_KEYS)
    target = worker._h4_scientific_views(plan['inputs']['h4_fit_arrays'], documents['h4_fit_certificate']['array_headers'], H4_FIT_TARGET_KEYS)
    return {'source': source, 'targets': target, 'decode_counts': {'NPZ_archives': 2, 'selected_arrays': len(source) + len(target),
        'FIT_source_npz_decodes': 1, 'FIT_source_arrays_decoded': len(source), 'FIT_target_npz_decodes': 1,
        'FIT_target_arrays_decoded': len(target), 'target_projections': 0}}


def report_h4_fit_target_alignment(plan, documents, packets):
    from gx1.audit.native_ta_feature_evidence_v1 import review_h4_fit_target_path_alignment
    need(packets['decode_counts'] == plan['decode_budget'], 'H4_FIT_ALIGNMENT_ACTUAL_COUNTS')
    keys = {'design': 'design', 'source_arrays': 'source_arrays', 'source_certificate': 'source_certificate', 'source_schema': 'source_schema',
        'fit_task_contract': 'task_contract', 'fit_target_certificate': 'h4_fit_certificate', 'fit_class_prior': 'h4_fit_class_prior', 'fixed_levels': 'fixed_levels'}
    provenance = {key: plan['inputs'][value] for key, value in keys.items()}
    output = review_h4_fit_target_path_alignment(source_arrays=packets['source'],
        source_array_headers={key: documents['source_certificate']['array_headers'][key] for key in H4_FIT_ALIGNMENT_SOURCE_KEYS},
        source_certificate=documents['source_certificate'], source_schema=documents['source_schema'], targets=packets['targets'],
        target_certificate=documents['h4_fit_certificate'], fit_task_contract=documents['task_contract'], fit_class_prior=documents['h4_fit_class_prior'],
        fixed_levels=documents['fixed_levels'], fixed_quantiles=plan['summary_quantiles'], provenance=provenance, max_rows=plan['limits']['max_rows'],
        **({'level_class_intersections': True} if plan.get('level_class_intersections') is True else {}))
    return {**output, 'counts': packets['decode_counts'], 'model_constructions': 0, 'checkpoint_loads': 0, 'normalization_fits': 0,
        'target_statistics_fits': 0, 'SCORE_payload_decodes': 0, 'target_projections': 0}

# BEGIN GX1 H4 SAVED STABILITY READOUT 20261205
H4_STABILITY_KIND = 'h4_saved_stability_readout'
H4_STABILITY_DESIGN = {
    'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_STABILITY_DESIGN_20261205_001.json',
    'sha256':'23bb553dd77ca75583f9123edb8886b9c88d6611bdc7240a90570a1145049614'}
H4_STABILITY_EXECUTION = {'class':'audit','device':'cpu','memory':'4G','swap':'512M','internal_seconds':900}
H4_STABILITY_DECODE = {'NPZ_archives':6,'selected_arrays':26,'prediction_archives':4,
    'prediction_arrays':16,'target_archives':2,'target_arrays':10}
H4_STABILITY_PRED_KEYS = ('issue_ns','source_rows','h4_preference_component_logits','h4_preference_prediction_valid')
H4_STABILITY_TARGET_KEYS = ('issue_ns','source_rows','preference_class','preference_mask','preference_available_ns')
H4_STABILITY_ZERO = {'model_fits':0,'model_constructions':0,'NN_forwards':0,'optimizer_updates':0,
    'normalization_fits':0,'target_statistics_fits':0,'feature_gathers':0,'feature_archive_loads':0,
    'provider_loads':0,'state_loads':0,'checkpoint_loads':0,'target_projections':0,'TEST_rows':0,
    'training_authorized':False,'model_or_threshold_selection':False,'TEST_read_allowed':False,
    'M1_used':False,'GC_used':False,'Entry_Exit_broker_orders_spending_promotion_authority':False}
H4_STABILITY_SOURCES = (
    SELF_PATH,SELF_TEST,'gx1/audit/native_m5_price_path_readout_v1.py','tests/test_native_m5_price_path_readout_v1.py',
    'gx1/audit/native_ta_feature_evidence_v1.py','tests/test_native_ta_feature_evidence_v1.py',
    'gx1/audit/native_future_state_accuracy_bias_metrics_v1.py','tests/test_native_future_state_accuracy_bias_metrics_v1.py',
    'gx1/audit/native_m5_price_path_research_v1.py','tests/test_native_m5_price_path_research_v1.py',
    'gx1/contracts/immutable_event_authority_v1.py','tests/test_immutable_event_authority_v1.py',
    'gx1/contracts/gx1_capped_execution_v1.py','tests/test_gx1_capped_execution.py',
    'scripts/gx1_capped_run.sh','tests/test_gx1_capped_run_contract.py','gx1/contracts/native_m5_direction_io_firewall_v1.py')


def h4_stability_source_scope():
    return {key:base.sha(base.REPO/key) for key in H4_STABILITY_SOURCES}


def _h4_stability_design(binding):
    from gx1.audit.native_m5_price_path_readout_v1 import h4_stability_method_protocol
    need(binding == H4_STABILITY_DESIGN,'H4_STABILITY_EXACT_DESIGN')
    design = base.read(binding)
    need(design['schema_version'] == 'gx1_H4_saved_stability_design_v1'
         and design['status'] == 'ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION' and design['kind'] == H4_STABILITY_KIND
         and design['execution'] == H4_STABILITY_EXECUTION and design['decode_budget'] == H4_STABILITY_DECODE
         and design['zero_authorities'] == H4_STABILITY_ZERO and design['execution_authorized'] is False
         and design['whole_project_goal_complete'] is False
         and design['population_rows'] == {'FIT':34926,'CONTROL':35653}
         and design['method_protocol'] == h4_stability_method_protocol()
         and set(design['parents']) == {'linear','native','temporal_data'}
         and all(set(v) == {*PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest'} for v in design['parents'].values()),
         'H4_STABILITY_ADOPTED_SCOPE')
    policy = json.loads(base.POLICY.read_text())
    need(policy['current_work'][WORK_KEY]['next_H4_stability_diagnosis']['design'] == binding,'H4_STABILITY_POLICY_DESIGN')
    return design


def _h4_stability_packet_path(model,population):
    return ['FIT_prediction' if population == 'FIT' else 'CONTROL_prediction'] if model == 'linear' else (
        ['FIT_predictions','FIT_PASS002'] if population == 'FIT' else ['CONTROL_predictions'])


def build_h4_stability_plan(*,name,source_owners,design=H4_STABILITY_DESIGN,source_commit=None):
    head = base.git('rev-parse','HEAD')
    need(type(name) is str and re.fullmatch(r'DIRECTION_H4_STABILITY_[0-9]{8}_(?!000)[0-9]{3}',name) is not None
         and source_commit in (None,head),'H4_STABILITY_NAME_SOURCE')
    spec = _h4_stability_design(design)
    need(type(source_owners) is dict and source_owners == h4_stability_source_scope(),'H4_STABILITY_MINIMAL_SOURCE_SCOPE')
    inputs = {'design':design,'temporal_manifest':spec['temporal_manifest'],'fit_class_prior':spec['fit_class_prior'],
        'task_contract':spec['task_contract']};parents = {};payloads = {}
    for role,refs in spec['parents'].items():
        inputs.update({role+'_'+k:v for k,v in refs.items()})
        parents[role] = {k:role+'_'+k for k in PARENT_KEYS}
    for population in ('FIT','CONTROL'):
        key = population.lower()+'_labels';certificate = population.lower()+'_certificate'
        inputs[key] = spec['targets_by_population'][population]['arrays']
        inputs[certificate] = spec['targets_by_population'][population]['certificate']
        payloads[key] = {'input_key':key,'metadata_key':certificate,'headers_path':['array_headers']}
        for model in ('linear','native'):
            key = model+'_'+population.lower()
            inputs[key] = spec['predictions_by_model_population'][model][population]
            payloads[key] = {'input_key':key,'metadata_key':model+'_result',
                'headers_path':_h4_stability_packet_path(model,population)+['array_headers']}
    plan = {'schema_version':SCHEMA+'_plan','kind':H4_STABILITY_KIND,'name':name,'stage':name.lower(),
        'source_commit':head,'source_owners':source_owners,'output_root':str(H4_SAVED_ROOT/name),'inputs':inputs,
        'parents':parents,'payloads':payloads,'execution':dict(H4_STABILITY_EXECUTION),'max_invocations':1,
        'population_rows':dict(spec['population_rows']),'decode_budget':dict(H4_STABILITY_DECODE),**H4_STABILITY_ZERO,
        'whole_project_goal_complete':False}
    validate_h4_stability_plan(plan)
    documents = {k:base.read(v) for k,v in inputs.items() if Path(v['path']).suffix == '.json'}
    validate_h4_stability_metadata(plan,json.loads(base.POLICY.read_text()),documents)
    return plan


def validate_h4_stability_plan(plan):
    need(plan['schema_version'] == SCHEMA+'_plan' and plan['kind'] == H4_STABILITY_KIND
         and re.fullmatch(r'DIRECTION_H4_STABILITY_[0-9]{8}_(?!000)[0-9]{3}',plan['name']) is not None
         and plan['stage'] == plan['name'].lower() and plan['output_root'] == str(H4_SAVED_ROOT/plan['name'])
         and Path(plan['output_root']).resolve() == Path(plan['output_root'])
         and plan['execution'] == H4_STABILITY_EXECUTION and type(plan['max_invocations']) is int and plan['max_invocations'] == 1,
         'H4_STABILITY_PLAN_SCOPE')
    need(set(plan['source_owners']) == set(H4_STABILITY_SOURCES)
         and plan['population_rows'] == {'FIT':34926,'CONTROL':35653} and plan['decode_budget'] == H4_STABILITY_DECODE
         and all(type(plan['decode_budget'][k]) is int for k in H4_STABILITY_DECODE)
         and all(type(plan.get(k)) is type(v) and plan[k] == v for k,v in H4_STABILITY_ZERO.items())
         and plan['whole_project_goal_complete'] is False,'H4_STABILITY_ZERO_AUTHORITY')
    payloads = {population.lower()+'_labels' for population in ('FIT','CONTROL')}
    payloads |= {model+'_'+population.lower() for model in ('linear','native') for population in ('FIT','CONTROL')}
    need(set(plan['payloads']) == payloads and set(plan['parents']) == {'linear','native','temporal_data'}
         and all(keys == {k:role+'_'+k for k in PARENT_KEYS} for role,keys in plan['parents'].items())
         and {k for k,v in plan['inputs'].items() if Path(v['path']).suffix == '.npz'} == payloads
         and all(Path(v['path']).suffix in ('.json','.npz') for v in plan['inputs'].values())
         and len({plan['inputs'][k]['path'] for k in payloads}) == 6
         and all(set(v) == {'input_key','metadata_key','headers_path'} and v['input_key'] == k
             and v['metadata_key'] in plan['inputs'] and type(v['headers_path']) is list for k,v in plan['payloads'].items()),
         'H4_STABILITY_SIX_ONLY_PAYLOADS')


def _h4_stability_parent_members(plan,policy,documents):
    # Reuse exact FINAL ancestry first, then authenticate original SOURCE too.
    direct = {v for keys in plan['parents'].values() for v in keys.values()}
    validate_parents({'parents':plan['parents'],'inputs':{k:plan['inputs'][k] for k in direct}},policy,documents)
    members = set();exempt = set(direct)
    for role,keys in plan['parents'].items():
        parent = documents[keys['plan']];gate = policy[parent['stage']]
        refs = {k:plan['inputs'][role+'_SOURCE_'+k] for k in ('receipt','manifest')}
        receipt,manifest = (documents[role+'_SOURCE_'+k] for k in ('receipt','manifest'))
        need(gate.get('SOURCE_backup_verified') is True and gate.get('SOURCE_backup') == refs
             and receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == plan['inputs'][keys['plan']]
             and receipt['manifest_sha256'] == refs['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
             and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']),
             'H4_STABILITY_ORIGINAL_SOURCE')
        source_members = {(v['path'],v['sha256']) for v in manifest['files']}
        need((plan['inputs'][keys['plan']]['path'],plan['inputs'][keys['plan']]['sha256']) in source_members,
             'H4_STABILITY_SOURCE_PLAN_MEMBER')
        members.update(source_members)
        members.update((v['path'],v['sha256']) for v in documents[keys['FINAL_manifest']]['files'])
        exempt.update(role+'_SOURCE_'+k for k in ('receipt','manifest'))
    for key,binding in plan['inputs'].items():
        need(key in exempt or key == 'design' and binding == H4_STABILITY_DESIGN
             or (binding['path'],binding['sha256']) in members,'H4_STABILITY_WITNESSED_INPUT:'+key)


def validate_h4_stability_metadata(plan,policy,documents):
    spec = _h4_stability_design(plan['inputs']['design'])
    _h4_stability_parent_members(plan,policy,documents)
    need(all({k:plan['inputs'][role+'_'+k] for k in refs} == refs for role,refs in spec['parents'].items())
         and all(plan['inputs'][k] == spec[k] for k in ('temporal_manifest','fit_class_prior','task_contract')),
         'H4_STABILITY_EXACT_PARENT_BINDINGS')
    manifest = documents['temporal_manifest'];task = documents['task_contract'];prior = documents['fit_class_prior']
    need(manifest['task_contract'] == plan['inputs']['task_contract'] and manifest['H4_fit_class_prior'] == plan['inputs']['fit_class_prior']
         and task['contract_sha256'] == prior['task_contract_sha256'] and prior['task_contract'] == plan['inputs']['task_contract']
         and prior['rows'] == plan['population_rows']['FIT'],'H4_STABILITY_SAME_FROZEN_TASK_PRIOR')
    for population,slot in (('FIT','fit'),('CONTROL','score')):
        key = population.lower()+'_labels';certificate_key = population.lower()+'_certificate'
        cert = documents[certificate_key];descriptor = manifest[slot];n = plan['population_rows'][population]
        need(plan['inputs'][key] == spec['targets_by_population'][population]['arrays'] == descriptor['arrays']
             and plan['inputs'][certificate_key] == spec['targets_by_population'][population]['certificate'] == descriptor['certificate']
             and cert['population_role'] == population and cert['rows'] == n and cert['task_contract_sha256'] == task['contract_sha256']
             and set(cert['array_headers']) == set(H4_STABILITY_TARGET_KEYS),'H4_STABILITY_CACHED_LABEL_IDENTITY')
        for field,header in cert['array_headers'].items():
            need(header['shape'] == [n] and header['dtype'] == ('|b1' if field == 'preference_mask' else '<i8'),
                 'H4_STABILITY_LABEL_HEADER')
        headers = {}
        for model in ('linear','native'):
            key = model+'_'+population.lower();packet = at(documents[model+'_result'],_h4_stability_packet_path(model,population))
            need(packet['arrays'] == plan['inputs'][key] == spec['predictions_by_model_population'][model][population]
                 and packet['rows'] == n and packet['task_contract'] == plan['inputs']['task_contract']
                 and packet['fit_class_prior'] == plan['inputs']['fit_class_prior']
                 and set(packet['array_headers']) == set(H4_STABILITY_PRED_KEYS),'H4_STABILITY_SAVED_PACKET')
            header = packet['array_headers'];headers[model] = header
            for field in ('issue_ns','source_rows'):
                need(header[field] == cert['array_headers'][field],'H4_STABILITY_PAIRED_CLOCK_SOURCE')
            need(header['h4_preference_component_logits']['shape'] == [n,2]
                 and header['h4_preference_component_logits']['dtype'] == '<f4'
                 and header['h4_preference_prediction_valid']['shape'] == [n,1]
                 and header['h4_preference_prediction_valid']['dtype'] == '|b1','H4_STABILITY_PRIMITIVE_HEADERS')
        need(headers['linear']['h4_preference_prediction_valid'] == headers['native']['h4_preference_prediction_valid'],
             'H4_STABILITY_SAME_VALID_SUPPORT')


def _h4_stability_execution_proof():
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_audit_execution,require_capped_lock_ancestry
    proof = require_capped_cpu_audit_execution()
    need(proof['memory_max'] == proof['memory_high'] == 4*1024**3 and proof['swap'] == 512*1024**2
         and proof['pids'] == 64 and proof['cpu_affinity'] == list(range(8)) and proof['numerical_threads'] == 1,
         'H4_STABILITY_EXACT_AUDIT_LIMITS')
    return {**proof,'lock':require_capped_lock_ancestry()}


def report_h4_stability(plan,documents,packets):
    from gx1.audit.native_m5_price_path_readout_v1 import h4_saved_stability_evidence,h4_stability_method_protocol
    import hashlib
    predictions = {model:{population:packets[model+'_'+population.lower()] for population in ('FIT','CONTROL')}
        for model in ('linear','native')}
    targets = {population:packets[population.lower()+'_labels'] for population in ('FIT','CONTROL')}
    counts = {'NPZ_archives':len(packets),'selected_arrays':sum(len(v) for v in packets.values()),
        'prediction_archives':4,'prediction_arrays':sum(len(v) for p in predictions.values() for v in p.values()),
        'target_archives':2,'target_arrays':sum(len(v) for v in targets.values())}
    need(counts == plan['decode_budget'],'H4_STABILITY_ACTUAL_DECODE_COUNTS')
    provenance = {'design':plan['inputs']['design'],'temporal_manifest':plan['inputs']['temporal_manifest'],
        'task_contract':plan['inputs']['task_contract'],'fit_class_prior':plan['inputs']['fit_class_prior'],
        'parent_results':{role:plan['inputs'][keys['result']] for role,keys in plan['parents'].items()},
        'payloads':{k:plan['inputs'][k] for k in plan['payloads']}}
    output = h4_saved_stability_evidence(predictions_by_model_population=predictions,targets_by_population=targets,
        fit_class_prior=documents['fit_class_prior'],provenance=provenance)
    need(output['method_protocol'] == documents['design']['method_protocol'] == h4_stability_method_protocol()
         and output['contract_sha256'] == hashlib.sha256(json.dumps({k:v for k,v in output.items() if k != 'contract_sha256'},
             sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'H4_STABILITY_UNMODIFIED_SEALED_REPORT')
    return {'stability_report':output,'decode_counts':counts,'zero_work':{k:v for k,v in H4_STABILITY_ZERO.items() if type(v) is int},
        'model_constructions':0,'checkpoint_loads':0,'normalization_fits':0,'target_statistics_fits':0,
        'provider_loads':0,'state_loads':0,'target_projections':0,'feature_archive_loads':0}
def h4_stability_source_bridge(source=None):
    """Reconstruct the entire qualified legacy owner with exact opt-in reversal."""
    import ast
    import hashlib
    source = (base.REPO/SELF_PATH).read_text() if source is None else source
    begin = '# BEGIN GX1 H4 SAVED STABILITY READOUT 20261205\n'
    end = '# END GX1 H4 SAVED STABILITY READOUT 20261205\n\n'
    need(source.count(begin) == source.count(end) == 1,'H4_STABILITY_BRIDGE_MARKERS')
    start = source.index(begin);stop = source.index(end)+len(end)
    block = source[start:stop]
    expected = {'H4_STABILITY_KIND','H4_STABILITY_DESIGN','H4_STABILITY_EXECUTION','H4_STABILITY_DECODE',
        'H4_STABILITY_PRED_KEYS','H4_STABILITY_TARGET_KEYS','H4_STABILITY_ZERO','H4_STABILITY_SOURCES',
        'h4_stability_source_scope','_h4_stability_design','_h4_stability_packet_path','build_h4_stability_plan',
        'validate_h4_stability_plan','_h4_stability_parent_members','validate_h4_stability_metadata',
        '_h4_stability_execution_proof','report_h4_stability','h4_stability_source_bridge'}
    nodes = ast.parse(block).body
    names = [v.name if isinstance(v,ast.FunctionDef) else v.targets[0].id
        if isinstance(v,ast.Assign) and len(v.targets) == 1 and isinstance(v.targets[0],ast.Name) else None for v in nodes]
    need(len(names) == len(expected) and set(names) == expected,'H4_STABILITY_BRIDGE_ADDITIVE_SCOPE')
    rebuilt = source[:start]+source[stop:]
    changes = [
        ("    if plan.get('kind') == H4_STABILITY_KIND:\n        return validate_h4_stability_plan(plan)\n",''),
        ("    if plan.get('kind') == H4_STABILITY_KIND:\n        validate_h4_stability_metadata(plan,policy,documents)\n        rebuilt = build_h4_stability_plan(name=plan['name'],source_owners=plan['source_owners'],\n            design=plan['inputs']['design'],source_commit=plan['source_commit'])\n        need(plan == rebuilt,'H4_STABILITY_CANONICAL_PLAN')\n        return plan,binding,policy_ref,documents,guard\n",''),
        ("    if plan.get('kind') == H4_STABILITY_KIND:\n        return report_h4_stability(plan,documents,packets)\n",''),
        ("    header = base.read({'path':str(path),'sha256':sha256})\n    execution = _h4_stability_execution_proof() if header.get('kind') == H4_STABILITY_KIND else require_capped_cpu_research_producer_execution()\n",
         '    execution = require_capped_cpu_research_producer_execution()\n')]
    for new,old in changes:
        need(rebuilt.count(new) == 1,'H4_STABILITY_BRIDGE_EXACT_CALLSITE')
        rebuilt = rebuilt.replace(new,old,1)
    qualified = base.git('show','20e642e698938812c06284fc05c1d4ee6bf758e2:'+SELF_PATH)+'\n'
    need(rebuilt == qualified,'H4_STABILITY_BRIDGE_LEGACY_BYTES')
    digest = lambda value:hashlib.sha256(value.encode()).hexdigest()
    return {'qualified_commit':'20e642e698938812c06284fc05c1d4ee6bf758e2','source_sha256':digest(source),
        'qualified_source_sha256':digest(qualified),'reconstructed_source_sha256':digest(rebuilt),
        'additive_block_sha256':digest(block),'exact_opt_in_callsites':len(changes),'legacy_bytes_identical':True}


# END GX1 H4 SAVED STABILITY READOUT 20261205

if __name__ == '__main__':
    main()
