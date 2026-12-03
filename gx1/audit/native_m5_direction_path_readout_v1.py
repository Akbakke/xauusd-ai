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

if __name__ == '__main__':
    main()
