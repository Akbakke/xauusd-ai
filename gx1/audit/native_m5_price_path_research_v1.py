"""One-shot native M5 price-path qualification; no Entry or trading authority.

The new target is an opt-in research companion to the preserved state task.
Every real-data action requires its exact source-bound plan and policy gate.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from types import MappingProxyType

import numpy as np

REPO = Path('/home/andre2/src/GX1_CURRENT')
EVIDENCE = Path('/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001')
PREFIX = Path('/home/andre2/GX1_RUNS/NATIVE_TA_OOF_PREFIX_DATA_20261201_001')
POLICY = REPO / 'NEXT_RUN_POLICY.json'
REFERENCE_HEAD = 'dfd7715948adb6856049ed174a6a1f7bc610dd91'
REFERENCE_PLAN = REPO / 'configs/research/NATIVE_TA_OOF_F4_O_PASS2_20261201_001.json'
RAW_RESULT = Path('/home/andre2/GX1_RUNS/NATIVE_M5_BAR_DIRECTION_TARGETS_20261119_003/RESULT.json')
STAGE = 'native_m5_price_path_research_20261202_001'
BATCH_ROWS = 96  # Reuse the qualified native OOF recipe's batch size.
QUALIFICATION_SECONDS = 900  # Existing native technical-qualification bound.
CLOSED_FLAGS = ('training_enabled', 'full_epoch_training_allowed', 'full_val_allowed',
                'native_launch_authorized', 'native_training_enabled', 'exit_training_and_evaluation_this_wave')
NEW_SOURCES = ('gx1/audit/native_m5_price_path_research_v1.py',
               'gx1/models/native_m5_price_path_research_v1.py',
               'gx1/audit/native_ta_feature_evidence_v1.py',
               'tests/test_native_m5_issue_path_targets_v1.py',
               'tests/test_native_m5_price_path_research_models_v1.py',
               'tests/test_native_ta_feature_evidence_v1.py',
               'tests/test_native_m5_price_path_research_v1.py',
               'gx1/audit/native_m5_price_path_dataset_v1.py',
               'tests/test_native_m5_price_path_dataset_v1.py',
               'gx1/audit/native_m5_price_path_model_study_v1.py',
               'tests/test_native_m5_price_path_model_study_v1.py',
               'gx1/audit/native_m5_price_path_readout_v1.py',
               'tests/test_native_m5_price_path_readout_v1.py')


def need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_PATH_RESEARCH_' + reason)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for raw in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(raw)
    return h.hexdigest()


def ref(path):
    p = Path(path)
    need(p.is_absolute() and p.resolve() == p and p.is_file() and not p.is_symlink(), 'CANONICAL_FILE')
    return {'path': str(p), 'sha256': sha(p)}


def read(binding):
    need(type(binding) is dict and set(binding) == {'path', 'sha256'}
         and re.fullmatch('[0-9a-f]{64}', binding['sha256']) is not None, 'BINDING')
    need(ref(binding['path']) == binding, 'INPUT_SHA')
    return json.loads(Path(binding['path']).read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()


def preserved_state_ast():
    path = 'gx1/contracts/market_state_native_m5_targets_v1.py'
    before = ast.parse(git('show', REFERENCE_HEAD + ':' + path))
    after = ast.parse((REPO / path).read_text())
    names = {'contract', 'fully_future_bar_contract', 'fully_future_state_contract',
             'require_fully_future_state_contract', 'gather_next_bar',
             'gather_fully_future_bar', 'gather_fully_future_state', 'gather_next_bar_noise_margin'}
    def selected(tree):
        return {node.name: ast.dump(node, include_attributes=False) for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name in names}
    a, b = selected(before), selected(after)
    need(set(a) == names and a == b, 'PRESERVED_STATE_AST')
    return {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sorted(a.items())}


def build_qualification_plan(sequence):
    need(type(sequence) is int and 1 <= sequence <= 999, 'SEQUENCE')
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    previous = json.loads(REFERENCE_PLAN.read_text())
    dataset = read(previous['inputs']['dataset'])
    raw_result = json.loads(RAW_RESULT.read_text())
    raw_plan = read(raw_result['plan'])
    need(raw_result['status'] == 'COMPLETE' or raw_result['status'].startswith('COMPLETE_'), 'RAW_COMPLETE')
    need(dataset['raw_target_tape'] == raw_result['target_tape']
         and raw_plan['source_spec'] == raw_result['source_spec']
         and raw_result['test_data_used'] is False and raw_result['source_unchanged'] is True
         and raw_plan['source_spec']['manifest'] == dataset['native_manifest']
         and dataset['source_closure_contract'] == issue_path_contract()['closure_contract'], 'RAW_NATIVE_SOURCE')
    inputs = {'raw_result': ref(RAW_RESULT), 'raw_plan': raw_result['plan'],
              'raw_tape': dataset['raw_target_tape'], 'native_manifest': dataset['native_manifest'],
              'state_dataset': previous['inputs']['dataset']}
    for fold in ('F1', 'F2', 'F3', 'F4'):
        inputs[fold + '_manifest'] = ref(PREFIX / (fold + '_MANIFEST.json'))
        manifest = read(inputs[fold + '_manifest'])
        for population in ('fit', 'score'):
            inputs[fold + '_' + population + '_arrays'] = manifest[population]['arrays']
            inputs[fold + '_' + population + '_certificate'] = manifest[population]['certificate']
    source_names = set(previous['source_owners']) | set(NEW_SOURCES)
    name = 'QUALIFICATION_' + format(sequence, '03d')
    return {'schema_version': 'gx1_native_m5_price_path_qualification_plan_v1',
            'stage': STAGE, 'kind': 'qualification', 'name': name,
            'source_commit': git('rev-parse', 'HEAD'),
            'runtime_versions': {name: importlib.metadata.version(name) for name in ('numpy', 'pandas')},
            'source_owners': {name: sha(REPO / name) for name in sorted(source_names)},
            'state_functions_unchanged_from': REFERENCE_HEAD,
            'preserved_state_ast': preserved_state_ast(), 'inputs': inputs,
            'target_contract': issue_path_contract(),
            'output_root': str(EVIDENCE / name), 'max_invocations': 1,
            'execution': {'class': 'producer', 'memory': '12G', 'swap': '512M',
                          'internal_seconds': QUALIFICATION_SECONDS},
            'query_rule': 'first_and_last_B96_each_F1_F4_fit_score_with_own_cutoff_no_cross_cutoff_dedup',
            'batch_rows': BATCH_ROWS, 'fits': 0, 'NN_forwards': 0, 'updates': 0,
            'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False,
            'Entry_or_trading_authority': False}


def build_raw_dataset_plan(sequence):
    """New consumed-parent-bound plan; never reopen the qualification gate."""
    plan = build_qualification_plan(sequence)
    parent_terminal_ref = ref(EVIDENCE / 'QUALIFICATION_001/TERMINAL.json')
    terminal = read(parent_terminal_ref); result = read(terminal['result'])
    need(terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int
         and terminal['exit_code'] == 0 and result['fits'] == result['NN_forwards'] == result['updates'] == 0
         and result['source_unchanged'] is True and result['policy_unchanged'] is True
         and result['all_input_bookends'] is True and result['target_contract'] == plan['target_contract'],
         'COMPLETED_GENUINE_TARGET_PARENT')
    parent_gate = json.loads(POLICY.read_text())[STAGE]
    final_refs = parent_gate['FINAL_backup']
    final_receipt, final_manifest = read(final_refs['receipt']), read(final_refs['manifest'])
    need(parent_gate.get('FINAL_backup_verified') is True and final_receipt.get('label') == 'FINAL'
         and all(final_receipt.get(key) is True for key in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
         and final_receipt.get('manifest_sha256') == final_refs['manifest']['sha256'], 'PHYSICAL_PARENT_FINAL')
    final_files = {entry['path']: entry for entry in final_manifest['files']}
    need(final_files[parent_terminal_ref['path']]['sha256'] == parent_terminal_ref['sha256']
         and final_files[terminal['result']['path']]['sha256'] == terminal['result']['sha256'], 'PARENT_FINAL_CONTENTS')
    # Reuse the existing metadata-only certificate/statistics validator before
    # admitting any payload work. It never decodes feature/target archives.
    from gx1.audit.native_future_state_oof_prefix_data_v1 import metadata as prefix_metadata
    for fold in ('F1', 'F2', 'F3', 'F4'):
        checked = prefix_metadata(plan['inputs'][fold + '_manifest'])
        need(checked['manifest_value']['source_dataset'] == plan['inputs']['state_dataset'],
             'PREFLIGHT_QUALIFIED_PREFIX_' + fold)
    source = read(plan['inputs']['state_dataset'])
    header = source['array_headers']['issue_ns']
    need(header['dtype'] == '<i8' and len(header['shape']) == 1 and header['shape'][0] > 0,
         'CANONICAL_TRAIN_UNION')
    name = 'RAW_' + format(sequence, '03d')
    # Measured full qualification wall/row rate plus its existing 900s setup
    # allowance. It is an explicit budget, never a completion-time guarantee.
    budget = math.ceil(result['elapsed_seconds'] * header['shape'][0] / result['logical_query_rows']) + QUALIFICATION_SECONDS
    plan.update(kind='raw', name=name, stage=STAGE + '_raw_' + format(sequence, '03d'),
                materialization_stage='raw', output_root=str(EVIDENCE / name),
                fits=4, max_statistical_level_fit_populations=4, model_fits=0, normalization_fits=0, prior_fits=0,
                expected_union_rows=header['shape'][0], expected_union_issue_ns_sha256=header['sha256'],
                cutoff_ns=source['cutoff_ns'], parent_qualification_FINAL=final_refs,
                parent_qualification_terminal=parent_terminal_ref,
                runtime_budget_basis={'measured_wall_seconds': result['elapsed_seconds'],
                    'measured_logical_rows': result['logical_query_rows'], 'projected_union_rows': header['shape'][0],
                    'qualification_allowance_seconds': QUALIFICATION_SECONDS, 'completion_guarantee': False})
    plan['inputs']['parent_qualification_terminal'] = parent_terminal_ref
    plan['inputs']['parent_qualification_result'] = terminal['result']
    plan['inputs']['parent_FINAL_receipt'] = final_refs['receipt']
    plan['inputs']['parent_FINAL_manifest'] = final_refs['manifest']
    plan['execution']['internal_seconds'] = budget
    plan.pop('query_rule'); plan.pop('batch_rows')
    return plan


def inspect(plan_path, plan_sha256, *, admitted):
    need(Path.cwd().resolve() == REPO and git('branch', '--show-current') == 'work/gx1-current', 'CURRENT')
    plan_ref = {'path': str(plan_path), 'sha256': plan_sha256}
    plan = read(plan_ref)
    need(re.fullmatch('(QUALIFICATION|RAW)_[0-9]{3}', plan.get('name', '')) is not None, 'EXACT_KIND')
    builder = build_qualification_plan if plan['name'].startswith('QUALIFICATION_') else build_raw_dataset_plan
    need(Path(plan_path) == EVIDENCE / (plan['name'] + '_PLAN.json')
         and json.dumps(plan, sort_keys=True, allow_nan=False) == json.dumps(
             builder(int(plan['name'][-3:])), sort_keys=True, allow_nan=False), 'CANONICAL_PLAN')
    changed = set(git('diff', '--name-only').splitlines()) | set(git('diff', '--cached', '--name-only').splitlines())
    need(changed <= {'NEXT_RUN_POLICY.json', 'CURRENT_HANDOVER.md'}, 'FROZEN_SOURCE_NAMES')
    root = Path(plan['output_root'])
    need(not root.exists() and root.parent.resolve() == EVIDENCE and not root.is_symlink(), 'FRESH_OUTPUT')
    policy_ref = ref(POLICY); policy = read(policy_ref); gate = policy.get(plan['stage'], {})
    need(all(policy.get(key) is False for key in CLOSED_FLAGS), 'GLOBAL_FLAGS')
    expected = ('ADMITTED_ONE_USE', True, 1) if admitted else ('PREPARED_NOT_ADMITTED', False, 0)
    need(gate.get('status') == expected[0] and gate.get('execution_authorized') is expected[1]
         and type(gate.get('remaining_invocations')) is int and gate['remaining_invocations'] == expected[2]
         and gate.get('plan') == plan_ref and type(gate.get('max_invocations')) is int and gate['max_invocations'] == 1
         and type(gate.get('claimed_invocations')) is int and type(gate.get('completed_invocations')) is int
         and gate.get('claimed_invocations') == gate.get('completed_invocations') == 0
         and gate.get('relaunch_authorized') is False and gate.get('training_authorized') is False
         and gate.get('TEST_authorized') is False, 'EXACT_ONE_USE_GATE')
    if plan['kind'] == 'raw':
        parent_gate = policy.get(STAGE, {})
        need(parent_gate.get('status') == 'CLOSED_CONSUMED_COMPLETE'
             and type(parent_gate.get('remaining_invocations')) is int and parent_gate['remaining_invocations'] == 0
             and type(parent_gate.get('claimed_invocations')) is int and parent_gate['claimed_invocations'] == 1
             and type(parent_gate.get('completed_invocations')) is int and parent_gate['completed_invocations'] == 1
             and parent_gate.get('FINAL_backup_verified') is True
             and parent_gate.get('terminal') == plan['parent_qualification_terminal']
             and parent_gate.get('FINAL_backup') == plan['parent_qualification_FINAL'], 'CLOSED_QUALIFIED_PARENT')
    qualification = read(gate['source_qualification'])
    need(qualification.get('schema_version') == 'gx1_native_m5_price_path_source_qualification_v1'
         and qualification.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and qualification.get('source_owners') == plan['source_owners'], 'SOURCE_QUALIFICATION_SCOPE')
    return plan, plan_ref, policy_ref


def publish_json(root, name, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    _publish_bytes(root / name, raw)
    return ref(root / name)


def load_tape(plan):
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    result = read(plan['inputs']['raw_result']); source = read(plan['inputs']['raw_plan'])
    binding = plan['inputs']['raw_tape']; need(ref(binding['path']) == binding, 'RAW_TAPE_BYTES')
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(set(archive.files) == set(result['report']['array_shapes']), 'RAW_ARRAY_INVENTORY')
        def own(key):
            value = archive[key]
            need(list(value.shape) == result['report']['array_shapes'][key], 'RAW_ARRAY_SHAPE_' + key)
            field = key.split('_', 2)[2] if key.startswith('bars_') else key
            dtype = (np.bool_ if field in ('source_gap', 'observed_previous') else
                     np.int8 if field in ('open_sign', 'close_sign') else
                     np.float64 if field in ('ohlc', 'previous_open', 'previous_close') else np.int64)
            need(value.dtype == dtype, 'RAW_ARRAY_DTYPE_' + key)
            value.flags.writeable = False
            return value
        bars = {tf: target.NativeTFBarDirections(**{f.name: own('bars_' + tf + '_' + f.name)
                for f in dataclasses.fields(target.NativeTFBarDirections)}) for tf in target.TIMEFRAMES}
        tape = target.NativeM5Targets(issue_ns=own('issue_ns'), source_row=own('source_row'),
            ohlc=own('ohlc'), source_gap=own('source_gap'), bars_by_timeframe=MappingProxyType(bars),
            source_ref=MappingProxyType(source['source_spec']['manifest']),
            cutoff_ns=source['source_spec']['cutoff_ns'])
    need(tape.issue_ns.dtype == tape.source_row.dtype == np.int64 and tape.ohlc.dtype == np.float64
         and tape.ohlc.shape == (len(tape.issue_ns), 4) and np.all(np.diff(tape.issue_ns) > 0)
         and np.all(tape.issue_ns < tape.cutoff_ns)
         and tape.cutoff_ns <= int(np.datetime64('2026-07-01', 'ns').astype(np.int64)), 'RAW_SOURCE_AXES')
    return tape  # run() physically rehashes every input at the final bookend.


def qualification(plan):
    tape = load_tape(plan)
    groups = {}; all_queries = []; total_seconds = 0.
    for fold in ('F1', 'F2', 'F3', 'F4'):
        manifest = read(plan['inputs'][fold + '_manifest'])
        for population in ('fit', 'score'):
            descriptor = manifest[population]; binding = plan['inputs'][fold + '_' + population + '_arrays']
            need(ref(binding['path']) == binding, 'PREFIX_BYTES')
            with np.load(binding['path'], allow_pickle=False) as archive:
                issues, rows = archive['issue_ns'], archive['source_rows']
            need(issues.dtype == rows.dtype == np.int64 and len(issues) == descriptor['rows']
                 and digest(issues) == descriptor['issue_ns_sha256']
                 and digest(rows) == descriptor['source_rows_sha256'], 'PREFIX_AXES')
            query = np.unique(np.concatenate((issues[:BATCH_ROWS], issues[-BATCH_ROWS:])))
            at = np.searchsorted(tape.issue_ns, query)
            need(np.all(at < len(tape.issue_ns)) and np.array_equal(tape.issue_ns[at], query), 'QUERY_SOURCE_JOIN')
            start = time.monotonic()
            output = tape.gather_issue_path(query, fold_upper_ns=descriptor['upper_ns'], fit_levels=None)
            seconds = time.monotonic() - start; total_seconds += seconds; all_queries.append(query)
            arrays = {k: v for k, v in output.items() if isinstance(v, np.ndarray)}
            need(np.array_equal(output['issue_ns'], query), 'QUERY_IDENTITY')
            groups[fold + '_' + population] = {
                'fold_upper_ns': descriptor['upper_ns'], 'query_rows': len(query),
                'query_issue_ns_sha256': digest(query), 'first_batch_sha256': digest(issues[:BATCH_ROWS]),
                'last_batch_sha256': digest(issues[-BATCH_ROWS:]), 'target_compute_seconds': seconds,
                'array_headers': {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': digest(v)} for k, v in arrays.items()},
                'boolean_support': {k: np.asarray(v.sum(axis=0)).tolist() for k, v in arrays.items() if v.dtype == np.bool_}}
    return {'status': 'COMPLETE_RAW_TARGET_QUALIFICATION', 'evidence_class': 'MEASURED_GENUINE_NATIVE_M5',
            'groups': groups, 'logical_query_rows': sum(v['query_rows'] for v in groups.values()),
            'unique_native_query_rows': len(np.unique(np.concatenate(all_queries))),
            'target_compute_seconds': total_seconds, 'raw_tape_decodes': 1, 'prefix_archive_decodes': 8,
            'fits': 0, 'NN_forwards': 0, 'updates': 0, 'TEST_accessed': False,
            'target_contract': plan['target_contract'], 'price_path_not_realized_PnL': True}


def run(plan_path, plan_sha256, *, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution = require_capped_cpu_research_producer_execution()
    plan, plan_ref, policy_ref = inspect(plan_path, plan_sha256, admitted=not preflight)
    if preflight:
        return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD', 'plan': plan_ref, 'execution': execution}
    root = Path(plan['output_root']); root.mkdir()
    claim_ref = publish_json(root, 'CLAIM.json', {'plan': plan_ref, 'policy': policy_ref, 'pid': os.getpid(),
                             'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame):
        raise TimeoutError('NATIVE_PATH_QUALIFICATION_DEADLINE')
    signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds'])
    started = time.monotonic()
    try:
        if plan['kind'] == 'qualification':
            report = qualification(plan)
        else:
            from gx1.audit import native_m5_price_path_dataset_v1 as dataset
            report = dataset.materialize(plan, root, load_tape(plan))
        need(ref(POLICY) == policy_ref and all(sha(REPO / name) == h for name, h in plan['source_owners'].items()), 'FINAL_SOURCE_POLICY_BOOKEND')
        need(all(ref(binding['path']) == binding for binding in plan['inputs'].values()), 'FINAL_ALL_INPUT_BOOKEND')
        result = publish_json(root, 'RESULT.json', {**report, 'plan': plan_ref, 'claim': claim_ref,
                              'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True, 'elapsed_seconds': time.monotonic() - started})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': plan_ref, 'claim': claim_ref,
                    'result': result, 'source_unchanged': True, 'test_data_used': False}
    except BaseException as exc:
        publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1,
                     'plan': plan_ref, 'claim': claim_ref, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False})
        raise
    finally:
        signal.alarm(0)
    publish_json(root, 'TERMINAL.json', terminal)
    return terminal


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.plan_json, args.plan_sha256, preflight=args.preflight), allow_nan=False))


if __name__ == '__main__':
    main()
