"""Pure F1-model/F2-score target identity and exact zero-training role metadata."""
import copy
import hashlib
import math
from pathlib import PurePosixPath
import re

import numpy as np

from gx1.contracts import native_m5_low_adverse_targets_v1 as original
from gx1.contracts import native_m5_low_adverse_execution_v1 as old_execution

SCHEMA = 'gx1_native_m5_low_adverse_frozen_eval_v1_plan'
TARGET_SCHEMA = 'gx1_native_m5_low_adverse_frozen_eval_v1'
ROLES = ('data', 'inference')
PREFIX = 'GX1_NATIVE_M5_LOW_ADVERSE_FROZEN'
MODEL_FUNCTION = 'native_m5_low_adverse_mean'
MODULE = 'gx1.audit.native_m5_low_adverse_frozen_eval_v1'
REPO = PurePosixPath('/home/andre2/src/GX1_CURRENT')
EVIDENCE = PurePosixPath('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
LOWER_NS, UPPER_NS, FIT_CUTOFF_NS = 1672531200000000000, 1704067200000000000, 1640995200000000000
ROWS = 70684
SOURCE_KEYS, TARGET_KEYS = original.SOURCE_KEYS, original.TARGET_KEYS
STATE_KEYS = ('issue_ns', 'source_rows', 'target_start_ns', 'validity_ns', 'mature',
    'activity_known', 'activity', 'side_known', 'side_up')
ZERO_WORK = ('optimizer_constructions', 'optimizer_updates', 'backward_calls', 'model_fits',
    'normalization_fits', 'target_statistics_fits', 'prior_fits', 'calibration_fits',
    'raw_feature_materializations', 'F2_FIT_rows', 'F1_FIT_target_rows', 'TEST_rows')


def _need(ok, reason):
    if not bool(ok): raise RuntimeError('M5_FROZEN_EVAL_' + reason)


def _headers(headers, shapes):
    _need(type(headers) is dict, 'HEADERS')
    out = {}
    for key, (shape, dtype) in shapes.items():
        h = headers.get(key)
        _need(type(h) is dict and set(h) == {'shape', 'dtype', 'sha256'}
            and h['shape'] == shape and h['dtype'] == dtype and original._hash(h['sha256']), 'HEADER:' + key)
        out[key] = copy.deepcopy(h)
    return out


def _scope(scope):
    _need(type(scope) is dict and set(scope) == {'reference', 'value'}, 'SCOPE_WRAPPER')
    reference = original._ref(scope['reference']); value = scope['value']
    _need(type(value) is dict and value.get('schema_version') == 'gx1_m5_frozen_2023_scope_authorization_v1'
        and value.get('source_preparation_and_focused_qualification_authorized') is True
        and value.get('integrator_automatic_exact_admission_after_qualification_authorized') is True
        and value.get('repeat_operator_confirmation_required') is False
        and value.get('development_start_inclusive_UTC') == '2023-01-01'
        and value.get('development_end_exclusive_UTC') == '2024-01-01'
        and type(value.get('registered_issue_rows')) is int and value['registered_issue_rows'] > 0
        and value.get('max_new_data_qualification_jobs') == value.get('max_new_frozen_inference_jobs') == 1
        and value.get('max_new_research_models') == 0
        and all(value.get(k) is False for k in ('training_authorized', 'optimizer_constructions_authorized',
            'optimizer_updates_authorized', 'backward_authorized', 'new_normalization_or_target_statistics_fit_authorized',
            'F2_fit_statistics_or_norm_authorized', 'TEST_authorized', 'M1_GC_external_macro_authorized',
            'threshold_or_winner_selection_on_SCORE_authorized', 'live_paper_broker_orders_spending_promotion_authorized',
            'consumed_plan_relaunch_authorized', 'new_arrays_or_checkpoint_load_before_exact_qualification_and_admission')),
        'SCOPE_IDENTITY')
    return {'reference': reference, 'value_semantic_sha256': original._sha(value)}, value


def metadata(*, task_contract, FIT_target_certificate, fit_statistics, fit_source_schema,
        source_certificate, source_certificate_ref, source_schema, source_schema_ref,
        native_state_certificate, native_state_certificate_ref, scope, expected_known_counts):
    """No payload access. Preserve the F1 learned task; authenticate F2 continuous sources."""
    task, fit, stats = original.require_model_data(task_contract, FIT_target_certificate, fit_statistics)
    binding, authorized = _scope(scope); schema = original._sealed(source_schema, 'F2_SCHEMA_SEAL')
    fit_schema = original._sealed(fit_source_schema, 'F1_SCHEMA_SEAL')
    source_ref, schema_ref, native_ref = (original._ref(v) for v in
        (source_certificate_ref, source_schema_ref, native_state_certificate_ref))
    _need(task['fit_cutoff_ns'] == FIT_CUTOFF_NS and task['fold_id'] == fit_schema.get('fold_id') == 'F1'
        and fit_schema['contract_sha256'] == task['original_target_contract_sha256']
        and schema.get('schema_version') == fit_schema.get('schema_version') == 'gx1_native_m5_price_path_dataset_v1_model_schema'
        and schema.get('fold_id') == 'F2' and schema.get('base_target_contract_sha256') == fit_schema.get('base_target_contract_sha256')
        and schema.get('regression') == fit_schema.get('regression') and len(schema['regression']) == 35
        and schema.get('regression_names') == fit_schema.get('regression_names')
        and schema['regression_names'] == [v['name'] for v in schema['regression']]
        and schema['regression'][:7] == original._coordinates() and schema['regression_names'][:7] == list(original.TARGET_NAMES)
        and schema.get('model_input') is False and schema.get('unknown_float') == 'NaN_with_false_mask'
        and schema.get('timeframes') == list(original.TIMEFRAMES) and schema.get('side_order') == ['UP', 'DOWN'],
        'FROZEN_F1_CONTINUOUS_F2_SCHEMA')
    c, native = source_certificate, native_state_certificate
    _need(type(c) is dict and c.get('schema_version') == 'gx1_native_m5_price_path_dataset_v1_population_certificate'
        and c.get('fold_id') == 'F2' and c.get('population_role') == 'SCORE' and c.get('M1_used') is False and c.get('TEST_rows') == 0
        and c.get('model_schema') == schema_ref and c.get('target_contract_sha256') == schema['contract_sha256']
        and type(native) is dict and native.get('schema_version') == 'gx1_native_future_state_oof_projection_certificate_v1'
        and native.get('fold_id') == 'F2' and native.get('population_role') == 'SCORE' and native.get('model_input') is False,
        'F2_SOURCE_CERTIFICATES')
    n = c['rows']
    _need(type(n) is int and n == native['rows'] == authorized['registered_issue_rows']
        and c['lower_ns'] == native['lower_ns'] == LOWER_NS and c['upper_ns'] == native['upper_ns'] == UPPER_NS
        and all(original._hash(c[k]) and c[k] == native[k] for k in ('issue_ns_sha256', 'source_rows_sha256'))
        and type(expected_known_counts) in (list, tuple) and len(expected_known_counts) == 7
        and all(type(v) is int and 0 <= v <= n for v in expected_known_counts)
        and len(set(expected_known_counts[1:])) == 1, 'F2_AXIS_SUPPORT')
    sh = _headers(c['array_headers'], {'issue_ns': ([n], '<i8'), 'source_rows': ([n], '<i8'),
        'regression': ([n, 35], '<f8'), 'regression_mask': ([n, 35], '|b1'), 'regression_available_ns': ([n, 35], '<i8')})
    nh = _headers(native['array_headers'], {key: ([n] if key in ('issue_ns', 'source_rows') else [n, 5],
        '<i8' if key in ('issue_ns', 'source_rows', 'target_start_ns', 'validity_ns') else '|b1') for key in STATE_KEYS})
    _need(task['source_regression_dtype'] == '<f8' and all(sh[k] == nh[k] and sh[k]['sha256'] == c[k+'_sha256'] for k in ('issue_ns', 'source_rows')),
        'SOURCE_CANONICAL_F64_AXES')
    return original._seal({'schema_version': TARGET_SCHEMA+'_contract', 'scope': binding,
        'population_role': 'FROZEN_F1_EVAL', 'source_fold_id': 'F2', 'model_fit_fold_id': 'F1',
        'fit_task_contract_sha256': task['contract_sha256'], 'fit_target_certificate': fit,
        'fit_statistics_contract_sha256': stats['contract_sha256'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'fit_source_schema_ref': task['source_schema'], 'source_certificate_ref': source_ref,
        'source_certificate_semantic_sha256': original._sha(c), 'source_schema_ref': schema_ref,
        'source_schema_contract_sha256': schema['contract_sha256'],
        'continuous_schema_sha256': original._sha({'base_target_contract_sha256': schema['base_target_contract_sha256'], 'regression': schema['regression']}),
        'source_arrays': original._ref(c['arrays']), 'source_array_headers': sh,
        'native_state_certificate_ref': native_ref, 'native_state_certificate_semantic_sha256': original._sha(native),
        'native_state_arrays': original._ref(native['arrays']), 'native_state_array_headers': nh,
        'rows': n, 'lower_ns': LOWER_NS, 'upper_ns': UPPER_NS,
        'issue_ns_sha256': c['issue_ns_sha256'], 'source_rows_sha256': c['source_rows_sha256'],
        'target_names': list(original.TARGET_NAMES), 'source_columns': list(range(7)), 'source_regression_dtype': '<f8',
        'target_storage_dtype': '<f8', 'expected_known_counts': list(expected_known_counts),
        'expected_unknown_counts': [n-v for v in expected_known_counts],
        'input_selected_fields': 14, 'input_selected_logical_bytes': n*732, 'target_output_logical_bytes': n*135,
        'target_statistics_fits': 0, 'normalization_fits': 0, 'F2_FIT_fields_decoded': 0,
        'event_fields_decoded': 0, 'model_constructions': 0, 'NN_forwards': 0, 'TEST_rows': 0,
        'model_or_state_targets_changed': False, 'all_issue_axis_preserved': True})


def _require_contract(value):
    c = original._sealed(value, 'EVAL_CONTRACT_SEAL')
    _need(c.get('schema_version') == TARGET_SCHEMA+'_contract' and c.get('population_role') == 'FROZEN_F1_EVAL'
        and c.get('source_fold_id') == 'F2' and c.get('model_fit_fold_id') == 'F1'
        and c.get('lower_ns') == LOWER_NS and c.get('upper_ns') == UPPER_NS and c.get('fit_cutoff_ns') == FIT_CUTOFF_NS
        and c.get('source_regression_dtype') == c.get('target_storage_dtype') == '<f8'
        and c.get('source_columns') == list(range(7)) and c.get('target_names') == list(original.TARGET_NAMES)
        and c.get('model_or_state_targets_changed') is False and c.get('all_issue_axis_preserved') is True
        and all(c.get(k) == 0 for k in ('target_statistics_fits', 'normalization_fits', 'F2_FIT_fields_decoded',
            'event_fields_decoded', 'model_constructions', 'NN_forwards', 'TEST_rows')), 'EVAL_CONTRACT_IDENTITY')
    return c


def project(*, source_arrays, source_certificate, native_state, contract):
    c = _require_contract(contract)
    _need(original._sha(source_certificate) == c['source_certificate_semantic_sha256']
        and type(native_state) is dict and set(native_state) == set(STATE_KEYS)
        and original._headers(native_state) == c['native_state_array_headers'], 'PROJECT_SOURCE_BYTES')
    out = original._project(source_arrays, source_certificate, c, max_rows=c['rows'])
    _need(original._headers(source_arrays) == c['source_array_headers']
        and out['target_mask'].sum(axis=0).tolist() == c['expected_known_counts'], 'PROJECT_FULL_SUPPORT')
    joined = original.state_eval_masks(targets=out, native_state=native_state, native_source_rows=native_state['source_rows'])
    cert = original._seal({'schema_version': TARGET_SCHEMA+'_target_certificate', 'evaluation_contract': c,
        'evaluation_contract_sha256': c['contract_sha256'], 'fit_task_contract_sha256': c['fit_task_contract_sha256'],
        'fit_statistics_contract_sha256': c['fit_statistics_contract_sha256'], 'population_role': 'FROZEN_F1_EVAL',
        'source_fold_id': 'F2', 'model_fit_fold_id': 'F1', 'rows': c['rows'], 'lower_ns': LOWER_NS, 'upper_ns': UPPER_NS,
        'fit_cutoff_ns': FIT_CUTOFF_NS, 'target_names': list(original.TARGET_NAMES), 'target_storage_dtype': '<f8',
        'issue_ns_sha256': c['issue_ns_sha256'], 'source_rows_sha256': c['source_rows_sha256'],
        'array_headers': original._headers(out), 'known_counts': c['expected_known_counts'], 'unknown_counts': c['expected_unknown_counts'],
        'target_statistics_fits': 0, 'normalization_fits': 0, 'model_constructions': 0, 'NN_forwards': 0, 'TEST_rows': 0,
        'input_normalization_refit': False, 'state_targets_changed': False})
    proof = {'schema_version': TARGET_SCHEMA+'_state_join', 'evaluation_contract_sha256': c['contract_sha256'],
        'target_certificate_sha256': cert['contract_sha256'], 'native_state_certificate': c['native_state_certificate_ref'],
        **joined['report'], 'all_issue_axis_preserved': True, 'state_targets_changed': False,
        'target_statistics_fits': 0, 'normalization_fits': 0, 'model_constructions': 0, 'NN_forwards': 0, 'TEST_rows': 0}
    return out, cert, proof


def require_score_data(task_contract, target_certificate, fit_statistics, *, targets=None):
    cert = original._sealed(target_certificate, 'EVAL_CERTIFICATE_SEAL'); c = _require_contract(cert['evaluation_contract'])
    task, fit, stats = original.require_model_data(task_contract, c['fit_target_certificate'], fit_statistics)
    _need(cert.get('schema_version') == TARGET_SCHEMA+'_target_certificate' and cert.get('evaluation_contract_sha256') == c['contract_sha256']
        and cert.get('fit_task_contract_sha256') == c['fit_task_contract_sha256'] == task['contract_sha256']
        and cert.get('fit_statistics_contract_sha256') == c['fit_statistics_contract_sha256'] == stats['contract_sha256']
        and all(cert.get(k) == c[k] for k in ('population_role', 'source_fold_id', 'model_fit_fold_id', 'rows',
            'lower_ns', 'upper_ns', 'fit_cutoff_ns', 'target_names', 'target_storage_dtype', 'issue_ns_sha256', 'source_rows_sha256'))
        and cert.get('known_counts') == c['expected_known_counts'] and cert.get('unknown_counts') == c['expected_unknown_counts']
        and all(cert.get(k) == 0 for k in ('target_statistics_fits', 'normalization_fits', 'model_constructions', 'NN_forwards', 'TEST_rows'))
        and cert.get('input_normalization_refit') is cert.get('state_targets_changed') is False, 'FROZEN_SCORE_CERTIFICATE_IDENTITY')
    n = c['rows']; h = _headers(cert['array_headers'], {'issue_ns': ([n], '<i8'), 'source_rows': ([n], '<i8'),
        'target_atr': ([n, 7], '<f8'), 'target_mask': ([n, 7], '|b1'), 'target_available_ns': ([n, 7], '<i8')})
    _need(set(cert['array_headers']) == set(TARGET_KEYS) and all(h[k]['sha256'] == c[k+'_sha256'] for k in ('issue_ns', 'source_rows')), 'SCORE_AXES_HEADERS')
    if targets is not None:
        original._domain(targets, lower_ns=LOWER_NS, upper_ns=UPPER_NS)
        _need(original._headers(targets) == h and targets['target_mask'].sum(axis=0).tolist() == cert['known_counts'], 'SCORE_TARGET_BYTES')
    return task, cert, stats


def profile(role):
    _need(role in ROLES, 'ROLE')
    return 'native_m5_low_adverse_frozen_data_v1' if role == 'data' else 'native_m5_low_adverse_frozen_cuda_v1'


def execution_profile(role):
    profile(role)
    if role == 'data': return {'class': 'audit', 'memory': '4G', 'swap': '512M', 'device': 'cpu', 'internal_seconds': 900}
    return {**old_execution.execution_profile('initial'), 'outer_seconds': 1800, 'internal_seconds': 1770}


def required_limits(role):
    profile(role); limits = dict.fromkeys(ZERO_WORK, 0)
    if role == 'data':
        limits.update(model_constructions=0, model_restores=0, checkpoint_loads=0, NN_forwards=0,
            provider_packet_gathers=0, input_npz_decodes=2, source_arrays_decoded=14, PATH_arrays_decoded=5,
            STATE_arrays_decoded=9, target_projections=1, state_exact_window_joins=1, SCORE_rows=ROWS,
            output_npz_writes=1, output_npz_prepublication_validations=1, output_npz_readbacks=1)
    else:
        limits.update(model_constructions=1, model_restores=1, checkpoint_loads=1, NN_forwards=277,
            provider_packet_gathers=277, forward_rows=ROWS, SCORE_rows=ROWS, feature_archive_decodes=1,
            feature_fields_decoded=27, native_target_archive_decodes=1, native_target_arrays_decoded=15,
            own_target_archive_decodes=1, own_target_arrays_decoded=5, prediction_archive_writes=1,
            prediction_archive_readbacks=1, score_calls=1)
    return limits


def environment_binding(path, sha256, role):
    profile(role)
    if role == 'inference':
        env = {k: v for k, v in old_execution.environment_binding(path, sha256, 'initial').items()
            if not (k == old_execution.PREFIX or k.startswith(old_execution.PREFIX+'_'))}
        env.update(GX1_TRAINER_MAX_WALL_SECONDS='1800', GX1_TRAINER_MODEL_MAX_WALL_SECONDS='1770')
    else:
        env = {'GX1_CAPPED_CLASS': 'audit', 'GX1_CAPPED_MEMORY_BYTES': str(4*1024**3),
            'GX1_CAPPED_SWAP_BYTES': str(512*1024**2), 'GX1_CAPPED_TASKS_MAX': '64'}
    if role == 'inference':
        env.update({PREFIX: 'true', PREFIX+'_ROLE': role, PREFIX+'_PLAN_JSON': str(path), PREFIX+'_PLAN_SHA256': sha256})
    return env


def require_execution(plan_path, plan_sha256, role, *, bound_metadata, environ, argv, executable, cwd):
    """Pure metadata attestation. Worker must call unchanged actual hardware guards."""
    execution = execution_profile(role); path = PurePosixPath(str(plan_path)); label = 'DATA' if role == 'data' else 'INFERENCE'
    name = path.name.removesuffix('_PLAN.json'); _need(original._hash(plan_sha256), 'PLAN_SHA')
    _need(re.fullmatch('M5_FROZEN_2023_'+label+r'_[0-9]{8}_(?!000)[0-9]{3}', name) is not None
        and path == EVIDENCE/(name+'_PLAN.json') and str(cwd) == str(REPO)
        and str(executable) == str(REPO/'.venv/bin/python'), 'PLAN_CWD_PYTHON')
    preflight = argv[-1:] == ['--preflight']; args = ['--plan-json', str(path), '--plan-sha256', plan_sha256]+(['--preflight'] if preflight else [])
    _need(type(argv) is list and len(argv) == len(args)+1 and str(PurePosixPath(argv[0])) == str(REPO/'gx1/audit/native_m5_low_adverse_frozen_eval_v1.py') and argv[1:] == args, 'CLI')
    b = bound_metadata; _need(type(b) is dict and b.get('plan') == {'path': str(path), 'sha256': plan_sha256}
        and type(b.get('plan_value')) is dict and b.get('output_root') == str(EVIDENCE/name)
        and b.get('preflight') is preflight and type(b.get('policy')) is dict and type(b.get('payload_guard')) is dict, 'INSPECTED_METADATA')
    p = b['plan_value']
    _need(p.get('schema_version') == SCHEMA and p.get('kind') == 'native_m5_low_adverse_frozen_eval'
        and p.get('model_function') == MODEL_FUNCTION and p.get('profile') == profile(role) and p.get('role') == role
        and p.get('name') == name and p.get('stage') == name.lower() and p.get('output_root') == b['output_root']
        and old_execution._exact(p.get('execution'), execution) and type(p.get('max_invocations')) is int and p['max_invocations'] == 1
        and all(p.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized', 'M1_used', 'GC_used',
            'TEST_read_allowed', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'ZERO_TRAINING_PLAN')
    limits = p.get('limits'); needed = required_limits(role)
    _need(type(limits) is dict and all(type(v) is int and v >= 0 for v in limits.values())
        and all(type(limits.get(k)) is int and limits[k] == v for k, v in needed.items()), 'EXACT_LIMITS')
    expected = environment_binding(path, plan_sha256, role)
    _need(type(environ) is dict and all(environ.get(k) == v for k, v in expected.items()), 'EXACT_ENVIRONMENT')
    if role == 'data':
        inactive = {PREFIX: 'false', PREFIX+'_ROLE': '', PREFIX+'_PLAN_JSON': '', PREFIX+'_PLAN_SHA256': ''}
        _need(all(not k.startswith(PREFIX) or (k in inactive and v == inactive[k]) for k, v in environ.items())
            and all(v in ('', 'false') for k, v in environ.items() if k.startswith('GX1_NATIVE_')), 'DATA_GENERIC_AUDIT_ONLY')
    else:
        _need(all(not k.startswith(PREFIX) or k in expected for k in environ)
            and all(v in ('', 'false') for k, v in environ.items() if k.startswith('GX1_NATIVE_') and not k.startswith(PREFIX)), 'MIXED_ROUTE')
    if role == 'inference':
        planned, live = p.get('metadata', {}).get('runtime'), b.get('live_runtime')
        _need(type(planned) is dict and type(live) is dict and set(planned) == set(live)
            and all(old_execution._exact(live[k], v) for k, v in planned.items() if k != 'observed_utc'), 'RUNTIME_BINDING')
    return {'metadata_verified': True, 'plan': b['plan'], 'role': role, 'execution': execution,
        'preflight': preflight, 'requires_actual_start_guard_before_NN': role == 'inference',
        'training_authority_granted': False, 'optimizer_authority_granted': False,
        'scientific_fit_authority_granted': False, 'forward_limit': needed['NN_forwards'],
        'forward_row_limit': needed.get('forward_rows', 0), 'optimizer_update_limit': 0}


LAUNCH_DELTA = {'path': str(EVIDENCE/'M5_FROZEN_2023_LAUNCH_ONLY_SOURCE_DELTA_20261206_002.json'),
    'sha256': '4f98a5f67fdfc05954c49081d556bb03688699da52a0b5859fc4698af3b20756'}
LAUNCH_DELTA_VALUE_SHA256 = '53438ef857c2e51339f22e984de84bdc92a8709b7ee017efcaaab9bc4d88558e'


def source_projection(source, delta):
    """Remove only the five immutable launch-only insertions; never pattern-strip."""
    _need(type(source) is str and type(delta) is dict and set(delta) == {'reference', 'value'}
        and original._ref(delta['reference']) == LAUNCH_DELTA
        and type(delta['value']) is dict and original._sha(delta['value']) == LAUNCH_DELTA_VALUE_SHA256, 'LAUNCH_DELTA_BINDING')
    value = delta['value']; named_fragments = value['exact_inserted_fragments']
    _need(type(named_fragments) is dict and len(named_fragments) == 5
        and all(type(k) is str and k for k in named_fragments), 'NAMED_LAUNCH_FRAGMENTS')
    fragments = list(named_fragments.values())
    _need(value.get('schema_version') == 'gx1_m5_frozen_2023_launch_only_source_delta_v1'
        and value.get('all_previous_shell_bytes_exact_after_removing_new_fragments') is True
        and value.get('original_model_data_target_loss_functions_changed') is value.get('hardware_watchdog_or_limits_weakened') is value.get('new_launcher') is False
        and value.get('data_audit_route_unchanged') is True and value.get('inference_outer_seconds') == 1800
        and value.get('inference_internal_seconds') == 1770 and type(fragments) is list and len(fragments) == 5
        and len(set(fragments)) == 5 and all(type(v) is str and v for v in fragments)
        and hashlib.sha256(source.encode()).hexdigest() == value['after_sha256'], 'LAUNCH_DELTA_VALUE')
    before = source
    for fragment in fragments:
        _need(before.count(fragment) == 1, 'EXACT_LAUNCH_FRAGMENT')
        before = before.replace(fragment, '', 1)
    _need(hashlib.sha256(before.encode()).hexdigest() == value['before_sha256'] == value['reconstructed_before_sha256'], 'LAUNCH_OLD_BYTES')
    return before
