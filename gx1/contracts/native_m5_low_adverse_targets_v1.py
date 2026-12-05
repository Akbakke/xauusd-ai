"""Pure seven-coordinate M5 targets; caller owns authentication, IO and admission."""
import copy
import hashlib
import json
import math
from pathlib import PurePosixPath
import re

import numpy as np

SCHEMA = 'gx1_native_m5_low_adverse_targets_v1'
TICK_NS = 300_000_000_000
TEST_END_NS = int(np.datetime64('2026-07-01', 'ns').astype(np.int64))
TARGET_NAMES = ('terminal.M5.ATR', 'mfe.M5.UP.ATR', 'pre_mfe_mae_lower.M5.UP.ATR',
    'pre_mfe_mae_upper.M5.UP.ATR', 'mfe.M5.DOWN.ATR', 'pre_mfe_mae_lower.M5.DOWN.ATR',
    'pre_mfe_mae_upper.M5.DOWN.ATR')
TARGET_KEYS = ('issue_ns', 'source_rows', 'target_atr', 'target_mask', 'target_available_ns')
SOURCE_KEYS = ('issue_ns', 'source_rows', 'regression', 'regression_mask', 'regression_available_ns')
TIMEFRAMES = ('M5', 'M15', 'H1', 'H4', 'D1')


def _need(ok, reason):
    if not ok:
        raise RuntimeError('M5_LOW_ADVERSE_' + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _seal(value):
    value = copy.deepcopy(value)
    _need('contract_sha256' not in value, 'UNSEALED_INPUT')
    return {**value, 'contract_sha256': _sha(value)}


def _sealed(value, reason):
    _need(type(value) is dict and 'contract_sha256' in value
        and value['contract_sha256'] == _sha({k: v for k, v in value.items() if k != 'contract_sha256'}), reason)
    return copy.deepcopy(value)


def _hash(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _ref(value):
    _need(type(value) is dict and set(value) == {'path', 'sha256'}
        and type(value['path']) is str and PurePosixPath(value['path']).is_absolute()
        and str(PurePosixPath(value['path'])) == value['path'] and '..' not in PurePosixPath(value['path']).parts
        and _hash(value['sha256']), 'REFERENCE')
    return copy.deepcopy(value)


def _array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _headers(arrays):
    return {k: {'dtype': v.dtype.str, 'shape': list(v.shape), 'sha256': _array_sha(v)} for k, v in arrays.items()}


def _coordinates():
    out = [{'name': TARGET_NAMES[0], 'field': 'terminal_move_atr', 'index': [0],
        'mask': 'terminal_observed&scale_known', 'unit': 'issue_causal_TF_ATR'}]
    for side in range(2):
        for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
            out.append({'name': field + '.M5.' + ('UP', 'DOWN')[side] + '.ATR', 'field': field + '_atr',
                'index': [0, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
    return out


def _source_metadata(cert, cert_ref, schema, schema_ref, role):
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    cert_ref, schema_ref = _ref(cert_ref), _ref(schema_ref)
    _sealed(schema, 'SOURCE_SCHEMA_SEAL')
    _need(type(cert) is dict and cert.get('fold_id') == schema.get('fold_id') == 'F1'
        and cert.get('population_role') == role and cert.get('M1_used') is False and cert.get('TEST_rows') == 0
        and cert.get('schema_version') == 'gx1_native_m5_price_path_dataset_v1_population_certificate'
        and schema.get('schema_version') == 'gx1_native_m5_price_path_dataset_v1_model_schema'
        and cert.get('model_schema') == schema_ref and cert.get('target_contract_sha256') == schema['contract_sha256']
        and schema.get('base_target_contract_sha256') == issue_path_contract()['contract_sha256']
        and schema.get('timeframes') == list(TIMEFRAMES) and schema.get('side_order') == ['UP', 'DOWN']
        and schema.get('model_input') is False and schema.get('unknown_float') == 'NaN_with_false_mask'
        and type(schema.get('regression_names')) is list and len(schema['regression_names']) == 35
        and len(set(schema['regression_names'])) == 35 and type(schema.get('regression')) is list
        and len(schema['regression']) == 35 and schema['regression_names'] == [v['name'] for v in schema['regression']]
        and schema['regression_names'][:7] == list(TARGET_NAMES) and schema['regression'][:7] == _coordinates(),
        'SOURCE_IDENTITY_COORDINATES')
    n, lo, hi = cert.get('rows'), cert.get('lower_ns'), cert.get('upper_ns')
    _need(type(n) is int and n > 0 and type(lo) is int and type(hi) is int
        and 0 < lo < hi <= TEST_END_NS and lo % TICK_NS == hi % TICK_NS == 0
        and _hash(cert.get('issue_ns_sha256')) and _hash(cert.get('source_rows_sha256')),
        'SOURCE_POPULATION')
    source = _ref(cert['arrays']); headers = cert['array_headers']
    _need(type(headers) is dict and set(SOURCE_KEYS) <= set(headers), 'SOURCE_HEADERS')
    dtype = headers['regression']['dtype']
    _need(dtype in ('<f4', '<f8'), 'SOURCE_REGRESSION_DTYPE')
    shapes = {'issue_ns': ([n], '<i8'), 'source_rows': ([n], '<i8'),
        'regression': ([n, 35], dtype), 'regression_mask': ([n, 35], '|b1'),
        'regression_available_ns': ([n, 35], '<i8')}
    for k, (shape, kind) in shapes.items():
        h = headers[k]
        _need(type(h) is dict and set(h) == {'dtype', 'shape', 'sha256'} and h['shape'] == shape
            and h['dtype'] == kind and _hash(h['sha256']), 'SOURCE_HEADER:' + k)
    _need(headers['issue_ns']['sha256'] == cert['issue_ns_sha256']
        and headers['source_rows']['sha256'] == cert['source_rows_sha256'], 'SOURCE_AXIS_HEADERS')
    return source, {k: copy.deepcopy(headers[k]) for k in SOURCE_KEYS}


def fit_task_contract(*, source_certificate, source_certificate_ref, source_schema, source_schema_ref,
        design_ref, fit_cutoff_ns, expected_known_counts, batch_rows):
    source, headers = _source_metadata(source_certificate, source_certificate_ref, source_schema, source_schema_ref, 'FIT')
    n = source_certificate['rows']
    _need(type(fit_cutoff_ns) is int and fit_cutoff_ns == source_certificate['upper_ns']
        and type(expected_known_counts) in (list, tuple) and len(expected_known_counts) == 7
        and all(type(v) is int and 0 <= v <= n for v in expected_known_counts)
        and type(batch_rows) is int and batch_rows > 0, 'TASK_POPULATION')
    return _seal({'schema_version': SCHEMA + '_task', 'design_ref': _ref(design_ref),
        'fold_id': 'F1', 'population_role': 'FIT', 'supervised_timeframe': 'M5', 'timeframes': list(TIMEFRAMES),
        'target_names': list(TARGET_NAMES), 'source_columns': list(range(7)), 'source_coordinates': _coordinates(),
        'target_unit': 'issue_causal_M5_ATR', 'horizon_ns': TICK_NS,
        'source_regression_dtype': headers['regression']['dtype'], 'target_storage_dtype': '<f8',
        'canonical_promotion': 'exact_saved_regression_columns_0_to_6_F32_promoted_or_F64_preserved_no_downcast',
        'source_certificate': _ref(source_certificate_ref), 'source_arrays': source,
        'source_schema': _ref(source_schema_ref), 'source_certificate_semantic_sha256': _sha(source_certificate),
        'original_target_contract_sha256': source_schema['contract_sha256'],
        'source_array_headers': headers, 'rows': n, 'lower_ns': source_certificate['lower_ns'],
        'fit_cutoff_ns': fit_cutoff_ns, 'issue_ns_sha256': source_certificate['issue_ns_sha256'],
        'source_rows_sha256': source_certificate['source_rows_sha256'],
        'expected_known_counts': list(expected_known_counts), 'batch_rows': batch_rows,
        'unknown': 'NaN_false_minus1_preserving_full_issue_axis', 'six_path_masks_identical': True,
        'MAE_domain': 'nonnegative_lower_le_upper_on_identical_pair_masks',
        'statistics': 'one_own_FIT_population_F64_mean_and_uncentered_RMS_per_canonical_target',
        'model_input': False, 'state_targets_changed': False, 'SCORE_statistics': False,
        'input_normalization_refit': False, 'epsilon_used': False, 'clipping_used': False,
        'training_or_trade_authority': False})


def _require_task(task):
    task = _sealed(task, 'TASK_SEAL')
    _need(task.get('schema_version') == SCHEMA + '_task' and task.get('fold_id') == 'F1'
        and task.get('population_role') == 'FIT' and task.get('supervised_timeframe') == 'M5'
        and task.get('timeframes') == list(TIMEFRAMES) and task.get('target_names') == list(TARGET_NAMES)
        and task.get('source_columns') == list(range(7)) and task.get('source_coordinates') == _coordinates()
        and task.get('target_unit') == 'issue_causal_M5_ATR' and task.get('horizon_ns') == TICK_NS
        and task.get('source_regression_dtype') in ('<f4', '<f8') and task.get('target_storage_dtype') == '<f8'
        and task.get('canonical_promotion') == 'exact_saved_regression_columns_0_to_6_F32_promoted_or_F64_preserved_no_downcast'
        and task.get('unknown') == 'NaN_false_minus1_preserving_full_issue_axis'
        and task.get('six_path_masks_identical') is True
        and task.get('MAE_domain') == 'nonnegative_lower_le_upper_on_identical_pair_masks'
        and task.get('statistics') == 'one_own_FIT_population_F64_mean_and_uncentered_RMS_per_canonical_target'
        and all(task.get(k) is False for k in ('model_input', 'state_targets_changed', 'SCORE_statistics',
            'input_normalization_refit', 'epsilon_used', 'clipping_used', 'training_or_trade_authority')),
        'TASK_IDENTITY')
    for k in ('design_ref', 'source_certificate', 'source_arrays', 'source_schema'): _ref(task[k])
    _need(type(task['rows']) is int and task['rows'] > 0 and type(task['lower_ns']) is int
        and type(task['fit_cutoff_ns']) is int and 0 < task['lower_ns'] < task['fit_cutoff_ns'] <= TEST_END_NS
        and task['lower_ns'] % TICK_NS == task['fit_cutoff_ns'] % TICK_NS == 0
        and type(task['batch_rows']) is int and task['batch_rows'] > 0
        and type(task['expected_known_counts']) is list and len(task['expected_known_counts']) == 7
        and all(type(n) is int and 0 <= n <= task['rows'] for n in task['expected_known_counts'])
        and all(_hash(task[k]) for k in ('issue_ns_sha256', 'source_rows_sha256',
            'original_target_contract_sha256', 'source_certificate_semantic_sha256')), 'TASK_METADATA')
    return task


def _domain(targets, *, lower_ns, upper_ns):
    _need(type(targets) is dict and set(targets) == set(TARGET_KEYS)
        and all(isinstance(a, np.ndarray) and not a.dtype.hasobject for a in targets.values()), 'TARGET_KEYS')
    issue, rows, y, mask, available = (targets[k] for k in TARGET_KEYS); n = len(issue)
    _need(n > 0 and issue.dtype == rows.dtype == np.dtype('<i8') and issue.shape == rows.shape == (n,)
        and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0) and np.all(rows >= 0)
        and np.all(issue >= lower_ns) and np.all(issue < upper_ns) and np.all(issue % TICK_NS == 0)
        and np.all(issue <= np.iinfo(np.int64).max - TICK_NS)
        and y.dtype == np.dtype('<f8') and mask.dtype == np.bool_ and available.dtype == np.dtype('<i8')
        and y.shape == mask.shape == available.shape == (n, 7), 'TARGET_AXES_DTYPES')
    _need(np.isfinite(y[mask]).all() and np.isnan(y[~mask]).all()
        and np.all(mask[:, 1:] == mask[:, 1:2])
        and np.array_equal(available, np.where(mask, issue[:, None] + TICK_NS, -1))
        and np.all(available[mask] < upper_ns), 'TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS')
    for low, high in ((2, 3), (5, 6)):
        _need(np.array_equal(mask[:, low], mask[:, high]) and np.all(y[mask[:, low], low] >= 0)
            and np.all(y[mask[:, high], high] >= y[mask[:, low], low]), 'TARGET_MAE_DOMAIN')
    return n


def _certificate(task, targets, source_certificate, source_certificate_ref, role):
    n = _domain(targets, lower_ns=source_certificate['lower_ns'], upper_ns=source_certificate['upper_ns'])
    return _seal({'schema_version': SCHEMA + '_target_certificate', 'task_contract_sha256': task['contract_sha256'],
        'fold_id': 'F1', 'population_role': role, 'rows': n, 'target_names': list(TARGET_NAMES),
        'lower_ns': source_certificate['lower_ns'], 'upper_ns': source_certificate['upper_ns'],
        'fit_cutoff_ns': task['fit_cutoff_ns'], 'source_certificate': _ref(source_certificate_ref),
        'source_arrays': _ref(source_certificate['arrays']), 'source_schema': task['source_schema'],
        'original_target_contract_sha256': task['original_target_contract_sha256'],
        'source_regression_dtype': source_certificate['array_headers']['regression']['dtype'],
        'target_storage_dtype': '<f8', 'issue_ns_sha256': _array_sha(targets['issue_ns']),
        'source_rows_sha256': _array_sha(targets['source_rows']), 'array_headers': _headers(targets),
        'known_counts': targets['target_mask'].sum(axis=0).tolist(),
        'unknown_counts': (~targets['target_mask']).sum(axis=0).tolist(),
        'source_array_headers': {k: copy.deepcopy(source_certificate['array_headers'][k]) for k in SOURCE_KEYS},
        'target_statistics_fits': 0, 'model_constructions': 0, 'NN_forwards': 0, 'TEST_rows': 0,
        'input_normalization_refit': False, 'state_targets_changed': False})


def _project(source_arrays, cert, task, *, max_rows):
    _need(type(source_arrays) is dict and set(source_arrays) == set(SOURCE_KEYS)
        and all(isinstance(a, np.ndarray) and not a.dtype.hasobject for a in source_arrays.values()), 'SOURCE_ARRAY_KEYS')
    expected = {k: cert['array_headers'][k] for k in SOURCE_KEYS}
    _need(_headers(source_arrays) == expected, 'SOURCE_ARRAY_BYTES')
    issue, rows = source_arrays['issue_ns'], source_arrays['source_rows']; n = len(issue)
    _need(type(max_rows) is int and 0 < n <= max_rows and n == cert['rows'], 'MAX_ROWS')
    # Only promote the canonical saved array; F64 source values are never downcast.
    targets = {'issue_ns': issue.copy(), 'source_rows': rows.copy(),
        'target_atr': np.array(source_arrays['regression'][:, :7], dtype=np.float64, order='C', copy=True),
        'target_mask': source_arrays['regression_mask'][:, :7].copy(),
        'target_available_ns': source_arrays['regression_available_ns'][:, :7].copy()}
    _domain(targets, lower_ns=cert['lower_ns'], upper_ns=cert['upper_ns'])
    _need(_array_sha(issue) == cert['issue_ns_sha256'] and _array_sha(rows) == cert['source_rows_sha256'], 'SOURCE_JOIN')
    for a in targets.values(): a.flags.writeable = False
    return targets


def project_fit_targets(*, source_arrays, source_certificate, source_schema, task_contract, max_rows):
    task = _require_task(task_contract)
    expected = fit_task_contract(source_certificate=source_certificate,
        source_certificate_ref=task['source_certificate'], source_schema=source_schema,
        source_schema_ref=task['source_schema'], design_ref=task['design_ref'], fit_cutoff_ns=task['fit_cutoff_ns'],
        expected_known_counts=task['expected_known_counts'], batch_rows=task['batch_rows'])
    _need(task == expected, 'FIT_TASK_SOURCE_BINDING')
    targets = _project(source_arrays, source_certificate, task, max_rows=max_rows)
    cert = _certificate(task, targets, source_certificate, task['source_certificate'], 'FIT')
    _need(cert['known_counts'] == task['expected_known_counts'], 'EXPECTED_FIT_SUPPORT')
    return targets, cert


def prefit_batch_support(target_mask, *, batch_rows):
    _need(isinstance(target_mask, np.ndarray) and target_mask.dtype == np.bool_ and target_mask.ndim == 2
        and target_mask.shape[0] > 0 and target_mask.shape[1] == 7 and type(batch_rows) is int and batch_rows > 0,
        'BATCH_SUPPORT_ARGUMENTS')
    n = len(target_mask); counts = [target_mask[i:i + batch_rows].sum(axis=0).tolist() for i in range(0, n, batch_rows)]
    missing = [i for i, row in enumerate(counts) if not all(v > 0 for v in row)]
    return {'batch_rows': batch_rows, 'rows': n, 'batches': len(counts), 'tail_rows': n % batch_rows,
        'known_counts_by_batch': counts, 'unsupported_batch_indices': missing,
        'all_batches_all_targets_supported': not missing,
        'rule': 'canonical_all_issue_order_full_batches_and_tail_no_label_sampling'}


def _factory(means):
    _need(type(means) is list and len(means) == 7 and all(type(v) is float and math.isfinite(v) for v in means),
        'FACTORY_MEANS')
    gaps = [means[3] - means[2], means[6] - means[5]]
    _need(means[2] > 0 and means[5] > 0 and all(v > 0 and math.isfinite(v) for v in gaps),
        'POSITIVE_FIT_MAE_LOWER_AND_GAP_MEANS')
    latent = np.asarray([means[0], means[1], math.sqrt(means[2]), math.sqrt(gaps[0]),
        means[4], math.sqrt(means[5]), math.sqrt(gaps[1])], np.float32)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        decoded = latent.copy()
        decoded[2] = latent[2] * latent[2]
        decoded[3] = decoded[2] + latent[3] * latent[3]
        decoded[5] = latent[5] * latent[5]
        decoded[6] = decoded[5] + latent[6] * latent[6]
        actual_gaps = np.asarray([decoded[3] - decoded[2], decoded[6] - decoded[5]], np.float32)
    _need(np.isfinite(latent).all() and np.isfinite(decoded).all() and np.isfinite(actual_gaps).all()
        and decoded[2] > 0 and decoded[5] > 0 and np.all(actual_gaps > 0), 'POSITIVE_FINITE_F32_FACTORY_DECODE')
    return latent.tolist(), decoded.tolist(), actual_gaps.tolist()


def _require_certificate(cert, task, role):
    cert = _sealed(cert, 'CERTIFICATE_SEAL')
    _need(cert.get('schema_version') == SCHEMA + '_target_certificate' and cert.get('population_role') == role
        and cert.get('fold_id') == 'F1' and cert.get('task_contract_sha256') == task['contract_sha256']
        and cert.get('target_names') == list(TARGET_NAMES) and cert.get('target_storage_dtype') == '<f8'
        and cert.get('fit_cutoff_ns') == task['fit_cutoff_ns'] and cert.get('source_schema') == task['source_schema']
        and cert.get('original_target_contract_sha256') == task['original_target_contract_sha256']
        and all(cert.get(k) == 0 for k in ('target_statistics_fits', 'model_constructions', 'NN_forwards', 'TEST_rows'))
        and cert.get('input_normalization_refit') is False and cert.get('state_targets_changed') is False,
        'CERTIFICATE_IDENTITY')
    if role == 'FIT':
        _need(all(cert[k] == task[k] for k in ('rows', 'lower_ns', 'issue_ns_sha256', 'source_rows_sha256',
            'source_certificate', 'source_arrays', 'source_regression_dtype', 'source_array_headers'))
            and cert['upper_ns'] == task['fit_cutoff_ns'] and cert['known_counts'] == task['expected_known_counts'],
            'FIT_CERTIFICATE_IDENTITY')
    n = cert['rows']; known, unknown = cert['known_counts'], cert['unknown_counts']; h = cert['array_headers']
    _need(type(n) is int and n > 0 and type(known) is list and type(unknown) is list and len(known) == len(unknown) == 7
        and all(type(a) is int and type(b) is int and a >= 0 and b >= 0 and a + b == n for a, b in zip(known, unknown))
        and len(set(known[1:])) == 1 and type(h) is dict and set(h) == set(TARGET_KEYS), 'CERTIFICATE_SUPPORT')
    for k, shape, dtype in [('issue_ns', [n], '<i8'), ('source_rows', [n], '<i8'),
            ('target_atr', [n, 7], '<f8'), ('target_mask', [n, 7], '|b1'), ('target_available_ns', [n, 7], '<i8')]:
        _need(type(h[k]) is dict and set(h[k]) == {'shape', 'dtype', 'sha256'} and h[k]['shape'] == shape
            and h[k]['dtype'] == dtype and _hash(h[k]['sha256']), 'CERTIFICATE_HEADER:' + k)
    _need(h['issue_ns']['sha256'] == cert['issue_ns_sha256'] and h['source_rows']['sha256'] == cert['source_rows_sha256'],
        'CERTIFICATE_AXIS_HEADERS')
    return cert


def fit_statistics(*, targets, target_certificate, task_contract):
    task = _require_task(task_contract); cert = _require_certificate(target_certificate, task, 'FIT')
    _domain(targets, lower_ns=task['lower_ns'], upper_ns=task['fit_cutoff_ns'])
    _need(_headers(targets) == cert['array_headers'], 'STATISTICS_TARGET_BYTES')
    y, mask = targets['target_atr'], targets['target_mask']; means, rms, counts, signs = [], [], [], []
    for j in range(7):
        a = y[mask[:, j], j]
        _need(len(a) > 0, 'STATISTICS_ZERO_SUPPORT')
        with np.errstate(over='ignore', invalid='ignore'):
            mean = float(np.mean(a, dtype=np.float64)); scale = float(np.sqrt(np.mean(np.square(a), dtype=np.float64)))
        _need(math.isfinite(mean) and math.isfinite(scale) and scale > 0, 'STATISTICS_POSITIVE_RMS')
        means.append(mean); rms.append(scale); counts.append(len(a))
        signs.append({'negative': int((a < 0).sum()), 'zero': int((a == 0).sum()), 'positive': int((a > 0).sum())})
    latent, decoded, gaps = _factory(means)
    return _seal({'schema_version': SCHEMA + '_FIT_statistics', 'task_contract_sha256': task['contract_sha256'],
        'target_certificate_sha256': cert['contract_sha256'], 'target_names': list(TARGET_NAMES),
        'rows': task['rows'], 'fit_cutoff_ns': task['fit_cutoff_ns'], 'issue_ns_sha256': task['issue_ns_sha256'],
        'source_rows_sha256': task['source_rows_sha256'], 'target_array_headers': copy.deepcopy(cert['array_headers']),
        'fit_mean_atr_float64': means, 'fit_rms_atr_float64': rms, 'known_counts': counts,
        'unknown_counts': [task['rows'] - v for v in counts], 'sign_counts': signs,
        'factory_latent_bias_float32': latent, 'factory_decoded_mean_atr_float32': decoded,
        'factory_decoded_MAE_gaps_float32': gaps, 'positive_MAE_pair_preconditions': True,
        'prefit_batch_support': prefit_batch_support(mask, batch_rows=task['batch_rows']),
        'FIT_population_count': 1, 'target_statistics_fits': 1, 'input_normalization_refit': False,
        'SCORE_statistics': False, 'epsilon_used': False, 'clipping_used': False,
        'model_constructions': 0, 'NN_forwards': 0, 'TEST_rows': 0,
        'estimator': 'F64_mean_and_sqrt_mean_square_of_exact_canonical_targets_no_centering'})


def require_model_data(task_contract, target_certificate, fit_statistics):
    task = _require_task(task_contract); cert = _require_certificate(target_certificate, task, 'FIT')
    stats = _sealed(fit_statistics, 'STATISTICS_SEAL')
    _need(stats.get('schema_version') == SCHEMA + '_FIT_statistics'
        and stats.get('task_contract_sha256') == task['contract_sha256']
        and stats.get('target_certificate_sha256') == cert['contract_sha256']
        and all(stats.get(k) == task[k] for k in ('target_names', 'rows', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256'))
        and stats.get('target_array_headers') == cert['array_headers']
        and stats.get('known_counts') == cert['known_counts'] and stats.get('unknown_counts') == cert['unknown_counts']
        and stats.get('FIT_population_count') == stats.get('target_statistics_fits') == 1
        and stats.get('positive_MAE_pair_preconditions') is True
        and stats.get('estimator') == 'F64_mean_and_sqrt_mean_square_of_exact_canonical_targets_no_centering'
        and all(stats.get(k) is False for k in ('input_normalization_refit', 'SCORE_statistics', 'epsilon_used', 'clipping_used'))
        and all(stats.get(k) == 0 for k in ('model_constructions', 'NN_forwards', 'TEST_rows')), 'STATISTICS_IDENTITY')
    means, rms = stats['fit_mean_atr_float64'], stats['fit_rms_atr_float64']
    _need(type(rms) is list and len(rms) == 7 and all(type(v) is float and math.isfinite(v) and v > 0 for v in rms)
        and all(type(c) is int and c > 0 for c in stats['known_counts']), 'STATISTICS_FINITE_POSITIVE')
    signs = stats.get('sign_counts')
    _need(type(signs) is list and len(signs) == 7 and all(type(row) is dict
        and set(row) == {'negative', 'zero', 'positive'}
        and all(type(v) is int and v >= 0 for v in row.values())
        and sum(row.values()) == stats['known_counts'][j] for j, row in enumerate(signs))
        and all(signs[j]['negative'] == 0 for j in (2, 3, 5, 6)), 'STATISTICS_SIGN_COUNTS')
    latent, decoded, gaps = _factory(means)
    _need(stats['factory_latent_bias_float32'] == latent and stats['factory_decoded_mean_atr_float32'] == decoded
        and stats['factory_decoded_MAE_gaps_float32'] == gaps, 'FACTORY_METADATA_PARITY')
    support = stats['prefit_batch_support']; b = task['batch_rows']; n = task['rows']
    _need(type(support) is dict and support.get('batch_rows') == b and support.get('rows') == n
        and support.get('batches') == (n + b - 1) // b and support.get('tail_rows') == n % b
        and support.get('rule') == 'canonical_all_issue_order_full_batches_and_tail_no_label_sampling'
        and type(support.get('known_counts_by_batch')) is list
        and len(support['known_counts_by_batch']) == support['batches'], 'PREFIT_BATCH_GEOMETRY')
    counts = support['known_counts_by_batch']
    _need(all(type(row) is list and len(row) == 7 and all(type(v) is int and 0 <= v <= min(b, n - i*b) for v in row)
        for i, row in enumerate(counts)) and [sum(row[j] for row in counts) for j in range(7)] == stats['known_counts'],
        'PREFIT_BATCH_COUNTS')
    missing = [i for i, row in enumerate(counts) if not all(v > 0 for v in row)]
    _need(support.get('unsupported_batch_indices') == missing and support.get('all_batches_all_targets_supported') == (not missing)
        and not missing, 'PREFIT_BATCH_SUPPORT_BLOCKED')
    return task, cert, stats


def project_score_targets(*, source_arrays, source_certificate, source_certificate_ref, source_schema,
        task_contract, fit_target_certificate, fit_statistics, max_rows, expected_known_counts):
    task, _, _ = require_model_data(task_contract, fit_target_certificate, fit_statistics)
    source, headers = _source_metadata(source_certificate, source_certificate_ref, source_schema, task['source_schema'], 'SCORE')
    _need(source_schema['contract_sha256'] == task['original_target_contract_sha256']
        and source_certificate['lower_ns'] >= task['fit_cutoff_ns']
        and headers['regression']['dtype'] == task['source_regression_dtype'], 'SCORE_OWN_PREFIX')
    targets = _project(source_arrays, source_certificate, task, max_rows=max_rows)
    cert = _certificate(task, targets, source_certificate, source_certificate_ref, 'SCORE')
    _need(type(expected_known_counts) in (list, tuple) and cert['known_counts'] == list(expected_known_counts),
        'EXPECTED_SCORE_SUPPORT')
    return targets, cert


def state_eval_masks(*, targets, native_state, native_source_rows):
    """Fixed exact-window evaluation only; never removes rows or changes target masks."""
    _need(type(native_state) is dict and all(k in native_state for k in
        ('issue_ns', 'target_start_ns', 'validity_ns', 'mature', 'activity_known', 'activity', 'side_known', 'side_up')),
        'STATE_FIELDS')
    issue = targets['issue_ns']; n = len(issue)
    _need(np.array_equal(native_state['issue_ns'], issue) and native_state['issue_ns'].dtype == np.int64
        and isinstance(native_source_rows, np.ndarray) and native_source_rows.dtype == np.int64
        and np.array_equal(native_source_rows, targets['source_rows']), 'STATE_ISSUE_SOURCE_JOIN')
    for k in ('target_start_ns', 'validity_ns', 'mature', 'activity_known', 'activity', 'side_known', 'side_up'):
        a = native_state[k]; dtype = np.int64 if k in ('target_start_ns', 'validity_ns') else np.bool_
        _need(isinstance(a, np.ndarray) and a.dtype == dtype and a.shape == (n, 5), 'STATE_AXES:' + k)
    exact = (native_state['target_start_ns'][:, 0] == issue) & (native_state['validity_ns'][:, 0] == issue + TICK_NS)
    activity_known = native_state['activity_known'][:, 0]; activity = native_state['activity'][:, 0]
    side_known = native_state['side_known'][:, 0]; side_up = native_state['side_up'][:, 0]
    _need(not np.any(activity_known & ~native_state['mature'][:, 0]) and not np.any(activity & ~activity_known)
        and not np.any(side_known & ~(activity_known & activity)) and not np.any(side_up & ~side_known), 'STATE_MASK_DOMAIN')
    path = targets['target_mask'][:, 1]
    masks = {'exact_window': exact, 'path_known': path,
        'activity_known_exact': exact & activity_known, 'ACTIVE_exact': exact & activity_known & activity,
        'FLAT_exact': exact & activity_known & ~activity, 'side_known_exact': exact & side_known,
        'UP_exact': exact & side_known & side_up, 'DOWN_exact': exact & side_known & ~side_up}
    table = [[int(((exact == e) & (path == k)).sum()) for k in (False, True)] for e in (False, True)]
    return {'masks': masks, 'report': {'rows': n, 'exact_window_by_path_known_2x2': table,
        'table_rows': ['different_window', 'exact_window'], 'table_columns': ['path_unknown', 'path_known'],
        'counts': {k: int(v.sum()) for k, v in masks.items()}, 'training_filter': False,
        'source_issue_ns_sha256': _array_sha(issue), 'source_rows_sha256': _array_sha(native_source_rows)}}
