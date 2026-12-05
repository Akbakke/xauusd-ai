"""Synthetic semantic gates only; no provider, archive or model is opened."""
import copy
import math

import numpy as np
import pytest

from gx1.contracts import native_m5_low_adverse_targets_v1 as owner
from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract


REF = {'path': '/synthetic/F1_MODEL_SCHEMA.json', 'sha256': 'a' * 64}
DESIGN = {'path': '/synthetic/M5_DESIGN.json', 'sha256': 'b' * 64}


def _case(n=193, *, dtype=np.float64, role='FIT', mutate=None):
    lower = int(np.datetime64('2021-01-01' if role == 'FIT' else '2022-01-01', 'ns').astype(np.int64))
    upper = int(np.datetime64('2022-01-01' if role == 'FIT' else '2023-01-01', 'ns').astype(np.int64))
    issue = lower + np.arange(n, dtype=np.int64) * owner.TICK_NS
    i = np.arange(n)
    y = np.zeros((n, 35), dtype=dtype)
    y[:, 0] = -1 + i * .1
    y[:, 1] = .8 + (i % 3) * .1
    y[:, 2] = .1 + (i % 2) * .02
    y[:, 3] = y[:, 2] + .4 + (i % 3) * .1
    y[:, 4] = .6 - (i % 4) * .4
    y[:, 5] = .2 + (i % 2) * .03
    y[:, 6] = y[:, 5] + .5 + (i % 4) * .02
    arrays = {'issue_ns': issue, 'source_rows': np.arange(n, dtype=np.int64) + 1000,
        'regression': y, 'regression_mask': np.ones((n, 35), bool),
        'regression_available_ns': np.repeat((issue + owner.TICK_NS)[:, None], 35, axis=1)}
    if mutate is not None: mutate(arrays)
    coordinates = []
    for tf_index, tf in enumerate(owner.TIMEFRAMES):
        coordinates.append({'name': 'terminal.' + tf + '.ATR', 'field': 'terminal_move_atr', 'index': [tf_index],
            'mask': 'terminal_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
        for side, name in enumerate(('UP', 'DOWN')):
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                coordinates.append({'name': field + '.' + tf + '.' + name + '.ATR', 'field': field + '_atr',
                    'index': [tf_index, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
    schema = owner._seal({'schema_version': 'gx1_native_m5_price_path_dataset_v1_model_schema',
        'fold_id': 'F1', 'base_target_contract_sha256': issue_path_contract()['contract_sha256'],
        'timeframes': list(owner.TIMEFRAMES), 'side_order': ['UP', 'DOWN'], 'model_input': False,
        'unknown_float': 'NaN_with_false_mask', 'regression': coordinates,
        'regression_names': [v['name'] for v in coordinates]})
    cert = {'schema_version': 'gx1_native_m5_price_path_dataset_v1_population_certificate',
        'fold_id': 'F1', 'population_role': role, 'M1_used': False, 'TEST_rows': 0,
        'rows': n, 'lower_ns': lower, 'upper_ns': upper, 'model_schema': REF,
        'target_contract_sha256': schema['contract_sha256'],
        'arrays': {'path': '/synthetic/F1_' + role + '_TARGETS.npz', 'sha256': 'c' * 64},
        'array_headers': owner._headers(arrays), 'issue_ns_sha256': owner._array_sha(arrays['issue_ns']),
        'source_rows_sha256': owner._array_sha(arrays['source_rows'])}
    return arrays, cert, schema


def _task(arrays, cert, schema, *, batch_rows=96):
    return owner.fit_task_contract(source_certificate=cert,
        source_certificate_ref={'path': '/synthetic/F1_FIT_CERTIFICATE.json', 'sha256': 'd' * 64},
        source_schema=schema, source_schema_ref=REF, design_ref=DESIGN, fit_cutoff_ns=cert['upper_ns'],
        expected_known_counts=arrays['regression_mask'][:, :7].sum(axis=0).tolist(), batch_rows=batch_rows)


def _project(arrays, cert, schema, *, batch_rows=96):
    task = _task(arrays, cert, schema, batch_rows=batch_rows)
    targets, certificate = owner.project_fit_targets(source_arrays=arrays, source_certificate=cert,
        source_schema=schema, task_contract=task, max_rows=cert['rows'])
    return task, targets, certificate


def _qualified(n=193, *, mutate=None, batch_rows=96):
    a, c, schema = _case(n, mutate=mutate)
    task, targets, cert = _project(a, c, schema, batch_rows=batch_rows)
    stats = owner.fit_statistics(targets=targets, target_certificate=cert, task_contract=task)
    owner.require_model_data(task, cert, stats)
    return task, targets, cert, stats


def _unknown(a, row, columns):
    a['regression_mask'][row, columns] = False
    a['regression'][row, columns] = np.nan
    a['regression_available_ns'][row, columns] = -1


def test_saved_F64_precision_is_not_quantized_to_F32():
    a, c, s = _case(mutate=lambda a: a['regression'].__setitem__((0, 0), 1 + 2**-40))
    task, target, cert = _project(a, c, s)
    assert target['target_atr'][0, 0] == 1 + 2**-40
    assert target['target_atr'][0, 0] != float(np.float32(1 + 2**-40))
    assert np.array_equal(target['target_atr'], a['regression'][:, :7])
    assert task['source_regression_dtype'] == '<f8' and cert['target_storage_dtype'] == '<f8'
    assert all(not x.flags.writeable for x in target.values())


def test_saved_F32_is_only_promoted_to_F64():
    a, c, s = _case(dtype=np.float32)
    task, target, _ = _project(a, c, s)
    assert target['target_atr'].dtype == np.float64
    assert np.array_equal(target['target_atr'], a['regression'][:, :7].astype(np.float64))
    assert task['source_regression_dtype'] == '<f4'


def test_projected_single_row_is_an_owned_snapshot():
    a, c, s = _case(1)
    _, target, _ = _project(a, c, s)
    before = target['target_atr'].copy()
    a['regression'][0, 0] = 99
    assert np.array_equal(target['target_atr'], before)


def test_unknown_and_distinct_terminal_mask_keep_the_whole_axis():
    def mutate(a):
        _unknown(a, 2, 0)
        _unknown(a, 3, slice(1, 7))
    task, target, cert, stats = _qualified(mutate=mutate)
    assert len(target['issue_ns']) == 193
    assert cert['known_counts'] == [192] * 7 and cert['unknown_counts'] == [1] * 7
    assert not np.array_equal(target['target_mask'][:, 0], target['target_mask'][:, 1])
    assert np.isnan(target['target_atr'][~target['target_mask']]).all()
    assert np.all(target['target_available_ns'][~target['target_mask']] == -1)
    assert stats['FIT_population_count'] == stats['target_statistics_fits'] == 1


@pytest.mark.parametrize('mutation,reason', [
    (lambda a: a['regression'].__setitem__((0, 2), -.1), 'TARGET_MAE_DOMAIN'),
    (lambda a: a['regression'].__setitem__((0, 3), .01), 'TARGET_MAE_DOMAIN'),
    (lambda a: a['regression'].__setitem__((0, 1), np.nan), 'TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS'),
    (lambda a: a['regression'].__setitem__((0, 1), np.inf), 'TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS'),
    (lambda a: a['regression_available_ns'].__setitem__((0, 1), 0), 'TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS'),
    (lambda a: _unknown(a, 0, 2), 'TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS'),
    (lambda a: a['issue_ns'].__setitem__(1, a['issue_ns'][0]), 'TARGET_AXES_DTYPES'),
    (lambda a: a['source_rows'].__setitem__(1, a['source_rows'][0]), 'TARGET_AXES_DTYPES'),
])
def test_semantically_invalid_but_header_bound_source_is_rejected(mutation, reason):
    a, c, s = _case(mutate=mutation)
    with pytest.raises(RuntimeError, match=reason): _project(a, c, s)


def test_unknown_zero_and_unknown_availability_are_not_silently_repaired():
    for bad in ('value', 'availability'):
        def mutate(a):
            _unknown(a, 0, slice(1, 7))
            if bad == 'value': a['regression'][0, 2] = 0
            else: a['regression_available_ns'][0, 2] = 0
        a, c, s = _case(mutate=mutate)
        with pytest.raises(RuntimeError, match='TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS'): _project(a, c, s)


def test_source_hash_mismatch_rejected_before_projection():
    a, c, s = _case(); task = _task(a, c, s)
    a['regression'][0, 0] += 1
    with pytest.raises(RuntimeError, match='SOURCE_ARRAY_BYTES'):
        owner.project_fit_targets(source_arrays=a, source_certificate=c, source_schema=s, task_contract=task, max_rows=193)


def test_higher_timeframe_or_H1_contrast_schema_cannot_alias_M5():
    a, c, s = _case(); s.pop('contract_sha256'); s['regression'][0]['index'] = [2]
    s = owner._seal(s); c['target_contract_sha256'] = s['contract_sha256']
    with pytest.raises(RuntimeError, match='SOURCE_IDENTITY_COORDINATES'): _task(a, c, s)


def test_known_endpoint_at_cutoff_is_excluded_not_used_for_FIT():
    def mutate(a):
        issue = int(np.datetime64('2022-01-01', 'ns').astype(np.int64)) - owner.TICK_NS
        a['issue_ns'][:] = issue + np.arange(len(a['issue_ns']), dtype=np.int64) * owner.TICK_NS
        a['regression_available_ns'][:] = a['issue_ns'][:, None] + owner.TICK_NS
    a, c, s = _case(1, mutate=mutate)
    with pytest.raises(RuntimeError, match='TARGET_UNKNOWN_AVAILABILITY_PATH_MASKS'): _project(a, c, s)


def test_analytic_signed_mean_RMS_and_sign_counts():
    def mutate(a): a['regression'][:, 0] = [-3, -2, -1, 0, 1, 2, 3]
    _, _, _, stats = _qualified(7, mutate=mutate, batch_rows=3)
    assert stats['fit_mean_atr_float64'][0] == 0
    assert stats['fit_rms_atr_float64'][0] == 2
    assert stats['sign_counts'][0] == {'negative': 3, 'zero': 1, 'positive': 3}
    z = np.asarray(stats['factory_latent_bias_float32'], np.float32)
    expected = z.copy()
    expected[2] = np.float32(z[2] * z[2]); expected[3] = np.float32(expected[2] + np.float32(z[3] * z[3]))
    expected[5] = np.float32(z[5] * z[5]); expected[6] = np.float32(expected[5] + np.float32(z[6] * z[6]))
    assert expected.tolist() == stats['factory_decoded_mean_atr_float32']
    assert np.all(expected[[2, 5]] > 0) and np.all(expected[[3, 6]] > expected[[2, 5]])


@pytest.mark.parametrize('kind', ['zero_RMS', 'zero_gap', 'F32_gap_collapses'])
def test_nonpositive_or_unencodable_factory_precondition_blocks(kind):
    def mutate(a):
        if kind == 'zero_RMS': a['regression'][:, 2] = 0
        elif kind == 'zero_gap': a['regression'][:, 3] = a['regression'][:, 2]
        else:
            a['regression'][:, 2] = 1
            a['regression'][:, 3] = 1 + 1e-12
    a, c, s = _case(mutate=mutate); task, targets, cert = _project(a, c, s)
    with pytest.raises(RuntimeError, match='POSITIVE_RMS|POSITIVE_FIT_MAE|POSITIVE_FINITE_F32_FACTORY'):
        owner.fit_statistics(targets=targets, target_certificate=cert, task_contract=task)


def test_B96_and_one_row_tail_require_all_seven_coordinate_supports():
    task, _, cert, stats = _qualified()
    support = stats['prefit_batch_support']
    assert support['batch_rows'] == 96 and support['batches'] == 3 and support['tail_rows'] == 1
    assert support['known_counts_by_batch'] == [[96] * 7, [96] * 7, [1] * 7]
    def mutate(a): _unknown(a, 192, 0)
    a, c, s = _case(mutate=mutate); task, targets, cert = _project(a, c, s)
    blocked = owner.fit_statistics(targets=targets, target_certificate=cert, task_contract=task)
    assert blocked['prefit_batch_support']['unsupported_batch_indices'] == [2]
    assert blocked['prefit_batch_support']['known_counts_by_batch'][2] == [0, 1, 1, 1, 1, 1, 1]
    with pytest.raises(RuntimeError, match='PREFIT_BATCH_SUPPORT_BLOCKED'): owner.require_model_data(task, cert, blocked)


@pytest.mark.parametrize('key,value,reason', [
    ('target_statistics_fits', 2, 'STATISTICS_IDENTITY'),
    ('rows', 194, 'STATISTICS_IDENTITY'),
    ('target_certificate_sha256', 'f' * 64, 'STATISTICS_IDENTITY'),
    ('fit_rms_atr_float64', [0.] * 7, 'STATISTICS_FINITE_POSITIVE'),
    ('factory_latent_bias_float32', [1.] * 7, 'FACTORY_METADATA_PARITY'),
    ('sign_counts', [], 'STATISTICS_SIGN_COUNTS'),
])
def test_resealed_statistics_tamper_rejected(key, value, reason):
    task, _, cert, stats = _qualified(); changed = {k: copy.deepcopy(v) for k, v in stats.items() if k != 'contract_sha256'}
    changed[key] = value; changed = owner._seal(changed)
    with pytest.raises(RuntimeError, match=reason): owner.require_model_data(task, cert, changed)


def test_SCORE_uses_same_targets_frozen_FIT_stats_and_zero_new_statistics():
    task, _, fit_cert, stats = _qualified(); before = copy.deepcopy(stats)
    a, c, schema = _case(role='SCORE')
    targets, cert = owner.project_score_targets(source_arrays=a, source_certificate=c,
        source_certificate_ref={'path': '/synthetic/F1_SCORE_CERTIFICATE.json', 'sha256': 'e' * 64},
        source_schema=schema, task_contract=task, fit_target_certificate=fit_cert, fit_statistics=stats,
        max_rows=193, expected_known_counts=[193] * 7)
    assert stats == before and cert['population_role'] == 'SCORE' and cert['target_statistics_fits'] == 0
    assert np.array_equal(targets['target_atr'], a['regression'][:, :7])
    assert cert['fit_cutoff_ns'] == task['fit_cutoff_ns']


def test_SCORE_cannot_precede_own_FIT_prefix():
    task, _, fit_cert, stats = _qualified(); a, c, schema = _case(role='SCORE')
    c['lower_ns'] = task['lower_ns']
    with pytest.raises(RuntimeError, match='SCORE_OWN_PREFIX'):
        owner.project_score_targets(source_arrays=a, source_certificate=c,
            source_certificate_ref={'path': '/synthetic/F1_SCORE_CERTIFICATE.json', 'sha256': 'e' * 64},
            source_schema=schema, task_contract=task, fit_target_certificate=fit_cert,
            fit_statistics=stats, max_rows=193, expected_known_counts=[193] * 7)


def _state(targets):
    n = len(targets['issue_ns']); issue = targets['issue_ns']
    return {'issue_ns': issue.copy(), 'target_start_ns': np.repeat(issue[:, None], 5, axis=1),
        'validity_ns': np.repeat((issue + owner.TICK_NS)[:, None], 5, axis=1),
        'mature': np.ones((n, 5), bool), 'activity_known': np.ones((n, 5), bool),
        'activity': np.ones((n, 5), bool), 'side_known': np.ones((n, 5), bool),
        'side_up': np.zeros((n, 5), bool)}


def test_exact_window_eval_reports_mismatches_without_training_selection():
    def mutate(a): _unknown(a, 0, slice(1, 7))
    _, targets, _, _ = _qualified(3, mutate=mutate)
    state = _state(targets); state['target_start_ns'][1, 0] += owner.TICK_NS
    state['validity_ns'][1, 0] += owner.TICK_NS
    before = targets['target_mask'].copy()
    result = owner.state_eval_masks(targets=targets, native_state=state, native_source_rows=targets['source_rows'])
    assert result['report']['exact_window_by_path_known_2x2'] == [[0, 1], [1, 1]]
    assert result['report']['training_filter'] is False and result['report']['rows'] == 3
    assert np.array_equal(targets['target_mask'], before)
    assert result['masks']['side_known_exact'].tolist() == [True, False, True]


def test_state_join_and_unknown_side_domain_fail_closed():
    _, targets, _, _ = _qualified(3); state = _state(targets)
    with pytest.raises(RuntimeError, match='STATE_ISSUE_SOURCE_JOIN'):
        owner.state_eval_masks(targets=targets, native_state=state, native_source_rows=targets['source_rows'] + 1)
    state['side_known'][0, 0] = False; state['side_up'][0, 0] = True
    with pytest.raises(RuntimeError, match='STATE_MASK_DOMAIN'):
        owner.state_eval_masks(targets=targets, native_state=state, native_source_rows=targets['source_rows'])
