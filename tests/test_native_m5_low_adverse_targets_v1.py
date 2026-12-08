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



def _joint_case(n=214, *, raw_change=None, state_change=None):
    from gx1.contracts.market_state_native_m5_targets_v1 import fully_future_state_contract
    from gx1.contracts.native_future_state_provider_hlc_v1 import all_tf_provider_hlc_state_contract
    from gx1.contracts.market_state_ta_integrated_objective_v1 import fit_native_future_state_train_prior
    spec = all_tf_provider_hlc_state_contract()
    lower = int(np.datetime64('2021-01-04', 'ns').astype(np.int64))
    cutoff = int(np.datetime64('2026-01-01', 'ns').astype(np.int64))
    issue = lower + np.arange(n, dtype=np.int64) * owner.TICK_NS
    durations = np.asarray([spec['tf_duration_ns'][tf] for tf in owner.TIMEFRAMES], np.int64)
    origins = np.asarray([spec['tf_origin_ns'][tf] for tf in owner.TIMEFRAMES], np.int64)
    starts = ((issue[:, None] - origins + durations - 1) // durations) * durations + origins
    kind = np.arange(n) % 4
    active = np.repeat((kind != 0)[:, None], 5, axis=1)
    side = np.repeat((kind >= 2)[:, None], 5, axis=1)
    truth = {'issue_ns': issue.copy(), 'target_start_ns': starts, 'validity_ns': starts + durations,
        **{k: np.ones((n, 5), bool) for k in ('target_present', 'mature', 'nominal_complete', 'state_window_complete', 'activity_known', 'state_hlc_observed')},
        'partial_range_active': np.zeros((n, 5), bool), 'activity': active, 'side_known': side,
        'side_up': np.repeat((kind == 3)[:, None], 5, axis=1),
        'provider_hlc_observed': np.tile(np.asarray([False, True, True, True, True]), (n, 1))}
    observation = {'path': '/synthetic/ALL_TF_HLC_CERTIFICATE.json', 'sha256': 'b'*64,
        'target_contract_sha256': spec['contract_sha256'],
        'source_binding_sha256': spec['provider_hlc_source_binding_sha256']}
    if state_change is not None: state_change(truth)
    full_truth = {**truth, 'target_observation_certificate_ref': observation}
    prior = fit_native_future_state_train_prior(truth=full_truth, fold_upper_ns=cutoff, target_contract=spec)
    row = np.arange(n)[:, None]; tf = np.arange(5)[None, :]
    y = np.empty((n, 5, 7), np.float64)
    y[:, :, 0] = np.where(row % 2, -.5, .7) + .01*tf
    y[:, :, 1] = np.where(row % 5, 1., -.2) + .1*tf
    y[:, :, 2] = .1 + .01*(row % 2) + .02*tf
    y[:, :, 3] = y[:, :, 2] + .4 + .03*(row % 3)
    y[:, :, 4] = .2 - .4*(row % 4) + .01*tf
    y[:, :, 5] = .2 + .02*(row % 3) + .01*tf
    y[:, :, 6] = y[:, :, 5] + .5 + .04*(row % 4)
    raw = {'issue_ns': issue.copy(), 'source_rows': np.arange(n, dtype=np.int64)+100,
        'horizon_minutes': np.asarray(owner.JOINT_HORIZONS, np.int64),
        'endpoint_ns': issue[:, None] + durations,
        'terminal_observed': np.ones((n, 5), bool), 'path_observed': np.ones((n, 5), bool),
        'scale_known': np.ones((n, 5), bool), 'terminal_move_atr': y[:, :, 0].copy(),
        'mfe_atr': y[:, :, (1, 4)].copy(), 'pre_mfe_mae_lower_atr': y[:, :, (2, 5)].copy(),
        'pre_mfe_mae_upper_atr': y[:, :, (3, 6)].copy()}
    if raw_change is not None: raw_change(raw)
    ref = lambda name: {'path': '/synthetic/'+name, 'sha256': 'a'*64}
    raw_headers = owner._headers(raw)
    raw_cert = {'schema_version': 'gx1_native_m5_price_path_dataset_v1_raw_certificate',
        'rows': n, 'cutoff_ns': cutoff, 'target_contract': issue_path_contract(), 'TEST_rows': 0,
        'array_headers': ref('RAW_HEADERS.json'), 'arrays': ref('RAW_TARGETS.npz'),
        'issue_ns_sha256': owner._array_sha(issue), 'source_rows_sha256': owner._array_sha(raw['source_rows'])}
    dataset = {'contract': spec, 'cutoff_ns': cutoff, 'arrays': ref('STATE.npz'),
        'array_headers': owner._headers(truth), 'TRAIN_issue_ns_sha256': owner._array_sha(issue),
        'target_observation_certificate_ref': observation}
    task = owner.joint_fit_task_contract(state_dataset=dataset, state_dataset_ref=ref('STATE_DATASET.json'),
        raw_certificate=raw_cert, raw_certificate_ref=ref('RAW_CERTIFICATE.json'),
        raw_array_headers=raw_headers, raw_array_headers_ref=ref('RAW_HEADERS.json'),
        development_state_contract=fully_future_state_contract(), lower_ns=lower,
        design_ref={'path': '/synthetic/JOINT_DESIGN.json', 'sha256': owner.JOINT_DESIGN_SHA},
        coverage_ref=ref('COVERAGE.json'))
    arrays = owner.project_joint_fit_targets(state_arrays=truth, raw_arrays=raw, task_contract=task)
    return task, arrays, prior, raw, y


def _joint_qualified(n=214, **kwargs):
    task, arrays, prior, raw, y = _joint_case(n, **kwargs)
    cert = owner.make_joint_target_certificate(targets=arrays, task_contract=task, state_prior=prior)
    stats = owner.fit_joint_statistics(targets=arrays, target_certificate=cert, task_contract=task, state_prior=prior)
    return task, cert, stats, arrays, raw, y


class TestJointTargets:
    def test_raw_only_all35_genuine_coordinates_and_no_event_targets(self):
        task, cert, stats, arrays, raw, expected = _joint_qualified()
        assert arrays['target_atr'].shape == (214, 5, 7)
        np.testing.assert_array_equal(arrays['target_atr'], expected)
        assert len(task['target_names']) == 35 and task['target_names'][7] == 'terminal.M15.ATR'
        assert set(arrays) == set(owner.TARGET_KEYS) | {'state_truth'}
        assert not arrays['target_atr'].flags.writeable
        flat = owner.flatten_joint_targets(arrays, task_contract=task)
        assert len(flat) == 19 and set(flat) == set(cert['array_headers'])
        assert all(isinstance(v, np.ndarray) and not v.dtype.hasobject for v in flat.values())
        roundtrip = owner.unflatten_joint_targets(flat, task_contract=task)
        np.testing.assert_array_equal(roundtrip['target_atr'], arrays['target_atr'])
        assert roundtrip['state_truth']['target_observation_certificate_ref'] == task['state_observation_certificate_ref']
        assert arrays['target_atr'] is not raw['terminal_move_atr']
        assert task['observation_contracts']['TRAIN']['contract_sha256'] == owner.JOINT_STATE_SHA
        assert task['observation_contracts']['DEV']['contract_sha256'] == owner.JOINT_DEV_STATE_SHA
        got = owner.require_joint_model_data(task, cert, stats)
        got[2]['state_probability_float64']['A'][0] = .1
        assert stats['state_probability_float64']['A'][0] != .1

    def test_A_C_S_counts_and_global_M_have_no_class_or_pseudocount_weights(self):
        task, cert, stats, arrays, _, _ = _joint_qualified()
        state_m = int(arrays['state_truth']['activity_known'].sum())
        continuous_m = int(arrays['target_mask'].sum())
        assert stats['global_TRAIN_M'] == state_m + continuous_m
        assert stats['global_state_known_A'] == state_m == 214*5
        assert stats['global_continuous_known_cells'] == continuous_m == 214*35
        c = np.asarray(stats['state_counts']['C']); s = np.asarray(stats['state_counts']['S'])
        np.testing.assert_array_equal(c[:, 1], s.sum(axis=1))
        assert np.all(c > 0)
        for key in ('A', 'C', 'S'):
            for j, counts in enumerate(stats['state_counts'][key]):
                assert stats['state_probability_float64'][key][j] == (counts[1]+1)/(sum(counts)+2)

    def test_unit_aware_factory_uses_rounded_F32_scales_and_actual_decode(self):
        _, _, stats, _, _, _ = _joint_qualified()
        rms = np.asarray(stats['fit_rms_atr_float64'])
        scales = rms.copy(); scales[:, (2, 3, 5, 6)] = np.sqrt(scales[:, (2, 3, 5, 6)])
        scales = scales.astype(np.float32)
        np.testing.assert_array_equal(scales, np.asarray(stats['factory_latent_prescales_float32'], np.float32))
        q = np.asarray(stats['factory_dimensionless_bias_float32'], np.float32)
        z = np.multiply(q, scales, dtype=np.float32)
        actual = z.copy()
        for lo, hi in ((2, 3), (5, 6)):
            actual[:, lo] = z[:, lo]*z[:, lo]
            actual[:, hi] = actual[:, lo]+z[:, hi]*z[:, hi]
        np.testing.assert_array_equal(actual, np.asarray(stats['factory_decoded_mean_atr_float32'], np.float32))
        assert np.all(actual[:, (2, 5)] > 0)
        assert np.all(actual[:, (3, 6)] > actual[:, (2, 5)])
        assert stats['sign_counts'][0][4]['negative'] > 0
        assert np.asarray(stats['fit_mean_atr_float64'])[0, 4] < 0

    def test_unknown_terminal_path_and_ATR_masks_preserve_all_issues(self):
        def change(raw):
            raw['terminal_observed'][0, 2] = False
            raw['path_observed'][1, 3] = False
            raw['scale_known'][2, 4] = False
        task, cert, stats, arrays, _, _ = _joint_qualified(raw_change=change)
        assert len(arrays['issue_ns']) == task['rows'] == 214
        assert not arrays['target_mask'][0, 2, 0] and arrays['target_mask'][0, 2, 1:].all()
        assert arrays['target_mask'][1, 3, 0] and not arrays['target_mask'][1, 3, 1:].any()
        assert not arrays['target_mask'][2, 4].any()
        assert np.isnan(arrays['target_atr'][~arrays['target_mask']]).all()
        assert (arrays['target_available_ns'][~arrays['target_mask']] == -1).all()
        owner.require_joint_model_data(task, cert, stats)

    def test_fixed_B96_tail22_and_all_head_batch_counts_close(self):
        task, cert, stats, _, _, _ = _joint_qualified()
        support = stats['prefit_batch_support']
        assert support['batches'] == 3 and support['tail_rows'] == 22
        np.testing.assert_array_equal(np.sum(support['continuous_known_counts_by_batch'], axis=0), stats['known_counts'])
        for key in ('A', 'C', 'S'):
            np.testing.assert_array_equal(np.sum(support['state_known_counts_by_batch'][key], axis=0), stats['state_known_counts'][key])
        assert all(support['any_known_by_batch'])
        owner.require_joint_model_data(task, cert, stats)

    @pytest.mark.parametrize('change', [
        lambda raw: raw['terminal_move_atr'].__setitem__((0, 0), np.nan),
        lambda raw: raw['pre_mfe_mae_lower_atr'].__setitem__((0, 0, 0), -1.),
        lambda raw: raw['pre_mfe_mae_upper_atr'].__setitem__((0, 0, 0), 0.),
        lambda raw: raw['endpoint_ns'].__setitem__((0, 0), 0)])
    def test_known_raw_boundaries_fail_instead_of_repair(self, change):
        with pytest.raises(RuntimeError): _joint_case(raw_change=change)

    @pytest.mark.parametrize('change', [
        lambda raw: raw['terminal_move_atr'].__setitem__((slice(None), slice(None)), 0.),
        lambda raw: raw['pre_mfe_mae_lower_atr'].__setitem__((slice(None), slice(None), 0), 0.),
        lambda raw: raw['pre_mfe_mae_upper_atr'].__setitem__((slice(None), slice(None), 0), raw['pre_mfe_mae_lower_atr'][:, :, 0])])
    def test_zero_RMS_or_degenerate_lower_gap_cannot_qualify(self, change):
        with pytest.raises(RuntimeError): _joint_qualified(raw_change=change)

    def test_one_class_state_prior_cannot_qualify_by_uniform_fallback(self):
        def change(state):
            state['activity'][:] = False; state['side_known'][:] = False; state['side_up'][:] = False
        with pytest.raises(RuntimeError, match='TWO_CLASS'):
            _joint_qualified(state_change=change)

    @pytest.mark.parametrize('field', ['global_TRAIN_M', 'factory_latent_prescales_float32',
                                      'factory_dimensionless_bias_float32', 'fit_rms_atr_float64'])
    def test_resealed_statistics_tamper_is_rejected(self, field):
        task, cert, stats, _, _, _ = _joint_qualified()
        bad = copy.deepcopy(stats); bad.pop('contract_sha256')
        if field == 'global_TRAIN_M': bad[field] += 1
        else: bad[field][0][0] *= 2
        with pytest.raises(RuntimeError): owner.require_joint_model_data(task, cert, owner._seal(bad))

    def test_TRAIN_and_DEV_observation_contracts_cannot_be_swapped_or_relabelled(self):
        task, cert, stats, _, _, _ = _joint_qualified()
        bad = copy.deepcopy(task); bad.pop('contract_sha256')
        bad['observation_contracts']['TRAIN'], bad['observation_contracts']['DEV'] = bad['observation_contracts']['DEV'], bad['observation_contracts']['TRAIN']
        with pytest.raises(RuntimeError, match='TRAIN_DEV'):
            owner.require_joint_model_data(owner._seal(bad), cert, stats)

    @pytest.mark.parametrize('kind,field,value', [
        ('cert', 'target_statistics_fits', 1), ('cert', 'NN_forwards', 1),
        ('cert', 'TEST_rows', 1), ('cert', 'TEST_rows', False),
        ('cert', 'new_price_labels_or_thresholds', True),
        ('stats', 'FIT_population_count', True), ('stats', 'target_statistics_fits', True)])
    def test_resealed_authority_and_boolean_statistics_cannot_qualify(self, kind, field, value):
        task, cert, stats, _, _, _ = _joint_qualified()
        cert, stats = copy.deepcopy(cert), copy.deepcopy(stats)
        if kind == 'cert':
            cert.pop('contract_sha256'); cert[field] = value; cert = owner._seal(cert)
            stats.pop('contract_sha256'); stats['target_certificate_sha256'] = cert['contract_sha256']
        else:
            stats.pop('contract_sha256'); stats[field] = value
        stats = owner._seal(stats)
        with pytest.raises(RuntimeError, match='QUALIFIED_METADATA_IDENTITY'):
            owner.require_joint_model_data(task, cert, stats)
