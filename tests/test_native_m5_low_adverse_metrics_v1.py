"""Synthetic fixed-cohort mean/ledger tests; no archive, provider or model IO."""
import copy
import math

import numpy as np
import pytest

from gx1.audit import native_m5_low_adverse_metrics_v1 as metrics
from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as rank_owner
from gx1.contracts import native_m5_low_adverse_targets_v1 as targets_owner


def _stats(means=None):
    means = [0.125, 2., .25, .5, 3., .5, 1.] if means is None else means
    latent, decoded, gaps = targets_owner._factory(means)
    return targets_owner._seal({'schema_version': targets_owner.SCHEMA + '_FIT_statistics',
        'target_names': list(targets_owner.TARGET_NAMES), 'fit_cutoff_ns': int(np.datetime64('2022-01-01', 'ns').astype(np.int64)),
        'FIT_population_count': 1, 'target_statistics_fits': 1, 'SCORE_statistics': False,
        'input_normalization_refit': False, 'fit_mean_atr_float64': means,
        'fit_rms_atr_float64': [2., 4., 2., 2., 4., 2., 2.],
        'factory_latent_bias_float32': latent, 'factory_decoded_mean_atr_float32': decoded,
        'factory_decoded_MAE_gaps_float32': gaps})


def _fixture(*, year=2022, take=None):
    expected = [f'{year}-{m:02d}' for m in range(1, 13)]
    times = [int(np.datetime64(month + '-01', 'ns').astype(np.int64)) + j * targets_owner.TICK_NS
        for month in expected for j in range(2)]
    issue = np.asarray(times, np.int64); source = np.arange(len(issue), dtype=np.int64) + 1000
    y = np.tile(np.asarray([-1., 2., .25, .5, 3., .5, 1.], np.float64), (len(issue), 1))
    y[1::2, 0] = 1
    known = np.ones(y.shape, bool)
    target = {'issue_ns': issue, 'source_rows': source, 'target_atr': y, 'target_mask': known,
        'target_available_ns': np.repeat((issue + targets_owner.TICK_NS)[:, None], 7, axis=1)}
    prediction = {'issue_ns': issue.copy(), 'source_rows': source.copy(),
        metrics.MEAN_KEY: y.astype(np.float32), metrics.VALID_KEY: np.ones(y.shape, bool)}
    native = {'issue_ns': issue.copy(), 'target_start_ns': np.repeat(issue[:, None], 5, axis=1),
        'validity_ns': np.repeat((issue + targets_owner.TICK_NS)[:, None], 5, axis=1),
        'mature': np.ones((len(issue), 5), bool), 'activity_known': np.ones((len(issue), 5), bool),
        'activity': np.ones((len(issue), 5), bool), 'side_known': np.ones((len(issue), 5), bool),
        'side_up': np.repeat((y[:, 0] > 0)[:, None], 5, axis=1)}
    if take is not None:
        prediction = {k: v[take].copy() for k, v in prediction.items()}
        target = {k: v[take].copy() for k, v in target.items()}
        native = {k: v[take].copy() for k, v in native.items()}
    return prediction, target, native, _stats(), expected


def _run(case):
    prediction, target, native, stats, expected = case
    return metrics.score(prediction, target, stats, native_state=native,
        native_source_rows=target['source_rows'], expected_months=expected)


def _unknown(target, row, columns):
    target['target_mask'][row, columns] = False
    target['target_atr'][row, columns] = np.nan
    target['target_available_ns'][row, columns] = -1


def test_seven_not_35_normalized_loss_and_frozen_same_cohort_references():
    case = _fixture(); case[0][metrics.MEAN_KEY][:, 0] += 1
    report = _run(case); pooled = report['pooled']; terminal = pooled['coordinates']['terminal.M5.ATR']
    assert terminal['count'] == 24 and terminal['model']['SSE'] == 24
    assert terminal['model']['MSE'] == 1 and terminal['model']['normalized_MSE'] == .25
    assert pooled['mean7_normalized_MSE']['model'] == pytest.approx(.25 / 7)
    assert all(v['model']['count'] == v['own_F64_FIT_mean']['count'] == v['actual_F32_decoded_INITIAL']['count']
        for v in pooled['coordinates'].values())
    assert report['scope']['fits'] == 0 and report['scope']['threshold_or_model_or_month_selection'] is False


def test_all_twelve_months_and_raw_sums_reconstruct_pooled():
    case = _fixture(); case[0][metrics.MEAN_KEY][:, 0] += np.linspace(0, 2, 24, dtype=np.float32)
    report = _run(case)
    assert list(report['per_UTC_month']) == case[4]
    for name, pooled in report['pooled']['coordinates'].items():
        months = [v['coordinates'][name] for v in report['per_UTC_month'].values()]
        assert sum(v['count'] for v in months) == pooled['count']
        for ref in metrics.REFERENCES:
            for key in ['SSE', 'normalized_SSE']:
                assert math.fsum(v[ref][key] for v in months) == pytest.approx(pooled[ref][key], rel=1e-14, abs=1e-20)


def test_empty_month_and_missing_coordinate_are_UNKNOWN_not_zero_loss():
    case = _fixture(take=slice(0, 2)); case[0][metrics.VALID_KEY][:, 6] = False
    report = _run(case)
    assert len(report['per_UTC_month']) == 12
    empty = report['per_UTC_month']['2022-12']; head = empty['coordinates']['terminal.M5.ATR']
    assert empty['rows'] == head['count'] == 0 and head['model']['SSE'] is head['model']['MSE'] is None
    assert empty['mean7_normalized_MSE']['model'] is None
    assert report['pooled']['mean7_normalized_MSE']['model'] is None
    assert report['pooled']['coordinates']['pre_mfe_mae_upper.M5.DOWN.ATR']['model']['status'] == 'UNKNOWN'


def test_invalid_predictions_do_not_change_the_reference_comparison_cohort():
    case = _fixture(); case[0][metrics.VALID_KEY][0, 0] = False
    case[0][metrics.MEAN_KEY][0, 0] = np.nan
    _unknown(case[1], 1, 0)
    report = _run(case); head = report['pooled']['coordinates']['terminal.M5.ATR']
    assert head['count'] == 22 and head['known_invalid_prediction_count'] == head['target_unknown_count'] == 1
    assert all(head[ref]['count'] == 22 for ref in metrics.REFERENCES)
    assert report['pooled']['forecast_side_ledger']['forecast_support']['UNAVAILABLE']['rows'] == 1


def test_terminal_exact_zero_is_its_own_label_not_state_FLAT():
    case = _fixture(take=slice(0, 3)); y = case[1]['target_atr']; p = case[0][metrics.MEAN_KEY]
    y[:, 0] = [1, -1, 0]; p[:, 0] = [1, -1, 0]
    report = _run(case); terminal = report['pooled']['terminal_sign']
    assert terminal['three_sign_accuracy'] == 1 and terminal['target_exact_zero_count'] == 1
    assert terminal['nonzero_target_UP_DOWN']['count'] == 2
    assert terminal['nonzero_target_UP_DOWN']['raw_mean_rank_AUC'] == 1
    assert report['pooled']['forecast_side_ledger']['forecast_support']['EXACT_ZERO']['rows'] == 1
    assert report['pooled']['state_evaluation']['cohorts']['FLAT']['rows'] == 0


def test_rank_only_owner_ties_and_single_class_UNKNOWN():
    assert metrics.exact_auc is rank_owner.exact_auc
    case = _fixture(); case[0][metrics.MEAN_KEY][:, 0] = 0
    report = _run(case); rank = report['pooled']['terminal_sign']['nonzero_target_UP_DOWN']
    assert rank['raw_mean_rank_AUC'] == .5 and rank['strict_sign_accuracy'] == 0
    assert rank['probability_or_logit_interpretation'] is False
    case[1]['target_atr'][:, 0] = 1
    rank = _run(case)['pooled']['terminal_sign']['nonzero_target_UP_DOWN']
    assert rank['raw_mean_rank_AUC'] is None and rank['AUC_status'] == 'UNKNOWN_without_both_classes'


def test_state_rank_uses_native_side_not_a_relabelled_terminal_target():
    case = _fixture(take=slice(0, 2)); case[1]['target_atr'][:, 0] = -1
    case[2]['side_up'][:, 0] = [False, True]; case[0][metrics.MEAN_KEY][:, 0] = [-3, 2]
    pooled = _run(case)['pooled']
    assert pooled['terminal_sign']['nonzero_target_UP_DOWN']['raw_mean_rank_AUC'] is None
    assert pooled['state_evaluation']['known_UP_DOWN_raw_terminal_mean_rank']['raw_mean_rank_AUC'] == 1
    assert pooled['state_evaluation']['training_filter'] is False


def test_different_state_window_is_excluded_only_from_fixed_eval_cohort():
    case = _fixture(); case[2]['target_start_ns'][0, 0] += targets_owner.TICK_NS
    case[2]['validity_ns'][0, 0] += targets_owner.TICK_NS
    before = copy.deepcopy(case[1]); pooled = _run(case)['pooled']
    assert pooled['coordinates']['terminal.M5.ATR']['count'] == 24
    state = pooled['state_evaluation']
    assert state['exact_window_by_path_known_2x2'] == [[0, 1], [0, 23]]
    assert state['cohorts']['known_UP_DOWN']['coordinates']['terminal.M5.ATR']['count'] == 23
    assert all(np.array_equal(v, before[k], equal_nan=True) for k, v in case[1].items())


def test_chosen_path_is_forecast_sign_not_perfect_future_side():
    case = _fixture(take=slice(0, 3)); y = case[1]['target_atr']; p = case[0][metrics.MEAN_KEY]
    y[:, 1] = [2, 9, 7]; y[:, 4] = [10, 3, 1]; p[:, 0] = [1, -1, 0]
    ledger = _run(case)['pooled']['forecast_side_ledger']; matched = ledger['matched_directional_forecast_cohort']
    assert matched['forecast_rows'] == matched['path_known_rows'] == 2
    refs = matched['references']
    assert refs['terminal_mean_chosen_side']['MFE']['mean'] == 2.5
    assert refs['alwaysLONG']['MFE']['mean'] == 5.5 and refs['alwaysSHORT']['MFE']['mean'] == 6.5
    assert ledger['whole_axis_constant_references']['path_known_rows'] == 3
    assert ledger['perfect_future_side_used'] is False


def test_unknown_paths_stay_in_forecast_support_and_same_matched_cohort():
    case = _fixture(take=slice(0, 3)); _unknown(case[1], 0, slice(1, 7))
    ledger = _run(case)['pooled']['forecast_side_ledger']; matched = ledger['matched_directional_forecast_cohort']
    assert matched['forecast_rows'] == 3 and matched['path_known_rows'] == 2 and matched['path_unknown_rows'] == 1
    assert all(v['MFE']['count'] == 2 for v in matched['references'].values())
    assert sum(v['rows'] for v in ledger['forecast_support'].values()) == 3
    assert sum(v['path_target_unknown'] for v in ledger['forecast_support'].values()) == 1


def test_zero_directional_cohort_keeps_UNKNOWN_ledger():
    case = _fixture(); case[0][metrics.MEAN_KEY][:, 0] = 0
    ledger = _run(case)['pooled']['forecast_side_ledger']
    assert ledger['matched_directional_forecast_cohort']['forecast_rows'] == 0
    chosen = ledger['matched_directional_forecast_cohort']['references']['terminal_mean_chosen_side']['MFE']
    assert chosen['count'] == 0 and chosen['mean'] is chosen['sum'] is None and chosen['status'] == 'UNKNOWN'
    assert ledger['whole_axis_constant_references']['path_known_rows'] == 24


def test_negative_or_reversed_MAE_predictions_are_counted_without_clipping():
    case = _fixture(); case[0][metrics.MEAN_KEY][:, 2] = -.25; case[0][metrics.MEAN_KEY][:, 3] = -.5
    pooled = _run(case)['pooled']; domain = pooled['prediction_MAE_domain']
    assert domain['MAE_heads']['pre_mfe_mae_lower.M5.UP.ATR']['negative_count'] == 24
    assert domain['MAE_pairs']['UP']['upper_below_lower_count'] == 24
    assert pooled['coordinates']['pre_mfe_mae_lower.M5.UP.ATR']['model']['MSE'] == .25
    assert domain['raw_predictions_repaired_or_clipped'] is False


def test_actual_F32_INITIAL_and_ideal_F64_mean_are_separate_references():
    case = _fixture(); means = [.125, 2., .1, .4, 3., .2, .6]; stats = _stats(means)
    case = (*case[:3], stats, case[4]); case[1]['target_atr'][:] = means
    case[0][metrics.MEAN_KEY][:] = stats['factory_decoded_mean_atr_float32']
    pooled = _run(case)['pooled']
    assert pooled['mean7_normalized_MSE']['own_F64_FIT_mean'] == 0
    assert pooled['mean7_normalized_MSE']['model'] == pooled['mean7_normalized_MSE']['actual_F32_decoded_INITIAL'] > 0


@pytest.mark.parametrize('kind', ['wrong_issue', 'wrong_rows', 'F64_prediction', 'bad_valid', 'known_nan'])
def test_prediction_axis_dtype_and_finite_gates(kind):
    case = _fixture(); p = case[0]
    if kind == 'wrong_issue': p['issue_ns'][0] += targets_owner.TICK_NS
    elif kind == 'wrong_rows': p['source_rows'][0] += 1
    elif kind == 'F64_prediction': p[metrics.MEAN_KEY] = p[metrics.MEAN_KEY].astype(np.float64)
    elif kind == 'bad_valid': p[metrics.VALID_KEY] = p[metrics.VALID_KEY].astype(np.int64)
    else: p[metrics.MEAN_KEY][0, 0] = np.nan
    with pytest.raises(RuntimeError, match='PREDICTION_AXES_FINITE'): _run(case)


@pytest.mark.parametrize('kind', ['bad_RMS', 'new_SCORE_statistics', 'wrong_names', 'wrong_INITIAL'])
def test_reference_metadata_cannot_silently_refit_or_alias(kind):
    case = _fixture(); stats = {k: copy.deepcopy(v) for k, v in case[3].items() if k != 'contract_sha256'}
    if kind == 'bad_RMS': stats['fit_rms_atr_float64'][0] = 0.
    elif kind == 'new_SCORE_statistics': stats['fit_cutoff_ns'] = int(np.datetime64('2023-01-01', 'ns').astype(np.int64))
    elif kind == 'wrong_names': stats['target_names'][0] = 'terminal.H4.ATR'
    else: stats['factory_decoded_mean_atr_float32'][0] += 1
    case = (*case[:3], targets_owner._seal(stats), case[4])
    with pytest.raises(RuntimeError, match='FIT_STATISTICS|MEAN_RMS|INITIAL_REFERENCE'): _run(case)


def test_expected_months_are_fixed_and_no_outside_or_TEST_year_is_accepted():
    case = _fixture()
    with pytest.raises(RuntimeError, match='EXPECTED_12_MONTHS'):
        metrics.score(case[0], case[1], case[3], native_state=case[2], native_source_rows=case[1]['source_rows'], expected_months=case[4][:11])
    outside = _fixture(year=2023)
    with pytest.raises(RuntimeError, match='EXPECTED_FIXED_FIT_OR_SCORE_YEAR'): _run(outside)


def test_FIT_2021_uses_identical_rules_without_input_mutation():
    case = _fixture(year=2021); before = copy.deepcopy(case)
    report = _run(case)
    assert report['expected_months'][0] == '2021-01' and len(report['per_UTC_month']) == 12
    for group in range(3):
        assert all(np.array_equal(v, before[group][k], equal_nan=True) for k, v in case[group].items())
    assert case[3] == before[3]
