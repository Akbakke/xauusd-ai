"""Fixed supplied-array M5 mean diagnostics. No IO, fit, selection or trade logic."""
import hashlib
import json
import math

import numpy as np

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
from gx1.contracts import native_m5_low_adverse_targets_v1 as target_owner

SCHEMA = 'gx1_native_m5_low_adverse_metrics_v1'
MEAN_KEY = 'm5_low_adverse_mean_atr'
VALID_KEY = 'm5_low_adverse_prediction_valid'
REFERENCES = ('model', 'own_F64_FIT_mean', 'actual_F32_decoded_INITIAL')
STATE_COHORTS = (('activity_known', 'activity_known_exact'), ('ACTIVE', 'ACTIVE_exact'),
    ('FLAT', 'FLAT_exact'), ('known_UP_DOWN', 'side_known_exact'), ('UP', 'UP_exact'), ('DOWN', 'DOWN_exact'))


def _need(ok, reason):
    if not ok:
        raise RuntimeError('M5_LOW_ADVERSE_METRICS_' + reason)


def _seal(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(encoded).hexdigest()}


def _months(expected):
    _need(type(expected) in (list, tuple) and len(expected) == 12
        and all(type(v) is str for v in expected), 'EXPECTED_12_MONTHS')
    year = expected[0][:4]
    _need(year in ('2021', '2022') and list(expected) == [year + '-' + f'{i:02d}' for i in range(1, 13)],
        'EXPECTED_FIXED_FIT_OR_SCORE_YEAR')
    lo = int(np.datetime64(year + '-01-01', 'ns').astype(np.int64))
    hi = int(np.datetime64(str(int(year) + 1) + '-01-01', 'ns').astype(np.int64))
    return lo, hi


def _statistics(stats):
    stats = target_owner._sealed(stats, 'METRICS_STATISTICS_SEAL')
    _need(stats.get('schema_version') == target_owner.SCHEMA + '_FIT_statistics'
        and stats.get('target_names') == list(target_owner.TARGET_NAMES)
        and stats.get('fit_cutoff_ns') == int(np.datetime64('2022-01-01', 'ns').astype(np.int64))
        and stats.get('FIT_population_count') == stats.get('target_statistics_fits') == 1
        and stats.get('SCORE_statistics') is False and stats.get('input_normalization_refit') is False,
        'FROZEN_OWN_FIT_STATISTICS')
    mean = stats.get('fit_mean_atr_float64'); rms = stats.get('fit_rms_atr_float64')
    _need(type(mean) is list and type(rms) is list and len(mean) == len(rms) == 7
        and all(type(v) is float and math.isfinite(v) for v in mean)
        and all(type(v) is float and math.isfinite(v) and v > 0 for v in rms), 'FINITE_SEVEN_MEAN_RMS')
    _, decoded, _ = target_owner._factory(mean)
    _need(stats.get('factory_decoded_mean_atr_float32') == decoded, 'ACTUAL_F32_INITIAL_REFERENCE')
    return stats, np.asarray(mean, np.float64), np.asarray(rms, np.float64), np.asarray(decoded, np.float64)


def _square_summary(residual, rms):
    n = len(residual)
    if not n:
        return {'status': 'UNKNOWN', 'count': 0, 'SSE': None, 'MSE': None,
            'normalized_SSE': None, 'normalized_MSE': None}
    with np.errstate(over='ignore', invalid='ignore'):
        sse = float(np.sum(residual * residual, dtype=np.float64))
        scaled = residual / rms
        normalized = float(np.sum(scaled * scaled, dtype=np.float64))
    _need(math.isfinite(sse) and math.isfinite(normalized), 'FINITE_SQUARED_SUMS')
    return {'status': 'KNOWN', 'count': n, 'SSE': sse, 'MSE': sse / n,
        'normalized_SSE': normalized, 'normalized_MSE': normalized / n}


def _heads(rows, y, known, means, valid, fit_mean, rms, initial):
    coordinates = {}; normalized = {name: [] for name in REFERENCES}
    for j, name in enumerate(target_owner.TARGET_NAMES):
        observed = rows & known[:, j] & valid[:, j]; truth = y[observed, j]
        references = {'model': means[observed, j].astype(np.float64),
            'own_F64_FIT_mean': np.full(len(truth), fit_mean[j], np.float64),
            'actual_F32_decoded_INITIAL': np.full(len(truth), initial[j], np.float64)}
        cell = {'count': len(truth), 'target_known_count': int((rows & known[:, j]).sum()),
            'target_unknown_count': int((rows & ~known[:, j]).sum()),
            'known_invalid_prediction_count': int((rows & known[:, j] & ~valid[:, j]).sum())}
        for reference, values in references.items():
            cell[reference] = _square_summary(values - truth, rms[j])
            normalized[reference].append(cell[reference]['normalized_MSE'])
        for reference in REFERENCES[1:]:
            cell['model_minus_' + reference + '_MSE'] = (cell['model']['MSE'] - cell[reference]['MSE']) if len(truth) else None
        coordinates[name] = cell
    seven = {reference: float(np.mean(values, dtype=np.float64)) if all(v is not None for v in values) else None
        for reference, values in normalized.items()}
    return {'rows': int(rows.sum()), 'coordinates': coordinates, 'mean7_normalized_MSE': seven,
        'mean7_status': 'KNOWN' if seven['model'] is not None else 'UNKNOWN_missing_coordinate_support',
        'loss_formula': '(1/7)*sum_j(sum_i_known_valid((prediction_j-target_j)/own_FIT_RMS_j)^2/count_j)',
        'same_known_valid_cohort_for_all_three_references': True}


def _rank_summary(scores, up, *, zero_predictions, correct):
    n = len(scores); nup = int(up.sum()); ndown = n - nup
    auc = exact_auc(scores, up) if n else None
    return {'status': 'KNOWN' if n else 'UNKNOWN', 'count': n, 'UP_count': nup, 'DOWN_count': ndown,
        'raw_mean_rank_AUC': auc, 'AUC_status': 'KNOWN' if auc is not None else 'UNKNOWN_without_both_classes',
        'strict_sign_accuracy': float(correct.sum()) / n if n else None,
        'strict_sign_correct_count': int(correct.sum()), 'exact_zero_prediction_count': int(zero_predictions.sum()),
        'rank_owner': 'native_future_state_accuracy_bias_metrics_v1.exact_auc',
        'ties': 'half_credit_exact_raw_mean_ties', 'probability_or_logit_interpretation': False}


def _terminal(rows, y, known, means, valid):
    observed = rows & known[:, 0] & valid[:, 0]
    truth = y[observed, 0]; predicted = means[observed, 0].astype(np.float64)
    actual_sign = np.sign(truth); predicted_sign = np.sign(predicted)
    binary = observed & (y[:, 0] != 0)
    z = means[binary, 0].astype(np.float64); up = y[binary, 0] > 0
    correct = ((z > 0) & up) | ((z < 0) & ~up)
    return {'known_valid_count': len(truth), 'target_negative_count': int((truth < 0).sum()),
        'target_exact_zero_count': int((truth == 0).sum()), 'target_positive_count': int((truth > 0).sum()),
        'three_sign_accuracy': float((actual_sign == predicted_sign).sum()) / len(truth) if len(truth) else None,
        'three_sign_correct_count': int((actual_sign == predicted_sign).sum()),
        'known_invalid_prediction_count': int((rows & known[:, 0] & ~valid[:, 0]).sum()),
        'target_unknown_count': int((rows & ~known[:, 0]).sum()),
        'nonzero_target_UP_DOWN': _rank_summary(z, up, zero_predictions=z == 0, correct=correct),
        'target_exact_zero_semantics': 'exact_terminal_price_equality_not_state_FLAT',
        'forecast_sign_semantics': 'signed_conditional_mean_point_forecast_not_probability_or_trade'}


def _distribution(values):
    n = len(values)
    if not n:
        return {'status': 'UNKNOWN', 'count': 0, 'sum': None, 'mean': None, 'min': None, 'max': None}
    total = float(np.sum(values, dtype=np.float64))
    _need(np.isfinite(values).all() and math.isfinite(total), 'FINITE_LEDGER_VALUES')
    return {'status': 'KNOWN', 'count': n, 'sum': total, 'mean': total / n,
        'min': float(values.min()), 'max': float(values.max())}


def _path_references(observed, side, y, *, include_chosen):
    indices = {'MFE': (1, 4), 'preMAE_lower': (2, 5), 'preMAE_upper': (3, 6)}
    report = {'alwaysLONG': {}, 'alwaysSHORT': {}}
    if include_chosen: report['terminal_mean_chosen_side'] = {}
    for name, (up, down) in indices.items():
        report['alwaysLONG'][name] = _distribution(y[observed, up])
        report['alwaysSHORT'][name] = _distribution(y[observed, down])
        if include_chosen:
            value = np.where(side[observed] == 1, y[observed, up], y[observed, down])
            report['terminal_mean_chosen_side'][name] = _distribution(value)
    return report


def _ledger(rows, y, known, means, valid):
    # Selection is entirely the saved terminal forecast; never choose from future MFE.
    side = np.full(len(rows), 2, np.int8)
    terminal_valid = valid[:, 0]
    side[terminal_valid & (means[:, 0] > 0)] = 1
    side[terminal_valid & (means[:, 0] < 0)] = -1
    side[terminal_valid & (means[:, 0] == 0)] = 0
    classes = (('UP', 1), ('DOWN', -1), ('EXACT_ZERO', 0), ('UNAVAILABLE', 2))
    support = {name: {'rows': int((rows & (side == code)).sum()),
        'terminal_target_known': int((rows & (side == code) & known[:, 0]).sum()),
        'terminal_target_unknown': int((rows & (side == code) & ~known[:, 0]).sum()),
        'path_target_known': int((rows & (side == code) & known[:, 1]).sum()),
        'path_target_unknown': int((rows & (side == code) & ~known[:, 1]).sum())} for name, code in classes}
    selected = rows & ((side == 1) | (side == -1)); observed = selected & known[:, 1]
    whole = rows & known[:, 1]
    return {'full_rows': int(rows.sum()), 'forecast_support': support,
        'matched_directional_forecast_cohort': {'forecast_rows': int(selected.sum()),
            'path_known_rows': int(observed.sum()), 'path_unknown_rows': int((selected & ~known[:, 1]).sum()),
            'same_observed_cohort_for_chosen_and_both_constants': True,
            'references': _path_references(observed, side, y, include_chosen=True)},
        'whole_axis_constant_references': {'full_rows': int(rows.sum()), 'path_known_rows': int(whole.sum()),
            'path_unknown_rows': int((rows & ~known[:, 1]).sum()),
            'references': _path_references(whole, side, y, include_chosen=False)},
        'units': 'original_issue_causal_M5_ATR', 'perfect_future_side_used': False,
        'threshold_or_utility_or_PnL': False, 'EXACT_ZERO_is_not_state_FLAT': True}


def _prediction_domain(rows, means, valid):
    heads = {}; pairs = {}
    for j in (2, 3, 5, 6):
        observed = rows & valid[:, j]; n = int(observed.sum())
        heads[target_owner.TARGET_NAMES[j]] = {'valid_count': n, 'status': 'KNOWN' if n else 'UNKNOWN',
            'negative_count': int((means[observed, j] < 0).sum()) if n else None}
    for label, lo, hi in (('UP', 2, 3), ('DOWN', 5, 6)):
        observed = rows & valid[:, lo] & valid[:, hi]; n = int(observed.sum())
        pairs[label] = {'valid_pair_count': n, 'status': 'KNOWN' if n else 'UNKNOWN',
            'upper_below_lower_count': int((means[observed, hi] < means[observed, lo]).sum()) if n else None}
    return {'MAE_heads': heads, 'MAE_pairs': pairs, 'raw_predictions_repaired_or_clipped': False}


def score(prediction, targets, fit_statistics, *, native_state, native_source_rows, expected_months):
    """One immutable supplied-axis evaluation; all declared months remain in the result."""
    lower, upper = _months(expected_months)
    n = target_owner._domain(targets, lower_ns=lower, upper_ns=upper)
    _need(type(prediction) is dict and set(prediction) == {'issue_ns', 'source_rows', MEAN_KEY, VALID_KEY}
        and all(isinstance(a, np.ndarray) for a in prediction.values()), 'PREDICTION_FIELDS')
    means, valid = prediction[MEAN_KEY], prediction[VALID_KEY]
    _need(means.dtype == np.float32 and means.shape == (n, 7) and valid.dtype == np.bool_ and valid.shape == (n, 7)
        and np.isfinite(means[valid]).all() and prediction['issue_ns'].dtype == np.int64
        and prediction['source_rows'].dtype == np.int64
        and np.array_equal(prediction['issue_ns'], targets['issue_ns'])
        and np.array_equal(prediction['source_rows'], targets['source_rows']), 'PREDICTION_AXES_FINITE')
    stats, fit_mean, rms, initial = _statistics(fit_statistics)
    state = target_owner.state_eval_masks(targets=targets, native_state=native_state, native_source_rows=native_source_rows)
    state_masks = state['masks']; y, known = targets['target_atr'], targets['target_mask']
    month_values = targets['issue_ns'].astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    _need(set(month_values) <= set(expected_months), 'DECLARED_MONTH_AXIS')

    def report(rows):
        cohorts = {label: _heads(rows & state_masks[key], y, known, means, valid, fit_mean, rms, initial)
            for label, key in STATE_COHORTS}
        selected = rows & state_masks['side_known_exact'] & valid[:, 0]
        z = means[selected, 0].astype(np.float64); up = state_masks['UP_exact'][selected]
        correct = ((z > 0) & up) | ((z < 0) & ~up)
        exact = state_masks['exact_window']; path = state_masks['path_known']
        return {**_heads(rows, y, known, means, valid, fit_mean, rms, initial),
            'terminal_sign': _terminal(rows, y, known, means, valid),
            'forecast_side_ledger': _ledger(rows, y, known, means, valid),
            'prediction_MAE_domain': _prediction_domain(rows, means, valid),
            'state_evaluation': {'definition': 'unchanged_native_M5_0.5_ATR_endpoint_state_evaluation_only',
                'exact_window_by_path_known_2x2': [[int((rows & (exact == e) & (path == k)).sum())
                    for k in (False, True)] for e in (False, True)],
                'table_rows': ['different_window', 'exact_window'], 'table_columns': ['path_unknown', 'path_known'],
                'known_UP_DOWN_raw_terminal_mean_rank': _rank_summary(z, up, zero_predictions=z == 0, correct=correct),
                'cohorts': cohorts, 'training_filter': False, 'state_or_FLAT_forecast_claim': False}}

    return _seal({'schema_version': SCHEMA, 'target_names': list(target_owner.TARGET_NAMES),
        'fit_statistics_contract_sha256': stats['contract_sha256'], 'FIT_cutoff_ns': stats['fit_cutoff_ns'],
        'expected_months': list(expected_months), 'observed_months': sorted(set(month_values)),
        'pooled': report(np.ones(n, bool)),
        'per_UTC_month': {month: report(month_values == month) for month in expected_months},
        'input_array_headers': {'prediction': target_owner._headers(prediction),
            'targets': target_owner._headers(targets)},
        'scope': {'fits': 0, 'NN_forwards': 0, 'threshold_or_model_or_month_selection': False,
            'TEST_rows': 0, 'probability_calibration_claim': False, 'market_PnL_or_edge_claim': False},
        'interpretation_limits': ['Raw conditional mean sign/rank is not a probability, state label or trade action.',
            'Zero terminal change is exact equality, distinct from existing state FLAT.',
            'UNKNOWN and prediction invalidity stay explicit; all references use identical observed cohorts.',
            'State labels are retrospective fixed evaluation strata, never TRAIN or forecast filters.',
            'Realised path ledger describes signed MFE and conservative preMFE bounds, not fills or economics.',
            'MAE prediction domain violations are counted without repair; no future best side is selected.',
            'Mean7 uses seven supported coordinate means; an unsupported coordinate makes it UNKNOWN.',
            'Month AUCs are not averaged into pooled AUC; overlapping/dependent outcomes do not prove independent evidence.']})
