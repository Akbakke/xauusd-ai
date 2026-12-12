"""Bounded CPU evidence for issue-relative observed M5 price facts.

No fitting, NN execution, filesystem I/O, or trading acceptance lives here.
An optional caller-owned writer consumes one complete reference packet at a time.
"""
import json
from pathlib import PurePosixPath
import re

import numpy as np

from gx1.contracts.native_m5_price_fact_targets_v1 import (
    PRICE_FACT_HORIZONS, PRICE_FACT_MAX_CHUNK_ROWS, PRICE_FACT_MODEL_FUNCTION,
    require_price_fact_statistics, require_price_fact_truth,
)

OUTPUT_KEYS = ('net_price_mean_bps', 'net_price_nonzero_logit', 'net_price_up_logit')
REFERENCES = ('model', 'own_INITIAL_F32', 'frozen_TRAIN_F64')
CLASS_ORDER = ('DOWN', 'EXACT_ZERO', 'UP')
COHORTS = ('all_price_known', 'price_known_FSM_confirmed', 'price_known_FSM_unconfirmed')
PRIMARY_HORIZONS = PRICE_FACT_HORIZONS


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('PRICE_FACT_EVIDENCE_' + reason)


def price_fact_quality_contract():
    return {
        'schema_version': 'gx1_price_fact_primary_quality_v1',
        'primary_query_minutes': list(PRIMARY_HORIZONS),
        'primary_cohort': 'all_price_known',
        'primary_metrics': ['MSE_over_TRAIN_RMS_squared', 'ternary_NLL', 'ternary_Brier'],
        'regression_references': ['own_INITIAL_F32', 'frozen_TRAIN_F64', 'zero_net_current_close'],
        'proper_direction_references': ['own_INITIAL_F32', 'frozen_TRAIN_F64'],
        'pooling': 'sum_numerators_and_known_counts_across_all_declared_leads_no_lead_selection',
        'comparison': 'strict_pooled_gain_on_identical_support_and_both_actual_DOWN_and_UP_classes',
        'per_lead_wins_required': False,
        'FSM_state_masks_determine_primary_support': False,
        'old_auxiliary_composite_determines_primary_verdict': False,
        'always_UP_is_accuracy_only_not_a_probabilistic_reference': True,
        'full_joint_path_stability_generalization_or_trading_qualified': False,
    }


def _acc(slots):
    scalars = ('known_count', 'regression_count', 'normalized_count', 'direction_count',
               'SSE_bps2', 'SAE_bps', 'SSE_price2', 'SAE_price', 'normalized_SSE',
               'NLL_sum', 'Brier_sum', 'zero_SSE_bps2', 'zero_SAE_bps',
               'zero_SSE_price2', 'zero_SAE_price', 'zero_normalized_SSE')
    value = {key: np.zeros(slots, np.int64 if key.endswith('_count') else np.float64)
             for key in scalars}
    value['class_counts'] = np.zeros((slots, 3), np.int64)
    value['confusion'] = np.zeros((slots, 3, 4), np.int64)
    value['cal_count'] = np.zeros((slots, 3, 10), np.int64)
    value['cal_probability'] = np.zeros((slots, 3, 10), np.float64)
    value['cal_truth'] = np.zeros((slots, 3, 10), np.int64)
    return value


def _add(lead, pooled, selected, blocks, target, mean, logs, issue_close, rms):
    if not np.any(selected):
        return
    y = target[selected]
    labels = np.where(y < 0, 0, np.where(y == 0, 1, 2)).astype(np.int64)
    months = blocks[selected]
    ids = months + 1
    month_slots = len(lead['known_count']) - 1

    def add_total(key, value, index=0):
        lead[key][index] += value
        pooled[key][index] += value

    def add(key, values):
        # The pooled total keeps each lead/chunk sum in chronological order.
        add_total(key, values.sum(dtype=np.float64))
        lead[key][1:] += np.bincount(months, weights=values, minlength=month_slots)

    counts = np.bincount(months, minlength=month_slots)
    add_total('known_count', len(y))
    lead['known_count'][1:] += counts
    add_total('class_counts', np.bincount(labels, minlength=3))
    np.add.at(lead['class_counts'], (ids, labels), 1)
    scale = issue_close[selected] / 10000.
    zero_price_error = y * scale
    normalized = rms is not None and rms > 0
    add('zero_SSE_bps2', y * y)
    add('zero_SAE_bps', np.abs(y))
    add('zero_SSE_price2', zero_price_error ** 2)
    add('zero_SAE_price', np.abs(zero_price_error))
    if normalized:
        add('zero_normalized_SSE', (y / rms) ** 2)
    if mean is not None:
        error = mean[selected] - y
        price_error = error * scale
        add_total('regression_count', len(y))
        lead['regression_count'][1:] += counts
        add('SSE_bps2', error * error)
        add('SAE_bps', np.abs(error))
        add('SSE_price2', price_error ** 2)
        add('SAE_price', np.abs(price_error))
        if normalized:
            add_total('normalized_count', len(y))
            lead['normalized_count'][1:] += counts
            add('normalized_SSE', (error / rms) ** 2)
    if logs is None:
        return
    lp = logs[selected]
    probability = np.exp(lp)
    loss = -lp[np.arange(len(y)), labels]
    brier = ((probability - np.eye(3)[labels]) ** 2).sum(axis=1)
    _need(np.isfinite(loss).all() and np.isfinite(brier).all(), 'FINITE_PROPER_SCORES')
    add_total('direction_count', len(y))
    lead['direction_count'][1:] += counts
    add('NLL_sum', loss)
    add('Brier_sum', brier)
    maximum = probability.max(axis=1)
    unique = (probability == maximum[:, None]).sum(axis=1) == 1
    prediction = np.where(unique, probability.argmax(axis=1), 3)
    np.add.at(lead['confusion'][0], (labels, prediction), 1)
    np.add.at(pooled['confusion'][0], (labels, prediction), 1)
    np.add.at(lead['confusion'], (ids, labels, prediction), 1)
    for j in range(3):
        bins = np.minimum((probability[:, j] * 10).astype(np.int64), 9)
        add_total('cal_count', np.bincount(bins, minlength=10), (0, j))
        add_total('cal_probability', np.bincount(bins, weights=probability[:, j], minlength=10), (0, j))
        add_total('cal_truth', np.bincount(bins, weights=(labels == j).astype(np.int64), minlength=10).astype(np.int64), (0, j))
        np.add.at(lead['cal_count'], (ids, j, bins), 1)
        np.add.at(lead['cal_probability'], (ids, j, bins), probability[:, j])
        np.add.at(lead['cal_truth'], (ids, j, bins), labels == j)


def _finish(acc, index):
    n = int(acc['known_count'][index])
    regression_n = int(acc['regression_count'][index])
    normalized_n = int(acc['normalized_count'][index])
    direction_n = int(acc['direction_count'][index])
    counts = acc['class_counts'][index]
    result = {
        'known_count': n, 'known_exact_zero_count': int(counts[1]),
        'class_order': list(CLASS_ORDER), 'class_counts_down_zero_up': counts.tolist(),
        'regression_known_count': regression_n, 'normalized_known_count': normalized_n,
        'direction_known_count': direction_n,
        'SSE_bps2': float(acc['SSE_bps2'][index]) if regression_n else None,
        'SAE_bps': float(acc['SAE_bps'][index]) if regression_n else None,
        'SSE_price2': float(acc['SSE_price2'][index]) if regression_n else None,
        'SAE_price': float(acc['SAE_price'][index]) if regression_n else None,
        'MSE_bps2': float(acc['SSE_bps2'][index] / regression_n) if regression_n else None,
        'MAE_bps': float(acc['SAE_bps'][index] / regression_n) if regression_n else None,
        'MSE_price2': float(acc['SSE_price2'][index] / regression_n) if regression_n else None,
        'MAE_price': float(acc['SAE_price'][index] / regression_n) if regression_n else None,
        'normalized_SSE': float(acc['normalized_SSE'][index]) if normalized_n else None,
        'MSE_over_TRAIN_RMS_squared': float(acc['normalized_SSE'][index] / normalized_n) if normalized_n else None,
        'NLL_sum': float(acc['NLL_sum'][index]) if direction_n else None,
        'Brier_sum': float(acc['Brier_sum'][index]) if direction_n else None,
        'ternary_NLL': float(acc['NLL_sum'][index] / direction_n) if direction_n else None,
        'ternary_Brier': float(acc['Brier_sum'][index] / direction_n) if direction_n else None,
        'confusion_true_by_prediction_with_unresolved': acc['confusion'][index].tolist(),
        'accuracy': float(np.trace(acc['confusion'][index, :, :3]) / direction_n) if direction_n else None,
        'reliability_10_fixed_bins': {
            'class_order': list(CLASS_ORDER), 'edges': [i / 10 for i in range(11)],
            'last_bin_includes_one': True,
            'count': acc['cal_count'][index].tolist(),
            'probability_sum': acc['cal_probability'][index].tolist(),
            'truth_count': acc['cal_truth'][index].tolist(),
        },
        'zero_net_current_close': {
            'known_count': n,
            'SSE_bps2': float(acc['zero_SSE_bps2'][index]),
            'SAE_bps': float(acc['zero_SAE_bps'][index]),
            'SSE_price2': float(acc['zero_SSE_price2'][index]),
            'SAE_price': float(acc['zero_SAE_price'][index]),
            'normalized_SSE': float(acc['zero_normalized_SSE'][index]),
            'MSE_bps2': float(acc['zero_SSE_bps2'][index] / n) if n else None,
            'MAE_bps': float(acc['zero_SAE_bps'][index] / n) if n else None,
            'MSE_price2': float(acc['zero_SSE_price2'][index] / n) if n else None,
            'MAE_price': float(acc['zero_SAE_price'][index] / n) if n else None,
            'MSE_over_TRAIN_RMS_squared': float(acc['zero_normalized_SSE'][index] / n) if n and normalized_n == regression_n == n else None,
            'probabilistic_direction_reference': False,
        },
        'preselected_always_UP': {
            'known_count': n, 'correct_count': int(counts[2]),
            'accuracy': float(counts[2] / n) if n else None,
            'probabilistic_NLL_or_Brier_claimed': False,
            'buy_and_hold_economics_claimed': False,
        },
        'status': 'KNOWN' if n else 'UNKNOWN_NO_PRICE_SUPPORT',
    }
    return result


def _logs(nonzero, up):
    positive = lambda z: -np.logaddexp(0., -z)
    negative = lambda z: -np.logaddexp(0., z)
    return np.stack((positive(nonzero) + negative(up), negative(nonzero),
                     positive(nonzero) + positive(up)), axis=-1)


def _fixed_reference(stats, q, count):
    mu = stats['mean_bps_float64'][q]
    mean = None if mu is None else np.full(count, mu, np.float64)
    probabilities = stats['prior_probability_float64']
    p = probabilities['net_price_nonzero_logit'][q]
    u = probabilities['net_price_up_logit'][q]
    _need(p is not None and u is not None and 0 < p < 1 and 0 < u < 1, 'FIXED_LAPLACE_PROBABILITIES')
    logs = np.broadcast_to(np.asarray((np.log(p) + np.log1p(-u), np.log1p(-p),
                                       np.log(p) + np.log(u)), np.float64), (count, 3))
    return mean, logs


def _quality(primary):
    model = primary['model']['all_price_known']
    comparisons = {}
    def compare(left, right, numerator, denominator):
        n = left[denominator]
        if not n or n != right[denominator] or left[numerator] is None or right[numerator] is None:
            return None
        return left[numerator] / n < right[numerator] / n
    for name in REFERENCES[1:]:
        other = primary[name]['all_price_known']
        comparisons[name] = {
            'MSE_over_TRAIN_RMS_squared': compare(model, other, 'normalized_SSE', 'normalized_known_count'),
            'ternary_NLL': compare(model, other, 'NLL_sum', 'direction_known_count'),
            'ternary_Brier': compare(model, other, 'Brier_sum', 'direction_known_count'),
        }
    zero = model['zero_net_current_close']
    comparisons['zero_net_current_close'] = {
        'MSE_over_TRAIN_RMS_squared': (model['normalized_SSE'] / model['normalized_known_count'] < zero['normalized_SSE'] / zero['known_count'])
        if model['normalized_known_count'] and model['normalized_known_count'] == zero['known_count'] else None}
    support = model['class_counts_down_zero_up']
    both_sides = support[0] > 0 and support[2] > 0
    checks = [value for group in comparisons.values() for value in group.values()]
    known = both_sides and all(value is not None for value in checks)
    gain = known and all(checks)
    return {
        'contract': price_fact_quality_contract(), 'primary': primary,
        'matched_reference_comparisons': comparisons, 'both_actual_DOWN_and_UP_supported': both_sides,
        'supported_primary_price_gain': bool(gain),
        'status': ('SUPPORTED_PRIMARY_PRICE_GAIN' if gain else 'NO_SUPPORTED_PRIMARY_PRICE_GAIN' if known else 'UNKNOWN_INSUFFICIENT_MATCHED_SUPPORT'),
        'old_auxiliary_composite_used_for_verdict': False,
        'full_joint_path_stability_generalization_or_trading_qualified': False,
    }


def price_fact_score_sums(*, model_output, initial_output, price_truth, direction_truth,
                          task_contract, fit_statistics, base_full_day_fit_statistics,
                          fold_upper_ns, chunk_rows=4096, panel_writer=None):
    """Report all leads; INITIAL origin authentication remains the caller's duty."""
    _need(type(chunk_rows) is int and 0 < chunk_rows <= PRICE_FACT_MAX_CHUNK_ROWS, 'CHUNK_BOUND')
    _need(type(fold_upper_ns) is int and fold_upper_ns > 0, 'FOLD_UPPER')
    stats = require_price_fact_statistics(fit_statistics, price_fact_task_contract=task_contract,
                                        base_full_day_fit_statistics=base_full_day_fit_statistics)
    _need(tuple(PRICE_FACT_HORIZONS) == tuple(range(5, 1441, 5)), 'FULL_DAY_GRID')
    _need(type(price_truth) is dict and isinstance(price_truth.get('issue_ns'), np.ndarray), 'PRICE_TRUTH')
    issues = price_truth['issue_ns']; n = len(issues); width = len(PRICE_FACT_HORIZONS)
    _need(n > 0 and type(direction_truth) is dict, 'ROWS_AND_FSM_CONTEXT')
    for key in ('issue_ns', 'source_rows'):
        _need(key in direction_truth and np.array_equal(price_truth[key], direction_truth[key]), 'MATCHED_AXES:' + key)
    _need(np.all(np.diff(issues) > 0) and np.all(np.diff(price_truth['source_rows']) > 0), 'STRICT_GLOBAL_AXES')
    for key in ('state_activity_known', 'state_direction_known'):
        value = direction_truth.get(key)
        _need(isinstance(value, np.ndarray) and value.dtype == np.bool_ and value.shape == (n, 5, width), 'FSM_MASK:' + key)
    for output in (model_output, initial_output):
        _need(type(output) is dict, 'RAW_OUTPUT_DICT')
        for key in OUTPUT_KEYS:
            value = output.get(key)
            _need(isinstance(value, np.ndarray) and value.dtype == np.float32 and value.shape == (n, width), 'F32_OUTPUT:' + key)
    for start in range(0, n, chunk_rows):
        stop = min(n, start + chunk_rows)
        require_price_fact_truth({key: value[start:stop] for key, value in price_truth.items()},
                                 fold_upper_ns=fold_upper_ns, max_rows=chunk_rows)
        for output in (model_output, initial_output):
            for key in OUTPUT_KEYS:
                _need(np.isfinite(output[key][start:stop]).all(), 'FINITE_RAW_OUTPUT:' + key)
    calendar, blocks = np.unique(issues.astype('datetime64[ns]').astype('datetime64[M]').astype(str), return_inverse=True)
    calendar = calendar.tolist(); slots = len(calendar) + 1
    result_refs = {}; primary = {}; written_paths = set()
    for reference in REFERENCES:
        queries = {}; primary_acc = {cohort: _acc(1) for cohort in COHORTS}
        for q, horizon in enumerate(PRICE_FACT_HORIZONS):
            accumulators = {cohort: _acc(slots) for cohort in COHORTS}
            rms = stats['RMS_bps_float64'][q]
            for start in range(0, n, chunk_rows):
                stop = min(n, start + chunk_rows); count = stop - start
                known = price_truth['net_price_known'][start:stop, q]
                confirmed = (direction_truth['state_activity_known'][start:stop, 0, q]
                             & direction_truth['state_direction_known'][start:stop, 0, q])
                if reference == 'frozen_TRAIN_F64':
                    mean, logs = _fixed_reference(stats, q, count)
                else:
                    output = model_output if reference == 'model' else initial_output
                    mean = output[OUTPUT_KEYS[0]][start:stop, q].astype(np.float64)
                    logs = _logs(*(output[key][start:stop, q].astype(np.float64) for key in OUTPUT_KEYS[1:]))
                selections = (known, known & confirmed, known & ~confirmed)
                args = (blocks[start:stop], price_truth['net_change_bps'][start:stop, q],
                        mean, logs, price_truth['issue_close_price'][start:stop], rms)
                for cohort, selected in zip(COHORTS, selections):
                    _add(accumulators[cohort], primary_acc[cohort], selected, *args)
            cells = {}
            for cohort, acc in accumulators.items():
                cells[cohort] = {**_finish(acc, 0),
                    'calendar_months': {month: _finish(acc, j + 1) for j, month in enumerate(calendar)}}
            queries[str(horizon)] = {
                'lead_minutes': horizon, 'issue_count': n,
                'price_unknown_count': n - cells['all_price_known']['known_count'],
                'fixed_TRAIN_RMS_bps': rms, 'TRAIN_per_lead_status': stats['per_lead_status'][q],
                'cohorts': cells,
            }
        primary[reference] = {cohort: _finish(acc, 0) for cohort, acc in primary_acc.items()}
        packet = {
            'schema_version': 'gx1_native_m5_price_fact_reference_evidence_v1',
            'reference': reference, 'rows': n, 'query_minutes': list(PRICE_FACT_HORIZONS),
            'calendar_months': calendar, 'queries': queries, 'primary': primary[reference],
            'TRAIN_prior_fit_status': stats['prior_fit_status'],
            'confidence_is_future_price_relative_to_issue_close_not_trade_action': True,
        }
        if panel_writer is None:
            result_refs[reference] = packet
        else:
            binding = panel_writer(reference, packet)
            _need(type(binding) is dict and set(binding) == {'path', 'sha256'}
                  and type(binding['path']) is str and PurePosixPath(binding['path']).is_absolute()
                  and str(PurePosixPath(binding['path'])) == binding['path']
                  and PurePosixPath(binding['path']).suffix == '.json'
                  and '..' not in PurePosixPath(binding['path']).parts
                  and type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256'])
                  and binding['path'] not in written_paths, 'UNIQUE_TYPED_PANEL_REFERENCE')
            written_paths.add(binding['path']); result_refs[reference] = binding
        del packet, queries, cells, accumulators, primary_acc
    result = {
        'schema_version': 'gx1_native_m5_price_fact_evidence_v1', 'model_function': PRICE_FACT_MODEL_FUNCTION,
        'rows': n, 'query_minutes': list(PRICE_FACT_HORIZONS), 'calendar_months': calendar,
        'task_contract_sha256': task_contract['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'], 'references': result_refs,
        'complete_panels_in_sidecars': panel_writer is not None,
        'panel_storage': {'plain_JSON': True, 'reference_packets': 3,
                          'max_complete_reference_packets_held_by_scorer': 1 if panel_writer is not None else 3,
                          'caller_writer_must_release_packet': True},
        'current_phase_quality': _quality(primary),
        'FSM_confirmed_definition': 'M5_endpoint_activity_known_AND_direction_known_on_identical_issue_and_lead',
        'price_known_support_is_independent_of_FSM_masks': True,
        'INITIAL_array_origin_requires_caller_authentication': True,
        'no_fit_refit_or_threshold_selection': True,
        'hard_limits': {
            'conditional_means_and_marginal_probabilities_are_not_joint_future_paths': True,
            'net_direction_is_relative_to_issue_close_not_consecutive_increment': True,
            'missing_interior_bars_do_not_erase_an_observed_endpoint': True,
            'cross_issue_forecasts_overlap_and_are_not_independent_events': True,
            'intrabar_turn_order_adverse_excursion_or_economic_edge_qualified': False,
            'raw_increment_turn_and_sequence_evidence_remains_with_existing_owner': True,
            'full_joint_path_stability_generalization_or_trading_qualified': False,
        },
    }
    for _ in json.JSONEncoder(allow_nan=False).iterencode(result):
        pass
    return result
