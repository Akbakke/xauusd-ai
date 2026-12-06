"""Frozen 2023 pure-array M5 report; no IO, model, fitting or rule selection.

Legacy numeric helpers retain ownership. The new calendar/certificate authority
accepts 2023 only; no legacy F1/2021-22 validator or wrapper is changed.
"""
import math

import numpy as np

from gx1.audit import native_m5_low_adverse_metrics_v1 as original
from gx1.audit import native_m5_direction_price_path_diagnosis_metrics_v1 as diagnostic
from gx1.contracts import native_m5_low_adverse_targets_v1 as target_owner
from gx1.scripts import compare_entry_direction_saved_bps_v1 as bootstrap_owner

SCHEMA = 'gx1_native_m5_low_adverse_frozen_metrics_v1'
MONTHS = tuple(f'2023-{month:02d}' for month in range(1, 13))
LOWER_NS = int(np.datetime64('2023-01-01', 'ns').astype(np.int64))
UPPER_NS = int(np.datetime64('2024-01-01', 'ns').astype(np.int64))
DAY_NS = 86400 * 10**9
CONTRASTS = diagnostic.CONTRASTS
REFERENCES = diagnostic.REFERENCES
PRIMARY_CONTRASTS = ('MFE_P_minus_T', 'upperMAE_P_minus_T',
    'MFE_P_minus_LONG', 'upperMAE_P_minus_LONG', 'MFE_P_minus_SHORT', 'upperMAE_P_minus_SHORT')
UNCERTAINTY = {'replicates': bootstrap_owner.REPLICATES,
    'per_interval_alpha': bootstrap_owner.EXPLORATORY_ALPHA, 'minimum_blocks': 8,
    'day_seed': 20261027, 'week_seed': 20261028,
    'groupings': ['UTC_DAY', 'UTC_WEEK_MONDAY'],
    'block_population': 'all_fixed_2023_issue_rows_before_forecast_or_target_masks',
    'quantile_method': 'linear', 'shared_weights_across_six_contrasts': True,
    'undefined_primary_draws_qualify': False, 'primary_contrasts': list(PRIMARY_CONTRASTS)}
# Exact existing numerical owners; the local panel functions only orchestrate them.
_sum = diagnostic._sum
_moments = diagnostic._moments
_error = diagnostic._error
_close = diagnostic._close
_pairs = diagnostic._pairs
_algebra = diagnostic._algebra
_rank_and_correlation = diagnostic._rank_and_correlation
_relation = diagnostic._relation
_bridge_cross_cell = diagnostic._bridge_cross_cell


def _need(ok, reason):
    if not bool(ok): raise RuntimeError('M5_FROZEN_2023_METRICS_' + reason)


def _design(wrapper):
    _need(type(wrapper) is dict and set(wrapper) == {'reference', 'value', 'descriptive_quantiles'}, 'DESIGN_WRAPPER')
    value = wrapper['value']; q = wrapper['descriptive_quantiles']
    _need(type(value) is dict and value.get('schema_version') == 'gx1_m5_frozen_2023_design_v1'
        and value.get('uncertainty') == UNCERTAINTY
        and value.get('expected_months') == list(MONTHS)
        and value.get('full_axis_and_true_UNKNOWN_retained') is True, 'LOCKED_METHOD')
    _need(type(q) in (list, tuple) and list(q) == value.get('descriptive_quantiles') == [0., .5, .9, .95, .99, 1.], 'DESCRIPTIVE_QUANTILES')
    return {'reference': target_owner._ref(wrapper['reference']),
        'value_semantic_sha256': target_owner._sha(value), 'uncertainty': value['uncertainty'],
        'descriptive_quantiles': list(q), 'hard_file_SHA_authentication_owner': 'caller_worker'}, np.asarray(q, np.float64)


def _calendar(expected_months):
    _need(type(expected_months) in (tuple, list) and tuple(expected_months) == MONTHS, 'EXACT_2023_CALENDAR')
    return LOWER_NS, UPPER_NS


def _choices(p, valid):
    terminal = np.full(len(p), 2, np.int8)
    terminal[valid[:, 0]] = np.sign(p[valid[:, 0], 0]).astype(np.int8)
    q, qvalid = diagnostic._linear(p, valid, CONTRASTS['Q'])
    a, avalid = diagnostic._linear(p, valid, CONTRASTS['A']); both = qvalid & avalid
    pareto = np.full(len(p), 2, np.int8); pareto[both] = 0
    pareto[both & (q > 0) & (a > 0)] = 1; pareto[both & (q < 0) & (a < 0)] = -1
    return terminal, pareto


def paired_outcome_uncertainty(issue_ns, y, known, terminal, pareto):
    """One shared resampling matrix per full issue-calendar scheme, six true paired outcomes."""
    _need(all(isinstance(a, np.ndarray) for a in (issue_ns, y, known, terminal, pareto)), 'PAIRED_ARRAY_TYPES')
    n = len(issue_ns)
    _need(issue_ns.dtype == np.int64 and issue_ns.shape == (n,) and n > 0
        and y.dtype == np.float64 and y.shape == known.shape == (n, 7) and known.dtype == np.bool_
        and terminal.dtype == pareto.dtype == np.int8 and terminal.shape == pareto.shape == (n,)
        and np.isin(terminal, (-1, 0, 1, 2)).all() and np.isin(pareto, (-1, 0, 1, 2)).all()
        and np.all(np.diff(issue_ns) > 0) and np.all((issue_ns >= LOWER_NS) & (issue_ns < UPPER_NS))
        and np.all(issue_ns % target_owner.TICK_NS == 0)
        and np.all(known[:, 1:] == known[:, 1:2]), 'PAIRED_AXES')
    common = np.isin(terminal, (-1, 1)) & np.isin(pareto, (-1, 1)); observed = common & known[:, 1]
    _need(np.isfinite(y[observed][:, (1, 3, 4, 6)]).all(), 'PAIRED_KNOWN_FINITE')
    selected_y = y[observed]; t = terminal[observed]; p = pareto[observed]
    chosen = {'MFE': np.where(p == 1, selected_y[:, 1], selected_y[:, 4]),
        'upperMAE': np.where(p == 1, selected_y[:, 3], selected_y[:, 6])}
    reference = {'T': {'MFE': np.where(t == 1, selected_y[:, 1], selected_y[:, 4]),
        'upperMAE': np.where(t == 1, selected_y[:, 3], selected_y[:, 6])},
        'LONG': {'MFE': selected_y[:, 1], 'upperMAE': selected_y[:, 3]},
        'SHORT': {'MFE': selected_y[:, 4], 'upperMAE': selected_y[:, 6]}}
    delta = {f'{field}_P_minus_{ref}': chosen[field]-reference[ref][field]
        for ref in ('T', 'LONG', 'SHORT') for field in ('MFE', 'upperMAE')}
    point = {name: _sum(values)/len(values) if len(values) else None for name, values in delta.items()}
    point_supported = bool(observed.any() and all((value > 0 if name.startswith('MFE') else value < 0)
        for name, value in point.items()))
    schemes = {}; all_intervals = True; all_defined = True
    days = issue_ns // DAY_NS
    for scheme, groups, seed in (('UTC_DAY', days, UNCERTAINTY['day_seed']),
            ('UTC_WEEK_MONDAY', (days+3)//7, UNCERTAINTY['week_seed'])):
        blocks, inverse = np.unique(groups, return_inverse=True); k = len(blocks)
        count = np.bincount(inverse[observed], minlength=k).astype(np.int64)
        record = {'blocks': k, 'block_ids': blocks.tolist(), 'known_common_counts_by_block': count.tolist(),
            'zero_known_common_blocks': int((count == 0).sum()), 'seed': seed,
            'calendar_before_forecast_and_target_masks': True, 'intervals': {}}
        if k < UNCERTAINTY['minimum_blocks']:
            record.update(status='UNKNOWN_INSUFFICIENT_BLOCKS', weights_sha256=None)
            for name in PRIMARY_CONTRASTS:
                record['intervals'][name] = {'point_difference': point[name], 'interval': None, 'supported': False}
            all_intervals = all_defined = False
        else:
            weights = bootstrap_owner.block_weights(k, seed=seed, np=np, replicates=UNCERTAINTY['replicates'])
            _need(weights.dtype == np.int64 and weights.shape == (UNCERTAINTY['replicates'], k)
                and np.all(weights >= 0) and np.all(weights.sum(axis=1) == k), 'OWNER_BLOCK_WEIGHTS')
            record['weights_sha256'] = target_owner._array_sha(weights); wf = weights.astype(np.float64)
            denominator = wf @ count
            for name in PRIMARY_CONTRASTS:
                sums = np.bincount(inverse[observed], weights=delta[name], minlength=k)
                draws = np.full(UNCERTAINTY['replicates'], np.nan, np.float64)
                np.divide(wf @ sums, denominator, out=draws, where=denominator > 0)
                interval = bootstrap_owner.percentile_interval(draws, np=np, alpha=UNCERTAINTY['per_interval_alpha'])
                defined = interval['undefined_replicates'] == 0
                supported = bool(defined and interval['low'] is not None and
                    (interval['low'] > 0 if name.startswith('MFE') else interval['high'] < 0))
                record['intervals'][name] = {'point_difference': point[name], 'interval': interval, 'supported': supported}
                all_intervals &= supported; all_defined &= defined
            record['status'] = 'DEFINED' if all(v['interval']['undefined_replicates'] == 0 for v in record['intervals'].values()) else 'UNKNOWN_UNDEFINED_DRAWS'
        schemes[scheme] = record
    qualified = bool(point_supported and all_intervals and all_defined)
    return {'cohort': 'Pareto_directional_intersect_T_directional_then_path_known_for_measurement_only',
        'full_rows': n, 'common_directional_rows': int(common.sum()), 'known_common_rows': int(observed.sum()),
        'unknown_common_rows': int((common & ~known[:, 1]).sum()), 'point_differences': point,
        'point_joint_supported': point_supported, 'schemes': schemes, 'nominal_familywise_alpha': UNCERTAINTY['per_interval_alpha']*len(PRIMARY_CONTRASTS)*len(UNCERTAINTY['groupings']),
        'primary_interval_count': 12, 'supported': qualified,
        'primary_status': 'COMPLETE_QUALIFIED' if qualified else 'COMPLETE_NOT_QUALIFIED',
        'statistical_status': 'SUPPORTED' if qualified else 'UNKNOWN' if not all_defined else 'NOT_SUPPORTED',
        'technical_complete': True, 'no_reseed_or_replacement_draws': True,
        'block_exchangeability_proven': False, 'n_eff_claimed': False,
        'uncertainty_is_parameter_fitting': False}


def _diagnostic_panel(rows, *, y, known, p, valid, means, rms, initial, truth, forecasts, priors, state, quantiles, terminal, pareto):
    heads = original._heads(rows, y, known, p, valid, means, rms, initial)
    pairs = _pairs(rows, y, known, p, valid, means, rms)
    bridge = {}
    for ref in REFERENCES:
        terminal_term = heads['coordinates'][target_owner.TARGET_NAMES[0]][ref]['normalized_MSE']
        pairterms = [v['references'][ref]['original_mean7_loss_terms'] for v in pairs.values()]
        reconstructed = (terminal_term + sum(v['sum_with_unpaired'] for v in pairterms))/7 if terminal_term is not None and all(v is not None for v in pairterms) else None
        bridge[ref] = {'terminal_contribution': terminal_term/7 if terminal_term is not None else None,
            'reconstructed_mean7': reconstructed, 'original_mean7': heads['mean7_normalized_MSE'][ref],
            'closure': _close(reconstructed, heads['mean7_normalized_MSE'][ref],
                scale=(abs(terminal_term)+sum(v['operand_scale']+abs(v['unpaired']) for v in pairterms))/7 if reconstructed is not None else None)}
    contrast = {}; rank_panels = {}
    for name, (actual, mask) in truth.items():
        forecast, available = forecasts[name]; use = rows & mask & available
        contrast[name] = {'target': _moments(actual[rows & mask], quantiles), 'prediction': _moments(forecast[rows & available], quantiles),
            'same_cohort_model_error': _error(forecast[use], actual[use], quantiles),
            'same_cohort_FIT_mean_error': _error(np.full(int(use.sum()), priors[name]), actual[use], quantiles), 'frozen_FIT_mean': priors[name]}
    for score_name in ('T', 'Q', 'A', 'S'):
        score, available = forecasts[score_name]; entries = {}
        for target_name in ('T', 'Q', 'A', 'S'):
            actual, mask = truth[target_name]; use = rows & mask & available
            entries[target_name] = _rank_and_correlation(score[use], actual[use])
        use = rows & available & state['masks']['side_known_exact']; up = state['masks']['UP_exact'][use]
        entries['native_exact_known_state_side'] = {'count': int(use.sum()), 'UP_count': int(up.sum()), 'DOWN_count': int((~up).sum()),
            'rank_AUC': original.exact_auc(score[use], up) if len(up) else None, 'probability_interpretation': False}
        rank_panels[score_name] = entries
    margins = _moments(p[rows & valid[:, 0], 0], quantiles)
    return {'rows': int(rows.sum()), 'original_heads': heads, 'pair_bridges': pairs, 'original_mean7_bridge': bridge,
        'contrasts': contrast, 'fixed_rank_correlation_panels': rank_panels,
        'terminal_margin': {'signed': margins, 'absolute': _moments(np.abs(p[rows & valid[:, 0], 0]), quantiles),
            'original_forecast_exact_zero_count': int((rows & valid[:, 0] & (p[:, 0] == 0)).sum())},
        'coordinate_moments': {name: {'target': _moments(y[rows & known[:, j], j], quantiles),
            'prediction': _moments(p[rows & valid[:, j], j], quantiles),
            'same_cohort_error': _error(p[rows & known[:, j] & valid[:, j], j], y[rows & known[:, j] & valid[:, j], j], quantiles)} for j, name in enumerate(target_owner.TARGET_NAMES)},
        'algebra_and_mean_domain': _algebra(rows, y, known, p, valid, state['masks']),
        'state_join': {'exact_window_by_path_known_2x2': [[int((rows & (state['masks']['exact_window'] == e) & (state['masks']['path_known'] == k)).sum()) for k in (False, True)] for e in (False, True)], 'training_filter': False},
        'relation_ledgers': {'original_terminal_sign': _relation(rows, terminal, y, known, quantiles, zero_label='EXACT_ZERO'),
            'strict_Pareto': _relation(rows, pareto, y, known, quantiles, zero_label='UNRESOLVED')}}


def _bridge_panel(rows, *, terminal, pareto, resolved, tdir, y, known, quantiles):
    common = rows & resolved & tdir; unresolved = rows & (pareto == 0); unavailable = rows & (pareto == 2)
    relations = {'original_T_full': _relation(rows, terminal, y, known, quantiles, zero_label='EXACT_ZERO'),
        'original_T_on_common_resolved': _relation(common, terminal, y, known, quantiles, zero_label='EXACT_ZERO'),
        'Pareto_on_common_resolved': _relation(common, pareto, y, known, quantiles, zero_label='UNRESOLVED'),
        'original_T_on_excluded_UNRESOLVED': _relation(unresolved, terminal, y, known, quantiles, zero_label='EXACT_ZERO'),
        'original_T_on_excluded_UNAVAILABLE': _relation(unavailable, terminal, y, known, quantiles, zero_label='EXACT_ZERO')}
    tc = {'UP': 1, 'DOWN': -1, 'EXACT_ZERO': 0, 'UNAVAILABLE': 2}; pc = {'UP': 1, 'DOWN': -1, 'UNRESOLVED': 0, 'UNAVAILABLE': 2}
    cross = {tn: {pn: _bridge_cross_cell(rows & (terminal == tv) & (pareto == pv), tv, pv, y, known)
        for pn, pv in pc.items()} for tn, tv in tc.items()}
    observed = common & known[:, 1]; flips = {}; totals = {'MFE': 0., 'preMAE_upper': 0.}; absolute = {'MFE': 0., 'preMAE_upper': 0.}
    for name, old, new in (('UP_to_DOWN', 1, -1), ('DOWN_to_UP', -1, 1), ('same_UP', 1, 1), ('same_DOWN', -1, -1)):
        selected = common & (terminal == old) & (pareto == new); seen = selected & known[:, 1]
        values = {'MFE': y[seen, 4 if new == -1 else 1]-y[seen, 4 if old == -1 else 1],
            'preMAE_upper': y[seen, 6 if new == -1 else 3]-y[seen, 6 if old == -1 else 3]}
        flips[name] = {'rows': int(selected.sum()), 'path_known': int(seen.sum()), 'path_unknown': int((selected & ~known[:, 1]).sum()), 'new_minus_original': {}}
        for field, value in values.items():
            totals[field] += _sum(value); absolute[field] += _sum(np.abs(value))
            flips[name]['new_minus_original'][field] = {'moments': _moments(value, quantiles),
                'positive_sum': _sum(value[value > 0]), 'negative_sum': _sum(value[value < 0]), 'zero_count': int((value == 0).sum())}
    full = relations['original_T_full']; retained = relations['original_T_on_common_resolved']; new = relations['Pareto_on_common_resolved']
    excluded = [relations['original_T_on_excluded_UNRESOLVED'], relations['original_T_on_excluded_UNAVAILABLE']]
    nf, nr = full['matched_path_known_rows'], retained['matched_path_known_rows']; bridges = {}
    _need(nr == new['matched_path_known_rows'] == int(observed.sum()), 'BRIDGE_IDENTICAL_COMPARISON_COHORT')
    _need(full['forecast_directional_rows'] == retained['forecast_directional_rows']+sum(v['forecast_directional_rows'] for v in excluded)
        and nf == nr+sum(v['matched_path_known_rows'] for v in excluded), 'BRIDGE_DIRECTIONAL_PARTITION')
    for baseline in ('alwaysSHORT', 'alwaysLONG'):
        bridges[baseline] = {}
        for field in ('MFE', 'preMAE_upper'):
            def contribution(relation):
                value = relation['row_contribution_identities'][baseline][field]['row_contributions']['sum']
                return 0. if value is None else value
            def absolute_contribution(relation):
                entry = relation['row_contribution_identities'][baseline][field]
                return entry['positive_sum']-entry['negative_sum']
            sf, sr, sn = contribution(full), contribution(retained), contribution(new); se = sum(contribution(v) for v in excluded)
            partition_scale = absolute_contribution(full)+absolute_contribution(retained)+sum(absolute_contribution(v) for v in excluded)
            chosen_old = retained['matched_references']['chosen_relation_side'][field]['sum']; chosen_new = new['matched_references']['chosen_relation_side'][field]['sum']
            direct = chosen_new-chosen_old if nr else None
            bridges[baseline][field] = {'old_full_count': nf, 'retained_common_count': nr,
                'excluded_UNRESOLVED_count': excluded[0]['matched_path_known_rows'], 'excluded_UNAVAILABLE_count': excluded[1]['matched_path_known_rows'],
                'old_full_difference_sum': sf, 'old_retained_difference_sum': sr, 'old_excluded_difference_sum': se,
                'new_retained_difference_sum': sn, 'partition_sum_closure': _close(sf, sr+se, scale=partition_scale),
                'old_full_difference_mean': sf/nf if nf else None,
                'retained_contribution_per_old_full_count': sr/nf if nf else None,
                'excluded_contribution_per_old_full_count': se/nf if nf else None,
                'partition_mean_closure': _close(sf/nf if nf else None, (sr+se)/nf if nf else None, scale=partition_scale/nf if nf else None),
                'same_cohort_new_minus_original_sum': direct,
                'sum_of_fixed_flip_contributions': totals[field],
                'flip_sum_closure': _close(direct, totals[field] if nr else None, scale=abs(chosen_old)+abs(chosen_new)+absolute[field] if nr else None),
                'baseline_difference_flip_closure': _close(sn-sr if nr else None, totals[field] if nr else None, scale=absolute_contribution(new)+absolute_contribution(retained)+absolute[field]),
                'same_cohort_new_minus_original_mean': direct/nr if nr else None,
                'flip_contribution_per_same_cohort_count': totals[field]/nr if nr else None,
                'empty_additive_sum_is_not_known_outcome': True}
    noncomparable = rows & resolved & ~tdir
    return {'rows': int(rows.sum()), 'path_known': int((rows & known[:, 1]).sum()), 'path_unknown': int((rows & ~known[:, 1]).sum()),
        'Pareto_resolved_all': {'rows': int((rows & resolved).sum()), 'path_known': int((rows & resolved & known[:, 1]).sum()), 'path_unknown': int((rows & resolved & ~known[:, 1]).sum())},
        'common_resolved_both_directional': {'rows': int(common.sum()), 'path_known': nr, 'path_unknown': int((common & ~known[:, 1]).sum())},
        'resolved_noncomparable_T': {'rows': int(noncomparable.sum()), 'path_known': int((noncomparable & known[:, 1]).sum()), 'path_unknown': int((noncomparable & ~known[:, 1]).sum()),
            'T_exact_zero': int((noncomparable & (terminal == 0)).sum()), 'T_unavailable': int((noncomparable & (terminal == 2)).sum()), 'no_original_direction_assigned': True},
        'T_by_Pareto': cross, 'relations': relations, 'fixed_flips': flips, 'sum_and_denominator_bridges': bridges,
        'same_observed_comparison_cohort': True, 'unknown_or_resolved_targets_used_to_select_forecast_cohort': False}


def _require_closures(value):
    """Arithmetic identity failures are technical failures; statistical negatives are not."""
    if type(value) is dict:
        if 'within_bound' in value:
            _need(value['within_bound'] is None or value['within_bound'] is True, 'NUMERIC_CLOSURE_FAILURE')
        for item in value.values(): _require_closures(item)
    elif type(value) is list:
        for item in value: _require_closures(item)


def score(prediction, targets, fit_statistics, *, native_state, native_source_rows,
          expected_months, design, task_contract, target_certificate):
    """Score only the new authenticated2023 projection using unchanged F12021 scales."""
    from gx1.contracts import native_m5_low_adverse_frozen_eval_v1 as frozen_targets
    binding, quantiles = _design(design); lower, upper = _calendar(expected_months)
    task, certificate, stats = frozen_targets.require_score_data(
        task_contract, target_certificate, fit_statistics, targets=targets)
    n = target_owner._domain(targets, lower_ns=lower, upper_ns=upper)
    _need(type(prediction) is dict and set(prediction) == {'issue_ns', 'source_rows', original.MEAN_KEY, original.VALID_KEY}, 'PREDICTION_FIELDS')
    p, valid = prediction[original.MEAN_KEY], prediction[original.VALID_KEY]
    _need(isinstance(p, np.ndarray) and isinstance(valid, np.ndarray) and p.dtype == np.float32
        and valid.dtype == np.bool_ and p.shape == valid.shape == (n, 7) and np.isfinite(p[valid]).all()
        and prediction['issue_ns'].dtype == prediction['source_rows'].dtype == np.int64
        and np.array_equal(prediction['issue_ns'], targets['issue_ns'])
        and np.array_equal(prediction['source_rows'], targets['source_rows']), 'PREDICTION_AXES_FINITE')
    stats, means, rms, initial = original._statistics(stats)
    y = targets['target_atr']; known = targets['target_mask']; p = p.astype(np.float64)
    state = target_owner.state_eval_masks(targets=targets, native_state=native_state, native_source_rows=native_source_rows)
    months = targets['issue_ns'].astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    _need(set(months) <= set(expected_months), 'DECLARED_CALENDAR')
    truth = {name: diagnostic._linear(y, known, weights) for name, weights in CONTRASTS.items()}
    forecasts = {name: diagnostic._linear(p, valid, weights) for name, weights in CONTRASTS.items()}
    priors = {name: float(np.asarray(weights) @ means) for name, weights in CONTRASTS.items()}
    terminal, pareto = _choices(p, valid)
    tdir = np.isin(terminal, (-1, 1)); resolved = np.isin(pareto, (-1, 1))

    def panel(rows):
        result = _diagnostic_panel(rows, y=y, known=known, p=p, valid=valid,
            means=means, rms=rms, initial=initial, truth=truth, forecasts=forecasts,
            priors=priors, state=state, quantiles=quantiles, terminal=terminal, pareto=pareto)
        result['same_cohort_bridge'] = _bridge_panel(rows, terminal=terminal, pareto=pareto,
            resolved=resolved, tdir=tdir, y=y, known=known, quantiles=quantiles)
        _require_closures(result)
        return result

    pooled = panel(np.ones(n, bool))
    monthly = {month: panel(months == month) for month in expected_months}
    uncertainty = paired_outcome_uncertainty(targets['issue_ns'], y, known, terminal, pareto)
    bridge = pooled['same_cohort_bridge']; comparison = bridge['relations']['Pareto_on_common_resolved']
    coherence = {}
    for reference in ('T', 'LONG', 'SHORT'):
        for field, relation_field in (('MFE', 'MFE'), ('upperMAE', 'preMAE_upper')):
            name = f'{field}_P_minus_{reference}'
            if reference == 'T':
                expected = bridge['sum_and_denominator_bridges']['alwaysSHORT'][relation_field]['same_cohort_new_minus_original_mean']
                base = bridge['relations']['original_T_on_common_resolved']
                reference_sum = base['matched_references']['chosen_relation_side'][relation_field]['sum']
            else:
                expected = comparison['selected_minus_constant']['always'+reference][relation_field]
                reference_sum = comparison['matched_references']['always'+reference][relation_field]['sum']
            chosen_sum = comparison['matched_references']['chosen_relation_side'][relation_field]['sum']
            count = comparison['matched_path_known_rows']
            coherence[name] = _close(uncertainty['point_differences'][name], expected,
                scale=(abs(chosen_sum)+abs(reference_sum))/count if count else None)
    _require_closures(coherence)
    uncertainty['same_cohort_point_closures'] = coherence
    return original._seal({'schema_version': SCHEMA, 'design': binding,
        'target_names': list(target_owner.TARGET_NAMES), 'FIT_cutoff_ns': stats['fit_cutoff_ns'],
        'FIT_task_contract_sha256': task['contract_sha256'],
        'evaluation_certificate_sha256': certificate['contract_sha256'],
        'fit_statistics_contract_sha256': stats['contract_sha256'],
        'expected_months': list(expected_months), 'observed_months': sorted(set(months)),
        'input_array_headers': {'prediction': target_owner._headers(prediction), 'targets': target_owner._headers(targets)},
        'pooled': pooled, 'per_UTC_month': monthly, 'paired_uncertainty': uncertainty,
        'technical_complete': True, 'primary_status': uncertainty['primary_status'],
        'scope': {'fits': 0, 'NN_forwards': 0, 'TEST_rows': 0, 'parameter_fitting': False,
            'winner_selection': False, 'economic_edge_or_adoption_authority': False},
        'interpretation_limits': ['Frozen finalpass2/FINAL001472 with ownF12021 means/RMS; no2023 fit or calibration.',
            'T closing, S endpointbalance and Q/A pathquality are separate raw conditional-mean estimates, not probabilities.',
            '2023 is later project-exposed development, not untouched confirmation or sealed TEST.',
            'Day/week block exchangeability and crossblock independence are unproved; no effective sample size claim.',
            'All12month points, fullR/noncomparable/UNKNOWN and meanfeasibility deficits remain visible; no clamps or filtered repair.',
            'Statistical failure or undefined support is technical COMPLETE_NOT_QUALIFIED, never a retry or source failure.',
            'Original candidate remains rejected; no positive point/interval result admits a rule, trade or promotion.']})
