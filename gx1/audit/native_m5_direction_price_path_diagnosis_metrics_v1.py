"""Pure fixed saved-array M5 diagnosis. No IO, model, fitting or selection."""
import math

import numpy as np

from gx1.audit import native_m5_low_adverse_metrics_v1 as original
from gx1.contracts import native_m5_low_adverse_targets_v1 as target_owner

SCHEMA = 'gx1_native_m5_direction_price_path_diagnosis_metrics_v1'
PAIRS = {'MFE': (1, 4), 'lowerMAE': (2, 5), 'upperMAE': (3, 6)}
CONTRASTS = {'T': (1., 0., 0., 0., 0., 0., 0.),
    'Q': (0., 1., 0., 0., -1., 0., 0.),
    'A': (0., 0., 0., -1., 0., 0., 1.),
    'S': (2., -1., 0., 0., 1., 0., 0.),
    'R': (0., 1., 0., 0., 1., 0., 0.),
    'gap': (0., 0., -1., 0., 0., 1., 0.)}
REFERENCES = ('model', 'own_F64_FIT_mean')


def _need(ok, reason):
    if not bool(ok): raise RuntimeError('M5_DIRECTION_PATH_DIAG_' + reason)


def _design(wrapper):
    _need(type(wrapper) is dict and set(wrapper) == {'reference', 'value', 'descriptive_quantiles'}, 'DESIGN_WRAPPER')
    reference = target_owner._ref(wrapper['reference']); value = wrapper['value']; q = wrapper['descriptive_quantiles']
    _need(type(value) is dict and value.get('schema_version') == 'gx1_m5_direction_price_path_diagnosis_design_v1'
        and value.get('new_training_authorized') is False and value.get('TEST_authorized') is False
        and value.get('all_issue_axis_and_UNKNOWN_preserved') is True
        and value.get('populations') == ['FIT_PASS001', 'FIT_PASS002', 'SCORE2022']
        and type(value.get('panels')) is list and len(value['panels']) == 8
        and 'ec=(eUP+eDOWN)/2' in value.get('pair_raw_identity', '')
        and '(wUP-wDOWN)*ec*eq' in value.get('pair_normalized_identity', '')
        and type(q) in (list, tuple) and len(q) > 1 and all(type(v) in (int, float) and math.isfinite(v) for v in q)
        and q[0] == 0 and q[-1] == 1 and all(a < b for a, b in zip(q, q[1:])), 'FIXED_DESIGN_METHOD')
    return {'reference': reference, 'value_semantic_sha256': target_owner._sha(value),
        'descriptive_quantiles': list(q), 'quantile_owner': 'native_m5_full_direction_study_v1.SCI_QUANTILES',
        'hard_file_SHA_authentication_owner': 'caller_worker'}, np.asarray(q, np.float64)


def _sum(x):
    value = float(np.sum(x, dtype=np.float64)); _need(math.isfinite(value), 'FINITE_SUM'); return value


def _moments(x, quantiles):
    n = len(x)
    if not n: return {'status': 'UNKNOWN', 'count': 0, 'sum': None, 'mean': None,
        'RMS': None, 'population_sd': None, 'min': None, 'max': None, 'quantiles': None}
    _need(np.isfinite(x).all(), 'FINITE_MOMENTS')
    mean = _sum(x) / n
    return {'status': 'KNOWN', 'count': n, 'sum': _sum(x), 'mean': mean,
        'RMS': math.sqrt(_sum(x*x)/n), 'population_sd': math.sqrt(_sum((x-mean)**2)/n),
        'min': float(x.min()), 'max': float(x.max()), 'quantiles': np.quantile(x, quantiles, method='linear').tolist()}


def _error(predicted, truth, quantiles):
    residual = predicted - truth; n = len(truth)
    return {'count': n, 'SSE': _sum(residual**2) if n else None,
        'MSE': _sum(residual**2)/n if n else None, 'bias': _moments(residual, quantiles)}


def _close(left, right, *, scale=None):
    if left is None or right is None: return {'status': 'UNKNOWN', 'residual': None, 'bound': None, 'within_bound': None}
    residual = left-right; bound = 512*np.finfo(np.float64).eps*max(1., abs(left), abs(right), 0. if scale is None else scale)
    return {'status': 'KNOWN', 'residual': residual, 'bound': float(bound), 'within_bound': bool(abs(residual) <= bound)}


def _linear(a, valid, weights):
    indices = np.flatnonzero(weights); selected = valid[:, indices].all(axis=1)
    result = np.full(len(a), np.nan, np.float64)
    result[selected] = a[selected][:, indices] @ np.asarray(weights)[indices]
    _need(np.isfinite(result[selected]).all(), 'FINITE_LINEAR_CONTRAST')
    return result, selected


def _rank_and_correlation(score, truth):
    n = len(score)
    if not n: return {'count': 0, 'Pearson_correlation': None, 'nonzero_target_count': 0,
        'target_exact_zero_count': 0, 'rank_AUC': None, 'probability_interpretation': False}
    ds = score - _sum(score)/n; dt = truth - _sum(truth)/n
    ss, tt = _sum(ds*ds), _sum(dt*dt); nonzero = truth != 0
    return {'count': n, 'Pearson_correlation': _sum(ds*dt)/math.sqrt(ss*tt) if ss > 0 and tt > 0 else None,
        'nonzero_target_count': int(nonzero.sum()), 'target_exact_zero_count': int((~nonzero).sum()),
        'rank_AUC': original.exact_auc(score[nonzero], truth[nonzero] > 0) if nonzero.any() else None,
        'probability_interpretation': False}


def _parts(eu, ed, wu, wd):
    ec = (eu+ed)/2; eq = eu-ed
    common = (wu+wd)*_sum(ec*ec); contrast = (wu+wd)*_sum(eq*eq)/4
    cross = (wu-wd)*_sum(ec*eq)
    direct = wu*_sum(eu*eu)+wd*_sum(ed*ed)
    return {'common': common, 'contrast': contrast, 'cross': cross, 'direct': direct,
        'sum': common+contrast+cross, 'operand_scale': abs(common)+abs(contrast)+abs(cross)+abs(direct),
        'closure': _close(common+contrast+cross, direct, scale=abs(common)+abs(contrast)+abs(cross)+abs(direct))}


def _pairs(rows, y, known, predicted, valid, means, rms):
    output = {}
    for name, (up, down) in PAIRS.items():
        ou = rows & known[:, up] & valid[:, up]; od = rows & known[:, down] & valid[:, down]
        joint = ou & od; nu, nd, n = int(ou.sum()), int(od.sum()), int(joint.sum())
        pair = {'common_count': n, 'UP_count': nu, 'DOWN_count': nd,
            'UP_only_count': int((ou & ~od).sum()), 'DOWN_only_count': int((od & ~ou).sum()),
            'same_coordinate_support': np.array_equal(ou, od), 'references': {}}
        for ref in REFERENCES:
            pu = predicted[:, up] if ref == 'model' else np.full(len(y), means[up])
            pd = predicted[:, down] if ref == 'model' else np.full(len(y), means[down])
            eu, ed = pu[joint]-y[joint, up], pd[joint]-y[joint, down]
            if n:
                raw = _parts(eu, ed, 1., 1.); weighted = _parts(eu, ed, 1/rms[up]**2, 1/rms[down]**2)
            else: raw = weighted = None
            # Per-coordinate denominators also close when prediction validity differs.
            if nu and nd:
                loss = _parts(eu, ed, 1/(rms[up]**2*nu), 1/(rms[down]**2*nd))
                unpaired = (_sum(((pu[ou & ~od]-y[ou & ~od, up])/rms[up])**2)/nu
                    + _sum(((pd[od & ~ou]-y[od & ~ou, down])/rms[down])**2)/nd)
                loss['unpaired'] = unpaired; loss['sum_with_unpaired'] = loss['sum']+unpaired
                direct = (_sum(((pu[ou]-y[ou, up])/rms[up])**2)/nu
                    + _sum(((pd[od]-y[od, down])/rms[down])**2)/nd)
                loss['original_two_normalized_MSE_sum'] = direct
                loss['whole_support_closure'] = _close(loss['sum_with_unpaired'], direct, scale=loss['operand_scale']+abs(unpaired)+abs(direct))
            else: loss = None
            pair['references'][ref] = {'raw_common_cohort_SSE': raw,
                'normalized_common_cohort_SSE': weighted, 'original_mean7_loss_terms': loss}
        gains = {}
        for key in ('common', 'contrast', 'cross', 'unpaired', 'sum_with_unpaired'):
            model = pair['references']['model']['original_mean7_loss_terms']; prior = pair['references']['own_F64_FIT_mean']['original_mean7_loss_terms']
            gains[key] = (prior[key]-model[key])/7 if model is not None and prior is not None else None
        pair['prior_minus_model_mean7_contributions'] = gains; output[name] = pair
    return output


def _positive_part_residual(actual, expected):
    residual = actual-expected; scale = np.abs(actual)+np.abs(expected)
    bound = np.finfo(np.float64).eps*scale
    return {'count': len(actual), 'raw_nonzero_count': int((residual != 0).sum()),
        'beyond_rounding_count': int((np.abs(residual) > bound).sum()),
        'max_absolute_residual': float(np.abs(residual).max()) if len(actual) else None,
        'max_rounding_bound': float(bound.max()) if len(actual) else None}


def _inequalities(a, masks, rows, *, dtype):
    # Every expression is a nonnegative linear conditional-mean constraint.
    expressions = {'range': {1: 1, 4: 1}, 'terminal_below_high': {1: 1, 0: -1},
        'terminal_above_low': {0: 1, 4: 1}, 'open_below_high': {1: 1, 5: -1, 2: 1},
        'open_above_low': {5: 1, 2: -1, 4: 1},
        'UP_lower_nonnegative': {2: 1}, 'DOWN_lower_nonnegative': {5: 1},
        'UP_upper_above_lower': {3: 1, 2: -1}, 'DOWN_upper_above_lower': {6: 1, 5: -1},
        'UP_upper_above_opposite_signed_MFE': {3: 1, 4: -1},
        'DOWN_upper_above_opposite_signed_MFE': {6: 1, 1: -1},
        'UP_upper_below_DOWN_MFE_plus_DOWN_lower': {4: 1, 5: 1, 3: -1},
        'DOWN_upper_below_UP_MFE_plus_UP_lower': {1: 1, 2: 1, 6: -1}}
    u = np.finfo(dtype).eps/2; eta = float(np.nextafter(dtype(0), dtype(1)))/2; output = {}
    for name, coefs in expressions.items():
        keys = list(coefs); use = rows & masks[:, keys].all(axis=1)
        values = sum(coefs[j]*a[use, j] for j in keys); magnitude = sum(abs(coefs[j])*np.abs(a[use, j]) for j in keys)
        # Operand-rounding envelope, plus F64 evaluation error. No clipping or acceptance threshold fitting.
        bound = u/(1-u)*magnitude + sum(abs(c) for c in coefs.values())*eta + len(keys)*np.finfo(np.float64).eps*magnitude
        deficit = np.maximum(-values, 0.)
        output[name] = {'count': len(values), 'raw_negative_count': int((values < 0).sum()),
            'beyond_operand_rounding_count': int((values < -bound).sum()),
            'max_deficit': float(deficit.max()) if len(values) else None,
            'max_operand_rounding_bound': float(bound.max()) if len(values) else None}
    return output


def _algebra(rows, y, known, predicted, valid, state_masks):
    use = rows & known[:, 1]; u, d = y[use, 1], y[use, 4]
    loU, loD = y[use, 2], y[use, 5]
    identities = {'upperUP_equals_positive_DOWN_MFE': _positive_part_residual(y[use, 3], np.maximum(d, 0.)),
        'upperDOWN_equals_positive_UP_MFE': _positive_part_residual(y[use, 6], np.maximum(u, 0.)),
        'lowerUP_times_lowerDOWN_zero': _positive_part_residual(loU*loD, np.zeros(len(loU)))}
    q = y[:, 1]-y[:, 4]; risk = y[:, 6]-y[:, 3]
    sign_mismatch = int((np.sign(q[use]) != np.sign(risk[use])).sum())
    st = rows & state_masks['side_known_exact'] & known[:, 0] & known[:, 1]
    s = 2*y[st, 0]-q[st]; up = state_masks['UP_exact'][st]
    return {'target_identities': identities, 'target_inequalities': _inequalities(y, known, rows, dtype=np.float64),
        'target_q_vs_risk_sign_mismatches': sign_mismatch,
        'anchor_outside_future_range': {'known': int(use.sum()), 'above_future_high': int((u < 0).sum()), 'below_future_low': int((d < 0).sum())},
        'native_state_side_sign_check': {'count': int(st.sum()), 'strict_sign_disagreement_or_zero_count': int((((s > 0) != up) | (s == 0)).sum())},
        'conditional_mean_inequalities': _inequalities(predicted, valid, rows, dtype=np.float32),
        'conditional_mean_positive_part_equalities_required': False,
        'target_identity_beyond_rounding_count': sum(v['beyond_rounding_count'] for v in identities.values()),
        'targets_or_predictions_repaired': False}


def _relation(rows, choice, y, known, quantiles, *, zero_label):
    classes = {'UP': 1, 'DOWN': -1, zero_label: 0, 'UNAVAILABLE': 2}; path = known[:, 1]
    selected = rows & ((choice == 1) | (choice == -1)); observed = selected & path
    by = {}; contributions = {}
    for label, code in classes.items():
        use = rows & (choice == code); seen = use & path
        by[label] = {'rows': int(use.sum()), 'terminal_known': int((use & known[:, 0]).sum()),
            'terminal_unknown': int((use & ~known[:, 0]).sum()), 'path_known': int(seen.sum()), 'path_unknown': int((use & ~path).sum()),
            'realised_fixed_sides': {name: {field: original._distribution(y[seen, j]) for field, j in
                (('MFE', 1 if side == 1 else 4), ('preMAE_lower', 2 if side == 1 else 5), ('preMAE_upper', 3 if side == 1 else 6))}
                for name, side in (('alwaysLONG', 1), ('alwaysSHORT', -1))}}
    refs = original._path_references(observed, choice, y, include_chosen=True)
    refs['chosen_relation_side'] = refs.pop('terminal_mean_chosen_side')
    q = y[observed, 1]-y[observed, 4]; risk = y[observed, 6]-y[observed, 3]; up = choice[observed] == 1
    for baseline in ('alwaysLONG', 'alwaysSHORT'):
        if baseline == 'alwaysSHORT': dmfe = np.where(up, q, 0.); dmae = np.where(up, -risk, 0.)
        else: dmfe = np.where(~up, -q, 0.); dmae = np.where(~up, risk, 0.)
        entry = {}
        for field, values in (('MFE', dmfe), ('preMAE_upper', dmae)):
            direct = refs['chosen_relation_side'][field]['sum']; constant = refs[baseline][field]['sum']
            entry[field] = {'row_contributions': _moments(values, quantiles),
                'positive_sum': _sum(values[values > 0]), 'negative_sum': _sum(values[values < 0]),
                'zero_count': int((values == 0).sum()), 'ledger_sum_difference': direct-constant if direct is not None else None,
                'closure': _close(_sum(values) if len(values) else None, direct-constant if direct is not None else None,
                    scale=abs(direct)+abs(constant)+_sum(np.abs(values)) if direct is not None else None)}
        entry['MAE_plus_MFE_rectification_remainder'] = _moments(dmae+dmfe, quantiles); contributions[baseline] = entry
    n = int(observed.sum()); chosen = refs['chosen_relation_side']
    comparison = {base: {field: (chosen[field]['mean']-refs[base][field]['mean']) if n else None
        for field in ('MFE', 'preMAE_upper')} for base in ('alwaysLONG', 'alwaysSHORT')}
    return {'rows': int(rows.sum()), 'classes': by, 'forecast_directional_rows': int(selected.sum()),
        'matched_path_known_rows': n, 'matched_path_unknown_rows': int((selected & ~path).sum()),
        'matched_references': refs, 'whole_axis_constant_references': original._path_references(rows & path, choice, y, include_chosen=False),
        'selected_minus_constant': comparison, 'row_contribution_identities': contributions,
        'strict_both_reference_point_criterion': bool(n and all(v['MFE'] > 0 and v['preMAE_upper'] < 0 for v in comparison.values())),
        'point_criterion_status': 'DEFINED' if n else 'NOT_PASS_EMPTY', 'unresolved_is_market_FLAT': False,
        'trade_or_winner_selection_authority': False}


def diagnose(prediction, targets, fit_statistics, *, native_state, native_source_rows, expected_months, design):
    """Fixed whole-axis report. Caller authenticates inputs and immutable design bytes."""
    design_binding, quantiles = _design(design); lower, upper = original._months(expected_months)
    n = target_owner._domain(targets, lower_ns=lower, upper_ns=upper)
    _need(type(prediction) is dict and set(prediction) == {'issue_ns', 'source_rows', original.MEAN_KEY, original.VALID_KEY}, 'PREDICTION_FIELDS')
    p, valid = prediction[original.MEAN_KEY], prediction[original.VALID_KEY]
    _need(isinstance(p, np.ndarray) and isinstance(valid, np.ndarray) and p.dtype == np.float32
        and valid.dtype == np.bool_ and p.shape == valid.shape == (n, 7) and np.isfinite(p[valid]).all()
        and prediction['issue_ns'].dtype == prediction['source_rows'].dtype == np.int64
        and np.array_equal(prediction['issue_ns'], targets['issue_ns']) and np.array_equal(prediction['source_rows'], targets['source_rows']), 'PREDICTION_AXES_FINITE')
    stats, means, rms, initial = original._statistics(fit_statistics); y = targets['target_atr']; known = targets['target_mask']; p = p.astype(np.float64)
    state = target_owner.state_eval_masks(targets=targets, native_state=native_state, native_source_rows=native_source_rows)
    months = targets['issue_ns'].astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    _need(set(months) <= set(expected_months), 'DECLARED_CALENDAR')
    truth = {k: _linear(y, known, w) for k, w in CONTRASTS.items()}
    forecasts = {k: _linear(p, valid, w) for k, w in CONTRASTS.items()}
    priors = {k: float(np.asarray(w) @ means) for k, w in CONTRASTS.items()}
    terminal = np.full(n, 2, np.int8); terminal[valid[:, 0]] = np.sign(p[valid[:, 0], 0]).astype(np.int8)
    q, qvalid = forecasts['Q']; a, avalid = forecasts['A']; both = qvalid & avalid
    pareto = np.full(n, 2, np.int8); pareto[both] = 0
    pareto[both & (q > 0) & (a > 0)] = 1; pareto[both & (q < 0) & (a < 0)] = -1

    def panel(rows):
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

    return original._seal({'schema_version': SCHEMA, 'design': design_binding, 'target_names': list(target_owner.TARGET_NAMES),
        'fit_statistics_contract_sha256': stats['contract_sha256'], 'FIT_cutoff_ns': stats['fit_cutoff_ns'],
        'expected_months': list(expected_months), 'observed_months': sorted(set(months)),
        'input_array_headers': {'prediction': target_owner._headers(prediction), 'targets': target_owner._headers(targets)},
        'pooled': panel(np.ones(n, bool)), 'per_UTC_month': {month: panel(months == month) for month in expected_months},
        'scope': {'fits': 0, 'NN_forwards': 0, 'TEST_rows': 0, 'parameter_fitting': False, 'winner_selection': False},
        'interpretation_limits': ['Target positive-part identities are not conditional-mean equalities; no repairs.',
            'Mean inequality deficits are raw point-forecast diagnostics, not proof that a conditional mean was learned.',
            'Pareto equality/conflict is UNRESOLVED, invalid is UNAVAILABLE; neither is market FLAT or trade eligibility.',
            'All rows/months and unknown outcomes retained; positive descriptive points cannot change original rejection.',
            'Rank is not probability/NLL, paired outcomes are not independent confirmations, no edge/significance claim.']})


# BEGIN GX1 M5 SAME COHORT BRIDGE 20261205

def _bridge_design(wrapper):
    _need(type(wrapper) is dict and set(wrapper) == {'reference', 'value', 'descriptive_quantiles'}, 'BRIDGE_DESIGN_WRAPPER')
    value = wrapper['value']; quantiles = wrapper['descriptive_quantiles']
    _need(type(value) is dict and value.get('schema_version') == 'gx1_m5_direction_same_cohort_bridge_design_v1'
        and value.get('populations') == ['FIT_PASS002', 'SCORE2022'] and type(value.get('panels')) is list and len(value['panels']) == 5
        and 'Tsign; strictQ/A Pareto' in value.get('prediction_rules_unchanged', '')
        and 'UNRESOLVED' in value['prediction_rules_unchanged'] and 'UNAVAILABLE' in value['prediction_rules_unchanged']
        and all(value.get(k) is False for k in ('TEST_authorized', 'new_training_authorized'))
        and all(value.get(k) is True for k in ('diagnostic_Pareto_not_adopted', 'original_candidate_remains_rejected', 'no_positive_edge_inference_from_reused_development'))
        and type(quantiles) in (list, tuple) and len(quantiles) > 1 and quantiles[0] == 0 and quantiles[-1] == 1
        and all(type(v) in (float, int) and math.isfinite(v) for v in quantiles)
        and all(a < b for a, b in zip(quantiles, quantiles[1:])), 'BRIDGE_FIXED_METHOD')
    return {'reference': target_owner._ref(wrapper['reference']), 'value_semantic_sha256': target_owner._sha(value),
        'descriptive_quantiles': list(quantiles), 'hard_file_SHA_authentication_owner': 'caller_worker'}, np.asarray(quantiles, np.float64)


def _bridge_cross_cell(rows, tcode, pcode, y, known):
    observed = rows & known[:, 1]
    refs = {side: {field: original._distribution(y[observed, index]) for field, index in
        (('MFE', 1 if code == 1 else 4), ('preMAE_upper', 3 if code == 1 else 6))}
        for side, code in (('alwaysLONG', 1), ('alwaysSHORT', -1))}
    return {'rows': int(rows.sum()), 'path_known': int(observed.sum()), 'path_unknown': int((rows & ~known[:, 1]).sum()),
        'terminal_known': int((rows & known[:, 0]).sum()), 'terminal_unknown': int((rows & ~known[:, 0]).sum()),
        'fixed_references': refs,
        'original_T_chosen': refs['alwaysLONG' if tcode == 1 else 'alwaysSHORT'] if tcode in (-1, 1) else None,
        'Pareto_chosen': refs['alwaysLONG' if pcode == 1 else 'alwaysSHORT'] if pcode in (-1, 1) else None}


def same_cohort_bridge(prediction, targets, *, expected_months, design):
    """Separate fixed side flips from excluded cohorts, with no new forecast rule."""
    binding, quantiles = _bridge_design(design); lower, upper = original._months(expected_months)
    n = target_owner._domain(targets, lower_ns=lower, upper_ns=upper)
    _need(type(prediction) is dict and set(prediction) == {'issue_ns', 'source_rows', original.MEAN_KEY, original.VALID_KEY}, 'BRIDGE_PREDICTION_FIELDS')
    p, valid = prediction[original.MEAN_KEY], prediction[original.VALID_KEY]
    _need(isinstance(p, np.ndarray) and isinstance(valid, np.ndarray) and p.dtype == np.float32
        and valid.dtype == np.bool_ and p.shape == valid.shape == (n, 7) and np.isfinite(p[valid]).all()
        and prediction['issue_ns'].dtype == prediction['source_rows'].dtype == np.int64
        and np.array_equal(prediction['issue_ns'], targets['issue_ns']) and np.array_equal(prediction['source_rows'], targets['source_rows']), 'BRIDGE_PREDICTION_AXES')
    y, known = targets['target_atr'], targets['target_mask']; p = p.astype(np.float64)
    terminal = np.full(n, 2, np.int8); terminal[valid[:, 0]] = np.sign(p[valid[:, 0], 0]).astype(np.int8)
    q, qvalid = _linear(p, valid, CONTRASTS['Q']); a, avalid = _linear(p, valid, CONTRASTS['A']); available = qvalid & avalid
    pareto = np.full(n, 2, np.int8); pareto[available] = 0
    pareto[available & (q > 0) & (a > 0)] = 1; pareto[available & (q < 0) & (a < 0)] = -1
    tdir = (terminal == 1) | (terminal == -1); resolved = (pareto == 1) | (pareto == -1)
    months = targets['issue_ns'].astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    _need(set(months) <= set(expected_months), 'BRIDGE_DECLARED_CALENDAR')

    def panel(rows):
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

    return original._seal({'schema_version': SCHEMA+'_same_cohort_bridge', 'design': binding,
        'expected_months': list(expected_months), 'observed_months': sorted(set(months)),
        'input_array_headers': {'prediction': target_owner._headers(prediction), 'targets': target_owner._headers(targets)},
        'pooled': panel(np.ones(n, bool)), 'per_UTC_month': {month: panel(months == month) for month in expected_months},
        'scope': {'fits': 0, 'NN_forwards': 0, 'TEST_rows': 0, 'state_or_statistics_fit': False, 'rule_or_winner_selection': False},
        'interpretation_limits': ['C=Pareto-resolved intersect original-T-directional uses forecasts only; complete R and Tties/invalid remain in cross table.',
            'Raw differences are ATR sums; mean normalization uses explicit observedcounts, never guessed same-cohort denominators.',
            'Unknown selected outcomes are retained but have no invented realisedcontribution; empty means areUNKNOWN.',
            'Side flips and excluded unresolved/unavailable effects are separate; no cohortmean change is causalproof or edge.',
            'Both forecast rules and original rejection remain unchanged; no new training, threshold, mappingadoption or trade authority.']})

# END GX1 M5 SAME COHORT BRIDGE 20261205



def audit_issue_target_support(arrays, *, source_schema, source_certificate, declared_coverage=None):
    """Pure F1 FIT support of 35 issue-relative targets; caller authenticates JSON IO.

    Five saved arrays suffice for their declared endpoint/support checks. They
    do not independently reconstruct native-bar clocks, ATR or missing bars.
    """
    from gx1.audit.native_m5_price_path_dataset_v1 import model_schema
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    keys = target_owner.SOURCE_KEYS; cert = source_certificate; schema = source_schema
    _need(type(cert) is dict and cert.get('schema_version') == 'gx1_native_m5_price_path_dataset_v1_population_certificate'
        and cert.get('fold_id') == 'F1' and cert.get('population_role') == 'FIT'
        and cert.get('M1_used') is False and type(cert.get('TEST_rows')) is int and cert['TEST_rows'] == 0,
        'SUPPORT_F1_FIT_CERTIFICATE')
    levels = target_owner._ref(cert['levels']); target_owner._ref(cert['model_schema']); target_owner._ref(cert['arrays'])
    _need(type(schema) is dict and schema == model_schema('F1', levels)
        and cert.get('target_contract_sha256') == schema['contract_sha256'], 'SUPPORT_35_LAYOUT')
    spec = issue_path_contract(); timeframes = tuple(spec['timeframes']); names = schema['regression_names']
    _need(len(timeframes) == 5 and len(names) == 35 and type(arrays) is dict and set(arrays) == set(keys)
        and all(isinstance(a, np.ndarray) and not a.dtype.hasobject for a in arrays.values()), 'SUPPORT_FIVE_ARRAYS')
    n, lower, cutoff = (cert.get(k) for k in ('rows', 'lower_ns', 'upper_ns'))
    _need(type(n) is int and n > 0 and type(lower) is int and type(cutoff) is int
        and 0 < lower < cutoff <= target_owner.TEST_END_NS
        and lower % target_owner.TICK_NS == cutoff % target_owner.TICK_NS == 0, 'SUPPORT_CERTIFICATE_AXIS')
    issue, rows, y, known, available = (arrays[k] for k in keys)
    _need(issue.dtype == rows.dtype == np.dtype('<i8') and issue.shape == rows.shape == (n,)
        and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0) and np.all(rows >= 0)
        and np.all(issue >= lower) and np.all(issue < cutoff) and np.all(issue % target_owner.TICK_NS == 0)
        and y.dtype == np.dtype('<f8') and known.dtype == np.bool_ and available.dtype == np.dtype('<i8')
        and y.shape == known.shape == available.shape == (n, 35), 'SUPPORT_AXES_DTYPES')
    headers = target_owner._headers(arrays)
    _need(type(cert.get('array_headers')) is dict and all(cert['array_headers'].get(k) == v for k, v in headers.items())
        and headers['issue_ns']['sha256'] == cert.get('issue_ns_sha256')
        and headers['source_rows']['sha256'] == cert.get('source_rows_sha256'), 'SUPPORT_AUTHENTICATED_HEADERS')
    durations = np.asarray(spec['horizon_minutes'], np.int64)*60_000_000_000
    _need(np.all(issue <= np.iinfo(np.int64).max-int(durations.max())), 'SUPPORT_ENDPOINT_OVERFLOW')
    endpoint = issue[:, None]+np.repeat(durations, 7)[None, :]
    _need(np.isfinite(y[known]).all() and np.isnan(y[~known]).all()
        and np.array_equal(available, np.where(known, endpoint, -1))
        and np.all(available[known] < cutoff), 'SUPPORT_KNOWN_UNKNOWN_ENDPOINT_MATURITY')
    counts = known.sum(axis=0, dtype=np.int64)
    by_tf = {}
    for j, tf in enumerate(timeframes):
        offset = 7*j; columns = list(range(offset, offset+7))
        for lo, hi in ((offset+2, offset+3), (offset+5, offset+6)):
            joint = known[:, lo] & known[:, hi]
            _need(np.all(y[known[:, lo], lo] >= 0) and np.all(y[known[:, hi], hi] >= 0)
                and np.all(y[joint, hi] >= y[joint, lo]), 'SUPPORT_MAE_DOMAIN:'+tf)
        path = known[:, offset+1:offset+7]
        all_path, any_path = path.all(axis=1), path.any(axis=1)
        terminal = known[:, offset]
        by_tf[tf] = {'horizon_minutes': int(spec['horizon_minutes'][j]), 'horizon_ns': int(durations[j]),
            'columns': columns, 'known_counts': counts[columns].tolist(),
            'unknown_counts': (n-counts[columns]).tolist(), 'terminal_known_count': int(terminal.sum()),
            'all_six_path_known_count': int(all_path.sum()), 'any_path_known_count': int(any_path.sum()),
            'path_mask_disagreement_rows': int((any_path & ~all_path).sum()),
            'all_seven_known_count': int((terminal & all_path).sum()),
            'terminal_known_path_unknown_count': int((terminal & ~all_path).sum()),
            'path_known_terminal_unknown_count': int((all_path & ~terminal).sum())}
    coverage_check = {'status': 'NOT_SUPPLIED'}
    if declared_coverage is not None:
        _need(type(declared_coverage) is dict and set(declared_coverage) == set(timeframes), 'SUPPORT_COVERAGE_TIMEFRAMES')
        for tf, measured in by_tf.items():
            expected = declared_coverage[tf]
            _need(type(expected) is dict and all(type(expected.get(k)) is int for k in
                    ('issue_rows', 'terminal_ATR_usable', 'full_path_ATR_usable'))
                and expected['issue_rows'] == n and expected['terminal_ATR_usable'] == measured['terminal_known_count']
                and all(v == expected['full_path_ATR_usable'] for v in measured['known_counts'][1:]),
                'SUPPORT_DECLARED_COVERAGE:'+tf)
        coverage_check = {'status': 'MATCHED_DECLARED_COUNTS', 'raw_observation_clock_independently_verified': False}
    batches = []
    for left in range(0, n, 96):
        right = min(left+96, n); batch_counts = known[left:right].sum(axis=0, dtype=np.int64)
        batches.append({'batch_index': len(batches), 'left': left, 'right_exclusive': right, 'rows': right-left,
            'known_counts': batch_counts.tolist(), 'zero_support_columns': np.flatnonzero(batch_counts == 0).tolist()})
    summed = np.asarray([v['known_counts'] for v in batches], np.int64).sum(axis=0, dtype=np.int64)
    _need(np.array_equal(summed, counts) and sum(v['rows'] for v in batches) == n, 'SUPPORT_EXACT_INTEGER_CLOSURE')
    unsupported = [v['batch_index'] for v in batches if v['zero_support_columns']]
    per_coordinate = {name: {'column': j, 'timeframe': timeframes[j//7], 'known_count': int(counts[j]),
        'unknown_count': int(n-counts[j]), 'status': 'KNOWN' if counts[j] else 'ZERO_SUPPORT',
        'zero_support_batch_indices': [v['batch_index'] for v in batches if j in v['zero_support_columns']]}
        for j, name in enumerate(names)}
    return target_owner._seal({'schema_version': SCHEMA+'_issue_target_support', 'rows': n,
        'target_names': list(names), 'timeframes': list(timeframes), 'input_array_headers': headers,
        'source_schema_contract_sha256': schema['contract_sha256'],
        'source_arrays': cert['arrays'], 'population_role': 'F1_FIT',
        'clock': 'issue_relative_elapsed_windows_not_next_entirely_future_native_TF_bars',
        'availability': 'known_issue_plus_TF_duration_strictly_before_own_fold_cutoff_UNKNOWN_minus1',
        'ATR_unit': 'corresponding_TF_issue_causal_WilderATR14', 'per_coordinate': per_coordinate,
        'per_timeframe': by_tf, 'declared_coverage_control': coverage_check,
        'canonical_batch_support': {'batch_rows': 96, 'batches': len(batches), 'tail_rows': batches[-1]['rows'],
            'all_batches_all35_supported': not unsupported, 'unsupported_batch_indices': unsupported,
            'zero_support_head_batch_pairs': sum(len(v['zero_support_columns']) for v in batches),
            'known_count_sum_exact': True, 'row_count_sum_exact': True, 'by_batch': batches},
        'all_issue_axis_and_UNKNOWN_preserved': True, 'targets_or_masks_modified': False,
        'scope': {'IO': 0, 'NN_forwards': 0, 'model_constructions': 0, 'fits': 0,
            'target_statistics_fits': 0, 'header_bytes_verified': True, 'metadata_file_authentication_owner': 'caller',
            'raw_gap_clock_and_ATR_independently_verified': False, 'predictive_utility_proven': False}})
