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


M5_LINEAR_MEAN_CONSTRAINTS = {'range': {1: 1, 4: 1}, 'terminal_below_high': {1: 1, 0: -1},
        'terminal_above_low': {0: 1, 4: 1}, 'open_below_high': {1: 1, 5: -1, 2: 1},
        'open_above_low': {5: 1, 2: -1, 4: 1},
        'UP_lower_nonnegative': {2: 1}, 'DOWN_lower_nonnegative': {5: 1},
        'UP_upper_above_lower': {3: 1, 2: -1}, 'DOWN_upper_above_lower': {6: 1, 5: -1},
        'UP_upper_above_opposite_signed_MFE': {3: 1, 4: -1},
        'DOWN_upper_above_opposite_signed_MFE': {6: 1, 1: -1},
        'UP_upper_below_DOWN_MFE_plus_DOWN_lower': {4: 1, 5: 1, 3: -1},
        'DOWN_upper_below_UP_MFE_plus_UP_lower': {1: 1, 2: 1, 6: -1}}


def _inequalities(a, masks, rows, *, dtype):
    # Every expression is a nonnegative linear conditional-mean constraint.
    expressions = M5_LINEAR_MEAN_CONSTRAINTS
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


F1_TEMPORAL_KEYS = ('issue_ns', 'source_rows', 'endpoint_ns', 'path_mature',
    'terminal_observed', 'path_observed', 'scale_known', 'terminal_censor_reason',
    'path_censor_reason', 'expected_open_bars', 'observed_bars', 'missing_open_bars',
    'first_missing_open_ns', 'prefix_observed_until_ns', 'reference_available_ns')


def _temporal_phase(times, *, timezone):
    """Descriptive counts only; recurrence never grants a calendar exception."""
    import pandas as pd
    times = np.asarray(times, np.int64)
    if not len(times):
        return {'status': 'UNKNOWN_EMPTY', 'count': 0, 'weekday_counts': {}, 'weekday_minute_counts': {}}
    local = pd.to_datetime(times, utc=True).tz_convert(timezone)
    weekday = np.asarray(local.weekday); minute = np.asarray(local.hour*60+local.minute)
    keys, counts = np.unique(weekday*1440+minute, return_counts=True)
    return {'status': 'KNOWN', 'count': len(times),
        'weekday_counts': {str(int(k)): int(v) for k, v in zip(*np.unique(weekday, return_counts=True))},
        'weekday_minute_counts': {f'{int(k)//1440}:{int(k)%1440:04d}': int(v) for k, v in zip(keys, counts)}}


def audit_f1_temporal_gap_clock(arrays, raw_issue_ns, *, source_certificate, raw_clock_metadata):
    """Replay F1 temporal metadata without prices, ATR reconstruction, IO or repair.

    The caller authenticates certificate/provenance files and input NPZ bytes.
    Only the admitted 15 fields and the complete preseal raw issue clock enter.
    Global clock validation precedes a strict F1 slice for every observation query.
    """
    import pandas as pd
    from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS, issue_path_contract
    from gx1.contracts.xau_tape_provenance_v1 import (
        scheduled_weekly_closure_mask, XAU_WEEKLY_CLOSURE_TIMEZONE,
        XAU_WEEKLY_CLOSE_LOCAL, XAU_WEEKLY_REOPEN_LOCAL)
    cert, meta = source_certificate, raw_clock_metadata
    lower = int(np.datetime64('2021-01-01', 'ns').astype(np.int64))
    cutoff = int(np.datetime64('2022-01-01', 'ns').astype(np.int64))
    sealed = int(np.datetime64('2026-07-01', 'ns').astype(np.int64))
    spec = issue_path_contract(); tfs = spec['timeframes']
    duration = np.asarray(spec['horizon_minutes'], np.int64)*60_000_000_000
    _need(type(arrays) is dict and set(arrays) == set(F1_TEMPORAL_KEYS)
        and all(isinstance(v, np.ndarray) and not v.dtype.hasobject for v in arrays.values()), 'CLOCK_15_FIELDS')
    _need(type(cert) is dict and cert.get('schema_version') == 'gx1_native_m5_price_path_dataset_v1_population_certificate'
        and cert.get('fold_id') == 'F1' and cert.get('population_role') == 'FIT'
        and cert.get('M1_used') is False and type(cert.get('TEST_rows')) is int and cert['TEST_rows'] == 0
        and cert.get('lower_ns') == lower and cert.get('upper_ns') == cutoff, 'CLOCK_F1_CERTIFICATE')
    target_owner._ref(cert['arrays'])
    issue, source = arrays['issue_ns'], arrays['source_rows']; n = cert.get('rows')
    _need(type(n) is int and n > 0 and issue.dtype == source.dtype == np.int64
        and issue.shape == source.shape == (n,) and np.all(np.diff(issue) > 0)
        and np.all(np.diff(source) > 0) and np.all(source >= 0)
        and np.all(issue >= lower) and np.all(issue < cutoff) and np.all(issue % TICK_NS == 0), 'CLOCK_F1_AXES')
    bools = ('path_mature', 'terminal_observed', 'path_observed', 'scale_known')
    censors = ('terminal_censor_reason', 'path_censor_reason')
    for key in F1_TEMPORAL_KEYS:
        if key in ('issue_ns', 'source_rows'): continue
        shape = (n,) if key == 'reference_available_ns' else (n, len(tfs))
        dtype = np.bool_ if key in bools else np.int8 if key in censors else np.int64
        _need(arrays[key].shape == shape and arrays[key].dtype == dtype, 'CLOCK_SHAPE_DTYPE:'+key)
    headers = target_owner._headers(arrays)
    _need(type(cert.get('array_headers')) is dict and all(cert['array_headers'].get(k) == v for k, v in headers.items())
        and cert.get('issue_ns_sha256') == headers['issue_ns']['sha256']
        and cert.get('source_rows_sha256') == headers['source_rows']['sha256'], 'CLOCK_CERTIFICATE_HEADERS')
    _need(type(meta) is dict and meta.get('fields') == ['issue_ns']
        and type(meta.get('entries')) is int and meta['entries'] > 0
        and type(meta.get('first_ns')) is int and type(meta.get('last_ns')) is int
        and meta.get('sealed_TEST_start_ns') == sealed, 'CLOCK_RAW_METADATA')
    _need(isinstance(raw_issue_ns, np.ndarray) and raw_issue_ns.dtype == np.int64 and raw_issue_ns.ndim == 1
        and len(raw_issue_ns) == meta['entries'] and np.all(np.diff(raw_issue_ns) > 0)
        and int(raw_issue_ns[0]) == meta['first_ns'] and int(raw_issue_ns[-1]) == meta['last_ns']
        and 0 < int(raw_issue_ns[0]) <= int(raw_issue_ns[-1]) < sealed
        and np.all(raw_issue_ns % TICK_NS == 0), 'CLOCK_RAW_GLOBAL_RANGE')
    # No replay or histogram below uses observations outside this slice.
    raw = raw_issue_ns[(raw_issue_ns >= lower) & (raw_issue_ns < cutoff)]
    at = np.searchsorted(raw, issue); present_issue = at < len(raw)
    loc = np.flatnonzero(present_issue); present_issue[loc] &= raw[at[loc]] == issue[loc]
    _need(present_issue.all(), 'CLOCK_ISSUE_RAW_JOIN')
    endpoint = issue[:, None]+duration[None, :]; until = np.minimum(endpoint, cutoff-TICK_NS)
    mature = endpoint < cutoff
    grid = np.arange(int(issue[0]), int(until.max()), TICK_NS, dtype=np.int64)
    weekly = scheduled_weekly_closure_mask(pd.to_datetime(grid, utc=True))
    expected = grid[~weekly]; starts = raw-TICK_NS
    at = np.searchsorted(starts, expected); present = at < len(starts)
    loc = np.flatnonzero(present); present[loc] &= starts[at[loc]] == expected[loc]
    missing = expected[~present]
    expected_count = np.searchsorted(expected, until)-np.searchsorted(expected, issue)[:, None]
    missing_left = np.searchsorted(missing, issue)[:, None]
    missing_count = np.searchsorted(missing, until)-missing_left
    observed_count = np.searchsorted(raw, until, side='right')-np.searchsorted(raw, issue, side='right')[:, None]
    gap = np.full(endpoint.shape, -1, np.int64)
    has_gap = missing_count > 0
    if has_gap.any(): gap[has_gap] = missing[np.broadcast_to(missing_left, endpoint.shape)[has_gap]]
    terminal = np.zeros(endpoint.shape, np.bool_)
    terminal_at = np.searchsorted(raw, endpoint[mature]); found = terminal_at < len(raw)
    loc = np.flatnonzero(found); found[loc] &= raw[terminal_at[loc]] == endpoint[mature][loc]
    terminal[mature] = found
    path = mature & (observed_count > 0) & (missing_count == 0)
    replay = {'endpoint_ns': endpoint, 'path_mature': mature, 'terminal_observed': terminal,
        'path_observed': path, 'reference_available_ns': issue,
        'expected_open_bars': expected_count, 'observed_bars': observed_count,
        'missing_open_bars': missing_count, 'first_missing_open_ns': gap,
        'prefix_observed_until_ns': np.where(has_gap, gap, until),
        'terminal_censor_reason': np.where(terminal, 0, np.where(~mature, 1, 4)).astype(np.int8),
        'path_censor_reason': np.where(path, 0, np.where(~mature, 1, np.where(has_gap, 2, 3))).astype(np.int8)}
    comparisons = {}
    for key, value in replay.items():
        saved = arrays[key]; mismatch = saved != value
        residual = saved.astype(object)-value.astype(object)
        comparisons[key] = {'status': 'MISMATCH' if mismatch.any() else 'MATCHED', 'cells': int(value.size), 'mismatch_cells': int(mismatch.sum()),
            'mismatch_issue_rows': int(mismatch.any(axis=1).sum()) if mismatch.ndim == 2 else int(mismatch.sum()),
            'minimum_saved_minus_replay': int(residual.min()), 'maximum_saved_minus_replay': int(residual.max()),
            'maximum_absolute_residual': int(np.abs(residual).max()),
            'mismatches_by_timeframe': {tf: int(mismatch[:, j].sum()) for j, tf in enumerate(tfs)} if mismatch.ndim == 2 else None}
    # Endpoint presence is evaluated at the close; closure applies to its start.
    endpoint_weekly = scheduled_weekly_closure_mask(pd.to_datetime((endpoint-TICK_NS).ravel(), utc=True)).reshape(endpoint.shape)
    per_tf = {}
    for j, tf in enumerate(tfs):
        scale = arrays['scale_known'][:, j]
        per_tf[tf] = {'horizon_minutes': spec['horizon_minutes'][j], 'mature_rows': int(mature[:, j].sum()),
            'immature_rows': int((~mature[:, j]).sum()), 'terminal_observed': int(terminal[:, j].sum()),
            'path_observed': int(path[:, j].sum()), 'terminal_ATR_support_using_saved_scale': int((terminal[:, j]&scale).sum()),
            'path_ATR_support_using_saved_scale': int((path[:, j]&scale).sum()),
            'mature_endpoint_barstart_weekly_excluded': int((mature[:, j]&endpoint_weekly[:, j]).sum()),
            'path_observed_terminal_missing_weekly_endpoint': int((path[:, j]&~terminal[:, j]&endpoint_weekly[:, j]).sum()),
            'expected_open_bars_sum': int(expected_count[:, j].sum()), 'observed_bars_sum': int(observed_count[:, j].sum()),
            'unexpected_missing_open_bars_sum': int(missing_count[:, j].sum()),
            'source_clock_count_identity_mismatch_cells': int((observed_count[:, j] != expected_count[:, j]-missing_count[:, j]).sum())}
    d1 = tfs.index('D1'); cohorts = {}
    for basis, t, p in (('saved', arrays['terminal_observed'], arrays['path_observed']), ('replay', terminal, path)):
        t, p = t[:, d1]&arrays['scale_known'][:, d1], p[:, d1]&arrays['scale_known'][:, d1]
        groups = {'both': t&p, 'terminal_only': t&~p, 'path_only': p&~t, 'neither': ~t&~p}
        cohorts[basis] = {}
        for name, use in groups.items():
            first = (arrays['first_missing_open_ns'] if basis == 'saved' else gap)[use, d1]; known_gap = first >= 0
            cohorts[basis][name] = {'rows': int(use.sum()), 'issue_UTC': _temporal_phase(issue[use], timezone='UTC'),
                'issue_NY': _temporal_phase(issue[use], timezone=XAU_WEEKLY_CLOSURE_TIMEZONE),
                'first_gap_known_rows': int(known_gap.sum()), 'first_gap_unknown_rows': int((~known_gap).sum()),
                'first_gap_NY': _temporal_phase(first[known_gap], timezone=XAU_WEEKLY_CLOSURE_TIMEZONE),
                'mature_weekly_excluded_endpoint_rows': int((use&mature[:, d1]&endpoint_weekly[:, d1]).sum()),
                'immature_rows': int((use&~mature[:, d1]).sum()),
                'saved_scale_unknown_rows': int((use&~arrays['scale_known'][:, d1]).sum())}
        _need(sum(v['rows'] for v in cohorts[basis].values()) == n, 'CLOCK_D1_COHORT_CLOSURE')
    return target_owner._seal({'schema_version': SCHEMA+'_F1_temporal_gap_clock', 'rows': n,
        'population_role': 'F1_FIT', 'all_issue_axis_preserved': True, 'all_clock_queries_before_F1_cutoff': True,
        'input_array_headers': headers, 'raw_issue_ns_header': target_owner._headers({'issue_ns': raw_issue_ns})['issue_ns'],
        'raw_global_range_validated': {'entries': len(raw_issue_ns), 'first_ns': int(raw_issue_ns[0]),
            'last_ns': int(raw_issue_ns[-1]), 'sealed_TEST_start_ns': sealed},
        'logical_query': {'lower_inclusive_ns': lower, 'cutoff_exclusive_ns': cutoff,
            'raw_F1_observations': len(raw), 'maximum_observation_queried_ns': int(raw[-1])},
        'clock_owners': {'durations': 'gx1.contracts.market_state_native_m5_targets_v1.issue_path_contract',
            'projection': 'gx1.audit.native_m5_price_path_dataset_v1.project_raw',
            'weekly_closure': 'gx1.contracts.xau_tape_provenance_v1.scheduled_weekly_closure_mask',
            'timezone': XAU_WEEKLY_CLOSURE_TIMEZONE, 'close_local': list(XAU_WEEKLY_CLOSE_LOCAL),
            'reopen_local': list(XAU_WEEKLY_REOPEN_LOCAL), 'endpoint_barstart': 'endpoint_ns-minus-TICK_NS'},
        'field_replay': comparisons, 'replay_matches_all_stored_temporal_fields': all(v['mismatch_cells'] == 0 for v in comparisons.values()),
        'per_timeframe': per_tf, 'D1_ATR_disjoint_cohorts': cohorts,
        'F1_expected_clock': {'grid_barstart_slots': len(grid), 'weekly_excluded_slots': int(weekly.sum()),
            'expected_open_slots': len(expected), 'unexpected_missing_open_slots': len(missing),
            'unexpected_missing_NY': _temporal_phase(missing, timezone=XAU_WEEKLY_CLOSURE_TIMEZONE),
            'unexpected_missing_UTC': _temporal_phase(missing, timezone='UTC'),
            'observed_weekly_excluded_barstarts': int(scheduled_weekly_closure_mask(pd.to_datetime(starts[(starts >= issue[0]) & (starts < until.max())], utc=True)).sum())},
        'authenticated_not_reconstructed': ['issue_ns', 'source_rows', 'scale_known'],
        'all_issue_axis_and_UNKNOWN_preserved': True, 'targets_or_masks_modified': False,
        'scope': {'IO': 0, 'fits': 0, 'NN_forwards': 0, 'model_constructions': 0, 'prices_or_ATR_decoded': False,
            'metadata_file_authentication_owner': 'caller', 'ATR_asof_or_price_correctness_proven': False,
            'calendar_or_censor_repair': False, 'predictive_utility_proven': False},
        'interpretation_limits': ['Repeated unexpected-gap phases are observations, never authorized closures.',
            'Only weekly BARSTART exclusions are declared; exact terminal and complete path are separate facts.',
            'Saved scale_known is authenticated, not reconstructed; ATR support is conditional on that metadata.',
            'Temporal replay consistency does not prove M5 learning cause, indicator value or profitable predictions.']})


# Fixed before genuine payload admission; numerical, not outcome-selected.
CONVEX_MEAN_RELATIVE_TOLERANCE = math.sqrt(np.finfo(np.float64).eps)
CONVEX_MEAN_MAX_SWEEPS = 4096


def _convex_mean_matrix():
    names = tuple(M5_LINEAR_MEAN_CONSTRAINTS)
    matrix = np.zeros((len(names), 7), np.float64)
    for i, name in enumerate(names):
        for j, coefficient in M5_LINEAR_MEAN_CONSTRAINTS[name].items(): matrix[i, j] = coefficient
    _need(matrix.shape == (13, 7) and np.all(np.linalg.norm(matrix, axis=1) > 0), 'CONVEX_13_LINEAR_CONSTRAINTS')
    return names, matrix


def _convex_mean_project(values, rms, matrix):
    """Weighted halfspace Dykstra, equivalently cyclic nonnegative dual descent.

    min .5||z-z0||^2 subject to Cz>=0, where z=x/RMS and rows of
    C=A*diag(RMS) are normalized. No truth/mask/statistics fitting occurs.
    """
    _need(values.dtype == np.float64 and values.ndim == 2 and values.shape[1] == 7
        and rms.shape == (7,) and np.isfinite(values).all() and np.isfinite(rms).all()
        and np.all(rms > 0) and matrix.shape == (13, 7), 'CONVEX_SOLVER_INPUT')
    weighted = matrix*rms[None, :]; normals = weighted/np.linalg.norm(weighted, axis=1)[:, None]
    z0 = values/rms; z = z0.copy(); dual = np.zeros((len(values), len(matrix)), np.float64)
    _need(np.isfinite(z0).all() and np.isfinite(normals).all(), 'CONVEX_FINITE_NORMALIZATION')
    scale = np.maximum(1., np.max(np.abs(z0), axis=1)) if len(z0) else np.empty(0)
    sweeps = np.zeros(len(z), np.int64); done = np.all(z@normals.T >= 0, axis=1)
    tolerance = CONVEX_MEAN_RELATIVE_TOLERANCE

    def evidence(indices):
        a, b, d, q = z[indices], z0[indices], dual[indices], scale[indices]
        slack = a@normals.T; correction = d@normals
        primal = .5*np.sum((a-b)**2, axis=1)
        objective_dual = -.5*np.sum(correction**2, axis=1)-np.sum(d*(b@normals.T), axis=1)
        stationarity = np.max(np.abs(a-b-correction), axis=1)/q
        primal_deficit = np.maximum(0., -np.min(slack, axis=1))/q
        dual_negative = np.maximum(0., -np.min(d, axis=1))/q
        complementarity = np.max(np.abs(d*slack), axis=1)/(q*q)
        gap = np.abs(primal-objective_dual)/(q*q)
        return {'primal_deficit': primal_deficit, 'dual_negative': dual_negative,
            'stationarity': stationarity, 'complementarity': complementarity, 'primal_dual_gap': gap}, primal, objective_dual

    for iteration in range(1, CONVEX_MEAN_MAX_SWEEPS+1):
        active = np.flatnonzero(~done)
        if not len(active): break
        a = z[active].copy(); d = dual[active].copy()
        for j, normal in enumerate(normals):
            new = np.maximum(0., d[:, j]-a@normal)
            a += (new-d[:, j])[:, None]*normal[None, :]; d[:, j] = new
        z[active] = a; dual[active] = d; sweeps[active] = iteration
        _need(np.isfinite(a).all() and np.isfinite(d).all(), 'CONVEX_FINITE_ITERATION')
        residuals, _, _ = evidence(active)
        done[active] = np.logical_and.reduce([v <= tolerance for v in residuals.values()])
    all_rows = np.arange(len(z)); residuals, primal, objective_dual = evidence(all_rows) if len(z) else ({k: np.empty(0) for k in
        ('primal_deficit', 'dual_negative', 'stationarity', 'complementarity', 'primal_dual_gap')}, np.empty(0), np.empty(0))
    qualified = bool(len(values)) and all(np.isfinite(v).all() and np.all(v <= tolerance) for v in residuals.values())
    projected = z*rms
    # Rows already feasible keep their exact original F64 values.
    projected[sweeps == 0] = values[sweeps == 0]
    histogram = {str(int(k)): int(v) for k, v in zip(*np.unique(sweeps, return_counts=True))}
    certificate = {'status': 'CONVERGED_KKT' if qualified else 'NUMERIC_NOT_QUALIFIED',
        'numerically_qualified': bool(qualified), 'relative_tolerance': tolerance,
        'tolerance_owner': 'sqrt(numpy.finfo(float64).eps)', 'maximum_sweeps': CONVEX_MEAN_MAX_SWEEPS,
        'completed_sweeps': int(sweeps.max()) if len(sweeps) else 0, 'rows': len(values),
        'unconverged_rows': int((~done).sum()), 'sweep_count_histogram': histogram,
        **{key+'_relative_max': float(v.max()) if len(v) else 0. for key, v in residuals.items()},
        'primal_objective_sum': _sum(primal), 'dual_objective_sum': _sum(objective_dual),
        'signed_primal_minus_dual_sum': _sum(primal-objective_dual),
        'dual_multiplier_min': float(dual.min()) if dual.size else None,
        'dual_multiplier_max': float(dual.max()) if dual.size else None,
        'relative_scale': 'max(1,max_j_abs(original_j/frozenFIT_RMS_j)); squared for complementarity/gap',
        'stationarity': 'z-z0-C.T*lambda=0; C*z>=0; lambda>=0; lambda_i*(C*z)_i=0',
        'dual_objective': '-0.5*||C.T*lambda||^2-lambda.T*C*z0',
        'constraint_normalization': 'C_i=(A_i*RMS)/Euclidean_norm(A_i*RMS)',
        'method': 'cyclic_normalized_halfspace_Dykstra_nonnegative_dual_coordinate_descent',
        'targets_or_masks_consumed': False, 'complete_requires_numerically_qualified': True}
    return projected, certificate


def _convex_error(prediction, truth):
    if not len(truth): return {'status': 'UNKNOWN', 'count': 0, 'SSE': None, 'MSE': None}
    sse = _sum((prediction-truth)**2)
    return {'status': 'KNOWN', 'count': len(truth), 'SSE': sse, 'MSE': sse/len(truth)}


def audit_m5_fit_convex_mean_coherence(target_arrays, prediction_arrays, *, target_certificate, prediction_metadata, fit_statistics):
    """Pure frozen FIT-only coherence control; no output arrays or learned mapping."""
    targets, prediction = target_arrays, prediction_arrays
    cert = target_owner._sealed(target_certificate, 'CONVEX_TARGET_CERTIFICATE_SEAL')
    stats, mean, rms, _ = original._statistics(fit_statistics)
    lower = int(np.datetime64('2021-01-01', 'ns').astype(np.int64)); cutoff = int(np.datetime64('2022-01-01', 'ns').astype(np.int64))
    _need(type(targets) is dict and set(targets) == set(target_owner.TARGET_KEYS), 'CONVEX_FIVE_TARGET_FIELDS')
    n = target_owner._domain(targets, lower_ns=lower, upper_ns=cutoff)
    _need(type(prediction) is dict and set(prediction) == {'issue_ns','source_rows',original.MEAN_KEY,original.VALID_KEY}
        and all(isinstance(v,np.ndarray) for v in prediction.values()), 'CONVEX_FOUR_PREDICTION_FIELDS')
    headers = {'targets': target_owner._headers(targets), 'prediction': target_owner._headers(prediction)}
    _need(cert.get('schema_version') == target_owner.SCHEMA+'_target_certificate'
        and cert.get('population_role') == 'FIT' and cert.get('fold_id') == 'F1'
        and cert.get('target_names') == list(target_owner.TARGET_NAMES) and cert.get('rows') == n
        and cert.get('target_storage_dtype') == '<f8' and cert.get('lower_ns') == lower
        and cert.get('upper_ns') == cert.get('fit_cutoff_ns') == cutoff
        and all(cert.get(k) == 0 for k in ('target_statistics_fits','model_constructions','NN_forwards','TEST_rows'))
        and cert.get('input_normalization_refit') is False and cert.get('state_targets_changed') is False
        and cert.get('array_headers') == headers['targets'], 'CONVEX_FROZEN_F1_TARGET_CERTIFICATE')
    known = targets['target_mask']; counts = known.sum(axis=0).tolist()
    _need(cert.get('known_counts') == counts and cert.get('unknown_counts') == (n-known.sum(axis=0)).tolist()
        and all(cert.get(k+'_sha256') == headers['targets'][k]['sha256'] for k in ('issue_ns','source_rows')), 'CONVEX_TARGET_COUNTS_AXES')
    _need(stats.get('target_certificate_sha256') == cert['contract_sha256']
        and stats.get('task_contract_sha256') == cert.get('task_contract_sha256')
        and stats.get('target_array_headers') == headers['targets'] and stats.get('rows') == n
        and stats.get('known_counts') == cert['known_counts'] and stats.get('unknown_counts') == cert['unknown_counts']
        and all(stats.get(k+'_sha256') == cert[k+'_sha256'] for k in ('issue_ns','source_rows'))
        and all(stats.get(k) is False for k in ('epsilon_used','clipping_used'))
        and all(stats.get(k) == 0 for k in ('model_constructions','NN_forwards','TEST_rows')), 'CONVEX_FROZEN_STATISTICS_BINDING')
    _need(type(prediction) is dict and set(prediction) == {'issue_ns','source_rows',original.MEAN_KEY,original.VALID_KEY}
        and all(isinstance(v,np.ndarray) for v in prediction.values()), 'CONVEX_FOUR_PREDICTION_FIELDS')
    p, valid = prediction[original.MEAN_KEY], prediction[original.VALID_KEY]
    _need(p.dtype == np.float32 and p.shape == (n,7) and valid.dtype == np.bool_ and valid.shape == (n,7)
        and np.isfinite(p[valid]).all() and prediction['issue_ns'].dtype == prediction['source_rows'].dtype == np.int64
        and np.array_equal(prediction['issue_ns'],targets['issue_ns'])
        and np.array_equal(prediction['source_rows'],targets['source_rows']), 'CONVEX_PREDICTION_AXIS_DOMAIN')
    meta = prediction_metadata
    _need(type(meta) is dict and meta.get('population') == 'FIT' and meta.get('rows') == n
        and type(meta.get('prediction')) is dict and set(meta['prediction']) == {'arrays','array_headers'}
        and meta['prediction']['array_headers'] == headers['prediction'], 'CONVEX_PREDICTION_METADATA')
    target_owner._ref(meta['prediction']['arrays'])
    previous = target_owner._sealed(meta['metrics'], 'CONVEX_PREDICTION_METRICS_SEAL')
    _need(previous.get('schema_version') == original.SCHEMA and previous.get('input_array_headers') == headers
        and previous.get('fit_statistics_contract_sha256') == stats['contract_sha256']
        and previous.get('FIT_cutoff_ns') == cutoff and previous.get('target_names') == list(target_owner.TARGET_NAMES),
        'CONVEX_PREDICTION_FROZEN_STATISTICS')
    names, matrix = _convex_mean_matrix(); projectable = valid.all(axis=1)
    projected = p.astype(np.float64); chosen, certificate = _convex_mean_project(projected[projectable], rms, matrix)
    projected[projectable] = chosen
    movement = projected[projectable]-p[projectable].astype(np.float64)
    rows = np.ones(n,bool); constant = np.broadcast_to(mean,(n,7))
    constraints = {'original': _inequalities(p.astype(np.float64),valid,rows,dtype=np.float32),
        'projected': _inequalities(projected,valid,rows,dtype=np.float64),
        'frozen_FIT_constant': _inequalities(constant,np.ones((n,7),bool),rows,dtype=np.float64)}
    scores = None
    if certificate['numerically_qualified']:
        coordinates = {}; normalized = {key: [] for key in ('original','projected','frozen_FIT_constant')}
        references = {'original':p.astype(np.float64),'projected':projected,'frozen_FIT_constant':constant}
        for j,name in enumerate(target_owner.TARGET_NAMES):
            use = known[:,j]&valid[:,j]; truth = targets['target_atr'][use,j]
            cell = {'known_count':int(known[:,j].sum()),'unknown_count':int((~known[:,j]).sum()),
                'same_cohort_count':int(use.sum()),'known_invalid_prediction_count':int((known[:,j]&~valid[:,j]).sum())}
            for label,values in references.items():
                cell[label] = original._square_summary(values[use,j]-truth,rms[j]); normalized[label].append(cell[label]['normalized_MSE'])
            coordinates[name] = cell
        contrasts = {}
        for name in ('Q','A'):
            weights = np.asarray(CONTRASTS[name]); truth, truth_valid = _linear(targets['target_atr'],known,weights)
            original_values, prediction_valid = _linear(p.astype(np.float64),valid,weights)
            use = truth_valid&prediction_valid; cell={'same_cohort_count':int(use.sum()),
                'truth_known_count':int(truth_valid.sum()),'truth_unknown_count':int((~truth_valid).sum()),'references':{}}
            for label,values in references.items():
                forecast, _ = _linear(values,np.ones((n,7),bool) if label=='frozen_FIT_constant' else valid,weights)
                f,t = forecast[use],truth[use]; fs,ts=np.sign(f),np.sign(t)
                cell['references'][label] = {**_convex_error(f,t),
                    'forecast_sign_counts':{str(s):int((fs==s).sum()) for s in (-1,0,1)},
                    'truth_sign_counts':{str(s):int((ts==s).sum()) for s in (-1,0,1)},
                    'three_sign_correct_count':int((fs==ts).sum()),
                    'three_sign_accuracy':float((fs==ts).mean()) if len(t) else None}
            contrasts[name]=cell
        scores = {'coordinates':coordinates,'contrasts':contrasts,
            'original_mean7_normalized_MSE':{k:sum(v)/7 if all(x is not None for x in v) else None for k,v in normalized.items()},
            'cohort_rule':'Each coordinate/contrast uses identical original-valid and truth-known rows for all three references.'}
    return target_owner._seal({'schema_version':SCHEMA+'_M5_FIT_convex_mean_coherence',
        'rows':n,'population_role':'F1_FIT','input_array_headers':headers,
        'target_certificate_contract_sha256':cert['contract_sha256'],'fit_statistics_contract_sha256':stats['contract_sha256'],
        'prediction_arrays':meta['prediction']['arrays'],'projection_certificate':certificate,
        'constraint_owner':'M5_LINEAR_MEAN_CONSTRAINTS shared unchanged with _inequalities',
        'constraint_names':list(names),'constraint_matrix':matrix.tolist(),
        'constraints_are_necessary_not_complete_convex_hull':True,'nonlinear_realized_identities_forced':False,
        'scores_status':'KNOWN' if scores is not None else 'BLOCKED_NUMERIC_NOT_QUALIFIED','scores':scores,
        'constraint_violations':constraints,
        'movement':{'projectable_rows':int(projectable.sum()),'nonprojectable_rows':int((~projectable).sum()),
            'rows_moved':int(np.any(movement!=0,axis=1).sum()),
            'weighted_squared_distance_sum':_sum((movement/rms)**2),
            'coordinate_squared_movement_sums':np.sum(movement**2,axis=0).tolist(),
            'maximum_absolute_coordinate_movement':float(np.abs(movement).max()) if movement.size else None,
            'projected_prediction_sha256':target_owner._array_sha(projected),
            'prediction_valid_sha256_unchanged':headers['prediction'][original.VALID_KEY]['sha256']},
        'all_issue_axis_and_UNKNOWN_preserved':True,'target_masks_or_statistics_modified':False,
        'partial_invalid_prediction_rows':'Retained unchanged; no invented missing coordinate for joint projection.',
        'projection_uses_targets_or_target_masks':False,'projected_arrays_returned_or_written':False,
        'scope':{'IO':0,'fits':0,'NN_forwards':0,'model_constructions':0,'target_statistics_fits':0,
            'SCORE_rows':0,'TEST_rows':0,'ONLINE_function_change':False,'metadata_file_authentication_owner':'caller'},
        'interpretation_limits':['Weighted projection may mechanically reduce total squared error to feasible truths; it adds no information.',
            'Q/A contrast MSE can improve or worsen; no sign, threshold, model or outcome subset is selected.',
            'The13 linear inequalities are necessary conditional-mean constraints, not a complete hull or realised-row nonlinear identities.',
            'FIT coherence does not prove generalization, profitable predictions or authorize an ONLINE change.']})
