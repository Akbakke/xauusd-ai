"""Synthetic algebra/readout fixtures only; no private files, model or payload IO."""
import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from gx1.audit import native_m5_direction_price_path_diagnosis_metrics_v1 as owner
from gx1.audit import native_m5_low_adverse_metrics_v1 as old_metrics
from gx1.contracts import native_m5_low_adverse_targets_v1 as target_owner


def _design():
    return {'reference': {'path': '/synthetic/DESIGN.json', 'sha256': 'a'*64},
        'value': {'schema_version': 'gx1_m5_direction_price_path_diagnosis_design_v1',
            'new_training_authorized': False, 'TEST_authorized': False,
            'all_issue_axis_and_UNKNOWN_preserved': True,
            'populations': ['FIT_PASS001', 'FIT_PASS002', 'SCORE2022'], 'panels': ['fixed']*8,
            'pair_raw_identity': 'eUP^2+eDOWN^2=2*ec^2+0.5*eq^2; ec=(eUP+eDOWN)/2;eq=eUP-eDOWN',
            'pair_normalized_identity': '(wUP+wDOWN)*ec^2+(wUP-wDOWN)*ec*eq+(wUP+wDOWN)*eq^2/4'},
        'descriptive_quantiles': [0., .5, .9, .95, .99, 1.]}


def _statistics(y):
    means = y.mean(axis=0).tolist(); latent, decoded, gaps = target_owner._factory(means)
    return target_owner._seal({'schema_version': target_owner.SCHEMA+'_FIT_statistics',
        'target_names': list(target_owner.TARGET_NAMES), 'fit_cutoff_ns': int(np.datetime64('2022-01-01', 'ns').astype(np.int64)),
        'FIT_population_count': 1, 'target_statistics_fits': 1, 'SCORE_statistics': False,
        'input_normalization_refit': False, 'fit_mean_atr_float64': means,
        'fit_rms_atr_float64': np.sqrt(np.mean(y*y, axis=0)).tolist(),
        'factory_latent_bias_float32': latent, 'factory_decoded_mean_atr_float32': decoded,
        'factory_decoded_MAE_gaps_float32': gaps})


def _fixture(*, take=None, year=2022):
    months = [f'{year}-{m:02d}' for m in range(1, 13)]
    issue = np.asarray([int(np.datetime64(month+'-01', 'ns').astype(np.int64))+j*target_owner.TICK_NS for month in months for j in range(2)], np.int64)
    source = np.arange(len(issue), dtype=np.int64)+10
    # t,u,[-g]+,[d]+,d,[g]+,[u]+ for four genuine one-bar geometries.
    values = np.asarray([[1.75, 2., 0., 1., 1., .25, 2.],
        [-1.75, .5, .5, 2., 2., 0., .5],
        [2.75, 3., 0., 0., -1., 2., 3.],
        [-2.75, -1., 2., 3., 3., 0., 0.]], np.float64)
    y = np.tile(values, (6, 1)); stats = _statistics(y)
    target = {'issue_ns': issue, 'source_rows': source, 'target_atr': y,
        'target_mask': np.ones(y.shape, bool), 'target_available_ns': np.repeat((issue+target_owner.TICK_NS)[:, None], 7, axis=1)}
    pred = {'issue_ns': issue.copy(), 'source_rows': source.copy(), old_metrics.MEAN_KEY: y.astype(np.float32), old_metrics.VALID_KEY: np.ones(y.shape, bool)}
    up = y[:, 0] > 0
    state = {'issue_ns': issue.copy(), 'target_start_ns': np.repeat(issue[:, None], 5, axis=1),
        'validity_ns': np.repeat((issue+target_owner.TICK_NS)[:, None], 5, axis=1),
        'mature': np.ones((len(issue), 5), bool), 'activity_known': np.ones((len(issue), 5), bool),
        'activity': np.ones((len(issue), 5), bool), 'side_known': np.ones((len(issue), 5), bool),
        'side_up': np.repeat(up[:, None], 5, axis=1)}
    if take is not None:
        pred = {k: v[take].copy() for k,v in pred.items()}; target = {k: v[take].copy() for k,v in target.items()}; state = {k: v[take].copy() for k,v in state.items()}
    return pred, target, stats, state, months


def _run(case, design=None):
    pred, target, stats, state, months = case
    return owner.diagnose(pred, target, stats, native_state=state,
        native_source_rows=target['source_rows'], expected_months=months, design=_design() if design is None else design)


def _unknown(target, row, columns):
    target['target_mask'][row, columns] = False; target['target_atr'][row, columns] = np.nan; target['target_available_ns'][row, columns] = -1


def test_unequal_RMS_raw_common_contrast_and_signed_cross_closure():
    case = _fixture(); p = case[0][old_metrics.MEAN_KEY]; p[:, 1] += 1; p[:, 4] += 2
    pooled = _run(case)['pooled']; pair = pooled['pair_bridges']['MFE']['references']['model']
    raw = pair['raw_common_cohort_SSE']; weighted = pair['normalized_common_cohort_SSE']
    assert raw['common'] == 2*24*1.5**2 and raw['contrast'] == .5*24 and raw['cross'] == 0
    assert weighted['cross'] < 0 and weighted['closure']['within_bound'] is True
    assert raw['sum'] == raw['direct'] and weighted['sum'] == pytest.approx(weighted['direct'])
    assert all(v['closure']['within_bound'] is True for v in pooled['original_mean7_bridge'].values())
    gains = sum(v['prior_minus_model_mean7_contributions']['sum_with_unpaired'] for v in pooled['pair_bridges'].values())
    gains += pooled['original_mean7_bridge']['own_F64_FIT_mean']['terminal_contribution']-pooled['original_mean7_bridge']['model']['terminal_contribution']
    assert gains == pytest.approx(pooled['original_heads']['mean7_normalized_MSE']['own_F64_FIT_mean']-pooled['original_heads']['mean7_normalized_MSE']['model'])


def test_mismatched_head_validity_has_explicit_unpaired_terms_and_mean7_closes():
    case = _fixture(); case[0][old_metrics.VALID_KEY][0, 1] = False; case[0][old_metrics.MEAN_KEY][0, 1] = np.nan
    pooled = _run(case)['pooled']; pair = pooled['pair_bridges']['MFE']
    assert pair['common_count'] == pair['UP_count'] == 23 and pair['DOWN_count'] == 24
    assert pair['DOWN_only_count'] == 1 and pair['same_coordinate_support'] is False
    assert pair['references']['own_F64_FIT_mean']['original_mean7_loss_terms']['unpaired'] > 0
    assert pooled['original_mean7_bridge']['model']['closure']['within_bound'] is True
    assert pooled['original_mean7_bridge']['own_F64_FIT_mean']['closure']['within_bound'] is True


def test_target_one_bar_identities_gap_anchor_and_native_state_are_measured():
    r = _run(_fixture())['pooled']['algebra_and_mean_domain']
    assert r['target_identity_beyond_rounding_count'] == r['target_q_vs_risk_sign_mismatches'] == 0
    assert r['native_state_side_sign_check']['strict_sign_disagreement_or_zero_count'] == 0
    assert r['anchor_outside_future_range'] == {'known': 24, 'above_future_high': 6, 'below_future_low': 6}
    assert all(v['beyond_operand_rounding_count'] == 0 for v in r['target_inequalities'].values())


def test_mean_positivepart_is_not_imposed_and_legitimate_conflict_is_unresolved():
    case = _fixture(take=slice(0,2)); y = case[1]['target_atr']
    y[:] = [[10.,10.,0.,0.,-10.,10.,10.], [-15.75,1.,.5,16.,16.,0.,1.]]
    case[3]['side_known'][:] = False; case[3]['side_up'][:] = False
    stats = _statistics(y); case = (case[0],case[1],stats,case[3],case[4]); case[0][old_metrics.MEAN_KEY][:] = stats['fit_mean_atr_float64']
    result = _run(case)['pooled']; domain = result['algebra_and_mean_domain']
    assert stats['fit_mean_atr_float64'][3] > max(stats['fit_mean_atr_float64'][4],0)
    assert domain['conditional_mean_positive_part_equalities_required'] is False
    assert all(v['beyond_operand_rounding_count'] == 0 for v in domain['conditional_mean_inequalities'].values())
    assert result['relation_ledgers']['strict_Pareto']['classes']['UNRESOLVED']['rows'] == 2


def test_fixed_Pareto_signs_conflicts_equalities_and_invalid_are_separate():
    case = _fixture(take=slice(0,5)); p = case[0][old_metrics.MEAN_KEY]
    p[:,1] = [2,1,2,1,2];p[:,4] = [1,2,1,1,1];p[:,3] = [1,2,2,1,1];p[:,6] = [2,1,1,1,2]
    p[:,0] = [1,-1,0,1,1];case[0][old_metrics.VALID_KEY][4,1] = False;p[4,1] = np.nan
    out = _run(case)['pooled']['relation_ledgers'];c = out['strict_Pareto']['classes']
    assert {k:v['rows'] for k,v in c.items()} == {'UP':1,'DOWN':1,'UNRESOLVED':2,'UNAVAILABLE':1}
    assert out['original_terminal_sign']['classes']['EXACT_ZERO']['rows'] == 1
    assert out['strict_Pareto']['unresolved_is_market_FLAT'] is False
    assert out['strict_Pareto']['trade_or_winner_selection_authority'] is False


def test_original_and_Pareto_row_contributions_close_both_constants_with_gap_remainder():
    pooled = _run(_fixture())['pooled']
    for relation in pooled['relation_ledgers'].values():
        assert relation['matched_path_known_rows'] == 24
        for ref, entries in relation['row_contribution_identities'].items():
            for key in ('MFE','preMAE_upper'):
                e = entries[key];assert e['closure']['within_bound'] is True
                assert e['positive_sum']+e['negative_sum'] == pytest.approx(e['row_contributions']['sum'])
        assert relation['row_contribution_identities']['alwaysSHORT']['MAE_plus_MFE_rectification_remainder']['sum'] != 0


def test_UNKNOWN_retained_in_directional_and_unresolved_ledgers():
    case = _fixture(take=slice(0,4)); _unknown(case[1],0,slice(1,7)); case[0][old_metrics.MEAN_KEY][1,1] = case[0][old_metrics.MEAN_KEY][1,4]
    r = _run(case)['pooled']['relation_ledgers']
    assert r['original_terminal_sign']['forecast_directional_rows'] == 4
    assert r['original_terminal_sign']['matched_path_unknown_rows'] == 1
    assert r['strict_Pareto']['classes']['UNRESOLVED']['rows'] == 1
    assert r['strict_Pareto']['classes']['UP']['path_unknown'] == 1
    for ledger in r.values():
        assert sum(v['rows'] for v in ledger['classes'].values()) == 4
        assert all(v['rows']==v['path_known']+v['path_unknown'] for v in ledger['classes'].values())


def test_empty_support_is_UNKNOWN_and_empty_Pareto_is_not_PASS():
    case = _fixture(take=slice(0,2)); _unknown(case[1],slice(None),slice(None)); case[0][old_metrics.MEAN_KEY][:] = case[2]['fit_mean_atr_float64']
    r = _run(case);pool = r['pooled'];empty = r['per_UTC_month']['2022-12']
    assert pool['original_mean7_bridge']['model']['reconstructed_mean7'] is None
    assert pool['pair_bridges']['MFE']['references']['model']['raw_common_cohort_SSE'] is None
    assert pool['relation_ledgers']['strict_Pareto']['point_criterion_status'] == 'NOT_PASS_EMPTY'
    assert pool['relation_ledgers']['strict_Pareto']['strict_both_reference_point_criterion'] is False
    assert empty['rows']==0 and empty['contrasts']['Q']['target']['mean'] is None
    json.dumps(r,allow_nan=False)


def test_all_twelve_months_and_SSE_sums_reconstruct_pooled_without_month_selection():
    case = _fixture();case[0][old_metrics.MEAN_KEY][:,0] += np.linspace(0,1,24,dtype=np.float32)
    r = _run(case);assert list(r['per_UTC_month']) == case[4]
    for name in target_owner.TARGET_NAMES:
        for ref in REFERENCES:
            months = [v['original_heads']['coordinates'][name][ref] for v in r['per_UTC_month'].values()]
            pooled = r['pooled']['original_heads']['coordinates'][name][ref]
            assert sum(v['count'] for v in months) == pooled['count']
            assert sum(v['SSE'] for v in months) == pytest.approx(pooled['SSE'])
    assert r['scope']['fits']==r['scope']['NN_forwards']==0 and r['scope']['winner_selection'] is False


REFERENCES = ('model','own_F64_FIT_mean')


def test_native_state_window_mismatch_does_not_filter_original_training_axis():
    case = _fixture();case[3]['target_start_ns'][0,0] += target_owner.TICK_NS;case[3]['validity_ns'][0,0] += target_owner.TICK_NS
    q = _run(case)['pooled']
    assert q['rows']==24 and q['original_heads']['coordinates']['terminal.M5.ATR']['count']==24
    assert q['state_join']['exact_window_by_path_known_2x2'] == [[0,1],[0,23]]
    assert q['fixed_rank_correlation_panels']['T']['native_exact_known_state_side']['count']==23


def test_raw_mean_violation_and_one_ULP_operand_rounding_are_distinct_and_not_repaired():
    case = _fixture(take=slice(0,2));p = case[0][old_metrics.MEAN_KEY];p[:,1] = 1;p[:,0] = [np.nextafter(np.float32(1),np.float32(2)),2]
    before = p.copy();r = _run(case)['pooled']['algebra_and_mean_domain']['conditional_mean_inequalities']['terminal_below_high']
    assert r['raw_negative_count']==2 and r['beyond_operand_rounding_count']==1
    assert np.array_equal(p,before)


def test_target_identity_defect_is_explicit_without_silent_repair():
    case = _fixture();case[1]['target_atr'][0,3] += .25
    r = _run(case)['pooled']['algebra_and_mean_domain']
    assert r['target_identities']['upperUP_equals_positive_DOWN_MFE']['beyond_rounding_count']==1
    assert r['targets_or_predictions_repaired'] is False


def test_constant_predictions_and_single_class_rank_remain_UNKNOWN():
    case = _fixture(take=slice(0,1));case[0][old_metrics.MEAN_KEY][:] = case[2]['fit_mean_atr_float64']
    v = _run(case)['pooled']['fixed_rank_correlation_panels']['T']['T']
    assert v['rank_AUC'] is None and v['Pearson_correlation'] is None and v['probability_interpretation'] is False


@pytest.mark.parametrize('bad', ['months','year','availability','axis','dtype','design','quantiles'])
def test_contract_mismatches_fail_closed(bad):
    case = _fixture();design = _design()
    if bad=='months':case[4].pop()
    elif bad=='year':case = (*case[:4],[f'2023-{m:02d}' for m in range(1,13)])
    elif bad=='availability':case[1]['target_available_ns'][0,0] += target_owner.TICK_NS
    elif bad=='axis':case[0]['source_rows'][0] += 1
    elif bad=='dtype':case[1]['target_atr'] = case[1]['target_atr'].astype(np.float32)
    elif bad=='design':design['value']['new_training_authorized'] = True
    elif bad=='quantiles':design['descriptive_quantiles'] = [0.,1.,.5]
    with pytest.raises(RuntimeError):_run(case,design)


def test_seal_determinism_inputs_unchanged_and_no_IO_Torch_or_model_import():
    case = _fixture();before = copy.deepcopy(case);a = _run(case);b = _run(case)
    assert a==b and a['contract_sha256']==target_owner._sha({k:v for k,v in a.items() if k!='contract_sha256'})
    assert all(np.array_equal(v,before[0][k],equal_nan=True) for k,v in case[0].items())
    assert all(np.array_equal(v,before[1][k],equal_nan=True) for k,v in case[1].items())
    tree=ast.parse(Path(owner.__file__).read_text());imports=[n for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))]
    assert not any('torch' in ast.unparse(n) or 'gx1.models' in ast.unparse(n) for n in imports)
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='open' for n in ast.walk(tree))


def test_large_cancellation_bounds_bind_operands_in_pairs_and_ledger():
    pair = owner._parts(np.asarray([0.]), np.asarray([1.]), 1e16, 1.)
    assert pair['closure']['residual'] != 0 and pair['closure']['within_bound'] is True
    assert abs(pair['closure']['residual']) <= pair['closure']['bound']
    case = _fixture(take=slice(0,4)); y=case[1]['target_atr']; y[:,1]=1e16;y[:,4]=1e16
    y[0,1] += 2.;y[:,3]=y[:,4];y[:,6]=y[:,1]
    report=owner._relation(np.ones(4,bool),np.ones(4,np.int8),y,case[1]['target_mask'],np.asarray(_design()['descriptive_quantiles']),zero_label='EXACT_ZERO')
    closure=report['row_contribution_identities']['alwaysSHORT']['MFE']['closure']
    assert closure['residual'] != 0 and closure['within_bound'] is True
    assert abs(closure['residual']) <= closure['bound']


@pytest.mark.parametrize('name,head', [('UP_upper_below_DOWN_MFE_plus_DOWN_lower',3),('DOWN_upper_below_UP_MFE_plus_UP_lower',6)])
def test_additional_mean_upper_bounds_are_linear_not_positivepart_projection(name,head):
    case=_fixture(take=slice(0,2));p=case[0][old_metrics.MEAN_KEY];p[:]=case[2]['fit_mean_atr_float64'];p[0,head] += 10
    before=p.copy();r=_run(case)['pooled']['algebra_and_mean_domain']
    assert r['conditional_mean_inequalities'][name]['beyond_operand_rounding_count']==1
    assert r['target_inequalities'][name]['beyond_operand_rounding_count']==0
    assert np.array_equal(p,before)
