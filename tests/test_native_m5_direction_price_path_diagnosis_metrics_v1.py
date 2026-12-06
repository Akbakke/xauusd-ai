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


# BEGIN GX1 M5 SAME COHORT BRIDGE TESTS 20261205

def _bridge_design_fixture():
    return {'reference': {'path': '/synthetic/BRIDGE_DESIGN.json', 'sha256': 'b'*64},
        'value': {'schema_version': 'gx1_m5_direction_same_cohort_bridge_design_v1',
            'populations': ['FIT_PASS002','SCORE2022'], 'panels': ['fixed']*5,
            'prediction_rules_unchanged': 'Tsign; strictQ/A Pareto; equality/conflict UNRESOLVED and invalid UNAVAILABLE',
            'TEST_authorized': False, 'new_training_authorized': False,
            'diagnostic_Pareto_not_adopted': True, 'original_candidate_remains_rejected': True,
            'no_positive_edge_inference_from_reused_development': True},
        'descriptive_quantiles': _design()['descriptive_quantiles']}


def _saved_rule_case(*, take=slice(0,4)):
    case=_fixture(take=take);p=case[0][old_metrics.MEAN_KEY]
    for j in range(len(p)):
        t,relation=[(1,-1),(-1,1),(1,0),(-1,-1)][j%4];p[j,0]=t;p[j,2]=p[j,5]=0.
        if relation==1:p[j,1],p[j,4],p[j,3],p[j,6]=2.,1.,1.,2.
        elif relation==-1:p[j,1],p[j,4],p[j,3],p[j,6]=1.,2.,2.,1.
        else:p[j,1],p[j,4],p[j,3],p[j,6]=2.,1.,2.,1.  # Q/A conflict, not state FLAT.
    return case


def _bridge(case,design=None):
    return owner.same_cohort_bridge(case[0],case[1],expected_months=case[4],design=_bridge_design_fixture()if design is None else design)


def test_bridge_exact_full_retained_excluded_and_fixed_flip_sums():
    r=_bridge(_saved_rule_case())['pooled'];short=r['sum_and_denominator_bridges']['alwaysSHORT']
    assert r['rows']==4 and r['common_resolved_both_directional']=={'rows':3,'path_known':3,'path_unknown':0}
    assert {k:v['rows']for k,v in r['fixed_flips'].items()}=={'UP_to_DOWN':1,'DOWN_to_UP':1,'same_UP':0,'same_DOWN':1}
    assert short['MFE']['old_full_difference_sum']==5 and short['MFE']['old_retained_difference_sum']==1
    assert short['MFE']['old_excluded_difference_sum']==4 and short['MFE']['new_retained_difference_sum']==-1.5
    assert short['MFE']['same_cohort_new_minus_original_sum']==short['MFE']['sum_of_fixed_flip_contributions']==-2.5
    assert short['preMAE_upper']['same_cohort_new_minus_original_sum']==2.5
    assert short['MFE']['old_full_difference_mean']==1.25
    assert short['MFE']['retained_contribution_per_old_full_count']==.25 and short['MFE']['excluded_contribution_per_old_full_count']==1
    assert short['MFE']['same_cohort_new_minus_original_mean']==pytest.approx(-2.5/3)
    for base in r['sum_and_denominator_bridges'].values():
        for v in base.values():
            assert all(v[k]['within_bound']is True for k in('partition_sum_closure','partition_mean_closure','flip_sum_closure','baseline_difference_flip_closure'))


def test_bridge_UNKNOWN_flips_and_excluded_outcomes_keep_complete_axis():
    case=_saved_rule_case();_unknown(case[1],0,slice(1,7));_unknown(case[1],2,slice(1,7));r=_bridge(case)['pooled']
    assert r['rows']==4 and r['path_known']==2 and r['path_unknown']==2
    assert r['common_resolved_both_directional']=={'rows':3,'path_known':2,'path_unknown':1}
    assert r['fixed_flips']['UP_to_DOWN']['path_unknown']==1 and r['fixed_flips']['UP_to_DOWN']['path_known']==0
    assert r['fixed_flips']['UP_to_DOWN']['new_minus_original']['MFE']['moments']['mean']is None
    assert r['sum_and_denominator_bridges']['alwaysSHORT']['MFE']['sum_of_fixed_flip_contributions']==-1.5
    assert r['relations']['original_T_on_excluded_UNRESOLVED']['matched_path_unknown_rows']==1
    assert r['T_by_Pareto']['UP']['DOWN']['path_unknown']==1


def test_bridge_Pareto_resolved_Tzero_invalid_and_Pareto_invalid_remain_separate():
    case=_saved_rule_case();p=case[0][old_metrics.MEAN_KEY];v=case[0][old_metrics.VALID_KEY]
    p[0,0]=0;v[1,0]=False;p[1,0]=np.nan
    p[2,1],p[2,4],p[2,3],p[2,6]=2.,1.,1.,2.
    v[3,1]=False;p[3,1]=np.nan;r=_bridge(case)['pooled']
    assert r['Pareto_resolved_all']['rows']==3 and r['common_resolved_both_directional']['rows']==1
    assert r['resolved_noncomparable_T']=={'rows':2,'path_known':2,'path_unknown':0,'T_exact_zero':1,'T_unavailable':1,'no_original_direction_assigned':True}
    assert r['T_by_Pareto']['EXACT_ZERO']['DOWN']['rows']==1
    assert r['T_by_Pareto']['EXACT_ZERO']['DOWN']['original_T_chosen']is None
    assert r['T_by_Pareto']['EXACT_ZERO']['DOWN']['Pareto_chosen']is not None
    assert r['relations']['original_T_full']['forecast_directional_rows']==2
    assert r['relations']['original_T_on_excluded_UNAVAILABLE']['forecast_directional_rows']==1
    assert r['sum_and_denominator_bridges']['alwaysSHORT']['MFE']['partition_sum_closure']['within_bound']is True


def test_bridge_empty_resolved_equality_is_UNKNOWN_and_does_not_choose_winner():
    case=_saved_rule_case();p=case[0][old_metrics.MEAN_KEY];p[:,1]=p[:,4]
    r=_bridge(case)['pooled'];b=r['sum_and_denominator_bridges']['alwaysSHORT']['MFE']
    assert r['Pareto_resolved_all']['rows']==r['common_resolved_both_directional']['rows']==0
    assert b['same_cohort_new_minus_original_mean']is None and b['flip_sum_closure']['status']=='UNKNOWN'
    assert b['old_full_count']==b['excluded_UNRESOLVED_count']==4
    assert b['partition_sum_closure']['within_bound']is True
    assert r['relations']['Pareto_on_common_resolved']['strict_both_reference_point_criterion']is False


def test_bridge_all_unknown_empty_additive_sums_are_not_known_means():
    case=_saved_rule_case();_unknown(case[1],slice(None),slice(None));r=_bridge(case)['pooled']
    assert r['rows']==r['path_unknown']==4 and r['path_known']==0
    for base in r['sum_and_denominator_bridges'].values():
        for v in base.values():
            assert v['old_full_count']==v['retained_common_count']==0
            assert v['old_full_difference_sum']==0 and v['old_full_difference_mean']is None
            assert v['empty_additive_sum_is_not_known_outcome']is True
            assert v['same_cohort_new_minus_original_sum']is None
    json.dumps(r,allow_nan=False)


def test_bridge_all_twelve_months_sums_and_cross_table_partition():
    r=_bridge(_saved_rule_case(take=None));pool=r['pooled'];months=r['per_UTC_month']
    assert list(months)==[f'2022-{m:02d}'for m in range(1,13)]
    assert sum(v['rows']for v in months.values())==pool['rows']==24
    for row in pool['T_by_Pareto']:
        for column,v in pool['T_by_Pareto'][row].items():
            assert v['rows']==sum(m['T_by_Pareto'][row][column]['rows']for m in months.values())
    for base in pool['sum_and_denominator_bridges']:
        for field,v in pool['sum_and_denominator_bridges'][base].items():
            for key in('old_full_difference_sum','old_retained_difference_sum','old_excluded_difference_sum','new_retained_difference_sum','sum_of_fixed_flip_contributions'):
                assert v[key]==pytest.approx(sum(m['sum_and_denominator_bridges'][base][field][key]for m in months.values()))


def test_bridge_never_calls_full_diagnosis_state_or_statistics_and_keeps_old_prefix(monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('unnecessary full diagnosis/state/statistics')
    monkeypatch.setattr(owner,'diagnose',forbidden);monkeypatch.setattr(target_owner,'state_eval_masks',forbidden);monkeypatch.setattr(old_metrics,'_statistics',forbidden)
    case=_saved_rule_case();before=copy.deepcopy(case);report=_bridge(case)
    assert report['scope']['NN_forwards']==report['scope']['fits']==0 and report['scope']['rule_or_winner_selection']is False
    assert all(np.array_equal(v,before[0][k],equal_nan=True)for k,v in case[0].items())
    assert all(np.array_equal(v,before[1][k],equal_nan=True)for k,v in case[1].items())
    import hashlib
    prefix=Path(owner.__file__).read_text().split('# BEGIN GX1 M5 SAME COHORT BRIDGE 20261205')[0].rstrip()+'\n'
    # Authorized audit-only extraction: reconstruct the unchanged historical
    # prefix, proving both old bytes and the shared13 coefficient literal.
    tree=ast.parse(prefix)
    shared=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='M5_LINEAR_MEAN_CONSTRAINTS' for t in n.targets))
    literal=ast.get_source_segment(prefix,shared.value)
    prefix=prefix.replace(ast.get_source_segment(prefix,shared)+'\n\n\n','',1)
    prefix=prefix.replace('expressions = M5_LINEAR_MEAN_CONSTRAINTS','expressions = '+literal,1)
    assert hashlib.sha256(prefix.encode()).hexdigest()=='dde00b8c82fcc31ec6bd0ba4230d9546099d279759fdd7914fba59c3f5c53ed2'


@pytest.mark.parametrize('bad',['schema','authority','changed_rule','prediction_axis','target_unknown'])
def test_bridge_contract_mismatches_rejected(bad):
    case=_saved_rule_case();design=_bridge_design_fixture()
    if bad=='schema':design['value']['schema_version']='old'
    elif bad=='authority':design['value']['new_training_authorized']=True
    elif bad=='changed_rule':design['value']['prediction_rules_unchanged']='different rule'
    elif bad=='prediction_axis':case[0]['source_rows'][0]+=1
    else:case[1]['target_mask'][0,1:]=False
    with pytest.raises(RuntimeError):_bridge(case,design)

def test_bridge_large_signed_row_cancellation_uses_absolute_contribution_scale():
    case=_saved_rule_case();y=case[1]['target_atr'];y[:]=0.
    y[:,1]=[1e16,1.,0.,0.];y[:,4]=[0.,0.,1e16,0.];y[:,3]=y[:,4];y[:,6]=y[:,1]
    p=case[0][old_metrics.MEAN_KEY];p[:]=0.;p[:,0]=1.;p[:,1]=2.;p[:,4]=1.;p[:,3]=1.;p[:,6]=2.
    p[1,1]=p[1,4];p[3,1]=p[3,4]
    b=_bridge(case)['pooled']['sum_and_denominator_bridges']['alwaysSHORT']['MFE']
    assert b['partition_sum_closure']['residual']!=0 and b['partition_sum_closure']['within_bound']is True
    assert b['partition_mean_closure']['residual']!=0 and b['partition_mean_closure']['within_bound']is True
    assert b['partition_sum_closure']['bound']>abs(b['partition_sum_closure']['residual'])
    p[:,1]=2.;p[:,4]=1.;p[1,1],p[1,4],p[1,3],p[1,6]=1.,2.,2.,1.
    b=_bridge(case)['pooled']['sum_and_denominator_bridges']['alwaysSHORT']['MFE']
    assert b['baseline_difference_flip_closure']['residual']!=0
    assert b['baseline_difference_flip_closure']['within_bound']is True
    assert b['baseline_difference_flip_closure']['bound']>abs(b['baseline_difference_flip_closure']['residual'])


# END GX1 M5 SAME COHORT BRIDGE TESTS 20261205



def _support_fixture(n=211):
    from gx1.audit.native_m5_price_path_dataset_v1 import model_schema
    levels = {'path': '/synthetic/F1_LEVELS.json', 'sha256': '1'*64}
    schema = model_schema('F1', levels)
    start = int(np.datetime64('2021-01-04', 'ns').astype(np.int64))
    issue = start+np.arange(n, dtype=np.int64)*target_owner.TICK_NS
    duration = np.repeat(np.asarray([5, 15, 60, 240, 1440], np.int64)*60_000_000_000, 7)
    # A signed negative UP MFE is valid; it must never be floored at zero.
    y = np.tile(np.asarray([-1.5, -.5, 1., 2., 2., 0., 0.], np.float64), (n, 5))
    arrays = {'issue_ns': issue, 'source_rows': np.arange(1000, 1000+n, dtype=np.int64),
        'regression': y, 'regression_mask': np.ones((n, 35), np.bool_),
        'regression_available_ns': issue[:, None]+duration[None, :]}
    cert = {'schema_version': 'gx1_native_m5_price_path_dataset_v1_population_certificate',
        'fold_id': 'F1', 'population_role': 'FIT', 'M1_used': False, 'TEST_rows': 0,
        'levels': levels, 'model_schema': {'path': '/synthetic/F1_MODEL_SCHEMA.json', 'sha256': '2'*64},
        'arrays': {'path': '/synthetic/F1_FIT_TARGETS.npz', 'sha256': '3'*64},
        'target_contract_sha256': schema['contract_sha256'], 'rows': n, 'lower_ns': start,
        'upper_ns': int(np.datetime64('2022-01-01', 'ns').astype(np.int64))}
    _support_rebind_headers(arrays, cert)
    return arrays, schema, cert


def _support_rebind_headers(arrays, cert):
    cert['array_headers'] = target_owner._headers(arrays)
    cert['issue_ns_sha256'] = cert['array_headers']['issue_ns']['sha256']
    cert['source_rows_sha256'] = cert['array_headers']['source_rows']['sha256']


def _support_unknown(arrays, rows, columns):
    arrays['regression'][rows, columns] = np.nan
    arrays['regression_mask'][rows, columns] = False
    arrays['regression_available_ns'][rows, columns] = -1


def _support_run(case, **kw):
    arrays, schema, cert = case
    return owner.audit_issue_target_support(arrays, source_schema=schema, source_certificate=cert, **kw)


def test_support_independent_counts_zero_head_batches_and_tail_keep_full_axis():
    arrays, schema, cert = case = _support_fixture()
    _support_unknown(arrays, slice(96, 192), slice(28, 35))
    _support_unknown(arrays, slice(192, None), 7)  # M15 terminal differs from its six path masks.
    _support_rebind_headers(arrays, cert)
    result = _support_run(case); batches = result['canonical_batch_support']
    assert batches['batches'] == 3 and batches['tail_rows'] == 19
    assert [(b['left'], b['right_exclusive'], b['rows']) for b in batches['by_batch']] == [(0, 96, 96), (96, 192, 96), (192, 211, 19)]
    assert batches['unsupported_batch_indices'] == [1, 2]
    assert batches['by_batch'][1]['zero_support_columns'] == list(range(28, 35))
    assert batches['by_batch'][2]['zero_support_columns'] == [7]
    assert batches['zero_support_head_batch_pairs'] == 8
    for j, name in enumerate(schema['regression_names']):
        expected = sum(bool(row[j]) for row in arrays['regression_mask'])
        assert result['per_coordinate'][name]['known_count'] == expected
        assert result['per_coordinate'][name]['unknown_count'] == 211-expected
        assert sum(b['known_counts'][j] for b in batches['by_batch']) == expected
    assert result['per_timeframe']['M15']['path_known_terminal_unknown_count'] == 19
    assert result['per_timeframe']['D1']['known_counts'] == [115]*7
    assert result['all_issue_axis_and_UNKNOWN_preserved'] is True
    assert result['scope']['raw_gap_clock_and_ATR_independently_verified'] is False
    json.dumps(result, allow_nan=False)


def test_support_actual_size_geometry_is_736_batches_and_tail19_without_payload():
    result = _support_run(_support_fixture(70579))
    geometry = result['canonical_batch_support']
    assert geometry['batches'] == 736 and geometry['tail_rows'] == 19
    assert geometry['by_batch'][-1]['left'] == 70560
    assert geometry['by_batch'][-1]['right_exclusive'] == 70579
    assert geometry['all_batches_all35_supported'] is True
    assert all(c['known_count'] == 70579 for c in result['per_coordinate'].values())


def test_support_terminal_path_masks_are_separate_and_coverage_is_independent_control():
    arrays, schema, cert = case = _support_fixture()
    _support_unknown(arrays, slice(0, 3), 0)
    _support_unknown(arrays, slice(4, 9), slice(8, 14))
    _support_rebind_headers(arrays, cert)
    coverage = {tf: {'issue_rows': 211, 'terminal_ATR_usable': 208 if tf == 'M5' else 211,
        'full_path_ATR_usable': 206 if tf == 'M15' else 211} for tf in ('M5', 'M15', 'H1', 'H4', 'D1')}
    result = _support_run(case, declared_coverage=coverage)
    assert result['declared_coverage_control']['status'] == 'MATCHED_DECLARED_COUNTS'
    assert result['per_timeframe']['M5']['path_known_terminal_unknown_count'] == 3
    assert result['per_timeframe']['M15']['terminal_known_path_unknown_count'] == 5
    coverage['D1']['full_path_ATR_usable'] -= 1
    with pytest.raises(RuntimeError, match='SUPPORT_DECLARED_COVERAGE:D1'):
        _support_run(case, declared_coverage=coverage)


def test_support_individual_masks_are_reported_without_inventing_all7_equality():
    arrays, schema, cert = case = _support_fixture(19)
    _support_unknown(arrays, 0, 30)
    _support_rebind_headers(arrays, cert)
    result = _support_run(case)
    assert result['per_timeframe']['D1']['path_mask_disagreement_rows'] == 1
    assert result['per_coordinate']['pre_mfe_mae_lower.D1.UP.ATR']['known_count'] == 18
    assert result['per_coordinate']['pre_mfe_mae_upper.D1.UP.ATR']['known_count'] == 19


@pytest.mark.parametrize('bad', ['wrong_clock', 'immature_equal_cutoff', 'known_nan', 'unknown_value',
    'unknown_available', 'lower_negative', 'upper_negative', 'upper_below_lower', 'dtype',
    'mask_dtype', 'issue_order', 'source_order', 'source_negative', 'shape', 'header', 'issue_hash',
    'schema_layout', 'SCORE', 'extra_array'])
def test_support_rejects_exact_observed_semantic_or_header_defects(bad):
    arrays, schema, cert = case = _support_fixture(19)
    if bad == 'wrong_clock': arrays['regression_available_ns'][0, 14] += target_owner.TICK_NS
    elif bad == 'immature_equal_cutoff': cert['upper_ns'] = int(arrays['regression_available_ns'].max())
    elif bad == 'known_nan': arrays['regression'][0, 2] = np.nan
    elif bad == 'unknown_value':
        _support_unknown(arrays, 0, 2); arrays['regression'][0, 2] = 0.
    elif bad == 'unknown_available':
        _support_unknown(arrays, 0, 2); arrays['regression_available_ns'][0, 2] = 0
    elif bad == 'lower_negative': arrays['regression'][0, 23] = -.1
    elif bad == 'upper_negative': arrays['regression'][0, 27] = -.1
    elif bad == 'upper_below_lower': arrays['regression'][0, 31] = .5
    elif bad == 'dtype': arrays['regression'] = arrays['regression'].astype(np.float32)
    elif bad == 'mask_dtype': arrays['regression_mask'] = arrays['regression_mask'].astype(np.int8)
    elif bad == 'issue_order': arrays['issue_ns'][1] = arrays['issue_ns'][0]
    elif bad == 'source_order': arrays['source_rows'][1] = arrays['source_rows'][0]
    elif bad == 'source_negative': arrays['source_rows'][0] = -1
    elif bad == 'shape': arrays['regression'] = arrays['regression'][:, :7]
    elif bad == 'schema_layout': schema['regression_names'][7] = 'invented_clock'
    elif bad == 'SCORE': cert['population_role'] = 'SCORE'
    elif bad == 'extra_array': arrays['event'] = np.zeros((19, 40), np.bool_)
    if bad not in ('header', 'issue_hash'): _support_rebind_headers(arrays, cert)
    if bad == 'header': cert['array_headers']['regression']['sha256'] = '0'*64
    if bad == 'issue_hash': cert['issue_ns_sha256'] = '0'*64
    with pytest.raises(RuntimeError, match='SUPPORT_'):
        _support_run(case)


def test_support_zero_global_head_is_reported_and_inputs_readonly_no_IO(monkeypatch):
    arrays, schema, cert = case = _support_fixture(19)
    _support_unknown(arrays, slice(None), 28); _support_rebind_headers(arrays, cert)
    before = copy.deepcopy(case)
    for a in arrays.values(): a.flags.writeable = False
    def forbidden(*a, **kw): raise AssertionError('pure support function attempted IO')
    monkeypatch.setattr('builtins.open', forbidden)
    monkeypatch.setattr(np, 'load', forbidden); monkeypatch.setattr(np, 'savez', forbidden)
    result = _support_run(case)
    head = result['per_coordinate']['terminal.D1.ATR']
    assert head['status'] == 'ZERO_SUPPORT' and head['known_count'] == 0 and head['unknown_count'] == 19
    assert head['zero_support_batch_indices'] == [0]
    assert not result['canonical_batch_support']['all_batches_all35_supported']
    assert all(np.array_equal(a, before[0][k], equal_nan=True) for k, a in arrays.items())
    assert schema == before[1] and cert == before[2]
    assert result['contract_sha256'] == target_owner._sha({k: v for k, v in result.items() if k != 'contract_sha256'})



def _clock_ns(value):
    return int(np.datetime64(value, 'ns').astype(np.int64))


def _clock_fixture(issue_text='2021-02-01T12:00', *, absent_starts=(), extra_closes=(), issues=None):
    """Scalar window fixture, no production target/price producer or binary IO."""
    import pandas as pd
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
    tick = target_owner.TICK_NS; cutoff = _clock_ns('2022-01-01')
    issue = np.asarray([_clock_ns(issue_text)] if issues is None else issues, np.int64)
    duration = np.asarray(issue_path_contract()['horizon_minutes'], np.int64)*60_000_000_000
    starts = np.arange(int(issue[0])-tick, min(int(issue[-1]+duration[-1]), cutoff+tick), tick, dtype=np.int64)
    open_starts = starts[~scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True))]
    open_starts = open_starts[~np.isin(open_starts, np.asarray(absent_starts, np.int64))]
    raw = np.unique(np.r_[open_starts+tick, issue, np.asarray(extra_closes, np.int64)])
    n = len(issue); shape = (n, 5)
    a = {'issue_ns': issue, 'source_rows': np.arange(n, dtype=np.int64)+10,
        'reference_available_ns': issue.copy(), 'endpoint_ns': issue[:, None]+duration,
        'scale_known': np.ones(shape, bool)}
    for key in ('path_mature', 'terminal_observed', 'path_observed'): a[key] = np.zeros(shape, bool)
    for key in ('expected_open_bars', 'observed_bars', 'missing_open_bars', 'first_missing_open_ns', 'prefix_observed_until_ns'):
        a[key] = np.full(shape, -1, np.int64)
    for key in ('terminal_censor_reason', 'path_censor_reason'): a[key] = np.zeros(shape, np.int8)
    for i, issued in enumerate(issue):
        for j, endpoint in enumerate(a['endpoint_ns'][i]):
            until = min(int(endpoint), cutoff-tick); mature = endpoint < cutoff
            candidates = np.arange(int(issued), until, tick, dtype=np.int64)
            slots = candidates[~scheduled_weekly_closure_mask(pd.to_datetime(candidates, utc=True))]
            missing = [int(s) for s in slots if s+tick not in raw]
            observed = sum(issued < c <= until for c in raw)
            terminal = mature and endpoint in raw
            path = mature and observed > 0 and not missing
            a['path_mature'][i,j] = mature; a['terminal_observed'][i,j] = terminal; a['path_observed'][i,j] = path
            a['expected_open_bars'][i,j] = len(slots); a['observed_bars'][i,j] = observed; a['missing_open_bars'][i,j] = len(missing)
            a['first_missing_open_ns'][i,j] = missing[0] if missing else -1
            a['prefix_observed_until_ns'][i,j] = missing[0] if missing else until
            a['terminal_censor_reason'][i,j] = 0 if terminal else 1 if not mature else 4
            a['path_censor_reason'][i,j] = 0 if path else 1 if not mature else 2 if missing else 3
    cert = {'schema_version': 'gx1_native_m5_price_path_dataset_v1_population_certificate',
        'fold_id': 'F1', 'population_role': 'FIT', 'M1_used': False, 'TEST_rows': 0,
        'arrays': {'path': '/synthetic/F1_FIT_TARGETS.npz', 'sha256': 'a'*64},
        'rows': n, 'lower_ns': _clock_ns('2021-01-01'), 'upper_ns': cutoff}
    _clock_rebind(a, cert)
    meta = {'entries': len(raw), 'fields': ['issue_ns'], 'first_ns': int(raw[0]), 'last_ns': int(raw[-1]),
        'sealed_TEST_start_ns': _clock_ns('2026-07-01'), 'strictly_preseal_reported_clock': True,
        'wholefield_is_not_2021only': True, 'derived_2026Jan_cutoff_is_not_raw_wholefield_limit': True}
    return a, raw, cert, meta


def _clock_rebind(a, cert):
    cert['array_headers'] = target_owner._headers(a)
    for key in ('issue_ns', 'source_rows'): cert[key+'_sha256'] = cert['array_headers'][key]['sha256']


def _clock_run(case):
    a, raw, cert, meta = case
    return owner.audit_f1_temporal_gap_clock(a, raw, source_certificate=cert, raw_clock_metadata=meta)


def test_clock_regular_windows_exact_replay_and_conditional_scale_support():
    case = _clock_fixture(); a = case[0]
    a['scale_known'][0,4] = False; _clock_rebind(a, case[2])
    r = _clock_run(case)
    assert r['replay_matches_all_stored_temporal_fields'] is True
    assert a['expected_open_bars'].tolist() == [[1,3,12,48,288]]
    assert r['per_timeframe']['D1']['terminal_observed'] == r['per_timeframe']['D1']['path_observed'] == 1
    assert r['per_timeframe']['D1']['terminal_ATR_support_using_saved_scale'] == 0
    assert r['D1_ATR_disjoint_cohorts']['replay']['neither']['rows'] == 1
    assert r['authenticated_not_reconstructed'] == ['issue_ns','source_rows','scale_known']
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize('friday,utc_close', [('2021-01-08',22),('2021-03-12',22),('2021-03-19',21),('2021-11-05',21),('2021-11-12',22)])
def test_clock_DST_Friday17_boundary_uses_endpoint_minus_tick(friday, utc_close):
    before = _clock_fixture(f'{friday}T{utc_close-1:02d}:55')
    r = _clock_run(before)
    assert before[0]['terminal_observed'][0,0] and before[0]['path_observed'][0,0]
    assert r['per_timeframe']['M5']['mature_endpoint_barstart_weekly_excluded'] == 0
    assert r['D1_ATR_disjoint_cohorts']['replay']['path_only']['rows'] == 1
    assert before[0]['observed_bars'][0,4] == before[0]['expected_open_bars'][0,4] == 1
    at_close = _clock_fixture(f'{friday}T{utc_close:02d}:00')
    r = _clock_run(at_close)
    assert not at_close[0]['terminal_observed'][0,0] and not at_close[0]['path_observed'][0,0]
    assert at_close[0]['expected_open_bars'][0,0] == 0 and at_close[0]['path_censor_reason'][0,0] == 3
    assert r['per_timeframe']['M5']['mature_endpoint_barstart_weekly_excluded'] == 1
    assert r['replay_matches_all_stored_temporal_fields']


@pytest.mark.parametrize('sunday,utc_open', [('2021-01-10',23),('2021-03-14',22),('2021-11-07',23)])
def test_clock_DST_Sunday18_reopening_bar_first_close_is_plus5minutes(sunday,utc_open):
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
    import pandas as pd
    endpoint = _clock_ns(f'{sunday}T{utc_open:02d}:00'); tick = target_owner.TICK_NS
    # A close exactly at Sunday18 belongs to the excluded17:55 bar.
    assert scheduled_weekly_closure_mask(pd.to_datetime([endpoint-tick,endpoint],utc=True)).tolist() == [True,False]
    case = _clock_fixture(f'{sunday}T{utc_open:02d}:05'); r = _clock_run(case)
    assert r['replay_matches_all_stored_temporal_fields']
    assert case[0]['observed_bars'][0,0] == case[0]['expected_open_bars'][0,0] == 1
    assert case[0]['terminal_observed'][0,0] and r['per_timeframe']['M5']['mature_endpoint_barstart_weekly_excluded'] == 0


def test_clock_interior_gap_preserves_exact_terminal_and_unknown_path_phase():
    missing = _clock_ns('2021-02-01T12:10'); case = _clock_fixture(absent_starts=[missing]); a = case[0]
    r = _clock_run(case)
    assert r['replay_matches_all_stored_temporal_fields']
    assert a['expected_open_bars'][0,1] == 3 and a['observed_bars'][0,1] == 2 and a['missing_open_bars'][0,1] == 1
    assert not a['terminal_observed'][0,1] and a['terminal_censor_reason'][0,1] == 4
    assert a['terminal_observed'][0,2] and not a['path_observed'][0,2]
    assert a['first_missing_open_ns'][0,4] == a['prefix_observed_until_ns'][0,4] == missing
    assert r['D1_ATR_disjoint_cohorts']['replay']['terminal_only']['rows'] == 1
    assert r['F1_expected_clock']['unexpected_missing_NY']['weekday_minute_counts'] == {'0:0430':1}
    assert r['D1_ATR_disjoint_cohorts']['replay']['terminal_only']['first_gap_NY']['weekday_minute_counts'] == {'0:0430':1}
    assert r['scope']['calendar_or_censor_repair'] is False


def test_clock_cutoff_equality_immaturity_truncates_all_queries_and_keeps_endpoints():
    cutoff = _clock_ns('2022-01-01'); tick = target_owner.TICK_NS
    case = _clock_fixture('2021-12-31T23:50', extra_closes=[cutoff,cutoff+tick,_clock_ns('2026-06-30T23:55')])
    a = case[0]; r = _clock_run(case)
    assert a['endpoint_ns'][0,1] > cutoff and not a['path_mature'][0,1]
    assert a['observed_bars'][0,1] == 0  # Friday22UTC weekly closure already began.
    assert np.all(a['prefix_observed_until_ns'] <= cutoff-tick)
    assert r['logical_query']['maximum_observation_queried_ns'] < cutoff
    assert r['raw_global_range_validated']['last_ns'] == _clock_ns('2026-06-30T23:55')
    assert r['all_clock_queries_before_F1_cutoff'] and r['replay_matches_all_stored_temporal_fields']
    # The source issue was injected for this synthetic closed period; count residuals are reported.
    exact = _clock_fixture('2021-12-31T23:55', extra_closes=[cutoff-tick,cutoff])
    r = _clock_run(exact)
    assert exact[0]['endpoint_ns'][0,0] == cutoff and not exact[0]['path_mature'][0,0]
    assert exact[0]['terminal_censor_reason'][0,0] == exact[0]['path_censor_reason'][0,0] == 1
    assert r['replay_matches_all_stored_temporal_fields']


def test_clock_unexpected_observed_closed_slot_is_counted_not_subtracted_or_silently_repaired():
    case = _clock_fixture('2021-01-08T22:00', extra_closes=[_clock_ns('2021-01-08T22:05')])
    r = _clock_run(case); m5 = r['per_timeframe']['M5']
    assert m5['expected_open_bars_sum'] == 0 and m5['unexpected_missing_open_bars_sum'] == 0
    assert m5['observed_bars_sum'] == 1 and m5['source_clock_count_identity_mismatch_cells'] == 1
    assert r['F1_expected_clock']['observed_weekly_excluded_barstarts'] == 1
    assert r['replay_matches_all_stored_temporal_fields']


@pytest.mark.parametrize('field', ['endpoint_ns','path_mature','terminal_observed','path_observed',
    'reference_available_ns','terminal_censor_reason','path_censor_reason','expected_open_bars',
    'observed_bars','missing_open_bars','first_missing_open_ns','prefix_observed_until_ns'])
def test_clock_authenticated_temporal_defects_are_findings_with_signed_residuals(field):
    case = _clock_fixture(); a = case[0]; index = 0 if a[field].ndim == 1 else (0,0)
    a[field][index] = not a[field][index] if a[field].dtype == np.bool_ else a[field][index]+1
    _clock_rebind(a, case[2]); r = _clock_run(case)
    assert not r['replay_matches_all_stored_temporal_fields'] and r['field_replay'][field]['mismatch_cells'] == 1
    assert r['field_replay'][field]['maximum_absolute_residual'] == 1
    assert r['rows'] == 1 and r['all_issue_axis_preserved'] and not r['targets_or_masks_modified']


@pytest.mark.parametrize('bad', ['header','axis','dtype','extra','SCORE','cutoff','raw_dtype','raw_order','raw_range','TEST','sentinel_shape'])
def test_clock_wrong_input_contract_fails_closed(bad):
    case = _clock_fixture(); a,raw,cert,meta=case
    if bad=='header':cert['array_headers']['endpoint_ns']['sha256']='0'*64
    elif bad=='axis':a['issue_ns'][0] += 1;_clock_rebind(a,cert)
    elif bad=='dtype':a['path_mature']=a['path_mature'].astype(np.int8);_clock_rebind(a,cert)
    elif bad=='extra':a['price']=np.ones(1)
    elif bad=='SCORE':cert['population_role']='SCORE'
    elif bad=='cutoff':cert['upper_ns']-=target_owner.TICK_NS
    elif bad=='raw_dtype':raw=raw.astype(np.float64)
    elif bad=='raw_order':raw[1]=raw[0]
    elif bad=='raw_range':meta['last_ns']-=target_owner.TICK_NS
    elif bad=='TEST':raw[-1]=meta['sealed_TEST_start_ns'];meta['last_ns']=int(raw[-1])
    elif bad=='sentinel_shape':a['first_missing_open_ns']=a['first_missing_open_ns'][:,:4];_clock_rebind(a,cert)
    with pytest.raises(RuntimeError,match='CLOCK_'):_clock_run((a,raw,cert,meta))


def test_clock_readonly_deterministic_sealed_and_no_payload_IO(monkeypatch):
    case = _clock_fixture(absent_starts=[_clock_ns('2021-02-01T12:10')]); before=copy.deepcopy(case)
    # Import the declared owner before IO guards; the audit itself is pure.
    from gx1.contracts import xau_tape_provenance_v1
    for a in case[0].values():a.flags.writeable=False
    case[1].flags.writeable=False
    def forbidden(*a,**kw):raise AssertionError('temporal audit attempted IO')
    monkeypatch.setattr('builtins.open',forbidden);monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(np,'savez',forbidden)
    r=_clock_run(case)
    assert r==_clock_run(case) and r['contract_sha256']==target_owner._sha({k:v for k,v in r.items() if k!='contract_sha256'})
    assert all(np.array_equal(a,before[0][k]) for k,a in case[0].items()) and np.array_equal(case[1],before[1])
    assert case[2:]==before[2:]
    assert r['raw_issue_ns_header']==target_owner._headers({'issue_ns':case[1]})['issue_ns']



def test_clock_saved_gap_mismatch_uses_saved_phase_and_replay_retains_observed_phase():
    case = _clock_fixture(absent_starts=[_clock_ns('2021-02-01T12:10')]); a=case[0]
    a['first_missing_open_ns'][0,4] = _clock_ns('2021-02-01T13:10')
    _clock_rebind(a,case[2]); r=_clock_run(case)
    cohorts=r['D1_ATR_disjoint_cohorts']
    assert r['field_replay']['first_missing_open_ns']['mismatch_cells']==1
    assert cohorts['saved']['terminal_only']['first_gap_NY']['weekday_minute_counts']=={'0:0490':1}
    assert cohorts['replay']['terminal_only']['first_gap_NY']['weekday_minute_counts']=={'0:0430':1}
    a['first_missing_open_ns'][0,4]=-1;_clock_rebind(a,case[2]);r=_clock_run(case)
    assert r['D1_ATR_disjoint_cohorts']['saved']['terminal_only']['first_gap_unknown_rows']==1
    assert r['D1_ATR_disjoint_cohorts']['replay']['terminal_only']['first_gap_known_rows']==1


def test_clock_observed_weekly_closed_slots_after_replay_grid_are_outside_summary_scope():
    # The issue-relative grid ends Saturday17NY; a later synthetic Sunday closed
    # observation remains in the authenticated rawclock without entering this count.
    case=_clock_fixture('2021-01-08T22:00',extra_closes=[_clock_ns('2021-01-08T22:05'),_clock_ns('2021-01-10T12:00')])
    r=_clock_run(case)
    assert r['F1_expected_clock']['observed_weekly_excluded_barstarts']==1
    assert r['raw_global_range_validated']['last_ns']==_clock_ns('2021-01-10T12:00')
    assert r['per_timeframe']['M5']['source_clock_count_identity_mismatch_cells']==1
    assert r['replay_matches_all_stored_temporal_fields']



def _convex_fixture():
    p,t,s,_,_=_fixture(take=slice(0,4),year=2021)
    n=len(t['issue_ns']);h=target_owner._headers(t)
    c=target_owner._seal({'schema_version':target_owner.SCHEMA+'_target_certificate','population_role':'FIT','fold_id':'F1',
        'target_names':list(target_owner.TARGET_NAMES),'rows':n,'target_storage_dtype':'<f8',
        'lower_ns':_clock_ns('2021-01-01'),'upper_ns':_clock_ns('2022-01-01'),'fit_cutoff_ns':_clock_ns('2022-01-01'),
        'target_statistics_fits':0,'model_constructions':0,'NN_forwards':0,'TEST_rows':0,
        'input_normalization_refit':False,'state_targets_changed':False,'array_headers':h,
        'known_counts':t['target_mask'].sum(axis=0).tolist(),'unknown_counts':(~t['target_mask']).sum(axis=0).tolist(),
        'issue_ns_sha256':h['issue_ns']['sha256'],'source_rows_sha256':h['source_rows']['sha256'],'task_contract_sha256':'c'*64})
    s.update({'target_certificate_sha256':c['contract_sha256'],'task_contract_sha256':c['task_contract_sha256'],
        'target_array_headers':h,'rows':n,'known_counts':c['known_counts'],'unknown_counts':c['unknown_counts'],
        'issue_ns_sha256':c['issue_ns_sha256'],'source_rows_sha256':c['source_rows_sha256'],
        'epsilon_used':False,'clipping_used':False,'model_constructions':0,'NN_forwards':0,'TEST_rows':0})
    s=target_owner._seal({k:v for k,v in s.items() if k!='contract_sha256'})
    meta={'population':'FIT','rows':n,'prediction':{'arrays':{'path':'/synthetic/FIT_PASS002.npz','sha256':'d'*64},'array_headers':target_owner._headers(p)}}
    metrics={'schema_version':old_metrics.SCHEMA,'input_array_headers':{'prediction':target_owner._headers(p),'targets':h},
        'fit_statistics_contract_sha256':s['contract_sha256'],'FIT_cutoff_ns':_clock_ns('2022-01-01'),'target_names':list(target_owner.TARGET_NAMES)}
    meta['metrics']=target_owner._seal(metrics)
    return t,p,c,meta,s


def _convex_rebind(case):
    t,p,c,m,s=case;h=target_owner._headers(t)
    c.update(array_headers=h,known_counts=t['target_mask'].sum(axis=0).tolist(),unknown_counts=(~t['target_mask']).sum(axis=0).tolist(),
        issue_ns_sha256=h['issue_ns']['sha256'],source_rows_sha256=h['source_rows']['sha256'])
    c.update(target_owner._seal({k:v for k,v in c.items() if k!='contract_sha256'}))
    s.update(target_certificate_sha256=c['contract_sha256'],target_array_headers=h,known_counts=c['known_counts'],unknown_counts=c['unknown_counts'],
        issue_ns_sha256=c['issue_ns_sha256'],source_rows_sha256=c['source_rows_sha256'])
    s.update(target_owner._seal({k:v for k,v in s.items() if k!='contract_sha256'}))
    m['prediction']['array_headers']=target_owner._headers(p)
    mm=m['metrics'];mm.update(input_array_headers={'prediction':target_owner._headers(p),'targets':h},fit_statistics_contract_sha256=s['contract_sha256'])
    m['metrics']=target_owner._seal({k:v for k,v in mm.items() if k!='contract_sha256'})


def _convex_run(case):
    t,p,c,m,s=case
    return owner.audit_m5_fit_convex_mean_coherence(t,p,target_certificate=c,prediction_metadata=m,fit_statistics=s)


def test_convex_single_active_halfspace_has_analytic_weighted_projection_and_KKT():
    _,matrix=owner._convex_mean_matrix();rms=np.asarray([1.,2.,1.,3.,4.,1.,5.])
    p=np.asarray([[0.,2.,.5,.8,1.,.5,2.25]],np.float64)
    # Only upperUP >= DOWN_MFE is violated; exact weighted plane solution.
    expected=p.copy();delta=1.-.8
    expected[0,3]+=delta*rms[3]**2/(rms[3]**2+rms[4]**2)
    expected[0,4]-=delta*rms[4]**2/(rms[3]**2+rms[4]**2)
    projected,c=owner._convex_mean_project(p,rms,matrix)
    assert np.allclose(projected,expected,rtol=0,atol=1e-13)
    assert c['status']=='CONVERGED_KKT' and c['numerically_qualified'] and c['completed_sweeps']==1
    assert c['stationarity_relative_max']<1e-14 and c['primal_dual_gap_relative_max']<1e-14
    assert c['dual_multiplier_min']==0 and c['dual_multiplier_max']>0


def test_convex_feasible_expectation_not_realized_nonlinear_geometry_is_unchanged():
    _,matrix=owner._convex_mean_matrix()
    p=np.asarray([[0.,2.,.5,1.25,1.,.5,2.25]],np.float64)
    assert p[0,3]!=max(p[0,4],0) and p[0,2]*p[0,5]>0
    out,c=owner._convex_mean_project(p,np.ones(7),matrix)
    assert np.array_equal(out,p) and c['completed_sweeps']==0 and c['numerically_qualified']
    assert c['primal_objective_sum']==c['dual_objective_sum']==0


def test_convex_multiple_active_planes_zero_origin_has_constructed_dual_KKT_solution():
    _,matrix=owner._convex_mean_matrix();rms=np.asarray([.738,.711,.0428,.742,.743,.0418,.711])
    normals=matrix*rms;normals/=np.linalg.norm(normals,axis=1)[:,None]
    # Any nonnegative dual at z*=0 constructs an independent known optimum.
    lam=np.arange(1.,14.)/13;p=(-(lam@normals)*rms)[None,:]
    projected,c=owner._convex_mean_project(p,rms,matrix)
    assert c['numerically_qualified'],c
    assert np.linalg.norm(projected/rms)<1e-5
    assert all(c[k]<=c['relative_tolerance'] for k in ('primal_deficit_relative_max','dual_negative_relative_max',
        'stationarity_relative_max','complementarity_relative_max','primal_dual_gap_relative_max'))


def test_convex_coherent_truth_weighted_projection_bound_and_idempotence():
    _,matrix=owner._convex_mean_matrix();rms=np.asarray([.738,.711,.0428,.742,.743,.0418,.711])
    p=np.asarray([[5.,.1,-2.,-.8,1.,-.5,.25],[-5.,-2.,.5,4.,3.,2.,-.5]],np.float64)
    truth=np.asarray([[0.,2.,.5,1.25,1.,.5,2.25]],np.float64)
    out,c=owner._convex_mean_project(p,rms,matrix);again,c2=owner._convex_mean_project(out,rms,matrix)
    assert c['numerically_qualified'] and c2['numerically_qualified']
    original_error=np.sum(((p-truth)/rms)**2,axis=1);new_error=np.sum(((out-truth)/rms)**2,axis=1)
    movement=np.sum(((out-p)/rms)**2,axis=1)
    assert np.all(new_error<=original_error-movement+1e-5)
    assert np.max(np.abs((again-out)/rms))<1e-5


def test_convex_capped_nonconvergence_is_explicit_and_scoring_is_blocked(monkeypatch):
    case=_convex_fixture();case[1][old_metrics.MEAN_KEY][:]=[5.,.1,-2.,-.8,1.,-.5,.25];_convex_rebind(case)
    monkeypatch.setattr(owner,'CONVEX_MEAN_MAX_SWEEPS',1)
    r=_convex_run(case)
    assert not r['projection_certificate']['numerically_qualified']
    assert r['projection_certificate']['status']=='NUMERIC_NOT_QUALIFIED' and r['projection_certificate']['unconverged_rows']>0
    assert r['scores'] is None and r['scores_status']=='BLOCKED_NUMERIC_NOT_QUALIFIED'


def test_convex_scores_original_projected_constant_same_cohort_and_sign_closures():
    case=_convex_fixture();p=case[1][old_metrics.MEAN_KEY];p[:,3]=p[:,4]-.3;_convex_rebind(case)
    r=_convex_run(case);assert r['projection_certificate']['numerically_qualified']
    assert len(r['constraint_names'])==13 and len(r['constraint_violations'])==3
    for j,name in enumerate(target_owner.TARGET_NAMES):
        c=r['scores']['coordinates'][name]
        assert c['same_cohort_count']==4 and c['known_count']+c['unknown_count']==4
        assert c['original']['MSE']==pytest.approx(np.mean((p[:,j].astype(np.float64)-case[0]['target_atr'][:,j])**2))
    for name,c in r['scores']['contrasts'].items():
        for ref,x in c['references'].items():assert sum(x['forecast_sign_counts'].values())==sum(x['truth_sign_counts'].values())==x['count']==c['same_cohort_count']
    assert r['scores']['original_mean7_normalized_MSE']['projected']<r['scores']['original_mean7_normalized_MSE']['original']
    assert r['nonlinear_realized_identities_forced'] is False and r['constraints_are_necessary_not_complete_convex_hull']


def test_convex_UNKNOWN_targets_do_not_change_projection_and_partial_invalid_rows_retained():
    case=_convex_fixture();case[1][old_metrics.MEAN_KEY][:]=[0.,2.,.5,.8,1.,.5,2.25];_convex_rebind(case)
    a=_convex_run(case);_unknown(case[0],0,slice(None));_convex_rebind(case);b=_convex_run(case)
    assert a['movement']['projected_prediction_sha256']==b['movement']['projected_prediction_sha256']
    assert b['rows']==4 and b['movement']['projectable_rows']==4 and b['all_issue_axis_and_UNKNOWN_preserved']
    for c in b['scores']['coordinates'].values():assert c['same_cohort_count']==3 and c['unknown_count']==1
    case[1][old_metrics.VALID_KEY][1,0]=False;case[1][old_metrics.MEAN_KEY][1,0]=np.nan;_convex_rebind(case);r=_convex_run(case)
    assert r['movement']['projectable_rows']==3 and r['movement']['nonprojectable_rows']==1 and r['rows']==4
    assert r['scores']['coordinates'][target_owner.TARGET_NAMES[0]]['same_cohort_count']==2
    assert r['scores']['coordinates'][target_owner.TARGET_NAMES[1]]['same_cohort_count']==3


@pytest.mark.parametrize('bad',['target_header','prediction_header','statistics_binding','target_seal','prediction_metrics_seal',
    'axis','dtype','known_nan','unknown_available','extra_prediction','SCORE','statistics_rms','statistics_refit'])
def test_convex_input_guards_reject_unauthenticated_or_misaligned_inputs(bad):
    case=_convex_fixture();t,p,c,m,s=case
    if bad=='target_header':c['array_headers']['target_atr']['sha256']='0'*64;c.update(target_owner._seal({k:v for k,v in c.items() if k!='contract_sha256'}))
    elif bad=='prediction_header':m['prediction']['array_headers'][old_metrics.MEAN_KEY]['sha256']='0'*64
    elif bad=='statistics_binding':s['target_certificate_sha256']='0'*64;s.update(target_owner._seal({k:v for k,v in s.items() if k!='contract_sha256'}))
    elif bad=='target_seal':c['rows']+=1
    elif bad=='prediction_metrics_seal':m['metrics']['FIT_cutoff_ns']-=target_owner.TICK_NS
    elif bad=='axis':p['source_rows'][0]+=1;_convex_rebind(case)
    elif bad=='dtype':p[old_metrics.MEAN_KEY]=p[old_metrics.MEAN_KEY].astype(np.float64);_convex_rebind(case)
    elif bad=='known_nan':t['target_atr'][0,0]=np.nan;_convex_rebind(case)
    elif bad=='unknown_available':_unknown(t,0,slice(None));t['target_available_ns'][0,0]=0;_convex_rebind(case)
    elif bad=='extra_prediction':p['unexpected']=np.ones(1)
    elif bad=='SCORE':m['population']='SCORE'
    elif bad=='statistics_rms':s['fit_rms_atr_float64'][0]=0.;s.update(target_owner._seal({k:v for k,v in s.items() if k!='contract_sha256'}))
    elif bad=='statistics_refit':s['SCORE_statistics']=True;s.update(target_owner._seal({k:v for k,v in s.items() if k!='contract_sha256'}))
    with pytest.raises((RuntimeError,ValueError)):_convex_run(case)


def test_convex_readonly_pure_deterministic_no_arrays_returned(monkeypatch):
    case=_convex_fixture();case[1][old_metrics.MEAN_KEY][:]=[0.,2.,.5,.8,1.,.5,2.25];_convex_rebind(case);before=copy.deepcopy(case)
    for arrays in case[:2]:
        for a in arrays.values():a.flags.writeable=False
    def forbidden(*a,**kw):raise AssertionError('convex audit attempted IO')
    monkeypatch.setattr('builtins.open',forbidden);monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(np,'savez',forbidden)
    a=_convex_run(case);assert a==_convex_run(case)
    assert all(np.array_equal(a,before[i][k],equal_nan=True) for i in range(2) for k,a in case[i].items())
    assert a['contract_sha256']==target_owner._sha({k:v for k,v in a.items() if k!='contract_sha256'})
    def no_arrays(value):
        assert not isinstance(value,np.ndarray)
        if isinstance(value,dict):
            for x in value.values():no_arrays(x)
        elif isinstance(value,list):
            for x in value:no_arrays(x)
    no_arrays(a);json.dumps(a,allow_nan=False)
