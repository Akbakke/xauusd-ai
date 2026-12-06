"""Small synthetic paired-calendar/2023 reporting tests; no private IO or model."""
import copy

import numpy as np
import pytest

from gx1.audit import native_m5_low_adverse_frozen_metrics_v1 as owner
from gx1.audit import native_m5_direction_price_path_diagnosis_metrics_v1 as legacy


def _design():
    return {'reference': {'path': '/synthetic/2023_DESIGN.json', 'sha256': 'a'*64},
        'value': {'schema_version': 'gx1_m5_frozen_2023_design_v1',
            'uncertainty': copy.deepcopy(owner.UNCERTAINTY),
            'expected_months': list(owner.MONTHS), 'descriptive_quantiles': [0., .5, .9, .95, .99, 1.],
            'full_axis_and_true_UNKNOWN_retained': True},
        'descriptive_quantiles': [0., .5, .9, .95, .99, 1.]}


def _paired(*, weeks=9, zero_last=False):
    start = int(np.datetime64('2023-01-02', 'ns').astype(np.int64))
    issue = np.asarray([start+w*7*owner.DAY_NS+j*300_000_000_000 for w in range(weeks) for j in range(2)], np.int64)
    y = np.tile(np.asarray([[1.75, 2., 0., 1., 1., .25, 2.],
        [-1.75, .5, .5, 2., 2., 0., .5]], np.float64), (weeks, 1))
    known = np.ones(y.shape, bool); pareto = np.tile(np.asarray([1, -1], np.int8), weeks)
    terminal = -pareto.copy()
    if zero_last: pareto[-2:] = 0
    return issue, y, known, terminal, pareto


def _run(case):
    return owner.paired_outcome_uncertainty(*case)


def test_exact_2023_calendar_and_old_numeric_owners():
    assert owner._calendar(list(owner.MONTHS)) == (owner.LOWER_NS, owner.UPPER_NS)
    for months in ([f'2022-{m:02d}' for m in range(1,13)], owner.MONTHS[:-1], list(reversed(owner.MONTHS))):
        with pytest.raises(RuntimeError, match='EXACT_2023'): owner._calendar(months)
    assert owner._pairs is legacy._pairs and owner._algebra is legacy._algebra
    assert owner._relation is legacy._relation and owner._bridge_cross_cell is legacy._bridge_cross_cell


@pytest.mark.parametrize('key,value', [('replicates', 2000), ('per_interval_alpha', .05/6),
    ('day_seed', 1), ('week_seed', 2), ('minimum_blocks', 2),
    ('shared_weights_across_six_contrasts', False), ('undefined_primary_draws_qualify', True)])
def test_method_tampering_rejected(key, value):
    design = _design(); design['value']['uncertainty'][key] = value
    with pytest.raises(RuntimeError, match='LOCKED_METHOD'): owner._design(design)


def test_real_shared_owner_draws_qualify_all_six_paired_outcomes_and_preserve_global_rng():
    np.random.seed(79); before = np.random.get_state()
    report = _run(_paired()); after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert report['primary_status'] == 'COMPLETE_QUALIFIED' and report['technical_complete'] is True
    assert report['primary_interval_count'] == 12 and report['known_common_rows'] == 18
    assert report['point_differences']['MFE_P_minus_T'] == 1.25
    assert report['point_differences']['upperMAE_P_minus_T'] == -1.25
    for scheme, seed in [('UTC_DAY',20261027),('UTC_WEEK_MONDAY',20261028)]:
        record = report['schemes'][scheme]
        expected = owner.bootstrap_owner.block_weights(9, seed=seed, np=np, replicates=10000)
        assert record['weights_sha256'] == owner.target_owner._array_sha(expected)
        assert len(record['intervals']) == 6 and all(v['supported'] for v in record['intervals'].values())
        assert all(v['interval']['per_interval_alpha'] == .05/12 for v in record['intervals'].values())


def test_ratio_of_shared_block_sums_matches_literal_duplicated_rows_not_block_means(monkeypatch):
    case = list(_paired(zero_last=True)); case[2][1, :] = False; case[1][1, :] = np.nan
    calls = []
    def fixed(k, *, seed, np, replicates):
        calls.append((k,seed,replicates)); weights = np.zeros((replicates,k),np.int64)
        weights[0::2,0] = k; weights[1::2,0] = k-1; weights[1::2,1] = 1
        return weights
    monkeypatch.setattr(owner.bootstrap_owner, 'block_weights', fixed)
    report = _run(case)
    assert calls == [(9,20261027,10000),(9,20261028,10000)]
    issue,y,known,t,p = case; common = np.isin(t,(-1,1)) & np.isin(p,(-1,1)); use = common & known[:,1]
    for scheme in report['schemes'].values():
        weights = fixed(9,seed=0,np=np,replicates=10000)
        block_ids = np.repeat(np.arange(9),2)[use]
        for name, result in scheme['intervals'].items():
            field, ref = name.split('_P_minus_'); up,down = (1,4) if field=='MFE' else (3,6)
            chosen = np.where(p[use]==1,y[use,up],y[use,down])
            baseline = np.where(t[use]==1,y[use,up],y[use,down]) if ref=='T' else y[use,up if ref=='LONG' else down]
            values = chosen-baseline
            literal = np.asarray([np.repeat(values,weights[i,block_ids]).mean() for i in (0,1)])
            expected = np.quantile(np.tile(literal,5000), [.05/24,1-.05/24], method='linear')
            assert [result['interval']['low'],result['interval']['high']] == pytest.approx(expected)
        assert scheme['zero_known_common_blocks'] == 1
    assert report['unknown_common_rows'] == 1 and report['common_directional_rows'] == 16


def test_full_issue_calendar_keeps_zero_common_blocks_and_undefined_draws_are_complete_unknown(monkeypatch):
    calls=[]
    def only_zero(k, *, seed, np, replicates):
        calls.append(seed); weights=np.zeros((replicates,k),np.int64);weights[:,-1]=k;return weights
    monkeypatch.setattr(owner.bootstrap_owner,'block_weights',only_zero)
    report=_run(_paired(zero_last=True))
    assert calls==[20261027,20261028]
    assert report['technical_complete'] is True and report['primary_status']=='COMPLETE_NOT_QUALIFIED'
    assert report['statistical_status']=='UNKNOWN' and report['no_reseed_or_replacement_draws'] is True
    for record in report['schemes'].values():
        assert record['blocks']==9 and record['zero_known_common_blocks']==1
        assert all(v['interval']['undefined_replicates']==10000 and v['interval']['low'] is None for v in record['intervals'].values())


def test_too_few_full_calendar_blocks_has_no_fallback_draws(monkeypatch):
    def forbidden(*args,**kwargs): raise AssertionError('must not resample insufficient calendar')
    monkeypatch.setattr(owner.bootstrap_owner,'block_weights',forbidden)
    report=_run(_paired(weeks=2))
    assert report['technical_complete'] and not report['supported'] and report['statistical_status']=='UNKNOWN'
    assert all(v['status']=='UNKNOWN_INSUFFICIENT_BLOCKS' for v in report['schemes'].values())


def test_identical_mapping_zero_difference_is_scientific_negative_not_exception():
    case=list(_paired());case[3]=case[4].copy();r=_run(case)
    assert r['point_differences']['MFE_P_minus_T']==0
    assert r['point_differences']['upperMAE_P_minus_T']==0
    assert r['technical_complete'] and r['primary_status']=='COMPLETE_NOT_QUALIFIED'
    assert r['statistical_status']=='NOT_SUPPORTED'


def test_empty_common_support_is_unknown_not_imputed_outcomes():
    case=list(_paired());case[4][:]=0;r=_run(case)
    assert r['common_directional_rows']==r['known_common_rows']==0
    assert all(v is None for v in r['point_differences'].values())
    assert r['primary_status']=='COMPLETE_NOT_QUALIFIED' and r['statistical_status']=='UNKNOWN'


def test_signed_MFE_is_not_clipped_and_T_zero_is_noncomparable():
    case=list(_paired());case[1][:]=[-2.75,-1.,2.,3.,3.,0.,0.];case[4][:]=1;case[3][:]=-1
    case[3][0]=0;r=_run(case)
    assert r['known_common_rows']==17 and r['point_differences']['MFE_P_minus_SHORT']==-4.
    assert r['point_differences']['upperMAE_P_minus_SHORT']==3.
    assert r['primary_status']=='COMPLETE_NOT_QUALIFIED'


def test_choices_use_only_literal_T_Q_A_signs_and_distinguish_missing_forecasts():
    p=np.zeros((6,7),np.float64);valid=np.ones(p.shape,bool)
    p[:,0]=[1,-1,0,1,-1,1];p[:,1]=[2,1,2,1,2,2];p[:,4]=[1,2,1,1,1,1]
    p[:,3]=[1,2,2,1,1,1];p[:,6]=[2,1,1,1,2,2];valid[4,1]=False;valid[5,0]=False
    t,choice=owner._choices(p,valid)
    assert t.tolist()==[1,-1,0,1,-1,2]
    assert choice.tolist()==[1,-1,0,0,2,1]


def test_true_closure_failure_is_technical_but_statistical_negative_not_treated_as_closure():
    owner._require_closures({'primary_status':'COMPLETE_NOT_QUALIFIED','nested':{'within_bound':None}})
    with pytest.raises(RuntimeError,match='NUMERIC_CLOSURE_FAILURE'):
        owner._require_closures({'nested':[{'within_bound':False}]})


def test_2023_orchestration_preserves_both_legacy_numeric_panel_bodies():
    import ast
    from pathlib import Path
    old = ast.parse(Path(legacy.__file__).read_text()); new = ast.parse(Path(owner.__file__).read_text())
    for outer_name, own_name in [('diagnose','_diagnostic_panel'),('same_cohort_bridge','_bridge_panel')]:
        parent=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==outer_name)
        expected=next(n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name=='panel')
        actual=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==own_name)
        assert [ast.dump(n,include_attributes=False) for n in actual.body]==[ast.dump(n,include_attributes=False) for n in expected.body]


@pytest.mark.parametrize('bad', ['wrong_year','duplicate_issue','path_mask_mismatch','invalid_choice'])
def test_paired_calendar_and_known_path_domain_fail_closed(bad):
    case=list(_paired())
    if bad=='wrong_year': case[0][:]=case[0]-366*owner.DAY_NS
    elif bad=='duplicate_issue': case[0][1]=case[0][0]
    elif bad=='path_mask_mismatch': case[2][0,6]=False
    else: case[4][0]=3
    with pytest.raises(RuntimeError,match='PAIRED_AXES'): _run(case)


def _score_case():
    from tests.test_native_m5_low_adverse_frozen_eval_contract_v1 import synthetic_case
    case=synthetic_case(n=24,unknown=False)
    target=case['targets']
    prediction={'issue_ns':target['issue_ns'].copy(),'source_rows':target['source_rows'].copy(),
        owner.original.MEAN_KEY:target['target_atr'].astype(np.float32),
        owner.original.VALID_KEY:np.ones(target['target_atr'].shape,bool)}
    return prediction,target,case['fit_statistics'],case['native_state'],case['task_contract'],case['target_certificate']


def _score(case):
    p,t,stats,state,task,cert=case
    return owner.score(p,t,stats,native_state=state,native_source_rows=t['source_rows'],
        expected_months=list(owner.MONTHS),design=_design(),task_contract=task,target_certificate=cert)


def test_public_score_validates_new_cert_with_original_F1_stats_and_reports_all12months(monkeypatch):
    case=_score_case();case[0][owner.original.MEAN_KEY][:,0]*=-1
    def forbidden(*args,**kwargs):raise AssertionError('legacyyearwrapper must not run')
    monkeypatch.setattr(owner.original,'_months',forbidden)
    monkeypatch.setattr(legacy,'diagnose',forbidden);monkeypatch.setattr(legacy,'same_cohort_bridge',forbidden)
    r=_score(case)
    assert r['technical_complete'] and r['primary_status']=='COMPLETE_QUALIFIED'
    assert r['expected_months']==r['observed_months']==list(owner.MONTHS)
    assert r['FIT_cutoff_ns']==int(np.datetime64('2022-01-01','ns').astype(np.int64))
    assert r['fit_statistics_contract_sha256']==case[2]['contract_sha256']
    assert r['evaluation_certificate_sha256']==case[5]['contract_sha256']
    assert r['pooled']['same_cohort_bridge']['common_resolved_both_directional']['rows']==24
    assert r['pooled']['algebra_and_mean_domain']['target_identity_beyond_rounding_count']==0
    assert r['pooled']['algebra_and_mean_domain']['conditional_mean_inequalities']['terminal_below_high']['beyond_operand_rounding_count']>0
    for name,cell in r['pooled']['original_heads']['coordinates'].items():
        assert sum(m['original_heads']['coordinates'][name]['count'] for m in r['per_UTC_month'].values())==cell['count']
        for ref in owner.original.REFERENCES:
            assert sum(m['original_heads']['coordinates'][name][ref]['SSE'] for m in r['per_UTC_month'].values())==pytest.approx(cell[ref]['SSE'])
    assert all(v['within_bound'] for v in r['paired_uncertainty']['same_cohort_point_closures'].values())
    assert r['scope']['fits']==r['scope']['NN_forwards']==r['scope']['TEST_rows']==0


def test_public_score_wrong_certificate_axes_and_future_year_fail_before_readout():
    case=list(_score_case());bad=copy.deepcopy(case[5]);bad['lower_ns']=int(np.datetime64('2022-01-01','ns').astype(np.int64));case[5]=owner.target_owner._seal({k:v for k,v in bad.items() if k!='contract_sha256'})
    with pytest.raises(RuntimeError,match='FROZEN_SCORE_CERTIFICATE'): _score(case)
    case=list(_score_case());case[0]['source_rows'][0]+=1
    with pytest.raises(RuntimeError,match='PREDICTION_AXES'): _score(case)
    case=list(_score_case());case[0][owner.original.MEAN_KEY][0,0]=np.nan
    with pytest.raises(RuntimeError,match='PREDICTION_AXES'): _score(case)
