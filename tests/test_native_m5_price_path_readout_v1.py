"""Synthetic mechanism tests; no genuine payloads, model fits or launch."""
import copy
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_m5_price_path_readout_v1 as r


def ref(name='source'):
    return {'path': '/tmp/' + name + '.json', 'sha256': 'a' * 64}


def clock(n=3):
    return int(np.datetime64('2024-01-01', 'ns').astype(np.int64)) + np.arange(n, dtype=np.int64) * r.TICK_NS


def vol_fixture():
    issue = clock(); edges = {tf: np.array([1.5, 2.5], np.float64) for tf in r.TF}
    h = hashlib.sha256()
    for tf in r.TF: h.update(tf.encode()); h.update(edges[tf].tobytes())
    return dict(issue_ns=issue, volatility=np.tile(np.array([1., 2., 3.])[:, None], (1, 5)),
        volatility_available_ns=np.tile(issue[:, None], (1, 5)), volatility_edges=edges,
        volatility_edges_binding={'source_ref': ref('fit_edges'), 'fit_cutoff_ns': int(issue[0] - r.TICK_NS),
            'units': 'own_TF_ATR14_bps', 'edges_sha256': h.hexdigest()}, max_rows=3)


def test_calendar_session_owner_and_own_fit_volatility_partitions():
    a = vol_fixture(); x = r.causal_calendar_strata(**a); strata = x['strata']
    assert sum(int(v[:, 0].sum()) for k, v in strata.items() if k.startswith('session_')) == 3
    assert sum(int(v[:, 0].sum()) for k, v in strata.items() if k.startswith('UTC_hour_')) == 3
    assert all(sum(int(strata['volatility.' + tf + '.bin_' + str(i)][:, j].sum()) for i in range(3)) == 3
               for j, tf in enumerate(r.TF))
    a['volatility'][0, 0] = np.nan; a['volatility_available_ns'][0, 0] = -1
    assert r.causal_calendar_strata(**a)['metadata']['volatility_support']['M5']['unknown'] == 1


@pytest.mark.parametrize('kind', ['future', 'late_fit', 'changed_edges', 'infinity', 'zero_cap'])
def test_causal_strata_rejects_invalid_provenance_or_future_values(kind):
    a = vol_fixture()
    if kind == 'future': a['volatility_available_ns'][0, 0] += r.TICK_NS
    elif kind == 'late_fit': a['volatility_edges_binding']['fit_cutoff_ns'] = int(a['issue_ns'][1])
    elif kind == 'changed_edges': a['volatility_edges']['M5'][0] += .1
    elif kind == 'infinity': a['volatility'][0, 0] = np.inf
    else: a['max_rows'] = False
    with pytest.raises(ValueError): r.causal_calendar_strata(**a)


def frozen_fixture():
    from gx1.contracts.native_future_state_provider_hlc_v1 import all_tf_provider_hlc_state_contract
    issue = clock(); spec = all_tf_provider_hlc_state_contract(); starts = np.empty((3, 5), np.int64)
    valid = np.empty_like(starts)
    for j, tf in enumerate(r.TF):
        d, origin = spec['tf_duration_ns'][tf], spec['tf_origin_ns'][tf]
        starts[:, j] = ((issue - origin + d - 1) // d) * d + origin; valid[:, j] = starts[:, j] + d
    cert = {'path': '/tmp/synthetic_HLC_certificate.json', 'sha256': 'b' * 64,
        'target_contract_sha256': spec['contract_sha256'], 'source_binding_sha256': spec['provider_hlc_source_binding_sha256']}
    return dict(fold_id='F3', profiles={name: {k: np.full((3, 5), i / 10., np.float64)
        for k in ('activity_logits', 'side_logits')} for i, name in enumerate(r.PROFILE_NAMES)},
        profile_bindings={name: ref(name) for name in r.PROFILE_NAMES},
        truth={'side_up': np.tile(np.array([0, 1, 0], bool)[:, None], (1, 5)), 'activity': np.ones((3, 5), bool)},
        masks={k: np.ones((3, 5), bool) for k in ('side', 'activity')}, issue_ns=issue,
        prior={'per_task': {task: {tf: {'probabilities': [.5, .5]} for tf in r.TF} for task in ('side', 'activity')}},
        target_start_ns=starts, target_validity_ns=valid, fold_upper_ns=int(valid.max() + r.TICK_NS),
        target_contract=spec, target_observation_certificate_ref=cert,
        lead_edges_ns={tf: [0, spec['tf_duration_ns'][tf]] for tf in r.TF},
        causal_strata={'predeclared_all': np.ones((3, 5), bool)}, strata_metadata={'origin': 'synthetic_only'}, max_rows=3)


def test_all_frozen_profiles_and_predeclared_pairs_no_winner():
    a = frozen_fixture(); x = r.review_frozen_oof_profiles(**a)
    assert set(x['profiles']) == set(r.PROFILE_NAMES) and len(x['fixed_paired_contrasts']) == 3
    assert not x['profile_selection_performed'] and x['NN_forwards'] == x['fits'] == 0
    assert not x['trained_timing_model'] and not x['whole_episode_capture_proven']
    for pair in x['fixed_paired_contrasts'].values(): assert pair['metrics']['pooled']['side']['M5']['known_count'] == 3
    a['profiles'].pop('pooled')
    with pytest.raises(ValueError, match='EXACT_FROZEN_PROFILES'): r.review_frozen_oof_profiles(**a)


def event_fixture():
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.audit.native_m5_price_path_dataset_v1 import SCHEMA
    spec = issue_path_contract(); issue = clock(); n = len(issue); tick = r.TICK_NS; shape = (n, 5, 2, 4)
    endpoint = issue[:, None] + np.asarray(spec['horizon_minutes'], np.int64)[None] * 60_000_000_000
    low = np.empty(shape, np.int64); hit_rows = np.empty(shape, np.int64)
    for j in range(5):
        for i in range(n):
            low[i, j] = issue[i] if j == 0 else issue[0] + (2 if j == 1 else 3) * tick
            hit_rows[i, j] = 1000 + int((low[i, j, 0, 0] - issue[0]) // tick)
    hi = low + tick
    ev = {k: np.ones(shape, bool) for k in ['hit', 'hit_known', 'first_hit_bar_known']}
    ev.update(first_hit_interval_lower_ns=low, first_hit_interval_upper_ns=hi,
        first_observed_hit_source_row=hit_rows, right_censor_ns=np.full(shape, -1, np.int64),
        event_available_ns=hi.copy(), censor_reason=np.zeros(shape, np.int8),
        opposite_hit_order_code=np.full((n, 5, 4), 3, np.int8), levels_ref=ref('fit_levels'),
        fit_cutoff_ns=int(issue[0] - tick))
    p = {'issue_path_contract': spec, 'issue_ns': issue, 'source_ref': ref('native_manifest'),
        'endpoint_ns': endpoint, 'path_mature': np.ones((n, 5), bool), 'path_observed': np.ones((n, 5), bool), 'terminal_observed': np.ones((n, 5), bool),
        'peak_source_row': hit_rows[:, :, :, 0].copy(), 'peak_bar_start_ns': low[:, :, :, 0].copy(),
        'peak_available_ns': hi[:, :, :, 0].copy(), 'events': ev}
    levels = np.broadcast_to(np.array([1., 2., 3., 4.]), (5, 2, 4)).copy(); known = np.ones((5, 2, 4), bool)
    doc = {'schema_version': SCHEMA + '_fit_levels', 'fold_id': 'F3', 'target_contract_sha256': spec['contract_sha256'],
        'native_source_ref': p['source_ref'], 'fit_cutoff_ns': ev['fit_cutoff_ns'],
        'original_population': {'upper_ns': ev['fit_cutoff_ns']}, 'timeframes': list(r.TF), 'side_order': list(r.SIDES),
        'level_names': spec['event_level_names'], 'quantiles': spec['event_quantiles'],
        'domain': 'strictly_positive_mfe_atr', 'score_labels_used': False,
        'level_known': known.tolist(), 'levels_atr': levels.tolist(),
        'levels_array_sha256': r.metrics.digest(levels), 'level_known_sha256': r.metrics.digest(known)}
    doc = r.evidence._seal(doc)
    logits = np.broadcast_to(np.array([0., -1., np.nan])[:, None], (n, 40)).copy()
    pred_valid = np.ones((n, 40), bool); pred_valid[2] = False
    return dict(issue_ns=issue, forecast_asof_ns=issue.copy(), event_logits=logits, prediction_valid=pred_valid,
        event_names=tuple('hit.' + tf + '.' + side + '.' + level for tf in r.TF for side in r.SIDES for level in spec['event_level_names']),
        target_packet=p, fit_levels_document=doc, fold_id='F3', fold_upper_ns=int(endpoint.max() + 2 * tick),
        population_role='SCORE', frozen_rule_binding={'plan': ref('fixed_plan'), 'rule': r.fixed_diagnostic_rule()},
        max_rows=n, include_group_records=True)


def test_capture_accounts_every_issue_and_deduplicates_native_observation_bars():
    a = event_fixture(); x = r.review_event_capture(**a); h1 = x['cells']['H1.UP.q25']
    assert sum(h1['all_issue_counts'].values()) == 3
    assert h1['all_issue_counts']['event__known_hit'] == h1['all_issue_counts']['non_event__known_hit'] == h1['all_issue_counts']['unavailable__known_hit'] == 1
    hit = h1['deduplicated_observation_views']['first_hit_bar']
    assert hit['unique_observation_groups'] == hit['captured_positive_groups'] == 1
    assert hit['captured_lead_lower_ns']['min'] == 3 * r.TICK_NS
    assert hit['captured_lead_upper_ns']['min'] == 4 * r.TICK_NS
    assert h1['deduplicated_observation_views']['endpoint']['unique_observation_groups'] == 3
    ledger = x['group_ledgers']['H1.UP.q25.first_hit_bar']
    assert ledger['members'].tolist() == [3] and ledger['first_issue_ns'][0] == a['issue_ns'][0]
    m5 = x['cells']['M5.UP.q25']['deduplicated_observation_views']['first_hit_bar']
    assert m5['unique_observation_groups'] == 3 and m5['missed_with_some_valid_forecast'] == m5['opportunity_groups_all_forecasts_unavailable'] == 1
    assert h1['opposite_order_counts']['3'] == 3
    assert not x['trained_timing_model'] and not x['whole_episode_capture_proven'] and not x['trading_authority']


def test_canonical_json_contract_roundtrip_keeps_integer_array_code_validation_and_counts():
    a = event_fixture()
    spec = a['target_packet']['issue_path_contract']
    assert all(type(key) is str for name in ('first_hit_codes', 'opposite_hit_order_codes') for key in spec[name])
    a['target_packet']['issue_path_contract'] = json.loads(json.dumps(spec, allow_nan=False))
    a['fit_levels_document'] = json.loads(json.dumps(a['fit_levels_document'], allow_nan=False))
    x = r.review_event_capture(**a)['cells']['H1.UP.q25']
    assert x['opposite_order_counts']['3'] == 3 and x['censor_counts']['0'] == 3
    assert sum(x['censor_counts'].values()) == 3


def test_gap_known_occurrence_gets_no_precise_first_hit_capture_credit():
    a = event_fixture(); p = a['target_packet']; ev = p['events']; j = 2
    ev['first_hit_bar_known'][0, j] = False; ev['censor_reason'][0, j] = 1
    ev['first_hit_interval_lower_ns'][0, j] = a['issue_ns'][0] + r.TICK_NS
    ev['opposite_hit_order_code'][0, j] = -1; p['path_observed'][0, j] = False
    for key in ['peak_source_row', 'peak_bar_start_ns', 'peak_available_ns']: p[key][0, j] = -1
    x = r.review_event_capture(**a)['cells']['H1.UP.q25']
    assert x['known_positive_with_unknown_first_hit_bar'] == 1
    assert x['deduplicated_observation_views']['first_hit_bar']['captured_positive_groups'] == 0



def test_known_nohit_and_unknown_are_distinct_in_all_issue_accounting():
    a = event_fixture(); p = a['target_packet']; ev = p['events']
    # One complete observed UP-negative; DOWN-positive remains separately known.
    ev['hit'][1, 0, 0] = False; ev['first_hit_bar_known'][1, 0, 0] = False
    ev['censor_reason'][1, 0, 0] = 2; ev['opposite_hit_order_code'][1, 0] = 5
    for key in ['first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'first_observed_hit_source_row']: ev[key][1, 0, 0] = -1
    ev['event_available_ns'][1, 0, 0] = p['endpoint_ns'][1, 0]
    ev['right_censor_ns'][1, 0, 0] = p['endpoint_ns'][1, 0]
    # A gap gives no known UP-negative and no invented first-hit interval.
    for key in ['hit', 'hit_known', 'first_hit_bar_known']: ev[key][0, 2, 0] = False
    ev['censor_reason'][0, 2, 0] = 3; ev['opposite_hit_order_code'][0, 2] = -1
    for key in ['first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'first_observed_hit_source_row', 'event_available_ns']: ev[key][0, 2, 0] = -1
    ev['right_censor_ns'][0, 2, 0] = a['issue_ns'][0] + r.TICK_NS
    p['path_observed'][0, 2] = False
    for key in ['peak_source_row', 'peak_bar_start_ns', 'peak_available_ns']: p[key][0, 2] = -1
    x = r.review_event_capture(**a)['cells']
    assert x['M5.UP.q25']['all_issue_counts']['non_event__known_no_hit'] == 1
    assert x['H1.UP.q25']['all_issue_counts']['event__unknown'] == 1
    assert sum(x['H1.UP.q25']['all_issue_counts'].values()) == 3


def test_unsupported_fit_level_keeps_all_masks_unknown_and_no_fake_head():
    from gx1.audit.native_m5_price_path_dataset_v1 import LEVEL_UNSUPPORTED_CENSOR_CODE
    a = event_fixture(); ev = a['target_packet']['events']; doc = a['fit_levels_document']
    j, side, k = 4, 1, 3; known = np.asarray(doc['level_known']); values = np.asarray(doc['levels_atr'])
    known[j, side, k] = False; values[j, side, k] = np.nan
    doc['level_known'] = known.tolist(); doc['levels_atr'][j][side][k] = None
    doc['levels_array_sha256'] = r.metrics.digest(values); doc['level_known_sha256'] = r.metrics.digest(known)
    a['fit_levels_document'] = r.evidence._seal({key: value for key, value in doc.items() if key != 'contract_sha256'})
    for key in ['hit', 'hit_known', 'first_hit_bar_known']: ev[key][:, j, side, k] = False
    for key in ['first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'first_observed_hit_source_row', 'right_censor_ns', 'event_available_ns']: ev[key][:, j, side, k] = -1
    ev['censor_reason'][:, j, side, k] = LEVEL_UNSUPPORTED_CENSOR_CODE
    ev['opposite_hit_order_code'][:, j, k] = -1
    col = j * 8 + side * 4 + k
    a['prediction_valid'][:, col] = False; a['event_logits'][:, col] = np.nan
    x = r.review_event_capture(**a)['cells']['D1.DOWN.q90']
    assert x['all_issue_counts']['unavailable__unknown'] == 3
    assert x['deduplicated_observation_views']['first_hit_bar']['unique_observation_groups'] == 0
    a['prediction_valid'][0, col] = True; a['event_logits'][0, col] = 0.
    with pytest.raises(ValueError, match='UNSUPPORTED_LEVEL_CANNOT_HAVE_VALID_HEAD'): r.review_event_capture(**a)


@pytest.mark.parametrize('kind', ['late_forecast', 'changed_threshold', 'wrong_names', 'first_order', 'availability', 'level_sha', 'future_level', 'unavailable_finite', 'unknown_censor_code', 'unknown_opposite_code'])
def test_capture_fails_on_timing_axis_level_or_rule_mismatch(kind):
    a = event_fixture(); ev = a['target_packet']['events']
    if kind == 'late_forecast': a['forecast_asof_ns'][0] += r.TICK_NS
    elif kind == 'changed_threshold': a['frozen_rule_binding']['rule']['logit_threshold'] = .1
    elif kind == 'wrong_names': a['event_names'] = tuple(reversed(a['event_names']))
    elif kind == 'first_order': ev['opposite_hit_order_code'][0, 2, 0] = 1
    elif kind == 'availability': ev['event_available_ns'][0, 2, 0, 0] -= r.TICK_NS
    elif kind == 'level_sha': a['fit_levels_document']['levels_array_sha256'] = '0' * 64
    elif kind == 'future_level': ev['fit_cutoff_ns'] = int(a['issue_ns'][1])
    elif kind == 'unknown_censor_code': ev['censor_reason'][0, 0, 0, 0] = 99
    elif kind == 'unknown_opposite_code': ev['opposite_hit_order_code'][0, 0, 0] = 99
    else: a['event_logits'][2, 0] = 0.
    with pytest.raises(ValueError): r.review_event_capture(**a)


def quote_fixture():
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.contracts.market_state_native_m5_feature_inputs_v1 import RAW_COLUMNS
    spec = issue_path_contract(); issue = clock(1); tick = r.TICK_NS; duration = np.asarray(spec['horizon_minutes'], np.int64) * 60_000_000_000
    starts = np.arange(issue[0] - tick, issue[0] + duration[-1], tick, dtype=np.int64)
    mid = np.tile(np.array([100., 102., 98., 101.]), (len(starts), 1)); raw = np.column_stack((mid, mid - 1, mid + 1, np.ones(len(starts))))
    packet = {'issue_ns': issue, 'issue_path_contract': spec, 'source_ref': ref('native_manifest'),
        'source_row': np.array([0], np.int64), 'reference_price': np.array([101.]),
        'endpoint_ns': issue[:, None] + duration, 'path_observed': np.ones((1, 5), bool), 'terminal_observed': np.ones((1, 5), bool)}
    return dict(raw_columns=RAW_COLUMNS, bar_start_ns=starts, source_rows=np.arange(len(starts), dtype=np.int64), raw_mba=raw,
        quote_observed=np.ones(len(starts), bool), target_packet=packet, fold_upper_ns=int(packet['endpoint_ns'].max() + tick),
        source_binding={'native_manifest': packet['source_ref'], 'raw_parts': [{**ref('old_native_part'), 'row_groups': [0]}], 'raw_columns': list(RAW_COLUMNS)}, max_query_rows=1)


def test_quote_bounds_use_real_ask_bid_anchors_and_preserve_signed_mfe():
    a = quote_fixture(); x = r.mba_quote_path_bounds(**a); v = x['arrays']
    assert v['terminal_quote_mark_price'][0, 0].tolist() == [-2., -2.]
    assert v['mfe_quote_mark_price'][0, 0].tolist() == [-1., 1.]
    assert v['mae_quote_mark_price'][0, 0].tolist() == [5., 3.]
    assert v['pre_mfe_mae_lower_quote_mark_price'][0, 0].tolist() == [3., 1.]
    assert v['pre_mfe_mae_upper_quote_mark_price'][0, 0].tolist() == [5., 3.]
    assert not x['all_in_net_or_fills_proven'] and not x['economic_edge_proven']
    a['quote_observed'][1] = False; a['raw_mba'][1, 4:12] = np.nan
    unknown = r.mba_quote_path_bounds(**a)['arrays']
    assert not unknown['path_quote_observed'][0, 0] and not unknown['terminal_quote_observed'][0, 0]
    assert np.isnan(unknown['mfe_quote_mark_price'][0, 0]).all()
    assert unknown['terminal_quote_observed'][0, 1]


@pytest.mark.parametrize('kind', ['mid_only', 'crossed_quote', 'wrong_source_row', 'bad_groups', 'sealed_clock'])
def test_quote_source_and_domain_mismatches_fail(kind):
    a = quote_fixture()
    if kind == 'mid_only': a['raw_columns'] = a['raw_columns'][:4]
    elif kind == 'crossed_quote': a['raw_mba'][0, 11] = a['raw_mba'][0, 7] - 1
    elif kind == 'wrong_source_row': a['target_packet']['source_row'][0] += 1
    elif kind == 'bad_groups': a['source_binding']['raw_parts'][0]['row_groups'] = [True]
    else: a['bar_start_ns'] += int(np.datetime64('2026-07-01', 'ns').astype(np.int64)) - a['bar_start_ns'][0]
    with pytest.raises(ValueError): r.mba_quote_path_bounds(**a)


def test_F4_probe_uses_only_caller_loaded_model_and_explicit_genuine_B96(monkeypatch):
    issue = clock(96); rows = np.arange(96, dtype=np.int64); binding = {'input_normalization_sha256': 'a' * 64}
    model = SimpleNamespace(input_binding=binding, backbone=SimpleNamespace(_input_normalization_contract={'contract_sha256': 'a' * 64}))
    manifest = {'fold_id': 'F4', 'input_binding': binding, 'normalization_sha256': 'b' * 64,
        'normalization': {'path': '/tmp/own_F4_normalization.json', 'sha256': 'b' * 64},
        'fit': {'lower_ns': int(issue.min()), 'upper_ns': int(issue.max() + r.TICK_NS)}}
    monkeypatch.setattr(r.evidence, 'compile_technical_evidence_layout', lambda **kw: {'arms': {'declared_arm': {}}})
    observed = {}
    def probe(actual_model, features, **kwargs):
        assert actual_model is model; observed.update(kwargs); return {'model_constructions': 0}
    monkeypatch.setattr(r.evidence, 'probe_technical_model_path', probe)
    args = dict(model=model, feature_packet={}, issue_ns=issue, source_rows=rows, fold_manifest=manifest,
        truth={'issue_ns': issue}, target_contract={}, packet_provenance={'source': 'synthetic_wrapper_test'}, max_batch_rows=96)
    x = r.probe_loaded_native_F4(**args)
    assert observed['evidence_class'] == 'genuine_bound_packet' and observed['arms'] == ['declared_arm']
    assert x['model_constructions'] == 0 and x['readout_scope']['issues'] == 96
    model.backbone._input_normalization_contract['contract_sha256'] = 'c' * 64
    with pytest.raises(ValueError, match='OWN_F4_NORMALIZATION_CONTRACT'): r.probe_loaded_native_F4(**args)
    model.backbone._input_normalization_contract['contract_sha256'] = 'a' * 64
    manifest['normalization']['sha256'] = 'd' * 64
    with pytest.raises(ValueError, match='OWN_F4_NORMALIZATION_FILE_BINDING'): r.probe_loaded_native_F4(**args)
    manifest['normalization']['sha256'] = 'b' * 64
    args['max_batch_rows'] = 95
    with pytest.raises(ValueError, match='EXPLICIT_NATIVE_B96'): r.probe_loaded_native_F4(**args)


def h4_stability_fixture():
    targets={};predictions={model:{}for model in ('linear','native')}
    for population,start in [('FIT','2021-01-04'),('CONTROL','2021-07-05')]:
        anchor=int(np.datetime64(start,'ns').astype(np.int64))
        issue=np.r_[anchor+np.arange(12,dtype=np.int64)*r.TICK_NS,
            anchor+7*24*60*60_000_000_000+np.arange(12,dtype=np.int64)*r.TICK_NS]
        n=len(issue);known=np.ones(n,bool);known[[2,4]]=False
        labels=np.resize(np.array([0,1,2],np.int64),n);labels[~known]=-1
        target={'issue_ns':issue,'source_rows':np.arange(100,100+n,dtype=np.int64),
            'preference_class':labels,'preference_mask':known,
            'preference_available_ns':np.where(known,issue+240*60_000_000_000,-1)}
        targets[population]=target
        for model,scale in [('linear',10.),('native',.25)]:
            event=np.where(labels<2,scale,-scale);side=np.where(labels==0,scale,-scale)
            if population=='CONTROL'and model=='linear':side=-side
            predictions[model][population]={'issue_ns':issue.copy(),'source_rows':target['source_rows'].copy(),
                'h4_preference_component_logits':np.column_stack((event,side)).astype(np.float32),
                'h4_preference_prediction_valid':np.ones((n,1),bool)}
    fit=targets['FIT'];counts=np.bincount(fit['preference_class'][fit['preference_mask']],minlength=3).tolist()
    prior=r.evidence._seal({'schema_version':'gx1_H4_conservative_bound_preference_v1_FIT_class_prior',
        'class_order':['UP','DOWN','UNRESOLVED'],'class_counts':counts,
        'probabilities':(np.asarray(counts,np.float64)/sum(counts)).tolist(),
        'rows':len(fit['issue_ns']),'known_rows':sum(counts),'unknown_rows':int((~fit['preference_mask']).sum())})
    return {'predictions_by_model_population':predictions,'targets_by_population':targets,
        'fit_class_prior':prior,'provenance':{'synthetic_only':True}}


def test_h4_stability_method_is_fixed_native_clocks_bins_and_all_phases():
    protocol=r.h4_stability_method_protocol()
    assert protocol['lag_minutes']==[5,15,60,240,1440]and protocol['phase_count']==48
    assert protocol['fixed_probability_edges']==[i/10 for i in range(11)]
    assert protocol['quantiles']==[0.,.5,.9,.95,.99,1.]
    assert len(protocol['UTC_months']['FIT'])==len(protocol['UTC_months']['CONTROL'])==6
    assert not protocol['calibration_fit']and not protocol['threshold_or_model_selection']
    protocol['lag_minutes'][0]=999
    assert r.h4_stability_method_protocol()['lag_minutes'][0]==5


def test_h4_stability_exact_Brier_moments_include_control_class_shift():
    p=np.array([.05,.3,.8,.95]);y=np.array([1.,1.,1.,0.]);q=.25
    m=r._h4_stability_moments(p,y,q)
    assert m['actual_positive_fraction']==.75 and m['frozen_prior_class_shift_squared']==.25
    assert m['direct_Brier']==pytest.approx(np.mean((p-y)**2))
    assert m['moment_Brier']==pytest.approx(m['direct_Brier'])
    assert m['moment_delta_Brier']==pytest.approx(m['direct_Brier']-np.mean((q-y)**2))
    assert abs(m['identity_residual'])<1e-15 and abs(m['delta_identity_residual'])<1e-15
    empty=r._h4_stability_moments(np.empty(0),np.empty(0),q)
    assert empty['known_count']==0 and empty['direct_Brier']is None


def test_h4_stability_binary_uses_raw_rank_stable_extreme_losses_and_fixed_bins():
    z=np.array([1000.,900.,0.,-1000.],np.float32);y=np.array([True,False,True,False])
    report=r._h4_stability_binary(z,y,.5);score=report['proper_and_fixed10_reliability']
    assert score['AUC']==pytest.approx(3/4)
    assert np.isfinite(score['log_loss_sum'])and score['log_loss_sum']>900.
    assert score['calibration_bins'][-1]['count']==2
    groups=report['confidence_by_correctness']
    assert groups['incorrect']['count']==1 and groups['incorrect']['NLL_sum']>=900.
    assert groups['zero_logit_tie']['count']==1
    assert groups['correct']['NLL_sum']+groups['incorrect']['NLL_sum']==pytest.approx(score['log_loss_sum'])
    assert r.metrics.exact_auc(z[:2],y[:2])==1.
    rounded=np.exp(-np.logaddexp(0.,-z[:2].astype(np.float64)))
    assert r.metrics.exact_auc(rounded,y[:2])==.5


def test_h4_stability_full_supplied_replay_no_io_fits_or_input_mutation(monkeypatch):
    import builtins
    args=h4_stability_fixture();before=copy.deepcopy(args);r.h4_stability_method_protocol()
    monkeypatch.setattr(builtins,'open',lambda *a,**k:pytest.fail('pure readout opened a file'))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('pure readout decoded a payload'))
    result=r.h4_saved_stability_evidence(**args)
    assert result['schema_version']=='gx1_H4_saved_stability_evidence_v1'
    assert result['fits']==result['NN_forwards']==result['model_constructions']==0
    assert not result['model_or_threshold_selected']and not result['economic_edge_proven']
    for population,months in r._H4_STABILITY_MONTHS.items():
        for model in ('linear','native'):
            panel=result['populations'][population][model]
            assert tuple(panel['per_UTC_month'])==months
            assert set(panel['phase_sensitivity']['all_phases'])=={str(k)for k in range(48)}
            check=panel['pooled']['conditional_Brier_definition_check']
            assert check['twice_one_squared_error']==pytest.approx(check['H4_two_class_Brier'])
            assert panel['pooled']['joint_Brier_moments']['identity_residual']==pytest.approx(0.,abs=1e-15)
            recon=panel['phase_sensitivity']['reconstruction']
            assert recon['known_valid_rows']==panel['pooled']['known_valid_rows']==22
            assert recon['NLL_sum']==pytest.approx(recon['pooled_NLL_sum'])
            assert any(v['proper']is None for v in panel['phase_sensitivity']['all_phases'].values())
            target=args['targets_by_population'][population];phase=(target['issue_ns']//r.TICK_NS)%48
            for k in range(48):
                selected=target['issue_ns'][phase==k]
                assert np.all(np.diff(selected)>=240*60_000_000_000)
            for k,v in args['predictions_by_model_population'][model][population].items():
                np.testing.assert_array_equal(v,before['predictions_by_model_population'][model][population][k])
        for k,v in args['targets_by_population'][population].items():np.testing.assert_array_equal(v,before['targets_by_population'][population][k])
    assert result['target_support']['FIT']['UNKNOWN_rows']==2
    assert result['populations']['CONTROL']['linear']['pooled']['binary_components']['conditional_UP_DOWN']['confidence_by_correctness']['incorrect']['count']>0


def test_h4_stability_runs_break_unknown_clock_gaps_and_class_changes():
    issue=int(np.datetime64('2021-01-04','ns').astype(np.int64))+np.array([0,1,2,3,5,6,7],np.int64)*r.TICK_NS
    labels=np.array([0,0,-1,0,0,1,1],np.int64);known=labels>=0
    result=r._h4_stability_runs(issue,labels,known)
    assert result['known_rows']==6 and result['UNKNOWN_rows']==1 and result['run_fragments']==4
    assert result['clock_gap_count']==1
    assert result['by_class']['UP']['run_fragments']==3 and result['by_class']['UP']['observed_rows']==4
    assert result['by_class']['DOWN']['run_fragments']==1 and result['by_class']['DOWN']['length_rows']['max']==2
    assert result['by_class']['UP']['observed_span_minutes']['min']==0.
    assert result['by_class']['UP']['observed_span_minutes']['max']==5.
    assert result['by_class']['DOWN']['observed_span_minutes']['min']==5.


def test_h4_stability_lags_use_exact_timestamp_support_not_row_offsets_or_label_codes():
    issue=int(np.datetime64('2021-01-04','ns').astype(np.int64))+np.array([0,1,2,3,5,6,7],np.int64)*r.TICK_NS
    labels=np.array([0,0,-1,0,0,1,1],np.int64);known=labels>=0
    target={'issue_ns':issue,'preference_class':labels,'preference_mask':known}
    packet={'h4_preference_component_logits':np.zeros((len(issue),2),np.float32),'h4_preference_prediction_valid':np.ones((len(issue),1),bool)}
    result=r._h4_stability_lags(packet,target,r.h4_stability_method_protocol())
    five=result['M5'];assert five['exact_endpoint_pairs']==5 and five['known_endpoint_pairs']==3
    assert five['UNKNOWN_endpoint_pairs']==2 and five['missing_internal_endpoint']==five['right_censored_endpoint']==1
    assert np.asarray(five['known_class_transition_counts']).sum()==3
    assert five['known_same_class_fraction']==pytest.approx(2/3)
    assert five['components']['event']['logit_Pearson']is None and five['components']['event']['loss_Pearson']is None
    assert result['M15']['pairs_spanning_internal_clock_gap']>0 and result['M15']['pairs_spanning_internal_UNKNOWN']>0
    assert result['D1']['exact_endpoint_pairs']==0 and result['D1']['components']['event']['binary_label_Pearson']is None
    assert r._h4_stability_correlation(np.array([0,1,0]),np.array([0,1,0]))==pytest.approx(1.)


def test_h4_stability_week_deletion_uses_remaining_row_sums_and_preserves_all_weeks():
    args=h4_stability_fixture();target=args['targets_by_population']['CONTROL'];packet=args['predictions_by_model_population']['linear']['CONTROL']
    days=target['issue_ns'].astype('datetime64[ns]').astype('datetime64[D]').astype(np.int64);weeks=(days+3)//7
    report=r._h4_stability_week_deletion(packet,target,args['fit_class_prior'],weeks)
    known=target['preference_mask'];labels=target['preference_class'];q=np.asarray(args['fit_class_prior']['probabilities'])
    lp=r.evidence.h4_factored_preference_log_probabilities(packet['h4_preference_component_logits'][known])
    delta=-lp[np.arange(int(known.sum())),labels[known]]+np.log(q[labels[known]])
    assert report['joint']['pooled_model_minus_prior_NLL']==pytest.approx(delta.mean())
    for week in np.unique(weeks):
        key=str(np.datetime64(int(week*7-3),'D'));cell=report['joint']['delete_one_UTC_week'][key];keep=weeks[known]!=week
        assert cell['remaining_count']==int(keep.sum())
        assert cell['model_minus_prior_NLL']==pytest.approx(delta[keep].sum()/keep.sum())
    one=r._h4_stability_week_deletion(packet,target,args['fit_class_prior'],np.zeros(len(weeks),np.int64))
    assert one['joint']['min']is None and next(iter(one['joint']['delete_one_UTC_week'].values()))['model_minus_prior_NLL']is None


@pytest.mark.parametrize('fault',['models','axis','source_rows','dtype','nonfinite_valid','unknown_class','unknown_availability','prior','calendar'])
def test_h4_stability_invalid_supplied_identity_or_masks_reject(fault):
    args=h4_stability_fixture();target=args['targets_by_population']['FIT'];packet=args['predictions_by_model_population']['linear']['FIT']
    if fault=='models':del args['predictions_by_model_population']['native']
    if fault=='axis':packet['issue_ns'][0]+=r.TICK_NS
    if fault=='source_rows':packet['source_rows'][0]+=1
    if fault=='dtype':packet['h4_preference_component_logits']=packet['h4_preference_component_logits'].astype(np.float64)
    if fault=='nonfinite_valid':packet['h4_preference_component_logits'][0,0]=np.nan
    if fault=='unknown_class':target['preference_class'][2]=2
    if fault=='unknown_availability':target['preference_available_ns'][2]=0
    if fault=='prior':args['fit_class_prior']['known_rows']+=1
    if fault=='calendar':target['issue_ns']+=int(np.timedelta64(6,'h').astype('timedelta64[ns]').astype(np.int64))+365*24*60*60_000_000_000
    with pytest.raises(ValueError,match='H4_STABILITY_'):r.h4_saved_stability_evidence(**args)


@pytest.mark.parametrize('kind',['different_values','different_true_bytes'])
def test_h4_stability_requires_identical_model_valid_mask_bytes(kind):
    args=h4_stability_fixture()
    valid=args['predictions_by_model_population']['native']['FIT']['h4_preference_prediction_valid']
    if kind=='different_values':valid[0,0]=False
    else:
        valid.view(np.uint8)[0,0]=2
        assert valid[0,0] and valid.dtype==np.bool_
    with pytest.raises(ValueError,match='H4_STABILITY_MATCHED_VALID_MASK'):
        r.h4_saved_stability_evidence(**args)
