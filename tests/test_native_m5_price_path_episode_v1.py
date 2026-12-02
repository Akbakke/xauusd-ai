"""Synthetic price-leg mechanisms; no genuine payload, fitting or trade proof."""
import copy
import numpy as np
import pytest
from gx1.audit import native_m5_price_path_episode_v1 as e

BASE = int(np.datetime64('2024-01-01', 'ns').astype(np.int64))


def ref(name): return {'path': '/tmp/' + name + '.json', 'sha256': 'a' * 64}


def levels():
    spec = e.issue_path_contract(); values = np.broadcast_to(np.array([.25, .5, .75, 1.]), (5, 2, 4)).copy()
    known = np.ones((5, 2, 4), bool); cutoff = BASE - e.TICK
    doc = {'schema_version': e.dataset.SCHEMA + '_fit_levels', 'fold_id': 'F3',
        'target_contract_sha256': spec['contract_sha256'], 'native_source_ref': ref('native_manifest'),
        'timeframes': list(e.TF), 'side_order': ['UP', 'DOWN'], 'level_names': spec['event_level_names'],
        'quantiles': spec['event_quantiles'], 'domain': 'strictly_positive_mfe_atr', 'score_labels_used': False,
        'fit_cutoff_ns': cutoff, 'original_population': {'lower_ns': BASE - 100 * e.TICK, 'upper_ns': cutoff},
        'level_known': known.tolist(), 'levels_atr': values.tolist(),
        'levels_array_sha256': e.readout.metrics.digest(values), 'level_known_sha256': e.readout.metrics.digest(known)}
    return e._seal(doc)


def stream_fixture():
    prices = np.array([100., 103., 104., 102., 99., 101., 104., 102.]); n = len(prices)
    ns = BASE + np.arange(n, dtype=np.int64) * e.TICK
    return dict(close_ns=ns, source_rows=np.arange(n, dtype=np.int64), mid_close=prices,
        close_observed=np.ones(n, bool), atr_asof=np.ones((n, 5), np.float64),
        atr_available_ns=np.tile(ns[:, None], (1, 5)), fit_levels_document=levels(),
        source_binding={'native_manifest': ref('native_manifest'), 'native_close_source': ref('native_close'), 'causal_ATR_source': ref('causal_ATR')},
        fold_id='F3', population_role='SCORE', read_end_exclusive_ns=BASE + 300 * e.TICK, max_rows=n, finish=True)


def slice_stream(a, first, last):
    b = copy.deepcopy(a)
    for k in ['close_ns', 'source_rows', 'mid_close', 'close_observed', 'atr_asof', 'atr_available_ns']: b[k] = a[k][first:last].copy()
    return b


def test_all_five_scales_complete_bootstrap_and_open_tail_are_distinct():
    a = stream_fixture(); x = e.stream_close_legs(**a); legs = x['legs']
    for h, tf in enumerate(e.TF):
        subset = legs[legs['scale'] == h]
        assert subset['status'].tolist() == [1, 0, 0, 4]
        assert subset['direction'].tolist() == [1, -1, 1, -1]
        assert subset['origin_row'].tolist() == [0, 2, 4, 6]
        assert subset['extreme_row'].tolist() == [2, 4, 6, 7]
        assert x['per_scale'][tf]['new_confirmations'] == 4
    assert x['state']['finished'] and len(legs[legs['status'] == 0]) == 10
    assert e.episode_contract()['max_duration'] is None and not e.episode_contract()['market_state_target_changed']


@pytest.mark.parametrize('chunk_rows', [1, 2, 3, 5])
def test_stream_chunk_boundary_does_not_reset_or_change_any_leg(chunk_rows):
    a = stream_fixture(); whole = e.stream_close_legs(**a); state = None; legs = []; events = []
    for start in range(0, len(a['close_ns']), chunk_rows):
        stop = min(start + chunk_rows, len(a['close_ns'])); b = slice_stream(a, start, stop)
        b['state'] = state; b['finish'] = stop == len(a['close_ns']); part = e.stream_close_legs(**b)
        state = part['state']; legs.append(part['legs']); events.append(part['confirmations'])
    assert e.readout.metrics.digest(np.concatenate(legs)) == whole['legs_sha256']
    assert e.readout.metrics.digest(np.concatenate(events)) == whole['confirmations_sha256']
    assert state == whole['state']


@pytest.mark.parametrize('tie_ATR', [100., np.nan])
def test_first_exact_price_tie_keeps_original_extreme_time_and_ATR(tie_ATR):
    a = stream_fixture(); a['mid_close'][2] = 103.; a['atr_asof'][2] = tie_ATR
    if np.isnan(tie_ATR): a['atr_available_ns'][2] = -1
    x = e.stream_close_legs(**a); first = x['legs'][(x['legs']['scale'] == 0) & (x['legs']['status'] == 1)][0]
    assert first['extreme_row'] == 1 and first['extreme_ATR'] == 1.
    assert first['opposite_confirm_ns'] == a['close_ns'][3]
    assert all(v['ATR_resets'] == 0 for v in x['per_scale'].values())


def test_unknown_ATR_at_strict_new_extreme_censors_only_its_scale():
    a = stream_fixture(); a['atr_asof'][2, 2] = np.nan; a['atr_available_ns'][2, 2] = -1
    x = e.stream_close_legs(**a)
    assert x['per_scale']['H1']['ATR_resets'] == 1
    assert x['per_scale']['M5']['ATR_resets'] == 0
    bad = x['legs'][(x['legs']['scale'] == 2) & (x['legs']['status'] == 3)]
    assert len(bad) == 1 and np.isnan(bad['extreme_ATR'][0])


def test_unexpected_price_gap_censors_and_never_connects_pivots_across_it():
    a = stream_fixture(); keep = np.array([0, 1, 3, 4, 5, 6, 7])
    for k in ['close_ns', 'source_rows', 'mid_close', 'close_observed', 'atr_asof', 'atr_available_ns']: a[k] = a[k][keep]
    x = e.stream_close_legs(**a); complete = x['legs'][x['legs']['status'] == 0]
    assert all(v['gap_resets'] == 1 for v in x['per_scale'].values())
    assert not np.any((complete['origin_ns'] < BASE + 2 * e.TICK) & (complete['extreme_ns'] > BASE + 2 * e.TICK))
    assert np.all(x['legs'][x['legs']['status'] == 2]['censor_ns'] == BASE + e.TICK)


def test_declared_weekly_closure_is_not_a_data_gap_or_latent_crossing_time():
    import pandas as pd
    starts = np.arange(int(np.datetime64('2024-01-05', 'ns').astype(np.int64)), int(np.datetime64('2024-01-08', 'ns').astype(np.int64)), e.TICK, dtype=np.int64)
    open_ = ~e.scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True)); day = pd.to_datetime(starts, utc=True).weekday
    friday = starts[(day == 4) & open_][-1] + e.TICK; sunday = starts[(day == 6) & open_][0] + e.TICK
    a = slice_stream(stream_fixture(), 0, 4); a['close_ns'] = np.array([friday-e.TICK, friday, sunday, sunday+e.TICK], np.int64)
    a['atr_available_ns'] = np.tile(a['close_ns'][:, None], (1, 5)); a['mid_close'] = np.array([100., 103., 101., 99.])
    a['read_end_exclusive_ns'] = int(a['close_ns'][-1] + 2 * e.TICK)
    x = e.stream_close_legs(**a)
    assert all(v['gap_resets'] == 0 for v in x['per_scale'].values())
    assert np.all(x['legs'][x['legs']['status'] == 1]['opposite_confirm_ns'] == sunday)


@pytest.mark.parametrize('kind', ['future_ATR', 'negative_ATR_clock', 'pre_fit_SCORE', 'bad_source', 'zero_q90'])
def test_causal_threshold_source_and_scale_fail_closed(kind):
    a = stream_fixture()
    if kind == 'future_ATR': a['atr_available_ns'][0, 0] += e.TICK
    elif kind == 'negative_ATR_clock': a['atr_available_ns'][0, 0] = -1
    elif kind == 'pre_fit_SCORE':
        doc = a['fit_levels_document']; doc['fit_cutoff_ns'] = BASE + e.TICK; doc['original_population']['upper_ns'] = BASE + e.TICK
        a['fit_levels_document'] = e._seal({k: v for k, v in doc.items() if k != 'contract_sha256'})
    elif kind == 'bad_source': a['source_binding']['native_manifest']['sha256'] = 'b' * 64
    else:
        doc = a['fit_levels_document']; values = np.asarray(doc['levels_atr']); values[0, 0, 3] = 0.
        doc['levels_atr'] = values.tolist(); doc['levels_array_sha256'] = e.readout.metrics.digest(values)
        a['fit_levels_document'] = e._seal({k: v for k, v in doc.items() if k != 'contract_sha256'})
    with pytest.raises(ValueError): e.stream_close_legs(**a)


def test_missing_q90_retains_the_scale_as_unknown_without_fallback():
    a = stream_fixture(); doc = a['fit_levels_document']; known = np.asarray(doc['level_known']); values = np.asarray(doc['levels_atr'])
    known[3, 1] = False; values[3, 1] = np.nan
    doc['level_known'] = known.tolist(); doc['levels_atr'][3][1] = [None] * 4
    doc['level_known_sha256'] = e.readout.metrics.digest(known); doc['levels_array_sha256'] = e.readout.metrics.digest(values)
    a['fit_levels_document'] = e._seal({k: v for k, v in doc.items() if k != 'contract_sha256'})
    x = e.stream_close_legs(**a)
    assert set(x['per_scale']) == set(e.TF) and not x['per_scale']['H4']['scale_supported']
    assert x['per_scale']['H4']['unsupported_scale_rows'] == 8 and not np.any(x['legs']['scale'] == 3)


def test_stream_state_is_exact_and_finished_tail_cannot_be_silently_extended():
    a = stream_fixture(); first = slice_stream(a, 0, 3); first['finish'] = False; x = e.stream_close_legs(**first)
    nxt = slice_stream(a, 3, 8); nxt['state'] = copy.deepcopy(x['state']); nxt['state']['variants'][0]['mode'] = -1
    with pytest.raises(ValueError, match='EXACT_CONTINUING_STATE'): e.stream_close_legs(**nxt)
    nxt['state'] = x['state']; done = e.stream_close_legs(**nxt)
    nxt['state'] = done['state']
    with pytest.raises(ValueError, match='EXACT_CONTINUING_STATE'): e.stream_close_legs(**nxt)


def test_bootstrap_both_conditions_are_unknown_not_if_order_selected():
    a = stream_fixture(); first = slice_stream(a, 0, 1); first['finish'] = False; state = e.stream_close_legs(**first)['state']
    for v in state['variants']:
        v['low']['price'] = 98.; v['high']['price'] = 102.
    state['state_sha256'] = e._sha({k: v for k, v in state.items() if k != 'state_sha256'})
    nxt = slice_stream(a, 1, 2); nxt['mid_close'][0] = 100.; nxt['state'] = state
    x = e.stream_close_legs(**nxt)
    assert all(v['bootstrap_ambiguities'] == 1 for v in x['per_scale'].values())
    assert np.all(x['legs'][x['legs']['status'] == 5]['direction'] == 0) and len(x['confirmations']) == 0


def test_HLC_bounds_exclude_origin_bar_and_keep_unknown_separate():
    a = stream_fixture(); episode = e.stream_close_legs(**a); c = a['mid_close']
    ohlc = np.column_stack((c, c+.5, c-.5, c)); ohlc[2, 1:3] = [1000., 1.]
    args = dict(episode_result=episode, close_ns=a['close_ns'], source_rows=a['source_rows'], mid_ohlc=ohlc,
        hlc_observed=np.ones(8, bool), source_binding=a['source_binding'], max_source_rows=8, max_legs=100)
    x = e.episode_hlc_bounds(**args); down = (episode['legs']['status'] == 0) & (episode['legs']['direction'] == -1)
    assert x['complete_close_legs'] == x['known_HLC_bounds'] == 10
    assert np.all(x['arrays']['mae_price'][down] == 0.)
    assert np.all(x['arrays']['mfe_price'][down] == 5.5)
    args['hlc_observed'][3] = False; x = e.episode_hlc_bounds(**args)
    assert not x['HLC_bounds_known'][down].any() and np.all(x['arrays']['signed_close_leg_price'][down] == 5.)
    assert not x['fills_or_all_in_net_proven']


def association_fixture():
    a = stream_fixture(); episode = e.stream_close_legs(**a); issue_rows = np.array([1, 2, 4]); issue = a['close_ns'][issue_rows]
    n = len(issue); shape = (n, 5, 2, 4); spec = e.issue_path_contract()
    endpoint = issue[:, None] + np.asarray(spec['horizon_minutes'], np.int64)[None] * 60_000_000_000
    ev = {k: np.zeros(shape, bool) for k in ['hit', 'hit_known', 'first_hit_bar_known']}
    for k in ['first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'first_observed_hit_source_row', 'right_censor_ns', 'event_available_ns']: ev[k] = np.full(shape, -1, np.int64)
    ev['censor_reason'] = np.full(shape, 3, np.int8); ev['opposite_hit_order_code'] = np.full((n, 5, 4), -1, np.int8)
    ev['levels_ref'] = ref('frozen_levels'); ev['fit_cutoff_ns'] = a['fit_levels_document']['fit_cutoff_ns']
    # H1 q90 only: source rows 3 belong to DOWN leg (2,4], row5 to UP leg (4,6].
    for i, side, hit_row in [(0, 0, 2), (0, 1, 3), (1, 1, 3), (2, 0, 5), (2, 1, 5)]:
        at = (i, 2, side, 3)
        for k in ['hit', 'hit_known', 'first_hit_bar_known']: ev[k][at] = True
        ev['first_hit_interval_lower_ns'][at] = a['close_ns'][hit_row] - e.TICK
        ev['first_hit_interval_upper_ns'][at] = ev['event_available_ns'][at] = a['close_ns'][hit_row]
        ev['first_observed_hit_source_row'][at] = hit_row; ev['censor_reason'][at] = 0
    ev['opposite_hit_order_code'][0, 2, 3] = 1; ev['opposite_hit_order_code'][2, 2, 3] = 3
    p = {'issue_path_contract': spec, 'issue_ns': issue, 'source_ref': ref('native_manifest'), 'events': ev,
        'endpoint_ns': endpoint, 'path_mature': endpoint < a['read_end_exclusive_ns'],
        'path_observed': np.zeros((n, 5), bool), 'terminal_observed': np.zeros((n, 5), bool)}
    for k in ['peak_source_row', 'peak_bar_start_ns', 'peak_available_ns']: p[k] = np.full((n, 5, 2), -1, np.int64)
    z = np.full((n, 40), np.nan, np.float64); valid = np.zeros((n, 40), bool)
    z[:, 23] = [0., -1., 1.]; valid[:, 23] = True; z[2, 19] = 0.; valid[2, 19] = True
    return dict(episode_result=episode, issue_ns=issue, forecast_asof_ns=issue.copy(), event_logits=z, prediction_valid=valid,
        event_names=tuple('hit.'+tf+'.'+side+'.'+level for tf in e.TF for side in e.readout.SIDES for level in spec['event_level_names']),
        target_packet=p, fit_levels_document=a['fit_levels_document'], fold_id='F3', population_role='SCORE',
        fold_upper_ns=a['read_end_exclusive_ns'], frozen_rule_binding={'plan': ref('fixed_plan'), 'rule': e.readout.fixed_diagnostic_rule()}, max_rows=n, max_legs=100)


def test_complete_leg_denominator_includes_misses_and_before_after_are_separate():
    a = association_fixture(); x = e.associate_forecasts(**a)
    assert x['complete_legs_total'] == 10 and x['captured_before_origin'] == 1
    assert x['captured_only_at_or_after_origin'] == 1 and x['missed_or_unavailable_complete_legs'] == 8
    assert all(sum(c['all_issue_counts'].values()) == 3 for c in x['per_head'].values())
    curve = x['per_head']['H1.DOWN']['full_ranking_curve']
    assert curve['threshold_logit'].tolist() == [1., 0., -1.]
    assert curve['TP'].tolist() == [0, 1, 2] and curve['FP'].tolist() == [1, 1, 1]
    assert not curve['threshold_selection_performed'] and not x['economic_edge_proven']


def test_pivot_bar_overlap_does_not_count_as_inside_next_whole_leg():
    a = association_fixture(); ev = a['target_packet']['events']; at = (0, 2, 1, 3)
    ev['first_hit_interval_lower_ns'][at] = BASE + e.TICK
    ev['first_hit_interval_upper_ns'][at] = ev['event_available_ns'][at] = BASE + 2 * e.TICK
    ev['first_observed_hit_source_row'][at] = 2; ev['opposite_hit_order_code'][0, 2, 3] = 3
    x = e.associate_forecasts(**a)
    assert x['captured_before_origin'] == 0 and x['captured_only_at_or_after_origin'] == 1
    assert not x['row_ledger']['association_known'][0, 2, 1]


def test_no_valid_model_output_never_removes_complete_legs_or_invents_predictions():
    a = association_fixture(); a['prediction_valid'][:] = False; a['event_logits'][:] = np.nan
    x = e.associate_forecasts(**a)
    assert x['complete_legs_total'] == x['missed_or_unavailable_complete_legs'] == 10
    assert x['captured_before_origin'] == x['captured_only_at_or_after_origin'] == 0
    assert all(c['full_ranking_curve']['known_valid_rows'] == 0 for c in x['per_head'].values())


def test_episode_universe_and_leg_seal_cannot_change_silently():
    a = association_fixture(); a['episode_result']['legs'][0]['extreme_row'] += 1
    with pytest.raises(ValueError, match='BOUNDED_SEALED_LEGS'): e.associate_forecasts(**a)


@pytest.mark.parametrize('kind', ['unknown_close', 'zero_ATR'])
def test_unknown_close_or_degenerate_required_ATR_censors_instead_of_bridging(kind):
    a = stream_fixture()
    if kind == 'unknown_close':
        a['close_observed'][2] = False; a['mid_close'][2] = np.nan
    else:
        a['atr_asof'][2] = 0.
    x = e.stream_close_legs(**a); complete = x['legs'][x['legs']['status'] == 0]
    assert not np.any((complete['origin_row'] < 2) & (complete['extreme_row'] > 2))
    code = 6 if kind == 'unknown_close' else 3
    assert np.sum(x['legs']['status'] == code) == 5
    key = 'price_unknown_rows' if kind == 'unknown_close' else 'ATR_resets'
    assert all(v[key] == 1 for v in x['per_scale'].values())


def test_monotone_tail_does_not_become_a_completed_episode():
    a = stream_fixture(); a['mid_close'] = np.arange(100., 108., dtype=np.float64)
    x = e.stream_close_legs(**a)
    assert not np.any(x['legs']['status'] == 0)
    assert np.all(x['legs']['status'] == 4) and np.all(x['legs']['bootstrap'])
    assert len(x['legs']) == 5 and np.all(x['legs']['extreme_row'] == 7)


def test_forecast_cohort_left_truncation_stays_in_full_leg_denominator():
    a = association_fixture()
    for key in ['issue_ns', 'forecast_asof_ns', 'event_logits', 'prediction_valid']: a[key] = a[key][2:].copy()
    packet = a['target_packet']
    for key, value in list(packet.items()):
        if isinstance(value, np.ndarray): packet[key] = value[2:].copy()
    for key, value in list(packet['events'].items()):
        if isinstance(value, np.ndarray): packet['events'][key] = value[2:].copy()
    x = e.associate_forecasts(**a)
    assert x['complete_legs_total'] == 10 and sum(v['forecast_cohort_left_truncated'] for v in x['per_complete_leg']) == 5
    assert x['captured_before_origin'] == 0 and x['captured_only_at_or_after_origin'] == 1
    assert x['missed_or_unavailable_complete_legs'] == 9
