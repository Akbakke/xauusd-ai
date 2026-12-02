"""Predeclared close-confirmed price-leg evaluation; no IO, NN, fit or launch.

Future pivots are evaluation outcomes only. P(own issue-relative hit) is never
renamed P(whole episode). This owner creates no market-state label or trade rule.
"""
from __future__ import annotations
import copy
import hashlib
import json
import numpy as np
from gx1.audit import native_m5_price_path_readout_v1 as readout
from gx1.audit import native_m5_price_path_dataset_v1 as dataset
from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract, issue_path_excursion_bounds
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask

TF = tuple(dataset.TIMEFRAMES)
TICK = dataset.TICK_NS
STATUS = {0: 'COMPLETE', 1: 'LEFT_CENSORED_BOOTSTRAP', 2: 'GAP_CENSORED',
          3: 'ATR_CENSORED', 4: 'RIGHT_CENSORED_END', 5: 'BOOTSTRAP_AMBIGUOUS', 6: 'PRICE_UNKNOWN'}
LEG_DTYPE = np.dtype([('scale', 'i1'), ('direction', 'i1'), ('status', 'i1'), ('bootstrap', '?'),
    ('origin_row', '<i8'), ('extreme_row', '<i8'), ('origin_ns', '<i8'), ('extreme_ns', '<i8'),
    ('origin_price', '<f8'), ('extreme_price', '<f8'), ('origin_ATR', '<f8'), ('extreme_ATR', '<f8'),
    ('direction_confirm_ns', '<i8'), ('opposite_confirm_ns', '<i8'), ('censor_ns', '<i8'), ('episode_id', 'S64')])
CONFIRM_DTYPE = np.dtype([('scale', 'i1'), ('direction', 'i1'), ('close_ns', '<i8'), ('source_row', '<i8'),
    ('pivot_ns', '<i8'), ('pivot_row', '<i8'), ('pivot_price', '<f8'), ('pivot_ATR', '<f8'),
    ('q90_ATR_multiple', '<f8'), ('confirmation_close', '<f8')])


def _need(ok, reason):
    if not bool(ok): raise ValueError('NATIVE_CLOSE_EPISODE_' + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _seal(value):
    return {**value, 'contract_sha256': _sha(value)}


def episode_contract():
    return _seal({'schema_version': 'gx1_native_close_directional_change_episode_v1',
        'target_contract_sha256': issue_path_contract()['contract_sha256'], 'timeframes': list(TF),
        'price': 'observed native M5 mid close only', 'threshold': 'own frozen FIT q90 per TF and UP/DOWN side times causal ATR stored at running close extreme',
        'extreme_update': 'strict new close extreme only; exact price tie retains first timestamp/source row/ATR',
        'UP_confirmation': 'close minus stored trough close >= q90_UP times stored trough ATR',
        'DOWN_confirmation': 'stored peak close minus close >= q90_DOWN times stored peak ATR',
        'finalization': 'opposite close confirmation finalizes prior leg origin pivot to last running close extreme; next leg starts at that extreme',
        'bootstrap': 'neutral running high/low; first confirmed leg is left-censored; simultaneous bootstrap confirmations are unknown/reset, never if-order selection',
        'calendar': issue_path_contract()['closure_contract'],
        'gap': 'first missing expected-open M5 bar censors current fragment and resets; declared weekly closure alone does not reset',
        'ATR_unknown': 'no fallback at a required new extreme; censor/reset; an unchanged extreme retains its already observed ATR',
        'tail': 'unfinished last leg remains right-censored; chunk boundaries alone do not censor/reset',
        'SCORE_context': 'fixed FIT levels must already be available; stream cannot begin before own FIT cutoff',
        'FIT_context': 'retrospective label evaluation using own FIT-level definition; not historical online threshold availability',
        'HLC': 'separate existing excursion bounds on future bars after origin-close through extreme-close',
        'complete_episode_identity': 'fold, TF scale, direction, native origin source row, native extreme source row',
        'scale_selection': 'all five predeclared variants, no winner',
        'max_duration': None, 'stop_or_trade_rule': False, 'market_state_target_changed': False,
        'new_episode_NN': False, 'P_own_hit_is_P_episode': False, 'economic_edge_proven': False})


def _source(binding, native_ref):
    _need(type(binding) is dict and set(binding) == {'native_manifest', 'native_close_source', 'causal_ATR_source'}, 'SOURCE_ROLES')
    for value in binding.values(): readout._ref(value)
    _need(binding['native_manifest'] == native_ref, 'SAME_NATIVE_MANIFEST')


def _levels(document, fold_id):
    spec = issue_path_contract()
    _need(document['schema_version'] == dataset.SCHEMA + '_fit_levels'
        and document['fold_id'] == fold_id and fold_id in dataset.FOLDS
        and document['contract_sha256'] == _sha({k: v for k, v in document.items() if k != 'contract_sha256'})
        and document['target_contract_sha256'] == spec['contract_sha256']
        and document['timeframes'] == list(TF) and document['side_order'] == ['UP', 'DOWN']
        and document['level_names'] == spec['event_level_names']
        and document['quantiles'] == spec['event_quantiles'] and document['domain'] == 'strictly_positive_mfe_atr'
        and document['score_labels_used'] is False, 'OWN_FROZEN_LEVELS')
    values = np.asarray(document['levels_atr'], np.float64); known = np.asarray(document['level_known'])
    _need(values.shape == known.shape == (len(TF), 2, len(spec['event_level_names'])) and known.dtype == np.bool_
        and np.isfinite(values[known]).all() and np.all(values[known] > 0) and np.isnan(values[~known]).all()
        and readout.metrics.digest(values) == document['levels_array_sha256']
        and readout.metrics.digest(known) == document['level_known_sha256'], 'LEVEL_VALUES')
    q = spec['event_level_names'].index('q90')
    return values[:, :, q], known[:, :, q].all(axis=1)


def _point(ns, row, price, atr, available):
    valid = bool(np.isfinite(atr) and atr > 0)
    return {'ns': int(ns), 'row': int(row), 'price': float(price),
        'atr': float(atr) if valid else None, 'atr_available_ns': int(available) if valid else -1}


def _fresh_variant(supported):
    return {'supported': bool(supported), 'mode': 0, 'origin': None, 'extreme': None,
        'low': None, 'high': None, 'last': None, 'bootstrap': True, 'direction_confirm_ns': -1}


def _start(variant, point):
    _need(point['atr'] is not None, 'INITIAL_KNOWN_ATR')
    variant.update(mode=0, origin=point.copy(), extreme=None, low=point.copy(), high=point.copy(),
        last=point.copy(), bootstrap=True, direction_confirm_ns=-1)


def _gap(previous_ns, current_ns):
    if previous_ns < 0 or current_ns == previous_ns + TICK: return -1
    import pandas as pd
    starts = np.arange(previous_ns, current_ns - TICK, TICK, dtype=np.int64)
    missing = starts[~scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True))]
    return int(missing[0]) if len(missing) else -1


def stream_close_legs(*, close_ns, source_rows, mid_close, close_observed, atr_asof, atr_available_ns,
                      fit_levels_document, source_binding, fold_id, population_role,
                      read_end_exclusive_ns, max_rows, state=None, finish=False):
    """Continue one exact fold's five FSMs; caller owns raw-byte authentication.

    Input is native price history, not merely a model-ready sampled issue axis.
    Unknown initial context and open tails are retained as censored fragments.
    """
    readout._clock(close_ns, max_rows); n = len(close_ns); shape = (n, len(TF))
    readout._array(source_rows, (n,), np.int64, 'SOURCE_ROWS')
    readout._array(mid_close, (n,), np.float64, 'MID_CLOSE')
    readout._array(close_observed, (n,), np.bool_, 'CLOSE_OBSERVED')
    readout._array(atr_asof, shape, np.float64, 'ATR_AXIS'); readout._array(atr_available_ns, shape, np.int64, 'ATR_CLOCK')
    _need(np.all(source_rows >= 0) and np.all(np.diff(source_rows) > 0)
        and np.isfinite(mid_close[close_observed]).all() and np.all(mid_close[close_observed] > 0)
        and np.isnan(mid_close[~close_observed]).all() and not np.isinf(atr_asof).any(), 'OBSERVATION_DOMAINS')
    finite_atr = np.isfinite(atr_asof)
    _need(np.all(atr_asof[finite_atr] >= 0) and np.all(atr_available_ns[finite_atr] >= 0)
        and np.all(atr_available_ns[finite_atr] <= np.broadcast_to(close_ns[:, None], shape)[finite_atr])
        and np.all(atr_available_ns[~finite_atr] == -1), 'CAUSAL_ATR')
    q90, supported = _levels(fit_levels_document, fold_id)
    _source(source_binding, fit_levels_document['native_source_ref'])
    cutoff = fit_levels_document['fit_cutoff_ns']
    _need(type(cutoff) is int and cutoff > 0 and cutoff == fit_levels_document['original_population']['upper_ns']
        and cutoff % TICK == 0 and population_role in ('FIT', 'SCORE')
        and type(read_end_exclusive_ns) is int and read_end_exclusive_ns % TICK == 0
        and int(close_ns[-1]) < read_end_exclusive_ns <= dataset.CUTOFF_NS
        and type(finish) is bool, 'EVALUATION_SCOPE')
    if population_role == 'SCORE': _need(np.all(close_ns >= cutoff) and read_end_exclusive_ns > cutoff, 'CAUSAL_SCORE_THRESHOLD_CONTEXT')
    else: _need(read_end_exclusive_ns == cutoff
        and np.all(close_ns >= fit_levels_document['original_population']['lower_ns']), 'OWN_FIT_LABEL_CONTEXT')
    identity = {'contract_sha256': episode_contract()['contract_sha256'], 'fold_id': fold_id,
        'population_role': population_role, 'read_end_exclusive_ns': read_end_exclusive_ns,
        'levels_contract_sha256': fit_levels_document['contract_sha256'], 'source_binding': source_binding}
    if state is None:
        current = {'schema_version': 'gx1_close_episode_stream_state_v1', 'identity': copy.deepcopy(identity),
            'first_context_ns': int(close_ns[0]), 'last_close_ns': -1, 'last_source_row': -1, 'processed_rows': 0,
            'finished': False, 'variants': [_fresh_variant(value) for value in supported]}
    else:
        _need(type(state) is dict and state['state_sha256'] == _sha({k: v for k, v in state.items() if k != 'state_sha256'})
            and state['identity'] == identity and state['finished'] is False, 'EXACT_CONTINUING_STATE')
        _need(len(state['variants']) == len(TF) and all(type(v['mode']) is int and v['mode'] in (-1, 0, 1)
            and type(v['supported']) is bool and v['supported'] == bool(supported[h])
            and type(v['bootstrap']) is bool for h, v in enumerate(state['variants'])), 'VALID_FSM_MODES')
        current = copy.deepcopy({k: v for k, v in state.items() if k != 'state_sha256'})
        _need(int(close_ns[0]) > current['last_close_ns'] and int(source_rows[0]) > current['last_source_row'], 'NO_REPEATED_STREAM_ROWS')
    records, confirmations = [], []
    counts = [{'gap_resets': 0, 'ATR_resets': 0, 'price_unknown_rows': 0, 'bootstrap_ambiguities': 0,
               'unsupported_scale_rows': n if not supported[h] else 0} for h in range(len(TF))]
    def record(h, status, censor_ns=-1, opposite_ns=-1):
        v = current['variants'][h]
        if v['origin'] is None: return
        origin = v['origin']; extreme = v['extreme'] if v['mode'] else v['last']
        final_status = 1 if status == 0 and v['bootstrap'] else status
        key = [fold_id, TF[h], v['mode'], origin['row'], extreme['row']]
        if final_status != 0: key += [final_status, censor_ns, opposite_ns]
        records.append((h, v['mode'], final_status, v['bootstrap'], origin['row'], extreme['row'],
            origin['ns'], extreme['ns'], origin['price'], extreme['price'],
            np.nan if origin['atr'] is None else origin['atr'], np.nan if extreme['atr'] is None else extreme['atr'],
            v['direction_confirm_ns'], opposite_ns, censor_ns, _sha(key).encode()))
    def reset(h): current['variants'][h] = _fresh_variant(supported[h])
    def confirm(h, direction, point, pivot):
        confirmations.append((h, direction, point['ns'], point['row'], pivot['ns'], pivot['row'],
            pivot['price'], pivot['atr'], q90[h, 0 if direction == 1 else 1], point['price']))
    for i, ns in enumerate(close_ns):
        missing = _gap(current['last_close_ns'], int(ns))
        for h in range(len(TF)):
            if not supported[h]: continue
            v = current['variants'][h]
            if missing >= 0:
                record(h, 2, missing); reset(h); v = current['variants'][h]; counts[h]['gap_resets'] += 1
            if not close_observed[i]:
                record(h, 6, int(ns) - TICK); reset(h); counts[h]['price_unknown_rows'] += 1; continue
            point = _point(ns, source_rows[i], mid_close[i], atr_asof[i, h], atr_available_ns[i, h])
            if v['origin'] is None:
                if point['atr'] is not None: _start(v, point)
                else: counts[h]['ATR_resets'] += 1
                continue
            v['last'] = point.copy(); price = point['price']
            if v['mode'] == 0:
                up = price - v['low']['price'] >= q90[h, 0] * v['low']['atr']
                down = v['high']['price'] - price >= q90[h, 1] * v['high']['atr']
                if up and down:
                    record(h, 5, point['ns']); reset(h); counts[h]['bootstrap_ambiguities'] += 1
                    if point['atr'] is not None: _start(current['variants'][h], point)
                    continue
                if up or down:
                    direction = 1 if up else -1; pivot = v['low'] if up else v['high']
                    confirm(h, direction, point, pivot)
                    v.update(mode=direction, origin=pivot.copy(), extreme=point.copy(), direction_confirm_ns=point['ns'])
                    if point['atr'] is None: record(h, 3, point['ns']); reset(h); counts[h]['ATR_resets'] += 1
                elif price < v['low']['price'] or price > v['high']['price']:
                    if point['atr'] is None:
                        record(h, 3, point['ns']); reset(h); counts[h]['ATR_resets'] += 1
                    else:
                        if price < v['low']['price']: v['low'] = point.copy()
                        if price > v['high']['price']: v['high'] = point.copy()
            else:
                direction = v['mode']; extreme = v['extreme']
                new_extreme = price > extreme['price'] if direction == 1 else price < extreme['price']
                if new_extreme:
                    v['extreme'] = point.copy()
                    if point['atr'] is None: record(h, 3, point['ns']); reset(h); counts[h]['ATR_resets'] += 1
                    continue
                reverse = extreme['price'] - price >= q90[h, 1] * extreme['atr'] if direction == 1 else price - extreme['price'] >= q90[h, 0] * extreme['atr']
                if reverse:
                    record(h, 0, opposite_ns=point['ns']); confirm(h, -direction, point, extreme)
                    v.update(mode=-direction, origin=extreme.copy(), extreme=point.copy(), bootstrap=False, direction_confirm_ns=point['ns'])
                    if point['atr'] is None: record(h, 3, point['ns']); reset(h); counts[h]['ATR_resets'] += 1
        current['last_close_ns'] = int(ns); current['last_source_row'] = int(source_rows[i]); current['processed_rows'] += 1
    if finish:
        for h in range(len(TF)):
            if supported[h]: record(h, 4, current['last_close_ns'])
        current['finished'] = True
    current['state_sha256'] = _sha(current)
    legs = np.asarray(records, dtype=LEG_DTYPE); events = np.asarray(confirmations, dtype=CONFIRM_DTYPE)
    summary = {tf: {'scale_supported': bool(supported[h]), **counts[h],
        'new_fragment_status_counts': {label: int(((legs['scale'] == h) & (legs['status'] == code)).sum()) for code, label in STATUS.items()},
        'new_confirmations': int((events['scale'] == h).sum())} for h, tf in enumerate(TF)}
    return {'schema_version': 'gx1_native_close_episode_stream_result_v1', 'contract': episode_contract(),
        'identity': identity, 'first_context_ns': current['first_context_ns'], 'legs': legs, 'confirmations': events,
        'legs_sha256': readout.metrics.digest(legs), 'confirmations_sha256': readout.metrics.digest(events),
        'state': current, 'per_scale': summary, 'input_close_rows': n,
        'known_close_rows': int(close_observed.sum()), 'unknown_close_rows': int((~close_observed).sum()), 'source_provenance': 'caller authenticates native close/ATR bytes and complete source axis',
        'scope': 'closed-close directional-change evaluation only; no market-state relabel, episode NN, winner, stop, max duration or realized economics'}



def _validated_legs(result, max_legs):
    legs = result['legs']
    _need(result['contract'] == episode_contract() and result['identity']['contract_sha256'] == episode_contract()['contract_sha256']
        and isinstance(legs, np.ndarray) and legs.dtype == LEG_DTYPE and type(max_legs) is int
        and 0 <= len(legs) <= max_legs and result['legs_sha256'] == readout.metrics.digest(legs)
        and np.isin(legs['status'], tuple(STATUS)).all() and np.isin(legs['direction'], (-1, 0, 1)).all()
        and np.all((legs['scale'] >= 0) & (legs['scale'] < len(TF))), 'BOUNDED_SEALED_LEGS')
    for leg in legs[legs['status'] == 0]:
        key = [result['identity']['fold_id'], TF[int(leg['scale'])], int(leg['direction']), int(leg['origin_row']), int(leg['extreme_row'])]
        _need(not leg['bootstrap'] and leg['direction'] in (-1, 1)
            and leg['origin_row'] < leg['extreme_row'] and leg['origin_ns'] < leg['extreme_ns']
            and leg['origin_ns'] < leg['direction_confirm_ns'] <= leg['extreme_ns'] < leg['opposite_confirm_ns']
            and leg['censor_ns'] == -1 and leg['direction'] * (leg['extreme_price'] - leg['origin_price']) > 0
            and np.isfinite([leg['origin_ATR'], leg['extreme_ATR']]).all()
            and leg['origin_ATR'] > 0 and leg['extreme_ATR'] > 0 and leg['episode_id'] == _sha(key).encode(), 'COMPLETE_LEG_IDENTITY')
    return legs


def episode_hlc_bounds(*, episode_result, close_ns, source_rows, mid_ohlc, hlc_observed,
                       source_binding, max_source_rows, max_legs):
    """Separate observed HLC bounds; origin bar H/L is deliberately excluded."""
    import pandas as pd
    readout._clock(close_ns, max_source_rows); n = len(close_ns)
    readout._array(source_rows, (n,), np.int64, 'HLC_SOURCE_AXIS'); readout._array(mid_ohlc, (n, 4), np.float64, 'HLC_VALUES')
    readout._array(hlc_observed, (n,), np.bool_, 'HLC_OBSERVED')
    _need(source_binding == episode_result['identity']['source_binding'] and np.all(np.diff(source_rows) > 0), 'SAME_HLC_SOURCE')
    legs = _validated_legs(episode_result, max_legs)
    complete = legs['status'] == 0; known = np.zeros(len(legs), bool)
    out = {k: np.full(len(legs), np.nan, np.float64) for k in ['signed_close_leg_price', 'signed_close_leg_bps',
        'signed_close_leg_origin_ATR', 'mfe_price', 'mae_price', 'pre_mfe_mae_lower_price', 'pre_mfe_mae_upper_price']}
    for i in np.flatnonzero(complete):
        leg = legs[i]; a, b = np.searchsorted(source_rows, [leg['origin_row'], leg['extreme_row']])
        _need(b < n and a < b and source_rows[a] == leg['origin_row'] and source_rows[b] == leg['extreme_row']
            and close_ns[a] == leg['origin_ns'] and close_ns[b] == leg['extreme_ns']
            and mid_ohlc[a, 3] == leg['origin_price'] and mid_ohlc[b, 3] == leg['extreme_price'], 'EXACT_HLC_PIVOT_JOIN')
        size = int(leg['direction']) * float(leg['extreme_price'] - leg['origin_price'])
        out['signed_close_leg_price'][i] = size; out['signed_close_leg_bps'][i] = 10000. * size / float(leg['origin_price'])
        out['signed_close_leg_origin_ATR'][i] = size / float(leg['origin_ATR'])
        starts = np.arange(leg['origin_ns'], leg['extreme_ns'], TICK, dtype=np.int64)
        expected_close = starts[~scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True))] + TICK
        if not np.array_equal(close_ns[a+1:b+1], expected_close) or not hlc_observed[a+1:b+1].all(): continue
        prices = np.ascontiguousarray(mid_ohlc[a+1:b+1]); direction = int(leg['direction']); reference = float(leg['origin_price'])
        facts = issue_path_excursion_bounds(prices, reference, direction=direction)
        for key in ['mfe_price', 'pre_mfe_mae_lower_price', 'pre_mfe_mae_upper_price']: out[key][i] = facts[key]
        adverse = reference - prices[:, 2] if direction == 1 else prices[:, 1] - reference
        out['mae_price'][i] = max(0., float(adverse.max())); known[i] = True
    return {'schema_version': 'gx1_native_close_episode_separate_HLC_bounds_v1', 'arrays': out,
        'HLC_bounds_known': known, 'complete_close_legs': int(complete.sum()), 'known_HLC_bounds': int(known.sum()),
        'legs_sha256': episode_result['legs_sha256'], 'source_binding': source_binding,
        'HLC_role': 'separate observed excursions after origin-close; does not redefine the close episode or infer same-bar extrema order',
        'fills_or_all_in_net_proven': False, 'economic_edge_proven': False}


def _ranking(logits, labels):
    n = len(labels); positive = int(labels.sum()); negative = n - positive
    order = np.argsort(-logits, kind='stable'); z, y = logits[order], labels[order]
    ends = np.r_[np.flatnonzero(z[1:] != z[:-1]) + 1, n] if n else np.empty(0, np.int64)
    tp = np.cumsum(y, dtype=np.int64)[ends - 1] if n else np.empty(0, np.int64)
    fp = ends - tp
    return {'known_valid_rows': n, 'positive_associations': positive, 'negative_associations': negative,
        'AUC_descriptive': readout.metrics.exact_auc(logits, labels),
        'all_negative_point': {'TP': 0, 'FP': 0, 'FN': positive, 'TN': negative},
        'threshold_logit': z[ends - 1] if n else np.empty(0, np.float64),
        'TP': tp, 'FP': fp, 'FN': positive - tp, 'TN': negative - fp,
        'threshold_selection_performed': False, 'truth_scope': 'own first-hit association with a completed leg, not calibrated P(episode)'}


def associate_forecasts(*, episode_result, issue_ns, forecast_asof_ns, event_logits, prediction_valid,
                        event_names, target_packet, fit_levels_document, fold_id, population_role,
                        fold_upper_ns, frozen_rule_binding, max_rows, max_legs):
    """q90 association only: full legs are never selected by model confidence/hits."""
    validated = readout.review_event_capture(issue_ns=issue_ns, forecast_asof_ns=forecast_asof_ns,
        event_logits=event_logits, prediction_valid=prediction_valid, event_names=event_names,
        target_packet=target_packet, fit_levels_document=fit_levels_document, fold_id=fold_id,
        fold_upper_ns=fold_upper_ns, population_role=population_role, frozen_rule_binding=frozen_rule_binding,
        max_rows=max_rows, include_group_records=False)
    identity = episode_result['identity']; legs = _validated_legs(episode_result, max_legs)
    _need(identity['fold_id'] == fold_id and identity['population_role'] == population_role
        and identity['levels_contract_sha256'] == fit_levels_document['contract_sha256']
        and identity['read_end_exclusive_ns'] == fold_upper_ns
        and identity['source_binding']['native_manifest'] == target_packet['source_ref']
        and legs.dtype == LEG_DTYPE and type(max_legs) is int and len(legs) <= max_legs
        and episode_result['legs_sha256'] == readout.metrics.digest(legs), 'SAME_EPISODE_UNIVERSE')
    n = len(issue_ns); q = issue_path_contract()['event_level_names'].index('q90'); ev = target_packet['events']
    assigned = np.full((n, len(TF), 2), -1, np.int64); assoc_known = np.zeros_like(assigned, bool)
    assoc_positive = np.zeros_like(assigned, bool); phase = np.full_like(assigned, -1, np.int8)
    per_head = {}; per_leg = []
    for h, tf in enumerate(TF):
        ids = np.flatnonzero((legs['scale'] == h) & (legs['status'] == 0))
        ids = ids[np.argsort(legs['origin_ns'][ids], kind='stable')]
        _need(not len(ids) or np.all(legs['extreme_ns'][ids[:-1]] <= legs['origin_ns'][ids[1:]]), 'NONOVERLAPPING_COMPLETE_LEGS')
        for side, direction in [(0, 1), (1, -1)]:
            col = h * 8 + side * 4 + q; z = event_logits[:, col]; valid = prediction_valid[:, col]
            event_known = ev['hit_known'][:, h, side, q]; hit = ev['hit'][:, h, side, q]
            first = ev['first_hit_bar_known'][:, h, side, q]; lo = ev['first_hit_interval_lower_ns'][:, h, side, q]
            hi = ev['first_hit_interval_upper_ns'][:, h, side, q]; row = ev['first_observed_hit_source_row'][:, h, side, q]
            known = event_known & ~hit; positive = np.zeros(n, bool)
            if len(ids):
                at = np.searchsorted(legs['origin_ns'][ids], lo, side='right') - 1
                inside = first & (at >= 0)
                chosen = ids[np.maximum(at, 0)]
                inside &= hi <= legs['extreme_ns'][chosen]
                _need(np.all((row[inside] > legs['origin_row'][chosen[inside]]) & (row[inside] <= legs['extreme_row'][chosen[inside]])), 'FIRST_HIT_ROW_INSIDE_LEG')
                known |= inside; positive = inside & (legs['direction'][chosen] == direction)
                assigned[positive, h, side] = chosen[positive]
                phase[positive, h, side] = np.where(issue_ns[positive] < legs['origin_ns'][chosen[positive]], 0, 1)
            assoc_known[:, h, side] = known; assoc_positive[:, h, side] = positive
            predicted = valid & (z >= 0)
            counts = {pname + '__' + yname: int((pmask & ymask).sum())
                for pname, pmask in [('event', predicted), ('non_event', valid & ~predicted), ('unavailable', ~valid)]
                for yname, ymask in [('associated', known & positive), ('not_associated', known & ~positive), ('unknown', ~known)]}
            _need(sum(counts.values()) == n, 'ALL_FORECAST_ROWS_ACCOUNTED')
            rank = known & valid
            per_head[tf + '.' + readout.SIDES[side]] = {'all_issue_counts': counts,
                'full_ranking_curve': _ranking(z[rank], positive[rank]),
                'fixed_logit_zero': {'TP': int((predicted & positive).sum()), 'FP': int((predicted & known & ~positive).sum()),
                    'FN': int((valid & ~predicted & positive).sum()), 'TN': int((valid & ~predicted & known & ~positive).sum())}}
            for leg_index in ids[legs['direction'][ids] == direction]:
                leg = legs[leg_index]; associated = positive & (assigned[:, h, side] == leg_index)
                before = associated & predicted & (issue_ns < leg['origin_ns']); after = associated & predicted & ~before
                selected = np.flatnonzero(before | after)
                first_signal = int(selected[0]) if len(selected) else -1
                overlap = (issue_ns < leg['extreme_ns']) & (target_packet['endpoint_ns'][:, h] > leg['origin_ns'])
                per_leg.append({'episode_id': leg['episode_id'].decode(), 'scale': tf, 'direction': readout.SIDES[side],
                    'origin_ns': int(leg['origin_ns']), 'extreme_ns': int(leg['extreme_ns']),
                    'forecast_cohort_left_truncated': bool(leg['origin_ns'] < issue_ns[0]),
                    'complete_leg_denominator_member': True, 'captured_before_origin': bool(before.any()),
                    'captured_only_at_or_after_origin': bool(not before.any() and after.any()),
                    'missed_or_unavailable': bool(not len(selected)), 'available_outputs_in_issued_window_overlap': int((valid & overlap).sum()),
                    'issued_window_overlap_rows': int(overlap.sum()), 'qualifying_own_first_hits': int(associated.sum()),
                    'before_origin_positive_forecasts': int(before.sum()), 'at_or_after_origin_positive_forecasts': int(after.sum()),
                    'first_credited_forecast_asof_ns': int(issue_ns[first_signal]) if first_signal >= 0 else -1,
                    'lead_to_origin_ns': int(leg['origin_ns'] - issue_ns[first_signal]) if first_signal >= 0 else None,
                    'lead_to_extreme_ns': int(leg['extreme_ns'] - issue_ns[first_signal]) if first_signal >= 0 else None,
                    'credited_hit_lower_ns': int(lo[first_signal]) if first_signal >= 0 else -1,
                    'credited_hit_upper_ns': int(hi[first_signal]) if first_signal >= 0 else -1})
    complete = int((legs['status'] == 0).sum())
    _need(len(per_leg) == complete, 'ALL_COMPLETE_LEGS_INCLUDED')
    return {'schema_version': 'gx1_native_close_episode_own_hit_association_v1', 'identity': identity,
        'complete_legs_total': complete, 'noncomplete_fragments_total': len(legs) - complete,
        'captured_before_origin': sum(x['captured_before_origin'] for x in per_leg),
        'captured_only_at_or_after_origin': sum(x['captured_only_at_or_after_origin'] for x in per_leg),
        'missed_or_unavailable_complete_legs': sum(x['missed_or_unavailable'] for x in per_leg),
        'per_complete_leg': per_leg, 'per_head': per_head,
        'row_ledger': {'assigned_leg_index': assigned, 'association_known': assoc_known,
            'association_positive': assoc_positive, 'phase_before0_after1': phase},
        'own_event_readout_issue_sha256': validated['issue_ns_sha256'], 'episode_legs_sha256': episode_result['legs_sha256'],
        'frozen_diagnostic_rule': frozen_rule_binding, 'all_scales_reported_no_winner': True,
        'selection_scope': 'all complete legs, including zero forecasts/zero qualifying hits; unknown source/episode regions remain unknown',
        'probability_scope': 'P(own hit) is not P(episode); full ranking is descriptive association only, no selected cut or probability reinterpretation',
        'new_episode_NN': False, 'market_state_target_changed': False, 'economic_edge_proven': False, 'trading_authority': False}
