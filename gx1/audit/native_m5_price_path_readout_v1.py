"""Bounded supplied-array readouts; no file IO, constructor, fit, CLI or launch.

Hit-bar/peak/endpoint groups are observation identities, not price episodes.
Quote-side paths are hypothetical marks, never fills or all-in net economics.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import PurePosixPath
import re
import numpy as np
from gx1.audit import native_ta_feature_evidence_v1 as evidence
from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as metrics

TF = evidence.TIMEFRAMES
TICK_NS = evidence.TICK_NS
SIDES = ('UP', 'DOWN')
PROFILE_NAMES = ('raw_C', 'raw_O', 'calibrated_O', 'pooled')


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_PATH_READOUT_' + reason)


def _ref(value):
    _need(type(value) is dict and set(value) == {'path', 'sha256'}, 'TYPEDREF')
    p, h = value['path'], value['sha256']
    _need(type(p) is str and PurePosixPath(p).is_absolute() and str(PurePosixPath(p)) == p
        and '..' not in PurePosixPath(p).parts and type(h) is str
        and re.fullmatch('[0-9a-f]{64}', h) is not None, 'TYPEDREF')
    return dict(value)


def _clock(issue_ns, max_rows):
    _need(type(max_rows) is int and max_rows > 0 and isinstance(issue_ns, np.ndarray)
        and issue_ns.dtype == np.int64 and issue_ns.ndim == 1 and 0 < len(issue_ns) <= max_rows
        and np.all(issue_ns > 0) and np.all(issue_ns % TICK_NS == 0)
        and np.all(np.diff(issue_ns) > 0), 'BOUNDED_ISSUE_CLOCK')


def _array(value, shape, dtype, name):
    _need(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype, name)
    return value


def _scopes():
    return {'trained_timing_model': False, 'whole_episode_capture_proven': False,
        'trading_authority': False, 'economic_edge_proven': False,
        'online_timeliness_proven': False}


def causal_calendar_strata(*, issue_ns, volatility, volatility_available_ns,
                           volatility_edges, volatility_edges_binding, max_rows):
    """UTC calendar/session owner and explicit own-FIT volatility bins; no fit.

    Volatility units/source and previous FIT edge bytes are caller-authenticated.
    Missing/zero volatility remain separate strata, never ordinary low volatility.
    """
    import pandas as pd
    from gx1.time.session_detector import get_session_id_vectorized, SESSION_ID_INV
    _clock(issue_ns, max_rows); shape = (len(issue_ns), len(TF))
    _array(volatility, shape, np.float64, 'VOLATILITY_AXIS')
    _array(volatility_available_ns, shape, np.int64, 'VOLATILITY_AVAILABILITY_AXIS')
    b = volatility_edges_binding
    _need(type(b) is dict and set(b) == {'source_ref', 'fit_cutoff_ns', 'units', 'edges_sha256'}
        and type(b['fit_cutoff_ns']) is int and b['fit_cutoff_ns'] % TICK_NS == 0
        and 0 < b['fit_cutoff_ns'] <= int(issue_ns.min())
        and type(b['units']) is str and bool(b['units']), 'OWN_FIT_VOLATILITY_BINDING')
    _ref(b['source_ref'])
    _need(type(volatility_edges) is dict and set(volatility_edges) == set(TF), 'VOLATILITY_EDGES')
    h = hashlib.sha256()
    for tf in TF:
        z = volatility_edges[tf]
        _need(isinstance(z, np.ndarray) and z.dtype == np.float64 and z.ndim == 1 and len(z) > 0
            and np.isfinite(z).all() and np.all(z >= 0) and np.all(np.diff(z) >= 0), 'FIT_EDGES:' + tf)
        h.update(tf.encode()); h.update(z.tobytes())
    _need(h.hexdigest() == b['edges_sha256'], 'FIT_EDGES_SHA')
    known = np.isfinite(volatility) & (volatility_available_ns >= 0)
    _need(np.array_equal(np.isfinite(volatility), volatility_available_ns >= 0)
        and np.isnan(volatility[~known]).all() and np.all(volatility_available_ns[~known] == -1)
        and np.all(volatility[known] >= 0)
        and np.all(volatility_available_ns[known] <= np.broadcast_to(issue_ns[:, None], shape)[known]),
        'VOLATILITY_CAUSAL_AVAILABILITY')
    dt = issue_ns.astype('datetime64[ns]'); hours = (dt.astype('datetime64[h]').astype(np.int64) % 24)
    weekdays = (dt.astype('datetime64[D]').astype(np.int64) + 3) % 7
    sessions = np.asarray(get_session_id_vectorized(pd.to_datetime(issue_ns, utc=True)), np.int64)
    def broadcast(v): return np.broadcast_to(v[:, None], shape).copy()
    strata = {'UTC_hour_' + str(k): broadcast(hours == k) for k in range(24)}
    strata.update({'UTC_weekday_' + str(k): broadcast(weekdays == k) for k in range(7)})
    strata.update({'session_' + label: broadcast(sessions == k) for k, label in SESSION_ID_INV.items()})
    strata['volatility_missing'] = ~known
    strata['volatility_zero_degenerate'] = known & (volatility == 0)
    support = {}
    for j, tf in enumerate(TF):
        edges = volatility_edges[tf]; positive = known[:, j] & (volatility[:, j] > 0)
        for i in range(len(edges) + 1):
            take = positive.copy()
            if i: take &= volatility[:, j] >= edges[i - 1]
            if i < len(edges): take &= volatility[:, j] < edges[i]
            mask = np.zeros(shape, bool); mask[:, j] = take
            strata['volatility.' + tf + '.bin_' + str(i)] = mask
        support[tf] = {'known_positive': int(positive.sum()), 'zero': int((known[:, j] & ~positive).sum()),
            'unknown': int((~known[:, j]).sum())}
    return {'strata': strata, 'metadata': {'clock': 'known_UTC_issue_timestamp',
        'session_owner': 'gx1.time.session_detector.get_session_id_vectorized',
        'volatility_edges_binding': b, 'volatility_support': support,
        'selection_scope': 'causal pre-outcome strata; no score-selected bins or calendar tradeability claim'}}


def review_frozen_oof_profiles(*, fold_id, profiles, profile_bindings, truth, masks, issue_ns,
                              prior, target_start_ns, target_validity_ns, fold_upper_ns,
                              target_contract, target_observation_certificate_ref,
                              lead_edges_ns, causal_strata, strata_metadata, max_rows):
    """All four fixed historical profiles; no winner, threshold or refit."""
    _clock(issue_ns, max_rows)
    _need(fold_id in ('F3', 'F4') and type(profiles) is dict and set(profiles) == set(PROFILE_NAMES)
        and type(profile_bindings) is dict and set(profile_bindings) == set(PROFILE_NAMES), 'EXACT_FROZEN_PROFILES')
    for binding in profile_bindings.values(): _ref(binding)
    shared = dict(truth=truth, masks=masks, issue_ns=issue_ns, target_start_ns=target_start_ns,
        target_validity_ns=target_validity_ns, fold_upper_ns=fold_upper_ns,
        target_contract=target_contract, target_observation_certificate_ref=target_observation_certificate_ref,
        lead_edges_ns=lead_edges_ns, causal_strata=causal_strata)
    pairs = {}
    for left, right in [('raw_C', 'raw_O'), ('raw_O', 'calibrated_O'), ('raw_O', 'pooled')]:
        pair = evidence.review_frozen_pair(logits_C=profiles[left], logits_O=profiles[right], **shared)
        pairs[left + '__vs__' + right] = {'C_field_profile': left, 'O_field_profile': right,
            'difference_sign': right + '_minus_' + left, 'metrics': pair}
    individual = {name: metrics.review_frozen_profile(logits=profiles[name], truth=truth, masks=masks,
        issue_ns=issue_ns, prior=prior, target_start_ns=target_start_ns,
        target_validity_ns=target_validity_ns, fold_upper_ns=fold_upper_ns) for name in PROFILE_NAMES}
    return {'schema_version': 'gx1_native_frozen_oof_readout_v1', 'fold_id': fold_id,
        'profiles': individual, 'fixed_paired_contrasts': pairs, 'profile_bindings': profile_bindings,
        'causal_strata_metadata': strata_metadata, 'provenance_scope': 'caller authenticates original producer/certificate/model/seal bytes',
        'profile_selection_performed': False, 'fits': 0, 'NN_forwards': 0, **_scopes()}


def fixed_diagnostic_rule():
    return {'owner': 'gx1.audit.native_future_state_accuracy_bias_metrics_v1.binary_summary',
        'rule': 'logit>=0; exact-zero ties positive', 'probability_threshold': .5,
        'logit_threshold': 0., 'scope': 'fixed diagnostic classification only; no action veto or threshold selection'}


def _group_ledger(keys, eligible, lower, upper, issue, predicted, prediction_valid, positive):
    take = np.flatnonzero(eligible); ids, inverse = np.unique(keys[take], return_inverse=True)
    names = ('observation_id', 'interval_lower_ns', 'interval_upper_ns', 'members', 'first_issue_ns',
        'last_issue_ns', 'valid_forecasts', 'positive_forecasts', 'positive_outcomes', 'negative_outcomes',
        'earliest_positive_forecast_ns', 'lead_lower_ns', 'lead_upper_ns')
    table = np.empty(len(ids), dtype=[(k, '<i8') for k in names])
    for k in names: table[k] = 0
    table['observation_id'] = ids
    huge = np.iinfo(np.int64).max
    for k in ('interval_lower_ns', 'first_issue_ns', 'earliest_positive_forecast_ns'): table[k] = huge
    if len(ids):
        np.minimum.at(table['interval_lower_ns'], inverse, lower[take]); np.maximum.at(table['interval_upper_ns'], inverse, upper[take])
        _need(np.all(lower[take] == table['interval_lower_ns'][inverse])
            and np.all(upper[take] == table['interval_upper_ns'][inverse]), 'SAME_OBSERVATION_INTERVAL')
        np.minimum.at(table['first_issue_ns'], inverse, issue[take]); np.maximum.at(table['last_issue_ns'], inverse, issue[take])
        for key, values in [('members', np.ones(len(take), np.int64)),
            ('valid_forecasts', prediction_valid[take].astype(np.int64)),
            ('positive_forecasts', predicted[take].astype(np.int64)),
            ('positive_outcomes', positive[take].astype(np.int64)),
            ('negative_outcomes', (~positive[take]).astype(np.int64))]: np.add.at(table[key], inverse, values)
        selected = predicted[take]
        np.minimum.at(table['earliest_positive_forecast_ns'], inverse[selected], issue[take[selected]])
    signaled = table['positive_forecasts'] > 0; opportunity = table['positive_outcomes'] > 0
    captured = signaled & opportunity
    _need(np.all(table['earliest_positive_forecast_ns'][signaled] <= table['interval_lower_ns'][signaled]), 'FORECAST_AFTER_EVENT_INTERVAL')
    table['earliest_positive_forecast_ns'][~signaled] = -1
    table['lead_lower_ns'] = np.where(captured, table['interval_lower_ns'] - table['earliest_positive_forecast_ns'], -1)
    table['lead_upper_ns'] = np.where(captured, table['interval_upper_ns'] - table['earliest_positive_forecast_ns'], -1)
    def summary(values):
        return {'count': len(values), 'min': int(values.min()) if len(values) else None,
            'mean': float(values.mean()) if len(values) else None, 'max': int(values.max()) if len(values) else None}
    return table, {'unique_observation_groups': len(table), 'positive_opportunity_groups': int(opportunity.sum()),
        'captured_positive_groups': int(captured.sum()),
        'missed_with_some_valid_forecast': int((opportunity & ~signaled & (table['valid_forecasts'] > 0)).sum()),
        'opportunity_groups_all_forecasts_unavailable': int((opportunity & (table['valid_forecasts'] == 0)).sum()),
        'conflicting_issue_outcome_groups': int(((table['positive_outcomes'] > 0) & (table['negative_outcomes'] > 0)).sum()),
        'captured_lead_lower_ns': summary(table['lead_lower_ns'][captured]),
        'captured_lead_upper_ns': summary(table['lead_upper_ns'][captured]),
        'ledger_dtype': table.dtype.descr, 'ledger_rows': len(table), 'ledger_sha256': metrics.digest(table)}


def review_event_capture(*, issue_ns, forecast_asof_ns, event_logits, prediction_valid, event_names,
                         target_packet, fit_levels_document, fold_id, fold_upper_ns, population_role, frozen_rule_binding,
                         max_rows, include_group_records):
    """Unique observed-result-bar proxies; every issue remains in row accounting.

    A gap-censored positive proves occurrence, not its first observed event time.
    First-hit proxies give no capture credit to those intervals. Same-bar opposite
    occurrences never imply an intrabar order or whole-episode capture.
    """
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.audit.native_m5_price_path_dataset_v1 import LEVEL_UNSUPPORTED_CENSOR_CODE, SCHEMA as DATASET_SCHEMA
    _clock(issue_ns, max_rows); n = len(issue_ns); spec = issue_path_contract(); levels = spec['event_level_names']
    shape = (n, len(TF), 2, len(levels)); matrix = (n, len(TF) * 2 * len(levels))
    _array(forecast_asof_ns, (n,), np.int64, 'FORECAST_CLOCK')
    _need(np.array_equal(forecast_asof_ns, issue_ns), 'HISTORICAL_ASOF_NOT_ISSUE')
    _array(event_logits, matrix, np.float64, 'LOGIT_AXIS'); _array(prediction_valid, matrix, np.bool_, 'PREDICTION_VALID_AXIS')
    names = tuple('hit.' + tf + '.' + side + '.' + level for tf in TF for side in SIDES for level in levels)
    _need(type(event_names) is tuple and event_names == names, 'ORDERED_EVENT_NAMES')
    _need(np.isfinite(event_logits[prediction_valid]).all() and np.isnan(event_logits[~prediction_valid]).all(), 'PREDICTION_MASK_STORAGE')
    _need(type(frozen_rule_binding) is dict and set(frozen_rule_binding) == {'plan', 'rule'}
        and frozen_rule_binding['rule'] == fixed_diagnostic_rule(), 'FROZEN_DIAGNOSTIC_RULE')
    _ref(frozen_rule_binding['plan'])
    _need(type(include_group_records) is bool and population_role in ('FIT', 'SCORE')
        and type(fold_upper_ns) is int and fold_upper_ns % TICK_NS == 0 and int(issue_ns.max()) < fold_upper_ns
        and fold_upper_ns <= int(np.datetime64('2026-07-01', 'ns').astype(np.int64)), 'READOUT_SCOPE')
    p = target_packet
    _need(type(p) is dict and evidence._sha(p['issue_path_contract']) == evidence._sha(spec)
        and np.array_equal(p['issue_ns'], issue_ns), 'TARGET_CONTRACT_AND_ISSUES')
    source = _ref(p['source_ref']); ev = p['events']; _need(type(ev) is dict, 'EVENT_PROJECTION_REQUIRED')
    _ref(ev['levels_ref'])
    doc = fit_levels_document
    _need(type(doc) is dict and fold_id in ('F1', 'F2', 'F3', 'F4') and doc['fold_id'] == fold_id
        and doc['schema_version'] == DATASET_SCHEMA + '_fit_levels'
        and doc['contract_sha256'] == evidence._sha({k: v for k, v in doc.items() if k != 'contract_sha256'})
        and doc['target_contract_sha256'] == spec['contract_sha256'] and doc['native_source_ref'] == source
        and doc['timeframes'] == list(TF) and doc['side_order'] == list(SIDES)
        and doc['level_names'] == levels and doc['quantiles'] == spec['event_quantiles']
        and doc['domain'] == 'strictly_positive_mfe_atr' and doc['score_labels_used'] is False,
        'FIT_LEVEL_DOCUMENT')
    level_known = np.asarray(doc['level_known'])
    level_values = np.asarray(doc['levels_atr'], np.float64)
    _need(level_known.dtype == np.bool_ and level_known.shape == level_values.shape == shape[1:]
        and np.isfinite(level_values[level_known]).all() and np.all(level_values[level_known] > 0)
        and np.isnan(level_values[~level_known]).all()
        and all(np.all(np.diff(level_values[j, side][level_known[j, side]]) >= 0) for j in range(len(TF)) for side in range(2))
        and metrics.digest(level_values) == doc['levels_array_sha256']
        and metrics.digest(level_known) == doc['level_known_sha256'], 'FIT_LEVEL_VALUES')
    _need(ev['fit_cutoff_ns'] == doc['fit_cutoff_ns'] == doc['original_population']['upper_ns'], 'LEVEL_FIT_CUTOFF')
    _need(type(ev['fit_cutoff_ns']) is int and 0 < ev['fit_cutoff_ns'] <= fold_upper_ns
        and ev['fit_cutoff_ns'] % TICK_NS == 0
        and (fold_upper_ns == ev['fit_cutoff_ns'] if population_role == 'FIT' else ev['fit_cutoff_ns'] <= int(issue_ns.min())), 'OWN_EARLIER_FIT_LEVELS')
    for k in ('hit', 'hit_known', 'first_hit_bar_known'): _array(ev[k], shape, np.bool_, 'EVENT_' + k)
    for k in ('first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'first_observed_hit_source_row', 'right_censor_ns', 'event_available_ns'):
        _array(ev[k], shape, np.int64, 'EVENT_' + k)
    _array(ev['censor_reason'], shape, np.int8, 'EVENT_CENSOR_AXIS')
    _array(ev['opposite_hit_order_code'], (n, len(TF), len(levels)), np.int8, 'OPPOSITE_ORDER_AXIS')
    # JSON contract maps have canonical string keys; payload codes are int8.
    reason_codes = tuple(int(code) for code in spec['first_hit_codes']) + (LEVEL_UNSUPPORTED_CENSOR_CODE,)
    opposite_codes = tuple(int(code) for code in spec['opposite_hit_order_codes'])
    _need(np.isin(ev['censor_reason'], reason_codes).all()
        and np.isin(ev['opposite_hit_order_code'], opposite_codes).all(), 'CENSOR_CODE')
    endpoints = _array(p['endpoint_ns'], (n, len(TF)), np.int64, 'ENDPOINT_AXIS')
    duration = np.asarray(spec['horizon_minutes'], np.int64) * 60_000_000_000
    _need(np.array_equal(endpoints, issue_ns[:, None] + duration), 'RELATIVE_HORIZON_ENDPOINT')
    full = _array(p['path_observed'], (n, len(TF)), np.bool_, 'FULL_PATH_AXIS')
    terminal = _array(p['terminal_observed'], (n, len(TF)), np.bool_, 'TERMINAL_AXIS')
    mature = _array(p['path_mature'], (n, len(TF)), np.bool_, 'MATURITY_AXIS')
    _need(np.array_equal(mature, endpoints < fold_upper_ns) and not np.any((full | terminal) & ~mature), 'OWN_FOLD_MATURITY')
    peaks = _array(p['peak_source_row'], (n, len(TF), 2), np.int64, 'PEAK_ROW_AXIS')
    peak_low = _array(p['peak_bar_start_ns'], peaks.shape, np.int64, 'PEAK_START_AXIS')
    peak_high = _array(p['peak_available_ns'], peaks.shape, np.int64, 'PEAK_AVAILABILITY_AXIS')
    peak_known = np.broadcast_to(full[:, :, None], peaks.shape)
    _need(np.all(peaks[peak_known] >= 0) and np.all(peaks[~peak_known] == -1)
        and np.all(peak_low[~peak_known] == -1) and np.all(peak_high[~peak_known] == -1)
        and np.all(peak_high[peak_known] - peak_low[peak_known] == TICK_NS)
        and np.all(peak_low[peak_known] >= np.broadcast_to(issue_ns[:, None, None], peaks.shape)[peak_known])
        and np.all(peak_high[peak_known] <= np.broadcast_to(endpoints[:, :, None], peaks.shape)[peak_known]), 'FULL_PATH_PEAK_SUPPORT')
    known, hit, first = ev['hit_known'], ev['hit'], ev['first_hit_bar_known']
    _need(not np.any(hit & ~known) and not np.any(first & ~(known & hit)), 'HIT_MASKS')
    positive = known & hit; negative = known & ~hit
    unsupported = np.broadcast_to(~level_known, shape)
    available = ev['event_available_ns']; reason = ev['censor_reason']
    _need(np.array_equal(known, np.isin(reason, (0, 1, 2)))
        and np.array_equal(first, positive & (reason == 0))
        and np.all(np.isin(reason[positive], (0, 1))) and np.all(reason[negative] == 2)
        and not np.any(known & unsupported) and np.array_equal(reason == LEVEL_UNSUPPORTED_CENSOR_CODE, unsupported)
        and np.all(available[known] < fold_upper_ns) and np.all(available[~known] == -1)
        and np.all(full[np.any(negative, axis=(2, 3))])
        and np.all(available[negative] == np.broadcast_to(endpoints[:, :, None, None], shape)[negative]),
        'EVENT_AVAILABILITY_OR_CENSOR_MASKS')
    lo = ev['first_hit_interval_lower_ns']; hi = ev['first_hit_interval_upper_ns']
    _need(np.all(ev['first_observed_hit_source_row'][~positive] == -1)
        and np.all(lo[~positive] == -1) and np.all(hi[~positive] == -1)
        and np.all(ev['right_censor_ns'][unsupported] == -1)
        and np.all(available[positive] == hi[positive]) and np.all(ev['right_censor_ns'][positive] == -1)
        and np.all(lo[positive] % TICK_NS == 0) and np.all(hi[positive] % TICK_NS == 0)
        and np.all(hi[positive] <= np.broadcast_to(endpoints[:, :, None, None], shape)[positive]), 'EVENT_AVAILABILITY_INTERVAL')
    broadcast_issue = np.broadcast_to(issue_ns[:, None, None, None], shape)
    _need(np.all(ev['first_observed_hit_source_row'][positive] >= 0)
        and np.all(lo[positive] >= broadcast_issue[positive]) and np.all(hi[positive] > lo[positive])
        and np.all(hi[positive] < fold_upper_ns) and np.all(hi[first] - lo[first] == TICK_NS), 'HIT_INTERVAL')
    pred_valid = prediction_valid.reshape(shape)
    _need(not np.any(pred_valid & unsupported), 'UNSUPPORTED_LEVEL_CANNOT_HAVE_VALID_HEAD')
    predicted = pred_valid & (event_logits.reshape(shape) >= 0.)
    expected_order = np.full((n, len(TF), len(levels)), -1, np.int8)
    both_known = known.all(axis=2); both_hit = hit.all(axis=2)
    expected_order[both_known & ~hit.any(axis=2)] = 0
    expected_order[both_known & hit[:, :, 0] & ~hit[:, :, 1]] = 4
    expected_order[both_known & ~hit[:, :, 0] & hit[:, :, 1]] = 5
    ordered = both_known & both_hit & first.all(axis=2)
    up_row, down_row = ev['first_observed_hit_source_row'][:, :, 0], ev['first_observed_hit_source_row'][:, :, 1]
    expected_order[ordered] = np.where(up_row == down_row, 3, np.where(up_row < down_row, 1, 2))[ordered]
    _need(np.array_equal(ev['opposite_hit_order_code'], expected_order), 'OPPOSITE_HIT_ORDER_PROOF')
    cells = {}; ledgers = {}
    for j, tf in enumerate(TF):
        for s, side in enumerate(SIDES):
            for k, level in enumerate(levels):
                token = tf + '.' + side + '.' + level; kk = known[:, j, s, k]; yy = hit[:, j, s, k]
                vv = pred_valid[:, j, s, k]; pp = predicted[:, j, s, k]
                counts = {prediction + '__' + outcome: int((pm & om).sum())
                    for prediction, pm in [('event', pp), ('non_event', vv & ~pp), ('unavailable', ~vv)]
                    for outcome, om in [('known_hit', kk & yy), ('known_no_hit', kk & ~yy), ('unknown', ~kk)]}
                _need(sum(counts.values()) == n, 'ALL_ISSUES_ACCOUNTED')
                masks = {'first_hit_bar': first[:, j, s, k],
                    'peak_bar': kk & yy & full[:, j] & (peaks[:, j, s] >= 0),
                    'endpoint': kk & terminal[:, j]}
                identity = {'first_hit_bar': ev['first_observed_hit_source_row'][:, j, s, k],
                    'peak_bar': peaks[:, j, s], 'endpoint': endpoints[:, j]}
                lower = {'first_hit_bar': lo[:, j, s, k], 'peak_bar': peak_low[:, j, s], 'endpoint': endpoints[:, j]}
                upper = {'first_hit_bar': hi[:, j, s, k], 'peak_bar': peak_high[:, j, s], 'endpoint': endpoints[:, j]}
                grouped = {}
                for view in masks:
                    if view == 'peak_bar':
                        take = masks[view]
                        _need(np.all(upper[view][take] - lower[view][take] == TICK_NS)
                            and np.all(lower[view][take] >= issue_ns[take]), 'PEAK_INTERVAL')
                    table, grouped[view] = _group_ledger(identity[view], masks[view], lower[view], upper[view], issue_ns, pp, vv, yy)
                    if include_group_records: ledgers[token + '.' + view] = table
                cells[token] = {'issues': n, 'all_issue_counts': counts,
                    'known_positive_with_unknown_first_hit_bar': int((kk & yy & ~first[:, j, s, k]).sum()),
                    'opposite_order_counts': {str(c): int((expected_order[:, j, k] == c).sum()) for c in opposite_codes},
                    'censor_counts': {str(c): int((ev['censor_reason'][:, j, s, k] == c).sum()) for c in reason_codes},
                    'deduplicated_observation_views': grouped}
    return {'schema_version': 'gx1_native_issue_path_observation_capture_proxy_v1',
        'population_role': population_role, 'fold_id': fold_id, 'source_ref': source, 'level_ref': ev['levels_ref'],
        'fit_levels_document_sha256': evidence._sha(doc),
        'unsupported_level_code_owner': 'native_m5_price_path_dataset_v1.LEVEL_UNSUPPORTED_CENSOR_CODE',
        'frozen_diagnostic_rule': frozen_rule_binding, 'cells': cells, 'group_ledgers': ledgers,
        'issue_ns_sha256': metrics.digest(issue_ns), 'forecast_asof_ns_sha256': metrics.digest(forecast_asof_ns),
        'event_logits_sha256': metrics.digest(event_logits), 'prediction_valid_sha256': metrics.digest(prediction_valid),
        'dedup_scope': 'per TF/side/level and native source; unique observed first-hit/peak bars or exact endpoints, not unique price episodes or independent trades; issue-relative barriers may differ',
        'timing_scope': 'historical forecast-asof and observed target intervals only; no fitted timing/survival head or physical online punctuality',
        'diagnostic_non_event_scope': 'predicted non-event and unavailable output reported separately; neither is a native WAIT/trade decision',
        'intrabar_order_scope': 'same-M5 opposite hits have unknown order; no assumed first-touch winner', **_scopes()}


def probe_loaded_native_F4(*, model, feature_packet, issue_ns, source_rows, fold_manifest,
                           truth, target_contract, packet_provenance, max_batch_rows):
    """One supplied genuine B96; the caller alone loads its F4 checkpoint/cache."""
    from gx1.audit.native_m5_price_path_research_v1 import BATCH_ROWS
    _need(type(max_batch_rows) is int and max_batch_rows == BATCH_ROWS, 'EXPLICIT_NATIVE_B96')
    _clock(issue_ns, max_batch_rows); _need(len(issue_ns) == max_batch_rows, 'GENUINE_FULL_B96')
    _array(source_rows, issue_ns.shape, np.int64, 'SOURCE_ROWS')
    _need(np.all(source_rows >= 0) and np.all(np.diff(source_rows) > 0), 'SOURCE_ROWS')
    _need(type(fold_manifest) is dict and fold_manifest['fold_id'] == 'F4'
        and fold_manifest['input_binding'] == model.input_binding, 'OWN_F4_INPUT_BINDING')
    norm_ref = _ref(fold_manifest['normalization'])
    _need(norm_ref['sha256'] == fold_manifest['normalization_sha256'], 'OWN_F4_NORMALIZATION_FILE_BINDING')
    _need(model.backbone._input_normalization_contract['contract_sha256']
        == model.input_binding['input_normalization_sha256'], 'OWN_F4_NORMALIZATION_CONTRACT')
    _need(np.array_equal(truth['issue_ns'], issue_ns) and np.all(issue_ns >= fold_manifest['fit']['lower_ns'])
        and np.all(issue_ns < fold_manifest['fit']['upper_ns']), 'OWN_F4_TRAIN_ISSUES')
    layout = evidence.compile_technical_evidence_layout(input_normalization=model.backbone._input_normalization_contract)
    result = evidence.probe_technical_model_path(model, feature_packet, layout=layout, truth=truth,
        fold_upper_ns=fold_manifest['fit']['upper_ns'], target_contract=target_contract,
        arms=list(layout['arms']), evidence_class='genuine_bound_packet', packet_provenance=packet_provenance,
        max_batch_rows=max_batch_rows)
    result['readout_scope'] = {'fold_id': 'F4', 'issues': len(issue_ns), 'issue_ns_sha256': metrics.digest(issue_ns),
        'source_rows_sha256': metrics.digest(source_rows), 'genuine_packet_authentication_owner': 'caller source-bound checkpoint/cache loader',
        **_scopes()}
    return result


def mba_quote_path_bounds(*, raw_columns, bar_start_ns, source_rows, raw_mba, quote_observed,
                          target_packet, fold_upper_ns, source_binding, max_query_rows):
    """Native thirteen-column MBA quote marks; no costs/fills or midpoint substitution.

    UP uses issue ask-close and future bid OHLC; DOWN uses issue bid-close and
    future ask OHLC. Owner excursion bounds preserve same-bar ordering unknown.
    Returned arrays are private target/readout outputs, never model inputs.
    """
    from gx1.contracts.market_state_native_m5_feature_inputs_v1 import RAW_COLUMNS
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract, issue_path_excursion_bounds
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
    import pandas as pd
    p = target_packet; issues = p['issue_ns']; _clock(issues, max_query_rows); n = len(issues)
    _need(tuple(raw_columns) == RAW_COLUMNS
        and evidence._sha(p['issue_path_contract']) == evidence._sha(issue_path_contract()), 'NATIVE_13_COLUMN_SOURCE')
    _clock(bar_start_ns + TICK_NS, len(bar_start_ns))
    _array(source_rows, bar_start_ns.shape, np.int64, 'QUOTE_SOURCE_ROWS')
    _need(np.all(source_rows >= 0) and np.all(np.diff(source_rows) > 0), 'QUOTE_SOURCE_ROWS')
    _array(raw_mba, (len(bar_start_ns), len(RAW_COLUMNS)), np.float64, 'MBA_SHAPE_DTYPE')
    _array(quote_observed, bar_start_ns.shape, np.bool_, 'QUOTE_OBSERVED')
    _need(type(source_binding) is dict and set(source_binding) == {'native_manifest', 'raw_parts', 'raw_columns'}, 'MBA_SOURCE_BINDING')
    native = _ref(source_binding['native_manifest']); _need(native == p['source_ref'] and tuple(source_binding['raw_columns']) == RAW_COLUMNS, 'SAME_NATIVE_SOURCE')
    _need(type(source_binding['raw_parts']) in (list, tuple) and len(source_binding['raw_parts']) > 0, 'BOUND_OLD_NATIVE_PARTS')
    for binding in source_binding['raw_parts']:
        _need(type(binding) is dict and set(binding) == {'path', 'sha256', 'row_groups'}, 'OLD_NATIVE_PART_BINDING')
        _ref({k: binding[k] for k in ('path', 'sha256')})
        groups = binding['row_groups']
        _need(type(groups) is list and len(groups) > 0 and all(type(x) is int and x >= 0 for x in groups)
            and all(a < b for a, b in zip(groups, groups[1:])), 'NATIVE_PART_ROW_GROUPS')
    _need(type(fold_upper_ns) is int and fold_upper_ns % TICK_NS == 0 and int(issues.max()) < fold_upper_ns
        and fold_upper_ns <= int(np.datetime64('2026-07-01', 'ns').astype(np.int64)), 'QUOTE_CUTOFF')
    observed = raw_mba[quote_observed]
    _need(not np.isinf(raw_mba).any() and np.isfinite(observed).all() and np.all(observed[:, :12] > 0) and np.all(observed[:, 12] >= 0), 'OBSERVED_MBA_VALUES')
    for offset in (0, 4, 8):
        q = observed[:, offset:offset + 4]
        _need(np.all(q[:, 1] >= np.maximum(q[:, 0], q[:, 3]))
            and np.all(q[:, 2] <= np.minimum(q[:, 0], q[:, 3])), 'QUOTE_OHLC')
    _need(np.all(observed[:, 4:8] <= observed[:, :4]) and np.all(observed[:, :4] <= observed[:, 8:12]), 'BID_MID_ASK_ORDER')
    endpoints = _array(p['endpoint_ns'], (n, len(TF)), np.int64, 'QUOTE_ENDPOINTS')
    duration = np.asarray(p['issue_path_contract']['horizon_minutes'], np.int64) * 60_000_000_000
    _need(np.array_equal(endpoints, issues[:, None] + duration), 'QUOTE_RELATIVE_HORIZONS')
    full = _array(p['path_observed'], endpoints.shape, np.bool_, 'QUOTE_PATH_MASK')
    terminal = _array(p['terminal_observed'], endpoints.shape, np.bool_, 'QUOTE_TERMINAL_MASK')
    close = bar_start_ns + TICK_NS
    _need(np.all(close < int(np.datetime64('2026-07-01', 'ns').astype(np.int64))), 'NO_SEALED_QUOTE_BARS')
    _array(p['source_row'], (n,), np.int64, 'QUERY_SOURCE_ROW_AXIS')
    _array(p['reference_price'], (n,), np.float64, 'QUERY_REFERENCE_AXIS')
    at = np.searchsorted(close, issues)
    _need(np.all(at < len(close)) and np.array_equal(close[at], issues)
        and np.array_equal(source_rows[at], p['source_row']), 'QUOTE_ISSUE_SOURCE_JOIN')
    arrays = {k: np.full((n, len(TF), 2), np.nan, np.float64) for k in
        ['terminal_quote_mark_price', 'mfe_quote_mark_price', 'mae_quote_mark_price', 'pre_mfe_mae_lower_quote_mark_price', 'pre_mfe_mae_upper_quote_mark_price']}
    arrays['path_quote_observed'] = np.zeros(endpoints.shape, bool); arrays['terminal_quote_observed'] = np.zeros(endpoints.shape, bool)
    arrays['issue_quote_observed'] = quote_observed[at].copy()
    arrays['issue_spread_price'] = np.where(quote_observed[at], raw_mba[at, 11] - raw_mba[at, 7], np.nan)
    for i, issue in enumerate(issues):
        anchor = int(at[i])
        if not quote_observed[anchor]: continue
        _need(raw_mba[anchor, 3] == p['reference_price'][i], 'SAME_NATIVE_MID_REFERENCE')
        asks, bids = raw_mba[anchor, 11], raw_mba[anchor, 7]
        for j, endpoint in enumerate(endpoints[i]):
            stop = np.searchsorted(close, endpoint); exact = stop < len(close) and close[stop] == endpoint
            if terminal[i, j]:
                _need(endpoint < fold_upper_ns and exact, 'EXACT_TERMINAL_SOURCE')
                if quote_observed[stop]:
                    arrays['terminal_quote_observed'][i, j] = True
                    arrays['terminal_quote_mark_price'][i, j] = [raw_mba[stop, 7] - asks, bids - raw_mba[stop, 11]]
            first = int(np.searchsorted(bar_start_ns, issue))
            last = int(np.searchsorted(close, min(int(endpoint), fold_upper_ns - TICK_NS), side='right'))
            rows = np.arange(first, max(first, last), dtype=np.int64)
            if not full[i, j]: continue
            expected = np.arange(issue, endpoint, TICK_NS, dtype=np.int64)
            expected = expected[~scheduled_weekly_closure_mask(pd.to_datetime(expected, utc=True))]
            _need(endpoint < fold_upper_ns and np.array_equal(bar_start_ns[rows], expected) and len(rows) > 0, 'FULL_EXPECTED_QUOTE_PATH')
            if not quote_observed[rows].all(): continue
            arrays['path_quote_observed'][i, j] = True
            for side, direction, offset, reference in [(0, 1, 4, float(asks)), (1, -1, 8, float(bids))]:
                q = np.ascontiguousarray(raw_mba[rows, offset:offset + 4])
                fact = issue_path_excursion_bounds(q, reference, direction=direction)
                arrays['mfe_quote_mark_price'][i, j, side] = fact['mfe_price']
                adverse = reference - q[:, 2] if direction == 1 else q[:, 1] - reference
                arrays['mae_quote_mark_price'][i, j, side] = max(0., float(adverse.max()))
                for key in ['pre_mfe_mae_lower', 'pre_mfe_mae_upper']:
                    arrays[key + '_quote_mark_price'][i, j, side] = fact[key + '_price']
    return {'schema_version': 'gx1_native_MBA_quote_path_bounds_v1', 'arrays': arrays,
        'source_binding': source_binding, 'issue_ns_sha256': metrics.digest(issues),
        'source_row_axis_sha256': metrics.digest(source_rows), 'raw_mba_sha256': metrics.digest(raw_mba),
        'quote_observed_sha256': metrics.digest(quote_observed), 'reference': 'actual observed ask/bid close at issue',
        'units': 'quote price differences, UP/DOWN order', 'all_in_net_or_fills_proven': False,
        'limits': 'displayed quote OHLC marks; no fill, liquidity, fees, financing or slippage assumption; same-M5 extreme order unknown',
        **_scopes()}


_H4_STABILITY_QUANTILES = (0., .5, .9, .95, .99, 1.)
_H4_STABILITY_MONTHS = {'FIT': tuple(f'2021-{m:02d}' for m in range(1, 7)),
    'CONTROL': tuple(f'2021-{m:02d}' for m in range(7, 13))}


def h4_stability_method_protocol():
    """One supplied-array diagnostic protocol, fixed before replay; no fitting."""
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    spec = issue_path_contract(); minutes = spec['horizon_minutes']
    _need(spec['timeframes'] == list(TF) and len(minutes) == len(TF), 'H4_STABILITY_NATIVE_CLOCKS')
    horizon_ns = int(minutes[TF.index('H4')]) * 60_000_000_000
    _need(horizon_ns % TICK_NS == 0, 'H4_STABILITY_PHASE_CLOCK')
    return evidence._seal({'schema_version': 'gx1_H4_saved_stability_method_v1',
        'models': ['linear', 'native'], 'populations': ['FIT', 'CONTROL'],
        'UTC_months': {k: list(v) for k, v in _H4_STABILITY_MONTHS.items()},
        'quantiles': list(_H4_STABILITY_QUANTILES), 'quantile_method': 'numpy.linear',
        'lag_minutes': list(minutes), 'timeframes': list(TF), 'tick_ns': TICK_NS,
        'horizon_ns': horizon_ns, 'phase_count': horizon_ns // TICK_NS,
        'phase_rule': '(issue_ns//TICK_NS)%phase_count; Unix UTC anchor; all phases, no selection',
        'phase_scope': 'nonoverlapping half-open H4 computation windows within each phase, not independent markets',
        'binary_owner': 'native_future_state_accuracy_bias_metrics_v1.binary_summary',
        'fixed_probability_edges': [j / 10 for j in range(11)],
        'fixed_bin_assignment': 'min(floor(p*10),9); last includes 1; no fitted bins',
        'binary_classification': fixed_diagnostic_rule(), 'AUC_ties': 'raw-logit ties half credit; undefined without both classes',
        'binary_Brier': 'one squared error; H4 conditional Brier is sum of two',
        'Brier_moments': 'BS=pi*(1-pi)+(mean_p-pi)^2+Var(p)-2*Cov(p,y); population ddof=0',
        'prior_Brier': 'pi*(1-pi)+(frozen_q-pi)^2; cohort pi is descriptive, not a new predictor',
        'joint_Brier': 'sum of one-vs-rest moment identities over UP/DOWN/UNRESOLVED',
        'label_runs': 'cached class fragments; UNKNOWN, missing M5 timestamp or class change ends a run',
        'lag_pairs': 'exact endpoint timestamps; known/valid endpoint cohorts; internal gaps/UNKNOWN separately counted, not continuous-run evidence',
        'label_lag_metric': '3x3 transition/same-class; no Pearson on arbitrary class codes',
        'week_rule': 'UTC days=(issue.astype(datetime64[D]).int64); weeks=(days+3)//7',
        'delete_one_week': 'model-minus-frozen-prior NLL from remaining row sums/counts; no CI, CV or refit',
        'UNKNOWN': 'excluded from proper losses, retained in full-axis support; UNRES retained in event/joint only',
        'interpretation': 'overlapping targets and changing lag cohorts are dependent; no decay, lead-time, event identity or causal attribution claim',
        'fits': 0, 'NN_forwards': 0, 'model_constructions': 0, 'calibration_fit': False,
        'threshold_or_model_selection': False})


def _h4_stability_moments(p, y, q):
    n = len(y)
    if not n:
        return {'known_count': 0, 'status': 'UNKNOWN_NO_SUPPORT', 'direct_Brier': None,
            'frozen_prior_Brier': None, 'identity_residual': None, 'delta_identity_residual': None}
    pi, mean_p = float(y.mean()), float(p.mean())
    variance = float(np.mean((p - mean_p) ** 2)); covariance = float(np.mean((p - mean_p) * (y - pi)))
    uncertainty = pi * (1. - pi); mean_bias = (mean_p - pi) ** 2; prior_shift = (q - pi) ** 2
    direct = float(np.mean((p - y) ** 2)); prior = float(np.mean((q - y) ** 2))
    identity = uncertainty + mean_bias + variance - 2 * covariance
    delta = mean_bias - prior_shift + variance - 2 * covariance
    return {'known_count': n, 'status': 'DESCRIPTIVE', 'actual_positive_fraction': pi,
        'mean_probability_positive': mean_p, 'frozen_FIT_positive_probability': float(q),
        'outcome_uncertainty': uncertainty, 'mean_probability_bias_squared': mean_bias,
        'frozen_prior_class_shift_squared': prior_shift, 'prediction_variance': variance,
        'prediction_outcome_covariance': covariance, 'twice_covariance': 2 * covariance,
        'direct_Brier': direct, 'frozen_prior_Brier': prior, 'moment_Brier': identity,
        'model_minus_frozen_prior_Brier': direct - prior, 'moment_delta_Brier': delta,
        'identity_residual': direct - identity, 'delta_identity_residual': direct - prior - delta}


def _h4_stability_binary(z, y, q):
    score = metrics.binary_summary(z, y, train_positive_prior=float(q))
    z = z.astype(np.float64, copy=False); truth = y.astype(np.float64)
    p = np.exp(-np.logaddexp(0., -z)); loss = np.logaddexp(0., np.where(y, -z, z))
    confidence = np.maximum(p, 1. - p); correct = (z >= 0) == y; total_loss = float(loss.sum())
    groups = {}
    for name, take in (('all', np.ones(len(z), bool)), ('correct', correct),
            ('incorrect', ~correct), ('zero_logit_tie', z == 0)):
        groups[name] = {'count': int(take.sum()),
            'confidence': evidence._direction_summary(confidence[take], _H4_STABILITY_QUANTILES),
            'absolute_logit': evidence._direction_summary(np.abs(z[take]), _H4_STABILITY_QUANTILES),
            'NLL': evidence._direction_summary(loss[take], _H4_STABILITY_QUANTILES),
            'NLL_sum': float(loss[take].sum()),
            'NLL_sum_share': float(loss[take].sum()) / total_loss if total_loss > 0 else None}
    return {'proper_and_fixed10_reliability': score, 'Brier_moments': _h4_stability_moments(p, truth, q),
        'confidence_by_correctness': groups,
        'mean_confidence_minus_fixed_rule_accuracy': float(confidence.mean()) - score['accuracy'] if len(z) else None,
        'diagnostic_classification_rule': fixed_diagnostic_rule(), 'calibration_fitted': False}


def _h4_stability_panel(packet, target, prior, take, *, complete):
    n = int(take.sum()); known = target['preference_mask']; valid = packet['h4_preference_prediction_valid'][:, 0]
    labels = target['preference_class']; logits = packet['h4_preference_component_logits']
    support = {'rows': n, 'known_rows': int((take & known).sum()), 'UNKNOWN_rows': int((take & ~known).sum()),
        'valid_rows': int((take & valid).sum()), 'known_valid_rows': int((take & known & valid).sum()),
        'class_counts': np.bincount(labels[take & known], minlength=3).tolist()}
    if not n:
        return {**support, 'proper': None, 'status': 'UNKNOWN_EMPTY_COHORT'}
    proper = evidence.h4_factored_preference_score_sums(component_logits=logits[take], prediction_valid=valid[take, None],
        target_class=labels[take], target_known=known[take], class_prior=prior)
    result = {**support, 'proper': proper, 'status': 'DESCRIPTIVE'}
    if not complete:
        return result
    selected = take & known & valid; side = selected & (labels < 2); probabilities = np.asarray(prior['probabilities'], np.float64)
    event = _h4_stability_binary(logits[selected, 0], labels[selected] < 2, probabilities[:2].sum())
    conditional = _h4_stability_binary(logits[side, 1], labels[side] == 0, probabilities[0] / probabilities[:2].sum())
    single = conditional['proper_and_fixed10_reliability']['Brier_mean']; paired = proper['conditional_UP_DOWN']['model']['two_class_Brier']
    brier_residual = 2 * single - paired if single is not None else None
    # Each scalar probability/square and positive sum contributes ordinary F64 rounding.
    bound = np.finfo(np.float64).eps * (8 + 2 * max(1, int(side.sum()))) * max(1., abs(paired or 0.))
    _need(brier_residual is None or abs(brier_residual) <= bound, 'H4_STABILITY_ONE_VS_TWO_BRIER')
    logp = evidence.h4_factored_preference_log_probabilities(logits[selected])
    probability = np.exp(logp); rows = labels[selected]
    moments = {name: _h4_stability_moments(probability[:, j], (rows == j).astype(np.float64), probabilities[j])
        for j, name in enumerate(('UP', 'DOWN', 'UNRESOLVED'))}
    direct_joint = proper['model']['multiclass_Brier']
    joint_formula = sum(x['moment_Brier'] for x in moments.values()) if len(rows) else None
    result.update(binary_components={'event': event, 'conditional_UP_DOWN': conditional},
        conditional_Brier_definition_check={'one_squared_error': single, 'twice_one_squared_error': 2 * single if single is not None else None,
            'H4_two_class_Brier': paired, 'residual': brier_residual, 'F64_roundoff_bound': float(bound)},
        joint_Brier_moments={'per_class': moments, 'direct_multiclass_Brier': direct_joint,
            'sum_class_moment_Brier': joint_formula, 'identity_residual': direct_joint - joint_formula if len(rows) else None})
    return result


def _h4_stability_runs(issue, labels, known):
    indices = np.flatnonzero(known)
    if len(indices):
        split = (np.diff(indices) != 1) | (np.diff(issue[indices]) != TICK_NS) | (np.diff(labels[indices]) != 0)
        starts = indices[np.r_[True, split]]; ends = indices[np.r_[split, True]]
        lengths = ends - starts + 1; classes = labels[starts]
    else:
        lengths = classes = np.empty(0, np.int64)
    return {'known_rows': int(known.sum()), 'UNKNOWN_rows': int((~known).sum()), 'run_fragments': len(lengths),
        'clock_gap_count': int((np.diff(issue) != TICK_NS).sum()),
        'by_class': {name: {'run_fragments': int((classes == j).sum()),
            'observed_rows': int(lengths[classes == j].sum()),
            'length_rows': evidence._direction_summary(lengths[classes == j].astype(np.float64), _H4_STABILITY_QUANTILES),
            'observed_span_minutes': evidence._direction_summary((lengths[classes == j].astype(np.float64) - 1) * TICK_NS / 60_000_000_000, _H4_STABILITY_QUANTILES)}
            for j, name in enumerate(('UP', 'DOWN', 'UNRESOLVED'))},
        'scope': 'cached rolling-label fragments; not unique market events, episode IDs or lead-time evidence'}


def _h4_stability_correlation(x, y):
    if len(x) < 2:
        return None
    x = x.astype(np.float64, copy=False); y = y.astype(np.float64, copy=False)
    dx, dy = x - x.mean(), y - y.mean(); vx, vy = float(np.mean(dx * dx)), float(np.mean(dy * dy))
    return float(np.mean(dx * dy) / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else None


def _h4_stability_lags(packet, target, protocol):
    issue, labels, known = (target[k] for k in ('issue_ns', 'preference_class', 'preference_mask'))
    z = packet['h4_preference_component_logits'].astype(np.float64); valid = packet['h4_preference_prediction_valid'][:, 0]
    n = len(issue); gaps = np.cumsum(np.r_[0, np.diff(issue) != TICK_NS]); unknown = np.r_[0, np.cumsum(~known)]
    result = {}
    for tf, minutes in zip(TF, protocol['lag_minutes']):
        desired = issue + int(minutes) * 60_000_000_000; positions = np.searchsorted(issue, desired)
        safe = np.minimum(positions, n - 1); matched = (positions < n) & (issue[safe] == desired)
        left = np.flatnonzero(matched); right = positions[matched]
        both_known = known[left] & known[right]; both_valid = valid[left] & valid[right]
        joint = both_known & both_valid; transition = np.zeros((3, 3), np.int64)
        np.add.at(transition, (labels[left[both_known]], labels[right[both_known]]), 1)
        row = {'lag_minutes': int(minutes), 'exact_endpoint_pairs': len(left),
            'missing_internal_endpoint': int(((desired <= issue[-1]) & ~matched).sum()),
            'right_censored_endpoint': int((desired > issue[-1]).sum()),
            'known_endpoint_pairs': int(both_known.sum()), 'UNKNOWN_endpoint_pairs': int((~both_known).sum()),
            'valid_endpoint_pairs': int(both_valid.sum()), 'known_valid_endpoint_pairs': int(joint.sum()),
            'pairs_spanning_internal_clock_gap': int(((gaps[right] - gaps[left]) > 0).sum()),
            'pairs_spanning_internal_UNKNOWN': int(((unknown[right] - unknown[left + 1]) > 0).sum()),
            'known_class_transition_counts': transition.tolist(),
            'known_same_class_fraction': float(np.trace(transition) / transition.sum()) if transition.sum() else None,
            'components': {}}
        for name, column in (('event', 0), ('conditional_UP_DOWN', 1)):
            eligible = joint.copy()
            if column:
                eligible &= (labels[left] < 2) & (labels[right] < 2)
            a, b = left[eligible], right[eligible]
            ya = labels[a] < 2 if not column else labels[a] == 0
            yb = labels[b] < 2 if not column else labels[b] == 0
            za, zb = z[a, column], z[b, column]
            la = np.logaddexp(0., np.where(ya, -za, za)); lb = np.logaddexp(0., np.where(yb, -zb, zb))
            row['components'][name] = {'pair_count': len(a), 'binary_label_Pearson': _h4_stability_correlation(ya, yb),
                'logit_Pearson': _h4_stability_correlation(za, zb), 'loss_Pearson': _h4_stability_correlation(la, lb)}
        result[tf] = row
    return result


def _h4_stability_week_deletion(packet, target, prior, weeks):
    labels = target['preference_class']; known = target['preference_mask'] & packet['h4_preference_prediction_valid'][:, 0]
    side = known & (labels < 2); z = packet['h4_preference_component_logits'].astype(np.float64)
    probability = np.asarray(prior['probabilities'], np.float64); rows = np.flatnonzero(known)
    logp = evidence.h4_factored_preference_log_probabilities(packet['h4_preference_component_logits'][known])
    arrays = {'joint': (known, -logp[np.arange(len(rows)), labels[known]], -np.log(probability[labels[known]]))}
    for name, selected, column, q in (('event', known, 0, probability[:2].sum()),
            ('conditional_UP_DOWN', side, 1, probability[0] / probability[:2].sum())):
        y = labels[selected] < 2 if not column else labels[selected] == 0
        value = z[selected, column]; model_loss = np.logaddexp(0., np.where(y, -value, value))
        prior_loss = -np.where(y, np.log(q), np.log1p(-q))
        arrays[name] = (selected, model_loss, prior_loss)
    result = {}
    for name, (selected, model_loss, prior_loss) in arrays.items():
        delta = model_loss - prior_loss; groups = weeks[selected]; cells = {}; values = []
        for week in np.unique(weeks):
            keep = groups != week; count = int(keep.sum())
            value = float(delta[keep].sum() / count) if count else None
            if value is not None: values.append(value)
            cells[str(np.datetime64(int(week * 7 - 3), 'D'))] = {'remaining_count': count,
                'model_NLL': float(model_loss[keep].sum() / count) if count else None,
                'frozen_prior_NLL': float(prior_loss[keep].sum() / count) if count else None,
                'model_minus_prior_NLL': value}
        result[name] = {'pooled_known_count': len(delta), 'pooled_model_minus_prior_NLL': float(delta.mean()) if len(delta) else None,
            'delete_one_UTC_week': cells, 'min': min(values) if values else None, 'max': max(values) if values else None,
            'scope': 'deterministic row-sum deletion sensitivity; not CI, CV, independent weeks or a refit'}
    return result


def h4_saved_stability_evidence(*, predictions_by_model_population, targets_by_population, fit_class_prior, provenance):
    """One frozen supplied-array replay; caller authenticates files and task identity."""
    protocol = h4_stability_method_protocol(); predictions = predictions_by_model_population; targets = targets_by_population
    _need(type(predictions) is dict and set(predictions) == {'linear', 'native'} and type(targets) is dict
        and set(targets) == {'FIT', 'CONTROL'} and type(provenance) is dict, 'H4_STABILITY_ROLES')
    for model in predictions:
        _need(type(predictions[model]) is dict and set(predictions[model]) == set(targets), 'H4_STABILITY_MODEL_POPULATIONS')
    target_support = {}; populations = {}; horizon = protocol['horizon_ns']
    for population in ('FIT', 'CONTROL'):
        target = targets[population]
        _need(type(target) is dict and set(target) == {'issue_ns', 'source_rows', 'preference_class',
            'preference_mask', 'preference_available_ns'}, 'H4_STABILITY_TARGET_KEYS')
        issue = target['issue_ns']; n = len(issue); _clock(issue, n)
        rows, labels, known, available = (target[k] for k in ('source_rows', 'preference_class', 'preference_mask', 'preference_available_ns'))
        _array(rows, (n,), np.int64, 'H4_STABILITY_SOURCE_AXIS'); _array(labels, (n,), np.int64, 'H4_STABILITY_CLASS_AXIS')
        _array(known, (n,), np.bool_, 'H4_STABILITY_KNOWN_AXIS'); _array(available, (n,), np.int64, 'H4_STABILITY_AVAILABILITY_AXIS')
        _need(np.all(rows >= 0) and np.all(np.diff(rows) > 0) and np.isin(labels[known], (0, 1, 2)).all()
            and np.all(labels[~known] == -1) and np.all(available[~known] == -1)
            and np.array_equal(available[known], issue[known] + horizon), 'H4_STABILITY_TRUE_MASKS')
        months = issue.astype('datetime64[ns]').astype('datetime64[M]'); expected = _H4_STABILITY_MONTHS[population]
        _need(set(months.astype(str)) <= set(expected), 'H4_STABILITY_DECLARED_CALENDAR')
        upper = int(np.datetime64('2021-07-01' if population == 'FIT' else '2022-01-01', 'ns').astype(np.int64))
        _need(np.all(available[known] < upper), 'H4_STABILITY_TARGET_MATURITY')
        counts = np.bincount(labels[known], minlength=3).tolist()
        if population == 'FIT':
            _need(fit_class_prior['rows'] == n and fit_class_prior['known_rows'] == int(known.sum())
                and fit_class_prior['unknown_rows'] == int((~known).sum()) and fit_class_prior['class_counts'] == counts,
                'H4_STABILITY_FROZEN_FIT_PRIOR_POPULATION')
        target_support[population] = {'rows': n, 'known_rows': int(known.sum()), 'UNKNOWN_rows': int((~known).sum()),
            'class_counts': counts, 'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
            'known_mask_sha256': metrics.digest(known)}
        days = issue.astype('datetime64[ns]').astype('datetime64[D]').astype(np.int64); weeks = (days + 3) // 7
        phase = (issue // TICK_NS) % protocol['phase_count']; populations[population] = {}
        for model in ('linear', 'native'):
            packet = predictions[model][population]
            _need(type(packet) is dict and set(packet) == {'issue_ns', 'source_rows', 'h4_preference_component_logits',
                'h4_preference_prediction_valid'} and np.array_equal(packet['issue_ns'], issue)
                and np.array_equal(packet['source_rows'], rows), 'H4_STABILITY_SAME_AXIS')
            z, valid = packet['h4_preference_component_logits'], packet['h4_preference_prediction_valid']
            _array(z, (n, 2), np.float32, 'H4_STABILITY_STORED_LOGITS'); _array(valid, (n, 1), np.bool_, 'H4_STABILITY_VALID_AXIS')
            if model == 'native':
                _need(metrics.digest(valid) == metrics.digest(predictions['linear'][population]['h4_preference_prediction_valid']),
                    'H4_STABILITY_MATCHED_VALID_MASK')
            _need(np.isfinite(z[valid[:, 0]]).all(), 'H4_STABILITY_FINITE_VALID_FORECASTS')
            pooled = _h4_stability_panel(packet, target, fit_class_prior, np.ones(n, bool), complete=True)
            phases = {str(k): _h4_stability_panel(packet, target, fit_class_prior, phase == k, complete=False)
                for k in range(protocol['phase_count'])}
            phase_count = sum(c['known_valid_rows'] for c in phases.values())
            phase_loss = sum(c['proper']['model']['NLL_sum'] or 0. for c in phases.values() if c['proper'] is not None)
            pooled_loss = pooled['proper']['model']['NLL_sum']
            _need(phase_count == pooled['known_valid_rows'], 'H4_STABILITY_PHASE_PARTITION_COUNTS')
            populations[population][model] = {'pooled': pooled,
                'per_UTC_month': {m: _h4_stability_panel(packet, target, fit_class_prior, months == np.datetime64(m, 'M'), complete=True) for m in expected},
                'per_UTC_week_start': {str(np.datetime64(int(w * 7 - 3), 'D')):
                    _h4_stability_panel(packet, target, fit_class_prior, weeks == w, complete=False) for w in np.unique(weeks)},
                'delete_one_UTC_week_NLL_delta': _h4_stability_week_deletion(packet, target, fit_class_prior, weeks),
                'label_dependency': {'label_runs': _h4_stability_runs(issue, labels, known),
                    'exact_timestamp_lags': _h4_stability_lags(packet, target, protocol)},
                'phase_sensitivity': {'scope': protocol['phase_scope'], 'all_phases': phases,
                    'reconstruction': {'known_valid_rows': phase_count, 'NLL_sum': phase_loss,
                        'pooled_NLL_sum': pooled_loss, 'NLL_sum_residual': phase_loss - pooled_loss if pooled_loss is not None else None},
                    'phase_selected': False}}
    return evidence._seal({'schema_version': 'gx1_H4_saved_stability_evidence_v1', 'method_protocol': protocol,
        'provenance': provenance, 'target_support': target_support, 'populations': populations,
        'fits': 0, 'NN_forwards': 0, 'model_constructions': 0, 'model_or_threshold_selected': False, **_scopes()})
