"""Bounded frozen-output episode evidence. Root owns admission/publication/FINAL.

No feature cache, model constructor/checkpoint, fitting, prior statistics or CLI.
The original 222 owners remain unchanged. Private arrays are caller-published.
"""
from __future__ import annotations
import copy
import resource
import time
import numpy as np
import pandas as pd
from gx1.audit import native_m5_price_path_episode_v1 as episode
from gx1.audit import native_m5_price_path_readout_v1 as readout
from gx1.audit import native_m5_price_path_dataset_v1 as dataset
from gx1.audit import native_m5_price_path_research_v1 as owner
from gx1.contracts import market_state_native_m5_targets_v1 as target

SCHEMA = 'gx1_native_m5_price_path_episode_study_v1'
ROLES = ('probe', 'context', 'readout')
BASE_INPUTS = ('raw_result', 'raw_plan', 'raw_tape', 'native_manifest', 'old_fold_manifest',
               'fit_levels', 'score_population_certificate', 'model_schema', 'context_contract')
EVENT_KEYS = ('hit', 'hit_known', 'first_hit_bar_known', 'event_available_ns',
    'first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'first_observed_hit_source_row',
    'right_censor_ns', 'censor_reason', 'opposite_hit_order_code')
TARGET_KEYS = ('issue_ns', 'source_rows', 'native_source_row', 'endpoint_ns', 'path_mature',
    'path_observed', 'terminal_observed', 'peak_source_row', 'peak_bar_start_ns', 'peak_available_ns',
    'atr_asof', 'atr_asof_available_ns', 'reference_price', 'reference_available_ns')


def need(ok, why):
    if not bool(ok): raise ValueError('EPISODE_STUDY_' + why)


def _rss(): return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def context_contract():
    return episode._seal({'schema_version': SCHEMA + '_context_contract',
        'episode_contract': episode.episode_contract(), 'timeframes': list(episode.TF),
        'native_axis': 'every observed native M5 close in own SCORE interval, never only input-ready model issues',
        'native_close': 'authenticated original raw tape issue_ns/source_row/ohlc[:,3]; bar start = issue_ns - 300s',
        'ATR_owner': 'gx1/contracts/market_state_native_m5_targets_v1.py:gather_issue_path',
        'ATR_function': 'gx1/features/technical_indicators_v1.py:wilder_atr',
        'ATR_period': target.EMA50_200_ATR_PERIOD,
        'ATR_join': 'searchsorted genuine bars.available_ns, close_ns, right minus one; exact closed OHLC prefix',
        'ATR_parity': 'all common original SCORE issues, all five TF, exact values including NaNs and exact source availability',
        'source_gap_is_close_observed': False, 'future_pivots_are_model_inputs': False,
        'probe': 'context_only: first declared native prefix without artificial finish; readout: all certified issues and first/last B96 completed legs of a full completed context',
        'scope': 'close-leg evaluation and own-hit association; no market-state relabel or P(episode) model',
        'new_fit': False, 'new_prior_statistics': False, 'economic_edge_proven': False})


def _load_arrays(binding, headers=None, keys=None):
    need(owner.ref(binding['path']) == binding, 'ARRAY_BYTES')
    with np.load(binding['path'], allow_pickle=False) as archive:
        selected = list(archive.files) if keys is None else list(keys)
        need(set(selected) <= set(archive.files), 'ARRAY_KEYS')
        arrays = {key: archive[key] for key in selected}
    if headers is not None:
        for key, value in arrays.items():
            expected = headers[key]; actual = dataset._headers({key: value})[key]
            need(all(actual[k] == expected[k] for k in ('shape', 'dtype', 'sha256')), 'ARRAY_HEADER_' + key)
            if 'descr' in expected:
                need(episode._sha(value.dtype.descr) == episode._sha(expected['descr']), 'ARRAY_DTYPE_DESCRIPTION')
    return arrays


def _target_packet(arrays, levels, levels_ref):
    return {'issue_path_contract': target.issue_path_contract(), 'issue_ns': arrays['issue_ns'],
        'source_ref': levels['native_source_ref'],
        **{key: arrays[key] for key in ('endpoint_ns', 'path_mature', 'path_observed', 'terminal_observed',
                                      'peak_source_row', 'peak_bar_start_ns', 'peak_available_ns')},
        'events': {**{key: arrays['path_event_' + key] for key in EVENT_KEYS},
                   'levels_ref': levels_ref, 'fit_cutoff_ns': levels['fit_cutoff_ns']}}


def _limits(plan, cert):
    limits = plan['limits']; required = {'max_native_rows', 'max_issues', 'max_legs', 'chunk_rows',
                                         'probe_native_rows', 'probe_issue_rows', 'probe_leg_rows'}
    need(type(limits) is dict and set(limits) == required
         and all(type(v) is int and v > 0 for v in limits.values()), 'EXPLICIT_LIMITS')
    need(limits['max_issues'] == limits['probe_issue_rows'] == cert['rows']
         and limits['chunk_rows'] == limits['probe_native_rows'] == 96 <= limits['max_native_rows']
         and limits['probe_leg_rows'] == 192 and limits['max_legs'] == 5 * limits['max_native_rows'], 'LIMIT_DOMAINS')
    return copy.deepcopy(limits)


def _primitive(plan, manifest, schema, cert):
    parent = owner.read(plan['inputs']['primitive_result'])
    need(parent['role'] == 'scientific' and parent['kind'] in ('linear_logistic', 'tcn', 'patch', 'frozen_probe')
         and parent['complete'] is True and all(parent[k] is True for k in
         ('source_unchanged', 'policy_unchanged', 'all_input_bookends')), 'FROZEN_SCIENTIFIC_PARENT')
    ident = parent['identity']; fold = plan['fold_id']
    need(ident['fold_id'] == fold and ident['target_contract_sha256'] == schema['contract_sha256']
         and ident['inputs']['old_fold_manifest'] == plan['inputs']['old_fold_manifest']
         and ident['inputs']['score_population_certificate'] == plan['inputs']['score_population_certificate']
         and all(ident['populations'][pop] == {k: manifest[pop][k] for k in
             ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')} for pop in ('fit', 'score')), 'PRIMITIVE_OWN_IDENTITY')
    packet = parent['SCORE_predictions']; meta = packet['metadata']; arrays = _load_arrays(packet['arrays'])
    expected = {'issue_ns', 'source_rows', 'regression', 'event_logits',
                'regression_prediction_valid', 'event_prediction_valid'}
    need(set(arrays) == expected and meta['identity'] == ident
         and list(meta['regression_names']) == schema['regression_names']
         and list(meta['event_names']) == schema['event_names']
         and meta['head_status'] == parent['head_status'], 'PRIMITIVE_AXES_METADATA')
    n = cert['rows']
    for key in ('issue_ns', 'source_rows'): readout._array(arrays[key], (n,), np.int64, 'PRIMITIVE_' + key)
    for group, key, width in (('regression', 'regression', 35), ('event', 'event_logits', 40)):
        value, valid = arrays[key], arrays[group + '_prediction_valid']
        readout._array(value, (n, width), np.float64, 'PRIMITIVE_' + key)
        readout._array(valid, value.shape, np.bool_, 'PRIMITIVE_VALID')
        need(np.isfinite(value[valid]).all() and np.isnan(value[~valid]).all(), 'PRIMITIVE_UNKNOWN_STORAGE')
        status = meta['head_status'][group]
        need([row['name'] for row in status] == schema[group + '_names']
             and all(row['status'] in ('SUPPORTED', 'UNKNOWN_NO_FIT_SUPPORT', 'DEGENERATE_ZERO_RMS',
                                      'DEGENERATE_ONE_CLASS') for row in status)
             and np.array_equal(valid, np.broadcast_to(np.array([row['status'] == 'SUPPORTED' for row in status]), valid.shape)),
             'PRIMITIVE_FROZEN_HEAD_SUPPORT')
    need(owner.digest(arrays['issue_ns']) == cert['issue_ns_sha256']
         and owner.digest(arrays['source_rows']) == cert['source_rows_sha256'], 'PRIMITIVE_EXACT_AXIS')
    return {'arrays': arrays, 'metadata': meta, 'kind': parent['kind'], 'parent': plan['inputs']['primitive_result']}


def prepare(plan):
    """Authenticate own frozen inputs; no model/provider or FIT-statistics pass."""
    started = time.monotonic()
    need(plan['kind'] == 'episode' and plan['role'] in ROLES and plan['device'] == 'cpu'
         and plan['fold_id'] in dataset.FOLDS
         and (plan.get('probe_scope') in ('context_only', 'readout') if plan['role'] == 'probe' else True), 'PLAN_COORDINATES')
    inputs = plan['inputs']
    for key in BASE_INPUTS: need(key in inputs, 'INPUT_' + key)
    contract = owner.read(inputs['context_contract']); need(contract == context_contract(), 'EXACT_CONTEXT_CONTRACT')
    manifest = owner.read(inputs['old_fold_manifest']); cert = owner.read(inputs['score_population_certificate'])
    levels = owner.read(inputs['fit_levels']); schema = owner.read(inputs['model_schema'])
    need(manifest['schema_version'] == 'gx1_native_future_state_oof_fold_manifest_v1'
         and manifest['fold_id'] == plan['fold_id'] == cert['fold_id'] == levels['fold_id']
         and cert['schema_version'] == dataset.SCHEMA + '_population_certificate'
         and cert['population_role'] == 'SCORE' and cert['TEST_rows'] == 0 and cert['M1_used'] is False
         and cert['original_arrays'] == manifest['score']['arrays']
         and cert['original_certificate'] == manifest['score']['certificate']
         and cert['source_snapshot'] == manifest['source_snapshot'] and cert['source_dataset'] == manifest['source_dataset'], 'OWN_SCORE_CERTIFICATE')
    for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256'):
        need(cert[key] == manifest['score'][key], 'SCORE_DESCRIPTOR_' + key)
    need(schema == dataset.model_schema(plan['fold_id'], inputs['fit_levels'])
         and cert['model_schema'] == inputs['model_schema'] and cert['levels'] == inputs['fit_levels']
         and cert['target_contract_sha256'] == schema['contract_sha256']
         and schema['base_target_contract_sha256'] == target.issue_path_contract()['contract_sha256'], 'SEPARATE_TARGET_HASH_DOMAINS')
    episode._levels(levels, plan['fold_id'])
    need(levels['native_source_ref'] == inputs['native_manifest'] and levels['fit_cutoff_ns'] == manifest['fit']['upper_ns'] == cert['lower_ns']
         and levels['original_population'] == {k: manifest['fit'][k] for k in
             ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256', 'arrays', 'certificate')}
         and cert['upper_ns'] <= dataset.CUTOFF_NS, 'OWN_FIT_LEVEL_POPULATION')
    limits = _limits(plan, cert)
    keys = TARGET_KEYS + tuple('path_event_' + key for key in EVENT_KEYS)
    arrays = _load_arrays(cert['arrays'], cert['array_headers'], keys)
    n = cert['rows']; readout._clock(arrays['issue_ns'], limits['max_issues'])
    need(len(arrays['issue_ns']) == n and owner.digest(arrays['issue_ns']) == cert['issue_ns_sha256']
         and owner.digest(arrays['source_rows']) == cert['source_rows_sha256']
         and owner.digest(arrays['native_source_row']) == cert['native_source_row_sha256']
         and np.array_equal(arrays['source_rows'], arrays['native_source_row'])
         and np.all((arrays['issue_ns'] >= cert['lower_ns']) & (arrays['issue_ns'] < cert['upper_ns'])), 'EXACT_SCORE_AXIS')
    raw_plan = owner.read(inputs['raw_plan']); raw_result = owner.read(inputs['raw_result'])
    need(raw_result['plan'] == inputs['raw_plan'] and raw_result['target_tape'] == inputs['raw_tape']
         and raw_result['source_spec'] == raw_plan['source_spec']
         and raw_plan['source_spec']['manifest'] == inputs['native_manifest']
         and raw_result['source_unchanged'] is True and raw_result['test_data_used'] is False
         and raw_result['report']['array_shapes']['issue_ns'][0] == limits['max_native_rows'], 'ORIGINAL_NATIVE_TAPE_BINDING')
    source = {'native_manifest': inputs['native_manifest'], 'native_close_source': inputs['raw_result'],
              'causal_ATR_source': inputs['context_contract']}
    identity = {'fold_id': plan['fold_id'], 'population_role': 'SCORE', 'source_binding': source,
        'context_contract_sha256': contract['contract_sha256'], 'levels_contract_sha256': levels['contract_sha256'],
        'inputs': {key: inputs[key] for key in BASE_INPUTS},
        'SCORE_descriptor': {k: cert[k] for k in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')}}
    prepared = {'plan_sha256': episode._sha(plan), 'identity': {**identity, 'identity_sha256': episode._sha(identity)}, 'manifest': manifest,
        'certificate': cert, 'schema': schema, 'levels': levels, 'limits': limits, 'targets': arrays,
        'source_binding': source, 'target_packet': _target_packet(arrays, levels, inputs['fit_levels'])}
    if plan['role'] == 'readout' or (plan['role'] == 'probe' and plan['probe_scope'] == 'readout'):
        prepared['primitive'] = _primitive(plan, manifest, schema, cert)
        need(np.array_equal(prepared['primitive']['arrays']['issue_ns'], arrays['issue_ns'])
             and np.array_equal(prepared['primitive']['arrays']['source_rows'], arrays['source_rows']), 'PRIMITIVE_EVENT_JOIN')
    if plan['role'] == 'context' or (plan['role'] == 'probe' and plan['probe_scope'] == 'context_only'):
        prepared['tape'] = owner.load_tape(plan)
        tape = prepared['tape']
        prepared['full_native_rows'] = int(((tape.issue_ns >= cert['lower_ns']) & (tape.issue_ns < cert['upper_ns'])).sum())
        need(len(tape.issue_ns) == limits['max_native_rows'] and prepared['full_native_rows'] > 0, 'FULL_NATIVE_ROWS')
    else: prepared['context'] = _load_context(plan, prepared)
    prepared['prepare_seconds'] = time.monotonic() - started
    return prepared


def _causal_atr(tape, close_ns):
    """Exact existing target-owner ATR calculation, with no future path gather."""
    values = np.full((len(close_ns), 5), np.nan, np.float64); available = np.full(values.shape, -1, np.int64)
    for j, tf in enumerate(episode.TF):
        bars = tape.bars_by_timeframe[tf]; at = np.searchsorted(bars.available_ns, close_ns, side='right') - 1
        known = at >= 0
        if known.any():
            prefix = bars.ohlc[:int(at[known].max()) + 1]
            frame = pd.DataFrame(prefix, columns=('open', 'high', 'low', 'close'), copy=False)
            atr = target.wilder_atr(frame['high'], frame['low'], frame['close'], target.EMA50_200_ATR_PERIOD).to_numpy(np.float64)
            values[known, j] = atr[at[known]]; available[known, j] = bars.available_ns[at[known]]
    need(np.all(available[np.isfinite(values)] >= 0)
         and np.all(available[np.isfinite(values)] <= np.broadcast_to(close_ns[:, None], values.shape)[np.isfinite(values)]), 'CAUSAL_ATR_JOIN')
    return values, available


def _build_context(plan, prepared):
    started = time.monotonic(); tape = prepared['tape']; cert = prepared['certificate']; limits = prepared['limits']
    keep = (tape.issue_ns >= cert['lower_ns']) & (tape.issue_ns < cert['upper_ns'])
    rows = np.flatnonzero(keep)
    need(len(tape.issue_ns) == limits['max_native_rows'] and len(rows) > 0
         and dict(tape.source_ref) == plan['inputs']['native_manifest'], 'NATIVE_SCORE_UNIVERSE')
    full_native_rows = len(rows)
    if plan['role'] == 'probe': rows = rows[:limits['probe_native_rows']]
    close = np.ascontiguousarray(tape.issue_ns[rows]); source_rows = np.ascontiguousarray(tape.source_row[rows]); prices = np.ascontiguousarray(tape.ohlc[rows])
    need(np.isfinite(prices).all() and np.all(prices > 0), 'OBSERVED_NATIVE_PRICES')
    atr_started = time.monotonic(); atr, raw_available = _causal_atr(tape, close); atr_seconds = time.monotonic() - atr_started
    common = np.flatnonzero((prepared['targets']['issue_ns'] >= close[0]) & (prepared['targets']['issue_ns'] <= close[-1]))
    at = np.searchsorted(close, prepared['targets']['issue_ns'][common]); old = prepared['targets']
    need(np.array_equal(close[at], old['issue_ns'][common])
         and np.array_equal(source_rows[at], old['native_source_row'][common])
         and np.array_equal(prices[at, 3], old['reference_price'][common])
         and np.array_equal(old['reference_available_ns'][common], old['issue_ns'][common])
         and np.array_equal(atr[at], old['atr_asof'][common], equal_nan=True)
         and np.array_equal(raw_available[at], old['atr_asof_available_ns'][common]), 'ALL_COMMON_ISSUE_ATR_PRICE_PARITY')
    if plan['role'] == 'context': need(len(common) == cert['rows'], 'FULL_SCORE_COMMON_PARITY')
    available = np.where(np.isfinite(atr), raw_available, -1).astype(np.int64)
    state = None; fragments = []; events = []; part = None; fragment_count = 0; sums = {tf: {k: 0 for k in ('gap_resets', 'ATR_resets', 'price_unknown_rows', 'bootstrap_ambiguities', 'unsupported_scale_rows')} for tf in episode.TF}
    stream_started = time.monotonic()
    for first in range(0, len(close), limits['chunk_rows']):
        stop = min(first + limits['chunk_rows'], len(close)); part = episode.stream_close_legs(
            close_ns=close[first:stop], source_rows=source_rows[first:stop], mid_close=prices[first:stop, 3].copy(),
            close_observed=np.ones(stop-first, bool), atr_asof=atr[first:stop], atr_available_ns=available[first:stop],
            fit_levels_document=prepared['levels'], source_binding=prepared['source_binding'], fold_id=plan['fold_id'], population_role='SCORE',
            read_end_exclusive_ns=cert['upper_ns'], max_rows=limits['chunk_rows'], state=state, finish=plan['role'] == 'context' and stop == len(close))
        state = part['state']; fragments.append(part['legs']); events.append(part['confirmations'])
        fragment_count += len(part['legs']); need(fragment_count <= limits['max_legs'], 'LEG_LIMIT')
        for tf in episode.TF:
            for key in sums[tf]: sums[tf][key] += part['per_scale'][tf][key]
    legs = np.concatenate(fragments); confirmations = np.concatenate(events)
    assembled = {**part, 'legs': legs, 'confirmations': confirmations, 'legs_sha256': owner.digest(legs),
        'confirmations_sha256': owner.digest(confirmations), 'input_close_rows': len(close)}
    episode._validated_legs(assembled, limits['max_legs'])
    stream_seconds = time.monotonic() - stream_started; hlc_started = time.monotonic()
    hlc = episode.episode_hlc_bounds(episode_result=assembled, close_ns=close, source_rows=source_rows,
        mid_ohlc=prices, hlc_observed=np.ones(len(close), bool), source_binding=prepared['source_binding'],
        max_source_rows=limits['max_native_rows'], max_legs=limits['max_legs'])
    private = {'legs': legs, 'confirmations': confirmations, 'close_ns': close, 'source_rows': source_rows,
        'atr_asof': atr, 'atr_asof_available_ns': raw_available, 'HLC_bounds_known': hlc['HLC_bounds_known'],
        **{'HLC_' + key: value for key, value in hlc['arrays'].items()}}
    per_scale = {tf: {**sums[tf], 'scale_supported': part['per_scale'][tf]['scale_supported'],
        'fragment_status_counts': {label: int(((legs['scale'] == j) & (legs['status'] == code)).sum()) for code, label in episode.STATUS.items()},
        'known_HLC_bounds': int((hlc['HLC_bounds_known'] & (legs['scale'] == j)).sum())} for j, tf in enumerate(episode.TF)}
    metadata = {'schema_version': SCHEMA + '_context', 'identity': prepared['identity'], 'episode_identity': assembled['identity'],
        'episode_contract': assembled['contract'], 'first_context_ns': assembled['first_context_ns'], 'state': state,
        'legs_sha256': assembled['legs_sha256'], 'confirmations_sha256': assembled['confirmations_sha256'],
        'native_close_rows': len(close), 'full_native_rows': full_native_rows, 'complete_SCORE_year': plan['role'] == 'context', 'common_issue_ATR_price_parity_rows': len(common),
        'common_issue_parity_all5TF': bool(len(common)),
        'common_issue_parity_status': 'PASS_ALL_COMMON' if len(common) else 'NO_COMMON_ISSUES_IN_BOUNDED_PREFIX', 'per_scale': per_scale, 'first_close_ns': int(close[0]), 'last_close_ns': int(close[-1]),
        'trailing_interval_to_SCORE_cutoff_ns': int(cert['upper_ns'] - close[-1]),
        'timing': {'ATR_seconds': atr_seconds, 'FSM_seconds': stream_seconds, 'HLC_seconds': time.monotonic()-hlc_started,
                   'total_context_seconds': time.monotonic()-started, 'native_close_denominator': len(close),
                   'all_fragment_denominator': len(legs), 'complete_leg_denominator': int((legs['status'] == 0).sum())},
        'array_headers': dataset._headers(private)}
    return {'metadata': metadata, 'arrays': private, 'episode_result': assembled}


def _load_context(plan, prepared):
    parent = owner.read(plan['inputs']['episode_context_result'])
    need(parent['kind'] == 'episode' and parent['role'] == 'context' and parent['complete'] is True
         and parent['identity'] == prepared['identity'] and parent['context']['complete_SCORE_year'] is True
         and all(parent[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')), 'COMPLETE_CONTEXT_PARENT')
    binding = parent['private_arrays']['EPISODE_CONTEXT']
    need(binding['arrays'] == plan['inputs']['episode_context_arrays'], 'CONTEXT_ARRAY_BINDING')
    meta = parent['context']; arrays = _load_arrays(binding['arrays'], meta['array_headers'])
    need(set(binding['array_headers']) == set(meta['array_headers']) and all(
         all(binding['array_headers'][key][field] == meta['array_headers'][key][field] for field in ('shape','dtype','sha256'))
         for key in meta['array_headers']) and meta['identity'] == prepared['identity']
         and meta['state']['finished'] is True
         and meta['state']['state_sha256'] == episode._sha({k:v for k,v in meta['state'].items() if k != 'state_sha256'})
         and len(arrays['close_ns']) == meta['native_close_rows'] <= prepared['limits']['max_native_rows'], 'SEALED_CONTEXT')
    result = {'contract': meta['episode_contract'], 'identity': meta['episode_identity'], 'legs': arrays['legs'],
        'legs_sha256': meta['legs_sha256'], 'confirmations': arrays['confirmations'], 'confirmations_sha256': meta['confirmations_sha256']}
    episode._validated_legs(result, prepared['limits']['max_legs'])
    close = arrays['close_ns']; readout._clock(close, prepared['limits']['max_native_rows']); cert = prepared['certificate']
    need(meta['episode_identity'] == {'contract_sha256': episode.episode_contract()['contract_sha256'],
         'fold_id': plan['fold_id'], 'population_role': 'SCORE', 'read_end_exclusive_ns': cert['upper_ns'],
         'levels_contract_sha256': prepared['levels']['contract_sha256'], 'source_binding': prepared['source_binding']}
         and meta['common_issue_ATR_price_parity_rows'] == cert['rows'] and meta['common_issue_parity_all5TF'] is True
         and meta['state']['processed_rows'] == len(close)
         and meta['state']['last_close_ns'] == meta['last_close_ns'] == int(close[-1])
         and meta['state']['last_source_row'] == int(arrays['source_rows'][-1])
         and meta['first_close_ns'] == meta['first_context_ns'] == int(close[0])
         and cert['lower_ns'] <= int(close[0]) <= int(close[-1]) < cert['upper_ns'], 'FULL_CONTEXT_CLOCK_SCOPE')
    at = np.searchsorted(close, prepared['targets']['issue_ns'])
    need(np.all(at < len(close)) and np.array_equal(close[at], prepared['targets']['issue_ns'])
         and np.array_equal(arrays['source_rows'][at], prepared['targets']['native_source_row'])
         and np.array_equal(arrays['atr_asof'][at], prepared['targets']['atr_asof'], equal_nan=True)
         and np.array_equal(arrays['atr_asof_available_ns'][at], prepared['targets']['atr_asof_available_ns']), 'PERSISTED_COMMON_PARITY')
    need(arrays['confirmations'].dtype == episode.CONFIRM_DTYPE and owner.digest(arrays['confirmations']) == meta['confirmations_sha256'], 'CONTEXT_CONFIRMATION_HASH')
    return {'metadata': meta, 'arrays': arrays, 'episode_result': result}


def _take_packet(packet, rows):
    return {key: ({name: value[rows] if isinstance(value, np.ndarray) else value for name, value in child.items()}
                  if key == 'events' else child[rows] if isinstance(child, np.ndarray) else child)
            for key, child in packet.items()}


def _detach_arrays(value, private, prefix):
    if isinstance(value, np.ndarray):
        key = prefix.replace('.', '__'); private[key] = value
        return {'private_array': key, **dataset._headers({key: value})[key]}
    if type(value) is dict: return {key: _detach_arrays(child, private, prefix + '.' + key) for key, child in value.items()}
    if type(value) is list: return [_detach_arrays(child, private, prefix + '.' + str(i)) for i, child in enumerate(value)]
    return value


def _per_leg_arrays(records):
    if not records: return {'episode_id': np.empty(0, 'S64')}
    out = {}
    for key in records[0]:
        values = [row[key] for row in records]
        if key == 'episode_id': out[key] = np.asarray(values, 'S64')
        elif key in ('scale', 'direction'): out[key] = np.asarray(values, 'S8')
        elif type(values[0]) is bool: out[key] = np.asarray(values, bool)
        else: out[key] = np.asarray([-1 if value is None else value for value in values], np.int64)
    return out


def _evaluate(plan, prepared, context):
    started = time.monotonic(); primitive = prepared['primitive']; arrays = primitive['arrays']; rows = np.arange(len(arrays['issue_ns']), dtype=np.int64)
    need(len(rows) == prepared['certificate']['rows'], 'ALL_GENUINE_SCORE_ISSUES')
    full_result = context['episode_result']; full_complete = np.flatnonzero(full_result['legs']['status'] == 0)
    evaluated = full_result; evaluated_indices = np.arange(len(full_result['legs']), dtype=np.int64)
    if plan['role'] == 'probe':
        half = prepared['limits']['probe_leg_rows'] // 2
        selected = np.unique(np.r_[full_complete[:half], full_complete[-half:]])
        selected_legs = full_result['legs'][selected]; evaluated_indices = selected
        evaluated = {**full_result, 'legs': selected_legs, 'legs_sha256': owner.digest(selected_legs)}
    arguments = dict(issue_ns=arrays['issue_ns'][rows], forecast_asof_ns=arrays['issue_ns'][rows].copy(),
        event_logits=arrays['event_logits'][rows], prediction_valid=arrays['event_prediction_valid'][rows],
        event_names=tuple(primitive['metadata']['event_names']), target_packet=_take_packet(prepared['target_packet'], rows),
        fit_levels_document=prepared['levels'], fold_id=plan['fold_id'], population_role='SCORE',
        fold_upper_ns=prepared['certificate']['upper_ns'], frozen_rule_binding=plan['frozen_rule_binding'], max_rows=prepared['limits']['max_issues'])
    bar_started = time.monotonic(); proxy = readout.review_event_capture(**arguments, include_group_records=True)
    bar_seconds = time.monotonic()-bar_started; association_started = time.monotonic()
    association = episode.associate_forecasts(**arguments, episode_result=evaluated, max_legs=prepared['limits']['max_legs'])
    association_seconds = time.monotonic()-association_started
    per_leg = _per_leg_arrays(association.pop('per_complete_leg')); private = {}
    report = _detach_arrays({'bar_proxies': proxy, 'whole_close_episode_association': association}, private, 'READOUT')
    private.update({'per_leg__'+key:value for key,value in per_leg.items()})
    private['evaluated_full_leg_indices'] = evaluated_indices
    nlegs = len(context['arrays']['legs']); complete = int((evaluated['legs']['status'] == 0).sum())
    return {'primitive_parent': primitive['parent'], 'primitive_kind': primitive['kind'], 'issues_evaluated': len(rows),
        'all_certified_SCORE_issues': len(rows) == prepared['certificate']['rows'], 'reports': report,
        'per_complete_leg_arrays_prefix': 'per_leg__', 'complete_leg_denominator': complete,
        'full_complete_leg_denominator': len(full_complete), 'probe_leg_selection': 'first96+last96 completed legs' if plan['role'] == 'probe' else None,
        'readout_completed': True, 'full_episode_readout_completed': plan['role'] == 'readout',
        'timing': {'bar_proxy_seconds': bar_seconds, 'association_seconds': association_seconds,
            'total_readout_seconds': time.monotonic()-started, 'issue_denominator': len(rows), 'all_fragment_denominator': nlegs,
            'complete_leg_denominator': complete, 'issue_times_complete_leg_pairs': len(rows)*complete},
        'private_arrays': private, 'array_headers': dataset._headers(private)}


def run_stage(plan, prepared, *, initial_reference=None, resume_checkpoint=None, expected_next_proof=None):
    """Return private numeric arrays plus JSON metadata; never publish or launch."""
    started = time.monotonic()
    need(plan['kind'] == 'episode' and plan['role'] in ROLES and plan['device'] == 'cpu'
         and episode._sha(plan) == prepared['plan_sha256']
         and all(x is None for x in (initial_reference, resume_checkpoint, expected_next_proof))
         and plan['fold_id'] == prepared['identity']['fold_id']
         and all(plan['inputs'][k] == prepared['identity']['inputs'][k] for k in BASE_INPUTS), 'EXACT_EPISODE_STAGE_NO_MODEL_STATE')
    result = {'schema_version': SCHEMA+'_result', 'kind': 'episode', 'role': plan['role'], 'fold_id': plan['fold_id'],
        'identity': prepared['identity'], 'model_fits': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'normalization_fits': 0,
        'prior_fits': 0, 'statistical_level_fit_populations': 0, 'raw_continuous_gathers': 0, 'feature_gathers': 0,
        'trained_timing_model': False, 'P_own_hit_is_P_episode': False, 'market_state_target_changed': False,
        'economic_edge_proven': False, 'trading_authority': False, 'whole_episode_capture_proven': False, 'all_scales_reported_no_winner': True,
        'prepare_seconds': prepared['prepare_seconds'], 'private_arrays': {}}
    has_context_parent = plan['role'] == 'readout' or (plan['role'] == 'probe' and plan['probe_scope'] == 'readout')
    context = prepared['context'] if has_context_parent else _build_context(plan, prepared)
    result['context'] = context['metadata']
    result['full_native_rows'] = context['metadata']['full_native_rows']
    result['native_rows'] = context['metadata']['native_close_rows']
    result['context_reused'] = has_context_parent
    result['context_seconds'] = None if has_context_parent else context['metadata']['timing']['total_context_seconds']
    if not has_context_parent: result['private_arrays']['EPISODE_CONTEXT'] = context['arrays']
    result['readout_completed'] = has_context_parent
    result['readout_seconds'] = None
    if has_context_parent:
        evaluation = _evaluate(plan, prepared, context)
        result['private_arrays']['EPISODE_READOUT'] = evaluation.pop('private_arrays'); result['readout'] = evaluation
        result['readout_seconds'] = evaluation['timing']['total_readout_seconds']
    result.update(complete=True, peak_RSS_bytes=_rss(), seconds=time.monotonic()-started)
    return result
