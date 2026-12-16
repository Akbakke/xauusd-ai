"""Compare the exact earliest-bar TRAIN forecast with causal closed-H1 persistence."""

import numpy as np

from gx1.audit import native_m5_price_fact_whole_h1_bar_readout_v1 as bar
from gx1.audit import native_m5_price_fact_whole_h1_persistence_v1 as rule

host, control, support = bar.host, bar.control, bar.support
ROW_COUNT, H1 = bar.ROWS, bar.H1
OLD = 'M5_PRICE_FACT_WHOLE_H1_BAR_READOUT_20261216_001'
OLD_PLAN = control.pin(OLD + '_PLAN.json', 'fa67653c4d730db4f79c9f21a98efcac7cca0548a6eaadd9bb156e58114445c2')
OLD_TERM = control.pin(OLD + '/TERMINAL.json', '972d6c2759248540f0f16f9363e479166bb7cd9e6440db26e506e5ce57eab25d')
OLD_RESULT = control.pin(OLD + '/RESULT.json', 'fce6952943b373d9a380fee5797e3c050d6a3127ce82499d6954fb440f15ef0b')
OLD_FINAL = control.pin(OLD + '_FINAL.receipt.json', 'c31683b96360706c567a8f7a3d14a1cb67d9992a3b9cd9eda395460c33a8035d')
OLD_MANIFEST = control.pin(OLD + '_FINAL.manifest.json', '78749d804fe6281f5aa90c6b9d4dc30264327ca9e2e906b41658d40d31025f06')
REGISTERED = support.provider.ALL_TF_SOURCE_BINDINGS
SEED = {'path': '/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_REFERENCE_20261125_004/response-140.canonical.json',
        'sha256': '2c12c4c2a12e54c9ad5717f066b520621d96a2cdca85156ad600eb1bb9de7066'}
SEED_RECEIPT = {'path': SEED['path'].removesuffix('.canonical.json') + '.receipt.json',
                'sha256': 'f3c7a0ae895ac8180d6fdc4e42a1cec664045e244df7f3854b1c4ed6563ad0ab'}
BASE_KEYS = ('issue_ns', 'target_start_ns', 'validity_ns', 'mature', 'target_ohlc',
             'atr14_asof', 'atr_asof_available_ns', 'state_activity_scale')
INPUTS = {**bar.INPUTS, 'base_train': REGISTERED['base_targets'], 'provider_seed': SEED}
ARM = 'causal_H1_persistence'
SELECTED_PROOFS = ('physical_target_start_sha256', 'selected_issue_ns_sha256', 'selected_source_rows_sha256')
SCHEMA = 'gx1_native_m5_whole_h1_latest_closed_persistence_comparison_v1'
HISTORY_BARS = 29567


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('WHOLE_H1_PERSISTENCE_WORK_' + reason)


def bindings():
    """Bind the certified TRAIN-only history, SCI002 forecast and consumed bar SCORE."""
    previous_inputs, previous_metadata, parents = bar.bindings()
    plan, terminal, result, final, manifest = (host.read(ref) for ref in (OLD_PLAN, OLD_TERM, OLD_RESULT, OLD_FINAL, OLD_MANIFEST))
    measured = result['measured']
    members = {item['path']: item['sha256'] for item in manifest['members']}
    _need(plan['name'] == final['name'] == manifest['name'] == OLD and plan['inputs'] == previous_inputs
          and terminal['plan'] == result['plan'] == final['plan'] == manifest['plan'] == OLD_PLAN
          and terminal['result'] == OLD_RESULT and terminal['claim'] == result['claim']
          and terminal['status'] == 'COMPLETE' and terminal['exit_code'] == 0 and terminal['remaining_invocations'] == 0
          and terminal['test_data_used'] is result['test_data_used'] is measured['test_data_used'] is False
          and measured['distinct_H1_bars'] == bar.DISTINCT_BARS and measured['certified_issues'] == bar.CERTIFIED
          and measured['axis_proof'] == previous_metadata['support']['axis_proof'], 'FROZEN_EARLIEST_BAR_PARENT')
    _need(final['label'] == manifest['label'] == 'FINAL' and final['manifest'] == OLD_MANIFEST
          and final['independent_member_readback'] is final['fsync_file_and_parent'] is True
          and final['members_verified'] == len(manifest['members']) == len(members)
          and all(members.get(ref['path']) == ref['sha256'] for ref in (OLD_PLAN, OLD_TERM, OLD_RESULT, terminal['claim'])),
          'AUTHENTIC_ARCHIVED_BAR_SCORE')
    certificate = {key: previous_metadata['support']['observation_certificate'][key] for key in ('path', 'sha256')}
    proof = host.read(certificate)
    base = host.read(REGISTERED['base_dataset'])
    provider = host.read(REGISTERED['provider_manifest'])
    seed = host.read(SEED_RECEIPT)
    request = seed['request']
    _need(base['arrays'] == INPUTS['base_train'] and base['model_input'] is False
          and base['cutoff_ns'] == proof['fold_upper_ns'] == support.UPPER_NS
          and base['TRAIN_issue_ns_sha256'] == proof['issue_ns_sha256'] == measured['axis_proof']['issue_ns']
          and base['native_manifest'] == REGISTERED['native_manifest']
          and proof['source_bindings'] == REGISTERED, 'AUTHENTIC_TRAIN_HISTORY_AND_CAUSAL_SCALE')
    _need(seed['TF'] == request['granularity'] == 'H1' and seed['attempt'] == 140 and seed['response'] == SEED
          and {'request': request, 'response': SEED, 'receipt': SEED_RECEIPT} in provider['provider_responses']['H1']
          and support.provider._all_tf_time_ns(request['from']) < support.LOWER_NS
          < support.provider._all_tf_time_ns(request['to']) < support.UPPER_NS, 'EARLY_PROVIDER_REQUEST_BOUNDS')
    metadata = {'bar': previous_metadata, 'base_headers': base['array_headers'],
                'H1_provider_headers': proof['array_headers_by_tf']['H1'],
                'seed': seed, 'previous_score': {key: measured[key] for key in (*SELECTED_PROOFS, 'pooled', 'within_UTC_issue_month')}}
    prepare(INPUTS, metadata)
    return dict(INPUTS), metadata, [OLD_PLAN, OLD_TERM, OLD_RESULT, OLD_FINAL, OLD_MANIFEST, *parents,
                                     REGISTERED['base_dataset'], REGISTERED['provider_manifest'], SEED_RECEIPT]


def prepare(inputs, metadata):
    """Validate each permitted payload role and the TRAIN certificate before opening."""
    _need(inputs == INPUTS and set(metadata) == {'bar', 'base_headers', 'H1_provider_headers', 'seed', 'previous_score'},
          'EXACT_PERSISTENCE_INPUTS')
    bar.prepare({key: inputs[key] for key in bar.INPUTS}, metadata['bar'])
    host.typed(inputs['base_train'])
    host.typed(inputs['provider_seed'])
    h = metadata['base_headers']
    c = metadata['H1_provider_headers']
    _need(set(BASE_KEYS) <= set(h) and h['issue_ns'] == metadata['bar']['forecast_headers']['issue_ns']
          and set(c) == set(rule.PROVIDER_KEYS)
          and c['target_start_ns']['shape'] == c['validity_ns']['shape'] == [HISTORY_BARS]
          and c['hlc']['shape'] == [HISTORY_BARS, 3] and metadata['seed']['response'] == SEED,
          'MATCHED_BASE_CLOCK_AND_PROVIDER_HLC_HEADERS')


def _history(base, raw_seed, seed_record, headers):
    """Rebuild all observed bars, using the early source only for one uncovered row."""
    issue = base['issue_ns']
    mature = base['mature'][:, H1]
    starts, ends = (base[key][mature, H1] for key in ('target_start_ns', 'validity_ns'))
    hlc = base['target_ohlc'][mature, H1, :][:, (1, 2, 3)]
    _need(np.all(starts >= issue[mature]) and np.all(ends - starts == rule.H1_NS)
          and np.all(ends < support.UPPER_NS) and np.isfinite(hlc).all(), 'MATURE_ARCHIVED_H1_HLC')
    unique, first, inverse = np.unique(starts, return_index=True, return_inverse=True)
    distinct_hlc = hlc[first]
    _need(len(unique) == headers['target_start_ns']['shape'][0] - 1
          and np.array_equal(hlc, distinct_hlc[inverse]), 'EXACT_AGREEMENT_OF_ALL_DUPLICATE_HLC')
    _need(raw_seed['instrument'] == 'XAU_USD' and raw_seed['granularity'] == 'H1'
          and len(raw_seed['candles']) == seed_record['candles'], 'PINNED_DIRECT_PROVIDER_H1_IDENTITY')
    start_clock = np.array([support.provider._all_tf_time_ns(c['time']) for c in raw_seed['candles']], np.int64)
    request = seed_record['request']
    _need(np.all(np.diff(start_clock) > 0) and np.all((start_clock - rule.H1_ORIGIN_NS) % rule.H1_NS == 0)
          and support.provider._all_tf_time_ns(request['from']) <= start_clock[0]
          and start_clock[-1] < support.provider._all_tf_time_ns(request['to'])
          and all(c['complete'] is True for c in raw_seed['candles']), 'COMPLETE_DIRECT_H1_CLOCK')
    registered = (start_clock >= support.LOWER_NS) & (start_clock + rule.H1_NS < support.UPPER_NS)
    missing = np.flatnonzero(registered & ~np.isin(start_clock, unique))
    _need(len(missing) == 1 and start_clock[missing[0]] < unique[0], 'ONE_UNCOVERED_PRE_FIRST_TRAIN_BAR')
    first_bar = raw_seed['candles'][int(missing[0])]['mid']
    first_hlc = np.array([[float(first_bar[key]) for key in ('h', 'l', 'c')]], np.float64)
    full_starts = np.concatenate((start_clock[missing], unique))
    history = {'target_start_ns': full_starts, 'validity_ns': full_starts + rule.H1_NS,
               'hlc': np.concatenate((first_hlc, distinct_hlc), axis=0)}
    _need(all({'dtype': array.dtype.str, 'shape': list(array.shape), 'sha256': bar.digest(array)} == headers[key]
              for key, array in history.items()), 'EXACT_FULL_INDEPENDENT_PROVIDER_H1_CERTIFICATE')
    return history


def _project(forecast, base, seed_data, metadata):
    issue = base['issue_ns']
    _need(np.array_equal(issue, forecast['issue_ns']), 'MATCHED_FORECAST_AND_BASE_TRAIN_AXIS')
    scale = base['state_activity_scale'][:, H1]
    atr = base['atr14_asof'][:, H1]
    _need(np.array_equal(scale, np.where(np.isfinite(atr) & (atr >= 0.), .5 * atr, np.nan), equal_nan=True),
          'ORIGINAL_NATIVE_H1_ACTIVITY_SCALE')
    history = _history(base, seed_data, metadata['seed'], metadata['H1_provider_headers'])
    projected = rule.project(issue, history, activity_scale=scale, scale_available_ns=base['atr_asof_available_ns'][:, H1])
    prior = metadata['bar']['support']['h1_prior']['side']['probabilities'][1]
    return projected, rule.forecast(projected, prior)


def _comparison(forecast, state, projected, persistence, metadata):
    original = bar._analyze(forecast, state, metadata['bar'])
    previous = metadata['previous_score']
    _need(all(original[key] == previous[key] for key in (*SELECTED_PROOFS, 'pooled', 'within_UTC_issue_month')),
          'EXACT_CONSUMED_EARLIEST_BAR_COMPARISON_REPLAY')
    issue = state['issue_ns']
    start = state['state__target_start_ns'][:, H1]
    up = state['state__side_up'][:, H1]
    known = state['state__side_known'][:, H1]
    _need(bar.digest(known) == metadata['bar']['support']['h1_prior']['side']['mask_sha256'], 'EXACT_CERTIFIED_SELECTION_MASK')
    selected, bars, _ = bar._earliest_certified_by_bar(issue, start, up, known)
    _need(bar.digest(bars) == previous['physical_target_start_sha256']
          and bar.digest(issue[selected]) == previous['selected_issue_ns_sha256']
          and np.all(projected['provider_close_ns'][selected] <= issue[selected]), 'FROZEN_SELECTION_AND_CAUSAL_CLOSE')
    observed = up[selected]
    prior = original['frozen_TRAIN_prior_P_UP']
    past = projected['state'][selected]
    logits = persistence['side_logit'][selected]
    ranked = bar._score_selection(logits, observed, issue[selected], prior)
    historical_rank = original['within_UTC_issue_month']
    new_rank = ranked['within_UTC_issue_month']
    _need(all(historical_rank[key] == new_rank[key] for key in ('comparable_pairs', 'supported_months')),
          'EXACT_PAIRED_MONTH_SUPPORT')
    fields = ('Brier_mean', 'log_loss_mean', 'AUC')
    pooled = {**original['pooled'], ARM: ranked['pooled']['SCI002']}
    per_month = {month: {**row, ARM: ranked['per_UTC_issue_month'][month]['SCI002']}
                 for month, row in original['per_UTC_issue_month'].items()}
    past_support = {name: {'rows': int(np.sum(past == code)), 'future_UP': int(np.sum((past == code) & observed))}
                    for code, name in enumerate(rule.STATE_ORDER)}
    advances = projected['provider_close_ns'][selected] > 0
    return {'schema_version': SCHEMA, 'TRAIN_rows': ROW_COUNT, 'distinct_H1_bars': len(selected),
            'complete_provider_H1_rows': HISTORY_BARS, 'earlier_provider_seed_rows_used': 1,
            'closed_source_lag_ns': {'min': int(np.min(issue[selected][advances] - projected['provider_close_ns'][selected][advances])),
                                     'max': int(np.max(issue[selected][advances] - projected['provider_close_ns'][selected][advances]))},
            'source_semantics': 'certified_provider_observation_after_the_fact_at_exact_bar_closing_clock',
            'prior_rule': 'one_fixed_old_TRAIN_prior_pseudo_observation; carry_one_certified_side; otherwise_use_prior',
            'frozen_TRAIN_prior_P_UP': prior, 'past_state_support': past_support,
            'frozen_persistence_logit_sha256': bar.digest(persistence['side_logit']),
            'selection_proof': {key: previous[key] for key in SELECTED_PROOFS}, 'previous_comparison_replayed_exactly': True,
            'pooled': pooled, 'candidate_minus_persistence': {key: pooled['SCI002'][key] - pooled[ARM][key] for key in fields},
            'within_UTC_issue_month': {**historical_rank, 'AUC': {**historical_rank['AUC'], ARM: new_rank['AUC']['SCI002']}},
            'per_UTC_issue_month': per_month, 'fit_calls': 0, 'optimizer_updates': 0, 'NN_forwards': 0,
            'DEV_rows': 0, 'test_data_used': False, 'generalization_proven': False, 'economic_edge_proven': False}


def measure(inputs, metadata, guard):
    """Freeze causal history forecasts before opening the selected cohort's truth archive."""
    _need(guard['enabled'] is True and not guard['active_inputs'] and not guard['physical_payload_opens']
          and not guard['denied_attempts'], 'GUARDED_PREPAYLOAD_ENTRY')
    prepare(inputs, metadata)
    try:
        guard['active_inputs'] = [inputs['forecast']['path']]
        archived = bar.decode_selected(inputs['forecast'], metadata['bar']['forecast_headers'], bar.FORECAST_KEYS)
        guard['active_inputs'] = [inputs['base_train']['path']]
        base = bar.decode_selected(inputs['base_train'], metadata['base_headers'], BASE_KEYS)
        guard['active_inputs'] = [inputs['provider_seed']['path']]
        seed = host.read(inputs['provider_seed'])
        projected, persistence = _project(archived, base, seed, metadata)
        del seed, base
        guard['active_inputs'] = [inputs[support.ROLE]['path']]
        state = bar.decode_selected(inputs[support.ROLE], metadata['bar']['support']['array_headers'], support.MEMBERS)
    finally:
        guard['active_inputs'] = []
    _need(set(guard['physical_payload_opens']) == {ref['path'] for ref in inputs.values()}
          and not guard['denied_attempts'], 'ONLY_FOUR_EXACT_PAYLOADS_OPENED')
    result = _comparison(archived, state, projected, persistence, metadata)
    return {**result, 'forecast_arrays_decoded': len(bar.FORECAST_KEYS), 'base_arrays_decoded': len(BASE_KEYS),
            'joint_state_arrays_decoded': len(support.MEMBERS)}
