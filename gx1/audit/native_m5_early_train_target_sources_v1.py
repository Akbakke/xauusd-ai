"""Archived source binding for the 2019–2020 native TRAIN target axes."""

import hashlib
import os
from pathlib import Path

import numpy as np

from gx1.audit import native_m5_early_train_axis_qualification_v1 as earlier
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_future_state_provider_hlc_v1 as provider

RAW = earlier.raw_owner
SOURCE_PLAN = earlier.early.SOURCE_PLAN
SOURCE = provider.ALL_TF_SOURCE_BINDINGS
CUTOFF_NS = provider.TRAIN_UPPER_NS
TICK_NS = native.TICK_NS
TF = tuple(native.TIMEFRAMES[1:])
COLUMNS = tuple(RAW.COLUMNS)
ROWS = earlier.SOURCE_STOP - earlier.SOURCE_START
SOURCE_START, SOURCE_STOP = earlier.SOURCE_START, earlier.SOURCE_STOP
ISSUE_SHA = '81bdb3265e3a9852c2de8e010d023d78c4f88ebe0b8ca7d411a01632b4e49e61'
AXIS_NAME = 'M5_EARLY_TRAIN_2019_2020_AXIS_QUALIFICATION_20261216_002'
PLAN = {'path': str(host.EVIDENCE / (AXIS_NAME + '_PLAN.json')),
        'sha256': 'bb29acb40a969748e9491f813241f97692a3d04383e371e3bf557cf226fd8b67'}
TERMINAL = {'path': str(host.EVIDENCE / AXIS_NAME / 'TERMINAL.json'),
            'sha256': '7341f9360611ca90c6d6e8badec6a0aff490e584414ea81221fd38fc849e41bd'}
RESULT = {'path': str(host.EVIDENCE / AXIS_NAME / 'RESULT.json'),
          'sha256': 'c37ac00d184005b1b0935fa2e22a69fe83735c6e269b25d1ed1858e7a635c320'}
FINAL = {'path': str(host.EVIDENCE / (AXIS_NAME + '_FINAL.receipt.json')),
         'sha256': '749db4da6d7942ee5f99df4e74f27e3aad5981bb46ba567e8b1692e5009de562'}
FINAL_MANIFEST = {'path': str(host.EVIDENCE / (AXIS_NAME + '_FINAL.manifest.json')),
                  'sha256': '600b7f86d0deea02c7da124e120a5bdc0e4d66ebdfe3f752d58f6df54b8b1a0c'}
NATIVE_ROLES = tuple(f'native_m5_{year}' for year in range(2009, 2026))
PROVIDER_ATTEMPTS = {'M15': tuple(range(67, 82)), 'H1': tuple(range(136, 141)), 'H4': (154, 155), 'D1': (158,)}
PROVIDER_ROLES = tuple(f'provider_{tf.lower()}_{attempt:03d}' for tf in TF for attempt in PROVIDER_ATTEMPTS[tf])


def _need(ok, why):
    if not bool(ok):
        raise ValueError('EARLY_TRAIN_TARGET_SOURCES_' + why)


def _sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _axis_binding():
    plan, terminal, result, final, manifest = (host.read(ref) for ref in (PLAN, TERMINAL, RESULT, FINAL, FINAL_MANIFEST))
    members = {item['path']: item['sha256'] for item in manifest['members']}
    old = result['measured']
    _need(plan['name'] == final['name'] == manifest['name'] == AXIS_NAME
          and terminal['plan'] == result['plan'] == final['plan'] == manifest['plan'] == PLAN
          and terminal['result'] == RESULT and terminal['claim'] == result['claim']
          and terminal['status'] == 'COMPLETE' and terminal['exit_code'] == terminal['remaining_invocations'] == 0
          and terminal['source_unchanged'] is True and terminal['test_data_used'] is old['test_data_used'] is False
          and final['label'] == manifest['label'] == 'FINAL' and final['manifest'] == FINAL_MANIFEST
          and final['independent_member_readback'] is final['fsync_file_and_parent'] is True
          and len(members) == final['members_verified'] == len(manifest['members'])
          and all(members.get(ref['path']) == ref['sha256'] for ref in (PLAN, TERMINAL, RESULT, terminal['claim']))
          and old['input_ready_rows'] == old['rows'] == ROWS and old['target_rows_read'] == old['dev_rows_used'] == 0
          and old['issue_ns_sha256'] == ISSUE_SHA and old['source_rows_sha256'] == earlier.SOURCE_SHA
          and old['source_manifest'] == SOURCE['native_manifest'] and old['frozen_normalization'] == earlier.NORMALIZATION
          and old['frozen_normalization_TRAIN_rows'] == 354550, 'EXACT_ARCHIVED_DATA002_AXES')
    return {'rows': ROWS, 'input_ready_rows': ROWS, 'source_row_start': SOURCE_START,
            'source_row_stop_exclusive': SOURCE_STOP, 'issue_ns_sha256': ISSUE_SHA,
            'source_rows_sha256': earlier.SOURCE_SHA, 'years': old['years'], 'year_bounds': old['year_bounds'],
            'frozen_normalization': old['frozen_normalization'], 'fold_upper_ns': CUTOFF_NS,
            'source_manifest': old['source_manifest'], 'target_rows_read': old['target_rows_read'],
            'test_data_used': old['test_data_used']}


def _native_parts(source_plan, manifest):
    parts = source_plan['source_spec']['parts']
    _need(source_plan['source_spec']['manifest'] == SOURCE['native_manifest']
          and source_plan['source_spec']['issue_start_ns'] == RAW.ns(manifest['requested_start_utc']),
          'ORIGINAL_V3_TAPE_LINEAGE')
    bound = {}
    for year, part in zip(range(2009, 2026), parts[:len(NATIVE_ROLES)], strict=True):
        key = f'year={year}'
        footer = source_plan['source_metadata'][part['path']]
        groups = footer['selected_groups']
        first, last = (RAW.ns(manifest['year_time_bounds'][key][name]) for name in ('time_min_utc', 'time_max_utc'))
        _need(Path(part['path']) == Path(SOURCE['native_manifest']['path']).parent / key / 'part-000.parquet'
              and part['sha256'] == manifest['year_sha256'][key]
              and part['row_groups'] == [cell['index'] for cell in groups] == list(range(footer['total_row_groups']))
              and footer['total_rows'] == manifest['year_rows'][key] == sum(cell['rows'] for cell in groups)
              and groups[0]['first_bar_ns'] == first and groups[-1]['last_bar_ns'] == last
              and all(cell['last_bar_ns'] + TICK_NS < CUTOFF_NS for cell in groups), 'ANNUAL_TRAIN_ONLY_PART')
        bound[f'native_m5_{year}'] = {'ref': {name: part[name] for name in ('path', 'sha256')},
                                     'rows': footer['total_rows'], 'first_bar_ns': first, 'last_bar_ns': last,
                                     'row_groups': groups}
    _need(sum(record['rows'] for record in bound.values()) == 1_180_579, 'EXACT_FULL_V3_TRAIN_CENSUS')
    return bound


def _provider_parts(manifest, restoration, axis, native_manifest):
    spec = provider.all_tf_provider_hlc_state_contract()
    first_issue = axis['years']['2019']['first_issue_ns']
    first_2021 = RAW.ns(native_manifest['year_time_bounds']['year=2021']['time_min_utc'])
    day, origin = (spec[key]['D1'] for key in ('tf_duration_ns', 'tf_origin_ns'))
    through = (first_2021 - origin) // day * day + origin + 2 * day
    _need(manifest['schema_version'] == 'gx1_all_tf_bar_compare_v1' and manifest['m5_raw_integrity_acceptance']
          == SOURCE['m5_raw_integrity_acceptance'] and restoration['status'] == 'COMPLETE_RESTORED_PROVIDER_OBSERVATION_PARITY'
          and restoration['TEST_used'] is restoration['current_native_inputs_changed'] is False
          and restoration['all_higher_TF_13_fields_exact'] is True and first_issue < axis['years']['2020']['last_issue_ns'] < through,
          'ARCHIVED_PROVIDER_PARITY_AND_FIRST_2021_BOUND')
    roles = {}
    parents = []
    for tf in TF:
        previous = None
        attempts = []
        for rec in manifest['provider_responses'][tf]:
            req = rec['request']
            lower, upper = (provider._all_tf_time_ns(req[key]) for key in ('from', 'to'))
            if upper <= first_issue or lower >= through:
                continue
            receipt = host.read(rec['receipt'])
            _need(receipt['TF'] == tf and receipt['request'] == req and receipt['response'] == rec['response']
                  and req['granularity'] == ('D' if tf == 'D1' else tf) and req['price'] == 'MBA'
                  and req['dailyAlignment'] == 22 and req['alignmentTimezone'] == 'UTC'
                  and req['includeFirst'] is True and req['smooth'] is False and lower < upper < CUTOFF_NS
                  and (lower <= first_issue if previous is None else lower == previous), 'EXACT_PRE2026_PROVIDER_REQUEST')
            attempts.append(receipt['attempt'])
            previous = upper
            role = f'provider_{tf.lower()}_{receipt["attempt"]:03d}'
            _need(role not in roles and receipt['candles'] > 0, 'UNIQUE_PROVIDER_PAYLOAD_ROLE')
            roles[role] = {'ref': rec['response'], 'timeframe': tf, 'count': receipt['candles'],
                           'lower_ns': lower, 'upper_ns': upper}
            parents.append(rec['receipt'])
        _need(tuple(attempts) == PROVIDER_ATTEMPTS[tf] and previous >= through, 'COMPLETE_PROVIDER_REQUEST_COVERAGE:' + tf)
    return roles, parents, {'first_issue_ns': first_issue, 'first_native_2021_bar_ns': first_2021,
                            'target_start_upper_exclusive_ns': through}


def bindings():
    """Build exact serializable roles from archived DATA002 and genuine provider receipts only."""
    axis = _axis_binding()
    source_plan = host.read(SOURCE_PLAN)
    native_manifest = RAW.source_manifest(SOURCE['native_manifest'])
    native_parts = _native_parts(source_plan, native_manifest)
    provider_parts, receipts, window = _provider_parts(host.read(SOURCE['provider_manifest']),
                                                      host.read(SOURCE['restoration_result']), axis, native_manifest)
    closure = native_manifest['market_closure_contract']
    _need(closure == native.fully_future_state_contract()['source_closure_contract'], 'CANONICAL_SOURCE_CLOSURE')
    inputs = {role: record['ref'] for role, record in (native_parts | provider_parts).items()}
    metadata = {'axis': axis, 'native': native_parts, 'provider': provider_parts, 'provider_window': window,
                'source_manifest': SOURCE['native_manifest'], 'source_closure_contract': closure, 'fold_upper_ns': CUTOFF_NS}
    prepare(inputs, metadata)
    return inputs, metadata, [PLAN, TERMINAL, RESULT, FINAL, FINAL_MANIFEST, SOURCE_PLAN, SOURCE['native_manifest'],
                              SOURCE['provider_manifest'], SOURCE['restoration_result'], earlier.NORMALIZATION, *receipts]


def prepare(inputs, metadata):
    """Check the guarded roles without opening any numerical/raw payload."""
    _need(set(metadata) == {'axis', 'native', 'provider', 'provider_window', 'source_manifest',
                           'source_closure_contract', 'fold_upper_ns'}
          and set(metadata['native']) == set(NATIVE_ROLES) and set(metadata['provider']) == set(PROVIDER_ROLES),
          'EXACT_SOURCE_ROLES')
    roles = metadata['native'] | metadata['provider']
    axis = metadata['axis']
    _need(inputs == {role: item['ref'] for role, item in roles.items()}
          and metadata['source_manifest'] == SOURCE['native_manifest']
          and metadata['fold_upper_ns'] == axis['fold_upper_ns'] == CUTOFF_NS
          and (axis['rows'], axis['source_row_start'], axis['source_row_stop_exclusive']) == (ROWS, SOURCE_START, SOURCE_STOP)
          and axis['issue_ns_sha256'] == ISSUE_SHA and axis['source_rows_sha256'] == earlier.SOURCE_SHA
          and all(meta['last_bar_ns'] + TICK_NS < CUTOFF_NS for meta in metadata['native'].values())
          and all(meta['lower_ns'] < meta['upper_ns'] < CUTOFF_NS for meta in metadata['provider'].values()),
          'TRAIN_CUTOFF_AND_AUTHENTIC_AXES')
    for role, ref in inputs.items():
        host.typed(ref)
        _need(Path(ref['path']).suffix == ('.parquet' if role in NATIVE_ROLES else '.json'), 'SOURCE_ROLE_FORMAT')


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _decode_native_part(ref, record, starts, ohlc):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = host.typed(ref)
    with path.open('rb') as stream:
        before = _identity(os.fstat(stream.fileno()))
        _need(host.digest_stream(stream) == ref['sha256'], 'NATIVE_PART_SHA')
        stream.seek(0)
        parquet = pq.ParquetFile(stream)
        schema = parquet.schema_arrow
        groups = record['row_groups']
        _need(parquet.metadata.num_rows == record['rows'] == len(starts)
              and parquet.num_row_groups == len(groups) and schema.field('time').type == pa.timestamp('ns', tz='UTC')
              and all(schema.field(name).type == pa.float64() for name in COLUMNS[1:]), 'EXACT_PARQUET_HEADER')
        cursor = 0
        for group in groups:
            index = group['index']
            meta = parquet.metadata.row_group(index)
            clock = meta.column(schema.names.index('time')).statistics
            _need(clock is not None and clock.has_min_max and meta.num_rows == group['rows']
                  and RAW.ns(clock.min) == group['first_bar_ns'] and RAW.ns(clock.max) == group['last_bar_ns'],
                  'EXACT_TRAIN_ROW_GROUP_CLOCK')
            stop = cursor + group['rows']
            table = parquet.read_row_group(index, columns=COLUMNS, use_threads=False)
            _need(all(table[name].null_count == 0 for name in COLUMNS), 'OBSERVED_NATIVE_OHLC')
            starts[cursor:stop] = table['time'].to_numpy(zero_copy_only=False).astype('datetime64[ns]').view(np.int64)
            for index, name in enumerate(COLUMNS[1:]):
                ohlc[cursor:stop, index] = table[name].to_numpy(zero_copy_only=False)
            cursor = stop
        _need(cursor == len(starts) and _identity(os.fstat(stream.fileno())) == _identity(path.lstat()) == before, 'STABLE_NATIVE_PART_FD')
    _need(starts[0] == record['first_bar_ns'] and starts[-1] == record['last_bar_ns']
          and starts[-1] + TICK_NS < CUTOFF_NS and np.all(starts[1:] > starts[:-1]), 'NATIVE_TRAIN_CLOCK')


def load_native(inputs, metadata, guard):
    """Read only the seventeen complete annual TRAIN partitions and join DATA002 ordinals."""
    prepare(inputs, metadata)
    _need(guard['enabled'] is True and not guard['active_inputs'] and not guard['denied_attempts'], 'NATIVE_PHASE_GATE')
    records = metadata['native']
    train_rows = sum(record['rows'] for record in records.values())
    starts = np.empty(train_rows, np.int64)
    ohlc = np.empty((train_rows, 4), np.float64)
    position = 0
    try:
        for role in NATIVE_ROLES:
            ref, rec = inputs[role], records[role]
            stop = position + rec['rows']
            guard['active_inputs'] = [ref['path']]
            _decode_native_part(ref, rec, starts[position:stop], ohlc[position:stop])
            position = stop
    finally:
        guard['active_inputs'] = []
    tape = native.build_native_m5_targets(starts, ohlc, source_ref=metadata['source_manifest'], cutoff_ns=CUTOFF_NS)
    issue, rows = tape.issue_ns[SOURCE_START:SOURCE_STOP], tape.source_row[SOURCE_START:SOURCE_STOP]
    axis = metadata['axis']
    _need(position == train_rows and len(issue) == ROWS and _sha(issue) == axis['issue_ns_sha256']
          and _sha(rows) == axis['source_rows_sha256'], 'EXACT_AUTHENTIC_DATA002_ISSUES_AND_SOURCE_ROWS')
    return tape, issue, rows, {'native_TRAIN_rows': train_rows, 'physical_parts': len(NATIVE_ROLES),
                              'fold_upper_ns': CUTOFF_NS, 'source_manifest': metadata['source_manifest'],
                              'issue_ns_sha256': axis['issue_ns_sha256'], 'source_rows_sha256': axis['source_rows_sha256']}


def _decode_provider_response(ref, rec, window, spec):
    response = host.read(ref)
    tf = rec['timeframe']
    duration, origin = (spec[key][tf] for key in ('tf_duration_ns', 'tf_origin_ns'))
    candles = response['candles']
    _need(response['instrument'] == 'XAU_USD' and response['granularity'] == ('D' if tf == 'D1' else tf)
          and len(candles) == rec['count'], 'EXACT_ARCHIVED_PROVIDER_RESPONSE')
    starts, price = [], []
    previous = rec['lower_ns'] - 1
    for candle in candles:
        start = provider._all_tf_time_ns(candle['time'])
        _need(candle['complete'] is True and rec['lower_ns'] <= start < rec['upper_ns'] and previous < start
              and (start - origin) % duration == 0 and start + duration < CUTOFF_NS, 'CLOSED_DIRECT_PROVIDER_CLOCK')
        previous = start
        if window['first_issue_ns'] <= start < window['target_start_upper_exclusive_ns']:
            mid = candle['mid']
            q = [float(mid[key]) for key in ('h', 'l', 'c')]
            _need(np.isfinite(q).all() and 0 < q[1] <= q[2] <= q[0], 'OBSERVED_DIRECT_MID_HLC')
            starts.append(start)
            price.append(q)
    return np.asarray(starts, dtype=np.int64), np.asarray(price, dtype=np.float64).reshape(-1, 3)


def load_provider(inputs, metadata, guard):
    """Load direct pre-2026 HLC, retaining only eligible early issue/target clocks."""
    prepare(inputs, metadata)
    _need(guard['enabled'] is True and not guard['active_inputs'] and not guard['denied_attempts'], 'PROVIDER_PHASE_GATE')
    spec = provider.all_tf_provider_hlc_state_contract()
    window = metadata['provider_window']
    starts, values = ({tf: [] for tf in TF} for _ in range(2))
    try:
        for role in PROVIDER_ROLES:
            rec = metadata['provider'][role]
            ref, tf = inputs[role], rec['timeframe']
            guard['active_inputs'] = [ref['path']]
            start, price = _decode_provider_response(ref, rec, window, spec)
            starts[tf].append(start)
            values[tf].append(price)
    finally:
        guard['active_inputs'] = []
    result, headers = {}, {}
    for tf in TF:
        start = np.concatenate(starts[tf])
        hlc = np.concatenate(values[tf])
        _need(len(start) > 0 and np.all(start[1:] > start[:-1]) and hlc.shape == (len(start), 3),
              'CONTIGUOUS_PROVIDER_REQUESTS_WITH_EXACT_ORDERED_BARS:' + tf)
        result[tf] = {'target_start_ns': start, 'validity_ns': start + spec['tf_duration_ns'][tf], 'hlc': hlc}
        headers[tf] = {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': _sha(value)}
                       for key, value in result[tf].items()}
        for value in result[tf].values():
            value.flags.writeable = False
    return result, {'response_files': len(PROVIDER_ROLES), 'provider_window': window, 'array_headers_by_tf': headers,
                    'provider_manifest': SOURCE['provider_manifest'], 'provider_restoration': SOURCE['restoration_result']}
