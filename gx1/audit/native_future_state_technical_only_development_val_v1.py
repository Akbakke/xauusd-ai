"""Pre-July development truth with unchanged technical inputs and TRAIN statistics.

No fitting, model construction, launch authority, network, or TEST data belongs here.
The integrator runs materialize under the capped producer before any model job.
"""
from __future__ import annotations
import copy
import dataclasses
import hashlib
import io
import json
from pathlib import Path
from types import MappingProxyType
import numpy as np

TRAIN_START = 1609459200000000000
VAL_START = 1767225600000000000
VAL_END = 1782864000000000000
TRAIN_ROWS = 354550
VAL_ROWS = 34934
TRAIN_SHA = 'c0805f39affb9bd80e679e0b41f69a558ea975d0e479ddeee815c7dd370997ea'
TF = ('M5', 'M15', 'H1', 'H4', 'D1')
TRUTH = ('issue_ns', 'target_start_ns', 'validity_ns', 'target_present', 'mature',
    'nominal_complete', 'state_window_complete', 'partial_range_active',
    'activity_known', 'activity', 'side_known', 'side_up',
    'provider_hlc_observed', 'state_hlc_observed')
PREPARATION = {'path': '/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/PREPARATION.json',
    'sha256': 'b293b1999d41245def18ba0eedf6cc5bfea4ad3768cd07c6f4df703557e36ab6'}
RAW_RESULT = {'path': '/home/andre2/GX1_RUNS/NATIVE_M5_BAR_DIRECTION_TARGETS_20261119_003/RESULT.json',
    'sha256': 'd2c300b6f3c8164b84bd4c0a8b4cf743feeb303019fac6d5b2488d66d7255980'}
SCHEMA = 'gx1_native_current_ta_development_val_v1'


def need(ok, reason):
    if not bool(ok):
        raise ValueError('TA_DEVELOPMENT_VAL_' + reason)


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def binding(path):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts and not path.is_symlink()
        and path.resolve() == path and path.is_file(), 'REGULAR_CANONICAL_FILE')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return {'path': str(path), 'sha256': h.hexdigest()}


def read(reference):
    need(type(reference) is dict and set(reference) == {'path', 'sha256'}, 'REFERENCE')
    need(binding(reference['path']) == reference, 'REFERENCE_SHA')
    return json.loads(Path(reference['path']).read_bytes())


def _time(value):
    from gx1.contracts.native_future_state_provider_hlc_v1 import _all_tf_time_ns
    return _all_tf_time_ns(value)


def build_metadata(design_ref):
    """Authenticate JSON only; never decode a feature/target/provider payload."""
    from gx1.contracts import native_future_state_provider_hlc_v1 as hlc
    design = read(design_ref)
    need(design['schema_version'] == 'gx1_native_ta_30epoch_source_design_v1'
        and design['TRAIN']['rows'] == TRAIN_ROWS and design['development_VAL']['rows'] == VAL_ROWS
        and design['TRAIN']['start_inclusive'] == '2021-01-01'
        and design['TRAIN']['end_exclusive'] == design['development_VAL']['start_inclusive'] == '2026-01-01'
        and design['development_VAL']['end_exclusive'] == '2026-07-01', 'FIXED_DESIGN_SCOPE')
    prep = read(PREPARATION)
    physical = prep['physical_metadata']; inputs = prep['inputs']; val = design['development_VAL']
    need(prep['status'] == 'COMPLETE_TECHNICAL_ONLY_PREPARATION'
        and prep['model_contract'] == design['model_contract'], 'CURRENT_PREPARATION')
    for key, role in (('feature_snapshot', 'feature_snapshot'), ('feature_archive', 'feature_archive'),
            ('TRAIN_frozen_normalization', 'normalization'), ('TRAIN_frozen_prior', 'prior'),
            ('scope_clearance', 'scope_clearance')):
        need(val[key] == inputs[role], 'FROZEN_' + role)
    snapshot = read(inputs['feature_snapshot']); normalization = read(inputs['normalization'])
    prior = read(inputs['prior']); dataset = read(inputs['dataset']); raw = read(RAW_RESULT)
    scope = read(inputs['scope_clearance']); input_binding = read(inputs['input_binding'])
    target = hlc.require_all_tf_provider_hlc_state_contract(physical['target_contract'])
    need(snapshot['archive'] == inputs['feature_archive']
        and snapshot['arrays']['retained_issue_rows']['shape'] == [TRAIN_ROWS + VAL_ROWS]
        and snapshot['surfaces_metadata']['provider_contract']['execution_profile'] == design['feature_execution_profile'],
        'CURRENT_FEATURE_SNAPSHOT')
    need(input_binding == physical['input_binding']
        and input_binding['execution_profile'] == design['feature_execution_profile']
        and normalization['execution_profile'] == design['feature_execution_profile']
        and normalization['contract_sha256'] == input_binding['input_normalization_sha256']
        and scope['status'] == 'PASS_TECHNICAL_ONLY_SCOPE', 'CURRENT_INPUT_BINDING')
    normpop = normalization['fit_population']; priorpop = prior['fit_population']
    need(normpop['issue_rows'] == priorpop['issue_rows'] == TRAIN_ROWS
        and normpop['cutoff_ns'] == priorpop['cutoff_ns'] == VAL_START
        and normpop['selected_issue_ns_sha256'] == priorpop['issue_ns_sha256'] == TRAIN_SHA,
        'TRAIN_FROZEN_POPULATION')
    need(raw['status'] == 'COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT'
        and raw['test_data_used'] is False and raw['source_spec']['cutoff_ns'] == VAL_END
        and raw['target_tape'] == dataset['raw_target_tape']
        and raw['source_spec']['manifest'] == physical['native_manifest'], 'PRESEAL_TARGET_TAPE')
    sources = copy.deepcopy(dataset['provider_observation_sources'])
    need(sources == {k: hlc.ALL_TF_SOURCE_BINDINGS[k] for k in hlc.ALL_TF_EVIDENCE_KEYS}, 'PROVIDER_SOURCE_BINDINGS')
    manifest = read(sources['provider_manifest']); restoration = read(sources['restoration_result'])
    integrity = read(sources['m5_raw_integrity_acceptance'])
    need(manifest['schema_version'] == 'gx1_all_tf_bar_compare_v1' and manifest['seal_ns'] == VAL_END
        and restoration['status'] == 'COMPLETE_RESTORED_PROVIDER_OBSERVATION_PARITY'
        and restoration['all_higher_TF_13_fields_exact'] is True and restoration['TEST_used'] is False
        and integrity['status'] == 'PASS_RAW_MBA_CANONICAL_REPRODUCTION_WITH_DECLARED_FILTER', 'PROVIDER_PARITY')
    windows = {}
    for tf in TF[1:]:
        windows[tf] = [copy.deepcopy(x) for x in manifest['provider_responses'][tf]
            if _time(x['request']['from']) < VAL_END and _time(x['request']['to']) > VAL_START]
        need(bool(windows[tf]), 'PROVIDER_VAL_COVERAGE_' + tf)
    return {'schema_version': SCHEMA, 'status': 'METADATA_ONLY_NOT_MATERIALIZED', 'design': design_ref,
        'preparation': PREPARATION, 'raw_target_result': RAW_RESULT, 'raw_target_tape': raw['target_tape'],
        'raw_source_spec': {'manifest': raw['source_spec']['manifest'], 'cutoff_ns': VAL_END},
        'source_closure_contract': dataset['source_closure_contract'], 'provider_sources': sources,
        'provider_windows': windows, 'feature_snapshot': inputs['feature_snapshot'],
        'feature_archive': inputs['feature_archive'], 'snapshot_axes': snapshot['surfaces_metadata']['axes'],
        'normalization': inputs['normalization'], 'prior': inputs['prior'], 'input_binding': input_binding,
        'target_contract': target, 'model_contract': design['model_contract'],
        'scope_clearance': inputs['scope_clearance'], 'feature_execution_profile': design['feature_execution_profile'],
        'TRAIN': {'rows': TRAIN_ROWS, 'lower_ns': TRAIN_START, 'upper_ns': VAL_START,
            'issue_ns_sha256': TRAIN_SHA, 'source_rows_sha256': normpop['selected_source_rows_sha256']},
        'VAL': {'rows': VAL_ROWS, 'lower_ns': VAL_START, 'upper_ns': VAL_END,
            'development_selection_reused': True, 'untouched_confirmation': False},
        'normalization_fits': 0, 'prior_fits': 0, 'TEST_rows': 0, 'model_constructions': 0}


def _axes(provider, metadata):
    issues = provider.issue_ns
    need(issues.dtype == np.int64 and issues.ndim == 1 and np.all(np.diff(issues) > 0), 'SOURCE_ISSUES')
    selected = {}
    for role in ('TRAIN', 'VAL'):
        spec = metadata[role]
        pos = np.flatnonzero((issues >= spec['lower_ns']) & (issues < spec['upper_ns'])).astype(np.int64)
        need(len(pos) == spec['rows'] and provider.input_ready[pos].all(), role + '_EXACT_READY_AXIS')
        selected[role] = pos
    train, val = selected['TRAIN'], selected['VAL']
    need(train[-1] < val[0] and not np.intersect1d(train, val).size
        and digest(issues[train]) == metadata['TRAIN']['issue_ns_sha256']
        and digest(provider.source_row[train]) == metadata['TRAIN']['source_rows_sha256'], 'TRAIN_VAL_DISJOINT_FROZEN')
    need(provider.surfaces['axes'] == metadata['snapshot_axes'], 'SHARED_PROVIDER_AXES')
    need(provider.input_binding(read(metadata['normalization'])) == metadata['input_binding'], 'TRAIN_NORMALIZATION_BINDING')
    return selected


def _load_tape(metadata):
    from gx1.contracts import market_state_native_m5_targets_v1 as targets
    reference = metadata['raw_target_tape']; need(binding(reference['path']) == reference, 'RAW_TAPE_SHA')
    with np.load(reference['path'], allow_pickle=False) as archive:
        def own(key):
            value = archive[key]; value.flags.writeable = False; return value
        bars = {tf: targets.NativeTFBarDirections(**{f.name: own('bars_' + tf + '_' + f.name)
            for f in dataclasses.fields(targets.NativeTFBarDirections)}) for tf in TF}
        return targets.NativeM5Targets(issue_ns=own('issue_ns'), source_row=own('source_row'),
            ohlc=own('ohlc'), source_gap=own('source_gap'), bars_by_timeframe=MappingProxyType(bars),
            source_ref=MappingProxyType(metadata['raw_source_spec']['manifest']), cutoff_ns=VAL_END)


def _provider_arrays(metadata):
    """Decode only authenticated cached chunks intersecting development VAL."""
    result = {}; target = metadata['target_contract']
    for tf in TF[1:]:
        starts = []; values = []; previous = None
        duration = target['tf_duration_ns'][tf]; origin = target['tf_origin_ns'][tf]
        for entry in metadata['provider_windows'][tf]:
            request = entry['request']; lower = _time(request['from']); upper = _time(request['to'])
            need(lower < upper <= VAL_END and request['price'] == 'MBA'
                and request['granularity'] == ('D' if tf == 'D1' else tf)
                and request['dailyAlignment'] == 22 and request['alignmentTimezone'] == 'UTC'
                and request['smooth'] is False and request['includeFirst'] is True, 'PROVIDER_REQUEST_' + tf)
            payload = read(entry['response'])
            need(payload['instrument'] == 'XAU_USD' and payload['granularity'] == request['granularity'], 'PROVIDER_IDENTITY')
            for candle in payload['candles']:
                start = _time(candle['time']); end = start + duration
                need(candle['complete'] is True and lower <= start < upper and end < VAL_END
                    and (previous is None or start > previous) and (start - origin) % duration == 0, 'PROVIDER_CLOCK')
                previous = start
                if start < VAL_START:
                    continue
                need(type(candle['volume']) is int and candle['volume'] >= 0, 'PROVIDER_VOLUME')
                for component in ('mid', 'bid', 'ask'):
                    prices = candle[component]
                    need(set(prices) == {'o', 'h', 'l', 'c'} and all(type(x) is str for x in prices.values()), 'PROVIDER_MBA')
                    price = np.asarray([float(prices[k]) for k in ('o', 'h', 'l', 'c')], np.float64)
                    need(np.isfinite(price).all() and (price > 0).all()
                        and price[2] <= min(price[0], price[3]) <= max(price[0], price[3]) <= price[1], 'PROVIDER_PRICE')
                    if component == 'mid':
                        values.append(price[[1, 2, 3]])
                starts.append(start)
        axis = np.asarray(starts, np.int64)
        need(len(axis) > 0 and np.all(np.diff(axis) > 0), 'PROVIDER_VAL_AXIS')
        result[tf] = {'target_start_ns': axis, 'validity_ns': axis + duration, 'hlc': np.asarray(values, np.float64)}
    return result


def project_observed_truth(parent, provider_arrays, certificate_ref):
    """Same V3 HLC equations, explicitly scoped to the newly certified VAL clock."""
    shape = parent['target_present'].shape; provider = np.zeros(shape, np.bool_)
    need(shape == (len(parent['issue_ns']), 5) and np.all(parent['issue_ns'] >= VAL_START)
        and np.all(parent['issue_ns'] < VAL_END)
        and np.array_equal(parent['mature'], parent['target_present'] & (parent['validity_ns'] < VAL_END))
        and np.array_equal(parent['state_window_complete'][:, 0], parent['mature'][:, 0]), 'VAL_NATIVE_MATURE')
    for j, tf in enumerate(TF[1:], 1):
        ready = parent['mature'][:, j]; starts = parent['target_start_ns'][ready, j]
        ends = parent['validity_ns'][ready, j]; source = provider_arrays[tf]
        at = np.searchsorted(source['target_start_ns'], starts)
        need(np.all(at < len(source['target_start_ns'])) and np.array_equal(source['target_start_ns'][at], starts)
            and np.array_equal(source['validity_ns'][at], ends)
            and np.array_equal(parent['target_ohlc'][ready, j][:, [1, 2, 3]], source['hlc'][at]), 'VAL_POINTWISE_HLC_' + tf)
        provider[ready, j] = True
    ranges = parent['target_range']; scale = parent['state_activity_scale']; prices = parent['target_ohlc']
    causal = np.isfinite(parent['atr14_asof']) & (parent['atr14_asof'] >= 0)
    need(np.array_equal(scale, np.where(causal, 0.5 * parent['atr14_asof'], np.nan), equal_nan=True)
        and np.all(parent['atr_asof_available_ns'][causal] > 0)
        and np.all(parent['atr_asof_available_ns'][causal] <= np.broadcast_to(parent['issue_ns'][:, None], shape)[causal]), 'CAUSAL_ATR')
    active = parent['mature'] & np.isfinite(scale) & (ranges > 0) & (ranges >= scale)
    need(np.array_equal(active, parent['activity']), 'UNCHANGED_ACTIVITY')
    observed = parent['state_window_complete'] | provider
    flat = observed & ((ranges == 0) | (np.isfinite(scale) & (ranges < scale)))
    close = prices[:, :, 3]; low = prices[:, :, 2]; high = prices[:, :, 1]
    up_material = np.where(scale > 0, close - low >= scale, close - low > 0)
    down_material = np.where(scale > 0, high - close >= scale, high - close > 0)
    side = observed & active & (up_material ^ down_material)
    return {**parent, 'provider_hlc_observed': provider, 'state_hlc_observed': observed,
        'activity_known': active | flat, 'side_known': side, 'side_up': side & up_material,
        'target_observation_certificate_ref': certificate_ref}


def _publish(root, name, value):
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    path = root / name; _publish_bytes(path, value if isinstance(value, bytes) else canonical(value))
    return binding(path)


def _validate_truth(truth, target):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _native_future_state_truth
    _native_future_state_truth(truth, rows=len(truth['issue_ns']), fold_upper_ns=VAL_END, target_contract=target)


def _truth_sha(truth, target):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_truth_sha256
    return native_future_state_truth_sha256(truth, target_contract=target)


def materialize(metadata, output_root):
    """One CPU producer; publish only VAL targets and metadata, reuse all features."""
    need(metadata == build_metadata(metadata['design']), 'EXACT_METADATA')
    from gx1.audit.build_native_m5_ta_feature_cache_v1 import load_snapshot
    root = Path(output_root)
    need(root.is_absolute() and '..' not in root.parts and root.parent.resolve() == root.parent
        and not root.exists() and not root.is_symlink(), 'FRESH_OUTPUT_ROOT')
    provider = load_snapshot(metadata['feature_snapshot']); axes = _axes(provider, metadata)
    issues = np.ascontiguousarray(provider.issue_ns[axes['VAL']]); rows = np.ascontiguousarray(provider.source_row[axes['VAL']])
    tape = _load_tape(metadata)
    need(np.all(tape.issue_ns < VAL_END), 'RAW_TAPE_TEST_SEAL')
    parent = tape.gather_fully_future_state(issues, fold_upper_ns=VAL_END,
        source_closure_contract=metadata['source_closure_contract'])
    provider_arrays = _provider_arrays(metadata)
    root.mkdir(exist_ok=False)
    cert = {'schema_version': 'gx1_current_ta_development_val_provider_hlc_certificate_v1',
        'scope': 'development_VAL_2026H1_reused_for_selection_not_untouched_confirmation',
        'source_bindings': metadata['provider_sources'], 'selected_cached_responses': metadata['provider_windows'],
        'raw_target_tape': metadata['raw_target_tape'], 'lower_ns': VAL_START, 'upper_ns': VAL_END,
        'issue_rows': VAL_ROWS, 'issue_ns_sha256': digest(issues), 'target_contract_sha256': metadata['target_contract']['contract_sha256'],
        'provider_array_headers': {tf: {k: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': digest(a)} for k, a in v.items()} for tf, v in provider_arrays.items()},
        'no_TEST_or_new_provider_requests': True}
    cr = _publish(root, 'VAL_PROVIDER_CERTIFICATE.json', cert)
    certificate = {**cr, 'target_contract_sha256': metadata['target_contract']['contract_sha256'],
        'source_binding_sha256': metadata['target_contract']['provider_hlc_source_binding_sha256']}
    truth = project_observed_truth(parent, provider_arrays, certificate); _validate_truth(truth, metadata['target_contract'])
    arrays = {k: truth[k] for k in TRUTH}; arrays['source_rows'] = rows
    memory = io.BytesIO(); np.savez_compressed(memory, **arrays); raw = memory.getvalue(); memory.close()
    archive = _publish(root, 'DEVELOPMENT_VAL_TARGETS.npz', raw)
    headers = {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': digest(v)} for k, v in arrays.items()}
    with np.load(archive['path'], allow_pickle=False) as saved:
        need(set(saved.files) == set(arrays) and all(digest(saved[k]) == headers[k]['sha256'] for k in arrays), 'PHYSICAL_READBACK')
    review = _publish(root, 'DEVELOPMENT_VAL_TRUTH_REVIEW.json', {
        'status': 'PASS_DEVELOPMENT_VAL_TARGETS', 'source_design': metadata['design'],
        'rows': VAL_ROWS, 'issue_ns_sha256': digest(issues), 'source_rows_sha256': digest(rows),
        'TRAIN_axis_reused': metadata['TRAIN'], 'same_frozen_TRAIN_normalization_prior': True,
        'provider_HLC_pointwise_exact': True, 'future_validity_strictly_before_TEST_seal': True,
        'activity_known_by_TF': dict(zip(TF, truth['activity_known'].sum(axis=0).tolist())),
        'certified_side_by_TF': dict(zip(TF, truth['side_known'].sum(axis=0).tolist())),
        'normalization_fits': 0, 'prior_fits': 0, 'TEST_rows': 0, 'model_constructions': 0})
    manifest = {'schema_version': SCHEMA, 'status': 'COMPLETE_DEVELOPMENT_VAL_MATERIALIZATION',
        'source_design': metadata['design'], 'feature_archive': metadata['feature_archive'],
        'target_arrays': archive, 'truth_review': review, 'rows': VAL_ROWS,
        'issue_start_inclusive': '2026-01-01', 'issue_end_exclusive': '2026-07-01',
        'normalization': metadata['normalization'], 'prior': metadata['prior'],
        'input_binding': metadata['input_binding'],
        'metadata': metadata, 'arrays': archive, 'array_headers': headers, 'certificate': certificate,
        'VAL_issue_ns_sha256': digest(issues), 'VAL_source_rows_sha256': digest(rows),
        'truth_sha256': _truth_sha(truth, metadata['target_contract']),
        'normalization_fits': 0, 'prior_fits': 0, 'TEST_rows': 0, 'model_constructions': 0}
    return _publish(root, 'DEVELOPMENT_VAL_MANIFEST.json', manifest)


def load_context(manifest_ref, shared_provider=None):
    """Reuse the TRAIN provider when supplied; never estimate statistics on VAL."""
    manifest = read(manifest_ref); metadata = manifest['metadata']
    need(manifest['status'] == 'COMPLETE_DEVELOPMENT_VAL_MATERIALIZATION'
        and metadata == build_metadata(metadata['design'])
        and manifest['source_design'] == metadata['design']
        and manifest['target_arrays'] == manifest['arrays']
        and manifest['feature_archive'] == metadata['feature_archive']
        and manifest['normalization'] == metadata['normalization']
        and manifest['prior'] == metadata['prior'] and manifest['input_binding'] == metadata['input_binding']
        and manifest['rows'] == VAL_ROWS and manifest['issue_start_inclusive'] == '2026-01-01'
        and manifest['issue_end_exclusive'] == '2026-07-01', 'MANIFEST_METADATA')
    from gx1.audit.build_native_m5_ta_feature_cache_v1 import load_snapshot
    provider = shared_provider if shared_provider is not None else load_snapshot(metadata['feature_snapshot'])
    axes = _axes(provider, metadata); positions = axes['VAL']; normalization = read(metadata['normalization']); prior = read(metadata['prior'])
    cr = manifest['certificate']; certificate = read({k: cr[k] for k in ('path', 'sha256')})
    need(certificate['issue_rows'] == VAL_ROWS and certificate['lower_ns'] == VAL_START
        and certificate['upper_ns'] == VAL_END and certificate['source_bindings'] == metadata['provider_sources'], 'VAL_CERTIFICATE')
    archive = manifest['arrays']; need(binding(archive['path']) == archive, 'VAL_TARGET_ARCHIVE_SHA')
    with np.load(archive['path'], allow_pickle=False) as saved:
        need(set(saved.files) == set(TRUTH) | {'source_rows'}, 'VAL_ARRAY_INVENTORY')
        arrays = {k: saved[k] for k in saved.files}
    for k, a in arrays.items():
        header = manifest['array_headers'][k]
        need(a.dtype.str == header['dtype'] and list(a.shape) == header['shape'] and digest(a) == header['sha256'], 'VAL_ARRAY_' + k)
        a.flags.writeable = False
    need(np.array_equal(arrays['issue_ns'], provider.issue_ns[positions])
        and np.array_equal(arrays['source_rows'], provider.source_row[positions])
        and digest(arrays['issue_ns']) == manifest['VAL_issue_ns_sha256'] == certificate['issue_ns_sha256']
        and digest(arrays['source_rows']) == manifest['VAL_source_rows_sha256'], 'VAL_EXACT_FEATURE_TARGET_AXES')
    truth = {k: arrays[k] for k in TRUTH}; truth['target_observation_certificate_ref'] = cr
    _validate_truth(truth, metadata['target_contract']); positions.flags.writeable = False
    truth_sha = _truth_sha(truth, metadata['target_contract'])
    need(truth_sha == manifest['truth_sha256'], 'VAL_CANONICAL_TRUTH_SHA')
    return {'provider': provider, 'normalization': normalization, 'prior': prior,
        'input_binding': metadata['input_binding'], 'target_contract': metadata['target_contract'],
        'positions': positions, 'source_rows': arrays['source_rows'], 'truth': truth,
        'truth_sha256': truth_sha,
        'fold_upper_ns': VAL_END, 'lower_ns': VAL_START, 'manifest': manifest_ref,
        'feature_archive_decodes': int(shared_provider is None), 'target_archive_decodes': 1}


def slice_truth(context, take):
    need(isinstance(take, np.ndarray) and take.dtype == np.int64 and take.ndim == 1
        and len(take) > 0 and np.all(take >= 0) and np.all(take < len(context['source_rows']))
        and np.all(np.diff(take) > 0), 'SLICE_ROWS')
    truth = {k: np.ascontiguousarray(context['truth'][k][take]) for k in TRUTH}
    truth['target_observation_certificate_ref'] = copy.deepcopy(context['truth']['target_observation_certificate_ref'])
    _validate_truth(truth, context['target_contract'])
    for k in TRUTH:
        truth[k].flags.writeable = False
    return truth


def packet(context, take):
    import torch
    truth = slice_truth(context, take)
    raw = context['provider'].gather(context['source_rows'][take], max_rows=len(take))
    need(set(raw) == set(('ctx_cat', 'ctx_cont', 'seq_d1', 'seq_h1', 'seq_h4', 'seq_m15', 'seq_m5', 'seq_x', 'snap_x')),
        'NINE_UNCHANGED_FEATURE_KEYS')
    need(all(isinstance(a, np.ndarray) and a.shape[0] == len(take)
        and a.dtype in (np.dtype('float32'), np.dtype('int64')) and np.isfinite(a).all() for a in raw.values()), 'FEATURE_VALUES')
    return {'features': {k: torch.from_numpy(a) for k, a in raw.items()}, 'truth': truth}
