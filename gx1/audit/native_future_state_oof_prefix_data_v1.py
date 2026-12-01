"""Bound OOF target projections and prefix statistics; no CLI or admission.

The execution owner authenticates/admit its plan and later binds completed
producer/physical-FINAL receipts. This helper preserves the authentic global
observation certificate and adds a separate, immutable projection certificate.
"""
from pathlib import Path
import hashlib
import importlib.util
import io
import re
import numpy as np

QUALIFIED_PLAN = {'path': '/home/andre2/GX1_RUNS/GX1_FOUR_IMPROVEMENTS_PREPARATION_20261201_001/OOF_PLAN_QUALIFIED.json',
                  'sha256': 'aea6e788d493fce68bed7a31224ca3bf3bffb361a702cc02db160eec997afb92'}
FOLDS = ('F1', 'F2', 'F3', 'F4')
MANIFEST_SCHEMA = 'gx1_native_future_state_oof_fold_manifest_v1'
CERTIFICATE_SCHEMA = 'gx1_native_future_state_oof_projection_certificate_v1'
COUNTERS = ('feature_cache_payload_loads', 'target_archive_loads', 'truth_fields_decoded',
            'normalization_fits', 'prior_fits', 'target_projections',
            'projection_archive_writes', 'projection_archive_readbacks',
            'projection_certificates', 'fold_manifests', 'feature_packet_gathers',
            'input_binding_writes')
# Norm/prior already have established publishers, counted by their fit calls.


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('OOF_PREFIX_DATA_' + reason)


def _owners():
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    return engine.o, engine.train, objective, cache


def _digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _ns(value):
    _need(type(value) is str and re.fullmatch(r'\d{4}-\d\d-\d\d', value) is not None, 'DATE')
    return int(np.datetime64(value, 'ns').astype(np.int64))


def _bump(counts, key):
    _need(type(counts.get(key)) is int and counts[key] >= 0, 'COUNTER_' + key)
    counts[key] += 1


def _binding(value, *, suffix=None):
    _need(type(value) is dict and set(value) == {'path', 'sha256'}
          and type(value['path']) is str and type(value['sha256']) is str
          and re.fullmatch('[0-9a-f]{64}', value['sha256']) is not None, 'REFERENCE')
    path = Path(value['path'])
    _need(path.is_absolute() and path.resolve() == path and not path.is_symlink()
          and path.is_file() and (suffix is None or path.suffix == suffix), 'CANONICAL_REFERENCE')
    return path


def _read(owner, binding):
    _binding(binding, suffix='.json')
    return owner.read(binding)


def _qualified(owner, binding):
    _need(binding == QUALIFIED_PLAN, 'QUALIFIED_PLAN_REFERENCE')
    value = _read(owner, binding)
    _need(value['schema_version'] == 'gx1_current_ta_oof_qualified_plan_v1'
          and value['status'] == 'QUALIFIED_PLAN_ONLY_EXECUTION_CLOSED'
          and [f['id'] for f in value['folds']] == list(FOLDS), 'QUALIFIED_PLAN')
    return value


def _helper(owner, qualified):
    binding = qualified['lineage']['immutable_population_count_helper']
    path = _binding(binding, suffix='.py')
    _need(owner.ref(path) == binding, 'COUNT_HELPER_BYTES')
    spec = importlib.util.spec_from_file_location('gx1_bound_oof_prefix_count_helper', path)
    _need(spec is not None and spec.loader is not None, 'COUNT_HELPER_SPEC')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    _need(owner.ref(path) == binding, 'COUNT_HELPER_BOOKEND')
    return module


def artifact_names():
    return tuple(name for fold in FOLDS for name in (
        fold + '_FIT_TARGETS.npz', fold + '_FIT_CERTIFICATE.json',
        fold + '_SCORE_TARGETS.npz', fold + '_SCORE_CERTIFICATE.json',
        fold + '_NORMALIZATION.json', fold + '_PRIOR.json',
        fold + '_INPUT_BINDING.json', fold + '_MANIFEST.json'))


def _canonical_metadata(owner, qualified):
    sources = qualified['source_bindings']
    dataset_ref = sources['canonical_TRAIN_dataset']; snapshot_ref = sources['feature_snapshot']
    dataset = _read(owner, dataset_ref); snapshot = _read(owner, snapshot_ref)
    _need(dataset['arrays'] == sources['canonical_TRAIN_truth_archive']
          and snapshot['archive'] == sources['existing_features']
          and dataset['contract']['contract_sha256'] == qualified['canonical_population']['target_contract_sha256']
          and dataset['cutoff_ns'] == _ns(qualified['canonical_population']['TRAIN_end_exclusive']),
          'CANONICAL_SOURCE_BINDINGS')
    return dataset_ref, snapshot_ref, dataset, snapshot


def _project(truth, take, upper, fields, objective, target):
    projected = {k: np.ascontiguousarray(truth[k][take]).copy() for k in fields}
    mature = projected['target_present'] & (projected['validity_ns'] < upper)
    projected['mature'] = mature
    for key in ('state_window_complete', 'partial_range_active', 'activity_known', 'activity',
                'side_known', 'side_up', 'provider_hlc_observed', 'state_hlc_observed'):
        projected[key] &= mature
    # Target dates/presence/nominal source completeness are unchanged source facts.
    projected['target_observation_certificate_ref'] = dict(truth['target_observation_certificate_ref'])
    objective._native_future_state_truth(projected, rows=len(take), fold_upper_ns=upper, target_contract=target)
    for key in fields: projected[key].flags.writeable = False
    return projected


def _headers(arrays):
    return {k: {'dtype': v.dtype.str, 'shape': list(v.shape), 'sha256': _digest(v)}
            for k, v in arrays.items()}


def _geometry(train, masks, source_rows, issue_ns):
    batches = train.core.all_score_batches(np.arange(len(issue_ns), dtype=np.int64), 96)
    known = [int(masks['activity'][take].sum()) for take in batches]
    schedule = train.make_schedule(source_rows, issue_ns, batch_rows=96, passes=2,
                                   known_activity_by_batch=known)
    return {'batch_rows': 96, 'passes': 2, 'batches_per_pass': len(batches),
        'tail_rows': len(batches[-1]), 'known_activity_by_batch': known,
        'batch_source_rows_sha256': schedule['batch_source_rows_sha256'],
        'batch_issue_ns_sha256': schedule['batch_issue_ns_sha256'],
        'schedule': schedule, 'eval_batch_rows': 256,
        'eval_batches': (len(issue_ns) + 255) // 256,
        'eval_tail_rows': (len(issue_ns) - 1) % 256 + 1}


def _projection_metrics(truth, source_rows, objective, target, upper):
    masks = objective._native_future_state_truth(truth, rows=len(source_rows),
        fold_upper_ns=upper, target_contract=target)
    return {'rows': len(source_rows), 'issue_ns_sha256': _digest(truth['issue_ns']),
        'source_rows_sha256': _digest(source_rows),
        'truth_sha256': objective.native_future_state_truth_sha256(truth, target_contract=target),
        'max_issue_ns': int(truth['issue_ns'].max()),
        'max_validity_ns': int(truth['validity_ns'][truth['target_present']].max()),
        'target_start_ns_sha256': _digest(truth['target_start_ns']),
        'side_mask_sha256': _digest(masks['side']), 'activity_mask_sha256': _digest(masks['activity']),
        'all_TF_maturity_sha256': _digest(truth['mature']),
        'side_up_sha256': _digest(truth['side_up']), 'activity_sha256': _digest(truth['activity'])}, masks


def materialize(plan, root, counts):
    """One canonical target/provider decode, four exact prefix norm/prior fits."""
    owner, train, objective, cache = _owners(); root = Path(root)
    _need(root.is_absolute() and root.resolve() == root and root.is_dir() and not root.is_symlink(), 'OUTPUT_ROOT')
    qualified_ref = plan['inputs']['OOF_plan']; qualified = _qualified(owner, qualified_ref)
    dataset_ref, snapshot_ref, dataset, snapshot = _canonical_metadata(owner, qualified)
    _need(plan['inputs']['dataset'] == dataset_ref and plan['inputs']['source_snapshot'] == snapshot_ref
          and plan['inputs']['target_arrays'] == dataset['arrays']
          and plan['inputs']['feature_archive'] == snapshot['archive'], 'PLAN_SOURCE_INPUTS')
    helper = _helper(owner, qualified); draft = _read(owner, qualified['lineage']['immutable_DRAFT'])
    target = dataset['contract']; fields = train.all_tf_provider_hlc_truth_fields(target)
    _need(len(fields) == 14, 'CANONICAL_TRUTH_FIELDS')
    _bump(counts, 'feature_cache_payload_loads'); provider = cache.load_snapshot(snapshot_ref)
    lower = _ns(qualified['canonical_population']['TRAIN_start_inclusive'])
    upper = _ns(qualified['canonical_population']['TRAIN_end_exclusive'])
    positions = np.flatnonzero((provider.issue_ns >= lower) & (provider.issue_ns < upper)).astype(np.int64)
    issues = provider.issue_ns[positions]; source_rows = provider.source_row[positions]
    canonical = qualified['canonical_population']
    _need(len(positions) == canonical['TRAIN_rows'] and _digest(issues) == canonical['TRAIN_issue_ns_sha256']
          and _digest(source_rows) == canonical['TRAIN_source_rows_sha256']
          and provider.input_ready[positions].all(), 'CANONICAL_FEATURE_CLOCK')
    _bump(counts, 'target_archive_loads')
    truth = train.load_all_tf_provider_hlc_target_truth(dataset_ref,
        expected_issue_ns=issues, target_contract=target, fold_upper_ns=upper)
    _need(type(counts.get('truth_fields_decoded')) is int, 'TRUTH_COUNTER')
    counts['truth_fields_decoded'] += len(fields)
    before = {k: _digest(truth[k]) for k in fields}
    _need(before == qualified['canonical_truth_array_sha256'], 'QUALIFIED_CANONICAL_TRUTH')
    actual = helper.count_plan_populations(truth, source_rows, draft)
    result = {}
    for fold in qualified['folds']:
        fold_id = fold['id']; existing = actual['folds'][fold_id]
        _need(existing['fit'] == fold['fit_population'] and existing['score'] == fold['score_population'], 'QUALIFIED_FOLD_COUNTS_' + fold_id)
        fit_end = _ns(fold['fit_end_exclusive']); score_start = _ns(fold['score_start_inclusive'])
        score_end = _ns(fold['score_end_exclusive'])
        fit = (truth['issue_ns'] >= lower) & (truth['issue_ns'] < fit_end) & helper._maturity(truth, fit_end).all(axis=1)
        score = (truth['issue_ns'] >= score_start) & (truth['issue_ns'] < score_end)
        projected = {}; descriptors = {}
        for population, selected, lo, hi in (('fit', fit, lower, fit_end), ('score', score, score_start, score_end)):
            _bump(counts, 'target_projections'); take = np.flatnonzero(selected).astype(np.int64)
            own = _project(truth, take, hi, fields, objective, target)
            rows = np.ascontiguousarray(source_rows[take]); rows.flags.writeable = False
            values = {k: own[k] for k in fields}; values['source_rows'] = rows
            metrics, masks = _projection_metrics(own, rows, objective, target, hi)
            headers = _headers(values); payload = io.BytesIO(); np.savez_compressed(payload, **values)
            prefix = fold_id + '_' + population.upper()
            _bump(counts, 'projection_archive_writes')
            arrays_ref = owner.development_publish(root, prefix + '_TARGETS.npz', payload.getvalue())
            certificate = {'schema_version': CERTIFICATE_SCHEMA, 'model_input': False,
                'fold_id': fold_id, 'population_role': population.upper(), 'OOF_plan': qualified_ref,
                'source_dataset': dataset_ref, 'source_snapshot': snapshot_ref,
                'source_observation_certificate': truth['target_observation_certificate_ref'],
                'target_contract_sha256': target['contract_sha256'], 'lower_ns': lo, 'upper_ns': hi,
                'selection': fold[population + '_population'], 'arrays': arrays_ref,
                'array_headers': headers, **metrics,
                'projection_rule': 'source facts unchanged; mature=present&validity<cutoff; dependent truth flags AND mature; unknown SIDE never FLAT'}
            geometry = _geometry(train, masks, rows, own['issue_ns']) if population == 'fit' else None
            if geometry is not None: certificate['geometry'] = geometry
            _bump(counts, 'projection_certificates')
            cert_ref = owner.development_publish(root, prefix + '_CERTIFICATE.json', certificate)
            descriptors[population] = {'certificate': cert_ref, 'arrays': arrays_ref,
                'array_headers': headers, 'lower_ns': lo, 'upper_ns': hi, **metrics,
                **({'geometry': geometry} if geometry is not None else {})}
            _bump(counts, 'projection_archive_readbacks')
            _read_projection(owner, train, objective, helper, qualified, fold, population,
                descriptors[population], certificate, target)
            projected[population] = (own, rows)
        fit_truth, fit_rows = projected['fit']
        _bump(counts, 'normalization_fits')
        normalization = cache.fit_technical_only_normalization(provider,
            fit_source_rows=fit_rows, cutoff_ns=fit_end)
        norm_ref = owner.development_publish(root, fold_id + '_NORMALIZATION.json', normalization)
        _bump(counts, 'prior_fits')
        prior = objective.fit_native_future_state_train_prior(truth=fit_truth,
            fold_upper_ns=fit_end, target_contract=target)
        prior_ref = owner.development_publish(root, fold_id + '_PRIOR.json', prior)
        binding = provider.input_binding(normalization); _bump(counts, 'input_binding_writes')
        binding_ref = owner.development_publish(root, fold_id + '_INPUT_BINDING.json', binding)
        manifest = {'schema_version': MANIFEST_SCHEMA, 'fold_id': fold_id,
            'OOF_plan': qualified_ref, 'source_dataset': dataset_ref, 'source_snapshot': snapshot_ref,
            'source_observation_certificate': truth['target_observation_certificate_ref'],
            'target_contract': target, 'fit': descriptors['fit'], 'score': descriptors['score'],
            'normalization': norm_ref, 'prior': prior_ref, 'input_binding': binding,
            'input_binding_ref': binding_ref, 'normalization_sha256': norm_ref['sha256'],
            'prior_sha256': prior_ref['sha256'], 'feature_payloads_copied': 0,
            'model_or_optimizer_constructions': 0, 'neural_forwards': 0, 'TEST_rows': 0}
        _bump(counts, 'fold_manifests')
        manifest_ref = owner.development_publish(root, fold_id + '_MANIFEST.json', manifest)
        metadata(manifest_ref)
        result[fold_id] = manifest_ref
    _need(before == {k: _digest(truth[k]) for k in fields}, 'CANONICAL_TRUTH_UNCHANGED')
    return {'folds': result, 'counts': dict(counts)}


def _read_projection(owner, train, objective, helper, qualified, fold, population, descriptor, certificate, target):
    binding = descriptor['arrays']; _binding(binding, suffix='.npz')
    _need(owner.ref(binding['path']) == binding, 'PROJECTION_ARRAY_SHA')
    fields = train.all_tf_provider_hlc_truth_fields(target)
    with np.load(binding['path'], allow_pickle=False) as archive:
        _need(set(archive.files) == set(fields) | {'source_rows'}, 'PROJECTION_ARRAY_INVENTORY')
        arrays = {k: archive[k] for k in archive.files}
    _need(owner.ref(binding['path']) == binding and _headers(arrays) == descriptor['array_headers'] == certificate['array_headers'], 'PROJECTION_HEADERS_BOOKEND')
    truth = {k: arrays[k] for k in fields}; truth['target_observation_certificate_ref'] = dict(certificate['source_observation_certificate'])
    rows = arrays['source_rows']; n = descriptor['rows']
    _need(rows.dtype == np.int64 and rows.shape == (n,) and np.all(np.diff(rows) > 0), 'PROJECTION_SOURCE_ROWS')
    _need(np.all((truth['issue_ns'] >= descriptor['lower_ns']) & (truth['issue_ns'] < descriptor['upper_ns'])), 'PROJECTION_ISSUE_DOMAIN')
    observed, masks = _projection_metrics(truth, rows, objective, target, descriptor['upper_ns'])
    _need(all(descriptor.get(k) == v and certificate.get(k) == v for k, v in observed.items()), 'PROJECTION_IDENTITY')
    expected = fold[population + '_population']
    _need(observed['rows'] == expected['rows'] and observed['issue_ns_sha256'] == expected['issue_ns_sha256']
          and observed['source_rows_sha256'] == expected['source_rows_sha256']
          and helper._support(truth, np.ones(n, np.bool_), truth['mature']) == expected['support'], 'PROJECTION_QUALIFIED_SUPPORT')
    if population == 'fit':
        _need(truth['mature'].all() and _geometry(train, masks, rows, truth['issue_ns']) == descriptor['geometry'] == certificate['geometry'], 'FIT_MATURITY_GEOMETRY')
    for value in arrays.values(): value.flags.writeable = False
    return truth, rows


def metadata(manifest_ref):
    """Authenticate only JSON/certificates/statistics; never NPZ/PT/model work."""
    owner, train, objective, _ = _owners(); manifest = _read(owner, manifest_ref)
    _need(manifest['schema_version'] == MANIFEST_SCHEMA and manifest['fold_id'] in FOLDS, 'MANIFEST_SCHEMA')
    qualified = _qualified(owner, manifest['OOF_plan']); dataset_ref, snapshot_ref, dataset, _ = _canonical_metadata(owner, qualified)
    _need(manifest['source_dataset'] == dataset_ref and manifest['source_snapshot'] == snapshot_ref
          and manifest['target_contract'] == dataset['contract']
          and manifest['source_observation_certificate'] == dataset['target_observation_certificate_ref'], 'MANIFEST_SOURCE_IDENTITY')
    fold = next(f for f in qualified['folds'] if f['id'] == manifest['fold_id'])
    certificates = {}
    for population in ('fit', 'score'):
        descriptor = manifest[population]; certificate = _read(owner, descriptor['certificate'])
        expected = fold[population + '_population']; lo = _ns(fold['fit_start_inclusive'] if population == 'fit' else fold['score_start_inclusive'])
        hi = _ns(fold['fit_end_exclusive'] if population == 'fit' else fold['score_end_exclusive'])
        _need(certificate['schema_version'] == CERTIFICATE_SCHEMA and certificate['model_input'] is False
              and certificate['fold_id'] == manifest['fold_id'] and certificate['population_role'] == population.upper()
              and certificate['OOF_plan'] == manifest['OOF_plan'] and certificate['source_dataset'] == dataset_ref
              and certificate['source_snapshot'] == snapshot_ref
              and certificate['source_observation_certificate'] == manifest['source_observation_certificate']
              and certificate['target_contract_sha256'] == manifest['target_contract']['contract_sha256']
              and certificate['selection'] == expected and certificate['arrays'] == descriptor['arrays']
              and certificate['array_headers'] == descriptor['array_headers']
              and certificate['lower_ns'] == descriptor['lower_ns'] == lo
              and certificate['upper_ns'] == descriptor['upper_ns'] == hi
              and certificate['rows'] == descriptor['rows'] == expected['rows']
              and certificate['issue_ns_sha256'] == descriptor['issue_ns_sha256'] == expected['issue_ns_sha256']
              and certificate['source_rows_sha256'] == descriptor['source_rows_sha256'] == expected['source_rows_sha256'], 'PROJECTION_CERTIFICATE_' + population)
        for key in ('truth_sha256', 'target_start_ns_sha256', 'side_mask_sha256',
                    'activity_mask_sha256', 'all_TF_maturity_sha256', 'side_up_sha256', 'activity_sha256'):
            _need(type(descriptor.get(key)) is str and re.fullmatch('[0-9a-f]{64}', descriptor[key]) is not None
                  and certificate.get(key) == descriptor[key], 'PROJECTION_METADATA_HASH_' + key)
        for key in ('max_issue_ns', 'max_validity_ns'):
            _need(type(descriptor.get(key)) is int and certificate.get(key) == descriptor[key], 'PROJECTION_METADATA_TIME_' + key)
        if population == 'fit':
            geometry = descriptor['geometry']; schedule = geometry['schedule']
            _need(certificate['geometry'] == geometry and schedule == train.seal({k: v for k, v in schedule.items() if k != 'contract_sha256'})
                  and schedule['rows'] == descriptor['rows'] and schedule['batch_rows'] == geometry['batch_rows'] == 96
                  and schedule['passes'] == geometry['passes'] == 2
                  and schedule['source_rows_sha256'] == descriptor['source_rows_sha256']
                  and schedule['issue_ns_sha256'] == descriptor['issue_ns_sha256']
                  and geometry['known_activity_by_batch'] == schedule['known_activity_by_batch']
                  and geometry['batch_source_rows_sha256'] == schedule['batch_source_rows_sha256']
                  and geometry['batch_issue_ns_sha256'] == schedule['batch_issue_ns_sha256']
                  and descriptor['max_issue_ns'] < hi and descriptor['max_validity_ns'] < hi, 'FIT_METADATA_GEOMETRY')
        _binding(descriptor['arrays'], suffix='.npz')
        certificates[population] = certificate
    normalization = _read(owner, manifest['normalization']); prior = objective.require_native_future_state_train_prior(
        _read(owner, manifest['prior']), target_contract=manifest['target_contract'])
    binding = _read(owner, manifest['input_binding_ref']); fit = manifest['fit']; norm_pop = normalization['fit_population']; prior_pop = prior['fit_population']
    _need(manifest['normalization_sha256'] == manifest['normalization']['sha256']
          and manifest['prior_sha256'] == manifest['prior']['sha256']
          and binding == manifest['input_binding']
          and binding['input_normalization_sha256'] == normalization['contract_sha256']
          and norm_pop['cutoff_ns'] == prior_pop['cutoff_ns'] == fit['upper_ns']
          and norm_pop['issue_rows'] == prior_pop['issue_rows'] == fit['rows']
          and norm_pop['selected_issue_ns_sha256'] == prior_pop['issue_ns_sha256'] == fit['issue_ns_sha256']
          and norm_pop['selected_source_rows_sha256'] == fit['source_rows_sha256']
          and prior_pop['truth_sha256'] == fit['truth_sha256'], 'OWN_FIT_STATISTICS_BINDING')
    return {'manifest': manifest_ref, 'manifest_value': manifest, 'qualified_plan': qualified,
        'fold': fold, 'certificates': certificates, 'normalization': normalization, 'prior': prior}


def load_context(manifest_ref, *, population='fit', shared_provider=None):
    _need(type(population) is str and population in ('fit', 'score'), 'POPULATION')
    owner, train, objective, cache = _owners(); checked = metadata(manifest_ref)
    manifest = checked['manifest_value']; descriptor = manifest[population]
    provider = cache.load_snapshot(manifest['source_snapshot']) if shared_provider is None else shared_provider
    _need(provider.input_binding(checked['normalization']) == manifest['input_binding'], 'CURRENT_PROVIDER_STATISTICS')
    helper = _helper(owner, checked['qualified_plan'])
    truth, rows = _read_projection(owner, train, objective, helper, checked['qualified_plan'],
        checked['fold'], population, descriptor, checked['certificates'][population], manifest['target_contract'])
    positions = np.searchsorted(provider.issue_ns, truth['issue_ns']).astype(np.int64)
    _need(np.all(positions < len(provider.issue_ns)) and np.array_equal(provider.issue_ns[positions], truth['issue_ns'])
          and np.array_equal(provider.source_row[positions], rows) and provider.input_ready[positions].all(), 'CURRENT_PROVIDER_ROWS')
    positions.flags.writeable = False
    return {'provider': provider, 'normalization': checked['normalization'], 'prior': checked['prior'],
        'input_binding': manifest['input_binding'], 'input_binding_ref': manifest['input_binding_ref'],
        'target_contract': manifest['target_contract'], 'truth': truth, 'source_rows': rows,
        'positions': positions, 'truth_sha256': descriptor['truth_sha256'], 'rows': descriptor['rows'],
        'lower_ns': descriptor['lower_ns'], 'fold_upper_ns': descriptor['upper_ns'],
        'issue_ns_sha256': descriptor['issue_ns_sha256'], 'source_rows_sha256': descriptor['source_rows_sha256'],
        'manifest': manifest_ref, 'projection_certificate': descriptor['certificate'],
        'population': population, 'population_role': population.upper(),
        'feature_archive_decodes': int(shared_provider is None), 'target_archive_decodes': 1}


def packet(context, take):
    """Exactly nine genuine feature keys; projected truth remains separate."""
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import _native_bar_feature_keys
    _, train, _, _ = _owners()
    _need(isinstance(take, np.ndarray) and take.dtype == np.int64 and take.ndim == 1
          and len(take) > 0 and np.all(take >= 0) and np.all(take < context['rows'])
          and np.all(np.diff(take) > 0), 'PACKET_ROWS')
    truth = train.slice_all_tf_provider_hlc_truth(context['truth'], take,
        target_contract=context['target_contract'], fold_upper_ns=context['fold_upper_ns'])
    raw = context['provider'].gather(context['source_rows'][take], max_rows=len(take))
    expected = _native_bar_feature_keys(context['input_binding'])
    _need(type(raw) is dict and len(expected) == 9 and set(raw) == set(expected)
          and all(isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == len(take)
                  and v.dtype in (np.dtype('float32'), np.dtype('int64')) and np.isfinite(v).all() for v in raw.values()), 'GENUINE_FEATURES')
    return {'features': {k: torch.from_numpy(v) for k, v in raw.items()}, 'truth': truth}
