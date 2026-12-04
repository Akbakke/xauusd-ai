"""Bound OOF target projections and prefix statistics; no CLI or admission.

The execution owner authenticates/admit its plan and later binds completed
producer/physical-FINAL receipts. This helper preserves the authentic global
observation certificate and adds a separate, immutable projection certificate.
"""
from pathlib import Path
import hashlib
import importlib.util
import io
import json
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
H4_TEMPORAL_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FIT_TEMPORAL_DATA_BINDING_DESIGN_001.json',
    'sha256': '875e99e2d0d32b8d607e81b0dada79a0dafb77cced60ca4f6e8a8354c1050580'}
H4_TEMPORAL_SCHEMA = 'gx1_H4_fixed_temporal_data_manifest_v1'
H4_TEMPORAL_COUNTERS = ('feature_cache_payload_loads', 'parent_target_archive_loads',
    'parent_truth_fields_decoded', 'cached_H4_archive_loads', 'cached_H4_arrays_decoded',
    'normalization_fits', 'H4_prior_fits', 'cached_H4_target_splits',
    'target_archive_writes', 'target_archive_readbacks', 'target_certificates',
    'task_contract_writes', 'input_binding_writes', 'manifests')
_H4_KEYS = ('issue_ns', 'source_rows', 'preference_class', 'preference_mask', 'preference_available_ns')
_H4_SCHEMA = 'gx1_H4_conservative_bound_preference_v1'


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
    if manifest.get('schema_version') == H4_TEMPORAL_SCHEMA:
        return _h4_temporal_metadata(owner, manifest_ref, manifest)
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
    if checked['manifest_value'].get('schema_version') == H4_TEMPORAL_SCHEMA:
        return _load_h4_temporal_context(checked, population, shared_provider)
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


def _h4_temporal_source(owner, design_ref):
    """Exact immutable single split; only metadata is read here."""
    from gx1.audit import native_ta_feature_evidence_v1 as pure
    _need(design_ref == H4_TEMPORAL_DESIGN, 'H4_TEMPORAL_DESIGN_REFERENCE')
    design = _read(owner, design_ref)
    _need(design['schema_version'] == 'gx1_H4_fixed_temporal_data_binding_design_v1'
        and design['status'] == 'ADOPTED_SOURCE_PREPARATION_ONLY_NO_EXECUTION'
        and (design['lower_ns'], design['cutoff_ns'], design['upper_ns']) ==
            (_ns('2021-01-01'), _ns('2021-07-01'), _ns('2022-01-01'))
        and all(design[k] is False for k in ('statistics_materialization_authorized',
            'new_fit_admitted', 'training_authorized', 'NN_forwards_authorized',
            'TEST_authorized', 'trading_authority')), 'H4_TEMPORAL_DESIGN')
    parent = metadata(design['base_fold_manifest'])
    base = parent['manifest_value']; cached = _read(owner, design['cached_H4_certificate'])
    cohort = _read(owner, design['cohort_binding'])
    _need(base['schema_version'] == MANIFEST_SCHEMA and base['fold_id'] == 'F1'
        and base['fit']['lower_ns'] == design['lower_ns'] and base['fit']['upper_ns'] == design['upper_ns']
        and cached['schema_version'] == _H4_SCHEMA + '_target_certificate'
        and cached == pure._seal({k: v for k, v in cached.items() if k != 'contract_sha256'})
        and cached['fold_id'] == 'F1' and cached['population_role'] == 'FIT'
        and cached['rows'] == base['fit']['rows'] == cohort['full_axis_rows']
        and cached['known_rows'] == cohort['full_cached_known']
        and cached['unknown_rows'] == cohort['full_cached_UNKNOWN']
        and cached['rows'] == cached['known_rows'] + cached['unknown_rows']
        and cached['fit_cutoff_ns'] == design['upper_ns']
        and cached['issue_ns_sha256'] == base['fit']['issue_ns_sha256']
        and cached['source_rows_sha256'] == base['fit']['source_rows_sha256']
        and set(cached['array_headers']) == set(_H4_KEYS)
        and cohort['outer_earlier_axis_preserved'] is True
        and cohort['fit_known_endpoint_strictly_before_control'] is True, 'H4_TEMPORAL_PARENT_COHORT')
    source = _read(owner, cached['source_certificate']); schema = _read(owner, cached['source_schema'])
    task = pure.h4_preference_fit_contract(source_certificate=source,
        source_certificate_ref=cached['source_certificate'], source_schema=schema,
        source_schema_ref=cached['source_schema'], fit_cutoff_ns=design['upper_ns'],
        expected_class_counts=cached['class_counts'], design_ref=cached['design_ref'])
    _need(task['contract_sha256'] == cached['task_contract_sha256']
        and all(cached[k] == task[k] for k in ('source_arrays', 'source_schema', 'source_certificate',
            'original_target_contract_sha256', 'issue_ns_sha256', 'source_rows_sha256', 'rows')),
        'H4_TEMPORAL_PARENT_TASK')
    _binding(design['cached_H4_targets'], suffix='.npz')
    for population, key, expected in (('fit', 'earlier_FIT', 'earlier'), ('score', 'later_CONTROL', 'later')):
        selected = cohort['split'][key]; headers = selected['array_headers']; n = selected['rows']
        _need(all(type(selected[k]) is int and selected[k] >= 0
            and selected[k] == design[expected][k] for k in ('rows', 'known_rows', 'UNKNOWN_rows'))
            and selected['rows'] == selected['known_rows'] + selected['UNKNOWN_rows']
            and selected['class_counts'] == design[expected]['class_counts']
            and len(selected['class_counts']) == 3
            and all(type(v) is int and v > 0 for v in selected['class_counts'])
            and sum(selected['class_counts']) == selected['known_rows']
            and set(headers) == set(_H4_KEYS)
            and all(headers[k]['shape'] == [n]
                and headers[k]['dtype'] == ('|b1' if k == 'preference_mask' else '<i8')
                and re.fullmatch('[0-9a-f]{64}', headers[k]['sha256']) for k in _H4_KEYS)
            and re.fullmatch('[0-9a-f]{64}', selected['source_position_sha256']) is not None,
            'H4_TEMPORAL_SPLIT_' + population)
    _need(design['earlier']['rows'] + design['later']['rows'] == cached['rows']
        and cohort['full_cached_known'] - design['earlier']['known_rows'] - design['later']['known_rows']
            == cohort['boundary_known_censored'], 'H4_TEMPORAL_PARTITION')
    return pure, design, cohort, parent, cached, task


def _h4_temporal_selection(design, cohort, population):
    lo, hi, key = ((design['lower_ns'], design['cutoff_ns'], 'earlier_FIT') if population == 'fit'
        else (design['cutoff_ns'], design['upper_ns'], 'later_CONTROL'))
    return lo, hi, cohort['split'][key]


def _h4_temporal_task(pure, design, cohort, parent_task):
    lo, hi, selected = _h4_temporal_selection(design, cohort, 'fit')
    body = {k: v for k, v in parent_task.items() if k != 'contract_sha256'}
    body.update(design_ref=dict(H4_TEMPORAL_DESIGN), rows=selected['rows'], lower_ns=lo, fit_cutoff_ns=hi,
        expected_class_counts=list(selected['class_counts']), expected_known_rows=selected['known_rows'],
        issue_ns_sha256=selected['array_headers']['issue_ns']['sha256'],
        source_rows_sha256=selected['array_headers']['source_rows']['sha256'],
        cached_H4_certificate=design['cached_H4_certificate'], cached_H4_targets=design['cached_H4_targets'],
        cohort_binding=design['cohort_binding'], base_fold_manifest=design['base_fold_manifest'],
        parent_task_contract_sha256=parent_task['contract_sha256'],
        cohort_rule='cached_H4_known AND issue+horizon<own_cutoff; preserve full outer issue axis')
    return pure._seal(body)


def _read_h4_temporal_arrays(owner, binding, headers):
    _binding(binding, suffix='.npz')
    _need(owner.ref(binding['path']) == binding, 'H4_TEMPORAL_ARRAY_BYTES')
    with np.load(binding['path'], allow_pickle=False) as archive:
        _need(set(archive.files) == set(_H4_KEYS), 'H4_TEMPORAL_ARRAY_INVENTORY')
        arrays = {k: archive[k] for k in _H4_KEYS}
    _need(owner.ref(binding['path']) == binding and _headers(arrays) == headers, 'H4_TEMPORAL_ARRAY_HEADERS')
    for value in arrays.values(): value.flags.writeable = False
    return arrays


def _h4_temporal_target_domain(arrays, lo, hi):
    issue, rows = arrays['issue_ns'], arrays['source_rows']; n = len(issue)
    label, known, available = (arrays[k] for k in ('preference_class', 'preference_mask', 'preference_available_ns'))
    horizon = 240 * 60_000_000_000
    _need(n > 0 and all(a.shape == (n,) and a.dtype == (np.bool_ if k == 'preference_mask' else np.int64)
        for k, a in arrays.items()) and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0)
        and np.all(rows >= 0) and np.all(issue >= lo) and np.all(issue < hi)
        and np.all(issue % 300_000_000_000 == 0) and np.all(issue <= np.iinfo(np.int64).max - horizon)
        and np.isin(label[known], (0, 1, 2)).all() and np.all(label[~known] == -1)
        and np.array_equal(available, np.where(known, issue + horizon, -1))
        and np.all(available[known] < hi), 'H4_TEMPORAL_UNKNOWN_MATURITY')


def _h4_temporal_certificate(pure, arrays, task, design, population):
    known = arrays['preference_mask']; active = np.flatnonzero(known).astype(np.int64)
    lo, hi = ((design['lower_ns'], design['cutoff_ns']) if population == 'fit'
        else (design['cutoff_ns'], design['upper_ns']))
    _h4_temporal_target_domain(arrays, lo, hi)
    return pure._seal({'schema_version': _H4_SCHEMA + '_target_certificate',
        'task_contract_sha256': task['contract_sha256'], 'class_order': ['UP', 'DOWN', 'UNRESOLVED'],
        'fold_id': 'F1', 'population_role': 'FIT' if population == 'fit' else 'CONTROL',
        'rows': len(known), 'known_rows': len(active), 'unknown_rows': len(known) - len(active),
        'class_counts': np.bincount(arrays['preference_class'][known], minlength=3).tolist(),
        'fit_cutoff_ns': hi, 'lower_ns': lo,
        **{k: task[k] for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref',
            'original_target_contract_sha256', 'cached_H4_certificate', 'cached_H4_targets',
            'cohort_binding', 'base_fold_manifest')},
        'issue_ns_sha256': _digest(arrays['issue_ns']), 'source_rows_sha256': _digest(arrays['source_rows']),
        'common_known_mask_sha256': _digest(known), 'active_FIT_rows_sha256': _digest(active),
        'active_FIT_issue_ns_sha256': _digest(arrays['issue_ns'][known]),
        'active_FIT_source_rows_sha256': _digest(arrays['source_rows'][known]),
        'array_headers': _headers(arrays), 'target_statistics_fits': 0, 'new_target_materializations': 1,
        'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0,
        'input_normalization_refit': False, 'SCORE_rows': 0, 'TEST_rows': 0})


def materialize_h4_temporal_data(design_ref, root, counts):
    """One prefix norm/H4 prior and two cached label splits; no feature/truth archive copies."""
    owner, train, _, cache = _owners(); root = Path(root)
    _need(root.is_absolute() and root.resolve() == root and root.is_dir() and not root.is_symlink(), 'OUTPUT_ROOT')
    _need(set(counts) == set(H4_TEMPORAL_COUNTERS) and all(type(v) is int and v == 0 for v in counts.values()),
        'H4_TEMPORAL_INITIAL_COUNTERS')
    pure, design, cohort, _, cached, parent_task = _h4_temporal_source(owner, design_ref)
    parent = load_context(design['base_fold_manifest'], population='fit')
    counts['feature_cache_payload_loads'] += parent['feature_archive_decodes']
    counts['parent_target_archive_loads'] += parent['target_archive_decodes']
    counts['parent_truth_fields_decoded'] += len(train.all_tf_provider_hlc_truth_fields(parent['target_contract']))
    original = _read_h4_temporal_arrays(owner, design['cached_H4_targets'], cached['array_headers'])
    _bump(counts, 'cached_H4_archive_loads'); counts['cached_H4_arrays_decoded'] += len(original)
    _h4_temporal_target_domain(original, design['lower_ns'], design['upper_ns'])
    _need(np.array_equal(original['issue_ns'], parent['truth']['issue_ns'])
        and np.array_equal(original['source_rows'], parent['source_rows']), 'H4_TEMPORAL_PARENT_AXIS')
    before = _headers(original); task = _h4_temporal_task(pure, design, cohort, parent_task)
    task_raw = (json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    _bump(counts, 'task_contract_writes')
    task_ref = owner.development_publish(root, 'H4_TEMPORAL_TASK_CONTRACT.json', task_raw)
    descriptors = {}; splits = {}; certificates = {}
    for population in ('fit', 'score'):
        lo, hi, selected = _h4_temporal_selection(design, cohort, population)
        take = np.flatnonzero((original['issue_ns'] >= lo) & (original['issue_ns'] < hi)).astype(np.int64)
        arrays = {k: np.ascontiguousarray(a[take]).copy() for k, a in original.items()}
        known = arrays['preference_mask'] & (arrays['issue_ns'] + task['horizon_ns'] < hi)
        arrays['preference_mask'] = known
        arrays['preference_class'][~known] = -1; arrays['preference_available_ns'][~known] = -1
        _need(_digest(take) == selected['source_position_sha256']
            and _headers(arrays) == selected['array_headers'], 'H4_TEMPORAL_MEASURED_SPLIT')
        certificate = _h4_temporal_certificate(pure, arrays, task, design, population)
        _need(certificate['class_counts'] == selected['class_counts']
            and certificate['known_rows'] == selected['known_rows'], 'H4_TEMPORAL_SPLIT_COUNTS')
        _bump(counts, 'cached_H4_target_splits'); payload = io.BytesIO(); np.savez_compressed(payload, **arrays)
        prefix = 'H4_TEMPORAL_' + ('FIT' if population == 'fit' else 'CONTROL')
        _bump(counts, 'target_archive_writes')
        arrays_ref = owner.development_publish(root, prefix + '_TARGETS.npz', payload.getvalue())
        _bump(counts, 'target_certificates')
        cert_ref = owner.development_publish(root, prefix + '_CERTIFICATE.json', certificate)
        _bump(counts, 'target_archive_readbacks')
        _read_h4_temporal_arrays(owner, arrays_ref, certificate['array_headers'])
        descriptors[population] = {'arrays': arrays_ref, 'certificate': cert_ref,
            'lower_ns': lo, 'upper_ns': hi, 'selection': selected}
        splits[population] = arrays; certificates[population] = certificate
    _need(_headers(original) == before, 'H4_TEMPORAL_CACHED_UNCHANGED')
    _bump(counts, 'normalization_fits')
    normalization = cache.fit_technical_only_normalization(parent['provider'],
        fit_source_rows=splits['fit']['source_rows'], cutoff_ns=design['cutoff_ns'])
    norm_ref = owner.development_publish(root, 'H4_TEMPORAL_NORMALIZATION.json', normalization)
    _bump(counts, 'H4_prior_fits')
    prior = pure.fit_h4_preference_class_prior(targets=splits['fit'], target_certificate=certificates['fit'],
        task_contract=task, task_contract_ref=task_ref, max_rows=design['earlier']['rows'])
    prior_ref = owner.development_publish(root, 'H4_TEMPORAL_PRIOR.json', prior)
    binding = parent['provider'].input_binding(normalization); _bump(counts, 'input_binding_writes')
    binding_ref = owner.development_publish(root, 'H4_TEMPORAL_INPUT_BINDING.json', binding)
    manifest = {'schema_version': H4_TEMPORAL_SCHEMA, 'fold_id': 'F1', 'design': design_ref,
        **{k: design[k] for k in ('base_fold_manifest', 'cohort_binding', 'cached_H4_certificate', 'cached_H4_targets')},
        'source_snapshot': _read(owner, design['base_fold_manifest'])['source_snapshot'],
        'fit': descriptors['fit'], 'score': descriptors['score'], 'task_contract': task_ref,
        'normalization': norm_ref, 'H4_fit_class_prior': prior_ref,
        'input_binding': binding, 'input_binding_ref': binding_ref,
        'feature_payloads_copied': 0, 'truth_archives_written': 0,
        'model_or_optimizer_constructions': 0, 'neural_forwards': 0, 'TEST_rows': 0}
    _bump(counts, 'manifests')
    manifest_ref = owner.development_publish(root, 'H4_TEMPORAL_MANIFEST.json', manifest)
    metadata(manifest_ref)
    return {'manifest': manifest_ref, 'counts': dict(counts)}


def _h4_temporal_metadata(owner, manifest_ref, manifest):
    pure, design, cohort, parent, cached, parent_task = _h4_temporal_source(owner, manifest['design'])
    _need(manifest['fold_id'] == 'F1'
        and all(manifest[k] == design[k] for k in ('base_fold_manifest', 'cohort_binding',
            'cached_H4_certificate', 'cached_H4_targets'))
        and manifest['source_snapshot'] == parent['manifest_value']['source_snapshot']
        and all(type(manifest[k]) is int and manifest[k] == 0 for k in ('feature_payloads_copied',
            'truth_archives_written', 'model_or_optimizer_constructions', 'neural_forwards', 'TEST_rows')),
        'H4_TEMPORAL_MANIFEST_BINDING')
    task = _read(owner, manifest['task_contract'])
    _need(task == _h4_temporal_task(pure, design, cohort, parent_task), 'H4_TEMPORAL_OWN_TASK')
    certificates = {}
    for population in ('fit', 'score'):
        lo, hi, selected = _h4_temporal_selection(design, cohort, population)
        descriptor = manifest[population]; cert = _read(owner, descriptor['certificate'])
        _need(descriptor['selection'] == selected and descriptor['lower_ns'] == lo and descriptor['upper_ns'] == hi
            and cert == pure._seal({k: v for k, v in cert.items() if k != 'contract_sha256'})
            and cert['schema_version'] == _H4_SCHEMA + '_target_certificate'
            and cert['task_contract_sha256'] == task['contract_sha256'] and cert['fold_id'] == 'F1'
            and cert['population_role'] == ('FIT' if population == 'fit' else 'CONTROL')
            and cert['class_order'] == task['class_order'] and cert['rows'] == selected['rows']
            and cert['known_rows'] == selected['known_rows'] and cert['unknown_rows'] == selected['UNKNOWN_rows']
            and cert['class_counts'] == selected['class_counts']
            and cert['lower_ns'] == lo and cert['fit_cutoff_ns'] == hi
            and cert['array_headers'] == selected['array_headers']
            and cert['issue_ns_sha256'] == selected['array_headers']['issue_ns']['sha256']
            and cert['source_rows_sha256'] == selected['array_headers']['source_rows']['sha256']
            and cert['common_known_mask_sha256'] == selected['array_headers']['preference_mask']['sha256']
            and all(cert[k] == task[k] for k in ('source_certificate', 'source_arrays', 'source_schema',
                'design_ref', 'original_target_contract_sha256', 'cached_H4_certificate',
                'cached_H4_targets', 'cohort_binding', 'base_fold_manifest'))
            and all(type(cert[k]) is int and cert[k] == 0 for k in ('target_statistics_fits',
                'model_constructions', 'NN_forwards', 'optimizer_updates', 'SCORE_rows', 'TEST_rows')),
            'H4_TEMPORAL_CERTIFICATE_' + population)
        for key in ('active_FIT_rows_sha256', 'active_FIT_issue_ns_sha256', 'active_FIT_source_rows_sha256'):
            _need(type(cert[key]) is str and re.fullmatch('[0-9a-f]{64}', cert[key]) is not None,
                'H4_TEMPORAL_ACTIVE_METADATA')
        _binding(descriptor['arrays'], suffix='.npz'); certificates[population] = cert
    normalization = _read(owner, manifest['normalization']); prior = _read(owner, manifest['H4_fit_class_prior'])
    binding = _read(owner, manifest['input_binding_ref']); pop = normalization['fit_population']; fit = certificates['fit']
    _need(prior == pure._seal({k: v for k, v in prior.items() if k != 'contract_sha256'})
        and prior['schema_version'] == _H4_SCHEMA + '_FIT_class_prior'
        and prior['status'] == 'SUPPORTED_FINITE_OWN_FIT_PRIOR'
        and prior['task_contract'] == manifest['task_contract'] and prior['task_contract_sha256'] == task['contract_sha256']
        and prior['target_certificate_sha256'] == fit['contract_sha256']
        and all(prior[k] == fit[k] for k in ('rows', 'known_rows', 'unknown_rows', 'fit_cutoff_ns',
            'class_order', 'class_counts', 'source_certificate', 'source_arrays', 'source_schema', 'design_ref',
            'original_target_contract_sha256', 'issue_ns_sha256', 'source_rows_sha256',
            'common_known_mask_sha256', 'active_FIT_rows_sha256', 'active_FIT_issue_ns_sha256',
            'active_FIT_source_rows_sha256'))
        and prior['class_counts_float64'] == np.asarray(fit['class_counts'], np.float64).tolist()
        and prior['probabilities'] == (np.asarray(fit['class_counts'], np.float64) / np.float64(fit['known_rows'])).tolist()
        and prior['probability_dtype'] == 'float64' and prior['all_classes_known'] is True
        and all(prior[k] is False for k in ('epsilon_used', 'smoothing_used', 'clipping_used', 'class_weights_used'))
        and prior['target_statistics_fits'] == prior['class_prior_fits'] == 1
        and binding == manifest['input_binding'] and binding['input_normalization_sha256'] == normalization['contract_sha256']
        and pop['cutoff_ns'] == design['cutoff_ns'] and pop['issue_rows'] == fit['rows']
        and pop['selected_issue_ns_sha256'] == fit['issue_ns_sha256']
        and pop['selected_source_rows_sha256'] == fit['source_rows_sha256'], 'H4_TEMPORAL_OWN_STATISTICS')
    return {'manifest': manifest_ref, 'manifest_value': manifest, 'design': design, 'cohort': cohort,
        'parent': parent, 'certificates': certificates, 'normalization': normalization,
        'H4_fit_class_prior': prior, 'h4_task_contract': task}


def _load_h4_temporal_context(checked, population, shared_provider):
    owner, train, objective, _ = _owners(); manifest = checked['manifest_value']; design = checked['design']
    descriptor = manifest[population]; cert = checked['certificates'][population]
    parent = load_context(design['base_fold_manifest'], population='fit', shared_provider=shared_provider)
    provider = parent['provider']; lo, hi, selected = _h4_temporal_selection(design, checked['cohort'], population)
    take = np.flatnonzero((parent['truth']['issue_ns'] >= lo) & (parent['truth']['issue_ns'] < hi)).astype(np.int64)
    _need(_digest(take) == selected['source_position_sha256'], 'H4_TEMPORAL_CONTEXT_SELECTION')
    arrays = _read_h4_temporal_arrays(owner, descriptor['arrays'], selected['array_headers'])
    _need(np.array_equal(arrays['issue_ns'], parent['truth']['issue_ns'][take])
        and np.array_equal(arrays['source_rows'], parent['source_rows'][take])
        and provider.input_binding(checked['normalization']) == manifest['input_binding'], 'H4_TEMPORAL_CONTEXT_AXIS')
    _need(_h4_temporal_certificate(__import__('gx1.audit.native_ta_feature_evidence_v1', fromlist=['_seal']),
        arrays, checked['h4_task_contract'], design, population) == cert, 'H4_TEMPORAL_CONTEXT_TARGET')
    fields = train.all_tf_provider_hlc_truth_fields(parent['target_contract'])
    truth = _project(parent['truth'], take, hi, fields, objective, parent['target_contract'])
    rows = arrays['source_rows']; positions = np.ascontiguousarray(parent['positions'][take]); positions.flags.writeable = False
    return {'provider': provider, 'normalization': checked['normalization'],
        'H4_fit_class_prior': checked['H4_fit_class_prior'], 'h4_targets': arrays,
        'h4_target_certificate': cert, 'h4_task_contract': checked['h4_task_contract'],
        'input_binding': manifest['input_binding'], 'input_binding_ref': manifest['input_binding_ref'],
        'target_contract': parent['target_contract'], 'truth': truth, 'source_rows': rows, 'positions': positions,
        'truth_sha256': objective.native_future_state_truth_sha256(truth, target_contract=parent['target_contract']),
        'rows': len(rows), 'lower_ns': lo, 'fold_upper_ns': hi,
        'issue_ns_sha256': cert['issue_ns_sha256'], 'source_rows_sha256': cert['source_rows_sha256'],
        'manifest': checked['manifest'], 'projection_certificate': descriptor['certificate'],
        'population': population, 'population_role': 'FIT' if population == 'fit' else 'CONTROL',
        'feature_archive_decodes': parent['feature_archive_decodes'],
        'target_archive_decodes': parent['target_archive_decodes'], 'cached_H4_target_archive_decodes': 1}
