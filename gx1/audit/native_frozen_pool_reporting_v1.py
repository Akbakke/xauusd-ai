"""Target-only frozen-pool reporting helper; no CLI, fit or execution authority.

The caller authenticates/admit its plan. This helper rechecks consumed bytes and
loads four paired logit archives plus two target archives, never a feature cache.
"""
from pathlib import Path
import importlib.util
import numpy as np

COUNTERS = ('logit_archive_loads', 'target_archive_loads', 'truth_fields_decoded',
            'review_calls', 'OOF_count_calls', 'TRAIN_context_rows', 'development_VAL_context_rows')
REFERENCE_ROLES = (('TRAIN_candidate', 'TRAIN_logits', 354550, True),
                   ('TRAIN_control', 'old_TRAIN_logits', 354550, True),
                   ('VAL_candidate', 'VAL_logits', 34934, False),
                   ('VAL_control', 'old_VAL_logits', 34934, False))


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('FROZEN_POOL_REPORTING_' + reason)


def _owners():
    from gx1.audit import native_frozen_logit_calibration_experiment_v1 as pool
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    from gx1.audit import native_future_state_technical_only_development_val_v1 as validation
    return pool, engine, validation


def _bump(counts, key, amount=1):
    if counts is not None:
        _need(type(counts.get(key)) is int and counts[key] >= 0, 'COUNTER_' + key)
        counts[key] += amount


def _bound(owner, binding):
    _need(owner.ref(binding['path']) == binding, 'AUTHENTIC_BYTES')


def load_references(plan, *, counts=None):
    """Four genuine nine-array populations; GPU caller need not load targets twice."""
    pool, _, _ = _owners(); result = {}
    for role, key, rows, train in REFERENCE_ROLES:
        binding = plan['inputs'][key]; _bound(pool, binding)
        _bump(counts, 'logit_archive_loads')
        arrays = pool.population(binding, rows=rows, train=train)
        _bound(pool, binding)
        _need(arrays['source_rows'].dtype == np.int64 and arrays['source_rows'].shape == (rows,)
              and np.all(np.diff(arrays['source_rows']) > 0), 'SOURCE_ROW_AXIS')
        result[role] = arrays
    for label in ('TRAIN', 'VAL'):
        a, b = result[label + '_candidate'], result[label + '_control']
        _need(all(np.array_equal(a[k], b[k]) for k in
                  ('issue_ns', 'source_rows', 'target_start_ns', 'side_up', 'activity', 'side_mask', 'activity_mask')),
              'SAME_ISSUES_TRUTH_OWN_MASKS')
    return result


def _validation_truth(plan, arrays, validation, owner, counts):
    inputs = plan['inputs']; manifest = owner.read(inputs['validation_manifest'])
    binding = inputs['development_VAL_targets']
    _need(manifest['target_arrays'] == manifest['arrays'] == binding
          and manifest['metadata']['target_contract'] == plan['target_contract'], 'VAL_MANIFEST_TARGET')
    cr = manifest['certificate']; certificate = owner.read({k: cr[k] for k in ('path', 'sha256')})
    _need(certificate['issue_rows'] == validation.VAL_ROWS and certificate['lower_ns'] == validation.VAL_START
          and certificate['upper_ns'] == validation.VAL_END
          and certificate['source_bindings'] == manifest['metadata']['provider_sources']
          and certificate['target_contract_sha256'] == cr['target_contract_sha256'] == plan['target_contract']['contract_sha256'],
          'VAL_CERTIFICATE')
    _bound(owner, binding); _bump(counts, 'target_archive_loads')
    with np.load(binding['path'], allow_pickle=False) as saved:
        _need(set(saved.files) == set(validation.TRUTH) | {'source_rows'}, 'VAL_ARRAY_INVENTORY')
        decoded = {k: saved[k] for k in saved.files}
    _bump(counts, 'truth_fields_decoded', len(validation.TRUTH)); _bound(owner, binding)
    _need(set(decoded) == set(manifest['array_headers']), 'VAL_HEADER_INVENTORY')
    for key, value in decoded.items():
        header = manifest['array_headers'][key]
        _need(value.dtype.str == header['dtype'] and list(value.shape) == header['shape']
              and validation.digest(value) == header['sha256'], 'VAL_ARRAY_' + key)
        value.flags.writeable = False
    _need(np.array_equal(decoded['issue_ns'], arrays['issue_ns'])
          and np.array_equal(decoded['source_rows'], arrays['source_rows'])
          and validation.digest(decoded['issue_ns']) == manifest['VAL_issue_ns_sha256'] == certificate['issue_ns_sha256']
          and validation.digest(decoded['source_rows']) == manifest['VAL_source_rows_sha256'], 'VAL_PAIRED_AXES')
    truth = {k: decoded[k] for k in validation.TRUTH}; truth['target_observation_certificate_ref'] = cr
    validation._validate_truth(truth, plan['target_contract'])
    _need(validation._truth_sha(truth, plan['target_contract']) == manifest['truth_sha256'], 'VAL_CANONICAL_TRUTH_SHA')
    return truth


def _match_truth(arrays, truth, contract, upper):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _native_future_state_truth
    masks = _native_future_state_truth(truth, rows=len(arrays['issue_ns']), fold_upper_ns=upper, target_contract=contract)
    _need(all(np.array_equal(arrays[k], truth[k]) for k in ('issue_ns', 'target_start_ns', 'activity', 'side_up'))
          and np.array_equal(arrays['activity_mask'], masks['activity'])
          and np.array_equal(arrays['side_mask'], masks['side']), 'PAIRED_CANONICAL_TRUTH')


def review(plan, root, counts):
    """Publish TRAIN/VAL full F64 reviews and genuine TRAIN OOF population counts."""
    from gx1.models import native_frozen_task_probability_pool_v1 as model
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import review_frozen_profile
    pool, engine, validation = _owners(); owner = engine.o; inputs = plan['inputs']
    refs = load_references(plan, counts=counts)
    profile = owner.read(inputs['profile_model']); prior = owner.read(inputs['prior'])
    _bump(counts, 'target_archive_loads')
    train_truth = engine.train.load_all_tf_provider_hlc_target_truth(inputs['dataset'],
        expected_issue_ns=refs['TRAIN_candidate']['issue_ns'], target_contract=plan['target_contract'])
    _bump(counts, 'truth_fields_decoded', len(validation.TRUTH))
    val_truth = _validation_truth(plan, refs['VAL_candidate'], validation, owner, counts)
    reports = {}; provenance = profile['provenance']
    for label, truth, upper, counter in (
        ('TRAIN', train_truth, engine.train.UPPER, 'TRAIN_context_rows'),
        ('VAL', val_truth, validation.VAL_END, 'development_VAL_context_rows')):
        arrays, control = refs[label + '_candidate'], refs[label + '_control']
        _match_truth(arrays, truth, plan['target_contract'], upper)
        before = (pool.array_digests(arrays), pool.array_digests(control))
        outputs = model.apply(profile,
            candidate_logits={k: arrays[k] for k in ('side_logits', 'activity_logits')},
            control_logits={k: control[k] for k in ('side_logits', 'activity_logits')}, **provenance)
        legacy = pool.metrics_for(arrays, outputs, prior)
        _need(legacy == owner.read(inputs['profile_' + label + '_score'])['metrics'], 'LEGACY_METRICS_BITEXACT')
        _bump(counts, 'review_calls')
        metrics = review_frozen_profile(logits=outputs, truth={k: arrays[k] for k in ('side_up', 'activity')},
            masks={'side': arrays['side_mask'], 'activity': arrays['activity_mask']}, issue_ns=arrays['issue_ns'], prior=prior,
            target_start_ns=arrays['target_start_ns'], target_validity_ns=truth['validity_ns'], fold_upper_ns=upper)
        _need(before == (pool.array_digests(arrays), pool.array_digests(control)), 'PAIRED_ARRAYS_UNCHANGED')
        _bump(counts, counter, len(arrays['issue_ns']))
        reports[label + '_report'] = owner.development_publish(root, label + '_FROZEN_PROFILE_REVIEW.json', {
            'schema_version': 'gx1_native_frozen_pool_reporting_v1', 'profile_model': inputs['profile_model'],
            'population': label, 'legacy_score': inputs['profile_' + label + '_score'],
            'legacy_metrics_bitexact': True, 'genuine_canonical_validity_used': True, 'metrics': metrics,
            'new_fits': 0, 'neural_forwards': 0, 'TEST_rows': 0})
    helper = inputs['OOF_count_helper']; _bound(owner, helper)
    spec = importlib.util.spec_from_file_location('gx1_bound_oof_population_count_helper', helper['path'])
    _need(spec is not None and spec.loader is not None, 'OOF_HELPER_SPEC')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); _bound(owner, helper)
    draft = owner.read(inputs['OOF_draft']); _bump(counts, 'OOF_count_calls')
    oof = module.count_plan_populations(train_truth, refs['TRAIN_candidate']['source_rows'], draft)
    reports['OOF_counts'] = owner.development_publish(root, 'OOF_COUNTS.json', {
        **oof, 'source_helper': helper, 'OOF_draft': inputs['OOF_draft'], 'canonical_dataset': inputs['dataset']})
    return {**reports, 'counts': dict(counts)}
