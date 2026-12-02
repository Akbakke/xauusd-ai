"""Synthetic worker mechanics; no genuine fitting, launch or trading evidence."""
import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_price_path_survival_study_v1 as w
from gx1.audit import native_m5_price_path_dataset_v1 as d

T = w.survival.TICK
START = 1704700800000000000
SOURCE = {'path': '/synthetic/native_manifest.json', 'sha256': 'a' * 64}
NORM = 'b' * 64


def packet(issue, cutoff, *, score=False):
    n = len(issue); shape = (n, 5); eshape = (n, 5, 2, 4)
    end = issue[:, None] + np.asarray(w.survival.LEADS, np.int64)[None] * T
    mature = end < cutoff
    full = np.zeros(shape, np.bool_); full[:, 0] = mature[:, 0]
    gap = np.broadcast_to(issue[:, None], shape).copy(); gap[:, 0] = -1
    prefix = np.broadcast_to(issue[:, None], shape).copy(); prefix[:, 0] = np.minimum(end[:, 0], cutoff - T)
    value = {'issue_ns': issue, 'endpoint_ns': end, 'path_mature': mature, 'path_observed': full,
        'scale_known': np.ones(shape, np.bool_), 'atr_asof': np.ones(shape, np.float64),
        'atr_asof_available_ns': np.broadcast_to(issue[:, None], shape).copy(),
        'first_missing_open_ns': gap, 'prefix_observed_until_ns': prefix,
        'mfe_atr': np.full((n, 5, 2), np.nan, np.float64)}
    value['mfe_atr'][:, 0] = 1.
    events = {key: np.zeros(eshape, np.bool_) for key in ('hit', 'hit_known', 'first_hit_bar_known')}
    for key in ('first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'event_available_ns'):
        events[key] = np.full(eshape, -1, np.int64)
    events['censor_reason'] = np.full(eshape, d.LEVEL_UNSUPPORTED_CENSOR_CODE, np.int8)
    for i in range(n):
        if issue[i] + T >= cutoff:
            events['censor_reason'][i, 0] = 4
            continue
        events['hit_known'][i, 0] = True
        events['event_available_ns'][i, 0] = end[i, 0]
        events['censor_reason'][i, 0] = 2
        for side in ((0,) if i % 4 == 0 else (1,) if i % 4 == 1 else (0, 1) if i % 4 == 2 else ()):
            events['hit'][i, 0, side] = True; events['first_hit_bar_known'][i, 0, side] = True
            events['first_hit_interval_lower_ns'][i, 0, side] = issue[i]
            events['first_hit_interval_upper_ns'][i, 0, side] = issue[i] + T
            events['event_available_ns'][i, 0, side] = issue[i] + T
            events['censor_reason'][i, 0, side] = 0
    value['events'] = events
    return value


@pytest.fixture
def context(tmp_path, monkeypatch):
    """Old preparation/qualification is a passed-owner stub; new NPZ decoding is real."""
    nfit, nscore = 97, 5
    issues = {'fit': START + np.arange(nfit, dtype=np.int64) * T,
              'score': START + 3 * 86400_000_000_000 + np.arange(nscore, dtype=np.int64) * T}
    cutoffs = {'fit': int(issues['fit'][-1] + 289 * T), 'score': int(issues['score'][-1] + T)}
    source_rows = {p: np.arange(len(x), dtype=np.int64) + (1000 if p == 'fit' else 2000) for p, x in issues.items()}
    packets = {p: packet(x, cutoffs[p], score=p == 'score') for p, x in issues.items()}
    state = w.owner.publish_json(tmp_path, 'STATE.json', {'native_manifest': SOURCE})
    snapshot = {'path': '/synthetic/FEATURE_INPUTS.json', 'sha256': 'c' * 64}
    old = w.owner.publish_json(tmp_path, 'OLD_FOLD.json', {'scope': 'synthetic'})
    levels, _, _ = d.fit_levels(packets['fit'], fold_id='F1', source_ref=SOURCE, original_population={
        'rows': nfit, 'lower_ns': int(issues['fit'][0]), 'upper_ns': cutoffs['fit'],
        'issue_ns_sha256': w.owner.digest(issues['fit']), 'source_rows_sha256': w.owner.digest(source_rows['fit'])})
    levels_ref = w.owner.publish_json(tmp_path, 'LEVELS.json', levels)
    raw_cert = w.owner.publish_json(tmp_path, 'RAW_CERT.json', {'target_contract': d.issue_path_contract(),
        'native_manifest': SOURCE, 'source_dataset': state})
    raw_complete = w.owner.publish_json(tmp_path, 'RAW_COMPLETE.json', {'status': 'COMPLETE',
        'materialization_stage': 'raw', 'raw_certificate': raw_cert})
    certificates, refs, input_refs = {}, {}, {'old_fold_manifest': old, 'fit_levels': levels_ref,
        'raw_parent': raw_complete, 'raw_certificate': raw_cert}
    for pop in ('fit', 'score'):
        arrays = {key: packets[pop][key] for key in w.PATH_FIELDS}
        arrays.update({'path_event_' + key: value for key, value in packets[pop]['events'].items()})
        arrays.update(issue_ns=issues[pop], source_rows=source_rows[pop])
        binding = d._publish_npz(tmp_path, pop.upper() + '.npz', arrays)
        certificate = {'arrays': binding, 'array_headers': d._headers(arrays), 'levels': levels_ref,
            'raw_parent': raw_complete, 'source_dataset': state, 'source_snapshot': snapshot,
            'rows': len(issues[pop]), 'upper_ns': cutoffs[pop], 'issue_ns_sha256': w.owner.digest(issues[pop]),
            'source_rows_sha256': w.owner.digest(source_rows[pop])}
        refs[pop] = w.owner.publish_json(tmp_path, pop.upper() + '_CERT.json', certificate)
        certificates[pop] = certificate
        input_refs[pop + '_population_certificate'] = refs[pop]; input_refs[pop + '_event_arrays'] = binding
        for key in ('flat', 'category'):
            input_refs[pop + '_' + key + '_view'] = {'path': '/synthetic/' + pop + '_' + key + '.npy', 'sha256': 'd' * 64}
    input_refs['feature_qualification'] = w.owner.publish_json(tmp_path, 'QUALIFICATION.json', {'scope': 'synthetic'})
    view = w.survival.matched.contract()
    base_identity = {'fold_id': 'F1', 'inputs': {key: input_refs[key] for key in
        ('old_fold_manifest', 'fit_population_certificate', 'score_population_certificate')},
        'fit_stats_sha256': 'e' * 64}
    def prepare_fold(_plan):
        return {'identity': copy.deepcopy(base_identity), 'certificates': copy.deepcopy(certificates),
            'normalization': {'contract_sha256': NORM}, 'view': copy.deepcopy(view), 'provider': object(),
            'populations': {p: {'targets': {'issue_ns': issues[p].copy()}, 'active_targets': {},
                'source_rows': source_rows[p].copy(), 'rows': np.arange(len(issues[p]), dtype=np.int64)}
                for p in ('fit', 'score')}, 'stats': {'stats_sha256': 'e' * 64}, 'heads': {},
            'feature_gathers': 0, 'feature_rows': 0, 'feature_archive_decodes': 1,
            'target_support_scan_passes': 1, 'target_statistics_passes': 1,
            'event_prior_fit_passes': 1, 'regression_loss_scale_fit_passes': 1}
    def attach(base, qualification, bindings):
        assert qualification == input_refs['feature_qualification']
        base['qualified_views'] = {}
        for p in ('fit', 'score'):
            n = len(issues[p]); flat = np.zeros((n, view['flat_width']), np.float32)
            flat[:, -view['static_encoded_width']] = 1.
            category = np.zeros((n, len(view['ctx_cat_names'])), np.int64)
            base['qualified_views'][p] = (flat, category)
    monkeypatch.setattr(w.study, 'prepare_fold', prepare_fold)
    monkeypatch.setattr(w.study, 'attach_qualified_views', attach)
    monkeypatch.setattr(w.study, '_rss', lambda: 123456)
    stopped = []
    process = {'value': {'pid': 100}}
    monkeypatch.setattr(w.study, '_process_identity', lambda: process['value'].copy())
    monkeypatch.setattr(w.study, '_stopped', lambda identity: stopped.append(identity))
    def plan(role):
        return {'fold_id': 'F1', 'kind': 'survival_tcn', 'role': role, 'device': 'cpu', 'inputs': copy.deepcopy(input_refs)}
    return {'plan': plan, 'packets': packets, 'levels': levels, 'certificates': certificates,
            'issues': issues, 'process': process, 'stopped': stopped}


def test_prepare_authenticates_full_axes_once_and_counts_unused_generic_statistics(context):
    plan = context['plan']('probe'); prepared = w.prepare(plan)
    assert prepared['ledger_proofs']['fit']['rows'] == 97 and prepared['ledger_proofs']['score']['rows'] == 5
    assert prepared['statistical_risk_prior_fit_populations'] == 1
    assert prepared['generic_statistics_rederivation']['target_statistics_passes'] == 1
    assert prepared['generic_statistics_rederivation']['event_prior_fit_passes'] == 1
    assert prepared['generic_statistics_rederivation']['unused_generic_fit_stats_sha256'] == 'e' * 64
    assert prepared['base']['provider'] is None and prepared['base']['stats'] is None
    assert 'targets' not in prepared['base']['populations']['fit']
    assert prepared['compiled']['fit'].parent_ledger_sha256 == prepared['stats']['FIT_ledger_sha256']
    assert prepared['prepare_seconds'] >= 0


def test_probe_measures_bounded_first_tail_rows_and_compute_without_updates(context):
    plan = context['plan']('probe'); result = w.run_stage(plan, w.prepare(plan))
    assert result['probe_rows'] == 97 + 5 and len(result['probe_panels']) == 3
    assert result['probe_compute_seconds'] > 0
    assert result['optimizer_updates'] == result['backward_calls'] == result['model_fits'] == 0
    assert result['NN_forwards'] == 3 and result['model_constructions'] == 1
    assert result['whole_FIT_INITIAL'] is False


def test_INITIAL_JSON_warm_cold_and_fresh_two_pass_science(context):
    plan = context['plan']('initial'); initial = w.run_stage(plan, w.prepare(plan))
    initial = json.loads(json.dumps(initial, allow_nan=False))
    assert initial['full_FIT_rows'] == initial['full_FIT_NLL']['rows'] == 97
    assert initial['full_FIT_NLL']['trajectory_count'] > 0
    assert initial['full_FIT_NLL']['NLL_mean'] == initial['full_FIT_NLL']['NLL_sum'] / initial['full_FIT_NLL']['trajectory_count']
    plan = context['plan']('warm'); warm = w.run_stage(plan, w.prepare(plan), initial_reference=initial)
    checkpoint = copy.deepcopy(warm['checkpoint'])
    warm_metadata = json.loads(json.dumps({k: v for k, v in warm.items() if k != 'checkpoint'}, allow_nan=False))
    assert warm['optimizer_updates'] == 3 and [x['rows'] for x in warm['technical_timing']] == [96, 1, 96]
    assert all(x['compute_seconds'] > 0 for x in warm['technical_timing'])
    context['process']['value'] = {'pid': 200}
    plan = context['plan']('cold')
    cold = w.run_stage(plan, w.prepare(plan), initial_reference=initial,
                       resume_checkpoint=checkpoint, expected_next_proof=warm_metadata)
    assert cold['checkpoint_proof'] == warm_metadata['next_checkpoint_proof']
    assert cold['optimizer_updates'] == 1 and context['stopped'] == [{'pid': 100}]
    plan = context['plan']('scientific')
    scientific = w.run_stage(plan, w.prepare(plan), initial_reference=initial)
    assert scientific['complete_two_fresh_passes'] and scientific['scheduled_batches'] == 4
    assert scientific['optimizer_updates'] == 4 and scientific['technical_checkpoint_as_initializer'] is False
    assert [c['pass'] for c in scientific['curves']] == [0, 1, 2]
    assert scientific['curves'][0]['full_FIT_NLL'] == initial['full_FIT_NLL']
    packet = scientific['SCORE_predictions']
    assert packet['end_CDF'].shape == (5, 5, 4, 5) and packet['end_CDF'].dtype == np.float64
    assert packet['first_hit_time_quantile_upper_lead'].shape == (5, 5, 4, 5, 4)
    assert packet['first_hit_time_quantile_upper_lead'].dtype == np.int16
    assert packet['prediction_valid'][-1, 0].all()  # No SCORE-risk evidence cannot gate a supported prediction.
    assert np.isnan(packet['end_CDF'][:, 1:]).all() and not packet['prediction_valid'][:, 1:].any()
    assert packet['full_lead_tensor_saved'] is False and packet['unconditional_calibration_proven'] is False


def test_transitive_metadata_binding_and_changed_payload_fail_closed(context):
    plan = context['plan']('probe')
    del plan['inputs']['fit_levels']
    with pytest.raises(ValueError, match='FLAT_TRANSITIVE_INPUT'):
        w.prepare(plan)
    plan = context['plan']('probe')
    binding = plan['inputs']['fit_event_arrays']
    from pathlib import Path
    Path(binding['path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='EVENT_ARRAY_BYTES'):
        w.prepare(plan)


def test_science_never_accepts_technical_checkpoint_and_initial_is_required(context):
    plan = context['plan']('scientific'); prepared = w.prepare(plan)
    with pytest.raises(ValueError, match='ONLY_COLD_TECHNICAL_RESUME'):
        w.run_stage(plan, prepared, resume_checkpoint={'cursor': 2})
    with pytest.raises(ValueError, match='COMPLETED_INITIAL_REQUIRED'):
        w.run_stage(plan, prepared)
    plan['inputs']['fit_flat_view']['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='PREPARED_VIEW_BINDINGS'):
        w.run_stage(plan, prepared)


def test_zero_support_batch_has_no_fake_loss_or_optimizer_update(context):
    plan = context['plan']('probe'); prepared = w.prepare(plan)
    model = w._build(plan, prepared); opt = w._optimizer(model, prepared)
    batch = w._batch(prepared, 'score', 0)
    # The synthetic last SCORE row is strictly split-censored with no risk cells.
    assert not (batch['row'] == 4).any()
    empty = {**batch}
    for key in w.survival.RISK_RECORD_FIELDS:
        empty[key] = np.empty(0, dtype=batch[key].dtype)
    empty['trajectories'] = empty['risk_cells_total'] = 0
    empty['ledger_sha256'] = w.survival._ledger_seal(empty)
    before = w.survival.matched.state_proof(model.state_dict())
    _, report = w._loss({}, empty, prepared['stats'])
    assert report['trajectory_NLL_sum'] == 0 and report['observed_trajectories'] == 0
    assert prepared['counters']['optimizer_updates'] == 0
    assert w.survival.matched.state_proof(model.state_dict()) == before
