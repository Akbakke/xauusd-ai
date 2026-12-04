"""Small synthetic source fixtures; no genuine market payload/model/CUDA work."""
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import json
import numpy as np
import pytest
from gx1.audit import native_future_state_oof_prefix_data_v1 as data
from gx1.audit import native_future_state_training_v1 as training
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
from gx1.contracts import native_future_state_provider_hlc_v1 as hlc


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def ref(path):
    p = Path(path)
    return {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def publish(root, name, value):
    p = Path(root) / name
    raw = value if isinstance(value, bytes) else (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()
    with p.open('xb') as f: f.write(raw)
    return ref(p)


def read(binding):
    assert ref(binding['path']) == binding
    return json.loads(Path(binding['path']).read_text())


def mature(truth, upper):
    return truth['target_present'] & (truth['target_start_ns'] >= truth['issue_ns'][:, None]) & (truth['validity_ns'] > truth['target_start_ns']) & (truth['validity_ns'] < upper)


def support(truth, selected, mt):
    result = {}
    for j, tf in enumerate(objective.TIMEFRAMES):
        known = (truth['activity_known'] & mt)[selected, j]
        active = truth['activity'][selected, j] & known
        side = truth['side_known'][selected, j] & known & active
        up = truth['side_up'][selected, j] & side
        result[tf] = {'issue_rows': int(selected.sum()), 'activity_known': int(known.sum()),
            'side_known': int(side.sum()), 'UP': int(up.sum()), 'DOWN': int((side & ~up).sum()),
            'FLAT': int((known & ~active).sum()), 'ACTIVE_unknown_side': int((known & active & ~side).sum())}
    return result


def selection(truth, source_rows, selected, upper):
    return {'rows': int(selected.sum()), 'issue_ns_sha256': digest(truth['issue_ns'][selected]),
        'source_rows_sha256': digest(source_rows[selected]),
        'canonical_issue_selection_mask_sha256': digest(selected),
        'canonical_positions_sha256': digest(np.flatnonzero(selected).astype(np.int64)),
        'support': support(truth, selected, mature(truth, upper))}


@pytest.fixture
def case(tmp_path, monkeypatch):
    target = hlc.all_tf_provider_hlc_state_contract()
    fields = training.all_tf_provider_hlc_truth_fields(target)
    ns = lambda x: int(np.datetime64(x, 'ns').astype(np.int64))
    issues = np.array([ns(str(y) + d) for y in range(2021, 2026)
                       for d in ('-01-02T22:00', '-06-01T22:00', '-07-01T22:00', '-12-31T22:00')], np.int64)
    n = len(issues); rows = np.arange(n, dtype=np.int64); spec = objective._native_future_state_spec(target)
    starts = np.empty((n, 5), np.int64); ends = starts.copy()
    for j, tf in enumerate(objective.TIMEFRAMES):
        duration = spec['tf_duration_ns'][tf]; origin = spec['tf_origin_ns'][tf]
        starts[:, j] = origin + ((issues - origin + duration - 1) // duration) * duration
        ends[:, j] = starts[:, j] + duration
    mt = ends < ns('2026-01-01')
    active = np.broadcast_to((rows % 3 != 0)[:, None], (n, 5)).copy() & mt
    side = active.copy(); up = np.broadcast_to((rows % 2 == 0)[:, None], (n, 5)).copy() & side
    # An ACTIVE target with genuinely unknown side must never become FLAT.
    side[1, 2] = False; up[1, 2] = False
    obs = publish(tmp_path, 'OBSERVATIONS.json', {'synthetic_observations': True})
    obs.update(target_contract_sha256=target['contract_sha256'], source_binding_sha256=target['provider_hlc_source_binding_sha256'])
    truth = {'issue_ns': issues, 'target_start_ns': starts, 'validity_ns': ends,
        'target_present': np.ones((n, 5), np.bool_), 'mature': mt,
        'nominal_complete': np.ones((n, 5), np.bool_), 'state_window_complete': mt.copy(),
        'partial_range_active': np.zeros((n, 5), np.bool_), 'activity_known': mt.copy(),
        'activity': active, 'side_known': side, 'side_up': up,
        'provider_hlc_observed': mt.copy(), 'state_hlc_observed': mt.copy(),
        'target_observation_certificate_ref': obs}
    truth['provider_hlc_observed'][:, 0] = False
    objective._native_future_state_truth(truth, rows=n, fold_upper_ns=ns('2026-01-01'), target_contract=target)
    for k in fields: truth[k].flags.writeable = False
    features = publish(tmp_path, 'ORIGINAL_FEATURES.npz', b'not-decoded-by-synthetic-owner')
    targets = publish(tmp_path, 'ORIGINAL_TARGETS.npz', b'not-decoded-by-synthetic-owner')
    snapshot_ref = publish(tmp_path, 'SOURCE_SNAPSHOT.json', {'archive': features})
    dataset_ref = publish(tmp_path, 'SOURCE_DATASET.json', {'arrays': targets, 'contract': target,
        'cutoff_ns': ns('2026-01-01'), 'target_observation_certificate_ref': obs})
    draft_ref = publish(tmp_path, 'DRAFT.json', {'synthetic': True})
    helper_ref = publish(tmp_path, 'count_helper.py', b'SENTINEL = 7\n')
    folds = []; expected_counts = {}
    for i in range(1, 5):
        fit_end = ns(str(2021+i) + '-01-01'); score_end = ns(str(2022+i) + '-01-01')
        fit = (issues < fit_end) & mature(truth, fit_end).all(axis=1)
        score = (issues >= fit_end) & (issues < score_end)
        a = selection(truth, rows, fit, fit_end); b = selection(truth, rows, score, score_end)
        f = {'id': 'F'+str(i), 'fit_start_inclusive': '2021-01-01',
            'fit_end_exclusive': str(2021+i)+'-01-01', 'score_start_inclusive': str(2021+i)+'-01-01',
            'score_end_exclusive': str(2022+i)+'-01-01', 'fit_population': a, 'score_population': b}
        folds.append(f); expected_counts[f['id']] = {'fit': a, 'score': b}
    qualified = {'schema_version': 'gx1_current_ta_oof_qualified_plan_v1',
        'status': 'QUALIFIED_PLAN_ONLY_EXECUTION_CLOSED', 'folds': folds,
        'lineage': {'immutable_population_count_helper': helper_ref, 'immutable_DRAFT': draft_ref},
        'canonical_population': {'TRAIN_rows': n, 'TRAIN_start_inclusive': '2021-01-01',
            'TRAIN_end_exclusive': '2026-01-01', 'TRAIN_issue_ns_sha256': digest(issues),
            'TRAIN_source_rows_sha256': digest(rows), 'target_contract_sha256': target['contract_sha256']},
        'canonical_truth_array_sha256': {k: digest(truth[k]) for k in fields},
        'source_bindings': {'canonical_TRAIN_dataset': dataset_ref, 'feature_snapshot': snapshot_ref,
            'canonical_TRAIN_truth_archive': targets, 'existing_features': features}}
    qualified_ref = publish(tmp_path, 'QUALIFIED_PLAN.json', qualified)
    monkeypatch.setattr(data, 'QUALIFIED_PLAN', qualified_ref)
    calls = {'provider': 0, 'targets': 0, 'normalization': [], 'prior': 0, 'count': 0, 'gathers': 0}

    class Provider:
        issue_ns = issues; source_row = rows; input_ready = np.ones(n, np.bool_)
        def input_binding(self, normalization):
            return {'input_normalization_sha256': normalization['contract_sha256']}
        def gather(self, source_rows, *, max_rows):
            calls['gathers'] += 1
            assert len(source_rows) == max_rows
            return {k: np.asarray(source_rows[:, None], dtype=np.int64 if k == 'ctx_cat' else np.float32)
                    for k in ('ctx_cat', 'ctx_cont', 'seq_d1', 'seq_h1', 'seq_h4', 'seq_m15', 'seq_m5', 'seq_x', 'snap_x')}
    provider = Provider()
    def load_snapshot(binding):
        assert binding == snapshot_ref; calls['provider'] += 1; return provider
    def target_load(binding, *, expected_issue_ns, target_contract, fold_upper_ns):
        assert binding == dataset_ref and np.array_equal(expected_issue_ns, issues)
        assert target_contract == target and fold_upper_ns == ns('2026-01-01')
        calls['targets'] += 1; return truth
    def norm_fit(p, *, fit_source_rows, cutoff_ns):
        assert p is provider; calls['normalization'].append((fit_source_rows.copy(), cutoff_ns))
        body = {'fit_population': {'cutoff_ns': cutoff_ns, 'issue_rows': len(fit_source_rows),
            'selected_issue_ns_sha256': digest(issues[fit_source_rows]),
            'selected_source_rows_sha256': digest(fit_source_rows)}}
        return {**body, 'contract_sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}
    def fit_prior(**kwargs):
        calls['prior'] += 1; return objective.fit_native_future_state_train_prior(**kwargs)
    def count_plan(t, r, draft):
        assert t is truth and np.array_equal(r, rows) and draft == {'synthetic': True}
        calls['count'] += 1; return {'folds': copy.deepcopy(expected_counts)}
    fake_train = SimpleNamespace(all_tf_provider_hlc_truth_fields=training.all_tf_provider_hlc_truth_fields,
        load_all_tf_provider_hlc_target_truth=target_load, core=training.core, make_schedule=training.make_schedule, seal=training.seal,
        slice_all_tf_provider_hlc_truth=training.slice_all_tf_provider_hlc_truth)
    fake_objective = SimpleNamespace(_native_future_state_truth=objective._native_future_state_truth,
        native_future_state_truth_sha256=objective.native_future_state_truth_sha256,
        fit_native_future_state_train_prior=fit_prior,
        require_native_future_state_train_prior=objective.require_native_future_state_train_prior)
    owner = SimpleNamespace(read=read, ref=ref, development_publish=publish)
    cache = SimpleNamespace(load_snapshot=load_snapshot, fit_technical_only_normalization=norm_fit)
    helper = SimpleNamespace(_maturity=mature, _support=support, count_plan_populations=count_plan)
    real_helper = data._helper
    monkeypatch.setattr(data, '_owners', lambda: (owner, fake_train, fake_objective, cache))
    monkeypatch.setattr(data, '_helper', lambda *args: helper)
    root = tmp_path / 'OUTPUT'; root.mkdir()
    plan = {'inputs': {'OOF_plan': qualified_ref, 'dataset': dataset_ref, 'source_snapshot': snapshot_ref,
        'target_arrays': targets, 'feature_archive': features}}
    counts = dict.fromkeys(data.COUNTERS, 0)
    return SimpleNamespace(root=root, plan=plan, counts=counts, truth=truth, fields=fields,
        provider=provider, calls=calls, qualified=qualified, owner=owner, real_helper=real_helper,
        helper_ref=helper_ref)


def test_materialize_four_exact_prefixes_with_actual_fit_geometry(case):
    before = {k: digest(case.truth[k]) for k in case.fields}
    result = data.materialize(case.plan, case.root, case.counts)
    assert tuple(result['folds']) == data.FOLDS
    expected = dict(feature_cache_payload_loads=1, target_archive_loads=1, truth_fields_decoded=14,
        normalization_fits=4, prior_fits=4, target_projections=8, projection_archive_writes=8,
        projection_archive_readbacks=8, projection_certificates=8, fold_manifests=4,
        feature_packet_gathers=0, input_binding_writes=4)
    assert result['counts'] == expected
    assert case.calls['provider'] == case.calls['targets'] == case.calls['count'] == 1
    assert len(case.calls['normalization']) == case.calls['prior'] == 4 and not case.calls['gathers']
    assert before == {k: digest(case.truth[k]) for k in case.fields}
    assert {p.name for p in case.root.iterdir()} == set(data.artifact_names())
    previous = 0
    for fold_id, binding in result['folds'].items():
        m = data.metadata(binding)['manifest_value']; fit = m['fit']; geo = fit['geometry']
        assert fit['rows'] > previous; previous = fit['rows']
        assert fit['max_validity_ns'] < fit['upper_ns']
        assert geo['schedule']['rows'] == fit['rows'] and geo['schedule']['passes'] == 2
        assert geo['known_activity_by_batch'] == geo['schedule']['known_activity_by_batch']
        assert geo['batch_issue_ns_sha256'] == geo['schedule']['batch_issue_ns_sha256']
        assert read(m['input_binding_ref']) == m['input_binding']
        assert m['source_observation_certificate'] == case.truth['target_observation_certificate_ref']


def test_score_keeps_tail_dates_and_unknown_active_side_with_own_cutoff(case):
    result = data.materialize(case.plan, case.root, case.counts)
    context = data.load_context(result['folds']['F1'], population='score', shared_provider=case.provider)
    assert context['population_role'] == 'SCORE' and context['feature_archive_decodes'] == 0
    own = context['truth']; final = -1
    assert own['target_present'][final].all()
    assert own['mature'][final, 0] and not own['mature'][final, -1]
    assert own['validity_ns'][final, -1] > context['fold_upper_ns']
    for name in ('state_window_complete', 'activity_known', 'activity', 'side_known', 'side_up',
                 'provider_hlc_observed', 'state_hlc_observed'):
        assert not own[name][final, -1]
    assert own['nominal_complete'][final, -1]
    # F1 FIT includes canonical row1 ACTIVE H1 with genuine unknown side.
    fit = data.load_context(result['folds']['F1'], shared_provider=case.provider)
    assert fit['population_role'] == 'FIT'
    assert fit['truth']['activity'][1, 2] and not fit['truth']['side_known'][1, 2]
    assert not ((fit['truth']['activity_known'] & ~fit['truth']['activity'])[1, 2])
    assert not own['issue_ns'].flags.writeable and not context['source_rows'].flags.writeable
    assert case.calls['provider'] == 1


def test_metadata_is_payload_and_fit_free(case, monkeypatch):
    result = data.materialize(case.plan, case.root, case.counts)
    def forbidden(*args, **kwargs): raise AssertionError('METADATA_PAYLOAD_OR_FIT')
    monkeypatch.setattr(np, 'load', forbidden)
    owners = data._owners(); monkeypatch.setattr(owners[3], 'load_snapshot', forbidden)
    monkeypatch.setattr(owners[3], 'fit_technical_only_normalization', forbidden)
    monkeypatch.setattr(owners[2], 'fit_native_future_state_train_prior', forbidden)
    checked = data.metadata(result['folds']['F1'])
    assert checked['manifest_value']['fit']['rows'] == 3


@pytest.mark.parametrize('fault', ['prior', 'normalization', 'certificate', 'cutoff', 'observation'])
def test_metadata_rejects_wrong_population_or_certificate(case, fault):
    result = data.materialize(case.plan, case.root, case.counts)
    a = read(result['folds']['F1']); b = read(result['folds']['F2'])
    if fault == 'prior': a['prior'] = b['prior']; a['prior_sha256'] = b['prior_sha256']
    if fault == 'normalization':
        for key in ('normalization', 'normalization_sha256', 'input_binding', 'input_binding_ref'): a[key] = b[key]
    if fault == 'certificate': a['fit']['certificate'] = a['score']['certificate']
    if fault == 'cutoff': a['score']['upper_ns'] += 300_000_000_000
    if fault == 'observation': a['source_observation_certificate']['sha256'] = 'f' * 64
    forged = publish(case.root, 'FORGED_MANIFEST.json', a)
    with pytest.raises((ValueError, AssertionError)): data.metadata(forged)


def test_projection_bytes_tamper_rejected_before_context_return(case):
    result = data.materialize(case.plan, case.root, case.counts)
    manifest = read(result['folds']['F1']); p = Path(manifest['fit']['arrays']['path'])
    p.write_bytes(p.read_bytes() + b'tamper')
    with pytest.raises(ValueError, match='PROJECTION_ARRAY_SHA'):
        data.load_context(result['folds']['F1'], shared_provider=case.provider)


def test_shared_provider_row_mismatch_rejected(case):
    result = data.materialize(case.plan, case.root, case.counts)
    provider = copy.copy(case.provider); provider.source_row = case.provider.source_row + 1
    with pytest.raises(ValueError, match='CURRENT_PROVIDER_ROWS'):
        data.load_context(result['folds']['F1'], shared_provider=provider)


def test_qualified_plan_reference_must_be_exact(case):
    forged = copy.deepcopy(case.plan); forged['inputs']['OOF_plan'] = publish(case.root, 'OTHER_PLAN.json', case.qualified)
    with pytest.raises(ValueError, match='QUALIFIED_PLAN_REFERENCE'):
        data.materialize(forged, case.root, case.counts)
    assert not case.calls['provider'] and not case.calls['targets']


def test_bound_count_helper_authenticates_code_bytes(case):
    module = case.real_helper(case.owner, case.qualified)
    assert module.SENTINEL == 7
    Path(case.helper_ref['path']).write_text('SENTINEL = 8\n')
    with pytest.raises(ValueError, match='COUNT_HELPER_BYTES'):
        case.real_helper(case.owner, case.qualified)


def test_packet_uses_only_genuine_features_and_dynamic_truth_cutoff(case, monkeypatch):
    from gx1.contracts import market_state_ta_integrated_model_v1 as model
    result = data.materialize(case.plan, case.root, case.counts)
    ctx = data.load_context(result['folds']['F1'], population='score', shared_provider=case.provider)
    keys = ('ctx_cat', 'ctx_cont', 'seq_d1', 'seq_h1', 'seq_h4', 'seq_m15', 'seq_m5', 'seq_x', 'snap_x')
    monkeypatch.setattr(model, '_native_bar_feature_keys', lambda binding: keys)
    packet = data.packet(ctx, np.array([0, ctx['rows']-1], np.int64))
    assert set(packet) == {'features', 'truth'} and set(packet['features']) == set(keys)
    assert all(t.device.type == 'cpu' and t.shape[0] == 2 for t in packet['features'].values())
    assert packet['truth']['validity_ns'][-1, -1] > ctx['fold_upper_ns']
    assert not packet['truth']['mature'][-1, -1] and case.calls['gathers'] == 1


@pytest.mark.parametrize('population', ['FIT', '', None, True])
def test_load_context_rejects_undeclared_population(case, population):
    with pytest.raises(ValueError, match='POPULATION'):
        data.load_context({'path': '/unused.json', 'sha256': '0'*64}, population=population)
@pytest.fixture
def h4_temporal_case(tmp_path, monkeypatch):
    """One tiny full outer axis, three supported classes and one exact-cutoff censor."""
    from gx1.audit import native_ta_feature_evidence_v1 as pure
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    ns = lambda value: int(np.datetime64(value, 'ns').astype(np.int64))
    lo, cut, hi = map(ns, ('2021-01-01', '2021-07-01', '2022-01-01'))
    issue = np.array([ns(value) for value in ('2021-01-04T12:00', '2021-02-01T12:00',
        '2021-03-01T12:00', '2021-04-01T12:00', '2021-06-30T20:00',
        '2021-07-01T12:00', '2021-08-02T12:00', '2021-09-01T12:00', '2021-10-01T12:00')], np.int64)
    rows = np.arange(len(issue), dtype=np.int64) + 100
    labels = np.array([0, 1, 2, -1, 0, 0, 1, 2, -1], np.int64); known = labels >= 0
    targets = {'issue_ns': issue, 'source_rows': rows, 'preference_class': labels,
        'preference_mask': known, 'preference_available_ns': np.where(known, issue + 240*60_000_000_000, -1)}
    snapshot = publish(tmp_path, 'SNAPSHOT.json', {'synthetic': True})
    base = {'schema_version': data.MANIFEST_SCHEMA, 'fold_id': 'F1', 'source_snapshot': snapshot,
        'fit': {'lower_ns': lo, 'upper_ns': hi, 'rows': len(issue),
            'issue_ns_sha256': digest(issue), 'source_rows_sha256': digest(rows)}}
    base_ref = publish(tmp_path, 'F1_MANIFEST.json', base)
    path = issue_path_contract()
    coordinates = [{'name': 'unused_' + str(i)} for i in range(35)]
    for col, (side, field) in enumerate(((side, field) for side in ('UP', 'DOWN')
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')), 22):
        coordinates[col] = {'name': field + '.H4.' + side + '.ATR', 'field': field + '_atr',
            'index': [3, 0 if side == 'UP' else 1], 'mask': 'path_observed&scale_known',
            'unit': 'issue_causal_TF_ATR'}
    schema = pure._seal({'fold_id': 'F1', 'base_target_contract_sha256': path['contract_sha256'],
        'timeframes': path['timeframes'], 'side_order': ['UP', 'DOWN'], 'model_input': False,
        'unknown_float': 'NaN_with_false_mask', 'regression': coordinates,
        'regression_names': [c['name'] for c in coordinates]})
    schema_ref = publish(tmp_path, 'MODEL_SCHEMA.json', schema)
    source = {'fold_id': 'F1', 'population_role': 'FIT', 'M1_used': False, 'TEST_rows': 0,
        'model_schema': schema_ref, 'target_contract_sha256': schema['contract_sha256'],
        'arrays': publish(tmp_path, 'EVENTS.npz', b'never-loaded'),
        'lower_ns': lo, 'upper_ns': hi, 'rows': len(issue),
        'issue_ns_sha256': digest(issue), 'source_rows_sha256': digest(rows)}
    source_ref = publish(tmp_path, 'SOURCE_CERTIFICATE.json', source)
    parent_design = publish(tmp_path, 'PARENT_DESIGN.json', {'synthetic': True})
    parent_task = pure.h4_preference_fit_contract(source_certificate=source, source_certificate_ref=source_ref,
        source_schema=schema, source_schema_ref=schema_ref, fit_cutoff_ns=hi,
        expected_class_counts=[3, 2, 2], design_ref=parent_design)
    cached = pure._seal({'schema_version': data._H4_SCHEMA + '_target_certificate',
        'fold_id': 'F1', 'population_role': 'FIT', 'rows': len(issue), 'known_rows': 7,
        'unknown_rows': 2, 'class_counts': [3, 2, 2], 'fit_cutoff_ns': hi,
        **{k: parent_task[k] for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref',
            'original_target_contract_sha256', 'issue_ns_sha256', 'source_rows_sha256')},
        'array_headers': data._headers(targets), 'task_contract_sha256': parent_task['contract_sha256']})
    cached_ref = publish(tmp_path, 'CACHED_CERTIFICATE.json', cached)
    payload = __import__('io').BytesIO(); np.savez_compressed(payload, **targets)
    target_ref = publish(tmp_path, 'CACHED_TARGETS.npz', payload.getvalue())
    splits = {}
    for name, selected, upper in (('earlier_FIT', issue < cut, cut), ('later_CONTROL', issue >= cut, hi)):
        take = np.flatnonzero(selected).astype(np.int64)
        own = {k: a[take].copy() for k, a in targets.items()}
        if name == 'earlier_FIT':
            # Equality at cutoff must be UNKNOWN, even though it was known in full-year FIT.
            own['preference_mask'][-1] = False
            own['preference_class'][-1] = own['preference_available_ns'][-1] = -1
        mask = own['preference_mask']
        splits[name] = {'rows': len(take), 'known_rows': int(mask.sum()), 'UNKNOWN_rows': int((~mask).sum()),
            'class_counts': [1, 1, 1], 'source_position_sha256': digest(take),
            'array_headers': data._headers(own), 'first_issue_ns': int(own['issue_ns'][0]),
            'last_issue_ns': int(own['issue_ns'][-1]), 'max_known_available_ns': int(own['preference_available_ns'][mask].max())}
    cohort = {'full_axis_rows': len(issue), 'full_cached_known': 7, 'full_cached_UNKNOWN': 2,
        'boundary_known_censored': 1, 'outer_earlier_axis_preserved': True,
        'fit_known_endpoint_strictly_before_control': True, 'split': splits}
    cohort_ref = publish(tmp_path, 'COHORT_BINDING.json', cohort)
    design = {'schema_version': 'gx1_H4_fixed_temporal_data_binding_design_v1',
        'status': 'ADOPTED_SOURCE_PREPARATION_ONLY_NO_EXECUTION', 'base_fold_manifest': base_ref,
        'cached_H4_certificate': cached_ref, 'cached_H4_targets': target_ref, 'cohort_binding': cohort_ref,
        'lower_ns': lo, 'cutoff_ns': cut, 'upper_ns': hi,
        'earlier': {k: splits['earlier_FIT'][k] for k in ('rows', 'known_rows', 'UNKNOWN_rows', 'class_counts')},
        'later': {k: splits['later_CONTROL'][k] for k in ('rows', 'known_rows', 'UNKNOWN_rows', 'class_counts')},
        **{k: False for k in ('statistics_materialization_authorized', 'new_fit_admitted',
            'training_authorized', 'NN_forwards_authorized', 'TEST_authorized', 'trading_authority')}}
    design_ref = publish(tmp_path, 'DESIGN.json', design); monkeypatch.setattr(data, 'H4_TEMPORAL_DESIGN', design_ref)
    target = hlc.all_tf_provider_hlc_state_contract(); spec = objective._native_future_state_spec(target)
    starts = np.empty((len(issue), 5), np.int64); ends = starts.copy()
    for j, tf in enumerate(objective.TIMEFRAMES):
        duration = spec['tf_duration_ns'][tf]; origin = spec['tf_origin_ns'][tf]
        starts[:, j] = origin + ((issue - origin + duration - 1) // duration) * duration
        ends[:, j] = starts[:, j] + duration
    mt = ends < hi; obs = publish(tmp_path, 'OBSERVATION.json', {'synthetic': True})
    obs.update(target_contract_sha256=target['contract_sha256'], source_binding_sha256=target['provider_hlc_source_binding_sha256'])
    truth = {'issue_ns': issue, 'target_start_ns': starts, 'validity_ns': ends,
        'target_present': np.ones_like(mt), 'mature': mt.copy(), 'nominal_complete': np.ones_like(mt),
        'state_window_complete': mt.copy(), 'partial_range_active': np.zeros_like(mt),
        'activity_known': mt.copy(), 'activity': mt.copy(), 'side_known': mt.copy(),
        'side_up': mt.copy(), 'provider_hlc_observed': mt.copy(), 'state_hlc_observed': mt.copy(),
        'target_observation_certificate_ref': obs}
    truth['provider_hlc_observed'][:, 0] = False
    objective._native_future_state_truth(truth, rows=len(issue), fold_upper_ns=hi, target_contract=target)
    fields = training.all_tf_provider_hlc_truth_fields(target)
    for key in fields: truth[key].flags.writeable = False
    calls = {'normalization': []}
    class Provider:
        issue_ns = issue; source_row = rows; input_ready = np.ones(len(issue), np.bool_)
        def input_binding(self, normalization):
            return {'input_normalization_sha256': normalization['contract_sha256']}
    provider = Provider()
    def norm_fit(p, *, fit_source_rows, cutoff_ns):
        assert p is provider
        calls['normalization'].append((fit_source_rows.copy(), cutoff_ns))
        positions = np.searchsorted(rows, fit_source_rows)
        return pure._seal({'fit_population': {'cutoff_ns': cutoff_ns, 'issue_rows': len(fit_source_rows),
            'selected_issue_ns_sha256': digest(issue[positions]), 'selected_source_rows_sha256': digest(fit_source_rows)}})
    owner = SimpleNamespace(read=read, ref=ref, development_publish=publish)
    cache = SimpleNamespace(fit_technical_only_normalization=norm_fit)
    monkeypatch.setattr(data, '_owners', lambda: (owner, training, objective, cache))
    actual_metadata = data.metadata; actual_context = data.load_context
    parent_checked = {'manifest_value': base}
    def metadata(binding):
        return parent_checked if binding == base_ref else actual_metadata(binding)
    def context(binding, *, population='fit', shared_provider=None):
        if binding != base_ref:
            return actual_context(binding, population=population, shared_provider=shared_provider)
        assert population == 'fit'
        return {'provider': provider if shared_provider is None else shared_provider, 'truth': truth,
            'source_rows': rows, 'target_contract': target, 'positions': np.arange(len(issue), dtype=np.int64),
            'feature_archive_decodes': int(shared_provider is None), 'target_archive_decodes': 1}
    monkeypatch.setattr(data, 'metadata', metadata); monkeypatch.setattr(data, 'load_context', context)
    output = tmp_path / 'TEMPORAL'; output.mkdir()
    return SimpleNamespace(root=output, design=design, design_ref=design_ref, counts=dict.fromkeys(data.H4_TEMPORAL_COUNTERS, 0),
        provider=provider, calls=calls, original=targets, truth=truth, cohort=cohort, base_ref=base_ref)


def test_h4_temporal_materialization_keeps_outer_axis_and_own_prefix_statistics(h4_temporal_case):
    c = h4_temporal_case; before = data._headers(c.original)
    result = data.materialize_h4_temporal_data(c.design_ref, c.root, c.counts)
    assert result['counts'] == dict(feature_cache_payload_loads=1, parent_target_archive_loads=1,
        parent_truth_fields_decoded=14, cached_H4_archive_loads=1, cached_H4_arrays_decoded=5,
        normalization_fits=1, H4_prior_fits=1, cached_H4_target_splits=2,
        target_archive_writes=2, target_archive_readbacks=2, target_certificates=2,
        task_contract_writes=1, input_binding_writes=1, manifests=1)
    assert len(list(c.root.glob('*.npz'))) == 2
    checked = data.metadata(result['manifest']); prior = checked['H4_fit_class_prior']
    assert prior['rows'] == 5 and prior['known_rows'] == 3 and prior['unknown_rows'] == 2
    assert prior['class_counts'] == [1, 1, 1] and prior['probabilities'] == [1/3]*3
    assert checked['h4_task_contract']['parent_task_contract_sha256'] != checked['h4_task_contract']['contract_sha256']
    assert len(c.calls['normalization']) == 1
    selected, cutoff = c.calls['normalization'][0]
    assert np.array_equal(selected, c.original['source_rows'][:5]) and cutoff == c.design['cutoff_ns']
    fit = data.load_context(result['manifest'], shared_provider=c.provider)
    control = data.load_context(result['manifest'], population='score', shared_provider=c.provider)
    assert fit['rows'] == 5 and control['rows'] == 4
    assert fit['population_role'] == 'FIT' and control['population_role'] == 'CONTROL'
    assert 'prior' not in fit and fit['H4_fit_class_prior'] == control['H4_fit_class_prior']
    assert fit['normalization'] == control['normalization']
    assert not fit['h4_targets']['preference_mask'][-1]
    assert fit['h4_targets']['preference_class'][-1] == fit['h4_targets']['preference_available_ns'][-1] == -1
    assert not fit['truth']['mature'][-1, -1] and fit['truth']['nominal_complete'][-1, -1]
    assert not fit['truth']['activity_known'][-1, -1]
    assert fit['target_archive_decodes'] == fit['cached_H4_target_archive_decodes'] == 1
    assert fit['feature_archive_decodes'] == 0 and not fit['h4_targets']['issue_ns'].flags.writeable
    assert data._headers(c.original) == before


def test_h4_temporal_metadata_never_loads_payload_or_fits(h4_temporal_case, monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as pure
    c = h4_temporal_case; result = data.materialize_h4_temporal_data(c.design_ref, c.root, c.counts)
    def forbidden(*args, **kwargs): raise AssertionError('H4_METADATA_PAYLOAD_OR_FIT')
    monkeypatch.setattr(np, 'load', forbidden)
    monkeypatch.setattr(data._owners()[3], 'fit_technical_only_normalization', forbidden)
    monkeypatch.setattr(pure, 'fit_h4_preference_class_prior', forbidden)
    assert data.metadata(result['manifest'])['h4_task_contract']['rows'] == 5


@pytest.mark.parametrize('fault', ['reference', 'cutoff', 'lower', 'upper'])
def test_h4_temporal_design_reference_and_fixed_dates_are_strict(h4_temporal_case, monkeypatch, fault):
    c = h4_temporal_case; binding = dict(c.design_ref)
    if fault == 'reference':
        binding['sha256'] = '0'*64
    else:
        design = copy.deepcopy(c.design); design[fault + '_ns'] += 300_000_000_000
        binding = publish(c.root, 'OTHER_DESIGN.json', design)
        monkeypatch.setattr(data, 'H4_TEMPORAL_DESIGN', binding)
    with pytest.raises(ValueError, match='H4_TEMPORAL_DESIGN'):
        data.materialize_h4_temporal_data(binding, c.root, c.counts)
    assert not c.calls['normalization']


@pytest.mark.parametrize('fault', ['cohort', 'base', 'cutoff', 'positions', 'certificate'])
def test_h4_temporal_metadata_rejects_cohort_reference_and_axis_drift(h4_temporal_case, fault):
    c = h4_temporal_case; result = data.materialize_h4_temporal_data(c.design_ref, c.root, c.counts)
    manifest = read(result['manifest'])
    if fault in ('cohort', 'base'):
        manifest['cohort_binding' if fault == 'cohort' else 'base_fold_manifest']['sha256'] = 'f'*64
    elif fault == 'cutoff': manifest['fit']['upper_ns'] += 300_000_000_000
    elif fault == 'positions': manifest['fit']['selection']['source_position_sha256'] = 'f'*64
    else: manifest['fit']['certificate'] = manifest['score']['certificate']
    forged = publish(c.root, 'FORGED_MANIFEST.json', manifest)
    with pytest.raises((ValueError, AssertionError)): data.metadata(forged)


@pytest.mark.parametrize('fault', ['normalization_cutoff', 'normalization_axis', 'normalization_rows',
    'prior_counts', 'prior_probabilities', 'prior_known_axis', 'prior_task'])
def test_h4_temporal_metadata_rejects_statistics_from_another_cohort(h4_temporal_case, fault):
    from gx1.audit import native_ta_feature_evidence_v1 as pure
    c = h4_temporal_case; result = data.materialize_h4_temporal_data(c.design_ref, c.root, c.counts)
    manifest = read(result['manifest'])
    key = 'normalization' if fault.startswith('normalization') else 'H4_fit_class_prior'
    value = read(manifest[key])
    if fault == 'normalization_cutoff': value['fit_population']['cutoff_ns'] = c.design['upper_ns']
    if fault == 'normalization_axis': value['fit_population']['selected_issue_ns_sha256'] = 'f'*64
    if fault == 'normalization_rows': value['fit_population']['issue_rows'] -= 1
    if fault == 'prior_counts': value['class_counts'] = [2, 1, 1]
    if fault == 'prior_probabilities': value['probabilities'] = [0.5, 0.25, 0.25]
    if fault == 'prior_known_axis': value['active_FIT_source_rows_sha256'] = 'f'*64
    if fault == 'prior_task': value['task_contract'] = c.base_ref
    value = pure._seal({k: v for k, v in value.items() if k != 'contract_sha256'})
    manifest[key] = publish(c.root, 'OTHER_STATISTICS.json', value)
    if key == 'normalization':
        binding = {'input_normalization_sha256': value['contract_sha256']}
        manifest['input_binding'] = binding
        manifest['input_binding_ref'] = publish(c.root, 'OTHER_BINDING.json', binding)
    forged = publish(c.root, 'FORGED_MANIFEST.json', manifest)
    with pytest.raises(ValueError, match='H4_TEMPORAL_OWN_STATISTICS'): data.metadata(forged)


@pytest.mark.parametrize('fault', ['unknown_label', 'unknown_available', 'known_available', 'cutoff_equality'])
def test_h4_temporal_unknown_and_exact_endpoint_are_not_relabelled(h4_temporal_case, fault):
    c = h4_temporal_case
    arrays = {k: a[:5].copy() for k, a in c.original.items()}
    arrays['preference_mask'][-1] = False
    arrays['preference_class'][-1] = arrays['preference_available_ns'][-1] = -1
    if fault == 'unknown_label': arrays['preference_class'][3] = 2
    if fault == 'unknown_available': arrays['preference_available_ns'][3] = arrays['issue_ns'][3]
    if fault == 'known_available': arrays['preference_available_ns'][0] += 300_000_000_000
    if fault == 'cutoff_equality':
        arrays['preference_mask'][-1] = True; arrays['preference_class'][-1] = 0
        arrays['preference_available_ns'][-1] = c.design['cutoff_ns']
    with pytest.raises(ValueError, match='H4_TEMPORAL_UNKNOWN_MATURITY'):
        data._h4_temporal_target_domain(arrays, c.design['lower_ns'], c.design['cutoff_ns'])


def test_h4_temporal_split_payload_tamper_is_rejected(h4_temporal_case):
    c = h4_temporal_case; result = data.materialize_h4_temporal_data(c.design_ref, c.root, c.counts)
    binding = read(result['manifest'])['fit']['arrays']; path = Path(binding['path'])
    path.write_bytes(path.read_bytes() + b'tamper')
    with pytest.raises(ValueError, match='H4_TEMPORAL_ARRAY_BYTES'):
        data.load_context(result['manifest'], shared_provider=c.provider)
