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
