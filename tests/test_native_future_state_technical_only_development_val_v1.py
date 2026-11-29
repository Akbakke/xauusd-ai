"""CPU-only VAL data scope/authentication tests; no actual cache or model loads."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_future_state_technical_only_development_val_v1 as v
from gx1.contracts import native_future_state_provider_hlc_v1 as hlc


def ref(name):
    return {'path': '/synthetic/' + name + '.json', 'sha256': 'a' * 64}


@pytest.fixture
def metadata_inputs(monkeypatch):
    profile = {'name': 'entry_only_native_xau_technical_mtf_v1', 'contract_sha256': 'b' * 64}
    target = hlc.all_tf_provider_hlc_state_contract(); model = {'current': 'model'}
    roles = ('feature_snapshot', 'feature_archive', 'normalization', 'prior', 'scope_clearance', 'input_binding', 'dataset')
    inputs = {k: ref(k) for k in roles}; raw_tape = ref('raw_tape'); manifest = ref('native')
    ib = {'execution_profile': profile, 'input_normalization_sha256': 'norm'}
    physical = {'native_manifest': manifest, 'target_contract': target, 'input_binding': ib}
    sources = {k: hlc.ALL_TF_SOURCE_BINDINGS[k] for k in hlc.ALL_TF_EVIDENCE_KEYS}
    design_ref = ref('design')
    design = {'schema_version': 'gx1_native_ta_30epoch_source_design_v1', 'model_contract': model,
        'feature_execution_profile': profile,
        'TRAIN': {'rows': v.TRAIN_ROWS, 'start_inclusive': '2021-01-01', 'end_exclusive': '2026-01-01'},
        'development_VAL': {'rows': v.VAL_ROWS, 'start_inclusive': '2026-01-01', 'end_exclusive': '2026-07-01',
            'feature_snapshot': inputs['feature_snapshot'], 'feature_archive': inputs['feature_archive'],
            'TRAIN_frozen_normalization': inputs['normalization'], 'TRAIN_frozen_prior': inputs['prior'],
            'scope_clearance': inputs['scope_clearance']}}
    snapshot = {'archive': inputs['feature_archive'], 'arrays': {'retained_issue_rows': {'shape': [v.TRAIN_ROWS + v.VAL_ROWS]}},
        'surfaces_metadata': {'provider_contract': {'execution_profile': profile}, 'axes': {'sealed': 'axes'}}}
    norm = {'execution_profile': profile, 'contract_sha256': 'norm', 'fit_population': {'issue_rows': v.TRAIN_ROWS,
        'cutoff_ns': v.VAL_START, 'selected_issue_ns_sha256': v.TRAIN_SHA, 'selected_source_rows_sha256': 'c' * 64}}
    prior = {'fit_population': {'issue_rows': v.TRAIN_ROWS, 'cutoff_ns': v.VAL_START, 'issue_ns_sha256': v.TRAIN_SHA}}
    request = {'from': '2025-12-01T00:00:00Z', 'to': '2026-06-30T22:00:00Z', 'price': 'MBA', 'dailyAlignment': 22,
        'alignmentTimezone': 'UTC', 'smooth': False, 'includeFirst': True}
    provider_manifest = {'schema_version': 'gx1_all_tf_bar_compare_v1', 'seal_ns': v.VAL_END,
        'provider_responses': {tf: [{'request': {**request, 'granularity': 'D' if tf == 'D1' else tf},
            'response': ref('response_' + tf)}] for tf in v.TF[1:]}}
    graph = {design_ref['path']: design, v.PREPARATION['path']: {'status': 'COMPLETE_TECHNICAL_ONLY_PREPARATION',
        'model_contract': model, 'physical_metadata': physical, 'inputs': inputs},
        inputs['feature_snapshot']['path']: snapshot, inputs['normalization']['path']: norm,
        inputs['prior']['path']: prior, inputs['input_binding']['path']: ib,
        inputs['scope_clearance']['path']: {'status': 'PASS_TECHNICAL_ONLY_SCOPE'},
        inputs['dataset']['path']: {'raw_target_tape': raw_tape, 'provider_observation_sources': sources,
            'source_closure_contract': 'original_closure'},
        v.RAW_RESULT['path']: {'status': 'COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT', 'test_data_used': False,
            'source_spec': {'cutoff_ns': v.VAL_END, 'manifest': manifest}, 'target_tape': raw_tape},
        sources['provider_manifest']['path']: provider_manifest,
        sources['restoration_result']['path']: {'status': 'COMPLETE_RESTORED_PROVIDER_OBSERVATION_PARITY',
            'all_higher_TF_13_fields_exact': True, 'TEST_used': False},
        sources['m5_raw_integrity_acceptance']['path']: {'status': 'PASS_RAW_MBA_CANONICAL_REPRODUCTION_WITH_DECLARED_FILTER'}}
    monkeypatch.setattr(v, 'read', lambda binding: copy.deepcopy(graph[binding['path']]))
    monkeypatch.setattr(v.np, 'load', lambda *a, **k: pytest.fail('metadata decoded NPZ'))
    return design_ref, graph, inputs


def test_metadata_reuses_same_feature_archive_and_train_statistics_without_decode(metadata_inputs):
    design_ref, graph, inputs = metadata_inputs
    m = v.build_metadata(design_ref)
    assert m['feature_archive'] == inputs['feature_archive']
    assert m['normalization'] == inputs['normalization'] and m['prior'] == inputs['prior']
    assert m['VAL']['rows'] == 34934 and m['VAL']['upper_ns'] == v.VAL_END
    assert m['TRAIN']['rows'] == 354550 and m['TRAIN']['upper_ns'] == v.VAL_START
    assert m['normalization_fits'] == m['prior_fits'] == m['TEST_rows'] == m['model_constructions'] == 0
    assert set(m['provider_sources']) == set(hlc.ALL_TF_EVIDENCE_KEYS)


@pytest.mark.parametrize('change', ['val_seal', 'train_cutoff', 'prior_axis', 'wrong_feature', 'test_tape', 'parity'])
def test_metadata_rejects_scope_refit_identity_or_uncertified_provider(metadata_inputs, change):
    design_ref, graph, inputs = metadata_inputs
    if change == 'val_seal': graph[design_ref['path']]['development_VAL']['end_exclusive'] = '2026-08-01'
    elif change == 'train_cutoff': graph[inputs['normalization']['path']]['fit_population']['cutoff_ns'] = v.VAL_END
    elif change == 'prior_axis': graph[inputs['prior']['path']]['fit_population']['issue_ns_sha256'] = 'changed'
    elif change == 'wrong_feature': graph[design_ref['path']]['development_VAL']['feature_archive'] = ref('other')
    elif change == 'test_tape': graph[v.RAW_RESULT['path']]['source_spec']['cutoff_ns'] = v.VAL_END + 300000000000
    else: graph[hlc.ALL_TF_SOURCE_BINDINGS['restoration_result']['path']]['all_higher_TF_13_fields_exact'] = False
    with pytest.raises(ValueError, match='TA_DEVELOPMENT_VAL_'): v.build_metadata(design_ref)


def parent_truth(high=104., low=100., close=104., atr=4.):
    issue = np.asarray([v.VAL_START + 4 * 86400000000000], np.int64)
    spec = hlc.all_tf_provider_hlc_state_contract()
    durations = np.asarray([spec['tf_duration_ns'][tf] for tf in v.TF], np.int64)
    origins = np.asarray([spec['tf_origin_ns'][tf] for tf in v.TF], np.int64)
    starts = ((issue[:, None] - origins + durations - 1) // durations) * durations + origins
    shape = starts.shape; present = np.ones(shape, np.bool_); complete = present.copy(); complete[:, 1:] = False
    prices = np.broadcast_to(np.asarray([low, high, low, close], np.float64), shape + (4,)).copy()
    scale = np.full(shape, 0.5 * atr, np.float64); ranges = np.full(shape, high - low, np.float64)
    active = np.isfinite(scale) & (ranges > 0) & (ranges >= scale)
    flat = complete & ((ranges == 0) | (np.isfinite(scale) & (ranges < scale)))
    up = np.where(scale > 0, close - low >= scale, close - low > 0)
    down = np.where(scale > 0, high - close >= scale, high - close > 0)
    parent = {'issue_ns': issue, 'target_start_ns': starts, 'validity_ns': starts + durations,
        'target_present': present, 'mature': present.copy(), 'nominal_complete': complete.copy(),
        'state_window_complete': complete, 'partial_range_active': active & ~complete,
        'activity_known': active | flat, 'activity': active, 'side_known': complete & active & (up ^ down),
        'side_up': complete & active & (up ^ down) & up, 'target_ohlc': prices,
        'target_range': ranges, 'atr14_asof': np.full(shape, atr, np.float64),
        'state_activity_scale': scale, 'atr_asof_available_ns': np.broadcast_to(issue[:, None] - 300000000000, shape).copy()}
    arrays = {tf: {'target_start_ns': starts[:, j].copy(), 'validity_ns': (starts + durations)[:, j].copy(),
        'hlc': prices[:, j][:, [1, 2, 3]].copy()} for j, tf in enumerate(v.TF) if j}
    cert = {**ref('VAL_certificate'), 'target_contract_sha256': spec['contract_sha256'],
        'source_binding_sha256': spec['provider_hlc_source_binding_sha256']}
    return parent, arrays, cert


@pytest.mark.parametrize('high,close,atr,known,side,up', [
    (104., 104., 4., True, True, True), (104., 100., 4., True, True, False),
    (104., 102., 4., True, False, False), (101., 100.5, 4., True, False, False),
    (100., 100., 0., True, False, False), (104., 104., float('nan'), False, False, False)])
def test_v3_observation_equations_keep_flat_ambiguity_and_missing_scale(high, close, atr, known, side, up):
    parent, arrays, cert = parent_truth(high=high, close=close, atr=atr)
    original = {k: a.copy() for k, a in parent.items()}
    truth = v.project_observed_truth(parent, arrays, cert)
    assert truth['activity_known'].tolist() == [[known] * 5]
    assert truth['side_known'].tolist() == [[side] * 5]
    assert truth['side_up'].tolist() == [[up] * 5]
    assert truth['provider_hlc_observed'].tolist() == [[False, True, True, True, True]]
    assert all(np.array_equal(parent[k], a, equal_nan=True) for k, a in original.items())


@pytest.mark.parametrize('change', ['test_issue', 'wrong_hlc', 'wrong_target_clock', 'future_ATR'])
def test_val_pointwise_authentication_rejects_bad_evidence(change):
    parent, arrays, cert = parent_truth()
    if change == 'test_issue': parent['issue_ns'][0] = v.VAL_END
    elif change == 'wrong_hlc': arrays['H1']['hlc'][0, 0] += 1
    elif change == 'wrong_target_clock': arrays['H4']['target_start_ns'][0] += 300000000000
    else: parent['atr_asof_available_ns'][:, 0] = parent['issue_ns'] + 1
    with pytest.raises(ValueError, match='TA_DEVELOPMENT_VAL_'): v.project_observed_truth(parent, arrays, cert)


def test_slice_truth_preserves_certificate_and_readonly_arrays(monkeypatch):
    parent, arrays, cert = parent_truth(); truth = v.project_observed_truth(parent, arrays, cert)
    context = {'truth': truth, 'source_rows': np.asarray([5], np.int64), 'target_contract': {}}
    calls = []; monkeypatch.setattr(v, '_validate_truth', lambda t, c: calls.append(t['issue_ns'].copy()))
    out = v.slice_truth(context, np.asarray([0], np.int64))
    assert len(calls) == 1 and out['target_observation_certificate_ref'] == cert
    assert all(not out[k].flags.writeable for k in v.TRUTH)
    out['target_observation_certificate_ref']['path'] = 'changed'
    assert truth['target_observation_certificate_ref'] == cert


@pytest.mark.parametrize('take', [np.asarray([], np.int64), np.asarray([True]), np.asarray([1], np.int64),
    np.asarray([-1], np.int64), np.asarray([0, 0], np.int64)])
def test_slice_rejects_bad_cursor_before_decode(take):
    with pytest.raises(ValueError, match='SLICE_ROWS'): v.slice_truth({'source_rows': np.asarray([0])}, take)


def test_reference_hash_and_immutable_publish_do_not_overwrite(tmp_path):
    first = v._publish(tmp_path, 'receipt.json', {'zero': 0})
    assert v.read(first) == {'zero': 0}
    with pytest.raises(Exception): v._publish(tmp_path, 'receipt.json', {'changed': True})
    assert v.read(first) == {'zero': 0}
    (tmp_path / 'receipt.json').write_text('{}')
    with pytest.raises(ValueError, match='REFERENCE_SHA'): v.read(first)
