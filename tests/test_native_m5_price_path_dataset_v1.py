"""Focused synthetic dataset/projection tests; no genuine payload or model fit."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_price_path_dataset_v1 as d

T = d.TICK_NS
START = 1704700800000000000  # Monday 2024-01-08 08:00 UTC, outside weekly closure.
SOURCE = {'path': '/synthetic/native.json', 'sha256': 'a' * 64}


def raw_fixture(issues):
    n = len(issues); shape = (n, 5); sided = (n, 5, 2)
    end = issues[:, None] + np.array([5, 15, 60, 240, 1440], np.int64)[None] * 60_000_000_000
    out = {'issue_path_contract': d.issue_path_contract(), 'issue_ns': issues.copy(),
        'source_row': np.arange(n, dtype=np.int64) + 1000, 'source_ref': SOURCE,
        'reference_price': np.full(n, 100., np.float64), 'reference_available_ns': issues.copy(),
        'horizon_minutes': np.array([5, 15, 60, 240, 1440], np.int64),
        'endpoint_ns': end, 'events': None, 'event_labels_generated': False}
    for key in ('terminal_observed', 'path_observed', 'path_mature', 'scale_known', 'observed_path_nonempty'):
        out[key] = np.ones(shape, np.bool_)
    out['scale_degenerate'] = np.zeros(shape, np.bool_)
    out['cost_observed'] = np.zeros(sided, np.bool_)
    out['path_observed'][:, -1] = False  # Full-population unsupported D1 remains an explicit fact.
    for key in ('terminal_censor_reason', 'path_censor_reason'):
        out[key] = np.zeros(shape, np.int8)
    for key in ('expected_open_bars', 'observed_bars', 'missing_open_bars'):
        out[key] = np.zeros(shape, np.int64)
    out['first_missing_open_ns'] = np.full(shape, -1, np.int64)
    out['prefix_observed_until_ns'] = end.copy()
    out['atr_asof_available_ns'] = np.broadcast_to(issues[:, None], shape).copy()
    out['atr_asof'] = np.ones(shape, np.float64)
    for key in ('terminal_move_price', 'terminal_move_bps', 'terminal_move_atr'):
        out[key] = np.ones(shape, np.float64)
    for base in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
        for unit in ('price', 'bps', 'atr'):
            out[base + '_' + unit] = np.ones(sided, np.float64)
            out[base + '_' + unit][:, -1] = np.nan
    out['mfe_atr'][:, 0, 0] = np.arange(n) - 1.  # Negative and zero must be retained.
    out['observed_mfe_lower_bound_price'] = np.ones(sided, np.float64)
    for key in ('peak_bar_start_ns', 'peak_available_ns', 'peak_source_row'):
        out[key] = np.ones(sided, np.int64)
    out['extrema_order_code'] = np.zeros(sided, np.int8)
    return out


@pytest.fixture
def context(tmp_path):
    inputs_root = tmp_path / 'inputs'; inputs_root.mkdir()
    issues = START + np.array([0, 1, 2, 3, 10, 11, 12, 13], np.int64) * T
    state = {'cutoff_ns': d.CUTOFF_NS, 'native_manifest': SOURCE,
        'raw_target_tape': {'path': '/synthetic/raw.npz', 'sha256': 'b' * 64},
        'array_headers': {'issue_ns': {'dtype': np.dtype(np.int64).str, 'shape': [len(issues)],
                                     'sha256': d.digest(issues)}},
        'TRAIN_issue_ns_sha256': d.digest(issues)}
    state_ref = d.publish_json(inputs_root, 'STATE.json', state)
    inputs = {'state_dataset': state_ref, 'native_manifest': SOURCE, 'raw_tape': state['raw_target_tape']}
    snapshot = {'path': '/synthetic/features.json', 'sha256': 'c' * 64}
    for fold in d.FOLDS:
        manifest = {'fold_id': fold, 'source_dataset': state_ref, 'source_snapshot': snapshot, 'TEST_rows': 0}
        for pop, take, lower, upper in (
                ('fit', slice(0, 4), int(issues[0]), int(issues[4])),
                ('score', slice(4, 8), int(issues[4]), int(issues[-1] + T))):
            q = issues[take]; source_rows = np.arange(20, 28, dtype=np.int64)[take]
            arrays = {'issue_ns': q, 'source_rows': source_rows}
            array_ref = d._publish_npz(inputs_root, fold + '_' + pop + '.npz', arrays)
            descriptor = {'rows': len(q), 'lower_ns': lower, 'upper_ns': upper,
                'issue_ns_sha256': d.digest(q), 'source_rows_sha256': d.digest(source_rows), 'arrays': array_ref}
            cert_ref = d.publish_json(inputs_root, fold + '_' + pop + '_CERT.json', {
                **descriptor, 'fold_id': fold, 'population_role': pop.upper(),
                'source_dataset': state_ref, 'source_snapshot': snapshot})
            manifest[pop] = {**descriptor, 'certificate': cert_ref}
            inputs[fold + '_' + pop + '_arrays'] = array_ref
            inputs[fold + '_' + pop + '_certificate'] = cert_ref
        inputs[fold + '_manifest'] = d.publish_json(inputs_root, fold + '_MANIFEST.json', manifest)
    source_issues = START + np.arange(400, dtype=np.int64) * T
    prices = np.tile(np.array([100., 102., 98., 100.]), (len(source_issues), 1))
    tape = SimpleNamespace(issue_ns=source_issues, source_row=np.arange(len(source_issues), dtype=np.int64) + 1000,
        ohlc=prices, source_ref=SOURCE, cutoff_ns=d.CUTOFF_NS, calls=0)
    def gather(query, *, fold_upper_ns, fit_levels):
        tape.calls += 1
        assert fold_upper_ns == d.CUTOFF_NS and fit_levels is None
        assert np.array_equal(query, issues)
        out = raw_fixture(query)
        out['source_row'] = np.searchsorted(tape.issue_ns, query).astype(np.int64) + 1000
        return out
    tape.gather_issue_path = gather
    output = tmp_path / 'raw'; output.mkdir()
    plan = {'target_contract': d.issue_path_contract(), 'materialization_stage': 'raw',
            'inputs': inputs, 'expected_union_rows': len(issues), 'expected_union_issue_ns_sha256': d.digest(issues),
            'cutoff_ns': d.CUTOFF_NS, 'max_statistical_level_fit_populations': 4}
    return plan, output, tape


def test_raw_stage_once_whole_union_own_masks_complete_and_no_events(context):
    plan, root, tape = context
    report = d.materialize(plan, root, tape)
    assert tape.calls == report['raw_continuous_gathers'] == 1
    assert report['rows'] == 8 and report['logical_original_rows'] == 32
    assert report['target_level_fit_populations'] == 4 and report['event_projections'] == 0
    assert report['model_fits'] == report['NN_forwards'] == report['feature_payloads_copied'] == 0
    assert d.read(report['phase_completion'])['dataset'] == report['dataset']
    with np.load(report['raw_targets']['path'], allow_pickle=False) as archive:
        assert archive['source_rows'].tolist() == list(range(20, 28))
        assert archive['native_source_row'].tolist() == [1000, 1001, 1002, 1003, 1010, 1011, 1012, 1013]
        assert 'regression' not in archive.files and 'path_event_hit' not in archive.files
    levels = d.read(report['folds']['F1']['levels'])
    assert levels['support']['M5']['UP']['positive'] == 2
    assert levels['support']['M5']['UP']['zero'] == levels['support']['M5']['UP']['negative'] == 1
    assert levels['levels_atr'][-1] == [[None] * 4, [None] * 4]
    assert levels['support']['D1']['UP']['unknown'] == 4
    assert not list(root.glob('*MODEL_SCHEMA*'))
    with pytest.raises(ValueError, match='FRESH_DATASET'):
        d.materialize(plan, root, tape)
    assert tape.calls == 1


def test_own_projection_censors_future_floats_but_keeps_issue_atr(context):
    plan, _, tape = context
    raw = raw_fixture(tape.issue_ns[:8])
    subset = np.array([0, 1, 2, 3], np.int64)
    path = d.project_raw(raw, subset, cutoff_ns=int(raw['issue_ns'][4]), tape=tape,
                         clock=d._clock(tape, raw['issue_ns']))
    assert path['path_mature'][:3, 0].all() and not path['path_mature'][3, 0]
    assert not path['path_mature'][:, 2:].any()
    assert np.isnan(path['terminal_move_atr'][:, 2:]).all()
    assert np.isnan(path['mfe_atr'][:, 2:]).all()
    assert (path['peak_source_row'][:, 2:] == -1).all()
    assert np.isfinite(path['atr_asof']).all()
    assert not path['cost_observed'].any()


def test_levels_depend_only_on_known_positive_fit_rows(context):
    _, _, tape = context
    fit = raw_fixture(tape.issue_ns[:4])
    descriptor = {'upper_ns': int(tape.issue_ns[4]), 'source_rows_sha256': 'd' * 64}
    document, levels, known = d.fit_levels(fit, fold_id='F1', source_ref=SOURCE, original_population=descriptor)
    assert levels[0, 0].tolist() == [1.25, 1.5, 1.75, 1.9]
    assert known[0, 0].all() and not known[-1].any()
    assert document['nonpositive_rows_retained_as_negative_event_examples']
    changed = copy.deepcopy(fit)
    changed['mfe_atr'][:, -1] = 1e10  # Unknown full path cannot fit a level.
    assert d.fit_levels(changed, fold_id='F1', source_ref=SOURCE, original_population=descriptor)[0] == document


def test_events_phase_requires_completed_raw_and_never_regathers(context, tmp_path):
    plan, root, tape = context
    parent = d.materialize(plan, root, tape)
    event_plan = copy.deepcopy(plan); event_plan['materialization_stage'] = 'events'
    event_plan['inputs']['raw_parent'] = parent['phase_completion']
    for fold in d.FOLDS:
        event_plan['inputs'][fold + '_fit_levels'] = parent['folds'][fold]['levels']
    def forbidden(*args, **kwargs):
        pytest.fail('EVENTS must not recalculate continuous targets')
    tape.gather_issue_path = forbidden
    event_root = tmp_path / 'events'; event_root.mkdir()
    report = d.materialize(event_plan, event_root, tape)
    assert report['raw_continuous_gathers'] == report['target_level_fit_populations'] == 0
    assert report['event_projections'] == 8 and report['generic_targets_available']
    assert d.read(report['phase_completion'])['status'] == 'COMPLETE'
    packet = d.load_model_targets(report['folds']['F1']['populations']['fit']['certificate'])
    assert packet['regression'].shape == (4, 35) and packet['event'].shape == (4, 40)
    assert len(packet['regression_names']) == 35 and len(packet['event_names']) == 40
    assert np.isnan(packet['regression'][~packet['regression_mask']]).all()
    assert not packet['event'][~packet['event_mask']].any()
    assert packet['event_mask'][:, :4].all() and packet['event'][:, :4].all()
    assert not packet['event_mask'][:, -8:].any()


def test_gap_positive_hit_occurrence_does_not_invent_first_time(context):
    _, _, tape = context
    path = raw_fixture(tape.issue_ns[:1])
    path['_cutoff_ns'] = int(tape.issue_ns[10])
    path['endpoint_ns'][:] = int(tape.issue_ns[3])
    path['path_mature'][:] = True; path['path_observed'][:] = False
    path['first_missing_open_ns'][:] = int(tape.issue_ns[0])
    path['prefix_observed_until_ns'][:] = int(tape.issue_ns[0])
    tape.ohlc[:3, 1] = 100.
    tape.ohlc[3, 1] = 103.
    levels = np.ones((5, 2, 4), np.float64)
    known = np.ones(levels.shape, np.bool_)
    events = d.project_events(path, tape, levels, known)
    assert events['hit'][0, 0, 0].all() and events['hit_known'][0, 0, 0].all()
    assert not events['first_hit_bar_known'][0, 0, 0].any()
    assert (events['censor_reason'][0, 0, 0] == 1).all()
    assert (events['event_available_ns'][0, 0, 0] == tape.issue_ns[3]).all()
    assert (events['right_censor_ns'][0, 0, 0] == -1).all()


def test_generic_schema_retains_all_tf_heads_unknowns_and_availability(context):
    _, _, tape = context
    path = raw_fixture(tape.issue_ns[:2]); path['_cutoff_ns'] = d.CUTOFF_NS
    levels = np.ones((5, 2, 4), np.float64)
    known = np.zeros(levels.shape, np.bool_)
    schema = d.model_schema('F1', {'path': '/synthetic/levels.json', 'sha256': 'e' * 64})
    arrays = d._generic(path, d.project_events(path, tape, levels, known), schema)
    packet = d.model_targets(arrays, schema)
    assert set(packet) == set(d.GENERIC_ARRAYS) | {'regression_names', 'event_names', 'target_contract_sha256'}
    assert 'mfe.D1.DOWN.ATR' in packet['regression_names'] and 'hit.D1.DOWN.q90' in packet['event_names']
    assert not packet['event_mask'].any()
    arrays['event_available_ns'][0, 0] = int(tape.issue_ns[1])
    with pytest.raises(ValueError, match='GENERIC_AVAILABILITY'):
        d.model_targets(arrays, schema)


def test_canonical_union_sha_rejected_before_target_gather(context):
    plan, root, tape = context
    plan['expected_union_rows'] += 1
    with pytest.raises(ValueError, match='EXPECTED_UNION_ROWS'):
        d.materialize(plan, root, tape)
    assert tape.calls == 0 and not (root / 'RAW_PHASE_COMPLETE.json').exists()


def test_explicit_stage_required_and_partial_raw_cannot_be_parent(context, tmp_path):
    plan, root, tape = context
    del plan['materialization_stage']
    with pytest.raises(ValueError, match='EXPLICIT_MATERIALIZATION_STAGE'):
        d.materialize(plan, root, tape)
    plan['materialization_stage'] = 'events'
    plan['inputs']['raw_parent'] = d.publish_json(root, 'PARTIAL.json', {
        'schema_version': d.SCHEMA + '_phase_complete', 'status': 'RUNNING', 'materialization_stage': 'raw'})
    out = tmp_path / 'events'; out.mkdir()
    with pytest.raises(ValueError, match='CLOSED_RAW_PHASE'):
        d.materialize(plan, out, tape)


def test_known_nohit_requires_full_path_and_uses_endpoint_availability(context):
    _, _, tape = context
    path = raw_fixture(tape.issue_ns[:1]); path['_cutoff_ns'] = d.CUTOFF_NS
    levels = np.full((5, 2, 4), 3., np.float64)
    known = np.ones(levels.shape, np.bool_)
    events = d.project_events(path, tape, levels, known)
    assert events['hit_known'][0, 0].all() and not events['hit'][0, 0].any()
    assert (events['censor_reason'][0, 0] == 2).all()
    assert (events['event_available_ns'][0, 0] == path['endpoint_ns'][0, 0]).all()
    assert (events['opposite_hit_order_code'][0, 0] == 0).all()
    assert not events['hit_known'][0, -1].any()  # Incomplete D1 is not a known negative.


def test_censored_event_never_reads_poisoned_at_cutoff_price(context):
    _, _, tape = context
    raw = raw_fixture(tape.issue_ns[:2]); cutoff = int(tape.issue_ns[3])
    path = d.project_raw(raw, np.arange(2, dtype=np.int64), cutoff_ns=cutoff, tape=tape,
                         clock=d._clock(tape, raw['issue_ns']))
    path['_cutoff_ns'] = cutoff
    tape.ohlc[3:, 1] = 1e9
    events = d.project_events(path, tape, np.full((5, 2, 4), 3., np.float64),
                              np.ones((5, 2, 4), np.bool_))
    assert not events['hit'][..., 0, :].any()
    assert not events['hit_known'][:, 1:, 0].any()
    assert (events['event_available_ns'][:, 1:, 0] == -1).all()
