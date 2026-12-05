"""Metadata and tiny synthetic NPZ only; no provider, real payload or model."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gx1.audit import native_m5_low_adverse_data_v1 as owner
import importlib.util
_fixture_spec = importlib.util.spec_from_file_location('_m5_target_test_fixtures',
    Path(__file__).with_name('test_native_m5_low_adverse_targets_v1.py'))
_fixture_module = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(_fixture_module)
_case, _unknown = _fixture_module._case, _fixture_module._unknown


def reference(path):
    return {'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def save_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False)); return reference(path)


def tiny_plan(tmp_path):
    inputs = {}; certs = {}; schema = None
    for pop in ('fit', 'score'):
        def unknown(a):
            _unknown(a, 0, [0]); _unknown(a, 1, slice(1, 7))
        arrays, cert, schema = _case(5, role=pop.upper(), mutate=unknown)
        path = tmp_path / (pop + '_source.npz'); np.savez_compressed(path, **arrays)
        cert['arrays'] = reference(path)
        certs[pop] = cert; inputs[pop + '_path_arrays'] = cert['arrays']
    schema_ref = save_json(tmp_path / 'schema.json', schema)
    for pop in ('fit', 'score'):
        certs[pop]['model_schema'] = schema_ref
        inputs[pop + '_path_certificate'] = save_json(tmp_path / (pop + '_certificate.json'), certs[pop])
    task = owner.targets.fit_task_contract(source_certificate=certs['fit'], source_certificate_ref=inputs['fit_path_certificate'],
        source_schema=schema, source_schema_ref=schema_ref, design_ref=owner.DESIGN,
        fit_cutoff_ns=certs['fit']['upper_ns'], expected_known_counts=[4] * 7, batch_rows=96)
    metadata = {'FIT': {'rows': 5}, 'SCORE': {'rows': 5, 'expected_known_counts': [4] * 7}, 'native_state_headers': {}}
    for pop in ('fit', 'score'):
        issue = np.arange(5, dtype=np.int64) * owner.targets.TICK_NS + certs[pop]['lower_ns']
        state = {'issue_ns': issue, 'source_rows': np.arange(5, dtype=np.int64) + 1000,
                 'target_start_ns': np.repeat(issue[:, None], 5, axis=1),
                 'validity_ns': np.repeat((issue + owner.targets.TICK_NS)[:, None], 5, axis=1)}
        state.update({k: np.zeros((5, 5), bool) for k in ('mature', 'activity_known', 'activity', 'side_known', 'side_up')})
        state['mature'][:] = True; state['activity_known'][:] = True
        state['activity'][0, 0] = state['side_known'][0, 0] = state['side_up'][0, 0] = True
        state['validity_ns'][2, 0] += owner.targets.TICK_NS
        # Full original inventory may contain unconsumed fields; do not decode them.
        state['unconsumed_state_fact'] = np.ones((5, 5), bool)
        path = tmp_path / (pop + '_state.npz'); np.savez_compressed(path, **state)
        inputs[pop + '_state_arrays'] = reference(path)
        metadata['native_state_headers'][pop] = owner.targets._headers(state)
    inputs['source_schema'] = schema_ref
    counts = dict.fromkeys(('model_constructions', 'NN_forwards', 'optimizer_constructions', 'optimizer_updates',
        'backward_calls', 'normalization_fits', 'provider_packet_gathers', 'raw_feature_materializations',
        'classifier_fits', 'prior_fits', 'SCORE_target_statistics_fits', 'TEST_rows'), 0)
    counts.update(input_npz_decodes=4, source_arrays_decoded=28, PATH_arrays_decoded=10, STATE_arrays_decoded=18,
        target_projections=2, state_exact_window_joins=2, target_statistics_fits=1, FIT_rows=5, SCORE_rows=5,
        output_npz_prepublication_validations=2, output_npz_writes=2, output_npz_readbacks=2)
    return {'kind': 'native_m5_low_adverse_data', 'inputs': inputs, 'task_contract': task, 'metadata': metadata, 'limits': counts}


def test_tiny_materialization_preserves_own_masks_unknown_nan_and_full_axes(tmp_path):
    plan = tiny_plan(tmp_path); root = tmp_path / 'output'; root.mkdir()
    result = owner.materialize(plan, {'path': '/synthetic/plan.json', 'sha256': 'a' * 64}, root)
    assert result['complete'] and result['counts'] == plan['limits']
    assert result['target_statistics_fits'] == 1 and result['SCORE_target_statistics_fits'] == 0
    task = owner.base.read(result['task_contract']); cert = owner.base.read(result['FIT_target_certificate'])
    stats = owner.base.read(result['FIT_statistics'])
    owner.targets.require_model_data(task, cert, stats)
    for pop in ('fit', 'score'):
        with np.load(result[pop + '_arrays']['path'], allow_pickle=False) as a:
            assert set(a.files) == set(owner.targets.TARGET_KEYS) and a['target_atr'].dtype == np.float64
            assert a['target_mask'].shape == (5, 7)
            assert a['target_mask'][0, 0] == False and a['target_mask'][0, 1] == True
            assert a['target_mask'][1, 0] == True and a['target_mask'][1, 1] == False
            assert np.isnan(a['target_atr'][~a['target_mask']]).all()
            assert (a['target_available_ns'][~a['target_mask']] == -1).all()
    join = owner.base.read(result['exact_state_window_join'])
    assert join['training_filter'] is False
    assert join['populations']['fit']['rows'] == 5 and join['populations']['fit']['counts']['exact_window'] == 4
    assert stats['known_counts'] == [4] * 7 and stats['SCORE_statistics'] is False


@pytest.mark.parametrize('change', ['inventory', 'header', 'file_sha', 'state_axis'])
def test_source_and_join_mismatches_are_not_silently_repaired(tmp_path, change):
    plan = tiny_plan(tmp_path); root = tmp_path / 'output'; root.mkdir()
    if change == 'inventory': plan['metadata']['native_state_headers']['fit'].pop('unconsumed_state_fact')
    elif change == 'header': plan['metadata']['native_state_headers']['fit']['mature']['sha256'] = '0' * 64
    elif change == 'file_sha': plan['inputs']['fit_path_arrays']['sha256'] = '0' * 64
    else:
        ref = plan['inputs']['fit_state_arrays']
        with np.load(ref['path'], allow_pickle=False) as a: values = {k: a[k] for k in a.files}
        values['source_rows'] += 1; np.savez_compressed(ref['path'], **values)
        plan['inputs']['fit_state_arrays'] = reference(ref['path'])
        plan['metadata']['native_state_headers']['fit'] = owner.targets._headers(values)
    with pytest.raises((ValueError, RuntimeError)): owner.materialize(plan, {}, root)


def gate_case(monkeypatch, admitted=False):
    binding = {'path': '/synthetic/PLAN.json', 'sha256': 'a' * 64}
    sq = {'path': '/synthetic/Q.json', 'sha256': 'b' * 64}
    owners = {owner.SELF: 'c' * 64, owner.SELF_TEST: 'd' * 64, owner.TARGET_OWNER: 'e' * 64}
    auth = {'path': '/synthetic/AUTH.json', 'sha256': 'f' * 64}
    design = {'scope_authorization': auth}
    plan = {'stage': 'm5_low_adverse_data_20261205_001', 'inputs': {'design': owner.DESIGN}, 'source_owners': owners}
    source_receipt = {'path': '/synthetic/SOURCE_RECEIPT.json', 'sha256': '1' * 64}
    source_manifest = {'path': '/synthetic/SOURCE_MANIFEST.json', 'sha256': '2' * 64}
    gate = {'status': 'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED', 'execution_authorized': admitted,
            'target_statistics_authorized': admitted, 'training_authorized': False, 'relaunch_authorized': False,
            'TEST_authorized': False, 'plan': binding, 'max_invocations': 1, 'claimed_invocations': 0,
            'completed_invocations': 0, 'remaining_invocations': int(admitted), 'source_qualification': sq,
            'SOURCE_backup_verified': True, 'SOURCE_backup': {'receipt': source_receipt, 'manifest': source_manifest}}
    scope = {'source_data_preparation_authorized': True, 'test_training_authorized_after_qualification': True,
             'training_authorized': False, 'TEST_authorized': False, 'candidate_count_maximum': 1, 'scope_authorization': auth,
             'jobs': {'data': {'stage': plan['stage'], 'plan': binding}}, 'source_qualification': {owner.SCHEMA: sq}}
    policy = {k: False for k in owner.base.CLOSED_FLAGS}
    policy.update({plan['stage']: gate, 'current_work': {owner.WORK: {'active_stage': plan['stage'], 'active_plan': binding,
                                                                 'next_M5_primary_protocol': scope}}})
    files = [binding, sq, owner.DESIGN] + [{'path': str(owner.base.REPO / k), 'sha256': v} for k, v in owners.items()]
    docs = {owner.DESIGN['path']: design, sq['path']: {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS', 'source_owner_scopes': {owner.SCHEMA: owners}},
            source_receipt['path']: {'label': 'SOURCE', 'plan': binding, 'manifest_sha256': source_manifest['sha256'],
                'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)},
            source_manifest['path']: {'plan': binding, 'files': files}}
    monkeypatch.setattr(owner.base, 'read', lambda r: docs[r['path']])
    return policy, plan, binding, docs


@pytest.mark.parametrize('admitted', [False, True])
def test_exact_data_gate_source_scope_and_physical_members(monkeypatch, admitted):
    policy, plan, binding, _ = gate_case(monkeypatch, admitted)
    owner.validate_gate(policy, plan, binding, admitted=admitted)


@pytest.mark.parametrize('change', ['global', 'scope', 'job', 'scope_q', 'counter_bool', 'training', 'stats', 'source_q', 'physical', 'member'])
def test_invalid_admission_or_source_scope_fails_closed(monkeypatch, change):
    policy, plan, binding, docs = gate_case(monkeypatch, True)
    gate = policy[plan['stage']]; scope = policy['current_work'][owner.WORK]['next_M5_primary_protocol']
    if change == 'global': policy[owner.base.CLOSED_FLAGS[0]] = True
    elif change == 'scope': scope['source_data_preparation_authorized'] = False
    elif change == 'job': scope['jobs']['data']['plan'] = {}
    elif change == 'scope_q': scope['source_qualification'][owner.SCHEMA] = {}
    elif change == 'counter_bool': gate['max_invocations'] = True
    elif change == 'training': gate['training_authorized'] = True
    elif change == 'stats': gate['target_statistics_authorized'] = False
    elif change == 'source_q': docs[gate['source_qualification']['path']]['source_owner_scopes'] = {}
    elif change == 'physical': docs[gate['SOURCE_backup']['receipt']['path']]['independent_member_readback'] = False
    elif change == 'member': docs[gate['SOURCE_backup']['manifest']['path']]['files'].pop()
    with pytest.raises(RuntimeError): owner.validate_gate(policy, plan, binding, admitted=True)


def test_parent_job_without_stage_is_resolved_through_claim_plan(monkeypatch):
    ref = lambda n: {'path': '/synthetic/' + n + '.json', 'sha256': 'a' * 64}
    refs = {k: ref(k) for k in ('plan', 'claim', 'result', 'terminal', 'sr', 'sm', 'fr', 'fm')}
    gate = {k: refs[k] for k in ('plan', 'claim', 'result', 'terminal')}
    gate.update(SOURCE_backup_verified=True, SOURCE_backup={'receipt': refs['sr'], 'manifest': refs['sm']},
                FINAL_backup={'receipt': refs['fr'], 'manifest': refs['fm']})
    docs = {r['path']: {} for r in refs.values()}
    docs[refs['claim']['path']] = {'plan': refs['plan']}; docs[refs['plan']['path']] = {'stage': 'old_stage'}
    docs[refs['sr']['path']] = {'label': 'SOURCE', 'plan': refs['plan'], 'manifest_sha256': refs['sm']['sha256'],
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': 1}
    docs[refs['sm']['path']] = {'plan': refs['plan'], 'files': [{**refs['plan'], 'bytes': 123}]}
    job = {k: refs[k] for k in ('claim', 'result', 'terminal')}; job['status'] = 'CLOSED_CONSUMED_COMPLETE'
    policy = {'current_work': {'twelve_point_research': {'jobs': {'EVENTS_001': job}}}, 'old_stage': gate}
    monkeypatch.setattr(owner.base, 'read', lambda r: docs[r['path']])
    inputs, parent, _ = owner._parent(policy, 'EVENTS_001', 'events')
    assert inputs['events_plan'] == refs['plan'] and parent['plan'] == 'events_plan'
    assert 'stage' not in job


def test_build_plan_is_metadata_only_and_binds_exact_four_archives(monkeypatch, tmp_path):
    owners = {k: 'a' * 64 for k in owner.REQUIRED_SOURCE_OWNERS}
    refs = {k: {'path': str(tmp_path/(k+'.npz')), 'sha256': 'b'*64} for k in owner.PAYLOADS}
    refs.update({k: {'path': '/synthetic/' + k + '.json', 'sha256': 'c'*64}
                 for k in ('native_normalization', 'native_input_binding_ref')})
    manifest = {p: {'array_headers': {}} for p in ('fit', 'score')}
    adopted = {'FIT': {'rows': 70579}, 'SCORE': {'rows': 70881}}
    task = {'batch_rows': 96, 'rows': 70579}
    def facts(*_):
        import torch
        with pytest.raises(RuntimeError): np.load('/forbidden.npy')
        with pytest.raises(RuntimeError): torch.nn.Module()
        return refs, {}, {}, {'manifest_value': manifest}, task, adopted
    monkeypatch.setattr(owner, '_facts', facts)
    monkeypatch.setattr(owner.old, 'payload_stat', lambda _: {'synthetic': True})
    monkeypatch.setattr(owner.base, 'git', lambda *_: 'a' * 40)
    plan = owner.build_plan(name='M5_LOW_ADVERSE_DATA_20261205_001', source_owners=owners, design=owner.DESIGN)
    assert plan['limits']['input_npz_decodes'] == 4 and plan['limits']['source_arrays_decoded'] == 28
    assert plan['limits']['target_statistics_fits'] == 1 and plan['limits']['SCORE_target_statistics_fits'] == 0
    assert plan['execution'] == owner.EXECUTION and plan['training_authorized'] is False
    assert plan['profile'] == 'native_m5_low_adverse_data_v1'
    assert plan['metadata']['target_masks_are_own_coordinate_masks'] is True


def test_preflight_returns_before_claim_or_materialization(monkeypatch):
    from gx1.contracts import gx1_capped_execution_v1 as caps
    monkeypatch.setattr(caps, 'require_capped_cpu_research_producer_execution', lambda: {'synthetic': True})
    monkeypatch.setattr(owner, 'inspect', lambda *a, **k: ({}, {'path': '/synthetic/plan.json'}, {}, {}))
    def forbidden(*_, **__): raise AssertionError('preflight numerical or publication work')
    monkeypatch.setattr(owner, 'materialize', forbidden); monkeypatch.setattr(owner.base, 'publish_json', forbidden)
    result = owner.run('/synthetic/plan.json', 'a' * 64, preflight=True)
    assert result['status'] == 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL'


@pytest.mark.parametrize('change', ['preflight', 'duplicate', 'order'])
def test_main_cli_is_canonical_and_never_adds_work(monkeypatch, capsys, change):
    args = ['worker', '--plan-json', '/synthetic/PLAN.json', '--plan-sha256', 'a'*64]
    if change == 'preflight': args += ['--preflight']
    elif change == 'duplicate': args += ['--plan-sha256', 'a'*64]
    elif change == 'order': args = ['worker', '--plan-sha256', 'a'*64, '--plan-json', '/synthetic/PLAN.json']
    monkeypatch.setattr(owner.sys, 'argv', args)
    calls = []
    monkeypatch.setattr(owner, 'run', lambda *a, **k: calls.append((a, k)) or {'status': 'SYNTHETIC_PREFLIGHT'})
    if change == 'preflight':
        owner.main(); assert len(calls) == 1 and calls[0][1] == {'preflight': True}
        assert json.loads(capsys.readouterr().out)['status'] == 'SYNTHETIC_PREFLIGHT'
    else:
        with pytest.raises(RuntimeError, match='EXACT_CLI'): owner.main()
        assert calls == []
