"""Synthetic exact admission boundaries; no project payload or model construction."""
import copy
from pathlib import Path

import pytest

from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as e


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'; runs = tmp_path / 'runs'
    repo.mkdir(); runs.mkdir()
    monkeypatch.setattr(e, 'REPO', repo)
    monkeypatch.setattr(e, 'EVIDENCE', runs)
    scope = tmp_path / 'scope.json'; scope.write_text('{}')
    monkeypatch.setattr(e, 'DYNAMIC_SCOPE', {'path': str(scope), 'sha256': 'a'*64})
    # Existing joint-support arithmetic has separate qualified tests. These tests
    # isolate the new role/IO/environment admission surface.
    monkeypatch.setattr(e, 'joint_batch_support', lambda value: value)
    required = {e.WORKER, 'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py',
        'gx1/contracts/native_m5_direction_io_firewall_v1.py', 'scripts/gx1_capped_run.sh'}

    def make(role):
        keys = e.DYNAMIC_DATA_INPUTS if role == 'data' else e.DYNAMIC_INITIAL_INPUTS
        binary = {'target_arrays', 'failed_target_arrays', 'failed_state_tape'} if role == 'data' else {
            'feature_archive', 'target_arrays', 'dynamic_target_arrays'}
        inputs = {}
        for key in keys:
            path = tmp_path / (key + ('.npz' if key in binary else '.json'))
            path.write_bytes(b'not-a-payload-fixture')
            inputs[key] = {'path': str(path), 'sha256': 'b'*64}
        inputs['scope_authorization'] = copy.deepcopy(e.DYNAMIC_SCOPE)
        name = e.DYNAMIC_NAMES[role]
        plan = {'schema_version': e.DYNAMIC_SCHEMA, 'model_function': e.DYNAMIC_MODEL_FUNCTION,
            'kind': e.DYNAMIC_MODEL_FUNCTION, 'role': role, 'name': name, 'stage': name.lower(),
            'profile': e.DYNAMIC_MODEL_FUNCTION+'_'+role+'_v1',
            'output_root': str(runs/name), 'max_invocations': 1, 'inputs': inputs,
            'source_owners': {k: 'c'*64 for k in required}, 'source_owner_count': len(required),
            'operator': {'path': str(repo/e.WORKER), 'sha256': 'c'*64},
            'source_qualification': {'path': str(runs/'q.json'), 'sha256': 'd'*64},
            'execution': e.dynamic_execution_profile(role), 'limits': e.dynamic_role_limits(role),
            'output_names': e.dynamic_output_names(role), 'recipe': copy.deepcopy(e.RECIPE),
            'architecture': {'test_only': True}, 'metadata': {'batch_support': {'test_only': True}}}
        if role == 'initial':
            plan['metadata'].update(model_contract={'model_function': e.DYNAMIC_MODEL_FUNCTION,
                'contract_sha256': 'e'*64}, runtime={'test_runtime': 'same'})
        for k in ('training_authorized', 'scientific_fit_authorized',
                'bounded_optimizer_updates_authorized', 'TEST_authorized', 'run_authority',
                'M1_used', 'GC_used', 'TEST_read_allowed',
                'Entry_Exit_broker_orders_spending_promotion_authority'):
            plan[k] = False
        plan['physical_io'] = e.dynamic_physical_io(plan)
        path = runs/(name+'_PLAN.json'); path.write_text('{}')
        monkeypatch.setattr(e, 'read_plan', lambda p, digest: copy.deepcopy(plan))
        return path, plan

    return make


@pytest.mark.parametrize('role,opens', [('data', 7), ('initial', 15)])
def test_only_exact_fresh_data_initial_metadata_is_accepted(campaign, role, opens):
    path, p = campaign(role)
    facts = e.dynamic_launch_facts(path, 'a'*64)
    assert facts['role'] == role and p['physical_io']['total_payload_opens'] == opens
    assert not Path(p['output_root']).exists()
    assert p['limits']['optimizer_updates'] == 0


@pytest.mark.parametrize('corrupt', ['scope', 'input_role', 'operator', 'recipe',
                                   'role', 'limits_type', 'outputs', 'old_model'])
def test_misbound_or_expanded_plan_is_rejected(campaign, corrupt):
    path, p = campaign('initial')
    if corrupt == 'scope': p['inputs']['scope_authorization']['sha256'] = 'f'*64
    elif corrupt == 'input_role': p['inputs']['extra_future_mask'] = p['inputs']['native_manifest']
    elif corrupt == 'operator': p['operator']['sha256'] = 'f'*64
    elif corrupt == 'recipe': p['recipe']['passes'] = 2
    elif corrupt == 'role': p['role'] = 'scientific'
    elif corrupt == 'limits_type': p['limits']['optimizer_updates'] = False
    elif corrupt == 'outputs': p['output_names'].append('unbound.pt')
    else: p['metadata']['model_contract']['model_function'] = 'native_m5_joint_state_path'
    with pytest.raises(ValueError):
        e.dynamic_launch_facts(path, 'a'*64)


@pytest.mark.parametrize('flag', ['training_authorized', 'bounded_optimizer_updates_authorized',
                                'scientific_fit_authorized', 'TEST_authorized'])
def test_no_update_or_test_authority_can_hide_in_zero_update_plan(campaign, flag):
    path, p = campaign('data'); p[flag] = True
    with pytest.raises(ValueError): e.dynamic_launch_facts(path, 'a'*64)


def test_consumed_root_and_collapsed_binary_lineage_are_rejected(campaign):
    path, p = campaign('data')
    p['inputs']['failed_target_arrays'] = p['inputs']['target_arrays']
    with pytest.raises(ValueError): e.dynamic_launch_facts(path, 'a'*64)
    path, p = campaign('data'); Path(p['output_root']).mkdir()
    with pytest.raises(ValueError): e.dynamic_launch_facts(path, 'a'*64)


def _bound(path, p, preflight=True):
    return {'plan': {'path': str(path), 'sha256': 'a'*64}, 'plan_value': copy.deepcopy(p),
        'preflight': preflight, 'output_root': p['output_root'],
        'policy': {'path': '/tmp/policy.json', 'sha256': 'f'*64},
        'documents': {}, 'payload_guard': {'physical_payload_opens': {}},
        'live_runtime': copy.deepcopy(p['metadata'].get('runtime', {}))}


def test_cpu_preflight_requires_exact_caps_and_never_grants_training(campaign, monkeypatch):
    path, p = campaign('data'); b = _bound(path, p)
    monkeypatch.setattr(e.guards, 'require_capped_cpu_audit_execution', lambda: {'scope': 'synthetic'})
    monkeypatch.setattr(e.guards, 'require_capped_lock_ancestry', lambda: {'lock': 'synthetic'})
    monkeypatch.setattr(e, 'require_first_side_data_kernel', lambda proof: proof)
    env = {e.PREFIX: 'true', e.PREFIX+'_ROLE': 'data', e.PREFIX+'_PLAN_JSON': str(path),
        e.PREFIX+'_PLAN_SHA256': 'a'*64, 'GX1_CAPPED_CLASS': 'audit',
        'GX1_TRAINER_EXECUTION_MODE': 'canonical', 'GX1_TRAINER_MAX_WALL_SECONDS': '600',
        'GX1_TRAINER_MODEL_MAX_WALL_SECONDS': '570'}
    args = [str(e.REPO/e.WORKER), '--plan-json', str(path), '--plan-sha256', 'a'*64, '--preflight']
    kwargs = dict(bound_metadata=b, environ=env, argv=args,
        executable=e.REPO/'.venv/bin/python', cwd=e.REPO)
    proof = e.require_dynamic_execution(path, 'a'*64, 'data', **kwargs)
    assert proof['preflight'] and not proof['training_authority_granted']
    assert not Path(p['output_root']).exists()
    env['GX1_CAPPED_CLASS'] = 'trainer'
    with pytest.raises(ValueError): e.require_dynamic_execution(path, 'a'*64, 'data', **kwargs)


def test_guarded_initial_requires_signed_actual_200W_and_zero_preclaim_payload(campaign):
    path, p = campaign('initial'); b = _bound(path, p)
    env = e.environment_binding(path, 'a'*64, 'initial', p['execution'])
    args = [str(e.REPO/e.WORKER), '--plan-json', str(path), '--plan-sha256', 'a'*64, '--preflight']
    kwargs = dict(bound_metadata=b, environ=env, argv=args, executable=e.REPO/'.venv/bin/python',
        cwd=e.REPO, trainer_check=lambda: {'guard': 'synthetic'},
        power_check=lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 200})
    proof = e.require_dynamic_execution(path, 'a'*64, 'initial', **kwargs)
    assert not proof['initial_baseline_authority_granted'] and not proof['training_authority_granted']
    kwargs['power_check'] = lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 250}
    with pytest.raises(ValueError): e.require_dynamic_execution(path, 'a'*64, 'initial', **kwargs)
    kwargs['power_check'] = lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 200}
    b['payload_guard']['physical_payload_opens'] = {'/tmp/forbidden.npz': 1}
    with pytest.raises(ValueError): e.require_dynamic_execution(path, 'a'*64, 'initial', **kwargs)


def test_recovery_never_rebuilds_or_republishes_genuine_targets(campaign):
    path, p = campaign('data')
    assert e.dynamic_launch_facts(path, 'a'*64)['name'].endswith('_002')
    for key in ('raw_archive_decodes', 'raw_arrays_decoded', 'state_tape_builds',
                'dynamic_projection_calls', 'target_archive_writes',
                'target_archive_readbacks', 'target_prepublication_validations',
                'target_arrays_readback', 'output_payload_SHA_checks'):
        assert p['limits'][key] == 0
    assert p['limits']['failed_target_archive_decodes'] == 1
    assert p['limits']['failed_target_arrays_decoded'] == 25
    assert len(p['inputs']) == 16
    assert all(n.endswith('.json') for n in p['output_names'])
    assert set(p['physical_io']['per_path_open_counts']) == {
        p['inputs'][k]['path'] for k in ('target_arrays', 'failed_target_arrays', 'failed_state_tape')}
    p['name'] = e.DYNAMIC_FAILED_DATA_NAME
    with pytest.raises(ValueError):
        e.dynamic_launch_facts(e.EVIDENCE/(e.DYNAMIC_FAILED_DATA_NAME+'_PLAN.json'), 'a'*64)
