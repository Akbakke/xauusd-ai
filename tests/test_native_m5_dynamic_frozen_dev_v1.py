"""Focused dynamic70 frozen June source tests; synthetic arrays only."""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import pytest
from gx1.contracts import native_m5_first_hit_opportunity_frozen_eval_v1 as contract
from gx1.audit import native_m5_first_hit_opportunity_frozen_eval_v1 as worker

KEYS = ('activity_logits', 'certifiability_logits', 'side_logits',
    'joint_path_mean_atr', 'joint_path_prediction_valid',
    'dynamic_activity_logits', 'dynamic_quiet_direction_logits',
    'dynamic_active_direction_logits', 'first_turn_logits')


def _initial():
    issue = np.arange(4, dtype=np.int64)*300_000_000_000+1_704_067_200_000_000_000
    rows = np.arange(4, dtype=np.int64)+71
    task = {'rows': 4, 'lower_ns': int(issue[0]), 'fit_cutoff_ns': contract.TRAIN_UPPER_NS,
        'issue_ns_sha256': worker.digest(issue), 'source_rows_sha256': worker.digest(rows)}
    stats = {'state_factory_logits_float32': {k: [float(i+j) for j in range(5)] for i, k in enumerate(('A', 'C', 'S'))},
        'factory_decoded_mean_atr_float32': np.arange(35, dtype=np.float32).reshape(5, 7).tolist()}
    ds = {'factory_logits_float32': {k: [float(i+j+.25) for j in range(5)] for i, k in enumerate(KEYS[5:])}}
    arrays = {'issue_ns': issue, 'source_rows': rows}
    for key, name in zip(KEYS[:3], ('A', 'C', 'S')):
        arrays[key] = np.broadcast_to(np.asarray(stats['state_factory_logits_float32'][name], np.float32), (4, 5)).copy()
    arrays['joint_path_mean_atr'] = np.broadcast_to(np.asarray(stats['factory_decoded_mean_atr_float32'], np.float32), (4, 5, 7)).copy()
    arrays['joint_path_prediction_valid'] = np.ones((4, 5, 7), bool)
    for key in KEYS[5:]:
        arrays[key] = np.broadcast_to(np.asarray(ds['factory_logits_float32'][key], np.float32), (4, 5)).copy()
    return arrays, {'task': task, 'dynamic_task': copy.deepcopy(task), 'statistics': stats, 'dynamic_statistics': ds, 'rows': 7}


def test_measured_INITIAL_values_are_broadcast_exactly():
    arrays, kwargs = _initial()
    measured, proof = worker.dynamic_dev_initial_reference(arrays, **kwargs)
    assert set(measured) == set(KEYS)
    for key, a in measured.items():
        assert np.array_equal(a, np.broadcast_to(arrays[key][0], a.shape))
        assert not a.flags.writeable
        assert a.dtype == arrays[key].dtype
    assert proof['all_original_TRAIN_rows_and_constants_verified'] is True
    assert proof['CPU_reconstruction_used_as_REFERENCE'] is False
    assert proof['trained_model_used_as_REFERENCE'] is False


@pytest.mark.parametrize('key', KEYS)
def test_nonconstant_trained_prediction_cannot_be_INITIAL(key):
    arrays, kwargs = _initial()
    if key == 'joint_path_prediction_valid':
        arrays[key][-1, 4, 6] = False
    else:
        arrays[key].reshape(4, -1)[-1, -1] += np.float32(.125)
    with pytest.raises(RuntimeError, match='ACTUAL_F32_CONSTANT'):
        worker.dynamic_dev_initial_reference(arrays, **kwargs)


@pytest.mark.parametrize('key', ('issue_ns', 'source_rows'))
def test_original_full_TRAIN_axes_are_authenticated(key):
    arrays, kwargs = _initial()
    arrays[key][-1] += 1
    with pytest.raises(RuntimeError, match='INITIAL_TRAIN_AXIS'):
        worker.dynamic_dev_initial_reference(arrays, **kwargs)


def test_F64_reconstruction_is_not_actual_INITIAL_F32():
    arrays, kwargs = _initial(); arrays['first_turn_logits'] = arrays['first_turn_logits'].astype(np.float64)
    with pytest.raises(RuntimeError, match='ACTUAL_F32_CONSTANT'):
        worker.dynamic_dev_initial_reference(arrays, **kwargs)


def _raw():
    issue = np.asarray([contract.LOWER_NS, contract.LOWER_NS+300_000_000_000], np.int64)
    rows = np.asarray([17, 18], np.int64); shape = (2, 5)
    state = {'issue_ns': issue, **{k: np.zeros(shape, np.int64 if k in ('target_start_ns', 'validity_ns') else bool)
        for k in contract.DYNAMIC_DEV_STATE_KEYS if k != 'issue_ns'}}
    raw = {'issue_ns': issue, 'source_row': rows, 'horizon_minutes': np.asarray([5, 15, 60, 240, 1440], np.int64)}
    raw['endpoint_ns'] = issue[:, None]+raw['horizon_minutes'][None]*60_000_000_000
    raw.update({k: np.ones(shape, bool) for k in ('terminal_observed', 'path_observed', 'scale_known')})
    raw['terminal_move_atr'] = np.arange(10, dtype=np.float64).reshape(shape)
    for i, key in enumerate(('mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr')):
        raw[key] = (100*(i+1)+np.arange(20, dtype=np.float64)).reshape(2, 5, 2)
    return state, raw, issue, rows


def test_old35_geometry_preserves_every_coordinate_and_UNKNOWN():
    state, raw, issue, rows = _raw(); raw['path_observed'][1, 3] = False
    projected = worker.dynamic_dev_legacy_projection(state, raw, issue, rows)
    expected = [raw['terminal_move_atr'][0, 2]]
    expected.extend(raw[k][0, 2, side] for side in range(2)
        for k in ('mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr'))
    assert projected['target_atr'].shape == projected['target_mask'].shape == (2, 5, 7)
    assert np.array_equal(projected['target_atr'][0, 2], expected)
    assert projected['target_mask'][1, 3, 0]
    assert not projected['target_mask'][1, 3, 1:].any()
    assert np.isnan(projected['target_atr'][1, 3, 1:]).all()
    assert np.all(projected['target_available_ns'][1, 3, 1:] == -1)
    assert set(projected['state_truth']) == set(contract.DYNAMIC_DEV_STATE_KEYS)
    assert 'provider_hlc_observed' not in projected['state_truth']


def test_raw35_equal_cutoff_never_matures():
    state, raw, issue, rows = _raw(); raw['endpoint_ns'][0, 0] = contract.UPPER_NS
    # Keep the exact issue+horizon identity so this tests maturity separately.
    issue[0] = contract.UPPER_NS-300_000_000_000
    raw['endpoint_ns'][0] = issue[0]+raw['horizon_minutes']*60_000_000_000
    with pytest.raises(RuntimeError, match='STRICT_MATURITY'):
        worker.dynamic_dev_legacy_projection(state, raw, issue, rows)


def _plan(monkeypatch, tmp_path):
    monkeypatch.setattr(contract, 'EVIDENCE', tmp_path)
    inputs = {k: {'path': str(tmp_path/(k+'.json')), 'sha256': '0'*64} for k in contract.DYNAMIC_DEV_INPUTS}
    for key in ('feature_archive', 'raw_tape', 'initial_prediction'):
        inputs[key]['path'] = str(tmp_path/(key+'.npz'))
    inputs['initial_plan']['path'] = str(tmp_path/(contract.DYNAMIC_DEV_INITIAL_NAME+'_PLAN.json'))
    inputs['parent_scientific_plan']['path'] = str(tmp_path/(contract.DYNAMIC_DEV_SCI_NAME+'_PLAN.json'))
    inputs['checkpoint']['path'] = str(tmp_path/contract.DYNAMIC_DEV_SCI_NAME/'FINAL003694.pt')
    inputs['initial_prediction']['path'] = str(tmp_path/contract.DYNAMIC_DEV_INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
    inputs['scope_authorization'] = copy.deepcopy(contract.DYNAMIC_DEV_SCOPE)
    inputs['data_result'] = copy.deepcopy(contract.DYNAMIC_DEV_DATA_RESULT)
    plan = {'name': contract.DYNAMIC_DEV_NAME, 'stage': contract.DYNAMIC_DEV_NAME.lower(),
        'schema_version': contract.DYNAMIC_DEV_SCHEMA, 'kind': contract.DYNAMIC_DEV_KIND,
        'model_function': contract.DYNAMIC_DEV_MODEL, 'role': contract.DYNAMIC_DEV_ROLE,
        'profile': contract.DYNAMIC_DEV_PROFILE, 'output_root': str(tmp_path/contract.DYNAMIC_DEV_NAME),
        'max_invocations': 1, 'inputs': inputs, 'source_owners': {contract.WORKER: '0'*64},
        'source_owner_count': 1, 'operator': {'path': str(contract.REPO/contract.WORKER), 'sha256': '0'*64},
        'source_qualification': {'path': str(tmp_path/'qualification.json'), 'sha256': '0'*64},
        'metadata': {'rows': 6024, 'batch_geometry': contract.dynamic_dev_batch_geometry(),
            'lower_ns': contract.LOWER_NS, 'upper_ns': contract.UPPER_NS, 'observation_cutoff_ns': contract.UPPER_NS,
            'model_contract': {'contract_sha256': contract.DYNAMIC_DEV_MODEL_SHA}, 'runtime': {}},
        'execution': contract.execution_profile('frozen'), 'limits': contract.dynamic_dev_role_limits(),
        'output_names': sorted(contract.DYNAMIC_DEV_OUTPUTS), 'recipe': contract.old_execution.RECIPE}
    for key in ('training_authorized', 'scientific_fit_authorized', 'bounded_optimizer_updates_authorized',
        'TEST_authorized', 'run_authority', 'M1_used', 'GC_used', 'TEST_read_allowed',
        'Entry_Exit_broker_orders_spending_promotion_authority'): plan[key] = False
    plan['physical_io'] = contract.dynamic_dev_physical_io(plan)
    monkeypatch.setattr(contract, 'read_plan', lambda *_: plan)
    return plan, tmp_path/(contract.DYNAMIC_DEV_NAME+'_PLAN.json')


def test_exact_new_one_use_envelope_and_physical_counts(monkeypatch, tmp_path):
    plan, path = _plan(monkeypatch, tmp_path)
    assert contract.dynamic_dev_launch_facts(path, '0'*64)['role'] == 'frozen_dev'
    assert contract.dynamic_dev_batch_geometry() == {'rows': 6024, 'batch_rows': 96, 'batches': 63, 'tail_rows': 72}
    assert plan['physical_io']['total_payload_opens'] == 20
    assert len(plan['physical_io']['per_path_open_counts']) == 6
    assert all(plan['limits'][key] == 0 for key in contract.ZERO_WORK)
    assert plan['limits']['raw_arrays_decoded'] == 64


@pytest.mark.parametrize('alter', ('role', 'rows', 'updates', 'INITIAL', 'consumed_INITIAL002', 'scope', 'used_root'))
def test_no_relaxed_role_axis_updates_or_reference_paths(monkeypatch, tmp_path, alter):
    plan, path = _plan(monkeypatch, tmp_path)
    if alter == 'role': plan['role'] = 'frozen'
    elif alter == 'rows': plan['metadata']['rows'] = 6023
    elif alter == 'updates': plan['limits']['optimizer_updates'] = 1
    elif alter == 'INITIAL': plan['inputs']['initial_prediction']['path'] = str(tmp_path/'fake.npz')
    elif alter == 'consumed_INITIAL002': plan['inputs']['initial_prediction']['path'] = str(tmp_path/'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_002'/'INITIAL_PREDICTIONS.npz')
    elif alter == 'scope': plan['inputs']['scope_authorization']['sha256'] = '1'*64
    else: Path(plan['output_root']).mkdir()
    with pytest.raises(ValueError): contract.dynamic_dev_launch_facts(path, '0'*64)


def test_old_consumed_routes_delegate_without_dynamic_alias(monkeypatch):
    monkeypatch.setattr(worker, '_dynamic_dev_legacy_run', lambda p, s, **k: ('legacy', p, k))
    old = Path('/evidence/'+contract.FIRST_SIDE_NAME+'_PLAN.json')
    assert worker.run(old, '0'*64, preflight=True) == ('legacy', old, {'preflight': True})
    monkeypatch.setattr(contract, '_dynamic_dev_legacy_launch_facts', lambda *_: 'legacy_contract')
    assert contract.launch_facts(old, '0'*64) == 'legacy_contract'


def test_new_dispatch_does_not_call_legacy_worker(monkeypatch):
    monkeypatch.setattr(worker, 'dynamic_dev_run', lambda *_a, **_k: 'new70')
    assert worker.run(Path(contract.DYNAMIC_DEV_NAME+'_PLAN.json'), '0'*64) == 'new70'


def _restore_fixture(monkeypatch):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32))
            self.register_buffer('dynamic_prior_fitted', torch.tensor([[True, False]], dtype=torch.bool))
            self.copies = 0
        def trainable_named_parameters(self): return list(self.named_parameters())
        def load_state_dict(self, value, **kw):
            self.copies += 1
            return super().load_state_dict(value, **kw)
    model = Model(); schedule = {'logical_batches': 3694, 'batches_per_pass': 3694, 'batch_rows': 96, 'tail_rows': 22, 'update_flags': [True]*3694}
    trajectory = {'schedule': schedule, 'optimizer_parameter_names': ['weight'], 'runtime_compatibility': {'SCI': True}}
    monkeypatch.setattr(study, '_dynamic_training_trajectory', lambda p, names: trajectory if names == ['weight'] else None)
    monkeypatch.setattr(study, '_outside', lambda m: {'constant': True})
    monkeypatch.setattr(core, 'training_rng', lambda: {'torch_CPU': torch.get_rng_state()})
    current_runtime = {'DEV': 'exact_plan_runtime'}; observed = []
    monkeypatch.setattr(train, 'runtime_compatible', lambda original, current: observed.append((original, current)))
    initial = {'path': '/INITIAL/RESULT.json', 'sha256': '1'*64}
    parent = {'path': '/SCI_PLAN.json', 'sha256': '2'*64}
    plan = {'inputs': {'parent_scientific_plan': parent, 'initial_result': initial,
        'checkpoint': {'path': '/SCI/FINAL003694.pt', 'sha256': '3'*64}}, 'metadata': {'runtime': current_runtime}}
    steps = [{'logical_index': i, 'canonical_batch': i, 'rows': 22 if i == 3693 else 96,
        'optimizer_update_applied': True} for i in range(3694)]
    checkpoint = {'schema_version': 'gx1_native_future_state_training_checkpoint_v1', 'trajectory': trajectory,
        'producer': {'original_plan': parent}, 'position': train.position(schedule, 3694),
        'model_state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        'optimizer_state': {'opaque': [7]}, 'scheduler_state': None, 'rng_state': {'opaque_checkpoint_rng': 13},
        'training': True, 'optimizer_parameter_names': ['weight'], 'steps': steps, 'scores': {'INITIAL': initial}}
    checkpoint['model_state']['weight'].fill_(5.)
    receipt = {'proof': train.checkpoint_proof(checkpoint), 'outside': {'constant': True}}
    docs = {'parent_scientific_plan': {}, 'parent_scientific_result': {'trajectory': trajectory, 'steps': steps},
        'checkpoint_receipt': receipt}
    return model, checkpoint, plan, docs, observed, current_runtime, train


def test_full10_authenticated_model_only_copy_uses_DEV_plan_runtime(monkeypatch):
    import torch
    model, checkpoint, plan, docs, observed, current, train = _restore_fixture(monkeypatch)
    before = torch.get_rng_state().clone(); proof = train.checkpoint_proof(checkpoint)
    report = worker._dynamic_dev_restore(model, checkpoint, plan, docs)
    assert model.copies == 1 and model.weight.item() == 5.
    assert observed == [({'SCI': True}, current)]
    assert torch.equal(before, torch.get_rng_state()) and train.checkpoint_proof(checkpoint) == proof
    assert report['optimizer_constructed_or_restored'] is False
    assert report['checkpoint_RNG_restored'] is False


@pytest.mark.parametrize('key', sorted(worker.FULL10))
def test_any_full10_corruption_is_rejected_before_parameter_copy(monkeypatch, key):
    model, checkpoint, plan, docs, *_ = _restore_fixture(monkeypatch)
    checkpoint[key] = 'corrupt'
    with pytest.raises(RuntimeError):
        worker._dynamic_dev_restore(model, checkpoint, plan, docs)
    assert model.copies == 0 and model.weight.item() == 2.


def test_nonchronological_SCI_record_rejected_despite_matched_result_and_full10_proof(monkeypatch):
    model, checkpoint, plan, docs, _, _, train = _restore_fixture(monkeypatch)
    checkpoint['steps'][17]['canonical_batch'] = 18
    # The authenticated result and full10 proof both describe the same corrupted
    # record; the declared chronological schedule must independently reject it.
    docs['checkpoint_receipt']['proof'] = train.checkpoint_proof(checkpoint)
    assert checkpoint['steps'] == docs['parent_scientific_result']['steps']
    with pytest.raises(RuntimeError, match='EXACT_CHRONOLOGICAL_SCI_STEP_RECORDS'):
        worker._dynamic_dev_restore(model, checkpoint, plan, docs)
    assert model.copies == 0 and model.weight.item() == 2.


def test_status_buffer_mismatch_is_rejected_before_copy_even_with_valid_full10_hash(monkeypatch):
    model, checkpoint, plan, docs, _, _, train = _restore_fixture(monkeypatch)
    checkpoint['model_state']['dynamic_prior_fitted'][0, 1] = True
    docs['checkpoint_receipt']['proof'] = train.checkpoint_proof(checkpoint)
    with pytest.raises(RuntimeError, match='IMMUTABLE_IDENTITY'):
        worker._dynamic_dev_restore(model, checkpoint, plan, docs)
    assert model.copies == 0


def test_DEV_context_builds_FSM_on_full_prefix_and_gathers_only_June(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    n = 6024; issue = contract.LOWER_NS+np.arange(n, dtype=np.int64)*300_000_000_000
    full = np.concatenate((np.asarray([contract.LOWER_NS-600_000_000_000, contract.LOWER_NS-300_000_000_000]), issue))
    tape = SimpleNamespace(issue_ns=full, source_row=np.arange(n+2, dtype=np.int64))
    seen = {}
    monkeypatch.setattr(worker, '_load_provider', lambda *_: object())
    monkeypatch.setattr(worker, '_load_tape', lambda *_: tape)
    def prefix(value, cutoff):
        assert value is tape and cutoff == contract.UPPER_NS
        return value
    monkeypatch.setattr(study, '_dynamic_train_prefix', prefix)
    monkeypatch.setattr(worker, '_qualify_provider', lambda *_: {'qualified': True})
    def build(value, **kwargs):
        assert value is tape and value.issue_ns[0] < contract.LOWER_NS
        seen['build_rows'] = kwargs['max_rows']
        return object()
    monkeypatch.setattr(target, 'build_dynamic_transition_tape', build)
    dynamic = {k: np.zeros((n,) if k in ('issue_ns', 'source_rows') else (n, 5), dtype=dtype)
        for k, dtype in objective._DYNAMIC_ARRAY_DTYPES.items()}
    dynamic['issue_ns'] = issue; dynamic['source_rows'] = tape.source_row[2:]
    def gather(value, state, query, **kwargs):
        assert value is tape and kwargs['fold_upper_ns'] == contract.UPPER_NS
        assert np.array_equal(query, issue)
        seen['gather_rows'] = len(query)
        return {**dynamic, 'dynamic_transition_contract': {'fixed': True}}
    monkeypatch.setattr(target, 'gather_dynamic_transition', gather)
    state = {'issue_ns': issue, **{k: np.zeros((n, 5), np.int64 if k in ('target_start_ns', 'validity_ns') else bool)
        for k in contract.DYNAMIC_DEV_STATE_KEYS if k != 'issue_ns'}}
    tape.gather_fully_future_state = lambda query, **kw: state
    tape.gather_issue_path = lambda query, **kw: {}
    legacy = {'issue_ns': issue, 'source_rows': dynamic['source_rows'], 'state_truth': state,
        'target_atr': np.full((n, 5, 7), np.nan), 'target_mask': np.zeros((n, 5, 7), bool),
        'target_available_ns': np.full((n, 5, 7), -1, np.int64)}
    monkeypatch.setattr(worker, 'dynamic_dev_legacy_projection', lambda *_: legacy)
    monkeypatch.setattr(objective, '_joint_state_path_masks', lambda *_a, **_kw: {})
    saved = {}
    monkeypatch.setattr(worker, '_publish_target_npz', lambda root, name, arrays, counts: saved.update(arrays) or {'path': '/targets.npz', 'sha256': '0'*64})
    monkeypatch.setattr(worker, 'publish', lambda *_: {'path': '/cert.json', 'sha256': '1'*64})
    docs = {'normalization': {}, 'input_binding': {}, 'dynamic_task_contract': {'target_contract': {'closure_contract': {}}},
        'task_contract': {'observation_contracts': {'DEV': {}}, 'target_names': [str(i) for i in range(35)]}}
    plan = {'inputs': {'native_manifest': {'path': '/manifest', 'sha256': '2'*64}, 'raw_tape': {'path': '/raw.npz', 'sha256': '3'*64}}}
    counts = dict.fromkeys(contract.dynamic_dev_role_limits(), 0)
    context, _ = worker._dynamic_dev_context(plan, docs, counts, tmp_path)
    assert seen == {'build_rows': 6026, 'gather_rows': 6024}
    assert context['rows'] == 6024 and len(saved) == 40
    assert np.isnan(saved['target_atr']).all() and not saved['target_mask'].any()


def test_DEV_execution_retains_runtime_power_and_protected_env_guards(monkeypatch, tmp_path):
    plan, path = _plan(monkeypatch, tmp_path)
    bound = {'plan': {'path': str(path), 'sha256': '0'*64}, 'plan_value': plan, 'preflight': True,
        'output_root': plan['output_root'], 'policy': {}, 'documents': {},
        'payload_guard': {'physical_payload_opens': {}}, 'live_runtime': {}}
    env = contract.dynamic_dev_environment_binding(path, '0'*64)
    kwargs = {'bound_metadata': bound, 'environ': env,
        'argv': [str(contract.REPO/contract.WORKER), '--plan-json', str(path),
            '--plan-sha256', '0'*64, '--preflight'],
        'cwd': contract.REPO, 'executable': str(contract.REPO/'.venv/bin/python'),
        'trainer_check': lambda: {'guarded': True},
        'power_check': lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 200}}
    proof = contract.dynamic_dev_require_execution(path, '0'*64, **kwargs)
    assert proof['optimizer_update_limit'] == 0 and proof['forward_limit'] == 63
    assert proof['training_authority_granted'] is proof['optimizer_authority_granted'] is False
    env['GX1_NATIVE_UNRELATED'] = 'true'
    with pytest.raises(ValueError, match='PROTECTED_ENV'):
        contract.dynamic_dev_require_execution(path, '0'*64, **kwargs)
    del env['GX1_NATIVE_UNRELATED']; bound['live_runtime'] = {'unexpected': True}
    with pytest.raises(ValueError, match='LIVE_RUNTIME'):
        contract.dynamic_dev_require_execution(path, '0'*64, **kwargs)
    bound['live_runtime'] = {}; kwargs['power_check'] = lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 199}
    with pytest.raises(ValueError, match='ACTUAL_SIGNED_200W'):
        contract.dynamic_dev_require_execution(path, '0'*64, **kwargs)


def _direction_path_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(contract, 'EVIDENCE', tmp_path)
    inputs = {k: {'path': str(tmp_path/(k+'.json')), 'sha256': '0'*64} for k in contract.DIRECTION_PATH_DEV_INPUTS}
    for key in ('feature_archive', 'raw_tape', 'initial_prediction'):
        inputs[key]['path'] = str(tmp_path/(key+'.npz'))
    inputs['initial_plan']['path'] = str(tmp_path/(contract.DIRECTION_PATH_DEV_INITIAL_NAME+'_PLAN.json'))
    inputs['parent_scientific_plan']['path'] = str(tmp_path/(contract.DIRECTION_PATH_DEV_SCI_NAME+'_PLAN.json'))
    inputs['checkpoint']['path'] = str(tmp_path/contract.DIRECTION_PATH_DEV_SCI_NAME/'FINAL003694.pt')
    inputs['initial_prediction']['path'] = str(tmp_path/contract.DIRECTION_PATH_DEV_INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
    inputs['scope_authorization'] = copy.deepcopy(contract.DIRECTION_PATH_DEV_SCOPE)
    inputs['data_result'] = copy.deepcopy(contract.DIRECTION_PATH_DEV_DATA_RESULT)
    plan = {'name': contract.DIRECTION_PATH_DEV_NAME, 'stage': contract.DIRECTION_PATH_DEV_NAME.lower(),
        'schema_version': contract.DIRECTION_PATH_DEV_SCHEMA, 'kind': contract.DIRECTION_PATH_DEV_KIND,
        'model_function': contract.DIRECTION_PATH_DEV_MODEL, 'role': contract.DIRECTION_PATH_DEV_ROLE,
        'profile': contract.DIRECTION_PATH_DEV_PROFILE, 'output_root': str(tmp_path/contract.DIRECTION_PATH_DEV_NAME),
        'max_invocations': 1, 'inputs': inputs, 'source_owners': {contract.WORKER: '0'*64},
        'source_owner_count': 1, 'operator': {'path': str(contract.REPO/contract.WORKER), 'sha256': '0'*64},
        'source_qualification': {'path': str(tmp_path/'qualification.json'), 'sha256': '0'*64},
        'metadata': {'rows': 6024, 'batch_geometry': contract.direction_path_dev_batch_geometry(),
            'lower_ns': contract.LOWER_NS, 'upper_ns': contract.UPPER_NS, 'observation_cutoff_ns': contract.UPPER_NS,
            'model_contract': {'contract_sha256': contract.DIRECTION_PATH_DEV_MODEL_SHA}, 'runtime': {}},
        'execution': contract.execution_profile('frozen'), 'limits': contract.direction_path_dev_role_limits(),
        'output_names': sorted(contract.DIRECTION_PATH_DEV_OUTPUTS), 'recipe': contract.old_execution.RECIPE}
    for key in ('training_authorized', 'scientific_fit_authorized', 'bounded_optimizer_updates_authorized',
        'TEST_authorized', 'run_authority', 'M1_used', 'GC_used', 'TEST_read_allowed',
        'Entry_Exit_broker_orders_spending_promotion_authority'): plan[key] = False
    plan['physical_io'] = contract.direction_path_dev_physical_io(plan)
    monkeypatch.setattr(contract, 'read_plan', lambda *_: plan)
    return plan, tmp_path/(contract.DIRECTION_PATH_DEV_NAME+'_PLAN.json')

# Full-day6386 consumer: legacy dynamic70 tests above remain unchanged.
def _direction_path_initial():
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    arrays,kwargs=_initial();arrays={k:v for k,v in arrays.items()if k not in KEYS[5:]}
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _DIRECTION_PATH_SHAPES
    shapes=_DIRECTION_PATH_SHAPES;ds={'factory_logits_float32':{}}
    for i,(key,shape)in enumerate(zip(study.DIRECTION_PATH_KEYS,shapes)):
        value=np.full(shape,np.float32(i+.25));ds['factory_logits_float32'][key]=value.tolist()
        arrays[key]=np.broadcast_to(value,(4,*shape)).copy()
    return arrays,{'task':kwargs['task'],'direction_task':kwargs['dynamic_task'],'statistics':kwargs['statistics'],
        'direction_statistics':ds,'rows':kwargs['rows']}


def test_direction_path_DEV_authenticates_actual_full_TRAIN13_F32_constants():
    arrays,kwargs=_direction_path_initial();measured,proof=worker.direction_path_dev_initial_reference(arrays,**kwargs)
    assert len(measured)==11 and len(arrays)==13
    for key,value in measured.items():
        assert value.dtype==arrays[key].dtype and not value.flags.writeable
        assert np.array_equal(value,np.broadcast_to(arrays[key][0],value.shape))
    assert proof['all_original_TRAIN_rows_and_constants_verified']is True
    assert proof['CPU_reconstruction_used_as_REFERENCE']is False
    assert proof['trained_model_used_as_REFERENCE']is False


@pytest.mark.parametrize('fault',['nonconstant_hazard','F64_reference','axis'])
def test_direction_path_DEV_INITIAL_rejects_trained_F64_or_unmatched_axes(fault):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    arrays,kwargs=_direction_path_initial();key=study.DIRECTION_PATH_KEYS[3]
    if fault=='nonconstant_hazard':arrays[key][-1,4,287]+=np.float32(.125)
    elif fault=='F64_reference':arrays[key]=arrays[key].astype(np.float64)
    else:arrays['source_rows'][-1]+=1
    with pytest.raises(ValueError):worker.direction_path_dev_initial_reference(arrays,**kwargs)


def test_direction_path_DEV_exact_source_envelope_28inputs28outputs_and_counts(monkeypatch,tmp_path):
    plan,path=_direction_path_plan(monkeypatch,tmp_path)
    assert contract.direction_path_dev_launch_facts(path,'0'*64)['role']=='frozen_dev'
    assert len(plan['inputs'])==28 and len(plan['output_names'])==28 and plan['physical_io']['total_payload_opens']==20
    detail_names={'DIRECTION_PATH_METRICS_'+ref+'_'+tf+'.json' for ref in ('MODEL','INITIAL','TRAIN')for tf in ('M5','M15','H1','H4','D1','RAW')}
    assert len(detail_names)==18 and detail_names.issubset(plan['output_names'])
    assert set(plan['output_names'])-detail_names=={'CLAIM.json','RESULT.json','TERMINAL.json','DEV_JUNE_TARGETS.npz',
        'DEV_JUNE_TARGET_CERTIFICATE.json','DEV_JUNE.npz','DEV_JUNE_SCORE.json','CHECKPOINT_AUTHENTICATION.json',
        'INPUT_QUALIFICATION.json','INITIAL_REFERENCE_AUTHENTICATION.json'}
    assert plan['limits']['direction_path_projection_calls']==2
    assert plan['limits']['raw_arrays_decoded']==64 and plan['limits']['initial_prediction_arrays_decoded']==13
    assert plan['limits']['target_arrays_readback']==37 and plan['limits']['prediction_arrays_readback']==13
    assert plan['limits']['native_projection_calls']==63 and plan['limits']['score_calls']==4
    assert all(plan['limits'][key]==0 for key in contract.ZERO_WORK)
    assert contract.direction_path_dev_batch_geometry()=={'rows':6024,'batch_rows':96,'batches':63,'tail_rows':72}


@pytest.mark.parametrize('fault',['old_model','old_INITIAL','wrong_rows','optimizer','source_scope','checkpoint','used_root'])
def test_direction_path_DEV_has_no_legacy_identity_or_open_update_route(monkeypatch,tmp_path,fault):
    plan,path=_direction_path_plan(monkeypatch,tmp_path)
    if fault=='old_model':plan['model_function']=contract.DYNAMIC_DEV_MODEL
    elif fault=='old_INITIAL':plan['inputs']['initial_prediction']['path']=str(tmp_path/contract.DYNAMIC_DEV_INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
    elif fault=='wrong_rows':plan['metadata']['rows']=6023
    elif fault=='optimizer':plan['limits']['optimizer_updates']=1
    elif fault=='source_scope':plan['inputs']['scope_authorization']=contract.DYNAMIC_DEV_SCOPE
    elif fault=='checkpoint':plan['inputs']['checkpoint']['path']=str(tmp_path/'OTHER.pt')
    else:Path(plan['output_root']).mkdir()
    with pytest.raises(ValueError):contract.direction_path_dev_launch_facts(path,'0'*64)


def _direction_path_restore_fixture(monkeypatch):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    values=_restore_fixture(monkeypatch);trajectory=values[1]['trajectory']
    monkeypatch.setattr(study,'_direction_path_training_trajectory',lambda p,names:trajectory if names==['weight']else None,raising=False)
    return values


def test_direction_path_DEV_full10_model_only_restore_preserves_process_RNG_and_modes(monkeypatch):
    import torch
    model,checkpoint,plan,docs,seen,runtime,train=_direction_path_restore_fixture(monkeypatch)
    rng=torch.get_rng_state().clone();proof=train.checkpoint_proof(checkpoint)
    report=worker._direction_path_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==1 and model.weight.item()==5.
    assert seen==[({'SCI':True},runtime)] and torch.equal(rng,torch.get_rng_state())
    assert train.checkpoint_proof(checkpoint)==proof
    assert report['all10_authenticated_before_copy']is True and report['all10_preserved_after_copy']is True
    assert report['optimizer_constructed_or_restored']is report['checkpoint_RNG_restored']is False


@pytest.mark.parametrize('key',sorted(worker.FULL10))
def test_direction_path_DEV_any_full10_corruption_fails_before_model_copy(monkeypatch,key):
    model,checkpoint,plan,docs,*_=_direction_path_restore_fixture(monkeypatch);checkpoint[key]='corrupt'
    with pytest.raises(RuntimeError):worker._direction_path_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==0 and model.weight.item()==2.


def test_direction_path_DEV_immutable_prior_status_rejected_before_copy_even_if_full10_resealed(monkeypatch):
    model,checkpoint,plan,docs,_,_,train=_direction_path_restore_fixture(monkeypatch)
    checkpoint['model_state']['dynamic_prior_fitted'][0,1]=True;docs['checkpoint_receipt']['proof']=train.checkpoint_proof(checkpoint)
    with pytest.raises(RuntimeError,match='IMMUTABLE_IDENTITY'):worker._direction_path_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==0


def test_direction_path_DEV_context_builds_full_preJuly_FSM_once_and_projects6024_in_bounded_chunks(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    n=6024;tick=300_000_000_000
    issue=np.concatenate((contract.LOWER_NS+np.arange(n-2,dtype=np.int64)*tick,np.asarray([contract.UPPER_NS-2*tick,contract.UPPER_NS-tick],np.int64)))
    full=np.concatenate((np.asarray([contract.LOWER_NS-2*tick,contract.LOWER_NS-tick]),issue))
    tape=SimpleNamespace(issue_ns=full,source_row=np.arange(n+2,dtype=np.int64));fsm=object()
    seen={'build_rows':[],'project_rows':[],'validate_rows':[],'legacy_mask_rows':[]}
    monkeypatch.setattr(worker,'_load_provider',lambda *_:object());monkeypatch.setattr(worker,'_load_tape',lambda *_:tape)
    def prefix(value,cutoff):assert value is tape and cutoff==contract.UPPER_NS;return value
    monkeypatch.setattr(study,'_dynamic_train_prefix',prefix);monkeypatch.setattr(worker,'_qualify_provider',lambda *_:{'qualified':True})
    def build(value,**kw):
        assert value is tape and value.issue_ns[0]<contract.LOWER_NS;seen['build_rows'].append(kw['max_rows']);return fsm
    monkeypatch.setattr(target,'build_dynamic_transition_tape',build)
    def project(value,state,query,**kw):
        left=sum(seen['project_rows']);assert value is tape and state is fsm
        assert kw=={'fold_upper_ns':contract.UPPER_NS,'max_rows':4096} and np.array_equal(query,issue[left:left+len(query)])
        seen['project_rows'].append(len(query));rows=len(query)
        out={key:(np.full(target._direction_path_shape(key,rows),np.nan,dtype=dtype) if key=='increment_move_price'
            else np.full(target._direction_path_shape(key,rows),-1,dtype=dtype) if dtype=='<i8'
            else np.zeros(target._direction_path_shape(key,rows),dtype=dtype))for key,dtype in target.DIRECTION_PATH_ARRAY_DTYPES.items()}
        source=np.searchsorted(full,query);out['issue_ns']=query.copy();out['source_rows']=tape.source_row[source].copy()
        endpoint=query[:,None]+np.asarray(target.DIRECTION_PATH_STATE_HORIZONS,np.int64)[None]*60_000_000_000
        at=np.searchsorted(full,endpoint);safe=np.minimum(at,len(full)-1);known=(endpoint<contract.UPPER_NS)&(at<len(full))&(full[safe]==endpoint)
        out['endpoint_source_rows'][known]=tape.source_row[safe[known]]
        out['state_activity_known'][:]=known[:,None,:];out['state_direction_known'][:]=known[:,None,:]
        out['state_up'][:]=known[:,None,:]&((safe%2)==1)[:,None,:]
        out['issue_direction_known'][:]=True;out['current_direction_known'][:]=True;out['current_activity_known'][:]=True
        out['current_up'][:]=((source%2)==1)[:,None]
        out['risk_known_through_ns'][:]=np.minimum(query[:,None]+1440*60_000_000_000,contract.UPPER_NS-tick)
        previous=endpoint-tick;prev=np.searchsorted(full,previous);psafe=np.minimum(prev,len(full)-1)
        raw_known=known&(prev<len(full))&(full[psafe]==previous)
        out['increment_known'][:]=raw_known;out['increment_sign'][raw_known]=1;out['increment_move_price'][raw_known]=1.
        current=np.searchsorted(full,query-tick);csafe=np.minimum(current,len(full)-1);current_known=(current<len(full))&(full[csafe]==query-tick)
        out['current_increment_known'][:]=current_known;out['current_increment_sign'][current_known]=1
        return out
    monkeypatch.setattr(target,'project_direction_path_targets',project)
    state={'issue_ns':issue,**{key:np.zeros((n,5),np.int64 if key in('target_start_ns','validity_ns')else bool)for key in contract.DIRECTION_PATH_DEV_STATE_KEYS if key!='issue_ns'}}
    tape.gather_fully_future_state=lambda query,**kw:state;tape.gather_issue_path=lambda query,**kw:{}
    legacy={'issue_ns':issue,'source_rows':tape.source_row[2:],'state_truth':state,'target_atr':np.full((n,5,7),np.nan),
        'target_mask':np.zeros((n,5,7),bool),'target_available_ns':np.full((n,5,7),-1,np.int64)}
    monkeypatch.setattr(worker,'direction_path_dev_legacy_projection',lambda *_:legacy)
    original_validator=objective._direction_path_truth
    def validate(chunk,**kw):
        seen['validate_rows'].append(kw['rows']);assert kw['rows']<=4096 and kw['fold_upper_ns']==contract.UPPER_NS
        return original_validator(chunk,**kw)
    monkeypatch.setattr(objective,'_direction_path_truth',validate)
    def masks(chunk,**kw):
        seen['legacy_mask_rows'].append(kw['rows']);assert kw['rows']<=4096 and kw['observation_role']=='DEV'
        assert len(chunk['issue_ns'])==kw['rows'];return{}
    monkeypatch.setattr(objective,'_joint_state_path_masks',masks);saved={};certificates=[]
    def publish_targets(root,name,arrays):
        assert root==tmp_path and name=='DEV_JUNE_TARGETS.npz';saved.update(arrays)
        return {'arrays':{'path':'/targets.npz','sha256':'0'*64},'array_headers':contract.original._headers(arrays)}
    monkeypatch.setattr(study,'_publish_direction_path_npz',publish_targets)
    monkeypatch.setattr(worker,'_publish_target_npz',lambda *_:pytest.fail('legacy BytesIO publisher must not run'))
    monkeypatch.setattr(worker,'publish',lambda r,n,v:certificates.append(v)or{'path':'/cert.json','sha256':'1'*64})
    docs={'normalization':{},'input_binding':{},'direction_path_task_contract':{'target_contract':target.direction_path_target_contract()},
        'task_contract':{'observation_contracts':{'DEV':{}},'target_names':[str(i)for i in range(35)]}}
    plan={'inputs':{'native_manifest':{'path':'/manifest','sha256':'2'*64},'raw_tape':{'path':'/raw.npz','sha256':'3'*64}}}
    counts=dict.fromkeys(contract.direction_path_dev_role_limits(),0);ctx,_=worker._direction_path_dev_context(plan,docs,counts,tmp_path)
    assert seen=={'build_rows':[6026],'project_rows':[4096,1928],'validate_rows':[4096,1928],'legacy_mask_rows':[4096,1928]}
    assert ctx['rows']==6024 and len(saved)==37 and counts['dynamic_tape_builds']==1 and counts['direction_path_projection_calls']==2
    assert counts['target_arrays_readback']==37
    assert all(counts[key]==1 for key in ('target_prepublication_validations','target_archive_writes','target_archive_readbacks'))
    assert np.array_equal(saved['issue_ns'],issue) and np.array_equal(saved['source_rows'],tape.source_row[2:])
    assert saved['increment_known'][4095,0] and saved['increment_known'][4096,0]
    assert np.array_equal(saved['current_up'][4095:4097,0],(tape.source_row[4097:4099]%2)==1)
    assert saved['increment_known'][-2,0] and not saved['increment_known'][-2,1]
    assert not saved['increment_known'][-1].any() and np.isnan(saved['increment_move_price'][-1]).all()
    assert not saved['state_activity_known'][-1].any() and not saved['state_direction_known'][-1].any()
    assert certificates[0]['TRAIN_state_tape_extended_or_imputed']is False and certificates[0]['raw_arrays_decoded']==64
    assert np.isnan(saved['target_atr']).all()and not saved['target_mask'].any()


def test_direction_path_DEV_dispatch_keeps_legacy_routes_distinct(monkeypatch):
    monkeypatch.setattr(worker,'direction_path_dev_run',lambda *_a,**_k:'new6386')
    assert worker.run(Path(contract.DIRECTION_PATH_DEV_NAME+'_PLAN.json'),'0'*64)=='new6386'
    monkeypatch.setattr(worker,'dynamic_dev_run',lambda *_a,**_k:'old70')
    assert worker.run(Path(contract.DYNAMIC_DEV_NAME+'_PLAN.json'),'0'*64)=='old70'


def test_direction_path_DEV_keeps_protected_environment_runtime_and_signed200W(monkeypatch,tmp_path):
    plan,path=_direction_path_plan(monkeypatch,tmp_path)
    bound={'plan':{'path':str(path),'sha256':'0'*64},'plan_value':plan,'preflight':True,'output_root':plan['output_root'],
        'policy':{},'documents':{},'payload_guard':{'physical_payload_opens':{}},'live_runtime':{}}
    env=contract.direction_path_dev_environment_binding(path,'0'*64)
    kwargs={'bound_metadata':bound,'environ':env,'argv':[str(contract.REPO/contract.WORKER),'--plan-json',str(path),'--plan-sha256','0'*64,'--preflight'],
        'cwd':contract.REPO,'executable':str(contract.REPO/'.venv/bin/python'),'trainer_check':lambda:{'guarded':True},
        'power_check':lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':200}}
    proof=contract.direction_path_dev_require_execution(path,'0'*64,**kwargs)
    assert proof['optimizer_update_limit']==0 and proof['forward_limit']==63 and proof['training_authority_granted']is False
    env['GX1_NATIVE_UNRELATED']='true'
    with pytest.raises(ValueError,match='PROTECTED_ENV'):contract.direction_path_dev_require_execution(path,'0'*64,**kwargs)
    del env['GX1_NATIVE_UNRELATED'];bound['live_runtime']={'unexpected':True}
    with pytest.raises(ValueError,match='LIVE_RUNTIME'):contract.direction_path_dev_require_execution(path,'0'*64,**kwargs)
    bound['live_runtime']={};kwargs['power_check']=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':199}
    with pytest.raises(ValueError,match='ACTUAL_SIGNED_200W'):contract.direction_path_dev_require_execution(path,'0'*64,**kwargs)



def _direction_adverse_example():
    from gx1.contracts.market_state_native_m5_targets_v1 import DIRECTION_PATH_STATE_HORIZONS
    width=len(DIRECTION_PATH_STATE_HORIZONS)
    n=4;issue=np.arange(n,dtype=np.int64)*300_000_000_000+contract.LOWER_NS;rows=np.arange(n,dtype=np.int64)
    truth={'issue_ns':issue,'source_rows':rows,'state_direction_known':np.ones((n,5,width),bool),
        'state_up':np.broadcast_to(np.asarray([1,0,1,0],bool)[:,None,None],(n,5,width)).copy()}
    truth['state_direction_known'][3]=False
    values=np.arange(n*35,dtype=np.float64).reshape(n,5,7);known=np.ones((n,5,7),bool)
    known[1,0,3]=False;values[1,0,3]=np.nan
    ctx={'direction_truth':truth,'target':{'issue_ns':issue.copy(),'source_rows':rows.copy(),'target_atr':values,'target_mask':known}}
    output={'direction_path_activity_logit':np.zeros((n,5,width),np.float32)}
    for key in ('direction_path_quiet_up_logit','direction_path_active_up_logit'):
        output[key]=np.broadcast_to(np.asarray([2.,2.,0.,-2.],np.float32)[:,None,None],(n,5,width)).copy()
    return output,ctx


def test_direction_path_DEV_confidence_adverse_join_retains_wrong_unknown_and_both_realized_sides():
    output,ctx=_direction_adverse_example();report=worker.direction_path_dev_direction_adverse({'model_F32':output},ctx)
    panel=report['references']['model_F32']['native_timeframe_context']['M5'];bins=panel['fixed_confidence_bins']
    assert len(bins)==10 and sum(x['row_count'] for x in bins)==4
    groups={x['direction_status']:x for x in bins[8]['groups']}
    assert groups['CORRECT_DIRECTION']['row_count']==groups['WRONG_DIRECTION']['row_count']==groups['UNKNOWN_DIRECTION_TRUTH']['row_count']==1
    wrong=groups['WRONG_DIRECTION']['outcomes_both_sides']
    assert wrong['MFE_UP']['mean']==36. and wrong['MFE_DOWN']['mean']==39.
    assert wrong['preMAE_U_UP']['known_count']==0 and wrong['preMAE_U_UP']['unknown_count']==1 and wrong['preMAE_U_UP']['mean'] is None
    assert bins[5]['groups'][0]['direction_status']=='UNRESOLVED_FORECAST'
    assert report['both_realized_sides_retained_no_future_winner_filter'] is True
    assert report['threshold_fit_or_trading_rule'] is False
    assert report['units']=='risk_truth_horizon_TF_issue_causal_ATR_old35'
    primary=report['references']['model_F32']['primary_M5_by_risk_horizon']['H1']
    assert primary['forecast_timeframe']=='M5' and primary['query_minutes']==60
    assert primary['risk_truth_horizon_tf']=='H1' and primary['risk_units']=='H1_issue_causal_ATR'
    primary_groups=primary['fixed_confidence_bins'][8]['groups']
    assert next(x for x in primary_groups if x['direction_status']=='WRONG_DIRECTION')['outcomes_both_sides']['MFE_UP']['mean']==50.


def test_direction_path_DEV_adverse_join_rejects_mismatched_existing_axes():
    output,ctx=_direction_adverse_example();ctx['target']['source_rows'][0]+=1
    with pytest.raises(RuntimeError,match='COMMON_ISSUE_AXIS'):
        worker.direction_path_dev_direction_adverse({'model_F32':output},ctx)



def test_direction_full_day_DEV_native_D1_and_primary_M5_use_final_1440_query_not_245():
    output,ctx=_direction_adverse_example()
    # A different245-minute forecast must not stand in for1440-minute risk views.
    for key in ('direction_path_quiet_up_logit','direction_path_active_up_logit'):
        output[key][:,:,48]=-2.
    report=worker.direction_path_dev_direction_adverse({'model_F32':output},ctx)
    for view in ('native_timeframe_context','primary_M5_by_risk_horizon'):
        panel=report['references']['model_F32'][view]['D1']
        assert panel['query_minutes']==panel['risk_truth_horizon_minutes']==1440
        assert panel['risk_truth_horizon_tf']=='D1' and panel['risk_units']=='D1_issue_causal_ATR'
        groups=panel['fixed_confidence_bins'][8]['groups']
        correct=next(x for x in groups if x['direction_status']=='CORRECT_DIRECTION')
        assert correct['forecast_direction']=='UP' and correct['row_count']==1
        assert correct['outcomes_both_sides']['MFE_UP']['mean']==29.



@pytest.mark.parametrize('complete',[True,False])
def test_direction_full_day_DEV_uses_bounded_panel_writer_and_requires_all18_packets(monkeypatch,tmp_path,complete):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    arrays,_=_direction_path_initial();n=len(arrays['issue_ns']);events={'old50_calls':0,'direction_calls':0,'finish_calls':0,'packets':[]}
    target={'issue_ns':arrays['issue_ns'],'source_rows':arrays['source_rows'],'state_truth':{},
        'target_atr':np.zeros((n,5,7),np.float64),'target_mask':np.ones((n,5,7),bool)}
    ctx={'rows':n,'target':target,'direction_truth':{'synthetic':'already_decoded'}}
    stats={'state_probability_float64':{k:[.5]*5 for k in ('A','C','S')},
        'fit_mean_atr_float64':np.zeros((5,7)).tolist(),'fit_rms_atr_float64':np.ones((5,7)).tolist(),'global_TRAIN_M':11931025}
    ds={'prior_probability_float64':{key:np.full(shape,.5).tolist() for key,shape in zip(study.DIRECTION_PATH_KEYS,objective._DIRECTION_PATH_SHAPES)},'global_TRAIN_M':123456}
    docs={'fit_statistics':stats,'direction_path_fit_statistics':ds,'task_contract':{'observation_contracts':{'DEV':{}}},'direction_path_task_contract':{'synthetic':True}}
    def old50(**kwargs):
        events['old50_calls']+=1
        assert kwargs['observation_role']=='DEV' and kwargs['fold_upper_ns']==contract.UPPER_NS
        return {'call':events['old50_calls']}
    monkeypatch.setattr(objective,'joint_state_path_score_sums',old50)
    monkeypatch.setattr(worker,'direction_path_dev_parent_acceptance',lambda panels:{'reference_count':len(panels)})
    def factory(root,initial=None):
        assert root==tmp_path and initial is None
        def write(reference,kind,key,panel):
            events['packets'].append((reference,kind,key))
            return {'path':str(tmp_path/(reference+'_'+kind+'_'+key+'.json')),'sha256':'a'*64}
        def finish():
            events['finish_calls']+=1
            expected={(ref,'per_tf',tf)for ref in ('model','own_INITIAL_F32','frozen_TRAIN_F64')for tf in ('M5','M15','H1','H4','D1')}|{(ref,'raw','M5')for ref in ('model','own_INITIAL_F32','frozen_TRAIN_F64')}
            worker.need(set(events['packets'])==expected and len(events['packets'])==18,'TEST_FULL_DAY_COMPLETE_REPORT_PACKETS')
            return {'complete_reference_TF_raw_packets':18,'large_detail_packets_embedded_in_RESULT':False}
        return write,finish
    monkeypatch.setattr(study,'_direction_path_panel_writer',factory)
    def direction(**kwargs):
        events['direction_calls']+=1
        assert kwargs['chunk_rows']==4096 and kwargs['fold_upper_ns']==contract.UPPER_NS
        assert set(kwargs['model_output'])==set(study.DIRECTION_PATH_KEYS)
        assert set(kwargs['reference_outputs'])=={'own_INITIAL_F32','frozen_TRAIN_F64'}
        for ref in ('model','own_INITIAL_F32','frozen_TRAIN_F64'):
            for tf in ('M5','M15','H1','H4','D1'):kwargs['panel_writer'](ref,'per_tf',tf,{'synthetic':True})
            if complete or ref!='frozen_TRAIN_F64':kwargs['panel_writer'](ref,'raw','M5',{'synthetic':True})
        return {'current_phase_quality':{'synthetic':True},'complete_panels_in_sidecars':True}
    monkeypatch.setattr(evidence,'direction_path_score_sums',direction)
    monkeypatch.setattr(worker,'direction_path_dev_direction_adverse',lambda outputs,context:{'references':sorted(outputs),'same_context':context is ctx})
    if not complete:
        with pytest.raises(RuntimeError,match='TEST_FULL_DAY_COMPLETE_REPORT_PACKETS'):
            worker._direction_path_dev_scores(arrays,arrays,ctx,docs,root=tmp_path)
    else:
        result=worker._direction_path_dev_scores(arrays,arrays,ctx,docs,root=tmp_path)
        assert result['report_storage']=={'complete_reference_TF_raw_packets':18,'large_detail_packets_embedded_in_RESULT':False}
        assert result['base_joint50']['acceptance']=={'reference_count':3}
        assert result['direction_path_metrics']['complete_panels_in_sidecars'] is True
        assert result['full_requested_scope_qualified'] is False and result['TRAIN_statistics_modified'] is False
    assert events['old50_calls']==3 and events['direction_calls']==events['finish_calls']==1
