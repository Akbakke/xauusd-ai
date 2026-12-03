"""Small source/authority/CPU-state checks; no genuine native model or data."""
import copy
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_full_direction_study_v1 as x


def ref(path):
    return {'path': str(path), 'sha256': 'a' * 64}


def gate(monkeypatch, admitted):
    b = ref('/plan.json')
    p = {'stage': 'probe', 'source_owners': {'owner.py': 'b' * 64}, 'inputs': {}}
    g = {'status': 'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED',
        'plan': b, 'execution_authorized': admitted, 'training_authorized': False,
        'relaunch_authorized': False, 'TEST_authorized': False,
        'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0,
        'remaining_invocations': int(admitted), 'source_qualification': ref('/qualification.json')}
    policy = {k: False for k in x.base.CLOSED_FLAGS}
    policy.update(probe=g, current_work={x.WORK_KEY: {'active_stage': 'probe', 'active_plan': b}})
    q = {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS', 'source_owner_scopes': {x.SCHEMA: p['source_owners']}}
    src = {'receipt': ref('/SOURCE_RECEIPT.json'), 'manifest': ref('/SOURCE_MANIFEST.json')}
    files = [b, g['source_qualification'], {'path': str(x.base.REPO / 'owner.py'), 'sha256': 'b' * 64}]
    receipt = {'label': 'SOURCE', 'plan': b, 'manifest_sha256': src['manifest']['sha256'],
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)}
    manifest = {'plan': b, 'files': files}
    g.update(SOURCE_backup_verified=True, SOURCE_backup=src)
    lookup = {'/qualification.json': q, '/SOURCE_RECEIPT.json': receipt, '/SOURCE_MANIFEST.json': manifest}
    monkeypatch.setattr(x.base, 'read', lambda value: lookup[value['path']])
    return p, b, policy


@pytest.mark.parametrize('admitted', [False, True])
def test_all_model_training_authority_remains_closed(monkeypatch, admitted):
    p, b, policy = gate(monkeypatch, admitted)
    x.validate_gate(policy, p, b, admitted=admitted)
    for key in x.base.CLOSED_FLAGS:
        wrong = copy.deepcopy(policy); wrong[key] = True
        with pytest.raises(ValueError, match='CLOSED_GLOBAL_FLAGS'):
            x.validate_gate(wrong, p, b, admitted=admitted)


@pytest.mark.parametrize('key,value', [('remaining_invocations', True), ('max_invocations', True),
    ('claimed_invocations', False), ('completed_invocations', False), ('remaining_invocations', 2)])
def test_one_use_counters_and_source_proof_are_not_inferred(monkeypatch, key, value):
    p, b, policy = gate(monkeypatch, True)
    policy['probe'][key] = value
    with pytest.raises(ValueError, match='ONE_USE_COUNTERS'):
        x.validate_gate(policy, p, b, admitted=True)


def test_source_backup_missing_fails_before_probe(monkeypatch):
    p, b, policy = gate(monkeypatch, True)
    policy['probe']['SOURCE_backup_verified'] = False
    with pytest.raises(ValueError, match='SOURCE_BACKUP_REQUIRED'):
        x.validate_gate(policy, p, b, admitted=True)


def test_metadata_context_forbids_payload_model_optimizer_and_cuda():
    with x.metadata_only():
        for call in (lambda: np.load('/not-opened.npz'), lambda: torch.load('/not-opened.pt'),
                     lambda: torch.nn.Linear(1, 1), lambda: torch.cuda._lazy_init()):
            with pytest.raises(RuntimeError, match='METADATA_NUMERICAL_WORK_FORBIDDEN'):
                call()
    assert not torch.cuda.is_initialized()


def test_decode_validates_every_bound_array_and_dtype(tmp_path):
    a = np.arange(4, dtype=np.int64); p = tmp_path / 'target.npz'; np.savez(p, rows=a)
    binding = x.base.ref(p)
    headers = {'rows': {'shape': [4], 'dtype': '<i8', 'sha256': x.base.digest(a)}}
    assert np.array_equal(x.decode_npz(binding, headers)['rows'], a)
    headers['rows']['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='ARRAY_BYTES'):
        x.decode_npz(binding, headers)


def prepare_fixture(monkeypatch, tmp_path):
    n = 4; issues = np.arange(n, dtype=np.int64) + 10; source = issues + 100
    target = {'issue_ns': issues, 'source_rows': source, 'event': np.array([[0], [1], [0], [0]], bool),
        'event_mask': np.array([[0], [1], [0], [1]], bool)}
    t = tmp_path / 'FIT_TARGETS.npz'; np.savez(t, **target)
    active = np.array([1, 3], np.int64); a = tmp_path / 'FIT_ACTIVE_ROWS.npz'
    np.savez(a, rows=active, issue_ns=issues[active], source_rows=source[active])
    binding = {'contract_sha256': 'b' * 64}
    provider = SimpleNamespace(input_binding=lambda _: binding)
    ctx = {'provider': provider, 'normalization': {}, 'input_binding': binding,
        'truth': {'issue_ns': issues}, 'source_rows': source, 'rows': n}
    cert = {'array_headers': {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': x.base.digest(v)}
                             for k, v in target.items()}}
    prior = {'active_FIT_rows_sha256': x.base.digest(active), 'active_FIT_issue_ns_sha256': x.base.digest(issues[active]),
        'active_FIT_source_rows_sha256': x.base.digest(source[active]), 'FIT_known': 2, 'FIT_UP_positive': 1}
    inputs = {'fold_manifest': ref('/manifest.json'), 'conditional_fit_certificate': ref('/cert.json'),
        'fit_prior': ref('/prior.json'), 'conditional_fit_arrays': x.base.ref(t), 'fit_active_rows': x.base.ref(a)}
    monkeypatch.setattr(x.data, 'load_context', lambda *args, **kwargs: ctx)
    real_read = x.base.read
    monkeypatch.setattr(x.base, 'read', lambda v: cert if v['path'] == '/cert.json' else prior if v['path'] == '/prior.json' else real_read(v))
    return {'inputs': inputs}, target, prior, active, ctx


def test_known_side_probe_uses_original_active_positions(monkeypatch, tmp_path):
    p, target, prior, active, ctx = prepare_fixture(monkeypatch, tmp_path)
    result = x.prepare(p)
    assert result[0] is ctx and np.array_equal(result[-1], active)
    assert result[-1][0] == 1  # The first retained issue was unknown, not silently used.


def test_changed_conditional_axis_is_rejected_before_factory(monkeypatch, tmp_path):
    p, target, prior, active, ctx = prepare_fixture(monkeypatch, tmp_path)
    ctx['source_rows'] = ctx['source_rows'] + 1
    with pytest.raises(ValueError, match='ACTUAL_INPUT_TARGET_JOIN'):
        x.prepare(p)


def test_probe_captures_actual_counts_and_preserves_cpu_rng_modes_state(monkeypatch):
    probability = .4; expected = float(np.log(probability) - np.log1p(-probability))
    contract = {'contract_sha256': 'c' * 64}; active = np.array([1, 3], np.int64)
    target = {'issue_ns': np.arange(4, dtype=np.int64), 'event_mask': np.array([[0], [1], [0], [1]], bool)}
    ctx = {'normalization': {}, 'input_binding': {}, 'source_rows': np.arange(4, dtype=np.int64)}
    prior = {'positive_probability': probability}
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.readout = torch.nn.Linear(1, 1)
            with torch.no_grad(): self.readout.weight.zero_(); self.readout.bias.fill_(expected)
            self.research_objective = contract
        def forward(self, **features):
            z = self.readout(features['seq_x'])
            return {'conditional_side_logits': z, 'conditional_side_prediction_valid': torch.ones_like(z, dtype=torch.bool)}
    monkeypatch.setattr(x, 'model_owner', lambda: SimpleNamespace(build_model=lambda **kwargs: Fake()))
    monkeypatch.setattr(x, 'prepare', lambda _: (ctx, target, prior, active))
    monkeypatch.setattr(x.data, 'packet', lambda ctx, take: {'features': {'seq_x': torch.zeros(len(take), 1)}})
    monkeypatch.setattr(x.base, 'read', lambda _: {})
    limits = {'model_constructions': 1, 'NN_forwards': 2, 'provider_packet_gathers': 2,
              'forward_rows': 3, 'optimizer_constructions': 0, 'optimizer_updates': 0, 'backward_calls': 0,
              'normalization_fits': 0, 'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0}
    p = {'seed': 20260911, 'limits': limits, 'architecture': {}, 'inputs': {'task_contract': ref('/task.json')},
         'metadata': {'model_contract': contract, 'forward_batch_rows': [1, 2]}}
    result = x.probe(p)
    assert result['counts'] == limits and result['CPU_state_before'] == result['CPU_state_after']
    assert not result['CUDA_initialized'] and not torch.cuda.is_initialized()
    assert [b['rows'] for b in result['batches']] == [1, 2]


def fake_run(monkeypatch, tmp_path):
    import gx1.contracts.gx1_capped_execution_v1 as capped
    monkeypatch.setattr(capped, 'require_capped_cpu_research_producer_execution', lambda: {'scope': 'synthetic'})
    p = {'output_root': str(tmp_path / 'OUT'), 'source_owners': {}, 'inputs': {}, 'payload_stat': {}}
    b, policy = ref('/plan.json'), ref('/policy.json')
    monkeypatch.setattr(x, 'inspect', lambda *a, **kwargs: (p, b, policy, {'denied_attempts': 0}))
    monkeypatch.setattr(x.base, 'ref', lambda _: policy)
    return p, b


def test_preflight_creates_no_root_claim_or_model(monkeypatch, tmp_path):
    p, b = fake_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'probe', lambda _: pytest.fail('preflight called numerical probe'))
    result = x.run(Path(b['path']), b['sha256'], preflight=True)
    assert result['status'] == 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL'
    assert not Path(p['output_root']).exists()


def test_probe_failure_preserves_consumed_terminal_and_claim(monkeypatch, tmp_path):
    p, b = fake_run(monkeypatch, tmp_path)
    def failed(_):
        raise RuntimeError('observed failure')
    monkeypatch.setattr(x, 'probe', failed)
    with pytest.raises(RuntimeError, match='observed failure'):
        x.run(Path(b['path']), b['sha256'])
    root = Path(p['output_root'])
    assert (root / 'CLAIM.json').is_file() and not (root / 'RESULT.json').exists()
    assert json.loads((root / 'TERMINAL.json').read_text())['status'] == 'FAILED_CONSUMED'


def test_probe_success_has_exact_source_and_input_bookends(monkeypatch, tmp_path):
    p, b = fake_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'probe', lambda _: {'complete': True, 'NN_forwards': 2})
    result = x.run(Path(b['path']), b['sha256'])
    assert result['status'] == 'COMPLETE'
    value = json.loads((Path(p['output_root']) / 'RESULT.json').read_text())
    assert value['source_unchanged'] and value['policy_unchanged'] and value['all_input_bookends']


def test_original_source_metadata_needs_its_own_final_authenticated_proof(monkeypatch):
    inputs, parents, documents, policy = {}, {}, {}, {}
    fold = ref('/original_F1_MANIFEST.json')
    for name in ('features', 'targets'):
        keys = {k: name + '_' + k for k in x.ancestry.PARENT_KEYS}
        parents[name] = keys
        inputs.update({v: ref('/' + v + '.json') for v in keys.values()})
        sr = {k: ref('/' + name + '_SOURCE_' + k + '.json') for k in ('receipt', 'manifest')}
        inputs.update({name + '_SOURCE_' + k: v for k, v in sr.items()})
        files = [inputs[keys['plan']], fold]
        documents[keys['plan']] = {'stage': name}
        documents[keys['FINAL_manifest']] = {'files': list(sr.values())}
        documents[name + '_SOURCE_manifest'] = {'plan': inputs[keys['plan']], 'files': files}
        documents[name + '_SOURCE_receipt'] = {'label': 'SOURCE', 'plan': inputs[keys['plan']],
            'manifest_sha256': sr['manifest']['sha256'], 'separate_mac_disk': True,
            'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)}
        policy[name] = {'SOURCE_backup_verified': True, 'SOURCE_backup': sr}
    inputs['fold_manifest'] = fold
    def original_final_check(plan, *args):
        assert set(plan['inputs']) == {k for v in parents.values() for k in v.values()} | {
            n + '_SOURCE_' + k for n in parents for k in ('receipt', 'manifest')}
    monkeypatch.setattr(x.ancestry, 'validate_parents', original_final_check)
    x.parent_metadata_witness(inputs, parents, documents, policy)
    inputs['fold_manifest'] = {**fold, 'sha256': 'b' * 64}
    with pytest.raises(ValueError, match='UNWITNESSED_NATIVE_INPUT'):
        x.parent_metadata_witness(inputs, parents, documents, policy)
    inputs['fold_manifest'] = fold
    policy['features']['SOURCE_backup_verified'] = False
    with pytest.raises(ValueError, match='ORIGINAL_SOURCE_PHYSICAL_PROOF'):
        x.parent_metadata_witness(inputs, parents, documents, policy)


def test_runtime_probe_forbids_optimizer_and_backward(monkeypatch, tmp_path):
    p, b = fake_run(monkeypatch, tmp_path)
    def attempted_training(_):
        torch.Tensor.backward(torch.tensor(1., requires_grad=True))
    monkeypatch.setattr(x, 'probe', attempted_training)
    with pytest.raises(RuntimeError, match='OPTIMIZER_OR_BACKWARD_FORBIDDEN'):
        x.run(Path(b['path']), b['sha256'])
    assert json.loads((Path(p['output_root']) / 'TERMINAL.json').read_text())['status'] == 'FAILED_CONSUMED'


# Appended CUDA authority checks use tiny CPU fixtures only; no CUDA context.

def test_cuda_preserves_closed_cpu_source_prefix_and_rejects_old_body_edit(monkeypatch, tmp_path):
    import hashlib, subprocess
    old = b"VALUE = 1\n\ndef cpu_function():\n    return VALUE\n\nif __name__ == '__main__':\n    main()\n"
    parent = {'source_commit': 'a' * 40, 'source_owners': {x.SELF_PATH: hashlib.sha256(old).hexdigest()}}
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: old)
    monkeypatch.setattr(x.base, 'REPO', tmp_path)
    path = tmp_path / x.SELF_PATH; path.parent.mkdir(parents=True)
    prefix = old.decode().split("\nif __name__ == '__main__':")[0]
    path.write_text(prefix + '\n\ndef new_cuda_function():\n    return 2\n')
    assert x.preserved_cpu_source(parent)['old_CPU_functions_byte_exact']
    path.write_text(path.read_text().replace('return VALUE', 'return VALUE + 1'))
    with pytest.raises(ValueError, match='ORIGINAL_CPU_PREFIX_BYTE_EXACT'):
        x.preserved_cpu_source(parent)


def test_cuda_builder_preserves_exact_cpu_projection_and_pins_resource_profile(monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    inputs = {k: ref('/' + k + '.npz') for k in x.PAYLOAD_KEYS}
    inputs['procedure'] = ref('/procedure.json')
    parent_refs = {k: ref('/cpu_' + k + '.json') for k in (*x.ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest')}
    facts = {'forward_batch_rows': [1, 96]}; parents = {'features': {}, 'targets': {}}
    limits = {'model_constructions': 1, 'NN_forwards': 2, 'provider_packet_gathers': 2, 'forward_rows': 97,
        'optimizer_constructions': 0, 'optimizer_updates': 0, 'backward_calls': 0, 'normalization_fits': 0,
        'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0}
    old = {'inputs': inputs, 'parents': parents, 'architecture': {}, 'seed': 20260911, 'metadata': facts, 'limits': limits}
    monkeypatch.setattr(x, 'verify_cpu_probe_parent', lambda _: {'plan': old, 'source_preservation': {'proven': True}})
    monkeypatch.setattr(x, 'metadata', lambda *args: facts)
    monkeypatch.setattr(x, 'payload_stat', lambda _: {'size': 1})
    monkeypatch.setattr(x.base, 'git', lambda *args: 'c' * 40)
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None)
    args = {'name': 'NATIVE_FULL_DIRECTION_CUDA_PROBE_20261203_001', 'output_root': '/out/new', 'inputs': inputs,
        'parents': parents, 'source_owners': {}, 'architecture': {}, 'seed': 20260911,
        'runtime': {'source_commit': 'c' * 40}, 'cpu_probe_parent': parent_refs}
    plan = x.build_cuda_probe_plan(**args)
    assert plan['kind'] == 'cuda_probe' and plan['limits'] == limits
    assert plan['execution']['class'] == 'trainer' and plan['execution']['memory'] == '20G'
    assert plan['execution']['outer_seconds'] == 900 and plan['execution']['internal_seconds'] == 870
    assert len(plan['inputs']) == len(inputs) + 8
    assert all(plan['inputs'][key] == value for key, value in inputs.items())
    assert set(plan['cpu_probe_parent']) == set(parent_refs)
    args['inputs'] = {**inputs, 'unbound_SCORE_arrays': ref('/SCORE.npz')}
    with pytest.raises(ValueError, match='UNCHANGED_CPU_INPUT_AND_RECIPE'):
        x.build_cuda_probe_plan(**args)


def fake_cuda_run(monkeypatch, tmp_path, preflight=False):
    import gx1.contracts.gx1_capped_execution_v1 as capped
    import gx1.audit.native_future_state_step_observer_cold_recovery_v1 as recovery
    order = []; binding = ref('/cuda_plan.json'); policy_ref = ref('/policy.json')
    runtime = {'physical_windows_boot_id': 123, 'wsl_boot_id': 'boot'}
    plan = {'output_root': str(tmp_path / 'CUDA_OUT'), 'execution': {'internal_seconds': 870},
        'source_owners': {}, 'payload_stat': {}, 'inputs': {}, 'metadata': {'runtime': runtime}}
    bound = {'plan': binding, 'policy': policy_ref, 'plan_value': plan, 'payload_guard': {'denied_attempts': 0}, 'preflight': preflight}
    def verified(**kwargs):
        order.append('verified_hardware_guard')
        return {'bound_metadata': bound, 'power_proof': {'target_power_limit_w': 200}}
    monkeypatch.setattr(capped, 'require_full_direction_cuda_probe_execution', verified)
    monkeypatch.setattr(recovery, 'observe_boots', lambda: {'observed': runtime, 'query_errors': {}})
    monkeypatch.setattr(x.base, 'ref', lambda _: policy_ref)
    return plan, binding, bound, order


def test_cuda_preflight_never_calls_model_or_creates_claim(monkeypatch, tmp_path):
    p, b, bound, order = fake_cuda_run(monkeypatch, tmp_path, preflight=True)
    monkeypatch.setattr(x, 'probe_cuda', lambda _: pytest.fail('CUDA preflight called model'))
    result = x.run_cuda(Path(b['path']), b['sha256'], preflight=True)
    assert order == ['verified_hardware_guard'] and not Path(p['output_root']).exists()
    assert result['status'] == 'PREFLIGHT_CUDA_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL'
    assert 'bound_metadata' not in result['execution']


def test_cuda_hardware_guard_failure_precedes_claim_or_numerical_work(monkeypatch, tmp_path):
    import gx1.contracts.gx1_capped_execution_v1 as capped
    p, b, bound, order = fake_cuda_run(monkeypatch, tmp_path)
    def denied(**kwargs):
        raise RuntimeError('signed hardware proof rejected')
    monkeypatch.setattr(capped, 'require_full_direction_cuda_probe_execution', denied)
    monkeypatch.setattr(x, 'probe_cuda', lambda _: pytest.fail('unprotected model'))
    with pytest.raises(RuntimeError, match='signed hardware proof rejected'):
        x.run_cuda(Path(b['path']), b['sha256'])
    assert not Path(p['output_root']).exists()


def test_cuda_success_requires_guard_first_and_preserves_signed_execution_scope(monkeypatch, tmp_path):
    p, b, bound, order = fake_cuda_run(monkeypatch, tmp_path)
    def observed_probe(_):
        assert order == ['verified_hardware_guard']
        order.append('numerical_probe')
        return {'complete': True, 'CUDA_initialized': True}
    monkeypatch.setattr(x, 'probe_cuda', observed_probe)
    terminal = x.run_cuda(Path(b['path']), b['sha256'])
    result = json.loads((Path(p['output_root']) / 'RESULT.json').read_text())
    assert terminal['status'] == 'COMPLETE' and order == ['verified_hardware_guard', 'numerical_probe']
    assert result['execution']['power_proof']['target_power_limit_w'] == 200
    assert result['boot_bookends']['query_errors'] == {} and 'bound_metadata' not in result['execution']


def test_cuda_boot_change_and_forbidden_backward_preserve_failed_terminal(monkeypatch, tmp_path):
    import gx1.audit.native_future_state_step_observer_cold_recovery_v1 as recovery
    p, b, bound, order = fake_cuda_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'probe_cuda', lambda _: {'complete': True})
    monkeypatch.setattr(recovery, 'observe_boots', lambda: {'observed': {'physical_windows_boot_id': 124}, 'query_errors': {}})
    with pytest.raises(ValueError, match='CUDA_SAME_BOOT_BOOKENDS'):
        x.run_cuda(Path(b['path']), b['sha256'])
    root = Path(p['output_root'])
    assert json.loads((root / 'TERMINAL.json').read_text())['status'] == 'FAILED_CONSUMED'
    assert not (root / 'RESULT.json').exists()


def test_cuda_backward_is_forbidden_inside_real_runtime_boundary(monkeypatch, tmp_path):
    p, b, bound, order = fake_cuda_run(monkeypatch, tmp_path)
    def wrong(_):
        torch.autograd.grad(torch.tensor(1., requires_grad=True), torch.tensor(1., requires_grad=True))
    monkeypatch.setattr(x, 'probe_cuda', wrong)
    with pytest.raises(RuntimeError, match='CUDA_PROBE_OPTIMIZER_OR_BACKWARD_FORBIDDEN'):
        x.run_cuda(Path(b['path']), b['sha256'])
    assert json.loads((Path(p['output_root']) / 'TERMINAL.json').read_text())['status'] == 'FAILED_CONSUMED'
