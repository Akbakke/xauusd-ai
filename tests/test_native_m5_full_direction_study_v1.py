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

@pytest.mark.parametrize('role', ['initial', 'warm', 'cold'])
@pytest.mark.parametrize('admitted', [False, True])
def test_qualification_flags_are_role_and_admission_exact(monkeypatch, role, admitted):
    p, b, policy = gate(monkeypatch, admitted); p['role'] = role
    enabled = admitted and role != 'initial'
    policy['probe']['training_authorized'] = enabled
    for key in ('training_enabled', 'native_training_enabled'): policy[key] = enabled
    x.validate_qualification_gate(policy, p, b, admitted=admitted)
    for key in x.base.CLOSED_FLAGS:
        bad = copy.deepcopy(policy); bad[key] = not bad[key]
        with pytest.raises(ValueError, match='QUALIFICATION_EXACT_GLOBAL_FLAGS'):
            x.validate_qualification_gate(bad, p, b, admitted=admitted)
    if admitted:
        policy['probe']['SOURCE_backup_verified'] = False
        with pytest.raises(ValueError, match='QUALIFICATION_SOURCE_REQUIRED'):
            x.validate_qualification_gate(policy, p, b, admitted=True)


def test_qualification_guard_real_npz_pt_and_bytesio_roundtrips(tmp_path):
    # Audit hooks cannot be removed; exercise actual open events in one child.
    import subprocess, sys
    code = r"""
import io, json, sys
from pathlib import Path
import numpy as np
import torch
from gx1.audit import native_m5_full_direction_study_v1 as x
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
root=Path(sys.argv[1]);root.mkdir()
inputs={k:{'path':str(root/(k+'.npz'))} for k in x.PAYLOAD_KEYS}
state=x.qualification_payload_guard({'role':'initial','output_root':str(root),'inputs':inputs})
assert state['model_payloads_authorized'] and not state['unbound_model_payloads_authorized']
core.training_rng=lambda:{'torch_cpu':torch.get_rng_state()}
a=x._publish_qualification_npz(root,'INITIAL_LOGITS.npz',{'x':np.arange(3,dtype=np.int64)})
b=core.publish_checkpoint(root/'INITIAL.pt',{'x':torch.arange(3)})
assert torch.equal(torch.load(b['path'],weights_only=True)['x'],torch.arange(3))
stream=io.BytesIO();torch.save({'x':torch.ones(1)},stream);stream.seek(0)
assert torch.load(stream,weights_only=True)['x'].item()==1
for path in (root/'UNDECLARED.pt',root/'REFERENCE_CURSOR002.pt',root.parent/'INITIAL.pt'):
 try:
  with open(path,'wb') as f:f.write(b'x')
 except PermissionError:pass
 else:raise AssertionError('unbound path allowed')
assert state['denied_attempts']==3
print(json.dumps({'allowed':len(state['allowed_array_paths']),'denied':state['denied_attempts']}))
"""
    done = subprocess.run([sys.executable, '-c', code, str(tmp_path/'guarded')], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)['denied'] == 3


@pytest.mark.parametrize('role,names', [('initial',['INITIAL_LOGITS.npz','INITIAL.pt']),
    ('warm',['CURSOR001.pt','REFERENCE_CURSOR002.pt']),('cold',['REPLAYED_CURSOR002.pt'])])
def test_qualification_payload_role_allowlist(monkeypatch, tmp_path, role, names):
    captured=[]
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda value: captured.append(value) or {})
    inputs={k:ref(tmp_path/(k+'.npz')) for k in x.PAYLOAD_KEYS}
    if role=='cold':inputs['restore_checkpoint']=ref(tmp_path/'original'/'CURSOR001.pt')
    x.qualification_payload_guard({'role':role,'inputs':inputs,'output_root':str(tmp_path/'out')})
    p=captured[0];allowed={p['inputs'][v['input_key']]['path'] for v in p['payloads'].values()}
    assert allowed=={v['path'] for v in inputs.values()}|{str(tmp_path/'out'/name) for name in names}


def tiny_qualification_fixture(monkeypatch, tmp_path):
    import random
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    contract={'contract_sha256':'c'*64}; probability=.4
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.backbone=torch.nn.Module()
            self.backbone.projection=torch.nn.Linear(2,3);self.backbone.dropout=torch.nn.Dropout(.2)
            self.backbone.excluded=torch.nn.Linear(3,2)
            for p in self.backbone.excluded.parameters():p.requires_grad_(False)
            self.readout=torch.nn.Linear(3,1)
            self.register_buffer('identity',torch.arange(2))
            self.register_buffer('nonpersistent',torch.arange(2.),persistent=False)
            with torch.no_grad():self.readout.weight.zero_();self.readout.bias.fill_(np.log(probability)-np.log1p(-probability))
            self.research_objective=contract
        def trainable_named_parameters(self):return tuple((n,p)for n,p in self.named_parameters()if p.requires_grad)
        def trainable_parameters(self):return tuple(p for _,p in self.trainable_named_parameters())
        def forward(self,seq_x):
            h=self.backbone.dropout(torch.tanh(self.backbone.projection(seq_x)))
            z=self.readout(h)
            return {'conditional_side_logits':z,'conditional_side_prediction_valid':torch.ones_like(z,dtype=torch.bool)}
    active=np.array([0,1,2,4,6],np.int64)
    target={'issue_ns':np.arange(7,dtype=np.int64)*300_000_000_000,'source_rows':np.arange(7,dtype=np.int64)+100,
            'event':np.array([[0],[0],[1],[0],[1],[0],[1]],bool),
            'event_mask':np.isin(np.arange(7),active)[:,None]}
    ctx={'rows':7};recipe={'gradient_clip_norm':1.,'optimizer':{'lr':.01,'weight_decay':.0001}}
    runtime={'library_versions':{'synthetic':'CPU'},'gpu':{'synthetic':True}}
    constructed=[]
    def build(_):
        random.seed(7);np.random.seed(7);torch.random.default_generator.manual_seed(7)
        m=Tiny();constructed.append(m)
        return m,ctx,target,{'positive_probability':probability},active,recipe,runtime,0.
    monkeypatch.setattr(x,'_qualification_model',build)
    monkeypatch.setattr(x,'cuda_state',x.cpu_state)
    monkeypatch.setattr(x.data,'packet',lambda ctx,take:{'features':{'seq_x':torch.as_tensor(np.column_stack([take+1,take+2]),dtype=torch.float32)}})
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',lambda:[])
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',lambda values:None)
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None)
    identities=iter([{'pid':111,'start_ticks':1},{'pid':222,'start_ticks':2}])
    monkeypatch.setattr(core,'checkpoint_process_identity',lambda:next(identities))
    stopped=[];monkeypatch.setattr(core,'require_checkpoint_parent_stopped',lambda value:stopped.append(value))
    def plan(role):
        n,forwards,updates=(7,4,0)if role=='initial'else((3,2,2)if role=='warm'else(1,1,1))
        cps=2 if role=='warm'else 1
        return {'role':role,'inputs':{k:ref(tmp_path/(k+'.json'))for k in ('normalization','fit_prior','task_contract')},
            'factory':None,'metadata':{'model_contract':contract,'forward_batch_rows':[1,2],'runtime':runtime},
            'qualification_batch_order':[]if role=='initial'else[0,2],
            'limits':{'model_constructions':1,'NN_forwards':forwards,'provider_packet_gathers':forwards,'forward_rows':n,
                'optimizer_constructions':int(role!='initial'),'optimizer_updates':updates,'backward_calls':updates,
                'normalization_fits':0,'raw_feature_materializations':0,'SCORE_rows':0,'TEST_rows':0,
                'checkpoint_writes':cps,'checkpoint_readbacks':cps,'checkpoint_loads':int(role=='cold'),
                'model_restores':int(role in ('initial','cold'))}}
    return plan,constructed,stopped


def test_initial_full_axis_prior_outputs_checkpoint_and_state(monkeypatch,tmp_path):
    plan,models,_=tiny_qualification_fixture(monkeypatch,tmp_path);p=plan('initial')
    root=tmp_path/'INITIAL';root.mkdir()
    def no_optimizer(*a,**k):pytest.fail('INITIAL optimizer/backward')
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',no_optimizer)
    monkeypatch.setattr(torch.Tensor,'backward',no_optimizer)
    result=x.qualification_initial(p,ref(tmp_path/'plan.json'),root)
    assert result['counts']==p['limits'] and result['counts']['forward_rows']==7
    assert result['whole_state_before']==result['whole_state_after']
    with np.load(root/'INITIAL_LOGITS.npz')as z:
        assert z['conditional_side_logits'].shape==(7,1) and z['conditional_side_prediction_valid'].all()
    score=x.base.read(result['initial_score']);assert [v['rows']for v in score['batches']]==[2,2,2,1]
    cp=torch.load(root/'INITIAL.pt',weights_only=True)
    assert cp['optimizer_state'] is None and cp['scheduler_state'] is None and cp['optimizer_updates']==0
    assert all(p.grad is None for p in models[0].parameters()) and not torch.cuda.is_initialized()


def test_two_genuine_steps_publish_before_mutation_and_cold_replays_full10(monkeypatch,tmp_path):
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    make,models,stopped=tiny_qualification_fixture(monkeypatch,tmp_path)
    initial=make('initial');ri=tmp_path/'initial';ri.mkdir()
    ir=x.qualification_initial(initial,ref(tmp_path/'initial_plan.json'),ri)
    warm=make('warm');warm['factory']=x.base.read(ir['factory_reference'])
    warm['inputs'].update(factory_reference=ir['factory_reference'],initial_score=ir['initial_score'])
    warm['qualification_parent']={'plan':'parent_plan'}
    warm['inputs']['parent_plan']=x.base.publish_json(tmp_path,'initial_plan.json',initial)
    wb=x.base.publish_json(tmp_path,'warm_plan.json',warm);rw=tmp_path/'warm';rw.mkdir()
    wr=x.qualification_mechanics(warm,wb,rw)
    assert wr['counts']==warm['limits'] and [s['rows']for s in wr['steps']]==[2,1]
    assert wr['steps'][0]['gradient_witness']['encoder_data_gradient_L2']==0
    assert wr['steps'][1]['gradient_witness']['encoder_data_gradient_L2']>0
    c1=x.base.read(wr['checkpoints']['CURSOR001']['receipt']);c2=x.base.read(wr['checkpoints']['REFERENCE_CURSOR002']['receipt'])
    stored=torch.load(c1['checkpoint']['path'],weights_only=True)
    assert train.checkpoint_proof(stored)==c1['proof'] and c1['proof']['model_state']!=c2['proof']['model_state']
    assert c1['proof']['rng_state']!=c2['proof']['rng_state'] # actual training dropout
    cold=make('cold');cold['factory']=warm['factory'];cold['qualification_parent']={'plan':'parent_plan'}
    cold['inputs'].update(factory_reference=ir['factory_reference'],initial_score=ir['initial_score'],parent_plan=wb,
        restore_checkpoint=c1['checkpoint'],restore_receipt=wr['checkpoints']['CURSOR001']['receipt'],
        reference_receipt=wr['checkpoints']['REFERENCE_CURSOR002']['receipt'])
    rc=tmp_path/'cold';rc.mkdir();cr=x.qualification_mechanics(cold,ref(tmp_path/'cold_plan.json'),rc)
    assert cr['counts']==cold['limits'] and cr['counts']['optimizer_updates']==1
    assert cr['cold_replay']['full10_bitexact'] and cr['cold_replay']['outside_bitexact'] and cr['cold_replay']['fresh_process']
    assert cr['restored_full10_proof']==c1['proof'] and stopped==[c1['parent_process']]
    for m in models:
        names=[n for n,_ in m.trainable_named_parameters()]
        assert not any('excluded' in n for n in names)
        assert x._qualification_outside(m)['frozen_parameters_sha256']==warm['factory']['outside']['frozen_parameters_sha256']
        assert all(mod.training for mod in m.modules()) and all(p.grad is None for p in m.parameters())
    assert not torch.cuda.is_initialized()


def fake_qualification_run(monkeypatch,tmp_path,role,preflight=False):
    import gx1.contracts.gx1_capped_execution_v1 as capped
    import gx1.audit.native_future_state_step_observer_cold_recovery_v1 as recovery
    plan,b,bound,order=fake_cuda_run(monkeypatch,tmp_path,preflight)
    plan['role']=role;plan['execution']['cuda_peak_reserved_bytes_max']=1024
    monkeypatch.setattr(capped,'require_full_direction_cuda_qualification_execution',lambda **kwargs:order.append('guard')or{'bound_metadata':bound})
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:1)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:2)
    return plan,b,order


@pytest.mark.parametrize('role',['initial','warm','cold'])
def test_qualification_preflight_no_claim_or_numerical_work(monkeypatch,tmp_path,role):
    p,b,order=fake_qualification_run(monkeypatch,tmp_path,role,True)
    monkeypatch.setattr(x,'qualification_initial',lambda *a:pytest.fail('INITIAL at preflight'))
    monkeypatch.setattr(x,'qualification_mechanics',lambda *a:pytest.fail('steps at preflight'))
    result=x.run_qualification(Path(b['path']),b['sha256'],role=role,preflight=True)
    assert result['status']=='PREFLIGHT_QUALIFICATION_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL'
    assert order==['guard'] and not Path(p['output_root']).exists()


def test_qualification_success_and_forbidden_initial_backward_failure(monkeypatch,tmp_path):
    p,b,order=fake_qualification_run(monkeypatch,tmp_path,'warm')
    monkeypatch.setattr(x,'qualification_mechanics',lambda *args:order.append('steps')or{'complete':True})
    result=x.run_qualification(Path(b['path']),b['sha256'],role='warm')
    assert result['status']=='COMPLETE' and order==['guard','steps']
    assert json.loads((Path(p['output_root'])/'RESULT.json').read_text())['CUDA_peak_reserved_bytes']==2
    p,b,order=fake_qualification_run(monkeypatch,tmp_path/'second','initial')
    Path(p['output_root']).parent.mkdir()
    def wrong(*args):torch.tensor(1.,requires_grad=True).backward()
    monkeypatch.setattr(x,'qualification_initial',wrong)
    with pytest.raises(RuntimeError,match='INITIAL_OPTIMIZER_OR_BACKWARD_FORBIDDEN'):
        x.run_qualification(Path(b['path']),b['sha256'],role='initial')
    assert json.loads((Path(p['output_root'])/'TERMINAL.json').read_text())['status']=='FAILED_CONSUMED'


@pytest.mark.parametrize('admitted',[False,True])
def test_scientific_gate_requires_distinct_science_authority_and_exact_flags(monkeypatch,admitted):
    p,b,policy=gate(monkeypatch,admitted)
    policy['probe'].update(training_authorized=admitted,scientific_fit_authorized=admitted)
    for k in ('training_enabled','native_training_enabled'):policy[k]=admitted
    x.validate_scientific_gate(policy,p,b,admitted=admitted)
    for k in x.base.CLOSED_FLAGS:
        bad=copy.deepcopy(policy);bad[k]=not bad[k]
        with pytest.raises(ValueError,match='SCI_EXACT_GLOBAL_FLAGS'):x.validate_scientific_gate(bad,p,b,admitted=admitted)
    policy['probe']['scientific_fit_authorized']=not admitted
    with pytest.raises(ValueError,match='SCI_EXACT_GATE'):x.validate_scientific_gate(policy,p,b,admitted=admitted)


def test_scientific_guard_own_outputs_only_and_no_technical_weights(tmp_path):
    import subprocess,sys
    code=r"""
import sys,io,json
from pathlib import Path
import numpy as np
import torch
from gx1.audit import native_m5_full_direction_study_v1 as x
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
root=Path(sys.argv[1]);root.mkdir()
inputs={k:{'path':str(root.parent/(k+'.npz'))}for k in x.SCI_PAYLOADS}
s=x.scientific_payload_guard({'inputs':inputs,'output_root':str(root)})
core.training_rng=lambda:{'torch_cpu':torch.get_rng_state()}
for name in x.SCI_CONTROLS:
 p=inputs['control_'+name]['path'];np.savez(p,logits=np.ones((2,1)))
 with np.load(p,allow_pickle=False) as packet:assert packet['logits'].shape==(2,1)
for n in x.SCI_OUTPUTS:
 if n.endswith('.npz'):x._publish_qualification_npz(root,n,{'value':np.arange(2)})
 else:
  r=core.publish_checkpoint(root/n,{'value':torch.arange(2)})
  assert torch.equal(torch.load(r['path'],weights_only=True)['value'],torch.arange(2))
for p in (root/'CURSOR001.pt',root/'INITIAL.pt',root.parent/'CURSOR256.pt',root/'EXTRA.npz'):
 try:open(p,'rb')
 except PermissionError:pass
 else:raise AssertionError('forbidden input')
assert s['denied_attempts']==4 and not s['unbound_model_payloads_authorized']
print('PASS')
"""
    p=subprocess.run([sys.executable,'-c',code,str(tmp_path/'sci')],capture_output=True,text=True)
    assert p.returncode==0,p.stderr


def test_scientific_contact_observes_existing_backward_and_releases_hooks():
    families=[f'family{i}'for i in range(8)];tfs=['M5','M15','H1','H4','D1']
    class RealRoutes(torch.nn.Module):
        def __init__(self):
            super().__init__();self.backbone=torch.nn.Module();b=self.backbone
            b.specialist_proj=torch.nn.ModuleDict({f:torch.nn.Linear(2,2)for f in families})
            b.mtf_feature_context_gate=torch.nn.ModuleDict({t.lower()+'__'+f:torch.nn.Linear(2,2)for t in tfs for f in families})
            b.mtf_family_proj=torch.nn.ModuleDict({f:torch.nn.Linear(2,2)for f in families})
        def forward(self,value):
            b=self.backbone;parts=[b.specialist_proj[f](value)for f in families]
            for t in tfs:
                for f in families:
                    parts.append(b.mtf_family_proj[f](b.mtf_feature_context_gate[t.lower()+'__'+f](value)))
            return sum(v.sum()for v in parts)
    m=RealRoutes();before=sum(len(v._forward_hooks)for v in m.modules())
    with x.scientific_contact(m,{'families':families,'timeframes':tfs})as witness:
        m(torch.ones(3,2)).backward()
    assert len(witness)==88 and all(v['autograd_connected']for v in witness.values())
    assert sum(len(v._forward_hooks)for v in m.modules())==before
    assert all(not isinstance(value,torch.Tensor)for r in witness.values()for value in r.values())
    with pytest.raises(ValueError,match='SCI_ALL_GENUINE_ROUTES_CONNECTED'):
        with x.scientific_contact(m,{'families':families,'timeframes':tfs}):pass
    assert sum(len(v._forward_hooks)for v in m.modules())==before


def test_scientific_readout_full_axis_preserves_state_rng_and_catches_mutation(monkeypatch,tmp_path):
    make,models,_=tiny_qualification_fixture(monkeypatch,tmp_path)
    p=make('initial');m,ctx,t,prior,active,recipe,runtime,setup=x._qualification_model(p)
    p['inputs']['model_schema']=ref(tmp_path/'model_schema.json');p['schedule']={'readout_batch_rows':2}
    counts={'provider_packet_gathers':0,'NN_forwards':0,'forward_rows':0,'SCORE_rows':0}
    pred,report,receipt,arrays=x.scientific_readout(m,ctx,t,prior,p,tmp_path,'FIT_PASS001',counts)
    assert counts=={'provider_packet_gathers':4,'NN_forwards':4,'forward_rows':7,'SCORE_rows':0}
    assert report['rows']==7 and report['known_SIDE_rows']==5 and report['full_state_before']==report['full_state_after']
    assert arrays['conditional_side_logits'].dtype==np.float32 and pred['population_role']=='FIT'
    original=x._qualification_forward
    def mutated(model,features):
        with torch.no_grad():model.nonpersistent.add_(1)
        return original(model,features)
    monkeypatch.setattr(x,'_qualification_forward',mutated)
    with pytest.raises(ValueError,match='SCI_READOUT_NONMUTATION'):
        x.scientific_readout(m,ctx,t,prior,p,tmp_path,'FIT_PASS002',counts)
    assert not (tmp_path/'FIT_PASS002.npz').exists()


def test_scientific_worker_exact270_updates_boundaries_score_and_checkpoint_cadence(monkeypatch,tmp_path):
    from contextlib import contextmanager
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_future_state_training_v1 as train
    make,models,_=tiny_qualification_fixture(monkeypatch,tmp_path)
    base_plan=make('warm');original_factory=x._qualification_model
    m,ctx,target,prior,active,recipe,runtime,setup=original_factory(base_plan)
    factory={'factory_state':x.cuda_state(m),'outside':x._qualification_outside(m),'optimizer_parameter_names':[n for n,_ in m.trainable_named_parameters()]}
    provider=object()
    def truth(n,known):
        y=(np.arange(n)%2==0)[:,None];y[:96]=False
        return {'issue_ns':np.arange(n,dtype=np.int64)*300_000_000_000,'source_rows':np.arange(n,dtype=np.int64)+100,
            'event':y,'event_mask':(np.arange(n)<known)[:,None]}
    ft,st=truth(70579,12927),truth(70881,13203)
    fitctx={'rows':70579,'provider':provider,'normalization':{},'input_binding':{},'feature_archive_decodes':1}
    scorectx={'rows':70881,'provider':provider,'normalization':{},'input_binding':{},'feature_archive_decodes':0,
        'population_role':'SCORE','truth':{'issue_ns':st['issue_ns']},'source_rows':st['source_rows']}
    def create(p):
        model,*_=original_factory(base_plan)
        return model,fitctx,ft,prior,np.arange(12927,dtype=np.int64),recipe,runtime,0.
    monkeypatch.setattr(x,'_qualification_model',create)
    monkeypatch.setattr(x.data,'packet',lambda c,take:{'features':{'seq_x':torch.as_tensor(np.column_stack([take%17+1,take%13+2]),dtype=torch.float32)/20}})
    monkeypatch.setattr(evidence,'compile_technical_evidence_layout',lambda **k:{'contract_sha256':'d'*64})
    order=[]
    @contextmanager
    def contact(model,layout):order.append('contact');yield {'synthetic_route':{'autograd_connected':True}}
    monkeypatch.setattr(x,'scientific_contact',contact)
    root=tmp_path/'SCI';root.mkdir()
    extra_inputs={};decoded=[]
    def document(key,value):
        binding=x.base.publish_json(tmp_path,key+'.json',value);extra_inputs[key]=binding;return binding
    def durable_final():
        # Merely reaching loopcounter270 cannot satisfy these disk/tree proofs.
        cp=torch.load(root/'FINAL270.pt',weights_only=True)
        receipt=json.loads((root/'FINAL270_RECEIPT.json').read_text())
        assert train.checkpoint_proof(cp)==receipt['proof'] and cp['position']['logical_cursor']==270
    def load_score(fold,*,population,shared_provider):
        durable_final();assert population=='score' and shared_provider is provider
        decoded.append('state_SCORE');return scorectx
    monkeypatch.setattr(x.data,'load_context',load_score)
    document('conditional_score_certificate',{'array_headers':{}})
    extra_inputs['conditional_score_arrays']=ref(tmp_path/'conditional_SCORE.npz')
    document('event_certificate',{'array_headers':{}})
    extra_inputs['events_arrays']=ref(tmp_path/'events.npz');extra_inputs['episode_arrays']=ref(tmp_path/'episodes.npz')
    document('episode_result',{'context':{'episode_contract':{},'episode_identity':{},'legs_sha256':'a'*64},
        'private_arrays':{'EPISODE_CONTEXT':{'array_headers':{'legs':{'shape':[3]}}}}})
    fixed={'payloads':{}};packets={extra_inputs['conditional_score_arrays']['path']:st,
        extra_inputs['events_arrays']['path']:{'events':True},extra_inputs['episode_arrays']['path']:{'legs':np.zeros(3)}}
    for name in x.SCI_CONTROLS:
        outer={'array_headers':{},'model_name':name}
        if name=='lightgbm_side':outer={'metadata':outer}
        document('sci_'+name+'_result',{'SCORE_predictions':outer,
            'whole_FIT_metrics'if name=='lightgbm_side'else'curves':{'original_control':name}})
        extra_inputs['control_'+name]=ref(tmp_path/(name+'.npz'));packets[extra_inputs['control_'+name]['path']]={'actual_control':name}
        fixed['payloads']['prediction_'+name]={'headers_path':['SCORE_predictions']+(['metadata']if name=='lightgbm_side'else[])+['array_headers']}
    document('fixed_control_readout_plan',fixed)
    def decode(binding,headers):
        durable_final();decoded.append(binding['path']);return packets[binding['path']]
    monkeypatch.setattr(x,'decode_npz',decode)
    # Only the pure numerical report is stubbed; actual SCORE-context/packet
    # and six-model adapter paths execute under the durable-checkpoint spies.
    def review(**kwargs):
        durable_final();assert kwargs['model_names']==('native_full_direction',*x.SCI_CONTROLS)
        assert kwargs['predictions']['native_full_direction']['conditional_side_logits'].dtype==np.float32
        order.append('diagnostics');return {'fixed_quantiles':kwargs['path_summary_quantiles']}
    monkeypatch.setattr(evidence,'review_conditional_direction_outputs',review)
    schedule={'passes':2,'batch_rows':96,'batches_per_pass':135,'logical_batches':270,'update_flags':[True]*270,
        'tail_rows':63,'FIT_evaluation_after_updates':[135,270],'readout_batch_rows':96,'checkpoint_after_updates':[256,270]}
    p={'factory':factory,'metadata':base_plan['metadata'],'recipe':recipe,'schedule':schedule,'contact_at_update':2,
        'path_summary_quantiles':[0.,.5,.9,.95,.99,1.],
        'inputs':{**base_plan['inputs'],'model_schema':ref(tmp_path/'schema.json'),'factory_reference':ref(tmp_path/'factory.json'),
            'initial_score':ref(tmp_path/'initial.json'),'fit_active_rows':ref(tmp_path/'FIT_ACTIVE.npz')},
        'limits':{'model_constructions':1,'NN_forwards':2481,'provider_packet_gathers':2481,'forward_rows':237893,
            'optimizer_constructions':1,'optimizer_updates':270,'backward_calls':270,'normalization_fits':0,
            'raw_feature_materializations':0,'SCORE_rows':70881,'TEST_rows':0,'checkpoint_writes':2,'checkpoint_readbacks':2,
            'checkpoint_loads':0,'model_restores':0,'frozen_prediction_packet_loads':5,'model_fits':1}}
    p['inputs'].update(extra_inputs,fold_manifest=ref(tmp_path/'fold.json'))
    p['metadata'].update(SCORE_rows=70881,SCORE_issue_ns_sha256=x.base.digest(st['issue_ns']),SCORE_source_rows_sha256=x.base.digest(st['source_rows']))
    # These metadata documents are consumed only after the durable final.
    for key in ('task_contract','fit_prior'):
        p['inputs'][key]=x.base.publish_json(tmp_path,key+'_actual.json',{})
    result=x.scientific(p,ref(tmp_path/'SCI_PLAN.json'),root)
    assert result['counts']==p['limits'] and result['feature_archive_decodes']==1
    assert result['frozen_prediction_packet_loads']==5
    assert [v['label']for v in result['allocator_phase_releases']]==['TRAIN_TO_FIT_PASS001','FIT_PASS001_TO_TRAIN','TRAIN_TO_FIT_PASS002','FIT_PASS002_TO_FINAL_SCORE','FINAL_SCORE_TO_OUTPUT_DIAGNOSTICS']
    assert order==['contact','diagnostics'] and not result['qualification_weights_loaded']
    assert decoded==['state_SCORE',extra_inputs['conditional_score_arrays']['path'],extra_inputs['events_arrays']['path'],
        extra_inputs['episode_arrays']['path'],*[extra_inputs['control_'+k]['path']for k in x.SCI_CONTROLS]]
    assert list(result['checkpoints'])==['CURSOR256','FINAL270']
    assert [v['rows']for v in result['training_timing']].count(63)==2
    for cursor,name in ((256,'CURSOR256'),(270,'FINAL270')):
        cp=torch.load(root/(name+'.pt'),weights_only=True)
        assert len(cp['steps'])==cursor and cp['position']['logical_cursor']==cursor
        assert cp['optimizer_parameter_names']==factory['optimizer_parameter_names']
        assert train.checkpoint_proof(cp)==json.loads((root/(name+'_RECEIPT.json')).read_text())['proof']
    final=torch.load(root/'FINAL270.pt',weights_only=True)
    assert final['position']['completed_passes']==2 and final['position']['next_batch_in_pass']==0
    assert x._qualification_outside(models[-1])['frozen_parameters_sha256']==factory['outside']['frozen_parameters_sha256']
    for name in ('FIT_PASS001','FIT_PASS002','SCORE_PREDICTIONS'):
        report=json.loads((root/(name+'_SCORE.json')).read_text())
        assert report['state_RNG_modes_buffers_preserved']
    assert not torch.cuda.is_initialized()


def fake_scientific_run(monkeypatch,tmp_path,preflight=False):
    import gx1.contracts.gx1_capped_execution_v1 as capped
    p,b,order=fake_qualification_run(monkeypatch,tmp_path,'initial',preflight)
    p['execution']['internal_seconds']=2070
    monkeypatch.setattr(capped,'require_full_direction_cuda_scientific_execution',lambda **kwargs:order.append('SCI_guard')or{
        'bound_metadata':{'plan':b,'policy':ref('/policy.json'),'plan_value':p,'payload_guard':{'denied_attempts':0},'preflight':preflight}})
    return p,b,order


def test_scientific_preflight_and_guard_failure_before_model_or_claim(monkeypatch,tmp_path):
    import gx1.contracts.gx1_capped_execution_v1 as capped
    p,b,order=fake_scientific_run(monkeypatch,tmp_path,True)
    monkeypatch.setattr(x,'scientific',lambda *a:pytest.fail('SCI preflight entered worker'))
    r=x.run_scientific(Path(b['path']),b['sha256'],preflight=True)
    assert r['status']=='PREFLIGHT_SCI_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL' and order==['SCI_guard']
    assert not Path(p['output_root']).exists()
    def denied(**kwargs):raise RuntimeError('SCI signed power proof rejected')
    monkeypatch.setattr(capped,'require_full_direction_cuda_scientific_execution',denied)
    with pytest.raises(RuntimeError,match='SCI signed power'):x.run_scientific(Path(b['path']),b['sha256'])
    assert not Path(p['output_root']).exists()


def test_scientific_lifecycle_success_and_consumed_failure(monkeypatch,tmp_path):
    p,b,order=fake_scientific_run(monkeypatch,tmp_path)
    monkeypatch.setattr(x,'scientific',lambda *a:order.append('worker')or{'complete':True})
    r=x.run_scientific(Path(b['path']),b['sha256'])
    assert r['status']=='COMPLETE' and order==['SCI_guard','worker']
    p,b,order=fake_scientific_run(monkeypatch,tmp_path/'second');Path(p['output_root']).parent.mkdir()
    def failed(*a):raise RuntimeError('SCI diagnosis failed')
    monkeypatch.setattr(x,'scientific',failed)
    with pytest.raises(RuntimeError,match='SCI diagnosis failed'):x.run_scientific(Path(b['path']),b['sha256'])
    assert json.loads((Path(p['output_root'])/'TERMINAL.json').read_text())['status']=='FAILED_CONSUMED'
    assert not (Path(p['output_root'])/'RESULT.json').exists()


def test_scientific_diagnostic_call_keeps_six_real_names_and_historical_aggregates(monkeypatch,tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    inputs={k:ref(tmp_path/(k+'.json'))for k in ('event_certificate','episode_result','conditional_score_certificate','task_contract','fit_prior','fixed_control_readout_plan')}
    inputs.update(events_arrays=ref(tmp_path/'events.npz'),episode_arrays=ref(tmp_path/'episodes.npz'))
    episode={'context':{'episode_contract':{'id':'contract'},'episode_identity':{'id':'identity'},'legs_sha256':'b'*64},
        'private_arrays':{'EPISODE_CONTEXT':{'array_headers':{'legs':{'shape':[3]}}}}}
    docs={inputs['episode_result']['path']:episode,inputs['event_certificate']['path']:{'array_headers':{'events':{}}}}
    fixed={'payloads':{}};markers={};historical={}
    for name in x.SCI_CONTROLS:
        headers={'marker':name};outer={'array_headers':headers,'marker':name}
        if name=='lightgbm_side':outer={'metadata':outer}
        value={'SCORE_predictions':outer}
        value['whole_FIT_metrics'if name=='lightgbm_side'else'curves']={'historical_control':name}
        inputs['sci_'+name+'_result']=ref(tmp_path/(name+'_result.json'));docs[inputs['sci_'+name+'_result']['path']]=value
        inputs['control_'+name]=ref(tmp_path/(name+'.npz'));markers[inputs['control_'+name]['path']]={'actual_packet':name}
        fixed['payloads']['prediction_'+name]={'headers_path':['SCORE_predictions']+(['metadata']if name=='lightgbm_side'else[])+['array_headers']}
        historical[name]={'whole_FIT_metrics'if name=='lightgbm_side'else'curves':{'historical_control':name}}
    docs[inputs['fixed_control_readout_plan']['path']]=fixed
    for k in ('conditional_score_certificate','task_contract','fit_prior'):docs[inputs[k]['path']]={k:True}
    monkeypatch.setattr(x.base,'read',lambda v:docs[v['path']])
    loaded=[]
    def decode(v,h):
        loaded.append(v['path'])
        if v==inputs['episode_arrays']:return {'legs':np.zeros(3)}
        return markers.get(v['path'],{'events':True})
    monkeypatch.setattr(x,'decode_npz',decode)
    captured={}
    def review(**kwargs):captured.update(kwargs);return {'models':list(kwargs['model_names'])}
    monkeypatch.setattr(evidence,'review_conditional_direction_outputs',review)
    p={'inputs':inputs,'metadata':{'SCORE_rows':70881},'path_summary_quantiles':[0.,.5,.9,.95,.99,1.]}
    target={'target':True};native={'conditional_side_logits':np.zeros((2,1),np.float32)};meta={'native_metadata':True};fit={'native_current':True};counts={'frozen_prediction_packet_loads':0}
    result=x.scientific_diagnostics(p,target,native,meta,fit,counts)
    assert result['models']==['native_full_direction',*x.SCI_CONTROLS]
    assert captured['predictions']['native_full_direction'] is native and captured['prediction_metadata']['native_full_direction'] is meta
    assert captured['fit_aggregates']['native_full_direction'] is fit
    assert all(captured['fit_aggregates'][k]==historical[k]for k in x.SCI_CONTROLS)
    assert all(captured['predictions'][k]['actual_packet']==k for k in x.SCI_CONTROLS)
    assert counts['frozen_prediction_packet_loads']==5 and len(loaded)==7
    assert captured['path_summary_quantiles']==[0.,.5,.9,.95,.99,1.]


def test_actual_scientific_builder_preserves_requested_identity_through_all_controls(monkeypatch,tmp_path):
    """Exercise the builder, then the real guard identity checks before publish."""
    import sys
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts import gx1_capped_execution_v1 as capped
    docs={};bindings=[]
    def binding(key,value=None,suffix='.json'):
        r=ref(tmp_path/(key+suffix));bindings.append(r)
        if value is not None:docs[r['path']]=value
        return r
    def read(r):return docs[r['path']]
    original={k:binding(k)for k in (*x.PAYLOAD_KEYS,'normalization','source_snapshot','fit_prior','task_contract','procedure','targets_result','fold_manifest')}
    for role in ('features','targets'):
        for label in ('SOURCE','FINAL'):original[role+'_'+label+'_manifest']=binding(role+'_'+label+'_manifest',{'files':[]})
    contract={'contract_sha256':'d'*64};facts={'model_contract':contract,'FIT_rows':70579,'known_SIDE_rows':12927,'FIT_issue_ns_sha256':'b'*64}
    arrays=binding('state_SCORE',suffix='.npz');state_cert=binding('state_SCORE_cert',{'arrays':arrays,'population_role':'SCORE'})
    fold={'score':{'arrays':arrays,'certificate':state_cert,'rows':70881,'issue_ns_sha256':'c'*64,'source_rows_sha256':'e'*64,'upper_ns':1672531200000000000}}
    docs[original['fold_manifest']['path']]=fold
    model_schema=binding('model_schema');conditional_arrays=binding('conditional_SCORE',suffix='.npz')
    event_arrays=binding('events',suffix='.npz');episode_arrays=binding('episodes',suffix='.npz')
    levels={'original':'levels'};dataset={'original':'dataset'}
    conditional_cert=binding('conditional_SCORE_cert',{'fold_id':'F1','population_role':'SCORE','arrays':conditional_arrays,
        'rows':70881,'issue_ns_sha256':'c'*64,'source_rows_sha256':'e'*64,'normalization':original['normalization'],
        'source_snapshot':original['source_snapshot'],'task_contract':original['task_contract'],'fit_class_prior':original['fit_prior'],
        'model_schema':model_schema,'upper_ns':fold['score']['upper_ns'],'source_event_arrays':event_arrays,'levels':levels,'source_dataset':dataset})
    docs[original['targets_result']['path']]={'outputs':{'score':{'arrays':conditional_arrays,'certificate':conditional_cert}},'model_schema':model_schema}
    docs[original['task_contract']['path']]={'source_FIT_levels':levels}
    event_cert=binding('event_cert',{'arrays':event_arrays,'fold_id':'F1','population_role':'SCORE','rows':70881,
        'upper_ns':fold['score']['upper_ns'],'levels':levels,'source_dataset':dataset})
    factory_ref=binding('factory',{'model_contract':contract,'FIT_rows':70579,'FIT_issue_ns_sha256':'b'*64})
    initial_score=binding('initial_score')
    recipe={'train_batch_rows':96,'passes':2,'checkpoint_every_optimizer_updates':256,'scheduler':None}
    docs[original['procedure']['path']]={'recipe':recipe}
    parents={role:{k:binding(role+'_'+k)for k in (*x.ancestry.PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest')}for role in x.SCI_PARENTS}
    old={role:{'plan':{'inputs':original,'metadata':{'model_contract':contract}},'result':{}}for role in x.SCI_PARENTS}
    old['initial']['result']={'factory_reference':factory_ref,'initial_score':initial_score}
    old['episodes']['result']={'context':{'episode_identity':{'fold_id':'F1','population_role':'SCORE','read_end_exclusive_ns':fold['score']['upper_ns']}},
        'private_arrays':{'EPISODE_CONTEXT':{'arrays':episode_arrays}}}
    fixed={'inputs':{'events':event_arrays,'episodes':episode_arrays,'event_cert':event_cert},'model_results':{},
        'documents':{'event_certificate':'event_cert'},'payloads':{'events':{'input_key':'events'},'episode_context':{'input_key':'episodes'}}}
    for control in x.SCI_CONTROLS:
        packet=binding(control+'_packet',suffix='.npz')
        header={'conditional_side_logits':{'shape':[70881,1]},'conditional_side_prediction_valid':{'shape':[70881,1]},
            'issue_ns':{'sha256':'c'*64},'source_rows':{'sha256':'e'*64}}
        meta={'task_contract':original['task_contract'],'model_schema':model_schema,'array_headers':header,
            'FIT_CLASS_PRIOR'if control=='lightgbm_side'else'fit_class_prior':original['fit_prior']}
        old[control]['result']={'SCORE_predictions':{'arrays':packet,**({'metadata':meta}if control=='lightgbm_side'else meta)}}
        fixed['inputs'][control+'_result']=parents[control]['result'];fixed['inputs'][control+'_packet']=packet
        fixed['model_results'][control]=control+'_result'
        fixed['payloads']['prediction_'+control]={'input_key':control+'_packet','arrays_path':['SCORE_predictions','arrays'],
            'headers_path':['SCORE_predictions']+(['metadata']if control=='lightgbm_side'else[])+['array_headers']}
    readout=binding('readout002',fixed)
    accepted={'status':'TECHNICAL_INITIAL_GRADIENT_AND_GENUINE_FULL10_COLD_PASS_NO_SCI_FIT','scientific_fit_executed':False,
        'model_contract_sha256':'d'*64,'jobs':{},'INITIAL':{'factory_reference':factory_ref,'initial_score':initial_score,'setup_seconds':16.,'elapsed_seconds':278.},
        'WARM':{'timing':[{'seconds':2.9},{'seconds':1.5}]},'COLD':{'timing':[{'seconds':2.8}]}}
    for role in ('initial','warm','cold'):
        accepted['jobs'][role]={k:parents[role][k]for k in ('plan','claim','result','terminal')}
        accepted['jobs'][role].update({label+'_backup':{k:parents[role][label+'_'+k]for k in ('receipt','manifest')}for label in ('SOURCE','FINAL')})
    acceptance=binding('acceptance',accepted)
    policy=tmp_path/'policy.json';policy.write_text(json.dumps({'current_work':{x.WORK_KEY:{'next_candidate':{'qualification_acceptance':acceptance}}},
        'direction_path_readout_20261203_002':{'plan':readout}}))
    monkeypatch.setattr(x.base,'POLICY',policy);monkeypatch.setattr(x.base,'read',read)
    head='f'*40;monkeypatch.setattr(x.base,'git',lambda *args:head)
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None)
    extra={'sci_'+role+'_'+k:v for role,p in parents.items()for k,v in p.items()}
    pairs={(v['path'],v['sha256'])for v in bindings}
    monkeypatch.setattr(x,'_scientific_parent_proof',lambda _: (extra,old,pairs,'a'*64))
    monkeypatch.setattr(x,'planning_inputs',lambda:{'inputs':original,'parents':{},'architecture':{},'seed':20260911})
    monkeypatch.setattr(x,'metadata',lambda *args:facts)
    monkeypatch.setattr(x,'payload_stat',lambda _:{'size':1})
    requested='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_002'
    plan=x.build_scientific_plan(name=requested,source_owners={},runtime={'source_commit':head},parents=parents,acceptance=acceptance)
    root=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')/requested
    assert plan['name']==requested and plan['stage']==requested.lower() and plan['output_root']==str(root)
    assert all('control_'+name in plan['inputs']for name in x.SCI_CONTROLS)
    # Actual guard contract over the actual builder value: no plan file, claim,
    # CUDA/hardware call, or numerical worker is created by this metadata test.
    path=root.parent/(requested+'_PLAN.json');plan_ref=ref(path)
    monkeypatch.setattr(sys,'argv',[str(x.base.REPO/x.SELF_PATH),'--plan-json',str(path),'--plan-sha256',plan_ref['sha256'],'--preflight'])
    monkeypatch.setattr(sys,'executable',str(x.base.REPO/'.venv/bin/python'))
    monkeypatch.setattr(x,'inspect_scientific',lambda *a,**k:{'plan':plan_ref,'plan_value':plan,'output_root':str(root),'preflight':True})
    monkeypatch.setattr(capped,'_full_direction_cuda_scientific_environment',lambda *a:{'synthetic_environment':True})
    monkeypatch.setattr(capped,'_native_ta_accuracy_bias_evaluation_power_proof',lambda _:{'synthetic_power':True})
    proof=capped.require_full_direction_cuda_scientific_execution(plan_sha256=plan_ref['sha256'])
    assert proof['preflight'] and not proof['scientific_fit_authority_granted']
    plan['stage']='lightgbm_side'
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_SCIENTIFIC_PLAN'):
        capped.require_full_direction_cuda_scientific_execution(plan_sha256=plan_ref['sha256'])


# Relative-path FIT-data checks use metadata or tiny synthetic archives only.
def relative_metadata_fixture(monkeypatch, tmp_path):
    head = 'f' * 40
    event = {k: ref('/synthetic/events_' + k + '.json') for k in
        ('plan', 'claim', 'result', 'terminal')}
    event.update({label + '_backup': {k: ref('/synthetic/' + label + '_' + k + '.json')
        for k in ('receipt', 'manifest')} for label in ('SOURCE', 'FINAL')})
    event['SOURCE_backup_verified'] = True
    schema_ref = ref('/synthetic/original_schema.json')
    arrays_ref = ref('/synthetic/F1_FIT_TARGETS.npz')
    cert_ref = ref('/synthetic/F1_FIT_CERTIFICATE.json')
    shapes = {'issue_ns': [70579], 'source_rows': [70579],
        'regression': [70579, 35], 'regression_mask': [70579, 35],
        'regression_available_ns': [70579, 35], 'endpoint_ns': [70579, 5],
        **{k: [70579, 5] for k in ('path_observed', 'path_mature', 'scale_known')},
        **{k: [70579, 5, 2] for k in ('mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr')}}
    headers = {k: {'shape': shapes[k], 'dtype': '|b1' if k in
        ('regression_mask', 'path_observed', 'path_mature', 'scale_known') else
        '<f8' if k in ('regression', 'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr') else '<i8',
        'sha256': 'd' * 64} for k in x.RELATIVE_SOURCE_KEYS}
    cert = {'arrays': arrays_ref, 'model_schema': schema_ref, 'fold_id': 'F1', 'population_role': 'FIT',
        'rows': 70579, 'upper_ns': 1640995200000000000, 'target_contract_sha256': 'c' * 64,
        'issue_ns_sha256': 'e' * 64, 'source_rows_sha256': 'b' * 64, 'array_headers': headers}
    q = {'FIT_arrays': arrays_ref, 'FIT_certificate': cert_ref, 'FIT_rows_full_axis': 70579,
        'expected_original_known_H1_rows': 67901, 'expected_unknown_H1_rows': 2678,
        'fit_cutoff_ns': cert['upper_ns'], 'original_target_contract_sha256': cert['target_contract_sha256']}
    adopted = {'first_executable_qualification': q, 'target_unit': 'issue_causal_H1_ATR',
        'targets': {name: {'columns': columns, 'operation': 'UP_minus_DOWN', 'signed': True}
            for name, columns in (('D_MFE', [15, 18]), ('D_upperMAE', [17, 20]))}}
    policy = {'native_m5_price_path_research_20261202_001_events_001': event,
        'current_work': {x.WORK_KEY: {'native_paired_contrast_candidate': adopted}}}
    docs = {v['path']: {} for v in event.values() if isinstance(v, dict) and 'path' in v}
    docs.update({v['path']: {} for label in ('SOURCE', 'FINAL') for v in event[label + '_backup'].values()})
    docs[cert_ref['path']] = cert; docs[schema_ref['path']] = {'synthetic_metadata': True}
    manifest = {'plan': event['plan'], 'files': [event['plan']]}
    receipt = {'label': 'SOURCE', 'plan': event['plan'],
        'manifest_sha256': event['SOURCE_backup']['manifest']['sha256'], 'members_verified': 1,
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True}
    docs[event['SOURCE_backup']['manifest']['path']] = manifest
    docs[event['SOURCE_backup']['receipt']['path']] = receipt
    policy_path = tmp_path / 'relative_policy.json'; policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(x.base, 'POLICY', policy_path)
    monkeypatch.setattr(x.base, 'read', lambda r: docs[r['path']])
    monkeypatch.setattr(x.base, 'git', lambda *args: head)
    parent_calls = []
    monkeypatch.setattr(x.ancestry, 'validate_parents', lambda *args: parent_calls.append(args))
    monkeypatch.setattr(x, 'payload_stat', lambda _: {'synthetic_stat': True})
    task = {'target_unit': 'issue_causal_H1_ATR', 'contrast_source_columns': [[15, 18], [17, 20]],
        'contract_sha256': '9' * 64}
    task_calls = []
    def contract(**kwargs):
        task_calls.append(kwargs)
        return copy.deepcopy(task)
    monkeypatch.setattr(x, 'model_owner', lambda: SimpleNamespace(relative_path_fit_contract=contract))
    monkeypatch.setattr(x.data, 'load_context', lambda *a, **k: pytest.fail('FIT-data metadata loaded provider'))
    monkeypatch.setattr(x.data, 'packet', lambda *a, **k: pytest.fail('FIT-data metadata gathered features'))
    return policy, cert, docs, parent_calls, task_calls, head


def test_relative_fit_data_builder_is_metadata_only_and_binds_exact_fit_population(monkeypatch, tmp_path):
    policy, cert, docs, parents, task_calls, head = relative_metadata_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('metadata decoded an NPZ'))
    name = 'NATIVE_RELATIVE_PATH_FIT_DATA_20990101_999'
    p = x.build_relative_path_fit_data_plan(name=name, source_owners={})
    assert p['name'] == name and p['stage'] == name.lower() and p['source_commit'] == head
    assert p['kind'] == 'relative_path_fit_data' and p['execution'] == x.EXECUTION
    assert p['limits'] == {'input_npz_decodes': 1, 'input_rows': 70579, 'known_rows': 67901,
        'unknown_rows': 2678, 'target_projections': 1, 'target_statistics_fits': 1,
        'output_npz_writes': 1, 'output_npz_readbacks': 1, 'output_npz_prepublication_validations': 1, 'model_constructions': 0,
        'NN_forwards': 0, 'optimizer_constructions': 0, 'optimizer_updates': 0, 'backward_calls': 0,
        'provider_packet_gathers': 0, 'normalization_fits': 0, 'raw_feature_materializations': 0,
        'SCORE_rows': 0, 'TEST_rows': 0}
    assert {k for k, v in p['inputs'].items() if Path(v['path']).suffix == '.npz'} == {'fit_arrays'}
    assert p['metadata']['source_array_keys'] == list(x.RELATIVE_SOURCE_KEYS)
    assert p['metadata']['source_member_count'] == len(cert['array_headers'])
    assert len(parents) == len(task_calls) == 1
    assert task_calls[0]['source_certificate'] is cert and task_calls[0]['expected_known_rows'] == 67901
    assert p['target_statistics_authorized'] and not p['training_authorized']
    assert not any(p[k] for k in ('input_normalization_refit', 'scientific_fit_authorized',
        'SCORE_read_allowed', 'TEST_read_allowed', 'M1_used', 'GC_used'))
    with pytest.raises(ValueError, match='RELATIVE_DATA_NAME'):
        x.build_relative_path_fit_data_plan(name='NATIVE_RELATIVE_PATH_FIT_DATA_20990101_000', source_owners={})
    with pytest.raises(ValueError, match='RELATIVE_DATA_SOURCE'):
        x.build_relative_path_fit_data_plan(name=name, source_owners={}, source_commit='0' * 40)


@pytest.mark.parametrize('field,value', [('population_role', 'SCORE'), ('fold_id', 'F2'),
    ('rows', 70578), ('upper_ns', 1640995200000000001), ('target_contract_sha256', '0' * 64),
    ('arrays', ref('/synthetic/SCORE.npz'))])
def test_relative_original_fit_metadata_rejects_changed_population(monkeypatch, tmp_path, field, value):
    policy, cert, *_ = relative_metadata_fixture(monkeypatch, tmp_path)
    cert[field] = value
    with pytest.raises(ValueError, match='RELATIVE_FIT_ONLY_POPULATION'):
        x._relative_fit_inputs(policy)


def test_relative_original_fit_source_proof_is_required(monkeypatch, tmp_path):
    policy, cert, docs, *_ = relative_metadata_fixture(monkeypatch, tmp_path)
    event = policy['native_m5_price_path_research_20261202_001_events_001']
    docs[event['SOURCE_backup']['receipt']['path']]['independent_member_readback'] = False
    with pytest.raises(ValueError, match='RELATIVE_ORIGINAL_SOURCE'):
        x._relative_fit_inputs(policy)


def relative_inspect_fixture(monkeypatch, tmp_path, admitted):
    relative_metadata_fixture(monkeypatch, tmp_path)
    sources = {k: 'b' * 64 for k in (x.SELF_PATH, x.SELF_TEST, x.MODEL_PATH)}
    p = x.build_relative_path_fit_data_plan(name='NATIVE_RELATIVE_PATH_FIT_DATA_20990101_999', source_owners=sources)
    original, binding, policy = gate(monkeypatch, admitted)
    original['source_owners'].clear(); original['source_owners'].update(sources)
    stage = p['stage']; g = policy.pop('probe'); policy[stage] = g
    policy['current_work'][x.WORK_KEY].update(active_stage=stage, active_plan=binding)
    g['target_statistics_authorized'] = admitted
    old_read = x.base.read
    manifest = old_read(g['SOURCE_backup']['manifest'])
    manifest['files'] = [binding, g['source_qualification'], *[v for v in p['inputs'].values()
        if Path(v['path']).suffix == '.json'], *[{'path': str(x.base.REPO / k), 'sha256': v} for k, v in sources.items()]]
    old_read(g['SOURCE_backup']['receipt'])['members_verified'] = len(manifest['files'])
    policy_ref = ref('/synthetic/inspect_policy.json')
    monkeypatch.setattr(x.base, 'ref', lambda _: policy_ref)
    monkeypatch.setattr(x.base, 'read', lambda r: p if r == binding else policy if r == policy_ref else old_read(r))
    monkeypatch.setattr(x.base, 'sha', lambda _: 'b' * 64)
    monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current' if a == ('branch', '--show-current')
        else p['source_commit'] if a == ('rev-parse', 'HEAD') else '')
    monkeypatch.setattr(x, 'build_relative_path_fit_data_plan', lambda **kwargs: copy.deepcopy(p))
    guard_calls = []
    monkeypatch.setattr(x, 'relative_path_data_payload_guard', lambda value: guard_calls.append(value) or {'denied_attempts': 0})
    return p, binding, policy, guard_calls


@pytest.mark.parametrize('admitted', [False, True])
def test_relative_inspect_dispatch_preserves_exact_statistics_admission(monkeypatch, tmp_path, admitted):
    p, binding, policy, guards = relative_inspect_fixture(monkeypatch, tmp_path, admitted)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('inspect decoded an NPZ'))
    result = x.inspect(Path(binding['path']), binding['sha256'], admitted=admitted)
    assert result[0] is p and result[1] == binding and guards == [p]
    policy[p['stage']]['target_statistics_authorized'] = not admitted
    with pytest.raises(ValueError, match='RELATIVE_DATA_EXACT_STATISTICS_GATE'):
        x.inspect(Path(binding['path']), binding['sha256'], admitted=admitted)
    assert guards == [p]  # Rejected before installing any numerical payload guard.


def test_relative_inspect_rejects_source_change_before_guard(monkeypatch, tmp_path):
    p, binding, policy, guards = relative_inspect_fixture(monkeypatch, tmp_path, True)
    monkeypatch.setattr(x.base, 'sha', lambda _: '0' * 64)
    with pytest.raises(ValueError, match='RELATIVE_DATA_FROZEN_SOURCE'):
        x.inspect(Path(binding['path']), binding['sha256'], admitted=True)
    assert not guards


def test_relative_payload_guard_declares_only_original_fit_and_own_targets(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda p: captured.append(p) or {'denied_attempts': 0})
    p = {'inputs': {'fit_arrays': ref('/synthetic/FIT.npz'), 'source_schema': ref('/synthetic/schema.json')},
        'output_root': str(tmp_path)}
    x.relative_path_data_payload_guard(p)
    assert captured[0]['payloads'] == {k: {'input_key': k} for k in ('fit_arrays', 'own_targets')}
    assert captured[0]['inputs']['own_targets']['path'] == str(tmp_path / 'FIT_CONTRAST_TARGETS.npz')


def relative_worker_fixture(monkeypatch, tmp_path):
    source = {k: np.arange(4, dtype=np.int64) for k in x.RELATIVE_SOURCE_KEYS}
    source['unselected_member'] = np.arange(3, dtype=np.float32)
    source_path = tmp_path / 'ORIGINAL_FIT.npz'; np.savez(source_path, **source)
    source_ref = x.base.ref(source_path)
    certificate = {'array_headers': {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': x.base.digest(v)}
        for k, v in source.items()}}
    schema = {'synthetic_schema': True}; task = {'contract_sha256': 'c' * 64}
    known = np.array([True, False, True, False])
    values = np.array([[2., -3.], [np.nan, np.nan], [-4., 1.], [np.nan, np.nan]], np.float64)
    # Distinct quiet-NaN payloads catch a readback that silently fills UNKNOWN.
    values.view(np.uint64)[~np.repeat(known[:, None], 2, axis=1)] = np.array([
        0x7ff8000000000001, 0x7ff8000000000002, 0x7ff8000000000003, 0x7ff8000000000004], np.uint64)
    targets = {'issue_ns': np.arange(4, dtype=np.int64) + 10, 'source_rows': np.arange(4, dtype=np.int64) + 100,
        'contrast_atr': values, 'contrast_mask': np.repeat(known[:, None], 2, axis=1),
        'contrast_available_ns': np.where(known[:, None], np.repeat([[1000]], 2, axis=1), -1)}
    target_cert = {'array_headers': {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': x.base.digest(v)}
        for k, v in targets.items()}}
    stats = {'synthetic_statistics': True}; calls = []
    def project(**kwargs):
        assert kwargs['source_certificate'] is certificate and kwargs['source_schema'] is schema
        assert kwargs['task_contract'] is task and kwargs['max_rows'] == 4
        assert set(kwargs['source_arrays']) == set(x.RELATIVE_SOURCE_KEYS)
        assert all(np.array_equal(v, source[k]) for k, v in kwargs['source_arrays'].items())
        calls.append('projection'); return targets, target_cert
    def fit(**kwargs):
        assert kwargs == {'targets': targets, 'target_certificate': target_cert, 'task_contract': task}
        calls.append('statistics'); return stats
    monkeypatch.setattr(x, 'model_owner', lambda: SimpleNamespace(project_relative_path_fit_targets=project,
        fit_relative_path_statistics=fit))
    old_read = x.base.read
    inputs = {'fit_arrays': source_ref, 'fit_certificate': ref('/synthetic/FIT_CERTIFICATE.json'),
        'source_schema': ref('/synthetic/schema.json')}
    monkeypatch.setattr(x.base, 'read', lambda r: certificate if r == inputs['fit_certificate'] else
        schema if r == inputs['source_schema'] else old_read(r))
    for name in ('load_context', 'packet'):
        monkeypatch.setattr(x.data, name, lambda *a, **k: pytest.fail('FIT-data worker accessed provider'))
    monkeypatch.setattr(x, '_publish_qualification_npz', lambda *a, **k: pytest.fail('old NaN-unsafe helper used'))
    limits = dict.fromkeys(('input_npz_decodes', 'input_rows', 'known_rows', 'unknown_rows', 'target_projections',
        'target_statistics_fits', 'output_npz_writes', 'output_npz_readbacks', 'output_npz_prepublication_validations', 'model_constructions', 'NN_forwards',
        'optimizer_constructions', 'optimizer_updates', 'backward_calls', 'provider_packet_gathers', 'normalization_fits',
        'raw_feature_materializations', 'SCORE_rows', 'TEST_rows'), 0)
    limits.update(input_npz_decodes=1, input_rows=4, known_rows=2, unknown_rows=2, target_projections=1,
        target_statistics_fits=1, output_npz_writes=1, output_npz_readbacks=1, output_npz_prepublication_validations=1)
    plan = {'inputs': inputs, 'limits': limits, 'metadata': {'FIT_rows': 4, 'fit_cutoff_ns': 9999}, 'task_contract': task}
    root = tmp_path / 'OUTPUT'; root.mkdir()
    return plan, root, targets, target_cert, stats, calls


def test_relative_worker_projects_and_fits_once_preserving_five_arrays_and_unknown_bits(monkeypatch, tmp_path):
    p, root, targets, target_cert, stats, calls = relative_worker_fixture(monkeypatch, tmp_path)
    expected = {k: x.base.digest(v) for k, v in targets.items()}; original = x.base.ref(p['inputs']['fit_arrays']['path'])
    old_load = np.load; decoded = []
    def load(path, **kwargs):
        if isinstance(path, (str, Path)):
            decoded.append(str(path))
        return old_load(path, **kwargs)
    monkeypatch.setattr(np, 'load', load)
    result = x.relative_path_fit_data(p, ref('/synthetic/plan.json'), root)
    assert calls == ['projection', 'statistics'] and result['counts'] == p['limits']
    assert decoded == [p['inputs']['fit_arrays']['path'], str(root / 'FIT_CONTRAST_TARGETS.npz')]
    with old_load(result['FIT_contrast_arrays']['path'], allow_pickle=False) as saved:
        assert set(saved.files) == set(x.RELATIVE_OUTPUT_KEYS)
        assert all(x.base.digest(saved[k]) == expected[k] for k in saved.files)
        assert np.isnan(saved['contrast_atr'][~saved['contrast_mask']]).all()
        assert np.all(saved['contrast_available_ns'][~saved['contrast_mask']] == -1)
    assert original == x.base.ref(p['inputs']['fit_arrays']['path'])
    for key, value in (('task_contract', p['task_contract']), ('FIT_target_certificate', target_cert), ('FIT_statistics', stats)):
        assert x.base.read(result[key]) == value and x.base.ref(result[key]['path']) == result[key]
    proof = x.base.read(result['full_axis_proof'])
    assert proof['arrays'] == result['FIT_contrast_arrays'] and proof['statistics'] == result['FIT_statistics']
    assert proof['target_certificate'] == result['FIT_target_certificate'] and proof['task_contract'] == result['task_contract']
    assert proof['source_arrays'] == original and proof['known_rows'] == proof['unknown_rows'] == 2
    assert proof['common_known_mask_sha256'] == x.base.digest(targets['contrast_mask'][:, 0])
    assert result['SCORE_payloads_decoded'] == result['TEST_payloads_decoded'] == 0
    assert not result['NN_model_authority'] and not result['scientific_fit_authorized'] and not result['CUDA_initialized']


@pytest.mark.parametrize('failure', ['mask', 'cohort', 'digest'])
def test_relative_bad_projection(monkeypatch, tmp_path, failure):
    p, root, targets, certificate, stats, calls = relative_worker_fixture(monkeypatch, tmp_path)
    if failure == 'mask':
        targets['contrast_mask'][0, 1] = False; reason = 'RELATIVE_DATA_COMMON_MASK'
    elif failure == 'cohort':
        p['limits']['known_rows'] = 3; reason = 'RELATIVE_DATA_ACTUAL_COHORT_BEFORE_FIT'
    else:
        certificate['array_headers']['contrast_atr']['sha256'] = '0' * 64; reason = 'NPZ_PREPUBLICATION_BYTES:contrast_atr'
    with pytest.raises(ValueError, match=reason):
        x.relative_path_fit_data(p, ref('/synthetic/plan.json'), root)
    assert calls == (['projection', 'statistics'] if failure == 'digest' else ['projection'])
    assert not (root / 'FIT_CONTRAST_STATS.json').exists()
    assert not (root / 'FIT_CONTRAST_TARGETS.npz').exists()


@pytest.mark.parametrize('kind', ['relative_path_fit_data', 'relative_path_fit_diagnostic', 'fit_mtf_target_audit', 'h4_preference_fit_data'])
def test_relative_cpu_run_dispatch_preflight_and_model_prohibition(monkeypatch, tmp_path, kind):
    p, binding = fake_run(monkeypatch, tmp_path); p['kind'] = kind
    calls = []
    def worker(plan, plan_ref, root):
        assert plan is p and plan_ref == binding and (root / 'CLAIM.json').is_file()
        calls.append('data'); return {'complete': True, 'target_statistics_fits': 1}
    monkeypatch.setattr(x, kind, worker)
    monkeypatch.setattr(x, 'probe', lambda _: pytest.fail('relative data dispatched conditional model probe'))
    assert x.run(Path(binding['path']), binding['sha256'], preflight=True)['status'].startswith('PREFLIGHT_PASS')
    assert not calls and not Path(p['output_root']).exists()
    assert x.run(Path(binding['path']), binding['sha256'])['status'] == 'COMPLETE' and calls == ['data']
    p['output_root'] = str(tmp_path / 'FORBIDDEN_MODEL')
    monkeypatch.setattr(x, kind, lambda *args: torch.nn.Linear(1, 1))
    with pytest.raises(RuntimeError, match='RELATIVE_DATA_MODEL_FORBIDDEN'):
        x.run(Path(binding['path']), binding['sha256'])
    assert json.loads((Path(p['output_root']) / 'TERMINAL.json').read_text())['status'] == 'FAILED_CONSUMED'
    assert not (Path(p['output_root']) / 'RESULT.json').exists()


def test_strict_npz_bytes_accepts_unknown_payload_bits_and_returns_exact_archive_sha():
    import hashlib, io
    values = np.array([0x7ff8000000000001, 0x7ff8000000000002], dtype=np.uint64).view(np.float64)
    arrays = {'unknown': values}
    headers = {'unknown': {'shape': [2], 'dtype': '<f8', 'sha256': x.base.digest(values)}}
    stream = io.BytesIO(); np.savez_compressed(stream, **arrays); raw = stream.getvalue()
    assert x._strict_npz_bytes(raw, headers) == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize('field,value', [('shape', [3]), ('dtype', '<f4'), ('sha256', '0' * 64)])
def test_strict_npz_bytes_rejects_mismatched_serialized_headers(field, value):
    import io
    values = np.arange(2, dtype=np.int64)
    headers = {'rows': {'shape': [2], 'dtype': '<i8', 'sha256': x.base.digest(values)}}
    headers['rows'][field] = value
    stream = io.BytesIO(); np.savez_compressed(stream, rows=values)
    with pytest.raises(ValueError, match='NPZ_PREPUBLICATION_BYTES:rows'):
        x._strict_npz_bytes(stream.getvalue(), headers)
    with pytest.raises(ValueError, match='NPZ_PREPUBLICATION_NAMES'):
        x._strict_npz_bytes(stream.getvalue(), {})


@pytest.mark.parametrize('producer', ['relative', 'qualification'])
def test_npz_producers_validate_serialized_bytes_before_final_publication(monkeypatch, tmp_path, producer):
    from gx1.contracts import immutable_event_authority_v1 as authority
    qualification_publish = x._publish_qualification_npz
    if producer == 'relative':
        p, root, *_ = relative_worker_fixture(monkeypatch, tmp_path)
        final = root / 'FIT_CONTRAST_TARGETS.npz'
        publish = lambda: x.relative_path_fit_data(p, ref('/synthetic/plan.json'), root)
    else:
        final = tmp_path / 'QUALIFICATION.npz'
        publish = lambda: qualification_publish(tmp_path, final.name, {'rows': np.arange(2, dtype=np.int64)})
    events = []; strict = x._strict_npz_bytes; durable_publish = authority._publish_bytes
    def check(raw, headers):
        assert not final.exists()
        result = strict(raw, headers); events.append('validated')
        return result
    def durable(path, raw):
        if Path(path) == final:
            assert events == ['validated'] and not final.exists()
            events.append('published')
        return durable_publish(path, raw)
    monkeypatch.setattr(x, '_strict_npz_bytes', check)
    monkeypatch.setattr(authority, '_publish_bytes', durable)
    publish()
    assert events == ['validated', 'published'] and final.is_file()


@pytest.mark.parametrize('producer', ['relative', 'qualification'])
def test_npz_producers_reject_corrupt_serialization_before_final_path_exists(monkeypatch, tmp_path, producer):
    qualification_publish = x._publish_qualification_npz
    if producer == 'relative':
        p, root, *_ = relative_worker_fixture(monkeypatch, tmp_path)
        final = root / 'FIT_CONTRAST_TARGETS.npz'
        publish = lambda: x.relative_path_fit_data(p, ref('/synthetic/plan.json'), root)
    else:
        final = tmp_path / 'QUALIFICATION.npz'
        publish = lambda: qualification_publish(tmp_path, final.name, {'rows': np.arange(2, dtype=np.int64)})
    monkeypatch.setattr(np, 'savez_compressed', lambda stream, **kwargs: stream.write(b'corrupt synthetic archive'))
    with pytest.raises(ValueError):
        publish()
    assert not final.exists()


# Own two-mean INITIAL: synthetic packets only, no genuine payload/model/CUDA.
def relative_initial_targets():
    known = np.array([False, True, True, False, True, True, True])
    issues = np.arange(7, dtype=np.int64) * 300_000_000_000
    values = np.array([[np.nan, np.nan], [-2., .2], [3., -.7], [np.nan, np.nan], [1., 1.1], [0., -.4], [-1., .8]], np.float64)
    return {'issue_ns': issues, 'source_rows': np.arange(7, dtype=np.int64) + 100,
        'contrast_atr': values, 'contrast_mask': np.repeat(known[:, None], 2, axis=1),
        'contrast_available_ns': np.where(known[:, None], np.repeat((issues + 1)[:, None], 2, axis=1), -1).astype(np.int64)}


def relative_initial_certificate(target):
    active = np.flatnonzero(target['contrast_mask'][:, 0]).astype(np.int64)
    return {'rows': len(target['issue_ns']), 'known_rows': len(active), 'unknown_rows': len(target['issue_ns']) - len(active),
        'fit_cutoff_ns': 10**16, 'common_known_mask_sha256': x.base.digest(target['contrast_mask'][:, 0]),
        'active_FIT_rows_sha256': x.base.digest(active), 'active_FIT_issue_ns_sha256': x.base.digest(target['issue_ns'][active]),
        'active_FIT_source_rows_sha256': x.base.digest(target['source_rows'][active]),
        'array_headers': {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': x.base.digest(v)} for k, v in target.items()}}


def test_relative_prepare_uses_own_common_positions_and_full_native_fit_context(monkeypatch, tmp_path):
    target = relative_initial_targets(); cert = relative_initial_certificate(target); stats = {'own_statistics': True}
    path = tmp_path / 'OWN.npz'; np.savez_compressed(path, **target)
    inputs = {'fold_manifest': ref('/fold.json'), 'relative_fit_arrays': x.base.ref(path),
        'relative_fit_certificate': ref('/cert.json'), 'relative_fit_statistics': ref('/stats.json')}
    binding = {'unchanged_input_identity': True}
    ctx = {'rows': 7, 'truth': {'issue_ns': target['issue_ns']}, 'source_rows': target['source_rows'],
        'normalization': {}, 'input_binding': binding, 'provider': SimpleNamespace(input_binding=lambda _: binding)}
    calls = []
    monkeypatch.setattr(x.data, 'load_context', lambda value, **kw: calls.append((value, kw)) or ctx)
    monkeypatch.setattr(x.base, 'read', lambda value: cert if value == inputs['relative_fit_certificate'] else stats)
    for name in ('prepare', 'planning_inputs'):
        monkeypatch.setattr(x, name, lambda *a: pytest.fail('old SIDE population used'))
    actual = x._relative_prepare({'inputs': inputs})
    assert calls == [(inputs['fold_manifest'], {'population': 'fit'})]
    assert actual[0] is ctx and actual[2] is cert and actual[3] is stats
    assert actual[-1].tolist() == [1, 2, 4, 5, 6]
    ctx['source_rows'] = ctx['source_rows'] + 1
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_ACTUAL_INPUT_JOIN'):
        x._relative_prepare({'inputs': inputs})


@pytest.mark.parametrize('mutation', ['mask', 'unknown', 'maturity', 'dtype'])
def test_relative_prepare_rejects_mask_unknown_maturity_and_dtype(monkeypatch, mutation):
    target = relative_initial_targets(); cert = relative_initial_certificate(target)
    ctx = {'rows': 7, 'truth': {'issue_ns': target['issue_ns']}, 'source_rows': target['source_rows'],
        'normalization': {}, 'input_binding': {}, 'provider': SimpleNamespace(input_binding=lambda _: {})}
    if mutation == 'mask': target['contrast_mask'][1, 1] = False
    elif mutation == 'unknown': target['contrast_atr'][0, 0] = 0
    elif mutation == 'maturity': target['contrast_available_ns'][1] = cert['fit_cutoff_ns']
    else: target['contrast_atr'] = target['contrast_atr'].astype(np.float32)
    monkeypatch.setattr(x.data, 'load_context', lambda *a, **kw: ctx)
    monkeypatch.setattr(x, 'decode_npz', lambda *a: target)
    monkeypatch.setattr(x.base, 'read', lambda _: cert)
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_(OWN_KNOWN_SAMPLER|TARGET_DTYPE_UNKNOWN_MATURITY)'):
        x._relative_prepare({'inputs': {k: ref('/' + k + '.json') for k in
            ('fold_manifest', 'relative_fit_arrays', 'relative_fit_certificate', 'relative_fit_statistics')}})


def relative_initial_fixture(monkeypatch, tmp_path):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    target = relative_initial_targets(); cert = relative_initial_certificate(target)
    spec = {'contract_sha256': 'c' * 64, 'target_names': ['D_MFE', 'D_upperMAE'],
        'initial_mean_atr_float32': np.asarray([-.03283978064390064, .008459943614538473], dtype=np.float32).astype(float).tolist(),
        'fit_rms_atr_float64': [.9111291711954399, .37739169465347644]}
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.backbone = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Dropout(.2))
            self.readout = torch.nn.Linear(3, 2); self.register_buffer('nonpersistent', torch.arange(2.), persistent=False)
            with torch.no_grad():
                self.readout.weight.zero_(); self.readout.bias.copy_(torch.tensor(spec['initial_mean_atr_float32']))
            self.research_objective = spec
        def trainable_named_parameters(self): return tuple(self.named_parameters())
        def forward(self, seq_x):
            z = self.readout(self.backbone(seq_x))
            return {'relative_path_mean_atr': z, 'relative_path_prediction_valid': torch.ones_like(z, dtype=torch.bool)}
    model = Tiny(); model.backbone[1].eval(); ctx = {'rows': 7}; active = np.flatnonzero(target['contrast_mask'][:, 0])
    monkeypatch.setattr(x, '_relative_qualification_model', lambda _: (model, ctx, target, cert, {}, active, {}, 0.))
    monkeypatch.setattr(x, 'cuda_state', x.cpu_state)
    monkeypatch.setattr(x.data, 'packet', lambda ctx, take: {'features': {'seq_x': torch.ones(len(take), 2)}})
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: [])
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 0)
    limits = {'model_constructions': 1, 'NN_forwards': 4, 'provider_packet_gathers': 4, 'forward_rows': 7,
        'optimizer_constructions': 0, 'optimizer_updates': 0, 'backward_calls': 0, 'normalization_fits': 0,
        'target_statistics_fits': 0, 'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'checkpoint_writes': 1, 'checkpoint_readbacks': 1, 'checkpoint_loads': 0, 'model_restores': 1}
    plan = {'role': 'initial', 'model_function': x.RELATIVE_MODEL_FUNCTION, 'limits': limits,
        'metadata': {'forward_batch_rows': [1, 2]}, 'inputs': {k: ref(tmp_path / (k + '.json')) for k in
            ('normalization', 'task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')}}
    return plan, model, target, cert


def test_relative_initial_actual_means_global_f64_scores_own_capsule_and_nonmutation(monkeypatch, tmp_path):
    p, model, target, cert = relative_initial_fixture(monkeypatch, tmp_path)
    def forbidden(*a, **kw): pytest.fail('INITIAL optimizer or backward')
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', forbidden); monkeypatch.setattr(torch.Tensor, 'backward', forbidden)
    result = x.relative_qualification_initial(p, ref('/own_plan.json'), tmp_path)
    assert result['counts'] == p['limits'] and result['whole_state_before'] == result['whole_state_after']
    with np.load(tmp_path / 'INITIAL_MEANS.npz') as z:
        expected = np.broadcast_to(np.asarray(model.research_objective['initial_mean_atr_float32'], np.float32), (7, 2))
        assert np.array_equal(z['relative_path_mean_atr'], expected) and z['relative_path_prediction_valid'].all()
        assert np.array_equal(z['source_rows'], target['source_rows'])
    score = x.base.read(result['initial_score']); metrics = score['metrics']; known = target['contrast_mask'][:, 0]
    squared = (expected[known].astype(np.float64) - target['contrast_atr'][known])**2
    np.testing.assert_allclose(metrics['raw_ATR_MSE_per_target'], squared.mean(axis=0), rtol=1e-15)
    normalized = squared / np.asarray(model.research_objective['fit_rms_atr_float64'])**2
    np.testing.assert_allclose(metrics['normalized_MSE_per_target'], normalized.mean(axis=0), rtol=1e-15)
    assert metrics['equal_mean_normalized_MSE'] == pytest.approx(normalized.mean())
    assert metrics['known_counts'] == [5, 5] and [v['rows'] for v in score['batches']] == [2, 2, 2, 1]
    assert score['unknown_rows'] == 2
    cp = torch.load(tmp_path / 'INITIAL.pt', weights_only=True)
    factory = x.base.read(result['factory_reference'])
    assert cp['model_function'] == factory['model_function'] == x.RELATIVE_MODEL_FUNCTION
    for key in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof'):
        assert cp[key] == factory[key] == p['inputs'][key]
    assert cp['common_known_mask_sha256'] == cert['common_known_mask_sha256']
    assert cp['optimizer_state'] is None and cp['scheduler_state'] is None and cp['optimizer_updates'] == 0
    assert not {'fit_prior', 'conditional_side_logits'} & set(cp)
    assert all(v.grad is None for v in model.parameters()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation', ['persistent', 'nonpersistent', 'rng', 'wrong_mean'])
def test_relative_initial_rejects_mutation_or_changed_means_before_publication(monkeypatch, tmp_path, mutation):
    p, model, _, _ = relative_initial_fixture(monkeypatch, tmp_path); original = model.forward
    def forward(**features):
        output = original(**features)
        if mutation == 'persistent': model.readout.weight.add_(.1)
        elif mutation == 'nonpersistent': model.nonpersistent.add_(1)
        elif mutation == 'rng': torch.rand(1)
        else: output['relative_path_mean_atr'] = output['relative_path_mean_atr'] + .1
        return output
    monkeypatch.setattr(model, 'forward', forward)
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_(READOUT_NONMUTATION|FULL_AXIS_MEANS)'):
        x.relative_qualification_initial(p, ref('/own_plan.json'), tmp_path)
    assert not (tmp_path / 'INITIAL_MEANS.npz').exists() and not (tmp_path / 'INITIAL.pt').exists()


@pytest.mark.parametrize('role', ['warm', 'cold'])
def test_relative_builder_requires_own_noninitial_parent_before_runtime(monkeypatch, role):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: pytest.fail('runtime for unsupported role'))
    with pytest.raises(ValueError, match='RELATIVE_QUALIFICATION_PARENT_REQUIRED'):
        x.build_relative_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_' + role.upper() + '_20261203_003',
            role=role, source_owners={}, runtime={})


def test_relative_plan_full_axis_geometry_and_no_old_side_inputs(monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    inputs = {key: ref('/' + key + '.npz') for key in x.RELATIVE_QUALIFICATION_PAYLOADS}
    args = {'inputs': inputs, 'parents': {}, 'architecture': {}, 'seed': 7}
    facts = {'FIT_rows': 70579, 'known_rows': 67901, 'unknown_rows': 2678, 'forward_batch_rows': [1, 96], 'reference_seed': 7}
    monkeypatch.setattr(x, 'relative_qualification_inputs', lambda: args)
    monkeypatch.setattr(x, 'relative_qualification_metadata', lambda *a: facts)
    monkeypatch.setattr(x, 'payload_stat', lambda _: {'synthetic': True})
    monkeypatch.setattr(x.base, 'git', lambda *a: 'commit')
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None)
    for name in ('planning_inputs', 'metadata', '_closed_qualification_parent'):
        monkeypatch.setattr(x, name, lambda *a, **kw: pytest.fail('SIDE ancestry used'))
    p = x.build_relative_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261203_003', role='initial',
        source_owners={}, runtime={'source_commit': 'commit'})
    assert p['kind'] == 'cuda_qualification' and p['model_function'] == x.RELATIVE_MODEL_FUNCTION
    assert p['limits']['NN_forwards'] == 736 and p['limits']['forward_rows'] == 70579
    assert all(p['limits'][key] == 0 for key in ('optimizer_updates', 'target_statistics_fits', 'backward_calls'))
    assert p['payload_stat'].keys() == set(x.RELATIVE_QUALIFICATION_PAYLOADS)
    assert not p['training_authorized'] and p['execution'] == x.qualification_execution('initial')


def test_relative_dispatch_preflight_success_and_forbidden_backward_use_existing_lifecycle(monkeypatch, tmp_path):
    p, b, order = fake_qualification_run(monkeypatch, tmp_path, 'initial', True)
    p['model_function'] = x.RELATIVE_MODEL_FUNCTION
    monkeypatch.setattr(x, 'relative_qualification_initial', lambda *a: pytest.fail('preflight numerical work'))
    assert x.run_qualification(Path(b['path']), b['sha256'], role='initial', preflight=True)['status'].startswith('PREFLIGHT_QUALIFICATION_PASS')
    assert not Path(p['output_root']).exists() and order == ['guard']
    p, b, order = fake_qualification_run(monkeypatch, tmp_path / 'actual', 'initial')
    Path(p['output_root']).parent.mkdir(); p['model_function'] = x.RELATIVE_MODEL_FUNCTION
    monkeypatch.setattr(x, 'qualification_initial', lambda *a: pytest.fail('SIDE initial used'))
    monkeypatch.setattr(x, 'relative_qualification_initial', lambda *a: order.append('relative') or {'complete': True})
    assert x.run_qualification(Path(b['path']), b['sha256'], role='initial')['status'] == 'COMPLETE' and order == ['guard', 'relative']
    p, b, order = fake_qualification_run(monkeypatch, tmp_path / 'failed', 'initial')
    Path(p['output_root']).parent.mkdir(); p['model_function'] = x.RELATIVE_MODEL_FUNCTION
    def wrong(*a): torch.tensor(1., requires_grad=True).backward()
    monkeypatch.setattr(x, 'relative_qualification_initial', wrong)
    with pytest.raises(RuntimeError, match='INITIAL_OPTIMIZER_OR_BACKWARD_FORBIDDEN'):
        x.run_qualification(Path(b['path']), b['sha256'], role='initial')
    assert json.loads((Path(p['output_root']) / 'TERMINAL.json').read_text())['status'] == 'FAILED_CONSUMED'


def test_relative_guard_allows_three_inputs_and_only_own_mean_initial_outputs(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda plan: captured.append(plan) or {'denied_attempts': 0})
    inputs = {key: ref(tmp_path / (key + '.npz')) for key in x.RELATIVE_QUALIFICATION_PAYLOADS}
    p = {'role': 'initial', 'model_function': x.RELATIVE_MODEL_FUNCTION, 'inputs': inputs, 'output_root': str(tmp_path / 'OWN')}
    state = x.relative_qualification_payload_guard(p); declared = captured[0]
    allowed = {declared['inputs'][v['input_key']]['path'] for v in declared['payloads'].values()}
    assert allowed == {v['path'] for v in inputs.values()} | {str(tmp_path / 'OWN' / name) for name in ('INITIAL_MEANS.npz', 'INITIAL.pt')}
    assert state['model_payloads_authorized'] and not state['unbound_model_payloads_authorized']


@pytest.mark.parametrize('admitted', [False, True])
def test_relative_initial_reuses_exact_gate_and_keeps_all_training_flags_closed(monkeypatch, admitted):
    p, b, policy = gate(monkeypatch, admitted); p.update(role='initial', model_function=x.RELATIVE_MODEL_FUNCTION)
    x.validate_qualification_gate(policy, p, b, admitted=admitted)
    for flag in x.base.CLOSED_FLAGS:
        bad = copy.deepcopy(policy); bad[flag] = True
        with pytest.raises(ValueError, match='QUALIFICATION_EXACT_GLOBAL_FLAGS'):
            x.validate_qualification_gate(bad, p, b, admitted=admitted)


def relative_initial_metadata_fixture(monkeypatch, tmp_path):
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    inputs = {k: ref('/synthetic/' + k + ('.npz' if k in x.RELATIVE_QUALIFICATION_PAYLOADS else '.json')) for k in
        ('fold_manifest', 'normalization', 'input_binding', 'source_snapshot', 'state_fit_certificate',
         'task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof', *x.RELATIVE_QUALIFICATION_PAYLOADS)}
    inputs['procedure'] = {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}
    axes = {'issue_ns_sha256': 'i' * 64, 'source_rows_sha256': 'r' * 64}
    shared = {'rows': 70579, 'fit_cutoff_ns': 1640995200000000000, **axes,
        **{k: ref('/synthetic/original_' + k + '.json') for k in ('source_arrays', 'source_certificate', 'source_schema')}}
    task = dict(shared); cert = {**shared, 'known_rows': 67901, 'unknown_rows': 2678, 'common_known_mask_sha256': 'm' * 64}
    stats = {**shared, 'common_known_mask_sha256': cert['common_known_mask_sha256']}
    norm = {'contract_sha256': 'n' * 64}; binding = {'contract_sha256': 'b' * 64}
    fit = {'rows': 70579, 'arrays': inputs['state_fit_arrays'], 'certificate': inputs['state_fit_certificate'],
        'upper_ns': shared['fit_cutoff_ns'], 'geometry': {'batch_rows': 96}, **axes}
    fold = {'fold_id': 'F1', 'source_snapshot': inputs['source_snapshot'], 'normalization': inputs['normalization'],
        'input_binding_ref': inputs['input_binding'], 'input_binding': binding, 'fit': fit}
    documents = {k: {} for k, v in inputs.items() if v['path'].endswith('.json')}
    documents.update(task_contract=task, relative_fit_certificate=cert, relative_fit_statistics=stats,
        normalization=norm, input_binding=binding, source_snapshot={'archive': inputs['feature_archive']},
        fold_manifest=fold, procedure={'architecture': {'original': True}, 'recipe': {'seed': 7, 'train_batch_rows': 96}})
    parents, policy = {}, {}
    for name in ('features', 'relative_data'):
        parents[name] = {k: name + '_' + k for k in x.ancestry.PARENT_KEYS}
        inputs.update({v: ref('/synthetic/' + v + '.json') for v in parents[name].values()})
        documents.update({v: {} for v in parents[name].values()})
        source = {k: ref('/synthetic/' + name + '_SOURCE_' + k + '.json') for k in ('receipt', 'manifest')}
        inputs.update({name + '_SOURCE_' + k: v for k, v in source.items()})
        documents[parents[name]['plan']] = {'stage': name}
        documents[name + '_SOURCE_receipt'] = {'label': 'SOURCE', 'plan': inputs[parents[name]['plan']],
            'manifest_sha256': source['manifest']['sha256'], 'separate_mac_disk': True,
            'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': 0}
        policy[name] = {'SOURCE_backup_verified': True, 'SOURCE_backup': source}
    proof = {'plan': inputs[parents['relative_data']['plan']], 'arrays': inputs['relative_fit_arrays'],
        'task_contract': inputs['task_contract'], 'target_certificate': inputs['relative_fit_certificate'], 'statistics': inputs['relative_fit_statistics'],
        'full_FIT_rows': 70579, 'known_rows': 67901, 'unknown_rows': 2678, 'fit_cutoff_ns': shared['fit_cutoff_ns'],
        'common_known_mask_sha256': cert['common_known_mask_sha256'], 'original_inputs_unchanged': True,
        'input_normalization_refit': False, **axes, **{k: shared[k] for k in ('source_arrays', 'source_certificate', 'source_schema')}}
    documents['relative_full_axis_proof'] = proof
    for name, keys in parents.items():
        files = list(inputs.values())
        documents[keys['FINAL_manifest']] = {'files': files}
        documents[name + '_SOURCE_manifest'] = {'plan': inputs[keys['plan']], 'files': files}
        documents[name + '_SOURCE_receipt']['members_verified'] = len(files)
    policy_path = tmp_path / 'own_policy.json'; policy_path.write_text(json.dumps(policy)); monkeypatch.setattr(x.base, 'POLICY', policy_path)
    lookup = {inputs[k]['path']: value for k, value in documents.items()}
    monkeypatch.setattr(x.base, 'read', lambda v: lookup[v['path']])
    monkeypatch.setattr(x.data, 'metadata', lambda _: {'manifest_value': fold, 'normalization': norm})
    calls = []
    monkeypatch.setattr(x.ancestry, 'validate_parents', lambda *a: calls.append(('parents', a)))
    monkeypatch.setattr(x, 'model_owner', lambda: SimpleNamespace(relative_path_model_contract=lambda **kw: calls.append(('contract', kw)) or {'own': True}))
    return inputs, parents, documents, fold, policy, calls


def test_relative_initial_metadata_binds_own_task_and_authenticated_data_parent(monkeypatch, tmp_path):
    inputs, parents, docs, fold, policy, calls = relative_initial_metadata_fixture(monkeypatch, tmp_path)
    with x.metadata_only(): facts = x.relative_qualification_metadata(inputs, parents, {'original': True})
    assert facts['FIT_rows'] == 70579 and facts['known_rows'] == 67901 and facts['unknown_rows'] == 2678
    assert [name for name, _ in calls] == ['parents', 'contract']
    assert calls[-1][1]['target_certificate'] is docs['relative_fit_certificate']
    assert calls[-1][1]['fit_statistics'] is docs['relative_fit_statistics']
    inputs['fit_prior'] = ref('/forbidden_old_prior.json')
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_INPUT_ROLES'):
        x.relative_qualification_metadata(inputs, parents, {'original': True})


@pytest.mark.parametrize('mutation', ['fold_axis', 'known_rows', 'output', 'source_proof'])
def test_relative_initial_metadata_rejects_axis_output_and_physical_source_mismatch(monkeypatch, tmp_path, mutation):
    inputs, parents, docs, fold, policy, _ = relative_initial_metadata_fixture(monkeypatch, tmp_path)
    if mutation == 'fold_axis': fold['fit']['issue_ns_sha256'] = 'changed'
    elif mutation == 'known_rows': docs['relative_full_axis_proof']['known_rows'] = 12927
    elif mutation == 'output': docs['relative_full_axis_proof']['arrays'] = ref('/other_targets.npz')
    else:
        docs['relative_data_SOURCE_receipt']['independent_member_readback'] = False
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_FULL_AXIS_IDENTITY|ORIGINAL_SOURCE_PHYSICAL_PROOF'):
        x.relative_qualification_metadata(inputs, parents, {'original': True})


def test_relative_inspect_dispatch_happens_before_old_side_requirements(monkeypatch):
    p = {'model_function': x.RELATIVE_MODEL_FUNCTION}; calls = []
    monkeypatch.setattr(x.base, 'REPO', Path.cwd()); monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current')
    monkeypatch.setattr(x.base, 'read', lambda _: p)
    monkeypatch.setattr(x, 'inspect_relative_qualification', lambda *a, **kw: calls.append((a, kw)) or 'relative_bound')
    assert x.inspect_qualification(Path('/own_plan.json'), 'a' * 64, admitted=False) == 'relative_bound'
    assert calls == [((Path('/own_plan.json'), 'a' * 64), {'admitted': False})]


def test_relative_resolver_uses_completed_features_and_exact_qualified_data_outputs(monkeypatch, tmp_path):
    inputs, parents, docs, fold, policy, _ = relative_initial_metadata_fixture(monkeypatch, tmp_path)
    outputs = {external: inputs[internal] for external, internal in (
        ('FIT_contrast_arrays', 'relative_fit_arrays'), ('task_contract', 'task_contract'),
        ('FIT_target_certificate', 'relative_fit_certificate'), ('FIT_statistics', 'relative_fit_statistics'),
        ('full_axis_proof', 'relative_full_axis_proof'))}
    for name, keys in parents.items():
        docs[keys['terminal']] = {key: inputs[keys[key]] for key in ('plan', 'claim', 'result')}
        policy[name].update({key: inputs[keys[key]] for key in ('plan', 'claim', 'result', 'terminal')})
        policy[name]['FINAL_backup'] = {key: inputs[keys['FINAL_' + key]] for key in ('receipt', 'manifest')}
    docs[parents['relative_data']['plan']]['kind'] = 'relative_path_fit_data'
    docs[parents['relative_data']['result']] = outputs
    docs[parents['features']['result']] = {'identity': {'inputs': {'old_fold_manifest': inputs['fold_manifest']}}}
    policy['current_work'] = {x.WORK_KEY: {'native_paired_contrast_candidate': {'qualified_data_outputs': outputs, 'target_stats_qualified': True}},
        'twelve_point_research': {'jobs': {'STUDY_F1_TCN_FEATURES_001': {'terminal': inputs[parents['features']['terminal']]}}}}
    Path(x.base.POLICY).write_text(json.dumps(policy))
    lookup = {inputs[k]['path']: value for k, value in docs.items()}; monkeypatch.setattr(x.base, 'read', lambda v: lookup[v['path']])
    monkeypatch.setattr(x, 'planning_inputs', lambda: pytest.fail('SIDE resolver'))
    args = x.relative_qualification_inputs()
    assert args['inputs'] == inputs and args['parents'] == parents and args['seed'] == 7
    docs[parents['relative_data']['result']] = {**outputs, 'FIT_statistics': ref('/other_statistics.json')}
    lookup[inputs[parents['relative_data']['result']]['path']] = docs[parents['relative_data']['result']]
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_DATA_OUTPUTS'):
        x.relative_qualification_inputs()


@pytest.mark.parametrize('mutation', ['float64', 'shape', 'invalid', 'nonfinite'])
def test_relative_forward_requires_actual_f32_two_mean_finite_valid_output(mutation):
    class Tiny(torch.nn.Module):
        def __init__(self): super().__init__(); self.weight = torch.nn.Parameter(torch.zeros(1))
        def forward(self, **features):
            z = torch.zeros(3, 1 if mutation == 'shape' else 2, dtype=torch.float64 if mutation == 'float64' else torch.float32)
            if mutation == 'nonfinite': z[0, 0] = float('nan')
            valid = torch.ones_like(z, dtype=torch.bool)
            if mutation == 'invalid': valid[0, 0] = False
            return {'relative_path_mean_atr': z, 'relative_path_prediction_valid': valid}
    with pytest.raises(ValueError, match='RELATIVE_INITIAL_FP32_VALID_OUTPUT'):
        x._relative_qualification_forward(Tiny(), {'seq_x': torch.zeros(3, 1)})


# Own two-mean warm/cold uses the existing generic full10 lifecycle.
def tiny_relative_mechanics_fixture(monkeypatch, tmp_path):
    import random
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    initial, template, target, cert = relative_initial_fixture(monkeypatch, tmp_path)
    cls = type(template); cls.trainable_parameters = lambda self: tuple(p for _, p in self.trainable_named_parameters())
    runtime = {'library_versions': {'synthetic': 'CPU'}, 'gpu': {'synthetic': True}}
    recipe = {'gradient_clip_norm': 1., 'optimizer': {'lr': .01, 'weight_decay': .0001}}
    initial['inputs']['procedure'] = x.base.publish_json(tmp_path, 'own_procedure.json', {'recipe': recipe})
    initial['metadata'].update(model_contract=template.research_objective, runtime=runtime)
    models = []
    def fresh(_):
        random.seed(7); np.random.seed(7); torch.random.default_generator.manual_seed(7)
        model = cls(); models.append(model)
        return model, {'rows': 7}, target, cert, {}, np.flatnonzero(target['contrast_mask'][:, 0]).astype(np.int64), runtime, 0.
    monkeypatch.setattr(x, '_relative_qualification_model', fresh)
    monkeypatch.setattr(x.data, 'packet', lambda ctx, take: {'features': {'seq_x': torch.tensor(np.column_stack((take + 1, take + 2)), dtype=torch.float32)}})
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda values: None)
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None)
    identities = iter([{'pid': 111, 'start_ticks': 1}, {'pid': 222, 'start_ticks': 2}])
    monkeypatch.setattr(core, 'checkpoint_process_identity', lambda: next(identities))
    stopped = []; monkeypatch.setattr(core, 'require_checkpoint_parent_stopped', lambda value: stopped.append(value))
    return initial, models, stopped, target


def own_relative_warm(monkeypatch, tmp_path):
    initial, models, stopped, target = tiny_relative_mechanics_fixture(monkeypatch, tmp_path)
    root = tmp_path / 'initial'; root.mkdir()
    ib = x.base.publish_json(tmp_path, 'initial_plan.json', initial)
    ir = x.relative_qualification_initial(initial, ib, root)
    warm = copy.deepcopy(initial); warm.update(role='warm', factory=x.base.read(ir['factory_reference']), qualification_batch_order=[0, 2], qualification_parent={'plan': 'parent_plan'})
    warm['inputs'].update(factory_reference=ir['factory_reference'], initial_score=ir['initial_score'], parent_plan=ib)
    warm['limits'].update(NN_forwards=2, provider_packet_gathers=2, forward_rows=3, optimizer_constructions=1,
        optimizer_updates=2, backward_calls=2, checkpoint_writes=2, checkpoint_readbacks=2, model_restores=0,
        loss_only_autograd_grad_calls=1, loss_only_probe_rows=2)
    wb = x.base.publish_json(tmp_path, 'warm_plan.json', warm); wr = tmp_path / 'warm'; wr.mkdir()
    result = x.qualification_mechanics(warm, wb, wr)
    return warm, wb, result, models, stopped, target


def test_relative_warm_cold_exact_outputs_gradients_sampler_and_full10_replay(monkeypatch, tmp_path):
    from gx1.audit import native_future_state_training_v1 as train
    warm, wb, wr, models, stopped, target = own_relative_warm(monkeypatch, tmp_path)
    assert wr['counts'] == warm['limits'] and [step['rows'] for step in wr['steps']] == [2, 1]
    assert wr['steps'][0]['gradient_witness']['encoder_data_gradient_L2'] == 0
    assert wr['steps'][1]['gradient_witness']['encoder_data_gradient_L2'] > 0
    assert [step['known_counts'] for step in wr['steps']] == [[2, 2], [1, 1]]
    for step in wr['steps']:
        assert len(step['relative_path_mean_atr_sha256']) == len(step['relative_path_prediction_valid_sha256']) == 64
        assert not {'BCE_sum', 'BCE_mean'} & set(step)
    witness = x.base.read(wr['unknown_gradient_witness'])
    assert witness['selected_rows'] == [1, 0] and witness['known_cells'] == witness['unknown_cells'] == 2
    assert witness['unknown_direct_gradient_exact_zero'] and witness['model_state_modes_RNG_unchanged']
    c1 = x.base.read(wr['checkpoints']['CURSOR001']['receipt']); c2 = x.base.read(wr['checkpoints']['REFERENCE_CURSOR002']['receipt'])
    capsule = torch.load(c1['checkpoint']['path'], weights_only=True)
    assert capsule['scores']['UNKNOWN_DIRECT_LOSS_GRADIENT'] == wr['unknown_gradient_witness']
    assert capsule['steps'][0]['relative_path_mean_atr_sha256'] == wr['steps'][0]['relative_path_mean_atr_sha256']
    assert not {'fit_prior', 'BCE_mean'} & set(capsule['trajectory'])
    assert capsule['trajectory']['known_sampler_rows'] == 5 and capsule['trajectory']['schedule']['batches_per_pass'] == 3
    assert c1['proof']['rng_state'] != c2['proof']['rng_state']
    cold = copy.deepcopy(warm); cold.update(role='cold'); cold['inputs'].update(parent_plan=wb,
        restore_checkpoint=c1['checkpoint'], restore_receipt=wr['checkpoints']['CURSOR001']['receipt'],
        reference_receipt=wr['checkpoints']['REFERENCE_CURSOR002']['receipt'], unknown_gradient_witness=wr['unknown_gradient_witness'])
    cold['limits'].update(NN_forwards=1, provider_packet_gathers=1, forward_rows=1, optimizer_updates=1, backward_calls=1,
        checkpoint_writes=1, checkpoint_readbacks=1, checkpoint_loads=1, model_restores=1,
        loss_only_autograd_grad_calls=0, loss_only_probe_rows=0)
    rc = tmp_path / 'cold'; rc.mkdir()
    monkeypatch.setattr(x, '_relative_unknown_gradient_witness', lambda *a: pytest.fail('cold reran loss probe'))
    cr = x.qualification_mechanics(cold, ref(tmp_path / 'cold_plan.json'), rc)
    assert cr['counts'] == cold['limits'] and cr['steps'] == wr['steps']
    assert cr['cold_replay']['full10_bitexact'] and cr['cold_replay']['outside_bitexact'] and cr['cold_replay']['fresh_process']
    assert cr['unknown_gradient_witness'] == wr['unknown_gradient_witness'] and cr['restored_full10_proof'] == c1['proof']
    assert stopped == [c1['parent_process']]
    replayed = torch.load(cr['checkpoints']['REPLAYED_CURSOR002']['checkpoint']['path'], weights_only=True)
    assert train.checkpoint_proof(replayed) == c2['proof']
    assert all(p.grad is None for model in models for p in model.parameters()) and not torch.cuda.is_initialized()


def test_relative_warm_requires_fresh_own_initial_factory_before_optimizer(monkeypatch, tmp_path):
    initial, models, _, _ = tiny_relative_mechanics_fixture(monkeypatch, tmp_path)
    plan = copy.deepcopy(initial); plan.update(role='warm', factory={'factory_state': {}, 'outside': {}, 'optimizer_parameter_names': []})
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', lambda *a, **kw: pytest.fail('optimizer before fresh INITIAL match'))
    with pytest.raises(ValueError, match='MECHANICS_OWN_INITIAL_FACTORY'):
        x.qualification_mechanics(plan, ref('/warm_plan.json'), tmp_path)


def test_relative_loss_probe_calls_autograd_once_with_genuine_unknown_without_forward(monkeypatch, tmp_path):
    p, model, target, _ = relative_initial_fixture(monkeypatch, tmp_path)
    model.forward = lambda **kw: pytest.fail('loss-only probe invoked model')
    called = []; original = torch.autograd.grad
    def observe(loss, free):
        called.append((free.dtype, list(free.shape))); return original(loss, free)
    monkeypatch.setattr(torch.autograd, 'grad', observe)
    before = x.cpu_state(model); witness = x._relative_unknown_gradient_witness(model, target)
    assert called == [(torch.float32, [2, 2])] and witness['loss_only_autograd_grad_calls'] == 1
    assert witness['NN_forwards'] == witness['model_backward_calls'] == 0 and before == x.cpu_state(model)
    assert witness['known_nonzero_gradient_cells'] > 0 and witness['known_gradient_L2'] > 0
    same = copy.deepcopy(target); same['contrast_atr'][1] = np.asarray(model.research_objective['initial_mean_atr_float32'], np.float64)
    with pytest.raises(ValueError, match='RELATIVE_LOSS_PROBE_NONVACUOUS_KNOWN_GRADIENT'):
        x._relative_unknown_gradient_witness(model, same)
    target['contrast_mask'][:] = True
    with pytest.raises(ValueError, match='RELATIVE_LOSS_PROBE_BOTH_ROLES'):
        x._relative_unknown_gradient_witness(model, target)


@pytest.mark.parametrize('role,forwards,rows,updates', [('warm', 2, 125, 2), ('cold', 1, 29, 1)])
def test_relative_technical_builder_own_parent_data_and_exact708_tail29_geometry(monkeypatch, role, forwards, rows, updates):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    inputs = {key: ref('/' + key + '.npz') for key in x.RELATIVE_QUALIFICATION_PAYLOADS}
    inputs.update({key: ref('/' + key + '.json') for key in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')})
    facts = {'model_contract': {'own': True}, 'FIT_rows': 70579, 'known_rows': 67901, 'unknown_rows': 2678,
        'FIT_issue_ns_sha256': 'i' * 64, 'FIT_source_rows_sha256': 's' * 64, 'common_known_mask_sha256': 'm' * 64,
        'forward_batch_rows': [1, 96], 'reference_seed': 7}
    factory = {**facts, 'model_function': x.RELATIVE_MODEL_FUNCTION, 'initial_only': True,
        **{key: inputs[key] for key in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')}}
    result = {key: ref('/' + key + '.json') for key in ('factory_reference', 'initial_score', 'unknown_gradient_witness')}
    result['checkpoints'] = {name: {'checkpoint': ref('/' + name + '.pt'), 'receipt': ref('/' + name + '_RECEIPT.json')}
        for name in ('CURSOR001', 'REFERENCE_CURSOR002')}
    extras = [v for v in result.values() if 'path' in v] + [v for cp in result['checkpoints'].values() for v in cp.values()]
    parent = {key: ref('/parent_' + key + '.json') for key in (*x.ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest')}
    monkeypatch.setattr(x, 'relative_qualification_inputs', lambda: {'inputs': inputs, 'parents': {}, 'architecture': {}, 'seed': 7})
    monkeypatch.setattr(x, 'relative_qualification_metadata', lambda *a: facts)
    monkeypatch.setattr(x, '_closed_relative_qualification_parent', lambda *a: {'plan': {'inputs': inputs, 'metadata': {'model_contract': facts['model_contract']}},
        'result': result, 'witnessed_pairs': {(v['path'], v['sha256']) for v in extras}, 'source_compatibility': {'verified': True}})
    monkeypatch.setattr(x.base, 'read', lambda value: factory if value == result['factory_reference'] else pytest.fail('unexpected document'))
    monkeypatch.setattr(x.base, 'git', lambda *a: 'commit'); monkeypatch.setattr(x, 'payload_stat', lambda _: {'synthetic': True})
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None)
    p = x.build_relative_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_' + role.upper() + '_20261203_003', role=role,
        parent=parent, source_owners={}, runtime={'source_commit': 'commit'})
    assert (p['limits']['NN_forwards'], p['limits']['forward_rows'], p['limits']['optimizer_updates']) == (forwards, rows, updates)
    assert p['qualification_batch_order'] == [0, 707] and p['factory'] == factory
    assert p['limits']['loss_only_autograd_grad_calls'] == int(role == 'warm')
    assert p['limits']['loss_only_probe_rows'] == (2 if role == 'warm' else 0)
    assert not p['scientific_fit_authorized'] and p['training_authorized']
    assert p['payload_stat'].keys() == set(x.RELATIVE_QUALIFICATION_PAYLOADS) | ({'restore_checkpoint'} if role == 'cold' else set())
    if role == 'cold': assert p['inputs']['unknown_gradient_witness'] == result['unknown_gradient_witness']


def closed_relative_parent_fixture(monkeypatch, tmp_path):
    import hashlib, subprocess
    raw = Path(x.__file__).read_bytes(); model_raw = b'unchanged own model source\n'
    repo = tmp_path / 'REPO'; worker = repo / x.SELF_PATH; worker.parent.mkdir(parents=True); worker.write_bytes(raw)
    model = repo / x.MODEL_PATH; model.parent.mkdir(parents=True, exist_ok=True); model.write_bytes(model_raw)
    refs = {key: ref('/parent_' + key + '.json') for key in (*x.ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest')}
    source = {key: refs['SOURCE_' + key] for key in ('receipt', 'manifest')}
    owners = {x.SELF_PATH: hashlib.sha256(raw).hexdigest(), x.MODEL_PATH: hashlib.sha256(model_raw).hexdigest()}
    plan = {'kind': 'cuda_qualification', 'model_function': x.RELATIVE_MODEL_FUNCTION, 'role': 'initial', 'stage': 'parent',
        'source_commit': 'commit', 'source_owners': owners, 'limits': {'model_constructions': 1}, 'metadata': {'own': True}}
    result = {'complete': True, 'model_function': x.RELATIVE_MODEL_FUNCTION, 'counts': plan['limits'], 'metadata_identity': plan['metadata'],
        'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True}
    files = [refs['plan'], *[{'path': str(repo / key), 'sha256': value} for key, value in owners.items()]]
    docs = {key: {} for key in refs}; docs.update(plan=plan, result=result,
        SOURCE_manifest={'plan': refs['plan'], 'files': files}, FINAL_manifest={'files': list(refs.values())},
        SOURCE_receipt={'label': 'SOURCE', 'plan': refs['plan'], 'manifest_sha256': refs['SOURCE_manifest']['sha256'],
            'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)})
    policy = tmp_path / 'policy.json'; policy.write_text(json.dumps({'parent': {'SOURCE_backup_verified': True, 'SOURCE_backup': source}}))
    monkeypatch.setattr(x.base, 'POLICY', policy); monkeypatch.setattr(x.base, 'REPO', repo)
    monkeypatch.setattr(x.base, 'read', lambda binding: docs[next(key for key, value in refs.items() if value == binding)])
    checked = []; monkeypatch.setattr(x.ancestry, 'validate_parents', lambda *args: checked.append(args))
    monkeypatch.setattr(subprocess, 'check_output', lambda command, **kw: raw if command[-1].endswith(x.SELF_PATH) else model_raw)
    return refs, docs, worker, model, checked


def test_relative_closed_parent_authenticates_git_source_and_preserved_numerical_defs(monkeypatch, tmp_path):
    refs, docs, worker, _, checked = closed_relative_parent_fixture(monkeypatch, tmp_path)
    result = x._closed_relative_qualification_parent(refs, 'warm')
    assert len(checked) == 1 and result['source_compatibility']['historical_worker_sha256'] == docs['plan']['source_owners'][x.SELF_PATH]
    assert 'relative_qualification_initial' in result['source_compatibility']['preserved_numerical_functions']
    # Builder edits are permitted; numerical INITIAL/model functions remain exact.
    worker.write_text(worker.read_text().replace("'RELATIVE_QUALIFICATION_COORDINATES'", "'RENAMED_COORDINATES'", 1))
    x._closed_relative_qualification_parent(refs, 'warm')
    worker.write_text(worker.read_text().replace("'RELATIVE_INITIAL_ACTUAL_COUNTS'", "'CHANGED_NUMERICAL_INITIAL'", 1))
    with pytest.raises(ValueError, match='RELATIVE_PARENT_NUMERICAL_FUNCTIONS'):
        x._closed_relative_qualification_parent(refs, 'warm')


@pytest.mark.parametrize('mutation', ['old_SIDE', 'wrong_role', 'bookend', 'counts', 'SOURCE', 'model_source'])
def test_relative_closed_parent_rejects_wrong_function_consumption_or_source(monkeypatch, tmp_path, mutation):
    refs, docs, _, model, _ = closed_relative_parent_fixture(monkeypatch, tmp_path)
    if mutation == 'old_SIDE': docs['plan']['model_function'] = 'conditional_side'
    elif mutation == 'wrong_role': docs['plan']['role'] = 'warm'
    elif mutation == 'bookend': docs['result']['all_input_bookends'] = False
    elif mutation == 'counts': docs['result']['counts'] = {'model_constructions': 2}
    elif mutation == 'SOURCE': docs['SOURCE_receipt']['independent_member_readback'] = False
    else: model.write_text('changed model source')
    with pytest.raises(ValueError, match='RELATIVE_(EXACT_COMPLETED_PARENT|PARENT_PHYSICAL_SOURCE|PARENT_AUTHENTIC_SOURCE)'):
        x._closed_relative_qualification_parent(refs, 'warm')


@pytest.mark.parametrize('role,outputs', [('warm', ('CURSOR001.pt', 'REFERENCE_CURSOR002.pt')), ('cold', ('REPLAYED_CURSOR002.pt',))])
def test_relative_technical_guard_only_own_capsules_and_exact_cold_parent(monkeypatch, tmp_path, role, outputs):
    captured = []; monkeypatch.setattr(x.ancestry, 'payload_guard', lambda p: captured.append(p) or {'denied_attempts': 0})
    inputs = {key: ref(tmp_path / (key + '.npz')) for key in x.RELATIVE_QUALIFICATION_PAYLOADS}
    inputs['restore_checkpoint'] = ref(tmp_path / 'EXACT_OWN_CURSOR001.pt')
    x.relative_qualification_payload_guard({'role': role, 'model_function': x.RELATIVE_MODEL_FUNCTION,
        'inputs': inputs, 'output_root': str(tmp_path / 'OWN')})
    declared = captured[0]; allowed = {declared['inputs'][value['input_key']]['path'] for value in declared['payloads'].values()}
    expected = {inputs[key]['path'] for key in x.RELATIVE_QUALIFICATION_PAYLOADS} | {str(tmp_path / 'OWN' / name) for name in outputs}
    if role == 'cold': expected.add(inputs['restore_checkpoint']['path'])
    assert allowed == expected and not any(path.endswith('INITIAL.pt') for path in allowed)


def test_relative_step_digests_actual_outputs_before_backward_and_optimizer(monkeypatch, tmp_path):
    p, models, _, target = tiny_relative_mechanics_fixture(monkeypatch, tmp_path)
    model, ctx, target, cert, stats, active, runtime, setup = x._relative_qualification_model(p)
    recipe = x.base.read(p['inputs']['procedure'])['recipe']; optimizer = torch.optim.AdamW(model.trainable_parameters(), **recipe['optimizer'])
    expected = {}; original = x._relative_qualification_forward; backward = torch.Tensor.backward
    def forward(m, features):
        output = original(m, features)
        expected.update(mean=x.base.digest(output['relative_path_mean_atr'].detach().cpu().numpy()),
            valid=x.base.digest(output['relative_path_prediction_valid'].detach().cpu().numpy()))
        return output
    def observe(self, *args, **kwargs):
        assert expected and all(value.grad is None for value in model.parameters())
        return backward(self, *args, **kwargs)
    monkeypatch.setattr(x, '_relative_qualification_forward', forward); monkeypatch.setattr(torch.Tensor, 'backward', observe)
    step = x._relative_qualification_step(model, optimizer, ctx, target, active[:2], recipe, 0, 0)
    assert step['relative_path_mean_atr_sha256'] == expected['mean'] and step['relative_path_prediction_valid_sha256'] == expected['valid']
    assert step['known_counts'] == [2, 2] and all(value.grad is None for value in model.parameters())


# Own fixed scientific route: synthetic CPU packets, no genuine model/payload.
def test_relative_scientific_full_fixed_lifecycle_counts_six_checkpoints_and_late_score(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_future_state_training_v1 as train
    initial, models, _, _ = tiny_relative_mechanics_fixture(monkeypatch, tmp_path)
    fresh = x._relative_qualification_model
    m, _, _, cert, stats, _, runtime, _ = fresh(initial)
    factory = {'factory_state': x.cuda_state(m), 'outside': x._qualification_outside(m),
        'optimizer_parameter_names': [name for name, _ in m.trainable_named_parameters()]}
    provider = object()
    def targets(n, count):
        issue = np.arange(n, dtype=np.int64) * 300_000_000_000; known = np.arange(n) < count
        values = np.column_stack((np.where(np.arange(n) % 2, -.4, .7), np.where(np.arange(n) % 3, .1, -.2))).astype(np.float64)
        values[~known] = np.nan
        return {'issue_ns': issue, 'source_rows': np.arange(n, dtype=np.int64) + 100, 'contrast_atr': values,
            'contrast_mask': np.repeat(known[:, None], 2, axis=1), 'contrast_available_ns': np.where(known[:, None], (issue + 1)[:, None], -1)}
    ft, st = targets(70579, 67901), targets(70881, 68290)
    fc = {'rows': 70579, 'provider': provider, 'normalization': {}, 'input_binding': {}, 'feature_archive_decodes': 1}
    sc = {'rows': 70881, 'provider': provider, 'normalization': {}, 'input_binding': {}, 'feature_archive_decodes': 0,
        'relative_score_certificate': {'own_SCORE_view': True}}
    def build(p):
        model, *_ = fresh(initial)
        return model, fc, ft, cert, stats, np.arange(67901, dtype=np.int64), runtime, 0.
    monkeypatch.setattr(x, '_relative_qualification_model', build)
    monkeypatch.setattr(x, '_qualification_model', lambda *a: pytest.fail('old SIDE model/12927 sampler'))
    monkeypatch.setattr(x.data, 'packet', lambda c, take: {'features': {'seq_x': torch.tensor(np.column_stack((take % 17 + 1, take % 13 + 1)), dtype=torch.float32) / 20}})
    monkeypatch.setattr(evidence, 'compile_technical_evidence_layout', lambda **kw: {'contract_sha256': 'd' * 64})
    contacts = []
    @contextmanager
    def contact(*a): contacts.append(2); yield {'synthetic_existing_backward': {'autograd_connected': True}}
    monkeypatch.setattr(x, 'scientific_contact', contact)
    phases = []; monkeypatch.setattr(train, 'release_phase_allocator_cache', lambda *a, **kw: phases.append(kw['label']) or {'label': kw['label']})
    root = tmp_path / 'SCI'; root.mkdir()
    def durable_final():
        cp = torch.load(root / 'FINAL1416.pt', weights_only=True)
        receipt = json.loads((root / 'FINAL1416_RECEIPT.json').read_text())
        assert cp['position']['logical_cursor'] == 1416 and train.checkpoint_proof(cp) == receipt['proof']
    def score_context(plan, fit_context):
        durable_final(); assert fit_context is fc
        return sc, st
    monkeypatch.setattr(x, '_relative_scientific_score_context', score_context)
    def diagnostics(plan, context, target, prediction, meta, fit_scores, counts):
        durable_final(); assert context is sc and target is st and counts['SCORE_rows'] == 70881
        assert prediction['relative_path_mean_atr'].shape == (70881, 2) and set(fit_scores) == {'FIT_PASS001', 'FIT_PASS002'}
        counts['frozen_prediction_packet_loads'] += 7
        return {'synthetic_adapter': True}
    monkeypatch.setattr(x, '_relative_scientific_diagnostics', diagnostics)
    recipe = x.base.read(initial['inputs']['procedure'])['recipe']
    p = {**initial, 'factory': factory, 'recipe': recipe, 'contact_at_update': 2,
        'schedule': {'batch_rows': 96, 'readout_batch_rows': 96, 'batches_per_pass': 708, 'tail_rows': 29,
            'logical_batches': 1416, 'update_flags': [True] * 1416, 'FIT_evaluation_after_updates': [708, 1416],
            'checkpoint_after_updates': list(x.RELATIVE_SCI_CHECKPOINTS)},
        'limits': {'model_constructions': 1, 'NN_forwards': 3627, 'provider_packet_gathers': 3627, 'forward_rows': 347841,
            'optimizer_constructions': 1, 'optimizer_updates': 1416, 'backward_calls': 1416, 'normalization_fits': 0, 'target_statistics_fits': 0,
            'raw_feature_materializations': 0, 'SCORE_rows': 70881, 'TEST_rows': 0, 'checkpoint_writes': 6, 'checkpoint_readbacks': 6,
            'checkpoint_loads': 0, 'model_restores': 0, 'frozen_prediction_packet_loads': 7, 'model_fits': 1}}
    p['metadata'].update(known_rows=67901, SCORE_known_rows=68290)
    p['inputs'].update(factory_reference=ref('/own_initial_factory.json'), initial_score=ref('/own_initial_score.json'))
    result = x.scientific(p, ref('/own_science_plan.json'), root)
    assert result['counts'] == p['limits'] and result['initial_score_reused'] == p['inputs']['initial_score']
    assert contacts == [2] and list(result['checkpoints']) == ['CURSOR256', 'CURSOR512', 'CURSOR768', 'CURSOR1024', 'CURSOR1280', 'FINAL1416']
    assert [row['rows'] for row in result['training_timing']].count(29) == 2 and len(result['training_timing']) == 1416
    assert result['FIT_scores']['FIT_PASS001']['known_rows'] == result['FIT_scores']['FIT_PASS002']['known_rows'] == 67901
    assert result['SCORE_predictions']['rows'] == 70881 and not result['qualification_weights_loaded']
    assert result['feature_archive_decodes'] == 1 and not {'fit_prior', 'FIT_active_rows'} & set(result['trajectory'])
    assert (root / 'SCORE_CONTRAST_CERTIFICATE.json').is_file() and not (root / 'INITIAL.pt').exists()


def test_relative_scientific_readout_global_f64_support_and_state(monkeypatch, tmp_path):
    p, model, target, _ = relative_initial_fixture(monkeypatch, tmp_path)
    p['schedule'] = {'readout_batch_rows': 2}; p['metadata'].update(known_rows=5)
    counts = {'NN_forwards': 0, 'provider_packet_gathers': 0, 'forward_rows': 0, 'SCORE_rows': 0}
    pred, report, receipt, arrays = x._relative_scientific_readout(model, {'rows': 7}, target, p, tmp_path, 'FIT_PASS001', counts)
    assert counts == {'NN_forwards': 4, 'provider_packet_gathers': 4, 'forward_rows': 7, 'SCORE_rows': 0}
    expected = np.broadcast_to(np.asarray(model.research_objective['initial_mean_atr_float32']), (7, 2))
    known = target['contrast_mask'][:, 0]; raw = ((expected[known] - target['contrast_atr'][known])**2).mean(axis=0)
    np.testing.assert_allclose(report['metrics']['raw_ATR_MSE_per_target'], raw, rtol=1e-15)
    assert report['full_state_before'] == report['full_state_after'] and report['known_rows'] == 5 and report['unknown_rows'] == 2
    assert arrays['relative_path_mean_atr'].dtype == np.float32 and pred['population_role'] == 'FIT'
    original = x._relative_qualification_forward
    def mutate(model, features):
        with torch.no_grad(): model.nonpersistent.add_(1)
        return original(model, features)
    monkeypatch.setattr(x, '_relative_qualification_forward', mutate)
    with pytest.raises(ValueError, match='RELATIVE_SCI_READOUT_NONMUTATION_SUPPORT'):
        x._relative_scientific_readout(model, {'rows': 7}, target, p, tmp_path, 'FIT_PASS002', counts)
    assert not (tmp_path / 'FIT_PASS002.npz').exists()


@pytest.mark.parametrize('variant', [None, 'reverse_whole_batches'])
def test_relative_scientific_builder_metadata_only_exact_counts_and_budget(monkeypatch, tmp_path, variant):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    recipe = {'train_batch_rows': 96, 'passes': 2, 'checkpoint_every_optimizer_updates': 256, 'scheduler': None}
    procedure = x.base.publish_json(tmp_path, 'procedure.json', {'recipe': recipe})
    inputs = {'procedure': procedure}; facts = {'FIT_rows': 70579, 'known_rows': 67901}
    args = {'inputs': inputs, 'parents': {}, 'architecture': {}, 'seed': 20260911}
    documents = {'initial_result': {'setup_seconds': 15.860668467, 'elapsed_seconds': 280.47691872599535},
        'warm_result': {'timing': [{'seconds': 2.6906845199999996}, {'seconds': 1.586888726999998}]},
        'cold_result': {'timing': [{'seconds': 2.8992620810000034}]},
        'reference_result': {'issue_ns_sha256': 'i' * 64, 'source_rows_sha256': 's' * 64}}
    monkeypatch.setattr(x, '_relative_scientific_inputs', lambda acceptance: (args, inputs, facts, {}, {}, documents, {}, ()))
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None); monkeypatch.setattr(x.base, 'git', lambda *a: 'commit')
    for name in ('planning_inputs', 'metadata', 'prepare', '_scientific_parent_proof'):
        monkeypatch.setattr(x, name, lambda *a, **kw: pytest.fail('old SIDE setup'))
    parent_calls = []
    monkeypatch.setattr(x, '_relative_order_ablation_inputs', lambda *a: parent_calls.append(a) or {'order_reason': ref('/fixed_reason.json')})
    p = x.build_relative_scientific_plan(name='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_003', source_owners={},
        runtime={'source_commit': 'commit'}, acceptance=ref('/own_acceptance.json'), variant=variant)
    if variant is None:
        assert 'variant' not in p and 'canonical_batch_order' not in p['schedule'] and 'FIT_error_diagnostic_calls' not in p['limits'] and not parent_calls
    else:
        assert p['variant'] == variant and p['schedule']['canonical_batch_order'] == list(range(707, -1, -1))
        assert p['limits']['FIT_error_diagnostic_calls'] == 1 and len(parent_calls) == 1
    assert p['model_function'] == x.RELATIVE_MODEL_FUNCTION and p['limits']['NN_forwards'] == 3627 and p['limits']['forward_rows'] == 347841
    assert p['limits']['optimizer_updates'] == 1416 and p['limits']['frozen_prediction_packet_loads'] == 7
    assert p['schedule']['batches_per_pass'] == 708 and p['schedule']['tail_rows'] == 29 and p['schedule']['FIT_evaluation_after_updates'] == [708, 1416]
    assert p['schedule']['checkpoint_after_updates'] == [256, 512, 768, 1024, 1280, 1416]
    assert p['execution']['outer_seconds'] == 9000 and p['execution']['internal_seconds'] == 8970
    assert p['budget_basis']['measured_extrapolation_seconds'] == pytest.approx(4668.861108382816, abs=1e-5)
    assert not torch.cuda.is_initialized()


def test_relative_scientific_guard_declares_only_own_six_checkpoints_and_three_predictions(monkeypatch, tmp_path):
    captured = []; monkeypatch.setattr(x.ancestry, 'payload_guard', lambda p: captured.append(p) or {'denied_attempts': 0})
    inputs = {'feature_archive': ref(tmp_path / 'FEATURES.npz')}
    guard = x.relative_scientific_payload_guard({'inputs': inputs, 'payload_keys': ['feature_archive'], 'output_root': str(tmp_path / 'OWN')})
    p = captured[0]; allowed = {p['inputs'][v['input_key']]['path'] for v in p['payloads'].values()}
    assert allowed == {inputs['feature_archive']['path']} | {str(tmp_path / 'OWN' / name) for name in x.RELATIVE_SCI_OUTPUTS}
    assert len([path for path in allowed if path.endswith('.pt')]) == 6 and guard['model_payloads_authorized']
    assert not any(Path(path).name in ('INITIAL.pt', 'CURSOR001.pt', 'FINAL270.pt') for path in allowed)


def test_relative_scientific_inspect_dispatch_before_old_conditional_metadata(monkeypatch):
    p = {'model_function': x.RELATIVE_MODEL_FUNCTION, 'output_root': '/own'}
    monkeypatch.setattr(x.base, 'REPO', Path.cwd()); monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current')
    monkeypatch.setattr(x.base, 'read', lambda _: p)
    monkeypatch.setattr(x, 'inspect_relative_scientific', lambda *a, **kw: ('own_bound', a, kw))
    result = x.inspect_scientific(Path('/own_plan.json'), 'a' * 64, admitted=False)
    assert result == ('own_bound', (Path('/own_plan.json'), 'a' * 64), {'admitted': False})


def test_relative_scientific_score_context_reuses_provider_and_projects_exact_original_arrays(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    target = relative_initial_targets(); provider = object()
    fit = {'provider': provider, 'normalization': {'own': True}, 'input_binding': {'same': True}}
    context = {'provider': provider, 'normalization': fit['normalization'], 'input_binding': fit['input_binding'],
        'rows': 7, 'population_role': 'SCORE', 'feature_archive_decodes': 0, 'truth': {'issue_ns': target['issue_ns']}, 'source_rows': target['source_rows']}
    inputs = {key: ref('/' + key + '.json') for key in ('fold_manifest', 'reference_event_certificate', 'reference_events_arrays',
        'reference_primary_model_schema', 'task_contract', 'relative_fit_certificate', 'relative_fit_statistics')}
    cert = {'array_headers': {'bound': True}}; docs = {value['path']: {} for value in inputs.values()}; docs[inputs['reference_event_certificate']['path']] = cert
    monkeypatch.setattr(x.base, 'read', lambda binding: docs[binding['path']])
    def load(binding, **kw):
        assert kw == {'population': 'score', 'shared_provider': provider}; return context
    monkeypatch.setattr(x.data, 'load_context', load)
    events = {key: np.arange(7) for key in x.RELATIVE_SOURCE_KEYS}
    monkeypatch.setattr(x, 'decode_npz', lambda binding, headers: events)
    calls = []
    def project(**kw):
        assert set(kw['source_arrays']) == set(x.RELATIVE_SOURCE_KEYS)
        assert kw['source_certificate_ref'] == inputs['reference_event_certificate'] and kw['source_schema_ref'] == inputs['reference_primary_model_schema']
        assert kw['max_rows'] == 7 and kw['expected_known_rows'] == 5
        calls.append(kw); return target, {'own_SCORE_certificate': True}
    monkeypatch.setattr(evidence, 'project_relative_path_score_targets', project)
    plan = {'inputs': inputs, 'metadata': {'SCORE_rows': 7, 'SCORE_known_rows': 5,
        'SCORE_issue_ns_sha256': x.base.digest(target['issue_ns']), 'SCORE_source_rows_sha256': x.base.digest(target['source_rows'])}}
    actual, own = x._relative_scientific_score_context(plan, fit)
    assert actual is context and own is target and actual['relative_source_events'] is events and len(calls) == 1
    context['source_rows'] = context['source_rows'] + 1
    with pytest.raises(ValueError, match='RELATIVE_SCI_SCORE_CONTEXT_JOIN'):
        x._relative_scientific_score_context(plan, fit)


def test_relative_scientific_diagnostic_adapter_seven_frozen_packets_no_second_rms(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    primary = {'issue_ns': np.arange(3, dtype=np.int64), 'source_rows': np.arange(3, dtype=np.int64) + 10,
        'regression': np.arange(105, dtype=np.float64).reshape(3, 35), 'regression_prediction_valid': np.ones((3, 35), bool),
        'event_logits': np.zeros((3, 40), np.float64), 'event_prediction_valid': np.ones((3, 40), bool)}
    path = tmp_path / 'PRIMARY.npz'; np.savez(path, **primary)
    headers = {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': x.base.digest(value)} for key, value in primary.items()}
    docs = {'primary_result': {'SCORE_predictions': {'metadata': {'raw_ATR': True}}}}
    ref_inputs = {'primary_result': ref('/primary_result.json')}
    payloads = {'primary': {'input_key': 'primary_arrays', 'metadata_key': 'primary_result', 'headers_path': None},
        'events': {'input_key': 'events_arrays'}}
    for name in ('targets', 'episode_context', *('prediction_' + name for name in x.ancestry.ACT_MODEL_NAMES)):
        key = name + '_metadata'; docs[key] = {'array_headers': {}}
        ref_inputs[key] = ref('/' + key + '.json'); payloads[name] = {'input_key': name + '_arrays', 'metadata_key': key, 'headers_path': ['array_headers']}
    reference = {'inputs': ref_inputs, 'payloads': payloads, 'primary_headers': headers}
    inputs = {'reference_plan': ref('/reference_plan.json'), 'reference_primary_arrays': x.base.ref(path),
        **{'reference_' + key: value for key, value in ref_inputs.items()},
        **{'reference_' + value['input_key']: ref('/' + value['input_key'] + '.npz') for key, value in payloads.items() if key != 'primary'},
        **{key: ref('/' + key + '.json') for key in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics')}}
    lookup = {value['path']: docs[key] for key, value in ref_inputs.items()}; lookup['/reference_plan.json'] = reference
    lookup.update({inputs[key]['path']: {} for key in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics')})
    monkeypatch.setattr(x.base, 'read', lambda binding: lookup[binding['path']])
    monkeypatch.setattr(x, 'decode_npz', lambda *a: {'frozen': True})
    def review(**kw):
        assert set(kw['primary_predictions']) == set(x.ancestry.PRIMARY_CONSUMED)
        assert np.array_equal(kw['primary_predictions']['regression'], primary['regression'])
        assert kw['primary_prediction_metadata'] == {'raw_ATR': True}
        return {'preference_UP': np.ones(3, bool)}, {'chosen_direction_reference': {'preference_UP': 'always_UP_same_issues'}}
    monkeypatch.setattr(evidence, 'review_relative_path_mean_outputs', review)
    monkeypatch.setattr(x.ancestry, '_six_side_causal_report', lambda *a: ({'models': {}}, np.ones(3, bool)))
    counts = {'frozen_prediction_packet_loads': 0}
    result = x._relative_scientific_diagnostics({'inputs': inputs, 'metadata': {'model_contract': {}, 'SCORE_rows': 3}},
        {'relative_source_events': {}, 'relative_score_certificate': {}}, {}, {}, {'array_headers': {}}, {}, counts)
    assert counts['frozen_prediction_packet_loads'] == 7 and result['chosen_path_references']['preference_UP']['reference'] == 'always_UP_same_issues'


def test_relative_fit_diagnostic_inspect_dispatch_before_old_model(monkeypatch):
    monkeypatch.setattr(x.base, 'REPO', Path.cwd().resolve())
    monkeypatch.setattr(x.base, 'git', lambda *args: 'work/gx1-current')
    monkeypatch.setattr(x.base, 'read', lambda _: {'kind': 'relative_path_fit_diagnostic'})
    sentinel = object()
    monkeypatch.setattr(x, 'inspect_relative_path_fit_diagnostic', lambda *args, **kwargs: sentinel)
    assert x.inspect(Path('/tmp/diagnostic.json'), 'a' * 64, admitted=False) is sentinel


def test_relative_fit_diagnostic_loads_three_cached_packets_and_blocks_stat_refit(monkeypatch, tmp_path):
    import gx1.audit.native_ta_feature_evidence_v1 as evidence
    target = {'issue_ns': np.array([1, 2], np.int64), 'contrast_mask': np.array([[True,True],[False,False]])}
    forecast = {'issue_ns': target['issue_ns']}
    names = ('relative_fit_arrays', 'relative_fit_certificate', 'task_contract', 'relative_fit_statistics', 'initial_score',
             'fit_pass001_arrays', 'fit_pass001_score', 'fit_pass002_arrays', 'fit_pass002_score', 'sci_result', 'data_result')
    inputs = {k: ref('/tmp/' + k) for k in names}
    docs = {'relative_fit_certificate': {'array_headers': {}}, 'task_contract': {}, 'relative_fit_statistics': {},
            'initial_score': {'metrics': {'initial': True}}}
    for index in (1, 2): docs['fit_pass00' + str(index) + '_score'] = {'prediction': {'array_headers': {}}, 'metrics': {'pass': index}}
    monkeypatch.setattr(x.base, 'read', lambda binding: docs[Path(binding['path']).name])
    calls = []
    def decode(binding, headers):
        key = Path(binding['path']).name; calls.append(key)
        return target if key == 'relative_fit_arrays' else forecast
    monkeypatch.setattr(x, 'decode_npz', decode)
    owner = SimpleNamespace(fit_relative_path_statistics=lambda **kwargs: pytest.fail('statistic refit escaped guard'))
    monkeypatch.setattr(x, 'model_owner', lambda: owner)
    def diagnose(**kwargs):
        assert kwargs['targets'] is target and set(kwargs['predictions_by_pass']) == {'FIT_PASS001','FIT_PASS002'}
        assert kwargs['reported_fit_metrics'] == {'FIT_PASS001': {'pass': 1}, 'FIT_PASS002': {'pass': 2}}
        assert kwargs['initial_metrics'] == {'initial': True} and kwargs['max_rows'] == 2
        with pytest.raises(RuntimeError, match='STAT_FIT_FORBIDDEN'): owner.fit_relative_path_statistics()
        return {'diagnosed': True}
    monkeypatch.setattr(evidence, 'relative_path_fit_error_decomposition', diagnose)
    saved = []
    monkeypatch.setattr(x.base, 'publish_json', lambda root, name, value: saved.append((name, value)) or ref(root / name))
    zero = ('model_constructions','NN_forwards','optimizer_constructions','optimizer_updates','backward_calls','target_statistics_fits',
            'normalization_fits','provider_packet_gathers','raw_feature_materializations','SCORE_rows','TEST_rows')
    limits = dict.fromkeys(zero, 0); limits.update(input_npz_decodes=3,input_rows=2,known_rows=1,unknown_rows=1,forecast_rows=4,diagnostic_calls=1)
    plan = {'inputs': inputs, 'limits': limits, 'metadata': {'FIT_rows': 2}}
    result = x.relative_path_fit_diagnostic(plan, ref(tmp_path/'PLAN.json'), tmp_path)
    assert calls == ['relative_fit_arrays','fit_pass001_arrays','fit_pass002_arrays']
    assert result['complete'] is True and result['counts'] == limits and result['CUDA_initialized'] is False
    assert saved == [('FIT_ERROR_DECOMPOSITION.json', {'diagnosed': True})]


def test_relative_reverse_mapping_preserves_both_complete_passes_tail_and_native_rows():
    active = np.arange(2678, 70579, dtype=np.int64)
    schedule = {'batch_rows': 96, 'batches_per_pass': 708, 'canonical_batch_order': list(range(707, -1, -1))}
    for pass_index in range(2):
        batches = [x._relative_reverse_scientific_batch(schedule, active, pass_index * 708 + offset + 1) for offset in range(708)]
        assert [index for index, _ in batches] == list(range(707, -1, -1))
        assert len(batches[0][1]) == 29 and len(batches[-1][1]) == 96
        joined = np.concatenate([take for _, take in batches])
        assert len(joined) == 67901 and np.array_equal(np.sort(joined), active)
        assert all(np.array_equal(take, active[index * 96:min((index + 1) * 96, len(active))]) for index, take in batches)


def test_relative_reverse_trajectory_binds_exact_actual_batch_hashes():
    active = np.arange(2678, 70579, dtype=np.int64); issue = np.arange(70579, dtype=np.int64) * 300_000_000_000
    target = {'issue_ns': issue, 'source_rows': np.arange(70579, dtype=np.int64) + 100,
        'contrast_mask': np.repeat((np.arange(70579) >= 2678)[:, None], 2, axis=1)}
    plan = {'variant': x.RELATIVE_REVERSE_VARIANT, 'metadata': {'model_contract': {}, 'runtime': {'library_versions': {}, 'gpu': {}}},
        'inputs': {key: ref('/' + key + '.json') for key in ('normalization', 'task_contract', 'relative_fit_certificate', 'relative_fit_statistics',
            'relative_full_axis_proof', 'factory_reference')},
        'schedule': {'batch_rows': 96, 'batches_per_pass': 708, 'canonical_batch_order': list(range(707, -1, -1))}}
    trajectory = x._relative_scientific_trajectory(plan, ['readout.weight'], active, target, {})
    assert trajectory['schedule'] == plan['schedule'] and len(trajectory['canonical_batch_bindings']) == 708
    for cursor in (1, 2, 708, 709, 1416):
        index, take = x._relative_reverse_scientific_batch(plan['schedule'], active, cursor)
        binding = trajectory['canonical_batch_bindings'][index]
        assert binding == {'canonical_active_batch': index, 'rows': len(take), 'issue_ns_sha256': x.base.digest(issue[take]),
            'source_rows_sha256': x.base.digest(target['source_rows'][take])}
    plan.pop('variant')
    assert 'canonical_batch_bindings' not in x._relative_scientific_trajectory(plan, ['readout.weight'], active, target, {})


def test_relative_reverse_fit_decomposition_reuses_memory_no_forward_decode_or_statfit(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    keys = ('full_rows', 'known_rows', 'unknown_rows', 'issue_ns_sha256', 'source_rows_sha256', 'common_known_mask_sha256',
        'fit_task_contract_sha256', 'fit_target_certificate_sha256', 'fit_statistics_sha256')
    reference = {key: key for key in keys}; reference['passes'] = {}
    current = copy.deepcopy(reference)
    fields = ('raw_MSE', 'normalized_MSE', 'bias_squared', 'prediction_centered_variance', 'covariance_benefit_2Cov')
    for name in ('FIT_PASS001', 'FIT_PASS002'):
        reference['passes'][name] = {'equal_mean_normalized_MSE': 1., 'targets': {target: {key: .5 for key in fields} for target in ('D_MFE', 'D_upperMAE')}}
        current['passes'][name] = {'equal_mean_normalized_MSE': .9, 'targets': {target: {key: .4 for key in fields} for target in ('D_MFE', 'D_upperMAE')}}
    inputs = {key: ref('/' + key + '.json') for key in ('task_contract', 'initial_score', 'order_reference_decomposition', 'order_reason')}
    docs = {inputs['task_contract']['path']: {}, inputs['initial_score']['path']: {'metrics': {'own_INITIAL': True}},
        inputs['order_reference_decomposition']['path']: reference}
    monkeypatch.setattr(x.base, 'read', lambda value: docs[value['path']])
    owner = SimpleNamespace(fit_relative_path_statistics=lambda *a: pytest.fail('statfit escaped guard'))
    monkeypatch.setattr(x, 'model_owner', lambda: owner)
    monkeypatch.setattr(x, 'decode_npz', lambda *a: pytest.fail('reloaded cached payload'))
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('NPZ decode'))
    monkeypatch.setattr(x, '_relative_qualification_forward', lambda *a: pytest.fail('extra NN forward'))
    targets = {'same_memory': True}; predictions = {name: {'same_memory': name} for name in reference['passes']}; calls = []
    def pure(**kw):
        assert kw['targets'] is targets and kw['predictions_by_pass'] is predictions
        with pytest.raises(RuntimeError, match='RELATIVE_REVERSE_STAT_FIT_FORBIDDEN'): owner.fit_relative_path_statistics()
        calls.append(kw); return current
    monkeypatch.setattr(evidence, 'relative_path_fit_error_decomposition', pure)
    scores = {name: {'metrics': {}} for name in reference['passes']}; preds = {name: {'array_headers': {}} for name in reference['passes']}
    result = x._relative_scientific_fit_decomposition({'inputs': inputs, 'metadata': {'FIT_rows': 70579}}, ref('/new_plan.json'), tmp_path,
        targets, {}, {}, predictions, scores, preds)
    saved = json.loads(Path(result['path']).read_text())
    assert len(calls) == 1 and saved['decomposition'] == current and saved['reference_decomposition'] == inputs['order_reference_decomposition']
    assert saved['reverse_minus_reference']['FIT_PASS002']['targets']['D_upperMAE']['bias_squared'] == pytest.approx(-.1)
    current['common_known_mask_sha256'] = 'different'
    with pytest.raises(ValueError, match='RELATIVE_REVERSE_DECOMPOSITION_POPULATION_MATCH'):
        x._relative_scientific_fit_decomposition({'inputs': inputs, 'metadata': {'FIT_rows': 70579}}, ref('/new_plan.json'), tmp_path,
            targets, {}, {}, predictions, scores, preds)


def test_relative_scientific_unknown_order_variant_rejected_before_runtime(monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda *a: pytest.fail('runtime for unknown variant'))
    with pytest.raises(ValueError, match='RELATIVE_SCI_VARIANT'):
        x.build_relative_scientific_plan(name='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_004', source_owners={}, runtime={},
            acceptance=ref('/acceptance.json'), variant='random_shuffle')


def test_fit_mtf_audit_builder_metadata_only_exact_scope_and_coverage_witness(monkeypatch, tmp_path):
    policy, cert, docs, _, _, head = relative_metadata_fixture(monkeypatch, tmp_path)
    event = policy['native_m5_price_path_research_20261202_001_events_001']; coverage = ref('/synthetic/COVERAGE.json')
    docs[event['result']['path']] = {'coverage': coverage}; docs[coverage['path']] = {'own_fold_populations': {'F1_FIT': {'existing': True}}}
    scope = {'inputs': {'original_FIT_arrays': cert['arrays'], 'original_FIT_certificate': ref('/synthetic/F1_FIT_CERTIFICATE.json'),
        'original_model_schema': cert['model_schema']}, 'fixed_timeframes': ['M5', 'M15', 'H1', 'H4', 'D1'],
        'full_FIT_rows': 70579, 'source_array_keys': list(x.RELATIVE_SOURCE_KEYS)}
    policy['current_work'][x.WORK_KEY]['next_FIT_MTF_target_audit'] = scope
    x.base.POLICY.write_text(json.dumps(policy))
    witnessed = []; monkeypatch.setattr(x, 'parent_metadata_witness', lambda *args: witnessed.append(args))
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('metadata decoded target payload'))
    p = x.build_fit_mtf_target_audit_plan(name='FIT_MTF_TARGET_AUDIT_20261203_001', source_owners={})
    assert p['kind'] == 'fit_mtf_target_audit' and p['source_commit'] == head and p['inputs']['coverage'] == coverage
    assert len(witnessed) == 1 and witnessed[0][0]['coverage'] == coverage and witnessed[0][2]['coverage'] is docs[coverage['path']]
    assert p['payload_stat'].keys() == {'fit_arrays'} and p['path_summary_quantiles'] == x.SCI_QUANTILES
    assert p['limits']['input_npz_decodes'] == 1 and p['limits']['source_arrays_decoded'] == 12
    assert p['limits']['timeframes'] == 5 and p['limits']['input_rows'] == 70579 and p['limits']['diagnostic_calls'] == 1
    assert all(p['limits'][key] == 0 for key in ('model_constructions', 'NN_forwards', 'optimizer_updates', 'target_statistics_fits', 'SCORE_rows', 'TEST_rows'))
    assert not any(p[key] for key in ('training_authorized', 'target_statistics_authorized', 'scientific_fit_authorized', 'SCORE_read_allowed'))
    scope['inputs']['original_FIT_arrays'] = ref('/forbidden_SCORE.npz'); x.base.POLICY.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='FIT_MTF_AUDIT_EXACT_SCOPE'):
        x.build_fit_mtf_target_audit_plan(name='FIT_MTF_TARGET_AUDIT_20261203_001', source_owners={})
    assert len(witnessed) == 1


def test_fit_mtf_audit_decodes_only_twelve_views_with_strict_inventory_bytes_and_no_statfit(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    source = {key: np.arange(4, dtype=np.int64) for key in x.RELATIVE_SOURCE_KEYS}
    source['unselected_member'] = np.arange(2, dtype=np.float32)
    path = tmp_path / 'ORIGINAL.npz'; np.savez(path, **source)
    inputs = {'fit_arrays': x.base.ref(path), **{key: ref('/' + key + '.json') for key in ('fit_certificate', 'source_schema', 'coverage', 'events_result')}}
    cert = {'array_headers': {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': x.base.digest(value)} for key, value in source.items()}}
    docs = {inputs['fit_certificate']['path']: cert, inputs['source_schema']['path']: {'original_schema': True}, inputs['coverage']['path']: {'original_coverage': True}}
    monkeypatch.setattr(x.base, 'read', lambda value: docs[value['path']])
    with np.load(path, allow_pickle=False) as opened: archive_class = type(opened)
    get = archive_class.__getitem__; decoded = []
    def tracked(archive, key): decoded.append(key); return get(archive, key)
    monkeypatch.setattr(archive_class, '__getitem__', tracked)
    owner = SimpleNamespace(fit_relative_path_statistics=lambda *a: pytest.fail('statistics fitting escaped guard'))
    monkeypatch.setattr(x, 'model_owner', lambda: owner)
    report = {'full_rows': 4, 'timeframes': ['M5', 'M15', 'H1', 'H4', 'D1'], **dict.fromkeys(('target_statistics_fits', 'model_constructions',
        'NN_forwards', 'optimizer_updates', 'SCORE_rows', 'TEST_rows', 'new_target_materializations'), 0)}
    calls = []
    def review(**kw):
        assert set(kw['source_arrays']) == set(x.RELATIVE_SOURCE_KEYS) and kw['source_certificate'] is cert
        assert kw['coverage'] is docs[inputs['coverage']['path']] and kw['path_summary_quantiles'] == x.SCI_QUANTILES
        assert kw['provenance']['source_arrays'] == inputs['fit_arrays'] and kw['provenance']['coverage'] == inputs['coverage']
        with pytest.raises(RuntimeError, match='FIT_MTF_AUDIT_STAT_FIT_FORBIDDEN'): owner.fit_relative_path_statistics()
        calls.append(kw); return report
    monkeypatch.setattr(evidence, 'review_fit_mtf_path_geometry', review)
    zero = ('model_constructions', 'NN_forwards', 'optimizer_constructions', 'optimizer_updates', 'backward_calls', 'target_statistics_fits',
        'normalization_fits', 'provider_packet_gathers', 'raw_feature_materializations', 'SCORE_rows', 'TEST_rows')
    limits = dict.fromkeys(zero, 0); limits.update(input_npz_decodes=1, source_arrays_decoded=12, input_rows=4, timeframes=5, diagnostic_calls=1)
    p = {'inputs': inputs, 'metadata': {'FIT_rows': 4}, 'timeframes': report['timeframes'], 'path_summary_quantiles': x.SCI_QUANTILES, 'limits': limits}
    result = x.fit_mtf_target_audit(p, ref('/PLAN.json'), tmp_path)
    assert decoded == list(x.RELATIVE_SOURCE_KEYS) and len(calls) == 1 and result['counts'] == limits
    assert json.loads((tmp_path / 'FIT_MTF_TARGET_AUDIT.json').read_text()) == report
    extra = cert['array_headers'].pop('unselected_member'); decoded.clear()
    with pytest.raises(ValueError, match='FIT_MTF_AUDIT_ARCHIVE_INVENTORY'):
        x.fit_mtf_target_audit(p, ref('/PLAN.json'), tmp_path)
    assert not decoded and len(calls) == 1
    cert['array_headers']['unselected_member'] = extra; cert['array_headers']['issue_ns']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='FIT_MTF_AUDIT_VIEW_BYTES:issue_ns'):
        x.fit_mtf_target_audit(p, ref('/PLAN.json'), tmp_path)
    assert len(calls) == 1 and not torch.cuda.is_initialized()


def test_fit_mtf_audit_inspect_dispatch_before_any_old_model_requirements(monkeypatch):
    monkeypatch.setattr(x.base, 'REPO', Path.cwd().resolve()); monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current')
    monkeypatch.setattr(x.base, 'read', lambda _: {'kind': 'fit_mtf_target_audit'})
    expected = object(); monkeypatch.setattr(x, 'inspect_fit_mtf_target_audit', lambda *a, **kw: expected)
    assert x.inspect(Path('/fit_audit.json'), 'a' * 64, admitted=False) is expected


def test_h4_data_builder_metadata_only_binds_adopted_design_and_completed_audit(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    policy, cert, docs, _, _, head = relative_metadata_fixture(monkeypatch, tmp_path)
    event = policy['native_m5_price_path_research_20261202_001_events_001']; coverage = ref('/synthetic/COVERAGE.json')
    docs[event['result']['path']] = {'coverage': coverage}; docs[coverage['path']] = {}
    refs = {key: ref('/synthetic/audit_' + key + '.json') for key in (*x.ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest')}
    limits = {'NN_forwards': 0, 'target_statistics_fits': 0}
    docs.update({value['path']: {} for value in refs.values()})
    docs[refs['plan']['path']] = {'stage': 'audit', 'limits': limits}
    diagnostic = ref('/synthetic/audit_diagnostic.json')
    docs[refs['result']['path']] = {'complete': True, 'kind': 'fit_mtf_target_audit', 'counts': limits, 'diagnostic': diagnostic}
    h4 = {'known_rows': 60215, 'unknown_rows': 10364, 'source_coordinate_columns': list(range(22, 28)), 'known_mask_sha256': 'h' * 64,
        'hindsight_geometry': {key: {'count': count} for key, count in (('UP',15176), ('DOWN',15959), ('tie',24), ('disagreement',29056))}}
    docs[diagnostic['path']] = {'full_rows': 70579, 'per_timeframe': {'H4': h4}, 'source_refs': {
        'source_arrays': cert['arrays'], 'source_certificate': ref('/synthetic/F1_FIT_CERTIFICATE.json'), 'source_schema': cert['model_schema'], 'coverage': coverage}}
    design_ref, reason_ref = ref('/synthetic/design.json'), ref('/synthetic/reason.json')
    design = {'schema_version': 'gx1_h4_conservative_bound_preference_design_v1', 'reason': reason_ref,
        'task': {'full_axis': 70579, 'known': 60215, 'classes': ['UP','DOWN','UNRESOLVED'], 'own_FIT_prior_counts': [15176,15959,29080]}}
    docs[design_ref['path']] = design; docs[reason_ref['path']] = {**{key: refs[key] for key in ('plan','claim','result','terminal')}, 'diagnostic': diagnostic}
    policy['audit'] = {key: refs[key] for key in ('plan','claim','result','terminal')}
    policy['audit'].update({label+'_backup': {key: refs[label+'_'+key] for key in ('receipt','manifest')} for label in ('SOURCE','FINAL')})
    work = policy['current_work'][x.WORK_KEY]; work['next_FIT_MTF_target_audit'] = {'plan': refs['plan'], 'review': reason_ref}
    work['next_H4_conservative_preference_candidate'] = {'design': design_ref, 'reason': reason_ref}
    x.base.POLICY.write_text(json.dumps(policy))
    witnessed = []; monkeypatch.setattr(x, 'parent_metadata_witness', lambda *a: witnessed.append(a))
    calls = []
    monkeypatch.setattr(evidence, 'h4_preference_fit_contract', lambda **kw: calls.append(kw) or {'own_H4_task': True})
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('metadata decoded source payload'))
    p = x.build_h4_preference_fit_data_plan(name='H4_PREFERENCE_FIT_DATA_20261203_001', source_owners={})
    assert p['kind'] == 'h4_preference_fit_data' and p['source_commit'] == head and set(p['parents']) == {'events','audit'}
    assert len(witnessed) == 1 and 'design' not in witnessed[0][2] and p['inputs']['design'] == design_ref
    assert calls[0]['expected_class_counts'] == [15176,15959,29080] and calls[0]['design_ref'] == design_ref
    assert p['limits']['class_prior_fits'] == p['limits']['target_statistics_fits'] == p['limits']['target_projections'] == 1
    assert p['limits']['known_rows'] == 60215 and p['limits']['unknown_rows'] == 10364 and not p['training_authorized']
    assert p['class_prior_fit_authorized'] and p['target_statistics_authorized'] and p['payload_stat'].keys() == {'fit_arrays'}
    h4['hindsight_geometry']['UP']['count'] -= 1
    with pytest.raises(ValueError, match='H4_DATA_ADOPTED_DESIGN_AUDIT'):
        x.build_h4_preference_fit_data_plan(name='H4_PREFERENCE_FIT_DATA_20261203_001', source_owners={})
    assert len(calls) == 1


def test_h4_data_publishes_only_own_int64_targets_task_prior_certificate_and_axis(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    source = {key: np.arange(4, dtype=np.int64) for key in x.RELATIVE_SOURCE_KEYS}
    source['unselected_member'] = np.arange(2, dtype=np.float64); path = tmp_path / 'ORIGINAL.npz'; np.savez(path, **source)
    inputs = {'fit_arrays': x.base.ref(path), **{key: ref('/'+key+'.json') for key in ('fit_certificate','source_schema','design','audit_diagnostic')}}
    source_cert = {'array_headers': {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': x.base.digest(value)} for key,value in source.items()}}
    monkeypatch.setattr(x.base, 'read', lambda value: source_cert if value == inputs['fit_certificate'] else {} if value == inputs['source_schema'] else json.loads(Path(value['path']).read_text()))
    target = {'issue_ns': np.arange(4, dtype=np.int64), 'source_rows': np.arange(4, dtype=np.int64)+100,
        'preference_class': np.array([0,1,2,-1],np.int64), 'preference_mask': np.array([True,True,True,False]),
        'preference_available_ns': np.array([20,21,22,-1],np.int64)}
    headers = {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': x.base.digest(value)} for key,value in target.items()}
    cert = {'class_counts': [1,1,1], 'array_headers': headers}; task = {'own_H4_task': True}; calls = []
    def project(**kw):
        assert set(kw['source_arrays']) == set(x.RELATIVE_SOURCE_KEYS) and kw['source_certificate'] is source_cert
        calls.append('project'); return target, cert
    def prior(**kw):
        assert kw['targets'] is target and kw['target_certificate'] is cert and kw['task_contract'] is task
        task_ref = kw['task_contract_ref']; assert json.loads(Path(task_ref['path']).read_text()) == task and x.base.ref(task_ref['path']) == task_ref
        assert not (tmp_path/'FIT_H4_PREFERENCE_TARGETS.npz').exists()
        calls.append('prior'); return {'class_counts': [1,1,1], 'task_contract': task_ref, 'probabilities': [1/3]*3}
    monkeypatch.setattr(evidence, 'project_h4_preference_fit_targets', project); monkeypatch.setattr(evidence, 'fit_h4_preference_class_prior', prior)
    zero = ('model_constructions','NN_forwards','optimizer_constructions','optimizer_updates','backward_calls','normalization_fits',
        'provider_packet_gathers','raw_feature_materializations','SCORE_rows','TEST_rows')
    limits = dict.fromkeys(zero,0); limits.update(input_npz_decodes=1,source_arrays_decoded=12,input_rows=4,known_rows=3,unknown_rows=1,
        target_projections=1,class_prior_fits=1,target_statistics_fits=1,output_npz_prepublication_validations=1,output_npz_writes=1,output_npz_readbacks=1)
    p = {'inputs': inputs, 'task_contract': task, 'limits': limits, 'metadata': {'FIT_rows':4,'known_rows':3,'unknown_rows':1,'class_counts':[1,1,1],
        'fit_cutoff_ns':50,'issue_ns_sha256':x.base.digest(target['issue_ns']),'source_rows_sha256':x.base.digest(target['source_rows']),
        'common_known_mask_sha256':x.base.digest(target['preference_mask'])}}
    result = x.h4_preference_fit_data(p, ref('/PLAN.json'), tmp_path)
    assert calls == ['project','prior'] and result['counts'] == limits and not result['CUDA_initialized']
    assert {file.name for file in tmp_path.iterdir() if file.name != 'ORIGINAL.npz'} == {'TASK_CONTRACT.json','FIT_H4_PREFERENCE_TARGETS.npz',
        'FIT_H4_PREFERENCE_CERTIFICATE.json','FIT_H4_CLASS_PRIOR.json','FULL_AXIS_PROOF.json'}
    with np.load(result['FIT_preference_arrays']['path'], allow_pickle=False) as saved:
        assert set(saved.files) == set(x.H4_PREFERENCE_TARGET_KEYS) and saved['preference_class'].dtype == np.int64
        assert saved['preference_class'].tolist() == [0,1,2,-1] and saved['preference_available_ns'][-1] == -1
    proof = json.loads(Path(result['full_axis_proof']['path']).read_text())
    assert proof['arrays'] == result['FIT_preference_arrays'] and proof['class_prior'] == result['FIT_class_prior'] and not proof['input_normalization_refit']
    bad = tmp_path/'bad'; bad.mkdir(); target['preference_class'] = target['preference_class'].astype(np.int8)
    with pytest.raises(ValueError, match='H4_DATA_TARGET_ARRAYS'):
        x.h4_preference_fit_data(p, ref('/PLAN.json'), bad)
    assert not list(bad.iterdir())


@pytest.mark.parametrize('admitted', [False,True])
def test_h4_data_inspect_requires_both_exact_prior_authorizations_before_payload(monkeypatch, admitted):
    p,b,policy = gate(monkeypatch,admitted); old_read = x.base.read
    p.update(kind='h4_preference_fit_data',schema_version=x.SCHEMA+'_plan',source_commit='f'*40,name='H4_PREFERENCE_FIT_DATA_20990101_999',
        output_root='/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_PREFERENCE_FIT_DATA_20990101_999')
    sources = {key:'b'*64 for key in (x.SELF_PATH,x.SELF_TEST,x.MODEL_PATH,'gx1/audit/native_ta_feature_evidence_v1.py','tests/test_native_ta_feature_evidence_v1.py')}
    p['source_owners'] = sources; p['inputs'] = {'fit_arrays':ref('/ORIGINAL_FIT.npz')}
    g = policy[p['stage']]; g.update(class_prior_fit_authorized=admitted,target_statistics_authorized=admitted)
    old_read(g['source_qualification'])['source_owner_scopes'][x.SCHEMA] = sources
    manifest = old_read(g['SOURCE_backup']['manifest']); manifest['files'] = [b,g['source_qualification'],*[{'path':str(x.base.REPO/key),'sha256':value}for key,value in sources.items()]]
    old_read(g['SOURCE_backup']['receipt'])['members_verified'] = len(manifest['files'])
    pref = ref('/policy.json'); monkeypatch.setattr(x.base,'ref',lambda _:pref)
    monkeypatch.setattr(x.base,'read',lambda value:p if value==b else policy if value==pref else old_read(value))
    monkeypatch.setattr(x.base,'git',lambda *a:'work/gx1-current' if a==('branch','--show-current') else 'f'*40 if a==('rev-parse','HEAD') else '')
    monkeypatch.setattr(x.base,'sha',lambda _:'b'*64); monkeypatch.setattr(x,'build_h4_preference_fit_data_plan',lambda **kw:copy.deepcopy(p))
    guards=[]; monkeypatch.setattr(x.ancestry,'payload_guard',lambda value:guards.append(value)or{'denied_attempts':0})
    actual = x.inspect_h4_preference_fit_data(Path(b['path']),b['sha256'],admitted=admitted)
    assert actual[0] is p and len(guards)==1 and set(guards[0]['payloads'])=={'fit_arrays','own_h4_targets'}
    for flag in ('class_prior_fit_authorized','target_statistics_authorized'):
        g[flag]=not admitted
        with pytest.raises(ValueError,match='H4_DATA_EXACT_PRIOR_GATE'):
            x.inspect_h4_preference_fit_data(Path(b['path']),b['sha256'],admitted=admitted)
        g[flag]=admitted
    assert len(guards)==1


# Own H4 qualification uses tiny CPU models; no genuine model/data/CUDA.
def h4_qualification_fixture(monkeypatch, tmp_path):
    import random
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    target = {'issue_ns': np.arange(7,dtype=np.int64)*300_000_000_000, 'source_rows': np.arange(7,dtype=np.int64)+100,
        'preference_class': np.array([-1,0,1,-1,2,2,2],np.int64), 'preference_mask': np.array([False,True,True,False,True,True,True])}
    mask = target['preference_mask']; active = np.flatnonzero(mask).astype(np.int64)
    target['preference_available_ns'] = np.where(mask,target['issue_ns']+240*60_000_000_000,-1)
    cert = {'rows':7,'known_rows':5,'unknown_rows':2,'class_counts':[1,1,3],'fit_cutoff_ns':10**16,
        'array_headers':{k:{'dtype':v.dtype.str,'shape':list(v.shape),'sha256':x.base.digest(v)}for k,v in target.items()},
        **{key:x.base.digest(value)for key,value in (('common_known_mask_sha256',mask),('active_FIT_rows_sha256',active),
            ('active_FIT_issue_ns_sha256',target['issue_ns'][active]),('active_FIT_source_rows_sha256',target['source_rows'][active]))}}
    prior = evidence._seal({'schema_version':evidence._H4_PREFERENCE_SCHEMA+'_FIT_class_prior','class_order':['UP','DOWN','UNRESOLVED'],
        'class_counts':[1,1,3],'probabilities':[.2,.2,.6],'rows':7,'known_rows':5,'unknown_rows':2})
    spec = {'contract_sha256':'c'*64,'model_function':x.H4_MODEL_FUNCTION,'class_order':prior['class_order'],
        'initial_logits_float32':np.log(np.asarray(prior['probabilities'],np.float64)).astype(np.float32).astype(float).tolist()}
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.backbone=torch.nn.Module();self.backbone.projection=torch.nn.Linear(2,3);self.backbone.dropout=torch.nn.Dropout(.2)
            self.backbone.excluded=torch.nn.Linear(3,2)
            for p in self.backbone.excluded.parameters():p.requires_grad_(False)
            self.readout=torch.nn.Linear(3,3);self.register_buffer('nonpersistent',torch.arange(2.),persistent=False)
            with torch.no_grad():self.readout.weight.zero_();self.readout.bias.copy_(torch.tensor(spec['initial_logits_float32']))
            self.research_objective=spec
        def trainable_named_parameters(self):return tuple((n,p)for n,p in self.named_parameters()if p.requires_grad)
        def trainable_parameters(self):return tuple(p for _,p in self.trainable_named_parameters())
        def forward(self,seq_x):
            z=self.readout(self.backbone.dropout(torch.tanh(self.backbone.projection(seq_x))))
            return {'h4_preference_logits':z,'h4_preference_prediction_valid':torch.ones((len(z),1),dtype=torch.bool,device=z.device)}
    runtime={'library_versions':{'synthetic':'CPU'},'gpu':{'synthetic':True}};models=[]
    def fresh(plan):
        random.seed(7);np.random.seed(7);torch.random.default_generator.manual_seed(7)
        model=Tiny();models.append(model);return model,{'rows':7},target,cert,prior,active,runtime,0.
    monkeypatch.setattr(x,'_h4_qualification_model',fresh);monkeypatch.setattr(x,'cuda_state',x.cpu_state)
    monkeypatch.setattr(x.data,'packet',lambda ctx,take:{'features':{'seq_x':torch.tensor(np.column_stack((take+1,take+2)),dtype=torch.float32)}})
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',lambda:[]);monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',lambda values:None);monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None)
    ids=iter([{'pid':111,'start_ticks':1},{'pid':222,'start_ticks':2}]);monkeypatch.setattr(core,'checkpoint_process_identity',lambda:next(ids))
    stopped=[];monkeypatch.setattr(core,'require_checkpoint_parent_stopped',lambda value:stopped.append(value))
    recipe={'gradient_clip_norm':1.,'optimizer':{'lr':.01,'weight_decay':.0001}}
    inputs={key:ref(tmp_path/(key+'.json'))for key in('normalization',*x.H4_QUALIFICATION_DATA_REFS)}
    inputs['procedure']=x.base.publish_json(tmp_path,'h4_procedure.json',{'recipe':recipe})
    limits={'model_constructions':1,'NN_forwards':4,'provider_packet_gathers':4,'forward_rows':7,'optimizer_constructions':0,
        'optimizer_updates':0,'backward_calls':0,'normalization_fits':0,'target_statistics_fits':0,'raw_feature_materializations':0,
        'SCORE_rows':0,'TEST_rows':0,'checkpoint_writes':1,'checkpoint_readbacks':1,'checkpoint_loads':0,'model_restores':1}
    plan={'role':'initial','model_function':x.H4_MODEL_FUNCTION,'inputs':inputs,'limits':limits,
        'metadata':{'model_contract':spec,'forward_batch_rows':[1,2],'runtime':runtime}}
    return plan,models,stopped,target,cert,prior


def test_h4_initial_full_axis_actual_three_logits_own_proper_metrics_and_capsule(monkeypatch,tmp_path):
    p,models,_,target,cert,prior=h4_qualification_fixture(monkeypatch,tmp_path)
    def no_work(*a,**kw):pytest.fail('INITIAL optimizer/backward')
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',no_work);monkeypatch.setattr(torch.Tensor,'backward',no_work)
    result=x.h4_qualification_initial(p,ref('/own_initial_plan.json'),tmp_path)
    assert result['counts']==p['limits'] and result['whole_state_before']==result['whole_state_after']
    with np.load(result['initial_logits']['arrays']['path'],allow_pickle=False)as saved:
        assert set(saved.files)=={'issue_ns','source_rows','h4_preference_logits','h4_preference_prediction_valid'}
        assert saved['h4_preference_logits'].shape==(7,3) and saved['h4_preference_logits'].dtype==np.float32
        assert np.array_equal(saved['h4_preference_logits'],np.broadcast_to(np.asarray(p['metadata']['model_contract']['initial_logits_float32'],np.float32),(7,3)))
        assert saved['h4_preference_prediction_valid'].shape==(7,1) and saved['h4_preference_prediction_valid'].all()
    score=x.base.read(result['initial_score']);metrics=score['metrics']
    assert metrics['known_valid_rows']==5 and metrics['unknown_rows']==2 and metrics['true_class_counts']==[1,1,3]
    assert metrics['prediction_counts']['UNRESOLVED']==7 and metrics['model']['NLL'] is not None
    assert metrics['own_FIT_prior']['NLL']==pytest.approx(-(.4*np.log(.2)+.6*np.log(.6)))
    assert [batch['rows']for batch in score['batches']]==[2,2,2,1]
    cp=torch.load(result['initial_checkpoint']['path'],weights_only=True);factory=x.base.read(result['factory_reference'])
    assert cp['model_function']==factory['model_function']==x.H4_MODEL_FUNCTION and cp['optimizer_state']is None
    assert cp['optimizer_updates']==0 and cp['class_counts']==[1,1,3]
    for key in x.H4_QUALIFICATION_DATA_REFS:assert cp[key]==factory[key]==p['inputs'][key]
    assert not {'fit_prior','relative_fit_statistics'}&set(cp) and all(p.grad is None for p in models[0].parameters())


def test_h4_genuine_warm_cold_own_sampler_logits_mask_gradient_and_full10(monkeypatch,tmp_path):
    from gx1.audit import native_future_state_training_v1 as train
    p,models,stopped,target,cert,prior=h4_qualification_fixture(monkeypatch,tmp_path)
    initial=tmp_path/'initial';initial.mkdir();ib=x.base.publish_json(tmp_path,'h4_initial_plan.json',p)
    ir=x.h4_qualification_initial(p,ib,initial)
    warm=copy.deepcopy(p);warm.update(role='warm',factory=x.base.read(ir['factory_reference']),qualification_batch_order=[0,2],qualification_parent={'plan':'parent_plan'})
    warm['inputs'].update(factory_reference=ir['factory_reference'],initial_score=ir['initial_score'],parent_plan=ib)
    warm['limits'].update(NN_forwards=2,provider_packet_gathers=2,forward_rows=3,optimizer_constructions=1,optimizer_updates=2,backward_calls=2,
        checkpoint_writes=2,checkpoint_readbacks=2,model_restores=0,loss_only_autograd_grad_calls=1,loss_only_probe_rows=2)
    wb=x.base.publish_json(tmp_path,'h4_warm_plan.json',warm);rw=tmp_path/'warm';rw.mkdir()
    monkeypatch.setattr(x,'_qualification_model',lambda *a:pytest.fail('old SIDE model'))
    monkeypatch.setattr(x,'_relative_qualification_model',lambda *a:pytest.fail('H1 mean model'))
    wr=x.qualification_mechanics(warm,wb,rw)
    assert wr['counts']==warm['limits'] and [s['rows']for s in wr['steps']]==[2,1]
    assert wr['steps'][0]['gradient_witness']['encoder_data_gradient_L2']==0 and wr['steps'][1]['gradient_witness']['encoder_data_gradient_L2']>0
    assert wr['steps'][0]['class_counts']==[1,1,0] and wr['steps'][1]['class_counts']==[0,0,1]
    assert all(len(step['h4_preference_logits_sha256'])==len(step['h4_preference_prediction_valid_sha256'])==64 for step in wr['steps'])
    witness=x.base.read(wr['unknown_gradient_witness'])
    assert witness['selected_rows']==[1,0] and witness['unknown_logit_cells']==3 and witness['known_nonzero_gradient_cells']>0
    assert witness['unknown_direct_gradient_exact_zero'] and witness['NN_forwards']==0
    c1=x.base.read(wr['checkpoints']['CURSOR001']['receipt']);c2=x.base.read(wr['checkpoints']['REFERENCE_CURSOR002']['receipt'])
    cold=copy.deepcopy(warm);cold['role']='cold';cold['inputs'].update(parent_plan=wb,restore_checkpoint=c1['checkpoint'],
        restore_receipt=wr['checkpoints']['CURSOR001']['receipt'],reference_receipt=wr['checkpoints']['REFERENCE_CURSOR002']['receipt'],unknown_gradient_witness=wr['unknown_gradient_witness'])
    cold['limits'].update(NN_forwards=1,provider_packet_gathers=1,forward_rows=1,optimizer_updates=1,backward_calls=1,checkpoint_writes=1,
        checkpoint_readbacks=1,checkpoint_loads=1,model_restores=1,loss_only_autograd_grad_calls=0,loss_only_probe_rows=0)
    rc=tmp_path/'cold';rc.mkdir();monkeypatch.setattr(x,'_h4_unknown_gradient_witness',lambda *a:pytest.fail('cold reran lossprobe'))
    cr=x.qualification_mechanics(cold,ref('/own_cold_plan.json'),rc)
    assert cr['counts']==cold['limits'] and cr['steps']==wr['steps'] and cr['restored_full10_proof']==c1['proof']
    assert all(cr['cold_replay'][k]for k in('full10_bitexact','outside_bitexact','fresh_process')) and stopped==[c1['parent_process']]
    saved=torch.load(cr['checkpoints']['REPLAYED_CURSOR002']['checkpoint']['path'],weights_only=True)
    assert train.checkpoint_proof(saved)==c2['proof'] and saved['scores']['UNKNOWN_DIRECT_LOSS_GRADIENT']==wr['unknown_gradient_witness']
    assert all('excluded'not in name for m in models for name,_ in m.trainable_named_parameters())
    assert all(p.grad is None for m in models for p in m.parameters()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation',['none','axis','unknown','available','class'])
def test_h4_prepare_full_native_join_and_own_known_mask(monkeypatch,tmp_path,mutation):
    p,_,_,target,cert,prior=h4_qualification_fixture(monkeypatch,tmp_path)
    binding={};ctx={'rows':7,'truth':{'issue_ns':target['issue_ns']},'source_rows':target['source_rows'],
        'normalization':{},'input_binding':binding,'provider':SimpleNamespace(input_binding=lambda _:binding)}
    inputs={key:ref('/'+key+'.json')for key in('fold_manifest','h4_fit_certificate','h4_fit_class_prior','h4_fit_arrays')}
    monkeypatch.setattr(x.data,'load_context',lambda *a,**kw:ctx);monkeypatch.setattr(x,'decode_npz',lambda *a:target)
    monkeypatch.setattr(x.base,'read',lambda value:cert if value==inputs['h4_fit_certificate']else prior)
    if mutation=='axis':ctx['source_rows']=ctx['source_rows']+1
    elif mutation=='unknown':target['preference_class'][0]=2
    elif mutation=='available':target['preference_available_ns'][0]=0
    elif mutation=='class':target['preference_class'][1]=2
    if mutation=='none':
        actual=x._h4_prepare({'inputs':inputs});assert actual[0]is ctx and actual[-1].tolist()==[1,2,4,5,6]
    else:
        with pytest.raises(ValueError,match='H4_(ACTUAL_FULL_INPUT_TARGET_JOIN|OWN_KNOWN_CLASS_SAMPLER)'):
            x._h4_prepare({'inputs':inputs})


@pytest.mark.parametrize('role,rows,forwards,updates',[('initial',70579,736,0),('warm',119,2,2),('cold',23,1,1)])
def test_h4_qualification_builder_exact_geometry_and_no_H1_data_calls(monkeypatch,role,rows,forwards,updates):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    inputs={key:ref('/'+key+('.npz'if key in x.H4_QUALIFICATION_PAYLOADS else'.json'))for key in(*x.H4_QUALIFICATION_PAYLOADS,*x.H4_QUALIFICATION_DATA_REFS)}
    facts={'model_contract':{'H4':True},'FIT_rows':70579,'known_rows':60215,'unknown_rows':10364,'class_counts':[15176,15959,29080],
        'FIT_issue_ns_sha256':'i'*64,'FIT_source_rows_sha256':'s'*64,'common_known_mask_sha256':'m'*64,'forward_batch_rows':[1,96],'reference_seed':7}
    factory={**facts,'model_function':x.H4_MODEL_FUNCTION,'initial_only':True,**{key:inputs[key]for key in x.H4_QUALIFICATION_DATA_REFS}}
    result={key:ref('/'+key+'.json')for key in('factory_reference','initial_score','unknown_gradient_witness')}
    result['checkpoints']={name:{'checkpoint':ref('/'+name+'.pt'),'receipt':ref('/'+name+'_RECEIPT.json')}for name in('CURSOR001','REFERENCE_CURSOR002')}
    extras=[value for value in result.values()if'path'in value]+[value for cp in result['checkpoints'].values()for value in cp.values()]
    parent={key:ref('/parent_'+key+'.json')for key in(*x.ancestry.PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest')}
    monkeypatch.setattr(x,'h4_qualification_inputs',lambda:{'inputs':inputs,'parents':{},'architecture':{},'seed':7})
    monkeypatch.setattr(x,'h4_qualification_metadata',lambda *a:facts)
    def closed(value,current_role,**kw):
        assert value==parent and current_role==role and kw=={'model_function':x.H4_MODEL_FUNCTION}
        return {'plan':{'inputs':inputs,'metadata':{'model_contract':facts['model_contract']}},'result':result,
            'witnessed_pairs':{(v['path'],v['sha256'])for v in extras},'source_compatibility':{'own_H4':True}}
    monkeypatch.setattr(x,'_closed_relative_qualification_parent',closed);monkeypatch.setattr(x.base,'read',lambda _:factory)
    for name in('relative_qualification_inputs','relative_qualification_metadata','planning_inputs','prepare'):
        monkeypatch.setattr(x,name,lambda *a,**kw:pytest.fail('H1/SIDE data path'))
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None);monkeypatch.setattr(x.base,'git',lambda *a:'commit')
    monkeypatch.setattr(x,'payload_stat',lambda _:{'synthetic':True})
    plan=x.build_h4_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261203_004',role=role,source_owners={},
        runtime={'source_commit':'commit'},parent=None if role=='initial'else parent)
    assert plan['model_function']==x.H4_MODEL_FUNCTION and (plan['limits']['forward_rows'],plan['limits']['NN_forwards'],plan['limits']['optimizer_updates'])==(rows,forwards,updates)
    assert plan['qualification_batch_order']==([]if role=='initial'else[0,627]) and plan['limits']['target_statistics_fits']==0
    assert plan['payload_stat'].keys()==set(x.H4_QUALIFICATION_PAYLOADS)|({'restore_checkpoint'}if role=='cold'else set())
    assert not {'fit_prior','relative_fit_statistics','conditional_fit_arrays'}&set(plan['inputs'])


@pytest.mark.parametrize('role,names',[('initial',('INITIAL_H4_LOGITS.npz','INITIAL.pt')),('warm',('CURSOR001.pt','REFERENCE_CURSOR002.pt')),('cold',('REPLAYED_CURSOR002.pt',))])
def test_h4_payload_guard_own_three_inputs_and_capsules_only(monkeypatch,tmp_path,role,names):
    captured=[];monkeypatch.setattr(x.ancestry,'payload_guard',lambda p:captured.append(p)or{'denied_attempts':0})
    inputs={key:ref(tmp_path/(key+'.npz'))for key in x.H4_QUALIFICATION_PAYLOADS}
    inputs['restore_checkpoint']=ref(tmp_path/'OWN_CURSOR001.pt')
    guard=x.relative_qualification_payload_guard({'role':role,'model_function':x.H4_MODEL_FUNCTION,'inputs':inputs,'output_root':str(tmp_path/'OWN')})
    declared=captured[0];allowed={declared['inputs'][v['input_key']]['path']for v in declared['payloads'].values()}
    expected={inputs[key]['path']for key in x.H4_QUALIFICATION_PAYLOADS}|{str(tmp_path/'OWN'/name)for name in names}
    if role=='cold':expected.add(inputs['restore_checkpoint']['path'])
    assert allowed==expected and guard['model_payloads_authorized'] and not guard['unbound_model_payloads_authorized']
    assert not any('INITIAL_MEANS' in path or 'conditional_fit_arrays' in path for path in allowed)


def test_h4_closed_parent_requires_own_function_and_preserved_numeric_source(monkeypatch,tmp_path):
    refs,docs,worker,_,_=closed_relative_parent_fixture(monkeypatch,tmp_path)
    with pytest.raises(ValueError,match='RELATIVE_EXACT_COMPLETED_PARENT'):
        x._closed_relative_qualification_parent(refs,'warm',model_function=x.H4_MODEL_FUNCTION)
    docs['plan']['model_function']=docs['result']['model_function']=x.H4_MODEL_FUNCTION
    authenticated=x._closed_relative_qualification_parent(refs,'warm',model_function=x.H4_MODEL_FUNCTION)
    assert authenticated['source_compatibility']['preserved_numerical_functions']==['_h4_prepare','_h4_qualification_model','_h4_qualification_forward','h4_qualification_initial']
    worker.write_text(worker.read_text().replace("'H4_INITIAL_ACTUAL_COUNTS'","'MUTATED_H4_INITIAL'",1))
    with pytest.raises(ValueError,match='RELATIVE_PARENT_NUMERICAL_FUNCTIONS'):
        x._closed_relative_qualification_parent(refs,'warm',model_function=x.H4_MODEL_FUNCTION)


def test_h4_run_initial_dispatch_preserves_preflight_and_backward_prohibition(monkeypatch,tmp_path):
    p,b,order=fake_qualification_run(monkeypatch,tmp_path,'initial',True);p['model_function']=x.H4_MODEL_FUNCTION
    monkeypatch.setattr(x,'h4_qualification_initial',lambda *a:pytest.fail('H4initial during preflight'))
    assert x.run_qualification(Path(b['path']),b['sha256'],role='initial',preflight=True)['status'].startswith('PREFLIGHT_QUALIFICATION_PASS')
    assert not Path(p['output_root']).exists() and order==['guard']
    p,b,order=fake_qualification_run(monkeypatch,tmp_path/'actual','initial');Path(p['output_root']).parent.mkdir();p['model_function']=x.H4_MODEL_FUNCTION
    def wrong(*a):torch.tensor(1.,requires_grad=True).backward()
    monkeypatch.setattr(x,'h4_qualification_initial',wrong)
    monkeypatch.setattr(x,'relative_qualification_initial',lambda *a:pytest.fail('old H1 INITIAL used'))
    with pytest.raises(RuntimeError,match='INITIAL_OPTIMIZER_OR_BACKWARD_FORBIDDEN'):
        x.run_qualification(Path(b['path']),b['sha256'],role='initial')
    assert json.loads((Path(p['output_root'])/'TERMINAL.json').read_text())['status']=='FAILED_CONSUMED'
    assert not (Path(p['output_root'])/'RESULT.json').exists()


def test_h4_scientific_builder_binds_fixed_design_counts_without_payload_or_old_setup(monkeypatch, tmp_path):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    recipe = {'train_batch_rows': 96, 'passes': 2, 'checkpoint_every_optimizer_updates': 256, 'scheduler': None}
    procedure = x.base.publish_json(tmp_path, 'procedure.json', {'recipe': recipe})
    inputs = {'procedure': procedure, 'timing_proof': ref('/timing.json'), 'reference_projection': ref('/projection.json'), 'score_source_certificate': ref('/scorecert.json')}
    adopted = {'recipe_ref': procedure, 'recipe': recipe, 'architecture': {}, 'budget': {'measured_extrapolation_seconds': 3920.8461286631527},
        'derived_numerical_limits': {'NN_forwards': 3467, 'forward_rows': 332469, 'optimizer_updates': 1256, 'checkpoint_writes': 5, 'checkpoint_readbacks': 5}}
    inputs.update({k:ref('/'+k+'.npz')for k in (*x.H4_QUALIFICATION_PAYLOADS,'state_score_arrays','score_source_arrays','episode_context_arrays','episode_association_arrays')})
    monkeypatch.setattr(x,'payload_stat',lambda _:{'synthetic':True})
    args = {'parents': {}, 'architecture': {}, 'seed': 20260911}; facts = {'FIT_rows': 70579, 'known_rows': 60215, 'unknown_rows': 10364}
    monkeypatch.setattr(x, '_h4_scientific_inputs', lambda *a: (args, inputs, facts, {}, {}, {}, adopted, {}))
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None); monkeypatch.setattr(x.base, 'git', lambda *a: 'commit')
    old_read = x.base.read
    monkeypatch.setattr(x.base, 'read', lambda value: old_read(value) if value == procedure else {'issue_ns_sha256': 'i'*64, 'source_rows_sha256': 's'*64})
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('metadata decoded payload'))
    for name in ('planning_inputs', 'metadata', 'prepare', '_relative_scientific_inputs'):
        monkeypatch.setattr(x, name, lambda *a, **kw: pytest.fail('H1/SIDE metadata'))
    p = x.build_h4_scientific_plan(name='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_005', source_owners={}, runtime={'source_commit': 'commit'},
        acceptance=ref('/acceptance.json'), design=ref('/design.json'))
    assert p['model_function'] == x.H4_MODEL_FUNCTION and 'variant' not in p
    assert p['schedule']['batches_per_pass'] == 628 and p['schedule']['tail_rows'] == 23 and p['schedule']['logical_batches'] == 1256
    assert p['schedule']['FIT_evaluation_after_updates'] == [628, 1256] and p['schedule']['checkpoint_after_updates'] == [256,512,768,1024,1256]
    assert p['schedule']['readout_batch_rows'] == 96 and p['metadata']['SCORE_known_rows'] == 60694
    assert {k:p['limits'][k] for k in adopted['derived_numerical_limits']} == adopted['derived_numerical_limits']
    assert p['limits']['SCORE_source_arrays_decoded'] == 15 and p['limits']['episode_arrays_decoded'] == 5 and p['limits']['frozen_prediction_packet_loads'] == 7
    assert p['execution']['outer_seconds'] == 9000 and p['execution']['internal_seconds'] == 8970


@pytest.mark.parametrize('bad', ['admitted', 'model', 'cold'])
def test_h4_scientific_acceptance_fails_before_parent_or_payload(monkeypatch, tmp_path, bad):
    acceptance, design = ref('/accepted.json'), ref('/design.json')
    a = {'status':'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE','scientific_fit_authorized':False,
        **{k:True for k in ('CURSOR001_full10_restored_equal','CURSOR002_full10_bitexact','outside_frozen_bitexact','distinct_cold_process','unknown_direct_loss_gradient_exact_zero')}}
    d = {'acceptance':acceptance,'model_function':x.H4_MODEL_FUNCTION,'status':'ADOPTED_SOURCE_EVALUATION_QUALIFICATION_ONLY_NO_PLAN_ADMITTED'}
    if bad == 'admitted': a['scientific_fit_authorized'] = True
    elif bad == 'model': d['model_function'] = x.RELATIVE_MODEL_FUNCTION
    else: a['CURSOR002_full10_bitexact'] = False
    node = {'mechanics_acceptance':acceptance,'next_scientific_trial':{'prerequisites':acceptance,'scientific_design':design}}
    policy = tmp_path/'policy.json';policy.write_text(json.dumps({'current_work':{x.WORK_KEY:{'next_H4_conservative_preference_candidate':node}}}))
    monkeypatch.setattr(x.base,'POLICY',policy);monkeypatch.setattr(x.base,'read',lambda value:a if value==acceptance else d)
    monkeypatch.setattr(x,'h4_qualification_inputs',lambda:pytest.fail('bad admission reached inputs'))
    monkeypatch.setattr(np,'load',lambda *a,**kw:pytest.fail('metadata payload read'))
    with pytest.raises(ValueError,match='H4_SCI_ACCEPTANCE'):x._h4_scientific_inputs(acceptance,design)


def test_h4_scientific_readout_full_unknown_axis_proper_metric_and_nonmutation(monkeypatch, tmp_path):
    p,_,_,target,_,prior=h4_qualification_fixture(monkeypatch,tmp_path)
    model,ctx,*_=x._h4_qualification_model(p)
    p['inputs']['h4_fit_class_prior']=x.base.publish_json(tmp_path,'prior.json',prior)
    p['schedule']={'readout_batch_rows':2};p['metadata']['known_rows']=5
    counts={'NN_forwards':0,'provider_packet_gathers':0,'forward_rows':0,'SCORE_rows':0}
    pred,report,receipt,arrays=x._h4_scientific_readout(model,ctx,target,p,tmp_path,'FIT_PASS001',counts)
    assert counts=={'NN_forwards':4,'provider_packet_gathers':4,'forward_rows':7,'SCORE_rows':0}
    assert report['known_rows']==5 and report['unknown_rows']==2 and report['metrics']['prediction_valid_rows']==7
    assert report['full_state_before']==report['full_state_after'] and report['metrics']['model']['known_count']==5
    assert arrays['h4_preference_logits'].dtype==np.float32 and arrays['h4_preference_prediction_valid'].shape==(7,1)
    assert pred['model_function']==x.H4_MODEL_FUNCTION and pred['fit_class_prior']==p['inputs']['h4_fit_class_prior']
    original=x._h4_qualification_forward
    def mutate(model,features):
        with torch.no_grad():model.nonpersistent.add_(1)
        return original(model,features)
    monkeypatch.setattr(x,'_h4_qualification_forward',mutate)
    with pytest.raises(ValueError,match='H4_SCI_READOUT_SUPPORT_NONMUTATION'):
        x._h4_scientific_readout(model,ctx,target,p,tmp_path,'FIT_PASS002',counts)
    assert not (tmp_path/'FIT_PASS002.npz').exists()


def test_h4_scientific_views_reads_only_selected_members_and_fails_bad_inventory_bytes(monkeypatch,tmp_path):
    arrays={'issue_ns':np.arange(3,dtype=np.int64),'unused':np.ones(3,np.float64)}
    path=tmp_path/'source.npz';np.savez(path,**arrays);binding=x.base.ref(path)
    headers={k:{'shape':list(a.shape),'dtype':a.dtype.str,'sha256':x.base.digest(a)}for k,a in arrays.items()}
    cls=type(np.load(path,allow_pickle=False));original=cls.__getitem__;read=[]
    def tracked(self,key):read.append(key);return original(self,key)
    monkeypatch.setattr(cls,'__getitem__',tracked)
    assert set(x._h4_scientific_views(binding,headers,('issue_ns',)))=={'issue_ns'} and read==['issue_ns']
    bad=copy.deepcopy(headers);bad['issue_ns']['sha256']='0'*64
    with pytest.raises(ValueError,match='H4_SCI_ARRAY_BYTES'):x._h4_scientific_views(binding,bad,('issue_ns',))
    with pytest.raises(ValueError,match='H4_SCI_ARCHIVE_INVENTORY'):x._h4_scientific_views(binding,{'issue_ns':headers['issue_ns']},('issue_ns',))


def test_h4_scientific_control_projection_preserves_tradeoffs_ties_invalid_and_negative_raw_MAE():
    name='original_primary_linear_logistic_H4_raw_coordinate_reference';n=7
    z=np.zeros((n,35),np.float64);z[:,[22,25,24,27]]=np.asarray([[3,1,-2,1],[1,3,2,1],[2,1,3,2],[1,1,2,2],[1,1,1,2],[3,1,1,2],[3,1,1,2]])
    valid=np.ones((n,35),bool);valid[5,22]=False;z[6,27]=np.nan
    packet={'issue_ns':np.arange(n,dtype=np.int64),'source_rows':np.arange(n,dtype=np.int64)+5,'regression':z,'regression_prediction_valid':valid}
    headers={k:{'dtype':a.dtype.str,'shape':list(a.shape),'sha256':x.base.digest(a)}for k,a in packet.items()}
    p={'metadata':{'SCORE_rows':n},'inputs':{'source':ref('/source.npz')},'controls':{name:{'input_key':'source','source_result':ref('/result.json'),'array_headers':headers,'consumed':list(packet)}}}
    out=x._h4_scientific_control(p,name,packet)
    assert out['arrays']['direction_class'].tolist()==[0,1,2,-1,2,-2,-2]
    assert out['provenance']['negative_raw_MAE_predictions']=={'UP':1,'DOWN':0,'either':1}
    p['controls']['tcn']=p['controls'][name]
    h1={k:v for k,v in packet.items()if k in ('issue_ns','source_rows')};h1.update(conditional_side_logits=np.asarray([1.,-1.,0.,np.nan,2.,3.,4.])[:,None],conditional_side_prediction_valid=np.asarray([1,1,1,1,0,1,1],bool)[:,None])
    p['controls']['tcn']={**p['controls']['tcn'],'consumed':list(h1),'array_headers':{k:{'dtype':a.dtype.str,'shape':list(a.shape),'sha256':x.base.digest(a)}for k,a in h1.items()}}
    assert x._h4_scientific_control(p,'tcn',h1)['arrays']['direction_class'].tolist()==[0,1,-1,-2,-2,0,0]


def test_h4_scientific_guard_and_inspect_use_only_own_outputs(monkeypatch,tmp_path):
    captured=[];monkeypatch.setattr(x.ancestry,'payload_guard',lambda p:captured.append(p)or{'denied_attempts':0})
    inputs={'feature_archive':ref('/features.npz')};p={'model_function':x.H4_MODEL_FUNCTION,'inputs':inputs,'payload_keys':['feature_archive'],'output_root':str(tmp_path/'OWN')}
    x.relative_scientific_payload_guard(p);declared=captured[0]
    allowed={declared['inputs'][v['input_key']]['path']for v in declared['payloads'].values()}
    assert allowed=={'/features.npz'}|{str(tmp_path/'OWN'/name)for name in x.H4_SCI_OUTPUTS}
    assert len([v for v in allowed if v.endswith('.pt')])==5 and not any('1416' in v or v.endswith('/INITIAL.pt')for v in allowed)
    monkeypatch.setattr(x.base,'REPO',Path.cwd());monkeypatch.setattr(x.base,'git',lambda *a:'work/gx1-current');monkeypatch.setattr(x.base,'read',lambda _:p)
    sentinel=object();calls=[];monkeypatch.setattr(x,'inspect_relative_scientific',lambda *a,**kw:calls.append(kw)or sentinel)
    assert x.inspect_scientific(Path('/plan.json'),'a'*64,admitted=False)is sentinel
    assert calls==[{'admitted':False,'model_function':x.H4_MODEL_FUNCTION}]


def test_h4_scientific_fixed_lifecycle_without_extra_model_work_and_score_after_final(monkeypatch,tmp_path):
    from contextlib import contextmanager
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_future_state_training_v1 as train
    initial,_,_,_,cert,prior=h4_qualification_fixture(monkeypatch,tmp_path);fresh=x._h4_qualification_model
    model,*_=fresh(initial);factory={'factory_state':x.cuda_state(model),'outside':x._qualification_outside(model),
        'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()]}
    def targets(n,k):
        known=np.arange(n)<k;issue=np.arange(n,dtype=np.int64)*300_000_000_000
        return {'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64)+100,'preference_class':np.where(known,np.arange(n)%3,-1).astype(np.int64),
            'preference_mask':known,'preference_available_ns':np.where(known,issue+240*60_000_000_000,-1)}
    ft,st=targets(70579,60215),targets(70881,60694);provider=object()
    fc={'rows':70579,'provider':provider,'normalization':{},'feature_archive_decodes':1}
    sc={'rows':70881,'provider':provider,'feature_archive_decodes':0,'h4_score_certificate':{'own_SCORE':True}}
    def build(plan):
        m,_,_,c,p,_,runtime,setup=fresh(initial)
        return m,fc,ft,c,p,np.flatnonzero(ft['preference_mask']).astype(np.int64),runtime,setup
    monkeypatch.setattr(x,'_h4_qualification_model',build)
    for name in ('_qualification_model','_relative_qualification_model','_qualification_step','_relative_qualification_step'):
        monkeypatch.setattr(x,name,lambda *a,**kw:pytest.fail('wrong numerical route'))
    # Exercise exact scheduling/publication order without another real NN training test.
    seen=[]
    def step(model,optimizer,ctx,target,take,recipe,logical,canonical):
        seen.append((logical,canonical,len(take)))
        return {'canonical_active_batch':canonical,'rows':len(take),'issue_ns_sha256':x.base.digest(target['issue_ns'][take]),
            'source_rows_sha256':x.base.digest(target['source_rows'][take]),'synthetic_no_NN':True}
    monkeypatch.setattr(x,'_h4_qualification_step',step);monkeypatch.setattr(evidence,'compile_technical_evidence_layout',lambda **kw:{'contract_sha256':'d'*64})
    @contextmanager
    def contact(*a):yield {'synthetic':True}
    monkeypatch.setattr(x,'scientific_contact',contact);monkeypatch.setattr(train,'release_phase_allocator_cache',lambda *a,**kw:{'label':kw['label']})
    checkpoints=[]
    def checkpoint(root,name,model,optimizer,trajectory,binding,cursor,steps,scores,runtime):
        checkpoints.append(cursor);receipt=x.base.publish_json(root,name+'_RECEIPT.json',{'cursor':cursor,'scores':scores})
        return {'checkpoint':ref(root/(name+'.pt')),'receipt':receipt}
    monkeypatch.setattr(x,'scientific_checkpoint',checkpoint)
    def score_context(plan,fit,counts):
        assert checkpoints==[256,512,768,1024,1256] and json.loads((tmp_path/'FINAL1256_RECEIPT.json').read_text())['cursor']==1256
        assert fit is fc;counts['SCORE_source_npz_decodes']+=1;counts['SCORE_source_arrays_decoded']+=15;counts['SCORE_target_projections']+=1
        return sc,st
    monkeypatch.setattr(x,'_h4_scientific_score_context',score_context)
    def readout(model,ctx,target,plan,root,name,counts,score=False):
        n=ctx['rows'];batches=(n+95)//96;counts['NN_forwards']+=batches;counts['provider_packet_gathers']+=batches;counts['forward_rows']+=n
        if score:counts['SCORE_rows']+=n
        arrays={'h4_preference_logits':np.zeros((n,3),np.float32),'h4_preference_prediction_valid':np.ones((n,1),bool),
            'issue_ns':target['issue_ns'],'source_rows':target['source_rows']}
        return {'arrays':ref(root/(name+'.npz')),'rows':n},{'rows':n,'known_rows':int(target['preference_mask'].sum())},ref(root/(name+'_SCORE.json')),arrays
    monkeypatch.setattr(x,'_h4_scientific_readout',readout)
    def diagnostic(plan,ctx,target,pred,meta,fit_scores,counts):
        assert ctx is sc and counts['SCORE_rows']==70881 and set(fit_scores)=={'FIT_PASS001','FIT_PASS002'}
        counts['frozen_prediction_packet_loads']+=7;counts['episode_npz_decodes']+=2;counts['episode_arrays_decoded']+=5
        return {'synthetic':True}
    monkeypatch.setattr(x,'_h4_scientific_diagnostics',diagnostic)
    recipe=x.base.read(initial['inputs']['procedure'])['recipe'];initial['inputs'].update(scientific_design=ref('/design.json'),factory_reference=ref('/INITIAL_factory.json'),initial_score=ref('/INITIAL_score.json'))
    limits={'model_constructions':1,'NN_forwards':3467,'provider_packet_gathers':3467,'forward_rows':332469,'optimizer_constructions':1,
        'optimizer_updates':1256,'backward_calls':1256,'normalization_fits':0,'target_statistics_fits':0,'raw_feature_materializations':0,
        'SCORE_rows':70881,'TEST_rows':0,'checkpoint_writes':5,'checkpoint_readbacks':5,'checkpoint_loads':0,'model_restores':0,'model_fits':1,
        'frozen_prediction_packet_loads':7,'SCORE_target_projections':1,'SCORE_source_npz_decodes':1,'SCORE_source_arrays_decoded':15,'episode_npz_decodes':2,'episode_arrays_decoded':5}
    plan={**initial,'factory':factory,'recipe':recipe,'contact_at_update':2,'limits':limits,'schedule':{'batch_rows':96,'batches_per_pass':628,
        'tail_rows':23,'logical_batches':1256,'update_flags':[True]*1256,'FIT_evaluation_after_updates':[628,1256],
        'checkpoint_after_updates':list(x.H4_SCI_CHECKPOINTS)}}
    result=x.scientific(plan,ref('/SCI_plan.json'),tmp_path)
    assert result['counts']==limits and result['initial_score_reused']==initial['inputs']['initial_score']
    assert len(seen)==1256 and seen[627]==(627,627,23) and seen[-1]==(1255,627,23)
    assert sum(v[2]for v in seen)==120430 and result['trajectory']['canonical_batch_bindings'][627]['rows']==23
    assert result['FIT_scores']['FIT_PASS001']['known_rows']==60215 and result['FIT_scores']['FIT_PASS002']['known_rows']==60215
    assert (tmp_path/'SCORE_H4_PREFERENCE_CERTIFICATE.json').is_file() and not result['qualification_weights_loaded']
    assert not {'relative_fit_statistics','fit_prior','FIT_active_rows'}&set(result['trajectory'])


def test_h4_scientific_score_context_projects_twelve_of_fifteen_views_and_fails_bad_join(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    target={'issue_ns':np.arange(3,dtype=np.int64),'source_rows':np.arange(3,dtype=np.int64)+10}
    provider=object();fit={'provider':provider,'normalization':{'same':True},'input_binding':{'same':True}}
    ctx={**fit,'population_role':'SCORE','rows':3,'feature_archive_decodes':0,'truth':{'issue_ns':target['issue_ns']},'source_rows':target['source_rows']}
    inputs={k:ref('/'+k+'.json')for k in ('fold_manifest','score_source_arrays','score_source_certificate','score_source_schema','task_contract','h4_fit_certificate','h4_fit_class_prior')}
    cert={'array_headers':{'original_inventory':True}};monkeypatch.setattr(x.base,'read',lambda r:cert if r==inputs['score_source_certificate']else{})
    monkeypatch.setattr(x.data,'load_context',lambda r,**kw:ctx if kw=={'population':'score','shared_provider':provider}else pytest.fail('provider reload'))
    events={k:np.arange(3)for k in x.H4_SCI_SOURCE_KEYS};reads=[]
    monkeypatch.setattr(x,'_h4_scientific_views',lambda binding,headers,keys:reads.append((binding,keys))or events)
    def project(**kw):
        assert set(kw['source_arrays'])==set(x.RELATIVE_SOURCE_KEYS) and all(kw['source_arrays'][k]is events[k]for k in x.RELATIVE_SOURCE_KEYS)
        assert kw['source_certificate_ref']==inputs['score_source_certificate'] and kw['source_schema_ref']==inputs['score_source_schema']
        assert kw['expected_known_rows']==2 and kw['max_rows']==3
        return target,{'own_SCORE':True}
    monkeypatch.setattr(evidence,'project_h4_preference_score_targets',project)
    p={'inputs':inputs,'metadata':{'SCORE_rows':3,'SCORE_known_rows':2,'SCORE_issue_ns_sha256':x.base.digest(target['issue_ns']),'SCORE_source_rows_sha256':x.base.digest(target['source_rows'])}}
    counts={'SCORE_source_npz_decodes':0,'SCORE_source_arrays_decoded':0,'SCORE_target_projections':0}
    actual,own=x._h4_scientific_score_context(p,fit,counts)
    assert actual is ctx and own is target and actual['h4_source_events']is events and len(reads)==1
    assert counts=={'SCORE_source_npz_decodes':1,'SCORE_source_arrays_decoded':15,'SCORE_target_projections':1}
    ctx['source_rows']=ctx['source_rows']+1
    with pytest.raises(ValueError,match='H4_SCI_SCORE_FULL_JOIN'):x._h4_scientific_score_context(p,fit,counts)



def h4_factored_qualification_fixture(monkeypatch, tmp_path):
    p, models, stopped, target, cert, prior = h4_qualification_fixture(monkeypatch, tmp_path)
    old_fresh = x._h4_qualification_model
    spec = {'contract_sha256': 'd' * 64, 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'initial_component_logits_float32': np.asarray([np.log(2 / 3), 0.], np.float32).astype(float).tolist()}
    def fresh(plan):
        model, *tail = old_fresh(plan)
        with torch.random.fork_rng(devices=[]):
            model.readout = torch.nn.Linear(3, 2)
            with torch.no_grad():
                model.readout.weight.zero_(); model.readout.bias.copy_(torch.tensor(spec['initial_component_logits_float32']))
        model.research_objective = spec; model._h4_factored_factory_witness = {'synthetic_control': True}
        old_forward = model.forward
        def forward(**features):
            out = old_forward(**features)
            return {'h4_preference_component_logits': out['h4_preference_logits'],
                'h4_preference_prediction_valid': out['h4_preference_prediction_valid']}
        model.forward = forward
        return (model, *tail)
    monkeypatch.setattr(x, '_h4_factored_qualification_model', fresh)
    p['model_function'] = x.H4_FACTORED_MODEL_FUNCTION; p['metadata']['model_contract'] = spec
    p['inputs']['factorization_design'] = ref('/synthetic_factored_design.json')
    return p, models, stopped, target, cert, prior


def test_h4_factored_initial_packet_primitive_bits_and_fresh_checkpoint(monkeypatch, tmp_path):
    p, models, _, target, cert, prior = h4_factored_qualification_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', lambda *a, **k: pytest.fail('INITIAL optimizer'))
    monkeypatch.setattr(torch.Tensor, 'backward', lambda *a, **k: pytest.fail('INITIAL backward'))
    result = x.h4_factored_qualification_initial(p, ref('/own_factored_initial.json'), tmp_path)
    assert result['counts'] == p['limits'] and result['whole_state_before'] == result['whole_state_after']
    assert result['initial_logits']['arrays']['path'].endswith('/INITIAL_H4_COMPONENT_LOGITS.npz')
    with np.load(result['initial_logits']['arrays']['path'], allow_pickle=False) as saved:
        assert set(saved.files) == {'issue_ns', 'source_rows', 'h4_preference_component_logits', 'h4_preference_prediction_valid'}
        z = saved['h4_preference_component_logits']
        assert z.dtype == np.float32 and z.shape == (7, 2)
        assert np.array_equal(z, np.broadcast_to(np.asarray(p['metadata']['model_contract']['initial_component_logits_float32'], np.float32), z.shape))
        assert np.array_equal(saved['issue_ns'], target['issue_ns']) and saved['h4_preference_prediction_valid'].all()
    score = x.base.read(result['initial_score']); metric = score['metrics']
    assert metric['known_valid_rows'] == 5 and metric['unknown_rows'] == 2
    assert metric['conditional_UP_DOWN']['selected_rows'] == 2
    assert metric['model'] == metric['encoded_INITIAL']
    capsule = torch.load(result['initial_checkpoint']['path'], weights_only=True)
    factory = x.base.read(result['factory_reference'])
    assert capsule['model_function'] == factory['model_function'] == x.H4_FACTORED_MODEL_FUNCTION
    assert capsule['optimizer_state'] is None and capsule['optimizer_updates'] == 0
    assert factory['controlled_initialization'] == {'synthetic_control': True}
    assert capsule['factorization_design'] == factory['factorization_design'] == p['inputs']['factorization_design']


@pytest.mark.parametrize('missing', [None, 'UNRESOLVED', 'directional', 'UNKNOWN'])
def test_h4_factored_direct_gradient_three_genuine_roles_same_denominator(monkeypatch, tmp_path, missing):
    p, models, _, target, *_ = h4_factored_qualification_fixture(monkeypatch, tmp_path)
    model, *_ = x._h4_factored_qualification_model(p)
    if missing == 'UNRESOLVED': target['preference_mask'][target['preference_class'] == 2] = False
    if missing == 'directional': target['preference_mask'][(target['preference_class'] == 0) | (target['preference_class'] == 1)] = False
    if missing == 'UNKNOWN': target['preference_mask'][:] = True
    if missing:
        with pytest.raises(ValueError, match='GENUINE_THREE_ROLES'): x._h4_factored_gradient_witness(model, target)
        return
    before = x.cpu_state(model); witness = x._h4_factored_gradient_witness(model, target)
    assert witness['selected_rows'] == [4, 1, 0] and witness['selected_classes'] == [2, 0, -1]
    assert witness['known_count'] == 2 and witness['side_known_count'] == 1
    assert witness['loss_only_autograd_grad_calls'] == 1 and witness['loss_only_probe_rows'] == 3
    gradient = np.asarray(witness['direct_component_gradients'])
    assert gradient[0, 0] != 0 and gradient[0, 1] == 0
    assert np.all(gradient[1] != 0) and np.array_equal(gradient[2], [0., 0.])
    assert witness['NN_forwards'] == witness['model_backward_calls'] == 0 and before == x.cpu_state(model)


def test_h4_factored_installation_snapshot_detects_body_rng_mode_and_buffer_changes(monkeypatch, tmp_path):
    p, *_ = h4_factored_qualification_fixture(monkeypatch, tmp_path)
    model, *_ = x._h4_factored_qualification_model(p)
    snapshot = x._h4_factored_installation_state(model)
    # Only the declared readout/identity/initial primitive buffers may differ.
    with torch.no_grad(): model.readout.weight.add_(1)
    assert x._h4_factored_installation_state(model) == snapshot
    with torch.no_grad(): model.backbone.projection.weight.add_(1)
    assert x._h4_factored_installation_state(model)['nonhead_state'] != snapshot['nonhead_state']
    snapshot = x._h4_factored_installation_state(model)
    model.nonpersistent.add_(1)
    assert x._h4_factored_installation_state(model)['unchanged_buffers'] != snapshot['unchanged_buffers']
    snapshot = x._h4_factored_installation_state(model)
    torch.rand(1)
    assert x._h4_factored_installation_state(model)['full_RNG'] != snapshot['full_RNG']
    snapshot = x._h4_factored_installation_state(model); model.eval()
    assert x._h4_factored_installation_state(model)['modes'] != snapshot['modes']


@pytest.mark.parametrize('role,names', [('initial', ('INITIAL_H4_COMPONENT_LOGITS.npz', 'INITIAL.pt')),
    ('warm', ('CURSOR001.pt', 'REFERENCE_CURSOR002.pt')), ('cold', ('REPLAYED_CURSOR002.pt',))])
def test_h4_factored_payload_guard_never_whitelists_old_initial_or_old_checkpoint(monkeypatch, tmp_path, role, names):
    captured = []
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda value: captured.append(value) or {'denied_attempts': 0})
    inputs = {k: ref('/' + k + '.npz') for k in x.H4_QUALIFICATION_PAYLOADS}
    inputs['factored_control_old_checkpoint'] = ref('/OLD_INITIAL.pt')
    if role == 'cold': inputs['restore_checkpoint'] = ref('/OWN_CURSOR001.pt')
    x.relative_qualification_payload_guard({'role': role, 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'inputs': inputs, 'output_root': str(tmp_path)})
    allowed = {captured[0]['inputs'][k]['path'] for k in captured[0]['payloads']}
    assert '/OLD_INITIAL.pt' not in allowed
    assert {str(tmp_path / name) for name in names} <= allowed
    assert all(not value.endswith('INITIAL_H4_LOGITS.npz') for value in allowed)


def test_h4_factored_genuine_warm_cold_own_sampler_logits_mask_gradient_and_full10(monkeypatch,tmp_path):
    from gx1.audit import native_future_state_training_v1 as train
    p,models,stopped,target,cert,prior=h4_factored_qualification_fixture(monkeypatch,tmp_path)
    initial=tmp_path/'initial';initial.mkdir();ib=x.base.publish_json(tmp_path,'h4_initial_plan.json',p)
    ir=x.h4_factored_qualification_initial(p,ib,initial)
    warm=copy.deepcopy(p);warm.update(role='warm',factory=x.base.read(ir['factory_reference']),qualification_batch_order=[0,2],qualification_parent={'plan':'parent_plan'})
    warm['inputs'].update(factory_reference=ir['factory_reference'],initial_score=ir['initial_score'],parent_plan=ib)
    warm['limits'].update(NN_forwards=2,provider_packet_gathers=2,forward_rows=3,optimizer_constructions=1,optimizer_updates=2,backward_calls=2,
        checkpoint_writes=2,checkpoint_readbacks=2,model_restores=0,loss_only_autograd_grad_calls=1,loss_only_probe_rows=3)
    wb=x.base.publish_json(tmp_path,'h4_warm_plan.json',warm);rw=tmp_path/'warm';rw.mkdir()
    monkeypatch.setattr(x,'_qualification_model',lambda *a:pytest.fail('old SIDE model'))
    monkeypatch.setattr(x,'_relative_qualification_model',lambda *a:pytest.fail('H1 mean model'))
    wr=x.qualification_mechanics(warm,wb,rw)
    assert wr['counts']==warm['limits'] and [s['rows']for s in wr['steps']]==[2,1]
    assert wr['steps'][0]['gradient_witness']['encoder_data_gradient_L2']==0 and wr['steps'][1]['gradient_witness']['encoder_data_gradient_L2']>0
    assert wr['steps'][0]['class_counts']==[1,1,0] and wr['steps'][1]['class_counts']==[0,0,1]
    assert all(len(step['h4_preference_component_logits_sha256'])==len(step['h4_preference_prediction_valid_sha256'])==64 for step in wr['steps'])
    witness=x.base.read(wr['unknown_gradient_witness'])
    assert witness['selected_rows']==[4,1,0] and witness['known_UNRESOLVED_side_gradient_exact_zero'] and witness['known_directional_both_gradients_nonzero']
    assert witness['unknown_direct_gradient_exact_zero'] and witness['NN_forwards']==0
    c1=x.base.read(wr['checkpoints']['CURSOR001']['receipt']);c2=x.base.read(wr['checkpoints']['REFERENCE_CURSOR002']['receipt'])
    cold=copy.deepcopy(warm);cold['role']='cold';cold['inputs'].update(parent_plan=wb,restore_checkpoint=c1['checkpoint'],
        restore_receipt=wr['checkpoints']['CURSOR001']['receipt'],reference_receipt=wr['checkpoints']['REFERENCE_CURSOR002']['receipt'],unknown_gradient_witness=wr['unknown_gradient_witness'])
    cold['limits'].update(NN_forwards=1,provider_packet_gathers=1,forward_rows=1,optimizer_updates=1,backward_calls=1,checkpoint_writes=1,
        checkpoint_readbacks=1,checkpoint_loads=1,model_restores=1,loss_only_autograd_grad_calls=0,loss_only_probe_rows=0)
    rc=tmp_path/'cold';rc.mkdir();monkeypatch.setattr(x,'_h4_factored_gradient_witness',lambda *a:pytest.fail('cold reran lossprobe'))
    cr=x.qualification_mechanics(cold,ref('/own_cold_plan.json'),rc)
    assert cr['counts']==cold['limits'] and cr['steps']==wr['steps'] and cr['restored_full10_proof']==c1['proof']
    assert all(cr['cold_replay'][k]for k in('full10_bitexact','outside_bitexact','fresh_process')) and stopped==[c1['parent_process']]
    saved=torch.load(cr['checkpoints']['REPLAYED_CURSOR002']['checkpoint']['path'],weights_only=True)
    assert train.checkpoint_proof(saved)==c2['proof'] and saved['scores']['UNKNOWN_DIRECT_LOSS_GRADIENT']==wr['unknown_gradient_witness']
    assert all('excluded'not in name for m in models for name,_ in m.trainable_named_parameters())
    assert all(p.grad is None for m in models for p in m.parameters()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('role,rows,forwards,updates',[('initial',70579,736,0),('warm',119,2,2),('cold',23,1,1)])
def test_h4_factored_qualification_builder_exact_geometry_and_no_H1_data_calls(monkeypatch,role,rows,forwards,updates):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    inputs={key:ref('/'+key+('.npz'if key in x.H4_QUALIFICATION_PAYLOADS else'.json'))for key in(*x.H4_QUALIFICATION_PAYLOADS,*x.H4_QUALIFICATION_DATA_REFS,'factorization_design')}
    facts={'model_contract':{'H4':True},'FIT_rows':70579,'known_rows':60215,'unknown_rows':10364,'class_counts':[15176,15959,29080],
        'FIT_issue_ns_sha256':'i'*64,'FIT_source_rows_sha256':'s'*64,'common_known_mask_sha256':'m'*64,'forward_batch_rows':[1,96],'reference_seed':7}
    factory={**facts,'model_function':x.H4_FACTORED_MODEL_FUNCTION,'initial_only':True,**{key:inputs[key]for key in (*x.H4_QUALIFICATION_DATA_REFS,'factorization_design')}}
    result={key:ref('/'+key+'.json')for key in('factory_reference','initial_score','unknown_gradient_witness')}
    result['checkpoints']={name:{'checkpoint':ref('/'+name+'.pt'),'receipt':ref('/'+name+'_RECEIPT.json')}for name in('CURSOR001','REFERENCE_CURSOR002')}
    extras=[value for value in result.values()if'path'in value]+[value for cp in result['checkpoints'].values()for value in cp.values()]
    parent={key:ref('/parent_'+key+'.json')for key in(*x.ancestry.PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest')}
    monkeypatch.setattr(x,'h4_factored_qualification_inputs',lambda:{'inputs':inputs,'parents':{},'architecture':{},'seed':7})
    monkeypatch.setattr(x,'h4_factored_qualification_metadata',lambda *a:facts)
    def closed(value,current_role,**kw):
        assert value==parent and current_role==role and kw=={'model_function':x.H4_FACTORED_MODEL_FUNCTION}
        return {'plan':{'inputs':inputs,'metadata':{'model_contract':facts['model_contract']}},'result':result,
            'witnessed_pairs':{(v['path'],v['sha256'])for v in extras},'source_compatibility':{'own_H4':True}}
    monkeypatch.setattr(x,'_closed_relative_qualification_parent',closed);monkeypatch.setattr(x.base,'read',lambda _:factory)
    for name in('relative_qualification_inputs','relative_qualification_metadata','planning_inputs','prepare'):
        monkeypatch.setattr(x,name,lambda *a,**kw:pytest.fail('H1/SIDE data path'))
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None);monkeypatch.setattr(x.base,'git',lambda *a:'commit')
    monkeypatch.setattr(x,'payload_stat',lambda _:{'synthetic':True})
    plan=x.build_h4_factored_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261203_004',role=role,source_owners={},
        runtime={'source_commit':'commit'},parent=None if role=='initial'else parent)
    assert plan['model_function']==x.H4_FACTORED_MODEL_FUNCTION and (plan['limits']['forward_rows'],plan['limits']['NN_forwards'],plan['limits']['optimizer_updates'])==(rows,forwards,updates)
    assert plan['qualification_batch_order']==([]if role=='initial'else[0,627]) and plan['limits']['target_statistics_fits']==0
    assert plan['payload_stat'].keys()==set(x.H4_QUALIFICATION_PAYLOADS)|({'restore_checkpoint'}if role=='cold'else set())
    assert not {'fit_prior','relative_fit_statistics','conditional_fit_arrays'}&set(plan['inputs'])
    if role != 'initial': assert plan['limits']['loss_only_probe_rows'] == (3 if role == 'warm' else 0)



def test_h4_factored_closed_parent_rejects_old_function_and_new_numerical_mutation(monkeypatch, tmp_path):
    refs, docs, worker, _, _ = closed_relative_parent_fixture(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='RELATIVE_EXACT_COMPLETED_PARENT'):
        x._closed_relative_qualification_parent(refs, 'warm', model_function=x.H4_FACTORED_MODEL_FUNCTION)
    docs['plan']['model_function'] = docs['result']['model_function'] = x.H4_FACTORED_MODEL_FUNCTION
    authenticated = x._closed_relative_qualification_parent(refs, 'warm', model_function=x.H4_FACTORED_MODEL_FUNCTION)
    assert '_h4_factored_qualification_model' in authenticated['source_compatibility']['preserved_numerical_functions']
    worker.write_text(worker.read_text().replace("'H4_FACTORED_INSTALL_BODY_RNG_MODES_BUFFERS'", "'MUTATED_INSTALLATION_CONTROL'", 1))
    with pytest.raises(ValueError, match='RELATIVE_PARENT_NUMERICAL_FUNCTIONS'):
        x._closed_relative_qualification_parent(refs, 'warm', model_function=x.H4_FACTORED_MODEL_FUNCTION)


def test_h4_factored_run_initial_dispatch_prohibits_backward_and_old_constructor(monkeypatch, tmp_path):
    p, binding, order = fake_qualification_run(monkeypatch, tmp_path, 'initial')
    p['model_function'] = x.H4_FACTORED_MODEL_FUNCTION
    def own(plan, bound, root):
        with pytest.raises(RuntimeError, match='INITIAL_OPTIMIZER_OR_BACKWARD_FORBIDDEN'):
            torch.tensor(1., requires_grad=True).backward()
        order.append('factored_initial')
        return {'complete': True}
    monkeypatch.setattr(x, 'h4_factored_qualification_initial', own)
    monkeypatch.setattr(x, 'h4_qualification_initial', lambda *a: pytest.fail('old H4 INITIAL reused'))
    monkeypatch.setattr(x, 'relative_qualification_initial', lambda *a: pytest.fail('H1 INITIAL reused'))
    result = x.run_qualification(binding['path'], binding['sha256'], role='initial')
    assert result['status'] == 'COMPLETE' and 'factored_initial' in order


def test_h4_factored_scientific_readout_full_unknown_axis_proper_metric_and_nonmutation(monkeypatch, tmp_path):
    p,_,_,target,_,prior=h4_factored_qualification_fixture(monkeypatch,tmp_path)
    model,ctx,*_=x._h4_factored_qualification_model(p)
    p['inputs']['h4_fit_class_prior']=x.base.publish_json(tmp_path,'prior.json',prior)
    p['schedule']={'readout_batch_rows':2};p['metadata']['known_rows']=5
    counts={'NN_forwards':0,'provider_packet_gathers':0,'forward_rows':0,'SCORE_rows':0}
    pred,report,receipt,arrays=x._h4_factored_scientific_readout(model,ctx,target,p,tmp_path,'FIT_PASS001',counts)
    assert counts=={'NN_forwards':4,'provider_packet_gathers':4,'forward_rows':7,'SCORE_rows':0}
    assert report['known_rows']==5 and report['unknown_rows']==2 and report['metrics']['prediction_valid_rows']==7
    assert report['full_state_before']==report['full_state_after'] and report['metrics']['model']['known_count']==5
    assert arrays['h4_preference_component_logits'].dtype==np.float32 and arrays['h4_preference_prediction_valid'].shape==(7,1)
    assert pred['model_function']==x.H4_FACTORED_MODEL_FUNCTION and pred['fit_class_prior']==p['inputs']['h4_fit_class_prior']
    original=x._h4_factored_qualification_forward
    def mutate(model,features):
        with torch.no_grad():model.nonpersistent.add_(1)
        return original(model,features)
    monkeypatch.setattr(x,'_h4_factored_qualification_forward',mutate)
    with pytest.raises(ValueError,match='H4_SCI_READOUT_SUPPORT_NONMUTATION'):
        x._h4_factored_scientific_readout(model,ctx,target,p,tmp_path,'FIT_PASS002',counts)
    assert not (tmp_path/'FIT_PASS002.npz').exists()

def test_h4_factored_scientific_builder_binds_fixed_design_counts_without_payload_or_old_setup(monkeypatch, tmp_path):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    recipe = {'train_batch_rows': 96, 'passes': 2, 'checkpoint_every_optimizer_updates': 256, 'scheduler': None}
    procedure = x.base.publish_json(tmp_path, 'procedure.json', {'recipe': recipe})
    inputs = {'procedure': procedure, 'timing_proof': ref('/timing.json'), 'reference_projection': ref('/projection.json'), 'score_source_certificate': ref('/scorecert.json')}
    adopted = {'recipe_ref': procedure, 'recipe': recipe, 'architecture': {}, 'budget': {'measured_extrapolation_seconds': 3920.8461286631527},
        'derived_numerical_limits': {'NN_forwards': 3467, 'forward_rows': 332469, 'optimizer_updates': 1256, 'checkpoint_writes': 5, 'checkpoint_readbacks': 5}}
    inputs.update({k:ref('/'+k+'.npz')for k in (*x.H4_QUALIFICATION_PAYLOADS,'state_score_arrays','score_source_arrays','episode_context_arrays','episode_association_arrays')})
    monkeypatch.setattr(x,'payload_stat',lambda _:{'synthetic':True})
    args = {'parents': {}, 'architecture': {}, 'seed': 20260911}; facts = {'FIT_rows': 70579, 'known_rows': 60215, 'unknown_rows': 10364}
    original = {'predictions': {key: {'arrays': ref('/original_' + key + '.npz')} for key in ('FIT_PASS001', 'FIT_PASS002', 'SCORE')}}
    inputs.update({'original_H4_' + key: value['arrays'] for key, value in original['predictions'].items()})
    inputs['original_H4_UNAUTHORIZED_WEIGHTS'] = ref('/OLD_INITIAL.pt')
    inputs['original_H4_UNSELECTED_ARCHIVE'] = ref('/unselected.npz')
    adopted['derived_numerical_limits'].update(matched_original_prediction_packet_loads=3, matched_original_prediction_arrays_decoded=12)
    monkeypatch.setattr(x, '_h4_factored_scientific_inputs', lambda *a: (args, inputs, facts, {}, {}, {}, adopted, {}, original))
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None); monkeypatch.setattr(x.base, 'git', lambda *a: 'commit')
    old_read = x.base.read
    monkeypatch.setattr(x.base, 'read', lambda value: old_read(value) if value == procedure else {'issue_ns_sha256': 'i'*64, 'source_rows_sha256': 's'*64})
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('metadata decoded payload'))
    for name in ('planning_inputs', 'metadata', 'prepare', '_relative_scientific_inputs'):
        monkeypatch.setattr(x, name, lambda *a, **kw: pytest.fail('H1/SIDE metadata'))
    p = x.build_h4_factored_scientific_plan(name='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_005', source_owners={}, runtime={'source_commit': 'commit'},
        acceptance=ref('/acceptance.json'), design=ref('/design.json'))
    assert p['model_function'] == x.H4_FACTORED_MODEL_FUNCTION and 'variant' not in p
    assert p['schedule']['batches_per_pass'] == 628 and p['schedule']['tail_rows'] == 23 and p['schedule']['logical_batches'] == 1256
    assert p['schedule']['FIT_evaluation_after_updates'] == [628, 1256] and p['schedule']['checkpoint_after_updates'] == [256,512,768,1024,1256]
    assert p['schedule']['readout_batch_rows'] == 96 and p['metadata']['SCORE_known_rows'] == 60694
    assert {k:p['limits'][k] for k in adopted['derived_numerical_limits']} == adopted['derived_numerical_limits']
    assert p['limits']['SCORE_source_arrays_decoded'] == 15 and p['limits']['episode_arrays_decoded'] == 5 and p['limits']['frozen_prediction_packet_loads'] == 7
    assert p['execution']['outer_seconds'] == 9000 and p['execution']['internal_seconds'] == 8970
    assert p['matched_original_H4'] == original
    assert not {'original_H4_UNAUTHORIZED_WEIGHTS','original_H4_UNSELECTED_ARCHIVE'} & set(p['payload_keys'])
    assert {'original_H4_FIT_PASS001','original_H4_FIT_PASS002','original_H4_SCORE'} <= set(p['payload_keys'])

    calls = []
    monkeypatch.setattr(x, '_h4_factored_issue_mix_plan', lambda value, design: calls.append((value, design)) or value)
    plain = x.build_h4_factored_scientific_plan(name=p['name'], source_owners={}, runtime={'source_commit': 'commit'},
        acceptance=ref('/acceptance.json'), design=ref('/design.json'))
    assert plain == p and not calls
    x.build_h4_factored_scientific_plan(name=p['name'], source_owners={}, runtime={'source_commit': 'commit'},
        acceptance=ref('/acceptance.json'), design=ref('/design.json'), issue_mix_design=x.H4_ISSUE_MIX_DESIGN)
    assert len(calls) == 1 and calls[0][0] == p and calls[0][1] == x.H4_ISSUE_MIX_DESIGN


@pytest.mark.parametrize('issue_mix', [False, True])
def test_h4_factored_scientific_fixed_lifecycle_without_extra_model_work_and_score_after_final(monkeypatch,tmp_path,issue_mix):
    from contextlib import contextmanager
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_future_state_training_v1 as train
    initial,_,_,_,cert,prior=h4_factored_qualification_fixture(monkeypatch,tmp_path);fresh=x._h4_factored_qualification_model
    model,*_=fresh(initial);factory={'factory_state':x.cuda_state(model),'outside':x._qualification_outside(model),
        'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()]}
    def targets(n,k):
        known=np.arange(n)<k;issue=np.arange(n,dtype=np.int64)*300_000_000_000
        return {'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64)+100,'preference_class':np.where(known,np.arange(n)%3,-1).astype(np.int64),
            'preference_mask':known,'preference_available_ns':np.where(known,issue+240*60_000_000_000,-1)}
    ft,st=targets(70579,60215),targets(70881,60694);provider=object()
    fc={'rows':70579,'provider':provider,'normalization':{},'feature_archive_decodes':1}
    sc={'rows':70881,'provider':provider,'feature_archive_decodes':0,'h4_score_certificate':{'own_SCORE':True}}
    def build(plan):
        m,_,_,c,p,_,runtime,setup=fresh(initial)
        return m,fc,ft,c,p,np.flatnonzero(ft['preference_mask']).astype(np.int64),runtime,setup
    monkeypatch.setattr(x,'_h4_factored_qualification_model',build)
    for name in ('_qualification_model','_relative_qualification_model','_qualification_step','_relative_qualification_step'):
        monkeypatch.setattr(x,name,lambda *a,**kw:pytest.fail('wrong numerical route'))
    # Exercise exact scheduling/publication order without another real NN training test.
    seen=[]
    def step(model,optimizer,ctx,target,take,recipe,logical,canonical):
        seen.append((logical,canonical,len(take)))
        return {'logical_index':logical,'canonical_active_batch':canonical,'rows':len(take),'issue_ns_sha256':x.base.digest(target['issue_ns'][take]),
            'source_rows_sha256':x.base.digest(target['source_rows'][take]),'synthetic_no_NN':True}
    monkeypatch.setattr(x,'_h4_factored_qualification_step',step);monkeypatch.setattr(evidence,'compile_technical_evidence_layout',lambda **kw:{'contract_sha256':'d'*64})
    @contextmanager
    def contact(*a):yield {'synthetic':True}
    monkeypatch.setattr(x,'scientific_contact',contact);monkeypatch.setattr(train,'release_phase_allocator_cache',lambda *a,**kw:{'label':kw['label']})
    checkpoints=[]; final_steps=[]
    def checkpoint(root,name,model,optimizer,trajectory,binding,cursor,steps,scores,runtime):
        if cursor == 1256: final_steps.extend(copy.deepcopy(steps))
        checkpoints.append(cursor);receipt=x.base.publish_json(root,name+'_RECEIPT.json',{'cursor':cursor,'scores':scores})
        return {'checkpoint':ref(root/(name+'.pt')),'receipt':receipt}
    monkeypatch.setattr(x,'scientific_checkpoint',checkpoint)
    def score_context(plan,fit,counts):
        assert checkpoints==[256,512,768,1024,1256] and json.loads((tmp_path/'FINAL1256_RECEIPT.json').read_text())['cursor']==1256
        assert fit is fc;counts['SCORE_source_npz_decodes']+=1;counts['SCORE_source_arrays_decoded']+=15;counts['SCORE_target_projections']+=1
        return sc,st
    monkeypatch.setattr(x,'_h4_factored_scientific_score_context',score_context)
    def readout(model,ctx,target,plan,root,name,counts,score=False):
        n=ctx['rows'];batches=(n+95)//96;counts['NN_forwards']+=batches;counts['provider_packet_gathers']+=batches;counts['forward_rows']+=n
        if score:counts['SCORE_rows']+=n
        arrays={'h4_preference_component_logits':np.zeros((n,2),np.float32),'h4_preference_prediction_valid':np.ones((n,1),bool),
            'issue_ns':target['issue_ns'],'source_rows':target['source_rows']}
        return {'arrays':ref(root/(name+'.npz')),'rows':n},{'rows':n,'known_rows':int(target['preference_mask'].sum())},ref(root/(name+'_SCORE.json')),arrays
    monkeypatch.setattr(x,'_h4_factored_scientific_readout',readout)
    def diagnostic(plan,ctx,target,pred,meta,fit_scores,counts,**retained):
        assert set(retained['fit_predictions']) == {'FIT_PASS001','FIT_PASS002'}
        assert retained['fit_target'] is ft and retained['fit_certificate'] is cert
        assert ctx is sc and counts['SCORE_rows']==70881 and set(fit_scores)=={'FIT_PASS001','FIT_PASS002'}
        counts['matched_original_prediction_packet_loads']+=3;counts['matched_original_prediction_arrays_decoded']+=12;counts['frozen_prediction_packet_loads']+=7;counts['episode_npz_decodes']+=2;counts['episode_arrays_decoded']+=5
        return {'synthetic':True}
    monkeypatch.setattr(x,'_h4_factored_scientific_diagnostics',diagnostic)
    recipe=x.base.read(initial['inputs']['procedure'])['recipe'];initial['inputs'].update(scientific_design=ref('/design.json'),factory_reference=ref('/INITIAL_factory.json'),initial_score=ref('/INITIAL_score.json'))
    limits={'model_constructions':1,'NN_forwards':3467,'provider_packet_gathers':3467,'forward_rows':332469,'optimizer_constructions':1,
        'optimizer_updates':1256,'backward_calls':1256,'normalization_fits':0,'target_statistics_fits':0,'raw_feature_materializations':0,
        'SCORE_rows':70881,'TEST_rows':0,'checkpoint_writes':5,'checkpoint_readbacks':5,'checkpoint_loads':0,'model_restores':0,'model_fits':1,
        'matched_original_prediction_packet_loads':3,'matched_original_prediction_arrays_decoded':12,'frozen_prediction_packet_loads':7,'SCORE_target_projections':1,'SCORE_source_npz_decodes':1,'SCORE_source_arrays_decoded':15,'episode_npz_decodes':2,'episode_arrays_decoded':5}
    plan={**initial,'factory':factory,'recipe':recipe,'contact_at_update':2,'limits':limits,'schedule':{'batch_rows':96,'batches_per_pass':628,
        'tail_rows':23,'logical_batches':1256,'update_flags':[True]*1256,'FIT_evaluation_after_updates':[628,1256],
        'checkpoint_after_updates':list(x.H4_SCI_CHECKPOINTS)}}
    if issue_mix:
        control = {**plan['schedule'], 'passes': 2, 'shuffle': False, 'drop_last': False}
        active = np.flatnonzero(ft['preference_mask']).astype(np.int64)
        plan['schedule'] = x._h4_issue_mix_schedule(control, known_rows=len(active), seed=20260911,
            canonical_active_rows_sha256=x.base.digest(active))
        plan['inputs'].update(issue_mix_control_plan=ref('/mix_control.json'), issue_mix_design=x.H4_ISSUE_MIX_DESIGN)
        plan['metadata'].update(FIT_issue_ns_sha256=x.base.digest(ft['issue_ns']), FIT_source_rows_sha256=x.base.digest(ft['source_rows']),
            common_known_mask_sha256=x.base.digest(ft['preference_mask']), fit_cutoff_ns=10**18)
        recipe = {**recipe, 'seed': 20260911}; plan['recipe'] = recipe
        plan['inputs']['procedure'] = x.base.publish_json(tmp_path, 'mix_procedure.json', {'recipe': recipe})
        old_read = x.base.read
        monkeypatch.setattr(x.base, 'read', lambda value: {'schedule': control} if value == plan['inputs']['issue_mix_control_plan'] else old_read(value))
        comparisons = []
        monkeypatch.setattr(x, '_h4_issue_mix_primary_comparison', lambda p, d: comparisons.append((p, d)) or {'joined': True})
    result=x.scientific(plan,ref('/SCI_plan.json'),tmp_path)
    assert result['counts']==limits and result['initial_score_reused']==initial['inputs']['initial_score']
    assert len(seen)==1256 and seen[627]==(627,627,23) and seen[-1]==(1255,627,23)
    assert sum(v[2]for v in seen)==120430 and len(final_steps) == 1256
    if issue_mix:
        assert len(result['trajectory']['mixed_batch_bindings']) == 1256
        assert result['trajectory']['mixed_batch_bindings'][627]['rows'] == 23 and len(comparisons) == 1
        assert all('canonical_active_batch' not in step and step['sampler_layout'] == x.H4_ISSUE_MIX_VARIANT for step in final_steps)
        assert 'canonical_batch_bindings' not in result['trajectory']
    else:
        assert result['trajectory']['canonical_batch_bindings'][627]['rows']==23
        assert all('canonical_active_batch' in step and 'mixed_batch_in_pass' not in step for step in final_steps)
    assert result['FIT_scores']['FIT_PASS001']['known_rows']==60215 and result['FIT_scores']['FIT_PASS002']['known_rows']==60215
    assert (tmp_path/'SCORE_H4_PREFERENCE_CERTIFICATE.json').is_file() and not result['qualification_weights_loaded']
    assert not {'relative_fit_statistics','fit_prior','FIT_active_rows'}&set(result['trajectory'])


@pytest.mark.parametrize('equal', [True, False])
def test_h4_factored_score_projection_requires_exact_original_certificate(monkeypatch, equal):
    target = {'synthetic_targets': True}; ctx = {'h4_score_certificate': {'exact_original': 1}}
    original_ref = ref('/original_H4_SCORE_certificate.json')
    monkeypatch.setattr(x, '_h4_scientific_score_context', lambda *a: (ctx, target))
    monkeypatch.setattr(x.base, 'read', lambda r: {'exact_original': 1 if equal else 2})
    plan = {'matched_original_H4': {'SCORE_target_certificate': original_ref}}
    if not equal:
        with pytest.raises(ValueError, match='EXACT_ORIGINAL_SCORE_CERTIFICATE'):
            x._h4_factored_scientific_score_context(plan, {}, {})
    else:
        actual, labels = x._h4_factored_scientific_score_context(plan, {}, {})
        assert actual is ctx and labels is target


def test_h4_factored_scientific_payload_guard_only_new_outputs_and_declared_originals(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda value: captured.append(value) or {'denied_attempts': 0})
    inputs = {'original_H4_SCORE': ref('/original_SCORE.npz'), 'old_initial': ref('/OLD_INITIAL.pt')}
    p = {'model_function': x.H4_FACTORED_MODEL_FUNCTION, 'inputs': inputs,
        'payload_keys': ['original_H4_SCORE'], 'output_root': str(tmp_path)}
    x.relative_scientific_payload_guard(p)
    active = captured[0]; allowed = {active['inputs'][k]['path'] for k in active['payloads']}
    assert '/OLD_INITIAL.pt' not in allowed and '/original_SCORE.npz' in allowed
    assert {str(tmp_path / name) for name in x.H4_SCI_OUTPUTS} <= allowed



def test_h4_factored_final_diagnostics_preserve_primitive_and_original_three_class_packets(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    axis = {'issue_ns': np.arange(3, dtype=np.int64), 'source_rows': np.arange(3, dtype=np.int64) + 10}
    own = {**axis, 'h4_preference_component_logits': np.zeros((3, 2), np.float32),
        'h4_preference_prediction_valid': np.ones((3, 1), bool)}
    old = {**axis, 'h4_preference_logits': np.zeros((3, 3), np.float32),
        'h4_preference_prediction_valid': np.ones((3, 1), bool)}
    headers = lambda packet: {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': x.base.digest(v)} for k, v in packet.items()}
    original = {'model_contract': {'original_three_class': True}, 'predictions': {k: {
        'arrays': ref('/original_' + k + '.npz'), 'array_headers': headers(old)} for k in ('FIT_PASS001', 'FIT_PASS002', 'SCORE')}}
    inputs = {key: ref('/' + key + '.json') for key in ('episode_context_result', 'episode_association_result',
        'score_source_certificate', 'score_source_schema', 'task_contract', 'h4_fit_certificate', 'h4_fit_class_prior',
        'scientific_design', 'reference_projection', 'initial_score')}
    for key in ('episode_context_arrays', 'episode_association_arrays', 'score_source_arrays', 'control_one'):
        inputs[key] = ref('/' + key + '.npz')
    context = {'context': {'episode_contract': {}, 'episode_identity': {}, 'legs_sha256': 'l' * 64},
        'private_arrays': {'EPISODE_CONTEXT': {'array_headers': {}}}}
    ledger = {x.H4_ASSOCIATION_PREFIX + k: np.zeros((3, 5, 2), np.int64) for k in x.H4_ASSOCIATION_KEYS}
    association = {'private_arrays': {'EPISODE_READOUT': {'array_headers': headers(ledger)}},
        'readout': {'reports': {'whole_close_episode_association': {}}}}
    docs = {inputs['episode_context_result']['path']: context, inputs['episode_association_result']['path']: association}
    monkeypatch.setattr(x.base, 'read', lambda r: docs.get(r['path'], {}))
    reads = []
    def views(binding, inventory, keys):
        reads.append((binding, tuple(keys)))
        if binding in [d['arrays'] for d in original['predictions'].values()]:
            assert tuple(keys) == ('issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid')
            return old
        if binding == inputs['episode_context_arrays']: return {'legs': np.empty(0)}
        if binding == inputs['episode_association_arrays']: return ledger
        return {'legacy_binary_control': True}
    monkeypatch.setattr(x, '_h4_scientific_views', views)
    monkeypatch.setattr(x, '_h4_scientific_control', lambda p, name, packet: packet)
    seen = {}
    def path_report(**kwargs):
        seen['path'] = kwargs
        assert kwargs['predictions'] is own and kwargs['matched_original_predictions'] is old
        assert kwargs['matched_original_model_contract'] == original['model_contract']
        return {'synthetic_report': True}
    def aggregate(**kwargs):
        seen['aggregate'] = kwargs
        assert set(kwargs['own_predictions_by_population']) == {'FIT_PASS001', 'FIT_PASS002', 'SCORE'}
        assert all(packet is old for packet in kwargs['original_predictions_by_population'].values())
        assert all(packet is own for packet in kwargs['own_predictions_by_population'].values())
        return {'synthetic_comparison': True}
    monkeypatch.setattr(evidence, 'review_h4_factored_preference_outputs', path_report)
    monkeypatch.setattr(evidence, 'h4_factored_preference_comparative_scores', aggregate)
    plan = {'inputs': inputs, 'matched_original_H4': original, 'controls': {'one': {
        'input_key': 'control_one', 'array_headers': {}, 'consumed': ['one']}},
        'metadata': {'model_contract': {'own_two_components': True}, 'SCORE_rows': 3}, 'path_summary_quantiles': [.5]}
    score_ctx = {'h4_source_events': {}, 'h4_score_certificate': {'SCORE': True}}
    packet_meta = {'arrays': ref('/own_SCORE.npz'), 'array_headers': headers(own)}
    fit_meta = {k: {'arrays': ref('/own_' + k + '.npz'), 'array_headers': headers(own)} for k in ('FIT_PASS001', 'FIT_PASS002')}
    fit_target, score_target, fit_cert = {'FIT': True}, {'SCORE': True}, {'FIT_certificate': True}
    counts = dict.fromkeys(('matched_original_prediction_packet_loads', 'matched_original_prediction_arrays_decoded',
        'frozen_prediction_packet_loads', 'episode_npz_decodes', 'episode_arrays_decoded'), 0)
    result = x._h4_factored_scientific_diagnostics(plan, score_ctx, score_target, own, packet_meta, {}, counts,
        fit_predictions={k: own for k in fit_meta}, fit_prediction_metadata=fit_meta, fit_target=fit_target, fit_certificate=fit_cert)
    assert counts == {'matched_original_prediction_packet_loads': 3, 'matched_original_prediction_arrays_decoded': 12,
        'frozen_prediction_packet_loads': 1, 'episode_npz_decodes': 2, 'episode_arrays_decoded': 5}
    assert seen['aggregate']['targets_by_population'] == {'FIT': fit_target, 'SCORE': score_target}
    assert seen['aggregate']['target_certificates_by_population'] == {'FIT': fit_cert, 'SCORE': score_ctx['h4_score_certificate']}
    assert result['fixed_FIT_and_SCORE_matched_H4_comparison'] == {'synthetic_comparison': True}
    assert result['model_function'] == x.H4_FACTORED_MODEL_FUNCTION and len(reads) == 6



@pytest.mark.parametrize('bad', ['admitted', 'model', 'cold'])
def test_h4_factored_scientific_acceptance_fails_before_parent_or_payload(monkeypatch, tmp_path, bad):
    acceptance, design, factorization = ref('/own_accepted.json'), ref('/own_design.json'), ref('/factorization.json')
    accepted = {'status': 'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE',
        'model_function': x.H4_FACTORED_MODEL_FUNCTION, 'scientific_fit_admitted': False, 'factorization_design': factorization,
        'full_native_inputs_and_targets_preserved': True,
        'fresh_INITIAL': {'full_state_modes_RNG_buffers_before_after_exact': True, 'old_weights_optimizer_RNG_loaded': False},
        'cold_resume': {'cold_replay': dict.fromkeys(('full10_bitexact', 'outside_bitexact', 'fresh_process'), True),
            'qualification_weights_are_not_scientific_initializer': True},
        'genuine_gradient_mechanics': dict.fromkeys(('UNKNOWN_both_direct_gradients_exact_zero',
            'known_UNRESOLVED_direct_side_gradient_exact_zero', 'known_directional_both_direct_gradients_nonzero'), True)}
    adopted = {'acceptance': acceptance, 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'status': 'ADOPTED_SOURCE_EVALUATION_QUALIFICATION_ONLY_NO_PLAN_ADMITTED'}
    if bad == 'admitted': accepted['scientific_fit_admitted'] = True
    elif bad == 'model': adopted['model_function'] = x.H4_MODEL_FUNCTION
    else: accepted['cold_resume']['cold_replay']['full10_bitexact'] = False
    policy = tmp_path / 'policy.json'
    policy.write_text(json.dumps({'current_work': {x.WORK_KEY: {'next_H4_factored_preference_candidate': {
        'design': factorization, 'mechanics_acceptance': acceptance,
        'next_scientific_trial': {'prerequisites': acceptance, 'scientific_design': design}}}}}))
    monkeypatch.setattr(x.base, 'POLICY', policy)
    monkeypatch.setattr(x.base, 'read', lambda r: accepted if r == acceptance else adopted)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('bad acceptance decoded payload'))
    monkeypatch.setattr(x, 'parent_metadata_witness', lambda *a, **k: pytest.fail('bad acceptance passed to parents'))
    with pytest.raises(ValueError, match='H4_FACTORED_SCI_ACCEPTANCE'):
        x._h4_factored_scientific_inputs(acceptance, design)


def test_h4_factored_scientific_guard_and_inspect_use_only_own_outputs(monkeypatch,tmp_path):
    captured=[];monkeypatch.setattr(x.ancestry,'payload_guard',lambda p:captured.append(p)or{'denied_attempts':0})
    inputs={'feature_archive':ref('/features.npz')};p={'model_function':x.H4_FACTORED_MODEL_FUNCTION,'inputs':inputs,'payload_keys':['feature_archive'],'output_root':str(tmp_path/'OWN')}
    x.relative_scientific_payload_guard(p);declared=captured[0]
    allowed={declared['inputs'][v['input_key']]['path']for v in declared['payloads'].values()}
    assert allowed=={'/features.npz'}|{str(tmp_path/'OWN'/name)for name in x.H4_SCI_OUTPUTS}
    assert len([v for v in allowed if v.endswith('.pt')])==5 and not any('1416' in v or v.endswith('/INITIAL.pt')for v in allowed)
    monkeypatch.setattr(x.base,'REPO',Path.cwd());monkeypatch.setattr(x.base,'git',lambda *a:'work/gx1-current');monkeypatch.setattr(x.base,'read',lambda _:p)
    sentinel=object();calls=[];monkeypatch.setattr(x,'inspect_relative_scientific',lambda *a,**kw:calls.append(kw)or sentinel)
    assert x.inspect_scientific(Path('/plan.json'),'a'*64,admitted=False)is sentinel
    assert calls==[{'admitted':False,'model_function':x.H4_FACTORED_MODEL_FUNCTION}]



def h4_issue_mix_fixture(monkeypatch):
    import random
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    control = {'passes': 2, 'batch_rows': 3, 'batches_per_pass': 3, 'logical_batches': 6,
        'update_flags': [True] * 6, 'shuffle': False, 'drop_last': False, 'tail_rows': 1,
        'FIT_evaluation_after_updates': [3, 6], 'FIT_evaluation_rows': 10, 'readout_batch_rows': 3,
        'SCORE_evaluation_after_updates': [6], 'checkpoint_after_updates': [3, 6]}
    active = np.asarray([0, 2, 3, 5, 6, 8, 9], np.int64); known = np.zeros(10, bool); known[active] = True
    issue = np.arange(10, dtype=np.int64); source = issue + 100
    target = {'issue_ns': issue, 'source_rows': source, 'preference_mask': known,
        'preference_available_ns': np.where(known, issue + 4, -1)}
    schedule = x._h4_issue_mix_schedule(control, known_rows=7, seed=20260911, canonical_active_rows_sha256=x.base.digest(active))
    inputs = {key: ref('/mix/' + key + '.json') for key in ('normalization', *x.H4_QUALIFICATION_DATA_REFS,
        'scientific_design', 'factorization_design', 'factory_reference', 'issue_mix_control_plan', 'issue_mix_design')}
    plan = {'schedule': schedule, 'inputs': inputs, 'metadata': {'model_contract': {'unchanged': True}, 'fit_cutoff_ns': 100,
        'FIT_issue_ns_sha256': x.base.digest(issue), 'FIT_source_rows_sha256': x.base.digest(source),
        'common_known_mask_sha256': x.base.digest(known), 'runtime': {'library_versions': {}, 'gpu': {}}}}
    monkeypatch.setattr(x.base, 'read', lambda value: {'schedule': control} if value == inputs['issue_mix_control_plan'] else {})
    monkeypatch.setattr(core, 'training_rng', lambda: {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()})
    return control, schedule, active, target, plan


def test_h4_issue_mix_private_rng_sorted_bijections_and_independent_passes(monkeypatch):
    import random
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    control, schedule, active, target, plan = h4_issue_mix_fixture(monkeypatch)
    before = core.state_sha({'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()})
    again = x._h4_issue_mix_schedule(control, known_rows=7, seed=20260911, canonical_active_rows_sha256=x.base.digest(active))
    assert schedule == again
    reference = np.random.Generator(np.random.PCG64(20260911)); expected = []
    for _ in range(2):
        raw = reference.permutation(7)
        expected.extend(np.sort(raw[left:left + 3]).tolist() for left in range(0, 7, 3))
    assert schedule['position_takes'] == expected
    assert [len(take) for take in expected] == [3, 3, 1] * 2
    for offset in (0, 3): assert sorted(sum(expected[offset:offset + 3], [])) == list(range(7))
    assert expected[:3] != expected[3:] and schedule['raw_permutation_sha256_by_pass'][0] != schedule['raw_permutation_sha256_by_pass'][1]
    assert before == core.state_sha({'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()})
    assert x._h4_issue_mix_validate_schedule(schedule, control) is schedule


def test_h4_issue_mix_full_geometry_keeps_every_known_issue_and_exact_tail(monkeypatch):
    control, *_ = h4_issue_mix_fixture(monkeypatch)
    control.update(batch_rows=96, batches_per_pass=628, logical_batches=1256, tail_rows=23, update_flags=[True] * 1256)
    schedule = x._h4_issue_mix_schedule(control, known_rows=60215, seed=20260911, canonical_active_rows_sha256='k' * 64)
    assert len(schedule['position_takes']) == 1256 and len(schedule['position_take_sha256_by_logical_batch']) == 1256
    assert [len(schedule['position_takes'][i]) for i in (0, 627, 628, 1255)] == [96, 23, 96, 23]
    for left in (0, 628):
        assert np.array_equal(np.sort(np.concatenate(schedule['position_takes'][left:left + 628])), np.arange(60215))
    assert schedule['shuffle'] is True and schedule['variant'] == x.H4_ISSUE_MIX_VARIANT


@pytest.mark.parametrize('mutation', ['duplicate', 'order', 'missing', 'boolean', 'take_hash', 'stream_hash', 'schedule_hash', 'variant'])
def test_h4_issue_mix_rejects_unbound_or_nonbijective_positions(monkeypatch, mutation):
    control, schedule, *_ = h4_issue_mix_fixture(monkeypatch)
    if mutation == 'duplicate': schedule['position_takes'][0][0] = schedule['position_takes'][0][1]
    if mutation == 'order': schedule['position_takes'][0].reverse()
    if mutation == 'missing': schedule['position_takes'].pop()
    if mutation == 'boolean': schedule['position_takes'][0][0] = True
    if mutation == 'take_hash': schedule['position_take_sha256_by_logical_batch'][0] = '0' * 64
    if mutation == 'stream_hash': schedule['sorted_partition_stream_sha256_by_pass'][0] = '0' * 64
    if mutation == 'schedule_hash': schedule['schedule_sha256'] = '0' * 64
    if mutation == 'variant': schedule['variant'] = 'unregistered_shuffle'
    with pytest.raises(ValueError): x._h4_issue_mix_validate_schedule(schedule, control)


@pytest.mark.parametrize('mutation', [None, 'active', 'issue_axis', 'source_axis', 'known_mask', 'maturity', 'seed'])
def test_h4_issue_mix_trajectory_seals_runtime_source_issue_cursor_and_rng(monkeypatch, mutation):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    control, schedule, active, target, plan = h4_issue_mix_fixture(monkeypatch)
    recipe = {'seed': 20260911}
    if mutation == 'active': active = active[::-1]
    if mutation == 'issue_axis': target['issue_ns'][0] += 1
    if mutation == 'source_axis': target['source_rows'][0] += 1
    if mutation == 'known_mask': target['preference_mask'][active[0]] = False
    if mutation == 'maturity': target['preference_available_ns'][active[0]] = 100
    if mutation == 'seed': recipe['seed'] += 1
    if mutation:
        with pytest.raises(ValueError): x._h4_issue_mix_trajectory(plan, [], active, target, recipe)
        return
    before = core.state_sha(core.training_rng())
    trajectory = x._h4_issue_mix_trajectory(plan, [], active, target, recipe)
    assert before == core.state_sha(core.training_rng()) and trajectory['schedule'] is schedule
    assert 'canonical_batch_bindings' not in trajectory and len(trajectory['canonical_reference_batch_bindings']) == 3
    assert len(trajectory['mixed_batch_bindings']) == 6
    for cursor, binding in enumerate(trajectory['mixed_batch_bindings'], 1):
        batch, take = x._h4_issue_mix_batch(schedule, active, target, cursor)
        assert np.array_equal(take, active[np.asarray(schedule['position_takes'][cursor - 1])])
        assert binding['logical_index'] == cursor - 1 and binding['pass_index'] == (cursor - 1) // 3 + 1
        assert binding['mixed_batch_in_pass'] == batch and binding['sampler_layout'] == x.H4_ISSUE_MIX_VARIANT
        assert binding['issue_ns_sha256'] == x.base.digest(target['issue_ns'][take])
        assert binding['source_rows_sha256'] == x.base.digest(target['source_rows'][take])
        assert binding['canonical_active_indices_sha256'] == core.state_sha(take)
    from gx1.audit import native_future_state_training_v1 as train
    # This is a hash-boundary probe, not a valid model checkpoint or restore.
    checkpoint = dict.fromkeys(('model_state', 'optimizer_state', 'scheduler_state', 'rng_state', 'training',
        'optimizer_parameter_names', 'steps', 'scores'))
    checkpoint.update(trajectory=trajectory, position=train.position(schedule, 1))
    original = train.checkpoint_proof(checkpoint)
    changed = copy.deepcopy(checkpoint); changed['trajectory']['mixed_batch_bindings'][0]['source_rows_sha256'] = 'changed'
    assert train.checkpoint_proof(changed)['trajectory'] != original['trajectory']
    changed = copy.deepcopy(checkpoint); changed['position'] = train.position(schedule, 2)
    assert train.checkpoint_proof(changed)['position'] != original['position']
    assert train.checkpoint_proof(changed)['trajectory'] == original['trajectory']


@pytest.mark.parametrize('cursor', [0, 7, True, 1.0])
def test_h4_issue_mix_cursor_is_exact_logical_update_not_canonical_block(monkeypatch, cursor):
    _, schedule, active, target, _ = h4_issue_mix_fixture(monkeypatch)
    with pytest.raises(ValueError, match='H4_ISSUE_MIX_CURSOR'): x._h4_issue_mix_batch(schedule, active, target, cursor)


def test_h4_issue_mix_wrong_design_rejected_before_policy_or_payload(monkeypatch):
    monkeypatch.setattr(x.base, 'read', lambda *a: pytest.fail('wrong design reached metadata'))
    with pytest.raises(ValueError, match='H4_ISSUE_MIX_PINNED_DESIGN'):
        x._h4_factored_issue_mix_plan({}, {**x.H4_ISSUE_MIX_DESIGN, 'sha256': '0' * 64})



@pytest.mark.parametrize('mutation', [None, 'mask', 'conditional', 'proper_json', 'monthly'])
def test_h4_issue_mix_primary_json_comparison_keeps_cohorts_both_passes_months_and_empty_unknown(monkeypatch, mutation):
    def metrics(value, empty=False):
        return {'known_valid_rows': 0 if empty else 3, 'prediction_valid_rows': 0 if empty else 4,
            'true_class_counts': [0, 0, 0] if empty else [1, 1, 1], 'own_FIT_prior': {'fixed': True}, 'encoded_INITIAL': {'fixed': True},
            'model': {'NLL': None if empty else value, 'multiclass_Brier': None if empty else value + 1},
            'conditional_UP_DOWN': {'selected_mask_sha256': 'conditional', 'model': {
                'NLL': None if empty else value / 2, 'two_class_Brier': None if empty else value / 3, 'UP_AUC': None if empty else .5}}}
    def cell(value, empty=False):
        return {'full_rows': 0 if empty else 4, 'known_rows': 0 if empty else 3, 'UNKNOWN_rows': 0 if empty else 1,
            'paired_known_valid_rows': 0 if empty else 3, 'paired_known_valid_mask_sha256': 'empty' if empty else 'known',
            'own_full_support': metrics(value, empty)}
    def population(value):
        return {**cell(value), 'per_UTC_month': {'first': cell(value), 'empty': cell(value, True)}}
    baseline = {'populations': {name: population(1.) for name in ('FIT_PASS001', 'FIT_PASS002', 'SCORE')}}
    current = {'populations': {name: population(.9) for name in ('FIT_PASS001', 'FIT_PASS002', 'SCORE')}}
    inputs = {key: ref('/mix/' + key + '.json') for key in ('issue_mix_control_diagnostics', 'issue_mix_control_plan', 'issue_mix_control_result',
        'issue_mix_control_FIT_PASS001_score', 'issue_mix_control_FIT_PASS002_score', 'issue_mix_control_SCORE_PREDICTIONS_score')}
    lookup = {inputs['issue_mix_control_diagnostics']['path']: {'fixed_FIT_and_SCORE_matched_H4_comparison': baseline}}
    for population_name, source_name in (('FIT_PASS001', 'FIT_PASS001'), ('FIT_PASS002', 'FIT_PASS002'), ('SCORE', 'SCORE_PREDICTIONS')):
        lookup[inputs['issue_mix_control_' + source_name + '_score']['path']] = {'metrics': copy.deepcopy(baseline['populations'][population_name]['own_full_support'])}
    if mutation == 'mask': current['populations']['FIT_PASS001']['paired_known_valid_mask_sha256'] = 'other'
    if mutation == 'conditional': current['populations']['FIT_PASS001']['own_full_support']['conditional_UP_DOWN']['selected_mask_sha256'] = 'other'
    if mutation == 'proper_json': lookup[inputs['issue_mix_control_FIT_PASS001_score']['path']]['metrics']['model']['NLL'] = 2.
    if mutation == 'monthly': current['populations']['FIT_PASS001']['per_UTC_month'].pop('empty')
    monkeypatch.setattr(x.base, 'read', lambda binding: lookup[binding['path']])
    if mutation:
        with pytest.raises(ValueError): x._h4_issue_mix_primary_comparison({'inputs': inputs}, {'fixed_FIT_and_SCORE_matched_H4_comparison': current})
        return
    report = x._h4_issue_mix_primary_comparison({'inputs': inputs}, {'fixed_FIT_and_SCORE_matched_H4_comparison': current})
    assert set(report['populations']) == {'FIT_PASS001', 'FIT_PASS002', 'SCORE'}
    for value in report['populations'].values():
        assert value['joint']['issue_mix_minus_control']['NLL'] == pytest.approx(-.1)
        assert value['conditional_UP_DOWN']['issue_mix_minus_control']['NLL'] == pytest.approx(-.05)
        assert value['per_UTC_month']['empty']['joint']['issue_mix_minus_control']['NLL'] is None
    assert report['all_fixed_passes_and_UTC_months_reported'] and not report['model_or_threshold_selected']

def temporal_initial_metadata_fixture(monkeypatch, tmp_path):
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    refs = {k: ref('/temporal_' + k + '.json') for k in ('manifest', 'cohort', 'data_design',
        'normalization', 'binding', 'task', 'cert', 'prior', 'snapshot', 'base_manifest',
        'state_cert', 'stats_plan', 'stats_claim', 'stats_result', 'stats_terminal',
        'SOURCE_receipt', 'SOURCE_manifest', 'FINAL_receipt', 'FINAL_manifest')}
    refs.update(feature=ref('/features.npz'), state=ref('/parent_truth.npz'), h4=ref('/prefix_h4.npz'))
    geometry = {'batch_rows': 96, 'batches': 364, 'forward_rows': 34926, 'tail_rows': 78, 'optimizer_updates': 0}
    architecture = {'dropout': .05, 'multi_tf_num_layers': 2, 'multi_tf_scale': .5,
        'specialist_num_layers': 1, 'specialist_fusion_scale': .25, 'cross_family_fusion_scale': .25}
    design = {'schema_version': 'gx1_H4_temporal_factored_initial_design_v1',
        'status': 'ADOPTED_SOURCE_PREPARATION_ONLY_NO_MODEL_ADMISSION', 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'factorization_design': x.H4_FACTORED_DESIGN, 'rows': 34926, 'known_rows': 29774, 'unknown_rows': 5152,
        'class_counts': [7296, 7890, 14588], 'fit_cutoff_ns': 1625097600000000000, 'reference_seed': 20260911,
        'architecture': architecture, 'initial_geometry': geometry,
        'known_axis_geometry': {'batches': 311, 'rows': 29774, 'tail_rows': 14},
        'statistics_plan': refs['stats_plan'], 'statistics_result': refs['stats_result'],
        'temporal_manifest': refs['manifest'], 'cohort_binding': refs['cohort'], 'data_binding_design': refs['data_design'],
        'normalization': refs['normalization'], 'input_binding': refs['binding'], 'H4_task_contract': refs['task'],
        'H4_fit_certificate': refs['cert'], 'H4_fit_prior': refs['prior'], 'H4_fit_arrays': refs['h4'],
        **{k: False for k in ('initial_forward_authorized', 'training_authorized', 'statistics_refit_authorized',
            'TEST_authorized', 'whole_goal_complete')}}
    task = {'rows': 34926, 'fit_cutoff_ns': design['fit_cutoff_ns'], 'issue_ns_sha256': 'i'*64, 'source_rows_sha256': 's'*64}
    cert = {'known_rows': 29774, 'unknown_rows': 5152, 'class_counts': design['class_counts'], 'common_known_mask_sha256': 'm'*64}
    prior = {'own_prefix': True}; norm = {'contract_sha256': 'n'*64}; binding = {'contract_sha256': 'b'*64}
    manifest = {'schema_version': x.data.H4_TEMPORAL_SCHEMA, 'fold_id': 'F1', 'design': refs['data_design'],
        'cohort_binding': refs['cohort'], 'normalization': refs['normalization'], 'input_binding_ref': refs['binding'],
        'input_binding': binding, 'task_contract': refs['task'], 'H4_fit_class_prior': refs['prior'],
        'source_snapshot': refs['snapshot'], 'base_fold_manifest': refs['base_manifest'],
        'fit': {'arrays': refs['h4'], 'certificate': refs['cert']}}
    parent_refs = {k: refs['stats_' + k] for k in ('plan', 'claim', 'result', 'terminal')}
    parent_refs.update({k: refs[k] for k in ('FINAL_receipt', 'FINAL_manifest')})
    gate = {'status': 'CLOSED_CONSUMED_COMPLETE', **{k: refs['stats_' + k] for k in ('plan', 'claim', 'result', 'terminal')},
        'execution_authorized': False, 'training_authorized': False, 'relaunch_authorized': False, 'TEST_authorized': False,
        'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
        'FINAL_backup_verified': True, 'SOURCE_backup_verified': True,
        'FINAL_backup': {k: refs['FINAL_' + k] for k in ('receipt', 'manifest')},
        'SOURCE_backup': {k: refs['SOURCE_' + k] for k in ('receipt', 'manifest')}}
    node = {'initial_candidate': {'design': x.H4_TEMPORAL_INITIAL_DESIGN},
        'statistics_plan': refs['stats_plan'], 'statistics_result': refs['stats_result'], 'statistics_manifest': refs['manifest']}
    policy = {'current_work': {x.WORK_KEY: {'next_FIT_temporal_generalization_diagnosis': node}}, 'stats': gate}
    policy_path = tmp_path/'POLICY.json'; policy_path.write_text(json.dumps(policy)); monkeypatch.setattr(x.base, 'POLICY', policy_path)
    docs = {x.H4_TEMPORAL_INITIAL_DESIGN['path']: design, refs['manifest']['path']: manifest,
        refs['base_manifest']['path']: {'fit': {'arrays': refs['state'], 'certificate': refs['state_cert']}},
        refs['snapshot']['path']: {'archive': refs['feature']}, refs['normalization']['path']: norm,
        refs['binding']['path']: binding, refs['task']['path']: task, refs['cert']['path']: cert, refs['prior']['path']: prior,
        refs['cohort']['path']: {}, refs['data_design']['path']: {}, refs['state_cert']['path']: {},
        x.H4_FACTORED_DESIGN['path']: {}, SOURCE_RECIPES['native']['path']: {'architecture': architecture,
            'recipe': {'seed': 20260911, 'train_batch_rows': 96}},
        refs['stats_plan']['path']: {'stage': 'stats', 'limits': {'normalization_fits': 1, 'H4_prior_fits': 1}},
        refs['stats_claim']['path']: {'plan': refs['stats_plan']},
        refs['stats_terminal']['path']: {'status': 'COMPLETE', 'exit_code': 0, **{k: refs['stats_'+k] for k in ('plan', 'claim', 'result')}},
        refs['stats_result']['path']: {'status': 'COMPLETE_H4_TEMPORAL_OWN_STATISTICS',
            'plan': refs['stats_plan'], 'claim': refs['stats_claim'], 'manifest': refs['manifest'],
            'counts': {'normalization_fits': 1, 'H4_prior_fits': 1}, 'source_unchanged': True, 'policy_unchanged': True,
            'all_input_bookends': True, 'CUDA_initialized': False, 'payload_guard': {'denied_attempts': 0},
            'zero_counts': {'NN_forwards': 0, 'optimizer_updates': 0}}}
    monkeypatch.setattr(x.base, 'read', lambda value: copy.deepcopy(docs[value['path']]))
    args = x._h4_temporal_initial_inputs(x.H4_TEMPORAL_INITIAL_DESIGN)
    files = list(args['inputs'].values())
    for label in ('SOURCE', 'FINAL'):
        docs[refs[label+'_manifest']['path']] = {'plan': refs['stats_plan'], 'files': files}
        docs[refs[label+'_receipt']['path']] = {'label': label, 'plan': refs['stats_plan'],
            'manifest_sha256': refs[label+'_manifest']['sha256'], 'members_verified': len(files),
            'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True}
    checked = {'manifest_value': manifest, 'normalization': norm, 'h4_task_contract': task,
        'H4_fit_class_prior': prior, 'certificates': {'fit': cert}}
    monkeypatch.setattr(x.data, 'metadata', lambda value: copy.deepcopy(checked) if value == refs['manifest'] else pytest.fail('other cohort'))
    spec = {'contract_sha256': 'c'*64, 'own_prefix': True}
    monkeypatch.setattr(x, 'model_owner', lambda: SimpleNamespace(h4_factored_preference_model_contract=lambda **kw: spec))
    return SimpleNamespace(args=args, docs=docs, refs=refs, design=design, checked=checked, spec=spec, policy=policy)


def test_h4_temporal_initial_metadata_binds_closed_own_statistics_without_payload(monkeypatch, tmp_path):
    f = temporal_initial_metadata_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('metadata payload'))
    with x.metadata_only():
        facts = x._h4_temporal_initial_metadata(f.args['inputs'], f.args['parents'], f.args['architecture'])
    assert (facts['FIT_rows'], facts['known_rows'], facts['unknown_rows']) == (34926, 29774, 5152)
    assert facts['class_counts'] == [7296, 7890, 14588] and facts['temporal_initial_geometry'] == f.design['initial_geometry']
    assert facts['model_contract'] == f.spec
    assert not {'h4_full_axis_proof', 'factored_control_factory_reference'} & set(f.args['inputs'])


@pytest.mark.parametrize('fault', ['design_ref', 'cutoff', 'manifest_ref', 'prior_ref', 'cohort_ref', 'source_geometry',
    'closed_gate', 'physical_FINAL', 'producer_count', 'producer_NN'])
def test_h4_temporal_initial_metadata_rejects_wrong_design_cohort_statistics_and_parent(monkeypatch, tmp_path, fault):
    f = temporal_initial_metadata_fixture(monkeypatch, tmp_path); inputs = copy.deepcopy(f.args['inputs'])
    if fault == 'design_ref': inputs['temporal_initial_design']['sha256'] = 'f'*64
    if fault == 'cutoff': f.docs[x.H4_TEMPORAL_INITIAL_DESIGN['path']]['fit_cutoff_ns'] += 300_000_000_000
    if fault == 'manifest_ref': inputs['fold_manifest'] = ref('/old_full_year_manifest.json')
    if fault == 'prior_ref': inputs['h4_fit_class_prior'] = ref('/old_full_year_prior.json')
    if fault == 'cohort_ref': inputs['temporal_cohort_binding'] = ref('/other_cohort.json')
    if fault == 'source_geometry': f.docs[x.H4_TEMPORAL_INITIAL_DESIGN['path']]['initial_geometry']['batches'] = 736
    if fault == 'closed_gate':
        f.policy['stats']['status'] = 'ADMITTED_ONE_USE'; x.base.POLICY.write_text(json.dumps(f.policy))
    if fault == 'physical_FINAL': f.docs[f.refs['FINAL_receipt']['path']]['independent_member_readback'] = False
    if fault == 'producer_count': f.docs[f.refs['stats_result']['path']]['counts']['H4_prior_fits'] = 2
    if fault == 'producer_NN': f.docs[f.refs['stats_result']['path']]['zero_counts']['NN_forwards'] = 1
    with pytest.raises(ValueError):
        x._h4_temporal_initial_metadata(inputs, f.args['parents'], f.args['architecture'])


def test_h4_temporal_initial_builder_exact_opt_in_limits_and_reference_roles(monkeypatch, tmp_path):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    f = temporal_initial_metadata_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(core, 'future_cuda_require_runtime', lambda _: None)
    monkeypatch.setattr(x.base, 'git', lambda *a: 'commit'); monkeypatch.setattr(x, 'payload_stat', lambda _: {'synthetic': True})
    plan = x.build_h4_factored_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261204_009',
        role='initial', source_owners={}, runtime={'source_commit': 'commit'}, temporal_design=x.H4_TEMPORAL_INITIAL_DESIGN)
    assert plan['qualification_profile'] == 'h4_temporal_initial' and plan['model_function'] == x.H4_FACTORED_MODEL_FUNCTION
    assert (plan['limits']['NN_forwards'], plan['limits']['forward_rows'], plan['limits']['optimizer_updates']) == (364, 34926, 0)
    assert plan['qualification_batch_order'] == [] and plan['training_authorized'] is False
    assert plan['payload_stat'].keys() == set(x.H4_QUALIFICATION_PAYLOADS)
    assert {k: plan['limits'][k] for k in ('feature_cache_payload_loads', 'parent_target_archive_loads',
        'parent_truth_fields_decoded', 'cached_H4_archive_loads', 'cached_H4_arrays_decoded')} == dict(
            feature_cache_payload_loads=1, parent_target_archive_loads=1, parent_truth_fields_decoded=14,
            cached_H4_archive_loads=1, cached_H4_arrays_decoded=5)
    assert set(x._h4_factored_initial_references(plan)) == set(x.H4_TEMPORAL_INITIAL_REFS)


@pytest.mark.parametrize('role,function', [('warm', x.H4_FACTORED_MODEL_FUNCTION), ('cold', x.H4_FACTORED_MODEL_FUNCTION),
    ('initial', x.H4_MODEL_FUNCTION), ('initial', x.RELATIVE_MODEL_FUNCTION)])
def test_h4_temporal_initial_builder_rejects_other_role_and_model_before_metadata(monkeypatch, role, function):
    monkeypatch.setattr(x, '_h4_temporal_initial_inputs', lambda *a: pytest.fail('unsupported metadata work'))
    with pytest.raises(ValueError, match='H4_TEMPORAL_INITIAL_ONLY'):
        x.build_relative_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261204_009',
            role=role, source_owners={}, runtime={}, parent=None if role == 'initial' else {},
            model_function=function, temporal_design=x.H4_TEMPORAL_INITIAL_DESIGN)


@pytest.mark.parametrize('fault', ['warm', 'cold', 'scientific', 'missing_profile', 'missing_design', 'wrong_profile'])
def test_h4_temporal_initial_profile_cannot_fall_through_to_old_routes(fault):
    plan = {'kind': 'cuda_qualification', 'role': 'initial', 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'qualification_profile': 'h4_temporal_initial', 'inputs': {'temporal_initial_design': x.H4_TEMPORAL_INITIAL_DESIGN,
            'temporal_cohort_binding': ref('/cohort.json'), 'temporal_data_binding_design': ref('/data_design.json')}}
    if fault in ('warm', 'cold'): plan['role'] = fault
    if fault == 'scientific': plan['kind'] = 'cuda_scientific'
    if fault == 'missing_profile': del plan['qualification_profile']
    if fault == 'missing_design': del plan['inputs']['temporal_initial_design']
    if fault == 'wrong_profile': plan['qualification_profile'] = 'other'
    with pytest.raises(ValueError, match='H4_TEMPORAL_INITIAL_ONLY'): x._h4_temporal_initial_profile(plan)


def test_h4_temporal_scientific_inspect_rejects_before_old_model_dispatch(monkeypatch):
    plan = {'kind': 'cuda_scientific', 'role': 'initial', 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'qualification_profile': 'h4_temporal_initial', 'output_root': '/unused',
        'inputs': {'temporal_initial_design': x.H4_TEMPORAL_INITIAL_DESIGN,
            'temporal_cohort_binding': ref('/cohort.json'), 'temporal_data_binding_design': ref('/data_design.json')}}
    monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current'); monkeypatch.setattr(x.base, 'read', lambda _: plan)
    monkeypatch.setattr(x, 'inspect_relative_scientific', lambda *a, **k: pytest.fail('old scientific dispatch'))
    with pytest.raises(ValueError, match='H4_TEMPORAL_INITIAL_ONLY'):
        x.inspect_scientific('/unused_plan.json', 'a'*64, admitted=False)


def test_h4_temporal_initial_prepare_reuses_context_targets_once_and_keeps_UNKNOWN(monkeypatch):
    n, known = 34926, 29774
    issue = 1609715100000000000 + np.arange(n, dtype=np.int64)*300_000_000_000
    rows = np.arange(n, dtype=np.int64)+100
    labels = np.concatenate((np.repeat(np.arange(3, dtype=np.int64), [7296,7890,14588]), np.full(n-known,-1,np.int64)))
    mask = labels >= 0; active = np.flatnonzero(mask).astype(np.int64)
    target = {'issue_ns': issue, 'source_rows': rows, 'preference_class': labels, 'preference_mask': mask,
        'preference_available_ns': np.where(mask, issue + 240*60_000_000_000, -1)}
    cert = {k:x.base.digest(v) for k,v in (('common_known_mask_sha256',mask),('active_FIT_rows_sha256',active),
        ('active_FIT_issue_ns_sha256',issue[active]),('active_FIT_source_rows_sha256',rows[active]))}
    prior, task = {'own_prior': True}, {'own_task': True}
    ctx = {'h4_targets': target, 'h4_target_certificate': cert, 'H4_fit_class_prior': prior, 'h4_task_contract': task,
        'population_role': 'FIT', 'truth': {'issue_ns': issue}, 'source_rows': rows, 'rows': n,
        'feature_archive_decodes': 1, 'target_archive_decodes': 1, 'cached_H4_target_archive_decodes': 1}
    plan = {'kind':'cuda_qualification','role':'initial','model_function':x.H4_FACTORED_MODEL_FUNCTION,
        'qualification_profile':'h4_temporal_initial','inputs':{k:ref('/'+k+'.json') for k in x.H4_TEMPORAL_INITIAL_REFS}}
    plan['inputs']['temporal_initial_design'] = x.H4_TEMPORAL_INITIAL_DESIGN
    loaded = []
    monkeypatch.setattr(x.data,'load_context',lambda binding,**kw: loaded.append((binding,kw)) or ctx)
    values = {'h4_fit_certificate':cert,'h4_fit_class_prior':prior,'task_contract':task}
    monkeypatch.setattr(x.base,'read',lambda binding:values[Path(binding['path']).stem])
    monkeypatch.setattr(x,'decode_npz',lambda *a,**kw:pytest.fail('duplicate cached H4 decode'))
    own, actual, *_ = x._h4_temporal_initial_prepare(plan)
    assert own is ctx and actual is target and len(loaded)==1 and loaded[0][1]=={'population':'fit'}
    assert (~actual['preference_mask']).sum()==5152 and (actual['preference_class'][~mask]==-1).all()
    assert (actual['preference_available_ns'][~mask]==-1).all() and own['temporal_decode_counts']['cached_H4_arrays_decoded']==5


def test_h4_temporal_initial_shared_loop_persists_only_own_reference_package(monkeypatch, tmp_path):
    plan, models, _, target, cert, prior = h4_factored_qualification_fixture(monkeypatch, tmp_path)
    plan.update(kind='cuda_qualification',qualification_profile='h4_temporal_initial')
    del plan['inputs']['h4_full_axis_proof']
    for key in x.H4_TEMPORAL_INITIAL_REFS:
        plan['inputs'].setdefault(key,ref('/'+key+'.json'))
    plan['inputs']['temporal_initial_design'] = x.H4_TEMPORAL_INITIAL_DESIGN
    decodes = dict(feature_cache_payload_loads=1,parent_target_archive_loads=1,parent_truth_fields_decoded=14,
        cached_H4_archive_loads=1,cached_H4_arrays_decoded=5)
    plan['limits'].update(decodes); fresh=x._h4_factored_qualification_model
    def model(p):
        result=list(fresh(p));result[1]['temporal_decode_counts']=decodes;return tuple(result)
    monkeypatch.setattr(x,'_h4_factored_qualification_model',model)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**kw:pytest.fail('INITIAL optimizer'))
    result=x.h4_factored_qualification_initial(plan,ref('/new_temporal_initial.json'),tmp_path)
    score=x.base.read(result['initial_score']);factory=x.base.read(result['factory_reference'])
    capsule=torch.load(result['initial_checkpoint']['path'],weights_only=True)
    assert result['counts']==plan['limits'] and result['whole_state_before']==result['whole_state_after']
    for value in (score,factory,capsule):
        assert all(value[key]==plan['inputs'][key] for key in x.H4_TEMPORAL_INITIAL_REFS)
        assert 'h4_full_axis_proof' not in value and 'factored_control_factory_reference' not in value
    assert capsule['optimizer_state'] is None and capsule['optimizer_updates']==0
    assert score['metrics']['model']==score['metrics']['encoded_INITIAL']


@pytest.mark.parametrize('fault', [None,'different_object','parent_contract','body_state','unexpected_buffer','outside'])
def test_h4_temporal_factory_observer_requires_same_fresh_object_and_exact_installation(monkeypatch,fault):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    parent_spec={'own_prefix_parent':True};spec={'own_prefix_factored':True};state={'modes':{'body':True},'grad_none':True,'body':'same','unchanged_buffers':'same'}
    parent=SimpleNamespace(research_objective=parent_spec, snapshot=copy.deepcopy(state), outside={'frozen':'same','buffers_sha256':'parent_three_head_buffers'},
        parameters=lambda:[SimpleNamespace(device=SimpleNamespace(type='cuda'),dtype=torch.float32)])
    ctx={'normalization':{},'input_binding':{},'h4_task_contract':{}}
    plan={'inputs':{'procedure':ref('/procedure.json'),'factorization_design':x.H4_FACTORED_DESIGN,
        'fold_manifest':ref('/own_manifest.json'),'temporal_cohort_binding':ref('/own_cohort.json')},
        'metadata':{'runtime':{},'model_contract':spec},'architecture':{}}
    monkeypatch.setattr(x,'_h4_temporal_initial_prepare',lambda p:(ctx,{}, {}, {},np.array([0],np.int64)))
    monkeypatch.setattr(x.base,'read',lambda _: {'recipe':{}})
    monkeypatch.setattr(core,'future_cuda_seed_and_runtime',lambda _: {'synthetic':True})
    monkeypatch.setattr(x,'cuda_state',lambda model:{'own_snapshot':True})
    monkeypatch.setattr(x,'_qualification_outside',lambda model:copy.deepcopy(model.outside))
    monkeypatch.setattr(x,'_h4_factored_installation_state',lambda model:copy.deepcopy(model.snapshot))
    def build(**kwargs):
        if fault=='parent_contract':parent.research_objective={'old_full_year':True}
        kwargs['parent_factory_observer'](parent)
        result=copy.copy(parent) if fault=='different_object' else parent
        result.research_objective=spec
        result.outside['buffers_sha256']='factored_two_head_buffers'
        if fault=='body_state':result.snapshot['body']='changed'
        if fault=='unexpected_buffer':result.snapshot['unchanged_buffers']='changed'
        if fault=='outside':result.outside['frozen']='changed'
        return result
    monkeypatch.setattr(x,'model_owner',lambda:SimpleNamespace(
        h4_preference_model_contract=lambda **kw:parent_spec,build_h4_factored_preference_model=build))
    if fault:
        with pytest.raises(ValueError,match='H4_TEMPORAL_INITIAL_'):x._h4_temporal_initial_model(plan)
    else:
        result=x._h4_temporal_initial_model(plan)
        assert result[0] is parent and parent._h4_factored_factory_witness['fresh_model_objects']==1
        assert parent._h4_factored_factory_witness['parent_outside']['buffers_sha256'] != parent.outside['buffers_sha256']
        assert parent._h4_factored_factory_witness['old_weights_optimizer_RNG_loaded'] is False


def test_h4_temporal_initial_inspect_rebuild_carries_exact_opt_in(monkeypatch, tmp_path):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    f = temporal_initial_metadata_fixture(monkeypatch, tmp_path)
    owners = {k:'b'*64 for k in (x.SELF_PATH,x.SELF_TEST,x.MODEL_PATH,
        'gx1/audit/native_future_state_training_v1.py','gx1/contracts/gx1_capped_execution_v1.py',
        'scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')}
    def git(*args):
        return 'work/gx1-current' if args[0]=='branch' else '' if args[0]=='diff' else 'commit'
    monkeypatch.setattr(x.base,'git',git);monkeypatch.setattr(x.base,'sha',lambda _:'b'*64)
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None)
    monkeypatch.setattr(x,'payload_stat',lambda _:{'synthetic':True})
    plan=x.build_h4_factored_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261204_099',
        role='initial',source_owners=owners,runtime={'source_commit':'commit'},temporal_design=x.H4_TEMPORAL_INITIAL_DESIGN)
    binding=ref('/own_temporal_plan.json');f.docs[binding['path']]=plan;f.docs[str(x.base.POLICY)]=f.policy
    monkeypatch.setattr(x,'validate_qualification_gate',lambda *a,**kw:None)
    monkeypatch.setattr(x,'relative_qualification_payload_guard',lambda _: {'denied_attempts':0})
    calls=[]
    def rebuilt(**kwargs):
        calls.append(kwargs);return copy.deepcopy(plan)
    monkeypatch.setattr(x,'build_relative_qualification_plan',rebuilt)
    monkeypatch.setattr(core,'collect_future_cuda_runtime_metadata',lambda:{'synthetic':True})
    monkeypatch.setattr(core,'future_cuda_runtime_matches',lambda *a:None)
    result=x.inspect_relative_qualification(binding['path'],binding['sha256'],admitted=False,
        model_function=x.H4_FACTORED_MODEL_FUNCTION)
    assert result['plan_value']==plan and result['preflight'] is True
    assert calls[0]['temporal_design']==x.H4_TEMPORAL_INITIAL_DESIGN and calls[0]['parent'] is None
    assert not torch.cuda.is_initialized()


def temporal_mechanics_metadata_fixture(monkeypatch, tmp_path):
    f = temporal_initial_metadata_fixture(monkeypatch, tmp_path)
    design = {'schema_version':'gx1_H4_temporal_factored_mechanics_design_v1',
        'status':'ADOPTED_SOURCE_PREPARATION_ONLY_NO_TRAINING_ADMISSION','model_function':x.H4_FACTORED_MODEL_FUNCTION,
        'initial_design':x.H4_TEMPORAL_INITIAL_DESIGN,'rows':34926,'known_rows':29774,'unknown_rows':5152,
        'class_counts':[7296,7890,14588],'fit_cutoff_ns':1625097600000000000,'batch_rows':96,
        'active_batches':311,'active_tail_rows':14,'model_contract':f.spec,'statistics_manifest':f.refs['manifest'],
        'initial_plan':ref('/own_prefix_initial_plan.json'),'initial_result':ref('/own_prefix_initial_result.json'),
        'initial_checkpoint':ref('/own_prefix_INITIAL.pt'),'initial_factory_reference':ref('/own_prefix_factory.json'),
        'WARM_scope':{'NN_forwards':2,'forward_rows':110,'optimizer_updates':2,'qualification_active_batch_order':[0,310]},
        'COLD_scope':{'NN_forwards':1,'forward_rows':14,'optimizer_updates':1},
        **{k:False for k in ('WARM_execution_authorized','COLD_execution_authorized','training_authorized',
            'scientific_fit_authorized','TEST_authorized','whole_goal_complete')}}
    f.docs[x.H4_TEMPORAL_MECHANICS_DESIGN['path']] = design
    f.policy['current_work'][x.WORK_KEY]['next_FIT_temporal_generalization_diagnosis']['next_prefix_mechanics'] = {
        'design':x.H4_TEMPORAL_MECHANICS_DESIGN}
    x.base.POLICY.write_text(json.dumps(f.policy))
    f.mechanics_design = design;f.args=x._h4_temporal_mechanics_inputs(x.H4_TEMPORAL_MECHANICS_DESIGN)
    return f


def test_h4_temporal_mechanics_metadata_exact_prefix_without_payload(monkeypatch,tmp_path):
    f=temporal_mechanics_metadata_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('metadata payload'))
    with x.metadata_only():facts=x._h4_temporal_mechanics_metadata(f.args['inputs'],f.args['parents'],f.args['architecture'])
    assert facts['model_contract']==f.mechanics_design['model_contract']
    assert facts['temporal_mechanics_geometry']=={'batch_rows':96,'active_batches':311,'tail_rows':14,'qualification_batch_order':[0,310]}
    assert facts['class_counts']==[7296,7890,14588] and facts['FIT_rows']==34926
    assert 'h4_full_axis_proof' not in f.args['inputs']


@pytest.mark.parametrize('fault',['reference','tail','order','scope','model','manifest'])
def test_h4_temporal_mechanics_metadata_rejects_design_or_cohort_drift(monkeypatch,tmp_path,fault):
    f=temporal_mechanics_metadata_fixture(monkeypatch,tmp_path);inputs=copy.deepcopy(f.args['inputs'])
    if fault=='reference':inputs['temporal_mechanics_design']['sha256']='f'*64
    if fault=='tail':f.mechanics_design['active_tail_rows']=23
    if fault=='order':f.mechanics_design['WARM_scope']['qualification_active_batch_order']=[0,309]
    if fault=='scope':f.mechanics_design['COLD_scope']['forward_rows']=23
    if fault=='model':f.mechanics_design['model_contract']={'old_full_year':True}
    if fault=='manifest':f.mechanics_design['statistics_manifest']=ref('/old_manifest.json')
    with pytest.raises(ValueError):x._h4_temporal_mechanics_metadata(inputs,f.args['parents'],f.args['architecture'])


@pytest.mark.parametrize('role,forwards,rows,updates',[('warm',2,110,2),('cold',1,14,1)])
def test_h4_temporal_mechanics_builder_owns_exact_sampler_factory_and_restore(monkeypatch,tmp_path,role,forwards,rows,updates):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    f=temporal_mechanics_metadata_fixture(monkeypatch,tmp_path)
    facts=x._h4_temporal_mechanics_metadata(f.args['inputs'],f.args['parents'],f.args['architecture'])
    inputs=f.args['inputs'];factory={**facts,'model_function':x.H4_FACTORED_MODEL_FUNCTION,'initial_only':True,
        **{key:inputs[key] for key in x.H4_TEMPORAL_INITIAL_REFS}}
    result={'factory_reference':f.mechanics_design['initial_factory_reference'],'initial_score':ref('/own_initial_score.json'),
        'unknown_gradient_witness':ref('/own_gradient.json'),'checkpoints':{
            name:{'checkpoint':ref('/own_warm_'+name+'.pt'),'receipt':ref('/own_warm_'+name+'_RECEIPT.json')}
            for name in ('CURSOR001','REFERENCE_CURSOR002')}}
    pairs=[v for v in result.values() if 'path' in v]+[v for cp in result['checkpoints'].values() for v in cp.values()]
    parent={k:ref('/own_parent_'+k+'.json') for k in (*x.ancestry.PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest')}
    def closed(value,current_role):
        assert value==parent and current_role==role
        return {'plan':{'inputs':{k:v for k,v in inputs.items() if role=='cold' or k!='temporal_mechanics_design'},
            'metadata':{'model_contract':facts['model_contract']}},'result':result,
            'witnessed_pairs':{(v['path'],v['sha256']) for v in pairs},'source_compatibility':{'same_owners':True}}
    monkeypatch.setattr(x,'_h4_temporal_mechanics_parent',closed)
    f.docs[result['factory_reference']['path']]=factory
    monkeypatch.setattr(core,'future_cuda_require_runtime',lambda _:None);monkeypatch.setattr(x.base,'git',lambda *a:'commit')
    monkeypatch.setattr(x,'payload_stat',lambda _:{'synthetic':True})
    plan=x.build_h4_factored_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261204_009',
        role=role,source_owners={},runtime={'source_commit':'commit'},parent=parent,
        temporal_mechanics_design=x.H4_TEMPORAL_MECHANICS_DESIGN)
    assert plan['qualification_profile']=='h4_temporal_mechanics' and plan['qualification_batch_order']==[0,310]
    assert (plan['limits']['NN_forwards'],plan['limits']['forward_rows'],plan['limits']['optimizer_updates'])==(forwards,rows,updates)
    assert plan['limits']['loss_only_probe_rows']==(3 if role=='warm' else 0)
    assert plan['limits']['normalization_fits']==plan['limits']['target_statistics_fits']==0
    assert plan['inputs']['factory_reference']==f.mechanics_design['initial_factory_reference']
    assert plan['factory']==factory and plan['training_authorized'] is True and plan['scientific_fit_authorized'] is False
    assert plan['payload_stat'].keys()==set(x.H4_QUALIFICATION_PAYLOADS)|({'restore_checkpoint'} if role=='cold' else set())
    assert plan['inputs'].get('restore_checkpoint')==(result['checkpoints']['CURSOR001']['checkpoint'] if role=='cold' else None)
    assert 'initial_checkpoint' not in plan['inputs']


@pytest.mark.parametrize('fault',['initial_role','initial_profile','missing_design','wrong_design','scientific','wrong_model'])
def test_h4_temporal_mechanics_opt_in_never_opens_other_scopes(fault):
    plan={'kind':'cuda_qualification','role':'warm','model_function':x.H4_FACTORED_MODEL_FUNCTION,
        'qualification_profile':'h4_temporal_mechanics','inputs':{'temporal_initial_design':x.H4_TEMPORAL_INITIAL_DESIGN,
            'temporal_mechanics_design':x.H4_TEMPORAL_MECHANICS_DESIGN}}
    if fault=='initial_role':plan['role']='initial'
    if fault=='initial_profile':plan['qualification_profile']='h4_temporal_initial'
    if fault=='missing_design':del plan['inputs']['temporal_mechanics_design']
    if fault=='wrong_design':plan['inputs']['temporal_mechanics_design']=ref('/other_design.json')
    if fault=='scientific':plan['kind']='cuda_scientific'
    if fault=='wrong_model':plan['model_function']=x.H4_MODEL_FUNCTION
    with pytest.raises(ValueError,match='H4_TEMPORAL_MECHANICS_ONLY'):x._h4_temporal_mechanics_profile(plan)


def test_h4_temporal_mechanics_builder_profiles_are_exclusive_before_metadata():
    with pytest.raises(ValueError,match='H4_TEMPORAL_EXCLUSIVE_PROFILES'):
        x.build_h4_factored_qualification_plan(name='NATIVE_FULL_DIRECTION_CUDA_WARM_20261204_009',role='warm',
            source_owners={},runtime={},parent={},temporal_design=x.H4_TEMPORAL_INITIAL_DESIGN,
            temporal_mechanics_design=x.H4_TEMPORAL_MECHANICS_DESIGN)


@pytest.mark.parametrize('role,fault',[('warm',None),('cold',None),('warm','initial'),('warm','checkpoint'),
    ('warm','factory'),('warm','model'),('cold','initial'),('cold','factory'),('cold','design'),('cold','owner')])
def test_h4_temporal_mechanics_parent_requires_own_initial_and_new_warm(monkeypatch,tmp_path,role,fault):
    f=temporal_mechanics_metadata_fixture(monkeypatch,tmp_path);design=f.mechanics_design
    refs={'plan':design['initial_plan'],'result':design['initial_result']}
    owners={k:'s'*64 for k in (x.MODEL_PATH,'gx1/audit/native_future_state_training_v1.py','gx1/audit/native_future_state_oof_prefix_data_v1.py')}
    plan={'qualification_profile':'h4_temporal_initial','metadata':{'model_contract':design['model_contract']},'source_owners':owners}
    result={'factory_reference':design['initial_factory_reference'],'initial_checkpoint':design['initial_checkpoint']}
    if role=='cold':
        plan.update(kind='cuda_qualification',role='warm',model_function=x.H4_FACTORED_MODEL_FUNCTION,
            qualification_profile='h4_temporal_mechanics',qualification_parent={'plan':'own_initial_plan'},
            inputs={'own_initial_plan':design['initial_plan'],'temporal_initial_design':x.H4_TEMPORAL_INITIAL_DESIGN,
                'temporal_mechanics_design':x.H4_TEMPORAL_MECHANICS_DESIGN})
        refs={'plan':ref('/new_warm_plan.json'),'result':ref('/new_warm_result.json')}
    if fault=='initial':
        if role=='warm':refs['plan']=ref('/old_full_year_initial.json')
        else:plan['inputs']['own_initial_plan']=ref('/old_full_year_initial.json')
    if fault=='checkpoint':result['initial_checkpoint']=ref('/old_INITIAL.pt')
    if fault=='factory':result['factory_reference']=ref('/old_factory.json')
    if fault=='model':plan['metadata']['model_contract']={'old_full_year':True}
    if fault=='design':plan['inputs']['temporal_mechanics_design']=ref('/other_mechanics.json')
    monkeypatch.setattr(x,'_closed_relative_qualification_parent',lambda *a: {'plan':plan,'result':result})
    monkeypatch.setattr(x.base,'sha',lambda path:'f'*64 if fault=='owner' else 's'*64)
    if fault:
        with pytest.raises(ValueError,match='H4_TEMPORAL_'):x._h4_temporal_mechanics_parent(refs,role)
    else:assert x._h4_temporal_mechanics_parent(refs,role)['plan']==plan


def test_h4_temporal_mechanics_factory_reuses_own_initial_without_checkpoint_load(monkeypatch):
    plan={'kind':'cuda_qualification','role':'cold','model_function':x.H4_FACTORED_MODEL_FUNCTION,
        'qualification_profile':'h4_temporal_mechanics','metadata':{'model_contract':{'own_prefix':True}},
        'inputs':{'temporal_initial_design':x.H4_TEMPORAL_INITIAL_DESIGN,'temporal_mechanics_design':x.H4_TEMPORAL_MECHANICS_DESIGN,
            'restore_checkpoint':ref('/only_new_warm_cursor1.pt')}}
    calls=[]
    monkeypatch.setattr(torch,'load',lambda *a,**k:pytest.fail('factory checkpoint load'))
    monkeypatch.setattr(x,'_h4_temporal_initial_model',lambda value:calls.append(copy.deepcopy(value)) or 'fresh_factory')
    assert x._h4_temporal_mechanics_model(plan)=='fresh_factory'
    assert calls[0]['role']=='initial' and calls[0]['qualification_profile']=='h4_temporal_initial'
    assert 'temporal_mechanics_design' not in calls[0]['inputs']
    assert calls[0]['metadata']==plan['metadata'] and plan['role']=='cold'


def test_h4_temporal_mechanics_trajectory_binds_actual_96_and_14_without_old_proof():
    n=34926;active=np.arange(29774,dtype=np.int64)
    target={'issue_ns':np.arange(n,dtype=np.int64)*300_000_000_000,'source_rows':np.arange(n,dtype=np.int64)+100,
        'preference_mask':np.arange(n)<len(active)}
    plan={'kind':'cuda_qualification','role':'warm','model_function':x.H4_FACTORED_MODEL_FUNCTION,
        'qualification_profile':'h4_temporal_mechanics','metadata':{'forward_batch_rows':[1,96],'model_contract':{'own_prefix':True},
            'runtime':{'library_versions':{},'gpu':{}}},
        'inputs':{key:ref('/'+key+'.json') for key in ('normalization',*x.H4_TEMPORAL_INITIAL_REFS)}}
    plan['inputs'].update(temporal_initial_design=x.H4_TEMPORAL_INITIAL_DESIGN,temporal_mechanics_design=x.H4_TEMPORAL_MECHANICS_DESIGN)
    trajectory=x._h4_factored_qualification_trajectory(plan,['body.weight','readout.weight'],active,target,{'optimizer':{}})
    bindings=trajectory['schedule']['qualification_batch_bindings']
    assert trajectory['schedule']['batches_per_pass']==311 and trajectory['schedule']['qualification_batch_order']==[0,310]
    assert [v['rows'] for v in bindings]==[96,14]
    assert bindings[-1]['source_rows_sha256']==x.base.digest(target['source_rows'][active[-14:]])
    assert trajectory['temporal_mechanics_design']==x.H4_TEMPORAL_MECHANICS_DESIGN
    assert trajectory['fold_manifest']==plan['inputs']['fold_manifest'] and 'h4_full_axis_proof' not in trajectory


def test_h4_temporal_mechanics_shared_warm_cold_loop_preserves_full10_and_prefix_bindings(monkeypatch,tmp_path):
    from gx1.audit import native_future_state_training_v1 as train
    plan,models,stopped,target,cert,prior=h4_factored_qualification_fixture(monkeypatch,tmp_path)
    initial=tmp_path/'initial';initial.mkdir();ib=x.base.publish_json(tmp_path,'initial_plan.json',plan)
    initial_result=x.h4_factored_qualification_initial(plan,ib,initial)
    fresh=x._h4_factored_qualification_model
    decodes=dict(feature_cache_payload_loads=1,parent_target_archive_loads=1,parent_truth_fields_decoded=14,
        cached_H4_archive_loads=1,cached_H4_arrays_decoded=5)
    def temporal_fresh(p):
        result=list(fresh(p));result[1]['temporal_decode_counts']=decodes;return tuple(result)
    monkeypatch.setattr(x,'_h4_temporal_mechanics_model',temporal_fresh)
    warm=copy.deepcopy(plan);del warm['inputs']['h4_full_axis_proof']
    warm.update(kind='cuda_qualification',role='warm',qualification_profile='h4_temporal_mechanics',
        factory=x.base.read(initial_result['factory_reference']),qualification_batch_order=[0,2],qualification_parent={'plan':'parent_plan'})
    for key in x.H4_TEMPORAL_INITIAL_REFS:warm['inputs'].setdefault(key,ref('/'+key+'.json'))
    warm['inputs'].update(temporal_initial_design=x.H4_TEMPORAL_INITIAL_DESIGN,temporal_mechanics_design=x.H4_TEMPORAL_MECHANICS_DESIGN,
        factory_reference=initial_result['factory_reference'],initial_score=initial_result['initial_score'],parent_plan=ib)
    warm['limits'].update(decodes,NN_forwards=2,provider_packet_gathers=2,forward_rows=3,optimizer_constructions=1,
        optimizer_updates=2,backward_calls=2,checkpoint_writes=2,checkpoint_readbacks=2,model_restores=0,
        loss_only_autograd_grad_calls=1,loss_only_probe_rows=3)
    wb=x.base.publish_json(tmp_path,'warm_plan.json',warm);wr_root=tmp_path/'warm';wr_root.mkdir()
    wr=x.qualification_mechanics(warm,wb,wr_root)
    assert wr['counts']==warm['limits'] and [v['rows'] for v in wr['steps']]==[2,1]
    assert wr['steps'][1]['gradient_witness']['encoder_data_gradient_L2']>0
    assert wr['trajectory']['temporal_mechanics_design']==x.H4_TEMPORAL_MECHANICS_DESIGN
    assert 'h4_full_axis_proof' not in wr['trajectory']
    c1=x.base.read(wr['checkpoints']['CURSOR001']['receipt']);c2=x.base.read(wr['checkpoints']['REFERENCE_CURSOR002']['receipt'])
    cold=copy.deepcopy(warm);cold['role']='cold';cold['inputs'].update(parent_plan=wb,restore_checkpoint=c1['checkpoint'],
        restore_receipt=wr['checkpoints']['CURSOR001']['receipt'],reference_receipt=wr['checkpoints']['REFERENCE_CURSOR002']['receipt'],
        unknown_gradient_witness=wr['unknown_gradient_witness'])
    cold['limits'].update(NN_forwards=1,provider_packet_gathers=1,forward_rows=1,optimizer_updates=1,backward_calls=1,
        checkpoint_writes=1,checkpoint_readbacks=1,checkpoint_loads=1,model_restores=1,loss_only_autograd_grad_calls=0,loss_only_probe_rows=0)
    monkeypatch.setattr(x,'_h4_factored_gradient_witness',lambda *a:pytest.fail('cold repeated loss probe'))
    root=tmp_path/'cold';root.mkdir()
    result=x.qualification_mechanics(cold,ref('/cold_plan.json'),root)
    assert result['counts']==cold['limits'] and result['steps']==wr['steps'] and result['restored_full10_proof']==c1['proof']
    assert all(result['cold_replay'][k] for k in ('fresh_process','full10_bitexact','outside_bitexact'))
    saved=torch.load(result['checkpoints']['REPLAYED_CURSOR002']['checkpoint']['path'],weights_only=True)
    assert train.checkpoint_proof(saved)==c2['proof'] and stopped==[c1['parent_process']]
    wrong=copy.deepcopy(cold);wrong['inputs']['fold_manifest']=ref('/another_prefix_manifest.json')
    denied=tmp_path/'wrong_prefix';denied.mkdir()
    with pytest.raises(ValueError):x.qualification_mechanics(wrong,ref('/wrong_prefix_cold.json'),denied)
    assert x.cpu_state(models[-1])==warm['factory']['factory_state']


@pytest.mark.parametrize('role',['warm','cold'])
def test_h4_temporal_mechanics_inspect_rebuild_preserves_exact_design_and_parent(monkeypatch,tmp_path,role):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    owners={key:'b'*64 for key in (x.SELF_PATH,x.SELF_TEST,x.MODEL_PATH,'gx1/audit/native_future_state_training_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')}
    parent={key:'qualification_parent_'+key for key in (*x.ancestry.PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest')}
    inputs={value:ref('/'+value+'.json') for value in parent.values()}
    inputs.update(temporal_initial_design=x.H4_TEMPORAL_INITIAL_DESIGN,temporal_mechanics_design=x.H4_TEMPORAL_MECHANICS_DESIGN)
    name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261204_099'
    plan={'schema_version':x.SCHEMA+'_plan','kind':'cuda_qualification','model_function':x.H4_FACTORED_MODEL_FUNCTION,
        'role':role,'name':name,'output_root':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/'+name,
        'source_commit':'commit','source_owners':owners,'qualification_profile':'h4_temporal_mechanics',
        'inputs':inputs,'qualification_parent':parent,'metadata':{'runtime':{'source_commit':'commit'}}}
    binding=ref('/mechanics_plan.json')
    monkeypatch.setattr(x.base,'read',lambda _:copy.deepcopy(plan))
    monkeypatch.setattr(x.base,'git',lambda *a:'work/gx1-current' if a[0]=='branch' else '' if a[0]=='diff' else 'commit')
    monkeypatch.setattr(x.base,'sha',lambda _:'b'*64)
    monkeypatch.setattr(x,'validate_qualification_gate',lambda *a,**kw:None)
    monkeypatch.setattr(x,'relative_qualification_payload_guard',lambda _:{'denied_attempts':0})
    monkeypatch.setattr(core,'collect_future_cuda_runtime_metadata',lambda:{})
    monkeypatch.setattr(core,'future_cuda_runtime_matches',lambda *a:None)
    calls=[]
    monkeypatch.setattr(x,'build_relative_qualification_plan',lambda **kw:calls.append(kw) or copy.deepcopy(plan))
    result=x.inspect_relative_qualification(binding['path'],binding['sha256'],admitted=False,model_function=x.H4_FACTORED_MODEL_FUNCTION)
    assert result['plan_value']==plan and calls[0]['temporal_mechanics_design']==x.H4_TEMPORAL_MECHANICS_DESIGN
    assert 'temporal_design' not in calls[0] and calls[0]['parent']=={key:inputs[value] for key,value in parent.items()}


def temporal_scientific_plan_fixture():
    return {'kind': 'cuda_scientific', 'model_function': x.H4_FACTORED_MODEL_FUNCTION,
        'scientific_profile': 'h4_temporal_scientific', 'inputs': {
            'scientific_design': x.H4_TEMPORAL_SCIENTIFIC_DESIGN,
            'temporal_scientific_design': x.H4_TEMPORAL_SCIENTIFIC_DESIGN,
            'temporal_initial_design': x.H4_TEMPORAL_INITIAL_DESIGN,
            'temporal_cohort_binding': ref('/cohort.json'), 'temporal_data_binding_design': ref('/data.json')}}


@pytest.mark.parametrize('fault', ['none', 'marker_only', 'profile_only', 'initial_kind', 'initial_profile', 'model', 'design', 'missing_scientific_design'])
def test_h4_temporal_scientific_profile_is_explicit_and_does_not_open_initial(fault):
    p = temporal_scientific_plan_fixture()
    assert x._h4_temporal_scientific_profile(p)
    with pytest.raises(ValueError, match='H4_TEMPORAL_INITIAL_ONLY'):
        x._h4_temporal_initial_profile(p)
    if fault == 'none': return
    if fault == 'marker_only': del p['scientific_profile']
    if fault == 'profile_only': del p['inputs']['temporal_scientific_design']
    if fault == 'initial_kind': p.update(kind='cuda_qualification', role='initial')
    if fault == 'initial_profile': p['qualification_profile'] = 'h4_temporal_initial'
    if fault == 'model': p['model_function'] = x.H4_MODEL_FUNCTION
    if fault == 'design': p['inputs']['temporal_scientific_design'] = ref('/other.json')
    if fault == 'missing_scientific_design': del p['inputs']['scientific_design']
    with pytest.raises(ValueError, match='H4_TEMPORAL_SCI_EXPLICIT_PROFILE'):
        x._h4_temporal_scientific_profile(p)


def test_h4_temporal_scientific_factory_uses_only_canonical_initial_view(monkeypatch):
    plan = temporal_scientific_plan_fixture(); original = copy.deepcopy(plan)
    initial_inputs = {k: v for k, v in plan['inputs'].items() if k not in ('scientific_design', 'temporal_scientific_design')}
    monkeypatch.setattr(x, '_h4_temporal_initial_inputs', lambda design: {'inputs': initial_inputs})
    calls = []
    def fresh(view):
        assert x._h4_temporal_initial_profile(view)
        assert 'scientific_profile' not in view and view['inputs'] == initial_inputs
        calls.append(copy.deepcopy(view)); return 'fresh_own_initial_factory'
    monkeypatch.setattr(x, '_h4_temporal_initial_model', fresh)
    assert x._h4_temporal_scientific_model(plan) == 'fresh_own_initial_factory'
    assert len(calls) == 1 and plan == original
    plan['inputs']['temporal_cohort_binding'] = ref('/wrong.json')
    with pytest.raises(ValueError, match='H4_TEMPORAL_SCI_FACTORY_EXACT_INITIAL_INPUTS'):
        x._h4_temporal_scientific_model(plan)


def test_h4_temporal_scientific_reuses_private_mixed_bijection_without_global_rng():
    control = x._h4_temporal_scientific_control_schedule({'schedule': {'passes': 2, 'batch_rows': 96,
        'batches_per_pass': 311, 'logical_batches': 622, 'drop_last': False, 'tail_rows': 14,
        'FIT_evaluation_after_updates': [311, 622], 'FIT_evaluation_rows': 34926,
        'SCORE_evaluation_after_updates': [622], 'readout_batch_rows': 96, 'checkpoint_after_updates': [256, 512, 622]}})
    before = np.random.get_state()
    schedule = x._h4_issue_mix_schedule(control, known_rows=29774, seed=20260911, canonical_active_rows_sha256='a'*64)
    assert x._h4_issue_mix_validate_schedule(schedule, control) == schedule
    assert len(schedule['position_takes']) == 622
    for number in (0, 1):
        takes = schedule['position_takes'][number*311:(number+1)*311]
        assert len(takes[-1]) == 14 and np.array_equal(np.sort(np.concatenate(takes)), np.arange(29774))
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


@pytest.mark.parametrize('fault', ['none', 'early_control', 'wrong_provider', 'refitted_norm', 'wrong_cached_target'])
def test_h4_temporal_scientific_control_reuses_cached_context_only_after_final(monkeypatch, fault):
    from gx1.audit import native_future_state_training_v1 as train
    monkeypatch.setattr(train, 'all_tf_provider_hlc_truth_fields', lambda contract: tuple(str(i) for i in range(14)))
    plan = temporal_scientific_plan_fixture(); plan['schedule'] = {'logical_batches': 622}; n = 4
    target = {'issue_ns': np.arange(n, dtype=np.int64), 'source_rows': np.arange(n, dtype=np.int64),
        'preference_class': np.array([0, 1, 2, -1], np.int64), 'preference_mask': np.array([1, 1, 1, 0], bool),
        'preference_available_ns': np.array([1, 2, 3, -1], np.int64)}
    cert = {'own_cached_control': True}; provider = object()
    fit = {'provider': provider, 'normalization': {'own_prefix': True}, 'input_binding': {'own': True}, 'H4_fit_class_prior': {'own': True}}
    plan['inputs'].update(fold_manifest=ref('/manifest.json'), h4_control_certificate=ref('/control.json'))
    plan['metadata'] = {'SCORE_rows': n, 'SCORE_issue_ns_sha256': x.base.digest(target['issue_ns']),
        'SCORE_source_rows_sha256': x.base.digest(target['source_rows'])}
    ctx = {**fit, 'h4_targets': target, 'h4_target_certificate': cert, 'population_role': 'CONTROL', 'rows': n,
        'truth': {**{f'other{i}': None for i in range(13)}, 'issue_ns': target['issue_ns'],
            'mature': None, 'target_observation_certificate_ref': None}, 'target_contract': {'genuine': True},
        'source_rows': target['source_rows'], 'feature_archive_decodes': 0, 'target_archive_decodes': 1, 'cached_H4_target_archive_decodes': 1}
    counts = {'optimizer_updates': 622, 'feature_cache_payload_loads': 1, 'parent_target_archive_loads': 1,
        'parent_truth_fields_decoded': 14, 'cached_H4_archive_loads': 1, 'cached_H4_arrays_decoded': 5}
    if fault == 'early_control': counts['optimizer_updates'] = 621
    if fault == 'wrong_provider': ctx['provider'] = object()
    if fault == 'refitted_norm': ctx['normalization'] = {'future_fit': True}
    if fault == 'wrong_cached_target': ctx['h4_target_certificate'] = {'old_full_year': True}
    calls = []
    monkeypatch.setattr(x.data, 'load_context', lambda manifest, **kwargs: calls.append((manifest, kwargs)) or ctx)
    monkeypatch.setattr(x.base, 'read', lambda binding: cert)
    if fault != 'none':
        with pytest.raises(ValueError, match='H4_TEMPORAL_SCI_'): x._h4_temporal_scientific_score_context(plan, fit, counts)
        if fault == 'early_control': assert not calls
    else:
        got, targets = x._h4_temporal_scientific_score_context(plan, fit, counts)
        assert got is ctx and targets is target
        assert calls == [(plan['inputs']['fold_manifest'], {'population': 'score', 'shared_provider': provider})]
        assert [counts[k] for k in ('feature_cache_payload_loads','parent_target_archive_loads','parent_truth_fields_decoded',
            'cached_H4_archive_loads','cached_H4_arrays_decoded')] == [1,2,28,2,10]


@pytest.mark.parametrize('fault', ['none', 'positions', 'wrong_row', 'wrong_original_role'])
def test_h4_temporal_control_paths_authenticate_full_source_before_exact_slice(monkeypatch, fault):
    n = 70579; start = n - 35653
    issue = np.arange(n, dtype=np.int64)*300_000_000_000; rows = np.arange(n, dtype=np.int64)
    endpoint = np.broadcast_to(issue[:, None]+240*60_000_000_000, (n, 5))
    source = {key: np.zeros(0) for key in x.H4_SCI_SOURCE_KEYS}
    source.update(issue_ns=issue, source_rows=rows, endpoint_ns=endpoint)
    positions = np.arange(start, n, dtype=np.int64)
    target = {'issue_ns': issue[positions].copy(), 'source_rows': rows[positions].copy()}
    cohort = {'rows': len(positions), 'source_position_sha256': x.base.digest(positions),
        'array_headers': {key: {'sha256': x.base.digest(value)} for key, value in target.items()}}
    cert = {'rows': n, 'population_role': 'FIT', 'issue_ns_sha256': x.base.digest(issue),
        'source_rows_sha256': x.base.digest(rows), 'array_headers': {}}
    # Unused source fields have the full physical row axis, as the real archive does.
    for key in source:
        if key not in ('issue_ns', 'source_rows', 'endpoint_ns'): source[key] = np.zeros(n, bool)
    plan = {'inputs': {key: ref('/'+key+'.json') for key in ('score_source_certificate','score_source_arrays','temporal_cohort_binding')}}
    if fault == 'positions': cohort['source_position_sha256'] = 'f'*64
    if fault == 'wrong_row': target['source_rows'][0] += 1
    if fault == 'wrong_original_role': cert['population_role'] = 'SCORE'
    docs = {plan['inputs']['score_source_certificate']['path']: cert,
        plan['inputs']['temporal_cohort_binding']['path']: {'split': {'later_CONTROL': cohort}}}
    monkeypatch.setattr(x.base, 'read', lambda binding: docs[binding['path']])
    calls = []; monkeypatch.setattr(x, '_h4_scientific_views', lambda *args: calls.append(args) or source)
    counts = {'SCORE_source_npz_decodes':0, 'SCORE_source_arrays_decoded':0}
    if fault != 'none':
        with pytest.raises(ValueError, match='H4_TEMPORAL_SCI_'): x._h4_temporal_control_path_slice(plan,target,counts)
    else:
        sliced = x._h4_temporal_control_path_slice(plan,target,counts)
        assert len(calls) == 1 and len(sliced['issue_ns']) == 35653
        assert calls[0][2] == x.H4_SCI_SOURCE_KEYS and counts == {'SCORE_source_npz_decodes':1,'SCORE_source_arrays_decoded':15}


def test_h4_temporal_scientific_diagnostics_retain_unknown_negative_mfe_and_distinct_masks(monkeypatch, tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    prior = evidence._seal({'schema_version': 'gx1_H4_conservative_bound_preference_v1_FIT_class_prior',
        'class_order': ['UP', 'DOWN', 'UNRESOLVED'], 'class_counts': [2,2,2], 'probabilities': [1/3]*3,
        'rows': 6, 'known_rows': 6, 'unknown_rows': 0})
    initial = np.asarray([np.log(2.), 0.], np.float32)
    months = np.repeat(np.array([f'2021-{m:02d}' for m in range(7,13)], 'datetime64[M]'),2)
    issue = months.astype('datetime64[ns]').astype(np.int64)+np.tile(np.arange(2,dtype=np.int64),6)*300_000_000_000
    n = len(issue); known = np.tile(np.array([True,False]),6); labels = np.full(n,-1,np.int64); labels[known]=[0,1,2,0,1,2]
    target = {'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64),'preference_class':labels,'preference_mask':known}
    logits = np.column_stack((np.full(n,3.),np.where(np.arange(n)%2, -1.5, 1.5))).astype(np.float32)
    prediction = {'h4_preference_component_logits':logits,'h4_preference_prediction_valid':np.ones((n,1),bool)}
    metric = evidence.h4_factored_preference_score_sums(component_logits=logits,
        prediction_valid=prediction['h4_preference_prediction_valid'],target_class=labels,target_known=known,
        class_prior=prior,initial_component_logits_float32=initial)
    plan=temporal_scientific_plan_fixture();plan.update(output_root=str(tmp_path),path_summary_quantiles=[0.,.5,.9,1.])
    plan['metadata']={'model_contract':{'initial_component_logits_float32':initial.tolist()}}
    plan['inputs'].update(h4_fit_class_prior=x.base.publish_json(tmp_path,'prior.json',prior),initial_score=ref('/initial.json'),
        h4_control_certificate=ref('/control.json'),score_source_certificate=ref('/original_full_FIT.json'))
    x.base.publish_json(tmp_path,'CONTROL_PREDICTIONS_SCORE.json',{'metrics':metric})
    source={'path_observed':np.ones((n,5),bool),'scale_known':np.ones((n,5),bool)}
    source['scale_known'][1,3]=False;source['path_observed'][5,3]=False
    for unit in ('atr','bps'):
        mask=source['path_observed']&(source['scale_known']if unit=='atr'else True)
        for field,value in [('mfe',1.),('pre_mfe_mae_lower',.1),('pre_mfe_mae_upper',.2)]:
            source[field+'_'+unit]=np.full((n,5,2),value,np.float64)
            source[field+'_'+unit][~mask]=np.nan
        source['mfe_'+unit][0,3,0]=-.5
    monkeypatch.setattr(x,'_h4_temporal_control_path_slice',lambda *args:source)
    original_read=x.base.read
    monkeypatch.setattr(x.base,'read',lambda binding:{'interpretation_limits':['exposed development']}if binding==x.H4_TEMPORAL_SCIENTIFIC_DESIGN else original_read(binding))
    report=x._h4_temporal_scientific_diagnostics(plan,{},target,prediction,{'arrays':ref('/own_predictions.npz')},{}, {})
    assert list(report['per_UTC_month'])==[f'2021-{m:02d}'for m in range(7,13)]
    assert report['full_rows']==12 and report['known_rows']==report['unknown_rows']==6
    paths=report['paired_selected_price_paths']
    assert paths['atr']['observable_selected_rows']==10 and paths['bps']['observable_selected_rows']==11
    assert paths['atr']['target_UNKNOWN_observable_selected_rows']==4 and paths['bps']['target_UNKNOWN_observable_selected_rows']==5
    for unit in paths:
        assert paths[unit]['references']['own_chosen']['mfe']['negative_count']==1
        assert all(cells['mfe']['count']==paths[unit]['observable_selected_rows']for cells in paths[unit]['references'].values())
        assert set(paths[unit]['references'])=={'own_chosen','alwaysLONG_PRIMARY','alwaysDOWN'}
    assert report['proper']['model']==metric['model'] and report['proper']['own_FIT_prior']==metric['own_FIT_prior']
    assert 'encoded_INITIAL' in report['proper']


@pytest.mark.parametrize('role,geometry',[
    ('initial',(0,364,34926,1,34926,0)),('warm',(2,2,110,2,220,0)),
    ('cold',(0,2,110,1,110,0)),('scientific',(2,736,70579,2,70579,35653))])
def test_h4_linear_role_limits_keep_distinct_fit_view_prediction_and_CONTROL_scopes(role,geometry):
    counts=x._h4_linear_limits(role)
    assert tuple(counts[k]for k in('classifier_fits','view_batches','view_rows','prediction_calls','prediction_rows','CONTROL_rows'))==geometry
    assert counts['NN_forwards']==counts['TEST_rows']==counts['normalization_fits']==counts['target_statistics_fits']==0
    assert counts['linear_state_archive_writes']==int(role!='cold')
    assert counts['linear_state_archive_readbacks']==2*int(role!='cold')
    assert counts['linear_state_archive_loads']==int(role=='cold')
    assert counts['frozen_prediction_packet_loads']==2*int(role=='scientific')
    assert counts['SCORE_source_npz_decodes']==int(role=='scientific')


@pytest.mark.parametrize('operation',['constructor','fit','decision','zero_state','pure_fit','pure_predict','np_load','torch_model'])
def test_h4_linear_metadata_context_forbids_classifier_numerics_and_payloads(operation):
    from sklearn.linear_model import LogisticRegression
    pure=x._h4_linear_owner()
    with x.h4_linear_metadata_only(),pytest.raises(RuntimeError,match='METADATA_'):
        if operation=='constructor':LogisticRegression()
        elif operation=='fit':LogisticRegression.fit(None,None,None)
        elif operation=='decision':LogisticRegression.decision_function(None,None)
        elif operation=='zero_state':pure.h4_linear_zero_state(None)
        elif operation=='pure_fit':pure.fit_h4_linear_reference(None,None,None,contract=None)
        elif operation=='pure_predict':pure.predict_h4_linear_reference(None,None,contract=None)
        elif operation=='np_load':np.load('/forbidden.npz')
        else:torch.nn.Linear(1,1)


@pytest.mark.parametrize('role,admitted',[('initial',False),('initial',True),('warm',False),('warm',True),
    ('cold',True),('scientific',True)])
def test_h4_linear_gate_has_exact_training_roles_and_physical_SOURCE(monkeypatch,role,admitted):
    plan,binding,policy=gate(monkeypatch,admitted)
    plan['role']=role
    training=admitted and role in('warm','scientific')
    for key in('training_enabled','native_training_enabled'):policy[key]=training
    policy['probe']['training_authorized']=training
    x._h4_linear_gate(policy,plan,binding,admitted)
    policy['full_epoch_training_allowed']=True
    with pytest.raises(ValueError,match='H4_LINEAR_GLOBAL_FLAGS'):x._h4_linear_gate(policy,plan,binding,admitted)


@pytest.mark.parametrize('fault',['wrong_plan','remaining','claimed','extra_scope','backup_unverified'])
def test_h4_linear_gate_rejects_scope_or_backup_drift(monkeypatch,fault):
    plan,binding,policy=gate(monkeypatch,True);plan['role']='initial';g=policy['probe']
    if fault=='wrong_plan':g['plan']=ref('/wrong.json')
    elif fault=='remaining':g['remaining_invocations']=2
    elif fault=='claimed':g['claimed_invocations']=1
    elif fault=='extra_scope':g['training_authorized']=True
    else:g['SOURCE_backup_verified']=False
    with pytest.raises(ValueError,match='H4_LINEAR_'):x._h4_linear_gate(policy,plan,binding,True)


def test_h4_linear_view_converts_qualified_CPU_tensor_packets_and_retains_actual_tail(monkeypatch):
    from gx1.models import native_m5_price_path_research_v1 as views
    observed=[];normalization={'own_prefix':True};context={'normalization':normalization}
    def packet(ctx,take):
        assert ctx is context;observed.append(take.copy())
        return {'features':{'genuine':torch.from_numpy(take[:,None].astype(np.float32))}}
    def take(raw,*,input_normalization):
        assert input_normalization is normalization and raw['genuine'].dtype==np.float32
        a=raw['genuine'];return {'flat_f32':np.concatenate((a,a+1),axis=1),
            'contract_sha256':'v','normalization_sha256':'n'}
    monkeypatch.setattr(x.data,'packet',packet);monkeypatch.setattr(views,'take',take)
    plan={'metadata':{'feature_width':2,'view_contract_sha256':'v','input_normalization_sha256':'n'}}
    counts={'view_batches':0,'view_rows':0};rows=np.arange(97,dtype=np.int64)
    matrix=x._h4_linear_matrix(plan,context,rows,counts)
    assert matrix.dtype==np.float64 and np.array_equal(matrix[:,0],rows) and [len(a)for a in observed]==[96,1]
    assert counts=={'view_batches':2,'view_rows':97}


def _linear_score_fixture(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    prior=evidence._seal({'schema_version':evidence._H4_PREFERENCE_SCHEMA+'_FIT_class_prior',
        'class_order':['UP','DOWN','UNRESOLVED'],'class_counts':[1,1,3],
        'probabilities':[.2,.2,.6],'rows':5,'known_rows':5,'unknown_rows':0})
    encoded=np.asarray([np.log(2/3),0.],np.float32)
    design={'native_reference':{'model_contract':{'initial_component_logits_float32':encoded.tolist()}}}
    plan={'inputs':{'linear_design':ref('/design.json'),'h4_fit_class_prior':ref('/prior.json')}}
    original=x.base.read
    monkeypatch.setattr(x.base,'read',lambda b:design if b['path']=='/design.json' else prior if b['path']=='/prior.json' else original(b))
    target={'issue_ns':np.arange(5,dtype=np.int64),'preference_class':np.array([0,1,2,2,2],np.int64),'preference_mask':np.ones(5,bool)}
    prediction={'h4_preference_component_logits':np.zeros((5,2),np.float32),'h4_preference_prediction_valid':np.ones((5,1),bool)}
    return plan,target,prediction,prior,encoded


def test_h4_linear_zero_INITIAL_is_scored_separately_from_prior_biased_encoded_INITIAL(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    plan,target,prediction,prior,encoded=_linear_score_fixture(monkeypatch)
    metric=x._h4_linear_proper(plan,target,prediction)
    assert metric['proper']['model']==metric['own_zero_INITIAL']['joint']
    assert metric['model_minus_own_zero_INITIAL']['joint']['NLL']==0.
    assert metric['proper']['model']['NLL']!=metric['proper']['encoded_INITIAL']['NLL']
    for original in(metric['proper'],metric['own_zero_INITIAL']['proper']):
        assert original['contract_sha256']==evidence._sha({k:v for k,v in original.items()if k!='contract_sha256'})
    assert metric['proper']['own_FIT_prior']==metric['own_zero_INITIAL']['proper']['own_FIT_prior']
    with pytest.raises(ValueError,match='H4_FACTORED_SCORE_ANALYTIC_INITIAL'):
        evidence.h4_factored_preference_score_sums(component_logits=prediction['h4_preference_component_logits'],
            prediction_valid=prediction['h4_preference_prediction_valid'],target_class=target['preference_class'],
            target_known=target['preference_mask'],class_prior=prior,initial_component_logits_float32=np.zeros(2,np.float32))


@pytest.mark.parametrize('disjoint',[False,True])
def test_h4_linear_paths_use_BOTH_directional_intersection_distinct_masks_and_no_UNRES_side_imputation(disjoint):
    n=4;target={'issue_ns':np.arange(n,dtype=np.int64),'preference_mask':np.array([True,True,False,True])}
    # Positive event logit chooses a side; negative event logit chooses UNRES.
    linear=np.asarray([[4,3],[4,-3],[-8,1],[-8,-1]],np.float32)
    native=np.asarray([[-8,1],[-8,-1],[4,3],[4,-3]],np.float32) if disjoint else np.asarray([[4,-3],[-8,1],[4,3],[-8,1]],np.float32)
    def packet(z):return {'h4_preference_component_logits':z,'h4_preference_prediction_valid':np.ones((n,1),bool)}
    source={'path_observed':np.ones((n,5),bool),'scale_known':np.ones((n,5),bool)}
    source['scale_known'][1,3]=False
    for unit in('atr','bps'):
        for field in('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper'):
            source[field+'_'+unit]=np.full((n,5,2),.2 if field=='mfe' else .1,np.float64)
    source['mfe_atr'][0,3,0]=-.1
    report=x._h4_linear_path_report({'path_summary_quantiles':[0.,.5,1.]},source,target,packet(linear),packet(native))
    both=report['path_comparison']['atr']['both_directional'];own=report['path_comparison']['atr']['all_linear']
    assert report['no_UNRES_side_imputed'] and report['both_directional_rows']==(0 if disjoint else 1)
    assert own['forecast_selected_rows']==2 and own['observable_rows']==1
    assert report['path_comparison']['bps']['all_linear']['observable_rows']==2
    assert own['references']['linear_chosen']['mfe']['negative_count']==1
    for values in both['references'].values():
        assert values['mfe']['count']==(0 if disjoint else 1)
        if disjoint:assert values['mfe']['mean'] is None and all(q['value'] is None for q in values['mfe']['quantiles'])


def test_h4_linear_scientific_failed_FIT_never_loads_CONTROL_or_frozen_predictions(monkeypatch,tmp_path):
    counts={k:0 for k in x._h4_linear_limits('scientific')};calls=[]
    target={'issue_ns':np.arange(3,dtype=np.int64),'source_rows':np.arange(3,dtype=np.int64),
        'preference_class':np.array([0,1,2],np.int64),'preference_mask':np.ones(3,bool)}
    def context(plan,population,counters,shared_provider=None):
        calls.append(population);return {'rows':3},target,np.arange(3,dtype=np.int64)
    monkeypatch.setattr(x,'_h4_linear_context',context)
    monkeypatch.setattr(x,'_h4_linear_matrix',lambda *a:np.zeros((3,2),np.float64))
    monkeypatch.setattr(x,'_h4_linear_process',lambda:{'pid':1})
    def failed(*a,**k):raise ValueError('deliberate FIT convergence failure')
    monkeypatch.setattr(x._h4_linear_owner(),'fit_h4_linear_reference',failed)
    plan={'role':'scientific','metadata':{'linear_contract':{}},'limits':counts,'model_function':'linear_h4_factored_preference'}
    with pytest.raises(ValueError,match='deliberate FIT'):x._h4_linear_execute(plan,tmp_path)
    assert calls==['fit'] and list(tmp_path.iterdir())==[]


@pytest.mark.parametrize('role',['initial','warm','scientific'])
def test_h4_linear_state_publication_counts_both_actual_disk_readbacks(role,tmp_path):
    pure=x._h4_linear_owner()
    contract=pure.h4_linear_contract(feature_width=2,view_contract_sha256='a'*64,normalization_contract_sha256='b'*64,
        input_binding_contract_sha256='c'*64,task_contract_sha256='d'*64,fit_prior_contract_sha256='e'*64,design_ref=x.H4_LINEAR_DESIGN)
    state=pure.h4_linear_zero_state(contract);counts=dict.fromkeys(x._h4_linear_limits(role),0)
    metadata,saved,restored=x._h4_linear_state_publish(tmp_path,state,contract,counts)
    assert counts['linear_state_archive_writes']==x._h4_linear_limits(role)['linear_state_archive_writes']==1
    assert counts['linear_state_archive_readbacks']==x._h4_linear_limits(role)['linear_state_archive_readbacks']==2
    assert all(np.array_equal(restored[k],state[k])for k in x.H4_LINEAR_NUMERIC)
    assert x.base.read(metadata)['arrays']==saved['arrays'] and set(saved['array_headers'])==set(x.H4_LINEAR_NUMERIC)


@pytest.mark.parametrize('class_counts',[[0,55,55],[55,0,55],[55,55,0],[1.,1,108],None])
def test_h4_linear_WARM_builder_rejects_missing_genuine_110_both_component_support(monkeypatch,class_counts):
    paths={x.SELF_PATH,x.SELF_TEST,'gx1/contracts/entry_direction_probability_reference_v1.py',
        'tests/test_entry_direction_probability_reference_v1.py',x.MODEL_PATH,'gx1/models/native_m5_price_path_research_v1.py',
        'gx1/audit/native_future_state_oof_prefix_data_v1.py','gx1/audit/native_ta_feature_evidence_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh'}
    owners={k:'a'*64 for k in paths};contract={'own':True}
    monkeypatch.setattr(x.base,'sha',lambda path:'a'*64)
    monkeypatch.setattr(x,'_h4_linear_inputs',lambda _:({},None,{}, {'linear_contract':contract},None))
    result={'qualification_support':{'rows':110,'known_rows':110,'unknown_rows':0,'class_counts':class_counts}}
    monkeypatch.setattr(x,'_h4_linear_parent',lambda *a:({'metadata':{'linear_contract':contract},'source_owners':owners},result))
    with pytest.raises(ValueError,match='H4_LINEAR_WARM_OWN_BOTH_CLASS_SUPPORT'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_WARM_20261204_001',role='warm',source_owners=owners,parent={})


def test_h4_linear_source_bridge_preserves_all_old_worker_bytes_and_dispatch():
    proof=x.h4_linear_source_bridge()
    assert proof['before_commit']=='30cc97088'
    assert proof['all_old_CPU_CUDA_functions_and_dispatch_preserved'] is proof['only_explicit_linear_opt_in_added'] is True


@pytest.mark.parametrize('fault',['new_profile','old_function','dispatch'])
def test_h4_linear_source_bridge_rejects_changed_scope_or_old_numerics(monkeypatch,fault):
    original=Path.read_text
    def changed(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        if path==x.base.REPO/x.SELF_PATH:
            if fault=='new_profile':return value.replace("matrix = np.empty((len(take),plan['metadata']['feature_width']),np.float64)","matrix = np.empty((len(take),plan['metadata']['feature_width']),np.float32)",1)
            if fault=='old_function':return value.replace("        raise ValueError('FULL_DIRECTION_STUDY_' + reason)","        raise RuntimeError('FULL_DIRECTION_STUDY_' + reason)",1)
            return value.replace("if __name__ == '__main__':\n    _dispatch_h4_linear_main()","if __name__ == '__main__':\n    _dispatch_scientific_main()",1)
        return value
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(ValueError,match='H4_LINEAR_(SOURCE|INITIAL_REUSE|FIT_WARNING|BUDGET002)_'):x.h4_linear_source_bridge()


def _h4_linear_initial_reuse_fixture(monkeypatch):
    publisher='gx1/contracts/immutable_event_authority_v1.py';publisher_test='tests/test_immutable_event_authority_v1.py'
    old={x.SELF_PATH:'a'*64,x.SELF_TEST:'b'*64,publisher:'c'*64,
        **{'unchanged_'+str(i)+'.py':'d'*64 for i in range(230)}}
    new={**old,x.SELF_PATH:'e'*64,x.SELF_TEST:'f'*64,publisher:'1'*64,publisher_test:'2'*64}
    root=Path(x.H4_LINEAR_DESIGN['path']).parent
    refs={'plan':{'path':str(root/'H4_LINEAR_CONTROL_INITIAL_20261204_001_PLAN.json'),
        'sha256':'631b0fc6596a674d076c64e63ff25d1bc2467a81d88a61f004f777f05da0c03d'},
        'result':{'path':str(root/'H4_LINEAR_CONTROL_INITIAL_20261204_001'/'RESULT.json'),
        'sha256':'f01a58c154cb98ee5298c84674a0d3d0e802fabfb1c871862405b7fb706fe3ec'}}
    inputs={'normalization':ref('/same_earlier_normalization.json'),'linear_design':dict(x.H4_LINEAR_DESIGN)}
    metadata={'linear_contract':{'same':True},'FIT_rows':34926}
    plan={'profile':'h4_linear_cpu','role':'initial','source_owners':old,'metadata':metadata,
        'recipe':x._h4_linear_owner().fixed_direction_probability_config(),'inputs':copy.deepcopy(inputs)}
    bridge={'initial_reference_worker_sha256':old[x.SELF_PATH],'current_worker_sha256':new[x.SELF_PATH]}
    binding=ref(root/'H4_LINEAR_PUBLISHER_INITIAL_REUSE_001.json')
    proof={'schema_version':'gx1_H4_linear_publisher_initial_reuse_v1','status':'PASS_EXACT_INITIAL_REUSE_IO_ONLY',
        'initial_plan':copy.deepcopy(refs['plan']),'initial_result':copy.deepcopy(refs['result']),
        'old_source_owners':copy.deepcopy(old),'new_source_owners':copy.deepcopy(new),'worker_io_bridge':copy.deepcopy(bridge),
        'old_publisher':{'path':str(x.base.REPO/publisher),'sha256':old[publisher],'source_commit':'2e51e03f9'},
        'new_publisher':{'path':str(x.base.REPO/publisher),'sha256':new[publisher]},
        'linear_contract':metadata['linear_contract'],'numerical_inputs':copy.deepcopy(inputs)}
    policy={'current_work':{x.WORK_KEY:{'next_H4_linear_control':{'initial_reuse_bridge':binding}}}}
    original=Path.read_text
    monkeypatch.setattr(Path,'read_text',lambda path,*a,**k:json.dumps(policy) if path==x.base.POLICY else original(path,*a,**k))
    monkeypatch.setattr(x.base,'read',lambda b:proof)
    monkeypatch.setattr(x.base,'ref',lambda path:dict(proof['new_publisher']))
    monkeypatch.setattr(x,'h4_linear_source_bridge',lambda:dict(bridge))
    return refs,plan,new,metadata,inputs,proof,policy,binding


@pytest.mark.parametrize('child_role',['warm','scientific'])
def test_h4_linear_exact_initial_reuse_accepts_only_qualified_publisher_IO_delta(monkeypatch,child_role):
    refs,plan,new,metadata,inputs,proof,policy,binding=_h4_linear_initial_reuse_fixture(monkeypatch)
    before=copy.deepcopy((refs,plan,new,metadata,inputs,proof,policy))
    result=x._h4_linear_initial_source_reuse(refs,plan,new,metadata,inputs,parent_role='initial',child_role=child_role)
    assert result==binding and (refs,plan,new,metadata,inputs,proof,policy)==before


@pytest.mark.parametrize('fault',['warm_parent','cold_parent','initial_child','cold_child','different_plan','different_result',
    'failed_warm_reference','wrong_profile','missing_policy','wrong_proof_path','extra_owner_change','added_owner',
    'removed_owner','wrong_old_map','wrong_new_map','wrong_old_publisher','wrong_new_publisher','wrong_bridge',
    'wrong_status','changed_contract','changed_input','changed_recipe','wrong_numerical_inputs'])
def test_h4_linear_initial_reuse_rejects_any_widened_parent_source_or_numerical_scope(monkeypatch,fault):
    refs,plan,new,metadata,inputs,proof,policy,binding=_h4_linear_initial_reuse_fixture(monkeypatch)
    parent_role='initial';child_role='warm'
    if fault=='warm_parent':parent_role='warm'
    elif fault=='cold_parent':parent_role='cold'
    elif fault=='initial_child':child_role='initial'
    elif fault=='cold_child':child_role='cold'
    elif fault=='different_plan':refs['plan']['sha256']='0'*64
    elif fault=='different_result':refs['result']['sha256']='0'*64
    elif fault=='failed_warm_reference':refs['plan']['path']=refs['plan']['path'].replace('INITIAL','WARM')
    elif fault=='wrong_profile':plan['profile']='another_profile'
    elif fault=='missing_policy':policy['current_work'][x.WORK_KEY]['next_H4_linear_control'].pop('initial_reuse_bridge')
    elif fault=='wrong_proof_path':binding['path']+='.other'
    elif fault=='extra_owner_change':new['unchanged_0.py']='3'*64
    elif fault=='added_owner':new['another.py']='3'*64
    elif fault=='removed_owner':new.pop('unchanged_0.py')
    elif fault=='wrong_old_map':proof['old_source_owners'][x.SELF_PATH]='3'*64
    elif fault=='wrong_new_map':proof['new_source_owners'][x.SELF_PATH]='3'*64
    elif fault=='wrong_old_publisher':proof['old_publisher']['sha256']='3'*64
    elif fault=='wrong_new_publisher':proof['new_publisher']['sha256']='3'*64
    elif fault=='wrong_bridge':proof['worker_io_bridge']['current_worker_sha256']='3'*64
    elif fault=='wrong_status':proof['status']='UNQUALIFIED'
    elif fault=='changed_contract':metadata['linear_contract']={'changed':True}
    elif fault=='changed_input':inputs['normalization']=ref('/later_normalization.json')
    elif fault=='changed_recipe':plan['recipe']={**plan['recipe'],'C':2.}
    else:proof['numerical_inputs']['normalization']=ref('/different.json')
    with pytest.raises(ValueError,match='H4_LINEAR_INITIAL_REUSE_'):
        x._h4_linear_initial_source_reuse(refs,plan,new,metadata,inputs,parent_role=parent_role,child_role=child_role)


@pytest.mark.parametrize('fault',['reuse_block','reuse_callsite'])
def test_h4_linear_initial_reuse_bridge_rejects_undeclared_new_admission_changes(monkeypatch,fault):
    original=Path.read_text
    def changed(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        if path==x.base.REPO/x.SELF_PATH:
            if fault=='reuse_block':return value.replace("parent_role == 'initial' and child_role in ('warm','scientific')", "parent_role in ('initial','warm') and child_role in ('warm','scientific')",1)
            return value.replace('parent_role=label,child_role=role)','parent_role=label,child_role="warm")',1)
        return value
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(ValueError,match='H4_LINEAR_(INITIAL_REUSE|FIT_WARNING|BUDGET002)_'):x.h4_linear_source_bridge()


def test_h4_linear_fit_diagnostic_has_only_full_FIT_fit_prediction_and_state_counts():
    counts=x._h4_linear_limits('fit_diagnostic')
    assert counts['classifier_fits']==2 and counts['view_batches']==364 and counts['view_rows']==34926
    assert counts['prediction_calls']==1 and counts['prediction_rows']==34926
    assert counts['linear_state_archive_writes']==1 and counts['linear_state_archive_readbacks']==2
    assert all(counts[k]==0 for k in('CONTROL_rows','NN_forwards','TEST_rows','normalization_fits','target_statistics_fits',
        'frozen_prediction_packet_loads','frozen_prediction_arrays_decoded','SCORE_source_npz_decodes','SCORE_source_arrays_decoded'))


@pytest.mark.parametrize('admitted',[False,True])
def test_h4_linear_fit_diagnostic_gate_has_only_exact_bounded_training_authority(monkeypatch,admitted):
    plan,binding,policy=gate(monkeypatch,admitted);plan['role']='fit_diagnostic'
    for k in('training_enabled','native_training_enabled'):policy[k]=admitted
    policy['probe']['training_authorized']=admitted
    x._h4_linear_gate(policy,plan,binding,admitted)
    policy['full_val_allowed']=True
    with pytest.raises(ValueError,match='H4_LINEAR_GLOBAL_FLAGS'):x._h4_linear_gate(policy,plan,binding,admitted)


def _h4_warning_reuse_fixture(monkeypatch):
    publisher='gx1/contracts/immutable_event_authority_v1.py';publisher_test='tests/test_immutable_event_authority_v1.py'
    pure='gx1/contracts/entry_direction_probability_reference_v1.py';pure_test='tests/test_entry_direction_probability_reference_v1.py'
    first={x.SELF_PATH:'1'*64,x.SELF_TEST:'2'*64,publisher:'3'*64,pure:'4'*64,pure_test:'5'*64,
        **{'stable_'+str(i)+'.py':'6'*64 for i in range(228)}}
    before={**first,x.SELF_PATH:'7'*64,x.SELF_TEST:'8'*64,publisher:'9'*64,publisher_test:'a'*64}
    current={**before,x.SELF_PATH:'b'*64,x.SELF_TEST:'c'*64,pure:'d'*64,pure_test:'e'*64}
    root=Path(x.H4_LINEAR_DESIGN['path']).parent
    parents={role:{'plan':{'path':str(root/(name+'_PLAN.json')),'sha256':plan},
        'result':{'path':str(root/name/'RESULT.json'),'sha256':result},
        **{k:ref('/'+role+'_'+k+'.json')for k in('claim','terminal','SOURCE_receipt','SOURCE_manifest','FINAL_receipt','FINAL_manifest')}}
        for role,(name,plan,result)in x._H4_LINEAR_WARNING_PASSED.items()}
    metadata={'linear_contract':{'same':True},'FIT_rows':34926}
    inputs={'linear_design':dict(x.H4_LINEAR_DESIGN),'normalization':ref('/own_prefix_norm.json')}
    plans={role:{'profile':'h4_linear_cpu','role':role,'source_owners':copy.deepcopy(first if role=='initial'else before),
        'metadata':copy.deepcopy(metadata),'recipe':x._h4_linear_owner().fixed_direction_probability_config(),
        'inputs':copy.deepcopy(inputs)}for role in parents}
    worker={'current_worker_sha256':current[x.SELF_PATH]}
    pure_bridge={'old_source_sha256':before[pure],'new_source_sha256':current[pure]}
    spec={'observed_failure_plan':ref('/original_failed_SCI001.json'),'observed_failure_terminal':ref('/original_failed_terminal.json'),
        'warning_diagnostic_fix':ref('/warning_fix.json')}
    pubref=ref(root/'H4_LINEAR_PUBLISHER_INITIAL_REUSE_001.json');binding=ref(root/'H4_LINEAR_FIT_WARNING_REUSE_001.json')
    proof={'schema_version':'gx1_H4_linear_fit_warning_reuse_v1','status':'PASS_EXACT_QUALIFICATION_REUSE_WARNING_BRANCH_ONLY',
        'diagnostic_design':dict(x.H4_LINEAR_FIT_WARNING_DESIGN),'original_failure_plan':spec['observed_failure_plan'],
        'original_failure_terminal':spec['observed_failure_terminal'],'warning_diagnostic_fix':spec['warning_diagnostic_fix'],
        'publisher_initial_reuse':pubref,'parents':copy.deepcopy(parents),
        'parent_source_owners':{role:copy.deepcopy(p['source_owners'])for role,p in plans.items()},
        'source_owners':copy.deepcopy(current),'linear_contract':copy.deepcopy(metadata['linear_contract']),
        'numerical_inputs':copy.deepcopy(inputs),'worker_io_bridge':copy.deepcopy(worker),'pure_warning_bridge':copy.deepcopy(pure_bridge)}
    policy={'current_work':{x.WORK_KEY:{'next_H4_linear_control':{'initial_reuse_bridge':pubref,
        'fit_warning_diagnostic':{'design':dict(x.H4_LINEAR_FIT_WARNING_DESIGN),'reuse_bridge':binding}}}}}
    publisher_proof={'old_source_owners':first,'new_source_owners':before}
    def read(b):
        if b['path']==binding['path']:return proof
        if b['path']==pubref['path']:return publisher_proof
        for role,refs in parents.items():
            if b['path']==refs['plan']['path']:return plans[role]
        raise AssertionError('unbound synthetic metadata '+b['path'])
    original=Path.read_text
    monkeypatch.setattr(Path,'read_text',lambda path,*a,**k:json.dumps(policy)if path==x.base.POLICY else original(path,*a,**k))
    monkeypatch.setattr(x.base,'read',read);monkeypatch.setattr(x,'_h4_linear_fit_warning_design',lambda b:spec)
    monkeypatch.setattr(x,'h4_linear_source_bridge',lambda:worker)
    monkeypatch.setattr(x,'_h4_linear_warning_source_bridge',lambda:pure_bridge)
    return parents,plans,current,metadata,inputs,proof,policy,binding,publisher_proof


@pytest.mark.parametrize('parent_role',['initial','warm','cold'])
@pytest.mark.parametrize('child_role',['fit_diagnostic','scientific'])
def test_h4_warning_reuse_accepts_only_exact_passed_three_parent_maps(monkeypatch,parent_role,child_role):
    parents,plans,source,metadata,inputs,proof,policy,binding,_=_h4_warning_reuse_fixture(monkeypatch)
    before=copy.deepcopy((parents,plans,source,metadata,inputs,proof,policy))
    assert x._h4_linear_diagnostic_parent_reuse(parents[parent_role],plans[parent_role],source,metadata,inputs,
        parent_role=parent_role,child_role=child_role,diagnostic_design=x.H4_LINEAR_FIT_WARNING_DESIGN)==binding
    assert (parents,plans,source,metadata,inputs,proof,policy)==before


@pytest.mark.parametrize('fault',['failed_warm','failed_scientific','different_result','initial_child','cold_child',
    'extra_source_change','added_owner','removed_owner','wrong_source_map','wrong_parent_map','wrong_parent_refs',
    'wrong_pure_branch','wrong_worker','wrong_design','wrong_original_failure','wrong_fix','wrong_publisher_lineage',
    'different_contract','different_recipe','different_inputs','wrong_status','missing_policy'])
def test_h4_warning_reuse_denies_failed_or_changed_parent_source_and_numerics(monkeypatch,fault):
    parents,plans,source,metadata,inputs,proof,policy,binding,pub=_h4_warning_reuse_fixture(monkeypatch)
    role='warm';child='fit_diagnostic';refs=copy.deepcopy(parents[role]);plan=plans[role]
    if fault=='failed_warm':refs['plan']['path']=refs['plan']['path'].replace('20261204_002','20261204_001')
    elif fault=='failed_scientific':role='scientific'
    elif fault=='different_result':refs['result']['sha256']='0'*64
    elif fault=='initial_child':child='initial'
    elif fault=='cold_child':child='cold'
    elif fault=='extra_source_change':source['stable_0.py']='0'*64
    elif fault=='added_owner':source['extra.py']='0'*64
    elif fault=='removed_owner':source.pop('stable_0.py')
    elif fault=='wrong_source_map':proof['source_owners'][x.SELF_PATH]='0'*64
    elif fault=='wrong_parent_map':proof['parent_source_owners']['warm'][x.SELF_PATH]='0'*64
    elif fault=='wrong_parent_refs':proof['parents']['cold']['result']['sha256']='0'*64
    elif fault=='wrong_pure_branch':proof['pure_warning_bridge']={'changed':True}
    elif fault=='wrong_worker':proof['worker_io_bridge']={'changed':True}
    elif fault=='wrong_design':proof['diagnostic_design']=ref('/another_design.json')
    elif fault=='wrong_original_failure':proof['original_failure_terminal']=ref('/another_failure.json')
    elif fault=='wrong_fix':proof['warning_diagnostic_fix']=ref('/another_fix.json')
    elif fault=='wrong_publisher_lineage':pub['new_source_owners']={}
    elif fault=='different_contract':metadata['linear_contract']={'changed':True}
    elif fault=='different_recipe':plan['recipe']={**plan['recipe'],'max_iter':501}
    elif fault=='different_inputs':inputs['normalization']=ref('/later_norm.json')
    elif fault=='wrong_status':proof['status']='NOT_QUALIFIED'
    else:policy['current_work'][x.WORK_KEY]['next_H4_linear_control']['fit_warning_diagnostic'].pop('reuse_bridge')
    with pytest.raises(ValueError,match='H4_LINEAR_DIAGNOSTIC_REUSE_'):
        x._h4_linear_diagnostic_parent_reuse(refs,plan,source,metadata,inputs,parent_role=role,child_role=child,
            diagnostic_design=x.H4_LINEAR_FIT_WARNING_DESIGN)


def test_h4_fit_diagnostic_warning_failure_never_loads_CONTROL_or_frozen_state(monkeypatch,tmp_path):
    target={'issue_ns':np.arange(3,dtype=np.int64),'source_rows':np.arange(3,dtype=np.int64),
        'preference_class':np.arange(3,dtype=np.int64),'preference_mask':np.ones(3,bool)}
    calls=[]
    def context(plan,population,counts,shared_provider=None):
        calls.append(population);return {'rows':3},target,np.arange(3,dtype=np.int64)
    monkeypatch.setattr(x,'_h4_linear_context',context);monkeypatch.setattr(x,'_h4_linear_matrix',lambda *a:np.zeros((3,2),np.float64))
    monkeypatch.setattr(x,'_h4_linear_process',lambda:{'pid':1})
    def fail(*a,**k):raise ValueError('H4_LINEAR_FIT_WARNING: synthetic observed warning')
    monkeypatch.setattr(x._h4_linear_owner(),'fit_h4_linear_reference',fail)
    plan={'role':'fit_diagnostic','metadata':{'linear_contract':{}},'limits':x._h4_linear_limits('fit_diagnostic'),
        'model_function':'linear_h4_factored_preference'}
    with pytest.raises(ValueError,match='synthetic observed warning'):x._h4_linear_execute(plan,tmp_path)
    assert calls==['fit'] and list(tmp_path.iterdir())==[]


def test_h4_warning_source_bridge_reverses_only_failure_branch_and_rejects_successful_path_edit(monkeypatch):
    proof=x._h4_linear_warning_source_bridge()
    assert proof['whole_pure_source_exact_after_reverse'] is proof['successful_fit_numerics_and_config_unchanged'] is True
    original=Path.read_text;path=Path(proof['path'])
    def changed(p,*a,**k):
        value=original(p,*a,**k)
        return value.replace('        model.fit(rows, labels)','        model.fit(rows, labels + 1)',1)if p==path else value
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(ValueError,match='H4_LINEAR_WARNING_PURE_'):x._h4_linear_warning_source_bridge()


def _h4_warning_builder_guard_fixture(monkeypatch):
    paths={x.SELF_PATH,x.SELF_TEST,'gx1/contracts/entry_direction_probability_reference_v1.py',
        'tests/test_entry_direction_probability_reference_v1.py',x.MODEL_PATH,'gx1/models/native_m5_price_path_research_v1.py',
        'gx1/audit/native_future_state_oof_prefix_data_v1.py','gx1/audit/native_ta_feature_evidence_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh'}
    monkeypatch.setattr(x.base,'sha',lambda p:'a'*64)
    monkeypatch.setattr(x,'_h4_linear_inputs',lambda *a:({},None,{}, {},None))
    return {p:'a'*64 for p in paths}


@pytest.mark.parametrize('role',['fit_diagnostic','scientific'])
def test_h4_warning_new_fit_or_SCI_cannot_omit_diagnostic_design(monkeypatch,role):
    source=_h4_warning_builder_guard_fixture(monkeypatch)
    with pytest.raises(ValueError,match='H4_LINEAR_FIT_DIAGNOSTIC_REQUIRED'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_'+role.upper()+'_20261204_002',role=role,source_owners=source,
            parent={k:{}for k in('initial','warm','cold')})


def test_h4_warning_SCI_cannot_use_only_three_old_qualifiers_without_COMPLETE_fit_diagnostic(monkeypatch):
    source=_h4_warning_builder_guard_fixture(monkeypatch)
    spec={k:ref('/'+k+'.json')for k in('warning_diagnostic_fix','observed_failure_plan','observed_failure_terminal','failure_review')}
    monkeypatch.setattr(x,'_h4_linear_fit_warning_design',lambda *a:spec)
    def forbidden(*a,**k):raise AssertionError('No parent may be read before exact fourth role is bound')
    monkeypatch.setattr(x,'_h4_linear_parent',forbidden)
    with pytest.raises(ValueError,match='H4_LINEAR_PARENT_ROLES'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_SCIENTIFIC_20261204_002',role='scientific',source_owners=source,
            parent={k:{}for k in('initial','warm','cold')},diagnostic_design=x.H4_LINEAR_FIT_WARNING_DESIGN)


@pytest.mark.parametrize('role,labels',[
    ('initial',()),('warm',('initial',)),('cold',('warm',)),
    ('fit_diagnostic',('initial','warm','cold')),('scientific',('initial','warm','cold','fit_diagnostic'))])
def test_h4_linear_actual_inspector_preserves_full_diagnostic_parent_map_on_canonical_rebuild(monkeypatch,tmp_path,role,labels):
    name='H4_LINEAR_CONTROL_'+role.upper()+'_20261204_999'
    path=Path(x.H4_LINEAR_DESIGN['path']).parent/(name+'_PLAN.json');binding=ref(path)
    keys=('plan','claim','result','terminal','SOURCE_receipt','SOURCE_manifest','FINAL_receipt','FINAL_manifest')
    parents={label:{k:'parent_'+label+'_'+k for k in keys}for label in labels}
    inputs={'linear_design':dict(x.H4_LINEAR_DESIGN)}
    for label,mapping in parents.items():
        inputs.update({input_key:ref('/'+label+'_'+kind+'.json')for kind,input_key in mapping.items()})
    if role in('fit_diagnostic','scientific'):inputs['fit_warning_diagnostic_design']=dict(x.H4_LINEAR_FIT_WARNING_DESIGN)
    plan={'profile':'h4_linear_cpu','kind':'h4_linear_cpu','source_commit':'head','name':name,'role':role,
        'source_owners':{},'output_root':str(tmp_path/'fresh_output'),'linear_parents':parents,'inputs':inputs,
        'payload_keys':[],'output_payload_names':[]}
    policy_ref=ref('/policy.json');calls=[]
    monkeypatch.setattr(x.Path,'cwd',classmethod(lambda cls:x.base.REPO))
    monkeypatch.setattr(x.base,'git',lambda *a:'work/gx1-current'if a==('branch','--show-current')else'head'if a==('rev-parse','HEAD')else'')
    monkeypatch.setattr(x.base,'read',lambda b:plan if b==binding else {})
    monkeypatch.setattr(x.base,'ref',lambda path:policy_ref)
    monkeypatch.setattr(x,'_h4_linear_gate',lambda p,q,b,admitted:calls.append(('gate',admitted)))
    monkeypatch.setattr(x.ancestry,'payload_guard',lambda p:{'denied_attempts':0})
    def rebuild(**kwargs):
        wanted={label:{k:inputs[value]for k,value in mapping.items()}for label,mapping in parents.items()}
        if role in('fit_diagnostic','scientific'):assert kwargs['parent']==wanted
        elif labels:assert kwargs['parent']==wanted[labels[0]]
        else:assert kwargs['parent']is None
        assert kwargs['diagnostic_design']==inputs.get('fit_warning_diagnostic_design')
        calls.append(('canonical_rebuild',role));return copy.deepcopy(plan)
    monkeypatch.setattr(x,'build_h4_linear_plan',rebuild)
    result=x.inspect_h4_linear(path,binding['sha256'],admitted=False)
    assert result[0]==plan and result[1]==binding and result[2]==policy_ref
    assert calls==[('canonical_rebuild',role),('gate',False)]
    assert not Path(plan['output_root']).exists()


@pytest.mark.parametrize('version,allowed',[('001',True),('002',True),('003',False)])
def test_h4_warning_reuse_policy_allows_only_two_immutable_proof_generations(monkeypatch,version,allowed):
    parents,plans,source,metadata,inputs,proof,policy,binding,_=_h4_warning_reuse_fixture(monkeypatch)
    binding['path']=binding['path'].replace('_001.json','_'+version+'.json')
    def run():
        return x._h4_linear_diagnostic_parent_reuse(parents['initial'],plans['initial'],source,metadata,inputs,
            parent_role='initial',child_role='fit_diagnostic',diagnostic_design=x.H4_LINEAR_FIT_WARNING_DESIGN)
    if allowed:assert run()==binding
    else:
        with pytest.raises(ValueError,match='H4_LINEAR_DIAGNOSTIC_REUSE_POLICY'):run()


def test_h4_warning_inspector_fix_source_bridge_rejects_undeclared_proof_generation(monkeypatch):
    original=Path.read_text
    def changed(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        return value.replace('H4_LINEAR_FIT_WARNING_REUSE_002.json','H4_LINEAR_FIT_WARNING_REUSE_003.json',1)if path==x.base.REPO/x.SELF_PATH else value
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(ValueError,match='H4_LINEAR_(FIT_WARNING_INSPECTOR|BUDGET002)_'):x.h4_linear_source_bridge()


def _h4_budget002_spec():
    return {'fresh_INITIAL_and_mechanics_required':True,'solver_config':x._h4_linear_owner().h4_linear_solver_config(x.H4_LINEAR_DESIGN_002),
        'model_function':'linear_h4_factored_preference','reporting':{'quantiles':[0.,.5,1.]},
        'scientific_budget_basis':{'new_max_iter':2000,'observed_max_iter':500,'qualification_allowance_seconds':900,
            'component_count':2,'completion_guarantee':False,'scientific_internal_seconds':4479,
            'observed_diag_elapsed_seconds':408.3317732810974,'initial_elapsed_seconds':311.4161770810024,
            'formula':'ceil(2*(new_max_iter/observed_max_iter)*observed_diag_elapsed_seconds+initial_elapsed_seconds)+qualification_allowance_seconds'},
        'scientific_execution':{'class':'producer','device':'cpu','memory':'12G','swap':'512M','internal_seconds':4479,
            'origin':'Fixed conservative envelope from scientific_budget_basis; originalCPU/cgroup/thread/memoryguards unchanged.'}}


@pytest.mark.parametrize('role',['initial','warm','cold','scientific'])
def test_h4_budget002_uses_measured_scientific_envelope_and_unchanged_qualification_CPU_caps(role):
    spec=_h4_budget002_spec();before=copy.deepcopy(spec)
    result=x._h4_linear_execution(spec,role,x.H4_LINEAR_DESIGN_002)
    assert result['class']=='producer' and result['device']=='cpu' and result['memory']=='12G' and result['swap']=='512M'
    assert result['internal_seconds']==(4479 if role=='scientific'else 900)
    assert spec==before and x.EXECUTION['internal_seconds']==900
    assert x._h4_linear_execution(spec,role,x.H4_LINEAR_DESIGN)==x.EXECUTION


@pytest.mark.parametrize('fault',['old_max_iter','observed_limit','old_bound','changed_memory','changed_class','reuse_INITIAL','fit_diagnostic'])
def test_h4_budget002_rejects_unadopted_budget_caps_or_old_diagnostic_role(fault):
    spec=_h4_budget002_spec();role='scientific'
    if fault=='old_max_iter':spec['solver_config']['max_iter']=500
    elif fault=='observed_limit':spec['scientific_budget_basis']['observed_max_iter']=499
    elif fault=='old_bound':spec['scientific_execution']['internal_seconds']=900
    elif fault=='changed_memory':spec['scientific_execution']['memory']='20G'
    elif fault=='changed_class':spec['scientific_execution']['class']='trainer'
    elif fault=='reuse_INITIAL':spec['fresh_INITIAL_and_mechanics_required']=False
    else:role='fit_diagnostic'
    with pytest.raises(ValueError,match='H4_LINEAR_BUDGET002_'):x._h4_linear_execution(spec,role,x.H4_LINEAR_DESIGN_002)


def _h4_budget002_builder_fixture(monkeypatch):
    source=_h4_warning_builder_guard_fixture(monkeypatch)
    spec=_h4_budget002_spec();metadata={'linear_contract':{'new_budget':2000}}
    inputs={k:ref('/'+k+'.npz')for k in('feature_archive','state_fit_arrays','h4_fit_arrays')}
    inputs['linear_design']=dict(x.H4_LINEAR_DESIGN_002)
    monkeypatch.setattr(x,'_h4_linear_inputs',lambda binding:(spec,None,copy.deepcopy(inputs),copy.deepcopy(metadata),None))
    old={'source_owners':copy.deepcopy(source),'metadata':copy.deepcopy(metadata),'inputs':{'linear_design':dict(x.H4_LINEAR_DESIGN_002)}}
    result={'qualification_support':{'rows':110,'known_rows':110,'unknown_rows':0,'class_counts':[20,40,50]}}
    monkeypatch.setattr(x,'_h4_linear_parent',lambda *a:(old,result))
    monkeypatch.setattr(x,'payload_stat',lambda *a:{})
    monkeypatch.setattr(x.base,'git',lambda *a:'head')
    refs={k:ref('/initial_'+k+'.json')for k in('plan','claim','result','terminal','SOURCE_receipt','SOURCE_manifest','FINAL_receipt','FINAL_manifest')}
    return source,old,refs


def test_h4_budget002_warm_uses_only_fresh_new_contract_and_matching_source_without_reuse(monkeypatch):
    source,old,refs=_h4_budget002_builder_fixture(monkeypatch)
    def forbidden(*a,**k):raise AssertionError('No historical qualifier reuse for design002')
    monkeypatch.setattr(x,'_h4_linear_initial_source_reuse',forbidden)
    monkeypatch.setattr(x,'_h4_linear_diagnostic_parent_reuse',forbidden)
    plan=x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_WARM_20261204_003',role='warm',source_owners=source,
        design=x.H4_LINEAR_DESIGN_002,parent=refs)
    assert plan['inputs']['linear_design']==x.H4_LINEAR_DESIGN_002 and plan['recipe']['max_iter']==2000
    assert plan['execution']['internal_seconds']==900
    assert not {'initial_reuse_bridge','fit_warning_reuse_bridge','fit_warning_diagnostic_design'}&set(plan['inputs'])


@pytest.mark.parametrize('fault',['old_design','old_contract','changed_source'])
def test_h4_budget002_rejects_old_qualifiers_or_any_source_mismatch(monkeypatch,fault):
    source,old,refs=_h4_budget002_builder_fixture(monkeypatch)
    if fault=='old_design':old['inputs']['linear_design']=dict(x.H4_LINEAR_DESIGN)
    elif fault=='old_contract':old['metadata']['linear_contract']={'old_budget':500}
    else:old['source_owners'][x.SELF_PATH]='b'*64
    with pytest.raises(ValueError,match='H4_LINEAR_(BUDGET002_FRESH|SAME_QUALIFIED_FUNCTION)'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_WARM_20261204_003',role='warm',source_owners=source,
            design=x.H4_LINEAR_DESIGN_002,parent=refs)


def test_h4_budget002_SCI_accepts_three_fresh_roles_without_old_fit_diagnostic_gate(monkeypatch):
    source,old,refs=_h4_budget002_builder_fixture(monkeypatch)
    def parent(*a,**k):raise RuntimeError('Reached fresh three-parent validation')
    monkeypatch.setattr(x,'_h4_linear_parent',parent)
    with pytest.raises(RuntimeError,match='Reached fresh three-parent validation'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_SCIENTIFIC_20261204_002',role='scientific',source_owners=source,
            design=x.H4_LINEAR_DESIGN_002,parent={k:refs for k in('initial','warm','cold')})


@pytest.mark.parametrize('role,diagnostic',[('fit_diagnostic',None),('initial',x.H4_LINEAR_FIT_WARNING_DESIGN),
    ('scientific',x.H4_LINEAR_FIT_WARNING_DESIGN)])
def test_h4_budget002_cannot_inherit_old_diagnostic_roles_or_proofs(monkeypatch,role,diagnostic):
    source,old,refs=_h4_budget002_builder_fixture(monkeypatch)
    with pytest.raises(ValueError,match='H4_LINEAR_BUDGET002_EXACT_ROLES'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_'+role.upper()+'_20261204_003',role=role,source_owners=source,
            design=x.H4_LINEAR_DESIGN_002,parent={k:refs for k in('initial','warm','cold')},diagnostic_design=diagnostic)


def test_h4_budget002_source_bridge_preserves_execute_data_scoring_bytes():
    import ast,subprocess
    proof=x.h4_linear_source_bridge()
    assert proof['budget002_contract_metadata_only'] is proof['execute_data_scoring_byteidentical'] is True
    old=subprocess.check_output(['git','show','73e4be10b:'+x.SELF_PATH],cwd=x.base.REPO).decode()
    current=(x.base.REPO/x.SELF_PATH).read_text()
    def function(source):
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name=='_h4_linear_execute')
        return ast.get_source_segment(source,node)
    assert function(x._h4_fullprefix_worker_projection(current))==function(old)


# BEGIN GX1 FROZEN H4 CONTRIBUTION WORKER TESTS 20261205

def _contribution_gate_fixture(monkeypatch, admitted):
    plan, binding, policy = gate(monkeypatch, admitted)
    q = x.base.read(policy['probe']['source_qualification'])
    q['source_owner_scopes'][x.H4_CONTRIBUTION_KIND] = plan['source_owners']
    return plan, binding, policy


@pytest.mark.parametrize('admitted', [False, True])
def test_h4_contribution_gate_requires_exact_closed_one_use_scope(monkeypatch, admitted):
    plan, binding, policy = _contribution_gate_fixture(monkeypatch, admitted)
    x._h4_contribution_gate(policy, plan, binding, admitted)
    for key in x.base.CLOSED_FLAGS:
        wrong = copy.deepcopy(policy); wrong[key] = True
        with pytest.raises(ValueError, match='H4_CONTRIBUTION_GLOBAL_FLAGS'):
            x._h4_contribution_gate(wrong, plan, binding, admitted)


@pytest.mark.parametrize('fault', ['consumed', 'claimed', 'bool_counter', 'training', 'TEST', 'plan',
    'qualification', 'active_owner', 'backup', 'physical_sync', 'member_count', 'source_member'])
def test_h4_contribution_gate_rejects_consumption_authority_or_backup_drift(monkeypatch, fault):
    plan, binding, policy = _contribution_gate_fixture(monkeypatch, True); g = policy['probe']
    if fault == 'consumed': g['remaining_invocations'] = 0
    elif fault == 'claimed': g['claimed_invocations'] = 1
    elif fault == 'bool_counter': g['max_invocations'] = True
    elif fault == 'training': g['training_authorized'] = True
    elif fault == 'TEST': g['TEST_authorized'] = True
    elif fault == 'plan': g['plan'] = ref('/wrong.json')
    elif fault == 'qualification': x.base.read(g['source_qualification'])['source_owner_scopes'].pop(x.H4_CONTRIBUTION_KIND)
    elif fault == 'active_owner': policy['current_work'][x.WORK_KEY]['active_plan'] = ref('/wrong.json')
    elif fault == 'backup': g['SOURCE_backup_verified'] = False
    elif fault == 'physical_sync': x.base.read(g['SOURCE_backup']['receipt'])['F_FULLFSYNC'] = False
    elif fault == 'member_count': x.base.read(g['SOURCE_backup']['receipt'])['members_verified'] += 1
    else: x.base.read(g['SOURCE_backup']['manifest'])['files'][-1]['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_'):
        x._h4_contribution_gate(policy, plan, binding, True)


def test_h4_contribution_source_bridge_reconstructs_retained_owner_bytes():
    proof = x.h4_contribution_source_bridge()
    assert proof['before_commit'] == '5b19518dc'
    assert proof['old_numerical_and_data_functions_byteidentical']
    assert proof['only_new_opt_in_and_exact_metadata_source_projection']


@pytest.mark.parametrize('owner', ['worker', 'pure'])
def test_h4_contribution_source_bridge_rejects_changed_retained_numerics(monkeypatch, owner):
    original = Path.read_text
    def changed(path, *args, **kwargs):
        raw = original(path, *args, **kwargs)
        if owner == 'worker' and path == x.base.REPO / x.SELF_PATH:
            return raw.replace("matrix = np.empty((len(take),plan['metadata']['feature_width']),np.float64)",
                "matrix = np.empty((len(take),plan['metadata']['feature_width']),np.float32)", 1)
        if owner == 'pure' and path == x.base.REPO / 'gx1/contracts/entry_direction_probability_reference_v1.py':
            return raw.replace('def predict_h4_linear_reference(', 'def changed_predict_h4_linear_reference(', 1)
        return raw
    monkeypatch.setattr(Path, 'read_text', changed)
    error = RuntimeError if owner == 'pure' else ValueError
    pattern = 'H4_SUPPORT_SOURCE_' if owner == 'pure' else 'H4_LINEAR_SOURCE_CONTRIBUTION_'
    with pytest.raises(error, match=pattern):
        x.h4_contribution_source_bridge()


def _contribution_inspect_fixture(monkeypatch, tmp_path):
    from contextlib import nullcontext
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(x.base, 'REPO', tmp_path)
    monkeypatch.setattr(x, 'H4_CONTRIBUTION_DESIGN', ref(tmp_path / 'DESIGN.json'))
    name = 'H4_FROZEN_CONTRIBUTION_20261205_999'; path = tmp_path / (name + '_PLAN.json')
    plan = {'name': name, 'kind': x.H4_CONTRIBUTION_KIND, 'profile': x.H4_CONTRIBUTION_KIND,
        'source_commit': 'head', 'source_owners': {}, 'output_root': str(tmp_path / name),
        'inputs': {k: ref(tmp_path / (k + '.npz')) for k in x.H4_CONTRIBUTION_PAYLOADS}}
    binding = ref(path); pref = ref('/policy.json'); calls = []
    monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current' if a == ('branch', '--show-current') else
        'head' if a == ('rev-parse', 'HEAD') else '')
    monkeypatch.setattr(x.base, 'read', lambda b: plan if b == binding else {})
    monkeypatch.setattr(x.base, 'ref', lambda _: pref)
    monkeypatch.setattr(x, 'h4_linear_metadata_only', nullcontext)
    monkeypatch.setattr(x, 'build_h4_contribution_plan', lambda **_: copy.deepcopy(plan))
    monkeypatch.setattr(x, '_h4_contribution_gate', lambda p, a, b, admitted: calls.append((b, admitted)))
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda _: {'denied_attempts': 0})
    return path, binding, plan, calls


def test_h4_contribution_inspect_rebuilds_canonical_metadata_without_outputs(monkeypatch, tmp_path):
    path, binding, plan, calls = _contribution_inspect_fixture(monkeypatch, tmp_path)
    observed = x.inspect_h4_contribution(path, binding['sha256'], admitted=False)
    assert observed[0] is plan and calls == [(binding, False)]
    assert not Path(plan['output_root']).exists()


@pytest.mark.parametrize('fault', ['canonical', 'fresh_output', 'extra_payload', 'duplicate_payload'])
def test_h4_contribution_inspect_rejects_noncanonical_or_reused_output(monkeypatch, tmp_path, fault):
    path, binding, plan, _ = _contribution_inspect_fixture(monkeypatch, tmp_path)
    if fault == 'canonical': monkeypatch.setattr(x, 'build_h4_contribution_plan', lambda **_: {**plan, 'altered': True})
    elif fault == 'fresh_output': Path(plan['output_root']).mkdir()
    elif fault == 'extra_payload': plan['inputs']['unbound'] = ref(tmp_path / 'unbound.npz')
    else: plan['inputs']['state_fit_arrays'] = dict(plan['inputs']['feature_archive'])
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_(CANONICAL_METADATA|FRESH_SOURCE_PLAN|SEVEN_PAYLOADS)'):
        x.inspect_h4_contribution(path, binding['sha256'], admitted=False)


def test_h4_contribution_decode_counter_measures_repeated_physical_array_accesses(tmp_path):
    path = tmp_path / 'features.npz'; np.savez(path, first=np.arange(3), second=np.arange(2))
    plan = {'inputs': {'feature_archive': ref(path)}, 'physical_decode_budget': {'archive_opens': 2, 'array_decodes': 3}}
    with x._h4_contribution_decode_counter(plan) as counts:
        for keys in [('first', 'second'), ('first',)]:
            with np.load(str(path), allow_pickle=False) as archive:
                for key in keys: archive[key]
    assert counts['archive_opens'] == 2 and counts['array_decodes'] == 3
    assert counts['by_archive'][str(path)] == {'opens': 2, 'arrays': 3}


@pytest.mark.parametrize('fault', ['budget', 'path', 'pickle', 'member'])
def test_h4_contribution_decode_counter_rejects_budget_or_unbound_reads(tmp_path, fault):
    path = tmp_path / 'features.npz'; np.savez(path, a=np.arange(3))
    plan = {'inputs': {'feature_archive': ref(path)}, 'physical_decode_budget': {'archive_opens': 1, 'array_decodes': 2}}
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_(PHYSICAL_DECODE_BUDGET|DECODE_PATH|DECODE_MEMBER)'):
        with x._h4_contribution_decode_counter(plan):
            if fault == 'path': np.load(str(tmp_path / 'unbound.npz'), allow_pickle=False)
            elif fault == 'pickle': np.load(str(path), allow_pickle=True)
            else:
                with np.load(str(path), allow_pickle=False) as archive: archive['absent' if fault == 'member' else 'a']


@pytest.mark.parametrize('fault', ['issue', 'source', 'valid_dtype', 'valid_shape', 'invalid'])
def test_h4_contribution_saved_axis_validity_failure_precedes_report(monkeypatch, tmp_path, fault):
    from gx1.models import native_m5_price_path_research_v1 as views
    target = {'issue_ns': np.arange(3, dtype=np.int64), 'source_rows': np.arange(3, dtype=np.int64),
        'preference_class': np.array([0, 1, 2], np.int64), 'preference_mask': np.ones(3, bool)}
    saved = {k: v.copy() for k, v in target.items() if k in ('issue_ns', 'source_rows')}
    saved.update(h4_preference_prediction_valid=np.ones((3, 1), bool),
        h4_preference_component_logits=np.zeros((3, 2), np.float32))
    if fault == 'issue': saved['issue_ns'][1] += 1
    elif fault == 'source': saved['source_rows'][1] += 1
    elif fault == 'valid_dtype': saved['h4_preference_prediction_valid'] = np.ones((3, 1), np.int64)
    elif fault == 'valid_shape': saved['h4_preference_prediction_valid'] = np.ones(3, bool)
    else: saved['h4_preference_prediction_valid'][1] = False
    plan = {'inputs': {k: ref('/' + k + ('.npz' if k in ('linear_state_arrays', 'linear_FIT_predictions') else '.json'))
        for k in ('linear_state_metadata', 'linear_state_arrays', 'linear_result', 'linear_FIT_predictions')},
        'metadata': {'linear_contract': {}}, 'limits': {'linear_state_archive_loads': 1,
            'frozen_prediction_packet_loads': 1, 'frozen_prediction_arrays_decoded': 4}}
    monkeypatch.setattr(x.base, 'read', lambda b: {'state_header': {}, 'array_headers': {}} if
        b['path'] == '/linear_state_metadata.json' else {'FIT_prediction': {'array_headers': {}}})
    monkeypatch.setattr(x, 'decode_npz', lambda b, h: {} if b['path'] == '/linear_state_arrays.npz' else saved)
    calls = []
    pure = SimpleNamespace(require_h4_linear_state=lambda *a, **k: None,
        frozen_h4_linear_contribution_report=lambda *a, **k: calls.append('report'))
    monkeypatch.setattr(x, '_h4_linear_owner', lambda: pure)
    monkeypatch.setattr(views, 'flat_column_lineage', lambda: {})
    monkeypatch.setattr(x, '_h4_linear_context', lambda *a, **k: ({'provider': object(), 'rows': 3}, target, None))
    monkeypatch.setattr(x, '_h4_linear_matrix', lambda *a, **k: np.zeros((3, 2), np.float64))
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_EXACT_SAVED_AXES_VALIDITY'):
        x._h4_contribution_execute(plan, tmp_path)
    assert calls == [] and list(tmp_path.iterdir()) == []


def _contribution_run_fixture(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from gx1.contracts import gx1_capped_execution_v1 as capped
    plan = {'output_root': str(tmp_path / 'output'), 'execution': {'internal_seconds': 900},
        'source_owners': {}, 'inputs': {k: ref('/' + k + '.npz') for k in x.H4_CONTRIBUTION_PAYLOADS},
        'payload_stat': {k: {} for k in x.H4_CONTRIBUTION_PAYLOADS}}
    binding = ref('/plan.json'); pref = ref('/policy.json'); calls = []
    monkeypatch.setattr(capped, 'require_capped_cpu_research_producer_execution', lambda: {'bounded': True})
    def inspect(path, sha, *, admitted):
        calls.append(('inspect', admitted)); return plan, binding, pref, {'denied_attempts': 0}
    monkeypatch.setattr(x, 'inspect_h4_contribution', inspect)
    original_ref = x.base.ref
    def bound_ref(path):
        if path == x.base.POLICY:return pref
        for value in plan['inputs'].values():
            if value['path'] == str(path):return value
        return original_ref(path)
    monkeypatch.setattr(x.base, 'ref', bound_ref)
    monkeypatch.setattr(x, 'payload_stat', lambda _: {})
    @contextmanager
    def counter(_): yield {'archive_opens': 0, 'array_decodes': 0}
    monkeypatch.setattr(x, '_h4_contribution_decode_counter', counter)
    def execute(*_): calls.append(('execute',)); return {'complete': True}
    monkeypatch.setattr(x, '_h4_contribution_execute', execute)
    return plan, binding, calls


def test_h4_contribution_preflight_never_claims_or_executes(monkeypatch, tmp_path):
    plan, binding, calls = _contribution_run_fixture(monkeypatch, tmp_path)
    result = x.run_h4_contribution(Path(binding['path']), binding['sha256'], preflight=True)
    assert result['status'] == 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_STATE'
    assert calls == [('inspect', False)] and not Path(plan['output_root']).exists()


def test_h4_contribution_run_publishes_complete_bookended_terminal(monkeypatch, tmp_path):
    plan, binding, calls = _contribution_run_fixture(monkeypatch, tmp_path)
    terminal = x.run_h4_contribution(Path(binding['path']), binding['sha256'])
    root = Path(plan['output_root']); result = x.base.read(terminal['result'])
    assert terminal['status'] == 'COMPLETE' and terminal['exit_code'] == 0
    assert calls == [('inspect', True), ('execute',)]
    assert result['source_unchanged'] and result['policy_unchanged'] and result['all_input_bookends']
    assert not result['TEST_accessed'] and set(p.name for p in root.iterdir()) == {'CLAIM.json', 'RESULT.json', 'TERMINAL.json'}


@pytest.mark.parametrize('operation', ['fit', 'NN', 'optimizer', 'CUDA', 'checkpoint', 'error'])
def test_h4_contribution_run_consumes_failure_and_forbids_new_learning(monkeypatch, tmp_path, operation):
    plan, binding, _ = _contribution_run_fixture(monkeypatch, tmp_path)
    pure = x._h4_linear_owner()
    def execute(*_):
        if operation == 'fit': pure.fit_h4_linear_reference(None, None, None, contract={})
        elif operation == 'NN': torch.nn.Linear(1, 1)
        elif operation == 'optimizer': torch.optim.Optimizer.__init__(object(), [], {})
        elif operation == 'CUDA': torch.cuda._lazy_init()
        elif operation == 'checkpoint': torch.load('/never-opened.pt')
        else: raise ValueError('deliberate report failure')
    monkeypatch.setattr(x, '_h4_contribution_execute', execute)
    with pytest.raises((RuntimeError, ValueError), match='H4_CONTRIBUTION_FIT_NN_CUDA_CHECKPOINT_FORBIDDEN|deliberate report failure'):
        x.run_h4_contribution(Path(binding['path']), binding['sha256'])
    root = Path(plan['output_root']); terminal = json.loads((root / 'TERMINAL.json').read_text())
    assert terminal['status'] == 'FAILED_CONSUMED' and terminal['exit_code'] == 1
    assert set(p.name for p in root.iterdir()) == {'CLAIM.json', 'TERMINAL.json'}
# END GX1 FROZEN H4 CONTRIBUTION WORKER TESTS 20261205


# BEGIN GX1 FROZEN H4 DEPENDENCY WORKER TESTS 20261205

def _dependency_inspect_fixture(monkeypatch, tmp_path):
    path, binding, plan, calls = _contribution_inspect_fixture(monkeypatch, tmp_path)
    name = 'H4_FROZEN_DEPENDENCY_20261205_999'
    path = tmp_path / (name + '_PLAN.json'); binding['path'] = str(path)
    plan.update(name=name, kind=x.H4_DEPENDENCY_KIND, profile=x.H4_DEPENDENCY_KIND,
        output_root=str(tmp_path / name))
    def wrong_builder(**_):
        raise AssertionError('dependency inspection selected contribution builder')
    monkeypatch.setattr(x, 'build_h4_contribution_plan', wrong_builder)
    monkeypatch.setattr(x, 'build_h4_dependency_plan', lambda **_: copy.deepcopy(plan))
    return path, binding, plan, calls


def test_h4_dependency_inspect_uses_own_canonical_builder_without_outputs(monkeypatch, tmp_path):
    path, binding, plan, calls = _dependency_inspect_fixture(monkeypatch, tmp_path)
    observed = x.inspect_h4_contribution(path, binding['sha256'], admitted=False)
    assert observed[0] is plan and calls == [(binding, False)]
    assert not Path(plan['output_root']).exists()


@pytest.mark.parametrize('fault', ['canonical', 'fresh_output', 'kind_profile'])
def test_h4_dependency_inspect_rejects_changed_plan_or_reused_output(monkeypatch, tmp_path, fault):
    path, binding, plan, _ = _dependency_inspect_fixture(monkeypatch, tmp_path)
    if fault == 'canonical':
        monkeypatch.setattr(x, 'build_h4_dependency_plan', lambda **_: {**plan, 'altered': True})
    elif fault == 'fresh_output':
        Path(plan['output_root']).mkdir()
    else:
        plan['profile'] = x.H4_CONTRIBUTION_KIND
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_(CANONICAL_METADATA|FRESH_SOURCE_PLAN)'):
        x.inspect_h4_contribution(path, binding['sha256'], admitted=False)


@pytest.mark.parametrize('admitted', [False, True])
def test_h4_dependency_gate_requires_own_qualification_scope(monkeypatch, admitted):
    plan, binding, policy = _contribution_gate_fixture(monkeypatch, admitted)
    plan['kind'] = x.H4_DEPENDENCY_KIND
    scopes = x.base.read(policy['probe']['source_qualification'])['source_owner_scopes']
    scopes[x.H4_DEPENDENCY_KIND] = scopes.pop(x.H4_CONTRIBUTION_KIND)
    x._h4_contribution_gate(policy, plan, binding, admitted)
    scopes[x.H4_CONTRIBUTION_KIND] = scopes.pop(x.H4_DEPENDENCY_KIND)
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_QUALIFIED_SCOPE'):
        x._h4_contribution_gate(policy, plan, binding, admitted)


def test_h4_dependency_execute_reports_each_population_once_without_contribution_report(monkeypatch, tmp_path):
    from gx1.models import native_m5_price_path_research_v1 as views
    target = {'issue_ns': np.arange(3, dtype=np.int64), 'source_rows': np.arange(3, dtype=np.int64),
        'preference_class': np.array([0, 1, 2], np.int64), 'preference_mask': np.ones(3, bool)}
    saved = {k: target[k].copy() for k in ('issue_ns', 'source_rows')}
    saved.update(h4_preference_prediction_valid=np.ones((3, 1), bool),
        h4_preference_component_logits=np.zeros((3, 2), np.float32))
    plan = {'kind': x.H4_DEPENDENCY_KIND,
        'inputs': {k: ref('/' + k + ('.npz' if k.endswith(('arrays', 'predictions')) else '.json'))
            for k in ('linear_state_metadata', 'linear_state_arrays', 'linear_result',
                'linear_FIT_predictions', 'linear_CONTROL_predictions')},
        'metadata': {'linear_contract': {}, 'lineage_contract_sha256': 'b' * 64},
        'limits': {'linear_state_archive_loads': 1, 'frozen_prediction_packet_loads': 2,
            'frozen_prediction_arrays_decoded': 8}}
    monkeypatch.setattr(x.base, 'read', lambda b: {'state_header': {}, 'array_headers': {}} if
        b['path'] == '/linear_state_metadata.json' else
        {p + '_prediction': {'array_headers': {}} for p in ('FIT', 'CONTROL')})
    monkeypatch.setattr(x, 'decode_npz', lambda b, h: {} if b['path'] == '/linear_state_arrays.npz' else saved)
    reports, publications, providers = [], [], []
    def dependency_report(matrix, state, **kwargs):
        reports.append((matrix.shape, kwargs['saved_component_logits_f32'].shape))
        return {'dependency_synthetic': True}
    def forbidden_contribution(*args, **kwargs):
        raise AssertionError('dependency run duplicated original contribution report')
    pure = SimpleNamespace(require_h4_linear_state=lambda *a, **k: None,
        frozen_h4_linear_dependency_report=dependency_report,
        frozen_h4_linear_contribution_report=forbidden_contribution)
    monkeypatch.setattr(x, '_h4_linear_owner', lambda: pure)
    monkeypatch.setattr(views, 'flat_column_lineage', lambda: {'contract_sha256': 'b' * 64})
    provider = object()
    def context(*args, shared_provider=None, **kwargs):
        providers.append(shared_provider)
        return {'provider': provider, 'rows': 3}, target, None
    monkeypatch.setattr(x, '_h4_linear_context', context)
    monkeypatch.setattr(x, '_h4_linear_matrix', lambda *a, **k: np.zeros((3, 2), np.float64))
    def publish(root, name, report):
        publications.append((name, report)); return ref(root / name)
    monkeypatch.setattr(x.base, 'publish_json', publish)
    result = x._h4_contribution_execute(plan, tmp_path)
    assert reports == [((3, 2), (3, 2)), ((3, 2), (3, 2))]
    assert [name for name, _ in publications] == ['FIT_DEPENDENCIES.json', 'CONTROL_DEPENDENCIES.json']
    assert providers == [None, provider] and result['counts'] == plan['limits']
    assert result['complete'] and all(v == 0 for v in result['zero_work'].values())
    assert list(tmp_path.iterdir()) == []


def _dependency_builder_fixture(monkeypatch, tmp_path):
    from contextlib import nullcontext
    design = ref(tmp_path / 'DEPENDENCY_DESIGN.json')
    monkeypatch.setattr(x, 'H4_DEPENDENCY_DESIGN', design)
    policy = {'current_work': {x.WORK_KEY: {
        'next_H4_dependency': {'design': design},
        'next_H4_frozen_contribution': {'plan': ref('/parent_plan.json'),
            'result': ref('/parent_result.json'), 'stage': 'parent_stage'}}}}
    gate = {k: ref('/parent_' + k + '.json') for k in ('plan', 'claim', 'result', 'terminal')}
    gate.update({label + '_backup': {k: ref('/' + label + '_' + k + '.json')
        for k in ('receipt', 'manifest')} for label in ('SOURCE', 'FINAL')})
    policy['parent_stage'] = gate
    policy_path = tmp_path / 'POLICY.json'; policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(x.base, 'POLICY', policy_path)
    plan = {'inputs': {k: ref('/' + k + '.json') for k in
            ('contribution_design', 'input_binding', 'task_contract', 'normalization', 'h4_fit_class_prior')},
        'parents': {}, 'metadata': {'lineage_contract_sha256': 'c' * 64},
        'payload_keys': list(x.H4_CONTRIBUTION_PAYLOADS),
        'physical_decode_budget': {'archive_opens': 8, 'array_decodes': 78},
        'execution': dict(x.H4_CONTRIBUTION_EXECUTION)}
    spec = {'contribution_plan': gate['plan'], 'contribution_result': gate['result'],
        'training_authorized': False, 'TEST_authorized': False,
        'original_contribution_design': plan['inputs']['contribution_design'],
        'input_binding': plan['inputs']['input_binding'], 'task_contract': plan['inputs']['task_contract'],
        'normalization': plan['inputs']['normalization'], 'prior': plan['inputs']['h4_fit_class_prior'],
        'lineage_contract_sha256': plan['metadata']['lineage_contract_sha256'],
        'payload_keys': copy.deepcopy(plan['payload_keys']),
        'physical_decode_budget': copy.deepcopy(plan['physical_decode_budget']),
        'execution': copy.deepcopy(plan['execution'])}
    monkeypatch.setattr(x, 'h4_linear_metadata_only', nullcontext)
    monkeypatch.setattr(x.base, 'read', lambda b: spec if b == design else {})
    monkeypatch.setattr(x, 'build_h4_contribution_plan', lambda **_: copy.deepcopy(plan))
    witnesses = []
    monkeypatch.setattr(x, 'parent_metadata_witness', lambda *a: witnesses.append(a))
    return spec, plan, witnesses


def test_h4_dependency_builder_binds_exact_parent_and_same_payload_budget(monkeypatch, tmp_path):
    spec, original, witnesses = _dependency_builder_fixture(monkeypatch, tmp_path)
    name = 'H4_FROZEN_DEPENDENCY_20261205_999'
    plan = x.build_h4_dependency_plan(name=name, source_owners={})
    assert plan['kind'] == plan['profile'] == x.H4_DEPENDENCY_KIND
    assert plan['name'] == name and plan['stage'] == name.lower()
    assert plan['output_root'] == str(tmp_path / name)
    assert plan['payload_keys'] == original['payload_keys']
    assert plan['physical_decode_budget'] == {'archive_opens': 8, 'array_decodes': 78}
    assert plan['inputs']['dependency_design'] == x.H4_DEPENDENCY_DESIGN
    assert plan['inputs']['contribution_plan'] == spec['contribution_plan']
    assert set(plan['parents']['contribution']) == set(x.ancestry.PARENT_KEYS)
    assert len(witnesses) == 1


@pytest.mark.parametrize('fault', ['contribution_plan', 'contribution_result', 'training_authorized',
    'TEST_authorized', 'original_contribution_design', 'input_binding', 'task_contract',
    'normalization', 'prior', 'lineage_contract_sha256', 'payload_keys', 'physical_decode_budget', 'execution'])
def test_h4_dependency_builder_rejects_changed_parent_data_or_budget(monkeypatch, tmp_path, fault):
    spec, _, _ = _dependency_builder_fixture(monkeypatch, tmp_path)
    if fault in ('training_authorized', 'TEST_authorized'):
        spec[fault] = True
    elif fault == 'lineage_contract_sha256':
        spec[fault] = 'd' * 64
    elif fault == 'payload_keys':
        spec[fault] = spec[fault][:-1]
    elif fault == 'physical_decode_budget':
        spec[fault]['array_decodes'] += 1
    elif fault == 'execution':
        spec[fault]['internal_seconds'] += 1
    else:
        spec[fault] = ref('/changed.json')
    with pytest.raises(ValueError, match='H4_DEPENDENCY_(ADOPTED_DESIGN|SAME_FROZEN_DATA_BUDGET)'):
        x.build_h4_dependency_plan(name='H4_FROZEN_DEPENDENCY_20261205_999', source_owners={})

# END GX1 FROZEN H4 DEPENDENCY WORKER TESTS 20261205

# BEGIN GX1 H4 HORIZON REGULARIZATION WORKER TESTS 20261205

def _h4_horizon_worker_fixture(monkeypatch, tmp_path):
    import importlib.metadata
    from gx1.models import native_m5_price_path_research_v1 as views
    design = dict(x.H4_HORIZON_LINEAR_DESIGN)
    diagnosis = ref('/completed_dependency_result.json')
    task_ref, input_ref = ref('/same_H4_task.json'), ref('/same_input_binding.json')
    value = _h4_budget002_spec()
    value.update(schema_version='gx1_H4_linear_control_design_v1', profile='h4_linear_cpu',
        status='ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION',
        temporal_manifest=ref('/same_temporal_manifest.json'), initial_data_design=x.H4_TEMPORAL_INITIAL_DESIGN,
        input_view={'flat_width': 6264}, input_view_owner=ref('/same_view_owner.py'),
        solver_config=x._h4_linear_owner().h4_linear_solver_config(design),
        sklearn_version='1.7.2', scipy_version='1.15.3', diagnosis_result=diagnosis,
        candidate_scope={'max_candidate_models': 1}, task_contract=task_ref, input_binding=input_ref,
        regularization_origin={'geometric_overlap_factor': 48, 'horizon_ns': 240 * 60_000_000_000,
            'tick_ns': 300_000_000_000, 'C_old': 1., 'C_new': 1. / 48,
            'effective_independent_sample_size_claimed': False, 'CONTROL_tuning': False},
        execution={'class': 'producer', 'device': 'cpu', 'memory': '12G', 'swap': '512M',
            'internal_seconds': 900,
            'origin': 'Existing require_capped_cpu_research_producer_execution and base.QUALIFICATION_SECONDS=900; no resource/hardwareguardchanges.'},
        **{k: False for k in ('execution_authorized', 'training_authorized', 'TEST_authorized',
            'M1_authorized', 'GC_or_external_macro_authorized',
            'Entry_Exit_broker_orders_spending_promotion_authorized')})
    work = {'active_goal_1_4': {'training_authorization': 'ONE_QUALIFIED_CANDIDATE_AFTER_DIAGNOSIS',
            'steps': {'1': 'COMPLETE_FROZEN_PAIR_CLASS_MONTH_DIAGNOSIS',
                '2': 'COMPLETE_NO_MEASURED_DATA_DEFECT_NO_DATA_CHANGE'}},
        'next_H4_horizon_regularization': {'design': design, 'candidate_count': 1,
            'qualification_fit_calls_budget': 2, 'main_fit_calls_budget': 2},
        'next_H4_dependency': {'goal_complete': True, 'result': diagnosis, 'stage': 'finished_dependency'},
        'next_H4_linear_control': {'design': dict(x.H4_LINEAR_DESIGN_002), 'consumed': True}}
    policy = {'current_work': {x.WORK_KEY: work}, 'finished_dependency': {
        'status': 'CLOSED_CONSUMED_COMPLETE', 'SOURCE_backup_verified': True, 'FINAL_backup_verified': True}}
    result = {'complete': True, 'zero_work': {'classifier_fits': 0, 'optimizer_updates': 0},
        'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True}
    task = {'horizon_ns': 240 * 60_000_000_000}; input_binding = {'source_bar_seconds': 300}
    old_value = copy.deepcopy(value)
    old_value['solver_config'] = x._h4_linear_owner().h4_linear_solver_config(x.H4_LINEAR_DESIGN_002)
    documents = {design['path']: value, x.H4_LINEAR_DESIGN_002['path']: old_value,
        x.H4_TEMPORAL_INITIAL_DESIGN['path']: {'temporal_manifest': value['temporal_manifest']},
        diagnosis['path']: result, task_ref['path']: task, input_ref['path']: input_binding}
    policy_path = tmp_path / 'synthetic_policy.json'
    monkeypatch.setattr(x.base, 'POLICY', policy_path)
    original_read_text = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **k: json.dumps(policy)
        if path == policy_path else original_read_text(path, *a, **k))
    monkeypatch.setattr(x.base, 'read', lambda binding: documents[binding['path']])
    monkeypatch.setattr(x.base, 'ref', lambda path: dict(value['input_view_owner']))
    monkeypatch.setattr(views, 'contract', lambda: dict(value['input_view']))
    monkeypatch.setattr(importlib.metadata, 'version', lambda name:
        {'scikit-learn': '1.7.2', 'scipy': '1.15.3'}[name])
    return value, policy, result, task, input_binding, old_value


@pytest.mark.parametrize('role', ['initial', 'warm', 'cold', 'scientific'])
def test_h4_horizon_declared_C_and_measured_budget_keep_qualification_caps(role):
    value = _h4_budget002_spec()
    value['solver_config'] = x._h4_linear_owner().h4_linear_solver_config(x.H4_HORIZON_LINEAR_DESIGN)
    before = copy.deepcopy(value)
    assert value['solver_config']['C'] == 1. / 48
    assert value['solver_config']['max_iter'] == 2000
    execution = x._h4_linear_execution(value, role, x.H4_HORIZON_LINEAR_DESIGN)
    assert execution['internal_seconds'] == (4479 if role == 'scientific' else 900)
    assert {k: execution[k] for k in ('class', 'device', 'memory', 'swap')} == {
        'class': 'producer', 'device': 'cpu', 'memory': '12G', 'swap': '512M'}
    assert value == before


def test_h4_horizon_adopts_new_node_without_reopening_or_mutating_old_node(monkeypatch, tmp_path):
    value, policy, _, _, _, old_value = _h4_horizon_worker_fixture(monkeypatch, tmp_path)
    before = copy.deepcopy(policy)
    assert x._h4_linear_design(x.H4_HORIZON_LINEAR_DESIGN) == value
    assert x._h4_linear_design(x.H4_LINEAR_DESIGN_002) == old_value
    assert policy == before
    policy['current_work'][x.WORK_KEY]['next_H4_horizon_regularization']['design'] = dict(x.H4_LINEAR_DESIGN_002)
    with pytest.raises(ValueError, match='H4_LINEAR_BUDGET002_ADOPTED'):
        x._h4_linear_design(x.H4_HORIZON_LINEAR_DESIGN)
    assert policy['current_work'][x.WORK_KEY]['next_H4_linear_control'] == before['current_work'][x.WORK_KEY]['next_H4_linear_control']


@pytest.mark.parametrize('fault', ['authorization', 'diagnosis_step', 'data_step', 'diagnosis_incomplete',
    'two_candidates', 'extra_qualification_fits', 'extra_main_fits', 'changed_diagnosis_result'])
def test_h4_horizon_requires_completed_diagnosis_and_explicit_one_candidate_authority(monkeypatch, tmp_path, fault):
    value, policy, _, _, _, _ = _h4_horizon_worker_fixture(monkeypatch, tmp_path)
    work = policy['current_work'][x.WORK_KEY]
    if fault == 'authorization': work['active_goal_1_4']['training_authorization'] = 'HISTORICAL_APPROVAL'
    elif fault == 'diagnosis_step': work['active_goal_1_4']['steps']['1'] = 'PENDING'
    elif fault == 'data_step': work['active_goal_1_4']['steps']['2'] = 'PENDING'
    elif fault == 'diagnosis_incomplete': work['next_H4_dependency']['goal_complete'] = False
    elif fault == 'two_candidates': work['next_H4_horizon_regularization']['candidate_count'] = 2
    elif fault == 'extra_qualification_fits': work['next_H4_horizon_regularization']['qualification_fit_calls_budget'] = 3
    elif fault == 'extra_main_fits': work['next_H4_horizon_regularization']['main_fit_calls_budget'] = 3
    else: value['diagnosis_result'] = ref('/other_diagnosis.json')
    with pytest.raises(ValueError, match='H4_HORIZON_DIAGNOSED_ONE_CANDIDATE'):
        x._h4_horizon_design_checks(value, x.H4_HORIZON_LINEAR_DESIGN)


@pytest.mark.parametrize('fault', ['open_gate', 'missing_FINAL', 'fit_performed', 'result_incomplete', 'bookend_failed'])
def test_h4_horizon_requires_closed_zero_fit_dependency_evidence(monkeypatch, tmp_path, fault):
    value, policy, result, _, _, _ = _h4_horizon_worker_fixture(monkeypatch, tmp_path)
    if fault == 'open_gate': policy['finished_dependency']['status'] = 'ADMITTED_ONE_USE'
    elif fault == 'missing_FINAL': policy['finished_dependency']['FINAL_backup_verified'] = False
    elif fault == 'fit_performed': result['zero_work']['classifier_fits'] = 1
    elif fault == 'result_incomplete': result['complete'] = False
    else: result['all_input_bookends'] = False
    with pytest.raises(ValueError, match='H4_HORIZON_CLOSED_ZERO_FIT_DIAGNOSIS'):
        x._h4_horizon_design_checks(value, x.H4_HORIZON_LINEAR_DESIGN)


@pytest.mark.parametrize('fault', ['ratio', 'task_horizon', 'input_tick', 'C_new', 'C_old', 'solver_C',
    'effective_sample_claim', 'CONTROL_tuning'])
def test_h4_horizon_rejects_ratio_task_input_C_or_selection_mismatch(monkeypatch, tmp_path, fault):
    value, _, _, task, input_binding, _ = _h4_horizon_worker_fixture(monkeypatch, tmp_path)
    origin = value['regularization_origin']
    if fault == 'ratio': origin['geometric_overlap_factor'] = 47
    elif fault == 'task_horizon': task['horizon_ns'] += 300_000_000_000
    elif fault == 'input_tick': input_binding['source_bar_seconds'] = 60
    elif fault == 'C_new': origin['C_new'] = 1.
    elif fault == 'C_old': origin['C_old'] = 2.
    elif fault == 'solver_C': value['solver_config']['C'] = 1.
    elif fault == 'effective_sample_claim': origin['effective_independent_sample_size_claimed'] = True
    else: origin['CONTROL_tuning'] = True
    with pytest.raises(ValueError, match='H4_HORIZON_EXACT_DECLARED_SCALING'):
        x._h4_horizon_design_checks(value, x.H4_HORIZON_LINEAR_DESIGN)


@pytest.mark.parametrize('fault', ['C1_contract', 'old_design', 'changed_source'])
def test_h4_horizon_builder_requires_fresh_same_C_parent_not_C1_qualifier(monkeypatch, fault):
    source, old, refs = _h4_budget002_builder_fixture(monkeypatch)
    spec = _h4_budget002_spec()
    spec['solver_config'] = x._h4_linear_owner().h4_linear_solver_config(x.H4_HORIZON_LINEAR_DESIGN)
    metadata = {'linear_contract': {'solver_config': copy.deepcopy(spec['solver_config'])}}
    inputs = {k: ref('/' + k + '.npz') for k in ('feature_archive', 'state_fit_arrays', 'h4_fit_arrays')}
    inputs['linear_design'] = dict(x.H4_HORIZON_LINEAR_DESIGN)
    monkeypatch.setattr(x, '_h4_linear_inputs', lambda _: (spec, None, copy.deepcopy(inputs), copy.deepcopy(metadata), None))
    old['metadata'] = copy.deepcopy(metadata)
    old['inputs']['linear_design'] = dict(x.H4_HORIZON_LINEAR_DESIGN)
    if fault == 'C1_contract': old['metadata']['linear_contract']['solver_config']['C'] = 1.
    elif fault == 'old_design': old['inputs']['linear_design'] = dict(x.H4_LINEAR_DESIGN_002)
    else: old['source_owners'][x.SELF_PATH] = 'b' * 64
    with pytest.raises(ValueError, match='H4_LINEAR_(SAME_QUALIFIED_FUNCTION|BUDGET002_FRESH_SOURCE_AND_CONTRACT)'):
        x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_WARM_20261205_999', role='warm', source_owners=source,
            design=x.H4_HORIZON_LINEAR_DESIGN, parent=refs)


def test_h4_horizon_legacy_source_bridge_preserves_original_numerics():
    proof = x.h4_linear_source_bridge()
    assert proof['all_old_CPU_CUDA_functions_and_dispatch_preserved'] is True
    assert proof['execute_data_scoring_byteidentical'] is True
    pure = x._h4_linear_owner()
    source = (x.base.REPO / 'gx1/contracts/entry_direction_probability_reference_v1.py').read_text()
    import hashlib
    projected = pure.h4_horizon_source_projection(pure.h4_support_source_projection(pure.h4_full_prefix_source_projection(source)))
    assert hashlib.sha256(projected.encode()).hexdigest() == '0bbe49b87ff8a04e8cc65535ebe598c574ac121c77054aedfd2b806d50f410cd'


@pytest.mark.parametrize('owner', ['worker_metadata', 'pure_numeric'])
def test_h4_horizon_legacy_source_bridge_rejects_metadata_or_numeric_tampering(monkeypatch, owner):
    original = Path.read_text
    def changed(path, *args, **kwargs):
        value = original(path, *args, **kwargs)
        if owner == 'worker_metadata' and path == x.base.REPO / x.SELF_PATH:
            old = '        new_budget = design in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN,H4_FULL_PREFIX_LINEAR_DESIGN)'
            assert old in value
            return value.replace(old, '        new_budget = True', 1)
        if owner == 'pure_numeric' and path == x.base.REPO / 'gx1/contracts/entry_direction_probability_reference_v1.py':
            old = "        result = (matrix @ coef.reshape(1, -1).T + intercept.reshape(1)).reshape(-1)"
            assert old in value
            return value.replace(old, "        result = (matrix @ coef.reshape(1, -1).T - intercept.reshape(1)).reshape(-1)", 1)
        return value
    monkeypatch.setattr(Path, 'read_text', changed)
    bridge = x.h4_contribution_source_bridge if owner == 'pure_numeric' else x.h4_linear_source_bridge
    error = RuntimeError if owner == 'pure_numeric' else ValueError
    pattern = ('H4_FULL_PREFIX_SOURCE_' if owner == 'pure_numeric' else
        'H4_(LINEAR_(SOURCE|WARNING_PURE|BUDGET002)|HORIZON_SOURCE|FULL_PREFIX_SOURCE)_')
    with pytest.raises(error, match=pattern):
        bridge()

# END GX1 H4 HORIZON REGULARIZATION WORKER TESTS 20261205


# BEGIN GX1 FROZEN H4 SUPPORT SIGNAL WORKER TESTS 20261205

def _support_signal_builder_fixture(monkeypatch, tmp_path):
    dependency_spec, original, witnesses = _dependency_builder_fixture(monkeypatch, tmp_path)
    original['limits'] = {'view_rows': 70579, 'view_batches': 736}
    original.update(training_authorized=False, TEST_read_allowed=False,
        model_or_threshold_selection_authorized=False,
        Entry_Exit_broker_orders_spending_promotion_authority=False, M1_used=False, GC_used=False)
    policy = json.loads(x.base.POLICY.read_text()); work = policy['current_work'][x.WORK_KEY]
    design = ref(tmp_path / 'SUPPORT_SIGNAL_DESIGN.json')
    monkeypatch.setattr(x, 'H4_SUPPORT_SIGNAL_DESIGN', design)
    work['next_H4_support_signal'] = {'design': design}
    work['next_H4_dependency'].update(plan=ref('/dependency_plan.json'), result=ref('/dependency_result.json'),
        stage='dependency_stage')
    gate = {k: ref('/dependency_' + k + '.json') for k in ('plan', 'claim', 'result', 'terminal')}
    gate.update({label + '_backup': {k: ref('/dependency_' + label + '_' + k + '.json')
        for k in ('receipt', 'manifest')} for label in ('SOURCE', 'FINAL')})
    policy['dependency_stage'] = gate
    review_ref = ref('/previous_negative_review.json')
    work['next_H4_horizon_regularization'] = {'final_review': review_ref}
    work['long_term_edge_goal'] = {'training_authorized': False, 'TEST_authorized': False}
    policy_path = x.base.POLICY
    def persist():
        policy_path.write_text(json.dumps(policy))
    persist()
    spec = {'dependency_plan': gate['plan'], 'dependency_result': gate['result'],
        'training_authorized': False, 'TEST_authorized': False, 'feature_selection': False,
        'threshold_or_model_selection': False, 'original_dependency_design': dict(x.H4_DEPENDENCY_DESIGN),
        'input_binding': original['inputs']['input_binding'], 'task_contract': original['inputs']['task_contract'],
        'normalization': original['inputs']['normalization'], 'prior': original['inputs']['h4_fit_class_prior'],
        'lineage_contract_sha256': original['metadata']['lineage_contract_sha256'],
        'payload_keys': copy.deepcopy(original['payload_keys']),
        'physical_decode_budget': copy.deepcopy(original['physical_decode_budget']),
        'execution': copy.deepcopy(original['execution']), 'view_rows': 70579, 'view_batches': 736,
        'previous_goal_review': review_ref, 'data_semantics_audit': ref('/same_data_semantics_audit.json')}
    review = {'goal_scope_complete': True, 'working_correction_found': False,
        'TEST_accessed': False, 'candidate_count': 1}
    previous_read = x.base.read
    def read(binding):
        if binding == design: return spec
        if binding == review_ref: return review
        return previous_read(binding)
    monkeypatch.setattr(x.base, 'read', read)
    return spec, original, witnesses, policy, review, persist


def test_h4_support_signal_builder_preserves_exact_parents_payload_budget_and_closed_authority(monkeypatch, tmp_path):
    spec, original, witnesses, policy, _, _ = _support_signal_builder_fixture(monkeypatch, tmp_path)
    before = copy.deepcopy(policy); name = 'H4_FROZEN_SUPPORT_SIGNAL_20261205_999'
    plan = x.build_h4_support_signal_plan(name=name, source_owners={})
    assert plan['kind'] == plan['profile'] == x.H4_SUPPORT_SIGNAL_KIND
    assert plan['name'] == name and plan['stage'] == name.lower() and plan['output_root'] == str(tmp_path / name)
    assert plan['payload_keys'] == list(x.H4_CONTRIBUTION_PAYLOADS) and len(plan['payload_keys']) == 7
    assert plan['physical_decode_budget'] == {'archive_opens': 8, 'array_decodes': 78}
    assert plan['limits'] == original['limits'] == {'view_rows': 70579, 'view_batches': 736}
    assert plan['execution'] == original['execution']
    assert plan['inputs']['support_signal_design'] == x.H4_SUPPORT_SIGNAL_DESIGN
    assert plan['inputs']['dependency_design'] == x.H4_DEPENDENCY_DESIGN
    assert plan['inputs']['dependency_plan'] == spec['dependency_plan']
    assert plan['inputs']['dependency_result'] == spec['dependency_result']
    assert plan['inputs']['previous_goal_review'] == spec['previous_goal_review']
    assert plan['inputs']['data_semantics_audit'] == spec['data_semantics_audit']
    assert set(plan['parents']) == {'contribution', 'dependency'}
    for parent in plan['parents'].values(): assert set(parent) == set(x.ancestry.PARENT_KEYS)
    assert len(witnesses) == 2 and policy == before
    assert all(plan[k] is False for k in ('training_authorized', 'TEST_read_allowed',
        'model_or_threshold_selection_authorized', 'Entry_Exit_broker_orders_spending_promotion_authority', 'M1_used', 'GC_used'))


@pytest.mark.parametrize('fault', ['node_design', 'dependency_plan', 'dependency_result', 'training_authorized',
    'TEST_authorized', 'feature_selection', 'threshold_or_model_selection', 'goal_training', 'goal_TEST'])
def test_h4_support_signal_builder_rejects_unadopted_design_parent_or_authority(monkeypatch, tmp_path, fault):
    spec, _, _, policy, _, persist = _support_signal_builder_fixture(monkeypatch, tmp_path)
    work = policy['current_work'][x.WORK_KEY]
    if fault == 'node_design': work['next_H4_support_signal']['design'] = ref('/wrong_design.json')
    elif fault.startswith('goal_'):
        work['long_term_edge_goal']['training_authorized' if fault == 'goal_training' else 'TEST_authorized'] = True
    elif fault in ('dependency_plan', 'dependency_result'): spec[fault] = ref('/wrong_parent.json')
    else: spec[fault] = True
    persist()
    with pytest.raises(ValueError, match='H4_SUPPORT_SIGNAL_ADOPTED_DESIGN'):
        x.build_h4_support_signal_plan(name='H4_FROZEN_SUPPORT_SIGNAL_20261205_999', source_owners={})


@pytest.mark.parametrize('fault', ['original_dependency_design', 'input_binding', 'task_contract', 'normalization',
    'prior', 'lineage_contract_sha256', 'payload_keys', 'archive_opens', 'array_decodes', 'execution', 'view_rows', 'view_batches'])
def test_h4_support_signal_builder_rejects_changed_bound_inputs_prior_or_budget(monkeypatch, tmp_path, fault):
    spec, _, _, _, _, _ = _support_signal_builder_fixture(monkeypatch, tmp_path)
    if fault in ('archive_opens', 'array_decodes'): spec['physical_decode_budget'][fault] += 1
    elif fault == 'execution': spec[fault]['internal_seconds'] += 1
    elif fault in ('view_rows', 'view_batches'): spec[fault] += 1
    elif fault == 'payload_keys': spec[fault] = spec[fault][:-1]
    elif fault == 'lineage_contract_sha256': spec[fault] = 'e' * 64
    else: spec[fault] = ref('/changed_input.json')
    with pytest.raises(ValueError, match='H4_SUPPORT_SIGNAL_SAME_FROZEN_DATA_BUDGET'):
        x.build_h4_support_signal_plan(name='H4_FROZEN_SUPPORT_SIGNAL_20261205_999', source_owners={})


@pytest.mark.parametrize('fault', ['binding', 'goal_scope_complete', 'working_correction_found',
    'TEST_accessed', 'candidate_count', 'bool_candidate_count'])
def test_h4_support_signal_builder_requires_exact_previous_negative_review(monkeypatch, tmp_path, fault):
    spec, _, _, _, review, _ = _support_signal_builder_fixture(monkeypatch, tmp_path)
    if fault == 'binding': spec['previous_goal_review'] = ref('/unadopted_review.json')
    elif fault == 'candidate_count': review['candidate_count'] = 2
    elif fault == 'bool_candidate_count': review['candidate_count'] = True
    elif fault == 'goal_scope_complete': review[fault] = False
    else: review[fault] = True
    with pytest.raises(ValueError, match='H4_SUPPORT_SIGNAL_PREVIOUS_NEGATIVE_REVIEW'):
        x.build_h4_support_signal_plan(name='H4_FROZEN_SUPPORT_SIGNAL_20261205_999', source_owners={})


def _support_signal_inspect_fixture(monkeypatch, tmp_path):
    path, binding, plan, calls = _dependency_inspect_fixture(monkeypatch, tmp_path)
    name = 'H4_FROZEN_SUPPORT_SIGNAL_20261205_999'
    path = tmp_path / (name + '_PLAN.json'); binding['path'] = str(path)
    plan.update(name=name, kind=x.H4_SUPPORT_SIGNAL_KIND, profile=x.H4_SUPPORT_SIGNAL_KIND,
        output_root=str(tmp_path / name))
    def wrong_builder(**_): raise AssertionError('support signal inspection selected a historical builder')
    monkeypatch.setattr(x, 'build_h4_dependency_plan', wrong_builder)
    monkeypatch.setattr(x, 'build_h4_support_signal_plan', lambda **_: copy.deepcopy(plan))
    return path, binding, plan, calls


def test_h4_support_signal_inspect_uses_own_canonical_builder_without_output(monkeypatch, tmp_path):
    path, binding, plan, calls = _support_signal_inspect_fixture(monkeypatch, tmp_path)
    assert x.inspect_h4_contribution(path, binding['sha256'], admitted=False)[0] is plan
    assert calls == [(binding, False)] and not Path(plan['output_root']).exists()


@pytest.mark.parametrize('fault', ['canonical', 'fresh_output', 'kind_profile', 'extra_payload', 'duplicate_payload'])
def test_h4_support_signal_inspect_rejects_changed_metadata_or_reused_output(monkeypatch, tmp_path, fault):
    path, binding, plan, _ = _support_signal_inspect_fixture(monkeypatch, tmp_path)
    if fault == 'canonical': monkeypatch.setattr(x, 'build_h4_support_signal_plan', lambda **_: {**plan, 'changed': True})
    elif fault == 'fresh_output': Path(plan['output_root']).mkdir()
    elif fault == 'kind_profile': plan['profile'] = x.H4_DEPENDENCY_KIND
    elif fault == 'extra_payload': plan['inputs']['unbound'] = ref('/unbound.npz')
    else: plan['inputs']['h4_fit_arrays'] = dict(plan['inputs']['feature_archive'])
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_(CANONICAL_METADATA|FRESH_SOURCE_PLAN|SEVEN_PAYLOADS)'):
        x.inspect_h4_contribution(path, binding['sha256'], admitted=False)


@pytest.mark.parametrize('admitted', [False, True])
def test_h4_support_signal_gate_requires_own_source_qualification_scope(monkeypatch, admitted):
    plan, binding, policy = _contribution_gate_fixture(monkeypatch, admitted)
    plan['kind'] = x.H4_SUPPORT_SIGNAL_KIND
    scopes = x.base.read(policy['probe']['source_qualification'])['source_owner_scopes']
    scopes[x.H4_SUPPORT_SIGNAL_KIND] = scopes.pop(x.H4_CONTRIBUTION_KIND)
    x._h4_contribution_gate(policy, plan, binding, admitted)
    scopes[x.H4_DEPENDENCY_KIND] = scopes.pop(x.H4_SUPPORT_SIGNAL_KIND)
    with pytest.raises(ValueError, match='H4_CONTRIBUTION_QUALIFIED_SCOPE'):
        x._h4_contribution_gate(policy, plan, binding, admitted)


def test_h4_support_signal_execute_passes_original_availability_and_reports_both_once(monkeypatch, tmp_path):
    from gx1.models import native_m5_price_path_research_v1 as views
    targets = {slot: {'issue_ns': np.arange(4, dtype=np.int64), 'source_rows': np.arange(4, dtype=np.int64),
        'preference_class': np.array([0, 1, 2, -1], np.int64),
        'preference_mask': np.array([True, True, True, False]),
        'preference_available_ns': np.array([offset + 1, offset + 2, offset + 3, -1], np.int64)}
        for slot, offset in (('fit', 100), ('score', 200))}
    saved = {'issue_ns': np.arange(4, dtype=np.int64), 'source_rows': np.arange(4, dtype=np.int64),
        'h4_preference_prediction_valid': np.ones((4, 1), bool),
        'h4_preference_component_logits': np.zeros((4, 2), np.float32)}
    plan = {'kind': x.H4_SUPPORT_SIGNAL_KIND,
        'inputs': {k: ref('/' + k + ('.npz' if k.endswith(('arrays', 'predictions')) else '.json')) for k in
            ('linear_state_metadata', 'linear_state_arrays', 'linear_result', 'linear_FIT_predictions', 'linear_CONTROL_predictions')},
        'metadata': {'linear_contract': {}, 'lineage_contract_sha256': 'b' * 64},
        'limits': {'linear_state_archive_loads': 1, 'frozen_prediction_packet_loads': 2,
            'frozen_prediction_arrays_decoded': 8}}
    monkeypatch.setattr(x.base, 'read', lambda b: {'state_header': {}, 'array_headers': {}} if
        b['path'] == '/linear_state_metadata.json' else {p + '_prediction': {'array_headers': {}} for p in ('FIT', 'CONTROL')})
    monkeypatch.setattr(x, 'decode_npz', lambda b, h: {} if b['path'] == '/linear_state_arrays.npz' else saved)
    reports, publications, providers = [], [], []; provider = object()
    def reporter(matrix, state, **kwargs):
        target = targets[('fit', 'score')[len(reports)]]
        assert kwargs['preference_available_ns_i64'] is target['preference_available_ns']
        assert kwargs['preference_mask_bool'] is target['preference_mask']
        reports.append(kwargs['preference_available_ns_i64'].copy())
        return {'synthetic_support_signal': True}
    def forbidden(*args, **kwargs): raise AssertionError('support signal run called a historical report or fit')
    pure = SimpleNamespace(require_h4_linear_state=lambda *a, **k: None,
        frozen_h4_linear_support_signal_report=reporter,
        frozen_h4_linear_dependency_report=forbidden, frozen_h4_linear_contribution_report=forbidden,
        fit_h4_linear_reference=forbidden)
    monkeypatch.setattr(x, '_h4_linear_owner', lambda: pure)
    monkeypatch.setattr(views, 'flat_column_lineage', lambda: {'contract_sha256': 'b' * 64})
    def context(plan, slot, counts, shared_provider=None):
        providers.append(shared_provider); return {'provider': provider, 'rows': 4}, targets[slot], None
    monkeypatch.setattr(x, '_h4_linear_context', context)
    monkeypatch.setattr(x, '_h4_linear_matrix', lambda *a, **k: np.zeros((4, 2), np.float64))
    def publish(root, name, report): publications.append(name); return ref(root / name)
    monkeypatch.setattr(x.base, 'publish_json', publish)
    result = x._h4_contribution_execute(plan, tmp_path)
    assert publications == ['FIT_SUPPORT_SIGNAL.json', 'CONTROL_SUPPORT_SIGNAL.json']
    assert len(reports) == 2 and providers == [None, provider] and result['counts'] == plan['limits']
    assert all(v == 0 for v in result['zero_work'].values()) and list(tmp_path.iterdir()) == []


def test_h4_support_signal_dispatch_selects_existing_no_claim_preflight_route(monkeypatch, tmp_path, capsys):
    import sys
    path = tmp_path / 'support_PLAN.json'; calls = []
    monkeypatch.setattr(sys, 'argv', ['worker', '--plan-json', str(path), '--plan-sha256', 'a' * 64, '--preflight'])
    monkeypatch.setattr(x.base, 'read', lambda _: {'kind': x.H4_SUPPORT_SIGNAL_KIND, 'profile': x.H4_SUPPORT_SIGNAL_KIND})
    def run(path, sha, *, preflight):
        calls.append((path, sha, preflight)); return {'status': 'PREFLIGHT_PASS_NO_CLAIM'}
    monkeypatch.setattr(x, 'run_h4_contribution', run)
    assert x._dispatch_h4_contribution_main() is True
    assert calls == [(path, 'a' * 64, True)]
    assert json.loads(capsys.readouterr().out)['status'] == 'PREFLIGHT_PASS_NO_CLAIM'
    assert list(tmp_path.iterdir()) == []

# END GX1 FROZEN H4 SUPPORT SIGNAL WORKER TESTS 20261205


def test_h4_support_signal_new_current_refs_are_bound_after_historical_parent_witness(monkeypatch, tmp_path):
    spec, _, _, _, _, _ = _support_signal_builder_fixture(monkeypatch, tmp_path)
    fresh_keys = {'support_signal_design', 'previous_goal_review', 'data_semantics_audit'}
    witnessed, reads = [], []
    original_read = x.base.read
    def read(binding):
        reads.append(dict(binding)); return original_read(binding)
    monkeypatch.setattr(x.base, 'read', read)
    def historical_witness(inputs, parents, documents, policy):
        assert fresh_keys.isdisjoint(inputs) and fresh_keys.isdisjoint(documents)
        assert 'contribution' in parents
        witnessed.append(set(parents))
    monkeypatch.setattr(x, 'parent_metadata_witness', historical_witness)
    plan = x.build_h4_support_signal_plan(name='H4_FROZEN_SUPPORT_SIGNAL_20261205_999', source_owners={})
    assert witnessed == [{'contribution'}, {'contribution', 'dependency'}]
    assert plan['inputs']['support_signal_design'] == x.H4_SUPPORT_SIGNAL_DESIGN
    assert plan['inputs']['previous_goal_review'] == spec['previous_goal_review']
    assert plan['inputs']['data_semantics_audit'] == spec['data_semantics_audit']
    assert spec['previous_goal_review'] in reads and spec['data_semantics_audit'] in reads


# BEGIN GX1 FULL PREFIX CACHED H4 LINEAR WORKER TESTS 20261205

def _fullprefix_target(n=4, year=2021):
    lo = int(np.datetime64(str(year)+'-01-01', 'ns').astype(np.int64))
    hi = int(np.datetime64(str(year+1)+'-01-01', 'ns').astype(np.int64))
    issue = lo + np.arange(n, dtype=np.int64)*300_000_000_000
    labels = np.arange(n, dtype=np.int64)%4; labels[labels == 3] = -1
    known = labels >= 0
    target = {'issue_ns': issue, 'source_rows': np.arange(n, dtype=np.int64),
        'preference_class': labels, 'preference_mask': known,
        'preference_available_ns': np.where(known, issue+240*60_000_000_000, -1)}
    axis = {'rows': n, 'known_rows': int(known.sum()), 'unknown_rows': int((~known).sum()),
        'class_counts': np.bincount(labels[known], minlength=3).tolist(), 'lower_ns': lo, 'upper_ns': hi,
        'issue_ns_sha256': x.base.digest(issue), 'source_rows_sha256': x.base.digest(target['source_rows'])}
    return target, axis


def _fullprefix_metadata_fixture(monkeypatch, tmp_path):
    from gx1.models import native_m5_price_path_research_v1 as views
    view = views.contract(); _, fit = _fullprefix_target(); _, score = _fullprefix_target(year=2022)
    keys = ('fold_manifest', 'features_result', 'normalization', 'input_binding', 'task_contract',
        'h4_fit_certificate', 'h4_fit_class_prior', 'h4_fit_arrays', 'h4_full_axis_proof')
    inputs = {k: ref('/synthetic_'+k+('.npz' if k == 'h4_fit_arrays' else '.json')) for k in keys}
    flats = {k: ref('/synthetic_'+k+'_flat.npy') for k in ('fit', 'score')}
    qualification_ref = ref('/synthetic_cache_qualification.json')
    axes = {k: {name: a[name] for name in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')}
        for k, a in (('fit', fit), ('score', score))}
    norm = {'contract_sha256': 'b'*64, 'execution_profile': view['profile_binding']}
    identity = {'inputs': {'old_fold_manifest': inputs['fold_manifest']}, 'populations': axes,
        'normalization_sha256': norm['contract_sha256'], 'view_contract_sha256': view['contract_sha256'],
        'target_contract_sha256': 'OLD_TARGET_NOT_NEW_H4', 'head_profile_sha256': 'OLD_HEAD'}
    qualification = {'identity': copy.deepcopy(identity), 'full_population_checked': True,
        'populations': {k: {'shape': [a['rows'], 6264], 'dtype': '<f4', 'flat_array_sha256': 'c'*64}
            for k, a in (('fit', fit), ('score', score))}}
    coverage = copy.deepcopy(view['history_loss'])
    feature = {'identity': copy.deepcopy(identity), 'feature_qualification': qualification_ref,
        'coverage': coverage, 'full_native_equal_information_claim': False,
        'view_bindings': {k: {'flat': v} for k, v in flats.items()}}
    spec = {'schema_version': 'gx1_H4_full_prefix_linear_design_v1',
        'status': 'ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION', 'profile': 'h4_linear_cpu',
        'model_function': 'linear_h4_factored_preference', 'input_view': view,
        'input_view_owner': ref('/synthetic_view_owner.py'),
        'solver_config': x._h4_linear_owner().h4_linear_solver_config(x.H4_FULL_PREFIX_LINEAR_DESIGN),
        'execution': copy.deepcopy(x.EXECUTION), 'fresh_INITIAL_and_mechanics_required': True,
        'full_native_equal_information_claim': False, 'scientific_execution_ceiling_origin': x.H4_HORIZON_LINEAR_DESIGN,
        'scientific_execution_ceiling': {**x.EXECUTION, 'internal_seconds': 4479},
        'cache_feature_result': inputs['features_result'], 'cache_feature_qualification': qualification_ref,
        'fold_manifest': inputs['fold_manifest'], 'flat_bindings': flats, 'cached_input_coverage': coverage,
        'cached_input_reuse': ref('/synthetic_cache_reuse.json'), 'binding_clarification': ref('/synthetic_clarification.json'),
        'FIT': fit, 'SCORE': score, 'reporting': {'quantiles': [0., .5, 1.]}}
    for key in ('execution_authorized', 'training_authorized', 'TEST_authorized', 'M1_authorized',
        'GC_or_external_macro_authorized', 'Entry_Exit_broker_orders_spending_promotion_authorized'): spec[key] = False
    for key, source in (('normalization', 'normalization'), ('input_binding', 'input_binding'),
        ('task_contract', 'task_contract'), ('fit_target_certificate', 'h4_fit_certificate'),
        ('fit_class_prior', 'h4_fit_class_prior'), ('fit_arrays', 'h4_fit_arrays'), ('full_axis_proof', 'h4_full_axis_proof')):
        spec[key] = inputs[source]
    docs = {value['path']: {'contract_sha256': 'd'*64} for value in inputs.values()}
    docs.update({x.H4_FULL_PREFIX_LINEAR_DESIGN['path']: spec,
        x.H4_HORIZON_LINEAR_DESIGN['path']: {'scientific_execution': copy.deepcopy(spec['scientific_execution_ceiling'])},
        qualification_ref['path']: qualification, inputs['features_result']['path']: feature,
        inputs['fold_manifest']['path']: axes, inputs['normalization']['path']: norm,
        spec['cached_input_reuse']['path']: {'flat_bindings': flats, 'normalization': inputs['normalization'],
            'input_binding': inputs['input_binding'], 'view': view, 'all30original_view_function_class_bodies_byteexact': True}})
    policy = {'current_work': {x.WORK_KEY: {'next_H4_full_prefix_preparation': {
        'design': dict(x.H4_FULL_PREFIX_LINEAR_DESIGN), 'source_data_resource_preparation_authorized': True,
        'new_candidate_fit_authorized': False, 'training_authorized': False}}}}
    policy_path = tmp_path/'policy.json'; policy_path.write_text(json.dumps(policy)); monkeypatch.setattr(x.base, 'POLICY', policy_path)
    monkeypatch.setattr(x.base, 'read', lambda binding: docs[binding['path']])
    monkeypatch.setattr(x.base, 'ref', lambda path: ref(path))
    args = {'inputs': inputs, 'parents': {}, 'architecture': {}}
    facts = {'FIT_rows': fit['rows'], 'known_rows': fit['known_rows'], 'unknown_rows': fit['unknown_rows'],
        'class_counts': fit['class_counts'], 'fit_cutoff_ns': fit['upper_ns'],
        'FIT_issue_ns_sha256': fit['issue_ns_sha256'], 'FIT_source_rows_sha256': fit['source_rows_sha256']}
    monkeypatch.setattr(x, 'h4_qualification_inputs', lambda: copy.deepcopy(args))
    monkeypatch.setattr(x, 'h4_qualification_metadata', lambda *a: facts)
    witnessed = []
    def witness(bound, parents, documents, policy):
        assert {'linear_design', 'cache_reuse_review', 'full_prefix_clarification'}.isdisjoint(bound)
        assert {'fit_flat', 'score_flat', 'cached_feature_qualification'} <= set(bound)
        witnessed.append(set(bound))
    monkeypatch.setattr(x, 'parent_metadata_witness', witness)
    return spec, docs, qualification, feature, policy, witnessed


def test_h4_fullprefix_inputs_bind_only_canonical_full_year_cache_and_own_H4_task(monkeypatch, tmp_path):
    spec, docs, qualification, feature, policy, witnessed = _fullprefix_metadata_fixture(monkeypatch, tmp_path)
    before = copy.deepcopy((spec, qualification, feature, policy))
    actual, args, inputs, metadata, fold = x._h4_fullprefix_inputs(x.H4_FULL_PREFIX_LINEAR_DESIGN)
    assert actual is spec and metadata['feature_width'] == 6264 and metadata['cached_flat_input_function'] is True
    assert metadata['linear_contract']['solver_config']['C'] == 1./48
    assert inputs['fit_flat'] == spec['flat_bindings']['fit'] and inputs['score_flat'] == spec['flat_bindings']['score']
    assert inputs['linear_design'] == x.H4_FULL_PREFIX_LINEAR_DESIGN and len(witnessed) == 1
    assert metadata['linear_contract']['task_contract_sha256'] != qualification['identity']['target_contract_sha256']
    assert (spec, qualification, feature, policy) == before


@pytest.mark.parametrize('fault', ['norm', 'view', 'profile', 'axis', 'shape', 'dtype', 'flat_ref',
    'coverage', 'own_prior', 'reuse_proof', 'execution_authority', 'TEST_authority', 'ceiling'])
def test_h4_fullprefix_inputs_reject_metadata_input_or_authority_drift(monkeypatch, tmp_path, fault):
    spec, docs, qualification, feature, _, _ = _fullprefix_metadata_fixture(monkeypatch, tmp_path)
    if fault == 'norm': qualification['identity']['normalization_sha256'] = '0'*64
    elif fault == 'view': qualification['identity']['view_contract_sha256'] = '0'*64
    elif fault == 'profile': spec['input_view']['profile_binding']['name'] = 'wrong_profile'
    elif fault == 'axis': qualification['identity']['populations']['score']['source_rows_sha256'] = '0'*64
    elif fault == 'shape': qualification['populations']['fit']['shape'][1] = 6263
    elif fault == 'dtype': qualification['populations']['fit']['dtype'] = '<f8'
    elif fault == 'flat_ref': spec['flat_bindings']['fit'] = ref('/wrong.npy')
    elif fault == 'coverage': spec['cached_input_coverage'] = {}
    elif fault == 'own_prior': spec['fit_class_prior'] = ref('/wrong_prior.json')
    elif fault == 'reuse_proof': docs[spec['cached_input_reuse']['path']]['all30original_view_function_class_bodies_byteexact'] = False
    elif fault == 'execution_authority': spec['execution_authorized'] = True
    elif fault == 'TEST_authority': spec['TEST_authorized'] = True
    else: spec['scientific_execution_ceiling']['internal_seconds'] += 1
    with pytest.raises(ValueError, match='H4_FULL_PREFIX_'):
        x._h4_fullprefix_inputs(x.H4_FULL_PREFIX_LINEAR_DESIGN)


def _fullprefix_matrix_fixture(monkeypatch, tmp_path, *, dtype=np.float32, shape=(4, 6264)):
    import hashlib
    flat = np.arange(np.prod(shape), dtype=dtype).reshape(shape)/np.asarray(16, dtype=dtype)
    path = tmp_path/'synthetic_flat.npy'; np.save(path, flat)
    binding = x.base.ref(path)
    qualification = {'populations': {'fit': {'shape': list(shape), 'flat_array_sha256': hashlib.sha256(flat.tobytes()).hexdigest()}}}
    plan = {'inputs': {'fit_flat': binding, 'cached_feature_qualification': ref('/synthetic_q.json')},
        'metadata': {'feature_width': 6264}, 'payload_stat': {'fit_flat': x.payload_stat(binding)}}
    monkeypatch.setattr(x.base, 'read', lambda _: qualification)
    return plan, {'cached_population': 'fit', 'rows': 4}, flat, qualification


@pytest.mark.parametrize('selection', ['full', 'subset'])
def test_h4_fullprefix_matrix_uses_readonly_memmap_exact_F32_to_F64_and_closes_mapping(monkeypatch, tmp_path, selection):
    plan, ctx, flat, _ = _fullprefix_matrix_fixture(monkeypatch, tmp_path)
    original = np.load; opened = []
    def load(*args, **kwargs):
        assert kwargs == {'mmap_mode': 'r', 'allow_pickle': False}
        value = original(*args, **kwargs); opened.append(value); return value
    monkeypatch.setattr(np, 'load', load)
    take = np.arange(4, dtype=np.int64) if selection == 'full' else np.array([3, 1], np.int64)
    counts = dict.fromkeys(x._h4_fullprefix_limits('initial'), 0)
    matrix = x._h4_fullprefix_matrix(plan, ctx, take, counts)
    assert matrix.dtype == np.float64 and matrix.flags.c_contiguous and np.array_equal(matrix, flat[take].astype(np.float64))
    assert len(opened) == 1 and opened[0]._mmap.closed
    assert [counts[k] for k in ('cached_F32_matrix_loads', 'cached_F32_array_SHA_checks', 'cached_flat_rows_selected')] == [1, 1, len(take)]
    assert counts['feature_cache_payload_loads'] == counts['view_batches'] == counts['view_rows'] == 0


@pytest.mark.parametrize('fault', ['file_SHA', 'array_SHA', 'F64_header', 'width', 'duplicate_take', 'take_dtype',
    'out_of_range', 'mutable_mapping', 'not_memmap', 'bookend'])
def test_h4_fullprefix_matrix_fails_closed_for_bytes_header_rows_or_mapping(monkeypatch, tmp_path, fault):
    plan, ctx, flat, qualification = _fullprefix_matrix_fixture(monkeypatch, tmp_path,
        dtype=np.float64 if fault == 'F64_header' else np.float32, shape=(4, 6263) if fault == 'width' else (4, 6264))
    take = np.arange(4, dtype=np.int64); original_load = np.load
    if fault == 'file_SHA': plan['inputs']['fit_flat']['sha256'] = '0'*64
    elif fault == 'array_SHA': qualification['populations']['fit']['flat_array_sha256'] = '0'*64
    elif fault == 'duplicate_take': take = np.array([0, 0], np.int64)
    elif fault == 'take_dtype': take = take.astype(np.int32)
    elif fault == 'out_of_range': take[-1] = 4
    elif fault == 'mutable_mapping':
        monkeypatch.setattr(np, 'load', lambda path, **kw: original_load(path, mmap_mode='r+', allow_pickle=False))
    elif fault == 'not_memmap': monkeypatch.setattr(np, 'load', lambda *a, **k: flat)
    elif fault == 'bookend': plan['payload_stat']['fit_flat']['size'] += 1
    with pytest.raises(ValueError, match='H4_FULL_PREFIX_CACHE_'):
        x._h4_fullprefix_matrix(plan, ctx, take, dict.fromkeys(x._h4_fullprefix_limits('initial'), 0))


def _fullprefix_context_fixture(monkeypatch, population):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    target, axis = _fullprefix_target(year=2021 if population == 'fit' else 2022)
    inputs = {key: ref('/synthetic_'+key+('.npz' if key.endswith('arrays') else '.json')) for key in
        ('h4_fit_arrays', 'h4_fit_certificate', 'normalization', 'score_source_arrays', 'score_source_certificate',
         'score_source_schema', 'task_contract', 'h4_fit_class_prior', 'qualified_SCORE_projection')}
    inputs['linear_design'] = dict(x.H4_FULL_PREFIX_LINEAR_DESIGN)
    cert = {'own_SCORE': True}; source = {key: np.zeros(4) for key in x.H4_SCI_SOURCE_KEYS}
    docs = {binding['path']: {} for binding in inputs.values()}
    docs.update({inputs['linear_design']['path']: {'FIT': axis, 'SCORE': axis},
        inputs['normalization']['path']: {'contract_sha256': 'n'},
        inputs['h4_fit_certificate']['path']: {'array_headers': {'five_fields': True}},
        inputs['score_source_certificate']['path']: {'array_headers': {'original_inventory': True}},
        inputs['qualified_SCORE_projection']['path']: {'SCORE_target_certificate': cert}})
    monkeypatch.setattr(x.base, 'read', lambda binding: docs[binding['path']])
    calls = []
    def decode(binding, headers):
        assert binding == inputs['h4_fit_arrays'] and headers == {'five_fields': True}
        calls.append('FIT5'); return target
    def read_source(binding, headers, keys):
        assert binding == inputs['score_source_arrays'] and keys == x.H4_SCI_SOURCE_KEYS and len(keys) == 15
        calls.append('SCORE15'); return source
    def project(**kwargs):
        assert set(kwargs['source_arrays']) == set(x.RELATIVE_SOURCE_KEYS)
        assert kwargs['source_certificate_ref'] == inputs['score_source_certificate']
        assert kwargs['source_schema_ref'] == inputs['score_source_schema']
        assert kwargs['max_rows'] == axis['rows'] and kwargs['expected_known_rows'] == axis['known_rows']
        calls.append('PROJECT'); return target, cert
    monkeypatch.setattr(x, 'decode_npz', decode); monkeypatch.setattr(x, '_h4_scientific_views', read_source)
    monkeypatch.setattr(evidence, 'project_h4_preference_score_targets', project)
    return {'inputs': inputs, 'metadata': {'input_normalization_sha256': 'n'}}, target, axis, docs, calls


@pytest.mark.parametrize('population', ['fit', 'score'])
def test_h4_fullprefix_context_joins_FIT5_or_inline_SCORE15_with_unknowns_and_no_provider(monkeypatch, population):
    plan, target, _, _, calls = _fullprefix_context_fixture(monkeypatch, population)
    counts = dict.fromkeys(x._h4_fullprefix_limits('initial'), 0)
    ctx, actual, active = x._h4_fullprefix_context(plan, population, counts)
    assert actual is target and active.tolist() == [0, 1, 2]
    assert ctx['provider'] is None and ctx['raw_provider_used'] is False
    assert calls == (['FIT5'] if population == 'fit' else ['SCORE15', 'PROJECT'])
    assert counts['cached_H4_arrays_decoded'] == (5 if population == 'fit' else 0)
    assert counts['SCORE_source_arrays_decoded'] == (15 if population == 'score' else 0)
    assert counts['feature_cache_payload_loads'] == counts['parent_target_archive_loads'] == 0


@pytest.mark.parametrize('fault', ['unknown_label', 'unknown_available', 'class_dtype', 'mask_dtype', 'late_maturity',
    'source_axis', 'extra_field', 'norm', 'provider', 'certificate'])
def test_h4_fullprefix_context_rejects_unknown_type_maturity_or_join_drift(monkeypatch, fault):
    plan, target, axis, docs, _ = _fullprefix_context_fixture(monkeypatch, 'score')
    if fault == 'unknown_label': target['preference_class'][-1] = 0
    elif fault == 'unknown_available': target['preference_available_ns'][-1] = target['issue_ns'][-1]
    elif fault == 'class_dtype': target['preference_class'] = target['preference_class'].astype(np.int32)
    elif fault == 'mask_dtype': target['preference_mask'] = target['preference_mask'].astype(np.int8)
    elif fault == 'late_maturity': target['preference_available_ns'][0] = axis['upper_ns']
    elif fault == 'source_axis': axis['source_rows_sha256'] = '0'*64
    elif fault == 'extra_field': target['unexpected'] = np.zeros(4, np.int64)
    elif fault == 'norm': plan['metadata']['input_normalization_sha256'] = 'wrong'
    elif fault == 'certificate': docs[plan['inputs']['qualified_SCORE_projection']['path']]['SCORE_target_certificate'] = {'other': True}
    with pytest.raises(ValueError, match='H4_(FULL_PREFIX|TEMPORAL)_'):
        x._h4_fullprefix_context(plan, 'score', dict.fromkeys(x._h4_fullprefix_limits('initial'), 0),
            shared_provider=object() if fault == 'provider' else None)


def _fullprefix_memory_fixture(monkeypatch):
    matrix = np.arange(12, dtype=np.float64).reshape(4, 3); target, _ = _fullprefix_target()
    expected = {'base_F64_matrix_bytes': 96, 'event_F64_copy_bytes': 72, 'side_F64_copy_bytes': 48,
        'matrix_and_transition_copy_bytes': 216}
    monkeypatch.setattr(x.base, 'read', lambda _: {'INITIAL_memory_probe': expected})
    snapshots = []
    def snapshot():
        value = {'cgroup': '/synthetic', 'memory_max': 1024, 'swap_max': 0, 'swap_current': 0,
            'events': {'max': 0, 'oom': 0, 'oom_kill': 0}, 'memory_current': 0, 'memory_peak': 0}
        snapshots.append(value); return value
    monkeypatch.setattr(x, '_h4_fullprefix_memory_snapshot', snapshot)
    return {'inputs': {'linear_design': x.H4_FULL_PREFIX_LINEAR_DESIGN}}, matrix, target, expected, snapshots


def test_h4_fullprefix_NOFIT_memory_probe_preserves_event_to_side_copy_lifetime_and_storage(monkeypatch):
    plan, matrix, target, _, snapshots = _fullprefix_memory_fixture(monkeypatch)
    counts = {'resource_selected_row_allocations': 0, 'NOFIT_memory_probe_calls': 0}
    result = x._h4_fullprefix_memory_probe(plan, matrix, target, counts)
    live = result['selected_row_copy_lifetimes']
    assert [(v['rows'], v['prior_selected_copy_live_bytes'], v['matrix_plus_selected_live_bytes']) for v in live] == [(3, 0, 168), (2, 72, 216)]
    assert all(v['sklearn_validation_shares_identical_storage'] for v in live)
    assert len(snapshots) == 4 and counts == {'resource_selected_row_allocations': 2, 'NOFIT_memory_probe_calls': 1}
    assert result['classifier_fits'] == 0 and result['optimizer_runtime_or_convergence_qualified'] is False
    assert result['cgroup_file_cache_not_assumed_released'] is True and result['selected_copies_explicitly_released'] is True


@pytest.mark.parametrize('fault', ['validator_copy', 'expected_bytes', 'cap_event', 'swap_growth'])
def test_h4_fullprefix_NOFIT_memory_probe_rejects_hidden_copy_or_resource_drift(monkeypatch, fault):
    plan, matrix, target, expected, _ = _fullprefix_memory_fixture(monkeypatch)
    if fault == 'validator_copy':
        import sklearn.utils.validation
        original = sklearn.utils.validation.check_array
        monkeypatch.setattr(sklearn.utils.validation, 'check_array', lambda *a, **k: original(*a, **k).copy())
    elif fault == 'expected_bytes': expected['event_F64_copy_bytes'] += 8
    else:
        original = x._h4_fullprefix_memory_snapshot; calls = []
        def snapshot():
            value = original(); calls.append(value)
            if len(calls) == 4:
                if fault == 'cap_event': value['events']['max'] = 1
                else: value['swap_current'] = 1
            return value
        monkeypatch.setattr(x, '_h4_fullprefix_memory_snapshot', snapshot)
    with pytest.raises(ValueError, match='H4_FULL_PREFIX_(SKLEARN|EXACT_COPY|NO_MEMORY)_'):
        x._h4_fullprefix_memory_probe(plan, matrix, target, {'resource_selected_row_allocations': 0, 'NOFIT_memory_probe_calls': 0})


@pytest.mark.parametrize('operation', ['constructor', 'fit', 'pure_fit', 'optimizer', 'torch_load'])
def test_h4_fullprefix_INITIAL_runtime_forbids_every_training_or_checkpoint_entry(operation):
    from sklearn.linear_model import LogisticRegression
    plan = {'inputs': {'linear_design': x.H4_FULL_PREFIX_LINEAR_DESIGN}, 'role': 'initial'}
    with x._h4_fullprefix_runtime_scope(plan), pytest.raises(RuntimeError, match='H4_FULL_PREFIX_INITIAL_'):
        if operation == 'constructor': LogisticRegression()
        elif operation == 'fit': LogisticRegression.fit(None, None, None)
        elif operation == 'pure_fit': x._h4_linear_owner().fit_h4_linear_reference(None, None, None, contract=None)
        elif operation == 'optimizer': torch.optim.Optimizer([], {})
        else: torch.load('/synthetic_forbidden.pt')


@pytest.mark.parametrize('role', ['warm', 'scientific'])
@pytest.mark.parametrize('flags', [(False, False), (True, False), (False, True)])
def test_h4_fullprefix_fit_scope_does_not_inherit_consumed_or_partial_training_authority(role, flags):
    plan = {'inputs': {'linear_design': x.H4_FULL_PREFIX_LINEAR_DESIGN}, 'role': role}
    policy = {'training_enabled': True, 'native_training_enabled': True, 'current_work': {x.WORK_KEY: {
        'next_H4_full_prefix_preparation': dict(zip(('new_candidate_fit_authorized', 'training_authorized'), flags))}}}
    with pytest.raises(ValueError, match='H4_FULL_PREFIX_NEW_FIT_SCOPE_NOT_OPEN'):
        x._h4_linear_gate(policy, plan, ref('/synthetic_plan.json'), True)


@pytest.mark.parametrize('role,loads,predictions,fits', [('initial', 2, 141460, 0), ('warm', 1, 220, 2),
    ('cold', 1, 110, 0), ('scientific', 2, 141460, 2)])
def test_h4_fullprefix_role_limits_preserve_zero_provider_and_exact_payload_work(role, loads, predictions, fits):
    limits = x._h4_fullprefix_limits(role)
    assert limits['classifier_fits'] == fits and limits['cached_F32_matrix_loads'] == loads
    assert limits['prediction_rows'] == predictions
    assert all(limits[k] == 0 for k in ('NN_forwards', 'TEST_rows', 'normalization_fits', 'target_statistics_fits',
        'feature_cache_payload_loads', 'parent_target_archive_loads', 'parent_truth_fields_decoded', 'view_batches', 'view_rows'))
    assert limits['NOFIT_memory_probe_calls'] == int(role == 'initial')
    assert limits['resource_selected_row_allocations'] == 2*int(role == 'initial')
    if role == 'initial':
        assert x._h4_fullprefix_payloads(role) == ['fit_flat', 'h4_fit_arrays', 'score_flat',
            'score_source_arrays', 'native_FIT_arrays', 'native_CONTROL_arrays']
        assert limits['frozen_prediction_packet_loads'] == 2 and limits['frozen_prediction_arrays_decoded'] == 8
        assert limits['SCORE_source_arrays_decoded'] == 15 and limits['cached_H4_arrays_decoded'] == 5


def _fullprefix_builder_fixture(monkeypatch):
    source, old, refs = _h4_budget002_builder_fixture(monkeypatch)
    spec = _h4_budget002_spec(); spec['solver_config'] = x._h4_linear_owner().h4_linear_solver_config(x.H4_FULL_PREFIX_LINEAR_DESIGN)
    spec['execution'] = copy.deepcopy(x.EXECUTION); spec['scientific_execution_ceiling'] = spec['scientific_execution']
    inputs = {k: ref('/synthetic_'+k+('.npy' if k.endswith('flat') else '.npz')) for k in x._h4_fullprefix_payloads('initial')}
    inputs['linear_design'] = dict(x.H4_FULL_PREFIX_LINEAR_DESIGN)
    metadata = {'linear_contract': {'solver_config': copy.deepcopy(spec['solver_config'])}}
    old['metadata'] = copy.deepcopy(metadata); old['inputs']['linear_design'] = dict(x.H4_FULL_PREFIX_LINEAR_DESIGN)
    monkeypatch.setattr(x, '_h4_linear_inputs', lambda _: (spec, None, copy.deepcopy(inputs), copy.deepcopy(metadata), None))
    monkeypatch.setattr(x, '_h4_fullprefix_scientific_inputs', lambda *args: None)
    return source, old, refs


def test_h4_fullprefix_INITIAL_builder_uses_exact_new_design_six_payloads_and_three_outputs(monkeypatch):
    source, _, _ = _fullprefix_builder_fixture(monkeypatch)
    plan = x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_INITIAL_20261205_998', role='initial', source_owners=source,
        design=x.H4_FULL_PREFIX_LINEAR_DESIGN)
    assert plan['inputs']['linear_design'] == x.H4_FULL_PREFIX_LINEAR_DESIGN and plan['linear_parents'] == {}
    assert plan['payload_keys'] == x._h4_fullprefix_payloads('initial') and len(plan['payload_keys']) == 6
    assert plan['output_payload_names'] == ['INITIAL_PREDICTIONS.npz', 'LINEAR_STATE.npz', 'INITIAL_SCORE_PREDICTIONS.npz']
    assert plan['limits'] == x._h4_fullprefix_limits('initial') and plan['limits']['classifier_fits'] == 0
    assert plan['training_authorized'] is plan['TEST_read_allowed'] is plan['model_or_threshold_selection_authorized'] is False


@pytest.mark.parametrize('fault', ['none', 'old_design', 'old_contract', 'changed_source'])
def test_h4_fullprefix_builder_requires_fresh_own_contract_and_source_parents(monkeypatch, fault):
    source, old, refs = _fullprefix_builder_fixture(monkeypatch)
    if fault == 'old_design': old['inputs']['linear_design'] = dict(x.H4_HORIZON_LINEAR_DESIGN)
    elif fault == 'old_contract': old['metadata']['linear_contract']['solver_config']['C'] = 1.
    elif fault == 'changed_source': old['source_owners'][x.SELF_PATH] = '0'*64
    def build():
        return x.build_h4_linear_plan(name='H4_LINEAR_CONTROL_WARM_20261205_998', role='warm',
            source_owners=source, design=x.H4_FULL_PREFIX_LINEAR_DESIGN, parent=refs)
    if fault == 'none':
        actual = build(); assert set(actual['linear_parents']) == {'initial'}
        assert actual['inputs']['linear_design'] == x.H4_FULL_PREFIX_LINEAR_DESIGN
    else:
        with pytest.raises(ValueError, match='H4_LINEAR_(SAME_QUALIFIED_FUNCTION|BUDGET002_FRESH_SOURCE_AND_CONTRACT)'): build()


def test_h4_fullprefix_source_projections_keep_legacy_hash_and_reject_unlisted_numerics():
    import hashlib
    pure = x._h4_linear_owner(); source = (x.base.REPO/'gx1/contracts/entry_direction_probability_reference_v1.py').read_text()
    projected = pure.h4_full_prefix_source_projection(source)
    assert hashlib.sha256(projected.encode()).hexdigest() == 'd0aa198a4569921cde35fde308f125e975cf6fba9eaa486cbb990a40551842e7'
    altered = source.replace('        model.fit(rows, labels)', '        model.fit(rows, labels + 1)', 1)
    assert altered != source
    with pytest.raises(RuntimeError, match='H4_FULL_PREFIX_SOURCE_'): pure.h4_full_prefix_source_projection(altered)
    worker = (x.base.REPO/x.SELF_PATH).read_text()
    restored = x._h4_fullprefix_worker_projection(worker)
    assert restored != worker
    with pytest.raises(ValueError, match='H4_FULL_PREFIX_SOURCE_CALLSITE'):
        x._h4_fullprefix_worker_projection(worker.replace('        new_budget = design in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN,H4_FULL_PREFIX_LINEAR_DESIGN)',
            '        new_budget = True', 1))
    assert x.h4_linear_source_bridge()['execute_data_scoring_byteidentical'] is True



@pytest.mark.parametrize('retained_FIT_alias', [False, True])
def test_h4_fullprefix_INITIAL_executes_two_zero_predictions_and_requires_FIT_release_before_SCORE(monkeypatch, tmp_path, retained_FIT_alias):
    import weakref
    pure = x._h4_linear_owner(); n, width = 150, 2
    fit_target, _ = _fullprefix_target(n); score_target, _ = _fullprefix_target(n, year=2022)
    contract = pure.h4_linear_contract(feature_width=width, view_contract_sha256='a'*64,
        normalization_contract_sha256='b'*64, input_binding_contract_sha256='c'*64,
        task_contract_sha256='d'*64, fit_prior_contract_sha256='e'*64, design_ref=x.H4_FULL_PREFIX_LINEAR_DESIGN)
    limits = x._h4_fullprefix_limits('initial'); limits.update(prediction_rows=2*n, cached_flat_rows_selected=2*n, CONTROL_rows=n)
    plan = {'role': 'initial', 'model_function': 'linear_h4_factored_preference', 'limits': limits,
        'metadata': {'linear_contract': contract}, 'inputs': {'linear_design': x.H4_FULL_PREFIX_LINEAR_DESIGN,
            'task_contract': ref('/synthetic_task.json'), 'h4_fit_class_prior': ref('/synthetic_prior.json')}}
    event_bytes = int(fit_target['preference_mask'].sum())*width*8
    side_bytes = int((fit_target['preference_mask'] & (fit_target['preference_class'] < 2)).sum())*width*8
    memory_spec = {'INITIAL_memory_probe': {'base_F64_matrix_bytes': n*width*8,
        'event_F64_copy_bytes': event_bytes, 'side_F64_copy_bytes': side_bytes,
        'matrix_and_transition_copy_bytes': n*width*8+event_bytes+side_bytes}}
    original_read = x.base.read
    monkeypatch.setattr(x.base, 'read', lambda binding: memory_spec if binding == x.H4_FULL_PREFIX_LINEAR_DESIGN else original_read(binding))
    monkeypatch.setattr(x, '_h4_fullprefix_memory_snapshot', lambda: {'cgroup': '/synthetic', 'memory_max': 100000,
        'swap_max': 0, 'swap_current': 0, 'events': {'max': 0, 'oom': 0, 'oom_kill': 0}})
    observed, references, aliases = [], [], []
    def context(plan, population, counts, shared_provider=None):
        assert shared_provider is None
        if population == 'fit':
            counts['cached_H4_archive_loads'] += 1; counts['cached_H4_arrays_decoded'] += 5
        else:
            assert references[0]() is None
            counts['SCORE_source_npz_decodes'] += 1; counts['SCORE_source_arrays_decoded'] += 15; counts['SCORE_target_projections'] += 1
        observed.append(('context', population))
        target = fit_target if population == 'fit' else score_target
        return {'rows': n, 'cached_population': population, 'provider': None, 'h4_score_certificate': {'synthetic': True}}, target, np.flatnonzero(target['preference_mask'])
    def matrix(plan, ctx, take, counts):
        value = np.arange(n*width, dtype=np.float64).reshape(n, width)
        if ctx['cached_population'] == 'fit':
            references.append(weakref.ref(value))
            if retained_FIT_alias: aliases.append(value)
        observed.append(('matrix', ctx['cached_population']))
        counts['cached_F32_matrix_loads'] += 1; counts['cached_F32_array_SHA_checks'] += 1; counts['cached_flat_rows_selected'] += n
        return value
    def native(plan, population, target, counts):
        assert target is (fit_target if population == 'FIT' else score_target)
        counts['frozen_prediction_packet_loads'] += 1; counts['frozen_prediction_arrays_decoded'] += 4
        observed.append(('native_packet', population))
        return {'h4_preference_component_logits': np.zeros((n, 2), np.float32), 'h4_preference_prediction_valid': np.ones((n, 1), bool)}
    monkeypatch.setattr(x, '_h4_fullprefix_context', context); monkeypatch.setattr(x, '_h4_fullprefix_matrix', matrix)
    monkeypatch.setattr(x, '_h4_linear_native_prediction', native); monkeypatch.setattr(x, '_h4_linear_process', lambda: {'pid': 1})
    monkeypatch.setattr(x, '_h4_linear_proper', lambda *a: {'synthetic_proper': True})
    if retained_FIT_alias:
        with x._h4_fullprefix_runtime_scope(plan), pytest.raises(ValueError, match='H4_FULL_PREFIX_FIT_MATRIX_RELEASED'):
            x._h4_linear_execute(plan, tmp_path)
        assert ('context', 'score') not in observed
    else:
        with x._h4_fullprefix_runtime_scope(plan): result = x._h4_linear_execute(plan, tmp_path)
        assert result['counts'] == limits and result['complete'] is True and result['counts']['classifier_fits'] == 0
        assert observed == [('context', 'fit'), ('matrix', 'fit'), ('native_packet', 'FIT'),
            ('context', 'score'), ('matrix', 'score'), ('native_packet', 'CONTROL')]
        assert result['initial_SCORE_data_qualification']['FIT_matrix_released_before_SCORE_matrix'] is True
        assert {v.name for v in tmp_path.glob('*.npz')} == {'INITIAL_PREDICTIONS.npz', 'LINEAR_STATE.npz', 'INITIAL_SCORE_PREDICTIONS.npz'}
        for name in ('INITIAL_PREDICTIONS.npz', 'INITIAL_SCORE_PREDICTIONS.npz'):
            with np.load(tmp_path/name, allow_pickle=False) as saved:
                assert saved['h4_preference_component_logits'].dtype == np.float32
                assert np.array_equal(saved['h4_preference_component_logits'], np.zeros((n, 2), np.float32))


@pytest.mark.parametrize('fault', ['none', 'canonical_metadata', 'reused_output'])
def test_h4_fullprefix_inspect_rebuilds_exact_own_design_without_opening_payloads(monkeypatch, tmp_path, fault):
    name = 'H4_LINEAR_CONTROL_INITIAL_20261205_998'; binding = ref(Path(x.H4_LINEAR_DESIGN['path']).parent/(name+'_PLAN.json'))
    plan = {'kind': 'h4_linear_cpu', 'profile': 'h4_linear_cpu', 'source_commit': 'head', 'role': 'initial',
        'name': name, 'source_owners': {}, 'output_root': str(tmp_path/'fresh'), 'linear_parents': {},
        'inputs': {'linear_design': dict(x.H4_FULL_PREFIX_LINEAR_DESIGN)}, 'payload_keys': x._h4_fullprefix_payloads('initial'),
        'output_payload_names': ['INITIAL_PREDICTIONS.npz', 'LINEAR_STATE.npz', 'INITIAL_SCORE_PREDICTIONS.npz']}
    for key in plan['payload_keys']: plan['inputs'][key] = ref('/synthetic_'+key+('.npy' if key.endswith('flat') else '.npz'))
    if fault == 'reused_output': Path(plan['output_root']).mkdir()
    monkeypatch.setattr(x.Path, 'cwd', classmethod(lambda cls: x.base.REPO))
    monkeypatch.setattr(x.base, 'git', lambda *a: 'work/gx1-current' if a == ('branch', '--show-current') else 'head' if a == ('rev-parse', 'HEAD') else '')
    monkeypatch.setattr(x.base, 'read', lambda b: plan if b == binding else {})
    monkeypatch.setattr(x.base, 'ref', lambda _: ref('/synthetic_policy.json'))
    calls = []
    def rebuild(**kwargs):
        assert kwargs['design'] == x.H4_FULL_PREFIX_LINEAR_DESIGN and kwargs['parent'] is None
        assert kwargs['diagnostic_design'] is None
        calls.append('rebuild'); value = copy.deepcopy(plan)
        if fault == 'canonical_metadata': value['unbound'] = True
        return value
    monkeypatch.setattr(x, 'build_h4_linear_plan', rebuild)
    monkeypatch.setattr(x, '_h4_linear_gate', lambda *a:calls.append('gate'))
    monkeypatch.setattr(x.ancestry, 'payload_guard', lambda p: {'declared': len(p['payloads'])})
    if fault != 'none':
        with pytest.raises(ValueError, match='H4_LINEAR_(FRESH_PLAN|CANONICAL_METADATA)'):
            x.inspect_h4_linear(binding['path'], binding['sha256'], admitted=False)
    else:
        actual, actual_binding, _, guard = x.inspect_h4_linear(binding['path'], binding['sha256'], admitted=False)
        assert actual == plan and actual_binding == binding and calls == ['rebuild', 'gate']
        assert guard['declared'] == 9 and not Path(plan['output_root']).exists()



@pytest.mark.parametrize('exact_scope', [False, True])
def test_h4_fullprefix_INITIAL_gate_requires_exact_current_source_qualification_scope(monkeypatch, exact_scope):
    plan, binding, policy = gate(monkeypatch, False)
    plan['role'] = 'initial'; plan['inputs']['linear_design'] = dict(x.H4_FULL_PREFIX_LINEAR_DESIGN)
    qualification = x.base.read(policy['probe']['source_qualification'])
    if not exact_scope: qualification['source_owner_scopes'][x.SCHEMA] = {'old_owner.py': '0'*64}
    if exact_scope: x._h4_linear_gate(policy, plan, binding, False)
    else:
        with pytest.raises(ValueError, match='H4_LINEAR_QUALIFIED_SCOPE'):
            x._h4_linear_gate(policy, plan, binding, False)


def test_h4_fullprefix_legacy_bridge_rejects_unlisted_old_worker_numeric_change(monkeypatch):
    original = Path.read_text
    def altered(path, *args, **kwargs):
        source = original(path, *args, **kwargs)
        if path == x.base.REPO/x.SELF_PATH:
            old = "        state = pure.fit_h4_linear_reference(matrix,selected_target['preference_class'],selected_target['preference_mask'],contract=contract,split='train')"
            assert source.count(old) == 1
            return source.replace(old, old.replace('reference(matrix,', 'reference(matrix + 1,'), 1)
        return source
    monkeypatch.setattr(Path, 'read_text', altered)
    with pytest.raises(ValueError, match='H4_LINEAR_'):
        x.h4_linear_source_bridge()

# END GX1 FULL PREFIX CACHED H4 LINEAR WORKER TESTS 20261205


# Specialized full-day publication: synthetic arrays only; legacy publishers stay unchanged.
def test_direction_path_disk_npz_preserves_nan_bits_endian_noncontiguous_and_broadcast(tmp_path):
    import hashlib
    nan=np.asarray([0x7ff8000000000001,0x7ff8000000000002],dtype='<u8').view('<f8')
    arrays={'nan_bits':nan,'endian':np.arange(24,dtype='>i8').reshape(4,6)[:,::2],
        'reversed':np.arange(30,dtype='<f8').reshape(5,6)[:,::-2],
        'broadcast':np.broadcast_to(np.asarray([3.,4.],dtype='>f4'),(7,2)),
        'scalar':np.asarray(7,dtype='>i4'),'empty':np.empty((0,3),np.float32)}
    result=x._publish_direction_path_npz(tmp_path,'FULL_DAY.npz',arrays)
    assert result['arrays']==x.base.ref(tmp_path/'FULL_DAY.npz')
    with np.load(tmp_path/'FULL_DAY.npz',allow_pickle=False) as saved:
        assert set(saved.files)==set(arrays)
        for key,value in arrays.items():
            actual=saved[key]
            assert actual.dtype==value.dtype and actual.shape==value.shape
            assert actual.tobytes(order='C')==value.tobytes(order='C')
            assert result['array_headers'][key]=={'shape':list(value.shape),'dtype':value.dtype.str,
                'sha256':hashlib.sha256(value.tobytes(order='C')).hexdigest()}
    assert not list(tmp_path.glob('.*.staging.*'))


def test_direction_path_disk_npz_has_three_physical_opens_and_bounded_one_pass_checks(monkeypatch,tmp_path):
    import io,os,zipfile
    from gx1.contracts import immutable_event_authority_v1 as authority
    values=np.arange(300000,dtype='>f8');arrays={'values':values};final=tmp_path/'BOUNDED.npz'
    events=[];staged=[];member_bytes=[];checks=[]
    real_os_open=os.open;real_path_open=Path.open;real_save=np.savez_compressed
    real_bytesio=io.BytesIO;real_member_read=zipfile.ZipExtFile.read
    real_check=x._direction_path_npz_archive_check;real_publish=authority._publish_file_noreplace
    class SmallBytesIO(real_bytesio):
        def write(self,value):
            assert self.tell()+len(value)<=1024*1024,'full archive was buffered in BytesIO'
            return super().write(value)
        def getvalue(self):
            assert self.getbuffer().nbytes<=1024*1024
            return super().getvalue()
    def opened(path,flags,*args,**kwargs):
        if '.staging.' in str(path):
            events.append('stage');staged.append((Path(path),flags))
            assert flags&os.O_RDWR and flags&os.O_CREAT and flags&os.O_EXCL
            assert not hasattr(os,'O_NOFOLLOW') or flags&os.O_NOFOLLOW
        return real_os_open(path,flags,*args,**kwargs)
    def path_open(path,*args,**kwargs):
        if path==final:events.append('canonical')
        return real_path_open(path,*args,**kwargs)
    def save(stream,**kwargs):
        assert stream.fileno()>=0 and not isinstance(stream,real_bytesio)
        return real_save(stream,**kwargs)
    def read_member(member,size=-1):
        assert 0<=size<=1024*1024
        value=real_member_read(member,size);member_bytes.append(len(value));return value
    def check(stream,headers):
        checks.append((final.exists(),os.fstat(stream.fileno()).st_ino))
        return real_check(stream,headers)
    def publish(source,destination):
        assert checks and checks[0][0] is False and checks[0][1]==source.stat().st_ino
        assert source.stat().st_mode&0o777==0o644
        return real_publish(source,destination)
    with monkeypatch.context() as m:
        m.setattr(os,'open',opened);m.setattr(Path,'open',path_open)
        m.setattr(io,'BytesIO',SmallBytesIO);m.setattr(np,'savez_compressed',save)
        m.setattr(np,'load',lambda *_a,**_k:pytest.fail('publisher decoded a full ndarray'))
        m.setattr(x.base,'digest',lambda *_a,**_k:pytest.fail('whole-array digest helper used'))
        m.setattr(zipfile.ZipExtFile,'read',read_member)
        m.setattr(x,'_direction_path_npz_archive_check',check)
        m.setattr(authority,'_publish_file_noreplace',publish)
        result=x._publish_direction_path_npz(tmp_path,final.name,arrays)
    assert events==['stage','canonical','canonical'] and len(staged)==1
    assert len(checks)==2 and checks[0][0] is False and checks[1][0] is True
    assert checks[0][1]==checks[1][1] and result['arrays']==x.base.ref(final)
    with zipfile.ZipFile(final) as archive:
        # Exactly one uncompressed pass per member before and after publication.
        assert sum(member_bytes)==2*sum(info.file_size for info in archive.infolist())


@pytest.mark.parametrize('kind',['duplicate','payload','header','archive','exception'])
def test_direction_path_disk_npz_prepublication_failures_leave_no_final_or_stage(monkeypatch,tmp_path,kind):
    import warnings,zipfile
    arrays={'values':np.arange(8,dtype=np.int64)};real_save=np.savez_compressed
    def broken(stream,**kwargs):
        if kind=='archive':stream.write(b'not a ZIP archive');return
        if kind=='exception':stream.write(b'partial');raise RuntimeError('synthetic serialization failure')
        if kind=='payload':return real_save(stream,values=kwargs['values']+1)
        if kind=='header':return real_save(stream,values=kwargs['values'].astype(np.float32))
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for _ in range(2):
                with archive.open('values.npy','w') as member:
                    np.lib.format.write_array(member,kwargs['values'],allow_pickle=False)
    monkeypatch.setattr(np,'savez_compressed',broken)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        with pytest.raises((ValueError,RuntimeError,zipfile.BadZipFile)):
            x._publish_direction_path_npz(tmp_path,'FAILED.npz',arrays)
    assert not (tmp_path/'FAILED.npz').exists() and not list(tmp_path.glob('.*.staging.*'))


def test_direction_path_disk_npz_no_overwrite_and_fortran_or_object_rejected(tmp_path):
    from gx1.contracts.immutable_event_authority_v1 import ImmutableEventAuthorityError
    original={'values':np.arange(8,dtype=np.int64)}
    before=x._publish_direction_path_npz(tmp_path,'IMMUTABLE.npz',original)
    with pytest.raises(ImmutableEventAuthorityError,match='already exists'):
        x._publish_direction_path_npz(tmp_path,'IMMUTABLE.npz',{'values':original['values']+1})
    assert x.base.ref(tmp_path/'IMMUTABLE.npz')==before['arrays']
    for value,reason in ((np.asfortranarray(np.arange(12).reshape(3,4)),'FORTRAN_ONLY'),
                         (np.asarray([object()],dtype=object),'ARRAY_DTYPE')):
        with pytest.raises(ValueError,match=reason):
            x._publish_direction_path_npz(tmp_path,'REJECTED.npz',{'values':value})
    assert not (tmp_path/'REJECTED.npz').exists() and not list(tmp_path.glob('.*.staging.*'))


def test_direction_path_disk_npz_reader_rejects_unbounded_member_request():
    import io
    reader=x._DirectionPathNPZBoundedReader(io.BytesIO(b'x'*(1024*1024+1)))
    with pytest.raises(ValueError,match='DIRECTION_PATH_NPZ_READ_BOUND'):reader.read()
    assert len(reader.read(1024*1024))==1024*1024
