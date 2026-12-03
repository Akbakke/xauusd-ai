"""Meaningful synthetic authority/lineage/reporting checks, no genuine payloads."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from gx1.audit import native_m5_direction_path_readout_v1 as x


def ref(path):
    return {'path': str(path), 'sha256': 'a' * 64}


def gate(monkeypatch, admitted):
    binding = ref('/plans/readout.json')
    plan = {'stage': 'new', 'source_owners': {'owner.py': 'b' * 64}}
    policy = {key: False for key in x.base.CLOSED_FLAGS}
    policy['new'] = {'status': 'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED',
        'plan': binding, 'execution_authorized': admitted, 'training_authorized': False,
        'relaunch_authorized': False, 'TEST_authorized': False,
        'remaining_invocations': int(admitted), 'max_invocations': 1,
        'claimed_invocations': 0, 'completed_invocations': 0, 'source_qualification': ref('/qualification.json')}
    policy['current_work'] = {x.WORK_KEY: {'active_stage': 'new', 'active_plan': binding}}
    qualification = {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS',
                     'source_owner_scopes': {x.SCHEMA: plan['source_owners']}}
    source_refs = {'receipt': ref('/source_receipt.json'), 'manifest': ref('/source_manifest.json')}
    files = [binding, policy['new']['source_qualification'],
             {'path': str(x.base.REPO / 'owner.py'), 'sha256': 'b' * 64}]
    source_receipt = {'label': 'SOURCE', 'plan': binding, 'manifest_sha256': source_refs['manifest']['sha256'],
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)}
    source_manifest = {'plan': binding, 'files': files}
    policy['new'].update(SOURCE_backup_verified=True, SOURCE_backup=source_refs)
    lookup = {policy['new']['source_qualification']['path']: qualification,
              source_refs['receipt']['path']: source_receipt, source_refs['manifest']['path']: source_manifest}
    monkeypatch.setattr(x.base, 'read', lambda value: lookup[value['path']])
    return plan, binding, policy


@pytest.mark.parametrize('admitted', [False, True])
def test_preflight_and_execution_keep_every_training_flag_closed(monkeypatch, admitted):
    plan, binding, policy = gate(monkeypatch, admitted)
    x.validate_gate(policy, plan, binding, admitted=admitted)
    for key in x.base.CLOSED_FLAGS:
        invalid = copy.deepcopy(policy)
        invalid[key] = True
        with pytest.raises(ValueError, match='GLOBAL_FLAG'):
            x.validate_gate(invalid, plan, binding, admitted=admitted)


@pytest.mark.parametrize('key,value', [('remaining_invocations', True), ('max_invocations', True),
    ('claimed_invocations', False), ('completed_invocations', False), ('remaining_invocations', 2)])
def test_one_use_counters_reject_bool_and_relaunch(monkeypatch, key, value):
    plan, binding, policy = gate(monkeypatch, True)
    policy['new'][key] = value
    with pytest.raises(ValueError, match='ONE_USE_COUNTERS'):
        x.validate_gate(policy, plan, binding, admitted=True)


def test_admission_belongs_to_the_active_work_owner(monkeypatch):
    plan, binding, policy = gate(monkeypatch, True)
    policy['current_work'][x.WORK_KEY]['active_stage'] = 'old'
    with pytest.raises(ValueError, match='ACTIVE_WORK_OWNER'):
        x.validate_gate(policy, plan, binding, admitted=True)


def test_npz_validation_checks_payload_bytes_and_no_extra_arrays(tmp_path):
    a = np.arange(4, dtype=np.int64)
    path = tmp_path / 'bound.npz'
    np.savez(path, issue_ns=a)
    header = {'issue_ns': {'shape': [4], 'dtype': '<i8', 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}}
    plan = {'inputs': {'a': ref(path)}, 'payloads': {'targets': {'input_key': 'a',
        'metadata_key': 'cert', 'headers_path': ['headers']}}}
    assert np.array_equal(x.load_packets(plan, {'cert': {'headers': header}})['targets']['issue_ns'], a)
    header['issue_ns']['sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='ARRAY_BYTES'):
        x.load_packets(plan, {'cert': {'headers': header}})
    np.savez(path, issue_ns=a, extra=a)
    with pytest.raises(ValueError, match='ARRAY_NAMES'):
        x.load_packets(plan, {'cert': {'headers': header}})


def test_payload_guard_rejects_model_and_unbound_arrays_in_child(tmp_path):
    a = tmp_path / 'allowed.npz'
    a.write_bytes(b'bound')
    plan = {'inputs': {'a': ref(a)}, 'payloads': {'target': {'input_key': 'a'}}}
    code = """import json,sys
from gx1.audit import native_m5_direction_path_readout_v1 as x
p=json.loads(sys.argv[1]);guard=x.payload_guard(p)
with open(p['inputs']['a']['path'],'rb')as f:assert f.read()==b'bound'
for name in ('/tmp/model.pt','/tmp/unknown.npz'):
 try:open(name,'rb')
 except PermissionError:pass
 else:raise AssertionError('unbound IO')
assert guard['denied_attempts']==2
"""
    result = subprocess.run([sys.executable, '-c', code, json.dumps(plan)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def fake_run(monkeypatch, tmp_path):
    import gx1.contracts.gx1_capped_execution_v1 as cap
    monkeypatch.setattr(cap, 'require_capped_cpu_research_producer_execution', lambda: {'scope': 'synthetic'})
    plan = {'output_root': str(tmp_path / 'OUT'), 'stage': 'new', 'source_owners': {}, 'inputs': {}}
    binding, policy = ref('/plan.json'), ref('/policy.json')
    monkeypatch.setattr(x, 'inspect', lambda *a, **k: (plan, binding, policy, {}, {'denied_attempts': 0}))
    monkeypatch.setattr(x.base, 'ref', lambda path: policy)
    monkeypatch.setattr(x, 'load_packets', lambda *a: {})
    return plan, binding


def test_preflight_creates_neither_claim_nor_root(monkeypatch, tmp_path):
    plan, binding = fake_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'load_packets', lambda *a: pytest.fail('preflight decoded arrays'))
    result = x.run(Path(binding['path']), binding['sha256'], preflight=True)
    assert result['status'] == 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE'
    assert not Path(plan['output_root']).exists()


def test_success_reports_zero_model_work_and_immutable_terminal(monkeypatch, tmp_path):
    plan, binding = fake_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'report', lambda *a: {'observations': 2})
    terminal = x.run(Path(binding['path']), binding['sha256'])
    root = Path(plan['output_root'])
    result = json.loads((root / 'RESULT.json').read_text())
    assert terminal['status'] == 'COMPLETE'
    assert result['NN_forwards'] == result['model_fits'] == result['optimizer_updates'] == 0
    assert json.loads((root / 'CLAIM.json').read_text())['plan'] == binding
    assert json.loads((root / 'TERMINAL.json').read_text()) == terminal


def test_report_failure_keeps_claim_and_failed_terminal_without_result(monkeypatch, tmp_path):
    plan, binding = fake_run(monkeypatch, tmp_path)
    def broken(*args):
        raise ValueError('observed report failure')
    monkeypatch.setattr(x, 'report', broken)
    with pytest.raises(ValueError, match='observed report failure'):
        x.run(Path(binding['path']), binding['sha256'])
    root = Path(plan['output_root'])
    terminal = json.loads((root / 'TERMINAL.json').read_text())
    assert terminal['status'] == 'FAILED_CONSUMED'
    assert terminal['plan'] == binding and (root / 'CLAIM.json').is_file()
    assert not (root / 'RESULT.json').exists()


def test_parent_final_requires_original_chain_and_witnesses(monkeypatch):
    inputs, parents, documents, policy = {}, {}, {}, {}
    for name in x.PARENT_NAMES:
        parent_keys = {key: name + '_' + key for key in x.PARENT_KEYS}
        parents[name] = parent_keys
        refs = {key: ref('/' + value + '.json') for key, value in parent_keys.items()}
        inputs.update({parent_keys[key]: value for key, value in refs.items()})
        docs = {'plan': {'stage': name}, 'claim': {'plan': refs['plan']},
            'result': {'plan': refs['plan'], 'claim': refs['claim']},
            'terminal': {'status': 'COMPLETE', 'exit_code': 0, 'plan': refs['plan'],
                         'claim': refs['claim'], 'result': refs['result']},
            'FINAL_receipt': {'label': 'FINAL', 'plan': refs['plan'], 'manifest_sha256': refs['FINAL_manifest']['sha256'],
                             'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True},
            'FINAL_manifest': {'plan': refs['plan'], 'files': [dict(refs[k]) for k in ('plan', 'claim', 'result', 'terminal')]}}
        documents.update({parent_keys[key]: value for key, value in docs.items()})
        policy[name] = {'status': 'CLOSED_CONSUMED_COMPLETE', 'execution_authorized': False,
            'training_authorized': False, 'relaunch_authorized': False, 'TEST_authorized': False,
            'plan': refs['plan'], 'claim': refs['claim'], 'result': refs['result'], 'terminal': refs['terminal'],
            'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
            'FINAL_backup_verified': True, 'FINAL_backup': {'receipt': refs['FINAL_receipt'], 'manifest': refs['FINAL_manifest']}}
    plan = {'inputs': inputs, 'parents': parents}
    x.validate_parents(plan, policy, documents)
    inputs['unwitnessed'] = ref('/unwitnessed.npz')
    with pytest.raises(ValueError, match='UNWITNESSED_INPUT'):
        x.validate_parents(plan, policy, documents)
    del inputs['unwitnessed']
    documents['tcn_FINAL_manifest']['plan'] = ref('/wrong.json')
    with pytest.raises(ValueError, match='PARENT_PHYSICAL_FINAL'):
        x.validate_parents(plan, policy, documents)


def valid_plan():
    name = 'DIRECTION_PATH_READOUT_20261203_001'
    inputs = {k: ref('/evidence/' + k + '.json') for k in x.DOCUMENT_KEYS}
    parents = {}
    for parent in x.PARENT_NAMES:
        parents[parent] = {k: parent + '_' + k for k in x.PARENT_KEYS}
        inputs.update({v: ref('/evidence/' + v + '.json') for v in parents[parent].values()})
    payloads = {}
    for key in x.PAYLOAD_KEYS:
        inputs[key + '_arrays'] = ref('/evidence/' + key + '.npz')
        payloads[key] = {'input_key': key + '_arrays', 'metadata_key': 'target_certificate',
                         'arrays_path': ['arrays'], 'headers_path': ['array_headers']}
    plan = {'schema_version': x.SCHEMA + '_plan', 'name': name, 'stage': name.lower(),
        'execution': dict(x.EXECUTION), 'max_invocations': 1, 'source_commit': 'c' * 40,
        'source_owners': {k: 'b' * 64 for k in (x.SELF_PATH, x.SELF_TEST, 'gx1/audit/native_ta_feature_evidence_v1.py')},
        'inputs': inputs, 'parents': parents, 'documents': {k: k for k in x.DOCUMENT_KEYS},
        'model_results': {k: parents[k]['result'] for k in x.MODEL_NAMES}, 'payloads': payloads,
        'limits': {'max_rows': 5, 'max_legs': 2},
        'output_root': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/' + name}
    plan.update({k: 0 for k in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers')})
    plan.update({k: False for k in ('training_authorized', 'TEST_read_allowed', 'M1_used', 'GC_used',
                                  'Entry_Exit_broker_orders_spending_promotion_authority')})
    return plan


def test_plan_has_no_model_fit_or_broader_authority():
    plan = valid_plan()
    x.validate_plan(plan)
    for key in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers'):
        wrong = copy.deepcopy(plan)
        wrong[key] = 1
        with pytest.raises(ValueError, match='ZERO_WORK'):
            x.validate_plan(wrong)
    wrong = copy.deepcopy(plan)
    wrong['TEST_read_allowed'] = True
    with pytest.raises(ValueError, match='CLOSED_AUTHORITY'):
        x.validate_plan(wrong)
    wrong = copy.deepcopy(plan)
    wrong['execution']['internal_seconds'] += 1
    with pytest.raises(ValueError, match='BOUNDED_EXECUTION'):
        x.validate_plan(wrong)


def test_report_adapter_preserves_real_result_key_shapes(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    plan = valid_plan()
    documents = {k: {} for k in x.DOCUMENT_KEYS}
    contract, identity = {'contract': 'original'}, {'fold': 'F1'}
    documents['episode_result'] = {'context': {'episode_contract': contract,
        'episode_identity': identity, 'legs_sha256': 'a' * 64}}
    for name, key in plan['model_results'].items():
        documents[key] = {'SCORE_predictions': {'arrays': ref('/' + name + '.npz')}}
        if name == 'lightgbm_side':
            documents[key]['whole_FIT_metrics'] = {'event': {'supported': True}}
        else:
            documents[key]['curves'] = [{'pass': 0}, {'pass': 2}]
    packets = {k: {} for k in x.PAYLOAD_KEYS}
    packets['episode_context']['legs'] = np.zeros(2, dtype=np.int64)
    def capture(**kwargs):
        assert kwargs['episode_context']['contract'] == contract
        assert kwargs['episode_context']['identity'] == identity
        assert kwargs['fit_aggregates']['lightgbm_side'] == {'whole_FIT_metrics': {'event': {'supported': True}}}
        assert kwargs['fit_aggregates']['tcn']['curves'][-1]['pass'] == 2
        assert set(kwargs['predictions']) == set(kwargs['prediction_metadata']) == set(x.MODEL_NAMES)
        assert kwargs['max_rows'] == 5 and kwargs['max_legs'] == 2
        return {'scope': 'synthetic adapter only'}
    monkeypatch.setattr(evidence, 'review_conditional_direction_outputs', capture, raising=False)
    assert x.report(plan, documents, packets) == {'scope': 'synthetic adapter only'}


def test_parent_snapshots_allow_different_unused_historical_bytes(monkeypatch):
    inputs, parents, documents, policy = {}, {}, {}, {}
    for name in x.PARENT_NAMES:
        parent_keys = {key: name + '_' + key for key in x.PARENT_KEYS}
        parents[name] = parent_keys
        refs = {key: ref('/' + value + '.json') for key, value in parent_keys.items()}
        inputs.update({parent_keys[key]: value for key, value in refs.items()})
        docs = {'plan': {'stage': name}, 'claim': {'plan': refs['plan']},
            'result': {'plan': refs['plan'], 'claim': refs['claim']},
            'terminal': {'status': 'COMPLETE', 'exit_code': 0, 'plan': refs['plan'],
                         'claim': refs['claim'], 'result': refs['result']},
            'FINAL_receipt': {'label': 'FINAL', 'plan': refs['plan'], 'manifest_sha256': refs['FINAL_manifest']['sha256'],
                             'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True},
            'FINAL_manifest': {'plan': refs['plan'], 'files': [dict(refs[k]) for k in ('plan', 'claim', 'result', 'terminal')] + [{'path': '/repo/NEXT_RUN_POLICY.json', 'sha256': name.encode().hex().ljust(64, '0')[:64]}, {'path': '/immutable/predictions.npz', 'sha256': 'a' * 64}]}}
        documents.update({parent_keys[key]: value for key, value in docs.items()})
        policy[name] = {'status': 'CLOSED_CONSUMED_COMPLETE', 'execution_authorized': False,
            'training_authorized': False, 'relaunch_authorized': False, 'TEST_authorized': False,
            'plan': refs['plan'], 'claim': refs['claim'], 'result': refs['result'], 'terminal': refs['terminal'],
            'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
            'FINAL_backup_verified': True, 'FINAL_backup': {'receipt': refs['FINAL_receipt'], 'manifest': refs['FINAL_manifest']}}
    plan = {'inputs': inputs, 'parents': parents}
    x.validate_parents(plan, policy, documents)
    inputs['prediction'] = ref('/immutable/predictions.npz')
    x.validate_parents(plan, policy, documents)
    inputs['prediction'] = {'path': '/immutable/predictions.npz', 'sha256': 'b' * 64}
    with pytest.raises(ValueError, match='UNWITNESSED_INPUT'):
        x.validate_parents(plan, policy, documents)
    del inputs['prediction']
    documents['tcn_FINAL_manifest']['plan'] = ref('/wrong.json')
    with pytest.raises(ValueError, match='PARENT_PHYSICAL_FINAL'):
        x.validate_parents(plan, policy, documents)



def test_execution_requires_plan_bound_physical_source_backup(monkeypatch):
    plan, binding, policy = gate(monkeypatch, True)
    policy['new']['SOURCE_backup_verified'] = False
    with pytest.raises(ValueError, match='SOURCE_BACKUP_REQUIRED'):
        x.validate_gate(policy, plan, binding, admitted=True)
