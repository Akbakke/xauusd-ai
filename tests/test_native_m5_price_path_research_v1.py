"""Fail-closed one-shot research qualification and immutable evidence tests."""
import json
from pathlib import Path

import numpy as np
import pytest

from gx1.audit import native_m5_price_path_research_v1 as r


def test_state_semantics_unchanged_from_consumed_oof_source():
    proof = r.preserved_state_ast()
    assert len(proof) == 8
    assert all(len(value) == 64 for value in proof.values())


def test_publish_no_overwrite_and_strict_json(tmp_path):
    expected = {'status': 'COMPLETE', 'unknown_is_not_flat': True}
    binding = r.publish_json(tmp_path, 'RESULT.json', expected)
    assert r.read(binding) == expected
    from gx1.contracts.immutable_event_authority_v1 import ImmutableEventAuthorityError
    with pytest.raises(ImmutableEventAuthorityError, match="already exists"):
        r.publish_json(tmp_path, 'RESULT.json', {'status': 'replacement'})
    assert r.read(binding) == expected
    with pytest.raises(ValueError):
        r.publish_json(tmp_path, 'NAN.json', {'value': float('nan')})
    assert not (tmp_path / 'NAN.json').exists()


def test_reference_rejects_changed_bytes_and_symlinks(tmp_path):
    p = tmp_path / 'a.json'; p.write_text('{"a":1}')
    binding = r.ref(p)
    p.write_text('{"a":2}')
    with pytest.raises(ValueError, match='INPUT_SHA'):
        r.read(binding)
    linked = tmp_path / 'link.json'; linked.symlink_to(p)
    with pytest.raises(ValueError, match='CANONICAL_FILE'):
        r.ref(linked)


@pytest.fixture
def gate_context(tmp_path, monkeypatch):
    evidence = tmp_path / 'evidence'; evidence.mkdir()
    output = evidence / 'QUALIFICATION_001'
    plan = {'name': 'QUALIFICATION_001', 'kind': 'qualification', 'stage': r.STAGE, 'output_root': str(output), 'source_owners': {'synthetic.py': 'c' * 64}}
    plan_path = evidence / 'QUALIFICATION_001_PLAN.json'
    plan_path.write_text(json.dumps(plan))
    plan_ref = r.ref(plan_path)
    policy_path = tmp_path / 'policy.json'
    gate = {'status': 'PREPARED_NOT_ADMITTED', 'execution_authorized': False,
            'remaining_invocations': 0, 'plan': plan_ref, 'max_invocations': 1,
            'claimed_invocations': 0, 'completed_invocations': 0,
            'relaunch_authorized': False, 'training_authorized': False, 'TEST_authorized': False}
    qualification = evidence / 'SOURCE_QUALIFICATION.json'
    qualification.write_text(json.dumps({'schema_version': 'gx1_native_m5_price_path_source_qualification_v1',
        'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS', 'source_owners': plan['source_owners']}))
    gate['source_qualification'] = r.ref(qualification)
    policy = {key: False for key in r.CLOSED_FLAGS}; policy[r.STAGE] = gate
    policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(r, 'REPO', Path.cwd().resolve())
    monkeypatch.setattr(r, 'EVIDENCE', evidence)
    monkeypatch.setattr(r, 'POLICY', policy_path)
    monkeypatch.setattr(r, 'git', lambda *args: 'work/gx1-current' if args == ('branch', '--show-current') else '')
    monkeypatch.setattr(r, 'build_qualification_plan', lambda sequence: plan)
    return plan, plan_ref, policy_path, policy, output


def test_preflight_observes_without_claim_and_cannot_admit(gate_context):
    plan, binding, policy_path, policy, output = gate_context
    checked, _, _ = r.inspect(binding['path'], binding['sha256'], admitted=False)
    assert checked == plan and not output.exists()
    with pytest.raises(ValueError, match='EXACT_ONE_USE_GATE'):
        r.inspect(binding['path'], binding['sha256'], admitted=True)


@pytest.mark.parametrize('flag', r.CLOSED_FLAGS)
def test_any_open_global_port_blocks_target_only_qualification(gate_context, flag):
    _, binding, path, policy, _ = gate_context
    policy[flag] = True; path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='GLOBAL_FLAGS'):
        r.inspect(binding['path'], binding['sha256'], admitted=False)


@pytest.mark.parametrize('field,value', [('claimed_invocations', 1), ('completed_invocations', 1),
                                        ('relaunch_authorized', True), ('training_authorized', True),
                                        ('TEST_authorized', True), ('max_invocations', 2)])
def test_consumed_or_expanded_scope_rejected(gate_context, field, value):
    _, binding, path, policy, _ = gate_context
    policy[r.STAGE][field] = value; path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='EXACT_ONE_USE_GATE'):
        r.inspect(binding['path'], binding['sha256'], admitted=False)


def test_existing_output_cannot_relaunch(gate_context):
    _, binding, _, _, output = gate_context
    output.mkdir()
    with pytest.raises(ValueError, match='FRESH_OUTPUT'):
        r.inspect(binding['path'], binding['sha256'], admitted=False)


def test_payload_digest_binds_dtype_bytes_not_json_rounding():
    x = np.array([1, 2, 3], dtype=np.int64)
    assert r.digest(x) != r.digest(x.astype(np.float64))


@pytest.mark.parametrize('field,value', [('execution_authorized', 0), ('remaining_invocations', False),
                                        ('claimed_invocations', False), ('completed_invocations', False),
                                        ('max_invocations', True), ('relaunch_authorized', 0),
                                        ('training_authorized', 0), ('TEST_authorized', 0)])
def test_json_bool_integer_aliases_do_not_admit(gate_context, field, value):
    _, binding, path, policy, _ = gate_context
    policy[r.STAGE][field] = value; path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='EXACT_ONE_USE_GATE'):
        r.inspect(binding['path'], binding['sha256'], admitted=False)



def test_qualification_keeps_each_fold_cutoff(tmp_path, monkeypatch):
    from types import SimpleNamespace
    axis = np.arange(2000, dtype=np.int64) + 1
    calls = []
    def gather(query, *, fold_upper_ns, fit_levels):
        assert fit_levels is None
        calls.append((query.copy(), fold_upper_ns))
        return {'issue_ns': query.copy(), 'path_observed': np.ones((len(query), 5), np.bool_)}
    monkeypatch.setattr(r, 'load_tape', lambda plan: SimpleNamespace(issue_ns=axis, gather_issue_path=gather))
    inputs = {}; expected_cutoffs = []
    for j, fold in enumerate(('F1', 'F2', 'F3', 'F4')):
        manifest = {}
        for k, population in enumerate(('fit', 'score')):
            query = axis[100 * j:100 * j + 200]
            rows = np.arange(len(query), dtype=np.int64)
            archive = tmp_path / (fold + '_' + population + '.npz')
            np.savez(archive, issue_ns=query, source_rows=rows)
            cutoff = 10000 + 2 * j + k; expected_cutoffs.append(cutoff)
            manifest[population] = {'rows': len(query), 'upper_ns': cutoff,
                                    'issue_ns_sha256': r.digest(query), 'source_rows_sha256': r.digest(rows)}
            inputs[fold + '_' + population + '_arrays'] = r.ref(archive)
        path = tmp_path / (fold + '_manifest.json'); path.write_text(json.dumps(manifest))
        inputs[fold + '_manifest'] = r.ref(path)
    report = r.qualification({'inputs': inputs, 'target_contract': {'scope': 'synthetic'}})
    assert [cutoff for _, cutoff in calls] == expected_cutoffs
    assert len(report['groups']) == 8 and report['raw_tape_decodes'] == 1
    assert all(value['query_rows'] == 192 for value in report['groups'].values())
    assert report['logical_query_rows'] == 8 * 192


def test_failed_payload_job_publishes_consumed_terminal(tmp_path, monkeypatch):
    from gx1.contracts import gx1_capped_execution_v1 as cap
    monkeypatch.setattr(cap, 'require_capped_cpu_research_producer_execution', lambda: {'scope': 'synthetic'})
    plan = {'kind': 'qualification', 'output_root': str(tmp_path / 'output'), 'execution': {'internal_seconds': 900}}
    binding = {'path': str(tmp_path / 'PLAN.json'), 'sha256': 'a' * 64}
    policy = {'path': str(tmp_path / 'POLICY.json'), 'sha256': 'b' * 64}
    monkeypatch.setattr(r, 'inspect', lambda *args, **kwargs: (plan, binding, policy))
    def fail(_plan):
        raise ValueError('observed malformed source header')
    monkeypatch.setattr(r, 'qualification', fail)
    with pytest.raises(ValueError, match='malformed source header'):
        r.run(binding['path'], binding['sha256'])
    root = Path(plan['output_root'])
    terminal = json.loads((root / 'TERMINAL.json').read_text())
    assert (root / 'CLAIM.json').exists() and not (root / 'RESULT.json').exists()
    assert terminal['status'] == 'FAILED_CONSUMED' and terminal['exit_code'] == 1
    assert terminal['error'] == 'observed malformed source header'


@pytest.mark.parametrize('bad_dtype', [False, True])
def test_raw_tape_reconstruction_checks_dtype_inventory_and_axis(tmp_path, bad_dtype):
    from gx1.contracts.market_state_native_m5_targets_v1 import TIMEFRAMES
    tick = 300_000_000_000
    arrays = {'issue_ns': np.array([tick, 2 * tick], np.int64),
              'source_row': np.array([0, 1], np.int64),
              'ohlc': np.array([[10., 12., 9., 11.], [11., 13., 10., 12.]], np.float32 if bad_dtype else np.float64),
              'source_gap': np.array([False, False])}
    for tf in TIMEFRAMES:
        values = {'bar_start_ns': np.array([0], np.int64), 'available_ns': np.array([tick], np.int64),
                  'open_available_ns': np.array([tick], np.int64), 'ohlc': arrays['ohlc'][:1].astype(np.float64),
                  'previous_open': np.array([np.nan]), 'previous_close': np.array([np.nan]),
                  'open_sign': np.array([0], np.int8), 'close_sign': np.array([0], np.int8),
                  'observed_previous': np.array([False]), 'm5_count': np.array([1], np.int64),
                  'source_gap': np.array([False])}
        arrays.update({'bars_' + tf + '_' + key: value for key, value in values.items()})
    archive = tmp_path / 'RAW.npz'; np.savez(archive, **arrays)
    result = tmp_path / 'RESULT.json'
    result.write_text(json.dumps({'report': {'array_shapes': {k: list(v.shape) for k, v in arrays.items()}}}))
    source = tmp_path / 'SOURCE.json'
    source.write_text(json.dumps({'source_spec': {'manifest': {'path': '/synthetic/native.json', 'sha256': 'c' * 64},
                                                    'cutoff_ns': 3 * tick}}))
    plan = {'inputs': {'raw_result': r.ref(result), 'raw_plan': r.ref(source), 'raw_tape': r.ref(archive)}}
    if bad_dtype:
        with pytest.raises(ValueError, match='RAW_ARRAY_DTYPE_ohlc'):
            r.load_tape(plan)
    else:
        tape = r.load_tape(plan)
        assert len(tape.issue_ns) == 2 and tape.cutoff_ns == 3 * tick
        assert tape.ohlc.dtype == np.float64 and not tape.ohlc.flags.writeable


@pytest.mark.parametrize('changed,accepted', [('NEXT_RUN_POLICY.json', True),
                                             ('CURRENT_HANDOVER.md', True),
                                             ('gx1/audit/native_m5_price_path_research_v1.py', False)])
def test_runtime_status_updates_do_not_authorize_source_mutation(gate_context, monkeypatch, changed, accepted):
    _, binding, _, _, _ = gate_context
    def git(*args):
        if args == ('branch', '--show-current'): return 'work/gx1-current'
        return changed if args == ('diff', '--name-only') else ''
    monkeypatch.setattr(r, 'git', git)
    if accepted:
        r.inspect(binding['path'], binding['sha256'], admitted=False)
    else:
        with pytest.raises(ValueError, match='FROZEN_SOURCE_NAMES'):
            r.inspect(binding['path'], binding['sha256'], admitted=False)


def test_unqualified_or_other_source_generation_blocks_before_payload(gate_context):
    _, binding, path, policy, _ = gate_context
    old = policy[r.STAGE]['source_qualification']
    q = Path(old['path']); value = json.loads(q.read_text())
    value['source_owners']['synthetic.py'] = 'd' * 64
    q.write_text(json.dumps(value)); policy[r.STAGE]['source_qualification'] = r.ref(q)
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='SOURCE_QUALIFICATION_SCOPE'):
        r.inspect(binding['path'], binding['sha256'], admitted=False)


@pytest.mark.parametrize('parent_complete', [False, True])
def test_raw_uses_new_gate_and_requires_consumed_physical_parent(gate_context, monkeypatch, parent_complete):
    import copy
    plan, old_binding, policy_path, policy, _ = gate_context
    parent_terminal = {'path': str(policy_path.parent / 'OLD_TERMINAL.json'), 'sha256': 'e' * 64}
    raw = copy.deepcopy(plan); raw.update(name='RAW_001', kind='raw', stage=r.STAGE + '_raw_001',
        output_root=str(r.EVIDENCE / 'RAW_001'), parent_qualification_terminal=parent_terminal,
        parent_qualification_FINAL={'receipt': {'path': '/synthetic/final.json', 'sha256': 'f' * 64}})
    path = r.EVIDENCE / 'RAW_001_PLAN.json'; path.write_text(json.dumps(raw)); binding = r.ref(path)
    gate = copy.deepcopy(policy[r.STAGE]); gate['plan'] = binding; policy[raw['stage']] = gate
    policy[r.STAGE].update(status='CLOSED_CONSUMED_COMPLETE' if parent_complete else 'ADMITTED_ONE_USE',
        remaining_invocations=0 if parent_complete else 1, claimed_invocations=1, completed_invocations=1,
        FINAL_backup_verified=parent_complete, terminal=parent_terminal, FINAL_backup=raw['parent_qualification_FINAL'])
    policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(r, 'build_raw_dataset_plan', lambda sequence: raw)
    if parent_complete:
        checked, _, _ = r.inspect(binding['path'], binding['sha256'], admitted=False)
        assert checked['kind'] == 'raw'
        assert json.loads(policy_path.read_text())[r.STAGE]['plan'] == old_binding
    else:
        with pytest.raises(ValueError, match='CLOSED_QUALIFIED_PARENT'):
            r.inspect(binding['path'], binding['sha256'], admitted=False)
