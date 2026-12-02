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
    monkeypatch.setattr(r, '_firewall_state', lambda: {'denied_attempts': 0, 'denied_operations': {}, 'contract': {}})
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


@pytest.fixture
def event_base(tmp_path, monkeypatch):
    """Synthetic metadata only; payload must not be opened by plan builders."""
    import copy
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.audit import native_m5_price_path_dataset_v1 as d
    inputs_root = tmp_path / 'metadata'; inputs_root.mkdir()
    source_ref = {'path': '/synthetic/native.json', 'sha256': 'a' * 64}
    tape_ref = {'path': '/synthetic/tape.npz', 'sha256': 'b' * 64}
    issue_header = {'shape': [354550], 'dtype': '<i8', 'sha256': 'c' * 64}
    state_ref = r.publish_json(inputs_root, 'state.json', {
        'array_headers': {'issue_ns': issue_header}, 'TRAIN_issue_ns_sha256': issue_header['sha256']})
    inputs = {'state_dataset': state_ref, 'native_manifest': source_ref, 'raw_tape': tape_ref}
    folds, complete_folds, generated = {}, {}, []
    counts = {'F1': (70579, 70881), 'F2': (141460, 70684), 'F3': (212144, 71208), 'F4': (283352, 70922)}
    def synthetic(name):
        return {'path': '/synthetic/' + name, 'sha256': 'd' * 64}
    for fold, populations in counts.items():
        manifest = {}; old = {}
        for pop, count in zip(('fit', 'score'), populations):
            manifest[pop] = {'rows': count, 'arrays': synthetic(fold + pop + '.npz'),
                             'certificate': synthetic(fold + pop + '.json')}
            old[pop] = {'original_arrays': manifest[pop]['arrays'], 'original_certificate': manifest[pop]['certificate']}
        inputs[fold + '_manifest'] = r.publish_json(inputs_root, fold + '.json', manifest)
        out = {'index_arrays': synthetic(fold + 'index.npz'), 'levels': synthetic(fold + 'levels.json')}
        complete_folds[fold] = out
        folds[fold] = {**out, 'old_fold_manifest': inputs[fold + '_manifest'], 'populations': old}
        generated += list(out.values())
    targets = synthetic('RAW_TARGETS.npz')
    headers = r.publish_json(inputs_root, 'headers.json', {'issue_ns': issue_header})
    cert = r.publish_json(inputs_root, 'cert.json', {'arrays': targets, 'array_headers': headers,
        'native_manifest': source_ref, 'raw_tape': tape_ref, 'source_dataset': state_ref})
    coverage = synthetic('coverage.json')
    value = {'rows': 354550, 'issue_ns_sha256': issue_header['sha256'], 'raw_targets': targets,
             'raw_array_headers': headers, 'raw_certificate': cert, 'coverage': coverage, 'folds': folds}
    dataset = r.publish_json(inputs_root, 'dataset.json', value)
    complete = r.publish_json(inputs_root, 'complete.json', {
        'schema_version': d.SCHEMA + '_phase_complete', 'status': 'COMPLETE', 'materialization_stage': 'raw',
        **{k: value[k] for k in ('rows', 'issue_ns_sha256', 'raw_targets', 'raw_array_headers', 'raw_certificate', 'coverage')},
        'dataset': dataset, 'fold_outputs': complete_folds})
    raw = {**value, 'status': 'COMPLETE_FULL_POPULATION_RAW_TARGET_MEASUREMENT', 'materialization_stage': 'raw',
        'raw_continuous_gathers': 1, 'event_projections': 0, 'statistical_level_fit_populations': 4,
        'target_contract': issue_path_contract(), 'cutoff_ns': d.CUTOFF_NS, 'logical_original_rows': 991230,
        'phase_completion': complete, 'dataset': dataset}
    generated += [complete, dataset, targets, headers, cert, coverage]
    files = {binding['path']: binding for binding in generated}
    refs = {key: synthetic(key + '.json') for key in
            ('terminal', 'result', 'plan', 'claim', 'FINAL_receipt', 'FINAL_manifest')}
    base = {'name': 'QUALIFICATION_001', 'kind': 'qualification', 'stage': r.STAGE,
        'inputs': inputs, 'target_contract': issue_path_contract(), 'execution': {'internal_seconds': 900},
        'source_owners': {'synthetic.py': 'e' * 64}, 'query_rule': 'old', 'batch_rows': 96}
    reference = inputs_root / 'REFERENCE_PLAN.json'; reference.write_text('{}')
    monkeypatch.setattr(r, 'REFERENCE_PLAN', reference)
    monkeypatch.setattr(r, 'build_qualification_plan', lambda sequence: copy.deepcopy(base))
    monkeypatch.setattr(r, '_closed_evidence', lambda *args: (copy.deepcopy(raw), {}, copy.deepcopy(refs), copy.deepcopy(files)))
    monkeypatch.setattr(r, 'EVIDENCE', tmp_path / 'evidence')
    return raw, base, refs, files


def test_event_probe_builder_flattens_all_raw_dependencies_and_uses_fresh_gate(event_base):
    raw, _, refs, _ = event_base
    plan = r.build_events_probe_plan(1)
    assert plan['name'] == 'EVENTS_PROBE_001' and plan['kind'] == 'events_probe'
    assert plan['stage'] == r.STAGE + '_events_probe_001'
    assert plan['materialization_stage'] == 'events_probe' and plan['execution']['internal_seconds'] == 900
    assert plan['expected_logical_rows'] == 991230 and plan['expected_probe_rows'] == 1536
    assert plan['fits'] == plan['statistical_level_fit_populations'] == plan['raw_continuous_gathers'] == 0
    assert plan['inputs']['raw_parent'] == raw['phase_completion']
    for key, binding in refs.items(): assert plan['inputs']['raw_parent_' + key] == binding
    for fold in ('F1', 'F2', 'F3', 'F4'):
        assert plan['inputs'][fold + '_fit_levels'] == raw['folds'][fold]['levels']
        assert plan['inputs'][fold + '_raw_index_arrays'] == raw['folds'][fold]['index_arrays']
    assert plan['inputs']['raw_parent_targets'] == raw['raw_targets']
    assert all(set(binding) == {'path', 'sha256'} for binding in plan['inputs'].values())


def test_changed_raw_completion_or_missing_final_payload_member_blocks_plan(event_base):
    raw, _, _, files = event_base
    del files[raw['raw_targets']['path']]
    with pytest.raises(ValueError, match='RAW_FINAL_GENERATED_CONTENTS'):
        r.build_events_probe_plan(1)


@pytest.mark.parametrize('seconds,accepted', [(2.0, True), (0., False), (float('inf'), False)])
def test_full_events_budget_requires_measured_same_source_closed_probe(event_base, monkeypatch, tmp_path, seconds, accepted):
    import copy
    _, _, _, _ = event_base
    plan = r._events_base_plan(1)
    probe_plan = copy.deepcopy(plan)
    refs = {key: {'path': '/synthetic/probe_' + key + '.json', 'sha256': 'f' * 64}
            for key in ('terminal', 'result', 'plan', 'claim', 'FINAL_receipt', 'FINAL_manifest')}
    root = tmp_path / 'probe'; root.mkdir()
    # Strict JSON cannot publish infinity: the finite guard is also checked with
    # an in-memory synthetic completion, without claiming genuine measurements.
    phase = {'status': 'COMPLETE', 'materialization_stage': 'events_probe', 'raw_parent': plan['inputs']['raw_parent'],
             'logical_query_rows': 1536, 'projection_seconds': seconds}
    phase_ref = {'path': '/synthetic/probe_phase.json', 'sha256': 'a' * 64}
    probe = {'status': 'COMPLETE_GENUINE_EVENT_PROJECTION_PROBE', 'projection_seconds': seconds,
        'logical_query_rows': 1536, 'expected_logical_rows': 991230, 'raw_continuous_gathers': 0,
        'statistical_level_fit_populations': 0, 'target_contract': plan['target_contract'],
        'raw_parent': plan['inputs']['raw_parent'], 'phase_completion': phase_ref}
    monkeypatch.setattr(r, '_events_base_plan', lambda sequence: copy.deepcopy(plan))
    monkeypatch.setattr(r, '_closed_evidence', lambda *args: (copy.deepcopy(probe), copy.deepcopy(probe_plan),
                                                            copy.deepcopy(refs), {phase_ref['path']: phase_ref}))
    original_read = r.read
    monkeypatch.setattr(r, 'read', lambda binding: copy.deepcopy(phase) if binding == phase_ref else original_read(binding))
    if accepted:
        result = r.build_events_plan(1)
        assert result['execution']['internal_seconds'] == 2191
        assert result['runtime_budget_basis']['measured_projection_seconds'] == 2.
        assert result['inputs']['events_probe_parent_phase_completion'] == phase_ref
        assert result['stage'] == r.STAGE + '_events_001'
    else:
        with pytest.raises(ValueError, match='MEASURED_SAME_SOURCE_EVENT_PROBE'):
            r.build_events_plan(1)


@pytest.mark.parametrize('kind', ['events_probe', 'events'])
def test_event_routes_keep_prior_gates_consumed_and_require_new_one_use_gate(gate_context, monkeypatch, kind):
    import copy
    plan, old_ref, policy_path, policy, _ = gate_context
    terminal = {'path': '/synthetic/raw_terminal.json', 'sha256': 'a' * 64}
    final = {'receipt': {'path': '/synthetic/final.json', 'sha256': 'b' * 64}}
    name = 'EVENTS_PROBE_001' if kind == 'events_probe' else 'EVENTS_001'
    value = copy.deepcopy(plan)
    value.update(name=name, kind=kind, stage=r.STAGE + '_' + kind + '_001', output_root=str(r.EVIDENCE / name),
                 parent_raw_terminal=terminal, parent_raw_FINAL=final)
    if kind == 'events':
        value.update(parent_events_probe_terminal=terminal, parent_events_probe_FINAL=final)
    path = r.EVIDENCE / (name + '_PLAN.json'); path.write_text(json.dumps(value)); binding = r.ref(path)
    own = copy.deepcopy(policy[r.STAGE]); own['plan'] = binding; policy[value['stage']] = own
    closed = {'status': 'CLOSED_CONSUMED_COMPLETE', 'remaining_invocations': 0, 'max_invocations': 1,
        'claimed_invocations': 1, 'completed_invocations': 1, 'execution_authorized': False, 'training_authorized': False,
        'TEST_authorized': False, 'relaunch_authorized': False, 'FINAL_backup_verified': True,
        'terminal': terminal, 'FINAL_backup': final}
    policy[r.STAGE + '_raw_001'] = copy.deepcopy(closed)
    if kind == 'events': policy[r.STAGE + '_events_probe_001'] = copy.deepcopy(closed)
    policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(r, 'build_events_probe_plan' if kind == 'events_probe' else 'build_events_plan', lambda sequence: value)
    checked, _, _ = r.inspect(binding['path'], binding['sha256'], admitted=False)
    assert checked['kind'] == kind and json.loads(policy_path.read_text())[r.STAGE]['plan'] == old_ref
    with pytest.raises(ValueError, match='EXACT_ONE_USE_GATE'):
        r.inspect(binding['path'], binding['sha256'], admitted=True)
    policy[r.STAGE + '_raw_001']['remaining_invocations'] = 1; policy_path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='CLOSED_EVENT_PARENT_GATE'):
        r.inspect(binding['path'], binding['sha256'], admitted=False)


def test_genuine_probe_path_calls_all_eight_own_cutoffs_without_regather_or_refit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gx1.audit import native_m5_price_path_dataset_v1 as d
    issues = 1609459200000000000 + np.arange(200, dtype=np.int64) * 300_000_000_000
    raw = {'issue_ns': issues}; axes = {}; manifests = {}; inputs = {}; cutoffs = []
    for j, fold in enumerate(('F1', 'F2', 'F3', 'F4')):
        manifests[fold] = {}
        for k, pop in enumerate(('fit', 'score')):
            cutoff = int(issues[-1] + (j * 2 + k + 1) * 300_000_000_000); cutoffs.append(cutoff)
            descriptor = {'rows': 200, 'lower_ns': int(issues[0]), 'upper_ns': cutoff,
                          'issue_ns_sha256': r.digest(issues), 'source_rows_sha256': 'a' * 64}
            manifests[fold][pop] = descriptor
            axes[fold + '_' + pop] = {'issue_ns': issues, 'source_rows': np.arange(200, dtype=np.int64),
                'union_rows': np.arange(200, dtype=np.int64), 'descriptor': descriptor,
                'arrays': {'path': '/synthetic/axes.npz', 'sha256': 'b' * 64},
                'certificate': {'path': '/synthetic/cert.json', 'sha256': 'c' * 64}}
        inputs[fold + '_fit_levels'] = {'path': '/synthetic/' + fold + 'levels.json', 'sha256': 'd' * 64}
    calls = []
    monkeypatch.setattr(d, '_load_raw_parent', lambda *args: ({}, raw, np.arange(200, dtype=np.int64)))
    monkeypatch.setattr(d, '_axes', lambda *args: ({}, manifests, axes, issues, np.arange(200, dtype=np.int64)))
    monkeypatch.setattr(d, '_clock', lambda *args: ())
    source = {'path': '/synthetic/source.json', 'sha256': 'e' * 64}
    def load_levels(binding, *, expected):
        return ({'native_source_ref': source, 'fit_cutoff_ns': expected['upper_ns'],
                 'fit_issue_ns_sha256': expected['issue_ns_sha256'], 'target_contract_sha256': 'f' * 64},
                np.ones((5, 2, 4), np.float64), np.ones((5, 2, 4), np.bool_))
    monkeypatch.setattr(d, '_load_levels', load_levels)
    monkeypatch.setattr(d, 'model_schema', lambda *args: {})
    def project(_raw, rows, *, cutoff_ns, **kwargs):
        calls.append((rows.copy(), cutoff_ns)); return {'issue_ns': issues[rows]}
    monkeypatch.setattr(d, 'project_raw', project)
    monkeypatch.setattr(d, 'project_events', lambda path, *args: {'hit': np.zeros((len(path['issue_ns']), 5, 2, 4), np.bool_)})
    def generic(path, *args):
        n = len(path['issue_ns'])
        return {'issue_ns': path['issue_ns'], 'regression': np.full((n, 35), np.nan),
                'regression_mask': np.zeros((n, 35), np.bool_), 'regression_available_ns': np.full((n, 35), -1, np.int64),
                'event': np.zeros((n, 40), np.bool_), 'event_mask': np.zeros((n, 40), np.bool_),
                'event_available_ns': np.full((n, 40), -1, np.int64)}
    monkeypatch.setattr(d, '_generic', generic); monkeypatch.setattr(d, 'model_targets', lambda *args: None)
    monkeypatch.setattr(d, 'fit_levels', lambda *args, **kwargs: pytest.fail('no level refit allowed'))
    tape = SimpleNamespace(source_ref=source, gather_issue_path=lambda *args, **kwargs: pytest.fail('no continuous regather'))
    inputs['raw_parent'] = {'path': '/synthetic/complete.json', 'sha256': 'a' * 64}
    plan = {'inputs': inputs, 'target_contract': {'contract_sha256': 'f' * 64},
            'expected_probe_rows': 1536, 'expected_logical_rows': 991230}
    report = r.events_probe(plan, tmp_path, tape)
    assert [cutoff for _, cutoff in calls] == cutoffs and len(calls) == 8
    assert all(len(rows) == 192 and 96 not in rows and 104 in rows for rows, _ in calls)
    assert report['logical_query_rows'] == 1536 and report['projection_seconds'] > 0
    assert report['raw_continuous_gathers'] == report['statistical_level_fit_populations'] == 0
    assert r.read(report['phase_completion'])['materialization_stage'] == 'events_probe'


def test_closed_parent_requires_physical_FINAL_and_result_bookends(tmp_path, monkeypatch):
    root = tmp_path / 'RAW_001'; root.mkdir()
    name = 'RAW_001'; stage = r.STAGE + '_raw_001'
    plan = r.publish_json(tmp_path, name + '_PLAN.json', {'kind': 'raw', 'name': name, 'stage': stage})
    claim = r.publish_json(root, 'CLAIM.json', {'plan': plan})
    result = r.publish_json(root, 'RESULT.json', {'plan': plan, 'claim': claim,
        'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
        'NN_forwards': 0, 'model_fits': 0, 'normalization_fits': 0, 'prior_fits': 0, 'optimizer_updates': 0,
        'TEST_accessed': False, 'M1_used': False})
    terminal = r.publish_json(root, 'TERMINAL.json', {'status': 'COMPLETE', 'exit_code': 0,
        'source_unchanged': True, 'test_data_used': False, 'result': result, 'plan': plan, 'claim': claim})
    manifest = r.publish_json(tmp_path, 'FINAL_MANIFEST.json', {'label': 'FINAL', 'plan': plan,
        'files': [dict(binding) for binding in (plan, claim, result, terminal)]})
    receipt = r.publish_json(tmp_path, 'FINAL_RECEIPT.json', {'label': 'FINAL', 'plan': plan,
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'manifest_sha256': manifest['sha256']})
    policy = {stage: {'status': 'CLOSED_CONSUMED_COMPLETE', 'execution_authorized': False,
        'training_authorized': False, 'TEST_authorized': False, 'relaunch_authorized': False,
        'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
        'FINAL_backup_verified': True, 'terminal': terminal, 'result': result, 'plan': plan,
        'FINAL_backup': {'receipt': receipt, 'manifest': manifest}}}
    path = tmp_path / 'policy.json'; path.write_text(json.dumps(policy))
    monkeypatch.setattr(r, 'POLICY', path); monkeypatch.setattr(r, 'EVIDENCE', tmp_path)
    assert r._closed_evidence(name, 'raw', stage)[2]['terminal'] == terminal
    Path(receipt['path']).write_text('{}')
    with pytest.raises(ValueError, match='INPUT_SHA'):
        r._closed_evidence(name, 'raw', stage)


@pytest.mark.parametrize('kind', ['events_probe', 'events'])
@pytest.mark.parametrize('statistical_fits', [0, 1])
def test_new_event_run_dispatch_completion_and_metadata_without_any_fit(tmp_path, monkeypatch, kind, statistical_fits):
    monkeypatch.setattr(r, '_firewall_state', lambda: {'denied_attempts': 0, 'denied_operations': {}, 'contract': {}})
    from gx1.audit import native_m5_price_path_dataset_v1 as d
    from gx1.contracts import gx1_capped_execution_v1 as cap
    monkeypatch.setattr(cap, 'require_capped_cpu_research_producer_execution', lambda: {'scope': 'synthetic'})
    parent = r.publish_json(tmp_path, 'RAW_PARENT.json', {'scope': 'synthetic'})
    policy = tmp_path / 'policy.json'; policy.write_text('{}'); monkeypatch.setattr(r, 'POLICY', policy)
    policy_ref = r.ref(policy); output = tmp_path / 'output'
    plan = {'kind': kind, 'stage': r.STAGE + '_' + kind + '_001', 'materialization_stage': kind,
        'output_root': str(output), 'execution': {'internal_seconds': 900}, 'expected_logical_rows': 991230,
        'source_owners': {}, 'inputs': {'raw_parent': parent}}
    plan_ref = {'path': '/synthetic/PLAN.json', 'sha256': 'a' * 64}
    monkeypatch.setattr(r, 'inspect', lambda *args, **kwargs: (plan, plan_ref, policy_ref))
    monkeypatch.setattr(r, 'load_tape', lambda *args: object())
    def produce(_plan, root, _tape):
        dataset = r.publish_json(root, 'DATASET.json', {'scope': 'synthetic'})
        phase = r.publish_json(root, 'PHASE.json', {'status': 'COMPLETE', 'materialization_stage': kind,
                                                   'raw_parent': parent, 'dataset': dataset})
        return {'phase_completion': phase, 'dataset': dataset, 'event_projections': 8,
            'raw_continuous_gathers': 0, 'statistical_level_fit_populations': statistical_fits,
            'model_fits': 0, 'normalization_fits': 0, 'prior_fits': 0, 'NN_forwards': 0, 'optimizer_updates': 0}
    monkeypatch.setattr(r, 'events_probe', produce)
    monkeypatch.setattr(d, 'materialize_events', produce)
    monkeypatch.setattr(d, 'materialize', lambda *args: pytest.fail('new event route must not enter RAW dispatch'))
    monkeypatch.setattr(r, 'qualification', lambda *args: pytest.fail('consumed Q route must not be reused'))
    if statistical_fits:
        with pytest.raises(ValueError, match='EVENT_PHASE_COMPLETION_AND_ZERO_FIT'):
            r.run(plan_ref['path'], plan_ref['sha256'])
        terminal = r.read(r.ref(output / 'TERMINAL.json'))
        assert terminal['status'] == 'FAILED_CONSUMED' and not (output / 'RESULT.json').exists()
    else:
        terminal = r.run(plan_ref['path'], plan_ref['sha256'])
        result = r.read(terminal['result'])
        assert result['stage'] == plan['stage'] and result['source_owners'] == {}
        assert result['phase_completion'] == r.ref(output / 'PHASE.json')
        assert result['firewall_denied_attempts'] == 0 and result['firewall_denied_operations'] == {}
        assert result['clean_process_io_firewall']['denied_attempts'] == 0
        assert result['clean_process_io_firewall']['denied_operations'] == {} and result['test_data_used'] is False
        if kind == 'events': assert result['logical_original_rows'] == 991230


def test_nonzero_initial_firewall_blocks_before_capacity_or_claim(monkeypatch):
    from gx1.contracts import gx1_capped_execution_v1 as cap
    monkeypatch.setattr(r, '_firewall_state', lambda: {'denied_attempts': 1, 'denied_operations': {'open': 1}, 'contract': {}})
    monkeypatch.setattr(cap, 'require_capped_cpu_research_producer_execution', lambda: pytest.fail('initial firewall must run first'))
    with pytest.raises(ValueError, match='INITIAL_ZERO_IO_FIREWALL'):
        r.run('/synthetic/unused.json', 'a' * 64)


def test_final_forbidden_attempt_is_recorded_as_failed_consumed_not_complete(tmp_path, monkeypatch):
    from gx1.contracts import gx1_capped_execution_v1 as cap
    state = {'denied_attempts': 0, 'denied_operations': {}, 'contract': {}}
    monkeypatch.setattr(r, '_firewall_state', lambda: state)
    monkeypatch.setattr(cap, 'require_capped_cpu_research_producer_execution', lambda: {})
    policy = tmp_path / 'policy.json'; policy.write_text('{}'); monkeypatch.setattr(r, 'POLICY', policy)
    plan = {'kind': 'qualification', 'output_root': str(tmp_path / 'failed'), 'execution': {'internal_seconds': 900},
            'source_owners': {}, 'inputs': {}}
    binding = {'path': '/synthetic/plan.json', 'sha256': 'a' * 64}
    monkeypatch.setattr(r, 'inspect', lambda *args, **kwargs: (plan, binding, r.ref(policy)))
    def denied(_plan):
        state['denied_attempts'] = 1; state['denied_operations'] = {'open': 1}
        return {'status': 'synthetic'}
    monkeypatch.setattr(r, 'qualification', denied)
    with pytest.raises(ValueError, match='FINAL_ZERO_IO_FIREWALL'):
        r.run(binding['path'], binding['sha256'])
    terminal = r.read(r.ref(Path(plan['output_root']) / 'TERMINAL.json'))
    assert terminal['status'] == 'FAILED_CONSUMED'
    assert terminal['firewall_denied_attempts'] == 1 and terminal['firewall_denied_operations'] == {'open': 1}
    assert not (Path(plan['output_root']) / 'RESULT.json').exists()
