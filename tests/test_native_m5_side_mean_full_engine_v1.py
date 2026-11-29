"""Source projection and CPU-only fake integration; never import a project model."""
import ast
import builtins
import copy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / 'gx1/audit/native_provider_hlc_learning_v1.py'
ANCHOR = 'c5d148eea28dd43341af5ef5948934580e3b923e'
MARKER = 'GX1 M5 SIDE MEAN FULL ENGINE 20261128'


def legacy_projection(source):
    lines = []
    active = False
    for line in source.splitlines(keepends=True):
        if line.startswith('# BEGIN ' + MARKER):
            assert not active
            active = True
        elif line.startswith('# END ' + MARKER):
            assert active
            active = False
        elif not active:
            lines.append(line)
    assert not active
    result = ''.join(lines)
    replacements = [
        (',m5_side_mean_scope=None', ''),
        ("m5_state['physical_metadata']if m5_state is not None else plan['metadata']", "plan['metadata']"),
        ("(canonical_schedule['logical_batches']if m5_state is not None else plan['schedule']['logical_batches'])", "plan['schedule']['logical_batches']"),
        ("m5_state['physical_metadata']['architecture']if m5_state is not None else plan['metadata']['architecture']", "plan['metadata']['architecture']"),
        (",**({'training_objective':'M5_side_mean'}if m5_state is not None else{})", ''),
        ("-(m5_state.get('starting_cursor',0)if m5_state is not None else 0)", ''),
        ("m5_state['initial_reference']if m5_state is not None else plan['initial_reference']", "plan['initial_reference']"),
        ("m5_state['trajectory']if m5_state is not None else trajectory(plan)", "trajectory(plan)"),
        ("m5_state['steps']if m5_state is not None else[]", '[]'),
        ("m5_state['scores']if m5_state is not None else{'INITIAL':", "{'INITIAL':"),
        ("if m5_state is None or m5_state['lane']=='main':checkpoint(0,'INITIAL.pt')", "checkpoint(0,'INITIAL.pt')"),
        ("m5_owner.step(model=model,optimizer=optimizer,packet=packet,plan=plan,counts=counts,logical_index=j,full_batch_index=m5_state['full_batch_indices'][j],state=m5_state)if m5_state is not None else train.training_step(model,optimizer,packet,plan,counts,j)", "train.training_step(model,optimizer,packet,plan,counts,j)"),
    ]
    for current, original in replacements:
        expected = 2 if current == ',m5_side_mean_scope=None' else 1
        assert result.count(current) == expected, current
        result = result.replace(current, original, expected)
    return result


def test_exact_old_file_bytes_and_AST_after_explicit_projection():
    original = subprocess.check_output(['git', 'show', ANCHOR + ':gx1/audit/native_provider_hlc_learning_v1.py'], cwd=REPO).decode()
    projected = legacy_projection(ENGINE.read_text())
    assert projected == original
    assert ast.dump(ast.parse(projected), include_attributes=False) == ast.dump(ast.parse(original), include_attributes=False)


def test_one_constructor_default_none_and_explicit_keyword_only_scope():
    tree = ast.parse(ENGINE.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'physical_all_tf')
    assert [x.arg for x in fn.args.kwonlyargs] == ['order_scope', 'm5_side_mean_scope']
    assert all(isinstance(x, ast.Constant) and x.value is None for x in fn.args.kw_defaults)
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'build_native_future_state_model']
    assert len(calls) == 1
    policy = next(x.value for x in calls[0].keywords if x.arg == 'backbone_gradient_policy')
    assert isinstance(policy, ast.Constant) and policy.value is None
    resume = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'physical_all_tf_resume')
    assert [x.arg for x in resume.args.kwonlyargs] == ['order_scope', 'm5_side_mean_scope']


def digest(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def state_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


class Handle:
    def __init__(self, callbacks, callback):
        self.callbacks, self.callback = callbacks, callback
        callbacks.append(callback)

    def remove(self):
        self.callbacks.remove(self.callback)


class Part:
    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, callback):
        return Handle(self.hooks, callback)


class Model(Part):
    def __init__(self, contract):
        super().__init__()
        self.backbone, self.readout = Part(), Part()
        self.research_objective, self.training = contract, True

    def state_dict(self):
        return {'synthetic': 'factory'}

    def parameters(self):
        return []

    def forward_once(self):
        for part in (self, self.backbone, self.readout):
            for callback in list(part.hooks):
                callback()


class Optimizer:
    def __init__(self, *args, **kwargs):
        self.state = {}

    def zero_grad(self, **kwargs):
        pass


def fake_flow(monkeypatch, *, scope='technical_tail', failure=None, finish_failure=False, bad_clock=False, starting_cursor=0):
    events = []
    rows = np.arange(354550, dtype=np.int64)
    issues = rows * np.int64(300000000000) + np.int64(1609459200000000000)
    batches = [rows[i:i + 96] for i in range(0, len(rows), 96)]
    full = {'logical_batches': 3694, 'batches_per_pass': 3694, 'optimizer_updates': 3694,
            'batch_source_rows_sha256': [digest(t) for t in batches],
            'batch_issue_ns_sha256': [digest(issues[t]) for t in batches],
            'update_flags': [True] * 3694}
    if bad_clock:
        full['batch_issue_ns_sha256'][-1] = 'wrong'
    is_main = scope in ('main', 'main_resume', None)
    assert scope == 'main_resume' or starting_cursor == 0
    n = 3694 - starting_cursor if is_main else 2
    schedule = full if is_main else {'logical_batches': 2, 'batches_per_pass': 2, 'optimizer_updates': 2, 'update_flags': [True, True]}
    cp_count = (sum(i > starting_cursor for i in range(256, 3694, 256)) + 2 if scope == 'main_resume' else (16 if scope is None else 17)) if is_main else 1
    limits = dict(model_forwards=n + (1385 if is_main else 0), backbone_forwards=n + (1385 if is_main else 0),
                  readout_forwards=n + (1385 if is_main else 0), backward_calls=n, optimizer_steps=n,
                  model_constructions=1, optimizer_constructions=1, feature_cache_payload_loads=1, target_archive_loads=1,
                  checkpoint_writes=cp_count, checkpoint_prepublication_loads=cp_count, checkpoint_readbacks=cp_count,
                  checkpoint_receipt_writes=cp_count, skipped_batches=0)
    if scope is not None:
        limits.update(truth_fields_decoded=14, observer_records=n, scoring_forwards=1385 if is_main else 0)
    if scope == 'main_resume':
        limits.update(checkpoint_loads=1, model_restores=1)
    plan = {'metadata': {'architecture': 'legacy', 'target_contract': {}}, 'model_contract': {'same': 'contract'},
            'initial_reference': {'model_state_sha256': state_sha({'synthetic': 'factory'}), 'rng_sha256': state_sha({'rng': 343})},
            'recipe': {'train_batch_rows': 96, 'eval_batch_rows': 256, 'optimizer': {}, 'checkpoint_every_optimizer_updates': 256},
            'schedule': schedule, 'limits': limits, 'inputs': {'baseline_result': 'old-baseline'},
            'execution': {'cuda_peak_reserved_bytes_max': 12884901888}}
    context = {'source_rows': rows, 'truth': {'issue_ns': issues}, 'normalization': {}, 'input_binding': {}, 'prior': {}, 'target_contract': {}}
    state = {'root': Path('/synthetic/current'), 'canonical_schedule': full, 'full_batch_indices': list(range(3694)) if is_main else [0, 3693],
             'physical_metadata': {'architecture': 'candidate'}, 'trajectory': {'schedule': schedule}, 'initial_reference': plan['initial_reference'],
             'scores': {'INITIAL': 'own-full-initial'}, 'schedule': schedule, 'lane': scope, 'steps': [], 'boundaries': [],
             'checkpoint_receipts': [], 'actual_full_clock_validated': False, 'report': None}
    if scope == 'main_resume':
        state.update(starting_cursor=starting_cursor, original_binding={'path': 'synthetic-original-main.json', 'sha256': 'original'})
    holder = {}

    def need(ok, why):
        if not ok:
            raise ValueError(why)

    def build_model(**kwargs):
        events.append(('factory', kwargs))
        holder['model'] = Model(plan['model_contract'])
        return holder['model']

    def packet(ctx, take):
        activity = np.ones((len(take), 5), dtype=np.bool_)
        if len(take) == 22:
            activity[:] = False
            activity.ravel()[:50] = True
        return {'features': {}, 'truth': {'issue_ns': issues[take], 'activity_known': activity,
                'side_counts': [11, 9, 10, 0, 0] if len(take) == 22 else [60] * 5}}

    def step(model, optimizer, packet, p, counts, index):
        model.forward_once()
        if failure == 'step' and index == 1:
            raise ValueError('ORIGINAL_STEP_FAILURE')
        counts['backward_calls'] += 1
        counts['optimizer_steps'] += 1
        return {'logical_step': index + 1, 'skip_update': False}

    def make_checkpoint(model, optimizer, **kwargs):
        return {'cursor': kwargs['cursor'], 'steps': copy.deepcopy(kwargs['steps']), 'scores': copy.deepcopy(kwargs['scores']), 'trajectory': kwargs['trajectory'], 'original_plan_ref': kwargs['original_plan_ref']}

    def publish_cp(name, cp, counts):
        for key in ('checkpoint_writes', 'checkpoint_prepublication_loads', 'checkpoint_readbacks', 'checkpoint_receipt_writes'):
            counts[key] += 1
        events.append(('checkpoint', str(name), cp))
        return {'path': str(name), 'sha256': 'synthetic'}

    def bind_engine(selected, p, binding, live):
        events.append(('bind', selected))
        assert selected in ('technical_tail', 'main', 'main_resume')
        return state

    def observed_step(**kw):
        assert kw['state']['actual_full_clock_validated']
        assert kw['full_batch_index'] == state['full_batch_indices'][kw['logical_index']]
        truth = kw['packet']['truth']
        if kw['full_batch_index'] == 3693:
            assert len(truth['issue_ns']) == 22 and int(truth['activity_known'].sum()) == 50
            assert truth['side_counts'] == [11, 9, 10, 0, 0]
        events.append(('step', kw['logical_index'], kw['full_batch_index'], len(truth['issue_ns'])))
        result = step(kw['model'], kw['optimizer'], kw['packet'], kw['plan'], kw['counts'], kw['logical_index'])
        kw['counts']['observer_records'] += 1
        state['boundaries'].append(kw['full_batch_index'])
        return result

    def checkpoint(**kw):
        assert state['actual_full_clock_validated'] and state['make_checkpoint'] is kw['make_checkpoint']
        cp = kw['make_checkpoint'](kw['cursor'])
        assert len(cp['steps']) == kw['cursor']
        if failure == 'checkpoint':
            raise ValueError('ORIGINAL_CHECKPOINT_FAILURE')
        value = publish_cp(kw['root'] / kw['name'], cp, kw['counts'])
        state['checkpoint_receipts'].append(value)
        return value

    def score_final(**kw):
        events.append(('owner_score', kw['cursor']))
        assert state['checkpoint_receipts'][-1]['path'].endswith('PRE_EVAL3694.pt')
        if failure == 'score':
            raise ValueError('ORIGINAL_SCORE_FAILURE')
        for _ in range(1385):
            kw['model'].forward_once()
        kw['counts']['scoring_forwards'] = 1385
        state['scores']['FINAL3694'] = 'own-score'
        checkpoint(model=kw['model'], optimizer=kw['optimizer'], make_checkpoint=kw['make_checkpoint'], cursor=3694,
                   name='FINAL3694.pt', root=kw['root'], counts=kw['counts'], binding={}, state=state)
        return {'counts': kw['counts'], 'full_V3_review': True, 'all_checkpoint_receipts': state['checkpoint_receipts']}

    def finish(**kw):
        events.append(('finish', kw['completed'], kw['error']))
        assert kw['state'] is state
        assert not holder['model'].hooks and not holder['model'].backbone.hooks and not holder['model'].readout.hooks
        if finish_failure:
            raise RuntimeError('STATE_PUBLICATION_FAILURE')
        if state['report'] is not None:
            state['report']['state_invariants'] = 'synthetic-state-ref'
        return 'synthetic-state-ref'

    def old_score(model, ctx, **kwargs):
        events.append(('legacy_score',))
        for _ in range(1385):
            model.forward_once()
        return {'scores': {'per_tf': {tf: {task: {'count': 0} for task in ('activity', 'side')} for tf in ('M5', 'M15', 'H1', 'H4', 'D1')}}}, {}

    def restore_engine(**kw):
        assert scope == 'main_resume' and state['actual_full_clock_validated']
        state['steps'].extend({'logical_step': i + 1, 'skip_update': False, 'restored_original_prefix': True} for i in range(starting_cursor))
        kw['counts']['checkpoint_loads'] += 1
        kw['counts']['model_restores'] += 1
        events.append(('restore', starting_cursor))
        if failure == 'restore':
            raise ValueError('ORIGINAL_RESTORE_FAILURE')

    fake_owner = SimpleNamespace(bind_engine=bind_engine, step=observed_step, checkpoint=checkpoint, score_final=score_final, finish=finish, restore_engine=restore_engine)
    fake_torch = SimpleNamespace(optim=SimpleNamespace(AdamW=Optimizer), device=lambda x: x, cuda=SimpleNamespace(max_memory_reserved=lambda: 0))
    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'torch':
            return fake_torch
        if name == 'gx1.contracts.market_state_ta_integrated_model_v1':
            return SimpleNamespace(build_native_future_state_model=build_model)
        if name == 'gx1.contracts.market_state_ta_integrated_objective_v1':
            return SimpleNamespace(_native_future_state_truth=lambda truth, **kw: {'activity': truth['activity_known']})
        if name == 'gx1.audit' and fromlist == ('native_future_state_m5_side_mean_full_train_v1',):
            return SimpleNamespace(native_future_state_m5_side_mean_full_train_v1=fake_owner)
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    core = SimpleNamespace(digest=digest, state_sha=state_sha, training_rng=lambda: {'rng': 343},
                           all_score_batches=lambda values, size: [values[i:i + size] for i in range(0, len(values), size)],
                           future_cuda_seed_and_runtime=lambda p: events.append(('seed',)))
    train = SimpleNamespace(UPPER=1767225600000000000, TF=('M5', 'M15', 'H1', 'H4', 'D1'), training_step=step,
                            position=lambda schedule, cursor: {'optimizer_updates': cursor}, make_checkpoint=make_checkpoint,
                            publish_checkpoint_receipt=lambda path, cp, counts, **kw: publish_cp(path, cp, counts),
                            release_phase_allocator_cache=lambda *a, **kw: 'old-boundary')
    adapter = SimpleNamespace(load_context=lambda metadata: context, packet=packet, score_final=old_score)
    fake_np = SimpleNamespace(arange=np.arange, int64=np.int64, isclose=np.isclose,
                              savez_compressed=lambda stream, **kw: stream.write(b'synthetic-only'))
    env = {'Path': Path, 'copy': copy, 'time': SimpleNamespace(monotonic=lambda: 0), 'np': fake_np,
           'ALL_TF_ROOT': Path('/synthetic/legacy'), 'core': core, 'train': train, 'adapter': adapter, 'need': need,
           'trajectory': lambda p: {'legacy': True}, 'EXECUTION': plan['execution'],
           'pub': lambda root, name, value: {'path': str(root / name), 'sha256': 'synthetic'},
           'quality_panels': lambda ctx, outputs: {'all_TF': {tf: {task: {'count': 0} for task in ('activity', 'side')} for tf in train.TF}, 'all5_pooled_side_TRAIN_fit': 'UNKNOWN'}}
    tree = ast.parse(ENGINE.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'physical_all_tf')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(ENGINE), 'exec'), env)
    return env['physical_all_tf'], plan, state, events


def test_technical_fullclock_before_selection_and_tail_all_activity_denominator(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch)
    result = run(plan, {}, {}, {}, m5_side_mean_scope='technical_tail')
    assert [x[1:] for x in events if x[0] == 'step'] == [(0, 0, 96), (1, 3693, 22)]
    assert result is state['report'] and result['state_invariants'] == 'synthetic-state-ref'
    assert result['new_scoring_forwards'] == 0 and result['technical_weights_never_initializer'] is True
    assert [Path(x[1]).name for x in events if x[0] == 'checkpoint'] == ['POST_TAIL002.pt']
    assert not any(x[0] in ('legacy_score', 'owner_score') for x in events)
    assert next(x[1] for x in events if x[0] == 'factory')['training_objective'] == 'M5_side_mean'
    assert events[-1] == ('finish', True, None)


def test_full_mode_reuses_loop_17_checkpoints_and_1385_owner_score(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch, scope='main')
    result = run(plan, {}, {}, {}, m5_side_mean_scope='main')
    names = [Path(x[1]).name for x in events if x[0] == 'checkpoint']
    assert names == ['INITIAL.pt'] + ['UPDATE%06d.pt' % i for i in range(256, 3694, 256)] + ['PRE_EVAL3694.pt', 'FINAL3694.pt']
    assert result['full_V3_review'] is True and result['counts']['model_forwards'] == 5079
    assert result['counts']['observer_records'] == 3694 and result['counts']['scoring_forwards'] == 1385
    assert not any(x[0] == 'legacy_score' for x in events)
    assert state['steps'][-1]['logical_step'] == 3694
    assert result['state_invariants'] == 'synthetic-state-ref'


def test_default_calls_original_step_score_factory_and_no_new_owner(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch, scope=None)
    result = run(plan, {}, {}, {})
    assert result['counts'] == plan['limits']
    assert any(x[0] == 'legacy_score' for x in events)
    assert not any(x[0] in ('bind', 'finish', 'owner_score') for x in events)
    assert 'training_objective' not in next(x[1] for x in events if x[0] == 'factory')
    assert len([x for x in events if x[0] == 'checkpoint']) == 16


def test_bad_full_tail_clock_rejected_before_factory_and_subset(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch, bad_clock=True)
    with pytest.raises(ValueError, match='WHOLE_CLOCK_BINDING'):
        run(plan, {}, {}, {}, m5_side_mean_scope='technical_tail')
    assert state['actual_full_clock_validated'] is False
    assert not any(x[0] in ('factory', 'step', 'finish') for x in events)


def test_order_scope_and_new_scope_rejected_before_binding(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch)
    with pytest.raises(ValueError, match='M5_FULL_SCOPE_ORDER_EXCLUSIVE'):
        run(plan, {}, {}, {}, order_scope={}, m5_side_mean_scope='technical_tail')
    assert events == []


@pytest.mark.parametrize('failure,scope', [('step', 'technical_tail'), ('checkpoint', 'technical_tail'), ('score', 'main')])
def test_partial_failure_runs_finish_without_success_or_extra_work(monkeypatch, failure, scope):
    run, plan, state, events = fake_flow(monkeypatch, scope=scope, failure=failure)
    with pytest.raises(ValueError, match='ORIGINAL_' + failure.upper() + '_FAILURE') as error:
        run(plan, {}, {}, {}, m5_side_mean_scope=scope)
    assert events[-1] == ('finish', False, error.value)
    assert state['report'] is None
    assert state['make_checkpoint'](len(state['steps']))['cursor'] == len(state['steps'])
    if failure == 'step':
        assert len(state['steps']) == 1 and plan['limits']['optimizer_steps'] == 2
        assert state['counts']['optimizer_steps'] == 1 and state['counts']['model_forwards'] == 2


def test_original_step_error_survives_failed_state_publication(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch, failure='step', finish_failure=True)
    with pytest.raises(ValueError, match='ORIGINAL_STEP_FAILURE') as error:
        run(plan, {}, {}, {}, m5_side_mean_scope='technical_tail')
    assert events[-1] == ('finish', False, error.value)
    assert state['finish_error'] == {'type': 'RuntimeError', 'message': 'STATE_PUBLICATION_FAILURE'}


def test_failed_finish_cannot_publish_success(monkeypatch):
    run, plan, state, events = fake_flow(monkeypatch, finish_failure=True)
    with pytest.raises(RuntimeError, match='STATE_PUBLICATION_FAILURE'):
        run(plan, {}, {}, {}, m5_side_mean_scope='technical_tail')
    assert events[-1] == ('finish', True, None)


def test_composed_legacy_bridge_authenticates_old_anchor_and_rejects_external_drift():
    raw = ENGINE.read_bytes()
    tree = ast.parse(raw)
    env = {'hashlib': hashlib}

    def need(ok, why):
        if not ok:
            raise ValueError(why)

    env['need'] = need
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    env[target.id] = value
    original = subprocess.check_output(['git', 'show', env['ALL_TF_ANCHOR'] + ':' + env['SELF']], cwd=REPO)
    live = SimpleNamespace(raw=raw)

    class FakeRepo:
        def __truediv__(self, name):
            assert name == env['SELF']
            return SimpleNamespace(read_bytes=lambda: live.raw)

    def git_show(argv, **kwargs):
        assert argv == ['git', 'show', env['ALL_TF_ANCHOR'] + ':' + env['SELF']]
        return original

    env.update(REPO=FakeRepo(), subprocess=SimpleNamespace(check_output=git_show))
    names = {'all_tf_source_bridge', 'development_reverse_source', 'issue_mix_reverse_legacy', 'train_eval_gap_reverse_legacy'}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]), str(ENGINE), 'exec'), env)
    result = env['all_tf_source_bridge']()
    assert result['original_sha256'] == hashlib.sha256(original).hexdigest()
    assert result['current_sha256'] == hashlib.sha256(raw).hexdigest()
    assert result['old_numeric_bytes_and_AST_preserved'] is True
    old = b'One explicitly admitted full-clock V2 TRAIN capacity experiment, never OOS/edge.'
    assert live.raw.count(old) == 1
    live.raw = live.raw.replace(old, b'Unauthorized drift outside the approved additive blocks.', 1)
    with pytest.raises(ValueError, match='ALL_TF_OLD_OWNER_BYTES_UNCHANGED_EXCEPT_DISPATCH'):
        env['all_tf_source_bridge']()

# BEGIN GX1 CURRENT TA RECOVERY TESTS 20261129 001
def current_ta_qualification_fake(monkeypatch, role):
    """Reuse the full-clock fake; change only bounded recovery control metadata."""
    start = int(role == 'cold')
    selected = 'main_resume' if start else 'technical_tail'
    run, plan, state, events = fake_flow(monkeypatch, scope=selected, starting_cursor=start)
    n = 2 if role == 'reference' else 1
    cp = {'reference': 3, 'interrupted': 2, 'cold': 1}[role]
    for key in ('model_forwards', 'backbone_forwards', 'readout_forwards', 'backward_calls', 'optimizer_steps', 'observer_records'):
        plan['limits'][key] = n
    for key in ('checkpoint_writes', 'checkpoint_prepublication_loads', 'checkpoint_readbacks', 'checkpoint_receipt_writes'):
        plan['limits'][key] = cp
    plan['limits']['scoring_forwards'] = 0
    plan['schedule'] = dict(logical_batches=2, batches_per_pass=3694, optimizer_updates=2, update_flags=[True, True])
    state.update(lane=role, qualification_only=True, qualification_reference=role != 'cold',
                 qualification_interrupted=role == 'interrupted', qualification_restore=role == 'cold',
                 producer_lane='interrupted' if role == 'cold' else role,
                 full_batch_indices=[0, 1], schedule=plan['schedule'], trajectory={'schedule': plan['schedule']})
    return run, plan, state, events, selected


@pytest.mark.parametrize('role', ['reference', 'cold'])
def test_current_ta_recovery_uses_actual_main_clock_prefix_and_no_eval(monkeypatch, role):
    run, plan, state, events, selected = current_ta_qualification_fake(monkeypatch, role)
    result = run(plan, {}, {}, {}, m5_side_mean_scope=selected)
    assert [event[1:] for event in events if event[0] == 'step'] == ([(0, 0, 96), (1, 1, 96)] if role == 'reference' else [(1, 1, 96)])
    assert result['counts'] == plan['limits'] and result['ending_cursor'] == 2
    assert result['full_context_rows'] == 354550 and result['full_epoch_trained'] is False
    assert result['technical_weights_never_MAIN_initializer'] is True and result['scoring_forwards'] == 0
    assert [Path(event[1]).name for event in events if event[0] == 'checkpoint'] == (
        ['INITIAL.pt', 'CURSOR001.pt', 'CURSOR002.pt'] if role == 'reference' else ['REPLAYED_CURSOR002.pt'])
    assert not any(event[0] in ('owner_score', 'legacy_score') for event in events)
    assert events[-1] == ('finish', True, None)


def test_current_ta_interrupted_stops_after_durable_c1_before_second_step(monkeypatch):
    from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as resume
    run, plan, state, events, selected = current_ta_qualification_fake(monkeypatch, 'interrupted')
    def stop(observed, receipt):
        assert observed is state and receipt['path'].endswith('CURSOR001.pt')
        assert [Path(e[1]).name for e in events if e[0] == 'checkpoint'] == ['INITIAL.pt', 'CURSOR001.pt']
        raise InterruptedError('CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM')
    monkeypatch.setattr(resume, 'wait_for_controlled_interruption', stop)
    with pytest.raises(InterruptedError, match='CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM'):
        run(plan, {}, {}, {}, m5_side_mean_scope=selected)
    assert [event[1:] for event in events if event[0] == 'step'] == [(0, 0, 96)]
    assert events[-1][0:2] == ('finish', False)
    assert isinstance(events[-1][2], InterruptedError)
    assert state['report'] is None
# END GX1 CURRENT TA RECOVERY TESTS 20261129 001
