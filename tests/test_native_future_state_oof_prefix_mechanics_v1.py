"""Synthetic prefix mechanics/cutoff tests; no genuine NN, archive or CUDA job."""
import copy
import inspect
import random
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gx1.audit import native_future_state_oof_prefix_mechanics_v1 as m
from gx1.audit import native_future_state_step_observer_v1 as observer
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective

TICK = 300_000_000_000
EARLIER = int(np.datetime64('2022-01-01', 'ns').astype(np.int64))
FEATURES = ('seq_x', 'snap_x', 'ctx_cont', 'ctx_cat', 'seq_m5', 'seq_m15', 'seq_h1', 'seq_h4', 'seq_d1')


def cpu_rng():
    name, keys, position, gauss, cached = np.random.get_state()
    return {'python': random.getstate(), 'numpy_name': name,
        'numpy_keys': torch.as_tensor(keys.copy(), dtype=torch.uint32), 'numpy_position': int(position),
        'numpy_has_gauss': int(gauss), 'numpy_cached': float(cached),
        'torch_cpu': torch.get_rng_state().clone(), 'torch_cuda': []}


def test_legacy_default_and_explicit_legacy_cutoff_have_identical_step_state(monkeypatch):
    from tests.test_native_future_state_step_observer_v1 import synthetic_step
    model, features, truth, masks, plan = synthetic_step(monkeypatch)
    other = copy.deepcopy(model); rng = torch.get_rng_state().clone(); results = []
    for current, explicit in ((model, False), (other, True)):
        torch.set_rng_state(rng); opt = torch.optim.AdamW(current.parameters(), **plan['recipe']['optimizer'])
        counts = {'backward_calls': 0, 'optimizer_steps': 0}; watch = observer.NativeFutureStateStepObserver()
        kwargs = {'fold_upper_ns': m.core.FUTURE_CPU_TRAIN_UPPER} if explicit else {}
        result = m.core.future_cuda_step(current, opt, {'features': features, 'truth': truth}, plan, counts, 432, observer=watch, **kwargs)
        results.append((result, counts, m.core.state_sha(current.state_dict()), m.core.state_sha(opt.state_dict()), m.core.state_sha(torch.get_rng_state()), watch.reports))
    assert results[0] == results[1]
    assert inspect.signature(m.core.future_cuda_step).parameters['fold_upper_ns'].default == m.core.FUTURE_CPU_TRAIN_UPPER
    assert inspect.signature(m.training.training_step).parameters['fold_upper_ns'].default == m.training.UPPER
    assert inspect.signature(observer.NativeFutureStateStepObserver).parameters['fold_upper_ns'].default == m.core.FUTURE_CPU_TRAIN_UPPER


def test_explicit_earlier_cutoff_reaches_actual_loss_and_observer(monkeypatch):
    from tests.test_native_future_state_step_observer_v1 import synthetic_step
    model, features, truth, masks, plan = synthetic_step(monkeypatch); seen = []
    def checked(*args, **kwargs): seen.append(kwargs['fold_upper_ns']); return masks
    monkeypatch.setattr(objective, '_native_future_state_truth', checked)
    opt = torch.optim.AdamW(model.parameters(), **plan['recipe']['optimizer']); counts = {'backward_calls': 0, 'optimizer_steps': 0}
    watch = observer.NativeFutureStateStepObserver(fold_upper_ns=EARLIER)
    m.core.future_cuda_step(model, opt, {'features': features, 'truth': truth}, plan, counts, 432, observer=watch, fold_upper_ns=EARLIER)
    assert seen and len(seen) >= 2 and set(seen) == {EARLIER}
    assert counts == {'backward_calls': 1, 'optimizer_steps': 1} and len(watch.reports) == 1


@pytest.mark.parametrize('cutoff', [True, float(EARLIER), np.int64(EARLIER), 3, m.core.FUTURE_CPU_TRAIN_UPPER + TICK])
def test_bad_cutoff_rejected_before_forward(cutoff, monkeypatch):
    seen = []
    monkeypatch.setattr(m.core, 'future_cuda_forward', lambda *a, **kw: seen.append(True))
    with pytest.raises(ValueError, match='EXPLICIT_FOLD_CUTOFF'):
        m.core.future_cuda_step(None, None, {}, {}, {}, 0, fold_upper_ns=cutoff)
    with pytest.raises(ValueError, match='EXPLICIT_FOLD_CUTOFF'):
        observer.NativeFutureStateStepObserver(fold_upper_ns=cutoff)
    assert not seen


def test_mismatched_observer_cutoff_rejected_before_forward(monkeypatch):
    seen = []; monkeypatch.setattr(m.core, 'future_cuda_forward', lambda *a, **kw: seen.append(True))
    watch = observer.NativeFutureStateStepObserver(fold_upper_ns=EARLIER)
    with pytest.raises(ValueError, match='OBSERVER_FOLD_CUTOFF'):
        m.core.future_cuda_step(None, None, {}, {}, {}, 0, observer=watch)
    assert not seen


def test_training_dispatch_forwards_earlier_cutoff_for_nonempty_batch(monkeypatch):
    seen = []; masks = {'activity': np.ones((19, 5), np.bool_)}
    monkeypatch.setattr(objective, '_native_future_state_truth', lambda *a, **kw: (seen.append(('mask', kw['fold_upper_ns'])) or masks))
    def step(*a, **kw): seen.append(('step', kw['fold_upper_ns'])); return {'logical_step': 1}
    monkeypatch.setattr(m.core, 'future_cuda_step', step)
    result = m.training.training_step(None, None, {'truth': {'issue_ns': np.arange(19, dtype=np.int64)}},
        {'metadata': {'target_contract': {}}}, {}, 0, fold_upper_ns=EARLIER)
    assert seen == [('mask', EARLIER), ('step', EARLIER)] and result['skip_update'] is False


def test_empty_batch_uses_same_earlier_cutoff_and_never_updates(monkeypatch):
    seen = []; masks = {'activity': np.zeros((19, 5), np.bool_)}
    monkeypatch.setattr(objective, '_native_future_state_truth', lambda *a, **kw: (seen.append(('mask', kw['fold_upper_ns'])) or masks))
    monkeypatch.setattr(m.core, 'future_cuda_training_objective_kwargs', lambda *a: {})
    logits = {k: torch.zeros((19, 5), dtype=torch.float32) for k in m.KEYS}
    monkeypatch.setattr(m.core, 'future_cuda_forward', lambda *a: (logits, None, None))
    def loss(**kw):
        seen.append(('loss', kw['fold_upper_ns']))
        return {'skip_update': True, 'loss': torch.tensor(0.), 'counts': {'activity': torch.zeros(5), 'side': torch.zeros(5)}}
    monkeypatch.setattr(objective, 'native_future_state_loss', loss)
    counts = {'skipped_batches': 0, 'optimizer_steps': 0, 'backward_calls': 0}
    model = SimpleNamespace(train=lambda: None); opt = SimpleNamespace(zero_grad=lambda **kw: None)
    result = m.training.training_step(model, opt, {'features': {}, 'truth': {'issue_ns': np.arange(19, dtype=np.int64)}},
        {'metadata': {'target_contract': {}}}, counts, 0, fold_upper_ns=EARLIER)
    assert seen == [('mask', EARLIER), ('loss', EARLIER)] and result['skip_update'] is True
    assert counts == {'skipped_batches': 1, 'optimizer_steps': 0, 'backward_calls': 0}


@pytest.fixture
def fold_case(monkeypatch):
    from gx1.contracts.market_state_native_m5_targets_v1 import fully_future_state_contract
    target = fully_future_state_contract(); n = 115; tf = objective.TIMEFRAMES
    base = int(np.datetime64('2021-01-04T00:05', 'ns').astype(np.int64)); issue = base + np.arange(n, dtype=np.int64) * TICK
    source = np.arange(n, dtype=np.int64); duration = np.array([target['tf_duration_ns'][t] for t in tf], np.int64)
    origin = np.array([target['tf_origin_ns'][t] for t in tf], np.int64); starts = ((issue[:, None] - origin + duration - 1) // duration) * duration + origin
    known = np.ones((n, 5), np.bool_); active = np.broadcast_to((source % 3 != 0)[:, None], known.shape).copy()
    up = active & np.broadcast_to((source % 2 == 0)[:, None], known.shape)
    truth = {'issue_ns': issue, 'target_start_ns': starts, 'validity_ns': starts + duration,
        'target_present': known.copy(), 'mature': known.copy(), 'nominal_complete': known.copy(),
        'state_window_complete': known.copy(), 'partial_range_active': np.zeros_like(known),
        'activity_known': known.copy(), 'activity': active, 'side_known': active.copy(), 'side_up': up}
    prior = objective.fit_native_future_state_train_prior(truth=truth, fold_upper_ns=EARLIER, target_contract=target)
    norm = {'fit_population': {**{k: prior['fit_population'][k] for k in ('cutoff_ns', 'first_issue_ns', 'last_issue_ns', 'issue_rows')},
        'selected_issue_ns_sha256': m.core.digest(issue), 'selected_source_rows_sha256': m.core.digest(source)}}
    binding = {'contract_sha256': 'b' * 64}
    def gather(rows, *, max_rows):
        assert len(rows) <= max_rows
        return {k: np.zeros((len(rows), 1), np.int64 if k == 'ctx_cat' else np.float32) for k in FEATURES}
    provider = SimpleNamespace(gather=gather, input_binding=lambda normalizer: binding, issue_ns=issue, source_row=source, input_ready=np.ones(n, np.bool_))
    context = {'provider': provider, 'normalization': norm, 'input_binding': binding, 'target_contract': target,
        'prior': prior, 'positions': source, 'source_rows': source, 'truth': truth,
        'truth_sha256': objective.native_future_state_truth_sha256(truth, target_contract=target),
        'fold_upper_ns': EARLIER, 'lower_ns': int(np.datetime64('2021-01-01', 'ns').astype(np.int64)),
        'rows': n, 'population_role': 'FIT'}
    monkeypatch.setattr(m.core, 'training_rng', cpu_rng)
    monkeypatch.setattr(m.model_owner, '_native_bar_feature_keys', lambda _: set(FEATURES))
    # Only provider-specific certificate slicing is replaced for the synthetic
    # base target contract. Real cutoff validation/proper scores remain active.
    def slice_truth(truth, take, *, target_contract, fold_upper_ns):
        out = {k: v[take].copy() for k, v in truth.items()}
        objective._native_future_state_truth(out, rows=len(take), fold_upper_ns=fold_upper_ns, target_contract=target_contract)
        return out
    monkeypatch.setattr(m.training, 'slice_all_tf_provider_hlc_truth', slice_truth)
    prior_logits = objective.native_future_state_train_prior_logits(prior, rows=1, target_contract=target)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.activity = torch.nn.Parameter(prior_logits['activity_logits'].clone()); self.side = torch.nn.Parameter(prior_logits['side_logits'].clone())
            self.child = torch.nn.Dropout(.05); self.child.eval(); self.register_buffer('tiny', torch.tensor([1.]), persistent=False)
            self.research_objective = {'contract_sha256': 'm' * 64, 'train_prior_sha256': prior['contract_sha256'],
                'input_binding_sha256': binding['contract_sha256'], 'target_contract_sha256': target['contract_sha256']}
        def forward(self, **features):
            rows = len(features['seq_x'])
            return {'activity_logits': self.activity.expand(rows, 5), 'side_logits': self.side.expand(rows, 5)}
    calls = []
    def forward(model, features, **kw):
        calls.append((len(features['seq_x']), kw, torch.is_grad_enabled()))
        return model(**features), None, None
    monkeypatch.setattr(m.core, 'future_cuda_forward', forward)
    return context, Model(), calls


def test_full_initial_dynamic_population_tail_prior_and_immutable_state(fold_case):
    context, model, calls = fold_case; modes = {n: x.training for n, x in model.named_modules()}; rng = m.core.state_sha(cpu_rng())
    report, outputs = m.score(model, context, initial=True, batch_rows=96)
    assert report['rows'] == report['actual_NN_forward_rows'] == 115 and report['batch_count'] == 2
    assert [x[0] for x in calls] == [96, 19] and all(x[1]['equal_tf'] is True and x[1]['grouped'] is True and x[2] is False for x in calls)
    assert report['canonical_scores'] == report['own_FIT_prior_reference_scores'] and report['initial_prior_bit_exact'] is True
    assert report['metrics']['rows'] == 115 and report['metrics']['score_precision']
    assert all(report['state_invariants']['checks'].values()) and all(all(x.values()) for x in report['forward_state_checks'])
    assert {n: x.training for n, x in model.named_modules()} == modes and m.core.state_sha(cpu_rng()) == rng
    expected = objective.native_future_state_train_prior_logits(context['prior'], rows=115, target_contract=context['target_contract'])
    assert all(np.array_equal(outputs[k], expected[k].numpy()) for k in m.KEYS)


def test_score_year_uses_earlier_prior_and_original_val_execution(fold_case):
    context, model, calls = fold_case; c = dict(context); truth = {k: v.copy() for k, v in context['truth'].items()}
    shift = int(np.datetime64('2022-01-03', 'ns').astype(np.int64)) - int(np.datetime64('2021-01-04', 'ns').astype(np.int64))
    # A whole-week offset preserves each TF origin, including D1.
    for k in ('issue_ns', 'target_start_ns', 'validity_ns'): truth[k] += shift
    c.update(population_role='SCORE', lower_ns=EARLIER, fold_upper_ns=int(np.datetime64('2023-01-01', 'ns').astype(np.int64)), truth=truth,
        truth_sha256=objective.native_future_state_truth_sha256(truth, target_contract=c['target_contract']))
    c['provider'] = SimpleNamespace(gather=context['provider'].gather, input_binding=context['provider'].input_binding,
        issue_ns=truth['issue_ns'], source_row=c['source_rows'], input_ready=np.ones(c['rows'], np.bool_))
    report, _ = m.score(model, c, initial=False, batch_rows=96)
    assert all(x[1]['equal_tf'] is False for x in calls) and report['population_role'] == 'SCORE'
    assert report['fold_upper_ns'] != context['prior']['fit_population']['cutoff_ns']
    assert 'initial_prior_bit_exact' not in report
    assert report['own_FIT_prior_reference_scores']['per_tf']['M5']['activity']['count'] == 115


@pytest.mark.parametrize('fault', ['role', 'norm_cutoff', 'truth_sha', 'fit_source_axis', 'provider_join'])
def test_forged_context_rejected_before_model_forward(fold_case, fault):
    context, model, calls = fold_case; c = copy.deepcopy(context)
    if fault == 'role': c['population_role'] = 'fit'
    if fault == 'norm_cutoff': c['normalization']['fit_population']['cutoff_ns'] -= TICK
    if fault == 'truth_sha': c['truth_sha256'] = '0' * 64
    if fault == 'fit_source_axis': c['source_rows'] += 1
    if fault == 'provider_join': c['provider'].issue_ns = c['provider'].issue_ns + TICK
    with pytest.raises(ValueError): m.score(model, c, initial=True)
    assert not calls


@pytest.mark.parametrize('mutation', ['RNG', 'NP_buffer'])
def test_forward_mutation_is_detected_without_restoring_state_to_hide_it(fold_case, monkeypatch, mutation):
    context, model, calls = fold_case; old = m.core.future_cuda_forward; before_rng = m.core.state_sha(cpu_rng())
    def forward(*a, **kw):
        if mutation == 'RNG': torch.rand(1)
        else: model.tiny.add_(1)
        return old(*a, **kw)
    monkeypatch.setattr(m.core, 'future_cuda_forward', forward)
    modes = {n: x.training for n, x in model.named_modules()}
    with pytest.raises(ValueError, match='PRE_CLEANUP_FORWARD_STATE'): m.score(model, context, initial=True)
    assert {n: x.training for n, x in model.named_modules()} == modes
    if mutation == 'RNG': assert m.core.state_sha(cpu_rng()) != before_rng
    else: assert float(model.tiny) == 2.


def test_dynamic_fixed_two_pass_schedule_preserves_real_B19_geometry(fold_case):
    context, model, calls = fold_case; schedule = m.make_schedule(context)
    assert schedule['rows'] == 115 and schedule['batches_per_pass'] == 2 and schedule['logical_batches'] == 4
    assert schedule['update_flags'] == [True] * 4 and schedule['batch_rows'] == 96
    # Larger F1 geometry is a source-clock-only synthetic arithmetic check.
    rows = 70579; source = np.arange(rows, dtype=np.int64); issues = (source + 1) * TICK
    full = m.training.make_schedule(source, issues, batch_rows=96, passes=2, known_activity_by_batch=[480] * 735 + [95])
    assert full['batches_per_pass'] == 736 and full['logical_batches'] == full['optimizer_updates'] == 1472
    assert rows - 735 * 96 == 19 and m.training.position(full, 736)['completed_passes'] == 1
