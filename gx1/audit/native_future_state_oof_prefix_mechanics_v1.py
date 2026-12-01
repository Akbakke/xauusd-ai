"""Fold-bound numerical helpers; no plan, admission, factory or launch authority.

The data owner authenticates/materializes the population. This owner consumes
that exact context and reuses the existing model forward, loss, schedule and
full proper-score owners. FIT uses original TRAIN equal-TF execution; SCORE
uses original VAL execution. No learned function or threshold changes here.
"""
from pathlib import Path
import hashlib
import re
import time
import numpy as np
from gx1.audit import native_future_state_training_v1 as training
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner

core = training.core
KEYS = ('activity_logits', 'side_logits')
SOURCE_PATHS = ('gx1/audit/qualify_native_m5_full_gc_direction_v1.py',
                'gx1/audit/native_future_state_training_v1.py',
                'gx1/audit/native_future_state_step_observer_v1.py')


def need(ok, reason):
    if not bool(ok):
        raise ValueError('OOF_PREFIX_MECHANICS_' + reason)


def context_identity(context):
    """Validate the already authenticated context without reading a new payload."""
    role = context['population_role']; n = context['rows']; lower = context['lower_ns']; upper = context['fold_upper_ns']
    need(type(role) is str and role in ('FIT', 'SCORE') and type(n) is int and n > 0
         and type(lower) is type(upper) is int and 0 < lower < upper <= training.UPPER
         and lower % 300_000_000_000 == upper % 300_000_000_000 == 0, 'POPULATION_ROLE_BOUNDS')
    truth = context['truth']; issues = truth['issue_ns']; source = context['source_rows']
    need(isinstance(issues, np.ndarray) and issues.dtype == np.int64 and issues.shape == (n,)
         and np.all(np.diff(issues) > 0) and np.all((issues >= lower) & (issues < upper))
         and isinstance(source, np.ndarray) and source.dtype == np.int64 and source.shape == (n,)
         and np.all(source >= 0) and np.all(np.diff(source) > 0), 'EXACT_POPULATION_AXES')
    positions = context['positions']; provider = context['provider']
    need(isinstance(positions, np.ndarray) and positions.dtype == np.int64 and positions.shape == (n,)
         and np.all(positions >= 0) and np.all(positions < len(provider.issue_ns)) and np.all(np.diff(positions) > 0)
         and np.array_equal(provider.issue_ns[positions], issues)
         and np.array_equal(provider.source_row[positions], source) and provider.input_ready[positions].all(), 'PROVIDER_POPULATION_JOIN')
    prior = objective.require_native_future_state_train_prior(context['prior'], target_contract=context['target_contract'])
    p = prior['fit_population']; fitted = context['normalization']['fit_population']
    need(all(p[k] == fitted[k] for k in ('cutoff_ns', 'first_issue_ns', 'last_issue_ns', 'issue_rows'))
         and p['issue_ns_sha256'] == fitted['selected_issue_ns_sha256']
         and context['provider'].input_binding(context['normalization']) == context['input_binding'], 'OWN_PRIOR_NORMALIZATION_BINDING')
    if role == 'FIT':
        need(p['cutoff_ns'] == upper and p['issue_rows'] == n and p['issue_ns_sha256'] == core.digest(issues)
             and fitted['selected_source_rows_sha256'] == core.digest(source), 'EXACT_FIT_PRIOR_POPULATION')
    else:
        need(p['last_issue_ns'] < p['cutoff_ns'] <= lower, 'ONLY_EARLIER_FIT_STATISTICS')
    masks = objective._native_future_state_truth(truth, rows=n, fold_upper_ns=upper, target_contract=context['target_contract'])
    truth_sha = objective.native_future_state_truth_sha256(truth, target_contract=context['target_contract'])
    need(truth_sha == context['truth_sha256'] and (role != 'FIT' or truth_sha == p['truth_sha256']), 'CONTEXT_TRUTH_SHA')
    return {'role': role, 'rows': n, 'lower_ns': lower, 'fold_upper_ns': upper,
            'issue_ns_sha256': core.digest(issues), 'source_rows_sha256': core.digest(source),
            'truth_sha256': truth_sha, 'prior': prior, 'masks': masks}


def packet(context, take):
    """Gather only genuine feature keys; target fields remain separate."""
    import torch
    need(isinstance(take, np.ndarray) and take.dtype == np.int64 and take.ndim == 1 and len(take) > 0
         and np.all(take >= 0) and np.all(take < context['rows']) and np.all(np.diff(take) > 0), 'PACKET_TAKES')
    raw = context['provider'].gather(context['source_rows'][take], max_rows=len(take))
    expected = model_owner._native_bar_feature_keys(context['input_binding'])
    need(type(raw) is dict and len(expected) == 9 and set(raw) == set(expected), 'GENUINE_FEATURE_KEYS')
    need(all(isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == len(take)
             and v.dtype in (np.dtype('float32'), np.dtype('int64')) and np.isfinite(v).all() for v in raw.values()), 'FEATURE_VALUES')
    truth = training.slice_all_tf_provider_hlc_truth(context['truth'], take,
        target_contract=context['target_contract'], fold_upper_ns=context['fold_upper_ns'])
    return {'features': {k: torch.from_numpy(v) for k, v in raw.items()}, 'truth': truth}


def make_schedule(context, *, batch_rows=96, passes=2):
    identity = context_identity(context)
    need(identity['role'] == 'FIT', 'SCHEDULE_FIT_ONLY')
    batches = core.all_score_batches(np.arange(identity['rows'], dtype=np.int64), batch_rows)
    known = [int(identity['masks']['activity'][take].sum()) for take in batches]
    return training.make_schedule(context['source_rows'], context['truth']['issue_ns'],
        batch_rows=batch_rows, passes=passes, known_activity_by_batch=known)


def step(model, optimizer, context, take, plan, counts, logical_index):
    """Caller owns complete schedule/trajectory validation before any subset step."""
    need(context['population_role'] == 'FIT' and plan['metadata']['target_contract'] == context['target_contract'], 'STEP_FIT_BINDING')
    return training.training_step(model, optimizer, packet(context, take), plan, counts, logical_index,
        fold_upper_ns=context['fold_upper_ns'])


def _state(model):
    persistent = set(model.state_dict())
    return {'model_state_sha256': core.state_sha(model.state_dict()),
        'RNG_sha256': core.state_sha(core.training_rng()),
        'named_modes': {n: m.training for n, m in model.named_modules()},
        'nonpersistent_buffers_sha256': core.state_sha({n: b for n, b in model.named_buffers() if n not in persistent}),
        'nonpersistent_buffer_names': sorted(n for n, _ in model.named_buffers() if n not in persistent),
        'parameter_names_sha256': core.state_sha([n for n, _ in model.named_parameters()]),
        'grad_none': all(p.grad is None for p in model.parameters())}


def score(model, context, *, initial, batch_rows=256, progress=None):
    """Whole declared FIT/SCORE arrays, immutable model, own earlier prior reference."""
    import torch
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import review_frozen_profile
    need(type(initial) is bool and type(batch_rows) is int and batch_rows > 0
         and (progress is None or callable(progress)), 'SCORE_ARGUMENTS')
    identity = context_identity(context); n = identity['rows']; upper = identity['fold_upper_ns']
    need(not initial or identity['role'] == 'FIT', 'INITIAL_OWN_FIT_ONLY')
    contract = model.research_objective
    need(contract['train_prior_sha256'] == identity['prior']['contract_sha256']
         and contract['input_binding_sha256'] == context['input_binding']['contract_sha256']
         and contract['target_contract_sha256'] == context['target_contract']['contract_sha256'], 'MODEL_CONTEXT_BINDING')
    before = _state(model); need(before['grad_none'], 'NO_PREEXISTING_GRADIENTS')
    from gx1.audit.native_future_state_m5_side_mean_initial_v1 import forward_state_checks
    persistent = set(model.state_dict()); outputs = {k: np.empty((n, 5), np.float32) for k in KEYS}
    records = []; checks = []; batch_count = (n + batch_rows - 1) // batch_rows
    equal_tf = identity['role'] == 'FIT'; began = time.perf_counter(); primary = None
    model.eval()
    try:
        with torch.no_grad():
            for cursor, left in enumerate(range(0, n, batch_rows), 1):
                right = min(left + batch_rows, n); take = np.arange(left, right, dtype=np.int64)
                current = packet(context, take)
                raw, _, _ = core.future_cuda_forward(model, current['features'], grouped=True, equal_tf=equal_tf, capture=False)
                objective._native_future_state_output(raw)
                cpu = {k: raw[k].detach().cpu() for k in KEYS}
                if initial:
                    reference = objective.native_future_state_train_prior_logits(identity['prior'], rows=len(take), target_contract=context['target_contract'])
                    need(all(torch.equal(cpu[k], reference[k]) for k in KEYS), 'INITIAL_EXACT_OWN_PRIOR')
                for k in KEYS:
                    value = cpu[k].numpy(); need(value.dtype == np.float32 and value.shape == (len(take), 5) and np.isfinite(value).all(), 'ACTUAL_F32_OUTPUT')
                    outputs[k][left:right] = value
                record = {'batch_cursor': cursor, 'rows': len(take), 'rows_done': right,
                    'output_sha256': {k: core.digest(outputs[k][left:right]) for k in KEYS}}
                if progress is not None: progress({'batch_cursor': cursor, 'batch_count': batch_count, 'rows_done': right, 'rows_total': n, 'batch': record})
                checks.append(forward_state_checks(model, before, persistent, check_model=cursor == batch_count)); records.append(record)
                del current, raw, cpu
    except BaseException as exc:
        primary = exc; raise
    finally:
        for name, module in model.named_modules(): module.training = before['named_modes'][name]
        after = _state(model)
        state_checks = {k: before[k] == after[k] for k in before}
        state_checks['grad_none'] = before['grad_none'] and after['grad_none']
        if primary is None: need(all(state_checks.values()), 'SCORE_STATE_UNCHANGED')
    need(len(records) == batch_count and sum(r['rows'] for r in records) == n and len(checks) == batch_count, 'WHOLE_POPULATION_FORWARDED')
    tensors = {k: torch.from_numpy(v) for k, v in outputs.items()}
    canonical = objective.native_future_state_score_sums(model_output=tensors, truth=context['truth'], fold_upper_ns=upper, target_contract=context['target_contract'])
    reference = objective.native_future_state_train_prior_logits(identity['prior'], rows=n, target_contract=context['target_contract'])
    reference_score = objective.native_future_state_score_sums(model_output=reference, truth=context['truth'], fold_upper_ns=upper, target_contract=context['target_contract'])
    if initial: need(canonical == reference_score, 'INITIAL_FULL_PRIOR_PROPER_SCORE_BITEXACT')
    metrics = review_frozen_profile(logits=outputs,
        truth={k: context['truth'][k] for k in ('side_up', 'activity')},
        masks={k: identity['masks'][k] for k in ('side', 'activity')}, issue_ns=context['truth']['issue_ns'], prior=identity['prior'],
        target_start_ns=context['truth']['target_start_ns'], target_validity_ns=context['truth']['validity_ns'], fold_upper_ns=upper)
    need(objective.native_future_state_truth_sha256(context['truth'], target_contract=context['target_contract']) == identity['truth_sha256'], 'TRUTH_UNCHANGED')
    report = {'schema_version': 'gx1_native_future_state_oof_prefix_score_v1',
        'population_role': identity['role'], 'initial': initial, 'rows': n, 'lower_ns': identity['lower_ns'], 'fold_upper_ns': upper,
        'issue_ns_sha256': identity['issue_ns_sha256'], 'source_rows_sha256': identity['source_rows_sha256'], 'truth_sha256': identity['truth_sha256'],
        'prior_contract_sha256': identity['prior']['contract_sha256'], 'model_contract_sha256': contract['contract_sha256'],
        'batch_count': batch_count, 'actual_NN_forward_rows': n, 'batches': records,
        'forward_protocol': {'grouped': True, 'equal_tf': equal_tf, 'capture': False},
        'output_sha256': {k: core.digest(v) for k, v in outputs.items()},
        'canonical_scores': canonical, 'own_FIT_prior_reference_scores': reference_score,
        'metrics': metrics, 'forward_state_checks': checks,
        'state_invariants': {'before': before, 'after': after, 'checks': state_checks, 'no_state_reload_as_cleanup': True},
        'elapsed_seconds': time.perf_counter() - began, 'new_optimizer_steps': 0, 'TEST_rows': 0,
        'scope': 'whole declared chronological development FIT/SCORE population; not untouched TEST or economic edge'}
    if initial: report['initial_prior_bit_exact'] = True
    return report, outputs


def source_bridge(before, *, repo=None):
    """Reverse only the three small fold-cutoff changes to authenticated old bytes."""
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[2]
    need(set(before) == set(SOURCE_PATHS), 'BRIDGE_EXACT_OWNERS'); result = {}
    for name in SOURCE_PATHS:
        b = before[name]; saved = Path(b['path']).read_bytes()
        need(hashlib.sha256(saved).hexdigest() == b['sha256'], 'BRIDGE_AUTHENTIC_BEFORE')
        raw = (repo / name).read_text()
        if name == SOURCE_PATHS[0]:
            raw = re.sub(r'(?m)^    # BEGIN GX1 OOF PREFIX CUTOFF STEP 20261201\n.*?^    # END GX1 OOF PREFIX CUTOFF STEP 20261201\n', '', raw, flags=re.S)
            raw = raw.replace('*,observer=None,fold_upper_ns=FUTURE_CPU_TRAIN_UPPER):', '*,observer=None):')
            a = raw.index('def future_cuda_step('); z = raw.index('\ndef future_cuda_bindings', a)
            raw = raw[:a] + raw[a:z].replace('fold_upper_ns=fold_upper_ns,', 'fold_upper_ns=FUTURE_CPU_TRAIN_UPPER,') + raw[z:]
        elif name == SOURCE_PATHS[1]:
            raw = raw.replace('counts,logical_index,*,fold_upper_ns=UPPER):', 'counts,logical_index):')
            a = raw.index('def training_step('); z = raw.index('\ndef expected_source_names', a)
            value = raw[a:z].replace('fold_upper_ns=fold_upper_ns,', 'fold_upper_ns=UPPER,')
            value = value.replace('core.future_cuda_step(model,optimizer,packet,plan,counts,logical_index,fold_upper_ns=fold_upper_ns)', 'core.future_cuda_step(model,optimizer,packet,plan,counts,logical_index)')
            raw = raw[:a] + value + raw[z:]
        else:
            raw = re.sub(r'(?m)^        # BEGIN GX1 OOF PREFIX CUTOFF OBSERVER 20261201\n.*?^        # END GX1 OOF PREFIX CUTOFF OBSERVER 20261201\n', '', raw, flags=re.S)
            raw = raw.replace('def __init__(self,*,fold_upper_ns=FUTURE_CPU_TRAIN_UPPER):', 'def __init__(self):')
            raw = raw.replace('fold_upper_ns=self.fold_upper_ns,target_contract=plan', 'fold_upper_ns=FUTURE_CPU_TRAIN_UPPER,target_contract=plan')
        need(raw.encode() == saved, 'BRIDGE_EXACT_REVERSE:' + name)
        result[name] = {'before_sha256': b['sha256'], 'after_sha256': hashlib.sha256((repo / name).read_bytes()).hexdigest(), 'reverse_byte_exact': True}
    return result
