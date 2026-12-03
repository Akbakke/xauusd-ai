"""Bounded genuine full-native conditional-direction CPU probe.

No fit or inference authority is inferred from a plan name. Metadata, parent
FINALs, source qualification, SOURCE backup and exact one-use policy precede
any constructor/forward. Existing cache/provider/packet owners retain all
native history and all normalizers; this owner materializes no features.
"""
from __future__ import annotations
if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    install_native_m5_direction_io_firewall()

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import resource
import signal
import time
from unittest.mock import patch

import numpy as np
from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_direction_path_readout_v1 as ancestry
from gx1.audit import native_future_state_oof_prefix_data_v1 as data

SCHEMA = 'gx1_native_m5_full_direction_study_v1'
WORK_KEY = 'direction_low_adverse_work'
SELF_PATH = 'gx1/audit/native_m5_full_direction_study_v1.py'
SELF_TEST = 'tests/test_native_m5_full_direction_study_v1.py'
MODEL_PATH = 'gx1/models/native_m5_conditional_direction_v1.py'
EXECUTION = {'class': 'producer', 'memory': '12G', 'swap': '512M', 'device': 'cpu',
             'internal_seconds': base.QUALIFICATION_SECONDS}
PAYLOAD_KEYS = ('feature_archive', 'state_fit_arrays', 'conditional_fit_arrays', 'fit_active_rows')
CORE_INPUTS = ('procedure', 'fold_manifest', 'normalization', 'input_binding', 'source_snapshot', *PAYLOAD_KEYS,
               'state_fit_certificate', 'conditional_fit_certificate', 'fit_prior', 'task_contract')


def need(ok, reason):
    if not bool(ok):
        raise ValueError('FULL_DIRECTION_STUDY_' + reason)


def model_owner():
    from gx1.models import native_m5_conditional_direction_v1 as owner
    return owner


@contextmanager
def metadata_only():
    """The same actual metadata path runs before claim and before model creation."""
    import torch
    def forbidden(*args, **kwargs):
        raise RuntimeError('FULL_DIRECTION_METADATA_NUMERICAL_WORK_FORBIDDEN')
    need(not torch.cuda.is_initialized(), 'NO_CUDA_CONTEXT')
    with patch.object(np, 'load', forbidden), patch.object(torch, 'load', forbidden), \
         patch.object(torch.nn.Module, '__init__', forbidden), patch.object(torch.optim.Optimizer, '__init__', forbidden), \
         patch.object(torch.cuda, '_lazy_init', forbidden):
        yield
    need(not torch.cuda.is_initialized(), 'METADATA_NO_CUDA')


def payload_stat(binding):
    path = Path(binding['path'])
    need(path.is_absolute() and path.resolve() == path and path.is_file() and not path.is_symlink(), 'CANONICAL_PAYLOAD')
    s = path.stat()
    return {k: getattr(s, 'st_' + k) for k in ('dev', 'ino', 'mode', 'size', 'mtime_ns', 'ctime_ns')}



def parent_metadata_witness(inputs, parents, documents, policy):
    """Authenticate old SOURCE metadata through its closed original FINAL."""
    direct = {key for p in parents.values() for key in p.values()}
    source_keys = {name + '_SOURCE_' + kind for name in parents for kind in ('receipt', 'manifest')}
    need(source_keys <= set(inputs), 'ORIGINAL_SOURCE_REFS')
    ancestry.validate_parents({'inputs': {k: inputs[k] for k in direct | source_keys}, 'parents': parents}, policy, documents)
    pairs = set()
    for name, keys in parents.items():
        final = documents[keys['FINAL_manifest']]
        pairs.update((v['path'], v['sha256']) for v in final['files'])
        old_plan = documents[keys['plan']]; gate = policy[old_plan['stage']]
        refs = {k: inputs[name + '_SOURCE_' + k] for k in ('receipt', 'manifest')}
        receipt, manifest = (documents[name + '_SOURCE_' + k] for k in ('receipt', 'manifest'))
        need(gate.get('SOURCE_backup_verified') is True and gate.get('SOURCE_backup') == refs
             and receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == inputs[keys['plan']]
             and receipt.get('manifest_sha256') == refs['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
             'ORIGINAL_SOURCE_PHYSICAL_PROOF')
        source_pairs = {(v['path'], v['sha256']) for v in manifest['files']}
        need(type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
             and (inputs[keys['plan']]['path'], inputs[keys['plan']]['sha256']) in source_pairs,
             'ORIGINAL_SOURCE_PLAN_MEMBER')
        pairs.update(source_pairs)
    for key, binding in inputs.items():
        if key in direct or key in ('feature_archive', 'state_fit_arrays', 'procedure'):
            continue
        need((binding['path'], binding['sha256']) in pairs, 'UNWITNESSED_NATIVE_INPUT:' + key)


def metadata(inputs, parents, architecture):
    need(set(CORE_INPUTS) <= set(inputs) and set(parents) == {'features', 'targets'}, 'INPUT_ROLES')
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    need(inputs['procedure'] == {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}, 'PINNED_NATIVE_RECIPE')
    jsons = {k: base.read(v) for k, v in inputs.items() if Path(v['path']).suffix == '.json'}
    need(architecture == jsons['procedure']['architecture'], 'UNCHANGED_NATIVE_ARCHITECTURE')
    checked = data.metadata(inputs['fold_manifest'])
    m, norm, binding = checked['manifest_value'], checked['normalization'], jsons['input_binding']
    target, prior, task = (jsons[k] for k in ('conditional_fit_certificate', 'fit_prior', 'task_contract'))
    need(m['fold_id'] == 'F1' and m['source_snapshot'] == inputs['source_snapshot']
         and m['normalization'] == inputs['normalization'] and m['input_binding_ref'] == inputs['input_binding']
         and m['input_binding'] == binding and m['fit']['arrays'] == inputs['state_fit_arrays']
         and m['fit']['certificate'] == inputs['state_fit_certificate']
         and jsons['source_snapshot']['archive'] == inputs['feature_archive'], 'EXACT_FULL_NATIVE_INPUTS')
    need(target['fold_id'] == 'F1' and target['population_role'] == 'FIT'
         and target['arrays'] == inputs['conditional_fit_arrays'] and target['task_contract'] == inputs['task_contract']
         and target['fit_class_prior'] == inputs['fit_prior']
         and target['normalization'] == m['normalization'] and target['source_snapshot'] == m['source_snapshot']
         and target['rows'] == m['fit']['rows'] == prior['full_FIT_rows']
         and target['issue_ns_sha256'] == m['fit']['issue_ns_sha256'] == prior['full_FIT_issue_ns_sha256']
         and target['source_rows_sha256'] == m['fit']['source_rows_sha256'] == prior['full_FIT_source_rows_sha256']
         and target['upper_ns'] == m['fit']['upper_ns'] == prior['fit_cutoff_ns']
         and prior['FIT_arrays'] == inputs['conditional_fit_arrays'] and prior['FIT_active_rows'] == inputs['fit_active_rows']
         and prior['task_contract'] == inputs['task_contract'], 'EXACT_CONDITIONAL_POPULATION')
    need(target.get('M1_used') is False and target.get('TEST_rows') == 0
         and prior['FIT_known'] == prior['FIT_UP_positive'] + prior['FIT_DOWN_negative']
         and prior['FIT_known'] > 0 and prior['both_classes_known'] is True
         and binding['execution_profile']['name'] == 'entry_only_native_xau_technical_mtf_v1', 'PURE_XAU_KNOWN_POPULATION')
    batch = m['fit']['geometry']['batch_rows']
    need(type(batch) is int and batch == base.BATCH_ROWS and prior['FIT_known'] >= batch
         and batch == jsons['procedure']['recipe']['train_batch_rows'], 'EXISTING_BATCH_GEOMETRY')
    # JSON/certificate inputs and generated conditional payloads are original
    # FINAL members. The two pre-existing full-native payloads are authenticated
    # descendants of those exact manifest/snapshot JSONs, not copied payloads.
    policy = json.loads(base.POLICY.read_text())
    parent_metadata_witness(inputs, parents, jsons, policy)
    spec = model_owner().contract(input_normalization=norm, input_binding=binding, architecture=architecture,
                                  task_contract=task, fit_prior=prior)
    return {'model_contract': spec, 'normalization_contract_sha256': norm['contract_sha256'],
        'input_binding_contract_sha256': binding['contract_sha256'], 'FIT_rows': m['fit']['rows'],
        'known_SIDE_rows': prior['FIT_known'], 'reference_seed': jsons['procedure']['recipe']['seed'], 'FIT_issue_ns_sha256': m['fit']['issue_ns_sha256'],
        'FIT_source_rows_sha256': m['fit']['source_rows_sha256'], 'forward_batch_rows': [1, batch]}



def planning_inputs():
    """Resolve only the exact completed F1 ancestry, never a mutable latest."""
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    policy = json.loads(base.POLICY.read_text()); old = policy['current_work']['twelve_point_research']
    nodes = {'features': old['jobs']['STUDY_F1_TCN_FEATURES_001'], 'targets': old['conditional_first_cause_data']}
    inputs, parents, results = {}, {}, {}
    for name, node in nodes.items():
        terminal = base.read(node['terminal']); plan = base.read(terminal['plan'])
        gate = policy[plan['stage']]; final = gate['FINAL_backup']
        refs = {'plan': terminal['plan'], 'claim': terminal['claim'], 'result': terminal['result'],
                'terminal': node['terminal'], 'FINAL_receipt': final['receipt'], 'FINAL_manifest': final['manifest']}
        keys = {k: name + '_' + k for k in refs}; parents[name] = keys
        inputs.update({keys[k]: v for k, v in refs.items()}); results[name] = base.read(refs['result'])
        inputs.update({name + '_SOURCE_' + k: v for k, v in gate['SOURCE_backup'].items()})
    inputs['fold_manifest'] = results['features']['identity']['inputs']['old_fold_manifest']
    fold = base.read(inputs['fold_manifest']); target = results['targets']
    inputs.update(normalization=fold['normalization'], input_binding=fold['input_binding_ref'],
        source_snapshot=fold['source_snapshot'], state_fit_arrays=fold['fit']['arrays'],
        state_fit_certificate=fold['fit']['certificate'], conditional_fit_arrays=target['outputs']['fit']['arrays'],
        conditional_fit_certificate=target['outputs']['fit']['certificate'], fit_prior=target['fit_class_prior'],
        fit_active_rows=target['FIT_active_rows'], task_contract=target['task_contract'])
    inputs['feature_archive'] = base.read(inputs['source_snapshot'])['archive']
    inputs['procedure'] = {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}
    procedure = base.read(inputs['procedure'])
    return {'inputs': inputs, 'parents': parents, 'architecture': procedure['architecture'], 'seed': procedure['recipe']['seed']}


def build_probe_plan(*, name, output_root, inputs, parents, source_owners, architecture, seed):
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_PROBE_[0-9]{8}_[0-9]{3}', name) is not None
         and type(seed) is int and seed >= 0, 'PROBE_COORDINATES')
    with metadata_only():
        facts = metadata(inputs, parents, architecture)
    need(seed == facts['reference_seed'], 'UNCHANGED_NATIVE_SEED')
    return {'schema_version': SCHEMA + '_plan', 'kind': 'probe', 'name': name, 'stage': name.lower(),
        'output_root': str(output_root), 'source_commit': base.git('rev-parse', 'HEAD'),
        'source_owners': source_owners, 'inputs': inputs, 'parents': parents,
        'architecture': architecture, 'seed': seed, 'metadata': facts,
        'payload_stat': {k: payload_stat(inputs[k]) for k in PAYLOAD_KEYS},
        'execution': dict(EXECUTION), 'max_invocations': 1,
        'limits': {'model_constructions': 1, 'NN_forwards': 2, 'provider_packet_gathers': 2,
                   'forward_rows': sum(facts['forward_batch_rows']), 'optimizer_constructions': 0,
                   'optimizer_updates': 0, 'backward_calls': 0, 'normalization_fits': 0,
                   'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0},
        'training_authorized': False, 'M1_used': False, 'GC_used': False,
        'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def validate_gate(policy, plan, binding, *, admitted):
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS), 'CLOSED_GLOBAL_FLAGS')
    g = policy.get(plan['stage'], {})
    need(g.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and g.get('execution_authorized') is admitted and g.get('training_authorized') is False
         and g.get('relaunch_authorized') is False and g.get('TEST_authorized') is False
         and g.get('plan') == binding, 'EXACT_GATE')
    need(all(type(g.get(k)) is int and g[k] == v for k, v in
             {'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0,
              'remaining_invocations': int(admitted)}.items()), 'ONE_USE_COUNTERS')
    q = base.read(g['source_qualification'])
    need(q.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes', {}).get(SCHEMA) == plan['source_owners'], 'QUALIFIED_SCOPE')
    if admitted:
        w = policy.get('current_work', {}).get(WORK_KEY, {})
        need(w.get('active_stage') == plan['stage'] and w.get('active_plan') == binding, 'ACTIVE_WORK_OWNER')
        need(g.get('SOURCE_backup_verified') is True and type(g.get('SOURCE_backup')) is dict
             and set(g['SOURCE_backup']) == {'receipt', 'manifest'}, 'SOURCE_BACKUP_REQUIRED')
        receipt, manifest = (base.read(g['SOURCE_backup'][k]) for k in ('receipt', 'manifest'))
        need(receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == binding
             and receipt.get('manifest_sha256') == g['SOURCE_backup']['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')), 'PHYSICAL_SOURCE_PROOF')
        files = {v['path']: v['sha256'] for v in manifest['files']}
        required = [binding, g['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path': str(base.REPO / k), 'sha256': v} for k, v in plan['source_owners'].items()]
        need(type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
             and all(files.get(v['path']) == v['sha256'] for v in required), 'SOURCE_MEMBERS')


def payload_guard(plan):
    """Reuse the established declared-path IO guard, with no checkpoint paths."""
    p = {'inputs': plan['inputs'], 'payloads': {k: {'input_key': k} for k in PAYLOAD_KEYS}}
    return ancestry.payload_guard(p)


def inspect(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'CURRENT')
    binding = {'path': str(path), 'sha256': sha256}
    plan = base.read(binding)
    need(plan.get('schema_version') == SCHEMA + '_plan' and plan.get('kind') == 'probe'
         and plan.get('source_commit') == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH} <= set(plan['source_owners']), 'EXACT_SOURCE_KIND')
    root = Path(plan['output_root'])
    need(root.is_absolute() and root.resolve() == root and root.parent.parent == Path('/home/andre2/GX1_RUNS')
         and root.name == plan['name'] and not root.exists(), 'FRESH_CANONICAL_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
         and all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()), 'FROZEN_SOURCE_BYTES')
    policy_ref = base.ref(base.POLICY)
    validate_gate(base.read(policy_ref), plan, binding, admitted=admitted)
    guard = payload_guard(plan)
    rebuilt = build_probe_plan(**{k: plan[k] for k in ('name', 'output_root', 'inputs', 'parents', 'source_owners', 'architecture', 'seed')})
    need(plan == rebuilt and not torch.cuda.is_initialized(), 'CANONICAL_PLAN_NO_CUDA')
    return plan, binding, policy_ref, guard


def decode_npz(binding, headers):
    need(base.ref(binding['path']) == binding, 'PAYLOAD_SHA')
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(set(archive.files) == set(headers), 'ARRAY_NAMES')
        arrays = {k: archive[k] for k in archive.files}
    for k, a in arrays.items():
        h = headers[k]
        need(not a.dtype.hasobject and list(a.shape) == h['shape'] and a.dtype.str == h['dtype']
             and base.digest(a) == h['sha256'], 'ARRAY_BYTES:' + k)
    return arrays


def prepare(plan):
    """All authentic arrays/axes and normalization are checked before factory."""
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='fit')
    cert = base.read(plan['inputs']['conditional_fit_certificate'])
    prior = base.read(plan['inputs']['fit_prior'])
    target = decode_npz(plan['inputs']['conditional_fit_arrays'], cert['array_headers'])
    need(np.array_equal(target['issue_ns'], ctx['truth']['issue_ns'])
         and np.array_equal(target['source_rows'], ctx['source_rows'])
         and ctx['provider'].input_binding(ctx['normalization']) == ctx['input_binding'], 'ACTUAL_INPUT_TARGET_JOIN')
    binding = plan['inputs']['fit_active_rows']
    need(base.ref(binding['path']) == binding, 'ORIGINAL_ACTIVE_ARCHIVE_SHA')
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(set(archive.files) == {'rows', 'issue_ns', 'source_rows'}, 'ORIGINAL_ACTIVE_ARRAYS')
        active = {k: archive[k] for k in archive.files}
    rows = np.flatnonzero(target['event_mask'][:, 0]).astype(np.int64)
    need(np.array_equal(rows, active['rows']) and base.digest(rows) == prior['active_FIT_rows_sha256']
         and np.array_equal(active['issue_ns'], target['issue_ns'][rows])
         and np.array_equal(active['source_rows'], target['source_rows'][rows])
         and base.digest(active['issue_ns']) == prior['active_FIT_issue_ns_sha256']
         and base.digest(active['source_rows']) == prior['active_FIT_source_rows_sha256']
         and len(rows) == prior['FIT_known'], 'ORIGINAL_KNOWN_SIDE_SAMPLER')
    need(target['event'].dtype == target['event_mask'].dtype == np.bool_
         and target['event'].shape == target['event_mask'].shape == (ctx['rows'], 1)
         and int(target['event'][rows, 0].sum()) == prior['FIT_UP_positive'], 'EXACT_KNOWN_SIDE_LABELS')
    return ctx, target, prior, rows


def cpu_state(model):
    import torch
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import state_sha
    persistent = set(model.state_dict())
    return {'state': state_sha(model.state_dict()),
        'CPU_RNG': state_sha({'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state()}),
        'modes': {n: m.training for n, m in model.named_modules()},
        'nonpersistent_buffers': state_sha({n: v for n, v in model.named_buffers() if n not in persistent}),
        'grad_none': all(p.grad is None for p in model.parameters()), 'CUDA_initialized': torch.cuda.is_initialized()}


def probe(plan):
    import torch
    start = time.monotonic()
    counts = dict.fromkeys(plan['limits'], 0)
    ctx, target, prior, active = prepare(plan)
    hydrated = time.monotonic()
    random.seed(plan['seed']); np.random.seed(plan['seed']); torch.random.default_generator.manual_seed(plan['seed'])
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    need(not torch.cuda.is_initialized(), 'CPU_BEFORE_FACTORY')
    owner = model_owner()
    model = owner.build_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'],
        architecture=plan['architecture'], task_contract=base.read(plan['inputs']['task_contract']), fit_prior=prior,
        device=torch.device('cpu'))
    counts['model_constructions'] += 1
    need(model.research_objective == plan['metadata']['model_contract']
         and all(p.device.type == 'cpu' for p in model.parameters()), 'ACTUAL_FRESH_CPU_CONTRACT')
    constructed = time.monotonic()
    before = cpu_state(model)
    modes = before['modes']; records = []
    try:
        model.eval()
        with torch.inference_mode():
            for n in plan['metadata']['forward_batch_rows']:
                take = active[:n]
                began = time.monotonic(); current = data.packet(ctx, take); gathered = time.monotonic()
                counts['provider_packet_gathers'] += 1
                output = model(**current['features']); finished = time.monotonic()
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take)
                z, valid = output['conditional_side_logits'], output['conditional_side_prediction_valid']
                p = prior['positive_probability']
                expected = torch.tensor(np.log(p) - np.log1p(-p), dtype=torch.float32)
                need(z.dtype == torch.float32 and z.shape == (n, 1) and bool(torch.isfinite(z).all())
                     and valid.dtype == torch.bool and valid.shape == z.shape and bool(valid.all())
                     and torch.equal(z, expected.expand_as(z)), 'FACTORY_PRIOR_FORWARD')
                records.append({'rows': n, 'feature_packet_seconds': gathered - began, 'forward_seconds': finished - gathered,
                    'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(ctx['source_rows'][take]),
                    'input_headers': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in current['features'].items()},
                    'logits_sha256': base.digest(z.numpy()), 'known_SIDE_rows': int(target['event_mask'][take, 0].sum())})
                need(not torch.cuda.is_initialized(), 'CPU_FORWARD_NO_CUDA')
    finally:
        for name, module in model.named_modules():
            module.training = modes[name]
    after = cpu_state(model)
    need(before == after and before['grad_none'] and not before['CUDA_initialized'], 'FORWARD_FULL_STATE_NONMUTATION')
    need(counts == plan['limits'] and len(records) == 2, 'ACTUAL_COMPLETE_COUNTS')
    return {'schema_version': SCHEMA + '_probe_result', 'complete': True,
        'metadata_identity': plan['metadata'], 'batches': records, 'CPU_state_before': before, 'CPU_state_after': after,
        'input_hydration_seconds': hydrated - start, 'factory_seconds': constructed - hydrated,
        'seconds': time.monotonic() - start, 'peak_RSS_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        'counts': counts, 'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0, 'CUDA_initialized': False,
        'feature_cache_scope': 'bound whole pre-TEST snapshot decoded; only authenticated FIT packets forwarded',
        'normalization_application': 'raw existing provider packets; canonical body normalizes internally once',
        'throughput_scope': 'two genuine CPU eval forwards; not backward/optimizer/GPU or full-FIT timing',
        'fresh_INITIAL_qualified': False, 'gradient_or_cold_resume_qualified': False,
        'direction_or_low_adverse_edge_proven': False}


def run(path, sha256, *, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution = require_capped_cpu_research_producer_execution()
    plan, binding, policy_ref, guard = inspect(path, sha256, admitted=not preflight)
    if preflight:
        return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL', 'plan': binding, 'execution': execution}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': policy_ref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame):
        raise TimeoutError('FULL_DIRECTION_PROBE_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(EXECUTION['internal_seconds'])
    started = time.monotonic()
    try:
        import torch
        def no_cuda(*args, **kwargs):
            raise RuntimeError('FULL_DIRECTION_CPU_CUDA_FORBIDDEN')
        def no_numerical_training(*args, **kwargs):
            raise RuntimeError('FULL_DIRECTION_PROBE_OPTIMIZER_OR_BACKWARD_FORBIDDEN')
        with patch.object(torch.cuda, '_lazy_init', no_cuda), \
             patch.object(torch.optim.Optimizer, '__init__', no_numerical_training), \
             patch.object(torch.Tensor, 'backward', no_numerical_training), \
             patch.object(torch.autograd, 'grad', no_numerical_training), \
             patch.object(torch.autograd, 'backward', no_numerical_training):
            result = probe(plan)
        need(base.ref(base.POLICY) == policy_ref
             and all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()), 'SOURCE_POLICY_BOOKENDS')
        need(all(payload_stat(plan['inputs'][k]) == v for k, v in plan['payload_stat'].items())
             and guard['denied_attempts'] == 0, 'INPUT_STAT_AND_IO_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'), 'JSON_INPUT_BOOKENDS')
        rb = base.publish_json(root, 'RESULT.json', {**result, 'plan': binding, 'claim': claim,
            'elapsed_seconds': time.monotonic() - started, 'execution': execution, 'payload_guard': guard,
            'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'TEST_accessed': False, 'M1_used': False, 'Entry_authority': False, 'economic_edge_proven': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': rb, 'test_data_used': False}
        base.publish_json(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1,
            'plan': binding, 'claim': claim, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--plan-json', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight', action='store_true'); a = p.parse_args()
    print(json.dumps(run(a.plan_json, a.plan_sha256, preflight=a.preflight), allow_nan=False))


if __name__ == '__main__':
    main()
