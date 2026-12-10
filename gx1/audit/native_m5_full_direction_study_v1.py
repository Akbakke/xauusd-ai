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
    if plan.get('kind') == 'relative_path_fit_data':
        return inspect_relative_path_fit_data(path, sha256, admitted=admitted)
    if plan.get('kind') == 'relative_path_fit_diagnostic':
        return inspect_relative_path_fit_diagnostic(path, sha256, admitted=admitted)
    if plan.get('kind') == 'fit_mtf_target_audit':
        return inspect_fit_mtf_target_audit(path, sha256, admitted=admitted)
    if plan.get('kind') == 'h4_preference_fit_data':
        return inspect_h4_preference_fit_data(path, sha256, admitted=admitted)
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
            if plan.get('kind') in ('relative_path_fit_data', 'relative_path_fit_diagnostic', 'fit_mtf_target_audit', 'h4_preference_fit_data'):
                def no_model(*args, **kwargs):
                    raise RuntimeError('FULL_DIRECTION_RELATIVE_DATA_MODEL_FORBIDDEN')
                with patch.object(torch.nn.Module, '__init__', no_model):
                    if plan['kind'] == 'h4_preference_fit_data':
                        result = h4_preference_fit_data(plan, binding, root)
                    elif plan['kind'] == 'fit_mtf_target_audit':
                        result = fit_mtf_target_audit(plan, binding, root)
                    else:
                        result = (relative_path_fit_diagnostic(plan, binding, root) if plan['kind'] == 'relative_path_fit_diagnostic'
                                  else relative_path_fit_data(plan, binding, root))
            else:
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




# CUDA probe is a separate exact admission. All preceding CPU functions stay
# unchanged; the closed CPU result is evidence, never an initializer or gate.

def cuda_execution():
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_probe_execution
    return full_direction_cuda_probe_execution()


def cpu_probe_parent_refs(name):
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_PROBE_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'CPU_PARENT_NAME')
    policy = json.loads(base.POLICY.read_text()); g = policy[name.lower()]
    return {'plan': g['plan'], 'claim': g['claim'], 'result': g['result'], 'terminal': g['terminal'],
        'SOURCE_receipt': g['SOURCE_backup']['receipt'], 'SOURCE_manifest': g['SOURCE_backup']['manifest'],
        'FINAL_receipt': g['FINAL_backup']['receipt'], 'FINAL_manifest': g['FINAL_backup']['manifest']}


def preserved_cpu_source(parent_plan):
    import hashlib, subprocess
    raw = subprocess.check_output(['git', 'show', parent_plan['source_commit'] + ':' + SELF_PATH], cwd=base.REPO)
    need(hashlib.sha256(raw).hexdigest() == parent_plan['source_owners'][SELF_PATH], 'ORIGINAL_CPU_SOURCE_SHA')
    text = raw.decode(); footer = "\nif __name__ == '__main__':\n    main()"
    need(text.count(footer) == 1, 'ORIGINAL_CPU_FOOTER')
    prefix = text[:text.index(footer)]
    current = (base.REPO / SELF_PATH).read_text()
    need(current.startswith(prefix), 'ORIGINAL_CPU_PREFIX_BYTE_EXACT')
    return {'source_commit': parent_plan['source_commit'], 'original_owner_sha256': parent_plan['source_owners'][SELF_PATH],
        'preserved_prefix_sha256': hashlib.sha256(prefix.encode()).hexdigest(), 'old_CPU_functions_byte_exact': True}


def verify_cpu_probe_parent(refs):
    expected = {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}
    need(type(refs) is dict and set(refs) == expected, 'CPU_PARENT_REFS')
    documents = {k: base.read(v) for k, v in refs.items()}
    keys = {k: 'cpu_probe_' + k for k in ancestry.PARENT_KEYS}
    all_inputs = {'cpu_probe_' + k: v for k, v in refs.items()}
    all_documents = {'cpu_probe_' + k: v for k, v in documents.items()}
    policy = json.loads(base.POLICY.read_text())
    ancestry.validate_parents({'inputs': all_inputs, 'parents': {'cpu_probe': keys}}, policy, all_documents)
    p, result = documents['plan'], documents['result']; g = policy[p['stage']]
    need(p.get('schema_version') == SCHEMA + '_plan' and p.get('kind') == 'probe'
         and p.get('execution') == EXECUTION and p.get('training_authorized') is False
         and result.get('complete') is True and result.get('counts') == p['limits']
         and result.get('CUDA_initialized') is False and result.get('SCORE_labels_loaded') is False
         and result.get('SCORE_rows_forwarded') == 0
         and result.get('CPU_state_before') == result.get('CPU_state_after')
         and all(result.get(k) is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')),
         'COMPLETE_ZERO_UPDATE_CPU_PARENT')
    source = {'receipt': refs['SOURCE_receipt'], 'manifest': refs['SOURCE_manifest']}
    receipt, manifest = documents['SOURCE_receipt'], documents['SOURCE_manifest']
    need(g.get('SOURCE_backup_verified') is True and g.get('SOURCE_backup') == source
         and receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == refs['plan']
         and receipt.get('manifest_sha256') == refs['SOURCE_manifest']['sha256']
         and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
         'CPU_SOURCE_PHYSICAL_PROOF')
    members = {(v['path'], v['sha256']) for v in manifest['files']}
    need(type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
         and (refs['plan']['path'], refs['plan']['sha256']) in members, 'CPU_SOURCE_PLAN_MEMBER')
    return {'plan': p, 'result': result, 'source_preservation': preserved_cpu_source(p)}


def build_cuda_probe_plan(*, name, output_root, inputs, parents, source_owners, architecture, seed, runtime, cpu_probe_parent):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_PROBE_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'CUDA_PROBE_NAME')
    core.future_cuda_require_runtime(runtime)
    need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'CUDA_RUNTIME_SOURCE')
    with metadata_only():
        parent = verify_cpu_probe_parent(cpu_probe_parent)
        old = parent['plan']
        need(inputs == old['inputs'] and parents == old['parents'] and architecture == old['architecture']
             and type(seed) is int and seed == old['seed'], 'UNCHANGED_CPU_INPUT_AND_RECIPE')
        facts = metadata(inputs, parents, architecture)
        need(facts == old['metadata'], 'UNCHANGED_NATIVE_FUNCTION_METADATA')
    parent_map = {k: 'cpu_probe_' + k for k in cpu_probe_parent}
    merged = {**inputs, **{parent_map[k]: v for k, v in cpu_probe_parent.items()}}
    return {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_probe', 'name': name, 'stage': name.lower(),
        'output_root': str(output_root), 'source_commit': base.git('rev-parse', 'HEAD'),
        'source_owners': source_owners, 'inputs': merged, 'parents': parents, 'cpu_probe_parent': parent_map,
        'original_cpu_source_proof': parent['source_preservation'], 'architecture': architecture, 'seed': seed,
        'metadata': {**facts, 'runtime': runtime}, 'payload_stat': {k: payload_stat(inputs[k]) for k in PAYLOAD_KEYS},
        'execution': cuda_execution(), 'max_invocations': 1, 'limits': dict(old['limits']),
        'training_authorized': False, 'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False}


def inspect_cuda(path, sha256, *, admitted):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'CUDA_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; p = base.read(binding)
    need(p.get('kind') == 'cuda_probe' and p.get('schema_version') == SCHEMA + '_plan'
         and p['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/contracts/gx1_capped_execution_v1.py',
              'scripts/gx1_capped_run.sh', 'scripts/gx1_guarded_trainer_exec.sh'} <= set(p['source_owners']), 'CUDA_SOURCE_KIND')
    root = Path(p['output_root'])
    need(root.is_absolute() and root.resolve() == root and root.parent.parent == Path('/home/andre2/GX1_RUNS')
         and root.name == p['name'] and not root.exists(), 'CUDA_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
         and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'CUDA_FROZEN_SOURCE')
    policy_ref = base.ref(base.POLICY); validate_gate(base.read(policy_ref), p, binding, admitted=admitted)
    guard = payload_guard(p)
    expected_parent_keys = {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}
    need(type(p.get('cpu_probe_parent')) is dict and set(p['cpu_probe_parent']) == expected_parent_keys
         and all(p['cpu_probe_parent'][k] == 'cpu_probe_' + k for k in expected_parent_keys), 'CPU_PARENT_INPUT_ROLES')
    parent_refs = {k: p['inputs'][v] for k, v in p['cpu_probe_parent'].items()}
    parent = verify_cpu_probe_parent(parent_refs)
    original = parent['plan']['inputs']
    need(set(p['inputs']) == set(original) | set(p['cpu_probe_parent'].values())
         and all(p['inputs'][k] == v for k, v in original.items()), 'EXACT_CUDA_INPUT_PROJECTION')
    rebuilt = build_cuda_probe_plan(name=p['name'], output_root=p['output_root'], inputs=original,
        parents=p['parents'], source_owners=p['source_owners'], architecture=p['architecture'], seed=p['seed'],
        runtime=p['metadata']['runtime'], cpu_probe_parent=parent_refs)
    need(p == rebuilt and not torch.cuda.is_initialized(), 'CUDA_CANONICAL_METADATA_ONLY')
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(p['metadata']['runtime'], live)
    return {'plan': binding, 'plan_value': p, 'policy': policy_ref, 'output_root': str(root),
            'live_runtime': live, 'preflight': not admitted, 'payload_guard': guard}


def cuda_state(model):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(torch.cuda.is_initialized(), 'CUDA_STATE_AFTER_GUARD_ONLY')
    persistent = set(model.state_dict())
    return {'state': core.state_sha(model.state_dict()), 'full_RNG': core.state_sha(core.training_rng()),
        'modes': {n: m.training for n, m in model.named_modules()},
        'nonpersistent_buffers': core.state_sha({n: v for n, v in model.named_buffers() if n not in persistent}),
        'grad_none': all(p.grad is None for p in model.parameters()), 'CUDA_initialized': True}


def probe_cuda(plan):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(not torch.cuda.is_initialized(), 'CUDA_PROBE_FRESH_CONTEXT')
    started = time.monotonic(); ctx, target, prior, active = prepare(plan); hydrated = time.monotonic()
    procedure = base.read(plan['inputs']['procedure'])
    runtime = core.future_cuda_seed_and_runtime({'recipe': procedure['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    owner = model_owner()
    model = owner.build_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'],
        architecture=plan['architecture'], task_contract=base.read(plan['inputs']['task_contract']), fit_prior=prior,
        device=torch.device('cuda:0'))
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    need(model.research_objective == plan['metadata']['model_contract']
         and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'FRESH_CUDA_MODEL_CONTRACT')
    constructed = time.monotonic(); before = cuda_state(model); records = []
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
            for n in plan['metadata']['forward_batch_rows']:
                take = active[:n]; torch.cuda.synchronize()
                began = time.monotonic(); current = data.packet(ctx, take); gathered = time.monotonic()
                counts['provider_packet_gathers'] += 1
                features = {k: v.to(torch.device('cuda:0')) for k, v in current['features'].items()}
                output = model(**features); torch.cuda.synchronize(); finished = time.monotonic()
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take)
                z, valid = output['conditional_side_logits'], output['conditional_side_prediction_valid']
                probability = prior['positive_probability']
                expected = torch.tensor(np.log(probability) - np.log1p(-probability), dtype=torch.float32, device='cuda:0')
                need(z.device.type == 'cuda' and z.dtype == torch.float32 and z.shape == (n, 1)
                     and bool(torch.isfinite(z).all()) and valid.dtype == torch.bool and valid.shape == z.shape
                     and bool(valid.all()) and torch.equal(z, expected.expand_as(z)), 'CUDA_FACTORY_PRIOR_FORWARD')
                need(torch.cuda.max_memory_reserved() <= plan['execution']['cuda_peak_reserved_bytes_max'], 'CUDA_RESERVED_BOUND')
                records.append({'rows': n, 'feature_packet_seconds': gathered - began, 'forward_including_transfer_seconds': finished - gathered,
                    'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(ctx['source_rows'][take]),
                    'input_headers': {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'device': str(v.device)} for k, v in features.items()},
                    'logits_sha256': base.digest(z.detach().cpu().numpy()), 'known_SIDE_rows': int(target['event_mask'][take, 0].sum())})
                del current, features, output, z, valid
    finally:
        for name, module in model.named_modules():
            module.training = before['modes'][name]
    torch.cuda.synchronize(); after = cuda_state(model)
    need(before == after and before['grad_none'] and counts == plan['limits'] and len(records) == 2, 'CUDA_FULL_STATE_AND_COUNTS')
    return {'schema_version': SCHEMA + '_cuda_probe_result', 'complete': True, 'metadata_identity': plan['metadata'],
        'batches': records, 'CUDA_state_before': before, 'CUDA_state_after': after, 'CUDA_runtime': runtime,
        'input_hydration_seconds': hydrated - started, 'factory_and_CUDA_setup_seconds': constructed - hydrated,
        'seconds': time.monotonic() - started, 'peak_RSS_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        'CUDA_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()), 'CUDA_peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
        'counts': counts, 'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0, 'CUDA_initialized': True,
        'feature_cache_scope': 'bound whole pre-TEST snapshot decoded; only authenticated FIT packets forwarded',
        'normalization_application': 'raw existing provider packets; canonical body normalizes internally once',
        'throughput_scope': 'two genuine synchronized CUDA FP32 eval forwards including transfer; no backward/optimizer/full-FIT timing',
        'fresh_INITIAL_qualified': False, 'gradient_or_cold_resume_qualified': False, 'direction_or_low_adverse_edge_proven': False}


def run_cuda(path, sha256, *, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_full_direction_cuda_probe_execution
    proof = require_full_direction_cuda_probe_execution(plan_sha256=sha256)
    need(type(proof.get('bound_metadata')) is dict, 'CHECKED_CUDA_METADATA')
    bound = proof['bound_metadata']; execution = {k: v for k, v in proof.items() if k != 'bound_metadata'}
    p, binding, policy_ref, guard = (bound[k] for k in ('plan_value', 'plan', 'policy', 'payload_guard'))
    need(binding == {'path': str(path), 'sha256': sha256} and bound['preflight'] is preflight, 'CUDA_CALL_BINDING')
    if preflight:
        return {'status': 'PREFLIGHT_CUDA_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL', 'plan': binding, 'execution': execution}
    root = Path(p['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': policy_ref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame):
        raise TimeoutError('FULL_DIRECTION_CUDA_PROBE_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(p['execution']['internal_seconds'])
    started = time.monotonic()
    try:
        import torch
        from gx1.audit import native_future_state_step_observer_cold_recovery_v1 as recovery
        def no_training(*args, **kwargs):
            raise RuntimeError('FULL_DIRECTION_CUDA_PROBE_OPTIMIZER_OR_BACKWARD_FORBIDDEN')
        with patch.object(torch.optim.Optimizer, '__init__', no_training), patch.object(torch.Tensor, 'backward', no_training), \
             patch.object(torch.autograd, 'grad', no_training), patch.object(torch.autograd, 'backward', no_training):
            result = probe_cuda(p)
        boots = recovery.observe_boots()
        expected_boots = {k: p['metadata']['runtime'][k] for k in ('physical_windows_boot_id', 'wsl_boot_id')}
        need(recovery.boot_matches(expected_boots, boots), 'CUDA_SAME_BOOT_BOOKENDS')
        need(base.ref(base.POLICY) == policy_ref and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'CUDA_SOURCE_POLICY_BOOKENDS')
        need(all(payload_stat(p['inputs'][k]) == v for k, v in p['payload_stat'].items())
             and guard['denied_attempts'] == 0, 'CUDA_INPUT_STAT_AND_IO_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in p['inputs'].values() if Path(v['path']).suffix == '.json'), 'CUDA_JSON_INPUT_BOOKENDS')
        rb = base.publish_json(root, 'RESULT.json', {**result, 'plan': binding, 'claim': claim,
            'elapsed_seconds': time.monotonic() - started, 'execution': execution, 'payload_guard': guard,
            'boot_bookends': boots, 'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'TEST_accessed': False, 'M1_used': False, 'Entry_authority': False, 'economic_edge_proven': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': rb, 'test_data_used': False}
        base.publish_json(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1,
            'plan': binding, 'claim': claim, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)


def _dispatch_main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--plan-json', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight', action='store_true'); a = p.parse_args()
    document = base.read({'path': str(a.plan_json), 'sha256': a.plan_sha256})
    if document.get('kind') == 'cuda_probe':
        print(json.dumps(run_cuda(a.plan_json, a.plan_sha256, preflight=a.preflight), allow_nan=False))
    else:
        main()




# Own INITIAL and the two-step technical trajectory. These never authorize a
# scientific fit, and qualification checkpoints cannot initialize one.

def qualification_execution(role):
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_qualification_execution
    return full_direction_cuda_qualification_execution(role)


def qualification_parent_refs(name):
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_(PROBE|INITIAL|WARM)_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'QUALIFICATION_PARENT_NAME')
    g = json.loads(base.POLICY.read_text())[name.lower()]
    return {'plan': g['plan'], 'claim': g['claim'], 'result': g['result'], 'terminal': g['terminal'],
        'SOURCE_receipt': g['SOURCE_backup']['receipt'], 'SOURCE_manifest': g['SOURCE_backup']['manifest'],
        'FINAL_receipt': g['FINAL_backup']['receipt'], 'FINAL_manifest': g['FINAL_backup']['manifest']}


def _closed_qualification_parent(refs, role):
    import hashlib, subprocess
    need(set(refs) == {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}, 'QUALIFICATION_PARENT_ROLES')
    docs = {k: base.read(v) for k, v in refs.items()}; keys = {k: 'parent_' + k for k in ancestry.PARENT_KEYS}
    inputs = {'parent_' + k: v for k, v in refs.items()}; documents = {'parent_' + k: v for k, v in docs.items()}
    policy = json.loads(base.POLICY.read_text())
    ancestry.validate_parents({'inputs': inputs, 'parents': {'parent': keys}}, policy, documents)
    p, result = docs['plan'], docs['result']; g = policy[p['stage']]
    expected = ('cuda_probe', None) if role == 'initial' else ('cuda_qualification', 'initial' if role == 'warm' else 'warm')
    need((p.get('kind'), p.get('role')) == expected and result.get('complete') is True
         and result.get('counts') == p['limits']
         and all(result.get(k) is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')),
         'EXACT_COMPLETED_QUALIFICATION_PARENT')
    source = {'receipt': refs['SOURCE_receipt'], 'manifest': refs['SOURCE_manifest']}
    receipt, manifest = docs['SOURCE_receipt'], docs['SOURCE_manifest']
    need(g.get('SOURCE_backup_verified') is True and g.get('SOURCE_backup') == source
         and receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == refs['plan']
         and receipt.get('manifest_sha256') == refs['SOURCE_manifest']['sha256']
         and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
         'QUALIFICATION_PARENT_SOURCE_PROOF')
    pairs = {(v['path'], v['sha256']) for v in manifest['files'] + docs['FINAL_manifest']['files']}
    need(receipt['members_verified'] == len(manifest['files']) and (refs['plan']['path'], refs['plan']['sha256']) in pairs,
         'QUALIFICATION_PARENT_SOURCE_MEMBER')
    raw = subprocess.check_output(['git', 'show', p['source_commit'] + ':' + SELF_PATH], cwd=base.REPO)
    need(hashlib.sha256(raw).hexdigest() == p['source_owners'][SELF_PATH], 'QUALIFICATION_PARENT_SOURCE_SHA')
    call = '_dispatch_main' if p['kind'] == 'cuda_probe' else '_dispatch_qualification_main'
    footer = "\nif __name__ == '__main__':\n    " + call + '()'
    old = raw.decode(); need(old.count(footer) == 1, 'QUALIFICATION_PARENT_SOURCE_FOOTER')
    prefix = old[:old.index(footer)]
    need((base.REPO / SELF_PATH).read_text().startswith(prefix), 'PRIOR_STAGE_FUNCTIONS_BYTE_EXACT')
    return {'plan': p, 'result': result, 'witnessed_pairs': pairs,
            'source_prefix_sha256': hashlib.sha256(prefix.encode()).hexdigest()}


def _qualification_extra(inputs, key, binding, pairs):
    need((binding['path'], binding['sha256']) in pairs, 'QUALIFICATION_EXTRA_WITNESS:' + key)
    inputs[key] = binding


def build_qualification_plan(*, name, role, source_owners, runtime, parent):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(role in ('initial', 'warm', 'cold') and type(name) is str
         and re.fullmatch('NATIVE_FULL_DIRECTION_CUDA_' + role.upper() + r'_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'QUALIFICATION_COORDINATES')
    core.future_cuda_require_runtime(runtime)
    need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'QUALIFICATION_RUNTIME_SOURCE')
    with metadata_only():
        old = _closed_qualification_parent(parent, role); args = planning_inputs()
        facts = metadata(args['inputs'], args['parents'], args['architecture'])
        need(all(old['plan']['inputs'].get(k) == v for k, v in args['inputs'].items())
             and facts['model_contract'] == old['plan']['metadata']['model_contract'], 'QUALIFICATION_UNCHANGED_FUNCTION')
        inputs = dict(args['inputs']); parent_map = {k: 'qualification_parent_' + k for k in parent}
        inputs.update({parent_map[k]: v for k, v in parent.items()})
        factory = None
        if role != 'initial':
            for key in ('factory_reference', 'initial_score'):
                _qualification_extra(inputs, key, old['result'][key], old['witnessed_pairs'])
            factory = base.read(inputs['factory_reference'])
            need(factory['model_contract'] == facts['model_contract']
                 and factory['FIT_issue_ns_sha256'] == facts['FIT_issue_ns_sha256']
                 and factory['FIT_rows'] == facts['FIT_rows'], 'OWN_FACTORY_REFERENCE')
        if role == 'cold':
            cp = old['result']['checkpoints']
            _qualification_extra(inputs, 'restore_checkpoint', cp['CURSOR001']['checkpoint'], old['witnessed_pairs'])
            _qualification_extra(inputs, 'restore_receipt', cp['CURSOR001']['receipt'], old['witnessed_pairs'])
            _qualification_extra(inputs, 'reference_receipt', cp['REFERENCE_CURSOR002']['receipt'], old['witnessed_pairs'])
    n = facts['FIT_rows']; batch = facts['forward_batch_rows'][1]; active = facts['known_SIDE_rows']
    batches = (active + batch - 1) // batch; tail = active - batch * (batches - 1)
    need((n, active, batch, batches, tail) == (70579, 12927, 96, 135, 63), 'QUALIFICATION_GEOMETRY')
    forward_batches, rows, updates = ((n + batch - 1) // batch, n, 0) if role == 'initial' else ((2, batch + tail, 2) if role == 'warm' else (1, tail, 1))
    cp_writes = 1 if role in ('initial', 'cold') else 2
    limits = {'model_constructions': 1, 'NN_forwards': forward_batches, 'provider_packet_gathers': forward_batches,
        'forward_rows': rows, 'optimizer_constructions': int(role != 'initial'), 'optimizer_updates': updates,
        'backward_calls': updates, 'normalization_fits': 0, 'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'checkpoint_writes': cp_writes, 'checkpoint_readbacks': cp_writes,
        'checkpoint_loads': int(role == 'cold'), 'model_restores': 1 if role in ('initial', 'cold') else 0}
    return {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_qualification', 'role': role, 'name': name, 'stage': name.lower(),
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners,
        'inputs': inputs, 'parents': args['parents'], 'qualification_parent': parent_map,
        'prior_stage_source_prefix_sha256': old['source_prefix_sha256'], 'architecture': args['architecture'], 'seed': args['seed'],
        'metadata': {**facts, 'runtime': runtime}, 'factory': factory,
        'payload_stat': {k: payload_stat(inputs[k]) for k in (*PAYLOAD_KEYS, *(('restore_checkpoint',) if role == 'cold' else ()))},
        'execution': qualification_execution(role), 'max_invocations': 1, 'limits': limits,
        'qualification_batch_order': [] if role == 'initial' else [0, batches - 1],
        'training_authorized': role != 'initial', 'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False}


def validate_qualification_gate(policy, plan, binding, *, admitted):
    training = admitted and plan['role'] != 'initial'
    expected = {k: training if k in ('training_enabled', 'native_training_enabled') else False for k in base.CLOSED_FLAGS}
    need(all(policy.get(k) is v for k, v in expected.items()), 'QUALIFICATION_EXACT_GLOBAL_FLAGS')
    g = policy.get(plan['stage'], {})
    need(g.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and g.get('execution_authorized') is admitted and g.get('training_authorized') is training
         and g.get('plan') == binding and g.get('relaunch_authorized') is False and g.get('TEST_authorized') is False,
         'QUALIFICATION_EXACT_GATE')
    need(all(type(g.get(k)) is int and g[k] == v for k, v in {'max_invocations': 1, 'claimed_invocations': 0,
        'completed_invocations': 0, 'remaining_invocations': int(admitted)}.items()), 'QUALIFICATION_COUNTERS')
    q = base.read(g['source_qualification'])
    need(q.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes', {}).get(SCHEMA) == plan['source_owners'], 'QUALIFICATION_SCOPE')
    if admitted:
        w = policy['current_work'][WORK_KEY]
        need(w['active_plan'] == binding and w['active_stage'] == plan['stage'], 'QUALIFICATION_WORK_OWNER')
        need(g.get('SOURCE_backup_verified') is True, 'QUALIFICATION_SOURCE_REQUIRED')
        source = g['SOURCE_backup']; receipt, manifest = (base.read(source[k]) for k in ('receipt', 'manifest'))
        need(receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == binding
             and receipt.get('manifest_sha256') == source['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
             'QUALIFICATION_SOURCE_PHYSICAL')
        pairs = {(v['path'], v['sha256']) for v in manifest['files']}
        required = [binding, g['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path': str(base.REPO / k), 'sha256': v} for k, v in plan['source_owners'].items()]
        need(receipt['members_verified'] == len(manifest['files']) and all((v['path'], v['sha256']) in pairs for v in required),
             'QUALIFICATION_SOURCE_MEMBERS')


def inspect_qualification(path, sha256, *, admitted):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'QUALIFICATION_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; p = base.read(binding)
    if p.get('model_function') == RELATIVE_MODEL_FUNCTION:
        return inspect_relative_qualification(path, sha256, admitted=admitted)
    if p.get('model_function') in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION):
        return inspect_relative_qualification(path, sha256, admitted=admitted, model_function=p['model_function'])
    need(p.get('kind') == 'cuda_qualification' and p.get('schema_version') == SCHEMA + '_plan'
         and p['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_future_state_training_v1.py',
              'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh',
              'scripts/gx1_guarded_trainer_exec.sh'} <= set(p['source_owners']), 'QUALIFICATION_SOURCE_KIND')
    root = Path(p['output_root'])
    need(root.is_absolute() and root.resolve() == root and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
         and root.name == p['name'] and not root.exists(), 'QUALIFICATION_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
         and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'QUALIFICATION_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); validate_qualification_gate(base.read(pref), p, binding, admitted=admitted)
    guard = qualification_payload_guard(p)
    pm = p['qualification_parent']; need(set(pm) == {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}
        and all(pm[k] == 'qualification_parent_' + k for k in pm), 'QUALIFICATION_PARENT_INPUT_ROLES')
    rebuilt = build_qualification_plan(name=p['name'], role=p['role'], source_owners=p['source_owners'],
        runtime=p['metadata']['runtime'], parent={k: p['inputs'][v] for k, v in pm.items()})
    need(p == rebuilt and not torch.cuda.is_initialized(), 'QUALIFICATION_CANONICAL_METADATA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(p['metadata']['runtime'], live)
    return {'plan': binding, 'plan_value': p, 'policy': pref, 'output_root': str(root), 'live_runtime': live,
            'preflight': not admitted, 'payload_guard': guard}


def _qualification_model(plan):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    started = time.monotonic(); ctx, target, prior, active = prepare(plan)
    procedure = base.read(plan['inputs']['procedure'])
    runtime = core.future_cuda_seed_and_runtime({'recipe': procedure['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    model = model_owner().build_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'],
        architecture=plan['architecture'], task_contract=base.read(plan['inputs']['task_contract']), fit_prior=prior,
        device=torch.device('cuda:0'))
    need(model.research_objective == plan['metadata']['model_contract']
         and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'QUALIFICATION_ACTUAL_MODEL')
    return model, ctx, target, prior, active, procedure['recipe'], runtime, time.monotonic() - started


def _qualification_outside(model):
    from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    return {**cold.outside_state(model), 'frozen_parameters_sha256': core.state_sha({n: p for n, p in model.named_parameters() if not p.requires_grad})}


def _strict_npz_bytes(raw, headers):
    # Check the exact serialized inventory before durable final publication.
    import hashlib, io
    with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
        need(len(saved.files) == len(headers) and set(saved.files) == set(headers), 'NPZ_PREPUBLICATION_NAMES')
        for k, h in headers.items():
            a = saved[k]
            need(not a.dtype.hasobject and list(a.shape) == h['shape'] and a.dtype.str == h['dtype']
                 and base.digest(a) == h['sha256'], 'NPZ_PREPUBLICATION_BYTES:' + k)
    return hashlib.sha256(raw).hexdigest()


def _publish_qualification_npz(root, name, arrays):
    import io
    stream = io.BytesIO(); np.savez_compressed(stream, **arrays); raw = stream.getvalue(); stream.close()
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    headers = {k: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': base.digest(a)} for k, a in arrays.items()}
    expected_sha = _strict_npz_bytes(raw, headers)
    path = root / name; _publish_bytes(path, raw); binding = base.ref(path)
    need(binding['sha256'] == expected_sha, 'QUALIFICATION_NPZ_PUBLISHED_SHA')
    with np.load(path, allow_pickle=False) as saved:
        need(set(saved.files) == set(arrays) and all(saved[k].dtype == a.dtype and np.array_equal(saved[k], a) for k, a in arrays.items()), 'QUALIFICATION_NPZ_READBACK')
    return {'arrays': binding, 'array_headers': {k: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': base.digest(a)} for k, a in arrays.items()}}




class _DirectionPathNPZBoundedReader:
    # Zip/NPY readers must never turn an archive/member into an unbounded read.
    def __init__(self, stream):
        self.stream = stream

    def read(self, size=-1):
        limit = 1024 * 1024
        if size is None or size < 0:
            at = self.stream.tell(); self.stream.seek(0, os.SEEK_END)
            size = self.stream.tell() - at; self.stream.seek(at)
        need(type(size) is int and 0 <= size <= limit, 'DIRECTION_PATH_NPZ_READ_BOUND')
        return self.stream.read(size)

    def seek(self, *args):
        return self.stream.seek(*args)

    def tell(self):
        return self.stream.tell()

    def seekable(self):
        return True


def _direction_path_npz_array_headers(arrays):
    "Hash the C serialization with bounded row/iterator views, including NaN bits."
    import hashlib
    need(type(arrays) is dict and bool(arrays), 'DIRECTION_PATH_NPZ_ARRAYS')
    headers = {}
    for key, value in arrays.items():
        need(type(key) is str and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) is not None
             and key != 'file', 'DIRECTION_PATH_NPZ_ARRAY_NAME')
        need(isinstance(value, np.ndarray) and not value.dtype.hasobject
             and value.dtype.fields is None and value.dtype.subdtype is None,
             'DIRECTION_PATH_NPZ_ARRAY_DTYPE:' + key)
        need(value.flags.c_contiguous or not value.flags.f_contiguous,
             'DIRECTION_PATH_NPZ_FORTRAN_ONLY:' + key)
        digest = hashlib.sha256(); count = value.shape[0] if value.ndim else 1
        for left in range(0, count, 4096):
            rows = value[left:left+4096] if value.ndim else value.reshape(1)
            with np.nditer(rows, flags=['external_loop', 'buffered', 'zerosize_ok'],
                    op_flags=['readonly', 'contig'], order='C',
                    buffersize=max(1, (1024*1024)//max(1, value.dtype.itemsize))) as chunks:
                for chunk in chunks:
                    view = memoryview(chunk).cast('B')
                    for start in range(0, len(view), 1024*1024):
                        digest.update(view[start:start+1024*1024])
        headers[key] = {'shape': list(value.shape), 'dtype': value.dtype.str,
                        'sha256': digest.hexdigest()}
    return headers


def _direction_path_npz_stream_sha(stream):
    import hashlib
    digest = hashlib.sha256(); stream.seek(0)
    while True:
        block = stream.read(1024*1024)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def _direction_path_npz_archive_check(stream, headers):
    "Validate ZIP inventory and each NPY header/payload without ndarray decoding."
    import hashlib, math, zipfile
    stream.seek(0)
    with zipfile.ZipFile(_DirectionPathNPZBoundedReader(stream), 'r') as archive:
        members = archive.infolist(); names = [member.filename for member in members]
        need(len(names) == len(headers) and set(names) == {key+'.npy' for key in headers},
             'DIRECTION_PATH_NPZ_MEMBER_NAMES')
        for info in members:
            key = info.filename[:-4]; expected = headers[key]
            need(not info.is_dir() and not (info.flag_bits & 1)
                 and info.compress_type == zipfile.ZIP_DEFLATED, 'DIRECTION_PATH_NPZ_MEMBER_FORMAT:' + key)
            with archive.open(info, 'r') as member:
                reader = _DirectionPathNPZBoundedReader(member)
                version = np.lib.format.read_magic(reader)
                need(version in ((1, 0), (2, 0)), 'DIRECTION_PATH_NPZ_NPY_VERSION:' + key)
                read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                               else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = read_header(reader)
                need(not fortran and not dtype.hasobject and dtype.fields is None
                     and dtype.subdtype is None and list(shape) == expected['shape']
                     and dtype.str == expected['dtype'], 'DIRECTION_PATH_NPZ_HEADER:' + key)
                remaining = math.prod(shape) * dtype.itemsize
                need(info.file_size == member.tell()+remaining, 'DIRECTION_PATH_NPZ_PAYLOAD_SIZE:' + key)
                digest = hashlib.sha256()
                while remaining:
                    size = min(remaining, 1024*1024); block = reader.read(size)
                    need(len(block) == size, 'DIRECTION_PATH_NPZ_TRUNCATED:' + key)
                    digest.update(block); remaining -= size
                need(reader.read(1) == b'' and digest.hexdigest() == expected['sha256'],
                     'DIRECTION_PATH_NPZ_PAYLOAD_SHA:' + key)


def _publish_direction_path_npz(root, name, arrays):
    "Disk-staged immutable NPZ: one stage FD, canonical SHA open, archive open."
    import uuid
    from gx1.contracts.immutable_event_authority_v1 import _publish_file_noreplace, _fsync_directory
    root = Path(root); path = root/name
    need(type(name) is str and Path(name).name == name and name.endswith('.npz')
         and root.is_absolute() and root.resolve() == root and root.is_dir()
         and not root.is_symlink(), 'DIRECTION_PATH_NPZ_CANONICAL_DESTINATION')
    headers = _direction_path_npz_array_headers(arrays)
    stage_path = root / f'.{path.name}.staging.{uuid.uuid4().hex}'
    flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL
             | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0))
    fd = os.open(stage_path, flags, 0o600); published = False; stream = None
    try:
        os.fchmod(fd, 0o644); stream = os.fdopen(fd, 'w+b', closefd=False)
        np.savez_compressed(stream, **arrays); stream.flush(); os.fsync(fd)
        before = os.fstat(fd)
        expected_sha = _direction_path_npz_stream_sha(stream)
        _direction_path_npz_archive_check(stream, headers)
        after = os.fstat(fd); registered = stage_path.lstat()
        identity = ('st_dev', 'st_ino', 'st_mode', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        need(all(getattr(before, key) == getattr(after, key) == getattr(registered, key)
                 for key in identity), 'DIRECTION_PATH_NPZ_STAGED_IDENTITY')
        stream.close(); stream = None; os.close(fd); fd = -1
        _publish_file_noreplace(stage_path, path); published = True; _fsync_directory(root)
        binding = base.ref(path)
        need(binding['sha256'] == expected_sha, 'DIRECTION_PATH_NPZ_PUBLISHED_SHA')
        with path.open('rb') as saved:
            _direction_path_npz_archive_check(saved, headers)
        return {'arrays': binding, 'array_headers': headers}
    finally:
        if stream is not None:
            stream.close()
        if fd >= 0:
            os.close(fd)
        if not published:
            stage_path.unlink(missing_ok=True)

def qualification_initial(plan, binding, root):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import binary_summary
    model, ctx, target, prior, active, recipe, runtime, setup = _qualification_model(plan)
    before = cuda_state(model); outside = _qualification_outside(model)
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    names = [n for n, _ in model.trainable_named_parameters()]; n = ctx['rows']; batch = plan['metadata']['forward_batch_rows'][1]
    logits = np.empty((n, 1), np.float32); valid = np.empty((n, 1), bool); records = []; forwards = 0
    device = next(model.parameters()).device
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            p = prior['positive_probability']; expected = torch.tensor(np.log(p) - np.log1p(-p), dtype=torch.float32, device=device)
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); packet = data.packet(ctx, take)
                counts['provider_packet_gathers'] += 1
                output = _qualification_forward(model, packet['features'])
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take)
                z, mask = output['conditional_side_logits'], output['conditional_side_prediction_valid']
                need(z.dtype == torch.float32 and z.shape == (len(take), 1) and bool(torch.isfinite(z).all())
                     and torch.equal(z, expected.expand_as(z)) and mask.dtype == torch.bool and mask.shape == z.shape
                     and bool(mask.all()), 'INITIAL_FULL_AXIS_PRIOR')
                logits[take] = z.cpu().numpy(); valid[take] = mask.cpu().numpy(); forwards += 1
                records.append({'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]),
                    'source_rows_sha256': base.digest(target['source_rows'][take]), 'logits_sha256': base.digest(logits[take])})
    finally:
        for name, module in model.named_modules(): module.training = before['modes'][name]
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'INITIAL_WHOLE_READOUT_STATE_NONMUTATION')
    need(forwards == plan['limits']['NN_forwards'] and sum(v['rows'] for v in records) == n and valid.all(), 'INITIAL_WHOLE_AXIS_COUNTS')
    prediction = _publish_qualification_npz(root, 'INITIAL_LOGITS.npz', {'conditional_side_logits': logits,
        'conditional_side_prediction_valid': valid, 'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']})
    summary = binary_summary(logits[active, 0].astype(np.float64), target['event'][active, 0], train_positive_prior=prior['positive_probability'])
    score = base.publish_json(root, 'INITIAL_SCORE.json', {'metrics': summary, 'rows': n, 'known_SIDE_rows': len(active),
        'initial_prior_F32_bit_exact': True, 'FIT_issue_ns_sha256': base.digest(target['issue_ns']),
        'FIT_source_rows_sha256': base.digest(target['source_rows']), 'prediction': prediction, 'batches': records})
    capsule = {'schema_version': SCHEMA + '_factory_checkpoint', 'plan': binding, 'model_contract': model.research_objective,
        'model_state': model.state_dict(), 'rng_state': core.training_rng(), 'named_modes': before['modes'],
        'trainable_parameter_names': names, 'optimizer_state': None, 'scheduler_state': None, 'optimizer_updates': 0,
        'normalization': plan['inputs']['normalization'], 'fit_prior': plan['inputs']['fit_prior'], 'task_contract': plan['inputs']['task_contract'],
        'authority': 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    checkpoint = core.publish_checkpoint(root / 'INITIAL.pt', capsule); counts['checkpoint_writes'] += 1
    saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=True); counts['checkpoint_readbacks'] += 1
    need(core.state_sha(saved) == core.state_sha(capsule), 'INITIAL_DISK_FULL_TREE')
    model.load_state_dict(saved['model_state'], strict=True); counts['model_restores'] += 1
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'INITIAL_STRICT_LOAD_NONMUTATION')
    factory = base.publish_json(root, 'FACTORY_REFERENCE.json', {'model_contract': model.research_objective,
        'factory_state': before, 'outside': outside, 'optimizer_parameter_names': names, 'FIT_rows': n,
        'FIT_issue_ns_sha256': base.digest(target['issue_ns']), 'FIT_source_rows_sha256': base.digest(target['source_rows']),
        'initial_score': score, 'initial_checkpoint': checkpoint, 'initial_only': True})
    need(counts == plan['limits'], 'INITIAL_ACTUAL_COUNTS')
    return {'complete': True, 'metadata_identity': plan['metadata'], 'counts': counts,
        'factory_reference': factory, 'initial_score': score, 'initial_logits': prediction, 'initial_checkpoint': checkpoint,
        'initial_prior_bit_exact': True, 'whole_state_before': before, 'whole_state_after': cuda_state(model),
        'setup_seconds': setup, 'model_fits': 0, 'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0}





def _qualification_forward(model, features):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    device = next(model.parameters()).device
    with torch.autocast(device_type=device.type, enabled=False), body.model_finite_check_scope('grouped'):
        output = model(**{k: v.to(device) for k, v in features.items()})
    z, valid = output['conditional_side_logits'], output['conditional_side_prediction_valid']
    need(z.dtype == torch.float32 and z.shape == (len(features['seq_x']), 1)
         and bool(torch.isfinite(z).all()) and valid.dtype == torch.bool and valid.shape == z.shape
         and bool(valid.all()), 'QUALIFICATION_FP32_VALID_OUTPUT')
    return output


def _qualification_gradient_witness(model):
    import torch
    groups = {}; encoder_squared = 0.
    for name, p in model.trainable_named_parameters():
        root = name.split('.')[1] if name.startswith('backbone.') else 'readout'
        g = groups.setdefault(root, {'parameters': 0, 'gradient_tensors': 0, 'nonzero_gradient_tensors': 0, 'squared_L2': 0., 'finite': True})
        g['parameters'] += 1
        if p.grad is None: continue
        gradient = p.grad.detach(); finite = bool(torch.isfinite(gradient).all())
        need(finite, 'FINITE_QUALIFICATION_GRADIENT')
        square = float(gradient.to(torch.float64).square().sum().item())
        g['gradient_tensors'] += 1; g['nonzero_gradient_tensors'] += int(bool(torch.count_nonzero(gradient)))
        g['squared_L2'] += square
        if name.startswith('backbone.'): encoder_squared += square
    return {'by_trainable_root': groups, 'encoder_data_gradient_L2': encoder_squared ** .5,
            'scope': 'current data gradients before clipping; shared roots do not isolate family/TF predictive utility'}


def _qualification_step(model, optimizer, ctx, target, take, recipe, logical_index, canonical_batch):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    packet = data.packet(ctx, take); optimizer.zero_grad(set_to_none=True)
    output = _qualification_forward(model, packet['features'])
    z = output['conditional_side_logits']; y = torch.as_tensor(target['event'][take], device=z.device)
    mask = torch.as_tensor(target['event_mask'][take], device=z.device)
    sums = model_owner().masked_bce_sums(z, y, mask)
    need(sums['known_count'] == len(take) and len(take) > 0, 'QUALIFICATION_GENUINE_KNOWN_BATCH')
    loss = sums['loss_sum'] / sums['known_count']; need(bool(torch.isfinite(loss)), 'FINITE_QUALIFICATION_LOSS')
    loss.backward(); gradients = _qualification_gradient_witness(model)
    norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), recipe['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    need(all(p.grad is None for p in model.parameters()), 'QUALIFICATION_GRAD_NONE_AFTER_STEP')
    return {'logical_index': logical_index, 'canonical_active_batch': canonical_batch, 'rows': len(take),
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'known_count': sums['known_count'], 'BCE_sum': float(sums['loss_sum'].detach().item()), 'BCE_mean': float(loss.detach().item()),
        'gradient_witness': gradients, 'preclip_total_norm': float(norm.item()), 'clip_max_norm': recipe['gradient_clip_norm']}


def _qualification_trajectory(plan, names, active, target, recipe):
    from gx1.audit import native_future_state_training_v1 as train
    batch = plan['metadata']['forward_batch_rows'][1]; batches = (len(active) + batch - 1) // batch
    order = [0, batches - 1]
    bindings = []
    for i in order:
        take = active[i * batch:min((i + 1) * batch, len(active))]
        bindings.append({'canonical_active_batch': i, 'rows': len(take),
            'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    return {'schema_version': SCHEMA + '_technical_trajectory', 'qualification_only': True,
        'optimizer_parameter_names': names, 'model_contract': plan['metadata']['model_contract'],
        'normalization': plan['inputs']['normalization'], 'fit_prior': plan['inputs']['fit_prior'],
        'task_contract': plan['inputs']['task_contract'], 'recipe': recipe,
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions', 'gpu')},
        'schedule': {'logical_batches': 2, 'batches_per_pass': batches, 'update_flags': [True, True],
                     'qualification_batch_order': order, 'qualification_batch_bindings': bindings,
                     'scope': 'two declared qualification updates; zero completed scientific TRAIN passes'},
        'source_names_sha256': train.core.state_sha(names)}


def _publish_technical_checkpoint(root, name, model, optimizer, trajectory, origin, cursor, steps, scores, runtime, process):
    import copy, torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    names = [n for n, _ in model.trainable_named_parameters()]
    before = cuda_state(model); outside = _qualification_outside(model)
    checkpoint = train.make_checkpoint(model, optimizer, trajectory=trajectory, original_plan_ref=origin,
        lane='qualification', cursor=cursor, steps=copy.deepcopy(steps), scores=copy.deepcopy(scores),
        producer_runtime=runtime, optimizer_parameter_names=names)
    # Compute and publish immediately: state_dict tensors alias live parameters.
    proof = train.checkpoint_proof(checkpoint)
    binding = core.publish_checkpoint(root / (name + '.pt'), checkpoint)
    saved = torch.load(binding['path'], map_location='cpu', weights_only=True)
    need(train.checkpoint_proof(saved) == proof and core.state_sha(saved) == core.state_sha(checkpoint), 'QUALIFICATION_CHECKPOINT_DISK_TREE')
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'QUALIFICATION_CHECKPOINT_NONMUTATION')
    receipt = base.publish_json(root, name + '_RECEIPT.json', {'plan': origin, 'checkpoint': binding,
        'proof': proof, 'cursor': cursor, 'outside': outside, 'parent_process': process, 'qualification_only': True})
    return {'checkpoint': binding, 'receipt': receipt}


def qualification_mechanics(plan, binding, root):
    import copy, torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
    relative = plan.get('model_function') == RELATIVE_MODEL_FUNCTION; h4 = plan.get('model_function') == H4_MODEL_FUNCTION
    factored = plan.get('model_function') == H4_FACTORED_MODEL_FUNCTION
    mechanics = _h4_temporal_mechanics_profile(plan)
    if factored:
        model, ctx, target, certificate, prior, active, runtime, setup = (
            _h4_temporal_mechanics_model(plan) if mechanics else _h4_factored_qualification_model(plan))
        recipe = base.read(plan['inputs']['procedure'])['recipe']
    elif h4:
        model, ctx, target, certificate, prior, active, runtime, setup = _h4_qualification_model(plan)
        recipe = base.read(plan['inputs']['procedure'])['recipe']
    elif relative:
        model, ctx, target, certificate, statistics, active, runtime, setup = _relative_qualification_model(plan)
        recipe = base.read(plan['inputs']['procedure'])['recipe']
    else:
        model, ctx, target, prior, active, recipe, runtime, setup = _qualification_model(plan)
    names = [n for n, _ in model.trainable_named_parameters()]; factory = plan['factory']
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    if mechanics: counts.update(ctx['temporal_decode_counts'])
    model.train(True); fresh = cuda_state(model); outside = _qualification_outside(model)
    need(fresh == factory['factory_state'] and outside == factory['outside']
         and names == factory['optimizer_parameter_names'], 'MECHANICS_OWN_INITIAL_FACTORY')
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **recipe['optimizer']); counts['optimizer_constructions'] += 1
    need(not optimizer.state and [id(p) for g in optimizer.param_groups for p in g['params']] == [id(p) for p in model.trainable_parameters()],
         'EXACT_POSITIVE_OPTIMIZER_MEMBERSHIP')
    trajectory = (_h4_factored_qualification_trajectory(plan, names, active, target, recipe) if factored else _h4_qualification_trajectory(plan, names, active, target, recipe) if h4 else _relative_qualification_trajectory(plan, names, active, target, recipe) if relative
                  else _qualification_trajectory(plan, names, active, target, recipe))
    parent_refs = {k: plan['inputs'][v] for k, v in plan['qualification_parent'].items()}
    parent_plan = base.read(parent_refs['plan'])
    origin = binding if plan['role'] == 'warm' else parent_refs['plan']
    steps = []; scores = {'INITIAL': plan['inputs']['initial_score']}; start = 0; restored = None
    if relative or h4 or factored:
        if plan['role'] == 'warm':
            witness = _h4_factored_gradient_witness(model, target) if factored else _h4_unknown_gradient_witness(model, target) if h4 else _relative_unknown_gradient_witness(model, target)
            counts['loss_only_autograd_grad_calls'] += witness['loss_only_autograd_grad_calls']
            counts['loss_only_probe_rows'] += witness['loss_only_probe_rows']
            scores['UNKNOWN_DIRECT_LOSS_GRADIENT'] = base.publish_json(root, 'UNKNOWN_DIRECT_GRADIENT.json', witness)
        else:
            scores['UNKNOWN_DIRECT_LOSS_GRADIENT'] = plan['inputs']['unknown_gradient_witness']
    if plan['role'] == 'cold':
        receipt = base.read(plan['inputs']['restore_receipt'])
        core.require_checkpoint_parent_stopped(receipt['parent_process'])
        need(base.ref(plan['inputs']['restore_checkpoint']['path']) == plan['inputs']['restore_checkpoint']
             and receipt['checkpoint'] == plan['inputs']['restore_checkpoint'] and receipt['plan'] == origin, 'OWN_CURSOR001_BEFORE_COPY')
        checkpoint = torch.load(plan['inputs']['restore_checkpoint']['path'], map_location='cpu', weights_only=True); counts['checkpoint_loads'] += 1
        need(checkpoint['scores'] == scores and checkpoint['producer']['original_plan'] == origin
             and train.checkpoint_proof(checkpoint) == receipt['proof'], 'CURSOR001_FULL10_AUTHENTIC')
        train.strict_restore(model, optimizer, checkpoint, trajectory=trajectory, original_plan_ref=origin, expected_cursor=1,
            current_runtime=plan['metadata']['runtime'], expected_state_proof=receipt['proof'], optimizer_parameter_names=names)
        counts['model_restores'] += 1
        steps = copy.deepcopy(checkpoint['steps']); start = 1
        restored = train.checkpoint_proof(train.make_checkpoint(model, optimizer, trajectory=trajectory, original_plan_ref=origin,
            lane='qualification', cursor=1, steps=copy.deepcopy(steps), scores=scores,
            producer_runtime=runtime, optimizer_parameter_names=names))
        need(restored == receipt['proof'], 'CURSOR001_FULL10_AFTER_COPY')
        cold.require_outside(outside, _qualification_outside(model))
    process = core.checkpoint_process_identity(); checkpoints = {}; records = []; batch = plan['metadata']['forward_batch_rows'][1]
    for j in range(start, 2):
        original_batch = plan['qualification_batch_order'][j]
        take = active[original_batch * batch:min((original_batch + 1) * batch, len(active))]
        began = time.monotonic()
        step = (_h4_factored_qualification_step(model, optimizer, ctx, target, take, recipe, j, original_batch) if factored else _h4_qualification_step(model, optimizer, ctx, target, take, recipe, j, original_batch) if h4 else _relative_qualification_step(model, optimizer, ctx, target, take, recipe, j, original_batch) if relative
                else _qualification_step(model, optimizer, ctx, target, take, recipe, j, original_batch))
        counts['NN_forwards'] += 1; counts['provider_packet_gathers'] += 1; counts['forward_rows'] += len(take)
        counts['backward_calls'] += 1; counts['optimizer_updates'] += 1
        records.append({'logical_index': j, 'seconds': time.monotonic() - began})
        need({k: step[k] for k in ('canonical_active_batch', 'rows', 'issue_ns_sha256', 'source_rows_sha256')}
             == trajectory['schedule']['qualification_batch_bindings'][j], 'ACTUAL_QUALIFICATION_BATCH')
        if j == 1: need(step['gradient_witness']['encoder_data_gradient_L2'] > 0, 'ACTUAL_POST_HEAD_ENCODER_GRADIENT')
        steps.append(step); cold.require_outside(outside, _qualification_outside(model))
        name = 'CURSOR001' if j == 0 else 'REFERENCE_CURSOR002' if plan['role'] == 'warm' else 'REPLAYED_CURSOR002'
        checkpoints[name] = _publish_technical_checkpoint(root, name, model, optimizer, trajectory, origin, j + 1, steps, scores, runtime, process)
        counts['checkpoint_writes'] += 1; counts['checkpoint_readbacks'] += 1
    replay = None
    if plan['role'] == 'cold':
        reference = base.read(plan['inputs']['reference_receipt'])
        actual = base.read(checkpoints['REPLAYED_CURSOR002']['receipt'])
        need(reference['plan'] == origin and actual['proof'] == reference['proof']
             and actual['outside'] == reference['outside'], 'GENUINE_NEW_PROCESS_NEXT_STEP_BITEXACT')
        replay = {'reference_receipt': plan['inputs']['reference_receipt'], 'full10_bitexact': True, 'outside_bitexact': True,
                  'fresh_process': process != base.read(plan['inputs']['restore_receipt'])['parent_process']}
        need(replay['fresh_process'], 'GENUINE_DISTINCT_COLD_PROCESS')
    need(counts == plan['limits'], 'MECHANICS_ACTUAL_COUNTS')
    return {'complete': True, 'metadata_identity': plan['metadata'], 'counts': counts,
        'factory_reference': plan['inputs']['factory_reference'], 'initial_score': plan['inputs']['initial_score'],
        'checkpoints': checkpoints, 'trajectory': trajectory, 'steps': steps, 'timing': records, 'setup_seconds': setup,
        'restored_full10_proof': restored, 'cold_replay': replay, 'qualification_only': True,
        'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0, 'scientific_initialization_authority': False,
        **({'model_function': H4_FACTORED_MODEL_FUNCTION if factored else H4_MODEL_FUNCTION if h4 else RELATIVE_MODEL_FUNCTION, 'unknown_gradient_witness': scores['UNKNOWN_DIRECT_LOSS_GRADIENT']} if relative or h4 or factored else {})}


def qualification_payload_guard(plan):
    names = ['INITIAL_LOGITS.npz', 'INITIAL.pt'] if plan['role'] == 'initial' else (
        ['CURSOR001.pt', 'REFERENCE_CURSOR002.pt'] if plan['role'] == 'warm' else ['REPLAYED_CURSOR002.pt'])
    inputs = dict(plan['inputs']); keys = list(PAYLOAD_KEYS)
    if plan['role'] == 'cold': keys.append('restore_checkpoint')
    for i, name in enumerate(names):
        key = 'owned_output_' + str(i); inputs[key] = {'path': str(Path(plan['output_root']) / name)}; keys.append(key)
    state = ancestry.payload_guard({'inputs': inputs, 'payloads': {k: {'input_key': k} for k in keys}})
    state.update(model_payloads_authorized=True, unbound_model_payloads_authorized=False,
        checkpoint_scope='only declared own output capsules and exact CURSOR001 parent for COLD')
    return state


def run_qualification(path, sha256, *, role, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_full_direction_cuda_qualification_execution
    proof = require_full_direction_cuda_qualification_execution(plan_sha256=sha256, role=role)
    bound = proof['bound_metadata']; execution = {k: v for k, v in proof.items() if k != 'bound_metadata'}
    plan, binding, pref, guard = (bound[k] for k in ('plan_value', 'plan', 'policy', 'payload_guard'))
    need(binding == {'path': str(path), 'sha256': sha256} and plan['role'] == role and bound['preflight'] is preflight, 'QUALIFICATION_CALL_BINDING')
    if preflight:
        return {'status': 'PREFLIGHT_QUALIFICATION_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL', 'plan': binding, 'execution': execution}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': pref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame): raise TimeoutError('FULL_DIRECTION_QUALIFICATION_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); began = time.monotonic()
    try:
        import torch
        from gx1.audit import native_future_state_step_observer_cold_recovery_v1 as recovery
        if role == 'initial':
            def forbidden(*args, **kwargs): raise RuntimeError('INITIAL_OPTIMIZER_OR_BACKWARD_FORBIDDEN')
            with patch.object(torch.optim.Optimizer, '__init__', forbidden), patch.object(torch.Tensor, 'backward', forbidden), \
                 patch.object(torch.autograd, 'grad', forbidden), patch.object(torch.autograd, 'backward', forbidden):
                result = (h4_factored_qualification_initial(plan, binding, root) if plan.get('model_function') == H4_FACTORED_MODEL_FUNCTION
                          else h4_qualification_initial(plan, binding, root) if plan.get('model_function') == H4_MODEL_FUNCTION
                          else relative_qualification_initial(plan, binding, root) if plan.get('model_function') == RELATIVE_MODEL_FUNCTION else qualification_initial(plan, binding, root))
        else:
            result = qualification_mechanics(plan, binding, root)
        torch.cuda.synchronize()
        peak = {'CUDA_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                'CUDA_peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                'peak_RSS_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
        need(peak['CUDA_peak_reserved_bytes'] <= plan['execution']['cuda_peak_reserved_bytes_max'], 'QUALIFICATION_VRAM_BOUND')
        boots = recovery.observe_boots(); expected = {k: plan['metadata']['runtime'][k] for k in ('physical_windows_boot_id', 'wsl_boot_id')}
        need(recovery.boot_matches(expected, boots), 'QUALIFICATION_BOOT_BOOKENDS')
        need(base.ref(base.POLICY) == pref and all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()), 'QUALIFICATION_SOURCE_POLICY_BOOKENDS')
        need(all(payload_stat(plan['inputs'][k]) == v for k, v in plan['payload_stat'].items()) and guard['denied_attempts'] == 0, 'QUALIFICATION_PAYLOAD_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'), 'QUALIFICATION_JSON_BOOKENDS')
        rb = base.publish_json(root, 'RESULT.json', {**result, **peak, 'plan': binding, 'claim': claim, 'execution': execution,
            'elapsed_seconds': time.monotonic() - began, 'boot_bookends': boots, 'payload_guard': guard,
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


def _dispatch_qualification_main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--plan-json', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight', action='store_true'); a = p.parse_args()
    document = base.read({'path': str(a.plan_json), 'sha256': a.plan_sha256})
    if document.get('kind') == 'cuda_qualification':
        print(json.dumps(run_qualification(a.plan_json, a.plan_sha256, role=document['role'], preflight=a.preflight), allow_nan=False))
    else:
        _dispatch_main()



# One fixed scientific study. Earlier probes and qualification functions stay
# byte-identical; technical checkpoints provide evidence, never initial weights.
SCI_QUANTILES = [0., .5, .9, .95, .99, 1.]
SCI_CONTROLS = ancestry.MODEL_NAMES
SCI_PARENTS = ('initial', 'warm', 'cold', 'events', 'episodes', *SCI_CONTROLS)
SCI_PAYLOADS = (*PAYLOAD_KEYS, 'state_score_arrays', 'conditional_score_arrays', 'events_arrays', 'episode_arrays',
    *('control_' + name for name in SCI_CONTROLS))
SCI_OUTPUTS = ('FIT_PASS001.npz', 'FIT_PASS002.npz', 'SCORE_PREDICTIONS.npz', 'CURSOR256.pt', 'FINAL270.pt')


def scientific_execution():
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_scientific_execution
    return full_direction_cuda_scientific_execution()


def scientific_parent_refs(acceptance):
    accepted = base.read(acceptance); policy = json.loads(base.POLICY.read_text()); result = {}
    for role in ('initial', 'warm', 'cold'):
        node = accepted['jobs'][role]
        result[role] = {k: node[k] for k in ('plan', 'claim', 'result', 'terminal')}
        result[role].update({label + '_' + key: node[label + '_backup'][key]
            for label in ('SOURCE', 'FINAL') for key in ('receipt', 'manifest')})
    prior = base.read(policy['direction_path_readout_20261203_002']['plan'])
    for role in ('events', 'episodes', *SCI_CONTROLS):
        result[role] = {k: prior['inputs'][v] for k, v in prior['parents'][role].items()}
        gate = policy[base.read(result[role]['plan'])['stage']]
        result[role].update({'SOURCE_' + k: v for k, v in gate['SOURCE_backup'].items()})
    return result


def _scientific_parent_proof(parents):
    import hashlib, subprocess
    need(set(parents) == set(SCI_PARENTS), 'SCI_PARENT_ROLES')
    inputs, documents, direct = {}, {}, {}
    for role, refs in parents.items():
        need(set(refs) == {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}, 'SCI_PARENT_KEYS')
        keys = {k: 'sci_' + role + '_' + k for k in refs}
        inputs.update({keys[k]: v for k, v in refs.items()})
        documents.update({keys[k]: base.read(v) for k, v in refs.items()})
        direct[role] = {k: keys[k] for k in ancestry.PARENT_KEYS}
    policy = json.loads(base.POLICY.read_text())
    ancestry.validate_parents({'inputs': inputs, 'parents': direct}, policy, documents)
    pairs = set(); values = {}
    for role, refs in parents.items():
        docs = {k: documents['sci_' + role + '_' + k] for k in refs}; p = docs['plan']; values[role] = docs
        g = policy[p['stage']]; receipt, manifest = docs['SOURCE_receipt'], docs['SOURCE_manifest']
        need(g.get('SOURCE_backup_verified') is True
            and g['SOURCE_backup'] == {k: refs['SOURCE_' + k] for k in ('receipt', 'manifest')}
            and receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == refs['plan']
            and receipt['manifest_sha256'] == refs['SOURCE_manifest']['sha256']
            and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
            and receipt['members_verified'] == len(manifest['files']), 'SCI_ORIGINAL_SOURCE_PHYSICAL:' + role)
        own = {(v['path'], v['sha256']) for v in manifest['files']}
        need((refs['plan']['path'], refs['plan']['sha256']) in own, 'SCI_ORIGINAL_SOURCE_PLAN')
        pairs |= own | {(v['path'], v['sha256']) for v in docs['FINAL_manifest']['files']}
        if role in ('initial', 'warm', 'cold'):
            result = docs['result']
            need(p['kind'] == 'cuda_qualification' and p['role'] == role and result.get('complete') is True
                and result['counts'] == p['limits'] and all(result.get(k) is True
                    for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')), 'SCI_CLOSED_QUALIFICATION:' + role)
    cold = values['cold']; replay = cold['result']['cold_replay']
    need(all(replay.get(k) is True for k in ('fresh_process', 'full10_bitexact', 'outside_bitexact'))
        and cold['plan']['inputs'][cold['plan']['qualification_parent']['plan']] == parents['warm']['plan']
        and values['warm']['plan']['inputs'][values['warm']['plan']['qualification_parent']['plan']] == parents['initial']['plan'],
        'SCI_OWN_COLD_CHAIN')
    p = cold['plan']; raw = subprocess.check_output(['git', 'show', p['source_commit'] + ':' + SELF_PATH], cwd=base.REPO)
    need(hashlib.sha256(raw).hexdigest() == p['source_owners'][SELF_PATH], 'SCI_QUALIFICATION_SOURCE_SHA')
    footer = "\nif __name__ == '__main__':\n    _dispatch_qualification_main()"
    text = raw.decode(); need(text.count(footer) == 1, 'SCI_QUALIFICATION_FOOTER')
    prefix = text[:text.index(footer)]
    need((base.REPO / SELF_PATH).read_text().startswith(prefix), 'SCI_PRIOR_FUNCTION_BYTES')
    return inputs, values, pairs, hashlib.sha256(prefix.encode()).hexdigest()


def build_scientific_plan(*, name, source_owners, runtime, parents, acceptance):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_SCI_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'SCI_NAME')
    core.future_cuda_require_runtime(runtime)
    need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'SCI_RUNTIME_SOURCE')
    with metadata_only():
        accepted = base.read(acceptance); policy = json.loads(base.POLICY.read_text())
        need(policy['current_work'][WORK_KEY]['next_candidate']['qualification_acceptance'] == acceptance
            and accepted['status'] == 'TECHNICAL_INITIAL_GRADIENT_AND_GENUINE_FULL10_COLD_PASS_NO_SCI_FIT'
            and accepted['scientific_fit_executed'] is False, 'SCI_PINNED_ACCEPTANCE')
        extra, old, pairs, prefix_sha = _scientific_parent_proof(parents)
        for role in ('initial', 'warm', 'cold'):
            node = accepted['jobs'][role]
            wanted = {k: node[k] for k in ('plan', 'claim', 'result', 'terminal')}
            wanted.update({label + '_' + k: node[label + '_backup'][k]
                for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
            need(parents[role] == wanted, 'SCI_ACCEPTED_EXACT_JOB:' + role)
        args = planning_inputs(); facts = metadata(args['inputs'], args['parents'], args['architecture'])
        # metadata() has authenticated these original SOURCE/FINAL manifests.
        for role in ('features', 'targets'):
            for label in ('SOURCE', 'FINAL'):
                manifest = base.read(args['inputs'][role + '_' + label + '_manifest'])
                pairs.update((v['path'], v['sha256']) for v in manifest['files'])
        need(facts['model_contract']['contract_sha256'] == accepted['model_contract_sha256']
            and all(all(old[role]['plan']['inputs'].get(k) == v for k, v in args['inputs'].items())
                and old[role]['plan']['metadata']['model_contract'] == facts['model_contract']
                for role in ('initial', 'warm', 'cold')), 'SCI_UNCHANGED_FUNCTION_INPUTS')
        inputs = {**args['inputs'], **extra, 'qualification_acceptance': acceptance}
        initial = old['initial']['result']; target = base.read(inputs['targets_result']); fold = base.read(inputs['fold_manifest'])
        refs = {'factory_reference': initial['factory_reference'], 'initial_score': initial['initial_score'],
            'state_score_arrays': fold['score']['arrays'], 'state_score_certificate': fold['score']['certificate'],
            'conditional_score_arrays': target['outputs']['score']['arrays'],
            'conditional_score_certificate': target['outputs']['score']['certificate'], 'model_schema': target['model_schema']}
        ep = old['episodes']['result']
        # Original event/result owners declare the same exact refs used by readout002.
        readout_ref = policy['direction_path_readout_20261203_002']['plan']
        prior_readout = base.read(readout_ref); inputs['fixed_control_readout_plan'] = readout_ref
        for control_name in SCI_CONTROLS:
            need(parents[control_name]['result'] == prior_readout['inputs'][prior_readout['model_results'][control_name]], 'SCI_FIXED_CONTROL_RESULT')
            result = old[control_name]['result']; spec = prior_readout['payloads']['prediction_' + control_name]
            packet_ref = prior_readout['inputs'][spec['input_key']]
            need(ancestry.at(result, spec['arrays_path']) == packet_ref
                and (packet_ref['path'], packet_ref['sha256']) in pairs, 'SCI_FIXED_CONTROL_PACKET')
            headers = ancestry.at(result, spec['headers_path'])
            meta = result['SCORE_predictions']['metadata'] if control_name == 'lightgbm_side' else result['SCORE_predictions']
            prior_ref = meta['FIT_CLASS_PRIOR'] if control_name == 'lightgbm_side' else meta['fit_class_prior']
            need(meta['task_contract'] == inputs['task_contract'] and meta['model_schema'] == refs['model_schema']
                and prior_ref == inputs['fit_prior'], 'SCI_FIXED_CONTROL_TASK_PRIOR')
            need(headers['conditional_side_logits']['shape'] == [70881, 1]
                and headers['conditional_side_prediction_valid']['shape'] == [70881, 1]
                and headers['issue_ns']['sha256'] == fold['score']['issue_ns_sha256']
                and headers['source_rows']['sha256'] == fold['score']['source_rows_sha256'], 'SCI_FIXED_CONTROL_AXIS')
            refs['control_' + control_name] = packet_ref
        refs.update({key: prior_readout['inputs'][prior_readout['payloads'][role]['input_key']]
            for key, role in (('events_arrays', 'events'), ('episode_arrays', 'episode_context'))})
        refs['event_certificate'] = prior_readout['inputs'][prior_readout['documents']['event_certificate']]
        refs['episode_result'] = parents['episodes']['result']
        for key, value in refs.items():
            # Existing native state SCORE files predate these FINALs, and are
            # authenticated descendants of the exact original F1 manifest.
            if key not in ('state_score_arrays', 'state_score_certificate'):
                need((value['path'], value['sha256']) in pairs, 'SCI_DECLARED_MEMBER:' + key)
            inputs[key] = value
        cert = base.read(inputs['conditional_score_certificate']); state_cert = base.read(inputs['state_score_certificate'])
        event = base.read(inputs['event_certificate']); factory = base.read(inputs['factory_reference'])
        need(factory == base.read(accepted['INITIAL']['factory_reference'])
            and inputs['initial_score'] == accepted['INITIAL']['initial_score']
            and factory['model_contract'] == facts['model_contract'] and factory['FIT_rows'] == facts['FIT_rows']
            and factory['FIT_issue_ns_sha256'] == facts['FIT_issue_ns_sha256'], 'SCI_FACTORY')
        need(cert['fold_id'] == 'F1'
            and cert['population_role'] == 'SCORE' and cert['arrays'] == inputs['conditional_score_arrays']
            and cert['rows'] == fold['score']['rows'] == 70881
            and cert['issue_ns_sha256'] == fold['score']['issue_ns_sha256']
            and cert['source_rows_sha256'] == fold['score']['source_rows_sha256']
            and cert['normalization'] == inputs['normalization'] and cert['source_snapshot'] == inputs['source_snapshot']
            and cert['task_contract'] == inputs['task_contract'] and cert['fit_class_prior'] == inputs['fit_prior']
            and cert['model_schema'] == inputs['model_schema'] and cert['upper_ns'] == fold['score']['upper_ns']
            and state_cert['arrays'] == inputs['state_score_arrays'] and state_cert['population_role'] == 'SCORE'
            and cert['source_event_arrays'] == inputs['events_arrays'] == event['arrays']
            and event['fold_id'] == 'F1' and event['population_role'] == 'SCORE'
            and event['rows'] == cert['rows'] and event['upper_ns'] == cert['upper_ns']
            and event['levels'] == cert['levels'] == base.read(inputs['task_contract'])['source_FIT_levels']
            and event['source_dataset'] == cert['source_dataset'], 'SCI_SCORE_METADATA')
        need(ep['context']['episode_identity']['fold_id'] == 'F1'
            and ep['context']['episode_identity']['population_role'] == 'SCORE'
            and ep['context']['episode_identity']['read_end_exclusive_ns'] == cert['upper_ns']
            and ep['private_arrays']['EPISODE_CONTEXT']['arrays'] == inputs['episode_arrays'], 'SCI_EPISODE_METADATA')
        procedure = base.read(inputs['procedure']); recipe = procedure['recipe']
        need((facts['FIT_rows'], facts['known_SIDE_rows'], recipe['train_batch_rows'], recipe['passes'],
              recipe['checkpoint_every_optimizer_updates'], recipe['scheduler']) == (70579, 12927, 96, 2, 256, None), 'SCI_FIXED_RECIPE')
    limits = {'model_constructions': 1, 'NN_forwards': 2481, 'provider_packet_gathers': 2481, 'forward_rows': 237893,
        'optimizer_constructions': 1, 'optimizer_updates': 270, 'backward_calls': 270, 'normalization_fits': 0,
        'raw_feature_materializations': 0, 'SCORE_rows': 70881, 'TEST_rows': 0,
        'checkpoint_writes': 2, 'checkpoint_readbacks': 2, 'checkpoint_loads': 0, 'model_restores': 0,
        'frozen_prediction_packet_loads': 5, 'model_fits': 1}
    budget = {'acceptance': acceptance, 'formula': 'INITIALsetup + 268*WARM96 + 2*max(WARMtail,COLDtail) + (2+739/736)*INITIALtotal',
        'measured_extrapolation_seconds': accepted['INITIAL']['setup_seconds'] + 268 * accepted['WARM']['timing'][0]['seconds']
            + 2 * max(accepted['WARM']['timing'][1]['seconds'], accepted['COLD']['timing'][0]['seconds'])
            + (2 + 739 / 736) * accepted['INITIAL']['elapsed_seconds'],
        'scope': 'conservative measured arithmetic, not a runtime guarantee; additional report/checkpoint/IO overhead is bounded by exact deadline'}
    return {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_scientific', 'name': name, 'stage': name.lower(),
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners, 'inputs': inputs,
        'parents': args['parents'], 'scientific_parents': {role: {k: 'sci_' + role + '_' + k for k in refs} for role, refs in parents.items()},
        'qualification_source_prefix_sha256': prefix_sha, 'architecture': args['architecture'], 'seed': args['seed'],
        'metadata': {**facts, 'runtime': runtime, 'SCORE_rows': cert['rows'], 'SCORE_issue_ns_sha256': cert['issue_ns_sha256'],
            'SCORE_source_rows_sha256': cert['source_rows_sha256']}, 'factory': factory,
        'payload_stat': {k: payload_stat(inputs[k]) for k in SCI_PAYLOADS}, 'recipe': recipe,
        'schedule': {'passes': 2, 'batch_rows': 96, 'batches_per_pass': 135, 'logical_batches': 270,
            'update_flags': [True] * 270, 'shuffle': False, 'drop_last': False, 'tail_rows': 63,
            'FIT_evaluation_after_updates': [135, 270], 'FIT_evaluation_rows': 70579, 'readout_batch_rows': 96,
            'SCORE_evaluation_after_updates': [270], 'checkpoint_after_updates': [256, 270]},
        'path_summary_quantiles': SCI_QUANTILES, 'contact_at_update': 2, 'budget_basis': budget,
        'execution': scientific_execution(), 'max_invocations': 1, 'limits': limits, 'training_authorized': True,
        'main_fit_authorized': False, 'full_epoch_authorized': False, 'model_or_threshold_selection_authorized': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def validate_scientific_gate(policy, plan, binding, *, admitted):
    need(all(policy.get(k) is (admitted if k in ('training_enabled', 'native_training_enabled') else False)
        for k in base.CLOSED_FLAGS), 'SCI_EXACT_GLOBAL_FLAGS')
    g = policy.get(plan['stage'], {})
    need(g.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
        and g.get('plan') == binding and g.get('execution_authorized') is admitted and g.get('training_authorized') is admitted
        and g.get('scientific_fit_authorized') is admitted and g.get('relaunch_authorized') is False
        and g.get('TEST_authorized') is False, 'SCI_EXACT_GATE')
    need(all(type(g.get(k)) is int and g[k] == v for k, v in {'max_invocations': 1, 'claimed_invocations': 0,
        'completed_invocations': 0, 'remaining_invocations': int(admitted)}.items()), 'SCI_ONE_USE_COUNTERS')
    q = base.read(g['source_qualification'])
    need(q['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS' and q['source_owner_scopes'][SCHEMA] == plan['source_owners'], 'SCI_SOURCE_SCOPE')
    if admitted:
        w = policy['current_work'][WORK_KEY]
        need(w['active_plan'] == binding and w['active_stage'] == plan['stage'] and g.get('SOURCE_backup_verified') is True, 'SCI_ACTIVE_SOURCE')
        src = g['SOURCE_backup']; receipt, manifest = (base.read(src[k]) for k in ('receipt', 'manifest'))
        need(receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == binding
            and receipt['manifest_sha256'] == src['manifest']['sha256']
            and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
            and receipt['members_verified'] == len(manifest['files']), 'SCI_SOURCE_PHYSICAL')
        pairs = {(v['path'], v['sha256']) for v in manifest['files']}
        required = [binding, g['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path': str(base.REPO / k), 'sha256': v} for k, v in plan['source_owners'].items()]
        need(all((v['path'], v['sha256']) in pairs for v in required), 'SCI_SOURCE_MEMBERS')


def scientific_payload_guard(plan):
    inputs = dict(plan['inputs']); keys = list(SCI_PAYLOADS)
    for i, name in enumerate(SCI_OUTPUTS):
        key = 'sci_owned_' + str(i); inputs[key] = {'path': str(Path(plan['output_root']) / name)}; keys.append(key)
    state = ancestry.payload_guard({'inputs': inputs, 'payloads': {k: {'input_key': k} for k in keys}})
    state.update(model_payloads_authorized=True, unbound_model_payloads_authorized=False,
        checkpoint_scope='only own SCI cursor256/final270; no technical or external weights')
    return state


def inspect_scientific(path, sha256, *, admitted):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'SCI_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; p = base.read(binding); root = Path(p['output_root'])
    if not _h4_temporal_scientific_profile(p):
        _h4_temporal_initial_profile(p)
    if p.get('model_function') in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION):
        return inspect_relative_scientific(path, sha256, admitted=admitted, model_function=p['model_function'])
    if p.get('model_function') == RELATIVE_MODEL_FUNCTION:
        return inspect_relative_scientific(path, sha256, admitted=admitted)
    need(p['schema_version'] == SCHEMA + '_plan' and p['kind'] == 'cuda_scientific'
        and p['source_commit'] == base.git('rev-parse', 'HEAD')
        and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_future_state_training_v1.py',
            'gx1/audit/native_ta_feature_evidence_v1.py', 'gx1/contracts/gx1_capped_execution_v1.py',
            'scripts/gx1_capped_run.sh', 'scripts/gx1_guarded_trainer_exec.sh'} <= set(p['source_owners']), 'SCI_SOURCE_KIND')
    need(root.is_absolute() and root.resolve() == root and root.name == p['name']
        and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') and not root.exists(), 'SCI_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
        and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'SCI_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); validate_scientific_gate(base.read(pref), p, binding, admitted=admitted)
    guard = scientific_payload_guard(p)
    pm = p['scientific_parents']
    need(set(pm) == set(SCI_PARENTS) and all(set(v) == {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}
        and all(v[k] == 'sci_' + role + '_' + k for k in v) for role, v in pm.items()), 'SCI_PARENT_PROJECTION')
    rebuilt = build_scientific_plan(name=p['name'], source_owners=p['source_owners'], runtime=p['metadata']['runtime'],
        parents={role: {k: p['inputs'][v] for k, v in refs.items()} for role, refs in pm.items()}, acceptance=p['inputs']['qualification_acceptance'])
    need(p == rebuilt and not torch.cuda.is_initialized(), 'SCI_CANONICAL_METADATA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(p['metadata']['runtime'], live)
    return {'plan': binding, 'plan_value': p, 'policy': pref, 'output_root': str(root), 'live_runtime': live,
        'preflight': not admitted, 'payload_guard': guard}


def scientific_score_context(plan, fit_ctx):
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='score', shared_provider=fit_ctx['provider'])
    cert = base.read(plan['inputs']['conditional_score_certificate'])
    target = decode_npz(plan['inputs']['conditional_score_arrays'], cert['array_headers'])
    need(ctx['population_role'] == 'SCORE' and ctx['rows'] == plan['metadata']['SCORE_rows']
        and ctx['feature_archive_decodes'] == 0 and ctx['provider'] is fit_ctx['provider']
        and ctx['normalization'] == fit_ctx['normalization'] and ctx['input_binding'] == fit_ctx['input_binding']
        and np.array_equal(target['issue_ns'], ctx['truth']['issue_ns'])
        and np.array_equal(target['source_rows'], ctx['source_rows'])
        and base.digest(target['issue_ns']) == plan['metadata']['SCORE_issue_ns_sha256']
        and base.digest(target['source_rows']) == plan['metadata']['SCORE_source_rows_sha256'], 'SCI_ACTUAL_SCORE_CONTEXT')
    return ctx, target


@contextmanager
def scientific_contact(model, layout):
    import torch
    records, last, handles = {}, {}, []
    def capture(key, value):
        need(key not in records and isinstance(value, torch.Tensor) and value.requires_grad
            and bool(torch.isfinite(value).all()), 'SCI_GENUINE_ROUTE:' + key)
        record = {'forward_calls': 1, 'activation_shape': list(value.shape), 'autograd_connected': False,
            'nonzero_gradient_cells': 0, 'gradient_L2': 0.}; records[key] = record
        def gradient(g):
            need(bool(torch.isfinite(g).all()), 'SCI_ROUTE_GRADIENT_FINITE')
            record.update(autograd_connected=True, nonzero_gradient_cells=int(torch.count_nonzero(g)),
                gradient_L2=float(torch.linalg.vector_norm(g.detach().to(torch.float64))))
        handles.append(value.register_hook(gradient))
    try:
        for family in layout['families']:
            handles.append(model.backbone.specialist_proj[family].register_forward_hook(
                lambda m, a, out, f=family: capture('local.' + f, out)))
            for tf in layout['timeframes']:
                def gate(m, a, out, f=family, t=tf):
                    last[f] = t; capture('gate.' + t + '.' + f, out)
                handles.append(model.backbone.mtf_feature_context_gate[tf.lower() + '__' + family].register_forward_hook(gate))
            def projection(m, a, out, f=family):
                need(f in last, 'SCI_PROJECTION_WITHOUT_GATE'); capture('family_tf.' + last.pop(f) + '.' + f, out)
            handles.append(model.backbone.mtf_family_proj[family].register_forward_hook(projection))
        yield records
        expected = {'local.' + f for f in layout['families']} | {p + '.' + t + '.' + f
            for p in ('gate', 'family_tf') for t in layout['timeframes'] for f in layout['families']}
        need(set(records) == expected and not last and all(v['autograd_connected'] for v in records.values()), 'SCI_ALL_GENUINE_ROUTES_CONNECTED')
    finally:
        for handle in handles: handle.remove()


def scientific_readout(model, ctx, target, prior, plan, root, name, counts, *, score=False):
    import torch
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import binary_summary
    before, outside = cuda_state(model), _qualification_outside(model); n = ctx['rows']; batch = plan['schedule']['readout_batch_rows']
    logits, valid = np.empty((n, 1), np.float32), np.empty((n, 1), bool); rows = 0; began = time.monotonic()
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); packet = data.packet(ctx, take)
                counts['provider_packet_gathers'] += 1; output = _qualification_forward(model, packet['features'])
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take); rows += len(take)
                if score: counts['SCORE_rows'] += len(take)
                logits[take] = output['conditional_side_logits'].cpu().numpy()
                valid[take] = output['conditional_side_prediction_valid'].cpu().numpy()
    finally:
        for key, module in model.named_modules(): module.training = before['modes'][key]
    need(rows == n and valid.all() and cuda_state(model) == before and _qualification_outside(model) == outside, 'SCI_READOUT_NONMUTATION')
    prediction = _publish_qualification_npz(root, name + '.npz', {'conditional_side_logits': logits,
        'conditional_side_prediction_valid': valid, 'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']})
    prediction.update(task_contract=plan['inputs']['task_contract'], model_schema=plan['inputs']['model_schema'],
        fit_class_prior=plan['inputs']['fit_prior'], population_role='SCORE' if score else 'FIT', rows=n)
    known = target['event_mask'][:, 0]
    metrics = binary_summary(logits[known, 0].astype(np.float64), target['event'][known, 0], train_positive_prior=prior['positive_probability'])
    report = {'rows': n, 'known_SIDE_rows': int(known.sum()), 'unknown_SIDE_rows': int((~known).sum()), 'metrics': metrics,
        'prediction': prediction, 'model_state': before['state'], 'full_state_before': before, 'full_state_after': cuda_state(model),
        'issue_ns_sha256': base.digest(target['issue_ns']), 'source_rows_sha256': base.digest(target['source_rows']),
        'elapsed_seconds': time.monotonic() - began, 'state_RNG_modes_buffers_preserved': True}
    receipt = base.publish_json(root, name + '_SCORE.json', report)
    return prediction, report, receipt, {'conditional_side_logits': logits, 'conditional_side_prediction_valid': valid,
        'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']}


def scientific_checkpoint(root, name, model, optimizer, trajectory, binding, cursor, steps, scores, runtime):
    import copy, torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    before, outside = cuda_state(model), _qualification_outside(model); names = trajectory['optimizer_parameter_names']
    cp = train.make_checkpoint(model, optimizer, trajectory=trajectory, original_plan_ref=binding, lane='scientific', cursor=cursor,
        steps=copy.deepcopy(steps), scores=copy.deepcopy(scores), producer_runtime=runtime, optimizer_parameter_names=names)
    proof = train.checkpoint_proof(cp); saved_ref = core.publish_checkpoint(root / (name + '.pt'), cp)
    saved = torch.load(saved_ref['path'], map_location='cpu', weights_only=True)
    need(train.checkpoint_proof(saved) == proof and core.state_sha(saved) == core.state_sha(cp)
        and cuda_state(model) == before and _qualification_outside(model) == outside, 'SCI_CHECKPOINT_DISK_STATE')
    receipt = base.publish_json(root, name + '_RECEIPT.json', {'plan': binding, 'checkpoint': saved_ref,
        'cursor': cursor, 'proof': proof, 'outside': outside, 'scientific_only': True, 'qualification_weights_used': False})
    return {'checkpoint': saved_ref, 'receipt': receipt}


def scientific_diagnostics(plan, target, prediction, metadata, fit_scores, counts):
    from gx1.audit.native_ta_feature_evidence_v1 import review_conditional_direction_outputs
    event_cert = base.read(plan['inputs']['event_certificate']); episode = base.read(plan['inputs']['episode_result'])
    events = decode_npz(plan['inputs']['events_arrays'], event_cert['array_headers'])
    legs = decode_npz(plan['inputs']['episode_arrays'], episode['private_arrays']['EPISODE_CONTEXT']['array_headers'])
    ctx = episode['context']; packet = {'contract': ctx['episode_contract'], 'identity': ctx['episode_identity'],
        'legs': legs['legs'], 'legs_sha256': ctx['legs_sha256']}
    predictions = {'native_full_direction': prediction}; metas = {'native_full_direction': metadata}
    fit = {'native_full_direction': fit_scores}; fixed = base.read(plan['inputs']['fixed_control_readout_plan'])
    for name in SCI_CONTROLS:
        result = base.read(plan['inputs']['sci_' + name + '_result'])
        spec = fixed['payloads']['prediction_' + name]
        predictions[name] = decode_npz(plan['inputs']['control_' + name], ancestry.at(result, spec['headers_path']))
        counts['frozen_prediction_packet_loads'] += 1; metas[name] = result['SCORE_predictions']
        fit[name] = {'curves': result['curves']} if 'curves' in result else {'whole_FIT_metrics': result['whole_FIT_metrics']}
    return review_conditional_direction_outputs(targets=target, target_certificate=base.read(plan['inputs']['conditional_score_certificate']),
        task_contract=base.read(plan['inputs']['task_contract']), fit_prior=base.read(plan['inputs']['fit_prior']),
        predictions=predictions, prediction_metadata=metas, fit_aggregates=fit, events=events, event_certificate=event_cert, episode_context=packet,
        max_rows=plan['metadata']['SCORE_rows'], max_legs=episode['private_arrays']['EPISODE_CONTEXT']['array_headers']['legs']['shape'][0],
        model_names=('native_full_direction', *SCI_CONTROLS), path_summary_quantiles=plan['path_summary_quantiles'])


def scientific(plan, binding, root):
    import torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    relative = plan.get('model_function') == RELATIVE_MODEL_FUNCTION; h4 = plan.get('model_function') == H4_MODEL_FUNCTION
    factored = plan.get('model_function') == H4_FACTORED_MODEL_FUNCTION
    issue_mix = factored and plan['schedule'].get('variant') == H4_ISSUE_MIX_VARIANT
    temporal = _h4_temporal_scientific_profile(plan)
    if factored:
        model, fit_ctx, target, certificate, prior, active, runtime, setup = (_h4_temporal_scientific_model(plan) if temporal
            else _h4_factored_qualification_model(plan))
        recipe = base.read(plan['inputs']['procedure'])['recipe']
    elif h4:
        model, fit_ctx, target, certificate, prior, active, runtime, setup = _h4_qualification_model(plan)
        recipe = base.read(plan['inputs']['procedure'])['recipe']
    elif relative:
        model, fit_ctx, target, certificate, statistics, active, runtime, setup = _relative_qualification_model(plan)
        recipe = base.read(plan['inputs']['procedure'])['recipe']; prior = None
    else:
        model, fit_ctx, target, prior, active, recipe, runtime, setup = _qualification_model(plan)
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    if temporal:
        counts.update(fit_ctx['temporal_decode_counts'])
    model.train(True); initial = cuda_state(model); outside = _qualification_outside(model)
    names = [n for n, _ in model.trainable_named_parameters()]
    need(initial == plan['factory']['factory_state'] and outside == plan['factory']['outside']
        and names == plan['factory']['optimizer_parameter_names'] and recipe == plan['recipe'], 'SCI_FRESH_OWN_FACTORY')
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **recipe['optimizer']); counts['optimizer_constructions'] += 1
    need(not optimizer.state and [id(p) for g in optimizer.param_groups for p in g['params']]
        == [id(p) for p in model.trainable_parameters()], 'SCI_POSITIVE_OPTIMIZER_MEMBERSHIP')
    trajectory = _h4_issue_mix_trajectory(plan, names, active, target, recipe) if issue_mix else _h4_factored_scientific_trajectory(plan, names, active, target, recipe) if factored else _h4_scientific_trajectory(plan, names, active, target, recipe) if h4 else _relative_scientific_trajectory(plan, names, active, target, recipe) if relative else {'schema_version': SCHEMA + '_scientific_trajectory', 'model_contract': plan['metadata']['model_contract'],
        'optimizer_parameter_names': names, 'schedule': plan['schedule'], 'recipe': recipe,
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions', 'gpu')},
        'normalization': plan['inputs']['normalization'], 'fit_prior': plan['inputs']['fit_prior'],
        'task_contract': plan['inputs']['task_contract'], 'FIT_active_rows': plan['inputs']['fit_active_rows'],
        'FIT_active_issue_ns_sha256': base.digest(target['issue_ns'][active]), 'initial_factory_reference': plan['inputs']['factory_reference']}
    layout = evidence.compile_technical_evidence_layout(input_normalization=fit_ctx['normalization'])
    steps, timing, checkpoints, fit_scores, prediction_refs = [], [], {}, {}, {}; contact = None
    scores = {'INITIAL': plan['inputs']['initial_score']}; batch = plan['schedule']['batch_rows']; batches = plan['schedule']['batches_per_pass']
    allocator = []; reverse = relative and plan.get('variant') == RELATIVE_REVERSE_VARIANT; fit_prediction_arrays = {}; fit_decomposition = None
    need(len(active) == (batches - 1) * batch + plan['schedule']['tail_rows'], 'SCI_ACTUAL_SAMPLER_GEOMETRY')
    for cursor in range(1, plan['schedule']['logical_batches'] + 1):
        if issue_mix:
            j, take = _h4_issue_mix_batch(plan['schedule'], active, target, cursor)
        elif reverse:
            j, take = _relative_reverse_scientific_batch(plan['schedule'], active, cursor)
        else:
            j = (cursor - 1) % batches; take = active[j * batch:min((j + 1) * batch, len(active))]
        began = time.monotonic()
        if cursor == plan['contact_at_update']:
            with scientific_contact(model, layout) as contact:
                step = (_h4_factored_qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j) if factored else _h4_qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j) if h4 else _relative_qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j) if relative
                        else _qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j))
        else:
            step = (_h4_factored_qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j) if factored else _h4_qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j) if h4 else _relative_qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j) if relative
                    else _qualification_step(model, optimizer, fit_ctx, target, take, recipe, cursor - 1, j))
        counts['NN_forwards'] += 1; counts['provider_packet_gathers'] += 1; counts['forward_rows'] += len(take)
        if issue_mix:
            need(step.pop('canonical_active_batch') == j, 'H4_ISSUE_MIX_BATCH_LABEL')
            step.update(mixed_batch_in_pass=j, pass_index=(cursor - 1) // batches + 1, sampler_layout=H4_ISSUE_MIX_VARIANT)
            expected = trajectory['mixed_batch_bindings'][cursor - 1]
            need(all(step[key] == expected[key] for key in ('logical_index', 'pass_index', 'mixed_batch_in_pass', 'rows',
                'issue_ns_sha256', 'source_rows_sha256', 'sampler_layout')), 'H4_ISSUE_MIX_ACTUAL_BATCH_BINDING')
            step.update({key: expected[key] for key in ('position_take_sha256', 'canonical_active_indices_sha256')})
        elif reverse or h4 or factored:
            need({key: step[key] for key in ('canonical_active_batch', 'rows', 'issue_ns_sha256', 'source_rows_sha256')}
                 == trajectory['canonical_batch_bindings'][j], 'RELATIVE_REVERSE_ACTUAL_BATCH_BINDING')
        counts['optimizer_updates'] += 1; counts['backward_calls'] += 1; steps.append(step)
        timing.append({'cursor': cursor, 'rows': len(take), 'seconds': time.monotonic() - began})
        if cursor in plan['schedule']['FIT_evaluation_after_updates']:
            cold.require_outside(outside, _qualification_outside(model))
            name = 'FIT_PASS' + str(cursor // batches).zfill(3)
            allocator.append(train.release_phase_allocator_cache(model, optimizer, label='TRAIN_TO_' + name))
            pred, report, receipt, arrays = (_h4_factored_scientific_readout(model, fit_ctx, target, plan, root, name, counts) if factored else _h4_scientific_readout(model, fit_ctx, target, plan, root, name, counts) if h4 else _relative_scientific_readout(model, fit_ctx, target, plan, root, name, counts) if relative
                else scientific_readout(model, fit_ctx, target, prior, plan, root, name, counts))
            fit_scores[name] = report; scores[name] = receipt; prediction_refs[name] = pred
            if reverse or factored: fit_prediction_arrays[name] = arrays
            del arrays
            if cursor < plan['schedule']['logical_batches']:
                allocator.append(train.release_phase_allocator_cache(model, optimizer, label=name + '_TO_TRAIN'))
        if cursor in plan['schedule']['checkpoint_after_updates']:
            name = (('FINAL' if cursor == plan['schedule']['logical_batches'] else 'CURSOR') + str(cursor)) if relative or h4 or factored else ('CURSOR256' if cursor == 256 else 'FINAL270')
            checkpoints[name] = scientific_checkpoint(root, name, model, optimizer, trajectory, binding, cursor, steps, scores, runtime)
            counts['checkpoint_writes'] += 1; counts['checkpoint_readbacks'] += 1
    need(counts['optimizer_updates'] == (622 if temporal else 1256 if h4 or factored else 1416 if relative else 270) and contact is not None, 'SCI_FIXED_FINAL_ONLY')
    counts['model_fits'] += 1
    cold.require_outside(outside, _qualification_outside(model))
    if reverse:
        before_diagnostic = cuda_state(model)
        fit_decomposition = _relative_scientific_fit_decomposition(plan, binding, root, target, certificate, statistics,
            fit_prediction_arrays, fit_scores, prediction_refs)
        counts['FIT_error_diagnostic_calls'] += 1
        need(cuda_state(model) == before_diagnostic and _qualification_outside(model) == outside, 'RELATIVE_REVERSE_FIT_DIAGNOSTIC_NONMUTATION')
        fit_prediction_arrays.clear()
    allocator.append(train.release_phase_allocator_cache(model, optimizer, label='FIT_PASS002_TO_FINAL_SCORE'))
    score_ctx, score_target = _h4_temporal_scientific_score_context(plan, fit_ctx, counts) if temporal else _h4_factored_scientific_score_context(plan, fit_ctx, counts) if factored else _h4_scientific_score_context(plan, fit_ctx, counts) if h4 else _relative_scientific_score_context(plan, fit_ctx) if relative else scientific_score_context(plan, fit_ctx)
    if h4 or factored:
        base.publish_json(root, 'CONTROL_H4_PREFERENCE_CERTIFICATE.json' if temporal else 'SCORE_H4_PREFERENCE_CERTIFICATE.json', score_ctx['h4_score_certificate'])
    elif relative:
        base.publish_json(root, 'SCORE_CONTRAST_CERTIFICATE.json', score_ctx['relative_score_certificate'])
    pred, report, receipt, arrays = (_h4_factored_scientific_readout(model, score_ctx, score_target, plan, root, 'CONTROL_PREDICTIONS' if temporal else 'SCORE_PREDICTIONS', counts, score=True) if factored else _h4_scientific_readout(model, score_ctx, score_target, plan, root, 'SCORE_PREDICTIONS', counts, score=True) if h4 else _relative_scientific_readout(model, score_ctx, score_target, plan, root, 'SCORE_PREDICTIONS', counts, score=True) if relative
        else scientific_readout(model, score_ctx, score_target, prior, plan, root, 'SCORE_PREDICTIONS', counts, score=True))
    allocator.append(train.release_phase_allocator_cache(model, optimizer, label='FINAL_SCORE_TO_OUTPUT_DIAGNOSTICS'))
    diagnostic = (_h4_temporal_scientific_diagnostics(plan, score_ctx, score_target, arrays, pred, fit_scores, counts) if temporal else _h4_factored_scientific_diagnostics(plan, score_ctx, score_target, arrays, pred, fit_scores, counts,
        fit_predictions=fit_prediction_arrays, fit_prediction_metadata=prediction_refs, fit_target=target, fit_certificate=certificate) if factored else _h4_scientific_diagnostics(plan, score_ctx, score_target, arrays, pred, fit_scores, counts) if h4 else _relative_scientific_diagnostics(plan, score_ctx, score_target, arrays, pred, fit_scores, counts) if relative
        else scientific_diagnostics(plan, score_target, arrays, pred, fit_scores, counts))
    if issue_mix and not temporal: diagnostic['primary_same_function_layout_comparison'] = _h4_issue_mix_primary_comparison(plan, diagnostic)
    diagnostic_ref = base.publish_json(root, 'DIRECTION_PATH_DIAGNOSTICS.json', diagnostic)
    need(counts == plan['limits'], 'SCI_ACTUAL_COUNTS')
    contact_ref = base.publish_json(root, 'GENUINE_CONTACT.json', {'layout_sha256': layout['contract_sha256'], 'at_update': plan['contact_at_update'],
        'routes': contact, 'batch_issue_ns_sha256': steps[plan['contact_at_update'] - 1]['issue_ns_sha256'],
        'model_contract': model.research_objective, 'extra_forwards': 0, 'extra_backwards': 0,
        'scope': 'actual family/TF calls and existing-loss gradients; no family predictive/economic utility claim'})
    return {'complete': True, **({'model_function': H4_FACTORED_MODEL_FUNCTION if factored else H4_MODEL_FUNCTION if h4 else RELATIVE_MODEL_FUNCTION, 'initial_score_reused': plan['inputs']['initial_score']} if relative or h4 or factored else {}),
        **({'variant': RELATIVE_REVERSE_VARIANT, 'FIT_error_decomposition': fit_decomposition} if reverse else {}),
        'metadata_identity': plan['metadata'], 'counts': counts, 'trajectory': trajectory,
        'setup_seconds': setup, 'training_timing': timing, 'FIT_scores': fit_scores, 'FIT_predictions': prediction_refs,
        'allocator_phase_releases': allocator, 'frozen_prediction_packet_loads': counts['frozen_prediction_packet_loads'],
        **({'CONTROL_predictions': pred, 'CONTROL_score': receipt} if temporal else {'SCORE_predictions': pred, 'SCORE_score': receipt}),
        'diagnostics': diagnostic_ref, 'genuine_contact': contact_ref,
        'checkpoints': checkpoints, 'factory_reference': plan['inputs']['factory_reference'],
        'qualification_weights_loaded': False, 'feature_archive_decodes': fit_ctx['feature_archive_decodes'] + score_ctx['feature_archive_decodes'],
        'normalization_application': 'unchanged raw provider packets, canonical body normalization once',
        **({'CONTROL_labels_loaded': True, 'CONTROL_rows_forwarded': counts['SCORE_rows'], 'scientific_profile': plan['scientific_profile']}
           if temporal else {'SCORE_labels_loaded': True, 'SCORE_rows_forwarded': counts['SCORE_rows']}), 'TEST_accessed': False,
        'model_or_threshold_selected': False, 'additional_epoch_authorized': False, 'economic_edge_proven': False}


def run_scientific(path, sha256, *, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_full_direction_cuda_scientific_execution
    proof = require_full_direction_cuda_scientific_execution(plan_sha256=sha256)
    bound = proof['bound_metadata']; execution = {k: v for k, v in proof.items() if k != 'bound_metadata'}
    plan, binding, pref, guard = (bound[k] for k in ('plan_value', 'plan', 'policy', 'payload_guard'))
    need(binding == {'path': str(path), 'sha256': sha256} and bound['preflight'] is preflight, 'SCI_CALL_BINDING')
    if preflight: return {'status': 'PREFLIGHT_SCI_PASS_NO_CLAIM_NO_ARRAY_DECODE_NO_MODEL', 'plan': binding, 'execution': execution}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': pref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_s, _f): raise TimeoutError('FULL_DIRECTION_SCI_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); began = time.monotonic()
    try:
        import torch
        from gx1.audit import native_future_state_step_observer_cold_recovery_v1 as recovery
        result = scientific(plan, binding, root); torch.cuda.synchronize()
        peak = {'CUDA_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'CUDA_peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
            'peak_RSS_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
        need(peak['CUDA_peak_reserved_bytes'] <= plan['execution']['cuda_peak_reserved_bytes_max'], 'SCI_VRAM_BOUND')
        boots = recovery.observe_boots(); expected = {k: plan['metadata']['runtime'][k] for k in ('physical_windows_boot_id', 'wsl_boot_id')}
        need(recovery.boot_matches(expected, boots), 'SCI_BOOT_BOOKENDS')
        need(base.ref(base.POLICY) == pref and all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()), 'SCI_SOURCE_POLICY_BOOKENDS')
        need(all(payload_stat(plan['inputs'][k]) == v for k, v in plan['payload_stat'].items()) and guard['denied_attempts'] == 0, 'SCI_PAYLOAD_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'), 'SCI_JSON_BOOKENDS')
        rb = base.publish_json(root, 'RESULT.json', {**result, **peak, 'plan': binding, 'claim': claim, 'execution': execution,
            'elapsed_seconds': time.monotonic() - began, 'boot_bookends': boots, 'payload_guard': guard,
            'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True, 'M1_used': False, 'Entry_authority': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': rb, 'test_data_used': False}
        base.publish_json(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1,
            'plan': binding, 'claim': claim, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)


def _dispatch_scientific_main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--plan-json', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight', action='store_true'); a = p.parse_args()
    document = base.read({'path': str(a.plan_json), 'sha256': a.plan_sha256})
    if document.get('kind') == 'cuda_scientific':
        print(json.dumps(run_scientific(a.plan_json, a.plan_sha256, preflight=a.preflight), allow_nan=False))
    else: _dispatch_qualification_main()



RELATIVE_SOURCE_KEYS = ('issue_ns', 'source_rows', 'regression', 'regression_mask', 'regression_available_ns',
    'endpoint_ns', 'path_observed', 'path_mature', 'scale_known', 'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr')
RELATIVE_OUTPUT_KEYS = ('issue_ns', 'source_rows', 'contrast_atr', 'contrast_mask', 'contrast_available_ns')


def _relative_fit_inputs(policy):
    gate = policy['native_m5_price_path_research_20261202_001_events_001']
    refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    refs.update({'FINAL_' + k: gate['FINAL_backup'][k] for k in ('receipt', 'manifest')})
    parent = {k: 'events_' + k for k in refs}; inputs = {parent[k]: v for k, v in refs.items()}
    inputs.update({'events_SOURCE_' + k: v for k, v in gate['SOURCE_backup'].items()})
    q = policy['current_work'][WORK_KEY]['native_paired_contrast_candidate']['first_executable_qualification']
    inputs.update(fit_arrays=q['FIT_arrays'], fit_certificate=q['FIT_certificate'])
    certificate = base.read(inputs['fit_certificate']); inputs['source_schema'] = certificate['model_schema']
    documents = {k: base.read(v) for k, v in inputs.items() if Path(v['path']).suffix == '.json'}
    ancestry.validate_parents({'inputs': inputs, 'parents': {'events': parent}}, policy, documents)
    receipt, manifest = (documents['events_SOURCE_' + k] for k in ('receipt', 'manifest'))
    need(gate.get('SOURCE_backup_verified') is True and receipt['label'] == 'SOURCE'
        and receipt['plan'] == manifest['plan'] == refs['plan']
        and receipt['manifest_sha256'] == inputs['events_SOURCE_manifest']['sha256']
        and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
        and type(receipt['members_verified']) is int and receipt['members_verified'] == len(manifest['files'])
        and (refs['plan']['path'], refs['plan']['sha256']) in {(v['path'], v['sha256']) for v in manifest['files']}, 'RELATIVE_ORIGINAL_SOURCE')
    need(certificate['arrays'] == inputs['fit_arrays'] and certificate['fold_id'] == 'F1' and certificate['population_role'] == 'FIT'
        and certificate['rows'] == q['FIT_rows_full_axis'] == 70579
        and q['expected_original_known_H1_rows'] == 67901 and q['expected_unknown_H1_rows'] == 2678
        and certificate['upper_ns'] == q['fit_cutoff_ns'] == 1640995200000000000
        and certificate['target_contract_sha256'] == q['original_target_contract_sha256'], 'RELATIVE_FIT_ONLY_POPULATION')
    return inputs, {'events': parent}, documents, q


def build_relative_path_fit_data_plan(*, name, source_owners, source_commit=None):
    need(type(name) is str and re.fullmatch(r'NATIVE_RELATIVE_PATH_FIT_DATA_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'RELATIVE_DATA_NAME')
    head = base.git('rev-parse', 'HEAD'); need(source_commit is None or source_commit == head, 'RELATIVE_DATA_SOURCE')
    with metadata_only():
        policy = json.loads(base.POLICY.read_text()); inputs, parents, documents, q = _relative_fit_inputs(policy)
        owner = model_owner()
        task = owner.relative_path_fit_contract(source_certificate=documents['fit_certificate'], source_certificate_ref=inputs['fit_certificate'],
            source_schema=documents['source_schema'], source_schema_ref=inputs['source_schema'],
            fit_cutoff_ns=q['fit_cutoff_ns'], expected_known_rows=q['expected_original_known_H1_rows'])
        adopted = policy['current_work'][WORK_KEY]['native_paired_contrast_candidate']
        need(adopted['target_unit'] == task['target_unit'] == 'issue_causal_H1_ATR'
            and adopted['targets']['D_MFE']['columns'] == task['contrast_source_columns'][0] == [15, 18]
            and adopted['targets']['D_upperMAE']['columns'] == task['contrast_source_columns'][1] == [17, 20]
            and all(adopted['targets'][k]['operation'] == 'UP_minus_DOWN' and adopted['targets'][k]['signed'] is True
                for k in ('D_MFE', 'D_upperMAE')), 'RELATIVE_ADOPTED_TARGETS')
    limits = {'input_npz_decodes': 1, 'input_rows': 70579, 'known_rows': 67901, 'unknown_rows': 2678,
        'target_projections': 1, 'target_statistics_fits': 1, 'output_npz_prepublication_validations': 1,
        'output_npz_writes': 1, 'output_npz_readbacks': 1,
        'model_constructions': 0, 'NN_forwards': 0, 'optimizer_constructions': 0, 'optimizer_updates': 0, 'backward_calls': 0,
        'provider_packet_gathers': 0, 'normalization_fits': 0, 'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0}
    headers = documents['fit_certificate']['array_headers']
    return {'schema_version': SCHEMA + '_plan', 'kind': 'relative_path_fit_data', 'name': name, 'stage': name.lower(),
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': head, 'source_owners': source_owners, 'inputs': inputs, 'parents': parents,
        'task_contract': task, 'metadata': {'FIT_rows': 70579, 'known_rows': 67901, 'unknown_rows': 2678,
            'fit_cutoff_ns': q['fit_cutoff_ns'], 'issue_ns_sha256': documents['fit_certificate']['issue_ns_sha256'],
            'source_rows_sha256': documents['fit_certificate']['source_rows_sha256'],
            'source_array_keys': list(RELATIVE_SOURCE_KEYS), 'source_member_count': len(headers),
            'source_decoded_bytes': sum(int(np.prod(headers[k]['shape'])) * np.dtype(headers[k]['dtype']).itemsize for k in RELATIVE_SOURCE_KEYS)},
        'payload_stat': {'fit_arrays': payload_stat(inputs['fit_arrays'])}, 'execution': dict(EXECUTION), 'max_invocations': 1,
        'limits': limits, 'target_statistics_authorized': True, 'training_authorized': False,
        'input_normalization_refit': False, 'scientific_fit_authorized': False, 'SCORE_read_allowed': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def relative_path_data_payload_guard(plan):
    inputs = dict(plan['inputs']); inputs['own_targets'] = {'path': str(Path(plan['output_root']) / 'FIT_CONTRAST_TARGETS.npz')}
    return ancestry.payload_guard({'inputs': inputs, 'payloads': {k: {'input_key': k} for k in ('fit_arrays', 'own_targets')}})


def inspect_relative_path_fit_data(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'RELATIVE_DATA_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; p = base.read(binding)
    need(p['schema_version'] == SCHEMA + '_plan' and p['kind'] == 'relative_path_fit_data'
        and p['source_commit'] == base.git('rev-parse', 'HEAD') and {SELF_PATH, SELF_TEST, MODEL_PATH} <= set(p['source_owners']), 'RELATIVE_DATA_KIND_SOURCE')
    root = Path(p['output_root'])
    need(root.is_absolute() and root.resolve() == root and root.name == p['name']
        and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') and not root.exists(), 'RELATIVE_DATA_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
        and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'RELATIVE_DATA_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); policy = base.read(pref); validate_gate(policy, p, binding, admitted=admitted)
    need(policy[p['stage']].get('target_statistics_authorized') is admitted, 'RELATIVE_DATA_EXACT_STATISTICS_GATE')
    guard = relative_path_data_payload_guard(p)
    rebuilt = build_relative_path_fit_data_plan(name=p['name'], source_owners=p['source_owners'], source_commit=p['source_commit'])
    need(p == rebuilt and not torch.cuda.is_initialized(), 'RELATIVE_DATA_CANONICAL_NO_CUDA')
    return p, binding, pref, guard


def relative_path_fit_data(plan, binding, root):
    import hashlib, io, torch
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    owner = model_owner(); counts = dict.fromkeys(plan['limits'], 0)
    certificate = base.read(plan['inputs']['fit_certificate']); schema = base.read(plan['inputs']['source_schema'])
    need(base.ref(plan['inputs']['fit_arrays']['path']) == plan['inputs']['fit_arrays'], 'RELATIVE_DATA_INPUT_SHA')
    with np.load(plan['inputs']['fit_arrays']['path'], allow_pickle=False) as archive:
        need(set(archive.files) == set(certificate['array_headers']), 'RELATIVE_DATA_SOURCE_MEMBERS')
        source = {key: archive[key] for key in RELATIVE_SOURCE_KEYS}
    counts['input_npz_decodes'] += 1
    targets, target_certificate = owner.project_relative_path_fit_targets(source_arrays=source, source_certificate=certificate,
        source_schema=schema, task_contract=plan['task_contract'], max_rows=plan['metadata']['FIT_rows'])
    counts['target_projections'] += 1; counts['input_rows'] = len(targets['issue_ns'])
    need(set(targets) == set(RELATIVE_OUTPUT_KEYS) and targets['contrast_mask'].shape == (counts['input_rows'], 2)
        and np.array_equal(targets['contrast_mask'][:, 0], targets['contrast_mask'][:, 1]), 'RELATIVE_DATA_COMMON_MASK')
    counts['known_rows'] = int(targets['contrast_mask'][:, 0].sum()); counts['unknown_rows'] = counts['input_rows'] - counts['known_rows']
    need(all(counts[k] == plan['limits'][k] for k in ('input_rows', 'known_rows', 'unknown_rows')), 'RELATIVE_DATA_ACTUAL_COHORT_BEFORE_FIT')
    statistics = owner.fit_relative_path_statistics(targets=targets, target_certificate=target_certificate, task_contract=plan['task_contract'])
    counts['target_statistics_fits'] += 1
    need(base.ref(plan['inputs']['fit_arrays']['path']) == plan['inputs']['fit_arrays'], 'RELATIVE_DATA_SOURCE_ARRAY_BOOKEND')
    # Hash readback preserves UNKNOWN NaN bits; the old INITIAL helper's
    # array_equal contract intentionally remains unchanged.
    stream = io.BytesIO(); np.savez_compressed(stream, **targets); raw = stream.getvalue(); stream.close()
    expected_sha = _strict_npz_bytes(raw, target_certificate['array_headers']); counts['output_npz_prepublication_validations'] += 1
    path = root / 'FIT_CONTRAST_TARGETS.npz'; _publish_bytes(path, raw); arrays_ref = base.ref(path); counts['output_npz_writes'] += 1
    need(arrays_ref['sha256'] == expected_sha, 'RELATIVE_DATA_PUBLISHED_SHA')
    decode_npz(arrays_ref, target_certificate['array_headers']); counts['output_npz_readbacks'] += 1
    task_ref = base.publish_json(root, 'TASK_CONTRACT.json', plan['task_contract'])
    cert_ref = base.publish_json(root, 'FIT_CONTRAST_CERTIFICATE.json', target_certificate)
    stat_ref = base.publish_json(root, 'FIT_CONTRAST_STATS.json', statistics)
    proof = {'schema_version': SCHEMA + '_relative_fit_axis_proof', 'plan': binding, 'source_arrays': plan['inputs']['fit_arrays'],
        'source_certificate': plan['inputs']['fit_certificate'], 'source_schema': plan['inputs']['source_schema'],
        'arrays': arrays_ref, 'task_contract': task_ref, 'target_certificate': cert_ref, 'statistics': stat_ref,
        'full_FIT_rows': counts['input_rows'], 'known_rows': counts['known_rows'], 'unknown_rows': counts['unknown_rows'],
        'issue_ns_sha256': base.digest(targets['issue_ns']), 'source_rows_sha256': base.digest(targets['source_rows']),
        'common_known_mask_sha256': base.digest(targets['contrast_mask'][:, 0]), 'fit_cutoff_ns': plan['metadata']['fit_cutoff_ns'],
        'original_inputs_unchanged': True, 'input_normalization_refit': False, 'SCORE_payloads_decoded': 0,
        'target_statistics_fits': counts['target_statistics_fits'], 'model_constructions': 0, 'NN_forwards': 0}
    proof['contract_sha256'] = hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    proof_ref = base.publish_json(root, 'FULL_AXIS_PROOF.json', proof)
    need(counts == plan['limits'] and not torch.cuda.is_initialized(), 'RELATIVE_DATA_FINAL_COUNTS_NO_CUDA')
    return {'schema_version': SCHEMA + '_relative_fit_data_result', 'complete': True, 'kind': 'relative_path_fit_data', 'counts': counts,
        'FIT_contrast_arrays': arrays_ref, 'task_contract': task_ref, 'FIT_target_certificate': cert_ref, 'FIT_statistics': stat_ref,
        'full_axis_proof': proof_ref, 'source_array_keys_decoded': list(RELATIVE_SOURCE_KEYS), 'source_NPZ_archives_decoded': 1,
        'target_statistics_fits': counts['target_statistics_fits'], 'input_normalization_refit': False,
        'SCORE_payloads_decoded': 0, 'TEST_payloads_decoded': 0, 'CUDA_initialized': bool(torch.cuda.is_initialized()),
        'NN_model_authority': False, 'scientific_fit_authorized': False, 'Entry_Exit_trade_authority': False}

# Dedicated relative-path mean INITIAL. Warm/cold need their own known-axis design.
RELATIVE_QUALIFICATION_PAYLOADS = ('feature_archive', 'state_fit_arrays', 'relative_fit_arrays')
RELATIVE_MODEL_FUNCTION = 'native_relative_path_mean'


def relative_qualification_inputs():
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    policy = json.loads(base.POLICY.read_text())
    candidate = policy['current_work'][WORK_KEY]['native_paired_contrast_candidate']
    outputs = candidate['qualified_data_outputs']; proof = base.read(outputs['full_axis_proof'])
    data_plan = base.read(proof['plan']); data_gate = policy[data_plan['stage']]
    need(candidate['target_stats_qualified'] is True and data_gate['plan'] == proof['plan']
         and data_plan['kind'] == 'relative_path_fit_data', 'RELATIVE_INITIAL_QUALIFIED_DATA_PARENT')
    nodes = {'features': policy['current_work']['twelve_point_research']['jobs']['STUDY_F1_TCN_FEATURES_001'],
             'relative_data': data_gate}
    inputs, parents, results = {}, {}, {}
    for name, node in nodes.items():
        terminal = base.read(node['terminal']); parent_plan = base.read(terminal['plan'])
        gate = policy[parent_plan['stage']]
        refs = {k: terminal[k] for k in ('plan', 'claim', 'result')}
        refs.update(terminal=node['terminal'], **{'FINAL_' + k: gate['FINAL_backup'][k] for k in ('receipt', 'manifest')})
        keys = {k: name + '_' + k for k in refs}; parents[name] = keys
        inputs.update({keys[k]: v for k, v in refs.items()}); results[name] = base.read(refs['result'])
        inputs.update({name + '_SOURCE_' + k: v for k, v in gate['SOURCE_backup'].items()})
    need(inputs[parents['relative_data']['plan']] == proof['plan']
         and all(results['relative_data'][key] == value for key, value in outputs.items()), 'RELATIVE_INITIAL_DATA_OUTPUTS')
    inputs['fold_manifest'] = results['features']['identity']['inputs']['old_fold_manifest']
    fold = base.read(inputs['fold_manifest'])
    inputs.update(normalization=fold['normalization'], input_binding=fold['input_binding_ref'],
        source_snapshot=fold['source_snapshot'], state_fit_arrays=fold['fit']['arrays'], state_fit_certificate=fold['fit']['certificate'],
        relative_fit_arrays=outputs['FIT_contrast_arrays'], task_contract=outputs['task_contract'],
        relative_fit_certificate=outputs['FIT_target_certificate'], relative_fit_statistics=outputs['FIT_statistics'],
        relative_full_axis_proof=outputs['full_axis_proof'])
    inputs['feature_archive'] = base.read(inputs['source_snapshot'])['archive']
    inputs['procedure'] = {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}
    procedure = base.read(inputs['procedure'])
    return {'inputs': inputs, 'parents': parents, 'architecture': procedure['architecture'], 'seed': procedure['recipe']['seed']}


def relative_qualification_metadata(inputs, parents, architecture):
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    required = {'procedure', 'fold_manifest', 'normalization', 'input_binding', 'source_snapshot', 'state_fit_certificate',
                'task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof', *RELATIVE_QUALIFICATION_PAYLOADS}
    need(required <= set(inputs) and set(parents) == {'features', 'relative_data'}
         and not {'fit_prior', 'fit_active_rows', 'conditional_fit_arrays', 'conditional_fit_certificate'} & set(inputs), 'RELATIVE_INITIAL_INPUT_ROLES')
    need(inputs['procedure'] == {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}, 'RELATIVE_INITIAL_NATIVE_RECIPE')
    documents = {k: base.read(v) for k, v in inputs.items() if Path(v['path']).suffix == '.json'}
    checked = data.metadata(inputs['fold_manifest']); fold, norm = checked['manifest_value'], checked['normalization']
    task, cert, stats, proof = (documents[k] for k in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof'))
    fit = fold['fit']; binding = documents['input_binding']
    need(architecture == documents['procedure']['architecture'] and fold['fold_id'] == 'F1'
         and fold['source_snapshot'] == inputs['source_snapshot'] and fold['normalization'] == inputs['normalization']
         and fold['input_binding_ref'] == inputs['input_binding'] and fold['input_binding'] == binding
         and fit['arrays'] == inputs['state_fit_arrays'] and fit['certificate'] == inputs['state_fit_certificate']
         and documents['source_snapshot']['archive'] == inputs['feature_archive'], 'RELATIVE_INITIAL_FULL_NATIVE_INPUTS')
    need(proof['plan'] == inputs[parents['relative_data']['plan']] and proof['arrays'] == inputs['relative_fit_arrays']
         and proof['task_contract'] == inputs['task_contract'] and proof['target_certificate'] == inputs['relative_fit_certificate']
         and proof['statistics'] == inputs['relative_fit_statistics']
         and proof['full_FIT_rows'] == task['rows'] == cert['rows'] == stats['rows'] == fit['rows'] == 70579
         and proof['known_rows'] == cert['known_rows'] == 67901 and proof['unknown_rows'] == cert['unknown_rows'] == 2678
         and proof['issue_ns_sha256'] == task['issue_ns_sha256'] == fit['issue_ns_sha256']
         and proof['source_rows_sha256'] == task['source_rows_sha256'] == fit['source_rows_sha256']
         and proof['fit_cutoff_ns'] == task['fit_cutoff_ns'] == fit['upper_ns'] == 1640995200000000000
         and proof['common_known_mask_sha256'] == cert['common_known_mask_sha256'] == stats['common_known_mask_sha256']
         and all(proof[k] == task[k] == cert[k] == stats[k] for k in ('source_arrays', 'source_certificate', 'source_schema'))
         and proof['original_inputs_unchanged'] is True and proof['input_normalization_refit'] is False,
         'RELATIVE_INITIAL_FULL_AXIS_IDENTITY')
    parent_metadata_witness(inputs, parents, documents, json.loads(base.POLICY.read_text()))
    spec = model_owner().relative_path_model_contract(input_normalization=norm, input_binding=binding, architecture=architecture,
        task_contract=task, target_certificate=cert, fit_statistics=stats)
    batch = fit['geometry']['batch_rows']
    need(type(batch) is int and batch == base.BATCH_ROWS == documents['procedure']['recipe']['train_batch_rows'] == 96,
         'RELATIVE_INITIAL_BATCH')
    return {'model_contract': spec, 'normalization_contract_sha256': norm['contract_sha256'],
        'input_binding_contract_sha256': binding['contract_sha256'], 'FIT_rows': fit['rows'],
        'known_rows': cert['known_rows'], 'unknown_rows': cert['unknown_rows'],
        'FIT_issue_ns_sha256': task['issue_ns_sha256'], 'FIT_source_rows_sha256': task['source_rows_sha256'],
        'common_known_mask_sha256': cert['common_known_mask_sha256'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'reference_seed': documents['procedure']['recipe']['seed'], 'forward_batch_rows': [1, batch]}


def _closed_relative_qualification_parent(refs, role, model_function=RELATIVE_MODEL_FUNCTION):
    import ast, hashlib, subprocess
    need(role in ('warm', 'cold') and set(refs) == {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'},
         'RELATIVE_PARENT_ROLES')
    docs = {k: base.read(v) for k, v in refs.items()}; keys = {k: 'parent_' + k for k in ancestry.PARENT_KEYS}
    policy = json.loads(base.POLICY.read_text())
    ancestry.validate_parents({'inputs': {'parent_' + k: v for k, v in refs.items()}, 'parents': {'parent': keys}},
        policy, {'parent_' + k: v for k, v in docs.items()})
    p, result = docs['plan'], docs['result']; gate = policy[p['stage']]
    need(p.get('kind') == 'cuda_qualification' and p.get('model_function') == model_function
         and p.get('role') == ('initial' if role == 'warm' else 'warm') and result.get('complete') is True
         and result.get('model_function') == model_function and result.get('counts') == p['limits']
         and result.get('metadata_identity') == p['metadata']
         and all(result.get(k) is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')),
         'RELATIVE_EXACT_COMPLETED_PARENT')
    source = {k: refs['SOURCE_' + k] for k in ('receipt', 'manifest')}
    receipt, manifest = docs['SOURCE_receipt'], docs['SOURCE_manifest']
    source_pairs = {(v['path'], v['sha256']) for v in manifest['files']}
    need(gate.get('SOURCE_backup_verified') is True and gate.get('SOURCE_backup') == source
         and receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == refs['plan']
         and receipt.get('manifest_sha256') == refs['SOURCE_manifest']['sha256']
         and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
         and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
         and (refs['plan']['path'], refs['plan']['sha256']) in source_pairs
         and all((str(base.REPO / key), p['source_owners'][key]) in source_pairs for key in (SELF_PATH, MODEL_PATH)),
         'RELATIVE_PARENT_PHYSICAL_SOURCE')
    raw = subprocess.check_output(['git', 'show', p['source_commit'] + ':' + SELF_PATH], cwd=base.REPO)
    model_raw = subprocess.check_output(['git', 'show', p['source_commit'] + ':' + MODEL_PATH], cwd=base.REPO)
    need(hashlib.sha256(raw).hexdigest() == p['source_owners'][SELF_PATH]
         and hashlib.sha256(model_raw).hexdigest() == p['source_owners'][MODEL_PATH] == base.sha(base.REPO / MODEL_PATH),
         'RELATIVE_PARENT_AUTHENTIC_SOURCE')
    def functions(source):
        return {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    previous, current = functions(raw.decode()), functions((base.REPO / SELF_PATH).read_text())
    preserved = ('_relative_prepare', '_relative_qualification_model', '_relative_qualification_forward',
                 'relative_qualification_initial', 'relative_path_fit_data')
    if model_function == H4_MODEL_FUNCTION:
        preserved = ('_h4_prepare', '_h4_qualification_model', '_h4_qualification_forward', 'h4_qualification_initial')
    if model_function == H4_FACTORED_MODEL_FUNCTION:
        preserved = ('_h4_prepare', '_h4_factored_qualification_model', '_h4_factored_qualification_forward',
                     'h4_factored_qualification_initial', '_h4_factored_installation_state')
    if p.get('qualification_profile') in ('h4_temporal_initial', 'h4_temporal_mechanics'):
        preserved += ('_h4_temporal_initial_prepare', '_h4_temporal_initial_model', '_h4_temporal_initial_profile')
    if role == 'cold':
        if model_function == H4_FACTORED_MODEL_FUNCTION:
            preserved += ('_h4_factored_qualification_step', '_h4_factored_qualification_trajectory', '_h4_factored_gradient_witness')
        preserved += (('_h4_qualification_step', '_h4_qualification_trajectory', '_h4_unknown_gradient_witness') if model_function in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION)
                      else ('_relative_qualification_step', '_relative_qualification_trajectory', '_relative_unknown_gradient_witness'))
        preserved += ('qualification_mechanics', '_qualification_gradient_witness', '_publish_technical_checkpoint')
    need(all(name in previous and previous[name] == current.get(name) for name in preserved), 'RELATIVE_PARENT_NUMERICAL_FUNCTIONS')
    return {'plan': p, 'result': result, 'witnessed_pairs': source_pairs | {(v['path'], v['sha256']) for v in docs['FINAL_manifest']['files']},
        'source_compatibility': {'historical_worker_sha256': p['source_owners'][SELF_PATH],
            'unchanged_model_sha256': p['source_owners'][MODEL_PATH], 'preserved_numerical_functions': list(preserved)}}


def build_relative_qualification_plan(*, name, role, source_owners, runtime, parent=None, model_function=RELATIVE_MODEL_FUNCTION, temporal_design=None, temporal_mechanics_design=None):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(role in ('initial', 'warm', 'cold') and type(name) is str
         and re.fullmatch('NATIVE_FULL_DIRECTION_CUDA_' + role.upper() + r'_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'RELATIVE_QUALIFICATION_COORDINATES')
    need((role == 'initial' and parent is None) or (role != 'initial' and parent is not None), 'RELATIVE_QUALIFICATION_PARENT_REQUIRED')
    need(model_function in (RELATIVE_MODEL_FUNCTION, H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION), 'QUALIFICATION_MODEL_FUNCTION')
    factored = model_function == H4_FACTORED_MODEL_FUNCTION
    h4 = model_function in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION)
    temporal = temporal_design is not None
    mechanics = temporal_mechanics_design is not None
    need(not (temporal and mechanics), 'H4_TEMPORAL_EXCLUSIVE_PROFILES')
    need(not temporal or (factored and role == 'initial' and parent is None), 'H4_TEMPORAL_INITIAL_ONLY')
    need(not mechanics or (factored and role in ('warm', 'cold') and parent is not None), 'H4_TEMPORAL_MECHANICS_ONLY')
    core.future_cuda_require_runtime(runtime)
    need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'RELATIVE_INITIAL_RUNTIME_SOURCE')
    with metadata_only():
        args = (_h4_temporal_mechanics_inputs(temporal_mechanics_design) if mechanics else
                _h4_temporal_initial_inputs(temporal_design) if temporal else
                h4_factored_qualification_inputs() if factored else h4_qualification_inputs() if h4 else relative_qualification_inputs())
        facts = (_h4_temporal_mechanics_metadata(args['inputs'], args['parents'], args['architecture']) if mechanics else
                 _h4_temporal_initial_metadata(args['inputs'], args['parents'], args['architecture']) if temporal else
                 h4_factored_qualification_metadata(args['inputs'], args['parents'], args['architecture']) if factored
                 else h4_qualification_metadata(args['inputs'], args['parents'], args['architecture']) if h4
                 else relative_qualification_metadata(args['inputs'], args['parents'], args['architecture']))
        inputs = dict(args['inputs']); factory = None; parent_map = {}; compatibility = None
        if role != 'initial':
            old = (_h4_temporal_mechanics_parent(parent, role) if mechanics else
                   _closed_relative_qualification_parent(parent, role, model_function=model_function) if h4
                   else _closed_relative_qualification_parent(parent, role))
            need(all(old['plan']['inputs'].get(k) == v for k, v in args['inputs'].items()
                     if not (mechanics and role == 'warm' and k == 'temporal_mechanics_design'))
                 and old['plan']['metadata']['model_contract'] == facts['model_contract'], 'RELATIVE_PARENT_UNCHANGED_FUNCTION_DATA')
            parent_map = {k: 'qualification_parent_' + k for k in parent}; compatibility = old['source_compatibility']
            inputs.update({parent_map[k]: v for k, v in parent.items()})
            for key in ('factory_reference', 'initial_score'):
                _qualification_extra(inputs, key, old['result'][key], old['witnessed_pairs'])
            factory = base.read(inputs['factory_reference'])
            data_refs = H4_QUALIFICATION_DATA_REFS if h4 else ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')
            if factored: data_refs = (*data_refs, 'factorization_design')
            if mechanics: data_refs = H4_TEMPORAL_INITIAL_REFS
            need(factory['model_function'] == model_function and factory['initial_only'] is True
                 and factory['model_contract'] == facts['model_contract']
                 and all(factory[k] == facts[k] for k in ('FIT_rows', 'known_rows', 'unknown_rows', 'FIT_issue_ns_sha256',
                     'FIT_source_rows_sha256', 'common_known_mask_sha256'))
                 and all(factory[k] == inputs[k] for k in data_refs),
                 'RELATIVE_OWN_INITIAL_FACTORY')
            if role == 'cold':
                cp = old['result']['checkpoints']
                _qualification_extra(inputs, 'restore_checkpoint', cp['CURSOR001']['checkpoint'], old['witnessed_pairs'])
                _qualification_extra(inputs, 'restore_receipt', cp['CURSOR001']['receipt'], old['witnessed_pairs'])
                _qualification_extra(inputs, 'reference_receipt', cp['REFERENCE_CURSOR002']['receipt'], old['witnessed_pairs'])
                _qualification_extra(inputs, 'unknown_gradient_witness', old['result']['unknown_gradient_witness'], old['witnessed_pairs'])
    need(args['seed'] == facts['reference_seed'], 'RELATIVE_INITIAL_NATIVE_SEED')
    n, batch = facts['FIT_rows'], facts['forward_batch_rows'][1]; batches = (n + batch - 1) // batch
    active = facts['known_rows']; active_batches = (active + batch - 1) // batch; tail = active - batch * (active_batches - 1)
    need((n, active, facts['unknown_rows'], batch, batches, n - batch * (batches - 1), active_batches, tail)
         == ((34926, 29774, 5152, 96, 364, 78, 311, 14) if temporal or mechanics else
             (70579, 60215, 10364, 96, 736, 19, 628, 23) if h4 else (70579, 67901, 2678, 96, 736, 19, 708, 29)), 'RELATIVE_INITIAL_GEOMETRY')
    forwards, rows, updates = (batches, n, 0) if role == 'initial' else ((2, batch + tail, 2) if role == 'warm' else (1, tail, 1))
    cp_writes = 2 if role == 'warm' else 1
    limits = {'model_constructions': 1, 'NN_forwards': forwards, 'provider_packet_gathers': forwards, 'forward_rows': rows,
        'optimizer_constructions': int(role != 'initial'), 'optimizer_updates': updates, 'backward_calls': updates, 'normalization_fits': 0,
        'target_statistics_fits': 0, 'raw_feature_materializations': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'checkpoint_writes': cp_writes, 'checkpoint_readbacks': cp_writes, 'checkpoint_loads': int(role == 'cold'),
        'model_restores': int(role != 'warm')}
    if role != 'initial':
        limits.update(loss_only_autograd_grad_calls=int(role == 'warm'), loss_only_probe_rows=(3 if factored else 2) if role == 'warm' else 0)
    if temporal or mechanics:
        limits.update(feature_cache_payload_loads=1, parent_target_archive_loads=1, parent_truth_fields_decoded=14,
                      cached_H4_archive_loads=1, cached_H4_arrays_decoded=5)
    plan = {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_qualification', 'model_function': model_function,
        'role': role, 'name': name, 'stage': name.lower(),
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners,
        'inputs': inputs, 'parents': args['parents'], 'architecture': args['architecture'], 'seed': args['seed'],
        'metadata': {**facts, 'runtime': runtime}, 'qualification_batch_order': [] if role == 'initial' else [0, active_batches - 1],
        'payload_stat': {k: payload_stat(inputs[k]) for k in (*(H4_QUALIFICATION_PAYLOADS if h4 else RELATIVE_QUALIFICATION_PAYLOADS), *(('restore_checkpoint',) if role == 'cold' else ()))},
        'execution': qualification_execution(role), 'max_invocations': 1, 'limits': limits,
        'training_authorized': role != 'initial', 'scientific_fit_authorized': False, 'input_normalization_refit': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False}
    if role != 'initial':
        plan.update(factory=factory, qualification_parent=parent_map, parent_source_compatibility=compatibility)
    if temporal or mechanics:
        plan['qualification_profile'] = 'h4_temporal_mechanics' if mechanics else 'h4_temporal_initial'
    return plan


def inspect_relative_qualification(path, sha256, *, admitted, model_function=RELATIVE_MODEL_FUNCTION):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'RELATIVE_INITIAL_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; p = base.read(binding)
    need(model_function in (RELATIVE_MODEL_FUNCTION, H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION) and p.get('kind') == 'cuda_qualification' and p.get('model_function') == model_function
         and p.get('role') in ('initial', 'warm', 'cold') and p['schema_version'] == SCHEMA + '_plan'
         and p['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_future_state_training_v1.py',
              'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh',
              'scripts/gx1_guarded_trainer_exec.sh'} <= set(p['source_owners']), 'RELATIVE_INITIAL_SOURCE_KIND')
    root = Path(p['output_root'])
    need(root.is_absolute() and root.resolve() == root and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
         and root.name == p['name'] and not root.exists(), 'RELATIVE_INITIAL_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
         and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'RELATIVE_INITIAL_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); validate_qualification_gate(base.read(pref), p, binding, admitted=admitted)
    mechanics = _h4_temporal_mechanics_profile(p)
    temporal = False if mechanics else _h4_temporal_initial_profile(p)
    guard = relative_qualification_payload_guard(p)
    parents = p.get('qualification_parent', {})
    need((p['role'] == 'initial' and not parents) or (set(parents) == {*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest'}
         and all(parents[k] == 'qualification_parent_' + k for k in parents)), 'RELATIVE_QUALIFICATION_PARENT_INPUT_ROLES')
    rebuilt = build_relative_qualification_plan(name=p['name'], role=p['role'], source_owners=p['source_owners'], runtime=p['metadata']['runtime'],
        parent={k: p['inputs'][v] for k, v in parents.items()} if parents else None,
        **({'model_function': model_function} if model_function in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION) else {}),
        **({'temporal_design': p['inputs']['temporal_initial_design']} if temporal else {}),
        **({'temporal_mechanics_design': p['inputs']['temporal_mechanics_design']} if mechanics else {}))
    need(p == rebuilt and not torch.cuda.is_initialized(), 'RELATIVE_INITIAL_CANONICAL_NO_CUDA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(p['metadata']['runtime'], live)
    return {'plan': binding, 'plan_value': p, 'policy': pref, 'output_root': str(root), 'live_runtime': live,
            'preflight': not admitted, 'payload_guard': guard}


def _relative_prepare(plan):
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='fit')
    cert = base.read(plan['inputs']['relative_fit_certificate']); stats = base.read(plan['inputs']['relative_fit_statistics'])
    target = decode_npz(plan['inputs']['relative_fit_arrays'], cert['array_headers'])
    need(np.array_equal(target['issue_ns'], ctx['truth']['issue_ns']) and np.array_equal(target['source_rows'], ctx['source_rows'])
         and ctx['rows'] == cert['rows'] and ctx['provider'].input_binding(ctx['normalization']) == ctx['input_binding'],
         'RELATIVE_INITIAL_ACTUAL_INPUT_JOIN')
    mask = target['contrast_mask']
    need(mask.dtype == np.bool_ and mask.shape == (ctx['rows'], 2), 'RELATIVE_INITIAL_COMMON_MASK_AXES')
    known = mask[:, 0]; active = np.flatnonzero(known).astype(np.int64)
    need(np.array_equal(known, mask[:, 1])
         and base.digest(known) == cert['common_known_mask_sha256']
         and len(active) == cert['known_rows'] and ctx['rows'] - len(active) == cert['unknown_rows']
         and base.digest(active) == cert['active_FIT_rows_sha256']
         and base.digest(target['issue_ns'][active]) == cert['active_FIT_issue_ns_sha256']
         and base.digest(target['source_rows'][active]) == cert['active_FIT_source_rows_sha256'], 'RELATIVE_INITIAL_OWN_KNOWN_SAMPLER')
    need(target['contrast_atr'].dtype == np.float64 and target['contrast_atr'].shape == mask.shape
         and target['contrast_available_ns'].dtype == np.int64 and target['contrast_available_ns'].shape == mask.shape
         and np.isfinite(target['contrast_atr'][mask]).all() and np.isnan(target['contrast_atr'][~mask]).all()
         and np.all(target['contrast_available_ns'][~mask] == -1)
         and np.all(target['contrast_available_ns'][mask] < cert['fit_cutoff_ns'])
         and np.all(target['contrast_available_ns'][mask] >= np.broadcast_to(target['issue_ns'][:, None], mask.shape)[mask]),
         'RELATIVE_INITIAL_TARGET_DTYPE_UNKNOWN_MATURITY')
    return ctx, target, cert, stats, active


def _relative_qualification_model(plan):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    started = time.monotonic(); ctx, target, cert, stats, active = _relative_prepare(plan)
    procedure = base.read(plan['inputs']['procedure'])
    runtime = core.future_cuda_seed_and_runtime({'recipe': procedure['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    model = model_owner().build_relative_path_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'],
        architecture=plan['architecture'], task_contract=base.read(plan['inputs']['task_contract']),
        target_certificate=cert, fit_statistics=stats, device=torch.device('cuda:0'))
    need(model.research_objective == plan['metadata']['model_contract']
         and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'RELATIVE_INITIAL_ACTUAL_MODEL')
    return model, ctx, target, cert, stats, active, runtime, time.monotonic() - started


def _relative_qualification_forward(model, features):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    device = next(model.parameters()).device
    with torch.autocast(device_type=device.type, enabled=False), body.model_finite_check_scope('grouped'):
        output = model(**{k: v.to(device) for k, v in features.items()})
    means, valid = output['relative_path_mean_atr'], output['relative_path_prediction_valid']
    need(means.dtype == torch.float32 and means.shape == (len(features['seq_x']), 2) and bool(torch.isfinite(means).all())
         and valid.dtype == torch.bool and valid.shape == means.shape and bool(valid.all()), 'RELATIVE_INITIAL_FP32_VALID_OUTPUT')
    return output


def relative_qualification_initial(plan, binding, root):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(plan['role'] == 'initial' and plan['model_function'] == RELATIVE_MODEL_FUNCTION, 'RELATIVE_INITIAL_ONLY')
    model, ctx, target, cert, stats, active, runtime, setup = _relative_qualification_model(plan)
    before = cuda_state(model); outside = _qualification_outside(model); spec = model.research_objective
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    names = [n for n, _ in model.trainable_named_parameters()]; n = ctx['rows']; batch = plan['metadata']['forward_batch_rows'][1]
    means = np.empty((n, 2), np.float32); valid = np.empty((n, 2), bool); records = []
    loss_sums = np.zeros(2, np.float64); raw_sums = np.zeros(2, np.float64); known_counts = np.zeros(2, np.int64)
    device = next(model.parameters()).device
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            expected = torch.tensor(spec['initial_mean_atr_float32'], dtype=torch.float32, device=device)
            rms = torch.tensor(spec['fit_rms_atr_float64'], dtype=torch.float64, device=device)
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); packet = data.packet(ctx, take)
                counts['provider_packet_gathers'] += 1; output = _relative_qualification_forward(model, packet['features'])
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take)
                z, mask = output['relative_path_mean_atr'], output['relative_path_prediction_valid']
                need(torch.equal(z, expected.expand_as(z)), 'RELATIVE_INITIAL_FULL_AXIS_MEANS')
                means[take] = z.cpu().numpy(); valid[take] = mask.cpu().numpy()
                metrics = model_owner().masked_relative_path_mse(z, torch.as_tensor(target['contrast_atr'][take], device=device),
                    torch.as_tensor(target['contrast_mask'][take], device=device), rms)
                loss_sums += metrics['loss_sums'].cpu().numpy(); raw_sums += metrics['raw_squared_sums'].cpu().numpy()
                known_counts += np.asarray(metrics['known_counts'], dtype=np.int64)
                records.append({'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]),
                    'source_rows_sha256': base.digest(target['source_rows'][take]), 'means_sha256': base.digest(means[take])})
    finally:
        for name, module in model.named_modules(): module.training = before['modes'][name]
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'RELATIVE_INITIAL_READOUT_NONMUTATION')
    need(counts['NN_forwards'] == plan['limits']['NN_forwards'] and counts['forward_rows'] == n and valid.all()
         and np.all(known_counts == len(active)) and len(active) == cert['known_rows'] and np.isfinite(loss_sums).all()
         and np.isfinite(raw_sums).all(), 'RELATIVE_INITIAL_FULL_AXIS_COUNTS')
    prediction = _publish_qualification_npz(root, 'INITIAL_MEANS.npz', {'relative_path_mean_atr': means,
        'relative_path_prediction_valid': valid, 'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']})
    data_refs = {k: plan['inputs'][k] for k in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')}
    axis = {'FIT_rows': n, 'known_rows': len(active), 'unknown_rows': n - len(active),
        'FIT_issue_ns_sha256': base.digest(target['issue_ns']), 'FIT_source_rows_sha256': base.digest(target['source_rows']),
        'common_known_mask_sha256': base.digest(target['contrast_mask'][:, 0])}
    metrics = {'target_names': spec['target_names'], 'known_counts': known_counts.tolist(),
        'normalized_squared_sums': loss_sums.tolist(), 'raw_ATR_squared_sums': raw_sums.tolist(),
        'normalized_MSE_per_target': (loss_sums / known_counts).tolist(), 'raw_ATR_MSE_per_target': (raw_sums / known_counts).tolist(),
        'equal_mean_normalized_MSE': float(np.mean(loss_sums / known_counts))}
    score = base.publish_json(root, 'INITIAL_SCORE.json', {**axis, **data_refs, 'metrics': metrics,
        'initial_means_F32_bit_exact': True, 'prediction': prediction, 'batches': records})
    capsule = {'schema_version': SCHEMA + '_relative_factory_checkpoint', 'plan': binding, 'model_function': RELATIVE_MODEL_FUNCTION,
        'model_contract': spec, 'model_state': model.state_dict(), 'rng_state': core.training_rng(), 'named_modes': before['modes'],
        'trainable_parameter_names': names, 'optimizer_state': None, 'scheduler_state': None, 'optimizer_updates': 0,
        'normalization': plan['inputs']['normalization'], **data_refs, **axis, 'authority': 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    checkpoint = core.publish_checkpoint(root / 'INITIAL.pt', capsule); counts['checkpoint_writes'] += 1
    saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=True); counts['checkpoint_readbacks'] += 1
    need(core.state_sha(saved) == core.state_sha(capsule), 'RELATIVE_INITIAL_DISK_FULL_TREE')
    model.load_state_dict(saved['model_state'], strict=True); counts['model_restores'] += 1
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'RELATIVE_INITIAL_STRICT_LOAD_NONMUTATION')
    factory = base.publish_json(root, 'FACTORY_REFERENCE.json', {'model_function': RELATIVE_MODEL_FUNCTION, 'model_contract': spec,
        'factory_state': before, 'outside': outside, 'optimizer_parameter_names': names, **axis, **data_refs,
        'initial_score': score, 'initial_checkpoint': checkpoint, 'initial_only': True})
    need(counts == plan['limits'], 'RELATIVE_INITIAL_ACTUAL_COUNTS')
    return {'complete': True, 'model_function': RELATIVE_MODEL_FUNCTION, 'metadata_identity': plan['metadata'], 'counts': counts,
        'factory_reference': factory, 'initial_score': score, 'initial_means': prediction, 'initial_checkpoint': checkpoint,
        'initial_means_bit_exact': True, 'whole_state_before': before, 'whole_state_after': cuda_state(model),
        'setup_seconds': setup, 'model_fits': 0, 'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0}


def relative_qualification_payload_guard(plan):
    need(plan['role'] in ('initial', 'warm', 'cold') and plan['model_function'] in (RELATIVE_MODEL_FUNCTION, H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION), 'RELATIVE_INITIAL_GUARD_ROLE')
    factored = plan['model_function'] == H4_FACTORED_MODEL_FUNCTION
    h4 = plan['model_function'] in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION)
    inputs = dict(plan['inputs']); keys = list(H4_QUALIFICATION_PAYLOADS if h4 else RELATIVE_QUALIFICATION_PAYLOADS)
    if plan['role'] == 'cold': keys.append('restore_checkpoint')
    names = (('INITIAL_H4_COMPONENT_LOGITS.npz' if factored else 'INITIAL_H4_LOGITS.npz' if h4 else 'INITIAL_MEANS.npz'), 'INITIAL.pt') if plan['role'] == 'initial' else (
        ('CURSOR001.pt', 'REFERENCE_CURSOR002.pt') if plan['role'] == 'warm' else ('REPLAYED_CURSOR002.pt',))
    for i, name in enumerate(names):
        key = 'owned_relative_output_' + str(i); inputs[key] = {'path': str(Path(plan['output_root']) / name)}; keys.append(key)
    state = ancestry.payload_guard({'inputs': inputs, 'payloads': {k: {'input_key': k} for k in keys}})
    state.update(model_payloads_authorized=True, unbound_model_payloads_authorized=False,
        checkpoint_scope=('only own H4 qualification capsules and exact own CURSOR001 input for COLD' if h4
                          else 'only own relative mean capsules and exact own CURSOR001 input for COLD'))
    return state

def _relative_qualification_step(model, optimizer, ctx, target, take, recipe, logical_index, canonical_batch):
    import torch
    packet = data.packet(ctx, take); optimizer.zero_grad(set_to_none=True)
    output = _relative_qualification_forward(model, packet['features'])
    z, valid = output['relative_path_mean_atr'], output['relative_path_prediction_valid']
    prediction_sha = base.digest(z.detach().cpu().numpy()); valid_sha = base.digest(valid.detach().cpu().numpy())
    y = torch.as_tensor(target['contrast_atr'][take], device=z.device)
    mask = torch.as_tensor(target['contrast_mask'][take], device=z.device)
    rms = torch.tensor(model.research_objective['fit_rms_atr_float64'], dtype=torch.float64, device=z.device)
    sums = model_owner().masked_relative_path_mse(z, y, mask, rms)
    need(len(take) > 0 and y.dtype == torch.float64 and sums['known_counts'] == (len(take), len(take))
         and sums['loss'] is not None and bool(torch.isfinite(sums['loss'])), 'RELATIVE_MECHANICS_GENUINE_KNOWN_BATCH')
    sums['loss'].backward(); gradients = _qualification_gradient_witness(model)
    norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), recipe['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    need(all(p.grad is None for p in model.parameters()), 'RELATIVE_MECHANICS_GRAD_NONE')
    return {'logical_index': logical_index, 'canonical_active_batch': canonical_batch, 'rows': len(take),
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'relative_path_mean_atr_sha256': prediction_sha, 'relative_path_prediction_valid_sha256': valid_sha,
        'known_counts': list(sums['known_counts']), 'normalized_squared_sums': sums['loss_sums'].detach().cpu().tolist(),
        'raw_ATR_squared_sums': sums['raw_squared_sums'].detach().cpu().tolist(),
        'equal_mean_normalized_MSE': float(sums['loss'].detach().item()),
        'gradient_witness': gradients, 'preclip_total_norm': float(norm.item()), 'clip_max_norm': recipe['gradient_clip_norm']}


def _relative_qualification_trajectory(plan, names, active, target, recipe):
    from gx1.audit import native_future_state_training_v1 as train
    batch = plan['metadata']['forward_batch_rows'][1]; batches = (len(active) + batch - 1) // batch; order = [0, batches - 1]
    bindings = []
    for index in order:
        take = active[index * batch:min((index + 1) * batch, len(active))]
        bindings.append({'canonical_active_batch': index, 'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]),
            'source_rows_sha256': base.digest(target['source_rows'][take])})
    return {'schema_version': SCHEMA + '_relative_technical_trajectory', 'qualification_only': True,
        'model_function': RELATIVE_MODEL_FUNCTION, 'optimizer_parameter_names': names, 'model_contract': plan['metadata']['model_contract'],
        **{k: plan['inputs'][k] for k in ('normalization', 'task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')},
        'known_sampler_rows': len(active), 'known_sampler_rows_sha256': base.digest(active),
        'common_known_mask_sha256': base.digest(target['contrast_mask'][:, 0]), 'recipe': recipe,
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions', 'gpu')},
        'schedule': {'logical_batches': 2, 'batches_per_pass': batches, 'update_flags': [True, True],
            'qualification_batch_order': order, 'qualification_batch_bindings': bindings,
            'scope': 'two declared own-mean qualification updates; zero completed scientific TRAIN passes'},
        'source_names_sha256': train.core.state_sha(names)}


def _relative_unknown_gradient_witness(model, target):
    import torch
    before, outside = cuda_state(model), _qualification_outside(model)
    known = target['contrast_mask'][:, 0]
    selected_known, selected_unknown = np.flatnonzero(known)[:1], np.flatnonzero(~known)[:1]
    need(len(selected_known) == len(selected_unknown) == 1, 'RELATIVE_LOSS_PROBE_BOTH_ROLES')
    take = np.concatenate((selected_known, selected_unknown)).astype(np.int64)
    device = next(model.parameters()).device; spec = model.research_objective
    free = torch.tensor(spec['initial_mean_atr_float32'], dtype=torch.float32, device=device).expand(2, 2).clone().requires_grad_()
    truth = torch.as_tensor(target['contrast_atr'][take], device=device); mask = torch.as_tensor(target['contrast_mask'][take], device=device)
    rms = torch.tensor(spec['fit_rms_atr_float64'], dtype=torch.float64, device=device)
    need(truth.dtype == torch.float64 and mask.dtype == torch.bool and int(mask.sum()) == 2
         and bool(mask[0].all()) and not bool(mask[1].any()) and bool(torch.isnan(truth[~mask]).all()), 'RELATIVE_LOSS_PROBE_KNOWN_UNKNOWN')
    metrics = model_owner().masked_relative_path_mse(free, truth, mask, rms)
    need(metrics['known_counts'] == (1, 1) and metrics['loss'] is not None, 'RELATIVE_LOSS_PROBE_SUPPORT')
    gradient, = torch.autograd.grad(metrics['loss'], free)
    known_nonzero = int(torch.count_nonzero(gradient[mask]).item())
    need(known_nonzero > 0, 'RELATIVE_LOSS_PROBE_NONVACUOUS_KNOWN_GRADIENT')
    known_l2 = float(gradient[mask].to(torch.float64).square().sum().sqrt().item())
    need(bool(torch.isfinite(gradient).all()) and torch.equal(gradient[~mask], torch.zeros_like(gradient[~mask]))
         and before == cuda_state(model) and outside == _qualification_outside(model), 'RELATIVE_LOSS_PROBE_ZERO_UNKNOWN_NONMUTATION')
    return {'scope': 'direct output loss gradient on free own-mean outputs; no NN predictions at unknown features',
        'model_function': RELATIVE_MODEL_FUNCTION, 'NN_forwards': 0, 'model_backward_calls': 0,
        'loss_only_autograd_grad_calls': 1, 'loss_only_probe_rows': 2, 'known_cells': 2, 'unknown_cells': 2,
        'known_counts': list(metrics['known_counts']), 'selected_rows': take.tolist(),
        'known_nonzero_gradient_cells': known_nonzero, 'known_gradient_L2': known_l2,
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'target_mask_sha256': base.digest(target['contrast_mask'][take]), 'free_output_sha256': base.digest(free.detach().cpu().numpy()),
        'output_gradient_sha256': base.digest(gradient.cpu().numpy()), 'unknown_direct_gradient_exact_zero': True,
        'model_state_modes_RNG_unchanged': True}



# One fixed own-mean scientific route; qualified technical weights stay excluded.
RELATIVE_SCI_CHECKPOINTS = (256, 512, 768, 1024, 1280, 1416)
RELATIVE_SCI_OUTPUTS = ('FIT_PASS001.npz', 'FIT_PASS002.npz', 'SCORE_PREDICTIONS.npz',
    'CURSOR256.pt', 'CURSOR512.pt', 'CURSOR768.pt', 'CURSOR1024.pt', 'CURSOR1280.pt', 'FINAL1416.pt')


def _relative_scientific_inputs(acceptance):
    policy = json.loads(base.POLICY.read_text()); candidate = policy['current_work'][WORK_KEY]['native_paired_contrast_candidate']
    accepted = base.read(acceptance)
    need(candidate['mechanics_qualification']['acceptance'] == acceptance and candidate['INITIAL_qualified'] is True
         and accepted['status'] == 'PASS_OWN_NATIVE_RELATIVE_MEAN_INITIAL_GRADIENT_WARM_COLD_FULL10_ONLY'
         and accepted['model_function'] == RELATIVE_MODEL_FUNCTION and accepted['scientific_fit_admitted'] is False
         and all(accepted[k] is True for k in ('all10_exact', 'outside_exact', 'fresh_process', 'same_actual_next_prediction', 'no_INITIAL_or_old_SIDE_weight_load')),
         'RELATIVE_SCI_ACCEPTANCE')
    initial_plan = base.read(candidate['initial_qualification']['plan']); initial_gate = policy[initial_plan['stage']]
    reference_gate = policy['direction_paired_mean_readout_20261203_001']
    parents, extra = {}, {}
    for role, node in (('initial', initial_gate), ('warm', accepted['WARM']), ('cold', accepted['COLD']), ('reference', reference_gate)):
        refs = {k: node[k] for k in ('plan', 'claim', 'result', 'terminal')}
        refs.update({label + '_' + k: node[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
        parents[role] = refs
        extra.update({role + '_' + k: v for k, v in refs.items()})
    documents = {k: base.read(v) for k, v in extra.items()}
    parent_metadata_witness(extra, {role: {k: role + '_' + k for k in ancestry.PARENT_KEYS} for role in parents}, documents, policy)
    previous = {role: _closed_relative_qualification_parent(parents[role], next_role) for role, next_role in (('initial', 'warm'), ('warm', 'cold'))}
    cold_plan, cold_result = documents['cold_plan'], documents['cold_result']; warm_plan = previous['warm']['plan']
    need(cold_plan['kind'] == 'cuda_qualification' and cold_plan['role'] == 'cold' and cold_plan['model_function'] == RELATIVE_MODEL_FUNCTION
         and cold_result['complete'] is True and cold_result['counts'] == cold_plan['limits'] and cold_result['metadata_identity'] == cold_plan['metadata']
         and cold_plan['source_commit'] == warm_plan['source_commit'] and cold_plan['source_owners'] == warm_plan['source_owners']
         and all(cold_result[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and all(cold_result['cold_replay'][k] is True for k in ('fresh_process', 'full10_bitexact', 'outside_bitexact'))
         and cold_plan['inputs'][cold_plan['qualification_parent']['plan']] == parents['warm']['plan']
         and warm_plan['inputs'][warm_plan['qualification_parent']['plan']] == parents['initial']['plan']
         and cold_plan['inputs']['unknown_gradient_witness'] == accepted['unknown_direct_loss_gradient_witness']
         and base.read(cold_result['checkpoints']['REPLAYED_CURSOR002']['receipt'])['proof'] == accepted['actual_replayed_cursor2_proof']
         and accepted['actual_replayed_cursor2_proof'] == accepted['reference_cursor2_proof'], 'RELATIVE_SCI_OWN_COLD_CHAIN')
    reference = documents['reference_plan']; ancestry.validate_plan(reference)
    reference_inputs = dict(reference['inputs'])
    for role, keys in reference['parents'].items():
        gate = policy[base.read(reference_inputs[keys['plan']])['stage']]
        reference_inputs.update({role + '_SOURCE_' + key: value for key, value in gate['SOURCE_backup'].items()})
    reference_documents = {k: base.read(v) for k, v in reference_inputs.items() if Path(v['path']).suffix == '.json'}
    parent_metadata_witness(reference_inputs, reference['parents'], reference_documents, policy)
    ancestry.validate_paired_mean_metadata(reference, reference_documents)
    args = relative_qualification_inputs(); facts = relative_qualification_metadata(args['inputs'], args['parents'], args['architecture'])
    need(facts['model_contract']['contract_sha256'] == accepted['model_contract_sha256']
         and base.sha(base.REPO / MODEL_PATH) == accepted['model_source_sha256']
         and all(all(documents[role + '_plan']['inputs'].get(k) == v for k, v in args['inputs'].items())
             and documents[role + '_plan']['metadata']['model_contract'] == facts['model_contract'] for role in ('initial', 'warm', 'cold')),
         'RELATIVE_SCI_UNCHANGED_FUNCTION_DATA')
    inputs = {**args['inputs'], **extra, 'qualification_acceptance': acceptance,
              **{'reference_' + k: v for k, v in reference_inputs.items()}}
    initial_result = documents['initial_result']; factory_ref = initial_result['factory_reference']; score_ref = initial_result['initial_score']
    pairs = {(v['path'], v['sha256']) for role in parents for label in ('SOURCE', 'FINAL') for v in documents[role + '_' + label + '_manifest']['files']}
    for key, value in (('factory_reference', factory_ref), ('initial_score', score_ref)):
        _qualification_extra(inputs, key, value, pairs)
    factory = base.read(factory_ref)
    need(factory['model_function'] == RELATIVE_MODEL_FUNCTION and factory['model_contract'] == facts['model_contract']
         and all(factory[k] == facts[k] for k in ('FIT_rows', 'known_rows', 'unknown_rows', 'FIT_issue_ns_sha256', 'FIT_source_rows_sha256', 'common_known_mask_sha256'))
         and all(factory[k] == inputs[k] for k in ('task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof'))
         and factory['initial_score'] == score_ref and initial_result['initial_means_bit_exact'] is True, 'RELATIVE_SCI_INITIAL_FACTORY')
    fold = base.read(inputs['fold_manifest']); source = reference_documents[reference['documents']['event_certificate']]
    observed = documents['reference_result']['paired_mean_diagnostic']; task = base.read(inputs['task_contract'])
    need(source['fold_id'] == 'F1' and source['population_role'] == 'SCORE' and source['rows'] == fold['score']['rows'] == 70881
         and source['issue_ns_sha256'] == fold['score']['issue_ns_sha256'] == observed['issue_ns_sha256']
         and source['source_rows_sha256'] == fold['score']['source_rows_sha256'] == observed['source_rows_sha256']
         and source['upper_ns'] == fold['score']['upper_ns'] and source['lower_ns'] >= task['fit_cutoff_ns']
         and source['target_contract_sha256'] == task['original_target_contract_sha256']
         and inputs['reference_primary_model_schema'] == task['source_schema']
         and observed['true_six_coordinate_known'] == 68290 and observed['true_six_coordinate_UNKNOWN'] == 2591,
         'RELATIVE_SCI_ORIGINAL_SCORE_DOMAIN')
    inputs.update(state_score_arrays=fold['score']['arrays'], state_score_certificate=fold['score']['certificate'])
    payloads = (*RELATIVE_QUALIFICATION_PAYLOADS, 'state_score_arrays', *('reference_' + v['input_key'] for v in reference['payloads'].values()))
    return args, inputs, facts, parents, factory, documents, reference, payloads


def build_relative_scientific_plan(*, name, source_owners, runtime, acceptance, variant=None):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_scientific_execution
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_SCI_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'RELATIVE_SCI_NAME')
    need(variant is None or variant == RELATIVE_REVERSE_VARIANT, 'RELATIVE_SCI_VARIANT')
    core.future_cuda_require_runtime(runtime)
    need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'RELATIVE_SCI_RUNTIME_SOURCE')
    with metadata_only():
        args, inputs, facts, parents, factory, documents, reference, payloads = _relative_scientific_inputs(acceptance)
        recipe = base.read(inputs['procedure'])['recipe']
        need((facts['FIT_rows'], facts['known_rows'], recipe['train_batch_rows'], recipe['passes'], recipe['checkpoint_every_optimizer_updates'], recipe['scheduler'])
             == (70579, 67901, 96, 2, 256, None), 'RELATIVE_SCI_FIXED_RECIPE')
        if variant == RELATIVE_REVERSE_VARIANT:
            inputs.update(_relative_order_ablation_inputs(inputs, facts, recipe))
    initial, warm, cold = (documents[role + '_result'] for role in ('initial', 'warm', 'cold'))
    estimate = initial['setup_seconds'] + 1414 * warm['timing'][0]['seconds'] + 2 * max(warm['timing'][1]['seconds'], cold['timing'][0]['seconds']) + (2 + 739 / 736) * initial['elapsed_seconds']
    limits = {'model_constructions': 1, 'NN_forwards': 3627, 'provider_packet_gathers': 3627, 'forward_rows': 347841,
        'optimizer_constructions': 1, 'optimizer_updates': 1416, 'backward_calls': 1416, 'normalization_fits': 0,
        'target_statistics_fits': 0, 'raw_feature_materializations': 0, 'SCORE_rows': 70881, 'TEST_rows': 0,
        'checkpoint_writes': 6, 'checkpoint_readbacks': 6, 'checkpoint_loads': 0, 'model_restores': 0,
        'frozen_prediction_packet_loads': 7, 'model_fits': 1}
    plan = {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_scientific', 'model_function': RELATIVE_MODEL_FUNCTION,
        'name': name, 'stage': name.lower(), 'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners, 'inputs': inputs, 'parents': args['parents'],
        'scientific_parents': {role: {k: role + '_' + k for k in refs} for role, refs in parents.items()},
        'architecture': args['architecture'], 'seed': args['seed'], 'metadata': {**facts, 'runtime': runtime,
            'SCORE_rows': 70881, 'SCORE_known_rows': 68290, 'SCORE_unknown_rows': 2591,
            'SCORE_issue_ns_sha256': documents['reference_result']['issue_ns_sha256'],
            'SCORE_source_rows_sha256': documents['reference_result']['source_rows_sha256']},
        'factory': factory, 'payload_stat': {k: payload_stat(inputs[k]) for k in payloads}, 'payload_keys': list(payloads), 'recipe': recipe,
        'schedule': {'passes': 2, 'batch_rows': 96, 'batches_per_pass': 708, 'logical_batches': 1416,
            'update_flags': [True] * 1416, 'shuffle': False, 'drop_last': False, 'tail_rows': 29,
            'FIT_evaluation_after_updates': [708, 1416], 'FIT_evaluation_rows': 70579, 'readout_batch_rows': 96,
            'SCORE_evaluation_after_updates': [1416], 'checkpoint_after_updates': list(RELATIVE_SCI_CHECKPOINTS)},
        'path_summary_quantiles': SCI_QUANTILES, 'contact_at_update': 2,
        'budget_basis': {'acceptance': acceptance, 'formula': 'INITIALsetup+1414*WARM96+2*max(WARMtail,COLDtail)+(2+739/736)*INITIALtotal',
            'measured_extrapolation_seconds': estimate, 'scope': 'short measured steps/readout extrapolation; steady throughput, checkpoint and report overhead unestablished; no guarantee, extension or relaunch'},
        'execution': full_direction_cuda_scientific_execution(model_function=RELATIVE_MODEL_FUNCTION), 'max_invocations': 1, 'limits': limits,
        'training_authorized': True, 'main_fit_authorized': False, 'full_epoch_authorized': False, 'model_or_threshold_selection_authorized': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}
    if variant == RELATIVE_REVERSE_VARIANT:
        plan['variant'] = variant
        plan['schedule']['canonical_batch_order'] = list(range(707, -1, -1))
        plan['limits']['FIT_error_diagnostic_calls'] = 1
    return plan


def inspect_relative_scientific(path, sha256, *, admitted, model_function=RELATIVE_MODEL_FUNCTION):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'RELATIVE_SCI_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; p = base.read(binding); root = Path(p['output_root'])
    need(p['schema_version'] == SCHEMA + '_plan' and p['kind'] == 'cuda_scientific' and model_function in (RELATIVE_MODEL_FUNCTION, H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION) and p['model_function'] == model_function
         and p['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_future_state_training_v1.py', 'gx1/audit/native_ta_feature_evidence_v1.py',
              'gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh', 'scripts/gx1_guarded_trainer_exec.sh'} <= set(p['source_owners']), 'RELATIVE_SCI_SOURCE_KIND')
    need(root.is_absolute() and root.resolve() == root and root.name == p['name']
         and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') and not root.exists(), 'RELATIVE_SCI_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
         and all(base.sha(base.REPO / k) == v for k, v in p['source_owners'].items()), 'RELATIVE_SCI_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); validate_scientific_gate(base.read(pref), p, binding, admitted=admitted)
    guard = relative_scientific_payload_guard(p)
    rebuilt = build_h4_factored_scientific_plan(name=p['name'], source_owners=p['source_owners'], runtime=p['metadata']['runtime'],
        acceptance=p['inputs']['qualification_acceptance'], design=p['inputs']['scientific_design'],
        **({'temporal_design': p['inputs']['temporal_scientific_design']} if _h4_temporal_scientific_profile(p) else
           {'issue_mix_design': p['inputs']['issue_mix_design']} if p['schedule'].get('variant') == H4_ISSUE_MIX_VARIANT else {})) if model_function == H4_FACTORED_MODEL_FUNCTION else build_h4_scientific_plan(name=p['name'], source_owners=p['source_owners'], runtime=p['metadata']['runtime'],
        acceptance=p['inputs']['qualification_acceptance'], design=p['inputs']['scientific_design']) if model_function == H4_MODEL_FUNCTION else build_relative_scientific_plan(name=p['name'], source_owners=p['source_owners'], runtime=p['metadata']['runtime'], acceptance=p['inputs']['qualification_acceptance'], variant=p.get('variant'))
    need(p == rebuilt and not torch.cuda.is_initialized(), 'RELATIVE_SCI_CANONICAL_METADATA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(p['metadata']['runtime'], live)
    return {'plan': binding, 'plan_value': p, 'policy': pref, 'output_root': str(root), 'live_runtime': live,
        'preflight': not admitted, 'payload_guard': guard}


def relative_scientific_payload_guard(plan):
    inputs = dict(plan['inputs']); keys = list(plan['payload_keys'])
    h4 = plan.get('model_function') in (H4_MODEL_FUNCTION, H4_FACTORED_MODEL_FUNCTION)
    outputs = ('FIT_PASS001.npz', 'FIT_PASS002.npz', 'CONTROL_PREDICTIONS.npz',
        *(('FINAL' if n == plan['schedule']['logical_batches'] else 'CURSOR') + str(n) + '.pt'
          for n in plan['schedule']['checkpoint_after_updates'])) if _h4_temporal_scientific_profile(plan) else H4_SCI_OUTPUTS if h4 else RELATIVE_SCI_OUTPUTS
    for index, name in enumerate(outputs):
        key = 'own_relative_science_' + str(index); inputs[key] = {'path': str(Path(plan['output_root']) / name)}; keys.append(key)
    state = ancestry.payload_guard({'inputs': inputs, 'payloads': {k: {'input_key': k} for k in keys}})
    state.update(model_payloads_authorized=True, unbound_model_payloads_authorized=False,
        checkpoint_scope='only own H4 SCI checkpoints; no INITIAL/warm/cold/external weights' if h4 else 'only own relative SCI checkpoints; no INITIAL/warm/cold/external weights')
    return state


def _relative_scientific_trajectory(plan, names, active, target, recipe):
    value = {'schema_version': SCHEMA + '_relative_scientific_trajectory', 'model_function': RELATIVE_MODEL_FUNCTION,
        'model_contract': plan['metadata']['model_contract'], 'optimizer_parameter_names': names, 'schedule': plan['schedule'], 'recipe': recipe,
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions', 'gpu')},
        **{k: plan['inputs'][k] for k in ('normalization', 'task_contract', 'relative_fit_certificate', 'relative_fit_statistics', 'relative_full_axis_proof')},
        'known_sampler_rows_sha256': base.digest(active), 'common_known_mask_sha256': base.digest(target['contrast_mask'][:, 0]),
        'FIT_active_issue_ns_sha256': base.digest(target['issue_ns'][active]), 'initial_factory_reference': plan['inputs']['factory_reference']}
    if plan.get('variant') == RELATIVE_REVERSE_VARIANT:
        batch = plan['schedule']['batch_rows']; count = plan['schedule']['batches_per_pass']
        need(plan['schedule']['canonical_batch_order'] == list(range(count - 1, -1, -1)), 'RELATIVE_REVERSE_EXACT_BATCH_ORDER')
        value['canonical_batch_bindings'] = []
        for index in range(count):
            take = active[index * batch:min((index + 1) * batch, len(active))]
            value['canonical_batch_bindings'].append({'canonical_active_batch': index, 'rows': len(take),
                'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    return value


def _relative_scientific_score_context(plan, fit_ctx):
    from gx1.audit.native_ta_feature_evidence_v1 import project_relative_path_score_targets
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='score', shared_provider=fit_ctx['provider'])
    source_ref = plan['inputs']['reference_event_certificate']; source_cert = base.read(source_ref)
    events = decode_npz(plan['inputs']['reference_events_arrays'], source_cert['array_headers'])
    target, cert = project_relative_path_score_targets(source_arrays={k: events[k] for k in RELATIVE_SOURCE_KEYS},
        source_certificate=source_cert, source_certificate_ref=source_ref,
        source_schema=base.read(plan['inputs']['reference_primary_model_schema']), source_schema_ref=plan['inputs']['reference_primary_model_schema'],
        fit_task_contract=base.read(plan['inputs']['task_contract']), fit_target_certificate=base.read(plan['inputs']['relative_fit_certificate']),
        fit_statistics=base.read(plan['inputs']['relative_fit_statistics']), max_rows=plan['metadata']['SCORE_rows'], expected_known_rows=plan['metadata']['SCORE_known_rows'])
    need(ctx['population_role'] == 'SCORE' and ctx['rows'] == plan['metadata']['SCORE_rows'] and ctx['feature_archive_decodes'] == 0
         and ctx['provider'] is fit_ctx['provider'] and ctx['normalization'] == fit_ctx['normalization'] and ctx['input_binding'] == fit_ctx['input_binding']
         and np.array_equal(target['issue_ns'], ctx['truth']['issue_ns']) and np.array_equal(target['source_rows'], ctx['source_rows'])
         and base.digest(target['issue_ns']) == plan['metadata']['SCORE_issue_ns_sha256']
         and base.digest(target['source_rows']) == plan['metadata']['SCORE_source_rows_sha256'], 'RELATIVE_SCI_SCORE_CONTEXT_JOIN')
    ctx.update(relative_score_certificate=cert, relative_source_events=events)
    return ctx, target


def _relative_scientific_readout(model, ctx, target, plan, root, name, counts, *, score=False):
    import torch
    before, outside = cuda_state(model), _qualification_outside(model); n = ctx['rows']; batch = plan['schedule']['readout_batch_rows']
    means, valid = np.empty((n, 2), np.float32), np.empty((n, 2), bool); began = time.monotonic()
    loss_sums, raw_sums, known_counts = np.zeros(2, np.float64), np.zeros(2, np.float64), np.zeros(2, np.int64)
    device = next(model.parameters()).device
    try:
        model.eval()
        with torch.inference_mode():
            rms = torch.tensor(model.research_objective['fit_rms_atr_float64'], dtype=torch.float64, device=device)
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); packet = data.packet(ctx, take)
                output = _relative_qualification_forward(model, packet['features']); counts['provider_packet_gathers'] += 1
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take)
                if score: counts['SCORE_rows'] += len(take)
                z = output['relative_path_mean_atr']; means[take] = z.cpu().numpy(); valid[take] = output['relative_path_prediction_valid'].cpu().numpy()
                metrics = model_owner().masked_relative_path_mse(z, torch.as_tensor(target['contrast_atr'][take], device=device),
                    torch.as_tensor(target['contrast_mask'][take], device=device), rms)
                loss_sums += metrics['loss_sums'].cpu().numpy(); raw_sums += metrics['raw_squared_sums'].cpu().numpy(); known_counts += metrics['known_counts']
    finally:
        for key, module in model.named_modules(): module.training = before['modes'][key]
    expected_known = plan['metadata']['SCORE_known_rows' if score else 'known_rows']
    need(valid.all() and np.all(known_counts == expected_known) and cuda_state(model) == before and _qualification_outside(model) == outside,
         'RELATIVE_SCI_READOUT_NONMUTATION_SUPPORT')
    arrays = {'relative_path_mean_atr': means, 'relative_path_prediction_valid': valid, 'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']}
    prediction = _publish_qualification_npz(root, name + '.npz', arrays)
    prediction.update(model_function=RELATIVE_MODEL_FUNCTION, model_contract_sha256=model.research_objective['contract_sha256'],
        task_contract=plan['inputs']['task_contract'], fit_statistics=plan['inputs']['relative_fit_statistics'], population_role='SCORE' if score else 'FIT', rows=n)
    report = {'rows': n, 'known_rows': int(known_counts[0]), 'unknown_rows': n - int(known_counts[0]),
        'metrics': {'known_counts': known_counts.tolist(), 'normalized_MSE_per_target': (loss_sums / known_counts).tolist(),
            'raw_ATR_MSE_per_target': (raw_sums / known_counts).tolist(), 'equal_mean_normalized_MSE': float(np.mean(loss_sums / known_counts))},
        'prediction': prediction, 'full_state_before': before, 'full_state_after': cuda_state(model),
        'issue_ns_sha256': base.digest(target['issue_ns']), 'source_rows_sha256': base.digest(target['source_rows']),
        'common_known_mask_sha256': base.digest(target['contrast_mask'][:, 0]), 'elapsed_seconds': time.monotonic() - began,
        'state_RNG_modes_buffers_preserved': True}
    receipt = base.publish_json(root, name + '_SCORE.json', report)
    return prediction, report, receipt, arrays


def _relative_scientific_diagnostics(plan, score_ctx, target, prediction, metadata, fit_scores, counts):
    from gx1.audit.native_ta_feature_evidence_v1 import review_relative_path_mean_outputs
    reference = base.read(plan['inputs']['reference_plan'])
    documents = {k: base.read(plan['inputs']['reference_' + k]) for k, value in reference['inputs'].items() if Path(value['path']).suffix == '.json'}
    packets = {'events': score_ctx['relative_source_events']}
    for role, descriptor in reference['payloads'].items():
        if role == 'events': continue
        headers = reference['primary_headers'] if role == 'primary' else ancestry.at(documents[descriptor['metadata_key']], descriptor['headers_path'])
        binding = plan['inputs']['reference_' + descriptor['input_key']]
        if role == 'primary':
            need(base.ref(binding['path']) == binding, 'RELATIVE_SCI_PRIMARY_ARCHIVE_SHA')
            with np.load(binding['path'], allow_pickle=False) as archive:
                need(set(archive.files) == set(headers), 'RELATIVE_SCI_PRIMARY_INVENTORY')
                packet = {key: archive[key] for key in ancestry.PRIMARY_CONSUMED}
            for key, array in packet.items():
                need(array.dtype.str == headers[key]['dtype'] and list(array.shape) == headers[key]['shape'] and base.digest(array) == headers[key]['sha256'], 'RELATIVE_SCI_PRIMARY_BYTES')
        else: packet = decode_npz(binding, headers)
        packets[role] = packet
        if role == 'primary' or role.startswith('prediction_'): counts['frozen_prediction_packet_loads'] += 1
    provenance = {'plan': plan['inputs']['reference_plan'], 'own_task_contract': plan['inputs']['task_contract'],
        'own_fit_statistics': plan['inputs']['relative_fit_statistics'], 'primary_result': plan['inputs']['reference_primary_result'],
        'units': 'original ATR exports; no second RMS multiplication', 'no_new_fit_statistics': True}
    strata, proper = review_relative_path_mean_outputs(predictions=prediction, prediction_array_headers=metadata['array_headers'],
        model_contract=plan['metadata']['model_contract'], targets=target, target_certificate=score_ctx['relative_score_certificate'],
        fit_task_contract=base.read(plan['inputs']['task_contract']), fit_target_certificate=base.read(plan['inputs']['relative_fit_certificate']),
        fit_statistics=base.read(plan['inputs']['relative_fit_statistics']), primary_predictions=packets['primary'],
        primary_prediction_metadata=documents['primary_result']['SCORE_predictions']['metadata'], primary_prediction_array_headers=reference['primary_headers'],
        max_rows=plan['metadata']['SCORE_rows'], provenance=provenance)
    paths, shared = ancestry._six_side_causal_report(reference, documents, packets, strata, provenance)
    return {'model_function': RELATIVE_MODEL_FUNCTION, 'proper_contrast_forecasts': proper, 'FIT_curves': fit_scores,
        'same_forecast_cohort_path_references': paths, 'shared_frozen_SIDE_issued_mask_sha256': base.digest(shared),
        'chosen_path_references': {key: {'reference': direction, 'path': ['same_forecast_cohort_path_references', 'models', 'native_full_direction',
            'H1_path_by_causal_strata', key, 'path_outcomes', direction]} for key, direction in proper['chosen_direction_reference'].items()},
        'SCORE_target_certificate': score_ctx['relative_score_certificate'], 'no_model_or_threshold_selected': True, 'economic_edge_proven': False}


# Fixed cached-FIT diagnosis, sharing the existing CPU-only one-use lifecycle.
RELATIVE_FIT_DIAGNOSTIC_PAYLOADS = ('relative_fit_arrays', 'fit_pass001_arrays', 'fit_pass002_arrays')


def build_relative_path_fit_diagnostic_plan(*, name, source_owners, source_commit=None):
    need(type(name) is str and re.fullmatch(r'NATIVE_RELATIVE_PATH_FIT_DIAGNOSTIC_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'RELATIVE_FIT_DIAGNOSTIC_NAME')
    head = base.git('rev-parse', 'HEAD'); need(source_commit is None or source_commit == head, 'RELATIVE_FIT_DIAGNOSTIC_SOURCE')
    with metadata_only():
        policy = json.loads(base.POLICY.read_text()); work = policy['current_work'][WORK_KEY]
        scope = work['next_bounded_diagnosis']; trial = work['scientific_trial']; sci_gate = policy[base.read(trial['plan'])['stage']]
        data_ref = base.read(trial['plan'])['inputs']['relative_data_plan']; data_gate = policy[base.read(data_ref)['stage']]
        inputs, parents = {}, {}
        for role, gate in (('sci', sci_gate), ('data', data_gate)):
            refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
            refs.update({label + '_' + k: gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
            inputs.update({role + '_' + k: value for k, value in refs.items()})
            parents[role] = {k: role + '_' + k for k in ancestry.PARENT_KEYS}
        docs = {k: base.read(v) for k, v in inputs.items()}
        sci, original = docs['sci_result'], docs['data_result']; sci_plan = docs['sci_plan']; original_plan = docs['data_plan']
        need(sci_gate['plan'] == trial['plan'] and sci.get('complete') is True and sci['model_function'] == RELATIVE_MODEL_FUNCTION
             and sci['counts'] == sci_plan['limits'] and sci['counts']['optimizer_updates'] == 1416
             and original.get('complete') is True and original['kind'] == 'relative_path_fit_data'
             and original['counts'] == original_plan['limits'] and sci['qualification_weights_loaded'] is False,
             'RELATIVE_FIT_DIAGNOSTIC_CLOSED_PARENTS')
        inputs.update(relative_fit_arrays=original['FIT_contrast_arrays'], relative_fit_certificate=original['FIT_target_certificate'],
            relative_fit_statistics=original['FIT_statistics'], task_contract=original['task_contract'],
            relative_full_axis_proof=original['full_axis_proof'], initial_score=sci['initial_score_reused'])
        for index, pass_name in ((1, 'FIT_PASS001'), (2, 'FIT_PASS002')):
            key = 'fit_pass' + str(index).zfill(3)
            pred = sci['FIT_predictions'][pass_name]
            inputs[key + '_arrays'] = pred['arrays']
            inputs[key + '_score'] = base.ref(Path(sci_plan['output_root']) / (pass_name + '_SCORE.json'))
            report = base.read(inputs[key + '_score'])
            need(report == sci['FIT_scores'][pass_name] and report['prediction'] == pred
                 and pred['population_role'] == 'FIT' and pred['model_function'] == RELATIVE_MODEL_FUNCTION
                 and pred['task_contract'] == inputs['task_contract'] and pred['fit_statistics'] == inputs['relative_fit_statistics'],
                 'RELATIVE_FIT_DIAGNOSTIC_PASS_METADATA')
        need(scope['input_targets'] == inputs['relative_fit_arrays'] and scope['input_statistics'] == inputs['relative_fit_statistics']
             and scope['input_forecasts'] == sci['FIT_predictions'], 'RELATIVE_FIT_DIAGNOSTIC_ADOPTED_SCOPE')
        docs.update({k: base.read(value) for k, value in inputs.items() if k not in docs and Path(value['path']).suffix == '.json'})
        parent_metadata_witness(inputs, parents, docs, policy)
        task, cert, statistics, _ = model_owner()._relative_path_model_data(docs['task_contract'], docs['relative_fit_certificate'], docs['relative_fit_statistics'])
        axis = docs['relative_full_axis_proof']
        need((task['rows'], cert['known_rows'], cert['unknown_rows']) == (70579, 67901, 2678)
             and axis['arrays'] == inputs['relative_fit_arrays'] and axis['statistics'] == inputs['relative_fit_statistics']
             and all(sci_plan['inputs'][k] == inputs[k] for k in ('relative_fit_arrays', 'relative_fit_certificate', 'relative_fit_statistics', 'task_contract', 'relative_full_axis_proof')),
             'RELATIVE_FIT_DIAGNOSTIC_FULL_AXIS')
    limits = dict.fromkeys(('model_constructions', 'NN_forwards', 'optimizer_constructions', 'optimizer_updates', 'backward_calls',
        'target_statistics_fits', 'normalization_fits', 'provider_packet_gathers', 'raw_feature_materializations', 'SCORE_rows', 'TEST_rows'), 0)
    limits.update(input_npz_decodes=3, input_rows=70579, known_rows=67901, unknown_rows=2678, forecast_rows=141158, diagnostic_calls=1)
    return {'schema_version': SCHEMA + '_plan', 'kind': 'relative_path_fit_diagnostic', 'name': name, 'stage': name.lower(),
        'source_commit': head, 'source_owners': source_owners, 'inputs': inputs, 'parents': parents,
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'metadata': {'FIT_rows': 70579, 'known_rows': 67901, 'unknown_rows': 2678, 'fit_cutoff_ns': task['fit_cutoff_ns'],
            'issue_ns_sha256': cert['issue_ns_sha256'], 'source_rows_sha256': cert['source_rows_sha256'],
            'common_known_mask_sha256': cert['common_known_mask_sha256']},
        'payload_stat': {k: payload_stat(inputs[k]) for k in RELATIVE_FIT_DIAGNOSTIC_PAYLOADS},
        'execution': dict(EXECUTION), 'max_invocations': 1, 'limits': limits,
        'training_authorized': False, 'scientific_fit_authorized': False, 'target_statistics_authorized': False,
        'input_normalization_refit': False, 'SCORE_read_allowed': False, 'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False}


def inspect_relative_path_fit_diagnostic(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'RELATIVE_FIT_DIAGNOSTIC_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; plan = base.read(binding); root = Path(plan['output_root'])
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == 'relative_path_fit_diagnostic'
         and plan['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_ta_feature_evidence_v1.py', 'tests/test_native_ta_feature_evidence_v1.py'} <= set(plan['source_owners']),
         'RELATIVE_FIT_DIAGNOSTIC_SOURCE_KIND')
    need(root.is_absolute() and root.resolve() == root and root.name == plan['name']
         and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') and not root.exists(), 'RELATIVE_FIT_DIAGNOSTIC_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
         and all(base.sha(base.REPO / k) == value for k, value in plan['source_owners'].items()), 'RELATIVE_FIT_DIAGNOSTIC_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); policy = base.read(pref); validate_gate(policy, plan, binding, admitted=admitted)
    need(policy[plan['stage']].get('target_statistics_authorized') is False, 'RELATIVE_FIT_DIAGNOSTIC_NO_STAT_FIT')
    guard = ancestry.payload_guard({'inputs': plan['inputs'], 'payloads': {k: {'input_key': k} for k in RELATIVE_FIT_DIAGNOSTIC_PAYLOADS}})
    rebuilt = build_relative_path_fit_diagnostic_plan(name=plan['name'], source_owners=plan['source_owners'], source_commit=plan['source_commit'])
    need(plan == rebuilt and not torch.cuda.is_initialized(), 'RELATIVE_FIT_DIAGNOSTIC_CANONICAL_NO_CUDA')
    return plan, binding, pref, guard


def relative_path_fit_diagnostic(plan, binding, root):
    import torch
    from gx1.audit.native_ta_feature_evidence_v1 import relative_path_fit_error_decomposition
    counts = dict.fromkeys(plan['limits'], 0); inputs = plan['inputs']
    cert = base.read(inputs['relative_fit_certificate']); targets = decode_npz(inputs['relative_fit_arrays'], cert['array_headers'])
    counts['input_npz_decodes'] += 1; predictions, headers, metrics = {}, {}, {}
    for index, pass_name in ((1, 'FIT_PASS001'), (2, 'FIT_PASS002')):
        key = 'fit_pass' + str(index).zfill(3); report = base.read(inputs[key + '_score'])
        headers[pass_name] = report['prediction']['array_headers']; metrics[pass_name] = report['metrics']
        predictions[pass_name] = decode_npz(inputs[key + '_arrays'], headers[pass_name]); counts['input_npz_decodes'] += 1
        counts['forecast_rows'] += len(predictions[pass_name]['issue_ns'])
    def no_statistics(*args, **kwargs):
        raise RuntimeError('RELATIVE_FIT_DIAGNOSTIC_STAT_FIT_FORBIDDEN')
    with patch.object(model_owner(), 'fit_relative_path_statistics', no_statistics):
        report = relative_path_fit_error_decomposition(targets=targets, target_certificate=cert,
            fit_task_contract=base.read(inputs['task_contract']), fit_statistics=base.read(inputs['relative_fit_statistics']),
            predictions_by_pass=predictions, prediction_headers_by_pass=headers, reported_fit_metrics=metrics,
            initial_metrics=base.read(inputs['initial_score'])['metrics'], max_rows=plan['metadata']['FIT_rows'],
            provenance={'plan': binding, 'sci_result': inputs['sci_result'], 'data_result': inputs['data_result'],
                        'arrays': {k: inputs[k] for k in RELATIVE_FIT_DIAGNOSTIC_PAYLOADS}, 'no_new_model_or_statistics_fit': True})
    counts.update(input_rows=len(targets['issue_ns']), known_rows=int(targets['contrast_mask'][:, 0].sum()),
        unknown_rows=int((~targets['contrast_mask'][:, 0]).sum()), diagnostic_calls=1)
    need(counts == plan['limits'] and not torch.cuda.is_initialized(), 'RELATIVE_FIT_DIAGNOSTIC_EXACT_COUNTS')
    ref = base.publish_json(root, 'FIT_ERROR_DECOMPOSITION.json', report)
    return {'complete': True, 'kind': 'relative_path_fit_diagnostic', 'counts': counts, 'diagnostic': ref,
        'CUDA_initialized': False, 'scientific_fit_authorized': False, 'target_statistics_fits': 0}


RELATIVE_REVERSE_VARIANT = 'reverse_whole_batches'


def _relative_order_ablation_inputs(inputs, facts, recipe):
    policy = json.loads(base.POLICY.read_text()); work = policy['current_work'][WORK_KEY]
    design = work['next_native_mean_order_ablation']; review = base.read(design['reason']); extra, parents, docs = {}, {}, {}
    for role, node in (('order_reference', work['scientific_trial']), ('order_diagnosis', work['next_bounded_diagnosis'])):
        gate = policy[base.read(node['plan'])['stage']]
        refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
        refs.update({label + '_' + k: gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
        extra.update({role + '_' + k: value for k, value in refs.items()}); parents[role] = {k: role + '_' + k for k in ancestry.PARENT_KEYS}
    docs.update({k: base.read(value) for k, value in extra.items()})
    parent_metadata_witness(extra, parents, docs, policy)
    reference, result = docs['order_reference_plan'], docs['order_reference_result']
    diagnostic, diagnostic_result = docs['order_diagnosis_plan'], docs['order_diagnosis_result']
    need(design['single_change'] == 'reverse_existing_whole_known_FIT_batches' and design['canonical_batch_count'] == 708
         and design['original_reference'] == extra['order_reference_result'] and design['reason'] == work['next_bounded_diagnosis']['comparative_review']
         and reference['kind'] == 'cuda_scientific' and reference['model_function'] == RELATIVE_MODEL_FUNCTION and reference.get('variant') is None
         and reference['recipe'] == recipe and reference['metadata']['model_contract'] == facts['model_contract']
         and reference['source_owners'][MODEL_PATH] == base.sha(base.REPO / MODEL_PATH)
         and result['complete'] is True and result['counts'] == reference['limits'] and result['counts']['optimizer_updates'] == 1416
         and result['qualification_weights_loaded'] is False
         and diagnostic['kind'] == 'relative_path_fit_diagnostic' and diagnostic_result['complete'] is True
         and diagnostic_result['counts'] == diagnostic['limits'] and diagnostic_result['counts']['target_statistics_fits'] == 0
         and diagnostic['inputs']['sci_result'] == extra['order_reference_result']
         and all(reference['inputs'][k] == inputs[k] for k in ('fold_manifest', 'normalization', 'input_binding', 'source_snapshot',
             'relative_fit_arrays', 'relative_fit_certificate', 'relative_fit_statistics', 'task_contract', 'relative_full_axis_proof', 'initial_score')),
         'RELATIVE_REVERSE_ADOPTED_REFERENCE')
    need(all(review[k] == extra['order_diagnosis_' + k] for k in ('plan', 'result', 'claim', 'terminal'))
         and all(review[label + '_backup'] == {k: extra['order_diagnosis_' + label + '_' + k] for k in ('receipt', 'manifest')} for label in ('SOURCE', 'FINAL'))
         and review['diagnostic'] == diagnostic_result['diagnostic'] and review['all_source_policy_input_bookends'] is True,
         'RELATIVE_REVERSE_REASON_CHAIN')
    pairs = {(v['path'], v['sha256']) for label in ('SOURCE', 'FINAL') for v in docs['order_diagnosis_' + label + '_manifest']['files']}
    _qualification_extra(extra, 'order_reference_decomposition', diagnostic_result['diagnostic'], pairs)
    baseline = base.read(extra['order_reference_decomposition'])
    need(baseline['full_rows'] == facts['FIT_rows'] == 70579 and baseline['known_rows'] == facts['known_rows'] == 67901
         and baseline['unknown_rows'] == facts['unknown_rows'] == 2678
         and baseline['issue_ns_sha256'] == facts['FIT_issue_ns_sha256'] and baseline['source_rows_sha256'] == facts['FIT_source_rows_sha256']
         and baseline['common_known_mask_sha256'] == facts['common_known_mask_sha256']
         and baseline['fit_task_contract_sha256'] == facts['model_contract']['task_contract_sha256']
         and baseline['fit_target_certificate_sha256'] == facts['model_contract']['target_certificate_sha256']
         and baseline['fit_statistics_sha256'] == facts['model_contract']['fit_statistics_sha256'], 'RELATIVE_REVERSE_MATCHED_FIT_BASELINE')
    # The later review is policy-pinned and copied into this plan's fresh physical
    # SOURCE, not misrepresented as a member of the original diagnostic FINAL.
    extra['order_reason'] = design['reason']
    return extra


def _relative_reverse_scientific_batch(schedule, active, cursor):
    batch = schedule['batch_rows']; index = schedule['canonical_batch_order'][(cursor - 1) % schedule['batches_per_pass']]
    return index, active[index * batch:min((index + 1) * batch, len(active))]


def _relative_scientific_fit_decomposition(plan, binding, root, target, certificate, statistics, predictions, fit_scores, prediction_refs):
    from gx1.audit.native_ta_feature_evidence_v1 import relative_path_fit_error_decomposition
    def no_statistics(*args, **kwargs): raise RuntimeError('RELATIVE_REVERSE_STAT_FIT_FORBIDDEN')
    with patch.object(model_owner(), 'fit_relative_path_statistics', no_statistics):
        report = relative_path_fit_error_decomposition(targets=target, target_certificate=certificate,
            fit_task_contract=base.read(plan['inputs']['task_contract']), fit_statistics=statistics,
            predictions_by_pass=predictions, prediction_headers_by_pass={name: value['array_headers'] for name, value in prediction_refs.items()},
            reported_fit_metrics={name: value['metrics'] for name, value in fit_scores.items()},
            initial_metrics=base.read(plan['inputs']['initial_score'])['metrics'], max_rows=plan['metadata']['FIT_rows'],
            provenance={'plan': binding, 'variant': RELATIVE_REVERSE_VARIANT, 'reference_decomposition': plan['inputs']['order_reference_decomposition'],
                'reason': plan['inputs']['order_reason'], 'no_extra_forward_or_payload_decode_or_statistics_fit': True})
    reference = base.read(plan['inputs']['order_reference_decomposition'])
    need(all(report[key] == reference[key] for key in ('full_rows', 'known_rows', 'unknown_rows', 'issue_ns_sha256',
         'source_rows_sha256', 'common_known_mask_sha256', 'fit_task_contract_sha256', 'fit_target_certificate_sha256', 'fit_statistics_sha256')),
         'RELATIVE_REVERSE_DECOMPOSITION_POPULATION_MATCH')
    fields = ('raw_MSE', 'normalized_MSE', 'bias_squared', 'prediction_centered_variance', 'covariance_benefit_2Cov')
    comparison = {name: {'equal_mean_normalized_MSE': current['equal_mean_normalized_MSE'] - reference['passes'][name]['equal_mean_normalized_MSE'],
        'targets': {target_name: {field: cell[field] - reference['passes'][name]['targets'][target_name][field] for field in fields}
                    for target_name, cell in current['targets'].items()}} for name, current in report['passes'].items()}
    return base.publish_json(root, 'FIT_ERROR_DECOMPOSITION.json', {'schema_version': SCHEMA + '_whole_batch_reverse_FIT_comparison',
        'decomposition': report, 'reference_decomposition': plan['inputs']['order_reference_decomposition'], 'reverse_minus_reference': comparison,
        'scope': 'same fixed FIT targets/mask/statistics; descriptive order comparison, no forecast correction or causal attribution'})


# Original FIT target observability/geometry only; no new targets or model work.
def build_fit_mtf_target_audit_plan(*, name, source_owners, source_commit=None):
    need(type(name) is str and re.fullmatch(r'FIT_MTF_TARGET_AUDIT_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'FIT_MTF_AUDIT_NAME')
    head = base.git('rev-parse', 'HEAD'); need(source_commit is None or source_commit == head, 'FIT_MTF_AUDIT_SOURCE')
    with metadata_only():
        policy = json.loads(base.POLICY.read_text()); inputs, parents, documents, _ = _relative_fit_inputs(policy)
        scope = policy['current_work'][WORK_KEY]['next_FIT_MTF_target_audit']
        need(scope['inputs'] == {'original_FIT_arrays': inputs['fit_arrays'], 'original_FIT_certificate': inputs['fit_certificate'],
             'original_model_schema': inputs['source_schema']} and scope['fixed_timeframes'] == ['M5', 'M15', 'H1', 'H4', 'D1']
             and scope['full_FIT_rows'] == 70579 and scope['source_array_keys'] == list(RELATIVE_SOURCE_KEYS), 'FIT_MTF_AUDIT_EXACT_SCOPE')
        inputs['coverage'] = documents[parents['events']['result']]['coverage']
        documents['coverage'] = base.read(inputs['coverage'])
        parent_metadata_witness(inputs, parents, documents, policy)
        cert = documents['fit_certificate']; headers = cert['array_headers']
    limits = dict.fromkeys(('model_constructions', 'NN_forwards', 'optimizer_constructions', 'optimizer_updates', 'backward_calls',
        'target_statistics_fits', 'normalization_fits', 'provider_packet_gathers', 'raw_feature_materializations', 'SCORE_rows', 'TEST_rows'), 0)
    limits.update(input_npz_decodes=1, source_arrays_decoded=12, input_rows=70579, timeframes=5, diagnostic_calls=1)
    return {'schema_version': SCHEMA + '_plan', 'kind': 'fit_mtf_target_audit', 'name': name, 'stage': name.lower(),
        'source_commit': head, 'source_owners': source_owners, 'inputs': inputs, 'parents': parents,
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'metadata': {'FIT_rows': cert['rows'], 'fit_cutoff_ns': cert['upper_ns'], 'issue_ns_sha256': cert['issue_ns_sha256'],
            'source_rows_sha256': cert['source_rows_sha256'], 'source_array_keys': list(RELATIVE_SOURCE_KEYS),
            'source_member_count': len(headers), 'source_decoded_bytes': sum(int(np.prod(headers[k]['shape'])) * np.dtype(headers[k]['dtype']).itemsize for k in RELATIVE_SOURCE_KEYS)},
        'timeframes': scope['fixed_timeframes'], 'path_summary_quantiles': SCI_QUANTILES,
        'payload_stat': {'fit_arrays': payload_stat(inputs['fit_arrays'])}, 'execution': dict(EXECUTION), 'max_invocations': 1, 'limits': limits,
        'training_authorized': False, 'scientific_fit_authorized': False, 'target_statistics_authorized': False,
        'input_normalization_refit': False, 'SCORE_read_allowed': False, 'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False}


def inspect_fit_mtf_target_audit(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'FIT_MTF_AUDIT_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; plan = base.read(binding); root = Path(plan['output_root'])
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == 'fit_mtf_target_audit'
         and plan['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_ta_feature_evidence_v1.py', 'tests/test_native_ta_feature_evidence_v1.py'} <= set(plan['source_owners']), 'FIT_MTF_AUDIT_SOURCE_KIND')
    need(root.is_absolute() and root.resolve() == root and root.name == plan['name']
         and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') and not root.exists(), 'FIT_MTF_AUDIT_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'} and all(base.sha(base.REPO / key) == value for key, value in plan['source_owners'].items()), 'FIT_MTF_AUDIT_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); policy = base.read(pref); validate_gate(policy, plan, binding, admitted=admitted)
    need(policy[plan['stage']].get('target_statistics_authorized') is False, 'FIT_MTF_AUDIT_NO_STAT_FIT')
    guard = ancestry.payload_guard({'inputs': plan['inputs'], 'payloads': {'fit_arrays': {'input_key': 'fit_arrays'}}})
    rebuilt = build_fit_mtf_target_audit_plan(name=plan['name'], source_owners=plan['source_owners'], source_commit=plan['source_commit'])
    need(plan == rebuilt and not torch.cuda.is_initialized(), 'FIT_MTF_AUDIT_CANONICAL_NO_CUDA')
    return plan, binding, pref, guard


def fit_mtf_target_audit(plan, binding, root):
    import torch
    from gx1.audit.native_ta_feature_evidence_v1 import review_fit_mtf_path_geometry
    inputs = plan['inputs']; cert = base.read(inputs['fit_certificate']); headers = cert['array_headers']
    need(base.ref(inputs['fit_arrays']['path']) == inputs['fit_arrays'], 'FIT_MTF_AUDIT_ARCHIVE_SHA')
    with np.load(inputs['fit_arrays']['path'], allow_pickle=False) as archive:
        need(len(archive.files) == len(headers) and set(archive.files) == set(headers), 'FIT_MTF_AUDIT_ARCHIVE_INVENTORY')
        arrays = {key: archive[key] for key in RELATIVE_SOURCE_KEYS}
    for key, array in arrays.items():
        header = headers[key]
        need(not array.dtype.hasobject and array.dtype.str == header['dtype'] and list(array.shape) == header['shape']
             and base.digest(array) == header['sha256'], 'FIT_MTF_AUDIT_VIEW_BYTES:' + key)
    def no_statistics(*args, **kwargs): raise RuntimeError('FIT_MTF_AUDIT_STAT_FIT_FORBIDDEN')
    with patch.object(model_owner(), 'fit_relative_path_statistics', no_statistics):
        report = review_fit_mtf_path_geometry(source_arrays=arrays, source_certificate=cert,
            source_schema=base.read(inputs['source_schema']), coverage=base.read(inputs['coverage']),
            path_summary_quantiles=plan['path_summary_quantiles'], max_rows=plan['metadata']['FIT_rows'],
            provenance={'plan': binding, 'events_result': inputs['events_result'], 'source_arrays': inputs['fit_arrays'],
                'source_certificate': inputs['fit_certificate'], 'source_schema': inputs['source_schema'], 'coverage': inputs['coverage']})
    need(report['full_rows'] == len(arrays['issue_ns']) and report['timeframes'] == plan['timeframes']
         and all(report[key] == 0 for key in ('target_statistics_fits', 'model_constructions', 'NN_forwards', 'optimizer_updates', 'SCORE_rows', 'TEST_rows', 'new_target_materializations')),
         'FIT_MTF_AUDIT_PURE_SCOPE')
    counts = dict.fromkeys(plan['limits'], 0)
    counts.update(input_npz_decodes=1, source_arrays_decoded=len(arrays), input_rows=len(arrays['issue_ns']), timeframes=len(report['timeframes']), diagnostic_calls=1)
    need(counts == plan['limits'] and not torch.cuda.is_initialized(), 'FIT_MTF_AUDIT_EXACT_COUNTS_NO_CUDA')
    diagnostic = base.publish_json(root, 'FIT_MTF_TARGET_AUDIT.json', report)
    return {'complete': True, 'kind': 'fit_mtf_target_audit', 'counts': counts, 'diagnostic': diagnostic,
        'CUDA_initialized': False, 'scientific_fit_authorized': False, 'target_statistics_fits': 0}


# One own H4 target/prior producer; no new model or input-normalization work.
H4_PREFERENCE_TARGET_KEYS = ('issue_ns', 'source_rows', 'preference_class', 'preference_mask', 'preference_available_ns')


def build_h4_preference_fit_data_plan(*, name, source_owners, source_commit=None):
    from gx1.audit.native_ta_feature_evidence_v1 import h4_preference_fit_contract
    need(type(name) is str and re.fullmatch(r'H4_PREFERENCE_FIT_DATA_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'H4_DATA_NAME')
    head = base.git('rev-parse', 'HEAD'); need(source_commit is None or source_commit == head, 'H4_DATA_SOURCE')
    with metadata_only():
        policy = json.loads(base.POLICY.read_text()); work = policy['current_work'][WORK_KEY]
        inputs, parents, documents, _ = _relative_fit_inputs(policy)
        node = work['next_FIT_MTF_target_audit']; gate = policy[base.read(node['plan'])['stage']]
        refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
        refs.update({label + '_' + k: gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
        parents['audit'] = {k: 'audit_' + k for k in ancestry.PARENT_KEYS}; inputs.update({'audit_' + k: value for k, value in refs.items()})
        documents.update({'audit_' + k: base.read(value) for k, value in refs.items()})
        result = documents['audit_result']; inputs['audit_diagnostic'] = result['diagnostic']
        inputs['coverage'] = documents['events_result']['coverage']
        documents.update({k: base.read(inputs[k]) for k in ('audit_diagnostic', 'coverage')})
        parent_metadata_witness(inputs, parents, documents, policy)
        audit, audited_h4 = documents['audit_diagnostic'], documents['audit_diagnostic']['per_timeframe']['H4']
        design_ref = work['next_H4_conservative_preference_candidate']['design']; design = base.read(design_ref)
        reason_ref = work['next_H4_conservative_preference_candidate']['reason']; reason = base.read(reason_ref)
        need(design['schema_version'] == 'gx1_h4_conservative_bound_preference_design_v1'
             and design['reason'] == reason_ref == node['review'] and all(reason[k] == refs[k] for k in ('plan', 'claim', 'result', 'terminal'))
             and reason['diagnostic'] == inputs['audit_diagnostic'] and result['complete'] is True and result['kind'] == 'fit_mtf_target_audit'
             and result['counts'] == documents['audit_plan']['limits'] and result['counts']['NN_forwards'] == result['counts']['target_statistics_fits'] == 0
             and audit['full_rows'] == design['task']['full_axis'] == 70579
             and audited_h4['known_rows'] == design['task']['known'] == 60215 and audited_h4['unknown_rows'] == 10364
             and audited_h4['source_coordinate_columns'] == [22, 23, 24, 25, 26, 27]
             and design['task']['classes'] == ['UP', 'DOWN', 'UNRESOLVED']
             and design['task']['own_FIT_prior_counts'] == [audited_h4['hindsight_geometry']['UP']['count'], audited_h4['hindsight_geometry']['DOWN']['count'],
                 audited_h4['hindsight_geometry']['tie']['count'] + audited_h4['hindsight_geometry']['disagreement']['count']] == [15176, 15959, 29080]
             and all(audit['source_refs'][a] == inputs[b] for a, b in (('source_arrays', 'fit_arrays'), ('source_certificate', 'fit_certificate'), ('source_schema', 'source_schema'), ('coverage', 'coverage'))),
             'H4_DATA_ADOPTED_DESIGN_AUDIT')
        inputs.update(design=design_ref, reason=reason_ref)
        cert = documents['fit_certificate']
        task = h4_preference_fit_contract(source_certificate=cert, source_certificate_ref=inputs['fit_certificate'],
            source_schema=documents['source_schema'], source_schema_ref=inputs['source_schema'], fit_cutoff_ns=cert['upper_ns'],
            expected_class_counts=design['task']['own_FIT_prior_counts'], design_ref=design_ref)
    zero = ('model_constructions', 'NN_forwards', 'optimizer_constructions', 'optimizer_updates', 'backward_calls',
        'normalization_fits', 'provider_packet_gathers', 'raw_feature_materializations', 'SCORE_rows', 'TEST_rows')
    limits = dict.fromkeys(zero, 0); limits.update(input_npz_decodes=1, source_arrays_decoded=12, input_rows=70579,
        known_rows=60215, unknown_rows=10364, target_projections=1, class_prior_fits=1, target_statistics_fits=1,
        output_npz_prepublication_validations=1, output_npz_writes=1, output_npz_readbacks=1)
    return {'schema_version': SCHEMA + '_plan', 'kind': 'h4_preference_fit_data', 'name': name, 'stage': name.lower(),
        'source_commit': head, 'source_owners': source_owners, 'inputs': inputs, 'parents': parents, 'task_contract': task,
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'metadata': {'FIT_rows': cert['rows'], 'known_rows': 60215, 'unknown_rows': 10364, 'class_counts': [15176, 15959, 29080],
            'fit_cutoff_ns': cert['upper_ns'], 'issue_ns_sha256': cert['issue_ns_sha256'], 'source_rows_sha256': cert['source_rows_sha256'],
            'common_known_mask_sha256': audited_h4['known_mask_sha256'], 'source_array_keys': list(RELATIVE_SOURCE_KEYS)},
        'payload_stat': {'fit_arrays': payload_stat(inputs['fit_arrays'])}, 'execution': dict(EXECUTION), 'max_invocations': 1, 'limits': limits,
        'training_authorized': False, 'scientific_fit_authorized': False, 'class_prior_fit_authorized': True, 'target_statistics_authorized': True,
        'input_normalization_refit': False, 'SCORE_read_allowed': False, 'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False,
        'Entry_Exit_broker_orders_spending_promotion_authority': False}


def inspect_h4_preference_fit_data(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'H4_DATA_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; plan = base.read(binding); root = Path(plan['output_root'])
    need(plan['schema_version'] == SCHEMA + '_plan' and plan['kind'] == 'h4_preference_fit_data'
         and plan['source_commit'] == base.git('rev-parse', 'HEAD')
         and {SELF_PATH, SELF_TEST, MODEL_PATH, 'gx1/audit/native_ta_feature_evidence_v1.py', 'tests/test_native_ta_feature_evidence_v1.py'} <= set(plan['source_owners']), 'H4_DATA_SOURCE_KIND')
    need(root.is_absolute() and root.resolve() == root and root.name == plan['name']
         and root.parent == Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') and not root.exists(), 'H4_DATA_FRESH_OUTPUT')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'} and all(base.sha(base.REPO / key) == value for key, value in plan['source_owners'].items()), 'H4_DATA_FROZEN_SOURCE')
    pref = base.ref(base.POLICY); policy = base.read(pref); validate_gate(policy, plan, binding, admitted=admitted)
    need(all(policy[plan['stage']].get(key) is admitted for key in ('class_prior_fit_authorized', 'target_statistics_authorized')), 'H4_DATA_EXACT_PRIOR_GATE')
    inputs = dict(plan['inputs']); inputs['own_h4_targets'] = {'path': str(root / 'FIT_H4_PREFERENCE_TARGETS.npz')}
    guard = ancestry.payload_guard({'inputs': inputs, 'payloads': {key: {'input_key': key} for key in ('fit_arrays', 'own_h4_targets')}})
    rebuilt = build_h4_preference_fit_data_plan(name=plan['name'], source_owners=plan['source_owners'], source_commit=plan['source_commit'])
    need(plan == rebuilt and not torch.cuda.is_initialized(), 'H4_DATA_CANONICAL_NO_CUDA')
    return plan, binding, pref, guard


def h4_preference_fit_data(plan, binding, root):
    import hashlib, torch
    from gx1.audit.native_ta_feature_evidence_v1 import project_h4_preference_fit_targets, fit_h4_preference_class_prior
    counts = dict.fromkeys(plan['limits'], 0); inputs = plan['inputs']; cert = base.read(inputs['fit_certificate'])
    need(base.ref(inputs['fit_arrays']['path']) == inputs['fit_arrays'], 'H4_DATA_ARCHIVE_SHA')
    with np.load(inputs['fit_arrays']['path'], allow_pickle=False) as archive:
        need(len(archive.files) == len(cert['array_headers']) and set(archive.files) == set(cert['array_headers']), 'H4_DATA_ARCHIVE_INVENTORY')
        source = {key: archive[key] for key in RELATIVE_SOURCE_KEYS}
    for key, array in source.items():
        header = cert['array_headers'][key]
        need(not array.dtype.hasobject and array.dtype.str == header['dtype'] and list(array.shape) == header['shape'] and base.digest(array) == header['sha256'], 'H4_DATA_SOURCE_VIEW:' + key)
    counts['input_npz_decodes'] += 1; counts['source_arrays_decoded'] += len(source)
    targets, target_cert = project_h4_preference_fit_targets(source_arrays=source, source_certificate=cert,
        source_schema=base.read(inputs['source_schema']), task_contract=plan['task_contract'], max_rows=plan['metadata']['FIT_rows'])
    counts['target_projections'] += 1; counts['input_rows'] = len(targets['issue_ns'])
    need(set(targets) == set(H4_PREFERENCE_TARGET_KEYS) and targets['preference_class'].dtype == np.int64
         and targets['preference_mask'].dtype == np.bool_ and targets['preference_available_ns'].dtype == np.int64
         and all(targets[key].shape == (counts['input_rows'],) for key in H4_PREFERENCE_TARGET_KEYS), 'H4_DATA_TARGET_ARRAYS')
    counts['known_rows'] = int(targets['preference_mask'].sum()); counts['unknown_rows'] = counts['input_rows'] - counts['known_rows']
    need(all(counts[key] == plan['limits'][key] for key in ('input_rows', 'known_rows', 'unknown_rows'))
         and target_cert['class_counts'] == plan['metadata']['class_counts']
         and base.digest(targets['preference_mask']) == plan['metadata']['common_known_mask_sha256'], 'H4_DATA_ACTUAL_POPULATION_BEFORE_PRIOR')
    task_ref = base.publish_json(root, 'TASK_CONTRACT.json', plan['task_contract'])
    prior = fit_h4_preference_class_prior(targets=targets, target_certificate=target_cert, task_contract=plan['task_contract'], task_contract_ref=task_ref, max_rows=plan['metadata']['FIT_rows'])
    counts['class_prior_fits'] += 1; counts['target_statistics_fits'] += 1
    need(prior['class_counts'] == target_cert['class_counts'], 'H4_DATA_OWN_PRIOR_COUNTS')
    prediction = _publish_qualification_npz(root, 'FIT_H4_PREFERENCE_TARGETS.npz', targets)
    counts['output_npz_prepublication_validations'] += 1; counts['output_npz_writes'] += 1; counts['output_npz_readbacks'] += 1
    need(prediction['array_headers'] == target_cert['array_headers'], 'H4_DATA_PUBLISHED_HEADERS')
    cert_ref = base.publish_json(root, 'FIT_H4_PREFERENCE_CERTIFICATE.json', target_cert)
    prior_ref = base.publish_json(root, 'FIT_H4_CLASS_PRIOR.json', prior)
    proof = {'schema_version': SCHEMA + '_h4_preference_full_axis_proof', 'plan': binding,
        'source_arrays': inputs['fit_arrays'], 'source_certificate': inputs['fit_certificate'], 'source_schema': inputs['source_schema'],
        'design': inputs['design'], 'audit_diagnostic': inputs['audit_diagnostic'], 'arrays': prediction['arrays'],
        'task_contract': task_ref, 'target_certificate': cert_ref, 'class_prior': prior_ref,
        **{key: plan['metadata'][key] for key in ('FIT_rows', 'known_rows', 'unknown_rows', 'class_counts', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256', 'common_known_mask_sha256')},
        'input_normalization_refit': False, 'SCORE_payloads_decoded': 0, 'model_constructions': 0, 'NN_forwards': 0}
    proof['contract_sha256'] = hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    proof_ref = base.publish_json(root, 'FULL_AXIS_PROOF.json', proof)
    need(counts == plan['limits'] and not torch.cuda.is_initialized(), 'H4_DATA_EXACT_COUNTS_NO_CUDA')
    return {'complete': True, 'kind': 'h4_preference_fit_data', 'counts': counts, 'FIT_preference_arrays': prediction['arrays'],
        'task_contract': task_ref, 'FIT_target_certificate': cert_ref, 'FIT_class_prior': prior_ref, 'full_axis_proof': proof_ref,
        'input_normalization_refit': False, 'SCORE_payloads_decoded': 0, 'TEST_payloads_decoded': 0, 'CUDA_initialized': False,
        'NN_model_authority': False, 'scientific_fit_authorized': False}


H4_MODEL_FUNCTION = 'native_h4_conservative_preference'
H4_QUALIFICATION_PAYLOADS = ('feature_archive', 'state_fit_arrays', 'h4_fit_arrays')
H4_QUALIFICATION_DATA_REFS = ('task_contract', 'h4_fit_certificate', 'h4_fit_class_prior', 'h4_full_axis_proof')


def h4_qualification_inputs():
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    policy = json.loads(base.POLICY.read_text()); node = policy['current_work'][WORK_KEY]['next_H4_conservative_preference_candidate']
    outputs = node['qualified_data_outputs']; proof = base.read(outputs['full_axis_proof'])
    need(node['data_qualified'] is True and node['class_prior_qualified'] is True and proof['plan'] == node['data_plan']
         and proof['design'] == node['design'], 'H4_QUALIFIED_DATA')
    nodes = {'features': policy['current_work']['twelve_point_research']['jobs']['STUDY_F1_TCN_FEATURES_001'],
             'h4_data': policy[base.read(proof['plan'])['stage']]}
    inputs, parents, results = {}, {}, {}
    for role, value in nodes.items():
        terminal = base.read(value['terminal']); gate = policy[base.read(terminal['plan'])['stage']]
        refs = {k: terminal[k] for k in ('plan', 'claim', 'result')}
        refs.update(terminal=value['terminal'], **{'FINAL_' + k: gate['FINAL_backup'][k] for k in ('receipt', 'manifest')})
        parents[role] = {k: role + '_' + k for k in refs}; inputs.update({role + '_' + k: v for k, v in refs.items()})
        inputs.update({role + '_SOURCE_' + k: v for k, v in gate['SOURCE_backup'].items()}); results[role] = base.read(refs['result'])
    need(inputs['h4_data_plan'] == proof['plan'] and all(results['h4_data'][k] == v for k, v in outputs.items()), 'H4_DATA_OUTPUTS')
    inputs['fold_manifest'] = results['features']['identity']['inputs']['old_fold_manifest']; fold = base.read(inputs['fold_manifest'])
    inputs.update(normalization=fold['normalization'], input_binding=fold['input_binding_ref'], source_snapshot=fold['source_snapshot'],
        state_fit_arrays=fold['fit']['arrays'], state_fit_certificate=fold['fit']['certificate'], design=node['design'],
        h4_fit_arrays=outputs['FIT_preference_arrays'], task_contract=outputs['task_contract'], h4_fit_certificate=outputs['FIT_target_certificate'],
        h4_fit_class_prior=outputs['FIT_class_prior'], h4_full_axis_proof=outputs['full_axis_proof'])
    inputs['feature_archive'] = base.read(inputs['source_snapshot'])['archive']
    inputs['procedure'] = {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}; procedure = base.read(inputs['procedure'])
    return {'inputs': inputs, 'parents': parents, 'architecture': procedure['architecture'], 'seed': procedure['recipe']['seed']}


def h4_qualification_metadata(inputs, parents, architecture):
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    need(set(parents) == {'features', 'h4_data'} and not {'fit_prior', 'fit_active_rows', 'relative_fit_arrays', 'relative_fit_statistics',
         'conditional_fit_arrays', 'conditional_fit_certificate'} & set(inputs), 'H4_OWN_INPUT_ROLES')
    need(inputs['procedure'] == {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}, 'H4_NATIVE_RECIPE')
    docs = {k: base.read(v) for k, v in inputs.items() if Path(v['path']).suffix == '.json'}
    checked = data.metadata(inputs['fold_manifest']); fold, norm = checked['manifest_value'], checked['normalization']; fit = fold['fit']
    task, cert, prior, proof = (docs[k] for k in H4_QUALIFICATION_DATA_REFS)
    binding = docs['input_binding']
    need(fold['fold_id'] == 'F1' and fold['source_snapshot'] == inputs['source_snapshot'] and fold['normalization'] == inputs['normalization']
         and fold['input_binding_ref'] == inputs['input_binding'] and fold['input_binding'] == binding
         and fit['arrays'] == inputs['state_fit_arrays'] and fit['certificate'] == inputs['state_fit_certificate']
         and docs['source_snapshot']['archive'] == inputs['feature_archive'] and architecture == docs['procedure']['architecture'], 'H4_FULL_NATIVE_INPUTS')
    need(proof['plan'] == inputs[parents['h4_data']['plan']] and proof['arrays'] == inputs['h4_fit_arrays']
         and proof['task_contract'] == prior['task_contract'] == inputs['task_contract'] and proof['target_certificate'] == inputs['h4_fit_certificate']
         and proof['class_prior'] == inputs['h4_fit_class_prior'] and proof['design'] == task['design_ref'] == inputs['design']
         and proof['FIT_rows'] == task['rows'] == cert['rows'] == prior['rows'] == fit['rows'] == 70579
         and proof['known_rows'] == cert['known_rows'] == prior['known_rows'] == 60215
         and proof['unknown_rows'] == cert['unknown_rows'] == prior['unknown_rows'] == 10364
         and proof['class_counts'] == cert['class_counts'] == prior['class_counts'] == [15176, 15959, 29080]
         and proof['issue_ns_sha256'] == task['issue_ns_sha256'] == fit['issue_ns_sha256']
         and proof['source_rows_sha256'] == task['source_rows_sha256'] == fit['source_rows_sha256']
         and proof['fit_cutoff_ns'] == task['fit_cutoff_ns'] == fit['upper_ns'] == 1640995200000000000
         and proof['common_known_mask_sha256'] == cert['common_known_mask_sha256'] == prior['common_known_mask_sha256']
         and proof['input_normalization_refit'] is False, 'H4_FULL_AXIS_PRIOR_IDENTITY')
    parent_metadata_witness(inputs, parents, docs, json.loads(base.POLICY.read_text()))
    spec = model_owner().h4_preference_model_contract(input_normalization=norm, input_binding=binding, architecture=architecture,
        task_contract=task, target_certificate=cert, fit_class_prior=prior)
    batch = fit['geometry']['batch_rows']
    need(type(batch) is int and batch == base.BATCH_ROWS == docs['procedure']['recipe']['train_batch_rows'] == 96, 'H4_NATIVE_BATCH')
    return {'model_contract': spec, 'normalization_contract_sha256': norm['contract_sha256'], 'input_binding_contract_sha256': binding['contract_sha256'],
        'FIT_rows': fit['rows'], 'known_rows': cert['known_rows'], 'unknown_rows': cert['unknown_rows'], 'class_counts': cert['class_counts'],
        'FIT_issue_ns_sha256': task['issue_ns_sha256'], 'FIT_source_rows_sha256': task['source_rows_sha256'],
        'common_known_mask_sha256': cert['common_known_mask_sha256'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'reference_seed': docs['procedure']['recipe']['seed'], 'forward_batch_rows': [1, batch]}


def build_h4_qualification_plan(*, name, role, source_owners, runtime, parent=None):
    return build_relative_qualification_plan(name=name, role=role, source_owners=source_owners, runtime=runtime, parent=parent, model_function=H4_MODEL_FUNCTION)


def _h4_prepare(plan):
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='fit')
    cert, prior = (base.read(plan['inputs'][k]) for k in ('h4_fit_certificate', 'h4_fit_class_prior'))
    target = decode_npz(plan['inputs']['h4_fit_arrays'], cert['array_headers'])
    mask, label, available = (target[k] for k in ('preference_mask', 'preference_class', 'preference_available_ns'))
    need(np.array_equal(target['issue_ns'], ctx['truth']['issue_ns']) and np.array_equal(target['source_rows'], ctx['source_rows'])
         and ctx['rows'] == cert['rows'] and ctx['provider'].input_binding(ctx['normalization']) == ctx['input_binding']
         and mask.dtype == np.bool_ and label.dtype == available.dtype == np.int64
         and mask.shape == label.shape == available.shape == (ctx['rows'],), 'H4_ACTUAL_FULL_INPUT_TARGET_JOIN')
    active = np.flatnonzero(mask).astype(np.int64)
    need(len(active) == cert['known_rows'] and ctx['rows'] - len(active) == cert['unknown_rows']
         and np.all(label[~mask] == -1) and np.all((label[mask] >= 0) & (label[mask] < 3))
         and np.bincount(label[mask], minlength=3).tolist() == cert['class_counts']
         and np.array_equal(available, np.where(mask, target['issue_ns'] + 240 * 60_000_000_000, -1))
         and np.all(available[mask] < cert['fit_cutoff_ns'])
         and all(base.digest(value) == cert[key] for key, value in (('common_known_mask_sha256', mask), ('active_FIT_rows_sha256', active),
             ('active_FIT_issue_ns_sha256', target['issue_ns'][active]), ('active_FIT_source_rows_sha256', target['source_rows'][active]))), 'H4_OWN_KNOWN_CLASS_SAMPLER')
    return ctx, target, cert, prior, active


def _h4_qualification_model(plan):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    began = time.monotonic(); ctx, target, cert, prior, active = _h4_prepare(plan); procedure = base.read(plan['inputs']['procedure'])
    runtime = core.future_cuda_seed_and_runtime({'recipe': procedure['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    model = model_owner().build_h4_preference_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'], architecture=plan['architecture'],
        task_contract=base.read(plan['inputs']['task_contract']), target_certificate=cert, fit_class_prior=prior, device=torch.device('cuda:0'))
    need(model.research_objective == plan['metadata']['model_contract'] and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'H4_ACTUAL_MODEL')
    return model, ctx, target, cert, prior, active, runtime, time.monotonic() - began


def _h4_qualification_forward(model, features):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    device = next(model.parameters()).device
    with torch.autocast(device_type=device.type, enabled=False), body.model_finite_check_scope('grouped'):
        output = model(**{k: v.to(device) for k, v in features.items()})
    z, valid = output['h4_preference_logits'], output['h4_preference_prediction_valid']
    need(z.dtype == torch.float32 and z.shape == (len(features['seq_x']), 3) and bool(torch.isfinite(z).all())
         and valid.dtype == torch.bool and valid.shape == (len(z), 1) and bool(valid.all()), 'H4_FP32_VALID_THREE_LOGITS')
    return output


def h4_qualification_initial(plan, binding, root):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit.native_ta_feature_evidence_v1 import h4_preference_score_sums
    model, ctx, target, cert, prior, active, runtime, setup = _h4_qualification_model(plan)
    before, outside = cuda_state(model), _qualification_outside(model); spec = model.research_objective
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    n, batch = ctx['rows'], plan['metadata']['forward_batch_rows'][1]; logits = np.empty((n, 3), np.float32); valid = np.empty((n, 1), bool); records = []
    try:
        model.eval()
        with torch.inference_mode():
            expected = torch.tensor(spec['initial_logits_float32'], dtype=torch.float32, device=next(model.parameters()).device)
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); packet = data.packet(ctx, take)
                output = _h4_qualification_forward(model, packet['features']); counts['provider_packet_gathers'] += 1
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take); z = output['h4_preference_logits']
                need(torch.equal(z, expected.expand_as(z)), 'H4_INITIAL_FULL_AXIS_ENCODED_LOG_PRIOR')
                logits[take] = z.cpu().numpy(); valid[take] = output['h4_preference_prediction_valid'].cpu().numpy()
                records.append({'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
                    'logits_sha256': base.digest(logits[take]), 'valid_sha256': base.digest(valid[take])})
    finally:
        for name, module in model.named_modules(): module.training = before['modes'][name]
    metrics = h4_preference_score_sums(logits=logits, prediction_valid=valid, target_class=target['preference_class'], target_known=target['preference_mask'], class_prior=prior)
    need(metrics['known_valid_rows'] == len(active) == cert['known_rows'] and metrics['unknown_rows'] == n - len(active)
         and metrics['prediction_valid_rows'] == n and counts['forward_rows'] == n and counts['NN_forwards'] == plan['limits']['NN_forwards']
         and before == cuda_state(model) and outside == _qualification_outside(model), 'H4_INITIAL_COUNTS_SCORE_NONMUTATION')
    prediction = _publish_qualification_npz(root, 'INITIAL_H4_LOGITS.npz', {'h4_preference_logits': logits, 'h4_preference_prediction_valid': valid,
        'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']})
    refs = {k: plan['inputs'][k] for k in H4_QUALIFICATION_DATA_REFS}
    axis = {'FIT_rows': n, 'known_rows': len(active), 'unknown_rows': n-len(active), 'class_counts': cert['class_counts'],
        'FIT_issue_ns_sha256': base.digest(target['issue_ns']), 'FIT_source_rows_sha256': base.digest(target['source_rows']),
        'common_known_mask_sha256': base.digest(target['preference_mask'])}
    score = base.publish_json(root, 'INITIAL_SCORE.json', {**axis, **refs, 'metrics': metrics, 'prediction': prediction, 'batches': records, 'encoded_log_prior_F32_bit_exact': True})
    names = [name for name, _ in model.trainable_named_parameters()]
    capsule = {'schema_version': SCHEMA+'_h4_factory_checkpoint', 'plan': binding, 'model_function': H4_MODEL_FUNCTION, 'model_contract': spec,
        'model_state': model.state_dict(), 'rng_state': core.training_rng(), 'named_modes': before['modes'], 'trainable_parameter_names': names,
        'optimizer_state': None, 'scheduler_state': None, 'optimizer_updates': 0, 'normalization': plan['inputs']['normalization'], **axis, **refs,
        'authority': 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    checkpoint = core.publish_checkpoint(root/'INITIAL.pt', capsule); counts['checkpoint_writes'] += 1
    saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=True); counts['checkpoint_readbacks'] += 1
    need(core.state_sha(saved) == core.state_sha(capsule), 'H4_INITIAL_DISK_FULL_TREE')
    model.load_state_dict(saved['model_state'], strict=True); counts['model_restores'] += 1
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'H4_INITIAL_STRICT_RESTORE_NONMUTATION')
    factory = base.publish_json(root, 'FACTORY_REFERENCE.json', {'model_function': H4_MODEL_FUNCTION, 'model_contract': spec, 'factory_state': before,
        'outside': outside, 'optimizer_parameter_names': names, **axis, **refs, 'initial_score': score, 'initial_checkpoint': checkpoint, 'initial_only': True})
    need(counts == plan['limits'], 'H4_INITIAL_ACTUAL_COUNTS')
    return {'complete': True, 'model_function': H4_MODEL_FUNCTION, 'metadata_identity': plan['metadata'], 'counts': counts,
        'factory_reference': factory, 'initial_score': score, 'initial_logits': prediction, 'initial_checkpoint': checkpoint,
        'encoded_log_prior_bit_exact': True, 'whole_state_before': before, 'whole_state_after': cuda_state(model), 'setup_seconds': setup,
        'model_fits': 0, 'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0}


def _h4_qualification_step(model, optimizer, ctx, target, take, recipe, logical_index, canonical_batch):
    import torch
    optimizer.zero_grad(set_to_none=True); packet = data.packet(ctx, take); output = _h4_qualification_forward(model, packet['features'])
    z = output['h4_preference_logits']; valid = output['h4_preference_prediction_valid']
    prediction_sha, valid_sha = base.digest(z.detach().cpu().numpy()), base.digest(valid.detach().cpu().numpy())
    y = torch.as_tensor(target['preference_class'][take], device=z.device); mask = torch.as_tensor(target['preference_mask'][take], device=z.device)
    metric = model_owner().masked_h4_preference_cross_entropy(z, y, mask)
    need(len(take) > 0 and metric['known_count'] == len(take) and metric['loss'] is not None and bool(torch.isfinite(metric['loss'])), 'H4_GENUINE_KNOWN_STEP')
    metric['loss'].backward(); gradients = _qualification_gradient_witness(model)
    norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), recipe['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    need(all(p.grad is None for p in model.parameters()), 'H4_STEP_GRAD_NONE')
    return {'logical_index': logical_index, 'canonical_active_batch': canonical_batch, 'rows': len(take),
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'h4_preference_logits_sha256': prediction_sha, 'h4_preference_prediction_valid_sha256': valid_sha,
        'known_count': metric['known_count'], 'class_counts': torch.bincount(y[mask], minlength=3).cpu().tolist(),
        'CE_sum': float(metric['loss_sum'].detach().item()), 'CE_mean': float(metric['loss'].detach().item()),
        'gradient_witness': gradients, 'preclip_total_norm': float(norm.item()), 'clip_max_norm': recipe['gradient_clip_norm']}


def _h4_qualification_trajectory(plan, names, active, target, recipe):
    from gx1.audit import native_future_state_training_v1 as train
    batch = plan['metadata']['forward_batch_rows'][1]; batches = (len(active)+batch-1)//batch; order = [0,batches-1]
    bindings = []
    for index in order:
        take = active[index*batch:min((index+1)*batch,len(active))]
        bindings.append({'canonical_active_batch': index, 'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    return {'schema_version': SCHEMA+'_h4_technical_trajectory', 'model_function': H4_MODEL_FUNCTION, 'qualification_only': True,
        'optimizer_parameter_names': names, 'model_contract': plan['metadata']['model_contract'], **{k: plan['inputs'][k] for k in ('normalization', *H4_QUALIFICATION_DATA_REFS)},
        'recipe': recipe, 'known_sampler_rows_sha256': base.digest(active), 'common_known_mask_sha256': base.digest(target['preference_mask']),
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions','gpu')},
        'schedule': {'logical_batches': 2, 'batches_per_pass': batches, 'update_flags': [True,True], 'qualification_batch_order': order,
            'qualification_batch_bindings': bindings, 'scope': 'two own H4 qualification steps; zero scientific TRAIN passes'}, 'source_names_sha256': train.core.state_sha(names)}


def _h4_unknown_gradient_witness(model, target):
    import torch
    before, outside = cuda_state(model), _qualification_outside(model); known = target['preference_mask']
    positive, missing = np.flatnonzero(known)[:1], np.flatnonzero(~known)[:1]
    need(len(positive) == len(missing) == 1, 'H4_LOSS_PROBE_BOTH_ROLES')
    take = np.concatenate((positive,missing)).astype(np.int64); device = next(model.parameters()).device
    free = torch.tensor(model.research_objective['initial_logits_float32'], dtype=torch.float32, device=device).expand(2,3).clone().requires_grad_()
    truth = torch.as_tensor(target['preference_class'][take], device=device); mask = torch.as_tensor(known[take], device=device)
    metric = model_owner().masked_h4_preference_cross_entropy(free, truth, mask)
    need(metric['known_count'] == 1 and metric['loss'] is not None and int(truth[1]) == -1, 'H4_LOSS_PROBE_SUPPORT')
    gradient, = torch.autograd.grad(metric['loss'], free); nonzero = int(torch.count_nonzero(gradient[mask]).item())
    need(nonzero > 0 and bool(torch.isfinite(gradient).all()) and torch.equal(gradient[~mask], torch.zeros_like(gradient[~mask]))
         and before == cuda_state(model) and outside == _qualification_outside(model), 'H4_LOSS_PROBE_UNKNOWN_ZERO_NONMUTATION')
    return {'scope': 'direct CE loss gradient on free own encoded log-prior logits; no NN prediction at unknown features',
        'model_function': H4_MODEL_FUNCTION, 'NN_forwards': 0, 'model_backward_calls': 0, 'loss_only_autograd_grad_calls': 1, 'loss_only_probe_rows': 2,
        'known_logit_cells': 3, 'unknown_logit_cells': 3, 'known_nonzero_gradient_cells': nonzero,
        'known_gradient_L2': float(gradient[mask].to(torch.float64).square().sum().sqrt().item()), 'selected_rows': take.tolist(),
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'output_gradient_sha256': base.digest(gradient.cpu().numpy()), 'unknown_direct_gradient_exact_zero': True, 'model_state_modes_RNG_unchanged': True}

H4_SCI_CHECKPOINTS = (256, 512, 768, 1024, 1256)
H4_SCI_OUTPUTS = ('FIT_PASS001.npz', 'FIT_PASS002.npz', 'SCORE_PREDICTIONS.npz',
    *(('FINAL' if n == 1256 else 'CURSOR') + str(n) + '.pt' for n in H4_SCI_CHECKPOINTS))
H4_SCI_SOURCE_KEYS = (*RELATIVE_SOURCE_KEYS, 'mfe_bps', 'pre_mfe_mae_lower_bps', 'pre_mfe_mae_upper_bps')
H4_ASSOCIATION_KEYS = ('assigned_leg_index', 'association_known', 'association_positive', 'phase_before0_after1')
H4_ASSOCIATION_PREFIX = 'READOUT__whole_close_episode_association__row_ledger__'


def _h4_scientific_inputs(acceptance, design):
    policy = json.loads(base.POLICY.read_text()); node = policy['current_work'][WORK_KEY]['next_H4_conservative_preference_candidate']
    accepted, adopted = base.read(acceptance), base.read(design)
    need(node['mechanics_acceptance'] == node['next_scientific_trial']['prerequisites'] == acceptance and node['next_scientific_trial']['scientific_design'] == design
         and adopted['acceptance'] == acceptance and adopted['model_function'] == H4_MODEL_FUNCTION
         and adopted['status'] == 'ADOPTED_SOURCE_EVALUATION_QUALIFICATION_ONLY_NO_PLAN_ADMITTED'
         and accepted['status'] == 'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE'
         and accepted['scientific_fit_authorized'] is False
         and all(accepted[k] is True for k in ('CURSOR001_full10_restored_equal', 'CURSOR002_full10_bitexact',
             'outside_frozen_bitexact', 'distinct_cold_process', 'unknown_direct_loss_gradient_exact_zero')), 'H4_SCI_ACCEPTANCE')
    parents = dict(accepted['jobs'])
    reference_gate = policy['direction_paired_mean_readout_20261203_001']
    parents['reference'] = {k: reference_gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    parents['reference'].update({label + '_' + k: reference_gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    for role, result_ref in [('events', adopted['SCORE']['original_events_result']),
            ('episode_context', adopted['evaluation']['dependence']['context_result']),
            ('episode_association', adopted['evaluation']['dependence']['association_result'])]:
        result = base.read(result_ref); gate = policy[base.read(result['plan'])['stage']]
        need(gate['result'] == result_ref, 'H4_SCI_EXACT_PARENT:' + role)
        parents[role] = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
        parents[role].update({label + '_' + k: gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    # Acceptance uses the existing policy spelling; canonical parent projections use SOURCE_/FINAL_.
    for role in ('initial', 'warm', 'cold'):
        old = parents[role]
        parents[role] = {k: old[k] for k in ('plan', 'claim', 'result', 'terminal')}
        parents[role].update({label + '_' + k: old[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    extra = {role + '_' + k: v for role, refs in parents.items() for k, v in refs.items()}; docs = {k: base.read(v) for k, v in extra.items()}
    parent_metadata_witness(extra, {role: {k: role + '_' + k for k in ancestry.PARENT_KEYS} for role in parents}, docs, policy)
    previous = {role: _closed_relative_qualification_parent(parents[role], next_role, H4_MODEL_FUNCTION)
                for role, next_role in (('initial', 'warm'), ('warm', 'cold'))}
    cold, warm = docs['cold_result'], previous['warm']['plan']; cold_plan = docs['cold_plan']
    need(cold_plan['model_function'] == H4_MODEL_FUNCTION and cold_plan['role'] == 'cold' and cold['complete'] is True
         and cold['counts'] == cold_plan['limits'] and cold['metadata_identity'] == cold_plan['metadata']
         and all(cold[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and all(cold['cold_replay'][k] is True for k in ('fresh_process', 'full10_bitexact', 'outside_bitexact'))
         and cold_plan['inputs'][cold_plan['qualification_parent']['plan']] == parents['warm']['plan']
         and warm['inputs'][warm['qualification_parent']['plan']] == parents['initial']['plan']
         and base.read(cold['checkpoints']['REPLAYED_CURSOR002']['receipt'])['proof']
             == base.read(docs['warm_result']['checkpoints']['REFERENCE_CURSOR002']['receipt'])['proof'], 'H4_SCI_COLD_CHAIN')
    args = h4_qualification_inputs(); facts = h4_qualification_metadata(args['inputs'], args['parents'], args['architecture'])
    need(facts['model_contract'] == accepted['model_contract'] and facts['model_contract']['contract_sha256'] == adopted['model_contract_sha256']
         and base.sha(base.REPO / MODEL_PATH) == docs['initial_plan']['source_owners'][MODEL_PATH]
         and all(all(docs[role + '_plan']['inputs'].get(k) == v for k, v in args['inputs'].items())
             and docs[role + '_plan']['metadata']['model_contract'] == facts['model_contract'] for role in ('initial', 'warm', 'cold')), 'H4_SCI_UNCHANGED_MODEL_DATA')
    inputs = {**args['inputs'], **extra, 'qualification_acceptance': acceptance, 'scientific_design': design,
              'timing_proof': adopted['budget']['timing_proof'], 'reference_projection': node['next_scientific_trial']['reference_projection']}
    initial = docs['initial_result']; pairs = {(v['path'], v['sha256']) for role in parents for label in ('SOURCE', 'FINAL') for v in docs[role + '_' + label + '_manifest']['files']}
    for key in ('factory_reference', 'initial_score'):
        _qualification_extra(inputs, key, initial[key], pairs)
    factory = base.read(inputs['factory_reference'])
    need(factory['model_contract'] == facts['model_contract'] and factory['model_function'] == H4_MODEL_FUNCTION
         and factory['initial_score'] == accepted['initial_score'] == inputs['initial_score'] and initial['encoded_log_prior_bit_exact'] is True
         and factory['factory_state'] == initial['whole_state_before'] == initial['whole_state_after'] and len(factory['optimizer_parameter_names']) == 557
         and all(factory[k] == facts[k] for k in ('FIT_rows', 'known_rows', 'unknown_rows', 'class_counts', 'FIT_issue_ns_sha256', 'FIT_source_rows_sha256', 'common_known_mask_sha256'))
         and all(factory[k] == inputs[k] for k in H4_QUALIFICATION_DATA_REFS), 'H4_SCI_OWN_INITIAL_FACTORY')
    reference = docs['reference_plan']; ancestry.validate_plan(reference)
    reference_inputs = dict(reference['inputs'])
    for role, keys in reference['parents'].items():
        gate = policy[base.read(reference_inputs[keys['plan']])['stage']]
        reference_inputs.update({role + '_SOURCE_' + key: value for key, value in gate['SOURCE_backup'].items()})
    reference_docs = {k: base.read(v) for k, v in reference_inputs.items() if Path(v['path']).suffix == '.json'}
    parent_metadata_witness(reference_inputs, reference['parents'], reference_docs, policy)
    ancestry.validate_paired_mean_metadata(reference, reference_docs)
    inputs.update({'reference_' + k: v for k, v in reference_inputs.items() if Path(v['path']).suffix == '.json'})
    event = docs['events_result']; score = event['folds']['F1']['populations']['score']; schema = event['folds']['F1']['model_schema']
    need(score['arrays'] == adopted['SCORE']['original_arrays'] and score['certificate'] == adopted['SCORE']['original_certificate']
         and schema == adopted['SCORE']['original_model_schema'] == base.read(inputs['task_contract'])['source_schema'], 'H4_SCI_ORIGINAL_SCORE_REFS')
    inputs.update(score_source_arrays=score['arrays'], score_source_certificate=score['certificate'], score_source_schema=schema, score_coverage=event['coverage'])
    cert = base.read(inputs['score_source_certificate']); fold = base.read(inputs['fold_manifest'])
    need(cert['population_role'] == 'SCORE' and cert['fold_id'] == 'F1' and cert['rows'] == fold['score']['rows'] == 70881
         and cert['lower_ns'] == adopted['SCORE']['lower_ns'] == facts['fit_cutoff_ns'] and cert['upper_ns'] == adopted['SCORE']['upper_ns']
         and cert['issue_ns_sha256'] == fold['score']['issue_ns_sha256'] and cert['source_rows_sha256'] == fold['score']['source_rows_sha256']
         and cert['model_schema'] == schema and cert['target_contract_sha256'] == facts['model_contract']['original_target_contract_sha256'], 'H4_SCI_ORIGINAL_SCORE_AXIS')
    coverage = base.read(inputs['score_coverage'])['own_fold_populations']['F1_SCORE']['whole_population']['H4']
    need(coverage['full_path_ATR_usable'] == adopted['SCORE']['known_H4_rows'] == 60694 and coverage['full_path_unknown'] == adopted['SCORE']['UNKNOWN_H4_rows'] == 10187,
         'H4_SCI_ORIGINAL_SCORE_COVERAGE')
    projection = base.read(inputs['reference_projection'])
    need(projection['scientific_design'] == design and projection['source_schema'] == schema
         and projection['status'] == 'ADOPTED_BEFORE_NEW_SCORE_SOURCE_IMPLEMENTATION', 'H4_SCI_ADOPTED_REFERENCE_PROJECTION')
    need(set(H4_SCI_SOURCE_KEYS) <= set(cert['array_headers']) and all(cert['array_headers'][key]['shape'][0] == 70881 for key in H4_SCI_SOURCE_KEYS), 'H4_SCI_SOURCE_HEADERS')
    inputs.update(state_score_arrays=fold['score']['arrays'], state_score_certificate=fold['score']['certificate'])
    for role, private in [('episode_context', 'EPISODE_CONTEXT'), ('episode_association', 'EPISODE_READOUT')]:
        result = docs[role + '_result']; descriptor = result['identity']['SCORE_descriptor']
        need(result['identity']['fold_id'] == 'F1' and result['identity']['population_role'] == 'SCORE'
             and all(descriptor[k] == cert[k] for k in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256'))
             and result['identity']['inputs']['score_population_certificate'] == inputs['score_source_certificate'], 'H4_SCI_GROUP_AXIS:' + role)
        inputs[role + '_arrays'] = result['private_arrays'][private]['arrays']
    context, association = docs['episode_context_result'], docs['episode_association_result']
    headers = context['private_arrays']['EPISODE_CONTEXT']['array_headers']; ledger_headers = association['private_arrays']['EPISODE_READOUT']['array_headers']
    need(headers['close_ns']['sha256'] == cert['issue_ns_sha256'] and headers['source_rows']['sha256'] == cert['source_rows_sha256']
         and headers['legs']['sha256'] == context['context']['legs_sha256']
         and context['context']['episode_identity']['read_end_exclusive_ns'] == cert['upper_ns']
         and all(ledger_headers[H4_ASSOCIATION_PREFIX + key]['shape'] == [70881, 5, 2] for key in H4_ASSOCIATION_KEYS), 'H4_SCI_GROUP_HEADERS')
    need(context['context']['legs_sha256'] == association['context']['legs_sha256']
         == association['readout']['reports']['whole_close_episode_association']['episode_legs_sha256']
         and association['readout']['reports']['whole_close_episode_association']['own_event_readout_issue_sha256'] == cert['issue_ns_sha256'], 'H4_SCI_GROUP_PROVENANCE')
    primary = projection['original_primary_control']; primary_result = reference_docs['primary_result']; model_schema = base.read(schema)
    need(primary['name'] == 'original_primary_linear_logistic_H4_raw_coordinate_reference' and primary['source_kind'] == primary_result['kind'] == 'linear_logistic'
         and primary['source_result'] == reference_inputs['primary_result']
         and all(model_schema['regression'][index]['name'] == name for name, index in primary['source_coordinate_names'].items()), 'H4_SCI_PRIMARY_REFERENCE_IDENTITY')
    controls = {}
    for role, descriptor in reference['payloads'].items():
        if role != 'primary' and not role.startswith('prediction_'): continue
        headers = reference['primary_headers'] if role == 'primary' else ancestry.at(reference_docs[descriptor['metadata_key']], descriptor['headers_path'])
        name = 'original_primary_linear_logistic_H4_raw_coordinate_reference' if role == 'primary' else role.removeprefix('prediction_')
        key = 'control_' + name; inputs[key] = reference_inputs[descriptor['input_key']]
        required = ancestry.PRIMARY_CONSUMED if role == 'primary' else tuple(headers)
        need(headers['issue_ns']['sha256'] == cert['issue_ns_sha256'] and headers['source_rows']['sha256'] == cert['source_rows_sha256']
             and all(headers[k]['shape'][0] == 70881 for k in required), 'H4_SCI_CONTROL_AXIS:' + name)
        need(headers['issue_ns']['dtype'] == headers['source_rows']['dtype'] == '<i8'
             and ((role == 'primary' and headers['regression']['shape'] == headers['regression_prediction_valid']['shape'] == [70881, 35]
                 and headers['regression']['dtype'] == '<f8' and headers['regression_prediction_valid']['dtype'] == '|b1') or (role != 'primary' and headers['conditional_side_logits']['shape'] == headers['conditional_side_prediction_valid']['shape'] == [70881, 1]
                 and headers['conditional_side_logits']['dtype'] in ('<f4', '<f8') and headers['conditional_side_prediction_valid']['dtype'] == '|b1')), 'H4_SCI_CONTROL_HEADERS:' + name)
        controls[name] = {'input_key': key, 'array_headers': headers, 'consumed': list(required),
            'source_result': reference_inputs['primary_result' if role == 'primary' else descriptor['metadata_key']]}
    need(set(controls) == {'original_primary_linear_logistic_H4_raw_coordinate_reference', 'native_full_direction', *SCI_CONTROLS}, 'H4_SCI_SEVEN_CONTROLS')
    pairs |= {(v['path'], v['sha256']) for key, value in reference_docs.items() if key.endswith(('_FINAL_manifest', '_SOURCE_manifest')) for v in value['files']}
    required = ('score_source_arrays', 'score_source_certificate', 'score_source_schema', 'score_coverage', 'episode_context_arrays', 'episode_association_arrays', *(v['input_key'] for v in controls.values()))
    need(all((inputs[key]['path'], inputs[key]['sha256']) in pairs for key in required), 'H4_SCI_PUBLISHED_PARENT_MEMBERS')
    return args, inputs, facts, parents, factory, docs, adopted, controls


def build_h4_scientific_plan(*, name, source_owners, runtime, acceptance, design):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_scientific_execution
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_SCI_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'H4_SCI_NAME')
    core.future_cuda_require_runtime(runtime); need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'H4_SCI_RUNTIME_SOURCE')
    with metadata_only():
        args, inputs, facts, parents, factory, docs, adopted, controls = _h4_scientific_inputs(acceptance, design)
        procedure = base.read(inputs['procedure']); recipe = procedure['recipe']
        need(inputs['procedure'] == adopted['recipe_ref'] and recipe == adopted['recipe'] and args['architecture'] == adopted['architecture']
             and (recipe['passes'], recipe['train_batch_rows'], recipe['checkpoint_every_optimizer_updates'], recipe['scheduler']) == (2, 96, 256, None), 'H4_SCI_FIXED_RECIPE')
        base.read(inputs['timing_proof']); base.read(inputs['reference_projection'])
    limits = dict(adopted['derived_numerical_limits']); limits.update(frozen_prediction_packet_loads=7, SCORE_target_projections=1,
        SCORE_source_npz_decodes=1, SCORE_source_arrays_decoded=15, episode_npz_decodes=2, episode_arrays_decoded=5)
    payloads = (*H4_QUALIFICATION_PAYLOADS, 'state_score_arrays', 'score_source_arrays', 'episode_context_arrays', 'episode_association_arrays',
                *(v['input_key'] for v in controls.values()))
    cert = base.read(inputs['score_source_certificate'])
    return {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_scientific', 'model_function': H4_MODEL_FUNCTION,
        'name': name, 'stage': name.lower(), 'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners, 'inputs': inputs, 'parents': args['parents'],
        'scientific_parents': {role: {k: role + '_' + k for k in refs} for role, refs in parents.items()},
        'architecture': args['architecture'], 'seed': args['seed'], 'metadata': {**facts, 'runtime': runtime, 'SCORE_rows': 70881,
            'SCORE_known_rows': 60694, 'SCORE_unknown_rows': 10187, 'SCORE_issue_ns_sha256': cert['issue_ns_sha256'], 'SCORE_source_rows_sha256': cert['source_rows_sha256'], 'scientific_design': design, 'reference_projection': inputs['reference_projection']},
        'factory': factory, 'payload_keys': list(payloads), 'payload_stat': {k: payload_stat(inputs[k]) for k in payloads}, 'controls': controls, 'recipe': recipe,
        'schedule': {'passes': 2, 'batch_rows': 96, 'batches_per_pass': 628, 'logical_batches': 1256, 'update_flags': [True] * 1256,
            'shuffle': False, 'drop_last': False, 'tail_rows': 23, 'FIT_evaluation_after_updates': [628, 1256], 'FIT_evaluation_rows': 70579,
            'readout_batch_rows': 96, 'SCORE_evaluation_after_updates': [1256], 'checkpoint_after_updates': list(H4_SCI_CHECKPOINTS)},
        'path_summary_quantiles': SCI_QUANTILES, 'contact_at_update': 2, 'budget_basis': adopted['budget'],
        'execution': full_direction_cuda_scientific_execution(model_function=H4_MODEL_FUNCTION), 'max_invocations': 1, 'limits': limits,
        'training_authorized': True, 'main_fit_authorized': False, 'full_epoch_authorized': False, 'model_or_threshold_selection_authorized': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def _h4_scientific_trajectory(plan, names, active, target, recipe):
    value = {'schema_version': SCHEMA + '_h4_scientific_trajectory', 'model_function': H4_MODEL_FUNCTION,
        'model_contract': plan['metadata']['model_contract'], 'optimizer_parameter_names': names, 'schedule': plan['schedule'], 'recipe': recipe,
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions', 'gpu')},
        **{k: plan['inputs'][k] for k in ('normalization', *H4_QUALIFICATION_DATA_REFS, 'scientific_design')},
        'known_sampler_rows_sha256': base.digest(active), 'common_known_mask_sha256': base.digest(target['preference_mask']),
        'FIT_active_issue_ns_sha256': base.digest(target['issue_ns'][active]), 'initial_factory_reference': plan['inputs']['factory_reference']}
    batch = plan['schedule']['batch_rows']; value['canonical_batch_bindings'] = []
    for index in range(plan['schedule']['batches_per_pass']):
        take = active[index * batch:min((index + 1) * batch, len(active))]
        value['canonical_batch_bindings'].append({'canonical_active_batch': index, 'rows': len(take),
            'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    return value


def _h4_scientific_views(binding, headers, keys):
    need(base.ref(binding['path']) == binding, 'H4_SCI_ARCHIVE_SHA')
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(len(archive.files) == len(headers) and set(archive.files) == set(headers), 'H4_SCI_ARCHIVE_INVENTORY')
        arrays = {key: archive[key] for key in keys}
    for key, array in arrays.items():
        header = headers[key]
        need(not array.dtype.hasobject and array.dtype.str == header['dtype'] and list(array.shape) == header['shape']
             and base.digest(array) == header['sha256'] and ('descr' not in header or json.loads(json.dumps(array.dtype.descr)) == header['descr']),
             'H4_SCI_ARRAY_BYTES:' + key)
    return arrays


def _h4_scientific_score_context(plan, fit_ctx, counts):
    from gx1.audit.native_ta_feature_evidence_v1 import project_h4_preference_score_targets
    inputs = plan['inputs']; ctx = data.load_context(inputs['fold_manifest'], population='score', shared_provider=fit_ctx['provider'])
    cert = base.read(inputs['score_source_certificate']); arrays = _h4_scientific_views(inputs['score_source_arrays'], cert['array_headers'], H4_SCI_SOURCE_KEYS)
    counts['SCORE_source_npz_decodes'] += 1; counts['SCORE_source_arrays_decoded'] += len(arrays)
    target, own = project_h4_preference_score_targets(source_arrays={k: arrays[k] for k in RELATIVE_SOURCE_KEYS}, source_certificate=cert,
        source_certificate_ref=inputs['score_source_certificate'], source_schema=base.read(inputs['score_source_schema']), source_schema_ref=inputs['score_source_schema'],
        fit_task_contract=base.read(inputs['task_contract']), fit_target_certificate=base.read(inputs['h4_fit_certificate']),
        fit_class_prior=base.read(inputs['h4_fit_class_prior']), max_rows=plan['metadata']['SCORE_rows'], expected_known_rows=plan['metadata']['SCORE_known_rows'])
    counts['SCORE_target_projections'] += 1
    need(ctx['population_role'] == 'SCORE' and ctx['rows'] == plan['metadata']['SCORE_rows'] and ctx['feature_archive_decodes'] == 0
         and ctx['provider'] is fit_ctx['provider'] and ctx['normalization'] == fit_ctx['normalization'] and ctx['input_binding'] == fit_ctx['input_binding']
         and np.array_equal(target['issue_ns'], ctx['truth']['issue_ns']) and np.array_equal(target['source_rows'], ctx['source_rows'])
         and base.digest(target['issue_ns']) == plan['metadata']['SCORE_issue_ns_sha256']
         and base.digest(target['source_rows']) == plan['metadata']['SCORE_source_rows_sha256'], 'H4_SCI_SCORE_FULL_JOIN')
    ctx.update(h4_source_events=arrays, h4_score_certificate=own)
    return ctx, target


def _h4_scientific_readout(model, ctx, target, plan, root, name, counts, *, score=False):
    import torch
    from gx1.audit.native_ta_feature_evidence_v1 import h4_preference_score_sums
    before, outside = cuda_state(model), _qualification_outside(model); n = ctx['rows']; batch = plan['schedule']['readout_batch_rows']; began = time.monotonic()
    logits, valid = np.empty((n, 3), np.float32), np.empty((n, 1), bool)
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); output = _h4_qualification_forward(model, data.packet(ctx, take)['features'])
                counts['NN_forwards'] += 1; counts['provider_packet_gathers'] += 1; counts['forward_rows'] += len(take)
                if score: counts['SCORE_rows'] += len(take)
                logits[take] = output['h4_preference_logits'].cpu().numpy(); valid[take] = output['h4_preference_prediction_valid'].cpu().numpy()
    finally:
        for key, module in model.named_modules(): module.training = before['modes'][key]
    metric = h4_preference_score_sums(logits=logits, prediction_valid=valid, target_class=target['preference_class'],
        target_known=target['preference_mask'], class_prior=base.read(plan['inputs']['h4_fit_class_prior']))
    need(valid.all() and metric['known_valid_rows'] == plan['metadata']['SCORE_known_rows' if score else 'known_rows']
         and cuda_state(model) == before and _qualification_outside(model) == outside, 'H4_SCI_READOUT_SUPPORT_NONMUTATION')
    arrays = {'issue_ns': target['issue_ns'], 'source_rows': target['source_rows'], 'h4_preference_logits': logits, 'h4_preference_prediction_valid': valid}
    pred = _publish_qualification_npz(root, name + '.npz', arrays)
    pred.update(model_function=H4_MODEL_FUNCTION, model_contract_sha256=model.research_objective['contract_sha256'],
        task_contract=plan['inputs']['task_contract'], fit_class_prior=plan['inputs']['h4_fit_class_prior'], population_role='SCORE' if score else 'FIT', rows=n)
    report = {'rows': n, 'known_rows': metric['known_valid_rows'], 'unknown_rows': metric['unknown_rows'], 'metrics': metric,
        'prediction': pred, 'full_state_before': before, 'full_state_after': cuda_state(model), 'state_RNG_modes_buffers_preserved': True,
        'issue_ns_sha256': base.digest(target['issue_ns']), 'source_rows_sha256': base.digest(target['source_rows']),
        'common_known_mask_sha256': base.digest(target['preference_mask']), 'elapsed_seconds': time.monotonic() - began}
    return pred, report, base.publish_json(root, name + '_SCORE.json', report), arrays


def _h4_scientific_control(plan, name, packet):
    spec = plan['controls'][name]; n = plan['metadata']['SCORE_rows']; direction = np.full(n, -2, np.int64)
    if name == 'original_primary_linear_logistic_H4_raw_coordinate_reference':
        z, valid = packet['regression'][:, [22, 25, 24, 27]], packet['regression_prediction_valid'][:, [22, 25, 24, 27]]
        known = valid.all(axis=1) & np.isfinite(z).all(axis=1); up, down, mae_up, mae_down = z.T
        direction[known] = 2; direction[known & (up > down) & (mae_up < mae_down)] = 0
        direction[known & (up < down) & (mae_up > mae_down)] = 1
        direction[known & (up == down) & (mae_up == mae_down)] = -1
        projection = 'original_primary_linear_logistic_H4_raw_coordinate_reference'
    else:
        z = packet['conditional_side_logits'][:, 0]; known = packet['conditional_side_prediction_valid'][:, 0] & np.isfinite(z)
        direction[known & (z > 0)] = 0; direction[known & (z < 0)] = 1; direction[known & (z == 0)] = -1
        projection = 'original_H1_conditional_logit_sign'
    arrays = {'direction_class': direction, 'issue_ns': packet['issue_ns'], 'source_rows': packet['source_rows']}
    provenance = {'source_prediction': plan['inputs'][spec['input_key']], 'source_result': spec['source_result'],
        'projection': projection, 'source_array_headers': {k: spec['array_headers'][k] for k in spec['consumed']}}
    if name == 'original_primary_linear_logistic_H4_raw_coordinate_reference':
        provenance['negative_raw_MAE_predictions'] = {'UP': int((known & (mae_up < 0)).sum()), 'DOWN': int((known & (mae_down < 0)).sum()),
            'either': int((known & ((mae_up < 0) | (mae_down < 0))).sum())}
    return {'arrays': arrays, 'array_headers': {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': base.digest(v)} for k, v in arrays.items()},
        'provenance': provenance}


def _h4_scientific_diagnostics(plan, score_ctx, target, prediction, metadata, fit_scores, counts):
    from gx1.audit.native_ta_feature_evidence_v1 import review_h4_preference_outputs
    inputs = plan['inputs']; controls = {}
    for name, descriptor in plan['controls'].items():
        packet = _h4_scientific_views(inputs[descriptor['input_key']], descriptor['array_headers'], descriptor['consumed'])
        controls[name] = _h4_scientific_control(plan, name, packet); counts['frozen_prediction_packet_loads'] += 1
    context, association = (base.read(inputs[k + '_result']) for k in ('episode_context', 'episode_association'))
    private = context['private_arrays']['EPISODE_CONTEXT']; legs = _h4_scientific_views(inputs['episode_context_arrays'], private['array_headers'], ('legs',))
    association_headers = association['private_arrays']['EPISODE_READOUT']['array_headers']
    names = [H4_ASSOCIATION_PREFIX + key for key in H4_ASSOCIATION_KEYS]
    ledger = _h4_scientific_views(inputs['episode_association_arrays'], association_headers, names)
    counts['episode_npz_decodes'] += 2; counts['episode_arrays_decoded'] += 1 + len(ledger)
    episode = context['context']; episode_context = {'contract': episode['episode_contract'], 'identity': episode['episode_identity'],
        'legs': legs['legs'], 'legs_sha256': episode['legs_sha256'], 'array_headers': private['array_headers'],
        'provenance': {'result': inputs['episode_context_result'], 'arrays': inputs['episode_context_arrays']}}
    episode_association = {'arrays': {key: ledger[H4_ASSOCIATION_PREFIX + key] for key in H4_ASSOCIATION_KEYS},
        'array_headers': {key: association_headers[H4_ASSOCIATION_PREFIX + key] for key in H4_ASSOCIATION_KEYS},
        'metadata': association['readout']['reports']['whole_close_episode_association'],
        'provenance': {'result': inputs['episode_association_result'], 'arrays': inputs['episode_association_arrays']}}
    provenance = {'source_arrays': inputs['score_source_arrays'], 'source_certificate': inputs['score_source_certificate'],
        'source_schema': inputs['score_source_schema'], 'fit_task_contract': inputs['task_contract'], 'fit_target_certificate': inputs['h4_fit_certificate'],
        'fit_class_prior': inputs['h4_fit_class_prior'], 'design': inputs['scientific_design'], 'reference_projection': inputs['reference_projection'],
        'context_result': inputs['episode_context_result'], 'context_arrays': inputs['episode_context_arrays'],
        'association_result': inputs['episode_association_result'], 'association_arrays': inputs['episode_association_arrays'], 'own_prediction': metadata['arrays']}
    report = review_h4_preference_outputs(predictions=prediction, prediction_array_headers=metadata['array_headers'],
        model_contract=plan['metadata']['model_contract'], targets=target, target_certificate=score_ctx['h4_score_certificate'],
        source_arrays=score_ctx['h4_source_events'], source_certificate=base.read(inputs['score_source_certificate']),
        fit_task_contract=base.read(inputs['task_contract']), fit_target_certificate=base.read(inputs['h4_fit_certificate']),
        fit_class_prior=base.read(inputs['h4_fit_class_prior']), path_summary_quantiles=plan['path_summary_quantiles'], max_rows=plan['metadata']['SCORE_rows'],
        provenance=provenance, controls=controls, episode_context=episode_context, episode_association=episode_association)
    return {'model_function': H4_MODEL_FUNCTION, 'H4_forecast_and_path_report': report, 'FIT_curves': fit_scores,
        'initial_score_reused': inputs['initial_score'], 'SCORE_target_certificate': score_ctx['h4_score_certificate'],
        'no_model_or_threshold_selected': True, 'economic_edge_proven': False}




H4_FACTORED_MODEL_FUNCTION = 'native_h4_factored_preference'
H4_FACTORED_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FACTORED_PREFERENCE_CANDIDATE_DESIGN_001.json',
    'sha256': 'ca600c32cfae56d93b5ea5f69c7aa2d3197f41d08692176392ad396a94b996ac'}


def _h4_factored_control_metadata():
    """Authenticate the old factory JSON only; never open its numerical capsule."""
    import ast, hashlib, subprocess
    policy = json.loads(base.POLICY.read_text()); work = policy['current_work'][WORK_KEY]
    node = work['next_H4_conservative_preference_candidate']['next_model_qualification']
    refs = {k: node['initial_' + k] for k in ('plan', 'claim', 'result', 'terminal')}
    refs.update({'FINAL_' + k: node['initial_FINAL_backup'][k] for k in ('receipt', 'manifest')})
    refs.update({'SOURCE_' + k: node['initial_SOURCE_backup'][k] for k in ('receipt', 'manifest')})
    docs = {k: base.read(v) for k, v in refs.items()}; keys = {k: 'control_' + k for k in ancestry.PARENT_KEYS}
    ancestry.validate_parents({'inputs': {'control_' + k: v for k, v in refs.items()}, 'parents': {'control': keys}},
        policy, {'control_' + k: v for k, v in docs.items()})
    plan, result = docs['plan'], docs['result']; gate = policy[plan['stage']]
    need(plan.get('model_function') == result.get('model_function') == H4_MODEL_FUNCTION and plan['role'] == 'initial'
         and result.get('complete') is True and result['counts'] == plan['limits'] and plan['limits']['optimizer_updates'] == 0
         and result['metadata_identity'] == plan['metadata']
         and all(result.get(k) is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')),
         'H4_FACTORED_ORIGINAL_INITIAL_CONTROL')
    manifest, receipt = docs['SOURCE_manifest'], docs['SOURCE_receipt']
    pairs = {(v['path'], v['sha256']) for v in manifest['files']}
    need(gate.get('SOURCE_backup_verified') is True
         and gate['SOURCE_backup'] == {k: refs['SOURCE_' + k] for k in ('receipt', 'manifest')}
         and receipt.get('label') == 'SOURCE' and receipt['plan'] == manifest['plan'] == refs['plan']
         and receipt['manifest_sha256'] == refs['SOURCE_manifest']['sha256']
         and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
         and receipt['members_verified'] == len(manifest['files'])
         and all((str(base.REPO / k), plan['source_owners'][k]) in pairs for k in (SELF_PATH, MODEL_PATH)),
         'H4_FACTORED_ORIGINAL_SOURCE_CONTROL')
    for path in (SELF_PATH, MODEL_PATH):
        raw = subprocess.check_output(['git', 'show', plan['source_commit'] + ':' + path], cwd=base.REPO)
        need(hashlib.sha256(raw).hexdigest() == plan['source_owners'][path], 'H4_FACTORED_ORIGINAL_SOURCE_BYTES')
        current = (base.REPO / path).read_text()
        if path == MODEL_PATH:
            need(current.startswith(raw.decode()), 'H4_FACTORED_ORIGINAL_MODEL_PREFIX')
        else:
            def functions(value):
                return {n.name: ast.get_source_segment(value, n) for n in ast.parse(value).body if isinstance(n, ast.FunctionDef)}
            old, now = functions(raw.decode()), functions(current)
            need(all(old[k] == now[k] for k in ('_h4_prepare', '_h4_qualification_model', '_h4_qualification_forward', 'h4_qualification_initial')),
                 'H4_FACTORED_ORIGINAL_NUMERICAL_LEAVES')
    refs['factory_reference'] = result['factory_reference']; factory = base.read(refs['factory_reference'])
    final_pairs = {(v['path'], v['sha256']) for v in docs['FINAL_manifest']['files']}
    need((refs['factory_reference']['path'], refs['factory_reference']['sha256']) in final_pairs
         and factory['model_function'] == H4_MODEL_FUNCTION and factory['initial_only'] is True
         and factory['model_contract'] == plan['metadata']['model_contract']
         and all(factory[k] == plan['metadata'][k] for k in ('FIT_rows', 'known_rows', 'unknown_rows', 'FIT_issue_ns_sha256', 'FIT_source_rows_sha256', 'common_known_mask_sha256')),
         'H4_FACTORED_AUTHENTIC_FACTORY_JSON')
    return {'refs': {'factored_control_' + k: v for k, v in refs.items()}, 'factory': factory}


def h4_factored_qualification_inputs():
    policy = json.loads(base.POLICY.read_text()); candidate = policy['current_work'][WORK_KEY]['next_H4_factored_preference_candidate']
    need(candidate['design'] == H4_FACTORED_DESIGN and candidate['scientific_fit_authorized'] is False, 'H4_FACTORED_ADOPTED_DESIGN')
    args = h4_qualification_inputs(); control = _h4_factored_control_metadata()
    args['inputs'].update(control['refs'], factorization_design=candidate['design'])
    return args


def h4_factored_qualification_metadata(inputs, parents, architecture):
    original = {k: v for k, v in inputs.items() if k != 'factorization_design' and not k.startswith('factored_control_')}
    facts = h4_qualification_metadata(original, parents, architecture); control = _h4_factored_control_metadata()
    need(inputs['factorization_design'] == H4_FACTORED_DESIGN
         and all(inputs.get(k) == v for k, v in control['refs'].items())
         and control['factory']['model_contract'] == facts['model_contract'], 'H4_FACTORED_EXACT_CONTROL_INPUTS')
    design = base.read(inputs['factorization_design'])
    need(design['new_model_function'] == H4_FACTORED_MODEL_FUNCTION and design['qualified_FIT_outputs'] == {
        key: inputs[value] for key, value in (('FIT_class_prior', 'h4_fit_class_prior'), ('FIT_preference_arrays', 'h4_fit_arrays'),
        ('FIT_target_certificate', 'h4_fit_certificate'), ('full_axis_proof', 'h4_full_axis_proof'), ('task_contract', 'task_contract'))}
         and design['recipe_ref'] == inputs['procedure'] and design['recipe'] == base.read(inputs['procedure'])['recipe'],
         'H4_FACTORED_UNCHANGED_DATA_RECIPE')
    spec = model_owner().h4_factored_preference_model_contract(input_normalization=base.read(inputs['normalization']),
        input_binding=base.read(inputs['input_binding']), architecture=architecture, task_contract=base.read(inputs['task_contract']),
        target_certificate=base.read(inputs['h4_fit_certificate']), fit_class_prior=base.read(inputs['h4_fit_class_prior']),
        factorization_design_ref=inputs['factorization_design'])
    return {**facts, 'model_contract': spec, 'factorization_design': inputs['factorization_design'],
        'original_factory_reference': inputs['factored_control_factory_reference']}


def build_h4_factored_qualification_plan(*, name, role, source_owners, runtime, parent=None, temporal_design=None, temporal_mechanics_design=None):
    return build_relative_qualification_plan(name=name, role=role, source_owners=source_owners,
        runtime=runtime, parent=parent, model_function=H4_FACTORED_MODEL_FUNCTION,
        **({'temporal_design': temporal_design} if temporal_design is not None else {}),
        **({'temporal_mechanics_design': temporal_mechanics_design} if temporal_mechanics_design is not None else {}))


def _h4_factored_installation_state(model):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    changed_buffers = {'h4_preference_model_sha256', 'h4_preference_initial_logits', 'h4_preference_initial_component_logits'}
    persistent = set(model.state_dict())
    return {'nonhead_state': core.state_sha({k: v for k, v in model.state_dict().items() if not k.startswith('readout.') and k not in changed_buffers}),
        'unchanged_buffers': core.state_sha({k: v for k, v in model.named_buffers() if k not in changed_buffers}),
        'unchanged_nonpersistent_buffers': core.state_sha({k: v for k, v in model.named_buffers() if k not in persistent and k not in changed_buffers}),
        'frozen_parameters': core.state_sha({k: p for k, p in model.named_parameters() if not p.requires_grad}),
        'parameter_names': [k for k, _ in model.named_parameters()],
        'trainable_parameter_names': [k for k, _ in model.trainable_named_parameters()],
        'full_RNG': core.state_sha(core.training_rng()), 'modes': {k: m.training for k, m in model.named_modules()},
        'grad_none': all(p.grad is None for p in model.parameters())}


def _h4_factored_qualification_model(plan):
    if _h4_temporal_initial_profile(plan):
        return _h4_temporal_initial_model(plan)
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    began = time.monotonic(); ctx, target, cert, prior, active = _h4_prepare(plan); procedure = base.read(plan['inputs']['procedure'])
    runtime = core.future_cuda_seed_and_runtime({'recipe': procedure['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    reference = base.read(plan['inputs']['factored_control_factory_reference']); witnesses = []
    def observer(parent):
        actual, outside = cuda_state(parent), _qualification_outside(parent)
        need(actual == reference['factory_state'] and outside == reference['outside']
             and [k for k, _ in parent.trainable_named_parameters()] == reference['optimizer_parameter_names']
             and parent.research_objective == reference['model_contract'], 'H4_FACTORED_FRESH_ORIGINAL_FACTORY_MATCH')
        state = _h4_factored_installation_state(parent)
        need(all(state['modes'].values()) and state['grad_none'], 'H4_FACTORED_PARENT_TRAIN_CLEAN')
        witnesses.append({'parent_factory_state': actual, 'parent_outside': outside, 'installation_state': state})
    model = model_owner().build_h4_factored_preference_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'], architecture=plan['architecture'],
        task_contract=base.read(plan['inputs']['task_contract']), target_certificate=cert, fit_class_prior=prior,
        factorization_design_ref=plan['inputs']['factorization_design'], device=torch.device('cuda:0'), parent_factory_observer=observer)
    need(len(witnesses) == 1 and _h4_factored_installation_state(model) == witnesses[0]['installation_state'], 'H4_FACTORED_INSTALL_BODY_RNG_MODES_BUFFERS')
    need(model.research_objective == plan['metadata']['model_contract']
         and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'H4_FACTORED_ACTUAL_MODEL')
    model._h4_factored_factory_witness = {'original_factory_reference': plan['inputs']['factored_control_factory_reference'],
        **witnesses[0], 'installation_unchanged': True, 'old_weights_optimizer_RNG_loaded': False, 'fresh_model_objects': 1}
    return model, ctx, target, cert, prior, active, runtime, time.monotonic() - began


def _h4_factored_qualification_forward(model, features):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    device = next(model.parameters()).device
    with torch.autocast(device_type=device.type, enabled=False), body.model_finite_check_scope('grouped'):
        output = model(**{k: v.to(device) for k, v in features.items()})
    z, valid = output['h4_preference_component_logits'], output['h4_preference_prediction_valid']
    need(set(output) == {'h4_preference_component_logits', 'h4_preference_prediction_valid'}
         and z.dtype == torch.float32 and z.shape == (len(features['seq_x']), 2) and bool(torch.isfinite(z).all())
         and valid.dtype == torch.bool and valid.shape == (len(z), 1) and bool(valid.all()), 'H4_FACTORED_FP32_VALID_PRIMITIVES')
    return output


def _h4_factored_gradient_witness(model, target):
    import torch
    before, outside = cuda_state(model), _qualification_outside(model)
    known, truth = target['preference_mask'], target['preference_class']
    cohorts = [np.flatnonzero(known & (truth == 2))[:1], np.flatnonzero(known & ((truth == 0) | (truth == 1)))[:1], np.flatnonzero(~known)[:1]]
    need(all(len(v) == 1 for v in cohorts), 'H4_FACTORED_LOSS_PROBE_GENUINE_THREE_ROLES')
    take = np.concatenate(cohorts).astype(np.int64); device = next(model.parameters()).device
    need(model.readout.bias.requires_grad and model.readout.bias.shape == (2,), 'H4_FACTORED_FREE_HEAD_PARAMETERS')
    free = model.readout.bias.detach().expand(3, 2).clone().requires_grad_()
    y, mask = torch.as_tensor(truth[take], device=device), torch.as_tensor(known[take], device=device)
    metric = model_owner().masked_h4_factored_preference_loss(free, y, mask)
    need(metric['known_count'] == 2 and metric['side_known_count'] == 1 and int(y[0]) == 2 and int(y[2]) == -1
         and torch.equal(metric['loss'], metric['loss_sum'] / 2), 'H4_FACTORED_SAME_KNOWN_DENOMINATOR')
    gradient, = torch.autograd.grad(metric['loss'], free)
    need(bool(torch.isfinite(gradient).all()) and bool(gradient[0, 0] != 0) and bool(gradient[0, 1] == 0)
         and bool((gradient[1] != 0).all()) and torch.equal(gradient[2], torch.zeros_like(gradient[2]))
         and before == cuda_state(model) and outside == _qualification_outside(model), 'H4_FACTORED_DIRECT_GRADIENT_MASK_NONMUTATION')
    return {'model_function': H4_FACTORED_MODEL_FUNCTION, 'scope': 'direct independent primitive head coordinates at actual trainable bias; genuine UNRESOLVED, directional and UNKNOWN rows; same known-row denominator',
        'NN_forwards': 0, 'model_backward_calls': 0, 'loss_only_autograd_grad_calls': 1, 'loss_only_probe_rows': 3,
        'known_count': 2, 'side_known_count': 1, 'selected_rows': take.tolist(), 'selected_classes': truth[take].tolist(),
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'direct_component_gradients': gradient.cpu().tolist(), 'output_gradient_sha256': base.digest(gradient.cpu().numpy()),
        'known_UNRESOLVED_side_gradient_exact_zero': True, 'known_UNRESOLVED_event_gradient_nonzero': True,
        'known_directional_both_gradients_nonzero': True, 'unknown_direct_gradient_exact_zero': True, 'model_state_modes_RNG_unchanged': True}


def h4_factored_qualification_initial(plan, binding, root):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit.native_ta_feature_evidence_v1 import h4_factored_preference_score_sums
    model, ctx, target, cert, prior, active, runtime, setup = _h4_factored_qualification_model(plan)
    before, outside = cuda_state(model), _qualification_outside(model); spec = model.research_objective
    counts = dict.fromkeys(plan['limits'], 0); counts['model_constructions'] = 1
    n, batch = ctx['rows'], plan['metadata']['forward_batch_rows'][1]; logits = np.empty((n, 2), np.float32); valid = np.empty((n, 1), bool); records = []
    try:
        model.eval()
        with torch.inference_mode():
            expected = torch.tensor(spec['initial_component_logits_float32'], dtype=torch.float32, device=next(model.parameters()).device)
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); packet = data.packet(ctx, take)
                output = _h4_factored_qualification_forward(model, packet['features']); counts['provider_packet_gathers'] += 1
                counts['NN_forwards'] += 1; counts['forward_rows'] += len(take); z = output['h4_preference_component_logits']
                need(torch.equal(z, expected.expand_as(z)), 'H4_INITIAL_FULL_AXIS_ENCODED_LOG_PRIOR')
                logits[take] = z.cpu().numpy(); valid[take] = output['h4_preference_prediction_valid'].cpu().numpy()
                records.append({'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
                    'logits_sha256': base.digest(logits[take]), 'valid_sha256': base.digest(valid[take])})
    finally:
        for name, module in model.named_modules(): module.training = before['modes'][name]
    metrics = h4_factored_preference_score_sums(component_logits=logits, initial_component_logits_float32=np.asarray(spec['initial_component_logits_float32'], np.float32), prediction_valid=valid, target_class=target['preference_class'], target_known=target['preference_mask'], class_prior=prior)
    need(metrics['known_valid_rows'] == len(active) == cert['known_rows'] and metrics['unknown_rows'] == n - len(active)
         and metrics['prediction_valid_rows'] == n and counts['forward_rows'] == n and counts['NN_forwards'] == plan['limits']['NN_forwards']
         and before == cuda_state(model) and outside == _qualification_outside(model), 'H4_INITIAL_COUNTS_SCORE_NONMUTATION')
    prediction = _publish_qualification_npz(root, 'INITIAL_H4_COMPONENT_LOGITS.npz', {'h4_preference_component_logits': logits, 'h4_preference_prediction_valid': valid,
        'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']})
    refs = _h4_factored_initial_references(plan)
    if _h4_temporal_initial_profile(plan):
        counts.update(ctx['temporal_decode_counts'])
    axis = {'FIT_rows': n, 'known_rows': len(active), 'unknown_rows': n-len(active), 'class_counts': cert['class_counts'],
        'FIT_issue_ns_sha256': base.digest(target['issue_ns']), 'FIT_source_rows_sha256': base.digest(target['source_rows']),
        'common_known_mask_sha256': base.digest(target['preference_mask'])}
    score = base.publish_json(root, 'INITIAL_SCORE.json', {**axis, **refs, 'metrics': metrics, 'prediction': prediction, 'batches': records, 'encoded_component_prior_F32_bit_exact': True})
    names = [name for name, _ in model.trainable_named_parameters()]
    capsule = {'schema_version': SCHEMA+'_h4_factored_factory_checkpoint', 'plan': binding, 'model_function': H4_FACTORED_MODEL_FUNCTION, 'model_contract': spec,
        'model_state': model.state_dict(), 'rng_state': core.training_rng(), 'named_modes': before['modes'], 'trainable_parameter_names': names,
        'optimizer_state': None, 'scheduler_state': None, 'optimizer_updates': 0, 'normalization': plan['inputs']['normalization'], **axis, **refs,
        'authority': 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    checkpoint = core.publish_checkpoint(root/'INITIAL.pt', capsule); counts['checkpoint_writes'] += 1
    saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=True); counts['checkpoint_readbacks'] += 1
    need(core.state_sha(saved) == core.state_sha(capsule), 'H4_INITIAL_DISK_FULL_TREE')
    model.load_state_dict(saved['model_state'], strict=True); counts['model_restores'] += 1
    need(before == cuda_state(model) and outside == _qualification_outside(model), 'H4_INITIAL_STRICT_RESTORE_NONMUTATION')
    factory = base.publish_json(root, 'FACTORY_REFERENCE.json', {'model_function': H4_FACTORED_MODEL_FUNCTION, 'model_contract': spec, 'factory_state': before,
        'outside': outside, 'controlled_initialization': model._h4_factored_factory_witness, 'optimizer_parameter_names': names, **axis, **refs, 'initial_score': score, 'initial_checkpoint': checkpoint, 'initial_only': True})
    need(counts == plan['limits'], 'H4_INITIAL_ACTUAL_COUNTS')
    return {'complete': True, 'model_function': H4_FACTORED_MODEL_FUNCTION, 'metadata_identity': plan['metadata'], 'counts': counts,
        'factory_reference': factory, 'initial_score': score, 'initial_logits': prediction, 'initial_checkpoint': checkpoint,
        'encoded_component_prior_bit_exact': True, 'controlled_initialization': model._h4_factored_factory_witness, 'whole_state_before': before, 'whole_state_after': cuda_state(model), 'setup_seconds': setup,
        'model_fits': 0, 'SCORE_labels_loaded': False, 'SCORE_rows_forwarded': 0}

def _h4_factored_qualification_step(model, optimizer, ctx, target, take, recipe, logical_index, canonical_batch):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    body_before = core.state_sha(model.backbone.state_dict()); head_before = core.state_sha(model.readout.state_dict())
    optimizer.zero_grad(set_to_none=True); packet = data.packet(ctx, take); output = _h4_factored_qualification_forward(model, packet['features'])
    z = output['h4_preference_component_logits']; valid = output['h4_preference_prediction_valid']
    prediction_sha, valid_sha = base.digest(z.detach().cpu().numpy()), base.digest(valid.detach().cpu().numpy())
    y = torch.as_tensor(target['preference_class'][take], device=z.device); mask = torch.as_tensor(target['preference_mask'][take], device=z.device)
    metric = model_owner().masked_h4_factored_preference_loss(z, y, mask)
    need(len(take) > 0 and metric['known_count'] == len(take) and metric['loss'] is not None and bool(torch.isfinite(metric['loss'])), 'H4_GENUINE_KNOWN_STEP')
    metric['loss'].backward(); gradients = _qualification_gradient_witness(model)
    head_gradient = [float(torch.cat([model.readout.weight.grad[i].reshape(-1), model.readout.bias.grad[i:i+1]]).to(torch.float64).square().sum().sqrt().item()) for i in range(2)]
    need(head_gradient[0] > 0 and ((head_gradient[1] > 0) if metric['side_known_count'] else head_gradient[1] == 0), 'H4_FACTORED_EVENT_SIDE_DATA_GRADIENT')
    norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), recipe['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    head_changed = head_before != core.state_sha(model.readout.state_dict()); body_changed = body_before != core.state_sha(model.backbone.state_dict())
    need(head_changed and (logical_index == 0 or body_changed), 'H4_FACTORED_ACTUAL_PARAMETER_EFFECT')
    need(all(p.grad is None for p in model.parameters()), 'H4_STEP_GRAD_NONE')
    return {'logical_index': logical_index, 'canonical_active_batch': canonical_batch, 'rows': len(take),
        'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take]),
        'h4_preference_component_logits_sha256': prediction_sha, 'h4_preference_prediction_valid_sha256': valid_sha,
        'known_count': metric['known_count'], 'class_counts': torch.bincount(y[mask], minlength=3).cpu().tolist(),
        'event_loss_sum': float(metric['event_loss_sum'].detach().item()), 'side_loss_sum': float(metric['side_loss_sum'].detach().item()),
        'side_known_count': metric['side_known_count'], 'head_event_side_gradient_L2': head_gradient,
        'readout_state_changed': head_changed, 'body_state_changed': body_changed, 'CE_sum': float(metric['loss_sum'].detach().item()), 'CE_mean': float(metric['loss'].detach().item()),
        'gradient_witness': gradients, 'preclip_total_norm': float(norm.item()), 'clip_max_norm': recipe['gradient_clip_norm']}

def _h4_factored_qualification_trajectory(plan, names, active, target, recipe):
    from gx1.audit import native_future_state_training_v1 as train
    batch = plan['metadata']['forward_batch_rows'][1]; batches = (len(active)+batch-1)//batch; order = [0,batches-1]
    bindings = []
    for index in order:
        take = active[index*batch:min((index+1)*batch,len(active))]
        bindings.append({'canonical_active_batch': index, 'rows': len(take), 'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    return {'schema_version': SCHEMA+'_h4_factored_technical_trajectory', 'model_function': H4_FACTORED_MODEL_FUNCTION, 'qualification_only': True,
        'optimizer_parameter_names': names, 'model_contract': plan['metadata']['model_contract'],
        **(_h4_temporal_mechanics_references(plan) if _h4_temporal_mechanics_profile(plan)
           else {k: plan['inputs'][k] for k in ('normalization', *H4_QUALIFICATION_DATA_REFS, 'factorization_design')}),
        'recipe': recipe, 'known_sampler_rows_sha256': base.digest(active), 'common_known_mask_sha256': base.digest(target['preference_mask']),
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions','gpu')},
        'schedule': {'logical_batches': 2, 'batches_per_pass': batches, 'update_flags': [True,True], 'qualification_batch_order': order,
            'qualification_batch_bindings': bindings, 'scope': 'two own H4 qualification steps; zero scientific TRAIN passes'}, 'source_names_sha256': train.core.state_sha(names)}



def _h4_factored_scientific_inputs(acceptance, design):
    policy = json.loads(base.POLICY.read_text()); node = policy['current_work'][WORK_KEY]['next_H4_factored_preference_candidate']
    accepted, adopted = base.read(acceptance), base.read(design)
    need(node['mechanics_acceptance'] == node['next_scientific_trial']['prerequisites'] == acceptance and node['next_scientific_trial']['scientific_design'] == design
         and adopted['acceptance'] == acceptance and adopted['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and adopted['status'] == 'ADOPTED_SOURCE_EVALUATION_QUALIFICATION_ONLY_NO_PLAN_ADMITTED'
         and accepted['status'] == 'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE'
         and accepted['model_function'] == H4_FACTORED_MODEL_FUNCTION and accepted['scientific_fit_admitted'] is False
         and accepted['factorization_design'] == node['design']
         and accepted['full_native_inputs_and_targets_preserved'] is True
         and accepted['fresh_INITIAL']['full_state_modes_RNG_buffers_before_after_exact'] is True
         and accepted['fresh_INITIAL']['old_weights_optimizer_RNG_loaded'] is False
         and all(accepted['cold_resume']['cold_replay'][k] is True for k in ('full10_bitexact', 'outside_bitexact', 'fresh_process'))
         and accepted['cold_resume']['qualification_weights_are_not_scientific_initializer'] is True
         and all(accepted['genuine_gradient_mechanics'][k] is True for k in ('UNKNOWN_both_direct_gradients_exact_zero',
             'known_UNRESOLVED_direct_side_gradient_exact_zero', 'known_directional_both_direct_gradients_nonzero')), 'H4_FACTORED_SCI_ACCEPTANCE')
    parents = dict(accepted['jobs'])
    reference_gate = policy['direction_paired_mean_readout_20261203_001']
    parents['reference'] = {k: reference_gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    parents['reference'].update({label + '_' + k: reference_gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    for role, result_ref in [('events', adopted['SCORE']['original_events_result']),
            ('episode_context', adopted['evaluation']['dependence']['context_result']),
            ('episode_association', adopted['evaluation']['dependence']['association_result'])]:
        result = base.read(result_ref); gate = policy[base.read(result['plan'])['stage']]
        need(gate['result'] == result_ref, 'H4_SCI_EXACT_PARENT:' + role)
        parents[role] = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
        parents[role].update({label + '_' + k: gate[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    # Acceptance uses the existing policy spelling; canonical parent projections use SOURCE_/FINAL_.
    for role in ('initial', 'warm', 'cold'):
        old = parents[role]
        parents[role] = {k: old[k] for k in ('plan', 'claim', 'result', 'terminal')}
        parents[role].update({label + '_' + k: old[label + '_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    extra = {role + '_' + k: v for role, refs in parents.items() for k, v in refs.items()}; docs = {k: base.read(v) for k, v in extra.items()}
    parent_metadata_witness(extra, {role: {k: role + '_' + k for k in ancestry.PARENT_KEYS} for role in parents}, docs, policy)
    previous = {role: _closed_relative_qualification_parent(parents[role], next_role, H4_FACTORED_MODEL_FUNCTION)
                for role, next_role in (('initial', 'warm'), ('warm', 'cold'))}
    cold, warm = docs['cold_result'], previous['warm']['plan']; cold_plan = docs['cold_plan']
    need(cold_plan['model_function'] == H4_FACTORED_MODEL_FUNCTION and cold_plan['role'] == 'cold' and cold['complete'] is True
         and cold['counts'] == cold_plan['limits'] and cold['metadata_identity'] == cold_plan['metadata']
         and all(cold[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and all(cold['cold_replay'][k] is True for k in ('fresh_process', 'full10_bitexact', 'outside_bitexact'))
         and cold_plan['inputs'][cold_plan['qualification_parent']['plan']] == parents['warm']['plan']
         and warm['inputs'][warm['qualification_parent']['plan']] == parents['initial']['plan']
         and base.read(cold['checkpoints']['REPLAYED_CURSOR002']['receipt'])['proof']
             == base.read(docs['warm_result']['checkpoints']['REFERENCE_CURSOR002']['receipt'])['proof'], 'H4_SCI_COLD_CHAIN')
    args = h4_factored_qualification_inputs(); facts = h4_factored_qualification_metadata(args['inputs'], args['parents'], args['architecture'])
    need(facts['model_contract'] == accepted['model_contract'] and facts['model_contract']['contract_sha256'] == adopted['model_contract_sha256']
         and base.sha(base.REPO / MODEL_PATH) == docs['initial_plan']['source_owners'][MODEL_PATH]
         and all(all(docs[role + '_plan']['inputs'].get(k) == v for k, v in args['inputs'].items())
             and docs[role + '_plan']['metadata']['model_contract'] == facts['model_contract'] for role in ('initial', 'warm', 'cold')), 'H4_SCI_UNCHANGED_MODEL_DATA')
    inputs = {**args['inputs'], **extra, 'qualification_acceptance': acceptance, 'scientific_design': design,
              'timing_proof': adopted['budget']['timing_proof'], 'reference_projection': node['next_scientific_trial']['reference_projection']}
    initial = docs['initial_result']; pairs = {(v['path'], v['sha256']) for role in parents for label in ('SOURCE', 'FINAL') for v in docs[role + '_' + label + '_manifest']['files']}
    for key in ('factory_reference', 'initial_score'):
        _qualification_extra(inputs, key, initial[key], pairs)
    factory = base.read(inputs['factory_reference'])
    need(factory['model_contract'] == facts['model_contract'] and factory['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and factory['initial_score'] == accepted['fresh_INITIAL']['actual_initial_score'] == inputs['initial_score'] and initial['encoded_component_prior_bit_exact'] is True
         and factory['factory_state'] == initial['whole_state_before'] == initial['whole_state_after'] and len(factory['optimizer_parameter_names']) == 557
         and all(factory[k] == facts[k] for k in ('FIT_rows', 'known_rows', 'unknown_rows', 'class_counts', 'FIT_issue_ns_sha256', 'FIT_source_rows_sha256', 'common_known_mask_sha256'))
         and all(factory[k] == inputs[k] for k in (*H4_QUALIFICATION_DATA_REFS, 'factorization_design')), 'H4_SCI_OWN_INITIAL_FACTORY')
    reference = docs['reference_plan']; ancestry.validate_plan(reference)
    reference_inputs = dict(reference['inputs'])
    for role, keys in reference['parents'].items():
        gate = policy[base.read(reference_inputs[keys['plan']])['stage']]
        reference_inputs.update({role + '_SOURCE_' + key: value for key, value in gate['SOURCE_backup'].items()})
    reference_docs = {k: base.read(v) for k, v in reference_inputs.items() if Path(v['path']).suffix == '.json'}
    parent_metadata_witness(reference_inputs, reference['parents'], reference_docs, policy)
    ancestry.validate_paired_mean_metadata(reference, reference_docs)
    inputs.update({'reference_' + k: v for k, v in reference_inputs.items() if Path(v['path']).suffix == '.json'})
    event = docs['events_result']; score = event['folds']['F1']['populations']['score']; schema = event['folds']['F1']['model_schema']
    need(score['arrays'] == adopted['SCORE']['original_arrays'] and score['certificate'] == adopted['SCORE']['original_certificate']
         and schema == adopted['SCORE']['original_model_schema'] == base.read(inputs['task_contract'])['source_schema'], 'H4_SCI_ORIGINAL_SCORE_REFS')
    inputs.update(score_source_arrays=score['arrays'], score_source_certificate=score['certificate'], score_source_schema=schema, score_coverage=event['coverage'])
    cert = base.read(inputs['score_source_certificate']); fold = base.read(inputs['fold_manifest'])
    need(cert['population_role'] == 'SCORE' and cert['fold_id'] == 'F1' and cert['rows'] == fold['score']['rows'] == 70881
         and cert['lower_ns'] == adopted['SCORE']['lower_ns'] == facts['fit_cutoff_ns'] and cert['upper_ns'] == adopted['SCORE']['upper_ns']
         and cert['issue_ns_sha256'] == fold['score']['issue_ns_sha256'] and cert['source_rows_sha256'] == fold['score']['source_rows_sha256']
         and cert['model_schema'] == schema and cert['target_contract_sha256'] == facts['model_contract']['original_target_contract_sha256'], 'H4_SCI_ORIGINAL_SCORE_AXIS')
    coverage = base.read(inputs['score_coverage'])['own_fold_populations']['F1_SCORE']['whole_population']['H4']
    need(coverage['full_path_ATR_usable'] == adopted['SCORE']['known_H4_rows'] == 60694 and coverage['full_path_unknown'] == adopted['SCORE']['UNKNOWN_H4_rows'] == 10187,
         'H4_SCI_ORIGINAL_SCORE_COVERAGE')
    projection = base.read(inputs['reference_projection'])
    need(projection['scientific_design'] == design and projection['source_schema'] == schema
         and projection['status'] == 'ADOPTED_BEFORE_NEW_SCORE_SOURCE_IMPLEMENTATION', 'H4_SCI_ADOPTED_REFERENCE_PROJECTION')
    need(set(H4_SCI_SOURCE_KEYS) <= set(cert['array_headers']) and all(cert['array_headers'][key]['shape'][0] == 70881 for key in H4_SCI_SOURCE_KEYS), 'H4_SCI_SOURCE_HEADERS')
    inputs.update(state_score_arrays=fold['score']['arrays'], state_score_certificate=fold['score']['certificate'])
    for role, private in [('episode_context', 'EPISODE_CONTEXT'), ('episode_association', 'EPISODE_READOUT')]:
        result = docs[role + '_result']; descriptor = result['identity']['SCORE_descriptor']
        need(result['identity']['fold_id'] == 'F1' and result['identity']['population_role'] == 'SCORE'
             and all(descriptor[k] == cert[k] for k in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256'))
             and result['identity']['inputs']['score_population_certificate'] == inputs['score_source_certificate'], 'H4_SCI_GROUP_AXIS:' + role)
        inputs[role + '_arrays'] = result['private_arrays'][private]['arrays']
    context, association = docs['episode_context_result'], docs['episode_association_result']
    headers = context['private_arrays']['EPISODE_CONTEXT']['array_headers']; ledger_headers = association['private_arrays']['EPISODE_READOUT']['array_headers']
    need(headers['close_ns']['sha256'] == cert['issue_ns_sha256'] and headers['source_rows']['sha256'] == cert['source_rows_sha256']
         and headers['legs']['sha256'] == context['context']['legs_sha256']
         and context['context']['episode_identity']['read_end_exclusive_ns'] == cert['upper_ns']
         and all(ledger_headers[H4_ASSOCIATION_PREFIX + key]['shape'] == [70881, 5, 2] for key in H4_ASSOCIATION_KEYS), 'H4_SCI_GROUP_HEADERS')
    need(context['context']['legs_sha256'] == association['context']['legs_sha256']
         == association['readout']['reports']['whole_close_episode_association']['episode_legs_sha256']
         and association['readout']['reports']['whole_close_episode_association']['own_event_readout_issue_sha256'] == cert['issue_ns_sha256'], 'H4_SCI_GROUP_PROVENANCE')
    primary = projection['original_primary_control']; primary_result = reference_docs['primary_result']; model_schema = base.read(schema)
    need(primary['name'] == 'original_primary_linear_logistic_H4_raw_coordinate_reference' and primary['source_kind'] == primary_result['kind'] == 'linear_logistic'
         and primary['source_result'] == reference_inputs['primary_result']
         and all(model_schema['regression'][index]['name'] == name for name, index in primary['source_coordinate_names'].items()), 'H4_SCI_PRIMARY_REFERENCE_IDENTITY')
    controls = {}
    for role, descriptor in reference['payloads'].items():
        if role != 'primary' and not role.startswith('prediction_'): continue
        headers = reference['primary_headers'] if role == 'primary' else ancestry.at(reference_docs[descriptor['metadata_key']], descriptor['headers_path'])
        name = 'original_primary_linear_logistic_H4_raw_coordinate_reference' if role == 'primary' else role.removeprefix('prediction_')
        key = 'control_' + name; inputs[key] = reference_inputs[descriptor['input_key']]
        required = ancestry.PRIMARY_CONSUMED if role == 'primary' else tuple(headers)
        need(headers['issue_ns']['sha256'] == cert['issue_ns_sha256'] and headers['source_rows']['sha256'] == cert['source_rows_sha256']
             and all(headers[k]['shape'][0] == 70881 for k in required), 'H4_SCI_CONTROL_AXIS:' + name)
        need(headers['issue_ns']['dtype'] == headers['source_rows']['dtype'] == '<i8'
             and ((role == 'primary' and headers['regression']['shape'] == headers['regression_prediction_valid']['shape'] == [70881, 35]
                 and headers['regression']['dtype'] == '<f8' and headers['regression_prediction_valid']['dtype'] == '|b1') or (role != 'primary' and headers['conditional_side_logits']['shape'] == headers['conditional_side_prediction_valid']['shape'] == [70881, 1]
                 and headers['conditional_side_logits']['dtype'] in ('<f4', '<f8') and headers['conditional_side_prediction_valid']['dtype'] == '|b1')), 'H4_SCI_CONTROL_HEADERS:' + name)
        controls[name] = {'input_key': key, 'array_headers': headers, 'consumed': list(required),
            'source_result': reference_inputs['primary_result' if role == 'primary' else descriptor['metadata_key']]}
    need(set(controls) == {'original_primary_linear_logistic_H4_raw_coordinate_reference', 'native_full_direction', *SCI_CONTROLS}, 'H4_SCI_SEVEN_CONTROLS')
    pairs |= {(v['path'], v['sha256']) for key, value in reference_docs.items() if key.endswith(('_FINAL_manifest', '_SOURCE_manifest')) for v in value['files']}
    required = ('score_source_arrays', 'score_source_certificate', 'score_source_schema', 'score_coverage', 'episode_context_arrays', 'episode_association_arrays', *(v['input_key'] for v in controls.values()))
    need(all((inputs[key]['path'], inputs[key]['sha256']) in pairs for key in required), 'H4_SCI_PUBLISHED_PARENT_MEMBERS')
    original_inputs, original = ancestry.h4_factored_original_reference_inputs()
    declared = adopted['evaluation']['original_H4_matched']
    need(original['model_contract']['contract_sha256'] == declared['original_model_contract_sha256']
         and original['SCORE_target_certificate'] == adopted['SCORE']['original_H4_projected_certificate']
         and adopted['SCORE']['cached_target_arrays_available'] is False
         and all(original['predictions'][key]['arrays'] == value['prediction']
             and original['predictions'][key]['array_headers'] == value['array_headers']
             and original['predictions'][key]['score'] == value['score'] for key, value in declared['packets'].items())
         and set(original['predictions']) == {'FIT_PASS001', 'FIT_PASS002', 'SCORE'}
         and all(original['model_contract'][k] == facts['model_contract'][k] for k in
             ('task_contract_sha256', 'target_certificate_sha256', 'fit_class_prior_sha256', 'FIT_issue_ns_sha256',
              'FIT_source_rows_sha256', 'common_known_mask_sha256', 'input_normalization_sha256')),
         'H4_FACTORED_SCI_EXACT_ORIGINAL_COMPARISON')
    inputs.update(original_inputs)
    return args, inputs, facts, parents, factory, docs, adopted, controls, original

def build_h4_factored_scientific_plan(*, name, source_owners, runtime, acceptance, design, issue_mix_design=None, temporal_design=None):
    if temporal_design is not None:
        need(issue_mix_design is None and design == temporal_design, 'H4_TEMPORAL_SCI_EXCLUSIVE_DESIGN')
        return _build_h4_temporal_scientific_plan(name=name, source_owners=source_owners, runtime=runtime, acceptance=acceptance, design=design)
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_scientific_execution
    need(type(name) is str and re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_SCI_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'H4_SCI_NAME')
    core.future_cuda_require_runtime(runtime); need(runtime['source_commit'] == base.git('rev-parse', 'HEAD'), 'H4_SCI_RUNTIME_SOURCE')
    with metadata_only():
        args, inputs, facts, parents, factory, docs, adopted, controls, original = _h4_factored_scientific_inputs(acceptance, design)
        procedure = base.read(inputs['procedure']); recipe = procedure['recipe']
        need(inputs['procedure'] == adopted['recipe_ref'] and recipe == adopted['recipe'] and args['architecture'] == adopted['architecture']
             and (recipe['passes'], recipe['train_batch_rows'], recipe['checkpoint_every_optimizer_updates'], recipe['scheduler']) == (2, 96, 256, None), 'H4_SCI_FIXED_RECIPE')
        base.read(inputs['timing_proof']); base.read(inputs['reference_projection'])
    limits = dict(adopted['derived_numerical_limits']); limits.update(frozen_prediction_packet_loads=7, SCORE_target_projections=1,
        SCORE_source_npz_decodes=1, SCORE_source_arrays_decoded=15, episode_npz_decodes=2, episode_arrays_decoded=5)
    original_packet_keys = []
    for descriptor in original['predictions'].values():
        matches = [key for key, value in inputs.items() if key.startswith('original_H4_') and value == descriptor['arrays']]
        need(len(matches) == 1, 'H4_FACTORED_SCI_THREE_EXACT_ORIGINAL_PACKETS')
        original_packet_keys.extend(matches)
    need(len(set(original_packet_keys)) == 3, 'H4_FACTORED_SCI_ORIGINAL_PACKET_ROLES')
    payloads = (*H4_QUALIFICATION_PAYLOADS, 'state_score_arrays', 'score_source_arrays', 'episode_context_arrays', 'episode_association_arrays',
                *(v['input_key'] for v in controls.values()),
                *original_packet_keys)
    cert = base.read(inputs['score_source_certificate'])
    plan = {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_scientific', 'model_function': H4_FACTORED_MODEL_FUNCTION,
        'name': name, 'stage': name.lower(), 'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners, 'inputs': inputs, 'parents': args['parents'],
        'scientific_parents': {role: {k: role + '_' + k for k in refs} for role, refs in parents.items()},
        'architecture': args['architecture'], 'seed': args['seed'], 'metadata': {**facts, 'runtime': runtime, 'SCORE_rows': 70881,
            'SCORE_known_rows': 60694, 'SCORE_unknown_rows': 10187, 'SCORE_issue_ns_sha256': cert['issue_ns_sha256'], 'SCORE_source_rows_sha256': cert['source_rows_sha256'], 'scientific_design': design, 'reference_projection': inputs['reference_projection']},
        'factory': factory, 'matched_original_H4': original, 'payload_keys': list(payloads), 'payload_stat': {k: payload_stat(inputs[k]) for k in payloads}, 'controls': controls, 'recipe': recipe,
        'schedule': {'passes': 2, 'batch_rows': 96, 'batches_per_pass': 628, 'logical_batches': 1256, 'update_flags': [True] * 1256,
            'shuffle': False, 'drop_last': False, 'tail_rows': 23, 'FIT_evaluation_after_updates': [628, 1256], 'FIT_evaluation_rows': 70579,
            'readout_batch_rows': 96, 'SCORE_evaluation_after_updates': [1256], 'checkpoint_after_updates': list(H4_SCI_CHECKPOINTS)},
        'path_summary_quantiles': SCI_QUANTILES, 'contact_at_update': 2, 'budget_basis': adopted['budget'],
        'execution': full_direction_cuda_scientific_execution(model_function=H4_FACTORED_MODEL_FUNCTION), 'max_invocations': 1, 'limits': limits,
        'training_authorized': True, 'main_fit_authorized': False, 'full_epoch_authorized': False, 'model_or_threshold_selection_authorized': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}

    return _h4_factored_issue_mix_plan(plan, issue_mix_design) if issue_mix_design is not None else plan

def _h4_factored_scientific_trajectory(plan, names, active, target, recipe):
    value = {'schema_version': SCHEMA + '_h4_factored_scientific_trajectory', 'model_function': H4_FACTORED_MODEL_FUNCTION,
        'model_contract': plan['metadata']['model_contract'], 'optimizer_parameter_names': names, 'schedule': plan['schedule'], 'recipe': recipe,
        'runtime_compatibility': {k: plan['metadata']['runtime'][k] for k in ('library_versions', 'gpu')},
        **{k: plan['inputs'][k] for k in (('normalization', *H4_TEMPORAL_INITIAL_REFS, 'scientific_design')
            if _h4_temporal_scientific_profile(plan) else ('normalization', *H4_QUALIFICATION_DATA_REFS, 'scientific_design', 'factorization_design'))},
        'known_sampler_rows_sha256': base.digest(active), 'common_known_mask_sha256': base.digest(target['preference_mask']),
        'FIT_active_issue_ns_sha256': base.digest(target['issue_ns'][active]), 'initial_factory_reference': plan['inputs']['factory_reference']}
    batch = plan['schedule']['batch_rows']; value['canonical_batch_bindings'] = []
    for index in range(plan['schedule']['batches_per_pass']):
        take = active[index * batch:min((index + 1) * batch, len(active))]
        value['canonical_batch_bindings'].append({'canonical_active_batch': index, 'rows': len(take),
            'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    return value

def _h4_factored_scientific_readout(model, ctx, target, plan, root, name, counts, *, score=False):
    import torch
    from gx1.audit.native_ta_feature_evidence_v1 import h4_factored_preference_score_sums
    before, outside = cuda_state(model), _qualification_outside(model); n = ctx['rows']; batch = plan['schedule']['readout_batch_rows']; began = time.monotonic()
    logits, valid = np.empty((n, 2), np.float32), np.empty((n, 1), bool)
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0, n, batch):
                take = np.arange(left, min(left + batch, n), dtype=np.int64); output = _h4_factored_qualification_forward(model, data.packet(ctx, take)['features'])
                counts['NN_forwards'] += 1; counts['provider_packet_gathers'] += 1; counts['forward_rows'] += len(take)
                if score: counts['SCORE_rows'] += len(take)
                logits[take] = output['h4_preference_component_logits'].cpu().numpy(); valid[take] = output['h4_preference_prediction_valid'].cpu().numpy()
    finally:
        for key, module in model.named_modules(): module.training = before['modes'][key]
    metric = h4_factored_preference_score_sums(component_logits=logits, initial_component_logits_float32=np.asarray(model.research_objective['initial_component_logits_float32'], np.float32), prediction_valid=valid, target_class=target['preference_class'],
        target_known=target['preference_mask'], class_prior=base.read(plan['inputs']['h4_fit_class_prior']))
    need(valid.all() and metric['known_valid_rows'] == plan['metadata']['SCORE_known_rows' if score else 'known_rows']
         and cuda_state(model) == before and _qualification_outside(model) == outside, 'H4_SCI_READOUT_SUPPORT_NONMUTATION')
    arrays = {'issue_ns': target['issue_ns'], 'source_rows': target['source_rows'], 'h4_preference_component_logits': logits, 'h4_preference_prediction_valid': valid}
    pred = _publish_qualification_npz(root, name + '.npz', arrays)
    pred.update(model_function=H4_FACTORED_MODEL_FUNCTION, model_contract_sha256=model.research_objective['contract_sha256'],
        task_contract=plan['inputs']['task_contract'], fit_class_prior=plan['inputs']['h4_fit_class_prior'],
        population_role=('CONTROL' if _h4_temporal_scientific_profile(plan) else 'SCORE') if score else 'FIT', rows=n)
    report = {'schema_version': SCHEMA + '_h4_factored_scientific_readout', 'model_function': H4_FACTORED_MODEL_FUNCTION, 'rows': n, 'known_rows': metric['known_valid_rows'], 'unknown_rows': metric['unknown_rows'], 'metrics': metric,
        'prediction': pred, 'full_state_before': before, 'full_state_after': cuda_state(model), 'state_RNG_modes_buffers_preserved': True,
        'issue_ns_sha256': base.digest(target['issue_ns']), 'source_rows_sha256': base.digest(target['source_rows']),
        'common_known_mask_sha256': base.digest(target['preference_mask']), 'elapsed_seconds': time.monotonic() - began}
    return pred, report, base.publish_json(root, name + '_SCORE.json', report), arrays


def _h4_factored_scientific_score_context(plan, fit_ctx, counts):
    ctx, target = _h4_scientific_score_context(plan, fit_ctx, counts)
    need(ctx['h4_score_certificate'] == base.read(plan['matched_original_H4']['SCORE_target_certificate']),
         'H4_FACTORED_SCI_EXACT_ORIGINAL_SCORE_CERTIFICATE')
    return ctx, target



def _h4_factored_scientific_diagnostics(plan, score_ctx, target, prediction, metadata, fit_scores, counts, *, fit_predictions, fit_prediction_metadata, fit_target, fit_certificate):
    from gx1.audit.native_ta_feature_evidence_v1 import review_h4_factored_preference_outputs
    from gx1.audit.native_ta_feature_evidence_v1 import h4_factored_preference_comparative_scores
    inputs = plan['inputs']; controls = {}; original = plan['matched_original_H4']; original_predictions = {}
    for population, descriptor in original['predictions'].items():
        packet = _h4_scientific_views(descriptor['arrays'], descriptor['array_headers'],
            ('issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid'))
        original_predictions[population] = packet
        counts['matched_original_prediction_packet_loads'] += 1
        counts['matched_original_prediction_arrays_decoded'] += len(packet)
    for name, descriptor in plan['controls'].items():
        packet = _h4_scientific_views(inputs[descriptor['input_key']], descriptor['array_headers'], descriptor['consumed'])
        controls[name] = _h4_scientific_control(plan, name, packet); counts['frozen_prediction_packet_loads'] += 1
    context, association = (base.read(inputs[k + '_result']) for k in ('episode_context', 'episode_association'))
    private = context['private_arrays']['EPISODE_CONTEXT']; legs = _h4_scientific_views(inputs['episode_context_arrays'], private['array_headers'], ('legs',))
    association_headers = association['private_arrays']['EPISODE_READOUT']['array_headers']
    names = [H4_ASSOCIATION_PREFIX + key for key in H4_ASSOCIATION_KEYS]
    ledger = _h4_scientific_views(inputs['episode_association_arrays'], association_headers, names)
    counts['episode_npz_decodes'] += 2; counts['episode_arrays_decoded'] += 1 + len(ledger)
    episode = context['context']; episode_context = {'contract': episode['episode_contract'], 'identity': episode['episode_identity'],
        'legs': legs['legs'], 'legs_sha256': episode['legs_sha256'], 'array_headers': private['array_headers'],
        'provenance': {'result': inputs['episode_context_result'], 'arrays': inputs['episode_context_arrays']}}
    episode_association = {'arrays': {key: ledger[H4_ASSOCIATION_PREFIX + key] for key in H4_ASSOCIATION_KEYS},
        'array_headers': {key: association_headers[H4_ASSOCIATION_PREFIX + key] for key in H4_ASSOCIATION_KEYS},
        'metadata': association['readout']['reports']['whole_close_episode_association'],
        'provenance': {'result': inputs['episode_association_result'], 'arrays': inputs['episode_association_arrays']}}
    provenance = {'source_arrays': inputs['score_source_arrays'], 'source_certificate': inputs['score_source_certificate'],
        'source_schema': inputs['score_source_schema'], 'fit_task_contract': inputs['task_contract'], 'fit_target_certificate': inputs['h4_fit_certificate'],
        'fit_class_prior': inputs['h4_fit_class_prior'], 'design': inputs['scientific_design'], 'reference_projection': inputs['reference_projection'],
        'context_result': inputs['episode_context_result'], 'context_arrays': inputs['episode_context_arrays'],
        'association_result': inputs['episode_association_result'], 'association_arrays': inputs['episode_association_arrays'], 'own_prediction': metadata['arrays']}
    report = review_h4_factored_preference_outputs(predictions=prediction, prediction_array_headers=metadata['array_headers'],
        model_contract=plan['metadata']['model_contract'], targets=target, target_certificate=score_ctx['h4_score_certificate'],
        source_arrays=score_ctx['h4_source_events'], source_certificate=base.read(inputs['score_source_certificate']),
        fit_task_contract=base.read(inputs['task_contract']), fit_target_certificate=base.read(inputs['h4_fit_certificate']),
        fit_class_prior=base.read(inputs['h4_fit_class_prior']),
        matched_original_predictions=original_predictions['SCORE'],
        matched_original_array_headers=original['predictions']['SCORE']['array_headers'],
        matched_original_model_contract=original['model_contract'], path_summary_quantiles=plan['path_summary_quantiles'], max_rows=plan['metadata']['SCORE_rows'],
        provenance=provenance, controls=controls, episode_context=episode_context, episode_association=episode_association)
    own_predictions = {**fit_predictions, 'SCORE': prediction}
    own_headers = {**{key: value['array_headers'] for key, value in fit_prediction_metadata.items()}, 'SCORE': metadata['array_headers']}
    comparison_provenance = {**provenance, 'matched_original_H4': original,
        'own_FIT_predictions': fit_prediction_metadata, 'own_SCORE_prediction': metadata}
    comparative = h4_factored_preference_comparative_scores(
        own_predictions_by_population=own_predictions, own_prediction_array_headers_by_population=own_headers,
        original_predictions_by_population=original_predictions,
        original_prediction_array_headers_by_population={key: value['array_headers'] for key, value in original['predictions'].items()},
        targets_by_population={'FIT': fit_target, 'SCORE': target},
        target_certificates_by_population={'FIT': fit_certificate, 'SCORE': score_ctx['h4_score_certificate']},
        fit_task_contract=base.read(inputs['task_contract']), fit_class_prior=base.read(inputs['h4_fit_class_prior']),
        model_contract=plan['metadata']['model_contract'], original_model_contract=original['model_contract'],
        provenance=comparison_provenance, max_rows=plan['metadata']['SCORE_rows'])
    return {'model_function': H4_FACTORED_MODEL_FUNCTION, 'H4_forecast_and_path_report': report, 'fixed_FIT_and_SCORE_matched_H4_comparison': comparative, 'FIT_curves': fit_scores,
        'initial_score_reused': inputs['initial_score'], 'SCORE_target_certificate': score_ctx['h4_score_certificate'],
        'no_model_or_threshold_selected': True, 'economic_edge_proven': False}


H4_ISSUE_MIX_VARIANT = 'deterministic_issue_mix'
H4_ISSUE_MIX_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FACTORED_ISSUE_MIX_DESIGN_001.json',
    'sha256': '589c4a0a3817bd38d364f9e62da08a1aabd176ff7f30e3d8d5e6b7148def164c'}


def _h4_issue_mix_schedule(control, *, known_rows, seed, canonical_active_rows_sha256):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need('variant' not in control and control['shuffle'] is False and control['drop_last'] is False
         and all(type(value) is int and value > 0 for value in (known_rows, seed, control['batch_rows'], control['passes'], control['batches_per_pass']))
         and 0 < control['tail_rows'] <= control['batch_rows']
         and known_rows == (control['batches_per_pass'] - 1) * control['batch_rows'] + control['tail_rows']
         and control['logical_batches'] == control['passes'] * control['batches_per_pass']
         and control['update_flags'] == [True] * control['logical_batches'], 'H4_ISSUE_MIX_CONTROL_GEOMETRY')
    private = np.random.Generator(np.random.PCG64(seed)); takes = []; raw_hashes = []; stream_hashes = []
    for _ in range(control['passes']):
        raw = private.permutation(known_rows).astype(np.int64); raw_hashes.append(core.state_sha(raw)); parts = []
        for left in range(0, known_rows, control['batch_rows']):
            take = np.sort(raw[left:min(left + control['batch_rows'], known_rows)])
            need(len(take) > 0 and np.all(np.diff(take) > 0), 'H4_ISSUE_MIX_SORTED_PARTITION')
            takes.append(take.tolist()); parts.append(take)
        stream = np.concatenate(parts)
        need(np.array_equal(np.sort(stream), np.arange(known_rows, dtype=np.int64)), 'H4_ISSUE_MIX_PASS_BIJECTION')
        stream_hashes.append(core.state_sha(stream))
    need(len(takes) == control['logical_batches'], 'H4_ISSUE_MIX_LOGICAL_BATCH_COUNT')
    value = {**control, 'variant': H4_ISSUE_MIX_VARIANT, 'shuffle': True, 'generator': 'private_numpy_Generator_PCG64',
        'seed': seed, 'known_rows': known_rows, 'canonical_active_rows_sha256': canonical_active_rows_sha256,
        'position_takes': takes, 'position_take_sha256_by_logical_batch': [core.state_sha(np.asarray(take, np.int64)) for take in takes],
        'raw_permutation_sha256_by_pass': raw_hashes, 'sorted_partition_stream_sha256_by_pass': stream_hashes}
    return {**value, 'schedule_sha256': core.state_sha(value)}


def _h4_issue_mix_validate_schedule(schedule, control):
    need(type(schedule.get('position_takes')) is list
         and all(type(take) is list and all(type(index) is int for index in take) for take in schedule['position_takes']),
         'H4_ISSUE_MIX_TYPED_POSITIONS')
    need(schedule == _h4_issue_mix_schedule(control, known_rows=schedule['known_rows'], seed=schedule['seed'],
        canonical_active_rows_sha256=schedule['canonical_active_rows_sha256']), 'H4_ISSUE_MIX_EXACT_SCHEDULE')
    return schedule


def _h4_factored_issue_mix_plan(plan, design_ref):
    need(design_ref == H4_ISSUE_MIX_DESIGN, 'H4_ISSUE_MIX_PINNED_DESIGN')
    policy = json.loads(base.POLICY.read_text()); adopted = base.read(design_ref)
    node = policy['current_work'][WORK_KEY]['next_H4_factored_issue_mix_candidate']
    need(node['design'] == design_ref and adopted['schema_version'] == 'gx1_H4_factored_issue_mix_design_v1'
         and adopted['status'] == 'ADOPTED_SOURCE_QUALIFICATION_ONLY_NO_PLAN_ADMISSION'
         and adopted['fixed']['model_function'] == plan['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and adopted['fixed']['recipe'] == plan['recipe'] and adopted['fixed']['architecture'] == plan['architecture']
         and adopted['retained_original_scientific_design'] == plan['inputs']['scientific_design']
         and adopted['execution'] == plan['execution']
         and (adopted['batch_layout']['known_rows'], adopted['batch_layout']['full_FIT_rows'], adopted['batch_layout']['unknown_FIT_rows'],
              adopted['batch_layout']['passes'], adopted['batch_layout']['batches_per_pass'], adopted['batch_layout']['train_batch_rows'],
              adopted['batch_layout']['tail_rows'], adopted['batch_layout']['optimizer_updates'], adopted['batch_layout']['seed'])
             == (60215, 70579, 10364, 2, 628, 96, 23, 1256, 20260911), 'H4_ISSUE_MIX_ONLY_LAYOUT_CHANGE')
    control = base.read(adopted['control_plan']); gate = policy[control['stage']]
    refs = {key: gate[key] for key in ('plan', 'claim', 'result', 'terminal')}
    refs.update({label + '_' + key: gate[label + '_backup'][key] for label in ('SOURCE', 'FINAL') for key in ('receipt', 'manifest')})
    need(refs['plan'] == adopted['control_plan'] and refs['result'] == adopted['control_result']
         and refs['terminal'] == adopted['control_terminal'], 'H4_ISSUE_MIX_PRIMARY_CONTROL_REFS')
    inputs = {'issue_mix_control_' + key: value for key, value in refs.items()}
    documents = {key: base.read(value) for key, value in inputs.items()}
    parents = {'issue_mix_control': {key: 'issue_mix_control_' + key for key in ancestry.PARENT_KEYS}}
    parent_metadata_witness(inputs, parents, documents, policy)
    result = documents['issue_mix_control_result']
    identity_keys = ('procedure', 'normalization', 'input_binding', 'fold_manifest', 'feature_archive', 'state_fit_arrays',
        *H4_QUALIFICATION_DATA_REFS, 'factorization_design')
    need(control['model_function'] == result['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and 'variant' not in control['schedule'] and control['schedule']['shuffle'] is False
         and control['recipe'] == plan['recipe'] and control['architecture'] == plan['architecture']
         and control['factory'] == plan['factory'] and control['metadata']['model_contract'] == plan['metadata']['model_contract']
         and all(control['inputs'][key] == plan['inputs'][key] for key in identity_keys)
         and control['limits'] == plan['limits'] and result['counts'] == control['limits']
         and result['qualification_weights_loaded'] is False
         and all(result[key] is True for key in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')),
         'H4_ISSUE_MIX_UNCHANGED_FUNCTION_AND_COHORT')
    members = {(v['path'], v['sha256']) for v in documents['issue_mix_control_FINAL_manifest']['files']}
    for name in ('FIT_PASS001', 'FIT_PASS002', 'SCORE_PREDICTIONS'):
        binding = base.ref(Path(control['output_root']) / (name + '_SCORE.json'))
        need((binding['path'], binding['sha256']) in members, 'H4_ISSUE_MIX_PRIMARY_PROPER_MEMBER')
        saved = base.read(binding)
        need(saved['prediction']['model_function'] == H4_FACTORED_MODEL_FUNCTION
             and saved['prediction']['model_contract_sha256'] == plan['metadata']['model_contract']['contract_sha256']
             and saved['state_RNG_modes_buffers_preserved'] is True and saved['full_state_before'] == saved['full_state_after'],
             'H4_ISSUE_MIX_PRIMARY_PROPER_IDENTITY')
        if name.startswith('FIT_'): need(saved == result['FIT_scores'][name], 'H4_ISSUE_MIX_PRIMARY_FIT_SCORE')
        else: need(binding == result['SCORE_score'], 'H4_ISSUE_MIX_PRIMARY_SCORE')
        inputs['issue_mix_control_' + name + '_score'] = binding
    inputs['issue_mix_control_diagnostics'] = result['diagnostics']
    need((result['diagnostics']['path'], result['diagnostics']['sha256']) in members, 'H4_ISSUE_MIX_PRIMARY_DIAGNOSTIC_MEMBER')
    plan['inputs'].update(inputs, issue_mix_design=design_ref)
    plan['schedule'] = _h4_issue_mix_schedule(plan['schedule'], known_rows=60215, seed=plan['recipe']['seed'],
        canonical_active_rows_sha256=plan['metadata']['model_contract']['active_FIT_rows_sha256'])
    plan['metadata']['issue_mix_design'] = design_ref
    return plan


def _h4_issue_mix_batch(schedule, active, target, cursor):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(type(cursor) is int and 1 <= cursor <= schedule['logical_batches'], 'H4_ISSUE_MIX_CURSOR')
    positions = np.asarray(schedule['position_takes'][cursor - 1], np.int64)
    need(positions.ndim == 1 and len(positions) > 0 and np.all(np.diff(positions) > 0)
         and int(positions[0]) >= 0 and int(positions[-1]) < len(active)
         and core.state_sha(positions) == schedule['position_take_sha256_by_logical_batch'][cursor - 1],
         'H4_ISSUE_MIX_RUNTIME_POSITIONS')
    take = active[positions]
    need(np.all(target['preference_mask'][take]) and np.all(target['preference_available_ns'][take] >= target['issue_ns'][take]),
         'H4_ISSUE_MIX_GENUINE_KNOWN_ROWS')
    return (cursor - 1) % schedule['batches_per_pass'], take


def _h4_issue_mix_trajectory(plan, names, active, target, recipe):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    before_rng = core.state_sha(core.training_rng())
    temporal = _h4_temporal_scientific_profile(plan)
    control = {'schedule': _h4_temporal_scientific_control_schedule(base.read(plan['inputs']['temporal_scientific_design']))} if temporal else base.read(plan['inputs']['issue_mix_control_plan'])
    schedule = _h4_issue_mix_validate_schedule(plan['schedule'], control['schedule'])
    need(schedule['seed'] == recipe['seed'] and active.dtype == np.int64 and np.array_equal(active, np.flatnonzero(target['preference_mask']).astype(np.int64))
         and len(active) == schedule['known_rows'] and base.digest(active) == schedule['canonical_active_rows_sha256']
         and base.digest(target['issue_ns']) == plan['metadata']['FIT_issue_ns_sha256']
         and base.digest(target['source_rows']) == plan['metadata']['FIT_source_rows_sha256']
         and base.digest(target['preference_mask']) == plan['metadata']['common_known_mask_sha256'],
         'H4_ISSUE_MIX_CANONICAL_ACTIVE_JOIN')
    value = _h4_factored_scientific_trajectory(plan, names, active, target, recipe)
    value.update(schema_version=SCHEMA + '_h4_factored_issue_mix_trajectory',
        **({'temporal_scientific_design': plan['inputs']['temporal_scientific_design']} if temporal else
           {'issue_mix_design': plan['inputs']['issue_mix_design'], 'primary_layout_control': plan['inputs']['issue_mix_control_plan']}))
    value['canonical_reference_batch_bindings'] = value.pop('canonical_batch_bindings'); bindings = []
    for cursor in range(1, schedule['logical_batches'] + 1):
        index, take = _h4_issue_mix_batch(schedule, active, target, cursor)
        need(np.all(target['preference_available_ns'][take] < plan['metadata']['fit_cutoff_ns']), 'H4_ISSUE_MIX_TARGET_MATURITY')
        bindings.append({'logical_index': cursor - 1, 'pass_index': (cursor - 1) // schedule['batches_per_pass'] + 1,
            'mixed_batch_in_pass': index, 'sampler_layout': H4_ISSUE_MIX_VARIANT, 'rows': len(take),
            'position_take_sha256': schedule['position_take_sha256_by_logical_batch'][cursor - 1],
            'canonical_active_indices_sha256': core.state_sha(take),
            'issue_ns_sha256': base.digest(target['issue_ns'][take]), 'source_rows_sha256': base.digest(target['source_rows'][take])})
    value['mixed_batch_bindings'] = bindings
    need(core.state_sha(core.training_rng()) == before_rng, 'H4_ISSUE_MIX_GLOBAL_RNG_UNCHANGED')
    return value


def _h4_issue_mix_primary_comparison(plan, diagnostic):
    saved = base.read(plan['inputs']['issue_mix_control_diagnostics'])['fixed_FIT_and_SCORE_matched_H4_comparison']
    current = diagnostic['fixed_FIT_and_SCORE_matched_H4_comparison']
    def cell(own, control):
        keys = ('full_rows', 'known_rows', 'UNKNOWN_rows', 'paired_known_valid_rows', 'paired_known_valid_mask_sha256')
        need(all(own[key] == control[key] for key in keys), 'H4_ISSUE_MIX_PRIMARY_PAIRED_COHORT')
        new, old = own['own_full_support'], control['own_full_support']
        need(all(new[key] == old[key] for key in ('known_valid_rows', 'prediction_valid_rows', 'true_class_counts', 'own_FIT_prior', 'encoded_INITIAL'))
             and new['conditional_UP_DOWN']['selected_mask_sha256'] == old['conditional_UP_DOWN']['selected_mask_sha256'],
             'H4_ISSUE_MIX_PRIMARY_PRIOR_AND_CONDITIONAL_COHORT')
        joint, old_joint = new['model'], old['model']; side, old_side = new['conditional_UP_DOWN']['model'], old['conditional_UP_DOWN']['model']
        return {**{key: own[key] for key in keys}, 'joint': {'issue_mix': joint, 'chronological_control': old_joint,
            'issue_mix_minus_control': {key: joint[key] - old_joint[key] if joint[key] is not None else None for key in ('NLL', 'multiclass_Brier')}},
            'conditional_UP_DOWN': {'issue_mix': side, 'chronological_control': old_side,
                'issue_mix_minus_control': {key: side[key] - old_side[key] if side[key] is not None else None for key in ('NLL', 'two_class_Brier')}}}
    populations = {}
    for population in ('FIT_PASS001', 'FIT_PASS002', 'SCORE'):
        own, control = current['populations'][population], saved['populations'][population]
        name = 'SCORE_PREDICTIONS' if population == 'SCORE' else population
        need(control['own_full_support'] == base.read(plan['inputs']['issue_mix_control_' + name + '_score'])['metrics']
             and set(own['per_UTC_month']) == set(control['per_UTC_month']), 'H4_ISSUE_MIX_PRIMARY_EXACT_SAVED_PROPER')
        populations[population] = {**cell(own, control), 'per_UTC_month': {
            month: cell(own['per_UTC_month'][month], control['per_UTC_month'][month]) for month in own['per_UTC_month']}}
    return {'primary_control_plan': plan['inputs']['issue_mix_control_plan'], 'primary_control_result': plan['inputs']['issue_mix_control_result'],
        'populations': populations, 'all_fixed_passes_and_UTC_months_reported': True,
        'scope': 'Same factored function and full cohorts; only training batch layout differs. Original H4 and frozen research references remain additional controls.',
        'model_or_threshold_selected': False, 'economic_edge_proven': False}


H4_TEMPORAL_INITIAL_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_TEMPORAL_FACTORED_INITIAL_DESIGN_001.json',
    'sha256': '3d43d245cdabd6e46efda5273562cad4b12763f660ae4927ffdd90312b4e4354'}
H4_TEMPORAL_INITIAL_REFS = ('task_contract', 'h4_fit_certificate', 'h4_fit_class_prior',
    'factorization_design', 'fold_manifest', 'temporal_cohort_binding',
    'temporal_data_binding_design', 'temporal_initial_design')


def _h4_temporal_initial_profile(plan):
    markers = {'temporal_initial_design', 'temporal_cohort_binding', 'temporal_data_binding_design'}
    profile = plan.get('qualification_profile'); inputs = plan.get('inputs', {})
    if profile is None and not markers.intersection(inputs):
        return False
    need(profile == 'h4_temporal_initial' and markers <= set(inputs)
         and inputs['temporal_initial_design'] == H4_TEMPORAL_INITIAL_DESIGN
         and plan.get('kind') == 'cuda_qualification' and plan.get('role') == 'initial'
         and plan.get('model_function') == H4_FACTORED_MODEL_FUNCTION, 'H4_TEMPORAL_INITIAL_ONLY')
    return True


def _h4_temporal_initial_design(binding):
    need(binding == H4_TEMPORAL_INITIAL_DESIGN, 'H4_TEMPORAL_INITIAL_DESIGN_REFERENCE')
    value = base.read(binding)
    need(value['schema_version'] == 'gx1_H4_temporal_factored_initial_design_v1'
         and value['status'] == 'ADOPTED_SOURCE_PREPARATION_ONLY_NO_MODEL_ADMISSION'
         and value['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and value['factorization_design'] == H4_FACTORED_DESIGN
         and (value['rows'], value['known_rows'], value['unknown_rows'], value['class_counts'],
              value['fit_cutoff_ns'], value['reference_seed']) ==
             (34926, 29774, 5152, [7296, 7890, 14588], 1625097600000000000, 20260911)
         and value['initial_geometry'] == {'batch_rows': 96, 'batches': 364, 'forward_rows': 34926,
             'tail_rows': 78, 'optimizer_updates': 0}
         and value['known_axis_geometry'] == {'batches': 311, 'rows': 29774, 'tail_rows': 14}
         and all(value[k] is False for k in ('initial_forward_authorized', 'training_authorized',
             'statistics_refit_authorized', 'TEST_authorized', 'whole_goal_complete')),
         'H4_TEMPORAL_INITIAL_DESIGN')
    return value


def _h4_temporal_initial_inputs(design_ref):
    from gx1.models.native_m5_price_path_research_v1 import SOURCE_RECIPES
    design = _h4_temporal_initial_design(design_ref); policy = json.loads(base.POLICY.read_text())
    node = policy['current_work'][WORK_KEY]['next_FIT_temporal_generalization_diagnosis']
    candidate = node['initial_candidate']; gate = policy[base.read(design['statistics_plan'])['stage']]
    need(candidate['design'] == design_ref and node['statistics_plan'] == gate['plan'] == design['statistics_plan']
         and node['statistics_result'] == gate['result'] == design['statistics_result']
         and node['statistics_manifest'] == design['temporal_manifest'], 'H4_TEMPORAL_INITIAL_ADOPTED_DATA')
    refs = {k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')}
    refs.update({'FINAL_' + k: gate['FINAL_backup'][k] for k in ('receipt', 'manifest')})
    parents = {'temporal_data': {k: 'temporal_data_' + k for k in refs}}
    inputs = {'temporal_data_' + k: v for k, v in refs.items()}
    inputs.update({'temporal_data_SOURCE_' + k: gate['SOURCE_backup'][k] for k in ('receipt', 'manifest')})
    manifest = base.read(design['temporal_manifest']); parent = base.read(manifest['base_fold_manifest'])
    inputs.update(temporal_initial_design=design_ref, temporal_data_binding_design=design['data_binding_design'],
        temporal_cohort_binding=design['cohort_binding'], fold_manifest=design['temporal_manifest'],
        normalization=design['normalization'], input_binding=design['input_binding'],
        task_contract=design['H4_task_contract'], h4_fit_certificate=design['H4_fit_certificate'],
        h4_fit_class_prior=design['H4_fit_prior'], h4_fit_arrays=design['H4_fit_arrays'],
        factorization_design=design['factorization_design'], source_snapshot=manifest['source_snapshot'],
        state_fit_arrays=parent['fit']['arrays'], state_fit_certificate=parent['fit']['certificate'])
    inputs['feature_archive'] = base.read(inputs['source_snapshot'])['archive']
    inputs['procedure'] = {k: SOURCE_RECIPES['native'][k] for k in ('path', 'sha256')}
    return {'inputs': inputs, 'parents': parents, 'architecture': design['architecture'], 'seed': design['reference_seed']}


def _h4_temporal_initial_metadata(inputs, parents, architecture):
    expected = _h4_temporal_initial_inputs(inputs['temporal_initial_design'])
    need(inputs == expected['inputs'] and parents == expected['parents'] and architecture == expected['architecture'],
         'H4_TEMPORAL_INITIAL_INPUT_ROLES')
    design = _h4_temporal_initial_design(inputs['temporal_initial_design'])
    docs = {k: base.read(v) for k, v in inputs.items() if Path(v['path']).suffix == '.json'}
    # The newly adopted INITIAL design and unchanged factorization/recipe are
    # current one-use inputs; all consumed data must come from the closed producer.
    witnessed = {k: v for k, v in inputs.items() if k not in ('temporal_initial_design', 'factorization_design', 'procedure')}
    parent_metadata_witness(witnessed, parents, docs, json.loads(base.POLICY.read_text()))
    result, producer = docs['temporal_data_result'], docs['temporal_data_plan']
    need(result['status'] == 'COMPLETE_H4_TEMPORAL_OWN_STATISTICS'
         and result['manifest'] == inputs['fold_manifest'] and result['counts'] == producer['limits']
         and all(result[k] is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and result['CUDA_initialized'] is False and result['payload_guard']['denied_attempts'] == 0
         and all(type(v) is int and v == 0 for v in result['zero_counts'].values()), 'H4_TEMPORAL_INITIAL_CLOSED_STATISTICS')
    checked = data.metadata(inputs['fold_manifest']); manifest = checked['manifest_value']; fit = manifest['fit']
    task, cert, prior = docs['task_contract'], docs['h4_fit_certificate'], docs['h4_fit_class_prior']
    need(manifest['schema_version'] == data.H4_TEMPORAL_SCHEMA and manifest['fold_id'] == 'F1'
         and manifest['design'] == inputs['temporal_data_binding_design'] == design['data_binding_design']
         and manifest['cohort_binding'] == inputs['temporal_cohort_binding'] == design['cohort_binding']
         and manifest['normalization'] == inputs['normalization'] and manifest['input_binding_ref'] == inputs['input_binding']
         and manifest['input_binding'] == docs['input_binding'] and manifest['source_snapshot'] == inputs['source_snapshot']
         and manifest['task_contract'] == inputs['task_contract'] and manifest['H4_fit_class_prior'] == inputs['h4_fit_class_prior']
         and fit['arrays'] == inputs['h4_fit_arrays'] and fit['certificate'] == inputs['h4_fit_certificate']
         and checked['h4_task_contract'] == task and checked['H4_fit_class_prior'] == prior and checked['certificates']['fit'] == cert
         and (task['rows'], cert['known_rows'], cert['unknown_rows'], cert['class_counts'], task['fit_cutoff_ns']) ==
             (design['rows'], design['known_rows'], design['unknown_rows'], design['class_counts'], design['fit_cutoff_ns'])
         and docs['procedure']['architecture'] == architecture
         and docs['procedure']['recipe']['seed'] == design['reference_seed']
         and docs['procedure']['recipe']['train_batch_rows'] == design['initial_geometry']['batch_rows'],
         'H4_TEMPORAL_INITIAL_OWN_COHORT_STATISTICS')
    spec = model_owner().h4_factored_preference_model_contract(input_normalization=checked['normalization'],
        input_binding=docs['input_binding'], architecture=architecture, task_contract=task,
        target_certificate=cert, fit_class_prior=prior, factorization_design_ref=inputs['factorization_design'])
    return {'model_contract': spec, 'normalization_contract_sha256': checked['normalization']['contract_sha256'],
        'input_binding_contract_sha256': docs['input_binding']['contract_sha256'],
        'FIT_rows': task['rows'], 'known_rows': cert['known_rows'], 'unknown_rows': cert['unknown_rows'],
        'class_counts': cert['class_counts'], 'FIT_issue_ns_sha256': task['issue_ns_sha256'],
        'FIT_source_rows_sha256': task['source_rows_sha256'], 'common_known_mask_sha256': cert['common_known_mask_sha256'],
        'fit_cutoff_ns': task['fit_cutoff_ns'], 'reference_seed': design['reference_seed'],
        'forward_batch_rows': [1, design['initial_geometry']['batch_rows']],
        'temporal_initial_geometry': design['initial_geometry'], 'factorization_design': inputs['factorization_design']}


def _h4_temporal_initial_prepare(plan):
    need(_h4_temporal_initial_profile(plan), 'H4_TEMPORAL_INITIAL_PROFILE_REQUIRED')
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='fit')
    target, cert, prior = ctx['h4_targets'], ctx['h4_target_certificate'], ctx['H4_fit_class_prior']
    task = ctx['h4_task_contract']; mask = target['preference_mask']; active = np.flatnonzero(mask).astype(np.int64)
    need(ctx['population_role'] == 'FIT' and cert == base.read(plan['inputs']['h4_fit_certificate'])
         and prior == base.read(plan['inputs']['h4_fit_class_prior']) and task == base.read(plan['inputs']['task_contract'])
         and np.array_equal(target['issue_ns'], ctx['truth']['issue_ns'])
         and np.array_equal(target['source_rows'], ctx['source_rows'])
         and (ctx['rows'], len(active), ctx['rows'] - len(active)) == (34926, 29774, 5152)
         and all(base.digest(value) == cert[key] for key, value in (
             ('common_known_mask_sha256', mask), ('active_FIT_rows_sha256', active),
             ('active_FIT_issue_ns_sha256', target['issue_ns'][active]),
             ('active_FIT_source_rows_sha256', target['source_rows'][active]))), 'H4_TEMPORAL_INITIAL_ACTUAL_CONTEXT')
    ctx['temporal_decode_counts'] = {'feature_cache_payload_loads': ctx['feature_archive_decodes'],
        'parent_target_archive_loads': ctx['target_archive_decodes'], 'parent_truth_fields_decoded': 14,
        'cached_H4_archive_loads': ctx['cached_H4_target_archive_decodes'], 'cached_H4_arrays_decoded': len(target)}
    need(ctx['temporal_decode_counts'] == {'feature_cache_payload_loads': 1, 'parent_target_archive_loads': 1,
        'parent_truth_fields_decoded': 14, 'cached_H4_archive_loads': 1, 'cached_H4_arrays_decoded': 5},
        'H4_TEMPORAL_INITIAL_ACTUAL_DECODES')
    return ctx, target, cert, prior, active


def _h4_temporal_initial_model(plan):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    began = time.monotonic(); ctx, target, cert, prior, active = _h4_temporal_initial_prepare(plan)
    procedure = base.read(plan['inputs']['procedure']); task = ctx['h4_task_contract']; witnesses = []; observed_ids = []
    runtime = core.future_cuda_seed_and_runtime({'recipe': procedure['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    owner = model_owner()
    parent_spec = owner.h4_preference_model_contract(input_normalization=ctx['normalization'],
        input_binding=ctx['input_binding'], architecture=plan['architecture'], task_contract=task,
        target_certificate=cert, fit_class_prior=prior)
    def observer(parent):
        actual, outside = cuda_state(parent), _qualification_outside(parent)
        state = _h4_factored_installation_state(parent)
        need(parent.research_objective == parent_spec and all(state['modes'].values()) and state['grad_none'],
             'H4_TEMPORAL_INITIAL_FRESH_PARENT')
        observed_ids.append(id(parent))
        witnesses.append({'parent_factory_state': actual, 'parent_outside': outside, 'installation_state': state})
    model = owner.build_h4_factored_preference_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'],
        architecture=plan['architecture'], task_contract=task, target_certificate=cert, fit_class_prior=prior,
        factorization_design_ref=plan['inputs']['factorization_design'], device=torch.device('cuda:0'), parent_factory_observer=observer)
    need(len(witnesses) == 1 and observed_ids == [id(model)]
         and _h4_factored_installation_state(model) == witnesses[0]['installation_state']
         and {k: v for k, v in _qualification_outside(model).items() if k != 'buffers_sha256'}
             == {k: v for k, v in witnesses[0]['parent_outside'].items() if k != 'buffers_sha256'},
         'H4_TEMPORAL_INITIAL_INSTALL_BODY_RNG_MODES_BUFFERS')
    need(model.research_objective == plan['metadata']['model_contract']
         and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'H4_TEMPORAL_INITIAL_ACTUAL_MODEL')
    model._h4_factored_factory_witness = {'temporal_manifest': plan['inputs']['fold_manifest'],
        'cohort_binding': plan['inputs']['temporal_cohort_binding'], **witnesses[0],
        'installation_unchanged': True, 'old_weights_optimizer_RNG_loaded': False, 'fresh_model_objects': 1}
    return model, ctx, target, cert, prior, active, runtime, time.monotonic() - began


def _h4_factored_initial_references(plan):
    temporal = _h4_temporal_initial_profile(plan)
    keys = H4_TEMPORAL_INITIAL_REFS if temporal else (*H4_QUALIFICATION_DATA_REFS, 'factorization_design')
    return {k: plan['inputs'][k] for k in keys}


H4_TEMPORAL_MECHANICS_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_TEMPORAL_MECHANICS_DESIGN_001.json',
    'sha256': '5082e9690852a644231c8d7a00fb7933715d436e0cba5d786f4143f6e52bd6ca'}


def _h4_temporal_mechanics_profile(plan):
    profile = plan.get('qualification_profile'); inputs = plan.get('inputs', {})
    if profile != 'h4_temporal_mechanics' and 'temporal_mechanics_design' not in inputs:
        return False
    need(profile == 'h4_temporal_mechanics' and inputs.get('temporal_mechanics_design') == H4_TEMPORAL_MECHANICS_DESIGN
         and inputs.get('temporal_initial_design') == H4_TEMPORAL_INITIAL_DESIGN
         and plan.get('kind') == 'cuda_qualification' and plan.get('role') in ('warm', 'cold')
         and plan.get('model_function') == H4_FACTORED_MODEL_FUNCTION, 'H4_TEMPORAL_MECHANICS_ONLY')
    return True


def _h4_temporal_mechanics_design(binding):
    need(binding == H4_TEMPORAL_MECHANICS_DESIGN, 'H4_TEMPORAL_MECHANICS_DESIGN_REFERENCE')
    value = base.read(binding)
    need(value['schema_version'] == 'gx1_H4_temporal_factored_mechanics_design_v1'
         and value['status'] == 'ADOPTED_SOURCE_PREPARATION_ONLY_NO_TRAINING_ADMISSION'
         and value['model_function'] == H4_FACTORED_MODEL_FUNCTION and value['initial_design'] == H4_TEMPORAL_INITIAL_DESIGN
         and (value['rows'], value['known_rows'], value['unknown_rows'], value['class_counts'],
              value['fit_cutoff_ns'], value['batch_rows'], value['active_batches'], value['active_tail_rows']) ==
             (34926, 29774, 5152, [7296, 7890, 14588], 1625097600000000000, 96, 311, 14)
         and all(value['WARM_scope'][k] == v for k, v in {
             'NN_forwards': 2, 'forward_rows': 110, 'optimizer_updates': 2, 'qualification_active_batch_order': [0, 310]}.items())
         and all(value['COLD_scope'][k] == v for k, v in {'NN_forwards': 1, 'forward_rows': 14, 'optimizer_updates': 1}.items())
         and all(value[k] is False for k in ('WARM_execution_authorized', 'COLD_execution_authorized',
             'training_authorized', 'scientific_fit_authorized', 'TEST_authorized', 'whole_goal_complete')),
         'H4_TEMPORAL_MECHANICS_DESIGN')
    return value


def _h4_temporal_mechanics_inputs(design_ref):
    design = _h4_temporal_mechanics_design(design_ref)
    policy = json.loads(base.POLICY.read_text())
    node = policy['current_work'][WORK_KEY]['next_FIT_temporal_generalization_diagnosis']['next_prefix_mechanics']
    need(node['design'] == design_ref, 'H4_TEMPORAL_MECHANICS_ADOPTED_DESIGN')
    args = _h4_temporal_initial_inputs(design['initial_design'])
    args['inputs']['temporal_mechanics_design'] = design_ref
    return args


def _h4_temporal_mechanics_metadata(inputs, parents, architecture):
    design = _h4_temporal_mechanics_design(inputs['temporal_mechanics_design'])
    original = {k: v for k, v in inputs.items() if k != 'temporal_mechanics_design'}
    facts = _h4_temporal_initial_metadata(original, parents, architecture)
    need(inputs['fold_manifest'] == design['statistics_manifest'] and facts['model_contract'] == design['model_contract'],
         'H4_TEMPORAL_MECHANICS_OWN_MODEL_DATA')
    return {**facts, 'temporal_mechanics_geometry': {'batch_rows': 96, 'active_batches': 311, 'tail_rows': 14,
        'qualification_batch_order': [0, 310]}}


def _h4_temporal_mechanics_parent(refs, role):
    design = _h4_temporal_mechanics_design(H4_TEMPORAL_MECHANICS_DESIGN)
    closed = _closed_relative_qualification_parent(refs, role, H4_FACTORED_MODEL_FUNCTION)
    plan, result = closed['plan'], closed['result']
    if role == 'warm':
        need(refs['plan'] == design['initial_plan'] and refs['result'] == design['initial_result']
             and plan.get('qualification_profile') == 'h4_temporal_initial'
             and result['initial_checkpoint'] == design['initial_checkpoint'], 'H4_TEMPORAL_MECHANICS_OWN_INITIAL')
    else:
        need(_h4_temporal_mechanics_profile(plan)
             and plan['inputs'][plan['qualification_parent']['plan']] == design['initial_plan'],
             'H4_TEMPORAL_MECHANICS_OWN_WARM')
    need(result['factory_reference'] == design['initial_factory_reference']
         and plan['metadata']['model_contract'] == design['model_contract']
         and all(base.sha(base.REPO / name) == plan['source_owners'][name] for name in (
             MODEL_PATH, 'gx1/audit/native_future_state_training_v1.py', 'gx1/audit/native_future_state_oof_prefix_data_v1.py')),
         'H4_TEMPORAL_MECHANICS_UNCHANGED_FACTORY_OWNERS')
    return closed


def _h4_temporal_mechanics_model(plan):
    need(_h4_temporal_mechanics_profile(plan), 'H4_TEMPORAL_MECHANICS_PROFILE_REQUIRED')
    # Construction is exactly the already qualified own prefix INITIAL factory.
    # Role/parent/checkpoint/schedule remain on the real mechanics plan.
    factory_plan = dict(plan, role='initial', qualification_profile='h4_temporal_initial')
    factory_plan['inputs'] = {k: v for k, v in plan['inputs'].items() if k != 'temporal_mechanics_design'}
    return _h4_temporal_initial_model(factory_plan)


def _h4_temporal_mechanics_references(plan):
    need(_h4_temporal_mechanics_profile(plan), 'H4_TEMPORAL_MECHANICS_PROFILE_REQUIRED')
    return {k: plan['inputs'][k] for k in ('normalization', *H4_TEMPORAL_INITIAL_REFS, 'temporal_mechanics_design')}


H4_TEMPORAL_SCIENTIFIC_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_TEMPORAL_SCIENTIFIC_DESIGN_001.json',
    'sha256': 'e44eaf7896bcf4ffedb05190f36f161ec4cac20d19908fd3ff725ad2d8e715de'}


def _h4_temporal_scientific_profile(plan):
    profile = plan.get('scientific_profile'); inputs = plan.get('inputs', {})
    if profile is None and 'temporal_scientific_design' not in inputs:
        return False
    need(profile == 'h4_temporal_scientific' and plan.get('kind') == 'cuda_scientific'
         and plan.get('model_function') == H4_FACTORED_MODEL_FUNCTION
         and inputs.get('temporal_scientific_design') == inputs.get('scientific_design') == H4_TEMPORAL_SCIENTIFIC_DESIGN
         and plan.get('qualification_profile') is None, 'H4_TEMPORAL_SCI_EXPLICIT_PROFILE')
    return True


def _h4_temporal_scientific_control_schedule(design):
    schedule = dict(design['schedule'])
    schedule.update(shuffle=False, update_flags=[True] * schedule['logical_batches'])
    return schedule


def _h4_temporal_scientific_inputs(acceptance, design_ref):
    need(design_ref == H4_TEMPORAL_SCIENTIFIC_DESIGN, 'H4_TEMPORAL_SCI_PINNED_DESIGN')
    design, accepted = base.read(design_ref), base.read(acceptance)
    policy = json.loads(base.POLICY.read_text())
    node = policy['current_work'][WORK_KEY]['next_FIT_temporal_generalization_diagnosis']['next_temporal_scientific_study']
    need(node['design'] == design_ref and design['mechanics_acceptance'] == acceptance
         and design['schema_version'] == 'gx1_H4_temporal_scientific_design_v1'
         and design['status'] == 'ADOPTED_SOURCE_PREPARATION_ONLY_NO_TRAINING_ADMISSION'
         and design['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and design['initial_design'] == H4_TEMPORAL_INITIAL_DESIGN
         and accepted['status'] == 'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE'
         and accepted['model_contract'] == design['model_contract'] and accepted['scientific_fit_admitted'] is False
         and accepted['own_temporal_manifest'] == design['temporal_manifest']
         and accepted['full_native_inputs_and_targets_preserved'] is True
         and all(accepted['cold_resume']['cold_replay'][k] is True for k in ('full10_bitexact', 'outside_bitexact', 'fresh_process'))
         and accepted['cold_resume']['qualification_weights_are_not_scientific_initializer'] is True
         and accepted['fresh_INITIAL']['full_state_modes_RNG_buffers_before_after_exact'] is True
         and accepted['fresh_INITIAL']['old_weights_optimizer_RNG_loaded'] is False
         and all(accepted['genuine_gradient_mechanics'][k] is True for k in ('UNKNOWN_both_direct_gradients_exact_zero',
             'known_UNRESOLVED_direct_side_gradient_exact_zero', 'known_directional_both_direct_gradients_nonzero')),
         'H4_TEMPORAL_SCI_OWN_ACCEPTANCE')
    args = _h4_temporal_initial_inputs(design['initial_design'])
    facts = _h4_temporal_initial_metadata(args['inputs'], args['parents'], args['architecture'])
    parents = {}
    for role in ('initial', 'warm', 'cold'):
        old = accepted['jobs'][role]
        parents[role] = {k: old[k] for k in ('plan', 'claim', 'result', 'terminal')}
        parents[role].update({label + '_' + k: old[label + '_backup'][k]
            for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')})
    extra = {role + '_' + k: v for role, refs in parents.items() for k, v in refs.items()}
    docs = {k: base.read(v) for k, v in extra.items()}
    parent_metadata_witness(extra, {role: {k: role + '_' + k for k in ancestry.PARENT_KEYS} for role in parents}, docs, policy)
    _closed_relative_qualification_parent(parents['initial'], 'warm', H4_FACTORED_MODEL_FUNCTION)
    _closed_relative_qualification_parent(parents['warm'], 'cold', H4_FACTORED_MODEL_FUNCTION)
    cold, warm, initial = (docs[k + '_result'] for k in ('cold', 'warm', 'initial'))
    need(cold['counts'] == docs['cold_plan']['limits'] and cold['metadata_identity'] == docs['cold_plan']['metadata']
         and all(cold[k] is True for k in ('complete', 'source_unchanged', 'policy_unchanged', 'all_input_bookends'))
         and all(cold['cold_replay'][k] is True for k in ('fresh_process', 'full10_bitexact', 'outside_bitexact'))
         and docs['cold_plan']['inputs'][docs['cold_plan']['qualification_parent']['plan']] == parents['warm']['plan']
         and docs['warm_plan']['inputs'][docs['warm_plan']['qualification_parent']['plan']] == parents['initial']['plan']
         and base.read(cold['checkpoints']['REPLAYED_CURSOR002']['receipt'])['proof']
             == base.read(warm['checkpoints']['REFERENCE_CURSOR002']['receipt'])['proof']
         and all(docs[role + '_plan']['metadata']['model_contract'] == facts['model_contract'] == design['model_contract']
             for role in parents), 'H4_TEMPORAL_SCI_CLOSED_OWN_MECHANICS')
    inputs = {**args['inputs'], **extra, 'qualification_acceptance': acceptance,
        'scientific_design': design_ref, 'temporal_scientific_design': design_ref}
    pairs = {(v['path'], v['sha256']) for role in parents for label in ('SOURCE', 'FINAL')
        for v in docs[role + '_' + label + '_manifest']['files']}
    for key in ('factory_reference', 'initial_score'):
        _qualification_extra(inputs, key, initial[key], pairs)
    factory = base.read(inputs['factory_reference'])
    need(inputs['factory_reference'] == design['factory_reference'] and inputs['initial_score'] == design['initial_score']
         and factory['model_contract'] == facts['model_contract'] and factory['model_function'] == H4_FACTORED_MODEL_FUNCTION
         and factory['factory_state'] == initial['whole_state_before'] == initial['whole_state_after']
         and initial['encoded_component_prior_bit_exact'] is True
         and all(factory[k] == facts[k] for k in ('FIT_rows', 'known_rows', 'unknown_rows', 'class_counts',
             'FIT_issue_ns_sha256', 'FIT_source_rows_sha256', 'common_known_mask_sha256'))
         and all(factory[k] == inputs[k] for k in H4_TEMPORAL_INITIAL_REFS),
         'H4_TEMPORAL_SCI_OWN_FRESH_FACTORY')
    manifest = base.read(inputs['fold_manifest']); control = manifest['score']; cert = base.read(control['certificate'])
    cohort = base.read(inputs['temporal_cohort_binding']); original = base.read(design['path_source']['source_certificate'])
    need(inputs['fold_manifest'] == design['temporal_manifest'] and inputs['temporal_cohort_binding'] == design['cohort_binding']
         and inputs['temporal_data_binding_design'] == design['data_binding_design']
         and (facts['FIT_rows'], facts['known_rows'], facts['unknown_rows'], facts['class_counts'], facts['fit_cutoff_ns'])
             == (34926, 29774, 5152, [7296, 7890, 14588], 1625097600000000000)
         and control['arrays'] == design['CONTROL']['arrays'] and control['certificate'] == design['CONTROL']['certificate']
         and (cert['rows'], cert['known_rows'], cert['unknown_rows'], cert['class_counts'], cert['population_role'])
             == (35653, 30418, 5235, [7880, 8063, 14475], 'CONTROL')
         and control['selection'] == cohort['split']['later_CONTROL']
         and cert['cohort_binding'] == inputs['temporal_cohort_binding']
         and all(cert[k] == design['path_source'][k] == facts['model_contract'][k]
             for k in ('source_arrays', 'source_certificate', 'source_schema'))
         and original['rows'] == cohort['full_axis_rows'] == 70579 and original['population_role'] == 'FIT'
         and original['arrays'] == design['path_source']['source_arrays']
         and all(original['array_headers'][k]['shape'][0] == 70579 for k in H4_SCI_SOURCE_KEYS)
         and design['recipe'] == base.read(inputs['procedure'])['recipe'] and design['recipe_ref'] == inputs['procedure']
         and design['architecture'] == args['architecture'] and design['reference_seed'] == args['seed'] == 20260911,
         'H4_TEMPORAL_SCI_EXACT_DATA_ROLES')
    inputs.update(h4_control_arrays=control['arrays'], h4_control_certificate=control['certificate'],
        score_source_arrays=design['path_source']['source_arrays'], score_source_certificate=design['path_source']['source_certificate'],
        score_source_schema=design['path_source']['source_schema'])
    return args, facts, inputs, parents, factory, design, cert


def _build_h4_temporal_scientific_plan(*, name, source_owners, runtime, acceptance, design):
    import re
    from gx1.contracts.gx1_capped_execution_v1 import full_direction_cuda_scientific_execution
    need(re.fullmatch(r'NATIVE_FULL_DIRECTION_CUDA_SCI_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'H4_TEMPORAL_SCI_NAME')
    args, facts, inputs, parents, factory, adopted, cert = _h4_temporal_scientific_inputs(acceptance, design)
    control = _h4_temporal_scientific_control_schedule(adopted)
    schedule = _h4_issue_mix_schedule(control, known_rows=facts['known_rows'], seed=args['seed'],
        canonical_active_rows_sha256=facts['model_contract']['active_FIT_rows_sha256'])
    payloads = ('feature_archive', 'state_fit_arrays', 'h4_fit_arrays', 'h4_control_arrays', 'score_source_arrays')
    return {'schema_version': SCHEMA + '_plan', 'kind': 'cuda_scientific', 'scientific_profile': 'h4_temporal_scientific',
        'model_function': H4_FACTORED_MODEL_FUNCTION, 'name': name, 'stage': name.lower(),
        'output_root': str(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001') / name),
        'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': source_owners, 'inputs': inputs, 'parents': args['parents'],
        'scientific_parents': {role: {k: role + '_' + k for k in refs} for role, refs in parents.items()},
        'architecture': args['architecture'], 'seed': args['seed'], 'metadata': {**facts, 'runtime': runtime,
            'SCORE_rows': cert['rows'], 'SCORE_known_rows': cert['known_rows'], 'SCORE_unknown_rows': cert['unknown_rows'],
            'SCORE_issue_ns_sha256': cert['issue_ns_sha256'], 'SCORE_source_rows_sha256': cert['source_rows_sha256'],
            'scientific_design': design}, 'factory': factory, 'recipe': adopted['recipe'], 'schedule': schedule,
        'payload_keys': list(payloads), 'payload_stat': {k: payload_stat(inputs[k]) for k in payloads},
        'path_summary_quantiles': adopted['path_reporting']['summary_quantiles'], 'contact_at_update': 2,
        'budget_basis': adopted['budget'], 'execution': full_direction_cuda_scientific_execution(model_function=H4_FACTORED_MODEL_FUNCTION),
        'max_invocations': 1, 'limits': adopted['derived_numerical_limits'], 'training_authorized': True,
        'main_fit_authorized': False, 'full_epoch_authorized': False, 'model_or_threshold_selection_authorized': False,
        'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def _h4_temporal_scientific_model(plan):
    need(_h4_temporal_scientific_profile(plan), 'H4_TEMPORAL_SCI_FACTORY_PROFILE')
    args = _h4_temporal_initial_inputs(plan['inputs']['temporal_initial_design'])
    need(all(plan['inputs'][key] == value for key, value in args['inputs'].items()),
         'H4_TEMPORAL_SCI_FACTORY_EXACT_INITIAL_INPUTS')
    view = dict(plan, kind='cuda_qualification', role='initial', qualification_profile='h4_temporal_initial')
    del view['scientific_profile']
    view['inputs'] = args['inputs']
    return _h4_temporal_initial_model(view)


def _h4_temporal_scientific_score_context(plan, fit_ctx, counts):
    need(_h4_temporal_scientific_profile(plan) and counts['optimizer_updates'] == plan['schedule']['logical_batches'] == 622,
         'H4_TEMPORAL_SCI_FINAL_CONTROL_ONLY')
    ctx = data.load_context(plan['inputs']['fold_manifest'], population='score', shared_provider=fit_ctx['provider'])
    target, cert = ctx['h4_targets'], ctx['h4_target_certificate']
    need(ctx['population_role'] == 'CONTROL' and ctx['rows'] == plan['metadata']['SCORE_rows']
         and ctx['provider'] is fit_ctx['provider'] and ctx['feature_archive_decodes'] == 0
         and ctx['normalization'] == fit_ctx['normalization'] and ctx['input_binding'] == fit_ctx['input_binding']
         and ctx['H4_fit_class_prior'] == fit_ctx['H4_fit_class_prior']
         and cert == base.read(plan['inputs']['h4_control_certificate'])
         and np.array_equal(target['issue_ns'], ctx['truth']['issue_ns'])
         and np.array_equal(target['source_rows'], ctx['source_rows'])
         and base.digest(target['issue_ns']) == plan['metadata']['SCORE_issue_ns_sha256']
         and base.digest(target['source_rows']) == plan['metadata']['SCORE_source_rows_sha256'], 'H4_TEMPORAL_SCI_CACHED_CONTROL_JOIN')
    counts['feature_cache_payload_loads'] += ctx['feature_archive_decodes']
    counts['parent_target_archive_loads'] += ctx['target_archive_decodes']
    from gx1.audit import native_future_state_training_v1 as train
    counts['parent_truth_fields_decoded'] += len(train.all_tf_provider_hlc_truth_fields(ctx['target_contract']))
    counts['cached_H4_archive_loads'] += ctx['cached_H4_target_archive_decodes']
    counts['cached_H4_arrays_decoded'] += len(target)
    ctx['h4_score_certificate'] = cert
    return ctx, target


def _h4_temporal_control_path_slice(plan, target, counts):
    inputs = plan['inputs']; cert = base.read(inputs['score_source_certificate'])
    source = _h4_scientific_views(inputs['score_source_arrays'], cert['array_headers'], H4_SCI_SOURCE_KEYS)
    counts['SCORE_source_npz_decodes'] += 1; counts['SCORE_source_arrays_decoded'] += len(source)
    issue, rows = source['issue_ns'], source['source_rows']; n = len(issue)
    need(n == cert['rows'] == 70579 and cert['population_role'] == 'FIT' and issue.dtype == rows.dtype == np.int64
         and issue.shape == rows.shape == (n,) and np.all(np.diff(issue) > 0) and np.all(np.diff(rows) > 0)
         and base.digest(issue) == cert['issue_ns_sha256'] and base.digest(rows) == cert['source_rows_sha256'],
         'H4_TEMPORAL_SCI_ORIGINAL_PATH_AXIS')
    positions = np.searchsorted(issue, target['issue_ns']).astype(np.int64)
    cohort = base.read(inputs['temporal_cohort_binding'])['split']['later_CONTROL']
    need(len(positions) == cohort['rows'] == 35653 and np.all(positions < n)
         and np.array_equal(issue[positions], target['issue_ns']) and np.array_equal(rows[positions], target['source_rows'])
         and base.digest(positions) == cohort['source_position_sha256']
         and all(base.digest(target[k]) == header['sha256'] for k, header in cohort['array_headers'].items()),
         'H4_TEMPORAL_SCI_AUTHENTICATED_CONTROL_SLICE')
    sliced = {key: value[positions] for key, value in source.items()}
    need(np.array_equal(sliced['endpoint_ns'][:, 3], target['issue_ns'] + 240 * 60_000_000_000),
         'H4_TEMPORAL_SCI_PATH_ENDPOINT')
    return sliced


def _h4_temporal_scientific_diagnostics(plan, score_ctx, target, prediction, metadata, fit_scores, counts):
    from gx1.audit.native_ta_feature_evidence_v1 import (h4_factored_preference_score_sums,
        h4_factored_preference_forecast, _direction_summary)
    logits = prediction['h4_preference_component_logits']; valid = prediction['h4_preference_prediction_valid']
    known, labels, issue = (target[k] for k in ('preference_mask', 'preference_class', 'issue_ns'))
    prior = base.read(plan['inputs']['h4_fit_class_prior']); initial = np.asarray(plan['metadata']['model_contract']['initial_component_logits_float32'], np.float32)
    def proper(take):
        return h4_factored_preference_score_sums(component_logits=logits[take], prediction_valid=valid[take],
            target_class=labels[take], target_known=known[take], class_prior=prior, initial_component_logits_float32=initial)
    months = issue.astype('datetime64[ns]').astype('datetime64[M]'); expected = [f'2021-{m:02d}' for m in range(7, 13)]
    need(np.unique(months).astype(str).tolist() == expected, 'H4_TEMPORAL_SCI_ALL_CONTROL_MONTHS')
    whole = proper(np.ones(len(issue), bool))
    need(whole == base.read({'path': str(Path(plan['output_root']) / 'CONTROL_PREDICTIONS_SCORE.json'),
        'sha256': base.sha(Path(plan['output_root']) / 'CONTROL_PREDICTIONS_SCORE.json')})['metrics'], 'H4_TEMPORAL_SCI_PROPER_RECONCILES')
    source = _h4_temporal_control_path_slice(plan, target, counts)
    forecast = h4_factored_preference_forecast(component_logits=logits, prediction_valid=valid)
    selected = (forecast == 0) | (forecast == 1); chosen = np.where(forecast == 1, 1, 0)
    paths = {}
    for unit in ('atr', 'bps'):
        observable = source['path_observed'][:, 3] & (source['scale_known'][:, 3] if unit == 'atr' else True)
        cohort = selected & observable; side_vectors = {'own_chosen': chosen,
            'alwaysLONG_PRIMARY': np.zeros(len(issue), np.int64), 'alwaysDOWN': np.ones(len(issue), np.int64)}
        report = {'selected_rows': int(selected.sum()), 'observable_selected_rows': int(cohort.sum()),
            'missing_selected_rows': int((selected & ~observable).sum()), 'target_UNKNOWN_selected_rows': int((selected & ~known).sum()),
            'target_UNKNOWN_observable_selected_rows': int((cohort & ~known).sum()), 'mask_sha256': base.digest(cohort), 'references': {}}
        for name, sides in side_vectors.items():
            cells = {}
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                values = source[field + '_' + unit][:, 3, :]
                need(values.shape == (len(issue), 2) and np.isfinite(values[observable]).all()
                     and (field == 'mfe' or np.all(values[observable] >= 0)), 'H4_TEMPORAL_SCI_PATH_VALUE_DOMAIN')
                cells[field] = _direction_summary(values[cohort, sides[cohort]], plan['path_summary_quantiles'])
            report['references'][name] = cells
        paths[unit] = report
    return {'schema_version': SCHEMA + '_h4_temporal_scientific_diagnostics', 'population_role': 'CONTROL',
        'full_rows': len(issue), 'known_rows': int(known.sum()), 'unknown_rows': int((~known).sum()),
        'class_counts': np.bincount(labels[known], minlength=3).tolist(), 'proper': whole,
        'per_UTC_month': {month: proper(months == np.datetime64(month, 'M')) for month in expected},
        'full_axis_support': {name: {'known': int(((forecast == code) & known).sum()),
            'UNKNOWN': int(((forecast == code) & ~known).sum())} for name, code in
            (('UP', 0), ('DOWN', 1), ('UNRESOLVED', 2), ('exact_tie', -1), ('unavailable', -2))},
        'paired_selected_price_paths': paths, 'FIT_curves': fit_scores, 'initial_score_reused': plan['inputs']['initial_score'],
        'CONTROL_prediction': metadata, 'CONTROL_target_certificate': plan['inputs']['h4_control_certificate'],
        'cohort_binding': plan['inputs']['temporal_cohort_binding'], 'original_FIT_path_certificate': plan['inputs']['score_source_certificate'],
        'scientific_design': plan['inputs']['scientific_design'], 'no_model_or_threshold_selected': True,
        'economic_edge_proven': False, 'interpretation_limits': base.read(plan['inputs']['scientific_design'])['interpretation_limits']}

# BEGIN GX1 H4 LINEAR BUDGET 002 METADATA 20261204
H4_LINEAR_DESIGN_002 = {
    'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_CONTROL_DESIGN_002.json',
    'sha256':'f4c614a33e0ac2bf1272aa1ed6bde241e34d1daf10d4db9f9e6f5fec608b2375'}
_H4_LINEAR_BUDGET_PURE_REPLACEMENTS = (('def _require_classifier(model, *, width):', 'def _require_classifier(model, *, width, config=None):'), ('    params = model.get_params(deep=False)\n    _require(all(params.get(k) == v for k, v in _CONFIG.items())', '    params = model.get_params(deep=False)\n    if config is not None:\n        canonical = (h4_linear_solver_config(H4_LINEAR_DESIGN), h4_linear_solver_config(H4_LINEAR_DESIGN_002))\n        _require(type(config) is dict and any(config == candidate\n            and all(type(config[k]) is type(candidate[k]) for k in candidate) for candidate in canonical),\n            "CLASSIFIER_EXPLICIT_CONFIG")\n    expected_config = _CONFIG if config is None else config\n    _require(all(params.get(k) == v for k, v in expected_config.items())'), ('and 0 <= int(iterations[0]) <= _CONFIG["max_iter"], "ITERATIONS")', 'and 0 <= int(iterations[0]) <= expected_config["max_iter"], "ITERATIONS")'), ("    'sha256': '54122e7cc07cc58174a9de8cb9d9675802a3638bad84710258ad12a3c6feb424'}\n_H4_LINEAR_BINDINGS", "    'sha256': '54122e7cc07cc58174a9de8cb9d9675802a3638bad84710258ad12a3c6feb424'}\nH4_LINEAR_DESIGN_002 = {\n    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_CONTROL_DESIGN_002.json',\n    'sha256': 'f4c614a33e0ac2bf1272aa1ed6bde241e34d1daf10d4db9f9e6f5fec608b2375'}\n_H4_LINEAR_BINDINGS"), ('def h4_linear_contract(*, feature_width, view_contract_sha256, normalization_contract_sha256,', 'def h4_linear_solver_config(design_ref):\n    """One fixed solver budget per exact adopted design; never tune on CONTROL."""\n    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002), \'H4_LINEAR_SOLVER_DESIGN\')\n    config = fixed_direction_probability_config()\n    if design_ref == H4_LINEAR_DESIGN_002:\n        config[\'max_iter\'] = 2000\n    return config\n\n\ndef h4_linear_contract(*, feature_width, view_contract_sha256, normalization_contract_sha256,'), ('    _require(type(feature_width) is int and feature_width > 0 and design_ref == H4_LINEAR_DESIGN', '    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002)'), ("        'solver_config': fixed_direction_probability_config(), 'sklearn_version': SKLEARN_VERSION,", "        'solver_config': h4_linear_solver_config(design_ref), 'sklearn_version': SKLEARN_VERSION,"), ('        model = _classifier_type()(**fixed_direction_probability_config())', "        model = _classifier_type()(**spec['solver_config'])"), ("        n_iter = _require_classifier(model, width=spec['feature_width'])", "        n_iter = _require_classifier(model, width=spec['feature_width'], config=spec['solver_config'])"))


def _h4_linear_budget_pure_projection(source):
    """Project only the exact adopted budget propagation to the old warning owner."""
    import hashlib
    old_sha = 'd3353b3440119650f78cef83518d458d8393b00d952dd08ba53beba6ecf67ba1'
    if hashlib.sha256(source.encode()).hexdigest() == old_sha:
        return source
    value = source
    for before,after in reversed(_H4_LINEAR_BUDGET_PURE_REPLACEMENTS):
        need(value.count(after) == 1,'H4_LINEAR_WARNING_PURE_BUDGET_SOURCE_PROJECTION')
        value = value.replace(after,before,1)
    need(hashlib.sha256(value.encode()).hexdigest() == old_sha,'H4_LINEAR_WARNING_PURE_BUDGET_PROJECTED_SHA')
    return value


def _h4_linear_execution(spec,role,design_ref):
    if design_ref == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_execution(spec,role)
    if design_ref not in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN):
        return dict(EXECUTION)
    import math
    need(role in ('initial','warm','cold','scientific') and spec['fresh_INITIAL_and_mechanics_required'] is True,
         'H4_LINEAR_BUDGET002_FRESH_ROLES')
    basis = spec['scientific_budget_basis'];execution = spec['scientific_execution']
    need(type(basis['new_max_iter']) is int and basis['new_max_iter'] == spec['solver_config']['max_iter'] == 2000
         and type(basis['observed_max_iter']) is int and basis['observed_max_iter'] == 500
         and type(basis['qualification_allowance_seconds']) is int and basis['qualification_allowance_seconds'] == 900
         and basis['component_count'] == 2 and basis['completion_guarantee'] is False
         and basis['formula'] == 'ceil(2*(new_max_iter/observed_max_iter)*observed_diag_elapsed_seconds+initial_elapsed_seconds)+qualification_allowance_seconds',
         'H4_LINEAR_BUDGET002_MEASURED_BASIS')
    seconds = math.ceil(2*(basis['new_max_iter']/basis['observed_max_iter'])*basis['observed_diag_elapsed_seconds']
        + basis['initial_elapsed_seconds']) + basis['qualification_allowance_seconds']
    need(seconds == basis['scientific_internal_seconds'] == 4479
         and execution == {'class':'producer','device':'cpu','memory':'12G','swap':'512M','internal_seconds':seconds,
             'origin':'Fixed conservative envelope from scientific_budget_basis; originalCPU/cgroup/thread/memoryguards unchanged.'},
         'H4_LINEAR_BUDGET002_EXACT_EXECUTION')
    return dict(execution) if role == 'scientific' else dict(EXECUTION)
# END GX1 H4 LINEAR BUDGET 002 METADATA 20261204
# BEGIN GX1 H4 LINEAR FIT WARNING DIAGNOSTIC 20261204
H4_LINEAR_FIT_WARNING_DESIGN = {
    'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_FIT_WARNING_DIAGNOSTIC_DESIGN_001.json',
    'sha256':'979089016fe600ca4bd46c70adc1e8ea548c16a4edc9520deb2852a2cd425f01'}
_H4_LINEAR_WARNING_PASSED = {
    'initial':('H4_LINEAR_CONTROL_INITIAL_20261204_001','631b0fc6596a674d076c64e63ff25d1bc2467a81d88a61f004f777f05da0c03d','f01a58c154cb98ee5298c84674a0d3d0e802fabfb1c871862405b7fb706fe3ec'),
    'warm':('H4_LINEAR_CONTROL_WARM_20261204_002','6580718d5ea317cecc3d2b78d730f3053760807c20402b3f776dee0002272127','581033d30e8b5c511bab84316f65a4e05b16ee2b906c0cf2e69947e6b4bc7766'),
    'cold':('H4_LINEAR_CONTROL_COLD_20261204_001','4a50f42319c2da631c9408977dc7e84fecc3b1f673476a57e4779080b9cfdd98','409a40ebc79d45476bbabaf82b7e2c6b74e6fce300e2b87e1fbc3c4677f8cf2d')}


def _h4_linear_warning_source_bridge():
    """The complete pure owner differs only in the caught-warning failure branch."""
    import hashlib,subprocess
    name = 'gx1/contracts/entry_direction_probability_reference_v1.py'
    commit = 'b4c1f44f101522be6bfb9e19b1c439eb7211c1e9'
    old = subprocess.check_output(['git','show',commit+':'+name],cwd=base.REPO).decode()
    actual_current = (base.REPO/name).read_text()
    current = _h4_linear_budget_pure_projection(_h4_contribution_pure_projection(actual_current))
    need(hashlib.sha256(current.encode()).hexdigest() == 'd3353b3440119650f78cef83518d458d8393b00d952dd08ba53beba6ecf67ba1',
         'H4_LINEAR_WARNING_PURE_EXACT_SOURCE')
    start = current.index('        if caught:\n',current.index('def fit_h4_linear_reference('))
    stop = current.index('        n_iter = _require_classifier(',start)
    restored = current[:start]+"        _require(not caught, 'H4_LINEAR_FIT_WARNING')\n"+current[stop:]
    need(restored == old,'H4_LINEAR_WARNING_PURE_OLD_BYTES')
    return {'before_commit':commit,'path':str(base.REPO/name),'old_source_sha256':hashlib.sha256(old.encode()).hexdigest(),
        'new_source_sha256':hashlib.sha256(current.encode()).hexdigest(),'only_caught_warning_failure_branch_changed':True,
        'whole_pure_source_exact_after_reverse':True,'successful_fit_numerics_and_config_unchanged':True,
        'actual_current_source_sha256':hashlib.sha256(actual_current.encode()).hexdigest(),
        'scope':'Historical warning001 after exact budget002 config projection; design002 has its own declared solver cap'}


def _h4_linear_fit_warning_design(binding):
    need(binding == H4_LINEAR_FIT_WARNING_DESIGN,'H4_LINEAR_FIT_DIAGNOSTIC_DESIGN_REFERENCE')
    spec = base.read(binding);canonical = _h4_linear_design(H4_LINEAR_DESIGN)
    node = json.loads(base.POLICY.read_text())['current_work'][WORK_KEY]['next_H4_linear_control']
    need(node.get('fit_warning_diagnostic',{}).get('design') == binding
         and spec['schema_version'] == 'gx1_H4_linear_fit_warning_diagnostic_design_v1'
         and spec['status'] == 'ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION' and spec['role'] == 'fit_diagnostic'
         and spec['canonical_linear_design'] == H4_LINEAR_DESIGN and spec['linear_contract_unchanged'] is True
         and spec['solver_config'] == canonical['solver_config'] and spec['FIT'] == canonical['FIT']
         and spec['execution'] == canonical['execution']
         and all(spec[k] == canonical[k] for k in ('normalization','task_contract','fit_class_prior','temporal_manifest'))
         and all(spec[k] is False for k in ('execution_authorized','training_authorized','CONTROL_authorized','TEST_authorized',
             'M1_authorized','GC_or_external_macro_authorized','automatic_recipe_change_authorized','automatic_series_authorized',
             'Entry_Exit_broker_orders_spending_promotion_authorized'))
         and spec['schedule']['CONTROL_rows'] == spec['schedule']['TEST_rows'] == spec['schedule']['native_prediction_packet_loads']
             == spec['schedule']['price_path_score_loads'] == 0
         and spec['schedule']['FIT_issue_rows'] == 34926 and spec['schedule']['maximum_classifier_fits'] == 2
         and spec['schedule']['qualification_weights_used'] is False,
         'H4_LINEAR_FIT_DIAGNOSTIC_FIXED_SCOPE')
    failed = base.read(spec['observed_failure_plan']);terminal = base.read(spec['observed_failure_terminal'])
    gate = json.loads(base.POLICY.read_text())[failed['stage']]
    need(failed['name'] == 'H4_LINEAR_CONTROL_SCIENTIFIC_20261204_001'
         and failed['profile'] == 'h4_linear_cpu' and failed['role'] == 'scientific'
         and failed['inputs']['linear_design'] == H4_LINEAR_DESIGN and failed['recipe'] == canonical['solver_config']
         and terminal['plan'] == spec['observed_failure_plan'] and terminal['status'] == 'FAILED_CONSUMED'
         and terminal['exit_code'] == 1 and 'H4_LINEAR_FIT_WARNING' in terminal['error']
         and gate['status'] == 'CLOSED_CONSUMED_FAILED' and gate['terminal'] == spec['observed_failure_terminal']
         and gate['remaining_invocations'] == 0 and gate['execution_authorized'] is False,
         'H4_LINEAR_FIT_DIAGNOSTIC_ORIGINAL_FAILURE')
    fix = base.read(spec['warning_diagnostic_fix']);pure = _h4_linear_warning_source_bridge()
    need(spec['warning_diagnostic_fix'] == node['warning_diagnostic_fix']
         and fix['status'] == 'PASS_FAILURE_DIAGNOSTICS_ONLY_NO_NEW_JOB_ADMISSION'
         and fix['successful_fit_numerics_config_contract_unchanged'] is fix['hard_warning_failure_preserved'] is True
         and fix['changed_sources']['gx1/contracts/entry_direction_probability_reference_v1.py'] == pure['new_source_sha256'],
         'H4_LINEAR_FIT_DIAGNOSTIC_WARNING_FIX')
    return spec


def _h4_linear_diagnostic_parent_reuse(refs,old_plan,source_owners,metadata,inputs,*,parent_role,child_role,diagnostic_design):
    """Reuse only the three pinned passed qualifiers across warning-only source repair."""
    need(parent_role in _H4_LINEAR_WARNING_PASSED and child_role in ('fit_diagnostic','scientific'),
         'H4_LINEAR_DIAGNOSTIC_REUSE_ROLE')
    spec = _h4_linear_fit_warning_design(diagnostic_design)
    root = Path(H4_LINEAR_DESIGN['path']).parent;name,plan_sha,result_sha = _H4_LINEAR_WARNING_PASSED[parent_role]
    need(refs.get('plan') == {'path':str(root/(name+'_PLAN.json')),'sha256':plan_sha}
         and refs.get('result') == {'path':str(root/name/'RESULT.json'),'sha256':result_sha}
         and old_plan['role'] == parent_role and old_plan['profile'] == 'h4_linear_cpu',
         'H4_LINEAR_DIAGNOSTIC_REUSE_EXACT_PARENT')
    node = json.loads(base.POLICY.read_text())['current_work'][WORK_KEY]['next_H4_linear_control']
    binding = node.get('fit_warning_diagnostic',{}).get('reuse_bridge')
    need(type(binding) is dict and set(binding) == {'path','sha256'}
         and binding['path'] in {str(root/'H4_LINEAR_FIT_WARNING_REUSE_001.json'),
             str(root/'H4_LINEAR_FIT_WARNING_REUSE_002.json')},'H4_LINEAR_DIAGNOSTIC_REUSE_POLICY')
    proof = base.read(binding);publisher = 'gx1/contracts/immutable_event_authority_v1.py'
    pure_name = 'gx1/contracts/entry_direction_probability_reference_v1.py';pure_test = 'tests/test_entry_direction_probability_reference_v1.py'
    publisher_test = 'tests/test_immutable_event_authority_v1.py';old = old_plan['source_owners']
    changed = {k for k in set(old)&set(source_owners) if old[k] != source_owners[k]}
    added = {publisher_test} if parent_role == 'initial' else set()
    allowed = {SELF_PATH,SELF_TEST,pure_name,pure_test} | ({publisher} if parent_role == 'initial' else set())
    need(len(source_owners) == 234 and len(old) == (233 if parent_role == 'initial' else 234)
         and not set(old)-set(source_owners) and set(source_owners)-set(old) == added and changed == allowed,
         'H4_LINEAR_DIAGNOSTIC_REUSE_OWNER_DELTA')
    worker = h4_linear_source_bridge();pure = _h4_linear_warning_source_bridge()
    need(proof.get('schema_version') == 'gx1_H4_linear_fit_warning_reuse_v1'
         and proof.get('status') == 'PASS_EXACT_QUALIFICATION_REUSE_WARNING_BRANCH_ONLY'
         and proof.get('diagnostic_design') == diagnostic_design
         and proof.get('original_failure_plan') == spec['observed_failure_plan']
         and proof.get('original_failure_terminal') == spec['observed_failure_terminal']
         and proof.get('warning_diagnostic_fix') == spec['warning_diagnostic_fix']
         and proof.get('publisher_initial_reuse') == node['initial_reuse_bridge']
         and proof.get('source_owners') == source_owners
         and proof.get('worker_io_bridge') == worker and worker['current_worker_sha256'] == source_owners[SELF_PATH]
         and proof.get('pure_warning_bridge') == pure and pure['new_source_sha256'] == source_owners[pure_name]
         and pure['old_source_sha256'] == old[pure_name], 'H4_LINEAR_DIAGNOSTIC_REUSE_PROOF')
    need(set(proof.get('parents',{})) == set(proof.get('parent_source_owners',{})) == {'initial','warm','cold'}
         and proof['parents'][parent_role] == refs and proof['parent_source_owners'][parent_role] == old,
         'H4_LINEAR_DIAGNOSTIC_REUSE_ALL_PARENTS')
    publisher_proof = base.read(proof['publisher_initial_reuse'])
    for label,(fixed_name,fixed_plan,fixed_result) in _H4_LINEAR_WARNING_PASSED.items():
        parent = proof['parents'][label]
        need(parent['plan'] == {'path':str(root/(fixed_name+'_PLAN.json')),'sha256':fixed_plan}
             and parent['result'] == {'path':str(root/fixed_name/'RESULT.json'),'sha256':fixed_result}
             and base.read(parent['plan'])['source_owners'] == proof['parent_source_owners'][label],
             'H4_LINEAR_DIAGNOSTIC_REUSE_PARENT_PIN')
        expected_map = publisher_proof['old_source_owners' if label == 'initial' else 'new_source_owners']
        need(proof['parent_source_owners'][label] == expected_map,'H4_LINEAR_DIAGNOSTIC_REUSE_PUBLISHER_LINEAGE')
    need(old_plan['metadata'] == metadata and old_plan['recipe'] == _h4_linear_owner().fixed_direction_probability_config()
         and proof.get('linear_contract') == metadata['linear_contract']
         and proof.get('numerical_inputs') == base.read(proof['parents']['initial']['plan'])['inputs']
         and all(inputs.get(k) == v for k,v in proof['numerical_inputs'].items()),
         'H4_LINEAR_DIAGNOSTIC_REUSE_UNCHANGED_NUMERICS')
    return binding
# END GX1 H4 LINEAR FIT WARNING DIAGNOSTIC 20261204
# BEGIN GX1 H4 LINEAR INITIAL PUBLISHER REUSE 20261204
def _h4_linear_initial_source_reuse(refs,old_plan,source_owners,metadata,inputs,*,parent_role,child_role):
    """Only the completed exact zero INITIAL may cross the qualified IO repair."""
    root = Path(H4_LINEAR_DESIGN['path']).parent
    initial_plan = {'path':str(root/'H4_LINEAR_CONTROL_INITIAL_20261204_001_PLAN.json'),
        'sha256':'631b0fc6596a674d076c64e63ff25d1bc2467a81d88a61f004f777f05da0c03d'}
    initial_result = {'path':str(root/'H4_LINEAR_CONTROL_INITIAL_20261204_001'/'RESULT.json'),
        'sha256':'f01a58c154cb98ee5298c84674a0d3d0e802fabfb1c871862405b7fb706fe3ec'}
    need(parent_role == 'initial' and child_role in ('warm','scientific')
         and old_plan.get('profile') == 'h4_linear_cpu' and old_plan.get('role') == 'initial'
         and refs.get('plan') == initial_plan and refs.get('result') == initial_result,
         'H4_LINEAR_INITIAL_REUSE_EXACT_PARENT')
    node = json.loads(base.POLICY.read_text())['current_work'][WORK_KEY]['next_H4_linear_control']
    binding = node.get('initial_reuse_bridge')
    need(type(binding) is dict and set(binding) == {'path','sha256'}
         and binding['path'] == str(root/'H4_LINEAR_PUBLISHER_INITIAL_REUSE_001.json'),
         'H4_LINEAR_INITIAL_REUSE_POLICY')
    proof = base.read(binding);old = old_plan['source_owners']
    publisher = 'gx1/contracts/immutable_event_authority_v1.py'
    publisher_test = 'tests/test_immutable_event_authority_v1.py'
    changed = {key for key in set(old)&set(source_owners) if old[key] != source_owners[key]}
    need(len(old) == 233 and len(source_owners) == 234 and not set(old)-set(source_owners)
         and set(source_owners)-set(old) == {publisher_test}
         and changed == {SELF_PATH,SELF_TEST,publisher},'H4_LINEAR_INITIAL_REUSE_OWNER_DELTA')
    bridge = h4_linear_source_bridge()
    need(proof.get('schema_version') == 'gx1_H4_linear_publisher_initial_reuse_v1'
         and proof.get('status') == 'PASS_EXACT_INITIAL_REUSE_IO_ONLY'
         and proof.get('initial_plan') == initial_plan and proof.get('initial_result') == initial_result
         and proof.get('old_source_owners') == old and proof.get('new_source_owners') == source_owners
         and proof.get('worker_io_bridge') == bridge
         and bridge['initial_reference_worker_sha256'] == old[SELF_PATH]
         and bridge['current_worker_sha256'] == source_owners[SELF_PATH],
         'H4_LINEAR_INITIAL_REUSE_PROOF')
    historical = proof.get('old_publisher',{})
    need(type(historical) is dict and historical.get('path') == str(base.REPO/publisher)
         and historical.get('sha256') == old[publisher]
         and proof.get('new_publisher') == {'path':str(base.REPO/publisher),'sha256':source_owners[publisher]}
         and base.ref(base.REPO/publisher) == proof['new_publisher'], 'H4_LINEAR_INITIAL_REUSE_PUBLISHER')
    need(old_plan['metadata'] == metadata and old_plan['recipe'] == _h4_linear_owner().fixed_direction_probability_config()
         and proof.get('linear_contract') == metadata['linear_contract']
         and proof.get('numerical_inputs') == old_plan['inputs']
         and all(inputs.get(key) == value for key,value in old_plan['inputs'].items()),
         'H4_LINEAR_INITIAL_REUSE_UNCHANGED_NUMERICS')
    return binding
# END GX1 H4 LINEAR INITIAL PUBLISHER REUSE 20261204
# BEGIN GX1 H4 LINEAR CPU CONTROL 20261204
H4_LINEAR_DESIGN = {'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_CONTROL_DESIGN_001.json',
    'sha256':'54122e7cc07cc58174a9de8cb9d9675802a3638bad84710258ad12a3c6feb424'}
H4_LINEAR_NUMERIC = ('coef_f64','intercept_f64','n_iter_i64')
H4_LINEAR_ROLES = ('initial','warm','cold','scientific','fit_diagnostic')


def _h4_linear_owner():
    from gx1.contracts import entry_direction_probability_reference_v1 as owner
    return owner


@contextmanager
def h4_linear_metadata_only():
    from sklearn.linear_model import LogisticRegression
    pure = _h4_linear_owner()
    def forbidden(*args, **kwargs):
        raise RuntimeError('H4_LINEAR_METADATA_NUMERICAL_WORK_FORBIDDEN')
    with metadata_only(), patch.object(LogisticRegression,'__init__',forbidden), \
         patch.object(LogisticRegression,'fit',forbidden), patch.object(LogisticRegression,'decision_function',forbidden), \
         patch.object(pure,'h4_linear_zero_state',forbidden), patch.object(pure,'fit_h4_linear_reference',forbidden), \
         patch.object(pure,'predict_h4_linear_reference',forbidden):
        yield


def _h4_linear_design(binding):
    if binding == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_design(binding)
    from gx1.models import native_m5_price_path_research_v1 as views
    import importlib.metadata
    need(binding in (H4_LINEAR_DESIGN,H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN),'H4_LINEAR_DESIGN_REFERENCE')
    value = base.read(binding)
    need(value['schema_version'] == 'gx1_H4_linear_control_design_v1' and value['profile'] == 'h4_linear_cpu'
         and value['status'] == 'ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION'
         and value['model_function'] == 'linear_h4_factored_preference'
         and value['temporal_manifest'] == base.read(H4_TEMPORAL_INITIAL_DESIGN)['temporal_manifest']
         and value['initial_data_design'] == H4_TEMPORAL_INITIAL_DESIGN
         and value['input_view'] == views.contract() and value['input_view']['flat_width'] == 6264
         and base.ref(value['input_view_owner']['path']) == value['input_view_owner']
         and value['solver_config'] == _h4_linear_owner().h4_linear_solver_config(binding)
         and importlib.metadata.version('scikit-learn') == value['sklearn_version']
         and importlib.metadata.version('scipy') == value['scipy_version']
         and value['execution'] == {'class':'producer','device':'cpu','memory':'12G','swap':'512M','internal_seconds':900,
             'origin':'Existing require_capped_cpu_research_producer_execution and base.QUALIFICATION_SECONDS=900; no resource/hardwareguardchanges.'}
         and all(value[k] is False for k in ('execution_authorized','training_authorized','TEST_authorized',
             'M1_authorized','GC_or_external_macro_authorized','Entry_Exit_broker_orders_spending_promotion_authorized')),
         'H4_LINEAR_ADOPTED_DESIGN')
    if binding in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN):
        node = 'next_H4_horizon_regularization' if binding == H4_HORIZON_LINEAR_DESIGN else 'next_H4_linear_control'
        need(json.loads(base.POLICY.read_text())['current_work'][WORK_KEY][node]['design'] == binding,
             'H4_LINEAR_BUDGET002_ADOPTED')
        _h4_linear_execution(value,'scientific',binding)
    if binding == H4_HORIZON_LINEAR_DESIGN:_h4_horizon_design_checks(value,binding)
    return value


def _h4_linear_parent(refs, role):
    need(type(refs) is dict and set(refs) == {'plan','claim','result','terminal','SOURCE_receipt','SOURCE_manifest','FINAL_receipt','FINAL_manifest'},
         'H4_LINEAR_PARENT_REFS')
    inputs = {'parent_'+k:v for k,v in refs.items()}
    keys = {'parent':{k:'parent_'+k for k in ancestry.PARENT_KEYS}}
    docs = {k:base.read(v) for k,v in inputs.items()}
    parent_metadata_witness(inputs,keys,docs,json.loads(base.POLICY.read_text()))
    plan,result = docs['parent_plan'],docs['parent_result']
    need(plan.get('profile') == 'h4_linear_cpu' and plan['role'] == role and result['complete'] is True
         and result['counts'] == plan['limits'] and result['linear_contract'] == plan['metadata']['linear_contract']
         and all(result[k] is True for k in ('source_unchanged','policy_unchanged','all_input_bookends')),
         'H4_LINEAR_PARENT_COMPLETE')
    return plan,result


def _h4_linear_inputs(design_ref):
    if design_ref == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_inputs(design_ref)
    design = _h4_linear_design(design_ref)
    args = _h4_temporal_initial_inputs(design['initial_data_design'])
    facts = _h4_temporal_initial_metadata(args['inputs'],args['parents'],args['architecture'])
    checked = data.metadata(design['temporal_manifest']); manifest = checked['manifest_value']
    need(design['normalization'] == args['inputs']['normalization'] and design['input_binding'] == args['inputs']['input_binding']
         and design['task_contract'] == args['inputs']['task_contract'] and design['fit_class_prior'] == args['inputs']['h4_fit_class_prior']
         and design['cohort_binding'] == args['inputs']['temporal_cohort_binding'], 'H4_LINEAR_OWN_DATA_REFS')
    inputs = {**args['inputs'],'linear_design':design_ref}
    contract = _h4_linear_owner().h4_linear_contract(feature_width=design['input_view']['flat_width'],
        view_contract_sha256=design['input_view']['contract_sha256'],
        normalization_contract_sha256=checked['normalization']['contract_sha256'],
        input_binding_contract_sha256=base.read(inputs['input_binding'])['contract_sha256'],
        task_contract_sha256=checked['h4_task_contract']['contract_sha256'],
        fit_prior_contract_sha256=checked['H4_fit_class_prior']['contract_sha256'],design_ref=design_ref)
    metadata = {'linear_contract':contract,'FIT_rows':34926,'known_rows':29774,'unknown_rows':5152,
        'class_counts':[7296,7890,14588],'fit_cutoff_ns':1625097600000000000,
        'view_contract_sha256':design['input_view']['contract_sha256'],'feature_width':6264,
        'input_normalization_sha256':checked['normalization']['contract_sha256'],
        'FIT_issue_ns_sha256':facts['FIT_issue_ns_sha256'],'FIT_source_rows_sha256':facts['FIT_source_rows_sha256']}
    return design,args,inputs,metadata,manifest


def _h4_linear_limits(role):
    values = dict.fromkeys(('classifier_fits','view_batches','view_rows','prediction_calls','prediction_rows',
        'linear_state_archive_loads','linear_state_archive_writes','linear_state_archive_readbacks',
        'frozen_prediction_packet_loads','frozen_prediction_arrays_decoded','SCORE_source_npz_decodes',
        'SCORE_source_arrays_decoded','feature_cache_payload_loads','parent_target_archive_loads',
        'parent_truth_fields_decoded','cached_H4_archive_loads','cached_H4_arrays_decoded',
        'normalization_fits','target_statistics_fits','NN_forwards','TEST_rows','CONTROL_rows'),0)
    values.update(feature_cache_payload_loads=1,parent_target_archive_loads=1,parent_truth_fields_decoded=14,
        cached_H4_archive_loads=1,cached_H4_arrays_decoded=5)
    if role == 'initial':values.update(view_batches=364,view_rows=34926,prediction_calls=1,prediction_rows=34926,
        linear_state_archive_writes=1,linear_state_archive_readbacks=2)
    elif role == 'warm':values.update(classifier_fits=2,view_batches=2,view_rows=110,prediction_calls=2,prediction_rows=220,
        linear_state_archive_writes=1,linear_state_archive_readbacks=2)
    elif role == 'cold':values.update(view_batches=2,view_rows=110,prediction_calls=1,prediction_rows=110,linear_state_archive_loads=1)
    elif role == 'fit_diagnostic':values.update(classifier_fits=2,view_batches=364,view_rows=34926,prediction_calls=1,prediction_rows=34926,
        linear_state_archive_writes=1,linear_state_archive_readbacks=2)
    else:values.update(classifier_fits=2,view_batches=736,view_rows=70579,prediction_calls=2,prediction_rows=70579,
        linear_state_archive_writes=1,linear_state_archive_readbacks=2,parent_target_archive_loads=2,
        parent_truth_fields_decoded=28,cached_H4_archive_loads=2,cached_H4_arrays_decoded=10,
        frozen_prediction_packet_loads=2,frozen_prediction_arrays_decoded=8,SCORE_source_npz_decodes=1,
        SCORE_source_arrays_decoded=15,CONTROL_rows=35653)
    return values


def build_h4_linear_plan(*, name, role, source_owners, design=H4_LINEAR_DESIGN, parent=None, diagnostic_design=None):
    need(role in H4_LINEAR_ROLES and type(name) is str and re.fullmatch(
        'H4_LINEAR_CONTROL_'+role.upper()+r'_[0-9]{8}_(?!000)[0-9]{3}',name) is not None,'H4_LINEAR_COORDINATES')
    required = {SELF_PATH,SELF_TEST,'gx1/contracts/entry_direction_probability_reference_v1.py',
        'tests/test_entry_direction_probability_reference_v1.py',MODEL_PATH,
        'gx1/models/native_m5_price_path_research_v1.py','gx1/audit/native_future_state_oof_prefix_data_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py','gx1/contracts/gx1_capped_execution_v1.py',
        'scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh'}
    need(type(source_owners) is dict and required <= set(source_owners)
         and all(base.sha(base.REPO/k) == v for k,v in source_owners.items()),'H4_LINEAR_SOURCE_OWNERS')
    with h4_linear_metadata_only():
        spec,args,inputs,metadata,manifest = _h4_linear_inputs(design)
        new_budget = design in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN,H4_FULL_PREFIX_LINEAR_DESIGN)
        need(not new_budget or role in ('initial','warm','cold','scientific') and diagnostic_design is None,
             'H4_LINEAR_BUDGET002_EXACT_ROLES')
        need(diagnostic_design is None or role in ('fit_diagnostic','scientific'),'H4_LINEAR_FIT_DIAGNOSTIC_ROLE')
        need(new_budget or role not in ('fit_diagnostic','scientific') or diagnostic_design is not None,'H4_LINEAR_FIT_DIAGNOSTIC_REQUIRED')
        if diagnostic_design is not None:
            diagnostic = _h4_linear_fit_warning_design(diagnostic_design)
            inputs.update(fit_warning_diagnostic_design=diagnostic_design,
                warning_diagnostic_fix=diagnostic['warning_diagnostic_fix'],
                original_failed_plan=diagnostic['observed_failure_plan'],original_failed_terminal=diagnostic['observed_failure_terminal'],
                original_failure_review=diagnostic['failure_review'])
        parent_refs = {} if role == 'initial' else ({'initial':parent} if role == 'warm' else {'warm':parent} if role == 'cold' else parent)
        need(type(parent_refs) is dict and set(parent_refs) == ({'initial'} if role == 'warm' else {'warm'} if role == 'cold'
             else {'initial','warm','cold'} | ({'fit_diagnostic'} if role == 'scientific' and diagnostic_design is not None else set())
             if role in ('scientific','fit_diagnostic') else set()),'H4_LINEAR_PARENT_ROLES')
        parents = {}
        for label,refs in parent_refs.items():
            old,result = _h4_linear_parent(refs,label)
            need(old['metadata']['linear_contract'] == metadata['linear_contract'],'H4_LINEAR_SAME_QUALIFIED_FUNCTION')
            if new_budget:
                need(old['source_owners'] == source_owners and old['inputs'].get('linear_design') == design,
                     'H4_LINEAR_BUDGET002_FRESH_SOURCE_AND_CONTRACT')
            elif diagnostic_design is not None and label in ('initial','warm','cold'):
                inputs['fit_warning_reuse_bridge'] = _h4_linear_diagnostic_parent_reuse(refs,old,source_owners,metadata,inputs,
                    parent_role=label,child_role=role,diagnostic_design=diagnostic_design)
            elif old['source_owners'] != source_owners:
                inputs['initial_reuse_bridge'] = _h4_linear_initial_source_reuse(refs,old,source_owners,metadata,inputs,
                    parent_role=label,child_role=role)
            if label == 'fit_diagnostic':
                need(diagnostic_design is not None and old['inputs'].get('fit_warning_diagnostic_design') == diagnostic_design
                     and old['source_owners'] == source_owners and result['counts']['classifier_fits'] == 2
                     and result['counts']['CONTROL_rows'] == result['counts']['frozen_prediction_packet_loads']
                        == result['counts']['SCORE_source_npz_decodes'] == 0,
                     'H4_LINEAR_SCIENTIFIC_REQUIRES_COMPLETE_FIT_DIAGNOSTIC')
            if label == 'initial' and role in ('warm','scientific'):
                support = result.get('qualification_support',{})
                need(support.get('rows') == support.get('known_rows') == 110 and support.get('unknown_rows') == 0
                     and type(support.get('class_counts')) is list and len(support['class_counts']) == 3
                     and all(type(v) is int and v > 0 for v in support['class_counts']),
                     'H4_LINEAR_WARM_OWN_BOTH_CLASS_SUPPORT')
            if label == 'cold':need(result['cold_parity']['fresh_process'] is True
                and result['cold_parity']['prediction_bitexact'] is True and result['cold_parity']['optimizer_resume_claimed'] is False,
                'H4_LINEAR_COLD_PROOF')
            parents[label] = {k:'linear_'+label+'_'+k for k in refs}
            inputs.update({'linear_'+label+'_'+k:v for k,v in refs.items()})
        if role == 'cold':
            warm = base.read(parent['result']);inputs.update(warm_state_metadata=warm['state_metadata'],warm_state_arrays=warm['state']['arrays'])
        if design == H4_FULL_PREFIX_LINEAR_DESIGN and role in ('initial','scientific'):
            _h4_fullprefix_scientific_inputs(spec,inputs,metadata)
        elif role == 'scientific':
            inputs.update(h4_control_arrays=manifest['score']['arrays'],h4_control_certificate=manifest['score']['certificate'],
                score_source_arrays=spec['path_source']['source_arrays'],score_source_certificate=spec['path_source']['source_certificate'],
                score_source_schema=spec['path_source']['source_schema'])
            reference = spec['native_reference']; native_plan = base.read(reference['plan']); gate = json.loads(base.POLICY.read_text())[native_plan['stage']]
            refs = {k:gate[k] for k in ('plan','claim','result','terminal')}
            refs.update({label+'_'+k:gate[label+'_backup'][k] for label in ('SOURCE','FINAL') for k in ('receipt','manifest')})
            ni = {'native_'+k:v for k,v in refs.items()}; nk = {'native':{k:'native_'+k for k in ancestry.PARENT_KEYS}}
            parent_metadata_witness(ni,nk,{k:base.read(v) for k,v in ni.items()},json.loads(base.POLICY.read_text()))
            need(refs['plan'] == reference['plan'] and refs['result'] == reference['result']
                 and {'receipt':refs['FINAL_receipt'],'manifest':refs['FINAL_manifest']} == reference['source_final'],
                 'H4_LINEAR_FROZEN_NATIVE_PARENT')
            native_result = base.read(reference['result'])
            need(native_result['FIT_predictions']['FIT_PASS002'] == reference['FIT_prediction']
                 and native_result['CONTROL_predictions'] == reference['CONTROL_prediction'],'H4_LINEAR_FROZEN_NATIVE_PREDICTIONS')
            inputs.update(ni,native_FIT_arrays=reference['FIT_prediction']['arrays'],native_CONTROL_arrays=reference['CONTROL_prediction']['arrays'])
            metadata.update(CONTROL_rows=35653,CONTROL_known_rows=30418,CONTROL_unknown_rows=5235,
                CONTROL_issue_ns_sha256=base.read(manifest['score']['certificate'])['issue_ns_sha256'],
                CONTROL_source_rows_sha256=base.read(manifest['score']['certificate'])['source_rows_sha256'])
        if design == H4_FULL_PREFIX_LINEAR_DESIGN:
            payloads = _h4_fullprefix_payloads(role)
        else:
            payloads = ['feature_archive','state_fit_arrays','h4_fit_arrays']
            if role == 'cold':payloads += ['warm_state_arrays']
            if role == 'scientific':payloads += ['h4_control_arrays','score_source_arrays','native_FIT_arrays','native_CONTROL_arrays']
        outputs = [role.upper()+'_PREDICTIONS.npz'] if role != 'scientific' else ['FIT_PREDICTIONS.npz','CONTROL_PREDICTIONS.npz']
        if role != 'cold':outputs += ['LINEAR_STATE.npz']
        if design == H4_FULL_PREFIX_LINEAR_DESIGN and role == 'initial':outputs += ['INITIAL_SCORE_PREDICTIONS.npz']
    return {'schema_version':SCHEMA+'_plan','kind':'h4_linear_cpu','profile':'h4_linear_cpu','model_function':spec['model_function'],
        'name':name,'role':role,'stage':name.lower(),'output_root':str(Path(H4_LINEAR_DESIGN['path']).parent/name),
        'source_commit':base.git('rev-parse','HEAD'),'source_owners':source_owners,'inputs':inputs,
        'linear_parents':parents,'metadata':metadata,'payload_keys':payloads,'payload_stat':{k:payload_stat(inputs[k]) for k in payloads},
        'output_payload_names':outputs,'recipe':spec['solver_config'],'path_summary_quantiles':spec['reporting']['quantiles'],
        'execution':_h4_linear_execution(spec,role,design),'limits':(_h4_fullprefix_limits(role) if design == H4_FULL_PREFIX_LINEAR_DESIGN else _h4_linear_limits(role)),
        'max_invocations':1,'training_authorized':role in ('warm','scientific','fit_diagnostic'),'main_fit_authorized':False,
        'full_epoch_authorized':False,'model_or_threshold_selection_authorized':False,'M1_used':False,'GC_used':False,
        'TEST_read_allowed':False,'Entry_Exit_broker_orders_spending_promotion_authority':False}


def _h4_linear_gate(policy,plan,binding,admitted):
    _h4_fullprefix_fit_scope(policy,plan)
    training = admitted and plan['role'] in ('warm','scientific','fit_diagnostic')
    need(all(policy.get(k) is (training if k in ('training_enabled','native_training_enabled') else False)
         for k in base.CLOSED_FLAGS),'H4_LINEAR_GLOBAL_FLAGS')
    gate = policy.get(plan['stage'],{})
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized') is admitted and gate.get('training_authorized') is training
         and gate.get('relaunch_authorized') is False and gate.get('TEST_authorized') is False and gate.get('plan') == binding
         and all(type(gate.get(k)) is int and gate[k] == v for k,v in {'max_invocations':1,'claimed_invocations':0,
             'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'H4_LINEAR_EXACT_GATE')
    q = base.read(gate['source_qualification'])
    need(q['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes',{}).get(SCHEMA) == plan['source_owners'],'H4_LINEAR_QUALIFIED_SCOPE')
    if admitted:
        work = policy['current_work'][WORK_KEY]
        need(work['active_stage'] == plan['stage'] and work['active_plan'] == binding,'H4_LINEAR_ACTIVE_OWNER')
        refs = gate.get('SOURCE_backup');need(gate.get('SOURCE_backup_verified') is True
            and type(refs) is dict and set(refs) == {'receipt','manifest'},'H4_LINEAR_SOURCE_BACKUP')
        receipt,manifest = (base.read(refs[k]) for k in ('receipt','manifest'))
        need(receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == binding
             and receipt['manifest_sha256'] == refs['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk','F_FULLFSYNC','independent_member_readback')),
             'H4_LINEAR_PHYSICAL_SOURCE')
        files = {v['path']:v['sha256'] for v in manifest['files']}
        required = [binding,gate['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path':str(base.REPO/k),'sha256':v} for k,v in plan['source_owners'].items()]
        need(type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
             and all(files.get(v['path']) == v['sha256'] for v in required),'H4_LINEAR_SOURCE_MEMBERS')


def inspect_h4_linear(path,sha256,*,admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch','--show-current') == 'work/gx1-current','H4_LINEAR_CURRENT')
    binding = {'path':str(path),'sha256':sha256};plan = base.read(binding)
    need(plan.get('profile') == plan.get('kind') == 'h4_linear_cpu' and plan['source_commit'] == base.git('rev-parse','HEAD')
         and Path(path) == Path(H4_LINEAR_DESIGN['path']).parent/(plan['name']+'_PLAN.json')
         and not Path(plan['output_root']).exists(),'H4_LINEAR_FRESH_PLAN')
    dirty = set(base.git('diff','--name-only').splitlines()) | set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'H4_LINEAR_FROZEN_SOURCE')
    with h4_linear_metadata_only():
        parent = {label:{k:plan['inputs'][v] for k,v in refs.items()} for label,refs in plan['linear_parents'].items()}
        parent = None if not parent else parent if plan['role'] in ('scientific','fit_diagnostic') else next(iter(parent.values()))
        rebuilt = build_h4_linear_plan(name=plan['name'],role=plan['role'],source_owners=plan['source_owners'],
            design=plan['inputs']['linear_design'],parent=parent,
            diagnostic_design=plan['inputs'].get('fit_warning_diagnostic_design'))
        need(plan == rebuilt and not torch.cuda.is_initialized(),'H4_LINEAR_CANONICAL_METADATA')
        pref = base.ref(base.POLICY);_h4_linear_gate(base.read(pref),plan,binding,admitted)
    guard_inputs = dict(plan['inputs']);payloads = {k:{'input_key':k} for k in plan['payload_keys']}
    for i,name in enumerate(plan['output_payload_names']):
        key = 'own_output_'+str(i);guard_inputs[key] = {'path':str(Path(plan['output_root'])/name)};payloads[key] = {'input_key':key}
    guard = ancestry.payload_guard({'inputs':guard_inputs,'payloads':payloads})
    return plan,binding,pref,guard


def _h4_linear_context(plan,population,counts,shared_provider=None):
    if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_context(plan,population,counts,shared_provider)
    ctx = data.load_context(plan['inputs']['fold_manifest'],population=population,shared_provider=shared_provider)
    target = ctx['h4_targets'];cert = ctx['h4_target_certificate']
    key = 'h4_fit_certificate' if population == 'fit' else 'h4_control_certificate'
    expected = (34926,29774,5152,[7296,7890,14588]) if population == 'fit' else (35653,30418,5235,[7880,8063,14475])
    mask = target['preference_mask'];active = np.flatnonzero(mask).astype(np.int64)
    need(cert == base.read(plan['inputs'][key]) and (ctx['rows'],len(active),ctx['rows']-len(active),np.bincount(target['preference_class'][mask],minlength=3).tolist()) == expected
         and np.array_equal(target['issue_ns'],ctx['truth']['issue_ns']) and np.array_equal(target['source_rows'],ctx['source_rows'])
         and ctx['normalization']['contract_sha256'] == plan['metadata']['input_normalization_sha256'], 'H4_LINEAR_ACTUAL_CONTEXT')
    if population == 'fit':need(np.all(target['preference_available_ns'][mask] < plan['metadata']['fit_cutoff_ns']),'H4_LINEAR_STRICT_MATURITY')
    else:need(shared_provider is ctx['provider'] and ctx['feature_archive_decodes'] == 0,'H4_LINEAR_SHARED_CONTROL_PROVIDER')
    counts['feature_cache_payload_loads'] += ctx['feature_archive_decodes'];counts['parent_target_archive_loads'] += ctx['target_archive_decodes']
    from gx1.audit import native_future_state_training_v1 as train
    counts['parent_truth_fields_decoded'] += len(train.all_tf_provider_hlc_truth_fields(ctx['target_contract']))
    counts['cached_H4_archive_loads'] += ctx['cached_H4_target_archive_decodes']
    counts['cached_H4_arrays_decoded'] += len(target)
    return ctx,target,active


def _h4_linear_matrix(plan,ctx,take,counts):
    if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_matrix(plan,ctx,take,counts)
    from gx1.models import native_m5_price_path_research_v1 as views
    matrix = np.empty((len(take),plan['metadata']['feature_width']),np.float64)
    for left in range(0,len(take),96):
        chosen = take[left:left+96];packet = data.packet(ctx,chosen)
        raw = {k:v.detach().cpu().numpy() for k,v in packet['features'].items()}
        value = views.take(raw,input_normalization=ctx['normalization'])
        need(value['contract_sha256'] == plan['metadata']['view_contract_sha256']
             and value['normalization_sha256'] == plan['metadata']['input_normalization_sha256'],'H4_LINEAR_ACTUAL_VIEW')
        matrix[left:left+len(chosen)] = value['flat_f32']
        counts['view_batches'] += 1;counts['view_rows'] += len(chosen)
    need(matrix.dtype == np.float64 and np.isfinite(matrix).all(),'H4_LINEAR_MATRIX_FINITE')
    return matrix


def _h4_linear_state_publish(root,state,contract,counts):
    pure = _h4_linear_owner();pure.require_h4_linear_state(state,contract=contract)
    arrays = {k:state[k] for k in H4_LINEAR_NUMERIC}
    published = _publish_qualification_npz(root,'LINEAR_STATE.npz',arrays)
    counts['linear_state_archive_writes'] += 1;counts['linear_state_archive_readbacks'] += 1
    document = {'state_header':{k:v for k,v in state.items() if k not in H4_LINEAR_NUMERIC},**published,
        'optimizer_resume_authorized':False}
    metadata = base.publish_json(root,'LINEAR_STATE.json',document)
    restored = {**document['state_header'],**decode_npz(published['arrays'],published['array_headers'])}
    counts['linear_state_archive_readbacks'] += 1
    pure.require_h4_linear_state(restored,contract=contract)
    need(all(np.array_equal(restored[k],state[k]) for k in H4_LINEAR_NUMERIC),'H4_LINEAR_STATE_ROUNDTRIP')
    return metadata,published,restored


def _h4_linear_proper(plan,target,prediction):
    from gx1.audit.native_ta_feature_evidence_v1 import h4_factored_preference_score_sums
    design = base.read(plan['inputs']['linear_design']);prior = base.read(plan['inputs']['h4_fit_class_prior'])
    initial = np.asarray(design['native_reference']['model_contract']['initial_component_logits_float32'],np.float32)
    def score(logits,valid):
        return h4_factored_preference_score_sums(component_logits=logits,prediction_valid=valid,
            target_class=target['preference_class'],target_known=target['preference_mask'],class_prior=prior,
            initial_component_logits_float32=initial)
    metrics = score(prediction['h4_preference_component_logits'],prediction['h4_preference_prediction_valid'])
    zero = score(np.zeros((len(target['issue_ns']),2),np.float32),np.ones((len(target['issue_ns']),1),bool))
    delta = {'joint':{k:metrics['model'][k]-zero['model'][k] if metrics['model'][k] is not None else None
        for k in ('NLL','multiclass_Brier')},'conditional_UP_DOWN':{k:metrics['conditional_UP_DOWN']['model'][k]-zero['conditional_UP_DOWN']['model'][k]
        if metrics['conditional_UP_DOWN']['model'][k] is not None else None for k in ('NLL','two_class_Brier')}}
    return {'schema_version':SCHEMA+'_h4_linear_proper_comparison','proper':metrics,
        'own_zero_INITIAL':{'proper':zero,'joint':zero['model'],'conditional_UP_DOWN':zero['conditional_UP_DOWN']['model'],
            'origin':'actual linear zero logits, distinct from built-in prior-biased encoded_INITIAL'},
        'model_minus_own_zero_INITIAL':delta}


def _h4_linear_predict(plan,matrix,state,counts):
    result = _h4_linear_owner().predict_h4_linear_reference(matrix,state,contract=plan['metadata']['linear_contract'])
    counts['prediction_calls'] += 1;counts['prediction_rows'] += len(matrix)
    return result


def _h4_linear_prediction_publish(plan,root,name,target,prediction):
    packet = {'issue_ns':target['issue_ns'],'source_rows':target['source_rows'],**prediction}
    saved = _publish_qualification_npz(root,name+'.npz',packet)
    return {**saved,'model_function':plan['model_function'],'model_contract_sha256':plan['metadata']['linear_contract']['contract_sha256'],
        'rows':len(target['issue_ns']),'task_contract':plan['inputs']['task_contract'],'fit_class_prior':plan['inputs']['h4_fit_class_prior']}


def _h4_linear_native_prediction(plan,population,target,counts):
    design = base.read(plan['inputs']['linear_design']);reference = design['native_reference'][population+'_prediction']
    arrays = _h4_scientific_views(plan['inputs']['native_'+population+'_arrays'],reference['array_headers'],
        ('issue_ns','source_rows','h4_preference_component_logits','h4_preference_prediction_valid'))
    counts['frozen_prediction_packet_loads'] += 1;counts['frozen_prediction_arrays_decoded'] += len(arrays)
    need(np.array_equal(arrays['issue_ns'],target['issue_ns']) and np.array_equal(arrays['source_rows'],target['source_rows'])
         and reference['fit_class_prior'] == plan['inputs']['h4_fit_class_prior']
         and reference['task_contract'] == plan['inputs']['task_contract'],'H4_LINEAR_NATIVE_SAME_AXES_PRIOR_TASK')
    return {k:arrays[k] for k in ('h4_preference_component_logits','h4_preference_prediction_valid')}


def _h4_linear_path_report(plan,source,target,linear_prediction,native_prediction):
    from gx1.audit.native_ta_feature_evidence_v1 import h4_factored_preference_forecast,_direction_summary
    forecasts = {name:h4_factored_preference_forecast(component_logits=p['h4_preference_component_logits'],
        prediction_valid=p['h4_preference_prediction_valid']) for name,p in (('linear',linear_prediction),('native',native_prediction))}
    selected = {k:(v == 0)|(v == 1) for k,v in forecasts.items()};n = len(target['issue_ns'])
    intersection = selected['linear'] & selected['native'];union = selected['linear'] | selected['native']
    reports = {}
    for unit in ('atr','bps'):
        observable = source['path_observed'][:,3] & (source['scale_known'][:,3] if unit == 'atr' else True)
        entries = {}
        for name,mask in (('all_linear',selected['linear']),('all_native',selected['native']),('both_directional',intersection)):
            cohort = mask & observable
            sides = {'alwaysLONG_PRIMARY':np.zeros(n,np.int64),'alwaysDOWN':np.ones(n,np.int64)}
            if name != 'all_native':sides['linear_chosen'] = forecasts['linear']
            if name != 'all_linear':sides['native_chosen'] = forecasts['native']
            cells = {}
            for label,side in sides.items():
                need(np.isin(side[cohort],[0,1]).all(),'H4_LINEAR_NO_UNRES_SIDE_IMPUTATION')
                fields = {}
                for field in ('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper'):
                    values = source[field+'_'+unit][:,3,:]
                    need(values.shape == (n,2) and np.isfinite(values[observable]).all()
                         and (field == 'mfe' or np.all(values[observable] >= 0)),'H4_LINEAR_PATH_DOMAIN')
                    fields[field] = _direction_summary(values[cohort,side[cohort]],plan['path_summary_quantiles'])
                cells[label] = fields
            entries[name] = {'forecast_selected_rows':int(mask.sum()),'observable_rows':int(cohort.sum()),
                'missing_rows':int((mask & ~observable).sum()),'target_UNKNOWN_rows':int((mask & ~target['preference_mask']).sum()),
                'target_UNKNOWN_observable_rows':int((cohort & ~target['preference_mask']).sum()),'mask_sha256':base.digest(cohort),'references':cells}
        reports[unit] = entries
    return {'full_rows':n,'union_directional_rows':int(union.sum()),'both_directional_rows':int(intersection.sum()),
        'only_linear_rows':int((selected['linear'] & ~selected['native']).sum()),
        'only_native_rows':int((selected['native'] & ~selected['linear']).sum()),'path_comparison':reports,
        'forecast_support':{name:{label:{'known':int(((values == code) & target['preference_mask']).sum()),
            'UNKNOWN':int(((values == code) & ~target['preference_mask']).sum())} for label,code in
            (('UP',0),('DOWN',1),('UNRESOLVED',2),('exact_tie',-1),('unavailable',-2))} for name,values in forecasts.items()},
        'no_UNRES_side_imputed':True,'economic_edge_proven':False}


def _h4_linear_process():
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import checkpoint_process_identity
    return checkpoint_process_identity()


def _h4_linear_execute(plan,root):
    import gc
    pure = _h4_linear_owner();counts = dict.fromkeys(plan['limits'],0);role = plan['role'];contract = plan['metadata']['linear_contract']
    ctx,target,active = _h4_linear_context(plan,'fit',counts)
    take = np.concatenate((active[:96],active[-14:])) if role in ('warm','cold') else np.arange(ctx['rows'],dtype=np.int64)
    matrix = _h4_linear_matrix(plan,ctx,take,counts)
    selected_target = {k:v[take] for k,v in target.items()};process = _h4_linear_process()
    output = {'linear_contract':contract,'model_function':plan['model_function'],'role':role,'process':process,'classifier_optimizer_resume_claimed':False}
    if role == 'initial':
        qualification_take = np.concatenate((active[:96],active[-14:]))
        labels = target['preference_class'][qualification_take];mask = target['preference_mask'][qualification_take]
        output['qualification_support'] = {'rows':len(qualification_take),'known_rows':int(mask.sum()),
            'unknown_rows':int((~mask).sum()),'class_counts':np.bincount(labels[mask],minlength=3).tolist(),
            'take_sha256':base.digest(qualification_take),'issue_ns_sha256':base.digest(target['issue_ns'][qualification_take]),
            'source_rows_sha256':base.digest(target['source_rows'][qualification_take])}
        state = pure.h4_linear_zero_state(contract)
    elif role == 'cold':
        meta = base.read(plan['inputs']['warm_state_metadata'])
        need(meta['arrays'] == plan['inputs']['warm_state_arrays'],'H4_LINEAR_COLD_STATE_BINDING')
        state = {**meta['state_header'],**decode_npz(meta['arrays'],meta['array_headers'])};counts['linear_state_archive_loads'] += 1
        pure.require_h4_linear_state(state,contract=contract)
    else:
        state = pure.fit_h4_linear_reference(matrix,selected_target['preference_class'],selected_target['preference_mask'],contract=contract,split='train')
        counts['classifier_fits'] += 2
    prediction = _h4_linear_predict(plan,matrix,state,counts)
    if role != 'cold':
        metadata,saved,restored = _h4_linear_state_publish(root,state,contract,counts)
        output.update(state_metadata=metadata,state=saved,state_header={k:v for k,v in state.items() if k not in H4_LINEAR_NUMERIC})
        if role == 'warm':
            replay = _h4_linear_predict(plan,matrix,restored,counts)
            need(all(np.array_equal(prediction[k],replay[k]) for k in prediction),'H4_LINEAR_PUBLISHED_STATE_PREDICTION_PARITY')
            output['state_readback_prediction_bitexact'] = True
    else:
        parent = base.read(plan['inputs'][plan['linear_parents']['warm']['result']])
        need(process != parent['process'] and base.digest(prediction['h4_preference_component_logits']) == parent['qualification_prediction_sha256']
             and base.digest(selected_target['issue_ns']) == parent['qualification_issue_sha256']
             and base.digest(matrix) == parent['qualification_view_sha256'],'H4_LINEAR_COLD_FRESH_PREDICTION_PARITY')
        output['cold_parity'] = {'fresh_process':True,'prediction_bitexact':True,'optimizer_resume_claimed':False,'warm_result':plan['inputs'][plan['linear_parents']['warm']['result']]}
    name = 'FIT_PREDICTIONS' if role == 'scientific' else role.upper()+'_PREDICTIONS'
    output['FIT_prediction'] = _h4_linear_prediction_publish(plan,root,name,selected_target,prediction)
    output['FIT_score'] = base.publish_json(root,'FIT_SCORE.json',{'metrics':_h4_linear_proper(plan,selected_target,prediction),'population_role':'FIT','role':role})
    if role in ('warm','cold'):
        output.update(qualification_prediction_sha256=base.digest(prediction['h4_preference_component_logits']),
            qualification_issue_sha256=base.digest(selected_target['issue_ns']),qualification_view_sha256=base.digest(matrix))
    if role == 'initial' and plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN:
        import weakref
        output['initial_memory_probe'] = _h4_fullprefix_memory_probe(plan,matrix,target,counts)
        weak = weakref.ref(matrix)
        del matrix;gc.collect()
        need(weak() is None,'H4_FULL_PREFIX_FIT_MATRIX_RELEASED')
        output['initial_SCORE_data_qualification'] = _h4_fullprefix_initial_score_qualification(plan,root,state,target,counts)
    if role == 'scientific':
        fit_native = _h4_linear_native_prediction(plan,'FIT',target,counts)
        output['FIT_native_proper'] = _h4_linear_proper(plan,target,fit_native)
        del matrix;gc.collect()
        control,control_target,_ = _h4_linear_context(plan,'score',counts,shared_provider=ctx['provider'])
        matrix = _h4_linear_matrix(plan,control,np.arange(control['rows'],dtype=np.int64),counts)
        control_prediction = _h4_linear_predict(plan,matrix,state,counts);counts['CONTROL_rows'] = control['rows']
        output['CONTROL_prediction'] = _h4_linear_prediction_publish(plan,root,'CONTROL_PREDICTIONS',control_target,control_prediction)
        native = _h4_linear_native_prediction(plan,'CONTROL',control_target,counts)
        def proper(take):
            subset = {k:v[take] for k,v in control_target.items()}
            return {name:_h4_linear_proper(plan,subset,{k:v[take] for k,v in p.items()})
                for name,p in (('linear',control_prediction),('native',native))}
        months = control_target['issue_ns'].astype('datetime64[ns]').astype('datetime64[M]')
        expected = (base.read(plan['inputs']['linear_design'])['reporting']['SCORE_months_UTC'] if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN else [f'2021-{m:02d}' for m in range(7,13)])
        need(np.unique(months).astype(str).tolist() == expected,'H4_LINEAR_ALL_CONTROL_MONTHS')
        source = (control['h4_source_events'] if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN else _h4_temporal_control_path_slice(plan,control_target,counts))
        diagnostic = {'pooled':proper(np.ones(control['rows'],bool)),
            'per_UTC_month':{m:proper(months == np.datetime64(m,'M')) for m in expected},
            **_h4_linear_path_report(plan,source,control_target,control_prediction,native),
            'interpretation_limits':base.read(plan['inputs']['linear_design'])['interpretation_limits'],'no_winner_selected':True}
        output['diagnostics'] = base.publish_json(root,'DIAGNOSTICS.json',diagnostic)
    need(counts == plan['limits'],'H4_LINEAR_ACTUAL_COUNTS')
    return {**output,'counts':counts,'complete':True,'CUDA_initialized':False,'economic_edge_proven':False}


def run_h4_linear(path,sha256,*,preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution = require_capped_cpu_research_producer_execution()
    plan,binding,policy_ref,guard = inspect_h4_linear(path,sha256,admitted=not preflight)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_LINEAR_STATE','plan':binding,'execution':execution}
    root = Path(plan['output_root']);root.mkdir()
    claim = base.publish_json(root,'CLAIM.json',{'plan':binding,'policy':policy_ref,'pid':os.getpid(),
        'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':execution})
    def timeout(_signum,_frame):raise TimeoutError('H4_LINEAR_CPU_DEADLINE')
    previous = signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);began = time.monotonic()
    try:
        import torch
        def forbidden(*args,**kwargs):raise RuntimeError('H4_LINEAR_CUDA_OR_NATIVE_MODEL_FORBIDDEN')
        with patch.object(torch.cuda,'_lazy_init',forbidden),patch.object(torch.nn.Module,'__init__',forbidden),_h4_fullprefix_runtime_scope(plan):
            report = _h4_linear_execute(plan,root)
        need(base.ref(base.POLICY) == policy_ref and all(base.sha(base.REPO/k) == v for k,v in plan['source_owners'].items()),'H4_LINEAR_SOURCE_POLICY_BOOKENDS')
        need(all(payload_stat(plan['inputs'][k]) == v for k,v in plan['payload_stat'].items())
             and guard['denied_attempts'] == 0,'H4_LINEAR_PAYLOAD_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'),'H4_LINEAR_JSON_BOOKENDS')
        result = base.publish_json(root,'RESULT.json',{**report,'plan':binding,'claim':claim,'elapsed_seconds':time.monotonic()-began,
            'execution':execution,'payload_guard':guard,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
            'TEST_accessed':False,'M1_used':False,'Entry_authority':False})
        terminal = {'status':'COMPLETE','exit_code':0,'plan':binding,'claim':claim,'result':result,'test_data_used':False}
        base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':binding,'claim':claim,
            'error_type':type(exc).__name__,'error':str(exc),'test_data_used':False});raise
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)


def _dispatch_h4_linear_main():
    if _dispatch_h4_contribution_main():return
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json',type=Path,required=True);parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--preflight',action='store_true');args = parser.parse_args()
    document = base.read({'path':str(args.plan_json),'sha256':args.plan_sha256})
    if document.get('profile') == 'h4_linear_cpu' or document.get('kind') == 'h4_linear_cpu':
        print(json.dumps(run_h4_linear(args.plan_json,args.plan_sha256,preflight=args.preflight),allow_nan=False))
    else:_dispatch_scientific_main()
# END GX1 H4 LINEAR CPU CONTROL 20261204
# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204
def h4_linear_source_bridge():
    """Exact source reversal; no old CPU/CUDA function or guard is weakened."""
    import hashlib,subprocess
    path = base.REPO/SELF_PATH;commit = '30cc97088'
    old = subprocess.check_output(['git','show',commit+':'+SELF_PATH],cwd=base.REPO).decode()
    current = path.read_text();restored = _h4_contribution_worker_projection(current)
    budget_old = subprocess.check_output(['git','show','73e4be10b:'+SELF_PATH],cwd=base.REPO).decode()
    budget_bridge_begin = '# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    budget_bridge_end = '# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    aa = restored.index(budget_bridge_begin);ab = restored.index(budget_bridge_end,aa)+len(budget_bridge_end)
    ba = budget_old.index(budget_bridge_begin);bb = budget_old.index(budget_bridge_end,ba)+len(budget_bridge_end)
    restored = restored[:aa]+budget_old[ba:bb]+restored[ab:]
    begin_budget = '# BEGIN GX1 H4 LINEAR BUDGET 002 METADATA 20261204\n'
    end_budget = '# END GX1 H4 LINEAR BUDGET 002 METADATA 20261204\n'
    need(restored.count(begin_budget) == restored.count(end_budget) == 1,'H4_LINEAR_BUDGET002_SOURCE_BOUNDARY')
    aa = restored.index(begin_budget);ab = restored.index(end_budget,aa)+len(end_budget)
    need(hashlib.sha256(restored[aa:ab].encode()).hexdigest() == 'b57096d19b314d9a1c1674d5213361e9a7b5771fc69926075a7d53b2cae2dc9b','H4_LINEAR_BUDGET002_SOURCE_SHA')
    restored = restored[:aa]+restored[ab:]
    for fresh_budget,prior_budget in (('    actual_current = (base.REPO/name).read_text()\n    current = _h4_linear_budget_pure_projection(actual_current)\n', '    current = (base.REPO/name).read_text()\n'), ("        'whole_pure_source_exact_after_reverse':True,'successful_fit_numerics_and_config_unchanged':True,\n        'actual_current_source_sha256':hashlib.sha256(actual_current.encode()).hexdigest(),\n        'scope':'Historical warning001 after exact budget002 config projection; design002 has its own declared solver cap'}", "        'whole_pure_source_exact_after_reverse':True,'successful_fit_numerics_and_config_unchanged':True}"), ("    need(binding in (H4_LINEAR_DESIGN,H4_LINEAR_DESIGN_002),'H4_LINEAR_DESIGN_REFERENCE')", "    need(binding == H4_LINEAR_DESIGN,'H4_LINEAR_DESIGN_REFERENCE')"), ("         and value['solver_config'] == _h4_linear_owner().h4_linear_solver_config(binding)", "         and value['solver_config'] == _h4_linear_owner().fixed_direction_probability_config()"), ("         'H4_LINEAR_ADOPTED_DESIGN')\n    if binding == H4_LINEAR_DESIGN_002:\n        need(json.loads(base.POLICY.read_text())['current_work'][WORK_KEY]['next_H4_linear_control']['design'] == binding,\n             'H4_LINEAR_BUDGET002_ADOPTED')\n        _h4_linear_execution(value,'scientific',binding)\n    return value\n", "         'H4_LINEAR_ADOPTED_DESIGN')\n    return value\n"), ("        new_budget = design == H4_LINEAR_DESIGN_002\n        need(not new_budget or role in ('initial','warm','cold','scientific') and diagnostic_design is None,\n             'H4_LINEAR_BUDGET002_EXACT_ROLES')\n        need(diagnostic_design is None or role in ('fit_diagnostic','scientific'),'H4_LINEAR_FIT_DIAGNOSTIC_ROLE')\n        need(new_budget or role not in ('fit_diagnostic','scientific') or diagnostic_design is not None,'H4_LINEAR_FIT_DIAGNOSTIC_REQUIRED')", "        need(diagnostic_design is None or role in ('fit_diagnostic','scientific'),'H4_LINEAR_FIT_DIAGNOSTIC_ROLE')\n        need(role not in ('fit_diagnostic','scientific') or diagnostic_design is not None,'H4_LINEAR_FIT_DIAGNOSTIC_REQUIRED')"), ("            if new_budget:\n                need(old['source_owners'] == source_owners and old['inputs'].get('linear_design') == design,\n                     'H4_LINEAR_BUDGET002_FRESH_SOURCE_AND_CONTRACT')\n            elif diagnostic_design is not None and label in ('initial','warm','cold'):\n", "            if diagnostic_design is not None and label in ('initial','warm','cold'):\n"), ("        'execution':_h4_linear_execution(spec,role,design),'limits':_h4_linear_limits(role),", "        'execution':dict(EXECUTION),'limits':_h4_linear_limits(role),")):
        need(restored.count(fresh_budget) == 1,'H4_LINEAR_BUDGET002_SOURCE_CALLSITE')
        restored = restored.replace(fresh_budget,prior_budget,1)
    need(restored == budget_old,'H4_LINEAR_BUDGET002_OLD_WORKER_BYTES')
    inspector_old = subprocess.check_output(['git','show','a633fdbf8:'+SELF_PATH],cwd=base.REPO).decode()
    inspector_bridge_begin = '# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    inspector_bridge_end = '# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    aa = restored.index(inspector_bridge_begin);ab = restored.index(inspector_bridge_end,aa)+len(inspector_bridge_end)
    ba = inspector_old.index(inspector_bridge_begin);bb = inspector_old.index(inspector_bridge_end,ba)+len(inspector_bridge_end)
    restored = restored[:aa]+inspector_old[ba:bb]+restored[ab:]
    for fresh_inspector,prior_inspector in (("        parent = None if not parent else parent if plan['role'] in ('scientific','fit_diagnostic') else next(iter(parent.values()))", "        parent = None if not parent else parent if plan['role'] == 'scientific' else next(iter(parent.values()))"), ("         and binding['path'] in {str(root/'H4_LINEAR_FIT_WARNING_REUSE_001.json'),\n             str(root/'H4_LINEAR_FIT_WARNING_REUSE_002.json')},'H4_LINEAR_DIAGNOSTIC_REUSE_POLICY')", "         and binding['path'] == str(root/'H4_LINEAR_FIT_WARNING_REUSE_001.json'),'H4_LINEAR_DIAGNOSTIC_REUSE_POLICY')")):
        need(restored.count(fresh_inspector) == 1,'H4_LINEAR_FIT_WARNING_INSPECTOR_CALLSITE')
        restored = restored.replace(fresh_inspector,prior_inspector,1)
    need(restored == inspector_old,'H4_LINEAR_FIT_WARNING_INSPECTOR_OLD_BYTES')
    diagnostic_old = subprocess.check_output(['git','show','b4c1f44f1:'+SELF_PATH],cwd=base.REPO).decode()
    # Remove this metadata bridge before matching literals that it records.
    initial_bridge_begin = '# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    initial_bridge_end = '# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    da = restored.index(initial_bridge_begin);db = restored.index(initial_bridge_end,da)+len(initial_bridge_end)
    oa = diagnostic_old.index(initial_bridge_begin);ob = diagnostic_old.index(initial_bridge_end,oa)+len(initial_bridge_end)
    restored = restored[:da]+diagnostic_old[oa:ob]+restored[db:]
    begin_diagnostic = '# BEGIN GX1 H4 LINEAR FIT WARNING DIAGNOSTIC 20261204\n'
    end_diagnostic = '# END GX1 H4 LINEAR FIT WARNING DIAGNOSTIC 20261204\n'
    need(restored.count(begin_diagnostic) == restored.count(end_diagnostic) == 1,'H4_LINEAR_FIT_WARNING_SOURCE_BOUNDARY')
    da = restored.index(begin_diagnostic);db = restored.index(end_diagnostic,da)+len(end_diagnostic)
    need(hashlib.sha256(restored[da:db].encode()).hexdigest() == 'cf31cd4c8b37c7b4eb954e244fb1de70a28e300da0dcb716e8afec9fe08cfca3','H4_LINEAR_FIT_WARNING_SOURCE_SHA')
    restored = restored[:da]+restored[db:]
    for fresh_diagnostic,prior_diagnostic in (("H4_LINEAR_ROLES = ('initial','warm','cold','scientific','fit_diagnostic')", "H4_LINEAR_ROLES = ('initial','warm','cold','scientific')"), ('def build_h4_linear_plan(*, name, role, source_owners, design=H4_LINEAR_DESIGN, parent=None, diagnostic_design=None):', 'def build_h4_linear_plan(*, name, role, source_owners, design=H4_LINEAR_DESIGN, parent=None):'), ("        spec,args,inputs,metadata,manifest = _h4_linear_inputs(design)\n        need(diagnostic_design is None or role in ('fit_diagnostic','scientific'),'H4_LINEAR_FIT_DIAGNOSTIC_ROLE')\n        need(role not in ('fit_diagnostic','scientific') or diagnostic_design is not None,'H4_LINEAR_FIT_DIAGNOSTIC_REQUIRED')\n        if diagnostic_design is not None:\n            diagnostic = _h4_linear_fit_warning_design(diagnostic_design)\n            inputs.update(fit_warning_diagnostic_design=diagnostic_design,\n                warning_diagnostic_fix=diagnostic['warning_diagnostic_fix'],\n                original_failed_plan=diagnostic['observed_failure_plan'],original_failed_terminal=diagnostic['observed_failure_terminal'],\n                original_failure_review=diagnostic['failure_review'])\n", '        spec,args,inputs,metadata,manifest = _h4_linear_inputs(design)\n'), ("             else {'initial','warm','cold'} | ({'fit_diagnostic'} if role == 'scientific' and diagnostic_design is not None else set())\n             if role in ('scientific','fit_diagnostic') else set()),'H4_LINEAR_PARENT_ROLES')", "             else {'initial','warm','cold'} if role == 'scientific' else set()),'H4_LINEAR_PARENT_ROLES')"), ("            if diagnostic_design is not None and label in ('initial','warm','cold'):\n                inputs['fit_warning_reuse_bridge'] = _h4_linear_diagnostic_parent_reuse(refs,old,source_owners,metadata,inputs,\n                    parent_role=label,child_role=role,diagnostic_design=diagnostic_design)\n            elif old['source_owners'] != source_owners:\n                inputs['initial_reuse_bridge'] = _h4_linear_initial_source_reuse(refs,old,source_owners,metadata,inputs,\n                    parent_role=label,child_role=role)\n            if label == 'fit_diagnostic':\n                need(diagnostic_design is not None and old['inputs'].get('fit_warning_diagnostic_design') == diagnostic_design\n                     and old['source_owners'] == source_owners and result['counts']['classifier_fits'] == 2\n                     and result['counts']['CONTROL_rows'] == result['counts']['frozen_prediction_packet_loads']\n                        == result['counts']['SCORE_source_npz_decodes'] == 0,\n                     'H4_LINEAR_SCIENTIFIC_REQUIRES_COMPLETE_FIT_DIAGNOSTIC')\n", "            if old['source_owners'] != source_owners:\n                inputs['initial_reuse_bridge'] = _h4_linear_initial_source_reuse(refs,old,source_owners,metadata,inputs,\n                    parent_role=label,child_role=role)\n"), ("    elif role == 'fit_diagnostic':values.update(classifier_fits=2,view_batches=364,view_rows=34926,prediction_calls=1,prediction_rows=34926,\n        linear_state_archive_writes=1,linear_state_archive_readbacks=2)\n    else:values.update(classifier_fits=2,view_batches=736,view_rows=70579,prediction_calls=2,prediction_rows=70579,", '    else:values.update(classifier_fits=2,view_batches=736,view_rows=70579,prediction_calls=2,prediction_rows=70579,'), ("        'max_invocations':1,'training_authorized':role in ('warm','scientific','fit_diagnostic'),'main_fit_authorized':False,", "        'max_invocations':1,'training_authorized':role in ('warm','scientific'),'main_fit_authorized':False,"), ("    training = admitted and plan['role'] in ('warm','scientific','fit_diagnostic')\n", "    training = admitted and plan['role'] in ('warm','scientific')\n"), ("            design=plan['inputs']['linear_design'],parent=parent,\n            diagnostic_design=plan['inputs'].get('fit_warning_diagnostic_design'))\n", "            design=plan['inputs']['linear_design'],parent=parent)\n")):
        need(restored.count(fresh_diagnostic) == 1,'H4_LINEAR_FIT_WARNING_SOURCE_CALLSITE')
        restored = restored.replace(fresh_diagnostic,prior_diagnostic,1)
    bridge_begin_diagnostic = '# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    bridge_end_diagnostic = '# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    da = restored.index(bridge_begin_diagnostic);db = restored.index(bridge_end_diagnostic,da)+len(bridge_end_diagnostic)
    oa = diagnostic_old.index(bridge_begin_diagnostic);ob = diagnostic_old.index(bridge_end_diagnostic,oa)+len(bridge_end_diagnostic)
    reconstructed_diagnostic = restored[:da]+diagnostic_old[oa:ob]+restored[db:]
    need(reconstructed_diagnostic == diagnostic_old,'H4_LINEAR_FIT_WARNING_OLD_WORKER_BYTES')
    restored = reconstructed_diagnostic
    initial_old = subprocess.check_output(['git','show','2e51e03f9:'+SELF_PATH],cwd=base.REPO).decode()
    begin_reuse = '# BEGIN GX1 H4 LINEAR INITIAL PUBLISHER REUSE 20261204\n'
    end_reuse = '# END GX1 H4 LINEAR INITIAL PUBLISHER REUSE 20261204\n'
    need(restored.count(begin_reuse) == restored.count(end_reuse) == 1,'H4_LINEAR_INITIAL_REUSE_SOURCE_BOUNDARY')
    start_reuse = restored.index(begin_reuse);stop_reuse = restored.index(end_reuse,start_reuse)+len(end_reuse)
    need(hashlib.sha256(restored[start_reuse:stop_reuse].encode()).hexdigest() == '7f7c0c36464018383413bb214774aef579626e9ca45c0ab8168c96dfeaee818a',
         'H4_LINEAR_INITIAL_REUSE_SOURCE_SHA')
    restored = restored[:start_reuse]+restored[stop_reuse:]
    fresh = "            need(old['metadata']['linear_contract'] == metadata['linear_contract'],'H4_LINEAR_SAME_QUALIFIED_FUNCTION')\n            if old['source_owners'] != source_owners:\n                inputs['initial_reuse_bridge'] = _h4_linear_initial_source_reuse(refs,old,source_owners,metadata,inputs,\n                    parent_role=label,child_role=role)\n"
    prior = "            need(old['metadata']['linear_contract'] == metadata['linear_contract']\n                 and old['source_owners'] == source_owners,'H4_LINEAR_SAME_QUALIFIED_FUNCTION')\n"
    need(restored.count(fresh) == 1,'H4_LINEAR_INITIAL_REUSE_SOURCE_CALLSITE')
    restored = restored.replace(fresh,prior,1)
    bridge_begin = '# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    bridge_end = '# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    need(restored.count(bridge_begin) == restored.count(bridge_end) == 1,'H4_LINEAR_INITIAL_REUSE_BRIDGE_BOUNDARY')
    a = restored.index(bridge_begin);b = restored.index(bridge_end,a)+len(bridge_end)
    ia = initial_old.index(bridge_begin);ib = initial_old.index(bridge_end,ia)+len(bridge_end)
    reconstructed_initial = restored[:a]+initial_old[ia:ib]+restored[b:]
    need(reconstructed_initial == initial_old,'H4_LINEAR_INITIAL_REUSE_OLD_WORKER_BYTES')
    begin = '# BEGIN GX1 H4 LINEAR CPU CONTROL 20261204\n';end = '# END GX1 H4 LINEAR CPU CONTROL 20261204\n'
    need(restored.count(begin) == restored.count(end) == 1,'H4_LINEAR_SOURCE_BLOCK_BOUNDARY')
    start = restored.index(begin);stop = restored.index(end,start)+len(end)
    need(hashlib.sha256(restored[start:stop].encode()).hexdigest() == '94deb9dca5f6c1df2eeb7989770d65536ddc23c0512e8344803b92edbd0ac5c9','H4_LINEAR_SOURCE_94deb9dca5f6c1df2eeb7989770d65536ddc23c0512e8344803b92edbd0ac5c9')
    restored = restored[:start]+restored[stop:]
    begin = '# BEGIN GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n';end = '# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204\n'
    need(restored.count(begin) == restored.count(end) == 1,'H4_LINEAR_SOURCE_BRIDGE_BOUNDARY')
    start = restored.index(begin);stop = restored.index(end,start)+len(end)
    restored = restored[:start]+restored[stop:]
    dispatch = "if __name__ == '__main__':\n    _dispatch_h4_linear_main()\n"
    need(restored.count(dispatch) == 1,'H4_LINEAR_SOURCE_DISPATCH')
    restored = restored.replace(dispatch,"if __name__ == '__main__':\n    _dispatch_scientific_main()\n",1)
    need(restored == old,'H4_LINEAR_SOURCE_OLD_BYTES')
    return {'before_commit':commit,'old_worker_sha256':hashlib.sha256(old.encode()).hexdigest(),
        'current_worker_sha256':hashlib.sha256(current.encode()).hexdigest(),'new_block_sha256':'94deb9dca5f6c1df2eeb7989770d65536ddc23c0512e8344803b92edbd0ac5c9',
        'all_old_CPU_CUDA_functions_and_dispatch_preserved':True,'only_explicit_linear_opt_in_added':True,
        'initial_reference_worker_sha256':hashlib.sha256(initial_old.encode()).hexdigest(),
        'initial_publisher_reuse_metadata_only':True,
        'diagnostic_reference_worker_sha256':hashlib.sha256(diagnostic_old.encode()).hexdigest(),
        'warning_diagnostic_metadata_only':True,
        'diagnostic_inspector_reference_worker_sha256':hashlib.sha256(inspector_old.encode()).hexdigest(),
        'diagnostic_inspector_metadata_fix_only':True,
        'budget_reference_worker_sha256':hashlib.sha256(budget_old.encode()).hexdigest(),
        'budget002_contract_metadata_only':True,'execute_data_scoring_byteidentical':True}
# END GX1 H4 LINEAR CPU SOURCE BRIDGE 20261204
# BEGIN GX1 FROZEN H4 CONTRIBUTION 20261205
H4_CONTRIBUTION_KIND = 'h4_frozen_contribution'
H4_DEPENDENCY_KIND = 'h4_frozen_dependency'
H4_SUPPORT_SIGNAL_KIND = 'h4_frozen_support_signal'
H4_SUPPORT_SIGNAL_DESIGN = {'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_SUPPORT_SIGNAL_DESIGN_20261205_001.json','sha256':'601c1937760112b3bf8adcdd0b69f8c4d0075b6045da8853445b0ac358c63bc1'}
H4_DEPENDENCY_DESIGN = {'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_DEPENDENCY_DESIGN_20261205_001.json','sha256':'4df3b62800c89833592e1a84b71b3f590c36614624279c8315d44388c211e6f8'}
H4_CONTRIBUTION_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FROZEN_CONTRIBUTION_DESIGN_20261205_001.json',
    'sha256': '4c5a933fd4afb72175b2bc52e95160d0667ad4349ebc677deb06ead28cf7258c'}
H4_CONTRIBUTION_PAYLOADS = ('feature_archive', 'state_fit_arrays', 'h4_fit_arrays', 'h4_control_arrays',
    'linear_state_arrays', 'linear_FIT_predictions', 'linear_CONTROL_predictions')
H4_CONTRIBUTION_EXECUTION = {**EXECUTION, 'internal_seconds': 900}


def _h4_contribution_worker_projection(source):
    """Reverse only this explicit metadata/dispatch extension before old bridges."""
    import subprocess
    old = subprocess.check_output(['git', 'show', '5b19518dc:' + SELF_PATH], cwd=base.REPO).decode()
    begin = '# BEGIN GX1 FROZEN H4 CONTRIBUTION 20261205\n'
    end = '# END GX1 FROZEN H4 CONTRIBUTION 20261205\n'
    need(source.count(begin) == source.count(end) == 1, 'H4_LINEAR_SOURCE_CONTRIBUTION_BOUNDARY')
    a = source.index(begin); b = source.index(end, a) + len(end)
    restored = source[:a] + source[b:]
    restored = _h4_horizon_worker_projection(_h4_fullprefix_worker_projection(restored))
    replacements = (
        ('    current = path.read_text();restored = _h4_contribution_worker_projection(current)\n',
         '    current = path.read_text();restored = current\n'),
        ('    current = _h4_linear_budget_pure_projection(_h4_contribution_pure_projection(actual_current))\n',
         '    current = _h4_linear_budget_pure_projection(actual_current)\n'),
        ('def _dispatch_h4_linear_main():\n    if _dispatch_h4_contribution_main():return\n',
         'def _dispatch_h4_linear_main():\n'))
    for fresh, prior in replacements:
        need(restored.count(fresh) == 1, 'H4_LINEAR_SOURCE_CONTRIBUTION_CALLSITE')
        restored = restored.replace(fresh, prior, 1)
    need(restored == old, 'H4_LINEAR_SOURCE_CONTRIBUTION_OLD_BYTES')
    return restored


def _h4_contribution_pure_projection(source):
    import subprocess
    name = 'gx1/contracts/entry_direction_probability_reference_v1.py'
    old = subprocess.check_output(['git', 'show', '5b19518dc:' + name], cwd=base.REPO).decode()
    source = _h4_linear_owner().h4_horizon_source_projection(_h4_linear_owner().h4_support_source_projection(_h4_linear_owner().h4_full_prefix_source_projection(source)))
    need(source.startswith(old), 'H4_LINEAR_SOURCE_CONTRIBUTION_PURE_PREFIX')
    return old


def h4_contribution_source_bridge():
    import hashlib
    worker = (base.REPO / SELF_PATH).read_text()
    prior = _h4_contribution_worker_projection(worker)
    name = 'gx1/contracts/entry_direction_probability_reference_v1.py'
    pure = (base.REPO / name).read_text()
    old_pure = _h4_contribution_pure_projection(pure)
    return {'before_commit': '5b19518dc', 'old_worker_sha256': hashlib.sha256(prior.encode()).hexdigest(),
        'old_pure_sha256': hashlib.sha256(old_pure.encode()).hexdigest(),
        'worker_sha256': base.sha(base.REPO / SELF_PATH), 'pure_sha256': base.sha(base.REPO / name),
        'old_numerical_and_data_functions_byteidentical': True,
        'only_new_opt_in_and_exact_metadata_source_projection': True}


def _h4_contribution_inputs():
    """Authenticate retained data and frozen state through their original parents."""
    from gx1.models import native_m5_price_path_research_v1 as views
    spec = base.read(H4_CONTRIBUTION_DESIGN)
    policy = json.loads(base.POLICY.read_text())
    need(policy['current_work'][WORK_KEY]['next_H4_frozen_contribution']['design'] == H4_CONTRIBUTION_DESIGN
         and not any(spec['authority'].values()) and spec['new_run_plan_or_claim_created'] is False,
         'H4_CONTRIBUTION_ADOPTED_DESIGN')
    keys = ('fold_manifest', 'normalization', 'input_binding', 'source_snapshot', 'feature_archive',
        'state_fit_arrays', 'state_fit_certificate', 'h4_fit_arrays', 'h4_control_arrays',
        'h4_fit_certificate', 'h4_control_certificate', 'h4_fit_class_prior', 'task_contract',
        'linear_state_metadata', 'linear_state_arrays', 'linear_FIT_predictions', 'linear_CONTROL_predictions',
        'parent_fold_manifest')
    inputs = {k: spec['inputs'][k] for k in keys}
    stability = base.read(spec['inputs']['stability_review'])
    stability_plan = base.read(stability['plan'])
    parents = {}
    for role in ('linear', 'temporal_data'):
        refs = {k: stability_plan['inputs'][v] for k, v in stability_plan['parents'][role].items()}
        refs.update({f'SOURCE_{k}': stability_plan['inputs'][role + '_SOURCE_' + k] for k in ('receipt', 'manifest')})
        parents[role] = {k: role + '_' + k for k in ancestry.PARENT_KEYS}
        inputs.update({role + '_' + k: v for k, v in refs.items()})
    documents = {k: base.read(v) for k, v in inputs.items() if Path(v['path']).suffix == '.json'}
    parent_metadata_witness(inputs, parents, documents, policy)
    old_plan = documents['linear_plan']; result = documents['linear_result']
    need(inputs['linear_plan'] == spec['inputs']['linear_plan']
         and inputs['linear_result'] == spec['inputs']['linear_result']
         and result['complete'] is True and result['counts'] == old_plan['limits']
         and result['state_metadata'] == inputs['linear_state_metadata']
         and result['state']['arrays'] == inputs['linear_state_arrays'], 'H4_CONTRIBUTION_FROZEN_PARENT')
    checked = data.metadata(inputs['fold_manifest']); manifest = checked['manifest_value']
    state_meta = documents['linear_state_metadata']; contract = state_meta['state_header']['contract']
    view = views.contract(); lineage = views.flat_column_lineage()
    reconstructed = _h4_linear_owner().h4_linear_contract(feature_width=view['flat_width'],
        view_contract_sha256=view['contract_sha256'], normalization_contract_sha256=checked['normalization']['contract_sha256'],
        input_binding_contract_sha256=documents['input_binding']['contract_sha256'],
        task_contract_sha256=checked['h4_task_contract']['contract_sha256'],
        fit_prior_contract_sha256=checked['H4_fit_class_prior']['contract_sha256'], design_ref=spec['inputs']['linear_design'])
    need(contract == reconstructed == old_plan['metadata']['linear_contract']
         and contract['contract_sha256'] == spec['linear_contract_sha256']
         and view['contract_sha256'] == spec['view_contract_sha256']
         and lineage['contract_sha256'] == spec['lineage_contract_sha256']
         and state_meta['arrays'] == inputs['linear_state_arrays'] and state_meta['state_header']['phase'] == 'FIT',
         'H4_CONTRIBUTION_EXACT_FROZEN_FUNCTION')
    parent_fold = documents['parent_fold_manifest']
    need(manifest['base_fold_manifest'] == inputs['parent_fold_manifest']
         and parent_fold['fit']['arrays'] == inputs['state_fit_arrays']
         and documents['source_snapshot']['archive'] == inputs['feature_archive']
         and manifest['normalization'] == inputs['normalization']
         and manifest['input_binding_ref'] == inputs['input_binding']
         and manifest['H4_fit_class_prior'] == inputs['h4_fit_class_prior']
         and manifest['task_contract'] == inputs['task_contract'], 'H4_CONTRIBUTION_OWN_PREFIX_DATA')
    for population, slot in (('FIT', 'fit'), ('CONTROL', 'score')):
        prediction = result[population + '_prediction']; cert = documents['h4_' + ('fit' if slot == 'fit' else 'control') + '_certificate']
        need(prediction['arrays'] == inputs['linear_' + population + '_predictions']
             and prediction['rows'] == cert['rows'] == spec['populations'][population]['rows']
             and manifest[slot]['arrays'] == inputs['h4_' + ('fit' if slot == 'fit' else 'control') + '_arrays']
             and cert['known_rows'] == spec['populations'][population]['known']
             and cert['unknown_rows'] == spec['populations'][population]['unknown']
             and cert['class_counts'] == spec['populations'][population]['class_counts_UP_DOWN_UNRES']
             and prediction['model_contract_sha256'] == contract['contract_sha256']
             and prediction['task_contract'] == inputs['task_contract'] and prediction['fit_class_prior'] == inputs['h4_fit_class_prior'],
             'H4_CONTRIBUTION_POPULATION_BINDING')
    inputs['contribution_design'] = dict(H4_CONTRIBUTION_DESIGN)
    metadata = {**old_plan['metadata'], 'lineage_contract_sha256': lineage['contract_sha256'],
        'source_bridge': h4_contribution_source_bridge()}
    return spec, inputs, parents, metadata


def build_h4_contribution_plan(*, name, source_owners):
    need(type(name) is str and re.fullmatch(r'H4_FROZEN_CONTRIBUTION_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'H4_CONTRIBUTION_NAME')
    required = {SELF_PATH, SELF_TEST, 'gx1/contracts/entry_direction_probability_reference_v1.py',
        'tests/test_entry_direction_probability_reference_v1.py', 'gx1/models/native_m5_price_path_research_v1.py',
        'gx1/audit/native_future_state_oof_prefix_data_v1.py', 'gx1/contracts/gx1_capped_execution_v1.py',
        'gx1/contracts/native_m5_direction_io_firewall_v1.py', 'scripts/gx1_capped_run.sh'}
    need(type(source_owners) is dict and required <= set(source_owners)
         and all(base.sha(base.REPO / k) == v for k, v in source_owners.items()), 'H4_CONTRIBUTION_SOURCE_SCOPE')
    with h4_linear_metadata_only():
        spec, inputs, parents, metadata = _h4_contribution_inputs()
    limits = {'feature_cache_payload_loads': 1, 'parent_target_archive_loads': 2, 'parent_truth_fields_decoded': 28,
        'cached_H4_archive_loads': 2, 'cached_H4_arrays_decoded': 10, 'view_batches': 736, 'view_rows': 70579,
        'linear_state_archive_loads': 1, 'frozen_prediction_packet_loads': 2, 'frozen_prediction_arrays_decoded': 8}
    return {'schema_version': SCHEMA + '_plan', 'kind': H4_CONTRIBUTION_KIND, 'profile': H4_CONTRIBUTION_KIND,
        'name': name, 'stage': name.lower(), 'source_commit': base.git('rev-parse', 'HEAD'),
        'source_owners': source_owners, 'inputs': inputs, 'parents': parents, 'metadata': metadata,
        'output_root': str(Path(H4_CONTRIBUTION_DESIGN['path']).parent / name),
        'execution': dict(H4_CONTRIBUTION_EXECUTION), 'max_invocations': 1,
        'payload_keys': list(H4_CONTRIBUTION_PAYLOADS),
        'payload_stat': {k: payload_stat(inputs[k]) for k in H4_CONTRIBUTION_PAYLOADS},
        'physical_decode_budget': {'archive_opens': 8, 'array_decodes': 78}, 'limits': limits,
        'training_authorized': False, 'TEST_read_allowed': False, 'M1_used': False, 'GC_used': False,
        'model_or_threshold_selection_authorized': False, 'Entry_Exit_broker_orders_spending_promotion_authority': False}


def _h4_contribution_gate(policy, plan, binding, admitted):
    need(all(policy.get(k) is False for k in base.CLOSED_FLAGS), 'H4_CONTRIBUTION_GLOBAL_FLAGS')
    gate = policy.get(plan['stage'], {})
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized') is admitted and gate.get('training_authorized') is False
         and gate.get('relaunch_authorized') is False and gate.get('TEST_authorized') is False and gate.get('plan') == binding
         and all(type(gate.get(k)) is int and gate[k] == v for k, v in {'max_invocations': 1,
             'claimed_invocations': 0, 'completed_invocations': 0, 'remaining_invocations': int(admitted)}.items()),
         'H4_CONTRIBUTION_ONE_USE_GATE')
    q = base.read(gate['source_qualification'])
    need(q['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes', {}).get(plan.get('kind',H4_CONTRIBUTION_KIND)) == plan['source_owners'],
         'H4_CONTRIBUTION_QUALIFIED_SCOPE')
    if admitted:
        work = policy['current_work'][WORK_KEY]
        need(work['active_stage'] == plan['stage'] and work['active_plan'] == binding, 'H4_CONTRIBUTION_ACTIVE_OWNER')
        refs = gate.get('SOURCE_backup')
        need(gate.get('SOURCE_backup_verified') is True and type(refs) is dict
             and set(refs) == {'receipt', 'manifest'}, 'H4_CONTRIBUTION_SOURCE_BACKUP')
        receipt, manifest = (base.read(refs[k]) for k in ('receipt', 'manifest'))
        need(receipt['label'] == 'SOURCE' and receipt['plan'] == manifest['plan'] == binding
             and receipt['manifest_sha256'] == refs['manifest']['sha256']
             and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback')),
             'H4_CONTRIBUTION_PHYSICAL_SOURCE')
        files = {v['path']: v['sha256'] for v in manifest['files']}
        required = [binding, gate['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path': str(base.REPO / k), 'sha256': v} for k, v in plan['source_owners'].items()]
        need(type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files'])
             and all(files.get(v['path']) == v['sha256'] for v in required), 'H4_CONTRIBUTION_SOURCE_MEMBERS')


def inspect_h4_contribution(path, sha256, *, admitted):
    import torch
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'H4_CONTRIBUTION_CURRENT')
    binding = {'path': str(path), 'sha256': sha256}; plan = base.read(binding)
    need(plan.get('kind') == plan.get('profile') and plan['kind'] in (H4_CONTRIBUTION_KIND,H4_DEPENDENCY_KIND,H4_SUPPORT_SIGNAL_KIND)
         and plan['source_commit'] == base.git('rev-parse', 'HEAD')
         and Path(path) == Path(H4_CONTRIBUTION_DESIGN['path']).parent / (plan['name'] + '_PLAN.json')
         and not Path(plan['output_root']).exists(), 'H4_CONTRIBUTION_FRESH_SOURCE_PLAN')
    dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}, 'H4_CONTRIBUTION_FROZEN_SOURCE')
    with h4_linear_metadata_only():
        builder = (build_h4_support_signal_plan if plan['kind'] == H4_SUPPORT_SIGNAL_KIND else
            build_h4_dependency_plan if plan['kind'] == H4_DEPENDENCY_KIND else build_h4_contribution_plan)
        rebuilt = builder(name=plan['name'], source_owners=plan['source_owners'])
        need(plan == rebuilt and not torch.cuda.is_initialized(), 'H4_CONTRIBUTION_CANONICAL_METADATA')
        pref = base.ref(base.POLICY); _h4_contribution_gate(base.read(pref), plan, binding, admitted)
    need(set(k for k, v in plan['inputs'].items() if Path(v['path']).suffix == '.npz') == set(H4_CONTRIBUTION_PAYLOADS)
         and len({plan['inputs'][k]['path'] for k in H4_CONTRIBUTION_PAYLOADS}) == 7,
         'H4_CONTRIBUTION_SEVEN_PAYLOADS')
    guard = ancestry.payload_guard({'inputs': plan['inputs'], 'payloads': {k: {'input_key': k} for k in H4_CONTRIBUTION_PAYLOADS}})
    return plan, binding, pref, guard


@contextmanager
def _h4_contribution_decode_counter(plan):
    """Measure actual archive/member accesses, not inferred logical truth fields."""
    real_load = np.load; real_getitem = np.lib.npyio.NpzFile.__getitem__
    paths = {v['path'] for k, v in plan['inputs'].items() if k in H4_CONTRIBUTION_PAYLOADS}
    counts = {'archive_opens': 0, 'array_decodes': 0, 'by_archive': {p: {'opens': 0, 'arrays': 0} for p in sorted(paths)}}
    def load(path, *args, **kwargs):
        name = os.fspath(path)
        need(name in paths and kwargs.get('allow_pickle') is False, 'H4_CONTRIBUTION_DECODE_PATH')
        counts['archive_opens'] += 1; counts['by_archive'][name]['opens'] += 1
        return real_load(path, *args, **kwargs)
    def getitem(archive, key):
        name = archive.zip.filename
        need(name in paths and key in archive.files, 'H4_CONTRIBUTION_DECODE_MEMBER')
        counts['array_decodes'] += 1; counts['by_archive'][name]['arrays'] += 1
        return real_getitem(archive, key)
    with patch.object(np, 'load', load), patch.object(np.lib.npyio.NpzFile, '__getitem__', getitem):
        yield counts
    need({k: counts[k] for k in ('archive_opens', 'array_decodes')} == plan['physical_decode_budget'],
         'H4_CONTRIBUTION_PHYSICAL_DECODE_BUDGET')


def _h4_contribution_execute(plan, root):
    import gc
    from gx1.models import native_m5_price_path_research_v1 as views
    pure = _h4_linear_owner(); counts = dict.fromkeys(plan['limits'], 0)
    state_metadata = base.read(plan['inputs']['linear_state_metadata'])
    state = {**state_metadata['state_header'], **decode_npz(plan['inputs']['linear_state_arrays'], state_metadata['array_headers'])}
    pure.require_h4_linear_state(state, contract=plan['metadata']['linear_contract']); counts['linear_state_archive_loads'] += 1
    original_result = base.read(plan['inputs']['linear_result'])
    lineage = views.flat_column_lineage(); outputs = {}; timings = {}; provider = None
    for population, slot in (('FIT', 'fit'), ('CONTROL', 'score')):
        began = time.monotonic()
        ctx, target, _ = _h4_linear_context(plan, slot, counts, shared_provider=provider)
        provider = ctx['provider']; hydrated = time.monotonic()
        matrix = _h4_linear_matrix(plan, ctx, np.arange(ctx['rows'], dtype=np.int64), counts)
        matrix_ready = time.monotonic()
        descriptor = original_result[population + '_prediction']
        saved = decode_npz(plan['inputs']['linear_' + population + '_predictions'], descriptor['array_headers'])
        counts['frozen_prediction_packet_loads'] += 1; counts['frozen_prediction_arrays_decoded'] += len(saved)
        need(np.array_equal(saved['issue_ns'], target['issue_ns']) and np.array_equal(saved['source_rows'], target['source_rows'])
             and saved['h4_preference_prediction_valid'].dtype == np.bool_
             and saved['h4_preference_prediction_valid'].shape == (ctx['rows'], 1)
             and saved['h4_preference_prediction_valid'].all(), 'H4_CONTRIBUTION_EXACT_SAVED_AXES_VALIDITY')
        if plan['kind'] == H4_SUPPORT_SIGNAL_KIND:
            reporter = pure.frozen_h4_linear_support_signal_report
            extra = {'preference_available_ns_i64': target['preference_available_ns']}
        else:
            reporter = pure.frozen_h4_linear_dependency_report if plan['kind'] == H4_DEPENDENCY_KIND else pure.frozen_h4_linear_contribution_report
            extra = {}
        report = reporter(matrix, state, contract=plan['metadata']['linear_contract'],
            lineage=lineage, lineage_contract_sha256=plan['metadata']['lineage_contract_sha256'],
            preference_class_i64=target['preference_class'], preference_mask_bool=target['preference_mask'],
            issue_ns_i64=target['issue_ns'], saved_component_logits_f32=saved['h4_preference_component_logits'], **extra)
        suffix = ('_SUPPORT_SIGNAL.json' if plan['kind'] == H4_SUPPORT_SIGNAL_KIND else
            '_DEPENDENCIES.json' if plan['kind'] == H4_DEPENDENCY_KIND else '_CONTRIBUTIONS.json')
        outputs[population] = base.publish_json(root, population + suffix, report)
        timings[population] = {'context_seconds': hydrated - began, 'matrix_seconds': matrix_ready - hydrated,
            'report_and_publication_seconds': time.monotonic() - matrix_ready}
        del matrix, ctx, target, saved, report
        gc.collect()
    need(counts == plan['limits'], 'H4_CONTRIBUTION_LOGICAL_COUNTS')
    return {'reports': outputs, 'counts': counts, 'timings': timings,
        'lineage_contract_sha256': lineage['contract_sha256'], 'frozen_prediction_calls': 2,
        'internal_additional_F64_component_decision_replays': 8 if plan['kind'] == H4_SUPPORT_SIGNAL_KIND else 4,
        'zero_work': {k: 0 for k in ('classifier_fits', 'optimizer_updates', 'NN_forwards', 'normalization_fits',
            'target_statistics_fits', 'feature_builds', 'state_writes', 'checkpoint_loads', 'TEST_rows')},
        'maximum_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'complete': True, 'CUDA_initialized': False, 'economic_edge_proven': False}


def run_h4_contribution(path, sha256, *, preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution = require_capped_cpu_research_producer_execution()
    plan, binding, pref, guard = inspect_h4_contribution(path, sha256, admitted=not preflight)
    if preflight:
        return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_STATE', 'plan': binding, 'execution': execution}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': pref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame):raise TimeoutError('H4_CONTRIBUTION_CPU_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); began = time.monotonic()
    try:
        import torch
        import sklearn.linear_model
        def forbidden(*args, **kwargs):raise RuntimeError('H4_CONTRIBUTION_FIT_NN_CUDA_CHECKPOINT_FORBIDDEN')
        for key in H4_CONTRIBUTION_PAYLOADS:
            need(base.ref(plan['inputs'][key]['path']) == plan['inputs'][key], 'H4_CONTRIBUTION_INPUT_SHA')
        with patch.object(torch.cuda, '_lazy_init', forbidden), patch.object(torch.nn.Module, '__init__', forbidden), \
             patch.object(torch.optim.Optimizer, '__init__', forbidden), patch.object(torch, 'load', forbidden), \
             patch.object(sklearn.linear_model.LogisticRegression, 'fit', forbidden), \
             patch.object(pure := _h4_linear_owner(), 'fit_h4_linear_reference', forbidden), \
             _h4_contribution_decode_counter(plan) as decoded:
            report = _h4_contribution_execute(plan, root)
        need(base.ref(base.POLICY) == pref and all(base.sha(base.REPO / k) == v for k, v in plan['source_owners'].items()),
             'H4_CONTRIBUTION_SOURCE_POLICY_BOOKENDS')
        need(all(payload_stat(plan['inputs'][k]) == v and base.ref(plan['inputs'][k]['path']) == plan['inputs'][k]
                 for k, v in plan['payload_stat'].items()) and guard['denied_attempts'] == 0, 'H4_CONTRIBUTION_PAYLOAD_BOOKENDS')
        need(all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json'),
             'H4_CONTRIBUTION_JSON_BOOKENDS')
        result = base.publish_json(root, 'RESULT.json', {**report, 'plan': binding, 'claim': claim,
            'elapsed_seconds': time.monotonic() - began, 'execution': execution, 'physical_decodes': decoded,
            'payload_guard': guard, 'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'TEST_accessed': False, 'M1_used': False, 'Entry_authority': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': result, 'test_data_used': False}
        base.publish_json(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1, 'plan': binding, 'claim': claim,
            'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False}); raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)


def _dispatch_h4_contribution_main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json', type=Path, required=True); parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight', action='store_true'); args = parser.parse_args()
    value = base.read({'path': str(args.plan_json), 'sha256': args.plan_sha256})
    if value.get('kind') not in (H4_CONTRIBUTION_KIND,H4_DEPENDENCY_KIND,H4_SUPPORT_SIGNAL_KIND) and value.get('profile') not in (H4_CONTRIBUTION_KIND,H4_DEPENDENCY_KIND,H4_SUPPORT_SIGNAL_KIND):return False
    print(json.dumps(run_h4_contribution(args.plan_json, args.plan_sha256, preflight=args.preflight), allow_nan=False))
    return True


def build_h4_dependency_plan(*, name, source_owners):
    need(type(name) is str and re.fullmatch(r'H4_FROZEN_DEPENDENCY_[0-9]{8}_(?!000)[0-9]{3}',name) is not None,
         'H4_DEPENDENCY_NAME')
    with h4_linear_metadata_only():
        spec = base.read(H4_DEPENDENCY_DESIGN);policy = json.loads(base.POLICY.read_text())
        node = policy['current_work'][WORK_KEY]['next_H4_dependency']
        old = policy['current_work'][WORK_KEY]['next_H4_frozen_contribution']
        need(node['design'] == H4_DEPENDENCY_DESIGN and spec['contribution_plan'] == old['plan']
             and spec['contribution_result'] == old['result'] and spec['training_authorized'] is spec['TEST_authorized'] is False,
             'H4_DEPENDENCY_ADOPTED_DESIGN')
        plan = build_h4_contribution_plan(name=name.replace('H4_FROZEN_DEPENDENCY_','H4_FROZEN_CONTRIBUTION_',1),
            source_owners=source_owners)
        inputs = plan['inputs'];parents = plan['parents'];gate = policy[old['stage']]
        refs = {k:gate[k] for k in ('plan','claim','result','terminal')}
        refs.update({label+'_'+k:gate[label+'_backup'][k] for label in ('SOURCE','FINAL') for k in ('receipt','manifest')})
        parents['contribution'] = {k:'contribution_'+k for k in ancestry.PARENT_KEYS}
        inputs.update({'contribution_'+k:v for k,v in refs.items()})
        parent_metadata_witness(inputs,parents,{k:base.read(v) for k,v in inputs.items() if Path(v['path']).suffix == '.json'},policy)
        need(spec['original_contribution_design'] == inputs['contribution_design']
             and all(spec[k] == inputs[j] for k,j in [('input_binding','input_binding'),('task_contract','task_contract'),
                 ('normalization','normalization'),('prior','h4_fit_class_prior')])
             and spec['lineage_contract_sha256'] == plan['metadata']['lineage_contract_sha256']
             and spec['payload_keys'] == plan['payload_keys'] and spec['physical_decode_budget'] == plan['physical_decode_budget']
             and spec['execution'] == plan['execution'],'H4_DEPENDENCY_SAME_FROZEN_DATA_BUDGET')
        inputs['dependency_design'] = dict(H4_DEPENDENCY_DESIGN)
        plan.update(kind=H4_DEPENDENCY_KIND,profile=H4_DEPENDENCY_KIND,name=name,stage=name.lower(),
            output_root=str(Path(H4_DEPENDENCY_DESIGN['path']).parent/name))
        return plan

H4_HORIZON_LINEAR_DESIGN = {'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_HORIZON_REGULARIZATION_DESIGN_20261205_001.json','sha256':'fb137eb831e08d9967e466549bb3433ca50f19f73e152da6dc797e2c5cba8347'}

_H4_HORIZON_WORKER_METADATA_REPLACEMENTS = [('    if design_ref != H4_LINEAR_DESIGN_002:\n', '    if design_ref not in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN):\n'), ("    need(binding in (H4_LINEAR_DESIGN,H4_LINEAR_DESIGN_002),'H4_LINEAR_DESIGN_REFERENCE')\n", "    need(binding in (H4_LINEAR_DESIGN,H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN),'H4_LINEAR_DESIGN_REFERENCE')\n"), ("    if binding == H4_LINEAR_DESIGN_002:\n        need(json.loads(base.POLICY.read_text())['current_work'][WORK_KEY]['next_H4_linear_control']['design'] == binding,\n", "    if binding in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN):\n        node = 'next_H4_horizon_regularization' if binding == H4_HORIZON_LINEAR_DESIGN else 'next_H4_linear_control'\n        need(json.loads(base.POLICY.read_text())['current_work'][WORK_KEY][node]['design'] == binding,\n"), ('        new_budget = design == H4_LINEAR_DESIGN_002\n', '        new_budget = design in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN)\n'), ("        _h4_linear_execution(value,'scientific',binding)\n    return value\n", "        _h4_linear_execution(value,'scientific',binding)\n    if binding == H4_HORIZON_LINEAR_DESIGN:_h4_horizon_design_checks(value,binding)\n    return value\n")]

def _h4_horizon_worker_projection(source):
    for before, after in reversed(_H4_HORIZON_WORKER_METADATA_REPLACEMENTS):
        need(source.count(after) == 1, 'H4_LINEAR_SOURCE_HORIZON_METADATA_CALLSITE')
        source = source.replace(after,before,1)
    return source


def _h4_horizon_design_checks(value,binding):
    policy = json.loads(base.POLICY.read_text());work = policy['current_work'][WORK_KEY]
    goal = work['active_goal_1_4'];node = work['next_H4_horizon_regularization'];dep = work['next_H4_dependency']
    need(goal['training_authorization'] == 'ONE_QUALIFIED_CANDIDATE_AFTER_DIAGNOSIS'
         and goal['steps']['1'] == 'COMPLETE_FROZEN_PAIR_CLASS_MONTH_DIAGNOSIS'
         and goal['steps']['2'] == 'COMPLETE_NO_MEASURED_DATA_DEFECT_NO_DATA_CHANGE'
         and dep['goal_complete'] is True and node['candidate_count'] == 1
         and node['qualification_fit_calls_budget'] == node['main_fit_calls_budget'] == 2
         and value['diagnosis_result'] == dep['result'] and value['candidate_scope']['max_candidate_models'] == 1,
         'H4_HORIZON_DIAGNOSED_ONE_CANDIDATE')
    result = base.read(dep['result']);gate = policy[dep['stage']]
    need(gate['status'] == 'CLOSED_CONSUMED_COMPLETE' and gate['SOURCE_backup_verified'] and gate['FINAL_backup_verified']
         and result['complete'] is True and all(v == 0 for v in result['zero_work'].values())
         and all(result[k] for k in ('source_unchanged','policy_unchanged','all_input_bookends')),
         'H4_HORIZON_CLOSED_ZERO_FIT_DIAGNOSIS')
    origin = value['regularization_origin'];ratio = _h4_linear_owner().h4_horizon_regularization_ratio()
    task = base.read(value['task_contract']);input_binding = base.read(value['input_binding'])
    need(origin['geometric_overlap_factor'] == ratio and origin['horizon_ns'] == task['horizon_ns']
         and origin['tick_ns'] == input_binding['source_bar_seconds'] * 1_000_000_000
         and origin['C_new'] == value['solver_config']['C'] == origin['C_old'] / ratio
         and origin['effective_independent_sample_size_claimed'] is origin['CONTROL_tuning'] is False,
         'H4_HORIZON_EXACT_DECLARED_SCALING')


def build_h4_support_signal_plan(*, name, source_owners):
    need(type(name) is str and re.fullmatch(r'H4_FROZEN_SUPPORT_SIGNAL_[0-9]{8}_(?!000)[0-9]{3}', name) is not None,
         'H4_SUPPORT_SIGNAL_NAME')
    with h4_linear_metadata_only():
        spec = base.read(H4_SUPPORT_SIGNAL_DESIGN); policy = json.loads(base.POLICY.read_text())
        work = policy['current_work'][WORK_KEY]; node = work['next_H4_support_signal']; old = work['next_H4_dependency']
        need(node['design'] == H4_SUPPORT_SIGNAL_DESIGN
             and spec['dependency_plan'] == old['plan'] and spec['dependency_result'] == old['result']
             and spec['training_authorized'] is spec['TEST_authorized'] is spec['feature_selection'] is
                 spec['threshold_or_model_selection'] is False
             and work['long_term_edge_goal']['training_authorized'] is False
             and work['long_term_edge_goal']['TEST_authorized'] is False,
             'H4_SUPPORT_SIGNAL_ADOPTED_DESIGN')
        plan = build_h4_dependency_plan(name=name.replace('H4_FROZEN_SUPPORT_SIGNAL_', 'H4_FROZEN_DEPENDENCY_', 1),
            source_owners=source_owners)
        inputs = plan['inputs']; parents = plan['parents']; gate = policy[old['stage']]
        refs = {key: gate[key] for key in ('plan', 'claim', 'result', 'terminal')}
        refs.update({label + '_' + key: gate[label + '_backup'][key]
            for label in ('SOURCE', 'FINAL') for key in ('receipt', 'manifest')})
        parents['dependency'] = {key: 'dependency_' + key for key in ancestry.PARENT_KEYS}
        inputs.update({'dependency_' + key: value for key, value in refs.items()})
        need(spec['original_dependency_design'] == inputs['dependency_design']
             and all(spec[key] == inputs[slot] for key, slot in [('input_binding', 'input_binding'),
                 ('task_contract', 'task_contract'), ('normalization', 'normalization'), ('prior', 'h4_fit_class_prior')])
             and spec['lineage_contract_sha256'] == plan['metadata']['lineage_contract_sha256']
             and spec['payload_keys'] == plan['payload_keys']
             and spec['physical_decode_budget'] == plan['physical_decode_budget']
             and spec['execution'] == plan['execution'] and spec['view_rows'] == plan['limits']['view_rows']
             and spec['view_batches'] == plan['limits']['view_batches'],
             'H4_SUPPORT_SIGNAL_SAME_FROZEN_DATA_BUDGET')
        review = base.read(spec['previous_goal_review'])
        need(spec['previous_goal_review'] == work['next_H4_horizon_regularization']['final_review']
             and review['goal_scope_complete'] is True and review['working_correction_found'] is False
             and review['TEST_accessed'] is False and type(review['candidate_count']) is int and review['candidate_count'] == 1,
             'H4_SUPPORT_SIGNAL_PREVIOUS_NEGATIVE_REVIEW')
        parent_metadata_witness(inputs, parents,
            {key: base.read(value) for key, value in inputs.items() if Path(value['path']).suffix == '.json'}, policy)
        base.read(spec['data_semantics_audit'])
        inputs.update(support_signal_design=dict(H4_SUPPORT_SIGNAL_DESIGN),
            previous_goal_review=spec['previous_goal_review'], data_semantics_audit=spec['data_semantics_audit'])
        plan.update(kind=H4_SUPPORT_SIGNAL_KIND, profile=H4_SUPPORT_SIGNAL_KIND, name=name, stage=name.lower(),
            output_root=str(Path(H4_SUPPORT_SIGNAL_DESIGN['path']).parent / name))
        return plan
H4_FULL_PREFIX_LINEAR_DESIGN = {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FULL_PREFIX_LINEAR_DESIGN_20261205_001.json',
    'sha256': '786b8a4b0ab1e8474531403f9e75a63101e24bdc958a720c8c51e02d7fad3fef'}


def _h4_fullprefix_worker_projection(source):
    for before, after in reversed(H4_FULL_PREFIX_WORKER_REPLACEMENTS):
        need(source.count(after) == 1, 'H4_FULL_PREFIX_SOURCE_CALLSITE')
        source = source.replace(after, before, 1)
    return source


def _h4_fullprefix_design(binding):
    from gx1.models import native_m5_price_path_research_v1 as views
    need(binding == H4_FULL_PREFIX_LINEAR_DESIGN, 'H4_FULL_PREFIX_EXACT_DESIGN')
    spec = base.read(binding); node = json.loads(base.POLICY.read_text())['current_work'][WORK_KEY]['next_H4_full_prefix_preparation']
    need(node['design'] == binding and node['source_data_resource_preparation_authorized'] is True
         and spec['schema_version'] == 'gx1_H4_full_prefix_linear_design_v1'
         and spec['status'] == 'ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION'
         and spec['profile'] == 'h4_linear_cpu' and spec['model_function'] == 'linear_h4_factored_preference'
         and spec['input_view'] == views.contract() and spec['input_view']['flat_width'] == 6264
         and base.ref(spec['input_view_owner']['path']) == spec['input_view_owner']
         and spec['solver_config'] == _h4_linear_owner().h4_linear_solver_config(binding)
         and spec['execution'] == EXECUTION and spec['fresh_INITIAL_and_mechanics_required'] is True
         and spec['full_native_equal_information_claim'] is False
         and all(spec[k] is False for k in ('execution_authorized', 'training_authorized', 'TEST_authorized',
             'M1_authorized', 'GC_or_external_macro_authorized', 'Entry_Exit_broker_orders_spending_promotion_authorized')),
         'H4_FULL_PREFIX_ADOPTED_DESIGN')
    old = base.read(spec['scientific_execution_ceiling_origin'])
    need(spec['scientific_execution_ceiling_origin'] == H4_HORIZON_LINEAR_DESIGN
         and spec['scientific_execution_ceiling'] == old['scientific_execution'], 'H4_FULL_PREFIX_EXISTING_CEILING')
    return spec


def _h4_fullprefix_inputs(design_ref):
    from gx1.models import native_m5_price_path_research_v1 as views
    spec = _h4_fullprefix_design(design_ref)
    args = h4_qualification_inputs()
    facts = h4_qualification_metadata(args['inputs'], args['parents'], args['architecture'])
    inputs = dict(args['inputs']); fold = base.read(inputs['fold_manifest'])
    feature = base.read(inputs['features_result']); qualification = base.read(feature['feature_qualification'])
    norm = base.read(inputs['normalization']); binding = base.read(inputs['input_binding']); view = views.contract()
    need(spec['cache_feature_result'] == inputs['features_result']
         and spec['cache_feature_qualification'] == feature['feature_qualification']
         and qualification['identity'] == feature['identity'] and qualification['full_population_checked'] is True
         and qualification['identity']['inputs']['old_fold_manifest'] == spec['fold_manifest'] == inputs['fold_manifest']
         and qualification['identity']['normalization_sha256'] == norm['contract_sha256']
         and qualification['identity']['view_contract_sha256'] == view['contract_sha256']
         and feature['coverage'] == spec['cached_input_coverage']
         and feature['full_native_equal_information_claim'] is spec['full_native_equal_information_claim'] is False,
         'H4_FULL_PREFIX_CACHE_INPUT_IDENTITY')
    for population in ('fit', 'score'):
        axis = qualification['identity']['populations'][population]
        need(axis == {key: fold[population][key] for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')}
             and qualification['populations'][population]['shape'] == [axis['rows'], view['flat_width']]
             and qualification['populations'][population]['dtype'] == '<f4'
             and spec['flat_bindings'][population] == feature['view_bindings'][population]['flat'],
             'H4_FULL_PREFIX_CACHED_AXES')
    for expected, key in [('normalization', 'normalization'), ('input_binding', 'input_binding'),
            ('task_contract', 'task_contract'), ('fit_target_certificate', 'h4_fit_certificate'),
            ('fit_class_prior', 'h4_fit_class_prior'), ('fit_arrays', 'h4_fit_arrays'), ('full_axis_proof', 'h4_full_axis_proof')]:
        need(spec[expected] == inputs[key], 'H4_FULL_PREFIX_OWN_DATA:' + key)
    cache_inputs = {'cached_feature_qualification': feature['feature_qualification'],
        'fit_flat': spec['flat_bindings']['fit'], 'score_flat': spec['flat_bindings']['score']}
    historical = {**inputs, **cache_inputs}
    parent_metadata_witness(historical, args['parents'],
        {key: base.read(value) for key, value in historical.items() if Path(value['path']).suffix == '.json'},
        json.loads(base.POLICY.read_text()))
    reuse = base.read(spec['cached_input_reuse'])
    need(reuse['flat_bindings'] == spec['flat_bindings'] and reuse['normalization'] == inputs['normalization']
         and reuse['input_binding'] == inputs['input_binding'] and reuse['view'] == view
         and reuse['all30original_view_function_class_bodies_byteexact'] is True,
         'H4_FULL_PREFIX_REUSE_PROOF')
    inputs.update(cache_inputs, linear_design=design_ref, cache_reuse_review=spec['cached_input_reuse'],
        full_prefix_clarification=spec['binding_clarification'])
    contract = _h4_linear_owner().h4_linear_contract(feature_width=view['flat_width'],
        view_contract_sha256=view['contract_sha256'], normalization_contract_sha256=norm['contract_sha256'],
        input_binding_contract_sha256=binding['contract_sha256'], task_contract_sha256=base.read(inputs['task_contract'])['contract_sha256'],
        fit_prior_contract_sha256=base.read(inputs['h4_fit_class_prior'])['contract_sha256'], design_ref=design_ref)
    need({key: spec['FIT'][key] for key in ('rows', 'known_rows', 'unknown_rows', 'class_counts')} ==
         {'rows': facts['FIT_rows'], 'known_rows': facts['known_rows'], 'unknown_rows': facts['unknown_rows'], 'class_counts': facts['class_counts']},
         'H4_FULL_PREFIX_FIT_FACTS')
    metadata = {'linear_contract': contract, 'FIT_rows': facts['FIT_rows'], 'known_rows': facts['known_rows'],
        'unknown_rows': facts['unknown_rows'], 'class_counts': facts['class_counts'], 'fit_cutoff_ns': facts['fit_cutoff_ns'],
        'view_contract_sha256': view['contract_sha256'], 'feature_width': view['flat_width'],
        'input_normalization_sha256': norm['contract_sha256'], 'FIT_issue_ns_sha256': facts['FIT_issue_ns_sha256'],
        'FIT_source_rows_sha256': facts['FIT_source_rows_sha256'], 'cached_flat_input_function': True,
        'full_native_equal_information_claim': False, 'input_cache_coverage': feature['coverage']}
    return spec, args, inputs, metadata, fold


def _h4_fullprefix_scientific_inputs(spec, inputs, metadata):
    reference = spec['native_reference']; result = base.read(reference['result']); old = base.read(reference['plan'])
    policy = json.loads(base.POLICY.read_text()); gate = policy[old['stage']]
    need(result['plan'] == reference['plan'] and result['complete'] is True
         and result['FIT_predictions']['FIT_PASS002'] == reference['FIT_prediction']
         and result['SCORE_predictions'] == reference['CONTROL_prediction']
         and old['metadata']['model_contract'] == reference['model_contract']
         and gate['FINAL_backup'] == reference['source_final'], 'H4_FULL_PREFIX_FROZEN_NATIVE')
    refs = {key: gate[key] for key in ('plan', 'claim', 'result', 'terminal')}
    refs.update({label + '_' + key: gate[label + '_backup'][key] for label in ('SOURCE', 'FINAL') for key in ('receipt', 'manifest')})
    ni = {'native_' + key: value for key, value in refs.items()}
    parent_metadata_witness(ni, {'native': {key: 'native_' + key for key in ancestry.PARENT_KEYS}},
        {key: base.read(value) for key, value in ni.items()}, policy)
    score = spec['SCORE_projection']; diagnostic = base.read(score['containing_diagnostics'])
    own = diagnostic['SCORE_target_certificate']
    need(own['contract_sha256'] == score['certificate_contract_sha256']
         and own['array_headers'] == score['five_projected_array_headers'], 'H4_FULL_PREFIX_QUALIFIED_SCORE')
    inputs.update(ni, native_FIT_arrays=reference['FIT_prediction']['arrays'],
        native_CONTROL_arrays=reference['CONTROL_prediction']['arrays'], score_source_arrays=score['original_price_path_arrays'],
        score_source_certificate=score['original_price_path_certificate'], score_source_schema=score['model_schema'],
        qualified_SCORE_projection=score['containing_diagnostics'])
    metadata.update(CONTROL_rows=spec['SCORE']['rows'], CONTROL_known_rows=score['known_rows'],
        CONTROL_unknown_rows=score['unknown_rows'], CONTROL_issue_ns_sha256=spec['SCORE']['issue_ns_sha256'],
        CONTROL_source_rows_sha256=spec['SCORE']['source_rows_sha256'])


def _h4_fullprefix_execution(spec, role):
    need(role in ('initial', 'warm', 'cold', 'scientific'), 'H4_FULL_PREFIX_ROLE')
    return dict(spec['scientific_execution_ceiling'] if role == 'scientific' else spec['execution'])


def _h4_fullprefix_payloads(role):
    values = ['fit_flat', 'h4_fit_arrays']
    if role == 'cold': values.append('warm_state_arrays')
    if role in ('initial', 'scientific'): values += ['score_flat', 'score_source_arrays', 'native_FIT_arrays', 'native_CONTROL_arrays']
    return values


def _h4_fullprefix_limits(role):
    values = dict.fromkeys(_h4_linear_limits(role), 0)
    values.update(cached_H4_archive_loads=1, cached_H4_arrays_decoded=5,
        cached_F32_matrix_loads=1, cached_F32_array_SHA_checks=1,
        cached_flat_rows_selected=(110 if role in ('warm', 'cold') else 70579),
        SCORE_target_projections=0, NOFIT_memory_probe_calls=0, resource_selected_row_allocations=0)
    if role == 'initial': values.update(prediction_calls=2, prediction_rows=141460,
        linear_state_archive_writes=1, linear_state_archive_readbacks=2,
        NOFIT_memory_probe_calls=1, resource_selected_row_allocations=2,
        cached_F32_matrix_loads=2, cached_F32_array_SHA_checks=2, cached_flat_rows_selected=141460,
        frozen_prediction_packet_loads=2, frozen_prediction_arrays_decoded=8,
        SCORE_source_npz_decodes=1, SCORE_source_arrays_decoded=15, SCORE_target_projections=1, CONTROL_rows=70881)
    elif role == 'warm': values.update(classifier_fits=2, prediction_calls=2, prediction_rows=220,
        linear_state_archive_writes=1, linear_state_archive_readbacks=2)
    elif role == 'cold': values.update(prediction_calls=1, prediction_rows=110, linear_state_archive_loads=1)
    else: values.update(classifier_fits=2, cached_F32_matrix_loads=2, cached_F32_array_SHA_checks=2,
        cached_flat_rows_selected=141460, prediction_calls=2, prediction_rows=141460,
        linear_state_archive_writes=1, linear_state_archive_readbacks=2,
        frozen_prediction_packet_loads=2, frozen_prediction_arrays_decoded=8,
        SCORE_source_npz_decodes=1, SCORE_source_arrays_decoded=15, SCORE_target_projections=1, CONTROL_rows=70881)
    return values


def _h4_fullprefix_context(plan, population, counts, shared_provider=None):
    from gx1.audit.native_ta_feature_evidence_v1 import project_h4_preference_score_targets
    need(population in ('fit', 'score') and shared_provider is None, 'H4_FULL_PREFIX_NO_RAW_PROVIDER')
    spec = base.read(plan['inputs']['linear_design']); inputs = plan['inputs']
    if population == 'fit':
        cert = base.read(inputs['h4_fit_certificate']); target = decode_npz(inputs['h4_fit_arrays'], cert['array_headers'])
        counts['cached_H4_archive_loads'] += 1; counts['cached_H4_arrays_decoded'] += len(target)
        source = None
    else:
        source_cert = base.read(inputs['score_source_certificate'])
        source = _h4_scientific_views(inputs['score_source_arrays'], source_cert['array_headers'], H4_SCI_SOURCE_KEYS)
        counts['SCORE_source_npz_decodes'] += 1; counts['SCORE_source_arrays_decoded'] += len(source)
        target, cert = project_h4_preference_score_targets(source_arrays={key: source[key] for key in RELATIVE_SOURCE_KEYS},
            source_certificate=source_cert, source_certificate_ref=inputs['score_source_certificate'],
            source_schema=base.read(inputs['score_source_schema']), source_schema_ref=inputs['score_source_schema'],
            fit_task_contract=base.read(inputs['task_contract']), fit_target_certificate=base.read(inputs['h4_fit_certificate']),
            fit_class_prior=base.read(inputs['h4_fit_class_prior']), max_rows=spec['SCORE']['rows'],
            expected_known_rows=spec['SCORE']['known_rows'])
        counts['SCORE_target_projections'] += 1
        need(cert == base.read(inputs['qualified_SCORE_projection'])['SCORE_target_certificate'], 'H4_FULL_PREFIX_SCORE_CERTIFICATE_PARITY')
    axis = spec['FIT' if population == 'fit' else 'SCORE']
    need(set(target) == set(H4_PREFERENCE_TARGET_KEYS), 'H4_FULL_PREFIX_FIVE_TARGET_FIELDS')
    data._h4_temporal_target_domain(target, axis['lower_ns'], axis['upper_ns'])
    known = target['preference_mask']; active = np.flatnonzero(known).astype(np.int64)
    need(len(target['issue_ns']) == axis['rows'] and len(active) == axis['known_rows']
         and axis['rows'] - len(active) == axis['unknown_rows']
         and np.bincount(target['preference_class'][known], minlength=3).tolist() == axis['class_counts']
         and base.digest(target['issue_ns']) == axis['issue_ns_sha256']
         and base.digest(target['source_rows']) == axis['source_rows_sha256'], 'H4_FULL_PREFIX_TARGET_AXES_MASKS')
    ctx = {'rows': axis['rows'], 'normalization': base.read(inputs['normalization']), 'provider': None,
        'cached_population': population, 'raw_provider_used': False, 'h4_source_events': source,
        'h4_score_certificate': cert if population == 'score' else None}
    need(ctx['normalization']['contract_sha256'] == plan['metadata']['input_normalization_sha256'], 'H4_FULL_PREFIX_CONTEXT_NORM')
    return ctx, target, active


def _h4_fullprefix_matrix(plan, ctx, take, counts):
    import hashlib
    population = ctx['cached_population']; key = 'fit_flat' if population == 'fit' else 'score_flat'
    reference = plan['inputs'][key]; qualification = base.read(plan['inputs']['cached_feature_qualification'])
    expected = qualification['populations'][population]; before = payload_stat(reference)
    need(base.ref(reference['path']) == reference and take.dtype == np.int64 and take.ndim == 1
         and len(take) > 0 and len(np.unique(take)) == len(take)
         and take.min() >= 0 and take.max() < ctx['rows'], 'H4_FULL_PREFIX_CACHE_BYTES_TAKE')
    flat = np.load(reference['path'], mmap_mode='r', allow_pickle=False)
    counts['cached_F32_matrix_loads'] += 1
    try:
        need(isinstance(flat, np.memmap) and not flat.flags.writeable and flat.flags.c_contiguous
             and flat.dtype.str == '<f4' and list(flat.shape) == expected['shape']
             and flat.shape == (ctx['rows'], plan['metadata']['feature_width']), 'H4_FULL_PREFIX_CACHE_HEADER')
        digest = hashlib.sha256()
        for start in range(0, len(flat), base.BATCH_ROWS): digest.update(flat[start:start + base.BATCH_ROWS].tobytes())
        need(digest.hexdigest() == expected['flat_array_sha256'], 'H4_FULL_PREFIX_CACHE_ARRAY_SHA')
        counts['cached_F32_array_SHA_checks'] += 1
        complete = np.array_equal(take, np.arange(ctx['rows'], dtype=np.int64))
        matrix = np.array(flat if complete else flat[take], dtype=np.float64, order='C', copy=True)
    finally:
        if isinstance(flat, np.memmap): flat._mmap.close()
    need(payload_stat(reference) == before == plan['payload_stat'][key]
         and matrix.dtype == np.float64 and matrix.flags.c_contiguous and np.isfinite(matrix).all(),
         'H4_FULL_PREFIX_CACHE_BOOKEND_F64')
    counts['cached_flat_rows_selected'] += len(take)
    return matrix


def _h4_fullprefix_memory_snapshot():
    lines = Path('/proc/self/cgroup').read_text().splitlines()
    need(len(lines) == 1 and lines[0].startswith('0::/'), 'H4_FULL_PREFIX_UNIFIED_CGROUP')
    relative = lines[0][3:]; root = Path('/sys/fs/cgroup') / relative.lstrip('/')
    need('..' not in Path(relative).parts, 'H4_FULL_PREFIX_CGROUP_PATH')
    def integer(name):
        text = (root / name).read_text().strip(); need(text.isdigit(), 'H4_FULL_PREFIX_CGROUP_INTEGER:' + name); return int(text)
    def mapping(name): return {key: int(value) for key, value in (line.split() for line in (root / name).read_text().splitlines())}
    return {'cgroup': relative, 'memory_current': integer('memory.current'), 'memory_peak': integer('memory.peak'),
        'memory_max': integer('memory.max'), 'swap_current': integer('memory.swap.current'),
        'swap_max': integer('memory.swap.max'), 'events': mapping('memory.events'),
        'memory_stat': {key: value for key, value in mapping('memory.stat').items() if key in ('anon', 'file', 'kernel')},
        'process_peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def _h4_fullprefix_memory_probe(plan, matrix, target, counts):
    import gc
    from sklearn.utils.validation import check_array
    began = time.monotonic(); snapshots = [{'stage': 'before_copies', **_h4_fullprefix_memory_snapshot()}]
    rows = None; live = []
    masks = [target['preference_mask'], target['preference_mask'] & (target['preference_class'] < 2)]
    for component, mask in enumerate(masks):
        created = np.ascontiguousarray(matrix[mask], dtype=np.float64)
        validated = check_array(created, accept_sparse='csr', dtype=np.float64, order='C', copy=False)
        need(validated is created and np.shares_memory(validated, created)
             and validated.__array_interface__['data'][0] == created.__array_interface__['data'][0],
             'H4_FULL_PREFIX_SKLEARN_NO_EXTRA_MATRIX_COPY')
        live.append({'component': component, 'rows': len(created), 'created_bytes': created.nbytes,
            'prior_selected_copy_live_bytes': 0 if rows is None else rows.nbytes,
            'matrix_plus_selected_live_bytes': matrix.nbytes + created.nbytes + (0 if rows is None else rows.nbytes),
            'sklearn_validation_shares_identical_storage': True})
        snapshots.append({'stage': 'event' if component == 0 else 'side_RHS_with_event_still_live', **_h4_fullprefix_memory_snapshot()})
        rows = created
        del created, validated
        counts['resource_selected_row_allocations'] += 1
    del rows
    gc.collect(); snapshots.append({'stage': 'selected_copies_released', **_h4_fullprefix_memory_snapshot()})
    maximum = max(value['matrix_plus_selected_live_bytes'] for value in live)
    expected = base.read(plan['inputs']['linear_design'])['INITIAL_memory_probe']
    need(matrix.nbytes == expected['base_F64_matrix_bytes'] and live[0]['created_bytes'] == expected['event_F64_copy_bytes']
         and live[1]['created_bytes'] == expected['side_F64_copy_bytes'] and maximum == expected['matrix_and_transition_copy_bytes'],
         'H4_FULL_PREFIX_EXACT_COPY_LIFETIME_BYTES')
    first, last = snapshots[0], snapshots[-1]
    need(all(s['cgroup'] == first['cgroup'] and s['memory_max'] == first['memory_max']
         and s['swap_max'] == first['swap_max'] for s in snapshots)
         and all(last['events'][key] == first['events'][key] for key in ('max', 'oom', 'oom_kill'))
         and last['swap_current'] <= first['swap_current'], 'H4_FULL_PREFIX_NO_MEMORY_CAP_OR_SWAP_GROWTH')
    counts['NOFIT_memory_probe_calls'] += 1
    return {'classifier_fits': 0, 'elapsed_seconds': time.monotonic() - began, 'selected_row_copy_lifetimes': live,
        'snapshots': snapshots, 'selected_copies_explicitly_released': True,
        'F32_mapping_closed_before_probe': True, 'cgroup_file_cache_not_assumed_released': True,
        'optimizer_runtime_or_convergence_qualified': False}


def _h4_fullprefix_fit_scope(policy, plan):
    if plan['inputs']['linear_design'] != H4_FULL_PREFIX_LINEAR_DESIGN: return
    need(plan['role'] in ('initial', 'warm', 'cold', 'scientific'), 'H4_FULL_PREFIX_PLAN_ROLE')
    if plan['role'] in ('warm', 'scientific'):
        node = policy['current_work'][WORK_KEY]['next_H4_full_prefix_preparation']
        need(node['new_candidate_fit_authorized'] is True and node['training_authorized'] is True,
             'H4_FULL_PREFIX_NEW_FIT_SCOPE_NOT_OPEN')


def _h4_fullprefix_initial_score_qualification(plan, root, state, fit_target, counts):
    native_fit = _h4_linear_native_prediction(plan, 'FIT', fit_target, counts)
    need(native_fit['h4_preference_prediction_valid'].all(), 'H4_FULL_PREFIX_NATIVE_FIT_VALID_AXIS')
    ctx, target, _ = _h4_fullprefix_context(plan, 'score', counts)
    matrix = _h4_fullprefix_matrix(plan, ctx, np.arange(ctx['rows'], dtype=np.int64), counts)
    prediction = _h4_linear_predict(plan, matrix, state, counts)
    native = _h4_linear_native_prediction(plan, 'CONTROL', target, counts)
    need(native['h4_preference_prediction_valid'].all(), 'H4_FULL_PREFIX_NATIVE_SCORE_VALID_AXIS')
    counts['CONTROL_rows'] = ctx['rows']
    saved = _h4_linear_prediction_publish(plan, root, 'INITIAL_SCORE_PREDICTIONS', target, prediction)
    return {'source_population_role': 'SCORE', 'SCORE_rows': ctx['rows'],
        'target_certificate': ctx['h4_score_certificate'], 'zero_INITIAL_prediction': saved,
        'zero_INITIAL_proper': _h4_linear_proper(plan, target, prediction),
        'native_FIT_SCORE_packets_axes_prior_task_validated': True,
        'reference_model_forwards': 0, 'raw_provider_used': False, 'classifier_fits': 0,
        'FIT_matrix_released_before_SCORE_matrix': True}


@contextmanager
def _h4_fullprefix_runtime_scope(plan):
    if plan['inputs']['linear_design'] != H4_FULL_PREFIX_LINEAR_DESIGN or plan['role'] != 'initial':
        yield; return
    import torch
    import sklearn.linear_model
    def forbidden(*args, **kwargs): raise RuntimeError('H4_FULL_PREFIX_INITIAL_FIT_OPTIMIZER_CHECKPOINT_FORBIDDEN')
    with patch.object(sklearn.linear_model.LogisticRegression, '__init__', forbidden), \
         patch.object(sklearn.linear_model.LogisticRegression, 'fit', forbidden), \
         patch.object(_h4_linear_owner(), 'fit_h4_linear_reference', forbidden), \
         patch.object(torch.optim.Optimizer, '__init__', forbidden), patch.object(torch, 'load', forbidden):
        yield

H4_FULL_PREFIX_WORKER_REPLACEMENTS = (('def _h4_linear_design(binding):\n', 'def _h4_linear_design(binding):\n    if binding == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_design(binding)\n'), ('def _h4_linear_execution(spec,role,design_ref):\n', 'def _h4_linear_execution(spec,role,design_ref):\n    if design_ref == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_execution(spec,role)\n'), ('def _h4_linear_inputs(design_ref):\n', 'def _h4_linear_inputs(design_ref):\n    if design_ref == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_inputs(design_ref)\n'), ('        new_budget = design in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN)\n', '        new_budget = design in (H4_LINEAR_DESIGN_002,H4_HORIZON_LINEAR_DESIGN,H4_FULL_PREFIX_LINEAR_DESIGN)\n'), ("        if role == 'scientific':\n            inputs.update(h4_control_arrays=", "        if design == H4_FULL_PREFIX_LINEAR_DESIGN and role in ('initial','scientific'):\n            _h4_fullprefix_scientific_inputs(spec,inputs,metadata)\n        elif role == 'scientific':\n            inputs.update(h4_control_arrays="), ("        payloads = ['feature_archive','state_fit_arrays','h4_fit_arrays']\n        if role == 'cold':payloads += ['warm_state_arrays']\n        if role == 'scientific':payloads += ['h4_control_arrays','score_source_arrays','native_FIT_arrays','native_CONTROL_arrays']\n", "        if design == H4_FULL_PREFIX_LINEAR_DESIGN:\n            payloads = _h4_fullprefix_payloads(role)\n        else:\n            payloads = ['feature_archive','state_fit_arrays','h4_fit_arrays']\n            if role == 'cold':payloads += ['warm_state_arrays']\n            if role == 'scientific':payloads += ['h4_control_arrays','score_source_arrays','native_FIT_arrays','native_CONTROL_arrays']\n"), ("        if role != 'cold':outputs += ['LINEAR_STATE.npz']\n", "        if role != 'cold':outputs += ['LINEAR_STATE.npz']\n        if design == H4_FULL_PREFIX_LINEAR_DESIGN and role == 'initial':outputs += ['INITIAL_SCORE_PREDICTIONS.npz']\n"), ("\n        'execution':_h4_linear_execution(spec,role,design),'limits':_h4_linear_limits(role),", "\n        'execution':_h4_linear_execution(spec,role,design),'limits':(_h4_fullprefix_limits(role) if design == H4_FULL_PREFIX_LINEAR_DESIGN else _h4_linear_limits(role)),"), ('def _h4_linear_gate(policy,plan,binding,admitted):\n', 'def _h4_linear_gate(policy,plan,binding,admitted):\n    _h4_fullprefix_fit_scope(policy,plan)\n'), ('def _h4_linear_context(plan,population,counts,shared_provider=None):\n', "def _h4_linear_context(plan,population,counts,shared_provider=None):\n    if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_context(plan,population,counts,shared_provider)\n"), ('def _h4_linear_matrix(plan,ctx,take,counts):\n', "def _h4_linear_matrix(plan,ctx,take,counts):\n    if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN:return _h4_fullprefix_matrix(plan,ctx,take,counts)\n"), ("    if role == 'scientific':\n        fit_native = _h4_linear_native_prediction(plan,'FIT',target,counts)\n", "    if role == 'initial' and plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN:\n        import weakref\n        output['initial_memory_probe'] = _h4_fullprefix_memory_probe(plan,matrix,target,counts)\n        weak = weakref.ref(matrix)\n        del matrix;gc.collect()\n        need(weak() is None,'H4_FULL_PREFIX_FIT_MATRIX_RELEASED')\n        output['initial_SCORE_data_qualification'] = _h4_fullprefix_initial_score_qualification(plan,root,state,target,counts)\n    if role == 'scientific':\n        fit_native = _h4_linear_native_prediction(plan,'FIT',target,counts)\n"), ("        expected = [f'2021-{m:02d}' for m in range(7,13)]\n", "        expected = (base.read(plan['inputs']['linear_design'])['reporting']['SCORE_months_UTC'] if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN else [f'2021-{m:02d}' for m in range(7,13)])\n"), ('        source = _h4_temporal_control_path_slice(plan,control_target,counts)\n', "        source = (control['h4_source_events'] if plan['inputs']['linear_design'] == H4_FULL_PREFIX_LINEAR_DESIGN else _h4_temporal_control_path_slice(plan,control_target,counts))\n"), ("with patch.object(torch.cuda,'_lazy_init',forbidden),patch.object(torch.nn.Module,'__init__',forbidden):\n            report = _h4_linear_execute(plan,root)\n", "with patch.object(torch.cuda,'_lazy_init',forbidden),patch.object(torch.nn.Module,'__init__',forbidden),_h4_fullprefix_runtime_scope(plan):\n            report = _h4_linear_execute(plan,root)\n"))

# END GX1 FROZEN H4 CONTRIBUTION 20261205
if __name__ == '__main__':
    _dispatch_h4_linear_main()
