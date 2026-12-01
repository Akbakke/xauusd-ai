"""Synthetic orchestration checks, not genuine NN/checkpoint qualification.

Metadata cases use the exact F1 dimensions. Pipeline cases use tiny CPU modules,
in-memory publications and a fake step; native mathematics/restoration remains
covered by its existing owners and must still be qualified on genuine inputs.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import types
import numpy as np
import pytest
from gx1.audit import native_future_state_oof_campaign_runtime_v1 as runtime

FIT_ROWS = 70579
SCORE_ROWS = 70881
BATCHES = 736


def ref(name):
    return {'path': '/synthetic/OOF_RUNTIME/' + name, 'sha256': hashlib.sha256(name.encode()).hexdigest()}


def metadata_plan(kind, *, start=None, end=None, order=None, restore=None):
    bounds = {'initial': (0, 0), 'warm': (0, 3), 'cold': (2, 3),
              'c1': (0, BATCHES), 'c2': (BATCHES, 2*BATCHES),
              'o1': (0, BATCHES), 'o2': (BATCHES, 2*BATCHES)}
    a, b = bounds[kind]
    if start is not None: a = start
    if end is not None: b = end
    if order is None:
        if kind in ('warm', 'cold'): order = [0, BATCHES-1, 0]
        elif kind in ('o1', 'o2'):
            permutation = np.random.Generator(np.random.PCG64(20261130)).permutation(BATCHES).tolist()
            order = permutation + permutation
        else: order = list(range(BATCHES)) * 2
    p = {'kind': kind, 'starting_cursor': a, 'ending_cursor': b, 'batch_order': order,
         'fold_metadata': {'manifest_value': {'fit': {'rows': FIT_ROWS}, 'score': {'rows': SCORE_ROWS}}},
         'inputs': {}}
    if restore if restore is not None else a > 0:
        p['inputs']['restore_checkpoint'] = ref('RESTORE.pt')
    return p


@pytest.mark.parametrize('kind,updates,forwards,train_rows,score_rows,checkpoints,archives', [
    ('initial', 0, 276, 70579, 0, 1, 1),
    ('warm', 3, 3, 211, 0, 3, 0),
    ('cold', 1, 1, 96, 0, 1, 0),
    ('c1', 736, 736, 70579, 0, 4, 0),
    ('c2', 736, 1289, 141158, 70881, 5, 2),
    ('o1', 736, 736, 70579, 0, 4, 0),
    ('o2', 736, 1289, 141158, 70881, 5, 2),
])
def test_exact_f1_operation_limits(kind, updates, forwards, train_rows, score_rows, checkpoints, archives):
    p = metadata_plan(kind); n = runtime.limits(p)
    assert n['optimizer_steps'] == n['backward_calls'] == n['observer_records'] == updates
    assert n['model_forwards'] == n['backbone_forwards'] == n['readout_forwards'] == forwards
    assert n['feature_packet_gathers'] == forwards
    assert n['TRAIN_forward_rows'] == train_rows and n['OOF_forward_rows'] == score_rows
    assert n['TRAIN_context_rows'] == FIT_ROWS
    assert n['OOF_context_rows'] == (SCORE_ROWS if kind in ('c2', 'o2') else 0)
    assert n['target_archive_loads'] == (2 if kind in ('c2', 'o2') else 1)
    assert n['truth_fields_decoded'] == (28 if kind in ('c2', 'o2') else 14)
    assert n['checkpoint_loads'] == n['model_restores'] == int(p['starting_cursor'] > 0)
    assert all(n[k] == checkpoints for k in ('checkpoint_writes', 'checkpoint_prepublication_loads', 'checkpoint_readbacks', 'checkpoint_receipt_writes'))
    assert n['logit_archive_writes'] == n['logit_archive_readbacks'] == archives
    assert all(n[k] == 0 for k in ('normalization_fits', 'prior_fits', 'calibration_fits', 'TEST_rows', 'GC_rows', 'M1_rows'))


def test_private_p_is_consumed_unchanged_and_contains_real_tail_in_both_passes():
    p = metadata_plan('o1'); order = p['batch_order']; before = list(order)
    assert len(order) == 1472 and sorted(order[:736]) == list(range(736)) and order[:736] == order[736:]
    n = runtime.limits(p)
    assert p['batch_order'] is order and order == before
    assert min(96, FIT_ROWS - order[order.index(735)] * 96) == 19
    assert n['TRAIN_forward_rows'] == FIT_ROWS


@pytest.mark.parametrize('kind,start,end,rows,names', [
    ('c1', 256, 736, 46003, ['UPDATE000512.pt', 'PASS1_COMPLETE.pt']),
    ('o1', 512, 736, None, ['PASS1_COMPLETE.pt']),
    ('c2', 1460, 1472, 71654, ['PRE_SCORE.pt', 'PASS2_COMPLETE.pt']),
])
def test_partial_resume_counts_only_remaining_batches(kind, start, end, rows, names):
    p = metadata_plan(kind, start=start, end=end)
    expected = sum(min(96, FIT_ROWS - p['batch_order'][i] * 96) for i in range(start, end))
    if kind == 'c2': expected += FIT_ROWS
    n = runtime.limits(p)
    assert n['optimizer_steps'] == end - start and n['TRAIN_forward_rows'] == expected
    if rows is not None: assert expected == rows
    assert runtime.checkpoint_names(p) == names
    assert 'INITIAL.pt' not in runtime.archive_names(p)


@pytest.mark.parametrize('kind', ['c2', 'o2'])
def test_zero_update_postscore_resume_keeps_both_complete_readouts(kind):
    p = metadata_plan(kind, start=1472, end=1472)
    n = runtime.limits(p)
    assert n['optimizer_steps'] == n['backward_calls'] == n['observer_records'] == 0
    assert n['model_forwards'] == n['scoring_forwards'] == 276 + 277
    assert n['TRAIN_forward_rows'] == FIT_ROWS and n['OOF_forward_rows'] == SCORE_ROWS
    assert runtime.archive_names(p) == ['PRE_SCORE.pt', 'PASS2_COMPLETE.pt', 'POSTFIT_LOGITS.npz', 'OOF_LOGITS.npz']


def test_binary_output_inventory_has_no_unplanned_weights_or_logits():
    assert runtime.archive_names(metadata_plan('initial')) == ['FACTORY_INITIAL.pt', 'INITIAL_LOGITS.npz']
    assert runtime.archive_names(metadata_plan('warm')) == ['INITIAL.pt', 'CURSOR002.pt', 'CURSOR003.pt']
    assert runtime.archive_names(metadata_plan('cold')) == ['REPLAYED_CURSOR003.pt']
    assert runtime.archive_names(metadata_plan('c1')) == ['INITIAL.pt', 'UPDATE000256.pt', 'UPDATE000512.pt', 'PASS1_COMPLETE.pt']
    assert runtime.operation_limits is runtime.limits


def test_data_operation_budget_and_projection_inventory(monkeypatch):
    from gx1.audit import native_future_state_oof_prefix_data_v1 as data
    names = [f'F{i}_{role}.npz' for i in range(1, 5) for role in ('FIT', 'SCORE')]
    monkeypatch.setattr(data, 'artifact_names', lambda: names + ['META.json', 'RULES.txt'])
    assert runtime.archive_names({'kind': 'data'}) == names
    n = runtime.limits({'kind': 'data'})
    assert all(n[k] == v for k, v in runtime.DATA_COUNTS.items())
    assert all(n[k] == 0 for k in runtime.EXTRA_COUNTS)


@pytest.fixture
def pipeline(monkeypatch):
    import torch
    from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as old
    from gx1.audit import native_future_state_oof_prefix_data_v1 as data
    from gx1.audit import native_future_state_oof_prefix_mechanics_v1 as mechanics
    from gx1.audit import native_future_state_step_observer_v1 as observer
    from gx1.contracts import market_state_ta_integrated_model_v1 as factory
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    core, train, owner = old.core, old.train, old.o
    registry = {}; rng = {'token': 0}; options = {'mutate_checkpoint': False, 'corrupt_restore': False}; created = []
    phase_events = []; forward_rows = []

    def plain(value):
        if isinstance(value, torch.Tensor): return {'dtype': str(value.dtype), 'shape': list(value.shape), 'values': value.detach().cpu().tolist()}
        if isinstance(value, np.ndarray): return {'dtype': str(value.dtype), 'shape': list(value.shape), 'values': value.tolist()}
        if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)): return [plain(v) for v in value]
        return value

    def sha(value):
        return hashlib.sha256(json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()

    def publish(root, name, value):
        path = str(Path(root) / name); assert path not in registry
        stored = copy.deepcopy(value); binding = {'path': path, 'sha256': hashlib.sha256(value).hexdigest() if type(value) is bytes else sha(value)}
        registry[path] = stored; return binding

    def read(binding): return copy.deepcopy(registry[binding['path']])

    class Provider:
        def gather(self, source_rows, *, max_rows):
            assert len(source_rows) == max_rows
            return {'x': torch.zeros((max_rows, 1), dtype=torch.float32)}

    provider = Provider(); source = np.arange(FIT_ROWS, dtype=np.int64) + 100
    issues = 1609459200000000000 + np.arange(FIT_ROWS, dtype=np.int64) * 300_000_000_000
    context = {'rows': FIT_ROWS, 'population_role': 'FIT', 'source_rows': source, 'fold_upper_ns': 1640995200000000000,
        'truth': {'issue_ns': issues, 'target_start_ns': np.broadcast_to(issues[:, None], (FIT_ROWS, 5)),
                  'side_up': np.zeros((FIT_ROWS, 5), np.bool_), 'activity': np.ones((FIT_ROWS, 5), np.bool_)},
        'provider': provider, 'normalization': {}, 'input_binding': {}, 'prior': {}, 'target_contract': {}, 'manifest': ref('F1_MANIFEST.json')}
    canonical = {'contract_sha256': 'a' * 64, 'batches_per_pass': BATCHES, 'batch_source_rows_sha256': [], 'batch_issue_ns_sha256': []}
    for left in range(0, FIT_ROWS, 96):
        canonical['batch_source_rows_sha256'].append(train.array_sha(source[left:left+96]))
        canonical['batch_issue_ns_sha256'].append(train.array_sha(issues[left:left+96]))

    class Body(torch.nn.Module):
        def __init__(self): super().__init__(); self.weight = torch.nn.Parameter(torch.zeros(1))
        def forward(self, x): return x + self.weight
    class Readout(Body):
        def forward(self, x):
            z = (x + self.weight).expand(-1, 5)
            return {'side_logits': z, 'activity_logits': z}
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.backbone = Body(); self.readout = Readout(); self.research_objective = {'contract_sha256': 'm' * 64}
        def forward(self, **features):
            forward_rows.append(int(features['x'].shape[0]))
            return self.readout(self.backbone(features['x']))
    class Optimizer:
        def __init__(self, parameters, **kw): self.state = {}; self.updates = 0
        def state_dict(self): return {'updates': self.updates}
    def outside(model): return {'named_modes': {n: m.training for n, m in model.named_modules()}, 'grad_none': all(p.grad is None for p in model.parameters())}
    def build(**kw):
        assert kw['training_objective'] == 'M5_side_mean' and kw['train_prior'] is context['prior']
        model = Model(); created.append(model); return model
    def seed(_): rng['token'] = 0
    def checkpoint(root, name, cp, counts, binding):
        cp = copy.deepcopy(cp); cr = publish(root, name, cp)
        for key in ('checkpoint_writes', 'checkpoint_prepublication_loads', 'checkpoint_readbacks', 'checkpoint_receipt_writes'): counts[key] += 1
        receipt = {'checkpoint': cr, 'original_plan': cp['producer']['original_plan'], 'proof': train.checkpoint_proof(cp)}
        rr = publish(root, Path(name).with_suffix('.json').name, receipt)
        if options['mutate_checkpoint']: rng['token'] += 1
        return rr
    real_load = np.load
    def load(file, *args, **kwargs):
        assert str(file) in registry and type(registry[str(file)]) is bytes
        return real_load(io.BytesIO(registry[str(file)]), *args, **kwargs)
    def packet(ctx, take): return {'features': provider.gather(ctx['source_rows'][take], max_rows=len(take)), 'truth': {}}
    def step(model, optimizer, packet, plan, counts, index, **kw):
        assert kw['fold_upper_ns'] == context['fold_upper_ns']
        with torch.no_grad(): model(**packet['features']); model.readout.weight.add_(1)
        optimizer.updates += 1; rng['token'] += 1
        counts['optimizer_steps'] += 1; counts['backward_calls'] += 1
        return {'logical_step': index+1, 'backbone_data_gradient_l2': int(index != 0), 'loss': .5}
    real_release = train.release_phase_allocator_cache
    def release_cache(model, optimizer, *, label):
        # Exercise the real owner's CPU no-op branch, with call-order/state spies.
        assert next(model.parameters()).device.type == 'cpu'
        before = (sha(model.state_dict()), sha(optimizer.state_dict()), sha(dict(rng)))
        report = real_release(model, optimizer, label=label)
        after = (sha(model.state_dict()), sha(optimizer.state_dict()), sha(dict(rng)))
        assert before == after
        phase_events.append({'event': 'allocator', 'label': label, 'model_id': id(model),
                             'optimizer_id': id(optimizer), 'forwards': len(forward_rows), 'report': copy.deepcopy(report)})
        return report
    def forbidden_cuda_cache_or_peak_reset(*args, **kwargs):
        raise AssertionError('RUNTIME_MUST_USE_EXISTING_ALLOCATOR_OWNER_WITHOUT_RESET')
    def score(model, ctx, *, initial, batch_rows):
        phase_events.append({'event': 'score_begin', 'rows': ctx['rows'], 'forwards': len(forward_rows)})
        before = model.training; model.eval(); outputs = {k: np.empty((ctx['rows'], 5), np.float32) for k in ('side_logits', 'activity_logits')}
        with torch.no_grad():
            for left in range(0, ctx['rows'], batch_rows):
                right = min(left+batch_rows, ctx['rows']); current = packet(ctx, np.arange(left, right, dtype=np.int64)); out = model(**current['features'])
                for key in outputs: outputs[key][left:right] = out[key].numpy()
        model.train(before)
        phase_events.append({'event': 'score_end', 'rows': ctx['rows'], 'forwards': len(forward_rows)})
        return {'rows': ctx['rows'], 'synthetic_only': True}, outputs
    def restore(model, optimizer, cp, **kw):
        assert train.checkpoint_proof(cp) == kw['expected_state_proof'] and cp['producer']['original_plan'] == kw['original_plan_ref']
        assert cp['position']['logical_cursor'] == kw['expected_cursor'] and cp['trajectory'] == kw['trajectory']
        model.load_state_dict(cp['model_state']); optimizer.updates = cp['optimizer_state']['updates']; rng.update(cp['rng_state'])
        if options['corrupt_restore']: rng['token'] += 1

    monkeypatch.setattr(core, 'state_sha', sha); monkeypatch.setattr(core, 'training_rng', lambda: dict(rng)); monkeypatch.setattr(core, 'future_cuda_seed_and_runtime', seed)
    monkeypatch.setattr(core, 'future_cuda_step', step); monkeypatch.setattr(factory, 'build_native_future_state_model', build)
    monkeypatch.setattr(torch.optim, 'AdamW', Optimizer); monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda: 0); monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(torch, 'load', lambda path, **kw: copy.deepcopy(registry[str(path)]))
    monkeypatch.setattr(train, 'release_phase_allocator_cache', release_cache)
    for name in ('empty_cache', 'reset_peak_memory_stats', 'reset_max_memory_allocated', 'reset_max_memory_cached'):
        if hasattr(torch.cuda, name): monkeypatch.setattr(torch.cuda, name, forbidden_cuda_cache_or_peak_reset)
    monkeypatch.setattr(data, 'load_context', lambda manifest, *, population, **kw: context)
    monkeypatch.setattr(data, 'packet', packet); monkeypatch.setattr(mechanics, 'make_schedule', lambda ctx: canonical); monkeypatch.setattr(mechanics, 'score', score)
    monkeypatch.setattr(observer, 'NativeFutureStateStepObserver', lambda **kw: types.SimpleNamespace(_pending=None))
    monkeypatch.setattr(owner, 'development_publish', publish); monkeypatch.setattr(owner, 'development_checkpoint', checkpoint); monkeypatch.setattr(owner, 'read', read)
    monkeypatch.setattr(old.engine.qualified, 'outside_state', outside); monkeypatch.setattr(train, 'strict_restore', restore); monkeypatch.setattr(np, 'load', load)
    monkeypatch.setattr(objective, '_native_future_state_truth', lambda truth, **kw: {'side': np.ones((kw['rows'], 5), np.bool_), 'activity': np.ones((kw['rows'], 5), np.bool_)})

    def plan(kind):
        p = metadata_plan(kind); p.update(fold_manifest=context['manifest'], canonical_schedule=canonical,
            recipe={'optimizer': {}, 'gradient_clip_norm': 1}, architecture={}, model_contract={'contract_sha256': 'm' * 64},
            execution={'cuda_peak_reserved_bytes_max': 12*1024**3})
        schedule = {'logical_batches': 3, 'batches_per_pass': 2, 'update_flags': [True]*3}
        p['trajectory'] = {'contract_sha256': 't'*64, 'schedule': schedule}
        p['initial_score'] = ref('FACTORY_SCORE.json'); p['initial_reference'] = ref('FACTORY_REFERENCE.json')
        fresh = Model()
        registry[p['initial_reference']['path']] = {'fit_manifest': context['manifest'], 'model_contract_sha256': 'm'*64,
            'model_state_sha256': sha(fresh.state_dict()), 'rng_sha256': sha({'token': 0}), 'outside': outside(fresh)}
        p['limits'] = runtime.limits(p); return p
    return types.SimpleNamespace(plan=plan, registry=registry, options=options, context=context, created=created,
        phase_events=phase_events, forward_rows=forward_rows,
        run=lambda p, name: runtime.run_nn(p, ref(name+'_PLAN.json'), Path('/synthetic/OOF_RUNTIME')/name, {}, dict.fromkeys(p['limits'], 0)))


def test_fake_initial_pipeline_counts_entire_prefix_without_cuda_or_optimizer(pipeline):
    p = pipeline.plan('initial'); report = pipeline.run(p, 'INITIAL')
    assert report['counts'] == p['limits'] and report['counts']['model_forwards'] == 276
    assert report['counts']['TRAIN_forward_rows'] == FIT_ROWS and report['counts']['optimizer_steps'] == 0
    body = pipeline.registry[report['initial_reference']['path']]
    assert body['whole_prefix_rows'] == FIT_ROWS and body['actual_full_prefix_NN_forwards'] == 276
    assert len(report['state_proofs']) == 1 and report['qualification_only'] is True
    assert str(next(pipeline.created[0].parameters()).device) == 'cpu'
    assert len(pipeline.created) == 1 and len(pipeline.forward_rows) == 276
    assert sum(pipeline.forward_rows) == FIT_ROWS
    events = pipeline.phase_events
    assert [event['event'] for event in events] == ['allocator', 'score_begin', 'score_end', 'allocator']
    first, last = events[0], events[-1]
    assert first['label'] == 'OOF_INITIAL_BEFORE_SCORE' and last['label'] == 'OOF_INITIAL_AFTER_SCORE'
    assert first['forwards'] == 0 and last['forwards'] == 276
    assert first['model_id'] == last['model_id'] == id(pipeline.created[0])
    assert first['optimizer_id'] == last['optimizer_id']
    score = pipeline.registry[report['initial_score']['path']]
    assert score['allocator_boundaries'] == [first['report'], last['report']]
    assert score['allocator_boundaries'] == [
        {'label': 'OOF_INITIAL_BEFORE_SCORE', 'applied': False, 'reason': 'MODEL_NOT_CUDA'},
        {'label': 'OOF_INITIAL_AFTER_SCORE', 'applied': False, 'reason': 'MODEL_NOT_CUDA'},
    ]



def test_fake_warm_then_cold_replays_same_full10_step_and_actual_tail(pipeline):
    warm = pipeline.plan('warm'); warm_report = pipeline.run(warm, 'WARM')
    cold = pipeline.plan('cold'); cold['original_plan'] = ref('WARM_PLAN.json')
    cold['inputs']['restore_receipt'] = warm_report['checkpoint_receipts']['CURSOR002.pt']
    cold['inputs']['restore_checkpoint'] = pipeline.registry[cold['inputs']['restore_receipt']['path']]['checkpoint']
    cold['inputs']['reference_receipt'] = warm_report['checkpoint_receipts']['CURSOR003.pt']
    cold['limits'] = runtime.limits(cold)
    report = pipeline.run(cold, 'COLD')
    assert warm_report['counts'] == warm['limits'] and warm_report['counts']['TRAIN_forward_rows'] == 211
    assert report['counts'] == cold['limits'] and report['counts']['TRAIN_forward_rows'] == 96
    original = pipeline.registry[warm_report['last_checkpoint']['path']]['proof']
    replay = pipeline.registry[report['last_checkpoint']['path']]['proof']
    assert original == replay and report['original_plan'] == cold['original_plan']
    # No per-step, checkpoint or restore cache release: these runs do no scoring.
    assert pipeline.phase_events == [] and pipeline.forward_rows == [96, 19, 96, 96]


def test_fake_checkpoint_rng_mutation_fails_instead_of_cleanup(pipeline):
    p = pipeline.plan('warm'); pipeline.options['mutate_checkpoint'] = True
    with pytest.raises(ValueError, match='CHECKPOINT_FULL10_OUTSIDE_IO'): pipeline.run(p, 'BAD_CHECKPOINT')


def test_fake_fresh_factory_mismatch_fails_before_restoring_weights(pipeline):
    p = pipeline.plan('warm'); pipeline.registry[p['initial_reference']['path']]['rng_sha256'] = '0'*64
    with pytest.raises(ValueError, match='OWN_FOLD_INITIAL_NOT_CHECKPOINT_INITIALIZER'): pipeline.run(p, 'BAD_INITIAL')


def test_fake_cold_restore_corruption_is_detected_before_next_forward(pipeline):
    warm = pipeline.plan('warm'); reference = pipeline.run(warm, 'WARM_REFERENCE')
    cold = pipeline.plan('cold'); cold['original_plan'] = ref('WARM_REFERENCE_PLAN.json')
    cold['inputs']['restore_receipt'] = reference['checkpoint_receipts']['CURSOR002.pt']
    cold['inputs']['restore_checkpoint'] = pipeline.registry[cold['inputs']['restore_receipt']['path']]['checkpoint']
    cold['inputs']['reference_receipt'] = reference['checkpoint_receipts']['CURSOR003.pt']
    cold['limits'] = runtime.limits(cold); pipeline.options['corrupt_restore'] = True
    with pytest.raises(ValueError, match='RESTORED_FULL10_EXACT'): pipeline.run(cold, 'BAD_COLD')


@pytest.mark.parametrize('kind,updates,forwards,train_rows,score_rows,checkpoints',[
    ('initial',0,553,141460,0,1),
    ('warm',3,3,244,0,3),
    ('cold',1,1,96,0,1),
    ('c1',1474,1474,141460,0,7),
    ('o1',1474,1474,141460,0,7),
    ('c2',1474,2304,282920,70684,8),
    ('o2',1474,2304,282920,70684,8)])
def test_exact_f2_operation_limits_and_true_tail(kind,updates,forwards,train_rows,score_rows,checkpoints):
    n=141460;batches=1474
    a,b={'initial':(0,0),'warm':(0,3),'cold':(2,3),
         'c1':(0,batches),'o1':(0,batches),'c2':(batches,2*batches),'o2':(batches,2*batches)}[kind]
    order=[0,batches-1,0]if kind in('warm','cold')else list(range(batches))*2
    if kind in('o1','o2'):order=np.random.Generator(np.random.PCG64(20261130)).permutation(batches).tolist()*2
    p={'kind':kind,'starting_cursor':a,'ending_cursor':b,'batch_order':order,'inputs':{},
       'fold_metadata':{'manifest_value':{'fit':{'rows':n},'score':{'rows':70684}}}}
    if a:p['inputs']['restore_checkpoint']=ref('F2_RESTORE.pt')
    limits=runtime.limits(p)
    assert n-(batches-1)*96==52
    assert limits['optimizer_steps']==updates and limits['model_forwards']==forwards
    assert limits['TRAIN_forward_rows']==train_rows and limits['OOF_forward_rows']==score_rows
    assert all(limits[k]==checkpoints for k in('checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'))
    assert limits['checkpoint_loads']==int(a>0)
    assert all(limits[k]==0 for k in('normalization_fits','prior_fits','calibration_fits','TEST_rows','M1_rows','GC_rows'))


def test_fake_f2_warm_cold_replays_true_52_row_tail(monkeypatch,request):
    import sys
    module=sys.modules[__name__]
    monkeypatch.setattr(module,'FIT_ROWS',141460)
    monkeypatch.setattr(module,'SCORE_ROWS',70684)
    monkeypatch.setattr(module,'BATCHES',1474)
    pipeline=request.getfixturevalue('pipeline')
    pipeline.context['manifest']=ref('F2_MANIFEST.json')
    warm=pipeline.plan('warm');reference=pipeline.run(warm,'F2_WARM')
    cold=pipeline.plan('cold');cold['original_plan']=ref('F2_WARM_PLAN.json')
    cold['inputs']['restore_receipt']=reference['checkpoint_receipts']['CURSOR002.pt']
    cold['inputs']['restore_checkpoint']=pipeline.registry[cold['inputs']['restore_receipt']['path']]['checkpoint']
    cold['inputs']['reference_receipt']=reference['checkpoint_receipts']['CURSOR003.pt']
    cold['limits']=runtime.limits(cold)
    replay=pipeline.run(cold,'F2_COLD')
    assert reference['counts']==warm['limits']and reference['counts']['TRAIN_forward_rows']==244
    assert replay['counts']==cold['limits']and replay['counts']['TRAIN_forward_rows']==96
    assert pipeline.registry[reference['last_checkpoint']['path']]['proof']==pipeline.registry[replay['last_checkpoint']['path']]['proof']
    assert pipeline.phase_events==[]and pipeline.forward_rows==[96,52,96,96]


@pytest.mark.parametrize('kind,folds,parameters,fits,profiles',[('meta',2,35,1,0),('readout',1,0,0,4)])
def test_cpu_limits_have_exact_archives_parameters_and_zero_nn(kind,folds,parameters,fits,profiles):
    p={'kind':kind};limits=runtime.limits(p)
    assert limits['raw_OOF_archive_loads']==2*folds and limits['target_archive_loads']==folds
    assert limits['raw_logit_arrays_decoded']==4*folds and limits['raw_axis_truth_mask_arrays_decoded']==14*folds
    assert limits['truth_fields_decoded']==14*folds and limits['fitted_parameters']==parameters
    assert limits['calibration_fits']==fits and limits['profile_readout_passes']==profiles
    assert all(limits[k]==0 for k in('model_constructions','optimizer_constructions','model_forwards',
      'backbone_forwards','readout_forwards','scoring_forwards','optimizer_steps','backward_calls',
      'checkpoint_loads','model_restores','feature_cache_payload_loads','feature_packet_gathers',
      'TRAIN_forward_rows','OOF_forward_rows','normalization_fits','prior_fits','TEST_rows','M1_rows','GC_rows'))
    assert runtime.archive_names(p)==[]


@pytest.mark.parametrize('fault',[None,'axis','dtype','inventory'])
def test_cpu_population_reads_only_exact_raw_and_projected_truth(tmp_path,monkeypatch,fault):
    from gx1.audit import native_future_state_oof_prefix_data_v1 as data
    from gx1.models import native_chronological_oof_profile_v1 as profile
    n=3;issue=np.arange(n,dtype=np.int64)*300_000_000_000+1704067200000000000
    truth={'issue_ns':issue,'target_start_ns':np.broadcast_to(issue[:,None],(n,5)).copy(),
      'side_up':np.zeros((n,5),np.bool_),'activity':np.ones((n,5),np.bool_)}
    source=np.arange(n,dtype=np.int64);masks={'side':np.ones((n,5),np.bool_),'activity':np.ones((n,5),np.bool_)}
    arrays={'side_logits':np.zeros((n,5),np.float32),'activity_logits':np.ones((n,5),np.float32),
      'issue_ns':issue,'source_rows':source,'target_start_ns':truth['target_start_ns'],
      'side_up':truth['side_up'],'activity':truth['activity'],'side_mask':masks['side'],'activity_mask':masks['activity']}
    def physical(path):return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    inputs={'F3_O_fold_manifest':ref('F3_MANIFEST.json')};pair={'fold_id':'F3'}
    for branch,role in(('C','control'),('O','candidate')):
        values={k:v.copy()for k,v in arrays.items()}
        if branch=='C':
            if fault=='axis':values['source_rows'][0]=99
            if fault=='dtype':values['side_logits']=values['side_logits'].astype(np.float64)
            if fault=='inventory':values['future_input']=np.zeros(1)
        path=tmp_path/(branch+'.npz');np.savez(path,**values);binding=physical(path)
        inputs['F3_'+branch+'_raw_archive']=binding;pair[role]={'raw_archive':binding}
    metadata={'manifest_value':{'fold_id':'F3','score':{'upper_ns':1735689600000000000},'target_contract':{}},
      'qualified_plan':{},'fold':{},'certificates':{'score':{}}}
    def forbidden(*a,**kw):raise AssertionError('CPU_ROUTE_LOADED_FEATURES')
    monkeypatch.setattr(data,'load_context',forbidden)
    monkeypatch.setattr(data,'metadata',lambda binding:metadata)
    owner=types.SimpleNamespace(ref=lambda path:physical(Path(path)))
    train=types.SimpleNamespace(all_tf_provider_hlc_truth_fields=lambda target:tuple(range(14)))
    objective=types.SimpleNamespace(_native_future_state_truth=lambda *a,**kw:masks)
    monkeypatch.setattr(data,'_owners',lambda:(owner,train,objective,None))
    monkeypatch.setattr(data,'_helper',lambda *a:None)
    monkeypatch.setattr(data,'_read_projection',lambda *a:(truth,source))
    monkeypatch.setattr(profile,'_population',lambda population,pair:population)
    p={'kind':'readout','inputs':inputs};p['limits']=runtime.limits(p);counts=dict.fromkeys(p['limits'],0)
    if fault:
        with pytest.raises(ValueError,match='CPU_'):runtime._cpu_population(p,pair,counts)
    else:
        population,_=runtime._cpu_population(p,pair,counts)
        assert population['truth']['side_up']is truth['side_up']
        assert counts['target_archive_loads']==1 and counts['raw_OOF_archive_loads']==2
        assert counts['feature_cache_payload_loads']==counts['model_forwards']==0


@pytest.fixture
def cpu_pipeline(monkeypatch):
    from gx1.audit import native_future_state_oof_campaign_v1 as campaign
    from gx1.models import native_chronological_oof_profile_v1 as profile
    from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as metrics
    registry={};events=[];options={'F32':False}
    manifest={'fit_rows':141565,'pairs':[{'fold_id':'F1'},{'fold_id':'F2'}]}
    model={'model_sha256':'f'*64,'fit':{'status':'CONVERGED_OOF_META_TRAIN_ONLY'}}
    modelref=ref('CALIBRATION_MODEL.json');manifestref=ref('OOF_TRAINING_MANIFEST.json');sealref=ref('META_SEAL.json')
    registry[manifestref['path']]=manifest;registry[modelref['path']]=model
    registry[sealref['path']]={'calibration_model':modelref,'calibration_model_sha256':model['model_sha256']}
    def read(binding):return copy.deepcopy(registry[binding['path']])
    def publish(root,name,value):
        path=str(Path(root)/name);assert path not in registry;registry[path]=copy.deepcopy(value)
        return {'path':path,'sha256':hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()}
    def population(plan,pair,counts):
        counts['target_archive_loads']+=1;counts['truth_fields_decoded']+=14
        counts['raw_OOF_archive_loads']+=2;counts['raw_logit_arrays_decoded']+=4;counts['raw_axis_truth_mask_arrays_decoded']+=14
        z=np.zeros((3,5),np.float32);issue=np.arange(3,dtype=np.int64)
        pop={'candidate_logits':{'side_logits':z,'activity_logits':z.copy()},
          'control_logits':{'side_logits':z.copy(),'activity_logits':z.copy()},
          'truth':{'side_up':np.zeros((3,5),np.bool_),'activity':np.ones((3,5),np.bool_)},
          'masks':{'side':np.ones((3,5),np.bool_),'activity':np.ones((3,5),np.bool_)},
          'issue_ns':issue,'target_start_ns':np.zeros((3,5),np.int64)}
        extra={'metadata':{'manifest_value':{'score':{'upper_ns':1735689600000000000},
          'normalization':ref('NORM.json'),'prior':ref('PRIOR.json')},'prior':{}},
          'truth':{'validity_ns':np.ones((3,5),np.int64)}}
        return pop,extra
    def fit(**kw):events.append('fit');assert set(kw['populations'])=={'F1','F2'};return copy.deepcopy(model)
    def apply(model,**kw):
        events.append('apply')
        dtype=np.float32 if options['F32']else np.float64
        return {k:v.astype(dtype)for k,v in kw['candidate_logits'].items()}
    def review(**kw):
        assert all(v.dtype==np.float64 for v in kw['logits'].values())
        assert kw['fold_upper_ns']==1735689600000000000
        events.append('metrics');return {'score_precision':'F64','rows':3}
    monkeypatch.setattr(campaign.o,'read',read);monkeypatch.setattr(campaign.o,'development_publish',publish)
    monkeypatch.setattr(campaign,'canonical_meta_training_manifest',lambda:manifest)
    monkeypatch.setattr(profile,'fit_model',fit);monkeypatch.setattr(profile,'_parameters',lambda model:(np.zeros(5),np.zeros((5,5)),np.zeros(5)))
    monkeypatch.setattr(profile,'_context',lambda *a:True);monkeypatch.setattr(profile,'apply_calibration',apply);monkeypatch.setattr(profile,'apply_pool',apply)
    monkeypatch.setattr(runtime,'_cpu_population',population);monkeypatch.setattr(metrics,'review_frozen_profile',review)
    def plan(kind):
        p={'kind':kind,'fold_id':None if kind=='meta'else'F3','source_design':ref('DESIGN.json'),
          'source_qualification':ref('Q004.json'),'training_manifest':manifestref,'meta_model_contract':profile.model_contract(),
          'inputs':{'meta_model':modelref},'meta_seal':sealref,'prediction_pair':{'fold_id':'F3'},
          'prediction_context':{'synthetic':True},'fold_manifest':ref('F3_MANIFEST.json')}
        p['limits']=runtime.limits(p);return p
    return types.SimpleNamespace(plan=plan,registry=registry,events=events,options=options)


def test_meta_runtime_fits_once35_without_nn_or_checkpoints(cpu_pipeline):
    p=cpu_pipeline.plan('meta');counts=dict.fromkeys(p['limits'],0)
    out=runtime.run_meta(p,ref('META_PLAN.json'),Path('/synthetic/META'),counts)
    assert out['counts']==p['limits']and cpu_pipeline.events==['fit']
    seal=cpu_pipeline.registry[out['meta_seal']['path']]
    assert seal['parameter_count']==35 and seal['fit_fold_ids']==['F1','F2']and seal['later_fold_ids']==['F3','F4']
    assert seal['calibration_model']==out['calibration_model']and seal['refit_allowed']is False


def test_readout_runtime_keeps_four_f64_profiles_and_never_refits(cpu_pipeline):
    p=cpu_pipeline.plan('readout');counts=dict.fromkeys(p['limits'],0)
    out=runtime.run_readout(p,ref('READOUT_PLAN.json'),Path('/synthetic/READOUT'),counts)
    assert out['counts']==p['limits']and cpu_pipeline.events.count('metrics')==4
    assert 'fit'not in cpu_pipeline.events
    report=cpu_pipeline.registry[out['profile_report']['path']]
    assert set(report['profiles'])=={'raw_C','raw_O','calibrated_O','pooled'}
    assert report['calibration_fits']==report['NN_forwards']==0


def test_readout_rejects_f32_calibration_recast(cpu_pipeline):
    p=cpu_pipeline.plan('readout');cpu_pipeline.options['F32']=True
    with pytest.raises(ValueError,match='READOUT_PRESERVE_F64'):
        runtime.run_readout(p,ref('BAD_PLAN.json'),Path('/synthetic/BAD'),dict.fromkeys(p['limits'],0))
