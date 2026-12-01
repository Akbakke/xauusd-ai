"""Genuine frozen two-NN prediction adapter and bounded qualification helper.

No CLI, training or admission authority. The caller authenticates the immutable
plan. Existing factory, strict restore, feature packets and pool remain owners.
"""
from contextlib import ExitStack
import hashlib
import time
import numpy as np

KEYS = ('side_logits', 'activity_logits')


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('FROZEN_POOL_RUNTIME_' + reason)


def compare_outputs(actual, expected, *, require_bitexact):
    """Compare finite same-dtype logits without rounding or an invented tolerance."""
    _need(type(require_bitexact) is bool and type(actual) is type(expected) is dict
          and set(actual) == set(expected) == set(KEYS), 'OUTPUT_KEYS')
    result = {}
    for key in KEYS:
        a, b = actual[key], expected[key]
        _need(isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
              and a.dtype == b.dtype and a.dtype in (np.dtype('float32'), np.dtype('float64'))
              and a.ndim == b.ndim == 2 and a.shape == b.shape and a.shape[1] == 5
              and a.shape[0] > 0 and np.isfinite(a).all() and np.isfinite(b).all(), 'OUTPUT_ARRAY')
        uint = np.uint32 if a.dtype.itemsize == 4 else np.uint64
        sign = np.array(1 << (8 * a.dtype.itemsize - 1), dtype=uint)
        av = np.ascontiguousarray(a).view(uint); bv = np.ascontiguousarray(b).view(uint)
        ao = np.where(av & sign, ~av, av | sign).astype(np.uint64)
        bo = np.where(bv & sign, ~bv, bv | sign).astype(np.uint64)
        exact = a.tobytes() == b.tobytes()
        result[key] = {'dtype': a.dtype.str, 'shape': list(a.shape), 'bitexact': exact,
            'max_abs_error': float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
            'max_ulp_distance': int(np.max(np.maximum(ao, bo) - np.minimum(ao, bo))),
            'decision_mismatches': int(np.count_nonzero((a >= 0) != (b >= 0)))}
        _need(not require_bitexact or exact, 'ORIGINAL_SHAPE_BITEXACT_' + key)
    return result


def _digest(outputs):
    return {k: hashlib.sha256(np.ascontiguousarray(outputs[k]).tobytes()).hexdigest() for k in KEYS}


class FrozenPair:
    """Two restored models; each forward preserves its RNG and precise modes."""
    def __init__(self, sessions, profile, *, core, pool):
        _need(set(sessions) == {'control', 'candidate'}, 'PAIR_ROLES')
        self.sessions = sessions; self.profile = profile; self.core = core; self.pool = pool

    def predict(self, features, *, equal_tf=False):
        import torch
        _need(type(equal_tf) is bool, 'TYPED_EQUAL_TF_PROTOCOL')
        caller_rng = self.core.training_rng(); raw = {}
        try:
            for label in ('control', 'candidate'):
                s = self.sessions[label]; model = s['model']
                modes = {n: m.training for n, m in model.named_modules()}
                self.core.restore_training_rng(s['rng']); model.eval()
                try:
                    with torch.no_grad():
                        output, _, _ = self.core.future_cuda_forward(model, features, grouped=True, equal_tf=equal_tf, capture=False)
                    raw[label] = {k: output[k].detach().cpu().numpy().copy() for k in KEYS}
                    _need(self.core.state_sha(self.core.training_rng()) == s['rng_sha'], 'FORWARD_RNG_MUTATION')
                finally:
                    for n, m in model.named_modules(): m.training = modes[n]
            pooled = self.pool.apply(self.profile, candidate_logits=raw['candidate'], control_logits=raw['control'],
                                     **self.profile['provenance'])
            return raw, pooled
        finally:
            self.core.restore_training_rng(caller_rng)


def qualify_native(plan, root, live, counts):
    """Four original-shape parity packets plus one warm/five timed genuine B1 pairs."""
    import torch
    from unittest.mock import patch
    from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as old
    from gx1.audit import native_future_state_technical_only_development_val_v1 as validation
    from gx1.audit import native_frozen_pool_reporting_v1 as reporting
    from gx1.models import native_frozen_task_probability_pool_v1 as pool
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    core, engine, owner = old.core, old.engine, old.o
    design = owner.read(plan['source_design']); profile = owner.read(plan['inputs']['profile_model'])
    references = reporting.load_references(plan, counts=counts)
    producers = {k: owner.read(v['producer_plan']) for k, v in plan['producers'].items()}
    context = owner.adapter.load_context(producers['candidate']['physical_metadata'])
    counts.update(feature_cache_payload_loads=1, target_archive_loads=1, truth_fields_decoded=14)
    val = validation.load_context(plan['inputs']['validation_manifest'], shared_provider=context['provider'])
    _need(val['provider'] is context['provider'] and val['feature_archive_decodes'] == 0
          and val['target_archive_decodes'] == 1, 'SHARED_PROVIDER')
    counts['target_archive_loads'] += 1; counts['truth_fields_decoded'] += 14
    for label, ctx, key in (('TRAIN', context, 'TRAIN_context_rows'), ('VAL', val, 'development_VAL_context_rows')):
        counts[key] = len(ctx['source_rows'])
        _need(np.array_equal(ctx['source_rows'], references[label + '_candidate']['source_rows'])
              and np.array_equal(ctx['truth']['issue_ns'], references[label + '_candidate']['issue_ns']), 'GENUINE_PACKET_AXES')
    sessions = {}; hooks = []

    def bounded():
        _need(set(counts) == set(plan['limits']) and all(type(v) is int and 0 <= v <= plan['limits'][k]
              for k, v in counts.items()), 'OPERATION_BOUND')
        _need(torch.cuda.max_memory_reserved() <= plan['execution']['cuda_peak_reserved_bytes_max'], 'VRAM_CAP')

    def counter(key):
        def hook(*_): counts[key] += 1; bounded()
        return hook

    def forbidden(*_a, **_k):
        raise RuntimeError('FROZEN_POOL_RUNTIME_NO_OPTIMIZER_BACKWARD_OR_AUTOGRAD')

    def state_boundary():
        caller = core.training_rng(); result = {}
        try:
            for label, s in sessions.items():
                core.restore_training_rng(s['rng'])
                proof = old.train.checkpoint_proof(s['make'](s['cursor']))
                outside = engine.qualified.outside_state(s['model'])
                _need(proof == s['proof'] and outside == s['outside'] and outside['grad_none'], 'FULL10_OUTSIDE_MUTATION')
                result[label] = {'full10_proof': proof, 'outside': outside, 'authentic_full10': True}
        finally: core.restore_training_rng(caller)
        return result

    try:
        with ExitStack() as stack:
            for obj, name in ((torch.Tensor, 'backward'), (torch.autograd, 'backward'), (torch.autograd, 'grad')):
                stack.enter_context(patch.object(obj, name, forbidden))
            for label in ('control', 'candidate'):
                p = producers[label]; core.future_cuda_seed_and_runtime({'recipe': p['recipe'], 'metadata': {'runtime': live}})
                model = build_native_future_state_model(input_normalization=context['normalization'], input_binding=context['input_binding'],
                    architecture=p['physical_metadata']['architecture'], device=torch.device('cuda'), train_prior=context['prior'],
                    target_contract=context['target_contract'], backbone_gradient_policy=None, training_objective='M5_side_mean')
                counts['model_constructions'] += 1
                optimizer = torch.optim.AdamW(model.parameters(), **p['recipe']['optimizer']); counts['optimizer_constructions'] += 1
                stack.enter_context(patch.object(optimizer, 'step', forbidden))
                fresh = {'plan': p, 'technical_only': True, 'initial_reference': p['initial_reference'],
                    'saved_initial_outside': owner.read(p['initial_state'])['before'], 'fresh': None, 'observer': None}
                engine.qualified.require_fresh(model, optimizer, fresh)
                _need(model.research_objective == p['model_contract'] == plan['model_contract'], 'AUTHENTIC_MODEL')
                checked = engine.require_campaign_checkpoint_envelope(plan['producers'][label]['envelope'],
                    initial_score=p['initial_score'], trajectory=p['metadata']['trajectory'])
                _need(checked['checkpoint'] == plan['producers'][label]['checkpoint'], 'EXACT_CHECKPOINT')
                checkpoint = torch.load(checked['checkpoint']['path'], map_location='cpu', weights_only=True)
                counts['checkpoint_loads'] += 1
                make = old.restore_for_scoring(model, optimizer, checkpoint, checked, p, live, batch_order=p.get('batch_order'))
                counts['model_restores'] += 1; rng = core.training_rng()
                sessions[label] = {'model': model, 'optimizer': optimizer, 'make': make, 'cursor': checked['state']['global_optimizer_updates'],
                    'rng': rng, 'rng_sha': core.state_sha(rng), 'proof': checked['envelope']['proof'],
                    'outside': engine.qualified.outside_state(model)}
                for module, key in ((model, 'neural_forwards'), (model.backbone, 'backbone_forwards'), (model.readout, 'readout_forwards')):
                    hooks.append(module.register_forward_pre_hook(counter(key)))
                del checkpoint; bounded()
            pair = FrozenPair(sessions, profile, core=core, pool=pool)
            before = state_boundary(); parity = []; first_val_raw = first_val_pool = None

            def gather(population, start, rows):
                ctx = context if population == 'TRAIN' else val
                take = np.arange(start, start + rows, dtype=np.int64)
                packet = owner.adapter.packet(ctx, take) if population == 'TRAIN' else validation.packet(ctx, take)
                counts['feature_packet_gathers'] += 1
                counts['TRAIN_forward_rows' if population == 'TRAIN' else 'development_VAL_forward_rows'] += 2 * rows
                bounded(); return packet

            for spec in design['native_packets']:
                population, start, rows = spec['population'], spec['start'], spec['rows']
                packet = gather(population, start, rows); raw, pooled = pair.predict(packet['features'], equal_tf=design['native_forward_protocols'][population]['equal_tf'])
                comparisons = {}; expected = {}
                for label in ('control', 'candidate'):
                    archive = references[population + '_' + label]
                    expected[label] = {k: archive[k][start:start + rows] for k in KEYS}
                    comparisons[label] = compare_outputs(raw[label], expected[label], require_bitexact=False)
                ref_pool = pool.apply(profile, candidate_logits=expected['candidate'], control_logits=expected['control'], **profile['provenance'])
                comparisons['pooled'] = compare_outputs(pooled, ref_pool, require_bitexact=False)
                entry = {'packet': spec, 'forward_protocol': design['native_forward_protocols'][population], 'comparisons': comparisons, 'output_sha256': _digest(pooled)}
                entry_ref = owner.development_publish(root, spec['label'] + '_PARITY.json', entry)
                _need(all(cell['bitexact'] for producer in comparisons.values() for cell in producer.values()), 'ORIGINAL_SHAPE_BITEXACT')
                parity.append({**entry, 'receipt': entry_ref})
                if spec['label'] == 'VAL_FIRST':
                    first_val_raw = {label: {k: v[:1].copy() for k, v in values.items()} for label, values in raw.items()}
                    first_val_pool = {k: v[:1].copy() for k, v in pooled.items()}
                del packet
            after_parity = state_boundary(); samples = []; b1_reference = None; shape_delta = None
            b1 = design['B1']
            for i in range(b1['warmup_pairs'] + b1['timed_pairs']):
                torch.cuda.synchronize(); started = time.perf_counter_ns()
                packet = gather(b1['population'], b1['row'], 1); gathered = time.perf_counter_ns()
                begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
                begin.record(); raw, pooled = pair.predict(packet['features'], equal_tf=design['native_forward_protocols'][b1['population']]['equal_tf']); end.record(); torch.cuda.synchronize()
                finished = time.perf_counter_ns()
                if b1_reference is None:
                    b1_reference = (raw, pooled)
                    shape_delta = {label: compare_outputs(raw[label], first_val_raw[label], require_bitexact=False) for label in raw}
                    shape_delta['pooled'] = compare_outputs(pooled, first_val_pool, require_bitexact=False)
                else:
                    for label in raw: compare_outputs(raw[label], b1_reference[0][label], require_bitexact=True)
                    compare_outputs(pooled, b1_reference[1], require_bitexact=True)
                samples.append({'warmup': i < b1['warmup_pairs'], 'packet_gather_ms': (gathered-started)/1e6,
                    'end_to_end_ms': (finished-started)/1e6, 'CUDA_stream_elapsed_ms': float(begin.elapsed_time(end)),
                    'output_sha256': _digest(pooled), 'B1_repeatability_bitexact': True})
                del packet
            after = state_boundary(); bounded()
            _need(counts == plan['limits'], 'EXACT_COMPLETE_COUNTS')
            timed = [x['end_to_end_ms'] for x in samples if not x['warmup']]
            report = {'schema_version': 'gx1_native_frozen_pool_runtime_qualification_v1', 'status': 'PASS',
                'profile_model': plan['inputs']['profile_model'], 'producers': plan['producers'], 'counts': dict(counts),
                'native_forward_protocols': design['native_forward_protocols'], 'original_shape_parity': parity, 'B1_shape_delta_against_B256': shape_delta, 'B1_samples': samples,
                'B1_end_to_end_ms': {'min': min(timed), 'median': float(np.median(timed)), 'max': max(timed)},
                'timing_scope': 'genuine CPU feature gather, two RNG/mode-preserving CUDA model forwards, GPU-to-CPU logits, F64 pool, synchronization; excludes disk/provider load, restore and full10 hashes',
                'CUDA_stream_timing_scope': 'wall elapsed on CUDA default stream around both forwards and intervening host work; not pure GPU kernel time',
                'M5_period_seconds': b1['M5_forecast_period_seconds'], 'sample_max_below_M5_period': max(timed) < 1000*b1['M5_forecast_period_seconds'],
                'CUDA_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()), 'CUDA_peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                'VRAM_bound_bytes': plan['execution']['cuda_peak_reserved_bytes_max'], 'state_boundaries': {'before': before, 'after_parity': after_parity, 'after': after},
                'full10_unchanged': before == after_parity == after, 'new_fits': 0, 'optimizer_steps': 0, 'TEST_rows': 0,
                'generalization': 'NOT_MEASURED', 'economic_edge': 'UNKNOWN', 'latency_scope': 'six fixed B1 samples on this frozen runtime; not a future latency guarantee'}
            _need(report['full10_unchanged'] and report['sample_max_below_M5_period'], 'FINAL_STATE_OR_M5_PERIOD')
            binding = owner.development_publish(root, 'NATIVE_TWO_NN_QUALIFICATION.json', report)
            return {'native_qualification': binding, 'counts': dict(counts)}
    finally:
        for hook in hooks: hook.remove()
