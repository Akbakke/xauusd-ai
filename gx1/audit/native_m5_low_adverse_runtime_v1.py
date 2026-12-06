"""One-use native M5 mean runtime; admission and market IO belong to the caller.

No work runs at import. This owner uses the existing CUDA/state/checkpoint
mechanics and accepts only explicitly supplied context and scoring callbacks.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import time

import numpy as np
import torch

from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.audit import native_ta_feature_evidence_v1 as evidence
from gx1.models import native_m5_low_adverse_mean_v1 as means

SCHEMA = 'gx1_native_m5_low_adverse_runtime_v1'
MEAN_KEY = 'm5_low_adverse_mean_atr'
VALID_KEY = 'm5_low_adverse_prediction_valid'
ROLES = ('initial', 'warm', 'cold', 'scientific')


def need(ok, reason):
    if not bool(ok): raise ValueError('M5_LOW_ADVERSE_RUNTIME_' + reason)


def _geometry(recipe, fit_rows):
    need(type(fit_rows) is int and fit_rows > 96
          and recipe['train_batch_rows'] == 96 and recipe['eval_batch_rows'] == 256
          and recipe['passes'] == 2 and recipe['checkpoint_every_optimizer_updates'] == 256,
          'EXACT_RECIPE_GEOMETRY')
    batches = math.ceil(fit_rows / 96)
    return batches, fit_rows - (batches-1)*96


def role_limits(role, *, fit_rows, score_rows, recipe):
    """Exact runtime work only; caller adds its own context/payload IO counters."""
    need(role in ROLES and type(score_rows) is int and score_rows >= 0, 'ROLE_ROWS')
    batches, tail = _geometry(recipe, fit_rows)
    values = dict.fromkeys(('NN_forwards', 'provider_packet_gathers', 'forward_rows', 'backward_calls',
        'optimizer_updates', 'optimizer_constructions', 'model_constructions', 'model_restores',
        'checkpoint_loads', 'checkpoint_writes', 'checkpoint_readbacks', 'prediction_archive_writes',
        'prediction_archive_readbacks', 'score_calls', 'loss_only_forward_calls', 'loss_only_autograd_grad_calls', 'loss_only_probe_rows',
        'contact_probe_calls', 'SCORE_rows', 'model_fits', 'normalization_fits', 'target_statistics_fits',
        'raw_feature_materializations', 'TEST_rows'), 0)
    values['model_constructions'] = 1
    if role == 'initial':
        values.update(NN_forwards=batches, forward_rows=fit_rows, model_restores=1,
            checkpoint_writes=1, checkpoint_readbacks=1, prediction_archive_writes=1,
            prediction_archive_readbacks=1, score_calls=1)
    elif role == 'warm':
        values.update(NN_forwards=3, forward_rows=192+tail, backward_calls=3, optimizer_updates=2,
            optimizer_constructions=1, checkpoint_writes=2, checkpoint_readbacks=2,
            loss_only_forward_calls=1, loss_only_autograd_grad_calls=3, loss_only_probe_rows=6, contact_probe_calls=1)
    elif role == 'cold':
        values.update(NN_forwards=1, forward_rows=tail, backward_calls=1, optimizer_updates=1,
            optimizer_constructions=1, checkpoint_loads=1, model_restores=1,
            checkpoint_writes=1, checkpoint_readbacks=1)
    else:
        need(score_rows > 0, 'SCIENTIFIC_SCORE_ROWS')
        updates = 2*batches
        values.update(NN_forwards=updates+2*math.ceil(fit_rows/256)+math.ceil(score_rows/256),
            forward_rows=4*fit_rows+score_rows, backward_calls=updates, optimizer_updates=updates,
            optimizer_constructions=1, checkpoint_writes=math.ceil(updates/256),
            checkpoint_readbacks=math.ceil(updates/256), prediction_archive_writes=3,
            prediction_archive_readbacks=3, score_calls=3, SCORE_rows=score_rows, model_fits=1)
    values['provider_packet_gathers'] = values['NN_forwards']
    return values


def _count(counts, key, value=1):
    need(key in counts and type(counts[key]) is int and type(value) is int and value >= 0, 'DECLARED_COUNTER:' + key)
    counts[key] += value


def _target(ctx, target):
    n = ctx['rows']
    need(type(n) is int and n > 0 and set(target) == set(means.targets.TARGET_KEYS), 'TARGET_KEYS')
    for key in ('issue_ns', 'source_rows'):
        value = target[key]
        need(isinstance(value, np.ndarray) and value.dtype == np.int64 and value.shape == (n,)
              and np.all(np.diff(value) > 0), 'TARGET_AXIS:' + key)
    need(target['target_atr'].dtype == np.float64 and target['target_mask'].dtype == np.bool_
          and target['target_available_ns'].dtype == np.int64
          and target['target_atr'].shape == target['target_mask'].shape == target['target_available_ns'].shape == (n, 7),
          'TARGET_SEVEN_AXES')


def _loss_variant(plan):
    metadata = plan.get('metadata', {})
    need(type(metadata) is dict, 'LOSS_VARIANT_METADATA')
    spec = metadata.get('model_contract', {})
    need(type(spec) is dict, 'LOSS_VARIANT_MODEL_CONTRACT')
    variant = spec.get('loss_variant')
    if variant is not None:
        need(variant == means.LOSS_VARIANT_NO_DIRECT_LOWER, 'LOSS_VARIANT')
    return variant


def _loss_function(variant):
    if variant is None:
        return means.masked_mse
    need(variant == means.LOSS_VARIANT_NO_DIRECT_LOWER, 'LOSS_VARIANT')
    from gx1.audit.native_m5_low_adverse_no_direct_lower_loss_v1 import masked_mse_without_direct_lower
    return masked_mse_without_direct_lower


def _loss_identity(variant):
    if variant is None:
        return {}
    need(variant == means.LOSS_VARIANT_NO_DIRECT_LOWER, 'LOSS_VARIANT')
    from gx1.audit.native_m5_low_adverse_no_direct_lower_loss_v1 import objective_contract
    spec = objective_contract()
    return {'loss_variant': variant, 'objective_identity': spec['objective_identity'],
            'objective_contract_sha256': spec['contract_sha256'],
            'directly_supervised_columns': spec['directly_supervised_columns'],
            'loss_divisor': spec['loss_divisor']}


def _matched_control_factory(model, control):
    """Hash an external projection of only the model-contract identity buffer."""
    need(type(control) is dict and set(control) == {
        'model_contract_sha256', 'factory_state', 'outside'}, 'MATCHED_CONTROL_FACTORY_FIELDS')
    canonical = control['model_contract_sha256']
    spec = model.research_objective
    current = spec.get('contract_sha256')
    need(spec.get('loss_variant') == means.LOSS_VARIANT_NO_DIRECT_LOWER
          and all(type(value) is str and len(value) == 64
                  and set(value) <= set('0123456789abcdef') for value in (canonical, current))
          and canonical != current and type(control['factory_state']) is dict
          and type(control['outside']) is dict, 'MATCHED_CONTROL_CONTRACT_IDENTITIES')
    key = 'm5_low_adverse_model_sha256'
    state, buffers = dict(model.state_dict()), dict(model.named_buffers())
    need(key in state and key in buffers and state[key].dtype == torch.uint8
          and state[key].shape == buffers[key].shape == (32,), 'MATCHED_CONTROL_IDENTITY_BUFFER')
    actual = buffers[key]
    expected_current = torch.tensor(list(bytes.fromhex(current)), dtype=torch.uint8, device=actual.device)
    need(torch.equal(actual, expected_current), 'MATCHED_CONTROL_CURRENT_IDENTITY')
    before, outside = old.cuda_state(model), old._qualification_outside(model)
    canonical_buffer = torch.tensor(list(bytes.fromhex(canonical)), dtype=torch.uint8, device=actual.device)
    projected_state = {**state, key: canonical_buffer}
    projected_buffers = {**buffers, key: canonical_buffer}
    factory_projection = {**before, 'state': core.state_sha(projected_state)}
    outside_projection = {**outside, 'buffers_sha256': core.state_sha(projected_buffers)}
    need(factory_projection == control['factory_state']
          and outside_projection == control['outside'], 'MATCHED_CONTROL_FACTORY_EXACT_PROJECTION')
    need(old.cuda_state(model) == before and old._qualification_outside(model) == outside
          and torch.equal(actual, expected_current), 'MATCHED_CONTROL_PROJECTION_NONMUTATION')
    return {'canonical_model_contract_sha256': canonical,
        'candidate_model_contract_sha256': current, 'projected_buffer_name': key,
        'external_model_contract_buffer_projection_only': True,
        'projected_factory_state': factory_projection, 'projected_outside': outside_projection,
        'actual_factory_state': before, 'actual_outside': outside,
        'all_other_parameters_buffers_RNG_modes_exact': True,
        'actual_model_state_preserved': True, 'old_weights_loaded': False}


def _setup(plan, context_loader, counts):
    began = time.monotonic()
    variant = _loss_variant(plan)
    ctx, target, stats = context_loader('fit', counts, shared_ctx=None); _target(ctx, target)
    runtime = core.future_cuda_seed_and_runtime({'recipe': plan['recipe'], 'metadata': {'runtime': plan['metadata']['runtime']}})
    model = means.build_model(input_normalization=ctx['normalization'], input_binding=ctx['input_binding'],
        architecture=plan['architecture'], task_contract=ctx['task_contract'],
        target_certificate=ctx['target_certificate'], fit_statistics=stats, device=torch.device('cuda:0'),
        **({} if variant is None else {'loss_variant': variant}))
    _count(counts, 'model_constructions')
    need(model.research_objective == plan['metadata']['model_contract']
          and all(p.device.type == 'cuda' and p.dtype == torch.float32 for p in model.parameters()), 'EXACT_MODEL_FACTORY')
    if plan['role'] != 'initial':
        factory = plan['factory']
        need(factory['initial_only'] is True and factory['model_contract'] == model.research_objective
              and old.cuda_state(model) == factory['factory_state']
              and old._qualification_outside(model) == factory['outside']
              and [name for name, _ in model.trainable_named_parameters()] == factory['optimizer_parameter_names'],
              'FRESH_FACTORY_MATCHES_OWN_INITIAL')
    return model, ctx, target, stats, runtime, time.monotonic()-began


def _forward(model, ctx, take, counts):
    packet = old.data.packet(ctx, take)
    _count(counts, 'provider_packet_gathers')
    device = next(model.parameters()).device
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    with torch.autocast(device_type=device.type, enabled=False), body.model_finite_check_scope('grouped'):
        output = model(**{key: value.to(device) for key, value in packet['features'].items()})
    _count(counts, 'NN_forwards'); _count(counts, 'forward_rows', len(take))
    need(set(output) == {MEAN_KEY, VALID_KEY} and output[MEAN_KEY].dtype == torch.float32
          and output[VALID_KEY].dtype == torch.bool and output[MEAN_KEY].shape == output[VALID_KEY].shape == (len(take), 7)
          and bool(torch.isfinite(output[MEAN_KEY]).all()) and bool(output[VALID_KEY].all()), 'FORWARD_SEVEN_VALID')
    return output


def _loss(model, output, target, take, *, loss_variant=None):
    device = output[MEAN_KEY].device
    return _loss_function(loss_variant)(output[MEAN_KEY], torch.as_tensor(target['target_atr'][take], device=device),
        torch.as_tensor(target['target_mask'][take], device=device), model.m5_low_adverse_fit_rms_atr)


def _readout(model, ctx, target, stats, plan, root, name, counts, score_fn, *, initial=False, score=False):
    before, outside = old.cuda_state(model), old._qualification_outside(model)
    n = ctx['rows']; width = 96 if initial else plan['recipe']['eval_batch_rows']
    prediction = {MEAN_KEY: np.empty((n, 7), np.float32), VALID_KEY: np.empty((n, 7), bool),
        'issue_ns': target['issue_ns'], 'source_rows': target['source_rows']}
    began = time.monotonic()
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0, n, width):
                take = np.arange(left, min(left+width, n), dtype=np.int64)
                output = _forward(model, ctx, take, counts)
                if initial:
                    expected = model.m5_low_adverse_initial_mean_atr.expand_as(output[MEAN_KEY])
                    need(torch.equal(output[MEAN_KEY], expected), 'WHOLE_INITIAL_ACTUAL_F32_DECODE_EXACT')
                prediction[MEAN_KEY][take] = output[MEAN_KEY].cpu().numpy()
                prediction[VALID_KEY][take] = output[VALID_KEY].cpu().numpy()
                if score: _count(counts, 'SCORE_rows', len(take))
    finally:
        for key, module in model.named_modules(): module.training = before['modes'][key]
    need(old.cuda_state(model) == before and old._qualification_outside(model) == outside, 'READOUT_STATE_RNG_MODES_PRESERVED')
    metrics = score_fn(prediction, target, stats, ctx); _count(counts, 'score_calls')
    need(old.cuda_state(model) == before and old._qualification_outside(model) == outside, 'SCORE_CALLBACK_NONMUTATION')
    saved = old._publish_qualification_npz(root, name+'.npz', prediction)
    _count(counts, 'prediction_archive_writes'); _count(counts, 'prediction_archive_readbacks')
    report = old.base.publish_json(root, name+'_SCORE.json', {'prediction': saved, 'metrics': metrics,
        'rows': n, 'population': 'SCORE' if score else 'FIT', 'elapsed_seconds': time.monotonic()-began,
        'whole_state_before': before, 'whole_state_after': old.cuda_state(model), 'state_RNG_modes_preserved': True})
    return {'prediction': saved, 'score': report, 'metrics': metrics}


def _trajectory(plan, binding, model, target):
    n = len(target['issue_ns']); batches, tail = _geometry(plan['recipe'], n)
    technical = plan['role'] in ('warm', 'cold'); logical = 2 if technical else 2*batches
    schedule = {'batch_rows': 96, 'batches_per_pass': batches, 'tail_rows': tail,
        'logical_batches': logical, 'update_flags': [True]*logical,
        'scope': 'first_and_last_whole_issue_batches' if technical else 'two_chronological_complete_whole_issue_passes',
        'qualification_batch_order': [0, batches-1] if technical else []}
    value = {'schema_version': SCHEMA+'_trajectory', 'model_function': means.MODEL_FUNCTION,
        'model_contract': model.research_objective, 'recipe': copy.deepcopy(plan['recipe']), 'schedule': schedule,
        'optimizer_parameter_names': [name for name, _ in model.trainable_named_parameters()],
        'runtime_compatibility': {key: plan['metadata']['runtime'][key] for key in ('library_versions', 'gpu')},
        'source_owners': copy.deepcopy(plan['source_owners']),
        'data_refs': {key: value for key, value in plan['inputs'].items() if key in
            ('normalization', 'input_binding', 'task_contract', 'target_certificate', 'fit_statistics', 'fit_arrays')},
        'FIT_issue_ns_sha256': old.base.digest(target['issue_ns']), 'FIT_source_rows_sha256': old.base.digest(target['source_rows']),
        'canonical_batch_bindings': []}
    for j in range(batches):
        take = np.arange(j*96, min((j+1)*96, n), dtype=np.int64)
        value['canonical_batch_bindings'].append({'rows': len(take), 'issue_ns_sha256': old.base.digest(target['issue_ns'][take]),
            'source_rows_sha256': old.base.digest(target['source_rows'][take])})
    return value


def _checkpoint(root, name, model, optimizer, trajectory, origin, cursor, steps, scores, runtime, counts):
    before, outside = old.cuda_state(model), old._qualification_outside(model)
    value = train.make_checkpoint(model, optimizer, trajectory=trajectory, original_plan_ref=origin,
        lane='scientific' if trajectory['schedule']['scope'].startswith('two_') else 'qualification',
        cursor=cursor, steps=copy.deepcopy(steps), scores=copy.deepcopy(scores), producer_runtime=runtime,
        optimizer_parameter_names=trajectory['optimizer_parameter_names'])
    proof = train.checkpoint_proof(value)
    saved = core.publish_checkpoint(root/(name+'.pt'), value); _count(counts, 'checkpoint_writes')
    readback = torch.load(saved['path'], map_location='cpu', weights_only=True); _count(counts, 'checkpoint_readbacks')
    need(train.checkpoint_proof(readback) == proof and core.state_sha(readback) == core.state_sha(value), 'CHECKPOINT_FULL_TREE_DISK_PARITY')
    need(before == old.cuda_state(model) and outside == old._qualification_outside(model), 'CHECKPOINT_NONMUTATION')
    receipt_doc = {'plan': origin, 'checkpoint': saved, 'proof': proof, 'cursor': cursor,
        'outside': outside, 'parent_process': core.checkpoint_process_identity()}
    receipt = old.base.publish_json(root, name+'_RECEIPT.json', receipt_doc)
    return {'checkpoint': saved, 'receipt': receipt, 'receipt_document': receipt_doc}


def _step(model, optimizer, ctx, target, take, plan, counts, logical, canonical):
    variant = _loss_variant(plan)
    optimizer.zero_grad(set_to_none=True)
    output = _forward(model, ctx, take, counts)
    sums = _loss(model, output, target, take) if variant is None else _loss(
        model, output, target, take, loss_variant=variant)
    need(sums['loss'] is not None and all(value > 0 for value in sums['known_counts']), 'NO_ZERO_SUPPORTED_COORDINATE_UPDATE')
    sums['loss'].backward(); _count(counts, 'backward_calls')
    gradients = old._qualification_gradient_witness(model)
    norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), plan['recipe']['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step(); _count(counts, 'optimizer_updates'); optimizer.zero_grad(set_to_none=True)
    need(all(p.grad is None for p in model.parameters()), 'GRADS_NONE_AFTER_UPDATE')
    record = {'logical_index': logical, 'canonical_batch': canonical, 'rows': len(take),
        'issue_ns_sha256': old.base.digest(target['issue_ns'][take]), 'source_rows_sha256': old.base.digest(target['source_rows'][take]),
        'known_counts': list(sums['known_counts']), 'normalized_squared_sums': sums['loss_sums'].detach().cpu().tolist(),
        'raw_squared_sums': sums['raw_squared_sums'].detach().cpu().tolist(), 'loss': float(sums['loss'].detach()),
        'preclip_total_norm': float(norm), 'gradient_witness': gradients}
    if variant is not None:
        record.update(**_loss_identity(variant), canonical_comparison_loss=float(sums['canonical_comparison_loss']))
    return record


def _head_mask_witness(model, hidden, target, take, counts, *, loss_variant=None):
    complete = np.flatnonzero(target['target_mask'][take].all(axis=1))[:2]
    need(len(complete) == 2, 'HEAD_PROBE_TWO_GENUINE_COMPLETE_ROWS')
    chosen = take[complete]
    truth = torch.as_tensor(target['target_atr'][chosen], device=hidden.device)
    selected_hidden = hidden[complete].detach()
    latent = model.readout(selected_hidden); prediction = means.decode_latents(latent)
    _count(counts, 'loss_only_forward_calls')
    result = {}
    for index, name in enumerate(('all_known', 'terminal_then_path', 'path_then_terminal')):
        mask = torch.ones_like(prediction, dtype=torch.bool)
        if name == 'terminal_then_path': mask[0, 1:] = False; mask[1, 0] = False
        if name == 'path_then_terminal': mask[0, 0] = False; mask[1, 1:] = False
        own_truth = truth.clone(); own_truth[~mask] = float('nan')
        sums = _loss_function(loss_variant)(prediction, own_truth, mask, model.m5_low_adverse_fit_rms_atr)
        need(sums['loss'] is not None, 'HEAD_PROBE_LEGAL_PAIRED_SUPPORT')
        requested = (latent, *tuple(model.readout.parameters())) if loss_variant is None else (
            latent, prediction, *tuple(model.readout.parameters()))
        gradients = torch.autograd.grad(sums['loss'], requested, retain_graph=index < 2)
        _count(counts, 'loss_only_autograd_grad_calls'); _count(counts, 'loss_only_probe_rows', 2)
        if loss_variant is None:
            direct, weight, bias = gradients
            mean_adjoint = None
        else:
            direct, mean_adjoint, weight, bias = gradients
            need(torch.equal(mean_adjoint[:, (2, 5)], torch.zeros_like(mean_adjoint[:, (2, 5)])),
                 'ABLATION_DIRECT_LOWER_OUTPUT_GRADIENT_ZERO')
        unknown = ~mask
        need(all(bool(torch.isfinite(g).all()) for g in gradients)
              and torch.equal(direct[unknown], torch.zeros_like(direct[unknown]))
              and bool(torch.count_nonzero(direct[~unknown])), 'HEAD_MASK_NONVACUOUS_AND_EXACT_ZERO_UNKNOWN')
        # A Linear derivative sums g_i*h_i. With two stored F32 rows, the
        # F64 oracle is checked against the ordinary F32 product/reduction bound.
        g, h = direct.to(torch.float64), selected_hidden.to(torch.float64)
        expected_weight, expected_bias = g.T @ h, g.sum(dim=0)
        terms_weight, terms_bias = g.abs().T @ h.abs(), g.abs().sum(dim=0)
        operations = 2*len(selected_hidden); floating = torch.finfo(torch.float32)
        gamma = operations*floating.eps/(1-operations*floating.eps)
        weight_bound = gamma*terms_weight + operations*floating.tiny
        bias_bound = gamma*terms_bias + operations*floating.tiny
        weight_residual = (weight.to(torch.float64)-expected_weight).abs()
        bias_residual = (bias.to(torch.float64)-expected_bias).abs()
        need(bool((weight_residual <= weight_bound).all()) and bool((bias_residual <= bias_bound).all()),
             'ACTUAL_LINEAR_PARAMETER_KNOWN_ROW_GRADIENT_ORACLE')
        chain = {}
        if loss_variant is not None:
            expected_lower = torch.stack((
                2*latent[:, 2].to(torch.float64)*mean_adjoint[:, 3].to(torch.float64),
                2*latent[:, 5].to(torch.float64)*mean_adjoint[:, 6].to(torch.float64)), dim=1)
            actual_lower = direct[:, (2, 5)].to(torch.float64)
            chain_residual = (actual_lower-expected_lower).abs()
            chain_bound = gamma*expected_lower.abs()+operations*floating.tiny
            need(bool((chain_residual <= chain_bound).all()), 'ABLATION_UPPER_TO_LOWER_LATENT_CHAIN')
            known_lower = mask[:, (2, 5)]
            chain = {**_loss_identity(loss_variant),
                'removed_direct_output_gradient_exact_zero': True,
                'removed_direct_output_known_cells': int(known_lower.sum()),
                'removed_known_nonzero_residual_cells': int(torch.count_nonzero(
                    (prediction[:, (2, 5)].to(torch.float64)-truth[:, (2, 5)])[known_lower])),
                'upper_to_lower_latent_chain_verified': True,
                'upper_to_lower_chain_max_residual': float(chain_residual.max()),
                'upper_to_lower_chain_max_bound': float(chain_bound.max()),
                'lower_latents_not_frozen_or_removed': True}
        result[name] = {'known_counts': list(sums['known_counts']), 'known_cells': int(mask.sum()),
            'unknown_cells': int(unknown.sum()), 'unknown_direct_gradient_exact_zero': True,
            'actual_Linear_parameter_known_row_gradient_oracle': True,
            'known_gradient_cells': int(torch.count_nonzero(direct[~unknown])),
            'weight_oracle_max_residual': float(weight_residual.max()), 'weight_oracle_max_bound': float(weight_bound.max()),
            'bias_oracle_max_residual': float(bias_residual.max()), 'bias_oracle_max_bound': float(bias_bound.max()),
            'scope': 'one_actual_Linear7_forward_reused_for_three_legal_mask_autograd_interventions_no_update', **chain}
    return {'cases': result, 'unique_hidden_rows': 2, 'head_only_forward_calls': 1,
        'autograd_calls': 3, 'probe_row_visits': 6, 'known_cell_visits': 28, 'unknown_cell_visits': 14,
        'selection': 'first_two_all7known_rows_in_predeclared_contact_first96_whole_FIT_batch',
        'contact_batch_positions': complete.tolist(), 'FIT_positions': chosen.tolist(),
        'issue_ns_sha256': old.base.digest(target['issue_ns'][chosen]),
        'source_rows_sha256': old.base.digest(target['source_rows'][chosen]),
        'original_target_mask_sha256': old.base.digest(target['target_mask'][chosen]),
        'genuine_target_values_sha256': old.base.digest(target['target_atr'][chosen])}


def _contact_probe(model, optimizer, ctx, target, plan, trajectory, origin, steps, scores, runtime, counts):
    before, outside, rng = old.cuda_state(model), old._qualification_outside(model), core.training_rng()
    def proof():
        return train.checkpoint_proof(train.make_checkpoint(model, optimizer, trajectory=trajectory,
            original_plan_ref=origin, lane='qualification', cursor=2, steps=copy.deepcopy(steps), scores=copy.deepcopy(scores),
            producer_runtime=runtime, optimizer_parameter_names=trajectory['optimizer_parameter_names']))
    before_proof = proof(); capture = {}; handle = model.readout.register_forward_pre_hook(
        lambda module, args: capture.update(hidden=args[0].detach()))
    take = np.arange(96, dtype=np.int64); model.train(True)
    try:
        layout = evidence.compile_technical_evidence_layout(input_normalization=ctx['normalization'])
        with old.scientific_contact(model, layout) as contact:
            output = _forward(model, ctx, take, counts)
            variant = _loss_variant(plan)
            sums = _loss(model, output, target, take) if variant is None else _loss(
                model, output, target, take, loss_variant=variant)
            need(sums['loss'] is not None, 'CONTACT_POSITIVE_SUPPORT')
            sums['loss'].backward(); _count(counts, 'backward_calls')
            gradients = old._qualification_gradient_witness(model)
        need(len(contact) == 88 and all(value['nonzero_gradient_cells'] > 0 for value in contact.values()), 'ALL_LOCAL8_TF40_AND_GATES_NONZERO_AFTER_ACTIVE_HEAD')
        optimizer.zero_grad(set_to_none=True)
        handle.remove(); handle = None
        heads = _head_mask_witness(model, capture['hidden'], target, take, counts) if variant is None else _head_mask_witness(
            model, capture['hidden'], target, take, counts, loss_variant=variant)
    finally:
        if handle is not None: handle.remove()
        optimizer.zero_grad(set_to_none=True)
        for name, module in model.named_modules(): module.training = before['modes'][name]
        core.restore_training_rng(rng)
    need(before == old.cuda_state(model) and outside == old._qualification_outside(model)
          and before_proof == proof(), 'CONTACT_MODEL_OPTIMIZER_RNG_MODES_FULL10_NONMUTATION')
    _count(counts, 'contact_probe_calls')
    return {'routes': contact, 'layout_sha256': layout['contract_sha256'], 'gradient_witness': gradients,
        'head_mask_witness': heads, 'optimizer_updates': 0, 'full10_model_optimizer_RNG_modes_preserved': True,
        'scope': 'one_gradient_only_forward_after_two_WARM_updates_not_predictive_utility'}


def _initial(plan, binding, root, model, ctx, target, stats, runtime, counts, score_fn, *, matched_control_factory_proof=None):
    variant = _loss_variant(plan)
    if variant is not None:
        need(type(matched_control_factory_proof) is dict
              and matched_control_factory_proof.get('actual_model_state_preserved') is True
              and matched_control_factory_proof.get('external_model_contract_buffer_projection_only') is True,
              'INITIAL_MATCHED_CONTROL_PROOF_REQUIRED')
    before, outside = old.cuda_state(model), old._qualification_outside(model)
    readout = _readout(model, ctx, target, stats, plan, root, 'INITIAL_PREDICTIONS', counts, score_fn, initial=True)
    names = [name for name, _ in model.trainable_named_parameters()]
    capsule = {'schema_version': SCHEMA+'_factory_checkpoint', 'plan': binding, 'model_function': means.MODEL_FUNCTION,
        'model_contract': model.research_objective, 'model_state': model.state_dict(), 'rng_state': core.training_rng(),
        'named_modes': before['modes'], 'optimizer_parameter_names': names, 'optimizer_state': None,
        'scheduler_state': None, 'optimizer_updates': 0, 'authority': 'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'}
    checkpoint = core.publish_checkpoint(root/'INITIAL.pt', capsule); _count(counts, 'checkpoint_writes')
    saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=True); _count(counts, 'checkpoint_readbacks')
    need(core.state_sha(saved) == core.state_sha(capsule), 'INITIAL_WHOLE_CHECKPOINT_DISK_TREE')
    model.load_state_dict(saved['model_state'], strict=True); _count(counts, 'model_restores')
    need(before == old.cuda_state(model) and outside == old._qualification_outside(model), 'INITIAL_FULL_STATE_RNG_RESTORE_NONMUTATION')
    factory_doc = {'model_function': means.MODEL_FUNCTION, 'model_contract': model.research_objective,
        'factory_state': before, 'outside': outside, 'optimizer_parameter_names': names,
        'initial_score': readout['score'], 'initial_checkpoint': checkpoint, 'initial_only': True,
        'FIT_rows': ctx['rows'], 'actual_F32_factory_decode_exact': True}
    if variant is not None:
        factory_doc.update(**_loss_identity(variant), matched_control_factory=matched_control_factory_proof)
    factory = old.base.publish_json(root, 'FACTORY_REFERENCE.json', factory_doc)
    return {'factory_reference': factory, 'factory': factory_doc, 'initial_score': readout['score'],
        'initial_prediction': readout['prediction'], 'initial_checkpoint': checkpoint,
        'whole_state_before': before, 'whole_state_after': old.cuda_state(model), 'model_fits': 0}


def run_role(plan, binding, root, *, context_loader, score_fn, counts):
    """Execute an already admitted role; caller retains all outer safety gates."""
    root = Path(root); role = plan['role']
    need(role in ROLES and callable(context_loader) and callable(score_fn)
          and plan['model_function'] == means.MODEL_FUNCTION, 'EXPLICIT_ROLE_MODEL_CALLBACKS')
    model, ctx, target, stats, runtime, setup = _setup(plan, context_loader, counts)
    expected = role_limits(role, fit_rows=ctx['rows'], score_rows=plan['metadata'].get('SCORE_rows', 0), recipe=plan['recipe'])
    need(all(plan['limits'].get(key) == value for key, value in expected.items()), 'EXACT_RUNTIME_LIMITS')
    variant = _loss_variant(plan)
    factory_matching = None
    if role == 'initial':
        if variant is None:
            report = _initial(plan, binding, root, model, ctx, target, stats, runtime, counts, score_fn)
        else:
            factory_matching = _matched_control_factory(model, plan['metadata']['matched_control_factory'])
            report = _initial(plan, binding, root, model, ctx, target, stats, runtime, counts, score_fn,
                              matched_control_factory_proof=factory_matching)
    else:
        model.train(True); outside = old._qualification_outside(model)
        optimizer = torch.optim.AdamW(model.trainable_parameters(), **plan['recipe']['optimizer']); _count(counts, 'optimizer_constructions')
        if role == 'scientific': _count(counts, 'model_fits')
        names = [name for name, _ in model.trainable_named_parameters()]
        need(not optimizer.state and [id(p) for group in optimizer.param_groups for p in group['params']]
              == [id(p) for p in model.trainable_parameters()], 'FRESH_EXACT_OPTIMIZER_MEMBERSHIP')
        trajectory = _trajectory(plan, binding, model, target); scores = {'INITIAL': plan['inputs']['initial_score']}
        steps, checkpoints, readouts, allocator, timing = [], {}, {}, [], []; start = 0; restored = None
        origin = binding; batches, tail = _geometry(plan['recipe'], ctx['rows'])
        if role == 'cold':
            restore = plan['restore']; receipt = restore['receipt']; origin = restore['origin']
            core.require_checkpoint_parent_stopped(receipt['parent_process'])
            need(receipt['plan'] == origin and receipt['checkpoint'] == restore['checkpoint']
                  and old.base.ref(restore['checkpoint']['path']) == restore['checkpoint'], 'OWN_COLD_CHECKPOINT_BINDING')
            checkpoint = torch.load(restore['checkpoint']['path'], map_location='cpu', weights_only=True); _count(counts, 'checkpoint_loads')
            need(checkpoint['scores'] == scores, 'OWN_COLD_SCORE_BINDINGS')
            train.strict_restore(model, optimizer, checkpoint, trajectory=trajectory, original_plan_ref=origin,
                expected_cursor=1, current_runtime=plan['metadata']['runtime'], expected_state_proof=receipt['proof'],
                optimizer_parameter_names=names)
            _count(counts, 'model_restores'); steps = copy.deepcopy(checkpoint['steps']); start = 1
            restored = train.checkpoint_proof(train.make_checkpoint(model, optimizer, trajectory=trajectory,
                original_plan_ref=origin, lane='qualification', cursor=1, steps=copy.deepcopy(steps), scores=copy.deepcopy(scores),
                producer_runtime=runtime, optimizer_parameter_names=names))
            need(restored == receipt['proof'], 'COLD_FULL10_AFTER_COPY')
        maximum = 2*batches if role == 'scientific' else 2
        for logical in range(start, maximum):
            canonical = logical % batches if role == 'scientific' else (0 if logical == 0 else batches-1)
            take = np.arange(canonical*96, min((canonical+1)*96, ctx['rows']), dtype=np.int64)
            began = time.monotonic()
            step = _step(model, optimizer, ctx, target, take, plan, counts, logical, canonical); steps.append(step)
            timing.append({'logical_index': logical, 'canonical_batch': canonical, 'elapsed_seconds': time.monotonic()-began})
            need(old._qualification_outside(model) == outside, 'OUTSIDE_STATE_IMMUTABLE')
            cursor = logical+1
            if role == 'scientific' and cursor % batches == 0:
                name = 'FIT_PASS'+str(cursor//batches).zfill(3)
                allocator.append(train.release_phase_allocator_cache(model, optimizer, label='train_to_'+name))
                readouts[name] = _readout(model, ctx, target, stats, plan, root, name, counts, score_fn)
                scores[name] = readouts[name]['score']
                allocator.append(train.release_phase_allocator_cache(model, optimizer, label=name+'_to_train'))
            if role != 'scientific' or cursor % plan['recipe']['checkpoint_every_optimizer_updates'] == 0 or cursor == maximum:
                name = ('CURSOR001' if cursor == 1 else 'REFERENCE_CURSOR002' if role == 'warm' else 'REPLAYED_CURSOR002') if role != 'scientific' else ('FINAL' if cursor == maximum else 'CURSOR')+str(cursor).zfill(6)
                checkpoints[name] = _checkpoint(root, name, model, optimizer, trajectory, origin, cursor, steps, scores, runtime, counts)
        report = {'trajectory': trajectory, 'steps': steps, 'checkpoints': checkpoints, 'readouts': readouts,
            'allocator': allocator, 'timing': timing, 'restored_full10_proof': restored}
        if role == 'warm':
            witness = _contact_probe(model, optimizer, ctx, target, plan, trajectory, origin, steps, scores, runtime, counts)
            report['contact'] = old.base.publish_json(root, 'GENUINE_CONTACT_AFTER_TWO_UPDATES.json', witness)
            report['contact_witness'] = witness
        elif role == 'cold':
            actual = checkpoints['REPLAYED_CURSOR002']['receipt_document']; reference = plan['restore']['reference_receipt']
            need(reference['plan'] == origin and actual['proof'] == reference['proof']
                  and actual['outside'] == reference['outside']
                  and core.checkpoint_process_identity() != plan['restore']['receipt']['parent_process'], 'FRESH_PROCESS_COLD_NEXT_STEP_BITEXACT')
            report['cold_parity'] = {'fresh_process': True, 'full10_bitexact': True, 'outside_bitexact': True}
        else:
            score_ctx, score_target, score_stats = context_loader('score', counts, shared_ctx=ctx); _target(score_ctx, score_target)
            need(score_stats == stats and score_ctx['normalization'] == ctx['normalization']
                  and score_ctx['input_binding'] == ctx['input_binding'], 'SCORE_FROZEN_FIT_STATS_NORM_BINDING')
            allocator.append(train.release_phase_allocator_cache(model, optimizer, label='FIT_to_SCORE'))
            report['SCORE'] = _readout(model, score_ctx, score_target, stats, plan, root, 'SCORE_PREDICTIONS', counts, score_fn, score=True)
            report['final_pass_is_primary_no_selection'] = True
    need(all(counts[key] == value for key, value in expected.items()), 'ACTUAL_RUNTIME_COUNTS')
    result = {**report, 'complete': True, 'model_function': means.MODEL_FUNCTION, 'role': role,
        'counts': counts, 'setup_seconds': setup, 'runtime': runtime, 'source_model_code_changed': variant is not None,
        'TEST_accessed': False, 'economic_edge_proven': False}
    if variant is not None:
        result.update(**_loss_identity(variant), factory_matching_proof=(
            factory_matching if role == 'initial' else {'basis': 'fresh_factory_matches_own_INITIAL',
                'model_contract_sha256': model.research_objective['contract_sha256'],
                'factory_state': plan['factory']['factory_state'], 'outside': plan['factory']['outside'],
                'optimizer_parameter_names_exact': True}))
    return result
