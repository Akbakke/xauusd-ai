"""Opt-in fixed-output and supplied-packet evidence; no IO, fit or launch.

A route/derivative/perturbation proves local sensitivity only. Caller owns
provenance, TRAIN-only panel selection and an independently admitted runtime.
"""
from __future__ import annotations
import hashlib
import json
import random
import numpy as np
from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as metrics

TIMEFRAMES = metrics.TIMEFRAMES
TICK_NS = 300_000_000_000


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_TA_EVIDENCE_' + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _seal(value):
    return {**value, 'contract_sha256': _sha(value)}


def _mean(x, weights):
    return float(np.dot(x, weights)) if len(weights) else None


def _paired_cell(c_loss, o_loss, c_brier, o_brier, c_pred, o_pred, y, starts):
    n = len(y); c_ok = c_pred == y; o_ok = o_pred == y
    equal, unique = metrics._review_weights(starts)
    result = {'known_count': n, 'unique_target_starts': unique,
        'status': 'DESCRIPTIVE_PAIRED' if n else 'UNKNOWN_NO_SUPPORT',
        'error_overlap_counts': {'both_correct': int((c_ok & o_ok).sum()),
            'both_wrong': int((~c_ok & ~o_ok).sum()),
            'C_only_correct': int((c_ok & ~o_ok).sum()),
            'O_only_correct': int((~c_ok & o_ok).sum())},
        'prediction_disagreement_count': int((c_pred != o_pred).sum()),
        'C_unresolved_argmax_count': int((c_pred < 0).sum()),
        'O_unresolved_argmax_count': int((o_pred < 0).sum())}
    for name, w in [('row', np.full(n, 1. / n) if n else np.empty(0)), ('equal_target', equal)]:
        result[name] = {'C_NLL': _mean(c_loss, w), 'O_NLL': _mean(o_loss, w),
            'O_minus_C_NLL': _mean(o_loss - c_loss, w),
            'C_Brier': _mean(c_brier, w), 'O_Brier': _mean(o_brier, w),
            'O_minus_C_Brier': _mean(o_brier - c_brier, w),
            'C_accuracy': _mean(c_ok.astype(np.float64), w),
            'O_accuracy': _mean(o_ok.astype(np.float64), w),
            'error_overlap_mass': {k: _mean(v.astype(np.float64), w) for k, v in {
                'both_correct': c_ok & o_ok, 'both_wrong': ~c_ok & ~o_ok,
                'C_only_correct': c_ok & ~o_ok, 'O_only_correct': ~c_ok & o_ok}.items()}}
    return result


def review_frozen_pair(*, logits_C, logits_O, truth, masks, issue_ns, target_start_ns,
                       target_validity_ns, fold_upper_ns, lead_edges_ns, target_contract,
                       target_observation_certificate_ref, causal_strata=None):
    """Fixed C/O outputs, same certified axes/truth/masks; F64 paired scores.

    Edges are REQUIRED, supplied from bound TF durations/bar distance, in ns.
    Each TF includes [edge_i, edge_i+1) plus explicit >=last-edge overflow;
    no fitted/default lead cut. Issue-specific labels are never collapsed.
    Causal strata are caller-authenticated pre-outcome boolean N-by-5 masks.
    """
    from gx1.contracts.native_future_state_provider_hlc_v1 import (
        require_future_state_observation_contract, require_provider_hlc_certificate_ref,
        require_all_tf_provider_hlc_certificate_ref, provider_hlc_state_contract,
        all_tf_provider_hlc_state_contract)
    spec = require_future_state_observation_contract(target_contract)
    if spec == all_tf_provider_hlc_state_contract():
        certificate = require_all_tf_provider_hlc_certificate_ref(target_observation_certificate_ref)
    elif spec == provider_hlc_state_contract():
        certificate = require_provider_hlc_certificate_ref(target_observation_certificate_ref)
    else:
        _need(target_observation_certificate_ref is None, 'BASE_TARGET_NO_PROVIDER_CERTIFICATE')
        certificate = None
    cp = metrics._factorized_log_probabilities(logits_C)
    op = metrics._factorized_log_probabilities(logits_O)
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
        and issue_ns.ndim == 1 and len(issue_ns) > 0
        and np.all(issue_ns > 0) and np.all(issue_ns % TICK_NS == 0)
        and np.all(np.diff(issue_ns) > 0), 'ISSUE_CLOCK')
    shape = (len(issue_ns), len(TIMEFRAMES))
    _need(cp.shape == op.shape == shape + (3,), 'PAIRED_LOGIT_AXIS')
    _need(type(truth) is dict and set(truth) == {'side_up', 'activity'}
        and type(masks) is dict and set(masks) == {'side', 'activity'}, 'TRUTH_MASK_KEYS')
    _need(all(isinstance(x, np.ndarray) and x.dtype == np.bool_ and x.shape == shape
        for group in (truth, masks) for x in group.values()), 'TRUTH_MASK_AXIS')
    _need(not np.any(masks['side'] & ~(masks['activity'] & truth['activity'])), 'SIDE_REQUIRES_ACTIVE')
    _need(all(isinstance(x, np.ndarray) and x.dtype == np.int64 and x.shape == shape
        for x in (target_start_ns, target_validity_ns)), 'TARGET_AXIS')
    present = target_start_ns >= 0
    _need(type(fold_upper_ns) is int and fold_upper_ns > 0 and fold_upper_ns % TICK_NS == 0
        and np.all(issue_ns < fold_upper_ns), 'CUTOFF')
    _need(np.array_equal(present, target_validity_ns >= 0)
        and np.all(target_start_ns[~present] == -1) and np.all(target_validity_ns[~present] == -1)
        and np.all(target_start_ns[present] >= np.broadcast_to(issue_ns[:, None], shape)[present])
        and np.all(target_start_ns[present] % TICK_NS == 0)
        and np.all(target_validity_ns[present] % TICK_NS == 0)
        and np.all(target_validity_ns[present] > target_start_ns[present]), 'FULLY_FUTURE_TARGET')
    for j, tf in enumerate(TIMEFRAMES):
        selected = present[:, j]
        duration, origin = spec['tf_duration_ns'][tf], spec['tf_origin_ns'][tf]
        _need(np.all((target_start_ns[selected, j] - origin) % duration == 0)
            and np.all(target_validity_ns[selected, j] - target_start_ns[selected, j] == duration),
            'TF_TARGET_DURATION_OR_ORIGIN:' + tf)
    mature = present & (target_validity_ns < fold_upper_ns)
    _need(not np.any(masks['activity'] & ~mature), 'KNOWN_IMMATURE')
    _need(type(lead_edges_ns) is dict and set(lead_edges_ns) == set(TIMEFRAMES), 'LEAD_KEYS')
    for tf, edges in lead_edges_ns.items():
        _need(type(edges) in (list, tuple) and len(edges) >= 2 and edges[0] == 0
            and all(type(x) is int and x >= 0 and x % TICK_NS == 0 for x in edges)
            and all(a < b for a, b in zip(edges, edges[1:])), 'EXPLICIT_LEAD_EDGES:' + tf)
    causal_strata = {} if causal_strata is None else causal_strata
    _need(type(causal_strata) is dict and all(type(k) is str and k and isinstance(v, np.ndarray)
        and v.dtype == np.bool_ and v.shape == shape for k, v in causal_strata.items()), 'CAUSAL_STRATA')
    lead = np.where(present, target_start_ns - issue_ns[:, None], -1)
    closing_lead = np.where(present, target_validity_ns - issue_ns[:, None], -1)
    joint_mask = masks['activity'] & (~truth['activity'] | masks['side'])
    labels = np.where(~truth['activity'], 1, np.where(truth['side_up'], 2, 0))

    def panel(take):
        out = {}
        for task, key, labelkey, maskkey in [('side', 'side_logits', 'side_up', 'side'),
                                           ('activity', 'activity_logits', 'activity', 'activity')]:
            out[task] = {}
            for j, tf in enumerate(TIMEFRAMES):
                selected = take[:, j] & masks[maskkey][:, j]; y = truth[labelkey][selected, j]
                zc = logits_C[key][selected, j].astype(np.float64)
                zo = logits_O[key][selected, j].astype(np.float64)
                pc, po = np.exp(-np.logaddexp(0., -zc)), np.exp(-np.logaddexp(0., -zo))
                out[task][tf] = _paired_cell(np.logaddexp(0., np.where(y, -zc, zc)),
                    np.logaddexp(0., np.where(y, -zo, zo)), (pc - y) ** 2, (po - y) ** 2,
                    (zc >= 0).astype(np.int8), (zo >= 0).astype(np.int8), y,
                    target_start_ns[selected, j])
        out['joint'] = {}
        for j, tf in enumerate(TIMEFRAMES):
            selected = take[:, j] & joint_mask[:, j]; y = labels[selected, j]
            lc, lo = cp[selected, j], op[selected, j]; eye = np.eye(3)[y]
            def pred(z):
                return np.where((z == z.max(axis=1, keepdims=True)).sum(axis=1) == 1, z.argmax(axis=1), -1)
            out['joint'][tf] = _paired_cell(-lc[np.arange(len(y)), y], -lo[np.arange(len(y)), y],
                ((np.exp(lc) - eye) ** 2).sum(axis=1), ((np.exp(lo) - eye) ** 2).sum(axis=1),
                pred(lc), pred(lo), y, target_start_ns[selected, j])
        return out

    all_rows = np.ones(shape, bool)
    years = issue_ns.astype('datetime64[ns]').astype('datetime64[Y]')
    months = issue_ns.astype('datetime64[ns]').astype('datetime64[M]')
    bins = {}; support = {}
    for j, tf in enumerate(TIMEFRAMES):
        edges = list(lead_edges_ns[tf]); bins[tf] = []
        for i, lower in enumerate(edges):
            upper = edges[i + 1] if i + 1 < len(edges) else None
            selected = present[:, j] & (lead[:, j] >= lower)
            if upper is not None: selected &= lead[:, j] < upper
            take = np.zeros(shape, bool); take[:, j] = selected
            bins[tf].append({'lower_ns': lower, 'upper_exclusive_ns': upper,
                'present_issues': int(selected.sum()),
                'unique_present_target_starts': int(np.unique(target_start_ns[selected, j]).size),
                'metrics': {task: cell[tf] for task, cell in panel(take).items()}})
        known = masks['activity'][:, j]
        support[tf] = {'issues': shape[0], 'target_present': int(present[:, j].sum()),
            'cutoff_mature': int(mature[:, j].sum()), 'known_activity': int(known.sum()),
            'known_side': int(masks['side'][:, j].sum()), 'known_joint': int(joint_mask[:, j].sum()),
            'unresolved_joint': int((~joint_mask[:, j]).sum()),
            'unique_present_target_starts': int(np.unique(target_start_ns[present[:, j], j]).size),
            'known_activity_start_lead_ns_min': int(lead[known, j].min()) if known.any() else None,
            'known_activity_start_lead_ns_max': int(lead[known, j].max()) if known.any() else None,
            'known_activity_end_lead_ns_min': int(closing_lead[known, j].min()) if known.any() else None,
            'known_activity_end_lead_ns_max': int(closing_lead[known, j].max()) if known.any() else None}
    return {'schema_version': 'gx1_native_ta_fixed_pair_evidence_v1',
        'precision': 'F64 sigmoid/logaddexp and paired accumulation; no F32 recast',
        'difference_sign': 'O_minus_C; negative proper difference favors O descriptively',
        'uncertainty': 'dependent issues/overlapping targets; no independent-row CI or significance',
        'selection': 'no profile, threshold, winner, label, fit or trading decision selected',
        'lead_bin_origin': 'caller_explicit_bound_TF_duration_or_bar_distance_ns; overflow_reported',
        'causal_strata_provenance': 'caller_must_authenticate_pre_outcome_selection',
        'input_hashes': {k: metrics.digest(v) for k, v in {'issue_ns': issue_ns,
            'target_start_ns': target_start_ns, 'target_validity_ns': target_validity_ns,
            **{'C_' + k: v for k, v in logits_C.items()}, **{'O_' + k: v for k, v in logits_O.items()},
            **{'truth_' + k: v for k, v in truth.items()}, **{'mask_' + k: v for k, v in masks.items()}}.items()},
        'target_contract_sha256': spec['contract_sha256'],
        'target_observation_certificate_ref': certificate,
        'certificate_scope': 'existing owner validates typed semantic binding; caller authenticates certificate bytes and array provenance',
        'tf_duration_ns': spec['tf_duration_ns'], 'tf_origin_ns': spec['tf_origin_ns'],
        'fold_upper_ns': fold_upper_ns, 'support': support, 'pooled': panel(all_rows),
        'per_UTC_year': {str(y): panel(np.broadcast_to((years == y)[:, None], shape)) for y in np.unique(years)},
        'per_UTC_month': {str(m): panel(np.broadcast_to((months == m)[:, None], shape))
            for m in np.arange(months.min(), months.max() + 1, dtype='datetime64[M]')},
        'per_lead_to_target_start': bins,
        'causal_strata': {k: {'selection_sha256': metrics.digest(v), 'metrics': panel(v)}
            for k, v in causal_strata.items()}}


def compile_technical_evidence_layout(*, input_normalization):
    """Execute exact current profile/normalization owners, never legacy GC compile."""
    from gx1.features import entry_specialist_feature_groups_v1 as owners
    from gx1.features import htf_features as htf
    from gx1.contracts import entry_direction_family_intervention_v1 as intervention
    from gx1.contracts import entry_model_native_input_normalization_v1 as norm
    from gx1.contracts.entry_model_native_signal_v1 import MODEL_NATIVE_SEQ_LEN
    from gx1.contracts.market_state_native_m5_feature_inputs_v1 import WINDOWS
    profile = owners.compile_technical_only_entry_execution_profile()
    reference = {k: profile[k] for k in ('name', 'contract_sha256')}
    _need(input_normalization.get('execution_profile') == reference, 'EXACT_TECHNICAL_PROFILE')
    fields = profile['physical_field_names']
    checked = norm.require_native_m5_input_normalization_contract(input_normalization,
        expected_field_names={s: fields['signal'] if s == 'signal' else fields['ctx_cont'] if s == 'ctx_cont'
            else fields['mtf'] for s in norm.EXPECTED_SURFACES}, expected_ctx_cat_names=fields['ctx_cat'])
    families = list(profile['local_specialists'])
    _need(len(families) == 8 and list(profile['mtf_specialists']) == families
        and not profile['macro_context_fields'] and profile['external_macro_inputs_consumed'] is False,
        'ALL_EIGHT_NO_EXTERNAL')
    make = intervention._surface
    surfaces = {key: make(fields['signal'], checked['surfaces']['signal'],
        profile['local_signal_indices_by_specialist'], rows=rows)
        for key, rows in [('seq_x', MODEL_NATIVE_SEQ_LEN), ('snap_x', None)]}
    surfaces['ctx_cont'] = make(fields['ctx_cont'], checked['surfaces']['ctx_cont'],
        profile['ctx_cont_indices_by_specialist'], rows=None)
    routes = owners.model_native_context_specialist_routing_contract()['ctx_cat_indices']
    surfaces['ctx_cat'] = make(fields['ctx_cat'], checked['ctx_cat'], routes, rows=None, categorical=True)
    for tf in TIMEFRAMES:
        surfaces['seq_' + tf.lower()] = make(fields['mtf'], checked['surfaces']['mtf_' + tf.lower()],
            profile['mtf_indices_by_specialist'], rows=WINDOWS[tf],
            source_constants=htf.MULTI_TF_SOURCE_CONSTANT_BINARY_EVENTS_V4.get(tf, {}))
    aliases = [{'signal_index': int(a), 'ctx_cont_index': int(b)} for a, b in zip(
        profile['temporal_alias_signal_indices'], profile['temporal_alias_ctx_cont_indices'])]
    def active(item, family):
        return [i for i in item['family_indices'][family]
            if i not in item['preserved_mask_indices'] and i not in item['preserved_constant_indices']]
    arms = {}
    for family in families:
        arms['family.' + family] = {k: active(v, family) for k, v in surfaces.items()}
        for tf in TIMEFRAMES:
            key = 'seq_' + tf.lower()
            arms['family_tf.' + tf + '.' + family] = {k: active(v, family) if k == key else []
                for k, v in surfaces.items()}
    own = set(owners.NATIVE_XAU_D1_TECHNICAL_FIELDS)
    arms['native_XAU_D1_context4'] = {k: [i for i, n in enumerate(v['field_names'])
        if n.removeprefix('ctx_cont.') in own] for k, v in surfaces.items()}
    for a in aliases:
        x, y = a['signal_index'], a['ctx_cont_index']
        _need(surfaces['seq_x']['replacement_raw'][x] == surfaces['ctx_cont']['replacement_raw'][y],
            'ALIAS_REPLACEMENT')
        _need(all((x in arm['seq_x']) == (x in arm['snap_x']) == (y in arm['ctx_cont'])
            for arm in arms.values()), 'ALIAS_ARMS')
    return _seal({'schema_version': 'gx1_native_technical_evidence_layout_v1',
        'profile_reference': reference, 'normalization_sha256': checked['contract_sha256'],
        'families': families, 'timeframes': list(TIMEFRAMES), 'surfaces': surfaces, 'aliases': aliases,
        'native_XAU_D1_fields': sorted(own), 'arms': arms,
        'limits': 'fixed-function value sensitivity conditional on unchanged masks; not plausible-market counterfactual or utility',
        'external_macro_inputs': False, 'GC_inputs': False, 'M1_inputs': False})


def technical_intervention(features, layout, *, arm):
    """Pure copied arrays; existing domain/mask/snapshot/alias validator both ways."""
    from gx1.contracts import entry_direction_family_intervention_v1 as old
    _need(layout.get('contract_sha256') == _sha({k: v for k, v in layout.items() if k != 'contract_sha256'}), 'LAYOUT_HASH')
    _need(arm in layout['arms'], 'ARM')
    old._validate_inputs(features, layout)
    out = {k: v.copy() for k, v in features.items()}
    for key, indices in layout['arms'][arm].items():
        item = layout['surfaces'][key]; pairs = dict(item['mask_pairs'])
        for i in indices:
            _need(i not in item['preserved_mask_indices'] and i not in item['preserved_constant_indices'], 'MASK_CONSTANT')
            out[key][..., i] = item['replacement_raw'][i]
            if i in pairs: out[key][..., i] = np.where(out[key][..., pairs[i]] != 0, out[key][..., i], 0)
    old._validate_inputs(out, layout)
    return out


def probe_technical_model_path(model, features, *, layout, truth, fold_upper_ns,
                               target_contract, arms, evidence_class, packet_provenance, max_batch_rows):
    """Already loaded exact model + caller-supplied arrays; no IO/constructor/fit.

    Hooks observe real gate/projection calls; autograd observes actual objective
    connection. Zero derivative is reported, never replaced by a liveness claim.
    Perturbations are domain-valid sensitivity diagnostics, not market paths.
    """
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import NativeFutureStateModel
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    from gx1.contracts import entry_direction_family_intervention_v1 as old
    _need(type(model) is NativeFutureStateModel, 'EXACT_NATIVE_MODEL')
    _need(type(arms) in (list, tuple) and len(set(arms)) == len(arms)
        and all(a in layout['arms'] for a in arms), 'EXPLICIT_ARMS')
    _need(evidence_class in ('genuine_bound_packet', 'synthetic_mechanics_only')
        and type(packet_provenance) is dict and packet_provenance, 'PACKET_EVIDENCE_CLASS')
    expected = compile_technical_evidence_layout(input_normalization=model.backbone._input_normalization_contract)
    _need(layout == expected and model.input_binding['execution_profile'] == layout['profile_reference']
        and model.backbone.gc_mtf_history is None, 'MODEL_LAYOUT_BINDING')
    old._validate_inputs(features, layout)
    _need(type(max_batch_rows) is int and max_batch_rows > 0
        and len(features['seq_x']) <= max_batch_rows, 'EXPLICIT_BATCH_BOUND')
    _need(all(p.grad is None for p in model.parameters()), 'PREEXISTING_PARAMETER_GRAD')
    def tensor_state_hash():
        # named_buffers includes persistent=False tensors omitted by state_dict.
        h = hashlib.sha256()
        for role, values in [('parameter', model.named_parameters(remove_duplicate=False)),
                             ('buffer', model.named_buffers(remove_duplicate=False))]:
            for name, tensor in values:
                h.update(repr((role, name, str(tensor.dtype), tuple(tensor.shape), str(tensor.device), tensor.requires_grad)).encode())
                h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    before = tensor_state_hash()
    flags = [(name, module, module.training) for name, module in model.named_modules(remove_duplicate=False)]
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    numpy_rng = (numpy_rng[0], numpy_rng[1].copy(), *numpy_rng[2:])
    cpu_rng = torch.get_rng_state().clone()
    cuda_initialized = torch.cuda.is_initialized()
    # Do not initialize CUDA to observe it. Once initialized, bind all visible
    # CUDA generator states, not only the loaded model's device generator.
    cuda_rng = {i: torch.cuda.get_rng_state(i).clone() for i in range(torch.cuda.device_count())} if cuda_initialized else {}
    def rng_hashes():
        ns = np.random.get_state()
        result = {'Python_random': hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
            'NumPy_global': hashlib.sha256(repr((ns[0], *ns[2:])).encode() + ns[1].tobytes()).hexdigest(),
            'Torch_CPU': metrics.digest(torch.get_rng_state().cpu().numpy())}
        if cuda_initialized:
            result.update({'Torch_CUDA_' + str(i): metrics.digest(torch.cuda.get_rng_state(i).cpu().numpy()) for i in cuda_rng})
        return result
    rng_before = rng_hashes()
    device = next(model.parameters()).device
    handles = []; captured = {}; last_gate = {}; calls = {}
    def capture(name, tensor):
        _need(name not in captured and isinstance(tensor, torch.Tensor), 'HOOK_DUPLICATE:' + name)
        captured[name] = tensor; calls[name] = 1
    try:
        for family in layout['families']:
            def local_hook(module, args, output, family=family): capture('local.' + family, output)
            handles.append(model.backbone.specialist_proj[family].register_forward_hook(local_hook))
            for tf in TIMEFRAMES:
                def gate_hook(module, args, output, family=family, tf=tf):
                    last_gate[family] = tf; capture('gate.' + tf + '.' + family, output)
                handles.append(model.backbone.mtf_feature_context_gate[tf.lower() + '__' + family].register_forward_hook(gate_hook))
            def projection_hook(module, args, output, family=family):
                _need(family in last_gate, 'PROJECTION_WITHOUT_GATE')
                capture('family_tf.' + last_gate.pop(family) + '.' + family, output)
            handles.append(model.backbone.mtf_family_proj[family].register_forward_hook(projection_hook))
        model.eval()
        tensors = {k: torch.as_tensor(v, device=device).clone().detach().requires_grad_(v.dtype.kind == 'f')
            for k, v in features.items()}
        output = model(**tensors)
        loss = native_future_state_loss(model_output=output, truth=truth, fold_upper_ns=fold_upper_ns,
            target_contract=target_contract, training_objective=model.training_objective)
        _need(not loss['skip_update'], 'NO_OBJECTIVE_SUPPORT')
        names = [k for k, v in tensors.items() if v.is_floating_point()]
        hook_names = list(captured)
        expected_hooks = {'local.' + f for f in layout['families']} | {
            prefix + '.' + tf + '.' + f for prefix in ('gate', 'family_tf')
            for tf in TIMEFRAMES for f in layout['families']}
        _need(set(captured) == expected_hooks and not last_gate, 'ACTUAL_ALL_FAMILY_TF_CALLS')
        returned = torch.autograd.grad(loss['loss'], [tensors[k] for k in names] + [captured[k] for k in hook_names], allow_unused=True)
        def report_gradient(g):
            return {'autograd_connected': g is not None, 'nonzero_cells': int(torch.count_nonzero(g)) if g is not None else 0,
                'gradient_l2': float(torch.linalg.vector_norm(g.detach().to(torch.float64))) if g is not None else 0.}
        input_grad = {k: g for k, g in zip(names, returned[:len(names)])}
        route = {k: {'actual_forward_calls': calls[k], 'activation_shape': list(captured[k].shape),
            **report_gradient(g)} for k, g in zip(hook_names, returned[len(names):])}
        field_grad = {k: {n: report_gradient(input_grad[k][..., i] if input_grad[k] is not None else None)
            for i, n in enumerate(layout['surfaces'][k]['field_names'])} for k in names}
        base = {k: v.detach().cpu().numpy().copy() for k, v in output.items()}
        for h in handles: h.remove()
        handles = []
        perturb = {}
        with torch.no_grad():
            for arm in arms:
                variant = technical_intervention(features, layout, arm=arm)
                actual = model(**{k: torch.as_tensor(v, device=device) for k, v in variant.items()})
                perturb[arm] = {'changed_input_cells': {k: int(np.count_nonzero(features[k] != variant[k])) for k in features},
                    'outputs': {k: {'changed_cells': int(np.count_nonzero(actual[k].detach().cpu().numpy() != base[k])),
                        'max_abs_delta': float(np.max(np.abs(actual[k].detach().cpu().numpy().astype(np.float64) - base[k])))}
                        for k in base}}
        result = {'schema_version': 'gx1_native_technical_model_path_probe_v1', 'evidence_class': evidence_class,
            'packet_provenance': packet_provenance, 'layout_sha256': layout['contract_sha256'],
            'model_contract_sha256': model.research_objective['contract_sha256'], 'input_hashes': {k: metrics.digest(v) for k, v in features.items()},
            'actual_routes': route, 'per_field_input_gradients': field_grad, 'perturbations': perturb,
            'objective_known_activity_cells': loss['count'], 'parameter_updates': 0,
            'forwards': 1 + len(arms), 'autograd_calls': 1, 'model_constructions': 0,
            'learned_utility_proven': False, 'economic_utility_proven': False,
            'limits': 'local fixed-function sensitivity; correlated inputs/replacement OOD possible; zero at INITIAL may follow zero final weights'}
    finally:
        for h in handles: h.remove()
        tensor_after = tensor_state_hash()
        grad_mutated = any(parameter.grad is not None for parameter in model.parameters())
        current_modes = [(name, module) for name, module in model.named_modules(remove_duplicate=False)]
        mode_inventory_equal = current_modes == [(name, module) for name, module, _ in flags]
        for _, module, flag in flags: module.training = flag
        # Autograd.grad never allocates parameter.grad. Clear an unexpected
        # forward-created gradient after recording the fail-closed violation.
        for parameter in model.parameters(): parameter.grad = None
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        cuda_scope_equal = torch.cuda.is_initialized() == cuda_initialized
        if cuda_initialized:
            cuda_scope_equal = cuda_scope_equal and torch.cuda.device_count() == len(cuda_rng)
            for i, state in cuda_rng.items(): torch.cuda.set_rng_state(state, i)
        rng_after = rng_hashes()
        modes_restored = mode_inventory_equal and all(module.training is flag for _, module, flag in flags)
        _need(cuda_scope_equal and rng_after == rng_before, 'RNG_RESTORE_OR_CUDA_SCOPE')
        _need(modes_restored and not grad_mutated and all(p.grad is None for p in model.parameters()), 'MODEL_MODES_OR_GRAD_MUTATION')
        _need(tensor_after == before, 'MODEL_NAMED_TENSOR_STATE_MUTATION')
    result['named_parameter_and_all_named_buffer_state_unchanged'] = True
    result['named_tensor_state_bookends'] = {'before_sha256': before, 'after_sha256': tensor_after}
    result['registered_module_modes_and_parameter_grads_restored_verified'] = True
    result['state_scope'] = 'all named parameters and all named buffers including nonpersistent; registered module training modes; parameter.grad; no full Python attribute-state claim'
    result['RNG_states_restored_verified'] = True
    result['RNG_state_bookends'] = {k: {'before_sha256': v, 'after_sha256': rng_after[k]} for k, v in rng_before.items()}
    result['RNG_scope'] = 'Python random, NumPy global, Torch CPU and every visible CUDA generator only if CUDA was already initialized; no fresh CUDA initialization permitted'
    return result


CONDITIONAL_DIRECTION_CONTROLS = ('linear_logistic', 'tcn', 'patch', 'frozen_probe', 'lightgbm_side')


def _direction_bound_arrays(packet, headers, names):
    for name in names:
        a = packet[name]; h = headers[name]
        _need(isinstance(a, np.ndarray) and list(a.shape) == h['shape']
            and a.dtype.str == h['dtype'] and metrics.digest(a) == h['sha256'],
            'CONDITIONAL_ARRAY:' + name)


def _direction_summary(values, quantiles=None):
    out = {'count': len(values), 'mean': float(values.mean()) if len(values) else None,
        'min': float(values.min()) if len(values) else None,
        'max': float(values.max()) if len(values) else None,
        'negative_count': int((values < 0).sum()), 'zero_count': int((values == 0).sum()),
        'positive_count': int((values > 0).sum())}
    if quantiles is not None:
        values_at = np.quantile(values, quantiles, method='linear') if len(values) else [None] * len(quantiles)
        out['quantiles'] = [{'probability': float(p), 'value': float(v) if v is not None else None}
                            for p,v in zip(quantiles, values_at)]
    return out


def _direction_weighted_summary(values, weights, quantiles):
    """Descriptive inverse F64 weighted ECDF; no interpolation or epsilon."""
    _need(values.shape == weights.shape and np.isfinite(values).all()
        and np.isfinite(weights).all() and np.all(weights > 0), 'CONDITIONAL_PATH_WEIGHTS')
    out = _direction_summary(values)
    if len(values):
        order = np.argsort(values, kind='stable'); ordered = values[order]
        cumulative = np.cumsum(weights[order], dtype=np.float64)
        indices = np.searchsorted(cumulative, np.asarray(quantiles) * cumulative[-1], side='left')
        values_at = ordered[indices]
        out['mean'] = float(np.dot(weights,values) / weights.sum())
    else:
        values_at = [None] * len(quantiles)
    out['quantiles'] = [{'probability': float(p), 'value': float(v) if v is not None else None}
                        for p,v in zip(quantiles,values_at)]
    return out


def _direction_prediction_metadata(name, outer):
    # Preserve the existing GBDT publication schema; other named functions use
    # the ordinary direct-output schema, without manufacturing legacy aliases.
    meta = outer['metadata'] if name == 'lightgbm_side' else outer
    return meta, meta['FIT_CLASS_PRIOR'] if name == 'lightgbm_side' else meta['fit_class_prior']



H1_PAIRED_MEAN_NAMES = tuple(
    field + '.H1.' + side + '.ATR' for side in ('UP', 'DOWN')
    for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'))
PAIRED_MEAN_STRATA = ('preference_UP', 'preference_DOWN',
    'valid_unresolved_tie_or_disagreement', 'primary_unavailable')


def _paired_mean_error(predicted, truth):
    error = predicted - truth
    return {'count': len(truth),
        'prediction_MSE': float(np.mean(error ** 2)) if len(truth) else None,
        'prediction_absolute_error_mean': float(np.mean(np.abs(error))) if len(truth) else None,
        'prediction_bias': float(error.mean()) if len(truth) else None}


def _paired_mean_correlation(x, y):
    if len(x) < 2:
        return None
    x = x - x.mean(); y = y - y.mean()
    xx, yy = np.dot(x, x), np.dot(y, y)
    return float(np.dot(x, y) / np.sqrt(xx * yy)) if xx > 0 and yy > 0 else None


def paired_h1_mean_diagnostic(*, predictions, prediction_metadata, prediction_array_headers,
        events, event_certificate, max_rows, provenance, fit_reference=None):
    """Pure original regression means, never logits/probabilities or a trade rule.

    Caller authenticates immutable parent/file bytes and historical array hashes.
    Every causal stratum uses forecasts only. Future masks select evaluation
    support only; the same six-coordinate support is used for every pair metric.
    Returned masks feed the existing genuine-direction path-strata readout.
    """
    from gx1.audit import native_m5_price_path_readout_v1 as readout
    keys = ('issue_ns', 'source_rows', 'regression', 'regression_prediction_valid')
    _need(set(predictions) == set(keys), 'PAIRED_MEAN_ORIGINAL_ARRAYS')
    _need(type(provenance) is dict and bool(provenance), 'PAIRED_MEAN_PROVENANCE')
    _direction_bound_arrays(predictions, prediction_array_headers, keys)
    issue, source_rows = predictions['issue_ns'], predictions['source_rows']; n = len(issue)
    readout._clock(issue, max_rows)
    _need(source_rows.dtype == np.int64 and source_rows.shape == (n,)
        and np.all(np.diff(source_rows) > 0), 'PAIRED_MEAN_SOURCE_AXIS')
    names = prediction_metadata['regression_names']
    _need(type(names) is list and len(names) == len(set(names)) == 35
        and all(name in names for name in H1_PAIRED_MEAN_NAMES), 'PAIRED_MEAN_NAMES')
    indices = [names.index(name) for name in H1_PAIRED_MEAN_NAMES]
    raw, raw_valid = predictions['regression'], predictions['regression_prediction_valid']
    _need(raw.dtype == np.float64 and raw_valid.dtype == np.bool_
        and raw.shape == raw_valid.shape == (n, 35), 'PAIRED_MEAN_RAW_F64')
    identity = prediction_metadata['identity']; population = identity['populations']['score']
    _need(identity['fold_id'] == event_certificate['fold_id'] == 'F1'
        and event_certificate['population_role'] == 'SCORE'
        and identity['target_contract_sha256'] == event_certificate['target_contract_sha256']
        and population['rows'] == event_certificate['rows'] == n
        and population['lower_ns'] == event_certificate['lower_ns']
        and population['upper_ns'] == event_certificate['upper_ns']
        and population['issue_ns_sha256'] == metrics.digest(issue)
        and population['source_rows_sha256'] == metrics.digest(source_rows), 'PAIRED_MEAN_IDENTITY')
    event_keys = ('issue_ns', 'source_rows', 'path_observed', 'scale_known',
        'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr', 'regression', 'regression_mask')
    _direction_bound_arrays(events, event_certificate['array_headers'], event_keys)
    _need(np.array_equal(events['issue_ns'], issue) and np.array_equal(events['source_rows'], source_rows),
        'PAIRED_MEAN_SAME_AXIS')
    for key in ('path_observed', 'scale_known'):
        _need(events[key].dtype == np.bool_ and events[key].shape == (n, 5), 'PAIRED_MEAN_PATH_MASK')
    fields = ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'); h = TIMEFRAMES.index('H1')
    for field in fields:
        _need(events[field + '_atr'].dtype == np.float64 and events[field + '_atr'].shape == (n, 5, 2),
            'PAIRED_MEAN_TRUTH_SHAPE')
    truth = np.column_stack([events[field + '_atr'][:, h, side]
        for side in range(2) for field in fields])
    truth_masks = (events['path_observed'][:, h] & events['scale_known'][:, h])[:, None] & np.isfinite(truth)
    valid = raw_valid[:, indices]; forecast = raw[:, indices]
    _need(np.all(valid == valid[:, :1]), 'PAIRED_MEAN_SIX_PREDICTION_MASKS')
    _need(np.all(truth_masks == truth_masks[:, :1]), 'PAIRED_MEAN_SIX_TRUTH_MASKS')
    _need(events['regression'].dtype == np.float64 and events['regression_mask'].dtype == np.bool_
        and events['regression'].shape == events['regression_mask'].shape == (n, 35), 'PAIRED_MEAN_GENERIC_TRUTH')
    _need(np.array_equal(events['regression_mask'][:, indices], truth_masks)
        and np.array_equal(events['regression'][:, indices], np.where(truth_masks, truth, np.nan), equal_nan=True),
        'PAIRED_MEAN_ORIGINAL_TARGET_IDENTITY')
    available, known = valid[:, 0], truth_masks[:, 0]
    _need(np.isfinite(forecast[available]).all(), 'PAIRED_MEAN_VALID_NONFINITE')
    delta = forecast[:, :3] - forecast[:, 3:]
    up = available & (delta[:, 0] > 0) & (delta[:, 2] < 0)
    down = available & (delta[:, 0] < 0) & (delta[:, 2] > 0)
    unresolved = available & ~(up | down)
    strata = dict(zip(PAIRED_MEAN_STRATA, (up, down, unresolved, ~available)))
    take = available & known
    fitted = None
    if fit_reference is not None:
        statuses = prediction_metadata['head_status']['regression']
        _need(len({x['name'] for x in statuses}) == len(statuses), 'PAIRED_MEAN_FIT_NAMES')
        statuses = {x['name']: x for x in statuses}
        means = fit_reference['means']
        _need(type(means) is dict and set(means) == set(H1_PAIRED_MEAN_NAMES)
            and fit_reference['fit_stats_sha256'] == identity['fit_stats_sha256']
            and type(fit_reference['provenance']) is dict and bool(fit_reference['provenance'])
            and identity['populations']['fit']['upper_ns'] <= int(issue.min())
            and all(np.isfinite(means[name]) and means[name] == statuses[name]['FIT_mean']
                and statuses[name]['status'] == 'SUPPORTED' for name in H1_PAIRED_MEAN_NAMES),
            'PAIRED_MEAN_FROZEN_FIT_REFERENCE')
        fitted = np.array([means[name] for name in H1_PAIRED_MEAN_NAMES], np.float64)
    pairs = {}
    for j, field in enumerate(fields):
        pred = delta[take, j]; actual = truth[take, j] - truth[take, j + 3]
        common_pred = (forecast[take, j] + forecast[take, j + 3]) / 2
        common_true = (truth[take, j] + truth[take, j + 3]) / 2
        nonzero = actual != 0
        pair = {**_paired_mean_error(pred, actual), 'Pearson_correlation': _paired_mean_correlation(pred, actual),
            'true_UP_minus_DOWN': _direction_summary(actual), 'forecast_UP_minus_DOWN': _direction_summary(pred),
            'true_difference_positive': int((actual > 0).sum()), 'true_difference_negative': int((actual < 0).sum()),
            'true_difference_zero_excluded_from_AUC': int((~nonzero).sum()),
            'true_difference_sign_ranking_AUC': metrics.exact_auc(pred[nonzero], actual[nonzero] > 0),
            'common_size_half_sum': {**_paired_mean_error(common_pred, common_true),
                'Pearson_correlation': _paired_mean_correlation(common_pred, common_true)}}
        if fitted is not None:
            fixed_delta = fitted[j] - fitted[j + 3]
            fixed = np.full(len(actual), fixed_delta, np.float64)
            fixed_error = _paired_mean_error(fixed, actual)
            pair['frozen_FIT_mean_pair_reference'] = {'UP_minus_DOWN': float(fixed_delta), **fixed_error,
                'true_difference_sign_ranking_AUC': metrics.exact_auc(fixed[nonzero], actual[nonzero] > 0)}
            pair['model_minus_frozen_FIT_mean_prediction_MSE'] = (pair['prediction_MSE'] - fixed_error['prediction_MSE']) if len(actual) else None
            common_fixed = np.full(len(actual), (fitted[j] + fitted[j + 3]) / 2, np.float64)
            common_error = _paired_mean_error(common_fixed, common_true)
            pair['common_size_half_sum']['frozen_FIT_mean_reference'] = common_error
            pair['common_size_half_sum']['model_minus_frozen_FIT_mean_prediction_MSE'] = (
                pair['common_size_half_sum']['prediction_MSE'] - common_error['prediction_MSE']) if len(actual) else None
        pairs[field] = pair
    tie = available & ((delta[:, 0] == 0) | (delta[:, 2] == 0))
    diagnostics = {'schema_version': 'gx1_paired_h1_mean_fixed_output_evidence_v1',
        'scope': 'F1 exposed SCORE development; forecast-only paired mean preference, not a trade or probability',
        'coordinate_names': list(H1_PAIRED_MEAN_NAMES), 'coordinate_indices': indices, 'units': 'issue_causal_H1_ATR',
        'full_issue_count': n, 'primary_available': int(available.sum()), 'primary_unavailable': int((~available).sum()),
        'true_six_coordinate_known': int(known.sum()), 'true_six_coordinate_UNKNOWN': int((~known).sum()),
        'pair_evaluation_known_valid': int(take.sum()), 'pair_evaluation': pairs,
        'resolved_preference_count': int((up | down).sum()), 'resolved_preference_full_axis_fraction': float((up | down).mean()),
        'unresolved_exact_MFE_or_upper_MAE_difference_tie': int(tie.sum()),
        'unresolved_strict_vector_disagreement': int((unresolved & ~tie).sum()),
        'strata': {key: {'issues': int(mask.sum()), 'true_fullpath_known': int((mask & known).sum()),
            'true_fullpath_UNKNOWN': int((mask & ~known).sum()), 'mask_sha256': metrics.digest(mask)} for key, mask in strata.items()},
        'forecast_geometry_descriptive_only': {
            'available_with_negative_lower_MAE': int((available & ((forecast[:, 1] < 0) | (forecast[:, 4] < 0))).sum()),
            'available_with_upper_below_lower_MAE': int((available & ((forecast[:, 2] < forecast[:, 1]) | (forecast[:, 5] < forecast[:, 4]))).sum()),
            'geometry_used_as_preference_filter': False},
        'preference_rule': 'UP: predicted MFE_UP>MFE_DOWN and upper_MAE_UP<upper_MAE_DOWN; DOWN: both strict inequalities reversed; otherwise unresolved/unavailable',
        'ranking_convention': 'UP-minus-DOWN forecast ranks strictly positive versus strictly negative true differences; true zero excluded, forecast ties get half credit; missing class yields UNKNOWN',
        'correlation_convention': 'Pearson on identical known-valid six-coordinate cohort; fewer than two or zero variance yields UNKNOWN',
        'chosen_direction_reference': {'preference_UP': 'always_UP_same_issues', 'preference_DOWN': 'always_DOWN_same_issues'},
        'frozen_FIT_mean_reference': fit_reference,
        'frozen_FIT_mean_preference': (None if fitted is None else
            'UP' if fitted[0] > fitted[3] and fitted[2] < fitted[5] else
            'DOWN' if fitted[0] < fitted[3] and fitted[2] > fitted[5] else 'unresolved'),
        'provenance': provenance, 'prediction_identity_sha256': _sha(identity),
        'prediction_array_headers': {key: prediction_array_headers[key] for key in keys},
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(source_rows),
        'six_coordinate_true_mask_sha256': metrics.digest(known), 'six_coordinate_prediction_mask_sha256': metrics.digest(available),
        'limits': ['No fit, inference, scalar utility, action threshold, entry, patience or capture claim',
            'Pair/common-size error gains alone do not prove independent directional information or low realized adverse excursion',
            'UP and DOWN preference paths must use the genuine-direction readout on the identical causal issue cohorts',
            'No pooled chosen-path quantile or group-weighted result can be reconstructed from separate class summaries',
            'Known first-cause and associated-episode weighting remains hindsight descriptive; no causal entry filter'],
        'model_fits': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'economic_edge_proven': False, 'trading_authority': False}
    return strata, diagnostics

def review_conditional_direction_outputs(*, targets, target_certificate, task_contract, fit_prior,
        predictions, prediction_metadata, fit_aggregates, events, event_certificate, episode_context,
        max_rows, max_legs, causal_strata=None, causal_strata_metadata=None,
        model_names=CONDITIONAL_DIRECTION_CONTROLS, path_summary_quantiles=None,
        h1_path_by_causal_strata=False):
    """Supplied, bound SCORE packets only; no IO, model inference, fit or selection.

    Named direct H1/q90 functions retain the entire issue axis. First-cause scoring
    stays conditional on the original known-side mask. All-five-TF path readouts
    use each model's issued non-tie sign on ALL valid issues, never the known-side
    event cohort. A close-leg association does not turn own-hit P into episode P.
    Caller authenticates immutable file bytes, parent ancestry and optional causal
    strata; this function verifies consumed arrays against their bound headers.
    Optional path quantiles are descriptive; H1 group weights never choose an
    issue or invent an episode entry. H1 paths within supplied causal strata
    require an explicit opt-in; no model or outcome-derived stratum is created
    here. Defaults preserve the original output.
    """
    _need(type(h1_path_by_causal_strata) is bool, 'CONDITIONAL_H1_PATH_STRATA_REQUEST')
    _need(type(model_names) in (list,tuple) and len(model_names) > 0
        and all(type(name) is str and name for name in model_names)
        and len(set(model_names)) == len(model_names), 'CONDITIONAL_MODEL_NAMES')
    _need(set(predictions) == set(prediction_metadata) == set(fit_aggregates) == set(model_names),
        'CONDITIONAL_DECLARED_MODELS')
    _need(path_summary_quantiles is None or type(path_summary_quantiles) in (list,tuple)
        and len(path_summary_quantiles) > 0
        and all(type(p) in (int,float) and np.isfinite(p) and 0 <= p <= 1 for p in path_summary_quantiles)
        and all(a < b for a,b in zip(path_summary_quantiles,path_summary_quantiles[1:])),
        'CONDITIONAL_PATH_SUMMARY_QUANTILES')
    from gx1.audit import native_m5_price_path_episode_v1 as episode
    from gx1.audit import native_m5_price_path_readout_v1 as readout
    import pandas as pd
    from gx1.time.session_detector import get_session_id_vectorized, SESSION_ID_INV
    head = 'first_cause.H1.q90.UP_given_first_any_event'
    _need(task_contract['head_name'] == head and task_contract['supervised_timeframe'] == 'H1'
        and task_contract['quantile'] == 'q90' and task_contract['binary_classes'] == {'0': 'DOWN', '1': 'UP'}
        and task_contract['input_timeframes'] == list(TIMEFRAMES)
        and task_contract['contract_sha256'] == _sha({k:v for k,v in task_contract.items() if k != 'contract_sha256'}),
        'CONDITIONAL_TASK_CONTRACT')
    _need(fit_prior['contract_sha256'] == _sha({k:v for k,v in fit_prior.items() if k != 'contract_sha256'})
        and fit_prior['both_classes_known'] is True and fit_prior['epsilon_used'] is False
        and fit_prior['statistical_class_prior_fit_populations'] == 1
        and fit_prior['FIT_known'] == fit_prior['FIT_UP_positive'] + fit_prior['FIT_DOWN_negative']
        and fit_prior['positive_probability'] == fit_prior['FIT_UP_positive'] / fit_prior['FIT_known']
        and 0 < fit_prior['positive_probability'] < 1, 'CONDITIONAL_FROZEN_PRIOR')
    for key in ('task_contract', 'model_schema'):
        _need(target_certificate[key] == fit_prior[key], 'CONDITIONAL_PRIOR_BINDING:' + key)
    _, first_prior_ref = _direction_prediction_metadata(model_names[0], prediction_metadata[model_names[0]])
    _need(target_certificate['fit_class_prior'] == first_prior_ref
        and target_certificate['population_role'] == event_certificate['population_role'] == 'SCORE'
        and target_certificate['fold_id'] == event_certificate['fold_id'] == 'F1'
        and target_certificate['source_event_arrays'] == event_certificate['arrays']
        and target_certificate['levels'] == event_certificate['levels'] == task_contract['source_FIT_levels']
        and target_certificate['source_dataset'] == event_certificate['source_dataset']
        and target_certificate['upper_ns'] == event_certificate['upper_ns'], 'CONDITIONAL_PARENT_BINDINGS')
    keys = ('issue_ns', 'source_rows', 'event', 'event_mask', 'event_available_ns')
    _direction_bound_arrays(targets, target_certificate['array_headers'], keys)
    issue, source_rows = targets['issue_ns'], targets['source_rows']; n = len(issue)
    readout._clock(issue, max_rows)
    _need(n == target_certificate['rows'] == event_certificate['rows']
        and source_rows.dtype == np.int64 and source_rows.shape == (n,)
        and np.all(np.diff(source_rows) > 0), 'CONDITIONAL_FULL_AXIS')
    shape = (n, 1)
    y, known, available = (targets[k] for k in ('event', 'event_mask', 'event_available_ns'))
    _need(y.shape == known.shape == available.shape == shape and y.dtype == known.dtype == np.bool_
        and available.dtype == np.int64 and np.all(available[~known] == -1)
        and np.all(available[known] > np.broadcast_to(issue[:,None], shape)[known])
        and np.all(available[known] < target_certificate['upper_ns'])
        and fit_prior['fit_cutoff_ns'] <= int(issue.min()), 'CONDITIONAL_KNOWN_MASK')
    y, known = y[:,0], known[:,0]
    reasons = ('same_bar_both_SIDE_UNKNOWN', 'no_first_any_event_fullpath_conditional_SIDE_undefined',
        'no_first_any_event_censored_prefix_UNKNOWN', 'no_risk_or_ineligible_no_ledger_row')
    coverage = target_certificate['coverage']
    _need(coverage['rows'] == n and coverage['known_first_cause'] == int(known.sum())
        and coverage['UP_positive'] == int((known & y).sum())
        and coverage['DOWN_negative'] == int((known & ~y).sum())
        and coverage['UNKNOWN_total'] == int((~known).sum())
        and sum(coverage[k] for k in reasons) == int((~known).sum()), 'CONDITIONAL_UNKNOWN_ACCOUNTING')
    event_keys = ('issue_ns','source_rows','endpoint_ns','path_mature','path_observed','terminal_observed',
        'scale_known','terminal_move_bps','terminal_move_atr','mfe_bps','mfe_atr',
        'pre_mfe_mae_lower_bps','pre_mfe_mae_upper_bps','pre_mfe_mae_lower_atr','pre_mfe_mae_upper_atr',
        'path_event_hit','path_event_hit_known','path_event_first_hit_bar_known',
        'path_event_first_hit_interval_lower_ns','path_event_first_hit_interval_upper_ns',
        'path_event_first_observed_hit_source_row','path_event_event_available_ns')
    _direction_bound_arrays(events, event_certificate['array_headers'], event_keys)
    _need(np.array_equal(issue, events['issue_ns']) and np.array_equal(source_rows, events['source_rows']),
        'CONDITIONAL_EVENT_SAME_AXIS')
    h = TIMEFRAMES.index('H1'); q = 3; selected_side = np.where(y, 0, 1); rows = np.arange(n)
    def cause(field): return events['path_event_' + field][rows,h,selected_side,q]
    lo, hi, hit_rows = (cause(k) for k in ('first_hit_interval_lower_ns','first_hit_interval_upper_ns','first_observed_hit_source_row'))
    _need(np.all(cause('hit')[known] & cause('hit_known')[known] & cause('first_hit_bar_known')[known])
        and np.array_equal(cause('event_available_ns')[known], available[:,0][known])
        and np.all(lo[known] >= issue[known]) and np.all(hi[known] - lo[known] == TICK_NS)
        and np.all(hi[known] < target_certificate['upper_ns'])
        and np.all(hit_rows[known] > source_rows[known]), 'CONDITIONAL_FIRST_HIT_PROVENANCE')
    legs = episode._validated_legs(episode_context, max_legs)
    _need(episode_context['identity']['fold_id'] == 'F1'
        and episode_context['identity']['population_role'] == 'SCORE'
        and episode_context['identity']['read_end_exclusive_ns'] == target_certificate['upper_ns'],
        'CONDITIONAL_EPISODE_IDENTITY')
    ids = np.flatnonzero((legs['scale'] == h) & (legs['status'] == 0))
    ids = ids[np.argsort(legs['origin_ns'][ids], kind='stable')]
    _need(not len(ids) or np.all(legs['extreme_ns'][ids[:-1]] <= legs['origin_ns'][ids[1:]]),
        'CONDITIONAL_EPISODE_NONOVERLAP')
    assigned = np.full(n, -1, np.int64)
    if len(ids):
        at = np.searchsorted(legs['origin_ns'][ids], lo, side='right') - 1
        chosen = ids[np.maximum(at,0)]
        inside = known & (at >= 0) & (hi <= legs['extreme_ns'][chosen])
        _need(np.all((hit_rows[inside] > legs['origin_row'][chosen[inside]])
            & (hit_rows[inside] <= legs['extreme_row'][chosen[inside]])), 'CONDITIONAL_EPISODE_ROW_JOIN')
        assigned[inside] = chosen[inside]
    associated_rows = np.flatnonzero(assigned >= 0)
    order = associated_rows[np.argsort(assigned[associated_rows], kind='stable')]
    groups, starts, counts = np.unique(assigned[order], return_index=True, return_counts=True)
    assigned_groups = {int(k):order[start:start+count] for k,start,count in zip(groups,starts,counts)}
    causal_strata = {} if causal_strata is None else causal_strata
    _need(type(causal_strata) is dict and all(type(k) is str and k and isinstance(v,np.ndarray)
        and v.shape == (n,) and v.dtype == np.bool_ for k,v in causal_strata.items()), 'CONDITIONAL_CAUSAL_STRATA')
    _need(not causal_strata or type(causal_strata_metadata) is dict and bool(causal_strata_metadata),
        'CONDITIONAL_CAUSAL_STRATA_PROVENANCE')
    _need(not h1_path_by_causal_strata or bool(causal_strata) and path_summary_quantiles is not None,
        'CONDITIONAL_H1_PATH_STRATA_DECLARATION')
    dt = issue.astype('datetime64[ns]'); months = dt.astype('datetime64[M]')
    days = dt.astype('datetime64[D]').astype(np.int64); weeks = (days + 3) // 7
    sessions = np.asarray(get_session_id_vectorized(pd.to_datetime(issue,utc=True)),np.int64)
    p0 = fit_prior['positive_probability']; prior_z = np.log(p0) - np.log1p(-p0)
    baseline_loss = np.logaddexp(0., np.where(y,-prior_z,prior_z)); baseline_brier = (p0-y)**2
    def weights_by_group(groups):
        _, inverse, counts = np.unique(groups,return_inverse=True,return_counts=True)
        return 1. / counts[inverse] / len(counts) if len(counts) else np.empty(0)
    def score(z, valid, take):
        selected = take & known & valid; yy, zz = y[selected], z[selected]
        pp = np.exp(-np.logaddexp(0.,-zz)); loss = np.logaddexp(0.,np.where(yy,-zz,zz)); brier = (pp-yy)**2
        dloss, dbrier = loss-baseline_loss[selected], brier-baseline_brier[selected]
        out = {'issues':int(take.sum()),'known_side':int((take&known).sum()),'unknown_side':int((take&~known).sum()),
            'prediction_valid':int((take&valid).sum()),'scored_known_valid':len(yy),
            'truth_UP':int(yy.sum()),'truth_DOWN':int((~yy).sum()),
            'predicted_UP':int((zz>0).sum()),'predicted_DOWN':int((zz<0).sum()),'logit_zero_ties':int((zz==0).sum()),
            'AUC':metrics.exact_auc(zz,yy),'NLL':float(loss.mean()) if len(yy) else None,
            'Brier':float(brier.mean()) if len(yy) else None,
            'prior_NLL':float(baseline_loss[selected].mean()) if len(yy) else None,
            'prior_Brier':float(baseline_brier[selected].mean()) if len(yy) else None,
            'model_minus_prior_NLL':float(dloss.mean()) if len(yy) else None,
            'model_minus_prior_Brier':float(dbrier.mean()) if len(yy) else None,
            'probability_UP':_direction_summary(pp)}
        first_hit_weights=weights_by_group(hit_rows[selected])
        out['equal_first_hit_row']={'issues':len(yy),'unique_first_hit_rows':len(np.unique(hit_rows[selected])),
            'model_minus_prior_NLL':float(np.dot(first_hit_weights,dloss)) if len(yy) else None,
            'model_minus_prior_Brier':float(np.dot(first_hit_weights,dbrier)) if len(yy) else None,
            'scope':'same full scored cohort; descriptive native-row grouping, not independent identical events'}
        attached = selected & (assigned>=0)
        if attached.any():
            w=weights_by_group(assigned[attached]); p=np.exp(-np.logaddexp(0.,-z[attached]))
            l=np.logaddexp(0.,np.where(y[attached],-z[attached],z[attached]))
            out['associated_same_issue_unweighted']={'issues':int(attached.sum()),'episodes':len(np.unique(assigned[attached])),
                'model_minus_prior_NLL':float((l-baseline_loss[attached]).mean()),
                'model_minus_prior_Brier':float(((p-y[attached])**2-baseline_brier[attached]).mean())}
            out['equal_associated_episode']={'issues':int(attached.sum()),'episodes':len(np.unique(assigned[attached])),
                'model_minus_prior_NLL':float(np.dot(w,l-baseline_loss[attached])),
                'model_minus_prior_Brier':float(np.dot(w,(p-y[attached])**2-baseline_brier[attached]))}
        else:
            out['associated_same_issue_unweighted']={'issues':0,'episodes':0,'model_minus_prior_NLL':None,'model_minus_prior_Brier':None}
            out['equal_associated_episode']={'issues':0,'episodes':0,'model_minus_prior_NLL':None,'model_minus_prior_Brier':None}
        return out
    def path_weighting(selected, vals, group_ids):
        count = int(selected.sum())
        uniform = np.ones(count,np.float64)
        equal_group = weights_by_group(group_ids[selected])
        return {'issues': count, 'unique_first_hit_rows': len(np.unique(hit_rows[selected])),
            'associated_episodes': len(np.unique(assigned[selected & (assigned>=0)])),
            'unweighted': {k:_direction_weighted_summary(a[selected],uniform,path_summary_quantiles)
                           for k,a in vals.items()},
            'equal_group': {k:_direction_weighted_summary(a[selected],equal_group,path_summary_quantiles)
                            for k,a in vals.items()}}
    def path_population(sign_mask, observed, termknown, vals, signed):
        return {'issued_non_tie_issues':int(sign_mask.sum()),'path_observed':int(observed.sum()),
            'path_unknown_or_scale_unavailable':int((sign_mask&~observed).sum()),
            **{k:_direction_summary(a[observed],quantiles=path_summary_quantiles) for k,a in vals.items()},
            'terminal_observed':int(termknown.sum()),'signed_terminal':_direction_summary(signed[termknown])}
    def h1_path_weighting(sign_mask, observed, vals):
        selected=known&observed; attached=selected&(assigned>=0)
        return {'valid_non_tie_issues':int(sign_mask.sum()),
            'known_first_cause_issues':int((known&sign_mask).sum()),
            'unknown_side_or_no_event_issues':int((~known&sign_mask).sum()),
            'known_side_path_unknown_or_scale_unavailable':int((known&sign_mask&~observed).sum()),
            'known_path_unassociated_issues':int((selected&(assigned<0)).sum()),
            'same_known_path_cohort':path_weighting(selected,vals,hit_rows),
            'same_associated_path_cohort':path_weighting(attached,vals,assigned),
            'equal_group_owners':{'same_known_path_cohort':'first native hit row',
                                  'same_associated_path_cohort':'associated complete H1 episode'}}
    reports={}
    for name in model_names:
        packet=predictions[name]
        meta,prior_ref=_direction_prediction_metadata(name,prediction_metadata[name])
        _need(meta['task_contract']==target_certificate['task_contract']
            and prior_ref==target_certificate['fit_class_prior'] and meta['model_schema']==target_certificate['model_schema'],
            'CONDITIONAL_MODEL_TASK:'+name)
        _direction_bound_arrays(packet,meta['array_headers'],('issue_ns','source_rows','conditional_side_logits','conditional_side_prediction_valid'))
        z,valid=packet['conditional_side_logits'],packet['conditional_side_prediction_valid']
        _need(np.array_equal(packet['issue_ns'],issue) and np.array_equal(packet['source_rows'],source_rows)
            and z.shape==valid.shape==shape and z.dtype in (np.dtype('float32'),np.dtype('float64')) and valid.dtype==np.bool_
            and np.isfinite(z[valid]).all(), 'CONDITIONAL_MODEL_AXIS:'+name)
        # Authenticate the original dtype and bytes above, then accumulate proper
        # scores in F64. This does not recast the supplied model artifact.
        z,valid=z[:,0].astype(np.float64,copy=False),valid[:,0]; all_rows=np.ones(n,bool); sign_known=valid&(z!=0)
        output={'pooled':score(z,valid,all_rows),
            'per_UTC_month':{str(m):score(z,valid,months==m) for m in np.unique(months)},
            'per_UTC_week_start':{str(np.datetime64(int(w*7-3),'D')):score(z,valid,weeks==w) for w in np.unique(weeks)},
            'per_session':{label:score(z,valid,sessions==k) for k,label in SESSION_ID_INV.items()},
            'causal_strata':{k:score(z,valid,v) for k,v in causal_strata.items()},
            'FIT_aggregate_only':fit_aggregates[name], 'FIT_row_predictions_used':False,
            'all_issue_sign_counts':{'UP':int((valid&(z>0)).sum()),'DOWN':int((valid&(z<0)).sum()),
                'tie_unresolved':int((valid&(z==0)).sum()),'prediction_unavailable':int((~valid).sum())}}
        known_valid=known&valid
        delta=np.logaddexp(0.,np.where(y[known_valid],-z[known_valid],z[known_valid]))-baseline_loss[known_valid]
        wb=[]
        for w in np.unique(weeks[known_valid]):
            keep=weeks[known_valid]!=w
            if keep.any():wb.append(float(delta[keep].mean()))
        output['leave_one_UTC_week_out_NLL_delta']={'min':min(wb) if wb else None,'max':max(wb) if wb else None,
            'weeks':len(wb),'scope':'deterministic deletion sensitivity; no CI, independence or significance claim'}
        output['all_issue_path_outcomes']={}
        if path_summary_quantiles is not None:
            output['H1_descriptive_path_weighting']={
                'scope':'hindsight known-first-cause full-path cohorts only; no causal filter, best-issue selection, entry or capture claim',
                'quantile_convention':'inverse F64 weighted ECDF; lowest observed value at cumulative weight >= probability; q0 min/q1 max; no interpolation/epsilon',
                'pooled_path_quantile_convention':'linear sample quantiles on the separate full valid non-tie issue cohort',
                'references':{}}
        if h1_path_by_causal_strata:
            output['H1_path_by_causal_strata']={stratum:{
                'issues':int(take.sum()),
                'all_issue_sign_counts':{'UP':int((take&valid&(z>0)).sum()),'DOWN':int((take&valid&(z<0)).sum()),
                    'tie_unresolved':int((take&valid&(z==0)).sum()),'prediction_unavailable':int((take&~valid).sum())},
                'scope':'supplied causal stratum; all valid non-tie issue paths; known-first-cause/associated weighting is hindsight descriptive only, never a causal filter, issue selection, entry or capture rule',
                'quantile_conventions':{key:output['H1_descriptive_path_weighting'][key] for key in
                    ('quantile_convention','pooled_path_quantile_convention')},
                'path_outcomes':{},'descriptive_path_weighting':{}} for stratum,take in causal_strata.items()}
        for j,tf in enumerate(TIMEFRAMES):
            endpoint=events['endpoint_ns'][:,j]
            path=events['path_observed'][:,j]; terminal=events['terminal_observed'][:,j]
            _need(path.dtype==terminal.dtype==np.bool_ and np.all(~path|events['path_mature'][:,j])
                and np.all(endpoint[path|terminal]>issue[path|terminal])
                and np.all(endpoint[path|terminal]<target_certificate['upper_ns']), 'CONDITIONAL_PATH_MATURITY:'+tf)
            tfout={}
            for label,which in [('issued_sign',np.where(z>0,0,1)),('opposite_issued_sign',np.where(z>0,1,0)),
                    ('always_UP_same_issues',np.zeros(n,np.int64)),('always_DOWN_same_issues',np.ones(n,np.int64))]:
                sideout={}
                for unit in ('bps','atr'):
                    observed=sign_known&path
                    if unit=='atr':observed &= events['scale_known'][:,j]
                    vals={k:events[k+'_'+unit][rows,j,which] for k in ('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper')}
                    _need(all(np.isfinite(a[observed]).all() for a in vals.values())
                        and np.all(vals['pre_mfe_mae_lower'][observed]>=0)
                        and np.all(vals['pre_mfe_mae_upper'][observed]>=vals['pre_mfe_mae_lower'][observed]),
                        'CONDITIONAL_PATH_DOMAIN:'+tf+unit)
                    termknown=sign_known&terminal
                    if unit=='atr':termknown &= events['scale_known'][:,j]
                    signed=events['terminal_move_'+unit][:,j]*np.where(which==0,1.,-1.)
                    _need(np.isfinite(signed[termknown]).all(),'CONDITIONAL_TERMINAL_DOMAIN')
                    sideout[unit]={**path_population(sign_known,observed,termknown,vals,signed),
                        'per_UTC_month':{str(m):{'path_observed':int((observed&(months==m)).sum()),
                            **{k+'_mean':float(a[observed&(months==m)].mean()) if (observed&(months==m)).any() else None for k,a in vals.items()},
                            'terminal_observed':int((termknown&(months==m)).sum()),
                            'signed_terminal_mean':float(signed[termknown&(months==m)].mean()) if (termknown&(months==m)).any() else None}
                            for m in np.unique(months)}}
                    if path_summary_quantiles is not None and tf=='H1':
                        reference=output['H1_descriptive_path_weighting']['references'].setdefault(label,{})
                        reference[unit]=h1_path_weighting(sign_known,observed,vals)
                    if h1_path_by_causal_strata and tf=='H1':
                        for stratum,take in causal_strata.items():
                            report=output['H1_path_by_causal_strata'][stratum]
                            sign_mask=sign_known&take; path_mask=observed&take
                            report['path_outcomes'].setdefault(label,{})[unit]=path_population(
                                sign_mask,path_mask,termknown&take,vals,signed)
                            report['descriptive_path_weighting'].setdefault(label,{})[unit]=h1_path_weighting(
                                sign_mask,path_mask,vals)
                tfout[label]=sideout
            output['all_issue_path_outcomes'][tf]=tfout
        perleg=[]
        for leg_id in ids:
            at=assigned_groups.get(int(leg_id),np.empty(0,np.int64)); valid_at=at[sign_known[at]]
            before=issue[valid_at]<legs['origin_ns'][leg_id]
            perleg.append({'episode_id':legs['episode_id'][leg_id].decode(),'assigned_known_cause_issues':len(at),
                'issued_non_tie_before_origin':int(before.sum()),'issued_non_tie_at_or_after_origin':int((~before).sum()),
                'first_issue_lead_to_origin_ns':int(legs['origin_ns'][leg_id]-issue[valid_at].min()) if len(valid_at) else None,
                'cause_UP':int(y[at].sum()),'cause_DOWN':int((~y[at]).sum()),
                'issued_sign_agrees_close_leg_direction':int(((z[valid_at]>0)==(legs['direction'][leg_id]==1)).sum())})
        output['all_complete_H1_episodes']=perleg; reports[name]=output
    hits=hit_rows[known]
    _,counts=np.unique(hits,return_counts=True)
    return {'schema_version':'gx1_conditional_direction_fixed_output_evidence_v1',
        'scope':'F1 exposed SCORE development; conditional H1q90 SIDE plus descriptive all-issue 5TF price paths',
        'difference_sign':'model_minus_frozen_FIT_prior; negative proper delta is descriptively better',
        'known_issue_count':int(known.sum()),'full_issue_count':n,'unknown_issue_count':int((~known).sum()),
        'unknown_reasons_aggregate':{k:coverage[k] for k in reasons},
        'unknown_reason_strata_available':False,
        'first_hit_overlap':{'unique_native_first_hit_rows':len(counts),'repeated_issue_rows':int(len(hits)-len(counts)),
            'max_issues_per_first_hit_row':int(counts.max()) if len(counts) else 0,
            'lead_lower_ns':_direction_summary((lo-issue)[known]),'lead_upper_ns':_direction_summary((hi-issue)[known])},
        'episode_support':{'all_complete_H1_episodes':len(ids),'associated_known_cause_issues':int((assigned>=0).sum()),
            'unassociated_known_cause_issues':int((known&(assigned<0)).sum()),
            'H1_censored_fragments':int(((legs['scale']==h)&(legs['status']!=0)).sum())},
        'models':reports,'causal_strata_metadata':causal_strata_metadata,
        'causal_strata_hashes':{k:metrics.digest(v) for k,v in causal_strata.items()},
        'target_contract_sha256':task_contract['contract_sha256'],'FIT_prior_contract_sha256':fit_prior['contract_sha256'],
        'episode_contract_sha256':episode_context['contract']['contract_sha256'],
        'issue_ns_sha256':metrics.digest(issue),'source_rows_sha256':metrics.digest(source_rows),
        'limits':['No model/checkpoint/threshold winner or fit selected','No row-level FIT analysis',
            'Known first-cause cases are not unconditional direction or event probability',
            'Episode association and equal weights are descriptive; repeated issues are not IID events',
            'All-issue path quantities are future research outcomes, not Entry-Q, fills or net profit',
            'All-five-TF use of the conditional H1 head is descriptive extrapolation, not unconditional direction probability',
            'Issued/opposite/always-UP/always-DOWN paths share the identical valid non-tie issue population',
            'Signed MFE and preMFE-MAE interval retained; no guessed same-bar extrema order',
            'Unresolved historical daily calendar/censoring; no unconditional calibration claim'],
        'model_fits':0,'NN_forwards':0,'optimizer_updates':0,'economic_edge_proven':False,'trading_authority':False}


# Own mean SCORE projection and fixed-output evidence; no FIT relabel or refit.
RELATIVE_PATH_SCORE_SCHEMA = 'gx1_native_m5_relative_path_score_v1'


def project_relative_path_score_targets(*, source_arrays, source_certificate, source_certificate_ref,
        source_schema, source_schema_ref, fit_task_contract, fit_target_certificate, fit_statistics,
        max_rows, expected_known_rows):
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.audit import native_m5_price_path_readout_v1 as readout
    task, fit_cert, stats, _ = owner._relative_path_model_data(fit_task_contract, fit_target_certificate, fit_statistics)
    schema = owner._sealed(source_schema, 'RELATIVE_SCORE_ORIGINAL_SCHEMA_HASH')
    cert = source_certificate
    cert_ref, schema_ref = map(readout._ref, (source_certificate_ref, source_schema_ref))
    arrays_ref = readout._ref(cert['arrays'])
    _need(cert['fold_id'] == schema['fold_id'] == 'F1' and cert['population_role'] == 'SCORE'
        and cert['M1_used'] is False and cert['TEST_rows'] == 0
        and schema['timeframes'] == list(TIMEFRAMES) and schema['side_order'] == ['UP', 'DOWN']
        and schema['model_input'] is False and schema['unknown_float'] == 'NaN_with_false_mask'
        and cert['model_schema'] == schema_ref == task['source_schema']
        and cert['target_contract_sha256'] == schema['contract_sha256'] == task['original_target_contract_sha256'],
        'RELATIVE_SCORE_ORIGINAL_IDENTITY')
    _need(type(cert['lower_ns']) is int and type(cert['upper_ns']) is int
        and task['fit_cutoff_ns'] <= cert['lower_ns'] < cert['upper_ns']
        and cert['lower_ns'] % TICK_NS == cert['upper_ns'] % TICK_NS == 0
        and type(cert['rows']) is int and type(expected_known_rows) is int
        and 0 <= expected_known_rows <= cert['rows'], 'RELATIVE_SCORE_POPULATION')
    names, coordinates = schema['regression_names'], schema['regression']
    _need(len(names) == len(set(names)) == len(coordinates) == 35 and names == [c['name'] for c in coordinates]
        and all({'column': c['column'], **coordinates[c['column']]} == c for c in task['source_coordinates']),
        'RELATIVE_SCORE_SOURCE_COORDINATES')
    issue, rows = source_arrays['issue_ns'], source_arrays['source_rows']; readout._clock(issue, max_rows)
    n = len(issue)
    _need(n == cert['rows'] and rows.dtype == np.int64 and rows.shape == (n,)
        and np.all(rows >= 0) and np.all(np.diff(rows) > 0)
        and np.all(issue >= cert['lower_ns']) and np.all(issue < cert['upper_ns'])
        and np.all(issue <= np.iinfo(np.int64).max - 12 * TICK_NS)
        and metrics.digest(issue) == cert['issue_ns_sha256'] and metrics.digest(rows) == cert['source_rows_sha256'],
        'RELATIVE_SCORE_AXES')
    owner._relative_path_bound_arrays(source_arrays, cert['array_headers'], owner.RELATIVE_PATH_SOURCE_KEYS)
    for key in ('path_observed', 'path_mature', 'scale_known'):
        _need(source_arrays[key].dtype == np.bool_ and source_arrays[key].shape == (n, 5), 'RELATIVE_SCORE_PATH_MASK')
    endpoint = source_arrays['endpoint_ns']
    _need(endpoint.dtype == np.int64 and endpoint.shape == (n, 5)
        and np.array_equal(endpoint[:, 2], issue + 12 * TICK_NS), 'RELATIVE_SCORE_ENDPOINT_CLOCK')
    regression, mask, available = (source_arrays[k] for k in ('regression', 'regression_mask', 'regression_available_ns'))
    _need(regression.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
        and regression.shape == mask.shape == available.shape == (n, 35), 'RELATIVE_SCORE_GENERIC_AXES')
    direct = []
    for c in task['source_coordinates']:
        a = source_arrays[c['field']]
        _need(a.dtype == np.float64 and a.shape == (n, 5, 2), 'RELATIVE_SCORE_DIRECT_AXES')
        direct.append(a[:, 2, c['index'][1]])
    direct = np.column_stack(direct)
    known6 = (source_arrays['path_observed'][:, 2] & source_arrays['scale_known'][:, 2])[:, None] & np.isfinite(direct)
    indices = [c['column'] for c in task['source_coordinates']]; known = known6[:, 0]
    _need(np.all(known6 == known6[:, :1]) and np.array_equal(mask[:, indices], known6)
        and np.array_equal(regression[:, indices], np.where(known6, direct, np.nan), equal_nan=True)
        and np.array_equal(available[:, indices], np.where(known6, endpoint[:, 2, None], -1)), 'RELATIVE_SCORE_SIX_IDENTITY')
    _need(int(known.sum()) == expected_known_rows
        and np.all(~source_arrays['path_observed'][:, 2] | source_arrays['path_mature'][:, 2])
        and np.all(endpoint[known, 2] < cert['upper_ns'])
        and np.all(direct[known][:, [1, 4]] >= 0)
        and np.all(direct[known][:, [2, 5]] >= direct[known][:, [1, 4]]), 'RELATIVE_SCORE_KNOWN_DOMAIN_MATURITY')
    values = np.full((n, 2), np.nan, np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        values[known] = direct[known][:, [0, 2]] - direct[known][:, [3, 5]]
    _need(np.isfinite(values[known]).all(), 'RELATIVE_SCORE_FINITE_CONTRAST')
    target_mask = np.repeat(known[:, None], 2, axis=1); active = np.flatnonzero(known).astype(np.int64)
    targets = {'issue_ns': issue.copy(), 'source_rows': rows.copy(), 'contrast_atr': values,
        'contrast_mask': target_mask, 'contrast_available_ns': np.where(target_mask, endpoint[:, 2, None], -1)}
    value = {'schema_version': RELATIVE_PATH_SCORE_SCHEMA + '_target_certificate', 'fold_id': 'F1', 'population_role': 'SCORE',
        'target_names': list(owner.RELATIVE_PATH_TARGET_NAMES), 'target_unit': task['target_unit'],
        'fit_task_contract_sha256': task['contract_sha256'], 'fit_target_certificate_sha256': fit_cert['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'original_target_contract_sha256': schema['contract_sha256'], 'source_arrays': arrays_ref,
        'source_certificate': cert_ref, 'source_schema': schema_ref, 'source_certificate_semantic_sha256': _sha(cert),
        'source_coordinates': task['source_coordinates'], 'rows': n, 'known_rows': len(active), 'unknown_rows': n - len(active),
        'lower_ns': cert['lower_ns'], 'upper_ns': cert['upper_ns'], 'issue_ns_sha256': metrics.digest(issue),
        'source_rows_sha256': metrics.digest(rows), 'common_known_mask_sha256': metrics.digest(known),
        'active_SCORE_rows_sha256': metrics.digest(active), 'array_headers': owner._relative_path_headers(targets),
        'unknown': task['unknown'], 'target_statistics_fits': 0, 'input_normalization_refit': False,
        'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'M1_used': False, 'TEST_rows': 0}
    return targets, _seal(value)


def review_relative_path_mean_outputs(*, predictions, prediction_array_headers, model_contract,
        targets, target_certificate, fit_task_contract, fit_target_certificate, fit_statistics,
        primary_predictions, primary_prediction_metadata, primary_prediction_array_headers, max_rows, provenance):
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.audit import native_m5_price_path_readout_v1 as readout
    task, fit_cert, stats, _ = owner._relative_path_model_data(fit_task_contract, fit_target_certificate, fit_statistics)
    cert = owner._sealed(target_certificate, 'RELATIVE_SCORE_CERTIFICATE_HASH')
    spec = owner._sealed(model_contract, 'RELATIVE_SCORE_MODEL_HASH')
    _need(type(provenance) is dict and bool(provenance), 'RELATIVE_SCORE_PROVENANCE')
    _need(cert['schema_version'] == RELATIVE_PATH_SCORE_SCHEMA + '_target_certificate'
        and cert['population_role'] == 'SCORE' and cert['fold_id'] == 'F1'
        and cert['fit_task_contract_sha256'] == spec['task_contract_sha256'] == task['contract_sha256']
        and cert['fit_target_certificate_sha256'] == spec['target_certificate_sha256'] == fit_cert['contract_sha256']
        and cert['fit_statistics_sha256'] == spec['fit_statistics_sha256'] == stats['contract_sha256']
        and spec['schema_version'] == owner.RELATIVE_PATH_MODEL_SCHEMA and spec['model_function'] == 'native_relative_path_mean'
        and spec['target_names'] == cert['target_names'] == list(owner.RELATIVE_PATH_TARGET_NAMES)
        and spec['target_unit'] == cert['target_unit'] == task['target_unit']
        and spec['fit_mean_atr_float64'] == [x['FIT_mean'] for x in stats['target_statistics']]
        and spec['fit_rms_atr_float64'] == [x['FIT_RMS'] for x in stats['target_statistics']]
        and cert['source_schema'] == task['source_schema']
        and cert['original_target_contract_sha256'] == task['original_target_contract_sha256']
        and spec['fit_cutoff_ns'] == cert['fit_cutoff_ns'] == task['fit_cutoff_ns'] <= cert['lower_ns'], 'RELATIVE_SCORE_OWN_BINDING')
    keys = ('issue_ns', 'source_rows', 'relative_path_mean_atr', 'relative_path_prediction_valid')
    _need(set(predictions) == set(keys) and set(targets) == set(owner.RELATIVE_PATH_TARGET_KEYS), 'RELATIVE_SCORE_PACKET_KEYS')
    _direction_bound_arrays(predictions, prediction_array_headers, keys)
    owner._relative_path_bound_arrays(targets, cert['array_headers'], owner.RELATIVE_PATH_TARGET_KEYS)
    issue, rows = targets['issue_ns'], targets['source_rows']; readout._clock(issue, max_rows); n = len(issue)
    y, known2, available = (targets[k] for k in ('contrast_atr', 'contrast_mask', 'contrast_available_ns'))
    _need(n == cert['rows'] and rows.dtype == np.int64 and rows.shape == (n,) and np.all(rows >= 0)
        and np.all(np.diff(rows) > 0) and np.all(issue >= cert['lower_ns']) and np.all(issue < cert['upper_ns'])
        and metrics.digest(issue) == cert['issue_ns_sha256'] and metrics.digest(rows) == cert['source_rows_sha256']
        and y.dtype == np.float64 and known2.dtype == np.bool_ and available.dtype == np.int64
        and y.shape == known2.shape == available.shape == (n, 2) and np.all(known2 == known2[:, :1])
        and np.isfinite(y[known2]).all() and np.isnan(y[~known2]).all()
        and np.array_equal(available, np.where(known2, issue[:, None] + 12 * TICK_NS, -1))
        and np.all(available[known2] < cert['upper_ns']), 'RELATIVE_SCORE_TARGET_AXES')
    known = known2[:, 0]; active = np.flatnonzero(known).astype(np.int64)
    _need(len(active) == cert['known_rows'] and n - len(active) == cert['unknown_rows']
        and metrics.digest(known) == cert['common_known_mask_sha256']
        and metrics.digest(active) == cert['active_SCORE_rows_sha256'], 'RELATIVE_SCORE_TARGET_SUPPORT')
    own, own_valid = predictions['relative_path_mean_atr'], predictions['relative_path_prediction_valid']
    _need(np.array_equal(predictions['issue_ns'], issue) and np.array_equal(predictions['source_rows'], rows)
        and own.dtype == np.float32 and own_valid.dtype == np.bool_ and own.shape == own_valid.shape == (n, 2)
        and np.all(own_valid == own_valid[:, :1]) and np.isfinite(own[own_valid]).all()
        and np.isnan(own[~own_valid]).all(), 'RELATIVE_SCORE_OWN_FORECAST_AXES')
    pk = ('issue_ns', 'source_rows', 'regression', 'regression_prediction_valid')
    _need(set(primary_predictions) == set(pk), 'RELATIVE_SCORE_PRIMARY_KEYS')
    _direction_bound_arrays(primary_predictions, primary_prediction_array_headers, pk)
    meta = primary_prediction_metadata; identity = meta['identity']; pop = identity['populations']['score']
    indices = [meta['regression_names'].index(name) for name in H1_PAIRED_MEAN_NAMES]
    _need(indices == list(range(15, 21)) and len(meta['regression_names']) == len(set(meta['regression_names'])) == 35
        and identity['fold_id'] == 'F1' and identity['target_contract_sha256'] == cert['original_target_contract_sha256']
        and all(pop[k] == cert[k] for k in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256'))
        and identity['populations']['fit']['upper_ns'] <= int(issue.min())
        and np.array_equal(primary_predictions['issue_ns'], issue) and np.array_equal(primary_predictions['source_rows'], rows),
        'RELATIVE_SCORE_PRIMARY_IDENTITY')
    raw, pv = primary_predictions['regression'], primary_predictions['regression_prediction_valid']
    _need(raw.dtype == np.float64 and pv.dtype == np.bool_ and raw.shape == pv.shape == (n, 35)
        and np.all(pv[:, indices] == pv[:, indices[:1]]) and np.isfinite(raw[:, indices][pv[:, indices]]).all(),
        'RELATIVE_SCORE_PRIMARY_ORIGINAL_ATR')
    own_available, primary_available = own_valid[:, 0], pv[:, indices[0]]
    primary = np.full((n, 2), np.nan, np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        primary[primary_available] = raw[primary_available][:, [15, 17]] - raw[primary_available][:, [18, 20]]
    _need(np.isfinite(primary[primary_available]).all(), 'RELATIVE_SCORE_PRIMARY_FINITE_CONTRAST')
    up = own_available & (own[:, 0] > 0) & (own[:, 1] < 0)
    down = own_available & (own[:, 0] < 0) & (own[:, 1] > 0)
    unresolved = own_available & ~(up | down)
    strata = dict(zip(PAIRED_MEAN_STRATA, (up, down, unresolved, ~own_available)))
    take = known & own_available & primary_available
    frozen = np.broadcast_to(np.asarray(spec['fit_mean_atr_float64'], np.float64), (n, 2))
    reports = {}
    for name, forecast in [('native_relative_path_mean', own.astype(np.float64)),
                           ('frozen_own_TRAIN_mean', frozen), ('frozen_original_primary_contrast', primary)]:
        per_target = {}
        for j, target_name in enumerate(spec['target_names']):
            predicted, truth = forecast[take, j], y[take, j]; nonzero = truth != 0
            error = _paired_mean_error(predicted, truth)
            per_target[target_name] = {**error,
                'normalized_prediction_MSE': None if error['prediction_MSE'] is None else error['prediction_MSE'] / spec['fit_rms_atr_float64'][j] ** 2,
                'Pearson_correlation': _paired_mean_correlation(predicted, truth),
                'true_difference_sign_ranking_AUC': metrics.exact_auc(predicted[nonzero], truth[nonzero] > 0),
                'true_difference_zero_excluded_from_AUC': int((~nonzero).sum())}
        reports[name] = {'targets': per_target, 'equal_mean_normalized_MSE':
            float(np.mean([x['normalized_prediction_MSE'] for x in per_target.values()])) if take.any() else None}
    result = {'schema_version': RELATIVE_PATH_SCORE_SCHEMA + '_fixed_output_evidence',
        'scope': 'F1 exposed SCORE development; fixed forecasts and same-cohort proper errors, no model or threshold selection',
        'model_contract_sha256': spec['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'fit_task_contract_sha256': task['contract_sha256'], 'fit_statistics_sha256': stats['contract_sha256'],
        'target_names': spec['target_names'], 'target_unit': spec['target_unit'], 'full_issue_count': n,
        'known_targets': len(active), 'unknown_targets': n - len(active), 'own_available': int(own_available.sum()),
        'own_unavailable': int((~own_available).sum()), 'primary_available': int(primary_available.sum()),
        'common_proper_known_valid': int(take.sum()), 'common_proper_mask_sha256': metrics.digest(take),
        'proper_comparison': reports, 'own_TRAIN_mean_atr': spec['fit_mean_atr_float64'],
        'own_TRAIN_RMS_atr': spec['fit_rms_atr_float64'], 'primary_units': 'original_ATR_export_already_RMS_restored_no_second_scaling',
        'strata': {k: {'issues': int(v.sum()), 'true_fullpath_known': int((v & known).sum()),
            'true_fullpath_UNKNOWN': int((v & ~known).sum()), 'mask_sha256': metrics.digest(v)} for k, v in strata.items()},
        'chosen_direction_reference': {'preference_UP': 'always_UP_same_issues', 'preference_DOWN': 'always_DOWN_same_issues'},
        'preference_rule': 'UP iff own D_MFE>0 and D_upperMAE<0; DOWN iff both reversed; ties/disagreement unresolved; invalid unavailable',
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
        'prediction_array_headers': {k: prediction_array_headers[k] for k in keys},
        'primary_prediction_array_headers': {k: primary_prediction_array_headers[k] for k in pk},
        'primary_identity_sha256': _sha(identity), 'provenance': provenance,
        'limits': ['All three proper forecasts use identical known-valid support; no SCORE statistics fitted',
            'Feed these four exclusive forecast-only masks to the existing genuine six-model H1 path-strata readout',
            'Chosen UP/DOWN paths use existing always-direction references on identical cohorts; unresolved/unavailable retained',
            'No pooled tail quantile or group-weight recombination; no independence, capture, trading or edge claim'],
        'target_statistics_fits': 0, 'model_fits': 0, 'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0,
        'economic_edge_proven': False, 'trading_authority': False}
    return strata, _seal(result)



def relative_path_fit_error_decomposition(*, targets, target_certificate, fit_task_contract, fit_statistics,
        predictions_by_pass, prediction_headers_by_pass, reported_fit_metrics, initial_metrics, max_rows, provenance):
    """Diagnose immutable FIT forecasts; cached truth only checks frozen moments.

    The 32*n+64 scalar-operation upper bound covers both F64 paths: per-row
    subtraction, squaring/products, centering and reductions, followed by the
    scalar baseline/decomposition/division operations. Sequential summation is
    a conservative bound for the original batch reductions and this reduction.
    It sets arithmetic parity tolerance only, never a forecasting cutoff.
    """
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.audit import native_m5_price_path_readout_v1 as readout
    task, cert, stats, encoded = owner._relative_path_model_data(fit_task_contract, target_certificate, fit_statistics)
    _need(type(provenance) is dict and bool(provenance), 'RELATIVE_FIT_DECOMPOSITION_PROVENANCE')
    names = ('FIT_PASS001', 'FIT_PASS002')
    _need(set(predictions_by_pass) == set(prediction_headers_by_pass) == set(reported_fit_metrics) == set(names)
        and set(targets) == set(owner.RELATIVE_PATH_TARGET_KEYS), 'RELATIVE_FIT_DECOMPOSITION_PACKETS')
    owner._relative_path_bound_arrays(targets, cert['array_headers'], owner.RELATIVE_PATH_TARGET_KEYS)
    issue, rows = targets['issue_ns'], targets['source_rows']; readout._clock(issue, max_rows); n = len(issue)
    y, mask, available = (targets[k] for k in ('contrast_atr', 'contrast_mask', 'contrast_available_ns'))
    _need(n == task['rows'] == cert['rows'] and rows.dtype == np.int64 and rows.shape == (n,)
        and np.all(rows >= 0) and np.all(np.diff(rows) > 0)
        and np.all(issue >= task['lower_ns']) and np.all(issue < task['fit_cutoff_ns'])
        and np.all(issue <= np.iinfo(np.int64).max - 12 * TICK_NS)
        and metrics.digest(issue) == task['issue_ns_sha256'] and metrics.digest(rows) == task['source_rows_sha256']
        and y.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
        and y.shape == mask.shape == available.shape == (n, 2) and np.all(mask == mask[:, :1])
        and np.isfinite(y[mask]).all() and np.isnan(y[~mask]).all()
        and np.array_equal(available, np.where(mask, issue[:, None] + 12 * TICK_NS, -1))
        and np.all(available[mask] < task['fit_cutoff_ns']), 'RELATIVE_FIT_DECOMPOSITION_TRUE_AXES')
    known = mask[:, 0]; active = np.flatnonzero(known).astype(np.int64); m = len(active)
    _need(m == task['expected_known_rows'] == cert['known_rows'] and n - m == cert['unknown_rows']
        and metrics.digest(known) == cert['common_known_mask_sha256']
        and metrics.digest(active) == cert['active_FIT_rows_sha256']
        and metrics.digest(issue[known]) == cert['active_FIT_issue_ns_sha256']
        and metrics.digest(rows[known]) == cert['active_FIT_source_rows_sha256'], 'RELATIVE_FIT_DECOMPOSITION_COMMON_POPULATION')
    unit = np.finfo(np.float64).eps / 2; operations = 32 * m + 64
    _need(operations * unit < 1, 'RELATIVE_FIT_DECOMPOSITION_OPERATION_BOUND')
    gamma = operations * unit / (1 - operations * unit); tiny = float(np.nextafter(np.float64(0), np.float64(1)))
    def parity(actual, expected, scale, reason):
        _need(all(np.isfinite(v) for v in (actual, expected, scale)) and scale >= 0,
            'RELATIVE_FIT_DECOMPOSITION_FINITE:' + reason)
        residual = float(actual - expected); bound = float(gamma * scale + operations * tiny)
        _need(np.isfinite(bound) and abs(residual) <= bound, 'RELATIVE_FIT_DECOMPOSITION_ARITHMETIC:' + reason)
        return {'residual': residual, 'absolute_roundoff_bound': bound, 'within_bound': True}
    def reported(value, reason):
        _need(type(value) is dict and value['known_counts'] == [m, m]
            and all(type(value[k]) is list and len(value[k]) == 2 for k in ('raw_ATR_MSE_per_target', 'normalized_MSE_per_target'))
            and all(type(x) in (int, float) and np.isfinite(x) for k in
                ('raw_ATR_MSE_per_target', 'normalized_MSE_per_target') for x in value[k])
            and type(value['equal_mean_normalized_MSE']) in (int, float)
            and np.isfinite(value['equal_mean_normalized_MSE']), 'RELATIVE_FIT_DECOMPOSITION_REPORTED:' + reason)
    reported(initial_metrics, 'INITIAL')
    _need(initial_metrics['target_names'] == list(owner.RELATIVE_PATH_TARGET_NAMES), 'RELATIVE_FIT_DECOMPOSITION_INITIAL_TARGETS')
    target_moments, baseline_normalized = {}, []
    for j, name in enumerate(owner.RELATIVE_PATH_TARGET_NAMES):
        truth = y[known, j]; entry = stats['target_statistics'][j]
        mu, rms, initial = entry['FIT_mean'], entry['FIT_RMS'], encoded[j]; rms2 = rms ** 2
        mean_y = float(np.mean(truth, dtype=np.float64)); ey2 = float(np.mean(truth ** 2, dtype=np.float64))
        vy = float(np.mean((truth - mean_y) ** 2, dtype=np.float64)); baseline = rms2 - mu ** 2
        baseline_direct = float(np.mean((truth - mu) ** 2, dtype=np.float64))
        correction = (initial - mu) ** 2; initial_formula = rms2 - 2 * initial * mu + initial ** 2
        initial_direct = float(np.mean((truth - initial) ** 2, dtype=np.float64))
        scale = ey2 + abs(2 * initial * mu) + initial ** 2 + mu ** 2
        _need(all(np.isfinite(v) for v in (mean_y, ey2, vy, baseline, baseline_direct, correction, initial_formula, initial_direct, scale)),
            'RELATIVE_FIT_DECOMPOSITION_FINITE_TARGET_MOMENTS')
        checks = {'frozen_mean': parity(mean_y, mu, float(np.mean(np.abs(truth))) + abs(mu), name + ':frozen_mean'),
            'frozen_RMS_square': parity(ey2, rms2, ey2 + rms2, name + ':frozen_RMS_square'),
            'frozen_mean_baseline': parity(baseline_direct, baseline, ey2 + mu ** 2 + abs(baseline), name + ':mean_baseline'),
            'INITIAL_formula_direct': parity(initial_direct, initial_formula, scale, name + ':INITIAL_formula_direct'),
            'INITIAL_encoding_correction': parity(initial_formula, baseline + correction, scale, name + ':INITIAL_correction'),
            'INITIAL_reported_raw': parity(initial_formula, initial_metrics['raw_ATR_MSE_per_target'][j], scale, name + ':INITIAL_raw'),
            'INITIAL_reported_normalized': parity(initial_formula / rms2, initial_metrics['normalized_MSE_per_target'][j], scale / rms2, name + ':INITIAL_normalized')}
        baseline_normalized.append(initial_formula / rms2)
        target_moments[name] = {'known_count': m, 'frozen_TRAIN_mean': mu, 'frozen_TRAIN_RMS': rms,
            'cached_true_mean_consistency_only': mean_y, 'cached_true_second_moment_consistency_only': ey2,
            'cached_true_centered_variance': vy, 'frozen_F64_mean_baseline_MSE': baseline,
            'INITIAL_F32_encoded_mean': initial, 'INITIAL_F32_encoding_bias_squared': correction,
            'INITIAL_F32_formula_MSE': initial_formula, 'checks': checks}
    initial_equal = parity(float(np.mean(baseline_normalized)), initial_metrics['equal_mean_normalized_MSE'],
        float(np.sum(np.abs(baseline_normalized))) + abs(initial_metrics['equal_mean_normalized_MSE']), 'INITIAL_equal_mean')
    passes = {}; prediction_keys = ('issue_ns', 'source_rows', 'relative_path_mean_atr', 'relative_path_prediction_valid')
    for pass_name in names:
        packet = predictions_by_pass[pass_name]; reported(reported_fit_metrics[pass_name], pass_name)
        _need(set(packet) == set(prediction_keys), 'RELATIVE_FIT_DECOMPOSITION_PREDICTION_KEYS')
        _direction_bound_arrays(packet, prediction_headers_by_pass[pass_name], prediction_keys)
        pred, valid = packet['relative_path_mean_atr'], packet['relative_path_prediction_valid']
        _need(np.array_equal(packet['issue_ns'], issue) and np.array_equal(packet['source_rows'], rows)
            and pred.dtype == np.float32 and valid.dtype == np.bool_ and pred.shape == valid.shape == (n, 2)
            and bool(valid.all()) and np.isfinite(pred).all(), 'RELATIVE_FIT_DECOMPOSITION_FULL_FORECAST_AXIS')
        coordinates, normalized, normalized_scales = {}, [], []
        for j, name in enumerate(owner.RELATIVE_PATH_TARGET_NAMES):
            p = pred[known, j].astype(np.float64); truth = y[known, j]; moment = target_moments[name]
            mu, rms = moment['frozen_TRAIN_mean'], moment['frozen_TRAIN_RMS']; rms2 = rms ** 2
            mp = float(np.mean(p, dtype=np.float64)); centered_p = p - mp; centered_y = truth - moment['cached_true_mean_consistency_only']
            vp = float(np.mean(centered_p ** 2, dtype=np.float64)); cov = float(np.mean(centered_p * centered_y, dtype=np.float64))
            bias2 = (mp - mu) ** 2; raw = float(np.mean((p - truth) ** 2, dtype=np.float64))
            delta = raw - moment['frozen_F64_mean_baseline_MSE']; penalty = bias2 + vp; benefit = 2 * cov
            scale = float(np.mean((np.abs(p) + np.abs(truth)) ** 2, dtype=np.float64)) + mu ** 2 + abs(delta) + penalty + abs(benefit)
            checks = {'MSE_decomposition': parity(delta, penalty - benefit, scale, pass_name + ':' + name + ':decomposition'),
                'reported_raw_MSE': parity(raw, reported_fit_metrics[pass_name]['raw_ATR_MSE_per_target'][j], scale, pass_name + ':' + name + ':raw'),
                'reported_normalized_MSE': parity(raw / rms2, reported_fit_metrics[pass_name]['normalized_MSE_per_target'][j], scale / rms2, pass_name + ':' + name + ':normalized')}
            vy = moment['cached_true_centered_variance']; sd_p, sd_y = float(np.sqrt(vp)), float(np.sqrt(vy))
            pearson = cov / (sd_p * sd_y) if sd_p > 0 and sd_y > 0 else None
            _need(all(np.isfinite(v) for v in (mp, vp, cov, bias2, raw, delta, penalty, benefit, sd_p, sd_y))
                and (pearson is None or np.isfinite(pearson)), 'RELATIVE_FIT_DECOMPOSITION_FINITE_MOMENTS')
            coordinates[name] = {'known_count': m, 'prediction_mean': mp, 'prediction_centered_variance': vp,
                'prediction_constant_exact': bool(np.all(p == p[0])), 'prediction_std': sd_p, 'target_std': sd_y,
                'prediction_to_target_std_ratio': sd_p / sd_y if sd_y > 0 else None, 'Pearson_correlation': pearson,
                'bias_vs_frozen_mean': mp - mu, 'bias_squared': bias2, 'direct_centered_covariance': cov,
                'covariance_benefit_2Cov': benefit, 'bias_and_variance_penalty': penalty,
                'raw_MSE': raw, 'normalized_MSE': raw / rms2, 'delta_MSE_vs_frozen_F64_mean': delta,
                'delta_MSE_vs_INITIAL_F32_constant': raw - moment['INITIAL_F32_formula_MSE'],
                'decomposition_bias2_plus_Varp_minus_2Cov': penalty - benefit, 'checks': checks}
            normalized.append(raw / rms2); normalized_scales.append(scale / rms2)
        equal = float(np.mean(normalized))
        passes[pass_name] = {'targets': coordinates, 'equal_mean_normalized_MSE': equal,
            'reported_equal_mean_check': parity(equal, reported_fit_metrics[pass_name]['equal_mean_normalized_MSE'],
                float(np.sum(normalized_scales)), pass_name + ':equal_mean')}
    return _seal({'schema_version': 'gx1_native_relative_path_cached_FIT_error_decomposition_v1',
        'scope': 'same full cached FIT axis; descriptive mean/variance/covariance identity, no new forecast or fitted transformation',
        'population_role': 'FIT', 'full_rows': n, 'known_rows': m, 'unknown_rows': n - m,
        'fit_task_contract_sha256': task['contract_sha256'], 'fit_target_certificate_sha256': cert['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'], 'issue_ns_sha256': metrics.digest(issue),
        'source_rows_sha256': metrics.digest(rows), 'common_known_mask_sha256': metrics.digest(known),
        'prediction_headers_by_pass': prediction_headers_by_pass, 'target_moments': target_moments, 'passes': passes,
        'INITIAL_reported_equal_mean_check': initial_equal,
        'F64_roundoff': {'unit_roundoff': unit, 'scalar_operation_upper_bound': operations, 'gamma': gamma,
            'minimum_subnormal': tiny, 'formula': 'bound=gamma*sum_relevant_absolute_moments_and_terms+operations*minimum_subnormal',
            'purpose': 'F64 arithmetic consistency only; no trading epsilon, clipping or quality cutoff'},
        'provenance': provenance, 'target_statistics_fits': 0, 'fitted_transformations': 0, 'new_forecast_constructions': 0,
        'NN_forwards': 0, 'model_constructions': 0, 'optimizer_updates': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'limits': ['Cached true mean/second moment are consistency checks only; frozen statistics remain authoritative',
            'No offset correction, recalibration, collapse threshold or recency-causality claim',
            'The decomposition diagnoses this fixed FIT function/population only; no general capacity or trading conclusion'],
        'scientific_fit_authorized': False, 'economic_edge_proven': False})



def review_fit_mtf_path_geometry(*, source_arrays, source_certificate, source_schema, coverage,
        provenance, max_rows, path_summary_quantiles):
    """One original FIT view: outcome geometry only, never forecast labels/selection."""
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.audit import native_m5_price_path_readout_v1 as readout
    keys = ('issue_ns', 'source_rows', 'regression', 'regression_mask', 'regression_available_ns',
        'endpoint_ns', 'path_observed', 'path_mature', 'scale_known', 'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr')
    _need(set(source_arrays) == set(keys) and type(provenance) is dict, 'FIT_MTF_SOURCE_VIEWS')
    refs = {k: readout._ref(provenance[k]) for k in ('source_arrays', 'source_certificate', 'source_schema', 'coverage')}
    cert, schema = source_certificate, source_schema; spec = issue_path_contract()
    _need(cert['fold_id'] == schema['fold_id'] == 'F1' and cert['population_role'] == 'FIT'
        and cert['M1_used'] is False and cert['TEST_rows'] == 0
        and cert['arrays'] == refs['source_arrays'] and cert['model_schema'] == refs['source_schema']
        and schema['contract_sha256'] == _sha({k: v for k, v in schema.items() if k != 'contract_sha256'})
        and cert['target_contract_sha256'] == schema['contract_sha256']
        and schema['base_target_contract_sha256'] == spec['contract_sha256']
        and schema['timeframes'] == spec['timeframes'] == list(TIMEFRAMES) and schema['side_order'] == ['UP', 'DOWN']
        and schema['model_input'] is False and schema['unknown_float'] == 'NaN_with_false_mask', 'FIT_MTF_ORIGINAL_IDENTITY')
    _need(type(cert['lower_ns']) is int and type(cert['upper_ns']) is int
        and 0 < cert['lower_ns'] < cert['upper_ns'] and cert['lower_ns'] % TICK_NS == cert['upper_ns'] % TICK_NS == 0,
        'FIT_MTF_OWN_CUTOFF')
    _need(type(path_summary_quantiles) in (list, tuple) and len(path_summary_quantiles) > 0
        and all(type(p) in (int, float) and np.isfinite(p) and 0 <= p <= 1 for p in path_summary_quantiles)
        and all(a < b for a, b in zip(path_summary_quantiles, path_summary_quantiles[1:])), 'FIT_MTF_EXPLICIT_QUANTILES')
    _direction_bound_arrays(source_arrays, cert['array_headers'], keys)
    issue, rows = source_arrays['issue_ns'], source_arrays['source_rows']; readout._clock(issue, max_rows); n = len(issue)
    duration = np.asarray(spec['horizon_minutes'], np.int64) * 60_000_000_000
    _need(type(cert['rows']) is int and cert['rows'] == n and rows.dtype == np.int64 and rows.shape == (n,)
        and np.all(rows >= 0) and np.all(np.diff(rows) > 0) and np.all(issue >= cert['lower_ns']) and np.all(issue < cert['upper_ns'])
        and np.all(issue <= np.iinfo(np.int64).max - int(duration.max()))
        and metrics.digest(issue) == cert['issue_ns_sha256'] and metrics.digest(rows) == cert['source_rows_sha256'], 'FIT_MTF_FULL_AXIS')
    endpoint = source_arrays['endpoint_ns']; shape = (n, len(TIMEFRAMES))
    _need(endpoint.dtype == np.int64 and endpoint.shape == shape and np.array_equal(endpoint, issue[:, None] + duration), 'FIT_MTF_EXACT_ENDPOINTS')
    path, mature, scale = (source_arrays[k] for k in ('path_observed', 'path_mature', 'scale_known'))
    _need(all(x.dtype == np.bool_ and x.shape == shape for x in (path, mature, scale))
        and np.array_equal(mature, endpoint < cert['upper_ns']) and not np.any(path & ~mature), 'FIT_MTF_OWN_MATURITY')
    regression, mask, available = (source_arrays[k] for k in ('regression', 'regression_mask', 'regression_available_ns'))
    _need(regression.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
        and regression.shape == mask.shape == available.shape == (n, 35)
        and len(schema['regression_names']) == len(set(schema['regression_names'])) == len(schema['regression']) == 35
        and schema['regression_names'] == [x['name'] for x in schema['regression']], 'FIT_MTF_GENERIC_SCHEMA_AXES')
    _need(coverage['schema_version'] == 'gx1_native_m5_price_path_dataset_v1_event_coverage', 'FIT_MTF_ORIGINAL_COVERAGE')
    prior = coverage['own_fold_populations']['F1_FIT']; panel = prior['whole_population']
    _need(set(panel) == set(TIMEFRAMES), 'FIT_MTF_COVERAGE_TIMEFRAMES')
    result = {}
    for j, tf in enumerate(TIMEFRAMES):
        direct, columns = [], []
        for side, side_name in enumerate(('UP', 'DOWN')):
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                name = field + '.' + tf + '.' + side_name + '.ATR'; col = schema['regression_names'].index(name)
                _need(schema['regression'][col] == {'name': name, 'field': field + '_atr', 'index': [j, side],
                    'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'}, 'FIT_MTF_COORDINATE')
                a = source_arrays[field + '_atr']
                _need(a.dtype == np.float64 and a.shape == shape + (2,), 'FIT_MTF_DIRECT_ARRAY_AXES')
                direct.append(a[:, j, side]); columns.append(col)
        direct = np.column_stack(direct); finite = np.isfinite(direct)
        known6 = (path[:, j] & scale[:, j])[:, None] & finite; known = known6[:, 0]
        _need(columns == list(range(j * 7 + 1, j * 7 + 7)) and np.all(known6 == known6[:, :1])
            and np.array_equal(mask[:, columns], known6)
            and np.array_equal(regression[:, columns], np.where(known6, direct, np.nan), equal_nan=True)
            and np.isnan(direct[~known6]).all()
            and np.array_equal(available[:, columns], np.where(known6, endpoint[:, j, None], -1))
            and np.all(available[:, columns][known6] < cert['upper_ns'])
            and np.all(direct[known][:, [1, 4]] >= 0) and np.all(direct[known][:, [2, 5]] >= direct[known][:, [1, 4]]),
            'FIT_MTF_SIX_MASK_VALUE_AVAILABILITY_DOMAIN')
        c = panel[tf]; k = int(known.sum())
        measured = {'issue_rows': n, 'path_mature': int(mature[:, j].sum()), 'path_observed': int(path[:, j].sum()),
            'scale_known': int(scale[:, j].sum()), 'full_path_unknown': int((~path[:, j]).sum()), 'full_path_ATR_usable': k}
        _need(all(type(c[key]) is int and c[key] == value for key, value in measured.items()), 'FIT_MTF_COVERAGE_COUNTS')
        up = known & (direct[:, 0] > direct[:, 3]) & (direct[:, 2] < direct[:, 5])
        down = known & (direct[:, 0] < direct[:, 3]) & (direct[:, 2] > direct[:, 5])
        tie = known & ((direct[:, 0] == direct[:, 3]) | (direct[:, 2] == direct[:, 5]))
        disagree = known & ~(up | down | tie)
        groups = {'UP': up, 'DOWN': down, 'tie': tie, 'disagreement': disagree, 'UNKNOWN': ~known}
        _need(np.all(np.sum(np.stack(list(groups.values())), axis=0) == 1), 'FIT_MTF_GEOMETRY_PARTITION')
        result[tf] = {'full_rows': n, 'known_rows': k, 'unknown_rows': n - k, 'known_mask_sha256': metrics.digest(known),
            'endpoint_ns_sha256': metrics.digest(endpoint[:, j]), 'source_coordinate_columns': columns,
            'unit': 'issue_causal_' + tf + '_ATR14', 'existing_coverage_counts_crosschecked': measured,
            'nonexclusive_missingness': {'not_mature': int((~mature[:, j]).sum()), 'not_path_observed': int((~path[:, j]).sum()),
                'scale_unknown': int((~scale[:, j]).sum()), 'any_six_coordinate_nonfinite': int((~finite.all(axis=1)).sum())},
            **{'always_' + side: {field: _direction_summary(direct[known, offset + index], path_summary_quantiles)
                for index, field in enumerate(('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'))}
               for side, offset in (('UP', 0), ('DOWN', 3))},
            'hindsight_geometry': {name: {'count': int(take.sum()), 'mask_sha256': metrics.digest(take)} for name, take in groups.items()}}
    weekdays = prior['calendar']['weekday_UTC_Monday0']
    d1_weekdays = {key: value['D1']['full_path_ATR_usable'] for key, value in weekdays.items()}
    _need(sum(d1_weekdays.values()) == result['D1']['known_rows']
        and sum(value['D1']['issue_rows'] for value in weekdays.values()) == n, 'FIT_MTF_EXISTING_D1_CALENDAR_COUNTS')
    return _seal({'schema_version': 'gx1_original_FIT_five_TF_path_geometry_v1', 'population_role': 'FIT', 'fold_id': 'F1',
        'full_rows': n, 'timeframes': list(TIMEFRAMES), 'lower_ns': cert['lower_ns'], 'upper_ns': cert['upper_ns'],
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
        'original_target_contract_sha256': schema['contract_sha256'], 'issue_path_contract_sha256': spec['contract_sha256'],
        'source_refs': refs, 'existing_coverage_pointer': ['own_fold_populations', 'F1_FIT', 'whole_population'],
        'path_summary_quantiles': list(path_summary_quantiles), 'per_timeframe': result,
        'D1_existing_coverage_weekday_known_Monday0': d1_weekdays,
        'provenance': provenance, 'target_statistics_fits': 0, 'new_target_materializations': 0,
        'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'limits': ['All quantities are true FIT outcomes, never predictions, new training labels or causal selection masks',
            'MFE stays signed; nonnegative preMAE lower/upper retain unknown intrabar order',
            'Each TF uses its own issue-causal ATR; raw ATR distributions must not rank timeframes',
            'Existing D1 weekday concentration and missing-calendar physical cause remain unresolved; no imputation or retargeting',
            'No horizon/threshold winner, predictability, profitability or trading authority follows'],
        'scientific_fit_authorized': False, 'economic_edge_proven': False})


_H4_PREFERENCE_SCHEMA = 'gx1_H4_conservative_bound_preference_v1'
_H4_PREFERENCE_CLASSES = ('UP', 'DOWN', 'UNRESOLVED')
_H4_PREFERENCE_SOURCE_KEYS = ('issue_ns', 'source_rows', 'regression', 'regression_mask',
    'regression_available_ns', 'endpoint_ns', 'path_observed', 'path_mature', 'scale_known',
    'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr')
_H4_PREFERENCE_TARGET_KEYS = ('issue_ns', 'source_rows', 'preference_class', 'preference_mask', 'preference_available_ns')


def h4_preference_fit_contract(*, source_certificate, source_certificate_ref, source_schema,
        source_schema_ref, fit_cutoff_ns, expected_class_counts, design_ref):
    """Bind one own H4 FIT task; caller authenticates the original files/design."""
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.audit.native_m5_price_path_readout_v1 import _ref
    cert, schema, path = source_certificate, source_schema, issue_path_contract()
    cert_ref, schema_ref, design = map(_ref, (source_certificate_ref, source_schema_ref, design_ref))
    arrays_ref = _ref(cert['arrays'])
    _need(cert['fold_id'] == schema['fold_id'] == 'F1' and cert['population_role'] == 'FIT'
        and cert['M1_used'] is False and cert['TEST_rows'] == 0 and cert['model_schema'] == schema_ref
        and schema['contract_sha256'] == _sha({k: v for k, v in schema.items() if k != 'contract_sha256'})
        and cert['target_contract_sha256'] == schema['contract_sha256']
        and schema['base_target_contract_sha256'] == path['contract_sha256']
        and schema['timeframes'] == path['timeframes'] == list(TIMEFRAMES) and schema['side_order'] == ['UP', 'DOWN']
        and schema['model_input'] is False and schema['unknown_float'] == 'NaN_with_false_mask', 'H4_PREFERENCE_ORIGINAL_IDENTITY')
    _need(type(fit_cutoff_ns) is int and fit_cutoff_ns == cert['upper_ns']
        and type(cert['lower_ns']) is int and 0 < cert['lower_ns'] < fit_cutoff_ns
        and cert['lower_ns'] % TICK_NS == fit_cutoff_ns % TICK_NS == 0
        and type(cert['rows']) is int and cert['rows'] > 0
        and type(expected_class_counts) in (list, tuple) and len(expected_class_counts) == 3
        and all(type(v) is int and v > 0 for v in expected_class_counts)
        and sum(expected_class_counts) <= cert['rows'], 'H4_PREFERENCE_FIT_POPULATION')
    names, coordinates = schema['regression_names'], schema['regression']
    _need(type(names) is list and len(names) == len(set(names)) == len(coordinates) == 35
        and names == [c['name'] for c in coordinates], 'H4_PREFERENCE_ORIGINAL_SCHEMA')
    selected = []
    for side, label in enumerate(('UP', 'DOWN')):
        for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
            name = field + '.H4.' + label + '.ATR'
            _need(name in names, 'H4_PREFERENCE_SOURCE_NAME')
            col = names.index(name); coordinate = {'name': name, 'field': field + '_atr', 'index': [3, side],
                'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'}
            _need(coordinates[col] == coordinate, 'H4_PREFERENCE_SOURCE_COORDINATE')
            selected.append({'column': col, **coordinate})
    duration = int(path['horizon_minutes'][3]) * 60_000_000_000
    _need([c['column'] for c in selected] == list(range(22, 28)) and duration == 240 * 60_000_000_000,
        'H4_PREFERENCE_FIXED_DOMAIN')
    return _seal({'schema_version': _H4_PREFERENCE_SCHEMA + '_task_contract', 'design_ref': design,
        'class_order': list(_H4_PREFERENCE_CLASSES), 'unknown_class': -1, 'supervised_timeframe': 'H4',
        'horizon_ns': duration, 'source_coordinates': selected, 'source_coordinate_columns': list(range(22, 28)),
        'UP': 'known&MFE_UP>MFE_DOWN&pre_MFE_MAE_upper_UP<pre_MFE_MAE_upper_DOWN',
        'DOWN': 'known&MFE_DOWN>MFE_UP&pre_MFE_MAE_upper_DOWN<pre_MFE_MAE_upper_UP',
        'UNRESOLVED': 'remaining_known_tradeoff_or_tie_not_FLAT_STILLE_HOLD',
        'known': 'all_six_original_H4_path_observed_scale_known_finite_with_exact_endpoint_availability_before_own_FIT_cutoff',
        'unknown': 'class_minus1_false_mask_minus1_availability_preserving_full_issue_axis',
        'source_certificate': cert_ref, 'source_arrays': arrays_ref, 'source_schema': schema_ref,
        'source_certificate_semantic_sha256': _sha(cert), 'original_target_contract_sha256': schema['contract_sha256'],
        'issue_path_contract_sha256': path['contract_sha256'], 'fold_id': 'F1', 'population_role': 'FIT',
        'rows': cert['rows'], 'lower_ns': cert['lower_ns'], 'fit_cutoff_ns': fit_cutoff_ns,
        'expected_class_counts': list(expected_class_counts), 'expected_known_rows': sum(expected_class_counts),
        'issue_ns_sha256': cert['issue_ns_sha256'], 'source_rows_sha256': cert['source_rows_sha256'],
        'prior': 'own_float64_class_counts_divided_by_full_H4_FIT_known_count_no_smoothing',
        'source_MFE_signed': True, 'both_MAE_bounds_preserved_in_source_identity': True,
        'conservative_bound_not_guaranteed_actual_Pareto': True,
        'magnitude_MAE_threshold_utility_quota_used': False, 'epsilon_used': False, 'clipping_used': False,
        'input_normalization_refit': False, 'original_state_targets_changed': False, 'model_input': False,
        'SCORE_statistics': False, 'TEST_rows': 0, 'scientific_fit_authorized': False, 'Entry_Exit_trade_authority': False})


def project_h4_preference_fit_targets(*, source_arrays, source_certificate, source_schema, task_contract, max_rows):
    """Project exactly one class per known original H4 path; no IO or model work."""
    from gx1.audit.native_m5_price_path_readout_v1 import _clock
    task = task_contract
    _need(task['contract_sha256'] == _sha({k: v for k, v in task.items() if k != 'contract_sha256'}), 'H4_PREFERENCE_TASK_SEAL')
    expected = h4_preference_fit_contract(source_certificate=source_certificate,
        source_certificate_ref=task['source_certificate'], source_schema=source_schema, source_schema_ref=task['source_schema'],
        fit_cutoff_ns=task['fit_cutoff_ns'], expected_class_counts=task['expected_class_counts'], design_ref=task['design_ref'])
    _need(task == expected and set(source_arrays) == set(_H4_PREFERENCE_SOURCE_KEYS), 'H4_PREFERENCE_TASK_SOURCE_BINDING')
    _direction_bound_arrays(source_arrays, source_certificate['array_headers'], _H4_PREFERENCE_SOURCE_KEYS)
    issue, rows = source_arrays['issue_ns'], source_arrays['source_rows']; _clock(issue, max_rows); n = len(issue)
    _need(n == task['rows'] and rows.dtype == np.int64 and rows.shape == (n,) and np.all(rows >= 0)
        and np.all(np.diff(rows) > 0) and np.all(issue >= task['lower_ns']) and np.all(issue < task['fit_cutoff_ns'])
        and np.all(issue <= np.iinfo(np.int64).max - task['horizon_ns'])
        and metrics.digest(issue) == task['issue_ns_sha256'] and metrics.digest(rows) == task['source_rows_sha256'],
        'H4_PREFERENCE_FULL_AXIS')
    endpoint = source_arrays['endpoint_ns']; shape = (n, 5)
    path, mature, scale = (source_arrays[k] for k in ('path_observed', 'path_mature', 'scale_known'))
    _need(endpoint.dtype == np.int64 and endpoint.shape == shape
        and np.array_equal(endpoint[:, 3], issue + task['horizon_ns'])
        and all(a.dtype == np.bool_ and a.shape == shape for a in (path, mature, scale))
        and np.array_equal(mature[:, 3], endpoint[:, 3] < task['fit_cutoff_ns'])
        and not np.any(path[:, 3] & ~mature[:, 3]), 'H4_PREFERENCE_ENDPOINT_MATURITY')
    regression, mask, available = (source_arrays[k] for k in ('regression', 'regression_mask', 'regression_available_ns'))
    _need(regression.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
        and regression.shape == mask.shape == available.shape == (n, 35), 'H4_PREFERENCE_GENERIC_AXES')
    direct = []
    for coordinate in task['source_coordinates']:
        a = source_arrays[coordinate['field']]
        _need(a.dtype == np.float64 and a.shape == shape + (2,), 'H4_PREFERENCE_DIRECT_AXES')
        direct.append(a[:, 3, coordinate['index'][1]])
    direct = np.column_stack(direct); finite = np.isfinite(direct)
    known = path[:, 3] & scale[:, 3]; known6 = np.repeat(known[:, None], 6, axis=1); columns = task['source_coordinate_columns']
    _need(np.array_equal(finite, known6) and np.isnan(direct[~known6]).all()
        and np.array_equal(mask[:, columns], known6)
        and np.array_equal(regression[:, columns], direct, equal_nan=True)
        and np.array_equal(available[:, columns], np.where(known6, endpoint[:, 3, None], -1))
        and np.all(endpoint[known, 3] < task['fit_cutoff_ns'])
        and np.all(direct[known][:, [1, 4]] >= 0)
        and np.all(direct[known][:, [2, 5]] >= direct[known][:, [1, 4]]), 'H4_PREFERENCE_SIX_IDENTITY_DOMAIN')
    observed = direct[known]
    up = (observed[:, 0] > observed[:, 3]) & (observed[:, 2] < observed[:, 5])
    down = (observed[:, 0] < observed[:, 3]) & (observed[:, 2] > observed[:, 5])
    labels = np.full(n, -1, np.int64); labels[known] = np.where(up, 0, np.where(down, 1, 2))
    counts = np.bincount(labels[known], minlength=3).tolist()
    _need(counts == task['expected_class_counts'] and int(known.sum()) == task['expected_known_rows'], 'H4_PREFERENCE_EXACT_CLASS_COUNTS')
    targets = {'issue_ns': issue.copy(), 'source_rows': rows.copy(), 'preference_class': labels,
        'preference_mask': known.copy(), 'preference_available_ns': np.where(known, endpoint[:, 3], -1)}
    active = np.flatnonzero(known).astype(np.int64)
    certificate = _seal({'schema_version': _H4_PREFERENCE_SCHEMA + '_target_certificate',
        'task_contract_sha256': task['contract_sha256'], 'class_order': list(_H4_PREFERENCE_CLASSES),
        'fold_id': 'F1', 'population_role': 'FIT', 'rows': n, 'known_rows': len(active), 'unknown_rows': n - len(active),
        'class_counts': counts, 'fit_cutoff_ns': task['fit_cutoff_ns'],
        **{k: task[k] for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref', 'original_target_contract_sha256')},
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
        'common_known_mask_sha256': metrics.digest(known), 'active_FIT_rows_sha256': metrics.digest(active),
        'active_FIT_issue_ns_sha256': metrics.digest(issue[known]), 'active_FIT_source_rows_sha256': metrics.digest(rows[known]),
        'array_headers': {k: {'dtype': a.dtype.str, 'shape': list(a.shape), 'sha256': metrics.digest(a)} for k, a in targets.items()},
        'target_statistics_fits': 0, 'new_target_materializations': 1, 'model_constructions': 0, 'NN_forwards': 0,
        'optimizer_updates': 0, 'input_normalization_refit': False, 'SCORE_rows': 0, 'TEST_rows': 0})
    return targets, certificate


def fit_h4_preference_class_prior(*, targets, target_certificate, task_contract, task_contract_ref, max_rows):
    """Own full-known FIT class counts/F64 probabilities; no smoothing or input fit."""
    from gx1.audit.native_m5_price_path_readout_v1 import _clock, _ref
    task, cert, task_ref = task_contract, target_certificate, _ref(task_contract_ref)
    for value, reason in ((task, 'TASK'), (cert, 'CERTIFICATE')):
        _need(value['contract_sha256'] == _sha({k: v for k, v in value.items() if k != 'contract_sha256'}), 'H4_PRIOR_' + reason + '_SEAL')
    task_bytes = (json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    _need(task_ref['sha256'] == hashlib.sha256(task_bytes).hexdigest()
        and task['schema_version'] == _H4_PREFERENCE_SCHEMA + '_task_contract'
        and cert['schema_version'] == _H4_PREFERENCE_SCHEMA + '_target_certificate'
        and task['class_order'] == cert['class_order'] == list(_H4_PREFERENCE_CLASSES)
        and task['supervised_timeframe'] == 'H4' and task['unknown_class'] == -1
        and task['horizon_ns'] == 240 * 60_000_000_000 and task['source_coordinate_columns'] == list(range(22, 28))
        and cert['task_contract_sha256'] == task['contract_sha256']
        and cert['fold_id'] == task['fold_id'] == 'F1' and cert['population_role'] == task['population_role'] == 'FIT'
        and set(targets) == set(cert['array_headers']) == set(_H4_PREFERENCE_TARGET_KEYS)
        and all(cert[k] == task[k] for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref',
            'original_target_contract_sha256', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256')),
        'H4_PRIOR_OWN_TASK_CERTIFICATE_BINDING')
    _direction_bound_arrays(targets, cert['array_headers'], _H4_PREFERENCE_TARGET_KEYS)
    issue, rows = targets['issue_ns'], targets['source_rows']; _clock(issue, max_rows); n = len(issue)
    labels, known, available = (targets[k] for k in ('preference_class', 'preference_mask', 'preference_available_ns'))
    _need(n == cert['rows'] == task['rows'] and rows.dtype == np.int64 and rows.shape == (n,)
        and np.all(rows >= 0) and np.all(np.diff(rows) > 0) and np.all(issue >= task['lower_ns'])
        and np.all(issue < task['fit_cutoff_ns']) and np.all(issue <= np.iinfo(np.int64).max - task['horizon_ns'])
        and metrics.digest(issue) == cert['issue_ns_sha256'] and metrics.digest(rows) == cert['source_rows_sha256']
        and labels.dtype == available.dtype == np.int64 and known.dtype == np.bool_
        and labels.shape == known.shape == available.shape == (n,)
        and np.isin(labels[known], (0, 1, 2)).all() and np.all(labels[~known] == -1)
        and np.array_equal(available, np.where(known, issue + task['horizon_ns'], -1))
        and np.all(available[known] < task['fit_cutoff_ns']), 'H4_PRIOR_FULL_AXIS_UNKNOWN_AVAILABILITY')
    active = np.flatnonzero(known).astype(np.int64); counts = np.bincount(labels[known], minlength=3).tolist()
    _need(all(type(v) is int and v > 0 for v in counts)
        and all(type(v) is int for v in (cert['rows'], cert['known_rows'], cert['unknown_rows'], task['rows'], task['expected_known_rows']))
        and all(type(x) is list and len(x) == 3 and all(type(v) is int and v > 0 for v in x)
            for x in (cert['class_counts'], task['expected_class_counts']))
        and counts == cert['class_counts'] == task['expected_class_counts']
        and len(active) == cert['known_rows'] == task['expected_known_rows']
        and n - len(active) == cert['unknown_rows']
        and metrics.digest(known) == cert['common_known_mask_sha256']
        and metrics.digest(active) == cert['active_FIT_rows_sha256']
        and metrics.digest(issue[known]) == cert['active_FIT_issue_ns_sha256']
        and metrics.digest(rows[known]) == cert['active_FIT_source_rows_sha256'], 'H4_PRIOR_FULL_KNOWN_COUNTS')
    f64_counts = np.asarray(counts, np.float64); probabilities = f64_counts / np.float64(len(active))
    _need(np.isfinite(probabilities).all() and np.all((probabilities > 0) & (probabilities < 1)), 'H4_PRIOR_FINITE_SUPPORTED_CLASSES')
    return _seal({'schema_version': _H4_PREFERENCE_SCHEMA + '_FIT_class_prior', 'status': 'SUPPORTED_FINITE_OWN_FIT_PRIOR',
        'task_contract': task_ref, 'task_contract_sha256': task['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'class_order': list(_H4_PREFERENCE_CLASSES), 'class_counts': counts, 'class_counts_float64': f64_counts.tolist(),
        'probabilities': probabilities.tolist(), 'probability_dtype': 'float64', 'all_classes_known': True,
        'rows': n, 'known_rows': len(active), 'unknown_rows': n - len(active), 'fit_cutoff_ns': task['fit_cutoff_ns'],
        **{k: cert[k] for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref', 'original_target_contract_sha256',
            'issue_ns_sha256', 'source_rows_sha256', 'common_known_mask_sha256', 'active_FIT_rows_sha256',
            'active_FIT_issue_ns_sha256', 'active_FIT_source_rows_sha256')},
        'epsilon_used': False, 'smoothing_used': False, 'clipping_used': False, 'class_weights_used': False,
        'input_normalization_refit': False, 'target_statistics_fits': 1, 'class_prior_fits': 1,
        'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'scientific_fit_authorized': False, 'Entry_Exit_trade_authority': False})



def h4_preference_score_sums(*, logits, prediction_valid, target_class, target_known, class_prior):
    '''Fixed three-class proper scores; no IO, prior fit or target-derived selection.'''
    prior = class_prior
    _need(prior['contract_sha256'] == _sha({k: v for k, v in prior.items() if k != 'contract_sha256'})
        and prior['schema_version'] == _H4_PREFERENCE_SCHEMA + '_FIT_class_prior'
        and prior['class_order'] == list(_H4_PREFERENCE_CLASSES), 'H4_SCORE_OWN_PRIOR')
    counts = prior['class_counts']; probabilities = np.asarray(prior['probabilities'], np.float64)
    _need(type(counts) is list and len(counts) == 3 and all(type(v) is int and v > 0 for v in counts)
        and type(prior['known_rows']) is int and prior['known_rows'] == sum(counts)
        and type(prior['rows']) is int and type(prior['unknown_rows']) is int
        and prior['rows'] == prior['known_rows'] + prior['unknown_rows'] and prior['unknown_rows'] >= 0
        and probabilities.shape == (3,) and np.isfinite(probabilities).all()
        and np.array_equal(probabilities, np.asarray(counts, np.float64) / np.float64(sum(counts)))
        and np.all((probabilities > 0) & (probabilities < 1)), 'H4_SCORE_FROZEN_PRIOR_COUNTS')
    _need(isinstance(logits, np.ndarray) and logits.dtype == np.float32 and logits.ndim == 2
        and logits.shape[1] == 3 and len(logits) > 0, 'H4_SCORE_LOGIT_AXIS')
    n = len(logits)
    _need(isinstance(prediction_valid, np.ndarray) and prediction_valid.dtype == np.bool_ and prediction_valid.shape == (n, 1)
        and isinstance(target_class, np.ndarray) and target_class.dtype == np.int64 and target_class.shape == (n,)
        and isinstance(target_known, np.ndarray) and target_known.dtype == np.bool_ and target_known.shape == (n,)
        and np.isin(target_class[target_known], (0, 1, 2)).all() and np.all(target_class[~target_known] == -1),
        'H4_SCORE_TARGET_VALIDITY_AXES')
    valid = prediction_valid[:, 0]
    _need(np.isfinite(logits[valid]).all(), 'H4_SCORE_VALID_LOGITS_FINITE')
    prediction = np.full(n, -2, np.int64)
    if valid.any():
        z = logits[valid]; peaks = z == z.max(axis=1, keepdims=True); unique = peaks.sum(axis=1) == 1
        prediction[valid] = np.where(unique, z.argmax(axis=1), -1)
    selected = target_known & valid; y = target_class[selected]; scored = int(selected.sum())
    z = logits[selected].astype(np.float64); logp = z - z.max(axis=1, keepdims=True) if scored else z
    if scored: logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
    p = np.exp(logp)
    def scores(log_prob, probability):
        if scored:
            nll = -log_prob[np.arange(scored), y]
            truth = np.eye(3, dtype=np.float64)[y]
            brier = np.square(probability - truth).sum(axis=1)
            nll_sum, brier_sum = float(nll.sum(dtype=np.float64)), float(brier.sum(dtype=np.float64))
            _need(np.isfinite(nll_sum) and np.isfinite(brier_sum), 'H4_SCORE_PROPER_FINITE')
        else: nll_sum = brier_sum = None
        auc = {}
        for j, name in enumerate(_H4_PREFERENCE_CLASSES):
            positive = y == j; pos = int(positive.sum()); neg = scored - pos
            auc[name] = {'positive_count': pos, 'negative_count': neg,
                'AUC': metrics.exact_auc(log_prob[:, j], positive) if pos and neg else None,
                'status': 'KNOWN' if pos and neg else 'UNKNOWN_NO_BOTH_CLASSES'}
        return {'known_count': scored, 'NLL_sum': nll_sum, 'NLL': nll_sum / scored if scored else None,
            'multiclass_Brier_sum': brier_sum, 'multiclass_Brier': brier_sum / scored if scored else None,
            'OVR_AUC': auc}
    own = scores(logp, p)
    frozen = scores(np.broadcast_to(np.log(probabilities), (scored, 3)), np.broadcast_to(probabilities, (scored, 3)))
    choices = {name: prediction == j for j, name in enumerate(_H4_PREFERENCE_CLASSES)}
    choices.update(exact_tie=prediction == -1, unavailable=prediction == -2)
    support = {name: {'known': int((mask & target_known).sum()), 'UNKNOWN': int((mask & ~target_known).sum())}
        for name, mask in choices.items()}
    return _seal({'schema_version': _H4_PREFERENCE_SCHEMA + '_fixed_output_scores', 'class_order': list(_H4_PREFERENCE_CLASSES),
        'full_rows': n, 'known_rows': int(target_known.sum()), 'unknown_rows': int((~target_known).sum()),
        'prediction_valid_rows': int(valid.sum()), 'known_valid_rows': scored,
        'known_unavailable_rows': int((target_known & ~valid).sum()),
        'true_class_counts': np.bincount(target_class[target_known], minlength=3).tolist(),
        'prediction_counts': {name: int(mask.sum()) for name, mask in choices.items()}, 'forecast_target_support': support,
        'model': own, 'own_FIT_prior': frozen,
        'model_minus_prior': {k: own[k] - frozen[k] if scored else None for k in ('NLL', 'multiclass_Brier')},
        'FIT_prior_contract_sha256': prior['contract_sha256'], 'proper_cohort': 'same_target_known_and_forecast_valid_rows',
        'OVR_rank': 'stable_float64_logsoftmax_class_probability_not_raw_logit',
        'Brier_definition': 'sum_of_three_squared_probability_errors_no_division_by_three',
        'exact_prediction_ties': 'separate_no_unique_prediction_not_UNRESOLVED',
        'target_statistics_fits': 0, 'model_constructions': 0, 'NN_forwards': 0,
        'predictive_edge_proven': False, 'realized_economics_proven': False})


def h4_factored_preference_log_probabilities(component_logits):
    """F64 joint posterior from actual F32 [event, UP-given-event] primitives."""
    z = component_logits
    _need(isinstance(z, np.ndarray) and z.dtype == np.float32 and z.ndim == 2
        and z.shape[1] == 2 and np.isfinite(z).all(), 'H4_FACTORED_POSTERIOR_PRIMITIVES')
    e, s = z.astype(np.float64).T
    event, up, down = -np.logaddexp(0., -e), -np.logaddexp(0., -s), -np.logaddexp(0., s)
    logp = np.column_stack((event + up, event + down, -np.logaddexp(0., e)))
    mass = np.exp(logp).sum(axis=1, dtype=np.float64); tolerance = 4 * np.finfo(np.float64).eps
    _need(np.isfinite(logp).all() and np.all((mass >= 1. - tolerance) & (mass <= 1. + tolerance)),
        'H4_FACTORED_POSTERIOR_NORMALIZED')
    return logp


def h4_factored_preference_forecast(*, component_logits, prediction_valid):
    """Same unique joint argmax using stable pairwise odds; -1 tie, -2 unavailable."""
    z, valid = component_logits, prediction_valid
    _need(isinstance(z, np.ndarray) and z.dtype == np.float32 and z.ndim == 2 and z.shape[1] == 2
        and isinstance(valid, np.ndarray) and valid.dtype == np.bool_ and valid.shape == (len(z), 1),
        'H4_FACTORED_FORECAST_AXES')
    good = valid[:, 0]; _need(np.isfinite(z[good]).all(), 'H4_FACTORED_FORECAST_FINITE')
    forecast = np.full(len(z), -2, np.int64)
    if good.any():
        ev, s = z[good].astype(np.float64).T
        up = ev - np.logaddexp(0., -s); down = ev - np.logaddexp(0., s)
        choice = np.full(int(good.sum()), -1, np.int64)
        choice[(s > 0) & (up > 0)] = 0; choice[(s < 0) & (down > 0)] = 1
        choice[(ev <= 0) | ((up < 0) & (down < 0))] = 2
        forecast[good] = choice
    return forecast


def h4_factored_preference_score_sums(*, component_logits, prediction_valid, target_class,
        target_known, class_prior, initial_component_logits_float32=None):
    """Pure unchanged joint proper/argmax semantics plus conditional-side diagnostics."""
    prior = class_prior
    _need(prior['contract_sha256'] == _sha({k: v for k, v in prior.items() if k != 'contract_sha256'})
        and prior['schema_version'] == _H4_PREFERENCE_SCHEMA + '_FIT_class_prior'
        and prior['class_order'] == list(_H4_PREFERENCE_CLASSES), 'H4_FACTORED_SCORE_OWN_PRIOR')
    counts = prior['class_counts']; probabilities = np.asarray(prior['probabilities'], np.float64)
    _need(type(counts) is list and len(counts) == 3 and all(type(v) is int and v > 0 for v in counts)
        and type(prior['known_rows']) is int and prior['known_rows'] == sum(counts)
        and type(prior['rows']) is int and type(prior['unknown_rows']) is int
        and prior['rows'] == prior['known_rows'] + prior['unknown_rows'] and prior['unknown_rows'] >= 0
        and probabilities.shape == (3,) and np.isfinite(probabilities).all()
        and np.array_equal(probabilities, np.asarray(counts, np.float64) / np.float64(sum(counts)))
        and np.all((probabilities > 0) & (probabilities < 1)), 'H4_FACTORED_SCORE_FROZEN_PRIOR_COUNTS')
    _need(isinstance(component_logits, np.ndarray) and component_logits.dtype == np.float32
        and component_logits.ndim == 2 and component_logits.shape[1] == 2 and len(component_logits) > 0,
        'H4_FACTORED_SCORE_COMPONENT_AXIS')
    n = len(component_logits)
    _need(isinstance(prediction_valid, np.ndarray) and prediction_valid.dtype == np.bool_ and prediction_valid.shape == (n, 1)
        and isinstance(target_class, np.ndarray) and target_class.dtype == np.int64 and target_class.shape == (n,)
        and isinstance(target_known, np.ndarray) and target_known.dtype == np.bool_ and target_known.shape == (n,)
        and np.isin(target_class[target_known], (0, 1, 2)).all() and np.all(target_class[~target_known] == -1),
        'H4_FACTORED_SCORE_TARGET_VALIDITY_AXES')
    valid = prediction_valid[:, 0]
    valid_logp = h4_factored_preference_log_probabilities(component_logits[valid])
    prediction = h4_factored_preference_forecast(component_logits=component_logits, prediction_valid=prediction_valid)
    selected = target_known & valid; y = target_class[selected]; scored = int(selected.sum())
    z = component_logits[selected].astype(np.float64); lp = valid_logp[target_known[valid]]
    count64 = np.asarray(counts, np.float64); side_counts = count64[:2]
    side_prior = side_counts / side_counts.sum(dtype=np.float64)
    exact_bias = np.array([np.log(side_counts.sum(dtype=np.float64) / count64[2]),
        np.log(count64[0] / count64[1])], np.float64)
    encoded = exact_bias.astype(np.float32)
    if initial_component_logits_float32 is not None:
        initial = initial_component_logits_float32
        _need(isinstance(initial, np.ndarray) and initial.dtype == np.float32 and initial.shape == (2,)
            and np.array_equal(initial, encoded), 'H4_FACTORED_SCORE_ANALYTIC_INITIAL')
    initial_lp = h4_factored_preference_log_probabilities(encoded[None])[0]

    def joint(logp, probability):
        if scored:
            nll_sum = float((-logp[np.arange(scored), y]).sum(dtype=np.float64))
            brier_sum = float(np.square(probability - np.eye(3, dtype=np.float64)[y]).sum(axis=1).sum(dtype=np.float64))
            _need(np.isfinite(nll_sum) and np.isfinite(brier_sum), 'H4_FACTORED_SCORE_PROPER_FINITE')
        else: nll_sum = brier_sum = None
        auc = {}
        for j, name in enumerate(_H4_PREFERENCE_CLASSES):
            positive = y == j; pos = int(positive.sum()); neg = scored - pos
            other = [k for k in range(3) if k != j]
            rank = logp[:, j] - np.logaddexp(logp[:, other[0]], logp[:, other[1]])
            auc[name] = {'positive_count': pos, 'negative_count': neg,
                'AUC': metrics.exact_auc(rank, positive) if pos and neg else None,
                'status': 'KNOWN' if pos and neg else 'UNKNOWN_NO_BOTH_CLASSES'}
        return {'known_count': scored, 'NLL_sum': nll_sum, 'NLL': nll_sum / scored if scored else None,
            'multiclass_Brier_sum': brier_sum, 'multiclass_Brier': brier_sum / scored if scored else None,
            'OVR_AUC': auc}

    own = joint(lp, np.exp(lp))
    frozen = joint(np.broadcast_to(np.log(probabilities), (scored, 3)), np.broadcast_to(probabilities, (scored, 3)))
    initial_joint = joint(np.broadcast_to(initial_lp, (scored, 3)), np.broadcast_to(np.exp(initial_lp), (scored, 3)))
    side = y != 2; side_y = y[side]; side_n = len(side_y)

    def conditional(logp, probability, rank):
        pos = int((side_y == 0).sum()); neg = side_n - pos
        nll = float((-logp[np.arange(side_n), side_y]).sum(dtype=np.float64)) if side_n else None
        brier = float(np.square(probability - np.eye(2, dtype=np.float64)[side_y]).sum(axis=1).sum(dtype=np.float64)) if side_n else None
        return {'known_count': side_n, 'NLL_sum': nll, 'NLL': nll / side_n if side_n else None,
            'two_class_Brier_sum': brier, 'two_class_Brier': brier / side_n if side_n else None,
            'UP_AUC': metrics.exact_auc(rank, side_y == 0) if pos and neg else None,
            'UP_count': pos, 'DOWN_count': neg, 'AUC_status': 'KNOWN' if pos and neg else 'UNKNOWN_NO_BOTH_CLASSES'}

    def side_score(s):
        logp = np.column_stack((-np.logaddexp(0., -s), -np.logaddexp(0., s)))
        return conditional(logp, np.exp(logp), s)

    own_side = side_score(z[side, 1])
    frozen_side = conditional(np.broadcast_to(np.log(side_prior), (side_n, 2)),
        np.broadcast_to(side_prior, (side_n, 2)), np.full(side_n, exact_bias[1], np.float64))
    initial_side = side_score(np.full(side_n, np.float64(encoded[1]), np.float64))

    def chain(components, proper):
        event = float(np.logaddexp(0., np.where(side, -components[:, 0], components[:, 0])).sum(dtype=np.float64)) if scored else None
        side_sum = float(np.logaddexp(0., np.where(side_y == 0, -components[side, 1], components[side, 1])).sum(dtype=np.float64)) if scored else None
        total = event + side_sum if scored else None
        return {'known_count': scored, 'conditional_count': side_n, 'event_NLL_sum': event,
            'conditional_side_NLL_sum': side_sum, 'chain_NLL_sum': total,
            'chain_NLL': total / scored if scored else None,
            'joint_NLL_sum_minus_chain_NLL_sum': proper['NLL_sum'] - total if scored else None}

    choices = {name: prediction == j for j, name in enumerate(_H4_PREFERENCE_CLASSES)}
    choices.update(exact_tie=prediction == -1, unavailable=prediction == -2)
    support = {name: {'known': int((mask & target_known).sum()), 'UNKNOWN': int((mask & ~target_known).sum())}
        for name, mask in choices.items()}
    return _seal({'schema_version': _H4_PREFERENCE_SCHEMA + '_factored_fixed_output_scores',
        'class_order': list(_H4_PREFERENCE_CLASSES), 'component_order': ['PREFERENCE_EVENT', 'UP_GIVEN_PREFERENCE_EVENT'],
        'full_rows': n, 'known_rows': int(target_known.sum()), 'unknown_rows': int((~target_known).sum()),
        'prediction_valid_rows': int(valid.sum()), 'known_valid_rows': scored,
        'known_unavailable_rows': int((target_known & ~valid).sum()),
        'true_class_counts': np.bincount(target_class[target_known], minlength=3).tolist(),
        'prediction_counts': {name: int(mask.sum()) for name, mask in choices.items()}, 'forecast_target_support': support,
        'model': own, 'own_FIT_prior': frozen, 'encoded_INITIAL': initial_joint,
        'initial_component_logits_float32': encoded.tolist(),
        'model_minus_prior': {k: own[k] - frozen[k] if scored else None for k in ('NLL', 'multiclass_Brier')},
        'model_minus_encoded_INITIAL': {k: own[k] - initial_joint[k] if scored else None for k in ('NLL', 'multiclass_Brier')},
        'conditional_UP_DOWN': {'cohort': 'retrospective_true_UP_or_DOWN_and_forecast_valid_only',
            'selected_rows': side_n, 'selected_mask_sha256': metrics.digest(selected & np.isin(target_class, (0, 1))),
            'excluded_true_UNRESOLVED_rows': int((target_known & (target_class == 2)).sum()),
            'excluded_UNKNOWN_rows': int((~target_known).sum()),
            'excluded_true_UP_DOWN_unavailable_rows': int((target_known & ~valid & np.isin(target_class, (0, 1))).sum()),
            'model': own_side, 'own_FIT_prior_renormalized_original_counts': frozen_side, 'encoded_INITIAL': initial_side,
            'model_minus_prior': {k: own_side[k] - frozen_side[k] if side_n else None for k in ('NLL', 'two_class_Brier')},
            'frozen_prior_original_counts_UP_DOWN': counts[:2], 'frozen_prior_probabilities_UP_DOWN': side_prior.tolist(),
            'UP_AUC_rank': 'float64_primitive_side_logit_s',
            'Brier_definition': 'sum_of_two_squared_probability_errors_no_division_by_two',
            'forecast_rule_changed': False, 'target_statistics_fits': 0, 'later_generalization_proven': False},
        'joint_NLL_chain_rule': {'model': chain(z, own),
            'own_FIT_prior': chain(np.broadcast_to(exact_bias, (scored, 2)), frozen),
            'encoded_INITIAL': chain(np.broadcast_to(encoded.astype(np.float64), (scored, 2)), initial_joint),
            'normalization': 'event_plus_event_conditional_side_sum_over_same_full_known_valid_count',
            'extra_head_weights': False, 'separate_side_count_normalization': False},
        'FIT_prior_contract_sha256': prior['contract_sha256'], 'proper_cohort': 'same_target_known_and_forecast_valid_rows',
        'OVR_rank': 'stable_float64_log_p_class_minus_logaddexp_other_class_log_probabilities',
        'Brier_definition': 'sum_of_three_squared_probability_errors_no_division_by_three',
        'posterior_probability_sum_tolerance': float(4 * np.finfo(np.float64).eps),
        'posterior_clipping_or_joint_renormalization': False,
        'joint_argmax_comparisons': 'UP_DOWN=s;UP_UNRES=e-logaddexp(0,-s);DOWN_UNRES=e-logaddexp(0,s)',
        'exact_prediction_ties': 'separate_no_unique_prediction_not_UNRESOLVED',
        'target_statistics_fits': 0, 'model_constructions': 0, 'NN_forwards': 0,
        'forecast_rule_changed': False, 'predictive_edge_proven': False, 'realized_economics_proven': False})


_H4_SCORE_PATH_KEYS = _H4_PREFERENCE_SOURCE_KEYS + ('mfe_bps', 'pre_mfe_mae_lower_bps', 'pre_mfe_mae_upper_bps')
_H4_ASSOCIATION_KEYS = ('assigned_leg_index', 'association_known', 'association_positive', 'phase_before0_after1')


def _h4_preference_score_source(source_arrays, source_certificate, task, max_rows, *, with_bps):
    """Original supplied SCORE views only; raw bps uses path, ATR uses path&scale."""
    from gx1.audit.native_m5_price_path_readout_v1 import _clock
    cert = source_certificate; keys = _H4_SCORE_PATH_KEYS if with_bps else _H4_PREFERENCE_SOURCE_KEYS
    _need(set(source_arrays) == set(keys) and cert['fold_id'] == 'F1' and cert['population_role'] == 'SCORE'
        and cert['M1_used'] is False and cert['TEST_rows'] == 0
        and cert['model_schema'] == task['source_schema'] and cert['target_contract_sha256'] == task['original_target_contract_sha256']
        and all(type(cert[k]) is int for k in ('rows', 'lower_ns', 'upper_ns'))
        and task['fit_cutoff_ns'] <= cert['lower_ns'] < cert['upper_ns']
        and cert['lower_ns'] % TICK_NS == cert['upper_ns'] % TICK_NS == 0, 'H4_SCORE_ORIGINAL_POPULATION')
    _direction_bound_arrays(source_arrays, cert['array_headers'], keys)
    issue, rows = source_arrays['issue_ns'], source_arrays['source_rows']; _clock(issue, max_rows); n = len(issue)
    _need(n == cert['rows'] and rows.dtype == np.int64 and rows.shape == (n,) and np.all(rows >= 0)
        and np.all(np.diff(rows) > 0) and np.all(issue >= cert['lower_ns']) and np.all(issue < cert['upper_ns'])
        and np.all(issue <= np.iinfo(np.int64).max - task['horizon_ns'])
        and metrics.digest(issue) == cert['issue_ns_sha256'] and metrics.digest(rows) == cert['source_rows_sha256'], 'H4_SCORE_FULL_AXIS')
    endpoint = source_arrays['endpoint_ns']; path, mature, scale = (source_arrays[k] for k in ('path_observed', 'path_mature', 'scale_known'))
    _need(endpoint.dtype == np.int64 and endpoint.shape == (n, 5) and np.array_equal(endpoint[:, 3], issue + task['horizon_ns'])
        and all(a.dtype == np.bool_ and a.shape == (n, 5) for a in (path, mature, scale))
        and np.array_equal(mature[:, 3], endpoint[:, 3] < cert['upper_ns']) and not np.any(path[:, 3] & ~mature[:, 3]), 'H4_SCORE_ENDPOINT_MATURITY')
    known = path[:, 3] & scale[:, 3]; paths = {}
    for unit in (('atr', 'bps') if with_bps else ('atr',)):
        direct = []
        for side in (0, 1):
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                a = source_arrays[field + '_' + unit]
                _need(a.dtype == np.float64 and a.shape == (n, 5, 2), 'H4_SCORE_DIRECT_AXES')
                direct.append(a[:, 3, side])
        direct = np.column_stack(direct); observed = known if unit == 'atr' else path[:, 3]
        mask6 = np.repeat(observed[:, None], 6, axis=1)
        _need(np.array_equal(np.isfinite(direct), mask6) and np.isnan(direct[~mask6]).all()
            and np.all(direct[observed][:, [1, 4]] >= 0)
            and np.all(direct[observed][:, [2, 5]] >= direct[observed][:, [1, 4]]), 'H4_SCORE_RAW_PATH_DOMAIN:' + unit)
        paths[unit] = direct
    regression, mask, available = (source_arrays[k] for k in ('regression', 'regression_mask', 'regression_available_ns'))
    known6 = np.repeat(known[:, None], 6, axis=1); cols = task['source_coordinate_columns']
    _need(regression.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
        and regression.shape == mask.shape == available.shape == (n, 35)
        and np.array_equal(mask[:, cols], known6) and np.array_equal(regression[:, cols], paths['atr'], equal_nan=True)
        and np.array_equal(available[:, cols], np.where(known6, endpoint[:, 3, None], -1))
        and np.all(endpoint[known, 3] < cert['upper_ns']), 'H4_SCORE_SIX_VALUE_MASK_AVAILABILITY')
    return issue, rows, known, paths


def project_h4_preference_score_targets(*, source_arrays, source_certificate, source_certificate_ref,
        source_schema, source_schema_ref, fit_task_contract, fit_target_certificate, fit_class_prior,
        max_rows, expected_known_rows):
    """Own SCORE projection from original outcomes; never refit/relabel own FIT."""
    from gx1.models import native_m5_conditional_direction_v1 as owner
    task, fit_cert, prior, _ = owner._h4_preference_model_data(fit_task_contract, fit_target_certificate, fit_class_prior)
    schema = owner._sealed(source_schema, 'H4_SCORE_SCHEMA_SEAL'); cert = source_certificate
    cert_ref, schema_ref = map(owner._relative_path_ref, (source_certificate_ref, source_schema_ref))
    _need(cert['model_schema'] == schema_ref == task['source_schema'] and schema['fold_id'] == 'F1'
        and schema['contract_sha256'] == cert['target_contract_sha256'] == task['original_target_contract_sha256']
        and schema['base_target_contract_sha256'] == task['issue_path_contract_sha256']
        and schema['timeframes'] == list(TIMEFRAMES) and schema['side_order'] == ['UP', 'DOWN']
        and schema['model_input'] is False and schema['unknown_float'] == 'NaN_with_false_mask'
        and len(schema['regression_names']) == len(set(schema['regression_names'])) == len(schema['regression']) == 35
        and schema['regression_names'] == [c['name'] for c in schema['regression']]
        and all({'column': c['column'], **schema['regression'][c['column']]} == c for c in task['source_coordinates']), 'H4_SCORE_FROZEN_SOURCE_SCHEMA')
    issue, rows, known, paths = _h4_preference_score_source(source_arrays, cert, task, max_rows, with_bps=False)
    _need(type(expected_known_rows) is int and int(known.sum()) == expected_known_rows, 'H4_SCORE_EXPECTED_SUPPORT')
    observed = paths['atr'][known]; labels = np.full(len(issue), -1, np.int64)
    up = (observed[:, 0] > observed[:, 3]) & (observed[:, 2] < observed[:, 5])
    down = (observed[:, 0] < observed[:, 3]) & (observed[:, 2] > observed[:, 5])
    labels[known] = np.where(up, 0, np.where(down, 1, 2)); active = np.flatnonzero(known).astype(np.int64)
    targets = {'issue_ns': issue.copy(), 'source_rows': rows.copy(), 'preference_class': labels,
        'preference_mask': known.copy(), 'preference_available_ns': np.where(known, source_arrays['endpoint_ns'][:, 3], -1)}
    value = {'schema_version': _H4_PREFERENCE_SCHEMA + '_SCORE_target_certificate', 'fold_id': 'F1', 'population_role': 'SCORE',
        'class_order': list(_H4_PREFERENCE_CLASSES), 'fit_task_contract_sha256': task['contract_sha256'],
        'fit_target_certificate_sha256': fit_cert['contract_sha256'], 'fit_class_prior_sha256': prior['contract_sha256'],
        'fit_cutoff_ns': task['fit_cutoff_ns'], 'source_arrays': owner._relative_path_ref(cert['arrays']),
        'source_certificate': cert_ref, 'source_schema': schema_ref, 'source_certificate_semantic_sha256': _sha(cert),
        'original_target_contract_sha256': task['original_target_contract_sha256'], 'source_coordinates': task['source_coordinates'],
        'rows': len(issue), 'known_rows': len(active), 'unknown_rows': len(issue) - len(active),
        'class_counts': np.bincount(labels[known], minlength=3).tolist(), 'lower_ns': cert['lower_ns'], 'upper_ns': cert['upper_ns'],
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
        'common_known_mask_sha256': metrics.digest(known), 'active_SCORE_rows_sha256': metrics.digest(active),
        'array_headers': {k: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': metrics.digest(a)} for k, a in targets.items()},
        'target_statistics_fits': 0, 'input_normalization_refit': False, 'model_constructions': 0, 'NN_forwards': 0,
        'optimizer_updates': 0, 'TEST_rows': 0, 'new_target_materializations': 1}
    return targets, _seal(value)


_H4_PATH_CONTROLS = ('original_primary_linear_logistic_H4_raw_coordinate_reference', 'native_full_direction',
    'frozen_probe', 'lightgbm_side', 'linear_logistic', 'patch', 'tcn')


def review_h4_preference_outputs(*, predictions, prediction_array_headers, model_contract,
        targets, target_certificate, source_arrays, source_certificate, fit_task_contract,
        fit_target_certificate, fit_class_prior, path_summary_quantiles, max_rows, provenance,
        controls, episode_context, episode_association):
    return _review_h4_preference_outputs(predictions=predictions, prediction_array_headers=prediction_array_headers, model_contract=model_contract, targets=targets, target_certificate=target_certificate, source_arrays=source_arrays, source_certificate=source_certificate, fit_task_contract=fit_task_contract, fit_target_certificate=fit_target_certificate, fit_class_prior=fit_class_prior, path_summary_quantiles=path_summary_quantiles, max_rows=max_rows, provenance=provenance, controls=controls, episode_context=episode_context, episode_association=episode_association)


def review_h4_factored_preference_outputs(*, predictions, prediction_array_headers, model_contract,
        targets, target_certificate, source_arrays, source_certificate, fit_task_contract,
        fit_target_certificate, fit_class_prior, path_summary_quantiles, max_rows, provenance,
        controls, episode_context, episode_association, matched_original_predictions,
        matched_original_array_headers, matched_original_model_contract):
    return _review_h4_preference_outputs(predictions=predictions, prediction_array_headers=prediction_array_headers, model_contract=model_contract, targets=targets, target_certificate=target_certificate, source_arrays=source_arrays, source_certificate=source_certificate, fit_task_contract=fit_task_contract, fit_target_certificate=fit_target_certificate, fit_class_prior=fit_class_prior, path_summary_quantiles=path_summary_quantiles, max_rows=max_rows, provenance=provenance, controls=controls, episode_context=episode_context, episode_association=episode_association,
        _factored=True, matched_original_predictions=matched_original_predictions,
        matched_original_array_headers=matched_original_array_headers,
        matched_original_model_contract=matched_original_model_contract)


def _review_h4_preference_outputs(*, predictions, prediction_array_headers, model_contract,
        targets, target_certificate, source_arrays, source_certificate, fit_task_contract,
        fit_target_certificate, fit_class_prior, path_summary_quantiles, max_rows, provenance,
        controls, episode_context, episode_association, _factored=False, matched_original_predictions=None,
        matched_original_array_headers=None, matched_original_model_contract=None):
    """Fixed SCORE evidence; grouped q90 close-state outcomes are a distinct diagnostic."""
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.audit import native_m5_price_path_episode_v1 as episode
    from gx1.audit.native_m5_price_path_readout_v1 import _ref
    task, fit_cert, prior, encoded = owner._h4_preference_model_data(fit_task_contract, fit_target_certificate, fit_class_prior)
    cert = owner._sealed(target_certificate, 'H4_READOUT_SCORE_CERTIFICATE'); spec = owner._sealed(model_contract, 'H4_READOUT_MODEL')
    required_refs = ('source_arrays', 'source_certificate', 'source_schema', 'fit_task_contract', 'fit_target_certificate',
        'fit_class_prior', 'design', 'reference_projection', 'context_result', 'context_arrays', 'association_result', 'association_arrays')
    _need(type(provenance) is dict and set(required_refs) <= set(provenance), 'H4_READOUT_PROVENANCE_KEYS')
    refs = {k: _ref(provenance[k]) for k in required_refs}
    _need(cert['schema_version'] == _H4_PREFERENCE_SCHEMA + '_SCORE_target_certificate'
        and cert['population_role'] == 'SCORE' and cert['fold_id'] == 'F1'
        and spec['schema_version'] == (owner.H4_FACTORED_PREFERENCE_MODEL_SCHEMA if _factored else owner.H4_PREFERENCE_MODEL_SCHEMA)
        and spec['model_function'] == (owner.H4_FACTORED_PREFERENCE_MODEL_FUNCTION if _factored else owner.H4_PREFERENCE_MODEL_FUNCTION)
        and cert['fit_task_contract_sha256'] == spec['task_contract_sha256'] == task['contract_sha256']
        and cert['fit_target_certificate_sha256'] == spec['target_certificate_sha256'] == fit_cert['contract_sha256']
        and cert['fit_class_prior_sha256'] == spec['fit_class_prior_sha256'] == prior['contract_sha256']
        and cert['class_order'] == spec['class_order'] == list(_H4_PREFERENCE_CLASSES)
        and spec['fit_class_probabilities_float64'] == prior['probabilities']
        and (_factored or spec['initial_logits_float32'] == encoded)
        and cert['fit_cutoff_ns'] == spec['fit_cutoff_ns'] == task['fit_cutoff_ns']
        and cert['source_coordinates'] == task['source_coordinates']
        and cert['original_target_contract_sha256'] == task['original_target_contract_sha256']
        and cert['source_certificate_semantic_sha256'] == _sha(source_certificate)
        and refs['fit_task_contract'] == prior['task_contract']
        and refs['source_arrays'] == cert['source_arrays'] == source_certificate['arrays']
        and refs['source_certificate'] == cert['source_certificate']
        and refs['source_schema'] == cert['source_schema'] == task['source_schema'], 'H4_READOUT_OWN_BINDINGS')
    _need(type(path_summary_quantiles) in (list, tuple)
        and all(type(q) in (int, float) for q in path_summary_quantiles)
        and list(path_summary_quantiles) == [0., .5, .9, .95, .99, 1.], 'H4_READOUT_FIXED_QUANTILES')
    issue, rows, known, paths = _h4_preference_score_source(source_arrays, source_certificate, task, max_rows, with_bps=True)
    n = len(issue); headers = cert['array_headers']; logit_key = 'h4_preference_component_logits' if _factored else 'h4_preference_logits'
    pk = ('issue_ns', 'source_rows', logit_key, 'h4_preference_prediction_valid')
    _need(set(targets) == set(headers) == set(_H4_PREFERENCE_TARGET_KEYS) and set(predictions) == set(pk), 'H4_READOUT_PACKET_KEYS')
    _direction_bound_arrays(targets, headers, _H4_PREFERENCE_TARGET_KEYS); _direction_bound_arrays(predictions, prediction_array_headers, pk)
    labels, mask, available = (targets[k] for k in ('preference_class', 'preference_mask', 'preference_available_ns'))
    active = np.flatnonzero(known).astype(np.int64)
    _need(all(np.array_equal(packet['issue_ns'], issue) and np.array_equal(packet['source_rows'], rows) for packet in (targets, predictions))
        and cert['rows'] == n and cert['lower_ns'] == source_certificate['lower_ns'] and cert['upper_ns'] == source_certificate['upper_ns']
        and labels.dtype == available.dtype == np.int64 and mask.dtype == np.bool_ and labels.shape == mask.shape == available.shape == (n,)
        and np.array_equal(mask, known) and np.all(labels[~known] == -1) and np.isin(labels[known], (0, 1, 2)).all()
        and np.array_equal(available, np.where(known, source_arrays['endpoint_ns'][:, 3], -1))
        and cert['known_rows'] == len(active) and cert['unknown_rows'] == n-len(active)
        and cert['class_counts'] == np.bincount(labels[known], minlength=3).tolist()
        and cert['common_known_mask_sha256'] == metrics.digest(known) and cert['active_SCORE_rows_sha256'] == metrics.digest(active)
        and cert['issue_ns_sha256'] == metrics.digest(issue) and cert['source_rows_sha256'] == metrics.digest(rows), 'H4_READOUT_TARGET_AXES_SUPPORT')
    observed = paths['atr'][known]
    _need(np.array_equal(labels[known] == 0, (observed[:, 0] > observed[:, 3]) & (observed[:, 2] < observed[:, 5]))
        and np.array_equal(labels[known] == 1, (observed[:, 0] < observed[:, 3]) & (observed[:, 2] > observed[:, 5])), 'H4_READOUT_LABEL_FORMULA')
    logits, valid = predictions[logit_key], predictions['h4_preference_prediction_valid']
    good = valid[:, 0]
    if _factored:
        _need(spec['factorization_design_ref'] == owner.H4_FACTORIZATION_DESIGN_REF
            and spec['component_order'] == list(owner.H4_PREFERENCE_COMPONENTS), 'H4_FACTORED_READOUT_MODEL')
        proper = h4_factored_preference_score_sums(component_logits=logits, prediction_valid=valid,
            target_class=labels, target_known=known, class_prior=prior,
            initial_component_logits_float32=np.asarray(spec['initial_component_logits_float32'], np.float32))
        initial = {'model': proper['encoded_INITIAL']}
        forecast = h4_factored_preference_forecast(component_logits=logits, prediction_valid=valid)
    else:
        proper = h4_preference_score_sums(logits=logits, prediction_valid=valid, target_class=labels, target_known=known, class_prior=prior)
        initial = h4_preference_score_sums(logits=np.broadcast_to(np.asarray(encoded, np.float32), (n, 3)),
            prediction_valid=valid, target_class=labels, target_known=known, class_prior=prior)
        forecast = np.full(n, -2, np.int64)
        if good.any():
            z = logits[good]; unique = (z == z.max(axis=1, keepdims=True)).sum(axis=1) == 1
            forecast[good] = np.where(unique, z.argmax(axis=1), -1)
    status_codes = {'UP': 0, 'DOWN': 1, 'UNRESOLVED': 2, 'exact_tie': -1, 'unavailable': -2}
    def support(direction, population):
        return {name: {'issues': int(((direction == code) & population).sum()),
            'known': int(((direction == code) & population & known).sum()),
            'UNKNOWN': int(((direction == code) & population & ~known).sum())} for name, code in status_codes.items()}
    own_side = np.where(forecast == 0, 0, 1); combined = ((forecast == 0) | (forecast == 1)) & known
    up, down = (forecast == 0) & known, (forecast == 1) & known
    def path_report(take, choices, weights=None):
        result = {'issues': int(take.sum()), 'mask_sha256': metrics.digest(take), 'references': {}}
        for name, side in choices.items():
            result['references'][name] = {}
            for unit, direct in paths.items():
                vals = {field: direct[np.flatnonzero(take), 3 * side[take] + j]
                    for j, field in enumerate(('MFE', 'pre_MFE_MAE_lower', 'pre_MFE_MAE_upper'))}
                result['references'][name][unit] = {field: (_direction_summary(values, path_summary_quantiles) if weights is None
                    else _direction_weighted_summary(values, weights, path_summary_quantiles)) for field, values in vals.items()}
        result['quantile_convention'] = 'linear sample quantiles' if weights is None else 'inverse F64 weighted ECDF, no interpolation'
        return result
    naive = {'alwaysLONG_PRIMARY': np.zeros(n, np.int64), 'alwaysDOWN': np.ones(n, np.int64)}
    choices = {'own_chosen': own_side, **naive, 'opposite_own_side': 1-own_side}
    main = {name: path_report(take, choices) for name, take in (('combined_UP_DOWN', combined), ('forecast_UP', up), ('forecast_DOWN', down))}
    months = issue.astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    main['per_UTC_month'] = {month: path_report(combined & (months == month), choices) for month in np.unique(months)}
    _need(type(controls) is dict and set(controls) == set(_H4_PATH_CONTROLS), 'H4_READOUT_SEVEN_CONTROL_NAMES')
    control_reports = {}
    for name in _H4_PATH_CONTROLS:
        packet = controls[name]; arrays, ah, cp = (packet[k] for k in ('arrays', 'array_headers', 'provenance'))
        ck = ('issue_ns', 'source_rows', 'direction_class')
        _need(set(arrays) == set(ah) == set(ck), 'H4_READOUT_CONTROL_KEYS')
        _direction_bound_arrays(arrays, ah, ck); direction = arrays['direction_class']
        _need(direction.dtype == np.int64 and direction.shape == (n,) and np.isin(direction, tuple(status_codes.values())).all()
            and np.array_equal(arrays['issue_ns'], issue) and np.array_equal(arrays['source_rows'], rows), 'H4_READOUT_CONTROL_AXIS')
        _ref(cp['source_prediction']); _ref(cp['source_result']); raw_headers = cp['source_array_headers']
        _need(all(raw_headers[k][field] == source_certificate['array_headers'][k][field]
            for k in ('issue_ns', 'source_rows') for field in ('shape', 'dtype', 'sha256')), 'H4_READOUT_CONTROL_SOURCE_AXIS')
        if name == _H4_PATH_CONTROLS[0]:
            _need(cp['projection'] == name and raw_headers['regression']['shape'] == raw_headers['regression_prediction_valid']['shape'] == [n, 35]
                and raw_headers['regression']['dtype'] == '<f8' and raw_headers['regression_prediction_valid']['dtype'] == '|b1', 'H4_READOUT_PRIMARY_RAW_COORDINATES')
            negative = cp['negative_raw_MAE_predictions']
            _need(set(negative) == {'UP', 'DOWN', 'either'} and all(type(v) is int and 0 <= v <= n for v in negative.values())
                and max(negative['UP'], negative['DOWN']) <= negative['either'] <= negative['UP']+negative['DOWN'], 'H4_READOUT_RAW_NEGATIVE_MAE_COUNTS')
        else:
            _need(cp['projection'] == 'original_H1_conditional_logit_sign'
                and raw_headers['conditional_side_logits']['shape'] == raw_headers['conditional_side_prediction_valid']['shape'] == [n, 1]
                and raw_headers['conditional_side_logits']['dtype'] in ('<f4', '<f8')
                and raw_headers['conditional_side_prediction_valid']['dtype'] == '|b1', 'H4_READOUT_ORIGINAL_H1_REFERENCE')
        common = combined & ((direction == 0) | (direction == 1)); side = np.where(direction == 0, 0, 1)
        control_reports[name] = {'full_axis_support': support(direction, np.ones(n, bool)),
            'on_candidate_primary_cohort': support(direction, combined), 'common_directional_rows': int(common.sum()),
            'same_intersection_paths': path_report(common, {'own_chosen': own_side, 'control_chosen': side, **naive}),
            'source_provenance': cp, 'derived_direction_headers': ah, 'proper_score_comparison': False}
    if _factored:
        original = owner._sealed(matched_original_model_contract, 'H4_FACTORED_ORIGINAL_MODEL')
        _need(original['schema_version'] == owner.H4_PREFERENCE_MODEL_SCHEMA
            and original['model_function'] == owner.H4_PREFERENCE_MODEL_FUNCTION
            and spec['parent_model_contract_sha256'] == original['contract_sha256']
            and original['initial_logits_float32'] == encoded, 'H4_FACTORED_MATCHED_ORIGINAL_MODEL')
        oldkeys = ('issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid')
        _need(set(matched_original_predictions) == set(oldkeys), 'H4_FACTORED_ORIGINAL_KEYS')
        _direction_bound_arrays(matched_original_predictions, matched_original_array_headers, oldkeys)
        _need(np.array_equal(matched_original_predictions['issue_ns'], issue)
            and np.array_equal(matched_original_predictions['source_rows'], rows), 'H4_FACTORED_ORIGINAL_AXIS')
        oldlogits = matched_original_predictions['h4_preference_logits']; oldvalid = matched_original_predictions['h4_preference_prediction_valid']
        oldproper = h4_preference_score_sums(logits=oldlogits, prediction_valid=oldvalid,
            target_class=labels, target_known=known, class_prior=prior)
        oldforecast = np.full(n, -2, np.int64); oldgood = oldvalid[:, 0]
        if oldgood.any():
            oz = oldlogits[oldgood]; unique = (oz == oz.max(axis=1, keepdims=True)).sum(axis=1) == 1
            oldforecast[oldgood] = np.where(unique, oz.argmax(axis=1), -1)
        common = combined & np.isin(oldforecast, (0, 1)); oldside = np.where(oldforecast == 0, 0, 1)
        control_reports['matched_original_H4_joint_three_class'] = {
            'full_axis_support': support(oldforecast, np.ones(n, bool)), 'on_candidate_primary_cohort': support(oldforecast, combined),
            'common_directional_rows': int(common.sum()),
            'same_intersection_paths': path_report(common, {'own_chosen': own_side, 'control_chosen': oldside, **naive}),
            'original_directional_cohort_paths': path_report(known & np.isin(oldforecast, (0, 1)), {'control_chosen': oldside, **naive}),
            'original_proper': oldproper, 'original_encoded_INITIAL': h4_preference_score_sums(
                logits=np.broadcast_to(np.asarray(encoded, np.float32), (n, 3)), prediction_valid=oldvalid,
                target_class=labels, target_known=known, class_prior=prior)['model'],
            'source_array_headers': matched_original_array_headers, 'model_contract_sha256': original['contract_sha256'],
            'projection': 'original_native_H4_unique_joint_three_class_argmax', 'H1_sign_projection_used': False}
    _need(type(episode_context) is dict and type(episode_association) is dict, 'H4_READOUT_REQUIRED_QUALIFIED_GROUPS')
    context, association = episode_context, episode_association
    for packet, result_key, array_key in ((context, 'context_result', 'context_arrays'), (association, 'association_result', 'association_arrays')):
        _need(_ref(packet['provenance']['result']) == refs[result_key] and _ref(packet['provenance']['arrays']) == refs[array_key], 'H4_READOUT_GROUP_SOURCE_REFS')
    ch = context['array_headers']; ledger, lh, am = (association[k] for k in ('arrays', 'array_headers', 'metadata'))
    _need(ch['close_ns'] == source_certificate['array_headers']['issue_ns'] and ch['source_rows'] == source_certificate['array_headers']['source_rows']
        and all(ch[k] == source_certificate['array_headers'][k] for k in ('atr_asof', 'atr_asof_available_ns'))
        and context['contract']['target_contract_sha256'] == task['issue_path_contract_sha256']
        and context['identity']['fold_id'] == 'F1' and context['identity']['population_role'] == 'SCORE'
        and context['identity']['read_end_exclusive_ns'] == cert['upper_ns']
        and am['schema_version'] == 'gx1_native_close_episode_own_hit_association_v1' and am['all_scales_reported_no_winner'] is True
        and am['identity'] == context['identity'] and am['episode_legs_sha256'] == context['legs_sha256']
        and am['own_event_readout_issue_sha256'] == cert['issue_ns_sha256'], 'H4_READOUT_GENUINE_H4_CONTEXT_CLOCK')
    for k in ('native_manifest', 'native_close_source', 'causal_ATR_source'): _ref(context['identity']['source_binding'][k])
    _direction_bound_arrays(context, ch, ('legs',)); legs = episode._validated_legs(context, ch['legs']['shape'][0])
    _need(set(ledger) == set(lh) == set(_H4_ASSOCIATION_KEYS), 'H4_READOUT_ORIGINAL_LEDGER_MEMBERS')
    for k in _H4_ASSOCIATION_KEYS:
        descriptor = am['row_ledger'][k]
        _need(descriptor['private_array'] == 'READOUT__whole_close_episode_association__row_ledger__' + k
            and lh[k] == {j: descriptor[j] for j in ('shape', 'dtype', 'sha256')}, 'H4_READOUT_ORIGINAL_LEDGER_HEADER')
    _direction_bound_arrays(ledger, lh, _H4_ASSOCIATION_KEYS)
    assigned, ak, ap, phase = (ledger[k] for k in _H4_ASSOCIATION_KEYS)
    _need(all(a.shape == (n, 5, 2) for a in (assigned, ak, ap, phase)) and assigned.dtype == np.int64
        and ak.dtype == ap.dtype == np.bool_ and phase.dtype == np.int8
        and np.array_equal(assigned >= 0, ap) and not np.any(ap & ~ak) and np.all(assigned >= -1)
        and np.all(assigned[ap] < len(legs)) and np.all(phase[~ap] == -1) and np.isin(phase[ap], (0, 1)).all(), 'H4_READOUT_LEDGER_DOMAIN')
    h4 = np.flatnonzero(legs['scale'] == 3); complete = h4[legs['status'][h4] == 0]
    complete = complete[np.argsort(legs['origin_ns'][complete], kind='stable')]
    _need(np.all(legs['origin_ns'][complete] >= cert['lower_ns']) and np.all(legs['opposite_confirm_ns'][complete] <= issue[-1])
        and am['complete_legs_total'] == int((legs['status'] == 0).sum())
        and am['noncomplete_fragments_total'] == int((legs['status'] != 0).sum())
        and (not len(complete) or np.all(legs['extreme_ns'][complete[:-1]] <= legs['origin_ns'][complete[1:]])), 'H4_READOUT_NONOVERLAPPING_SOURCE_LEGS')
    for time_key, row_key in (('origin_ns', 'origin_row'), ('extreme_ns', 'extreme_row')):
        at = np.searchsorted(issue, legs[time_key][complete])
        _need(np.all(at < n), 'H4_READOUT_EPISODE_TIME_INSIDE_SOURCE_CLOCK')
        _need(np.array_equal(issue[at], legs[time_key][complete]) and np.array_equal(rows[at], legs[row_key][complete]), 'H4_READOUT_EPISODE_NATIVE_ROW_CLOCK')
    for side, direction in ((0, 1), (1, -1)):
        take = ap[:, 3, side]; matched = legs[assigned[take, 3, side]]
        _need(np.all((matched['scale'] == 3) & (matched['status'] == 0) & (matched['direction'] == direction))
            and np.all(issue[take] < matched['extreme_ns'])
            and np.array_equal(phase[take, 3, side], np.where(issue[take] < matched['origin_ns'], 0, 1)), 'H4_READOUT_CACHED_H4_FIRST_HIT_JOIN')
    ri = np.arange(n); own_associated = ap[ri, 3, own_side]; group_ids = assigned[ri, 3, own_side]
    grouped = combined & own_associated; ids, inverse, sizes = np.unique(group_ids[grouped], return_inverse=True, return_counts=True)
    weights = 1. / sizes[inverse] if len(ids) else np.empty(0, np.float64)
    grouped_paths = path_report(grouped, {'own_chosen': own_side, **naive}, weights)
    grouped_paths.update(unique_H4_legs=len(ids), grouping='own forecast-side cached H4 frozen-q90 association; identical weights for all references',
        main_directional_known_rows=int(combined.sum()), known_not_associated_rows=int((combined & ak[ri, 3, own_side] & ~own_associated).sum()),
        association_UNKNOWN_rows=int((combined & ~ak[ri, 3, own_side]).sum()))
    per_leg = []
    for index in complete:
        leg = legs[index]; side = 0 if leg['direction'] == 1 else 1
        eligible = ap[:, 3, side] & (assigned[:, 3, side] == index); selected = eligible & (forecast == side)
        before = selected & (issue < leg['origin_ns']); after = selected & ~before; selected_rows = np.flatnonzero(selected)
        first = int(selected_rows[0]) if len(selected_rows) else -1
        overlap = (issue < leg['extreme_ns']) & (source_arrays['endpoint_ns'][:, 3] > leg['origin_ns'])
        per_leg.append({'episode_id': leg['episode_id'].decode(), 'direction': ('UP', 'DOWN')[side],
            'complete_leg_denominator_member': True, 'origin_ns': int(leg['origin_ns']), 'extreme_ns': int(leg['extreme_ns']),
            'qualifying_cached_first_hit_issues': int(eligible.sum()), 'issued_window_overlap_rows': int(overlap.sum()),
            'valid_forecasts_in_window_overlap': int((good & overlap).sum()), 'captured_before_origin': bool(before.any()),
            'captured_only_at_or_after_origin': bool(not before.any() and after.any()), 'missed_or_unavailable': not bool(selected.any()),
            'directional_forecasts_before_origin': int(before.sum()), 'directional_forecasts_at_or_after_origin': int(after.sum()),
            'first_credited_forecast_asof_ns': int(issue[first]) if first >= 0 else -1,
            'lead_to_origin_ns': int(leg['origin_ns']-issue[first]) if first >= 0 else None,
            'lead_to_extreme_ns': int(leg['extreme_ns']-issue[first]) if first >= 0 else None,
            'preference_target_UNKNOWN_selected_issues': int((selected & ~known).sum())})
    dependence = {'complete_H4_legs': len(complete), 'all_H4_fragments': len(h4),
        'fragment_status_counts': {label: int((legs['status'][h4] == code).sum()) for code, label in episode.STATUS.items()},
        'all_complete_H4_legs': per_leg, 'captured_before_origin': sum(x['captured_before_origin'] for x in per_leg),
        'captured_only_at_or_after_origin': sum(x['captured_only_at_or_after_origin'] for x in per_leg),
        'missed_or_unavailable_complete_legs': sum(x['missed_or_unavailable'] for x in per_leg),
        'cached_association_support': {label: {'known': int(ak[:, 3, side].sum()), 'associated': int(ap[:, 3, side].sum()),
            'known_not_associated': int((ak[:, 3, side] & ~ap[:, 3, side]).sum()), 'UNKNOWN': int((~ak[:, 3, side]).sum())}
            for side, label in enumerate(('UP', 'DOWN'))},
        'conditional_same_cohort_grouped_paths': grouped_paths, 'episode_legs_sha256': context['legs_sha256'],
        'association_array_headers': lh, 'context_identity_sha256': _sha(context['identity']),
        'first_hit_interval_timing': 'UNKNOWN_NOT_INCLUDED_IN_THE_FOUR_CACHED_LEDGER_MEMBERS',
        'scope': 'original H4 frozen-q90 close-state/first-hit dependence, not preference-event identity or P(episode)'}
    return _seal({'schema_version': _H4_PREFERENCE_SCHEMA + ('_factored_SCORE_fixed_output_evidence' if _factored else '_SCORE_fixed_output_evidence'), 'population_role': 'SCORE',
        'model_contract_sha256': spec['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'full_rows': n, 'known_rows': int(known.sum()), 'unknown_rows': int((~known).sum()),
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
        'proper': proper, 'encoded_INITIAL_reference': initial['model'],
        'encoded_INITIAL_scope': 'analytic constant encoded factory logits previously witnessed by own genuine INITIAL; no additional NN predictions',
        'full_axis_support': support(forecast, np.ones(n, bool)), 'primary_path_comparison': main,
        'frozen_directional_references': control_reports, 'dependence_diagnostic': dependence,
        'path_units': {'atr': 'issue-causal own H4 ATR14', 'bps': 'original source reference-price basis points; no rescaling'},
        'path_summary_quantiles': list(path_summary_quantiles), 'prediction_array_headers': prediction_array_headers,
        'provenance': provenance, 'target_statistics_fits': 0, 'model_fits': 0, 'model_constructions': 0, 'NN_forwards': 0,
        'optimizer_updates': 0, 'TEST_rows': 0, 'economic_edge_proven': False, 'trading_authority': False,
        'limits': ['All forecast statuses and UNKNOWN targets retain the full issue axis; no target-driven forecast construction',
            'AlwaysLONG is the sole PRIMARY price-path reference; each control uses its explicit shared directional intersection',
            'MFE remains signed and both pre-MFE MAE bounds retain unknown intrabar order; smaller upper bound is not guaranteed actual dominance',
            'Full-issue and conditional weighted-ECDF tails remain separate; no averaging of tail quantiles or independence claim',
            'Cached H4 q90 grouping is a distinct outcome-conditioned dependence diagnostic, never causal forecast selection',
            'No control proper-probability comparison, new thresholds, quota, calibration, SCORE selection or realized economics']})



def h4_factored_preference_comparative_scores(*, own_predictions_by_population,
        own_prediction_array_headers_by_population, original_predictions_by_population,
        original_prediction_array_headers_by_population, targets_by_population,
        target_certificates_by_population, fit_task_contract, fit_class_prior, model_contract,
        original_model_contract, provenance, max_rows):
    """Both fixed FIT passes/all months and SCORE against authentic three-logit H4."""
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.audit.native_m5_price_path_readout_v1 import _clock, _ref
    names = ('FIT_PASS001', 'FIT_PASS002', 'SCORE')
    _need(all(type(v) is dict and set(v) == set(names) for v in (own_predictions_by_population,
        own_prediction_array_headers_by_population, original_predictions_by_population,
        original_prediction_array_headers_by_population)), 'H4_FACTORED_COMPARE_THREE_POPULATIONS')
    _need(set(targets_by_population) == set(target_certificates_by_population) == {'FIT', 'SCORE'},
        'H4_FACTORED_COMPARE_TARGET_POPULATIONS')
    task, fit_cert, prior, old_bias = owner._h4_preference_model_data(fit_task_contract,
        target_certificates_by_population['FIT'], fit_class_prior)
    spec = owner._sealed(model_contract, 'H4_FACTORED_COMPARE_MODEL')
    oldspec = owner._sealed(original_model_contract, 'H4_FACTORED_COMPARE_ORIGINAL_MODEL')
    _need(spec['schema_version'] == owner.H4_FACTORED_PREFERENCE_MODEL_SCHEMA
        and spec['model_function'] == owner.H4_FACTORED_PREFERENCE_MODEL_FUNCTION
        and oldspec['schema_version'] == owner.H4_PREFERENCE_MODEL_SCHEMA
        and oldspec['model_function'] == owner.H4_PREFERENCE_MODEL_FUNCTION
        and spec['parent_model_contract_sha256'] == oldspec['contract_sha256']
        and spec['factorization_design_ref'] == owner.H4_FACTORIZATION_DESIGN_REF
        and oldspec['initial_logits_float32'] == old_bias
        and all(value['task_contract_sha256'] == task['contract_sha256']
            and value['target_certificate_sha256'] == fit_cert['contract_sha256']
            and value['fit_class_prior_sha256'] == prior['contract_sha256'] for value in (spec, oldspec)),
        'H4_FACTORED_COMPARE_MODEL_BINDINGS')
    _need(type(provenance) is dict and provenance, 'H4_FACTORED_COMPARE_PROVENANCE')
    def provenance_refs(value):
        if type(value) is dict:
            if 'path' in value: _ref(value)
            else:
                for child in value.values(): provenance_refs(child)
        elif type(value) in (list,tuple):
            for child in value: provenance_refs(child)
    provenance_refs(provenance)

    def original_conditional(logits, valid, labels, known):
        take = known & valid[:, 0] & np.isin(labels, (0, 1)); y = labels[take]; count = len(y)
        z = logits[take].astype(np.float64); rank = z[:, 0] - z[:, 1]
        lp = np.column_stack((-np.logaddexp(0., -rank), -np.logaddexp(0., rank)))
        positive = y == 0; pos = int(positive.sum()); neg = count-pos
        nll = float((-lp[np.arange(count), y]).sum(dtype=np.float64)) if count else None
        brier = float(np.square(np.exp(lp)-np.eye(2)[y]).sum(axis=1).sum(dtype=np.float64)) if count else None
        return {'known_count': count, 'NLL_sum': nll, 'NLL': nll/count if count else None,
            'two_class_Brier_sum': brier, 'two_class_Brier': brier/count if count else None,
            'UP_AUC': metrics.exact_auc(rank, positive) if pos and neg else None, 'UP_count': pos, 'DOWN_count': neg,
            'AUC_status': 'KNOWN' if pos and neg else 'UNKNOWN_NO_BOTH_CLASSES',
            'UP_AUC_rank': 'original_float64_UP_minus_DOWN_logit_no_Nx2_relabel'}

    reports = {}
    for name in names:
        role = 'SCORE' if name == 'SCORE' else 'FIT'; targets = targets_by_population[role]
        certificate = owner._sealed(target_certificates_by_population[role], 'H4_FACTORED_COMPARE_CERTIFICATE')
        _need(set(targets) == set(certificate['array_headers']) == set(_H4_PREFERENCE_TARGET_KEYS)
            and certificate['population_role'] == role, 'H4_FACTORED_COMPARE_TARGET_KEYS')
        _direction_bound_arrays(targets, certificate['array_headers'], _H4_PREFERENCE_TARGET_KEYS)
        issue, rows = targets['issue_ns'], targets['source_rows']; _clock(issue, max_rows); n = len(issue)
        labels, known, available = (targets[k] for k in ('preference_class','preference_mask','preference_available_ns'))
        _need(labels.dtype == available.dtype == np.int64 and known.dtype == np.bool_
            and labels.shape == known.shape == available.shape == (n,)
            and np.isin(labels[known],(0,1,2)).all() and np.all(labels[~known]==-1)
            and np.array_equal(available,np.where(known,issue+task['horizon_ns'],-1)), 'H4_FACTORED_COMPARE_TARGET_MASKS_CLOCK')
        if role=='SCORE':
            _need(certificate['schema_version']==_H4_PREFERENCE_SCHEMA+'_SCORE_target_certificate'
                and certificate['fit_task_contract_sha256']==task['contract_sha256']
                and certificate['fit_target_certificate_sha256']==fit_cert['contract_sha256']
                and certificate['fit_class_prior_sha256']==prior['contract_sha256']
                and certificate['class_order']==list(_H4_PREFERENCE_CLASSES)
                and certificate['fit_cutoff_ns']==task['fit_cutoff_ns'], 'H4_FACTORED_COMPARE_SCORE_BINDINGS')
        _need(n == certificate['rows'] and rows.dtype == np.int64 and rows.shape == (n,)
            and np.all(np.diff(rows)>0) and int(known.sum()) == certificate['known_rows']
            and n-int(known.sum()) == certificate['unknown_rows']
            and np.bincount(labels[known],minlength=3).tolist() == certificate['class_counts']
            and metrics.digest(issue) == certificate['issue_ns_sha256'] and metrics.digest(rows) == certificate['source_rows_sha256']
            and metrics.digest(known) == certificate['common_known_mask_sha256'], 'H4_FACTORED_COMPARE_TARGET_AXIS')
        own, old = own_predictions_by_population[name], original_predictions_by_population[name]
        ownkeys = ('issue_ns', 'source_rows', 'h4_preference_component_logits', 'h4_preference_prediction_valid')
        oldkeys = ('issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid')
        for packet, headers, keys in ((own, own_prediction_array_headers_by_population[name], ownkeys),
                (old, original_prediction_array_headers_by_population[name], oldkeys)):
            _need(set(packet) == set(headers) == set(keys), 'H4_FACTORED_COMPARE_DISTINCT_PACKET_KEYS')
            _direction_bound_arrays(packet, headers, keys)
            _need(np.array_equal(packet['issue_ns'], issue) and np.array_equal(packet['source_rows'], rows),
                'H4_FACTORED_COMPARE_EXACT_PACKET_AXIS')
        months = issue.astype('datetime64[ns]').astype('datetime64[M]').astype(str)
        def cell(take):
            ov = own['h4_preference_prediction_valid'][take]; rv = old['h4_preference_prediction_valid'][take]
            y, k = labels[take], known[take]; oz = own['h4_preference_component_logits'][take]; rz = old['h4_preference_logits'][take]
            own_all = h4_factored_preference_score_sums(component_logits=oz, prediction_valid=ov,
                target_class=y, target_known=k, class_prior=prior,
                initial_component_logits_float32=np.asarray(spec['initial_component_logits_float32'], np.float32))
            old_all = h4_preference_score_sums(logits=rz, prediction_valid=rv, target_class=y, target_known=k, class_prior=prior)
            both = ov & rv; paired = k & both[:, 0]
            paired_own = h4_factored_preference_score_sums(component_logits=oz, prediction_valid=both,
                target_class=y, target_known=k, class_prior=prior)
            paired_old = h4_preference_score_sums(logits=rz, prediction_valid=both, target_class=y, target_known=k, class_prior=prior)
            old_side = original_conditional(rz, both, y, k); own_side = paired_own['conditional_UP_DOWN']['model']
            old_initial = h4_preference_score_sums(logits=np.broadcast_to(np.asarray(old_bias,np.float32),(len(y),3)),
                prediction_valid=both, target_class=y, target_known=k, class_prior=prior)
            return {'full_rows': len(y), 'known_rows': int(k.sum()), 'UNKNOWN_rows': int((~k).sum()),
                'paired_known_valid_rows': int(paired.sum()), 'paired_known_valid_mask_sha256': metrics.digest(take & known
                    & own['h4_preference_prediction_valid'][:,0] & old['h4_preference_prediction_valid'][:,0]),
                'own_full_support': own_all, 'original_H4_full_support': old_all,
                'paired_joint_proper': {'own': paired_own['model'], 'original_H4': paired_old['model'],
                    'own_encoded_INITIAL': paired_own['encoded_INITIAL'], 'original_encoded_INITIAL': old_initial['model'],
                    'own_minus_original': {key: paired_own['model'][key]-paired_old['model'][key] if paired.any() else None
                        for key in ('NLL','multiclass_Brier')}},
                'paired_conditional_UP_DOWN': {'own': own_side, 'original_H4': old_side,
                    'own_encoded_INITIAL': paired_own['conditional_UP_DOWN']['encoded_INITIAL'],
                    'original_encoded_INITIAL': original_conditional(np.broadcast_to(np.asarray(old_bias,np.float32),(len(y),3)),both,y,k),
                    'own_FIT_prior_renormalized_original_counts': paired_own['conditional_UP_DOWN']['own_FIT_prior_renormalized_original_counts'],
                    'own_minus_original': {key: own_side[key]-old_side[key] if own_side['known_count'] else None
                        for key in ('NLL','two_class_Brier')},
                    'cohort': 'same_true_UP_DOWN_known_and_both_forecasts_valid_no_forecast_selection'}}
        reports[name] = cell(np.ones(n,bool))
        reports[name]['per_UTC_month'] = {month: cell(months == month) for month in np.unique(months)}
    return _seal({'schema_version': _H4_PREFERENCE_SCHEMA+'_factored_matched_original_comparison',
        'populations': reports, 'class_order': list(_H4_PREFERENCE_CLASSES),
        'own_model_contract_sha256': spec['contract_sha256'], 'original_model_contract_sha256': oldspec['contract_sha256'],
        'provenance': provenance, 'all_fixed_passes_and_UTC_months_reported': True,
        'original_three_logit_packets_reinterpreted_as_components': False,
        'target_statistics_fits': 0, 'model_fits': 0, 'model_constructions': 0, 'NN_forwards': 0,
        'forecast_rule_changed': False, 'later_generalization_proven': False, 'economic_edge_proven': False})


def review_h4_preference_fit_margins(*, predictions_by_pass, prediction_array_headers_by_pass,
        targets, target_certificate, fit_task_contract, fit_class_prior, model_contract,
        summary_quantiles, max_rows, provenance):
    """Retrospective saved-FIT diagnosis only; no IO, fit, model or forecast change."""
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.audit.native_m5_price_path_readout_v1 import _clock, _ref
    task, cert, prior, encoded = owner._h4_preference_model_data(fit_task_contract, target_certificate, fit_class_prior)
    spec = owner._sealed(model_contract, 'H4_FIT_MARGIN_MODEL')
    names = ('FIT_PASS001', 'FIT_PASS002')
    required_refs = ('design', 'fit_task_contract', 'fit_target_certificate', 'fit_class_prior',
        'fit_arrays', 'initial_witness', 'original_scientific_plan', 'FIT_PASS001_prediction', 'FIT_PASS002_prediction')
    _need(type(provenance) is dict and set(required_refs) <= set(provenance), 'H4_FIT_MARGIN_PROVENANCE')
    refs = {k: _ref(provenance[k]) for k in required_refs}
    _need(refs['fit_task_contract'] == prior['task_contract']
        and spec['schema_version'] == owner.H4_PREFERENCE_MODEL_SCHEMA
        and spec['model_function'] == owner.H4_PREFERENCE_MODEL_FUNCTION
        and spec['task_contract_sha256'] == task['contract_sha256']
        and spec['target_certificate_sha256'] == cert['contract_sha256']
        and spec['fit_class_prior_sha256'] == prior['contract_sha256']
        and spec['class_order'] == list(_H4_PREFERENCE_CLASSES)
        and spec['fit_class_probabilities_float64'] == prior['probabilities']
        and spec['initial_logits_float32'] == encoded and spec['fit_cutoff_ns'] == task['fit_cutoff_ns']
        and spec['FIT_rows'] == task['rows'] and spec['FIT_known_rows'] == cert['known_rows']
        and spec['FIT_unknown_rows'] == cert['unknown_rows'] and spec['FIT_class_counts'] == prior['class_counts']
        and spec['FIT_issue_ns_sha256'] == task['issue_ns_sha256']
        and spec['FIT_source_rows_sha256'] == task['source_rows_sha256']
        and all(spec[k] == cert[k] for k in ('common_known_mask_sha256', 'active_FIT_rows_sha256',
            'active_FIT_issue_ns_sha256', 'active_FIT_source_rows_sha256'))
        and all(spec[k] == task[k] for k in ('source_certificate', 'source_arrays', 'source_schema',
            'design_ref', 'original_target_contract_sha256'))
        and all(spec[k] is False for k in ('original_state_targets_changed', 'GC_external_macro_M1_inputs',
            'Entry_Exit_trade_authority', 'training_admitted')), 'H4_FIT_MARGIN_MODEL_BINDING')
    _need(type(summary_quantiles) in (list, tuple)
        and all(type(q) in (int, float) for q in summary_quantiles)
        and list(summary_quantiles) == [0., .5, .9, .95, .99, 1.], 'H4_FIT_MARGIN_FIXED_QUANTILES')
    _need(set(targets) == set(cert['array_headers']) == set(_H4_PREFERENCE_TARGET_KEYS), 'H4_FIT_MARGIN_TARGET_KEYS')
    _direction_bound_arrays(targets, cert['array_headers'], _H4_PREFERENCE_TARGET_KEYS)
    issue, rows = targets['issue_ns'], targets['source_rows']; _clock(issue, max_rows); n = len(issue)
    labels, known, available = (targets[k] for k in ('preference_class', 'preference_mask', 'preference_available_ns'))
    _need(n == task['rows'] == cert['rows'] and rows.dtype == np.int64 and rows.shape == (n,)
        and np.all(rows >= 0) and np.all(np.diff(rows) > 0)
        and np.all(issue >= task['lower_ns']) and np.all(issue < task['fit_cutoff_ns'])
        and np.all(issue <= np.iinfo(np.int64).max - task['horizon_ns'])
        and labels.dtype == available.dtype == np.int64 and known.dtype == np.bool_
        and labels.shape == known.shape == available.shape == (n,)
        and np.isin(labels[known], (0, 1, 2)).all() and np.all(labels[~known] == -1)
        and np.array_equal(available, np.where(known, issue + task['horizon_ns'], -1))
        and np.all(available[known] < task['fit_cutoff_ns'])
        and metrics.digest(issue) == task['issue_ns_sha256'] and metrics.digest(rows) == task['source_rows_sha256'],
        'H4_FIT_MARGIN_FULL_AXIS_UNKNOWN_CLOCK')
    active = np.flatnonzero(known).astype(np.int64)
    _need(int(known.sum()) == cert['known_rows'] and n-len(active) == cert['unknown_rows']
        and np.bincount(labels[known], minlength=3).tolist() == cert['class_counts']
        and metrics.digest(known) == cert['common_known_mask_sha256']
        and metrics.digest(active) == cert['active_FIT_rows_sha256']
        and metrics.digest(issue[known]) == cert['active_FIT_issue_ns_sha256']
        and metrics.digest(rows[known]) == cert['active_FIT_source_rows_sha256'], 'H4_FIT_MARGIN_KNOWN_SUPPORT')
    _need(type(predictions_by_pass) is dict and type(prediction_array_headers_by_pass) is dict
        and set(predictions_by_pass) == set(prediction_array_headers_by_pass) == set(names), 'H4_FIT_MARGIN_TWO_PASSES')
    pk = ('issue_ns', 'source_rows', 'h4_preference_logits', 'h4_preference_prediction_valid')
    classes = _H4_PREFERENCE_CLASSES
    strata = {'all_valid': np.ones(n, bool), **{'true_'+name: known & (labels == j) for j, name in enumerate(classes)},
        'UNKNOWN': ~known}
    months = issue.astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    month_masks = {month: months == month for month in np.unique(months)}
    reference_logits = {'encoded_INITIAL': np.asarray(encoded, np.float64)[None],
        'own_FIT_prior': np.log(np.asarray(prior['probabilities'], np.float64))[None]}
    prior_two_counts = np.asarray(prior['class_counts'][:2], np.float64)
    prior_two = prior_two_counts / prior_two_counts.sum(dtype=np.float64)

    def logsoftmax(z):
        shifted = z - z.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    def fields(z):
        lp = logsoftmax(z); probability = np.exp(lp)
        out = {'raw_logits.'+name: z[:, j] for j, name in enumerate(classes)}
        out.update({'class_probability.'+name: probability[:, j] for j, name in enumerate(classes)})
        for left, right in ((0, 2), (1, 2), (0, 1)):
            pair = classes[left]+'_minus_'+classes[right]
            out['log_odds.'+pair] = z[:, left]-z[:, right]
            out['probability_margin.'+pair] = probability[:, left]-probability[:, right]
        for j, name in enumerate(classes):
            other = [k for k in range(3) if k != j]
            out['argmax_logit_margin.'+name] = z[:, j]-z[:, other].max(axis=1)
        out['max_directional_minus_UNRESOLVED_logit_margin'] = z[:, :2].max(axis=1)-z[:, 2]
        out['max_directional_minus_UNRESOLVED_probability_margin'] = probability[:, :2].max(axis=1)-probability[:, 2]
        return out

    references = {name: fields(z) for name, z in reference_logits.items()}
    def summaries(values, take):
        return {name: _direction_summary(value[take], summary_quantiles) for name, value in values.items()}

    def conditional(z, valid, population):
        take = population & valid & known & np.isin(labels, (0, 1)); y = labels[take]; count = len(y)
        lp = logsoftmax(z[take, :2]) if count else np.empty((0, 2), np.float64)
        def score(logp, probability, rank):
            nll = -logp[np.arange(count), y] if count else np.empty(0, np.float64)
            brier = np.square(probability-np.eye(2)[y]).sum(axis=1) if count else np.empty(0, np.float64)
            positive = y == 0; pos = int(positive.sum()); neg = count-pos
            return {'known_count': count, 'NLL_sum': float(nll.sum()) if count else None,
                'NLL': float(nll.mean()) if count else None,
                'two_class_Brier_sum': float(brier.sum()) if count else None,
                'two_class_Brier': float(brier.mean()) if count else None,
                'UP_AUC': metrics.exact_auc(rank, positive) if pos and neg else None,
                'UP_count': pos, 'DOWN_count': neg, 'AUC_status': 'KNOWN' if pos and neg else 'UNKNOWN_NO_BOTH_CLASSES'}
        model = score(lp, np.exp(lp), z[take, 0]-z[take, 1])
        frozen = score(np.broadcast_to(np.log(prior_two), (count, 2)), np.broadcast_to(prior_two, (count, 2)),
            np.full(count, np.log(prior_two_counts[0])-np.log(prior_two_counts[1]), np.float64))
        return {'cohort': 'retrospective_true_UP_or_DOWN_and_forecast_valid_only',
            'UP_AUC_rank': 'float64_UP_minus_DOWN_log_odds_model_and_constant_original_FIT_count_log_odds_prior',
            'selected_rows': count, 'selected_mask_sha256': metrics.digest(take),
            'excluded_true_UNRESOLVED_rows': int((population & known & (labels == 2)).sum()),
            'excluded_UNKNOWN_rows': int((population & ~known).sum()),
            'excluded_true_UP_DOWN_unavailable_rows': int((population & ~valid & known & np.isin(labels, (0, 1))).sum()),
            'model': model, 'own_FIT_prior_renormalized_original_counts': frozen,
            'frozen_prior_original_counts_UP_DOWN': prior['class_counts'][:2], 'frozen_prior_probabilities_UP_DOWN': prior_two.tolist(),
            'model_minus_prior': {k: model[k]-frozen[k] if count else None for k in ('NLL', 'two_class_Brier')},
            'Brier_definition': 'sum_of_two_squared_probability_errors_no_division_by_two',
            'forecast_rule_changed': False, 'target_statistics_fits': 0, 'later_generalization_proven': False}

    def distribution_report(values, valid, population):
        return {name: {'full_stratum_rows': int((population & mask).sum()),
            'valid_rows': int((population & mask & valid).sum()),
            'unavailable_rows': int((population & mask & ~valid).sum()),
            'mask_sha256': metrics.digest(population & mask & valid),
            'values': summaries(values, population & mask & valid),
            'minus_reference': {ref: summaries({k: v-reference[k][0] for k, v in values.items()
                if not k.startswith('raw_logits.')}, population & mask & valid) for ref, reference in references.items()}}
            for name, mask in strata.items()}

    saved = {}; reports = {}
    initial_logits = np.broadcast_to(np.asarray(encoded, np.float32), (n, 3))
    for name in names:
        packet = predictions_by_pass[name]; headers = prediction_array_headers_by_pass[name]
        _need(set(packet) == set(headers) == set(pk), 'H4_FIT_MARGIN_PREDICTION_KEYS')
        _direction_bound_arrays(packet, headers, pk)
        _need(np.array_equal(packet['issue_ns'], issue) and np.array_equal(packet['source_rows'], rows)
            and packet['issue_ns'].dtype == packet['source_rows'].dtype == np.int64, 'H4_FIT_MARGIN_PREDICTION_AXIS')
        logits, validity = packet['h4_preference_logits'], packet['h4_preference_prediction_valid']
        proper = h4_preference_score_sums(logits=logits, prediction_valid=validity,
            target_class=labels, target_known=known, class_prior=prior)
        valid = validity[:, 0]; z = logits.astype(np.float64)
        # Missing forecasts remain missing; only valid rows enter every numerical summary.
        values = {}
        for k, value in fields(z[valid]).items():
            values[k] = np.full(n, np.nan, np.float64); values[k][valid] = value
        forecast = np.full(n, -2, np.int64)
        if valid.any():
            good = logits[valid]; unique = (good == good.max(axis=1, keepdims=True)).sum(axis=1) == 1
            forecast[valid] = np.where(unique, good.argmax(axis=1), -1)
        def population_report(population):
            return {'support': {'full_rows': int(population.sum()), 'known_rows': int((population & known).sum()),
                    'UNKNOWN_rows': int((population & ~known).sum()), 'valid_rows': int((population & valid).sum()),
                    'unavailable_rows': int((population & ~valid).sum()), 'exact_tie_rows': int((population & (forecast == -1)).sum())},
                'distributions_by_stratum': distribution_report(values, valid, population),
                'conditional_UP_DOWN': conditional(z, valid, population)}
        report = population_report(np.ones(n, bool)); report['proper'] = proper
        report['encoded_INITIAL_proper'] = h4_preference_score_sums(logits=initial_logits, prediction_valid=validity,
            target_class=labels, target_known=known, class_prior=prior)
        report['per_UTC_month'] = {}
        for month, population in month_masks.items():
            monthly = population_report(population)
            monthly['proper'] = h4_preference_score_sums(logits=logits[population], prediction_valid=validity[population],
                target_class=labels[population], target_known=known[population], class_prior=prior)
            report['per_UTC_month'][month] = monthly
        reports[name] = report; saved[name] = (values, valid, forecast, z)
    first, second = (saved[name] for name in names); common = first[1] & second[1]
    changes = {k: second[0][k]-first[0][k] for k in first[0]}
    paired = {'direction': 'FIT_PASS002_minus_FIT_PASS001_same_rows', 'common_valid_rows': int(common.sum()),
        'only_PASS001_valid_rows': int((first[1] & ~second[1]).sum()),
        'only_PASS002_valid_rows': int((second[1] & ~first[1]).sum()),
        'both_unavailable_rows': int((~first[1] & ~second[1]).sum()),
        'distributions_by_stratum': {name: {'rows': int((common & take).sum()),
            'values': summaries(changes, common & take)} for name, take in strata.items()},
        'per_UTC_month': {month: {'common_valid_rows': int((common & take).sum()),
            'distributions_by_stratum': {name: {'rows': int((common & take & mask).sum()),
                'values': summaries(changes, common & take & mask)} for name, mask in strata.items()}}
            for month, take in month_masks.items()}}
    take = common & known; y = labels[take]
    losses = []
    for saved_pass in (first, second):
        lp = logsoftmax(saved_pass[3][take]) if len(y) else np.empty((0, 3), np.float64)
        losses.append((-lp[np.arange(len(y)), y], np.square(np.exp(lp)-np.eye(3)[y]).sum(axis=1)))
    paired['proper_pointwise_change'] = {'known_common_valid_rows': len(y),
        'NLL': _direction_summary(losses[1][0]-losses[0][0], summary_quantiles),
        'multiclass_Brier': _direction_summary(losses[1][1]-losses[0][1], summary_quantiles)}
    statuses = {'UP': 0, 'DOWN': 1, 'UNRESOLVED': 2, 'exact_tie': -1, 'unavailable': -2}
    paired['forecast_transition_counts'] = {left: {right: int(((first[2] == a) & (second[2] == b)).sum())
        for right, b in statuses.items()} for left, a in statuses.items()}
    return _seal({'schema_version': 'gx1_H4_FIT_saved_margin_diagnostic_v1', 'population_role': 'FIT', 'fold_id': 'F1',
        'full_rows': n, 'known_rows': cert['known_rows'], 'UNKNOWN_rows': cert['unknown_rows'],
        'class_order': list(classes), 'true_class_counts': cert['class_counts'], 'summary_quantiles': list(summary_quantiles),
        'issue_ns_sha256': metrics.digest(issue), 'source_rows_sha256': metrics.digest(rows),
        'model_contract_sha256': spec['contract_sha256'], 'task_contract_sha256': task['contract_sha256'],
        'target_certificate_sha256': cert['contract_sha256'], 'fit_class_prior_sha256': prior['contract_sha256'],
        'reference_values': {ref: {k: float(v[0]) for k, v in reference.items()} for ref, reference in references.items()},
        'initial_reference': 'analytic_original_F32_encoded_log_F64_FIT_prior_tied_to_supplied_initial_witness',
        'passes': reports, 'paired_pass_change': paired, 'prediction_array_headers_by_pass': prediction_array_headers_by_pass,
        'provenance': refs, 'target_statistics_fits': 0, 'model_fits': 0, 'model_constructions': 0, 'NN_forwards': 0,
        'optimizer_updates': 0, 'checkpoint_loads': 0, 'normalization_fits': 0, 'SCORE_rows': 0, 'TEST_rows': 0,
        'forecast_rule_changed': False, 'candidate_or_threshold_selection_authorized': False,
        'later_generalization_proven': False, 'economic_edge_proven': False,
        'limits': ['Raw logits have an arbitrary common mode; only log-odds/probabilities/margins are identifiable',
            'Stable float64 logsoftmax is used; probability underflow to zero is retained without clipping',
            'Positive maxdirectional-minusUNRESOLVED margin concerns the unchanged argmax boundary only; exact ties remain separate',
            'Trueclass strata and conditionalUPvsDOWN condition on hindsight-known outcomes only for retrospective FIT diagnosis, never causal forecast selection',
            'UNRESOLVED is known tradeoff/tie supervision, not FLAT/noise/HOLD; UNKNOWN remains excluded from proper scores',
            'Every UTC month uses the same frozen fullFIT prior; overlapping H4 outcomes are not independent evidence',
            'INITIAL is an analytic reconstruction of the witnessed encoded original factory, not a fresh model or NN evaluation',
            'No betterpass selection, new forecast rule, later generalization, trade or realized economy follows']})



def review_h4_fit_target_path_alignment(*, source_arrays, source_array_headers, source_certificate,
        source_schema, targets, target_certificate, fit_task_contract, fit_class_prior,
        fixed_levels, fixed_quantiles, provenance, max_rows, level_class_intersections=False):
    """Cached FIT outcomes only: fixed classes/levels, per-unit missingness, no projection."""
    _need(type(level_class_intersections) is bool,'H4_ALIGNMENT_LEVEL_CLASS_BOOL')
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    from gx1.audit.native_m5_price_path_readout_v1 import _clock, _ref
    from gx1.audit.native_m5_price_path_dataset_v1 import SCHEMA as DATASET_SCHEMA
    task, cert, prior, _ = owner._h4_preference_model_data(fit_task_contract,target_certificate,fit_class_prior)
    required=('design','source_arrays','source_certificate','source_schema','fit_task_contract','fit_target_certificate','fit_class_prior','fixed_levels')
    _need(type(provenance) is dict and set(required)<=set(provenance),'H4_ALIGNMENT_PROVENANCE')
    refs={k:_ref(provenance[k]) for k in required}
    adopted_design=({'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FIT_LEVEL_CLASS_PATH_DESIGN_001.json',
        'sha256':'c07591acd0685317054fa1dd319af0cae8f44f59cb3d408f430664d09ddb2869'} if level_class_intersections else
        {'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FIT_TARGET_PATH_ALIGNMENT_DESIGN_V002.json',
        'sha256':'5fc02e3872bd732153d40f308618b65d348ac52606308ccf4f115787147160fd'})
    _need(refs['design']==adopted_design,'H4_ALIGNMENT_ADOPTED_DESIGN')
    level_ref={'path':'/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/RAW_001/F1_FIT_LEVELS.json',
        'sha256':'9feec8e9cc01de7566483f44b54f51ac491ecc5bcc377b75cddb624374bbc5a7'}
    _need(refs['fixed_levels']==source_certificate['levels']==source_schema['levels']==level_ref
        and refs['source_arrays']==task['source_arrays'] and refs['source_certificate']==task['source_certificate']
        and refs['source_schema']==task['source_schema'] and refs['fit_task_contract']==prior['task_contract'], 'H4_ALIGNMENT_SOURCE_REFS')
    expected=h4_preference_fit_contract(source_certificate=source_certificate,source_certificate_ref=refs['source_certificate'],
        source_schema=source_schema,source_schema_ref=refs['source_schema'],fit_cutoff_ns=task['fit_cutoff_ns'],
        expected_class_counts=task['expected_class_counts'],design_ref=task['design_ref'])
    _need(task==expected and set(source_arrays)==set(source_array_headers)==set(_H4_SCORE_PATH_KEYS)
        and all(source_array_headers[k]==source_certificate['array_headers'][k] for k in source_arrays), 'H4_ALIGNMENT_SOURCE_CONTRACT')
    _need(type(fixed_quantiles) in (list,tuple) and all(type(v) in (int,float) for v in fixed_quantiles)
        and list(fixed_quantiles)==[0.,.5,.9,.95,.99,1.], 'H4_ALIGNMENT_FIXED_QUANTILES')
    _direction_bound_arrays(source_arrays,source_array_headers,_H4_SCORE_PATH_KEYS)
    _need(set(targets)==set(cert['array_headers'])==set(_H4_PREFERENCE_TARGET_KEYS),'H4_ALIGNMENT_CACHED_TARGET_KEYS')
    _direction_bound_arrays(targets,cert['array_headers'],_H4_PREFERENCE_TARGET_KEYS)
    issue,rows=source_arrays['issue_ns'],source_arrays['source_rows'];_clock(issue,max_rows);n=len(issue)
    spec=issue_path_contract();duration=np.asarray(spec['horizon_minutes'],np.int64)*60_000_000_000
    _need(n==task['rows']==cert['rows'] and rows.dtype==np.int64 and rows.shape==(n,)
        and np.all(rows>=0) and np.all(np.diff(rows)>0) and np.all(issue>=task['lower_ns']) and np.all(issue<task['fit_cutoff_ns'])
        and np.all(issue<=np.iinfo(np.int64).max-int(duration.max()))
        and metrics.digest(issue)==task['issue_ns_sha256'] and metrics.digest(rows)==task['source_rows_sha256']
        and np.array_equal(targets['issue_ns'],issue) and np.array_equal(targets['source_rows'],rows), 'H4_ALIGNMENT_FULL_FIT_AXIS')
    endpoint=source_arrays['endpoint_ns'];path,mature,scale=(source_arrays[k] for k in ('path_observed','path_mature','scale_known'))
    shape=(n,5)
    _need(endpoint.dtype==np.int64 and endpoint.shape==shape and np.array_equal(endpoint,issue[:,None]+duration)
        and all(a.dtype==np.bool_ and a.shape==shape for a in (path,mature,scale))
        and np.array_equal(mature,endpoint<task['fit_cutoff_ns']) and not np.any(path&~mature),'H4_ALIGNMENT_SOURCE_CLOCK_MASKS')
    regression,mask,available=(source_arrays[k] for k in ('regression','regression_mask','regression_available_ns'))
    _need(regression.dtype==np.float64 and mask.dtype==np.bool_ and available.dtype==np.int64
        and regression.shape==mask.shape==available.shape==(n,35) and np.array_equal(np.isfinite(regression),mask)
        and np.isnan(regression[~mask]).all(),'H4_ALIGNMENT_REGRESSION_DOMAIN')
    fields=('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper');paths={};observed={'atr':path&scale,'bps':path}
    for unit in ('atr','bps'):
        for field in fields:
            a=source_arrays[field+'_'+unit];valid=np.repeat(observed[unit][...,None],2,axis=2)
            _need(a.dtype==np.float64 and a.shape==shape+(2,) and np.array_equal(np.isfinite(a),valid)
                and np.isnan(a[~valid]).all(),'H4_ALIGNMENT_PATH_DOMAIN_'+field+'_'+unit)
        lower,upper=(source_arrays[f+'_'+unit] for f in fields[1:]);valid=np.repeat(observed[unit][...,None],2,axis=2)
        _need(np.all(lower[valid]>=0) and np.all(upper[valid]>=lower[valid]),'H4_ALIGNMENT_MAE_BOUNDS_'+unit)
        paths[unit]=np.stack([source_arrays[field+'_'+unit][:,3,:] for field in fields],axis=2)
    for col,coordinate in enumerate(source_schema['regression']):
        j=coordinate['index'][0]
        _need(np.array_equal(available[:,col],np.where(mask[:,col],endpoint[:,j],-1))
            and np.all(available[:,col][mask[:,col]]<task['fit_cutoff_ns']),'H4_ALIGNMENT_REGRESSION_CLOCK')
        if coordinate['field'] in tuple(field+'_atr' for field in fields):
            side=coordinate['index'][1];a=source_arrays[coordinate['field']][:,j,side]
            _need(coordinate=={'name':fields[(col-1)%7%3]+'.'+TIMEFRAMES[j]+'.'+('UP','DOWN')[side]+'.ATR',
                    'field':fields[(col-1)%7%3]+'_atr','index':[j,side],'mask':'path_observed&scale_known','unit':'issue_causal_TF_ATR'}
                and np.array_equal(mask[:,col],observed['atr'][:,j])
                and np.array_equal(regression[:,col],a,equal_nan=True),'H4_ALIGNMENT_ALL_TF_REGRESSION_ALIASES')
    labels,known,ta=(targets[k] for k in ('preference_class','preference_mask','preference_available_ns'))
    _need(labels.dtype==ta.dtype==np.int64 and known.dtype==np.bool_ and labels.shape==known.shape==ta.shape==(n,)
        and np.array_equal(known,observed['atr'][:,3]) and np.isin(labels[known],(0,1,2)).all() and np.all(labels[~known]==-1)
        and np.array_equal(ta,np.where(known,endpoint[:,3],-1)),'H4_ALIGNMENT_CACHED_TARGET_MASKS')
    active=np.flatnonzero(known).astype(np.int64)
    _need(int(known.sum())==cert['known_rows'] and n-len(active)==cert['unknown_rows']
        and np.bincount(labels[known],minlength=3).tolist()==cert['class_counts']==prior['class_counts']
        and metrics.digest(known)==cert['common_known_mask_sha256'] and metrics.digest(active)==cert['active_FIT_rows_sha256']
        and metrics.digest(issue[known])==cert['active_FIT_issue_ns_sha256']
        and metrics.digest(rows[known])==cert['active_FIT_source_rows_sha256'],'H4_ALIGNMENT_CACHED_TARGET_SUPPORT')
    atr=paths['atr'];mf=np.full(n,-2,np.int8);ma=np.full(n,-2,np.int8);v=atr[known]
    mf[known]=np.where(v[:,0,0]<v[:,1,0],-1,np.where(v[:,0,0]>v[:,1,0],1,0))
    ma[known]=np.where(v[:,0,2]<v[:,1,2],-1,np.where(v[:,0,2]>v[:,1,2],1,0))
    up=known&(mf==1)&(ma==-1);down=known&(mf==-1)&(ma==1)
    _need(np.array_equal(labels==0,up) and np.array_equal(labels==1,down)
        and np.array_equal(labels==2,known&~(up|down)),'H4_ALIGNMENT_STRICT_CACHED_CLASS_FORMULA')
    levels=owner._sealed(fixed_levels,'H4_ALIGNMENT_FROZEN_LEVEL_SEAL')
    level_values=np.asarray(levels['levels_atr'],np.float64);level_known=np.asarray(levels['level_known'])
    _need(levels['schema_version']==DATASET_SCHEMA+'_fit_levels' and levels['fold_id']=='F1'
        and levels['target_contract_sha256']==spec['contract_sha256'] and levels['timeframes']==list(TIMEFRAMES)
        and levels['side_order']==['UP','DOWN'] and levels['level_names']==['q25','q50','q75','q90']
        and levels['quantiles']==[.25,.5,.75,.9] and levels['quantile_method']=='numpy.linear'
        and levels['domain']=='strictly_positive_mfe_atr' and levels['score_labels_used'] is False
        and all(levels[k] is False for k in ('model_fit','prior_fit','normalization_fit'))
        and levels['nonpositive_rows_retained_as_negative_event_examples'] is True
        and levels['fit_cutoff_ns']==task['fit_cutoff_ns'] and levels['fit_issue_ns_sha256']==task['issue_ns_sha256']
        and levels['fit_source_rows_sha256']==task['source_rows_sha256']
        and levels['original_population']=={'arrays':source_certificate['original_arrays'],'certificate':source_certificate['original_certificate'],
            'issue_ns_sha256':task['issue_ns_sha256'],'source_rows_sha256':task['source_rows_sha256'],
            'lower_ns':task['lower_ns'],'upper_ns':task['fit_cutoff_ns'],'rows':n}
        and level_known.dtype==np.bool_ and level_known.shape==level_values.shape==(5,2,4)
        and np.isfinite(level_values[level_known]).all() and np.all(level_values[level_known]>0)
        and np.isnan(level_values[~level_known]).all() and level_known[3].all()
        and np.all(np.diff(level_values[3],axis=1)>=0)
        and metrics.digest(level_values)==levels['levels_array_sha256']
        and metrics.digest(level_known)==levels['level_known_sha256'],'H4_ALIGNMENT_FROZEN_LEVEL_BINDING')
    for side,name in enumerate(('UP','DOWN')):
        vals=atr[known,side,0];support=levels['support']['H4'][name]
        _need(support['status']=='OBSERVED_POSITIVE_FIT_QUANTILES' and all(type(support[k]) is int and support[k]==value for k,value in {'total_rows':n,'observed_ATR_rows':len(vals),
            'positive':int((vals>0).sum()),'zero':int((vals==0).sum()),'negative':int((vals<0).sum()),'unknown':n-len(vals)}.items()),
            'H4_ALIGNMENT_FROZEN_LEVEL_SUPPORT')
    classes={name:labels==j for j,name in enumerate(_H4_PREFERENCE_CLASSES)};classes['UNKNOWN']=~known
    def cell(take):
        count=int(take.sum());out={'full_rows':count,'known_rows':int((take&known).sum()),'UNKNOWN_rows':int((take&~known).sum()),
            'class_counts':{name:int((take&mask).sum()) for name,mask in classes.items()},'mask_sha256':metrics.digest(take),'path_units':{}}
        for unit in ('atr','bps'):
            good=take&observed[unit][:,3];k=int(good.sum())
            out['path_units'][unit]={'observed_rows':k,'missing_rows':count-k,'observed_mask_sha256':metrics.digest(good),
                'observed_class_counts':{name:int((good&mask).sum()) for name,mask in classes.items()},
                'both_sides':{name:{**{field:_direction_summary(paths[unit][good,side,j],fixed_quantiles)
                    for j,field in enumerate(fields)}, 'pre_mfe_mae_bound_width':_direction_summary(
                        paths[unit][good,side,2]-paths[unit][good,side,1],fixed_quantiles)} for side,name in enumerate(('UP','DOWN'))}}
        return out
    def population(pop):
        strata={'all_rows':pop,'all_known':pop&known,**{name:pop&mask for name,mask in classes.items()}}
        relation={left:{right:cell(pop&known&(mf==i)&(ma==j)) for j,right in ((-1,'LESS'),(0,'EQUAL'),(1,'GREATER'))}
            for i,left in ((-1,'LESS'),(0,'EQUAL'),(1,'GREATER'))}
        unresolved={'conflict':cell(pop&(labels==2)&(mf!=0)&(ma!=0)),
            'partial_tie':cell(pop&(labels==2)&((mf==0)^(ma==0))), 'full_tie':cell(pop&(labels==2)&(mf==0)&(ma==0))}
        qgroups={}
        for side,name in enumerate(('UP','DOWN')):
            qgroups[name]={}
            for j,level in enumerate(levels['level_names']):
                take=np.zeros(n,bool);take[known]=atr[known,side,0]>=level_values[3,side,j]
                qgroups[name][level]={'fixed_level_ATR':float(level_values[3,side,j]),'comparison':'MFE_ATR>=fixed_F1_positive_MFE_level',
                    'conditioning':'HINDSIGHT_full_path_outcome_not_first_hit_or_episode',**cell(pop&take)}
                if level_class_intersections:
                    cohort=qgroups[name][level]
                    children={label:cell(pop&take&mask) for label,mask in classes.items()}
                    _need(all(sum(v[key] for v in children.values())==cohort[key] for key in ('full_rows','known_rows','UNKNOWN_rows'))
                        and all(children[label]['full_rows']==cohort['class_counts'][label] for label in classes)
                        and all(sum(v['path_units'][unit][key] for v in children.values())==cohort['path_units'][unit][key]
                            for unit in ('atr','bps') for key in ('observed_rows','missing_rows'))
                        and all(sum(v['path_units'][unit]['observed_class_counts'][label] for v in children.values())
                            ==cohort['path_units'][unit]['observed_class_counts'][label] for unit in ('atr','bps') for label in classes),
                        'H4_ALIGNMENT_LEVEL_CLASS_ADDITIVE_SUPPORT')
                    cohort['class_strata']=children
        return {'support':cell(pop),'strata':{name:cell(take) for name,take in strata.items()},
            'MFE_UP_vs_DOWN_by_MAE_upper_UP_vs_DOWN':relation,'UNRESOLVED_components':unresolved,
            'fixed_positive_MFE_level_groups':qgroups,'mask_observations':{
                'not_mature':int((pop&~mature[:,3]).sum()),'mature_but_path_unobserved':int((pop&mature[:,3]&~path[:,3]).sum()),
                'path_observed_scale_unknown':int((pop&path[:,3]&~scale[:,3]).sum()),
                'precise_gap_source_or_ATR_cause':'UNKNOWN_not_present_in_20_cached_arrays'}}
    months=issue.astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    return _seal({'schema_version':('gx1_H4_FIT_level_class_path_intersections_v1' if level_class_intersections else 'gx1_H4_FIT_target_path_alignment_v1'),
        **({'level_class_intersections':True,
            'level_class_intersection_scope':'UNKNOWN_is_structurally_empty_from_known_MFE_ATR_eligibility_not_evidence_of_absent_large_moves_or_low_MAE;additivity_is_counts_support_not_class_quantiles'}
            if level_class_intersections else {}),'population_role':'FIT','fold_id':'F1',
        'full_rows':n,'known_rows':len(active),'UNKNOWN_rows':n-len(active),'class_counts':cert['class_counts'],
        'issue_ns_sha256':metrics.digest(issue),'source_rows_sha256':metrics.digest(rows),
        'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        'FIT_prior_contract_sha256':prior['contract_sha256'],'fixed_levels_contract_sha256':levels['contract_sha256'],
        'global':population(np.ones(n,bool)),'per_UTC_month':{month:population(months==month) for month in np.unique(months)},
        'fixed_quantiles':list(fixed_quantiles),'quantile_convention':'numpy.linear_sample_quantiles',
        'HINDSIGHT':True,'overlapping_four_hour_issues_not_independent':True,
        'UNRESOLVED_semantics':'known_conservative_bound_tradeoff_or_exact_tie_never_noise_FLAT_or_forecast_uncertainty',
        'unit_observability':{'atr':'path_observed&scale_known','bps':'path_observed'},
        'ATR_evidence':'bound_cached_source_contract_only_no_fresh_asof_or_ATR_conversion_proof',
        'relation_table_semantics':'known_rows_exact_MFE_UP_comparison_and_conservative_MAE_upper_UP_comparison_to_DOWN',
        'cached_class_formula_verified_without_projection':True,
        'provenance':provenance,'source_array_headers':source_array_headers,'target_array_headers':cert['array_headers'],
        'cached_source_arrays_consumed':15,'cached_target_arrays_consumed':5,'target_projections':0,'new_target_materializations':0,
        'target_statistics_fits':0,'level_fits':0,'normalization_fits':0,'model_fits':0,'model_constructions':0,'NN_forwards':0,
        'optimizer_updates':0,'SCORE_rows':0,'TEST_rows':0,'forecast_or_calibration_claim':False,'economic_edge_proven':False,
        'forecast_rule_changed':False,'training_authorized':False,'trading_authority':False})


# Opt-in dynamic-mode/turn evaluation. All arrays are caller-authenticated metadata;
# no IO, fitting, model construction, trade rule, or probability repair occurs here.
_DYNAMIC_LOGITS = ('dynamic_activity_logits', 'dynamic_quiet_direction_logits',
                   'dynamic_active_direction_logits', 'first_turn_logits')
_DYNAMIC_REFERENCES = ('own_INITIAL_F32', 'frozen_TRAIN_F64')
_DYNAMIC_FOUR = ('QUIET_DOWN', 'QUIET_UP', 'ACTIVE_DOWN', 'ACTIVE_UP')
_DYNAMIC_THREE = ('DOWN', 'FLAT', 'UP')


def dynamic_transition_acceptance_contract():
    """Predeclared bounded-test criteria; parent joint50 criteria stay separate."""
    return _seal({'schema_version': 'gx1_dynamic_transition_acceptance_v1',
        'timeframes': list(TIMEFRAMES), 'finite_references': list(_DYNAMIC_REFERENCES),
        'state': 'each_TF_coarsened_NLL_and_Brier_strictly_better_both_finite_references',
        'first_turn': 'each_TF_first_turn_NLL_and_Brier_strictly_better_both_finite_references',
        'persistence': 'each_TF_state_and_first_turn_Brier_strictly_better_on_identical_known_cohorts',
        'ranking': 'each_TF_first_turn_AUC_above_half_when_both_classes_exist',
        'unsupported': 'UNKNOWN_not_qualified_no_guessed_metric',
        'TRAIN_component_support': 'frozen_TRAIN_prior_fit_status_required_for_full_scope_qualification',
        'unfitted_quiet': 'uniform_reference_only_numeric_scores_retained_no_full4_learning_or_calibration_claim',
        'parent_requirements': 'retain_parent50_proper_score_and_all35_nonworsening_requirements',
        'hard_alert': 'unique_argmax_binary_logit_strictly_positive_tie_unresolved',
        'lead': 'first_confirmed_opposite_event_time_minus_issue_not_physical_pivot_time',
        'weights_or_selection': False, 'trading_authority': False})


def _dynamic_storage(value, shape, kind, name):
    _need(isinstance(value, np.ndarray) and value.shape == shape, 'DYNAMIC_' + name + '_SHAPE')
    if kind == 'float':
        _need(value.dtype in (np.dtype('float32'), np.dtype('float64'))
              and np.isfinite(value).all(), 'DYNAMIC_' + name + '_FLOAT')
    elif kind == 'id':
        _need(value.dtype == np.dtype('S64'), 'DYNAMIC_' + name + '_ID')
    else:
        _need(value.dtype == np.dtype(kind), 'DYNAMIC_' + name + '_DTYPE')
    return value


def _dynamic_validate(model_output, truth, reference_outputs, fold_upper_ns, target_contract):
    from gx1.contracts.market_state_native_m5_targets_v1 import dynamic_transition_contract, DYNAMIC_TRANSITION_HORIZONS
    _need(target_contract == dynamic_transition_contract(), 'DYNAMIC_CANONICAL_CONTRACT')
    _need(type(truth) is dict and isinstance(truth.get('issue_ns'), np.ndarray), 'DYNAMIC_TRUTH')
    issues = truth['issue_ns']; n = len(issues); shape = (n, len(TIMEFRAMES))
    _dynamic_storage(issues, (n,), 'int64', 'ISSUE')
    _need(n > 0 and np.all(issues > 0) and np.all(issues % TICK_NS == 0)
          and np.all(np.diff(issues) > 0) and type(fold_upper_ns) is int
          and 0 < fold_upper_ns and np.all(issues < fold_upper_ns), 'DYNAMIC_CLOCK')
    for key in ('state_activity', 'state_activity_known', 'state_direction_known',
                'first_turn', 'first_turn_known', 'current_activity',
                'current_activity_known', 'current_direction_known',
                'endpoint_observed', 'reversal_count_known'):
        _dynamic_storage(truth.get(key), shape, 'bool', key)
    for key in ('state_direction', 'current_direction'):
        value = _dynamic_storage(truth.get(key), shape, 'int8', key)
        _need(np.isin(value, (-1, 0, 1)).all()
              and np.array_equal(value != 0, truth[key + '_known']), 'DYNAMIC_DIRECTION_' + key)
    for key in ('endpoint_ns', 'current_available_ns', 'first_turn_ns', 'first_turn_risk_end_ns'):
        _dynamic_storage(truth.get(key), shape, 'int64', key)
    for key in ('current_segment_id', 'target_segment_id'):
        _dynamic_storage(truth.get(key), shape, 'int64', key)
        _need(np.all(truth[key] >= -1), 'DYNAMIC_SEGMENT_ID')
    _dynamic_storage(truth.get('first_turn_id'), shape, 'id', 'first_turn_id')
    count = truth.get('reversal_count')
    _need(isinstance(count, np.ndarray) and count.shape == shape and count.dtype.kind in 'iu'
          and np.all(count[truth['reversal_count_known']] >= 0), 'DYNAMIC_REVERSAL_COUNT')
    censor = truth.get('first_turn_censor_reason')
    _need(isinstance(censor, np.ndarray) and censor.shape == shape
          and censor.dtype == np.dtype('uint8') and np.isin(censor, tuple(range(7))).all(), 'DYNAMIC_CENSOR_REASON')
    endpoint = issues[:, None] + np.asarray(DYNAMIC_TRANSITION_HORIZONS, np.int64)[None] * 60_000_000_000
    _need(np.array_equal(endpoint, truth['endpoint_ns']), 'DYNAMIC_EXACT_ENDPOINTS')
    available = truth['current_available_ns']; current_known = truth['current_activity_known'] | truth['current_direction_known']
    _need(np.all(available >= -1) and np.all(available[available >= 0] <= np.broadcast_to(issues[:, None], shape)[available >= 0])
          and np.all(available[current_known] >= 0), 'DYNAMIC_NO_FUTURE_CURRENT')
    for key in ('current_atr_available_ns', 'current_anchor_atr_available_ns'):
        if key in truth:
            stamp = _dynamic_storage(truth[key], shape, 'int64', key)
            _need(np.all(stamp >= -1) and np.all(stamp[stamp >= 0] <= np.broadcast_to(issues[:, None], shape)[stamp >= 0]),
                  'DYNAMIC_NO_FUTURE_CURRENT_' + key)
    state_known = truth['state_activity_known'] | truth['state_direction_known']
    _need(not np.any(state_known & ((endpoint >= fold_upper_ns) | ~truth['endpoint_observed'])),
          'DYNAMIC_STATE_MATURITY')
    first_known, positive = truth['first_turn_known'], truth['first_turn']
    hit = first_known & positive; event_ns = truth['first_turn_ns']; risk_end = truth['first_turn_risk_end_ns']
    issue_grid = np.broadcast_to(issues[:, None], shape)
    _need(np.all((risk_end >= issue_grid) & (risk_end <= endpoint) & (risk_end <= fold_upper_ns))
          and not np.any(first_known & (endpoint >= fold_upper_ns))
          and np.all((event_ns[hit] > issue_grid[hit]) & (event_ns[hit] <= risk_end[hit])
                     & (event_ns[hit] < fold_upper_ns))
          and np.all(truth['first_turn_id'][hit] != b'')
          and np.all(event_ns[~hit] == -1) and np.all(truth['first_turn_id'][~hit] == b'')
          and not np.any(first_known & ~positive & ((endpoint >= fold_upper_ns) | (risk_end != endpoint))),
          'DYNAMIC_FIRST_EVENT_CLOCK')
    _need(type(reference_outputs) is dict and set(reference_outputs) == set(_DYNAMIC_REFERENCES),
          'DYNAMIC_REFERENCE_KEYS')
    all_outputs = {'model': model_output, **reference_outputs}
    for name, output in all_outputs.items():
        _need(type(output) is dict and set(output) == set(_DYNAMIC_LOGITS), 'DYNAMIC_OUTPUT_KEYS_' + name)
        for key in _DYNAMIC_LOGITS:
            _dynamic_storage(output[key], shape, 'float', name + '_' + key)
    return issues, all_outputs


def _dynamic_decode(output):
    a, q, s, e = (output[key].astype(np.float64) for key in _DYNAMIC_LOGITS)
    neg = lambda z: -np.logaddexp(0., z)
    pos = lambda z: -np.logaddexp(0., -z)
    logs = np.stack((neg(a) + neg(q), neg(a) + pos(q),
                     pos(a) + neg(s), pos(a) + pos(s)), axis=-1)
    up = np.logaddexp(logs[..., 1], logs[..., 3])
    down = np.logaddexp(logs[..., 0], logs[..., 2])
    market = np.stack((logs[..., 2], neg(a), logs[..., 3]), axis=-1)
    _need(np.isfinite(logs).all() and np.isfinite(market).all()
          and np.isfinite(up - down).all(), 'DYNAMIC_FINITE_DECODE')
    return {'log4': logs, 'log3': market, 'mode_logits': up - down,
            'activity_logits': a, 'quiet_logits': q, 'active_logits': s,
            'event_logits': e}


def _dynamic_argmax(logs):
    greatest = logs.max(axis=1, keepdims=True)
    return np.where((logs == greatest).sum(axis=1) == 1, logs.argmax(axis=1), -1)


def _dynamic_sums(loss, brier, endpoints):
    n = len(loss)
    _need(loss.shape == brier.shape == endpoints.shape
          and np.isfinite(loss).all() and np.isfinite(brier).all(), 'DYNAMIC_FINITE_SUMS')
    weights, unique = metrics._review_weights(endpoints)
    return {'known_count': n, 'unique_endpoint_count': unique,
            'NLL_sum': float(loss.sum()), 'Brier_sum': float(brier.sum()),
            'NLL': float(loss.mean()) if n else None, 'Brier': float(brier.mean()) if n else None,
            'equal_endpoint_NLL': _mean(loss, weights), 'equal_endpoint_Brier': _mean(brier, weights),
            'status': 'KNOWN' if n else 'UNKNOWN_NO_SUPPORT'}


def _dynamic_binary(logits, labels, endpoints):
    z = logits.astype(np.float64); y = labels.astype(np.bool_)
    p = np.exp(-np.logaddexp(0., -z))
    out = _dynamic_sums(np.logaddexp(0., np.where(y, -z, z)), np.square(p - y), endpoints)
    positive, negative, tie = z > 0, z < 0, z == 0
    tp = int((positive & y).sum()); fp = int((positive & ~y).sum())
    tn = int((negative & ~y).sum()); fn = int((~positive & y).sum())
    out.update(positive_count=int(y.sum()), negative_count=int((~y).sum()),
        AUC=metrics.exact_auc(z, y), TP=tp, FP=fp, TN=tn, FN=fn,
        predicted_positive_count=int(positive.sum()), unresolved_count=int(tie.sum()),
        unresolved_positive_count=int((tie & y).sum()), unresolved_negative_count=int((tie & ~y).sum()),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / int(y.sum()) if y.any() else None,
        hard_rule='logit>0_positive_logit<0_negative_exact_tie_unresolved')
    return out


def _dynamic_multiclass(logs, labels, endpoints, names):
    labels = labels.astype(np.int64); n = len(labels); width = len(names)
    p = np.exp(logs)
    loss = -logs[np.arange(n), labels]
    brier = np.square(p - np.eye(width)[labels]).sum(axis=1)
    out = _dynamic_sums(loss, brier, endpoints)
    pred = _dynamic_argmax(logs) if n else np.empty(0, np.int64)
    confusion = np.zeros((width, width + 1), np.int64)
    if n: np.add.at(confusion, (labels, np.where(pred < 0, width, pred)), 1)
    out.update(class_order=list(names), confusion_true_by_prediction_with_unresolved=confusion.tolist(),
        unresolved_count=int((pred < 0).sum()))
    return out


def _dynamic_coarsened(decoded, truth, j, rows):
    ak, dk = truth['state_activity_known'][:, j], truth['state_direction_known'][:, j]
    a, up = truth['state_activity'][:, j], truth['state_direction'][:, j] == 1
    full = rows & ak & dk; only_a = rows & ak & ~dk; only_d = rows & dk & ~ak
    known = full | only_a | only_d
    loss = np.zeros(len(rows), np.float64); brier = np.zeros_like(loss)
    labels = 2 * a.astype(np.int64) + up.astype(np.int64)
    logs = decoded['log4'][:, j]
    indices = np.flatnonzero(full)
    loss[full] = -logs[indices, labels[full]]
    brier[full] = np.square(np.exp(logs[full]) - np.eye(4)[labels[full]]).sum(axis=1)
    for mask, z, y in ((only_a, decoded['activity_logits'][:, j], a),
                       (only_d, decoded['mode_logits'][:, j], up)):
        loss[mask] = np.logaddexp(0., np.where(y[mask], -z[mask], z[mask]))
        brier[mask] = 2 * np.square(np.exp(-np.logaddexp(0., -z[mask])) - y[mask])
    out = _dynamic_sums(loss[known], brier[known], truth['endpoint_ns'][known, j])
    out.update(full4_count=int(full.sum()), activity_only_count=int(only_a.sum()),
        direction_only_count=int(only_d.sum()),
        Brier_convention='sum_squared_partition_mass_error_full4_or_observed_binary_partition')
    return out


def _dynamic_panel(decoded, truth, j, rows):
    a, up = truth['state_activity'][:, j], truth['state_direction'][:, j] == 1
    ak, dk = truth['state_activity_known'][:, j], truth['state_direction_known'][:, j]
    endpoint = truth['endpoint_ns'][:, j]
    full = rows & ak & dk; market = rows & ak & (~a | dk)
    y4 = 2 * a.astype(np.int64) + up.astype(np.int64)
    y3 = np.where(~a, 1, np.where(up, 2, 0))
    out = {'state_coarsened': _dynamic_coarsened(decoded, truth, j, rows),
           'state4': _dynamic_multiclass(decoded['log4'][full, j], y4[full], endpoint[full], _DYNAMIC_FOUR),
           'state3': _dynamic_multiclass(decoded['log3'][market, j], y3[market], endpoint[market], _DYNAMIC_THREE)}
    for name, key, mask, label in (
            ('activity', 'activity_logits', rows & ak, a),
            ('quiet_direction', 'quiet_logits', rows & ak & ~a & dk, up),
            ('active_direction', 'active_logits', rows & ak & a & dk, up),
            ('mode', 'mode_logits', rows & dk, up),
            ('first_turn', 'event_logits', rows & truth['first_turn_known'][:, j], truth['first_turn'][:, j])):
        out[name] = _dynamic_binary(decoded[key][mask, j], label[mask], endpoint[mask])
    return out


def _dynamic_transition_tables(decoded, truth, j, rows):
    ca, cd = truth['current_activity'][:, j], truth['current_direction'][:, j]
    current_known = truth['current_activity_known'][:, j] & truth['current_direction_known'][:, j]
    future_known = truth['state_activity_known'][:, j] & truth['state_direction_known'][:, j]
    now = 2 * ca.astype(np.int64) + (cd == 1).astype(np.int64)
    future = 2 * truth['state_activity'][:, j].astype(np.int64) + (truth['state_direction'][:, j] == 1).astype(np.int64)
    current_id, target_id = truth['current_segment_id'][:, j], truth['target_segment_id'][:, j]
    segment_known = (current_id >= 0) & (target_id >= 0)
    same = segment_known & (current_id == target_id)
    out = {}
    for name, segment in (('same_segment', same), ('cross_gap', segment_known & ~same),
                           ('unresolved_segment', ~segment_known)):
        mask = rows & current_known & future_known & segment
        counts = np.zeros((4, 4), np.int64)
        if mask.any(): np.add.at(counts, (now[mask], future[mask]), 1)
        out[name] = {'known_count': int(mask.sum()), 'true_current_by_future': counts.tolist(),
            'future_scores': _dynamic_multiclass(decoded['log4'][mask, j], future[mask],
                                                 truth['endpoint_ns'][mask, j], _DYNAMIC_FOUR)}
    return out


def _dynamic_event_capture(event_logits, truth, j, rows):
    known = rows & truth['first_turn_known'][:, j]
    positive = known & truth['first_turn'][:, j]
    indices = np.flatnonzero(positive)
    ids = truth['first_turn_id'][:, j]; issues = truth['issue_ns']
    event_ns = truth['first_turn_ns'][:, j]
    all_ids, inverse = np.unique(ids[indices], return_inverse=True)
    groups = len(all_ids); maximum = np.iinfo(np.int64).max
    counts = np.bincount(inverse, minlength=groups)
    lower = np.full(groups, maximum, np.int64)
    upper = np.full(groups, -1, np.int64)
    np.minimum.at(lower, inverse, event_ns[indices])
    np.maximum.at(upper, inverse, event_ns[indices])
    _need(np.array_equal(lower, upper), 'DYNAMIC_EVENT_ID_TIME_IDENTITY')
    eligible = truth['current_direction_known'][indices, j] & (issues[indices] < event_ns[indices])
    eligible_counts = np.bincount(inverse[eligible], minlength=groups)
    alerts = event_logits[:, j] > 0
    captured = eligible & alerts[indices]
    first = np.full(groups, maximum, np.int64)
    np.minimum.at(first, inverse[captured], issues[indices[captured]])
    records = []
    for k, event_id in enumerate(all_ids):
        observed = first[k] != maximum
        records.append({'first_turn_id': event_id.decode('ascii'), 'confirmation_ns': int(lower[k]),
            'known_positive_issue_windows': int(counts[k]),
            'eligible_issue_windows': int(eligible_counts[k]), 'eligible': bool(eligible_counts[k]),
            'captured': bool(observed), 'missed': bool(eligible_counts[k] and not observed),
            'earliest_captured_issue_ns': int(first[k]) if observed else None,
            'lead_to_confirmation_ns': int(lower[k] - first[k]) if observed else None})
    negatives = known & ~truth['first_turn'][:, j]
    false_windows = negatives & alerts
    return {'all_known_actual_first_turn_events': groups,
        'eligible_actual_first_turn_events': sum(v['eligible'] for v in records),
        'captured_actual_first_turn_events': sum(v['captured'] for v in records),
        'missed_eligible_actual_first_turn_events': sum(v['missed'] for v in records),
        'actual_events_without_eligible_issue': sum(not v['eligible'] for v in records),
        'false_positive_known_issue_windows': int(false_windows.sum()),
        'unique_false_positive_endpoint_windows': int(np.unique(truth['endpoint_ns'][false_windows, j]).size),
        'unknown_issue_windows': int((rows & ~truth['first_turn_known'][:, j]).sum()),
        'records': records, 'lead_is_to_confirmation_not_backdated_physical_pivot': True,
        'event_universe': 'known_positive_first_turn_IDs_reachable_by_declared_issue_horizon_cohort_not_independent_raw_tape_universe',
        'false_alerts_are_windows_not_invented_market_event_clusters': True}

def _dynamic_moment(values):
    return {'count': len(values), 'sum': float(values.sum()),
            'mean': float(values.mean()) if len(values) else None,
            'minimum': float(values.min()) if len(values) else None,
            'maximum': float(values.max()) if len(values) else None}


def _dynamic_discrepancy(decoded, truth, j, rows):
    current_id, target_id = truth['current_segment_id'][:, j], truth['target_segment_id'][:, j]
    mask = rows & (current_id >= 0) & (current_id == target_id) & truth['current_direction_known'][:, j]
    mask &= truth['state_direction_known'][:, j] & truth['first_turn_known'][:, j]
    was_up = truth['current_direction'][:, j] == 1
    z = decoded['mode_logits'][:, j]
    opposite = np.exp(-np.logaddexp(0., np.where(was_up, z, -z)))
    event = np.exp(-np.logaddexp(0., -decoded['event_logits'][:, j]))
    actual_opposite = truth['state_direction'][:, j] != truth['current_direction'][:, j]
    count_known = truth['reversal_count_known'][:, j]
    return {'known_same_segment_count': int(mask.sum()),
        'first_event_minus_mode_opposite_probability': _dynamic_moment((event - opposite)[mask]),
        'first_event_probability_below_mode_opposite_count': int((mask & (event < opposite)).sum()),
        'observed_endpoint_opposite_without_known_first_event_count': int((mask & actual_opposite & ~truth['first_turn'][:, j]).sum()),
        'observed_first_event_with_endpoint_return_mode_count': int((mask & truth['first_turn'][:, j] & ~actual_opposite).sum()),
        'known_multiple_reversal_endpoint_return_mode_count': int((mask & count_known & (truth['reversal_count'][:, j] >= 2) & ~actual_opposite).sum()),
        'probability_discrepancy_is_diagnostic_not_joint_path_law_or_penalty': True}


def _dynamic_infinite_summary(wrong, brier, endpoints):
    errors = int(wrong.sum()); n = len(wrong)
    weights, unique = metrics._review_weights(endpoints)
    return {'known_count': n, 'unique_endpoint_count': unique,
        'NLL_sum': None if errors or not n else 0.0, 'NLL': None if errors or not n else 0.0,
        'NLL_status': 'POSITIVE_INFINITY' if errors else ('FINITE' if n else 'UNKNOWN_NO_SUPPORT'),
        'zero_assigned_probability_error_count': errors, 'Brier_sum': float(brier.sum()),
        'Brier': float(brier.mean()) if n else None, 'equal_endpoint_Brier': _mean(brier, weights),
        'status': 'KNOWN' if n else 'UNKNOWN_NO_SUPPORT'}


def _dynamic_persistence(truth, j, rows):
    current_known = truth['current_activity_known'][:, j] & truth['current_direction_known'][:, j]
    a, d = truth['state_activity'][:, j], truth['state_direction'][:, j]
    ak, dk = truth['state_activity_known'][:, j], truth['state_direction_known'][:, j]
    full = rows & current_known & ak & dk
    only_a = rows & current_known & ak & ~dk
    only_d = rows & current_known & dk & ~ak
    ca, cd = truth['current_activity'][:, j], truth['current_direction'][:, j]
    wrong = np.zeros(len(rows), bool)
    wrong[full] = (ca[full] != a[full]) | (cd[full] != d[full])
    wrong[only_a] = ca[only_a] != a[only_a]
    wrong[only_d] = cd[only_d] != d[only_d]
    known = full | only_a | only_d
    state = _dynamic_infinite_summary(wrong[known], 2 * wrong[known].astype(np.float64),
                                      truth['endpoint_ns'][known, j])
    event_known = rows & truth['first_turn_known'][:, j]
    y = truth['first_turn'][event_known, j]
    event = _dynamic_infinite_summary(y, y.astype(np.float64), truth['endpoint_ns'][event_known, j])
    event.update(positive_count=int(y.sum()), negative_count=int((~y).sum()), TP=0, FP=0,
        FN=int(y.sum()), TN=int((~y).sum()), predicted_positive_count=0,
        AUC=0.5 if y.any() and (~y).any() else None, unresolved_count=0)
    return {'state_coarsened': state, 'first_turn': event,
            'state_cohort': 'known_current_activity_and_mode_with_observed_future_partition',
            'NLL_infinity_is_reported_not_clipped_or_used_as_acceptance_gain': True}



_DYNAMIC_UNKNOWN_SUPPORT = 'UNKNOWN_missing_frozen_TRAIN_support_metadata'


def _dynamic_training_support(value):
    """Frozen TRAIN status only; evaluation observations never refit support."""
    from gx1.contracts.market_state_ta_integrated_objective_v1 import (
        DYNAMIC_LOGIT_KEYS, DYNAMIC_PRIOR_FITTED_STATUS, DYNAMIC_PRIOR_UNFITTED_STATUS)
    _need(tuple(DYNAMIC_LOGIT_KEYS) == _DYNAMIC_LOGITS, 'DYNAMIC_TRAIN_SUPPORT_OWNER_KEYS')
    provided = value is not None
    if not provided:
        status = {key: [_DYNAMIC_UNKNOWN_SUPPORT] * len(TIMEFRAMES) for key in _DYNAMIC_LOGITS}
    else:
        _need(type(value) is dict and set(value) == set(DYNAMIC_LOGIT_KEYS), 'DYNAMIC_TRAIN_SUPPORT_KEYS')
        status = {}
        for key in DYNAMIC_LOGIT_KEYS:
            cells = value[key]
            _need(type(cells) is list and len(cells) == len(TIMEFRAMES)
                  and all(type(cell) is str and cell in (DYNAMIC_PRIOR_FITTED_STATUS,
                      DYNAMIC_PRIOR_UNFITTED_STATUS) for cell in cells), 'DYNAMIC_TRAIN_SUPPORT_STATUS')
            _need(key == DYNAMIC_LOGIT_KEYS[1]
                  or all(cell == DYNAMIC_PRIOR_FITTED_STATUS for cell in cells),
                  'DYNAMIC_TRAIN_SUPPORT_ONLY_DECLARED_QUIET_UNFITTED')
            status[key] = list(cells)
    scopes = {'state_coarsened': _DYNAMIC_LOGITS[:3], 'state4': _DYNAMIC_LOGITS[:3],
        'state3': (_DYNAMIC_LOGITS[0], _DYNAMIC_LOGITS[2]),
        'activity': (_DYNAMIC_LOGITS[0],), 'quiet_direction': (_DYNAMIC_LOGITS[1],),
        'active_direction': (_DYNAMIC_LOGITS[2],), 'mode': _DYNAMIC_LOGITS[:3],
        'first_turn': (_DYNAMIC_LOGITS[3],)}
    per_tf = {}
    unavailable = []
    for j, tf in enumerate(TIMEFRAMES):
        own = {key: status[key][j] for key in _DYNAMIC_LOGITS}
        per_tf[tf] = {'by_logit': own,
            'scope_complete': {scope: all(own[key] == DYNAMIC_PRIOR_FITTED_STATUS for key in keys)
                               for scope, keys in scopes.items()},
            'scope_status': {scope: {key: own[key] for key in keys} for scope, keys in scopes.items()},
            'reference_only_logits': [key for key in _DYNAMIC_LOGITS if own[key] == DYNAMIC_PRIOR_UNFITTED_STATUS],
            'unknown_support_logits': [key for key in _DYNAMIC_LOGITS if own[key] == _DYNAMIC_UNKNOWN_SUPPORT]}
        unavailable.extend({'timeframe': tf, 'logit_key': key, 'status': own[key]}
                           for key in _DYNAMIC_LOGITS if own[key] != DYNAMIC_PRIOR_FITTED_STATUS)
    return {'provided': provided, 'by_logit': status, 'per_tf': per_tf,
        'unsupported_or_unknown_logits': unavailable,
        'all_requested_TRAIN_components_fitted': not unavailable,
        'origin': 'caller_authenticated_frozen_TRAIN_prior_fit_status_never_evaluation_refit',
        'support_metadata_alone_qualifies_learning_or_calibration': False}


def _dynamic_annotate_support(panel, support):
    for scope in ('state_coarsened', 'state4', 'state3', 'activity',
                  'quiet_direction', 'active_direction', 'mode', 'first_turn'):
        panel[scope]['TRAIN_support_complete'] = support['scope_complete'][scope]
        panel[scope]['TRAIN_fit_status'] = dict(support['scope_status'][scope])
        panel[scope]['reference_only_due_to_unfitted_TRAIN_component'] = bool(
            set(support['scope_status'][scope]) & set(support['reference_only_logits']))
    panel['TRAIN_support'] = support
    return panel


def _dynamic_numeric_status(checks):
    if any(value is False for value in checks.values()):
        return 'FAIL'
    return 'UNKNOWN_NOT_QUALIFIED' if any(value is None for value in checks.values()) else 'PASS_BOUNDED_PREDICTIVE_CRITERIA'


def dynamic_transition_score_sums(*, model_output, truth, reference_outputs,
                                  fold_upper_ns, target_contract, train_support_status=None):
    """Pure all-issue new20-output scores; proper sums/counts and raw event ledger.

    AUC, equal-endpoint means, and unique-event capture require the full declared
    cohort; they are not averages of batch reports. Parent50 scoring is separate.
    """
    issues, outputs = _dynamic_validate(model_output, truth, reference_outputs,
                                       fold_upper_ns, target_contract)
    support = _dynamic_training_support(train_support_status)
    for entry in support['unsupported_or_unknown_logits']:
        if entry['logit_key'] in support['per_tf'][entry['timeframe']]['reference_only_logits']:
            j = TIMEFRAMES.index(entry['timeframe'])
            _need(all(np.all(reference_outputs[name][entry['logit_key']][:, j] == 0)
                      for name in _DYNAMIC_REFERENCES), 'DYNAMIC_UNFITTED_REFERENCE_UNIFORM')
    n = len(issues); rows = np.ones(n, bool); scores = {}
    for name, output in outputs.items():
        decoded = _dynamic_decode(output); per_tf = {}
        for j, tf in enumerate(TIMEFRAMES):
            panel = _dynamic_annotate_support(_dynamic_panel(decoded, truth, j, rows), support['per_tf'][tf])
            current_full = truth['current_activity_known'][:, j] & truth['current_direction_known'][:, j]
            panel['persistence_state_cohort'] = _dynamic_coarsened(decoded, truth, j, current_full)
            panel['transitions'] = _dynamic_transition_tables(decoded, truth, j, rows)
            strata = {
                'CURRENT_QUIET': truth['current_activity_known'][:, j] & ~truth['current_activity'][:, j],
                'CURRENT_ACTIVE': truth['current_activity_known'][:, j] & truth['current_activity'][:, j],
                'CURRENT_ACTIVITY_UNKNOWN': ~truth['current_activity_known'][:, j],
                'CURRENT_DOWN': truth['current_direction_known'][:, j] & (truth['current_direction'][:, j] == -1),
                'CURRENT_UP': truth['current_direction_known'][:, j] & (truth['current_direction'][:, j] == 1),
                'CURRENT_MODE_UNKNOWN': ~truth['current_direction_known'][:, j]}
            panel['by_current_state'] = {key: _dynamic_annotate_support(_dynamic_panel(decoded, truth, j, mask), support['per_tf'][tf]) for key, mask in strata.items()}
            panel['event_capture'] = _dynamic_event_capture(decoded['event_logits'], truth, j, rows)
            panel['mode_first_event_diagnostic'] = _dynamic_discrepancy(decoded, truth, j, rows)
            panel['support'] = {'issue_rows': n, 'unique_endpoints': int(np.unique(truth['endpoint_ns'][:, j]).size),
                'endpoint_observed': int(truth['endpoint_observed'][:, j].sum()),
                'state_activity_known': int(truth['state_activity_known'][:, j].sum()),
                'state_direction_known': int(truth['state_direction_known'][:, j].sum()),
                'first_turn_known': int(truth['first_turn_known'][:, j].sum()),
                'first_turn_unknown': int((~truth['first_turn_known'][:, j]).sum())}
            per_tf[tf] = panel
        scores[name] = {'per_tf': per_tf}
    scores['persistence'] = {'per_tf': {tf: _dynamic_persistence(truth, j, rows) for j, tf in enumerate(TIMEFRAMES)}}
    result = {'schema_version': 'gx1_native_m5_dynamic_transition_score_sums_v1',
        'target_contract_sha256': target_contract['contract_sha256'], 'timeframes': list(TIMEFRAMES),
        'class4_order': list(_DYNAMIC_FOUR), 'market3_order': list(_DYNAMIC_THREE),
        'rows': n, 'issue_ns_sha256': metrics.digest(issues), 'references': scores,
        'train_support': support,
        'independent_binary_first_event_not_global_joint_path_law': True,
        'all_issues_preserved': True, 'new_threshold_or_fit': False,
        'unique_event_and_AUC_not_batch_additive': True, 'trading_authority': False}
    # Serialization itself is a check: infinities must use explicit typed status.
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


def dynamic_transition_acceptance(score):
    """Separate observed numeric criteria from frozen-TRAIN support qualification."""
    _need(type(score) is dict and score.get('schema_version') == 'gx1_native_m5_dynamic_transition_score_sums_v1',
          'DYNAMIC_ACCEPTANCE_SCORE')
    saved_support = score.get('train_support')
    _need(saved_support is None or type(saved_support) is dict, 'DYNAMIC_TRAIN_SUPPORT_RECORD')
    if saved_support is None or saved_support.get('provided') is False:
        support = _dynamic_training_support(None)
    else:
        _need(type(saved_support) is dict and saved_support.get('provided') is True,
              'DYNAMIC_TRAIN_SUPPORT_RECORD')
        support = _dynamic_training_support(saved_support.get('by_logit'))
        _need(saved_support == support, 'DYNAMIC_TRAIN_SUPPORT_RECORD')
    refs = score['references']; results = {}; failures = []; unsupported = []; qualified_scopes = {}
    numeric_checks = {}
    for tf in TIMEFRAMES:
        model, persistence = refs['model']['per_tf'][tf], refs['persistence']['per_tf'][tf]
        tests = {}
        for metric_name in ('state_coarsened', 'first_turn'):
            for field in ('NLL', 'Brier'):
                cell = model[metric_name]; key = metric_name + '_' + field + '_better_both_finite'
                values = [refs[name]['per_tf'][tf][metric_name][field] for name in _DYNAMIC_REFERENCES]
                value = cell[field]
                tests[key] = None if value is None or any(v is None for v in values) else all(value < v for v in values)
        for metric_name, model_name in (('state_coarsened', 'persistence_state_cohort'), ('first_turn', 'first_turn')):
            cell, baseline = model[model_name], persistence[metric_name]
            _need(cell['known_count'] == baseline['known_count'], 'DYNAMIC_PERSISTENCE_MATCHED_COHORT')
            tests[metric_name + '_Brier_better_persistence'] = (
                None if cell['Brier'] is None or baseline['Brier'] is None else cell['Brier'] < baseline['Brier'])
        event = model['first_turn']
        tests['first_turn_AUC_above_half'] = None if event['AUC'] is None else event['AUC'] > 0.5
        numeric_checks.update({tf + ':' + key: value for key, value in tests.items()})
        qualified_scopes[tf] = {}
        for scope in ('state_coarsened', 'first_turn'):
            checks = {key: value for key, value in tests.items() if key.startswith(scope + '_')}
            numeric = _dynamic_numeric_status(checks)
            fitted = support['per_tf'][tf]['scope_complete'][scope]
            qualified_scopes[tf][scope] = {'numeric_criteria_status': numeric,
                'TRAIN_support_complete': fitted,
                'qualified': fitted and numeric == 'PASS_BOUNDED_PREDICTIVE_CRITERIA'}
        results[tf] = tests
        failures.extend(tf + ':' + key for key, value in tests.items() if value is False)
        unsupported.extend(tf + ':' + key for key, value in tests.items() if value is None)
    support_checks = [entry['timeframe'] + ':' + entry['logit_key'] + ':' + entry['status']
                      for entry in support['unsupported_or_unknown_logits']]
    unsupported.extend(support_checks)
    numeric_status = _dynamic_numeric_status(numeric_checks)
    status = ('FAIL' if failures else
              'UNKNOWN_NOT_QUALIFIED' if unsupported else 'PASS_BOUNDED_PREDICTIVE_CRITERIA')
    return {'schema_version': 'gx1_dynamic_transition_acceptance_result_v1',
        'contract_sha256': dynamic_transition_acceptance_contract()['contract_sha256'],
        'status': status, 'numeric_criteria_status': numeric_status,
        'full_requested_scope_qualified': status == 'PASS_BOUNDED_PREDICTIVE_CRITERIA',
        'TRAIN_support_complete': support['all_requested_TRAIN_components_fitted'],
        'per_tf': results, 'qualified_scopes': qualified_scopes,
        'failed_checks': failures, 'unsupported_checks': unsupported,
        'unsupported_TRAIN_support_checks': support_checks,
        'full4_state_support_complete_by_tf': {tf: support['per_tf'][tf]['scope_complete']['state4'] for tf in TIMEFRAMES},
        'support_metadata_alone_qualifies_full4_learning_or_calibration': False,
        'parent50_acceptance_required_separately': True, 'economic_edge_or_trading_authority': False}


# Direction-path scoring is deliberately separate from the retained old50 scorer.
def _direction_path_score_acc(width, block_count):
    return {'n':0,'nll':0.,'brier':0.,'confusion':np.zeros((width,width+1),np.int64),
        'cal_count':np.zeros((width,10),np.int64),'cal_probability':np.zeros((width,10),np.float64),
        'cal_truth':np.zeros((width,10),np.int64),'block_count':np.zeros(block_count,np.int64),
        'block_nll':np.zeros(block_count,np.float64),'block_brier':np.zeros(block_count,np.float64)}


def _direction_path_score_add(acc, loss, brier, blocks, *, probability=None, label=None):
    _need(loss.ndim==brier.ndim==blocks.ndim==1 and len(loss)==len(brier)==len(blocks)
        and np.isfinite(loss).all() and np.isfinite(brier).all(),'DIRECTION_PATH_SCORE_FINITE')
    acc['n']+=len(loss);acc['nll']+=float(loss.sum());acc['brier']+=float(brier.sum())
    width=len(acc['confusion']);nb=len(acc['block_count'])
    acc['block_count']+=np.bincount(blocks,minlength=nb)
    acc['block_nll']+=np.bincount(blocks,weights=loss,minlength=nb)
    acc['block_brier']+=np.bincount(blocks,weights=brier,minlength=nb)
    if probability is None:return
    pred=_dynamic_argmax(probability)
    np.add.at(acc['confusion'],(label,np.where(pred<0,width,pred)),1)
    for j in range(width):
        # Fixed [0,.1),...,[.9,1] bins, with exact probability one in bin nine.
        bins=np.minimum((probability[:,j]*10).astype(np.int64),9)
        acc['cal_count'][j]+=np.bincount(bins,minlength=10)
        acc['cal_probability'][j]+=np.bincount(bins,weights=probability[:,j],minlength=10)
        acc['cal_truth'][j]+=np.bincount(bins,weights=(label==j).astype(np.int64),minlength=10).astype(np.int64)


def _direction_path_score_finish(acc, class_names, block_names):
    n=acc['n'];cal=[]
    for j,name in enumerate(class_names):
        cells=[]
        for k in range(10):
            count=int(acc['cal_count'][j,k]);cells.append({'lower':k/10,'upper':(k+1)/10,
                'upper_inclusive':k==9,'count':count,
                'mean_probability':float(acc['cal_probability'][j,k]/count) if count else None,
                'observed_fraction':float(acc['cal_truth'][j,k]/count) if count else None})
        cal.append({'class':name,'bins':cells})
    labelled=int(acc['confusion'].sum());correct=int(np.trace(acc['confusion'][:,:len(class_names)]))
    return {'known_count':n,'NLL_sum':acc['nll'],'Brier_sum':acc['brier'],
        'labelled_count':labelled,'correct_count':correct if labelled==n else None,
        'accuracy':correct/n if n and labelled==n else None,
        'NLL':acc['nll']/n if n else None,'Brier':acc['brier']/n if n else None,
        'status':'KNOWN' if n else 'UNKNOWN_NO_SUPPORT','class_order':list(class_names),
        'confusion_true_by_prediction_with_unresolved':acc['confusion'].tolist(),
        'reliability_10_fixed_bins':cal,
        'calendar_months':{str(name):{'known_count':int(acc['block_count'][i]),
            'NLL_sum':float(acc['block_nll'][i]),'Brier_sum':float(acc['block_brier'][i]),
            'NLL':float(acc['block_nll'][i]/acc['block_count'][i]) if acc['block_count'][i] else None,
            'Brier':float(acc['block_brier'][i]/acc['block_count'][i]) if acc['block_count'][i] else None}
            for i,name in enumerate(block_names)}}


def _direction_path_binary_add(acc,z,y,blocks):
    p=np.exp(-np.logaddexp(0.,-z));loss=np.logaddexp(0.,np.where(y,-z,z));brier=(p-y)**2
    _direction_path_score_add(acc,loss,brier,blocks,probability=np.stack((1-p,p),axis=-1),label=y.astype(np.int64))


def _direction_path_persistence_acc(block_count):
    return {'n':0,'wrong':0,'block_count':np.zeros(block_count,np.int64),
        'block_wrong':np.zeros(block_count,np.int64)}


def _direction_path_persistence_add(acc,wrong,blocks):
    acc['n']+=len(wrong);acc['wrong']+=int(wrong.sum());nb=len(acc['block_count'])
    acc['block_count']+=np.bincount(blocks,minlength=nb)
    acc['block_wrong']+=np.bincount(blocks,weights=wrong.astype(np.int64),minlength=nb).astype(np.int64)


def _direction_path_persistence_finish(acc,block_names,*,brier_factor=2):
    def cell(n,wrong):
        return {'known_count':n,'correct_count':n-wrong,'wrong_count':wrong,
            'accuracy':(n-wrong)/n if n else None,'NLL_sum':None if wrong else 0.,
            'NLL':None if wrong or not n else 0.,
            'NLL_status':'INFINITE_DETERMINISTIC_WRONG' if wrong else ('KNOWN_ZERO' if n else 'UNKNOWN_NO_SUPPORT'),
            'Brier_sum':float(brier_factor*wrong),'Brier':brier_factor*wrong/n if n else None}
    return {**cell(acc['n'],acc['wrong']),
        'calendar_months':{str(name):cell(int(acc['block_count'][i]),int(acc['block_wrong'][i]))
            for i,name in enumerate(block_names)},
        'Brier_convention':('binary_probability_error' if brier_factor==1 else 'sum_squared_observed_partition_or_class_mass_error'),
        'deterministic_reference_no_epsilon':True}


def _direction_path_run_summary(prediction,issues,*,truth=None,known=None):
    # Membership uses forecasts and already observed issue clocks only.
    valid=prediction>=0;previous=np.concatenate((np.asarray([-1]),prediction[:-1]))
    linked=np.concatenate((np.asarray([False]),valid[1:]&valid[:-1]&(np.diff(issues)==TICK_NS)))
    starts=valid&~(linked&(prediction==previous));count=int(starts.sum());groups=np.cumsum(starts)-1
    lengths=np.bincount(groups[valid],minlength=count);eligible=int(linked.sum());flips=int((linked&(prediction!=previous)).sum())
    result={'known_unique_argmax_rows':int(valid.sum()),'unresolved_rows':int((~valid).sum()),
        'contiguous_prediction_runs':count,'max_run_rows':int(lengths.max()) if count else None,
        'mean_run_rows':float(lengths.mean()) if count else None,
        'contiguous_adjacent_pairs':eligible,'flicker_count':flips,'flicker_fraction':flips/eligible if eligible else None,
        'breaks':'UNKNOWN_or_tie_or_nonadjacent_M5_issue_clock'}
    if truth is not None:
        selected=valid&known;correct=selected&(prediction==truth)
        run_known=np.bincount(groups[selected],minlength=count);run_correct=np.bincount(groups[correct],minlength=count)
        result['causal_run_correctness']={'runs_with_known_truth':int((run_known>0).sum()),
            'complete_truth_runs':int((run_known==lengths).sum()),
            'all_known_truth_correct_runs':int(((run_known>0)&(run_correct==run_known)).sum()),
            'known_truth_rows':int(selected.sum()),'correct_known_rows':int(correct.sum()),
            'wrong_known_rows':int((selected&~correct).sum()),'unknown_truth_rows':int((valid&~known).sum()),
            'membership':'forecast_value_and_past_issue_clock_only_never_future_truth',
            'unresolved_forecast_rows':int((~valid).sum()),
            'known_truth_unresolved_forecast_rows':int(((~valid)&known).sum()),'total_known_truth_rows':int(known.sum()),
            'overlapping_future_outcomes_not_independent':True,'feature_defined_setups_identified':False}
    return result


def _direction_path_event_capture(scores,known,positive,truth,j,issues):
    events={}
    for i in np.flatnonzero(known&positive):
        event_id=bytes(truth['first_event_id'][i,j]);stamp=int(truth['first_event_time_ns'][i,j])
        _need(event_id and stamp>int(issues[i]),'DIRECTION_PATH_EVENT_ID')
        if event_id not in events:events[event_id]={'event_ns':stamp,'first_issue_ns':int(issues[i]),'alert_issue_ns':None}
        own=events[event_id];_need(own['event_ns']==stamp,'DIRECTION_PATH_EVENT_ID_TIME')
        if scores[i]>0 and own['alert_issue_ns'] is None:own['alert_issue_ns']=int(issues[i])
    leads=[(v['event_ns']-v['alert_issue_ns'])/60_000_000_000 for v in events.values() if v['alert_issue_ns'] is not None]
    return {'unique_eligible_event_count':len(events),'unique_captured_event_count':len(leads),
        'capture_fraction':len(leads)/len(events) if events else None,
        'first_alert_lead_minutes':{'count':len(leads),'mean':float(np.mean(leads)) if leads else None,
            'minimum':min(leads) if leads else None,'maximum':max(leads) if leads else None},
        'false_alert_known_windows':int((known&~positive&(scores>0)).sum()),
        'known_negative_windows':int((known&~positive).sum()),
        'unique_missed_event_count':len(events)-len(leads),
        'false_alert_unit':'overlapping_issue_windows_not_unique_market_events_or_event_precision',
        'event_selection':'first_chronological_eligible_CDF_above_half_not_largest_logit',
        'unique_event_ids_sha256':hashlib.sha256(b'\n'.join(sorted(events))).hexdigest(),
        'overlapping_windows_are_not_independent':True}


def _direction_path_two_leg_counts(truth,pred,start,stop,totals,unique_pairs=None):
    signs=truth['increment_sign'][start:stop];known=truth['increment_known'][start:stop];width=signs.shape[1]
    _need(pred.shape==known.shape==signs.shape,'DIRECTION_PATH_LEG_GRID')
    for row in range(stop-start):
        legs=[];at=0
        while at<width:
            if not known[row,at] or signs[row,at]==0:at+=1;continue
            end=at+1
            while end<width and known[row,end] and signs[row,end]==signs[row,at]:end+=1
            legs.append((at,end,int(signs[row,at])));at=end
        for left,right in zip(legs,legs[1:]):
            a,b,d=left;c,e,other=right
            if b!=c or d==other:continue
            name='UP_THEN_DOWN' if d==1 else 'DOWN_THEN_UP';own=totals[name]
            first=bool(np.all(pred[row,a:b]==d));second=bool(np.all(pred[row,c:e]==other))
            own['true_consecutive_leg_pairs']+=1;own['first_leg_all_increments_correct']+=int(first)
            own['second_leg_all_increments_correct']+=int(second);own['both_legs_all_increments_correct']+=int(first and second)
            own['exact_boundary_direction_correct']+=int(pred[row,b-1]==d and pred[row,b]==other)
            if unique_pairs is not None:
                # A complete pair needs observed brackets outside both legs.
                complete=a>0 and e<width and known[row,a-1] and known[row,e]
                own['boundary_censored_pair_windows']+=int(not complete)
                if complete:
                    issue=int(truth['issue_ns'][start+row])
                    identity=(issue+a*TICK_NS,issue+b*TICK_NS,issue+e*TICK_NS,d,other)
                    unique_pairs[name].setdefault(identity,(issue,first,second,bool(pred[row,b-1]==d and pred[row,b]==other)))



def _direction_path_score_support(stats):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import DYNAMIC_PRIOR_FITTED_STATUS
    status=stats['prior_fit_status'];unfitted={k:int((np.asarray(v)!=DYNAMIC_PRIOR_FITTED_STATUS).sum()) for k,v in status.items()}
    return {'by_logit':status,'unfitted_reference_only_cell_counts':unfitted,
        'all_requested_TRAIN_components_fitted':not any(unfitted.values()),
        'uniform_N0_reference_is_not_fitted_learned_or_calibration_qualified':True}


def direction_path_quality_contract():
    # Declared before trained/later scores; no selector or trading policy.
    from gx1.contracts.market_state_native_m5_targets_v1 import DIRECTION_PATH_STATE_HORIZONS
    return _seal({'schema_version':'gx1_direction_full_day_current_phase_quality_v1',
        'primary_timeframe':'M5','primary_query_minutes':[h for h in DIRECTION_PATH_STATE_HORIZONS if h>=30],
        'pointwise_components':['FSM_mode_direction','raw_increment_3class','first_turn_CDF'],
        'finite_references':list(_DYNAMIC_REFERENCES),
        'finite_comparison':'each_primary_component_all_declared_queries_pooled_NLL_and_Brier_strictly_better_on_identical_support',
        'pooling':'sum_proper_numerators_and_known_counts_over_all_M5_queries30_to1440_no_task_or_query_weights',
        'per_query_comparisons':'complete_diagnostics_not_a_requirement_that_every_lead_wins_or_a_lead_selector',
        'persistence_comparison':'direction_and_raw_matched_Brier_strictly_better_no_turn_CDF_Brier_strictly_better',
        'support':'both_direction_classes_both_raw_sides_both_turn_classes_and_unique_eligible_turns_required',
        'aggregate_full_M_alone_is_acceptance':False,'new_threshold_weight_or_winner_selection':False,
        'full_path_multiday_recurring_setup_stability_and_trading_qualification':False})


def direction_path_quality_comparison(score):
    contract=direction_path_quality_contract();refs=score['references'];pointwise={}
    def comparison(a,b,field):
        # The compact shadow retains exact proper sums/counts, not duplicate means.
        left=a.get(field+'_sum');right=b.get(field+'_sum');n=a['known_count']
        return None if left is None or right is None or n!=b['known_count'] or not n else left/n<right/n
    def classes(cell,indices):
        counts=np.asarray(cell['confusion_true_by_prediction_with_unresolved']).sum(axis=1)
        return bool(all(counts[i]>0 for i in indices))
    pools={name:{component:[] for component in ('direction','raw','turn','matched_direction','matched_raw')} for name in refs}
    persistence={'direction':[],'raw':[],'turn':[]}
    for h in contract['primary_query_minutes']:
        key=str(h);panel=refs['model']['per_tf']['M5']['queries'][key]
        raw=refs['model']['raw_increment_queries'][key];turn=panel['first_turn_CDF'];mode=panel['mode_direction'];checks={}
        checks['direction_both_classes']=classes(mode,(0,1)) or None
        checks['raw_both_sides']=classes(raw,(0,2)) or None
        checks['turn_both_classes_and_events']=(classes(turn,(0,1)) and panel['event_capture']['unique_eligible_event_count']>0) or None
        for name in refs:
            other=refs[name]['per_tf']['M5']['queries'][key];other_raw=refs[name]['raw_increment_queries'][key]
            for component,cell in (('direction',other['mode_direction']),('raw',other_raw),('turn',other['first_turn_CDF']),
                    ('matched_direction',other['matched_direction_persistence']['forecast']),('matched_raw',other_raw['matched_persistence']['forecast'])):
                pools[name][component].append(cell)
            if name!='model':
                for component,a,b in (('direction',mode,other['mode_direction']),('raw',raw,other_raw),('turn',turn,other['first_turn_CDF'])):
                    for metric in ('NLL','Brier'):checks[component+'/'+name+'/'+metric]=comparison(a,b,metric)
        for component,matched in (('direction',panel['matched_direction_persistence']),('raw',raw['matched_persistence'])):
            persistence[component].append(matched['persistence']);checks[component+'/persistence/Brier']=comparison(matched['forecast'],matched['persistence'],'Brier')
        persistence['turn'].append(panel['no_turn_reference']);checks['turn/no_turn/Brier']=comparison(turn,panel['no_turn_reference'],'Brier')
        pointwise[key]=checks
    def pool(cells):
        n=sum(x['known_count'] for x in cells)
        out={'known_count':n,'NLL_sum':sum(x['NLL_sum'] for x in cells) if all(x.get('NLL_sum') is not None for x in cells) else None,
            'Brier_sum':sum(x['Brier_sum'] for x in cells)}
        out.update(NLL=out['NLL_sum']/n if n and out['NLL_sum'] is not None else None,Brier=out['Brier_sum']/n if n else None)
        out['NLL_status']='FINITE' if n and out['NLL_sum'] is not None else 'INFINITE_DETERMINISTIC_WRONG' if any(x.get('NLL_status')=='INFINITE_DETERMINISTIC_WRONG' for x in cells) else 'UNKNOWN_NO_SUPPORT_OR_UNREPORTED_SUM'
        if cells and 'confusion_true_by_prediction_with_unresolved' in cells[0]:
            out['confusion_true_by_prediction_with_unresolved']=np.sum([x['confusion_true_by_prediction_with_unresolved'] for x in cells],axis=0).tolist()
        return out
    pooled={name:{key:pool(cells) for key,cells in components.items()} for name,components in pools.items()}
    persistent={key:pool(cells) for key,cells in persistence.items()};checks={};model=pooled['model']
    for component,indices in (('direction',(0,1)),('raw',(0,2)),('turn',(0,1)),('matched_direction',(0,1)),('matched_raw',(0,2))):
        checks[component+'/both_classes']=classes(model[component],indices) or None
    for component in ('direction','raw','turn'):
        for name in _DYNAMIC_REFERENCES:
            for metric in ('NLL','Brier'):checks[component+'/'+name+'/'+metric]=comparison(model[component],pooled[name][component],metric)
        forecast=model['matched_'+component] if component!='turn' else model['turn']
        checks[component+'/persistence/Brier']=comparison(forecast,persistent[component],'Brier')
    checks['unique_eligible_turns']=any(refs['model']['per_tf']['M5']['queries'][str(h)]['event_capture']['unique_eligible_event_count']>0 for h in contract['primary_query_minutes']) or None
    status='FAIL_PRIMARY_COMPARISON' if any(v is False for v in checks.values()) else 'UNKNOWN_INSUFFICIENT_SUPPORT' if any(v is None for v in checks.values()) else 'PASS_CURRENT_PHASE_PRIMARY_COMPARISONS'
    return {'contract':contract,'status':status,'primary_checks':checks,'primary_pooled_references':pooled,
        'primary_matched_persistence':persistent,'complete_per_query_comparisons':pointwise,
        'current_phase_comparisons_satisfied':all(v is True for v in checks.values()),
        'full_requested_scope_qualified':False,'stable_recurring_setups_proven':False,
        'generalization_or_trading_edge_proven':False,
        'scope_limits':['frozen_TRAIN_UNFITTED_cells_remain_reference_only','full_5minute_grid_to1440_not_intrabar_multiday_or_joint_path_law',
            'overlapping_issues_and_runs_not_independent','later_June_is_reused_development'],
        'threshold_or_checkpoint_selection':False}


def _direction_path_quality_cell(cell):
    return {key:cell[key] for key in ('known_count','NLL_sum','Brier_sum',
        'confusion_true_by_prediction_with_unresolved','NLL_status') if key in cell}


def _direction_path_quality_M5_shadow(queries):
    return {h:{'mode_direction':_direction_path_quality_cell(panel['mode_direction']),
        'first_turn_CDF':_direction_path_quality_cell(panel['first_turn_CDF']),
        'event_capture':{'unique_eligible_event_count':panel['event_capture']['unique_eligible_event_count']},
        'matched_direction_persistence':{key:_direction_path_quality_cell(panel['matched_direction_persistence'][key])
            for key in ('forecast','persistence')},'no_turn_reference':_direction_path_quality_cell(panel['no_turn_reference'])}
        for h,panel in queries.items() if int(h)>=30}


def _direction_path_quality_raw_shadow(queries):
    return {h:{**_direction_path_quality_cell(panel),
        'matched_persistence':{key:_direction_path_quality_cell(panel['matched_persistence'][key])
            for key in ('forecast','persistence')}} for h,panel in queries.items() if int(h)>=30}


def direction_path_score_sums(*,model_output,direction_truth,task_contract,fit_statistics,
        fold_upper_ns,reference_outputs=None,chunk_rows=96,panel_writer=None):
    """Bounded F64 decoding, full-cohort exact ranking and unique-event summaries.

    Only one TF/query's one-dimensional ranking/run vectors span the cohort.
    No N*TF*query F64 forecast/probability tensor is materialized. Old50/35 scores
    remain with their existing caller. With panel_writer, only one complete TF
    packet is assembled at a time; the caller owns immutable plain-JSON IO.
    The default remains a pure full report. Neither mode chooses a winner.
    """
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner
    task=objective.require_direction_path_task(task_contract)
    stats=objective.require_direction_path_statistics(fit_statistics,direction_path_task_contract=task,
        base_joint_fit_statistics={'contract_sha256':task['base_joint_fit_statistics_sha256'],
            'global_TRAIN_M':fit_statistics['base_global_TRAIN_M']})
    keys=objective.DIRECTION_PATH_LOGIT_KEYS;shapes=objective._DIRECTION_PATH_SHAPES
    _need(type(chunk_rows) is int and 0<chunk_rows<=4096,'DIRECTION_PATH_SCORE_CHUNK')
    _need(panel_writer is None or callable(panel_writer),'DIRECTION_PATH_PANEL_WRITER')
    quality_refs={};panel_paths=set();written_TF_packets=written_raw_packets=0
    def write_panel(reference,kind,key,panel):
        binding=panel_writer(reference,kind,key,panel)
        _need(type(binding) is dict and set(binding)=={'path','sha256'}
            and type(binding['path']) is str and binding['path'].startswith('/')
            and type(binding['sha256']) is str and len(binding['sha256'])==64
            and all(c in '0123456789abcdef' for c in binding['sha256'])
            and binding['path'] not in panel_paths,'DIRECTION_PATH_PANEL_REFERENCE')
        panel_paths.add(binding['path']);return dict(binding)
    issues=direction_truth['issue_ns'];n=len(issues)
    _need(n>0 and type(fold_upper_ns) is int and np.all(np.diff(issues)>0),'DIRECTION_PATH_SCORE_AXIS')
    if reference_outputs is None:
        f32={k:np.broadcast_to(np.asarray(stats['factory_logits_float32'][k],np.float32),(n,*shape)) for k,shape in zip(keys,shapes)}
        f64={}
        for k,shape in zip(keys,shapes):
            p=np.asarray(stats['prior_probability_float64'][k]);f64[k]=np.broadcast_to(np.log(p)-np.log1p(-p),(n,*shape))
        reference_outputs={'own_INITIAL_F32':f32,'frozen_TRAIN_F64':f64}
    _need(type(reference_outputs) is dict and set(reference_outputs)==set(_DYNAMIC_REFERENCES),'DIRECTION_PATH_REFERENCES')
    outputs={'model':model_output,**reference_outputs}
    for name,output in outputs.items():
        _need(type(output) is dict and set(output)==set(keys),'DIRECTION_PATH_OUTPUT_KEYS')
        for k,shape in zip(keys,shapes):
            a=output[k];_need(isinstance(a,np.ndarray) and a.shape==(n,*shape)
                and a.dtype in (np.dtype('float32'),np.dtype('float64')),'DIRECTION_PATH_OUTPUT_STORAGE')
    # Validate each compact chunk and all finite primitives before metrics.
    for start in range(0,n,chunk_rows):
        stop=min(start+chunk_rows,n);batch={k:direction_truth[k][start:stop] for k in objective._DIRECTION_PATH_ARRAYS}
        objective._direction_path_truth(batch,rows=stop-start,fold_upper_ns=fold_upper_ns)
        for name,output in outputs.items():
            for k in keys:
                _need(np.isfinite(output[k][start:stop]).all(),'DIRECTION_PATH_FINITE_PRIMITIVES')
                if name!='model':
                    unsupported=np.asarray(stats['prior_fit_status'][k])==objective.DYNAMIC_PRIOR_UNFITTED_STATUS
                    _need(not np.any(output[k][start:stop][:,unsupported]!=0),'DIRECTION_PATH_UNFITTED_UNIFORM_REFERENCE')
    # Same-call streamed reuse only after every reference has passed validation.
    alias_initial=panel_writer is not None and all(model_output[k] is reference_outputs['own_INITIAL_F32'][k] for k in keys)
    block_names,block=np.unique(issues.astype('datetime64[ns]').astype('datetime64[M]').astype(str),return_inverse=True)
    nb=len(block_names);state_h=objective.DIRECTION_PATH_STATE_HORIZONS;hazard_h=np.asarray(objective.DIRECTION_PATH_HAZARD_HORIZONS)
    increment_h=objective.DIRECTION_PATH_INCREMENT_HORIZONS;hazard_width=len(hazard_h);increment_width=len(increment_h)
    results={};neg=lambda z:-np.logaddexp(0.,z);pos=lambda z:-np.logaddexp(0.,-z)
    for name,output in outputs.items():
        if alias_initial and name=='own_INITIAL_F32':continue
        aliases=('model','own_INITIAL_F32') if alias_initial and name=='model' else (name,)
        if panel_writer is not None:
            for reference in aliases:quality_refs[reference]={'per_tf':{},'raw_increment_queries':{}}
        per_tf_by_reference={reference:{} for reference in aliases};per_tf=per_tf_by_reference[name]
        hazard_total=0.;state_total=0.;increment_total=0.;state_count=0;hazard_count=0;increment_count=0
        for j,tf in enumerate(TIMEFRAMES):
            queries={};hazard_acc=_direction_path_score_acc(2,nb)
            # No whole-cohort TF/query F64 surface: only one ranking column below.
            hazard_bin_count=np.zeros(hazard_width,np.int64);hazard_bin_nll=np.zeros(hazard_width);hazard_bin_brier=np.zeros(hazard_width)
            hazard_block_count=np.zeros((nb,hazard_width),np.int64);hazard_block_nll=np.zeros((nb,hazard_width));hazard_block_brier=np.zeros((nb,hazard_width))
            for start in range(0,n,chunk_rows):
                stop=min(start+chunk_rows,n);z=output[keys[3]][start:stop,j].astype(np.float64)
                hazard=objective._direction_path_hazard_truth(direction_truth,slice(start,stop));risk=hazard['hazard_risk'][:,j];event=hazard['hazard_event'][:,j]
                blocks=np.broadcast_to(block[start:stop,None],risk.shape)[risk]
                _direction_path_binary_add(hazard_acc,z[risk],event[risk],blocks)
                hazard_bin_count+=risk.sum(axis=0,dtype=np.int64)
                loss_grid=np.where(risk,np.logaddexp(0.,np.where(event,-z,z)),0.);brier_grid=np.where(risk,(np.exp(pos(z))-event)**2,0.)
                hazard_bin_nll+=loss_grid.sum(axis=0);hazard_bin_brier+=brier_grid.sum(axis=0)
                for month in np.unique(block[start:stop]):
                    selected=block[start:stop]==month;hazard_block_count[month]+=risk[selected].sum(axis=0,dtype=np.int64)
                    hazard_block_nll[month]+=loss_grid[selected].sum(axis=0);hazard_block_brier[month]+=brier_grid[selected].sum(axis=0)
            hazard_total+=hazard_acc['nll'];hazard_count+=hazard_acc['n']
            # Advance log-space hazard prefixes once; never rescan all earlier bins per query.
            prefix_log_survival=np.zeros(n,np.float64);prefix_log_event_CDF=np.full(n,-np.inf,np.float64)
            for q,h in enumerate(state_h):
                hazard_start=int(np.searchsorted(hazard_h,state_h[q-1],side='right')) if q else 0
                hazard_stop=int(np.searchsorted(hazard_h,h,side='right'))
                coarsened=_direction_path_score_acc(4,nb);full4=_direction_path_score_acc(4,nb);phase3=_direction_path_score_acc(3,nb);event_acc=_direction_path_score_acc(2,nb)
                mode_scores=[];mode_labels=[];pred=np.full(n,-1,np.int8)
                phase_truth_all=np.zeros(n,np.int8);phase_known_all=np.zeros(n,bool)
                mode_pred=np.full(n,-1,np.int8);mode_truth=np.zeros(n,bool);mode_known=np.zeros(n,bool)
                direction_acc=_direction_path_score_acc(2,nb);matched_direction=_direction_path_score_acc(2,nb)
                persist_direction=_direction_path_persistence_acc(nb);always_up=_direction_path_persistence_acc(nb)
                coherence={'known_count':0,'delta_sum':0.,'minimum':None,'maximum':None,'opposite_exceeds_CDF_count':0,
                    'excess_sum':0.,'maximum_excess':0.,'endpoint_opposite_without_observed_turn_count':0,'turn_with_endpoint_return_mode_count':0}
                event_known=np.zeros(n,bool);event_positive=np.zeros(n,bool);event_scores=np.empty(n,np.float64)
                transition=np.zeros((4,4),np.int64);continuation_count=0;reversal_count=0;mode_correct=0;mode_unresolved=0
                persistence_n=0;persistence_wrong=0;persistence_brier=0.
                matched_state=_direction_path_score_acc(4,nb);matched_full4=_direction_path_score_acc(4,nb);matched_phase=_direction_path_score_acc(3,nb)
                persist_state=_direction_path_persistence_acc(nb);persist_full4=_direction_path_persistence_acc(nb);persist_phase=_direction_path_persistence_acc(nb)
                for start in range(0,n,chunk_rows):
                    stop=min(start+chunk_rows,n);a,b,c=(output[k][start:stop,j,q].astype(np.float64) for k in keys[:3])
                    logs=np.stack((neg(a)+neg(b),neg(a)+pos(b),pos(a)+neg(c),pos(a)+pos(c)),axis=-1);prob=np.exp(logs)
                    ak,active,dk,up=(direction_truth[k][start:stop,j,q] for k in ('state_activity_known','state_activity','state_direction_known','state_up'))
                    both=ak&dk;only_a=ak&~dk;only_d=dk&~ak;known=ak|dk;label=active.astype(np.int64)*2+up.astype(np.int64)
                    loss=np.zeros(stop-start);brier=np.zeros(stop-start);idx=np.flatnonzero(both)
                    loss[both]=-logs[idx,label[both]];brier[both]=((prob[both]-np.eye(4)[label[both]])**2).sum(axis=-1)
                    mode=np.logaddexp(logs[:,1],logs[:,3])-np.logaddexp(logs[:,0],logs[:,2])
                    for mask,z,y in ((only_a,a,active),(only_d,mode,up)):
                        loss[mask]=np.logaddexp(0.,np.where(y[mask],-z[mask],z[mask]));brier[mask]=2*(np.exp(pos(z[mask]))-y[mask])**2
                    _direction_path_score_add(coarsened,loss[known],brier[known],block[start:stop][known])
                    _direction_path_score_add(full4,loss[both],brier[both],block[start:stop][both],probability=prob[both],label=label[both])
                    phase=np.stack((prob[:,2],prob[:,:2].sum(axis=-1),prob[:,3]),axis=-1);phase_known=ak&(~active|dk)
                    phase_label=np.where(~active,1,np.where(up,2,0));ii=np.flatnonzero(phase_known)
                    phase_logs=np.stack((logs[:,2],neg(a),logs[:,3]),axis=-1)
                    _direction_path_score_add(phase3,-phase_logs[ii,phase_label[phase_known]],
                        ((phase[phase_known]-np.eye(3)[phase_label[phase_known]])**2).sum(axis=-1),block[start:stop][phase_known],
                        probability=phase[phase_known],label=phase_label[phase_known])
                    pred[start:stop]=_dynamic_argmax(phase);mode_scores.append(mode[dk]);mode_labels.append(up[dk])
                    phase_truth_all[start:stop]=phase_label;phase_known_all[start:stop]=phase_known
                    mode_pred[start:stop]=np.where(mode==0,-1,(mode>0).astype(np.int8));mode_truth[start:stop]=up;mode_known[start:stop]=dk
                    _direction_path_binary_add(direction_acc,mode[dk],up[dk],block[start:stop][dk])
                    _direction_path_persistence_add(always_up,~up[dk],block[start:stop][dk])
                    endpoint=issues[start:stop]+h*60_000_000_000
                    seen=direction_truth['first_event_observed'][start:stop,j];hit=seen&(direction_truth['first_event_time_ns'][start:stop,j]<=endpoint)
                    ek=direction_truth['issue_direction_known'][start:stop,j]&(hit|(direction_truth['risk_known_through_ns'][start:stop,j]>=endpoint))&(endpoint<fold_upper_ns)
                    event_known[start:stop]=ek;event_positive[start:stop]=hit
                    hz=output[keys[3]][start:stop,j,hazard_start:hazard_stop].astype(np.float64)
                    logS=np.cumsum(neg(hz),axis=-1)
                    before=np.concatenate((np.zeros((len(hz),1)),logS[:,:-1]),axis=-1)+prefix_log_survival[start:stop,None]
                    prefix_log_event_CDF[start:stop]=np.logaddexp(prefix_log_event_CDF[start:stop],np.logaddexp.reduce(pos(hz)+before,axis=-1))
                    prefix_log_survival[start:stop]+=logS[:,-1]
                    event_score=prefix_log_event_CDF[start:stop]-prefix_log_survival[start:stop]
                    event_scores[start:stop]=event_score
                    _direction_path_binary_add(event_acc,event_score[ek],hit[ek],block[start:stop][ek])
                    ca,cu,cak,cdk=(direction_truth[k][start:stop,j] for k in ('current_activity','current_up','current_activity_known','current_direction_known'))
                    matched=dk&cdk
                    _direction_path_binary_add(matched_direction,mode[matched],up[matched],block[start:stop][matched])
                    _direction_path_persistence_add(persist_direction,(cu!=up)[matched],block[start:stop][matched])
                    continuous=dk&cdk&direction_truth['issue_direction_known'][start:stop,j]&(direction_truth['risk_known_through_ns'][start:stop,j]>=endpoint)&(endpoint<fold_upper_ns)
                    opposite=np.where(cu,1-np.exp(pos(mode)),np.exp(pos(mode)));cdf=np.exp(pos(event_score))
                    delta=(cdf-opposite)[continuous];excess=np.maximum(-delta,0.)
                    coherence['known_count']+=len(delta);coherence['delta_sum']+=float(delta.sum())
                    if len(delta):
                        coherence['minimum']=float(delta.min()) if coherence['minimum'] is None else min(coherence['minimum'],float(delta.min()))
                        coherence['maximum']=float(delta.max()) if coherence['maximum'] is None else max(coherence['maximum'],float(delta.max()))
                        coherence['maximum_excess']=max(coherence['maximum_excess'],float(excess.max()))
                    coherence['opposite_exceeds_CDF_count']+=int((delta<0).sum());coherence['excess_sum']+=float(excess.sum())
                    coherence['endpoint_opposite_without_observed_turn_count']+=int((continuous&(cu!=up)&~hit).sum())
                    coherence['turn_with_endpoint_return_mode_count']+=int((continuous&(cu==up)&hit).sum())
                    eligible=known&cak&cdk;compatible=(~ak|(ca==active))&(~dk|(cu==up));wrong=eligible&~compatible
                    persistence_n+=int(eligible.sum());persistence_wrong+=int(wrong.sum());persistence_brier+=float(2*wrong.sum())
                    # The same masks apply to model, own INITIAL and frozen TRAIN.
                    _direction_path_score_add(matched_state,loss[eligible],brier[eligible],block[start:stop][eligible])
                    _direction_path_persistence_add(persist_state,wrong[eligible],block[start:stop][eligible])
                    transition_known=both&cak&cdk;now=2*ca.astype(np.int64)+cu.astype(np.int64)
                    _direction_path_score_add(matched_full4,loss[transition_known],brier[transition_known],block[start:stop][transition_known],
                        probability=prob[transition_known],label=label[transition_known])
                    _direction_path_persistence_add(persist_full4,(now!=label)[transition_known],block[start:stop][transition_known])
                    phase_eligible=phase_known&cak&(~ca|cdk);phase_now=np.where(~ca,1,np.where(cu,2,0));jj=np.flatnonzero(phase_eligible)
                    _direction_path_score_add(matched_phase,-phase_logs[jj,phase_label[phase_eligible]],
                        ((phase[phase_eligible]-np.eye(3)[phase_label[phase_eligible]])**2).sum(axis=-1),block[start:stop][phase_eligible],
                        probability=phase[phase_eligible],label=phase_label[phase_eligible])
                    _direction_path_persistence_add(persist_phase,(phase_now!=phase_label)[phase_eligible],block[start:stop][phase_eligible])
                    np.add.at(transition,(now[transition_known],label[transition_known]),1)
                    direction_known=dk&cdk;continuation_count+=int((direction_known&(cu==up)).sum());reversal_count+=int((direction_known&(cu!=up)).sum())
                    mode_correct+=int((direction_known&(mode!=0)&((mode>0)==up)).sum());mode_unresolved+=int((direction_known&(mode==0)).sum())
                state_total+=coarsened['nll'];state_count+=coarsened['n']
                event_auc=metrics.exact_auc(event_scores[event_known],event_positive[event_known])
                panel={'state_coarsened':_direction_path_score_finish(coarsened,_DYNAMIC_FOUR,block_names),
                    'state4':_direction_path_score_finish(full4,_DYNAMIC_FOUR,block_names),
                    'phase3':_direction_path_score_finish(phase3,_DYNAMIC_THREE,block_names),
                    'first_turn_CDF':_direction_path_score_finish(event_acc,('NO_TURN','TURN'),block_names),
                    'mode_AUC':metrics.exact_auc(np.concatenate(mode_scores),np.concatenate(mode_labels)),
                    'prediction_runs':_direction_path_run_summary(pred,issues,truth=phase_truth_all,known=phase_known_all),
                    'mode_direction':_direction_path_score_finish(direction_acc,('DOWN','UP'),block_names),
                    'mode_prediction_runs':_direction_path_run_summary(mode_pred,issues,truth=mode_truth,known=mode_known),
                    'matched_direction_persistence':{'forecast':_direction_path_score_finish(matched_direction,('DOWN','UP'),block_names),
                        'persistence':_direction_path_persistence_finish(persist_direction,block_names,brier_factor=1),
                        'cohort':'future_direction_known_AND_current_direction_known'},
                    'always_UP_direction_reference':{**_direction_path_persistence_finish(always_up,block_names,brier_factor=1),
                        'preselected':True,'cohort':'all_future_direction_known','trade_or_buy_and_hold_economics':False},
                    'endpoint_opposite_vs_first_turn_CDF':{**coherence,
                        'CDF_minus_opposite_probability_mean':coherence['delta_sum']/coherence['known_count'] if coherence['known_count'] else None,
                        'cohort':'known_initial_and_endpoint_direction_with_continuous_observation_through_endpoint',
                        'no_tolerance_threshold_or_trading_rule':True,'composite_marginals_not_joint_path_law':True},
                    'current_to_future_state':{'class_order':list(_DYNAMIC_FOUR),'true_current_by_future_counts':transition.tolist(),
                        'known_mode_continuation_count':continuation_count,'known_mode_reversal_count':reversal_count,
                        'mode_prediction_correct_count':mode_correct,'mode_prediction_unresolved_count':mode_unresolved},
                    'event_capture':_direction_path_event_capture(event_scores,event_known,event_positive,direction_truth,j,issues),
                    'matched_persistence':{
                        'state_coarsened':{'forecast':_direction_path_score_finish(matched_state,_DYNAMIC_FOUR,block_names),
                            'persistence':_direction_path_persistence_finish(persist_state,block_names),
                            'cohort':'future_state_union_known_AND_current_activity_and_direction_known'},
                        'state4':{'forecast':_direction_path_score_finish(matched_full4,_DYNAMIC_FOUR,block_names),
                            'persistence':_direction_path_persistence_finish(persist_full4,block_names),
                            'cohort':'future_activity_and_direction_known_AND_current_activity_and_direction_known'},
                        'phase3':{'forecast':_direction_path_score_finish(matched_phase,_DYNAMIC_THREE,block_names),
                            'persistence':_direction_path_persistence_finish(persist_phase,block_names),
                            'cohort':'future_phase_known_AND_current_activity_known_AND_(current_quiet_OR_current_direction_known)'}},
                    'persistence_state_matched':{'known_count':persistence_n,'wrong_count':persistence_wrong,'Brier_sum':persistence_brier,
                        'NLL':None if not persistence_n or persistence_wrong else 0.,
                        'NLL_status':'INFINITE_DETERMINISTIC_WRONG' if persistence_wrong else ('KNOWN_ZERO' if persistence_n else 'UNKNOWN_NO_SUPPORT')},
                    'no_turn_reference':{'known_count':event_acc['n'],'positive_count':int((event_known&event_positive).sum()),
                        'Brier_sum':int((event_known&event_positive).sum()),
                        'Brier':int((event_known&event_positive).sum())/event_acc['n'] if event_acc['n'] else None,
                        'accuracy':int((event_known&~event_positive).sum())/event_acc['n'] if event_acc['n'] else None,'NLL_status':'INFINITE_DETERMINISTIC_WRONG' if np.any(event_known&event_positive) else ('KNOWN_ZERO' if event_acc['n'] else 'UNKNOWN_NO_SUPPORT')}}
                panel['first_turn_CDF']['AUC']=event_auc;queries[str(h)]=panel
            native_index=target_owner.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES[j]
            tf_packet={'queries':queries,'first_turn_hazard':{**_direction_path_score_finish(hazard_acc,('NO_EVENT_IN_BIN','EVENT_IN_BIN'),block_names),
                    'by_lead_minutes':{str(int(lead)):{'risk_count':int(hazard_bin_count[i]),'NLL_sum':float(hazard_bin_nll[i]),
                        'Brier_sum':float(hazard_bin_brier[i]),
                        'calendar_months':{str(month):{'risk_count':int(hazard_block_count[b,i]),'NLL_sum':float(hazard_block_nll[b,i]),
                            'Brier_sum':float(hazard_block_brier[b,i])} for b,month in enumerate(block_names)}} for i,lead in enumerate(hazard_h)}},
                'native20_diagnostic_query_minutes':state_h[native_index],
                'native20_diagnostic_view':queries[str(state_h[native_index])],
                'native20_adds_training_observations':False}
            if panel_writer is None:
                per_tf[tf]=tf_packet
            else:
                del tf_packet['native20_diagnostic_view']
                tf_packet['native20_diagnostic_query_index']=native_index
                tf_packet['native20_diagnostic_query_ref']=['queries',str(state_h[native_index])]
                for reference in aliases:
                    if tf=='M5':quality_refs[reference]['per_tf']['M5']={'queries':_direction_path_quality_M5_shadow(queries)}
                    per_tf_by_reference[reference][tf]=write_panel(reference,'per_tf',tf,tf_packet);written_TF_packets+=1
            del tf_packet,queries,panel
        raw_queries={};twolegs={k:{'true_consecutive_leg_pairs':0,'first_leg_all_increments_correct':0,'second_leg_all_increments_correct':0,
            'both_legs_all_increments_correct':0,'exact_boundary_direction_correct':0,'boundary_censored_pair_windows':0} for k in ('UP_THEN_DOWN','DOWN_THEN_UP')}
        unique_pairs={k:{} for k in twolegs}
        persistence_correct=0;persistence_known=0
        for q,h in enumerate(increment_h):
            acc=_direction_path_score_acc(3,nb);pred_all=np.full(n,-1,np.int8)
            matched_raw=_direction_path_score_acc(3,nb);persist_raw=_direction_path_persistence_acc(nb)
            for start in range(0,n,chunk_rows):
                stop=min(start+chunk_rows,n);c,u=(output[k][start:stop,q].astype(np.float64) for k in keys[4:])
                logs=np.stack((pos(c)+neg(u),neg(c),pos(c)+pos(u)),axis=-1);prob=np.exp(logs)
                known=direction_truth['increment_known'][start:stop,q];label=direction_truth['increment_sign'][start:stop,q].astype(np.int64)+1;ii=np.flatnonzero(known)
                _direction_path_score_add(acc,-logs[ii,label[known]],((prob[known]-np.eye(3)[label[known]])**2).sum(axis=-1),
                    block[start:stop][known],probability=prob[known],label=label[known]);pred_all[start:stop]=_dynamic_argmax(logs)
                pk=known&direction_truth['current_increment_known'][start:stop];persistence_known+=int(pk.sum())
                raw_wrong=direction_truth['current_increment_sign'][start:stop]!=direction_truth['increment_sign'][start:stop,q]
                persistence_correct+=int((pk&~raw_wrong).sum());jj=np.flatnonzero(pk)
                _direction_path_score_add(matched_raw,-logs[jj,label[pk]],((prob[pk]-np.eye(3)[label[pk]])**2).sum(axis=-1),
                    block[start:stop][pk],probability=prob[pk],label=label[pk])
                _direction_path_persistence_add(persist_raw,raw_wrong[pk],block[start:stop][pk])
            increment_total+=acc['nll'];increment_count+=acc['n'];raw_queries[str(h)]=_direction_path_score_finish(acc,('DOWN','NEUTRAL','UP'),block_names)
            raw_queries[str(h)]['prediction_runs']=_direction_path_run_summary(pred_all,issues,
                truth=direction_truth['increment_sign'][:,q]+1,known=direction_truth['increment_known'][:,q])
            raw_queries[str(h)]['matched_persistence']={
                'forecast':_direction_path_score_finish(matched_raw,('DOWN','NEUTRAL','UP'),block_names),
                'persistence':_direction_path_persistence_finish(persist_raw,block_names),
                'cohort':'future_increment_known_AND_current_increment_known'}
        for start in range(0,n,chunk_rows):
            stop=min(start+chunk_rows,n);c,u=(output[k][start:stop].astype(np.float64) for k in keys[4:])
            logs=np.stack((pos(c)+neg(u),neg(c),pos(c)+pos(u)),axis=-1)
            pred=_dynamic_argmax(logs.reshape(-1,3)).reshape(stop-start,increment_width);pred=np.where(pred<0,9,pred-1)
            _direction_path_two_leg_counts(direction_truth,pred,start,stop,twolegs,unique_pairs)
        reference_packet={'per_tf':per_tf,'raw_increment_queries':raw_queries,'rolling_two_leg_correctness':twolegs,
            'complete_unique_two_leg_correctness':{k:{'unique_complete_pair_count':len(v),
                'first_leg_all_increments_correct':sum(int(x[1]) for x in v.values()),
                'second_leg_all_increments_correct':sum(int(x[2]) for x in v.values()),
                'both_legs_all_increments_correct':sum(int(x[1] and x[2]) for x in v.values()),
                'exact_boundary_direction_correct':sum(int(x[3]) for x in v.values()),
                'identity':'absolute_M5_start_turn_end_times_and_directions_with_observed_outer_brackets',
                'forecast_selection':'earliest_eligible_issue_not_highest_score',
                'limits':'raw_sign_legs_not_thresholded_FSM_events_or_feature_setups_censored_brackets_excluded'} for k,v in unique_pairs.items()},
            'last_increment_persistence':{'known_count':persistence_known,'correct_count':persistence_correct,
                'accuracy':persistence_correct/persistence_known if persistence_known else None},
            'new_objective':{'numerator':state_total+hazard_total+increment_total,'state_sum':state_total,'hazard_sum':hazard_total,
                'increment_sum':increment_total,'state_observations':state_count,'hazard_risk_observations':hazard_count,'increment_observations':increment_count,
                'observed_denominator':state_count+hazard_count+increment_count,'old50_not_included':True}}
        if panel_writer is None:
            results[name]=reference_packet
        else:
            raw_packet={key:value for key,value in reference_packet.items() if key not in ('per_tf','new_objective')}
            for reference in aliases:
                quality_refs[reference]['raw_increment_queries']=_direction_path_quality_raw_shadow(raw_queries)
                raw_ref=write_panel(reference,'raw','M5',raw_packet);written_raw_packets+=1
                results[reference]={'per_tf_panel_refs':per_tf_by_reference[reference],'raw_panel_ref':raw_ref,'new_objective':dict(reference_packet['new_objective'])}
            del raw_packet
        del reference_packet,raw_queries,unique_pairs
    if alias_initial:
        results={name:results[name] for name in outputs};quality_refs={name:quality_refs[name] for name in outputs}
    result={'schema_version':objective.DIRECTION_PATH_SCHEMA.removesuffix('_v1')+'_score_sums_v1',
        'model_function':objective.DIRECTION_PATH_MODEL_FUNCTION,'task_contract_sha256':task['contract_sha256'],
        'fit_statistics_sha256':stats['contract_sha256'],'rows':n,'issue_ns_sha256':metrics.digest(issues),
        'references':results,'TRAIN_support':_direction_path_score_support(stats),'chunk_rows':chunk_rows,
        'calendar_blocks':'all_issue_UTC_calendar_months_no_selection','AUC_and_event_ids_global_not_batch_means':True,
        'CDF_views_not_duplicate_loss':True,'composite_marginals_not_global_joint_price_path_law':True,
        'intrabar_order_not_inferred':True,'chronological_price_legs_domain_minutes':int(increment_h[-1]),
        'later_1440_snapshot_and_first_event_only':False,'new_fit_threshold_or_winner_selection':False,
        'overlapping_issues_not_independent':True,'economic_edge_or_trading_authority':False}
    result['current_phase_quality']=direction_path_quality_comparison(result if panel_writer is None else {'references':quality_refs})
    if panel_writer is not None:
        result['complete_panels_in_sidecars']=True
        result['panel_storage']={'format':'plain_JSON','TF_packets':written_TF_packets,'raw_packets':written_raw_packets,
            'max_complete_TF_packets_held_by_scorer':1,'writer_must_release_panels':True,
            'native20_views':'query_index_and_local_query_ref_no_duplicate_panel',
            'quality_shadow':'proper_sums_counts_confusions_status_eligible_events_and_matched_references_only'}
    for _ in json.JSONEncoder(sort_keys=True,allow_nan=False).iterencode(result):pass
    return result
