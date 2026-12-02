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
