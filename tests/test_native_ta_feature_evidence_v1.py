import copy
import math
import numpy as np
import pytest
from gx1.audit import native_ta_feature_evidence_v1 as e


def pair_fixture():
    from gx1.contracts.native_future_state_provider_hlc_v1 import all_tf_provider_hlc_state_contract
    spec = all_tf_provider_hlc_state_contract()
    tick = e.TICK_NS
    issue = np.arange(4, dtype=np.int64) * tick + int(np.datetime64('2024-01-01', 'ns').astype(np.int64))
    m5_starts = issue[-1] + np.array([0, 0, 1, 2], np.int64) * tick
    starts = np.empty((4, 5), np.int64); validity = np.empty_like(starts)
    for j, tf in enumerate(e.TIMEFRAMES):
        duration, origin = spec['tf_duration_ns'][tf], spec['tf_origin_ns'][tf]
        starts[:, j] = ((m5_starts - origin + duration - 1) // duration) * duration + origin
        validity[:, j] = starts[:, j] + duration
    y = np.tile(np.array([0, 1, 0, 1], bool)[:, None], (1, 5))
    certificate = {'path': '/tmp/synthetic_provider_certificate.json', 'sha256': 'a' * 64,
        'target_contract_sha256': spec['contract_sha256'],
        'source_binding_sha256': spec['provider_hlc_source_binding_sha256']}
    return dict(logits_C={k: np.tile(np.array([-2., -1., 1., 2.])[:, None], (1, 5))
            for k in ('activity_logits', 'side_logits')},
        logits_O={k: np.tile(np.array([-1., 2., -2., 1.])[:, None], (1, 5))
            for k in ('activity_logits', 'side_logits')},
        truth={'activity': np.ones((4, 5), bool), 'side_up': y},
        masks={k: np.ones((4, 5), bool) for k in ('activity', 'side')},
        issue_ns=issue, target_start_ns=starts, target_validity_ns=validity,
        fold_upper_ns=int(validity.max() + 10 * tick), target_contract=spec,
        target_observation_certificate_ref=certificate,
        lead_edges_ns={tf: [0, spec['tf_duration_ns'][tf]] for tf in e.TIMEFRAMES})


def test_paired_overlap_and_equal_target_manual_oracle():
    a = pair_fixture(); r = e.review_frozen_pair(**a); c = r['pooled']['side']['M5']
    assert c['error_overlap_counts'] == {'both_correct': 2, 'both_wrong': 0, 'C_only_correct': 0, 'O_only_correct': 2}
    assert c['prediction_disagreement_count'] == 2
    assert c['row']['C_accuracy'] == .5 and c['row']['O_accuracy'] == 1.
    zc = a['logits_C']['side_logits'][:, 0]; zo = a['logits_O']['side_logits'][:, 0]; y = a['truth']['side_up'][:, 0]
    dc = [math.log1p(math.exp(float(-z if yy else z))) for z, yy in zip(zc, y)]
    do = [math.log1p(math.exp(float(-z if yy else z))) for z, yy in zip(zo, y)]
    assert c['row']['O_minus_C_NLL'] == pytest.approx(sum(o - c for o, c in zip(do, dc)) / 4)
    assert c['equal_target']['O_minus_C_NLL'] == pytest.approx(sum(w * (o - c) for w, o, c in zip([1/6, 1/6, 1/3, 1/3], do, dc)))
    assert c['unique_target_starts'] == 3
    assert sum(x['present_issues'] for x in r['per_lead_to_target_start']['M5']) == 4
    assert r['support']['M5']['known_activity_start_lead_ns_min'] == 2 * e.TICK_NS


def test_unknown_sides_are_not_flat_and_inputs_remain_unchanged():
    a = pair_fixture(); a['masks']['side'][1, 0] = False
    before = copy.deepcopy(a); r = e.review_frozen_pair(**a)
    a['truth']['side_up'][1, 0] = ~a['truth']['side_up'][1, 0]
    assert e.review_frozen_pair(**a)['pooled'] == r['pooled']
    assert r['support']['M5']['known_side'] == 3 and r['support']['M5']['unresolved_joint'] == 1
    for k in ('logits_C', 'logits_O', 'masks'):
        assert all(np.array_equal(a[k][n], v) for n, v in before[k].items())


@pytest.mark.parametrize('change', ['missing_axis', 'bad_shape', 'future_mask', 'past_target', 'negative_sentinel',
                                  'offgrid_issue', 'side_inactive', 'implicit_leads', 'boolean_edge', 'bad_stratum',
                                  'D1_five_minute_duration', 'H4_wrong_origin', 'contract', 'certificate', 'nan'])
def test_paired_invalid_axes_masks_or_lead_contract_fail(change):
    a = pair_fixture()
    if change == 'missing_axis': a['target_validity_ns'][0, 0] = -1
    elif change == 'bad_shape': a['logits_O']['side_logits'] = np.zeros((3, 5))
    elif change == 'future_mask': a['fold_upper_ns'] = int(a['target_validity_ns'].max())
    elif change == 'past_target': a['target_start_ns'][0, 0] = a['issue_ns'][0] - e.TICK_NS
    elif change == 'negative_sentinel': a['target_start_ns'][0, 0] = -2; a['target_validity_ns'][0, 0] = -2
    elif change == 'offgrid_issue': a['issue_ns'][0] += 1
    elif change == 'side_inactive': a['truth']['activity'][0, 0] = False
    elif change == 'implicit_leads': a['lead_edges_ns'] = {}
    elif change == 'boolean_edge': a['lead_edges_ns']['M5'] = [False, e.TICK_NS]
    elif change == 'bad_stratum': a['causal_strata'] = {'future_selected': np.ones(4, bool)}
    elif change == 'D1_five_minute_duration': a['target_validity_ns'][:, 4] = a['target_start_ns'][:, 4] + e.TICK_NS
    elif change == 'H4_wrong_origin': a['target_start_ns'][:, 3] += e.TICK_NS; a['target_validity_ns'][:, 3] += e.TICK_NS
    elif change == 'contract': a['target_contract']['tf_duration_ns']['D1'] = e.TICK_NS
    elif change == 'certificate': a['target_observation_certificate_ref']['source_binding_sha256'] = '0' * 64
    else: a['logits_C']['activity_logits'][0, 0] = np.nan
    with pytest.raises(ValueError): e.review_frozen_pair(**a)


def test_empty_and_one_class_strata_unknown_not_invented_confidence():
    a = pair_fixture(); a['masks'] = {k: np.zeros((4, 5), bool) for k in ('activity', 'side')}
    r = e.review_frozen_pair(**a)
    for task in ('activity', 'side', 'joint'):
        c = r['pooled'][task]['M5']
        assert c['status'] == 'UNKNOWN_NO_SUPPORT' and c['row']['C_NLL'] is None
    assert 'CI' not in r and 'winner' not in r


def test_f64_pair_signal_not_rounded_and_calendar_stability_adds_up():
    a = pair_fixture(); a['logits_C']['side_logits'][:] = 1.; a['logits_O']['side_logits'][:] = 1. + 2e-8
    r = e.review_frozen_pair(**a)
    assert r['pooled']['side']['M5']['row']['O_minus_C_NLL'] != 0.
    assert sum(v['side']['M5']['known_count'] for v in r['per_UTC_month'].values()) == 4
    assert sum(v['side']['M5']['known_count'] for v in r['per_UTC_year'].values()) == 4
    a['causal_strata'] = {'known_past_regime': np.tile(np.array([1, 0, 1, 0], bool)[:, None], (1, 5))}
    q = e.review_frozen_pair(**a)['causal_strata']['known_past_regime']
    assert q['metrics']['side']['M5']['known_count'] == 2 and len(q['selection_sha256']) == 64


def tiny_layout():
    families = ['f' + str(i) for i in range(8)]
    def surface(names, rows, dtype='float32'):
        return {'field_names': names, 'rows': rows, 'dtype': dtype, 'source_constants': {},
            'family_indices': {f: [i] if i < len(names) else [] for i, f in enumerate(families)},
            'preserved_mask_indices': [], 'preserved_constant_indices': [], 'mask_pairs': [],
            'replacement_raw': [0] * len(names), 'binary_indices': [], 'categorical_domains': {}}
    surfaces = {k: surface(['x' + str(i) for i in range(8)], rows) for k, rows in [('seq_x', 2), ('snap_x', None)]}
    surfaces['ctx_cont'] = surface(['x' + str(i) for i in range(4)], None)
    surfaces['ctx_cat'] = surface(['category'], None, 'int64'); surfaces['ctx_cat']['categorical_domains'] = {'category': [0, 1]}
    for tf in e.TIMEFRAMES: surfaces['seq_' + tf.lower()] = surface(['x' + str(i) for i in range(8)], 2)
    arm = {k: [] for k in surfaces}; arm['seq_m5'] = [0]
    layout = {'surfaces': surfaces, 'families': families, 'profile_reference': {'name': 'synthetic', 'contract_sha256': 'a' * 64},
        'aliases': [{'signal_index': i, 'ctx_cont_index': i} for i in range(4)], 'arms': {'one_route': arm}}
    return e._seal(layout)


def tiny_features(layout):
    out = {k: np.ones((2, len(v['field_names'])) if v['rows'] is None else (2, v['rows'], len(v['field_names'])), dtype=v['dtype'])
        for k, v in layout['surfaces'].items()}
    return out


def test_intervention_preserves_aliases_categories_and_originals():
    layout = tiny_layout(); features = tiny_features(layout); before = copy.deepcopy(features)
    out = e.technical_intervention(features, layout, arm='one_route')
    assert np.all(out['seq_m5'][..., 0] == 0)
    assert all(np.array_equal(features[k], v) for k, v in before.items())
    assert np.array_equal(out['seq_x'][:, -1], out['snap_x'])
    assert np.array_equal(out['snap_x'][:, :4], out['ctx_cont'])
    assert np.array_equal(out['ctx_cat'], features['ctx_cat'])
    broken = copy.deepcopy(layout); broken['arms']['one_route']['ctx_cat'] = [0]
    with pytest.raises(ValueError, match='LAYOUT_HASH'): e.technical_intervention(features, broken, arm='one_route')


@pytest.mark.parametrize('mutation', ['none', 'rng', 'cuda_rng', 'rng_exception', 'nonpersistent_buffer', 'gradient'])
def test_probe_uses_real_hook_events_and_autograd_without_state_update(monkeypatch, mutation):
    import random
    import torch
    from torch import nn
    from gx1.contracts import market_state_ta_integrated_model_v1 as models
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    layout = tiny_layout(); features = tiny_features(layout)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__(); self.backbone = nn.Module(); body = self.backbone
            self.register_buffer('probe_nonpersistent', torch.zeros(1), persistent=False)
            body._input_normalization_contract = {}; body.gc_mtf_history = None
            body.specialist_proj = nn.ModuleDict({f: nn.Linear(1, 1, bias=False) for f in layout['families']})
            body.mtf_family_proj = nn.ModuleDict({f: nn.Linear(1, 1, bias=False) for f in layout['families']})
            body.mtf_feature_context_gate = nn.ModuleDict({tf.lower() + '__' + f: nn.Linear(1, 1) for tf in e.TIMEFRAMES for f in layout['families']})
            for p in self.parameters(): nn.init.ones_(p)
            self.input_binding = {'execution_profile': layout['profile_reference']}; self.training_objective = 'M5_side_mean'
            self.research_objective = {'contract_sha256': 'b' * 64}
        def forward(self, **x):
            if mutation in ('rng', 'rng_exception'):
                random.random(); np.random.random(); torch.rand(1)
            if mutation == 'cuda_rng':
                for i in range(torch.cuda.device_count()): torch.cuda.set_rng_state(torch.cuda.get_rng_state(i) + 1, i)
            if mutation == 'rng_exception': raise RuntimeError('INJECTED_FORWARD_FAILURE')
            if mutation == 'nonpersistent_buffer': self.probe_nonpersistent.add_(1)
            if mutation == 'gradient':
                first = next(self.parameters()); first.grad = torch.ones_like(first)
            local = sum(self.backbone.specialist_proj[f](x['seq_x'][..., i:i+1]).mean(1) for i, f in enumerate(layout['families']))
            cols = []
            for tf in e.TIMEFRAMES:
                hidden = local
                for i, f in enumerate(layout['families']):
                    gate = self.backbone.mtf_feature_context_gate[tf.lower() + '__' + f](local)
                    hidden = hidden + self.backbone.mtf_family_proj[f](x['seq_' + tf.lower()][..., i:i+1] * torch.sigmoid(gate).unsqueeze(1)).mean(1)
                cols.append(hidden[:, 0])
            z = torch.stack(cols, 1)
            return {'side_logits': z, 'activity_logits': z}
    monkeypatch.setattr(models, 'NativeFutureStateModel', Tiny)
    monkeypatch.setattr(e, 'compile_technical_evidence_layout', lambda **kw: layout)
    monkeypatch.setattr(objective, 'native_future_state_loss', lambda **kw: {'loss': kw['model_output']['side_logits'].square().mean(), 'count': 10, 'skip_update': False})
    model = Tiny(); model.train(); model.backbone.mtf_family_proj['f0'].eval()
    fake_cuda = {i: torch.tensor([i, i + 1], dtype=torch.uint8) for i in range(2)}
    cuda_initial = {i: v.clone() for i, v in fake_cuda.items()}
    if mutation == 'cuda_rng':
        monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
        monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
        monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: fake_cuda[device].clone())
        monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state, device: fake_cuda.__setitem__(device, state.clone()))
    modes = [(m, m.training) for m in model.modules()]
    rng = torch.get_rng_state().clone(); python_rng = random.getstate(); numpy_rng = np.random.get_state()
    def run():
        return e.probe_technical_model_path(model, features, layout=layout, truth={}, fold_upper_ns=1,
            target_contract={}, arms=['one_route'], evidence_class='synthetic_mechanics_only',
            packet_provenance={'scope': 'synthetic_only'}, max_batch_rows=2)
    if mutation in ('nonpersistent_buffer', 'gradient', 'rng_exception'):
        error = 'MODEL_NAMED_TENSOR_STATE_MUTATION' if mutation == 'nonpersistent_buffer' else (
            'MODEL_MODES_OR_GRAD_MUTATION' if mutation == 'gradient' else 'INJECTED_FORWARD_FAILURE')
        with pytest.raises((ValueError, RuntimeError), match=error): run()
        assert all(not module._forward_hooks for module in model.modules())
        assert all(p.grad is None for p in model.parameters())
        assert all(module.training is mode for module, mode in modes)
        assert torch.equal(rng, torch.get_rng_state()) and random.getstate() == python_rng
        actual = np.random.get_state()
        assert actual[0] == numpy_rng[0] and np.array_equal(actual[1], numpy_rng[1]) and actual[2:] == numpy_rng[2:]
        return
    report = run()
    assert all(module.training is mode for module, mode in modes) and torch.equal(rng, torch.get_rng_state())
    assert report['named_parameter_and_all_named_buffer_state_unchanged']
    assert report['named_tensor_state_bookends']['before_sha256'] == report['named_tensor_state_bookends']['after_sha256']
    assert report['RNG_states_restored_verified'] and set(report['RNG_state_bookends']) >= {'Python_random', 'NumPy_global', 'Torch_CPU'}
    assert all(v['before_sha256'] == v['after_sha256'] for v in report['RNG_state_bookends'].values())
    if mutation == 'cuda_rng':
        assert set(report['RNG_state_bookends']) >= {'Torch_CUDA_0', 'Torch_CUDA_1'}
        assert all(torch.equal(fake_cuda[i], v) for i, v in cuda_initial.items())
    assert random.getstate() == python_rng
    actual = np.random.get_state()
    assert actual[0] == numpy_rng[0] and np.array_equal(actual[1], numpy_rng[1]) and actual[2:] == numpy_rng[2:]
    assert report['model_constructions'] == report['parameter_updates'] == 0
    assert len(report['actual_routes']) == 88
    assert all(x['actual_forward_calls'] == 1 for x in report['actual_routes'].values())
    assert report['actual_routes']['family_tf.M5.f0']['nonzero_cells'] > 0
    assert report['perturbations']['one_route']['outputs']['side_logits']['changed_cells'] > 0
    assert not report['learned_utility_proven'] and report['evidence_class'] == 'synthetic_mechanics_only'



def test_compiler_executes_current_technical_owner_and_exact_all_family_partition(monkeypatch):
    from gx1.features import entry_specialist_feature_groups_v1 as owners
    from gx1.contracts import entry_model_native_input_normalization_v1 as norm
    p = owners.compile_technical_only_entry_execution_profile(); fields = p['physical_field_names']
    def stats(names):
        return {'center': [1.] * len(names), 'binary_mask': [False] * len(names),
            'categorical_mask': [False] * len(names), 'categorical_domains': {}, 'stats_sha256': 'd' * 64}
    n = {'execution_profile': {k: p[k] for k in ('name', 'contract_sha256')}, 'contract_sha256': 'e' * 64,
        'surfaces': {k: stats(fields['signal'] if k == 'signal' else fields['ctx_cont'] if k == 'ctx_cont' else fields['mtf'])
            for k in norm.EXPECTED_SURFACES},
        'ctx_cat': {'contract_sha256': 'f' * 64, 'domains': {name: [0, 1] for name in fields['ctx_cat']}}}
    observed = {}
    def checked(value, **kwargs):
        observed.update(kwargs); return value
    monkeypatch.setattr(norm, 'require_native_m5_input_normalization_contract', checked)
    layout = e.compile_technical_evidence_layout(input_normalization=n)
    assert layout['profile_reference'] == n['execution_profile']
    assert len(layout['families']) == 8 and len(layout['timeframes']) == 5 and len(layout['aliases']) == 75
    assert len([k for k in layout['arms'] if k.startswith('family_tf.')]) == 40
    assert len(layout['native_XAU_D1_fields']) == 4
    assert len(layout['arms']['native_XAU_D1_context4']['ctx_cont']) == 4
    assert len(layout['arms']['native_XAU_D1_context4']['seq_x']) == 4
    for key in ['seq_x', *['seq_' + tf.lower() for tf in e.TIMEFRAMES]]:
        item = layout['surfaces'][key]
        assert sorted(i for v in item['family_indices'].values() for i in v) == list(range(len(item['field_names'])))
    assert len(observed['expected_field_names']['signal']) == 261
    assert len(observed['expected_field_names']['mtf_d1']) == 256
    bad = copy.deepcopy(n); bad['execution_profile']['name'] = 'old_GC'
    with pytest.raises(ValueError, match='EXACT_TECHNICAL_PROFILE'): e.compile_technical_evidence_layout(input_normalization=bad)
