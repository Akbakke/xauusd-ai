import copy
import json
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



def conditional_direction_fixture():
    from gx1.audit import native_m5_price_path_episode_v1 as ep
    n=10; tick=e.TICK_NS
    issue=np.arange(n,dtype=np.int64)*tick+int(np.datetime64('2022-01-03','ns').astype(np.int64))
    issue[5:]+=7*24*12*tick
    rows=np.arange(100,110,dtype=np.int64); known=np.array([1,1,1,0,0,1,1,1,0,0],bool)
    y=np.array([1,0,1,0,0,0,1,0,0,0],bool)
    task_ref={'path':'/tmp/synthetic_task.json','sha256':'a'*64};prior_ref={'path':'/tmp/synthetic_prior.json','sha256':'b'*64}
    schema_ref={'path':'/tmp/synthetic_schema.json','sha256':'c'*64};levels={'path':'/tmp/synthetic_levels.json','sha256':'d'*64}
    evref={'path':'/tmp/synthetic_events.npz','sha256':'e'*64};ds={'path':'/tmp/synthetic_dataset.json','sha256':'f'*64}
    cutoff=int(issue[-1]+400*tick); available=np.full((n,1),-1,np.int64)
    events={'issue_ns':issue.copy(),'source_rows':rows.copy(),
        'endpoint_ns':np.broadcast_to(issue[:,None]+np.array([1,3,12,48,288])*tick,(n,5)).copy(),
        'path_mature':np.ones((n,5),bool),'path_observed':np.ones((n,5),bool),
        'terminal_observed':np.ones((n,5),bool),'scale_known':np.ones((n,5),bool)}
    for unit in ('bps','atr'):
        events['terminal_move_'+unit]=np.tile(np.array([1.,-2.,3.,-4.,5.]),(n,1))
        events['mfe_'+unit]=np.full((n,5,2),2.,np.float64);events['mfe_'+unit][:,:,1]=-1.
        events['pre_mfe_mae_lower_'+unit]=np.full((n,5,2),.2,np.float64)
        events['pre_mfe_mae_upper_'+unit]=np.full((n,5,2),.7,np.float64)
    for k in ('hit','hit_known','first_hit_bar_known'):events['path_event_'+k]=np.zeros((n,5,2,4),bool)
    for k in ('first_hit_interval_lower_ns','first_hit_interval_upper_ns','first_observed_hit_source_row','event_available_ns'):
        events['path_event_'+k]=np.full((n,5,2,4),-1,np.int64)
    for i in np.flatnonzero(known):
        side=0 if y[i] else 1;lo=int(issue[0]+4*tick) if i<5 else int(issue[5]+3*tick)
        for k in ('hit','hit_known','first_hit_bar_known'):events['path_event_'+k][i,2,side,3]=True
        for k,value in [('first_hit_interval_lower_ns',lo),('first_hit_interval_upper_ns',lo+tick),
                        ('first_observed_hit_source_row',104 if i<5 else 108),('event_available_ns',lo+tick)]:
            events['path_event_'+k][i,2,side,3]=value
        available[i,0]=lo+tick
    events['path_observed'][3]=False;events['terminal_observed'][3]=False
    for k in ('mfe_bps','mfe_atr','pre_mfe_mae_lower_bps','pre_mfe_mae_lower_atr','pre_mfe_mae_upper_bps','pre_mfe_mae_upper_atr'):
        events[k][3]=np.nan
    targets={'issue_ns':issue,'source_rows':rows,'event':y[:,None],'event_mask':known[:,None],'event_available_ns':available}
    def headers(packet):return {k:{'shape':list(a.shape),'dtype':a.dtype.str,'sha256':e.metrics.digest(a)}for k,a in packet.items()}
    reasons=('same_bar_both_SIDE_UNKNOWN','no_first_any_event_fullpath_conditional_SIDE_undefined',
        'no_first_any_event_censored_prefix_UNKNOWN','no_risk_or_ineligible_no_ledger_row')
    coverage={'rows':n,'known_first_cause':6,'UP_positive':3,'DOWN_negative':3,'UNKNOWN_total':4,**{k:1 for k in reasons}}
    common={'rows':n,'fold_id':'F1','population_role':'SCORE','source_dataset':ds,'levels':levels,'upper_ns':cutoff}
    tc={**common,'array_headers':headers(targets),'coverage':coverage,'task_contract':task_ref,
        'fit_class_prior':prior_ref,'model_schema':schema_ref,'source_event_arrays':evref}
    ec={**common,'arrays':evref,'array_headers':headers(events)}
    task=e._seal({'head_name':'first_cause.H1.q90.UP_given_first_any_event','supervised_timeframe':'H1',
        'quantile':'q90','binary_classes':{'0':'DOWN','1':'UP'},'input_timeframes':list(e.TIMEFRAMES),'source_FIT_levels':levels})
    prior=e._seal({'FIT_known':10,'FIT_UP_positive':4,'FIT_DOWN_negative':6,'positive_probability':.4,
        'both_classes_known':True,'epsilon_used':False,'statistical_class_prior_fit_populations':1,
        'fit_cutoff_ns':int(issue[0]-tick),'task_contract':task_ref,'model_schema':schema_ref})
    pred={};meta={};agg={}
    for name in e.CONDITIONAL_DIRECTION_CONTROLS:
        p={'issue_ns':issue.copy(),'source_rows':rows.copy(),
            'conditional_side_logits':np.array([-1.,2.,0.,1.,-1.,2.,-2.,1.,0.,-1.],np.float64)[:,None],
            'conditional_side_prediction_valid':np.ones((n,1),bool)}
        pred[name]=p;mm={'array_headers':headers(p),'task_contract':task_ref,'model_schema':schema_ref}
        if name=='lightgbm_side':mm['FIT_CLASS_PRIOR']=prior_ref;meta[name]={'metadata':mm}
        else:mm['fit_class_prior']=prior_ref;meta[name]=mm
        agg[name]={'measured_aggregate_fixture':True}
    legs=np.zeros(2,dtype=ep.LEG_DTYPE)
    for i,(origin,extreme,direction,orow,erow) in enumerate([(issue[0]+3*tick,issue[0]+6*tick,1,103,106),
          (issue[5]+2*tick,issue[5]+6*tick,-1,107,111)]):
        legs[i]['scale']=2;legs[i]['direction']=direction;legs[i]['status']=0
        legs[i]['origin_row']=orow;legs[i]['extreme_row']=erow;legs[i]['origin_ns']=origin;legs[i]['extreme_ns']=extreme
        legs[i]['origin_price']=100.;legs[i]['extreme_price']=100.+direction
        legs[i]['origin_ATR']=legs[i]['extreme_ATR']=1.;legs[i]['direction_confirm_ns']=origin+tick
        legs[i]['opposite_confirm_ns']=extreme+tick;legs[i]['censor_ns']=-1
        legs[i]['episode_id']=ep._sha(['F1','H1',direction,orow,erow]).encode()
    contract=ep.episode_contract();context={'contract':contract,'identity':{'contract_sha256':contract['contract_sha256'],
        'fold_id':'F1','population_role':'SCORE','read_end_exclusive_ns':cutoff},'legs':legs,'legs_sha256':e.metrics.digest(legs)}
    return dict(targets=targets,target_certificate=tc,task_contract=task,fit_prior=prior,
        predictions=pred,prediction_metadata=meta,fit_aggregates=agg,events=events,event_certificate=ec,
        episode_context=context,max_rows=n,max_legs=2)


def test_conditional_direction_manual_paired_scores_full_axis_and_dependent_events():
    a=conditional_direction_fixture();r=e.review_conditional_direction_outputs(**a)
    model=r['models']['tcn'];pool=model['pooled'];y=a['targets']['event'][:,0];mask=a['targets']['event_mask'][:,0]
    z=a['predictions']['tcn']['conditional_side_logits'][:,0]
    losses=[math.log1p(math.exp(float(-v if yy else v)))for v,yy in zip(z[mask],y[mask])]
    prior=[-math.log(.4 if yy else .6)for yy in y[mask]]
    assert pool['model_minus_prior_NLL']==pytest.approx(sum(x-p for x,p in zip(losses,prior))/6)
    assert r['full_issue_count']==10 and r['known_issue_count']==6 and r['unknown_issue_count']==4
    assert r['first_hit_overlap']['unique_native_first_hit_rows']==2
    assert r['first_hit_overlap']['repeated_issue_rows']==4
    assert pool['equal_associated_episode']['episodes']==2
    assert sum(x['scored_known_valid']for x in model['per_UTC_week_start'].values())==6
    assert sum(x['scored_known_valid']for x in model['per_session'].values())==6
    assert len(model['all_complete_H1_episodes'])==2
    assert model['all_issue_sign_counts']=={'UP':4,'DOWN':4,'tie_unresolved':2,'prediction_unavailable':0}
    path=model['all_issue_path_outcomes']['M5']['issued_sign']['bps']
    assert path['issued_non_tie_issues']==8 and path['path_observed']==7
    assert path['path_unknown_or_scale_unavailable']==1
    assert path['mfe']['negative_count']>0 and path['mfe']['min']==-1.
    assert model['FIT_row_predictions_used']is False and r['NN_forwards']==r['model_fits']==0
    assert 'CI'not in model['pooled']
    assert model['all_issue_path_outcomes']['M5']['always_UP_same_issues']['bps']['path_observed']==path['path_observed']
    assert sum(v['path_observed'] for v in path['per_UTC_month'].values())==path['path_observed']
    json_ready=json.dumps(r,allow_nan=False)
    assert 'economic_edge_proven' in json_ready


def test_conditional_unknown_payload_is_not_a_side_and_no_event_filter_in_paths():
    a=conditional_direction_fixture();r=e.review_conditional_direction_outputs(**a)
    unknown=~a['targets']['event_mask'][:,0];a['targets']['event'][unknown,0]=True
    a['target_certificate']['array_headers']['event']['sha256']=e.metrics.digest(a['targets']['event'])
    other=e.review_conditional_direction_outputs(**a)
    assert other['models']==r['models']
    assert r['models']['tcn']['all_issue_path_outcomes']['M5']['issued_sign']['bps']['path_observed']>r['known_issue_count']


@pytest.mark.parametrize('change',['missing_control','prediction_axis','header','prior','unknown_accounting',
    'future_available','first_hit','path_maturity','preMAE_domain','episode_hash','strata_provenance'])
def test_conditional_direction_rejects_broken_binding_masks_or_path_domain(change):
    a=conditional_direction_fixture()
    if change=='missing_control':a['predictions'].pop('patch')
    elif change=='prediction_axis':a['predictions']['tcn']['issue_ns'][0]+=e.TICK_NS
    elif change=='header':a['target_certificate']['array_headers']['event_mask']['sha256']='0'*64
    elif change=='prior':a['fit_prior']['positive_probability']=.5
    elif change=='unknown_accounting':a['target_certificate']['coverage']['same_bar_both_SIDE_UNKNOWN']+=1
    elif change=='future_available':
        a['targets']['event_available_ns'][0]=a['target_certificate']['upper_ns']
        a['target_certificate']['array_headers']['event_available_ns']['sha256']=e.metrics.digest(a['targets']['event_available_ns'])
    elif change=='first_hit':
        a['events']['path_event_event_available_ns'][0,2,0,3]+=e.TICK_NS
        a['event_certificate']['array_headers']['path_event_event_available_ns']['sha256']=e.metrics.digest(a['events']['path_event_event_available_ns'])
    elif change=='path_maturity':
        a['events']['path_mature'][0,0]=False
        a['event_certificate']['array_headers']['path_mature']['sha256']=e.metrics.digest(a['events']['path_mature'])
    elif change=='preMAE_domain':
        a['events']['pre_mfe_mae_upper_bps'][0,0,1]=.1
        a['event_certificate']['array_headers']['pre_mfe_mae_upper_bps']['sha256']=e.metrics.digest(a['events']['pre_mfe_mae_upper_bps'])
    elif change=='episode_hash':a['episode_context']['legs_sha256']='0'*64
    else:a['causal_strata']={'unbound':np.ones(10,bool)}
    with pytest.raises((ValueError,KeyError)):e.review_conditional_direction_outputs(**a)



def test_conditional_same_cohort_weighting_and_full_first_hit_manual_oracle():
    a=conditional_direction_fixture();tick=e.TICK_NS
    # One known issue's first hit is outside both complete episode intervals.
    lo=int(a['targets']['issue_ns'][0]+7*tick)
    for key,value in [('first_hit_interval_lower_ns',lo),('first_hit_interval_upper_ns',lo+tick),
                      ('first_observed_hit_source_row',107),('event_available_ns',lo+tick)]:
        name='path_event_'+key;a['events'][name][0,2,0,3]=value
        a['event_certificate']['array_headers'][name]['sha256']=e.metrics.digest(a['events'][name])
    a['targets']['event_available_ns'][0,0]=lo+tick
    a['target_certificate']['array_headers']['event_available_ns']['sha256']=e.metrics.digest(a['targets']['event_available_ns'])
    result=e.review_conditional_direction_outputs(**a)['models']['tcn']['pooled']
    z=a['predictions']['tcn']['conditional_side_logits'][:,0];y=a['targets']['event'][:,0]
    indices=[0,1,2,5,6,7];d=[];b=[]
    for i in indices:
        p=1/(1+math.exp(-float(z[i])))
        d.append(math.log1p(math.exp(float(-z[i] if y[i] else z[i])))+math.log(.4 if y[i] else .6))
        b.append((p-float(y[i]))**2-(.4-float(y[i]))**2)
    unweighted=result['associated_same_issue_unweighted'];weighted=result['equal_associated_episode']
    assert unweighted['issues']==weighted['issues']==5 and weighted['episodes']==2
    assert unweighted['model_minus_prior_NLL']==pytest.approx(sum(d[1:])/5)
    assert unweighted['model_minus_prior_Brier']==pytest.approx(sum(b[1:])/5)
    ew=[1/4,1/4,1/6,1/6,1/6]
    assert weighted['model_minus_prior_NLL']==pytest.approx(sum(w*v for w,v in zip(ew,d[1:])))
    assert weighted['model_minus_prior_Brier']==pytest.approx(sum(w*v for w,v in zip(ew,b[1:])))
    first=result['equal_first_hit_row'];fw=[1/3,1/6,1/6,1/9,1/9,1/9]
    assert first['issues']==result['scored_known_valid']==6 and first['unique_first_hit_rows']==3
    assert first['model_minus_prior_NLL']==pytest.approx(sum(w*v for w,v in zip(fw,d)))
    assert first['model_minus_prior_Brier']==pytest.approx(sum(w*v for w,v in zip(fw,b)))
    assert result['model_minus_prior_NLL']==pytest.approx(sum(d)/6)


def native_conditional_direction_fixture():
    """Synthetic one-function F32 packet; never an alias for a genuine run."""
    a=conditional_direction_fixture();name='native_full_direction'
    packet=copy.deepcopy(a['predictions']['tcn'])
    packet['conditional_side_logits']=np.array([-.2,.7,0.,.3,-.4,1.3,-.7,.4,0.,-.1],np.float32)[:,None]
    metadata=copy.deepcopy(a['prediction_metadata']['tcn'])
    z=packet['conditional_side_logits']
    metadata['array_headers']['conditional_side_logits']={'shape':list(z.shape),'dtype':z.dtype.str,'sha256':e.metrics.digest(z)}
    a.update(predictions={name:packet},prediction_metadata={name:metadata},
        fit_aggregates={name:{'synthetic_FIT_aggregate':True}},model_names=(name,))
    return a


def test_conditional_native_f32_authentication_then_f64_scores_without_alias_or_mutation():
    a=native_conditional_direction_fixture();name=a['model_names'][0]
    before=copy.deepcopy(a['predictions'][name]);result=e.review_conditional_direction_outputs(**a)
    assert set(result['models'])=={name}
    packet=a['predictions'][name];z=packet['conditional_side_logits'][:,0]
    mask=a['targets']['event_mask'][:,0];y=a['targets']['event'][:,0]
    expected=sum(math.log1p(math.exp(float(-v if yy else v))) for v,yy in zip(z[mask],y[mask]))/int(mask.sum())
    assert result['models'][name]['pooled']['NLL']==pytest.approx(expected,rel=0,abs=1e-14)
    assert z.dtype==np.float32 and all(np.array_equal(before[k],v)for k,v in packet.items())
    assert 'H1_descriptive_path_weighting'not in result['models'][name]
    other=copy.deepcopy(a);other['predictions'][name]['conditional_side_logits']=z.astype(np.float64)[:,None]
    zz=other['predictions'][name]['conditional_side_logits']
    other['prediction_metadata'][name]['array_headers']['conditional_side_logits']={
        'shape':list(zz.shape),'dtype':zz.dtype.str,'sha256':e.metrics.digest(zz)}
    assert e.review_conditional_direction_outputs(**other)==result


def test_conditional_default_arguments_preserve_original_five_control_output():
    a=conditional_direction_fixture()
    implicit=e.review_conditional_direction_outputs(**a)
    explicit=e.review_conditional_direction_outputs(**a,model_names=list(e.CONDITIONAL_DIRECTION_CONTROLS),path_summary_quantiles=None)
    assert implicit==explicit and list(implicit['models'])==list(e.CONDITIONAL_DIRECTION_CONTROLS)
    assert all('quantiles'not in implicit['models'][name]['all_issue_path_outcomes']['M5']['issued_sign']['bps']['mfe']
               and 'H1_descriptive_path_weighting'not in implicit['models'][name] for name in e.CONDITIONAL_DIRECTION_CONTROLS)


@pytest.mark.parametrize('bad',['stale_dtype_header','f16','forged_sha','missing_model','duplicate_name','empty_names'])
def test_conditional_native_rejects_unbound_dtype_or_model_set(bad):
    a=native_conditional_direction_fixture();name=a['model_names'][0]
    z=a['predictions'][name]['conditional_side_logits'];header=a['prediction_metadata'][name]['array_headers']['conditional_side_logits']
    if bad=='stale_dtype_header':header['dtype']=np.dtype('float64').str
    elif bad=='forged_sha':header['sha256']='0'*64
    elif bad=='f16':
        z=z.astype(np.float16);a['predictions'][name]['conditional_side_logits']=z
        header.update(dtype=z.dtype.str,sha256=e.metrics.digest(z))
    elif bad=='missing_model':a['predictions'].clear()
    elif bad=='duplicate_name':a['model_names']=(name,name)
    else:a['model_names']=()
    with pytest.raises((ValueError,KeyError)):e.review_conditional_direction_outputs(**a)


def test_conditional_path_linear_quantiles_hand_oracle_and_same_support():
    a=native_conditional_direction_fixture();name=a['model_names'][0]
    # Full valid non-tie path cohort is rows 0,1,4,5,6,7,9; it includes UNKNOWN sides.
    selected=[0,1,4,5,6,7,9];which=np.where(a['predictions'][name]['conditional_side_logits'][:,0]>0,0,1)
    values={'mfe':[-3.,-1.,0.,2.,4.,8.,10.],
            'pre_mfe_mae_lower':[0.,1.,2.,3.,4.,5.,6.],
            'pre_mfe_mae_upper':[2.,3.,4.,5.,6.,7.,8.]}
    for key,data in values.items():
        field=key+'_bps';a['events'][field][selected,2,which[selected]]=data
        a['event_certificate']['array_headers'][field]['sha256']=e.metrics.digest(a['events'][field])
    levels=[0,.5,.9,.95,.99,1]
    result=e.review_conditional_direction_outputs(**a,path_summary_quantiles=levels)['models'][name]
    report=result['all_issue_path_outcomes']['H1']['issued_sign']['bps']
    assert report['path_observed']==7 and report['mfe']['negative_count']==2
    expected={'mfe':[-3.,2.,8.8,9.4,9.88,10.],
              'pre_mfe_mae_lower':[0.,3.,5.4,5.7,5.94,6.],
              'pre_mfe_mae_upper':[2.,5.,7.4,7.7,7.94,8.]}
    for key,oracle in expected.items():
        assert [q['probability']for q in report[key]['quantiles']]==levels
        assert [q['value']for q in report[key]['quantiles']]==pytest.approx(oracle)
    assert 'quantiles'not in report['signed_terminal']
    for lane in ('issued_sign','opposite_issued_sign','always_UP_same_issues','always_DOWN_same_issues'):
        assert result['all_issue_path_outcomes']['H1'][lane]['bps']['path_observed']==7


def test_conditional_h1_weighted_ecdf_hand_oracle_distinguishes_same_cohort_and_groups():
    a=native_conditional_direction_fixture();name=a['model_names'][0];tick=e.TICK_NS
    # Move row0 outside the two complete episodes, retaining its own first-cause fact.
    lo=int(a['targets']['issue_ns'][0]+7*tick)
    for key,value in [('first_hit_interval_lower_ns',lo),('first_hit_interval_upper_ns',lo+tick),
                      ('first_observed_hit_source_row',107),('event_available_ns',lo+tick)]:
        field='path_event_'+key;a['events'][field][0,2,0,3]=value
        a['event_certificate']['array_headers'][field]['sha256']=e.metrics.digest(a['events'][field])
    a['targets']['event_available_ns'][0,0]=lo+tick
    a['target_certificate']['array_headers']['event_available_ns']['sha256']=e.metrics.digest(a['targets']['event_available_ns'])
    rows=[0,1,5,6,7];which=np.where(a['predictions'][name]['conditional_side_logits'][:,0]>0,0,1)
    for field,values in [('mfe_bps',[-4.,-2.,2.,6.,10.]),
                         ('pre_mfe_mae_lower_bps',[0.,2.,10.,14.,18.]),
                         ('pre_mfe_mae_upper_bps',[1.,3.,11.,15.,19.])]:
        a['events'][field][rows,2,which[rows]]=values
        a['event_certificate']['array_headers'][field]['sha256']=e.metrics.digest(a['events'][field])
    result=e.review_conditional_direction_outputs(**a,path_summary_quantiles=[0,.5,.9,.95,.99,1])['models'][name]
    whole=result['H1_descriptive_path_weighting'];report=whole['references']['issued_sign']['bps']
    full=report['same_known_path_cohort'];attached=report['same_associated_path_cohort']
    assert full['issues']==5 and full['unique_first_hit_rows']==3
    assert attached['issues']==4 and attached['associated_episodes']==2
    assert report['known_path_unassociated_issues']==1
    # First-hit groups [0], [1], [5,6,7]: weights 1/3,1/3,1/9,1/9,1/9.
    assert full['unweighted']['pre_mfe_mae_lower']['mean']==pytest.approx(8.8)
    assert full['equal_group']['pre_mfe_mae_lower']['mean']==pytest.approx((0+2+14)/3)
    # SAME associated rows [1,5,6,7], episode sizes1and3; no best issue chosen.
    assert attached['unweighted']['pre_mfe_mae_lower']['mean']==pytest.approx(11.)
    assert attached['equal_group']['pre_mfe_mae_lower']['mean']==pytest.approx(8.)
    assert [q['value']for q in attached['unweighted']['pre_mfe_mae_lower']['quantiles']]==[2.,10.,18.,18.,18.,18.]
    assert [q['value']for q in attached['equal_group']['pre_mfe_mae_lower']['quantiles']]==[2.,2.,18.,18.,18.,18.]
    assert attached['equal_group']['mfe']['min']==-2.
    for lane in whole['references'].values():
        assert lane['bps']['same_known_path_cohort']['issues']==5
        assert lane['bps']['same_associated_path_cohort']['issues']==4
    assert 'no causal filter' in whole['scope']


@pytest.mark.parametrize('levels',[[],[.5,.5],[.9,.5],[-.1,.5],[0,float('nan')],[True,.5]])
def test_conditional_rejects_undeclared_quantile_geometry(levels):
    with pytest.raises(ValueError,match='PATH_SUMMARY_QUANTILES'):
        e.review_conditional_direction_outputs(**native_conditional_direction_fixture(),path_summary_quantiles=levels)


def test_conditional_empty_path_quantiles_stay_unknown_without_epsilon():
    a=native_conditional_direction_fixture();name=a['model_names'][0]
    a['events']['path_observed'][:]=False
    a['event_certificate']['array_headers']['path_observed']['sha256']=e.metrics.digest(a['events']['path_observed'])
    report=e.review_conditional_direction_outputs(**a,path_summary_quantiles=[0,.5,.9,.95,.99,1])['models'][name]
    path=report['all_issue_path_outcomes']['H1']['issued_sign']['bps']
    weighted=report['H1_descriptive_path_weighting']['references']['issued_sign']['bps']
    assert path['path_observed']==0 and path['mfe']['mean']is None
    assert all(q['value']is None for q in path['mfe']['quantiles'])
    assert weighted['same_known_path_cohort']['issues']==0
    assert weighted['same_associated_path_cohort']['equal_group']['pre_mfe_mae_upper']['mean']is None


def test_h1_causal_strata_paths_respect_supplied_boundaries_masks_and_unknowns():
    a=native_conditional_direction_fixture();name=a['model_names'][0]
    # Synthetic ACT boundaries belong to this caller, never the path helper.
    activity=np.array([0.,.5,.5,1.,1.,np.nan,.5,.2,.8,.9])
    finite=np.isfinite(activity)
    a['causal_strata']={'below_half':finite&(activity<.5),
        'half_through_one':finite&(activity>=.5)&(activity<=1),
        'unavailable':~finite,'empty':np.zeros(10,bool)}
    a['causal_strata_metadata']={'scope':'synthetic supplied issue-causal probability masks',
        'boundaries':'[0,.5),[.5,1]; UNKNOWN separate'}
    packet=a['predictions'][name];packet['conditional_side_prediction_valid'][9]=False
    packet['conditional_side_logits'][9]=np.nan
    for key in ('conditional_side_logits','conditional_side_prediction_valid'):
        a['prediction_metadata'][name]['array_headers'][key]['sha256']=e.metrics.digest(packet[key])
    a['events']['scale_known'][4,2]=False
    a['event_certificate']['array_headers']['scale_known']['sha256']=e.metrics.digest(a['events']['scale_known'])
    levels=[0,.5,.9,.95,.99,1]
    result=e.review_conditional_direction_outputs(**a,path_summary_quantiles=levels,h1_path_by_causal_strata=True)
    model=result['models'][name];strata=model['H1_path_by_causal_strata']
    assert {k:v['issues']for k,v in strata.items()}=={'below_half':2,'half_through_one':7,'unavailable':1,'empty':0}
    high=strata['half_through_one']
    assert high['all_issue_sign_counts']=={'UP':2,'DOWN':2,'tie_unresolved':2,'prediction_unavailable':1}
    assert model['causal_strata']['half_through_one']['known_side']==3
    for label in ('issued_sign','opposite_issued_sign','always_UP_same_issues','always_DOWN_same_issues'):
        bps=high['path_outcomes'][label]['bps'];atr=high['path_outcomes'][label]['atr']
        assert bps['issued_non_tie_issues']==4 and bps['path_observed']==3
        assert bps['path_unknown_or_scale_unavailable']==1 and bps['terminal_observed']==3
        assert atr['path_observed']==2 and atr['path_unknown_or_scale_unavailable']==2
        weighted=high['descriptive_path_weighting'][label]['bps']
        assert weighted['known_first_cause_issues']==2 and weighted['unknown_side_or_no_event_issues']==2
        assert weighted['same_known_path_cohort']['issues']==2 < bps['path_observed']
        assert [q['probability']for q in bps['pre_mfe_mae_upper']['quantiles']]==levels
    empty=strata['empty']['path_outcomes']['issued_sign']['bps']
    assert empty['path_observed']==0 and empty['mfe']['mean']is None
    assert all(q['value']is None for q in empty['mfe']['quantiles'])
    assert sum(s['path_outcomes']['issued_sign']['bps']['path_observed']for s in strata.values())==model['all_issue_path_outcomes']['H1']['issued_sign']['bps']['path_observed']
    assert 'never a causal filter' in high['scope']
    json.dumps(result,allow_nan=False)


def test_h1_stratum_weighting_recomputes_groups_and_compares_identical_subcohorts():
    a=native_conditional_direction_fixture();name=a['model_names'][0];tick=e.TICK_NS
    lo=int(a['targets']['issue_ns'][0]+7*tick)
    for key,value in [('first_hit_interval_lower_ns',lo),('first_hit_interval_upper_ns',lo+tick),
                      ('first_observed_hit_source_row',107),('event_available_ns',lo+tick)]:
        field='path_event_'+key;a['events'][field][0,2,0,3]=value
        a['event_certificate']['array_headers'][field]['sha256']=e.metrics.digest(a['events'][field])
    a['targets']['event_available_ns'][0,0]=lo+tick
    a['target_certificate']['array_headers']['event_available_ns']['sha256']=e.metrics.digest(a['targets']['event_available_ns'])
    rows=[0,1,5,6,7];which=np.where(a['predictions'][name]['conditional_side_logits'][:,0]>0,0,1)
    for field,values in [('pre_mfe_mae_lower_bps',[0.,2.,10.,14.,18.]),
                         ('pre_mfe_mae_upper_bps',[1.,3.,11.,15.,19.])]:
        a['events'][field][rows,2,which[rows]]=values
        a['event_certificate']['array_headers'][field]['sha256']=e.metrics.digest(a['events'][field])
    take=np.zeros(10,bool);take[[0,1,4,5,6]]=True
    a['causal_strata']={'declared_band':take,'other':~take}
    a['causal_strata_metadata']={'scope':'synthetic fixed supplied masks, no selected issue'}
    model=e.review_conditional_direction_outputs(**a,path_summary_quantiles=[0,.5,.9,.95,.99,1],
        h1_path_by_causal_strata=True)['models'][name]
    report=model['H1_path_by_causal_strata']['declared_band']
    weighted=report['descriptive_path_weighting']['issued_sign']['bps']
    full=weighted['same_known_path_cohort'];attached=weighted['same_associated_path_cohort']
    assert full['issues']==4 and full['unique_first_hit_rows']==3
    assert attached['issues']==3 and attached['associated_episodes']==2
    assert weighted['known_path_unassociated_issues']==1
    assert full['unweighted']['pre_mfe_mae_lower']['mean']==pytest.approx(6.5)
    assert full['equal_group']['pre_mfe_mae_lower']['mean']==pytest.approx(14/3)
    assert attached['unweighted']['pre_mfe_mae_lower']['mean']==pytest.approx(26/3)
    assert attached['equal_group']['pre_mfe_mae_lower']['mean']==pytest.approx(7.)
    # Group sizes1and2 inside this stratum, not1and3 from the global cohort.
    assert attached['equal_group']['pre_mfe_mae_lower']['mean']!=model['H1_descriptive_path_weighting']['references']['issued_sign']['bps']['same_associated_path_cohort']['equal_group']['pre_mfe_mae_lower']['mean']
    assert [q['value']for q in attached['unweighted']['pre_mfe_mae_lower']['quantiles']]==[2.,10.,14.,14.,14.,14.]
    assert [q['value']for q in attached['equal_group']['pre_mfe_mae_lower']['quantiles']]==[2.,2.,14.,14.,14.,14.]
    for lane in report['path_outcomes']:
        assert report['path_outcomes'][lane]['bps']['path_observed']==5
        group=report['descriptive_path_weighting'][lane]['bps']
        assert group['same_known_path_cohort']['issues']==4
        assert group['same_associated_path_cohort']['issues']==3


@pytest.mark.parametrize('missing',['request_bool','strata','quantiles','provenance'])
def test_h1_path_strata_requires_explicit_declared_request(missing):
    a=native_conditional_direction_fixture()
    a.update(causal_strata={'all':np.ones(10,bool)},causal_strata_metadata={'scope':'synthetic'})
    kwargs={'h1_path_by_causal_strata':True,'path_summary_quantiles':[0,.5,.9,.95,.99,1]}
    if missing=='request_bool':kwargs['h1_path_by_causal_strata']=1
    elif missing=='strata':a['causal_strata']={}
    elif missing=='quantiles':kwargs['path_summary_quantiles']=None
    else:a['causal_strata_metadata']=None
    with pytest.raises(ValueError):e.review_conditional_direction_outputs(**a,**kwargs)


def test_h1_strata_all_mask_matches_global_paths_and_default_output_is_unchanged():
    a=native_conditional_direction_fixture();levels=[0,.5,.9,.95,.99,1]
    original=e.review_conditional_direction_outputs(**a,path_summary_quantiles=levels)
    explicit=e.review_conditional_direction_outputs(**a,path_summary_quantiles=levels,h1_path_by_causal_strata=False)
    assert original==explicit
    a.update(causal_strata={'all':np.ones(10,bool)},causal_strata_metadata={'scope':'synthetic full issue axis'})
    result=e.review_conditional_direction_outputs(**a,path_summary_quantiles=levels,h1_path_by_causal_strata=True)
    model=result['models'][a['model_names'][0]];stratum=model['H1_path_by_causal_strata']['all']
    for lane,units in stratum['path_outcomes'].items():
        for unit,out in units.items():
            whole=model['all_issue_path_outcomes']['H1'][lane][unit]
            assert out=={k:v for k,v in whole.items()if k!='per_UTC_month'}
    assert stratum['descriptive_path_weighting']==model['H1_descriptive_path_weighting']['references']


def paired_h1_mean_fixture():
    a = conditional_direction_fixture(); n = a['max_rows']; events = a['events']; cert = a['event_certificate']
    names = [name for tf in e.TIMEFRAMES for name in ('terminal.' + tf + '.ATR', *(
        field + '.' + tf + '.' + side + '.ATR' for side in ('UP', 'DOWN')
        for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')))]
    indices = [names.index(name) for name in e.H1_PAIRED_MEAN_NAMES]
    raw = np.zeros((n, 35), np.float64); valid = np.ones((n, 35), bool)
    d_mfe = np.array([2., -2., 0., 2., -2., 1., -1., 2., 0., np.nan])
    d_upper = np.array([-1., 1., -1., -1., -1., 0., 2., -2., 0., np.nan])
    six = np.column_stack((3 + d_mfe / 2, np.full(n, .25), 2 + d_upper / 2,
        3 - d_mfe / 2, np.full(n, .25), 2 - d_upper / 2))
    six[9] = np.nan; raw[:, indices] = six; valid[9, indices] = False
    actual_delta = np.array([1., -1., 0., 0., -2., 2., -2., 1., 0., 0.])
    known = events['path_observed'][:, 2] & events['scale_known'][:, 2]
    for side in (0, 1):
        events['mfe_atr'][known, 2, side] = (4 + actual_delta / 2 * (1 if side == 0 else -1))[known]
        events['pre_mfe_mae_lower_atr'][known, 2, side] = .25
        events['pre_mfe_mae_upper_atr'][known, 2, side] = 1.5
    events['regression'] = np.full((n, 35), np.nan, np.float64)
    events['regression_mask'] = np.zeros((n, 35), bool)
    truth = np.column_stack([events[field + '_atr'][:, 2, side] for side in (0, 1)
        for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')])
    events['regression'][:, indices] = truth
    events['regression_mask'][:, indices] = known[:, None]
    cert['lower_ns'] = int(events['issue_ns'][0]); cert['target_contract_sha256'] = '1' * 64
    def headers(packet):
        return {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': e.metrics.digest(v)} for k, v in packet.items()}
    cert['array_headers'] = headers(events)
    pred = {'issue_ns': events['issue_ns'].copy(), 'source_rows': events['source_rows'].copy(),
        'regression': raw, 'regression_prediction_valid': valid}
    pop = {k: cert[k] for k in ('rows', 'lower_ns', 'upper_ns')}
    pop.update({k + '_sha256': e.metrics.digest(pred[k]) for k in ('issue_ns', 'source_rows')})
    means = dict(zip(e.H1_PAIRED_MEAN_NAMES, (2., .25, 1.5, 4., .25, 1.)))
    meta = {'regression_names': names, 'identity': {'fold_id': 'F1', 'fit_stats_sha256': '2' * 64,
        'target_contract_sha256': '1' * 64, 'populations': {'score': pop,
        'fit': {'upper_ns': int(pred['issue_ns'][0] - e.TICK_NS)}}}, 'head_status': {'regression': [
        {'name': name, 'FIT_mean': value, 'FIT_RMS': 1., 'FIT_known': 9, 'FIT_unknown': 1, 'status': 'SUPPORTED'}
        for name, value in means.items()]}}
    args = dict(predictions=pred, prediction_metadata=meta, prediction_array_headers=headers(pred),
        events=events, event_certificate=cert, max_rows=n, provenance={'synthetic_mechanics_only': True},
        fit_reference={'means': means, 'fit_stats_sha256': '2' * 64, 'provenance': {'synthetic_mechanics_only': True}})
    return args, a


def test_paired_h1_mean_hand_oracle_direction_errors_size_reference_and_coverage():
    a, _ = paired_h1_mean_fixture(); before = copy.deepcopy(a)
    strata, r = e.paired_h1_mean_diagnostic(**a)
    assert tuple(strata) == e.PAIRED_MEAN_STRATA
    assert [np.flatnonzero(strata[k]).tolist() for k in strata] == [[0, 3, 7], [1, 6], [2, 4, 5, 8], [9]]
    assert np.array_equal(np.sum(list(strata.values()), axis=0), np.ones(10))
    assert r['true_six_coordinate_known'] == 9 and r['true_six_coordinate_UNKNOWN'] == 1
    assert r['pair_evaluation_known_valid'] == 8 and r['resolved_preference_full_axis_fraction'] == .5
    assert r['unresolved_exact_MFE_or_upper_MAE_difference_tie'] == 3
    assert r['unresolved_strict_vector_disagreement'] == 1
    assert r['strata']['preference_UP']['true_fullpath_UNKNOWN'] == 1
    p = r['pair_evaluation']['mfe']
    assert p['prediction_MSE'] == .625 and p['prediction_absolute_error_mean'] == .625
    assert p['prediction_bias'] == .125
    assert p['Pearson_correlation'] == pytest.approx(14 / math.sqrt(18 * (15 - 1 / 8)))
    assert p['true_difference_sign_ranking_AUC'] == 1. and p['true_difference_zero_excluded_from_AUC'] == 2
    assert p['frozen_FIT_mean_pair_reference']['prediction_MSE'] == 43 / 8
    assert p['frozen_FIT_mean_pair_reference']['true_difference_sign_ranking_AUC'] == .5
    assert p['model_minus_frozen_FIT_mean_prediction_MSE'] == -4.75
    common = p['common_size_half_sum']
    assert common['prediction_MSE'] == 1. and common['Pearson_correlation'] is None
    assert common['model_minus_frozen_FIT_mean_prediction_MSE'] == 0.
    assert r['pair_evaluation']['pre_mfe_mae_upper']['true_difference_sign_ranking_AUC'] is None
    assert r['chosen_direction_reference'] == {'preference_UP': 'always_UP_same_issues', 'preference_DOWN': 'always_DOWN_same_issues'}
    assert r['frozen_FIT_mean_preference'] == 'DOWN'
    for key, value in a['predictions'].items():
        assert np.array_equal(value, before['predictions'][key], equal_nan=True)
    assert json.dumps(r, allow_nan=False)


def test_paired_h1_mean_strata_reuse_genuine_path_and_episode_readout_without_logits_alias():
    args, conditional = paired_h1_mean_fixture()
    strata, r = e.paired_h1_mean_diagnostic(**args)
    out = e.review_conditional_direction_outputs(**conditional, causal_strata=strata,
        causal_strata_metadata={'primary_paired_mean': r}, path_summary_quantiles=[0, .5, .9, .95, .99, 1],
        h1_path_by_causal_strata=True)
    for model in e.CONDITIONAL_DIRECTION_CONTROLS:
        reports = out['models'][model]['H1_path_by_causal_strata']
        for key, chosen in r['chosen_direction_reference'].items():
            expected = 2
            pop = reports[key]['path_outcomes'][chosen]['atr']
            assert pop['path_observed'] == expected
            weighted = reports[key]['descriptive_path_weighting'][chosen]['atr']
            assert weighted['same_known_path_cohort']['issues'] == expected
            assert weighted['same_associated_path_cohort']['issues'] == expected
        assert reports['preference_UP']['issues'] == 3
        assert reports['preference_UP']['path_outcomes']['always_UP_same_issues']['atr']['path_unknown_or_scale_unavailable'] == 1
    assert set(out['models']) == set(e.CONDITIONAL_DIRECTION_CONTROLS)


@pytest.mark.parametrize('bad', ['pred_masks', 'truth_masks', 'generic_mask', 'generic_value',
    'raw_f32', 'raw_digest', 'valid_nonfinite', 'fit_mean', 'fit_stats', 'fit_proof', 'population'])
def test_paired_h1_mean_rejects_broken_original_binding_or_six_coordinate_support(bad):
    a, _ = paired_h1_mean_fixture(); pred = a['predictions']; events = a['events']
    indices = [a['prediction_metadata']['regression_names'].index(name) for name in e.H1_PAIRED_MEAN_NAMES]
    if bad == 'pred_masks': pred['regression_prediction_valid'][0, indices[0]] = False
    if bad == 'truth_masks': events['mfe_atr'][0, 2, 0] = np.nan
    if bad == 'generic_mask': events['regression_mask'][0, indices[0]] = False
    if bad == 'generic_value': events['regression'][0, indices[0]] += 1
    if bad == 'raw_f32': pred['regression'] = pred['regression'].astype(np.float32)
    if bad == 'raw_digest': pred['regression'][0, indices[0]] += 1
    if bad == 'valid_nonfinite': pred['regression'][0, indices[0]] = np.nan
    if bad == 'fit_mean': a['fit_reference']['means'][e.H1_PAIRED_MEAN_NAMES[0]] += .1
    if bad == 'fit_stats': a['fit_reference']['fit_stats_sha256'] = '3' * 64
    if bad == 'fit_proof': a['fit_reference']['provenance'] = {}
    if bad == 'population': a['prediction_metadata']['identity']['populations']['score']['issue_ns_sha256'] = '4' * 64
    if bad != 'raw_digest':
        for key, value in pred.items():
            a['prediction_array_headers'][key] = {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': e.metrics.digest(value)}
    for key, value in events.items():
        a['event_certificate']['array_headers'][key] = {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': e.metrics.digest(value)}
    with pytest.raises(ValueError, match='NATIVE_TA_EVIDENCE_'):
        e.paired_h1_mean_diagnostic(**a)


def test_paired_h1_mean_empty_future_support_stays_unknown_without_changing_forecast_strata():
    a, _ = paired_h1_mean_fixture(); expected, _ = e.paired_h1_mean_diagnostic(**a)
    a['fit_reference'] = None
    a['events']['path_observed'][:] = False; a['events']['regression_mask'][:] = False
    a['events']['regression'][:] = np.nan
    for key, value in a['events'].items():
        a['event_certificate']['array_headers'][key] = {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': e.metrics.digest(value)}
    actual, r = e.paired_h1_mean_diagnostic(**a)
    assert all(np.array_equal(actual[key], expected[key]) for key in actual)
    assert r['true_six_coordinate_UNKNOWN'] == 10 and r['pair_evaluation_known_valid'] == 0
    for pair in r['pair_evaluation'].values():
        assert pair['prediction_MSE'] is None and pair['Pearson_correlation'] is None
        assert pair['true_difference_sign_ranking_AUC'] is None
        assert 'frozen_FIT_mean_pair_reference' not in pair
    assert json.dumps(r, allow_nan=False)


# Synthetic supplied-array SCORE evidence only; no original payload is decoded.
def _relative_score_headers(packet):
    return {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': e.metrics.digest(v)} for k, v in packet.items()}


def relative_score_fixture(*, path_route=False):
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from tests.test_native_m5_conditional_direction_v1 import relative_path_data_fixture
    fit = relative_path_data_fixture(); ft, fc = owner.project_relative_path_fit_targets(**fit)
    stats = owner.fit_relative_path_statistics(targets=ft, target_certificate=fc, task_contract=fit['task_contract'])
    task = fit['task_contract']; conditional = None
    if path_route:
        paired, conditional = paired_h1_mean_fixture()
        source = copy.deepcopy(paired['events']); primary = copy.deepcopy(paired['predictions']); metadata = copy.deepcopy(paired['prediction_metadata'])
        cert = {**copy.deepcopy(fit['source_certificate']), 'rows': len(source['issue_ns']),
            'lower_ns': int(source['issue_ns'][0]), 'upper_ns': paired['event_certificate']['upper_ns']}
    else:
        source = copy.deepcopy(fit['source_arrays']); cert = copy.deepcopy(fit['source_certificate'])
        shift = task['fit_cutoff_ns'] - int(source['issue_ns'][0])
        source['issue_ns'] += shift; source['endpoint_ns'] += shift
        cert.update(lower_ns=int(source['issue_ns'][0]), upper_ns=int(source['issue_ns'][-1] + 20 * e.TICK_NS))
        n = len(source['issue_ns']); raw = np.zeros((n, 35), np.float64)
        raw[:, [15, 18]] = 2.; raw[:, [16, 19]] = .25; raw[:, [17, 20]] = 1.
        primary = {'issue_ns': source['issue_ns'].copy(), 'source_rows': source['source_rows'].copy(),
            'regression': raw, 'regression_prediction_valid': np.ones_like(raw, bool)}
        metadata = {'regression_names': fit['source_schema']['regression_names'], 'identity': {'fold_id': 'F1',
            'populations': {'fit': {'upper_ns': task['fit_cutoff_ns']}}}}
    n = len(source['issue_ns']); known = source['path_observed'][:, 2] & source['scale_known'][:, 2]
    source['regression_available_ns'] = np.full((n, 35), -1, np.int64)
    for j in range(15, 21): source['regression_available_ns'][:, j] = np.where(known, source['endpoint_ns'][:, 2], -1)
    cert.update(population_role='SCORE', arrays={'path': '/synthetic/SCORE.npz', 'sha256': '4' * 64},
        issue_ns_sha256=e.metrics.digest(source['issue_ns']), source_rows_sha256=e.metrics.digest(source['source_rows']),
        array_headers=_relative_score_headers(source))
    metadata['identity'].update(target_contract_sha256=fit['source_schema']['contract_sha256'])
    metadata['identity']['populations']['score'] = {k: cert[k] for k in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')}
    projection = dict(source_arrays=source, source_certificate=cert,
        source_certificate_ref={'path': '/synthetic/SCORE_CERT.json', 'sha256': '5' * 64},
        source_schema=fit['source_schema'], source_schema_ref=task['source_schema'], fit_task_contract=task,
        fit_target_certificate=fc, fit_statistics=stats, max_rows=n, expected_known_rows=int(known.sum()))
    targets, score_cert = e.project_relative_path_score_targets(**projection)
    own = (primary['regression'][:, [15, 17]] - primary['regression'][:, [18, 20]]).astype(np.float32) if path_route else np.array(
        [[1., -1.], [-1., 1.], [0., -1.], [1., 1.], [np.nan, np.nan]], np.float32)
    valid = np.isfinite(own)
    predictions = {'issue_ns': source['issue_ns'].copy(), 'source_rows': source['source_rows'].copy(),
        'relative_path_mean_atr': own, 'relative_path_prediction_valid': valid}
    spec = e._seal({'schema_version': owner.RELATIVE_PATH_MODEL_SCHEMA, 'model_function': 'native_relative_path_mean',
        'task_contract_sha256': task['contract_sha256'], 'target_certificate_sha256': fc['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'], 'target_names': list(owner.RELATIVE_PATH_TARGET_NAMES),
        'target_unit': task['target_unit'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'fit_mean_atr_float64': [x['FIT_mean'] for x in stats['target_statistics']],
        'fit_rms_atr_float64': [x['FIT_RMS'] for x in stats['target_statistics']]})
    review = dict(predictions=predictions, prediction_array_headers=_relative_score_headers(predictions), model_contract=spec,
        targets=targets, target_certificate=score_cert, fit_task_contract=task, fit_target_certificate=fc,
        fit_statistics=stats, primary_predictions=primary, primary_prediction_metadata=metadata,
        primary_prediction_array_headers=_relative_score_headers(primary), max_rows=n, provenance={'synthetic_mechanics_only': True})
    return projection, review, conditional


def test_relative_score_projection_preserves_full_axis_own_frozen_statistics_and_hand_targets(monkeypatch):
    from gx1.models import native_m5_conditional_direction_v1 as owner
    projection, review, _ = relative_score_fixture(); before = copy.deepcopy(projection)
    def forbidden(*a, **kw): raise AssertionError('NO_IO_MODEL_OR_STATISTICS_FIT')
    monkeypatch.setattr(np, 'load', forbidden); monkeypatch.setattr(owner, 'fit_relative_path_statistics', forbidden)
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', forbidden)
    target, cert = e.project_relative_path_score_targets(**projection)
    assert set(target) == set(owner.RELATIVE_PATH_TARGET_KEYS)
    np.testing.assert_array_equal(target['contrast_atr'][:3], [[1., -2.], [-1., 1.], [3., 0.]])
    assert np.isnan(target['contrast_atr'][3:]).all() and not target['contrast_mask'][3:].any()
    assert (target['contrast_available_ns'][3:] == -1).all()
    assert cert['population_role'] == 'SCORE' and (cert['rows'], cert['known_rows'], cert['unknown_rows']) == (5, 3, 2)
    assert cert['fit_task_contract_sha256'] == projection['fit_task_contract']['contract_sha256']
    assert cert['fit_statistics_sha256'] == projection['fit_statistics']['contract_sha256']
    assert cert['target_statistics_fits'] == cert['NN_forwards'] == cert['model_constructions'] == cert['optimizer_updates'] == 0
    for key, a in projection['source_arrays'].items(): np.testing.assert_array_equal(a, before['source_arrays'][key])
    for key in ('fit_task_contract', 'fit_target_certificate', 'fit_statistics'): assert projection[key] == before[key]
    assert e._sha({k: v for k, v in cert.items() if k != 'contract_sha256'}) == cert['contract_sha256']


@pytest.mark.parametrize('bad', ['FIT', 'M1', 'TEST', 'schema_ref', 'coordinate', 'generic_value', 'generic_mask',
    'availability', 'partial_six_mask', 'negative_raw_MAE', 'immature', 'cutoff_equal', 'off_grid', 'duplicate_source_row',
    'raw_f32', 'header_digest', 'wrong_known_count', 'row_bound', 'FIT_overlap'])
def test_relative_score_projection_rejects_wrong_original_identity_or_six_coordinate_semantics(bad):
    a, _, _ = relative_score_fixture(); source, cert = a['source_arrays'], a['source_certificate']
    if bad == 'FIT': cert['population_role'] = 'FIT'
    if bad == 'M1': cert['M1_used'] = True
    if bad == 'TEST': cert['TEST_rows'] = 1
    if bad == 'schema_ref': a['source_schema_ref'] = {'path': '/other/SCHEMA.json', 'sha256': '6' * 64}
    if bad == 'coordinate':
        a['source_schema']['regression'][15]['index'] = [2, 1]
        a['source_schema'] = e._seal({k: v for k, v in a['source_schema'].items() if k != 'contract_sha256'})
    if bad == 'generic_value': source['regression'][0, 15] += 1
    if bad == 'generic_mask': source['regression_mask'][0, 15] = False
    if bad == 'availability': source['regression_available_ns'][0, 15] -= e.TICK_NS
    if bad == 'partial_six_mask': source['mfe_atr'][0, 2, 0] = np.nan
    if bad == 'negative_raw_MAE': source['pre_mfe_mae_lower_atr'][0, 2, 0] = -.1
    if bad == 'immature': source['path_mature'][0, 2] = False
    if bad == 'cutoff_equal': cert['upper_ns'] = int(source['endpoint_ns'][2, 2])
    if bad == 'off_grid': source['issue_ns'][0] += 1
    if bad == 'duplicate_source_row': source['source_rows'][1] = source['source_rows'][0]
    if bad == 'raw_f32': source['mfe_atr'] = source['mfe_atr'].astype(np.float32)
    if bad == 'header_digest': source['mfe_atr'][0, 2, 0] += 1
    if bad == 'wrong_known_count': a['expected_known_rows'] = 2
    if bad == 'row_bound': a['max_rows'] = 4
    if bad == 'FIT_overlap': cert['lower_ns'] = a['fit_task_contract']['fit_cutoff_ns'] - e.TICK_NS
    if bad != 'header_digest':
        cert['array_headers'] = _relative_score_headers(source)
        cert['issue_ns_sha256'] = e.metrics.digest(source['issue_ns']); cert['source_rows_sha256'] = e.metrics.digest(source['source_rows'])
    with pytest.raises(ValueError): e.project_relative_path_score_targets(**a)


def test_relative_score_proper_hand_oracle_four_causal_cohorts_and_no_second_primary_rms():
    _, a, _ = relative_score_fixture(); strata, report = e.review_relative_path_mean_outputs(**a)
    assert tuple(strata) == e.PAIRED_MEAN_STRATA
    assert [np.flatnonzero(v).tolist() for v in strata.values()] == [[0], [1], [2, 3], [4]]
    np.testing.assert_array_equal(np.sum(list(strata.values()), axis=0), np.ones(5))
    assert report['strata']['valid_unresolved_tie_or_disagreement']['true_fullpath_UNKNOWN'] == 1
    assert report['common_proper_known_valid'] == 3 and report['unknown_targets'] == 2
    proper = report['proper_comparison']; own = proper['native_relative_path_mean']['targets']
    assert own['D_MFE']['prediction_MSE'] == 3. and own['D_upperMAE']['prediction_MSE'] == pytest.approx(2 / 3)
    assert proper['native_relative_path_mean']['equal_mean_normalized_MSE'] == pytest.approx((9 / 11 + 2 / 5) / 2)
    assert proper['frozen_original_primary_contrast']['equal_mean_normalized_MSE'] == pytest.approx(1.)
    assert proper['frozen_own_TRAIN_mean']['targets']['D_MFE']['prediction_MSE'] == pytest.approx(8 / 3)
    assert proper['frozen_own_TRAIN_mean']['targets']['D_upperMAE']['prediction_MSE'] == pytest.approx(14 / 9)
    assert own['D_upperMAE']['true_difference_zero_excluded_from_AUC'] == 1
    assert report['chosen_direction_reference'] == {'preference_UP': 'always_UP_same_issues', 'preference_DOWN': 'always_DOWN_same_issues'}
    assert report['primary_units'] == 'original_ATR_export_already_RMS_restored_no_second_scaling'
    assert report['target_statistics_fits'] == report['model_fits'] == report['NN_forwards'] == 0
    assert json.dumps(report, allow_nan=False)


def test_relative_score_uses_identical_support_for_native_primary_and_own_mean():
    _, a, _ = relative_score_fixture()
    a['primary_predictions']['regression_prediction_valid'][2, 15:21] = False
    a['primary_predictions']['regression'][2, 15:21] = np.nan
    a['primary_prediction_array_headers'] = _relative_score_headers(a['primary_predictions'])
    _, report = e.review_relative_path_mean_outputs(**a)
    assert report['common_proper_known_valid'] == 2
    for model in report['proper_comparison'].values():
        assert all(target['count'] == 2 for target in model['targets'].values())


def test_relative_score_all_future_targets_unknown_keeps_forecast_only_cohorts():
    projection, a, _ = relative_score_fixture(); expected, _ = e.review_relative_path_mean_outputs(**a)
    source = projection['source_arrays']; source['path_observed'][:, 2] = False
    source['regression'][:, 15:21] = np.nan; source['regression_mask'][:, 15:21] = False
    source['regression_available_ns'][:, 15:21] = -1
    projection['source_certificate']['array_headers'] = _relative_score_headers(source); projection['expected_known_rows'] = 0
    a['targets'], a['target_certificate'] = e.project_relative_path_score_targets(**projection)
    actual, report = e.review_relative_path_mean_outputs(**a)
    assert all(np.array_equal(expected[k], actual[k]) for k in expected)
    assert report['common_proper_known_valid'] == 0 and report['unknown_targets'] == 5
    assert all(v['equal_mean_normalized_MSE'] is None for v in report['proper_comparison'].values())


@pytest.mark.parametrize('bad', ['own_dtype', 'own_partial_valid', 'own_valid_nonfinite', 'own_axis', 'own_digest',
    'primary_dtype', 'primary_partial_valid', 'primary_identity', 'primary_digest', 'target_unit', 'own_rms', 'statistics_hash'])
def test_relative_score_proper_report_rejects_wrong_identity_or_forecasts(bad):
    _, a, _ = relative_score_fixture()
    if bad == 'own_dtype': a['predictions']['relative_path_mean_atr'] = a['predictions']['relative_path_mean_atr'].astype(np.float64)
    if bad == 'own_partial_valid': a['predictions']['relative_path_prediction_valid'][0, 1] = False
    if bad == 'own_valid_nonfinite': a['predictions']['relative_path_mean_atr'][0, 0] = np.nan
    if bad == 'own_axis': a['predictions']['source_rows'][0] += 1
    if bad == 'own_digest': a['predictions']['relative_path_mean_atr'][0, 0] += 1
    if bad == 'primary_dtype': a['primary_predictions']['regression'] = a['primary_predictions']['regression'].astype(np.float32)
    if bad == 'primary_partial_valid': a['primary_predictions']['regression_prediction_valid'][0, 15] = False
    if bad == 'primary_identity': a['primary_prediction_metadata']['identity']['target_contract_sha256'] = '7' * 64
    if bad == 'primary_digest': a['primary_predictions']['regression'][0, 15] += 1
    if bad == 'target_unit':
        a['target_certificate']['target_unit'] = 'bps'
        a['target_certificate'] = e._seal({k: v for k, v in a['target_certificate'].items() if k != 'contract_sha256'})
    if bad == 'own_rms':
        a['model_contract']['fit_rms_atr_float64'][0] *= 2
        a['model_contract'] = e._seal({k: v for k, v in a['model_contract'].items() if k != 'contract_sha256'})
    if bad == 'statistics_hash': a['fit_statistics']['target_statistics'][0]['FIT_RMS'] *= 2
    if bad not in ('own_digest', 'primary_digest'):
        a['prediction_array_headers'] = _relative_score_headers(a['predictions'])
        a['primary_prediction_array_headers'] = _relative_score_headers(a['primary_predictions'])
    with pytest.raises(ValueError): e.review_relative_path_mean_outputs(**a)


def test_relative_score_four_cohorts_reuse_six_genuine_path_comparators_and_unknowns():
    _, a, conditional = relative_score_fixture(path_route=True)
    strata, report = e.review_relative_path_mean_outputs(**a)
    name = 'native_full_direction'; packet = copy.deepcopy(conditional['predictions']['tcn'])
    packet['conditional_side_logits'] = packet['conditional_side_logits'].astype(np.float32)
    meta = copy.deepcopy(conditional['prediction_metadata']['tcn']); meta['array_headers'] = _relative_score_headers(packet)
    conditional['predictions'][name] = packet; conditional['prediction_metadata'][name] = meta
    conditional['fit_aggregates'][name] = {'synthetic_only': True}
    conditional['model_names'] = (name, *e.CONDITIONAL_DIRECTION_CONTROLS)
    result = e.review_conditional_direction_outputs(**conditional, causal_strata=strata,
        causal_strata_metadata={'own_relative_mean': report}, path_summary_quantiles=[0, .5, .9, .95, .99, 1],
        h1_path_by_causal_strata=True)
    assert len(result['models']) == 6 and 'native_relative_path_mean' not in result['models']
    for model in result['models'].values():
        cohorts = model['H1_path_by_causal_strata']
        for key, reference in report['chosen_direction_reference'].items():
            assert cohorts[key]['issues'] == int(strata[key].sum())
            assert cohorts[key]['path_outcomes'][reference]['atr']['path_observed'] == 2
            assert cohorts[key]['descriptive_path_weighting'][reference]['atr']['same_known_path_cohort']['issues'] == 2
        assert cohorts['preference_UP']['path_outcomes']['always_UP_same_issues']['atr']['path_unknown_or_scale_unavailable'] == 1



def relative_fit_decomposition_fixture():
    from gx1.models import native_m5_conditional_direction_v1 as owner
    from tests.test_native_m5_conditional_direction_v1 import relative_path_data_fixture
    source = relative_path_data_fixture(); target, cert = owner.project_relative_path_fit_targets(**source)
    stats = owner.fit_relative_path_statistics(targets=target, target_certificate=cert, task_contract=source['task_contract'])
    issue, rows = target['issue_ns'], target['source_rows']; known = target['contrast_mask'][:, 0]
    predictions = {}
    for name, raw in [('FIT_PASS001', [[2., 0.], [0., 1.], [4., -1.], [10., 20.], [30., 40.]]),
                      ('FIT_PASS002', [[1., .5], [1., .5], [1., .5], [10., 20.], [30., 40.]])]:
        predictions[name] = {'issue_ns': issue.copy(), 'source_rows': rows.copy(),
            'relative_path_mean_atr': np.asarray(raw, np.float32), 'relative_path_prediction_valid': np.ones((5, 2), bool)}
    rms2 = np.array([s['FIT_RMS'] for s in stats['target_statistics']], np.float64) ** 2
    def report(raw):
        normalized = raw / rms2
        return {'known_counts': [3, 3], 'raw_ATR_MSE_per_target': raw.tolist(),
            'normalized_MSE_per_target': normalized.tolist(), 'equal_mean_normalized_MSE': float(normalized.mean())}
    reports = {name: report(np.mean((packet['relative_path_mean_atr'][known].astype(np.float64) - target['contrast_atr'][known]) ** 2, axis=0))
               for name, packet in predictions.items()}
    encoded = np.array([s['FIT_mean'] for s in stats['target_statistics']], np.float32).astype(np.float64)
    initial = report(np.mean((target['contrast_atr'][known] - encoded) ** 2, axis=0))
    initial['target_names'] = list(owner.RELATIVE_PATH_TARGET_NAMES)
    return dict(targets=target, target_certificate=cert, fit_task_contract=source['task_contract'], fit_statistics=stats,
        predictions_by_pass=predictions, prediction_headers_by_pass={k: _relative_score_headers(v) for k, v in predictions.items()},
        reported_fit_metrics=reports, initial_metrics=initial, max_rows=5, provenance={'synthetic_mechanics_only': True})


def test_relative_fit_decomposition_direct_centered_hand_oracle_and_F32_initial_anchor():
    a = relative_fit_decomposition_fixture(); r = e.relative_path_fit_error_decomposition(**a)
    assert r['population_role'] == 'FIT' and (r['full_rows'], r['known_rows'], r['unknown_rows']) == (5, 3, 2)
    first = r['passes']['FIT_PASS001']['targets']; mfe, upper = first['D_MFE'], first['D_upperMAE']
    assert mfe['prediction_mean'] == 2. and mfe['raw_MSE'] == 1. and mfe['bias_squared'] == 1.
    assert mfe['prediction_centered_variance'] == pytest.approx(8 / 3)
    assert mfe['direct_centered_covariance'] == pytest.approx(8 / 3)
    assert mfe['delta_MSE_vs_frozen_F64_mean'] == pytest.approx(-5 / 3)
    assert mfe['decomposition_bias2_plus_Varp_minus_2Cov'] == pytest.approx(-5 / 3)
    assert mfe['Pearson_correlation'] == pytest.approx(1.)
    assert upper['prediction_mean'] == 0. and upper['bias_squared'] == pytest.approx(1 / 9)
    assert upper['prediction_centered_variance'] == pytest.approx(2 / 3)
    assert upper['direct_centered_covariance'] == pytest.approx(1 / 3)
    assert upper['raw_MSE'] == pytest.approx(5 / 3) and upper['delta_MSE_vs_frozen_F64_mean'] == pytest.approx(1 / 9)
    moment = r['target_moments']['D_upperMAE']; expected = (float(np.float32(-1 / 3)) - (-1 / 3)) ** 2
    assert moment['INITIAL_F32_encoding_bias_squared'] == expected and expected > 0
    assert moment['INITIAL_F32_encoded_mean'] == float(np.float32(-1 / 3))
    assert all(c['within_bound'] and abs(c['residual']) <= c['absolute_roundoff_bound'] for p in r['passes'].values()
               for t in p['targets'].values() for c in t['checks'].values())
    assert r['F64_roundoff']['unit_roundoff'] == np.finfo(np.float64).eps / 2
    assert r['F64_roundoff']['scalar_operation_upper_bound'] == 32 * 3 + 64
    assert r['target_statistics_fits'] == r['fitted_transformations'] == r['new_forecast_constructions'] == 0
    assert r['NN_forwards'] == r['SCORE_rows'] == r['TEST_rows'] == 0
    assert json.dumps(r, allow_nan=False)


def test_relative_fit_decomposition_exact_constant_output_is_descriptive_not_thresholded():
    r = e.relative_path_fit_error_decomposition(**relative_fit_decomposition_fixture())
    second = r['passes']['FIT_PASS002']['targets']
    for t in second.values():
        assert t['prediction_constant_exact'] is True and t['prediction_centered_variance'] == 0
        assert t['prediction_to_target_std_ratio'] == 0 and t['direct_centered_covariance'] == 0
        assert t['covariance_benefit_2Cov'] == 0 and t['Pearson_correlation'] is None
    assert second['D_upperMAE']['bias_squared'] == pytest.approx(25 / 36)
    assert second['D_upperMAE']['delta_MSE_vs_frozen_F64_mean'] == pytest.approx(25 / 36)
    assert second['D_upperMAE']['raw_MSE'] == pytest.approx(9 / 4)


def test_relative_fit_decomposition_no_io_refit_model_or_input_mutation(monkeypatch):
    from gx1.models import native_m5_conditional_direction_v1 as owner
    a = relative_fit_decomposition_fixture(); before = copy.deepcopy(a)
    def forbidden(*args, **kwargs): raise AssertionError('NO_IO_REFIT_MODEL_IN_CACHED_FIT_DIAGNOSIS')
    monkeypatch.setattr(np, 'load', forbidden); monkeypatch.setattr(owner, 'fit_relative_path_statistics', forbidden)
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', forbidden)
    e.relative_path_fit_error_decomposition(**a)
    for key, value in a['targets'].items(): np.testing.assert_array_equal(value, before['targets'][key])
    for name, packet in a['predictions_by_pass'].items():
        for key, value in packet.items(): np.testing.assert_array_equal(value, before['predictions_by_pass'][name][key])
    for key in ('target_certificate', 'fit_task_contract', 'fit_statistics', 'reported_fit_metrics', 'initial_metrics'):
        assert a[key] == before[key]


def test_relative_fit_decomposition_unknown_truth_is_excluded_before_arithmetic():
    a = relative_fit_decomposition_fixture(); before = e.relative_path_fit_error_decomposition(**a)
    assert np.isnan(a['targets']['contrast_atr'][3:]).all()
    for name, packet in a['predictions_by_pass'].items():
        packet['relative_path_mean_atr'][3:] = [[1e6, -1e6], [-1e6, 1e6]]
        a['prediction_headers_by_pass'][name] = _relative_score_headers(packet)
    after = e.relative_path_fit_error_decomposition(**a)
    assert before['passes'] == after['passes'] and before['target_moments'] == after['target_moments']


def test_relative_fit_decomposition_accepts_reported_one_ULP_roundoff_only():
    a = relative_fit_decomposition_fixture()
    v = a['reported_fit_metrics']['FIT_PASS001']['raw_ATR_MSE_per_target'][0]
    a['reported_fit_metrics']['FIT_PASS001']['raw_ATR_MSE_per_target'][0] = float(np.nextafter(v, np.inf))
    r = e.relative_path_fit_error_decomposition(**a)
    c = r['passes']['FIT_PASS001']['targets']['D_MFE']['checks']['reported_raw_MSE']
    assert c['residual'] != 0 and abs(c['residual']) <= c['absolute_roundoff_bound']


@pytest.mark.parametrize('bad', ['SCORE_population', 'target_digest', 'unknown_payload', 'known_nan', 'sampler_relabel',
    'mean_changed', 'RMS_changed', 'pass_name', 'prediction_axis', 'partial_forecast', 'prediction_f64', 'nonfinite_prediction',
    'dropped_rows', 'reported_raw', 'reported_normalized', 'INITIAL_raw', 'INITIAL_normalized', 'nonfinite_report', 'provenance'])
def test_relative_fit_decomposition_rejects_broken_population_statistics_or_reported_error(bad):
    a = relative_fit_decomposition_fixture()
    if bad == 'SCORE_population': a['target_certificate']['population_role'] = 'SCORE'
    if bad == 'target_digest': a['targets']['contrast_atr'][0, 0] += 1
    if bad == 'unknown_payload': a['targets']['contrast_atr'][3, 0] = 0.
    if bad == 'known_nan': a['targets']['contrast_atr'][0, 0] = np.nan
    if bad == 'sampler_relabel':
        a['targets']['contrast_mask'][3] = True; a['targets']['contrast_atr'][3] = 0.
        a['targets']['contrast_available_ns'][3] = a['targets']['issue_ns'][3] + 12 * e.TICK_NS
    if bad in ('unknown_payload', 'known_nan', 'sampler_relabel'):
        cert = a['target_certificate']; cert['array_headers'] = _relative_score_headers(a['targets'])
        a['target_certificate'] = e._seal({k: v for k, v in cert.items() if k != 'contract_sha256'})
        stats = a['fit_statistics']; stats['target_array_headers'] = cert['array_headers']
        stats['target_certificate_sha256'] = a['target_certificate']['contract_sha256']
        a['fit_statistics'] = e._seal({k: v for k, v in stats.items() if k != 'contract_sha256'})
    if bad in ('mean_changed', 'RMS_changed'):
        stats = a['fit_statistics']; key = 'FIT_mean' if bad == 'mean_changed' else 'FIT_RMS'
        stats['target_statistics'][0][key] += .125
        a['fit_statistics'] = e._seal({k: v for k, v in stats.items() if k != 'contract_sha256'})
    if bad == 'pass_name': a['predictions_by_pass']['SCORE'] = a['predictions_by_pass'].pop('FIT_PASS001')
    packet = a['predictions_by_pass'].get('FIT_PASS001')
    if bad == 'prediction_axis': packet['source_rows'][0] += 1
    if bad == 'partial_forecast': packet['relative_path_prediction_valid'][0, 1] = False
    if bad == 'prediction_f64': packet['relative_path_mean_atr'] = packet['relative_path_mean_atr'].astype(np.float64)
    if bad == 'nonfinite_prediction': packet['relative_path_mean_atr'][0, 0] = np.nan
    if bad == 'dropped_rows':
        for key in packet: packet[key] = packet[key][:-1]
    if packet is not None: a['prediction_headers_by_pass']['FIT_PASS001'] = _relative_score_headers(packet)
    if bad == 'reported_raw': a['reported_fit_metrics']['FIT_PASS001']['raw_ATR_MSE_per_target'][0] += .001
    if bad == 'reported_normalized': a['reported_fit_metrics']['FIT_PASS001']['normalized_MSE_per_target'][0] += .001
    if bad == 'INITIAL_raw': a['initial_metrics']['raw_ATR_MSE_per_target'][0] += .001
    if bad == 'INITIAL_normalized': a['initial_metrics']['normalized_MSE_per_target'][0] += .001
    if bad == 'nonfinite_report': a['reported_fit_metrics']['FIT_PASS001']['raw_ATR_MSE_per_target'][0] = float('nan')
    if bad == 'provenance': a['provenance'] = {}
    with pytest.raises(ValueError): e.relative_path_fit_error_decomposition(**a)



def fit_mtf_geometry_fixture():
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    spec = issue_path_contract(); n = 5
    issue = np.arange(n, dtype=np.int64) * e.TICK_NS + 1609459200000000000
    rows = np.arange(100, 100 + n, dtype=np.int64)
    endpoint = issue[:, None] + np.asarray(spec['horizon_minutes'], np.int64)[None] * 60_000_000_000
    a = {'issue_ns': issue, 'source_rows': rows, 'endpoint_ns': endpoint,
        'path_observed': np.ones((n, 5), bool), 'path_mature': np.ones((n, 5), bool), 'scale_known': np.ones((n, 5), bool),
        'regression': np.full((n, 35), np.nan, np.float64), 'regression_mask': np.zeros((n, 35), bool),
        'regression_available_ns': np.full((n, 35), -1, np.int64)}
    a['path_observed'][4] = False; a['scale_known'][4, 4] = False
    fields = ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')
    values = {'mfe': ([3., 1., 2., -1.], [1., 3., 2., 3.]),
        'pre_mfe_mae_lower': ([.5] * 4, [.5] * 4), 'pre_mfe_mae_upper': ([1., 3., 2., 1.], [3., 1., 2., 3.])}
    for field in fields:
        a[field + '_atr'] = np.full((n, 5, 2), np.nan, np.float64)
        for side in (0, 1): a[field + '_atr'][:4, :, side] = np.asarray(values[field][side])[:, None]
    coordinates = []
    for j, tf in enumerate(e.TIMEFRAMES):
        coordinates.append({'name': 'terminal.' + tf + '.ATR', 'field': 'terminal_move_atr',
            'index': [j], 'mask': 'terminal_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
        for side, label in enumerate(('UP', 'DOWN')):
            for field in fields:
                col = len(coordinates)
                coordinates.append({'name': field + '.' + tf + '.' + label + '.ATR', 'field': field + '_atr',
                    'index': [j, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
                a['regression'][:4, col] = a[field + '_atr'][:4, j, side]
                a['regression_mask'][:4, col] = True; a['regression_available_ns'][:4, col] = endpoint[:4, j]
    schema = e._seal({'fold_id': 'F1', 'base_target_contract_sha256': spec['contract_sha256'],
        'timeframes': list(e.TIMEFRAMES), 'side_order': ['UP', 'DOWN'], 'model_input': False,
        'unknown_float': 'NaN_with_false_mask', 'regression': coordinates, 'regression_names': [c['name'] for c in coordinates]})
    refs = {k: {'path': '/synthetic/' + f, 'sha256': h * 64} for k, f, h in
        [('source_arrays', 'FIT.npz', '1'), ('source_certificate', 'FIT_CERT.json', '2'),
         ('source_schema', 'SCHEMA.json', '3'), ('coverage', 'COVERAGE.json', '4')]}
    cert = {'fold_id': 'F1', 'population_role': 'FIT', 'M1_used': False, 'TEST_rows': 0, 'rows': n,
        'lower_ns': int(issue[0]), 'upper_ns': 1640995200000000000, 'arrays': refs['source_arrays'], 'model_schema': refs['source_schema'],
        'target_contract_sha256': schema['contract_sha256'], 'issue_ns_sha256': e.metrics.digest(issue),
        'source_rows_sha256': e.metrics.digest(rows), 'array_headers': _relative_score_headers(a)}
    panel = {tf: {'issue_rows': n, 'path_mature': 5, 'path_observed': 4, 'scale_known': 4 if tf == 'D1' else 5,
        'full_path_unknown': 1, 'full_path_ATR_usable': 4} for tf in e.TIMEFRAMES}
    coverage = {'schema_version': 'gx1_native_m5_price_path_dataset_v1_event_coverage', 'own_fold_populations': {'F1_FIT': {
        'whole_population': panel, 'calendar': {'weekday_UTC_Monday0': {'4': {'D1': {'issue_rows': n, 'full_path_ATR_usable': 4}}}}}}}
    return dict(source_arrays=a, source_certificate=cert, source_schema=schema, coverage=coverage,
        provenance=refs, max_rows=n, path_summary_quantiles=[0, .5, .9, .95, .99, 1])


def test_fit_mtf_geometry_five_timeframe_hand_oracle_signed_MFE_and_hindsight_partition():
    a = fit_mtf_geometry_fixture(); r = e.review_fit_mtf_path_geometry(**a)
    assert r['full_rows'] == 5 and r['timeframes'] == list(e.TIMEFRAMES) and r['population_role'] == 'FIT'
    assert r['source_refs'] == a['provenance'] and r['existing_coverage_pointer'] == ['own_fold_populations', 'F1_FIT', 'whole_population']
    for j, tf in enumerate(e.TIMEFRAMES):
        v = r['per_timeframe'][tf]
        assert (v['known_rows'], v['unknown_rows']) == (4, 1)
        assert v['source_coordinate_columns'] == list(range(j * 7 + 1, j * 7 + 7))
        assert v['unit'] == 'issue_causal_' + tf + '_ATR14'
        assert {k: q['count'] for k, q in v['hindsight_geometry'].items()} == {'UP': 1, 'DOWN': 1, 'tie': 1, 'disagreement': 1, 'UNKNOWN': 1}
        assert sum(q['count'] for q in v['hindsight_geometry'].values()) == 5
        assert v['always_UP']['mfe']['negative_count'] == 1 and v['always_UP']['mfe']['min'] == -1
        assert v['always_UP']['mfe']['mean'] == 1.25 and v['always_DOWN']['mfe']['mean'] == 2.25
        assert v['always_UP']['pre_mfe_mae_upper']['mean'] == 1.75
        assert v['always_UP']['pre_mfe_mae_upper']['quantiles'][2]['value'] == pytest.approx(2.7)
        assert v['always_UP']['pre_mfe_mae_lower']['mean'] == .5
    assert r['D1_existing_coverage_weekday_known_Monday0'] == {'4': 4}
    assert r['per_timeframe']['D1']['nonexclusive_missingness'] == {
        'not_mature': 0, 'not_path_observed': 1, 'scale_unknown': 1, 'any_six_coordinate_nonfinite': 1}
    assert r['target_statistics_fits'] == r['new_target_materializations'] == r['NN_forwards'] == r['SCORE_rows'] == r['TEST_rows'] == 0
    assert json.dumps(r, allow_nan=False)


def test_fit_mtf_geometry_no_payload_io_mutation_or_other_population_access(monkeypatch):
    a = fit_mtf_geometry_fixture(); a['coverage']['own_fold_populations']['F4_SCORE'] = {'must_not_be_used': True}
    before = copy.deepcopy(a)
    monkeypatch.setattr(np, 'load', lambda *args, **kw: pytest.fail('payload IO'))
    r = e.review_fit_mtf_path_geometry(**a)
    assert r['full_rows'] == 5 and 'F4_SCORE' not in r
    for k, v in a['source_arrays'].items(): np.testing.assert_array_equal(v, before['source_arrays'][k])
    for k in ('source_certificate', 'source_schema', 'coverage', 'provenance'): assert a[k] == before[k]


def test_fit_mtf_geometry_empty_known_timeframe_keeps_unknown_and_other_timeframes():
    a = fit_mtf_geometry_fixture(); x = a['source_arrays']; x['path_observed'][:, 0] = False
    for field in ('mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr'): x[field][:, 0] = np.nan
    x['regression'][:, 1:7] = np.nan; x['regression_mask'][:, 1:7] = False; x['regression_available_ns'][:, 1:7] = -1
    a['source_certificate']['array_headers'] = _relative_score_headers(x)
    a['coverage']['own_fold_populations']['F1_FIT']['whole_population']['M5'].update(path_observed=0, full_path_unknown=5, full_path_ATR_usable=0)
    r = e.review_fit_mtf_path_geometry(**a); m5 = r['per_timeframe']['M5']
    assert m5['known_rows'] == 0 and m5['unknown_rows'] == 5
    assert m5['hindsight_geometry']['UNKNOWN']['count'] == 5 and m5['always_UP']['mfe']['mean'] is None
    assert all(q['value'] is None for q in m5['always_UP']['mfe']['quantiles'])
    assert all(r['per_timeframe'][tf]['known_rows'] == 4 for tf in e.TIMEFRAMES[1:])


@pytest.mark.parametrize('bad', ['SCORE', 'M1', 'TEST', 'row_bound', 'endpoint', 'maturity', 'own_cutoff', 'generic_mask',
    'generic_value', 'availability', 'partial_six', 'unknown_payload', 'negative_MAE', 'unordered_MAE', 'direct_f32',
    'source_digest', 'source_axis', 'schema_coordinate', 'schema_base', 'provenance_ref', 'coverage_count',
    'weekday_count', 'quantiles_missing', 'quantiles_boolean', 'quantiles_repeated'])
def test_fit_mtf_geometry_rejects_broken_original_clocks_masks_domains_or_coverage(bad):
    a = fit_mtf_geometry_fixture(); x = a['source_arrays']; cert = a['source_certificate']
    if bad == 'SCORE': cert['population_role'] = 'SCORE'
    if bad == 'M1': cert['M1_used'] = True
    if bad == 'TEST': cert['TEST_rows'] = 1
    if bad == 'row_bound': a['max_rows'] = 4
    if bad == 'endpoint': x['endpoint_ns'][0, 4] += e.TICK_NS
    if bad == 'maturity': x['path_mature'][0, 4] = False
    if bad == 'own_cutoff': cert['upper_ns'] = int(x['endpoint_ns'][0, 2])
    if bad == 'generic_mask': x['regression_mask'][0, 29] = False
    if bad == 'generic_value': x['regression'][0, 29] += 1
    if bad == 'availability': x['regression_available_ns'][0, 29] -= e.TICK_NS
    if bad == 'partial_six': x['mfe_atr'][0, 4, 0] = np.nan
    if bad == 'unknown_payload': x['mfe_atr'][4, 4, 0] = 0.
    if bad == 'negative_MAE':
        x['pre_mfe_mae_lower_atr'][0, 4, 0] = -.1; x['regression'][0, 30] = -.1
    if bad == 'unordered_MAE':
        x['pre_mfe_mae_upper_atr'][0, 4, 0] = .1; x['regression'][0, 31] = .1
    if bad == 'direct_f32': x['mfe_atr'] = x['mfe_atr'].astype(np.float32)
    if bad == 'source_digest': x['mfe_atr'][0, 4, 0] += 1
    if bad == 'source_axis': x['source_rows'][1] = x['source_rows'][0]
    if bad == 'schema_coordinate': a['source_schema']['regression'][29]['index'] = [3, 0]
    if bad == 'schema_base': a['source_schema']['base_target_contract_sha256'] = '0' * 64
    if bad.startswith('schema_'):
        a['source_schema'] = e._seal({k: v for k, v in a['source_schema'].items() if k != 'contract_sha256'})
        cert['target_contract_sha256'] = a['source_schema']['contract_sha256']
    if bad == 'provenance_ref': a['provenance']['source_arrays'] = {'path': '/other/FIT.npz', 'sha256': '0' * 64}
    if bad == 'coverage_count': a['coverage']['own_fold_populations']['F1_FIT']['whole_population']['D1']['full_path_ATR_usable'] += 1
    if bad == 'weekday_count': a['coverage']['own_fold_populations']['F1_FIT']['calendar']['weekday_UTC_Monday0']['4']['D1']['full_path_ATR_usable'] += 1
    if bad == 'quantiles_missing': a['path_summary_quantiles'] = None
    if bad == 'quantiles_boolean': a['path_summary_quantiles'] = [False, 1]
    if bad == 'quantiles_repeated': a['path_summary_quantiles'] = [0, .5, .5, 1]
    if bad != 'source_digest': cert['array_headers'] = _relative_score_headers(x)
    if bad == 'source_axis': cert['source_rows_sha256'] = e.metrics.digest(x['source_rows'])
    with pytest.raises(ValueError): e.review_fit_mtf_path_geometry(**a)


# Own H4 task: source coordinates remain original signed ATR outcomes.
def h4_preference_data_fixture():
    a = fit_mtf_geometry_fixture()
    task = e.h4_preference_fit_contract(source_certificate=a['source_certificate'],
        source_certificate_ref=a['provenance']['source_certificate'], source_schema=a['source_schema'],
        source_schema_ref=a['provenance']['source_schema'], fit_cutoff_ns=a['source_certificate']['upper_ns'],
        expected_class_counts=[1, 1, 2], design_ref={'path': '/synthetic/H4_DESIGN.json', 'sha256': '5' * 64})
    return {k: a[k] for k in ('source_arrays', 'source_certificate', 'source_schema', 'max_rows')} | {'task_contract': task}


def _h4_rebind_original(a, counts=None):
    cert, old = a['source_certificate'], a['task_contract']
    cert['array_headers'] = _relative_score_headers(a['source_arrays'])
    a['task_contract'] = e.h4_preference_fit_contract(source_certificate=cert,
        source_certificate_ref=old['source_certificate'], source_schema=a['source_schema'], source_schema_ref=old['source_schema'],
        fit_cutoff_ns=cert['upper_ns'], expected_class_counts=old['expected_class_counts'] if counts is None else counts,
        design_ref=old['design_ref'])


def h4_preference_prior_fixture():
    a = h4_preference_data_fixture(); targets, cert = e.project_h4_preference_fit_targets(**a)
    task = a['task_contract']; raw = (json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    return {'targets': targets, 'target_certificate': cert, 'task_contract': task,
        'task_contract_ref': {'path': '/synthetic/TASK_CONTRACT.json', 'sha256': e.hashlib.sha256(raw).hexdigest()}, 'max_rows': 5}


def test_h4_preference_hand_oracle_full_axis_unknown_and_own_F64_prior():
    a = h4_preference_data_fixture(); targets, cert = e.project_h4_preference_fit_targets(**a)
    assert set(targets) == {'issue_ns', 'source_rows', 'preference_class', 'preference_mask', 'preference_available_ns'}
    assert targets['preference_class'].dtype == np.int64
    assert targets['preference_class'].tolist() == [0, 1, 2, 2, -1]
    assert targets['preference_mask'].tolist() == [True, True, True, True, False]
    np.testing.assert_array_equal(targets['preference_available_ns'], np.r_[a['source_arrays']['endpoint_ns'][:4, 3], -1])
    assert cert['class_counts'] == [1, 1, 2] and (cert['rows'], cert['known_rows'], cert['unknown_rows']) == (5, 4, 1)
    assert cert['active_FIT_rows_sha256'] == e.metrics.digest(np.arange(4, dtype=np.int64))
    assert a['task_contract']['source_coordinate_columns'] == list(range(22, 28))
    assert a['task_contract']['conservative_bound_not_guaranteed_actual_Pareto'] is True
    b = h4_preference_prior_fixture(); prior = e.fit_h4_preference_class_prior(**b)
    assert prior['class_order'] == ['UP', 'DOWN', 'UNRESOLVED'] and prior['class_counts'] == [1, 1, 2]
    assert prior['class_counts_float64'] == [1., 1., 2.] and prior['probabilities'] == [.25, .25, .5]
    assert prior['probability_dtype'] == 'float64' and prior['unknown_rows'] == 1
    assert prior['task_contract'] == b['task_contract_ref'] and prior['target_certificate_sha256'] == cert['contract_sha256']
    assert prior['target_statistics_fits'] == prior['class_prior_fits'] == 1
    assert all(prior[k] is False for k in ('epsilon_used', 'smoothing_used', 'clipping_used', 'class_weights_used', 'input_normalization_refit'))
    for result in (a['task_contract'], cert, prior):
        assert result['contract_sha256'] == e._sha({k: v for k, v in result.items() if k != 'contract_sha256'})
        assert json.dumps(result, allow_nan=False)


def test_h4_preference_uses_strict_upper_bound_order_without_magnitude_threshold():
    a = h4_preference_data_fixture(); x = a['source_arrays']
    # Even negative signed MFE can have relative advantage; lower bounds are not the class rule.
    x['mfe_atr'][0, 3] = [-1., -2.]; x['regression'][0, [22, 25]] = [-1., -2.]
    x['pre_mfe_mae_lower_atr'][0, 3] = [.9, 0.]; x['regression'][0, [23, 26]] = [.9, 0.]
    # One representable F64 step on each strict comparison suffices, with overlapping MAE intervals.
    x['mfe_atr'][2, 3, 0] = np.nextafter(2., np.inf); x['regression'][2, 22] = x['mfe_atr'][2, 3, 0]
    x['pre_mfe_mae_upper_atr'][2, 3, 0] = np.nextafter(2., -np.inf)
    x['regression'][2, 24] = x['pre_mfe_mae_upper_atr'][2, 3, 0]
    _h4_rebind_original(a, [2, 1, 1]); targets, cert = e.project_h4_preference_fit_targets(**a)
    assert targets['preference_class'].tolist() == [0, 1, 0, 2, -1] and cert['class_counts'] == [2, 1, 1]


def test_h4_preference_has_no_IO_mutation_model_or_full_five_TF_audit(monkeypatch):
    a = h4_preference_data_fixture(); a['source_arrays']['endpoint_ns'][0, 0] += e.TICK_NS
    _h4_rebind_original(a); before = copy.deepcopy(a)
    monkeypatch.setattr(np, 'load', lambda *args, **kwargs: pytest.fail('payload IO'))
    monkeypatch.setattr(e, 'review_fit_mtf_path_geometry', lambda **kwargs: pytest.fail('duplicate five-TF audit'))
    targets, cert = e.project_h4_preference_fit_targets(**a)
    for name, values in a['source_arrays'].items(): np.testing.assert_array_equal(values, before['source_arrays'][name])
    for name in ('source_certificate', 'source_schema', 'task_contract'): assert a[name] == before[name]
    assert not np.shares_memory(targets['issue_ns'], a['source_arrays']['issue_ns'])
    assert not np.shares_memory(targets['source_rows'], a['source_arrays']['source_rows'])
    assert cert['model_constructions'] == cert['NN_forwards'] == cert['optimizer_updates'] == cert['SCORE_rows'] == cert['TEST_rows'] == 0


@pytest.mark.parametrize('bad', ['SCORE', 'M1', 'TEST', 'row_bound', 'endpoint', 'maturity', 'own_cutoff',
    'generic_mask', 'generic_value', 'availability', 'partial_six', 'all_six_nan_known', 'unknown_payload',
    'unknown_infinity', 'negative_MAE', 'unordered_MAE', 'direct_f32', 'source_digest', 'issue_grid', 'source_axis',
    'schema_coordinate', 'schema_base', 'extra_source', 'class_counts', 'boolean_counts', 'task_seal', 'source_metadata', 'source_ref', 'design_ref'])
def test_h4_preference_rejects_original_identity_clock_mask_and_domain_changes(bad):
    a = h4_preference_data_fixture(); x = a['source_arrays']; cert = a['source_certificate']; counts = None
    if bad == 'SCORE': cert['population_role'] = 'SCORE'
    if bad == 'M1': cert['M1_used'] = True
    if bad == 'TEST': cert['TEST_rows'] = 1
    if bad == 'row_bound': a['max_rows'] = 4
    if bad == 'endpoint': x['endpoint_ns'][0, 3] += e.TICK_NS
    if bad == 'maturity': x['path_mature'][0, 3] = False
    if bad == 'own_cutoff': cert['upper_ns'] = int(x['endpoint_ns'][0, 3])
    if bad == 'generic_mask': x['regression_mask'][0, 22] = False
    if bad == 'generic_value': x['regression'][0, 22] += 1
    if bad == 'availability': x['regression_available_ns'][0, 22] -= e.TICK_NS
    if bad == 'partial_six': x['mfe_atr'][0, 3, 0] = np.nan; x['regression'][0, 22] = np.nan
    if bad == 'all_six_nan_known':
        for field in ('mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr'): x[field][0, 3] = np.nan
        x['regression'][0, 22:28] = np.nan; x['regression_mask'][0, 22:28] = False; x['regression_available_ns'][0, 22:28] = -1
    if bad in ('unknown_payload', 'unknown_infinity'):
        x['mfe_atr'][4, 3, 0] = 0. if bad == 'unknown_payload' else np.inf
        x['regression'][4, 22] = x['mfe_atr'][4, 3, 0]
    if bad == 'negative_MAE': x['pre_mfe_mae_lower_atr'][0, 3, 0] = -.1; x['regression'][0, 23] = -.1
    if bad == 'unordered_MAE': x['pre_mfe_mae_upper_atr'][0, 3, 0] = .1; x['regression'][0, 24] = .1
    if bad == 'direct_f32': x['mfe_atr'] = x['mfe_atr'].astype(np.float32)
    if bad == 'source_digest': x['mfe_atr'][0, 3, 0] += 1
    if bad == 'issue_grid': x['issue_ns'][1] += 1; cert['issue_ns_sha256'] = e.metrics.digest(x['issue_ns'])
    if bad == 'source_axis': x['source_rows'][1] = x['source_rows'][0]; cert['source_rows_sha256'] = e.metrics.digest(x['source_rows'])
    if bad == 'schema_coordinate': a['source_schema']['regression'][22]['index'] = [2, 0]
    if bad == 'schema_base': a['source_schema']['base_target_contract_sha256'] = '0' * 64
    if bad.startswith('schema_'):
        a['source_schema'] = e._seal({k: v for k, v in a['source_schema'].items() if k != 'contract_sha256'})
        cert['target_contract_sha256'] = a['source_schema']['contract_sha256']
    if bad == 'extra_source': x['extra'] = np.zeros(5)
    if bad == 'class_counts': counts = [2, 1, 1]
    if bad == 'boolean_counts': counts = [True, 1, 2]
    if bad == 'task_seal': a['task_contract']['expected_class_counts'] = [2, 1, 1]
    if bad == 'source_metadata': cert['unbound_change'] = True
    if bad == 'source_ref': cert['arrays'] = {'path': '/other/FIT.npz', 'sha256': '0' * 64}
    if bad == 'design_ref': a['task_contract']['design_ref']['sha256'] = 'invalid'
    with pytest.raises(ValueError):
        if bad not in ('source_digest', 'task_seal', 'source_metadata', 'source_ref'): _h4_rebind_original(a, counts)
        e.project_h4_preference_fit_targets(**a)


@pytest.mark.parametrize('bad', ['target_digest', 'unknown_class', 'unknown_availability', 'known_class', 'known_availability',
    'class_dtype', 'mask_dtype', 'class_counts', 'boolean_class_counts', 'mask_sha', 'active_sha', 'certificate_task',
    'task_ref', 'certificate_seal', 'task_seal', 'source_ref', 'extra_target'])
def test_h4_preference_prior_rejects_masked_payload_and_own_provenance_changes(bad):
    a = h4_preference_prior_fixture(); x = a['targets']; cert = a['target_certificate']
    if bad == 'target_digest': x['preference_class'][0] = 1
    if bad == 'unknown_class': x['preference_class'][4] = 2
    if bad == 'unknown_availability': x['preference_available_ns'][4] = 0
    if bad == 'known_class': x['preference_class'][0] = 3
    if bad == 'known_availability': x['preference_available_ns'][0] -= e.TICK_NS
    if bad == 'class_dtype': x['preference_class'] = x['preference_class'].astype(np.int8)
    if bad == 'mask_dtype': x['preference_mask'] = x['preference_mask'].astype(np.int8)
    if bad == 'class_counts': cert['class_counts'] = [2, 1, 1]
    if bad == 'boolean_class_counts': cert['class_counts'] = [True, 1, 2]
    if bad == 'mask_sha': cert['common_known_mask_sha256'] = '0' * 64
    if bad == 'active_sha': cert['active_FIT_rows_sha256'] = '0' * 64
    if bad == 'certificate_task': cert['task_contract_sha256'] = '0' * 64
    if bad == 'task_ref': a['task_contract_ref']['sha256'] = '0' * 64
    if bad == 'certificate_seal': cert['known_rows'] -= 1
    if bad == 'task_seal': a['task_contract']['unknown_class'] = 2
    if bad == 'source_ref': cert['source_arrays'] = {'path': '/other/FIT.npz', 'sha256': '0' * 64}
    if bad == 'extra_target': x['extra'] = np.zeros(5)
    if bad != 'target_digest': cert['array_headers'] = _relative_score_headers(x)
    if bad != 'certificate_seal': a['target_certificate'] = e._seal({k: v for k, v in cert.items() if k != 'contract_sha256'})
    with pytest.raises(ValueError): e.fit_h4_preference_class_prior(**a)


def test_h4_preference_prior_rejects_unsupported_class_without_pseudocount():
    a = h4_preference_data_fixture()
    with pytest.raises(ValueError): _h4_rebind_original(a, [0, 1, 3])



def h4_score_fixture():
    a = h4_preference_prior_fixture()
    prior = e.fit_h4_preference_class_prior(**a)
    return {'logits': np.array([[2., 0., -1.], [0., 3., 1.], [0., 0., 2.], [1., 1., 1.], [0., 2., 0.]], np.float32),
        'prediction_valid': np.ones((5, 1), bool), 'target_class': a['targets']['preference_class'].copy(),
        'target_known': a['targets']['preference_mask'].copy(), 'class_prior': prior}


def test_h4_scores_exact_proper_algebra_unknown_and_unique_tie_support():
    a = h4_score_fixture(); before = {k: v.copy() for k, v in a.items() if isinstance(v, np.ndarray)}
    r = e.h4_preference_score_sums(**a); y = a['target_class'][:4]
    z = a['logits'][:4].astype(np.float64); z -= z.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True)); p = np.exp(lp)
    assert r['model']['NLL_sum'] == float(-lp[np.arange(4), y].sum())
    assert r['model']['multiclass_Brier_sum'] == float(np.square(p - np.eye(3)[y]).sum())
    assert r['true_class_counts'] == [1, 1, 2] and r['known_valid_rows'] == 4 and r['unknown_rows'] == 1
    assert r['prediction_counts'] == {'UP': 1, 'DOWN': 2, 'UNRESOLVED': 1, 'exact_tie': 1, 'unavailable': 0}
    assert r['forecast_target_support']['DOWN'] == {'known': 1, 'UNKNOWN': 1}
    assert r['forecast_target_support']['exact_tie'] == {'known': 1, 'UNKNOWN': 0}
    assert all(v['AUC'] == .5 for v in r['own_FIT_prior']['OVR_AUC'].values())
    assert r['target_statistics_fits'] == 0 and r['contract_sha256'] == e._sha({k:v for k,v in r.items() if k!='contract_sha256'})
    assert all(np.array_equal(a[k], v) for k, v in before.items())
    a['logits'][4] = [-100., -100., 100.]
    assert e.h4_preference_score_sums(**a)['model'] == r['model']


def test_h4_ovr_probability_ranking_is_invariant_to_per_row_common_logit_shift():
    a = h4_score_fixture(); r = e.h4_preference_score_sums(**a)
    a['logits'] += np.array([100., -100., 20., 300., -30.], np.float32)[:, None]
    shifted = e.h4_preference_score_sums(**a)
    assert shifted['model'] == r['model'] and shifted['prediction_counts'] == r['prediction_counts']
    a['logits'][0] = [1.e30, -1.e30, 0.]
    extreme = e.h4_preference_score_sums(**a)
    assert np.isfinite(extreme['model']['NLL_sum']) and np.isfinite(extreme['model']['multiclass_Brier_sum'])


def test_h4_scores_unavailable_and_missing_support_stay_unknown():
    a = h4_score_fixture(); a['prediction_valid'][:] = False; a['logits'][:] = np.nan
    r = e.h4_preference_score_sums(**a)
    assert r['model']['NLL'] is None and r['model']['NLL_sum'] is None and r['known_unavailable_rows'] == 4
    assert r['prediction_counts']['unavailable'] == 5
    assert all(v['AUC'] is None for v in r['model']['OVR_AUC'].values())
    a = h4_score_fixture(); a['target_class'][:] = -1; a['target_known'][:] = False
    r = e.h4_preference_score_sums(**a)
    assert r['known_valid_rows'] == 0 and r['true_class_counts'] == [0, 0, 0] and r['model']['NLL'] is None
    a['target_known'][0] = True; a['target_class'][0] = 2
    r = e.h4_preference_score_sums(**a)
    assert all(v['AUC'] is None for v in r['model']['OVR_AUC'].values())


@pytest.mark.parametrize('bad', ['logit_dtype','valid_shape','valid_dtype','label_dtype','known_dtype','known_class','unknown_class',
    'valid_nan','prior_seal','prior_probabilities','prior_boolean_count','prior_class_order'])
def test_h4_scores_reject_wrong_class_validity_or_prior_before_scoring(bad):
    a = h4_score_fixture()
    if bad == 'logit_dtype': a['logits'] = a['logits'].astype(np.float64)
    if bad == 'valid_shape': a['prediction_valid'] = a['prediction_valid'][:, 0]
    if bad == 'valid_dtype': a['prediction_valid'] = a['prediction_valid'].astype(np.int8)
    if bad == 'label_dtype': a['target_class'] = a['target_class'].astype(np.int8)
    if bad == 'known_dtype': a['target_known'] = a['target_known'].astype(np.int8)
    if bad == 'known_class': a['target_class'][0] = 3
    if bad == 'unknown_class': a['target_class'][4] = 2
    if bad == 'valid_nan': a['logits'][0,0] = np.nan
    if bad == 'prior_seal': a['class_prior']['rows'] += 1
    if bad == 'prior_probabilities': a['class_prior']['probabilities'] = [.5,.25,.25]
    if bad == 'prior_boolean_count': a['class_prior']['class_counts'][0] = True
    if bad == 'prior_class_order': a['class_prior']['class_order'] = ['DOWN','FLAT','UP']
    if bad.startswith('prior_') and bad != 'prior_seal': a['class_prior'] = e._seal({k:v for k,v in a['class_prior'].items() if k!='contract_sha256'})
    with pytest.raises(ValueError): e.h4_preference_score_sums(**a)



def h4_path_score_fixture():
    from gx1.audit import native_m5_price_path_episode_v1 as ep
    fit = h4_preference_data_fixture(); pf = h4_preference_prior_fixture(); prior = e.fit_h4_preference_class_prior(**pf)
    source = {k: np.concatenate((v, v), axis=0) for k, v in fit['source_arrays'].items()}; n = 10
    source['issue_ns'] = np.arange(n, dtype=np.int64)*e.TICK_NS + 1640995200000000000
    source['source_rows'] = np.arange(100, 100+n, dtype=np.int64)
    source['endpoint_ns'] = source['issue_ns'][:, None] + np.array([1, 3, 12, 48, 288], np.int64)[None]*e.TICK_NS
    known = source['path_observed'][:, 3] & source['scale_known'][:, 3]
    source['regression_available_ns'][:, 22:28] = np.where(known[:, None], source['endpoint_ns'][:, 3, None], -1)
    for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'): source[field+'_bps'] = source[field+'_atr']*10.
    sc = copy.deepcopy(fit['source_certificate']); sc.update(population_role='SCORE', rows=n, lower_ns=int(source['issue_ns'][0]),
        upper_ns=1672531200000000000, arrays={'path':'/synthetic/SCORE.npz','sha256':'6'*64},
        issue_ns_sha256=e.metrics.digest(source['issue_ns']), source_rows_sha256=e.metrics.digest(source['source_rows']))
    sc['array_headers'] = _relative_score_headers(source)
    sc['array_headers'].update(_relative_score_headers({'atr_asof':np.ones((n,5),np.float64),
        'atr_asof_available_ns':np.broadcast_to(source['issue_ns'][:,None],(n,5)).copy()}))
    projection = dict(source_arrays={k:source[k] for k in e._H4_PREFERENCE_SOURCE_KEYS}, source_certificate=sc,
        source_certificate_ref={'path':'/synthetic/SCORE_CERT.json','sha256':'7'*64}, source_schema=fit['source_schema'],
        source_schema_ref=fit['task_contract']['source_schema'], fit_task_contract=fit['task_contract'],
        fit_target_certificate=pf['target_certificate'], fit_class_prior=prior, max_rows=n, expected_known_rows=8)
    targets, score_cert = e.project_h4_preference_score_targets(**projection)
    logits = np.array([[3,0,0],[0,3,0],[3,0,0],[0,0,3],[0,3,0],[1,1,1],[0,3,0],[np.nan]*3,[3,0,0],[3,0,0]],np.float32)
    valid = np.ones((n,1),bool); valid[7] = False
    predictions = {'issue_ns':source['issue_ns'].copy(),'source_rows':source['source_rows'].copy(),
        'h4_preference_logits':logits,'h4_preference_prediction_valid':valid}
    def ref(name, digit): return {'path':'/synthetic/'+name,'sha256':digit*64}
    provenance = {k:ref(k+'.json',str(i%9+1)) for i,k in enumerate(('source_arrays','source_certificate','source_schema',
        'fit_task_contract','fit_target_certificate','fit_class_prior','design','reference_projection','context_result','context_arrays','association_result','association_arrays'))}
    provenance.update(source_arrays=sc['arrays'],source_certificate=projection['source_certificate_ref'],source_schema=projection['source_schema_ref'],fit_task_contract=prior['task_contract'])
    spec = e._seal({'schema_version':'gx1_native_H4_conservative_preference_model_v1','model_function':'native_h4_conservative_preference',
        'task_contract_sha256':fit['task_contract']['contract_sha256'],'target_certificate_sha256':pf['target_certificate']['contract_sha256'],
        'fit_class_prior_sha256':prior['contract_sha256'],'class_order':['UP','DOWN','UNRESOLVED'],'fit_cutoff_ns':fit['task_contract']['fit_cutoff_ns'],
        'fit_class_probabilities_float64':prior['probabilities'],'initial_logits_float32':np.asarray([math.log(p) for p in prior['probabilities']],np.float32).astype(np.float64).tolist()})
    controls = {}
    for i,name in enumerate(e._H4_PATH_CONTROLS):
        arrays = {'issue_ns':source['issue_ns'].copy(),'source_rows':source['source_rows'].copy(),
            'direction_class':np.array([1,0,-1,2,1,0,-2,0,1,0],np.int64)}
        raw = {k:sc['array_headers'][k] for k in ('issue_ns','source_rows')}
        if i==0:
            raw.update(regression={'shape':[n,35],'dtype':'<f8','sha256':'a'*64},regression_prediction_valid={'shape':[n,35],'dtype':'|b1','sha256':'b'*64})
        else: raw.update(conditional_side_logits={'shape':[n,1],'dtype':'<f4','sha256':'a'*64},conditional_side_prediction_valid={'shape':[n,1],'dtype':'|b1','sha256':'b'*64})
        cp = {'source_prediction':ref(name+'.npz','8'),'source_result':ref(name+'.json','9'),
            'projection':name if i==0 else 'original_H1_conditional_logit_sign','source_array_headers':raw}
        if i==0: cp['negative_raw_MAE_predictions']={'UP':1,'DOWN':0,'either':1}
        controls[name]={'arrays':arrays,'array_headers':_relative_score_headers(arrays),'provenance':cp}
    legs = np.zeros(4,ep.LEG_DTYPE)
    for i,(origin,extreme,opposite,direction) in enumerate([(2,4,5,1),(4,7,8,-1),(7,8,9,1)]):
        leg=legs[i];leg['scale']=3;leg['direction']=direction;leg['origin_ns']=source['issue_ns'][origin];leg['extreme_ns']=source['issue_ns'][extreme]
        leg['origin_row']=source['source_rows'][origin];leg['extreme_row']=source['source_rows'][extreme]
        leg['origin_price']=100.;leg['extreme_price']=100.+direction;leg['origin_ATR']=leg['extreme_ATR']=1.
        leg['direction_confirm_ns']=source['issue_ns'][origin+1];leg['opposite_confirm_ns']=source['issue_ns'][opposite];leg['censor_ns']=-1
        leg['episode_id']=ep._sha(['F1','H4',direction,int(leg['origin_row']),int(leg['extreme_row'])]).encode()
    legs[3]['scale']=3;legs[3]['status']=2
    contract=ep.episode_contract(); identity={'contract_sha256':contract['contract_sha256'],'fold_id':'F1','population_role':'SCORE',
        'read_end_exclusive_ns':sc['upper_ns'],'levels_contract_sha256':'c'*64,
        'source_binding':{k:ref(k+'.json','d') for k in ('native_manifest','native_close_source','causal_ATR_source')}}
    ch={k:sc['array_headers'][k] for k in ('source_rows','atr_asof','atr_asof_available_ns')};ch['close_ns']=sc['array_headers']['issue_ns'];ch.update(_relative_score_headers({'legs':legs}))
    context={'contract':contract,'identity':identity,'legs':legs,'legs_sha256':e.metrics.digest(legs),'array_headers':ch,
        'provenance':{'result':provenance['context_result'],'arrays':provenance['context_arrays']}}
    ledger={'assigned_leg_index':np.full((n,5,2),-1,np.int64),'association_known':np.zeros((n,5,2),bool),
        'association_positive':np.zeros((n,5,2),bool),'phase_before0_after1':np.full((n,5,2),-1,np.int8)}
    for row,side,index in [(0,0,0),(2,0,0),(1,1,1),(4,1,1),(7,0,2)]:
        ledger['assigned_leg_index'][row,3,side]=index;ledger['association_known'][row,3,side]=ledger['association_positive'][row,3,side]=True
        ledger['phase_before0_after1'][row,3,side]=int(source['issue_ns'][row]>=legs[index]['origin_ns'])
    ledger['association_known'][6,3,1]=True
    lh=_relative_score_headers(ledger); am={'schema_version':'gx1_native_close_episode_own_hit_association_v1','all_scales_reported_no_winner':True,
        'identity':copy.deepcopy(identity),'episode_legs_sha256':context['legs_sha256'],'own_event_readout_issue_sha256':sc['issue_ns_sha256'],
        'complete_legs_total':3,'noncomplete_fragments_total':1,'row_ledger':{k:{**h,'private_array':'READOUT__whole_close_episode_association__row_ledger__'+k} for k,h in lh.items()}}
    association={'arrays':ledger,'array_headers':lh,'metadata':am,'provenance':{'result':provenance['association_result'],'arrays':provenance['association_arrays']}}
    review=dict(predictions=predictions,prediction_array_headers=_relative_score_headers(predictions),model_contract=spec,targets=targets,
        target_certificate=score_cert,source_arrays=source,source_certificate=sc,fit_task_contract=fit['task_contract'],
        fit_target_certificate=pf['target_certificate'],fit_class_prior=prior,path_summary_quantiles=[0,.5,.9,.95,.99,1],
        max_rows=n,provenance=provenance,controls=controls,episode_context=context,episode_association=association)
    return projection,review


def test_h4_SCORE_projection_and_main_same_cohort_paths_hand_oracle():
    p,a=h4_path_score_fixture();r=e.review_h4_preference_outputs(**a)
    assert a['targets']['preference_class'].tolist()==[0,1,2,2,-1,0,1,2,2,-1]
    assert a['target_certificate']['population_role']=='SCORE' and a['fit_target_certificate']['population_role']=='FIT'
    assert a['fit_class_prior']['class_counts']==[1,1,2] and r['known_rows']==8 and r['unknown_rows']==2
    assert r['proper']['known_valid_rows']==7 and r['full_axis_support']['DOWN']['UNKNOWN']==1 and r['full_axis_support']['UP']['UNKNOWN']==1
    assert {k:v['issues'] for k,v in r['full_axis_support'].items()}=={'UP':4,'DOWN':3,'UNRESOLVED':1,'exact_tie':1,'unavailable':1}
    main=r['primary_path_comparison']['combined_UP_DOWN'];assert main['issues']==5
    refs=main['references'];assert refs['own_chosen']['atr']['MFE']['mean']==2.
    assert refs['alwaysLONG_PRIMARY']['atr']['MFE']['mean']==1.2 and refs['alwaysDOWN']['atr']['MFE']['mean']==2.4
    assert refs['own_chosen']['atr']['pre_MFE_MAE_upper']['mean']==1.2
    assert refs['own_chosen']['atr']['pre_MFE_MAE_upper']['quantiles'][2]['value']==pytest.approx(1.6)
    assert refs['own_chosen']['bps']['MFE']['mean']==20. and refs['own_chosen']['atr']['MFE']['negative_count']==1
    assert all(v['atr']['MFE']['count']==5 for v in refs.values())
    assert r['target_statistics_fits']==r['NN_forwards']==r['model_fits']==0 and json.dumps(r,allow_nan=False)


def test_h4_cached_H4_q90_groups_keep_all_legs_unknowns_and_shared_weights():
    _,a=h4_path_score_fixture();r=e.review_h4_preference_outputs(**a);d=r['dependence_diagnostic']
    assert d['complete_H4_legs']==3 and d['fragment_status_counts']['GAP_CENSORED']==1
    assert (d['captured_before_origin'],d['captured_only_at_or_after_origin'],d['missed_or_unavailable_complete_legs'])==(2,0,1)
    assert d['all_complete_H4_legs'][1]['preference_target_UNKNOWN_selected_issues']==1
    assert d['all_complete_H4_legs'][2]['qualifying_cached_first_hit_issues']==1 and d['all_complete_H4_legs'][2]['missed_or_unavailable']
    grouped=d['conditional_same_cohort_grouped_paths'];assert grouped['issues']==3 and grouped['unique_H4_legs']==2
    assert grouped['known_not_associated_rows']==1 and grouped['association_UNKNOWN_rows']==1
    refs=grouped['references'];assert refs['own_chosen']['atr']['MFE']['mean']==2.75
    assert refs['alwaysLONG_PRIMARY']['atr']['MFE']['mean']==1.75 and refs['alwaysDOWN']['atr']['MFE']['mean']==2.25
    assert 'inverse F64' in grouped['quantile_convention'] and d['first_hit_interval_timing'].startswith('UNKNOWN_')
    assert all(v['atr']['MFE']['count']==3 for v in refs.values())
    for name,control in r['frozen_directional_references'].items():
        assert control['common_directional_rows']==3 and control['on_candidate_primary_cohort']['exact_tie']['issues']==1
        assert control['on_candidate_primary_cohort']['unavailable']['issues']==1 and control['proper_score_comparison'] is False
        assert all(v['atr']['MFE']['count']==3 for v in control['same_intersection_paths']['references'].values())
    assert r['frozen_directional_references'][e._H4_PATH_CONTROLS[0]]['source_provenance']['negative_raw_MAE_predictions']['UP']==1


def test_h4_SCORE_report_no_IO_no_mutation_or_refit_and_unknown_forecast_exclusion(monkeypatch):
    _,a=h4_path_score_fixture();before=copy.deepcopy(a)
    monkeypatch.setattr(np,'load',lambda *args,**kw:pytest.fail('payload IO'))
    monkeypatch.setattr(e,'fit_h4_preference_class_prior',lambda **kw:pytest.fail('prior refit'))
    r=e.review_h4_preference_outputs(**a)
    for packet in ('source_arrays','predictions','targets'):
        for k,v in a[packet].items():np.testing.assert_array_equal(v,before[packet][k])
    assert a['provenance']==before['provenance'] and a['fit_class_prior']==before['fit_class_prior']
    a['predictions']['h4_preference_logits'][9]=[0,0,9];a['prediction_array_headers']=_relative_score_headers(a['predictions'])
    changed=e.review_h4_preference_outputs(**a)
    assert changed['proper']['model']==r['proper']['model'] and changed['primary_path_comparison']==r['primary_path_comparison']


def test_h4_bps_keeps_path_without_scale_while_primary_cohort_preserves_ATR_UNKNOWN():
    p,a=h4_path_score_fixture();s=a['source_arrays'];s['scale_known'][0,3]=False
    for field in ('mfe_atr','pre_mfe_mae_lower_atr','pre_mfe_mae_upper_atr'):s[field][0,3]=np.nan
    s['regression'][0,22:28]=np.nan;s['regression_mask'][0,22:28]=False;s['regression_available_ns'][0,22:28]=-1
    a['source_certificate']['array_headers'].update(_relative_score_headers(s));p['expected_known_rows']=7
    a['targets'],a['target_certificate']=e.project_h4_preference_score_targets(**p)
    r=e.review_h4_preference_outputs(**a)
    assert r['known_rows']==7 and r['unknown_rows']==3 and r['primary_path_comparison']['combined_UP_DOWN']['issues']==4
    assert np.isfinite(s['mfe_bps'][0,3]).all() and r['full_axis_support']['UP']['UNKNOWN']==2


@pytest.mark.parametrize('bad',['role','endpoint','availability','unknown_payload','source_digest','schema','known_count'])
def test_h4_SCORE_projection_rejects_own_clock_schema_mask_and_source_changes(bad):
    p,a=h4_path_score_fixture();s=p['source_arrays'];cert=p['source_certificate']
    if bad=='role':cert['population_role']='FIT'
    if bad=='endpoint':s['endpoint_ns'][0,3]+=e.TICK_NS
    if bad=='availability':s['regression_available_ns'][0,22]-=e.TICK_NS
    if bad=='unknown_payload':s['mfe_atr'][4,3,0]=0.
    if bad=='source_digest':s['mfe_atr'][0,3,0]+=1
    if bad=='schema':p['source_schema']=e._seal({**{k:v for k,v in p['source_schema'].items() if k!='contract_sha256'},'side_order':['DOWN','UP']})
    if bad=='known_count':p['expected_known_rows']-=1
    if bad!='source_digest':cert['array_headers'].update(_relative_score_headers(s))
    with pytest.raises(ValueError):e.project_h4_preference_score_targets(**p)


@pytest.mark.parametrize('bad',['prediction_hash','valid_shape','target_unknown','target_formula','provenance','context_ref',
    'context_clock','association_schema','association_clock','ledger_prefix','ledger_hash','ledger_phase','ledger_leg','ledger_known',
    'control_missing','control_projection','control_code','quantiles'])
def test_h4_readout_admitted_identity_failures_raise_instead_of_soft_UNKNOWN(bad):
    _,a=h4_path_score_fixture();assoc=a['episode_association'];ledger=assoc['arrays']
    if bad=='prediction_hash':a['prediction_array_headers']['h4_preference_logits']['sha256']='0'*64
    if bad=='valid_shape':a['predictions']['h4_preference_prediction_valid']=np.ones((10,3),bool);a['prediction_array_headers']=_relative_score_headers(a['predictions'])
    if bad in ('target_unknown','target_formula'):
        a['targets']['preference_class'][4 if bad=='target_unknown' else 0]=2
        a['target_certificate']['array_headers']=_relative_score_headers(a['targets'])
        a['target_certificate']['class_counts']=np.bincount(a['targets']['preference_class'][a['targets']['preference_mask']],minlength=3).tolist()
        a['target_certificate']=e._seal({k:v for k,v in a['target_certificate'].items() if k!='contract_sha256'})
    if bad=='provenance':a['provenance']['source_arrays']={'path':'/wrong/SCORE.npz','sha256':'0'*64}
    if bad=='context_ref':a['episode_context']['provenance']['arrays']={'path':'/wrong/context.npz','sha256':'0'*64}
    if bad=='context_clock':a['episode_context']['array_headers']['close_ns']={'shape':[10],'dtype':'<i8','sha256':'0'*64}
    if bad=='association_schema':assoc['metadata']['schema_version']='H1_renamed_H4'
    if bad=='association_clock':assoc['metadata']['identity']['read_end_exclusive_ns']+=e.TICK_NS
    if bad=='ledger_prefix':assoc['metadata']['row_ledger']['assigned_leg_index']['private_array']='H1_alias'
    if bad=='ledger_hash':ledger['assigned_leg_index'][0,3,0]=1
    if bad=='ledger_phase':ledger['phase_before0_after1'][0,3,0]=1
    if bad=='ledger_leg':ledger['assigned_leg_index'][0,3,0]=3
    if bad=='ledger_known':ledger['association_known'][0,3,0]=False
    if bad in ('ledger_phase','ledger_leg','ledger_known'):
        assoc['array_headers']=_relative_score_headers(ledger)
        for k,h in assoc['array_headers'].items():assoc['metadata']['row_ledger'][k]={**h,'private_array':'READOUT__whole_close_episode_association__row_ledger__'+k}
    if bad=='control_missing':a['controls'].pop('tcn')
    if bad=='control_projection':a['controls']['tcn']['provenance']['projection']='new_confidence_gate'
    if bad=='control_code':
        cp=a['controls']['tcn'];cp['arrays']['direction_class'][0]=3;cp['array_headers']=_relative_score_headers(cp['arrays'])
    if bad=='quantiles':a['path_summary_quantiles']=[0,.5,1]
    with pytest.raises(ValueError):e.review_h4_preference_outputs(**a)


def test_h4_legitimate_missing_associations_keep_all_denominators_without_H1_alias():
    _,a=h4_path_score_fixture();assoc=a['episode_association'];ledger=assoc['arrays']
    ledger['assigned_leg_index'][:]=-1;ledger['association_known'][:]=False;ledger['association_positive'][:]=False;ledger['phase_before0_after1'][:]=-1
    assoc['array_headers']=_relative_score_headers(ledger)
    for k,h in assoc['array_headers'].items():assoc['metadata']['row_ledger'][k]={**h,'private_array':'READOUT__whole_close_episode_association__row_ledger__'+k}
    r=e.review_h4_preference_outputs(**a);d=r['dependence_diagnostic']
    assert d['complete_H4_legs']==3 and d['missed_or_unavailable_complete_legs']==3
    g=d['conditional_same_cohort_grouped_paths'];assert g['issues']==0 and g['association_UNKNOWN_rows']==5
    assert g['references']['own_chosen']['atr']['MFE']['mean'] is None and r['primary_path_comparison']['combined_UP_DOWN']['issues']==5
    a['episode_context']['provenance']['arrays']={'path':'/bad/context.npz','sha256':'0'*64}
    a['predictions']['h4_preference_prediction_valid'][:]=False;a['predictions']['h4_preference_logits'][:]=np.nan
    a['prediction_array_headers']=_relative_score_headers(a['predictions'])
    with pytest.raises(ValueError):e.review_h4_preference_outputs(**a)



def test_h4_primary_inventory_axis_extras_preserve_results_and_require_all_core_fields():
    import io
    import zlib
    _, args = h4_path_score_fixture()
    baseline = copy.deepcopy(e.review_h4_preference_outputs(**args)); name = e._H4_PATH_CONTROLS[0]
    raw_headers = args['controls'][name]['provenance']['source_array_headers']
    extra_keys = {'CRC32', 'NPY_version', 'compressed_bytes', 'compression', 'fortran_order',
        'header_bytes', 'member', 'payload_bytes', 'uncompressed_bytes'}
    for axis in ('issue_ns', 'source_rows'):
        values = args['controls'][name]['arrays'][axis]; stream = io.BytesIO()
        np.save(stream, values, allow_pickle=False); npy = stream.getvalue()
        extras = {'CRC32': zlib.crc32(npy), 'NPY_version': [npy[6], npy[7]],
            'compressed_bytes': len(npy), 'compression': 0, 'fortran_order': False,
            'header_bytes': len(npy)-values.nbytes, 'member': axis+'.npy',
            'payload_bytes': values.nbytes, 'uncompressed_bytes': len(npy)}
        # Replace the primary descriptor; the source certificate's plain header stays untouched.
        raw_headers[axis] = {**raw_headers[axis], **extras}
        assert set(raw_headers[axis])-set(args['source_certificate']['array_headers'][axis]) == extra_keys
    actual = e.review_h4_preference_outputs(**args)
    expected = copy.deepcopy(baseline)
    expected['frozen_directional_references'][name]['source_provenance']['source_array_headers'] = copy.deepcopy(raw_headers)
    expected = e._seal({k: v for k, v in expected.items() if k != 'contract_sha256'})
    assert actual == expected
    for axis in ('issue_ns', 'source_rows'):
        for field, corrupted in (('shape', [11]), ('dtype', '<f8'), ('sha256', '0'*64)):
            broken = copy.deepcopy(args)
            broken['controls'][name]['provenance']['source_array_headers'][axis][field] = corrupted
            with pytest.raises(ValueError, match='H4_READOUT_CONTROL_SOURCE_AXIS'):
                e.review_h4_preference_outputs(**broken)



def h4_fit_margin_fixture():
    a = h4_preference_prior_fixture(); prior = e.fit_h4_preference_class_prior(**a)
    task, cert = a['task_contract'], a['target_certificate']
    spec = {'schema_version': 'gx1_native_H4_conservative_preference_model_v1',
        'model_function': 'native_h4_conservative_preference', 'task_contract_sha256': task['contract_sha256'],
        'target_certificate_sha256': cert['contract_sha256'], 'fit_class_prior_sha256': prior['contract_sha256'],
        'class_order': ['UP', 'DOWN', 'UNRESOLVED'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'fit_class_probabilities_float64': prior['probabilities'],
        'initial_logits_float32': np.asarray([math.log(p) for p in prior['probabilities']], np.float32).astype(np.float64).tolist(),
        'FIT_rows': task['rows'], 'FIT_known_rows': cert['known_rows'], 'FIT_unknown_rows': cert['unknown_rows'],
        'FIT_class_counts': prior['class_counts'], 'FIT_issue_ns_sha256': task['issue_ns_sha256'],
        'FIT_source_rows_sha256': task['source_rows_sha256'],
        **{k: cert[k] for k in ('common_known_mask_sha256', 'active_FIT_rows_sha256',
            'active_FIT_issue_ns_sha256', 'active_FIT_source_rows_sha256')},
        **{k: task[k] for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref', 'original_target_contract_sha256')},
        'original_state_targets_changed': False, 'GC_external_macro_M1_inputs': False,
        'Entry_Exit_trade_authority': False, 'training_admitted': False}
    logits = np.array([[2, 0, 3], [0, 2, 3], [.5, 0, 3], [0, .5, 3], [2, 0, 3]], np.float32)
    packets = {}
    for i, name in enumerate(('FIT_PASS001', 'FIT_PASS002')):
        packets[name] = {'issue_ns': a['targets']['issue_ns'].copy(), 'source_rows': a['targets']['source_rows'].copy(),
            'h4_preference_logits': logits.copy(), 'h4_preference_prediction_valid': np.ones((5, 1), bool)}
        if i: packets[name]['h4_preference_logits'][:, :2] *= 1.25
    keys = ('design', 'fit_task_contract', 'fit_target_certificate', 'fit_class_prior', 'fit_arrays',
        'initial_witness', 'original_scientific_plan', 'FIT_PASS001_prediction', 'FIT_PASS002_prediction')
    refs = {name: {'path': '/synthetic/'+name+'.json', 'sha256': '1'*64} for name in keys}
    refs['fit_task_contract'] = prior['task_contract']
    return dict(predictions_by_pass=packets, prediction_array_headers_by_pass={k: _relative_score_headers(v) for k,v in packets.items()},
        targets=a['targets'], target_certificate=cert, fit_task_contract=task, fit_class_prior=prior,
        model_contract=e._seal(spec), summary_quantiles=[0., .5, .9, .95, .99, 1.], max_rows=5, provenance=refs)


def test_h4_fit_margin_class2_argmax_can_hide_conditional_direction_without_changing_forecast(monkeypatch):
    a = h4_fit_margin_fixture(); before = copy.deepcopy(a)
    monkeypatch.setattr(np, 'load', lambda *args, **kwargs: pytest.fail('payload IO'))
    monkeypatch.setattr(e, 'fit_h4_preference_class_prior', lambda **kwargs: pytest.fail('prior refit'))
    r = e.review_h4_preference_fit_margins(**a)
    for name, packet in a['predictions_by_pass'].items():
        report = r['passes'][name]; score = report['proper']; conditional = report['conditional_UP_DOWN']
        assert score == e.h4_preference_score_sums(logits=packet['h4_preference_logits'],
            prediction_valid=packet['h4_preference_prediction_valid'], target_class=a['targets']['preference_class'],
            target_known=a['targets']['preference_mask'], class_prior=a['fit_class_prior'])
        assert score['prediction_counts'] == {'UP': 0, 'DOWN': 0, 'UNRESOLVED': 5, 'exact_tie': 0, 'unavailable': 0}
        assert conditional['selected_rows'] == 2 and conditional['excluded_true_UNRESOLVED_rows'] == 2
        assert conditional['excluded_UNKNOWN_rows'] == 1 and conditional['model']['UP_AUC'] == 1.
        assert conditional['model']['NLL'] < conditional['own_FIT_prior_renormalized_original_counts']['NLL']
        assert conditional['frozen_prior_probabilities_UP_DOWN'] == [.5, .5]
        expected = math.log1p(math.exp(-float(packet['h4_preference_logits'][0, 0])))
        assert conditional['model']['NLL'] == pytest.approx(expected)
        p_up = 1/(1+math.exp(-float(packet['h4_preference_logits'][0, 0])))
        assert conditional['model']['two_class_Brier'] == pytest.approx(2*(1-p_up)**2)
        assert report['distributions_by_stratum']['UNKNOWN']['values']['raw_logits.UP']['count'] == 1
        assert report['distributions_by_stratum']['all_valid']['values']['max_directional_minus_UNRESOLVED_logit_margin']['max'] < 0
        assert sum(m['support']['full_rows'] for m in report['per_UTC_month'].values()) == 5
    assert r['paired_pass_change']['proper_pointwise_change']['known_common_valid_rows'] == 4
    assert r['paired_pass_change']['forecast_transition_counts']['UNRESOLVED']['UNRESOLVED'] == 5
    assert r['contract_sha256'] == e._sha({k: v for k, v in r.items() if k != 'contract_sha256'})
    assert json.dumps(r, allow_nan=False)
    for name in a['predictions_by_pass']:
        for k in a['predictions_by_pass'][name]: np.testing.assert_array_equal(a['predictions_by_pass'][name][k], before['predictions_by_pass'][name][k])
    for k in a['targets']: np.testing.assert_array_equal(a['targets'][k], before['targets'][k])
    assert a['model_contract'] == before['model_contract'] and a['fit_class_prior'] == before['fit_class_prior']


def test_h4_fit_margin_identifiable_metrics_invariant_to_row_common_logit_shift():
    a = h4_fit_margin_fixture(); original = e.review_h4_preference_fit_margins(**a)
    for name, packet in a['predictions_by_pass'].items():
        packet['h4_preference_logits'] += np.array([64, -64, 128, -128, 256], np.float32)[:, None]
        a['prediction_array_headers_by_pass'][name] = _relative_score_headers(packet)
    changed = e.review_h4_preference_fit_margins(**a)
    for name in original['passes']:
        left, right = original['passes'][name], changed['passes'][name]
        assert left['proper'] == right['proper'] and left['conditional_UP_DOWN'] == right['conditional_UP_DOWN']
        for stratum, report in left['distributions_by_stratum'].items():
            actual = right['distributions_by_stratum'][stratum]
            assert report['minus_reference'] == actual['minus_reference']
            for field, summary in report['values'].items():
                if not field.startswith('raw_logits.'): assert summary == actual['values'][field]
            assert report['values']['raw_logits.UP'] != actual['values']['raw_logits.UP']
    assert original['paired_pass_change'] == changed['paired_pass_change']


def test_h4_fit_margin_UNKNOWN_stays_in_margins_and_out_of_proper():
    a = h4_fit_margin_fixture(); original = e.review_h4_preference_fit_margins(**a)
    for name, packet in a['predictions_by_pass'].items():
        packet['h4_preference_logits'][4] = [10, -10, -5]
        a['prediction_array_headers_by_pass'][name] = _relative_score_headers(packet)
    changed = e.review_h4_preference_fit_margins(**a)
    for name in original['passes']:
        assert original['passes'][name]['proper']['model'] == changed['passes'][name]['proper']['model']
        assert original['passes'][name]['conditional_UP_DOWN'] == changed['passes'][name]['conditional_UP_DOWN']
        unknown = changed['passes'][name]['distributions_by_stratum']['UNKNOWN']
        assert unknown['values']['max_directional_minus_UNRESOLVED_logit_margin']['mean'] == 15.
        assert changed['passes'][name]['proper']['forecast_target_support']['UP'] == {'known': 0, 'UNKNOWN': 1}


def test_h4_fit_margin_extreme_logsoftmax_and_no_support_remain_finite_or_unknown():
    a = h4_fit_margin_fixture()
    for name, packet in a['predictions_by_pass'].items():
        packet['h4_preference_logits'][:2] = [[-1e30, 1e30, 2e30], [1e30, -1e30, 2e30]]
        packet['h4_preference_prediction_valid'][4] = False
        packet['h4_preference_logits'][4] = np.nan
        a['prediction_array_headers_by_pass'][name] = _relative_score_headers(packet)
    r = e.review_h4_preference_fit_margins(**a)
    for report in r['passes'].values():
        c = report['conditional_UP_DOWN']['model']
        assert math.isfinite(c['NLL']) and c['NLL'] > 1e30 and c['two_class_Brier'] == 2. and c['UP_AUC'] == 0.
        unknown = report['distributions_by_stratum']['UNKNOWN']['values']['class_probability.UP']
        assert unknown['count'] == 0 and unknown['mean'] is None and all(q['value'] is None for q in unknown['quantiles'])
    assert json.dumps(r, allow_nan=False)


@pytest.mark.parametrize('bad', ['extra_pass', 'missing_pass', 'prediction_axis', 'prediction_digest', 'available_clock',
    'unknown_class', 'certificate', 'model', 'quantiles', 'initial_witness', 'rows_bound'])
def test_h4_fit_margin_rejects_corrupted_axis_certificate_and_scope(bad):
    a = h4_fit_margin_fixture()
    if bad == 'extra_pass': a['predictions_by_pass']['SCORE'] = a['predictions_by_pass']['FIT_PASS001']
    if bad == 'missing_pass': del a['predictions_by_pass']['FIT_PASS002']
    if bad == 'prediction_axis':
        a['predictions_by_pass']['FIT_PASS001']['source_rows'][0] += 1
        a['prediction_array_headers_by_pass']['FIT_PASS001'] = _relative_score_headers(a['predictions_by_pass']['FIT_PASS001'])
    if bad == 'prediction_digest': a['prediction_array_headers_by_pass']['FIT_PASS001']['h4_preference_logits']['sha256'] = '0'*64
    if bad in ('available_clock', 'unknown_class'):
        if bad == 'available_clock': a['targets']['preference_available_ns'][0] += e.TICK_NS
        else: a['targets']['preference_class'][4] = 2
        cert = a['target_certificate']; cert['array_headers'] = _relative_score_headers(a['targets'])
        a['target_certificate'] = e._seal({k:v for k,v in cert.items() if k != 'contract_sha256'})
        prior = a['fit_class_prior']; prior['target_certificate_sha256'] = a['target_certificate']['contract_sha256']
        a['fit_class_prior'] = e._seal({k:v for k,v in prior.items() if k != 'contract_sha256'})
        spec = a['model_contract']; spec['target_certificate_sha256'] = a['target_certificate']['contract_sha256']
        spec['fit_class_prior_sha256'] = a['fit_class_prior']['contract_sha256']
        a['model_contract'] = e._seal({k:v for k,v in spec.items() if k != 'contract_sha256'})
    if bad == 'certificate': a['target_certificate']['unknown_rows'] += 1
    if bad == 'model': a['model_contract']['FIT_rows'] += 1
    if bad == 'quantiles': a['summary_quantiles'] = [0, .5, 1]
    if bad == 'initial_witness': a['provenance']['initial_witness']['path'] = 'relative.json'
    if bad == 'rows_bound': a['max_rows'] = 4
    with pytest.raises(ValueError): e.review_h4_preference_fit_margins(**a)



def test_h4_fit_margin_conditional_AUC_ranks_finite_logodds_after_probability_saturation():
    a = h4_fit_margin_fixture()
    for name, packet in a['predictions_by_pass'].items():
        packet['h4_preference_logits'][:2] = [[60, 0, 100], [50, 0, 100]]
        a['prediction_array_headers_by_pass'][name] = _relative_score_headers(packet)
    r = e.review_h4_preference_fit_margins(**a)
    for name, report in r['passes'].items():
        conditional = report['conditional_UP_DOWN']
        assert conditional['model']['UP_AUC'] == 1.
        assert conditional['own_FIT_prior_renormalized_original_counts']['UP_AUC'] == .5
        assert conditional['UP_AUC_rank'] == 'float64_UP_minus_DOWN_log_odds_model_and_constant_original_FIT_count_log_odds_prior'
        assert report['proper']['prediction_counts'] == {'UP': 0, 'DOWN': 0, 'UNRESOLVED': 5, 'exact_tie': 0, 'unavailable': 0}
        packet = a['predictions_by_pass'][name]
        assert report['proper'] == e.h4_preference_score_sums(logits=packet['h4_preference_logits'],
            prediction_valid=packet['h4_preference_prediction_valid'], target_class=a['targets']['preference_class'],
            target_known=a['targets']['preference_mask'], class_prior=a['fit_class_prior'])



def h4_factored_score_fixture():
    a = h4_score_fixture(); a.pop('logits')
    a['component_logits'] = np.array([[2., 1.], [1., -2.], [-1., 3.], [0., 0.], [3., -1.]], np.float32)
    return a


def test_h4_factored_scores_hand_oracle_same_joint_denominator_and_original_prior():
    a = h4_factored_score_fixture(); r = e.h4_factored_preference_score_sums(**a)
    y = a['target_class'][:4]; rows = a['component_logits'][:4].astype(np.float64)
    posterior = np.array([[1/(1+math.exp(-ev))/(1+math.exp(-s)),
        1/(1+math.exp(-ev))/(1+math.exp(s)), 1/(1+math.exp(ev))] for ev, s in rows])
    nll = sum(-math.log(posterior[i, int(label)]) for i, label in enumerate(y))
    brier = sum((posterior[i, j] - float(label == j))**2 for i, label in enumerate(y) for j in range(3))
    assert r['model']['NLL_sum'] == pytest.approx(nll, abs=2e-15)
    assert r['model']['NLL'] == pytest.approx(nll/4, abs=5e-16)
    assert r['model']['multiclass_Brier_sum'] == pytest.approx(brier, abs=2e-15)
    assert r['own_FIT_prior'] == e.h4_preference_score_sums(**{k:v for k,v in a.items() if k!='component_logits'},
        logits=np.zeros((5, 3), np.float32))['own_FIT_prior']
    conditional = r['conditional_UP_DOWN']; side = conditional['model']
    q = [1/(1+math.exp(-float(s))) for s in rows[:2, 1]]
    side_nll = -math.log(q[0])-math.log(1-q[1])
    assert side['NLL_sum'] == pytest.approx(side_nll, abs=5e-16)
    assert side['two_class_Brier_sum'] == pytest.approx(2*((1-q[0])**2+q[1]**2), abs=5e-16)
    assert side['known_count'] == 2 and side['UP_AUC'] == 1.
    assert conditional['frozen_prior_original_counts_UP_DOWN'] == [1, 1]
    assert conditional['frozen_prior_probabilities_UP_DOWN'] == [.5, .5]
    assert conditional['own_FIT_prior_renormalized_original_counts']['NLL_sum'] == pytest.approx(2*math.log(2))
    assert conditional['own_FIT_prior_renormalized_original_counts']['two_class_Brier_sum'] == 1.
    assert conditional['excluded_true_UNRESOLVED_rows'] == 2 and conditional['excluded_UNKNOWN_rows'] == 1
    for name in ('model', 'own_FIT_prior', 'encoded_INITIAL'):
        chain = r['joint_NLL_chain_rule'][name]
        assert chain['chain_NLL_sum'] == pytest.approx(r[name]['NLL_sum'], abs=2e-15)
        assert chain['chain_NLL'] == chain['chain_NLL_sum']/4
        assert chain['known_count'] == 4 and chain['conditional_count'] == 2
    assert r['initial_component_logits_float32'] == [0., 0.]
    assert r['target_statistics_fits'] == r['model_constructions'] == r['NN_forwards'] == 0
    assert r['contract_sha256'] == e._sha({k:v for k,v in r.items() if k!='contract_sha256'})


def test_h4_factored_unresolved_and_UNKNOWN_keep_true_masks_before_scoring():
    a = h4_factored_score_fixture(); r = e.h4_factored_preference_score_sums(**a)
    a['component_logits'][2:4, 1] = [-300., 300.]
    changed = e.h4_factored_preference_score_sums(**a)
    assert changed['model']['NLL_sum'] == r['model']['NLL_sum']
    assert changed['conditional_UP_DOWN'] == r['conditional_UP_DOWN']
    assert changed['joint_NLL_chain_rule'] == r['joint_NLL_chain_rule']
    a['component_logits'][4] = [-1.e30, 1.e30]
    unknown_changed = e.h4_factored_preference_score_sums(**a)
    assert unknown_changed['model'] == changed['model']
    assert unknown_changed['conditional_UP_DOWN'] == changed['conditional_UP_DOWN']
    assert unknown_changed['true_class_counts'] == [1, 1, 2] and unknown_changed['unknown_rows'] == 1


def test_h4_factored_joint_unique_argmax_tie_and_unavailable_never_force_binary_side():
    a = h4_factored_score_fixture()
    a['component_logits'][:] = [[0., 4.], [2., 0.], [2., 3.], [2., -3.], [np.nan, np.nan]]
    a['prediction_valid'][4] = False
    r = e.h4_factored_preference_score_sums(**a)
    assert r['prediction_counts'] == {'UP':1, 'DOWN':1, 'UNRESOLVED':1, 'exact_tie':1, 'unavailable':1}
    assert all(r['forecast_target_support'][key] == {'known':1, 'UNKNOWN':0}
        for key in ('UP', 'DOWN', 'UNRESOLVED', 'exact_tie'))
    assert r['forecast_target_support']['unavailable'] == {'known':0, 'UNKNOWN':1}
    # Even a highly confident conditional side stays UNRESOLVED under joint argmax.
    a['component_logits'][:] = [0., 100.]; a['prediction_valid'][:] = True
    assert e.h4_factored_preference_score_sums(**a)['prediction_counts']['UNRESOLVED'] == 5
    # Equal huge event offsets cannot hide a unique conditional direction either.
    a['component_logits'][:] = [1.e30, 2.]
    assert e.h4_factored_preference_score_sums(**a)['prediction_counts']['UP'] == 5
    a['component_logits'][:,1] = -2.
    assert e.h4_factored_preference_score_sums(**a)['prediction_counts']['DOWN'] == 5


@pytest.mark.parametrize('positive_class,components', [(0, [[1000.,1000.],[900.,900.]]),
    (1, [[1000.,-1000.],[900.,-900.]]), (2, [[-1000.,0.],[-900.,0.]])])
def test_h4_factored_OVR_AUC_uses_nonsaturated_posterior_logodds(positive_class, components):
    a = h4_factored_score_fixture(); a['component_logits'] = np.array(components, np.float32)
    a['target_class'] = np.array([positive_class, (positive_class+1)%3], np.int64)
    a['target_known'] = np.ones(2, bool); a['prediction_valid'] = np.ones((2,1), bool)
    lp = e.h4_factored_preference_log_probabilities(a['component_logits'])
    assert lp[0, positive_class] == lp[1, positive_class] == 0.
    r = e.h4_factored_preference_score_sums(**a)
    assert r['model']['OVR_AUC'][('UP','DOWN','UNRESOLVED')[positive_class]]['AUC'] == 1.
    assert np.isfinite(r['model']['NLL_sum'])
    if positive_class == 0:
        assert r['conditional_UP_DOWN']['model']['UP_AUC'] == 1.
        assert np.exp(-np.logaddexp(0.,-a['component_logits'][:,1].astype(np.float64))).tolist() == [1.,1.]


@pytest.mark.parametrize('components', [[[10.,-10.],[0.,10.]], [[-10.,20.],[10.,2.]]])
def test_h4_factored_UP_OVR_rank_is_joint_posterior_not_either_raw_component(components):
    a = h4_factored_score_fixture(); a['component_logits'] = np.array(components, np.float32)
    a['target_class'] = np.array([1,0], np.int64); a['target_known'] = np.ones(2,bool)
    a['prediction_valid'] = np.ones((2,1),bool)
    assert e.h4_factored_preference_score_sums(**a)['model']['OVR_AUC']['UP']['AUC'] == 1.


def test_h4_factored_extreme_F32_primitives_have_normalized_F64_posterior_and_proper_scores():
    a = h4_factored_score_fixture(); limit = np.finfo(np.float32).max
    a['component_logits'][:] = [[limit,limit],[limit,-limit],[-limit,limit],[-limit,-limit],[limit,0.]]
    lp = e.h4_factored_preference_log_probabilities(a['component_logits'])
    assert lp.dtype == np.float64 and lp.shape == (5,3) and np.isfinite(lp).all()
    assert np.allclose(np.exp(lp).sum(axis=1), 1., rtol=0., atol=4*np.finfo(np.float64).eps)
    r = e.h4_factored_preference_score_sums(**a)
    assert np.isfinite(r['model']['NLL_sum']) and np.isfinite(r['model']['multiclass_Brier_sum'])
    assert e.h4_factored_preference_log_probabilities(np.empty((0,2), np.float32)).shape == (0,3)


def test_h4_factored_no_support_and_one_class_keep_proper_unknown():
    a = h4_factored_score_fixture(); a['prediction_valid'][:] = False; a['component_logits'][:] = np.nan
    r = e.h4_factored_preference_score_sums(**a)
    assert r['model']['NLL_sum'] is None and r['known_unavailable_rows'] == 4
    assert r['prediction_counts']['unavailable'] == 5 and r['conditional_UP_DOWN']['model']['NLL'] is None
    assert r['joint_NLL_chain_rule']['model']['event_NLL_sum'] is None
    a = h4_factored_score_fixture(); a['target_known'][:] = False; a['target_class'][:] = -1
    r = e.h4_factored_preference_score_sums(**a)
    assert r['true_class_counts'] == [0,0,0] and r['model']['multiclass_Brier'] is None
    a['target_known'][0] = True; a['target_class'][0] = 2
    r = e.h4_factored_preference_score_sums(**a)
    assert all(v['AUC'] is None for v in r['model']['OVR_AUC'].values())
    assert r['conditional_UP_DOWN']['model']['NLL_sum'] is None
    assert r['joint_NLL_chain_rule']['model']['conditional_side_NLL_sum'] == 0.


@pytest.mark.parametrize('bad', ['dtype','shape','valid_shape','valid_dtype','label_dtype','known_dtype','known_class',
    'unknown_class','valid_nan','valid_inf','prior_seal','prior_counts','prior_probabilities','initial_dtype','initial_shape','initial_value'])
def test_h4_factored_rejects_invalid_primitives_masks_prior_or_initial_before_scoring(bad):
    a = h4_factored_score_fixture()
    if bad == 'dtype': a['component_logits'] = a['component_logits'].astype(np.float64)
    if bad == 'shape': a['component_logits'] = a['component_logits'][:, :1]
    if bad == 'valid_shape': a['prediction_valid'] = a['prediction_valid'][:,0]
    if bad == 'valid_dtype': a['prediction_valid'] = a['prediction_valid'].astype(np.int8)
    if bad == 'label_dtype': a['target_class'] = a['target_class'].astype(np.int8)
    if bad == 'known_dtype': a['target_known'] = a['target_known'].astype(np.int8)
    if bad == 'known_class': a['target_class'][0] = 3
    if bad == 'unknown_class': a['target_class'][4] = 2
    if bad == 'valid_nan': a['component_logits'][0,0] = np.nan
    if bad == 'valid_inf': a['component_logits'][4,1] = np.inf
    if bad == 'prior_seal': a['class_prior']['rows'] += 1
    if bad == 'prior_counts': a['class_prior']['class_counts'][0] = True
    if bad == 'prior_probabilities': a['class_prior']['probabilities'] = [.5,.25,.25]
    if bad.startswith('prior_') and bad != 'prior_seal':
        a['class_prior'] = e._seal({k:v for k,v in a['class_prior'].items() if k!='contract_sha256'})
    if bad == 'initial_dtype': a['initial_component_logits_float32'] = np.zeros(2,np.float64)
    if bad == 'initial_shape': a['initial_component_logits_float32'] = np.zeros((1,2),np.float32)
    if bad == 'initial_value': a['initial_component_logits_float32'] = np.ones(2,np.float32)
    with pytest.raises(ValueError): e.h4_factored_preference_score_sums(**a)


def test_h4_factored_scoring_is_pure_no_IO_fit_or_mutation(monkeypatch):
    a = h4_factored_score_fixture(); before = copy.deepcopy(a)
    a['initial_component_logits_float32'] = np.zeros(2,np.float32)
    def forbidden(*args, **kwargs): pytest.fail('unexpected IO or statistics fit')
    monkeypatch.setattr('builtins.open', forbidden)
    monkeypatch.setattr(np, 'load', forbidden); monkeypatch.setattr(np, 'save', forbidden)
    monkeypatch.setattr(e, 'fit_h4_preference_class_prior', forbidden)
    r = e.h4_factored_preference_score_sums(**a)
    for key, value in before.items():
        if isinstance(value,np.ndarray): assert np.array_equal(value,a[key],equal_nan=True)
        else: assert value == a[key]
    assert r['encoded_INITIAL']['NLL_sum'] == pytest.approx(r['own_FIT_prior']['NLL_sum'], abs=2e-15)
    assert r['joint_NLL_chain_rule']['separate_side_count_normalization'] is False
    assert r['forecast_rule_changed'] is False and r['predictive_edge_proven'] is False


@pytest.mark.parametrize('sign', [-1., 1.])
def test_h4_factored_zero_event_extreme_finite_side_has_strict_UNRESOLVED_winner(sign):
    a = h4_factored_score_fixture()
    a['component_logits'][:] = [0., sign * np.finfo(np.float32).max]
    # For every finite s both conditional probabilities are strictly below one:
    # e=0 gives P_UNRES=1/2, strictly above either joint directional probability.
    r = e.h4_factored_preference_score_sums(**a)
    assert r['prediction_counts'] == {'UP':0, 'DOWN':0, 'UNRESOLVED':5, 'exact_tie':0, 'unavailable':0}



def h4_factored_path_score_fixture():
    from gx1.models import native_m5_conditional_direction_v1 as owner
    _, a = h4_path_score_fixture(); original = copy.deepcopy(a['predictions']); oldspec = a['model_contract']
    spec = {k:copy.deepcopy(v) for k,v in oldspec.items() if k not in ('contract_sha256','initial_logits_float32')}
    spec.update(schema_version=owner.H4_FACTORED_PREFERENCE_MODEL_SCHEMA,model_function=owner.H4_FACTORED_PREFERENCE_MODEL_FUNCTION,
        parent_model_contract_sha256=oldspec['contract_sha256'],factorization_design_ref=owner.H4_FACTORIZATION_DESIGN_REF,
        component_order=list(owner.H4_PREFERENCE_COMPONENTS),initial_component_logits_float32=[0.,0.])
    own = {k:v.copy() for k,v in original.items() if k!='h4_preference_logits'}
    own['h4_preference_component_logits'] = np.array([[2,3],[2,-3],[2,3],[-1,0],[2,-3],[2,0],[2,-3],[np.nan,np.nan],[2,3],[2,3]],np.float32)
    a.update(predictions=own,prediction_array_headers=_relative_score_headers(own),model_contract=e._seal(spec),
        matched_original_predictions=original,matched_original_array_headers=_relative_score_headers(original),matched_original_model_contract=oldspec)
    return a


def test_h4_factored_paths_reuse_exact_old_cohorts_controls_and_q90_core():
    _, old = h4_path_score_fixture(); expected = e.review_h4_preference_outputs(**old)
    a = h4_factored_path_score_fixture(); r = e.review_h4_factored_preference_outputs(**a)
    assert r['full_axis_support'] == expected['full_axis_support']
    assert r['primary_path_comparison'] == expected['primary_path_comparison']
    assert r['dependence_diagnostic'] == expected['dependence_diagnostic']
    for name in e._H4_PATH_CONTROLS: assert r['frozen_directional_references'][name] == expected['frozen_directional_references'][name]
    matched = r['frozen_directional_references']['matched_original_H4_joint_three_class']
    assert matched['H1_sign_projection_used'] is False and matched['original_proper'] == expected['proper']
    assert matched['original_encoded_INITIAL'] == expected['encoded_INITIAL_reference']
    assert matched['common_directional_rows'] == 5 and len(r['frozen_directional_references']) == 8
    pure = e.h4_factored_preference_score_sums(component_logits=a['predictions']['h4_preference_component_logits'],
        prediction_valid=a['predictions']['h4_preference_prediction_valid'],target_class=a['targets']['preference_class'],
        target_known=a['targets']['preference_mask'],class_prior=a['fit_class_prior'])
    assert r['proper'] == pure and r['encoded_INITIAL_reference'] == pure['encoded_INITIAL']


@pytest.mark.parametrize('side', [-np.finfo(np.float32).max,0.,np.finfo(np.float32).max])
def test_h4_factored_report_and_score_share_exact_extreme_joint_winner(side):
    a = h4_factored_path_score_fixture(); a['predictions']['h4_preference_component_logits'][:] = [0.,side]
    a['prediction_array_headers'] = _relative_score_headers(a['predictions'])
    r = e.review_h4_factored_preference_outputs(**a)
    assert r['proper']['prediction_counts'] == {'UP':0,'DOWN':0,'UNRESOLVED':9,'exact_tie':0,'unavailable':1}
    assert r['primary_path_comparison']['combined_UP_DOWN']['issues'] == 0
    assert r['dependence_diagnostic']['missed_or_unavailable_complete_legs'] == 3


def h4_factored_comparative_fixture():
    a = h4_factored_path_score_fixture(); fit = h4_preference_prior_fixture(); targets = fit['targets']
    oldfit = {k:targets[k].copy() for k in ('issue_ns','source_rows')}
    oldfit.update(h4_preference_logits=h4_score_fixture()['logits'],h4_preference_prediction_valid=np.ones((5,1),bool))
    ownfit = {k:v.copy() for k,v in oldfit.items() if k!='h4_preference_logits'}
    ownfit['h4_preference_component_logits'] = h4_factored_score_fixture()['component_logits']
    own = {'FIT_PASS001':copy.deepcopy(ownfit),'FIT_PASS002':copy.deepcopy(ownfit),'SCORE':a['predictions']}
    old = {'FIT_PASS001':copy.deepcopy(oldfit),'FIT_PASS002':copy.deepcopy(oldfit),'SCORE':a['matched_original_predictions']}
    return dict(own_predictions_by_population=own,original_predictions_by_population=old,
        own_prediction_array_headers_by_population={k:_relative_score_headers(v) for k,v in own.items()},
        original_prediction_array_headers_by_population={k:_relative_score_headers(v) for k,v in old.items()},
        targets_by_population={'FIT':targets,'SCORE':a['targets']},
        target_certificates_by_population={'FIT':fit['target_certificate'],'SCORE':a['target_certificate']},
        fit_task_contract=a['fit_task_contract'],fit_class_prior=a['fit_class_prior'],model_contract=a['model_contract'],
        original_model_contract=a['matched_original_model_contract'],provenance={'design':a['provenance']['design']},max_rows=10)


def test_h4_factored_comparison_keeps_both_passes_all_months_and_paired_known_masks():
    a = h4_factored_comparative_fixture(); old = a['original_predictions_by_population']['SCORE'];old['h4_preference_prediction_valid'][0] = False
    a['provenance']['nested_packets']={'array_refs':[{'path':'/synthetic/old.npz','sha256':'3'*64}],'model_schema':'authentic_three_class'}
    a['original_prediction_array_headers_by_population']['SCORE'] = _relative_score_headers(old)
    r = e.h4_factored_preference_comparative_scores(**a); assert set(r['populations']) == {'FIT_PASS001','FIT_PASS002','SCORE'}
    score = r['populations']['SCORE']; assert score['paired_known_valid_rows'] == 6 and score['UNKNOWN_rows'] == 2
    pair = score['paired_joint_proper']; assert pair['own']['known_count'] == pair['original_H4']['known_count'] == 6
    assert pair['own_minus_original']['NLL'] == pair['own']['NLL']-pair['original_H4']['NLL']
    side = score['paired_conditional_UP_DOWN']; assert side['own']['known_count'] == side['original_H4']['known_count'] == 3
    assert side['own']['UP_count'] == side['original_H4']['UP_count'] == 1
    assert all(v['per_UTC_month'] for v in r['populations'].values())
    assert r['all_fixed_passes_and_UTC_months_reported'] and r['original_three_logit_packets_reinterpreted_as_components'] is False
    assert r['NN_forwards'] == r['model_fits'] == r['target_statistics_fits'] == 0


def test_h4_factored_comparison_all_true_UNRES_or_unavailable_has_UNKNOWN_conditional():
    a = h4_factored_comparative_fixture()
    for packets in (a['own_predictions_by_population'],a['original_predictions_by_population']):
        for packet in packets.values():packet['h4_preference_prediction_valid'][:] = False
    for key,packets in (('own_prediction_array_headers_by_population',a['own_predictions_by_population']),
            ('original_prediction_array_headers_by_population',a['original_predictions_by_population'])):
        a[key] = {k:_relative_score_headers(v) for k,v in packets.items()}
    r = e.h4_factored_preference_comparative_scores(**a)
    for report in r['populations'].values():
        assert report['paired_known_valid_rows'] == 0
        assert report['paired_joint_proper']['own_minus_original'] == {'NLL':None,'multiclass_Brier':None}
        assert report['paired_conditional_UP_DOWN']['own_minus_original'] == {'NLL':None,'two_class_Brier':None}
        assert report['original_H4_full_support']['prediction_counts']['unavailable'] == report['full_rows']


@pytest.mark.parametrize('bad',['original_Nx2','original_axis','own_header','target_class','parent_contract','population_missing'])
def test_h4_factored_comparison_rejects_relabel_or_axis_contract_drift(bad):
    a = h4_factored_comparative_fixture()
    if bad=='original_Nx2':
        p=a['original_predictions_by_population']['SCORE'];p['h4_preference_logits']=p['h4_preference_logits'][:,:2]
        a['original_prediction_array_headers_by_population']['SCORE']=_relative_score_headers(p)
    if bad=='original_axis':a['original_predictions_by_population']['FIT_PASS001']['source_rows'][0] += 1
    if bad=='own_header':a['own_prediction_array_headers_by_population']['SCORE']['h4_preference_component_logits']['sha256']='0'*64
    if bad=='target_class':a['targets_by_population']['SCORE']['preference_class'][0]=2
    if bad=='parent_contract':a['model_contract']['parent_model_contract_sha256']='0'*64
    if bad=='population_missing':del a['original_predictions_by_population']['FIT_PASS002']
    with pytest.raises(ValueError):e.h4_factored_preference_comparative_scores(**a)


def test_h4_factored_report_and_comparison_no_IO_refit_or_mutation(monkeypatch):
    a=h4_factored_path_score_fixture();b=h4_factored_comparative_fixture();before=copy.deepcopy((a,b))
    monkeypatch.setattr(np,'load',lambda *args,**kwargs:pytest.fail('payload IO'))
    monkeypatch.setattr(e,'fit_h4_preference_class_prior',lambda **kwargs:pytest.fail('prior refit'))
    e.review_h4_factored_preference_outputs(**a);e.h4_factored_preference_comparative_scores(**b)
    for current,old in zip((a,b),before):
        def unchanged(left,right):
            if isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
            elif isinstance(left,dict):
                assert set(left)==set(right)
                for key in left:unchanged(left[key],right[key])
            elif isinstance(left,(list,tuple)):
                assert len(left)==len(right)
                for l,r in zip(left,right):unchanged(l,r)
            else:assert left==right
        unchanged(current,old)



def test_h4_factored_comparison_reports_each_UTC_month_without_dropping_UNKNOWN():
    a=h4_factored_comparative_fixture();target=a['targets_by_population']['SCORE'];delta=31*24*60*60*1_000_000_000
    target['issue_ns'][5:] += delta
    target['preference_available_ns'][5:][target['preference_mask'][5:]] += delta
    for key in ('own_predictions_by_population','original_predictions_by_population'):
        a[key]['SCORE']['issue_ns']=target['issue_ns'].copy()
    for key,packets in (('own_prediction_array_headers_by_population',a['own_predictions_by_population']),
            ('original_prediction_array_headers_by_population',a['original_predictions_by_population'])):
        a[key]['SCORE']=_relative_score_headers(packets['SCORE'])
    cert=a['target_certificates_by_population']['SCORE'];cert['array_headers']=_relative_score_headers(target)
    cert['issue_ns_sha256']=e.metrics.digest(target['issue_ns'])
    a['target_certificates_by_population']['SCORE']=e._seal({k:v for k,v in cert.items() if k!='contract_sha256'})
    report=e.h4_factored_preference_comparative_scores(**a)['populations']['SCORE']
    assert set(report['per_UTC_month'])=={'2022-01','2022-02'}
    assert sum(x['full_rows'] for x in report['per_UTC_month'].values())==report['full_rows']==10
    assert all(x['UNKNOWN_rows']==1 and x['known_rows']==4 for x in report['per_UTC_month'].values())



def h4_fit_target_alignment_fixture(*, months=False):
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    a=fit_mtf_geometry_fixture();source={k:np.concatenate((v,v,v),axis=0)[:(13 if months else 10)].copy() for k,v in a['source_arrays'].items()}
    n=len(source['issue_ns']);known=np.arange(n)<n-1
    dates=['2021-01-01','2021-01-02',*('2021-'+str(m).zfill(2)+'-01' for m in range(2,13))]
    issue=np.asarray(dates,dtype='datetime64[ns]').astype(np.int64) if months else np.arange(n,dtype=np.int64)*e.TICK_NS+1609459200000000000
    source['issue_ns']=issue;source['source_rows']=np.arange(100,100+n,dtype=np.int64)
    source['endpoint_ns']=issue[:,None]+np.asarray(issue_path_contract()['horizon_minutes'],np.int64)*60_000_000_000
    source['path_observed'][:]=True;source['path_observed'][-1]=False;source['path_observed'][-1,3]=True
    source['scale_known'][:]=True;source['scale_known'][-1,3]=False;source['path_mature'][:]=True
    for field in ('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper'):
        source[field+'_atr']=np.full((n,5,2),np.nan,np.float64)
    for i in range(n-1):
        mfe_relation=(i%9)//3-1;mae_relation=i%3-1
        source['mfe_atr'][i,:,0]=2+mfe_relation;source['mfe_atr'][i,:,1]=2
        source['pre_mfe_mae_lower_atr'][i]=.5
        source['pre_mfe_mae_upper_atr'][i,:,0]=2+mae_relation;source['pre_mfe_mae_upper_atr'][i,:,1]=2
    source['mfe_atr'][0,:,0]=-1.
    for field in ('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper'):source[field+'_bps']=source[field+'_atr']*10.
    source['mfe_bps'][-1,3]=[-2.,4.];source['pre_mfe_mae_lower_bps'][-1,3]=[.5,1.]
    source['pre_mfe_mae_upper_bps'][-1,3]=[2.,3.]
    source['regression'][:]=np.nan;source['regression_mask'][:]=False;source['regression_available_ns'][:]=-1
    usable=source['path_observed']&source['scale_known']
    for col,c in enumerate(a['source_schema']['regression']):
        if c['field'] not in source:continue
        j,side=c['index'];source['regression'][:,col]=source[c['field']][:,j,side]
        source['regression_mask'][:,col]=usable[:,j]
        source['regression_available_ns'][:,col]=np.where(usable[:,j],source['endpoint_ns'][:,j],-1)
    level_ref={'path':'/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/RAW_001/F1_FIT_LEVELS.json',
        'sha256':'9feec8e9cc01de7566483f44b54f51ac491ecc5bcc377b75cddb624374bbc5a7'}
    schema=e._seal({**{k:v for k,v in a['source_schema'].items() if k!='contract_sha256'},'levels':level_ref})
    cert=copy.deepcopy(a['source_certificate']);cert.update(rows=n,levels=level_ref,target_contract_sha256=schema['contract_sha256'],
        issue_ns_sha256=e.metrics.digest(issue),source_rows_sha256=e.metrics.digest(source['source_rows']),
        original_arrays={'path':'/synthetic/originalFIT.npz','sha256':'7'*64},original_certificate={'path':'/synthetic/originalFIT.json','sha256':'8'*64},
        array_headers=_relative_score_headers(source))
    mf=source['mfe_atr'][known,3];ma=source['pre_mfe_mae_upper_atr'][known,3]
    up=(mf[:,0]>mf[:,1])&(ma[:,0]<ma[:,1]);down=(mf[:,0]<mf[:,1])&(ma[:,0]>ma[:,1])
    counts=[int(up.sum()),int(down.sum()),int((~(up|down)).sum())]
    task=e.h4_preference_fit_contract(source_certificate=cert,source_certificate_ref=a['provenance']['source_certificate'],
        source_schema=schema,source_schema_ref=a['provenance']['source_schema'],fit_cutoff_ns=cert['upper_ns'],
        expected_class_counts=counts,design_ref={'path':'/synthetic/originalH4design.json','sha256':'5'*64})
    targets,target_cert=e.project_h4_preference_fit_targets(source_arrays={k:source[k] for k in e._H4_PREFERENCE_SOURCE_KEYS},
        source_certificate=cert,source_schema=schema,task_contract=task,max_rows=n)
    task_ref={'path':'/synthetic/H4task.json','sha256':e.hashlib.sha256((json.dumps(task,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()}
    prior=e.fit_h4_preference_class_prior(targets=targets,target_certificate=target_cert,task_contract=task,task_contract_ref=task_ref,max_rows=n)
    levels=np.broadcast_to(np.array([.25,.5,1.,2.],np.float64),(5,2,4)).copy();level_known=np.ones((5,2,4),bool)
    support={name:{'total_rows':n,'observed_ATR_rows':int(known.sum()),'positive':int((mf[:,side]>0).sum()),
        'zero':int((mf[:,side]==0).sum()),'negative':int((mf[:,side]<0).sum()),'unknown':1,'status':'OBSERVED_POSITIVE_FIT_QUANTILES'} for side,name in enumerate(('UP','DOWN'))}
    fixed=e._seal({'schema_version':'gx1_native_m5_price_path_dataset_v1_fit_levels','fold_id':'F1',
        'target_contract_sha256':issue_path_contract()['contract_sha256'],'timeframes':list(e.TIMEFRAMES),'side_order':['UP','DOWN'],
        'level_names':['q25','q50','q75','q90'],'quantiles':[.25,.5,.75,.9],'quantile_method':'numpy.linear',
        'domain':'strictly_positive_mfe_atr','score_labels_used':False,'model_fit':False,'prior_fit':False,'normalization_fit':False,
        'nonpositive_rows_retained_as_negative_event_examples':True,'fit_cutoff_ns':task['fit_cutoff_ns'],
        'fit_issue_ns_sha256':task['issue_ns_sha256'],'fit_source_rows_sha256':task['source_rows_sha256'],
        'original_population':{'arrays':cert['original_arrays'],'certificate':cert['original_certificate'],'issue_ns_sha256':task['issue_ns_sha256'],
            'source_rows_sha256':task['source_rows_sha256'],'lower_ns':task['lower_ns'],'upper_ns':task['fit_cutoff_ns'],'rows':n},
        'level_known':level_known.tolist(),'levels_atr':levels.tolist(),'level_known_sha256':e.metrics.digest(level_known),
        'levels_array_sha256':e.metrics.digest(levels),'support':{'H4':support}})
    provenance={**{k:a['provenance'][k] for k in ('source_arrays','source_certificate','source_schema')},'fit_task_contract':task_ref,
        'fit_target_certificate':{'path':'/synthetic/H4cert.json','sha256':'6'*64},'fit_class_prior':{'path':'/synthetic/H4prior.json','sha256':'9'*64},
        'fixed_levels':level_ref,'design':{'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FIT_TARGET_PATH_ALIGNMENT_DESIGN_V002.json',
            'sha256':'5fc02e3872bd732153d40f308618b65d348ac52606308ccf4f115787147160fd'}}
    return dict(source_arrays=source,source_array_headers=cert['array_headers'],source_certificate=cert,source_schema=schema,
        targets=targets,target_certificate=target_cert,fit_task_contract=task,fit_class_prior=prior,fixed_levels=fixed,
        fixed_quantiles=[0,.5,.9,.95,.99,1],provenance=provenance,max_rows=n)


def test_h4_alignment_hand_oracle_all_nine_relations_cached_classes_and_UNRES_components():
    a=h4_fit_target_alignment_fixture();r=e.review_h4_fit_target_path_alignment(**a);g=r['global']
    assert r['full_rows']==10 and r['known_rows']==9 and r['UNKNOWN_rows']==1 and r['class_counts']==[1,1,7]
    table=g['MFE_UP_vs_DOWN_by_MAE_upper_UP_vs_DOWN']
    assert all(table[mf][ma]['full_rows']==1 for mf in ('LESS','EQUAL','GREATER') for ma in ('LESS','EQUAL','GREATER'))
    assert table['GREATER']['LESS']['class_counts']=={'UP':1,'DOWN':0,'UNRESOLVED':0,'UNKNOWN':0}
    assert table['LESS']['GREATER']['class_counts']=={'UP':0,'DOWN':1,'UNRESOLVED':0,'UNKNOWN':0}
    assert {k:v['full_rows'] for k,v in g['UNRESOLVED_components'].items()}=={'conflict':2,'partial_tie':4,'full_tie':1}
    assert sum(v['full_rows'] for v in g['UNRESOLVED_components'].values())==r['class_counts'][2]
    paths=g['strata']['all_known']['path_units'];assert paths['atr']['both_sides']['UP']['mfe']['negative_count']==1
    assert paths['atr']['both_sides']['UP']['mfe']['mean']==pytest.approx(16/9)
    assert paths['bps']['both_sides']['UP']['mfe']['mean']==pytest.approx(160/9)
    assert paths['atr']['both_sides']['DOWN']['pre_mfe_mae_lower']['mean']==.5
    assert paths['atr']['both_sides']['DOWN']['pre_mfe_mae_upper']['mean']==2.
    assert r['cached_class_formula_verified_without_projection'] and r['HINDSIGHT'] and r['overlapping_four_hour_issues_not_independent']


def test_h4_alignment_observed_UNKNOWN_bps_is_preserved_while_ATR_stays_missing():
    r=e.review_h4_fit_target_path_alignment(**h4_fit_target_alignment_fixture());unknown=r['global']['strata']['UNKNOWN'];units=unknown['path_units']
    assert unknown['full_rows']==1 and unknown['class_counts']['UNKNOWN']==1
    assert units['atr']['observed_rows']==0 and units['atr']['missing_rows']==1
    assert units['atr']['both_sides']['UP']['mfe']['mean'] is None
    assert units['bps']['observed_rows']==1 and units['bps']['observed_class_counts']['UNKNOWN']==1
    assert units['bps']['both_sides']['UP']['mfe']['mean']==-2. and units['bps']['both_sides']['DOWN']['mfe']['mean']==4.
    assert r['global']['support']['path_units']['atr']['observed_rows']==9
    assert r['global']['support']['path_units']['bps']['observed_rows']==10
    assert r['global']['mask_observations']['path_observed_scale_unknown']==1
    known=r['global']['strata']['all_known']['path_units'];missing=units['atr']['both_sides']['UP']['pre_mfe_mae_bound_width']
    assert (known['atr']['both_sides']['UP']['pre_mfe_mae_bound_width']['mean']==1.5
        and known['bps']['both_sides']['UP']['pre_mfe_mae_bound_width']['mean']==15.
        and units['bps']['both_sides']['UP']['pre_mfe_mae_bound_width']['mean']==1.5
        and units['bps']['both_sides']['DOWN']['pre_mfe_mae_bound_width']['mean']==2.
        and missing['count']==0 and missing['mean'] is None and all(q['value'] is None for q in missing['quantiles']))


def test_h4_alignment_every_frozen_positive_MFE_level_is_nested_ge_and_keeps_both_sides():
    a=h4_fit_target_alignment_fixture();r=e.review_h4_fit_target_path_alignment(**a);groups=r['global']['fixed_positive_MFE_level_groups']
    for side,name in enumerate(('UP','DOWN')):
        assert list(groups[name])==['q25','q50','q75','q90']
        previous=10
        for index,level in enumerate(groups[name]):
            cell=groups[name][level];expected=int((a['source_arrays']['mfe_atr'][:,3,side]>=a['fixed_levels']['levels_atr'][3][side][index]).sum())
            assert cell['full_rows']==expected<=previous;previous=expected
            assert sum(cell['class_counts'].values())==expected and cell['UNKNOWN_rows']==0
            assert set(cell['path_units']['atr']['both_sides'])=={'UP','DOWN'}
            assert cell['comparison']=='MFE_ATR>=fixed_F1_positive_MFE_level'
    assert groups['UP']['q75']['full_rows']==8 and groups['UP']['q90']['full_rows']==6


def test_h4_alignment_all_twelve_months_use_same_F1_levels_and_empty_stats_stay_null():
    a=h4_fit_target_alignment_fixture(months=True);r=e.review_h4_fit_target_path_alignment(**a);months=r['per_UTC_month']
    assert set(months)=={'2021-'+str(m).zfill(2) for m in range(1,13)}
    assert sum(v['support']['full_rows'] for v in months.values())==13
    for month in months.values():
        assert set(month['strata'])==set(r['global']['strata'])
        for side in ('UP','DOWN'):
            for level in ('q25','q50','q75','q90'):
                assert month['fixed_positive_MFE_level_groups'][side][level]['fixed_level_ATR']==r['global']['fixed_positive_MFE_level_groups'][side][level]['fixed_level_ATR']
    assert months['2021-12']['support']['UNKNOWN_rows']==1
    assert months['2021-12']['strata']['all_known']['path_units']['atr']['both_sides']['UP']['mfe']['mean'] is None


@pytest.mark.parametrize('bad',['source_digest','source_header','bps_unknown_payload','bps_MAE_bounds','nonH4_alias','available_clock',
    'target_digest','target_mask','target_labels','levels_ref','levels_seal','levels_values','levels_support','quantiles','design_ref','SCORE_role'])
def test_h4_alignment_rejects_bound_source_target_level_or_scope_drift(bad):
    a=h4_fit_target_alignment_fixture();s=a['source_arrays']
    if bad=='source_digest':s['mfe_bps'][0,3,0] += 1
    if bad=='source_header':a['source_array_headers']['mfe_bps']['shape']=[10,5,1]
    if bad=='bps_unknown_payload':s['mfe_bps'][-1,0,0]=0.
    if bad=='bps_MAE_bounds':s['pre_mfe_mae_lower_bps'][0,3,0]=-1.
    if bad=='nonH4_alias':s['regression'][0,1] += 1
    if bad=='available_clock':s['regression_available_ns'][0,8] -= e.TICK_NS
    if bad in ('bps_unknown_payload','bps_MAE_bounds','nonH4_alias','available_clock'):
        a['source_array_headers']=_relative_score_headers(s);a['source_certificate']['array_headers']=a['source_array_headers']
    if bad=='target_digest':a['targets']['preference_class'][0]=0
    if bad=='target_mask':a['targets']['preference_mask'][-1]=True
    if bad=='target_labels':a['targets']['preference_class'][6]=2
    if bad=='levels_ref':a['provenance']['fixed_levels']={**a['provenance']['fixed_levels'],'sha256':'0'*64}
    if bad=='levels_seal':a['fixed_levels']['levels_atr'][3][0][0] += .1
    if bad=='levels_values':a['fixed_levels']['levels_atr'][3][0][0]=-1.
    if bad=='levels_support':a['fixed_levels']['support']['H4']['UP']['observed_ATR_rows'] -= 1
    if bad in ('levels_values','levels_support'):a['fixed_levels']=e._seal({k:v for k,v in a['fixed_levels'].items() if k!='contract_sha256'})
    if bad=='quantiles':a['fixed_quantiles']=[0,.5,1]
    if bad=='design_ref':a['provenance']['design']={**a['provenance']['design'],'sha256':'0'*64}
    if bad=='SCORE_role':a['source_certificate']['population_role']='SCORE'
    with pytest.raises(ValueError):e.review_h4_fit_target_path_alignment(**a)


def test_h4_alignment_reuses_cached_targets_levels_without_IO_projection_refit_or_mutation(monkeypatch):
    a=h4_fit_target_alignment_fixture();before=copy.deepcopy(a)
    def forbidden(*args,**kwargs):pytest.fail('unexpected IO/projection/statistics fit')
    monkeypatch.setattr('builtins.open',forbidden);monkeypatch.setattr(np,'load',forbidden)
    monkeypatch.setattr(e,'project_h4_preference_fit_targets',forbidden);monkeypatch.setattr(e,'fit_h4_preference_class_prior',forbidden)
    r=e.review_h4_fit_target_path_alignment(**a)
    for key in ('source_arrays','targets'):
        for name,array in a[key].items():np.testing.assert_array_equal(array,before[key][name])
    for key in a:
        if key not in ('source_arrays','targets'):assert a[key]==before[key]
    assert r['cached_source_arrays_consumed']==15 and r['cached_target_arrays_consumed']==5
    assert all(r[k]==0 for k in ('target_projections','new_target_materializations','target_statistics_fits','level_fits','normalization_fits',
        'model_fits','model_constructions','NN_forwards','optimizer_updates','SCORE_rows','TEST_rows'))
    assert r['contract_sha256']==e._sha({k:v for k,v in r.items() if k!='contract_sha256'})



def h4_fit_level_class_fixture(*,months=False):
    a=h4_fit_target_alignment_fixture(months=months);a['level_class_intersections']=True
    a['provenance']['design']={'path':'/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FIT_LEVEL_CLASS_PATH_DESIGN_001.json',
        'sha256':'c07591acd0685317054fa1dd319af0cae8f44f59cb3d408f430664d09ddb2869'}
    return a


def test_h4_level_class_UNRES_MAE_intersection_differs_from_whole_fixed_group():
    r=e.review_h4_fit_target_path_alignment(**h4_fit_level_class_fixture())
    group=r['global']['fixed_positive_MFE_level_groups']['UP']['q90'];unresolved=group['class_strata']['UNRESOLVED']
    assert r['schema_version']=='gx1_H4_FIT_level_class_path_intersections_v1' and r['level_class_intersections'] is True
    assert group['full_rows']==6 and unresolved['full_rows']==5 and unresolved['class_counts']['UNRESOLVED']==5
    assert group['path_units']['atr']['both_sides']['UP']['pre_mfe_mae_upper']['mean']==2.
    assert unresolved['path_units']['atr']['both_sides']['UP']['pre_mfe_mae_upper']['mean']==pytest.approx(11/5)
    assert unresolved['path_units']['bps']['both_sides']['UP']['pre_mfe_mae_upper']['mean']==22.
    assert unresolved['path_units']['atr']['both_sides']['UP']['pre_mfe_mae_bound_width']['mean']==pytest.approx(1.7)
    assert unresolved['path_units']['bps']['both_sides']['UP']['pre_mfe_mae_bound_width']['mean']==17.
    assert unresolved['path_units']['atr']['both_sides']['UP']['mfe']['mean']==pytest.approx(12/5)
    assert unresolved['path_units']['atr']['both_sides']['DOWN']['mfe']['mean']==2.


def test_h4_level_class_support_is_exactly_additive_for_every_level_month_and_unit():
    r=e.review_h4_fit_target_path_alignment(**h4_fit_level_class_fixture(months=True))
    assert len(r['per_UTC_month'])==12
    for pop in (r['global'],*r['per_UTC_month'].values()):
        for side in ('UP','DOWN'):
            for group in pop['fixed_positive_MFE_level_groups'][side].values():
                parts=group['class_strata'];assert set(parts)=={'UP','DOWN','UNRESOLVED','UNKNOWN'}
                assert sum(v['full_rows'] for v in parts.values())==group['full_rows']
                for label in parts:assert parts[label]['full_rows']==group['class_counts'][label]
                for unit in ('atr','bps'):
                    assert sum(v['path_units'][unit]['observed_rows'] for v in parts.values())==group['path_units'][unit]['observed_rows']
                    assert sum(v['path_units'][unit]['missing_rows'] for v in parts.values())==group['path_units'][unit]['missing_rows']
                    for part in parts.values():
                        for direction in ('UP','DOWN'):
                            for metric in ('mfe','pre_mfe_mae_lower','pre_mfe_mae_upper','pre_mfe_mae_bound_width'):
                                assert part['path_units'][unit]['both_sides'][direction][metric]['count']==part['path_units'][unit]['observed_rows']


def test_h4_level_class_empty_UNKNOWN_intersections_keep_null_without_erasing_observed_bps():
    r=e.review_h4_fit_target_path_alignment(**h4_fit_level_class_fixture())
    assert r['level_class_intersection_scope'].startswith('UNKNOWN_is_structurally_empty_from_known_MFE_ATR_eligibility')
    assert r['global']['strata']['UNKNOWN']['path_units']['bps']['observed_rows']==1
    assert r['global']['strata']['UNKNOWN']['path_units']['atr']['observed_rows']==0
    for side in ('UP','DOWN'):
        for group in r['global']['fixed_positive_MFE_level_groups'][side].values():
            unknown=group['class_strata']['UNKNOWN'];assert unknown['full_rows']==0
            for unit in ('atr','bps'):
                assert unknown['path_units'][unit]['observed_rows']==unknown['path_units'][unit]['missing_rows']==0
                for direction in ('UP','DOWN'):
                    for summary in unknown['path_units'][unit]['both_sides'][direction].values():
                        assert summary['count']==0 and summary['mean'] is None and summary['min'] is None and summary['max'] is None
                        assert all(q['value'] is None for q in summary['quantiles'])


def test_h4_level_class_default_report_and_all_comparable_numerics_stay_exact():
    a=h4_fit_target_alignment_fixture();old=e.review_h4_fit_target_path_alignment(**a)
    assert e.review_h4_fit_target_path_alignment(**a,level_class_intersections=False)==old
    assert 'level_class_intersections' not in old
    new=e.review_h4_fit_target_path_alignment(**h4_fit_level_class_fixture());comparable=copy.deepcopy(new)
    del comparable['contract_sha256'];del comparable['level_class_intersections'];del comparable['level_class_intersection_scope']
    comparable['schema_version']=old['schema_version'];comparable['provenance']['design']=old['provenance']['design']
    for pop in (comparable['global'],*comparable['per_UTC_month'].values()):
        for groups in pop['fixed_positive_MFE_level_groups'].values():
            for group in groups.values():del group['class_strata']
    assert e._seal(comparable)==old


@pytest.mark.parametrize('value',[None,0,1,'true',np.bool_(True)])
def test_h4_level_class_intersections_requires_strict_bool(value):
    a=h4_fit_level_class_fixture();a['level_class_intersections']=value
    with pytest.raises(ValueError,match='H4_ALIGNMENT_LEVEL_CLASS_BOOL'):e.review_h4_fit_target_path_alignment(**a)


@pytest.mark.parametrize('crossed',['new_flag_old_design','old_flag_new_design','changed_new_design'])
def test_h4_level_class_intersections_requires_exact_mode_design_pair(crossed):
    a=h4_fit_level_class_fixture()
    if crossed=='new_flag_old_design':a['provenance']['design']=h4_fit_target_alignment_fixture()['provenance']['design']
    if crossed=='old_flag_new_design':a['level_class_intersections']=False
    if crossed=='changed_new_design':a['provenance']['design']={**a['provenance']['design'],'sha256':'0'*64}
    with pytest.raises(ValueError,match='H4_ALIGNMENT_ADOPTED_DESIGN'):e.review_h4_fit_target_path_alignment(**a)


# Exact pre-fix HEAD source stays in Git; no duplicate scorer implementation.
_DIRECTION_ALIAS_BASELINE_BLOB = '5aa8d260d0b2f267177ba7ca6b16c11cdd6f8918'
_DIRECTION_ALIAS_BASELINE_SHA256 = '9d3769571c9b5da8f9e09bf3ee17de41fa2c9db57b9981376608d7206108d586'


def _direction_alias_original_scorer():
    import ast
    import hashlib
    import subprocess
    from pathlib import Path
    source = subprocess.check_output(['git', 'cat-file', 'blob', _DIRECTION_ALIAS_BASELINE_BLOB],
                                     cwd=Path(__file__).resolve().parents[1])
    assert hashlib.sha256(source).hexdigest() == _DIRECTION_ALIAS_BASELINE_SHA256
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == 'direction_path_score_sums')
    namespace = dict(e.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 '<unedited-HEAD-direction-path-scorer>', 'exec'), namespace)
    return namespace['direction_path_score_sums']


def _direction_alias_case(kind='same_arrays'):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    from tests.test_native_m5_dynamic_transition_training_v1 import direction_score_chunk_case
    output, truth, _, _ = direction_score_chunk_case(n=9)
    # Keep genuine fixture masks/coarsening/legs/events; move clocks across a month.
    shift = int(np.datetime64('2024-01-31T23:40', 'ns').astype(np.int64)) - int(truth['issue_ns'][0])
    truth['issue_ns'] += shift
    for key in ('first_event_time_ns', 'risk_known_through_ns'):
        truth[key][truth[key] >= 0] += shift
    # One explicit unsupported quiet-direction cell exercises reference validation.
    truth['state_activity'][:, -1, 0] = True
    truth['state_activity_known'][:, -1, 0] = True
    task, stats, _ = _direction_path_metadata(truth)
    train = {}
    for key, value in output.items():
        unsupported = np.asarray(stats['prior_fit_status'][key]) == objective.DYNAMIC_PRIOR_UNFITTED_STATUS
        value[:, unsupported] = 0
        p = np.asarray(stats['prior_probability_float64'][key], np.float64)
        train[key] = np.broadcast_to(np.log(p) - np.log1p(-p), value.shape)
    own = dict(output)
    if kind == 'same_dict': own = output
    elif kind == 'copies': own = {key: value.copy() for key, value in output.items()}
    elif kind == 'one_copied_head':
        key = next(iter(output)); own[key] = output[key].copy()
    elif kind == 'near_equal_head':
        key = next(iter(output)); own[key] = output[key].copy()
        fitted = np.asarray(stats['prior_fit_status'][key]) != objective.DYNAMIC_PRIOR_UNFITTED_STATUS
        cell = int(np.flatnonzero(fitted.ravel())[0])
        flat = own[key].reshape(len(truth['issue_ns']), -1)
        flat[0, cell] = np.nextafter(flat[0, cell], np.float32(np.inf))
        assert np.allclose(own[key], output[key]) and not np.array_equal(own[key], output[key])
    elif kind == 'F64_equal_copies': own = {key: value.astype(np.float64) for key, value in output.items()}
    elif kind == 'TRAIN_same_F64_objects':
        # Even contrived literal sharing must not group TRAIN with MODEL/INITIAL.
        output = dict(train); own = dict(train)
    else: assert kind == 'same_arrays'
    return dict(model_output=output, direction_truth=truth, task_contract=task, fit_statistics=stats,
                fold_upper_ns=task['fit_cutoff_ns'],
                reference_outputs={'own_INITIAL_F32': own, 'frozen_TRAIN_F64': train}, chunk_rows=4)


def _direction_alias_digest(value, bindings=None):
    """Exact canonical JSON digest; normalize only registered path/SHA pairs."""
    import hashlib
    bindings = {} if bindings is None else bindings
    def normalized(item):
        if isinstance(item, dict):
            if set(item) == {'path', 'sha256'} and item['path'] in bindings:
                identity, digest = bindings[item['path']]
                assert item['sha256'] == digest
                return {'path': '/normalized/' + '/'.join(identity) + '.json', 'sha256': digest}
            return {key: normalized(child) for key, child in item.items()}
        if isinstance(item, list): return [normalized(child) for child in item]
        if isinstance(item, tuple): return [normalized(child) for child in item]
        return item
    digest = hashlib.sha256()
    # Pure mode already has no path bindings: avoid a second huge report tree.
    comparable = normalized(value) if bindings else value
    for part in json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(',', ':')).iterencode(comparable):
        digest.update(part.encode())
    return digest.hexdigest()


def _direction_alias_witness(monkeypatch):
    calls = {'event_capture': 0, 'two_legs': 0}
    capture, legs = e._direction_path_event_capture, e._direction_path_two_leg_counts
    def event_capture(*args, **kwargs):
        calls['event_capture'] += 1
        return capture(*args, **kwargs)
    def two_legs(*args, **kwargs):
        calls['two_legs'] += 1
        return legs(*args, **kwargs)
    monkeypatch.setattr(e, '_direction_path_event_capture', event_capture)
    monkeypatch.setattr(e, '_direction_path_two_leg_counts', two_legs)
    return calls


def _direction_alias_run(scorer, kwargs, *, streamed, prefix):
    packets, bindings, order = {}, {}, []
    def writer(reference, kind, key, packet):
        identity = (reference, kind, key)
        assert identity not in packets
        packets[identity] = _direction_alias_digest(packet)
        path = '/' + prefix + '/' + '/'.join(identity) + '.json'
        bindings[path] = (identity, packets[identity]); order.append(identity)
        return {'path': path, 'sha256': packets[identity]}
    result = scorer(**kwargs, panel_writer=writer if streamed else None)
    assert list(result['references']) == ['model', 'own_INITIAL_F32', 'frozen_TRAIN_F64']
    if streamed:
        expected = {(name, 'per_tf', tf) for name in result['references'] for tf in e.TIMEFRAMES}
        expected |= {(name, 'raw', 'M5') for name in result['references']}
        assert set(packets) == expected and len(bindings) == len(order) == 18
        assert result['panel_storage']['TF_packets'] == 15
        assert result['panel_storage']['raw_packets'] == 3
        model, own = (result['references'][key] for key in ('model', 'own_INITIAL_F32'))
        assert model['per_tf_panel_refs'] is not own['per_tf_panel_refs']
        assert model['new_objective'] is not own['new_objective']
        for tf in e.TIMEFRAMES:
            assert model['per_tf_panel_refs'][tf] is not own['per_tf_panel_refs'][tf]
            assert model['per_tf_panel_refs'][tf]['path'] != own['per_tf_panel_refs'][tf]['path']
    else:
        model, own = (result['references'][key] for key in ('model', 'own_INITIAL_F32'))
        assert model['per_tf'] is not own['per_tf']
        assert model['per_tf']['M5']['queries'] is not own['per_tf']['M5']['queries']
    summary = (_direction_alias_digest(result, bindings), packets)
    del result  # Do not retain old and new complete pure reports simultaneously.
    return summary


@pytest.mark.parametrize('streamed', [False, True], ids=['pure', 'streamed18'])
@pytest.mark.parametrize('kind', ['same_dict', 'same_arrays', 'copies', 'one_copied_head',
                                'near_equal_head', 'F64_equal_copies'])
def test_direction_path_identity_alias_matches_unedited_HEAD_complete_reports(monkeypatch, streamed, kind):
    kwargs = _direction_alias_case(kind)
    before = {key: (value.dtype.str, value.shape, value.tobytes()) for key, value in kwargs['direction_truth'].items()}
    calls = _direction_alias_witness(monkeypatch)
    original = _direction_alias_original_scorer()
    expected = _direction_alias_run(original, kwargs, streamed=streamed, prefix='head')
    expected_calls = dict(calls)
    calls.update(event_capture=0, two_legs=0)
    actual = _direction_alias_run(e.direction_path_score_sums, kwargs, streamed=streamed, prefix='new')
    assert actual == expected  # All fields, floats/counts, panels, quality and reference tags.
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    per_pass = {'event_capture': len(e.TIMEFRAMES) * len(objective.DIRECTION_PATH_STATE_HORIZONS),
                'two_legs': math.ceil(len(kwargs['direction_truth']['issue_ns']) / kwargs['chunk_rows'])}
    assert expected_calls == {key: 3 * value for key, value in per_pass.items()}
    alias = streamed and kind in ('same_dict', 'same_arrays')
    assert calls == {key: (2 if alias else 3) * value for key, value in per_pass.items()}
    assert before == {key: (value.dtype.str, value.shape, value.tobytes()) for key, value in kwargs['direction_truth'].items()}


def test_direction_path_streamed_alias_never_groups_frozen_TRAIN_even_literal_F64_sharing(monkeypatch):
    kwargs = _direction_alias_case('TRAIN_same_F64_objects')
    calls = _direction_alias_witness(monkeypatch)
    expected = _direction_alias_run(_direction_alias_original_scorer(), kwargs, streamed=True, prefix='head')
    calls.update(event_capture=0, two_legs=0)
    actual = _direction_alias_run(e.direction_path_score_sums, kwargs, streamed=True, prefix='new')
    assert actual == expected
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    assert calls['event_capture'] == 2 * len(e.TIMEFRAMES) * len(objective.DIRECTION_PATH_STATE_HORIZONS)
    assert calls['two_legs'] == 2 * math.ceil(len(kwargs['direction_truth']['issue_ns']) / kwargs['chunk_rows'])


@pytest.mark.parametrize('fault,reason', [('nonfinite_alias', 'DIRECTION_PATH_FINITE_PRIMITIVES'),
    ('wrong_alias_shape', 'DIRECTION_PATH_OUTPUT_STORAGE'),
    ('unsupported_alias', 'DIRECTION_PATH_UNFITTED_UNIFORM_REFERENCE'),
    ('nonfinite_TRAIN', 'DIRECTION_PATH_FINITE_PRIMITIVES')])
def test_direction_path_alias_preserves_validation_before_any_packet(monkeypatch, fault, reason):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    kwargs = _direction_alias_case()
    output = kwargs['model_output']; key = next(iter(output))
    if fault == 'nonfinite_alias': output[key].flat[0] = np.nan
    elif fault == 'wrong_alias_shape':
        changed = output[key][:-1]
        output[key] = kwargs['reference_outputs']['own_INITIAL_F32'][key] = changed
    elif fault == 'unsupported_alias':
        key = objective.DIRECTION_PATH_LOGIT_KEYS[1]
        cells = np.asarray(kwargs['fit_statistics']['prior_fit_status'][key]) == objective.DYNAMIC_PRIOR_UNFITTED_STATUS
        assert cells.any(); output[key][:, cells] = 1
    else:
        key = next(iter(kwargs['reference_outputs']['frozen_TRAIN_F64']))
        changed = kwargs['reference_outputs']['frozen_TRAIN_F64'][key].copy(); changed.flat[0] = np.nan
        kwargs['reference_outputs']['frozen_TRAIN_F64'][key] = changed
    def forbidden_writer(*args): raise AssertionError('VALIDATION_MUST_FINISH_BEFORE_WRITER')
    for scorer in (_direction_alias_original_scorer(), e.direction_path_score_sums):
        with pytest.raises(ValueError, match=reason): scorer(**kwargs, panel_writer=forbidden_writer)


def test_direction_path_alias_still_rejects_duplicate_panel_paths():
    kwargs = _direction_alias_case()
    def writer(*args): return {'path': '/duplicate/all-references.json', 'sha256': 'a' * 64}
    for scorer in (_direction_alias_original_scorer(), e.direction_path_score_sums):
        with pytest.raises(ValueError, match='DIRECTION_PATH_PANEL_REFERENCE'):
            scorer(**kwargs, panel_writer=writer)


def test_direction_path_streamed_alias_uses_actual_immutable_panel_publisher(tmp_path):
    import hashlib
    from pathlib import Path
    from tests.test_native_m5_dynamic_transition_training_v1 import owner
    kwargs = _direction_alias_case('same_arrays')
    writer, finish = owner._direction_path_panel_writer(tmp_path)
    result = e.direction_path_score_sums(**kwargs, panel_writer=writer)
    storage = finish()
    assert storage == {'complete_reference_TF_raw_packets': 18, 'plain_JSON_all_details_preserved': True,
                       'initial_packets_replayed': [], 'large_detail_packets_embedded_in_RESULT': False}
    assert result['panel_storage']['TF_packets'] == 15 and result['panel_storage']['raw_packets'] == 3
    assert list(result['references']) == ['model', 'own_INITIAL_F32', 'frozen_TRAIN_F64']
    packets = {}; paths = set()
    for reference, report in result['references'].items():
        bound = {('per_tf', tf): report['per_tf_panel_refs'][tf] for tf in e.TIMEFRAMES}
        bound[('raw', 'M5')] = report['raw_panel_ref']
        for identity, binding in bound.items():
            path = Path(binding['path'])
            assert path.parent == tmp_path and path.suffix == '.json' and not path.is_symlink()
            assert str(path) not in paths; paths.add(str(path))
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == binding['sha256']
            packets[(reference, *identity)] = json.loads(raw)
    assert len(paths) == 18 and {str(path) for path in tmp_path.iterdir()} == paths
    for kind, key in [('per_tf', tf) for tf in e.TIMEFRAMES] + [('raw', 'M5')]:
        assert packets[('model', kind, key)] == packets[('own_INITIAL_F32', kind, key)]
        # TRAIN remains its own immutable artifact even when a metric happens to match.
        assert ('frozen_TRAIN_F64', kind, key) in packets
        reports = result['references']
        binding = lambda name: reports[name]['per_tf_panel_refs'][key] if kind == 'per_tf' else reports[name]['raw_panel_ref']
        assert len({binding(name)['path'] for name in reports}) == 3
