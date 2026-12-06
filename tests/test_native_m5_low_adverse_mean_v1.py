"""Small Linear/metadata/restore checks only; no real native factory or forward."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from gx1.models import native_m5_low_adverse_mean_v1 as owner
from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig


def _encoded(means):
    latent = np.asarray([means[0], means[1], np.sqrt(means[2]), np.sqrt(means[3]-means[2]),
        means[4], np.sqrt(means[5]), np.sqrt(means[6]-means[5])], np.float32)
    decoded = latent.copy(); decoded[2] = latent[2]*latent[2]; decoded[3] = decoded[2]+latent[3]*latent[3]
    decoded[5] = latent[5]*latent[5]; decoded[6] = decoded[5]+latent[6]*latent[6]
    return latent.astype(np.float64).tolist(), decoded.astype(np.float64).tolist()


class TinyBackbone(nn.Module):
    def __init__(self, normalization, binding, architecture):
        super().__init__(); width = CtxModelConfig.__dataclass_fields__['d_model'].default
        self.seq_proj = nn.Linear(2, width); self.entry_q_joint_in = nn.Linear(width, width)
        self.head_entry_action_q = nn.Linear(width, 3)
        self.register_buffer('input_norm_identity', torch.tensor(list(bytes.fromhex(normalization['contract_sha256'])), dtype=torch.uint8))
        self._input_normalization_contract = copy.deepcopy(normalization)
        self.entry_execution_profile = copy.deepcopy(binding['execution_profile'])
        self.gc_mtf_history = None; self._native_bar_direction_only = True
        geometry = owner.reference.native.native_bar_backbone_geometry()
        self.cfg = SimpleNamespace(**architecture, d_model=width, dynamic_m5_query_minutes=None,
            seq_len=geometry['local'], **{tf.lower()+'_seq_len':geometry[tf] for tf in owner.TIMEFRAMES})

    def require_input_normalization_state(self):
        expected = torch.tensor(list(bytes.fromhex(self._input_normalization_contract['contract_sha256'])), dtype=torch.uint8)
        if not torch.equal(self.input_norm_identity, expected): raise ValueError('SYNTHETIC_NORMALIZER_IDENTITY')

    def forward(self, **features):
        pytest.fail('No backbone forward is authorized in these synthetic tests')


@pytest.fixture
def setup(monkeypatch):
    profile = owner.reference.families.compile_technical_only_entry_execution_profile()
    binding = {'schema_version':'gx1_native_m5_bar_direction_inputs_v1',
        'execution_profile':{'name':profile['name'],'contract_sha256':profile['contract_sha256']},
        'input_normalization_sha256':'a'*64,'source_axes_sha256':'b'*64,
        'feature_provider_contract_sha256':'c'*64,'contract_sha256':'d'*64}
    norm = {'contract_sha256':'a'*64,'execution_profile':copy.deepcopy(binding['execution_profile']),
        'source_axes_sha256':'b'*64,'feature_provider_contract_sha256':'c'*64,
        'fit_population':{'cutoff_ns':10,'issue_rows':6,'selected_issue_ns_sha256':'e'*64,'selected_source_rows_sha256':'f'*64}}
    task = {'contract_sha256':'1'*64,'rows':6,'fit_cutoff_ns':10,'issue_ns_sha256':'e'*64,
        'source_rows_sha256':'f'*64,'target_names':list(owner.targets.TARGET_NAMES)}
    cert = {**copy.deepcopy(task),'contract_sha256':'2'*64}
    means = [-.25,.4,.0625,.3125,-.125,.25,.8125]; latent, decoded = _encoded(means)
    stats = {'contract_sha256':'3'*64,'target_names':list(owner.targets.TARGET_NAMES),
        'fit_mean_atr_float64':means,'fit_rms_atr_float64':[1.,.5,.25,.75,.5,.5,1.25],
        'factory_latent_bias_float32':latent,'factory_decoded_mean_atr_float32':decoded,
        'known_counts':[5]*7,'unknown_counts':[1]*7}
    architecture = {'dropout':0.,'multi_tf_num_layers':1,'multi_tf_scale':1.,'specialist_num_layers':1,
        'specialist_fusion_scale':1.,'cross_family_fusion_scale':1.}
    monkeypatch.setattr(owner.reference.native,'require_native_bar_input_binding',lambda v:copy.deepcopy(v))
    monkeypatch.setattr(owner.reference.normalization,'require_native_m5_input_normalization_contract',lambda v:copy.deepcopy(v))
    monkeypatch.setattr(owner.targets,'require_model_data',lambda task,cert,stats:(copy.deepcopy(task),copy.deepcopy(cert),copy.deepcopy(stats)))
    monkeypatch.setattr(owner.reference.native,'EntryV10CtxHybridTransformer',TinyBackbone)
    calls = []
    def factory(**kwargs):
        assert kwargs.pop('return_backbone_only') is True and kwargs.pop('device') == 'cpu'
        assert set(kwargs) == {'input_normalization','input_binding','architecture'}
        calls.append('existing_backbone_factory_stub')
        return TinyBackbone(kwargs['input_normalization'],kwargs['input_binding'],kwargs['architecture'])
    monkeypatch.setattr(owner.reference.native,'build_native_bar_direction_model',factory)
    return {'input_normalization':norm,'input_binding':binding,'architecture':architecture,'task_contract':task,
        'target_certificate':cert,'fit_statistics':stats,'device':'cpu'}, calls


def _build(setup):
    torch.manual_seed(73)
    return owner.build_model(**setup[0])


def test_fresh_factory_has_exact_seven_latents_actual_F32_decode_and_separate_F64_reference(setup):
    model = _build(setup); spec = model.research_objective; stats = setup[0]['fit_statistics']
    assert setup[1] == ['existing_backbone_factory_stub']
    assert type(model.readout) is nn.Linear and model.readout.out_features == 7
    assert sum(p.numel() for p in model.readout.parameters()) == 7*(spec['d_model']+1)
    assert model.readout.weight.count_nonzero() == 0
    actual = owner.decode_latents(model.readout.bias[None])[0]
    assert torch.equal(actual,torch.tensor(stats['factory_decoded_mean_atr_float32'],dtype=torch.float32))
    assert model.m5_low_adverse_fit_mean_atr.dtype == torch.float64
    assert spec['fit_mean_atr_float64'] == stats['fit_mean_atr_float64']
    assert spec['factory_decoded_mean_atr_float32'] != spec['fit_mean_atr_float64']
    assert spec['timeframes'] == ['M5','M15','H1','H4','D1']
    assert spec['backbone_geometry'] == {'local':96,'M5':16,'M15':64,'H1':96,'H4':96,'D1':252}
    assert owner.REPRESENTATION_PARAMETER_ROOTS is owner.reference.REPRESENTATION_PARAMETER_ROOTS
    assert spec['means_are_probabilities'] is spec['MAE_means_are_prediction_intervals'] is spec['training_admitted'] is False
    names = {name for name,_ in model.trainable_named_parameters()}
    assert names == {'backbone.seq_proj.weight','backbone.seq_proj.bias','backbone.entry_q_joint_in.weight',
        'backbone.entry_q_joint_in.bias','readout.weight','readout.bias'}
    assert model.backbone.head_entry_action_q.weight.requires_grad is False
    copied = model.research_objective; copied['target_names'].reverse()
    assert model.research_objective['target_names'] == list(owner.targets.TARGET_NAMES)


@pytest.mark.parametrize('fault',['cutoff','rows','issue','source','profile','geometry','RMS','nonpositive_lower',
    'nonpositive_gap','decoded_zero_gap','non_F32_latent','actual_decode','target_order'])
def test_factory_rejects_population_baseline_or_domain_misbinding(setup, monkeypatch, fault):
    args = setup[0]; pop = args['input_normalization']['fit_population']; stats = args['fit_statistics']
    if fault == 'cutoff':pop['cutoff_ns'] += 1
    elif fault == 'rows':pop['issue_rows'] += 1
    elif fault == 'issue':pop['selected_issue_ns_sha256'] = '0'*64
    elif fault == 'source':pop['selected_source_rows_sha256'] = '0'*64
    elif fault == 'profile':args['input_binding']['execution_profile']['name'] = 'wrong_profile'
    elif fault == 'RMS':stats['fit_rms_atr_float64'][0] = 0.
    elif fault == 'nonpositive_lower':stats['fit_mean_atr_float64'][2] = 0.
    elif fault == 'nonpositive_gap':stats['fit_mean_atr_float64'][3] = stats['fit_mean_atr_float64'][2]
    elif fault == 'decoded_zero_gap':stats['factory_decoded_mean_atr_float32'][3] = stats['factory_decoded_mean_atr_float32'][2]
    elif fault == 'non_F32_latent':stats['factory_latent_bias_float32'][2] = .10000000001
    elif fault == 'actual_decode':stats['factory_decoded_mean_atr_float32'][3] += .125
    elif fault == 'target_order':args['task_contract']['target_names'].reverse()
    else:
        original = owner.reference.native.build_native_bar_direction_model
        def wrong(**kwargs):
            body = original(**kwargs); body.cfg.m5_seq_len += 1; return body
        monkeypatch.setattr(owner.reference.native,'build_native_bar_direction_model',wrong)
    with pytest.raises(ValueError,match='NATIVE_M5_LOW_ADVERSE_MEAN_'):_build(setup)
    if fault not in ('geometry','actual_decode'):assert setup[1] == []


def test_target_owner_gate_precedes_any_backbone_construction(setup, monkeypatch):
    def rejected(*args):raise ValueError('TARGET_OWNER_NOT_QUALIFIED')
    monkeypatch.setattr(owner.targets,'require_model_data',rejected)
    with pytest.raises(ValueError,match='TARGET_OWNER_NOT_QUALIFIED'):_build(setup)
    assert setup[1] == []


def test_decode_preserves_signed_coordinates_and_guarantees_MAE_order_without_clipping():
    latent = torch.tensor([[-2.,-.5,-.2,-.7,-.8,-.6,.3],[0.,3.,0.,0.,-4.,0.,0.]],requires_grad=True)
    result = owner.decode_latents(latent)
    assert torch.equal(result[:,[0,1,4]],latent[:,[0,1,4]])
    for lo,hi in ((2,3),(5,6)):
        assert bool((result[:,lo] >= 0).all()) and bool((result[:,hi] >= result[:,lo]).all())
    assert result[1,2:4].tolist() == [0.,0.]
    result.sum().backward();assert torch.isfinite(latent.grad).all()


@pytest.mark.parametrize('fault',['nan','overflow','dtype','width'])
def test_decode_rejects_nonfinite_or_wrong_latents(fault):
    z = torch.ones(2,7)
    if fault == 'nan':z[0,0] = float('nan')
    elif fault == 'overflow':z[0,2] = torch.finfo(torch.float32).max
    elif fault == 'dtype':z = z.to(torch.float64)
    else:z = z[:,:6]
    with pytest.raises(ValueError,match='NATIVE_M5_LOW_ADVERSE_MEAN_(LATENT|DECODE)_'):owner.decode_latents(z)


@pytest.mark.parametrize('pattern',['all','split','terminal_only','path_only','unknown'])
def test_actual_Linear7_parameter_and_latent_gradients_follow_legal_terminal_path_masks(pattern):
    head = nn.Linear(3,7)
    with torch.no_grad():
        head.weight.fill_(.02);head.bias.copy_(torch.tensor([.3,.4,.5,.6,-.2,.7,.8]))
    hidden = torch.tensor([[.2,.3,.4],[.7,.1,.5],[.4,.2,.8]])
    latent = head(hidden);latent.retain_grad();prediction = owner.decode_latents(latent)
    target = prediction.detach().to(torch.float64)+1.
    mask = torch.ones(3,7,dtype=torch.bool)
    if pattern == 'split':mask[0,1:] = False;mask[1:,0] = False
    elif pattern == 'terminal_only':mask[:,1:] = False
    elif pattern == 'path_only':mask[:,0] = False
    elif pattern == 'unknown':mask[:] = False
    target[~mask] = float('nan');rms = torch.arange(1,8,dtype=torch.float64)
    result = owner.masked_mse(prediction,target,mask,rms)
    assert result['known_counts'] == tuple(int(mask[:,j].sum()) for j in range(7))
    assert (result['loss'] is None) == (pattern in ('terminal_only','path_only','unknown'))
    objective = result['loss'] if result['loss'] is not None else result['loss_sums'].sum()
    objective.backward()
    assert torch.equal(latent.grad[:,0] == 0,~mask[:,0])
    assert torch.equal((latent.grad[:,1:] == 0).all(dim=1),~mask[:,1])
    assert torch.equal(head.weight.grad[0] == 0,torch.full_like(head.weight.grad[0],not bool(mask[:,0].any()),dtype=torch.bool))
    for column in range(1,7):
        assert bool((head.weight.grad[column] == 0).all()) == (not bool(mask[:,1].any()))
    if pattern in ('all','split'):
        assert torch.allclose(result['loss'],torch.tensor(sum(1./j**2 for j in range(1,8))/7,dtype=torch.float64),rtol=0,atol=1e-15)


def test_loss_keeps_original_F64_target_precision_and_hand_oracle():
    latent = torch.ones(2,7);prediction = owner.decode_latents(latent).requires_grad_()
    target = prediction.detach().to(torch.float64);target[0,0] += 2.**-30
    mask = torch.ones_like(target,dtype=torch.bool);rms = torch.ones(7,dtype=torch.float64)
    result = owner.masked_mse(prediction,target,mask,rms)
    assert result['raw_squared_sums'][0].item() == 2.**-60
    assert result['loss'].item() == 2.**-60/14
    result['loss'].backward();assert prediction.grad[0,0] != 0


@pytest.mark.parametrize('fault',['F32_target','mask_dtype','path_mask','RMS_zero','RMS_dtype','known_nan',
    'target_negative_lower','target_inverted_pair','prediction_negative_lower','prediction_inverted_pair'])
def test_loss_rejects_domain_mask_dtype_or_scale_changes(fault):
    prediction = owner.decode_latents(torch.ones(2,7));target = prediction.to(torch.float64)
    mask = torch.ones(2,7,dtype=torch.bool);rms = torch.ones(7,dtype=torch.float64)
    if fault == 'F32_target':target = target.to(torch.float32)
    elif fault == 'mask_dtype':mask = mask.to(torch.int8)
    elif fault == 'path_mask':mask[0,3] = False
    elif fault == 'RMS_zero':rms[0] = 0.
    elif fault == 'RMS_dtype':rms = rms.to(torch.float32)
    elif fault == 'known_nan':target[0,0] = float('nan')
    elif fault == 'target_negative_lower':target[0,2] = -.1
    elif fault == 'target_inverted_pair':target[0,3] = 0.
    elif fault == 'prediction_negative_lower':prediction[0,2] = -.1
    else:prediction[0,3] = 0.
    with pytest.raises(ValueError,match='NATIVE_M5_LOW_ADVERSE_MEAN_LOSS_'):
        owner.masked_mse(prediction,target,mask,rms)


@pytest.mark.parametrize('fault',['buffer','frozen','missing_key','shape','nonfinite'])
def test_strict_restore_rejects_before_any_parameter_copy(setup, fault):
    model = _build(setup);incoming = copy.deepcopy(model.state_dict());before = copy.deepcopy(model.state_dict())
    incoming['readout.weight'].add_(1.)
    if fault == 'buffer':incoming['m5_low_adverse_initial_mean_atr'][2] += .5
    elif fault == 'frozen':incoming['backbone.head_entry_action_q.weight'].add_(1.)
    elif fault == 'missing_key':incoming.pop('readout.bias')
    elif fault == 'shape':incoming['readout.bias'] = incoming['readout.bias'][:6]
    else:incoming['readout.bias'][0] = float('nan')
    with pytest.raises(ValueError):model.load_state_dict(incoming)
    assert all(torch.equal(model.state_dict()[key],value) for key,value in before.items())


def test_strict_restore_allows_only_same_spec_trainable_state_and_strict_copy(setup):
    first = _build(setup);second = _build(setup)
    incoming = copy.deepcopy(first.state_dict());incoming['readout.weight'].add_(.125)
    second.load_state_dict(incoming)
    assert torch.equal(second.readout.weight,incoming['readout.weight'])
    for kwargs in ({'strict':False},{'assign':True}):
        with pytest.raises(ValueError,match='STRICT_RESTORE_ONLY'):second.load_state_dict(incoming,**kwargs)


@pytest.mark.parametrize('fault',['spec','buffer','trainable_mask','normalizer','head_shape'])
def test_model_binding_rejects_mutation_without_any_backbone_forward(setup,fault):
    model = _build(setup)
    if fault == 'spec':model._spec['model_function'] = 'changed'
    elif fault == 'buffer':model.m5_low_adverse_fit_rms_atr[0] += 1.
    elif fault == 'trainable_mask':model.backbone.head_entry_action_q.weight.requires_grad_(True)
    elif fault == 'normalizer':model.backbone.input_norm_identity[0] += 1
    else:model.readout = nn.Linear(model.research_objective['d_model'],6)
    with pytest.raises(ValueError):model.trainable_named_parameters()


_CANONICAL_CONTRACT_KEYS = {
    'Entry_Exit_trade_authority', 'F64_constant_mean_reference', 'FIT_issue_ns_sha256',
    'FIT_rows', 'FIT_source_rows_sha256', 'GC_external_macro_M1_inputs',
    'MAE_means_are_prediction_intervals', 'architecture', 'backbone_geometry', 'd_model',
    'decode', 'decode_dtype', 'factory_decoded_mean_atr_float32', 'factory_latent_bias_float32',
    'fit_cutoff_ns', 'fit_mean_atr_float64', 'fit_rms_atr_float64', 'fit_statistics_sha256',
    'initial', 'input_binding', 'input_normalization_sha256', 'known_counts',
    'latent_regularization_equals_free_mean_regularization', 'loss', 'means_are_probabilities',
    'model_function', 'normalization', 'original_state_targets_changed', 'readout',
    'representation', 'schema_version', 'target_certificate_sha256', 'target_dtype',
    'target_names', 'task_contract_sha256', 'timeframes', 'trainable_backbone_parameter_roots',
    'training_admitted', 'unknown_counts', 'unused_backbone_parameters', 'zero_known',
}


def _contract_args(setup):
    return {key: value for key, value in setup[0].items() if key != 'device'}


def test_default_and_explicit_none_keep_original_contract_keys_values_and_hash(setup):
    default = owner.contract(**_contract_args(setup))
    explicit = owner.contract(**_contract_args(setup), loss_variant=None)
    assert default == explicit
    assert set(default) == _CANONICAL_CONTRACT_KEYS | {'contract_sha256'}
    assert default['loss'] == 'F64_equal_mean_of_seven_coordinate_known_MSE_over_frozen_own_FIT_RMS_squared'
    assert default['contract_sha256'] == owner.reference._sha(
        {key: value for key, value in default.items() if key != 'contract_sha256'})


def test_no_direct_lower_contract_changes_only_declared_objective_identity(setup):
    from gx1.audit.native_m5_low_adverse_no_direct_lower_loss_v1 import objective_contract
    default = owner.contract(**_contract_args(setup))
    changed = owner.contract(**_contract_args(setup), loss_variant=owner.LOSS_VARIANT_NO_DIRECT_LOWER)
    assert changed['contract_sha256'] != default['contract_sha256']
    assert changed['loss_variant'] == owner.LOSS_VARIANT_NO_DIRECT_LOWER
    assert changed['training_objective'] == objective_contract()
    assert changed['training_objective']['directly_supervised_columns'] == [0, 1, 3, 4, 6]
    assert changed['training_objective']['removed_direct_supervision_columns'] == [2, 5]
    assert changed['training_objective']['loss_divisor'] == 7
    assert changed['lower_output_role'] == 'unidentified_upper_decomposition_not_fitted_lower_conditional_mean'
    assert 'ACTIVE5' in changed['loss'] and 'original_7' in changed['loss']
    original_shape = {key: value for key, value in changed.items()
                      if key not in ('contract_sha256', 'loss_variant', 'training_objective', 'lower_output_role')}
    original_shape['loss'] = default['loss']
    assert original_shape == {key: value for key, value in default.items() if key != 'contract_sha256'}
    assert changed['contract_sha256'] == owner.reference._sha(
        {key: value for key, value in changed.items() if key != 'contract_sha256'})


@pytest.mark.parametrize('variant', [False, True, '', 'unknown', 0, {}])
def test_unknown_loss_variant_rejects_before_backbone_factory(setup, variant):
    with pytest.raises(ValueError, match='LOSS_VARIANT'):
        owner.build_model(**setup[0], loss_variant=variant)
    assert setup[1] == []


def _variant_build(setup, loss_variant):
    torch.manual_seed(73)
    model = owner.build_model(**setup[0], loss_variant=loss_variant)
    return model, torch.get_rng_state().clone()


def test_opt_in_factory_preserves_parameters_decode_and_rng_except_identity_buffer(setup):
    default, default_rng = _variant_build(setup, None)
    changed, changed_rng = _variant_build(setup, owner.LOSS_VARIANT_NO_DIRECT_LOWER)
    assert torch.equal(default_rng, changed_rng)
    original_state, changed_state = default.state_dict(), changed.state_dict()
    assert set(original_state) == set(changed_state)
    different = {key for key in original_state if not torch.equal(original_state[key], changed_state[key])}
    assert different == {'m5_low_adverse_model_sha256'}
    assert [name for name, _ in default.trainable_named_parameters()] == [
        name for name, _ in changed.trainable_named_parameters()]
    assert torch.equal(owner.decode_latents(default.readout.bias[None]),
                       owner.decode_latents(changed.readout.bias[None]))
    assert changed.research_objective['training_objective']['training_admitted'] is False


def test_opt_in_and_default_forward_remain_bit_identical_on_synthetic_backbone(setup, monkeypatch):
    default, _ = _variant_build(setup, None)
    changed, _ = _variant_build(setup, owner.LOSS_VARIANT_NO_DIRECT_LOWER)
    def synthetic_forward(body, **features):
        assert features.pop('research_representation_only') is True
        assert features.pop('research_timeframe_representations') is True
        hidden = body.entry_q_joint_in(body.seq_proj(features['seq_x'][:, -1]))
        return {'entry_q_timeframe_hidden': hidden[:, None].expand(-1, len(owner.TIMEFRAMES), -1)}
    monkeypatch.setattr(TinyBackbone, 'forward', synthetic_forward)
    monkeypatch.setattr(owner.reference.native, '_native_bar_feature_keys', lambda _: {'seq_x'})
    with torch.no_grad():
        for model in (default, changed):
            model.readout.weight.fill_(0.02)
        features = {'seq_x': torch.tensor([[[0.2, -0.3]], [[-0.4, 0.5]]])}
        left, right = default(**features), changed(**features)
    assert set(left) == set(right)
    assert all(torch.equal(left[key], right[key]) for key in left)


@pytest.mark.parametrize('source_variant,target_variant', [
    (None, owner.LOSS_VARIANT_NO_DIRECT_LOWER),
    (owner.LOSS_VARIANT_NO_DIRECT_LOWER, None),
])
def test_loss_variant_state_cannot_restore_into_other_objective(setup, source_variant, target_variant):
    source, _ = _variant_build(setup, source_variant)
    target, _ = _variant_build(setup, target_variant)
    before = copy.deepcopy(target.state_dict())
    incoming = copy.deepcopy(source.state_dict())
    incoming['readout.weight'].add_(0.125)
    with pytest.raises(ValueError):
        target.load_state_dict(incoming)
    assert all(torch.equal(target.state_dict()[key], value) for key, value in before.items())
