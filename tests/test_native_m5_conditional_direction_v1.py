"""Synthetic backbone stubs only: no genuine native model, data or fit claim."""
import copy
import hashlib
import io
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gx1.models import native_m5_conditional_direction_v1 as owner
from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig


def seal(value):
    return {**value, 'contract_sha256': owner._sha(value)}


class TinyBackbone(nn.Module):
    """Emulate only the native representation interface for mechanical tests."""
    def __init__(self, normalization, binding, architecture):
        super().__init__()
        width = CtxModelConfig.__dataclass_fields__['d_model'].default
        self.seq_proj = nn.Linear(2, width)
        self.dropout = nn.Dropout(architecture['dropout'])
        self.entry_q_joint_in = nn.Linear(width, width)
        self.head_entry_action_q = nn.Linear(width, 3)
        self.exit_path_proj = nn.Linear(2, width)
        self.entry_decision_token = nn.Linear(width, width)
        self.task_log_variances = nn.ParameterDict({'unused': nn.Parameter(torch.ones(()))})
        self.register_buffer('input_norm_contract_sha256', torch.tensor(list(bytes.fromhex(
            normalization['contract_sha256'])), dtype=torch.uint8))
        self._input_normalization_contract = copy.deepcopy(normalization)
        self.entry_execution_profile = copy.deepcopy(binding['execution_profile'])
        self.gc_mtf_history = None
        self._native_bar_direction_only = True
        geometry = owner.native.native_bar_backbone_geometry()
        self.cfg = SimpleNamespace(**architecture, d_model=width, dynamic_m5_query_minutes=None,
            seq_len=geometry['local'], **{tf.lower() + '_seq_len': geometry[tf] for tf in owner.TIMEFRAMES})
        self.calls = 0
        self.received = None

    def require_input_normalization_state(self):
        expected = torch.tensor(list(bytes.fromhex(self._input_normalization_contract['contract_sha256'])),
                                dtype=torch.uint8)
        if not torch.equal(self.input_norm_contract_sha256.cpu(), expected):
            raise ValueError('STUB_NORMALIZER_MUTATION')

    def forward(self, **features):
        assert features.pop('research_representation_only') is True
        assert features.pop('research_timeframe_representations') is True
        self.calls += 1
        self.received = features
        hidden = self.entry_q_joint_in(self.dropout(self.seq_proj(features['seq_x'].mean(1))))
        return {'entry_q_timeframe_hidden': hidden[:, None].expand(-1, 5, -1)}


@pytest.fixture
def setup(monkeypatch):
    profile = owner.families.compile_technical_only_entry_execution_profile()
    binding = {'schema_version': 'gx1_native_m5_bar_direction_inputs_v1',
        'execution_profile': {'name': profile['name'], 'contract_sha256': profile['contract_sha256']},
        'input_normalization_sha256': 'a' * 64, 'source_axes_sha256': 'b' * 64,
        'feature_provider_contract_sha256': 'c' * 64, 'contract_sha256': 'd' * 64}
    norm = {'contract_sha256': 'a' * 64, 'execution_profile': copy.deepcopy(binding['execution_profile']),
        'source_axes_sha256': 'b' * 64, 'feature_provider_contract_sha256': 'c' * 64,
        'fit_population': {'cutoff_ns': 10, 'issue_rows': 6,
            'selected_issue_ns_sha256': 'e' * 64, 'selected_source_rows_sha256': 'f' * 64}}
    task = seal({'schema_version': owner.TASK_SCHEMA + '_task_contract', 'head_name': owner.HEAD_NAME,
        'input_timeframes': list(owner.TIMEFRAMES), 'supervised_timeframe': 'H1', 'quantile': 'q90',
        'binary_classes': {'0': 'DOWN', '1': 'UP'}, 'original_state_target_changed': False,
        'Entry_or_trade_authority': False})
    task_sha = hashlib.sha256((json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()).hexdigest()
    prior = seal({'schema_version': owner.TASK_SCHEMA + '_FIT_class_prior',
        'status': 'SUPPORTED_FINITE_OWN_FIT_PRIOR', 'epsilon_used': False, 'both_classes_known': True,
        'FIT_DOWN_negative': 2, 'FIT_UP_positive': 1, 'FIT_known': 3, 'FIT_unknown': 3,
        'full_FIT_rows': 6, 'positive_probability': 1 / 3, 'fit_cutoff_ns': 10,
        'full_FIT_issue_ns_sha256': 'e' * 64, 'full_FIT_source_rows_sha256': 'f' * 64,
        'task_contract': {'path': '/synthetic/TASK.json', 'sha256': task_sha}})
    architecture = {'dropout': 0., 'multi_tf_num_layers': 1, 'multi_tf_scale': 1.,
        'specialist_num_layers': 1, 'specialist_fusion_scale': 1., 'cross_family_fusion_scale': 1.}
    monkeypatch.setattr(owner.native, 'require_native_bar_input_binding', lambda v: copy.deepcopy(v))
    monkeypatch.setattr(owner.normalization, 'require_native_m5_input_normalization_contract', lambda v: copy.deepcopy(v))
    monkeypatch.setattr(owner.native, 'EntryV10CtxHybridTransformer', TinyBackbone)
    def factory(**kw):
        assert kw.pop('return_backbone_only') is True
        assert kw.pop('device') == 'cpu'
        assert set(kw) == {'input_normalization', 'input_binding', 'architecture'}
        return TinyBackbone(kw['input_normalization'], kw['input_binding'], kw['architecture'])
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', factory)
    return {'input_normalization': norm, 'input_binding': binding, 'architecture': architecture,
            'task_contract': task, 'fit_prior': prior, 'device': 'cpu'}


def features():
    values = torch.linspace(-1, 1, 8).reshape(2, 2, 2)
    return {key: (values if key.startswith('seq_') else
                  torch.zeros((2, 2), dtype=torch.int64 if key == 'ctx_cat' else torch.float32))
            for key in ('seq_x', 'snap_x', 'ctx_cat', 'ctx_cont', 'seq_m5', 'seq_m15', 'seq_h1', 'seq_h4', 'seq_d1')}


def build(setup):
    torch.manual_seed(73)
    return owner.build_model(**setup)


def test_fresh_factory_prior_and_single_raw_representation_call(setup):
    model = build(setup)
    packet = features()
    output = model(**packet)
    assert model.backbone.calls == 1
    assert all(model.backbone.received[key] is value for key, value in packet.items())
    assert output['conditional_side_logits'].shape == (2, 1)
    assert torch.equal(output['conditional_side_logits'], model.readout.bias.expand(2, 1))
    assert output['conditional_side_prediction_valid'].all()
    assert model.readout.weight.count_nonzero() == 0
    assert not model.research_objective['Entry_Exit_trade_authority']
    assert not model.research_objective['training_admitted']


@pytest.mark.parametrize('field', ['selected_issue_ns_sha256', 'selected_source_rows_sha256', 'cutoff_ns', 'issue_rows'])
def test_population_mismatch_rejected_before_factory(setup, monkeypatch, field):
    norm = setup['input_normalization']['fit_population']
    norm[field] = 99 if isinstance(norm[field], int) else '0' * 64
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', lambda **k: pytest.fail('constructed'))
    with pytest.raises(ValueError, match='EXACT_FULL_FIT_NORMALIZATION_POPULATION'):
        owner.build_model(**setup)


@pytest.mark.parametrize('bad', ['task', 'prior', 'profile', 'normalizer'])
def test_wrong_function_or_profile_is_not_a_warmstart(setup, bad):
    if bad == 'task': setup['task_contract']['head_name'] = 'changed'
    elif bad == 'prior': setup['fit_prior']['positive_probability'] = .5
    elif bad == 'profile': setup['input_binding']['execution_profile']['name'] = 'macro'
    else: setup['input_normalization']['contract_sha256'] = '0' * 64
    with pytest.raises(ValueError): owner.build_model(**setup)


def test_unknown_cells_have_exact_zero_direct_gradient_and_empty_is_unidentified():
    z = torch.tensor([[.3], [float('nan')], [-.7]], requires_grad=True)
    y = torch.tensor([[True], [True], [False]])
    mask = torch.tensor([[True], [False], [True]])
    result = owner.masked_bce_sums(z, y, mask)
    assert result['known_count'] == 2
    result['loss_sum'].backward()
    assert z.grad[1].item() == 0
    assert z.grad[[0, 2]].count_nonzero() == 2
    z2 = torch.tensor([[float('nan')]], requires_grad=True)
    empty = owner.masked_bce_sums(z2, torch.ones((1, 1), dtype=torch.bool), torch.zeros((1, 1), dtype=torch.bool))
    assert empty['known_count'] == 0 and empty['loss_sum'].item() == 0
    empty['loss_sum'].backward()
    assert torch.equal(z2.grad, torch.zeros_like(z2))


def test_selected_optimizer_preserves_unused_heads_and_backbone_learns_after_readout(setup):
    model = build(setup)
    names = {name for name, _ in model.trainable_named_parameters()}
    assert names == {'backbone.seq_proj.weight', 'backbone.seq_proj.bias',
                     'backbone.entry_q_joint_in.weight', 'backbone.entry_q_joint_in.bias',
                     'readout.weight', 'readout.bias'}
    frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    mask = torch.ones((2, 1), dtype=torch.bool)
    y = torch.tensor([[True], [False]])
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        z = model(**features())['conditional_side_logits']
        loss = owner.masked_bce_sums(z, y, mask)['loss_sum'] / 2
        loss.backward()
        if step == 0: assert model.backbone.seq_proj.weight.grad.count_nonzero() == 0
        else: assert model.backbone.seq_proj.weight.grad.count_nonzero() > 0
        opt.step()
    assert all(torch.equal(dict(model.named_parameters())[n], v) for n, v in frozen.items())
    assert all(dict(model.named_parameters())[n].grad is None for n in frozen)


@pytest.mark.parametrize('bad', ['buffer', 'frozen', 'keys', 'shape', 'nonfinite'])
def test_strict_restore_validates_before_any_parameter_copy(setup, bad):
    model = build(setup)
    before = copy.deepcopy(model.state_dict())
    incoming = copy.deepcopy(before)
    incoming['readout.weight'].fill_(5)
    if bad == 'buffer': incoming['conditional_direction_model_sha256'][0] ^= 1
    elif bad == 'frozen': incoming['backbone.head_entry_action_q.weight'].add_(1)
    elif bad == 'keys': incoming.pop('backbone.seq_proj.bias')
    elif bad == 'shape': incoming['readout.bias'] = torch.zeros(2)
    else: incoming['readout.bias'].fill_(float('nan'))
    with pytest.raises(ValueError): model.load_state_dict(incoming)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_public_weights_only_roundtrip_and_trainable_mask_guard(setup):
    first, second = build(setup), build(setup)
    with torch.no_grad(): first.readout.weight.fill_(.1)
    stream = io.BytesIO(); torch.save(first.state_dict(), stream)
    second.load_state_dict(torch.load(io.BytesIO(stream.getvalue()), weights_only=True))
    assert torch.equal(first(**features())['conditional_side_logits'], second(**features())['conditional_side_logits'])
    with pytest.raises(ValueError, match='STRICT_RESTORE_ONLY'): second.load_state_dict(first.state_dict(), strict=False)
    second.backbone.head_entry_action_q.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='TRAINABLE_PARAMETER_MASK'): second.trainable_parameters()


def test_synthetic_public_optimizer_rng_exact_next_step(setup):
    setup['architecture']['dropout'] = .1
    model = build(setup)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    def step(body, optimizer):
        optimizer.zero_grad(set_to_none=True)
        value = owner.masked_bce_sums(body(**features())['conditional_side_logits'],
            torch.tensor([[True], [False]]), torch.ones((2, 1), dtype=torch.bool))
        (value['loss_sum'] / value['known_count']).backward()
        optimizer.step()
    step(model, opt)
    checkpoint = {'model': copy.deepcopy(model.state_dict()),
        'optimizer': copy.deepcopy(opt.state_dict()), 'rng': torch.get_rng_state().clone(),
        'parameter_names': [n for n, _ in model.trainable_named_parameters()]}
    stream = io.BytesIO(); torch.save(checkpoint, stream)
    step(model, opt)
    restored = build(setup)
    loaded = torch.load(io.BytesIO(stream.getvalue()), weights_only=True)
    restored.load_state_dict(loaded['model'])
    restored_opt = torch.optim.AdamW(restored.trainable_parameters(), lr=.01, weight_decay=.1)
    assert loaded['parameter_names'] == [n for n, _ in restored.trainable_named_parameters()]
    restored_opt.load_state_dict(loaded['optimizer']); torch.set_rng_state(loaded['rng'])
    step(restored, restored_opt)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
    for key, item in opt.state_dict()['state'].items():
        assert all(torch.equal(value, restored_opt.state_dict()['state'][key][name])
                   for name, value in item.items())


import math

def relative_path_data_fixture():
    import numpy as np
    n = 5; tick = 300_000_000_000
    issue = np.arange(n, dtype=np.int64) * tick + 1609459200000000000
    rows = np.arange(100, 100 + n, dtype=np.int64)
    coordinates = []
    for h, tf in enumerate(owner.TIMEFRAMES):
        coordinates.append({'name': 'terminal.' + tf + '.ATR', 'field': 'terminal_move_atr',
            'index': [h], 'mask': 'terminal_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
        for side, label in enumerate(('UP', 'DOWN')):
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                coordinates.append({'name': field + '.' + tf + '.' + label + '.ATR', 'field': field + '_atr',
                    'index': [h, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
    schema = seal({'fold_id': 'F1', 'timeframes': list(owner.TIMEFRAMES), 'side_order': ['UP', 'DOWN'],
        'model_input': False, 'unknown_float': 'NaN_with_false_mask', 'regression': coordinates,
        'regression_names': [c['name'] for c in coordinates]})
    arrays = {'issue_ns': issue, 'source_rows': rows, 'endpoint_ns': issue[:, None] +
        np.array([1, 3, 12, 48, 288], np.int64)[None] * tick,
        'path_observed': np.ones((n, 5), bool), 'path_mature': np.ones((n, 5), bool),
        'scale_known': np.ones((n, 5), bool), 'regression': np.full((n, 35), np.nan, np.float64),
        'regression_mask': np.zeros((n, 35), bool), 'regression_available_ns': np.full((n, 35), -1, np.int64)}
    arrays['path_observed'][3, 2] = False; arrays['scale_known'][4, 2] = False
    for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
        arrays[field + '_atr'] = np.full((n, 5, 2), np.nan, np.float64)
    for side, mfe, upper in [(0, [2., 1., 4.], [1., 2., 1.]), (1, [1., 2., 1.], [3., 1., 1.])]:
        arrays['mfe_atr'][:3, 2, side] = mfe
        arrays['pre_mfe_mae_lower_atr'][:3, 2, side] = .5
        arrays['pre_mfe_mae_upper_atr'][:3, 2, side] = upper
    cert = {'fold_id': 'F1', 'population_role': 'FIT', 'M1_used': False, 'TEST_rows': 0,
        'rows': n, 'lower_ns': int(issue[0]), 'upper_ns': 1640995200000000000,
        'arrays': {'path': '/synthetic/FIT.npz', 'sha256': '1' * 64},
        'model_schema': {'path': '/synthetic/SCHEMA.json', 'sha256': '2' * 64},
        'target_contract_sha256': schema['contract_sha256']}
    args = {'source_arrays': arrays, 'source_certificate': cert, 'source_schema': schema, 'max_rows': n}
    relative_path_rebind_source(args)
    return args


def relative_path_rebind_source(args, *, regenerate_generic=True):
    import numpy as np
    arrays, cert, schema = (args[k] for k in ('source_arrays', 'source_certificate', 'source_schema'))
    if regenerate_generic:
        for name in owner.RELATIVE_PATH_SOURCE_NAMES:
            j = schema['regression_names'].index(name); c = schema['regression'][j]
            value = arrays[c['field']][:, 2, c['index'][1]]
            known = arrays['path_observed'][:, 2] & arrays['scale_known'][:, 2] & np.isfinite(value)
            arrays['regression'][:, j] = np.where(known, value, np.nan)
            arrays['regression_mask'][:, j] = known
            arrays['regression_available_ns'][:, j] = np.where(known, arrays['endpoint_ns'][:, 2], -1)
    cert['array_headers'] = {k: {'shape': list(v.shape), 'dtype': v.dtype.str,
        'sha256': hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()} for k, v in arrays.items()}
    for key in ('issue_ns', 'source_rows'):
        cert[key + '_sha256'] = cert['array_headers'][key]['sha256']
    args['task_contract'] = owner.relative_path_fit_contract(source_certificate=cert,
        source_certificate_ref={'path': '/synthetic/FIT_CERT.json', 'sha256': '3' * 64},
        source_schema=schema, source_schema_ref=cert['model_schema'], fit_cutoff_ns=cert['upper_ns'], expected_known_rows=3)


def test_relative_path_original_projection_and_own_uncentered_rms_hand_oracle(monkeypatch):
    import numpy as np
    args = relative_path_data_fixture(); before = copy.deepcopy(args)
    def forbidden(*a, **kw): raise AssertionError('NO_MODEL_OR_IO_IN_DATA_QUALIFICATION')
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', forbidden)
    monkeypatch.setattr(torch.nn.Module, '__init__', forbidden)
    monkeypatch.setattr(np, 'load', forbidden)
    targets, cert = owner.project_relative_path_fit_targets(**args)
    assert set(targets) == set(owner.RELATIVE_PATH_TARGET_KEYS)
    np.testing.assert_array_equal(targets['contrast_atr'][:3], [[1., -2.], [-1., 1.], [3., 0.]])
    assert np.isnan(targets['contrast_atr'][3:]).all() and not targets['contrast_mask'][3:].any()
    assert (targets['contrast_available_ns'][3:] == -1).all()
    assert cert['rows'] == 5 and cert['known_rows'] == 3 and cert['unknown_rows'] == 2
    assert args['task_contract']['contrast_source_columns'] == [[15, 18], [17, 20]]
    stats = owner.fit_relative_path_statistics(targets=targets, target_certificate=cert, task_contract=args['task_contract'])
    mfe, adverse = stats['target_statistics']
    assert mfe['name'] == 'D_MFE' and mfe['FIT_mean'] == 1.
    assert mfe['FIT_RMS'] == pytest.approx(math.sqrt(11 / 3))
    assert adverse['name'] == 'D_upperMAE' and adverse['FIT_mean'] == -1 / 3
    assert adverse['FIT_RMS'] == pytest.approx(math.sqrt(5 / 3))
    assert (adverse['negative'], adverse['zero'], adverse['positive']) == (1, 1, 1)
    assert all(x['FIT_known'] == 3 and x['FIT_unknown'] == 2 for x in stats['target_statistics'])
    assert stats['target_certificate_sha256'] == cert['contract_sha256']
    assert stats['SCORE_statistics'] is False and stats['input_normalization_refit'] is False
    assert stats['model_constructions'] == stats['NN_forwards'] == stats['optimizer_updates'] == 0
    assert stats['contract_sha256'] == owner._sha({k: v for k, v in stats.items() if k != 'contract_sha256'})
    for key, value in args['source_arrays'].items():
        np.testing.assert_array_equal(value, before['source_arrays'][key])
    assert json.dumps(stats, allow_nan=False)


def test_relative_path_same_marginal_rms_do_not_determine_contrast_rms():
    import numpy as np
    results = []
    for down in ([2., 3., 1.], [3., 2., 1.]):
        args = relative_path_data_fixture()
        args['source_arrays']['mfe_atr'][:3, 2, 0] = [1., 2., 3.]
        args['source_arrays']['mfe_atr'][:3, 2, 1] = down
        relative_path_rebind_source(args)
        targets, cert = owner.project_relative_path_fit_targets(**args)
        stats = owner.fit_relative_path_statistics(targets=targets, target_certificate=cert, task_contract=args['task_contract'])
        results.append(stats['target_statistics'][0]['FIT_RMS'])
        assert np.mean(np.square(down)) == 14 / 3
    assert results == pytest.approx([math.sqrt(2), math.sqrt(8 / 3)])
    assert results[0] != results[1]


@pytest.mark.parametrize('bad', ['generic_value', 'generic_mask', 'generic_available', 'partial_six_mask',
    'negative_raw_MAE', 'unordered_raw_MAE', 'endpoint_clock', 'cutoff_equality', 'not_mature',
    'off_grid_issue', 'source_row_order', 'raw_f32', 'digest', 'row_bound'])
def test_relative_path_projection_rejects_broken_lineage_masks_domains_and_clocks(bad):
    import numpy as np
    args = relative_path_data_fixture(); a = args['source_arrays']; cert = args['source_certificate']
    j = args['source_schema']['regression_names'].index('mfe.H1.UP.ATR')
    if bad == 'generic_value': a['regression'][0, j] += 1
    if bad == 'generic_mask': a['regression_mask'][0, j] = False
    if bad == 'generic_available': a['regression_available_ns'][0, j] -= 300_000_000_000
    if bad == 'partial_six_mask': a['mfe_atr'][0, 2, 0] = np.nan
    if bad == 'negative_raw_MAE': a['pre_mfe_mae_lower_atr'][0, 2, 0] = -.1
    if bad == 'unordered_raw_MAE': a['pre_mfe_mae_upper_atr'][0, 2, 0] = .1
    if bad == 'endpoint_clock': a['endpoint_ns'][0, 2] += 300_000_000_000
    if bad == 'cutoff_equality': cert['upper_ns'] = int(a['endpoint_ns'][0, 2])
    if bad == 'not_mature': a['path_mature'][0, 2] = False
    if bad == 'off_grid_issue': a['issue_ns'][0] += 1
    if bad == 'source_row_order': a['source_rows'][1] = a['source_rows'][0]
    if bad == 'raw_f32': a['mfe_atr'] = a['mfe_atr'].astype(np.float32)
    if bad == 'digest': a['regression'][0, j] += 1
    if bad == 'row_bound': args['max_rows'] = 4
    if bad != 'digest': relative_path_rebind_source(args, regenerate_generic=not bad.startswith('generic_'))
    with pytest.raises(ValueError, match='NATIVE_CONDITIONAL_DIRECTION_RELATIVE_PATH_'):
        owner.project_relative_path_fit_targets(**args)


@pytest.mark.parametrize('bad', ['SCORE', 'schema_side', 'schema_coordinate', 'task_hash', 'source_ref'])
def test_relative_path_metadata_contract_rejects_wrong_population_or_semantics(bad):
    args = relative_path_data_fixture()
    if bad == 'SCORE': args['source_certificate']['population_role'] = 'SCORE'
    if bad == 'schema_side': args['source_schema']['side_order'] = ['DOWN', 'UP']
    if bad == 'schema_coordinate': args['source_schema']['regression'][15]['index'] = [2, 1]
    if bad.startswith('schema_'):
        args['source_schema'] = seal({k: v for k, v in args['source_schema'].items() if k != 'contract_sha256'})
        args['source_certificate']['target_contract_sha256'] = args['source_schema']['contract_sha256']
    if bad == 'task_hash': args['task_contract']['target_unit'] = 'guessed_units'
    if bad == 'source_ref': args['source_certificate']['arrays']['sha256'] = '4' * 64
    with pytest.raises(ValueError, match='NATIVE_CONDITIONAL_DIRECTION_RELATIVE_PATH_'):
        owner.project_relative_path_fit_targets(**args)


@pytest.mark.parametrize('bad', ['mutation', 'unknown_payload', 'nonfinite_known', 'SCORE', 'zero_RMS'])
def test_relative_path_statistics_rejects_bad_binding_unknowns_or_nonpositive_rms(bad):
    import numpy as np
    args = relative_path_data_fixture()
    if bad == 'zero_RMS':
        args['source_arrays']['mfe_atr'][:3, 2, 0] = args['source_arrays']['mfe_atr'][:3, 2, 1]
        relative_path_rebind_source(args)
    targets, cert = owner.project_relative_path_fit_targets(**args)
    if bad == 'mutation': targets['contrast_atr'][0, 0] += 1
    if bad == 'unknown_payload': targets['contrast_atr'][3, 0] = 0.
    if bad == 'nonfinite_known': targets['contrast_atr'][0, 0] = np.nan
    if bad == 'SCORE': cert['population_role'] = 'SCORE'
    if bad in ('unknown_payload', 'nonfinite_known', 'SCORE'):
        cert['array_headers'] = {k: {'shape': list(v.shape), 'dtype': v.dtype.str,
            'sha256': hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()} for k, v in targets.items()}
        cert = seal({k: v for k, v in cert.items() if k != 'contract_sha256'})
    with pytest.raises(ValueError, match='NATIVE_CONDITIONAL_DIRECTION_RELATIVE_PATH_'):
        owner.fit_relative_path_statistics(targets=targets, target_certificate=cert, task_contract=args['task_contract'])
