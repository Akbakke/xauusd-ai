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


# Mean-function tests use only the synthetic fixture and TinyBackbone above.
@pytest.fixture
def relative_mean_setup(setup):
    args = relative_path_data_fixture()
    targets, cert = owner.project_relative_path_fit_targets(**args)
    stats = owner.fit_relative_path_statistics(targets=targets, target_certificate=cert,
        task_contract=args['task_contract'])
    value = {k: copy.deepcopy(v) for k, v in setup.items() if k not in ('fit_prior', 'task_contract')}
    task = args['task_contract']
    value['input_normalization']['fit_population'] = {'cutoff_ns': task['fit_cutoff_ns'],
        'issue_rows': task['rows'], 'selected_issue_ns_sha256': task['issue_ns_sha256'],
        'selected_source_rows_sha256': task['source_rows_sha256']}
    return {**value, 'task_contract': task, 'target_certificate': cert, 'fit_statistics': stats}


def build_relative_mean(relative_mean_setup):
    torch.manual_seed(73)
    return owner.build_relative_path_model(**relative_mean_setup)


def test_relative_mean_metadata_only_own_identity_and_no_conditional_aliases(relative_mean_setup, monkeypatch):
    args = {k: v for k, v in relative_mean_setup.items() if k != 'device'}
    before = copy.deepcopy(args)
    def forbidden(*a, **kw): raise AssertionError('NO_MODEL_OR_IO_IN_MEAN_CONTRACT')
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', forbidden)
    monkeypatch.setattr(torch.nn.Module, '__init__', forbidden)
    monkeypatch.setattr(owner.np, 'load', forbidden)
    spec = owner.relative_path_model_contract(**args)
    assert args == before
    assert spec['schema_version'] == owner.RELATIVE_PATH_MODEL_SCHEMA
    assert spec['model_function'] == 'native_relative_path_mean'
    assert spec['target_names'] == ['D_MFE', 'D_upperMAE']
    assert spec['FIT_rows'] == 5 and spec['FIT_known_rows'] == 3 and spec['FIT_unknown_rows'] == 2
    assert spec['fit_mean_atr_float64'] == [1., -1 / 3]
    assert spec['initial_mean_atr_float32'] == torch.tensor([1., -1 / 3]).double().tolist()
    assert spec['fit_rms_atr_float64'] == [x['FIT_RMS'] for x in args['fit_statistics']['target_statistics']]
    assert spec['trainable_backbone_parameter_roots'] == list(owner.REPRESENTATION_PARAMETER_ROOTS)
    assert spec['timeframes'] == list(owner.TIMEFRAMES)
    assert not spec['training_admitted'] and not spec['Entry_Exit_trade_authority']
    assert not {'fit_prior_sha256', 'head_name', 'conditional_side_logits'} & set(spec)
    spec['architecture']['dropout'] = .5
    assert args == before


@pytest.mark.parametrize('field', ['selected_issue_ns_sha256', 'selected_source_rows_sha256', 'cutoff_ns', 'issue_rows'])
def test_relative_mean_full_population_mismatch_before_factory(relative_mean_setup, monkeypatch, field):
    population = relative_mean_setup['input_normalization']['fit_population']
    population[field] = 99 if isinstance(population[field], int) else '0' * 64
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', lambda **k: pytest.fail('constructed'))
    with pytest.raises(ValueError, match='RELATIVE_MEAN_EXACT_FULL_FIT_NORMALIZATION_POPULATION'):
        owner.build_relative_path_model(**relative_mean_setup)


@pytest.mark.parametrize('bad', ['task_hash', 'task_unit', 'certificate_population', 'statistics_link',
    'statistics_names', 'statistics_support', 'statistics_zero_rms', 'statistics_centering', 'target_dtype'])
def test_relative_mean_metadata_rejects_wrong_own_target_or_statistics(relative_mean_setup, monkeypatch, bad):
    key = 'task_contract' if bad.startswith('task') else ('target_certificate' if bad.startswith('certificate') else 'fit_statistics')
    value = relative_mean_setup[key]
    if bad == 'task_hash': value['target_unit'] = 'bps'
    if bad == 'task_unit': value['target_unit'] = 'bps'
    if bad == 'certificate_population': value['known_rows'] += 1
    if bad == 'statistics_link': value['target_certificate_sha256'] = '0' * 64
    if bad == 'statistics_names': value['target_statistics'].reverse()
    if bad == 'statistics_support': value['target_statistics'][0]['FIT_known'] -= 1
    if bad == 'statistics_zero_rms': value['target_statistics'][0]['FIT_RMS'] = 0.
    if bad == 'statistics_centering': value['estimator'] = 'centered_standard_deviation'
    if bad == 'target_dtype': value['target_array_headers']['contrast_atr']['dtype'] = '<f4'
    if bad != 'task_hash': relative_mean_setup[key] = seal({k: v for k, v in value.items() if k != 'contract_sha256'})
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', lambda **k: pytest.fail('constructed'))
    with pytest.raises(ValueError, match='RELATIVE_MEAN_'):
        owner.build_relative_path_model(**relative_mean_setup)


def test_relative_mean_factory_raw_packet_and_exact_encoded_initial(relative_mean_setup):
    model = build_relative_mean(relative_mean_setup); packet = features()
    output = model(**packet)
    assert type(model) is owner.NativeRelativePathMeanModel
    assert model.backbone.calls == 1
    assert all(model.backbone.received[k] is v for k, v in packet.items())
    assert set(output) == {'relative_path_mean_atr', 'relative_path_prediction_valid'}
    assert output['relative_path_mean_atr'].shape == (2, 2)
    assert output['relative_path_mean_atr'].dtype == torch.float32
    assert torch.equal(output['relative_path_mean_atr'], model.relative_path_fit_mean_atr.expand(2, 2))
    assert model.readout.weight.count_nonzero() == 0
    assert output['relative_path_prediction_valid'].dtype == torch.bool
    assert output['relative_path_prediction_valid'].all()
    assert model.relative_path_fit_rms_atr.dtype == torch.float64
    assert model.relative_path_fit_rms_atr.tolist() == model.research_objective['fit_rms_atr_float64']
    assert not any('conditional_direction' in k for k in model.state_dict())


def test_relative_mean_uses_m5_fused_hidden_only(relative_mean_setup, monkeypatch):
    model = build_relative_mean(relative_mean_setup)
    def representation(**packet):
        assert packet.pop('research_representation_only') is True
        assert packet.pop('research_timeframe_representations') is True
        width = model.research_objective['d_model']
        values = torch.tensor([7., 11., 13., 17., 19.])
        return {'entry_q_timeframe_hidden': values[None, :, None].expand(2, 5, width)}
    monkeypatch.setattr(model.backbone, 'forward', representation)
    with torch.no_grad():
        model.readout.weight.zero_(); model.readout.weight[:, 0] = 1.; model.readout.bias.zero_()
    assert torch.equal(model(**features())['relative_path_mean_atr'], torch.full((2, 2), 7.))


def test_relative_mean_mse_f64_hand_oracle_equal_target_means_and_unknown_gradient():
    nan = float('nan')
    prediction = torch.tensor([[16777216., -1.], [16777216., nan], [nan, nan]], requires_grad=True)
    truth = torch.tensor([[16777216.25, -1.125], [16777216.75, nan], [nan, nan]], dtype=torch.float64)
    mask = torch.tensor([[True, True], [True, False], [False, False]])
    rms = torch.tensor([.9111291711954399, .37739169465347644], dtype=torch.float64)
    result = owner.masked_relative_path_mse(prediction, truth, mask, rms)
    raw = torch.tensor([.625, .015625], dtype=torch.float64)
    expected = raw / rms.square()
    assert result['known_counts'] == (2, 1)
    assert result['loss_sums'].dtype == result['raw_squared_sums'].dtype == result['loss'].dtype == torch.float64
    torch.testing.assert_close(result['raw_squared_sums'], raw, rtol=0, atol=0)
    torch.testing.assert_close(result['loss_sums'], expected, rtol=1e-15, atol=0)
    torch.testing.assert_close(result['loss'], (expected[0] / 2 + expected[1]) / 2, rtol=1e-15, atol=0)
    result['loss'].backward()
    expected_gradient = torch.zeros_like(prediction)
    residual = prediction.detach().double()[mask] - truth[mask]
    expected_gradient[mask] = (residual / rms.expand(3, 2)[mask].square()
                              / torch.tensor([2., 1.]).expand(3, 2)[mask]).float()
    torch.testing.assert_close(prediction.grad, expected_gradient, rtol=1e-7, atol=0)
    assert torch.equal(prediction.grad[~mask], torch.zeros_like(prediction.grad[~mask]))


@pytest.mark.parametrize('support', [(0, 0), (1, 0), (0, 1)])
def test_relative_mean_zero_support_is_undefined_with_differentiable_unknown_zero(support):
    prediction = torch.full((1, 2), float('nan'), requires_grad=True)
    truth = torch.full((1, 2), float('nan'), dtype=torch.float64)
    mask = torch.tensor([[bool(n) for n in support]])
    with torch.no_grad(): prediction[mask] = 2.; truth[mask] = 1.
    result = owner.masked_relative_path_mse(prediction, truth, mask, torch.ones(2, dtype=torch.float64))
    assert result['loss'] is None and result['known_counts'] == support
    result['loss_sums'].sum().backward()
    assert torch.equal(prediction.grad[~mask], torch.zeros_like(prediction.grad[~mask]))
    assert torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize('bad', ['rms_f32', 'rms_gradient', 'rms_zero', 'rms_nan', 'known_target_nan',
                                'known_prediction_nan', 'mask_dtype', 'prediction_f64'])
def test_relative_mean_loss_rejects_invalid_known_or_scale(bad):
    prediction = torch.ones((2, 2), requires_grad=True)
    truth = torch.zeros((2, 2), dtype=torch.float64); mask = torch.ones((2, 2), dtype=torch.bool)
    rms = torch.ones(2, dtype=torch.float64)
    if bad == 'rms_f32': rms = rms.float()
    if bad == 'rms_gradient': rms.requires_grad_(True)
    if bad == 'rms_zero': rms[0] = 0.
    if bad == 'rms_nan': rms[0] = float('nan')
    if bad == 'known_target_nan': truth[0, 0] = float('nan')
    if bad == 'known_prediction_nan':
        with torch.no_grad(): prediction[0, 0] = float('nan')
    if bad == 'mask_dtype': mask = mask.float()
    if bad == 'prediction_f64': prediction = prediction.double()
    with pytest.raises(ValueError, match='RELATIVE_MEAN_LOSS_'):
        owner.masked_relative_path_mse(prediction, truth, mask, rms)


def test_relative_mean_optimizer_allowlist_and_encoder_gradient_after_zero_head(relative_mean_setup):
    model = build_relative_mean(relative_mean_setup)
    assert {n for n, _ in model.trainable_named_parameters()} == {
        'backbone.seq_proj.weight', 'backbone.seq_proj.bias', 'backbone.entry_q_joint_in.weight',
        'backbone.entry_q_joint_in.bias', 'readout.weight', 'readout.bias'}
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        output = model(**features())['relative_path_mean_atr']
        loss = owner.masked_relative_path_mse(output, torch.tensor([[2., -1.], [-2., 3.]], dtype=torch.float64),
            torch.ones((2, 2), dtype=torch.bool), model.relative_path_fit_rms_atr)['loss']
        loss.backward()
        assert bool(model.backbone.seq_proj.weight.grad.count_nonzero()) == (step > 0)
        assert model.readout.weight.grad.count_nonzero() > 0
        optimizer.step()
    assert all(torch.equal(dict(model.named_parameters())[n], v) for n, v in frozen.items())
    assert all(dict(model.named_parameters())[n].grad is None for n in frozen)


@pytest.mark.parametrize('bad', ['identity', 'mean', 'rms', 'normalizer', 'entry_head', 'exit_head',
                                'keys', 'shape', 'dtype', 'nan'])
def test_relative_mean_strict_restore_rejects_before_any_copy(relative_mean_setup, bad):
    model = build_relative_mean(relative_mean_setup); before = copy.deepcopy(model.state_dict())
    incoming = copy.deepcopy(before); incoming['readout.weight'].fill_(5.)
    if bad == 'identity': incoming['relative_path_model_sha256'][0] ^= 1
    if bad == 'mean': incoming['relative_path_fit_mean_atr'][0] += 1
    if bad == 'rms': incoming['relative_path_fit_rms_atr'][0] += 1
    if bad == 'normalizer': incoming['backbone.input_norm_contract_sha256'][0] ^= 1
    if bad == 'entry_head': incoming['backbone.head_entry_action_q.weight'].add_(1)
    if bad == 'exit_head': incoming['backbone.exit_path_proj.weight'].add_(1)
    if bad == 'keys': incoming.pop('backbone.seq_proj.bias')
    if bad == 'shape': incoming['readout.bias'] = torch.zeros(1)
    if bad == 'dtype': incoming['readout.bias'] = incoming['readout.bias'].double()
    if bad == 'nan': incoming['readout.bias'].fill_(float('nan'))
    with pytest.raises(ValueError): model.load_state_dict(incoming)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_relative_mean_public_checkpoint_optimizer_rng_exact_next_step(relative_mean_setup):
    relative_mean_setup['architecture']['dropout'] = .1
    model = build_relative_mean(relative_mean_setup)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    def step(body, opt):
        opt.zero_grad(set_to_none=True)
        result = owner.masked_relative_path_mse(body(**features())['relative_path_mean_atr'],
            torch.tensor([[2., -1.], [-2., 3.]], dtype=torch.float64), torch.ones((2, 2), dtype=torch.bool),
            body.relative_path_fit_rms_atr)
        result['loss'].backward(); opt.step()
    step(model, optimizer)
    checkpoint = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()),
        'rng': torch.get_rng_state().clone(), 'names': [n for n, _ in model.trainable_named_parameters()]}
    stream = io.BytesIO(); torch.save(checkpoint, stream)
    step(model, optimizer); expected_rng = torch.get_rng_state().clone()
    restored = build_relative_mean(relative_mean_setup)
    loaded = torch.load(io.BytesIO(stream.getvalue()), weights_only=True)
    restored.load_state_dict(loaded['model'])
    opt = torch.optim.AdamW(restored.trainable_parameters(), lr=.01, weight_decay=.1)
    assert loaded['names'] == [n for n, _ in restored.trainable_named_parameters()]
    opt.load_state_dict(loaded['optimizer']); torch.set_rng_state(loaded['rng']); step(restored, opt)
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
    for key, item in optimizer.state_dict()['state'].items():
        assert all(torch.equal(value, opt.state_dict()['state'][key][name]) for name, value in item.items())
    for invalid in ({'strict': False}, {'assign': True}):
        with pytest.raises(ValueError, match='STRICT_RESTORE_ONLY'):
            restored.load_state_dict(loaded['model'], **invalid)
    restored.backbone.exit_path_proj.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='RELATIVE_MEAN_TRAINABLE_PARAMETER_MASK'):
        restored.trainable_parameters()


import math


@pytest.fixture
def h4_preference_setup(setup):
    import numpy as np
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    a = relative_path_data_fixture(); arrays, cert = a['source_arrays'], a['source_certificate']
    a['source_schema'] = seal({**{k: v for k, v in a['source_schema'].items() if k != 'contract_sha256'},
        'base_target_contract_sha256': issue_path_contract()['contract_sha256']})
    cert['target_contract_sha256'] = a['source_schema']['contract_sha256']
    arrays['path_observed'][:, 3] = [True, True, True, True, False]
    for field, up, down in [('mfe', [3., 1., 2., -1.], [1., 3., 2., 3.]),
            ('pre_mfe_mae_lower', [.5] * 4, [.5] * 4), ('pre_mfe_mae_upper', [1., 3., 2., 1.], [3., 1., 2., 3.])]:
        for side, values in enumerate((up, down)): arrays[field + '_atr'][:4, 3, side] = values
    for side in (0, 1):
        for offset, field in enumerate(('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')):
            col = 22 + 3 * side + offset
            arrays['regression'][:, col] = arrays[field + '_atr'][:, 3, side]
            arrays['regression_mask'][:4, col] = True
            arrays['regression_available_ns'][:4, col] = arrays['endpoint_ns'][:4, 3]
    cert['array_headers'] = owner._relative_path_headers(arrays)
    task = evidence.h4_preference_fit_contract(source_certificate=cert,
        source_certificate_ref={'path': '/synthetic/FIT_CERT.json', 'sha256': '3' * 64},
        source_schema=a['source_schema'], source_schema_ref=cert['model_schema'], fit_cutoff_ns=cert['upper_ns'],
        expected_class_counts=[1, 1, 2], design_ref={'path': '/synthetic/H4_DESIGN.json', 'sha256': '4' * 64})
    targets, target_cert = evidence.project_h4_preference_fit_targets(source_arrays=arrays,
        source_certificate=cert, source_schema=a['source_schema'], task_contract=task, max_rows=5)
    task_ref = {'path': '/synthetic/TASK_CONTRACT.json',
        'sha256': hashlib.sha256((json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()).hexdigest()}
    prior = evidence.fit_h4_preference_class_prior(targets=targets, target_certificate=target_cert,
        task_contract=task, task_contract_ref=task_ref, max_rows=5)
    value = {k: copy.deepcopy(v) for k, v in setup.items() if k not in ('fit_prior', 'task_contract')}
    value['input_normalization']['fit_population'] = {'cutoff_ns': task['fit_cutoff_ns'], 'issue_rows': task['rows'],
        'selected_issue_ns_sha256': task['issue_ns_sha256'], 'selected_source_rows_sha256': task['source_rows_sha256']}
    return {**value, 'task_contract': task, 'target_certificate': target_cert, 'fit_class_prior': prior}


def build_h4_preference(args):
    torch.manual_seed(73)
    return owner.build_h4_preference_model(**args)


def _h4_reseal_model_metadata(args):
    args['task_contract'] = seal({k: v for k, v in args['task_contract'].items() if k != 'contract_sha256'})
    task, cert, prior = args['task_contract'], args['target_certificate'], args['fit_class_prior']
    cert['task_contract_sha256'] = task['contract_sha256']
    args['target_certificate'] = seal({k: v for k, v in cert.items() if k != 'contract_sha256'})
    prior['task_contract_sha256'] = task['contract_sha256']; prior['target_certificate_sha256'] = args['target_certificate']['contract_sha256']
    prior['task_contract']['sha256'] = hashlib.sha256((json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()).hexdigest()
    args['fit_class_prior'] = seal({k: v for k, v in prior.items() if k != 'contract_sha256'})


def test_h4_preference_contract_metadata_only_own_prior_and_full_body(h4_preference_setup, monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    args = {k: v for k, v in h4_preference_setup.items() if k != 'device'}; before = copy.deepcopy(args)
    def forbidden(*a, **kw): raise AssertionError('NO_MODEL_IO_OR_PRIOR_FIT')
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', forbidden)
    monkeypatch.setattr(nn.Module, '__init__', forbidden); monkeypatch.setattr(owner.np, 'load', forbidden)
    monkeypatch.setattr(evidence, 'fit_h4_preference_class_prior', forbidden)
    spec = owner.h4_preference_model_contract(**args)
    assert args == before and spec['schema_version'] == owner.H4_PREFERENCE_MODEL_SCHEMA
    assert spec['model_function'] == 'native_h4_conservative_preference' and spec['class_order'] == ['UP', 'DOWN', 'UNRESOLVED']
    assert (spec['FIT_rows'], spec['FIT_known_rows'], spec['FIT_unknown_rows']) == (5, 4, 1)
    assert spec['FIT_class_counts'] == [1, 1, 2] and spec['fit_class_probabilities_float64'] == [.25, .25, .5]
    assert spec['initial_logits_float32'] == torch.tensor([math.log(.25), math.log(.25), math.log(.5)], dtype=torch.float32).double().tolist()
    assert spec['backbone_geometry'] == owner.native.native_bar_backbone_geometry()
    assert spec['trainable_backbone_parameter_roots'] == list(owner.REPRESENTATION_PARAMETER_ROOTS)
    assert spec['timeframes'] == list(owner.TIMEFRAMES) and spec['UNRESOLVED_is_known_supervision'] is True
    assert not {'head_name', 'fit_prior_sha256', 'fit_mean_atr_float64', 'conditional_side_logits'} & set(spec)
    assert not spec['training_admitted'] and not spec['Entry_Exit_trade_authority']
    spec['architecture']['dropout'] = .5; assert args == before


@pytest.mark.parametrize('key', ['cutoff_ns', 'issue_rows', 'selected_issue_ns_sha256', 'selected_source_rows_sha256'])
def test_h4_preference_normalization_population_rejected_before_factory(h4_preference_setup, monkeypatch, key):
    args = copy.deepcopy(h4_preference_setup); value = args['input_normalization']['fit_population'][key]
    args['input_normalization']['fit_population'][key] = value + 1 if type(value) is int else '0' * 64
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', lambda **kw: pytest.fail('constructed wrong population'))
    with pytest.raises(ValueError, match='H4_PREFERENCE_FULL_FIT_NORMALIZATION_POPULATION'): owner.build_h4_preference_model(**args)


@pytest.mark.parametrize('bad', ['classes', 'coordinate', 'upper_rule', 'unknown_class', 'probability', 'boolean_count',
    'counts_not_F64', 'known_mask', 'target_header', 'source_ref', 'smoothing', 'physical_task', 'seal'])
def test_h4_preference_contract_rejects_wrong_own_semantics_prior_or_binding(h4_preference_setup, bad):
    a = copy.deepcopy(h4_preference_setup); task, cert, prior = a['task_contract'], a['target_certificate'], a['fit_class_prior']
    if bad == 'classes': task['class_order'] = ['DOWN', 'FLAT', 'UP']
    if bad == 'coordinate': task['source_coordinates'][0]['index'] = [2, 0]
    if bad == 'upper_rule': task['UP'] = 'MFE_advantage_and_lower_MAE_lower_bound'
    if bad == 'unknown_class': task['unknown_class'] = 2
    if bad == 'probability': prior['probabilities'][0] += .01
    if bad == 'boolean_count': prior['class_counts'][0] = True
    if bad == 'counts_not_F64': prior['class_counts_float64'][0] = 1
    if bad == 'known_mask': prior['common_known_mask_sha256'] = '0' * 64
    if bad == 'target_header': cert['array_headers']['preference_mask']['dtype'] = '<i8'
    if bad == 'source_ref': prior['source_arrays'] = {'path': '/other/FIT.npz', 'sha256': '0' * 64}
    if bad == 'smoothing': prior['smoothing_used'] = True
    if bad != 'seal': _h4_reseal_model_metadata(a)
    else: prior['probabilities'][0] += .01
    if bad == 'physical_task':
        a['fit_class_prior']['task_contract']['sha256'] = '0' * 64
        a['fit_class_prior'] = seal({k: v for k, v in a['fit_class_prior'].items() if k != 'contract_sha256'})
    with pytest.raises(ValueError): owner.h4_preference_model_contract(**{k: v for k, v in a.items() if k != 'device'})


def test_h4_preference_factory_exact_encoded_prior_raw_single_call_and_M5_hidden(h4_preference_setup, monkeypatch):
    model = build_h4_preference(h4_preference_setup); raw = features(); output = model(**raw)
    assert set(output) == {'h4_preference_logits', 'h4_preference_prediction_valid'}
    assert output['h4_preference_logits'].shape == (2, 3) and output['h4_preference_logits'].dtype == torch.float32
    assert torch.equal(output['h4_preference_logits'], model.h4_preference_initial_logits.expand(2, 3))
    assert torch.count_nonzero(model.readout.weight) == 0 and model.h4_preference_fit_probabilities.dtype == torch.float64
    assert output['h4_preference_prediction_valid'].shape == (2, 1) and output['h4_preference_prediction_valid'].dtype == torch.bool and output['h4_preference_prediction_valid'].all()
    assert model.backbone.calls == 1 and all(model.backbone.received[k] is v for k, v in raw.items())
    assert not hasattr(model, 'conditional_direction_model_sha256') and not hasattr(model, 'relative_path_model_sha256')
    def representation(**packet):
        assert packet.pop('research_representation_only') is packet.pop('research_timeframe_representations') is True
        return {'entry_q_timeframe_hidden': torch.tensor([7., 11., 13., 17., 19.])[None, :, None].expand(2, 5, model.research_objective['d_model'])}
    monkeypatch.setattr(model.backbone, 'forward', representation)
    with torch.no_grad(): model.readout.weight[:, 0] = 1.; model.readout.bias.zero_()
    assert torch.equal(model(**features())['h4_preference_logits'], torch.full((2, 3), 7.))


def test_h4_preference_CE_F64_hand_oracle_known_UNRESOLVED_and_exact_unknown_gradient():
    z = torch.tensor([[1., 2., 4.], [2., -1., 0.], [float('nan')] * 3], requires_grad=True)
    labels = torch.tensor([0, 2, -1]); mask = torch.tensor([True, True, False])
    result = owner.masked_h4_preference_cross_entropy(z, labels, mask)
    expected = torch.logsumexp(z[:2].double(), dim=1) - z[:2].double()[torch.arange(2), labels[:2]]
    assert result['known_count'] == 2 and result['loss_sum'].dtype == result['loss'].dtype == torch.float64
    torch.testing.assert_close(result['loss_sum'], expected.sum()); torch.testing.assert_close(result['loss'], expected.mean())
    gradient, = torch.autograd.grad(result['loss'], z)
    oracle = (torch.softmax(z[:2].double(), dim=1) - torch.nn.functional.one_hot(labels[:2], 3)) / 2
    torch.testing.assert_close(gradient[:2].double(), oracle, rtol=1e-6, atol=1e-8)
    assert torch.equal(gradient[2], torch.zeros(3)) and torch.isfinite(gradient).all() and torch.count_nonzero(gradient[1]) == 3
    shifted = z.detach().clone(); shifted[:2] += torch.tensor([[17.], [-9.]])
    torch.testing.assert_close(owner.masked_h4_preference_cross_entropy(shifted, labels, mask)['loss'], result['loss'])
    empty = torch.full((2, 3), float('nan'), requires_grad=True)
    zero = owner.masked_h4_preference_cross_entropy(empty, torch.full((2,), -1, dtype=torch.int64), torch.zeros(2, dtype=torch.bool))
    assert zero['loss'] is None and zero['known_count'] == 0 and zero['loss_sum'].item() == 0.
    direct, = torch.autograd.grad(zero['loss_sum'], empty); assert torch.equal(direct, torch.zeros_like(empty))


@pytest.mark.parametrize('bad', ['logit_dtype', 'logit_shape', 'label_dtype', 'mask_dtype', 'known_class', 'unknown_class', 'known_nan'])
def test_h4_preference_CE_rejects_invalid_axes_or_known_domain(bad):
    z = torch.zeros((2, 3)); y = torch.tensor([2, -1]); mask = torch.tensor([True, False])
    if bad == 'logit_dtype': z = z.double()
    if bad == 'logit_shape': z = z[:, :2]
    if bad == 'label_dtype': y = y.to(torch.int8)
    if bad == 'mask_dtype': mask = mask.to(torch.int8)
    if bad == 'known_class': y[0] = 3
    if bad == 'unknown_class': y[1] = 2
    if bad == 'known_nan': z[0, 1] = float('nan')
    with pytest.raises(ValueError): owner.masked_h4_preference_cross_entropy(z, y, mask)


def test_h4_preference_selected_optimizer_keeps_old_heads_frozen_and_second_encoder_gradient(h4_preference_setup):
    model = build_h4_preference(h4_preference_setup); frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    gradients = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = owner.masked_h4_preference_cross_entropy(model(**features())['h4_preference_logits'], torch.tensor([0, 1]), torch.ones(2, dtype=torch.bool))['loss']
        loss.backward(); gradients.append(sum(float(p.grad.double().square().sum()) for n, p in model.trainable_named_parameters() if n.startswith('backbone.') and p.grad is not None))
        assert torch.count_nonzero(model.readout.weight.grad) > 0
        optimizer.step()
    assert gradients[0] == 0. and gradients[1] > 0.
    assert frozen and all(torch.equal(v, dict(model.named_parameters())[n]) for n, v in frozen.items())
    assert all(p.requires_grad == (n.split('.')[0] in owner.REPRESENTATION_PARAMETER_ROOTS) for n, p in model.backbone.named_parameters())


@pytest.mark.parametrize('bad', ['identity', 'prior', 'initial_logits', 'normalizer', 'frozen_exit', 'shape', 'dtype'])
def test_h4_preference_strict_restore_rejects_before_copy(h4_preference_setup, bad):
    model = build_h4_preference(h4_preference_setup); before = copy.deepcopy(model.state_dict()); incoming = copy.deepcopy(before)
    incoming['readout.weight'].fill_(5.)
    if bad == 'identity': incoming['h4_preference_model_sha256'][0] ^= 1
    if bad == 'prior': incoming['h4_preference_fit_probabilities'][0] += .01
    if bad == 'initial_logits': incoming['h4_preference_initial_logits'][0] += 1
    if bad == 'normalizer': incoming['backbone.input_norm_contract_sha256'][0] ^= 1
    if bad == 'frozen_exit': incoming['backbone.exit_path_proj.weight'].add_(1)
    if bad == 'shape': incoming['readout.bias'] = torch.zeros(1)
    if bad == 'dtype': incoming['readout.bias'] = incoming['readout.bias'].double()
    with pytest.raises(ValueError): model.load_state_dict(incoming)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_h4_preference_public_checkpoint_optimizer_RNG_exact_next_step(h4_preference_setup):
    h4_preference_setup['architecture']['dropout'] = .1; model = build_h4_preference(h4_preference_setup)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    def step(body, opt):
        opt.zero_grad(set_to_none=True)
        loss = owner.masked_h4_preference_cross_entropy(body(**features())['h4_preference_logits'], torch.tensor([0, 2]), torch.ones(2, dtype=torch.bool))['loss']
        loss.backward(); opt.step()
    step(model, optimizer)
    checkpoint = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()),
        'rng': torch.get_rng_state().clone(), 'names': [n for n, _ in model.trainable_named_parameters()]}
    stream = io.BytesIO(); torch.save(checkpoint, stream); step(model, optimizer); expected_rng = torch.get_rng_state().clone()
    restored = build_h4_preference(h4_preference_setup); loaded = torch.load(io.BytesIO(stream.getvalue()), weights_only=True)
    restored.load_state_dict(loaded['model']); opt = torch.optim.AdamW(restored.trainable_parameters(), lr=.01, weight_decay=.1)
    assert loaded['names'] == [n for n, _ in restored.trainable_named_parameters()]
    opt.load_state_dict(loaded['optimizer']); torch.set_rng_state(loaded['rng']); step(restored, opt)
    assert torch.equal(expected_rng, torch.get_rng_state()) and all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
    for key, item in optimizer.state_dict()['state'].items():
        assert all(torch.equal(value, opt.state_dict()['state'][key][name]) for name, value in item.items())
    for invalid in ({'strict': False}, {'assign': True}):
        with pytest.raises(ValueError, match='STRICT_RESTORE_ONLY'): restored.load_state_dict(loaded['model'], **invalid)
    restored.backbone.exit_path_proj.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='H4_PREFERENCE_TRAINABLE_PARAMETER_MASK'): restored.trainable_parameters()


@pytest.fixture
def h4_factored_setup(h4_preference_setup):
    return {**h4_preference_setup, 'factorization_design_ref': copy.deepcopy(owner.H4_FACTORIZATION_DESIGN_REF)}


def build_h4_factored(args, **kw):
    torch.manual_seed(73)
    return owner.build_h4_factored_preference_model(**args, **kw)


def test_h4_factored_contract_metadata_only_and_same_frozen_data(h4_factored_setup, monkeypatch):
    args = {k: v for k, v in h4_factored_setup.items() if k != 'device'}; before = copy.deepcopy(args)
    parent = owner.h4_preference_model_contract(**{k: v for k, v in args.items() if k != 'factorization_design_ref'})
    def forbidden(*a, **kw): raise AssertionError('NO_MODEL_OR_IO_OR_PRIOR_FIT')
    monkeypatch.setattr(nn.Module, '__init__', forbidden)
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', forbidden)
    monkeypatch.setattr(owner.np, 'load', forbidden)
    spec = owner.h4_factored_preference_model_contract(**args)
    assert args == before and spec['schema_version'] == owner.H4_FACTORED_PREFERENCE_MODEL_SCHEMA
    assert spec['model_function'] == 'native_h4_factored_preference'
    assert spec['parent_model_contract_sha256'] == parent['contract_sha256']
    assert spec['factorization_design_ref'] == owner.H4_FACTORIZATION_DESIGN_REF
    assert spec['design_ref'] == parent['design_ref'] != spec['factorization_design_ref']
    assert spec['component_order'] == ['PREFERENCE_EVENT', 'UP_GIVEN_PREFERENCE_EVENT']
    assert spec['class_order'] == ['UP', 'DOWN', 'UNRESOLVED']
    assert spec['initial_component_logits_float32'] == [0., 0.] and 'initial_logits_float32' not in spec
    for key in ('input_binding', 'input_normalization_sha256', 'architecture', 'backbone_geometry',
                'timeframes', 'task_contract_sha256', 'target_certificate_sha256', 'fit_class_prior_sha256',
                'FIT_class_counts', 'fit_class_probabilities_float64', 'normalization',
                'trainable_backbone_parameter_roots', 'unused_backbone_parameters', 'zero_known'):
        assert spec[key] == parent[key]
    assert not spec['training_admitted'] and not spec['Entry_Exit_trade_authority']


@pytest.mark.parametrize('bad', ['design_path', 'design_sha', 'extra_key', 'relative_path', 'normalizer', 'task', 'prior'])
def test_h4_factored_rejects_wrong_identity_before_factory(h4_factored_setup, monkeypatch, bad):
    a = copy.deepcopy(h4_factored_setup)
    if bad == 'design_path': a['factorization_design_ref']['path'] = '/other/design.json'
    if bad == 'design_sha': a['factorization_design_ref']['sha256'] = '0' * 64
    if bad == 'extra_key': a['factorization_design_ref']['schema'] = 'wrong'
    if bad == 'relative_path': a['factorization_design_ref']['path'] = 'relative.json'
    if bad == 'normalizer': a['input_normalization']['fit_population']['issue_rows'] += 1
    if bad == 'task': a['task_contract']['class_order'] = ['DOWN', 'UP', 'UNRESOLVED']
    if bad == 'prior': a['fit_class_prior']['probabilities'][0] += .01
    monkeypatch.setattr(owner.native, 'build_native_bar_direction_model', lambda **kw: pytest.fail('constructed rejected identity'))
    with pytest.raises(ValueError): owner.build_h4_factored_preference_model(**a)


@pytest.mark.parametrize('counts', [[1, 2, 1], [2, 1, 1]])
def test_h4_factored_biases_derive_existing_prior_without_refit(h4_factored_setup, counts):
    a = copy.deepcopy(h4_factored_setup)
    a['task_contract']['expected_class_counts'] = counts; a['target_certificate']['class_counts'] = counts
    a['fit_class_prior'].update(class_counts=counts, class_counts_float64=[float(v) for v in counts], probabilities=[v / 4 for v in counts])
    _h4_reseal_model_metadata(a)
    model = build_h4_factored(a); up, down, unresolved = counts
    expected = torch.tensor([math.log((up + down) / unresolved), math.log(up / down)], dtype=torch.float32)
    assert torch.equal(model.readout.bias, expected)
    assert model.research_objective['initial_component_logits_float32'] == expected.double().tolist()
    prior = torch.tensor([v / 4 for v in counts], dtype=torch.float64)
    assert torch.equal(model.h4_preference_fit_probabilities, prior)
    p, q = expected.double().sigmoid()
    torch.testing.assert_close(torch.stack((p * q, p * (1 - q), 1 - p)), prior, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize('mixed_modes', [False, True])
def test_h4_factored_parent_witness_install_preserves_body_RNG_modes_buffers(h4_factored_setup, mixed_modes, monkeypatch):
    a = copy.deepcopy(h4_factored_setup); a['architecture']['dropout'] = .1
    parent_args = {k: v for k, v in a.items() if k != 'factorization_design_ref'}
    torch.manual_seed(73); parent = owner.build_h4_preference_model(**parent_args).train(True)
    parent_state = copy.deepcopy(parent.state_dict()); parent_rng = torch.get_rng_state().clone()
    parent_names = [n for n, _ in parent.trainable_named_parameters()]; observed = {}
    def forbidden(*args, **kwargs): raise AssertionError('HEAD_INSTALL_MUST_NOT_TOUCH_CUDA_RNG')
    def observe(model):
        assert model.research_objective == parent.research_objective and model.readout.out_features == 3
        assert torch.equal(torch.get_rng_state(), parent_rng)
        assert [n for n, _ in model.trainable_named_parameters()] == parent_names
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in parent_state.items())
        if mixed_modes: model.backbone.dropout.eval(); model.readout.eval()
        observed.update(rng=torch.get_rng_state().clone(), state=copy.deepcopy(model.state_dict()),
            modes={n: m.training for n, m in model.named_modules()}, body_id=id(model.backbone), model_id=id(model))
        monkeypatch.setattr(torch.cuda, 'get_rng_state_all', forbidden)
        monkeypatch.setattr(torch.cuda, 'set_rng_state_all', forbidden)
        monkeypatch.setattr(torch.cuda, 'get_rng_state', forbidden)
        monkeypatch.setattr(torch.cuda, 'set_rng_state', forbidden)
    model = build_h4_factored(a, parent_factory_observer=observe)
    assert id(model) == observed['model_id'] and id(model.backbone) == observed['body_id']
    assert torch.equal(torch.get_rng_state(), observed['rng'])
    assert {n: m.training for n, m in model.named_modules()} == observed['modes']
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in observed['state'].items()
               if k.startswith('backbone.') or k == 'h4_preference_fit_probabilities')
    assert [n for n, _ in model.trainable_named_parameters()] == parent_names
    assert model.readout.out_features == 2 and torch.count_nonzero(model.readout.weight) == 0
    assert 'h4_preference_initial_logits' not in model.state_dict()
    raw = features(); output = model(**raw)
    assert set(output) == {'h4_preference_component_logits', 'h4_preference_prediction_valid'}
    assert torch.equal(output['h4_preference_component_logits'], model.h4_preference_initial_component_logits.expand(2, 2))
    assert output['h4_preference_component_logits'].dtype == torch.float32
    assert output['h4_preference_prediction_valid'].shape == (2, 1) and output['h4_preference_prediction_valid'].dtype == torch.bool
    assert output['h4_preference_prediction_valid'].all()
    assert model.backbone.calls == 1 and all(model.backbone.received[k] is v for k, v in raw.items())


def test_h4_factored_forward_uses_M5_hidden_once(h4_factored_setup, monkeypatch):
    model = build_h4_factored(h4_factored_setup)
    def representation(**packet):
        assert packet.pop('research_representation_only') is packet.pop('research_timeframe_representations') is True
        return {'entry_q_timeframe_hidden': torch.tensor([7., 11., 13., 17., 19.])[None, :, None].expand(2, 5, model.research_objective['d_model'])}
    monkeypatch.setattr(model.backbone, 'forward', representation)
    with torch.no_grad(): model.readout.weight[:, 0] = 1.; model.readout.bias.zero_()
    assert torch.equal(model.forward_h4_factored_preference(**features())['h4_preference_component_logits'], torch.full((2, 2), 7.))


def test_h4_factored_joint_likelihood_F64_chain_rule_same_denominator_and_unknown_gradient():
    z = torch.tensor([[.3, -.7], [-3., 2.], [2., -5.], [float('nan'), float('nan')]], requires_grad=True)
    labels = torch.tensor([0, 1, 2, -1]); mask = labels >= 0
    result = owner.masked_h4_factored_preference_loss(z, labels, mask); e, s = z[:3].double().unbind(1)
    probabilities = torch.stack((e.sigmoid() * s.sigmoid(), e.sigmoid() * (-s).sigmoid(), (-e).sigmoid()), dim=1)
    oracle = -torch.log(probabilities)[torch.arange(3), labels[:3]].sum()
    assert result['known_count'] == 3 and result['side_known_count'] == 2
    assert result['loss_sum'].dtype == result['loss'].dtype == torch.float64
    torch.testing.assert_close(result['loss_sum'], oracle, rtol=1e-14, atol=1e-14)
    assert torch.equal(result['loss_sum'], result['event_loss_sum'] + result['side_loss_sum'])
    torch.testing.assert_close(result['loss'], oracle / 3)
    grad, = torch.autograd.grad(result['loss'], z); expected = torch.zeros_like(z)
    expected[:3, 0] = (e.sigmoid() - torch.tensor([1., 1., 0.])) / 3
    expected[:2, 1] = (s[:2].sigmoid() - torch.tensor([1., 0.])) / 3
    torch.testing.assert_close(grad, expected)
    assert torch.equal(grad[2:, 1], torch.zeros(2)) and torch.equal(grad[3], torch.zeros(2))


@pytest.mark.parametrize('label', [0, 1, 2, -1])
def test_h4_factored_free_head_parameter_gradients_and_shared_body_event_path(label):
    hidden = torch.tensor([[.5, 1.]], requires_grad=True); head = nn.Linear(2, 2)
    with torch.no_grad(): head.weight.fill_(.25); head.bias.fill_(.1)
    result = owner.masked_h4_factored_preference_loss(head(hidden), torch.tensor([label]), torch.tensor([label >= 0]))
    weight, bias, body = torch.autograd.grad(result['loss_sum'], (head.weight, head.bias, hidden))
    if label == -1:
        assert torch.equal(weight, torch.zeros_like(weight)) and torch.equal(bias, torch.zeros_like(bias))
        assert torch.equal(body, torch.zeros_like(body))
    else:
        assert torch.count_nonzero(weight[0]) == 2 and bias[0] != 0 and torch.count_nonzero(body) == 2
        if label == 2: assert torch.equal(weight[1], torch.zeros(2)) and bias[1] == 0
        else: assert torch.count_nonzero(weight[1]) == 2 and bias[1] != 0


def test_h4_factored_extreme_finite_F32_and_empty_known_are_stable():
    maximum = torch.finfo(torch.float32).max
    z = torch.tensor([[maximum, -maximum], [-maximum, maximum], [maximum, maximum]], requires_grad=True)
    result = owner.masked_h4_factored_preference_loss(z, torch.tensor([0, 1, 2]), torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(result['loss_sum']) and result['loss_sum'].dtype == torch.float64
    result['loss'].backward(); assert torch.isfinite(z.grad).all() and z.grad[2, 1] == 0
    empty = torch.full((2, 2), float('nan'), requires_grad=True)
    result = owner.masked_h4_factored_preference_loss(empty, torch.full((2,), -1, dtype=torch.int64), torch.zeros(2, dtype=torch.bool))
    assert result['known_count'] == result['side_known_count'] == 0 and result['loss'] is None
    assert result['loss_sum'].item() == result['event_loss_sum'].item() == result['side_loss_sum'].item() == 0
    result['loss_sum'].backward(); assert torch.equal(empty.grad, torch.zeros_like(empty))


@pytest.mark.parametrize('bad', ['logit_dtype', 'logit_shape', 'label_dtype', 'mask_dtype', 'known_class', 'unknown_class', 'known_nan'])
def test_h4_factored_loss_rejects_invalid_axes_and_domain(bad):
    z = torch.zeros((2, 2)); labels = torch.tensor([2, -1]); mask = torch.tensor([True, False])
    if bad == 'logit_dtype': z = z.double()
    if bad == 'logit_shape': z = z[:, :1]
    if bad == 'label_dtype': labels = labels.to(torch.int8)
    if bad == 'mask_dtype': mask = mask.to(torch.int8)
    if bad == 'known_class': labels[0] = 3
    if bad == 'unknown_class': labels[1] = 2
    if bad == 'known_nan': z[0, 1] = float('nan')
    with pytest.raises(ValueError): owner.masked_h4_factored_preference_loss(z, labels, mask)


@pytest.mark.parametrize('bad', ['identity', 'prior', 'initial_components', 'old_parent', 'frozen_exit', 'shape', 'dtype'])
def test_h4_factored_strict_restore_wrong_identity_rejected_before_copy(h4_factored_setup, bad):
    model = build_h4_factored(h4_factored_setup); before = copy.deepcopy(model.state_dict()); incoming = copy.deepcopy(before)
    incoming['readout.weight'].fill_(5.)
    if bad == 'identity': incoming['h4_preference_model_sha256'][0] ^= 1
    if bad == 'prior': incoming['h4_preference_fit_probabilities'][0] += .01
    if bad == 'initial_components': incoming['h4_preference_initial_component_logits'][0] += 1
    if bad == 'old_parent': incoming = build_h4_preference({k: v for k, v in h4_factored_setup.items() if k != 'factorization_design_ref'}).state_dict()
    if bad == 'frozen_exit': incoming['backbone.exit_path_proj.weight'].add_(1)
    if bad == 'shape': incoming['readout.bias'] = torch.zeros(3)
    if bad == 'dtype': incoming['readout.bias'] = incoming['readout.bias'].double()
    with pytest.raises(ValueError): model.load_state_dict(incoming)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_h4_factored_known_UNRESOLVED_event_updates_shared_body_and_zero_direct_side(h4_factored_setup):
    model = build_h4_factored(h4_factored_setup)
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=0.); body_gradients = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = owner.masked_h4_factored_preference_loss(model(**features())['h4_preference_component_logits'], torch.tensor([2, -1]), torch.tensor([True, False]))['loss']
        loss.backward(); assert torch.count_nonzero(model.readout.weight.grad[0]) > 0
        assert torch.equal(model.readout.weight.grad[1], torch.zeros_like(model.readout.weight.grad[1])) and model.readout.bias.grad[1] == 0
        body_gradients.append(sum(float(p.grad.double().square().sum()) for n, p in model.trainable_named_parameters() if n.startswith('backbone.') and p.grad is not None))
        optimizer.step()
    assert body_gradients[0] == 0. and body_gradients[1] > 0.
    assert all(torch.equal(v, dict(model.named_parameters())[n]) for n, v in frozen.items())


def test_h4_factored_public_checkpoint_optimizer_RNG_exact_next_step(h4_factored_setup):
    a = copy.deepcopy(h4_factored_setup); a['architecture']['dropout'] = .1
    model = build_h4_factored(a); optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=.01, weight_decay=.1)
    def step(body, opt):
        opt.zero_grad(set_to_none=True)
        loss = owner.masked_h4_factored_preference_loss(body(**features())['h4_preference_component_logits'], torch.tensor([0, 2]), torch.ones(2, dtype=torch.bool))['loss']
        loss.backward(); opt.step()
    step(model, optimizer)
    checkpoint = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': torch.get_rng_state().clone(), 'names': [n for n, _ in model.trainable_named_parameters()]}
    stream = io.BytesIO(); torch.save(checkpoint, stream); step(model, optimizer); expected_rng = torch.get_rng_state().clone()
    restored = build_h4_factored(a); loaded = torch.load(io.BytesIO(stream.getvalue()), weights_only=True)
    restored.load_state_dict(loaded['model']); opt = torch.optim.AdamW(restored.trainable_parameters(), lr=.01, weight_decay=.1)
    assert loaded['names'] == [n for n, _ in restored.trainable_named_parameters()]
    opt.load_state_dict(loaded['optimizer']); torch.set_rng_state(loaded['rng']); step(restored, opt)
    assert torch.equal(expected_rng, torch.get_rng_state()) and all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
    for key, item in optimizer.state_dict()['state'].items():
        assert all(torch.equal(value, opt.state_dict()['state'][key][name]) for name, value in item.items())
    for invalid in ({'strict': False}, {'assign': True}):
        with pytest.raises(ValueError, match='STRICT_RESTORE_ONLY'): restored.load_state_dict(loaded['model'], **invalid)
