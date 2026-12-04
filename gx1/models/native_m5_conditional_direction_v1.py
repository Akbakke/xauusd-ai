"""Pure full-native conditional SIDE research; caller owns IO and run admission.

Raw provider packets pass once through the existing native normalizer/encoders.
The sole new readout uses the M5-clock fused hidden state. No state, Entry or Exit
head is called or optimized. Synthetic tests establish mechanics only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from gx1.contracts import entry_model_native_input_normalization_v1 as normalization
from gx1.contracts import market_state_ta_integrated_model_v1 as native
from gx1.features import entry_specialist_feature_groups_v1 as families

SCHEMA = 'gx1_native_m5_conditional_direction_v1'
TASK_SCHEMA = 'gx1_F1_H1_q90_conditional_first_cause_v1'
HEAD_NAME = 'first_cause.H1.q90.UP_given_first_any_event'
TIMEFRAMES = ('M5', 'M15', 'H1', 'H4', 'D1')
# Exact modules used by the native representation branch, before its early return.
# Everything else remains checkpointed but frozen and excluded from the optimizer.
REPRESENTATION_PARAMETER_ROOTS = (
    'seq_proj', 'snap_proj', 'signal_nominal_embeddings', 'encoder',
    'ctx_cat_embeddings', 'fuse', 'specialist_proj', 'specialist_encoder',
    'specialist_ctx_cont_proj', 'specialist_ctx_cont_nominal_embeddings',
    'specialist_ctx_cont_nominal_out', 'specialist_ctx_cat_proj',
    'specialist_context_out', 'family_context_global', 'specialist_token_identity',
    'specialist_cross_attn', 'specialist_gate', 'specialist_token_gate',
    'specialist_out', 'mtf_nominal_embeddings', 'mtf_family_proj',
    'mtf_family_encoder', 'mtf_feature_context_gate', 'family_axis_attn',
    'timeframe_axis_attn', 'family_tf_token_identity', 'family_tf_context_gate',
    'family_tf_token_gate', 'family_tf_cooperation_out', 'cross_tf_attn',
    'tf_token_identity', 'tf_gate_logits', 'tf_context_gate', 'tf_token_gate',
    'cross_tf_out', 'entry_q_joint_norm', 'entry_q_joint_in',
)


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_CONDITIONAL_DIRECTION_' + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _sealed(value, reason):
    _need(type(value) is dict and value.get('contract_sha256') == _sha(
        {k: v for k, v in value.items() if k != 'contract_sha256'}), reason)
    return copy.deepcopy(value)


def _task_and_prior(task_contract, fit_prior):
    task = _sealed(task_contract, 'TASK_HASH')
    prior = _sealed(fit_prior, 'PRIOR_HASH')
    task_bytes = (json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    _need(task.get('schema_version') == TASK_SCHEMA + '_task_contract'
          and task.get('head_name') == HEAD_NAME
          and task.get('input_timeframes') == list(TIMEFRAMES)
          and task.get('supervised_timeframe') == 'H1' and task.get('quantile') == 'q90'
          and task.get('binary_classes') == {'0': 'DOWN', '1': 'UP'}
          and task.get('original_state_target_changed') is False
          and task.get('Entry_or_trade_authority') is False, 'EXACT_TASK')
    _need(prior.get('schema_version') == TASK_SCHEMA + '_FIT_class_prior'
          and prior.get('status') == 'SUPPORTED_FINITE_OWN_FIT_PRIOR'
          and prior.get('epsilon_used') is False and prior.get('both_classes_known') is True
          and prior.get('task_contract', {}).get('sha256') == hashlib.sha256(task_bytes).hexdigest(),
          'EXACT_PRIOR_TASK')
    down, up, known, unknown, rows = (prior.get(k) for k in
        ('FIT_DOWN_negative', 'FIT_UP_positive', 'FIT_known', 'FIT_unknown', 'full_FIT_rows'))
    _need(all(type(v) is int for v in (down, up, known, unknown, rows))
          and down > 0 and up > 0 and unknown >= 0
          and down + up == known and known + unknown == rows
          and prior.get('positive_probability') == up / known, 'PRIOR_COUNTS')
    return task, prior


def contract(*, input_normalization, input_binding, architecture, task_contract, fit_prior):
    """Validate metadata only; does not construct a model or fit statistics."""
    binding = native.require_native_bar_input_binding(input_binding)
    norm = normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile = families.compile_technical_only_entry_execution_profile()
    expected_profile = {'name': profile['name'], 'contract_sha256': profile['contract_sha256']}
    _need(binding['execution_profile'] == norm.get('execution_profile') == expected_profile
          and binding['schema_version'] == 'gx1_native_m5_bar_direction_inputs_v1'
          and binding['input_normalization_sha256'] == norm['contract_sha256']
          and binding['source_axes_sha256'] == norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256'] == norm['feature_provider_contract_sha256'],
          'PURE_XAU_INPUT_IDENTITY')
    task, prior = _task_and_prior(task_contract, fit_prior)
    population = norm['fit_population']
    _need(population['cutoff_ns'] == prior['fit_cutoff_ns']
          and population['issue_rows'] == prior['full_FIT_rows']
          and population['selected_issue_ns_sha256'] == prior['full_FIT_issue_ns_sha256']
          and population['selected_source_rows_sha256'] == prior['full_FIT_source_rows_sha256'],
          'EXACT_FULL_FIT_NORMALIZATION_POPULATION')
    keys = {'dropout', 'multi_tf_num_layers', 'multi_tf_scale', 'specialist_num_layers',
            'specialist_fusion_scale', 'cross_family_fusion_scale'}
    _need(type(architecture) is dict and set(architecture) == keys, 'ARCHITECTURE_KEYS')
    for key, value in architecture.items():
        _need((type(value) is int and value > 0) if key.endswith('num_layers') else
              (type(value) in (int, float) and math.isfinite(value)
               and (0 <= value < 1 if key == 'dropout' else value > 0)), 'ARCHITECTURE_VALUE')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    width = CtxModelConfig.__dataclass_fields__['d_model'].default
    value = {'schema_version': SCHEMA, 'input_binding': copy.deepcopy(binding),
        'input_normalization_sha256': norm['contract_sha256'],
        'architecture': copy.deepcopy(architecture), 'backbone_geometry': native.native_bar_backbone_geometry(),
        'task_contract_sha256': task['contract_sha256'], 'fit_prior_sha256': prior['contract_sha256'],
        'head_name': HEAD_NAME, 'd_model': width, 'readout': 'fresh_Linear_M5_fused_hidden_to_1',
        'normalization': 'raw_nine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots': list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters': 'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'loss': 'proper_BCE_sum_over_known_conditional_side_only_no_class_or_task_weights',
        'zero_known': 'zero_differentiable_sum_no_mean_no_optimizer_update',
        'initial': 'zero_readout_weight_bias_logit_frozen_own_FIT_prior',
        'original_state_targets_changed': False, 'timeframes': list(TIMEFRAMES),
        'GC_external_macro_M1_inputs': False, 'Entry_Exit_trade_authority': False,
        'training_admitted': False}
    return {**value, 'contract_sha256': _sha(value)}


class NativeConditionalDirectionModel(nn.Module):
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
                 task_contract, fit_prior):
        super().__init__()
        self._spec = contract(input_normalization=input_normalization, input_binding=input_binding,
            architecture=architecture, task_contract=task_contract, fit_prior=fit_prior)
        _need(type(backbone) is native.EntryV10CtxHybridTransformer, 'BACKBONE_TYPE')
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = nn.Linear(self._spec['d_model'], 1, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.readout.weight.zero_()
            p = fit_prior['positive_probability']
            self.readout.bias.fill_(math.log(p) - math.log1p(-p))
        self.register_buffer('conditional_direction_model_sha256', torch.tensor(
            list(bytes.fromhex(self._spec['contract_sha256'])), dtype=torch.uint8, device=device))
        self._require_binding()

    @property
    def research_objective(self):
        return copy.deepcopy(self._spec)

    def _require_binding(self):
        spec = self._spec
        _sealed(spec, 'MODEL_SPEC_HASH')
        body, binding = self.backbone, spec['input_binding']
        norm = body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None
              and body.entry_execution_profile == binding['execution_profile']
              and body.cfg.d_model == spec['d_model']
              and norm['contract_sha256'] == binding['input_normalization_sha256']
              and norm['source_axes_sha256'] == binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256'] == binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg, k) == v for k, v in spec['architecture'].items())
              and body.cfg.seq_len == spec['backbone_geometry']['local']
              and all(getattr(body.cfg, tf.lower() + '_seq_len') == spec['backbone_geometry'][tf]
                      for tf in TIMEFRAMES), 'BODY_IDENTITY')
        body.require_input_normalization_state()
        expected = torch.tensor(list(bytes.fromhex(spec['contract_sha256'])), dtype=torch.uint8,
                                device=self.conditional_direction_model_sha256.device)
        _need(torch.equal(self.conditional_direction_model_sha256, expected), 'MODEL_IDENTITY_BUFFER')
        _need(type(self.readout) is nn.Linear and self.readout.in_features == spec['d_model']
              and self.readout.out_features == 1
              and all(p.requires_grad and p.dtype == torch.float32
                      and p.device == body.entry_q_joint_in.weight.device for p in self.readout.parameters()),
              'READOUT_BINDING')
        for name, parameter in body.named_parameters():
            _need(parameter.requires_grad == (name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS),
                  'TRAINABLE_PARAMETER_MASK')

    def trainable_named_parameters(self):
        self._require_binding()
        return tuple((name, p) for name, p in self.named_parameters() if p.requires_grad)

    def trainable_parameters(self):
        return tuple(p for _, p in self.trainable_named_parameters())

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v, torch.Tensor) for v in features.values()), 'FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True,
                               research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']
        _need(hidden.dtype == torch.float32
              and hidden.shape == (features['seq_x'].shape[0], len(TIMEFRAMES), self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()), 'HIDDEN_AXIS')
        logits = self.readout(hidden[:, 0])
        _need(bool(torch.isfinite(logits).all()), 'FINITE_LOGITS')
        return {'conditional_side_logits': logits,
                'conditional_side_prediction_valid': torch.ones_like(logits, dtype=torch.bool)}

    def load_state_dict(self, state_dict, strict=True, assign=False):
        _need(strict is True and assign is False, 'STRICT_RESTORE_ONLY')
        return super().load_state_dict(state_dict, strict=True, assign=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self._require_binding()
        incoming = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        expected = self.state_dict()
        _need(set(incoming) == set(expected), 'STATE_KEYS')
        for name, value in incoming.items():
            _need(isinstance(value, torch.Tensor) and value.device.type != 'meta'
                  and value.shape == expected[name].shape and value.dtype == expected[name].dtype
                  and bool(torch.isfinite(value).all()), 'STATE_TENSOR')
        immutable = {n for n, _ in self.named_buffers() if n in expected}
        immutable.update(n for n, p in self.named_parameters() if not p.requires_grad)
        _need(all(torch.equal(incoming[n].detach().cpu(), expected[n].detach().cpu())
                  for n in immutable), 'IMMUTABLE_STATE')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)


def build_model(*, input_normalization, input_binding, architecture, task_contract, fit_prior, device):
    """Fresh native factory only. The caller seeds RNG and authenticates inputs."""
    contract(input_normalization=input_normalization, input_binding=input_binding,
             architecture=architecture, task_contract=task_contract, fit_prior=fit_prior)
    backbone = native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeConditionalDirectionModel(backbone, input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, task_contract=task_contract,
        fit_prior=fit_prior).to(device)


def masked_bce_sums(logits, side_up, side_known):
    """Unknown cells get no direct gradient; zero support has no defined mean."""
    _need(isinstance(logits, torch.Tensor) and logits.dtype == torch.float32
          and logits.ndim == 2 and logits.shape[1] == 1 and logits.shape[0] > 0
          and isinstance(side_up, torch.Tensor) and isinstance(side_known, torch.Tensor)
          and side_up.dtype == side_known.dtype == torch.bool
          and side_up.shape == side_known.shape == logits.shape
          and side_up.device == side_known.device == logits.device, 'LOSS_AXES')
    selected = logits[side_known]
    _need(bool(torch.isfinite(selected).all()), 'FINITE_KNOWN_LOGITS')
    loss_sum = F.binary_cross_entropy_with_logits(selected, side_up[side_known].float(), reduction='sum')
    return {'loss_sum': loss_sum, 'known_count': int(side_known.sum().item())}


# Separate data/statistics authority. The existing SIDE model above is unchanged.
import numpy as np

RELATIVE_PATH_SCHEMA = 'gx1_native_m5_relative_path_fit_v1'
RELATIVE_PATH_TARGET_NAMES = ('D_MFE', 'D_upperMAE')
RELATIVE_PATH_SOURCE_NAMES = tuple(field + '.H1.' + side + '.ATR'
    for side in ('UP', 'DOWN') for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'))
RELATIVE_PATH_SOURCE_KEYS = ('issue_ns', 'source_rows', 'regression', 'regression_mask',
    'regression_available_ns', 'endpoint_ns', 'path_observed', 'path_mature', 'scale_known',
    'mfe_atr', 'pre_mfe_mae_lower_atr', 'pre_mfe_mae_upper_atr')
RELATIVE_PATH_TARGET_KEYS = ('issue_ns', 'source_rows', 'contrast_atr', 'contrast_mask', 'contrast_available_ns')
_RELATIVE_PATH_TICK_NS = 300_000_000_000
_RELATIVE_PATH_H1_NS = 12 * _RELATIVE_PATH_TICK_NS


def _relative_path_array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _relative_path_headers(packet):
    return {key: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': _relative_path_array_sha(a)}
            for key, a in packet.items()}


def _relative_path_bound_arrays(packet, headers, keys):
    for key in keys:
        a, h = packet[key], headers[key]
        _need(isinstance(a, np.ndarray) and list(a.shape) == h['shape'] and a.dtype.str == h['dtype']
              and _relative_path_array_sha(a) == h['sha256'], 'RELATIVE_PATH_ARRAY:' + key)


def _relative_path_ref(value):
    _need(type(value) is dict and set(value) == {'path', 'sha256'}
          and type(value['path']) is str and value['path'].startswith('/')
          and type(value['sha256']) is str and len(value['sha256']) == 64
          and all(c in '0123456789abcdef' for c in value['sha256']), 'RELATIVE_PATH_TYPEDREF')
    return copy.deepcopy(value)


def relative_path_fit_contract(*, source_certificate, source_certificate_ref, source_schema,
        source_schema_ref, fit_cutoff_ns, expected_known_rows):
    """Metadata only. Caller authenticates original file bytes and closed parents."""
    schema = _sealed(source_schema, 'RELATIVE_PATH_ORIGINAL_SCHEMA_HASH')
    cert = source_certificate
    cert_ref, schema_ref = map(_relative_path_ref, (source_certificate_ref, source_schema_ref))
    arrays_ref = _relative_path_ref(cert['arrays'])
    _need(cert['fold_id'] == schema['fold_id'] == 'F1' and cert['population_role'] == 'FIT'
          and cert['M1_used'] is False and cert['TEST_rows'] == 0
          and schema['timeframes'] == list(TIMEFRAMES) and schema['side_order'] == ['UP', 'DOWN']
          and schema['model_input'] is False and schema['unknown_float'] == 'NaN_with_false_mask'
          and cert['model_schema'] == schema_ref
          and cert['target_contract_sha256'] == schema['contract_sha256'], 'RELATIVE_PATH_ORIGINAL_IDENTITY')
    _need(type(fit_cutoff_ns) is int and fit_cutoff_ns == cert['upper_ns']
          and type(cert['lower_ns']) is int and 0 < cert['lower_ns'] < fit_cutoff_ns
          and cert['lower_ns'] % _RELATIVE_PATH_TICK_NS == fit_cutoff_ns % _RELATIVE_PATH_TICK_NS == 0
          and type(cert['rows']) is int and cert['rows'] > 0
          and type(expected_known_rows) is int and 0 < expected_known_rows <= cert['rows'],
          'RELATIVE_PATH_FIT_POPULATION')
    names, coordinates = schema['regression_names'], schema['regression']
    _need(type(names) is list and len(names) == len(set(names)) == len(coordinates) == 35
          and names == [c['name'] for c in coordinates]
          and all(name in names for name in RELATIVE_PATH_SOURCE_NAMES), 'RELATIVE_PATH_SOURCE_NAMES')
    selected = []
    for side in range(2):
        for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
            name = field + '.H1.' + ('UP', 'DOWN')[side] + '.ATR'
            j = names.index(name); c = coordinates[j]
            _need(c == {'name': name, 'field': field + '_atr', 'index': [2, side],
                'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'}, 'RELATIVE_PATH_COORDINATE')
            selected.append({'column': j, **c})
    value = {'schema_version': RELATIVE_PATH_SCHEMA + '_task_contract',
        'target_names': list(RELATIVE_PATH_TARGET_NAMES), 'target_unit': 'issue_causal_H1_ATR',
        'operation': 'UP_minus_DOWN', 'signed_targets': True, 'source_coordinates': selected,
        'contrast_source_columns': [[selected[0]['column'], selected[3]['column']],
                                    [selected[2]['column'], selected[5]['column']]],
        'source_certificate': cert_ref, 'source_arrays': arrays_ref, 'source_schema': schema_ref,
        'source_certificate_semantic_sha256': _sha(cert), 'original_target_contract_sha256': schema['contract_sha256'],
        'fold_id': 'F1', 'population_role': 'FIT', 'rows': cert['rows'], 'lower_ns': cert['lower_ns'],
        'fit_cutoff_ns': fit_cutoff_ns, 'expected_known_rows': expected_known_rows,
        'issue_ns_sha256': cert['issue_ns_sha256'], 'source_rows_sha256': cert['source_rows_sha256'],
        'known': 'identical six original H1 fullpath&scale_known&finite masks; availability at exact H1 endpoint before FIT cutoff',
        'unknown': 'NaN_false_minus1_preserving_full_issue_axis', 'model_input': False,
        'statistics': 'own_F64_mean_and_sqrt_mean_square_per_signed_contrast_no_centering',
        'input_normalization_refit': False, 'epsilon_used': False, 'clipping_used': False,
        'SCORE_statistics': False, 'scientific_fit_admitted': False, 'Entry_Exit_trade_authority': False}
    return {**value, 'contract_sha256': _sha(value)}


def project_relative_path_fit_targets(*, source_arrays, source_certificate, source_schema,
        task_contract, max_rows):
    """Validate supplied original FIT bytes and project two signed targets; no IO."""
    task = _sealed(task_contract, 'RELATIVE_PATH_TASK_HASH')
    expected = relative_path_fit_contract(source_certificate=source_certificate,
        source_certificate_ref=task['source_certificate'], source_schema=source_schema,
        source_schema_ref=task['source_schema'], fit_cutoff_ns=task['fit_cutoff_ns'],
        expected_known_rows=task['expected_known_rows'])
    _need(task == expected, 'RELATIVE_PATH_TASK_BINDING')
    issue, rows = source_arrays['issue_ns'], source_arrays['source_rows']
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and type(max_rows) is int and 0 < len(issue) <= max_rows, 'RELATIVE_PATH_ROW_BOUND')
    n = len(issue); h = 2
    _need(n == task['rows'] and rows.dtype == np.int64 and rows.shape == (n,)
          and np.all(np.diff(issue) > 0) and np.all(issue % _RELATIVE_PATH_TICK_NS == 0)
          and np.all(issue >= task['lower_ns']) and np.all(issue < task['fit_cutoff_ns'])
          and np.all(issue <= np.iinfo(np.int64).max - _RELATIVE_PATH_H1_NS)
          and np.all(np.diff(rows) > 0) and np.all(rows >= 0)
          and _relative_path_array_sha(issue) == task['issue_ns_sha256']
          and _relative_path_array_sha(rows) == task['source_rows_sha256'], 'RELATIVE_PATH_AXES')
    _relative_path_bound_arrays(source_arrays, source_certificate['array_headers'], RELATIVE_PATH_SOURCE_KEYS)
    for key in ('path_observed', 'path_mature', 'scale_known'):
        _need(source_arrays[key].dtype == np.bool_ and source_arrays[key].shape == (n, 5), 'RELATIVE_PATH_PATH_MASK')
    endpoint = source_arrays['endpoint_ns']
    _need(endpoint.dtype == np.int64 and endpoint.shape == (n, 5)
          and np.array_equal(endpoint[:, h], issue + _RELATIVE_PATH_H1_NS), 'RELATIVE_PATH_ENDPOINT_CLOCK')
    regression, mask, available = (source_arrays[k] for k in ('regression', 'regression_mask', 'regression_available_ns'))
    _need(regression.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
          and regression.shape == mask.shape == available.shape == (n, 35), 'RELATIVE_PATH_GENERIC_AXES')
    indices = [c['column'] for c in task['source_coordinates']]
    direct = []
    for coordinate in task['source_coordinates']:
        field = source_arrays[coordinate['field']]
        _need(field.dtype == np.float64 and field.shape == (n, 5, 2), 'RELATIVE_PATH_DIRECT_AXES')
        direct.append(field[:, h, coordinate['index'][1]])
    direct = np.column_stack(direct)
    base = source_arrays['path_observed'][:, h] & source_arrays['scale_known'][:, h]
    six_mask = base[:, None] & np.isfinite(direct)
    _need(np.all(six_mask == six_mask[:, :1]) and np.array_equal(mask[:, indices], six_mask),
          'RELATIVE_PATH_SIX_MASK_IDENTITY')
    known = six_mask[:, 0]
    _need(int(known.sum()) == task['expected_known_rows']
          and np.all(~source_arrays['path_observed'][:, h] | source_arrays['path_mature'][:, h])
          and np.all(endpoint[known, h] < task['fit_cutoff_ns']), 'RELATIVE_PATH_MATURE_KNOWN_COHORT')
    _need(np.array_equal(regression[:, indices], np.where(six_mask, direct, np.nan), equal_nan=True)
          and np.array_equal(available[:, indices], np.where(six_mask, endpoint[:, h, None], -1)),
          'RELATIVE_PATH_GENERIC_VALUE_AVAILABILITY')
    _need(np.all(direct[known][:, [1, 4]] >= 0)
          and np.all(direct[known][:, [2, 5]] >= direct[known][:, [1, 4]]), 'RELATIVE_PATH_RAW_MAE_DOMAIN')
    values = np.full((n, 2), np.nan, np.float64)
    values[known] = direct[known][:, [0, 2]] - direct[known][:, [3, 5]]
    _need(np.isfinite(values[known]).all(), 'RELATIVE_PATH_FINITE_CONTRAST')
    target_mask = np.repeat(known[:, None], 2, axis=1)
    targets = {'issue_ns': issue.copy(), 'source_rows': rows.copy(), 'contrast_atr': values,
        'contrast_mask': target_mask, 'contrast_available_ns': np.where(target_mask, endpoint[:, h, None], -1)}
    active = np.flatnonzero(known).astype(np.int64)
    cert = {'schema_version': RELATIVE_PATH_SCHEMA + '_target_certificate',
        'task_contract_sha256': task['contract_sha256'], 'target_names': list(RELATIVE_PATH_TARGET_NAMES),
        'target_unit': task['target_unit'], 'fold_id': 'F1', 'population_role': 'FIT',
        'rows': n, 'known_rows': len(active), 'unknown_rows': n - len(active), 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'source_certificate': task['source_certificate'], 'source_arrays': task['source_arrays'],
        'source_schema': task['source_schema'], 'original_target_contract_sha256': task['original_target_contract_sha256'],
        'issue_ns_sha256': task['issue_ns_sha256'], 'source_rows_sha256': task['source_rows_sha256'],
        'common_known_mask_sha256': _relative_path_array_sha(known), 'active_FIT_rows_sha256': _relative_path_array_sha(active),
        'active_FIT_issue_ns_sha256': _relative_path_array_sha(issue[known]),
        'active_FIT_source_rows_sha256': _relative_path_array_sha(rows[known]), 'array_headers': _relative_path_headers(targets),
        'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'input_normalization_refit': False}
    return targets, {**cert, 'contract_sha256': _sha(cert)}


def fit_relative_path_statistics(*, targets, target_certificate, task_contract):
    """One supplied FIT population, own F64 uncentered RMS; no marginal shortcut."""
    task = _sealed(task_contract, 'RELATIVE_PATH_TASK_HASH')
    cert = _sealed(target_certificate, 'RELATIVE_PATH_TARGET_CERTIFICATE_HASH')
    _need(cert['schema_version'] == RELATIVE_PATH_SCHEMA + '_target_certificate'
          and task['schema_version'] == RELATIVE_PATH_SCHEMA + '_task_contract'
          and cert['task_contract_sha256'] == task['contract_sha256']
          and cert['fold_id'] == task['fold_id'] == 'F1' and cert['population_role'] == task['population_role'] == 'FIT'
          and cert['fit_cutoff_ns'] == task['fit_cutoff_ns'] and cert['rows'] == task['rows']
          and cert['target_names'] == task['target_names'] == list(RELATIVE_PATH_TARGET_NAMES)
          and all(cert[key] == task[key] for key in ('target_unit', 'source_certificate', 'source_arrays',
              'source_schema', 'original_target_contract_sha256', 'issue_ns_sha256', 'source_rows_sha256')),
          'RELATIVE_PATH_STATISTICS_BINDING')
    _need(set(targets) == set(RELATIVE_PATH_TARGET_KEYS), 'RELATIVE_PATH_TARGET_KEYS')
    _relative_path_bound_arrays(targets, cert['array_headers'], RELATIVE_PATH_TARGET_KEYS)
    n = task['rows']; issue, rows = targets['issue_ns'], targets['source_rows']
    values, mask, available = (targets[k] for k in ('contrast_atr', 'contrast_mask', 'contrast_available_ns'))
    _need(values.dtype == np.float64 and mask.dtype == np.bool_ and available.dtype == np.int64
          and values.shape == mask.shape == available.shape == (n, 2)
          and issue.dtype == rows.dtype == np.int64 and issue.shape == rows.shape == (n,)
          and np.all(mask == mask[:, :1]) and np.isfinite(values[mask]).all() and np.isnan(values[~mask]).all()
          and np.array_equal(available, np.where(mask, issue[:, None] + _RELATIVE_PATH_H1_NS, -1))
          and np.all(available[mask] < task['fit_cutoff_ns']), 'RELATIVE_PATH_STATISTICS_AXES')
    known = mask[:, 0]; active = np.flatnonzero(known).astype(np.int64)
    _need(len(active) == cert['known_rows'] == task['expected_known_rows']
          and n - len(active) == cert['unknown_rows']
          and _relative_path_array_sha(issue) == task['issue_ns_sha256']
          and _relative_path_array_sha(rows) == task['source_rows_sha256']
          and _relative_path_array_sha(known) == cert['common_known_mask_sha256']
          and _relative_path_array_sha(active) == cert['active_FIT_rows_sha256']
          and _relative_path_array_sha(issue[known]) == cert['active_FIT_issue_ns_sha256']
          and _relative_path_array_sha(rows[known]) == cert['active_FIT_source_rows_sha256'], 'RELATIVE_PATH_STATISTICS_SUPPORT')
    statistics = []
    for j, name in enumerate(RELATIVE_PATH_TARGET_NAMES):
        observed = values[mask[:, j], j]
        with np.errstate(over='ignore', invalid='ignore'):
            mean = float(np.mean(observed, dtype=np.float64))
            rms = float(np.sqrt(np.mean(np.square(observed), dtype=np.float64)))
        _need(math.isfinite(mean) and math.isfinite(rms) and rms > 0, 'RELATIVE_PATH_FINITE_POSITIVE_RMS')
        statistics.append({'name': name, 'FIT_mean': mean, 'FIT_RMS': rms,
            'FIT_known': len(observed), 'FIT_unknown': n - len(observed),
            'negative': int((observed < 0).sum()), 'zero': int((observed == 0).sum()), 'positive': int((observed > 0).sum())})
    value = {'schema_version': RELATIVE_PATH_SCHEMA + '_statistics', 'task_contract_sha256': task['contract_sha256'],
        'target_certificate_sha256': cert['contract_sha256'], 'target_statistics': statistics,
        'fold_id': 'F1', 'population_role': 'FIT', 'fit_cutoff_ns': task['fit_cutoff_ns'], 'rows': n,
        'source_certificate': task['source_certificate'], 'source_arrays': task['source_arrays'],
        'source_schema': task['source_schema'], 'original_target_contract_sha256': task['original_target_contract_sha256'],
        'issue_ns_sha256': task['issue_ns_sha256'], 'source_rows_sha256': task['source_rows_sha256'],
        'target_array_headers': copy.deepcopy(cert['array_headers']),
        'common_known_mask_sha256': cert['common_known_mask_sha256'],
        'active_FIT_rows_sha256': cert['active_FIT_rows_sha256'], 'FIT_population_count': 1,
        'estimator': 'F64 mean(D), RMS=sqrt(F64 mean(D_squared)); no centering',
        'epsilon_used': False, 'clipping_used': False, 'input_normalization_refit': False,
        'SCORE_statistics': False, 'model_constructions': 0, 'NN_forwards': 0, 'optimizer_updates': 0,
        'scientific_fit_admitted': False}
    return {**value, 'contract_sha256': _sha(value)}



# A distinct two-mean research function; no conditional-SIDE aliases or warmstart.
RELATIVE_PATH_MODEL_SCHEMA = 'gx1_native_m5_relative_path_mean_v1'


def _relative_path_model_data(task_contract, target_certificate, fit_statistics):
    task = _sealed(task_contract, 'RELATIVE_MEAN_TASK_HASH')
    cert = _sealed(target_certificate, 'RELATIVE_MEAN_CERTIFICATE_HASH')
    stats = _sealed(fit_statistics, 'RELATIVE_MEAN_STATISTICS_HASH')
    _need(task['schema_version'] == RELATIVE_PATH_SCHEMA + '_task_contract'
          and cert['schema_version'] == RELATIVE_PATH_SCHEMA + '_target_certificate'
          and stats['schema_version'] == RELATIVE_PATH_SCHEMA + '_statistics'
          and cert['task_contract_sha256'] == stats['task_contract_sha256'] == task['contract_sha256']
          and stats['target_certificate_sha256'] == cert['contract_sha256'], 'RELATIVE_MEAN_DATA_SEALS')
    shared = ('fold_id', 'population_role', 'rows', 'fit_cutoff_ns', 'source_certificate', 'source_arrays',
              'source_schema', 'original_target_contract_sha256', 'issue_ns_sha256', 'source_rows_sha256')
    _need(all(task[k] == cert[k] == stats[k] for k in shared)
          and task['fold_id'] == 'F1' and task['population_role'] == 'FIT'
          and task['target_names'] == cert['target_names'] == list(RELATIVE_PATH_TARGET_NAMES)
          and task['target_unit'] == cert['target_unit'] == 'issue_causal_H1_ATR'
          and task['operation'] == 'UP_minus_DOWN' and task['signed_targets'] is True
          and task['contrast_source_columns'] == [[15, 18], [17, 20]]
          and task['unknown'] == 'NaN_false_minus1_preserving_full_issue_axis'
          and task['model_input'] is False, 'RELATIVE_MEAN_DATA_IDENTITY')
    expected_coordinates = []
    for side in range(2):
        for offset, field in enumerate(('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')):
            expected_coordinates.append({'column': 15 + 3 * side + offset,
                'name': field + '.H1.' + ('UP', 'DOWN')[side] + '.ATR', 'field': field + '_atr',
                'index': [2, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
    _need(task['source_coordinates'] == expected_coordinates, 'RELATIVE_MEAN_SOURCE_COORDINATES')
    for k in ('source_certificate', 'source_arrays', 'source_schema'):
        _relative_path_ref(task[k])
    n, known, unknown = cert['rows'], cert['known_rows'], cert['unknown_rows']
    _need(all(type(v) is int for v in (n, known, unknown, task['expected_known_rows'], task['fit_cutoff_ns']))
          and 0 < known <= n and unknown >= 0 and known + unknown == n
          and known == task['expected_known_rows'] and task['lower_ns'] < task['fit_cutoff_ns']
          and type(stats['FIT_population_count']) is int and stats['FIT_population_count'] == 1
          and stats['common_known_mask_sha256'] == cert['common_known_mask_sha256']
          and stats['active_FIT_rows_sha256'] == cert['active_FIT_rows_sha256']
          and stats['target_array_headers'] == cert['array_headers'], 'RELATIVE_MEAN_FIT_POPULATION')
    expected_headers = {'issue_ns': ([n], '<i8'), 'source_rows': ([n], '<i8'),
        'contrast_atr': ([n, 2], '<f8'), 'contrast_mask': ([n, 2], '|b1'),
        'contrast_available_ns': ([n, 2], '<i8')}
    _need(set(cert['array_headers']) == set(expected_headers)
          and all(h['shape'] == expected_headers[k][0] and h['dtype'] == expected_headers[k][1]
                  for k, h in cert['array_headers'].items())
          and cert['array_headers']['issue_ns']['sha256'] == task['issue_ns_sha256']
          and cert['array_headers']['source_rows']['sha256'] == task['source_rows_sha256'], 'RELATIVE_MEAN_TARGET_HEADERS')
    _need(task['statistics'] == 'own_F64_mean_and_sqrt_mean_square_per_signed_contrast_no_centering'
          and stats['estimator'] == 'F64 mean(D), RMS=sqrt(F64 mean(D_squared)); no centering'
          and all(task[k] is False and stats[k] is False for k in
                  ('input_normalization_refit', 'SCORE_statistics', 'epsilon_used', 'clipping_used'))
          and cert['input_normalization_refit'] is False
          and all(v[k] == 0 for v in (cert, stats) for k in ('model_constructions', 'NN_forwards', 'optimizer_updates')),
          'RELATIVE_MEAN_OWN_UNCENTERED_STATISTICS')
    entries = stats['target_statistics']
    _need(type(entries) is list and len(entries) == 2
          and [x['name'] for x in entries] == list(RELATIVE_PATH_TARGET_NAMES), 'RELATIVE_MEAN_STATISTICS_NAMES')
    for x in entries:
        _need(type(x['FIT_known']) is int and type(x['FIT_unknown']) is int
              and x['FIT_known'] == known and x['FIT_unknown'] == unknown
              and all(type(x[k]) is int and x[k] >= 0 for k in ('negative', 'zero', 'positive'))
              and sum(x[k] for k in ('negative', 'zero', 'positive')) == known
              and type(x['FIT_mean']) in (float, int) and math.isfinite(x['FIT_mean'])
              and type(x['FIT_RMS']) in (float, int) and math.isfinite(x['FIT_RMS'])
              and x['FIT_RMS'] > 0 and abs(x['FIT_mean']) <= x['FIT_RMS'], 'RELATIVE_MEAN_FINITE_SUPPORT_SCALE')
    with np.errstate(over='ignore', invalid='ignore'):
        encoded = np.asarray([x['FIT_mean'] for x in entries], dtype=np.float64).astype(np.float32).astype(np.float64).tolist()
    _need(all(math.isfinite(x) for x in encoded), 'RELATIVE_MEAN_FINITE_F32_INITIAL')
    return task, cert, stats, encoded


def relative_path_model_contract(*, input_normalization, input_binding, architecture,
                                 task_contract, target_certificate, fit_statistics):
    """Pure metadata binding to own FIT targets/statistics; no IO or model work."""
    binding = native.require_native_bar_input_binding(input_binding)
    norm = normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile = families.compile_technical_only_entry_execution_profile()
    expected_profile = {'name': profile['name'], 'contract_sha256': profile['contract_sha256']}
    _need(binding['execution_profile'] == norm.get('execution_profile') == expected_profile
          and binding['schema_version'] == 'gx1_native_m5_bar_direction_inputs_v1'
          and binding['input_normalization_sha256'] == norm['contract_sha256']
          and binding['source_axes_sha256'] == norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256'] == norm['feature_provider_contract_sha256'],
          'RELATIVE_MEAN_PURE_XAU_INPUT_IDENTITY')
    task, cert, stats, encoded = _relative_path_model_data(task_contract, target_certificate, fit_statistics)
    population = norm['fit_population']
    _need(population['cutoff_ns'] == task['fit_cutoff_ns'] and population['issue_rows'] == task['rows']
          and population['selected_issue_ns_sha256'] == task['issue_ns_sha256']
          and population['selected_source_rows_sha256'] == task['source_rows_sha256'],
          'RELATIVE_MEAN_EXACT_FULL_FIT_NORMALIZATION_POPULATION')
    keys = {'dropout', 'multi_tf_num_layers', 'multi_tf_scale', 'specialist_num_layers',
            'specialist_fusion_scale', 'cross_family_fusion_scale'}
    _need(type(architecture) is dict and set(architecture) == keys, 'RELATIVE_MEAN_ARCHITECTURE_KEYS')
    for key, value in architecture.items():
        _need((type(value) is int and value > 0) if key.endswith('num_layers') else
              (type(value) in (int, float) and math.isfinite(value)
               and (0 <= value < 1 if key == 'dropout' else value > 0)), 'RELATIVE_MEAN_ARCHITECTURE_VALUE')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    value = {'schema_version': RELATIVE_PATH_MODEL_SCHEMA, 'model_function': 'native_relative_path_mean',
        'input_binding': copy.deepcopy(binding), 'input_normalization_sha256': norm['contract_sha256'],
        'architecture': copy.deepcopy(architecture), 'backbone_geometry': native.native_bar_backbone_geometry(),
        'd_model': CtxModelConfig.__dataclass_fields__['d_model'].default,
        'task_contract_sha256': task['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'], 'target_names': list(RELATIVE_PATH_TARGET_NAMES),
        'target_unit': task['target_unit'], 'signed_means': True,
        'source_certificate': task['source_certificate'], 'source_arrays': task['source_arrays'],
        'source_schema': task['source_schema'], 'original_target_contract_sha256': task['original_target_contract_sha256'],
        'FIT_rows': task['rows'], 'FIT_known_rows': cert['known_rows'], 'FIT_unknown_rows': cert['unknown_rows'],
        'fit_cutoff_ns': task['fit_cutoff_ns'], 'FIT_issue_ns_sha256': task['issue_ns_sha256'],
        'FIT_source_rows_sha256': task['source_rows_sha256'], 'common_known_mask_sha256': cert['common_known_mask_sha256'],
        'active_FIT_rows_sha256': cert['active_FIT_rows_sha256'],
        'fit_mean_atr_float64': [x['FIT_mean'] for x in stats['target_statistics']],
        'initial_mean_atr_float32': encoded, 'fit_rms_atr_float64': [x['FIT_RMS'] for x in stats['target_statistics']],
        'readout': 'fresh_Linear_M5_fused_hidden_to_2_direct_ATR_means',
        'normalization': 'raw_nine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots': list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters': 'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'loss': 'F64_per_target_known_sum_squared_residual_over_own_F64_RMS_then_equal_mean_of_two_means',
        'zero_known': 'differentiable_per_target_zero_sum_but_equal_mean_undefined_if_either_support_zero',
        'initial': 'zero_readout_weight_bias_exact_encoded_own_FIT_means',
        'timeframes': list(TIMEFRAMES), 'original_state_targets_changed': False,
        'GC_external_macro_M1_inputs': False, 'Entry_Exit_trade_authority': False, 'training_admitted': False}
    return {**value, 'contract_sha256': _sha(value)}


class NativeRelativePathMeanModel(NativeConditionalDirectionModel):
    """Own mean function; inherits only SIDE's parameter/strict-restore mechanics."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
                 task_contract, target_certificate, fit_statistics):
        nn.Module.__init__(self)
        self._spec = relative_path_model_contract(input_normalization=input_normalization, input_binding=input_binding,
            architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
            fit_statistics=fit_statistics)
        _need(type(backbone) is native.EntryV10CtxHybridTransformer, 'RELATIVE_MEAN_BACKBONE_TYPE')
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = nn.Linear(self._spec['d_model'], 2, device=device, dtype=torch.float32)
        self.register_buffer('relative_path_model_sha256', torch.tensor(
            list(bytes.fromhex(self._spec['contract_sha256'])), dtype=torch.uint8, device=device))
        self.register_buffer('relative_path_fit_mean_atr', torch.tensor(
            self._spec['initial_mean_atr_float32'], dtype=torch.float32, device=device))
        self.register_buffer('relative_path_fit_rms_atr', torch.tensor(
            self._spec['fit_rms_atr_float64'], dtype=torch.float64, device=device))
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.copy_(self.relative_path_fit_mean_atr)
        self._require_binding()

    def _require_binding(self):
        spec = self._spec; _sealed(spec, 'RELATIVE_MEAN_MODEL_SPEC_HASH')
        body, binding = self.backbone, spec['input_binding']; norm = body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None
              and body.entry_execution_profile == binding['execution_profile'] and body.cfg.d_model == spec['d_model']
              and norm['contract_sha256'] == binding['input_normalization_sha256']
              and norm['source_axes_sha256'] == binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256'] == binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg, k) == v for k, v in spec['architecture'].items())
              and body.cfg.seq_len == spec['backbone_geometry']['local']
              and all(getattr(body.cfg, tf.lower() + '_seq_len') == spec['backbone_geometry'][tf]
                      for tf in TIMEFRAMES), 'RELATIVE_MEAN_BODY_IDENTITY')
        body.require_input_normalization_state(); device = body.entry_q_joint_in.weight.device
        for name, values, dtype in (
                ('relative_path_model_sha256', list(bytes.fromhex(spec['contract_sha256'])), torch.uint8),
                ('relative_path_fit_mean_atr', spec['initial_mean_atr_float32'], torch.float32),
                ('relative_path_fit_rms_atr', spec['fit_rms_atr_float64'], torch.float64)):
            actual = getattr(self, name); expected = torch.tensor(values, dtype=dtype, device=device)
            _need(actual.dtype == dtype and actual.device == device and torch.equal(actual, expected),
                  'RELATIVE_MEAN_IMMUTABLE_BUFFER:' + name)
        head = self.readout
        _need(type(head) is nn.Linear and head.in_features == spec['d_model'] and head.out_features == 2
              and all(p.requires_grad and p.dtype == torch.float32 and p.device == device for p in head.parameters()),
              'RELATIVE_MEAN_READOUT_BINDING')
        for name, parameter in body.named_parameters():
            _need(parameter.requires_grad == (name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS),
                  'RELATIVE_MEAN_TRAINABLE_PARAMETER_MASK')

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v, torch.Tensor) for v in features.values()), 'RELATIVE_MEAN_FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True,
                               research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']
        _need(hidden.dtype == torch.float32
              and hidden.shape == (features['seq_x'].shape[0], len(TIMEFRAMES), self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()), 'RELATIVE_MEAN_HIDDEN_AXIS')
        means = self.readout(hidden[:, 0])
        _need(means.dtype == torch.float32 and means.shape == (features['seq_x'].shape[0], 2)
              and bool(torch.isfinite(means).all()), 'RELATIVE_MEAN_FINITE_OUTPUT')
        return {'relative_path_mean_atr': means,
                'relative_path_prediction_valid': torch.ones_like(means, dtype=torch.bool)}


def build_relative_path_model(*, input_normalization, input_binding, architecture,
                              task_contract, target_certificate, fit_statistics, device):
    """Fresh backbone and own head only; caller authenticates metadata and RNG."""
    relative_path_model_contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
        fit_statistics=fit_statistics)
    backbone = native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeRelativePathMeanModel(backbone, input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_statistics=fit_statistics).to(device)


def masked_relative_path_mse(prediction_atr, target_atr, target_known, fit_rms_atr):
    """Proper signed-mean objective; index unknowns out before F64 arithmetic."""
    _need(isinstance(prediction_atr, torch.Tensor) and prediction_atr.dtype == torch.float32
          and prediction_atr.ndim == 2 and prediction_atr.shape[0] > 0 and prediction_atr.shape[1] == 2
          and isinstance(target_atr, torch.Tensor) and target_atr.dtype in (torch.float32, torch.float64)
          and isinstance(target_known, torch.Tensor) and target_known.dtype == torch.bool
          and target_atr.shape == target_known.shape == prediction_atr.shape
          and target_atr.device == target_known.device == prediction_atr.device, 'RELATIVE_MEAN_LOSS_AXES')
    _need(isinstance(fit_rms_atr, torch.Tensor) and fit_rms_atr.dtype == torch.float64
          and fit_rms_atr.shape == (2,) and fit_rms_atr.device == prediction_atr.device
          and not fit_rms_atr.requires_grad and bool(torch.isfinite(fit_rms_atr).all())
          and bool((fit_rms_atr > 0).all()), 'RELATIVE_MEAN_LOSS_FIXED_RMS')
    sums, raw_sums, counts = [], [], []
    for j in range(2):
        mask = target_known[:, j]; predicted = prediction_atr[:, j][mask]; truth = target_atr[:, j][mask]
        _need(bool(torch.isfinite(predicted).all()) and bool(torch.isfinite(truth).all()),
              'RELATIVE_MEAN_LOSS_KNOWN_FINITE')
        raw_residual = predicted.to(torch.float64) - truth.to(torch.float64)
        raw_sums.append(raw_residual.square().sum())
        sums.append((raw_residual / fit_rms_atr[j]).square().sum()); counts.append(int(mask.sum().item()))
    loss_sums = torch.stack(sums)
    _need(bool(torch.isfinite(loss_sums).all()), 'RELATIVE_MEAN_LOSS_FINITE_SUMS')
    loss = (loss_sums[0] / counts[0] + loss_sums[1] / counts[1]) / 2 if all(counts) else None
    return {'loss_sums': loss_sums, 'raw_squared_sums': torch.stack(raw_sums),
            'known_counts': tuple(counts), 'loss': loss}


H4_PREFERENCE_MODEL_SCHEMA = 'gx1_native_H4_conservative_preference_model_v1'
H4_PREFERENCE_MODEL_FUNCTION = 'native_h4_conservative_preference'
H4_PREFERENCE_CLASSES = ('UP', 'DOWN', 'UNRESOLVED')


def _h4_preference_model_data(task_contract, target_certificate, fit_class_prior):
    """Validate frozen own task/target/prior metadata without fitting or IO."""
    task = _sealed(task_contract, 'H4_PREFERENCE_TASK_HASH')
    cert = _sealed(target_certificate, 'H4_PREFERENCE_CERTIFICATE_HASH')
    prior = _sealed(fit_class_prior, 'H4_PREFERENCE_PRIOR_HASH')
    schema = 'gx1_H4_conservative_bound_preference_v1'
    _need(task['schema_version'] == schema + '_task_contract'
          and cert['schema_version'] == schema + '_target_certificate'
          and prior['schema_version'] == schema + '_FIT_class_prior'
          and cert['task_contract_sha256'] == prior['task_contract_sha256'] == task['contract_sha256']
          and prior['target_certificate_sha256'] == cert['contract_sha256'], 'H4_PREFERENCE_DATA_SEALS')
    shared = ('rows', 'fit_cutoff_ns', 'source_certificate', 'source_arrays', 'source_schema', 'design_ref',
              'original_target_contract_sha256', 'issue_ns_sha256', 'source_rows_sha256', 'class_order')
    _need(all(task[k] == cert[k] == prior[k] for k in shared)
          and task['fold_id'] == cert['fold_id'] == 'F1' and task['population_role'] == cert['population_role'] == 'FIT'
          and task['class_order'] == list(H4_PREFERENCE_CLASSES) and task['supervised_timeframe'] == 'H4'
          and type(task['unknown_class']) is int and task['unknown_class'] == -1
          and task['horizon_ns'] == 240 * 60_000_000_000 and task['source_coordinate_columns'] == list(range(22, 28))
          and task['UP'] == 'known&MFE_UP>MFE_DOWN&pre_MFE_MAE_upper_UP<pre_MFE_MAE_upper_DOWN'
          and task['DOWN'] == 'known&MFE_DOWN>MFE_UP&pre_MFE_MAE_upper_DOWN<pre_MFE_MAE_upper_UP'
          and task['UNRESOLVED'] == 'remaining_known_tradeoff_or_tie_not_FLAT_STILLE_HOLD'
          and task['unknown'] == 'class_minus1_false_mask_minus1_availability_preserving_full_issue_axis'
          and task['known'] == 'all_six_original_H4_path_observed_scale_known_finite_with_exact_endpoint_availability_before_own_FIT_cutoff'
          and task['prior'] == 'own_float64_class_counts_divided_by_full_H4_FIT_known_count_no_smoothing', 'H4_PREFERENCE_DATA_IDENTITY')
    coordinates = []
    for side, label in enumerate(('UP', 'DOWN')):
        for offset, field in enumerate(('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper')):
            coordinates.append({'column': 22 + 3 * side + offset, 'name': field + '.H4.' + label + '.ATR',
                'field': field + '_atr', 'index': [3, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
    _need(task['source_coordinates'] == coordinates and task['source_MFE_signed'] is True
          and task['both_MAE_bounds_preserved_in_source_identity'] is True
          and task['conservative_bound_not_guaranteed_actual_Pareto'] is True, 'H4_PREFERENCE_SOURCE_COORDINATES')
    for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref'):
        _relative_path_ref(task[k])
    task_ref = _relative_path_ref(prior['task_contract'])
    task_bytes = (json.dumps(task, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    _need(task_ref['sha256'] == hashlib.sha256(task_bytes).hexdigest(), 'H4_PREFERENCE_PRIOR_PHYSICAL_TASK')
    n, known, unknown = cert['rows'], cert['known_rows'], cert['unknown_rows']
    _need(all(type(v) is int for v in (n, known, unknown, prior['known_rows'], prior['unknown_rows'],
              task['expected_known_rows'], task['lower_ns'], task['fit_cutoff_ns'], task['horizon_ns']))
          and 0 < known <= n and 0 <= unknown and known + unknown == n
          and prior['known_rows'] == known == task['expected_known_rows'] and prior['unknown_rows'] == unknown
          and 0 < task['lower_ns'] < task['fit_cutoff_ns']
          and task['lower_ns'] % _RELATIVE_PATH_TICK_NS == task['fit_cutoff_ns'] % _RELATIVE_PATH_TICK_NS == 0,
          'H4_PREFERENCE_FIT_POPULATION')
    counts = prior['class_counts']; probabilities = prior['probabilities']
    _need(all(type(x) is list and len(x) == 3 and all(type(v) is int and v > 0 for v in x)
              for x in (counts, cert['class_counts'], task['expected_class_counts']))
          and counts == cert['class_counts'] == task['expected_class_counts'] and sum(counts) == known
          and type(prior['class_counts_float64']) is list and len(prior['class_counts_float64']) == 3
          and all(type(v) is float and v == float(c) for v, c in zip(prior['class_counts_float64'], counts))
          and type(probabilities) is list and len(probabilities) == 3
          and all(type(p) is float and math.isfinite(p) and 0 < p < 1 and p == c / known
                  for p, c in zip(probabilities, counts))
          and prior['probability_dtype'] == 'float64' and prior['all_classes_known'] is True
          and prior['status'] == 'SUPPORTED_FINITE_OWN_FIT_PRIOR', 'H4_PREFERENCE_EXACT_F64_CLASS_PRIOR')
    hashes = ('common_known_mask_sha256', 'active_FIT_rows_sha256', 'active_FIT_issue_ns_sha256', 'active_FIT_source_rows_sha256')
    _need(all(prior[k] == cert[k] for k in hashes), 'H4_PREFERENCE_KNOWN_MASK_BINDING')
    headers = cert['array_headers']; expected = {'issue_ns': '<i8', 'source_rows': '<i8',
        'preference_class': '<i8', 'preference_mask': '|b1', 'preference_available_ns': '<i8'}
    _need(set(headers) == set(expected) and all(h['shape'] == [n] and h['dtype'] == expected[k] for k, h in headers.items())
          and headers['issue_ns']['sha256'] == task['issue_ns_sha256']
          and headers['source_rows']['sha256'] == task['source_rows_sha256']
          and headers['preference_mask']['sha256'] == cert['common_known_mask_sha256'], 'H4_PREFERENCE_TARGET_HEADERS')
    digests = [task[k] for k in ('issue_ns_sha256', 'source_rows_sha256', 'original_target_contract_sha256',
        'source_certificate_semantic_sha256', 'issue_path_contract_sha256')] + [cert[k] for k in hashes] + [h['sha256'] for h in headers.values()]
    _need(all(type(v) is str and len(v) == 64 and all(c in '0123456789abcdef' for c in v) for v in digests), 'H4_PREFERENCE_DATA_DIGESTS')
    _need(all(task[k] is False for k in ('magnitude_MAE_threshold_utility_quota_used', 'epsilon_used', 'clipping_used',
              'input_normalization_refit', 'original_state_targets_changed', 'model_input', 'SCORE_statistics', 'scientific_fit_authorized', 'Entry_Exit_trade_authority'))
          and all(prior[k] is False for k in ('epsilon_used', 'smoothing_used', 'clipping_used', 'class_weights_used',
              'input_normalization_refit', 'scientific_fit_authorized', 'Entry_Exit_trade_authority'))
          and cert['input_normalization_refit'] is False
          and all(type(prior[k]) is int and prior[k] == 1 for k in ('class_prior_fits', 'target_statistics_fits'))
          and all(type(v[k]) is int and v[k] == 0 for v in (cert, prior)
              for k in ('model_constructions', 'NN_forwards', 'optimizer_updates', 'SCORE_rows', 'TEST_rows'))
          and task['TEST_rows'] == 0, 'H4_PREFERENCE_OWN_UNWEIGHTED_FIT_PRIOR')
    with np.errstate(over='ignore', invalid='ignore'):
        encoded = np.asarray([math.log(p) for p in probabilities], dtype=np.float32).astype(np.float64).tolist()
    _need(all(math.isfinite(x) for x in encoded), 'H4_PREFERENCE_FINITE_F32_INITIAL')
    return task, cert, prior, encoded


def h4_preference_model_contract(*, input_normalization, input_binding, architecture,
                                  task_contract, target_certificate, fit_class_prior):
    """Own H4 metadata identity; does not construct a model or fit a prior."""
    binding = native.require_native_bar_input_binding(input_binding)
    norm = normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile = families.compile_technical_only_entry_execution_profile()
    expected_profile = {'name': profile['name'], 'contract_sha256': profile['contract_sha256']}
    _need(binding['execution_profile'] == norm.get('execution_profile') == expected_profile
          and binding['schema_version'] == 'gx1_native_m5_bar_direction_inputs_v1'
          and binding['input_normalization_sha256'] == norm['contract_sha256']
          and binding['source_axes_sha256'] == norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256'] == norm['feature_provider_contract_sha256'], 'H4_PREFERENCE_PURE_XAU_INPUT_IDENTITY')
    task, cert, prior, encoded = _h4_preference_model_data(task_contract, target_certificate, fit_class_prior)
    population = norm['fit_population']
    _need(population['cutoff_ns'] == task['fit_cutoff_ns'] and population['issue_rows'] == task['rows']
          and population['selected_issue_ns_sha256'] == task['issue_ns_sha256']
          and population['selected_source_rows_sha256'] == task['source_rows_sha256'], 'H4_PREFERENCE_FULL_FIT_NORMALIZATION_POPULATION')
    keys = {'dropout', 'multi_tf_num_layers', 'multi_tf_scale', 'specialist_num_layers', 'specialist_fusion_scale', 'cross_family_fusion_scale'}
    _need(type(architecture) is dict and set(architecture) == keys, 'H4_PREFERENCE_ARCHITECTURE_KEYS')
    for k, v in architecture.items():
        _need((type(v) is int and v > 0) if k.endswith('num_layers') else
              (type(v) in (int, float) and math.isfinite(v) and (0 <= v < 1 if k == 'dropout' else v > 0)), 'H4_PREFERENCE_ARCHITECTURE_VALUE')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    value = {'schema_version': H4_PREFERENCE_MODEL_SCHEMA, 'model_function': H4_PREFERENCE_MODEL_FUNCTION,
        'input_binding': copy.deepcopy(binding), 'input_normalization_sha256': norm['contract_sha256'],
        'architecture': copy.deepcopy(architecture), 'backbone_geometry': native.native_bar_backbone_geometry(),
        'd_model': CtxModelConfig.__dataclass_fields__['d_model'].default, 'timeframes': list(TIMEFRAMES),
        'task_contract_sha256': task['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'fit_class_prior_sha256': prior['contract_sha256'], 'class_order': list(H4_PREFERENCE_CLASSES),
        'supervised_timeframe': 'H4', 'FIT_rows': task['rows'], 'FIT_known_rows': cert['known_rows'], 'FIT_unknown_rows': cert['unknown_rows'],
        'FIT_class_counts': list(prior['class_counts']), 'fit_class_probabilities_float64': list(prior['probabilities']),
        'initial_logits_float32': encoded, 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'FIT_issue_ns_sha256': task['issue_ns_sha256'], 'FIT_source_rows_sha256': task['source_rows_sha256'],
        **{k: copy.deepcopy(task[k]) for k in ('source_certificate', 'source_arrays', 'source_schema', 'design_ref', 'original_target_contract_sha256')},
        **{k: cert[k] for k in ('common_known_mask_sha256', 'active_FIT_rows_sha256', 'active_FIT_issue_ns_sha256', 'active_FIT_source_rows_sha256')},
        'readout': 'fresh_Linear_M5_fused_hidden_to_3_H4_preference_logits', 'prediction_valid_shape': 'B_by_1_atomic_class_vector',
        'normalization': 'raw_nine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots': list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters': 'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'loss': 'unweighted_F64_cross_entropy_sum_on_known_rows_divided_by_known_count',
        'zero_known': 'differentiable_zero_sum_undefined_mean_no_optimizer_update',
        'initial': 'zero_readout_weight_bias_F32_encoded_log_of_own_F64_FIT_class_prior',
        'UNRESOLVED_is_known_supervision': True, 'UNKNOWN_class': -1, 'original_state_targets_changed': False,
        'GC_external_macro_M1_inputs': False, 'Entry_Exit_trade_authority': False, 'training_admitted': False}
    return {**value, 'contract_sha256': _sha(value)}


class NativeH4ConservativePreferenceModel(NativeConditionalDirectionModel):
    """Own three-class function; inherits only parameter/strict-restore mechanics."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
                 task_contract, target_certificate, fit_class_prior):
        nn.Module.__init__(self)
        self._spec = h4_preference_model_contract(input_normalization=input_normalization, input_binding=input_binding,
            architecture=architecture, task_contract=task_contract, target_certificate=target_certificate, fit_class_prior=fit_class_prior)
        _need(type(backbone) is native.EntryV10CtxHybridTransformer, 'H4_PREFERENCE_BACKBONE_TYPE')
        self.backbone = backbone
        for name, p in backbone.named_parameters(): p.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = nn.Linear(self._spec['d_model'], 3, device=device, dtype=torch.float32)
        self.register_buffer('h4_preference_model_sha256', torch.tensor(
            list(bytes.fromhex(self._spec['contract_sha256'])), dtype=torch.uint8, device=device))
        self.register_buffer('h4_preference_fit_probabilities', torch.tensor(
            self._spec['fit_class_probabilities_float64'], dtype=torch.float64, device=device))
        self.register_buffer('h4_preference_initial_logits', torch.tensor(
            self._spec['initial_logits_float32'], dtype=torch.float32, device=device))
        with torch.no_grad():
            self.readout.weight.zero_(); self.readout.bias.copy_(self.h4_preference_initial_logits)
        self._require_binding()

    def _require_binding(self):
        spec = self._spec; _sealed(spec, 'H4_PREFERENCE_MODEL_SPEC_HASH')
        body, binding = self.backbone, spec['input_binding']; norm = body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None and body.entry_execution_profile == binding['execution_profile']
              and body.cfg.d_model == spec['d_model'] and norm['contract_sha256'] == binding['input_normalization_sha256']
              and norm['source_axes_sha256'] == binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256'] == binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg, k) == v for k, v in spec['architecture'].items())
              and body.cfg.seq_len == spec['backbone_geometry']['local']
              and all(getattr(body.cfg, tf.lower() + '_seq_len') == spec['backbone_geometry'][tf] for tf in TIMEFRAMES), 'H4_PREFERENCE_BODY_IDENTITY')
        body.require_input_normalization_state(); device = body.entry_q_joint_in.weight.device
        for name, values, dtype in (
                ('h4_preference_model_sha256', list(bytes.fromhex(spec['contract_sha256'])), torch.uint8),
                ('h4_preference_fit_probabilities', spec['fit_class_probabilities_float64'], torch.float64),
                ('h4_preference_initial_logits', spec['initial_logits_float32'], torch.float32)):
            actual = getattr(self, name); expected = torch.tensor(values, dtype=dtype, device=device)
            _need(actual.dtype == dtype and actual.device == device and torch.equal(actual, expected), 'H4_PREFERENCE_IMMUTABLE_BUFFER:' + name)
        _need(type(self.readout) is nn.Linear and self.readout.in_features == spec['d_model'] and self.readout.out_features == 3
              and all(p.requires_grad and p.dtype == torch.float32 and p.device == device for p in self.readout.parameters()), 'H4_PREFERENCE_READOUT_BINDING')
        for name, p in body.named_parameters():
            _need(p.requires_grad == (name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS), 'H4_PREFERENCE_TRAINABLE_PARAMETER_MASK')

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v, torch.Tensor) for v in features.values()), 'H4_PREFERENCE_FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True, research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']; n = features['seq_x'].shape[0]
        _need(hidden.dtype == torch.float32 and hidden.shape == (n, len(TIMEFRAMES), self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()), 'H4_PREFERENCE_HIDDEN_AXIS')
        logits = self.readout(hidden[:, 0])
        _need(logits.dtype == torch.float32 and logits.shape == (n, 3) and bool(torch.isfinite(logits).all()), 'H4_PREFERENCE_FINITE_OUTPUT')
        return {'h4_preference_logits': logits,
                'h4_preference_prediction_valid': torch.ones((n, 1), dtype=torch.bool, device=logits.device)}


def build_h4_preference_model(*, input_normalization, input_binding, architecture,
                              task_contract, target_certificate, fit_class_prior, device):
    """Fresh full native backbone and own head; caller authenticates refs/seeds RNG."""
    h4_preference_model_contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate, fit_class_prior=fit_class_prior)
    backbone = native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeH4ConservativePreferenceModel(backbone, input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate, fit_class_prior=fit_class_prior).to(device)


def masked_h4_preference_cross_entropy(logits, preference_class, preference_mask):
    """Known UNRESOLVED is supervised; UNKNOWN is sliced out before arithmetic."""
    _need(isinstance(logits, torch.Tensor) and logits.dtype == torch.float32 and logits.ndim == 2
          and logits.shape[0] > 0 and logits.shape[1] == 3
          and isinstance(preference_class, torch.Tensor) and preference_class.dtype == torch.int64
          and isinstance(preference_mask, torch.Tensor) and preference_mask.dtype == torch.bool
          and preference_class.shape == preference_mask.shape == (logits.shape[0],)
          and preference_class.device == preference_mask.device == logits.device, 'H4_PREFERENCE_LOSS_AXES')
    selected = logits[preference_mask].to(torch.float64); labels = preference_class[preference_mask]
    _need(bool(torch.isfinite(selected).all()) and bool(((labels >= 0) & (labels < 3)).all())
          and bool((preference_class[~preference_mask] == -1).all()), 'H4_PREFERENCE_LOSS_KNOWN_UNKNOWN_DOMAIN')
    loss_sum = F.cross_entropy(selected, labels, reduction='sum'); known = int(preference_mask.sum().item())
    _need(bool(torch.isfinite(loss_sum)), 'H4_PREFERENCE_FINITE_LOSS_SUM')
    return {'loss_sum': loss_sum, 'known_count': known, 'loss': loss_sum / known if known else None}


H4_FACTORED_PREFERENCE_MODEL_SCHEMA = 'gx1_native_H4_factored_preference_model_v1'
H4_FACTORED_PREFERENCE_MODEL_FUNCTION = 'native_h4_factored_preference'
H4_PREFERENCE_COMPONENTS = ('PREFERENCE_EVENT', 'UP_GIVEN_PREFERENCE_EVENT')
H4_FACTORIZATION_DESIGN_REF = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FACTORED_PREFERENCE_CANDIDATE_DESIGN_001.json',
    'sha256': 'ca600c32cfae56d93b5ea5f69c7aa2d3197f41d08692176392ad396a94b996ac',
}


def h4_factored_preference_model_contract(*, input_normalization, input_binding, architecture,
        task_contract, target_certificate, fit_class_prior, factorization_design_ref):
    """Same frozen H4 data/body identity, with one adopted proper factorization."""
    design = _relative_path_ref(factorization_design_ref)
    _need(design == H4_FACTORIZATION_DESIGN_REF, 'H4_FACTORED_EXACT_DESIGN_IDENTITY')
    parent = h4_preference_model_contract(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_class_prior=fit_class_prior)
    up, down, unresolved = parent['FIT_class_counts']
    with np.errstate(over='ignore', invalid='ignore'):
        encoded = np.asarray([math.log((up + down) / unresolved), math.log(up / down)],
                             dtype=np.float32).astype(np.float64).tolist()
    _need(all(math.isfinite(v) for v in encoded), 'H4_FACTORED_FINITE_F32_INITIAL')
    value = {k: copy.deepcopy(v) for k, v in parent.items()
             if k not in ('contract_sha256', 'initial_logits_float32')}
    value.update(schema_version=H4_FACTORED_PREFERENCE_MODEL_SCHEMA,
        model_function=H4_FACTORED_PREFERENCE_MODEL_FUNCTION,
        parent_model_contract_sha256=parent['contract_sha256'],
        factorization_design_ref=design, component_order=list(H4_PREFERENCE_COMPONENTS),
        initial_component_logits_float32=encoded,
        readout='fresh_Linear_M5_fused_hidden_to_2_H4_preference_event_and_conditional_UP_logits',
        primitive_prediction_key='h4_preference_component_logits', primitive_prediction_dtype='float32',
        posterior={'UP': 'sigmoid(e)*sigmoid(s)', 'DOWN': 'sigmoid(e)*sigmoid(-s)',
                   'UNRESOLVED': 'sigmoid(-e)'},
        loss='F64_sum_known_BCE_event_plus_event_BCE_UP_given_event_divided_by_same_known_row_count',
        initial='zero_readout_weight_F32_bias_log_event_over_UNRESOLVED_and_log_UP_over_DOWN_from_own_prior',
        controlled_initialization='unchanged_fresh_parent_factory_then_CPU_head_install_inside_CPU_rng_fork',
        known_UNRESOLVED_direct_side_gradient='exact_zero_shared_body_still_receives_event_gradient',
        UNKNOWN_direct_component_gradients='both_exact_zero')
    return {**value, 'contract_sha256': _sha(value)}


class NativeH4FactoredPreferenceModel(NativeH4ConservativePreferenceModel):
    """One unchanged fresh parent construction, followed by a controlled head swap."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
                 task_contract, target_certificate, fit_class_prior, factorization_design_ref,
                 device, parent_factory_observer=None):
        spec = h4_factored_preference_model_contract(input_normalization=input_normalization,
            input_binding=input_binding, architecture=architecture, task_contract=task_contract,
            target_certificate=target_certificate, fit_class_prior=fit_class_prior,
            factorization_design_ref=factorization_design_ref)
        _need(parent_factory_observer is None or callable(parent_factory_observer),
              'H4_FACTORED_PARENT_FACTORY_OBSERVER')
        self._parent_factory_stage = True
        super().__init__(backbone, input_normalization=input_normalization, input_binding=input_binding,
            architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
            fit_class_prior=fit_class_prior)
        self.to(device).train(True)
        # This is the original factory state, including its three-logit readout,
        # RNG consumption, modes and buffers. The observer must only inspect it.
        if parent_factory_observer is not None:
            parent_factory_observer(self)
        mode = self.readout.training
        # The old readout already consumed exactly its original device RNG draws.
        # Only CPU RNG is used below, and fork_rng restores it without touching CUDA.
        with torch.random.fork_rng(devices=[]):
            readout = nn.Linear(spec['d_model'], 2, device='cpu', dtype=torch.float32)
            initial = torch.tensor(spec['initial_component_logits_float32'], dtype=torch.float32)
            with torch.no_grad():
                readout.weight.zero_(); readout.bias.copy_(initial)
        self.readout = readout.to(device).train(mode)
        self._spec = spec
        with torch.no_grad():
            self.h4_preference_model_sha256.copy_(torch.tensor(
                list(bytes.fromhex(spec['contract_sha256'])), dtype=torch.uint8,
                device=self.h4_preference_model_sha256.device))
        del self.h4_preference_initial_logits
        self.register_buffer('h4_preference_initial_component_logits', initial.to(device))
        self._parent_factory_stage = False
        self._require_binding()

    def _require_binding(self):
        if self._parent_factory_stage:
            return super()._require_binding()
        spec = self._spec; _sealed(spec, 'H4_FACTORED_MODEL_SPEC_HASH')
        body, binding = self.backbone, spec['input_binding']; norm = body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None and body.entry_execution_profile == binding['execution_profile']
              and body.cfg.d_model == spec['d_model'] and norm['contract_sha256'] == binding['input_normalization_sha256']
              and norm['source_axes_sha256'] == binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256'] == binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg, k) == v for k, v in spec['architecture'].items())
              and body.cfg.seq_len == spec['backbone_geometry']['local']
              and all(getattr(body.cfg, tf.lower() + '_seq_len') == spec['backbone_geometry'][tf] for tf in TIMEFRAMES),
              'H4_FACTORED_BODY_IDENTITY')
        body.require_input_normalization_state(); device = body.entry_q_joint_in.weight.device
        for name, values, dtype in (
                ('h4_preference_model_sha256', list(bytes.fromhex(spec['contract_sha256'])), torch.uint8),
                ('h4_preference_fit_probabilities', spec['fit_class_probabilities_float64'], torch.float64),
                ('h4_preference_initial_component_logits', spec['initial_component_logits_float32'], torch.float32)):
            actual = getattr(self, name); expected = torch.tensor(values, dtype=dtype, device=device)
            _need(actual.dtype == dtype and actual.device == device and torch.equal(actual, expected),
                  'H4_FACTORED_IMMUTABLE_BUFFER:' + name)
        _need(type(self.readout) is nn.Linear and self.readout.in_features == spec['d_model']
              and self.readout.out_features == 2
              and all(p.requires_grad and p.dtype == torch.float32 and p.device == device for p in self.readout.parameters()),
              'H4_FACTORED_READOUT_BINDING')
        for name, p in body.named_parameters():
            _need(p.requires_grad == (name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS),
                  'H4_FACTORED_TRAINABLE_PARAMETER_MASK')

    def forward(self, **features):
        return self.forward_h4_factored_preference(**features)

    def forward_h4_factored_preference(self, **features):
        self._require_binding()
        _need(set(features) == native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v, torch.Tensor) for v in features.values()), 'H4_FACTORED_FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True, research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']; n = features['seq_x'].shape[0]
        _need(hidden.dtype == torch.float32 and hidden.shape == (n, len(TIMEFRAMES), self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()), 'H4_FACTORED_HIDDEN_AXIS')
        logits = self.readout(hidden[:, 0])
        _need(logits.dtype == torch.float32 and logits.shape == (n, 2) and bool(torch.isfinite(logits).all()),
              'H4_FACTORED_FINITE_OUTPUT')
        return {'h4_preference_component_logits': logits,
                'h4_preference_prediction_valid': torch.ones((n, 1), dtype=torch.bool, device=logits.device)}


def build_h4_factored_preference_model(*, input_normalization, input_binding, architecture,
        task_contract, target_certificate, fit_class_prior, factorization_design_ref, device,
        parent_factory_observer=None):
    """Same fresh parent/body RNG schedule; no checkpoint or RNG state is loaded."""
    h4_factored_preference_model_contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
        fit_class_prior=fit_class_prior, factorization_design_ref=factorization_design_ref)
    _need(parent_factory_observer is None or callable(parent_factory_observer), 'H4_FACTORED_PARENT_FACTORY_OBSERVER')
    backbone = native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeH4FactoredPreferenceModel(backbone, input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_class_prior=fit_class_prior,
        factorization_design_ref=factorization_design_ref, device=device,
        parent_factory_observer=parent_factory_observer)


def masked_h4_factored_preference_loss(component_logits, preference_class, preference_mask):
    """Proper joint NLL; slice UNKNOWN and non-event side logits before F64 arithmetic."""
    _need(isinstance(component_logits, torch.Tensor) and component_logits.dtype == torch.float32
          and component_logits.ndim == 2 and component_logits.shape[0] > 0 and component_logits.shape[1] == 2
          and isinstance(preference_class, torch.Tensor) and preference_class.dtype == torch.int64
          and isinstance(preference_mask, torch.Tensor) and preference_mask.dtype == torch.bool
          and preference_class.shape == preference_mask.shape == (component_logits.shape[0],)
          and preference_class.device == preference_mask.device == component_logits.device, 'H4_FACTORED_LOSS_AXES')
    selected = component_logits[preference_mask].to(torch.float64); labels = preference_class[preference_mask]
    _need(bool(torch.isfinite(selected).all()) and bool(((labels >= 0) & (labels < 3)).all())
          and bool((preference_class[~preference_mask] == -1).all()), 'H4_FACTORED_LOSS_KNOWN_UNKNOWN_DOMAIN')
    event = labels < 2
    event_sum = F.binary_cross_entropy_with_logits(selected[:, 0], event.to(torch.float64), reduction='sum')
    # Index rather than multiply: known UNRESOLVED has exactly zero direct side gradient.
    side_sum = F.binary_cross_entropy_with_logits(selected[event, 1], (labels[event] == 0).to(torch.float64), reduction='sum')
    loss_sum = event_sum + side_sum; known = int(preference_mask.sum().item())
    _need(bool(torch.isfinite(loss_sum)), 'H4_FACTORED_FINITE_LOSS_SUM')
    return {'loss_sum': loss_sum, 'known_count': known, 'loss': loss_sum / known if known else None,
            'event_loss_sum': event_sum, 'side_loss_sum': side_sum, 'side_known_count': int(event.sum().item())}
