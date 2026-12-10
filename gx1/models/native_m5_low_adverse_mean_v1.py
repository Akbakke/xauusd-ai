"""Full-history native M5 mean research; caller owns data, IO and admission.

Seven latent coordinates decode to signed terminal/MFE means and ordered,
nonnegative MAE means. These point forecasts are not probabilities, path samples,
or coverage guarantees. The existing native backbone is unchanged. The opt-in
no-direct-lower control keeps the decoder but does not independently fit the
lower coordinates as conditional means.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
from gx1.models import native_m5_conditional_direction_v1 as reference

SCHEMA = 'gx1_native_m5_low_adverse_mean_v1'
MODEL_FUNCTION = 'native_m5_low_adverse_mean'
TIMEFRAMES = reference.TIMEFRAMES
REPRESENTATION_PARAMETER_ROOTS = reference.REPRESENTATION_PARAMETER_ROOTS
WIDTH = 7
LOSS_VARIANT_NO_DIRECT_LOWER = 'gx1_native_m5_low_adverse_no_direct_lower_loss_v1'


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_M5_LOW_ADVERSE_MEAN_' + reason)


def _vector(value, reason, *, encoded_f32=False):
    _need(type(value) is list and len(value) == WIDTH
          and all(type(v) is float and math.isfinite(v) for v in value), reason)
    if encoded_f32:
        with np.errstate(over='ignore', invalid='ignore'):
            cast = np.asarray(value, np.float32).astype(np.float64)
        _need(np.isfinite(cast).all() and cast.tolist() == value, reason + '_EXACT_F32')
    return copy.deepcopy(value)


def decode_latents(latents):
    """Separate F32 squares/additions; no post-hoc projection or guessed epsilon."""
    _need(isinstance(latents, torch.Tensor) and latents.dtype == torch.float32
          and latents.ndim == 2 and latents.shape[0] > 0 and latents.shape[1] == WIDTH
          and bool(torch.isfinite(latents).all()), 'LATENT_AXES_FINITE')
    up_lower = latents[:, 2].square()
    up_upper = up_lower + latents[:, 3].square()
    down_lower = latents[:, 5].square()
    down_upper = down_lower + latents[:, 6].square()
    value = torch.stack((latents[:, 0], latents[:, 1], up_lower, up_upper,
                         latents[:, 4], down_lower, down_upper), dim=1)
    _need(bool(torch.isfinite(value).all()), 'DECODE_FINITE')
    return value


def contract(*, input_normalization, input_binding, architecture, task_contract,
             target_certificate, fit_statistics, loss_variant=None):
    """Metadata gate only; no backbone, optimizer or forward is constructed."""
    _need(loss_variant is None or (type(loss_variant) is str
          and loss_variant == LOSS_VARIANT_NO_DIRECT_LOWER), 'LOSS_VARIANT')
    binding = reference.native.require_native_bar_input_binding(input_binding)
    norm = reference.normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile = reference.families.compile_technical_only_entry_execution_profile()
    expected = {'name': profile['name'], 'contract_sha256': profile['contract_sha256']}
    _need(binding['schema_version'] == 'gx1_native_m5_bar_direction_inputs_v1'
          and binding['execution_profile'] == norm['execution_profile'] == expected
          and binding['input_normalization_sha256'] == norm['contract_sha256']
          and binding['source_axes_sha256'] == norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256'] == norm['feature_provider_contract_sha256'],
          'PURE_XAU_INPUT_IDENTITY')
    task, cert, stats = targets.require_model_data(task_contract, target_certificate, fit_statistics)
    population = norm['fit_population']
    _need(population['cutoff_ns'] == task['fit_cutoff_ns']
          and population['issue_rows'] == task['rows']
          and population['selected_issue_ns_sha256'] == task['issue_ns_sha256']
          and population['selected_source_rows_sha256'] == task['source_rows_sha256'],
          'EXACT_FULL_FIT_NORMALIZATION_POPULATION')
    keys = {'dropout', 'multi_tf_num_layers', 'multi_tf_scale', 'specialist_num_layers',
            'specialist_fusion_scale', 'cross_family_fusion_scale'}
    _need(type(architecture) is dict and set(architecture) == keys, 'ARCHITECTURE_KEYS')
    for key, value in architecture.items():
        _need((type(value) is int and value > 0) if key.endswith('num_layers') else
              (type(value) in (int, float) and math.isfinite(value)
               and (0 <= value < 1 if key == 'dropout' else value > 0)), 'ARCHITECTURE_VALUE')
    means = _vector(stats['fit_mean_atr_float64'], 'FIT_MEANS')
    rms = _vector(stats['fit_rms_atr_float64'], 'FIT_RMS')
    latent = _vector(stats['factory_latent_bias_float32'], 'FACTORY_LATENTS', encoded_f32=True)
    decoded = _vector(stats['factory_decoded_mean_atr_float32'], 'FACTORY_DECODED', encoded_f32=True)
    _need(tuple(task['target_names']) == tuple(cert['target_names']) == tuple(stats['target_names'])
          == tuple(targets.TARGET_NAMES) and len(targets.TARGET_NAMES) == WIDTH
          and all(v > 0 for v in rms)
          and all(means[lo] > 0 and means[hi] - means[lo] > 0
                  and decoded[lo] > 0 and decoded[hi] - decoded[lo] > 0
                  for lo, hi in ((2, 3), (5, 6))), 'SEVEN_ORDERED_MEAN_PRECONDITIONS')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    value = {'schema_version': SCHEMA, 'model_function': MODEL_FUNCTION,
        'input_binding': copy.deepcopy(binding), 'input_normalization_sha256': norm['contract_sha256'],
        'architecture': copy.deepcopy(architecture), 'backbone_geometry': reference.native.native_bar_backbone_geometry(),
        'd_model': CtxModelConfig.__dataclass_fields__['d_model'].default,
        'task_contract_sha256': task['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'], 'target_names': list(targets.TARGET_NAMES),
        'FIT_rows': task['rows'], 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'FIT_issue_ns_sha256': task['issue_ns_sha256'], 'FIT_source_rows_sha256': task['source_rows_sha256'],
        'known_counts': copy.deepcopy(stats['known_counts']), 'unknown_counts': copy.deepcopy(stats['unknown_counts']),
        'fit_mean_atr_float64': means, 'fit_rms_atr_float64': rms,
        'factory_latent_bias_float32': latent, 'factory_decoded_mean_atr_float32': decoded,
        'readout': 'fresh_Linear_M5_timeframe_hidden_to_7_latents',
        'representation': 'unchanged_existing_entry_q_timeframe_hidden[:,0]',
        'decode': 'terminal=z0;MFE_UP=z1;lower_UP=z2^2;upper_UP=z2^2+z3^2;MFE_DOWN=z4;lower_DOWN=z5^2;upper_DOWN=z5^2+z6^2',
        'decode_dtype': 'float32_separate_square_and_add_no_clamp',
        'loss': 'F64_equal_mean_of_seven_coordinate_known_MSE_over_frozen_own_FIT_RMS_squared',
        'zero_known': 'coordinate_differentiable_zero_sum_but_total_loss_None_if_any_coordinate_support_zero',
        'target_dtype': 'float64_original_or_exact_F32_promotion_no_target_downcast',
        'initial': 'zero_readout_weights_own_F32_latent_bias_and_actual_device_decode_bitexact_to_stats',
        'F64_constant_mean_reference': 'separate_from_actual_F32_factory_decode',
        'normalization': 'raw_nine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots': list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters': 'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'timeframes': list(TIMEFRAMES), 'original_state_targets_changed': False,
        'means_are_probabilities': False, 'MAE_means_are_prediction_intervals': False,
        'latent_regularization_equals_free_mean_regularization': False,
        'GC_external_macro_M1_inputs': False, 'Entry_Exit_trade_authority': False, 'training_admitted': False}
    if loss_variant is not None:
        from gx1.audit.native_m5_low_adverse_no_direct_lower_loss_v1 import objective_contract
        objective = objective_contract()
        _need(objective['objective_identity'] == loss_variant, 'LOSS_OBJECTIVE_IDENTITY')
        value.update(loss_variant=loss_variant, training_objective=objective,
            loss='F64_sum_of_ACTIVE5_coordinate_known_MSE_over_frozen_own_FIT_RMS_squared_divided_by_original_7',
            lower_output_role=objective['lower_output_role'])
    return {**value, 'contract_sha256': reference._sha(value)}


class NativeM5LowAdverseMeanModel(reference.NativeConditionalDirectionModel):
    """Inherit only the existing trainable-membership and strict-restore methods."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
                 task_contract, target_certificate, fit_statistics, loss_variant=None):
        nn.Module.__init__(self)
        self._spec = contract(input_normalization=input_normalization, input_binding=input_binding,
            architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
            fit_statistics=fit_statistics, loss_variant=loss_variant)
        _need(type(backbone) is reference.native.EntryV10CtxHybridTransformer, 'BACKBONE_TYPE')
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = nn.Linear(self._spec['d_model'], WIDTH, device=device, dtype=torch.float32)
        for name, values, dtype in self._immutable_buffers():
            self.register_buffer(name, torch.tensor(values, dtype=dtype, device=device))
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.copy_(self.m5_low_adverse_initial_latent_bias)
        self._require_binding()

    def _immutable_buffers(self):
        spec = self._spec
        return (
            ('m5_low_adverse_model_sha256', list(bytes.fromhex(spec['contract_sha256'])), torch.uint8),
            ('m5_low_adverse_fit_mean_atr', spec['fit_mean_atr_float64'], torch.float64),
            ('m5_low_adverse_fit_rms_atr', spec['fit_rms_atr_float64'], torch.float64),
            ('m5_low_adverse_initial_latent_bias', spec['factory_latent_bias_float32'], torch.float32),
            ('m5_low_adverse_initial_mean_atr', spec['factory_decoded_mean_atr_float32'], torch.float32))

    def _require_binding(self):
        spec = self._spec
        _need(spec.get('contract_sha256') == reference._sha({k: v for k, v in spec.items() if k != 'contract_sha256'}), 'MODEL_SPEC_HASH')
        body, binding = self.backbone, spec['input_binding']; norm = body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None
              and body.entry_execution_profile == binding['execution_profile']
              and body.cfg.d_model == spec['d_model']
              and norm['contract_sha256'] == binding['input_normalization_sha256']
              and norm['source_axes_sha256'] == binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256'] == binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg, key) == value for key, value in spec['architecture'].items())
              and body.cfg.seq_len == spec['backbone_geometry']['local']
              and all(getattr(body.cfg, tf.lower() + '_seq_len') == spec['backbone_geometry'][tf] for tf in TIMEFRAMES),
              'BODY_IDENTITY')
        body.require_input_normalization_state(); device = body.entry_q_joint_in.weight.device
        for name, values, dtype in self._immutable_buffers():
            actual = getattr(self, name); expected = torch.tensor(values, dtype=dtype, device=device)
            _need(actual.dtype == dtype and actual.device == device and torch.equal(actual, expected), 'IMMUTABLE_BUFFER:' + name)
        initial = decode_latents(self.m5_low_adverse_initial_latent_bias[None])[0]
        _need(torch.equal(initial, self.m5_low_adverse_initial_mean_atr)
              and all(bool(initial[lo] > 0) and bool(initial[hi] - initial[lo] > 0)
                      for lo, hi in ((2, 3), (5, 6))), 'ACTUAL_DEVICE_F32_INITIAL_DECODE')
        _need(type(self.readout) is nn.Linear and self.readout.in_features == spec['d_model']
              and self.readout.out_features == WIDTH
              and all(p.requires_grad and p.dtype == torch.float32 and p.device == device
                      and bool(torch.isfinite(p).all()) for p in self.readout.parameters()), 'READOUT_BINDING')
        for name, parameter in body.named_parameters():
            _need(parameter.requires_grad == (name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS), 'TRAINABLE_PARAMETER_MASK')

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == reference.native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v, torch.Tensor) for v in features.values()), 'FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True,
                               research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']
        _need(hidden.dtype == torch.float32
              and hidden.shape == (features['seq_x'].shape[0], len(TIMEFRAMES), self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()), 'HIDDEN_AXIS')
        means = decode_latents(self.readout(hidden[:, 0]))
        return {'m5_low_adverse_mean_atr': means,
                'm5_low_adverse_prediction_valid': torch.ones_like(means, dtype=torch.bool)}


def build_model(*, input_normalization, input_binding, architecture, task_contract,
                target_certificate, fit_statistics, device, loss_variant=None):
    """Fresh existing backbone only; no checkpoint, source IO or optimizer."""
    contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
        fit_statistics=fit_statistics, loss_variant=loss_variant)
    backbone = reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeM5LowAdverseMeanModel(backbone, input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_statistics=fit_statistics, loss_variant=loss_variant).to(device)


def masked_mse(prediction_atr, target_atr, target_known, fit_rms_atr):
    """Index UNKNOWN out before F64 arithmetic; one proper mean per coordinate."""
    _need(isinstance(prediction_atr, torch.Tensor) and prediction_atr.dtype == torch.float32
          and prediction_atr.ndim == 2 and prediction_atr.shape[0] > 0 and prediction_atr.shape[1] == WIDTH
          and isinstance(target_atr, torch.Tensor) and target_atr.dtype == torch.float64
          and isinstance(target_known, torch.Tensor) and target_known.dtype == torch.bool
          and target_atr.shape == target_known.shape == prediction_atr.shape
          and target_atr.device == target_known.device == prediction_atr.device, 'LOSS_AXES')
    _need(torch.equal(target_known[:, 1:], target_known[:, 1:2].expand(-1, WIDTH-1)), 'LOSS_PATH_MASK_EQUALITY')
    _need(isinstance(fit_rms_atr, torch.Tensor) and fit_rms_atr.dtype == torch.float64
          and fit_rms_atr.shape == (WIDTH,) and fit_rms_atr.device == prediction_atr.device
          and not fit_rms_atr.requires_grad and bool(torch.isfinite(fit_rms_atr).all())
          and bool((fit_rms_atr > 0).all()), 'LOSS_FIXED_RMS')
    path = target_known[:, 1]
    for value, name in ((target_atr, 'TARGET'), (prediction_atr, 'PREDICTION')):
        selected = value[path]
        _need(all(bool((selected[:, lo] >= 0).all()) and bool((selected[:, hi] >= selected[:, lo]).all())
                  for lo, hi in ((2, 3), (5, 6))), 'LOSS_' + name + '_MAE_DOMAIN')
    sums, raw, counts = [], [], []
    for column in range(WIDTH):
        mask = target_known[:, column]
        predicted = prediction_atr[:, column][mask]; truth = target_atr[:, column][mask]
        _need(bool(torch.isfinite(predicted).all()) and bool(torch.isfinite(truth).all()), 'LOSS_KNOWN_FINITE')
        residual = predicted.to(torch.float64) - truth
        raw.append(residual.square().sum())
        sums.append((residual / fit_rms_atr[column]).square().sum())
        counts.append(int(mask.sum().item()))
    loss_sums = torch.stack(sums)
    _need(bool(torch.isfinite(loss_sums).all()) and bool(torch.isfinite(torch.stack(raw)).all()), 'LOSS_FINITE_SUMS')
    loss = torch.stack([loss_sums[j] / counts[j] for j in range(WIDTH)]).mean() if all(counts) else None
    return {'loss_sums': loss_sums, 'raw_squared_sums': torch.stack(raw),
            'known_counts': tuple(counts), 'loss': loss}


# Explicit opt-in only: all preceding seven-coordinate APIs remain unchanged.
JOINT_SCHEMA = 'gx1_native_m5_joint_state_path_v1'
JOINT_MODEL_FUNCTION = 'native_m5_joint_state_path'
JOINT_PATH_KEY = 'joint_path_mean_atr'
JOINT_VALID_KEY = 'joint_path_prediction_valid'
_JOINT_STATE_ORDER = ('A', 'C', 'S')
_JOINT_COORDINATES = ('terminal', 'MFE_UP', 'preMAE_L_UP', 'preMAE_U_UP',
                      'MFE_DOWN', 'preMAE_L_DOWN', 'preMAE_U_DOWN')


def _joint_matrix(value, reason, *, encoded_f32=False):
    _need(type(value) is list and len(value) == len(TIMEFRAMES), reason)
    return [_vector(row, reason, encoded_f32=encoded_f32) for row in value]


def _joint_state_values(value, reason, *, encoded_f32=False):
    _need(type(value) is dict and set(value) == set(_JOINT_STATE_ORDER), reason)
    result = {}
    for key in _JOINT_STATE_ORDER:
        row = value[key]
        _need(type(row) is list and len(row) == len(TIMEFRAMES)
              and all(type(v) is float and math.isfinite(v) for v in row), reason)
        if encoded_f32:
            cast = np.asarray(row, np.float32).astype(np.float64)
            _need(np.isfinite(cast).all() and cast.tolist() == row, reason + '_EXACT_F32')
        result[key] = copy.deepcopy(row)
    return result


def joint_contract(*, input_normalization, input_binding, architecture, task_contract,
                   target_certificate, fit_statistics):
    """Authenticate the new joint task/statistics before allocating a native body."""
    task, cert, stats = targets.require_joint_model_data(
        task_contract, target_certificate, fit_statistics)
    _need(task['model_function'] == JOINT_MODEL_FUNCTION, 'JOINT_MODEL_FUNCTION')
    binding = reference.native.require_native_bar_input_binding(input_binding)
    norm = reference.normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile = reference.families.compile_technical_only_entry_execution_profile()
    expected_profile = {'name': profile['name'], 'contract_sha256': profile['contract_sha256']}
    _need(binding['schema_version'] == 'gx1_native_m5_bar_direction_inputs_v1'
          and binding['execution_profile'] == norm['execution_profile'] == expected_profile
          and binding['input_normalization_sha256'] == norm['contract_sha256']
          and binding['source_axes_sha256'] == norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256'] == norm['feature_provider_contract_sha256'],
          'JOINT_PURE_XAU_INPUT_IDENTITY')
    population = norm['fit_population']
    _need(population['issue_rows'] == task['rows']
          and population['cutoff_ns'] == task['fit_cutoff_ns']
          and population['selected_issue_ns_sha256'] == task['issue_ns_sha256']
          and population['selected_source_rows_sha256'] == task['source_rows_sha256'],
          'JOINT_EXACT_FULL_FIT_NORMALIZATION_POPULATION')
    keys = {'dropout', 'multi_tf_num_layers', 'multi_tf_scale', 'specialist_num_layers',
            'specialist_fusion_scale', 'cross_family_fusion_scale'}
    _need(type(architecture) is dict and set(architecture) == keys, 'JOINT_ARCHITECTURE_KEYS')
    for key, value in architecture.items():
        _need((type(value) is int and value > 0) if key.endswith('num_layers') else
              (type(value) in (int, float) and math.isfinite(value)
               and (0 <= value < 1 if key == 'dropout' else value > 0)), 'JOINT_ARCHITECTURE_VALUE')
    _need(tuple(task['timeframes']) == TIMEFRAMES
          and task['horizon_minutes'] == [5, 15, 60, 240, 1440]
          and tuple(task['coordinate_names']) == _JOINT_COORDINATES
          and len(task['target_names']) == 35 and task['nominal_batch_rows'] == 96,
          'JOINT_DECLARED_AXES')
    means = _joint_matrix(stats['fit_mean_atr_float64'], 'JOINT_FIT_MEANS')
    rms = _joint_matrix(stats['fit_rms_atr_float64'], 'JOINT_FIT_RMS')
    prescales = _joint_matrix(stats['factory_latent_prescales_float32'],
                             'JOINT_FACTORY_PRESCALES', encoded_f32=True)
    bias = _joint_matrix(stats['factory_dimensionless_bias_float32'],
                        'JOINT_FACTORY_Q_BIAS', encoded_f32=True)
    decoded = _joint_matrix(stats['factory_decoded_mean_atr_float32'],
                           'JOINT_FACTORY_DECODED', encoded_f32=True)
    gaps = copy.deepcopy(stats['factory_decoded_MAE_gaps_float32'])
    _need(type(gaps) is list and len(gaps) == 5 and all(type(row) is list and len(row) == 2
          and all(type(v) is float and math.isfinite(v) and v > 0 for v in row) for row in gaps)
          and np.asarray(gaps, np.float32).astype(np.float64).tolist() == gaps
          and all(v > 0 for row in rms for v in row)
          and all(v > 0 for row in prescales for v in row)
          and all(row[lo] > 0 and row[hi] > row[lo] for row in means for lo, hi in ((2, 3), (5, 6))),
          'JOINT_POSITIVE_UNCLIPPED_FACTORY_DOMAIN')
    probabilities = _joint_state_values(stats['state_probability_float64'], 'JOINT_STATE_PRIORS')
    logits = _joint_state_values(stats['state_factory_logits_float32'],
                                 'JOINT_STATE_FACTORY_LOGITS', encoded_f32=True)
    _need(all(0 < v < 1 for row in probabilities.values() for v in row)
          and all(type(stats[k]) is int and stats[k] > 0 for k in
                  ('global_TRAIN_M', 'global_state_known_A', 'global_continuous_known_cells'))
          and stats['global_TRAIN_M'] == stats['global_state_known_A'] + stats['global_continuous_known_cells'],
          'JOINT_FIXED_DENOMINATOR_AND_PRIORS')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    from gx1.contracts.market_state_ta_integrated_objective_v1 import joint_state_path_objective_contract
    objective = joint_state_path_objective_contract(observation_contracts=task['observation_contracts'])
    state_contract = reference.native.native_future_state_readout_contract(
        d_model=CtxModelConfig.__dataclass_fields__['d_model'].default,
        target_contract=task['observation_contracts']['TRAIN'], train_prior=stats['state_prior'])
    value = {'schema_version': JOINT_SCHEMA, 'model_function': JOINT_MODEL_FUNCTION,
        'input_binding': copy.deepcopy(binding), 'input_normalization_sha256': norm['contract_sha256'],
        'architecture': copy.deepcopy(architecture), 'backbone_geometry': reference.native.native_bar_backbone_geometry(),
        'd_model': state_contract['d_model'], 'timeframes': list(TIMEFRAMES),
        'horizon_minutes': copy.deepcopy(task['horizon_minutes']),
        'coordinate_names': list(_JOINT_COORDINATES), 'target_names': copy.deepcopy(task['target_names']),
        'state_class_order': ['FLAT', 'ACTIVE_AMBIG', 'CERT_DOWN', 'CERT_UP'],
        'state_meaning': 'A=P(ACTIVE);C=P(certificate|ACTIVE);S=P(UP|ACTIVE,certificate);observed_support_only',
        'state_observation_contract': copy.deepcopy(task['observation_contracts']['TRAIN']),
        'state_prior': copy.deepcopy(stats['state_prior']), 'state_readout_contract': state_contract,
        'task_contract_sha256': task['contract_sha256'], 'target_certificate_sha256': cert['contract_sha256'],
        'fit_statistics_sha256': stats['contract_sha256'],
        'objective_contract_sha256': objective['contract_sha256'], 'FIT_rows': task['rows'],
        'fit_cutoff_ns': task['fit_cutoff_ns'], 'FIT_issue_ns_sha256': task['issue_ns_sha256'],
        'FIT_source_rows_sha256': task['source_rows_sha256'],
        'known_counts': copy.deepcopy(stats['known_counts']), 'unknown_counts': copy.deepcopy(stats['unknown_counts']),
        'state_counts': copy.deepcopy(stats['state_counts']),
        'state_known_counts': copy.deepcopy(stats['state_known_counts']),
        'state_mask_sha256': copy.deepcopy(stats['state_mask_sha256']),
        'state_probability_float64': probabilities, 'state_factory_logits_float32': logits,
        'fit_mean_atr_float64': means, 'fit_rms_atr_float64': rms,
        'factory_latent_prescales_float32': prescales, 'factory_dimensionless_bias_float32': bias,
        'factory_decoded_mean_atr_float32': decoded, 'factory_decoded_MAE_gaps_float32': gaps,
        'global_TRAIN_M': stats['global_TRAIN_M'], 'global_state_known_A': stats['global_state_known_A'],
        'global_continuous_known_cells': stats['global_continuous_known_cells'],
        'representation': 'one_unchanged_entry_q_timeframe_hidden_N_5_d_globally_fused',
        'readout': 'readout.state_A_S_and_perTF_certification_1_and_dimensionless_path_7',
        'decode': 'existing_F32_decode_latents_perTF_on_q_times_fixed_F32_prescales',
        'path_unit': 'corresponding_TF_issue_causal_ATR', 'MAE_means_are_prediction_intervals': False,
        'loss': '(NTRAIN/96)*F64_known_A_C_S_BCE_and_35_RMS_SSE_sum/fixed_global_TRAIN_M',
        'initial': 'zero_head_weights_frozen_F32_state_logits_and_actual_device_F32_path_decode',
        'future_observation_masks_as_forward_inputs': False, 'legacy_three_class_decoder_used': False,
        'normalization': 'unchanged_genuine_inputs_normalized_once_inside_existing_fullnative_body',
        'trainable_backbone_parameter_roots': list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters': 'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'old_weights_may_initialize': False, 'GC_external_macro_M1_inputs': False,
        'Entry_Exit_trade_authority': False, 'training_admitted': False}
    return {**value, 'contract_sha256': reference._sha(value)}


class _JointNativeStatePathReadout(nn.Module):
    def __init__(self, spec, device):
        super().__init__()
        self.state = reference.native.NativeFutureStateReadout(d_model=spec['d_model'],
            target_contract=spec['state_observation_contract'], train_prior=spec['state_prior']).to(device)
        self.certification = nn.ModuleDict({tf: nn.Linear(spec['d_model'], 1,
            device=device, dtype=torch.float32) for tf in TIMEFRAMES})
        self.path = nn.ModuleDict({tf: nn.Linear(spec['d_model'], WIDTH,
            device=device, dtype=torch.float32) for tf in TIMEFRAMES})
        with torch.no_grad():
            for j, tf in enumerate(TIMEFRAMES):
                self.certification[tf].weight.zero_()
                self.certification[tf].bias.fill_(spec['state_factory_logits_float32']['C'][j])
                self.path[tf].weight.zero_()
                self.path[tf].bias.copy_(torch.tensor(spec['factory_dimensionless_bias_float32'][j],
                                                     dtype=torch.float32, device=device))

    def forward(self, hidden, prescales):
        result = self.state(hidden)
        result['certifiability_logits'] = torch.stack([
            self.certification[tf](hidden[:, j]).squeeze(-1) for j, tf in enumerate(TIMEFRAMES)], dim=1)
        q = torch.stack([self.path[tf](hidden[:, j]) for j, tf in enumerate(TIMEFRAMES)], dim=1)
        result[JOINT_PATH_KEY] = decode_latents((q * prescales).reshape(-1, WIDTH)).reshape(-1, 5, WIDTH)
        _need(all(bool(torch.isfinite(v).all()) for v in result.values()), 'JOINT_FINITE_OUTPUT')
        result[JOINT_VALID_KEY] = torch.ones_like(result[JOINT_PATH_KEY], dtype=torch.bool)
        return result


class NativeM5JointStatePathModel(reference.NativeConditionalDirectionModel):
    """Fresh joint heads on the same globally fused five-TF native representation."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
                 task_contract, target_certificate, fit_statistics):
        nn.Module.__init__(self)
        self._spec = joint_contract(input_normalization=input_normalization, input_binding=input_binding,
            architecture=architecture, task_contract=task_contract,
            target_certificate=target_certificate, fit_statistics=fit_statistics)
        _need(type(backbone) is reference.native.EntryV10CtxHybridTransformer, 'JOINT_BACKBONE_TYPE')
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = _JointNativeStatePathReadout(self._spec, device)
        for name, values, dtype in self._immutable_buffers():
            self.register_buffer(name, torch.tensor(values, dtype=dtype, device=device))
        self._require_binding()
        with torch.no_grad():
            for j, tf in enumerate(TIMEFRAMES):
                for heads, key in ((self.readout.state.activity_heads, 'A'),
                                   (self.readout.state.side_heads, 'S'), (self.readout.certification, 'C')):
                    _need(heads[tf].weight.count_nonzero().item() == 0
                          and torch.equal(heads[tf].bias, self.joint_state_factory_logits[_JOINT_STATE_ORDER.index(key), j:j+1]),
                          'JOINT_ACTUAL_STATE_FACTORY')
                _need(self.readout.path[tf].weight.count_nonzero().item() == 0
                      and torch.equal(self.readout.path[tf].bias, self.joint_factory_q_bias[j]),
                      'JOINT_ACTUAL_PATH_FACTORY')

    def _immutable_buffers(self):
        s = self._spec
        return (('joint_model_sha256', list(bytes.fromhex(s['contract_sha256'])), torch.uint8),
            ('joint_fit_mean_atr', s['fit_mean_atr_float64'], torch.float64),
            ('joint_fit_rms_atr', s['fit_rms_atr_float64'], torch.float64),
            ('joint_factory_prescales', s['factory_latent_prescales_float32'], torch.float32),
            ('joint_factory_q_bias', s['factory_dimensionless_bias_float32'], torch.float32),
            ('joint_factory_mean_atr', s['factory_decoded_mean_atr_float32'], torch.float32),
            ('joint_factory_MAE_gaps', s['factory_decoded_MAE_gaps_float32'], torch.float32),
            ('joint_state_factory_logits', [s['state_factory_logits_float32'][k] for k in _JOINT_STATE_ORDER], torch.float32),
            ('joint_state_probability', [s['state_probability_float64'][k] for k in _JOINT_STATE_ORDER], torch.float64),
            ('joint_TRAIN_rows', [s['FIT_rows']], torch.int64),
            ('joint_global_TRAIN_M', [s['global_TRAIN_M']], torch.int64),
            ('joint_known_counts', s['known_counts'], torch.int64),
            ('joint_state_known_counts', [s['state_known_counts'][k] for k in _JOINT_STATE_ORDER], torch.int64),
            ('joint_horizon_minutes', s['horizon_minutes'], torch.int64))

    def _require_binding(self):
        s = self._spec
        _need(s.get('contract_sha256') == reference._sha({k:v for k,v in s.items() if k != 'contract_sha256'}),
              'JOINT_MODEL_SPEC_HASH')
        body, binding = self.backbone, s['input_binding']; norm = body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None and body.entry_execution_profile == binding['execution_profile']
              and body.cfg.d_model == s['d_model'] and norm['contract_sha256'] == binding['input_normalization_sha256']
              and norm['source_axes_sha256'] == binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256'] == binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg, k) == v for k, v in s['architecture'].items())
              and body.cfg.seq_len == s['backbone_geometry']['local']
              and all(getattr(body.cfg, tf.lower()+'_seq_len') == s['backbone_geometry'][tf] for tf in TIMEFRAMES),
              'JOINT_BODY_IDENTITY')
        body.require_input_normalization_state(); device = body.entry_q_joint_in.weight.device
        for name, values, dtype in self._immutable_buffers():
            actual = getattr(self, name); expected = torch.tensor(values, dtype=dtype, device=device)
            _need(actual.dtype == dtype and actual.device == device and torch.equal(actual, expected),
                  'JOINT_IMMUTABLE_BUFFER:'+name)
        _need(type(self.readout) is _JointNativeStatePathReadout
              and type(self.readout.state) is reference.native.NativeFutureStateReadout
              and type(self.readout.state.activity_heads) is nn.ModuleDict
              and type(self.readout.state.side_heads) is nn.ModuleDict
              and tuple(self.readout.state.activity_heads) == tuple(self.readout.state.side_heads) == TIMEFRAMES
              and self.readout.state._readout_contract == s['state_readout_contract']
              and tuple(self.readout.certification) == tuple(self.readout.path) == TIMEFRAMES,
              'JOINT_READOUT_COMPONENTS')
        self.readout.state._require_binding()
        for tf in TIMEFRAMES:
            for head, width in ((self.readout.state.activity_heads[tf], 1),
                                (self.readout.state.side_heads[tf], 1),
                                (self.readout.certification[tf], 1), (self.readout.path[tf], WIDTH)):
                _need(type(head) is nn.Linear and head.in_features == s['d_model'] and head.out_features == width,
                      'JOINT_HEAD_AXES')
        _need(all(p.requires_grad and p.dtype == torch.float32 and p.device == device
                  and bool(torch.isfinite(p).all()) for p in self.readout.parameters()), 'JOINT_HEAD_PARAMETERS')
        decoded = decode_latents((self.joint_factory_q_bias * self.joint_factory_prescales).reshape(-1, WIDTH)).reshape(5, WIDTH)
        gaps = decoded[:, (3, 6)] - decoded[:, (2, 5)]
        _need(torch.equal(decoded, self.joint_factory_mean_atr) and torch.equal(gaps, self.joint_factory_MAE_gaps)
              and bool((decoded[:, (2, 5)] > 0).all()) and bool((gaps > 0).all()),
              'JOINT_ACTUAL_DEVICE_F32_FACTORY_DECODE')
        for name, parameter in body.named_parameters():
            _need(parameter.requires_grad == (name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS),
                  'JOINT_TRAINABLE_PARAMETER_MASK')

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == reference.native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v, torch.Tensor) for v in features.values()), 'JOINT_FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True,
                               research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']
        _need(isinstance(hidden, torch.Tensor) and hidden.dtype == torch.float32
              and hidden.shape == (features['seq_x'].shape[0], len(TIMEFRAMES), self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()), 'JOINT_HIDDEN_AXIS')
        result = self.readout(hidden, self.joint_factory_prescales)
        _need(type(result) is dict and set(result) == {'activity_logits', 'certifiability_logits',
              'side_logits', JOINT_PATH_KEY, JOINT_VALID_KEY}, 'JOINT_OUTPUT_KEYS')
        for key in ('activity_logits', 'certifiability_logits', 'side_logits', JOINT_PATH_KEY):
            value = result[key]; shape = (hidden.shape[0], 5, WIDTH) if key == JOINT_PATH_KEY else (hidden.shape[0], 5)
            _need(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                  and value.device == hidden.device and value.shape == shape
                  and bool(torch.isfinite(value).all()), 'JOINT_OUTPUT_AXES:'+key)
        valid = result[JOINT_VALID_KEY]
        _need(isinstance(valid, torch.Tensor) and valid.dtype == torch.bool
              and valid.device == hidden.device and valid.shape == result[JOINT_PATH_KEY].shape
              and bool(valid.all()), 'JOINT_NUMERICAL_VALIDITY_AXES')
        return result


def build_joint_model(*, input_normalization, input_binding, architecture, task_contract,
                      target_certificate, fit_statistics, device):
    """One fresh fullnative body, no checkpoint/source IO or optimizer construction."""
    joint_contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_statistics=fit_statistics)
    backbone = reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeM5JointStatePathModel(backbone, input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_statistics=fit_statistics).to(device)


# A distinct ONLINE function: old joint50 auxiliary outputs plus twenty dynamic
# logits from the SAME existing full-native hidden tensor. No old weights load.
DYNAMIC_MODEL_FUNCTION = 'native_m5_dynamic_state_transition'
DYNAMIC_SCHEMA = 'gx1_native_m5_dynamic_state_transition_v1'


def dynamic_transition_contract(*, input_normalization, input_binding, architecture,
        task_contract, target_certificate, fit_statistics, dynamic_task_contract, dynamic_fit_statistics):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    base = joint_contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_statistics=fit_statistics)
    task = objective.require_dynamic_transition_task(dynamic_task_contract)
    stats = objective.require_dynamic_transition_statistics(dynamic_fit_statistics,
        dynamic_task_contract=task, base_joint_fit_statistics=fit_statistics)
    _need(task['base_joint_task_contract_sha256'] == task_contract['contract_sha256']
        and task['base_joint_target_certificate_sha256'] == target_certificate['contract_sha256']
        and task['base_joint_fit_statistics_sha256'] == fit_statistics['contract_sha256']
        and task['rows'] == base['FIT_rows'] and task['fit_cutoff_ns'] == base['fit_cutoff_ns']
        and task['issue_ns_sha256'] == base['FIT_issue_ns_sha256']
        and task['source_rows_sha256'] == base['FIT_source_rows_sha256'], 'DYNAMIC_BASE_POPULATION_IDENTITY')
    old_objective = objective.joint_state_path_objective_contract(observation_contracts=task_contract['observation_contracts'])
    new_objective = objective.dynamic_transition_objective_contract(dynamic_task_contract=task,
        base_joint_objective_contract=old_objective)
    value = {**{k: v for k, v in base.items() if k != 'contract_sha256'},
        'schema_version': DYNAMIC_SCHEMA, 'model_function': DYNAMIC_MODEL_FUNCTION,
        'base_joint_model_contract': base, 'dynamic_task_contract': task,
        'dynamic_fit_statistics': stats, 'dynamic_objective_contract': new_objective,
        'dynamic_prior_fit_status': copy.deepcopy(stats['prior_fit_status']),
        'unfitted_prior_is_fitted_probability': False,
        'objective_contract_sha256': new_objective['contract_sha256'],
        'dynamic_logit_order': list(objective.DYNAMIC_LOGIT_KEYS),
        'dynamic_state_class_order': list(objective.DYNAMIC_CLASS_ORDER),
        'readout': 'unchanged_joint50_auxiliary_plus4fresh_perTF_dynamic_logits_on_same_hidden',
        'loss': '(NTRAIN/96)*(unaveraged_joint50_plus_coarsened_dynamic_state_plus_first_turn_BCE)/new_frozen_TRAIN_M',
        'dynamic_class_mapping': {'DOWN': 'active_DOWN', 'FLAT': 'quiet_DOWN+quiet_UP', 'UP': 'active_UP'},
        'quiet_direction_supervised': True, 'first_turn_is_endpoint_transition': False,
        'state_event_path_is_joint_path_law': False, 'duplicate_transition_loss': False,
        'old_weights_may_initialize': False, 'training_admitted': False}
    return {**value, 'contract_sha256': reference._sha(value)}


class NativeM5DynamicStateTransitionModel(NativeM5JointStatePathModel):
    """Add heads under readout.*; preserve one body and strict immutable restore."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
            task_contract, target_certificate, fit_statistics, dynamic_task_contract, dynamic_fit_statistics):
        nn.Module.__init__(self)
        self._spec = dynamic_transition_contract(input_normalization=input_normalization,
            input_binding=input_binding, architecture=architecture, task_contract=task_contract,
            target_certificate=target_certificate, fit_statistics=fit_statistics,
            dynamic_task_contract=dynamic_task_contract, dynamic_fit_statistics=dynamic_fit_statistics)
        _need(type(backbone) is reference.native.EntryV10CtxHybridTransformer, 'DYNAMIC_BACKBONE_TYPE')
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = _JointNativeStatePathReadout(self._spec, device)
        self.readout.dynamic_heads = nn.ModuleDict({key: nn.ModuleDict({tf: nn.Linear(
            self._spec['d_model'], 1, dtype=torch.float32, device=device) for tf in TIMEFRAMES})
            for key in self._spec['dynamic_logit_order']})
        with torch.no_grad():
            for key, heads in self.readout.dynamic_heads.items():
                for j, tf in enumerate(TIMEFRAMES):
                    heads[tf].weight.zero_()
                    heads[tf].bias.fill_(self._spec['dynamic_fit_statistics']['factory_logits_float32'][key][j])
        for name, values, dtype in self._immutable_buffers():
            self.register_buffer(name, torch.tensor(values, dtype=dtype, device=device))
        self._require_binding()
        with torch.no_grad():
            for j, key in enumerate(self._spec['dynamic_logit_order']):
                for k, tf in enumerate(TIMEFRAMES):
                    head = self.readout.dynamic_heads[key][tf]
                    _need(head.weight.count_nonzero().item() == 0
                        and torch.equal(head.bias, self.dynamic_factory_logits[j, k:k+1]), 'DYNAMIC_ACTUAL_FACTORY')

    def _immutable_buffers(self):
        from gx1.contracts.market_state_ta_integrated_objective_v1 import DYNAMIC_PRIOR_FITTED_STATUS
        stats = self._spec['dynamic_fit_statistics']; order = self._spec['dynamic_logit_order']
        return super()._immutable_buffers() + (
            ('dynamic_factory_logits', [stats['factory_logits_float32'][k] for k in order], torch.float32),
            ('dynamic_prior_probability', [stats['prior_probability_float64'][k] for k in order], torch.float64),
            ('dynamic_prior_fitted', [[status == DYNAMIC_PRIOR_FITTED_STATUS for status in stats['prior_fit_status'][k]] for k in order], torch.bool),
            ('dynamic_state_known_counts', stats['state_union_known_counts'], torch.int64),
            ('dynamic_first_turn_known_counts', stats['first_turn_known_counts'], torch.int64),
            ('dynamic_global_TRAIN_M', [stats['global_TRAIN_M']], torch.int64))

    def _require_binding(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
        _need(self._spec.get('schema_version') == DYNAMIC_SCHEMA
            and self._spec.get('model_function') == DYNAMIC_MODEL_FUNCTION
            and self._spec.get('dynamic_logit_order') == list(objective.DYNAMIC_LOGIT_KEYS)
            and self._spec.get('dynamic_state_class_order') == list(objective.DYNAMIC_CLASS_ORDER), 'DYNAMIC_MODEL_IDENTITY')
        super()._require_binding()
        task = objective.require_dynamic_transition_task(self._spec['dynamic_task_contract'])
        stats = objective.require_dynamic_transition_statistics(self._spec['dynamic_fit_statistics'],
            dynamic_task_contract=task, base_joint_fit_statistics={
                'contract_sha256': task['base_joint_fit_statistics_sha256'],
                'global_TRAIN_M': self._spec['base_joint_model_contract']['global_TRAIN_M']})
        _need(stats['global_TRAIN_M'] == int(self.dynamic_global_TRAIN_M[0])
            and self._spec['base_joint_model_contract']['model_function'] == JOINT_MODEL_FUNCTION
            and self._spec['dynamic_prior_fit_status'] == stats['prior_fit_status']
            and self._spec['unfitted_prior_is_fitted_probability'] is False,
            'DYNAMIC_EMBEDDED_BASE_IDENTITY')
        heads = self.readout.dynamic_heads
        _need(type(heads) is nn.ModuleDict and tuple(heads) == tuple(objective.DYNAMIC_LOGIT_KEYS), 'DYNAMIC_HEAD_KEYS')
        device = self.backbone.entry_q_joint_in.weight.device
        for group in heads.values():
            _need(type(group) is nn.ModuleDict and tuple(group) == TIMEFRAMES, 'DYNAMIC_HEAD_TF_ORDER')
            for head in group.values():
                _need(type(head) is nn.Linear and head.in_features == self._spec['d_model'] and head.out_features == 1
                    and all(p.requires_grad and p.dtype == torch.float32 and p.device == device
                        and bool(torch.isfinite(p).all()) for p in head.parameters()), 'DYNAMIC_HEAD_AXES')

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == reference.native._native_bar_feature_keys(self._spec['input_binding'])
            and all(isinstance(v, torch.Tensor) for v in features.values()), 'DYNAMIC_FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True,
            research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']
        _need(isinstance(hidden, torch.Tensor) and hidden.dtype == torch.float32
            and hidden.shape == (features['seq_x'].shape[0], 5, self._spec['d_model'])
            and bool(torch.isfinite(hidden).all()), 'DYNAMIC_HIDDEN_AXIS')
        result = self.readout(hidden, self.joint_factory_prescales)
        for key, group in self.readout.dynamic_heads.items():
            result[key] = torch.stack([group[tf](hidden[:, j]).squeeze(-1) for j, tf in enumerate(TIMEFRAMES)], dim=1)
            _need(result[key].dtype == torch.float32 and result[key].shape == hidden.shape[:2]
                and bool(torch.isfinite(result[key]).all()), 'DYNAMIC_FINITE_OUTPUT:' + key)
        return result


def build_dynamic_transition_model(*, input_normalization, input_binding, architecture,
        task_contract, target_certificate, fit_statistics, dynamic_task_contract, dynamic_fit_statistics, device):
    """Fresh single body only; caller owns seed, genuine IO and exact admission."""
    kwargs = dict(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
        fit_statistics=fit_statistics, dynamic_task_contract=dynamic_task_contract,
        dynamic_fit_statistics=dynamic_fit_statistics)
    dynamic_transition_contract(**kwargs)
    backbone = reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeM5DynamicStateTransitionModel(backbone, **kwargs).to(device)


# Explicit full-day candidate; existing 50/70 contracts and factories stay
# unchanged. The former 2321-output path candidate remains historical evidence;
# its checkpoints cannot initialize this fresh full-day factory.
from gx1.contracts import market_state_native_m5_targets_v1 as direction_targets

DIRECTION_PATH_MODEL_FUNCTION = 'native_m5_direction_full_day'
DIRECTION_PATH_SCHEMA = 'gx1_native_m5_direction_full_day_v1'
DIRECTION_PATH_STATE_KEYS = ('direction_path_activity_logit',
    'direction_path_quiet_up_logit', 'direction_path_active_up_logit')
DIRECTION_PATH_HAZARD_KEY = 'direction_path_first_turn_hazard_logit'
DIRECTION_PATH_INCREMENT_KEYS = ('direction_path_increment_nonzero_logit',
    'direction_path_increment_up_logit')
DIRECTION_PATH_OUTPUT_KEYS = DIRECTION_PATH_STATE_KEYS + (DIRECTION_PATH_HAZARD_KEY,) + DIRECTION_PATH_INCREMENT_KEYS
DIRECTION_PATH_STATE_MINUTES = direction_targets.DIRECTION_PATH_STATE_HORIZONS
DIRECTION_PATH_HAZARD_MINUTES = direction_targets.DIRECTION_PATH_HAZARD_HORIZONS
DIRECTION_PATH_INCREMENT_MINUTES = direction_targets.DIRECTION_PATH_INCREMENT_HORIZONS
DIRECTION_PATH_NATIVE_STATE_INDICES = direction_targets.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES
DIRECTION_PATH_NATIVE_HAZARD_INDICES = direction_targets.DIRECTION_PATH_NATIVE_HAZARD_QUERY_INDICES
_DIRECTION_PATH_OUTPUT_WIDTHS = {
    **{key: len(DIRECTION_PATH_STATE_MINUTES) for key in DIRECTION_PATH_STATE_KEYS},
    DIRECTION_PATH_HAZARD_KEY: len(DIRECTION_PATH_HAZARD_MINUTES),
    **{key: len(DIRECTION_PATH_INCREMENT_MINUTES) for key in DIRECTION_PATH_INCREMENT_KEYS}}
_DIRECTION_PATH_RAW_SCALAR_OUTPUTS = (50
    + len(DIRECTION_PATH_STATE_KEYS)*len(TIMEFRAMES)*len(DIRECTION_PATH_STATE_MINUTES)
    + len(TIMEFRAMES)*len(DIRECTION_PATH_HAZARD_MINUTES)
    + len(DIRECTION_PATH_INCREMENT_KEYS)*len(DIRECTION_PATH_INCREMENT_MINUTES))


def direction_path_contract(*, input_normalization, input_binding, architecture,
        task_contract, target_certificate, fit_statistics,
        direction_path_task_contract, direction_path_fit_statistics):
    """Bind genuine compact path data to one unchanged full-native body; no IO."""
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    base = joint_contract(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract,
        target_certificate=target_certificate, fit_statistics=fit_statistics)
    task = objective.require_direction_path_task(direction_path_task_contract)
    stats = objective.require_direction_path_statistics(direction_path_fit_statistics,
        direction_path_task_contract=task, base_joint_fit_statistics=fit_statistics)
    _need(task['base_joint_task_contract_sha256'] == task_contract['contract_sha256']
        and task['base_joint_target_certificate_sha256'] == target_certificate['contract_sha256']
        and task['base_joint_fit_statistics_sha256'] == fit_statistics['contract_sha256']
        and task['rows'] == base['FIT_rows'] and task['fit_cutoff_ns'] == base['fit_cutoff_ns']
        and task['issue_ns_sha256'] == base['FIT_issue_ns_sha256']
        and task['source_rows_sha256'] == base['FIT_source_rows_sha256'], 'DIRECTION_PATH_BASE_POPULATION')
    target = task['target_contract']
    _need(target['state_horizon_minutes'] == list(DIRECTION_PATH_STATE_MINUTES)
        and target['hazard_horizon_minutes'] == list(DIRECTION_PATH_HAZARD_MINUTES)
        and target['increment_horizon_minutes'] == list(DIRECTION_PATH_INCREMENT_MINUTES)
        and set(stats['factory_logits_float32']) == set(DIRECTION_PATH_OUTPUT_KEYS), 'DIRECTION_PATH_EXACT_AXES')
    old_objective = objective.joint_state_path_objective_contract(observation_contracts=task_contract['observation_contracts'])
    new_objective = objective.direction_path_objective_contract(direction_path_task_contract=task,
        base_joint_objective_contract=old_objective)
    value = {**{k:v for k,v in base.items() if k != 'contract_sha256'},
        'schema_version': DIRECTION_PATH_SCHEMA, 'model_function': DIRECTION_PATH_MODEL_FUNCTION,
        'base_joint_model_contract': base, 'direction_path_task_contract': task,
        'direction_path_fit_statistics': stats, 'direction_path_objective_contract': new_objective,
        'direction_path_prior_fit_status': copy.deepcopy(stats['prior_fit_status']),
        'objective_contract_sha256': new_objective['contract_sha256'],
        'direction_path_output_keys': list(DIRECTION_PATH_OUTPUT_KEYS),
        'direction_path_state_output_keys': list(DIRECTION_PATH_STATE_KEYS),
        'direction_path_hazard_output_key': DIRECTION_PATH_HAZARD_KEY,
        'direction_path_increment_output_keys': list(DIRECTION_PATH_INCREMENT_KEYS),
        'state_horizon_minutes': list(DIRECTION_PATH_STATE_MINUTES),
        'hazard_horizon_minutes': list(DIRECTION_PATH_HAZARD_MINUTES),
        'increment_horizon_minutes': list(DIRECTION_PATH_INCREMENT_MINUTES),
        'direction_path_state_class_order': list(objective.DYNAMIC_CLASS_ORDER),
        'increment_class_order': ['DOWN', 'NEUTRAL', 'UP'],
        'increment_probability_law': ['c*(1-u)', '1-c', 'c*u'],
        'increment_hidden_timeframe': 'M5',
        'native_state_query_indices': list(DIRECTION_PATH_NATIVE_STATE_INDICES),
        'native_hazard_query_indices': list(DIRECTION_PATH_NATIVE_HAZARD_INDICES),
        'native20_projection': 'state_diagonal_and_F64_logspace_first_event_CDF_not_hazard_alias',
        'native20_is_additional_training_observation': False,
        'raw_scalar_outputs': _DIRECTION_PATH_RAW_SCALAR_OUTPUTS,
        'readout': (f'old50_plus_state3x5x{len(DIRECTION_PATH_STATE_MINUTES)}_'
            f'hazard5x{len(DIRECTION_PATH_HAZARD_MINUTES)}_'
            f'increment2x{len(DIRECTION_PATH_INCREMENT_MINUTES)}_same_fullnative_hidden_once'),
        'loss': '(NTRAIN/96)*(old50_sum+state_sum+observed_hazard_sum+increment_ternary_sum)/frozen_TRAIN_M',
        'first_turn_is_endpoint_transition': False, 'quiet_direction_supervised': True,
        'zero_increment_is_market_FLAT': False, 'state_event_path_is_joint_path_law': False,
        'old_weights_may_initialize': False, 'unfitted_prior_is_fitted_probability': False,
        'duplicate_transition_loss': False, 'training_admitted': False}
    return {**value, 'contract_sha256': reference._sha(value)}


class NativeM5DirectionPathModel(NativeM5JointStatePathModel):
    """One existing native body; own-query state, full first-turn law and raw legs."""
    def __init__(self, backbone, *, input_normalization, input_binding, architecture,
            task_contract, target_certificate, fit_statistics,
            direction_path_task_contract, direction_path_fit_statistics):
        nn.Module.__init__(self)
        self._spec = direction_path_contract(input_normalization=input_normalization,
            input_binding=input_binding, architecture=architecture, task_contract=task_contract,
            target_certificate=target_certificate, fit_statistics=fit_statistics,
            direction_path_task_contract=direction_path_task_contract,
            direction_path_fit_statistics=direction_path_fit_statistics)
        _need(type(backbone) is reference.native.EntryV10CtxHybridTransformer, 'DIRECTION_PATH_BACKBONE_TYPE')
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0] in REPRESENTATION_PARAMETER_ROOTS)
        device = backbone.entry_q_joint_in.weight.device
        self.readout = _JointNativeStatePathReadout(self._spec, device)
        self.readout.direction_path_state_heads = nn.ModuleDict({key: nn.ModuleDict({tf: nn.Linear(
            self._spec['d_model'], len(DIRECTION_PATH_STATE_MINUTES), dtype=torch.float32, device=device) for tf in TIMEFRAMES})
            for key in DIRECTION_PATH_STATE_KEYS})
        self.readout.direction_path_hazard_heads = nn.ModuleDict({tf: nn.Linear(
            self._spec['d_model'], len(DIRECTION_PATH_HAZARD_MINUTES), dtype=torch.float32, device=device) for tf in TIMEFRAMES})
        self.readout.direction_path_increment_heads = nn.ModuleDict({key: nn.Linear(
            self._spec['d_model'], len(DIRECTION_PATH_INCREMENT_MINUTES), dtype=torch.float32, device=device) for key in DIRECTION_PATH_INCREMENT_KEYS})
        stats = self._spec['direction_path_fit_statistics']
        with torch.no_grad():
            for key, group in self.readout.direction_path_state_heads.items():
                for j, tf in enumerate(TIMEFRAMES):
                    group[tf].weight.zero_()
                    group[tf].bias.copy_(torch.tensor(stats['factory_logits_float32'][key][j], dtype=torch.float32, device=device))
            for j, tf in enumerate(TIMEFRAMES):
                head = self.readout.direction_path_hazard_heads[tf]; head.weight.zero_()
                head.bias.copy_(torch.tensor(stats['factory_logits_float32'][DIRECTION_PATH_HAZARD_KEY][j], dtype=torch.float32, device=device))
            for key, head in self.readout.direction_path_increment_heads.items():
                head.weight.zero_()
                head.bias.copy_(torch.tensor(stats['factory_logits_float32'][key], dtype=torch.float32, device=device))
        for name, values, dtype in self._immutable_buffers():
            self.register_buffer(name, torch.tensor(values, dtype=dtype, device=device))
        self._require_binding()
        with torch.no_grad():
            for j, tf in enumerate(TIMEFRAMES):
                for heads, key in ((self.readout.state.activity_heads, 'A'),
                        (self.readout.state.side_heads, 'S'), (self.readout.certification, 'C')):
                    _need(heads[tf].weight.count_nonzero().item() == 0
                        and torch.equal(heads[tf].bias, self.joint_state_factory_logits[_JOINT_STATE_ORDER.index(key), j:j+1]), 'DIRECTION_PATH_OLD50_FACTORY')
                _need(self.readout.path[tf].weight.count_nonzero().item() == 0
                    and torch.equal(self.readout.path[tf].bias, self.joint_factory_q_bias[j]), 'DIRECTION_PATH_OLD35_FACTORY')
                for k, key in enumerate(DIRECTION_PATH_STATE_KEYS):
                    head = self.readout.direction_path_state_heads[key][tf]
                    _need(head.weight.count_nonzero().item() == 0
                        and torch.equal(head.bias, self.direction_path_factory_state_logits[k,j]), 'DIRECTION_PATH_STATE_FACTORY')
                head = self.readout.direction_path_hazard_heads[tf]
                _need(head.weight.count_nonzero().item() == 0
                    and torch.equal(head.bias, self.direction_path_factory_hazard_logits[j]), 'DIRECTION_PATH_HAZARD_FACTORY')
            for j, key in enumerate(DIRECTION_PATH_INCREMENT_KEYS):
                head = self.readout.direction_path_increment_heads[key]
                _need(head.weight.count_nonzero().item() == 0
                    and torch.equal(head.bias, self.direction_path_factory_increment_logits[j]), 'DIRECTION_PATH_INCREMENT_FACTORY')

    def _immutable_buffers(self):
        from gx1.contracts.market_state_ta_integrated_objective_v1 import DYNAMIC_PRIOR_FITTED_STATUS
        stats = self._spec['direction_path_fit_statistics']; state = DIRECTION_PATH_STATE_KEYS; raw = DIRECTION_PATH_INCREMENT_KEYS
        fitted = lambda keys: (np.asarray([stats['prior_fit_status'][k] for k in keys]) == DYNAMIC_PRIOR_FITTED_STATUS).tolist()
        return super()._immutable_buffers() + (
            ('direction_path_factory_state_logits', [stats['factory_logits_float32'][k] for k in state], torch.float32),
            ('direction_path_factory_hazard_logits', stats['factory_logits_float32'][DIRECTION_PATH_HAZARD_KEY], torch.float32),
            ('direction_path_factory_increment_logits', [stats['factory_logits_float32'][k] for k in raw], torch.float32),
            ('direction_path_state_probability', [stats['prior_probability_float64'][k] for k in state], torch.float64),
            ('direction_path_hazard_probability', stats['prior_probability_float64'][DIRECTION_PATH_HAZARD_KEY], torch.float64),
            ('direction_path_increment_probability', [stats['prior_probability_float64'][k] for k in raw], torch.float64),
            ('direction_path_state_prior_fitted', fitted(state), torch.bool),
            ('direction_path_hazard_prior_fitted', (np.asarray(stats['prior_fit_status'][DIRECTION_PATH_HAZARD_KEY]) == DYNAMIC_PRIOR_FITTED_STATUS).tolist(), torch.bool),
            ('direction_path_increment_prior_fitted', fitted(raw), torch.bool),
            ('direction_path_state_known_counts', stats['state_union_known_counts'], torch.int64),
            ('direction_path_hazard_risk_counts', stats['hazard_risk_counts'], torch.int64),
            ('direction_path_increment_known_counts', stats['increment_known_counts'], torch.int64),
            ('direction_path_global_TRAIN_M', [stats['global_TRAIN_M']], torch.int64),
            ('direction_path_state_horizon_minutes', list(DIRECTION_PATH_STATE_MINUTES), torch.int64),
            ('direction_path_hazard_horizon_minutes', list(DIRECTION_PATH_HAZARD_MINUTES), torch.int64),
            ('direction_path_increment_horizon_minutes', list(DIRECTION_PATH_INCREMENT_MINUTES), torch.int64))

    def _require_binding(self):
        from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
        _need(self._spec.get('schema_version') == DIRECTION_PATH_SCHEMA
            and self._spec.get('model_function') == DIRECTION_PATH_MODEL_FUNCTION
            and self._spec.get('direction_path_output_keys') == list(DIRECTION_PATH_OUTPUT_KEYS)
            and self._spec.get('raw_scalar_outputs') == _DIRECTION_PATH_RAW_SCALAR_OUTPUTS, 'DIRECTION_PATH_MODEL_IDENTITY')
        super()._require_binding()
        task = objective.require_direction_path_task(self._spec['direction_path_task_contract'])
        stats = objective.require_direction_path_statistics(self._spec['direction_path_fit_statistics'],
            direction_path_task_contract=task, base_joint_fit_statistics={
                'contract_sha256': task['base_joint_fit_statistics_sha256'],
                'global_TRAIN_M': self._spec['base_joint_model_contract']['global_TRAIN_M']})
        _need(stats['global_TRAIN_M'] == int(self.direction_path_global_TRAIN_M[0])
            and self._spec['base_joint_model_contract']['model_function'] == JOINT_MODEL_FUNCTION
            and self._spec['direction_path_prior_fit_status'] == stats['prior_fit_status']
            and self._spec['unfitted_prior_is_fitted_probability'] is False, 'DIRECTION_PATH_EMBEDDED_BASE')
        state = self.readout.direction_path_state_heads; hazard = self.readout.direction_path_hazard_heads; raw = self.readout.direction_path_increment_heads
        _need(type(state) is nn.ModuleDict and tuple(state) == DIRECTION_PATH_STATE_KEYS
            and type(hazard) is nn.ModuleDict and tuple(hazard) == TIMEFRAMES
            and type(raw) is nn.ModuleDict and tuple(raw) == DIRECTION_PATH_INCREMENT_KEYS, 'DIRECTION_PATH_HEAD_KEYS')
        device = self.backbone.entry_q_joint_in.weight.device
        groups = []
        for group in state.values():
            _need(type(group) is nn.ModuleDict and tuple(group) == TIMEFRAMES, 'DIRECTION_PATH_HEAD_TF_ORDER')
            groups.extend((head,len(DIRECTION_PATH_STATE_MINUTES)) for head in group.values())
        groups.extend((head,len(DIRECTION_PATH_HAZARD_MINUTES)) for head in hazard.values())
        groups.extend((head,len(DIRECTION_PATH_INCREMENT_MINUTES)) for head in raw.values())
        for head, width in groups:
            _need(type(head) is nn.Linear and head.in_features == self._spec['d_model'] and head.out_features == width
                and all(p.requires_grad and p.dtype == torch.float32 and p.device == device
                    and bool(torch.isfinite(p).all()) for p in head.parameters()), 'DIRECTION_PATH_HEAD_AXES')

    def forward(self, **features):
        self._require_binding()
        _need(set(features) == reference.native._native_bar_feature_keys(self._spec['input_binding'])
            and all(isinstance(v, torch.Tensor) for v in features.values()), 'DIRECTION_PATH_FEATURE_KEYS')
        output = self.backbone(**features, research_representation_only=True, research_timeframe_representations=True)
        hidden = output['entry_q_timeframe_hidden']; n = features['seq_x'].shape[0]
        _need(isinstance(hidden, torch.Tensor) and hidden.dtype == torch.float32
            and hidden.shape == (n,5,self._spec['d_model']) and bool(torch.isfinite(hidden).all()), 'DIRECTION_PATH_HIDDEN')
        result = self.readout(hidden, self.joint_factory_prescales)
        for key, group in self.readout.direction_path_state_heads.items():
            result[key] = torch.stack([group[tf](hidden[:,j]) for j,tf in enumerate(TIMEFRAMES)], dim=1)
        result[DIRECTION_PATH_HAZARD_KEY] = torch.stack([
            self.readout.direction_path_hazard_heads[tf](hidden[:,j]) for j,tf in enumerate(TIMEFRAMES)], dim=1)
        for key, head in self.readout.direction_path_increment_heads.items(): result[key] = head(hidden[:,0])
        for key in DIRECTION_PATH_OUTPUT_KEYS:
            width = _DIRECTION_PATH_OUTPUT_WIDTHS[key]
            shape = (n,width) if key in DIRECTION_PATH_INCREMENT_KEYS else (n,5,width)
            _need(result[key].dtype == torch.float32 and result[key].device == hidden.device
                and result[key].shape == shape and bool(torch.isfinite(result[key]).all()), 'DIRECTION_PATH_FINITE_OUTPUT:'+key)
        return result


def build_direction_path_model(*, input_normalization, input_binding, architecture,
        task_contract, target_certificate, fit_statistics,
        direction_path_task_contract, direction_path_fit_statistics, device):
    """Fresh factory only; no checkpoint, input IO, optimizer or extra body call."""
    kwargs = dict(input_normalization=input_normalization, input_binding=input_binding,
        architecture=architecture, task_contract=task_contract, target_certificate=target_certificate,
        fit_statistics=fit_statistics, direction_path_task_contract=direction_path_task_contract,
        direction_path_fit_statistics=direction_path_fit_statistics)
    direction_path_contract(**kwargs)
    backbone = reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding, architecture=architecture, device=device, return_backbone_only=True)
    return NativeM5DirectionPathModel(backbone, **kwargs).to(device)


def native_direction_path_projection(model_output, *, chunk_rows=96):
    """Native old20 views; F64 first-event CDF retains all preceding hazard bins.

    This is deterministic readout metadata, not another head, forward or loss.
    No epsilon, clipping or selected-hazard alias is permitted.
    """
    _need(type(chunk_rows) is int and 0 < chunk_rows <= 4096, 'DIRECTION_PATH_PROJECTION_CHUNK')
    _need(type(model_output) is dict and all(k in model_output for k in DIRECTION_PATH_STATE_KEYS+(DIRECTION_PATH_HAZARD_KEY,)), 'DIRECTION_PATH_PROJECTION_KEYS')
    first = model_output[DIRECTION_PATH_STATE_KEYS[0]]
    _need(isinstance(first,torch.Tensor) and first.ndim == 3 and first.shape[0] > 0 and first.shape[1:] == (len(TIMEFRAMES),len(DIRECTION_PATH_STATE_MINUTES)), 'DIRECTION_PATH_PROJECTION_SHAPE')
    n = first.shape[0]
    for key in DIRECTION_PATH_STATE_KEYS+(DIRECTION_PATH_HAZARD_KEY,):
        value = model_output[key]; width = _DIRECTION_PATH_OUTPUT_WIDTHS[key]
        _need(isinstance(value,torch.Tensor) and value.shape == (n,5,width)
            and value.dtype in (torch.float32,torch.float64) and value.device == first.device, 'DIRECTION_PATH_PROJECTION_VALUE:'+key)
    result = {old:torch.stack([model_output[key][:,j,index] for j,index in enumerate(DIRECTION_PATH_NATIVE_STATE_INDICES)],dim=1)
        for key,old in zip(DIRECTION_PATH_STATE_KEYS,('dynamic_activity_logits','dynamic_quiet_direction_logits','dynamic_active_direction_logits'))}
    projected = []
    for left in range(0,n,chunk_rows):
        right = min(left+chunk_rows,n)
        _need(all(bool(torch.isfinite(model_output[key][left:right]).all()) for key in DIRECTION_PATH_STATE_KEYS+(DIRECTION_PATH_HAZARD_KEY,)), 'DIRECTION_PATH_PROJECTION_FINITE_INPUT')
        hazard = model_output[DIRECTION_PATH_HAZARD_KEY][left:right].to(torch.float64)
        log_survival = torch.cumsum(torch.nn.functional.logsigmoid(-hazard),dim=-1)
        before = torch.cat((torch.zeros_like(log_survival[...,:1]),log_survival[...,:-1]),dim=-1)
        log_event = torch.nn.functional.logsigmoid(hazard)+before
        log_cdf = torch.logcumsumexp(log_event,dim=-1)
        cdf_logit = log_cdf-log_survival
        projected.append(torch.stack([cdf_logit[:,j,index]for j,index in enumerate(DIRECTION_PATH_NATIVE_HAZARD_INDICES)],dim=1))
    result['first_turn_logits'] = torch.cat(projected,dim=0)
    _need(all(bool(torch.isfinite(v).all())for v in result.values()), 'DIRECTION_PATH_NATIVE_PROJECTION_FINITE')
    return result
