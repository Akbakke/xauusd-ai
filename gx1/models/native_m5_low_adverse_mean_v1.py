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
