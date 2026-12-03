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
