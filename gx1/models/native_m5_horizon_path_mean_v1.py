"""Opt-in native M5 multi-horizon conditional means; caller owns IO/admission.

The unchanged full native past encoder supplies one M5 fused representation.
A separate seven-coordinate mean head is bound to each declared future lead.
There is no M1 query route, future input, streaming state or joint path law.
"""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
from gx1.contracts import native_m5_horizon_path_targets_v1 as targets
from gx1.models import native_m5_low_adverse_mean_v1 as decoder

reference=decoder.reference
SCHEMA='gx1_native_m5_horizon_path_mean_v1'
MODEL_FUNCTION='native_m5_horizon_path_mean'
TIMEFRAMES=reference.TIMEFRAMES
REPRESENTATION_PARAMETER_ROOTS=reference.REPRESENTATION_PARAMETER_ROOTS
WIDTH=decoder.WIDTH
MEAN_KEY='m5_horizon_path_mean_atr'
VALID_KEY='m5_horizon_path_prediction_valid'


def _need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_HORIZON_PATH_MEAN_'+reason)


def _matrix(value,horizons,reason,*,integer=False,encoded_f32=False):
    kind=int if integer else float
    _need(type(value)is list and len(value)==horizons
          and all(type(row)is list and len(row)==WIDTH and all(type(v)is kind
              and (integer or math.isfinite(v))for v in row)for row in value),reason)
    if encoded_f32:
        with np.errstate(over='ignore',invalid='ignore'):
            cast=np.asarray(value,np.float32).astype(np.float64)
        _need(np.isfinite(cast).all()and cast.tolist()==value,reason+'_EXACT_F32')
    return copy.deepcopy(value)


def decode_latents(latents):
    """Reuse the original exact F32 decoder independently on each horizon."""
    _need(isinstance(latents,torch.Tensor)and latents.dtype==torch.float32
          and latents.ndim==3 and latents.shape[0]>0 and latents.shape[1]>0
          and latents.shape[2]==WIDTH,'LATENT_AXES')
    return decoder.decode_latents(latents.reshape(-1,WIDTH)).reshape(latents.shape)


def contract(*,input_normalization,input_binding,architecture,task_contract,
             target_certificate,fit_statistics):
    """Validate metadata before any native backbone or optimizer construction."""
    binding=reference.native.require_native_bar_input_binding(input_binding)
    norm=reference.normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile=reference.families.compile_technical_only_entry_execution_profile()
    expected={'name':profile['name'],'contract_sha256':profile['contract_sha256']}
    _need(binding['schema_version']=='gx1_native_m5_bar_direction_inputs_v1'
          and binding['execution_profile']==norm['execution_profile']==expected
          and binding['input_normalization_sha256']==norm['contract_sha256']
          and binding['source_axes_sha256']==norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256']==norm['feature_provider_contract_sha256'],
          'PURE_XAU_INPUT_IDENTITY')
    task,cert,stats=targets.require_model_data(task_contract,target_certificate,fit_statistics)
    lead=task['horizon_minutes'];h=len(lead)
    _need(type(lead)is list and h>0 and all(type(v)is int and v>0 and v%5==0 for v in lead)
          and lead==sorted(set(lead))and cert['horizon_minutes']==stats['horizon_minutes']==lead,
          'HORIZON_AXIS')
    _need(task['coordinate_names']==cert['coordinate_names']==stats['coordinate_names']
          ==list(targets.COORDINATE_NAMES)and len(targets.COORDINATE_NAMES)==WIDTH,'COORDINATE_ORDER')
    pop=norm['fit_population']
    _need(pop['cutoff_ns']==task['fit_cutoff_ns']and pop['issue_rows']==task['rows']
          and pop['selected_issue_ns_sha256']==task['issue_ns_sha256']
          and pop['selected_source_rows_sha256']==task['source_rows_sha256'],
          'EXACT_FULL_FIT_NORMALIZATION_POPULATION')
    keys={'dropout','multi_tf_num_layers','multi_tf_scale','specialist_num_layers',
          'specialist_fusion_scale','cross_family_fusion_scale'}
    _need(type(architecture)is dict and set(architecture)==keys,'ARCHITECTURE_KEYS')
    for key,value in architecture.items():
        _need((type(value)is int and value>0)if key.endswith('num_layers')else
              (type(value)in(int,float)and math.isfinite(value)
               and (0<=value<1 if key=='dropout'else value>0)),'ARCHITECTURE_VALUE')
    means=_matrix(stats['fit_mean_atr_float64'],h,'FIT_MEANS')
    rms=_matrix(stats['fit_rms_atr_float64'],h,'FIT_RMS')
    known=_matrix(stats['known_counts'],h,'TRAIN_KNOWN_COUNTS',integer=True)
    unknown=_matrix(stats['unknown_counts'],h,'TRAIN_UNKNOWN_COUNTS',integer=True)
    latent=_matrix(stats['factory_latent_bias_float32'],h,'FACTORY_LATENTS',encoded_f32=True)
    decoded=_matrix(stats['factory_decoded_mean_atr_float32'],h,'FACTORY_DECODED',encoded_f32=True)
    weights=_matrix(task['head_horizon_weights'],h,'FIXED_HEAD_WEIGHTS')
    nominal=task['nominal_batch_rows']
    _need(type(task['rows'])is int and task['rows']>0 and type(nominal)is int and nominal>0
          and all(known[i][j]>0 and unknown[i][j]>=0 and known[i][j]+unknown[i][j]==task['rows']
                  and rms[i][j]>0 and weights[i][j]>0 for i in range(h)for j in range(WIDTH)),
          'GLOBALLY_SUPPORTED_POSITIVE_SCALE_HEADS')
    _need(all(means[i][lo]>=0 and means[i][hi]>=means[i][lo]
              and decoded[i][lo]>=0 and decoded[i][hi]>=decoded[i][lo]
              for i in range(h)for lo,hi in ((2,3),(5,6))),'ORDERED_MEAN_FACTORY')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    value={'schema_version':SCHEMA,'model_function':MODEL_FUNCTION,
        'input_binding':copy.deepcopy(binding),'input_normalization_sha256':norm['contract_sha256'],
        'architecture':copy.deepcopy(architecture),'backbone_geometry':reference.native.native_bar_backbone_geometry(),
        'd_model':CtxModelConfig.__dataclass_fields__['d_model'].default,
        'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        'fit_statistics_sha256':stats['contract_sha256'],'horizon_minutes':copy.deepcopy(lead),
        'horizon_count':h,'coordinate_names':list(targets.COORDINATE_NAMES),
        'FIT_rows':task['rows'],'fit_cutoff_ns':task['fit_cutoff_ns'],
        'FIT_issue_ns_sha256':task['issue_ns_sha256'],'FIT_source_rows_sha256':task['source_rows_sha256'],
        'known_counts':known,'unknown_counts':unknown,'fit_mean_atr_float64':means,'fit_rms_atr_float64':rms,
        'factory_latent_bias_float32':latent,'factory_decoded_mean_atr_float32':decoded,
        'nominal_batch_rows':nominal,'head_horizon_weights':weights,
        'readout':'fresh_Linear_M5_fused_hidden_to_Hx7_latents_in_declared_horizon_order',
        'representation':'unchanged_full_native_entry_q_timeframe_hidden[:,0]',
        'horizon_conditioning':'fixed_output_index_only_no_future_or_M1_query_input',
        'decode':decoder.MODEL_FUNCTION+'_exact_separate_F32_mean7_decoder_per_horizon',
        'loss':'(FIT_rows/nominal_batch_rows)*sum_fixed_Hx7_weights*batch_normalized_SSE/global_TRAIN_known_count',
        'zero_known_batch_head':'differentiable_zero_no_present_head_renormalization',
        'all_null_batch':'loss_None_consume_cursor_without_optimizer_scheduler_or_EMA_update',
        'reporting':'aggregate_raw_and_normalized_SSE_with_own_cohort_known_counts_before_mean_no_mean_of_batch_means',
        'evaluation':'own_evaluation_known_counts_with_frozen_TRAIN_RMS_never_TRAIN_count_denominator_for_SCORE',
        'initial':'zero_readout_weights_own_per_horizon_F32_latent_bias_exact_decode_to_stats',
        'factory_zero_MAE_gap_horizons':{str(lead[i]):[side for side,(lo,hi)in
            (('UP',(2,3)),('DOWN',(5,6)))if means[i][hi]==means[i][lo]]for i in range(h)},
        'F64_constant_mean_reference':'separate_from_actual_F32_factory_decode',
        'normalization':'unchanged_nine_genuine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots':list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters':'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'timeframes':list(TIMEFRAMES),'means_are_probabilities':False,'joint_path_probability':False,
        'autoregressive_future':False,'MAE_means_are_prediction_intervals':False,
        'forced_interhorizon_monotonicity':False,'old_checkpoints_may_initialize_new_science':False,
        'original_state_targets_changed':False,'GC_external_macro_M1_inputs':False,
        'Entry_Exit_trade_authority':False,'training_admitted':False}
    return {**value,'contract_sha256':reference._sha(value)}


class NativeM5HorizonPathMeanModel(reference.NativeConditionalDirectionModel):
    """Reuse strict restore/trainable membership; keep the native backbone intact."""
    def __init__(self,backbone,*,input_normalization,input_binding,architecture,
                 task_contract,target_certificate,fit_statistics):
        nn.Module.__init__(self)
        self._spec=contract(input_normalization=input_normalization,input_binding=input_binding,
            architecture=architecture,task_contract=task_contract,target_certificate=target_certificate,
            fit_statistics=fit_statistics)
        _need(type(backbone)is reference.native.EntryV10CtxHybridTransformer,'BACKBONE_TYPE')
        self.backbone=backbone
        for name,parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0]in REPRESENTATION_PARAMETER_ROOTS)
        device=backbone.entry_q_joint_in.weight.device
        self.readout=nn.Linear(self._spec['d_model'],self._spec['horizon_count']*WIDTH,device=device,dtype=torch.float32)
        for name,values,dtype in self._immutable_buffers():
            self.register_buffer(name,torch.tensor(values,dtype=dtype,device=device))
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.copy_(self.m5_horizon_path_initial_latent_bias.reshape(-1))
        self._require_binding()

    def _immutable_buffers(self):
        s=self._spec
        return (
            ('m5_horizon_path_model_sha256',list(bytes.fromhex(s['contract_sha256'])),torch.uint8),
            ('m5_horizon_path_horizon_minutes',s['horizon_minutes'],torch.int64),
            ('m5_horizon_path_fit_mean_atr',s['fit_mean_atr_float64'],torch.float64),
            ('m5_horizon_path_fit_rms_atr',s['fit_rms_atr_float64'],torch.float64),
            ('m5_horizon_path_train_known_counts',s['known_counts'],torch.int64),
            ('m5_horizon_path_head_weights',s['head_horizon_weights'],torch.float64),
            ('m5_horizon_path_nominal_batch_rows',[s['nominal_batch_rows']],torch.int64),
            ('m5_horizon_path_initial_latent_bias',s['factory_latent_bias_float32'],torch.float32),
            ('m5_horizon_path_initial_mean_atr',s['factory_decoded_mean_atr_float32'],torch.float32))

    def _require_binding(self):
        s=self._spec
        _need(s.get('contract_sha256')==reference._sha({k:v for k,v in s.items()if k!='contract_sha256'}),'MODEL_SPEC_HASH')
        body,binding=self.backbone,s['input_binding'];norm=body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
              and body.cfg.dynamic_m5_query_minutes is None and body.entry_execution_profile==binding['execution_profile']
              and body.cfg.d_model==s['d_model']and norm['contract_sha256']==binding['input_normalization_sha256']
              and norm['source_axes_sha256']==binding['source_axes_sha256']
              and norm['feature_provider_contract_sha256']==binding['feature_provider_contract_sha256']
              and all(getattr(body.cfg,key)==value for key,value in s['architecture'].items())
              and body.cfg.seq_len==s['backbone_geometry']['local']
              and all(getattr(body.cfg,tf.lower()+'_seq_len')==s['backbone_geometry'][tf]for tf in TIMEFRAMES),
              'BODY_IDENTITY')
        body.require_input_normalization_state();device=body.entry_q_joint_in.weight.device
        for name,values,dtype in self._immutable_buffers():
            actual=getattr(self,name);expected=torch.tensor(values,dtype=dtype,device=device)
            _need(actual.dtype==dtype and actual.device==device and torch.equal(actual,expected),'IMMUTABLE_BUFFER:'+name)
        initial=decode_latents(self.m5_horizon_path_initial_latent_bias[None])[0]
        _need(torch.equal(initial,self.m5_horizon_path_initial_mean_atr),'ACTUAL_DEVICE_F32_INITIAL_DECODE')
        _need(type(self.readout)is nn.Linear and self.readout.in_features==s['d_model']
              and self.readout.out_features==s['horizon_count']*WIDTH
              and all(p.requires_grad and p.dtype==torch.float32 and p.device==device
                      and bool(torch.isfinite(p).all())for p in self.readout.parameters()),'READOUT_BINDING')
        for name,parameter in body.named_parameters():
            _need(parameter.requires_grad==(name.split('.')[0]in REPRESENTATION_PARAMETER_ROOTS),'TRAINABLE_PARAMETER_MASK')

    def forward(self,**features):
        self._require_binding()
        _need(set(features)==reference.native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v,torch.Tensor)for v in features.values()),'FEATURE_KEYS')
        output=self.backbone(**features,research_representation_only=True,research_timeframe_representations=True)
        hidden=output['entry_q_timeframe_hidden']
        _need(hidden.dtype==torch.float32
              and hidden.shape==(features['seq_x'].shape[0],len(TIMEFRAMES),self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()),'HIDDEN_AXIS')
        latents=self.readout(hidden[:,0]).reshape(len(hidden),self._spec['horizon_count'],WIDTH)
        means=decode_latents(latents)
        return {MEAN_KEY:means,VALID_KEY:torch.ones_like(means,dtype=torch.bool)}


def build_model(*,input_normalization,input_binding,architecture,task_contract,
                target_certificate,fit_statistics,device):
    """Fresh full-native model only; no checkpoint, optimizer, IO or fit."""
    contract(input_normalization=input_normalization,input_binding=input_binding,architecture=architecture,
             task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics)
    backbone=reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding,architecture=architecture,device=device,return_backbone_only=True)
    return NativeM5HorizonPathMeanModel(backbone,input_normalization=input_normalization,input_binding=input_binding,
        architecture=architecture,task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics).to(device)


def masked_mse(prediction_atr,target_atr,target_known,fit_rms_atr,train_known_counts,*,
               fit_rows,nominal_batch_rows,head_horizon_weights):
    """Additive fixed-denominator masked mean loss; never normalize by present heads.

    The caller consumes every issue batch. loss=None forbids optimizer, scheduler
    and EMA updates for an all-UNKNOWN batch. Whole-population reports must first
    add returned SSE/count matrices, then divide by that evaluation cohort's
    own counts; frozen TRAIN RMS stays fixed. This optimizer objective is not
    the SCORE denominator, and batch means are not whole-population reports.
    """
    _need(isinstance(prediction_atr,torch.Tensor)and prediction_atr.dtype==torch.float32
          and prediction_atr.ndim==3 and prediction_atr.shape[0]>0 and prediction_atr.shape[1]>0
          and prediction_atr.shape[2]==WIDTH and isinstance(target_atr,torch.Tensor)
          and target_atr.dtype==torch.float64 and isinstance(target_known,torch.Tensor)
          and target_known.dtype==torch.bool and target_atr.shape==target_known.shape==prediction_atr.shape
          and target_atr.device==target_known.device==prediction_atr.device,'LOSS_AXES')
    shape=prediction_atr.shape[1:];device=prediction_atr.device
    _need(type(fit_rows)is int and fit_rows>0 and type(nominal_batch_rows)is int
          and nominal_batch_rows>0 and prediction_atr.shape[0]<=nominal_batch_rows,'LOSS_FIXED_BATCH_SCALE')
    for value,dtype,name in ((fit_rms_atr,torch.float64,'RMS'),(train_known_counts,torch.int64,'TRAIN_COUNTS'),
                             (head_horizon_weights,torch.float64,'HEAD_WEIGHTS')):
        _need(isinstance(value,torch.Tensor)and value.dtype==dtype and value.shape==shape
              and value.device==device and not value.requires_grad
              and bool(torch.isfinite(value).all())and bool((value>0).all()),'LOSS_FIXED_'+name)
    _need(bool((train_known_counts<=fit_rows).all()),'LOSS_TRAIN_COUNTS')
    for value,name in ((target_atr,'TARGET'),(prediction_atr,'PREDICTION')):
        for lo,hi in ((2,3),(5,6)):
            _need(bool((value[...,lo][target_known[...,lo]]>=0).all())
                  and bool((value[...,hi][target_known[...,hi]]>=0).all()),'LOSS_'+name+'_MAE_NONNEGATIVE')
            both=target_known[...,lo]&target_known[...,hi]
            _need(bool((value[...,hi][both]>=value[...,lo][both]).all()),'LOSS_'+name+'_MAE_ORDER')
    # UNKNOWN values are indexed out before any subtraction. Zero accumulator
    # slots carry zero loss; target arrays and their NaN semantics stay intact.
    predicted=prediction_atr[target_known];truth=target_atr[target_known]
    _need(bool(torch.isfinite(predicted).all())and bool(torch.isfinite(truth).all()),'LOSS_KNOWN_FINITE')
    residual=predicted.to(torch.float64)-truth
    residual_grid=torch.zeros_like(target_atr).masked_scatter(target_known,residual)
    count_matrix=target_known.sum(dim=0)
    _need(bool((count_matrix<=train_known_counts).all()),'LOSS_BATCH_EXCEEDS_TRAIN_COUNT')
    raw_sums=residual_grid.square().sum(dim=0)
    loss_sums=(residual_grid/fit_rms_atr).square().sum(dim=0)
    terms=(fit_rows/nominal_batch_rows)*head_horizon_weights*loss_sums/train_known_counts
    _need(bool(torch.isfinite(raw_sums).all())and bool(torch.isfinite(loss_sums).all())
          and bool(torch.isfinite(terms).all()),'LOSS_FINITE_SUMS')
    counts=tuple(tuple(row)for row in count_matrix.detach().cpu().tolist())
    supported=any(count for row in counts for count in row)
    return {'loss_sums':loss_sums,'raw_squared_sums':raw_sums,'known_counts':counts,
            'fixed_weighted_loss_terms':terms,'loss':terms.sum()if supported else None,
            'all_null_batch':not supported,'optimizer_step_allowed':supported}
