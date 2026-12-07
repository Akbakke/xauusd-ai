"""Opt-in full-native first-hit hazards and observed endpoint means.

Caller owns data, admission and updates. The loss is an observed-prefix proper
composite score, not a joint path law or a latent intrabar-risk likelihood.
"""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
from gx1.models import native_m5_low_adverse_mean_v1 as decoder

reference=decoder.reference
SCHEMA='gx1_native_m5_first_hit_opportunity_v1'
MODEL_FUNCTION='native_m5_first_hit_opportunity'
TIMEFRAMES=reference.TIMEFRAMES
REPRESENTATION_PARAMETER_ROOTS=reference.REPRESENTATION_PARAMETER_ROOTS
SIDES=('UP','DOWN')
MARKS=('lower','upper')
LOGIT_KEY='m5_first_hit_hazard_logits'
MARK_KEY='m5_first_hit_risk_mean_atr'
VALID_KEY='m5_first_hit_prediction_valid'


def _need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_FIRST_HIT_OPPORTUNITY_'+reason)


def _nested(value,shape,reason,*,integer=False,encoded=False):
    def valid(x,dims):
        if not dims:return type(x)is int if integer else type(x)in(int,float)and math.isfinite(x)
        return type(x)is list and len(x)==dims[0]and all(valid(v,dims[1:])for v in x)
    _need(valid(value,shape),reason)
    if encoded:
        with np.errstate(over='ignore',invalid='ignore'):cast=np.asarray(value,np.float32).astype(np.float64)
        _need(np.isfinite(cast).all()and cast.tolist()==value,reason+'_EXACT_F32')
    return copy.deepcopy(value)


def decode_latents(latents):
    """F32 [B,H,side,logit/a/b] -> (raw logits, ordered L/U means)."""
    _need(isinstance(latents,torch.Tensor)and latents.dtype==torch.float32
          and latents.ndim==4 and latents.shape[0]>0 and latents.shape[1]>0
          and latents.shape[2:]==(2,3)and bool(torch.isfinite(latents).all()),'LATENT_AXES')
    lower=latents[...,1]*latents[...,1]
    upper=lower+latents[...,2]*latents[...,2]
    marks=torch.stack((lower,upper),dim=-1)
    _need(bool(torch.isfinite(marks).all()),'FINITE_DECODE')
    return latents[...,0],marks


def contract(*,input_normalization,input_binding,architecture,task_contract,
             target_certificate,fit_statistics):
    """Validate sealed task/statistics before constructing the genuine encoder."""
    binding=reference.native.require_native_bar_input_binding(input_binding)
    norm=reference.normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile=reference.families.compile_technical_only_entry_execution_profile()
    expected={'name':profile['name'],'contract_sha256':profile['contract_sha256']}
    _need(binding['schema_version']=='gx1_native_m5_bar_direction_inputs_v1'
          and binding['execution_profile']==norm['execution_profile']==expected
          and binding['input_normalization_sha256']==norm['contract_sha256']
          and binding['source_axes_sha256']==norm['source_axes_sha256']
          and binding['feature_provider_contract_sha256']==norm['feature_provider_contract_sha256'],'PURE_XAU_INPUT_IDENTITY')
    task,cert,stats=targets.require_model_data(task_contract,target_certificate,fit_statistics)
    _need(task['model_function']==MODEL_FUNCTION,'TASK_MODEL_FUNCTION')
    lead=task['horizon_minutes'];h=len(lead)
    _need(type(lead)is list and h>0 and lead==list(range(5,5*h+1,5))
          and cert['horizon_minutes']==stats['horizon_minutes']==lead
          and task['side_order']==cert['side_order']==stats['side_order']==list(SIDES)
          and task['mark_order']==cert['mark_order']==stats['mark_order']==list(MARKS),'OUTPUT_AXES')
    rows,nominal=task['rows'],task['nominal_batch_rows'];pop=norm['fit_population']
    _need(type(rows)is int and rows>0 and type(nominal)is int and nominal>0
          and stats['rows']==rows and stats['nominal_batch_rows']==nominal
          and task['global_trajectory_denominator']==stats['global_trajectory_denominator']==2*rows
          and pop['cutoff_ns']==task['fit_cutoff_ns']and pop['issue_rows']==rows
          and pop['selected_issue_ns_sha256']==task['issue_ns_sha256']
          and pop['selected_source_rows_sha256']==task['source_rows_sha256'],'EXACT_FULL_TRAIN_POPULATION')
    keys={'dropout','multi_tf_num_layers','multi_tf_scale','specialist_num_layers',
          'specialist_fusion_scale','cross_family_fusion_scale'}
    _need(type(architecture)is dict and set(architecture)==keys,'ARCHITECTURE_KEYS')
    for key,value in architecture.items():
        _need((type(value)is int and value>0)if key.endswith('num_layers')else
              (type(value)in(int,float)and math.isfinite(value)
               and (0<=value<1 if key=='dropout'else value>0)),'ARCHITECTURE_VALUE')
    exposure=_nested(stats['hazard_exposure_counts'],(h,2),'EXPOSURE',integer=True)
    events=_nested(stats['event_counts'],(h,2),'EVENTS',integer=True)
    marks=_nested(stats['mark_counts'],(h,2),'MARK_COUNTS',integer=True)
    priors=_nested(stats['hazard_probability_float64'],(h,2),'HAZARD_PRIORS')
    means=_nested(stats['mark_mean_atr_float64'],(h,2,2),'MARK_MEANS')
    rms=_nested(stats['global_mark_rms_atr_float64'],(2,2),'GLOBAL_MARK_RMS')
    latent=_nested(stats['factory_latent_bias_float32'],(h,2,3),'FACTORY_LATENTS',encoded=True)
    decoded=_nested(stats['factory_decoded_mark_mean_atr_float32'],(h,2,2),'FACTORY_DECODED',encoded=True)
    _need(stats['status']=='QUALIFIED'and all(0<events[j][s]<exposure[j][s]<=rows
          and marks[j][s]==events[j][s]and 0<priors[j][s]<1
          and means[j][s][0]>=0 and means[j][s][1]>=means[j][s][0]
          for j in range(h)for s in range(2))and all(v>0 for row in rms for v in row),'QUALIFIED_FACTORY_SUPPORT')
    z=np.asarray(latent,np.float32);a=z[...,1]*z[...,1];b=a+z[...,2]*z[...,2]
    _need(np.stack((a,b),axis=-1).astype(np.float64).tolist()==decoded,'EXACT_F32_FACTORY_MARKS')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    value={'schema_version':SCHEMA,'model_function':MODEL_FUNCTION,'input_binding':copy.deepcopy(binding),
        'input_normalization_sha256':norm['contract_sha256'],'architecture':copy.deepcopy(architecture),
        'backbone_geometry':reference.native.native_bar_backbone_geometry(),
        'd_model':CtxModelConfig.__dataclass_fields__['d_model'].default,
        'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        'fit_statistics_sha256':stats['contract_sha256'],'target_contract_sha256':task['target_contract_sha256'],
        'source_target_contract_sha256':task['source_target_contract_sha256'],
        'source_target_certificate_sha256':task['source_target_certificate_sha256'],
        'horizon_minutes':copy.deepcopy(lead),'horizon_count':h,'side_order':list(SIDES),'mark_order':list(MARKS),
        'FIT_rows':rows,'fit_cutoff_ns':task['fit_cutoff_ns'],'FIT_issue_ns_sha256':task['issue_ns_sha256'],
        'FIT_source_rows_sha256':task['source_rows_sha256'],'nominal_batch_rows':nominal,
        'global_trajectory_denominator':2*rows,'hazard_exposure_counts':exposure,'event_counts':events,
        'mark_counts':marks,'hazard_probability_float64':priors,'mark_mean_atr_float64':means,
        'global_mark_rms_atr_float64':rms,'factory_latent_bias_float32':latent,
        'factory_decoded_mark_mean_atr_float32':decoded,
        'factory_exact_zero_mean_gaps':copy.deepcopy(stats['factory_exact_zero_mean_gaps']),
        'readout':'fresh_Linear_128_to_Hx2x3_logit_lower_latent_gap_latent',
        'representation':'unchanged_full_native_entry_q_timeframe_hidden[:,0]',
        'decode':'exact_F32_L=a*a_U=L+b*b_raw_hazard_logit',
        'loss':'(N_TRAIN/Bnom)*(observed_prefix_NLLsum+0.5*global_RMS_normalized_endpoint_SSE)/(2*N_TRAIN)',
        'mark_loss_probability_weight':False,'component_weights':'two_endpoint_average_and_fixed_TRAIN_scales_not_utility',
        'forecast_clock':'declared_weekly_OPEN_only_constructed_from_issue_and_lead_no_actual_future_mask',
        'CDF':'F64_cumulative_hazards_survival_mass_and_joint_endpoint_moments',
        'conditional_risk':'joint_moments/CDF_only_where_CDF_positive_else_NaN',
        'pooling':'sum_probabilities_and_joint_moments_before_ratio_never_average_conditional_ratios',
        'all_null_batch':'loss_None_consume_cursor_without_optimizer_scheduler_or_EMA_update',
        'new_own_INITIAL_required':True,'old_checkpoints_may_initialize_new_science':False,
        'comparability':'same_backbone_factory_route_new_head_shape_changes_RNG_draws_not_pure_loss_only_effect',
        'normalization':'unchanged_genuine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots':list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters':'frozen_excluded_from_optimizer_and_immutable_at_restore',
        'timeframes':list(TIMEFRAMES),'sides_are_mutually_exclusive':False,'joint_cross_side_path_probability':False,
        'unconditional_calibration_qualified':False,'censoring_independence_proven':False,
        'mark_means_are_latent_adverse_likelihood_intervals':False,'GC_external_macro_M1_inputs':False,
        'Entry_Exit_trade_authority':False,'training_admitted':False}
    return {**value,'contract_sha256':reference._sha(value)}


class NativeM5FirstHitOpportunityModel(reference.NativeConditionalDirectionModel):
    def __init__(self,backbone,*,input_normalization,input_binding,architecture,
                 task_contract,target_certificate,fit_statistics):
        nn.Module.__init__(self)
        self._spec=contract(input_normalization=input_normalization,input_binding=input_binding,
            architecture=architecture,task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics)
        _need(type(backbone)is reference.native.EntryV10CtxHybridTransformer,'BACKBONE_TYPE')
        self.backbone=backbone
        for name,parameter in backbone.named_parameters():
            parameter.requires_grad_(name.split('.')[0]in REPRESENTATION_PARAMETER_ROOTS)
        device=backbone.entry_q_joint_in.weight.device
        self.readout=nn.Linear(self._spec['d_model'],self._spec['horizon_count']*2*3,device=device,dtype=torch.float32)
        for name,values,dtype in self._immutable_buffers():self.register_buffer(name,torch.tensor(values,dtype=dtype,device=device))
        with torch.no_grad():
            self.readout.weight.zero_();self.readout.bias.copy_(self.first_hit_initial_latent_bias.reshape(-1))
        self._require_binding()

    def _immutable_buffers(self):
        s=self._spec
        return (('first_hit_model_sha256',list(bytes.fromhex(s['contract_sha256'])),torch.uint8),
            ('first_hit_horizon_minutes',s['horizon_minutes'],torch.int64),
            ('first_hit_train_exposure_counts',s['hazard_exposure_counts'],torch.int64),
            ('first_hit_train_event_counts',s['event_counts'],torch.int64),
            ('first_hit_train_mark_counts',s['mark_counts'],torch.int64),
            ('first_hit_global_mark_rms_atr',s['global_mark_rms_atr_float64'],torch.float64),
            ('first_hit_train_mark_mean_atr',s['mark_mean_atr_float64'],torch.float64),
            ('first_hit_nominal_batch_rows',[s['nominal_batch_rows']],torch.int64),
            ('first_hit_train_rows',[s['FIT_rows']],torch.int64),
            ('first_hit_initial_latent_bias',s['factory_latent_bias_float32'],torch.float32),
            ('first_hit_initial_mark_mean_atr',s['factory_decoded_mark_mean_atr_float32'],torch.float32))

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
              and all(getattr(body.cfg,tf.lower()+'_seq_len')==s['backbone_geometry'][tf]for tf in TIMEFRAMES),'BODY_IDENTITY')
        body.require_input_normalization_state();device=body.entry_q_joint_in.weight.device
        for name,values,dtype in self._immutable_buffers():
            actual=getattr(self,name);expected=torch.tensor(values,dtype=dtype,device=device)
            _need(actual.dtype==dtype and actual.device==device and torch.equal(actual,expected),'IMMUTABLE_BUFFER:'+name)
        _,initial=decode_latents(self.first_hit_initial_latent_bias[None])
        _need(torch.equal(initial[0],self.first_hit_initial_mark_mean_atr),'ACTUAL_DEVICE_F32_INITIAL_DECODE')
        _need(type(self.readout)is nn.Linear and self.readout.in_features==s['d_model']and self.readout.out_features==s['horizon_count']*2*3
              and all(p.requires_grad and p.dtype==torch.float32 and p.device==device and bool(torch.isfinite(p).all())for p in self.readout.parameters()),'READOUT_BINDING')
        for name,parameter in body.named_parameters():_need(parameter.requires_grad==(name.split('.')[0]in REPRESENTATION_PARAMETER_ROOTS),'TRAINABLE_PARAMETER_MASK')

    def forward(self,**features):
        self._require_binding()
        _need(set(features)==reference.native._native_bar_feature_keys(self._spec['input_binding'])
              and all(isinstance(v,torch.Tensor)for v in features.values()),'FEATURE_KEYS')
        output=self.backbone(**features,research_representation_only=True,research_timeframe_representations=True)
        hidden=output['entry_q_timeframe_hidden']
        _need(hidden.dtype==torch.float32 and hidden.shape==(features['seq_x'].shape[0],len(TIMEFRAMES),self._spec['d_model'])
              and bool(torch.isfinite(hidden).all()),'HIDDEN_AXIS')
        raw=self.readout(hidden[:,0]).reshape(len(hidden),self._spec['horizon_count'],2,3)
        logits,marks=decode_latents(raw)
        return {LOGIT_KEY:logits,MARK_KEY:marks,VALID_KEY:torch.ones_like(logits,dtype=torch.bool)}

    def summaries_at_issue(self,output,*,issue_ns):
        self._require_binding()
        _need(set(output)=={LOGIT_KEY,MARK_KEY,VALID_KEY}and bool(output[VALID_KEY].all()),'OUTPUT_BINDING')
        return forecast_at_issue(output[LOGIT_KEY],output[MARK_KEY],issue_ns=issue_ns,horizon_minutes=self._spec['horizon_minutes'])


def build_model(*,input_normalization,input_binding,architecture,task_contract,target_certificate,fit_statistics,device):
    contract(input_normalization=input_normalization,input_binding=input_binding,architecture=architecture,
             task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics)
    backbone=reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding,architecture=architecture,device=device,return_backbone_only=True)
    return NativeM5FirstHitOpportunityModel(backbone,input_normalization=input_normalization,input_binding=input_binding,
        architecture=architecture,task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics).to(device)


def _forecast_axes(logits,marks,declared_open):
    _need(isinstance(logits,torch.Tensor)and logits.dtype==torch.float32 and logits.ndim==3
          and logits.shape[0]>0 and logits.shape[1]>0 and logits.shape[2]==2
          and isinstance(marks,torch.Tensor)and marks.dtype==torch.float32 and marks.shape==(*logits.shape,2)
          and marks.device==logits.device and isinstance(declared_open,torch.Tensor)and declared_open.dtype==torch.bool
          and declared_open.shape==logits.shape[:2]and declared_open.device==logits.device,'FORECAST_AXES')


def forecast_summaries(raw_logits,mark_means,declared_open):
    """Pure F64 math kernel; production uses forecast_at_issue for its clock."""
    _forecast_axes(raw_logits,mark_means,declared_open);opened=declared_open[...,None].expand_as(raw_logits)
    _need(bool(torch.isfinite(raw_logits[opened]).all())and bool(torch.isfinite(mark_means[opened]).all())
          and bool((mark_means[opened]>=0).all())and bool((mark_means[...,1][opened]>=mark_means[...,0][opened]).all()),'OPEN_FORECAST_FINITE_ORDER')
    z=torch.where(opened,raw_logits,torch.zeros_like(raw_logits)).to(torch.float64)
    log_step=torch.where(opened,-F.softplus(z),torch.zeros_like(z));log_survival=log_step.cumsum(dim=1)
    previous=torch.cat((torch.zeros_like(log_survival[:,:1]),log_survival[:,:-1]),dim=1)
    mass=torch.where(opened,torch.exp(previous-F.softplus(-z)),torch.zeros_like(z))
    cdf=-torch.expm1(log_survival)
    safe_marks=torch.where(opened[...,None],mark_means,torch.zeros_like(mark_means)).to(torch.float64)
    moments=(mass[...,None]*safe_marks).cumsum(dim=1)
    conditional=torch.full_like(moments,float('nan'));positive=cdf>0
    conditional[positive]=moments[positive]/cdf[positive].unsqueeze(-1)
    return {'event_mass':mass,'survival_probability':torch.exp(log_survival),'cumulative_event_probability':cdf,
        'joint_risk_bound_moments':moments,'conditional_risk_bound_means':conditional,
        'conditional_risk_defined':positive,'declared_open':declared_open}


def forecast_at_issue(raw_logits,mark_means,*,issue_ns,horizon_minutes):
    """At-issue public route: its OPEN clock is derived internally, never observed."""
    if isinstance(issue_ns,torch.Tensor):
        _need(issue_ns.dtype==torch.int64 and issue_ns.ndim==1,'ISSUE_AXIS');axis=issue_ns.detach().cpu().numpy()
    else:
        _need(isinstance(issue_ns,np.ndarray)and issue_ns.dtype==np.int64 and issue_ns.ndim==1,'ISSUE_AXIS');axis=issue_ns
    _need(len(axis)==raw_logits.shape[0]and list(horizon_minutes)==list(range(5,5*raw_logits.shape[1]+1,5)),'ISSUE_LEAD_AXIS')
    opened=torch.as_tensor(targets.declared_open_mask(axis,horizon_minutes),dtype=torch.bool,device=raw_logits.device)
    return forecast_summaries(raw_logits,mark_means,opened)


def pool_forecast_summaries(cumulative_event_probability,joint_risk_bound_moments):
    """Equal-row pool: sum probabilities and joint moments before any ratio."""
    cdf,moments=cumulative_event_probability,joint_risk_bound_moments
    _need(isinstance(cdf,torch.Tensor)and cdf.dtype==torch.float64 and cdf.ndim==3 and cdf.shape[0]>0
          and cdf.shape[-1]==2 and isinstance(moments,torch.Tensor)and moments.dtype==torch.float64
          and moments.shape==(*cdf.shape,2)and moments.device==cdf.device and bool(torch.isfinite(cdf).all())
          and bool(((cdf>=0)&(cdf<=1)).all())and bool(torch.isfinite(moments).all())
          and bool((moments>=0).all())and bool((moments[...,1]>=moments[...,0]).all())
          and bool((moments[cdf==0]==0).all()),'POOLED_MOMENT_AXES')
    prob=cdf.sum(dim=0);joint=moments.sum(dim=0);conditional=torch.full_like(joint,float('nan'));positive=prob>0
    conditional[positive]=joint[positive]/prob[positive].unsqueeze(-1)
    return {'pool_rows':cdf.shape[0],'mean_cumulative_event_probability':prob/cdf.shape[0],
        'mean_joint_risk_bound_moments':joint/cdf.shape[0],'conditional_risk_bound_means':conditional,
        'conditional_risk_defined':positive,'event_probability_sum':prob}


def observed_prefix_loss(logits,mark_means,compact_batch,stats,declared_open):
    """Fixed all-issue objective; only observed risk/event cells enter arithmetic.

    Stable softplus(sign-flipped logits) equals softplus(z)-event*z. Endpoint
    loss uses TRUE events only, never a predicted-probability weight. A None
    loss requires the caller to consume its cursor without any optimizer,
    scheduler or EMA update. Returned sums/counts precede any evaluation mean.
    """
    _forecast_axes(logits,mark_means,declared_open);device=logits.device;B,H,_=logits.shape
    _need(type(stats)is dict and stats.get('contract_sha256')==reference._sha({k:v for k,v in stats.items()if k!='contract_sha256'})
          and stats['status']=='QUALIFIED','LOSS_STATS_SEAL')
    rows,nominal=stats['rows'],stats['nominal_batch_rows']
    _need(type(rows)is int and rows>0 and type(nominal)is int and nominal>0 and B<=nominal
          and stats['global_trajectory_denominator']==2*rows and stats['horizon_minutes']==list(range(5,5*H+1,5))
          and stats['side_order']==list(SIDES)and stats['mark_order']==list(MARKS),'LOSS_FIXED_POPULATION')
    rms=torch.as_tensor(stats['global_mark_rms_atr_float64'],dtype=torch.float64,device=device)
    train_exposure=torch.as_tensor(stats['hazard_exposure_counts'],dtype=torch.int64,device=device)
    train_events=torch.as_tensor(stats['event_counts'],dtype=torch.int64,device=device)
    _need(rms.shape==(2,2)and bool(torch.isfinite(rms).all())and bool((rms>0).all())
          and train_exposure.shape==train_events.shape==(H,2)and bool(((train_events>0)&(train_events<train_exposure)&(train_exposure<=rows)).all()),'LOSS_TRAIN_SUPPORT')
    end,event,truth=(compact_batch[k]for k in('risk_end_lead','event_lead','risk_mark_atr'))
    _need(all(isinstance(x,torch.Tensor)and x.device==device for x in(end,event,truth))
          and end.dtype==event.dtype==torch.int16 and end.shape==event.shape==(B,2)
          and truth.dtype==torch.float64 and truth.shape==(B,2,2)
          and not any(x.requires_grad for x in(end,event,truth))
          and bool(((end>=0)&(end<=H)&(event>=0)&(event<=end)&((event==0)|(event==end))).all()),'COMPACT_LOSS_LABELS')
    lead=torch.arange(1,H+1,dtype=torch.int16,device=device)[None,:,None]
    observed=declared_open[...,None]&(lead<=end[:,None,:]);is_event=(lead==event[:,None,:])&(event[:,None,:]>0)
    _need(not bool((is_event&~observed).any()),'EVENT_REQUIRES_OPEN_RISK_CELL')
    selected=logits[observed].to(torch.float64);labels=is_event[observed]
    _need(bool(torch.isfinite(selected).all()),'OBSERVED_HAZARD_FINITE')
    nll_grid=torch.zeros_like(logits,dtype=torch.float64).masked_scatter(observed,F.softplus(torch.where(labels,-selected,selected)))
    hits=event>0;rr,ss=torch.nonzero(hits,as_tuple=True);jj=event[rr,ss].to(torch.int64)-1
    prediction=mark_means[rr,jj,ss];target=truth[rr,ss]
    _need(bool(torch.isnan(truth[~hits]).all())and bool(torch.isfinite(target).all())and bool(torch.isfinite(prediction).all())
          and bool((target>=0).all())and bool((prediction>=0).all())
          and bool((target[:,1]>=target[:,0]).all())and bool((prediction[:,1]>=prediction[:,0]).all()),'TRUE_EVENT_MARK_FINITE_ORDER')
    residual=prediction.to(torch.float64)-target
    grid=torch.zeros_like(truth).masked_scatter(hits[...,None].expand_as(truth),residual)
    raw=grid.square().sum(dim=0);normalized=(grid/rms).square().sum(dim=0)
    exposure=observed.sum(dim=0);events=is_event.sum(dim=0)
    _need(bool((exposure<=train_exposure).all())and bool((events<=train_events).all()),'BATCH_EXCEEDS_TRAIN_SUPPORT')
    nll=nll_grid.sum(dim=0);numerator=nll.sum()+0.5*normalized.sum();factor=(rows/nominal)/(2*rows)
    _need(bool(torch.isfinite(numerator)),'FINITE_LOSS')
    supported=bool(observed.any())
    return {'loss':factor*numerator if supported else None,'all_null_batch':not supported,'optimizer_step_allowed':supported,
        'observed_prefix_NLL_sums':nll,'hazard_exposure_counts':exposure,'event_counts':events,
        'mark_counts':events,'raw_mark_squared_sums':raw,'normalized_mark_squared_sums':normalized,
        'batch_numerator':numerator,'fixed_all_issue_loss_scale':factor,'global_trajectory_denominator':2*rows,
        'predicted_probability_weight_on_mark_loss':False}


# Separate conditional first-side function; no changes to the hazard/mark model.
FIRST_SIDE_SCHEMA='gx1_native_m5_first_side_conditional_v1'
FIRST_SIDE_MODEL_FUNCTION=targets.FIRST_SIDE_MODEL_FUNCTION
FIRST_SIDE_LOGIT_KEY='m5_first_side_UP_logits'
FIRST_SIDE_VALID_KEY='m5_first_side_prediction_valid'


def first_side_contract(*,input_normalization,input_binding,architecture,task_contract,target_certificate,fit_statistics):
    binding=reference.native.require_native_bar_input_binding(input_binding)
    norm=reference.normalization.require_native_m5_input_normalization_contract(input_normalization)
    profile=reference.families.compile_technical_only_entry_execution_profile()
    expected={'name':profile['name'],'contract_sha256':profile['contract_sha256']}
    _need(binding['schema_version']=='gx1_native_m5_bar_direction_inputs_v1'
        and binding['execution_profile']==norm['execution_profile']==expected
        and binding['input_normalization_sha256']==norm['contract_sha256']
        and binding['source_axes_sha256']==norm['source_axes_sha256']
        and binding['feature_provider_contract_sha256']==norm['feature_provider_contract_sha256'],'FIRST_SIDE_PURE_XAU_INPUT_IDENTITY')
    task,cert,stats=targets.require_first_side_model_data(task_contract,target_certificate,fit_statistics)
    pop=norm['fit_population'];n=task['rows']
    _need(task['model_function']==FIRST_SIDE_MODEL_FUNCTION and task['horizon_minutes']==targets.FIRST_SIDE_HORIZONS
        and type(n)is int and n>0 and type(task['nominal_batch_rows'])is int and task['nominal_batch_rows']==96
        and pop['cutoff_ns']==task['fit_cutoff_ns']and pop['issue_rows']==n
        and pop['selected_issue_ns_sha256']==task['issue_ns_sha256']
        and pop['selected_source_rows_sha256']==task['source_rows_sha256'],'FIRST_SIDE_EXACT_FULL_TRAIN_POPULATION')
    keys={'dropout','multi_tf_num_layers','multi_tf_scale','specialist_num_layers','specialist_fusion_scale','cross_family_fusion_scale'}
    _need(type(architecture)is dict and set(architecture)==keys,'FIRST_SIDE_ARCHITECTURE_KEYS')
    for key,value in architecture.items():
        _need((type(value)is int and value>0)if key.endswith('num_layers')else
            (type(value)in(int,float)and math.isfinite(value)and(0<=value<1 if key=='dropout'else value>0)),'FIRST_SIDE_ARCHITECTURE_VALUE')
    logits=_nested(stats['factory_logits_float32'],(48,),'FIRST_SIDE_FACTORY_LOGITS',encoded=True)
    known=_nested(stats['known_counts'],(48,),'FIRST_SIDE_KNOWN_COUNTS',integer=True)
    up=_nested(stats['UP_counts'],(48,),'FIRST_SIDE_UP_COUNTS',integer=True)
    down=_nested(stats['DOWN_counts'],(48,),'FIRST_SIDE_DOWN_COUNTS',integer=True)
    priors=_nested(stats['probability_UP_float64'],(48,),'FIRST_SIDE_PRIORS')
    total=stats['global_known_first_cells']
    _need(type(total)is int and total==sum(known)>0 and all(0<up[j]<known[j]<=n and known[j]==up[j]+down[j]
        and priors[j]==up[j]/known[j]for j in range(48)),'FIRST_SIDE_QUALIFIED_SUPPORT')
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig
    value={'schema_version':FIRST_SIDE_SCHEMA,'model_function':FIRST_SIDE_MODEL_FUNCTION,'input_binding':copy.deepcopy(binding),
        'input_normalization_sha256':norm['contract_sha256'],'architecture':copy.deepcopy(architecture),
        'backbone_geometry':reference.native.native_bar_backbone_geometry(),'d_model':CtxModelConfig.__dataclass_fields__['d_model'].default,
        'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        'fit_statistics_sha256':stats['contract_sha256'],'ledger_task_sha256':task['ledger_task']['contract_sha256'],
        'ledger_certificate_sha256':task['ledger_certificate']['contract_sha256'],
        'horizon_minutes':copy.deepcopy(task['horizon_minutes']),'horizon_count':48,'FIT_rows':n,
        'fit_cutoff_ns':task['fit_cutoff_ns'],'FIT_issue_ns_sha256':task['issue_ns_sha256'],
        'FIT_source_rows_sha256':task['source_rows_sha256'],'nominal_batch_rows':96,
        'known_counts':known,'UP_counts':up,'DOWN_counts':down,'global_known_first_cells':total,
        'probability_UP_float64':priors,'factory_logits_float32':logits,'supervision_headers':copy.deepcopy(stats['supervision_headers']),
        'meaning':task['meaning'],'readout':'fresh_Linear_128_to_48_first_UP_conditional_logits',
        'representation':'unchanged_full_native_entry_q_timeframe_hidden[:,0]',
        'loss':'(N_TRAIN/Bnom)*masked_F64_BCE_sum/fixed_TRAIN_known_first_cells',
        'horizon_class_or_utility_weights':False,'all_identified_first_side_including_later_BOTH':True,
        'risk_or_MAE_filter':False,'known_no_hit_is_FLAT':False,'unconditional_first_UP_probability':False,
        'cross_side_independence_assumed':False,'future_target_metadata_as_model_input':False,
        'all_null_batch':'loss_None_consume_cursor_without_optimizer_scheduler_or_EMA_update',
        'new_own_INITIAL_required':True,'old_checkpoints_may_initialize_new_science':False,
        'comparability':'same_backbone_factory_route_new_head_shape_changes_RNG_draws_not_pure_loss_only_effect',
        'normalization':'unchanged_genuine_provider_features_normalized_once_inside_existing_backbone',
        'trainable_backbone_parameter_roots':list(REPRESENTATION_PARAMETER_ROOTS),
        'unused_backbone_parameters':'frozen_excluded_from_optimizer_and_immutable_at_restore','timeframes':list(TIMEFRAMES),
        'GC_external_macro_M1_inputs':False,'Entry_Exit_trade_authority':False,'training_admitted':False}
    return {**value,'contract_sha256':reference._sha(value)}


class NativeM5FirstSideConditionalModel(reference.NativeConditionalDirectionModel):
    """Reuse native membership/strict restore; train only its full representation and new head."""
    def __init__(self,backbone,*,input_normalization,input_binding,architecture,task_contract,target_certificate,fit_statistics):
        nn.Module.__init__(self)
        self._spec=first_side_contract(input_normalization=input_normalization,input_binding=input_binding,architecture=architecture,
            task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics)
        _need(type(backbone)is reference.native.EntryV10CtxHybridTransformer,'FIRST_SIDE_BACKBONE_TYPE')
        self.backbone=backbone
        for name,parameter in backbone.named_parameters():parameter.requires_grad_(name.split('.')[0]in REPRESENTATION_PARAMETER_ROOTS)
        device=backbone.entry_q_joint_in.weight.device
        self.readout=nn.Linear(self._spec['d_model'],48,device=device,dtype=torch.float32)
        for name,values,dtype in self._immutable_buffers():self.register_buffer(name,torch.tensor(values,dtype=dtype,device=device))
        with torch.no_grad():
            self.readout.weight.zero_();self.readout.bias.copy_(self.first_side_initial_logits)
        self._require_binding()

    def _immutable_buffers(self):
        s=self._spec
        return(('first_side_model_sha256',list(bytes.fromhex(s['contract_sha256'])),torch.uint8),
            ('first_side_horizon_minutes',s['horizon_minutes'],torch.int64),
            ('first_side_train_known_counts',s['known_counts'],torch.int64),('first_side_train_UP_counts',s['UP_counts'],torch.int64),
            ('first_side_train_DOWN_counts',s['DOWN_counts'],torch.int64),
            ('first_side_global_known_cells',[s['global_known_first_cells']],torch.int64),
            ('first_side_train_rows',[s['FIT_rows']],torch.int64),('first_side_nominal_batch_rows',[96],torch.int64),
            ('first_side_initial_logits',s['factory_logits_float32'],torch.float32))

    def _require_binding(self):
        s=self._spec
        _need(s.get('contract_sha256')==reference._sha({k:v for k,v in s.items()if k!='contract_sha256'}),'FIRST_SIDE_MODEL_SPEC_HASH')
        body,binding=self.backbone,s['input_binding'];norm=body._input_normalization_contract
        _need(body.gc_mtf_history is None and body._native_bar_direction_only is True
            and body.cfg.dynamic_m5_query_minutes is None and body.entry_execution_profile==binding['execution_profile']
            and body.cfg.d_model==s['d_model']and norm['contract_sha256']==binding['input_normalization_sha256']
            and norm['source_axes_sha256']==binding['source_axes_sha256']
            and norm['feature_provider_contract_sha256']==binding['feature_provider_contract_sha256']
            and all(getattr(body.cfg,key)==value for key,value in s['architecture'].items())
            and body.cfg.seq_len==s['backbone_geometry']['local']
            and all(getattr(body.cfg,tf.lower()+'_seq_len')==s['backbone_geometry'][tf]for tf in TIMEFRAMES),'FIRST_SIDE_BODY_IDENTITY')
        body.require_input_normalization_state();device=body.entry_q_joint_in.weight.device
        for name,values,dtype in self._immutable_buffers():
            actual=getattr(self,name);expected=torch.tensor(values,dtype=dtype,device=device)
            _need(actual.dtype==dtype and actual.device==device and torch.equal(actual,expected),'FIRST_SIDE_IMMUTABLE_BUFFER:'+name)
        _need(type(self.readout)is nn.Linear and self.readout.in_features==s['d_model']and self.readout.out_features==48
            and all(p.requires_grad and p.dtype==torch.float32 and p.device==device and bool(torch.isfinite(p).all())for p in self.readout.parameters()),
            'FIRST_SIDE_READOUT_BINDING')
        for name,parameter in body.named_parameters():
            _need(parameter.requires_grad==(name.split('.')[0]in REPRESENTATION_PARAMETER_ROOTS),'FIRST_SIDE_TRAINABLE_PARAMETER_MASK')

    def forward(self,**features):
        self._require_binding()
        _need(set(features)==reference.native._native_bar_feature_keys(self._spec['input_binding'])
            and all(isinstance(v,torch.Tensor)for v in features.values()),'FIRST_SIDE_FEATURE_KEYS')
        output=self.backbone(**features,research_representation_only=True,research_timeframe_representations=True)
        hidden=output['entry_q_timeframe_hidden']
        _need(hidden.dtype==torch.float32 and hidden.shape==(features['seq_x'].shape[0],len(TIMEFRAMES),self._spec['d_model'])
            and bool(torch.isfinite(hidden).all()),'FIRST_SIDE_HIDDEN_AXIS')
        logits=self.readout(hidden[:,0]);_need(bool(torch.isfinite(logits).all()),'FIRST_SIDE_FINITE_LOGITS')
        return {FIRST_SIDE_LOGIT_KEY:logits,FIRST_SIDE_VALID_KEY:torch.ones_like(logits,dtype=torch.bool)}


def build_first_side_model(*,input_normalization,input_binding,architecture,task_contract,target_certificate,fit_statistics,device):
    first_side_contract(input_normalization=input_normalization,input_binding=input_binding,architecture=architecture,
        task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics)
    backbone=reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding,architecture=architecture,device=device,return_backbone_only=True)
    return NativeM5FirstSideConditionalModel(backbone,input_normalization=input_normalization,input_binding=input_binding,
        architecture=architecture,task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics).to(device)


def first_side_loss(logits,positive,known,statistics):
    """Gather known cells before BCE; fixed full-TRAIN M and nominal batch scale."""
    stats=targets._sealed(statistics,'FIRST_SIDE_LOSS_STATISTICS_SEAL')
    n,nominal,total=(stats[k]for k in('rows','nominal_batch_rows','global_known_first_cells'))
    _need(stats['schema_version']==targets.FIRST_SIDE_SCHEMA+'_FIT_statistics'and stats['status']=='QUALIFIED'
        and stats['horizon_minutes']==targets.FIRST_SIDE_HORIZONS
        and type(n)is int and n>0 and type(nominal)is int and nominal==96
        and type(total)is int and total==sum(stats['known_counts'])>0
        and stats['horizon_class_or_utility_weights']is False,'FIRST_SIDE_LOSS_FIXED_POPULATION')
    _need(isinstance(logits,torch.Tensor)and logits.dtype==torch.float32 and logits.ndim==2
        and 0<logits.shape[0]<=nominal and logits.shape[1]==48
        and all(isinstance(v,torch.Tensor)and v.device==logits.device and v.dtype==torch.bool
            and v.shape==logits.shape and not v.requires_grad for v in(positive,known)),'FIRST_SIDE_LOSS_AXES')
    _need(not bool((positive&~known).any()),'FIRST_SIDE_UNKNOWN_LABEL_SENTINEL')
    known_counts=known.sum(dim=0);up_counts=(positive&known).sum(dim=0);down_counts=(~positive&known).sum(dim=0)
    for observed,key in((known_counts,'known_counts'),(up_counts,'UP_counts'),(down_counts,'DOWN_counts')):
        train=torch.as_tensor(stats[key],device=logits.device,dtype=torch.int64)
        _need(train.shape==(48,)and bool((train>0).all())and bool((observed<=train).all()),'FIRST_SIDE_LOSS_TRAIN_SUPPORT')
    selected=logits[known].to(torch.float64);_need(bool(torch.isfinite(selected).all()),'FIRST_SIDE_KNOWN_LOGITS_FINITE')
    values=F.softplus(torch.where(positive[known],-selected,selected))
    grid=torch.zeros_like(logits,dtype=torch.float64).masked_scatter(known,values)
    sums=grid.sum(dim=0);numerator=sums.sum();factor=(n/nominal)/total;supported=bool(known.any())
    _need(bool(torch.isfinite(numerator)),'FIRST_SIDE_FINITE_LOSS')
    return {'loss':factor*numerator if supported else None,'all_null_batch':not supported,'optimizer_step_allowed':supported,
        'first_side_NLL_sums':sums,'known_counts':known_counts,'UP_counts':up_counts,'DOWN_counts':down_counts,
        'batch_numerator':numerator,'fixed_all_issue_loss_scale':factor,'global_known_first_cells':total,
        'horizon_class_or_utility_weights':False}
