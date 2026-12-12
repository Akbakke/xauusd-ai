"""Additive price-fact proper scores; no IO, fits, model construction or admission."""
from __future__ import annotations
from contextlib import nullcontext
import hashlib
import json
import numpy as np
import torch
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts import market_state_ta_integrated_objective_v1 as base

MODEL_FUNCTION='native_m5_price_fact_full_day'
SCHEMA='gx1_native_m5_price_fact_full_day_v1_objective'
PRICE_FACT_OUTPUT_KEYS=('net_price_mean_bps','net_price_nonzero_logit','net_price_up_logit')
BASE_OUTPUT_KEYS=frozenset(base._JOINT_STATE_PATH_OUTPUTS)|frozenset(base.DIRECTION_PATH_LOGIT_KEYS)
ALL_OUTPUT_KEYS=BASE_OUTPUT_KEYS|frozenset(PRICE_FACT_OUTPUT_KEYS)
WIDTH=len(targets.PRICE_FACT_HORIZONS)


def need(ok,reason):
    if not bool(ok):raise ValueError('PRICE_FACT_OBJECTIVE_'+reason)


def seal(value):
    return {**value,'contract_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}


def price_fact_objective_contract(*,base_full_day_model_contract,price_fact_task_contract,price_fact_fit_statistics):
    model=base_full_day_model_contract
    task=targets.require_price_fact_task(price_fact_task_contract)
    need(type(model)is dict and model.get('contract_sha256')==seal({k:v for k,v in model.items()if k!='contract_sha256'})['contract_sha256']
         and model.get('model_function')=='native_m5_direction_full_day'
         and model.get('raw_scalar_outputs')==6386 and model.get('contract_sha256')==task['base_model_contract_sha256'],'BASE_6386_IDENTITY')
    need(model['direction_path_task_contract']['contract_sha256']==task['base_full_day_task_contract_sha256'],'BASE_TASK_IDENTITY')
    stats=targets.require_price_fact_statistics(price_fact_fit_statistics,price_fact_task_contract=task,
        base_full_day_fit_statistics=model['direction_path_fit_statistics'])
    return seal({'schema_version':SCHEMA,'model_function':MODEL_FUNCTION,
        'base_model_contract_sha256':model['contract_sha256'],
        'base_objective_contract_sha256':model['objective_contract_sha256'],
        'price_fact_task_contract_sha256':task['contract_sha256'],
        'price_fact_fit_statistics_sha256':stats['contract_sha256'],
        'output_keys':list(PRICE_FACT_OUTPUT_KEYS),'raw_scalar_outputs':6386+3*WIDTH,
        'horizon_minutes':list(targets.PRICE_FACT_HORIZONS),'class_order':['DOWN','NEUTRAL','UP'],
        'probability_law':['c*(1-u)','1-c','c*u'],
        'mean_unit':'bps_of_known_issue_close','continuous_score':'F64_known_squared_residual_over_frozen_own_TRAIN_RMS_squared',
        'categorical_score':'one_known_ternary_NLL_not_two_binary_observations',
        'numerator':'unchanged_base_full_day_numerator_plus_price_normalized_SSE_plus_ternary_NLL',
        'denominator':'frozen_base_full_day_TRAIN_M_plus_two_per_known_pricepoint',
        'batch_loss':'(TRAIN_rows/96)*unaveraged_numerator/frozen_new_TRAIN_M_including_tail',
        'base_full_day_global_TRAIN_M':stats['base_full_day_global_TRAIN_M'],'global_TRAIN_M':stats['global_TRAIN_M'],
        'net_zero_is_market_FLAT':False,'unconfirmed_FSM_is_price_mask':False,
        'future_masks_as_forward_inputs':False,'global_joint_path_law_claimed':False,
        'overlapping_targets_are_independent':False,'task_class_horizon_utility_weights':False,'training_admitted':False})


def _outputs(model_output):
    need(type(model_output)is dict and set(model_output)==set(PRICE_FACT_OUTPUT_KEYS),'EXACT_THREE_OUTPUTS')
    values=[model_output[k]for k in PRICE_FACT_OUTPUT_KEYS];first=values[0]
    need(isinstance(first,torch.Tensor)and first.ndim==2 and first.shape[0]>0
         and first.shape[1]==WIDTH and first.dtype in(torch.float32,torch.float64),'OUTPUT_SHAPE')
    for value in values:
        need(isinstance(value,torch.Tensor)and value.shape==first.shape and value.dtype==first.dtype
             and value.device==first.device and bool(torch.isfinite(value).all()),'FINITE_OUTPUT_STORAGE')
    return values


def price_fact_log_probabilities(*,model_output):
    _,c,u=(value.to(torch.float64)for value in _outputs(model_output));f=torch.nn.functional.logsigmoid
    return torch.stack((f(c)+f(-u),f(-c),f(c)+f(u)),dim=-1)


def price_fact_loss_sums(*,model_output,price_truth,fit_rms_bps,fold_upper_ns):
    """UNKNOWN is indexed out before arithmetic; exact zero has no UP gradient."""
    mean,c,u=_outputs(model_output);n=len(mean);device=mean.device
    truth=targets.require_price_fact_truth(price_truth,fold_upper_ns=fold_upper_ns)
    need(len(truth['issue_ns'])==n,'TRUTH_OUTPUT_ROWS')
    need(isinstance(fit_rms_bps,torch.Tensor)and fit_rms_bps.dtype==torch.float64
         and fit_rms_bps.shape==(WIDTH,)and fit_rms_bps.device==device and not fit_rms_bps.requires_grad
         and bool(torch.isfinite(fit_rms_bps).all())and bool((fit_rms_bps>0).all()),'FROZEN_F64_RMS')
    known=torch.as_tensor(truth['net_price_known'],device=device)
    target=torch.as_tensor(truth['net_change_bps'],device=device)
    zero=sum(value.reshape(-1)[:0].sum().to(torch.float64)for value in(mean,c,u))
    residual=torch.zeros_like(target).masked_scatter(known,mean[known].to(torch.float64)-target[known])
    raw_squared=residual.square().sum(dim=0);normalized=(residual/fit_rms_bps).square().sum(dim=0)
    # Select first: NaN placeholders never determine a fabricated class.
    y=target[known];zc=c[known].to(torch.float64);zu=u[known].to(torch.float64)
    nonzero=y!=0;up=y>0
    categorical=torch.nn.functional.softplus(torch.where(nonzero,-zc,zc))
    categorical=categorical+torch.where(nonzero,torch.nn.functional.softplus(torch.where(up,-zu,zu)),torch.zeros_like(zu))
    counts=known.sum(dim=0);price_count=int(counts.sum())
    mse_sum=normalized.sum()+zero;ternary_sum=categorical.sum()+zero
    numerator=mse_sum+ternary_sum
    need(bool(torch.isfinite(numerator)),'FINITE_NUMERATOR')
    return {'numerator':numerator,'price_MSE_sum':mse_sum,'price_ternary_NLL_sum':ternary_sum,
        'raw_squared_sums':raw_squared,'normalized_squared_sums':normalized,'known_counts':counts,
        'known_price_points':price_count,'observed_denominator':2*price_count,'zero_loss_anchor':zero}


def price_fact_loss(*,model_output,price_truth,price_fact_task_contract,price_fact_fit_statistics,
                    base_loss_kwargs,train_M,fit_rows,nominal_batch_rows=96,auxiliary_loss_weight=1.0):
    """Use raw numerators with the original frozen TRAIN scale in both methods."""
    need(type(auxiliary_loss_weight) is float and auxiliary_loss_weight in (0.0, 1.0),
         'EXACT_AUXILIARY_LOSS_WEIGHT')
    need(type(model_output)is dict and set(model_output)==ALL_OUTPUT_KEYS,'ALL_7250_OUTPUTS')
    task=targets.require_price_fact_task(price_fact_task_contract)
    need(type(base_loss_kwargs)is dict and 'model_output'not in base_loss_kwargs,'BASE_LOSS_ARGUMENTS')
    old=base_loss_kwargs
    stats=targets.require_price_fact_statistics(price_fact_fit_statistics,price_fact_task_contract=task,
        base_full_day_fit_statistics=old['direction_path_fit_statistics'])
    need(stats['data_ready']is True and type(train_M)is int and train_M==stats['global_TRAIN_M']
         and type(fit_rows)is int and fit_rows==task['rows']==old['fit_rows']and nominal_batch_rows==96==old['nominal_batch_rows']
         and old['train_M']==stats['base_full_day_global_TRAIN_M']
         and old['fold_upper_ns']==task['fit_cutoff_ns'],'FROZEN_POPULATION_AND_NEW_M')
    need(np.array_equal(price_truth['issue_ns'],old['direction_truth']['issue_ns'])
         and np.array_equal(price_truth['source_rows'],old['direction_truth']['source_rows']),'EXACT_BATCH_PRICE_BASE_AXES')
    # AUX0 retains the auxiliary diagnostics without recording their loss graph.
    with (torch.no_grad() if auxiliary_loss_weight == 0.0 else nullcontext()):
        parent=base.direction_path_loss(model_output={k:model_output[k]for k in BASE_OUTPUT_KEYS},**old)
    device=model_output[PRICE_FACT_OUTPUT_KEYS[0]].device
    rms=torch.as_tensor(stats['RMS_bps_float64'],dtype=torch.float64,device=device)
    price=price_fact_loss_sums(model_output={k:model_output[k]for k in PRICE_FACT_OUTPUT_KEYS},
        price_truth=price_truth,fit_rms_bps=rms,fold_upper_ns=old['fold_upper_ns'])
    need(bool((price['known_counts']<=torch.as_tensor(stats['known_counts'],device=device)).all()),'BATCH_SUPPORT_WITHIN_FROZEN_TRAIN')
    if auxiliary_loss_weight == 0.0:
        observed = price['observed_denominator']
        numerator = price['numerator']
        zero_loss_anchor = price['zero_loss_anchor']
    else:
        observed = parent['observed_denominator'] + price['observed_denominator']
        numerator = parent['numerator'] + price['numerator']
        zero_loss_anchor = parent['zero_loss_anchor'] + price['zero_loss_anchor']
    return {'loss':(fit_rows/96)*numerator/train_M if observed else None,'numerator':numerator,
        'base_full_day':parent,'price_fact':price,'base_full_day_sum':parent['numerator'],
        'price_MSE_sum':price['price_MSE_sum'],'price_ternary_NLL_sum':price['price_ternary_NLL_sum'],
        'observed_denominator':observed,'frozen_TRAIN_M':train_M,
        'zero_loss_anchor':zero_loss_anchor,
        'all_null_batch':not bool(observed),'skip_update':not bool(observed),'optimizer_step_allowed':bool(observed)}
