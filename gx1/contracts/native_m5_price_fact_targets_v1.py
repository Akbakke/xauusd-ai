"""Pure issue-close price facts, independent of FSM/ATR/segment definitions.
The existing full-day 6386 outputs, compact22 and old35 targets remain references.
"""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path
import numpy as np
from gx1.contracts.market_state_native_m5_targets_v1 import NativeM5Targets,TICK_NS,TIMEFRAMES

PRICE_FACT_MODEL_FUNCTION='native_m5_price_fact_full_day'
PRICE_FACT_SCHEMA='gx1_native_m5_price_fact_full_day_v1'
PRICE_FACT_TARGET_SCHEMA='gx1_native_m5_price_fact_full_day_targets_v1'
PRICE_FACT_HORIZONS=tuple(range(5,1441,5))
PRICE_FACT_MAX_CHUNK_ROWS=4096
PRICE_FACT_OUTPUT_KEYS=('net_price_mean_bps','net_price_nonzero_logit','net_price_up_logit')
PRICE_FACT_LOGIT_KEYS=PRICE_FACT_OUTPUT_KEYS[1:]
PRICE_FACT_ARRAY_DTYPES={'issue_ns':'<i8','source_rows':'<i8','issue_close_price':'<f8',
    'net_change_bps':'<f8','net_price_known':'|b1'}
PRICE_FACT_CLASS_ORDER=('DOWN','ZERO','UP')
PRICE_FACT_NO_SUPPORT='NO_SUPPORT'
PRICE_FACT_ZERO_RMS='ZERO_RMS'
PRICE_FACT_READY='READY'
PRICE_FACT_UNREPRESENTABLE_F32='UNREPRESENTABLE_F32'
_TRAIN_END_NS=1767225600000000000
_SOURCE_ROLES={'native_source','base_full_day_DATA_result','price_fact_target_arrays','price_fact_target_certificate'}


def _need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_PRICE_FACT_'+reason)


def _seal(value):
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return {**value,'contract_sha256':hashlib.sha256(raw).hexdigest()}


def _sealed(value,reason):
    _need(type(value)is dict and type(value.get('contract_sha256'))is str
        and re.fullmatch('[0-9a-f]{64}',value['contract_sha256'])
        and _seal({k:v for k,v in value.items()if k!='contract_sha256'})==value,reason)
    return value


def _ref(value):
    _need(type(value)is dict and set(value)=={'path','sha256'}and type(value['path'])is str
        and Path(value['path']).is_absolute()and '..'not in Path(value['path']).parts
        and str(Path(value['path']))==value['path']and type(value['sha256'])is str
        and re.fullmatch('[0-9a-f]{64}',value['sha256']),'TYPED_REF')


def _shape(key,rows):
    return (rows,len(PRICE_FACT_HORIZONS))if key in('net_change_bps','net_price_known')else(rows,)


def _headers(value):
    _need(type(value)is dict and set(value)==set(PRICE_FACT_ARRAY_DTYPES),'FIVE_ARRAYS')
    issue=value['issue_ns'];_need(isinstance(issue,np.ndarray)and issue.ndim==1 and len(issue)>0,'ISSUE_ARRAY')
    n=len(issue)
    for k,dtype in PRICE_FACT_ARRAY_DTYPES.items():
        a=value[k];_need(isinstance(a,np.ndarray)and a.dtype.str==dtype and a.shape==_shape(k,n),'ARRAY_HEADER:'+k)
    return n


def price_fact_target_contract():
    return _seal({'schema_version':PRICE_FACT_TARGET_SCHEMA,'model_function':PRICE_FACT_MODEL_FUNCTION,
        'horizon_minutes':list(PRICE_FACT_HORIZONS),'array_dtypes':dict(PRICE_FACT_ARRAY_DTYPES),
        'issue_price':'exact_observed_closed_M5_close_at_issue',
        'endpoint':'exact_observed_M5_close_at_issue_plus_h_strictly_before_fold',
        'net_change_bps':'10000*(endpoint_close-issue_close)/issue_close_float64',
        'known':'exact_issue_and_endpoint_prices_no_FSM_ATR_segment_or_interior_continuity_mask',
        'unknown':'NaN_net_change_with_false_mask_never_zero_or_FLAT',
        'zero':'exact_equal_observed_endpoint_and_issue_prices_known_ZERO',
        'class_order':list(PRICE_FACT_CLASS_ORDER),'maximum_projection_rows':PRICE_FACT_MAX_CHUNK_ROWS,
        'interior_gap_does_not_erase_known_endpoint':True,'FSM_ATR_or_segment_inputs':False,
        'old6386_compact22_and_old35_preserved_by_reference':True,
        'point_mean_and_marginals_are_not_joint_path_law':True,
        'TRAIN_statistics':'per_lead_known_only_float64_mean_and_uncentered_RMS',
        'MSE':'((predicted_bps-observed_bps)/frozen_TRAIN_RMS_bps)^2_one_per_known_point',
        'categorical':'one_ternary_NLL_nonzero_and_conditional_up_Laplace_plus1_over_total_plus2',
        'new_denominator':'base_full_day_global_TRAIN_M+2*sum_known_price_points',
        'target_metadata_as_model_input':False,'training_or_trade_authority':False})


def project_price_fact_targets(native_tape,issue_ns,*,fold_upper_ns,max_rows=None):
    """Project at most4096 rows; inspect no endpoint price at/after the fold."""
    _need(isinstance(native_tape,NativeM5Targets)and type(fold_upper_ns)is int
        and 0<fold_upper_ns<=native_tape.cutoff_ns and fold_upper_ns%TICK_NS==0,'SOURCE_FOLD')
    _need(isinstance(issue_ns,np.ndarray)and issue_ns.dtype==np.int64 and issue_ns.ndim==1
        and 0<len(issue_ns)<=PRICE_FACT_MAX_CHUNK_ROWS and np.all(issue_ns>0)
        and np.all(issue_ns%TICK_NS==0)and np.all(np.diff(issue_ns)>0)
        and np.all(issue_ns<fold_upper_ns)
        and np.all(issue_ns<=np.iinfo(np.int64).max-PRICE_FACT_HORIZONS[-1]*60_000_000_000),'ISSUE_DOMAIN')
    _need(max_rows is None or type(max_rows)is int and 0<max_rows<=PRICE_FACT_MAX_CHUNK_ROWS
        and len(issue_ns)<=max_rows,'CHUNK_LIMIT')
    clock=native_tape.issue_ns;source=native_tape.source_row;price=native_tape.ohlc
    _need(isinstance(clock,np.ndarray)and clock.dtype==np.int64 and clock.ndim==1
        and isinstance(source,np.ndarray)and source.dtype==np.int64 and source.shape==clock.shape
        and isinstance(price,np.ndarray)and price.dtype==np.float64 and price.shape==(len(clock),4),'SOURCE_HEADERS')
    stop=int(np.searchsorted(clock,fold_upper_ns,side='left'));clock=clock[:stop];source=source[:stop];price=price[:stop]
    _need(stop>0 and np.all(clock>0)and np.all(clock%TICK_NS==0)and np.all(np.diff(clock)>0)
        and np.all(source>=0)and np.all(np.diff(source)>0),'SOURCE_PREFIX_AXIS')
    pos=np.searchsorted(clock,issue_ns)
    _need(np.all(pos<stop)and np.array_equal(clock[np.minimum(pos,stop-1)],issue_ns),'EXACT_OBSERVED_ISSUES')
    origin=price[pos,3].copy();_need(np.isfinite(origin).all()and np.all(origin>0),'ISSUE_CLOSE_PRICE')
    n=len(issue_ns);value=np.full((n,len(PRICE_FACT_HORIZONS)),np.nan,np.float64)
    known=np.zeros(value.shape,np.bool_)
    for q,h in enumerate(PRICE_FACT_HORIZONS):
        endpoint=issue_ns+h*60_000_000_000;at=np.searchsorted(clock,endpoint);safe=np.minimum(at,stop-1)
        mask=(endpoint<fold_upper_ns)&(at<stop)&(clock[safe]==endpoint)
        end_price=price[safe[mask],3]
        _need(np.isfinite(end_price).all()and np.all(end_price>0),'OBSERVED_ENDPOINT_PRICE')
        value[mask,q]=10000.*(end_price-origin[mask])/origin[mask];known[:,q]=mask
    _need(np.isfinite(value[known]).all(),'REPRESENTABLE_KNOWN_BPS')
    out={'issue_ns':issue_ns.copy(),'source_rows':source[pos].copy(),'issue_close_price':origin,
        'net_change_bps':value,'net_price_known':known}
    for a in out.values():a.flags.writeable=False
    return out


def require_price_fact_truth(price_truth,*,fold_upper_ns,max_rows=PRICE_FACT_MAX_CHUNK_ROWS):
    n=_headers(price_truth)
    _need(type(max_rows)is int and 0<max_rows<=PRICE_FACT_MAX_CHUNK_ROWS and n<=max_rows
        and type(fold_upper_ns)is int and 0<fold_upper_ns<=np.iinfo(np.int64).max and fold_upper_ns%TICK_NS==0,'TRUTH_CHUNK_FOLD')
    issue=price_truth['issue_ns'];source=price_truth['source_rows'];origin=price_truth['issue_close_price']
    y=price_truth['net_change_bps'];known=price_truth['net_price_known']
    _need(np.all(issue>0)and np.all(issue%TICK_NS==0)and np.all(np.diff(issue)>0)
        and np.all(issue<fold_upper_ns)and np.all(issue<=np.iinfo(np.int64).max-PRICE_FACT_HORIZONS[-1]*60_000_000_000)and np.all(source>=0)and np.all(np.diff(source)>0)
        and np.isfinite(origin).all()and np.all(origin>0),'TRUTH_ISSUE_DOMAIN')
    endpoint=issue[:,None]+np.asarray(PRICE_FACT_HORIZONS,np.int64)[None]*60_000_000_000
    _need(np.isfinite(y[known]).all()and np.isnan(y[~known]).all()
        and not np.any(known&(endpoint>=fold_upper_ns)),'TRUTH_KNOWN_NAN_MATURITY')
    return price_truth


def price_fact_array_headers(price_truth,*,chunk_rows=96):
    n=_headers(price_truth);_need(type(chunk_rows)is int and 0<chunk_rows<=PRICE_FACT_MAX_CHUNK_ROWS,'HEADER_CHUNK')
    result={}
    for k,a in price_truth.items():
        digest=hashlib.sha256()
        for left in range(0,n,chunk_rows):digest.update(memoryview(np.ascontiguousarray(a[left:left+chunk_rows])).cast('B'))
        result[k]={'shape':list(a.shape),'dtype':a.dtype.str,'sha256':digest.hexdigest()}
    return result


def _base_model(value):
    _sealed(value,'BASE_MODEL_SEAL');task=_sealed(value['direction_path_task_contract'],'BASE_TASK_SEAL')
    stats=_sealed(value['direction_path_fit_statistics'],'BASE_STATISTICS_SEAL')
    _need(value['model_function']=='native_m5_direction_full_day'and value['schema_version']=='gx1_native_m5_direction_full_day_v1'
        and value['raw_scalar_outputs']==6386 and value['old_weights_may_initialize']is value['training_admitted']is False
        and task['model_function']=='native_m5_direction_full_day'and task['schema_version']=='gx1_native_m5_direction_full_day_v1_task'
        and stats['schema_version']=='gx1_native_m5_direction_full_day_v1_FIT_statistics'
        and stats['direction_path_task_contract_sha256']==task['contract_sha256']
        and all(stats[k]==task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')),'BASE_FULL_DAY_IDENTITY')
    return task,stats


def price_fact_task_contract(*,base_full_day_model_contract,source_refs,array_headers):
    task,stats=_base_model(base_full_day_model_contract)
    value={'schema_version':PRICE_FACT_SCHEMA+'_task','model_function':PRICE_FACT_MODEL_FUNCTION,
        'target_contract':price_fact_target_contract(),'base_model_contract_sha256':base_full_day_model_contract['contract_sha256'],
        'base_full_day_task_contract_sha256':task['contract_sha256'],
        'base_full_day_fit_statistics_sha256':stats['contract_sha256'],
        **{k:task[k]for k in('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
        'source_refs':source_refs,'array_headers':array_headers,'timeframes':list(TIMEFRAMES),
        'nominal_batch_rows':96,'training_admitted':False}
    return require_price_fact_task(_seal(value))


def require_price_fact_task(value):
    _sealed(value,'TASK_SEAL')
    keys={'schema_version','model_function','target_contract','base_model_contract_sha256','base_full_day_task_contract_sha256',
        'base_full_day_fit_statistics_sha256','rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256',
        'source_refs','array_headers','timeframes','nominal_batch_rows','training_admitted','contract_sha256'}
    _need(set(value)==keys and value['schema_version']==PRICE_FACT_SCHEMA+'_task'
        and value['model_function']==PRICE_FACT_MODEL_FUNCTION and value['target_contract']==price_fact_target_contract()
        and value['timeframes']==list(TIMEFRAMES)and value['nominal_batch_rows']==96 and type(value['nominal_batch_rows'])is int
        and value['training_admitted']is False,'TASK_IDENTITY')
    n,lo,hi=(value[k]for k in('rows','lower_ns','fit_cutoff_ns'))
    _need(type(n)is int and n>0 and type(lo)is type(hi)is int and 0<lo<hi<=_TRAIN_END_NS
        and lo%TICK_NS==hi%TICK_NS==0,'TASK_TRAIN_POPULATION')
    for k in('base_model_contract_sha256','base_full_day_task_contract_sha256','base_full_day_fit_statistics_sha256','issue_ns_sha256','source_rows_sha256'):
        _need(type(value[k])is str and re.fullmatch('[0-9a-f]{64}',value[k]),'TASK_HASH:'+k)
    _need(type(value['source_refs'])is dict and set(value['source_refs'])==_SOURCE_ROLES,'TASK_SOURCE_ROLES')
    for v in value['source_refs'].values():_ref(v)
    headers=value['array_headers'];_need(type(headers)is dict and set(headers)==set(PRICE_FACT_ARRAY_DTYPES),'TASK_FIVE_HEADERS')
    for k,dtype in PRICE_FACT_ARRAY_DTYPES.items():
        h=headers[k];_need(type(h)is dict and set(h)=={'shape','dtype','sha256'}and h['shape']==list(_shape(k,n))
            and h['dtype']==dtype and type(h['sha256'])is str and re.fullmatch('[0-9a-f]{64}',h['sha256']),'TASK_HEADER:'+k)
    _need(all(headers[k]['sha256']==value[k+'_sha256']for k in('issue_ns','source_rows')),'TASK_AXES')
    return json.loads(json.dumps(value,allow_nan=False))


def _base_statistics(value,task):
    _sealed(value,'BASE_STATISTICS_SEAL')
    _need(value['schema_version']=='gx1_native_m5_direction_full_day_v1_FIT_statistics'
        and value['contract_sha256']==task['base_full_day_fit_statistics_sha256']
        and value['direction_path_task_contract_sha256']==task['base_full_day_task_contract_sha256']
        and all(value[k]==task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256'))
        and type(value['global_TRAIN_M'])is int and value['global_TRAIN_M']>0,'FROZEN_BASE_FULL_DAY_STATISTICS')
    return value


def _references(known,classes,total,square):
    width=len(PRICE_FACT_HORIZONS);mean=np.zeros(width,np.float64);rms=np.zeros(width,np.float64)
    np.divide(total,known,out=mean,where=known>0);np.divide(square,known,out=rms,where=known>0);rms=np.sqrt(rms)
    _need(np.isfinite(mean).all()and np.isfinite(rms).all(),'FINITE_MEAN_RMS')
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        mean32=mean.astype(np.float32).astype(np.float64);rms32=rms.astype(np.float32).astype(np.float64)
    status=[PRICE_FACT_NO_SUPPORT if n==0 else PRICE_FACT_ZERO_RMS if r==0 else
        PRICE_FACT_UNREPRESENTABLE_F32 if not np.isfinite(m32)or not np.isfinite(r32)or r32==0 else PRICE_FACT_READY
        for n,r,m32,r32 in zip(known,rms,mean32,rms32)]
    def nullable(values):return [float(v)if n>0 and np.isfinite(v)else None for n,v in zip(known,values)]
    probabilities={};logits={};prior_status={}
    counts=((classes[:,1],classes[:,0]+classes[:,2]),(classes[:,0],classes[:,2]))
    for key,(negative,positive)in zip(PRICE_FACT_LOGIT_KEYS,counts):
        count=negative+positive;p=(positive+1)/(count+2)
        probabilities[key]=p.tolist();logits[key]=(np.log(p)-np.log1p(-p)).astype(np.float32).astype(np.float64).tolist()
        prior_status[key]=['FITTED_LAPLACE_TRAIN'if n else'NO_SUPPORT_uniform_pseudocount_reference'for n in count]
    return {'mean_bps_float64':nullable(mean),'RMS_bps_float64':nullable(rms),
        'factory_mean_bias_float32':nullable(mean32),'factory_mean_bps_float32':nullable(mean32),
        'RMS_bps_float32':nullable(rms32),'prior_probability_float64':probabilities,
        'factory_logits_float32':logits,'prior_fit_status':prior_status,'per_lead_status':status,
        'data_ready':all(v==PRICE_FACT_READY for v in status)}


def price_fact_fit_statistics(*,price_truth,price_fact_task_contract,base_full_day_fit_statistics,chunk_rows=96):
    task=require_price_fact_task(price_fact_task_contract);base=_base_statistics(base_full_day_fit_statistics,task)
    _need(type(chunk_rows)is int and 0<chunk_rows<=PRICE_FACT_MAX_CHUNK_ROWS,'STATISTICS_CHUNK')
    _need(price_fact_array_headers(price_truth,chunk_rows=chunk_rows)==task['array_headers'],'MATERIALIZED_HEADERS')
    n=task['rows'];width=len(PRICE_FACT_HORIZONS);known=np.zeros(width,np.int64);classes=np.zeros((width,3),np.int64)
    total=np.zeros(width,np.float64);square=np.zeros(width,np.float64)
    for left in range(0,n,chunk_rows):
        b=require_price_fact_truth({k:v[left:left+chunk_rows]for k,v in price_truth.items()},fold_upper_ns=task['fit_cutoff_ns'],max_rows=chunk_rows)
        y=b['net_change_bps'];k=b['net_price_known'];known+=k.sum(0,dtype=np.int64)
        for c,select in enumerate((y<0,y==0,y>0)):classes[:,c]+=(k&select).sum(0,dtype=np.int64)
        # Identical source-row accumulation order across chunk boundaries.
        for row,mask in zip(y,k):
            observed=np.where(mask,row,0.);total+=observed;square+=observed*observed
    _need(np.isfinite(total).all()and np.isfinite(square).all(),'FINITE_F64_SUMS')
    _need(np.all(np.diff(price_truth['issue_ns'])>0)and np.all(np.diff(price_truth['source_rows'])>0)
        and np.all(price_truth['issue_ns']>=task['lower_ns']),'WHOLE_TRAIN_AXES')
    new_m=2*int(known.sum())
    value={'schema_version':PRICE_FACT_SCHEMA+'_FIT_statistics','price_fact_task_contract_sha256':task['contract_sha256'],
        'base_model_contract_sha256':task['base_model_contract_sha256'],
        'base_full_day_fit_statistics_sha256':base['contract_sha256'],
        **{k:task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','nominal_batch_rows')},
        'known_counts':known.tolist(),'class_counts_down_zero_up':classes.tolist(),
        'sum_bps_float64':total.tolist(),'sum_square_bps_float64':square.tolist(),
        **_references(known,classes,total,square),'base_full_day_global_TRAIN_M':base['global_TRAIN_M'],
        'new_price_observations':new_m,'global_TRAIN_M':base['global_TRAIN_M']+new_m,
        'accumulation':'float64_original_row_order_no_centering_epsilon_or_clip',
        'factory_mean_parameterization':'direct_raw_bps_F32_bias_no_RMS_decode',
        'target_statistics_fits':1,'prior_fits':1,'base_statistics_refits':0,
        'input_normalization_refit':False,'SCORE_statistics':False,'TEST_rows':0,'training_admitted':False}
    return require_price_fact_statistics(_seal(value),price_fact_task_contract=task,base_full_day_fit_statistics=base)


def require_price_fact_statistics(value,*,price_fact_task_contract,base_full_day_fit_statistics):
    task=require_price_fact_task(price_fact_task_contract);base=_base_statistics(base_full_day_fit_statistics,task);_sealed(value,'STATISTICS_SEAL')
    keys={'schema_version','price_fact_task_contract_sha256','base_model_contract_sha256','base_full_day_fit_statistics_sha256',
        'rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','nominal_batch_rows','known_counts','class_counts_down_zero_up',
        'sum_bps_float64','sum_square_bps_float64','mean_bps_float64','RMS_bps_float64','factory_mean_bias_float32',
        'factory_mean_bps_float32','RMS_bps_float32','prior_probability_float64','factory_logits_float32','prior_fit_status',
        'per_lead_status','data_ready','base_full_day_global_TRAIN_M','new_price_observations','global_TRAIN_M',
        'accumulation','factory_mean_parameterization','target_statistics_fits','prior_fits','base_statistics_refits',
        'input_normalization_refit','SCORE_statistics','TEST_rows','training_admitted','contract_sha256'}
    _need(set(value)==keys and value['schema_version']==PRICE_FACT_SCHEMA+'_FIT_statistics'
        and value['price_fact_task_contract_sha256']==task['contract_sha256']
        and value['base_model_contract_sha256']==task['base_model_contract_sha256']
        and value['base_full_day_fit_statistics_sha256']==base['contract_sha256']
        and all(value[k]==task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','nominal_batch_rows')),'STATISTICS_IDENTITY')
    known=np.asarray(value['known_counts']);classes=np.asarray(value['class_counts_down_zero_up']);width=len(PRICE_FACT_HORIZONS)
    _need(known.shape==(width,)and classes.shape==(width,3)and known.dtype.kind in'iu'and classes.dtype.kind in'iu'
        and np.all(known>=0)and np.all(known<=task['rows'])and np.all(classes>=0)and np.array_equal(classes.sum(-1),known),'STATISTICS_COUNTS')
    total=np.asarray(value['sum_bps_float64'],np.float64);square=np.asarray(value['sum_square_bps_float64'],np.float64)
    _need(total.shape==square.shape==(width,)and np.isfinite(total).all()and np.isfinite(square).all()
        and np.all(square>=0)and np.all(total[known==0]==0)and np.all(square[known==0]==0),'STATISTICS_F64_SUMS')
    expected=_references(known,classes,total,square)
    _need(type(value['data_ready'])is bool and all(value[k]==v for k,v in expected.items()),'EXACT_FROZEN_REFERENCES')
    _need(type(value['base_full_day_global_TRAIN_M'])is int and value['base_full_day_global_TRAIN_M']==base['global_TRAIN_M']
        and type(value['new_price_observations'])is int and value['new_price_observations']==2*int(known.sum())
        and type(value['global_TRAIN_M'])is int and value['global_TRAIN_M']==base['global_TRAIN_M']+value['new_price_observations']
        and value['accumulation']=='float64_original_row_order_no_centering_epsilon_or_clip'
        and value['factory_mean_parameterization']=='direct_raw_bps_F32_bias_no_RMS_decode'
        and type(value['target_statistics_fits'])is type(value['prior_fits'])is type(value['base_statistics_refits'])is int
        and value['target_statistics_fits']==value['prior_fits']==1 and value['base_statistics_refits']==0
        and value['input_normalization_refit']is value['SCORE_statistics']is value['training_admitted']is False
        and type(value['TEST_rows'])is int and value['TEST_rows']==0,'STATISTICS_SUPPORT_AND_AUTHORITY')
    return json.loads(json.dumps(value,allow_nan=False))
