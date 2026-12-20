"""Opt-in M5-grid horizon paths; pure supplied-tape targets, never forward inputs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask

SCHEMA = 'gx1_native_m5_horizon_path_targets_v1'
TICK_NS = native.TICK_NS
COORDINATE_NAMES = ('terminal','mfe.UP','pre_mfe_mae_lower.UP','pre_mfe_mae_upper.UP',
    'mfe.DOWN','pre_mfe_mae_lower.DOWN','pre_mfe_mae_upper.DOWN')
TARGET_NAMES = COORDINATE_NAMES
TARGET_KEYS = ('issue_ns','source_rows','target_atr','target_mask','target_available_ns')
TEST_START_NS = int(np.datetime64('2026-07-01','ns').astype(np.int64))


def _need(ok, reason):
    if not bool(ok): raise ValueError('NATIVE_M5_HORIZON_PATH_'+reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _seal(value): return {**value,'contract_sha256':_sha(value)}


def _sealed(value,reason):
    _need(type(value) is dict and value.get('contract_sha256') == _sha({k:v for k,v in value.items() if k!='contract_sha256'}),reason)
    return value


def _array_sha(value): return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _headers(arrays):
    return {k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':_array_sha(v)} for k,v in arrays.items()}


def _ref(value):
    _need(type(value) is dict and set(value)=={'path','sha256'} and type(value['path']) is str
        and Path(value['path']).is_absolute() and '..' not in Path(value['path']).parts
        and type(value['sha256']) is str and len(value['sha256'])==64
        and all(c in '0123456789abcdef' for c in value['sha256']), 'SOURCE_REF')
    return dict(value)


def _horizons(value):
    _need(type(value) in (list,tuple) and len(value)>0 and all(type(x) is int and x>0 for x in value)
        and value[-1]%5==0 and len(value)==value[-1]//5
        and all(x==5*(i+1) for i,x in enumerate(value)), 'EXPLICIT_COMPLETE_M5_HORIZON_GRID')
    _need(value[-1] <= np.iinfo(np.int64).max//60_000_000_000, 'HORIZON_OVERFLOW')
    return tuple(value)


def contract(horizon_minutes):
    horizons=_horizons(horizon_minutes);old=native.issue_path_contract()
    return _seal({'schema_version':SCHEMA,'horizon_minutes':list(horizons),'coordinate_names':list(COORDINATE_NAMES),
        'native_bar_contract_sha256':native.contract()['contract_sha256'],
        'canonical_excursion_owner':'gx1.contracts.market_state_native_m5_targets_v1.issue_path_excursion_prefix_bounds',
        'canonical_excursion_contract_sha256':old['contract_sha256'],
        'issue_anchor':'exact_observed_native_M5_close_at_issue_same_reference_all_horizons',
        'terminal':'exact_close_at_issue_plus_horizon_minus_issue_close_not_increment_sign_agreement',
        'path':'M5_bar_starts_ge_issue_and_closes_le_endpoint_strictly_before_fold_cutoff',
        'signed_MFE':'UP_max_high_minus_reference_DOWN_reference_minus_min_low_no_zero_clamp',
        'pre_MFE_MAE':'nonnegative_lower_before_first_peak_plus_peak_open_upper_before_plus_entire_peak_bar',
        'first_tie':'first_observed_peak_and_first_worst_adverse_as_in_canonical_owner',
        'units':['price','bps_of_issue_reference','same_issue_closed_M5_WilderATR14'],
        'ATR_unit':'one_M5_WilderATR14_asof_issue_shared_across_all_horizons_not_a_new_TF_or_nearest_TF_ATR',
        'ATR_owner':'gx1.features.technical_indicators_v1.wilder_atr',
        'ATR_period_owner':'gx1.features.technical_indicators_v1.EMA50_200_ATR_PERIOD',
        'closure_contract':old['closure_contract'],'closure_owner':old['closure_owner'],
        'weekly_closure':old['weekly_closure'],'censor_codes':old['censor_codes'],
        'unknown':'NaN_false_mask_available_minus1_preserve_all_issues_and_each_horizon',
        'maturity':'each_endpoint_strictly_before_own_fold_cutoff_no_global_max_horizon_trim',
        'future_target_metadata_as_model_input':False,'holding_time_limit':False,'stop_loss_rule':False,
        'training_or_trade_authority':False,'native_TEST_start_exclusive_ns':TEST_START_NS})


def gather_horizon_path(tape,issue_ns,*,source_rows,horizon_minutes,fold_upper_ns):
    """One bounded max-horizon OHLC prefix per issue, reused for all horizons."""
    spec=contract(horizon_minutes);minutes=np.asarray(spec['horizon_minutes'],np.int64);durations=minutes*60_000_000_000
    _need(isinstance(tape,native.NativeM5Targets) and type(fold_upper_ns) is int
        and 0<fold_upper_ns<=tape.cutoff_ns<=TEST_START_NS and fold_upper_ns%TICK_NS==0, 'TAPE_CUTOFF')
    _need(isinstance(issue_ns,np.ndarray) and issue_ns.dtype==np.int64 and issue_ns.ndim==1 and len(issue_ns)>0
        and np.all(np.diff(issue_ns)>0) and np.all(issue_ns>0) and np.all(issue_ns<fold_upper_ns)
        and np.all(issue_ns%TICK_NS==0) and np.all(issue_ns<=np.iinfo(np.int64).max-int(durations[-1])), 'QUERY_AXIS')
    _need(isinstance(source_rows,np.ndarray) and source_rows.dtype==np.int64 and source_rows.shape==issue_ns.shape
        and np.all(source_rows>=0) and np.all(np.diff(source_rows)>0), 'EXPLICIT_PROVIDER_SOURCE_AXIS')
    _need(tape.issue_ns.dtype==np.int64 and tape.issue_ns.ndim==1 and len(tape.issue_ns)>0
        and np.all(np.diff(tape.issue_ns)>0) and np.all(tape.issue_ns%TICK_NS==0)
        and np.all(tape.issue_ns>0) and np.all(tape.issue_ns<tape.cutoff_ns)
        and tape.source_row.dtype==np.int64 and tape.source_row.shape==tape.issue_ns.shape
        and np.all(tape.source_row>=0) and np.all(np.diff(tape.source_row)>0)
        and tape.ohlc.dtype==np.float64 and tape.ohlc.shape==(len(tape.issue_ns),4), 'TAPE_AXES')
    # No price, endpoint-presence or count query uses source closes at/after cutoff.
    stop=int(np.searchsorted(tape.issue_ns,fold_upper_ns));clock=tape.issue_ns[:stop];prices=tape.ohlc[:stop]
    _need(np.isfinite(prices).all() and np.all(prices>0)
        and np.all(prices[:,1]>=np.maximum(prices[:,0],prices[:,3]))
        and np.all(prices[:,2]<=np.minimum(prices[:,0],prices[:,3])), 'PREFIX_OHLC')
    at=np.searchsorted(clock,issue_ns)
    _need(np.all(at<len(clock)) and np.array_equal(clock[at],issue_ns), 'EXACT_ISSUE_CLOSE')
    native.require_weekly_m5_history(tape,issue_ns,fold_upper_ns=fold_upper_ns)
    reference=prices[at,3];n,h=len(issue_ns),len(minutes);shape=(n,h);coords=(n,h,7)
    endpoint=issue_ns[:,None]+durations[None,:];until=np.minimum(endpoint,fold_upper_ns-TICK_NS)
    mature=endpoint<fold_upper_ns
    bars=tape.bars_by_timeframe['M5'];closed=np.searchsorted(bars.available_ns,issue_ns,side='right')-1
    _need(bars.ohlc.dtype==np.float64 and bars.available_ns.dtype==np.int64 and np.all(np.diff(bars.available_ns)>0), 'M5_ATR_CLOCK')
    atr=np.full(n,np.nan,np.float64);atr_available=np.full(n,-1,np.int64);have=closed>=0
    if have.any():
        prefix=bars.ohlc[:int(closed[have].max())+1]
        frame=pd.DataFrame(prefix,columns=('open','high','low','close'),copy=False)
        values=native.wilder_atr(frame['high'],frame['low'],frame['close'],native.EMA50_200_ATR_PERIOD).to_numpy(np.float64)
        atr[have]=values[closed[have]];atr_available[have]=bars.available_ns[closed[have]]
    scale_known=np.isfinite(atr)&(atr>0)
    grid=np.arange(int(issue_ns[0]),int(until.max()),TICK_NS,dtype=np.int64)
    expected=grid[~scheduled_weekly_closure_mask(pd.to_datetime(grid,utc=True))]
    starts=clock-TICK_NS;found=np.searchsorted(starts,expected);exists=found<len(starts)
    loc=np.flatnonzero(exists);exists[loc]&=starts[found[loc]]==expected[loc];missing=expected[~exists]
    out={'target_contract':spec,'horizon_minutes':minutes,'issue_ns':issue_ns.copy(),
        'source_rows':source_rows.copy(),'native_source_rows':tape.source_row[at].copy(),'source_ref':_ref(dict(tape.source_ref)),
        'reference_price':reference.copy(),'reference_available_ns':issue_ns.copy(),
        'endpoint_ns':endpoint,'path_mature':mature,'atr_asof':atr,'atr_asof_available_ns':atr_available,
        'scale_known':scale_known,'scale_degenerate':np.isfinite(atr)&(atr==0)}
    for key in ('target_price','target_bps','target_atr'):out[key]=np.full(coords,np.nan,np.float64)
    for key in ('terminal_observed','path_observed'):out[key]=np.zeros(shape,bool)
    for key in ('expected_open_bars','observed_bars','missing_open_bars'):out[key]=np.zeros(shape,np.int64)
    for key in ('first_missing_open_ns','prefix_observed_until_ns'):out[key]=np.full(shape,-1,np.int64)
    for key in ('terminal_censor_reason','path_censor_reason'):out[key]=np.full(shape,3,np.int8)
    for key in ('first_peak_bar_start_ns','first_peak_available_ns','first_peak_native_source_row','first_worst_adverse_native_source_row'):
        out[key]=np.full((n,h,2),-1,np.int64)
    out['extrema_order_code']=np.full((n,h,2),-1,np.int8)
    for i,issue in enumerate(issue_ns):
        lo=int(np.searchsorted(clock,issue,side='right'));high=np.searchsorted(clock,until[i],side='right')
        expected_count=np.searchsorted(expected,until[i])-np.searchsorted(expected,issue)
        missing_left=int(np.searchsorted(missing,issue));missing_count=np.searchsorted(missing,until[i])-missing_left
        observed_count=high-lo
        _need(np.array_equal(observed_count,expected_count-missing_count), 'SOURCE_WEEKLY_CLOCK')
        gap=np.where(missing_count>0,missing[missing_left] if missing_left<len(missing) else -1,-1)
        out['expected_open_bars'][i]=expected_count;out['observed_bars'][i]=observed_count;out['missing_open_bars'][i]=missing_count
        out['first_missing_open_ns'][i]=gap;out['prefix_observed_until_ns'][i]=np.where(gap>=0,gap,until[i])
        terminal=np.zeros(h,bool);query=np.flatnonzero(mature[i]);end_at=np.searchsorted(clock,endpoint[i,query]);present=end_at<len(clock)
        ids=np.flatnonzero(present);present[ids]&=clock[end_at[ids]]==endpoint[i,query[ids]]
        terminal[query]=present;out['terminal_observed'][i]=terminal
        if terminal.any():
            ids=query[present];out['target_price'][i,ids,0]=prices[end_at[present],3]-reference[i]
        full=mature[i]&(observed_count>0)&(missing_count==0);out['path_observed'][i]=full
        out['terminal_censor_reason'][i]=np.where(terminal,0,np.where(~mature[i],1,4))
        out['path_censor_reason'][i]=np.where(full,0,np.where(~mature[i],1,np.where(missing_count>0,2,3)))
        # At most max(horizon)/5 future observed M5 rows; two canonical prefix passes.
        hi=int(high[-1])
        if hi>lo and full.any():
            for side,direction in enumerate((1,-1)):
                facts=native.issue_path_excursion_prefix_bounds(prices[lo:hi],float(reference[i]),direction=direction)
                js=np.flatnonzero(full);take=observed_count[js]-1;offset=1+3*side
                for c,key in enumerate(('mfe_price','pre_mfe_mae_lower_price','pre_mfe_mae_upper_price')):
                    out['target_price'][i,js,offset+c]=facts[key][take]
                peak=lo+facts['first_peak_index'][take];worst=lo+facts['first_worst_adverse_index'][take]
                out['first_peak_bar_start_ns'][i,js,side]=starts[peak]
                out['first_peak_available_ns'][i,js,side]=clock[peak]
                out['first_peak_native_source_row'][i,js,side]=tape.source_row[peak]
                out['first_worst_adverse_native_source_row'][i,js,side]=tape.source_row[worst]
                out['extrema_order_code'][i,js,side]=facts['extrema_order_code'][take]
    raw_mask=np.repeat(out['path_observed'][...,None],7,axis=2);raw_mask[...,0]=out['terminal_observed']
    target_mask=raw_mask&scale_known[:,None,None]
    for i in range(n):
        out['target_bps'][i]=out['target_price'][i]*(10000./reference[i])
        if scale_known[i]:out['target_atr'][i]=out['target_price'][i]/atr[i]
    reason=np.repeat(out['path_censor_reason'][...,None],7,axis=2);reason[...,0]=out['terminal_censor_reason']
    out.update(raw_mask=raw_mask,target_mask=target_mask,
        raw_available_ns=np.where(raw_mask,endpoint[...,None],-1),
        target_available_ns=np.where(target_mask,endpoint[...,None],-1),raw_censor_reason=reason,
        target_censor_reason=np.where(raw_mask&~scale_known[:,None,None],5,reason).astype(np.int8))
    for value in out.values():
        if isinstance(value,np.ndarray):value.flags.writeable=False
    return out


def model_arrays(gathered):
    _need(type(gathered) is dict and all(k in gathered for k in TARGET_KEYS), 'MODEL_ARRAY_FIELDS')
    return {k:gathered[k] for k in TARGET_KEYS}


def validate_model_arrays(arrays,*,horizon_minutes,lower_ns,upper_ns):
    h=len(_horizons(horizon_minutes));_need(type(arrays) is dict and set(arrays)==set(TARGET_KEYS)
        and all(isinstance(v,np.ndarray) for v in arrays.values()), 'FIVE_ARRAYS')
    issue,rows,y,known,available=(arrays[k] for k in TARGET_KEYS);n=len(issue)
    _need(type(lower_ns) is int and type(upper_ns) is int and 0<lower_ns<upper_ns<=TEST_START_NS
        and lower_ns%TICK_NS==upper_ns%TICK_NS==0 and issue.dtype==rows.dtype==np.int64
        and issue.shape==rows.shape==(n,) and n>0 and np.all(np.diff(issue)>0) and np.all(np.diff(rows)>0)
        and np.all(rows>=0) and np.all(issue>=lower_ns) and np.all(issue<upper_ns) and np.all(issue%TICK_NS==0)
        and y.dtype==np.float64 and known.dtype==np.bool_ and available.dtype==np.int64
        and y.shape==known.shape==available.shape==(n,h,7), 'MODEL_ARRAY_AXES')
    durations=np.asarray(horizon_minutes,np.int64)*60_000_000_000
    _need(np.all(issue<=np.iinfo(np.int64).max-int(durations[-1])), 'ENDPOINT_OVERFLOW')
    endpoint=issue[:,None]+durations[None,:]
    _need(np.isfinite(y[known]).all() and np.isnan(y[~known]).all()
        and np.all(known[:,:,1:]==known[:,:,1:2])
        and np.array_equal(available,np.where(known,endpoint[...,None],-1))
        and np.all(available[known]<upper_ns), 'KNOWN_UNKNOWN_PER_HORIZON')
    for lo,hi in ((2,3),(5,6)):
        use=known[:,:,lo];_need(np.all(y[:,:,lo][use]>=0) and np.all(y[:,:,hi][use]>=y[:,:,lo][use]), 'NONNEGATIVE_ORDERED_MAE')
    return n


def make_target_certificate(arrays,*,horizon_minutes,lower_ns,upper_ns,source_ref):
    n=validate_model_arrays(arrays,horizon_minutes=horizon_minutes,lower_ns=lower_ns,upper_ns=upper_ns)
    spec=contract(horizon_minutes);headers=_headers(arrays);known=arrays['target_mask'].sum(axis=0,dtype=np.int64)
    return _seal({'schema_version':SCHEMA+'_target_certificate','population_role':'TRAIN',
        'target_contract_sha256':spec['contract_sha256'],'horizon_minutes':spec['horizon_minutes'],
        'coordinate_names':list(COORDINATE_NAMES),'rows':n,'lower_ns':lower_ns,'upper_ns':upper_ns,'fit_cutoff_ns':upper_ns,
        'source_ref':_ref(source_ref),'array_headers':headers,'target_storage_dtype':'<f8',
        'issue_ns_sha256':headers['issue_ns']['sha256'],'source_rows_sha256':headers['source_rows']['sha256'],
        'known_counts':known.tolist(),'unknown_counts':(n-known).tolist(),
        'normalization_fits':0,'target_statistics_fits':0,'model_constructions':0,'NN_forwards':0,
        'input_normalization_refit':False,'state_targets_changed':False,'TEST_rows':0})


def _require_certificate(value):
    cert=_sealed(value,'CERTIFICATE_SEAL');spec=contract(cert['horizon_minutes']);h=len(spec['horizon_minutes']);n=cert.get('rows')
    _need(cert.get('schema_version')==SCHEMA+'_target_certificate' and cert.get('population_role')=='TRAIN'
        and type(n) is int and n>0 and cert.get('coordinate_names')==list(COORDINATE_NAMES)
        and cert.get('target_contract_sha256')==spec['contract_sha256'] and cert.get('target_storage_dtype')=='<f8'
        and type(cert.get('lower_ns')) is int and type(cert.get('upper_ns')) is int
        and 0<cert['lower_ns']<cert['upper_ns']==cert.get('fit_cutoff_ns')<=TEST_START_NS
        and cert['lower_ns']%TICK_NS==cert['upper_ns']%TICK_NS==0, 'CERTIFICATE_AXES_IDENTITY')
    _ref(cert['source_ref'])
    _need(type(cert.get('array_headers')) is dict and set(cert['array_headers'])==set(TARGET_KEYS), 'CERTIFICATE_FIVE_HEADERS')
    for key,shape,dtype in (('issue_ns',[n],'<i8'),('source_rows',[n],'<i8'),('target_atr',[n,h,7],'<f8'),
            ('target_mask',[n,h,7],'|b1'),('target_available_ns',[n,h,7],'<i8')):
        head=cert['array_headers'][key]
        _need(type(head) is dict and set(head)=={'shape','dtype','sha256'} and head['shape']==shape and head['dtype']==dtype
            and type(head['sha256']) is str and len(head['sha256'])==64
            and all(c in '0123456789abcdef' for c in head['sha256']), 'CERTIFICATE_HEADER:'+key)
    _need(all(cert.get(k+'_sha256')==cert['array_headers'][k]['sha256'] for k in ('issue_ns','source_rows')),
        'CERTIFICATE_AXIS_HEADERS')
    for key in ('known_counts','unknown_counts'):
        _need(type(cert.get(key)) is list and len(cert[key])==h and all(type(row) is list and len(row)==7
            and all(type(v) is int and 0<=v<=n for v in row) for row in cert[key]), 'CERTIFICATE_COUNTS:'+key)
    counts=np.asarray(cert['known_counts'],np.int64);unknown=np.asarray(cert['unknown_counts'],np.int64)
    _need(np.all(counts+unknown==n) and np.all(counts[:,1:]==counts[:,1:2])
        and cert.get('input_normalization_refit') is False and cert.get('state_targets_changed') is False
        and all(cert.get(k)==0 for k in ('normalization_fits','target_statistics_fits','model_constructions','NN_forwards','TEST_rows')),
        'CERTIFICATE_SUPPORT_AND_SCOPE')
    return cert


def make_task_contract(target_certificate,*,nominal_batch_rows,head_horizon_weights):
    cert=_require_certificate(target_certificate);spec=contract(cert['horizon_minutes']);h=len(spec['horizon_minutes'])
    _need(cert.get('schema_version')==SCHEMA+'_target_certificate' and cert.get('population_role')=='TRAIN'
        and cert.get('target_contract_sha256')==spec['contract_sha256'] and cert.get('coordinate_names')==list(COORDINATE_NAMES), 'CERTIFICATE_IDENTITY')
    _need(type(nominal_batch_rows) is int and nominal_batch_rows>0 and type(head_horizon_weights) is list
        and len(head_horizon_weights)==h and all(type(row) is list and len(row)==7
            and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in row) for row in head_horizon_weights), 'EXPLICIT_LOSS_WEIGHTS_AND_BATCH')
    return _seal({'schema_version':SCHEMA+'_task','target_certificate_sha256':cert['contract_sha256'],
        'target_contract_sha256':spec['contract_sha256'],'horizon_minutes':spec['horizon_minutes'],
        'coordinate_names':list(COORDINATE_NAMES),**{k:cert[k] for k in ('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
        'target_array_headers':cert['array_headers'],'nominal_batch_rows':nominal_batch_rows,
        'head_horizon_weights':[[float(v) for v in row] for row in head_horizon_weights],
        'loss':'TRAIN_rows_over_nominal_batch_rows_times_sum_fixed_weights_SSE_over_frozen_TRAIN_known_counts_RMS_squared',
        'partial_null_heads':'zero_direct_loss_gradient_no_present_head_renormalization',
        'all_null_batch':'consume_cursor_no_optimizer_scheduler_EMA_update',
        'horizon_is_not_hold_rule':True,'future_target_metadata_as_forward_input':False,'training_admitted':False})


def _factory(means):
    a=np.asarray(means,np.float64);_need(a.ndim==2 and a.shape[1]==7 and np.isfinite(a).all(), 'FACTORY_MEANS')
    gaps=a[:,[3,6]]-a[:,[2,5]]
    _need(np.all(a[:,[2,5]]>=0) and np.all(gaps>=0), 'FACTORY_NONNEGATIVE_LOWER_AND_GAPS')
    latent=a.copy();latent[:,[2,5]]=np.sqrt(a[:,[2,5]]);latent[:,[3,6]]=np.sqrt(gaps)
    with np.errstate(over='ignore',invalid='ignore'):latent=latent.astype(np.float32)
    decoded=latent.copy();decoded[:,2]=latent[:,2]*latent[:,2];decoded[:,3]=decoded[:,2]+latent[:,3]*latent[:,3]
    decoded[:,5]=latent[:,5]*latent[:,5];decoded[:,6]=decoded[:,5]+latent[:,6]*latent[:,6]
    _need(np.isfinite(latent).all() and np.isfinite(decoded).all(), 'FINITE_F32_FACTORY')
    return latent.tolist(),decoded.tolist(),(decoded[:,[3,6]]-decoded[:,[2,5]]).tolist(),(gaps==0).tolist()


def fit_statistics(*,targets,target_certificate,task_contract):
    cert=_sealed(target_certificate,'CERTIFICATE_SEAL');task=_sealed(task_contract,'TASK_SEAL')
    expected=make_task_contract(cert,nominal_batch_rows=task['nominal_batch_rows'],head_horizon_weights=task['head_horizon_weights'])
    _need(task==expected,'TASK_EXACT_CERTIFICATE_BINDING')
    validate_model_arrays(targets,horizon_minutes=task['horizon_minutes'],lower_ns=task['lower_ns'],upper_ns=task['fit_cutoff_ns'])
    _need(_headers(targets)==cert['array_headers'],'STATISTICS_EXACT_TARGET_BYTES')
    h=len(task['horizon_minutes']);means=[];rms=[];counts=targets['target_mask'].sum(axis=0,dtype=np.int64);blocked=[]
    for j in range(h):
        mr=[];rr=[]
        for c in range(7):
            a=targets['target_atr'][:,j,c][targets['target_mask'][:,j,c]]
            mean=float(np.mean(a,dtype=np.float64)) if len(a) else None
            scale=float(np.sqrt(np.mean(a*a,dtype=np.float64))) if len(a) else None
            _need(mean is None or math.isfinite(mean),'FINITE_TRAIN_MEAN');_need(scale is None or math.isfinite(scale),'FINITE_TRAIN_RMS')
            if scale is None or scale==0:blocked.append({'horizon_index':j,'coordinate_index':c,'reason':'NO_KNOWN_TARGET' if scale is None else 'ZERO_RMS'})
            mr.append(mean);rr.append(scale)
        means.append(mr);rms.append(rr)
    factory=_factory(means) if not blocked else (None,None,None,None)
    status='QUALIFIED' if not blocked else 'BLOCKED_UNSUPPORTED_OR_ZERO_RMS'
    if not blocked:
        decoded=np.asarray(factory[1],np.float64);decoded_gaps=np.asarray(factory[2],np.float64);a=np.asarray(means,np.float64)
        for j in range(h):
            for side,(lo,hi) in enumerate(((2,3),(5,6))):
                if a[j,lo]>0 and decoded[j,lo]==0:blocked.append({'horizon_index':j,'coordinate_index':lo,'reason':'POSITIVE_LOWER_MEAN_COLLAPSED_F32'})
                if a[j,hi]-a[j,lo]>0 and decoded_gaps[j,side]==0:blocked.append({'horizon_index':j,'coordinate_index':hi,'reason':'POSITIVE_MEAN_GAP_COLLAPSED_F32'})
        if blocked:status='BLOCKED_FACTORY_F32_DEGENERACY'
    return _seal({'schema_version':SCHEMA+'_FIT_statistics','status':status,
        'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        'target_contract_sha256':task['target_contract_sha256'],'horizon_minutes':task['horizon_minutes'],'coordinate_names':list(COORDINATE_NAMES),
        **{k:task[k] for k in ('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
        'target_array_headers':cert['array_headers'],'known_counts':counts.tolist(),'unknown_counts':(task['rows']-counts).tolist(),
        'fit_mean_atr_float64':means,'fit_rms_atr_float64':rms,'blocked_heads':blocked,
        'factory_latent_bias_float32':factory[0],'factory_decoded_mean_atr_float32':factory[1],
        'factory_decoded_MAE_gaps_float32':factory[2],'factory_exact_zero_mean_gaps':factory[3],
        'FIT_population_count':1,'target_statistics_fits':1,'input_normalization_refit':False,'SCORE_statistics':False,
        'epsilon_used':False,'clipping_used':False,'model_constructions':0,'NN_forwards':0,'TEST_rows':0})


def require_model_data(task_contract,target_certificate,fit_statistics):
    cert=_sealed(target_certificate,'CERTIFICATE_SEAL');task=_sealed(task_contract,'TASK_SEAL');stats=_sealed(fit_statistics,'STATISTICS_SEAL')
    _need(task==make_task_contract(cert,nominal_batch_rows=task['nominal_batch_rows'],head_horizon_weights=task['head_horizon_weights']), 'TASK_CERTIFICATE_BINDING')
    h=len(task['horizon_minutes'])
    _need(stats.get('schema_version')==SCHEMA+'_FIT_statistics' and stats.get('status')=='QUALIFIED'
        and stats.get('task_contract_sha256')==task['contract_sha256'] and stats.get('target_certificate_sha256')==cert['contract_sha256']
        and all(stats.get(k)==task[k] for k in ('target_contract_sha256','horizon_minutes','coordinate_names','rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256'))
        and stats.get('target_array_headers')==cert['array_headers'] and stats.get('known_counts')==cert['known_counts']
        and stats.get('unknown_counts')==cert['unknown_counts'] and stats.get('blocked_heads')==[]
        and stats.get('FIT_population_count')==stats.get('target_statistics_fits')==1
        and all(stats.get(k) is False for k in ('input_normalization_refit','SCORE_statistics','epsilon_used','clipping_used'))
        and all(stats.get(k)==0 for k in ('model_constructions','NN_forwards','TEST_rows')), 'QUALIFIED_FROZEN_TRAIN_STATISTICS')
    counts=np.asarray(stats['known_counts']);means=np.asarray(stats['fit_mean_atr_float64']);rms=np.asarray(stats['fit_rms_atr_float64'])
    _need(counts.shape==means.shape==rms.shape==(h,7) and np.all(counts>0)
        and np.issubdtype(counts.dtype,np.integer) and np.all(counts<=task['rows'])
        and np.isfinite(means).all() and np.isfinite(rms).all() and np.all(rms>0), 'POSITIVE_SUPPORTED_ALL_HEADS')
    factory=_factory(stats['fit_mean_atr_float64'])
    for k,v in zip(('factory_latent_bias_float32','factory_decoded_mean_atr_float32','factory_decoded_MAE_gaps_float32','factory_exact_zero_mean_gaps'),factory):
        _need(stats.get(k)==v,'FACTORY_METADATA_PARITY:'+k)
    return task,cert,stats
