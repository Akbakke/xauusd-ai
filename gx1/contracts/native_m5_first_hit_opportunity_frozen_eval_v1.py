"""Honest June development targets and frozen first-hit evaluation metadata.

Pure supplied-array/JSON operations. Original TRAIN model tuple and statistics
remain sealed; no IO, Torch, data fitting or launch work at import.
"""
from __future__ import annotations
import copy,math
from pathlib import Path
import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as original
from gx1.contracts import native_m5_horizon_path_targets_v1 as source
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as old_execution

SCHEMA='gx1_native_m5_first_hit_opportunity_frozen_eval_v1_plan'
TARGET_SCHEMA='gx1_native_m5_first_hit_opportunity_frozen_eval_v1'
MODEL_FUNCTION='native_m5_first_hit_opportunity'
WORKER='gx1/audit/native_m5_first_hit_opportunity_frozen_eval_v1.py'
MODULE='gx1.audit.native_m5_first_hit_opportunity_frozen_eval_v1'
PREFIX='GX1_NATIVE_M5_FIRST_HIT_DEV_JUNE'
REPO=old_execution.REPO
EVIDENCE=old_execution.EVIDENCE
ROLES=('data','frozen')
NAMES={'data':'M5_FIRST_HIT_DEV_JUNE_DATA_20261207_001','frozen':'M5_FIRST_HIT_DEV_JUNE_FROZEN_20261207_002'}
SCOPE={'path':str(EVIDENCE/'M5_FIRST_HIT_DEV_JUNE_FROZEN_SOURCE_SCOPE_20261207_001.json'),'sha256':'840d5b3cdc5f6d9621cfd14a3aec8cc4bfb95d71576649c00065d56e840f8399'}
SCOPE_VALUE_SHA256='e8a906e51864fb045e510ae77a7f2ed2f09f15ef290df8676444dd4bcaacaffa'
LOWER_NS,UPPER_NS,TRAIN_UPPER_NS=1780272000000000000,1782864000000000000,1767225600000000000
REGISTERED_ROWS=6024
HORIZONS=list(range(5,241,5))
BATCH_ROWS=96
SOURCE_KEYS=source.TARGET_KEYS
TARGET_KEYS=original.TARGET_KEYS
LOGIT_KEY='m5_first_hit_hazard_logits'
MARK_KEY='m5_first_hit_risk_mean_atr'
VALID_KEY='m5_first_hit_prediction_valid'
PREDICTION_KEYS=('issue_ns','source_rows',LOGIT_KEY,MARK_KEY,VALID_KEY)
ZERO_WORK=('optimizer_constructions','optimizer_updates','backward_calls','direct_loss_autograd_calls','model_fits',
 'normalization_fits','target_statistics_fits','prior_fits','calibration_fits','EMA_updates','scheduler_updates','HPO_trials',
 'raw_feature_materializations','TRAIN_rows','M1_rows','GC_rows','TEST_rows')


def need(ok,reason):
    if not bool(ok):raise ValueError('FIRST_HIT_DEV_FROZEN_'+reason)


def _seal(value):return source._seal(value)


def _sealed(value,reason):
    need(type(value)is dict and value.get('contract_sha256')==source._sha({k:v for k,v in value.items()if k!='contract_sha256'}),reason)
    return value


def _scope(value):
    need(type(value)is dict and set(value)=={'reference','value'}and value['reference']==SCOPE
         and source._sha(value['value'])==SCOPE_VALUE_SHA256,'EXACT_SOURCE_SCOPE')
    return value['value']


def _headers(value,spec):
    need(type(value)is dict and set(value)==set(spec),'EXACT_HEADER_KEYS')
    for key,(shape,dtype)in spec.items():
        h=value[key]
        need(type(h)is dict and set(h)=={'shape','dtype','sha256'}and h['shape']==shape and h['dtype']==dtype
             and type(h['sha256'])is str and len(h['sha256'])==64 and all(c in'0123456789abcdef'for c in h['sha256']),'HEADER:'+key)
    return value


def _source_spec(n):
    return {key:([n]if key in('issue_ns','source_rows')else[n,48,7],'<i8'if key in('issue_ns','source_rows','target_available_ns')else'|b1'if key=='target_mask'else'<f8')for key in SOURCE_KEYS}


def _target_spec(n):
    return {key:([n]if key in('issue_ns','source_rows')else[n,2,2]if key=='risk_mark_atr'else[n,2],
        '<i8'if key in('issue_ns','source_rows','risk_mark_available_ns','risk_prefix_available_ns')else'<i2'if key.endswith('lead')else'<f8'if key=='risk_mark_atr'else'|i1')for key in TARGET_KEYS}


def _counts(value,n,columns,reason):
    need(type(value)is list and len(value)==48 and all(type(row)is list and len(row)==columns
        and all(type(v)is int and 0<=v<=n for v in row)for row in value),reason)
    return np.asarray(value,np.int64)


def _source_domain(arrays):
    n=source.validate_model_arrays(arrays,horizon_minutes=HORIZONS,lower_ns=LOWER_NS,upper_ns=UPPER_NS)
    need(n==REGISTERED_ROWS,'ALL_REGISTERED_DEV_ISSUES')
    opened=original.declared_open_mask(arrays['issue_ns'],HORIZONS);seen=np.zeros(n,bool)
    for j in range(48):
        seen|=opened[:,j];need(np.all(seen[arrays['target_mask'][:,j,1]]),'SOURCE_NONEMPTY_PATH')
    return n,opened


def make_source_certificate(arrays,source_ref):
    """Certify generated canonical source5 as DEV; never call TRAIN cert wrappers."""
    n,_=_source_domain(arrays);ref=source._ref(source_ref)
    need(Path(ref['path']).name=='DEV_JUNE_SOURCE_TARGETS.npz','OWN_DEV_SOURCE_ARCHIVE')
    headers=original._headers(arrays);known=arrays['target_mask'].sum(axis=0,dtype=np.int64)
    return _seal({'schema_version':TARGET_SCHEMA+'_source_certificate','population_role':'DEV_JUNE2026',
        'target_contract_sha256':source.contract(HORIZONS)['contract_sha256'],'horizon_minutes':HORIZONS.copy(),
        'coordinate_names':list(source.COORDINATE_NAMES),'rows':n,'lower_ns':LOWER_NS,'upper_ns':UPPER_NS,
        'observation_cutoff_ns':UPPER_NS,'source_ref':ref,'array_headers':headers,
        'issue_ns_sha256':headers['issue_ns']['sha256'],'source_rows_sha256':headers['source_rows']['sha256'],
        'known_counts':known.tolist(),'unknown_counts':(n-known).tolist(),
        'input_normalization_refit':False,'target_statistics_fits':0,'normalization_fits':0,'model_constructions':0,'NN_forwards':0,'TEST_rows':0})


def _require_source_certificate(value):
    c=_sealed(value,'DEV_SOURCE_CERTIFICATE_SEAL');n=c.get('rows')
    need(c.get('schema_version')==TARGET_SCHEMA+'_source_certificate'and c.get('population_role')=='DEV_JUNE2026'
        and type(n)is int and n==REGISTERED_ROWS and c.get('lower_ns')==LOWER_NS and c.get('upper_ns')==c.get('observation_cutoff_ns')==UPPER_NS
        and c.get('horizon_minutes')==HORIZONS and c.get('coordinate_names')==list(source.COORDINATE_NAMES)
        and c.get('target_contract_sha256')==source.contract(HORIZONS)['contract_sha256']and 'fit_cutoff_ns'not in c
        and c.get('input_normalization_refit')is False
        and all(type(c.get(k))is int and c[k]==0 for k in('target_statistics_fits','normalization_fits','model_constructions','NN_forwards','TEST_rows')),'HONEST_DEV_SOURCE_IDENTITY')
    ref=source._ref(c['source_ref']);need(Path(ref['path']).name=='DEV_JUNE_SOURCE_TARGETS.npz','OWN_DEV_SOURCE_ARCHIVE')
    headers=_headers(c['array_headers'],_source_spec(n))
    need(all(c.get(k+'_sha256')==headers[k]['sha256']for k in('issue_ns','source_rows')),'SOURCE_AXIS_HEADERS')
    known=_counts(c['known_counts'],n,7,'SOURCE_KNOWN_COUNTS');unknown=_counts(c['unknown_counts'],n,7,'SOURCE_UNKNOWN_COUNTS')
    need(np.array_equal(known+unknown,np.full((48,7),n))and np.all(known[:,1:]==known[:,1:2]),'SOURCE_SUPPORT_TOTALS')
    return c


def metadata(*,task_contract,FIT_target_certificate,fit_statistics,source_certificate,source_certificate_ref,scope):
    """Bind original TRAIN tuple and honest source5 metadata without payload IO."""
    task,fit,stats=original.require_model_data(task_contract,FIT_target_certificate,fit_statistics);authorized=_scope(scope)
    c=_require_source_certificate(source_certificate);ref=source._ref(source_certificate_ref)
    need(task['fit_cutoff_ns']==TRAIN_UPPER_NS and task['horizon_minutes']==HORIZONS and task['nominal_batch_rows']==BATCH_ROWS
        and authorized['raw_source']['metadata_registered_June_price_fact_rows']==c['rows'],'UNCHANGED_TRAIN_AND_REGISTERED_DEV')
    return _seal({'schema_version':TARGET_SCHEMA+'_contract','population_role':'DEV_JUNE2026','scope_authorization':copy.deepcopy(SCOPE),
        'scope_value_sha256':SCOPE_VALUE_SHA256,'source_certificate':copy.deepcopy(c),'source_certificate_ref':ref,
        'fit_task_contract_sha256':task['contract_sha256'],'fit_target_certificate':copy.deepcopy(fit),
        'fit_statistics_contract_sha256':stats['contract_sha256'],'frozen_TRAIN_upper_ns':TRAIN_UPPER_NS,
        'frozen_TRAIN_hazard_exposure_counts':copy.deepcopy(stats['hazard_exposure_counts']),
        'frozen_TRAIN_event_counts':copy.deepcopy(stats['event_counts']),
        **{k:copy.deepcopy(c[k])for k in('rows','lower_ns','upper_ns','observation_cutoff_ns','horizon_minutes','issue_ns_sha256','source_rows_sha256')},
        'side_order':list(original.SIDE_ORDER),'mark_order':list(original.MARK_ORDER),'nominal_batch_rows':BATCH_ROWS,
        'evaluation_trajectory_denominator':2*c['rows'],'target_contract_sha256':original._definition(HORIZONS)['contract_sha256'],
        'threshold_issue_M5_ATR14':0.5,'target_statistics_fits':0,'normalization_fits':0,'TEST_rows':0,
        'input_normalization_refit':False,'all_issue_axis_and_UNKNOWN_preserved':True,'June_is_reused_development':True})


def _require_contract(value):
    c=_sealed(value,'DEV_CONTRACT_SEAL');s=_require_source_certificate(c['source_certificate'])
    need(c.get('schema_version')==TARGET_SCHEMA+'_contract'and c.get('population_role')=='DEV_JUNE2026'
        and c.get('scope_authorization')==SCOPE and c.get('scope_value_sha256')==SCOPE_VALUE_SHA256
        and c.get('frozen_TRAIN_upper_ns')==TRAIN_UPPER_NS and c.get('nominal_batch_rows')==BATCH_ROWS
        and all(c.get(k)==s[k]for k in('rows','lower_ns','upper_ns','observation_cutoff_ns','horizon_minutes','issue_ns_sha256','source_rows_sha256'))
        and c.get('evaluation_trajectory_denominator')==2*c['rows']and c.get('side_order')==list(original.SIDE_ORDER)
        and c.get('mark_order')==list(original.MARK_ORDER)and c.get('target_contract_sha256')==original._definition(HORIZONS)['contract_sha256']
        and c.get('threshold_issue_M5_ATR14')==0.5 and c.get('input_normalization_refit')is False
        and c.get('all_issue_axis_and_UNKNOWN_preserved')is c.get('June_is_reused_development')is True
        and all(type(c.get(k))is int and c[k]==0 for k in('target_statistics_fits','normalization_fits','TEST_rows')),'DEV_CONTRACT_IDENTITY')
    source._ref(c['source_certificate_ref'])
    return c


def batch_support(arrays,opened,train_exposure,train_events):
    """Own DEV cohorts; every actual B96 panel must satisfy immutable loss bounds."""
    n=len(arrays['issue_ns']);need(opened.dtype==np.bool_ and opened.shape==(n,48),'DECLARED_OPEN_AXES')
    te=np.asarray(train_exposure,np.int64);tv=np.asarray(train_events,np.int64)
    need(te.shape==tv.shape==(48,2)and np.all((tv>0)&(tv<te)),'FROZEN_TRAIN_SUPPORT')
    lead=np.arange(1,49)[None,:,None];end=arrays['risk_end_lead'];event=arrays['event_lead']
    total_e=np.zeros((48,2),np.int64);total_v=np.zeros_like(total_e);max_e=np.zeros_like(total_e);max_v=np.zeros_like(total_e)
    result={'nominal_batch_rows':96,'batches':(n+95)//96,'tail_rows':n-((n+95)//96-1)*96,'any_risk_by_batch':[],
        'risk_cells_by_batch':[],'exact_events_by_batch':[]}
    for left in range(0,n,96):
        e=(opened[left:left+96,:,None]&(lead<=end[left:left+96,None,:])).sum(axis=0,dtype=np.int64)
        v=((lead==event[left:left+96,None,:])&(event[left:left+96,None,:]>0)).sum(axis=0,dtype=np.int64)
        need(np.all(e<=te)and np.all(v<=tv)and np.all(v<=e),'DEV_BATCH_EXCEEDS_FROZEN_TRAIN_SUPPORT')
        total_e+=e;total_v+=v;max_e=np.maximum(max_e,e);max_v=np.maximum(max_v,v)
        result['any_risk_by_batch'].append(bool(e.any()));result['risk_cells_by_batch'].append(int(e.sum()));result['exact_events_by_batch'].append(int(v.sum()))
    result.update(hazard_exposure_counts=total_e.tolist(),event_counts=total_v.tolist(),mark_counts=total_v.tolist(),
        maximum_batch_hazard_exposure_counts=max_e.tolist(),maximum_batch_event_counts=max_v.tolist(),all_actual_batches_within_frozen_TRAIN_support=True,
        all_null_batches=sum(not x for x in result['any_risk_by_batch']),evaluation_trajectory_denominator=2*n)
    return result


def project(*,source_arrays,source_certificate,contract,source_ref=None):
    c=_require_contract(contract);need(source_certificate==c['source_certificate'],'EXACT_DEV_SOURCE_CERTIFICATE')
    _,opened=_source_domain(source_arrays)
    need(original._headers(source_arrays)==source_certificate['array_headers']
        and source_arrays['target_mask'].sum(axis=0,dtype=np.int64).tolist()==source_certificate['known_counts'],'DEV_SOURCE_BYTES_AND_COUNTS')
    out=original.derive_prefix_ledger_arrays(source_arrays,horizon_minutes=HORIZONS,declared_open=opened)
    original.validate_prefix_ledger_arrays(out,expected_rows=c['rows'],horizon_minutes=HORIZONS,lower_ns=LOWER_NS,
        observation_cutoff_ns=UPPER_NS,issue_ns_sha256=c['issue_ns_sha256'],source_rows_sha256=c['source_rows_sha256'])
    support=batch_support(out,opened,c['frozen_TRAIN_hazard_exposure_counts'],c['frozen_TRAIN_event_counts'])
    cert=None if source_ref is None else make_target_certificate(out,c,source_ref)
    proof={'schema_version':TARGET_SCHEMA+'_projection','evaluation_contract_sha256':c['contract_sha256'],
        'target_certificate_sha256':None if cert is None else cert['contract_sha256'],'batch_support':support,'all_issue_axis_and_UNKNOWN_preserved':True,
        'source5_headers':source_certificate['array_headers'],'compact9_headers':original._headers(out),'source5_arrays_decoded':5,'compact9_arrays_written':9,
        'new_fit_statistics_created':False,'input_normalization_refit':False,'target_statistics_fits':0,'NN_forwards':0}
    return out,cert,proof



def make_target_certificate(arrays,contract,source_ref):
    c=_require_contract(contract)
    original.validate_prefix_ledger_arrays(arrays,expected_rows=c['rows'],horizon_minutes=HORIZONS,lower_ns=LOWER_NS,
        observation_cutoff_ns=UPPER_NS,issue_ns_sha256=c['issue_ns_sha256'],source_rows_sha256=c['source_rows_sha256'])
    support=batch_support(arrays,original.declared_open_mask(arrays['issue_ns'],HORIZONS),c['frozen_TRAIN_hazard_exposure_counts'],c['frozen_TRAIN_event_counts'])
    ref=source._ref(source_ref);need(Path(ref['path']).name=='DEV_JUNE_TARGETS.npz','OWN_DEV_COMPACT_ARCHIVE')
    cert=_seal({'schema_version':TARGET_SCHEMA+'_target_certificate','population_role':'DEV_JUNE2026','evaluation_contract':c,
        'evaluation_contract_sha256':c['contract_sha256'],'source_ref':ref,'array_headers':original._headers(arrays),
        **{k:copy.deepcopy(c[k])for k in('rows','lower_ns','upper_ns','observation_cutoff_ns','horizon_minutes','side_order','mark_order','issue_ns_sha256','source_rows_sha256')},
        'batch_support':support,'input_normalization_refit':False,'target_statistics_fits':0,'normalization_fits':0,'NN_forwards':0,'model_constructions':0,'TEST_rows':0})
    return cert


def _require_support(support,c):
    n=c['rows'];batches=(n+95)//96
    need(type(support)is dict and type(support.get('nominal_batch_rows'))is int and support['nominal_batch_rows']==96
        and type(support.get('batches'))is int and support['batches']==batches
        and type(support.get('tail_rows'))is int and support['tail_rows']==n-(batches-1)*96
        and type(support.get('evaluation_trajectory_denominator'))is int and support['evaluation_trajectory_denominator']==2*n
        and support.get('all_actual_batches_within_frozen_TRAIN_support')is True,'QUALIFIED_DEV_BATCH_SUPPORT')
    e=_counts(support['hazard_exposure_counts'],n,2,'DEV_EXPOSURE_COUNTS');v=_counts(support['event_counts'],n,2,'DEV_EVENT_COUNTS')
    m=_counts(support['mark_counts'],n,2,'DEV_MARK_COUNTS');me=_counts(support['maximum_batch_hazard_exposure_counts'],96,2,'DEV_BATCH_EXPOSURE')
    mv=_counts(support['maximum_batch_event_counts'],96,2,'DEV_BATCH_EVENTS')
    need(np.all(v<=e)and np.all(v.sum(axis=0)<=n)and np.array_equal(m,v)and np.all(mv<=me)
        and np.all(me<=e)and np.all(mv<=v)and np.all(me<=np.asarray(c['frozen_TRAIN_hazard_exposure_counts']))
        and np.all(mv<=np.asarray(c['frozen_TRAIN_event_counts'])),'DEV_SUPPORT_AND_TRAIN_BOUNDS')
    flags=support['any_risk_by_batch'];risk=support['risk_cells_by_batch'];events=support['exact_events_by_batch']
    need(type(flags)is list and len(flags)==batches and all(type(x)is bool for x in flags)
        and type(risk)is list and type(events)is list and len(risk)==len(events)==batches
        and all(type(x)is int and 0<=x<=96*48*2 for x in risk)
        and all(type(x)is int and 0<=x<=192 for x in events)
        and flags==[x>0 for x in risk]and sum(risk)==int(e.sum())and sum(events)==int(v.sum())
        and type(support.get('all_null_batches'))is int and support['all_null_batches']==sum(not x for x in flags),'DEV_BATCH_COUNT_CLOSURE')
    return support


def require_score_data(task_contract,target_certificate,fit_statistics,*,targets=None):
    cert=_sealed(target_certificate,'DEV_CERTIFICATE_SEAL');c=_require_contract(cert['evaluation_contract'])
    task,fit,stats=original.require_model_data(task_contract,c['fit_target_certificate'],fit_statistics)
    need(task['contract_sha256']==c['fit_task_contract_sha256']and stats['contract_sha256']==c['fit_statistics_contract_sha256']
        and stats['hazard_exposure_counts']==c['frozen_TRAIN_hazard_exposure_counts']and stats['event_counts']==c['frozen_TRAIN_event_counts']
        and cert.get('schema_version')==TARGET_SCHEMA+'_target_certificate'and cert.get('population_role')=='DEV_JUNE2026'
        and cert.get('evaluation_contract_sha256')==c['contract_sha256']
        and all(cert.get(k)==c[k]for k in('rows','lower_ns','upper_ns','observation_cutoff_ns','horizon_minutes','side_order','mark_order','issue_ns_sha256','source_rows_sha256'))
        and cert.get('input_normalization_refit')is False and 'fit_cutoff_ns'not in cert
        and all(type(cert.get(k))is int and cert[k]==0 for k in('target_statistics_fits','normalization_fits','NN_forwards','model_constructions','TEST_rows')),'DEV_SCORE_IDENTITY')
    need(Path(source._ref(cert['source_ref'])['path']).name=='DEV_JUNE_TARGETS.npz','OWN_DEV_COMPACT_ARCHIVE')
    headers=_headers(cert['array_headers'],_target_spec(c['rows']))
    need(all(headers[k]['sha256']==c[k+'_sha256']for k in('issue_ns','source_rows')),'DEV_COMPACT_AXIS_HEADERS')
    support=_require_support(cert['batch_support'],c)
    if targets is not None:
        original.validate_prefix_ledger_arrays(targets,expected_rows=c['rows'],horizon_minutes=HORIZONS,lower_ns=LOWER_NS,
            observation_cutoff_ns=UPPER_NS,issue_ns_sha256=c['issue_ns_sha256'],source_rows_sha256=c['source_rows_sha256'])
        need(original._headers(targets)==headers and batch_support(targets,original.declared_open_mask(targets['issue_ns'],HORIZONS),
            stats['hazard_exposure_counts'],stats['event_counts'])==support,'EXACT_DEV_SCORE_BYTES_AND_SUPPORT')
    return task,cert,stats


def score_report(total,*,targets,task_contract,target_certificate,fit_statistics,initial_model_contract):
    """Reuse immutable loss component SUMS, but divide by DEV's own all-issue 2N."""
    _,cert,stats=require_score_data(task_contract,target_certificate,fit_statistics,targets=targets)
    initial=_sealed(initial_model_contract,'INITIAL_MODEL_CONTRACT_SEAL')
    need(initial.get('schema_version')=='gx1_native_m5_first_hit_opportunity_v1'and initial.get('model_function')==MODEL_FUNCTION
        and initial.get('task_contract_sha256')==task_contract['contract_sha256']
        and initial.get('target_certificate_sha256')==cert['evaluation_contract']['fit_target_certificate']['contract_sha256']
        and initial.get('fit_statistics_sha256')==stats['contract_sha256']
        and initial.get('factory_latent_bias_float32')==stats['factory_latent_bias_float32']
        and initial.get('factory_decoded_mark_mean_atr_float32')==stats['factory_decoded_mark_mean_atr_float32'],'AUTHENTICATED_INITIAL_F32_FACTORY')
    support=cert['batch_support'];exposure=np.asarray(support['hazard_exposure_counts'],np.int64);events=np.asarray(support['event_counts'],np.int64)
    for key in('hazard_exposure_counts','event_counts','mark_counts'):
        need(np.array_equal(np.asarray(total[key]),np.asarray(support[key])),'DEV_COMPONENT_COHORTS:'+key)
    rms=np.asarray(stats['global_mark_rms_atr_float64'],np.float64);denominator=2*cert['rows']
    def packet(nll,raw_h,global_raw=None,global_normalized=None):
        need(nll.shape==(48,2)and raw_h.shape==(48,2,2)and np.isfinite(nll).all()and np.isfinite(raw_h).all()
            and np.all(nll>=0)and np.all(raw_h>=0),'FINITE_NONNEGATIVE_COMPONENT_SUMS')
        normalized_h=raw_h/(rms[None]**2);raw=raw_h.sum(axis=0)if global_raw is None else np.asarray(global_raw,np.float64)
        normalized=normalized_h.sum(axis=0)if global_normalized is None else np.asarray(global_normalized,np.float64)
        need(raw.shape==normalized.shape==(2,2)and np.isfinite(raw).all()and np.isfinite(normalized).all()and np.all(raw>=0)and np.all(normalized>=0),'GLOBAL_COMPONENT_SUMS')
        numerator=math.fsum(nll.flat)+0.5*math.fsum(normalized.flat)
        return {'observed_prefix_NLL_sums':nll.tolist(),'hazard_exposure_counts':exposure.tolist(),'event_counts':events.tolist(),'mark_counts':events.tolist(),
            'per_horizon_raw_mark_squared_sums':raw_h.tolist(),'per_horizon_normalized_mark_squared_sums':normalized_h.tolist(),
            'raw_mark_squared_sums':raw.tolist(),'normalized_mark_squared_sums':normalized.tolist(),
            'numerator':numerator,'denominator':denominator,'objective':numerator/denominator,'aggregation':'component_SUMS_divided_by_own_2N'}
    model=packet(np.asarray(total['observed_prefix_NLL_sums'],np.float64),np.asarray(total['per_horizon_raw_mark_squared_sums'],np.float64),total['raw_mark_squared_sums'],total['normalized_mark_squared_sums']);closures=[]
    for key in('raw_mark_squared_sums','normalized_mark_squared_sums'):
        hkey='per_horizon_'+key;actual=np.asarray(model[hkey],np.float64).sum(axis=0);expected=np.asarray(total[key],np.float64)
        need(expected.shape==(2,2)and np.isfinite(expected).all(),'GLOBAL_COMPONENT_AXES')
        bound=8*np.finfo(np.float64).eps*np.maximum(events.sum(axis=0)[:,None],1)*np.maximum(1,np.maximum(np.abs(actual),np.abs(expected)))
        need(np.all(np.abs(actual-expected)<=bound),'PER_H_GLOBAL_COMPONENT_CLOSURE')
        closures.append({'component':key,'residual':(actual-expected).tolist(),'absolute_roundoff_bound':bound.tolist(),'within_bound':True})
    reference_raw={key:np.zeros((48,2,2),np.float64)for key in('frozen_TRAIN_F64_constant','own_INITIAL_F32')}
    for side in range(2):
        for j in range(48):
            use=targets['event_lead'][:,side]==j+1;truth=targets['risk_mark_atr'][use,side]
            for key,means in(('frozen_TRAIN_F64_constant',stats['mark_mean_atr_float64']),('own_INITIAL_F32',initial['factory_decoded_mark_mean_atr_float32'])):
                residual=np.asarray(means,np.float64)[j,side]-truth;reference_raw[key][j,side]=np.sum(residual*residual,axis=0,dtype=np.float64)
    p=np.asarray(stats['hazard_probability_float64'],np.float64);z=np.asarray(initial['factory_latent_bias_float32'],np.float32)[...,0].astype(np.float64)
    f64_nll=-events*np.log(p)-(exposure-events)*np.log1p(-p)
    f32_nll=events*np.logaddexp(0.,-z)+(exposure-events)*np.logaddexp(0.,z)
    return {'schema_version':TARGET_SCHEMA+'_frozen_observed_prefix_scores','population_role':'DEV_JUNE2026','rows':cert['rows'],
        'horizon_minutes':HORIZONS.copy(),'side_order':list(original.SIDE_ORDER),'mark_order':list(original.MARK_ORDER),
        'references':{'model_F32':model,'frozen_TRAIN_F64_constant':packet(f64_nll,reference_raw['frozen_TRAIN_F64_constant']),
            'own_INITIAL_F32':packet(f32_nll,reference_raw['own_INITIAL_F32'])},'per_H_global_mark_SSE_closures':closures,
        'evaluation_all_null_batches':support['all_null_batches'],'all_issue_axis_and_UNKNOWN_preserved':True,'true_event_marks_only':True,
        'predicted_probability_weight_on_mark_loss':False,'batch_scaled_losses_averaged':False,'TRAIN_statistics_unchanged':True,
        'reference_cohorts_are_own_DEV_not_copied_TRAIN_scores':True,'INITIAL_F32_reference_is_authenticated_factory_values_not_GPU_replay':True,
        'target_statistics_fits':0,'normalization_fits':0,'June_is_reused_development':True,'generalization_or_economic_edge_proven':False}


COMMON_INPUTS={'scope_authorization','task_contract','target_certificate','fit_statistics','feature_snapshot','feature_archive',
 'normalization','input_binding','recipe_reference','initial_result','initial_terminal','parent_scientific_plan',
 'parent_scientific_terminal','parent_scientific_review','checkpoint_receipt','target_extraction_compatibility'}
INPUTS={'data':COMMON_INPUTS|{'raw_plan','raw_result','raw_tape'},'frozen':COMMON_INPUTS|{'checkpoint','eval_data_plan',
 'eval_data_result','eval_data_terminal','eval_contract','eval_source_certificate','eval_certificate','eval_arrays','eval_qualification'}}
OUTPUTS={'data':['CLAIM.json','RESULT.json','TERMINAL.json','DEV_JUNE_SOURCE_TARGETS.npz','DEV_JUNE_TARGETS.npz',
 'DEV_JUNE_SOURCE_CERTIFICATE.json','DEV_JUNE_TARGET_CERTIFICATE.json','EVALUATION_CONTRACT.json','DATA_QUALIFICATION.json'],
 'frozen':['CLAIM.json','RESULT.json','TERMINAL.json','DEV_JUNE.npz','DEV_JUNE_SCORE.json','CHECKPOINT_AUTHENTICATION.json','INPUT_QUALIFICATION.json']}


def profile(role):
    need(type(role)is str and role in ROLES,'ROLE')
    return 'native_m5_first_hit_dev_june_data_v1'if role=='data'else'native_m5_first_hit_dev_june_frozen_cuda_v1'


def execution_profile(role):
    profile(role)
    if role=='data':return {'class':'producer','device':'cpu','memory':'12G','swap':'512M','cpu_affinity':list(range(8)),
        'numerical_threads':1,'tasks_max':64,'outer_seconds':900,'internal_seconds':870,'kill_after_seconds':10}
    return old_execution.execution_profile('initial',1800)


def role_limits(role,rows):
    profile(role);need(type(rows)is int and rows>0,'QUALIFIED_DEV_ROWS')
    value=dict.fromkeys(old_execution.INITIAL_LIMITS,0);value.update(dict.fromkeys(ZERO_WORK,0))
    value.update(dict.fromkeys(('DEV_rows','raw_tape_decodes','raw_arrays_decoded','full_input_qualifications','source_target_projections',
        'compact_target_projections','target_archive_writes','target_archive_readbacks','target_prepublication_validations'),0))
    value.update(DEV_rows=rows,context_loads=1,feature_archive_decodes=1,feature_arrays_decoded=27,full_input_qualifications=1)
    if role=='data':value.update(raw_tape_decodes=1,raw_arrays_decoded=64,source_target_projections=1,compact_target_projections=1,
        target_archive_writes=2,target_archive_readbacks=2,target_prepublication_validations=2)
    else:value.update(model_constructions=1,model_restores=1,checkpoint_loads=1,NN_forwards=(rows+95)//96,
        provider_packet_gathers=(rows+95)//96,forward_rows=rows,target_archive_decodes=1,target_arrays_decoded=9,
        prediction_archive_writes=1,prediction_archive_readbacks=1,prediction_prepublication_validations=1,score_calls=1)
    return value


def required_limits(role,rows):return role_limits(role,rows)


def output_names(role):profile(role);return sorted(OUTPUTS[role])


def physical_io(plan):
    role=plan.get('role');profile(role);root=EVIDENCE/NAMES[role]
    need(plan.get('name')==NAMES[role]and plan.get('output_root')==str(root),'EXACT_ROLE_ROOT')
    inputs=plan['inputs']
    if role=='data':counts={inputs['raw_tape']['path']:3,inputs['feature_archive']['path']:4,
        str(root/'DEV_JUNE_SOURCE_TARGETS.npz'):3,str(root/'DEV_JUNE_TARGETS.npz'):3}
    else:counts={inputs['feature_archive']['path']:4,inputs['eval_arrays']['path']:3,inputs['checkpoint']['path']:4,str(root/'DEV_JUNE.npz'):3}
    need(len(counts)==4,'DISTINCT_PAYLOAD_PATHS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def read_plan(path,sha256):return old_execution.read_plan(path,sha256)


def launch_facts(path,sha256):
    if Path(path).name in{FIRST_SIDE_NAME+'_PLAN.json',PERMUTED_FIRST_SIDE_NAME+'_PLAN.json'}:return first_side_launch_facts(path,sha256)
    p=read_plan(path,sha256);role=p.get('role');profile(role);name=NAMES[role]
    need(Path(path)==EVIDENCE/(name+'_PLAN.json')and p.get('name')==name and p.get('schema_version')==SCHEMA
        and p.get('kind')=='native_m5_first_hit_opportunity_frozen_eval'and p.get('model_function')==MODEL_FUNCTION
        and p.get('profile')==profile(role)and p.get('stage')==name.lower()and p.get('output_root')==str(EVIDENCE/name)
        and type(p.get('max_invocations'))is int and p['max_invocations']==1,'EXACT_PLAN_IDENTITY')
    need(type(p.get('inputs'))is dict and set(p['inputs'])==INPUTS[role]and p['inputs']['scope_authorization']==SCOPE,'EXACT_ROLE_INPUTS')
    for ref in p['inputs'].values():old_execution._typed_ref(ref)
    owners=p.get('source_owners');operator=old_execution._typed_ref(p.get('operator'));q=old_execution._typed_ref(p.get('source_qualification'))
    need(type(owners)is dict and operator=={'path':str(REPO/WORKER),'sha256':owners.get(WORKER)}
        and Path(q['path']).parent==EVIDENCE and Path(q['path']).suffix=='.json','CANONICAL_WORKER_AND_SOURCE_Q')
    rows=p.get('metadata',{}).get('rows')
    need(p.get('execution')==execution_profile(role)and p.get('limits')==role_limits(role,rows)
        and all(type(v)is int for v in p['limits'].values())and p.get('output_names')==output_names(role)
        and p.get('physical_io')==physical_io(p),'EXACT_ENVELOPE_LIMITS_OUTPUTS_IO')
    need(all(p.get(k)is False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
        'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')),'ZERO_UPDATE_AUTHORITY')
    root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FRESH_ROLE_ROOT')
    return {'role':role,'execution':p['execution'],'name':name,'output_root':str(root)}


def environment_binding(path,sha256,role,execution=None):
    expected_execution=execution_profile(role);need(execution is None or execution==expected_execution,'EXACT_ENV_EXECUTION')
    if role=='data':
        env={'GX1_CAPPED_CLASS':'producer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'',
            'GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_CAPPED_MEMORY_BYTES':str(12*1024**3),
            'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'64'}
        env.update({key:'1'for key in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','ARROW_NUM_THREADS','POLARS_MAX_THREADS')})
    else:
        env={k:v for k,v in old_execution.environment_binding(path,sha256,'initial',expected_execution).items()
            if not(k==old_execution.PREFIX or k.startswith(old_execution.PREFIX+'_'))}
    env.update({PREFIX:'true',PREFIX+'_ROLE':role,PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':sha256})
    return env


def require_execution(path,sha256,role,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None,
                      producer_check=None,trainer_check=None,power_check=None):
    import os,sys
    facts=launch_facts(path,sha256);plan=read_plan(path,sha256);args=sys.argv if argv is None else argv
    preflight=args[-1:]==['--preflight'];expected_args=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(facts['role']==role and Path(Path.cwd()if cwd is None else cwd)==REPO
        and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
        and type(args)is list and len(args)==len(expected_args)+1 and Path(args[0])==REPO/WORKER and args[1:]==expected_args,'EXACT_CLI')
    b=bound_metadata
    need(type(b)is dict and b.get('plan')=={'path':str(path),'sha256':sha256}and b.get('plan_value')==plan
        and b.get('preflight')is preflight and b.get('output_root')==facts['output_root']
        and type(b.get('policy'))is dict and type(b.get('payload_guard'))is dict
        and type(b['payload_guard'].get('physical_payload_opens'))is dict and type(b.get('documents'))is dict,'INSPECTED_METADATA')
    env=os.environ if environ is None else environ;expected=environment_binding(path,sha256,role,facts['execution'])
    need(all(not k.startswith(PREFIX)or k in expected for k in env)
        and all(v in('false','')for k,v in env.items()if k.startswith('GX1_NATIVE_')and not k.startswith(PREFIX))
        and all(env.get(k)==v for k,v in expected.items()),'EXACT_PROTECTED_ENV')
    if role=='data':proof=(producer_check or old_execution.guards.require_capped_cpu_research_producer_execution)();power=None
    else:
        planned=plan['metadata']['runtime'];live=b.get('live_runtime')
        need(type(planned)is dict and type(live)is dict and set(planned)==set(live)
            and all(planned[k]==live[k]for k in planned if k!='observed_utc'),'LIVE_RUNTIME_BINDING')
        proof=(trainer_check or old_execution.guards.require_guarded_cuda_trainer_execution)()
        power=(power_check or old_execution.guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
        need(type(power)is dict and power.get('exact_power_verified_before_NN')is True
            and type(power.get('target_power_limit_w'))is int and power['target_power_limit_w']==200,'SIGNED_AND_NVML_ACTUAL_200W')
    return {**proof,'plan':b['plan'],'role':role,'preflight':preflight,'execution':facts['execution'],'power_proof':power,
        'actual_start_verified_before_NN':role=='frozen','training_authority_granted':False,'optimizer_authority_granted':False,
        'scientific_fit_authority_granted':False,'forward_limit':plan['limits']['NN_forwards'],'optimizer_update_limit':0}

# Distinct first-side candidate in the existing frozen June study family.
FIRST_SIDE_NAME='M5_FIRST_HIT_DEV_JUNE_FROZEN_20261208_003'
FIRST_SIDE_SCHEMA='gx1_native_m5_first_side_conditional_frozen_eval_v1_plan'
FIRST_SIDE_MODEL='native_m5_first_side_conditional'
FIRST_SIDE_KIND='native_m5_first_side_conditional_frozen_eval'
FIRST_SIDE_PROFILE='native_m5_first_side_conditional_dev_june_frozen_cuda_v1'
FIRST_SIDE_SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_SIDE_CONDITIONAL_DEV_JUNE_SOURCE_SCOPE_20261208_001.json', 'sha256': '367004067b0eb4534485342768ad2490a9d589643e7318e90f18c5c3b63b9ac8'}
FIRST_SIDE_KERNEL={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/gx1_first_side_conditional_dev_june_evaluator_20261208_001.py', 'sha256': '5856531e202f8b34f9975301a632687586f11dd9d97d942813e96d689c391209'}
FIRST_SIDE_CHECKPOINT={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_SIDE_CONDITIONAL_SCI_20261207_001/FINAL003694.pt', 'sha256': '3e120456d0280707e4937f2d8c7c842dffc59749cad75e38310dd78192a9efea'}
FIRST_SIDE_SCI_PLAN={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_SIDE_CONDITIONAL_SCI_20261207_001_PLAN.json', 'sha256': 'd02f04ac71f5afb92e7fbe1d23902ca97c32f9d17100d58288f95758ad4545af'}
FIRST_SIDE_SCI_RESULT={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_SIDE_CONDITIONAL_SCI_20261207_001/RESULT.json', 'sha256': 'ed36d274bd07c884a640c3b796c3685cb70819591b3bdeed5b54586859a5ed3d'}
FIRST_SIDE_MODEL_SHA='44ad4cc2231bcd36ffbba3789b9b69123c5ddcfd3c8da584ca96521464851897'
FIRST_SIDE_INPUTS=(INPUTS['frozen']-{'parent_scientific_review','target_extraction_compatibility'})|{'parent_scientific_result','old_first_side_result'}


def first_side_batch_geometry():
    return {'rows':6024,'batch_rows':96,'batches':63,'tail_rows':72,'horizon_count':48,
        'dense_prediction_cells':289152,'known_first_cells':267100}


def first_side_role_limits():
    return role_limits('frozen',REGISTERED_ROWS)


def first_side_physical_io(plan):
    binding=first_side_binding(plan);root=EVIDENCE/binding['name'];inputs=plan['inputs']
    counts={inputs['feature_archive']['path']:4,inputs['eval_arrays']['path']:3,
        inputs['checkpoint']['path']:4,str(root/'DEV_JUNE.npz'):3}
    need(len(counts)==4,'FIRST_SIDE_DISTINCT_PAYLOAD_PATHS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def first_side_launch_facts(path,sha256):
    p=read_plan(path,sha256);binding=first_side_binding(p);meta=p.get('metadata',{});root=EVIDENCE/binding['name']
    need(Path(path)==EVIDENCE/(binding['name']+'_PLAN.json')and p.get('name')==binding['name']
        and p.get('stage')==binding['name'].lower()and p.get('schema_version')==FIRST_SIDE_SCHEMA
        and p.get('kind')==FIRST_SIDE_KIND and p.get('model_function')==FIRST_SIDE_MODEL
        and p.get('profile')==FIRST_SIDE_PROFILE and p.get('role')=='frozen'and p.get('output_root')==str(root)
        and type(p.get('max_invocations'))is int and p['max_invocations']==1,'FIRST_SIDE_EXACT_NEW_IDENTITY')
    need(type(p.get('inputs'))is dict and set(p['inputs'])==FIRST_SIDE_INPUTS
        and p['inputs']['scope_authorization']==binding['scope'],'FIRST_SIDE_EXACT_INPUTS')
    for input_ref in p['inputs'].values():old_execution._typed_ref(input_ref)
    binary={k for k,v in p['inputs'].items()if Path(v['path']).suffix!='.json'}
    need(binary=={'feature_archive','eval_arrays','checkpoint'}and all(Path(p['inputs'][k]['path']).suffix=='.npz'for k in('feature_archive','eval_arrays'))
        and p['inputs']['checkpoint']==binding['checkpoint'] and p['inputs']['parent_scientific_plan']==binding['scientific_plan']
        and p['inputs']['parent_scientific_result']==binding['scientific_result'],'FIRST_SIDE_OWN_SCI_AND_EXISTING_JUNE_ONLY')
    owners=p.get('source_owners');operator=old_execution._typed_ref(p.get('operator'));q=old_execution._typed_ref(p.get('source_qualification'))
    need(type(owners)is dict and len(owners)==296 and operator=={'path':str(REPO/WORKER),'sha256':owners.get(WORKER)}
        and Path(q['path']).parent==EVIDENCE and Path(q['path']).suffix=='.json','FIRST_SIDE_SOURCE_OWNER_PACKET')
    need(type(meta.get('rows'))is int and meta['rows']==6024 and type(meta.get('known_first_cells'))is int
        and meta['known_first_cells']==267100 and meta.get('numerical_kernel')==binding['kernel']
        and meta.get('model_contract',{}).get('contract_sha256')==FIRST_SIDE_MODEL_SHA,'FIRST_SIDE_JUNE_NOT_TRAIN_POPULATION')
    need(p.get('execution')==execution_profile('frozen')and p.get('limits')==first_side_role_limits()
        and all(type(v)is int for v in p['limits'].values())and p.get('output_names')==output_names('frozen')
        and p.get('physical_io')==first_side_physical_io(p)and p.get('recipe')==old_execution.RECIPE,'FIRST_SIDE_UNCHANGED_FROZEN_RESOURCES')
    need(all(p.get(k)is False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
        'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')),'FIRST_SIDE_ZERO_UPDATE_AUTHORITY')
    need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FIRST_SIDE_FRESH_ROOT')
    return {'role':'frozen','execution':p['execution'],'name':binding['name'],'output_root':str(root)}


def first_side_environment_binding(path,sha256):
    return environment_binding(path,sha256,'frozen',execution_profile('frozen'))


def first_side_require_execution(path,sha256,*,bound_metadata,**checks):
    first_side_launch_facts(path,sha256)
    need(bound_metadata.get('payload_guard',{}).get('physical_payload_opens')=={},'FIRST_SIDE_PRECLAIM_NO_PAYLOAD')
    # The existing role-frozen CLI/env/runtime/trainer/power guard is shared intact.
    return require_execution(path,sha256,'frozen',bound_metadata=bound_metadata,**checks)


# Exact second frozen candidate; original003 bindings remain immutable.
PERMUTED_FIRST_SIDE_NAME='M5_FIRST_HIT_DEV_JUNE_FROZEN_20261208_004'
PERMUTED_FIRST_SIDE_SCOPE={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_DEV_JUNE_SOURCE_SCOPE_20261208_002.json'),'sha256':'354ebcc6a04cba804823742f6cc3e86ede2ffba6891077170ee90be1977dfe07'}
PERMUTED_FIRST_SIDE_KERNEL={'path':str(EVIDENCE/'gx1_first_side_conditional_dev_june_evaluator_20261208_002.py'),'sha256':'67ecc67560351e4e77f2ffff4f3d5bfddce955f1eded9a5e1173af428f3b4760'}
PERMUTED_FIRST_SIDE_CHECKPOINT={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001/FINAL003694.pt'),'sha256':'8a67123919dfd98942542ddf60ba377534d2d7846731681af175f897ef1498b8'}
PERMUTED_FIRST_SIDE_SCI_PLAN={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001_PLAN.json'),'sha256':'7a6419f1c521f11f3705a19a8c2231a72ef0aaea68c91aeb720a9edadd8a4e34'}
PERMUTED_FIRST_SIDE_SCI_RESULT={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001/RESULT.json'),'sha256':'ec408a6e05c50d50da246ca606ee1723138e156eef57a4a4e23232ffb17e2627'}

def first_side_binding(value=None):
    import copy
    name=FIRST_SIDE_NAME if value is None else value.get('name',FIRST_SIDE_NAME)if type(value)is dict else Path(value).name.removesuffix('_PLAN.json')
    need(name in(FIRST_SIDE_NAME,PERMUTED_FIRST_SIDE_NAME),'FIRST_SIDE_EXACT_CANDIDATE_BINDING')
    permuted=name==PERMUTED_FIRST_SIDE_NAME
    return copy.deepcopy({'name':name,'permuted':permuted,'scope':PERMUTED_FIRST_SIDE_SCOPE if permuted else FIRST_SIDE_SCOPE,'kernel':PERMUTED_FIRST_SIDE_KERNEL if permuted else FIRST_SIDE_KERNEL,'checkpoint':PERMUTED_FIRST_SIDE_CHECKPOINT if permuted else FIRST_SIDE_CHECKPOINT,'scientific_plan':PERMUTED_FIRST_SIDE_SCI_PLAN if permuted else FIRST_SIDE_SCI_PLAN,'scientific_result':PERMUTED_FIRST_SIDE_SCI_RESULT if permuted else FIRST_SIDE_SCI_RESULT,'scientific_name':'M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001'if permuted else'M5_FIRST_SIDE_CONDITIONAL_SCI_20261207_001'})


# The dynamic70 June branch is additive; consumed first-hit/first-side IDs above
# keep their original schemas, inputs and numerical owners.
DYNAMIC_DEV_NAME = 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_20261209_001'
DYNAMIC_DEV_SCHEMA = 'gx1_native_m5_dynamic_state_transition_frozen_dev_v1_plan'
DYNAMIC_DEV_KIND = 'native_m5_dynamic_state_transition_frozen_dev'
DYNAMIC_DEV_MODEL = 'native_m5_dynamic_state_transition'
DYNAMIC_DEV_ROLE = 'frozen_dev'
DYNAMIC_DEV_PROFILE = 'native_m5_dynamic_state_transition_frozen_dev_cuda_v1'
DYNAMIC_DEV_PREFIX = 'GX1_NATIVE_M5_DYNAMIC_FROZEN_DEV'
DYNAMIC_DEV_INITIAL_NAME = 'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_003'
DYNAMIC_DEV_SCI_NAME = 'M5_DYNAMIC_STATE_TRANSITION_SCI_20261209_001'
DYNAMIC_DEV_SCOPE = {'path': str(EVIDENCE/'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_002_SCOPE.json'),
    'sha256': 'd1e5c98d6fcad35c024d9c34091d657c72a26336f424d2f3fd207c42bd7d44b4'}
DYNAMIC_DEV_MODEL_SHA = 'ade320ef2e5188b5f16b15d8582889ff6a548ed451f9805636046372ffd9a276'
DYNAMIC_DEV_DATA_RESULT = {'path': str(EVIDENCE/'M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_002/RESULT.json'),
    'sha256': '11b4703c8371d6447a1c91f44e65b0cce9104f58fa049dd785976f46495e5767'}
DYNAMIC_DEV_INPUTS = frozenset((
    'scope_authorization', 'task_contract', 'target_certificate', 'fit_statistics',
    'dynamic_task_contract', 'dynamic_target_certificate', 'dynamic_fit_statistics',
    'data_result', 'data_terminal', 'data_qualification', 'normalization', 'input_binding',
    'feature_snapshot', 'feature_archive', 'raw_plan', 'raw_result', 'raw_tape',
    'native_manifest', 'recipe_reference', 'initial_plan', 'initial_result',
    'initial_terminal', 'initial_prediction', 'parent_scientific_plan',
    'parent_scientific_result', 'parent_scientific_terminal', 'checkpoint_receipt', 'checkpoint'))
DYNAMIC_DEV_OUTPUTS = ('CLAIM.json', 'RESULT.json', 'TERMINAL.json', 'DEV_JUNE_TARGETS.npz',
    'DEV_JUNE_TARGET_CERTIFICATE.json', 'DEV_JUNE.npz', 'DEV_JUNE_SCORE.json',
    'CHECKPOINT_AUTHENTICATION.json', 'INPUT_QUALIFICATION.json', 'INITIAL_REFERENCE_AUTHENTICATION.json')
DYNAMIC_DEV_STATE_KEYS = ('issue_ns', 'target_start_ns', 'validity_ns', 'target_present', 'mature',
    'nominal_complete', 'state_window_complete', 'partial_range_active',
    'activity_known', 'activity', 'side_known', 'side_up')


def dynamic_dev_batch_geometry():
    return {'rows': 6024, 'batch_rows': 96, 'batches': 63, 'tail_rows': 72}


def dynamic_dev_role_limits():
    value = dict.fromkeys(old_execution.INITIAL_LIMITS, 0)
    value.update(dict.fromkeys(ZERO_WORK, 0))
    value.update(DEV_rows=6024, context_loads=1, feature_archive_decodes=1,
        feature_arrays_decoded=27, full_input_qualifications=1,
        raw_tape_decodes=1, raw_arrays_decoded=64, dynamic_tape_builds=1,
        dynamic_target_gathers=1, legacy_state_gathers=1, raw35_gathers=1,
        target_archive_writes=1, target_archive_readbacks=1,
        target_prepublication_validations=1, initial_prediction_archive_decodes=1,
        initial_prediction_arrays_decoded=11, model_constructions=1,
        model_restores=1, checkpoint_loads=1, NN_forwards=63,
        provider_packet_gathers=63, forward_rows=6024, prediction_archive_writes=1,
        prediction_archive_readbacks=1, prediction_prepublication_validations=1, score_calls=4)
    return value


def dynamic_dev_physical_io(plan):
    root = EVIDENCE/DYNAMIC_DEV_NAME
    need(plan.get('name') == DYNAMIC_DEV_NAME and plan.get('output_root') == str(root), 'DYNAMIC_DEV_ROOT')
    inputs = plan['inputs']
    counts = {inputs['feature_archive']['path']: 4, inputs['raw_tape']['path']: 3,
        inputs['initial_prediction']['path']: 3, inputs['checkpoint']['path']: 4,
        str(root/'DEV_JUNE_TARGETS.npz'): 3, str(root/'DEV_JUNE.npz'): 3}
    need(len(counts) == 6, 'DYNAMIC_DEV_DISTINCT_PAYLOADS')
    return {'per_path_open_counts': counts, 'total_payload_opens': sum(counts.values())}


def dynamic_dev_launch_facts(path, sha256):
    p = read_plan(path, sha256); root = EVIDENCE/DYNAMIC_DEV_NAME
    need(Path(path) == EVIDENCE/(DYNAMIC_DEV_NAME+'_PLAN.json')
        and p.get('name') == DYNAMIC_DEV_NAME and p.get('stage') == DYNAMIC_DEV_NAME.lower()
        and p.get('schema_version') == DYNAMIC_DEV_SCHEMA and p.get('kind') == DYNAMIC_DEV_KIND
        and p.get('model_function') == DYNAMIC_DEV_MODEL and p.get('role') == DYNAMIC_DEV_ROLE
        and p.get('profile') == DYNAMIC_DEV_PROFILE and p.get('output_root') == str(root)
        and type(p.get('max_invocations')) is int and p['max_invocations'] == 1, 'DYNAMIC_DEV_EXACT_IDENTITY')
    need(type(p.get('inputs')) is dict and set(p['inputs']) == DYNAMIC_DEV_INPUTS, 'DYNAMIC_DEV_EXACT_INPUTS')
    need(p['inputs']['scope_authorization'] == DYNAMIC_DEV_SCOPE, 'DYNAMIC_DEV_PINNED_SOURCE_SCOPE')
    for binding in p['inputs'].values(): old_execution._typed_ref(binding)
    binary = {k for k, v in p['inputs'].items() if Path(v['path']).suffix != '.json'}
    need(binary == {'feature_archive', 'raw_tape', 'initial_prediction', 'checkpoint'}
        and all(Path(p['inputs'][k]['path']).suffix == '.npz' for k in binary-{'checkpoint'})
        and p['inputs']['checkpoint']['path'] == str(EVIDENCE/DYNAMIC_DEV_SCI_NAME/'FINAL003694.pt')
        and p['inputs']['initial_prediction']['path'] == str(EVIDENCE/DYNAMIC_DEV_INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
        and p['inputs']['initial_plan']['path'] == str(EVIDENCE/(DYNAMIC_DEV_INITIAL_NAME+'_PLAN.json'))
        and p['inputs']['parent_scientific_plan']['path'] == str(EVIDENCE/(DYNAMIC_DEV_SCI_NAME+'_PLAN.json'))
        and p['inputs']['data_result'] == DYNAMIC_DEV_DATA_RESULT, 'DYNAMIC_DEV_EXACT_OWN_LINEAGE_PATHS')
    owners = p.get('source_owners'); operator = old_execution._typed_ref(p.get('operator'))
    q = old_execution._typed_ref(p.get('source_qualification')); meta = p.get('metadata', {})
    need(type(owners) is dict and type(p.get('source_owner_count')) is int
        and len(owners) == p['source_owner_count']
        and operator == {'path': str(REPO/WORKER), 'sha256': owners.get(WORKER)}
        and Path(q['path']).parent == EVIDENCE and Path(q['path']).suffix == '.json', 'DYNAMIC_DEV_SOURCE_OWNER_PACKET')
    need(meta.get('batch_geometry') == dynamic_dev_batch_geometry()
        and meta.get('rows') == 6024 and meta.get('lower_ns') == LOWER_NS
        and meta.get('upper_ns') == meta.get('observation_cutoff_ns') == UPPER_NS
        and meta.get('model_contract', {}).get('contract_sha256') == DYNAMIC_DEV_MODEL_SHA
        and type(meta.get('runtime')) is dict, 'DYNAMIC_DEV_FROZEN_POPULATION_MODEL_RUNTIME')
    need(p.get('execution') == execution_profile('frozen')
        and p.get('limits') == dynamic_dev_role_limits() and all(type(v) is int for v in p['limits'].values())
        and p.get('output_names') == sorted(DYNAMIC_DEV_OUTPUTS)
        and p.get('physical_io') == dynamic_dev_physical_io(p)
        and p.get('recipe') == old_execution.RECIPE, 'DYNAMIC_DEV_EXACT_ENVELOPE')
    need(all(p.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
        'bounded_optimizer_updates_authorized', 'TEST_authorized', 'run_authority', 'M1_used', 'GC_used',
        'TEST_read_allowed', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'DYNAMIC_DEV_ZERO_UPDATE_AUTHORITY')
    need(root.resolve() == root and not root.exists() and not root.is_symlink(), 'DYNAMIC_DEV_FRESH_ROOT')
    return {'role': DYNAMIC_DEV_ROLE, 'execution': p['execution'], 'name': DYNAMIC_DEV_NAME, 'output_root': str(root)}


def dynamic_dev_environment_binding(path, sha256):
    env = {k: v for k, v in old_execution.environment_binding(path, sha256, 'initial',
        execution_profile('frozen')).items() if not (k == old_execution.PREFIX or k.startswith(old_execution.PREFIX+'_'))}
    env.update({DYNAMIC_DEV_PREFIX: 'true', DYNAMIC_DEV_PREFIX+'_ROLE': DYNAMIC_DEV_ROLE,
        DYNAMIC_DEV_PREFIX+'_PLAN_JSON': str(path), DYNAMIC_DEV_PREFIX+'_PLAN_SHA256': sha256})
    return env


def dynamic_dev_require_execution(path, sha256, *, bound_metadata, environ=None, argv=None,
        executable=None, cwd=None, trainer_check=None, power_check=None):
    import os, sys
    facts = dynamic_dev_launch_facts(path, sha256); plan = read_plan(path, sha256)
    args = sys.argv if argv is None else argv; preflight = args[-1:] == ['--preflight']
    expected_args = ['--plan-json', str(path), '--plan-sha256', sha256]+(['--preflight'] if preflight else [])
    need(Path(Path.cwd() if cwd is None else cwd) == REPO
        and Path(sys.executable if executable is None else executable).absolute() == REPO/'.venv/bin/python'
        and type(args) is list and len(args) == len(expected_args)+1
        and Path(args[0]) == REPO/WORKER and args[1:] == expected_args, 'DYNAMIC_DEV_EXACT_CLI')
    b = bound_metadata
    need(type(b) is dict and b.get('plan') == {'path': str(path), 'sha256': sha256}
        and b.get('plan_value') == plan and b.get('preflight') is preflight
        and b.get('output_root') == facts['output_root'] and type(b.get('policy')) is dict
        and type(b.get('documents')) is dict and b.get('payload_guard', {}).get('physical_payload_opens') == {},
        'DYNAMIC_DEV_METADATA_BEFORE_PAYLOAD')
    env = os.environ if environ is None else environ; expected = dynamic_dev_environment_binding(path, sha256)
    need(all(not k.startswith(DYNAMIC_DEV_PREFIX) or k in expected for k in env)
        and all(v in ('false', '') for k, v in env.items() if k.startswith('GX1_NATIVE_') and not k.startswith(DYNAMIC_DEV_PREFIX))
        and all(env.get(k) == v for k, v in expected.items()), 'DYNAMIC_DEV_EXACT_PROTECTED_ENV')
    planned, live = plan['metadata']['runtime'], b.get('live_runtime')
    need(type(live) is dict and set(planned) == set(live)
        and all(planned[k] == live[k] for k in planned if k != 'observed_utc'), 'DYNAMIC_DEV_LIVE_RUNTIME')
    proof = (trainer_check or old_execution.guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or old_execution.guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(type(power) is dict and power.get('exact_power_verified_before_NN') is True
        and type(power.get('target_power_limit_w')) is int and power['target_power_limit_w'] == 200,
        'DYNAMIC_DEV_ACTUAL_SIGNED_200W')
    return {**proof, 'plan': b['plan'], 'role': DYNAMIC_DEV_ROLE, 'preflight': preflight,
        'execution': facts['execution'], 'power_proof': power, 'actual_start_verified_before_NN': True,
        'training_authority_granted': False, 'optimizer_authority_granted': False,
        'scientific_fit_authority_granted': False, 'forward_limit': 63, 'optimizer_update_limit': 0}


_dynamic_dev_legacy_launch_facts = launch_facts
_dynamic_dev_legacy_environment_binding = environment_binding


def launch_facts(path, sha256):
    if Path(path).name == DYNAMIC_DEV_NAME+'_PLAN.json':
        return dynamic_dev_launch_facts(path, sha256)
    return _dynamic_dev_legacy_launch_facts(path, sha256)


def environment_binding(path, sha256, role, execution=None):
    if role == DYNAMIC_DEV_ROLE:
        need(execution is None or execution == execution_profile('frozen'), 'DYNAMIC_DEV_ENV_EXECUTION')
        return dynamic_dev_environment_binding(path, sha256)
    return _dynamic_dev_legacy_environment_binding(path, sha256, role, execution)


# Own chronological direction-path DEV; legacy routes above remain byte-identical.
DIRECTION_PATH_DEV_NAME = 'M5_DIRECTION_FULL_DAY_FROZEN_DEV_20261210_001'
DIRECTION_PATH_DEV_SCHEMA = 'gx1_native_m5_direction_full_day_frozen_dev_v1_plan'
DIRECTION_PATH_DEV_KIND = 'native_m5_direction_full_day_frozen_dev'
DIRECTION_PATH_DEV_MODEL = 'native_m5_direction_full_day'
DIRECTION_PATH_DEV_ROLE = 'frozen_dev'
DIRECTION_PATH_DEV_PROFILE = 'native_m5_direction_full_day_frozen_dev_cuda_v1'
DIRECTION_PATH_DEV_PREFIX = 'GX1_NATIVE_M5_DIRECTION_PATH_FROZEN_DEV'
DIRECTION_PATH_DEV_INITIAL_NAME = 'M5_DIRECTION_FULL_DAY_INITIAL_20261210_001'
DIRECTION_PATH_DEV_SCI_NAME = 'M5_DIRECTION_FULL_DAY_SCI_20261210_001'
DIRECTION_PATH_DEV_SCOPE = {'path': str(EVIDENCE/'M5_DIRECTION_PATH_FROZEN_DEV_SOURCE_20261209_001_SCOPE.json'),
    'sha256': 'b839da5c9f7096e58b3aaf38097de4b6238c31fd2b36dc9052fb81ce5c1ccea9'}
# Old immutable DATA/model/scope refs remain fail-closed until genuine full-day DATA exists.
DIRECTION_PATH_DEV_MODEL_SHA = 'ce310ac883c69b2a83522cebaf2891c54e397df92772025518b044d51e644641'
DIRECTION_PATH_DEV_DATA_RESULT = {'path': str(EVIDENCE/'M5_DIRECTION_PATH_DATA_20261209_001/RESULT.json'),
    'sha256': '714d702c7747bd0d7bc937f8187e6d425b8b4c632a25211cf6a8813cdaaa07ce'}
DIRECTION_PATH_DEV_INPUTS = frozenset((
    'scope_authorization', 'task_contract', 'target_certificate', 'fit_statistics',
    'direction_path_task_contract', 'direction_path_target_certificate', 'direction_path_fit_statistics',
    'data_result', 'data_terminal', 'data_qualification', 'normalization', 'input_binding',
    'feature_snapshot', 'feature_archive', 'raw_plan', 'raw_result', 'raw_tape',
    'native_manifest', 'recipe_reference', 'initial_plan', 'initial_result',
    'initial_terminal', 'initial_prediction', 'parent_scientific_plan',
    'parent_scientific_result', 'parent_scientific_terminal', 'checkpoint_receipt', 'checkpoint'))
DIRECTION_PATH_DEV_OUTPUTS = ('CLAIM.json', 'RESULT.json', 'TERMINAL.json', 'DEV_JUNE_TARGETS.npz',
    'DEV_JUNE_TARGET_CERTIFICATE.json', 'DEV_JUNE.npz', 'DEV_JUNE_SCORE.json',
    'CHECKPOINT_AUTHENTICATION.json', 'INPUT_QUALIFICATION.json', 'INITIAL_REFERENCE_AUTHENTICATION.json') + tuple(leaf for packet in old_execution.direction_path_report_names().values() for leaf in (*packet['per_tf'].values(),packet['raw']))
DIRECTION_PATH_DEV_STATE_KEYS = ('issue_ns', 'target_start_ns', 'validity_ns', 'target_present', 'mature',
    'nominal_complete', 'state_window_complete', 'partial_range_active',
    'activity_known', 'activity', 'side_known', 'side_up')


def direction_path_dev_batch_geometry():
    return {'rows': 6024, 'batch_rows': 96, 'batches': 63, 'tail_rows': 72}


def direction_path_dev_role_limits():
    value = dict.fromkeys(old_execution.INITIAL_LIMITS, 0)
    value.update(dict.fromkeys(ZERO_WORK, 0))
    value.update(DEV_rows=6024, context_loads=1, feature_archive_decodes=1,
        feature_arrays_decoded=27, full_input_qualifications=1,
        raw_tape_decodes=1, raw_arrays_decoded=64, dynamic_tape_builds=1,
        direction_path_projection_calls=2, legacy_state_gathers=1, raw35_gathers=1,  # 6024 rows:4096+1928
        target_archive_writes=1, target_archive_readbacks=1,
        target_prepublication_validations=1, initial_prediction_archive_decodes=1,
        initial_prediction_arrays_decoded=13, model_constructions=1,
        model_restores=1, checkpoint_loads=1, NN_forwards=63,
        provider_packet_gathers=63, forward_rows=6024, prediction_archive_writes=1,
        prediction_archive_readbacks=1, prediction_prepublication_validations=1,
        target_arrays_readback=37,prediction_arrays_readback=13,native_projection_calls=63,score_calls=4)
    return value


def direction_path_dev_physical_io(plan):
    root = EVIDENCE/DIRECTION_PATH_DEV_NAME
    need(plan.get('name') == DIRECTION_PATH_DEV_NAME and plan.get('output_root') == str(root), 'DIRECTION_PATH_DEV_ROOT')
    inputs = plan['inputs']
    counts = {inputs['feature_archive']['path']: 4, inputs['raw_tape']['path']: 3,
        inputs['initial_prediction']['path']: 3, inputs['checkpoint']['path']: 4,
        str(root/'DEV_JUNE_TARGETS.npz'): 3, str(root/'DEV_JUNE.npz'): 3}
    need(len(counts) == 6, 'DIRECTION_PATH_DEV_DISTINCT_PAYLOADS')
    return {'per_path_open_counts': counts, 'total_payload_opens': sum(counts.values())}


def direction_path_dev_launch_facts(path, sha256):
    p = read_plan(path, sha256); root = EVIDENCE/DIRECTION_PATH_DEV_NAME
    need(Path(path) == EVIDENCE/(DIRECTION_PATH_DEV_NAME+'_PLAN.json')
        and p.get('name') == DIRECTION_PATH_DEV_NAME and p.get('stage') == DIRECTION_PATH_DEV_NAME.lower()
        and p.get('schema_version') == DIRECTION_PATH_DEV_SCHEMA and p.get('kind') == DIRECTION_PATH_DEV_KIND
        and p.get('model_function') == DIRECTION_PATH_DEV_MODEL and p.get('role') == DIRECTION_PATH_DEV_ROLE
        and p.get('profile') == DIRECTION_PATH_DEV_PROFILE and p.get('output_root') == str(root)
        and type(p.get('max_invocations')) is int and p['max_invocations'] == 1, 'DIRECTION_PATH_DEV_EXACT_IDENTITY')
    need(type(p.get('inputs')) is dict and set(p['inputs']) == DIRECTION_PATH_DEV_INPUTS, 'DIRECTION_PATH_DEV_EXACT_INPUTS')
    need(p['inputs']['scope_authorization'] == DIRECTION_PATH_DEV_SCOPE, 'DIRECTION_PATH_DEV_PINNED_SOURCE_SCOPE')
    for binding in p['inputs'].values(): old_execution._typed_ref(binding)
    binary = {k for k, v in p['inputs'].items() if Path(v['path']).suffix != '.json'}
    need(binary == {'feature_archive', 'raw_tape', 'initial_prediction', 'checkpoint'}
        and all(Path(p['inputs'][k]['path']).suffix == '.npz' for k in binary-{'checkpoint'})
        and p['inputs']['checkpoint']['path'] == str(EVIDENCE/DIRECTION_PATH_DEV_SCI_NAME/'FINAL003694.pt')
        and p['inputs']['initial_prediction']['path'] == str(EVIDENCE/DIRECTION_PATH_DEV_INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
        and p['inputs']['initial_plan']['path'] == str(EVIDENCE/(DIRECTION_PATH_DEV_INITIAL_NAME+'_PLAN.json'))
        and p['inputs']['parent_scientific_plan']['path'] == str(EVIDENCE/(DIRECTION_PATH_DEV_SCI_NAME+'_PLAN.json'))
        and p['inputs']['data_result'] == DIRECTION_PATH_DEV_DATA_RESULT, 'DIRECTION_PATH_DEV_EXACT_OWN_LINEAGE_PATHS')
    owners = p.get('source_owners'); operator = old_execution._typed_ref(p.get('operator'))
    q = old_execution._typed_ref(p.get('source_qualification')); meta = p.get('metadata', {})
    need(type(owners) is dict and type(p.get('source_owner_count')) is int
        and len(owners) == p['source_owner_count']
        and operator == {'path': str(REPO/WORKER), 'sha256': owners.get(WORKER)}
        and Path(q['path']).parent == EVIDENCE and Path(q['path']).suffix == '.json', 'DIRECTION_PATH_DEV_SOURCE_OWNER_PACKET')
    need(meta.get('batch_geometry') == direction_path_dev_batch_geometry()
        and meta.get('rows') == 6024 and meta.get('lower_ns') == LOWER_NS
        and meta.get('upper_ns') == meta.get('observation_cutoff_ns') == UPPER_NS
        and meta.get('model_contract', {}).get('contract_sha256') == DIRECTION_PATH_DEV_MODEL_SHA
        and type(meta.get('runtime')) is dict, 'DIRECTION_PATH_DEV_FROZEN_POPULATION_MODEL_RUNTIME')
    need(p.get('execution') == execution_profile('frozen')
        and p.get('limits') == direction_path_dev_role_limits() and all(type(v) is int for v in p['limits'].values())
        and p.get('output_names') == sorted(DIRECTION_PATH_DEV_OUTPUTS)
        and p.get('physical_io') == direction_path_dev_physical_io(p)
        and p.get('recipe') == old_execution.RECIPE, 'DIRECTION_PATH_DEV_EXACT_ENVELOPE')
    need(all(p.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
        'bounded_optimizer_updates_authorized', 'TEST_authorized', 'run_authority', 'M1_used', 'GC_used',
        'TEST_read_allowed', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'DIRECTION_PATH_DEV_ZERO_UPDATE_AUTHORITY')
    need(root.resolve() == root and not root.exists() and not root.is_symlink(), 'DIRECTION_PATH_DEV_FRESH_ROOT')
    return {'role': DIRECTION_PATH_DEV_ROLE, 'execution': p['execution'], 'name': DIRECTION_PATH_DEV_NAME, 'output_root': str(root)}


def direction_path_dev_environment_binding(path, sha256):
    env = {k: v for k, v in old_execution.environment_binding(path, sha256, 'initial',
        execution_profile('frozen')).items() if not (k == old_execution.PREFIX or k.startswith(old_execution.PREFIX+'_'))}
    env.update({DIRECTION_PATH_DEV_PREFIX: 'true', DIRECTION_PATH_DEV_PREFIX+'_ROLE': DIRECTION_PATH_DEV_ROLE,
        DIRECTION_PATH_DEV_PREFIX+'_PLAN_JSON': str(path), DIRECTION_PATH_DEV_PREFIX+'_PLAN_SHA256': sha256})
    return env


def direction_path_dev_require_execution(path, sha256, *, bound_metadata, environ=None, argv=None,
        executable=None, cwd=None, trainer_check=None, power_check=None):
    import os, sys
    facts = direction_path_dev_launch_facts(path, sha256); plan = read_plan(path, sha256)
    args = sys.argv if argv is None else argv; preflight = args[-1:] == ['--preflight']
    expected_args = ['--plan-json', str(path), '--plan-sha256', sha256]+(['--preflight'] if preflight else [])
    need(Path(Path.cwd() if cwd is None else cwd) == REPO
        and Path(sys.executable if executable is None else executable).absolute() == REPO/'.venv/bin/python'
        and type(args) is list and len(args) == len(expected_args)+1
        and Path(args[0]) == REPO/WORKER and args[1:] == expected_args, 'DIRECTION_PATH_DEV_EXACT_CLI')
    b = bound_metadata
    need(type(b) is dict and b.get('plan') == {'path': str(path), 'sha256': sha256}
        and b.get('plan_value') == plan and b.get('preflight') is preflight
        and b.get('output_root') == facts['output_root'] and type(b.get('policy')) is dict
        and type(b.get('documents')) is dict and b.get('payload_guard', {}).get('physical_payload_opens') == {},
        'DIRECTION_PATH_DEV_METADATA_BEFORE_PAYLOAD')
    env = os.environ if environ is None else environ; expected = direction_path_dev_environment_binding(path, sha256)
    need(all(not k.startswith(DIRECTION_PATH_DEV_PREFIX) or k in expected for k in env)
        and all(v in ('false', '') for k, v in env.items() if k.startswith('GX1_NATIVE_') and not k.startswith(DIRECTION_PATH_DEV_PREFIX))
        and all(env.get(k) == v for k, v in expected.items()), 'DIRECTION_PATH_DEV_EXACT_PROTECTED_ENV')
    planned, live = plan['metadata']['runtime'], b.get('live_runtime')
    need(type(live) is dict and set(planned) == set(live)
        and all(planned[k] == live[k] for k in planned if k != 'observed_utc'), 'DIRECTION_PATH_DEV_LIVE_RUNTIME')
    proof = (trainer_check or old_execution.guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or old_execution.guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(type(power) is dict and power.get('exact_power_verified_before_NN') is True
        and type(power.get('target_power_limit_w')) is int and power['target_power_limit_w'] == 200,
        'DIRECTION_PATH_DEV_ACTUAL_SIGNED_200W')
    return {**proof, 'plan': b['plan'], 'role': DIRECTION_PATH_DEV_ROLE, 'preflight': preflight,
        'execution': facts['execution'], 'power_proof': power, 'actual_start_verified_before_NN': True,
        'training_authority_granted': False, 'optimizer_authority_granted': False,
        'scientific_fit_authority_granted': False, 'forward_limit': 63, 'optimizer_update_limit': 0}


_direction_path_dev_previous_launch_facts = launch_facts
_direction_path_dev_previous_environment_binding = environment_binding


def launch_facts(path, sha256):
    if Path(path).name == DIRECTION_PATH_DEV_NAME+'_PLAN.json':
        return direction_path_dev_launch_facts(path, sha256)
    return _direction_path_dev_previous_launch_facts(path, sha256)


def environment_binding(path, sha256, role, execution=None):
    if Path(path).name == DIRECTION_PATH_DEV_NAME+'_PLAN.json':
        need(role == DIRECTION_PATH_DEV_ROLE and (execution is None or execution == execution_profile('frozen')), 'DIRECTION_PATH_DEV_ENV_EXECUTION')
        return direction_path_dev_environment_binding(path, sha256)
    return _direction_path_dev_previous_environment_binding(path, sha256, role, execution)
