"""Compact first0.5 issue-M5-ATR targets; supplied arrays only, no IO or launch."""
from __future__ import annotations
import hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
from gx1.contracts import native_m5_horizon_path_targets_v1 as source
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask

SCHEMA='gx1_native_m5_first_hit_opportunity_targets_v1'
MODEL_FUNCTION='native_m5_first_hit_opportunity'
TICK_NS=source.TICK_NS
TEST_START_NS=source.TEST_START_NS
SIDE_ORDER=('UP','DOWN')
MARK_ORDER=('lower','upper')
TARGET_KEYS=('issue_ns','source_rows','risk_end_lead','event_lead','first_observed_positive_lead',
    'risk_mark_atr','risk_mark_available_ns','risk_prefix_available_ns','censor_code')
CENSOR_CODES={'0':'identified_exact_hit','1':'complete_no_hit_to_last_horizon',
    '2':'first_UNKNOWN_after_nonempty_prefix','3':'no_known_prefix'}
THRESHOLD=0.5
NOMINAL_BATCH_ROWS=96


def _need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_FIRST_HIT_TARGETS_'+reason)


def _seal(value):return source._seal(value)


def _sealed(value,reason):
    _need(type(value)is dict and value.get('contract_sha256')==source._sha({k:v for k,v in value.items()if k!='contract_sha256'}),reason)
    return value


def _digest(value):
    _need(isinstance(value,np.ndarray)and value.flags.c_contiguous and not value.dtype.hasobject,'CANONICAL_ARRAY')
    return hashlib.sha256(memoryview(value).cast('B')).hexdigest()


def _headers(arrays):return {k:{'dtype':a.dtype.str,'shape':list(a.shape),'sha256':_digest(a)}for k,a in arrays.items()}


def _horizons(value):
    h=source._horizons(value);_need(len(h)<=np.iinfo(np.int16).max,'COMPACT_LEAD_CAPACITY');return h


def _definition(horizons):
    return _seal({'schema_version':SCHEMA,'horizon_minutes':list(horizons),'side_order':list(SIDE_ORDER),'mark_order':list(MARK_ORDER),
        'threshold_issue_M5_ATR14':THRESHOLD,'comparison':'>=','reference_and_scale':'one_exact_issue_close_and_closed_M5_WilderATR14_shared_all_horizons',
        'risk_prefix':'all_consecutive_source_path_prefixes_known_until_first_UNKNOWN_or_exact_hit',
        'positive_after_UNKNOWN':'occurrence_only_never_exact_event_or_mark',
        'marks':'source_own_preMFE_lower_upper_at_first_exact_crossing_prefix_only',
        'declared_clock_owner':'gx1.contracts.xau_tape_provenance_v1.scheduled_weekly_closure_mask',
        'closed_cells':'skip_exposure_loss_and_CDF_without_target_mask_as_forecast_input','censor_codes':CENSOR_CODES,
        'future_target_metadata_as_model_input':False,'terminal_close_gate':False,'holding_time_limit':False,'training_authority':False})


def define_task(source_target_certificate,nominal_batch_rows=96):
    cert=source._require_certificate(source_target_certificate);horizons=_horizons(cert['horizon_minutes'])
    _need(type(nominal_batch_rows)is int and nominal_batch_rows==NOMINAL_BATCH_ROWS,'NOMINAL96')
    return _seal({'schema_version':SCHEMA+'_task','model_function':MODEL_FUNCTION,'target_contract_sha256':_definition(horizons)['contract_sha256'],
        'source_target_contract_sha256':cert['target_contract_sha256'],'source_target_certificate_sha256':cert['contract_sha256'],
        **{k:cert[k]for k in('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
        'horizon_minutes':list(horizons),'side_order':list(SIDE_ORDER),'mark_order':list(MARK_ORDER),
        'nominal_batch_rows':nominal_batch_rows,'global_trajectory_denominator':2*cert['rows'],
        'threshold_issue_M5_ATR14':THRESHOLD,'comparison':'>=','censor_codes':CENSOR_CODES,
        'source_path_known_counts':[[row[1],row[4]]for row in cert['known_counts']],
        'source_path_unknown_counts':[[row[1],row[4]]for row in cert['unknown_counts']],
        'input_normalization_refit':False,'future_target_metadata_as_model_input':False,'TEST_authorized':False})


def _task(value):
    task=_sealed(value,'TASK_SEAL');h=_horizons(task['horizon_minutes']);n=task.get('rows')
    _need(task.get('schema_version')==SCHEMA+'_task'and task.get('model_function')==MODEL_FUNCTION
        and task.get('target_contract_sha256')==_definition(h)['contract_sha256']
        and task.get('source_target_contract_sha256')==source.contract(h)['contract_sha256']
        and type(n)is int and n>0 and type(task.get('nominal_batch_rows'))is int and task['nominal_batch_rows']==96
        and type(task.get('global_trajectory_denominator'))is int and task['global_trajectory_denominator']==2*n
        and task.get('side_order')==list(SIDE_ORDER)and task.get('mark_order')==list(MARK_ORDER)
        and task.get('threshold_issue_M5_ATR14')==THRESHOLD and task.get('comparison')=='>='and task.get('censor_codes')==CENSOR_CODES
        and all(task.get(k)is False for k in('input_normalization_refit','future_target_metadata_as_model_input','TEST_authorized')),'TASK_IDENTITY')
    lower,cut=task['lower_ns'],task['fit_cutoff_ns']
    _need(type(lower)is type(cut)is int and 0<lower<cut<=TEST_START_NS and lower%TICK_NS==cut%TICK_NS==0,'TASK_TRAIN_CLOCK')
    for key in('source_target_certificate_sha256','issue_ns_sha256','source_rows_sha256'):
        x=task[key];_need(type(x)is str and len(x)==64 and all(c in'0123456789abcdef'for c in x),'TASK_HASH')
    for key in('source_path_known_counts','source_path_unknown_counts'):
        a=np.asarray(task[key]);_need(a.shape==(len(h),2)and np.issubdtype(a.dtype,np.integer)and np.all((a>=0)&(a<=n)),'TASK_SOURCE_COUNTS')
    _need(np.array_equal(np.asarray(task['source_path_known_counts'])+np.asarray(task['source_path_unknown_counts']),np.full((len(h),2),n)),'TASK_SOURCE_COUNTS_TOTAL')
    return task


def declared_open_mask(issue_ns,horizon_minutes):
    horizons=_horizons(horizon_minutes);issue=issue_ns
    _need(isinstance(issue,np.ndarray)and issue.dtype==np.int64 and issue.ndim==1 and len(issue)>0
        and np.all(np.diff(issue)>0)and np.all(issue>0)and np.all(issue<TEST_START_NS)and np.all(issue%TICK_NS==0)
        and np.all(issue<=np.iinfo(np.int64).max-horizons[-1]*60_000_000_000),'DECLARED_ISSUE_CLOCK')
    out=np.empty((len(issue),len(horizons)),bool)
    for j in range(len(horizons)):
        starts=issue+j*TICK_NS
        out[:,j]=~scheduled_weekly_closure_mask(pd.to_datetime(starts,utc=True))
    out.flags.writeable=False;return out


def _source_arrays(arrays,certificate):
    cert=source._require_certificate(certificate);task=define_task(cert);h=len(task['horizon_minutes']);n=task['rows']
    _need(type(arrays)is dict and set(arrays)==set(source.TARGET_KEYS),'SOURCE_FIVE_ARRAYS')
    _need(_headers(arrays)==cert['array_headers'],'SOURCE_EXACT_ARRAY_BYTES')
    issue,rows,y,known,available=(arrays[k]for k in source.TARGET_KEYS)
    _need(issue.dtype==rows.dtype==np.int64 and issue.shape==rows.shape==(n,)and np.all(np.diff(issue)>0)and np.all(np.diff(rows)>0)
        and np.all(rows>=0)and np.all(issue>=task['lower_ns'])and np.all(issue<task['fit_cutoff_ns'])and np.all(issue%TICK_NS==0)
        and y.dtype==np.float64 and known.dtype==np.bool_ and available.dtype==np.int64
        and y.shape==known.shape==available.shape==(n,h,7),'SOURCE_AXES')
    open_clock=declared_open_mask(issue,task['horizon_minutes']);open_seen=np.zeros(n,bool)
    for j,minutes in enumerate(task['horizon_minutes']):
        endpoint=issue+minutes*60_000_000_000;open_seen|=open_clock[:,j]
        for c in range(7):
            use=known[:,j,c]
            _need(np.isfinite(y[use,j,c]).all()and np.isnan(y[~use,j,c]).all()
                and np.array_equal(available[:,j,c],np.where(use,endpoint,-1))and np.all(endpoint[use]<task['fit_cutoff_ns']),'SOURCE_KNOWN_UNKNOWN')
            _need(int(use.sum())==cert['known_counts'][j][c],'SOURCE_KNOWN_COUNTS')
            if c:_need(np.array_equal(use,known[:,j,1]),'SOURCE_COMMON_PATH_MASK')
        path=known[:,j,1];_need(np.all(open_seen[path]),'SOURCE_NONEMPTY_PATH')
        for lo,hi in((2,3),(5,6)):_need(np.all(y[path,j,lo]>=0)and np.all(y[path,j,hi]>=y[path,j,lo]),'SOURCE_ORDERED_MARKS')
    return task,open_clock


def derive_targets(source_arrays,source_certificate):
    task,clock=_source_arrays(source_arrays,source_certificate)
    out=derive_prefix_ledger_arrays(source_arrays,horizon_minutes=task['horizon_minutes'],declared_open=clock)
    validate_arrays(out,task)
    return out


def derive_prefix_ledger_arrays(source_arrays, *, horizon_minutes, declared_open):
    """Derive readonly compact arrays from caller-authenticated source paths and clock."""
    issue=source_arrays['issue_ns'];n=len(issue);h=len(horizon_minutes);clock=declared_open
    y,known=source_arrays['target_atr'],source_arrays['target_mask'];shape=(n,2)
    end=np.zeros(shape,np.int16);event=np.zeros(shape,np.int16);seen=np.zeros(shape,np.int16)
    mark=np.full((n,2,2),np.nan,np.float64);mark_at=np.full(shape,-1,np.int64);prefix_at=np.full(shape,-1,np.int64)
    code=np.full(shape,1,np.int8);active=np.ones(shape,bool);positive_seen=np.zeros(shape,bool)
    for j in range(h):
        path=known[:,j,1];lead=j+1
        for side,mf,opposite,lo,hi in((0,1,4,2,3),(1,4,1,5,6)):
            positive=np.zeros(n,bool);positive[path]=y[path,j,mf]>=THRESHOLD
            _need(not np.any(positive_seen[:,side]&path&~positive),'SOURCE_POSITIVE_CONTRADICTION')
            first=(seen[:,side]==0)&positive;seen[first,side]=lead;positive_seen[:,side]|=positive
            unknown=active[:,side]&~path;code[unknown,side]=np.where(end[unknown,side]>0,2,3);active[unknown,side]=False
            keep=active[:,side]&path;end[keep,side]=lead;prefix_at[keep,side]=issue[keep]+lead*TICK_NS
            hit=keep&positive
            if hit.any():
                lower=y[hit,j,lo];upper=y[hit,j,hi];before=np.maximum(0.,y[hit,j-1,opposite])if j else np.zeros(int(hit.sum()))
                _need(np.all(clock[hit,j])and np.isfinite(before).all()and np.all(lower>=before)
                    and np.array_equal(upper,np.maximum(0.,y[hit,j,opposite])),'EXACT_FIRST_HIT_BOUNDS')
                event[hit,side]=lead;mark[hit,side,0]=lower;mark[hit,side,1]=upper;mark_at[hit,side]=issue[hit]+lead*TICK_NS
                code[hit,side]=0;active[hit,side]=False
    out={'issue_ns':issue.copy(),'source_rows':source_arrays['source_rows'].copy(),'risk_end_lead':end,'event_lead':event,
        'first_observed_positive_lead':seen,'risk_mark_atr':mark,'risk_mark_available_ns':mark_at,'risk_prefix_available_ns':prefix_at,'censor_code':code}
    for a in out.values():a.flags.writeable=False
    return out


def validate_arrays(arrays,task_contract):
    task=_task(task_contract)
    return validate_prefix_ledger_arrays(arrays,expected_rows=task['rows'],horizon_minutes=task['horizon_minutes'],
        lower_ns=task['lower_ns'],observation_cutoff_ns=task['fit_cutoff_ns'],
        issue_ns_sha256=task['issue_ns_sha256'],source_rows_sha256=task['source_rows_sha256'])


def validate_prefix_ledger_arrays(arrays, *, expected_rows, horizon_minutes, lower_ns, observation_cutoff_ns, issue_ns_sha256, source_rows_sha256):
    """Validate compact storage, axes and strict availability for the supplied cohort."""
    n=expected_rows;h=len(horizon_minutes)
    _need(type(arrays)is dict and set(arrays)==set(TARGET_KEYS),'NINE_ARRAYS')
    shapes={key:([n]if key in('issue_ns','source_rows')else[n,2,2]if key=='risk_mark_atr'else[n,2])for key in TARGET_KEYS}
    for key,a in arrays.items():
        dtype='<i8'if key in('issue_ns','source_rows','risk_mark_available_ns','risk_prefix_available_ns')else'<i2'if key.endswith('lead')else'<f8'if key=='risk_mark_atr'else'|i1'
        _need(isinstance(a,np.ndarray)and a.dtype.str==dtype and list(a.shape)==shapes[key]and a.flags.c_contiguous,'LEDGER_STORAGE:'+key)
    issue,rows=arrays['issue_ns'],arrays['source_rows']
    _need(np.all(np.diff(issue)>0)and np.all(np.diff(rows)>0)and np.all(rows>=0)and np.all(issue>=lower_ns)and np.all(issue<observation_cutoff_ns)
        and np.all(issue%TICK_NS==0)and _digest(issue)==issue_ns_sha256 and _digest(rows)==source_rows_sha256,'PRESERVED_AXES')
    end,event,seen=(arrays[k]for k in('risk_end_lead','event_lead','first_observed_positive_lead'));code=arrays['censor_code'];mark=arrays['risk_mark_atr'];at=arrays['risk_mark_available_ns'];prefix=arrays['risk_prefix_available_ns']
    _need(np.all((end>=0)&(end<=h))and np.all((event>=0)&(event<=h))and np.all((seen>=0)&(seen<=h))and np.all((code>=0)&(code<=3)),'LEAD_CODE_DOMAINS')
    hit=event>0;known=end>0
    _need(np.array_equal(code==0,hit)and np.all(end[hit]==event[hit])and np.all(seen[hit]==event[hit])
        and np.all(end[code==1]==h)and np.all(event[code!=0]==0)
        and np.all((end[code==2]>0)&(end[code==2]<h))and np.all(end[code==3]==0)
        and np.all(seen[code==1]==0)and np.all((seen[(code>=2)]==0)|(seen[(code>=2)]>end[(code>=2)]+1)),'CENSOR_CONSISTENCY')
    _need(np.isfinite(mark[hit]).all()and np.isnan(mark[~hit]).all()and np.all(mark[hit,0]>=0)and np.all(mark[hit,1]>=mark[hit,0]),'MARK_KNOWN_UNKNOWN')
    _need(np.array_equal(at,np.where(hit,issue[:,None]+event.astype(np.int64)*TICK_NS,-1))
        and np.array_equal(prefix,np.where(known,issue[:,None]+end.astype(np.int64)*TICK_NS,-1))
        and np.all(at[hit]<observation_cutoff_ns)and np.all(prefix[known]<observation_cutoff_ns),'STRICT_AVAILABILITY')
    clock=declared_open_mask(issue,horizon_minutes)
    for side in range(2):
        ids=np.flatnonzero(hit[:,side]);_need(np.all(clock[ids,event[ids,side]-1]),'EVENT_ON_DECLARED_OPEN_SLOT')
    return n


def _certificate(certificate,task):
    cert=_sealed(certificate,'CERTIFICATE_SEAL');h=len(task['horizon_minutes']);n=task['rows']
    _need(cert.get('schema_version')==SCHEMA+'_target_certificate'and cert.get('population_role')=='TRAIN'
        and cert.get('task_contract_sha256')==task['contract_sha256']
        and all(cert.get(k)==task[k]for k in('target_contract_sha256','source_target_contract_sha256','source_target_certificate_sha256','rows','lower_ns','fit_cutoff_ns','horizon_minutes','side_order','mark_order','issue_ns_sha256','source_rows_sha256')),'CERTIFICATE_TASK_BINDING')
    source._ref(cert['source_ref']);_need(Path(cert['source_ref']['path']).name=='FIRST_HIT_TARGETS.npz','OWN_TARGET_ARCHIVE')
    headers=cert['array_headers'];_need(set(headers)==set(TARGET_KEYS),'CERTIFICATE_NINE_HEADERS')
    for key,v in headers.items():
        shape=[n]if key in('issue_ns','source_rows')else[n,2,2]if key=='risk_mark_atr'else[n,2]
        dtype='<i8'if key in('issue_ns','source_rows','risk_mark_available_ns','risk_prefix_available_ns')else'<i2'if key.endswith('lead')else'<f8'if key=='risk_mark_atr'else'|i1'
        _need(set(v)=={'dtype','shape','sha256'}and v['shape']==shape and v['dtype']==dtype and type(v['sha256'])is str and len(v['sha256'])==64 and all(c in'0123456789abcdef'for c in v['sha256']),'CERTIFICATE_HEADER')
    e=np.asarray(cert['event_counts']);_need(e.shape==(h,2)and np.issubdtype(e.dtype,np.integer)and np.all((e>=0)&(e<=n))and np.all(e.sum(axis=0)<=n),'CERTIFICATE_EVENT_COUNTS')
    _need(headers['issue_ns']['sha256']==task['issue_ns_sha256']and headers['source_rows']['sha256']==task['source_rows_sha256'],'CERTIFICATE_AXIS_HASHES')
    return cert


def make_target_certificate(arrays,task_contract,source_ref):
    task=_task(task_contract);validate_arrays(arrays,task);ref=source._ref(source_ref);_need(Path(ref['path']).name=='FIRST_HIT_TARGETS.npz','OWN_TARGET_ARCHIVE')
    h=len(task['horizon_minutes']);events=np.stack([np.bincount(arrays['event_lead'][:,s],minlength=h+1)[1:]for s in range(2)],axis=1)
    return _seal({'schema_version':SCHEMA+'_target_certificate','population_role':'TRAIN','task_contract_sha256':task['contract_sha256'],
        **{k:task[k]for k in('target_contract_sha256','source_target_contract_sha256','source_target_certificate_sha256','rows','lower_ns','fit_cutoff_ns','horizon_minutes','side_order','mark_order','issue_ns_sha256','source_rows_sha256')},
        'source_ref':ref,'array_headers':_headers(arrays),'event_counts':events.tolist(),
        'first_observed_positive_counts':(arrays['first_observed_positive_lead']>0).sum(axis=0,dtype=np.int64).tolist(),
        'censor_code_counts':[[int((arrays['censor_code'][:,s]==c).sum())for c in range(4)]for s in range(2)],
        'input_normalization_refit':False,'target_statistics_fits':0,'model_constructions':0,'NN_forwards':0,'TEST_rows':0})


def _factory(probability,means):
    p=np.asarray(probability,np.float64);m=np.asarray(means,np.float64);gap=m[:,:,1]-m[:,:,0]
    _need(np.all((p>0)&(p<1))and np.all(m[:,:,0]>=0)and np.all(gap>=0),'FACTORY_DOMAIN')
    latent=np.stack((np.log(p)-np.log1p(-p),np.sqrt(m[:,:,0]),np.sqrt(gap)),axis=-1).astype(np.float32)
    lower=latent[:,:,1]*latent[:,:,1];upper=lower+latent[:,:,2]*latent[:,:,2];decoded=np.stack((lower,upper),axis=-1)
    _need(np.isfinite(latent).all()and np.isfinite(decoded).all(),'FINITE_F32_FACTORY')
    return latent.tolist(),decoded.tolist(),(upper-lower).tolist(),(gap==0).tolist()


def fit_statistics(arrays,task_contract,certificate):
    task=_task(task_contract);cert=_certificate(certificate,task);validate_arrays(arrays,task);_need(_headers(arrays)==cert['array_headers'],'STATISTICS_EXACT_BYTES')
    n=task['rows'];h=len(task['horizon_minutes']);clock=declared_open_mask(arrays['issue_ns'],task['horizon_minutes']);end=arrays['risk_end_lead'];event=arrays['event_lead'];marks=arrays['risk_mark_atr']
    exposure=np.zeros((h,2),np.int64);events=np.zeros_like(exposure);means=np.full((h,2,2),np.nan);row_risk=np.zeros((n,2),np.int16);blocked=[]
    for j in range(h):
        for side in range(2):
            use=clock[:,j]&(end[:,side]>=j+1);row_risk[:,side]+=use.astype(np.int16);exposure[j,side]=int(use.sum())
            hit=event[:,side]==j+1;events[j,side]=int(hit.sum())
            if hit.any():means[j,side]=np.mean(marks[hit,side],axis=0,dtype=np.float64)
            if not(0<events[j,side]<exposure[j,side]):blocked.append({'lead':j+1,'side':side,'reason':'UNSUPPORTED_OR_ONE_CLASS_HAZARD'})
    _need(np.array_equal(events,np.asarray(cert['event_counts'])),'CERTIFICATE_EVENTS_PARITY')
    rms=np.full((2,2),np.nan)
    for side in range(2):
        values=marks[event[:,side]>0,side]
        if len(values):rms[side]=np.sqrt(np.mean(values*values,axis=0,dtype=np.float64))
    _need(np.isfinite(means[events>0]).all()and np.isfinite(rms[events.sum(axis=0)>0]).all(),'FINITE_TRAIN_STATISTICS')
    status='BLOCKED_SUPPORT'if blocked else'QUALIFIED'
    if not blocked and np.any(rms==0):status='BLOCKED_ZERO_RMS';blocked=[{'side':int(s),'bound':int(b),'reason':'ZERO_GLOBAL_RMS'}for s,b in np.argwhere(rms==0)]
    factory=(None,None,None,None)
    probability=np.full((h,2),np.nan);positive_exposure=exposure>0;probability[positive_exposure]=events[positive_exposure]/exposure[positive_exposure]
    if status=='QUALIFIED':
        _need(np.isfinite(rms).all()and np.all(rms>0),'POSITIVE_GLOBAL_MARK_RMS');factory=_factory(probability,means)
        decoded=np.asarray(factory[1],np.float64);gap=np.asarray(factory[2],np.float64)
        for j,side in np.ndindex(h,2):
            if means[j,side,0]>0 and decoded[j,side,0]==0:blocked.append({'lead':j+1,'side':side,'reason':'POSITIVE_LOWER_MEAN_COLLAPSED_F32'})
            if means[j,side,1]-means[j,side,0]>0 and gap[j,side]==0:blocked.append({'lead':j+1,'side':side,'reason':'POSITIVE_MEAN_GAP_COLLAPSED_F32'})
        if blocked:status='BLOCKED_FACTORY_F32_DEGENERACY'
    def nullable(a):return np.where(np.isfinite(a),a,None).tolist()
    byh={'identified_first_hit_counts':[],'observed_positive_counts':[],'strict_survival_prefix_counts':[]}
    for lead in range(1,h+1):
        byh['identified_first_hit_counts'].append(((event>0)&(event<=lead)).sum(axis=0,dtype=np.int64).tolist())
        byh['observed_positive_counts'].append(((arrays['first_observed_positive_lead']>0)&(arrays['first_observed_positive_lead']<=lead)).sum(axis=0,dtype=np.int64).tolist())
        byh['strict_survival_prefix_counts'].append(((end>=lead)&((event==0)|(event>lead))).sum(axis=0,dtype=np.int64).tolist())
    batch={'nominal_batch_rows':96,'batches':(n+95)//96,'tail_rows':n-((n+95)//96-1)*96,'any_risk_by_batch':[],'risk_cells_by_batch':[],'exact_events_by_batch':[]}
    for left in range(0,n,96):
        risk=int(row_risk[left:left+96].sum());batch['any_risk_by_batch'].append(risk>0);batch['risk_cells_by_batch'].append(risk);batch['exact_events_by_batch'].append(int((event[left:left+96]>0).sum()))
    return _seal({'schema_version':SCHEMA+'_FIT_statistics','status':status,'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        **{k:task[k]for k in('target_contract_sha256','source_target_contract_sha256','source_target_certificate_sha256','rows','nominal_batch_rows','global_trajectory_denominator','fit_cutoff_ns','horizon_minutes','side_order','mark_order','issue_ns_sha256','source_rows_sha256')},
        'target_array_headers':cert['array_headers'],'hazard_exposure_counts':exposure.tolist(),'event_counts':events.tolist(),'mark_counts':events.tolist(),
        'hazard_head_active':positive_exposure.tolist(),'hazard_probability_float64':nullable(probability),'mark_mean_atr_float64':nullable(means),'global_mark_rms_atr_float64':nullable(rms),
        'factory_latent_bias_float32':factory[0],'factory_decoded_mark_mean_atr_float32':factory[1],'factory_decoded_mark_gap_float32':factory[2],'factory_exact_zero_mean_gaps':factory[3],
        'blocked_heads':blocked,'batch_support':batch,'by_horizon_support':byh,'FIT_population_count':1,'target_statistics_fits':1,
        'input_normalization_refit':False,'SCORE_statistics':False,'epsilon_used':False,'clipping_used':False,'model_constructions':0,'NN_forwards':0,'TEST_rows':0})


def require_model_data(task,certificate,stats):
    task=_task(task);cert=_certificate(certificate,task);stats=_sealed(stats,'STATISTICS_SEAL');h=len(task['horizon_minutes'])
    _need(stats.get('schema_version')==SCHEMA+'_FIT_statistics'and stats.get('status')=='QUALIFIED'
        and stats.get('task_contract_sha256')==task['contract_sha256']and stats.get('target_certificate_sha256')==cert['contract_sha256']
        and all(stats.get(k)==task[k]for k in('target_contract_sha256','source_target_contract_sha256','source_target_certificate_sha256','rows','nominal_batch_rows','global_trajectory_denominator','fit_cutoff_ns','horizon_minutes','side_order','mark_order','issue_ns_sha256','source_rows_sha256'))
        and stats.get('target_array_headers')==cert['array_headers']and stats.get('event_counts')==cert['event_counts']and stats.get('mark_counts')==cert['event_counts']
        and stats.get('hazard_head_active')==np.ones((h,2),bool).tolist()and stats.get('blocked_heads')==[]and stats.get('FIT_population_count')==stats.get('target_statistics_fits')==1
        and all(stats.get(k)is False for k in('input_normalization_refit','SCORE_statistics','epsilon_used','clipping_used'))
        and all(type(stats.get(k))is int and stats[k]==0 for k in('model_constructions','NN_forwards','TEST_rows')),'QUALIFIED_TRAIN_STATISTICS')
    exposure=np.asarray(stats['hazard_exposure_counts']);events=np.asarray(stats['event_counts']);p=np.asarray(stats['hazard_probability_float64'],np.float64);means=np.asarray(stats['mark_mean_atr_float64'],np.float64);rms=np.asarray(stats['global_mark_rms_atr_float64'],np.float64)
    _need(exposure.shape==events.shape==p.shape==(h,2)and np.issubdtype(exposure.dtype,np.integer)and np.issubdtype(events.dtype,np.integer)
        and np.all((events>0)&(events<exposure)&(exposure<=task['rows']))and np.array_equal(p,events/exposure)
        and means.shape==(h,2,2)and np.isfinite(means).all()and np.all(means[:,:,0]>=0)and np.all(means[:,:,1]>=means[:,:,0])
        and rms.shape==(2,2)and np.isfinite(rms).all()and np.all(rms>0),'SUPPORTED_COUNTS_AND_MARKS')
    factory=_factory(p,means)
    for key,value in zip(('factory_latent_bias_float32','factory_decoded_mark_mean_atr_float32','factory_decoded_mark_gap_float32','factory_exact_zero_mean_gaps'),factory):_need(stats.get(key)==value,'FACTORY_METADATA_PARITY:'+key)
    decoded=np.asarray(factory[1],np.float64);gap=np.asarray(factory[2],np.float64)
    _need(np.all((means[:,:,0]==0)|(decoded[:,:,0]>0))and np.all(((means[:,:,1]-means[:,:,0])==0)|(gap>0)),'FACTORY_NO_POSITIVE_COLLAPSE')
    return task,cert,stats


# Separate conditional first-side task; original hazard/mark contracts remain unchanged.
FIRST_SIDE_SCHEMA='gx1_native_m5_first_side_conditional_targets_v1'
FIRST_SIDE_MODEL_FUNCTION='native_m5_first_side_conditional'
FIRST_SIDE_HORIZONS=list(range(5,241,5))


def first_side_labels(ledger,lead):
    """Exact audited order evidence; later occurrence never supplies missing order."""
    _need(type(lead)is int and 1<=lead<=48,'FIRST_SIDE_LEAD')
    event,end=ledger['event_lead'],ledger['risk_end_lead'];up,down=event[:,0],event[:,1]
    first_up=(up>0)&(up<=lead)&(end[:,1]>=up)&((down==0)|(up<down))
    first_down=(down>0)&(down<=lead)&(end[:,0]>=down)&((up==0)|(down<up))
    first_known=first_up|first_down
    no_hit=(end>=lead).all(axis=1)&((event==0)|(event>lead)).all(axis=1)
    same_bar=(up>0)&(up<=lead)&(up==down);other_unknown=~(first_known|no_hit|same_bar)
    _need(np.all(first_up.astype(np.int8)+first_down+no_hit+same_bar+other_unknown==1),'FIRST_SIDE_PARTITION')
    seen=ledger['first_observed_positive_lead'];positive=(seen>0)&(seen<=lead)
    negative=(end>=lead)&((event==0)|(event>lead))
    _need(not np.any(positive&negative),'FIRST_SIDE_DISJOINT_OCCURRENCE_EVIDENCE')
    known=positive|negative
    strata={'known_only_one_occurrence':first_known&known.all(axis=1)&~positive.all(axis=1),
        'later_both_occurrence':first_known&positive.all(axis=1),
        'other_side_occurrence_UNKNOWN':first_known&~known.all(axis=1)}
    _need(np.array_equal(sum(mask.astype(np.int8)for mask in strata.values()),first_known.astype(np.int8)),
        'FIRST_SIDE_STRATA_PARTITION')
    return first_up,first_down,no_hit,same_bar,other_unknown,strata


def first_side_supervision(ledger,horizon_minutes):
    _need(horizon_minutes==FIRST_SIDE_HORIZONS,'FIRST_SIDE_ALL48_HORIZONS')
    n=len(ledger['issue_ns']);positive=np.empty((n,48),bool);known=np.empty_like(positive)
    for j in range(48):
        up,down,*_=first_side_labels(ledger,j+1);positive[:,j]=up;known[:,j]=up|down
    positive.flags.writeable=known.flags.writeable=False
    return positive,known


def define_first_side_task(ledger_task,ledger_certificate):
    task=_task(ledger_task);cert=_certificate(ledger_certificate,task)
    _need(task['horizon_minutes']==FIRST_SIDE_HORIZONS,'FIRST_SIDE_ALL48_HORIZONS')
    return _seal({'schema_version':FIRST_SIDE_SCHEMA+'_task','model_function':FIRST_SIDE_MODEL_FUNCTION,
        'ledger_task':task,'ledger_certificate':cert,
        **{k:task[k]for k in('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','horizon_minutes','nominal_batch_rows')},
        'meaning':'P(first_UP_given_first_side_identifiable_by_H_and_issue_inputs)',
        'truth_owner':'gx1.contracts.native_m5_first_hit_opportunity_targets_v1.first_side_labels',
        'same_bar_order_known':False,'known_no_hit_is_FLAT':False,'future_outcome_filter':False,
        'all_identified_first_side_including_later_BOTH':True,'risk_or_MAE_filter':False,
        'input_normalization_refit':False,'future_target_metadata_as_model_input':False,'TEST_authorized':False})


def _first_side_task(value):
    task=_sealed(value,'FIRST_SIDE_TASK_SEAL')
    _need(task==define_first_side_task(task['ledger_task'],task['ledger_certificate']),'FIRST_SIDE_TASK_IDENTITY')
    return task


def make_first_side_target_certificate(arrays,task_contract):
    task=_first_side_task(task_contract);ledger_cert=task['ledger_certificate']
    validate_arrays(arrays,task['ledger_task'])
    _need(_headers(arrays)==ledger_cert['array_headers'],'FIRST_SIDE_EXACT_LEDGER_BYTES')
    positive,known=first_side_supervision(arrays,task['horizon_minutes']);n=task['rows']
    batch_counts=[int(known[left:left+96].sum())for left in range(0,n,96)]
    return _seal({'schema_version':FIRST_SIDE_SCHEMA+'_target_certificate','population_role':'TRAIN',
        'task_contract_sha256':task['contract_sha256'],'ledger_certificate_sha256':ledger_cert['contract_sha256'],
        **{k:task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','horizon_minutes','nominal_batch_rows')},
        'source_ref':ledger_cert['source_ref'],'array_headers':ledger_cert['array_headers'],
        'supervision_headers':_headers({'first_UP':positive,'first_side_known':known}),
        'known_counts':known.sum(axis=0,dtype=np.int64).tolist(),'UP_counts':positive.sum(axis=0,dtype=np.int64).tolist(),
        'DOWN_counts':(known&~positive).sum(axis=0,dtype=np.int64).tolist(),
        'batch_support':{'nominal_batch_rows':96,'batches':len(batch_counts),'tail_rows':n-(len(batch_counts)-1)*96,
            'any_first_side_by_batch':[count>0 for count in batch_counts],'known_first_cells_by_batch':batch_counts},
        'target_statistics_fits':0,'input_normalization_refit':False,'future_target_metadata_as_model_input':False,'TEST_rows':0})


def _first_side_certificate(certificate,task):
    cert=_sealed(certificate,'FIRST_SIDE_CERTIFICATE_SEAL');n=task['rows'];old=task['ledger_certificate']
    _need(cert.get('schema_version')==FIRST_SIDE_SCHEMA+'_target_certificate'and cert.get('population_role')=='TRAIN'
        and cert.get('task_contract_sha256')==task['contract_sha256']and cert.get('ledger_certificate_sha256')==old['contract_sha256']
        and all(cert.get(k)==task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','horizon_minutes','nominal_batch_rows'))
        and cert.get('source_ref')==old['source_ref']and cert.get('array_headers')==old['array_headers']
        and all(type(cert.get(k))is int and cert[k]==0 for k in('target_statistics_fits','TEST_rows'))
        and cert.get('input_normalization_refit')is cert.get('future_target_metadata_as_model_input')is False,'FIRST_SIDE_CERTIFICATE_IDENTITY')
    headers=cert['supervision_headers'];_need(set(headers)=={'first_UP','first_side_known'},'FIRST_SIDE_SUPERVISION_KEYS')
    for header in headers.values():
        _need(set(header)=={'dtype','shape','sha256'}and header['dtype']=='|b1'and header['shape']==[n,48]
            and type(header['sha256'])is str and len(header['sha256'])==64 and all(c in'0123456789abcdef'for c in header['sha256']),
            'FIRST_SIDE_SUPERVISION_HEADER')
    for key in('known_counts','UP_counts','DOWN_counts'):
        values=cert[key];_need(type(values)is list and len(values)==48 and all(type(v)is int and 0<=v<=n for v in values),'FIRST_SIDE_COUNTS')
    known,up,down=(np.asarray(cert[k],np.int64)for k in('known_counts','UP_counts','DOWN_counts'))
    _need(np.array_equal(known,up+down),'FIRST_SIDE_CLASS_COUNT_CLOSURE')
    support=cert['batch_support'];b=(n+95)//96;counts=support['known_first_cells_by_batch']
    _need(set(support)=={'nominal_batch_rows','batches','tail_rows','any_first_side_by_batch','known_first_cells_by_batch'}
        and all(type(support[k])is int for k in('nominal_batch_rows','batches','tail_rows'))
        and support['nominal_batch_rows']==96 and support['batches']==b and support['tail_rows']==n-(b-1)*96
        and type(counts)is list and len(counts)==b and all(type(v)is int and 0<=v<=min(96,n-i*96)*48 for i,v in enumerate(counts))
        and support['any_first_side_by_batch']==[v>0 for v in counts]
        and all(type(v)is bool for v in support['any_first_side_by_batch'])and sum(counts)==int(known.sum()),'FIRST_SIDE_BATCH_SUPPORT')
    return cert


def _first_side_statistics(task,cert):
    known=np.asarray(cert['known_counts'],np.int64);up=np.asarray(cert['UP_counts'],np.int64)
    supported=(up>0)&(up<known);qualified=bool(supported.all());p=np.full(48,np.nan,np.float64)
    nonempty=known>0;p[nonempty]=up[nonempty]/known[nonempty]
    factory=(np.log(p)-np.log1p(-p)).astype(np.float32).astype(np.float64).tolist()if qualified else None
    return _seal({'schema_version':FIRST_SIDE_SCHEMA+'_FIT_statistics','status':'QUALIFIED'if qualified else'BLOCKED_SUPPORT',
        'task_contract_sha256':task['contract_sha256'],'target_certificate_sha256':cert['contract_sha256'],
        **{k:task[k]for k in('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','horizon_minutes','nominal_batch_rows')},
        'supervision_headers':cert['supervision_headers'],'known_counts':cert['known_counts'],'UP_counts':cert['UP_counts'],
        'DOWN_counts':cert['DOWN_counts'],'global_known_first_cells':int(known.sum()),'batch_support':cert['batch_support'],
        'probability_UP_float64':np.where(np.isfinite(p),p,None).tolist(),'factory_logits_float32':factory,
        'blocked_horizons':[int(j)for j in np.flatnonzero(~supported)],'target_statistics_fits':1,'FIT_population_count':1,
        'input_normalization_refit':False,'SCORE_statistics':False,'epsilon_used':False,'clipping_used':False,
        'horizon_class_or_utility_weights':False,'model_constructions':0,'NN_forwards':0,'TEST_rows':0})


def fit_first_side_statistics(arrays,task_contract,certificate):
    task=_first_side_task(task_contract);cert=_first_side_certificate(certificate,task)
    _need(make_first_side_target_certificate(arrays,task)==cert,'FIRST_SIDE_STATISTICS_EXACT_BYTES')
    return _first_side_statistics(task,cert)


def require_first_side_model_data(task,certificate,stats):
    task=_first_side_task(task);cert=_first_side_certificate(certificate,task);stats=_sealed(stats,'FIRST_SIDE_STATISTICS_SEAL')
    _need(stats==_first_side_statistics(task,cert)and stats['status']=='QUALIFIED'
        and all(type(stats.get(k))is int and stats[k]==v for k,v in
            (('target_statistics_fits',1),('FIT_population_count',1),('model_constructions',0),('NN_forwards',0),('TEST_rows',0))),
        'FIRST_SIDE_QUALIFIED_TRAIN_STATISTICS')
    return task,cert,stats
