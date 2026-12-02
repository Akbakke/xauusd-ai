"""Synthetic adapter mechanisms only; genuine performance/utility remain unmeasured."""
import copy
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from gx1.audit import native_m5_price_path_episode_study_v1 as w

BASE = int(np.datetime64('2024-01-01', 'ns').astype(np.int64))
TICK = w.episode.TICK


def setup(tmp_path, monkeypatch, *, role='context', probe_scope=None, n_native=8):
    def publish(name, value):
        path = tmp_path/name; path.write_text(json.dumps(value, sort_keys=True, allow_nan=False)); return w.owner.ref(path)
    def arrays(name, value):
        path = tmp_path/name; np.savez(path, **value); return w.owner.ref(path)
    spec = w.target.issue_path_contract(); original = publish('original.json', {'original': True})
    native = publish('native.json', {'source': 'synthetic'})
    prices = np.resize(np.array([100.,103.,104.,102.,99.,101.,104.,102.]), n_native)
    close = BASE + np.arange(-120, n_native, dtype=np.int64)*TICK
    c = np.r_[np.full(120, 100.), prices]; ohlc = np.column_stack((c,c+.5,c-.5,c))
    bars = {}
    for tf, ticks, offset in [('M5',1,0),('M15',3,0),('H1',12,0),('H4',48,24),('D1',288,264)]:
        duration = ticks*TICK; origin = offset*TICK; last = ((int(close[-1])-origin)//duration)*duration+origin
        clock = last + np.arange(-400,2,dtype=np.int64)*duration
        bars[tf] = SimpleNamespace(available_ns=clock, ohlc=np.tile([100.,100.5,99.5,100.],(len(clock),1)))
    tape = SimpleNamespace(issue_ns=close, source_row=np.arange(len(close),dtype=np.int64), ohlc=ohlc,
        bars_by_timeframe=bars, source_ref=native)
    monkeypatch.setattr(w.target,'wilder_atr',lambda high,low,close,period: pd.Series(np.ones(len(close))))
    monkeypatch.setattr(w.owner,'load_tape',lambda plan:tape)
    issue_rows = np.array([121,122,124],np.int64); issue=close[issue_rows]; n=len(issue)
    available = np.column_stack([bars[tf].available_ns[np.searchsorted(bars[tf].available_ns,issue,side='right')-1] for tf in w.episode.TF])
    fit = {'rows':10,'lower_ns':BASE-1000*TICK,'upper_ns':BASE,'issue_ns_sha256':'b'*64,
        'source_rows_sha256':'c'*64,'arrays':original,'certificate':original}
    score = {'rows':n,'lower_ns':BASE,'upper_ns':BASE+400*TICK,
        'issue_ns_sha256':w.owner.digest(issue),'source_rows_sha256':w.owner.digest(issue_rows),
        'arrays':original,'certificate':original}
    manifest = {'schema_version':'gx1_native_future_state_oof_fold_manifest_v1','fold_id':'F3',
        'source_snapshot':original,'source_dataset':original,'fit':fit,'score':score}
    old_ref = publish('manifest.json',manifest)
    values=np.broadcast_to(np.array([.25,.5,.75,1.]),(5,2,4)).copy(); known=np.ones(values.shape,bool)
    doc=w.episode._seal({'schema_version':w.dataset.SCHEMA+'_fit_levels','fold_id':'F3',
        'target_contract_sha256':spec['contract_sha256'],'native_source_ref':native,
        'timeframes':list(w.episode.TF),'side_order':['UP','DOWN'],'level_names':spec['event_level_names'],
        'quantiles':spec['event_quantiles'],'domain':'strictly_positive_mfe_atr','score_labels_used':False,
        'fit_cutoff_ns':BASE,'original_population':fit,'levels_atr':values.tolist(),'level_known':known.tolist(),
        'levels_array_sha256':w.owner.digest(values),'level_known_sha256':w.owner.digest(known)})
    levels_ref=publish('levels.json',doc); schema=w.dataset.model_schema('F3',levels_ref); schema_ref=publish('schema.json',schema)
    shape=(n,5,2,4); ev={key:np.zeros(shape,bool) for key in ('hit','hit_known','first_hit_bar_known')}
    for key in ('event_available_ns','first_hit_interval_lower_ns','first_hit_interval_upper_ns','first_observed_hit_source_row','right_censor_ns'):
        ev[key]=np.full(shape,-1,np.int64)
    ev['censor_reason']=np.full(shape,3,np.int8);ev['opposite_hit_order_code']=np.full((n,5,4),-1,np.int8)
    for i,side,row in [(0,0,122),(0,1,123),(1,1,123),(2,0,125),(2,1,125)]:
        ix=(i,2,side,3)
        for key in ('hit','hit_known','first_hit_bar_known'):ev[key][ix]=True
        ev['first_hit_interval_lower_ns'][ix]=close[row]-TICK
        ev['first_hit_interval_upper_ns'][ix]=ev['event_available_ns'][ix]=close[row]
        ev['first_observed_hit_source_row'][ix]=row;ev['censor_reason'][ix]=0
    ev['opposite_hit_order_code'][0,2,3]=1;ev['opposite_hit_order_code'][2,2,3]=3
    endpoint=issue[:,None]+np.asarray(spec['horizon_minutes'],np.int64)[None]*60_000_000_000
    target_arrays={'issue_ns':issue,'source_rows':issue_rows,'native_source_row':issue_rows.copy(),
        'endpoint_ns':endpoint,'path_mature':endpoint<score['upper_ns'],'path_observed':np.zeros((n,5),bool),
        'terminal_observed':np.zeros((n,5),bool),'atr_asof':np.ones((n,5)), 'atr_asof_available_ns':available,
        'reference_price':c[issue_rows],'reference_available_ns':issue.copy()}
    for key in ('peak_source_row','peak_bar_start_ns','peak_available_ns'):target_arrays[key]=np.full((n,5,2),-1,np.int64)
    target_arrays.update({'path_event_'+key:value for key,value in ev.items()})
    target_ref=arrays('events.npz',target_arrays)
    cert={'schema_version':w.dataset.SCHEMA+'_population_certificate','fold_id':'F3','population_role':'SCORE',
        'TEST_rows':0,'M1_used':False,'original_arrays':original,'original_certificate':original,
        'source_snapshot':original,'source_dataset':original,'model_schema':schema_ref,'levels':levels_ref,
        'target_contract_sha256':schema['contract_sha256'],'native_source_row_sha256':score['source_rows_sha256'],
        **{key:score[key] for key in ('rows','lower_ns','upper_ns','issue_ns_sha256','source_rows_sha256')},
        'arrays':target_ref,'array_headers':w.dataset._headers(target_arrays)}
    cert_ref=publish('score_certificate.json',cert)
    raw_ref=arrays('raw.npz',{'dummy':np.array([1],np.int64)})
    raw_plan={'source_spec':{'manifest':native,'cutoff_ns':w.dataset.CUTOFF_NS}}
    raw_plan_ref=publish('raw_plan.json',raw_plan)
    raw_result={'plan':raw_plan_ref,'target_tape':raw_ref,'source_spec':raw_plan['source_spec'],
        'source_unchanged':True,'test_data_used':False,'report':{'array_shapes':{'issue_ns':[len(close)]}}}
    raw_result_ref=publish('raw_result.json',raw_result)
    inputs={'raw_plan':raw_plan_ref,'raw_result':raw_result_ref,'raw_tape':raw_ref,'native_manifest':native,
        'old_fold_manifest':old_ref,'fit_levels':levels_ref,'score_population_certificate':cert_ref,
        'model_schema':schema_ref,'context_contract':publish('context_contract.json',w.context_contract())}
    fixed=publish('fixed_rule_plan.json',{'fixed_before_score':True})
    plan={'kind':'episode','role':role,'device':'cpu','fold_id':'F3','inputs':inputs,
        'limits':{'max_native_rows':len(close),'max_issues':n,'max_legs':5*len(close),'chunk_rows':96,
            'probe_native_rows':96,'probe_issue_rows':n,'probe_leg_rows':192},
        'frozen_rule_binding':{'plan':fixed,'rule':w.readout.fixed_diagnostic_rule()}}
    if role=='probe':plan['probe_scope']=probe_scope
    return {'plan':plan,'publish':publish,'arrays':arrays,'tape':tape,'target_arrays':target_arrays,'cert':cert,'schema':schema,'manifest':manifest}


def publish_context(f):
    p=copy.deepcopy(f['plan']);p['role']='context';p.pop('probe_scope',None)
    result=w.run_stage(p,w.prepare(p)); private=result.pop('private_arrays')
    result['private_arrays']={key:{'arrays':f['arrays'](key+'.npz',value),'array_headers':w.dataset._headers(value)} for key,value in private.items()}
    result.update(source_unchanged=True,policy_unchanged=True,all_input_bookends=True)
    return result, f['publish']('context_result.json',result)


def add_primitive(f,kind='tcn'):
    p=f['plan'];m=f['manifest'];schema=f['schema'];n=f['cert']['rows']
    ident={'fold_id':'F3','target_contract_sha256':schema['contract_sha256'],
        'inputs':{key:p['inputs'][key] for key in ('old_fold_manifest','score_population_certificate')},
        'populations':{pop:{key:m[pop][key] for key in ('rows','lower_ns','upper_ns','issue_ns_sha256','source_rows_sha256')} for pop in ('fit','score')}}
    z=np.full((n,40),np.nan);valid=np.zeros(z.shape,bool);z[:,23]=[0.,-1.,1.];valid[:,23]=True;z[:,19]=0.;valid[:,19]=True
    a={'issue_ns':f['target_arrays']['issue_ns'],'source_rows':f['target_arrays']['source_rows'],
        'event_logits':z,'event_prediction_valid':valid,'regression':np.full((n,35),np.nan),'regression_prediction_valid':np.zeros((n,35),bool)}
    status={group:[{'name':name,'status':'SUPPORTED' if group=='event' and j in (19,23) else 'UNKNOWN_NO_FIT_SUPPORT'} for j,name in enumerate(schema[group+'_names'])] for group in ('regression','event')}
    meta={'identity':ident,'head_status':status,'regression_names':schema['regression_names'],'event_names':schema['event_names']}
    result={'role':'scientific','kind':kind,'complete':True,'identity':ident,'head_status':status,
        'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
        'SCORE_predictions':{'arrays':f['arrays']('primitives.npz',a),'metadata':meta}}
    p['inputs']['primitive_result']=f['publish']('primitive_result.json',result)
    return result,a


def readout_fixture(tmp_path,monkeypatch,*,probe=False,n_native=8):
    f=setup(tmp_path,monkeypatch,n_native=n_native);context,ref=publish_context(f)
    f['plan']['role']='probe' if probe else 'readout'
    if probe:f['plan']['probe_scope']='readout'
    f['plan']['inputs'].update(episode_context_result=ref,episode_context_arrays=context['private_arrays']['EPISODE_CONTEXT']['arrays'])
    add_primitive(f);return f


def test_context_contract_names_exact_owner_and_never_relabels_state():
    c=w.context_contract();assert c['ATR_period']==14 and c['new_fit'] is False
    assert c['contract_sha256']==w.episode._sha({k:v for k,v in c.items() if k!='contract_sha256'})
    assert not c['future_pivots_are_model_inputs'] and not c['source_gap_is_close_observed']


def test_full_context_all_five_scales_exact_parity_and_private_ledgers(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch);prepared=w.prepare(f['plan']);x=w.run_stage(f['plan'],prepared)
    assert prepared['full_native_rows']==x['full_native_rows']==8
    assert x['context']['common_issue_ATR_price_parity_rows']==3 and x['context']['common_issue_parity_all5TF']
    assert x['context']['complete_SCORE_year'] and x['context']['state']['finished']
    assert set(x['context']['per_scale'])==set(w.episode.TF)
    legs=x['private_arrays']['EPISODE_CONTEXT']['legs'];assert np.sum(legs['status']==0)==10
    assert not x['readout_completed'] and x['readout_seconds'] is None
    assert x['model_fits']==x['NN_forwards']==x['prior_fits']==x['feature_gathers']==0
    json.dumps({k:v for k,v in x.items() if k!='private_arrays'},allow_nan=False)


def test_context_only_probe_is_bounded_and_never_emits_artificial_tail(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch,role='probe',probe_scope='context_only',n_native=240)
    prepared=w.prepare(f['plan']);x=w.run_stage(f['plan'],prepared)
    assert prepared['full_native_rows']==x['full_native_rows']==240 and x['context']['native_close_rows']==96
    assert not x['context']['state']['finished'] and not x['context']['complete_SCORE_year']
    assert not np.any(x['private_arrays']['EPISODE_CONTEXT']['legs']['status']==4)
    assert not x['readout_completed'] and x['readout_seconds'] is None
    assert x['context']['timing']['native_close_denominator']==96


def test_chunked_context_keeps_original_state_and_all_native_rows(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch,n_native=240);x=w.run_stage(f['plan'],w.prepare(f['plan']))
    assert x['context']['state']['processed_rows']==240 and x['context']['state']['finished']
    assert x['context']['native_close_rows']==240 and x['context']['common_issue_ATR_price_parity_rows']==3
    assert x['private_arrays']['EPISODE_CONTEXT']['source_rows'].tolist()==list(range(120,360))


@pytest.mark.parametrize('kind',['linear_logistic','tcn','patch','frozen_probe'])
def test_all_frozen_generic_kinds_reuse_context_allissues_and_full_axes(tmp_path,monkeypatch,kind):
    f=readout_fixture(tmp_path,monkeypatch);add_primitive(f,kind)
    x=w.run_stage(f['plan'],w.prepare(f['plan']))
    assert x['readout_completed'] and x['readout']['issues_evaluated']==3
    assert x['readout']['all_certified_SCORE_issues'] and x['readout']['full_episode_readout_completed']
    assert x['readout']['complete_leg_denominator']==x['readout']['full_complete_leg_denominator']==10
    assert x['readout']['reports']['whole_close_episode_association']['captured_before_origin']==1
    assert not x['P_own_hit_is_P_episode'] and not x['economic_edge_proven']
    assert set(x['private_arrays'])=={'EPISODE_READOUT'}
    assert all(a.dtype!=object for a in x['private_arrays']['EPISODE_READOUT'].values())
    json.dumps({k:v for k,v in x.items() if k!='private_arrays'},allow_nan=False)


def test_readout_probe_has_allissues_firstlast192_completed_legs_exactdenominator(tmp_path,monkeypatch):
    f=readout_fixture(tmp_path,monkeypatch,probe=True,n_native=240);x=w.run_stage(f['plan'],w.prepare(f['plan']))
    r=x['readout'];assert r['issues_evaluated']==3 and r['full_complete_leg_denominator']>192
    assert r['complete_leg_denominator']==192 and not r['full_episode_readout_completed']
    assert r['timing']['issue_times_complete_leg_pairs']==3*192
    assert len(x['private_arrays']['EPISODE_READOUT']['evaluated_full_leg_indices'])==192


@pytest.mark.parametrize('mutation',['wrong_fold','wrong_hash_domain','wrong_source','wrong_level_cutoff','wrong_certificate_axis'])
def test_prepare_rejects_wrong_own_bindings(tmp_path,monkeypatch,mutation):
    f=setup(tmp_path,monkeypatch);p=f['plan']
    if mutation=='wrong_fold':p['fold_id']='F4'
    elif mutation=='wrong_hash_domain':
        c=f['cert'];c['target_contract_sha256']=w.target.issue_path_contract()['contract_sha256'];p['inputs']['score_population_certificate']=f['publish']('bad_certificate.json',c)
    elif mutation=='wrong_source':p['inputs']['native_manifest']=f['publish']('other_source.json',{})
    elif mutation=='wrong_level_cutoff':
        d=w.owner.read(p['inputs']['fit_levels']);d['fit_cutoff_ns']-=TICK;d=w.episode._seal({k:v for k,v in d.items() if k!='contract_sha256'});p['inputs']['fit_levels']=f['publish']('bad_levels.json',d)
    else:
        c=f['cert'];c['issue_ns_sha256']='f'*64;p['inputs']['score_population_certificate']=f['publish']('bad_certificate.json',c)
    with pytest.raises(ValueError):w.prepare(p)


@pytest.mark.parametrize('field',['max_native_rows','max_issues','max_legs','chunk_rows','probe_native_rows','probe_issue_rows','probe_leg_rows'])
def test_limits_are_explicit_exact_and_bool_is_not_int(tmp_path,monkeypatch,field):
    f=setup(tmp_path,monkeypatch);f['plan']['limits'][field]=True
    with pytest.raises(ValueError,match='EXPLICIT_LIMITS'):w.prepare(f['plan'])


@pytest.mark.parametrize('mutation',['ATR_value','ATR_clock','native_price','source_row'])
def test_context_requires_full_common_price_ATR_and_clock_parity(tmp_path,monkeypatch,mutation):
    f=setup(tmp_path,monkeypatch);prepared=w.prepare(f['plan'])
    if mutation=='ATR_value':prepared['targets']['atr_asof'][0,4]+=1
    elif mutation=='ATR_clock':prepared['targets']['atr_asof_available_ns'][0,4]+=TICK
    elif mutation=='native_price':prepared['targets']['reference_price'][0]+=1
    else:prepared['targets']['native_source_row'][0]+=1
    with pytest.raises(ValueError,match='ALL_COMMON_ISSUE_ATR_PRICE_PARITY'):w.run_stage(f['plan'],prepared)


def test_ATR_computation_excludes_future_TF_bars_and_joins_existing_close_clock(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch);calls=[]
    def checked(high,low,close,period):
        calls.append((len(close),period));assert (high<1000).all();return pd.Series(np.ones(len(close)))
    for bars in f['tape'].bars_by_timeframe.values():bars.ohlc[-1,1]=1000.
    monkeypatch.setattr(w.target,'wilder_atr',checked)
    w.run_stage(f['plan'],w.prepare(f['plan']))
    assert len(calls)==5 and all(period==14 for _,period in calls)


@pytest.mark.parametrize('mutation',['technical_parent','nonfinite_logit','head_validity','axis_mismatch','SURV_CDF','future_FIT'])
def test_fixed_primitive_parent_rejects_wrong_role_nonfinite_and_unknown_alias(tmp_path,monkeypatch,mutation):
    f=readout_fixture(tmp_path,monkeypatch);parent,a=add_primitive(f)
    if mutation=='technical_parent':parent['role']='warm'
    elif mutation=='SURV_CDF':parent['kind']='survival'
    elif mutation=='future_FIT':parent['identity']['populations']['fit']['upper_ns']+=TICK
    else:
        if mutation=='nonfinite_logit':a['event_logits'][0,23]=np.inf
        elif mutation=='head_validity':a['event_prediction_valid'][0,23]=False;a['event_logits'][0,23]=np.nan
        else:a['source_rows']=a['source_rows'].copy();a['source_rows'][0]+=1
        parent['SCORE_predictions']['arrays']=f['arrays']('bad_primitives.npz',a)
    f['plan']['inputs']['primitive_result']=f['publish']('bad_parent.json',parent)
    with pytest.raises(ValueError):w.prepare(f['plan'])


@pytest.mark.parametrize('mutation',['unfinished','wrong_bytes','wrong_descriptor'])
def test_readout_never_accepts_partial_or_misbound_context(tmp_path,monkeypatch,mutation):
    f=readout_fixture(tmp_path,monkeypatch);p=f['plan'];parent=w.owner.read(p['inputs']['episode_context_result'])
    if mutation=='unfinished':parent['context']['complete_SCORE_year']=False
    elif mutation=='wrong_descriptor':parent['identity']['SCORE_descriptor']['upper_ns']-=TICK
    else:p['inputs']['episode_context_arrays']=f['arrays']('other_context.npz',{'wrong':np.array([1])})
    p['inputs']['episode_context_result']=f['publish']('bad_context.json',parent)
    with pytest.raises(ValueError):w.prepare(p)


@pytest.mark.parametrize('argument',['initial_reference','resume_checkpoint','expected_next_proof'])
def test_episode_worker_cannot_take_model_state_or_resume_authority(tmp_path,monkeypatch,argument):
    f=setup(tmp_path,monkeypatch);prepared=w.prepare(f['plan'])
    with pytest.raises(ValueError,match='NO_MODEL_STATE'):w.run_stage(f['plan'],prepared,**{argument:{'fake':True}})


def test_changed_plan_after_prepare_is_rejected(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch);prepared=w.prepare(f['plan']);f['plan']['limits']['chunk_rows']=97
    with pytest.raises(ValueError,match='EXACT_EPISODE_STAGE'):w.run_stage(f['plan'],prepared)


def test_changed_EVENT_array_bytes_are_rejected_before_decode(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch);path=f['cert']['arrays']['path']
    with open(path,'ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='ARRAY_BYTES'):w.prepare(f['plan'])


def test_context_only_probe_with_no_common_modelissues_reports_unmeasured_parity(tmp_path,monkeypatch):
    f=setup(tmp_path,monkeypatch,role='probe',probe_scope='context_only',n_native=240)
    prepared=w.prepare(f['plan']);prepared['targets']['issue_ns']=BASE+np.array([150,151,152],np.int64)*TICK
    x=w.run_stage(f['plan'],prepared)
    assert x['context']['common_issue_ATR_price_parity_rows']==0
    assert not x['context']['common_issue_parity_all5TF']
    assert x['context']['common_issue_parity_status']=='NO_COMMON_ISSUES_IN_BOUNDED_PREFIX'
    assert x['readout_completed'] is False and x['readout_seconds'] is None
