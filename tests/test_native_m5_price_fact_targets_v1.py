"""Price facts retain known endpoints independently of FSM/ATR definitions."""
import copy
from types import MappingProxyType
import numpy as np
import pytest
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_m5_price_fact_targets_v1 as fact

TICK=native.TICK_NS
SOURCE={'path':'/synthetic/native_manifest.json','sha256':'a'*64}


def _tape(close,*,omit=(),start=TICK):
    close=np.asarray(close,np.float64);clock=start+np.arange(len(close),dtype=np.int64)*TICK
    ohlc=np.column_stack((close,close+1.,close-1.,close));source=100+np.arange(len(close),dtype=np.int64)*2
    keep=~np.isin(np.arange(len(close)),omit);clock=clock[keep];ohlc=ohlc[keep];source=source[keep]
    return native.NativeM5Targets(clock,source,ohlc,np.r_[False,np.diff(clock)!=TICK],
        MappingProxyType({}),MappingProxyType(SOURCE),int(start+len(close)*TICK))


def _price_fact_setup(n=4):
    """Synthetic metadata only; its base M is not a genuine campaign count."""
    issue=(np.arange(n,dtype=np.int64)+1)*TICK
    y=np.broadcast_to(np.resize(np.array([-2.,0.,1.,3.]),n)[:,None],(n,len(fact.PRICE_FACT_HORIZONS))).copy()
    truth={'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64),'issue_close_price':np.full(n,100.,np.float64),
        'net_change_bps':y,'net_price_known':np.ones(y.shape,np.bool_)}
    headers=fact.price_fact_array_headers(truth,chunk_rows=2)
    pop={'rows':n,'lower_ns':int(issue[0]),'fit_cutoff_ns':int(issue[-1]+2*86400_000_000_000),
        'issue_ns_sha256':headers['issue_ns']['sha256'],'source_rows_sha256':headers['source_rows']['sha256']}
    base_task=fact._seal({'schema_version':'gx1_native_m5_direction_full_day_v1_task',
        'model_function':'native_m5_direction_full_day',**pop})
    base_stats=fact._seal({'schema_version':'gx1_native_m5_direction_full_day_v1_FIT_statistics',
        **{k:v for k,v in pop.items()if k!='lower_ns'},'direction_path_task_contract_sha256':base_task['contract_sha256'],
        'global_TRAIN_M':13*n})
    base_model=fact._seal({'schema_version':'gx1_native_m5_direction_full_day_v1','model_function':'native_m5_direction_full_day',
        'raw_scalar_outputs':6386,'old_weights_may_initialize':False,'training_admitted':False,
        'direction_path_task_contract':base_task,'direction_path_fit_statistics':base_stats})
    refs={k:{'path':'/synthetic/'+k+'.json','sha256':'b'*64}for k in
        ('native_source','base_full_day_DATA_result','price_fact_target_arrays','price_fact_target_certificate')}
    task=fact.price_fact_task_contract(base_full_day_model_contract=base_model,source_refs=refs,array_headers=headers)
    stats=fact.price_fact_fit_statistics(price_truth=truth,price_fact_task_contract=task,base_full_day_fit_statistics=base_stats,chunk_rows=2)
    return truth,task,stats,base_stats


def _rebind(truth,task,base_stats,*,chunk_rows=2):
    task=fact._seal({**{k:v for k,v in task.items()if k!='contract_sha256'},
        'array_headers':fact.price_fact_array_headers(truth,chunk_rows=chunk_rows)})
    return task,fact.price_fact_fit_statistics(price_truth=truth,price_fact_task_contract=task,
        base_full_day_fit_statistics=base_stats,chunk_rows=chunk_rows)


def test_known_price_is_retained_while_actual_FSM_is_unconfirmed(monkeypatch):
    starts=np.arange(400,dtype=np.int64)*TICK;close=100.+np.arange(400)*.001
    ohlc=np.column_stack((close,close+10.,close-10.,close))
    tape=native.build_native_m5_targets(starts,ohlc,source_ref=SOURCE,cutoff_ns=int(starts[-1]+2*TICK))
    states=native.build_dynamic_transition_tape(tape,source_closure_contract=native.dynamic_transition_contract()['closure_contract'],max_rows=400)
    assert not states.arrays['direction_known'][30,0]
    def forbidden(*args,**kwargs):raise AssertionError('price facts must not build/use FSM or ATR')
    monkeypatch.setattr(native,'build_dynamic_transition_tape',forbidden);monkeypatch.setattr(native,'wilder_atr',forbidden)
    out=fact.project_price_fact_targets(tape,tape.issue_ns[30:31],fold_upper_ns=tape.cutoff_ns)
    assert out['net_price_known'][0,0]and out['net_change_bps'][0,0]>0
    assert out['source_rows'][0]==tape.source_row[30]


def test_interior_missing_bar_does_not_erase_exact_endpoint():
    tape=_tape(100.+np.arange(400)*.01,omit=(11,12,13,14,15))
    out=fact.project_price_fact_targets(tape,np.array([11*TICK],np.int64),fold_upper_ns=tape.cutoff_ns)
    assert not out['net_price_known'][0,0]and np.isnan(out['net_change_bps'][0,0])
    assert out['net_price_known'][0,11]
    expected=10000.*((100.+22*.01)-(100.+10*.01))/(100.+10*.01)
    assert out['net_change_bps'][0,11]==expected


def test_repeated_up_then_down_and_known_zero_preserve_price_curve():
    close=np.full(400,100.);close[2:4]=110.
    tape=_tape(close);out=fact.project_price_fact_targets(tape,tape.issue_ns[:1],fold_upper_ns=tape.cutoff_ns)
    assert out['net_change_bps'][0,1]==1000. and out['net_change_bps'][0,3]==0.
    assert out['net_price_known'][0,[1,3,48,286,287]].all()
    later=fact.project_price_fact_targets(tape,tape.issue_ns[2:3],fold_upper_ns=tape.cutoff_ns)
    assert later['net_change_bps'][0,1]<0 and later['net_price_known'][0,1]


def test_fold_is_exclusive_and_after_fold_prices_are_not_read():
    tape=_tape(100.+np.arange(400)*.01);fold=int(tape.issue_ns[288]);tape.ohlc[288:]=np.nan
    out=fact.project_price_fact_targets(tape,tape.issue_ns[:1],fold_upper_ns=fold)
    assert out['net_price_known'][0,286]and not out['net_price_known'][0,287]
    assert np.isnan(out['net_change_bps'][0,287])
    with pytest.raises(ValueError):fact.project_price_fact_targets(tape,np.array([fold],np.int64),fold_upper_ns=fold)


def test_projection_owns_readonly_five_arrays_and_original_source_identity():
    tape=_tape(np.full(400,100.));out=fact.project_price_fact_targets(tape,tape.issue_ns[1:4],fold_upper_ns=tape.cutoff_ns)
    assert set(out)==set(fact.PRICE_FACT_ARRAY_DTYPES)and out['net_price_known'].shape==(3,288)
    np.testing.assert_array_equal(out['source_rows'],tape.source_row[1:4])
    assert out['net_price_known'].all()and np.all(out['net_change_bps']==0.)
    for value in out.values():assert not value.flags.writeable and not np.shares_memory(value,tape.ohlc)


@pytest.mark.parametrize('fault',['rows4097','max0','max4097','missing_issue','float_issue'])
def test_projection_chunk_and_exact_issue_limits(fault):
    tape=_tape(np.full(5000,100.));issue=tape.issue_ns[:1];maximum=None
    if fault=='rows4097':issue=tape.issue_ns[:4097]
    elif fault=='max0':maximum=0
    elif fault=='max4097':maximum=4097
    elif fault=='missing_issue':issue=np.array([tape.issue_ns[-1]+TICK],np.int64)
    else:issue=issue.astype(np.float64)
    with pytest.raises(ValueError):fact.project_price_fact_targets(tape,issue,fold_upper_ns=tape.cutoff_ns,max_rows=maximum)


def test_statistics_are_uncentered_frozen_F64_and_two_observations_per_point():
    truth,task,stats,base=_price_fact_setup()
    assert stats['data_ready']and stats['known_counts']==[4]*288
    assert stats['class_counts_down_zero_up']==[[1,1,2]]*288
    assert stats['mean_bps_float64']==[.5]*288
    assert stats['RMS_bps_float64']==[np.sqrt(3.5)]*288
    assert stats['prior_probability_float64']['net_price_nonzero_logit']==[4/6]*288
    assert stats['prior_probability_float64']['net_price_up_logit']==[3/5]*288
    assert stats['new_price_observations']==2*4*288
    assert stats['global_TRAIN_M']==base['global_TRAIN_M']+2*4*288
    frozen=copy.deepcopy(stats);truth['net_change_bps'][0,0]=999.
    assert fact.require_price_fact_statistics(stats,price_fact_task_contract=task,base_full_day_fit_statistics=base)==frozen
    with pytest.raises(ValueError):fact.price_fact_fit_statistics(price_truth=truth,price_fact_task_contract=task,base_full_day_fit_statistics=base)


def test_F32_factory_bias_decode_and_RMS_reference_are_actual_casts():
    truth,task,_,base=_price_fact_setup(n=3);truth['net_change_bps'][:]=np.array([.1,.2,.4])[:,None]
    task,stats=_rebind(truth,task,base)
    mean=np.asarray(stats['mean_bps_float64']);rms=np.asarray(stats['RMS_bps_float64'])
    assert stats['factory_mean_bias_float32']==stats['factory_mean_bps_float32']==mean.astype(np.float32).astype(np.float64).tolist()
    assert stats['RMS_bps_float32']==rms.astype(np.float32).astype(np.float64).tolist()
    assert stats['factory_mean_bps_float32']!=stats['mean_bps_float64']


def test_constant_nonzero_has_positive_RMS_without_centering():
    truth,task,_,base=_price_fact_setup();truth['net_change_bps'][:]=3.;task,stats=_rebind(truth,task,base)
    assert stats['mean_bps_float64']==stats['RMS_bps_float64']==[3.]*288 and stats['data_ready']


@pytest.mark.parametrize('kind',['no_support','known_zero'])
def test_no_support_or_zero_RMS_never_invents_scale_or_readiness(kind):
    truth,task,_,base=_price_fact_setup()
    if kind=='no_support':truth['net_price_known'][:]=False;truth['net_change_bps'][:]=np.nan
    else:truth['net_change_bps'][:]=0.
    task,stats=_rebind(truth,task,base);assert not stats['data_ready']
    if kind=='no_support':
        assert stats['per_lead_status']==['NO_SUPPORT']*288
        assert stats['mean_bps_float64']==stats['RMS_bps_float64']==stats['factory_mean_bps_float32']==[None]*288
        assert stats['new_price_observations']==0 and stats['global_TRAIN_M']==base['global_TRAIN_M']
    else:
        assert stats['per_lead_status']==['ZERO_RMS']*288 and stats['RMS_bps_float64']==[0.]*288
        assert stats['known_counts']==[4]*288 and stats['class_counts_down_zero_up']==[[0,4,0]]*288
    assert stats['prior_probability_float64']['net_price_up_logit']==[.5]*288
    assert stats['prior_fit_status']['net_price_up_logit']==['NO_SUPPORT_uniform_pseudocount_reference']*288


@pytest.mark.parametrize('fault',['unknown_zero','known_nan','postfold_known','bad_shape','bad_issue_price'])
def test_truth_rejects_mask_fabrication_and_postfold_labels(fault):
    truth,task,_,_=_price_fact_setup()
    if fault=='unknown_zero':truth['net_price_known'][0,0]=False;truth['net_change_bps'][0,0]=0.
    elif fault=='known_nan':truth['net_change_bps'][0,0]=np.nan
    elif fault=='postfold_known':truth['issue_ns'][-1]=task['fit_cutoff_ns']-TICK
    elif fault=='bad_shape':truth['net_change_bps']=truth['net_change_bps'][:,:48]
    else:truth['issue_close_price'][0]=0.
    with pytest.raises(ValueError):fact.require_price_fact_truth(truth,fold_upper_ns=task['fit_cutoff_ns'])


@pytest.mark.parametrize('fault',['mean','denominator','base_resealed','task_seal'])
def test_statistics_bind_frozen_task_base_and_exact_reference_values(fault):
    _,task,stats,base=_price_fact_setup();stats=copy.deepcopy(stats);base=copy.deepcopy(base);task=copy.deepcopy(task)
    if fault=='mean':stats['mean_bps_float64'][0]+=.1;stats=fact._seal({k:v for k,v in stats.items()if k!='contract_sha256'})
    elif fault=='denominator':stats['global_TRAIN_M']+=1;stats=fact._seal({k:v for k,v in stats.items()if k!='contract_sha256'})
    elif fault=='base_resealed':base['global_TRAIN_M']+=1;base=fact._seal({k:v for k,v in base.items()if k!='contract_sha256'})
    else:task['rows']+=1
    with pytest.raises(ValueError):fact.require_price_fact_statistics(stats,price_fact_task_contract=task,base_full_day_fit_statistics=base)


def test_chunk4096_plus_tail_disk_backed_statistics_never_copy_whole_truth(tmp_path,monkeypatch):
    truth,task,expected,base=_price_fact_setup(n=4097);mapped={}
    for key,value in truth.items():
        array=np.lib.format.open_memmap(tmp_path/(key+'.npy'),mode='w+',dtype=value.dtype,shape=value.shape);array[:]=value;array.flush();mapped[key]=array
    real=fact.np.ascontiguousarray;sizes=[]
    def bounded(value,*args,**kwargs):
        if isinstance(value,np.ndarray):sizes.append(len(value));assert len(value)<=4096
        return real(value,*args,**kwargs)
    monkeypatch.setattr(fact.np,'ascontiguousarray',bounded)
    measured=fact.price_fact_fit_statistics(price_truth=mapped,price_fact_task_contract=task,base_full_day_fit_statistics=base,chunk_rows=4096)
    assert measured==expected and sizes and max(sizes)==4096 and sizes.count(1)>=5
    with pytest.raises(ValueError):fact.price_fact_fit_statistics(price_truth=mapped,price_fact_task_contract=task,base_full_day_fit_statistics=base,chunk_rows=4097)
