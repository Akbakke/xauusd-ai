"""Synthetic horizon, causality, prefix parity and frozen-statistics mechanics only."""
import copy
import json
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_m5_horizon_path_targets_v1 as owner
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask


def _ns(value): return int(np.datetime64(value,'ns').astype(np.int64))


def _tape(*,start='2021-02-01T00:00',bars=360,missing_starts=(),flat=False):
    grid=np.arange(_ns(start),_ns(start)+bars*owner.TICK_NS,owner.TICK_NS,dtype=np.int64)
    keep=~scheduled_weekly_closure_mask(pd.to_datetime(grid,utc=True))&~np.isin(grid,missing_starts)
    starts=grid[keep];o=100.+.01*np.arange(len(starts),dtype=np.float64)
    prices=np.column_stack((o,o+.5,o-.5,o+.05)) if not flat else np.full((len(starts),4),100.,np.float64)
    return native.build_native_m5_targets(starts,prices,source_ref={'path':'/synthetic/MANIFEST.json','sha256':'a'*64},
        cutoff_ns=int(grid[-1])+2*owner.TICK_NS)


def _gather(tape,issues=None,*,horizons=None,cutoff=None,source_rows=None):
    issues=tape.issue_ns[[30]] if issues is None else issues
    source_rows=np.arange(len(issues),dtype=np.int64)+9000 if source_rows is None else source_rows
    return owner.gather_horizon_path(tape,issues,source_rows=source_rows,
        horizon_minutes=list(range(5,241,5)) if horizons is None else horizons,
        fold_upper_ns=tape.cutoff_ns if cutoff is None else cutoff)


def test_prefix_canonical_scalar_every_prefix_first_tie_signed_mfe_and_intrabar_order():
    prices=np.asarray([[99.,99.5,98.5,99.2],[99.2,99.5,98.,99.4],[100.,102.,99.,101.],
        [101.,102.,98.,100.],[100.,101.,97.,98.],[98.,103.,97.5,102.]],np.float64)
    for side in (1,-1):
        prefix=native.issue_path_excursion_prefix_bounds(prices,100.,direction=side)
        for k in range(1,len(prices)+1):
            scalar=native.issue_path_excursion_bounds(prices[:k],100.,direction=side)
            for key,value in scalar.items():assert prefix[key][k-1]==value,(side,k,key)
        assert prefix['first_peak_index'].tolist()==([0,0,2,2,2,5] if side==1 else [0,1,1,1,4,4])
    assert native.issue_path_excursion_prefix_bounds(prices[:1],100.,direction=1)['mfe_price'][0]<0
    flat=np.full((3,4),100.,np.float64)
    for side in (1,-1):
        p=native.issue_path_excursion_prefix_bounds(flat,100.,direction=side)
        assert not np.signbit(p['pre_mfe_mae_lower_price']).any() and not np.signbit(p['pre_mfe_mae_upper_price']).any()


def test_48_horizons_one_prefix_per_side_exact_provider_axis_and_M5_scale(monkeypatch):
    tape=_tape();calls=[];original=native.issue_path_excursion_prefix_bounds
    def counted(*a,**kw):calls.append((len(a[0]),kw['direction']));return original(*a,**kw)
    monkeypatch.setattr(native,'issue_path_excursion_prefix_bounds',counted)
    result=_gather(tape,source_rows=np.asarray([123456],np.int64))
    assert result['target_atr'].shape==(1,48,7) and result['target_mask'].all()
    assert calls==[(48,1),(48,-1)]
    assert result['source_rows'].tolist()==[123456] and result['native_source_rows'].tolist()==[30]
    assert np.array_equal(result['endpoint_ns'],result['issue_ns'][:,None]+np.arange(5,241,5)[None,:]*60_000_000_000)
    assert np.allclose(result['target_atr']*result['atr_asof'][:,None,None],result['target_price'],rtol=0,atol=1e-14)
    assert np.all(result['atr_asof_available_ns']<=result['issue_ns'])
    assert result['target_contract']['ATR_unit'].startswith('one_M5_')
    assert all(not a.flags.writeable for a in result.values() if isinstance(a,np.ndarray))


def test_old_five_TF_raw_path_parity_and_old_contract_unchanged():
    tape=_tape(bars=700);issue=tape.issue_ns[[40]];new=_gather(tape,issue)
    old=tape.gather_issue_path(issue,fold_upper_ns=tape.cutoff_ns,fit_levels=None)
    for oldj,horizon in enumerate((5,15,60,240)):
        j=horizon//5-1
        assert new['terminal_observed'][0,j]==old['terminal_observed'][0,oldj]
        assert new['path_observed'][0,j]==old['path_observed'][0,oldj]
        assert new['target_price'][0,j,0]==old['terminal_move_price'][0,oldj]
        for side in (0,1):
            for c,key in enumerate(('mfe_price','pre_mfe_mae_lower_price','pre_mfe_mae_upper_price')):
                assert new['target_price'][0,j,1+side*3+c]==old[key][0,oldj,side]
    assert new['atr_asof'][0]==old['atr_asof'][0,0]
    assert native.issue_path_contract()['scale']=='corresponding_TF_WilderATR14_last_closed_available_le_issue_zero_scale_unknown_for_ATR_units'


def test_early_dip_is_not_whole_hour_direction_failure_and_adverse_is_retained():
    tape=_tape();prices=tape.ohlc.copy();at=30;p0=prices[at,3]
    for k in range(1,49):
        close=p0-.2 if k==1 else p0+.03*k
        opened=p0 if k==1 else prices[at+k-1,3]
        prices[at+k]=[opened,max(opened,close)+.1,min(opened,close)-(.3 if k==1 else .05),close]
    tape=native.NativeM5Targets(tape.issue_ns,tape.source_row,prices,tape.source_gap,tape.bars_by_timeframe,tape.source_ref,tape.cutoff_ns)
    r=_gather(tape)
    assert r['target_price'][0,0,0]<0 and r['target_price'][0,11,0]>0
    assert r['target_mask'][0,[0,11],0].all()
    assert r['target_price'][0,11,3]>=.5-1e-12
    assert r['target_price'][0,11,2]<=r['target_price'][0,11,3]


def test_each_horizon_own_cutoff_masks_preserve_late_issue_and_no_Hmax_trim():
    tape=_tape();issues=tape.issue_ns[[30,31]];cutoff=int(issues[0])+2*owner.TICK_NS
    r=_gather(tape,issues,cutoff=cutoff,source_rows=np.asarray([200,207],np.int64))
    assert len(r['issue_ns'])==2 and r['source_rows'].tolist()==[200,207]
    assert r['target_mask'][0,0].all() and not r['target_mask'][0,1:].any()
    assert not r['target_mask'][1].any() and np.isnan(r['target_atr'][1]).all()
    assert np.all(r['target_available_ns'][~r['target_mask']]==-1)
    assert r['path_censor_reason'][0,1]==r['terminal_censor_reason'][0,1]==1
    assert r['endpoint_ns'][1,-1]>cutoff and r['prefix_observed_until_ns'][1,-1]==cutoff-owner.TICK_NS


def test_gap_keeps_exact_terminal_but_marks_path_unknown_and_short_horizon_known():
    tape=_tape(missing_starts=[_ns('2021-02-01T02:40')]);issue=np.asarray([_ns('2021-02-01T02:35')],np.int64)
    r=_gather(tape,issue)
    assert r['target_mask'][0,0].all()
    assert not r['target_mask'][0,1].any() and r['terminal_censor_reason'][0,1]==4
    assert r['target_mask'][0,2,0] and not r['target_mask'][0,2,1:].any()
    assert r['missing_open_bars'][0,2]==1 and r['observed_bars'][0,2]==2
    assert r['first_missing_open_ns'][0,2]==_ns('2021-02-01T02:40')
    assert r['path_censor_reason'][0,2]==2 and np.isnan(r['target_price'][0,2,1:]).all()


@pytest.mark.parametrize('date,closehour',[('2021-01-08',22),('2021-03-19',21),('2021-11-12',22)])
def test_weekly_DST_endpoint_slot_complete_path_can_have_unknown_terminal(date,closehour):
    tape=_tape(start=date+'T08:00',bars=360);issue=np.asarray([_ns(f'{date}T{closehour-1:02d}:55')],np.int64)
    r=_gather(tape,issue)
    assert r['target_mask'][0,0].all()
    assert not r['terminal_observed'][0,1] and r['path_observed'][0,1]
    assert r['target_mask'][0,1,1:].all() and not r['target_mask'][0,1,0]
    assert r['expected_open_bars'][0,1]==r['observed_bars'][0,1]==1 and r['missing_open_bars'][0,1]==0


def test_ATR_unknown_or_exact_zero_changes_only_ATR_masks_not_raw_facts():
    tape=_tape();r=_gather(tape,tape.issue_ns[[0]],horizons=[5,10])
    assert not r['scale_known'][0] and r['raw_mask'].all() and not r['target_mask'].any()
    assert np.isnan(r['target_atr']).all() and np.isfinite(r['target_price']).all()
    assert np.all(r['target_censor_reason']==5)
    r=_gather(_tape(flat=True),horizons=[5,10])
    assert r['scale_degenerate'][0] and r['raw_mask'].all() and not r['target_mask'].any()
    assert not r['target_price'].any()


def _statistics_fixture(horizons=(5,10),n=4):
    issue=_ns('2021-02-01')+np.arange(n,dtype=np.int64)*owner.TICK_NS;h=len(horizons)
    y=np.tile(np.asarray([.2,.7,.1,.9,.5,.15,.8],np.float64),(n,h,1));y[:,:,0]*=np.asarray([1.,-1.,2.,-2.])[:n,None]
    mask=np.ones(y.shape,bool);end=issue[:,None]+np.asarray(horizons)[None,:]*60_000_000_000
    arrays={'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64)+500,'target_atr':y,'target_mask':mask,
        'target_available_ns':np.broadcast_to(end[...,None],y.shape).copy()}
    return arrays,list(horizons)


def _cert_task_stats(arrays,horizons):
    cert=owner.make_target_certificate(arrays,horizon_minutes=horizons,lower_ns=_ns('2021-01-01'),upper_ns=_ns('2022-01-01'),
        source_ref={'path':'/synthetic/SOURCE.json','sha256':'b'*64})
    task=owner.make_task_contract(cert,nominal_batch_rows=96,head_horizon_weights=[[1./(len(horizons)*7)]*7 for _ in horizons])
    stats=owner.fit_statistics(targets=arrays,target_certificate=cert,task_contract=task)
    return cert,task,stats


def test_horizon_statistics_frozen_own_counts_and_exact_zero_gap_are_qualified():
    arrays,horizons=_statistics_fixture();arrays['target_atr'][:,:,3]=arrays['target_atr'][:,:,2]
    cert,task,stats=_cert_task_stats(arrays,horizons)
    assert stats['status']=='QUALIFIED' and owner.require_model_data(task,cert,stats)==(task,cert,stats)
    assert np.asarray(stats['known_counts']).tolist()==[[4]*7]*2
    assert stats['factory_exact_zero_mean_gaps']==[[True,False]]*2
    assert np.asarray(stats['factory_latent_bias_float32'])[:,3].tolist()==[0.,0.]
    assert task['nominal_batch_rows']==96 and np.asarray(task['head_horizon_weights']).shape==(2,7)
    json.dumps(stats,allow_nan=False)


def test_unsupported_long_head_and_zero_RMS_reported_without_short_head_removal():
    arrays,horizons=_statistics_fixture();arrays['target_mask'][:,1]=False;arrays['target_atr'][:,1]=np.nan;arrays['target_available_ns'][:,1]=-1
    arrays['target_atr'][:,0,0]=0.
    cert,task,stats=_cert_task_stats(arrays,horizons)
    assert stats['status']=='BLOCKED_UNSUPPORTED_OR_ZERO_RMS'
    assert stats['known_counts'][0]==[4]*7 and stats['known_counts'][1]==[0]*7
    assert len(stats['blocked_heads'])==8 and stats['fit_mean_atr_float64'][1]==[None]*7
    assert task['horizon_minutes']==[5,10] and cert['rows']==4
    with pytest.raises(ValueError,match='QUALIFIED_FROZEN'):owner.require_model_data(task,cert,stats)


def test_positive_mean_gap_F32_collapse_is_explicitly_blocked_not_repaired():
    arrays,horizons=_statistics_fixture();arrays['target_atr'][:,:,2]=1.;arrays['target_atr'][:,:,3]=1.+1e-10
    cert,task,stats=_cert_task_stats(arrays,horizons)
    assert stats['status']=='BLOCKED_FACTORY_F32_DEGENERACY'
    assert any(x['reason']=='POSITIVE_MEAN_GAP_COLLAPSED_F32' for x in stats['blocked_heads'])
    with pytest.raises(ValueError):owner.require_model_data(task,cert,stats)


@pytest.mark.parametrize('horizons',[[],[10],[5,15],[5,10,10],[5,11],[5.,10.],[True]])
def test_explicit_horizon_grid_rejects_guesses_gaps_duplicates_or_wrong_types(horizons):
    with pytest.raises(ValueError):owner.contract(horizons)


@pytest.mark.parametrize('bad',['source_axis','query_axis','cutoff','known_nan','unknown_available','path_masks','MAE_order','weights','header','seal'])
def test_target_axis_unknown_domain_and_frozen_metadata_guards(bad):
    if bad in ('source_axis','query_axis','cutoff'):
        tape=_tape();kw={}
        if bad=='source_axis':kw['source_rows']=np.asarray([-1],np.int64)
        elif bad=='query_axis':kw['issues']=tape.issue_ns[[30]]+1
        else:kw['cutoff']=owner.TEST_START_NS+owner.TICK_NS
        with pytest.raises(ValueError):_gather(tape,**kw)
        return
    arrays,horizons=_statistics_fixture()
    if bad=='known_nan':arrays['target_atr'][0,0,0]=np.nan
    elif bad=='unknown_available':arrays['target_mask'][0,0,0]=False;arrays['target_atr'][0,0,0]=np.nan
    elif bad=='path_masks':arrays['target_mask'][0,0,1]=False;arrays['target_atr'][0,0,1]=np.nan;arrays['target_available_ns'][0,0,1]=-1
    elif bad=='MAE_order':arrays['target_atr'][0,0,3]=.01
    if bad not in ('weights','header','seal'):
        with pytest.raises(ValueError):_cert_task_stats(arrays,horizons)
        return
    cert,task,stats=_cert_task_stats(arrays,horizons)
    if bad=='weights':
        with pytest.raises(ValueError):owner.make_task_contract(cert,nominal_batch_rows=96,head_horizon_weights=[[0.]*7]*2)
    elif bad=='header':
        cert['array_headers']['target_atr']['shape']=[4,1,7];cert=owner._seal({k:v for k,v in cert.items() if k!='contract_sha256'})
        with pytest.raises(ValueError):owner.make_task_contract(cert,nominal_batch_rows=96,head_horizon_weights=[[1.]*7]*2)
    else:
        stats['rows']+=1
        with pytest.raises(ValueError):owner.require_model_data(task,cert,stats)


def test_inputs_immutable_and_pure_owner_never_opens_or_decodes_payload(monkeypatch):
    tape=_tape();issues=tape.issue_ns[[30,31]];source=np.asarray([999,1009],np.int64);before=tape.ohlc.copy()
    def forbidden(*a,**kw):raise AssertionError('pure target owner attempted payload IO')
    monkeypatch.setattr('builtins.open',forbidden);monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(np,'savez',forbidden)
    a=_gather(tape,issues,source_rows=source);b=_gather(tape,issues,source_rows=source)
    assert np.array_equal(tape.ohlc,before) and np.array_equal(source,[999,1009])
    for k in a:
        if isinstance(a[k],np.ndarray):assert np.array_equal(a[k],b[k],equal_nan=True)
    assert owner.contract([5,10])==owner.contract([5,10]) and a['source_ref']==dict(tape.source_ref)
