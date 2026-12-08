"""Independent synthetic semantics; no genuine payload, model, launch or IO proof."""
from types import MappingProxyType
import numpy as np
import pandas as pd
import pytest
from gx1.contracts import market_state_native_m5_targets_v1 as owner

T = owner.TICK_NS
BASE = int(pd.Timestamp('2021-11-08T00:00:00Z').value)
REF = {'path': '/synthetic/native-M5.npz', 'sha256': 'a'*64}


def _tape(close, *, clock=None, highs=None, lows=None, cutoff=None):
    """Supplied synthetic TF ATR clocks isolate this projection's pure math."""
    c = np.asarray(close, np.float64); n = len(c)
    clock = BASE + (np.arange(n, dtype=np.int64)+1)*T if clock is None else np.asarray(clock, np.int64)
    h = c if highs is None else np.asarray(highs, np.float64)
    l = c if lows is None else np.asarray(lows, np.float64)
    prices = np.column_stack((c,h,l,c)); prev=np.r_[np.nan,c[:-1]]
    signs=np.r_[np.int8(0),np.sign(np.diff(c)).astype(np.int8)]
    bars=owner.NativeTFBarDirections(clock-T,clock.copy(),clock.copy(),prices.copy(),prev.copy(),prev.copy(),
        signs.copy(),signs.copy(),np.arange(n)>0,np.ones(n,np.int64),np.r_[False,np.diff(clock)!=T])
    return owner.NativeM5Targets(owner._owned(clock),owner._owned(np.arange(n,dtype=np.int64)),owner._owned(prices),
        owner._owned(np.r_[False,np.diff(clock)!=T]),MappingProxyType({tf:bars for tf in owner.TIMEFRAMES}),
        MappingProxyType(REF),int(clock[-1]+301*T if cutoff is None else cutoff))


def _build(monkeypatch, close, *, atr=2., **kwargs):
    def scale(high,low,price,period):
        values=np.full(len(price),atr,np.float64) if np.isscalar(atr) else np.asarray(atr,np.float64)[:len(price)]
        return pd.Series(values,index=price.index)
    monkeypatch.setattr(owner,'wilder_atr',scale)
    tape=_tape(close,**kwargs)
    states=owner.build_dynamic_transition_tape(tape,
        source_closure_contract=owner.fully_future_state_contract()['source_closure_contract'],max_rows=len(close))
    return tape,states


def _query(tape,states,ids,cutoff=None):
    return owner.gather_dynamic_transition(tape,states,tape.issue_ns[np.asarray(ids)],
        fold_upper_ns=tape.cutoff_ns if cutoff is None else cutoff)


def test_prefix_invariance_and_no_original_mutation(monkeypatch):
    close=[100,102,103,101,99,101,104,102]
    original=_tape(close); saved={k:getattr(original,k).copy() for k in ('issue_ns','source_row','ohlc','source_gap')}
    tape,full=_build(monkeypatch,close)
    owner.build_dynamic_transition_tape(original,source_closure_contract=owner.dynamic_transition_contract()['closure_contract'],max_rows=len(close))
    _,prefix=_build(monkeypatch,close[:5])
    for key,value in prefix.arrays.items():
        if key in ('segment_risk_end_ns','segment_censor_reason'):continue  # future risk metadata, never current inputs
        assert np.array_equal(value,full.arrays[key][:5],equal_nan=True) if value.dtype.kind=='f' else np.array_equal(value,full.arrays[key][:5])
    for key,value in saved.items():assert np.array_equal(getattr(original,key),value)
    assert all(not v.flags.writeable for v in full.arrays.values())
    with pytest.raises(ValueError):full.arrays['direction'].setflags(write=True)
    assert full.metadata['IO_performed'] is False
    with pytest.raises(TypeError):full.metadata['source_identity']['source_ref']['sha256']='b'*64


def test_bootstrap_not_turn_quiet_preserves_direction_and_multiple_real_turns(monkeypatch):
    tape,state=_build(monkeypatch,[100,102,102,100,102,102,102,102])
    a=state.arrays
    assert (a['direction'][:,0]==[0,1,1,-1,1,1,1,1]).all()
    assert not a['real_reversal'][1].any()
    assert a['real_reversal'][3:5].all()
    assert not a['activity'][2,0] and a['activity_known'][2,0] and a['direction_known'][2,0]
    result=_query(tape,state,[1])
    assert result['first_turn'][0,1] and result['first_turn_known'][0,1]
    assert result['reversal_count'][0,1]==2 and result['reversal_count_known'][0,1]
    assert result['state_direction'][0,1]==result['current_direction'][0,1]==1
    assert result['first_turn_ns'][0,1]==tape.issue_ns[3]
    assert result['first_turn_id'][0,1]==a['reversal_id'][3,1]
    assert result['first_turn_risk_end_ns'][0,1]==result['endpoint_ns'][0,1]


def test_same_exact_endpoint_has_same_truth_different_issues(monkeypatch):
    tape,state=_build(monkeypatch,[100,102,103,101,99,100,103,101,100,102])
    r=_query(tape,state,[1,3])
    assert r['endpoint_ns'][0,1]==r['endpoint_ns'][1,0]
    for key in ('state_activity','state_activity_known','state_direction','state_direction_known'):
        # These two TF-scale columns intentionally have different local ranges;
        # direction agrees for the supplied equal independent ATR clocks.
        if key.startswith('state_direction'):assert r[key][0,1]==r[key][1,0]
    one=_query(tape,state,[1]);again=_query(tape,state,[1,2])
    for key in ('state_direction','state_activity','first_turn_id','first_turn_ns'):
        assert np.array_equal(one[key][0],again[key][0])


def test_extreme_ATR_is_frozen_and_exact_ties_keep_first(monkeypatch):
    tape,state=_build(monkeypatch,[100,102,102,100.5,100],atr=[2,4,20,20,20])
    assert state.arrays['direction'][:,0].tolist()==[0,1,1,1,-1]
    assert state.arrays['anchor_atr_available_ns'][2,0]==tape.issue_ns[1]
    assert state.arrays['real_reversal'][4].all()
    r=_query(tape,state,[2])
    assert np.all(r['current_available_ns']<=r['issue_ns'][:,None])
    assert np.all(r['current_atr_available_ns']<=r['issue_ns'][:,None])
    assert np.all(r['current_anchor_atr_available_ns']<=r['issue_ns'][:,None])


def test_positive_first_turn_survives_later_gap_negative_is_unknown(monkeypatch):
    clock=BASE+np.asarray([1,2,3,4,7,8,9,10],np.int64)*T
    tape,state=_build(monkeypatch,[100,102,100,102,100,102,100,102],clock=clock)
    r=_query(tape,state,[1,3])
    assert r['first_turn'][0,1] and r['first_turn_known'][0,1]
    assert not r['reversal_count_known'][0,1]
    assert not r['first_turn_known'][1,1]
    assert r['first_turn_censor_reason'][1,1]==2
    assert state.arrays['segment_id'][3,0]!=state.arrays['segment_id'][4,0]
    assert not state.arrays['direction_known'][4].any()


def test_declared_weekly_closure_links_and_preserves_reopen_move(monkeypatch):
    clock=np.asarray([pd.Timestamp(x).value for x in ['2021-11-12T21:55Z','2021-11-12T22:00Z','2021-11-14T22:05Z']],np.int64)
    tape,state=_build(monkeypatch,[100,102,105],clock=clock)
    assert state.arrays['continuity'][2]
    assert state.arrays['segment_id'][2,0]==state.arrays['segment_id'][1,0]
    assert state.arrays['local_range'][2,0]==3
    assert state.arrays['activity'][2,0]


@pytest.mark.parametrize('atr',[0.,float('nan')])
def test_complete_zero_is_quiet_without_ATR_and_nonzero_is_unknown(monkeypatch,atr):
    _,zero=_build(monkeypatch,np.full(300,100.),atr=atr)
    assert zero.arrays['activity_known'][-1].all() and not zero.arrays['activity'][-1].any()
    assert not zero.arrays['direction_known'].any()
    _,vary=_build(monkeypatch,[100,101,100],atr=atr)
    assert not vary.arrays['activity_known'][1].any()
    assert not vary.arrays['direction_known'].any()


def test_ATR_reset_does_not_guess_confirmation(monkeypatch):
    tape,state=_build(monkeypatch,[100,102,104,102,100,102],atr=[2,2,np.nan,2,2,2])
    assert not state.arrays['direction_known'][2].any()
    assert not state.arrays['real_reversal'][2].any()
    r=_query(tape,state,[1])
    assert not r['first_turn_known'][0,1] and r['first_turn_censor_reason'][0,1]==3


def test_strict_maturity_exact_endpoint_all_TF_and_whole_issue_axis(monkeypatch):
    tape,state=_build(monkeypatch,np.r_[100,102,np.full(300,102.)])
    r=_query(tape,state,[1,2],cutoff=int(tape.issue_ns[1]+3*T))
    assert r['source_rows'].tolist()==[1,2] and len(r['issue_ns'])==2
    assert not r['state_direction_known'][:,1:].any() and not r['first_turn_known'][:,1:].any()
    assert not r['endpoint_observed'][:,1:].any()
    assert r['state_direction_known'][:,0].all()
    assert (r['first_turn_censor_reason'][:,1:]==1).all()
    allr=_query(tape,state,[1])
    assert allr['state_direction_known'].all() and allr['state_activity_known'].all()
    assert allr['endpoint_ns'].shape==(1,5) and allr['first_turn_id'].dtype==np.dtype('S64')
    assert all(not v.flags.writeable for v in allr.values() if isinstance(v,np.ndarray))


def test_missing_endpoint_keeps_first_turn_support_separate(monkeypatch):
    clock=BASE+np.asarray([1,2,3,6,7,8,9],np.int64)*T
    tape,state=_build(monkeypatch,[100,102,100,102,100,102,100],clock=clock)
    r=_query(tape,state,[1])
    assert r['first_turn'][0,1] and r['first_turn_known'][0,1]
    assert not r['reversal_count_known'][0,1]
    assert not r['endpoint_observed'][0,1]
    assert r['first_turn_ns'][0,1]==tape.issue_ns[2]
    with pytest.raises(ValueError,match='DYNAMIC_CLOSURE'):
        owner.build_dynamic_transition_tape(tape,source_closure_contract='guessed_daily_closure',max_rows=len(clock))
    with pytest.raises(ValueError,match='DYNAMIC_SOURCE_ROWS'):
        owner.build_dynamic_transition_tape(tape,source_closure_contract=owner.dynamic_transition_contract()['closure_contract'],max_rows=1)


def test_dynamic_contract_is_JSON_canonical_before_sealing():
    import json
    contract=owner.dynamic_transition_contract()
    assert json.loads(json.dumps(contract,sort_keys=True,allow_nan=False))==contract
    assert set(contract['censor_codes'])=={str(v)for v in range(7)}
    assert contract['censor_codes']['2']=='source_gap'
    assert contract['censor_codes']['3']=='ATR_reset'
