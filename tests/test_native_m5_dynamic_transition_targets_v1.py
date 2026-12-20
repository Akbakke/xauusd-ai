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
    clock=np.asarray([pd.Timestamp(x).value for x in ['2021-11-12T21:55Z','2021-11-12T22:00Z','2021-11-14T23:05Z']],np.int64)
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


# The full-day direction candidate reuses the genuine fullstate owner above.
def _path(tape, states, ids, *, cutoff=None, max_rows=None):
    return owner.project_direction_path_targets(tape, states, tape.issue_ns[np.asarray(ids, np.int64)],
        fold_upper_ns=tape.cutoff_ns if cutoff is None else int(cutoff), max_rows=max_rows)


def test_direction_path_up10_down10_is_two_legs_even_at_zero_final_net(monkeypatch):
    close = [98, 100, 102, 104, 102, 100]+[100]*300
    tape, states = _build(monkeypatch, close)
    saved = {k: v.tobytes() for k, v in states.arrays.items()}
    monkeypatch.setattr(owner, 'build_dynamic_transition_tape',
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('FSM_REBUILD_FORBIDDEN')))
    truth = _path(tape, states, [1])
    assert truth['increment_known'][0, :4].all()
    assert truth['increment_sign'][0, :4].tolist() == [1, 1, -1, -1]
    assert truth['increment_move_price'][0, :4].tolist() == [2., 2., -2., -2.]
    assert truth['increment_move_price'][0, :4].sum() == 0
    assert truth['state_up'][0, 0, :4].tolist() == [True, True, False, False]
    assert truth['first_event_observed'][0].all()
    assert (truth['first_event_time_ns'][0] == tape.issue_ns[4]).all()
    assert (truth['first_event_id'][0] == states.arrays['reversal_id'][4]).all()
    hazard = owner.direction_path_hazard_truth(truth)
    assert hazard['hazard_risk'][0, 0, :4].tolist() == [True, True, True, False]
    assert hazard['hazard_event'][0, 0, :4].tolist() == [False, False, True, False]
    assert hazard['hazard_event'].sum() == 5
    assert {k: v.tobytes() for k, v in states.arrays.items()} == saved
    assert len(truth) == 22 and truth['state_up'].shape == (1, len(owner.TIMEFRAMES), len(owner.DIRECTION_PATH_STATE_HORIZONS))
    assert truth['endpoint_source_rows'].shape == (1, len(owner.DIRECTION_PATH_STATE_HORIZONS))
    assert truth['first_event_id'].shape == (1, 5)
    assert all(not a.flags.writeable for a in truth.values())
    assert all(not a.flags.writeable for a in hazard.values())


def test_direction_path_native_queries_match_unchanged_five_query_owner(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 104, 102, 100, 102]+[102]*305)
    new = _path(tape, states, [1, 2])
    old = _query(tape, states, [1, 2])
    indices = owner.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES
    for j in range(5):
        for key in ('state_activity', 'state_activity_known', 'state_direction_known'):
            assert np.array_equal(new[key][:, j, indices[j]], old[key][:, j])
        up = new['state_up'][:, j, indices[j]]
        assert np.array_equal(up, old['state_direction_known'][:, j] & (old['state_direction'][:, j] == 1))
        assert np.array_equal(new['endpoint_source_rows'][:, indices[j]],
            np.where(old['endpoint_observed'][:, j], old['source_rows']+np.asarray(owner.DYNAMIC_TRANSITION_HORIZONS)[j]//5, -1))
    hazard = owner.direction_path_hazard_truth(new)
    for j, k in enumerate(owner.DIRECTION_PATH_NATIVE_HAZARD_QUERY_INDICES):
        cdf = hazard['hazard_event'][:, j, :k+1].any(axis=1)
        assert np.array_equal(cdf, old['first_turn'][:, j])
    assert owner.DYNAMIC_TRANSITION_HORIZONS == (5, 15, 60, 240, 1440)


def test_direction_path_increments_need_no_ATR_and_zero_is_known_NEUTRAL(monkeypatch):
    tape, states = _build(monkeypatch, np.full(310, 100.), atr=np.nan)
    truth = _path(tape, states, [1])
    assert truth['increment_known'].all() and not truth['increment_sign'].any()
    assert (truth['increment_move_price'] == 0).all()
    assert truth['current_increment_known'].all() and not truth['current_increment_sign'].any()
    assert not truth['issue_direction_known'].any()
    assert not truth['first_event_observed'].any()
    assert (truth['risk_known_through_ns'] == -1).all()
    assert not owner.direction_path_hazard_truth(truth)['hazard_risk'].any()
    # Exact zero range remains genuine quiet where the original rolling owner
    # has enough observed bars, independently of raw increment NEUTRAL.
    assert truth['state_activity_known'][0, 0].all()
    assert not truth['state_activity'][0, 0].any()
    assert not truth['state_direction_known'].any()


def test_direction_path_first_bootstrap_confirmation_is_not_a_turn(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 100, 102]+[102]*300)
    truth = _path(tape, states, [0])
    assert not truth['current_direction_known'].any()
    assert truth['state_direction_known'][0, :, 0].all()
    assert truth['state_up'][0, :, 0].all()
    assert not truth['first_event_observed'].any()
    assert (truth['first_event_time_ns'] == -1).all()
    assert (truth['first_event_source_rows'] == -1).all()
    assert (truth['first_event_id'] == b'').all()
    assert not owner.direction_path_hazard_truth(truth)['hazard_risk'].any()


def test_direction_path_positive_before_later_gap_is_kept_and_gap_increments_unknown(monkeypatch):
    clock = BASE+np.asarray([1, 2, 3, 6, 7, 8], np.int64)*T
    tape, states = _build(monkeypatch, [100, 102, 100, 100, 102, 102], clock=clock)
    truth = _path(tape, states, [1, 2])
    assert truth['first_event_observed'][0].all()
    assert (truth['first_event_time_ns'][0] == clock[2]).all()
    assert not truth['first_event_observed'][1].any()
    assert (truth['risk_known_through_ns'][1] == clock[2]).all()
    hazard = owner.direction_path_hazard_truth(truth)
    assert hazard['hazard_event'][0, :, 0].all()
    assert hazard['hazard_risk'][0, :, 0].all() and not hazard['hazard_risk'][0, :, 1:].any()
    assert not hazard['hazard_risk'][1].any()
    assert truth['endpoint_source_rows'][0, :5].tolist() == [2, -1, -1, 3, 4]
    assert truth['increment_known'][0, :5].tolist() == [True, False, False, False, True]
    assert truth['increment_sign'][0, 4] == 1
    assert np.isnan(truth['increment_move_price'][0, 1:4]).all()
    assert not truth['increment_sign'][0, 1:4].any()


def test_direction_path_ATR_reset_censors_risk_without_invented_event(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 104, 102, 100, 102], atr=[2, 2, np.nan, 2, 2, 2])
    truth = _path(tape, states, [1])
    assert truth['issue_direction_known'].all()
    assert (truth['risk_known_through_ns'] == tape.issue_ns[1]).all()
    assert not truth['first_event_observed'].any()
    assert not owner.direction_path_hazard_truth(truth)['hazard_risk'].any()
    assert truth['increment_known'][0, 0] and truth['increment_sign'][0, 0] == 1
    assert not truth['state_direction_known'][0, :, 0].any()


def test_direction_path_foldstrict_keeps_earlier_positive_without_maturing_1440(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 100, 100, 102, 102])
    cutoff = int(tape.issue_ns[4])
    truth = _path(tape, states, [1], cutoff=cutoff)
    assert truth['first_event_observed'].all()
    assert (truth['first_event_time_ns'] == tape.issue_ns[2]).all()
    assert truth['endpoint_source_rows'][0, :4].tolist() == [2, 3, -1, -1]
    assert not truth['state_activity_known'][:, :, 2:].any()
    assert not truth['increment_known'][:, 2:].any()
    assert np.isnan(truth['increment_move_price'][:, 2:]).all()
    hazard = owner.direction_path_hazard_truth(truth)
    assert hazard['hazard_event'][:, :, 0].all() and not hazard['hazard_risk'][:, :, 1:].any()


def test_direction_path_event_exactly_at_foldcutoff_is_not_observed(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 102, 100, 102])
    truth = _path(tape, states, [1], cutoff=int(tape.issue_ns[3]))
    assert not truth['first_event_observed'].any()
    hazard = owner.direction_path_hazard_truth(truth)
    assert hazard['hazard_risk'][:, :, 0].all() and not hazard['hazard_risk'][:, :, 1:].any()
    assert not hazard['hazard_event'].any()
    assert not truth['increment_known'][:, 1:].any()


def test_direction_path_tail_negative_risk_stops_at_last_known_close(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 103, 104, 104])
    truth = _path(tape, states, [1])
    assert (truth['risk_known_through_ns'] == tape.issue_ns[-1]).all()
    hazard = owner.direction_path_hazard_truth(truth)
    assert hazard['hazard_risk'][0, 0, :5].tolist() == [True, True, True, False, False]
    assert not hazard['hazard_event'].any()
    assert truth['increment_known'][0, :5].tolist() == [True, True, True, False, False]
    assert truth['increment_sign'][0, :3].tolist() == [1, 1, 0]


def test_direction_path_declared_closure_has_no_false_gap_and_no_filled_raw_closes(monkeypatch):
    clock = np.asarray([pd.Timestamp(x).value for x in
        ['2021-11-12T21:50Z', '2021-11-12T21:55Z', '2021-11-12T22:00Z', '2021-11-14T23:05Z']], np.int64)
    tape, states = _build(monkeypatch, [100, 102, 103, 101], clock=clock)
    truth = _path(tape, states, [1])
    assert truth['issue_direction_known'].all()
    assert not truth['first_event_observed'].any()  # reopening is later than 1440
    assert (truth['risk_known_through_ns'] == clock[1]+288*T).all()
    hazard = owner.direction_path_hazard_truth(truth)
    assert hazard['hazard_risk'].all() and not hazard['hazard_event'].any()
    assert truth['increment_known'][0, 0] and not truth['increment_known'][0, 1:].any()
    assert (truth['endpoint_source_rows'][0, 1:] == -1).all()


def test_direction_path_original_source_row_identity_is_not_prefix_position(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 104, 102, 100]+[100]*300)
    rows = owner._owned(np.arange(len(tape.issue_ns), dtype=np.int64)*3+1000)
    native = owner.NativeM5Targets(tape.issue_ns, rows, tape.ohlc, tape.source_gap, tape.bars_by_timeframe, tape.source_ref, tape.cutoff_ns)
    # This synthetic build establishes an authentic matched fullstate for its
    # deliberately sparse source identity; projection itself never builds.
    states = owner.build_dynamic_transition_tape(native,
        source_closure_contract=owner.dynamic_transition_contract()['closure_contract'], max_rows=len(rows))
    truth = _path(native, states, [1])
    assert truth['source_rows'][0] == rows[1]
    assert truth['endpoint_source_rows'][0, 0] == rows[2]
    assert truth['first_event_source_rows'][0, 0] == rows[3]


def test_direction_path_lazy_hazard_chunk_selection_and_memory_bound(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 100, 102, 102])
    small = _path(tape, states, [1, 2])
    full = owner.direction_path_hazard_truth(small)
    selected = owner.direction_path_hazard_truth(small, np.asarray([1], np.int64))
    for key in full:
        assert np.array_equal(selected[key], full[key][1:2])
    empty = owner.direction_path_hazard_truth(small, slice(0, 0))
    assert empty['hazard_risk'].shape == (0, 5, 288)
    huge = {k: np.broadcast_to(v[0], (4097,)+v.shape[1:]) for k, v in small.items()}
    with pytest.raises(ValueError, match='HAZARD_CHUNK_REQUIRED'):
        owner.direction_path_hazard_truth(huge)
    with pytest.raises(ValueError, match='HAZARD_CHUNK_BOUND'):
        owner.direction_path_hazard_truth(huge, slice(None))
    selected = owner.direction_path_hazard_truth(huge, np.asarray([0, 4096], np.int64))
    assert selected['hazard_risk'].shape == (2, 5, 288)
    with pytest.raises(ValueError, match='HAZARD_CHUNK_BOUND'):
        owner.direction_path_hazard_truth(small, np.asarray([0, 0], np.int64))


def test_direction_path_rejects_unmatched_tape_issue_and_row_bound(monkeypatch):
    tape, states = _build(monkeypatch, [100, 102, 100, 102])
    different = _tape([100, 102, 100, 104])
    with pytest.raises(ValueError, match='AUTHENTIC_FULLSTATE'):
        _path(different, states, [1])
    with pytest.raises(ValueError, match='ROW_BOUND'):
        _path(tape, states, [1, 2], max_rows=1)
    with pytest.raises(ValueError, match='EXACT_ISSUES'):
        owner.project_direction_path_targets(tape, states, np.asarray([tape.issue_ns[-1]+T]),
            fold_upper_ns=tape.cutoff_ns)
    with pytest.raises(ValueError, match='ISSUE_AXIS'):
        _path(tape, states, [2, 1])


def test_direction_path_contract_is_JSON_canonical_and_compact():
    import json
    spec = owner.direction_path_target_contract()
    assert json.loads(json.dumps(spec, sort_keys=True, allow_nan=False)) == spec
    assert spec['design_sha256'] == 'ffa48b57a5c6bfad7d836249c58d9f8f3e9fa1086d0ba5bd6adb7e313932d703'
    assert spec['state_horizon_minutes'] == list(range(5, 1441, 5))
    assert spec['hazard_horizon_minutes'] == list(range(5, 1441, 5))
    assert len(spec['compact_array_dtypes']) == 22
    assert [k for k, v in spec['compact_array_dtypes'].items() if v == '|S64'] == ['first_event_id']
    assert spec['training_or_trade_authority'] is False


def test_direction_full_day_h245_h1435_h1440_preserve_repeated_raw_and_FSM_legs(monkeypatch):
    # These late movements cancel in pairs; no terminal-net shortcut is valid.
    moves=np.zeros(288,np.float64);moves[48:52]=[2.,2.,-2.,-2.];moves[286:]=[3.,-3.]
    close=np.r_[98.,100.,100.+np.cumsum(moves)]
    tape,states=_build(monkeypatch,close)
    truth=_path(tape,states,[1])
    assert truth['increment_sign'].shape==(1,288) and truth['state_up'].shape==(1,5,288)
    assert truth['increment_known'].all()
    assert truth['increment_sign'][0,48:52].tolist()==[1,1,-1,-1]
    assert truth['increment_move_price'][0,48:52].sum()==0.
    assert truth['state_up'][0,0,48:52].tolist()==[True,True,False,False]
    for lead,q,move in ((245,48,2.),(1435,286,3.),(1440,287,-3.)):
        assert owner.DIRECTION_PATH_STATE_HORIZONS[q]==owner.DIRECTION_PATH_INCREMENT_HORIZONS[q]==lead
        assert truth['endpoint_source_rows'][0,q]==tape.source_row[1+lead//5]
        assert truth['increment_move_price'][0,q]==move
    assert truth['state_up'][0,0,286:].tolist()==[True,False]
    assert owner.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES==(0,2,11,47,287)
    assert owner.direction_path_target_contract()['schema_version']=='gx1_native_m5_direction_full_day_targets_v1'


def test_direction_full_day_late_gap_and_strict_fold_never_fill_h1435_or_h1440(monkeypatch):
    close=np.r_[98.,100.,np.full(288,100.)]
    tape,states=_build(monkeypatch,close)
    at_1440=int(tape.issue_ns[289])
    immature=_path(tape,states,[1],cutoff=at_1440)
    assert immature['increment_known'][0,286] and not immature['increment_known'][0,287]
    assert immature['endpoint_source_rows'][0,286]>=0 and immature['endpoint_source_rows'][0,287]==-1
    assert not immature['state_activity_known'][0,:,287].any()
    # The h1435 close is absent; h1440 is observed, but its previous close is not.
    clock=np.delete(tape.issue_ns,288);gap_close=np.delete(close,288)
    gap_tape,gap_states=_build(monkeypatch,gap_close,clock=clock)
    gap=_path(gap_tape,gap_states,[1])
    assert gap['increment_known'][0,285] and not gap['increment_known'][0,286:].any()
    assert np.isnan(gap['increment_move_price'][0,286:]).all()
    assert gap['endpoint_source_rows'][0,286]==-1 and gap['endpoint_source_rows'][0,287]>=0
    assert not gap['state_direction_known'][0,:,287].any()
    assert (gap['risk_known_through_ns'][0]==tape.issue_ns[287]).all()
    hazard=owner.direction_path_hazard_truth(gap)
    assert not hazard['hazard_risk'][0,:,286:].any()


def test_direction_full_day_rejects_historical_four_hour_shapes_and_unbounded_projection(monkeypatch):
    tape,states=_build(monkeypatch,[100.,102.]+[102.]*300)
    truth=_path(tape,states,[1])
    historical=dict(truth)
    for key in ('state_activity','state_activity_known','state_up','state_direction_known'):
        historical[key]=truth[key][:,:,:49]
    historical['endpoint_source_rows']=truth['endpoint_source_rows'][:,:49]
    for key in ('increment_sign','increment_known','increment_move_price'):
        historical[key]=truth[key][:,:48]
    with pytest.raises(ValueError,match='DIRECTION_PATH_ARRAY_HEADER'):
        owner.direction_path_hazard_truth(historical)
    # Owner rejects full-population allocation even if a caller omits max_rows.
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
    starts = BASE + np.arange(21 * 288, dtype=np.int64) * T
    clock = starts[~scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True))][:4098] + T
    assert len(clock) == 4098
    long_tape,long_states=_build(monkeypatch,[100.,102.]+[102.]*4096,clock=clock)
    with pytest.raises(ValueError,match='DIRECTION_PATH_PROJECTION_CHUNK_BOUND'):
        _path(long_tape,long_states,np.arange(4097,dtype=np.int64))
