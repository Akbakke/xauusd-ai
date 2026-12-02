"""Synthetic native-M5 path semantics only; no genuine IO, model, fit or launch."""
from dataclasses import replace
import hashlib
import numpy as np
import pandas as pd
import pytest
from gx1.contracts import market_state_native_m5_targets_v1 as target
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask

TICK = target.TICK_NS
SOURCE = {'path': '/synthetic/NATIVE_M5_MANIFEST.json', 'sha256': 'a' * 64}
ISSUE = int(np.datetime64('2024-02-20T12:00', 'ns').astype(np.int64))
CUTOFF = int(np.datetime64('2024-03-01', 'ns').astype(np.int64))


def tape(*, changes=None, missing=(), flat=False):
    starts = np.arange(int(np.datetime64('2024-01-01', 'ns').astype(np.int64)),
                       CUTOFF - TICK, TICK, dtype=np.int64)
    starts = starts[~scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True))]
    if missing:
        starts = starts[~np.isin(starts, np.asarray(missing, np.int64))]
    prices = np.tile(np.array([100., 100. if flat else 101., 100. if flat else 99., 100.]),
                     (len(starts), 1))
    for when, price in ({} if changes is None else changes).items():
        at = np.searchsorted(starts, when)
        assert at < len(starts) and starts[at] == when
        prices[at] = price
    return target.build_native_m5_targets(starts, prices, source_ref=SOURCE, cutoff_ns=CUTOFF)


def levels(*, cutoff=ISSUE, values=None, domain='strictly_positive_mfe_atr'):
    v = np.broadcast_to(np.array([.5, 1., 1.5, 2.], np.float64), (5, 2, 4)).copy() if values is None else values
    spec = target.issue_path_contract()
    return {'schema_version': 'gx1_native_m5_issue_path_fit_levels_v1',
            'target_contract_sha256': spec['contract_sha256'], 'native_source_ref': SOURCE,
            'fit_cutoff_ns': cutoff, 'fit_issue_ns_sha256': 'b' * 64,
            'level_names': ['q25', 'q50', 'q75', 'q90'], 'quantiles': [.25, .5, .75, .9],
            'domain': domain, 'levels_atr': v,
            'levels_sha256': hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest(),
            'source_ref': {'path': '/synthetic/FIT_LEVELS.json', 'sha256': 'c' * 64}}


def gather(source, *, issue=ISSUE, cutoff=CUTOFF, fit_levels=None):
    return source.gather_issue_path(np.array([issue], np.int64),
                                   fold_upper_ns=cutoff, fit_levels=fit_levels)


def test_contract_binds_natural_horizons_and_preserves_state_semantics():
    spec = target.issue_path_contract()
    assert spec['timeframes'] == ['M5', 'M15', 'H1', 'H4', 'D1']
    assert spec['horizon_minutes'] == [5, 15, 60, 240, 1440]
    assert spec['state_contract_sha256_preserved'] == target.fully_future_state_contract()['contract_sha256']
    assert spec['state_labels_modified'] is spec['holding_time_limit'] is spec['stop_loss_rule'] is False
    source = tape()
    query = np.array([ISSUE], np.int64)
    before = source.gather_fully_future_state(query, fold_upper_ns=CUTOFF,
               source_closure_contract=spec['closure_contract'])
    out = gather(source)
    after = source.gather_fully_future_state(query, fold_upper_ns=CUTOFF,
               source_closure_contract=spec['closure_contract'])
    for key, value in before.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, after[key], equal_nan=True)
        else:
            assert value == after[key]
    assert out['events'] is None and out['event_labels_generated'] is False
    assert not out['cost_observed'].any()
    assert 'net_return_bps' not in out


def test_raw_one_bar_targets_use_issue_close_and_conservative_peak_bounds():
    out = gather(tape(changes={ISSUE: [100., 105., 98., 102.]}))
    assert out['reference_price'][0] == 100. and out['reference_available_ns'][0] == ISSUE
    assert out['terminal_observed'][0, 0] and out['path_observed'][0, 0]
    assert out['terminal_move_price'][0, 0] == 2.
    assert out['terminal_move_bps'][0, 0] == 200.
    assert out['mfe_price'][0, 0].tolist() == [5., 2.]
    assert out['pre_mfe_mae_lower_price'][0, 0].tolist() == [0., 0.]
    assert out['pre_mfe_mae_upper_price'][0, 0].tolist() == [2., 5.]
    assert out['extrema_order_code'][0, 0].tolist() == [0, 0]
    assert np.all(out['atr_asof_available_ns'][out['scale_known']] <= ISSUE)
    assert np.allclose(out['mfe_atr'][0, 0], out['mfe_price'][0, 0] / out['atr_asof'][0, 0])


def test_pre_mfe_adversity_excludes_later_bars_and_keeps_peak_bar_uncertainty():
    source = tape(changes={ISSUE: [100., 103., 99., 102.],
                          ISSUE+TICK: [102., 106., 100., 104.],
                          ISSUE+2*TICK: [104., 105., 98., 101.]})
    out = gather(source)
    assert out['mfe_price'][0, 1].tolist() == [6., 2.]
    assert out['pre_mfe_mae_lower_price'][0, 1].tolist() == [1., 6.]
    assert out['pre_mfe_mae_upper_price'][0, 1].tolist() == [1., 6.]
    assert out['extrema_order_code'][0, 1].tolist() == [2, 1]
    assert out['peak_bar_start_ns'][0, 1].tolist() == [ISSUE+TICK, ISSUE+2*TICK]
    bound = target.issue_path_excursion_bounds(
        np.array([[100., 103., 99., 102.], [102., 106., 97., 104.]], np.float64),
        100., direction=1)
    assert bound['pre_mfe_mae_lower_price'] == 1.
    assert bound['pre_mfe_mae_upper_price'] == 3.
    assert bound['extrema_order_code'] == 0


def test_signed_negative_mfe_is_never_clamped_and_zero_path_is_not_unknown():
    out = gather(tape(changes={ISSUE: [99., 99.5, 98., 98.5]}))
    assert out['mfe_price'][0, 0, 0] == -.5
    assert out['terminal_move_price'][0, 0] == -1.5
    assert out['pre_mfe_mae_lower_price'][0, 0, 0] == 1.
    assert out['pre_mfe_mae_upper_price'][0, 0, 0] == 2.
    zero = gather(tape(flat=True), fit_levels=levels())
    assert zero['path_observed'].all() and zero['terminal_observed'].all()
    assert np.all(zero['mfe_price'] == 0) and np.all(zero['pre_mfe_mae_upper_price'] == 0)
    assert zero['scale_degenerate'].all() and not zero['scale_known'].any()
    assert np.isnan(zero['mfe_atr']).all()
    assert not zero['events']['hit_known'].any()
    assert np.all(zero['events']['censor_reason'] == 6)


def test_gap_keeps_terminal_known_but_path_unknown_and_partial_hit_is_honest():
    source = tape(missing=(ISSUE+TICK,),
                  changes={ISSUE: [100., 103., 100., 102.],
                           ISSUE+2*TICK: [102., 102., 95., 96.]})
    out = gather(source, fit_levels=levels())
    assert out['terminal_observed'][0, 1] and not out['path_observed'][0, 1]
    assert out['first_missing_open_ns'][0, 1] == ISSUE+TICK
    assert np.isnan(out['mfe_price'][0, 1]).all()
    assert np.isfinite(out['observed_mfe_lower_bound_price'][0, 1]).all()
    events = out['events']
    assert events['hit'][0, 1, :, 0].all() and events['hit_known'][0, 1, :, 0].all()
    assert events['first_hit_bar_known'][0, 1, :, 0].tolist() == [True, False]
    assert events['first_hit_interval_lower_ns'][0, 1, 1, 0] == ISSUE+TICK
    assert events['first_hit_interval_upper_ns'][0, 1, 1, 0] == ISSUE+3*TICK
    assert events['censor_reason'][0, 1, :, 0].tolist() == [0, 1]
    assert events['opposite_hit_order_code'][0, 1, 0] == -1
    assert np.all(events['right_censor_ns'][0, 1, :, 0] == -1)


def test_early_hits_known_under_split_censor_without_reading_forbidden_future_price():
    source = tape(changes={ISSUE: [100., 103., 100., 102.],
                          ISSUE+TICK: [102., 103., 101., 102.]})
    poisoned = source.ohlc.copy()
    # This bar closes exactly at the cutoff and must not influence any outcome.
    at = np.searchsorted(source.issue_ns, ISSUE+3*TICK)
    poisoned[at] = np.nan
    source = replace(source, ohlc=poisoned)
    out = gather(source, cutoff=ISSUE+3*TICK, fit_levels=levels(cutoff=ISSUE))
    assert not out['path_mature'][0, 1] and not out['path_observed'][0, 1]
    assert not out['terminal_observed'][0, 1] and np.isnan(out['terminal_move_price'][0, 1])
    assert out['observed_mfe_lower_bound_price'][0, 1, 0] == 3.
    assert out['events']['hit_known'][0, 1, 0, 0]
    assert out['events']['first_hit_bar_known'][0, 1, 0, 0]
    assert not out['events']['hit_known'][0, 1, 1, -1]
    assert out['events']['right_censor_ns'][0, 1, 1, -1] == ISSUE+2*TICK


def test_opposite_same_bar_hits_are_two_occurrences_with_unknown_order():
    out = gather(tape(changes={ISSUE: [100., 105., 95., 100.]}), fit_levels=levels())
    events = out['events']
    assert events['hit'][0, 0].all() and events['hit_known'][0, 0].all()
    assert events['first_hit_bar_known'][0, 0].all()
    assert np.all(events['opposite_hit_order_code'][0, 0] == 3)


def test_known_negative_events_include_negative_and_zero_mfe_rows():
    out = gather(tape(changes={ISSUE: [99., 99.5, 98., 98.5]}), fit_levels=levels())
    assert out['events']['hit_known'][0, 0, 0].all()
    assert not out['events']['hit'][0, 0, 0].any()
    assert np.all(out['events']['censor_reason'][0, 0, 0] == 2)


def test_weekly_closure_never_substitutes_an_endpoint_or_creates_a_gap():
    friday = int(np.datetime64('2024-02-23T21:55', 'ns').astype(np.int64))
    out = gather(tape(), issue=friday)
    assert out['terminal_observed'][0, 0]
    assert not out['terminal_observed'][0, 1] and not out['terminal_observed'][0, -1]
    assert out['path_observed'][0, 1] and out['path_observed'][0, -1]
    assert out['expected_open_bars'][0, -1] == out['observed_bars'][0, -1] == 1
    assert out['missing_open_bars'][0, -1] == 0
    assert np.isnan(out['terminal_move_price'][0, -1])
    empty = gather(tape(), issue=friday+TICK)
    assert not empty['path_observed'].any()
    assert np.all(empty['path_censor_reason'] == 3)
    assert np.isnan(empty['mfe_price']).all()


@pytest.mark.parametrize('fault', ['zero', 'negative', 'unordered', 'dtype', 'hash', 'native', 'target', 'future_cutoff'])
def test_level_binding_rejects_unqualified_or_degenerate_values(fault):
    binding = levels()
    if fault == 'zero': binding['levels_atr'][0, 0, 0] = 0.
    if fault == 'negative': binding['levels_atr'][0, 0, 0] = -1.
    if fault == 'unordered': binding['levels_atr'][0, 0] = [1., .5, 2., 3.]
    if fault == 'dtype': binding['levels_atr'] = binding['levels_atr'].astype(np.float32)
    if fault == 'hash': binding['levels_sha256'] = '0'*64
    if fault == 'native': binding['native_source_ref'] = {'path': SOURCE['path'], 'sha256': '0'*64}
    if fault == 'target': binding['target_contract_sha256'] = '0'*64
    if fault == 'future_cutoff': binding['fit_cutoff_ns'] = CUTOFF+TICK
    with pytest.raises(ValueError, match='ISSUE_PATH_'):
        gather(tape(), fit_levels=binding)


def test_train_issues_may_precede_their_own_level_fit_cutoff():
    out = gather(tape(), fit_levels=levels(cutoff=CUTOFF))
    assert out['event_labels_generated'] and out['events']['hit_known'].all()


def test_level_fit_argument_is_explicit_and_no_unknown_query_is_substituted():
    source = tape()
    with pytest.raises(TypeError):
        source.gather_issue_path(np.array([ISSUE], np.int64), fold_upper_ns=CUTOFF)
    closed_issue = int(np.datetime64('2024-02-24T12:00', 'ns').astype(np.int64))
    with pytest.raises(ValueError, match='ISSUE_PATH_ISSUE_AXIS'):
        gather(source, issue=closed_issue)
    with pytest.raises(ValueError, match='ISSUE_PATH_QUERY'):
        source.gather_issue_path(np.array([ISSUE, ISSUE], np.int64),
                                fold_upper_ns=CUTOFF, fit_levels=None)



def test_issue_path_contract_is_stable_through_json_receipts():
    import json
    from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
    value = issue_path_contract()
    assert json.loads(json.dumps(value, sort_keys=True)) == value
    assert all(type(key) is str for key in value['first_hit_codes'])
