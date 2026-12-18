"""Direct native M5 GC reducers and genuine closed-clock feature formulas.

The capped source producer binds original raw MBP parts, tick/instrument
metadata, incidents and native XAU M5 parts. This owner consumes the source's
validated 300-second record buckets; it neither loads a prior field registry
nor accepts a minute cache. Missing source observations retain their masks.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from gx1.contracts import gc_continuous_source_v1 as source
from gx1.features import gc_order_flow_v1 as formulas

SCHEMA_VERSION = 'gx1_gc_native_m5_feature_surfaces_v1'
INTERVAL_NS = 300_000_000_000
MINUTE_NS = 60_000_000_000
TIMEFRAMES = ('M5', 'M15', 'H1', 'H4', 'D1')
NATIVE_NULLABLE_TIMESTAMP_COLUMNS = (
    'observed_first_bucket_start_ns', 'observed_last_bucket_start_ns',
    'observed_book_first_bucket_start_ns', 'observed_book_last_bucket_start_ns',
    'observed_profile_snapshot_available_ns', 'observed_spot_basis_source_available_ns') + tuple(
    prefix + suffix for prefix in ('spot_basis', 'observed_spot_basis') for suffix in
    ('_gc_last_trade_recv_ns', '_gc_first_trade_recv_ns', '_xau_bar_available_ns',
     '_bucket_start_ns', '_bucket_available_ns'))


def _clock(scope):
    origin, end, interval = source.reduction_clock_v1(scope)
    if scope is None or interval != INTERVAL_NS:
        raise ValueError('GC_NATIVE_M5_EXPLICIT_SOURCE_SCOPE_REQUIRED')
    return np.arange(origin, end, interval, dtype=np.int64)


def native_m5_collectors(*, scope, ladder_path, selected, masks, symbol_index, tick_size):
    """Create both actual raw-record callbacks for one outright contract.

    The caller supplies these callbacks to scan_symbol(native_m5_scope=scope).
    Each contract has a distinct ladder path. The source quality owner decides
    masks; no feature or label estimates source validity in this factory.
    """
    starts = _clock(scope)
    selected = np.asarray(selected)
    if selected.shape != starts.shape or np.asarray(masks['volume']).shape != starts.shape:
        raise ValueError('GC_NATIVE_M5_COLLECTOR_SOURCE_AXIS')
    wanted = np.flatnonzero(selected == symbol_index)
    trades = formulas.TradeLadderCollector(ladder_path, selected, masks['volume'], symbol_index,
        tick_size, input_interval_ns=INTERVAL_NS)
    book = formulas.L1FeatureCollectorV2(wanted, tick_size, origin_ns=int(starts[0]),
        include_order_counts=True, include_event_diagnostics=True, include_trusted_trade_stats=True,
        input_interval_ns=INTERVAL_NS)
    def on_batch(data, idx, trusted_trade):
        trades(data, idx, trusted_trade)
        book(data, idx, trusted_trade)
    return {'wanted': wanted, 'trades': trades, 'book': book,
        'on_batch': on_batch, 'on_file_start': book.file_start,
        'input_interval_ns': INTERVAL_NS}


def add_native_m5_basis(surface, native_xau_m5, *, native_m5_trade_metadata, strict=True):
    """Pair GC close with bid/ask midpoint at the identical native M5 endpoint.

    An observed outer-TF candle selects its last admitted GC source bucket
    first. A missing XAU counterpart stays unknown; no earlier pair is sought.
    Age is a duration in minutes, measured from exact source-close nanoseconds.
    """
    if (not isinstance(native_xau_m5, pd.DataFrame)
            or not isinstance(native_xau_m5.index, pd.DatetimeIndex)
            or native_xau_m5.index.tz is None or str(native_xau_m5.index.tz) != 'UTC'
            or not {'bid_close', 'ask_close'}.issubset(native_xau_m5.columns)):
        raise ValueError('GC_NATIVE_M5_BASIS_XAU_SOURCE')
    xau_start = native_xau_m5.index.as_unit('ns').asi8
    if np.any(xau_start % INTERVAL_NS) or np.any(np.diff(xau_start) <= 0):
        raise ValueError('GC_NATIVE_M5_BASIS_XAU_CLOCK')
    bid = native_xau_m5['bid_close'].to_numpy(np.float64)
    ask = native_xau_m5['ask_close'].to_numpy(np.float64)
    mid = (bid + ask) / 2
    xau_valid = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
    def pair(available, close, valid):
        available = np.asarray(available)
        target_start = np.where(valid, available - INTERVAL_NS, 0).astype(np.int64)
        idx = np.searchsorted(xau_start, target_start)
        known = np.zeros(len(idx), bool)
        value = np.full(len(idx), np.nan)
        inside = np.flatnonzero(valid & (idx < len(xau_start)))
        if len(inside):
            same = xau_start[idx[inside]] == target_start[inside]
            rows = inside[same & xau_valid[idx[inside]] & np.isfinite(close[inside]) & (close[inside] > 0)]
            known[rows] = True
            value[rows] = 10_000 * (close[rows] / mid[idx[rows]] - 1)
        return value, known
    trade_starts = np.asarray(native_m5_trade_metadata['bar_start_ns'])
    first_trade = np.asarray(native_m5_trade_metadata['first_trusted_trade_recv_ns'])
    last_trade = np.asarray(native_m5_trade_metadata['last_trusted_trade_recv_ns'])
    if (trade_starts.dtype != np.int64 or first_trade.dtype != np.int64 or last_trade.dtype != np.int64
            or trade_starts.ndim != 1 or first_trade.shape != trade_starts.shape
            or last_trade.shape != trade_starts.shape or np.any(np.diff(trade_starts) <= 0)
            or np.any(trade_starts % INTERVAL_NS)):
        raise ValueError('GC_NATIVE_M5_BASIS_TRADE_EVENT_AXIS')
    def event_metadata(prefix, source_close, gc_valid, pair_valid):
        target = np.where(gc_valid, source_close - INTERVAL_NS, 0).astype(np.int64)
        idx = np.searchsorted(trade_starts, target)
        rows = np.flatnonzero(gc_valid)
        if np.any(idx[rows] >= len(trade_starts)):
            raise ValueError('GC_NATIVE_M5_BASIS_TRADE_EVENT_MISSING')
        selected = idx[rows]
        if (np.any(trade_starts[selected] != target[rows])
                or np.any(first_trade[selected] < target[rows])
                or np.any(last_trade[selected] < first_trade[selected])
                or np.any(last_trade[selected] >= source_close[rows])):
            raise ValueError('GC_NATIVE_M5_BASIS_TRADE_EVENT_DOMAIN')
        first = np.full(len(target), -1, np.int64);last = first.copy()
        first[rows] = first_trade[selected];last[rows] = last_trade[selected]
        surface[prefix + '_gc_first_trade_recv_ns'] = first
        surface[prefix + '_gc_last_trade_recv_ns'] = last
        surface[prefix + '_gc_event_valid'] = np.asarray(gc_valid, bool).copy()
        surface[prefix + '_gc_trade_age_minutes'] = np.where(gc_valid,
            (surface['available_ns'] - last) / MINUTE_NS, np.nan)
        surface[prefix + '_bucket_start_ns'] = np.where(gc_valid, target, -1)
        surface[prefix + '_bucket_available_ns'] = np.where(gc_valid, source_close, -1)
        surface[prefix + '_xau_bar_available_ns'] = np.where(pair_valid, source_close, -1)

    observed = np.asarray(surface['observed_valid'], bool)
    last = np.asarray(surface['observed_last_bucket_start_ns'])
    source_close = np.where(observed, last + INTERVAL_NS, -1).astype(np.int64)
    values, known = pair(source_close, np.asarray(surface['observed_close_usd']), observed)
    surface['observed_spot_basis_bps'] = values
    surface['observed_spot_basis_valid'] = known
    # Integer metadata has its explicit nullable-domain gate; the publisher must
    # write nulls wherever known=False rather than serialize the storage sentinel.
    surface['observed_spot_basis_source_available_ns'] = np.where(known, source_close, -1)
    event_metadata('observed_spot_basis', source_close, observed, known)
    surface['observed_spot_basis_age_minutes'] = np.where(known,
        (surface['available_ns'] - source_close) / MINUTE_NS, np.nan)
    if strict:
        values, known = pair(surface['available_ns'], np.asarray(surface['close_usd']),
                             np.asarray(surface['volume_valid'], bool))
        surface['spot_basis_bps'] = values
        surface['spot_basis_valid'] = known
        event_metadata('spot_basis', np.asarray(surface['available_ns']),
                       np.asarray(surface['volume_valid'], bool), known)
    return surface


def build_native_m5_gc_surfaces(*, scope, selected, metrics, masks, ohlc, ladder_path,
        book, events, trade_stats, tick_size, native_xau_m5, first_trusted_trade_recv_ns,
        last_trusted_trade_recv_ns, profile_state_max_bytes=None):
    """Apply every existing GC formula family to direct native5 observations.

    All arrays address the exact declared native source grid. Input book/event
    and trade-size arrays are the merged outputs of the per-contract callbacks
    above, gated by the independent source quality owner. The caller retains
    original raw provenance and publishes arrays with their explicit masks.
    """
    starts = _clock(scope)
    selected = np.asarray(selected)
    if (selected.shape != starts.shape or selected.dtype.kind not in 'iu'
            or np.asarray(ohlc).shape != (len(starts), 4)
            or any(np.asarray(value).shape != starts.shape
                   for group in (metrics, masks, book, events, trade_stats) for value in group.values())):
        raise ValueError('GC_NATIVE_M5_FEATURE_SOURCE_AXIS')
    trade_metadata = {'bar_start_ns': starts,
        'first_trusted_trade_recv_ns': np.asarray(first_trusted_trade_recv_ns),
        'last_trusted_trade_recv_ns': np.asarray(last_trusted_trade_recv_ns)}
    surfaces = {}; maps = {}
    for tf in TIMEFRAMES:
        surfaces[tf], maps[tf] = formulas.timeframe_skeleton(starts, selected, metrics, masks,
            ohlc, tf, tick_size, input_interval_ns=INTERVAL_NS)
    observed_profiles = formulas.dynamic_profile_arrays_v2(surfaces['M5']['bar_start_ns'])
    strict_profiles = formulas.dynamic_profile_arrays_v2(surfaces['M5']['bar_start_ns'])
    proof = formulas.consume_ladder(ladder_path, surfaces, maps, tick_size,
        profile_output=observed_profiles, strict_profile_output=strict_profiles,
        profile_state_max_bytes=profile_state_max_bytes, input_interval_ns=INTERVAL_NS)
    cvd = formulas.relative_cvd(starts, selected, masks, metrics, input_interval_ns=INTERVAL_NS)
    known = formulas.known_cumulative_contributions_v1(starts, selected, masks, metrics,
                                                    input_interval_ns=INTERVAL_NS)
    for tf, surface in surfaces.items():
        formulas.add_structure_and_cvd(surface, cvd, maps[tf], starts, input_interval_ns=INTERVAL_NS)
        formulas.add_observed_structure(surface, input_interval_ns=INTERVAL_NS)
        formulas.add_known_cumulative_contributions_v1(surface, known, starts, input_interval_ns=INTERVAL_NS)
        surface.update(formulas.aggregate_observed_book_v1(starts, selected, book, tf,
                                                         input_interval_ns=INTERVAL_NS))
        surface.update(formulas.aggregate_observed_event_diagnostics_v1(starts, selected, events, tf,
                                                                      input_interval_ns=INTERVAL_NS))
        surface.update(formulas.aggregate_observed_trade_size_v1(starts, selected, metrics, masks,
                                                               trade_stats, tf, input_interval_ns=INTERVAL_NS))
        formulas.add_projected_m5_profiles_v2(surface, surfaces['M5']['available_ns'], observed_profiles,
                                            surfaces['M5']['observed_coverage_fraction'])
        add_native_m5_basis(surface, native_xau_m5, native_m5_trade_metadata=trade_metadata)
        for name in NATIVE_NULLABLE_TIMESTAMP_COLUMNS:
            values = np.asarray(surface[name])
            timestamp_known = np.isfinite(values) & (values >= 0)
            if np.any(values[timestamp_known] != values[timestamp_known].astype(np.int64)):
                raise ValueError('GC_NATIVE_M5_TIMESTAMP_INTEGER:' + name)
            surface[name] = np.where(timestamp_known, values, -1).astype(np.int64)
    # Strict M5 book/profile formulas are separate genuine source domains, not
    # aliases for conditionally observed higher-TF values.
    m5_book = {name: np.asarray(book[name]).copy() for name in
        formulas.L1_FIELDS_V2 + formulas.L1_ORDER_COUNT_FIELDS_V1 +
        ('ofi_valid', 'bbo_valid', 'order_count_valid')}
    m5_book.update(strict_profiles)
    m5_book.update(bar_start_ns=starts.copy(), available_ns=starts + INTERVAL_NS,
                   close_usd=np.asarray(surfaces['M5']['close_usd']).copy())
    # A final partial higher-TF bucket cannot publish a future available clock.
    for tf, surface in surfaces.items():
        closed = ((surface['available_ns'] <= scope['end_ns'])
                  & (surface['available_ns'] < source.timing.WINDOW_END_NS))
        surfaces[tf] = {name: np.asarray(value)[closed] for name, value in surface.items()}
    m5_closed = m5_book['available_ns'] < source.timing.WINDOW_END_NS
    m5_book = {name: np.asarray(value)[m5_closed] for name, value in m5_book.items()}
    return {'schema_version': SCHEMA_VERSION, 'source_clock': dict(scope),
        'input_interval_ns': INTERVAL_NS, 'timeframes': surfaces, 'm5_book_features': m5_book,
        'candidate_map': formulas.completion_native_candidates_v1(input_interval_ns=INTERVAL_NS),
        'profile_memory_proof': proof,
        'source_scope': 'direct_raw_MBP_native_M5_and_exact_native_XAU_M5_no_minute_intermediate',
        'native_training_admitted': False}


# Fresh native source dispatch for every retained genuine model concept. These
# are code-owned formula columns, not prior artifact paths or fitted selectors.
# (name, packet group, TF, column, owner, gate, source clock, transform,
#  structural Boolean, source Boolean).
NATIVE_FIELD_SOURCES = (
    ('gc_book_ofi_valid', 'm5_book_features', 'M5', 'ofi_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_bbo_valid', 'm5_book_features', 'M5', 'bbo_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_order_count_valid', 'm5_book_features', 'M5', 'order_count_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_vwap_usd', 'm5_book_features', 'M5', 'rolling15_vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_poc_usd', 'm5_book_features', 'M5', 'rolling15_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_val_usd', 'm5_book_features', 'M5', 'rolling15_val_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_vah_usd', 'm5_book_features', 'M5', 'rolling15_vah_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_volume_contracts', 'm5_book_features', 'M5', 'rolling15_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_valid', 'm5_book_features', 'M5', 'rolling15_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_vwap_usd', 'm5_book_features', 'M5', 'rolling60_vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_poc_usd', 'm5_book_features', 'M5', 'rolling60_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_val_usd', 'm5_book_features', 'M5', 'rolling60_val_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_vah_usd', 'm5_book_features', 'M5', 'rolling60_vah_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_volume_contracts', 'm5_book_features', 'M5', 'rolling60_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_valid', 'm5_book_features', 'M5', 'rolling60_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_vwap_usd', 'm5_book_features', 'M5', 'anchored_segment_vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_poc_usd', 'm5_book_features', 'M5', 'anchored_segment_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_val_usd', 'm5_book_features', 'M5', 'anchored_segment_val_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_vah_usd', 'm5_book_features', 'M5', 'anchored_segment_vah_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_volume_contracts', 'm5_book_features', 'M5', 'anchored_segment_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_valid', 'm5_book_features', 'M5', 'anchored_segment_valid', 'session_regime_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_observed_vwap_usd', 'm5_book_features', 'M5', 'session_observed_vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_observed_poc_usd', 'm5_book_features', 'M5', 'session_observed_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_observed_val_usd', 'm5_book_features', 'M5', 'session_observed_val_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_observed_vah_usd', 'm5_book_features', 'M5', 'session_observed_vah_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_observed_volume_contracts', 'm5_book_features', 'M5', 'session_observed_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_observed_valid', 'm5_book_features', 'M5', 'session_observed_valid', 'session_regime_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_complete_valid', 'm5_book_features', 'M5', 'session_complete_valid', 'session_regime_encoder', None, 'available_ns', None, False, False),
    ('gc_book_session_accepted_minutes', 'm5_book_features', 'M5', 'session_accepted_minutes', 'session_regime_encoder', 'session_observed_valid', 'available_ns', None, False, False),
    ('gc_book_session_expected_minutes', 'm5_book_features', 'M5', 'session_expected_minutes', 'session_regime_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_vwap_distance_ticks', 'm5_book_features', 'M5', 'rolling15_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_vwap_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling15_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_poc_distance_ticks', 'm5_book_features', 'M5', 'rolling15_poc_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_poc_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling15_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_val_distance_ticks', 'm5_book_features', 'M5', 'rolling15_val_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_val_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling15_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_vah_distance_ticks', 'm5_book_features', 'M5', 'rolling15_vah_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling15_vah_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling15_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_vwap_distance_ticks', 'm5_book_features', 'M5', 'rolling60_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_vwap_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling60_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_poc_distance_ticks', 'm5_book_features', 'M5', 'rolling60_poc_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_poc_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling60_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_val_distance_ticks', 'm5_book_features', 'M5', 'rolling60_val_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_val_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling60_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_vah_distance_ticks', 'm5_book_features', 'M5', 'rolling60_vah_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_rolling60_vah_prior_level_response_ticks', 'm5_book_features', 'M5', 'rolling60_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_vwap_distance_ticks', 'm5_book_features', 'M5', 'anchored_segment_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_vwap_prior_level_response_ticks', 'm5_book_features', 'M5', 'anchored_segment_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_poc_distance_ticks', 'm5_book_features', 'M5', 'anchored_segment_poc_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_poc_prior_level_response_ticks', 'm5_book_features', 'M5', 'anchored_segment_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_val_distance_ticks', 'm5_book_features', 'M5', 'anchored_segment_val_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_val_prior_level_response_ticks', 'm5_book_features', 'M5', 'anchored_segment_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_vah_distance_ticks', 'm5_book_features', 'M5', 'anchored_segment_vah_distance_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_anchored_segment_vah_prior_level_response_ticks', 'm5_book_features', 'M5', 'anchored_segment_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_ofi_contracts', 'm5_book_features', 'M5', 'ofi_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_bid_refill_contracts', 'm5_book_features', 'M5', 'bid_refill_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_ask_refill_contracts', 'm5_book_features', 'M5', 'ask_refill_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_bid_depletion_contracts', 'm5_book_features', 'M5', 'bid_depletion_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_ask_depletion_contracts', 'm5_book_features', 'M5', 'ask_depletion_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_book_quote_updates', 'm5_book_features', 'M5', 'quote_updates', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_imbalance', 'm5_book_features', 'M5', 'tw_imbalance', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_spread_ticks', 'm5_book_features', 'M5', 'tw_spread_ticks', 'vol_compression_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_bid_contracts', 'm5_book_features', 'M5', 'tw_bid_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_ask_contracts', 'm5_book_features', 'M5', 'tw_ask_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_microprice_offset_ticks', 'm5_book_features', 'M5', 'tw_microprice_offset_ticks', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_mid_response_ticks', 'm5_book_features', 'M5', 'mid_response_ticks', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_bid_orders', 'm5_book_features', 'M5', 'tw_bid_orders', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_ask_orders', 'm5_book_features', 'M5', 'tw_ask_orders', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_order_count_imbalance', 'm5_book_features', 'M5', 'tw_order_count_imbalance', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_bid_contracts_per_order', 'm5_book_features', 'M5', 'tw_bid_contracts_per_order', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_tw_ask_contracts_per_order', 'm5_book_features', 'M5', 'tw_ask_contracts_per_order', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_book_close_usd', 'm5_book_features', 'M5', 'close_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_volume_valid', 'timeframes', 'M5', 'volume_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_signed_valid', 'timeframes', 'M5', 'signed_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_volume', 'timeframes', 'M5', 'volume', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_buy', 'timeframes', 'M5', 'buy', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_sell', 'timeframes', 'M5', 'sell', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_unknown', 'timeframes', 'M5', 'unknown', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_trades', 'timeframes', 'M5', 'trades', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_open_usd', 'timeframes', 'M5', 'open_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_high_usd', 'timeframes', 'M5', 'high_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_low_usd', 'timeframes', 'M5', 'low_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_close_usd', 'timeframes', 'M5', 'close_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_vwap_usd', 'timeframes', 'M5', 'vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_poc_usd', 'timeframes', 'M5', 'poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_q25_usd', 'timeframes', 'M5', 'q25_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_median_usd', 'timeframes', 'M5', 'median_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_q75_usd', 'timeframes', 'M5', 'q75_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_price_levels', 'timeframes', 'M5', 'price_levels', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_max_level_delta_contracts', 'timeframes', 'M5', 'max_level_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_min_level_delta_contracts', 'timeframes', 'M5', 'min_level_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_buy_poc_usd', 'timeframes', 'M5', 'buy_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_sell_poc_usd', 'timeframes', 'M5', 'sell_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_cvd_segment_delta_contracts', 'timeframes', 'M5', 'cvd_segment_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_cvd_segment_volume_contracts', 'timeframes', 'M5', 'cvd_segment_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_cvd_segment_minutes', 'timeframes', 'M5', 'cvd_segment_minutes', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_delta_contracts', 'timeframes', 'M5', 'delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_known_aggressor_fraction', 'timeframes', 'M5', 'known_aggressor_fraction', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_structure_available', 'timeframes', 'M5', 'structure_available', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_bos_up', 'timeframes', 'M5', 'bos_up', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_bos_down', 'timeframes', 'M5', 'bos_down', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_sweep_up_event', 'timeframes', 'M5', 'sweep_up_event', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_sweep_down_event', 'timeframes', 'M5', 'sweep_down_event', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bull_active', 'timeframes', 'M5', 'ob_bull_active', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bull_created', 'timeframes', 'M5', 'ob_bull_created', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bull_first_retouch', 'timeframes', 'M5', 'ob_bull_first_retouch', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bull_low', 'timeframes', 'M5', 'ob_bull_low', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bull_high', 'timeframes', 'M5', 'ob_bull_high', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bull_age_bars', 'timeframes', 'M5', 'ob_bull_age_bars', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bull_origin_volume_contracts', 'timeframes', 'M5', 'ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bear_active', 'timeframes', 'M5', 'ob_bear_active', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bear_created', 'timeframes', 'M5', 'ob_bear_created', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bear_first_retouch', 'timeframes', 'M5', 'ob_bear_first_retouch', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m5_ob_bear_low', 'timeframes', 'M5', 'ob_bear_low', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bear_high', 'timeframes', 'M5', 'ob_bear_high', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bear_age_bars', 'timeframes', 'M5', 'ob_bear_age_bars', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bear_origin_volume_contracts', 'timeframes', 'M5', 'ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bull_input_valid', 'timeframes', 'M5', 'ob_bull_input_valid', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_ob_bear_input_valid', 'timeframes', 'M5', 'ob_bear_input_valid', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_volume_valid', 'timeframes', 'M15', 'volume_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_signed_valid', 'timeframes', 'M15', 'signed_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_volume', 'timeframes', 'M15', 'volume', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_buy', 'timeframes', 'M15', 'buy', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_sell', 'timeframes', 'M15', 'sell', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_unknown', 'timeframes', 'M15', 'unknown', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_trades', 'timeframes', 'M15', 'trades', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_open_usd', 'timeframes', 'M15', 'open_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_high_usd', 'timeframes', 'M15', 'high_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_low_usd', 'timeframes', 'M15', 'low_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_close_usd', 'timeframes', 'M15', 'close_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_vwap_usd', 'timeframes', 'M15', 'vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_poc_usd', 'timeframes', 'M15', 'poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_q25_usd', 'timeframes', 'M15', 'q25_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_median_usd', 'timeframes', 'M15', 'median_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_q75_usd', 'timeframes', 'M15', 'q75_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_price_levels', 'timeframes', 'M15', 'price_levels', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_max_level_delta_contracts', 'timeframes', 'M15', 'max_level_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_min_level_delta_contracts', 'timeframes', 'M15', 'min_level_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_buy_poc_usd', 'timeframes', 'M15', 'buy_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_sell_poc_usd', 'timeframes', 'M15', 'sell_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_cvd_segment_delta_contracts', 'timeframes', 'M15', 'cvd_segment_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_cvd_segment_volume_contracts', 'timeframes', 'M15', 'cvd_segment_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_cvd_segment_minutes', 'timeframes', 'M15', 'cvd_segment_minutes', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_delta_contracts', 'timeframes', 'M15', 'delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_known_aggressor_fraction', 'timeframes', 'M15', 'known_aggressor_fraction', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_bos_up', 'timeframes', 'M15', 'bos_up', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_bos_down', 'timeframes', 'M15', 'bos_down', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_sweep_up_event', 'timeframes', 'M15', 'sweep_up_event', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_sweep_down_event', 'timeframes', 'M15', 'sweep_down_event', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bull_active', 'timeframes', 'M15', 'ob_bull_active', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bull_created', 'timeframes', 'M15', 'ob_bull_created', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bull_first_retouch', 'timeframes', 'M15', 'ob_bull_first_retouch', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bull_low', 'timeframes', 'M15', 'ob_bull_low', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bull_high', 'timeframes', 'M15', 'ob_bull_high', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bull_age_bars', 'timeframes', 'M15', 'ob_bull_age_bars', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bull_origin_volume_contracts', 'timeframes', 'M15', 'ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bear_active', 'timeframes', 'M15', 'ob_bear_active', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bear_created', 'timeframes', 'M15', 'ob_bear_created', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bear_first_retouch', 'timeframes', 'M15', 'ob_bear_first_retouch', 'smc_liquidity_encoder', None, 'available_ns', None, False, True),
    ('gc_m15_ob_bear_low', 'timeframes', 'M15', 'ob_bear_low', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bear_high', 'timeframes', 'M15', 'ob_bear_high', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bear_age_bars', 'timeframes', 'M15', 'ob_bear_age_bars', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bear_origin_volume_contracts', 'timeframes', 'M15', 'ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bull_input_valid', 'timeframes', 'M15', 'ob_bull_input_valid', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_m15_ob_bear_input_valid', 'timeframes', 'M15', 'ob_bear_input_valid', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_volume_valid', 'timeframes', 'H1', 'volume_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_signed_valid', 'timeframes', 'H1', 'signed_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_volume', 'timeframes', 'H1', 'volume', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_buy', 'timeframes', 'H1', 'buy', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_sell', 'timeframes', 'H1', 'sell', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_unknown', 'timeframes', 'H1', 'unknown', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_trades', 'timeframes', 'H1', 'trades', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_open_usd', 'timeframes', 'H1', 'open_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_high_usd', 'timeframes', 'H1', 'high_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_low_usd', 'timeframes', 'H1', 'low_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_close_usd', 'timeframes', 'H1', 'close_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_vwap_usd', 'timeframes', 'H1', 'vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_poc_usd', 'timeframes', 'H1', 'poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_q25_usd', 'timeframes', 'H1', 'q25_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_median_usd', 'timeframes', 'H1', 'median_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_q75_usd', 'timeframes', 'H1', 'q75_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_price_levels', 'timeframes', 'H1', 'price_levels', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_max_level_delta_contracts', 'timeframes', 'H1', 'max_level_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_min_level_delta_contracts', 'timeframes', 'H1', 'min_level_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_buy_poc_usd', 'timeframes', 'H1', 'buy_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_sell_poc_usd', 'timeframes', 'H1', 'sell_poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_cvd_segment_delta_contracts', 'timeframes', 'H1', 'cvd_segment_delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_cvd_segment_volume_contracts', 'timeframes', 'H1', 'cvd_segment_volume_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_cvd_segment_minutes', 'timeframes', 'H1', 'cvd_segment_minutes', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_delta_contracts', 'timeframes', 'H1', 'delta_contracts', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h1_known_aggressor_fraction', 'timeframes', 'H1', 'known_aggressor_fraction', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_volume_valid', 'timeframes', 'H4', 'volume_valid', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_volume', 'timeframes', 'H4', 'volume', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_unknown', 'timeframes', 'H4', 'unknown', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_trades', 'timeframes', 'H4', 'trades', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_open_usd', 'timeframes', 'H4', 'open_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_high_usd', 'timeframes', 'H4', 'high_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_low_usd', 'timeframes', 'H4', 'low_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_close_usd', 'timeframes', 'H4', 'close_usd', 'price_action_candle_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_vwap_usd', 'timeframes', 'H4', 'vwap_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_poc_usd', 'timeframes', 'H4', 'poc_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_q25_usd', 'timeframes', 'H4', 'q25_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_median_usd', 'timeframes', 'H4', 'median_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_q75_usd', 'timeframes', 'H4', 'q75_usd', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_price_levels', 'timeframes', 'H4', 'price_levels', 'smc_liquidity_encoder', None, 'available_ns', None, False, False),
    ('gc_h4_known_aggressor_fraction', 'timeframes', 'H4', 'known_aggressor_fraction', 'momentum_flow_encoder', None, 'available_ns', None, False, False),
    ('gc_m5_spot_basis_bps', 'timeframes', 'M5', 'spot_basis_bps', 'momentum_flow_encoder', 'spot_basis_valid', 'available_ns', None, False, False),
    ('gc_m15_spot_basis_bps', 'timeframes', 'M15', 'spot_basis_bps', 'momentum_flow_encoder', 'spot_basis_valid', 'available_ns', None, False, False),
    ('gc_h1_spot_basis_bps', 'timeframes', 'H1', 'spot_basis_bps', 'momentum_flow_encoder', 'spot_basis_valid', 'available_ns', None, False, False),
    ('gc_h4_spot_basis_bps', 'timeframes', 'H4', 'spot_basis_bps', 'momentum_flow_encoder', 'spot_basis_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_volume', 'timeframes', 'M5', 'observed_volume', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_buy_known', 'timeframes', 'M5', 'observed_buy_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_sell_known', 'timeframes', 'M5', 'observed_sell_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_unknown', 'timeframes', 'M5', 'observed_unknown', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_trades', 'timeframes', 'M5', 'observed_trades', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_avg_executed_trade_contracts', 'timeframes', 'M5', 'observed_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_delta_contracts', 'timeframes', 'M5', 'observed_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_aggressor_fraction', 'timeframes', 'M5', 'observed_known_aggressor_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_accepted_minutes', 'timeframes', 'M5', 'observed_accepted_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_signed_minutes', 'timeframes', 'M5', 'observed_signed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_coverage_fraction', 'timeframes', 'M5', 'observed_coverage_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_signed_minute_fraction', 'timeframes', 'M5', 'observed_signed_minute_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_buy_trade_records', 'timeframes', 'M5', 'observed_buy_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_sell_trade_records', 'timeframes', 'M5', 'observed_sell_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_unknown_trade_records', 'timeframes', 'M5', 'observed_unknown_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_executed_trade_size_std_contracts', 'timeframes', 'M5', 'observed_executed_trade_size_std_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_executed_trade_size_min_contracts', 'timeframes', 'M5', 'observed_executed_trade_size_min_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_executed_trade_size_max_contracts', 'timeframes', 'M5', 'observed_executed_trade_size_max_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_buy_avg_executed_trade_contracts', 'timeframes', 'M5', 'observed_buy_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_sell_avg_executed_trade_contracts', 'timeframes', 'M5', 'observed_sell_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_unknown_avg_executed_trade_contracts', 'timeframes', 'M5', 'observed_unknown_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_unknown_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_open_usd', 'timeframes', 'M5', 'observed_open_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_high_usd', 'timeframes', 'M5', 'observed_high_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_low_usd', 'timeframes', 'M5', 'observed_low_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_close_usd', 'timeframes', 'M5', 'observed_close_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_spot_basis_bps', 'timeframes', 'M5', 'observed_spot_basis_bps', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', None, False, False),
    ('gc_m5_observed_spot_basis_age_minutes', 'timeframes', 'M5', 'observed_spot_basis_age_minutes', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', 'decision_age_minutes', False, False),
    ('gc_m5_observed_vwap_usd', 'timeframes', 'M5', 'observed_vwap_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_poc_usd', 'timeframes', 'M5', 'observed_poc_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_q25_usd', 'timeframes', 'M5', 'observed_q25_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_median_usd', 'timeframes', 'M5', 'observed_median_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_q75_usd', 'timeframes', 'M5', 'observed_q75_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_price_levels', 'timeframes', 'M5', 'observed_price_levels', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_val_usd', 'timeframes', 'M5', 'observed_val_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_vah_usd', 'timeframes', 'M5', 'observed_vah_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_max_level_delta_contracts', 'timeframes', 'M5', 'observed_known_max_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_min_level_delta_contracts', 'timeframes', 'M5', 'observed_known_min_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_buy_known_poc_usd', 'timeframes', 'M5', 'observed_buy_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_sell_known_poc_usd', 'timeframes', 'M5', 'observed_sell_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_buy_contracts', 'timeframes', 'M5', 'observed_known_cumulative_buy_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_sell_contracts', 'timeframes', 'M5', 'observed_known_cumulative_sell_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_unknown_contracts', 'timeframes', 'M5', 'observed_known_cumulative_unknown_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_volume_contracts', 'timeframes', 'M5', 'observed_known_cumulative_volume_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_known_delta_contracts', 'timeframes', 'M5', 'observed_known_cumulative_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_unknown_fraction', 'timeframes', 'M5', 'observed_known_cumulative_unknown_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_known_cumulative_observed_minutes', 'timeframes', 'M5', 'observed_known_cumulative_observed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_structure_available', 'timeframes', 'M5', 'observed_proxy_structure_available', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_bos_up', 'timeframes', 'M5', 'observed_proxy_bos_up', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_bos_down', 'timeframes', 'M5', 'observed_proxy_bos_down', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_sweep_up_event', 'timeframes', 'M5', 'observed_proxy_sweep_up_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_sweep_down_event', 'timeframes', 'M5', 'observed_proxy_sweep_down_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bull_input_valid', 'timeframes', 'M5', 'observed_proxy_ob_bull_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bear_input_valid', 'timeframes', 'M5', 'observed_proxy_ob_bear_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_boundary_gap_minutes', 'timeframes', 'M5', 'observed_proxy_boundary_gap_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_elapsed_minutes', 'timeframes', 'M5', 'observed_proxy_elapsed_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_skipped_candles', 'timeframes', 'M5', 'observed_proxy_skipped_candles', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bull_active', 'timeframes', 'M5', 'observed_proxy_ob_bull_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bull_created', 'timeframes', 'M5', 'observed_proxy_ob_bull_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bull_first_retouch', 'timeframes', 'M5', 'observed_proxy_ob_bull_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bull_low', 'timeframes', 'M5', 'observed_proxy_ob_bull_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bull_high', 'timeframes', 'M5', 'observed_proxy_ob_bull_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bull_age_bars', 'timeframes', 'M5', 'observed_proxy_ob_bull_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bull_origin_volume_contracts', 'timeframes', 'M5', 'observed_proxy_ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bear_active', 'timeframes', 'M5', 'observed_proxy_ob_bear_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bear_created', 'timeframes', 'M5', 'observed_proxy_ob_bear_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bear_first_retouch', 'timeframes', 'M5', 'observed_proxy_ob_bear_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_m5_observed_proxy_ob_bear_low', 'timeframes', 'M5', 'observed_proxy_ob_bear_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bear_high', 'timeframes', 'M5', 'observed_proxy_ob_bear_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bear_age_bars', 'timeframes', 'M5', 'observed_proxy_ob_bear_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_proxy_ob_bear_origin_volume_contracts', 'timeframes', 'M5', 'observed_proxy_ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_vwap_usd', 'timeframes', 'M5', 'observed_profile_rolling15_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_poc_usd', 'timeframes', 'M5', 'observed_profile_rolling15_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_val_usd', 'timeframes', 'M5', 'observed_profile_rolling15_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_vah_usd', 'timeframes', 'M5', 'observed_profile_rolling15_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_volume_contracts', 'timeframes', 'M5', 'observed_profile_rolling15_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_valid', 'timeframes', 'M5', 'observed_profile_rolling15_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_vwap_usd', 'timeframes', 'M5', 'observed_profile_rolling60_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_poc_usd', 'timeframes', 'M5', 'observed_profile_rolling60_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_val_usd', 'timeframes', 'M5', 'observed_profile_rolling60_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_vah_usd', 'timeframes', 'M5', 'observed_profile_rolling60_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_volume_contracts', 'timeframes', 'M5', 'observed_profile_rolling60_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_valid', 'timeframes', 'M5', 'observed_profile_rolling60_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_vwap_usd', 'timeframes', 'M5', 'observed_profile_anchored_segment_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_poc_usd', 'timeframes', 'M5', 'observed_profile_anchored_segment_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_val_usd', 'timeframes', 'M5', 'observed_profile_anchored_segment_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_vah_usd', 'timeframes', 'M5', 'observed_profile_anchored_segment_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_volume_contracts', 'timeframes', 'M5', 'observed_profile_anchored_segment_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_valid', 'timeframes', 'M5', 'observed_profile_anchored_segment_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_observed_vwap_usd', 'timeframes', 'M5', 'observed_profile_session_observed_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_observed_poc_usd', 'timeframes', 'M5', 'observed_profile_session_observed_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_observed_val_usd', 'timeframes', 'M5', 'observed_profile_session_observed_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_observed_vah_usd', 'timeframes', 'M5', 'observed_profile_session_observed_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_observed_volume_contracts', 'timeframes', 'M5', 'observed_profile_session_observed_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_observed_valid', 'timeframes', 'M5', 'observed_profile_session_observed_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_complete_valid', 'timeframes', 'M5', 'observed_profile_session_complete_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_accepted_minutes', 'timeframes', 'M5', 'observed_profile_session_accepted_minutes', 'smc_liquidity_encoder', 'observed_profile_session_observed_valid', 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_session_expected_minutes', 'timeframes', 'M5', 'observed_profile_session_expected_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_vwap_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_vwap_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_poc_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_poc_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_val_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_val_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_vah_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling15_vah_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling15_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_vwap_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_vwap_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_poc_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_poc_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_val_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_val_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_vah_distance_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_rolling60_vah_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_rolling60_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_vwap_distance_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_poc_distance_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_poc_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_val_distance_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_val_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_vah_distance_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_anchored_segment_vah_prior_level_response_ticks', 'timeframes', 'M5', 'observed_profile_anchored_segment_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_source_coverage_fraction', 'timeframes', 'M5', 'observed_profile_source_coverage_fraction', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m5_observed_profile_snapshot_age_minutes', 'timeframes', 'M5', 'observed_profile_snapshot_age_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', 'decision_age_minutes', False, False),
    ('gc_m5_observed_book_ofi_contracts', 'timeframes', 'M5', 'observed_book_ofi_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_bid_refill_contracts', 'timeframes', 'M5', 'observed_book_bid_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_ask_refill_contracts', 'timeframes', 'M5', 'observed_book_ask_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_bid_depletion_contracts', 'timeframes', 'M5', 'observed_book_bid_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_ask_depletion_contracts', 'timeframes', 'M5', 'observed_book_ask_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_quote_updates', 'timeframes', 'M5', 'observed_book_quote_updates', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_flow_accepted_minutes', 'timeframes', 'M5', 'observed_book_flow_accepted_minutes', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_flow_coverage_fraction', 'timeframes', 'M5', 'observed_book_flow_coverage_fraction', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_tw_imbalance', 'timeframes', 'M5', 'observed_book_tw_imbalance', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_tw_bid_contracts', 'timeframes', 'M5', 'observed_book_tw_bid_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_tw_ask_contracts', 'timeframes', 'M5', 'observed_book_tw_ask_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_tw_microprice_offset_ticks', 'timeframes', 'M5', 'observed_book_tw_microprice_offset_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_mid_response_ticks', 'timeframes', 'M5', 'observed_book_mid_response_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_opening_mid_tick', 'timeframes', 'M5', 'observed_book_opening_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_closing_mid_tick', 'timeframes', 'M5', 'observed_book_closing_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_accepted_minutes', 'timeframes', 'M5', 'observed_book_accepted_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_coverage_fraction', 'timeframes', 'M5', 'observed_book_coverage_fraction', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_response_span_minutes', 'timeframes', 'M5', 'observed_book_response_span_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_response_contiguous', 'timeframes', 'M5', 'observed_book_response_contiguous', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_book_tw_spread_ticks', 'timeframes', 'M5', 'observed_book_tw_spread_ticks', 'vol_compression_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_tw_bid_orders', 'timeframes', 'M5', 'observed_order_tw_bid_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_tw_ask_orders', 'timeframes', 'M5', 'observed_order_tw_ask_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_tw_order_count_imbalance', 'timeframes', 'M5', 'observed_order_tw_order_count_imbalance', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_tw_bid_contracts_per_order', 'timeframes', 'M5', 'observed_order_tw_bid_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_tw_ask_contracts_per_order', 'timeframes', 'M5', 'observed_order_tw_ask_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_accepted_minutes', 'timeframes', 'M5', 'observed_order_accepted_minutes', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_order_coverage_fraction', 'timeframes', 'M5', 'observed_order_coverage_fraction', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_state_min_ticks', 'timeframes', 'M5', 'observed_event_spread_state_min_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_state_max_ticks', 'timeframes', 'M5', 'observed_event_spread_state_max_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_change_count', 'timeframes', 'M5', 'observed_event_spread_change_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_expansion_count', 'timeframes', 'M5', 'observed_event_spread_expansion_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_contraction_count', 'timeframes', 'M5', 'observed_event_spread_contraction_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_expansion_sum_ticks', 'timeframes', 'M5', 'observed_event_spread_expansion_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_contraction_sum_ticks', 'timeframes', 'M5', 'observed_event_spread_contraction_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_max_expansion_ticks', 'timeframes', 'M5', 'observed_event_spread_max_expansion_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_spread_max_contraction_ticks', 'timeframes', 'M5', 'observed_event_spread_max_contraction_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_qualified_final_event_count', 'timeframes', 'M5', 'observed_event_qualified_final_event_count', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_qualified_events_per_observed_second', 'timeframes', 'M5', 'observed_event_qualified_events_per_observed_second', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_accepted_minutes', 'timeframes', 'M5', 'observed_event_accepted_minutes', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_coverage_fraction', 'timeframes', 'M5', 'observed_event_coverage_fraction', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_interval_count', 'timeframes', 'M5', 'observed_event_receive_interval_count', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_interval_min_ns', 'timeframes', 'M5', 'observed_event_receive_interval_min_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_interval_max_ns', 'timeframes', 'M5', 'observed_event_receive_interval_max_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_interval_mean_ns', 'timeframes', 'M5', 'observed_event_receive_interval_mean_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_send_to_capture_count', 'timeframes', 'M5', 'observed_event_send_to_capture_count', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_send_to_capture_min_ns', 'timeframes', 'M5', 'observed_event_send_to_capture_min_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_send_to_capture_max_ns', 'timeframes', 'M5', 'observed_event_send_to_capture_max_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_send_to_capture_mean_ns', 'timeframes', 'M5', 'observed_event_send_to_capture_mean_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_minus_event_count', 'timeframes', 'M5', 'observed_event_receive_minus_event_count', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_minus_event_min_ns', 'timeframes', 'M5', 'observed_event_receive_minus_event_min_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_minus_event_max_ns', 'timeframes', 'M5', 'observed_event_receive_minus_event_max_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_receive_minus_event_mean_ns', 'timeframes', 'M5', 'observed_event_receive_minus_event_mean_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_matching_clock_count', 'timeframes', 'M5', 'observed_event_matching_clock_count', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_matching_clock_min_ns', 'timeframes', 'M5', 'observed_event_matching_clock_min_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_matching_clock_max_ns', 'timeframes', 'M5', 'observed_event_matching_clock_max_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_matching_clock_mean_ns', 'timeframes', 'M5', 'observed_event_matching_clock_mean_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_ts_in_delta_clamped_low_count', 'timeframes', 'M5', 'observed_event_ts_in_delta_clamped_low_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_ts_in_delta_clamped_high_count', 'timeframes', 'M5', 'observed_event_ts_in_delta_clamped_high_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_undefined_event_clock_count', 'timeframes', 'M5', 'observed_event_undefined_event_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_negative_send_to_capture_count', 'timeframes', 'M5', 'observed_event_negative_send_to_capture_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_event_negative_matching_clock_count', 'timeframes', 'M5', 'observed_event_negative_matching_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_valid', 'timeframes', 'M5', 'observed_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_contract_valid', 'timeframes', 'M5', 'observed_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_signed_complete', 'timeframes', 'M5', 'observed_signed_complete', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_book_contract_valid', 'timeframes', 'M5', 'observed_book_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_book_flow_valid', 'timeframes', 'M5', 'observed_book_flow_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_book_valid', 'timeframes', 'M5', 'observed_book_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_order_valid', 'timeframes', 'M5', 'observed_order_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_event_valid', 'timeframes', 'M5', 'observed_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_event_receive_interval_valid', 'timeframes', 'M5', 'observed_event_receive_interval_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_event_send_to_capture_valid', 'timeframes', 'M5', 'observed_event_send_to_capture_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_event_receive_minus_event_valid', 'timeframes', 'M5', 'observed_event_receive_minus_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_event_matching_clock_valid', 'timeframes', 'M5', 'observed_event_matching_clock_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_buy_trade_size_valid', 'timeframes', 'M5', 'observed_buy_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_sell_trade_size_valid', 'timeframes', 'M5', 'observed_sell_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_unknown_trade_size_valid', 'timeframes', 'M5', 'observed_unknown_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_volume', 'timeframes', 'M15', 'observed_volume', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_buy_known', 'timeframes', 'M15', 'observed_buy_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_sell_known', 'timeframes', 'M15', 'observed_sell_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_unknown', 'timeframes', 'M15', 'observed_unknown', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_trades', 'timeframes', 'M15', 'observed_trades', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_avg_executed_trade_contracts', 'timeframes', 'M15', 'observed_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_delta_contracts', 'timeframes', 'M15', 'observed_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_aggressor_fraction', 'timeframes', 'M15', 'observed_known_aggressor_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_accepted_minutes', 'timeframes', 'M15', 'observed_accepted_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_signed_minutes', 'timeframes', 'M15', 'observed_signed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_coverage_fraction', 'timeframes', 'M15', 'observed_coverage_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_signed_minute_fraction', 'timeframes', 'M15', 'observed_signed_minute_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_buy_trade_records', 'timeframes', 'M15', 'observed_buy_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_sell_trade_records', 'timeframes', 'M15', 'observed_sell_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_unknown_trade_records', 'timeframes', 'M15', 'observed_unknown_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_executed_trade_size_std_contracts', 'timeframes', 'M15', 'observed_executed_trade_size_std_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_executed_trade_size_min_contracts', 'timeframes', 'M15', 'observed_executed_trade_size_min_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_executed_trade_size_max_contracts', 'timeframes', 'M15', 'observed_executed_trade_size_max_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_buy_avg_executed_trade_contracts', 'timeframes', 'M15', 'observed_buy_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_sell_avg_executed_trade_contracts', 'timeframes', 'M15', 'observed_sell_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_unknown_avg_executed_trade_contracts', 'timeframes', 'M15', 'observed_unknown_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_unknown_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_open_usd', 'timeframes', 'M15', 'observed_open_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_high_usd', 'timeframes', 'M15', 'observed_high_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_low_usd', 'timeframes', 'M15', 'observed_low_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_close_usd', 'timeframes', 'M15', 'observed_close_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_spot_basis_bps', 'timeframes', 'M15', 'observed_spot_basis_bps', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', None, False, False),
    ('gc_m15_observed_spot_basis_age_minutes', 'timeframes', 'M15', 'observed_spot_basis_age_minutes', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', 'decision_age_minutes', False, False),
    ('gc_m15_observed_vwap_usd', 'timeframes', 'M15', 'observed_vwap_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_poc_usd', 'timeframes', 'M15', 'observed_poc_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_q25_usd', 'timeframes', 'M15', 'observed_q25_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_median_usd', 'timeframes', 'M15', 'observed_median_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_q75_usd', 'timeframes', 'M15', 'observed_q75_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_price_levels', 'timeframes', 'M15', 'observed_price_levels', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_val_usd', 'timeframes', 'M15', 'observed_val_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_vah_usd', 'timeframes', 'M15', 'observed_vah_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_max_level_delta_contracts', 'timeframes', 'M15', 'observed_known_max_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_min_level_delta_contracts', 'timeframes', 'M15', 'observed_known_min_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_buy_known_poc_usd', 'timeframes', 'M15', 'observed_buy_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_sell_known_poc_usd', 'timeframes', 'M15', 'observed_sell_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_buy_contracts', 'timeframes', 'M15', 'observed_known_cumulative_buy_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_sell_contracts', 'timeframes', 'M15', 'observed_known_cumulative_sell_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_unknown_contracts', 'timeframes', 'M15', 'observed_known_cumulative_unknown_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_volume_contracts', 'timeframes', 'M15', 'observed_known_cumulative_volume_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_known_delta_contracts', 'timeframes', 'M15', 'observed_known_cumulative_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_unknown_fraction', 'timeframes', 'M15', 'observed_known_cumulative_unknown_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_known_cumulative_observed_minutes', 'timeframes', 'M15', 'observed_known_cumulative_observed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_structure_available', 'timeframes', 'M15', 'observed_proxy_structure_available', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_bos_up', 'timeframes', 'M15', 'observed_proxy_bos_up', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_bos_down', 'timeframes', 'M15', 'observed_proxy_bos_down', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_sweep_up_event', 'timeframes', 'M15', 'observed_proxy_sweep_up_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_sweep_down_event', 'timeframes', 'M15', 'observed_proxy_sweep_down_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bull_input_valid', 'timeframes', 'M15', 'observed_proxy_ob_bull_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bear_input_valid', 'timeframes', 'M15', 'observed_proxy_ob_bear_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_boundary_gap_minutes', 'timeframes', 'M15', 'observed_proxy_boundary_gap_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_elapsed_minutes', 'timeframes', 'M15', 'observed_proxy_elapsed_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_skipped_candles', 'timeframes', 'M15', 'observed_proxy_skipped_candles', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bull_active', 'timeframes', 'M15', 'observed_proxy_ob_bull_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bull_created', 'timeframes', 'M15', 'observed_proxy_ob_bull_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bull_first_retouch', 'timeframes', 'M15', 'observed_proxy_ob_bull_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bull_low', 'timeframes', 'M15', 'observed_proxy_ob_bull_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bull_high', 'timeframes', 'M15', 'observed_proxy_ob_bull_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bull_age_bars', 'timeframes', 'M15', 'observed_proxy_ob_bull_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bull_origin_volume_contracts', 'timeframes', 'M15', 'observed_proxy_ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bear_active', 'timeframes', 'M15', 'observed_proxy_ob_bear_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bear_created', 'timeframes', 'M15', 'observed_proxy_ob_bear_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bear_first_retouch', 'timeframes', 'M15', 'observed_proxy_ob_bear_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_m15_observed_proxy_ob_bear_low', 'timeframes', 'M15', 'observed_proxy_ob_bear_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bear_high', 'timeframes', 'M15', 'observed_proxy_ob_bear_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bear_age_bars', 'timeframes', 'M15', 'observed_proxy_ob_bear_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_proxy_ob_bear_origin_volume_contracts', 'timeframes', 'M15', 'observed_proxy_ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_vwap_usd', 'timeframes', 'M15', 'observed_profile_rolling15_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_poc_usd', 'timeframes', 'M15', 'observed_profile_rolling15_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_val_usd', 'timeframes', 'M15', 'observed_profile_rolling15_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_vah_usd', 'timeframes', 'M15', 'observed_profile_rolling15_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_volume_contracts', 'timeframes', 'M15', 'observed_profile_rolling15_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_valid', 'timeframes', 'M15', 'observed_profile_rolling15_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_vwap_usd', 'timeframes', 'M15', 'observed_profile_rolling60_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_poc_usd', 'timeframes', 'M15', 'observed_profile_rolling60_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_val_usd', 'timeframes', 'M15', 'observed_profile_rolling60_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_vah_usd', 'timeframes', 'M15', 'observed_profile_rolling60_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_volume_contracts', 'timeframes', 'M15', 'observed_profile_rolling60_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_valid', 'timeframes', 'M15', 'observed_profile_rolling60_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_vwap_usd', 'timeframes', 'M15', 'observed_profile_anchored_segment_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_poc_usd', 'timeframes', 'M15', 'observed_profile_anchored_segment_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_val_usd', 'timeframes', 'M15', 'observed_profile_anchored_segment_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_vah_usd', 'timeframes', 'M15', 'observed_profile_anchored_segment_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_volume_contracts', 'timeframes', 'M15', 'observed_profile_anchored_segment_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_valid', 'timeframes', 'M15', 'observed_profile_anchored_segment_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_observed_vwap_usd', 'timeframes', 'M15', 'observed_profile_session_observed_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_observed_poc_usd', 'timeframes', 'M15', 'observed_profile_session_observed_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_observed_val_usd', 'timeframes', 'M15', 'observed_profile_session_observed_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_observed_vah_usd', 'timeframes', 'M15', 'observed_profile_session_observed_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_observed_volume_contracts', 'timeframes', 'M15', 'observed_profile_session_observed_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_observed_valid', 'timeframes', 'M15', 'observed_profile_session_observed_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_complete_valid', 'timeframes', 'M15', 'observed_profile_session_complete_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_accepted_minutes', 'timeframes', 'M15', 'observed_profile_session_accepted_minutes', 'smc_liquidity_encoder', 'observed_profile_session_observed_valid', 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_session_expected_minutes', 'timeframes', 'M15', 'observed_profile_session_expected_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_vwap_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_vwap_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_poc_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_poc_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_val_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_val_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_vah_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling15_vah_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling15_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_vwap_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_vwap_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_poc_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_poc_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_val_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_val_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_vah_distance_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_rolling60_vah_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_rolling60_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_vwap_distance_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_poc_distance_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_poc_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_val_distance_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_val_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_vah_distance_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_anchored_segment_vah_prior_level_response_ticks', 'timeframes', 'M15', 'observed_profile_anchored_segment_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_source_coverage_fraction', 'timeframes', 'M15', 'observed_profile_source_coverage_fraction', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_m15_observed_profile_snapshot_age_minutes', 'timeframes', 'M15', 'observed_profile_snapshot_age_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', 'decision_age_minutes', False, False),
    ('gc_m15_observed_book_ofi_contracts', 'timeframes', 'M15', 'observed_book_ofi_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_bid_refill_contracts', 'timeframes', 'M15', 'observed_book_bid_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_ask_refill_contracts', 'timeframes', 'M15', 'observed_book_ask_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_bid_depletion_contracts', 'timeframes', 'M15', 'observed_book_bid_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_ask_depletion_contracts', 'timeframes', 'M15', 'observed_book_ask_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_quote_updates', 'timeframes', 'M15', 'observed_book_quote_updates', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_flow_accepted_minutes', 'timeframes', 'M15', 'observed_book_flow_accepted_minutes', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_flow_coverage_fraction', 'timeframes', 'M15', 'observed_book_flow_coverage_fraction', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_tw_imbalance', 'timeframes', 'M15', 'observed_book_tw_imbalance', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_tw_bid_contracts', 'timeframes', 'M15', 'observed_book_tw_bid_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_tw_ask_contracts', 'timeframes', 'M15', 'observed_book_tw_ask_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_tw_microprice_offset_ticks', 'timeframes', 'M15', 'observed_book_tw_microprice_offset_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_mid_response_ticks', 'timeframes', 'M15', 'observed_book_mid_response_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_opening_mid_tick', 'timeframes', 'M15', 'observed_book_opening_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_closing_mid_tick', 'timeframes', 'M15', 'observed_book_closing_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_accepted_minutes', 'timeframes', 'M15', 'observed_book_accepted_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_coverage_fraction', 'timeframes', 'M15', 'observed_book_coverage_fraction', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_response_span_minutes', 'timeframes', 'M15', 'observed_book_response_span_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_response_contiguous', 'timeframes', 'M15', 'observed_book_response_contiguous', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_book_tw_spread_ticks', 'timeframes', 'M15', 'observed_book_tw_spread_ticks', 'vol_compression_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_tw_bid_orders', 'timeframes', 'M15', 'observed_order_tw_bid_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_tw_ask_orders', 'timeframes', 'M15', 'observed_order_tw_ask_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_tw_order_count_imbalance', 'timeframes', 'M15', 'observed_order_tw_order_count_imbalance', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_tw_bid_contracts_per_order', 'timeframes', 'M15', 'observed_order_tw_bid_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_tw_ask_contracts_per_order', 'timeframes', 'M15', 'observed_order_tw_ask_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_accepted_minutes', 'timeframes', 'M15', 'observed_order_accepted_minutes', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_order_coverage_fraction', 'timeframes', 'M15', 'observed_order_coverage_fraction', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_state_min_ticks', 'timeframes', 'M15', 'observed_event_spread_state_min_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_state_max_ticks', 'timeframes', 'M15', 'observed_event_spread_state_max_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_change_count', 'timeframes', 'M15', 'observed_event_spread_change_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_expansion_count', 'timeframes', 'M15', 'observed_event_spread_expansion_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_contraction_count', 'timeframes', 'M15', 'observed_event_spread_contraction_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_expansion_sum_ticks', 'timeframes', 'M15', 'observed_event_spread_expansion_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_contraction_sum_ticks', 'timeframes', 'M15', 'observed_event_spread_contraction_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_max_expansion_ticks', 'timeframes', 'M15', 'observed_event_spread_max_expansion_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_spread_max_contraction_ticks', 'timeframes', 'M15', 'observed_event_spread_max_contraction_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_qualified_final_event_count', 'timeframes', 'M15', 'observed_event_qualified_final_event_count', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_qualified_events_per_observed_second', 'timeframes', 'M15', 'observed_event_qualified_events_per_observed_second', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_accepted_minutes', 'timeframes', 'M15', 'observed_event_accepted_minutes', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_coverage_fraction', 'timeframes', 'M15', 'observed_event_coverage_fraction', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_interval_count', 'timeframes', 'M15', 'observed_event_receive_interval_count', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_interval_min_ns', 'timeframes', 'M15', 'observed_event_receive_interval_min_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_interval_max_ns', 'timeframes', 'M15', 'observed_event_receive_interval_max_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_interval_mean_ns', 'timeframes', 'M15', 'observed_event_receive_interval_mean_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_send_to_capture_count', 'timeframes', 'M15', 'observed_event_send_to_capture_count', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_send_to_capture_min_ns', 'timeframes', 'M15', 'observed_event_send_to_capture_min_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_send_to_capture_max_ns', 'timeframes', 'M15', 'observed_event_send_to_capture_max_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_send_to_capture_mean_ns', 'timeframes', 'M15', 'observed_event_send_to_capture_mean_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_minus_event_count', 'timeframes', 'M15', 'observed_event_receive_minus_event_count', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_minus_event_min_ns', 'timeframes', 'M15', 'observed_event_receive_minus_event_min_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_minus_event_max_ns', 'timeframes', 'M15', 'observed_event_receive_minus_event_max_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_receive_minus_event_mean_ns', 'timeframes', 'M15', 'observed_event_receive_minus_event_mean_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_matching_clock_count', 'timeframes', 'M15', 'observed_event_matching_clock_count', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_matching_clock_min_ns', 'timeframes', 'M15', 'observed_event_matching_clock_min_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_matching_clock_max_ns', 'timeframes', 'M15', 'observed_event_matching_clock_max_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_matching_clock_mean_ns', 'timeframes', 'M15', 'observed_event_matching_clock_mean_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_ts_in_delta_clamped_low_count', 'timeframes', 'M15', 'observed_event_ts_in_delta_clamped_low_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_ts_in_delta_clamped_high_count', 'timeframes', 'M15', 'observed_event_ts_in_delta_clamped_high_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_undefined_event_clock_count', 'timeframes', 'M15', 'observed_event_undefined_event_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_negative_send_to_capture_count', 'timeframes', 'M15', 'observed_event_negative_send_to_capture_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_event_negative_matching_clock_count', 'timeframes', 'M15', 'observed_event_negative_matching_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_valid', 'timeframes', 'M15', 'observed_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_contract_valid', 'timeframes', 'M15', 'observed_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_signed_complete', 'timeframes', 'M15', 'observed_signed_complete', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_book_contract_valid', 'timeframes', 'M15', 'observed_book_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_book_flow_valid', 'timeframes', 'M15', 'observed_book_flow_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_book_valid', 'timeframes', 'M15', 'observed_book_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_order_valid', 'timeframes', 'M15', 'observed_order_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_event_valid', 'timeframes', 'M15', 'observed_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_event_receive_interval_valid', 'timeframes', 'M15', 'observed_event_receive_interval_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_event_send_to_capture_valid', 'timeframes', 'M15', 'observed_event_send_to_capture_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_event_receive_minus_event_valid', 'timeframes', 'M15', 'observed_event_receive_minus_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_event_matching_clock_valid', 'timeframes', 'M15', 'observed_event_matching_clock_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_buy_trade_size_valid', 'timeframes', 'M15', 'observed_buy_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_sell_trade_size_valid', 'timeframes', 'M15', 'observed_sell_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m15_observed_unknown_trade_size_valid', 'timeframes', 'M15', 'observed_unknown_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_volume', 'timeframes', 'H1', 'observed_volume', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_buy_known', 'timeframes', 'H1', 'observed_buy_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_sell_known', 'timeframes', 'H1', 'observed_sell_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_unknown', 'timeframes', 'H1', 'observed_unknown', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_trades', 'timeframes', 'H1', 'observed_trades', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_avg_executed_trade_contracts', 'timeframes', 'H1', 'observed_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_delta_contracts', 'timeframes', 'H1', 'observed_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_aggressor_fraction', 'timeframes', 'H1', 'observed_known_aggressor_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_accepted_minutes', 'timeframes', 'H1', 'observed_accepted_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_signed_minutes', 'timeframes', 'H1', 'observed_signed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_coverage_fraction', 'timeframes', 'H1', 'observed_coverage_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_signed_minute_fraction', 'timeframes', 'H1', 'observed_signed_minute_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_buy_trade_records', 'timeframes', 'H1', 'observed_buy_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_sell_trade_records', 'timeframes', 'H1', 'observed_sell_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_unknown_trade_records', 'timeframes', 'H1', 'observed_unknown_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_executed_trade_size_std_contracts', 'timeframes', 'H1', 'observed_executed_trade_size_std_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_executed_trade_size_min_contracts', 'timeframes', 'H1', 'observed_executed_trade_size_min_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_executed_trade_size_max_contracts', 'timeframes', 'H1', 'observed_executed_trade_size_max_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_buy_avg_executed_trade_contracts', 'timeframes', 'H1', 'observed_buy_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_sell_avg_executed_trade_contracts', 'timeframes', 'H1', 'observed_sell_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_unknown_avg_executed_trade_contracts', 'timeframes', 'H1', 'observed_unknown_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_unknown_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_open_usd', 'timeframes', 'H1', 'observed_open_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_high_usd', 'timeframes', 'H1', 'observed_high_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_low_usd', 'timeframes', 'H1', 'observed_low_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_close_usd', 'timeframes', 'H1', 'observed_close_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_spot_basis_bps', 'timeframes', 'H1', 'observed_spot_basis_bps', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', None, False, False),
    ('gc_h1_observed_spot_basis_age_minutes', 'timeframes', 'H1', 'observed_spot_basis_age_minutes', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', 'decision_age_minutes', False, False),
    ('gc_h1_observed_vwap_usd', 'timeframes', 'H1', 'observed_vwap_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_poc_usd', 'timeframes', 'H1', 'observed_poc_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_q25_usd', 'timeframes', 'H1', 'observed_q25_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_median_usd', 'timeframes', 'H1', 'observed_median_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_q75_usd', 'timeframes', 'H1', 'observed_q75_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_price_levels', 'timeframes', 'H1', 'observed_price_levels', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_val_usd', 'timeframes', 'H1', 'observed_val_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_vah_usd', 'timeframes', 'H1', 'observed_vah_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_max_level_delta_contracts', 'timeframes', 'H1', 'observed_known_max_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_min_level_delta_contracts', 'timeframes', 'H1', 'observed_known_min_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_buy_known_poc_usd', 'timeframes', 'H1', 'observed_buy_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_sell_known_poc_usd', 'timeframes', 'H1', 'observed_sell_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_buy_contracts', 'timeframes', 'H1', 'observed_known_cumulative_buy_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_sell_contracts', 'timeframes', 'H1', 'observed_known_cumulative_sell_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_unknown_contracts', 'timeframes', 'H1', 'observed_known_cumulative_unknown_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_volume_contracts', 'timeframes', 'H1', 'observed_known_cumulative_volume_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_known_delta_contracts', 'timeframes', 'H1', 'observed_known_cumulative_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_unknown_fraction', 'timeframes', 'H1', 'observed_known_cumulative_unknown_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_known_cumulative_observed_minutes', 'timeframes', 'H1', 'observed_known_cumulative_observed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_structure_available', 'timeframes', 'H1', 'observed_proxy_structure_available', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_bos_up', 'timeframes', 'H1', 'observed_proxy_bos_up', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_bos_down', 'timeframes', 'H1', 'observed_proxy_bos_down', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_sweep_up_event', 'timeframes', 'H1', 'observed_proxy_sweep_up_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_sweep_down_event', 'timeframes', 'H1', 'observed_proxy_sweep_down_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bull_input_valid', 'timeframes', 'H1', 'observed_proxy_ob_bull_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bear_input_valid', 'timeframes', 'H1', 'observed_proxy_ob_bear_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_boundary_gap_minutes', 'timeframes', 'H1', 'observed_proxy_boundary_gap_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_elapsed_minutes', 'timeframes', 'H1', 'observed_proxy_elapsed_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_skipped_candles', 'timeframes', 'H1', 'observed_proxy_skipped_candles', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bull_active', 'timeframes', 'H1', 'observed_proxy_ob_bull_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bull_created', 'timeframes', 'H1', 'observed_proxy_ob_bull_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bull_first_retouch', 'timeframes', 'H1', 'observed_proxy_ob_bull_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bull_low', 'timeframes', 'H1', 'observed_proxy_ob_bull_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bull_high', 'timeframes', 'H1', 'observed_proxy_ob_bull_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bull_age_bars', 'timeframes', 'H1', 'observed_proxy_ob_bull_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bull_origin_volume_contracts', 'timeframes', 'H1', 'observed_proxy_ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bear_active', 'timeframes', 'H1', 'observed_proxy_ob_bear_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bear_created', 'timeframes', 'H1', 'observed_proxy_ob_bear_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bear_first_retouch', 'timeframes', 'H1', 'observed_proxy_ob_bear_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_h1_observed_proxy_ob_bear_low', 'timeframes', 'H1', 'observed_proxy_ob_bear_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bear_high', 'timeframes', 'H1', 'observed_proxy_ob_bear_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bear_age_bars', 'timeframes', 'H1', 'observed_proxy_ob_bear_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_proxy_ob_bear_origin_volume_contracts', 'timeframes', 'H1', 'observed_proxy_ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_vwap_usd', 'timeframes', 'H1', 'observed_profile_rolling15_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_poc_usd', 'timeframes', 'H1', 'observed_profile_rolling15_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_val_usd', 'timeframes', 'H1', 'observed_profile_rolling15_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_vah_usd', 'timeframes', 'H1', 'observed_profile_rolling15_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_volume_contracts', 'timeframes', 'H1', 'observed_profile_rolling15_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_valid', 'timeframes', 'H1', 'observed_profile_rolling15_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_vwap_usd', 'timeframes', 'H1', 'observed_profile_rolling60_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_poc_usd', 'timeframes', 'H1', 'observed_profile_rolling60_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_val_usd', 'timeframes', 'H1', 'observed_profile_rolling60_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_vah_usd', 'timeframes', 'H1', 'observed_profile_rolling60_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_volume_contracts', 'timeframes', 'H1', 'observed_profile_rolling60_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_valid', 'timeframes', 'H1', 'observed_profile_rolling60_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_vwap_usd', 'timeframes', 'H1', 'observed_profile_anchored_segment_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_poc_usd', 'timeframes', 'H1', 'observed_profile_anchored_segment_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_val_usd', 'timeframes', 'H1', 'observed_profile_anchored_segment_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_vah_usd', 'timeframes', 'H1', 'observed_profile_anchored_segment_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_volume_contracts', 'timeframes', 'H1', 'observed_profile_anchored_segment_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_valid', 'timeframes', 'H1', 'observed_profile_anchored_segment_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_observed_vwap_usd', 'timeframes', 'H1', 'observed_profile_session_observed_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_observed_poc_usd', 'timeframes', 'H1', 'observed_profile_session_observed_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_observed_val_usd', 'timeframes', 'H1', 'observed_profile_session_observed_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_observed_vah_usd', 'timeframes', 'H1', 'observed_profile_session_observed_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_observed_volume_contracts', 'timeframes', 'H1', 'observed_profile_session_observed_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_observed_valid', 'timeframes', 'H1', 'observed_profile_session_observed_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_complete_valid', 'timeframes', 'H1', 'observed_profile_session_complete_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_accepted_minutes', 'timeframes', 'H1', 'observed_profile_session_accepted_minutes', 'smc_liquidity_encoder', 'observed_profile_session_observed_valid', 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_session_expected_minutes', 'timeframes', 'H1', 'observed_profile_session_expected_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_vwap_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_vwap_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_poc_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_poc_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_val_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_val_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_vah_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling15_vah_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling15_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_vwap_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_vwap_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_poc_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_poc_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_val_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_val_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_vah_distance_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_rolling60_vah_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_rolling60_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_vwap_distance_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_poc_distance_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_poc_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_val_distance_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_val_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_vah_distance_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_anchored_segment_vah_prior_level_response_ticks', 'timeframes', 'H1', 'observed_profile_anchored_segment_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_source_coverage_fraction', 'timeframes', 'H1', 'observed_profile_source_coverage_fraction', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h1_observed_profile_snapshot_age_minutes', 'timeframes', 'H1', 'observed_profile_snapshot_age_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', 'decision_age_minutes', False, False),
    ('gc_h1_observed_book_ofi_contracts', 'timeframes', 'H1', 'observed_book_ofi_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_bid_refill_contracts', 'timeframes', 'H1', 'observed_book_bid_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_ask_refill_contracts', 'timeframes', 'H1', 'observed_book_ask_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_bid_depletion_contracts', 'timeframes', 'H1', 'observed_book_bid_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_ask_depletion_contracts', 'timeframes', 'H1', 'observed_book_ask_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_quote_updates', 'timeframes', 'H1', 'observed_book_quote_updates', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_flow_accepted_minutes', 'timeframes', 'H1', 'observed_book_flow_accepted_minutes', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_flow_coverage_fraction', 'timeframes', 'H1', 'observed_book_flow_coverage_fraction', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_tw_imbalance', 'timeframes', 'H1', 'observed_book_tw_imbalance', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_tw_bid_contracts', 'timeframes', 'H1', 'observed_book_tw_bid_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_tw_ask_contracts', 'timeframes', 'H1', 'observed_book_tw_ask_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_tw_microprice_offset_ticks', 'timeframes', 'H1', 'observed_book_tw_microprice_offset_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_mid_response_ticks', 'timeframes', 'H1', 'observed_book_mid_response_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_opening_mid_tick', 'timeframes', 'H1', 'observed_book_opening_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_closing_mid_tick', 'timeframes', 'H1', 'observed_book_closing_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_accepted_minutes', 'timeframes', 'H1', 'observed_book_accepted_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_coverage_fraction', 'timeframes', 'H1', 'observed_book_coverage_fraction', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_response_span_minutes', 'timeframes', 'H1', 'observed_book_response_span_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_response_contiguous', 'timeframes', 'H1', 'observed_book_response_contiguous', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_book_tw_spread_ticks', 'timeframes', 'H1', 'observed_book_tw_spread_ticks', 'vol_compression_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_tw_bid_orders', 'timeframes', 'H1', 'observed_order_tw_bid_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_tw_ask_orders', 'timeframes', 'H1', 'observed_order_tw_ask_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_tw_order_count_imbalance', 'timeframes', 'H1', 'observed_order_tw_order_count_imbalance', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_tw_bid_contracts_per_order', 'timeframes', 'H1', 'observed_order_tw_bid_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_tw_ask_contracts_per_order', 'timeframes', 'H1', 'observed_order_tw_ask_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_accepted_minutes', 'timeframes', 'H1', 'observed_order_accepted_minutes', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_order_coverage_fraction', 'timeframes', 'H1', 'observed_order_coverage_fraction', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_state_min_ticks', 'timeframes', 'H1', 'observed_event_spread_state_min_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_state_max_ticks', 'timeframes', 'H1', 'observed_event_spread_state_max_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_change_count', 'timeframes', 'H1', 'observed_event_spread_change_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_expansion_count', 'timeframes', 'H1', 'observed_event_spread_expansion_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_contraction_count', 'timeframes', 'H1', 'observed_event_spread_contraction_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_expansion_sum_ticks', 'timeframes', 'H1', 'observed_event_spread_expansion_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_contraction_sum_ticks', 'timeframes', 'H1', 'observed_event_spread_contraction_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_max_expansion_ticks', 'timeframes', 'H1', 'observed_event_spread_max_expansion_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_spread_max_contraction_ticks', 'timeframes', 'H1', 'observed_event_spread_max_contraction_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_qualified_final_event_count', 'timeframes', 'H1', 'observed_event_qualified_final_event_count', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_qualified_events_per_observed_second', 'timeframes', 'H1', 'observed_event_qualified_events_per_observed_second', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_accepted_minutes', 'timeframes', 'H1', 'observed_event_accepted_minutes', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_coverage_fraction', 'timeframes', 'H1', 'observed_event_coverage_fraction', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_interval_count', 'timeframes', 'H1', 'observed_event_receive_interval_count', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_interval_min_ns', 'timeframes', 'H1', 'observed_event_receive_interval_min_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_interval_max_ns', 'timeframes', 'H1', 'observed_event_receive_interval_max_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_interval_mean_ns', 'timeframes', 'H1', 'observed_event_receive_interval_mean_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_send_to_capture_count', 'timeframes', 'H1', 'observed_event_send_to_capture_count', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_send_to_capture_min_ns', 'timeframes', 'H1', 'observed_event_send_to_capture_min_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_send_to_capture_max_ns', 'timeframes', 'H1', 'observed_event_send_to_capture_max_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_send_to_capture_mean_ns', 'timeframes', 'H1', 'observed_event_send_to_capture_mean_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_minus_event_count', 'timeframes', 'H1', 'observed_event_receive_minus_event_count', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_minus_event_min_ns', 'timeframes', 'H1', 'observed_event_receive_minus_event_min_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_minus_event_max_ns', 'timeframes', 'H1', 'observed_event_receive_minus_event_max_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_receive_minus_event_mean_ns', 'timeframes', 'H1', 'observed_event_receive_minus_event_mean_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_matching_clock_count', 'timeframes', 'H1', 'observed_event_matching_clock_count', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_matching_clock_min_ns', 'timeframes', 'H1', 'observed_event_matching_clock_min_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_matching_clock_max_ns', 'timeframes', 'H1', 'observed_event_matching_clock_max_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_matching_clock_mean_ns', 'timeframes', 'H1', 'observed_event_matching_clock_mean_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_ts_in_delta_clamped_low_count', 'timeframes', 'H1', 'observed_event_ts_in_delta_clamped_low_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_ts_in_delta_clamped_high_count', 'timeframes', 'H1', 'observed_event_ts_in_delta_clamped_high_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_undefined_event_clock_count', 'timeframes', 'H1', 'observed_event_undefined_event_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_negative_send_to_capture_count', 'timeframes', 'H1', 'observed_event_negative_send_to_capture_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_event_negative_matching_clock_count', 'timeframes', 'H1', 'observed_event_negative_matching_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_valid', 'timeframes', 'H1', 'observed_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_contract_valid', 'timeframes', 'H1', 'observed_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_signed_complete', 'timeframes', 'H1', 'observed_signed_complete', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_book_contract_valid', 'timeframes', 'H1', 'observed_book_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_book_flow_valid', 'timeframes', 'H1', 'observed_book_flow_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_book_valid', 'timeframes', 'H1', 'observed_book_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_order_valid', 'timeframes', 'H1', 'observed_order_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_event_valid', 'timeframes', 'H1', 'observed_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_event_receive_interval_valid', 'timeframes', 'H1', 'observed_event_receive_interval_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_event_send_to_capture_valid', 'timeframes', 'H1', 'observed_event_send_to_capture_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_event_receive_minus_event_valid', 'timeframes', 'H1', 'observed_event_receive_minus_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_event_matching_clock_valid', 'timeframes', 'H1', 'observed_event_matching_clock_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_buy_trade_size_valid', 'timeframes', 'H1', 'observed_buy_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_sell_trade_size_valid', 'timeframes', 'H1', 'observed_sell_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h1_observed_unknown_trade_size_valid', 'timeframes', 'H1', 'observed_unknown_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_volume', 'timeframes', 'H4', 'observed_volume', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_buy_known', 'timeframes', 'H4', 'observed_buy_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_sell_known', 'timeframes', 'H4', 'observed_sell_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_unknown', 'timeframes', 'H4', 'observed_unknown', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_trades', 'timeframes', 'H4', 'observed_trades', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_avg_executed_trade_contracts', 'timeframes', 'H4', 'observed_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_delta_contracts', 'timeframes', 'H4', 'observed_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_aggressor_fraction', 'timeframes', 'H4', 'observed_known_aggressor_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_accepted_minutes', 'timeframes', 'H4', 'observed_accepted_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_signed_minutes', 'timeframes', 'H4', 'observed_signed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_coverage_fraction', 'timeframes', 'H4', 'observed_coverage_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_signed_minute_fraction', 'timeframes', 'H4', 'observed_signed_minute_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_buy_trade_records', 'timeframes', 'H4', 'observed_buy_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_sell_trade_records', 'timeframes', 'H4', 'observed_sell_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_unknown_trade_records', 'timeframes', 'H4', 'observed_unknown_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_executed_trade_size_std_contracts', 'timeframes', 'H4', 'observed_executed_trade_size_std_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_executed_trade_size_min_contracts', 'timeframes', 'H4', 'observed_executed_trade_size_min_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_executed_trade_size_max_contracts', 'timeframes', 'H4', 'observed_executed_trade_size_max_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_buy_avg_executed_trade_contracts', 'timeframes', 'H4', 'observed_buy_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_sell_avg_executed_trade_contracts', 'timeframes', 'H4', 'observed_sell_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_unknown_avg_executed_trade_contracts', 'timeframes', 'H4', 'observed_unknown_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_unknown_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_open_usd', 'timeframes', 'H4', 'observed_open_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_high_usd', 'timeframes', 'H4', 'observed_high_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_low_usd', 'timeframes', 'H4', 'observed_low_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_close_usd', 'timeframes', 'H4', 'observed_close_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_spot_basis_bps', 'timeframes', 'H4', 'observed_spot_basis_bps', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', None, False, False),
    ('gc_h4_observed_spot_basis_age_minutes', 'timeframes', 'H4', 'observed_spot_basis_age_minutes', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', 'decision_age_minutes', False, False),
    ('gc_h4_observed_vwap_usd', 'timeframes', 'H4', 'observed_vwap_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_poc_usd', 'timeframes', 'H4', 'observed_poc_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_q25_usd', 'timeframes', 'H4', 'observed_q25_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_median_usd', 'timeframes', 'H4', 'observed_median_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_q75_usd', 'timeframes', 'H4', 'observed_q75_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_price_levels', 'timeframes', 'H4', 'observed_price_levels', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_val_usd', 'timeframes', 'H4', 'observed_val_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_vah_usd', 'timeframes', 'H4', 'observed_vah_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_max_level_delta_contracts', 'timeframes', 'H4', 'observed_known_max_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_min_level_delta_contracts', 'timeframes', 'H4', 'observed_known_min_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_buy_known_poc_usd', 'timeframes', 'H4', 'observed_buy_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_sell_known_poc_usd', 'timeframes', 'H4', 'observed_sell_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_buy_contracts', 'timeframes', 'H4', 'observed_known_cumulative_buy_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_sell_contracts', 'timeframes', 'H4', 'observed_known_cumulative_sell_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_unknown_contracts', 'timeframes', 'H4', 'observed_known_cumulative_unknown_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_volume_contracts', 'timeframes', 'H4', 'observed_known_cumulative_volume_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_known_delta_contracts', 'timeframes', 'H4', 'observed_known_cumulative_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_unknown_fraction', 'timeframes', 'H4', 'observed_known_cumulative_unknown_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_known_cumulative_observed_minutes', 'timeframes', 'H4', 'observed_known_cumulative_observed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_structure_available', 'timeframes', 'H4', 'observed_proxy_structure_available', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_bos_up', 'timeframes', 'H4', 'observed_proxy_bos_up', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_bos_down', 'timeframes', 'H4', 'observed_proxy_bos_down', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_sweep_up_event', 'timeframes', 'H4', 'observed_proxy_sweep_up_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_sweep_down_event', 'timeframes', 'H4', 'observed_proxy_sweep_down_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bull_input_valid', 'timeframes', 'H4', 'observed_proxy_ob_bull_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bear_input_valid', 'timeframes', 'H4', 'observed_proxy_ob_bear_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_boundary_gap_minutes', 'timeframes', 'H4', 'observed_proxy_boundary_gap_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_elapsed_minutes', 'timeframes', 'H4', 'observed_proxy_elapsed_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_skipped_candles', 'timeframes', 'H4', 'observed_proxy_skipped_candles', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bull_active', 'timeframes', 'H4', 'observed_proxy_ob_bull_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bull_created', 'timeframes', 'H4', 'observed_proxy_ob_bull_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bull_first_retouch', 'timeframes', 'H4', 'observed_proxy_ob_bull_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bull_low', 'timeframes', 'H4', 'observed_proxy_ob_bull_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bull_high', 'timeframes', 'H4', 'observed_proxy_ob_bull_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bull_age_bars', 'timeframes', 'H4', 'observed_proxy_ob_bull_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bull_origin_volume_contracts', 'timeframes', 'H4', 'observed_proxy_ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bear_active', 'timeframes', 'H4', 'observed_proxy_ob_bear_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bear_created', 'timeframes', 'H4', 'observed_proxy_ob_bear_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bear_first_retouch', 'timeframes', 'H4', 'observed_proxy_ob_bear_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_h4_observed_proxy_ob_bear_low', 'timeframes', 'H4', 'observed_proxy_ob_bear_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bear_high', 'timeframes', 'H4', 'observed_proxy_ob_bear_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bear_age_bars', 'timeframes', 'H4', 'observed_proxy_ob_bear_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_proxy_ob_bear_origin_volume_contracts', 'timeframes', 'H4', 'observed_proxy_ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_vwap_usd', 'timeframes', 'H4', 'observed_profile_rolling15_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_poc_usd', 'timeframes', 'H4', 'observed_profile_rolling15_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_val_usd', 'timeframes', 'H4', 'observed_profile_rolling15_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_vah_usd', 'timeframes', 'H4', 'observed_profile_rolling15_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_volume_contracts', 'timeframes', 'H4', 'observed_profile_rolling15_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_valid', 'timeframes', 'H4', 'observed_profile_rolling15_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_vwap_usd', 'timeframes', 'H4', 'observed_profile_rolling60_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_poc_usd', 'timeframes', 'H4', 'observed_profile_rolling60_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_val_usd', 'timeframes', 'H4', 'observed_profile_rolling60_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_vah_usd', 'timeframes', 'H4', 'observed_profile_rolling60_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_volume_contracts', 'timeframes', 'H4', 'observed_profile_rolling60_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_valid', 'timeframes', 'H4', 'observed_profile_rolling60_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_vwap_usd', 'timeframes', 'H4', 'observed_profile_anchored_segment_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_poc_usd', 'timeframes', 'H4', 'observed_profile_anchored_segment_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_val_usd', 'timeframes', 'H4', 'observed_profile_anchored_segment_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_vah_usd', 'timeframes', 'H4', 'observed_profile_anchored_segment_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_volume_contracts', 'timeframes', 'H4', 'observed_profile_anchored_segment_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_valid', 'timeframes', 'H4', 'observed_profile_anchored_segment_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_observed_vwap_usd', 'timeframes', 'H4', 'observed_profile_session_observed_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_observed_poc_usd', 'timeframes', 'H4', 'observed_profile_session_observed_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_observed_val_usd', 'timeframes', 'H4', 'observed_profile_session_observed_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_observed_vah_usd', 'timeframes', 'H4', 'observed_profile_session_observed_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_observed_volume_contracts', 'timeframes', 'H4', 'observed_profile_session_observed_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_observed_valid', 'timeframes', 'H4', 'observed_profile_session_observed_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_complete_valid', 'timeframes', 'H4', 'observed_profile_session_complete_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_accepted_minutes', 'timeframes', 'H4', 'observed_profile_session_accepted_minutes', 'smc_liquidity_encoder', 'observed_profile_session_observed_valid', 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_session_expected_minutes', 'timeframes', 'H4', 'observed_profile_session_expected_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_vwap_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_vwap_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_poc_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_poc_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_val_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_val_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_vah_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling15_vah_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling15_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_vwap_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_vwap_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_poc_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_poc_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_val_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_val_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_vah_distance_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_rolling60_vah_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_rolling60_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_vwap_distance_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_poc_distance_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_poc_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_val_distance_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_val_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_vah_distance_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_anchored_segment_vah_prior_level_response_ticks', 'timeframes', 'H4', 'observed_profile_anchored_segment_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_source_coverage_fraction', 'timeframes', 'H4', 'observed_profile_source_coverage_fraction', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_h4_observed_profile_snapshot_age_minutes', 'timeframes', 'H4', 'observed_profile_snapshot_age_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', 'decision_age_minutes', False, False),
    ('gc_h4_observed_book_ofi_contracts', 'timeframes', 'H4', 'observed_book_ofi_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_bid_refill_contracts', 'timeframes', 'H4', 'observed_book_bid_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_ask_refill_contracts', 'timeframes', 'H4', 'observed_book_ask_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_bid_depletion_contracts', 'timeframes', 'H4', 'observed_book_bid_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_ask_depletion_contracts', 'timeframes', 'H4', 'observed_book_ask_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_quote_updates', 'timeframes', 'H4', 'observed_book_quote_updates', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_flow_accepted_minutes', 'timeframes', 'H4', 'observed_book_flow_accepted_minutes', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_flow_coverage_fraction', 'timeframes', 'H4', 'observed_book_flow_coverage_fraction', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_tw_imbalance', 'timeframes', 'H4', 'observed_book_tw_imbalance', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_tw_bid_contracts', 'timeframes', 'H4', 'observed_book_tw_bid_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_tw_ask_contracts', 'timeframes', 'H4', 'observed_book_tw_ask_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_tw_microprice_offset_ticks', 'timeframes', 'H4', 'observed_book_tw_microprice_offset_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_mid_response_ticks', 'timeframes', 'H4', 'observed_book_mid_response_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_opening_mid_tick', 'timeframes', 'H4', 'observed_book_opening_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_closing_mid_tick', 'timeframes', 'H4', 'observed_book_closing_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_accepted_minutes', 'timeframes', 'H4', 'observed_book_accepted_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_coverage_fraction', 'timeframes', 'H4', 'observed_book_coverage_fraction', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_response_span_minutes', 'timeframes', 'H4', 'observed_book_response_span_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_response_contiguous', 'timeframes', 'H4', 'observed_book_response_contiguous', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_book_tw_spread_ticks', 'timeframes', 'H4', 'observed_book_tw_spread_ticks', 'vol_compression_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_tw_bid_orders', 'timeframes', 'H4', 'observed_order_tw_bid_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_tw_ask_orders', 'timeframes', 'H4', 'observed_order_tw_ask_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_tw_order_count_imbalance', 'timeframes', 'H4', 'observed_order_tw_order_count_imbalance', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_tw_bid_contracts_per_order', 'timeframes', 'H4', 'observed_order_tw_bid_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_tw_ask_contracts_per_order', 'timeframes', 'H4', 'observed_order_tw_ask_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_accepted_minutes', 'timeframes', 'H4', 'observed_order_accepted_minutes', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_order_coverage_fraction', 'timeframes', 'H4', 'observed_order_coverage_fraction', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_state_min_ticks', 'timeframes', 'H4', 'observed_event_spread_state_min_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_state_max_ticks', 'timeframes', 'H4', 'observed_event_spread_state_max_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_change_count', 'timeframes', 'H4', 'observed_event_spread_change_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_expansion_count', 'timeframes', 'H4', 'observed_event_spread_expansion_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_contraction_count', 'timeframes', 'H4', 'observed_event_spread_contraction_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_expansion_sum_ticks', 'timeframes', 'H4', 'observed_event_spread_expansion_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_contraction_sum_ticks', 'timeframes', 'H4', 'observed_event_spread_contraction_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_max_expansion_ticks', 'timeframes', 'H4', 'observed_event_spread_max_expansion_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_spread_max_contraction_ticks', 'timeframes', 'H4', 'observed_event_spread_max_contraction_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_qualified_final_event_count', 'timeframes', 'H4', 'observed_event_qualified_final_event_count', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_qualified_events_per_observed_second', 'timeframes', 'H4', 'observed_event_qualified_events_per_observed_second', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_accepted_minutes', 'timeframes', 'H4', 'observed_event_accepted_minutes', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_coverage_fraction', 'timeframes', 'H4', 'observed_event_coverage_fraction', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_interval_count', 'timeframes', 'H4', 'observed_event_receive_interval_count', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_interval_min_ns', 'timeframes', 'H4', 'observed_event_receive_interval_min_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_interval_max_ns', 'timeframes', 'H4', 'observed_event_receive_interval_max_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_interval_mean_ns', 'timeframes', 'H4', 'observed_event_receive_interval_mean_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_send_to_capture_count', 'timeframes', 'H4', 'observed_event_send_to_capture_count', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_send_to_capture_min_ns', 'timeframes', 'H4', 'observed_event_send_to_capture_min_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_send_to_capture_max_ns', 'timeframes', 'H4', 'observed_event_send_to_capture_max_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_send_to_capture_mean_ns', 'timeframes', 'H4', 'observed_event_send_to_capture_mean_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_minus_event_count', 'timeframes', 'H4', 'observed_event_receive_minus_event_count', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_minus_event_min_ns', 'timeframes', 'H4', 'observed_event_receive_minus_event_min_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_minus_event_max_ns', 'timeframes', 'H4', 'observed_event_receive_minus_event_max_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_receive_minus_event_mean_ns', 'timeframes', 'H4', 'observed_event_receive_minus_event_mean_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_matching_clock_count', 'timeframes', 'H4', 'observed_event_matching_clock_count', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_matching_clock_min_ns', 'timeframes', 'H4', 'observed_event_matching_clock_min_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_matching_clock_max_ns', 'timeframes', 'H4', 'observed_event_matching_clock_max_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_matching_clock_mean_ns', 'timeframes', 'H4', 'observed_event_matching_clock_mean_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_ts_in_delta_clamped_low_count', 'timeframes', 'H4', 'observed_event_ts_in_delta_clamped_low_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_ts_in_delta_clamped_high_count', 'timeframes', 'H4', 'observed_event_ts_in_delta_clamped_high_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_undefined_event_clock_count', 'timeframes', 'H4', 'observed_event_undefined_event_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_negative_send_to_capture_count', 'timeframes', 'H4', 'observed_event_negative_send_to_capture_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_event_negative_matching_clock_count', 'timeframes', 'H4', 'observed_event_negative_matching_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_valid', 'timeframes', 'H4', 'observed_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_contract_valid', 'timeframes', 'H4', 'observed_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_signed_complete', 'timeframes', 'H4', 'observed_signed_complete', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_book_contract_valid', 'timeframes', 'H4', 'observed_book_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_book_flow_valid', 'timeframes', 'H4', 'observed_book_flow_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_book_valid', 'timeframes', 'H4', 'observed_book_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_order_valid', 'timeframes', 'H4', 'observed_order_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_event_valid', 'timeframes', 'H4', 'observed_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_event_receive_interval_valid', 'timeframes', 'H4', 'observed_event_receive_interval_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_event_send_to_capture_valid', 'timeframes', 'H4', 'observed_event_send_to_capture_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_event_receive_minus_event_valid', 'timeframes', 'H4', 'observed_event_receive_minus_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_event_matching_clock_valid', 'timeframes', 'H4', 'observed_event_matching_clock_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_buy_trade_size_valid', 'timeframes', 'H4', 'observed_buy_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_sell_trade_size_valid', 'timeframes', 'H4', 'observed_sell_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_h4_observed_unknown_trade_size_valid', 'timeframes', 'H4', 'observed_unknown_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_volume', 'timeframes', 'D1', 'observed_volume', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_buy_known', 'timeframes', 'D1', 'observed_buy_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_sell_known', 'timeframes', 'D1', 'observed_sell_known', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_unknown', 'timeframes', 'D1', 'observed_unknown', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_trades', 'timeframes', 'D1', 'observed_trades', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_avg_executed_trade_contracts', 'timeframes', 'D1', 'observed_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_delta_contracts', 'timeframes', 'D1', 'observed_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_aggressor_fraction', 'timeframes', 'D1', 'observed_known_aggressor_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_accepted_minutes', 'timeframes', 'D1', 'observed_accepted_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_signed_minutes', 'timeframes', 'D1', 'observed_signed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_coverage_fraction', 'timeframes', 'D1', 'observed_coverage_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_signed_minute_fraction', 'timeframes', 'D1', 'observed_signed_minute_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_buy_trade_records', 'timeframes', 'D1', 'observed_buy_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_sell_trade_records', 'timeframes', 'D1', 'observed_sell_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_unknown_trade_records', 'timeframes', 'D1', 'observed_unknown_trade_records', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_executed_trade_size_std_contracts', 'timeframes', 'D1', 'observed_executed_trade_size_std_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_executed_trade_size_min_contracts', 'timeframes', 'D1', 'observed_executed_trade_size_min_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_executed_trade_size_max_contracts', 'timeframes', 'D1', 'observed_executed_trade_size_max_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_buy_avg_executed_trade_contracts', 'timeframes', 'D1', 'observed_buy_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_sell_avg_executed_trade_contracts', 'timeframes', 'D1', 'observed_sell_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_unknown_avg_executed_trade_contracts', 'timeframes', 'D1', 'observed_unknown_avg_executed_trade_contracts', 'momentum_flow_encoder', 'observed_unknown_trade_size_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_open_usd', 'timeframes', 'D1', 'observed_open_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_high_usd', 'timeframes', 'D1', 'observed_high_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_low_usd', 'timeframes', 'D1', 'observed_low_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_close_usd', 'timeframes', 'D1', 'observed_close_usd', 'price_action_candle_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_spot_basis_bps', 'timeframes', 'D1', 'observed_spot_basis_bps', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', None, False, False),
    ('gc_d1_observed_spot_basis_age_minutes', 'timeframes', 'D1', 'observed_spot_basis_age_minutes', 'momentum_flow_encoder', 'observed_spot_basis_valid', 'observed_spot_basis_source_available_ns', 'decision_age_minutes', False, False),
    ('gc_d1_observed_vwap_usd', 'timeframes', 'D1', 'observed_vwap_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_poc_usd', 'timeframes', 'D1', 'observed_poc_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_q25_usd', 'timeframes', 'D1', 'observed_q25_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_median_usd', 'timeframes', 'D1', 'observed_median_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_q75_usd', 'timeframes', 'D1', 'observed_q75_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_price_levels', 'timeframes', 'D1', 'observed_price_levels', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_val_usd', 'timeframes', 'D1', 'observed_val_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_vah_usd', 'timeframes', 'D1', 'observed_vah_usd', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_max_level_delta_contracts', 'timeframes', 'D1', 'observed_known_max_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_min_level_delta_contracts', 'timeframes', 'D1', 'observed_known_min_level_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_buy_known_poc_usd', 'timeframes', 'D1', 'observed_buy_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_sell_known_poc_usd', 'timeframes', 'D1', 'observed_sell_known_poc_usd', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_buy_contracts', 'timeframes', 'D1', 'observed_known_cumulative_buy_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_sell_contracts', 'timeframes', 'D1', 'observed_known_cumulative_sell_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_unknown_contracts', 'timeframes', 'D1', 'observed_known_cumulative_unknown_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_volume_contracts', 'timeframes', 'D1', 'observed_known_cumulative_volume_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_known_delta_contracts', 'timeframes', 'D1', 'observed_known_cumulative_known_delta_contracts', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_unknown_fraction', 'timeframes', 'D1', 'observed_known_cumulative_unknown_fraction', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_known_cumulative_observed_minutes', 'timeframes', 'D1', 'observed_known_cumulative_observed_minutes', 'momentum_flow_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_structure_available', 'timeframes', 'D1', 'observed_proxy_structure_available', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_bos_up', 'timeframes', 'D1', 'observed_proxy_bos_up', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_bos_down', 'timeframes', 'D1', 'observed_proxy_bos_down', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_sweep_up_event', 'timeframes', 'D1', 'observed_proxy_sweep_up_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_sweep_down_event', 'timeframes', 'D1', 'observed_proxy_sweep_down_event', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bull_input_valid', 'timeframes', 'D1', 'observed_proxy_ob_bull_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bear_input_valid', 'timeframes', 'D1', 'observed_proxy_ob_bear_input_valid', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_boundary_gap_minutes', 'timeframes', 'D1', 'observed_proxy_boundary_gap_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_elapsed_minutes', 'timeframes', 'D1', 'observed_proxy_elapsed_minutes', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_skipped_candles', 'timeframes', 'D1', 'observed_proxy_skipped_candles', 'smc_liquidity_encoder', 'observed_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bull_active', 'timeframes', 'D1', 'observed_proxy_ob_bull_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bull_created', 'timeframes', 'D1', 'observed_proxy_ob_bull_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bull_first_retouch', 'timeframes', 'D1', 'observed_proxy_ob_bull_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bull_low', 'timeframes', 'D1', 'observed_proxy_ob_bull_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bull_high', 'timeframes', 'D1', 'observed_proxy_ob_bull_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bull_age_bars', 'timeframes', 'D1', 'observed_proxy_ob_bull_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bull_origin_volume_contracts', 'timeframes', 'D1', 'observed_proxy_ob_bull_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bull_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bear_active', 'timeframes', 'D1', 'observed_proxy_ob_bear_active', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bear_created', 'timeframes', 'D1', 'observed_proxy_ob_bear_created', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bear_first_retouch', 'timeframes', 'D1', 'observed_proxy_ob_bear_first_retouch', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, True),
    ('gc_d1_observed_proxy_ob_bear_low', 'timeframes', 'D1', 'observed_proxy_ob_bear_low', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bear_high', 'timeframes', 'D1', 'observed_proxy_ob_bear_high', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bear_age_bars', 'timeframes', 'D1', 'observed_proxy_ob_bear_age_bars', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_proxy_ob_bear_origin_volume_contracts', 'timeframes', 'D1', 'observed_proxy_ob_bear_origin_volume_contracts', 'smc_liquidity_encoder', 'observed_proxy_ob_bear_state_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_vwap_usd', 'timeframes', 'D1', 'observed_profile_rolling15_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_poc_usd', 'timeframes', 'D1', 'observed_profile_rolling15_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_val_usd', 'timeframes', 'D1', 'observed_profile_rolling15_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_vah_usd', 'timeframes', 'D1', 'observed_profile_rolling15_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_volume_contracts', 'timeframes', 'D1', 'observed_profile_rolling15_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_valid', 'timeframes', 'D1', 'observed_profile_rolling15_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_vwap_usd', 'timeframes', 'D1', 'observed_profile_rolling60_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_poc_usd', 'timeframes', 'D1', 'observed_profile_rolling60_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_val_usd', 'timeframes', 'D1', 'observed_profile_rolling60_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_vah_usd', 'timeframes', 'D1', 'observed_profile_rolling60_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_volume_contracts', 'timeframes', 'D1', 'observed_profile_rolling60_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_valid', 'timeframes', 'D1', 'observed_profile_rolling60_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_vwap_usd', 'timeframes', 'D1', 'observed_profile_anchored_segment_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_poc_usd', 'timeframes', 'D1', 'observed_profile_anchored_segment_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_val_usd', 'timeframes', 'D1', 'observed_profile_anchored_segment_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_vah_usd', 'timeframes', 'D1', 'observed_profile_anchored_segment_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_volume_contracts', 'timeframes', 'D1', 'observed_profile_anchored_segment_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_valid', 'timeframes', 'D1', 'observed_profile_anchored_segment_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_observed_vwap_usd', 'timeframes', 'D1', 'observed_profile_session_observed_vwap_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_observed_poc_usd', 'timeframes', 'D1', 'observed_profile_session_observed_poc_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_observed_val_usd', 'timeframes', 'D1', 'observed_profile_session_observed_val_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_observed_vah_usd', 'timeframes', 'D1', 'observed_profile_session_observed_vah_usd', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_observed_volume_contracts', 'timeframes', 'D1', 'observed_profile_session_observed_volume_contracts', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_observed_valid', 'timeframes', 'D1', 'observed_profile_session_observed_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_complete_valid', 'timeframes', 'D1', 'observed_profile_session_complete_valid', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_accepted_minutes', 'timeframes', 'D1', 'observed_profile_session_accepted_minutes', 'smc_liquidity_encoder', 'observed_profile_session_observed_valid', 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_session_expected_minutes', 'timeframes', 'D1', 'observed_profile_session_expected_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_vwap_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_vwap_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_poc_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_poc_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_val_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_val_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_vah_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling15_vah_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling15_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_vwap_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_vwap_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_poc_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_poc_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_val_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_val_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_vah_distance_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_rolling60_vah_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_rolling60_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_vwap_distance_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_vwap_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_vwap_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_poc_distance_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_poc_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_poc_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_poc_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_val_distance_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_val_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_val_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_val_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_vah_distance_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_vah_distance_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_anchored_segment_vah_prior_level_response_ticks', 'timeframes', 'D1', 'observed_profile_anchored_segment_vah_prior_level_response_ticks', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_source_coverage_fraction', 'timeframes', 'D1', 'observed_profile_source_coverage_fraction', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', None, False, False),
    ('gc_d1_observed_profile_snapshot_age_minutes', 'timeframes', 'D1', 'observed_profile_snapshot_age_minutes', 'smc_liquidity_encoder', None, 'observed_profile_snapshot_available_ns', 'decision_age_minutes', False, False),
    ('gc_d1_observed_book_ofi_contracts', 'timeframes', 'D1', 'observed_book_ofi_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_bid_refill_contracts', 'timeframes', 'D1', 'observed_book_bid_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_ask_refill_contracts', 'timeframes', 'D1', 'observed_book_ask_refill_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_bid_depletion_contracts', 'timeframes', 'D1', 'observed_book_bid_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_ask_depletion_contracts', 'timeframes', 'D1', 'observed_book_ask_depletion_contracts', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_quote_updates', 'timeframes', 'D1', 'observed_book_quote_updates', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_flow_accepted_minutes', 'timeframes', 'D1', 'observed_book_flow_accepted_minutes', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_flow_coverage_fraction', 'timeframes', 'D1', 'observed_book_flow_coverage_fraction', 'momentum_flow_encoder', 'observed_book_flow_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_tw_imbalance', 'timeframes', 'D1', 'observed_book_tw_imbalance', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_tw_bid_contracts', 'timeframes', 'D1', 'observed_book_tw_bid_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_tw_ask_contracts', 'timeframes', 'D1', 'observed_book_tw_ask_contracts', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_tw_microprice_offset_ticks', 'timeframes', 'D1', 'observed_book_tw_microprice_offset_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_mid_response_ticks', 'timeframes', 'D1', 'observed_book_mid_response_ticks', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_opening_mid_tick', 'timeframes', 'D1', 'observed_book_opening_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_closing_mid_tick', 'timeframes', 'D1', 'observed_book_closing_mid_tick', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_accepted_minutes', 'timeframes', 'D1', 'observed_book_accepted_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_coverage_fraction', 'timeframes', 'D1', 'observed_book_coverage_fraction', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_response_span_minutes', 'timeframes', 'D1', 'observed_book_response_span_minutes', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_response_contiguous', 'timeframes', 'D1', 'observed_book_response_contiguous', 'momentum_flow_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_book_tw_spread_ticks', 'timeframes', 'D1', 'observed_book_tw_spread_ticks', 'vol_compression_encoder', 'observed_book_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_tw_bid_orders', 'timeframes', 'D1', 'observed_order_tw_bid_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_tw_ask_orders', 'timeframes', 'D1', 'observed_order_tw_ask_orders', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_tw_order_count_imbalance', 'timeframes', 'D1', 'observed_order_tw_order_count_imbalance', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_tw_bid_contracts_per_order', 'timeframes', 'D1', 'observed_order_tw_bid_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_tw_ask_contracts_per_order', 'timeframes', 'D1', 'observed_order_tw_ask_contracts_per_order', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_accepted_minutes', 'timeframes', 'D1', 'observed_order_accepted_minutes', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_order_coverage_fraction', 'timeframes', 'D1', 'observed_order_coverage_fraction', 'momentum_flow_encoder', 'observed_order_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_state_min_ticks', 'timeframes', 'D1', 'observed_event_spread_state_min_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_state_max_ticks', 'timeframes', 'D1', 'observed_event_spread_state_max_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_change_count', 'timeframes', 'D1', 'observed_event_spread_change_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_expansion_count', 'timeframes', 'D1', 'observed_event_spread_expansion_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_contraction_count', 'timeframes', 'D1', 'observed_event_spread_contraction_count', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_expansion_sum_ticks', 'timeframes', 'D1', 'observed_event_spread_expansion_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_contraction_sum_ticks', 'timeframes', 'D1', 'observed_event_spread_contraction_sum_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_max_expansion_ticks', 'timeframes', 'D1', 'observed_event_spread_max_expansion_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_spread_max_contraction_ticks', 'timeframes', 'D1', 'observed_event_spread_max_contraction_ticks', 'vol_compression_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_qualified_final_event_count', 'timeframes', 'D1', 'observed_event_qualified_final_event_count', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_qualified_events_per_observed_second', 'timeframes', 'D1', 'observed_event_qualified_events_per_observed_second', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_accepted_minutes', 'timeframes', 'D1', 'observed_event_accepted_minutes', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_coverage_fraction', 'timeframes', 'D1', 'observed_event_coverage_fraction', 'momentum_flow_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_interval_count', 'timeframes', 'D1', 'observed_event_receive_interval_count', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_interval_min_ns', 'timeframes', 'D1', 'observed_event_receive_interval_min_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_interval_max_ns', 'timeframes', 'D1', 'observed_event_receive_interval_max_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_interval_mean_ns', 'timeframes', 'D1', 'observed_event_receive_interval_mean_ns', 'session_regime_encoder', 'observed_event_receive_interval_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_send_to_capture_count', 'timeframes', 'D1', 'observed_event_send_to_capture_count', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_send_to_capture_min_ns', 'timeframes', 'D1', 'observed_event_send_to_capture_min_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_send_to_capture_max_ns', 'timeframes', 'D1', 'observed_event_send_to_capture_max_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_send_to_capture_mean_ns', 'timeframes', 'D1', 'observed_event_send_to_capture_mean_ns', 'session_regime_encoder', 'observed_event_send_to_capture_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_minus_event_count', 'timeframes', 'D1', 'observed_event_receive_minus_event_count', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_minus_event_min_ns', 'timeframes', 'D1', 'observed_event_receive_minus_event_min_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_minus_event_max_ns', 'timeframes', 'D1', 'observed_event_receive_minus_event_max_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_receive_minus_event_mean_ns', 'timeframes', 'D1', 'observed_event_receive_minus_event_mean_ns', 'session_regime_encoder', 'observed_event_receive_minus_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_matching_clock_count', 'timeframes', 'D1', 'observed_event_matching_clock_count', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_matching_clock_min_ns', 'timeframes', 'D1', 'observed_event_matching_clock_min_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_matching_clock_max_ns', 'timeframes', 'D1', 'observed_event_matching_clock_max_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_matching_clock_mean_ns', 'timeframes', 'D1', 'observed_event_matching_clock_mean_ns', 'session_regime_encoder', 'observed_event_matching_clock_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_ts_in_delta_clamped_low_count', 'timeframes', 'D1', 'observed_event_ts_in_delta_clamped_low_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_ts_in_delta_clamped_high_count', 'timeframes', 'D1', 'observed_event_ts_in_delta_clamped_high_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_undefined_event_clock_count', 'timeframes', 'D1', 'observed_event_undefined_event_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_negative_send_to_capture_count', 'timeframes', 'D1', 'observed_event_negative_send_to_capture_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_event_negative_matching_clock_count', 'timeframes', 'D1', 'observed_event_negative_matching_clock_count', 'session_regime_encoder', 'observed_event_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_valid', 'timeframes', 'D1', 'observed_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_contract_valid', 'timeframes', 'D1', 'observed_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_signed_complete', 'timeframes', 'D1', 'observed_signed_complete', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_book_contract_valid', 'timeframes', 'D1', 'observed_book_contract_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_book_flow_valid', 'timeframes', 'D1', 'observed_book_flow_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_book_valid', 'timeframes', 'D1', 'observed_book_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_order_valid', 'timeframes', 'D1', 'observed_order_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_event_valid', 'timeframes', 'D1', 'observed_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_event_receive_interval_valid', 'timeframes', 'D1', 'observed_event_receive_interval_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_event_send_to_capture_valid', 'timeframes', 'D1', 'observed_event_send_to_capture_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_event_receive_minus_event_valid', 'timeframes', 'D1', 'observed_event_receive_minus_event_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_event_matching_clock_valid', 'timeframes', 'D1', 'observed_event_matching_clock_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_buy_trade_size_valid', 'timeframes', 'D1', 'observed_buy_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_sell_trade_size_valid', 'timeframes', 'D1', 'observed_sell_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_d1_observed_unknown_trade_size_valid', 'timeframes', 'D1', 'observed_unknown_trade_size_valid', 'session_regime_encoder', None, 'available_ns', None, True, False),
    ('gc_m5_observed_buy_max_executed_trade_contracts', 'timeframes', 'M5', 'observed_buy_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m5_observed_sell_max_executed_trade_contracts', 'timeframes', 'M5', 'observed_sell_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_buy_max_executed_trade_contracts', 'timeframes', 'M15', 'observed_buy_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_m15_observed_sell_max_executed_trade_contracts', 'timeframes', 'M15', 'observed_sell_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_buy_max_executed_trade_contracts', 'timeframes', 'H1', 'observed_buy_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h1_observed_sell_max_executed_trade_contracts', 'timeframes', 'H1', 'observed_sell_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_buy_max_executed_trade_contracts', 'timeframes', 'H4', 'observed_buy_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_h4_observed_sell_max_executed_trade_contracts', 'timeframes', 'H4', 'observed_sell_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_buy_max_executed_trade_contracts', 'timeframes', 'D1', 'observed_buy_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_buy_trade_size_valid', 'available_ns', None, False, False),
    ('gc_d1_observed_sell_max_executed_trade_contracts', 'timeframes', 'D1', 'observed_sell_max_executed_trade_contracts', 'momentum_flow_encoder', 'observed_sell_trade_size_valid', 'available_ns', None, False, False),
)


# Boolean domains proved by the existing producer formulas, including flags
# historically stored as float by the SMC replay. Numeric sample variation is
# never a domain declaration.
NATIVE_BOOLEAN_SOURCE_COLUMNS = frozenset((
    'ofi_valid', 'bbo_valid', 'order_count_valid', 'volume_valid', 'signed_valid',
    'rolling15_valid', 'rolling60_valid', 'anchored_segment_valid',
    'session_observed_valid', 'session_complete_valid',
    'observed_profile_rolling15_valid', 'observed_profile_rolling60_valid',
    'observed_profile_anchored_segment_valid', 'observed_profile_session_observed_valid',
    'observed_profile_session_complete_valid', 'observed_book_response_contiguous',
    'ob_bull_input_valid', 'ob_bear_input_valid',
    'observed_proxy_ob_bull_input_valid', 'observed_proxy_ob_bear_input_valid',
))


def native_m5_source_unit_policy():
    """Physical units declared by the actual primitive formula owners.

    Unit scale is one source unit, never an empirical estimate or a statement
    that a continuous/averaged value lies on a one-unit measurement grid.
    """
    units = {}
    def add(unit, columns, owner):
        for column in columns:
            if column in units and units[column]['unit'] != unit:
                raise RuntimeError('GC_NATIVE_M5_SOURCE_UNIT_CONFLICT:' + column)
            units[column] = {'unit':unit, 'unit_scale':1.0,
                'unit_owner':(owner if owner.startswith('gx1.') else 'gx1.features.gc_order_flow_v1.' + owner)}
    add('Boolean', {column for _,_,_,column,_,_,_,_,structural,binary in NATIVE_FIELD_SOURCES
                    if structural or binary} | NATIVE_BOOLEAN_SOURCE_COLUMNS, 'timeframe_skeleton')
    add('USD', ('open_usd','high_usd','low_usd','close_usd','vwap_usd','poc_usd',
        'q25_usd','median_usd','q75_usd','buy_poc_usd','sell_poc_usd','val_usd','vah_usd'), 'histogram_features')
    add('USD', ('open_usd','high_usd','low_usd','close_usd'), 'timeframe_skeleton')
    add('USD', ('val_usd','vah_usd'), 'value_area_v2')
    add('contract', ('volume','buy','sell','unknown','delta_contracts',
        'max_level_delta_contracts','min_level_delta_contracts','cvd_segment_delta_contracts',
        'cvd_segment_volume_contracts'), 'histogram_features')
    add('trade', ('trades',), 'timeframe_skeleton')
    add('price_level', ('price_levels',), 'histogram_features')
    add('ratio', ('known_aggressor_fraction',), 'timeframe_skeleton')
    add('minute', ('cvd_segment_minutes',), 'relative_cvd')
    add('basis_point', ('spot_basis_bps','observed_spot_basis_bps'),
        'gx1.features.gc_native_m5_features_v1.add_native_m5_basis')
    for column in ('open_usd','high_usd','low_usd','close_usd') + formulas.PROFILE_FIELDS + ('val_usd','vah_usd'):
        add(units[column]['unit'], ('observed_'+column,), 'timeframe_skeleton')
    for original, alias in formulas.OBSERVED_FOOTPRINT_FIELDS.items():
        add(units[original]['unit'], (alias,), 'histogram_features')
    add('contract', ('observed_volume','observed_buy_known','observed_sell_known','observed_unknown',
        'observed_known_delta_contracts','observed_avg_executed_trade_contracts'), 'timeframe_skeleton')
    add('trade', ('observed_trades',), 'timeframe_skeleton')
    add('ratio', ('observed_known_aggressor_fraction','observed_coverage_fraction',
        'observed_signed_minute_fraction'), 'timeframe_skeleton')
    add('minute', ('observed_accepted_minutes','observed_signed_minutes',
        'observed_spot_basis_age_minutes'), 'timeframe_skeleton')
    add('minute', ('observed_spot_basis_age_minutes',),
        'gx1.features.gc_native_m5_features_v1.add_native_m5_basis')
    add('Boolean', ('structure_available','bos_up','bos_down','sweep_up_event','sweep_down_event'),
        'gx1.features.smc_v1.replay_volume_order_block_proxies_v1')
    for side in ('bull','bear'):
        add('Boolean', tuple('ob_'+side+'_'+column for column in
            ('active','created','first_retouch','input_valid')),
            'gx1.features.smc_v1.replay_volume_order_block_proxies_v1')
        add('USD', ('ob_'+side+'_low','ob_'+side+'_high'), 'add_observed_structure')
        add('bar', ('ob_'+side+'_age_bars',), 'add_observed_structure')
        add('contract', ('ob_'+side+'_origin_volume_contracts',), 'add_observed_structure')
    for column in formulas.VOLUME_ORDER_BLOCK_PROXY_FIELDS_V1:
        add(units[column]['unit'], ('observed_proxy_'+column,), 'add_observed_structure')
    add('minute', ('observed_proxy_boundary_gap_minutes','observed_proxy_elapsed_minutes'), 'add_observed_structure')
    add('bar', ('observed_proxy_skipped_candles',), 'add_observed_structure')
    add('contract', tuple('observed_known_cumulative_'+column for column in
        ('buy_contracts','sell_contracts','unknown_contracts','volume_contracts','known_delta_contracts')),
        'known_cumulative_contributions_v1')
    add('ratio', ('observed_known_cumulative_unknown_fraction',), 'known_cumulative_contributions_v1')
    add('minute', ('observed_known_cumulative_observed_minutes',), 'known_cumulative_contributions_v1')
    for family in formulas.DYNAMIC_PROFILE_FAMILIES_V2:
        add('USD', tuple(family+'_'+level+'_usd' for level in ('vwap','poc','val','vah')), 'profile_values_v2')
        add('contract', (family+'_volume_contracts',), 'profile_values_v2')
        add('Boolean', (family+'_valid',), 'dynamic_profile_arrays_v2')
    add('minute', ('session_accepted_minutes','session_expected_minutes'), 'dynamic_profile_arrays_v2')
    for family in ('rolling15','rolling60','anchored_segment'):
        add('tick', tuple(family+'_'+level+'_'+suffix for level in ('vwap','poc','val','vah')
            for suffix in ('distance_ticks','prior_level_response_ticks')), 'DynamicProfileStateV2')
    for column in formulas.dynamic_profile_arrays_v2(np.array([0],np.int64)):
        add(units[column]['unit'], ('observed_profile_'+column,), 'add_projected_m5_profiles_v2')
    add('minute', ('observed_profile_snapshot_age_minutes',), 'add_projected_m5_profiles_v2')
    add('ratio', ('observed_profile_source_coverage_fraction',), 'add_projected_m5_profiles_v2')
    book_units = ('contract','contract','contract','contract','contract','event',
                  'ratio','tick','contract','contract','tick','tick')
    order_units = ('order','order','ratio','contract_per_order','contract_per_order')
    if len(book_units)!=len(formulas.L1_FIELDS_V2) or len(order_units)!=len(formulas.L1_ORDER_COUNT_FIELDS_V1):
        raise RuntimeError('GC_NATIVE_M5_BOOK_UNIT_OWNER_WIDTH')
    for column, unit in zip(formulas.L1_FIELDS_V2,book_units):
        add(unit, (column,'observed_book_'+column), 'L1FeatureCollectorV2')
    for column, unit in zip(formulas.L1_ORDER_COUNT_FIELDS_V1,order_units):
        add(unit, (column,'observed_order_'+column), 'L1FeatureCollectorV2')
    add('Boolean', ('ofi_valid','bbo_valid','order_count_valid'), 'L1FeatureCollectorV2')
    add('Boolean', ('observed_book_contract_valid','observed_book_flow_valid','observed_book_valid',
        'observed_order_valid','observed_book_response_contiguous'), 'aggregate_observed_book_v1')
    add('price_tick', ('observed_book_opening_mid_tick','observed_book_closing_mid_tick'), 'aggregate_observed_book_v1')
    add('minute', ('observed_book_flow_accepted_minutes','observed_book_accepted_minutes',
        'observed_order_accepted_minutes','observed_book_response_span_minutes',
        'observed_book_trailing_support_gap_minutes'), 'aggregate_observed_book_v1')
    add('ratio', ('observed_book_flow_coverage_fraction','observed_book_coverage_fraction',
        'observed_order_coverage_fraction'), 'aggregate_observed_book_v1')
    add('Boolean', tuple('observed_'+side+'_trade_size_valid' for side in ('buy','sell','unknown')),
        'aggregate_observed_trade_size_v1')
    add('trade', tuple('observed_'+side+'_trade_records' for side in ('buy','sell','unknown')),
        'aggregate_observed_trade_size_v1')
    add('contract', tuple('observed_'+column for column in formulas.TRADE_SIZE_NATIVE_FIELDS_V1
        if column not in ('buy_trade_records','sell_trade_records','unknown_trade_records')),
        'aggregate_observed_trade_size_v1')
    add('event', tuple('observed_event_'+column for column in (
        'qualified_final_event_count','spread_change_count','spread_expansion_count','spread_contraction_count',
        'ts_in_delta_clamped_low_count','ts_in_delta_clamped_high_count','undefined_event_clock_count',
        'negative_send_to_capture_count','negative_matching_clock_count')), 'aggregate_observed_event_diagnostics_v1')
    add('tick', tuple('observed_event_'+column for column in ('spread_state_min_ticks','spread_state_max_ticks',
        'spread_expansion_sum_ticks','spread_contraction_sum_ticks','spread_max_expansion_ticks',
        'spread_max_contraction_ticks')), 'aggregate_observed_event_diagnostics_v1')
    for domain in ('receive_interval',) + formulas.EVENT_LATENCY_DOMAINS_V1:
        add('Boolean', ('observed_event_'+domain+'_valid',), 'aggregate_observed_event_diagnostics_v1')
        add('interval' if domain=='receive_interval' else 'event', ('observed_event_'+domain+'_count',), 'aggregate_observed_event_diagnostics_v1')
        add('nanosecond', tuple('observed_event_'+domain+'_'+stat+'_ns' for stat in ('min','max','mean')),
            'aggregate_observed_event_diagnostics_v1')
    add('Boolean', ('observed_event_valid',), 'aggregate_observed_event_diagnostics_v1')
    add('event_per_second', ('observed_event_qualified_events_per_observed_second',), 'aggregate_observed_event_diagnostics_v1')
    add('minute', ('observed_event_accepted_minutes',), 'aggregate_observed_event_diagnostics_v1')
    add('ratio', ('observed_event_coverage_fraction',), 'aggregate_observed_event_diagnostics_v1')
    expected = {row[3] for row in NATIVE_FIELD_SOURCES}
    missing = expected - set(units)
    if missing:raise RuntimeError('GC_NATIVE_M5_SOURCE_UNIT_MISSING:' + ','.join(sorted(missing)))
    payload={'schema_version':'gx1_gc_native_m5_source_unit_policy_v1',
        'unit_scale_semantics':'one_declared_source_unit_not_empirical_or_minimum_measurement_quantum',
        'source_columns':{name:units[name] for name in sorted(expected | {'observed_book_trailing_support_gap_minutes'})}}
    return {**payload,'contract_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()}


def _require_native_formula_catalog_coverage(fields):
    """Inverse owner-to-catalog check: new genuine formulas cannot disappear."""
    declared=[]
    for original in formulas.completion_native_candidates_v1(input_interval_ns=INTERVAL_NS)['fields']:
        item=dict(original);item['packet_group']='timeframes'
        item['timeframe']=item['table'].removeprefix('TRADE_FEATURES_').removesuffix('.parquet')
        item.setdefault('transform', 'decision_age_minutes' if item['column'] in (
            'observed_profile_snapshot_age_minutes','observed_spot_basis_age_minutes') else None)
        declared.append(item)
    declared+=formulas.strict_native_m5_candidates_v1()['fields']
    expected={item['name']:item for item in declared}
    actual={item['name']:item for item in fields}
    missing=set(expected)-set(actual);orphaned=set(actual)-set(expected)
    if missing or orphaned:
        raise RuntimeError('GC_NATIVE_M5_FORMULA_CATALOG_UNMAPPED:' + ','.join(sorted(missing|orphaned)))
    for name,item in expected.items():
        for key in ('packet_group','timeframe','column','owner','validity_column','source_clock_column','transform','role'):
            if actual[name][key]!=item[key]:
                raise RuntimeError('GC_NATIVE_M5_FORMULA_CATALOG_MISMATCH:' + name + ':' + key)


def native_m5_field_catalog():
    """Independent ordered model/source/domain map for the native5 producer."""
    units = native_m5_source_unit_policy()
    fields = []
    for name, group, tf, column, owner, gate, clock, transform, structural, binary in NATIVE_FIELD_SOURCES:
        fields.append({'name': name, 'availability_field': name + '_observed',
            'packet_group': group, 'timeframe': tf, 'column': column, 'owner': owner,
            'validity_column': gate, 'source_clock_column': clock, 'transform': transform,
            **units['source_columns'][column],
            'role':('structural_observation_mask' if structural else 'closed_m5_clock_context'
                if clock=='observed_profile_snapshot_available_ns' else 'same_closed_native_m5_cross_venue_basis'
                if column in ('spot_basis_bps','observed_spot_basis_bps','observed_spot_basis_age_minutes') else 'market_value'),
            'structural_mask_value': structural,
            'binary_value': structural or binary or column in NATIVE_BOOLEAN_SOURCE_COLUMNS})
    _require_native_formula_catalog_coverage(fields)
    # Five historical support concepts have new native bucket endpoints. Their
    # gates are the existing structural BBO-valid values, without padding masks.
    for tf in TIMEFRAMES:
        fields.append({'name': 'gc_' + tf.lower() + '_observed_book_trailing_support_gap_minutes',
            'availability_field': 'gc_' + tf.lower() + '_observed_book_valid',
            'packet_group': 'timeframes', 'timeframe': tf,
            'column': 'observed_book_last_bucket_start_ns',
            'owner': 'momentum_flow_encoder', 'validity_column': 'observed_book_valid',
            'source_clock_column': 'available_ns', 'transform': 'native_m5_trailing_support_gap_minutes',
            **units['source_columns']['observed_book_trailing_support_gap_minutes'],
            'role':'native_m5_book_trailing_support_duration',
            'structural_mask_value': False, 'binary_value': False})
    base_count = len(NATIVE_FIELD_SOURCES)
    names = [name for field in fields[:base_count] for name in (field['name'], field['availability_field'])]
    names += [field['name'] for field in fields[base_count:]]
    if len(set(names)) != len(names) or len(names) != 2 * base_count + 5:
        raise RuntimeError('GC_NATIVE_M5_FIELD_INVENTORY')
    payload = {'schema_version': 'gx1_gc_native_m5_field_catalog_v1',
        'source_clock_contract': 'native_m5_and_closed_higher_no_m1_v1',
        'timeframes': list(TIMEFRAMES), 'fields': fields, 'field_names': names,
        'base_value_fields': base_count, 'additional_native_support_values': 5,
        'source_interval_ns': INTERVAL_NS, 'unit_policy_sha256': units['contract_sha256'],
        'source_timestamp_storage': 'int64_with_explicit_validity_and_null_on_publish'}
    return {**payload, 'contract_sha256': hashlib.sha256(json.dumps(payload,
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()}


def require_native_m5_field_catalog(value):
    if (not isinstance(value, dict)
            or value.get('schema_version') != 'gx1_gc_native_m5_field_catalog_v1'
            or value.get('source_clock_contract') != 'native_m5_and_closed_higher_no_m1_v1'
            or value != native_m5_field_catalog()):
        raise ValueError('GC_NATIVE_M5_FIELD_CATALOG_CONTRACT')
    return json.loads(json.dumps(value))


def source_coverage_report(packet):
    """Check every actual source column/domain; never equate presence with support."""
    if packet.get('schema_version') != SCHEMA_VERSION or packet.get('input_interval_ns') != INTERVAL_NS:
        raise ValueError('GC_NATIVE_M5_FIELD_SOURCE_PACKET')
    _clock(packet['source_clock'])
    report = {}
    undeclared_booleans = []
    for field in native_m5_field_catalog()['fields']:
        table = (packet['m5_book_features'] if field['packet_group'] == 'm5_book_features'
                 else packet['timeframes'][field['timeframe']])
        required = {field['column'], field['source_clock_column'], 'available_ns'}
        if field['validity_column']:required.add(field['validity_column'])
        missing = required - set(table)
        if missing:
            raise RuntimeError('GC_NATIVE_M5_DECLARED_COLUMN_MISSING:' + field['name'] + ':' + ','.join(sorted(missing)))
        values = np.asarray(table[field['column']])
        available = np.asarray(table['available_ns'])
        source_clock = np.asarray(table[field['source_clock_column']])
        if values.shape != available.shape or source_clock.shape != available.shape:
            raise ValueError('GC_NATIVE_M5_DECLARED_COLUMN_AXIS:' + field['name'])
        if values.dtype.kind == 'b' and not field['binary_value']:
            undeclared_booleans.append(field['name'])
        observed = np.isfinite(values) & np.isfinite(source_clock) & (source_clock >= 0)
        if field['validity_column']:
            gate = np.asarray(table[field['validity_column']])
            if gate.shape != available.shape or not np.isin(gate, (0,1)).all():
                raise ValueError('GC_NATIVE_M5_DECLARED_GATE_DOMAIN:' + field['name'])
            observed &= gate.astype(bool)
        if np.any(source_clock[observed] > available[observed]):
            raise ValueError('GC_NATIVE_M5_DECLARED_FUTURE_SOURCE:' + field['name'])
        if field['binary_value'] and not np.isin(values[observed], (0,1)).all():
            raise ValueError('GC_NATIVE_M5_DECLARED_BINARY_DOMAIN:' + field['name'])
        report[field['name']] = {'rows':len(values), 'finite_observed':int(observed.sum()),
            'unknown':int((~observed).sum()), 'source_columns_present':True,
            'packet_group':field['packet_group'], 'timeframe':field['timeframe']}
    return {'schema_version':'gx1_gc_native_m5_field_source_coverage_v1',
        'catalog_contract_sha256':native_m5_field_catalog()['contract_sha256'],
        'base_value_fields':len(NATIVE_FIELD_SOURCES),'native_support_values':5,'fields':report,
        'source_boolean_fields_without_binary_declaration':undeclared_booleans,
        'all_declared_source_columns_present':True,
        'physical_support_proven':False,'model_consumption_proven':False}
