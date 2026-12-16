import numpy as np
import pytest

from gx1.audit import native_m5_early_train_target_sources_v1 as sources


def test_annual_limited_hlc_uses_one_bound_parquet_and_checks_exact_group_clock(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / 'part-000.parquet'
    first = sources.RAW.ns('2019-01-02T00:00:00Z')
    expected = first + np.arange(4, dtype=np.int64) * sources.TICK_NS
    price = np.array([[13., 15., 12., 14.], [14., 16., 11., 13.],
                      [14., 18., 13., 15.], [16., 18., 15., 17.]])
    table = pa.table({'time': pa.array(expected, type=pa.timestamp('ns', tz='UTC')),
                      **{key: pa.array(price[:, j]) for j, key in enumerate(sources.COLUMNS[1:])}})
    pq.write_table(table, path, row_group_size=2)
    metadata = {'rows': 4, 'first_bar_ns': int(expected[0]), 'last_bar_ns': int(expected[-1]),
                'row_groups': [{'index': j, 'rows': 2, 'first_bar_ns': int(expected[2 * j]),
                                'last_bar_ns': int(expected[2 * j + 1])} for j in range(2)]}
    starts, ohlc = np.empty(4, np.int64), np.empty((4, 4), np.float64)
    ref = sources.host.file_ref(path)
    sources._decode_native_part(ref, metadata, starts, ohlc)
    np.testing.assert_array_equal(starts, expected)
    np.testing.assert_array_equal(ohlc, price)
    metadata['row_groups'][1]['first_bar_ns'] += sources.TICK_NS
    with pytest.raises(ValueError, match='EXACT_TRAIN_ROW_GROUP_CLOCK'):
        sources._decode_native_part(ref, metadata, starts, ohlc)


def test_direct_provider_clips_prices_to_target_span_and_rejects_unfinished_candle(monkeypatch):
    base = sources.provider._all_tf_time_ns('2019-01-02T00:00:00Z')
    duration = 3_600_000_000_000
    window = {'first_issue_ns': base + duration - sources.TICK_NS,
              'target_start_upper_exclusive_ns': base + 2 * duration}
    rec = {'timeframe': 'H1', 'count': 3, 'lower_ns': base, 'upper_ns': base + 3 * duration}
    candles = [{'time': f'2019-01-02T0{hour}:00:00Z', 'complete': True} for hour in range(3)]
    candles[1]['mid'] = {'h': '15.0', 'l': '12.0', 'c': '14.5'}
    response = {'instrument': 'XAU_USD', 'granularity': 'H1', 'candles': candles}
    monkeypatch.setattr(sources.host, 'read', lambda ref: response)
    spec = sources.provider.all_tf_provider_hlc_state_contract()
    starts, hlc = sources._decode_provider_response({}, rec, window, spec)
    np.testing.assert_array_equal(starts, [base + duration])
    np.testing.assert_array_equal(hlc, [[15., 12., 14.5]])
    candles[1]['complete'] = False
    with pytest.raises(ValueError, match='CLOSED_DIRECT_PROVIDER_CLOCK'):
        sources._decode_provider_response({}, rec, window, spec)
