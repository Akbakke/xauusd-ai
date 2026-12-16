import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_whole_h1_persistence_work_v1 as work


@pytest.fixture
def history_case():
    origin = int(np.datetime64('2021-01-04T00:00:00', 'ns').astype(np.int64))
    hour = work.rule.H1_NS
    issues = origin + np.array([0, 5, 10]) * 60_000_000_000
    target_start = np.zeros((3, 5), np.int64)
    target_start[:, work.H1] = origin + np.array([1, 1, 2]) * hour
    target_prices = np.zeros((3, 5, 4), np.float64)
    target_prices[:, work.H1] = [[10, 16, 10, 13], [10, 16, 10, 13], [14, 17, 13, 17]]
    base = {'issue_ns': issues, 'target_start_ns': target_start, 'validity_ns': target_start + hour,
            'mature': np.ones((3, 5), np.bool_), 'target_ohlc': target_prices}
    seed = {'granularity': 'H1', 'instrument': 'XAU_USD', 'candles': [
        {'time': '2020-12-31T23:00:00Z', 'complete': True},
        {'time': '2021-01-04T00:00:00Z', 'complete': True, 'mid': {'h': '13', 'l': '10', 'c': '13'}},
        {'time': '2021-01-04T01:00:00Z', 'complete': True},
        {'time': '2021-01-04T02:00:00Z', 'complete': True},
    ]}
    meta = {'candles': len(seed['candles']), 'request': {'from': '2020-11-01T00:00:00Z', 'to': '2021-02-01T00:00:00Z'}}
    full = {'target_start_ns': origin + np.arange(3) * hour, 'validity_ns': origin + np.arange(1, 4) * hour,
            'hlc': np.array([[13., 10., 13.], [16., 10., 13.], [17., 13., 17.]])}
    headers = {key: {'dtype': value.dtype.str, 'shape': list(value.shape), 'sha256': work.bar.digest(value)}
               for key, value in full.items()}
    return base, seed, meta, full, headers


def test_reconstruction_uses_one_independent_train_bar_and_preserves_certificate(history_case):
    base, seed, meta, expected, headers = history_case
    history = work._history(base, seed, meta, headers)
    for key in expected:
        np.testing.assert_array_equal(history[key], expected[key])
    projected = work.rule.project(base['issue_ns'], history, activity_scale=np.ones(3),
                                  scale_available_ns=base['issue_ns'].copy())
    np.testing.assert_array_equal(projected['state'], [work.rule.STRUCTURAL_UNAVAILABLE] * 3)
    np.testing.assert_array_equal(work.rule.forecast(projected, .6)['side_probability'], [.6, .6, .6])


def test_reconstruction_requires_pointwise_duplicate_hlc_agreement(history_case):
    base, seed, meta, _, headers = history_case
    base['target_ohlc'][1, work.H1, 3] += 1.
    with pytest.raises(ValueError, match='EXACT_AGREEMENT_OF_ALL_DUPLICATE_HLC'):
        work._history(base, seed, meta, headers)


def test_reconstruction_never_fills_a_wrong_bar_or_certifies_altered_seed_hlc(history_case):
    base, seed, meta, _, headers = history_case
    seed['candles'][1]['mid']['c'] = '12'
    with pytest.raises(ValueError, match='EXACT_FULL_INDEPENDENT_PROVIDER_H1_CERTIFICATE'):
        work._history(base, seed, meta, headers)
    del seed['candles'][1]
    meta['candles'] -= 1
    with pytest.raises(ValueError, match='ONE_UNCOVERED_PRE_FIRST_TRAIN_BAR'):
        work._history(base, seed, meta, headers)
