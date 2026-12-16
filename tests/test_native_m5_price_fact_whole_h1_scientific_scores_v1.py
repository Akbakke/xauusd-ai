import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_whole_h1_scientific_scores_v1 as score


def test_ternary_price_sums_keep_exact_zero_and_exclude_unknown():
    net = np.array([[-2., np.nan], [0., 0.], [2., -3.]], np.float64)
    known = np.isfinite(net)
    output = {key: np.zeros(net.shape, np.float32) for key in score.price.OUTPUT_KEYS}
    counts, sums = score._price_batch(net, known, output, np.array([2., 3.]))
    np.testing.assert_array_equal(counts, [[1, 1], [1, 1], [1, 0]])
    np.testing.assert_allclose(sums, [[5 * np.log(2), 3 * np.log(2)], [2.125, 1.25], [2., 1.]])
    second = score._price_cell(3, counts[:, 1], sums[:, 1])
    assert second['UNKNOWN'] == 1
    assert second['class_counts_down_zero_up'] == [1, 1, 0]
    assert second['ternary_Brier'] == .625
    with pytest.raises(ValueError, match='PRICE_OUTCOME_MASK'):
        score._price_batch(net, ~known, output, np.array([2., 3.]))


def test_exact_calendar_pairs_do_not_cross_months_or_rank_single_class():
    months = np.array(['2021-01'] * 3 + ['2021-02'] * 2 + ['2021-03'])
    rank = score._month_rank(np.array([0., 0., 1., 10., 9., 0.]),
                             np.array([False, True, True, True, False, True]), months)
    assert rank['pairs'] == 3
    assert rank['supported_months'] == 2
    assert rank['months']['2021-01'] == {'DOWN': 1, 'UP': 2, 'pairs': 2, 'AUC': .75}
    assert rank['months']['2021-03']['AUC'] is None
    assert rank['AUC'] == 2.5 / 3


def test_native_support_distinguishes_quiet_from_unknown_activity_and_side():
    truth = {'activity': np.array([[True, True, False, True, False, True]]).T,
             'side_up': np.array([[False, True, False, False, False, False]]).T}
    masks = {
        'A': np.array([[True, True, True, True, False, True]]).T,
        'C': np.array([[True, True, False, True, False, False]]).T,
        'S': np.array([[True, True, False, False, False, False]]).T,
    }
    assert score._joint_support(truth, masks, 0) == {
        'DOWN': 1, 'UP': 1, 'QUIET': 1, 'ACTIVE_side_UNKNOWN': 1,
        'activity_UNKNOWN': 1, 'ACTIVE_observation_UNKNOWN': 1,
    }


def test_canonical_batch_tail_and_incomplete_accumulator(monkeypatch):
    rows, width = 98, len(score.PRICE_FACT_HORIZONS)
    monkeypatch.setattr(score, 'ROWS', rows)
    step = 300_000_000_000
    issue = np.datetime64('2021-01-01', 'ns').astype(np.int64) + np.arange(rows) * step
    cutoff = int(issue[-1] + 24 * 60 * 60_000_000_000 + step)
    axes = {'issue_ns': issue, 'source_rows': np.arange(rows, dtype=np.int64)}
    ctx = {'rows': rows, 'target': axes,
           'price_truth': {**axes, 'net_change_bps': np.zeros((rows, width), np.float64),
                           'net_price_known': np.ones((rows, width), np.bool_)},
           'price_task': {'contract_sha256': 'task', 'fit_cutoff_ns': cutoff},
           'price_statistics': {'contract_sha256': 'stats', 'RMS_bps_float64': [1.] * width}}
    archived = {'headers': {key: {'sha256': score.digest(array)} for key, array in axes.items()},
                'price_task_sha': 'task', 'price_statistics_sha': 'stats', 'calendar_months': ['2021-01']}
    acc = score.TrainComparison(ctx, archived)
    with pytest.raises(ValueError, match='COMPLETE_TRAIN_PREFIX_REQUIRED'):
        acc.finish()
    with pytest.raises(ValueError, match='EXACT_BATCH_CURSOR'):
        acc.add(2, {})
    for left, n in ((0, 96), (96, 2)):
        shapes = score._joint_output_shapes(n) | {key: (n, width) for key in score.price.OUTPUT_KEYS}
        output = {key: np.ones(shape, np.bool_) if key == score.JOINT_KEYS[-1]
                  else np.zeros(shape, np.float32) for key, shape in shapes.items()}
        acc.add(left, output)
    assert acc.cursor == rows
    np.testing.assert_array_equal(acc.counts[1], np.full(width, rows))
    np.testing.assert_array_equal(acc.counts[[0, 2]], np.zeros((2, width)))
    np.testing.assert_allclose(acc.sums[0], np.full(width, rows * np.log(2)))
    with pytest.raises(ValueError, match='EXACT_BATCH_CURSOR'):
        acc.add(rows, {})
