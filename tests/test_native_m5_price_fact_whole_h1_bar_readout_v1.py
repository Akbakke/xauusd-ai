import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_whole_h1_bar_readout_v1 as readout


def test_earliest_certified_ignores_earlier_uncertified_and_later_repeats():
    issues = np.array([1, 2, 3, 11, 12, 21, 22], np.int64)
    starts = np.array([10, 10, 10, 20, 20, 30, 30], np.int64)
    up = np.array([False, True, True, False, False, True, False])
    certified = np.array([False, True, True, True, True, True, False])
    selected, bars, counts = readout._earliest_certified_by_bar(issues, starts, up, certified)
    np.testing.assert_array_equal(selected, [1, 3, 5])
    np.testing.assert_array_equal(bars, [10, 20, 30])
    np.testing.assert_array_equal(counts, [2, 2, 1])
    with pytest.raises(ValueError, match='ONE_CERTIFIED_SIDE_PER_TARGET_BAR'):
        readout._earliest_certified_by_bar(issues, starts, up, np.ones(7, dtype=bool))
    with pytest.raises(ValueError, match='CHRONOLOGICAL_CERTIFIED_TARGETS'):
        readout._earliest_certified_by_bar(issues[::-1], starts, up, certified)


def test_one_bar_month_groups_share_same_support_and_use_frozen_prior():
    issue = np.array(['2021-01-01', '2021-01-02', '2021-02-01', '2021-02-02', '2021-03-01'],
                     dtype='datetime64[ns]').astype(np.int64)
    up = np.array([True, False, True, False, True])
    logits = np.array([2., -1., -2., 1., 0.], np.float32)
    scores = readout._score_selection(logits, up, issue, probability=.6)
    assert scores['pooled']['SCI002']['known_count'] == scores['pooled']['frozen_TRAIN_prior']['known_count'] == 5
    assert scores['pooled']['frozen_TRAIN_prior']['Brier_mean'] == pytest.approx(.24)
    assert scores['within_UTC_issue_month'] == {'comparable_pairs': 2, 'supported_months': 2,
                                               'AUC': {'SCI002': .5, 'frozen_TRAIN_prior': .5}}
    assert scores['per_UTC_issue_month']['2021-01']['SCI002']['AUC'] == 1.
    assert scores['per_UTC_issue_month']['2021-02']['SCI002']['AUC'] == 0.
    assert scores['per_UTC_issue_month']['2021-03']['SCI002']['AUC'] is None
