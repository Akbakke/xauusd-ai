import math
import numpy as np
import pytest
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import binary_summary, exact_auc, summarize, TIMEFRAMES


def test_known_confusion_ranking_and_frozen_prior():
    # Sorted labels 0,1,0,1: three of four positive-negative pairs win.
    z = np.array([-2, -1, 1, 2], np.float32); y = np.array([0, 1, 0, 1], bool)
    r = binary_summary(z, y, train_positive_prior=.6)
    assert (r['TP'], r['TN'], r['FP'], r['FN']) == (1, 1, 1, 1)
    assert r['accuracy'] == r['balanced_accuracy'] == .5
    assert r['AUC'] == .75
    assert r['TRAIN_prior_accuracy'] == .5
    assert r['TRAIN_prior_Brier_mean'] == pytest.approx(.26)
    assert r['TRAIN_prior_log_loss_mean'] == pytest.approx(-.5 * math.log(.24))
    assert sum(b['count'] for b in r['calibration_bins']) == 4


@pytest.mark.parametrize('z,y,expected', [([0, 0, 0, 0], [0, 1, 0, 1], .5),
    ([-1, 0, 0, 1], [0, 1, 0, 1], .875), ([3, 2, 1, 0], [0, 1, 0, 1], .25),
    ([0, 1], [1, 1], None), ([], [], None)])
def test_auc_ties_and_missing_class(z, y, expected):
    assert exact_auc(np.array(z, np.float32), np.array(y, bool)) == expected


def test_extreme_logits_zero_tie_and_zero_support():
    r = binary_summary(np.array([-1000, 0, 1000], np.float32), np.array([0, 0, 1], bool),
                       train_positive_prior=.5)
    assert (r['TP'], r['TN'], r['FP'], r['FN']) == (1, 1, 1, 0)
    assert math.isfinite(r['log_loss_mean']) and r['Brier_mean'] == pytest.approx(1 / 12)
    assert r['calibration_bins'][0]['count'] == r['calibration_bins'][9]['count'] == 1
    empty = binary_summary(np.array([], np.float32), np.array([], bool), train_positive_prior=.5)
    for key in ('accuracy', 'balanced_accuracy', 'AUC', 'Brier_mean', 'log_loss_mean'):
        assert empty[key] is None
    assert empty['Brier_sum'] == 0


def fixture():
    issues = np.array(['2025-12-31', '2026-01-01', '2026-01-02'], 'datetime64[ns]').astype(np.int64)
    z = {'side_logits': np.zeros((3, 5), np.float32), 'activity_logits': np.zeros((3, 5), np.float32)}
    t = {'side_up': np.array([[1] * 5, [0] * 5, [1] * 5], bool), 'activity': np.ones((3, 5), bool)}
    m = {'side': np.array([[1] * 5, [1] * 5, [0] * 5], bool), 'activity': np.ones((3, 5), bool)}
    prior = {'per_task': {task: {tf: {'probabilities': [.4, .6]} for tf in TIMEFRAMES}
                          for task in ('side', 'activity')}}
    return dict(logits=z, truth=t, masks=m, issue_ns=issues, prior=prior,
                target_start_ns=np.tile(issues[:, None], (1, 5)))


def test_own_masks_unknown_ignored_and_years_add_up():
    args = fixture(); r = summarize(**args)
    assert r['conditional_side_metrics']['per_TF']['M5']['known_count'] == 2
    assert r['activity_metrics']['per_TF']['M5']['known_count'] == 3
    assert r['conditional_side_metrics']['per_TF']['M5']['AUC'] == .5
    assert r['conditional_side_metrics']['per_TF']['M5']['unique_target_starts'] == 2
    for task in ('conditional_side', 'activity'):
        assert sum(y[task + '_metrics']['per_TF']['M5']['known_count']
                   for y in r['per_UTC_year'].values()) == r[task + '_metrics']['per_TF']['M5']['known_count']
    args['truth']['side_up'][2] = False
    assert summarize(**args) == r


@pytest.mark.parametrize('change', ['float_truth', 'bad_clock', 'nonfinite', 'inactive_side', 'bad_prior'])
def test_invalid_inputs_fail(change):
    a = fixture()
    if change == 'float_truth': a['truth']['side_up'] = a['truth']['side_up'].astype(np.float32)
    elif change == 'bad_clock': a['issue_ns'][1] = a['issue_ns'][0]
    elif change == 'nonfinite': a['logits']['activity_logits'][0, 0] = np.nan
    elif change == 'inactive_side': a['truth']['activity'][0, 0] = False
    else: a['prior']['per_task']['side']['M5']['probabilities'] = [0., 1.]
    with pytest.raises(ValueError, match='ACCURACY_BIAS_METRICS_'):
        summarize(**a)


def test_correct_confident_logloss_does_not_cancel():
    r = binary_summary(np.array([40, -40], np.float32), np.array([1, 0], bool),
                       train_positive_prior=.5)
    assert 0 < r['log_loss_mean'] < 1e-16
    assert r['log_loss_mean'] == pytest.approx(math.log1p(math.exp(-40)), rel=1e-14, abs=0)


def test_f64_input_preserves_promoted_f32_results_and_honest_precision():
    a = fixture(); old = summarize(**a)
    a['logits'] = {k: v.astype(np.float64) for k, v in a['logits'].items()}
    new = summarize(**a)
    assert new['probability_score_precision'].startswith('F64 supplied')
    assert old['probability_score_precision'] == 'F32 stored logits, stable F64 sigmoid/logaddexp and accumulation'
    new['probability_score_precision'] = old['probability_score_precision']
    assert new == old
    z = np.array([-2., -1., 1., 2.], np.float32); y = np.array([0, 1, 0, 1], bool)
    assert binary_summary(z, y, train_positive_prior=.6) == binary_summary(z.astype(np.float64), y, train_positive_prior=.6)


def test_f64_rank_is_not_recast_to_f32_or_rounded_probabilities():
    z = np.array([1., 1. + 2e-8], np.float64); y = np.array([False, True])
    assert binary_summary(z, y, train_positive_prior=.5)['AUC'] == 1.
    assert binary_summary(z.astype(np.float32), y, train_positive_prior=.5)['AUC'] == .5
