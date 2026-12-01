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


# BEGIN GX1 FROZEN PROFILE REVIEW TESTS 20261201
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import (
    factorized_probabilities, review_frozen_profile,
)


def review_fixture():
    issues = np.array(['2025-12-31T23:30', '2025-12-31T23:35', '2026-01-01T00:00',
                       '2026-01-01T00:05', '2026-01-01T00:10', '2026-01-01T00:15'],
                      'datetime64[ns]').astype(np.int64)
    a = np.array([-math.log(4), math.log(4), math.log(4), math.log(4), -1000., math.log(4)], np.float64)
    s = np.array([0., -math.log(3), math.log(3), 1000., 1000., 0.], np.float64)
    starts = issues[-1] + np.array([1, 1, 2, 2, -1, 3], np.int64) * 86400000000000
    starts[4] = -1
    return {'logits': {'side_logits': np.tile(s[:, None], (1, 5)),
                       'activity_logits': np.tile(a[:, None], (1, 5))},
        'truth': {'activity': np.tile(np.array([0, 1, 1, 1, 0, 1], bool)[:, None], (1, 5)),
                  'side_up': np.tile(np.array([0, 0, 1, 0, 0, 1], bool)[:, None], (1, 5))},
        'masks': {'activity': np.tile(np.array([1, 1, 1, 1, 0, 1], bool)[:, None], (1, 5)),
                  'side': np.tile(np.array([0, 1, 1, 0, 0, 1], bool)[:, None], (1, 5))},
        'issue_ns': issues, 'target_start_ns': np.tile(starts[:, None], (1, 5)),
        'prior': {'per_task': {task: {tf: {'probabilities': [.4, .6]} for tf in TIMEFRAMES}
                               for task in ('side', 'activity')}}}


def test_review_is_opt_in_and_legacy_source_bytes_are_unchanged():
    import hashlib
    from pathlib import Path
    import gx1.audit.native_future_state_accuracy_bias_metrics_v1 as owner
    prefix = Path(owner.__file__).read_bytes().split(b'\n\n# BEGIN GX1 FROZEN PROFILE REVIEW OPT IN 20261201')[0]
    assert hashlib.sha256(prefix).hexdigest() == 'e0dde7e685dbc77539f8743b3312d962c22dc8c4bfbb258bc5fec311199db805'
    for dtype in (np.float32, np.float64):
        a = fixture(); a['logits'] = {k: z.astype(dtype) for k, z in a['logits'].items()}
        before = summarize(**a)
        snapshots = {id(x): x.tobytes() for group in (a['logits'], a['truth'], a['masks']) for x in group.values()}
        review_frozen_profile(**a)
        assert summarize(**a) == before
        assert {id(x): x.tobytes() for group in (a['logits'], a['truth'], a['masks']) for x in group.values()} == snapshots
        assert 'joint_state_metrics' not in before and 'per_UTC_month' not in before


def test_factorized_f64_probabilities_and_stable_extreme_log_loss():
    a = review_fixture(); p = factorized_probabilities(a['logits'])
    assert p.dtype == np.float64 and p.shape == (6, 5, 3)
    assert p[0, 0] == pytest.approx([.1, .8, .1])
    assert p[1, 0] == pytest.approx([.6, .2, .2])
    assert p[2, 0] == pytest.approx([.2, .2, .6])
    assert np.allclose(p.sum(axis=-1), 1., rtol=0, atol=3e-16)
    a['logits']['activity_logits'][:] = -1000.; a['logits']['side_logits'][:] = -1000.
    r = review_frozen_profile(**a)['pooled']['joint_state_metrics']['per_TF']['M5']['row']
    assert math.isfinite(r['log_loss_mean']) and r['log_loss_mean'] == pytest.approx(1250.)


def test_joint_confusion_exact_ties_partial_likelihood_and_manual_group_oracle():
    a = review_fixture(); r = review_frozen_profile(**a)['pooled']
    j = r['joint_state_metrics']['per_TF']['M5']; row, eq = j['row'], j['equal_target']
    assert row['known_count'] == 4 and row['accuracy'] == .75
    assert row['confusion_counts'] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert row['exact_argmax_tie_count'] == 1 and row['ties_by_true_class']['UP'] == 1
    assert row['recall_per_class'] == {'DOWN': 1., 'FLAT': 1., 'UP': .5}
    assert row['balanced_accuracy'] == pytest.approx(5 / 6)
    assert row['Brier_mean'] == pytest.approx((.06 + .24 + .24 + .56) / 4)
    assert eq['unique_target_starts'] == 3 and eq['accuracy'] == pytest.approx(2 / 3)
    assert eq['Brier_mean'] == pytest.approx((.15 + .24 + .56) / 3)
    assert eq['log_loss_mean'] == pytest.approx((-.5 * (math.log(.8) + math.log(.6)) - math.log(.6) - math.log(.4)) / 3)
    partial = r['partial_likelihood']['per_TF']['M5']
    assert partial['known_activity_count'] == 5
    assert partial['row']['log_loss_mean'] == pytest.approx(-(2 * math.log(.8) + 2 * math.log(.6) + math.log(.4)) / 5)
    assert r['support']['per_TF']['M5']['active_unknown_side'] == 1
    assert r['support']['per_TF']['M5']['unresolved_state'] == 2
    assert r['support']['per_TF']['M5']['temporal_maturity'] == {'status': 'NOT_AVAILABLE_NO_VALIDITY_AND_CUTOFF'}


def test_unknown_truth_is_not_flat_and_each_tf_uses_its_own_masks():
    a = review_fixture(); before = review_frozen_profile(**a)
    a['truth']['side_up'][3:] = ~a['truth']['side_up'][3:]
    a['truth']['side_up'][5] = ~a['truth']['side_up'][5]  # Undo changed known row.
    a['truth']['activity'][4] = True
    assert review_frozen_profile(**a) == before
    a['masks']['side'][2, 1] = False
    r = review_frozen_profile(**a)['pooled']
    assert r['joint_state_metrics']['per_TF']['M15']['row']['known_count'] == 3
    assert r['joint_state_metrics']['per_TF']['M5']['row']['known_count'] == 4
    assert r['activity_metrics']['per_TF']['M15']['row']['known_count'] == 5


def test_equal_target_scores_keep_conflicting_issue_labels_and_weighted_auc():
    a = fixture(); n = 4
    issues = np.arange(n, dtype=np.int64) * 300000000000 + int(a['issue_ns'][0])
    a['issue_ns'] = issues
    a['logits'] = {'side_logits': np.tile(np.array([-2., -1., 0., 1.])[:, None], (1, 5)),
                   'activity_logits': np.zeros((n, 5), np.float64)}
    a['truth'] = {'side_up': np.tile(np.array([0, 1, 0, 1], bool)[:, None], (1, 5)),
                  'activity': np.ones((n, 5), bool)}
    a['masks'] = {k: np.ones((n, 5), bool) for k in ('side', 'activity')}
    a['target_start_ns'] = np.tile((issues[-1] + np.array([1, 1, 1, 2]) * 300000000000)[:, None], (1, 5))
    c = review_frozen_profile(**a)['pooled']['conditional_side_metrics']['per_TF']['M5']
    assert c['row']['AUC'] == .75 and c['equal_target']['AUC'] == pytest.approx(.875)
    z = np.array([-2., -1., 0., 1.]); y = np.array([0, 1, 0, 1]); w = np.array([1/6, 1/6, 1/6, 1/2])
    manual = sum(float(wi) * math.log1p(math.exp(float(-zi if yi else zi))) for wi, zi, yi in zip(w, z, y))
    assert c['equal_target']['log_loss_mean'] == pytest.approx(manual)
    assert c['equal_target']['observed_positive_fraction'] == pytest.approx(2 / 3)


def test_review_f64_rank_does_not_create_f32_ties():
    a = fixture(); a['logits'] = {k: z.astype(np.float64) for k, z in a['logits'].items()}
    a['logits']['side_logits'][0] = 1. + 2e-8; a['logits']['side_logits'][1] = 1.
    c = review_frozen_profile(**a)['pooled']['conditional_side_metrics']['per_TF']['M5']
    assert c['row']['AUC'] == c['equal_target']['AUC'] == 1.


def test_review_issue_month_year_panels_retain_empty_calendar_months():
    a = fixture(); a['issue_ns'] = np.array(['2025-12-31', '2026-02-01', '2026-02-02'], 'datetime64[ns]').astype(np.int64)
    a['target_start_ns'] = np.tile(a['issue_ns'][:, None], (1, 5))
    r = review_frozen_profile(**a)
    assert r['timeblock_clock'] == 'UTC_issue_ns'
    assert list(r['per_UTC_year']) == ['2025', '2026']
    assert list(r['per_UTC_month']) == ['2025-12', '2026-01', '2026-02']
    for task in ('conditional_side_metrics', 'activity_metrics', 'joint_state_metrics'):
        assert sum(x[task]['per_TF']['M5']['row']['known_count'] for x in r['per_UTC_month'].values()) == r['pooled'][task]['per_TF']['M5']['row']['known_count']
        empty = r['per_UTC_month']['2026-01'][task]['per_TF']['M5']
        assert empty['row']['accuracy'] is None and empty['equal_target']['Brier_mean'] is None


def test_genuine_validity_cutoff_counts_immature_without_guessing_unknown():
    a = review_fixture(); starts = a['target_start_ns']; validity = np.where(starts >= 0, starts + 300000000000, -1)
    cutoff = int(validity.max() + 86400000000000)
    starts[4] = cutoff - 300000000000; validity[4] = cutoff
    r = review_frozen_profile(**a, target_validity_ns=validity, fold_upper_ns=cutoff)
    s = r['pooled']['support']['per_TF']['M5']['temporal_maturity']
    assert s['cutoff_immature'] == 1 and s['cutoff_mature'] == 5 and s['target_present'] == 6
    assert r['maturity_input']['fold_upper_ns'] == cutoff


@pytest.mark.parametrize('change', ['maturity_pair', 'bool_cutoff', 'known_immature', 'validity_presence',
                                  'absent_sentinel', 'unknown_past_target', 'nonpositive_cutoff', 'off_grid_cutoff',
                                  'issue_after_cutoff', 'past_known_target', 'side_unknown_activity', 'side_inactive', 'nonfinite'])
def test_review_invalid_metadata_and_masks_fail_closed(change):
    a = review_fixture(); extra = {}
    if change in ('maturity_pair', 'bool_cutoff', 'known_immature', 'validity_presence',
                  'absent_sentinel', 'unknown_past_target', 'nonpositive_cutoff', 'off_grid_cutoff', 'issue_after_cutoff'):
        validity = np.where(a['target_start_ns'] >= 0, a['target_start_ns'] + 300000000000, -1)
        cutoff = int(validity.max() + 86400000000000)
        extra = {'target_validity_ns': validity, 'fold_upper_ns': cutoff}
        if change == 'maturity_pair': extra.pop('fold_upper_ns')
        elif change == 'bool_cutoff': extra['fold_upper_ns'] = True
        elif change == 'known_immature': validity[0] = cutoff
        elif change == 'absent_sentinel': a['target_start_ns'][4] = -2; validity[4] = -3
        elif change == 'unknown_past_target':
            a['target_start_ns'][4] = a['issue_ns'][4] - 300000000000; validity[4] = a['issue_ns'][4] + 300000000000
        elif change == 'nonpositive_cutoff': extra['fold_upper_ns'] = 0
        elif change == 'off_grid_cutoff': extra['fold_upper_ns'] = cutoff + 1
        elif change == 'issue_after_cutoff': extra['fold_upper_ns'] = int(a['issue_ns'][0])
        else: validity[4] = cutoff
    elif change == 'past_known_target': a['target_start_ns'][0] = a['issue_ns'][0] - 1
    elif change == 'side_unknown_activity': a['masks']['activity'][1] = False
    elif change == 'side_inactive': a['truth']['activity'][1] = False
    else: a['logits']['activity_logits'][0, 0] = np.nan
    with pytest.raises(ValueError, match='ACCURACY_BIAS_METRICS_'):
        review_frozen_profile(**a, **extra)


def test_review_zero_and_one_class_support_is_unknown_not_renormalized():
    a = review_fixture(); a['masks'] = {k: np.zeros((6, 5), bool) for k in ('side', 'activity')}
    r = review_frozen_profile(**a)['pooled']
    for task in ('conditional_side_metrics', 'activity_metrics', 'joint_state_metrics'):
        for weighting in ('row', 'equal_target'):
            assert r[task]['per_TF']['M5'][weighting]['accuracy'] is None
    assert r['support']['per_TF']['M5']['unresolved_state'] == 6
    a['masks']['activity'][:] = True; a['truth']['activity'][:] = False
    a['target_start_ns'][:] = a['issue_ns'][-1] + 86400000000000
    c = review_frozen_profile(**a)['pooled']['joint_state_metrics']['per_TF']['M5']['row']
    assert c['true_class_counts'] == {'DOWN': 0, 'FLAT': 6, 'UP': 0}
    assert c['balanced_accuracy'] is None and math.isfinite(c['Brier_mean'])
# END GX1 FROZEN PROFILE REVIEW TESTS 20261201
