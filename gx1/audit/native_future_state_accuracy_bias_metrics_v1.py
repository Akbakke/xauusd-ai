"""Paired binary diagnostics only; no model, fitting, thresholds or launch authority."""
from __future__ import annotations
import hashlib
import numpy as np

TIMEFRAMES = ('M5', 'M15', 'H1', 'H4', 'D1')
TASKS = (('conditional_side', 'side_logits', 'side', 'side_up', 'side', 'UP', 'DOWN'),
         ('activity', 'activity_logits', 'activity', 'activity', 'activity', 'ACTIVE', 'FLAT'))


def need(ok, reason):
    if not bool(ok):
        raise ValueError('ACCURACY_BIAS_METRICS_' + reason)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def exact_auc(logits, positive):
    """Mann-Whitney AUC with half credit for exact logit ties, no sigmoid rounding."""
    need(logits.ndim == positive.ndim == 1 and logits.shape == positive.shape
         and positive.dtype == np.bool_ and np.isfinite(logits).all(), 'AUC_INPUT')
    npos = int(positive.sum()); nneg = len(positive) - npos
    if not npos or not nneg:
        return None
    order = np.argsort(logits, kind='stable')
    scores = logits[order]; labels = positive[order]
    starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    positive_counts = np.add.reduceat(labels.astype(np.int64), starts)
    mean_ranks = (starts.astype(np.float64) + 1.0 + ends) / 2.0
    positive_rank_sum = float(np.dot(positive_counts, mean_ranks))
    return (positive_rank_sum - npos * (npos + 1) / 2.0) / (npos * nneg)


def binary_summary(logits, positive, *, train_positive_prior):
    """F32 or F64 supplied logits -> stable F64 probabilities and proper scores."""
    need(logits.dtype in (np.float32, np.float64) and logits.ndim == 1 and positive.dtype == np.bool_
         and positive.shape == logits.shape and np.isfinite(logits).all(), 'BINARY_INPUT')
    q = train_positive_prior
    need(type(q) in (float, int) and np.isfinite(q) and 0 < q < 1, 'TRAIN_PRIOR')
    z = logits.astype(np.float64); y = positive.astype(np.float64); pred = z >= 0
    # exp(-logaddexp(0,-z)) is stable for either sign, including extreme logits.
    p = np.exp(-np.logaddexp(0.0, -z)); n = len(z)
    tp = int((pred & positive).sum()); tn = int((~pred & ~positive).sum())
    fp = int((pred & ~positive).sum()); fn = int((~pred & positive).sum())
    npos = tp + fn; nneg = tn + fp
    recall_pos = tp / npos if npos else None; recall_neg = tn / nneg if nneg else None
    loss = np.logaddexp(0.0, np.where(positive, -z, z))
    brier = (p - y) ** 2
    prior_loss = -(y * np.log(q) + (1.0 - y) * np.log1p(-q))
    prior_brier = (q - y) ** 2
    bins = []
    index = np.minimum((p * 10).astype(np.int64), 9)
    for j in range(10):
        take = index == j; count = int(take.sum())
        mean_p = float(p[take].mean()) if count else None
        rate = float(y[take].mean()) if count else None
        bins.append({'lower': j / 10, 'upper': (j + 1) / 10,
                     'upper_inclusive': j == 9, 'count': count,
                     'mean_probability_positive': mean_p, 'observed_positive_fraction': rate})
    prevalence = npos / n if n else None
    mean_p = float(p.mean()) if n else None
    ece = sum(b['count'] * abs(b['mean_probability_positive'] - b['observed_positive_fraction'])
              for b in bins if b['count']) / n if n else None
    return {'known_count': n, 'true_positive_count': npos, 'true_negative_count': nneg,
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'accuracy': (tp + tn) / n if n else None,
            'recall_positive': recall_pos, 'recall_negative': recall_neg,
            'balanced_accuracy': (recall_pos + recall_neg) / 2
                if recall_pos is not None and recall_neg is not None else None,
            'predicted_positive_count': tp + fp,
            'predicted_positive_fraction': (tp + fp) / n if n else None,
            'observed_positive_fraction': prevalence, 'mean_probability_positive': mean_p,
            'mean_logit': float(z.mean()) if n else None,
            'mean_probability_minus_prevalence': mean_p - prevalence if n else None,
            'AUC': exact_auc(logits, positive),
            'Brier_sum': float(brier.sum()), 'Brier_mean': float(brier.mean()) if n else None,
            'log_loss_sum': float(loss.sum()), 'log_loss_mean': float(loss.mean()) if n else None,
            'TRAIN_prior_positive_probability': float(q),
            'TRAIN_prior_accuracy': (npos if q >= .5 else nneg) / n if n else None,
            'TRAIN_prior_Brier_mean': float(prior_brier.mean()) if n else None,
            'TRAIN_prior_log_loss_mean': float(prior_loss.mean()) if n else None,
            'always_positive_accuracy': prevalence,
            'always_negative_accuracy': nneg / n if n else None,
            'cohort_constant_Brier_lower_bound_descriptive_only': prevalence * (1 - prevalence) if n else None,
            'calibration_ECE_fixed_10_bins': ece, 'calibration_bins': bins}


def summarize(*, logits, truth, masks, issue_ns, prior, target_start_ns=None):
    """Same certified masks per task; unknown observations never become negatives."""
    need(type(logits) is dict and set(logits) == {'side_logits', 'activity_logits'}
         and type(truth) is dict and set(truth) == {'side_up', 'activity'}
         and type(masks) is dict and set(masks) == {'side', 'activity'}, 'KEYS')
    need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64 and issue_ns.ndim == 1
         and len(issue_ns) > 0 and np.all(np.diff(issue_ns) > 0), 'ISSUE_CLOCK')
    rows = len(issue_ns); shape = (rows, len(TIMEFRAMES))
    for group, dtype in ((logits, np.float32), (truth, np.bool_), (masks, np.bool_)):
        need(all(isinstance(x, np.ndarray) and x.shape == shape and (x.dtype == dtype or (group is logits and x.dtype == np.float64))
                 for x in group.values()), 'SHAPE_DTYPE')
    need(all(np.isfinite(x).all() for x in logits.values()), 'NONFINITE_LOGITS')
    need(not np.any(masks['side'] & ~(masks['activity'] & truth['activity'])), 'SIDE_REQUIRES_ACTIVE')
    if target_start_ns is not None:
        need(isinstance(target_start_ns, np.ndarray) and target_start_ns.dtype == np.int64
             and target_start_ns.shape == shape, 'TARGET_CLOCK')
    years = issue_ns.astype('datetime64[ns]').astype('datetime64[Y]').astype(np.int64) + 1970

    def panel(take):
        result = {}
        for task, output_key, mask_key, truth_key, prior_key, positive, negative in TASKS:
            cells = {}
            for k, tf in enumerate(TIMEFRAMES):
                selected = take & masks[mask_key][:, k]
                entry = prior['per_task'][prior_key][tf]
                need(len(entry['probabilities']) == 2
                     and abs(sum(entry['probabilities']) - 1.0) < 1e-12, 'PRIOR_PROBABILITIES')
                cell = binary_summary(logits[output_key][selected, k], truth[truth_key][selected, k],
                                      train_positive_prior=entry['probabilities'][1])
                cell.update(positive_class=positive, negative_class=negative,
                            issue_ns_sha256=digest(issue_ns[selected]),
                            selected_mask_sha256=digest(selected),
                            unique_target_starts=int(np.unique(target_start_ns[selected, k]).size)
                                if target_start_ns is not None else None)
                cells[tf] = cell
            result[task + '_metrics'] = {'per_TF': cells}
        return result

    return {'schema_version': 'gx1_native_future_state_paired_accuracy_bias_metrics_v1',
            'rows': rows, 'issue_ns_sha256': digest(issue_ns),
            'prediction_rule': 'logit>=0; zero ties positive; fixed, not fitted',
            'probability_score_precision': ('F32 stored logits, stable F64 sigmoid/logaddexp and accumulation'
                if all(x.dtype == np.float32 for x in logits.values()) else
                'F64 supplied logits, stable F64 sigmoid/logaddexp and accumulation'),
            'AUC_definition': 'exact logit ranks; half credit for ties; null without both classes',
            'population': 'own certified known mask for each binary task; unknown excluded, never FLAT',
            'reference': 'original frozen TRAIN prior, never refitted to VAL',
            'uncertainty': 'overlapping target windows are dependent; no independent-row confidence claim',
            'calibration': 'ten fixed equal-width bins; last includes 1; descriptive only',
            **panel(np.ones(rows, dtype=np.bool_)),
            'per_UTC_year': {str(year): panel(years == year) for year in np.unique(years)}}
