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


# BEGIN GX1 FROZEN PROFILE REVIEW OPT IN 20261201

def _factorized_log_probabilities(logits):
    need(type(logits) is dict and set(logits) == {'side_logits', 'activity_logits'}, 'REVIEW_KEYS')
    side, activity = logits['side_logits'], logits['activity_logits']
    need(all(isinstance(z, np.ndarray) and z.dtype in (np.float32, np.float64)
             and z.ndim == 2 and z.shape == side.shape and z.shape[1] == len(TIMEFRAMES)
             and np.isfinite(z).all() for z in (side, activity)), 'REVIEW_LOGITS')
    s, a = side.astype(np.float64), activity.astype(np.float64)
    positive_a, negative_a = -np.logaddexp(0., -a), -np.logaddexp(0., a)
    result = np.stack((positive_a - np.logaddexp(0., s), negative_a,
                       positive_a - np.logaddexp(0., -s)), axis=-1)
    need(np.isfinite(result).all(), 'REVIEW_FACTORIZED_NONFINITE')
    return result


def factorized_probabilities(logits):
    """F64 N-by-5-by-3 probabilities in DOWN, FLAT, UP order; no labels or fit."""
    return np.exp(_factorized_log_probabilities(logits))


def _review_weights(starts):
    # Same algebra as native_all_tf_provider_hlc_review_v3._calibration:
    # mean row scores within a target, then equally weight target means.
    groups, inverse, counts = np.unique(starts, return_inverse=True, return_counts=True)
    return (1. / (len(groups) * counts[inverse]) if len(groups) else np.empty(0, np.float64)), len(groups)


def _review_mean(values, weights):
    return float(np.dot(weights, values)) if len(weights) else None


def _review_weighted_auc(z, y, weights):
    positive_mass = float(weights[y].sum()); negative_mass = float(weights[~y].sum())
    if not positive_mass or not negative_mass:
        return None
    order = np.argsort(z, kind='stable'); scores, labels, w = z[order], y[order], weights[order]
    starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    pos = np.add.reduceat(w * labels, starts); neg = np.add.reduceat(w * ~labels, starts)
    negative_before = np.r_[0., np.cumsum(neg)[:-1]]
    return float(np.dot(pos, negative_before + .5 * neg) / (positive_mass * negative_mass))


def _review_binary(z, y, starts, prior_positive):
    row = binary_summary(z, y, train_positive_prior=prior_positive)
    weights, groups = _review_weights(starts)
    p = np.exp(-np.logaddexp(0., -z)); pred = z >= 0; truth = y.astype(np.float64)
    tp = float(weights[pred & y].sum()); tn = float(weights[~pred & ~y].sum())
    fp = float(weights[pred & ~y].sum()); fn = float(weights[~pred & y].sum())
    positive_mass, negative_mass = tp + fn, tn + fp
    rp = tp / positive_mass if positive_mass else None
    rn = tn / negative_mass if negative_mass else None
    mean_p, prevalence = _review_mean(p, weights), _review_mean(truth, weights)
    q = prior_positive
    equal = {'known_count': len(z), 'unique_target_starts': groups,
        'status': 'DESCRIPTIVE' if len(z) else 'UNKNOWN_NO_SUPPORT',
        'confusion_mass': {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn},
        'accuracy': _review_mean((pred == y).astype(np.float64), weights),
        'recall_positive': rp, 'recall_negative': rn,
        'balanced_accuracy': (rp + rn) / 2 if rp is not None and rn is not None else None,
        'AUC': _review_weighted_auc(z, y, weights),
        'mean_probability_positive': mean_p, 'observed_positive_fraction': prevalence,
        'mean_probability_minus_prevalence': mean_p - prevalence if len(z) else None,
        'predicted_positive_fraction': _review_mean(pred.astype(np.float64), weights),
        'Brier_mean': _review_mean((p - truth) ** 2, weights),
        'log_loss_mean': _review_mean(np.logaddexp(0., np.where(y, -z, z)), weights),
        'TRAIN_prior_positive_probability': q,
        'TRAIN_prior_accuracy': _review_mean((y == (q >= .5)).astype(np.float64), weights),
        'TRAIN_prior_Brier_mean': _review_mean((q - truth) ** 2, weights),
        'TRAIN_prior_log_loss_mean': _review_mean(-np.where(y, np.log(q), np.log1p(-q)), weights)}
    return {'row': row, 'equal_target': equal}


def _review_joint(logp, labels, starts, prior_probability):
    n = len(labels); classes = ('DOWN', 'FLAT', 'UP')
    probabilities = np.exp(logp)
    maximum = logp.max(axis=1, keepdims=True)
    unique = (logp == maximum).sum(axis=1) == 1
    predicted = np.where(unique, logp.argmax(axis=1), -1)
    truth_probability = np.eye(3, dtype=np.float64)[labels]
    loss = -logp[np.arange(n), labels]
    brier = ((probabilities - truth_probability) ** 2).sum(axis=1)
    prior_loss = -np.log(prior_probability[labels])
    prior_brier = ((prior_probability - truth_probability) ** 2).sum(axis=1)
    prior_unique = int((prior_probability == prior_probability.max()).sum()) == 1
    prior_predicted = int(prior_probability.argmax()) if prior_unique else -1
    equal_weights, groups = _review_weights(starts)
    result = {}
    for name, weights in (('row', np.full(n, 1. / n) if n else np.empty(0, np.float64)),
                          ('equal_target', equal_weights)):
        confusion = [[float(weights[(labels == i) & (predicted == j)].sum()) for j in range(3)] for i in range(3)]
        recall = {}
        for i, label in enumerate(classes):
            mass = float(weights[labels == i].sum())
            recall[label] = confusion[i][i] / mass if mass else None
        cell = {'known_count': n, 'unique_target_starts': groups,
            'status': 'DESCRIPTIVE' if n else 'UNKNOWN_NO_SUPPORT',
            'confusion_mass': confusion,
            'true_class_fraction': {label: float(weights[labels == i].sum()) if n else None for i, label in enumerate(classes)},
            'predicted_class_fraction': {label: float(weights[predicted == i].sum()) if n else None for i, label in enumerate(classes)},
            'exact_argmax_tie_mass': float(weights[~unique].sum()) if n else None,
            'recall_per_class': recall,
            'balanced_accuracy': sum(recall.values()) / 3 if all(x is not None for x in recall.values()) else None,
            'accuracy': _review_mean((predicted == labels).astype(np.float64), weights),
            'mean_probability': {label: _review_mean(probabilities[:, i], weights) for i, label in enumerate(classes)},
            'Brier_mean': _review_mean(brier, weights), 'log_loss_mean': _review_mean(loss, weights),
            'TRAIN_prior_probability': dict(zip(classes, prior_probability.tolist())),
            'TRAIN_prior_Brier_mean': _review_mean(prior_brier, weights),
            'TRAIN_prior_log_loss_mean': _review_mean(prior_loss, weights),
            'TRAIN_prior_accuracy': _review_mean((labels == prior_predicted).astype(np.float64), weights)}
        if name == 'row':
            cell.update(confusion_counts=[[int(((labels == i) & (predicted == j)).sum()) for j in range(3)] for i in range(3)],
                true_class_counts={label: int((labels == i).sum()) for i, label in enumerate(classes)},
                predicted_class_counts={label: int((predicted == i).sum()) for i, label in enumerate(classes)},
                exact_argmax_tie_count=int((~unique).sum()),
                ties_by_true_class={label: int(((labels == i) & ~unique).sum()) for i, label in enumerate(classes)})
        result[name] = cell
    return result


def review_frozen_profile(*, logits, truth, masks, issue_ns, prior, target_start_ns,
                          target_validity_ns=None, fold_upper_ns=None):
    """Opt-in F64 frozen-function review; legacy summarize() remains unchanged.

    Time blocks use UTC ISSUE year/month, unlike V3's target-start-year panels.
    Target starts only group issue-specific row scores; labels/logits are never
    collapsed. Optional genuine validity times/cutoff prove temporal immaturity,
    not observation completeness. Caller authenticates input/provenance files.
    """
    logp = _factorized_log_probabilities(logits)
    need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64 and issue_ns.ndim == 1
         and len(issue_ns) > 0 and np.all(np.diff(issue_ns) > 0), 'REVIEW_ISSUE_CLOCK')
    rows = len(issue_ns); shape = (rows, len(TIMEFRAMES))
    need(logp.shape[:2] == shape and type(truth) is dict and set(truth) == {'side_up', 'activity'}
         and type(masks) is dict and set(masks) == {'side', 'activity'}, 'REVIEW_TRUTH_KEYS')
    need(all(isinstance(x, np.ndarray) and x.dtype == np.bool_ and x.shape == shape
             for group in (truth, masks) for x in group.values()), 'REVIEW_TRUTH_SHAPE_DTYPE')
    need(not np.any(masks['side'] & ~(masks['activity'] & truth['activity'])), 'REVIEW_SIDE_REQUIRES_ACTIVE')
    need(isinstance(target_start_ns, np.ndarray) and target_start_ns.dtype == np.int64
         and target_start_ns.shape == shape, 'REVIEW_TARGET_CLOCK')
    need(np.all(target_start_ns[masks['activity']] >= np.broadcast_to(issue_ns[:, None], shape)[masks['activity']]),
         'REVIEW_KNOWN_FULLY_FUTURE_TARGET')
    need((target_validity_ns is None) == (fold_upper_ns is None), 'REVIEW_MATURITY_PAIR')
    present = cutoff_mature = None
    if target_validity_ns is not None:
        need(isinstance(target_validity_ns, np.ndarray) and target_validity_ns.dtype == np.int64
             and target_validity_ns.shape == shape and type(fold_upper_ns) is int, 'REVIEW_MATURITY_INPUT')
        # Native objective._native_future_state_truth uses the same closed-M5
        # clock and exact absent-target sentinel; this is not a calendar proof.
        tick = 300_000_000_000
        need(fold_upper_ns > 0 and fold_upper_ns % tick == 0 and np.all(issue_ns > 0)
             and np.all(issue_ns < fold_upper_ns) and np.all(issue_ns % tick == 0), 'REVIEW_MATURITY_CUTOFF')
        present = target_start_ns >= 0
        need(np.all(target_start_ns[~present] == -1) and np.all(target_validity_ns[~present] == -1)
             and np.array_equal(present, target_validity_ns >= 0)
             and np.all(target_start_ns[present] >= np.broadcast_to(issue_ns[:, None], shape)[present])
             and np.all(target_start_ns[present] % tick == 0)
             and np.all(target_validity_ns[present] % tick == 0)
             and np.all(target_validity_ns[present] > target_start_ns[present]), 'REVIEW_VALIDITY_CLOCK')
        cutoff_mature = present & (target_validity_ns < fold_upper_ns)
        need(not np.any(masks['activity'] & ~cutoff_mature), 'REVIEW_KNOWN_IMMATURE')
    prior_probability = {}
    for task in ('side', 'activity'):
        prior_probability[task] = []
        for tf in TIMEFRAMES:
            probabilities = prior['per_task'][task][tf]['probabilities']
            need(len(probabilities) == 2 and all(type(x) in (int, float) and np.isfinite(x) and 0 < x < 1 for x in probabilities)
                 and abs(sum(probabilities) - 1.) < 1e-12, 'REVIEW_FROZEN_PRIOR')
            prior_probability[task].append(float(probabilities[1]))
    side_z = logits['side_logits'].astype(np.float64, copy=False)
    activity_z = logits['activity_logits'].astype(np.float64, copy=False)
    qa_all = np.array(prior_probability['activity'], np.float64)
    qs_all = np.array(prior_probability['side'], np.float64)
    partial_all = np.logaddexp(0., np.where(truth['activity'], -activity_z, activity_z)) + np.where(
        masks['side'], np.logaddexp(0., np.where(truth['side_up'], -side_z, side_z)), 0.)
    reference_all = -np.where(truth['activity'], np.log(qa_all), np.log1p(-qa_all)) - np.where(
        masks['side'], np.where(truth['side_up'], np.log(qs_all), np.log1p(-qs_all)), 0.)
    flat_all = masks['activity'] & ~truth['activity']
    labels_all = np.full(shape, -1, np.int8)
    labels_all[flat_all] = 1
    labels_all[masks['side'] & ~truth['side_up']] = 0
    labels_all[masks['side'] & truth['side_up']] = 2
    dates = issue_ns.astype('datetime64[ns]')
    issue_year = dates.astype('datetime64[Y]'); issue_month = dates.astype('datetime64[M]')
    all_months = np.arange(issue_month.min().astype(np.int64), issue_month.max().astype(np.int64) + 1).astype('datetime64[M]')
    all_years = np.arange(issue_year.min().astype(np.int64), issue_year.max().astype(np.int64) + 1).astype('datetime64[Y]')

    def panel(take):
        out = {name: {'per_TF': {}} for name in ('conditional_side_metrics', 'activity_metrics', 'joint_state_metrics', 'partial_likelihood', 'support')}
        for j, tf in enumerate(TIMEFRAMES):
            starts = target_start_ns[:, j]; activity_known = masks['activity'][:, j]; side_known = masks['side'][:, j]
            active = truth['activity'][:, j]; up = truth['side_up'][:, j]
            a, s = activity_z[:, j], side_z[:, j]
            qa, qs = prior_probability['activity'][j], prior_probability['side'][j]
            for name, z, y, selected, q in (
                ('conditional_side_metrics', s, up, take & side_known, qs),
                ('activity_metrics', a, active, take & activity_known, qa)):
                cell = _review_binary(z[selected], y[selected], starts[selected], q)
                cell.update(selected_mask_sha256=digest(selected), issue_ns_sha256=digest(issue_ns[selected]))
                out[name]['per_TF'][tf] = cell
            flat = flat_all[:, j]; singleton = flat | side_known; selected = take & singleton
            cell = _review_joint(logp[selected, j], labels_all[selected, j], starts[selected], np.array([qa * (1 - qs), 1 - qa, qa * qs], np.float64))
            cell.update(selected_mask_sha256=digest(selected), issue_ns_sha256=digest(issue_ns[selected]))
            out['joint_state_metrics']['per_TF'][tf] = cell
            selected = take & activity_known
            partial, reference = partial_all[:, j], reference_all[:, j]
            weights, groups = _review_weights(starts[selected]); n = int(selected.sum())
            out['partial_likelihood']['per_TF'][tf] = {'known_activity_count': n, 'unique_target_starts': groups,
                'row': {'log_loss_mean': float(partial[selected].mean()) if n else None,
                        'TRAIN_prior_log_loss_mean': float(reference[selected].mean()) if n else None},
                'equal_target': {'log_loss_mean': _review_mean(partial[selected], weights),
                                 'TRAIN_prior_log_loss_mean': _review_mean(reference[selected], weights)}}
            support = {'issue_rows': int(take.sum()), 'known_activity': int((take & activity_known).sum()),
                'unknown_activity': int((take & ~activity_known).sum()), 'known_side': int((take & side_known).sum()),
                'known_flat': int((take & flat).sum()), 'known_singleton_state': int((take & singleton).sum()),
                'active_unknown_side': int((take & activity_known & active & ~side_known).sum()),
                'unresolved_state': int((take & ~singleton).sum())}
            if present is None:
                support['temporal_maturity'] = {'status': 'NOT_AVAILABLE_NO_VALIDITY_AND_CUTOFF'}
            else:
                support['temporal_maturity'] = {'status': 'DERIVED_FROM_SUPPLIED_VALIDITY_AND_STRICT_CUTOFF',
                    'target_present': int((take & present[:, j]).sum()), 'target_not_present': int((take & ~present[:, j]).sum()),
                    'cutoff_mature': int((take & cutoff_mature[:, j]).sum()),
                    'cutoff_immature': int((take & present[:, j] & ~cutoff_mature[:, j]).sum()),
                    'cutoff_mature_unknown_activity': int((take & cutoff_mature[:, j] & ~activity_known).sum())}
            out['support']['per_TF'][tf] = support
        return out

    return {'schema_version': 'gx1_native_frozen_profile_review_v1', 'rows': rows,
        'issue_ns_sha256': digest(issue_ns), 'target_start_ns_sha256': digest(target_start_ns),
        'score_precision': 'F64 probabilities/log-probabilities, ranks and accumulation; no F32 recast',
        'class_order': ['DOWN', 'FLAT', 'UP'],
        'factorization': 'DOWN=a*(1-s), FLAT=1-a, UP=a*s; known FLAT or certified SIDE for singleton scores',
        'joint_prediction_rule': 'unique argmax of stable F64 factorized log-probabilities; exact ties unassigned and incorrect',
        'joint_Brier_definition': 'sum of three squared probability errors, no division by3',
        'partial_likelihood': 'known activity BCE plus certified side BCE; denominator known activity support',
        'equal_target_weighting': 'for decomposable scores, average row scores per target_start_ns then average target means; never mean logits/labels',
        'AUC_definition': {'row': 'exact logit ranks, half credit for ties',
            'equal_target': 'weighted positive-negative pairwise AUC with own-support target-unit row weights; not mean per-target AUC'},
        'timeblock_clock': 'UTC_issue_ns', 'timeblock_policy': 'all calendar issue years/months from first through last issue; empty blocks/support retained',
        'V3_difference': 'V3 review used target-start-year blocks; this explicit opt-in review uses issue-time blocks',
        'reference': 'original frozen TRAIN prior, no refit/fit/threshold selection',
        'profile_role': 'frozen prediction-function review, not NN factory INITIAL, independent generalization or trading accuracy',
        'uncertainty': 'target/time blocks and TF remain dependent; no independent-row confidence interval',
        'maturity_input': {'status': 'NOT_AVAILABLE'} if target_validity_ns is None else
            {'status': 'SUPPLIED_VALIDITY_AND_CUTOFF', 'validity_ns_sha256': digest(target_validity_ns), 'fold_upper_ns': fold_upper_ns,
             'validation_scope': 'canonical M5 clock consistency; caller authenticates full target contract, duration and observation provenance'},
        'pooled': panel(np.ones(rows, np.bool_)),
        'per_UTC_year': {str(year): panel(issue_year == year) for year in all_years},
        'per_UTC_month': {str(month): panel(issue_month == month) for month in all_months}}
# END GX1 FROZEN PROFILE REVIEW OPT IN 20261201
