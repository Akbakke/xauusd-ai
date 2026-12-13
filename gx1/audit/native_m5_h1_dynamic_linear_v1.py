"""Fold-local, two-head H1 linear control over the native dynamic state labels."""

import warnings

import numpy as np
from scipy.special import expit, logit

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import digest, exact_auc
from gx1.contracts.entry_direction_probability_reference_v1 import (
    SKLEARN_VERSION,
    fixed_direction_probability_config,
)


_LABELS = (
    "state_activity", "state_activity_known", "state_up", "state_direction_known",
    "current_activity", "current_activity_known", "current_up", "current_direction_known",
)
_CLASSES = ("QUIET", "DOWN", "UP")
_PERSISTENCE_STATES = ("UNKNOWN", "QUIET", "ACTIVE_SIDE_UNKNOWN", "DOWN", "UP")
# A single prior pseudo-observation prevents a known current state's zero
# frequency from implying certainty. UNKNOWN uses the whole prefix prior.
_PERSISTENCE_PRIOR_STRENGTH = 1.0
_MATRIX_CHUNK_ROWS = 4096


def recipe():
    return {
        "solver": fixed_direction_probability_config(),
        "sklearn_version": SKLEARN_VERSION,
        "feature_scaling": "unweighted_standard_scaler_fit_on_entire_mature_prefix",
        "incremental_scaler_chunk_rows": _MATRIX_CHUNK_ROWS,
        "class_reweighting": False,
        "activity_estimand": "P(ACTIVE | issue_features) on known dynamic activity",
        "side_estimand": "P(UP | ACTIVE, issue_features) on known dynamic activity and side",
        "prior": "unweighted_mature_prefix_class_frequency_per_estimand",
        "persistence": "mature_prefix_empirical_transition_conditioned_on_causal_current_H1_state",
        "persistence_prior_strength": _PERSISTENCE_PRIOR_STRENGTH,
        "persistence_unknown_state_uses_prior": True,
    }


def _require(ok, reason):
    if not ok:
        raise ValueError("H1_DYNAMIC_LINEAR_" + reason)


def _indices(take, n):
    _require(isinstance(take, np.ndarray) and take.ndim == 1 and take.size > 0
             and np.issubdtype(take.dtype, np.integer) and take[0] >= 0 and take[-1] < n
             and bool((take[1:] > take[:-1]).all()), "SORTED_UNIQUE_ROW_INDEX")


def _masks(labels, rows):
    activity = labels["state_activity"][rows]
    known = labels["state_activity_known"][rows]
    side_known = labels["state_direction_known"][rows]
    active = known & activity
    quiet = known & ~activity
    side = active & side_known
    up = labels["state_up"][rows]
    return active, quiet, side, up


def _current_state(labels):
    activity = labels["current_activity"]
    known = labels["current_activity_known"]
    side_known = labels["current_direction_known"]
    up = labels["current_up"]
    active = known & activity
    states = np.zeros(len(activity), dtype=np.int8)
    states[known & ~activity] = 1
    states[active & ~side_known] = 2
    states[active & side_known & ~up] = 3
    states[active & side_known & up] = 4
    return states


def _scaled_rows(matrix, rows, scaler):
    """One compact F64 optimizer matrix, avoiding a second full dtype conversion."""
    values = np.empty((len(rows), matrix.shape[1]), dtype=np.float64)
    for start in range(0, len(rows), _MATRIX_CHUNK_ROWS):
        block = slice(start, start + _MATRIX_CHUNK_ROWS)
        np.subtract(matrix[rows[block]], scaler.mean_, out=values[block])
        values[block] /= scaler.scale_
    return values


def _fit_head(matrix, labels, fit_rows, selected, score_rows, scaler):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    target = labels[fit_rows][selected]
    counts = np.bincount(target, minlength=2)
    _require(bool((counts > 0).all()), "FIT_REQUIRES_BOTH_LABELS")
    training = _scaled_rows(matrix, fit_rows[selected], scaler)
    model = LogisticRegression(**fixed_direction_probability_config())
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(training, target)
    convergence_warnings = [str(warning.message) for warning in recorded
                            if issubclass(warning.category, ConvergenceWarning)]
    for warning in recorded:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn(warning.message, warning.category)
    del training
    _require(np.array_equal(model.classes_, [False, True]), "BINARY_CLASS_AXIS")
    estimate = np.empty(len(score_rows), dtype=np.float64)
    for start in range(0, len(score_rows), _MATRIX_CHUNK_ROWS):
        block = slice(start, start + _MATRIX_CHUNK_ROWS)
        estimate[block] = model.decision_function(_scaled_rows(matrix, score_rows[block], scaler))
    _require(bool(np.isfinite(estimate).all()), "FINITE_SCORE_LOGITS")
    return estimate, {
        "negative": int(counts[0]), "positive": int(counts[1]),
        "converged": not convergence_warnings, "convergence_warnings": convergence_warnings,
        "n_iter": int(model.n_iter_[0]), "coefficients_sha256": digest(model.coef_),
        "intercept_sha256": digest(model.intercept_),
    }


def _prior_and_persistence(positive, prefix_states, score_states):
    prior = float(positive.mean())
    _require(0 < prior < 1, "NONDEGENERATE_PREFIX_PRIOR")
    count = np.bincount(prefix_states, minlength=len(_PERSISTENCE_STATES))
    positives = np.bincount(prefix_states[positive], minlength=len(_PERSISTENCE_STATES))
    rate = (positives + _PERSISTENCE_PRIOR_STRENGTH * prior) / (count + _PERSISTENCE_PRIOR_STRENGTH)
    rate[0] = prior
    return np.full(len(score_states), logit(prior)), logit(rate)[score_states], {
        "prior_probability": prior,
        "persistence": {key: {"known_outcomes": int(n), "positive_outcomes": int(k),
                              "positive_probability": float(p)}
                        for key, n, k, p in zip(_PERSISTENCE_STATES, count, positives, rate)},
    }


def _proper(nll, brier):
    n = len(nll)
    return {
        "known": n, "NLL": float(nll.mean()) if n else None, "Brier": float(brier.mean()) if n else None,
        "NLL_sum": float(nll.sum()), "Brier_sum": float(brier.sum()),
    }


def _recall(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _binary(logits, positive):
    from sklearn.metrics import average_precision_score

    probability = expit(logits)
    won = int(positive.sum())
    lost = len(positive) - won
    auc = exact_auc(logits, positive)
    if auc is None:
        ap_up = ap_down = None
    else:
        ap_up = float(average_precision_score(positive, logits))
        ap_down = float(average_precision_score(~positive, -logits))
    return {
        **_proper(np.logaddexp(0.0, np.where(positive, -logits, logits)), (probability - positive) ** 2),
        "positive": won, "negative": lost, "comparable_pairs": won * lost,
        "positive_fraction": _recall(won, len(positive)),
        "mean_probability": float(probability.mean()) if len(probability) else None,
        "positive_AUC": auc, "negative_AUC": auc,
        "positive_AP": ap_up, "negative_AP": ap_down,
        "positive_recall_at_0_5": _recall(np.count_nonzero(positive & (logits > 0)), won),
        "negative_recall_at_0_5": _recall(np.count_nonzero(~positive & (logits < 0)), lost),
        "ties_at_0_5": int(np.count_nonzero(logits == 0)),
    }


def _joint(activity_logit, up_logit, quiet, side, up):
    from sklearn.metrics import average_precision_score

    # QUIET is resolved by known activity. Active UP/DOWN requires both masks.
    resolved = quiet | side
    a, s = activity_logit[resolved], up_logit[resolved]
    log_active = -np.logaddexp(0.0, -a)
    logp = np.column_stack((
        -np.logaddexp(0.0, a),
        log_active - np.logaddexp(0.0, s),
        log_active - np.logaddexp(0.0, -s),
    ))
    truth = np.where(quiet[resolved], 0, np.where(up[resolved], 2, 1))
    prediction = np.argmax(logp, axis=1)
    prediction[(logp == logp.max(axis=1, keepdims=True)).sum(axis=1) != 1] = 3
    confusion = np.bincount(truth * 4 + prediction, minlength=12).reshape(3, 4)
    nll = -logp[np.arange(len(truth)), truth]
    brier = np.square(np.exp(logp) - np.eye(3)[truth]).sum(axis=1)
    one_vs_rest = {}
    for i, key in enumerate(_CLASSES):
        positive = truth == i
        n_pos = int(positive.sum())
        n_neg = len(positive) - n_pos
        one_vs_rest[key] = {
            "positive": n_pos, "negative": n_neg, "comparable_pairs": n_pos * n_neg,
            "prevalence": _recall(n_pos, len(positive)),
            "AUC": exact_auc(logp[:, i], positive),
            "AP": float(average_precision_score(positive, logp[:, i])) if n_pos and n_neg else None,
        }
    return {
        **_proper(nll, brier),
        "truth_axis": list(_CLASSES), "prediction_axis": [*_CLASSES, "TIE"],
        "confusion": confusion.tolist(),
        "one_vs_rest": one_vs_rest,
        "recall_at_argmax": {k: _recall(confusion[i, i], confusion[i].sum()) for i, k in enumerate(_CLASSES)},
        "prediction_share_at_argmax": {k: _recall(confusion[:, i].sum(), len(truth))
                                       for i, k in enumerate((*_CLASSES, "TIE"))},
        "accuracy_at_argmax": _recall(np.trace(confusion[:, :3]), len(truth)),
    }


def _summarize(logits, masks, section):
    activity_logit, up_logit = (x[section] for x in logits)
    active, quiet, side, up = (m[section] for m in masks)
    known = active | quiet
    return {
        "activity": _binary(activity_logit[known], active[known]),
        "side": _binary(up_logit[side], up[side]),
        "joint": _joint(activity_logit, up_logit, quiet, side, up),
    }


def _support(masks, section):
    active, quiet, side, up = (m[section] for m in masks)
    return {
        "rows": len(active), "QUIET": int(quiet.sum()), "activity_UNKNOWN": int((~(active | quiet)).sum()),
        "active_side_UNKNOWN": int((active & ~side).sum()),
        "UP": int((side & up).sum()), "DOWN": int((side & ~up).sum()),
    }


def fit_and_score_fold(features, labels, fit_rows, score_rows, *, block_ids):
    """Fit once on a caller-bound mature prefix and compare three frozen arms.

    The caller binds authoritative issue/target timestamps and embargo; these
    masks select only observable outcomes, never feature input or score rows.
    """
    import sklearn
    from sklearn.preprocessing import StandardScaler

    _require(sklearn.__version__ == SKLEARN_VERSION, "EXACT_SOLVER_VERSION")
    _require(isinstance(features, np.ndarray) and features.ndim == 2 and min(features.shape) > 0
             and features.dtype in (np.float32, np.float64) and bool(np.isfinite(features).all()), "FINITE_FEATURES")
    n = len(features)
    _indices(fit_rows, n)
    _indices(score_rows, n)
    _require(fit_rows[-1] < score_rows[0], "PREFIX_PRECEDES_SCORE")
    _require(set(labels) == set(_LABELS)
             and all(isinstance(v, np.ndarray) and v.dtype == np.bool_ and v.shape == (n,)
                     for v in labels.values()), "EXACT_NATIVE_LABEL_ARRAYS")
    _require(isinstance(block_ids, np.ndarray) and block_ids.shape == (n,)
             and np.issubdtype(block_ids.dtype, np.integer), "INTEGER_SCORE_BLOCK_IDS")
    blocks = block_ids[score_rows]
    _require(bool((blocks[1:] >= blocks[:-1]).all()), "CHRONOLOGICAL_SCORE_BLOCKS")
    scaler = StandardScaler()
    for start in range(0, len(fit_rows), _MATRIX_CHUNK_ROWS):
        scaler.partial_fit(features[fit_rows[start:start + _MATRIX_CHUNK_ROWS]])
    _require(int(scaler.n_samples_seen_) == len(fit_rows), "EXACT_SCALER_PREFIX_COUNT")
    states = _current_state(labels)
    active, quiet, side, up = _masks(labels, fit_rows)
    score_masks = _masks(labels, score_rows)
    model, prior, persistence, fit = [], [], [], {}
    for name, field, selected, truth in (
        ("activity", "state_activity", active | quiet, active),
        ("side", "state_up", side, up),
    ):
        logits, head = _fit_head(features, labels[field], fit_rows, selected, score_rows, scaler)
        p, q, baseline = _prior_and_persistence(truth[selected], states[fit_rows][selected], states[score_rows])
        model.append(logits)
        prior.append(p)
        persistence.append(q)
        fit[name] = {**head, **baseline}
    arms = {"model": model, "prior": prior, "persistence": persistence}
    partitions = np.r_[0, np.flatnonzero(blocks[1:] != blocks[:-1]) + 1, len(blocks)]
    per_block = []
    for lo, hi in zip(partitions[:-1], partitions[1:]):
        span = slice(lo, hi)
        per_block.append({
            "block_id": int(blocks[lo]), "support": _support(score_masks, span),
            "arms": {name: _summarize(logits, score_masks, span) for name, logits in arms.items()},
        })
    return {
        "fit": {
            "feature_width": features.shape[1], "scaler_fit_rows": len(fit_rows),
            "scaler_mean_sha256": digest(scaler.mean_), "scaler_scale_sha256": digest(scaler.scale_),
            "constant_feature_count": int(np.count_nonzero(scaler.var_ == 0)),
            "support": _support((active, quiet, side, up), slice(None)),
            **fit,
        },
        "support": _support(score_masks, slice(None)),
        "arms": {name: _summarize(logits, score_masks, slice(None)) for name, logits in arms.items()},
        "blocks": per_block,
    }
